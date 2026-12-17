"""Estimate fixed versus selected host placement on installed protected schedules.

Run: uv run --no-sync python -m examples.benchmarks.wan_worker_placement
Uses synthetic model metadata and public directed link estimates. No checkpoint,
network connection, execution lease, or migration.
"""
from __future__ import annotations

import itertools
import json
import math
from collections import Counter

from pllm import Deployment, ExecutionBudget, Experiment, Model, lower_model
from pllm.deployment import NetworkSnapshot, PartyOffer
from pllm.deployment.network import LinkObservation, NetworkError, canonical
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.profiles import MaskedLinearCpu, TwoOnlineOffsetCpu
from pllm.protocols import TwoOnlineOffsetLinear
from pllm.search import PlanningPolicy, PlanningRequest
from pllm.search._planning_cache import _cache

WAN = BENCHMARK_WAN
MAX_ASSIGNMENTS = 4096


class MissingLink(NetworkError):
    """Required directed observation is missing, stale, or outside study bounds."""


class InadmissiblePlacement(NetworkError):
    """An assignment failed a pin, eligibility or native placement check."""


def transfer_ms(flows, links):
    """Batch serialization estimate: slowest shared ingress, egress or directed link.

    Flows in this batch may overlap. This is an ideal-fluid transfer time,
    without TCP dynamics, competing requests, or a claimed packet schedule.
    """
    egress, ingress, edges = Counter(), Counter(), Counter()
    for (source, target), size in flows.items():
        if source != target and size:
            egress[source] += size
            ingress[target] += size
            edges[source, target] += size
    return 1000 * max(
        max(egress.values(), default=0) / (WAN.upload_mbps * 125_000),
        max(ingress.values(), default=0) / (WAN.download_mbps * 125_000),
        max((size * (1 + links[edge].uncertainty_fraction) / links[edge].bytes_per_second
             for edge, size in edges.items()), default=0),
    )


def _score(base, assignment, links, *, decode_steps, parallel_workers):
    def party_edge(source, target):
        edge = assignment[source], assignment[target]
        if edge[0] != edge[1] and edge not in links:
            raise MissingLink(f"missing usable directed observation: {edge[0]} -> {edge[1]}")
        return edge

    def delay(edge):
        if edge[0] == edge[1]:
            return 0.0
        observation = links[edge]
        return observation.latency_ms * (1 + observation.uncertainty_fraction)

    bodies = {(row["source_role"], row["target_role"], row["phase"]): row["bytes"]
              for row in base["role_links"]}
    rounds = Counter()
    for row in base["role_exchanges"]:
        repeats = decode_steps if row["phase"] == "decode" else 1
        rounds[row["worker_role"]] += row["count"] * repeats
    workers = sorted(worker for worker, count in rounds.items() if count)
    groups = [workers] if parallel_workers else [[worker] for worker in workers]
    online_rtt_ms = online_transfer_ms = 0.0
    for group in groups:
        if len({rounds[worker] for worker in group}) != 1:
            raise NetworkError("overlapped offset workers require matching stage rounds")
        requests, replies = Counter(), Counter()
        rtts = []
        for worker in group:
            request, reply = party_edge("client", worker), party_edge(worker, "client")
            requests[request] += bodies.pop(("client", worker, "online"))
            replies[reply] += bodies.pop((worker, "client", "online"))
            rtts.append(delay(request) + delay(reply))
        online_rtt_ms += max(rtts) * rounds[group[0]]
        # Apply the shared-capacity estimate to each directional leg's aggregate
        # bytes; this treats stage mixes as uniform and ignores cross-leg overlap.
        online_transfer_ms += transfer_ms(requests, links) + transfer_ms(replies, links)

    setup_ms = 0.0
    setup_rounds = 0
    for (source, target, phase), size in bodies.items():
        if phase != "preprocessing":
            raise NetworkError("unpriced online role traffic")
        if size:
            edge = party_edge(source, target)
            # Prepared inventory prices one bulk seed flight then one correction
            # flight. Control acknowledgements are outside the arithmetic scope.
            setup_ms += delay(edge) + transfer_ms({edge: size}, links)
            setup_rounds += int(edge[0] != edge[1])
    return {
        "assignment": assignment,
        "estimate_ms": online_rtt_ms + online_transfer_ms + setup_ms,
        "online_rtt_estimate_ms": online_rtt_ms,
        "online_transfer_estimate_ms": online_transfer_ms,
        "preprocessing_estimate_ms": setup_ms,
        "online_critical_path_rounds": sum(
            rounds[group[0]] for group in groups
            if any(assignment[worker] != assignment["client"] for worker in group)),
        "preprocessing_arithmetic_flights": setup_rounds,
        "wan_arithmetic_bytes": sum(row["bytes"] for row in base["role_links"]
                                    if assignment[row["source_role"]] != assignment[row["target_role"]]),
    }


def compare(experiment, model_plan, snapshot, *, fixed, pinned, evaluated_at_ms):
    """Compare placements of one unchanged schedule against one public snapshot."""
    if any(type(offer) is not PartyOffer for offer in snapshot.offers):
        raise NetworkError("placement benchmark requires static public offers")
    graph = experiment.resolve().role_graph
    roles = {role.id: role.capability for role in graph.roles}
    if not (roles.keys() == {"client", "inference", "preparation"}
            or roles.keys() == {"client", "worker_a", "worker_b"}):
        raise NetworkError("experiment supports prepared or two-online-offset role schedules")
    required_pins = {role for role, capability in roles.items() if capability.startswith("trusted_")}
    if not required_pins <= pinned.keys() <= roles.keys() or roles.keys() != fixed.keys():
        raise NetworkError("fixed placement must name every role and trusted roles must be pinned")
    budget = experiment.budget
    if budget.requests != 1 or budget.max_input_tokens > 64 or budget.max_new_tokens > 32:
        raise NetworkError("placement estimate requires one bounded response workload (64 input, 32 output)")
    policy = PlanningPolicy(client_party_id=pinned["client"], evaluated_at_ms=evaluated_at_ms)
    if not _fresh(snapshot, policy):
        raise NetworkError("stale public snapshot")
    links = {(row.source_party_id, row.target_party_id): row for row in snapshot.links
             if _fresh(row, policy) and row.latency_ms <= 5000}
    offers = {row.party_id: row for row in snapshot.offers}
    choices = [
        tuple(party for party, offer in offers.items()
              if capability in offer.capabilities and (role not in pinned or party == pinned[role]))
        for role, capability in roles.items()
    ]
    if not 1 <= math.prod(map(len, choices)) <= MAX_ASSIGNMENTS:
        raise NetworkError("placement assignment search is empty or exceeds its bound")
    request = PlanningRequest(model_plan, (experiment,), policy)
    admitted, requirements, base = _cache.get(request, experiment)
    separation = tuple(sorted(tuple(sorted(pair)) for pair in requirements["separate_operators"]))
    if (roles != {row["role_id"]: row["capability"] for row in requirements["roles"]}
            or graph.separate_operators != separation):
        raise NetworkError("role graph and native placement contract differ")
    composition_digest = experiment.pipeline.digest()
    snapshot_digest = snapshot.digest
    eligible_hosts = {
        offer.party_id: offer.native_spec() for offer in snapshot.offers
        if "cpu" in offer.devices and {"*", composition_digest}.intersection(offer.allowed_compositions)
    }

    def evaluate(assignment):
        if any(assignment[role] != party for role, party in pinned.items()):
            raise InadmissiblePlacement("placement violates pinned role")
        parties = sorted(set(assignment.values()))
        if not eligible_hosts.keys() >= set(parties):
            raise InadmissiblePlacement("placement host or installed composition is ineligible")
        # Native admission owns capability, declared separation, capacity, model
        # allowlist and offer expiry. Validate before touching edge estimates.
        try:
            admitted.validate(canonical({
                "schema": "pllm.network_placement.v1",
                "snapshot_digest": snapshot_digest,
                "evaluated_at_ms": evaluated_at_ms,
                "client_party_id": policy.client_party_id,
                "roles": [{"role_id": role, "party_id": party} for role, party in assignment.items()],
                "parties": [eligible_hosts[party] for party in parties],
                "required_memory_bytes": base["role_memory_estimates"],
                "required_weight_bytes": base["role_weight_estimates"],
            }))
        except ValueError as exc:
            raise InadmissiblePlacement(str(exc)) from exc
        return _score(
            base, assignment, links, decode_steps=budget.max_new_tokens - 1,
            parallel_workers=experiment.pipeline.components["linear"].params.get("dispatch") == "seed_first",
        )

    fixed_score = evaluate(dict(fixed))
    selected = fixed_score
    rejected = Counter()
    scored = 0
    for parties in itertools.product(*choices):
        assignment = dict(zip(roles, parties, strict=True))
        try:
            candidate = evaluate(assignment)
        except MissingLink:
            rejected["unpriced_link"] += 1
            continue
        except InadmissiblePlacement:
            rejected["inadmissible"] += 1
            continue
        scored += 1
        if candidate["estimate_ms"] < selected["estimate_ms"]:
            selected = candidate
    return {
        "origin": "estimate",
        "scope": base["scope"] + "; ideal shared-rate serialization, no cross-leg overlap or queue dynamics",
        "link_source": snapshot.source,
        "operator_independence_verified": False,
        "snapshot_digest": snapshot_digest,
        "schedule_digest": requirements["schedule_digest"],
        "wan": WAN.to_spec(),
        "pinned": dict(pinned),
        "fixed": fixed_score,
        "selected": selected,
        "estimated_savings_ms": fixed_score["estimate_ms"] - selected["estimate_ms"],
        "scored_assignments": scored,
        "rejected_assignments": dict(rejected),
    }


def _fresh(record, policy):
    now = policy.evaluated_at_ms
    return (0 <= now - record.observed_at_ms <= policy.max_observation_age_ms
            and now < record.expires_at_ms)


def synthetic_cases():
    """Metadata-only workloads for existing prepared and seed-first offset paths."""
    now = 100
    budget = ExecutionBudget(requests=1, max_input_tokens=16, max_new_tokens=8)
    plan = lower_model({
        "model_type": "qwen2", "hidden_size": 512, "intermediate_size": 1024,
        "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2,
        "vocab_size": 1024, "max_position_embeddings": 64, "hidden_act": "silu",
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": True,
    }, batch=1, max_input_tokens=budget.max_input_tokens, max_new_tokens=budget.max_new_tokens)
    model = Model.tiny()
    prepared = MaskedLinearCpu(model)
    offset = TwoOnlineOffsetCpu(model, linear=TwoOnlineOffsetLinear(
        input_encoding="seeded", output_encoding="row_residues", dispatch="seed_first"))
    # IDs describe synthetic hosts and operators, not real infrastructure.
    providers = ("public_linear_provider", "masked_linear_provider")
    hosts = (
        ("client", "client-operator", ("trusted_client",)),
        ("prep", "operator-a", ("trusted_preparation",)),
        ("near-a", "operator-a", providers),
        ("near-b", "operator-b", providers),
        ("near-shadow", "operator-a", providers),
        ("far", "operator-c", providers),
    )
    config_digest = plan.to_dict()["config_digest"]
    offers = tuple(PartyOffer(
        party, operator, f"{index:064x}", now + 100, caps, 256 << 20, 64 << 20,
        1, 0, (config_digest,), ("*",),
    ) for index, (party, operator, caps) in enumerate(hosts, 1))
    # Directed one-way components of RTT, including intentionally asymmetric links.
    edges = {
        ("client", "near-a"): 4, ("near-a", "client"): 4,
        ("client", "near-b"): 2, ("near-b", "client"): 11,
        ("client", "near-shadow"): 2, ("near-shadow", "client"): 3,
        ("client", "far"): 27, ("far", "client"): 39,
        ("client", "prep"): 6, ("prep", "near-b"): 5, ("prep", "far"): 30,
    }
    links = tuple(LinkObservation(a, b, "synthetic-directed", now, now + 100, 12_500_000, ms)
                  for (a, b), ms in edges.items())
    snapshot = NetworkSnapshot("wan-placement", offers, links, "synthetic-directed", now, now + 100)
    for name, pipeline, fixed, pinned in (
        ("prepared", prepared, {"inference": "far", "preparation": "prep"}, {"preparation": "prep"}),
        ("seed-first-offset", offset, {"worker_a": "near-a", "worker_b": "far"}, {}),
    ):
        experiment = Experiment(name, pipeline, Deployment.local(root="local://wan-placement"), budget)
        yield (experiment, plan, snapshot), {
            "fixed": {"client": "client", **fixed},
            "pinned": {"client": "client", **pinned},
            "evaluated_at_ms": now,
        }


if __name__ == "__main__":
    print(json.dumps({args[0].name: compare(*args, **kwargs) for args, kwargs in synthetic_cases()},
                     sort_keys=True, indent=2, allow_nan=False))
