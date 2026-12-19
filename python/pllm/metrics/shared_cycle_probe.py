"""Measure stocked requests and replenished wall time with real dealer records."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, replace
from math import prod
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_adaptive import (
    ADAPTIVE_FLOOR_LIMIT, ADAPTIVE_KEY_LIMIT, AdaptiveComparisonPolicy, adaptive_comparison_policy,
)
from pllm.runtime.shared_attention import SCORE_FUSION_ENCODINGS
from pllm.runtime.shared_compact_prep import CompactPreparationDealer, CompactPrepFormat
from pllm.runtime.shared_cycle import CyclePhase, SharedCycleStock
from pllm.runtime.shared_cycle_wide import CycleLookups, packetize_wide_preparation
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_global import GlobalFloorSchedule
from pllm.runtime.shared_mlp import NetworkGateFusion
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_norm_fusion import RMSNormLookupMethod
from pllm.runtime.shared_norm_probe import exact_probe_schedule, party_truncation
from pllm.runtime.shared_session import SessionStatus, SharedSessionCommitment
from pllm.runtime.shared_sustained import NetworkSustainedFeedback
from pllm.runtime.shared_wide import prepare_wide_steps

from .shared_context_probe import reuse_prefix_attention
from .shared_layer_probe import _PreparedSharedSteps, execute_shared_steps
from .shared_sustained_probe import sustained_fixture, sustained_oracle
from .wan import _check_native_sample
from .wan_exchange import PacedPeerSocket, paced_tcp_pairs


@dataclass(frozen=True, slots=True)
class _CycleMethod:
    allocator: str
    reciprocal: str = "lookup"
    score: str = "zero_square"
    wide_arithmetic: bool = False
    global_key_target: int | None = None
    pack_short_controls: bool = False
    pack_wide_controls: bool = False
    step_exchange_target: int | None = None


_DEFAULT_METHODS = ("budgeted", "hybrid_tree")
_METHODS = {
    name: _CycleMethod(name) for name in (*_DEFAULT_METHODS, "compact", "adaptive")
} | {
    "indexed": _CycleMethod("adaptive", "indexed"),
    "fused": _CycleMethod("adaptive", "indexed", "fusion"),
    "compact_fused": _CycleMethod("compact", "indexed", "fusion"),
    "wide_fused": _CycleMethod("adaptive", "indexed", "fusion", wide_arithmetic=True),
    "global_fused": _CycleMethod("adaptive", "indexed", "fusion", global_key_target=1_600_000),
    "global_wide_fused": _CycleMethod("adaptive", "indexed", "fusion", True, 1_600_000),
    "global_wide_floor_pack": _CycleMethod("adaptive", "indexed", "fusion", True, 1_600_000, pack_short_controls=True),
    "global_floor_target": _CycleMethod(
        "adaptive", "indexed", "fusion", True, 1_600_000,
        pack_short_controls=True, pack_wide_controls=True, step_exchange_target=48,
    ),
    "global_full_floor_target": _CycleMethod(
        "adaptive", "indexed", "fusion", True, ADAPTIVE_KEY_LIMIT,
        pack_short_controls=True, pack_wide_controls=True, step_exchange_target=48,
    ),
    "global_full_fused": _CycleMethod("adaptive", "indexed", "fusion", global_key_target=ADAPTIVE_KEY_LIMIT),
    "global_full_wide_fused": _CycleMethod("adaptive", "indexed", "fusion", True, ADAPTIVE_KEY_LIMIT),
}
CYCLE_METHODS = tuple(_METHODS)
_PEER_ROLES = ("anchor", "worker")
_DELIVERY_ROLES = ("party-0", "party-1")


class _CyclePreparationRefused(SharedMPCError):
    pass


async def _deliver_packets(link, session_id, packets) -> dict:
    began = perf_counter()
    transfers = []
    # The pacer's "anchor" is the dealer. Both flows debit its single upload
    # bucket; transfer serially so each holder's completion time is meaningful.
    async with paced_tcp_pairs(_DELIVERY_ROLES, link) as (pairs, network):
        for party, (role, packet) in enumerate(zip(_DELIVERY_ROLES, packets, strict=True)):
            sender, holder = map(PacedPeerSocket, pairs["anchor", role])
            encoded = packet.encoded.encoded_bytes

            async def exchange(record):
                async with asyncio.timeout(10), asyncio.TaskGroup() as group:
                    group.create_task(sender.send(record))
                    received = group.create_task(holder.recv(encoded))
                return received.result()

            started = perf_counter()
            await packet.deliver(session_id, party, exchange)
            elapsed = perf_counter() - started
            if sender.uploaded_bytes != encoded + 4:
                raise SharedMPCError("dealer TCP framing differs from encoded record length")
            transfers.append(dict(
                destination=role, encoded_bytes=encoded, tcp_stream_bytes=sender.uploaded_bytes,
                seconds=elapsed,
            ))
        sample = network.snapshot()
        _check_native_sample(
            sample, BENCHMARK_WAN, {role: role for role in ("anchor", *_DELIVERY_ROLES)},
            link_digest=link.digest,
        )
        expected = {f"anchor->{row['destination']}": row["tcp_stream_bytes"] for row in transfers}
        if sample["directed_stream_bytes"] != expected:
            raise SharedMPCError("dealer TCP meter disagrees with both delivered records")
    return dict(seconds=perf_counter() - began, dealer_role="anchor", transfers=transfers, wan=sample)


def _stock_packets(digest, stages):
    triples = {name: shape for _, core, carries in stages for name, shape in (core | carries).items()}
    if len(triples) != sum(len(core) + len(carries) for _, core, carries in stages):
        raise SharedMPCError("cycle schedule contains duplicate triple identifiers")
    source = CompactPreparationDealer(digest, tuple(slot for slots, _, _ in stages for slot in slots), triples)
    admission = source.admission
    core_bytes = 24 * sum(prod(shape) for _, core, _ in stages for shape in core.values())
    if (admission.per_party_key_bytes > 2 << 20
            or admission.per_party_material_body_bytes + core_bytes > 8 << 20):
        raise SharedMPCError("cycle packets exceed the shared-layer material budget")
    steps = [
        dict(
            inventory_entries=len(slots) + len(core) + len(carries),
            dependent_duplex_rounds=2 * len(slots) + len(core) + len(carries),
            material_per_party=dict(
                masks=sum(prod(slot.shape) for slot in slots),
                core_triples=sum(map(prod, core.values())),
                carry_triples=sum(map(prod, carries.values())),
            ),
        )
        for slots, core, carries in stages
    ]
    packets = source.issue(CompactPrepFormat(seeded=True, packed_controls=True))
    return admission, packets, steps, admission.per_party_material_body_bytes + core_bytes


def _wide_packets(digest, stages, *, method, lookups=None):
    opened, keys, body = lookups.residual if lookups else (16_384, 2 << 20, 8 << 20)
    config = _METHODS[method]
    wide_steps = [(slots, core) for slots, core, _ in stages]
    with ExitStack() as scope:
        if config.global_key_target is not None:
            schedule = GlobalFloorSchedule.from_wide_steps(
                wide_steps, lookups=lookups, wide_arithmetic=config.wide_arithmetic,
            )
            scope.enter_context(adaptive_comparison_policy(
                AdaptiveComparisonPolicy(
                    key_target_bytes=config.global_key_target, step_exchange_target=config.step_exchange_target,
                ), global_schedule=schedule,
            ))
        issued = prepare_wide_steps(
            uuid4().hex, lookups.graph_digest if lookups else digest, wide_steps,
            direct_comparisons=config.allocator == "budgeted", compact_comparisons=config.allocator == "compact",
            adaptive_comparisons=config.allocator == "adaptive", wide_arithmetic=config.wide_arithmetic,
            pack_short_controls=config.pack_short_controls, pack_wide_controls=config.pack_wide_controls,
            for_delivery=True, opened_element_budget=opened, max_key_bytes_per_party=keys,
            max_material_body_bytes_per_party=body,
        )
    packets = packetize_wide_preparation(issued, lookups=lookups)
    steps = [
        dict(
            inventory_entries=step.entries, dependent_duplex_rounds=step.rounds,
            material_per_party=asdict(step.material), direct_floors=step.direct_floors,
            direct_table_bytes_per_party=step.direct_table_bytes,
            compact_key_bytes_per_party=step.compact_key_bytes,
            packed_point_key_bytes_per_party=step.packed_point_key_bytes,
        )
        for step in issued.steps
    ]
    material = issued.admission.per_party_material_body_bytes
    if lookups:
        material += lookups.body_bytes
        for step, slots in zip(steps, lookups.stages, strict=True):
            step["inventory_entries"] += len(slots)
            step["dependent_duplex_rounds"] += sum(s.exchanges for s in slots)
            step["lookup_conversion_bits"] = sum(s.conversion_bits for s in slots)
            step["lookup_boolean_opening_bits"] = sum(s.boolean_opening_bits for s in slots)
            step["lookup_key_bytes_per_party"] = sum(s.key_bytes for s in slots)
            ledger = step["material_per_party"]
            ledger["masks"] += sum(s.elements for s in slots)
            ledger["key_bytes"] += step["lookup_key_bytes_per_party"]
            ledger["body_bytes"] += sum(s.body_bytes for s in slots)
    return issued.admission, packets, steps, material


async def _prepare_row(link, plan, prompt, digest, stages, method, native_threads, lookups=None):
    prompt = plan.encode_prompt(prompt)
    began = perf_counter()
    packets, inventories = (), []
    try:
        with native_point_preparation(threads=native_threads) if native_threads else nullcontext():
            try:
                if method == "hybrid_tree":
                    issued_row = _stock_packets(digest, stages)
                else:
                    issued_row = _wide_packets(digest, stages, method=method, lookups=lookups)
                admission, packets, steps, material_bytes = issued_row
            except SharedMPCError as exc:
                raise _CyclePreparationRefused(str(exc)) from exc
            issued = perf_counter()
            delivery = await _deliver_packets(link, admission.session_id, packets)
            started = perf_counter()
            discarded = sum(step.get("packed_point_key_bytes_per_party", 0) for step in steps)
            ready = []
            for packet in packets:
                holder_started = perf_counter()
                footprint = packet.prepare_offline()
                inventory = packet.take_inventory()
                inventories.append(inventory)
                ready.append(dict(
                    holder_expansion_seconds=perf_counter() - holder_started,
                    ready_bytes=footprint.body_bytes, prepared_point_prefix_bytes=footprint.comparison_table_bytes,
                ))
                if footprint.array_bytes + footprint.point_key_body_bytes + discarded != material_bytes:
                    raise SharedMPCError("holder inventory body differs from dealer admission")
            expanded = perf_counter()
        entries = sum(step["inventory_entries"] for step in steps)
        if any(inventory.remaining != entries for inventory in inventories):
            raise SharedMPCError("holder READY entries differ from dealer admission")
        rounds = sum(step["dependent_duplex_rounds"] for step in steps)
        fingerprints = tuple(hashlib.sha256(role.encode()).hexdigest() for role in _PEER_ROLES)
        commitment = SharedSessionCommitment(
            admission.session_id, "shared-cycle-probe", digest, admission.graph_digest, digest, fingerprints, rounds,
            admission.schedule_digest,
        )
        prompt_shares = ReferenceDealer(admission.session_id).split(
            prompt, "prompt", scale=plan.feedback.layers[0].attention.scale,
        )
        prepared = _PreparedSharedSteps(
            commitment, entries, party_truncation("hybrid_tree"), native_threads, steps,
            (tuple(inventories), [prompt_shares, *((None, None) for _ in steps[1:])]),
        )
        return prepared, dict(
            session_id=admission.session_id, dealer_issue_and_encode_seconds=issued - began,
            dealer_delivery=delivery, holder_expansion_seconds=expanded - started, holders=ready,
            material_body_bytes_per_party=material_bytes,
            keys_and_direct_tables_per_party=admission.per_party_key_bytes + (lookups.key_bytes if lookups else 0),
            floor_elements=sum(step["material_per_party"]["masks"] for step in steps),
            ready_entries_per_party=entries, seconds=perf_counter() - began,
        )
    except BaseException:
        for inventory in inventories:
            inventory.cancel()
        raise
    finally:
        for packet in packets:
            packet.cancel()


async def _execute_row(link, plan, expected, prepared) -> dict:
    runners = []

    async def execute(parties, index, inputs):
        if index == 0:
            runners.extend(NetworkSustainedFeedback(party, plan) for party in parties)
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(runner.run(share)) for runner, share in zip(runners, inputs, strict=True)]
        return tuple(task.result() for task in tasks)

    def verify(index, results):
        start, stop = index * plan.step_width, (index + 1) * plan.step_width
        tokens = reconstruct(*results).view(np.int64)[0]
        np.testing.assert_array_equal(tokens, [token for token, _ in expected[start:stop]])
        kv = [reconstruct(*pair).view(np.int64)
              for pair in zip(*(runner.cache_tensors() for runner in runners), strict=True)]
        digests = []
        for context in range(start + 1, stop + 1):
            digest = hashlib.sha256()
            for actual, reference in zip(kv, expected[context - 1][1], strict=True):
                prefix = actual[:, :, :context]
                np.testing.assert_array_equal(prefix, reference)
                digest.update(prefix.astype("<i8").tobytes())
            digests.append(digest.hexdigest())
        if any(runner.position != stop for runner in runners):
            raise SharedMPCError("cycle committed the wrong feedback boundary")
        return dict(tokens=tokens.tolist(), kv_sha256_by_decision=digests, kv_words=sum(k.size for k in kv))

    try:
        result = await execute_shared_steps(link, prepared, execute, verify)
        if any(runner.party.preprocessing.remaining or runner.party.peer.state.status is not SessionStatus.CLOSED
               for runner in runners):
            raise SharedMPCError("cycle did not fully retire peer execution")
        return dict(result, depleted_entries_by_party=[0, 0], peers_closed=True)
    finally:
        for runner in runners:
            runner.cancel()


def _cycle_demand(stages, lookup_stages):
    """Count public schedule demand before any one-use material is issued."""
    floors = sum(prod(slot.shape) for slots, _, _ in stages for slot in slots)
    lookups = [slot for step in lookup_stages for slot in step]
    opened = floors + sum(slot.elements for slot in lookups)
    # Include lookup conversions but ignore allocator-dependent floor rounds.
    # This is a floor for the unbatched schedule, not a dependency proof.
    rounds = [len(slots) + len(core) + sum(slot.exchanges for slot in step)
              for (slots, core, _), step in zip(stages, lookup_stages, strict=True)]
    return dict(
        floor_elements=opened, floor_element_limit=ADAPTIVE_FLOOR_LIMIT,
        lookup_key_bytes_per_party=sum(slot.key_bytes for slot in lookups),
        lookup_conversion_bits=sum(slot.conversion_bits for slot in lookups),
        lookup_boolean_opening_bits=sum(slot.boolean_opening_bits for slot in lookups),
        key_limit_per_party=ADAPTIVE_KEY_LIMIT, unbatched_min_exchanges_by_step=rounds,
    )


async def _measure_cycles(link, plan, prompt, expected, method, native_threads, count):
    graph = json.dumps(
        ["shared-cycle.v1", asdict(plan), method], sort_keys=True, default=np.ndarray.tolist,
    )
    digest = hashlib.sha256(graph.encode()).hexdigest()
    stages, lookup_stages = [], []
    for floors, core in plan.schedule(lookup_stages=lookup_stages):
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((slots, core, carries))
    demand = _cycle_demand(stages, lookup_stages)
    if _METHODS[method].global_key_target is not None:
        demand["global_key_target_per_party"] = _METHODS[method].global_key_target
    if _METHODS[method].step_exchange_target is not None:
        demand["step_exchange_target"] = _METHODS[method].step_exchange_target
    if demand["floor_elements"] > demand["floor_element_limit"]:
        return dict(method=method, status="preparation_refused", demand=demand,
                    error="exact session exceeds aggregate opening budget")
    try:
        lookups = CycleLookups.bind(digest, lookup_stages, stages) if any(lookup_stages) else None
    except SharedMPCError as exc:
        return dict(method=method, status="preparation_refused", demand=demand, error=str(exc))
    stock = SharedCycleStock()

    async def fill():
        return await stock.refill(
            lambda: _prepare_row(link, plan, prompt, digest, stages, method, native_threads, lookups),
        )

    cycles = []
    try:
        cold_began = perf_counter()
        try:
            initial = await fill()
        except _CyclePreparationRefused as exc:
            return dict(method=method, status="preparation_refused", demand=demand, error=str(exc))
        full_began = perf_counter()
        for index in range(count):
            began = perf_counter()
            result = await stock.respond(lambda prepared: _execute_row(link, plan, expected, prepared))
            depleted = perf_counter()
            depleted_phase = stock.phase
            if depleted_phase is not CyclePhase.EMPTY:
                raise SharedMPCError("cycle response did not deplete READY stock")
            replacement = await fill()
            refilled = perf_counter()
            previous = initial if not cycles else cycles[-1]["replacement"]
            cycles.append(dict(
                cycle=index + 1, executed_session_id=previous["session_id"],
                pre_stocked_response_seconds=depleted - began,
                full_cycle_seconds=refilled - began, replacement=replacement,
                stock_after_response=depleted_phase.value, stock_after_refill=stock.phase.value,
                execution=result,
            ))
        ended = perf_counter()
        if stock.phase is not CyclePhase.READY:
            raise SharedMPCError("cycle run did not end fully replenished")
    finally:
        stock.close()
    full, cold = ended - full_began, ended - cold_began
    decisions = plan.decisions * count
    stocked = sum(cycle["pre_stocked_response_seconds"] for cycle in cycles)
    online = sum(step["online_seconds"] for cycle in cycles for step in cycle["execution"]["steps"])
    steps = cycles[0]["execution"]["steps"]
    exchanges = [step["dependent_duplex_rounds"] for step in steps]
    if any([step["dependent_duplex_rounds"] for step in cycle["execution"]["steps"]] != exchanges
           for cycle in cycles[1:]):
        raise SharedMPCError("replenished response changed its peer exchange schedule")
    peak_keys = max(
        fill["keys_and_direct_tables_per_party"] for fill in (initial, *(cycle["replacement"] for cycle in cycles))
    )
    return dict(
        method=method, status="measured", demand=demand, initial=initial, cycles=cycles, committed_tokens=decisions,
        full_wall_seconds=full, cold_wall_seconds=cold, pre_stocked_wall_seconds=stocked,
        peer_step_seconds=online, full_tokens_per_second=decisions / full,
        cold_tokens_per_second=decisions / cold, pre_stocked_tokens_per_second=decisions / stocked,
        peer_step_tokens_per_second=decisions / online, met_full_tps_target=decisions >= full,
        prompt_step_exchanges=exchanges[0], peak_feedback_step_exchanges=max(exchanges[1:], default=None),
        peak_step_exchanges=max(exchanges), peak_key_bytes_per_party=peak_keys,
        retired_replacement_session_id=cycles[-1]["replacement"]["session_id"],
    )


async def run_shared_cycle_probe(
    *, cycles: int = 3, decisions: int = 2, rtt_ms: int = 30, native_threads: int = 4,
    methods: tuple[str, ...] = _DEFAULT_METHODS, reuse_attention: bool = False,
    native_arithmetic: bool = False, native_score: bool = False,
    compact_lookups: bool = False, fuse_norm_tail: bool = False,
    precompute_embeddings: bool = False, aggregate_equal_scores: bool = False,
    prune_certified_qk: bool = False, indexed_probability: bool = False, score_encoding: str = "interval",
    compact_qkv: bool = False, precompute_layer: bool = False,
    norm_lookup: RMSNormLookupMethod | None = None, gate_fusion: NetworkGateFusion | None = None,
) -> dict:
    """Run matched arms with repeated execute → retire → refill barriers."""
    integer(cycles, "cycles", minimum=2, maximum=16)
    integer(decisions, "decisions", minimum=2, maximum=64)
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    if not methods or len(set(methods)) != len(methods) or any(m not in CYCLE_METHODS for m in methods):
        raise ValueError("choose unique supported shared cycle methods")
    if any(type(flag) is not bool for flag in (
        reuse_attention, native_arithmetic, native_score, compact_lookups, fuse_norm_tail, precompute_embeddings,
        aggregate_equal_scores, prune_certified_qk, indexed_probability, compact_qkv, precompute_layer,
    )):
        raise ValueError("shared cycle feature flags must be Boolean")
    if compact_lookups and any(_METHODS[m].score != "fusion" for m in methods):
        raise ValueError("compact lookups require fused scores and indexed reciprocals")
    if aggregate_equal_scores and not compact_lookups:
        raise ValueError("equal score aggregation requires compact lookups")
    if prune_certified_qk and not compact_lookups:
        raise ValueError("certified QK pruning requires compact lookups")
    if score_encoding not in SCORE_FUSION_ENCODINGS:
        raise ValueError("unsupported cycle score encoding")
    if score_encoding in ("boolean_feedback", "boolean_selectors") and not indexed_probability:
        raise ValueError("Boolean score selectors require indexed probability")
    if (indexed_probability or score_encoding != "interval") and not compact_lookups:
        raise ValueError("second-layer score and probability specialization requires compact lookups")
    if "hybrid_tree" in methods and (norm_lookup is not None or gate_fusion is not None):
        raise ValueError("hybrid_tree does not deliver indexed lookups")
    if not reuse_attention and any(_METHODS[m].score == "fusion" for m in methods):
        raise ValueError("fused score methods require reuse_attention")
    if (native_arithmetic or native_score) and not native_threads:
        raise ValueError("native execution requires native threads")
    plan, prompt = sustained_fixture(decisions=decisions, score_method="zero_square")
    expected = sustained_oracle(plan, prompt)
    link = LinkConditions(latency_ms=rtt_ms / 2)
    arms = []
    with ExitStack() as scope:
        if native_arithmetic:
            scope.enter_context(NativeArithmeticExecutor(threads=native_threads).activate())
        if native_score:
            scope.enter_context(NativeScoreExecutor(threads=native_threads).activate())
        for method in methods:
            config = _METHODS[method]
            plan, prompt = sustained_fixture(
                decisions=decisions, score_method=config.score, reciprocal_method=config.reciprocal,
            )
            if reuse_attention:
                plan = reuse_prefix_attention(plan)
            layers = tuple(
                replace(layer, fuse_norm_tail=fuse_norm_tail, norm_lookup=norm_lookup, gate_fusion=gate_fusion)
                for layer in plan.feedback.layers
            )
            if compact_qkv:
                layers = tuple(replace(layer, attention=replace(layer.attention, compact_qkv=True)) for layer in layers)
            if indexed_probability or score_encoding != "interval":
                first, second = layers
                attention = replace(
                    second.attention, score_fusion_encoding=score_encoding,
                    probability_method="indexed_vector" if indexed_probability else "floor",
                )
                layers = (first, replace(second, attention=attention))
            plan = replace(
                plan, feedback=replace(plan.feedback, layers=layers), compact_lookups=compact_lookups,
                precompute_embeddings=precompute_embeddings, aggregate_equal_scores=aggregate_equal_scores,
                prune_certified_qk=prune_certified_qk, precompute_layer=precompute_layer,
            )
            arms.append(await _measure_cycles(link, plan, prompt, expected, method, native_threads, cycles))
    issued_sessions = [
        fill["session_id"]
        for arm in arms if arm["status"] == "measured"
        for fill in (arm["initial"], *(cycle["replacement"] for cycle in arm["cycles"]))
    ]
    if len(issued_sessions) != len(set(issued_sessions)):
        raise SharedMPCError("cycle reused a preprocessing session")
    return dict(
        schema="pllm.shared_cycle_probe.v1", conditions=BENCHMARK_WAN.to_spec(), rtt_ms=rtt_ms,
        native_threads=native_threads, decisions_per_response=decisions, cycles_per_arm=cycles,
        native_arithmetic=native_arithmetic, native_score=native_score,
        compact_lookups=compact_lookups, fuse_norm_tail=fuse_norm_tail,
        precompute_embeddings=precompute_embeddings, aggregate_equal_scores=aggregate_equal_scores,
        prune_certified_qk=prune_certified_qk, indexed_probability=indexed_probability, score_encoding=score_encoding,
        norm_lookup=norm_lookup, gate_fusion=gate_fusion, compact_qkv=compact_qkv,
        precompute_layer=precompute_layer,
        scope="generated two-layer width-four binary feedback; dealer and peer paced TCP",
        reuse_attention=reuse_attention, arms=arms,
    )
