"""Checkpoint-free placement, round-batch and pipeline latency experiment.

Run from the repository root:
  uv run --no-sync python -m scripts.probe_latency_aware_compiler \
      --output target/latency-aware-compiler.json

Three separate contracts: prepared public W8A8 placement, native SIGMA Q24
projection replay, and generated Maverick field algebra over TCP. They are
not interchangeable implementations of one workload or production candidates.

Placement reuses the public frontier and native immutable runtime schedule.
Production search_placements keeps bandwidth and dependent RTT costs separate;
this probe prices one dependency graph using NativePartyNetwork's party/direction
budgets. The SIGMA round channel and Maverick conveyor supply distinct
publication barriers and credit rules.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
import json
from math import inf
from pathlib import Path
from statistics import median

from pllm.deployment import LinkConditions
from pllm.deployment.wan import BENCHMARK_WAN

from scripts import probe_maverick_window_conveyor as maverick
from scripts import probe_placement_frontier as placement

ROOT = Path(__file__).resolve().parents[1]
ONE_WAY = 0.015
WAN_DELAY = LinkConditions(latency_ms=ONE_WAY * 1000)


@dataclass(frozen=True)
class Step:
    after: tuple[int, ...]
    seconds: float
    size: float = 0
    path: tuple[str, ...] = ()

    @property
    def buckets(self):
        return tuple(bucket for left, right in zip(self.path, self.path[1:])
                     for bucket in ((left, "upload"), (right, "download")))


class Timeline(list):
    """Dependencies point backward; network hops stream rather than buffer whole frames."""

    def add(self, after=(), seconds=0, *, size=0, path=(), wan=True):
        delay = (len(path) - 1) * ONE_WAY if path and wan else 0
        if size < 0 or seconds < 0 or (size and len(path) < 2):
            raise ValueError("invalid task duration or transfer")
        self.append(Step(tuple(dict.fromkeys(after)), seconds + delay, size if wan else 0, path))
        return len(self) - 1

    def stream(self, after, *, size, path, wan):
        """Return serialization and delivery completions for an ordered TCP stream."""
        serialized = self.add(after, size=size, path=path, wan=wan)
        step = self[serialized]
        self[serialized] = Step(step.after, 0, step.size, step.path)
        return serialized, self.add((serialized,), seconds=step.seconds)

    def elapsed(self):
        followers = defaultdict(list)
        needs = [len(step.after) for step in self]
        for index, step in enumerate(self):
            for parent in step.after:
                if not 0 <= parent < index:
                    raise ValueError("schedule requires earlier dependency indices")
                followers[parent].append(index)
        now = 0.0
        pending, active = [], {}
        buckets = [step.buckets for step in self]
        capacity = {(party, direction): getattr(BENCHMARK_WAN.access(party), direction + "_mbps")
                    * 1e6 / 8 for group in buckets for party, direction in group}

        def start(index):
            step = self[index]
            if step.size:
                active[index] = step.size
            else:
                heappush(pending, (now + step.seconds, index))

        for index, count in enumerate(needs):
            if count == 0:
                start(index)
        while pending or active:
            while pending and pending[0][0] <= now:
                _, index = heappop(pending)
                for child in followers[index]:
                    needs[child] -= 1
                    if not needs[child]:
                        start(child)
            rates = shared_rates(active, buckets, capacity)
            finish = min((active[i] / rate for i, rate in rates.items()), default=inf)
            interval = min(finish, pending[0][0] - now if pending else inf)
            if interval == inf:
                break
            now += interval
            for index, rate in rates.items():
                active[index] -= interval * rate
                if active[index] <= 1e-7:
                    del active[index]
                    heappush(pending, (now + self[index].seconds, index))
        return now


def shared_rates(active, buckets, capacity):
    """Equal-weight max-min fluid allocation across shared party directions."""
    rates = dict.fromkeys(active, 0.0)
    open_flows = set(active)
    free = capacity.copy()
    while open_flows:
        users = defaultdict(set)
        for index in open_flows:
            for bucket in buckets[index]:
                users[bucket].add(index)
        share = min(free[bucket] / len(group) for bucket, group in users.items())
        full = [bucket for bucket, group in users.items() if free[bucket] / len(group) == share]
        for index in open_flows:
            rates[index] += share
        for bucket, group in users.items():
            free[bucket] -= share * len(group)
        open_flows.difference_update(*(users[bucket] for bucket in full))
    return rates


@dataclass(frozen=True)
class Choice:
    name: str
    trace: Timeline
    bytes: int
    resources: int
    contract: str
    trust: str


def select(choices, *, fixed, cap, contract, allowed_trust):
    accepted, rejected = {}, {}
    for item in choices:
        reason = None
        if item.contract != contract:
            reason = "numeric or execution contract mismatch"
        elif item.trust not in allowed_trust:
            reason = "topology outside experiment trust contract"
        elif item.resources > cap:
            reason = "resource cap exceeded"
        if reason:
            rejected[item.name] = reason
            continue
        accepted[item.name] = {"estimate_seconds": item.trace.elapsed(), "accounted_bytes": item.bytes,
                               "resource_bytes": item.resources}
    if fixed not in accepted:
        raise ValueError("fixed control is not admissible")
    # Byte ties go to the fixed arm, then the name; elapsed never breaks byte ties.
    byte_only = min(accepted, key=lambda name: (accepted[name]["accounted_bytes"], name != fixed, name))
    latency = min(accepted, key=lambda name: (accepted[name]["estimate_seconds"], name))
    return {"choices": accepted, "rejected": rejected,
            "selected": {"fixed": fixed, "byte_only": byte_only, "latency": latency}}


def compare(predicted, observed):
    if set(predicted["choices"]) != set(observed):
        raise ValueError("held-out measurements must cover every admissible arm")
    fastest = min(observed, key=observed.get)
    return {
        "measured_seconds": observed,
        "estimate_minus_measured_seconds": {
            key: row["estimate_seconds"] - observed[key] for key, row in predicted["choices"].items()
        },
        "fastest_observed": fastest,
        "observed_seconds_by_policy": {policy: observed[key] for policy, key in predicted["selected"].items()},
        "observed_regret_seconds": {
            policy: observed[key] - observed[fastest] for policy, key in predicted["selected"].items()
        },
    }


def read_report(path):
    return json.loads(path.read_bytes())


def check_wan(snapshot):
    if (snapshot["conditions"] != BENCHMARK_WAN.to_spec()
            or snapshot["link_conditions"] != WAN_DELAY.to_spec() or snapshot["enforced"] is not True
            or snapshot["backend"] != "native-shared-tcp-pacer"):
        raise ValueError("measurement does not use the shared 100/40 Mbps, 30 ms per-hop profile")


def sigma_choice(arm, topology, dealer, other_compute, launch):
    """Approximate per-batch phase sizes from local ledgers and native batch counts."""
    trace = Timeline()
    started = trace.add(seconds=launch)
    peers = ("evaluator-0", "evaluator-1")
    path = peers if topology == "direct" else (peers[0], "relay", peers[1])
    sizes = arm["projection_batch_sizes"]
    counts = arm["bytes"]
    total_tiles = sum(sizes)
    charged_setup = counts["setup_geometry_session_and_public_weights"]
    issue_bytes = counts["dealer_material"] + counts["dealer_projection_correction"] + counts["masked_client_inputs"]
    issued = started
    evaluated = started
    delivered = [trace.add((started,), size=charged_setup / 2, path=("client", peer)) for peer in peers]
    for size in sizes:
        fraction = size / total_tiles
        issued = trace.add((issued,), seconds=dealer * fraction)
        delivered = [trace.add((issued, previous), size=issue_bytes * fraction / 2,
                               path=("client", peer)) for previous, peer in zip(delivered, peers)]
        evaluated = trace.add((*delivered, evaluated), seconds=other_compute * fraction)
        rounds = arm["projection_sequential_waits"] // len(sizes)
        for _ in range(rounds):
            size_per_direction = counts["peer_projection_frames"] * fraction / (2 * rounds)
            evaluated = trace.add((evaluated,), size=size_per_direction, path=path)
            evaluated = trace.add((evaluated,), size=size_per_direction, path=path[::-1])
    for route in (path, path[::-1]):
        evaluated = trace.add((evaluated,), size=counts["peer_publish_ack"] / 2, path=route)
    replies = counts["projected_client_outputs"] + counts["telemetry"]
    for peer in peers:
        trace.add((evaluated,), size=replies / 2, path=(peer, "client"))
    total = charged_setup + issue_bytes + replies
    total += (len(path) - 1) * (counts["peer_projection_frames"] + counts["peer_publish_ack"])
    return Choice(f"{topology}/{arm['projection_batch_width']}", trace, total,
                  arm["projection_batch_live_bytes_per_role_upper_bound"], "sigma-q24", topology)


def sigma_study(local_path, wan_path):
    from examples.benchmarks.qwen_sigma_masked_projection import (
        ROUND_BATCH_WIDTHS, round_batch_traffic, validate_round_batch_report,
    )

    local = read_report(local_path)
    local_arms = local["arms"]
    widths = [arm["projection_batch_width"] for arm in local_arms]
    if (local["peer_path"] != "local" or tuple(widths) != ROUND_BATCH_WIDTHS
            or not local["late_rejection"]["late_peer_frame_rejected"]
            or local["late_rejection"]["result_bytes"]):
        raise ValueError("expected native local round sweep and late-rejection control")
    rows, lanes, outputs = (local[key] for key in ("rows", "lanes", "outputs"))
    launch = median(arm["seconds"]["end_to_end_wall_including_process_start"] - arm["seconds"]["total"]
                    for arm in local_arms)
    choices = []
    for width, arm in zip(widths, local_arms):
        validate_round_batch_report(arm, width, rows, lanes)
        if (arm["bytes"] != local_arms[0]["bytes"]
                or not 0 < arm["projection_batch_live_bytes_per_role_upper_bound"]
                <= arm["projection_batch_live_bytes_per_role_limit"]):
            raise ValueError("local SIGMA schedule/charge mismatch")
        dealer = arm["seconds"]["client_dealer"]
        other_compute = arm["seconds"]["total"] - dealer
        choices.extend(sigma_choice(arm, route, dealer, other_compute, launch)
                       for route in ("direct", "relay"))
    policies = {"loose": 12 << 20, "tight": 5 << 20}
    forecasts = {label: select(choices, fixed="direct/1", cap=cap, contract="sigma-q24",
                               allowed_trust={"direct", "relay"}) for label, cap in policies.items()}
    # Load WAN labels only after all choices are frozen; no WAN values fit the model.
    wan = read_report(wan_path)
    held_out = {}
    sample_groups = {}
    for route in ("direct", "relay"):
        cohort = wan[route]
        if (cohort["peer_path"], cohort["rows"], cohort["lanes"], cohort["outputs"],
                cohort["exact_q24_outputs_per_arm"]) != (route, rows, lanes, outputs, rows * outputs):
            raise ValueError("SIGMA WAN cohort mismatch")
        if [arm["projection_batch_width"] for arm in cohort["arms"]] != widths:
            raise ValueError("SIGMA WAN sweep lacks a complete control grid")
        samples = defaultdict(list)
        paired = cohort["paired_width_8_and_19_repeats_in_execution_order"]
        for arm in cohort["arms"] + [arm for pair in paired for arm in pair]:
            width = arm["projection_batch_width"]
            validate_round_batch_report(arm, width, rows, lanes, tcp=True)
            reference = local_arms[widths.index(width)]
            if (arm["bytes"] != reference["bytes"] or arm["debug_assertions"] != reference["debug_assertions"]
                    or arm["projection_batch_live_bytes_per_role_upper_bound"]
                    != reference["projection_batch_live_bytes_per_role_upper_bound"]):
                raise ValueError("SIGMA WAN trace disagrees with local schedule")
            check_wan(arm["wan_measurement"])
            round_batch_traffic(arm, route)
            samples[width].append(arm["seconds"]["end_to_end_wall_including_process_start"])
        for width, times in samples.items():
            held_out[f"{route}/{width}"] = median(times)
            sample_groups[f"{route}/{width}"] = times
    return {
        "scope": "measured local calibration, retained measured WAN holdout; full attempt wall",
        "inputs": {"local": str(local_path), "wan": str(wan_path), "geometry": [rows, lanes, outputs]},
        "estimate_limits": "Per-tile/round and per-role bytes averaged from local ledger; fluid shared links "
                           "omit socket scheduling, backpressure and burst/packet boundary effects.",
        "resource_scope": "native quoted batch live bytes per role, not RSS; relay only forwards opaque frames",
        "trust_scope": "separate roles, relay is opaque transport only, no protocol trust relaxation",
        "caps_bytes": policies,
        "measured_local_wall_seconds": {
            str(arm["projection_batch_width"]): arm["seconds"]["end_to_end_wall_including_process_start"]
            for arm in local_arms
        },
        "measured_wan_samples_seconds": sample_groups,
        "estimates": forecasts,
        "held_out_wan": {label: compare(result, {key: held_out[key] for key in result["choices"]})
                         for label, result in forecasts.items()},
    }


def conveyor_choice(phases, depth, cap, costs, *, wan):
    if not 1 <= depth <= 8:
        raise ValueError("pipeline depth outside conveyor limits")
    trace = Timeline()
    barrier = trace.add()
    prepare_seconds, evaluate_seconds, overhead_per_pair = costs
    peak = 0
    for chunks in phases:
        prepare = evaluate = send = reply = fixed = barrier
        fixed_ids, fixed_windows = [], {}
        credit, reserved = 0, 0
        for index, chunk in enumerate(chunks):
            if chunk.wire_bytes > cap:
                raise ValueError("single frame pair exceeds credit budget")
            reserved += chunk.wire_bytes
            while index - credit >= depth or reserved > cap:
                reserved -= chunks[credit].wire_bytes
                credit += 1
            peak = max(peak, reserved)
            released = fixed_ids[credit - 1] if credit else barrier
            ready = fixed_windows[chunk.window] if chunk.phase == 1 else barrier
            prepare = trace.add((prepare, released, ready), seconds=prepare_seconds)
            send, sent = trace.stream((prepare, send), size=chunk.request_bytes,
                                      path=("client", "provider"), wan=wan)
            evaluate = trace.add((sent, evaluate), seconds=evaluate_seconds)
            reply, received = trace.stream((evaluate, reply), size=chunk.reply_bytes,
                                           path=("provider", "client"), wan=wan)
            fixed = trace.add((fixed, received))
            fixed_ids.append(fixed)
            if chunk.phase == 0:
                fixed_windows[chunk.window] = fixed
        barrier = fixed
    pair_count = sum(map(len, phases))
    trace.add((barrier,), seconds=overhead_per_pair * pair_count)
    total = sum(chunk.wire_bytes for phase in phases for chunk in phase)
    return Choice(str(depth), trace, total, total + peak, "maverick-field-control", "opaque-dense-control")


async def maverick_study():
    width, train_windows, test_windows, repeats = 32, 3, 7, 3
    train = [await maverick.run_case(width=width, windows=train_windows) for _ in range(repeats)]
    prep = median(row["prepare_seconds"] / row["frame_pairs"] for row in train)
    evaluate = median(row["provider_evaluate_seconds"] / row["frame_pairs"] for row in train)
    residual = max(0, median(
        (row["elapsed_seconds"] - row["prepare_seconds"] - row["provider_evaluate_seconds"]) / row["frame_pairs"]
        for row in train
    ))
    phases = maverick.schedule(width, test_windows)
    depths = (1, 2, 3, 4)
    cap = 3 * phases[-1][-1].wire_bytes
    declared = cap + sum(c.wire_bytes for phase in phases for c in phase)
    forecasts = {}
    for label, wan in (("local", False), ("wan", True)):
        choices = [conveyor_choice(phases, depth, cap, (prep, evaluate, residual), wan=wan) for depth in depths]
        forecasts[label] = select(choices, fixed="1", cap=declared, contract="maverick-field-control",
                                  allowed_trust={"opaque-dense-control"})
    measurements = {}
    for label, wan in (("local", False), ("wan", True)):
        samples = defaultdict(list)
        reference = None
        for repeat in range(repeats):
            for depth in depths[repeat:] + depths[:repeat]:
                row = await maverick.run_case(width=width, windows=test_windows, depth=depth,
                                               max_bytes=cap, wan=wan)
                if wan:
                    check_wan(row["pacer"])
                identity = row["output_sha256"], row["wire"]
                reference = identity if reference is None else reference
                if (identity != reference or row["peak_inflight_wire_bytes"] > cap or row["peak_chunks"] > depth
                        or row["issued"] != row["frame_pairs"] or row["evaluated"] != row["frame_pairs"]
                        or any(row["retirement"].values())):
                    raise ValueError("Maverick measured controls differ or exceed credits")
                samples[str(depth)].append(row)
        measured = {key: median(row["elapsed_seconds"] for row in arms) for key, arms in samples.items()}
        measurements[label] = {**compare(forecasts[label], measured), "samples": dict(samples)}
    return {
        "scope": "generated dense field control, no production arithmetic or trust qualification",
        "geometry": {"width": width, "training_windows": train_windows, "held_out_windows": test_windows},
        "calibration_local_unshaped": train,
        "estimated_cost_seconds_per_pair": {"prepare": prep, "evaluate": evaluate, "other": residual},
        "estimate_limits": "Kernel means from smaller local geometry; remaining measured attempt wall "
                           "spread per pair and charged after both phases. Both estimates and measured "
                           "wall exclude generated fixture setup and independent oracle before connection.",
        "resource_scope": "frame credits plus retained transcript bytes, excludes scratch and OS buffers",
        "credit_cap_bytes": cap,
        "estimates": forecasts,
        "held_out_measured_local": measurements["local"],
        "held_out_measured_wan": measurements["wan"],
    }


def placement_replay(retained, path, source):
    """Use archived public candidate declarations as inputs; hold out all timing labels."""
    from pllm import Pipeline, lower_model
    from pllm.profiles import resolve_runtime_composition
    from pllm.runtime.semantic_stages import semantic_stage_role

    archive = read_report(path)
    if not archive["complete"]:
        raise ValueError("incomplete placement holdout")
    configs = {}
    for result in archive["results"]:
        case = result["execution"]["case"]
        params = case["target"]["parameters"]
        name = case["name"]
        if (name in configs or not params["public_model_ready"]
                or (params["expected_input_tokens"], params["expected_output_tokens"]) != (4, 2)):
            raise ValueError("unexpected placement holdout geometry")
        configs[name] = {**params["model"]["experiment"]["pipeline"], "model": source.to_spec()}
    if set(configs) != {"paged", "fixed", "wan-aware"}:
        raise ValueError("placement holdout lacks a complete control grid")
    baselines = {key: value for key, value in configs["paged"]["components"].items() if key != "placement"}
    plan = lower_model(retained["config"], batch=1, max_input_tokens=4, max_new_tokens=2)
    geometry = {(row["layer"], row["role"]): row for row in retained["stages"]}
    choices, schedules = [], {}
    for name, spec in configs.items():
        pipeline = Pipeline.from_spec(spec)
        if ({key: value for key, value in spec["components"].items() if key != "placement"} != baselines
                or pipeline.components["kernels"].params["threads"] != 1):
            raise ValueError("placement holdout changes more than ownership")
        numeric = resolve_runtime_composition(pipeline)
        if numeric is None or (numeric.weight_bits, numeric.activation_bits) != (8, 8):
            raise ValueError("placement holdout must be W8A8")
        schedule = plan.runtime_schedule(pipeline)
        document = schedule.to_dict()
        trace, phases, corrections = Timeline(), {}, 0
        resources = 0
        for phase in ("prefill", "decode"):
            operations = {op["id"]: op for op in getattr(plan, phase)["operations"]}
            remote = []
            local_macs = all_macs = 0
            for step in document[phase]["steps"]:
                if step["layer"] is None or not step["weight_ids"]:
                    continue
                key = step["layer"], semantic_stage_role(step, operations)
                stage = geometry[key]
                rows = 4 if phase == "prefill" and not step.get("terminal_row_only") else 1
                macs = rows * stage["i8_weight_bytes"]
                all_macs += macs
                if step["executor"] == "client_linear":
                    local_macs += macs
                    if phase == "prefill":
                        resources += 2 * stage["i8_weight_bytes"] + stage["f32_scale_bytes"]
                    continue
                if step["executor"] != "remote_stage":
                    raise ValueError("unexpected placement holdout executor")
                wire_word = stage["wire_bits"] // 8
                remote.append((rows * wire_word * stage["in_features"], rows * wire_word * stage["out_features"]))
                corrections += rows * wire_word * stage["out_features"]
            if 10 * local_macs > all_macs:
                raise ValueError("holdout placement violates phase MAC cap")
            phases[phase] = remote
        seed_bytes = 32 * len(phases["prefill"])
        setup = trace.add(size=seed_bytes, path=("client", "preparation"))
        # Corrections share the preparation uplink, even with a window >1.
        last = trace.add((setup,), size=corrections, path=("preparation", "inference"))
        total = seed_bytes + corrections
        for phase in phases.values():
            for upload, download in phase:
                last = trace.add((last,), size=upload, path=("client", "inference"))
                last = trace.add((last,), size=download, path=("inference", "client"))
                total += upload + download
        schedules[name] = {"composition_digest": pipeline.digest(), "schedule_digest": schedule.digest,
                           "calls": sum(map(len, phases.values()))}
        choices.append(Choice(name, trace, total, resources, "prepared-w8a8", "noncolluding"))
    forecast = select(choices, fixed="fixed", cap=160 << 20, contract="prepared-w8a8",
                      allowed_trust={"noncolluding"})
    observed = {}
    for result in archive["results"]:
        name = result["execution"]["case"]["name"]
        report = result["execution"]["details"]["report"]
        samples = report["native_network_accounting"]["samples"]["runs"]
        times = []
        for run, network in zip(report["runs"], samples, strict=True):
            check_wan(network["after"]["wan_emulation"])
            privacy = run["privacy"]
            if (result["status"] != "completed" or run["status"] != "completed" or not report["checks"]["passed"]
                    or run["model_fingerprint"] != retained["source"]["archived_body_fingerprint"]
                    or privacy["bundle_network_bytes"] or privacy["preparation_requests_during_online"]
                    or privacy["inference_stage_calls"] != schedules[name]["calls"]):
                raise ValueError("placement holdout runtime disagrees with candidate schedule")
            times.append(run["durations"]["full_seconds"])
        observed[name] = median(times)
    return {
        "inputs": str(path), "native_schedules": schedules, "estimates": forecast,
        "held_out_measured_wan": compare(forecast, observed),
        "scope": "Archived staged-public 4-input/2-output WAN holdout; complete response wall, excluding public "
                 "artifact staging. Forecast charges seeds/corrections and native dependent stage waits, "
                 "excludes compute, control, framing, setup handshakes and padding.",
    }


def placement_study(holdout_path):
    """Use the public frontier and revalidate native ownership; no source import."""
    from pllm import Model

    retained = read_report(placement.ARTIFACT)["retained_inputs"]
    placement.validate_retained(retained)
    source = Model.hf(placement.MODEL, revision=placement.REVISION)
    forecasts, schedules, rejected = {}, {}, {}
    for candidate in placement.candidates():
        name = candidate["name"]
        try:
            schedules[name] = placement.verify_schedule(retained["config"], candidate, source)
        except (ValueError, RuntimeError) as error:
            rejected[name] = str(error)
            continue
        forecasts[name] = placement.forecast(retained, candidate)
    choices = []
    for name, schedule in schedules.items():
        row = forecasts[name]
        if row["body_remote_mac_fraction"] < 0.80:
            rejected[name] = "less than 80% logical body MACs offloaded"
            continue
        trace = Timeline()
        directed = row["directed_warm_body_bytes_forecast"]
        # Cold bundle is delivered before request-sized preparation. Preparation
        # correction must arrive at inference before any online stage may run.
        bundle = trace.add(size=row["cold_inference_to_client_bundle_body_bytes_payload_forecast"],
                           path=("inference", "client"))
        seeds = trace.add((bundle,), size=directed["client->preparation"], path=("client", "preparation"))
        setup = [trace.add((seeds,), size=directed[key], path=tuple(key.split("->")))
                 for key in ("preparation->inference", "preparation->client")]
        count = schedule["phase_body_stage_counts"]
        waits = count["prefill"].get("remote_stage", 0) + 31 * count["decode"].get("remote_stage", 0)
        for _ in range(waits):
            for key in ("client->inference", "inference->client"):
                setup = [trace.add(setup, size=directed[key] / waits, path=tuple(key.split("->")))]
        choices.append(Choice(name, trace, row["cold_all_link_body_bytes_payload_forecast"],
                              row["client_body_resident_array_bytes_floor"], "prepared-w8a8", "noncolluding"))
    return {
        "scope": "network-only cold estimates on archived 39+32 body geometry; measured holdout is separate",
        "setup": "charge public bundle once and fresh preparation before dependent stage exchanges",
        "limitations": "80% remote body MACs; 160 MiB client body array floor cap. Whole RAM and compute "
                       "unadmitted. Body/control estimates exclude framing, compute, nonlinear work and startup; "
                       "online body bytes averaged over serial remote stages.",
        "native_schedules": schedules,
        "pre_cost_rejections": rejected,
        "estimates": select(choices, fixed=placement.BASELINE, cap=160 << 20, contract="prepared-w8a8",
                            allowed_trust={"noncolluding"}),
        "staged_public_replay": placement_replay(retained, holdout_path, source),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sigma-local", type=Path, default=ROOT / "target/sigma-width-sweep-frozen-local.json")
    parser.add_argument("--sigma-wan", type=Path, default=ROOT / "target/sigma-width-sweep-frozen-wan.json")
    parser.add_argument("--placement-wan", type=Path,
                        default=ROOT / "target/wan-placement-public-ready-100-40-rtt30-4x2.json")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("output must be a new file in an existing directory")
    report = {
        "schema": "pllm.latency_aware_compiler_probe.v1",
        "simulated_wan": {"rates": BENCHMARK_WAN.to_spec(), "rtt_ms_per_hop": 2 * ONE_WAY * 1000},
        "placement": placement_study(args.placement_wan),
        "sigma": sigma_study(args.sigma_local, args.sigma_wan),
        "maverick": asyncio.run(maverick_study()),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "placement": report["placement"]["estimates"]["selected"],
        "sigma": {key: val["selected"] for key, val in report["sigma"]["estimates"].items()},
        "sigma_observed_wan": {key: val["fastest_observed"] for key, val in report["sigma"]["held_out_wan"].items()},
        "maverick": {key: val["selected"] for key, val in report["maverick"]["estimates"].items()},
        "report": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
