"""Matched SDK schedule and WAN measurements for global floor allocation."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from math import prod

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_adaptive import (
    ADAPTIVE_BODY_LIMIT,
    ADAPTIVE_FLOOR_LIMIT,
    ADAPTIVE_KEY_LIMIT,
    AdaptiveComparisonPolicy,
    _encodings,
    adaptive_comparison_policy,
)
from pllm.runtime.shared_cycle_wide import CycleLookups
from pllm.runtime.shared_global import GLOBAL_KEY_TARGET_BYTES, GlobalFloorSchedule
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_wide import _KEY_BYTES, _PREDICATES, _SHIFT, _WIDE_BYTES

from .shared_context_probe import reuse_prefix_attention
from .shared_cycle_probe import _CyclePreparationRefused, _execute_row, _prepare_row
from .shared_sustained_probe import sustained_fixture, sustained_oracle


def _estimate_lower_bounds(stages, lookup_stages, policy):
    """Public geometry only, so even an inadmissible request has a quote."""
    slots = [slot for floors, _, _ in stages for slot in floors]
    lookups = [slot for step in lookup_stages for slot in step]
    wide_lanes = sum(prod(slot.shape) for slot in slots if slot.bits == _SHIFT)
    core_lanes = sum(prod(shape) for _, products, _ in stages for shape in products.values())
    options = [_encodings(slot, policy) for slot in slots if slot.method == "fss"]
    lookup_keys = sum(slot.key_bytes for slot in lookups)
    lookup_body = sum(slot.body_bytes for slot in lookups)
    # This probe's stock floors are all short or split-byte; fail if the
    # fixture starts needing a separate carry-tree material quote.
    if any(slot.method != "fss" and slot.bits != _SHIFT for slot in slots):
        raise SharedMPCError("global probe lower bound missing carry-tree material")
    fixed_keys = lookup_keys + wide_lanes * _PREDICATES * _KEY_BYTES
    fixed_body = lookup_body + wide_lanes * _WIDE_BYTES + 24 * core_lanes
    return dict(
        floor_elements=sum(prod(slot.shape) for slot in slots) + sum(slot.elements for slot in lookups),
        minimum_key_bytes_per_holder=fixed_keys + sum(min(item.keys for item in group) for group in options),
        minimum_body_bytes_per_holder=fixed_body + sum(min(item.body for item in group) for group in options),
        all_direct_key_bytes_per_holder=fixed_keys + sum(
            min(item.keys for item in group if not item.extra_exchange) for group in options
        ),
        lookup_key_bytes_per_holder=lookup_keys, lookup_body_bytes_per_holder=lookup_body,
    )


async def run_shared_global_probe(
    *, decisions: int, rtt_ms: int = 30, native_threads: int = 4,
) -> dict:
    """Use SDK dealer delivery and peer execution, once per admitted arm."""
    integer(decisions, "decisions", minimum=2, maximum=48)
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=1, maximum=8)
    plan, prompt = sustained_fixture(decisions=decisions, score_method="fusion", reciprocal_method="indexed")
    plan = reuse_prefix_attention(plan)
    link = LinkConditions(latency_ms=rtt_ms / 2)
    digest = hashlib.sha256(f"shared-global-probe-v1:{decisions}".encode()).hexdigest()
    stages, lookup_stages = [], []
    for floors, core in plan.schedule(lookup_stages=lookup_stages):
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((slots, core, carries))
    wide_steps = [(slots, core) for slots, core, _ in stages]
    policy = AdaptiveComparisonPolicy(exchange_ns=(rtt_ms + 2) * 500_000)
    lower_bounds = _estimate_lower_bounds(stages, lookup_stages, policy)
    arms = [
        ("greedy-default", ADAPTIVE_KEY_LIMIT), ("greedy-1.8-mib", GLOBAL_KEY_TARGET_BYTES),
        ("global-1.8-mib", GLOBAL_KEY_TARGET_BYTES), ("global-1600000", 1_600_000),
    ]
    report = dict(
        schema="pllm.shared_global_probe.v1", decisions=decisions, rtt_ms=rtt_ms,
        conditions=BENCHMARK_WAN.to_spec(), native_threads=native_threads,
        scope="generated two-layer width-four binary decoder; SDK paced dealer and peers",
        score_method="fusion", reciprocal_method="indexed", reuse_attention=True,
        cap=dict(floor_elements=ADAPTIVE_FLOOR_LIMIT, key_bytes=ADAPTIVE_KEY_LIMIT, body_bytes=ADAPTIVE_BODY_LIMIT),
        targets=dict(peak_pair_exchanges=55, key_bytes=GLOBAL_KEY_TARGET_BYTES, stretch_key_bytes=1_600_000),
        public_lower_bounds=lower_bounds,
        arms=[],
    )
    try:
        lookups = CycleLookups.bind(digest, lookup_stages, stages)
    except SharedMPCError as exc:
        report["arms"] = [
            dict(name=name, key_target_bytes=target, status="admission_refused", error=str(exc))
            for name, target in arms
        ]
        return report
    geometry = GlobalFloorSchedule.from_wide_steps(wide_steps, lookups=lookups)
    lower_bounds["minimum_peak_pair_exchanges"] = max(stage.fixed_exchanges for stage in geometry.stages)
    expected = sustained_oracle(plan, prompt)
    executor = NativeArithmeticExecutor(threads=native_threads)
    reference = None
    with executor.activate():
        for name, target in arms:
            global_schedule = geometry if name.startswith("global") else None
            # Greedy's existing setting is relative to the wide residual;
            # global's setting is absolute, including the lookup reservation.
            scoped_target = target if global_schedule else max(1, target - lookups.key_bytes)
            arm = dict(name=name, key_target_bytes=target)
            scoped_policy = replace(policy, key_target_bytes=scoped_target)
            try:
                with adaptive_comparison_policy(scoped_policy, global_schedule=global_schedule):
                    prepared, fill = await _prepare_row(
                        link, plan, prompt, digest, stages, "fused", native_threads, lookups=lookups,
                    )
            except _CyclePreparationRefused as exc:
                report["arms"].append(dict(arm, status="admission_refused", error=str(exc)))
                continue
            try:
                execution = await _execute_row(link, plan, expected, prepared)
            finally:
                prepared.cancel()
            steps = execution["steps"]
            rounds = [step["dependent_duplex_rounds"] for step in steps]
            keys = fill["keys_and_direct_tables_per_party"]
            body = fill["material_body_bytes_per_party"]
            if (
                fill["floor_elements"] != lower_bounds["floor_elements"]
                or not lower_bounds["minimum_key_bytes_per_holder"] <= keys <= ADAPTIVE_KEY_LIMIT
                or not lower_bounds["minimum_body_bytes_per_holder"] <= body <= ADAPTIVE_BODY_LIMIT
                or any(count < stage.fixed_exchanges for count, stage in zip(rounds, geometry.stages, strict=True))
                or (global_schedule and keys > max(target, lower_bounds["minimum_key_bytes_per_holder"]))
            ):
                raise SharedMPCError("global probe schedule and material ledger disagree")
            tokens = [token for step in steps for token in step["tokens"]]
            kv = [digest for step in steps for digest in step["kv_sha256_by_decision"]]
            if reference is not None and (tokens, kv) != reference:
                raise SharedMPCError("global allocation arms disagree on tokens or KV prefixes")
            reference = tokens, kv
            online = sum(step["online_seconds"] for step in steps)
            report["arms"].append(dict(
                arm, status="measured", key_bytes_per_holder=keys, body_bytes_per_holder=body,
                floor_elements=fill["floor_elements"], exchanges_by_pair=rounds,
                peak_pair_exchanges=max(rounds), total_exchanges=sum(rounds),
                directed_peer_tcp_bytes=[
                    sum(step["directed_tcp_bytes"][i] for step in steps) for i in (0, 1)
                ],
                dealer_tcp_bytes=[row["tcp_stream_bytes"] for row in fill["dealer_delivery"]["transfers"]],
                dealer_delivery_seconds=fill["dealer_delivery"]["seconds"],
                estimated_dealer_payload_seconds=2 * body / policy.dealer_upload_bytes_per_second,
                dealer_issue_and_encode_seconds=fill["dealer_issue_and_encode_seconds"],
                holder_expansion_seconds=fill["holder_expansion_seconds"],
                preissue_and_delivery_seconds=fill["seconds"],
                handshake_seconds=execution["handshake_seconds"], online_seconds=online,
                preissue_plus_online_decisions_per_second=decisions / (fill["seconds"] + online),
                tokens=tokens, kv_sha256_by_decision=kv,
            ))
    return report
