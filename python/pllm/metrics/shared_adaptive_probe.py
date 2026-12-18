"""SDK calibration and shaped sustained measurements for adaptive floors."""

from __future__ import annotations

from dataclasses import asdict, replace
from statistics import median
from time import perf_counter_ns

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_adaptive import ADAPTIVE_KEY_LIMIT, AdaptiveComparisonPolicy, adaptive_comparison_policy
from pllm.runtime.shared_arithmetic_fss import ArithmeticFssDealer, ArithmeticFssInventory
from pllm.runtime.shared_compact_fss import _PackedPointShare, issue_packed_masks
from pllm.runtime.shared_mpc import ExactSessionSlot, ReferenceDealer, SharedMPCError

from .shared_context_probe import reuse_prefix_attention
from .shared_sustained_probe import measure_sustained_arm, sustained_fixture


def calibrate_adaptive_cpu(*, lanes: int = 128, repeats: int = 9) -> dict:
    """Measure both roles' comparison CPU, including dealer/holder prep.

    Packed keys expand once at issuance and once after the codec hands their
    bodies to holders. No network runs here. The full response probe separately
    measures authenticated peer transport and exact execution.
    """
    integer(lanes, "lanes", minimum=1, maximum=1024)
    integer(repeats, "repeats", minimum=1, maximum=32)
    samples = {f"{method}_cpu_ns": [] for method in ("packed", "compact", "dense")}
    rng = np.random.default_rng(19)
    for bits in range(1, 11):
        queries = rng.integers(0, 1 << bits, size=lanes, dtype=np.uint64)
        slot = ExactSessionSlot("floor", queries.shape, bits, "fss")
        dealer = ReferenceDealer("calibrate", opened_element_budget=lanes)
        admission = dealer._quote_exact_session("0" * 64, (slot,))
        timings = {key: [] for key in samples}
        for _ in range(repeats):
            for method in ("dense", "compact"):
                inventories = tuple(ArithmeticFssInventory(dealer.session_id, i, capacity=1) for i in (0, 1))
                began = perf_counter_ns()
                ArithmeticFssDealer._issue_direct(admission, slot, inventories, compact=method == "compact")
                for inventory in inventories:
                    inventory._direct[slot.operation_id].carry(queries)
                timings[f"{method}_cpu_ns"].append(perf_counter_ns() - began)
                for inventory in inventories:
                    inventory.cancel()
            began = perf_counter_ns()
            for mask in issue_packed_masks(dealer, slot.operation_id, slot.shape, bits, lanes):
                for key, query in zip(mask.comparison_keys, queries, strict=True):
                    key.prepare(for_delivery=True)
                    holder = _PackedPointShare(key.session_id, key.gate_id, key.party, bits, key._take_delivery_body())
                    holder.prepare()
                    holder.less_than_share(int(query))
            timings["packed_cpu_ns"].append(perf_counter_ns() - began)
        for method, observations in timings.items():
            samples[method].append(round(median(observations) / lanes))
    return dict(schema="pllm.adaptive_comparison_cpu.v1", lanes=lanes, repeats=repeats, **samples)


async def run_shared_adaptive_probe(
    *, decisions: int = 16, rtt_ms: int = 30, native_threads: int = 4,
    key_targets: tuple[int, ...] = (1 << 20, 3 << 19, ADAPTIVE_KEY_LIMIT),
) -> dict:
    """Compare compact and adaptive budgets on the same sustained SDK fixture."""
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    if not key_targets or len(set(key_targets)) != len(key_targets):
        raise ValueError("adaptive probe requires unique key targets")
    policies = tuple(replace(AdaptiveComparisonPolicy(), key_target_bytes=target,
                             exchange_ns=(rtt_ms + 2) * 500_000) for target in key_targets)
    link = LinkConditions(latency_ms=rtt_ms / 2)
    plan, prompt = sustained_fixture(
        decisions=decisions, lookahead=True, score_method="zero_square", reciprocal_method="lookup",
    )
    plan = reuse_prefix_attention(plan)
    baseline = await measure_sustained_arm(link, plan, prompt, truncation="compact", native_threads=native_threads)
    arms = [baseline]
    for policy in policies:
        with adaptive_comparison_policy(policy):
            arm = await measure_sustained_arm(link, plan, prompt, truncation="adaptive", native_threads=native_threads)
        arms.append(dict(arm, allocation_policy=asdict(policy)))
        if any(arm[key] != baseline[key] for key in ("tokens", "kv_sha256_by_decision")):
            raise SharedMPCError("adaptive arms disagree on tokens or selected KV prefixes")
    for arm in arms:
        material = [step["material_per_party"] for step in arm["steps"]]
        # Wide packet payloads carry all admitted material; packed ready
        # inventories discard their wire bodies and retain Boolean prefixes.
        arm["packed_point_key_bytes_per_party"] = packed = sum(x["packed_point_key_bytes"] for x in material)
        arm["compact_key_bytes_per_party"] = sum(x["compact_key_bytes"] for x in material)
        arm["ready_material_bytes_per_party"] = arm["material_body_bytes_per_party"] - packed + sum(
            x["expanded_prefix_bytes"] for x in material
        )
        dealer_upload_bytes_per_second = BENCHMARK_WAN.upload_mbps * 1_000_000 / 8
        arm["estimated_dealer_payload_seconds"] = 2 * arm["material_body_bytes_per_party"] / dealer_upload_bytes_per_second
    return dict(
        schema="pllm.shared_adaptive_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        native_threads=native_threads, score_method="zero_square", reciprocal_method="lookup",
        reuse_attention=True, scope="generated two-layer width-four binary decoder, local dealer, paced peer TCP only",
        arms=arms,
    )
