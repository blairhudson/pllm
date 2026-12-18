"""Matched cycle measurements for public first-layer embedding precomputation."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from statistics import median
from time import perf_counter

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_native_score import NativeScoreExecutor

from .shared_context_probe import reuse_prefix_attention
from .shared_cycle_probe import _measure_cycles
from .shared_sustained_probe import sustained_fixture, sustained_oracle


def _fixture(decisions):
    plan, prompt = sustained_fixture(decisions=decisions, score_method="fusion", reciprocal_method="indexed")
    plan = reuse_prefix_attention(plan)
    layers = tuple(replace(layer, fuse_norm_tail=True) for layer in plan.feedback.layers)
    return replace(plan, feedback=replace(plan.feedback, layers=layers), compact_lookups=True), prompt


def _measure_public_precomputation(plan, *, samples=101):
    durations = []
    for _ in range(samples):
        start = perf_counter()
        precomputed = replace(plan, precompute_embeddings=True)
        durations.append(perf_counter() - start)
    table = precomputed._embedding_precompute
    return precomputed, dict(
        scope="local CPU, public plan replacement including validation and binding; no dealer material",
        samples=samples, minimum_seconds=min(durations), median_seconds=median(durations),
        public_embedding_rows=len(table.embeddings), projected_words=sum(map(len, table.qkv)),
        projected_payload_bytes=8 * sum(map(len, table.qkv)), table_fingerprint=table.fingerprint,
    )


def _step_counters(step, lookup_slots):
    material = step["material_per_party"]
    return dict(
        exchanges=step["dependent_duplex_rounds"], floor_and_lookup_openings=material["masks"],
        all_opened_words=material["masks"] + 2 * (material["core_triples"] + material["carry_triples"]),
        floor_fss_keys_per_party=material["fss_keys"],
        lookup_records_per_party=sum(slot.elements for slot in lookup_slots),
        lookup_key_bytes_per_party=step["lookup_key_bytes_per_party"],
        total_key_bytes_per_party=material["key_bytes"],
    )


async def run_shared_embedding_precompute_probe(
    *, cycles: int = 2, decisions: int = 6, native_threads: int = 4,
) -> dict:
    """Measure exact preprojection with real dealer delivery and idle replacement."""
    integer(cycles, "cycles", minimum=1, maximum=16)
    integer(decisions, "decisions", minimum=4, maximum=64)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    baseline, default_prompt = _fixture(decisions)
    optimized, public_prep = _measure_public_precomputation(baseline)
    plans_and_lookups = []
    for plan in (baseline, optimized):
        lookups = []
        plan.schedule(lookup_stages=lookups)
        plans_and_lookups.append((plan, lookups))
    link = LinkConditions(latency_ms=15)
    cases, sessions = [], set()
    with ExitStack() as scope:
        if native_threads:
            scope.enter_context(NativeArithmeticExecutor(threads=native_threads).activate())
            scope.enter_context(NativeScoreExecutor(threads=native_threads).activate())
        for prompt in (default_prompt, np.array([[[80, 24, 0, -23]]], dtype=np.int64)):
            expected = sustained_oracle(baseline, prompt)
            tokens = [token for token, _ in expected]
            arms = []
            for plan, lookups in plans_and_lookups:
                arm = await _measure_cycles(link, plan, prompt, expected, "wide_fused", native_threads, cycles)
                arm["precompute_embeddings"] = plan.precompute_embeddings
                if arm["status"] == "measured":
                    for cycle in arm["cycles"]:
                        if cycle["executed_session_id"] in sessions:
                            raise SharedMPCError("embedding precomputation cycle reused one-use material")
                        sessions.add(cycle["executed_session_id"])
                    if arm["retired_replacement_session_id"] in sessions:
                        raise SharedMPCError("embedding precomputation cycle reused replacement material")
                    sessions.add(arm["retired_replacement_session_id"])
                    arm["pair_counts"] = [
                        _step_counters(step, slots)
                        for step, slots in zip(arm["cycles"][0]["execution"]["steps"], lookups, strict=True)
                    ]
                arms.append(arm)
            original, precomputed = arms
            if original["status"] == precomputed["status"] == "measured":
                for before, after in zip(original["cycles"], precomputed["cycles"], strict=True):
                    before_steps, after_steps = before["execution"]["steps"], after["execution"]["steps"]
                    for baseline_step, optimized_step in zip(before_steps, after_steps, strict=True):
                        for key in ("tokens", "kv_sha256_by_decision"):
                            if baseline_step[key] != optimized_step[key]:
                                raise SharedMPCError("embedding precomputation changed tokens or committed KV")
                if original["pair_counts"][0] != precomputed["pair_counts"][0]:
                    raise SharedMPCError("embedding precomputation changed first-pair material")
            cases.append(dict(continuation_bit=tokens[1], oracle_tokens=tokens, arms=arms))
    if {case["continuation_bit"] for case in cases} != {0, 1}:
        raise SharedMPCError("embedding precomputation probe must exercise both private continuation bits")
    return dict(
        schema="pllm.shared_embedding_precompute_probe.v1",
        scope="generated two-layer width-four binary feedback; dealer and peer paced TCP",
        conditions=BENCHMARK_WAN.to_spec(), rtt_ms=30, cycles_per_arm=cycles, decisions=decisions,
        native_threads=native_threads, compact_lookups=True, fuse_norm_tail=True,
        public_precomputation=public_prep, cases=cases,
    )
