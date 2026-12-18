"""Matched measurements of certified prompt-column QK reuse."""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import ExitStack
from dataclasses import replace
from math import prod

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_attention import NetworkSharedAttention
from pllm.runtime.shared_attention_reuse import PrefixAttentionRows
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_lookup_compact import _PublicFeedbackScores
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_norm_probe import party_truncation
from pllm.runtime.shared_score_fusion import ScoreFloorFusion

from .shared_attention_group_probe import (
    _component_inputs,
    _demand,
    _fixture,
    _prepare,
    _request,
    _request_schedule,
)
from .shared_layer_probe import _PreparedSharedSteps, execute_shared_steps


def _attention_work(stages, lookups):
    products = {name: shape for _, pairs, _ in stages for name, shape in pairs.items()}
    qk = sum(prod(shape) for name, shape in products.items() if ".attention.qk." in name)
    triples = sum(prod(shape) for name, shape in products.items() if ".attention." in name)
    floors = sum(
        prod(slot.shape) for slots, _, _ in stages for slot in slots if ".attention." in slot.operation_id
    )
    tables = sum(
        slot.elements for slots in lookups for slot in slots
        if ".attention." in slot.operation_id or isinstance(slot, ScoreFloorFusion)
    )
    return dict(
        qk_triples=qk, attention_core_triples=triples, attention_floor_lanes=floors,
        attention_lookup_lanes=tables, qk_triple_bytes_per_party=24 * qk,
    )


async def measure_branch_reuse_component(plan, prompt, *, threads, on_parties=None):
    """Execute first-layer final-window attention with independent full-prefix parity."""
    stop = plan.decisions
    layer = plan.feedback.layers[0]
    attention = layer.attention
    prefix = f"layer0.{stop}.attention"
    scores = _PublicFeedbackScores.certify(plan.feedback, aggregate_equal_scores=plan.aggregate_equal_scores)
    if stop < 4 or scores is None:
        raise SharedMPCError("branch-reuse component requires certified continuing feedback")
    stages, lookup_stages = _request_schedule(plan)
    floors, products, carries = stages[-1]
    component = [(
        tuple(slot for slot in floors if slot.operation_id.startswith(f"{prefix}.")),
        {name: shape for name, shape in products.items() if name.startswith(f"{prefix}.")},
        {name: shape for name, shape in carries.items() if name.startswith(f"{prefix}.")},
    )]
    prompt_score, *other_slots = lookup_stages[-1]
    if not isinstance(prompt_score, ScoreFloorFusion) or not prompt_score.operation_id.startswith("score.feedback."):
        raise SharedMPCError("first-layer component lacks its certified prompt score slot")
    lookups = [(prompt_score, *(slot for slot in other_slots if slot.operation_id.startswith(f"{prefix}.")))]
    inputs, expected = _component_inputs(layer, plan.feedback.embeddings, prompt, stop)
    layout = PrefixAttentionRows(stop)
    bound = attention.projection.output_bound(layer.bounds[0])
    digest = hashlib.sha256(repr(("branch-reuse.v1", component, lookups)).encode()).hexdigest()

    async def execute(parties, _index, shares):
        if on_parties is not None:
            on_parties(parties)
        async with asyncio.TaskGroup() as tasks:
            results = [tasks.create_task(NetworkSharedAttention(
                party, scale=attention.scale, prefix=prefix, probability_scale=attention.probability_scale,
                key_tile_size=attention.key_tile_size, reduced_rounds=attention.reduced_rounds,
                reciprocal_method=attention.reciprocal_method, score_method=attention.score_method,
                _compact_indexed=True, _public_feedback_scores=scores, _prune_certified_qk=plan.prune_certified_qk,
                fused_raw_bound=attention.fused_raw_bound(layer.bounds[0], layer.bounds[0]),
            ).run(*share, query_bound=bound, key_bound=bound, value_bound=bound, prefix_rows=layout))
                for party, share in zip(parties, shares, strict=True)]
        return tuple(task.result() for task in results)

    def verify(_index, shares):
        output = reconstruct(*shares).view(np.int64)
        np.testing.assert_array_equal(output, expected)
        return dict(oracle_words=expected.size, output_sha256=hashlib.sha256(output.astype("<i8").tobytes()).hexdigest())

    with _prepare(digest, component, lookups) as (commitment, inventories, steps, costs):
        dealer = ReferenceDealer(commitment.session_id)
        shares = [dealer.split(value, name, scale=attention.scale)
                  for value, name in zip(inputs, ("query", "key", "value"), strict=True)]
        prepared = _PreparedSharedSteps(
            commitment, costs["inventory_entries"], party_truncation("hybrid_tree"), threads,
            steps, (inventories, [tuple(zip(*shares, strict=True))]),
        )
        try:
            measured = await execute_shared_steps(LinkConditions(latency_ms=15), prepared, execute, verify)
        finally:
            prepared.cancel()
    return dict(demand=_demand(component, lookups), work=_attention_work(component, lookups), preparation=costs, **measured)


async def run_shared_branch_reuse_probe(*, threads: int = 4) -> dict:
    """Measure matched SDK requests and final attention on the same shaped links."""
    integer(threads, "threads", minimum=0, maximum=8)
    cases = []
    with ExitStack() as scope:
        if threads:
            scope.enter_context(native_point_preparation(threads=threads))
            scope.enter_context(NativeArithmeticExecutor(threads=threads).activate())
            scope.enter_context(NativeScoreExecutor(threads=threads).activate())
        for decisions in (32, 48):
            baseline, prompt = _fixture(decisions)
            arms = []
            for prune in (False, True):
                plan = replace(
                    baseline, precompute_embeddings=True, aggregate_equal_scores=True, prune_certified_qk=prune,
                )
                stages, lookups = _request_schedule(plan)
                request, online = await _request(plan, prompt, threads=threads)
                component = await measure_branch_reuse_component(plan, prompt, threads=threads)
                arms.append(dict(
                    prune_certified_qk=prune, request_work=_attention_work(stages, lookups),
                    request_preparation=request, request_online=online, final_attention=component,
                ))
            baseline_arm, pruned_arm = arms
            if baseline_arm["request_online"] is not None:
                for field in ("tokens", "kv_sha256_by_decision"):
                    if baseline_arm["request_online"][field] != pruned_arm["request_online"][field]:
                        raise SharedMPCError("pruned QK request changed tokens or KV")
            if (baseline_arm["final_attention"]["steps"][0]["output_sha256"]
                    != pruned_arm["final_attention"]["steps"][0]["output_sha256"]):
                raise SharedMPCError("pruned QK component changed exact output")
            cases.append(dict(decisions=decisions, arms=arms))
    return dict(
        schema="pllm.shared_branch_reuse_probe.v1", native_threads=threads,
        scope="local dealer and holder preparation, shaped peer execution",
        rtt_ms=30, conditions=BENCHMARK_WAN.to_spec(), cases=cases,
    )
