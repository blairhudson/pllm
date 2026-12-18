"""Compare serial private feedback with exhaustive two-way causal lookahead."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict, replace

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_compact_prep import CompactPrepFormat
from pllm.runtime.shared_feedback import BinaryFeedbackPlan, run_binary_feedback
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct

from .shared_layer_probe import _fixture, _oracle, measure_shared_steps


def _feedback_fixture(*, reduced_rounds=False, reciprocal_method="newton", tight_bound=False,
                      cancel_weight_factor=False):
    base, rows = _fixture(True, reduced_attention=reduced_rounds, staircase_norm=reduced_rounds)
    base = replace(base, attention=replace(base.attention, reciprocal_method=reciprocal_method),
                   tight_attention_bound=tight_bound,
                   before_attention=replace(base.before_attention, cancel_weight_factor=cancel_weight_factor),
                   before_mlp=replace(base.before_mlp, cancel_weight_factor=cancel_weight_factor))
    first = replace(base, capacity=2, mlp=replace(base.mlp, down_scale=128))
    second = replace(base, capacity=2, input_bound=first.output_bound,
                     mlp=replace(base.mlp, gate_scale=32, up_scale=32))
    embeddings = np.array([[-20, -24, -56, 76], [-51, -33, 2, 63]], dtype=np.int64)
    return BinaryFeedbackPlan((first, second), embeddings, (2, 0)), rows[:, -1:]


def _feedback_oracle(plan, prompt):
    """Greedy prefix replay: no candidate tree, no arithmetic selector."""
    rows = prompt
    tokens = []
    for step in range(2):
        hidden = rows
        kv = []
        for layer in plan.layers:
            hidden, key, value = _oracle(layer, hidden, check_decode=bool(step))
            kv.extend((key, value))
        token = int(np.argmax(hidden[0, -1, list(plan.logits)]))
        tokens.append(token)
        if step == 0:
            rows = np.concatenate((prompt, plan.embeddings[None, token:token+1]), axis=1)
    return tokens, kv


async def _feedback_arm(link, plan, prompt, parallel, truncation="hybrid", *, shared_prefix=False,
                        native_threads=0, packet_format=None):
    bound = plan.layers[0].input_bound
    if (prompt.dtype != np.int64 or prompt.shape != (1, 1, plan.embeddings.shape[1])
            or prompt.min() < -bound or prompt.max() > bound):
        raise SharedMPCError("generated feedback prompt outside layer contract")
    expected, cache = _feedback_oracle(plan, prompt)
    graph = json.dumps([asdict(plan), parallel, shared_prefix, truncation], sort_keys=True, default=np.ndarray.tolist)

    def prepare(dealer, index):
        return dealer.split(prompt, "prompt", scale=plan.layers[0].attention.scale)

    async def execute(parties, index, shares):
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(run_binary_feedback(p, plan, x, parallel=parallel, shared_prefix=shared_prefix))
                     for p, x in zip(parties, shares, strict=True)]
        return [t.result() for t in tasks]

    def verify(index, results):
        a, b = results
        tokens = reconstruct(a.tokens, b.tokens).view(np.int64)
        np.testing.assert_array_equal(tokens, [expected])
        digest = hashlib.sha256()
        for x, y, reference in zip(a.kv, b.kv, cache, strict=True):
            actual = reconstruct(x, y).view(np.int64)
            np.testing.assert_array_equal(actual, reference)
            digest.update(actual.astype("<i8").tobytes())
        return dict(tokens=tokens[0].tolist(), kv_sha256=digest.hexdigest(),
                    kv_words=sum(t.size for t in cache), rows_per_layer=3 if shared_prefix else 4 if parallel else 2)

    metrics = await measure_shared_steps(
        link, graph, [plan.schedule(parallel, shared_prefix=shared_prefix)], truncation, prepare, execute, verify,
        native_threads=native_threads, packet_format=packet_format,
    )
    return dict(parallel=parallel, shared_prefix=shared_prefix, truncation=truncation, **metrics)


async def run_shared_feedback_probe(*, rtt_ms: int = 30, compare_rounds: bool = False,
                                    compare_lookup: bool = False, native_threads: int = 0) -> dict:
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    if compare_lookup and compare_rounds:
        raise ValueError("choose one feedback comparison")
    link = LinkConditions(latency_ms=rtt_ms / 2)
    arms = []
    if compare_lookup:
        # Hold arithmetic and link fixed. Include serial replay and compact
        # prompt controls so the effect of each change is visible.
        variants = [
            (True, "newton", False, True, False),
            (True, "lookup", False, True, False),
            (True, "lookup", True, True, False),
            (True, "lookup", True, True, True),
            (True, "lookup", True, False, False),
        ]
    else:
        variants = [(reduced, "newton", False, parallel, False)
                    for reduced in ((False, True) if compare_rounds else (False,))
                    for parallel in (False, True)]
    async def measure(reduced, reciprocal, tight, parallel, compact, *, cancel=False, packet=None,
                      threads=native_threads):
        plan, prompt = _feedback_fixture(reduced_rounds=reduced, reciprocal_method=reciprocal,
                                         tight_bound=tight, cancel_weight_factor=cancel)
        method = "hybrid_tree" if reduced else "hybrid"
        arm = await _feedback_arm(link, plan, prompt, parallel, method, shared_prefix=compact,
                                  native_threads=threads, packet_format=packet)
        arms.append(dict(reduced_attention=reduced, staircase_norm=reduced, reciprocal_method=reciprocal,
                         tight_bound=tight, cancel_weight_factor=cancel, **arm))

    for variant in variants:
        await measure(*variant)
    if compare_lookup:
        shared = (True, "lookup", True, True, True)
        if native_threads:
            await measure(*shared, cancel=True, threads=0)
        await measure(*shared, cancel=True)
        await measure(*shared, cancel=True, packet=CompactPrepFormat())
        await measure(*shared, cancel=True, packet=CompactPrepFormat(seeded=True, packed_controls=True))
    if any(arm["steps"][0][key] != arms[0]["steps"][0][key]
           for arm in arms[1:] for key in ("tokens", "kv_sha256")):
        raise SharedMPCError("feedback arms disagree")
    return dict(schema="pllm.shared_feedback_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
                scope="generated two-layer width-four binary decoder, local dealer, paced peer TCP only",
                checks=["greedy integer prefix replay", "selected KV in both layers",
                        "material consumption", "WAN byte ledger"], arms=arms)
