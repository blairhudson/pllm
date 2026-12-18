"""Matched serial and lookahead measurements for sustained shared feedback."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict, replace

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_sustained import NetworkSustainedFeedback, SustainedFeedbackPlan

from .shared_feedback_probe import _feedback_fixture
from .shared_layer_probe import _oracle, measure_shared_steps


def sustained_fixture(
    *, decisions: int = 16, lookahead: bool = True, reciprocal_method: str = "lookup",
    score_method: str = "standard",
) -> tuple[SustainedFeedbackPlan, np.ndarray]:
    """Widen the two-decision fixture without changing its weights or arithmetic."""
    feedback, prompt = _feedback_fixture(
        reduced_rounds=True, reciprocal_method=reciprocal_method, tight_bound=True, cancel_weight_factor=True,
    )
    layers = []
    for layer in feedback.layers:
        layers.append(replace(
            layer, capacity=max(decisions, 2), bounded_probability_mass=True,
            input_bound=layers[-1].output_bound if layers else layer.input_bound,
            attention=replace(layer.attention, score_method=score_method),
        ))
    return SustainedFeedbackPlan(replace(feedback, layers=tuple(layers)), decisions, lookahead), prompt


def sustained_oracle(plan: SustainedFeedbackPlan, prompt: np.ndarray):
    """Recompute each greedy prefix from scratch using the independent scalar floors."""
    rows = prompt
    snapshots = []
    for _ in range(plan.decisions):
        hidden = rows
        kv = []
        for layer in plan.feedback.layers:
            hidden, key, value = _oracle(layer, hidden, check_decode=False)
            kv.extend((key, value))
        i, j = plan.feedback.logits
        token = int(hidden[0, -1, j] > hidden[0, -1, i])
        snapshots.append((token, tuple(kv)))
        rows = np.concatenate((rows, plan.feedback.embeddings[None, token:token+1]), axis=1)
    return snapshots


async def measure_sustained_arm(
    link: LinkConditions, plan: SustainedFeedbackPlan, prompt: np.ndarray, *,
    truncation: str = "hybrid_tree", native_threads: int = 0,
) -> dict:
    """Measure one full request with one handshake and all material issued offline."""
    first = plan.feedback.layers[0]
    if (prompt.dtype != np.int64 or prompt.shape != (1, 1, plan.feedback.embeddings.shape[1])
            or prompt.min() < -first.input_bound or prompt.max() > first.input_bound):
        raise SharedMPCError("generated sustained prompt outside layer contract")
    schedule = plan.schedule()
    expected = sustained_oracle(plan, prompt)
    graph = json.dumps(["sustained-feedback.v1", asdict(plan), truncation],
                       sort_keys=True, default=np.ndarray.tolist)
    runners = []

    def prepare(dealer, index):
        if index == 0:
            return dealer.split(prompt, "prompt", scale=first.attention.scale)
        return (None, None)

    async def execute(parties, index, inputs):
        if index == 0:
            runners[:] = [NetworkSustainedFeedback(party, plan) for party in parties]
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(runner.run(prompt_share))
                    for runner, prompt_share in zip(runners, inputs, strict=True)
                ]
            return tuple(task.result() for task in tasks)
        except BaseException:
            for runner in runners:
                runner.cancel()
            raise

    def verify(index, results):
        start = index * plan.step_width
        stop = start + plan.step_width
        decisions = reconstruct(*results).view(np.int64)[0]
        np.testing.assert_array_equal(decisions, [token for token, _ in expected[start:stop]])
        cache = [
            reconstruct(left, right).view(np.int64)
            for left, right in zip(*(runner.cache_tensors() for runner in runners), strict=True)
        ]
        digests = []
        for count in range(start + 1, stop + 1):
            digest = hashlib.sha256()
            for tensor, reference in zip(cache, expected[count - 1][1], strict=True):
                prefix = tensor[:, :, :count]
                np.testing.assert_array_equal(prefix, reference)
                digest.update(prefix.astype("<i8").tobytes())
            digests.append(digest.hexdigest())
        rows = 3 if plan.lookahead else 1
        if any(runner.position != stop or runner.projected_rows != (rows * (index + 1),) * len(cache[::2])
               for runner in runners):
            raise SharedMPCError("measured projection work differs from sustained schedule")
        return dict(start=start, stop=stop, tokens=decisions.tolist(), rows_per_layer=rows,
                    kv_words=sum(tensor.size for tensor in cache), kv_sha256_by_decision=digests)

    try:
        metrics = await measure_shared_steps(
            link, graph, schedule, truncation, prepare, execute, verify, native_threads=native_threads,
        )
    finally:
        for runner in runners:
            runner.cancel()
    steps = metrics["steps"]
    online = sum(s["online_seconds"] for s in steps)
    preparation = sum(s["local_preparation_seconds"] for s in steps)
    return dict(
        lookahead=plan.lookahead, decisions=plan.decisions, truncation=truncation,
        tokens=[token for step in steps for token in step["tokens"]],
        kv_sha256_by_decision=[digest for step in steps for digest in step["kv_sha256_by_decision"]],
        kv_words=steps[-1]["kv_words"],
        dependent_duplex_rounds=sum(s["dependent_duplex_rounds"] for s in steps),
        directed_tcp_bytes=[sum(s["directed_tcp_bytes"][i] for s in steps) for i in (0, 1)],
        floor_elements=sum(s["material_per_party"]["masks"] for s in steps),
        key_bytes_per_party=sum(s["material_per_party"]["key_bytes"] for s in steps),
        direct_floors=sum(s["material_per_party"].get("direct_floors", 0) for s in steps),
        direct_table_bytes_per_party=sum(s["material_per_party"].get("direct_table_bytes", 0) for s in steps),
        material_body_bytes_per_party=sum(s["material_per_party"]["body_bytes"] for s in steps),
        local_preparation_seconds=preparation, online_seconds=online,
        online_decisions_per_second=plan.decisions / online,
        prep_plus_online_decisions_per_second=plan.decisions / (preparation + online),
        **metrics,
    )


async def run_shared_sustained_probe(
    *, rtt_ms: int = 30, native_threads: int = 0, reciprocal_method: str = "lookup",
    score_method: str = "standard", lookahead_only: bool = False,
    decisions: int = 16, compare_truncation: bool = False,
) -> dict:
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    link = LinkConditions(latency_ms=rtt_ms / 2)
    arms = []
    methods = ("hybrid_tree", "split_byte", "budgeted") if compare_truncation else ("hybrid_tree",)
    for lookahead in ((True,) if lookahead_only else (True, False)):
        plan, prompt = sustained_fixture(
            decisions=decisions, lookahead=lookahead, reciprocal_method=reciprocal_method, score_method=score_method,
        )
        for method in methods:
            arms.append(await measure_sustained_arm(
                link, plan, prompt, truncation=method, native_threads=native_threads,
            ))
    if any(arm[key] != arms[0][key] for arm in arms[1:] for key in ("tokens", "kv_sha256_by_decision")):
        raise SharedMPCError("sustained feedback arms disagree")
    return dict(
        schema="pllm.shared_sustained_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        reciprocal_method=reciprocal_method, score_method=score_method,
        scope="generated two-layer width-four binary decoder, local dealer, paced peer TCP only",
        checks=["every greedy decision and committed KV word", "offline one-use inventory",
                "one peer session per arm", "WAN byte ledger"],
        arms=arms,
    )
