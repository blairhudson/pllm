"""Measure one-ahead preparation of independent shared feedback responses."""

from __future__ import annotations

import asyncio
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from time import perf_counter

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_feedback import run_binary_feedback
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct

from .shared_feedback_probe import _feedback_fixture, _feedback_oracle
from .shared_layer_probe import execute_shared_steps, prepare_shared_steps


async def _run_arm(pair_count, prepare, execute, *, overlap):
    pairs = []
    origin = perf_counter()

    def now():
        return perf_counter() - origin

    def prepare_pair():
        started = now()
        prepared = prepare()
        return prepared, started, now()

    # Both arms use the same single preparation worker. At most one submitted
    # future and one executing response exist at any instant.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="shared-pair-prep") as worker:
        current = pending = None
        try:
            pending = worker.submit(prepare_pair)
            for index in range(pair_count):
                wait_started = now()
                current, prepare_started, ready = await asyncio.wrap_future(pending)
                pending = None
                has_next = index + 1 < pair_count
                if overlap and has_next:
                    pending = worker.submit(prepare_pair)
                execution_started = now()
                session_id = current.commitment.session_id
                metrics, (online_started, online_finished) = await execute(current, now)
                current.cancel()
                current = None
                completed = now()
                previous_online_overlap = 0.0
                if pairs:
                    previous = pairs[-1]["timeline_seconds"]
                    previous_online_overlap = max(
                        0.0, min(ready, previous["online_finished"]) - max(prepare_started, previous["online_started"]),
                    )
                pairs.append(dict(
                    pair=index + 1, session_id=session_id,
                    preparation_wall_seconds=ready - prepare_started,
                    execution_wall_seconds=completed - execution_started,
                    inventory_stall_seconds=max(0.0, ready - wait_started),
                    preparation_overlap_with_previous_online_seconds=previous_online_overlap,
                    timeline_seconds=dict(
                        prepare_started=prepare_started, ready=ready, inventory_wait_started=wait_started,
                        execution_started=execution_started, online_started=online_started,
                        online_finished=online_finished, completed=completed,
                    ),
                    **metrics,
                ))
                if not overlap and has_next:
                    pending = worker.submit(prepare_pair)
        finally:
            if current is not None:
                current.cancel()
            # Native work already running cannot be interrupted. Join it and
            # retire any READY result before returning, including on cancellation.
            if pending is not None and not pending.cancel() and pending.exception() is None:
                pending.result()[0].cancel()
    wall = now()
    return dict(
        mode="overlap" if overlap else "serial", wall_seconds=wall,
        cold_seconds=pairs[0]["timeline_seconds"]["execution_started"],
        first_pair_completed_seconds=pairs[0]["timeline_seconds"]["completed"],
        drain_seconds=wall - pairs[-2]["timeline_seconds"]["completed"],
        inter_pair_stall_seconds=sum(pair["inventory_stall_seconds"] for pair in pairs[1:]),
        preparation_overlap_with_previous_online_seconds=sum(
            pair["preparation_overlap_with_previous_online_seconds"] for pair in pairs
        ),
        pairs=pairs,
    )


async def run_shared_overlap_probe(*, pairs: int = 4, rtt_ms: int = 30, native_threads: int = 4) -> dict:
    """Hold graph, preparation and transport fixed; vary only when the next pair is issued."""
    integer(pairs, "pairs", minimum=2, maximum=16)
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    link = LinkConditions(latency_ms=rtt_ms / 2)
    plan, prompt = _feedback_fixture(
        reduced_rounds=True, reciprocal_method="lookup", tight_bound=True, cancel_weight_factor=True,
    )
    expected, cache = _feedback_oracle(plan, prompt)
    truncation = "hybrid_tree"
    graph = json.dumps([asdict(plan), True, True, truncation], sort_keys=True, default=np.ndarray.tolist)
    schedules = [plan.schedule(True, shared_prefix=True)]

    def share_prompt(dealer, _):
        return dealer.split(prompt, "prompt", scale=plan.layers[0].attention.scale)

    def prepare():
        return prepare_shared_steps(graph, schedules, truncation, share_prompt, native_threads=native_threads)

    async def execute_pair(prepared, now):
        async def execute(parties, _, shares):
            nonlocal online_started, online_finished
            online_started = now()
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(run_binary_feedback(party, plan, share, parallel=True, shared_prefix=True))
                    for party, share in zip(parties, shares, strict=True)
                ]
            online_finished = now()
            return [task.result() for task in tasks]

        online_started = online_finished = None
        metrics = await execute_shared_steps(link, prepared, execute, verify)
        return metrics, (online_started, online_finished)

    def verify(_, results):
        left, right = results
        tokens = reconstruct(left.tokens, right.tokens).view(np.int64)
        np.testing.assert_array_equal(tokens, [expected])
        digest = hashlib.sha256()
        for a, b, reference in zip(left.kv, right.kv, cache, strict=True):
            actual = reconstruct(a, b).view(np.int64)
            np.testing.assert_array_equal(actual, reference)
            digest.update(actual.astype("<i8").tobytes())
        return dict(tokens=tokens[0].tolist(), kv_sha256=digest.hexdigest(), kv_words=sum(t.size for t in cache))

    arms = [await _run_arm(pairs, prepare, execute_pair, overlap=overlap) for overlap in (False, True)]
    rows = [pair for arm in arms for pair in arm["pairs"]]
    if len({pair["session_id"] for pair in rows}) != len(rows):
        raise SharedMPCError("overlap probe reused a response session")
    parity_fields = ("tokens", "kv_sha256", "kv_words", "dependent_duplex_rounds", "directed_tcp_bytes",
                     "material_per_party", "inventory_entries")
    first = rows[0]["steps"][0]
    if any(pair["steps"][0][key] != first[key] for pair in rows for key in parity_fields):
        raise SharedMPCError("overlap probe changed feedback results, protocol work or material")
    return dict(
        schema="pllm.shared_overlap_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        scope="independent generated binary feedback pairs, local dealer, paced online peer TCP only",
        fixture="two width-four layers, exact hybrid-tree, tight reciprocal lookup, shared prompt, factor cancellation",
        native_threads=native_threads, independent_sessions=len(rows),
        checks=["integer greedy replay", "selected KV in both layers", "matched online and material ledgers",
                "unique response sessions"],
        serial_minus_overlap_seconds=arms[0]["wall_seconds"] - arms[1]["wall_seconds"],
        arms=arms,
    )
