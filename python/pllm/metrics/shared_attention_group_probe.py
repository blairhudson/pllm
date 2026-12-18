"""Matched SDK evidence for equal-score probability aggregation."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from math import prod
from time import perf_counter

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_attention import NetworkSharedAttention
from pllm.runtime.shared_attention_reuse import PrefixAttentionRows
from pllm.runtime.shared_cycle_wide import CycleLookups
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_indexed import IntervalIndexedLookup
from pllm.runtime.shared_lookup_compact import _PublicFeedbackScores
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_norm_probe import exact_probe_schedule, norm_oracle, party_truncation
from pllm.runtime.shared_session import SharedSessionCommitment

from .shared_context_probe import reuse_prefix_attention
from .shared_cycle_probe import _cycle_demand, _execute_row, _wide_packets
from .shared_kv_probe import attention_oracle
from .shared_layer_probe import _PreparedSharedSteps, execute_shared_steps
from .shared_sustained_probe import sustained_fixture, sustained_oracle


def _fixture(decisions):
    plan, prompt = sustained_fixture(decisions=decisions, score_method="fusion", reciprocal_method="indexed")
    return replace(reuse_prefix_attention(plan), compact_lookups=True), prompt


def _group_schedule(schedule, scores, *, stop, attention):
    group = None if scores is None or stop == 2 else scores.group(PrefixAttentionRows(stop))
    if group is None:
        return schedule
    return group.schedule(
        *schedule, prefix=f"layer0.{stop}.attention", width=attention.width, key_tile_size=attention.key_tile_size,
    )


def _wide_stage(floors, products):
    slots, carries = exact_probe_schedule(floors, "hybrid_tree")
    return slots, products, carries


def _request_schedule(plan):
    lookups = []
    return [_wide_stage(*stage) for stage in plan.schedule(lookup_stages=lookups)], lookups


def _demand(stages, lookups):
    demand = _cycle_demand(stages, lookups)
    lookup_elements = sum(slot.elements for stage in lookups for slot in stage)
    return dict(
        floor_elements=demand["floor_elements"] - lookup_elements, lookup_elements=lookup_elements,
        total_floor_and_lookup_elements=demand["floor_elements"], opening_limit=demand["floor_element_limit"],
        key_limit_per_holder=demand["key_limit_per_party"], body_limit_per_holder=8 << 20,
        lookup_key_bytes_per_holder=demand["lookup_key_bytes_per_party"],
        lookup_body_bytes_per_holder=sum(slot.body_bytes for stage in lookups for slot in stage),
        core_triple_elements=sum(prod(shape) for _, products, _ in stages for shape in products.values()),
        probability_floor_elements=sum(
            prod(slot.shape) for floors, _, _ in stages for slot in floors
            if slot.operation_id.endswith(".attention.probability_truncate")
        ),
    )


@contextmanager
def _prepare(digest, stages, lookups):
    binding = CycleLookups.bind(digest, lookups, stages)
    began = perf_counter()
    admission, packets, steps, body = _wide_packets(digest, stages, method="fused", lookups=binding)
    issued = perf_counter()
    inventories, holders = [], []
    entries = sum(step["inventory_entries"] for step in steps)
    rounds = sum(step["dependent_duplex_rounds"] for step in steps)
    discarded = sum(step["packed_point_key_bytes_per_party"] for step in steps)
    try:
        for party, packet in enumerate(packets):
            start = perf_counter()
            packet.stage(admission.session_id, party)
            ready = packet.prepare_offline()
            inventory = packet.take_inventory()
            inventories.append(inventory)
            if ready.array_bytes + ready.point_key_body_bytes + discarded != body or inventory.remaining != entries:
                raise SharedMPCError("grouped attention packet differs from admission or READY inventory")
            holders.append(dict(
                encoded_bytes=packet.encoded.encoded_bytes, ready_bytes=ready.body_bytes,
                expansion_seconds=perf_counter() - start,
            ))
        commitment = SharedSessionCommitment(
            admission.session_id, "shared-attention-group-probe", digest, admission.graph_digest, digest,
            tuple(hashlib.sha256(role).hexdigest() for role in (b"anchor", b"worker")), rounds,
            admission.schedule_digest,
        )
        yield commitment, tuple(inventories), steps, dict(
            dealer_issue_and_encode_seconds=issued - began, holders=holders, inventory_entries=entries,
            key_bytes_per_holder=admission.per_party_key_bytes + binding.key_bytes,
            body_bytes_per_holder=body, exchanges=rounds,
        )
    finally:
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()
        if any(inventory.remaining for inventory in inventories) or any(packet.retained_body_bytes for packet in packets):
            raise SharedMPCError("grouped attention packet or inventory did not retire")


async def _request(plan, prompt, *, threads):
    stages, lookups = _request_schedule(plan)
    demand = _demand(stages, lookups)
    if demand["total_floor_and_lookup_elements"] > demand["opening_limit"]:
        return dict(demand, status="preparation_refused", reason="exact session exceeds aggregate opening budget"), None
    graph = json.dumps(["shared-attention-group-probe.v1", asdict(plan)], sort_keys=True, default=np.ndarray.tolist)
    digest = hashlib.sha256(graph.encode()).hexdigest()
    expected = sustained_oracle(plan, prompt)
    with _prepare(digest, stages, lookups) as (commitment, inventories, steps, costs):
        prompt_shares = ReferenceDealer(commitment.session_id).split(
            prompt, "prompt", scale=plan.feedback.layers[0].attention.scale,
        )
        prepared = _PreparedSharedSteps(
            commitment, costs["inventory_entries"], party_truncation("hybrid_tree"), threads,
            steps, (inventories, [prompt_shares, *((None, None) for _ in steps[1:])]),
        )
        try:
            execution = await _execute_row(LinkConditions(latency_ms=15), plan, expected, prepared)
        finally:
            prepared.cancel()
    return dict(demand, status="measured", **costs), dict(
        handshake_seconds=execution["handshake_seconds"], handshake_bytes=execution["handshake_bytes"],
        online_seconds=sum(step["online_seconds"] for step in steps),
        directed_tcp_bytes=[sum(step["directed_tcp_bytes"][i] for step in steps) for i in (0, 1)],
        tokens=[token for step in steps for token in step["tokens"]],
        kv_sha256_by_decision=[digest for step in steps for digest in step["kv_sha256_by_decision"]],
        final_kv_words=steps[-1]["kv_words"], depleted_entries_by_party=execution["depleted_entries_by_party"],
        peers_closed=execution["peers_closed"], wan=execution["wan"],
    )


def _component_inputs(layer, embeddings, prompt, stop):
    attention = layer.attention
    layout = PrefixAttentionRows(stop)
    # Both candidate branches share a private prompt and deterministic test
    # history. The oracle independently evaluates each complete visible prefix.
    history = np.concatenate((prompt[0], embeddings[(np.arange(stop - 3) % 2)]))
    branches = [
        norm_oracle(np.concatenate((history, embeddings[[0, candidate]])), layer.before_attention, True)[0]
        for candidate in (0, 1)
    ]
    left, right = [attention_oracle(attention, rows[None]) for rows in branches]
    expected = np.stack((left[0][:, :, -2], left[0][:, :, -1], right[0][:, :, -1]), axis=2)
    projection = attention.projection
    rows = np.stack((branches[0][-2], branches[0][-1], branches[1][-1]))
    query_width = attention.query_heads * attention.width
    query = ((rows @ projection.coefficients[:query_width].T) * projection.row_multipliers[:query_width]
             // projection.scale)
    query = query.reshape(1, 3, attention.query_heads, attention.width).transpose(0, 2, 1, 3)
    cache = [
        layout.expand_kv(np.concatenate((first[:, :, -2:], second[:, :, -1:]), axis=2), first[:, :, :-2])
        for first, second in zip(left[1:3], right[1:3], strict=True)
    ]
    return (query, *cache), expected


async def _component(plan, prompt, scores, *, threads, on_parties=None):
    stop = plan.decisions
    layer = plan.feedback.layers[0]
    attention = layer.attention
    prefix = f"layer0.{stop}.attention"
    lookups = []
    operations = attention.operations(
        "layer0", batch=2, query_tokens=2, key_tokens=stop, hidden_bound=layer.bounds[0], reuse_attention=True,
    )
    floors, products = [], {}
    for operation in operations:
        if operation.fusion is not None:
            lookups.append(operation.fusion if scores is None else scores.slot(operation.fusion))
        elif operation.indexed is not None:
            lookups.append(IntervalIndexedLookup.from_dense(operation.indexed))
        elif operation.operation_id.startswith(f"{prefix}."):
            if operation.shift:
                floors.append((operation.operation_id, operation.shape, operation.shift))
            else:
                products[operation.operation_id] = operation.shape
    stages = [_wide_stage(*_group_schedule((floors, products), scores, stop=stop, attention=attention))]
    inputs, expected = _component_inputs(layer, plan.feedback.embeddings, prompt, stop)
    bound = attention.projection.output_bound(layer.bounds[0])
    layout = PrefixAttentionRows(stop)
    digest = hashlib.sha256(repr((stop, stages, lookups)).encode()).hexdigest()

    async def execute(parties, _index, shares):
        if on_parties is not None:
            on_parties(parties)
        async with asyncio.TaskGroup() as tasks:
            results = [tasks.create_task(NetworkSharedAttention(
                party, scale=attention.scale, prefix=prefix, probability_scale=attention.probability_scale,
                key_tile_size=attention.key_tile_size, reduced_rounds=attention.reduced_rounds,
                reciprocal_method=attention.reciprocal_method, score_method=attention.score_method,
                _compact_indexed=True, _public_feedback_scores=scores,
                fused_raw_bound=attention.fused_raw_bound(layer.bounds[0], layer.bounds[0]),
            ).run(*share, query_bound=bound, key_bound=bound, value_bound=bound, prefix_rows=layout))
                for party, share in zip(parties, shares, strict=True)]
        return tuple(task.result() for task in results)

    def verify(_index, shares):
        output = reconstruct(*shares).view(np.int64)
        np.testing.assert_array_equal(output, expected)
        return dict(oracle_words=expected.size, output_sha256=hashlib.sha256(output.astype("<i8").tobytes()).hexdigest())

    with _prepare(digest, stages, [lookups]) as (commitment, inventories, steps, costs):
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
    return dict(demand=_demand(stages, [lookups]), preparation=costs, **measured)


async def run_shared_attention_group_probe(*, threads: int = 4) -> dict:
    """Measure local preparation and WAN execution for matched sustained plans."""
    integer(threads, "threads", minimum=0, maximum=8)
    arms = []
    with ExitStack() as scope:
        if threads:
            scope.enter_context(native_point_preparation(threads=threads))
            scope.enter_context(NativeArithmeticExecutor(threads=threads).activate())
            scope.enter_context(NativeScoreExecutor(threads=threads).activate())
        for decisions in (32, 48):
            baseline, prompt = _fixture(decisions)
            matched = []
            for grouped in (False, True):
                plan = replace(baseline, aggregate_equal_scores=grouped)
                scores = _PublicFeedbackScores.certify(plan.feedback, aggregate_equal_scores=grouped)
                if scores is None:
                    raise SharedMPCError("matched attention fixture lacks an equal-score certificate")
                request, online = await _request(plan, prompt, threads=threads)
                component = await _component(plan, prompt, scores, threads=threads)
                matched.append(dict(
                    decisions=decisions, grouped=grouped, request_local=request, request_online=online,
                    component=component,
                ))
            if matched[0]["component"]["steps"][0]["output_sha256"] != matched[1]["component"]["steps"][0]["output_sha256"]:
                raise SharedMPCError("matched attention arms produced different outputs")
            arms.extend(matched)
    return dict(
        schema="pllm.shared_attention_group_probe.v1", native_threads=threads,
        scope="local preparation, admitted sustained peer execution and isolated final-step attention on shaped WAN",
        rtt_ms=30, conditions=BENCHMARK_WAN.to_spec(), arms=arms,
    )
