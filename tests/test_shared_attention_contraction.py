"""Exact contraction work, material, and resident attention integration."""

import asyncio
import hashlib
from dataclasses import replace
from math import prod
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_kv_probe import _INPUT_BOUND, _fixture, _slice, attention_oracle
from pllm.metrics.shared_vocabulary_cycle_probe import _issue_wide_steps, _wide_schedule
from pllm.metrics.shared_vocabulary_probe import _VocabularyFeedbackExecution, _feedback_oracle
from pllm.runtime.shared_attention import NetworkSharedKVAttention
from pllm.runtime.shared_attention_capacity import key_reduced_vocabulary_plan
from pllm.runtime.shared_contraction import MatrixProduct, multiply_matrix
from pllm.runtime.shared_cycle_wide import packetize_wide_preparation
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_session import SessionStatus
from pllm.runtime.shared_vocabulary_boolean import boolean_vocabulary_plan
from pllm.runtime.shared_wide import prepare_wide_steps

from test_shared_attention_capacity import _plans
from test_shared_vocabulary_staircase_fusion import _compressed_response
from test_shared_wide_truncation import _parties


def _contract(plan):
    return replace(plan, layers=tuple(
        replace(layer, attention=replace(layer.attention, contracted_products=True))
        for layer in plan.layers
    ))


def test_long_attention_contractions_charge_exact_expanded_body():
    plan = _compressed_response(44)
    plan = boolean_vocabulary_plan(
        replace(plan, decisions=64, layers=tuple(replace(layer, capacity=64) for layer in plan.layers)), levels=8,
    )
    contracted = _contract(plan)
    options = dict(dense_split_tables=True, dense_short_tables=True)
    baseline = quote_vocabulary_graph_scale(plan, **options)
    trial = quote_vocabulary_graph_scale(contracted, **options)
    assert set(baseline["binding"]) == {"floor_elements", "key_bytes", "body_bytes"}
    assert set(trial["binding"]) == {"floor_elements", "key_bytes"}
    before = baseline["minimum_key"]["total"]
    after = trial["minimum_key"]["total"]
    assert before["body_bytes"] - after["body_bytes"] == 3_805_552
    assert after["body_bytes"] == 6_868_612
    assert after["key_bytes"] == before["key_bytes"]
    assert after["floor_elements"] == before["floor_elements"]
    assert after["exchanges"] == before["exchanges"]
    assert contracted.graph_fingerprint() != plan.graph_fingerprint()


@pytest.mark.asyncio
@pytest.mark.parametrize("limited", [False, True])
async def test_ring_contraction_masks_wrap_once_and_keep_work_cap(limited):
    spec = MatrixProduct((2,), 4, 6, 5)
    slots, _ = exact_probe_schedule((("unused", (1,), 16),), "hybrid_tree")
    prepared = prepare_wide_steps(uuid4().hex, "a" * 64, ((slots, {"matrix": spec}),))
    assert spec.opening_shape[0] < spec.work_elements
    cap = spec.work_elements - int(limited)
    parties = _parties(prepared, elements=cap)
    dealer = prepared.dealer
    left = np.arange(prod(spec.left_shape), dtype=np.uint64).reshape(spec.left_shape) - np.uint64(25)
    right = np.arange(prod(spec.right_shape), dtype=np.uint64).reshape(spec.right_shape) << np.uint64(60)
    a = dealer.split(left, "left", scale=16)
    b = dealer.split(right, "right", scale=8)
    try:
        if limited:
            with pytest.raises(SharedMPCError, match="exceeds peer opening limits"):
                await multiply_matrix(parties[0], a[0], b[0], "matrix", spec)
            assert parties[0].peer.state.status is SessionStatus.ABORTED
            assert parties[0].peer.stats.sent_frames == parties[0].runtime.stats.opened_elements == 0
            assert prepared.inventories[0].remaining == 0
            return
        output = await asyncio.gather(*(multiply_matrix(party, x, y, "matrix", spec)
                                        for party, x, y in zip(parties, a, b, strict=True)))
        expected = np.array([
            [[sum(int(x) * int(y) for x, y in zip(row, col, strict=True)) % (1 << 64)
              for col in matrix_b.T] for row in matrix_a]
            for matrix_a, matrix_b in zip(left, right, strict=True)
        ], dtype=np.uint64)
        np.testing.assert_array_equal(reconstruct(*output), expected)
        for party, share in zip(parties, output, strict=True):
            assert share.scale == 128
            assert party.runtime.stats.opened_elements == spec.opening_shape[0]
            assert party.peer.stats.sent_frames == party.runtime.stats.multiplication_rounds == 1
        with pytest.raises(SharedMPCError, match="unavailable or consumed"):
            await multiply_matrix(parties[0], a[0], b[0], "matrix", spec)
        assert parties[0].peer.state.status is SessionStatus.ABORTED
        assert prepared.inventories[0].remaining == 0
        assert parties[0].peer.stats.sent_frames == 1
    finally:
        await asyncio.gather(*(party.close() for party in parties))


@pytest.mark.asyncio
async def test_tiled_grouped_attention_keeps_prefill_decode_and_resident_kv_exact():
    baseline, hidden = _fixture(6)
    plan = replace(baseline, key_tile_size=2, contracted_products=True)
    expected, key, value, _ = attention_oracle(plan, hidden)
    steps = ((0, 3), (3, 4), (4, 5), (5, 6))
    stages = []
    for start, stop in steps:
        ops = plan.operations("layer", batch=1, query_tokens=stop - start, key_tokens=stop)
        slots, _ = exact_probe_schedule(tuple((op.operation_id, op.shape, op.shift) for op in ops if op.shift),
                                        "hybrid_tree")
        products = {op.operation_id: op.contraction or op.shape for op in ops if not op.shift}
        assert all(prod(op.shape) == op.contraction.work_elements for op in ops if op.contraction)
        stages.append((slots, products))
    prepared = prepare_wide_steps(uuid4().hex, "a" * 64, stages)
    parties = _parties(prepared, elements=16_384, max_payload_bytes=128 << 10)
    runners = tuple(NetworkSharedKVAttention(party, plan, prefix="layer", maximum_tokens=6)
                    for party in parties)
    shares = prepared.dealer.split(hidden, "hidden", scale=plan.scale)
    try:
        await asyncio.gather(*(party.peer.handshake() for party in parties))
        for start, stop in steps:
            output = await asyncio.gather(*(runner.run(_slice(share, start, stop), position=start,
                                                       hidden_bound=_INPUT_BOUND)
                                            for runner, share in zip(runners, shares, strict=True)))
            np.testing.assert_array_equal(reconstruct(*output).view(np.int64), expected[..., start:stop, :])
            for pair, reference in zip(zip(*(runner.cache_tensors() for runner in runners), strict=True),
                                       (key, value), strict=True):
                np.testing.assert_array_equal(reconstruct(*pair).view(np.int64), reference[..., :stop, :])
            assert all(runner.position == runner.projected_rows == stop for runner in runners)
        assert all(inventory.remaining == 0 for inventory in prepared.inventories)
    finally:
        await asyncio.gather(*(party.close() for party in parties))


@pytest.mark.asyncio
async def test_delivered_probability_contraction_preserves_full_feedback():
    original, baseline, prompt = _plans(5, candidates=32)
    plan = _contract(key_reduced_vocabulary_plan(baseline, boolean_layers=(0,)))
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    schedule = _wide_schedule(plan, digest)
    issued, steps = _issue_wide_steps(
        digest, schedule,
        packed_split_operations=plan.packed_split_operations(), packed_split_two_exchange=True,
    )
    packets = packetize_wide_preparation(issued, lookups=schedule[1])
    execution = _VocabularyFeedbackExecution(plan, tuple(_feedback_oracle(original, prompt)))
    inventories, parties = [], ()
    try:
        for role, packet in enumerate(packets):
            packet.stage(issued.admission.session_id, role)
            packet.prepare_offline()
            inventories.append(packet.take_inventory())
        prepared = replace(
            issued, inventories=tuple(inventories),
            dependent_duplex_rounds=sum(step["dependent_duplex_rounds"] for step in steps),
            inventory_entries_per_party=sum(step["inventory_entries"] for step in steps),
        )
        parties = _parties(prepared, elements=16_384, max_payload_bytes=128 << 10)
        shares = issued.dealer.split(prompt, "prompt", scale=plan.vocabulary.embedding_scale)
        for index, step in enumerate(steps):
            before = tuple(party.peer.stats.sent_frames for party in parties)
            execution.verify(index, await execution.execute(parties, index, shares))
            assert all(party.peer.stats.sent_frames - frames == step["dependent_duplex_rounds"]
                       for party, frames in zip(parties, before, strict=True))
            shares = (None, None)
        assert all(inventory.remaining == 0 for inventory in inventories)
    finally:
        execution.cancel()
        await asyncio.gather(*(party.close() for party in parties))
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()
