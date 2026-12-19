"""Delivered Boolean selector parity, material accounting and retirement."""

import asyncio
import hashlib
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import _issue_wide_steps, _wide_schedule
from pllm.metrics.shared_vocabulary_probe import _VocabularyFeedbackExecution, _feedback_oracle
from pllm.runtime.shared_boolean_comparison import BooleanCarryComparison
from pllm.runtime.shared_cycle_wide import CycleLookups, packetize_wide_preparation
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import SharedMPCError, SharedTensor, reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_output import reconstruct_token
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection
from pllm.runtime.shared_vocabulary import PrivateVocabularyPlan
from pllm.runtime.shared_vocabulary_boolean import boolean_vocabulary_plan
from pllm.runtime.shared_vocabulary_capacity import capacity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_long import prefix_bound_vocabulary_plan
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan
from pllm.runtime.shared_wide import prepare_wide_steps

from test_shared_wide_truncation import _parties


_DIGEST = "a" * 64
_OPERATION = "vocabulary.1"


def _deliver(floors, products, comparisons, *, split=frozenset()):
    slots, carries = exact_probe_schedule(floors, "hybrid_tree")
    lookups = CycleLookups.bind(_DIGEST, (comparisons,), ((slots, products, carries),))
    floors_limit, keys_limit, body_limit = lookups.residual
    issued = prepare_wide_steps(
        uuid4().hex, lookups.graph_digest, ((slots, products),), wide_arithmetic=True, for_delivery=True,
        packed_split_operations=split, packed_split_two_exchange=bool(split),
        opened_element_budget=floors_limit, max_key_bytes_per_party=keys_limit,
        max_material_body_bytes_per_party=body_limit,
    )
    return _expand(issued, lookups)


def _expand(issued, lookups):
    holders = []
    packets = packetize_wide_preparation(issued, lookups=lookups)
    discarded = sum(step.packed_point_key_bytes for step in issued.steps)
    try:
        for role, packet in enumerate(packets):
            packet.stage(issued.admission.session_id, role)
            ready = packet.prepare_offline()
            assert ready.array_bytes + ready.point_key_body_bytes + discarded == (
                issued.admission.per_party_material_body_bytes + lookups.body_bytes
            )
            holders.append(packet.take_inventory())
        return replace(
            issued, inventories=tuple(holders),
            inventory_entries_per_party=issued.inventory_entries_per_party + sum(map(len, lookups.stages)),
            dependent_duplex_rounds=issued.dependent_duplex_rounds + sum(
                slot.exchanges for stage in lookups.stages for slot in stage
            ),
        )
    except BaseException:
        for holder in holders:
            holder.cancel()
        raise
    finally:
        for packet in packets:
            packet.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize(("bound", "lanes"), [(1, 9), (16_383, 513), (65_535, 1025)])
async def test_carry_comparison_signed_extrema_wrap_and_packed_wire_accounting(bound, lanes):
    comparison = BooleanCarryComparison("compare", (lanes,), bound)
    prepared = _deliver((("floor", (1,), 16),), {}, (comparison,))
    parties = _parties(prepared, elements=lanes)
    rng = np.random.default_rng(828)
    values = rng.integers(-bound, bound + 1, size=lanes, dtype=np.int64)
    values[:5] = [-bound, -1, 0, 1, bound]
    left = rng.integers(0, np.iinfo(np.uint64).max, size=lanes, dtype=np.uint64)
    left[:5] = [1, 0, 1, np.iinfo(np.uint64).max, np.iinfo(np.uint64).max]
    shares = (
        SharedTensor(prepared.admission.session_id, "input", 0, left, 1),
        SharedTensor(prepared.admission.session_id, "input", 1, values.view(np.uint64) - left, 1),
    )
    try:
        results = await asyncio.gather(*(comparison.run(party, shares[i]) for i, party in enumerate(parties)))
        np.testing.assert_array_equal(reconstruct(*results), values < 0)
        assert comparison.boolean_opening_bits == 2 * comparison.and_gates
        assert comparison.key_bytes == comparison.body_bytes == (
            (3 * comparison.and_gates + 7) // 8 + (lanes + 7) // 8 + 8 * lanes
        )
        if lanes == 1025:
            assert len(comparison.opening_chunks[0]) == 3
        for party in parties:
            assert party.peer.stats.sent_frames == comparison.exchanges
            assert party.runtime.stats.uploaded_bytes == party.runtime.stats.downloaded_bytes == comparison.peer_payload_bytes
            assert party.runtime.stats.opened_elements == comparison.opened_elements == 0
            assert party.preprocessing.boolean_comparisons.remaining == 0
        with pytest.raises(SharedMPCError, match="unavailable or consumed"):
            await comparison.run(parties[0], shares[0])
        assert parties[0].peer.stats.sent_frames == comparison.exchanges
        assert parties[0].peer.state.status is SessionStatus.ABORTED
        assert parties[0].preprocessing.remaining == 0
    finally:
        await asyncio.gather(*(party.close() for party in parties))


@pytest.mark.asyncio
@pytest.mark.parametrize(("candidates", "decisions", "levels", "floor_elements"), [
    (1024, 16, 1, 14_773),
    (256, 32, 2, 16_181),
])
async def test_width16_full_head_quotes_and_executes_one_stock(candidates, decisions, levels, floor_elements):
    original, prompt = vocabulary_graph_scale_fixture(
        width=16, decisions=decisions, candidates=candidates, single_opening=True,
    )
    stock = prefix_bound_vocabulary_plan(original) if decisions == 32 else original
    vocabulary = replace(original.vocabulary, split_selector_levels=candidates.bit_length() - 1,
                         packed_split_two_exchange=True)
    fused = replace(fused_vocabulary_plan(stock), precompute_embeddings=True, vocabulary=vocabulary)
    baseline = capacity_vocabulary_plan(
        interval_vocabulary_plan(width_vocabulary_plan(fused, batch_folded_gates=True)),
        compact_splits=True, packed_values=True, indexed_probability=True, boolean_layers=(0,),
        paired_scores=decisions == 32,
    )
    assert quote_vocabulary_graph_scale(baseline)["binding"] == ["floor_elements", "key_bytes"]
    plan = boolean_vocabulary_plan(baseline, levels=levels)
    assert plan.graph_fingerprint() != baseline.graph_fingerprint()
    assert plan.head_weight.shape == (candidates, 16)
    np.testing.assert_array_equal(plan.head_weight, original.head_weight)
    np.testing.assert_array_equal(plan.vocabulary.embeddings, original.vocabulary.embeddings)
    quote = quote_vocabulary_graph_scale(plan)
    assert quote["status"] == "quoted"
    ledger = quote["allocated"]
    assert ledger["total"]["floor_elements"] == floor_elements
    assert ledger["total"]["key_bytes"] <= 2 << 20
    assert ledger["total"]["body_bytes"] <= 8 << 20
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    schedule = _wide_schedule(plan, digest)
    comparisons = schedule[1].boolean.slots
    assert len(comparisons) == decisions * levels
    lanes = decisions * (candidates - (candidates >> levels))
    assert sum(slot.elements for slot in comparisons) == lanes
    assert sum(slot.and_gates for slot in comparisons) == lanes * 39
    issued, steps = _issue_wide_steps(
        digest, schedule, packed_split_operations=plan.packed_split_operations(), packed_split_two_exchange=True,
    )
    assert issued.admission.graph_digest == plan.graph_fingerprint()
    assert [step["dependent_duplex_rounds"] for step in steps] == ledger["exchanges_by_step"]
    for metric in ("key_bytes", "body_bytes"):
        assert sum(step["material_per_party"][metric] for step in steps) == ledger["total"][metric]
    prepared = _expand(issued, schedule[1])
    parties = _parties(prepared, elements=16_384, max_payload_bytes=128 << 10)
    execute = _VocabularyFeedbackExecution(plan, tuple(_feedback_oracle(original, prompt)))
    try:
        shares = prepared.dealer.split(prompt, "prompt", scale=plan.vocabulary.embedding_scale)
        for position, step in enumerate(steps):
            before = [(party.peer.stats.sent_frames, party.runtime.stats.opened_elements) for party in parties]
            execute.verify(position, await execute.execute(parties, position, shares if position == 0 else (None, None)))
            material = step["material_per_party"]
            ring_words = material["masks"] + 2 * (material["core_triples"] + material["carry_triples"])
            for party, (sent, opened) in zip(parties, before, strict=True):
                assert party.peer.stats.sent_frames - sent == step["dependent_duplex_rounds"]
                assert party.runtime.stats.opened_elements - opened == ring_words
        assert all(party.preprocessing.remaining == 0 for party in parties)
        await asyncio.gather(*(party.peer.close() for party in parties))
        assert all(party.peer.state.status is SessionStatus.CLOSED for party in parties)
    finally:
        execute.cancel()
        await asyncio.gather(*(party.close() for party in parties))


@pytest.mark.asyncio
async def test_mixed_boolean_packed_split_binary_selector_keeps_first_tie_and_full_records():
    embeddings = np.arange(16, dtype=np.int64).reshape(8, 2)
    projected = -embeddings
    plan = PrivateVocabularyPlan(
        embeddings, 32767, 256, "radix_fss", projected_embeddings=projected, single_opening=True,
        split_selector_levels=2, packed_split_two_exchange=True, boolean_selector_levels=1,
    )
    with pytest.raises(SharedMPCError, match="within split levels"):
        replace(plan, boolean_selector_levels=3)
    floors, products = plan.schedule(_OPERATION)
    comparisons = plan.boolean_comparison_slots(_OPERATION)
    assert comparisons[0].operation_id == f"{_OPERATION}.0.compare"
    assert comparisons[0].elements == 4
    assert len(floors) == 2 and comparisons[0].operation_id not in {slot[0] for slot in floors}
    prepared = _deliver(floors, products, comparisons, split=frozenset({floors[0][0]}))
    parties = _parties(prepared)
    scores = np.array([[0, 0, -32767, 32767, 32767, 32767, -32767, 0]], dtype=np.int64)
    shares = prepared.dealer.split(scores, "scores")
    try:
        left, right = await asyncio.gather(*(plan.select(party, shares[i], _OPERATION) for i, party in enumerate(parties)))
        peer = parties[0].peer.state
        token = reconstruct_token(
            left.token, right.token, vocabulary_size=plan.candidates,
            expected_commitment_digest=bytes.fromhex(peer.commitment.digest), expected_channel_id=peer.channel_id,
            expected_generation_id=_OPERATION, consumed_generation_ids=set(),
        )
        assert token == 3
        np.testing.assert_array_equal(reconstruct(left.embedding, right.embedding), embeddings[None, 3:4])
        np.testing.assert_array_equal(
            reconstruct(left.projected_embedding, right.projected_embedding).view(np.int64), projected[None, 3:4],
        )
        for party in parties:
            assert party.preprocessing.remaining == 0
            assert party.peer.stats.sent_frames == prepared.dependent_duplex_rounds
    finally:
        await asyncio.gather(*(party.close() for party in parties))


def test_boolean_slot_cap_and_frame_name_collisions_refuse_before_issue():
    comparison = BooleanCarryComparison("comparison", (8192,), 65535)
    stages = (((), {comparison.frame_operations[-1]: (1,)}, {}),)
    with pytest.raises(SharedMPCError, match="colliding"):
        CycleLookups.bind(_DIGEST, ((comparison,),), stages)

    slots = tuple(replace(comparison, operation_id=f"comparison.{i}") for i in range(11))
    with pytest.raises(SharedMPCError, match="aggregate material budget"):
        CycleLookups.bind(_DIGEST, (slots,), (((), {}, {}),))

    valid = CycleLookups.bind(_DIGEST, ((comparison,),), (((), {}, {}),))
    assert valid.residual == (16_384, (2 << 20) - comparison.key_bytes, (8 << 20) - comparison.body_bytes)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["lane-limit", "payload-limit", "padding"])
async def test_boolean_rejects_invalid_opening_and_burns_inventory(monkeypatch, invalid):
    comparison = BooleanCarryComparison("compare", (9,), 1)
    prepared = _deliver((("floor", (1,), 16),), {}, (comparison,))
    parties = _parties(
        prepared,
        elements=8 if invalid == "lane-limit" else 9,
        max_payload_bytes=2 if invalid == "payload-limit" else 4096,
    )
    shares = prepared.dealer.split(np.zeros(9, dtype=np.int64), "input")
    try:
        if invalid != "padding":
            with pytest.raises(SharedMPCError, match="opening limits"):
                await comparison.run(parties[0], shares[0])
            assert parties[0].peer.stats.sent_frames == 0
        else:
            exchange = SharedPeerConnection.exchange

            async def invalid_padding(peer, kind, name, payload):
                remote = await exchange(peer, kind, name, payload)
                return remote[:-1] + bytes((remote[-1] | 128,))

            monkeypatch.setattr(SharedPeerConnection, "exchange", invalid_padding)
            results = await asyncio.gather(
                *(comparison.run(party, shares[i]) for i, party in enumerate(parties)), return_exceptions=True,
            )
            assert all(isinstance(result, SharedMPCError) and "invalid length or padding" in str(result)
                       for result in results)
            assert parties[0].peer.stats.sent_frames == 1
        assert parties[0].peer.state.status is SessionStatus.ABORTED
        assert parties[0].preprocessing.remaining == 0
    finally:
        await asyncio.gather(*(party.close() for party in parties))
