"""Exact single-opening vocabulary selection and unchanged admission limits."""

import asyncio
import hashlib
import json
from dataclasses import replace
from math import prod
from uuid import uuid4

import numpy as np
import pytest

from pllm.runtime.shared_mpc import SharedMPCError, reconstruct, ring_opening_payload_bytes
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_output import reconstruct_token
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection
from pllm.runtime.shared_vocabulary import PrivateVocabularyPlan
from pllm.runtime.shared_wide import prepare_wide_steps

from test_shared_wide_truncation import _parties


_OPERATION = "vocabulary.1"
_BOUND = 4095  # The unpadded domain needs 13 comparison bits.
_PEER_LIMITS = dict(session_id="0" * 32, max_opening_elements=16_384, max_payload_bytes=128 << 10)


def _plan(count=256, width=16, **kwargs):
    rows = np.arange(count * width, dtype=np.int64).reshape(count, width)
    return PrivateVocabularyPlan(rows, _BOUND, 256, "radix_fss", single_opening=True, **kwargs)


def _graph_digest(plan):
    payload = json.dumps(plan.graph_fields(), sort_keys=True, default=np.ndarray.tolist)
    return hashlib.sha256(payload.encode()).hexdigest()


def _prepare(plan, *, decisions=1, wide_arithmetic=True, **kwargs):
    stages = []
    for stop in range(1, decisions + 1):
        floors, products = plan.schedule(f"vocabulary.{stop}")
        slots, _ = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((slots, products))
    return prepare_wide_steps(
        uuid4().hex, _graph_digest(plan), stages, wide_arithmetic=wide_arithmetic, **kwargs,
    )


def test_schedule_binding_and_preparation_quote():
    plan = _plan()
    legacy = replace(plan, single_opening=False)
    assert "single_opening" not in legacy.graph_fields()
    assert plan.graph_fields()["single_opening"] is True
    assert _graph_digest(plan) != _graph_digest(legacy)
    floors, products = plan.schedule(_OPERATION)
    legacy_floors, legacy_products = legacy.schedule(_OPERATION)
    assert legacy_floors == [] and legacy_products == products
    assert plan.comparison_slots(_OPERATION) == ()
    legacy_slots = legacy.comparison_slots(_OPERATION)
    assert len(floors) == len(products) == len(legacy_slots) == 8
    assert floors == [(slot.operation, slot.shape, 16) for slot in legacy_slots]
    assert {slot.bits for slot in legacy_slots} == {13}
    assert sum(1 + len(slot.carries()) for slot in legacy_slots) + len(products) == 24
    assert sum(slot.quote().key_bytes for slot in legacy_slots) == 120_360

    prepared = _prepare(plan)
    try:
        admission = prepared.admission
        assert prepared.dependent_duplex_rounds == 16
        assert admission.total_opened_elements == 255
        assert admission.per_party_key_bytes == 108_120
        assert admission.per_party_material_body_bytes == 255 * 448 + 24 * sum(map(prod, products.values()))
        assert all(slot.method == "compact_arithmetic_fss" and slot.low_bits == 0 for slot in admission.slots)
        assert prepared.carry_triples_per_party == 0
    finally:
        for inventory in prepared.inventories:
            inventory.cancel()


def test_single_opening_geometry_and_roster_refusals():
    plan = _plan()
    with pytest.raises(SharedMPCError, match="requires radix FSS"):
        replace(plan, algorithm="tree")
    with pytest.raises(SharedMPCError, match="requires radix FSS"):
        replace(plan, single_opening=1)
    with pytest.raises(SharedMPCError, match=r"below 2\*\*16"):
        replace(plan, logit_bound=32768)
    assert replace(plan, logit_bound=32767).schedule(_OPERATION)[0][0][2] == 16
    with pytest.raises(SharedMPCError, match="4–2048"):
        _plan(4096)
    for count in (512, 1024, 2048):
        large = _plan(count)
        with pytest.raises(SharedMPCError, match="4–256"):
            replace(large, single_opening=False)
        large.check_move_budget(_OPERATION, **_PEER_LIMITS)
        _, moves = large.schedule(_OPERATION)
        assert max(map(prod, moves.values())) == count + count // 4
        assert max(ring_opening_payload_bytes("0" * 32, name, 0, shape, multiply=True)
                   for name, shape in moves.items()) < _PEER_LIMITS["max_payload_bytes"]
        with pytest.raises(SharedMPCError, match="exceeds peer limits"):
            large.check_move_budget(_OPERATION, **(_PEER_LIMITS | {"max_opening_elements": count}))

    compact = _plan(4, 1)
    ids = (7, 31, 31, 99)
    for invalid_ids, invalid_count in [
        (ids, None), (None, 100), (list(ids), 100), ((7, 31, 99), 100), ((7, 99, 31, 31), 100),
        ((False, 7, 31, 99), 100), ((-1, 7, 31, 99), 100), (ids, 99), (ids, 2049),
    ]:
        with pytest.raises(SharedMPCError, match="original IDs"):
            replace(compact, original_ids=invalid_ids, original_count=invalid_count)
    roster = replace(compact, original_ids=ids, original_count=100)
    assert roster.graph_fields()["original_ids"] == ids
    assert roster.graph_fields()["original_count"] == 100
    assert _graph_digest(roster) != _graph_digest(compact)
    with pytest.raises(SharedMPCError, match="original IDs"):
        replace(roster, single_opening=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(("count", "width", "winners", "roster"), [
    (4, 1, (1, 2, 3), (7, 31, 31, 99)),
    (256, 16, (129, 255), tuple(range(256, 512))),
    (512, 16, (511,), None),
    (1024, 16, (999, 1023), None),
])
async def test_signed_extrema_ties_and_exact_exchanges(monkeypatch, count, width, winners, roster):
    projected = None if count == 4 else np.zeros((count, 2), dtype=np.int64)
    if projected is not None:
        projected[winners[0]] = [np.iinfo(np.int64).min, np.iinfo(np.int64).max]
    plan = _plan(
        count, width, projected_embeddings=projected, original_ids=roster, original_count=1024 if roster else None,
    )
    assert plan._compact_records == (count > 4)
    if count == 1024:
        plan = replace(plan, logit_bound=32767)
    logits = np.full((1, count), -plan.logit_bound, dtype=np.int64)
    logits[0, list(winners)] = plan.logit_bound

    prepared = _prepare(plan, pack_wide_controls=count == 512)
    parties = _parties(
        prepared, elements=_PEER_LIMITS["max_opening_elements"], max_payload_bytes=_PEER_LIMITS["max_payload_bytes"],
    )
    tracked = [[], []]
    exchange = SharedPeerConnection.exchange

    async def track(peer, kind, name, payload):
        tracked[peer.state.party].append((kind, name))
        return await exchange(peer, kind, name, payload)

    monkeypatch.setattr(SharedPeerConnection, "exchange", track)
    try:
        shares = prepared.dealer.split(logits, "logits")
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(plan.select(party, share, _OPERATION))
                     for party, share in zip(parties, shares, strict=True)]
        left, right = (task.result() for task in tasks)
        peer = parties[0].peer.state
        selected = reconstruct_token(
            left.token, right.token, vocabulary_size=plan.original_count or plan.candidates,
            expected_commitment_digest=bytes.fromhex(peer.commitment.digest), expected_channel_id=peer.channel_id,
            expected_generation_id=_OPERATION, consumed_generation_ids=set(),
        )
        winner = winners[0]
        assert selected == (winner if roster is None else roster[winner])
        np.testing.assert_array_equal(
            reconstruct(left.embedding, right.embedding).view(np.int64), plan.embeddings[None, winner:winner + 1],
        )
        if projected is not None:
            np.testing.assert_array_equal(
                reconstruct(left.projected_embedding, right.projected_embedding).view(np.int64),
                projected[None, winner:winner + 1],
            )
        floors, moves = plan.schedule(_OPERATION)
        expected = [step for (compare, _, _), move in zip(floors, moves, strict=True)
                    for step in (("truncate.fss.ring", compare), ("multiply.open", move))]
        assert tracked[0] == tracked[1] == expected
        assert len(expected) == 2 * (count.bit_length() - 1)
        assert all(party.preprocessing.remaining == 0 for party in parties)
    finally:
        for party in parties:
            await party.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["split-byte", "consumed", "comparison-limit"])
async def test_refuses_invalid_inventory_or_limits_before_handshake(invalid):
    plan = _plan(8, 2)
    prepared = _prepare(plan, wide_arithmetic=invalid != "split-byte")
    parties = _parties(prepared, elements=2 if invalid == "comparison-limit" else 128)
    try:
        if invalid == "consumed":
            # A missing last-level key must be detected before the first level opens.
            floors, _ = plan.schedule(_OPERATION)
            last, _, _ = floors[-1]
            for party in parties:
                party.preprocessing._direct[last].cancel()
        shares = prepared.dealer.split(np.zeros((1, plan.candidates), dtype=np.int64), "logits")
        message = "peer opening limits" if invalid == "comparison-limit" else "material is incomplete"
        for party, share in zip(parties, shares, strict=True):
            with pytest.raises(SharedMPCError, match=message):
                await plan.select(party, share, _OPERATION)
            assert not party.peer._handshake_complete and party.peer.stats.sent_frames == 0
            assert party.peer.state.status is SessionStatus.ABORTED
            assert party.preprocessing.remaining == 0
    finally:
        for party in parties:
            await party.close()


def test_split_selector_prefix_is_bound_and_charged_before_issue():
    plan = _plan(8, 2, split_selector_levels=2)
    assert _graph_digest(plan) != _graph_digest(replace(plan, split_selector_levels=1))
    for levels in (-1, True, 4):
        with pytest.raises(SharedMPCError, match="split selector levels"):
            replace(plan, split_selector_levels=levels)
    floors, _ = plan.schedule(_OPERATION)
    prefix = frozenset(name for name, _, _ in floors[:2])
    with pytest.raises(SharedMPCError, match="scheduled 14- or 16-bit floors"):
        _prepare(plan, packed_split_operations=prefix | {"unknown"})
    # Six split comparisons at 147 B, one ordinary arithmetic comparison at 424 B.
    keys = 6 * 147 + 424
    with pytest.raises(SharedMPCError, match="material budget"):
        _prepare(plan, packed_split_operations=prefix, max_key_bytes_per_party=keys - 1)
    prepared = _prepare(plan, packed_split_operations=prefix, max_key_bytes_per_party=keys)
    try:
        assert prepared.admission.per_party_key_bytes == keys
        assert prepared.dependent_duplex_rounds == 10
    finally:
        for inventory in prepared.inventories:
            inventory.cancel()


@pytest.mark.asyncio
async def test_split_selector_rejects_shorter_prepared_prefix_before_first_opening():
    plan = _plan(8, 2, split_selector_levels=2)
    floors, _ = plan.schedule(_OPERATION)
    prepared = _prepare(plan, packed_split_operations=frozenset({floors[0][0]}))
    parties = _parties(prepared, elements=128)
    try:
        shares = prepared.dealer.split(np.zeros((1, plan.candidates), dtype=np.int64), "logits")
        for party, share in zip(parties, shares, strict=True):
            with pytest.raises(SharedMPCError, match="split comparison differs"):
                await plan.select(party, share, _OPERATION)
            assert party.peer.stats.sent_frames == 0
            assert party.peer.state.status is SessionStatus.ABORTED
            assert party.preprocessing.remaining == 0
    finally:
        for party in parties:
            await party.close()


def test_large_roster_still_refuses_aggregate_key_overflow(monkeypatch):
    from pllm.runtime import shared_wide

    def unexpected(*args, **kwargs):
        pytest.fail("oversized schedule reached correlated material issuance")

    monkeypatch.setattr(shared_wide, "_issue_step", unexpected)
    with pytest.raises(SharedMPCError, match="aggregate or stage material budget"):
        _prepare(_plan(1024), decisions=5)
