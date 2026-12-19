"""Compressed vocabulary move schedules and exact two-party execution."""

import asyncio
from dataclasses import replace
from math import prod

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_probe import measure_vocabulary_feedback, measure_vocabulary_selection
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct, ring_opening_payload_bytes
from pllm.runtime.shared_output import reconstruct_token
from pllm.runtime.shared_party import SharedComputeParty
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection

from test_shared_vocabulary_single import _OPERATION, _PEER_LIMITS, _plan, _prepare
from test_shared_wide_truncation import _parties


@pytest.mark.parametrize(("count", "width", "projected_width", "legacy_count", "new_count", "rounds"), [
    (256, 16, 0, 2046, 832, 17),
    (256, 16, 32, 2046, 832, 17),
    (512, 8, 0, 4606, 1717, 18),
])
def test_move_schedule_and_issued_material(count, width, projected_width, legacy_count, new_count, rounds):
    projected = np.zeros((count, projected_width), dtype=np.int64) if projected_width else None
    stock = _plan(count, width, projected_embeddings=projected)
    compressed = replace(stock, compressed_moves=True)
    assert "compressed_moves" not in stock.graph_fields()
    assert compressed.graph_fields()["compressed_moves"] is True
    with pytest.raises(SharedMPCError, match="compressed moves must be boolean"):
        replace(stock, compressed_moves=1)
    old_floors, old_moves = stock.schedule(_OPERATION)
    floors, moves = compressed.schedule(_OPERATION)
    assert floors == old_floors
    assert sum(prod(shape) for _, shape, _ in floors) == count - 1
    assert sum(map(prod, old_moves.values())) == legacy_count
    assert sum(map(prod, moves.values())) == new_count
    prepared = _prepare(compressed)
    try:
        assert prepared.dependent_duplex_rounds == rounds
        assert prepared.admission.total_opened_elements == count - 1
        assert prepared.admission.per_party_material_body_bytes == (count - 1) * 448 + new_count * 24
    finally:
        for inventory in prepared.inventories:
            inventory.cancel()


def test_extra_join_respects_payload_cap():
    plan = _plan(compressed_moves=True)
    _, moves = plan.schedule(_OPERATION)
    join = f"{_OPERATION}.join.move"
    assert moves[join] == (64, 3)
    required = ring_opening_payload_bytes(_PEER_LIMITS["session_id"], join, 0, moves[join], multiply=True)
    plan.check_move_budget(_OPERATION, **(_PEER_LIMITS | {"max_payload_bytes": required}))
    with pytest.raises(SharedMPCError, match=r"join\.move exceeds peer limits"):
        plan.check_move_budget(_OPERATION, **(_PEER_LIMITS | {"max_payload_bytes": required - 1}))


@pytest.mark.asyncio
@pytest.mark.parametrize(("count", "width", "winners", "projected", "mapped"), [
    (256, 16, tuple(range(256)), False, False),
    (256, 16, (131, 255), True, True),
    (256, 16, (255,), True, False),
    (512, 8, (67, 511), False, False),
])
async def test_exact_move_exchanges_and_one_use(monkeypatch, count, width, winners, projected, mapped):
    winner = winners[0]
    raw = _plan(count, width)
    embedding = raw.embeddings.copy()
    embedding[winner, :2] = [np.iinfo(np.int64).min, np.iinfo(np.int64).max]
    projection = -embedding[:, ::-1].copy() if projected else None
    ids = tuple(256 + index // 2 for index in range(count)) if mapped else None
    plan = replace(
        raw, embeddings=embedding, projected_embeddings=projection, compressed_moves=True,
        original_ids=ids, original_count=512 if mapped else None,
    )
    logits = np.full((1, count), -plan.logit_bound, dtype=np.int64)
    if len(winners) < count:
        logits[0, list(winners)] = plan.logit_bound
    prepared = _prepare(plan)
    parties = _parties(prepared, elements=16_384, max_payload_bytes=128 << 10)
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
        token = reconstruct_token(
            left.token, right.token, vocabulary_size=plan.original_count or count,
            expected_commitment_digest=bytes.fromhex(peer.commitment.digest), expected_channel_id=peer.channel_id,
            expected_generation_id=_OPERATION, consumed_generation_ids=set(),
        )
        assert token == (ids[winner] if mapped else winner)
        np.testing.assert_array_equal(reconstruct(left.embedding, right.embedding).view(np.int64),
                                      embedding[None, winner:winner + 1])
        if projected:
            np.testing.assert_array_equal(reconstruct(left.projected_embedding, right.projected_embedding).view(np.int64),
                                          projection[None, winner:winner + 1])
        else:
            assert left.projected_embedding is right.projected_embedding is None
        floors, moves = plan.schedule(_OPERATION)
        moves = iter(moves)
        expected = [step for name, _, _ in floors
                    for step in (("truncate.fss.ring", name), ("multiply.open", next(moves)))]
        expected.extend(("multiply.open", name) for name in moves)
        for party, share in zip(parties, shares, strict=True):
            assert party.preprocessing.remaining == 0
            with pytest.raises(SharedMPCError, match="material is incomplete"):
                await plan.select(party, share, _OPERATION)
            assert party.peer.state.status is SessionStatus.ABORTED
        assert tracked[0] == tracked[1] == expected
    finally:
        for party in parties:
            await party.close()


@pytest.mark.asyncio
async def test_failed_join_retires_last_move(monkeypatch):
    plan = _plan(compressed_moves=True)
    prepared = _prepare(plan)
    parties = _parties(prepared, elements=16_384, max_payload_bytes=128 << 10)
    shares = prepared.dealer.split(np.zeros((1, 256), dtype=np.int64), "logits")
    multiply = SharedComputeParty.multiply
    final = []

    async def stop_join(party, left, right, operation):
        if operation == f"{_OPERATION}.join.move":
            final.append(party.preprocessing.remaining)
            raise SharedMPCError("interrupted record join")
        return await multiply(party, left, right, operation)

    monkeypatch.setattr(SharedComputeParty, "multiply", stop_join)
    try:
        results = await asyncio.gather(
            *(plan.select(party, share, _OPERATION) for party, share in zip(parties, shares, strict=True)),
            return_exceptions=True,
        )
        assert final == [1, 1]
        assert all(isinstance(error, SharedMPCError) and str(error) == "interrupted record join" for error in results)
        assert all(party.peer.state.status is SessionStatus.ABORTED for party in parties)
        assert all(party.preprocessing.remaining == 0 for party in parties)
    finally:
        for party in parties:
            await party.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("algorithm", ["tree", "radix_fss"])
async def test_works_with_existing_nonwide_comparisons(algorithm):
    stock = replace(_plan(16, 4), algorithm=algorithm, single_opening=False)
    plan = replace(stock, compressed_moves=True)
    assert plan.comparison_slots(_OPERATION) == stock.comparison_slots(_OPERATION)
    logits = np.full((1, 16), -plan.logit_bound, dtype=np.int64)
    logits[0, [13, 15]] = plan.logit_bound
    measured = await measure_vocabulary_selection(LinkConditions(latency_ms=0.5), plan, logits)
    assert measured["steps"][0]["token"] == 13


@pytest.mark.asyncio
async def test_full_head_projected_feedback_parity():
    plan, prompt = vocabulary_graph_scale_fixture(width=16, candidates=256, decisions=2, single_opening=True)
    plan = replace(plan, precompute_embeddings=True)
    compressed = replace(plan, vocabulary=replace(plan.vocabulary, compressed_moves=True))
    assert compressed._selector(1).projected_embeddings is not None
    assert compressed._selector(2).projected_embeddings is None
    np.testing.assert_array_equal(plan.head_weight, compressed.head_weight)
    link = LinkConditions(latency_ms=0.5)
    old = await measure_vocabulary_feedback(link, plan, prompt)
    new = await measure_vocabulary_feedback(link, compressed, prompt)
    for control, treatment in zip(old["steps"], new["steps"], strict=True):
        assert treatment["material_per_party"]["core_triples"] == control["material_per_party"]["core_triples"] - 1214
        for field in ("token", "embedding_sha256", "kv_sha256", "projected_rows_by_layer"):
            assert treatment[field] == control[field]
