"""Exact suffix winner moves using the ordinary wide and indexed delivery path."""

import asyncio
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.runtime.shared_cycle_wide import CycleLookups, packetize_wide_preparation
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_output import reconstruct_token
from pllm.runtime.shared_session import SessionStatus
from pllm.runtime.shared_wide import prepare_wide_steps

from test_shared_vocabulary_single import _OPERATION, _graph_digest, _plan
from test_shared_wide_truncation import _parties


def _prepare(plan, *, include_lookups=True):
    floors, products = plan.schedule(_OPERATION)
    slots, carries = exact_probe_schedule(floors, "hybrid_tree")
    indexed = plan.winner_move_lookup_slots(_OPERATION) if include_lookups else ()
    graph = _graph_digest(plan)
    lookups = CycleLookups.bind(graph, [indexed], [(slots, products, carries)]) if indexed else None
    limits = {}
    if lookups is not None:
        elements, keys, body = lookups.residual
        limits.update(opened_element_budget=elements, max_key_bytes_per_party=keys,
                      max_material_body_bytes_per_party=body)
    prepared = prepare_wide_steps(
        uuid4().hex, lookups.graph_digest if lookups else graph, [(slots, products)],
        wide_arithmetic=True, pack_wide_controls=True, for_delivery=True,
        packed_split_operations=frozenset(name for name, _, _ in floors[:plan.split_selector_levels]),
        packed_split_two_exchange=plan.packed_split_two_exchange,
        **limits,
    )
    packets = packetize_wide_preparation(prepared, lookups=lookups)
    try:
        for party, packet in enumerate(packets):
            packet.stage(prepared.admission.session_id, party)
            packet.prepare_offline()
        return replace(
            prepared, inventories=tuple(packet.take_inventory() for packet in packets),
            inventory_entries_per_party=prepared.inventory_entries_per_party + len(indexed),
            dependent_duplex_rounds=prepared.dependent_duplex_rounds + sum(slot.exchanges for slot in indexed),
        )
    finally:
        for packet in packets:
            packet.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize(("levels", "width", "winners", "two_exchange"), [
    (2, 16, (127, 128, 255), False),
    (3, 16, (255,), False),
    (3, 2, tuple(range(256)), False),
    (4, 16, (65, 95), True),
    (5, 16, (32, 128), True),
])
async def test_winner_moves_save_four_exchanges_with_exact_records(levels, width, winners, two_exchange):
    stock = _plan(256, width, split_selector_levels=levels, packed_split_two_exchange=two_exchange)
    rows = stock.embeddings.copy()
    winner = winners[0]
    rows[winner, :2] = [np.iinfo(np.int64).min, np.iinfo(np.int64).max]
    projected = rows[:, ::-1] if width == 16 else None
    ids = tuple(256 + index // 2 for index in range(256))
    stock = replace(
        stock, embeddings=rows, projected_embeddings=projected, original_ids=ids, original_count=512,
        logit_bound=32767,
    )
    logits = np.full((1, 256), -stock.logit_bound, dtype=np.int64)
    logits[0, list(winners)] = stock.logit_bound
    for parallel in (False, True):
        plan = replace(stock, parallel_winner_moves=parallel)
        assert ("parallel_winner_moves" in plan.graph_fields()) is parallel
        assert plan._compact_records is (width == 16)
        prepared = _prepare(plan)
        parties = _parties(prepared, elements=16_384, max_payload_bytes=128 << 10)
        try:
            shares = prepared.dealer.split(logits, "logits")
            left, right = await asyncio.gather(
                *(plan.select(party, share, _OPERATION) for party, share in zip(parties, shares, strict=True)),
            )
            peer = parties[0].peer.state
            token = reconstruct_token(
                left.token, right.token, vocabulary_size=512,
                expected_commitment_digest=bytes.fromhex(peer.commitment.digest), expected_channel_id=peer.channel_id,
                expected_generation_id=_OPERATION, consumed_generation_ids=set(),
            )
            assert token == ids[winner]
            np.testing.assert_array_equal(
                reconstruct(left.embedding, right.embedding).view(np.int64), rows[None, winner:winner + 1],
            )
            if projected is None:
                assert left.projected_embedding is right.projected_embedding is None
            else:
                np.testing.assert_array_equal(
                    reconstruct(left.projected_embedding, right.projected_embedding).view(np.int64),
                    projected[None, winner:winner + 1],
                )
            expected = 16 + (1 if two_exchange else 2) * levels - 4 * parallel
            assert prepared.dependent_duplex_rounds == expected
            assert all(p.peer.stats.sent_frames == p.peer.stats.received_frames == expected for p in parties)
            assert all(p.preprocessing.remaining == 0 for p in parties)
            if parallel:
                for party, share in zip(parties, shares, strict=True):
                    with pytest.raises(SharedMPCError, match="unavailable or consumed"):
                        await plan.select(party, share, _OPERATION)
                    assert party.peer.state.status is SessionStatus.ABORTED
                    assert party.peer.stats.sent_frames == expected
        finally:
            for party in parties:
                await party.close()


def test_split_prefix_cannot_extend_past_winner_batches():
    with pytest.raises(SharedMPCError, match="parallel winner moves"):
        _plan(256, 16, parallel_winner_moves=True, split_selector_levels=6)


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["lookup", "product"])
async def test_refuses_missing_suffix_material_before_any_opening(missing):
    plan = _plan(64, 2, parallel_winner_moves=True)
    prepared = _prepare(plan, include_lookups=missing != "lookup")
    parties = _parties(prepared, elements=16_384, max_payload_bytes=128 << 10)
    shares = prepared.dealer.split(np.zeros((1, 64), dtype=np.int64), "logits")
    try:
        for party, share in zip(parties, shares, strict=True):
            if missing == "product":
                party.preprocessing._triples.pop(f"{_OPERATION}.winner8.move")
            with pytest.raises(SharedMPCError, match="party inventory|winner move material is incomplete"):
                await plan.select(party, share, _OPERATION)
            assert party.peer.stats.sent_frames == 0
            assert not party.peer._handshake_complete
            assert party.peer.state.status is SessionStatus.ABORTED
            assert party.preprocessing.remaining == 0
    finally:
        for party in parties:
            await party.close()
