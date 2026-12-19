import asyncio
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.runtime import shared_indexed
from pllm.runtime.shared_compact_prep import _Cursor
from pllm.runtime.shared_cycle_wide import CycleLookups, packetize_wide_preparation
from pllm.runtime.shared_indexed import (
    IndexedLookupSchedule,
    IndexedPartyInventory,
    IndexedTableRow,
    IntervalIndexedLookup,
    compress_indexed_lookup,
    issue_indexed_slot,
)
from pllm.runtime.shared_mpc import ExactSessionAdmission, SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_wide import prepare_wide_steps

from test_shared_wide_truncation import _parties


def _slot(shape):
    rows = (
        IndexedTableRow(-7, (-3, -3, 2, 0, -1, 1, 1, -2, 0, 0, 3, 1, 2)),
        IndexedTableRow(2, (17,)),
        IndexedTableRow(20, (-9,) * 16),
        IndexedTableRow(-1, (-(1 << 63), (1 << 63) - 1) * 8),
    )
    extra = (
        IndexedTableRow(-7, (3, 2, 1, -1, 0, 2, 1, 3, 3, 0, -1, 0, 1)),
        IndexedTableRow(2, (-13,)),
        IndexedTableRow(20, tuple(i % 3 - 1 for i in range(16))),
        IndexedTableRow(-1, tuple(range(16))),
    )
    return IntervalIndexedLookup("mixed", shape, 16, 64, rows, additional_columns=(extra,))


@pytest.mark.asyncio
async def test_packed_indexed_round_trip_all_cyclic_shifts_and_mixed_rows(monkeypatch):
    legacy = _slot((16, 16, 4, 1))
    slot = compress_indexed_lookup(legacy)
    assert slot.key_bytes < legacy.key_bytes
    assert slot.body_bytes == slot.key_bytes + 8 * slot.opened_elements
    assert slot.opened_elements == legacy.opened_elements
    assert slot.frame_operations == ("mixed", "mixed.bit")
    assert slot.exchanges == 2 and slot.conversion_bits == 8 * 16 * 16
    assert [row is not None for row in slot._packed_rows] == [True, False, True, False]

    points = np.arange(16, dtype=np.uint64)
    hidden = np.broadcast_to(points[:, None, None, None], slot.shape)
    opened = np.broadcast_to(points[None, :, None, None], slot.shape).copy()
    opened[:, :, 1] = 0
    random_ring = shared_indexed._random_ring
    draws = iter((hidden,))

    def draw(shape):
        fixed = next(draws, None)
        return random_ring(shape) if fixed is None else fixed

    monkeypatch.setattr(shared_indexed, "_random_ring", draw)
    pair = shared_indexed._issue_shares(slot, uuid4().hex)
    channels = (asyncio.Queue(), asyncio.Queue())

    async def evaluate(party, share):
        packed = share.pack()
        assert len(packed) == slot.body_bytes
        cursor = _Cursor(memoryview(packed))
        restored = shared_indexed._IndexedShare.read(cursor.take, slot)
        assert not cursor.remaining

        async def exchange(payload):
            assert len(payload) == (slot.conversion_bits + 7) // 8
            await channels[party].put(payload)
            return await channels[1 - party].get()

        return await restored.evaluate_online(slot, party, opened, exchange)

    first, second = await asyncio.gather(*(evaluate(p, share) for p, share in enumerate(pair)))
    expected = np.empty(slot.output_shape, dtype=np.int64)
    for ordinal in range(len(slot.rows)):
        for column, row in enumerate(slot._row_columns(ordinal)):
            padded = np.array(row.values + (0,) * (row.domain - len(row.values)), dtype=np.int64)
            expected[:, :, ordinal, column] = padded[(points[None] - points[:, None]) & (row.domain - 1)]
    np.testing.assert_array_equal((first + second).view(np.int64), expected)


def test_packed_indexed_admission_commits_encoding_and_reserves_bit_frame():
    legacy = _slot((1, 1, 4, 1))
    packed = compress_indexed_lookup(legacy)
    legacy_schedule = IndexedLookupSchedule("a" * 64, ((legacy,),))
    packed_schedule = IndexedLookupSchedule("a" * 64, ((packed,),))
    assert legacy.fingerprint == packed.fingerprint
    assert legacy_schedule.graph_digest != packed_schedule.graph_digest
    with pytest.raises(SharedMPCError, match="duplicated operations"):
        IndexedLookupSchedule("a" * 64, ((packed, replace(legacy, operation_id="mixed.bit")),))

    admission = ExactSessionAdmission(uuid4().hex, packed_schedule.graph_digest, "b" * 64, 0, 0, ())
    stocks = tuple(IndexedPartyInventory(admission, p, packed_schedule) for p in (0, 1))
    with pytest.raises(SharedMPCError, match="invalid indexed lookup issuance"):
        issue_indexed_slot(legacy, stocks)
    issue_indexed_slot(packed, stocks)
    for stock in stocks:
        stock.seal()
        assert stock.bound_slot(legacy) is packed
        assert len(stock.take(legacy).pack()) == packed.body_bytes
        with pytest.raises(SharedMPCError, match="consumed"):
            stock.take(legacy)


def test_packed_indexed_delivery_rejects_noncanonical_conversion_padding():
    row = IndexedTableRow(0, tuple(i % 8 for i in range(16)))
    slot = compress_indexed_lookup(IntervalIndexedLookup("padding", (1, 1, 1, 1), 16, 64, (row,)))
    assert slot.conversion_bits == 3
    body = bytearray(shared_indexed._issue_shares(slot, uuid4().hex)[0].pack())
    body[-(8 * slot.conversion_bits + 1)] |= 0x80
    cursor = _Cursor(memoryview(body))
    with pytest.raises(SharedMPCError, match="invalid Boolean padding"):
        shared_indexed._IndexedShare.read(cursor.take, slot)


@pytest.mark.asyncio
async def test_packed_indexed_cycle_opens_index_and_code_through_one_inventory():
    legacy = _slot((1, 1, 4, 1))
    slot = compress_indexed_lookup(legacy)
    floors, carries = exact_probe_schedule([("floor", (1,), 16)], "hybrid_tree")
    lookups = CycleLookups.bind("a" * 64, ((slot,),), ((floors, {}, carries),))
    openings, keys, material = lookups.residual
    issued = prepare_wide_steps(
        uuid4().hex, lookups.graph_digest, ((floors, {}),),
        wide_arithmetic=True, for_delivery=True, opened_element_budget=openings,
        max_key_bytes_per_party=keys, max_material_body_bytes_per_party=material,
    )
    packets = packetize_wide_preparation(issued, lookups=lookups)
    inventories, parties = [], []
    try:
        for role, packet in enumerate(packets):
            packet.stage(issued.admission.session_id, role)
            packet.prepare_offline()
            inventories.append(packet.take_inventory())
        parties = _parties(replace(
            issued, inventories=tuple(inventories),
            inventory_entries_per_party=issued.inventory_entries_per_party + 1,
            dependent_duplex_rounds=issued.dependent_duplex_rounds + slot.exchanges,
        ))
        clear = np.array([[[[5], [2], [28], [1]]]], dtype=np.int64)
        shares = issued.dealer.split(clear, "lookup.input", scale=slot.input_scale)
        outputs = await asyncio.gather(*(
            party.lookup_indexed(share, legacy) for party, share in zip(parties, shares, strict=True)
        ))
        expected = np.array([[[[2, 1], [17, -13], [-9, 1], [-(1 << 63), 2]]]], dtype=np.int64)
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
        assert all(p.peer.stats.sent_frames == 2 and p.runtime.stats.opened_elements == slot.elements for p in parties)

        shares = issued.dealer.split(np.array([1 << 16], dtype=np.int64), "floor.input", scale=1 << 16)
        await asyncio.gather(*(
            party.truncate(share, "floor", bits=16, signed_bound=1 << 20)
            for party, share in zip(parties, shares, strict=True)
        ))
        assert all(inventory.remaining == 0 for inventory in inventories)
    finally:
        for party in parties:
            await party.close()
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()
