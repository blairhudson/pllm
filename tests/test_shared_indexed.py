import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics import shared_indexed_probe
from pllm.runtime.shared_indexed import IndexedLookup, IndexedLookupSchedule, IndexedPartyInventory, IndexedTableRow
from pllm.runtime.shared_indexed import IntervalIndexedLookup, issue_indexed_slot
from pllm.runtime.shared_mpc import (
    ExactSessionAdmission, PartyRuntime, SharedMPCError, ValueOpeningFrame, reconstruct,
)
from pllm.runtime.shared_norm_probe import _digest, _LocalSocket
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_reciprocal import build_indexed_reciprocal
from pllm.runtime.shared_session import (
    SessionStatus, SharedPeerConnection, SharedSessionCommitment, SharedSessionState,
)
from pllm.runtime.shared_mpc import ReferenceDealer


@asynccontextmanager
async def _local(*slots):
    session = uuid4().hex
    schedule = IndexedLookupSchedule(_digest("indexed test"), (slots,))
    digest = schedule.graph_digest
    admission = ExactSessionAdmission(session, digest, _digest(session + digest), 0, 0, ())
    indexed = tuple(IndexedPartyInventory(admission, i, schedule) for i in (0, 1))
    for slot in slots:
        issue_indexed_slot(slot, indexed)
    stocks = tuple(LocalPreprocessingInventory(session, i, capacity=1) for i in (0, 1))
    fingerprints = (_digest("indexed first"), _digest("indexed second"))
    commitment = SharedSessionCommitment(
        session, "indexed-test", digest, digest, digest, fingerprints, len(slots), admission.schedule_digest,
    )
    left, right = asyncio.Queue(), asyncio.Queue()
    sockets = (_LocalSocket(left, right), _LocalSocket(right, left))
    parties = []
    for i, (stock, source, socket) in enumerate(zip(stocks, indexed, sockets, strict=True)):
        source.seal()
        stock.bind_exact_admission(admission)
        stock._bind_indexed(source)
        peer = SharedPeerConnection(
            SharedSessionState(commitment, party=i), socket, max_payload_bytes=32 << 10,
            authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=2,
        )
        parties.append(SharedComputeParty(PartyRuntime(session, i), peer, stock,
                                         max_opening_elements=4_096, truncation="exact"))
    try:
        yield ReferenceDealer(session), parties, indexed
    finally:
        for party in parties:
            party.preprocessing.cancel()
            await party.peer.close()


def _newton(denominator, count, scale, probability):
    inverse = int(np.rint(probability / np.float64(count)))
    for _ in range(4):
        product = denominator * inverse // scale
        inverse = inverse * (2 * probability - product) // probability
    return inverse


def test_all_certified_reused_rows_through_32_decisions():
    plan, _ = shared_indexed_probe._fixture(32, "indexed")
    _, schedule = shared_indexed_probe.indexed_sustained_schedule(plan)
    assert sum(slot.elements for stage in schedule.stages for slot in stage) == 192
    for step, stage in enumerate(schedule.stages, 1):
        for slot in stage:
            assert slot.shape == (1, 2, 3, 1)
            assert slot.rows[1] == slot.rows[2]
            for count, row in zip((2 * step - 1, 2 * step, 2 * step), slot.rows, strict=True):
                limit = row.origin + len(row.values)
                expected = tuple(_newton(d, count, slot.input_scale, slot.output_scale)
                                 for d in range(row.origin, limit))
                assert row.values == expected
                assert len(row.values) <= row.domain < 2 * len(row.values)


@pytest.mark.asyncio
async def test_all_denominators_open_only_indices_and_retire_once(monkeypatch):
    slot = build_indexed_reciprocal(
        operation_id="inverse", batch=37, heads=2, query_tokens=3, key_tokens=4,
        scale=16, probability_scale=64, offset_min=-4, offset_max=5, exponential_bound=24,
    )
    clear = np.array([[count * 12 + i % (count * 9 + 1) for count in (2, 3, 4)] for i in range(37)],
                     dtype=np.int64)[:, None, :, None].repeat(2, axis=1)
    expected = np.array([[_newton(int(d), count, 16, 64) for d, count in zip(row, (2, 3, 4), strict=True)]
                         for row in clear[:, 0, :, 0]])[:, None, :, None].repeat(2, axis=1)
    exchange = SharedPeerConnection.exchange
    masked = {}

    async def capture(peer, kind, operation_id, payload):
        assert (kind, operation_id) == ("lookup.indexed.open", slot.operation_id)
        opened = ValueOpeningFrame.unpack(payload)
        assert opened.value.shape == slot.shape
        for row, table in enumerate(slot.rows):
            assert np.all(opened.value[:, :, row] < table.domain)
        masked[peer.state.party] = opened
        return await exchange(peer, kind, operation_id, payload)

    monkeypatch.setattr(SharedPeerConnection, "exchange", capture)
    async with _local(slot) as (dealer, parties, indexed):
        shares = dealer.split(clear, "denominator", scale=slot.input_scale)
        outputs = await asyncio.gather(*(party.lookup_indexed(share, slot)
                                         for party, share in zip(parties, shares, strict=True)))
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
        assert sorted(masked) == [0, 1]
        assert all(p.runtime.stats.opened_elements == slot.elements and p.peer.stats.sent_frames == 1
                   and p.preprocessing.remaining == 0 for p in parties)
        with pytest.raises(SharedMPCError, match="consumed"):
            await parties[0].lookup_indexed(shares[0], slot)
        assert parties[0].peer.state.status is SessionStatus.ABORTED
        with pytest.raises(SharedMPCError, match="invalid indexed lookup issuance"):
            issue_indexed_slot(slot, indexed)


@pytest.mark.asyncio
async def test_grouped_interval_columns_keep_row_and_lane_order():
    long = IndexedTableRow(-2, tuple(range(64)))
    short = IndexedTableRow(-2, (7, 8, 9, 10))
    other = IndexedTableRow(-2, tuple(range(63, -1, -1)))
    slot = IntervalIndexedLookup(
        "grouped", (2, 3, 4, 1), 1, 1, (long, short, long, long),
        additional_columns=((other, short, long, other),),
    )
    indices = np.arange(24).reshape(slot.shape)
    indices[:, :, 1] %= 4
    expected = np.empty(slot.output_shape, dtype=np.int64)
    for column, rows in enumerate((slot.rows, *slot.additional_columns)):
        for row, table in enumerate(rows):
            expected[:, :, row, column] = np.take(table.values, indices[:, :, row, 0])
    async with _local(slot) as (dealer, parties, _):
        shares = dealer.split(indices - 2, "indices", scale=1)
        outputs = await asyncio.gather(*(p.lookup_indexed(s, slot) for p, s in zip(parties, shares, strict=True)))
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
        assert all(p.preprocessing.remaining == 0 for p in parties)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["origin", "table", "width", "graph", "scale"])
async def test_wrong_binding_fails_before_open_and_burns_inventory(change):
    slot = IndexedLookup("test", (1, 1, 1, 1), 16, 64, (IndexedTableRow(-7, (0, -3, 4)),))
    async with _local(slot) as (dealer, parties, _):
        party = parties[0]
        share = dealer.split(np.array([[[[-6]]]], dtype=np.int64), "input", scale=slot.input_scale)[0]
        match = "indexed lookup table or geometry"
        if change == "origin":
            changed = replace(slot, rows=(replace(slot.rows[0], origin=-8),))
        elif change == "table":
            changed = replace(slot, rows=(replace(slot.rows[0], values=(0, 3, 4)),))
        elif change == "width":
            changed = replace(slot, rows=(replace(slot.rows[0], values=(0, -3)),))
        elif change == "graph":
            party.peer.state.commitment = replace(party.peer.state.commitment, graph_fingerprint=_digest("other"))
            changed, match = slot, "peer-bound party inventory"
        else:
            changed, match = replace(slot, input_scale=32), "admitted geometry or scale"
        with pytest.raises(SharedMPCError, match=match):
            await party.lookup_indexed(share, changed)
        assert party.peer.stats.sent_frames == 0
        assert party.preprocessing.remaining == 0 and party.peer.state.status is SessionStatus.ABORTED


@pytest.mark.asyncio
async def test_cancellation_retires_in_flight_and_unopened_slots(monkeypatch):
    first = IndexedLookup("first", (1, 1, 1, 1), 16, 64, (IndexedTableRow(20, (1, 2, 3)),))
    second = replace(first, operation_id="second")
    reached = [asyncio.Event(), asyncio.Event()]
    waiting = asyncio.Event()

    async def stall(peer, *_):
        reached[peer.state.party].set()
        await waiting.wait()

    monkeypatch.setattr(SharedPeerConnection, "exchange", stall)
    async with _local(first, second) as (dealer, parties, indexed):
        shares = dealer.split(np.full(first.shape, 21), "input", scale=16)
        tasks = [asyncio.create_task(party.lookup_indexed(share, first))
                 for party, share in zip(parties, shares, strict=True)]
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in reached)), timeout=2)
            assert [stock.remaining for stock in indexed] == [1, 1]
        finally:
            for task in tasks:
                task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
        assert all(isinstance(exc, asyncio.CancelledError) for exc in results)
        assert all(p.peer.state.status is SessionStatus.ABORTED and p.preprocessing.remaining == 0 for p in parties)
        for stock in indexed:
            with pytest.raises(SharedMPCError, match="unavailable"):
                stock.take(second)


def test_table_bytes_and_mask_bytes_are_reserved_and_full_32_preflight_refuses(monkeypatch):
    quote = shared_indexed_probe.quote_indexed_32()
    assert quote["threshold_floor_elements"] == 10_298
    assert quote["indexed_table_bytes_per_party"] == 209_920
    assert quote["indexed_material_bytes_per_party"] == 209_920 + 8 * 192
    assert quote["combined_opening_elements"] == 19_104 > quote["limits"]["opened_elements"]
    indexed, prompt = shared_indexed_probe._fixture(32, "indexed")

    def no_issuance(*args, **kwargs):
        pytest.fail("preflight must refuse before preparing correlated material")

    monkeypatch.setattr(shared_indexed_probe, "prepare_wide_steps", no_issuance)
    with pytest.raises(SharedMPCError, match="opening budget"):
        shared_indexed_probe._prepare(indexed, prompt, native_threads=4)
    _, schedule = shared_indexed_probe.indexed_sustained_schedule(indexed)
    with pytest.raises(SharedMPCError, match="key, or material budget"):
        schedule.residual_budget(opened_elements=16_384, key_bytes=209_919, body_bytes=8 << 20)
    with pytest.raises(SharedMPCError, match="key, or material budget"):
        schedule.residual_budget(opened_elements=16_384, key_bytes=2 << 20, body_bytes=211_455)
