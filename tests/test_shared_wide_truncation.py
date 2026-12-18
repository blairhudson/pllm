"""Split-byte borrow, mixed exact rounds and one-use material lifecycle."""

import asyncio
import hashlib
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_wide_probe import run_shared_wide_probe
from pllm.runtime import shared_wide
from pllm.runtime.shared_mpc import (
    ExactSessionSlot,
    PartyRuntime,
    PreprocessingBurnLedger,
    SharedMPCError,
    reconstruct,
)
from pllm.runtime.shared_norm_probe import _LocalSocket, exact_probe_schedule
from pllm.runtime.shared_session import (
    PeerFrame,
    SessionStatus,
    SharedPeerConnection,
    SharedSessionCommitment,
    SharedSessionState,
)
from pllm.runtime.shared_wide import WIDE_TRUNCATION_METHOD, WideComputeParty, prepare_wide_session


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _prepare(floors, core=None, **limits):
    slots, _ = exact_probe_schedule(floors, "hybrid_tree")
    return prepare_wide_session(uuid4().hex, _digest("graph"), slots, core or {}, **limits)


def _parties(prepared, *, tamper=None, mismatched_commitment=False, **limits):
    admission = prepared.admission
    fingerprints = (_digest("p0"), _digest("p1"))
    commitment = SharedSessionCommitment(
        admission.session_id, "model", _digest("model"), admission.graph_digest, _digest("scale"),
        fingerprints, limits.get("maximum_operations", prepared.dependent_duplex_rounds),
        admission.schedule_digest,
    )
    queues = asyncio.Queue(), asyncio.Queue()

    class Socket(_LocalSocket):
        async def send(self, payload):
            if tamper is not None:
                payload = tamper(payload)
            await super().send(payload)

    parties = []
    for i, inventory in enumerate(prepared.inventories):
        own_commitment = commitment
        if i == 0 and mismatched_commitment:
            own_commitment = replace(commitment, model_fingerprint=_digest("other-model"))
        socket = (Socket if i == 0 else _LocalSocket)(queues[i], queues[1 - i])
        peer = SharedPeerConnection(
            SharedSessionState(own_commitment, party=i), socket,
            max_payload_bytes=limits.get("max_payload_bytes", 4096),
            authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=1,
        )
        runtime = PartyRuntime(
            admission.session_id, i, burn_ledger=PreprocessingBurnLedger(capacity=prepared.inventory_entries_per_party),
        )
        parties.append(WideComputeParty(runtime, peer, inventory, max_opening_elements=limits.get("elements", 128)))
    return parties


async def _truncate(parties, shares, name, bits, *, bound=(1 << 62) - 1):
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(party.truncate(share, name, bits=bits, signed_bound=bound))
                 for party, share in zip(parties, shares, strict=True)]
    return tuple(task.result() for task in tasks)


def test_signed_floor_for_forced_byte_borrows_wraps_and_random_words(monkeypatch):
    # Mask/opened low words force high-less/high-greater, equal high with
    # low-less/low-greater/equal, predecessor boundary zero and maximum byte.
    low_words = [(0x0100, 0x00FF), (0x00FF, 0x0100), (0x00FF, 0x0000), (0x0000, 0x00FF),
                 (0xFFFF, 0xFFFE), (0xFFFE, 0xFFFF), (0xFFFF, 0xFFFF), (0x0000, 0x0000)]
    encoded = np.array([opened - mask for mask, opened in low_words], dtype=np.int64)
    edge = np.array([-(1 << 62) + 1, -65537, -65536, -1, 0, 65535, 65536, (1 << 62) - 1], dtype=np.int64)
    random = np.random.default_rng(12).integers(-(1 << 62) + 1, (1 << 62), size=32, dtype=np.int64)
    values = np.concatenate((encoded, edge, random)).reshape(2, 3, 8)
    chosen = shared_wide._random_ring(values.shape).copy()
    for index, (mask_low, _) in enumerate(low_words):
        chosen.flat[index] = (0xFFFFFFFFFFFF0000 if index % 2 else 0x8000000000000000) | mask_low
    modulus = 1 << 64
    assert {int(r) + int(x) + (1 << 62) >= modulus
            for r, x in zip(chosen.flat, values.flat, strict=True)} == {True, False}
    random_ring = shared_wide._random_ring
    monkeypatch.setattr(shared_wide, "_random_ring", lambda shape: chosen if shape == values.shape else random_ring(shape))

    async def run():
        prepared = _prepare((("floor", values.shape, 16),))
        parties = _parties(prepared)
        shares = prepared.dealer.split(values, "input", scale=1 << 22)
        outputs = await _truncate(parties, shares, "floor", 16)
        expected = np.array([int(value) // 65536 for value in values.flat]).reshape(values.shape)
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
        assert all(output.scale == 64 for output in outputs)
        assert all(party.runtime.stats.multiplication_rounds == 1 for party in parties)
        assert all(party.peer.stats.sent_frames == party.peer.stats.received_frames == 3 for party in parties)
        assert all(inventory.remaining == 0 for inventory in prepared.inventories)

    asyncio.run(run())


def test_mixed_schedule_executes_short_wide_and_other_tree_slots():
    async def run():
        values = np.array([[-65537, -257, -1], [255, 256, 65535]], dtype=np.int64)
        floors = tuple((f"floor{bits}", values.shape, bits) for bits in (5, 16, 12))
        prepared = _prepare(floors, {"core": values.shape})
        parties = _parties(prepared)
        assert tuple(slot.method for slot in prepared.admission.slots) == (
            "fss", WIDE_TRUNCATION_METHOD, "hybrid_tree",
        )
        assert all(
            party.peer.state.commitment.schedule_digest == party.preprocessing.exact_admission.schedule_digest
            for party in parties
        )
        for operation, _, bits in floors:
            shares = prepared.dealer.split(values, "input", scale=1 << bits)
            outputs = await _truncate(parties, shares, operation, bits)
            np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), values // (1 << bits))
        shares = prepared.dealer.split(values, "input")
        squares = await asyncio.gather(*(party.multiply(share, share, "core")
                                         for party, share in zip(parties, shares, strict=True)))
        np.testing.assert_array_equal(reconstruct(*squares).view(np.int64), values**2)
        assert all(party.peer.stats.sent_frames == prepared.dependent_duplex_rounds for party in parties)
        assert all(inventory.remaining == 0 for inventory in prepared.inventories)

    asyncio.run(run())


@pytest.mark.parametrize(("key_cap", "body_cap", "selected"), [
    (868, 1024, True),
    (867, 1024, False),
    (868, 1023, False),
])
@pytest.mark.asyncio
async def test_direct_tables_spend_whole_session_budget_cheapest_first(key_cap, body_cap, selected):
    # Reserve split-byte (459 key / 534 body), 8-bit stock (153 / 186)
    # and one core triple (0 / 24). The later 5-bit table needs 256 / 280.
    floors = (("expensive", (1,), 8), ("wide", (1,), 16), ("cheap", (1,), 5))
    slots, _ = exact_probe_schedule(floors, "hybrid_tree")
    prepared = shared_wide.prepare_wide_steps(
        uuid4().hex, _digest("graph"), [(slots[:2], {"core": (1,)}), (slots[2:], {})],
        direct_comparisons=True, max_key_bytes_per_party=key_cap, max_material_body_bytes_per_party=body_cap,
    )
    assert [step.direct_floors for step in prepared.steps] == [0, int(selected)]
    assert prepared.admission.per_party_key_bytes == (868 if selected else 714)
    assert prepared.admission.per_party_material_body_bytes == (1024 if selected else 879)
    parties = _parties(prepared)
    for name, _, bits in floors:
        shares = prepared.dealer.split([-257], "input", scale=1 << bits)
        results = await _truncate(parties, shares, name, bits)
        assert reconstruct(*results).view(np.int64).item() == -257 // (1 << bits)
    shares = prepared.dealer.split([2], "input")
    await asyncio.gather(*(p.multiply(s, s, "core") for p, s in zip(parties, shares, strict=True)))
    assert all(p.peer.stats.sent_frames == 8 - int(selected) for p in parties)
    assert all(p.preprocessing.remaining == 0 for p in parties)


def test_replay_aborts_and_retires_other_prepared_masks():
    async def run():
        prepared = _prepare((("floor", (1,), 16), ("unused", (1,), 16)))
        parties = _parties(prepared)
        saved = [tuple(key for mask in inventory._wide_masks.values() for key in mask.keys)
                 for inventory in prepared.inventories]
        shares = prepared.dealer.split([-1], "input", scale=65536)
        await _truncate(parties, shares, "floor", 16)
        assert all([key.expanded_bytes for key in keys] == [0] * 3 + [32] * 3 for keys in saved)
        for party, share in zip(parties, shares, strict=True):
            with pytest.raises(SharedMPCError, match="unavailable or consumed"):
                await party.truncate(share, "floor", bits=16, signed_bound=10)
        assert all(party.peer.state.status is SessionStatus.ABORTED for party in parties)
        assert all(party.peer.stats.sent_frames == 3 for party in parties)
        assert all(inventory.remaining == 0 for inventory in prepared.inventories)
        assert all(key.expanded_bytes == 0 for keys in saved for key in keys)

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["bad-padding", "replayed-frame", "commitment"])
def test_peer_failure_burns_active_and_unused_material(failure):
    async def run():
        def tamper(payload):
            if b"truncate.wide.bits" not in payload:
                return payload
            frame = PeerFrame.unpack(payload, max_payload_bytes=4096)
            if failure == "bad-padding":
                return replace(frame, payload=b"\x80").pack()
            return replace(frame, sequence=0).pack()

        prepared = _prepare((("floor", (1,), 16), ("unused", (1,), 16)))
        keys = tuple(key for inventory in prepared.inventories for mask in inventory._wide_masks.values()
                     for key in mask.keys)
        parties = _parties(
            prepared, tamper=tamper if failure != "commitment" else None,
            mismatched_commitment=failure == "commitment",
        )
        shares = prepared.dealer.split([-1], "input", scale=65536)
        with pytest.raises(ExceptionGroup) as error:
            await _truncate(parties, shares, "floor", 16)
        expected_message = {
            "bad-padding": "comparison opening or key",
            "replayed-frame": "replayed or out of order",
            "commitment": "commitment does not match",
        }[failure]
        assert any(expected_message in str(exc) for exc in error.value.exceptions)
        assert all(party.peer.state.status is SessionStatus.ABORTED for party in parties)
        assert all(inventory.remaining == 0 and not inventory._in_flight for inventory in prepared.inventories)
        assert all(key.expanded_bytes == 0 for key in keys)

    asyncio.run(run())


def test_public_admission_and_peer_preflight_fail_before_opening(monkeypatch):
    # Baseline body fits in 500 bytes, but split-byte body is 534 bytes.
    def forbidden_issue(*args):
        pytest.fail("issued material before final admission")

    with monkeypatch.context() as ctx:
        ctx.setattr(shared_wide, "_issue_wide", forbidden_issue)
        with pytest.raises(SharedMPCError, match="material budget"):
            _prepare((("floor", (1,), 16),), max_material_body_bytes_per_party=500)
        with pytest.raises(SharedMPCError, match="material budget"):
            _prepare((("floor", (1,), 16),), max_key_bytes_per_party=300)
        with pytest.raises(SharedMPCError, match="opening budget"):
            _prepare((("floor", (2,), 16),), opened_element_budget=1)
        with pytest.raises(SharedMPCError, match="colliding opening"):
            _prepare((("floor", (1,), 16),), {"floor.wide.bits": (1,)})
        with pytest.raises(SharedMPCError, match="16-bit slot"):
            _prepare((("only_narrow", (1,), 8),))

    async def run():
        cases = [
            ({}, 16, 1 << 62, 65536, "strict signed gap"),
            ({}, 15, 1, 65536, "shape or shift"),
            ({}, 16, 1, 65535, "tensor scale"),
            ({"max_payload_bytes": 40}, 16, 1, 65536, "peer opening or operation limit"),
            ({"maximum_operations": 2}, 16, 1, 65536, "peer opening or operation limit"),
        ]
        for limits, bits, bound, scale, message in cases:
            prepared = _prepare((("floor", (1,), 16),))
            party = _parties(prepared, **limits)[0]
            share = prepared.dealer.split([-1], "input", scale=scale)[0]
            with pytest.raises(SharedMPCError, match=message):
                await party.truncate(share, "floor", bits=bits, signed_bound=bound)
            assert party.peer.socket.uploaded_bytes == party.runtime.stats.opened_elements == 0
            assert party.peer.state.status is SessionStatus.ABORTED
            assert prepared.inventories[0].remaining == 0
            prepared.inventories[1].cancel()

    asyncio.run(run())


def test_cancellation_during_masked_opening_clears_pending_material():
    async def run():
        prepared = _prepare((("floor", (1,), 16), ("unused", (1,), 16), ("short", (1,), 5)),
                            direct_comparisons=True)
        tables = [inventory._direct["short"] for inventory in prepared.inventories]
        parties = _parties(prepared)
        keys = tuple(key for inventory in prepared.inventories for mask in inventory._wide_masks.values()
                     for key in mask.keys)
        entered = asyncio.Event()
        hold = asyncio.Event()
        socket = parties[0].peer.socket
        send = socket.send

        async def blocked(payload):
            if b"truncate.wide.open" in payload:
                entered.set()
                await hold.wait()
            await send(payload)

        socket.send = blocked
        shares = prepared.dealer.split([-1], "input", scale=65536)
        operation = asyncio.create_task(_truncate(parties, shares, "floor", 16))
        await asyncio.wait_for(entered.wait(), timeout=1)
        operation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await operation
        assert all(party.peer.state.status is SessionStatus.ABORTED for party in parties)
        assert all(inventory.remaining == 0 and not inventory._in_flight for inventory in prepared.inventories)
        assert all(key.expanded_bytes == 0 for key in keys)
        assert all(mask._comparison_table is None for mask in tables)

    asyncio.run(run())


def test_wide_prepare_is_bound_to_actual_schedule():
    session = uuid4().hex
    graph = _digest("graph")
    slots = (ExactSessionSlot("op", (1,), 16, "hybrid_tree", 8),)
    first = prepare_wide_session(session, graph, slots, {"extra_a": (1,)})
    second = prepare_wide_session(session, graph, slots, {"extra_b": (1,)})
    try:
        assert first.admission.schedule_digest != second.admission.schedule_digest
        peer = _parties(first)[0].peer
        with pytest.raises(SharedMPCError, match="peer-bound session admission"):
            WideComputeParty(PartyRuntime(session, 0), peer, second.inventories[0], max_opening_elements=8)
    finally:
        for inventory in (*first.inventories, *second.inventories):
            inventory.cancel()


def test_bound_inventory_cannot_refill_and_failed_core_operation_cancels_it():
    async def run():
        prepared = _prepare((("floor", (1,), 16),))
        party = _parties(prepared)[0]
        try:
            share = prepared.dealer.split([1], "input")[0]
            extra = prepared.dealer.multiplication_triples((1,), "extra")[0]
            with pytest.raises(SharedMPCError, match="already bound"):
                party.preprocessing.add_triple("extra", extra)
            with pytest.raises(SharedMPCError, match="unavailable or consumed"):
                await party.multiply(share, share, "extra")
            assert party.preprocessing.remaining == party.peer.stats.sent_frames == 0
            assert party.peer.state.status is SessionStatus.ABORTED
        finally:
            for inventory in prepared.inventories:
                inventory.cancel()

    asyncio.run(run())


def test_matched_probe_reports_rounds_bytes_and_preparation_tradeoff():
    report = asyncio.run(run_shared_wide_probe(elements=8, repetitions=2))
    tree, split = report["arms"]
    assert report["independent_integer_oracle"]
    assert (tree["dependent_duplex_rounds"], split["dependent_duplex_rounds"]) == (6, 3)
    assert sum(split["directed_peer_bytes"]) < sum(tree["directed_peer_bytes"])
    assert split["material_per_party"]["logical_body_bytes"] > tree["material_per_party"]["logical_body_bytes"]
    assert split["material_per_party"]["carry_triples"] == 8
    assert split["material_per_party"]["fss_keys"] == 24
