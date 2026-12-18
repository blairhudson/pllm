"""One opening, exact signed-floor results, and delivered one-use material."""

import asyncio
from dataclasses import replace
from itertools import product
from uuid import uuid4

import numpy as np
import pytest

from pllm.runtime import shared_arithmetic_fss, shared_compact_fss
from pllm.runtime.shared_compact_fss import (
    ArithmeticComparisons,
    arithmetic_key_bytes,
    issue_arithmetic_comparisons,
)
from pllm.runtime.shared_cycle_wide import packetize_wide_preparation
from pllm.runtime.shared_mpc import PartyRuntime, SharedMPCError, reconstruct
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_session import PeerFrame, SessionStatus
from pllm.runtime.shared_wide import WideComputeParty, prepare_wide_session, prepare_wide_steps

from test_shared_wide_truncation import _digest, _parties, _prepare, _truncate


def _wide(lanes, *, unused=False, **limits):
    floors = (("floor", (lanes,), 16),)
    if unused:
        floors += (("unused", (lanes,), 16),)
    slots, _ = exact_probe_schedule(floors, "hybrid_tree")
    return prepare_wide_steps(uuid4().hex, _digest("graph"), [(slots, {})], wide_arithmetic=True, **limits)


def test_strict_u16_comparison_endpoints_and_separate_opt_in():
    edges = (0, 1, 255, 256, 32767, 32768, 65534, 65535)
    points, queries = np.array(list(product(edges, edges)), dtype=np.uint64).T
    with pytest.raises(SharedMPCError, match="domain is invalid"):
        issue_arithmetic_comparisons(points, 16)
    with pytest.raises(SharedMPCError, match="domain is invalid"):
        issue_arithmetic_comparisons(points, 17, wide=True)
    for bad in (-1, 65536, 2**64 - 1):
        with pytest.raises(SharedMPCError, match="domain is invalid"):
            issue_arithmetic_comparisons(np.array([bad]), 16, wide=True)
    pair = issue_arithmetic_comparisons(points, 16, wide=True)
    assert all(key.nbytes == 424 * points.size for key in pair)
    shares = [key.compare_once(queries) for key in pair]
    np.testing.assert_array_equal(shares[0] + shares[1], queries < points)
    assert all(key.nbytes == 0 for key in pair)


@pytest.mark.parametrize("failure", ["query", "width", "flags", "length"])
def test_invalid_dcf_input_retires_body(failure):
    left, right = issue_arithmetic_comparisons(np.array([65535]), 16, wide=True)
    body = bytearray(left._take_body())
    query = np.array([65536 if failure == "query" else 0])
    if failure == "flags":
        body[16 + 24] = 4
    elif failure == "length":
        body.pop()
    key = ArithmeticComparisons(bytes(body), 16, 0, wide=failure != "width")
    try:
        with pytest.raises(SharedMPCError, match="invalid|incomplete"):
            key.compare_once(query)
        assert key.nbytes == 0
    finally:
        right.cancel()


async def _deliver(prepared):
    packets = packetize_wide_preparation(prepared)
    inventories = []
    try:
        for role, packet in enumerate(packets):
            sent = []

            async def transfer(record):
                sent.append(len(record))
                return memoryview(record).tobytes()

            await packet.deliver(prepared.admission.session_id, role, transfer)
            assert sent == [packet.encoded.encoded_bytes]
            assert sent[0] - packet.encoded.envelope_bytes == prepared.admission.per_party_material_body_bytes
            ready = packet.prepare_offline()
            assert ready.array_bytes == prepared.admission.per_party_material_body_bytes - (
                prepared.admission.per_party_key_bytes
            )
            assert ready.point_key_body_bytes == prepared.admission.per_party_key_bytes
            inventories.append(packet.take_inventory())
            with pytest.raises(SharedMPCError, match="not READY or was consumed"):
                packet.take_inventory()
        assert all(inventory.remaining == 0 for inventory in prepared.inventories)
        return replace(prepared, inventories=tuple(inventories))
    except BaseException:
        for inventory in inventories:
            inventory.cancel()
        raise
    finally:
        for packet in packets:
            packet.cancel()


@pytest.mark.asyncio
async def test_delivered_exact_floor_for_signed_endpoints_wrap_and_carry(monkeypatch):
    # The low opened word is (mask + input) modulo 65536. Force both
    # outcomes of strict carry, equality, and the domain endpoints.
    lows = [(0, 0), (0, 65535), (65535, 0), (65535, 65535), (256, 255), (255, 256)]
    bound = (1 << 62) - 1
    values = np.array([z - r for r, z in lows] + [
        -bound, -65537, -65536, -1, 0, 65535, 65536, bound,
    ], dtype=np.int64)
    values = np.concatenate((values, np.random.default_rng(13).integers(-bound, bound, size=40)))
    random_ring = shared_arithmetic_fss._random_ring
    mask = random_ring(values.shape).copy()
    for lane, (point, _) in enumerate(lows):
        mask[lane] = (0xFFFFFFFFFFFF0000 if lane % 2 else 0x8000000000000000) | point
    assert {int(r) + int(x) + (1 << 62) >= 1 << 64 for r, x in zip(mask, values, strict=True)} == {True, False}
    with monkeypatch.context() as patch:
        first_mask = mask

        def next_ring(shape):
            nonlocal first_mask
            if first_mask is None:
                return random_ring(shape)
            result, first_mask = first_mask, None
            return result

        patch.setattr(shared_arithmetic_fss, "_random_ring", next_ring)
        prepared = _wide(values.size, for_delivery=True)
    assert prepared.admission.slots[0].low_bits == 0
    assert prepared.admission.per_party_key_bytes == values.size * arithmetic_key_bytes(16)
    assert prepared.admission.per_party_material_body_bytes == values.size * 448
    assert prepared.carry_triples_per_party == prepared.expanded_prefix_bytes_per_party == 0
    prepared = await _deliver(prepared)
    parties = _parties(prepared)
    try:
        shares = prepared.dealer.split(values, "input", scale=1 << 22)
        outputs = await _truncate(parties, shares, "floor", 16)
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), values // 65536)
        for party, output in zip(parties, outputs, strict=True):
            assert output.scale == 64
            assert party.peer.stats.sent_frames == party.peer.stats.received_frames == 1
            assert party.runtime.stats.opened_elements == values.size
            assert party.runtime.stats.multiplication_rounds == party.preprocessing.remaining == 0
    finally:
        for party in parties:
            await party.close()


@pytest.mark.parametrize(("lanes", "core", "limits", "error"), [
    (16_385, {}, {"opened_element_budget": 16_385}, "opening budget"),
    (4_947, {}, {"max_key_bytes_per_party": 4_947 * 424}, "material budget"),
    (1, {"large_core": (349_526,)}, {"max_material_body_bytes_per_party": 9 << 20}, "material budget"),
    (2, {}, {"max_key_bytes_per_party": 847}, "material budget"),
    (2, {}, {"max_material_body_bytes_per_party": 895}, "material budget"),
])
def test_wide_arithmetic_never_issues_over_cap(monkeypatch, lanes, core, limits, error):
    def forbidden(*args):
        pytest.fail("correlated material allocated before whole-response admission")

    monkeypatch.setattr(shared_arithmetic_fss, "_random_ring", forbidden)
    with pytest.raises(SharedMPCError, match=error):
        _prepare((("floor", (lanes,), 16),), core, wide_arithmetic=True, **limits)


def test_exact_admission_caps_and_bound_schedule():
    arithmetic = _wide(2, max_key_bytes_per_party=848, max_material_body_bytes_per_party=896)
    # Use identical session/graph ids to isolate the schedule commitment.
    slots, _ = exact_probe_schedule((("floor", (2,), 16),), "hybrid_tree")
    split = prepare_wide_session(
        arithmetic.admission.session_id, arithmetic.admission.graph_digest, slots, {},
    )
    try:
        assert arithmetic.admission.schedule_digest != split.admission.schedule_digest
        assert arithmetic.dependent_duplex_rounds == arithmetic.inventory_entries_per_party == 1
        party = _parties(split)[0]
        with pytest.raises(SharedMPCError, match="peer-bound session admission"):
            WideComputeParty(
                PartyRuntime(arithmetic.admission.session_id, 0), party.peer, arithmetic.inventories[0],
                max_opening_elements=2,
            )
    finally:
        for preparation in (arithmetic, split):
            for inventory in preparation.inventories:
                inventory.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["replay", "bad-opening", "cancel", "operation-limit"])
async def test_wide_arithmetic_burns_pending_and_unused_material(monkeypatch, failure):
    def tamper(payload):
        if b"truncate.fss.ring" not in payload:
            return payload
        frame = PeerFrame.unpack(payload, max_payload_bytes=4096)
        return replace(frame, payload=b"invalid opening").pack()

    prepared = _wide(1, unused=True)
    parties = _parties(
        prepared, tamper=tamper if failure == "bad-opening" else None,
        maximum_operations=1 if failure == "operation-limit" else 2,
    )
    keys = [mask._comparison_table for inventory in prepared.inventories for mask in inventory._direct.values()]
    shares = prepared.dealer.split([-1], "input", scale=65536)
    try:
        if failure == "bad-opening":
            with pytest.raises(ExceptionGroup):
                await _truncate(parties, shares, "floor", 16)
            assert parties[1].peer.state.status is SessionStatus.ABORTED
        elif failure == "cancel":
            entered = asyncio.Event()
            socket = parties[0].peer.socket
            send = socket.send

            async def stalled(payload):
                if b"truncate.fss.ring" in payload:
                    entered.set()
                    await asyncio.Future()
                await send(payload)

            monkeypatch.setattr(socket, "send", stalled)
            task = asyncio.create_task(_truncate(parties, shares, "floor", 16))
            await asyncio.wait_for(entered.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert all(party.peer.state.status is SessionStatus.ABORTED for party in parties)
        else:
            await _truncate(parties, shares, "floor", 16)
            operation = "unused" if failure == "operation-limit" else "floor"
            error = "peer operation limit" if failure == "operation-limit" else "unavailable or consumed"
            for party, share in zip(parties, shares, strict=True):
                with pytest.raises(SharedMPCError, match=error):
                    await party.truncate(share, operation, bits=16, signed_bound=2)
                assert party.peer.stats.sent_frames == 1
                assert party.peer.state.status is SessionStatus.ABORTED
    finally:
        for party in parties:
            await party.close()
    assert all(not inv.remaining and not inv._direct_in_flight for inv in prepared.inventories)
    assert all(key.nbytes == 0 for key in keys)


@pytest.mark.asyncio
async def test_native_wide_delivery_matches_python_and_does_not_fallback(monkeypatch):
    executor = NativeArithmeticExecutor(threads=2)
    values = np.resize(np.array([-(1 << 62) + 1, -65537, -1, 0, 65535, 65536, (1 << 62) - 1]), 300)
    with pytest.raises(ValueError, match="geometry"):
        executor._executor.issue(b"\xff\xff", 16)

    def forbidden(*args, **kwargs):
        pytest.fail("wide native arithmetic fell back to Python")

    python_evaluations = []
    reference_share = shared_compact_fss._dcf_share

    def count_reference(body, party, bits, query):
        python_evaluations.append(party)
        return reference_share(body, party, bits, query)

    monkeypatch.setattr(shared_compact_fss, "_dcf_keys", forbidden)
    monkeypatch.setattr(shared_compact_fss, "_dcf_share", count_reference)
    with executor.activate():
        prepared = _wide(values.size, for_delivery=True)
    prepared = await _deliver(prepared)
    parties = _parties(prepared, elements=values.size)
    try:
        left, right = prepared.dealer.split(values, "input", scale=65536)
        bound = (1 << 62) - 1

        async def native_role():
            with executor.activate():
                return await parties[1].truncate(right, "floor", bits=16, signed_bound=bound)

        # Evaluate one role in Python and one natively to verify wire parity.
        outputs = await asyncio.gather(
            parties[0].truncate(left, "floor", bits=16, signed_bound=bound), native_role(),
        )
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), values // 65536)
        assert python_evaluations == [0] * values.size
        assert all(party.peer.stats.sent_frames == 1 and not party.preprocessing.remaining for party in parties)
    finally:
        for party in parties:
            await party.close()
