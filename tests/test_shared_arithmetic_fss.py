"""Direct arithmetic comparison and signed exact floors through real peer sessions."""

import asyncio
import hashlib
from dataclasses import replace
from math import prod
from uuid import uuid4

import numpy as np
import pytest

import pllm.runtime.shared_arithmetic_fss as arithmetic
from pllm.runtime.shared_arithmetic_fss import ArithmeticFssComputeParty, ArithmeticFssDealer
from pllm.runtime.shared_mpc import (
    ExactSessionSlot,
    PartyRuntime,
    PreprocessingBurnLedger,
    ReferenceDealer,
    SharedMPCError,
    reconstruct,
)
from pllm.runtime.shared_norm_probe import _LocalSocket
from pllm.runtime.shared_session import (
    PeerFrame,
    SessionStatus,
    SharedPeerConnection,
    SharedSessionCommitment,
    SharedSessionState,
)


def _digest(label):
    return hashlib.sha256(label.encode()).hexdigest()


def _dealer(slots, core=None, **limits):
    return ArithmeticFssDealer(uuid4().hex, _digest("graph"), slots, core, **limits)


def _parties(
    dealer, *, sockets=_LocalSocket, max_elements=4096, max_payload=256 * 1024,
    mismatch_handshake=False,
):
    admission = dealer.admission
    inventories = dealer.issue()
    fingerprints = (_digest("p0"), _digest("p1"))
    commitment = SharedSessionCommitment(
        admission.session_id, "model", _digest("model"), admission.graph_digest, _digest("scales"),
        fingerprints, dealer.maximum_operations, admission.schedule_digest,
    )
    queues = (asyncio.Queue(), asyncio.Queue())
    return tuple(ArithmeticFssComputeParty(
        PartyRuntime(
            admission.session_id, i, burn_ledger=PreprocessingBurnLedger(capacity=64),
        ),
        SharedPeerConnection(
            SharedSessionState(
                replace(commitment, model_fingerprint=_digest("different"))
                if i == 1 and mismatch_handshake else commitment,
                party=i,
            ),
            sockets(queues[i], queues[1 - i]), max_payload_bytes=max_payload,
            authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=2,
        ),
        inventories[i], max_opening_elements=max_elements,
    ) for i in range(2))


async def _floor(parties, values, operation, bits, *, signed_bound=1 << 20):
    dealer = ReferenceDealer(parties[0].runtime.session_id)
    inputs = dealer.split(values, f"{operation}.input", scale=1 << bits)
    return await asyncio.gather(*(
        party.truncate(inputs[i], operation, bits=bits, signed_bound=signed_bound)
        for i, party in enumerate(parties)
    ))


@pytest.mark.parametrize("bits", range(1, 11))
def test_additive_comparison_exhausts_every_threshold_and_query(bits):
    domain = 1 << bits
    words = np.arange(domain, dtype=np.uint64)
    a, b = arithmetic._comparison_tables(
        words, bits, bytes(range(32)), _digest("test"), "exhaustive",
    )
    np.testing.assert_array_equal(a + b, words[None, :] < words[:, None])
    assert a.nbytes == b.nbytes == 8 * domain**2
    assert not a.flags.writeable and not b.flags.writeable


@pytest.mark.parametrize("bits", [1, 4, 10])
def test_signed_boundary_floors_with_forced_mask_wraps(monkeypatch, bits):
    divisor = 1 << bits
    limit = (1 << 62) - 1
    values = np.array([
        -limit, -limit + divisor, -divisor - 1, -divisor, -divisor + 1,
        -1, 0, 1, divisor - 1, divisor, divisor + 1, limit - divisor, limit,
    ], dtype=np.int64)
    masks = np.array([0, divisor - 1, 1 << 63, (1 << 64) - 1], dtype=np.uint64)
    values = np.broadcast_to(values, (masks.size, values.size))
    mask_words = np.broadcast_to(masks[:, None], values.shape).copy()
    real_random = arithmetic._random_ring
    calls = 0

    def controlled_mask(shape):
        nonlocal calls
        calls += 1
        if calls == 1:
            assert shape == values.shape
            return mask_words
        return real_random(shape)

    monkeypatch.setattr(arithmetic, "_random_ring", controlled_mask)

    async def run():
        dealer = _dealer((ExactSessionSlot("floor", values.shape, bits, "fss"),))
        parties = _parties(dealer)
        try:
            output = await _floor(parties, values, "floor", bits, signed_bound=limit)
            np.testing.assert_array_equal(reconstruct(*output).view(np.int64), values // divisor)
            assert output[0].scale == output[1].scale == 1
            for party in parties:
                assert party.peer.stats.sent_frames == party.peer.stats.received_frames == 1
                assert party.runtime.stats.multiplication_rounds == 0
                assert party.runtime.stats.opened_elements == values.size
                assert party.preprocessing.remaining == 0
        finally:
            await asyncio.gather(*(party.close() for party in parties))

    asyncio.run(run())


def test_mixed_session_interleaves_short_long_and_core_operations():
    async def run():
        shape = (2, 3)
        slots = (
            ExactSessionSlot("first", shape, 10, "fss"),
            ExactSessionSlot("wide", shape, 24, "hybrid_tree", 8),
            ExactSessionSlot("last", shape, 1, "fss"),
        )
        dealer = _dealer(slots, {"product": shape})
        parties = _parties(dealer)
        values = np.array([[-777, -31, -1], [0, 511, 1025]], dtype=np.int64)
        try:
            first = await _floor(parties, values, "first", 10)
            wide = await _floor(parties, values * 108_928, "wide", 24, signed_bound=1 << 30)
            last = await _floor(parties, values, "last", 1)
            product = await asyncio.gather(*(
                party.multiply(wide[i], last[i], "product") for i, party in enumerate(parties)
            ))
            np.testing.assert_array_equal(reconstruct(*first).view(np.int64), values // 1024)
            wide_expected = (values * 108_928) // (1 << 24)
            np.testing.assert_array_equal(reconstruct(*wide).view(np.int64), wide_expected)
            np.testing.assert_array_equal(
                reconstruct(*product).view(np.int64), wide_expected * (values // 2),
            )
            assert dealer.admission.total_opened_elements == 3 * prod(shape)
            assert all(party.preprocessing.remaining == 0 for party in parties)
            assert all(party.peer.stats.sent_frames == dealer.maximum_operations for party in parties)
        finally:
            await asyncio.gather(*(party.close() for party in parties))

    asyncio.run(run())


def test_dealer_preflight_caps_width_and_schedule_identity(monkeypatch):
    def forbidden_random(_):
        pytest.fail("preflight sampled randomness")

    monkeypatch.setattr(arithmetic, "_random_ring", forbidden_random)
    short = ExactSessionSlot("floor", (2,), 10, "fss")
    with pytest.raises(SharedMPCError, match="table byte cap"):
        _dealer((short,), max_table_bytes_per_party=16_383)
    with pytest.raises(SharedMPCError, match="material body budget"):
        _dealer((short,), max_material_body_bytes_per_party=16_383)
    with pytest.raises(SharedMPCError, match="short fss"):
        _dealer((replace(short, bits=11),))
    with pytest.raises(SharedMPCError, match="duplicated"):
        _dealer((short, ExactSessionSlot("long", (1,), 16, "hybrid_tree", 8)), {"long.bit": (1,)})
    dealer = _dealer((short,), max_table_bytes_per_party=16_384)
    assert dealer.footprint.direct_comparison_ready_bytes_per_party == 16_384
    assert dealer.footprint.encoded_material_body_bytes_by_party == (80, 16_432)
    legacy = ReferenceDealer(dealer.admission.session_id, opened_element_budget=2)
    legacy_admission = legacy.admit_exact_session(dealer.admission.graph_digest, (short,))
    assert legacy_admission.schedule_digest != dealer.admission.schedule_digest


@pytest.mark.parametrize(("failure", "message"), [
    ("shift", "shift or shape"), ("shape", "shift or shape"), ("gap", "strict signed gap"),
    ("scale", "scale cannot be truncated"), ("elements", "element or payload limit"),
    ("payload", "element or payload limit"),
])
def test_invalid_requests_abort_and_burn_unused_inventory(failure, message):
    async def run():
        slots = (ExactSessionSlot("first", (2,), 2, "fss"), ExactSessionSlot("next", (2,), 2, "fss"))
        parties = _parties(
            _dealer(slots), max_elements=1 if failure == "elements" else 4096,
            max_payload=1 if failure == "payload" else 256 * 1024,
        )
        party = parties[0]
        dealer = ReferenceDealer(party.runtime.session_id)
        value, _ = dealer.split(
            [1] if failure == "shape" else [1, 2], "input",
            scale=2 if failure == "scale" else 4,
        )
        try:
            await asyncio.gather(*(p.peer.handshake() for p in parties))
            with pytest.raises(SharedMPCError, match=message):
                await party.truncate(
                    value, "first", bits=3 if failure == "shift" else 2,
                    signed_bound=(1 << 62) if failure == "gap" else 64,
                )
            assert party.peer.stats.sent_frames == 0
            assert party.preprocessing.remaining == 0
            assert party.peer.state.status is SessionStatus.ABORTED
        finally:
            await asyncio.gather(*(p.close() for p in parties))

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["replay", "inner_frame", "handshake", "cancellation"])
def test_one_use_and_failed_transcripts_retire_direct_masks(failure):
    class CorruptOpening(_LocalSocket):
        async def send(self, payload):
            if self.uploaded_bytes:
                frame = PeerFrame.unpack(payload, max_payload_bytes=256 * 1024)
                payload = replace(frame, payload=b"invalid").pack()
            await super().send(payload)

    async def run():
        slots = (ExactSessionSlot("first", (1,), 2, "fss"), ExactSessionSlot("unused", (1,), 2, "fss"))
        dealer = _dealer(slots)
        parties = _parties(
            dealer, sockets=CorruptOpening if failure == "inner_frame" else _LocalSocket,
            mismatch_handshake=failure == "handshake",
        )
        with pytest.raises(SharedMPCError, match="already consumed"):
            dealer.issue()
        value = ReferenceDealer(dealer.admission.session_id).split([3], "input", scale=4)
        retained_test_handles = [p.preprocessing._direct["first"] for p in parties]
        try:
            if failure == "replay":
                await _floor(parties, [3], "first", 2)
                with pytest.raises(SharedMPCError, match="unavailable or consumed"):
                    await parties[0].truncate(value[0], "first", bits=2, signed_bound=64)
                affected = parties[:1]
            elif failure == "cancellation":
                await asyncio.gather(*(p.peer.handshake() for p in parties))
                call = asyncio.create_task(
                    parties[0].truncate(value[0], "first", bits=2, signed_bound=64),
                )
                await parties[1].peer.socket.recv(256 * 1024)
                call.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await call
                affected = parties[:1]
            else:
                outcomes = await asyncio.gather(*(
                    p.truncate(value[i], "first", bits=2, signed_bound=64)
                    for i, p in enumerate(parties)
                ), return_exceptions=True)
                expected = "opening" if failure == "inner_frame" else "commitment"
                assert all(isinstance(exc, SharedMPCError) and expected in str(exc) for exc in outcomes)
                affected = parties
            for i, party in enumerate(affected):
                assert party.peer.state.status is SessionStatus.ABORTED
                assert party.preprocessing.remaining == 0
                with pytest.raises(SharedMPCError, match="already consumed"):
                    retained_test_handles[i].carry(np.array([0], dtype=np.uint64))
        finally:
            await asyncio.gather(*(party.close() for party in parties))
        assert all(party.preprocessing.remaining == 0 for party in parties)

    asyncio.run(run())
