"""Compact carry material, exact floors and inventory failure behavior."""

import asyncio
import hashlib
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_layer_probe import prepare_shared_steps
from pllm.runtime import shared_arithmetic_fss, shared_wide
from pllm.runtime.shared_compact_fss import (
    _dcf_keys, _dcf_share, _packed_point_keys, arithmetic_key_bytes,
    issue_arithmetic_comparisons, packed_point_key_bytes,
)
from pllm.runtime.shared_dpf import PointKeyDealer
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_session import PeerFrame, SessionStatus

from test_shared_wide_truncation import _parties, _truncate


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 8, 10])
def test_additive_comparison_matches_strict_unsigned_threshold(bits):
    size = 1 << bits
    rng = np.random.default_rng(bits)
    points = range(size) if bits <= 5 else (0, 1, size // 2, size - 1, *rng.integers(size, size=8))
    for point in points:
        keys = _dcf_keys(int(point), bits)
        assert all(len(body) == arithmetic_key_bytes(bits) for body in keys)
        for query in range(size):
            shares = [_dcf_share(body, party, bits, query) for party, body in enumerate(keys)]
            assert (sum(shares) % (1 << 64)) == (query < point)


@pytest.mark.parametrize("bits", [2, 4, 7, 8, 9, 10])
def test_packed_point_strict_suffix_and_retirement(bits):
    size = 1 << bits
    dealer = PointKeyDealer("test")
    queries = (0, 1, size // 2 - 1, size // 2, size - 2, size - 1)
    for point in queries:
        for index, query in enumerate(queries):
            a, b = _packed_point_keys(dealer, f"{point}.{index}", point, bits)
            for key in (a, b):
                assert len(key._body) == key.key_bytes == packed_point_key_bytes(bits)
                key.prepare()
                assert key._body is None and key.expanded_bytes == (size + 7) // 8
            assert a.less_than_share(query) ^ b.less_than_share(query) == (query < point)
            assert a.expanded_bytes == b.expanded_bytes == 0
            with pytest.raises(SharedMPCError, match="unavailable"):
                a.less_than_share(query)


def test_arithmetic_batch_bad_query_consumes_body():
    a, b = issue_arithmetic_comparisons(np.array([0, 255], dtype=np.uint64), 8)
    assert a.nbytes == b.nbytes == 2 * arithmetic_key_bytes(8)
    with pytest.raises(SharedMPCError, match="query is invalid"):
        a.compare_once(np.array([1, 256]))
    assert a.nbytes == 0
    with pytest.raises(SharedMPCError, match="incomplete"):
        a.compare_once(np.array([1, 0]))
    b.cancel()
    assert b.nbytes == 0


def _schedule(direct_lanes=1):
    return (
        ("direct", (direct_lanes,), 8), ("dense", (1,), 2), ("wide", (1,), 16),
        ("packed", (256,), 7), ("tree", (1,), 12),
    )


def _prepare(direct_lanes=1, **limits):
    slots, _ = exact_probe_schedule(_schedule(direct_lanes), "hybrid_tree")
    return shared_wide.prepare_wide_steps(
        uuid4().hex, hashlib.sha256(b"compact-graph").hexdigest(), [(slots, {})],
        compact_comparisons=True, **limits,
    )


@pytest.mark.asyncio
async def test_mixed_exact_signed_floors_and_one_opening_dcf():
    rng = np.random.default_rng(71)
    edges = np.array([-(1 << 62) + 1, -65537, -65536, -257, -256, -1, 0, 255, 256, (1 << 62) - 1])
    values = np.concatenate((edges, rng.integers(-(1 << 62) + 1, 1 << 62, 42)))
    # Force both full-ring wrap cases and mixed low-bit borrows; only the
    # first draw is the clear test-dealer mask. Share draws stay independent.
    mask = np.array([((1 << 64) - 256 if i % 2 else 1 << 63) | (i * 37 % 256)
                     for i in range(values.size)], dtype=np.uint64)
    assert {int(r) + int(x) + (1 << 62) >= 1 << 64 for r, x in zip(mask, values, strict=True)} == {True, False}
    assert {((int(r) + int(x)) & 255) < (int(r) & 255) for r, x in zip(mask, values, strict=True)} == {True, False}
    with pytest.MonkeyPatch.context() as patch:
        random_ring = shared_arithmetic_fss._random_ring
        first = True

        def next_ring(shape):
            nonlocal first
            if shape == values.shape and first:
                first = False
                return mask
            return random_ring(shape)

        patch.setattr(shared_arithmetic_fss, "_random_ring", next_ring)
        prepared = _prepare(values.size)
        assert not first
    parties = _parties(prepared, elements=1024)
    for operation, shape, bits in _schedule(values.size):
        original = np.resize(values, shape)
        before = [p.peer.stats.sent_frames for p in parties]
        shares = prepared.dealer.split(original, "input", scale=2 << bits)
        result = await _truncate(parties, shares, operation, bits)
        np.testing.assert_array_equal(reconstruct(*result).view(np.int64), original // (1 << bits))
        assert all(output.scale == 2 for output in result)
        exchanges = [p.peer.stats.sent_frames - count for p, count in zip(parties, before, strict=True)]
        if operation in ("direct", "dense"):
            assert exchanges == [1, 1]
        elif operation == "packed":
            assert exchanges == [2, 2]
    assert all(p.preprocessing.remaining == 0 for p in parties)
    assert sum(step.rounds for step in prepared.steps) == parties[0].peer.stats.sent_frames
    step, = prepared.steps
    assert step.compact_key_bytes == values.size * arithmetic_key_bytes(8)
    assert step.direct_table_bytes == 32
    assert step.packed_point_key_bytes == 256 * packed_point_key_bytes(7)
    assert step.expanded_prefix_bytes == prepared.expanded_prefix_bytes_per_party


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["replay", "bad-opening", "preflight"])
async def test_compact_failure_retires_other_material(failure):
    def tamper(payload):
        if b"truncate.fss.ring" not in payload:
            return payload
        frame = PeerFrame.unpack(payload, max_payload_bytes=4096)
        return replace(frame, payload=b"invalid opening").pack()

    prepared = _prepare()
    # Corrupt one receiver's frame. The healthy role can complete locally
    # before the other sees the corruption, so its owner closes it on failure.
    parties = _parties(prepared, tamper=tamper if failure == "bad-opening" else None)
    bodies = [inventory._direct["direct"]._comparison_table for inventory in prepared.inventories]
    packed = [key for inventory in prepared.inventories for key in inventory._fss_masks["packed"].comparison_keys]
    inputs = prepared.dealer.split([-1], "input", scale=256)
    if failure == "bad-opening":
        with pytest.raises(ExceptionGroup):
            await _truncate(parties, inputs, "direct", 8)
        assert parties[1].peer.state.status is SessionStatus.ABORTED
        assert parties[1].preprocessing.remaining == 0
        await parties[0].close()
    elif failure == "preflight":
        await asyncio.gather(*(party.peer.handshake() for party in parties))
        for party, share in zip(parties, inputs, strict=True):
            with pytest.raises(SharedMPCError, match="strict signed gap"):
                await party.truncate(share, "direct", bits=8, signed_bound=1 << 62)
        assert all(p.peer.stats.sent_frames == 0 for p in parties)
    else:
        await _truncate(parties, inputs, "direct", 8)
        for party, share in zip(parties, inputs, strict=True):
            with pytest.raises(SharedMPCError, match="unavailable or consumed"):
                await party.truncate(share, "direct", bits=8, signed_bound=10)
    assert all(p.peer.state.status in (SessionStatus.ABORTED, SessionStatus.CLOSED) for p in parties)
    assert all(p.preprocessing.remaining == 0 for p in parties)
    assert all(body.nbytes == 0 for body in bodies)
    assert all(key.expanded_bytes == 0 for key in packed)


@pytest.mark.asyncio
async def test_cancellation_retires_compact_body_during_opening(monkeypatch):
    prepared = _prepare()
    party, peer = _parties(prepared)
    await asyncio.gather(party.peer.handshake(), peer.peer.handshake())
    body = party.preprocessing._direct["direct"]._comparison_table
    entered = asyncio.Event()

    async def block_opening(*args):
        entered.set()
        await asyncio.Future()

    monkeypatch.setattr(party.peer, "exchange", block_opening)
    share, _ = prepared.dealer.split([-1], "input", scale=256)
    task = asyncio.create_task(party.truncate(share, "direct", bits=8, signed_bound=10))
    await asyncio.wait_for(entered.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert party.peer.state.status is SessionStatus.ABORTED
    assert body.nbytes == 0
    assert party.preprocessing.remaining == 0 and not party.preprocessing._direct_in_flight
    await peer.close()


@pytest.mark.parametrize("limits", [
    {"opened_element_budget": 1},
    {"max_key_bytes_per_party": 200},
    {"max_material_body_bytes_per_party": 200},
])
def test_compact_rejects_admission_before_issuance(monkeypatch, limits):
    def forbidden(*args, **kwargs):
        pytest.fail("compact material issued before admission")

    monkeypatch.setattr(shared_wide, "issue_packed_masks", forbidden)
    monkeypatch.setattr(shared_arithmetic_fss, "issue_arithmetic_comparisons", forbidden)
    with pytest.raises(SharedMPCError, match="budget"):
        _prepare(**limits)


def test_compact_prices_actual_keys_and_body_at_exact_caps(monkeypatch):
    slots, _ = exact_probe_schedule((("packed", (12,), 7),), "hybrid_tree")
    keys = 12 * packed_point_key_bytes(7)
    body = keys + 12 * 33

    def prepare(key_limit, body_limit):
        return shared_wide.prepare_wide_steps(
            uuid4().hex, hashlib.sha256(b"compact-graph").hexdigest(), [(slots, {})],
            compact_comparisons=True, max_key_bytes_per_party=key_limit,
            max_material_body_bytes_per_party=body_limit,
        )

    prepared = prepare(keys, body)
    assert prepared.admission.per_party_key_bytes == keys
    assert prepared.admission.per_party_material_body_bytes == body
    for inventory in prepared.inventories:
        inventory.cancel()

    def forbidden(*args, **kwargs):
        pytest.fail("issued packed material before checking actual caps")

    monkeypatch.setattr(shared_wide, "issue_packed_masks", forbidden)
    for limits in ((keys - 1, body), (keys, body - 1)):
        with pytest.raises(SharedMPCError, match="aggregate or stage material budget"):
            prepare(*limits)


def test_compact_rechecks_final_admission_after_wide_replacement(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("wide material issued before final admission")

    monkeypatch.setattr(shared_wide, "_issue_wide", forbidden)
    slots, _ = exact_probe_schedule((("wide", (1,), 16),), "hybrid_tree")
    with pytest.raises(SharedMPCError, match="aggregate or stage material budget"):
        shared_wide.prepare_wide_steps(
            uuid4().hex, hashlib.sha256(b"compact-graph").hexdigest(), [(slots, {})],
            compact_comparisons=True, max_key_bytes_per_party=300,
        )


def test_sdk_opt_in_reports_compact_and_expansion_bytes():
    prepared = prepare_shared_steps("test", [(_schedule(), {})], "compact", lambda *_: (None, None))
    try:
        material = prepared.steps[0]["material_per_party"]
        assert material["compact_key_bytes"] == arithmetic_key_bytes(8)
        assert material["expanded_prefix_bytes"] > material["packed_point_key_bytes"] // 2
    finally:
        prepared.cancel()
