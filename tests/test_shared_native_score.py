import asyncio
from dataclasses import replace
from itertools import product
from struct import pack
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_score_fusion_probe import _peers
from pllm.runtime.shared_dpf import PointKeyDealer
from pllm.runtime.shared_mpc import PartyRuntime, ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_score_fusion import ScoreFloorFusion, ScoreFusionDealer, ScoreFusionParty, ScoreFusionSchedule
from pllm.runtime.shared_score_fusion_interval import (
    RING, interval_key_bytes, issue_interval_keys, score_interval_share,
)
from pllm.runtime.shared_session import SessionStatus


@pytest.fixture
def native():
    from pllm import _native

    if not hasattr(_native, "_ScoreIntervalExecutor"):
        pytest.skip("native score interval wheel required")
    return _native._ScoreIntervalExecutor(2)


def indexes(values):
    return np.asarray(values, dtype="<u2").tobytes()


def changes_bytes(changes):
    return b"".join(pack("<HQ", threshold, delta) for threshold, delta in changes)


@pytest.mark.parametrize("bits", [1, 2, 4, 8, 11, 12, 16])
def test_native_key_bytes_and_role_shares_match_python(native, monkeypatch, bits):
    top = (1 << bits) - 1
    points = range(top + 1) if bits <= 4 else [0, 1, top // 2, top // 2 + 1, top - 1, top]
    grid = list(product(points, points))
    changes = tuple(zip(sorted({1, max(1, top // 2), top}), [RING - 1, 3, 16]))
    last = 18
    bodies = native.issue(indexes([p for p, _ in grid]), bits)
    width = interval_key_bytes(bits)
    roots = []
    expected = (bytearray(), bytearray())
    reference = PointKeyDealer("parity")
    for lane, (point, _) in enumerate(grid):
        roots.extend(body[lane * width:lane * width + 16] for body in bodies)
        root_pair = iter(roots[-2:])
        with monkeypatch.context() as context:
            context.setattr("pllm.runtime.shared_dpf.secrets.token_bytes", lambda length: next(root_pair))
            keys = issue_interval_keys(reference, str(lane), point, bits)
        for body, key in zip(expected, keys, strict=True):
            body.extend(key)
    assert len(set(roots)) == len(roots)
    assert bodies == tuple(bytes(body) for body in expected)
    reconstructed = np.zeros(len(grid), dtype=np.uint64)
    for party, body in enumerate(bodies):
        opened = indexes([y for _, y in grid])
        actual = np.frombuffer(native.evaluate(body, party, bits, opened, changes_bytes(changes), last), dtype="<u8")
        shares = [
            score_interval_share(memoryview(body)[lane * width:(lane + 1) * width], party, bits, y, changes, last)
            for lane, (_, y) in enumerate(grid)
        ]
        np.testing.assert_array_equal(actual, np.array(shares, dtype=np.uint64))
        reconstructed += actual
    expected = [
        (last - sum(delta for threshold, delta in changes if ((y - p) & top) < threshold)) % RING
        for p, y in grid
    ]
    np.testing.assert_array_equal(reconstructed, np.array(expected, dtype=np.uint64))


def test_native_rejects_malformed_and_over_budget_calls(native):
    from pllm._native import _SCORE_INTERVAL_MAX_BATCH_KEYS

    for data, bits in [(b"", 1), (b"a", 1), (indexes([4]), 2), (indexes([0]), 0), (indexes([0]), 17),
                       (indexes([0] * (_SCORE_INTERVAL_MAX_BATCH_KEYS + 1)), 16)]:
        with pytest.raises(ValueError, match="geometry|domain"):
            native.issue(data, bits)
    body, other = native.issue(indexes([0]), 2)
    assert native.evaluate(body, 0, 2, indexes([0]), b"", 7) == pack("<Q", 7)
    assert native.evaluate(other, 1, 2, indexes([3]), b"", 7) == pack("<Q", 0)
    bad_flags = bytearray(body)
    bad_flags[-1] = 4
    for invalid, party, opened, table, error in [
        (body[:-1], 0, [0], b"", "key body length"),
        (body + b"x", 0, [0], b"", "key body length"),
        (body, 2, [0], b"", "party"),
        (body, 0, [4], b"", "domain"),
        (bytes(bad_flags), 0, [0], b"", "control word"),
        (body, 0, [0], b"x", "table length"),
        (body, 0, [0], changes_bytes([(0, 3)]), "table entry"),
        (body, 0, [0], changes_bytes([(4, 3)]), "table entry"),
        (body, 0, [0], changes_bytes([(2, 0)]), "table entry"),
        (body, 0, [0], changes_bytes([(2, 1), (2, 1)]), "table entry"),
        (body, 0, [0], changes_bytes([(2, 1), (1, 1)]), "table entry"),
    ]:
        with pytest.raises(ValueError, match=error):
            native.evaluate(invalid, party, 2, indexes(opened), table, 7)
    lane_count = _SCORE_INTERVAL_MAX_BATCH_KEYS
    with pytest.raises(ValueError, match="evaluation work limit"):
        native.evaluate(
            bytes(lane_count * interval_key_bytes(16)), 0, 16, indexes([0] * lane_count),
            changes_bytes((n, 1) for n in range(1, 1025)), 1025,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("native_dealer", [False, True])
async def test_mixed_roles_at_batch_boundary_and_consumption(native, native_dealer):
    executor = NativeScoreExecutor(threads=2)
    slot = ScoreFloorFusion("score", (1, 4, 3, 26), 4096, 3000, 32767, reuse_rows=True)
    spare = replace(slot, operation_id="spare")
    schedule = ScoreFusionSchedule("0" * 64, ((slot, spare),))
    dealer = ScoreFusionDealer(schedule, uuid4().hex)
    if native_dealer:
        with executor.activate():
            inventories = dealer.issue()
    else:
        inventories = dealer.issue()
    with pytest.raises(SharedMPCError, match="already consumed"), executor.activate():
        dealer.issue()
    assert all(inventory.ready_bytes == (2 * slot.key_bytes, 2 * slot.body_bytes) for inventory in inventories)
    peers = _peers(dealer.session_id, dealer.graph_digest, dealer.schedule_digest, len(schedule.slots))
    parties = tuple(
        ScoreFusionParty(PartyRuntime(dealer.session_id, i), peers[i], inventories[i], max_opening_elements=16_384)
        for i in (0, 1)
    )
    signed = np.resize([-32767, -4097, -4096, -1, 0, 4095, 4096, 32767], slot.shape)
    inputs = ReferenceDealer(dealer.session_id).split(signed, "qk", scale=slot.scale)
    try:
        python_task = asyncio.create_task(parties[1].evaluate(slot, inputs[1]))
        with executor.activate():
            native_task = asyncio.create_task(parties[0].evaluate(slot, inputs[0]))
        left, right = await asyncio.gather(native_task, python_task)
        rows, columns = slot._positions()
        expected = np.zeros(slot.shape, dtype=np.int64)
        expected[..., rows, columns] = slot.scale + (
            (signed[..., rows, columns] // slot.scale) * slot.coefficient // slot.scale
        )
        np.testing.assert_array_equal(reconstruct(left, right).view(np.int64), expected)
        assert all(peer.stats.sent_frames == peer.stats.received_frames == 1 for peer in peers)
        assert inventories[0].remaining == inventories[1].remaining == 1
        with pytest.raises(SharedMPCError, match="unavailable or consumed"), executor.activate():
            await parties[0].evaluate(slot, inputs[0])
        assert peers[0].state.status is SessionStatus.ABORTED
        assert inventories[0].remaining == 0
    finally:
        for party in parties:
            party.cancel()
        await asyncio.gather(*(peer.close() for peer in peers))


@pytest.mark.asyncio
async def test_native_evaluation_cannot_publish_after_inventory_cancellation(native, monkeypatch):
    executor = NativeScoreExecutor(threads=2)
    slot = ScoreFloorFusion("score", (1, 1, 1, 1), 256, 181, 800)
    schedule = ScoreFusionSchedule("0" * 64, ((slot, replace(slot, operation_id="spare")),))
    dealer = ScoreFusionDealer(schedule, uuid4().hex)
    with executor.activate():
        inventories = dealer.issue()
    peers = _peers(dealer.session_id, dealer.graph_digest, dealer.schedule_digest, len(schedule.slots))
    parties = tuple(
        ScoreFusionParty(PartyRuntime(dealer.session_id, i), peers[i], inventories[i], max_opening_elements=16_384)
        for i in (0, 1)
    )
    signed = np.zeros(slot.shape, dtype=np.int64)
    left, right = ReferenceDealer(dealer.session_id).split(signed, "qk", scale=slot.scale)
    evaluate = executor._evaluate

    def evaluate_then_cancel(*args):
        result = evaluate(*args)
        parties[0].cancel()
        return result

    monkeypatch.setattr(executor, "_evaluate", evaluate_then_cancel)
    try:
        control = asyncio.create_task(parties[1].evaluate(slot, right))
        with executor.activate():
            result = await asyncio.gather(parties[0].evaluate(slot, left), control, return_exceptions=True)
        assert isinstance(result[0], SharedMPCError)
        assert "cancelled" in str(result[0])
        assert peers[0].state.status is SessionStatus.ABORTED
        assert peers[0].stats.received_frames == 1
        assert inventories[0].ready_bytes == (0, 0)
        assert parties[0].runtime.stats.opened_elements == 0
    finally:
        for party in parties:
            party.cancel()
        await asyncio.gather(*(peer.close() for peer in peers))
