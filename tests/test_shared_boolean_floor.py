"""Local exact-floor parity and one-use delivery."""

import asyncio

import numpy as np
import pytest

from pllm.runtime.shared_boolean_comparison import BooleanCarryTruncation
from pllm.runtime.shared_mpc import SharedMPCError, SharedTensor, reconstruct
from pllm.runtime.shared_session import SessionStatus

from test_shared_vocabulary_boolean import _deliver
from test_shared_wide_truncation import _parties


@pytest.mark.asyncio
@pytest.mark.parametrize(("bits", "bound"), [(1, 0), (2, 17), (4, 31), (5, 44), (6, 192), (7, 90), (8, 512)])
async def test_delivered_boolean_floor_matches_signed_integer_domain(bits, bound):
    values = np.arange(-bound, bound + 1, dtype=np.int64)
    slot = BooleanCarryTruncation("short.floor", values.shape, bits, bound)
    prepared = _deliver((("floor", (1,), 16),), {}, (slot,))
    parties = _parties(prepared, elements=values.size)
    rng = np.random.default_rng(319)
    left = rng.integers(0, np.iinfo(np.uint64).max, size=values.shape, dtype=np.uint64)
    left[::4] = 0
    left[1::4] = np.iinfo(np.uint64).max
    left[2::4] = (1 << slot.width) - 1
    scale = 1 << (bits + 2)
    shares = tuple(
        SharedTensor(prepared.admission.session_id, "input", role, share, scale)
        for role, share in enumerate((left, values.view(np.uint64) - left))
    )
    try:
        results = await asyncio.gather(*(
            party.truncate(shares[role], slot.operation_id, bits=bits, signed_bound=bound)
            for role, party in enumerate(parties)
        ))
        np.testing.assert_array_equal(reconstruct(*results).view(np.int64), values // (1 << bits))
        for party, result in zip(parties, results, strict=True):
            assert result.scale == 4
            assert party.peer.stats.sent_frames == slot.exchanges
            assert party.runtime.stats.uploaded_bytes == party.runtime.stats.downloaded_bytes == slot.peer_payload_bytes
            assert party.runtime.stats.opened_elements == slot.opened_elements == 0
            assert party.preprocessing.boolean_comparisons.remaining == 0
        with pytest.raises(SharedMPCError, match="unavailable or consumed"):
            await parties[0].truncate(shares[0], slot.operation_id, bits=bits, signed_bound=bound)
        assert parties[0].peer.stats.sent_frames == slot.exchanges
        assert parties[0].peer.state.status is SessionStatus.ABORTED
        assert parties[0].preprocessing.remaining == 0
    finally:
        await asyncio.gather(*(party.close() for party in parties))


@pytest.mark.asyncio
async def test_delivered_boolean_floor_rejects_larger_bound_before_opening():
    slot = BooleanCarryTruncation("short.floor", (1,), 4, 23)
    prepared = _deliver((("floor", (1,), 16),), {}, (slot,))
    parties = _parties(prepared)
    try:
        share = prepared.dealer.split(np.zeros(1, dtype=np.uint64), "input", scale=16)[0]
        with pytest.raises(SharedMPCError, match="differs from its admitted inputs"):
            await parties[0].truncate(share, slot.operation_id, bits=4, signed_bound=24)
        assert parties[0].peer.stats.sent_frames == 0
        assert parties[0].peer.state.status is SessionStatus.ABORTED
        assert parties[0].preprocessing.remaining == 0
    finally:
        await asyncio.gather(*(party.close() for party in parties))
