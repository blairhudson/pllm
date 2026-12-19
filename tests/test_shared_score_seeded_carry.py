import asyncio
from dataclasses import replace

import numpy as np
import pytest

from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_score_fusion import ScoreFloorFusion
from pllm.runtime.shared_seeded_boolean import SeededBooleanMaterial
from pllm.runtime.shared_session import SessionStatus
from test_shared_score_compression import stock


@pytest.mark.parametrize("counts", [(1, 1), (9, 6), (17, 5), (56, 23)])
def test_seeded_boolean_material_reconstructs_stock_correlations(counts):
    layout = SeededBooleanMaterial(*counts)
    bodies = layout.issue()
    assert bodies[0][:32] != bodies[1][:32]
    assert bodies != layout.issue()
    for body in bodies:
        assert len(body) == layout.encoded_bytes
    left, right = (layout.expand(body, party) for party, body in enumerate(bodies))
    a, b, c = left[0] ^ right[0]
    np.testing.assert_array_equal(c, a & b)
    np.testing.assert_array_equal(left[1] ^ right[1], left[2] + right[2])
    assert sum(array.nbytes for array in left) == layout.expanded_bytes
    assert layout.stream_bytes <= 6 * layout.encoded_bytes


def test_seeded_boolean_material_rejects_wrong_size_and_noncanonical_padding():
    layout = SeededBooleanMaterial(17, 3)
    _, right = layout.issue()
    with pytest.raises(SharedMPCError, match="differs from its slot"):
        layout.expand(right[:-1], 1)
    invalid = bytearray(right)
    invalid[33] = 1  # Party 1 has eight corrections, so its second byte is padding.
    with pytest.raises(SharedMPCError, match="invalid correction padding"):
        layout.expand(bytes(invalid), 1)
    invalid = bytearray(right)
    invalid[-1] = 1  # Party 1 has just one ring correction.
    with pytest.raises(SharedMPCError, match="invalid correction padding"):
        layout.expand(bytes(invalid), 1)
    odd_triples = SeededBooleanMaterial(3, 3)
    left, _ = odd_triples.issue()
    invalid = bytearray(left)
    invalid[32] |= 128
    with pytest.raises(SharedMPCError, match="invalid length or padding"):
        odd_triples.expand(bytes(invalid), 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("scale, coefficient, bound", [(8, 3, 1), (64, 45, 260), (256, 90, 4232)])
async def test_seeded_score_carry_preserves_full_range_and_one_use(scale, coefficient, bound):
    raw = np.arange(-bound, bound + 1, dtype=np.int64).reshape(1, 1, 1, -1)
    for start in range(0, raw.size, 511):
        values = raw[..., start:start + 511]
        slot = ScoreFloorFusion(
            "score", values.shape, scale, coefficient, bound,
            encoding="boolean_seeded_carry_selectors", selector_outputs=True,
        )
        dense = replace(slot, encoding="boolean_carry_selectors")
        assert slot.fingerprint != dense.fingerprint
        assert slot.frame_operations == dense.frame_operations
        assert slot.boolean_opening_bits == dense.boolean_opening_bits
        assert slot.opened_elements == dense.opened_elements == 0
        if values.size >= 100:
            assert slot.key_bytes < dense.key_bytes // 2
        dealer, inventories, parties = stock(slot)
        raw_shares = ReferenceDealer(dealer.session_id).split(values, "raw", scale=scale)
        try:
            assert all(inv.ready_bytes == (slot.key_bytes, slot.body_bytes) for inv in inventories)
            results = await asyncio.gather(*(party.evaluate_with_selectors(slot, share)
                                             for party, share in zip(parties, raw_shares, strict=True)))
            scores, selectors = zip(*results, strict=True)
            expected = scale + (values // scale) * coefficient // scale
            np.testing.assert_array_equal(reconstruct(*scores), expected)
            np.testing.assert_array_equal(reconstruct(*selectors), expected[..., None] >= slot.score_alphabet[1:])
            assert all(inv.ready_bytes == (0, 0) and inv.consumed_bytes == (slot.key_bytes, slot.body_bytes)
                       for inv in inventories)
            assert all(party.peer.stats.sent_frames == slot.exchanges for party in parties)
            with pytest.raises(SharedMPCError, match="unavailable or consumed"):
                await parties[0].evaluate_with_selectors(slot, raw_shares[0])
            assert parties[0].peer.state.status is SessionStatus.ABORTED
        finally:
            await asyncio.gather(*(party.peer.close() for party in parties))
