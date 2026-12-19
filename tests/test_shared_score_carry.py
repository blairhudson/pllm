import asyncio
from dataclasses import replace

import numpy as np
import pytest

from pllm.runtime.shared_indexed import IndexedLookupSchedule, IntervalIndexedLookup, IntervalOnlyTableRow, _issue_shares
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_score_fusion import ScoreFloorFusion
from pllm.runtime.shared_session import SessionStatus
from test_shared_score_compression import stock


@pytest.mark.asyncio
@pytest.mark.parametrize(("scale", "coefficient", "raw_bound"), [
    (8, 3, 1), (64, 45, 260), (256, 181, 1058), (256, 90, 4232),
])
async def test_score_carry_reconstructs_every_admitted_input(scale, coefficient, raw_bound):
    raw = np.arange(-raw_bound, raw_bound + 1, dtype=np.int64).reshape(1, 1, 1, -1)
    # Conversion and material caps apply per admitted test session.
    for start in range(0, raw.size, 512):
        values = raw[..., start:start + 512]
        slot = ScoreFloorFusion("carry", values.shape, scale, coefficient, raw_bound,
                                encoding="boolean_carry_selectors", selector_outputs=True)
        await _verify_slot(slot, values)


async def _verify_slot(slot, raw):
    dealer, inventories, parties = stock(slot)
    args = ReferenceDealer(dealer.session_id).split(raw, "raw", scale=slot.scale)
    assert slot.opened_elements == slot.shift_bytes == 0
    assert slot.key_bytes == slot.body_bytes
    assert slot.fingerprint != replace(slot, encoding="boolean_paired_selectors").fingerprint
    try:
        pairs = await asyncio.gather(*(party.evaluate_with_selectors(slot, share)
                                       for party, share in zip(parties, args, strict=True)))
        actual, selectors = zip(*pairs, strict=True)
        expected = slot.scale + (raw // slot.scale) * slot.coefficient // slot.scale
        np.testing.assert_array_equal(reconstruct(*actual), expected)
        np.testing.assert_array_equal(reconstruct(*selectors), expected[..., None] >= slot.score_alphabet[1:])
        for party, inventory in zip(parties, inventories, strict=True):
            assert inventory.consumed_bytes == (slot.key_bytes, slot.body_bytes)
            assert inventory.ready_bytes == (0, 0)
            assert party.peer.stats.sent_frames == party.peer.stats.received_frames == slot.exchanges
            assert party.runtime.stats.opened_elements == 0
            assert party.runtime.stats.uploaded_bytes == sum((size + 7) // 8 for size in slot._and_chunks) + (
                slot.conversion_bits + 7
            ) // 8
        with pytest.raises(SharedMPCError, match="unavailable or consumed"):
            await parties[0].evaluate_with_selectors(slot, args[0])
        assert parties[0].peer.state.status is SessionStatus.ABORTED
    finally:
        await asyncio.gather(*(party.peer.close() for party in parties))


def test_forced_interval_prefix_work_commits_accounting_and_keeps_full_domain():
    row = IntervalOnlyTableRow(-72, tuple(i // 4 for i in range(126)))
    original = IntervalIndexedLookup("forced", (1, 1, 1, 1), 1, 1, (row,))
    with pytest.raises(SharedMPCError, match="work bound options"):
        replace(original, forced_prefix_work_bound=True)
    prefix = replace(original, prefix_work_bound=True, forced_prefix_work_bound=True)
    assert prefix.evaluate_hmacs < original.evaluate_hmacs
    assert (prefix.fingerprint, prefix.body_bytes) == (original.fingerprint, original.body_bytes)
    assert IndexedLookupSchedule("0" * 64, ((prefix,),)).graph_digest != IndexedLookupSchedule(
        "0" * 64, ((original,),),
    ).graph_digest
    shares = _issue_shares(prefix, "forced-prefix")
    shift = int((shares[0].shift + shares[1].shift).item())
    for offset in range(row.domain):
        opened = np.full(prefix.shape, (offset + shift) % row.domain, dtype=np.uint64)
        actual = shares[0].evaluate(prefix, 0, opened) + shares[1].evaluate(prefix, 1, opened)
        assert actual.item() == (row.values[offset] if offset < len(row.values) else 0)
