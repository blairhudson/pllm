import asyncio
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_score_fusion_probe import _peers
from pllm.runtime.shared_mpc import ExactSessionSlot, PartyRuntime, ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_score_fusion import ScoreFloorFusion, ScoreFusionDealer, ScoreFusionParty, ScoreFusionSchedule
from pllm.runtime.shared_session import SessionStatus


def stock(*slots):
    schedule = ScoreFusionSchedule("0" * 64, (slots,))
    dealer = ScoreFusionDealer(schedule, uuid4().hex)
    peers = _peers(dealer.session_id, dealer.graph_digest, dealer.schedule_digest, sum(s.exchanges for s in slots))
    inventories = dealer.issue()
    parties = tuple(ScoreFusionParty(PartyRuntime(dealer.session_id, i), peers[i], inventories[i],
                                     max_opening_elements=16_384) for i in (0, 1))
    return dealer, inventories, parties


@pytest.mark.asyncio
@pytest.mark.parametrize(("encoding", "selectors"), [
    ("packed_point", False), ("packed_point", True), ("boolean_selectors", True),
])
async def test_exact_every_raw_value_and_one_use(encoding, selectors):
    slot = ScoreFloorFusion("score", (1, 1, 1, 2117), 256, 181, 1058,
                            encoding=encoding, selector_outputs=selectors)
    dealer, inventories, parties = stock(slot)
    raw = np.arange(-1058, 1059, dtype=np.int64).reshape(slot.shape)
    shares = ReferenceDealer(dealer.session_id).split(raw, "raw", scale=256)
    expected = 256 + (raw // 256) * 181 // 256
    method = "evaluate_with_selectors" if selectors else "evaluate"
    expected_conversion_bits = raw.size * (6 if selectors else 3)
    assert slot.conversion_bits == expected_conversion_bits
    if encoding == "boolean_selectors":
        assert max(slot._and_chunks) == 16_384
        assert slot.boolean_opening_bits == 154 * raw.size
    assert all(inv.ready_bytes == (slot.key_bytes, slot.body_bytes) for inv in inventories)
    output = await asyncio.gather(*(getattr(party, method)(slot, share)
                                    for party, share in zip(parties, shares, strict=True)))
    if selectors:
        output, indicators = zip(*output, strict=True)
        assert all(tensor.scale == 1 for tensor in indicators)
        np.testing.assert_array_equal(reconstruct(*indicators), expected[..., None] >= slot.score_alphabet[1:])
    np.testing.assert_array_equal(reconstruct(*output), expected)
    for party, inventory in zip(parties, inventories, strict=True):
        assert party.peer.stats.sent_frames == party.peer.stats.received_frames == slot.exchanges
        assert party.runtime.stats.opened_elements == slot.opened_elements == raw.size
        assert inventory.consumed_bytes == (slot.key_bytes, slot.body_bytes)
        assert inventory.ready_bytes == (0, 0)
    with pytest.raises(SharedMPCError, match="already consumed|unavailable or consumed"):
        await getattr(parties[0], method)(slot, shares[0])
    assert parties[0].peer.state.status is SessionStatus.ABORTED


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["interval", "packed_point", "boolean_selectors"])
async def test_selectors_obey_causal_padding(encoding):
    slot = ScoreFloorFusion("score", (1, 1, 3, 4), 256, 181, 1058, reuse_rows=True,
                            encoding=encoding, selector_outputs=True)
    dealer, inventories, parties = stock(slot)
    raw = np.array([[[[-1058, 512, 1058, -99999], [10, -400, -1, 100], [800, 900, 1000, 1057]]]])
    rows, cols = slot._positions()
    active = np.zeros(slot.shape, dtype=bool)
    active[..., rows, cols] = True
    shares = ReferenceDealer(dealer.session_id).split(raw, "raw", scale=256)
    pairs = await asyncio.gather(*(p.evaluate_with_selectors(slot, v)
                                   for p, v in zip(parties, shares, strict=True)))
    outputs, indicators = zip(*pairs, strict=True)
    expected = np.where(active, 256 + (raw // 256) * 181 // 256, 0)
    np.testing.assert_array_equal(reconstruct(*outputs), expected)
    assert not any(tensor.values[~active].any() for tensor in indicators)
    np.testing.assert_array_equal(reconstruct(*indicators), expected[..., None] >= slot.score_alphabet[1:])
    assert all(inv.ready_bytes == (0, 0) for inv in inventories)


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["packed_point", "boolean_selectors"])
async def test_cancellation_between_openings_burns_the_remainder(monkeypatch, encoding):
    selectors = encoding == "boolean_selectors"
    method = "evaluate_with_selectors" if selectors else "evaluate"
    slot = ScoreFloorFusion("score", (1, 1, 1, 1), 256, 181, 1058,
                            encoding=encoding, selector_outputs=selectors)
    spare = replace(slot, operation_id="spare")
    dealer, inventories, parties = stock(slot, spare)
    shares = ReferenceDealer(dealer.session_id).split(np.zeros(slot.shape, dtype=np.int64), "raw", scale=256)
    entered_conversion = asyncio.Event()
    peer = parties[0].peer
    exchange = peer.exchange

    async def block_conversion(kind, operation, payload):
        if operation == slot.frame_operations[1]:
            entered_conversion.set()
            await asyncio.Future()
        return await exchange(kind, operation, payload)

    monkeypatch.setattr(peer, "exchange", block_conversion)
    tasks = tuple(asyncio.create_task(getattr(p, method)(slot, v)) for p, v in zip(parties, shares, strict=True))
    try:
        await asyncio.wait_for(entered_conversion.wait(), 5)
        assert inventories[0].consumed_bytes == (slot.key_bytes, slot.body_bytes)
        assert inventories[0].ready_bytes == (spare.key_bytes, spare.body_bytes)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    for party, inventory in zip(parties, inventories, strict=True):
        assert party.peer.state.status is SessionStatus.ABORTED
        assert inventory.ready_bytes == (0, 0)


def test_packed_commitment_budget_and_frame_identity():
    interval = ScoreFloorFusion("score", (1, 1, 1, 1), 256, 181, 1058)
    packed = replace(interval, encoding="packed_point")
    selectors = replace(packed, selector_outputs=True)
    boolean = replace(selectors, encoding="boolean_selectors")
    assert len({s.fingerprint for s in (interval, packed, selectors, boolean)}) == 4
    assert interval.frame_operations == ("score",)
    assert packed.frame_operations == ("score", "score.bit")
    assert (interval.key_bytes, packed.key_bytes, selectors.key_bytes) == (316, 142, 166)
    assert boolean.frame_operations == ("score", "score.and0", "score.and1", "score.and2", "score.and3", "score.bit")
    assert boolean.boolean_opening_bits == 154
    assert boolean.conversion_bits == 6
    assert boolean.issue_hmacs == boolean.evaluate_hmacs == 0
    assert boolean.key_bytes == 80
    with pytest.raises(SharedMPCError, match="encoding is invalid"):
        replace(boolean, selector_outputs=False)
    with pytest.raises(SharedMPCError, match="duplicate"):
        ScoreFusionSchedule("0" * 64, ((boolean, replace(interval, operation_id="score.and0")),))
    with pytest.raises(SharedMPCError, match="duplicate"):
        ScoreFusionSchedule("0" * 64, ((packed, replace(interval, operation_id="score.bit")),))
    with pytest.raises(SharedMPCError, match="point or bit-conversion limit"):
        replace(packed, raw_bound=2048)
    with pytest.raises(SharedMPCError, match="identity is too long"):
        replace(packed, operation_id="a" * 125)
    schedule = ScoreFusionSchedule("0" * 64, ((packed,),))
    parent = ReferenceDealer("session", opened_element_budget=16_383).admit_exact_session(
        schedule.graph_digest, (ExactSessionSlot("score.bit", (1,), 8, "fss"),),
    )
    with pytest.raises(SharedMPCError, match="does not bind"):
        ScoreFusionDealer(schedule, parent.session_id, parent_admission=parent)


@pytest.mark.asyncio
@pytest.mark.parametrize(("scale", "coefficient", "bound"), [(8, 3, 1), (16, 13, 33), (64, 45, 260)])
async def test_boolean_selectors_on_small_and_odd_width_groups(scale, coefficient, bound):
    shape = (1, 1, 1, 2 * bound + 1)
    slot = ScoreFloorFusion("score", shape, scale, coefficient, bound,
                            encoding="boolean_selectors", selector_outputs=True)
    dealer, _, parties = stock(slot)
    raw = np.arange(-bound, bound + 1, dtype=np.int64).reshape(shape)
    shares = ReferenceDealer(dealer.session_id).split(raw, "raw", scale=scale)
    try:
        answers = await asyncio.gather(*(p.evaluate_with_selectors(slot, v) for p, v in zip(parties, shares, strict=True)))
        outputs, indicators = zip(*answers, strict=True)
        expected = scale + (raw // scale) * coefficient // scale
        np.testing.assert_array_equal(reconstruct(*outputs), expected)
        np.testing.assert_array_equal(reconstruct(*indicators), expected[..., None] >= slot.score_alphabet[1:])
    finally:
        for party in parties:
            await party.peer.close()


@pytest.mark.asyncio
async def test_selector_entry_point_and_committed_variant_cannot_be_swapped():
    slot = ScoreFloorFusion("score", (1, 1, 1, 1), 256, 181, 1058, encoding="packed_point")
    dealer, inventories, parties = stock(slot)
    raw, _ = ReferenceDealer(dealer.session_id).split(np.zeros(slot.shape, dtype=np.int64), "raw", scale=256)
    with pytest.raises(SharedMPCError, match="admitted contract"):
        parties[0].check(replace(slot, selector_outputs=True))
    with pytest.raises(SharedMPCError, match="selector variant"):
        await parties[0].evaluate_with_selectors(slot, raw)
    assert inventories[0].consumed_bytes == inventories[0].ready_bytes == (0, 0)
    assert parties[0].peer.state.status is SessionStatus.ABORTED
