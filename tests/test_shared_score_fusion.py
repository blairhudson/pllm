import asyncio
import copy
from dataclasses import replace
from itertools import product
from uuid import uuid4

import numpy as np
import pytest

from pllm.runtime.shared_dpf import PointKeyDealer
from pllm.runtime.shared_mpc import ExactSessionSlot, PartyRuntime, ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import _LocalSocket
from pllm.runtime.shared_score_fusion import ScoreFloorFusion, ScoreFusionDealer, ScoreFusionParty, ScoreFusionSchedule
from pllm.runtime.shared_score_fusion_interval import RING, issue_interval_keys, weighted_strict_suffix
from pllm.runtime.shared_session import (
    SessionStatus, SharedPeerConnection, SharedSessionCommitment, SharedSessionState,
)


def oracle(raw):
    return 256 + (raw // 256) * 181 // 256


def test_interval_prefixes_cover_every_small_cycle_shift_and_boundary():
    dealer = PointKeyDealer("interval")
    for bits in range(1, 6):
        for point in range(1 << bits):
            keys = issue_interval_keys(dealer, f"{bits}.{point}", point, bits)
            for y in range(1 << bits):
                queries = ((y, 9), ((y + 1) % (1 << bits), -5), (y, -2))
                total = sum(weighted_strict_suffix(memoryview(key), i, bits, queries) for i, key in enumerate(keys))
                assert total % RING == sum(w * (q < point) for q, w in queries) % RING


@pytest.mark.parametrize("bound", [800, 1058])
def test_composite_matches_every_integer_in_fixture_envelope(bound):
    slot = ScoreFloorFusion("score", (1, 1, 1, 1), 256, 181, bound)
    mask = (1 << slot.bits) - 1
    dealer = PointKeyDealer("exhaustive")
    # Reuse a fixed key fixture only inside this algebra test, not the SDK evaluator.
    for shift in (0, 1, 127, mask // 2, mask - 1, mask):
        keys = issue_interval_keys(dealer, str(shift), shift, slot.bits)
        for x in range(-bound, bound + 1):
            y = (x + bound + shift) & mask
            shares = [slot._result_share(memoryview(key), i, y) for i, key in enumerate(keys)]
            assert sum(shares) % RING == oracle(x)
    assert oracle(-257) != 256 + (-257 * 181 // (256**2))
    assert oracle(363) != 256 + (363 * 181 // (256**2))
    assert oracle(-257) == 254
    assert oracle(-256) == 255
    assert oracle(256) == 256
    assert oracle(512) == 257


def make_peers(schedule, dealer, *, socket_type=_LocalSocket):
    names = ("a" * 64, "b" * 64)
    commitment = SharedSessionCommitment(
        dealer.session_id, "score-fusion-tests", "0" * 64, schedule.graph_digest, "1" * 64,
        names, len(schedule.slots), dealer.schedule_digest,
    )
    queues = asyncio.Queue(), asyncio.Queue()
    return tuple(
        SharedPeerConnection(
            SharedSessionState(commitment, party=i), socket_type(queues[i], queues[1 - i]),
            max_payload_bytes=128 << 10, authenticated_peer_fingerprint=names[1 - i], timeout_seconds=5,
        )
        for i in (0, 1)
    )


def stock(*slots, socket_type=_LocalSocket):
    schedule = ScoreFusionSchedule("0" * 64, (slots,))
    dealer = ScoreFusionDealer(schedule, uuid4().hex)
    peers = make_peers(schedule, dealer, socket_type=socket_type)
    inventories = dealer.issue()
    parties = tuple(
        ScoreFusionParty(PartyRuntime(dealer.session_id, i), peers[i], inventories[i], max_opening_elements=16_384)
        for i in (0, 1)
    )
    return dealer, inventories, parties


@pytest.mark.asyncio
@pytest.mark.parametrize("reuse", [False, True])
async def test_exact_causal_padding_and_peer_counts(reuse):
    shape = (1, 2, 3, 4) if reuse else (2, 2, 3, 4)
    slot = ScoreFloorFusion("attention.score_fusion", shape, 256, 181, 1058, reuse_rows=reuse)
    dealer, inventories, parties = stock(slot)
    assert all(inv.ready_bytes == (slot.key_bytes, slot.body_bytes) for inv in inventories)
    raw = np.resize([-1058, -1025, -513, -512, -257, -256, -1, 0, 255, 256, 512, 1058], shape)
    active = np.array(
        [[True, True, True, False], [True]*4, [True]*4] if reuse
        else [[True, True, False, False], [True, True, True, False], [True]*4],
    )
    raw[..., ~active] = -(1 << 63)  # Padding is not part of the score input contract.
    inputs = ReferenceDealer(dealer.session_id).split(raw, "qk", scale=256)
    results = await asyncio.gather(*(p.evaluate(slot, v) for p, v in zip(parties, inputs, strict=True)))
    expected = np.zeros(shape, dtype=np.int64)
    expected[..., active] = oracle(raw[..., active])
    np.testing.assert_array_equal(reconstruct(*results).view(np.int64), expected)
    for output, party, inventory in zip(results, parties, inventories, strict=True):
        assert output.scale == 256 and not output.values[..., ~active].any()
        assert party.peer.stats.sent_frames == party.peer.stats.received_frames == 1
        assert party.runtime.stats.opened_elements == slot.elements
        assert inventory.remaining == 0 and inventory.ready_bytes == (0, 0)
    with pytest.raises(SharedMPCError, match="unavailable or consumed"):
        await parties[0].evaluate(slot, inputs[0])
    assert parties[0].peer.state.status is SessionStatus.ABORTED


@pytest.mark.asyncio
async def test_cancel_burns_in_flight_and_all_untaken_material():
    sent = asyncio.Event()

    class BlockedSocket(_LocalSocket):
        async def send(self, payload):
            await super().send(payload)
            sent.set()

    slot = ScoreFloorFusion("score", (1, 1, 1, 1), 256, 181, 800)
    dealer, inventories, parties = stock(slot, replace(slot, operation_id="spare"), socket_type=BlockedSocket)
    with pytest.raises(SharedMPCError, match="already consumed"):
        dealer.issue()
    with pytest.raises(TypeError):
        copy.copy(inventories[0])
    value, _ = ReferenceDealer(dealer.session_id).split(np.zeros(slot.shape, dtype=np.int64), "qk", scale=256)
    await asyncio.gather(*(party.peer.handshake() for party in parties))
    sent.clear()
    task = asyncio.create_task(parties[0].evaluate(slot, value))
    await asyncio.wait_for(sent.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert parties[0].peer.state.status is SessionStatus.ABORTED
    assert inventories[0].ready_bytes == (0, 0)
    parties[1].cancel()
    assert inventories[1].ready_bytes == (0, 0)


def test_binds_contract_and_budget_before_material():
    slot = ScoreFloorFusion("score", (1, 2, 3, 4), 256, 181, 800, reuse_rows=True)
    schedule = ScoreFusionSchedule("0" * 64, ((slot,),))
    assert schedule.residual_budget(
        opened_elements=slot.elements, key_bytes=slot.key_bytes, body_bytes=slot.body_bytes,
    ) == (0, 0, 0)
    for field in ("opened_elements", "key_bytes", "body_bytes"):
        limits = dict(opened_elements=slot.elements, key_bytes=slot.key_bytes, body_bytes=slot.body_bytes)
        limits[field] -= 1
        with pytest.raises(SharedMPCError, match="aggregate"):
            schedule.residual_budget(**limits)
    with pytest.raises(SharedMPCError, match="duplicate"):
        ScoreFusionSchedule("0" * 64, ((slot,), (slot,)))
    with pytest.raises(SharedMPCError, match="domain"):
        replace(slot, raw_bound=32768)
    with pytest.raises(SharedMPCError, match="zero-square"):
        replace(slot, raw_bound=32767)
    with pytest.raises(SharedMPCError, match="causal"):
        replace(slot, shape=(2, 2, 3, 4))
    dealer, inventories, parties = stock(slot)
    with pytest.raises(SharedMPCError, match="does not bind"):
        ScoreFusionParty(parties[0].runtime, parties[0].peer, inventories[1], max_opening_elements=1)
    with pytest.raises(SharedMPCError, match="differs"):
        parties[0].check(replace(slot, raw_bound=799))
    with pytest.raises(SharedMPCError, match="already bound"):
        ScoreFusionParty(parties[0].runtime, parties[0].peer, inventories[0], max_opening_elements=1)
    for party in parties:
        party.cancel()


def test_projection_bound_certifies_fixture_and_witness_blocks_11_bits():
    from pllm.metrics.shared_sustained_probe import sustained_fixture
    from pllm.runtime.shared_score_fusion import projected_score_raw_bound

    plan, _ = sustained_fixture(decisions=32, score_method="zero_square")
    for layer, expected in zip(plan.feedback.layers, (800, 1058), strict=True):
        a = layer.attention
        bound = layer.bounds[0]
        matrix = a.projection.coefficients.astype(np.int64) * a.projection.row_multipliers[:, None]
        quoted = projected_score_raw_bound(
            a.projection, query_heads=a.query_heads, kv_heads=a.kv_heads, width=a.width,
            query_hidden_bound=bound, key_hidden_bound=bound,
        )
        assert quoted == expected
        corners = np.array(list(product((-bound, bound), repeat=4)))
        projected = (corners @ matrix.T) // a.projection.scale
        keys = projected[:, 4:6]
        values = [projected[:, i:i+2] @ keys.T for i in (0, 2)]
        assert max(np.abs(values).max(), 0) == expected
    # Even a non-centered contiguous raw interval needs >2^11 values.
    assert values[1].max() - values[1].min() + 1 > 1 << 11


def test_composed_issuer_requires_bound_and_budgeted_parent_admission():
    slot = ScoreFloorFusion("score", (1, 1, 1, 1), 256, 181, 800)
    schedule = ScoreFusionSchedule("0" * 64, ((slot,),))
    parent = ReferenceDealer("fusion-parent", opened_element_budget=16_383).admit_exact_session(
        schedule.graph_digest, (ExactSessionSlot("another-floor", (1,), 8, "fss"),),
    )
    with pytest.raises(SharedMPCError, match="does not bind"):
        ScoreFusionDealer(schedule, parent.session_id, parent_admission=replace(parent, graph_digest="0" * 64))
    with pytest.raises(SharedMPCError, match="exceeds the residual"):
        ScoreFusionDealer(schedule, parent.session_id, parent_admission=replace(parent, total_opened_elements=16_384))
    dealer = ScoreFusionDealer(schedule, parent.session_id, parent_admission=parent)
    assert dealer.graph_digest == parent.graph_digest and dealer.schedule_digest == parent.schedule_digest
    for inventory in dealer.issue():
        assert inventory.ready_bytes == (slot.key_bytes, slot.body_bytes)
        inventory.cancel()
