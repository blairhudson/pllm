import asyncio
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_round_audit import integrated_round_audits
from pllm.runtime.shared_mpc import ExactSessionSlot, PartyRuntime, ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_round_schedule import OpeningBatch, ScheduledOpeningPeer, SharedOpeningSchedule
from pllm.runtime.shared_session import SessionStatus, SharedSessionCommitment, SharedSessionError, SharedSessionState


class _Socket:
    def __init__(self):
        self._incoming = asyncio.Queue()
        self.physical_writes = 0
        self.batch_sent = asyncio.Event()

    async def send(self, payload):
        self.physical_writes += 1
        await self.peer._incoming.put(payload)
        if self.physical_writes == 2:
            self.batch_sent.set()

    async def recv(self, maximum_bytes):
        return await self._incoming.get()

    async def close(self):
        pass


def _pair(*, wrong_triple_id=False, max_opening_elements=4):
    schedule = SharedOpeningSchedule("a" * 64, (OpeningBatch(("a", "b")),))
    dealer = ReferenceDealer(uuid4().hex, opened_element_budget=4)
    admission = dealer.admit_exact_session(
        schedule.graph_digest, (ExactSessionSlot("floor", (2,), 1, "beaver"),),
    )
    commitment = SharedSessionCommitment(
        dealer.session_id, "probe", "b" * 64, schedule.graph_digest, "c" * 64,
        ("0" * 64, "1" * 64), 3, schedule_digest=admission.schedule_digest,
    )
    sockets = (_Socket(), _Socket())
    sockets[0].peer, sockets[1].peer = sockets[1], sockets[0]
    parts = [dealer.split(value, label, scale=2) for value, label in (
        ([-3, 7], "x"), ([5, -8], "y"), ([9, 0], "z"),
    )]
    triples = {
        "a": dealer.multiplication_triples((2,), "a"),
        "b": dealer.multiplication_triples((2,), "wrong" if wrong_triple_id else "b"),
    }
    masks = dealer.exact_truncation_masks((2,), "floor", bits=1)
    parties, operands = [], []
    for side in (0, 1):
        stock = LocalPreprocessingInventory(dealer.session_id, side, capacity=3)
        for name, pair in triples.items():
            stock.add_triple(name, pair[side])
        stock.add_exact_truncation("floor", masks[side])
        stock.bind_exact_admission(admission)
        peer = ScheduledOpeningPeer(
            SharedSessionState(commitment, party=side), sockets[side],
            opening_schedule=schedule, max_payload_bytes=1024,
            authenticated_peer_fingerprint=commitment.party_fingerprints[1 - side], timeout_seconds=1,
        )
        parties.append(SharedComputeParty(
            PartyRuntime(dealer.session_id, side), peer, stock, truncation="exact",
            max_opening_elements=max_opening_elements,
        ))
        x, y, z = [pair[side] for pair in parts]
        operands.append(((x, y, "a"), (x, z, "b")))
    return parties, operands


def test_independent_products_keep_logical_transcript_and_feed_later_exact_floor():
    async def run():
        parties, operands = _pair()
        products = await asyncio.gather(*(p.multiply_independent(o) for p, o in zip(parties, operands)))
        np.testing.assert_array_equal(reconstruct(products[0][0], products[1][0]).view(np.int64), [-15, -56])
        np.testing.assert_array_equal(reconstruct(products[0][1], products[1][1]).view(np.int64), [-27, 0])
        sums = [p.runtime.add(*shares, "sum") for p, shares in zip(parties, products)]
        floors = await asyncio.gather(*(
            p.truncate(value, "floor", bits=1, signed_bound=64) for p, value in zip(parties, sums)
        ))
        np.testing.assert_array_equal(reconstruct(*floors).view(np.int64), [-21, -28])
        for party, ops in zip(parties, operands):
            peer = party.peer
            peer.require_complete()
            assert peer.completed_batches == (("a", "b"),)
            assert peer.duplex_rounds == 2
            assert peer.socket.physical_writes == 3  # handshake, batch, floor
            assert peer.stats.sent_frames == peer.stats.received_frames == 3
            assert party.preprocessing.remaining == 0
            with pytest.raises(SharedSessionError, match="committed batch"):
                await party.multiply_independent(ops)
            assert peer.state.status is SessionStatus.ABORTED

    asyncio.run(run())


def test_wrong_batch_order_retires_inventory_before_handshake():
    async def run():
        parties, operands = _pair()
        party = parties[0]
        with pytest.raises(SharedSessionError, match="committed batch"):
            await party.multiply_independent(operands[0][::-1])
        assert party.peer.state.status is SessionStatus.ABORTED
        assert party.peer.socket.physical_writes == 0
        assert party.preprocessing.remaining == 0

    asyncio.run(run())


def test_aggregate_opening_limit_is_checked_before_handshake():
    async def run():
        parties, operands = _pair(max_opening_elements=3)
        party = parties[0]
        with pytest.raises(SharedMPCError, match="opening bounds"):
            await party.multiply_independent(operands[0])
        assert party.peer.socket.physical_writes == 0
        assert party.peer.state.status is SessionStatus.ABORTED
        assert party.preprocessing.remaining == 0

    asyncio.run(run())


def test_committed_batch_member_cannot_open_on_its_own():
    async def run():
        parties, operands = _pair()
        await asyncio.gather(*(p.peer.handshake() for p in parties))
        party = parties[0]
        with pytest.raises(SharedSessionError, match="outside its batch"):
            await party.multiply(*operands[0][0])
        assert party.peer.stats.sent_frames == 0
        assert party.peer.state.status is SessionStatus.ABORTED
        assert party.preprocessing.remaining == 0

    asyncio.run(run())


def test_triple_identity_mismatch_burns_remaining_inventory_before_opening():
    async def run():
        parties, operands = _pair(wrong_triple_id=True)
        await asyncio.gather(*(p.peer.handshake() for p in parties))
        for party, ops in zip(parties, operands):
            with pytest.raises(SharedMPCError, match="triple differs"):
                await party.multiply_independent(ops)
            assert party.peer.state.status is SessionStatus.ABORTED
            assert party.peer.stats.sent_frames == 0
            assert party.preprocessing.remaining == 0

    asyncio.run(run())


def test_cancellation_while_waiting_for_batch_reply_burns_later_floor():
    async def run():
        parties, operands = _pair()
        await asyncio.gather(*(p.peer.handshake() for p in parties))
        party = parties[0]
        task = asyncio.create_task(party.multiply_independent(operands[0]))
        await asyncio.wait_for(party.peer.socket.batch_sent.wait(), timeout=1)
        assert party.preprocessing.remaining == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert party.peer.state.status is SessionStatus.ABORTED
        assert party.peer.completed_batches == ()
        assert party.preprocessing.remaining == 0

    asyncio.run(run())


def test_batch_order_is_bound_to_graph():
    parties, _ = _pair()
    original = parties[0].peer
    other = SharedOpeningSchedule("a" * 64, (OpeningBatch(("b", "a")),))
    with pytest.raises(SharedSessionError, match="peer-bound graph"):
        ScheduledOpeningPeer(
            SharedSessionState(original.state.commitment, party=0),
            original.socket, opening_schedule=other,
            max_payload_bytes=1024, authenticated_peer_fingerprint="1" * 64, timeout_seconds=1,
        )


def test_integrated_prompt_dependency_bounds_exceed_target():
    audits = integrated_round_audits()
    assert [r["optimistic_exchanges_by_pair"] for r in audits] == [
        [50] + [44] * 15, [54] + [47] * 23, [56] + [49] * 23,
    ]
    assert all(row["batchable_multiply_exchanges"] == 0 for row in audits)
