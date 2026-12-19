import hashlib
from dataclasses import replace

import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics import shared_vocabulary_cycle_probe as probe
from pllm.metrics.shared_vocabulary_probe import _feedback_oracle, vocabulary_fixture
from pllm.runtime import shared_vocabulary_delivery as delivery
from pllm.runtime.shared_cycle import CyclePhase, SharedCycleStock
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_session import SessionStatus
from pllm.runtime.shared_vocabulary_feedback import NetworkVocabularyFeedback

_LINK = LinkConditions(latency_ms=0.5)


def _fixture(count=8, decisions=3):
    plan, prompt = vocabulary_fixture(count, decisions=decisions)
    plan = replace(plan, vocabulary=replace(plan.vocabulary, algorithm="radix_fss"), precompute_embeddings=True)
    schedule = hashlib.sha256(plan.graph().encode()).hexdigest(), plan.schedule(), plan.comparison_schedule()
    return plan, prompt, schedule


@pytest.mark.asyncio
async def test_packet_rejects_wrong_holder_and_same_role_replay():
    _, _, schedule = _fixture()
    admission, (left, right), steps = delivery.issue_vocabulary_packets(*schedule)

    async def transfer(payload):
        assert len(payload) == left.encoded.encoded_bytes
        return payload

    with pytest.raises(SharedMPCError, match="another party or session"):
        await right.deliver(admission.session_id, 0, transfer)
    assert right.retained_body_bytes == 0
    with pytest.raises(SharedMPCError, match="unavailable"):
        await right.deliver(admission.session_id, 1, transfer)

    await left.deliver(admission.session_id, 0, transfer)
    with pytest.raises(SharedMPCError, match="already staged"):
        await left.deliver(admission.session_id, 0, transfer)
    footprint = left.prepare_offline()
    assert footprint.array_bytes + footprint.point_key_body_bytes == admission.per_party_material_body_bytes
    assert footprint.point_key_body_bytes == admission.per_party_key_bytes
    assert footprint.comparison_table_bytes > 0
    inventory = left.take_inventory()
    try:
        assert inventory.party == 0
        assert inventory.remaining == sum(step.entries for step in steps)
        with pytest.raises(SharedMPCError, match="not READY or was consumed"):
            left.take_inventory()
    finally:
        inventory.cancel()


def test_aggregate_admission_refuses_before_issuance(monkeypatch):
    _, _, schedule = _fixture(count=256, decisions=16)

    def unexpected_issue(*_):
        pytest.fail("an over-budget vocabulary schedule reached material issue")

    monkeypatch.setattr(delivery, "_issue_fast_vocabulary_steps", unexpected_issue)
    with pytest.raises(SharedMPCError, match="key bytes"):
        delivery.issue_vocabulary_packets(*schedule)


@pytest.mark.asyncio
async def test_failed_second_delivery_burns_both_roles_and_never_publishes(monkeypatch):
    plan, prompt, schedule = _fixture()
    stock = SharedCycleStock()
    issued = []

    async def fail_delivery(_link, session, packets):
        issued.extend(packets)

        async def intact(record):
            return record

        async def truncated(record):
            return record[:-1]

        await packets[0].deliver(session, 0, intact)
        await packets[1].deliver(session, 1, truncated)

    monkeypatch.setattr(probe, "_deliver_packets", fail_delivery)
    with pytest.raises(SharedMPCError, match="changed"):
        await stock.refill(lambda: probe._prepare_row(_LINK, plan, prompt, schedule, 0))
    assert stock.phase is CyclePhase.EMPTY
    assert len(issued) == 2
    for packet in issued:
        assert packet.retained_body_bytes == 0
        with pytest.raises(SharedMPCError, match="not READY"):
            packet.take_inventory()


@pytest.mark.asyncio
async def test_failed_response_retires_parties_and_disallows_replay(monkeypatch):
    plan, prompt, schedule = _fixture()
    expected = tuple(_feedback_oracle(plan, prompt))
    stock = SharedCycleStock()
    await stock.refill(lambda: probe._prepare_row(_LINK, plan, prompt, schedule, 0))
    original_run = NetworkVocabularyFeedback.run
    failed = []
    claimed = []

    async def fail_second_decision(self, share):
        if self.position == 1:
            assert self.party.preprocessing.remaining > 0
            failed.append(self)
            raise SharedMPCError("injected vocabulary response failure")
        return await original_run(self, share)

    async def respond(row):
        claimed.append(row)
        return await probe._execute_row(_LINK, plan, expected, row)

    with monkeypatch.context() as patch:
        patch.setattr(NetworkVocabularyFeedback, "run", fail_second_decision)
        with pytest.RaisesGroup(SharedMPCError, SharedMPCError):
            await stock.respond(respond)
    assert len(failed) == 2
    assert stock.phase is CyclePhase.EMPTY
    for runner in failed:
        assert runner.party.peer.state.status is SessionStatus.ABORTED
        assert runner.party.preprocessing.remaining == 0
        assert runner._next_projection is None
        assert runner.party.peer.socket.sock.fileno() == -1
        with pytest.raises(SharedMPCError, match="inactive"):
            runner.cache_tensors()
    with pytest.raises(SharedMPCError, match="consumed"):
        await probe._execute_row(_LINK, plan, expected, claimed[0])

    replacement = await stock.refill(lambda: probe._prepare_row(_LINK, plan, prompt, schedule, 0))
    assert replacement["session_id"] != claimed[0].commitment.session_id
    result = await stock.respond(respond)
    assert result["peers_closed"]
    assert [step["token"] for step in result["steps"]] == [token for token, _, _ in expected]
    stock.close()
