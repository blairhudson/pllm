import asyncio
from dataclasses import replace

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics import shared_vocabulary_probe
from pllm.metrics.shared_layer_probe import measure_shared_steps
from pllm.metrics.shared_vocabulary_probe import (
    measure_vocabulary_feedback,
    measure_vocabulary_selection,
    vocabulary_admission_refusals,
    vocabulary_fixture,
)
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_party import SharedComputeParty
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection
from pllm.runtime.shared_vocabulary import PrivateVocabularyPlan
from pllm.runtime.shared_vocabulary_feedback import NetworkVocabularyFeedback


_LINK = LinkConditions(latency_ms=0.5)
_BOUND = (1 << 61) - 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("count", "winner", "tie"), [
    (4, 0, "all"),
    (4, 3, "none"),
    (16, 3, "cross_tree"),
    (256, 129, "right_subtree"),
])
async def test_exact_signed_comparison_and_embedding_including_ties(count, winner, tie, monkeypatch):
    exchanges = []
    exchange = SharedPeerConnection.exchange

    async def track(peer, kind, operation, payload):
        exchanges.append((peer.state.party, kind, operation))
        return await exchange(peer, kind, operation, payload)

    monkeypatch.setattr(SharedPeerConnection, "exchange", track)
    logits = np.full((1, count), -_BOUND, dtype=np.int64)
    if tie != "all":
        logits[0, winner] = _BOUND
    if tie in ("cross_tree", "right_subtree"):
        logits[0, -1] = _BOUND
    # Full ring embedding words may wrap during the moves, independently of
    # the stricter signed logit difference contract.
    embeddings = np.arange(count * 3, dtype=np.int64).reshape(count, 3)
    embeddings[1::2, 1] = np.iinfo(np.int64).max
    embeddings[::2, 1] = np.iinfo(np.int64).min
    plan = PrivateVocabularyPlan(embeddings, _BOUND, 256)
    arm = await measure_vocabulary_selection(_LINK, plan, logits)
    step, = arm["steps"]
    assert step["token"] == winner
    levels = count.bit_length() - 1
    assert arm["comparison_bits"] == 62
    assert arm["comparison_elements"] == count - 1
    assert step["material_per_party"]["masks"] == count - 1
    assert step["material_per_party"]["core_triples"] == arm["record_move_products"]
    left = [(kind, operation) for role, kind, operation in exchanges if role == 0]
    right = [(kind, operation) for role, kind, operation in exchanges if role == 1]
    assert left == right
    assert set(kind for kind, _ in left) == {"truncate.fss.open", "truncate.fss.bit", "multiply.open"}
    assert sum(name.endswith(".move") for _, name in left) == levels
    assert sum(kind == "truncate.fss.open" for kind, _ in left) == levels
    assert len(left) == step["dependent_duplex_rounds"]


def test_public_plan_validation_and_refusals():
    embeddings = np.zeros((4, 3), dtype=np.int64)
    plan = PrivateVocabularyPlan(embeddings, _BOUND, 1)
    embeddings[0, 0] = 1
    assert plan.embeddings[0, 0] == 0
    with pytest.raises(ValueError):
        plan.embeddings.setflags(write=True)
    with pytest.raises(SharedMPCError, match="signed floor gap"):
        replace(plan, logit_bound=1 << 61)
    with pytest.raises(SharedMPCError, match="power-of-two"):
        replace(plan, embeddings=embeddings[:3])
    assert [r["scope"] for r in vocabulary_admission_refusals()] == [
        "peer_move_preflight", "whole_session_preparation",
    ]


@pytest.mark.asyncio
async def test_selector_rejects_replay_without_another_opening():
    plan = PrivateVocabularyPlan(np.arange(12, dtype=np.int64).reshape(4, 3), 10, 1)
    generation = "vocabulary.1"

    def prepare(dealer, _):
        return dealer.split(np.array([[0, -1, 1, 1]], dtype=np.int64), "logits")

    async def execute(parties, _, inputs):
        async with asyncio.TaskGroup() as group:
            for party, logits in zip(parties, inputs, strict=True):
                group.create_task(plan.select(party, logits, generation))
        for party, logits in zip(parties, inputs, strict=True):
            frames = party.peer.stats.sent_frames
            with pytest.raises(SharedMPCError, match="comparison material is incomplete"):
                await plan.select(party, logits, generation)
            assert party.peer.stats.sent_frames == frames
            assert party.peer.state.status is SessionStatus.ABORTED
            assert party.preprocessing.remaining == 0

    await measure_shared_steps(
        _LINK, "vocabulary replay fixture", [plan.schedule(generation)], "hybrid_tree",
        prepare, execute, lambda *_: {},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("count", "decisions"), [
    (4, [2, 0, 2]), (16, [10, 4, 9]), (256, [179, 93, 91]),
])
async def test_consecutive_decodes_match_integer_oracle_and_resident_kv(count, decisions):
    plan, prompt = vocabulary_fixture(count)
    result = await measure_vocabulary_feedback(_LINK, plan, prompt)
    assert [step["token"] for step in result["steps"]] == decisions
    assert [step["kv_words"] for step in result["steps"]] == [8, 16, 24]
    assert len({step["kv_sha256"] for step in result["steps"]}) == 3


@pytest.mark.asyncio
async def test_failed_second_move_retires_every_party_cache_and_inventory(monkeypatch):
    runners = []
    multiply = SharedComputeParty.multiply

    def create(party, plan):
        runner = NetworkVocabularyFeedback(party, plan)
        runners.append(runner)
        return runner

    async def fail_move(party, left, right, operation_id):
        if operation_id == "vocabulary.2.1.move":
            raise asyncio.CancelledError
        return await multiply(party, left, right, operation_id)

    monkeypatch.setattr(shared_vocabulary_probe, "NetworkVocabularyFeedback", create)
    monkeypatch.setattr(SharedComputeParty, "multiply", fail_move)
    plan, prompt = vocabulary_fixture(4)
    with pytest.raises(asyncio.CancelledError):
        await measure_vocabulary_feedback(_LINK, plan, prompt)
    assert len(runners) == 2
    for runner in runners:
        assert runner.position == 1
        assert runner.party.peer.state.status is SessionStatus.ABORTED
        assert runner.party.preprocessing.remaining == 0
        with pytest.raises(SharedMPCError, match="inactive"):
            runner.cache_tensors()
        with pytest.raises(SharedMPCError, match="inactive"):
            runner.feedback_tensor()


@pytest.mark.asyncio
async def test_graph_mismatch_refuses_before_any_masked_openings(monkeypatch):
    parties = []

    def create(party, plan):
        parties.append(party)
        mismatched = replace(plan.vocabulary, embeddings=plan.vocabulary.embeddings[::-1])
        return NetworkVocabularyFeedback(party, replace(plan, vocabulary=mismatched))

    plan, prompt = vocabulary_fixture(4)
    monkeypatch.setattr(shared_vocabulary_probe, "NetworkVocabularyFeedback", create)
    with pytest.raises(SharedMPCError, match="graph differs"):
        await measure_vocabulary_feedback(_LINK, plan, prompt)
    assert parties and all(p.peer.stats.sent_frames == 0 and p.preprocessing.remaining == 0 for p in parties)
