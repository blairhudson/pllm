import asyncio
from dataclasses import replace
from math import prod

import pytest

from pllm.metrics.shared_attention_group_probe import _fixture, _request
from pllm.metrics.shared_branch_reuse_probe import measure_branch_reuse_component
from pllm.runtime.shared_attention_reuse import PrefixAttentionRows
from pllm.runtime.shared_lookup_compact import _PublicFeedbackScores
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection


def _plan(decisions):
    plan, prompt = _fixture(decisions)
    return replace(plan, aggregate_equal_scores=True, precompute_embeddings=True), prompt


def _schedule(plan):
    lookups = []
    return plan.schedule(lookup_stages=lookups), lookups


def test_pruning_only_changes_certified_qk_shapes_at_48_decisions():
    plan, _ = _plan(48)
    baseline, baseline_lookups = _schedule(plan)
    pruned, pruned_lookups = _schedule(replace(plan, prune_certified_qk=True))
    assert baseline_lookups == pruned_lookups
    assert baseline[0] == pruned[0]
    for stop, ((before_floors, before), (after_floors, after)) in enumerate(
        zip(baseline[1:], pruned[1:], strict=True), start=2,
    ):
        prefix = f"layer0.{stop * 2}.attention.qk."
        assert before_floors == after_floors
        assert {name: shape for name, shape in after.items() if name.startswith(prefix)} == {
            f"{prefix}prompt": (1, 2, 3, 1, 2),
        }
        assert {name: shape for name, shape in before.items() if not name.startswith(prefix)} == {
            name: shape for name, shape in after.items() if not name.startswith(prefix)
        }
        assert sum(map(prod, before.values())) - sum(map(prod, after.values())) == 12 * (stop * 2 - 1)


def test_divergent_scores_keep_full_qk_schedule():
    plan, _ = _plan(6)
    embeddings = plan.feedback.embeddings.copy()
    embeddings[1] = -plan.feedback.layers[0].input_bound
    plan = replace(plan, feedback=replace(plan.feedback, embeddings=embeddings))
    assert _PublicFeedbackScores.certify(plan.feedback) is None
    assert _schedule(plan) == _schedule(replace(plan, prune_certified_qk=True))


def test_pruning_rejects_missing_tile_and_prompt_pair():
    options = dict(prefix="layer0.6.attention", heads=2, width=2, key_tile_size=3)
    with pytest.raises(SharedMPCError, match="does not match"):
        PrefixAttentionRows(6).prune_qk_schedule({"layer0.6.attention.qk.0": (1, 2, 3, 3, 2)}, **options)
    with pytest.raises(SharedMPCError, match="continuing prefix geometry"):
        PrefixAttentionRows(2).prune_qk_schedule({}, **options)


@pytest.mark.asyncio
@pytest.mark.parametrize("key_tile_size", [1, 3, 64])
async def test_pruned_qk_matches_exact_reference_and_opens_only_prompt_column(key_tile_size, monkeypatch):
    plan, prompt = _plan(6)
    first, second = plan.feedback.layers
    first = replace(first, attention=replace(first.attention, key_tile_size=key_tile_size))
    plan = replace(plan, feedback=replace(plan.feedback, layers=(first, second)))
    frames = []
    exchange = SharedPeerConnection.exchange

    async def record(peer, kind, operation_id, payload):
        if ".attention.qk." in operation_id:
            frames.append((peer.state.party, operation_id))
        return await exchange(peer, kind, operation_id, payload)

    monkeypatch.setattr(SharedPeerConnection, "exchange", record)
    before = await measure_branch_reuse_component(plan, prompt, threads=0)
    assert len(frames) == 2 * ((6 + key_tile_size - 1) // key_tile_size)
    frames.clear()
    after = await measure_branch_reuse_component(replace(plan, prune_certified_qk=True), prompt, threads=0)
    assert sorted(frames) == [(party, "layer0.6.attention.qk.prompt") for party in (0, 1)]
    assert before["steps"][0]["output_sha256"] == after["steps"][0]["output_sha256"]
    assert before["work"]["qk_triples"] == 72
    assert after["work"]["qk_triples"] == 12
    assert before["demand"]["lookup_elements"] == after["demand"]["lookup_elements"]
    assert before["preparation"]["body_bytes_per_holder"] - after["preparation"]["body_bytes_per_holder"] == 24 * 60


@pytest.mark.asyncio
async def test_pruned_qk_full_request_keeps_committed_tokens_and_kv():
    plan, prompt = _plan(4)
    _, baseline = await _request(plan, prompt, threads=0)
    _, optimized = await _request(replace(plan, prune_certified_qk=True), prompt, threads=0)
    assert baseline["tokens"] == optimized["tokens"]
    assert baseline["kv_sha256_by_decision"] == optimized["kv_sha256_by_decision"]
    assert optimized["depleted_entries_by_party"] == [0, 0]
    assert optimized["peers_closed"]


@pytest.mark.asyncio
async def test_cancel_pruned_prompt_opening_retires_material(monkeypatch):
    plan, prompt = _plan(6)
    entered = [asyncio.Event(), asyncio.Event()]
    blocked = asyncio.Event()
    parties = []
    exchange = SharedPeerConnection.exchange

    async def interrupt(peer, kind, operation_id, payload):
        if operation_id == "layer0.6.attention.qk.prompt":
            entered[peer.state.party].set()
            await blocked.wait()
        return await exchange(peer, kind, operation_id, payload)

    monkeypatch.setattr(SharedPeerConnection, "exchange", interrupt)
    task = asyncio.create_task(measure_branch_reuse_component(
        replace(plan, prune_certified_qk=True), prompt, threads=0, on_parties=parties.extend,
    ))
    try:
        async with asyncio.timeout(5):
            await asyncio.gather(*(event.wait() for event in entered))
        assert len(parties) == 2
        assert all(party.preprocessing.remaining > 0 for party in parties)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert all(party.preprocessing.remaining == 0 for party in parties)
    assert all(party.peer.state.status is SessionStatus.ABORTED for party in parties)
