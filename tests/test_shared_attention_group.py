import asyncio
from dataclasses import replace

import numpy as np
import pytest

from pllm.metrics.shared_attention_group_probe import _component, _demand, _fixture, _request, _request_schedule
from pllm.runtime.shared_attention_reuse import PrefixAttentionRows
from pllm.runtime.shared_lookup_compact import _PublicFeedbackScores
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection


@pytest.mark.parametrize(("decisions", "opened", "grouped_opened"), [
    (32, 14_276, 12_836), (48, 24_868, 21_556),
])
def test_grouped_request_changes_only_first_layer_post_reciprocal_work(decisions, opened, grouped_opened):
    plan, _ = _fixture(decisions)
    baseline, baseline_lookups = _request_schedule(plan)
    grouped, grouped_lookups = _request_schedule(replace(plan, aggregate_equal_scores=True))
    assert grouped_lookups == baseline_lookups
    assert baseline[0] == grouped[0]
    before, after = (_demand(stages, baseline_lookups) for stages in (baseline, grouped))
    assert before["total_floor_and_lookup_elements"] == opened
    assert after["total_floor_and_lookup_elements"] == grouped_opened
    assert after["lookup_elements"] == before["lookup_elements"]
    assert after["core_triple_elements"] == before["core_triple_elements"] - 3 * (opened - grouped_opened)
    for original, optimized in zip(baseline[1:], grouped[1:], strict=True):
        for old, new in zip(original[0], optimized[0], strict=True):
            if old.operation_id.startswith("layer0.") and old.operation_id.endswith(".probability_truncate"):
                assert new.shape == (1, 2, 3, 2)
                assert (new.operation_id, new.bits, new.method) == (old.operation_id, old.bits, old.method)
            else:
                assert new == old
        assert [name for name in original[1] if not name.startswith("layer0.")] == [
            name for name in optimized[1] if not name.startswith("layer0.")
        ]
        for name, dims in original[1].items():
            if not (name.startswith("layer0.") and (name.endswith(".probability") or ".attention.value." in name)):
                assert optimized[1][name] == dims


def test_group_has_full_denominator_multiplicity_and_sums_only_visible_private_values():
    plan, _ = _fixture(6)
    scores = _PublicFeedbackScores.certify(plan.feedback, aggregate_equal_scores=True)
    layout = PrefixAttentionRows(6)
    group = scores.group(layout)
    rng = np.random.default_rng(663)
    shape = (1, 2, 3, 6, 2)
    clear = rng.integers(-27, 28, size=shape, dtype=np.int64)
    # Nonzero padding is invisible even when its local shares look arbitrary.
    clear[:, :, 0, -1] = -2000
    left = rng.integers(0, 1 << 64, size=shape, dtype=np.uint64)
    right = clear.view(np.uint64) - left
    actual = (group.sum_values(left) + group.sum_values(right)).view(np.int64)
    expected = clear[..., :2, :].copy()
    for row, visible in enumerate((5, 6, 6)):
        expected[:, :, row, 1] = clear[:, :, row, 1:visible].sum(axis=-2)
    np.testing.assert_array_equal(actual, expected)
    prompt = rng.integers(0, 1 << 64, size=(2, 1, 2, 1, 3), dtype=np.uint64)
    baseline = sum(scores.expand(part, layout, party) for party, part in enumerate(prompt))
    packed = sum(group.pack_exponential(part, party) for party, part in enumerate(prompt))
    multiplicities = group.multiplicities().astype(np.uint64)
    np.testing.assert_array_equal((packed * multiplicities).sum(axis=-1), baseline.sum(axis=-1))


@pytest.mark.asyncio
@pytest.mark.parametrize("key_tile_size", [1, 3])
async def test_grouped_attention_matches_signed_oracle_with_tiled_products(key_tile_size):
    plan, prompt = _fixture(6)
    first, second = plan.feedback.layers
    first = replace(first, attention=replace(first.attention, key_tile_size=key_tile_size))
    plan = replace(plan, feedback=replace(plan.feedback, layers=(first, second)))
    baseline_scores = _PublicFeedbackScores.certify(plan.feedback)
    grouped_scores = _PublicFeedbackScores.certify(plan.feedback, aggregate_equal_scores=True)
    before = await _component(plan, prompt, baseline_scores, threads=0)
    after = await _component(plan, prompt, grouped_scores, threads=0)
    assert before["steps"][0]["output_sha256"] == after["steps"][0]["output_sha256"]
    assert before["demand"]["probability_floor_elements"] == 36
    assert after["demand"]["probability_floor_elements"] == 12
    assert all(a > b for a, b in zip(
        before["steps"][0]["directed_tcp_bytes"], after["steps"][0]["directed_tcp_bytes"], strict=True,
    ))


@pytest.mark.asyncio
async def test_divergent_scores_keep_original_fused_scores_and_probability_floor():
    plan, prompt = _fixture(6)
    embeddings = plan.feedback.embeddings.copy()
    embeddings[1] = -plan.feedback.layers[0].input_bound
    plan = replace(plan, feedback=replace(plan.feedback, embeddings=embeddings))
    baseline = _PublicFeedbackScores.certify(plan.feedback)
    grouped = _PublicFeedbackScores.certify(plan.feedback, aggregate_equal_scores=True)
    assert baseline is grouped is None
    stage, lookups = _request_schedule(replace(plan, aggregate_equal_scores=True))
    assert (stage, lookups) == _request_schedule(plan)
    assert lookups[-1][0].reuse_rows
    measured = await _component(plan, prompt, grouped, threads=0)
    assert measured["demand"]["probability_floor_elements"] == 36
    assert measured["demand"]["lookup_elements"] > 12
    assert measured["steps"][0]["oracle_words"] == 12


@pytest.mark.asyncio
async def test_grouped_sustained_runner_with_precomputed_embeddings_commits_oracle_kv():
    plan, prompt = _fixture(4)
    plan = replace(plan, aggregate_equal_scores=True, precompute_embeddings=True)
    local, online = await _request(plan, prompt, threads=0)
    assert local["status"] == "measured"
    assert len(online["tokens"]) == len(online["kv_sha256_by_decision"]) == 4
    assert online["depleted_entries_by_party"] == [0, 0]
    assert online["peers_closed"]


@pytest.mark.asyncio
async def test_grouped_attention_cancellation_retires_masked_inventory(monkeypatch):
    plan, prompt = _fixture(6)
    scores = _PublicFeedbackScores.certify(plan.feedback, aggregate_equal_scores=True)
    entered = [asyncio.Event(), asyncio.Event()]
    blocked = asyncio.Event()
    parties = []
    exchange = SharedPeerConnection.exchange

    async def interrupt(peer, kind, operation_id, payload):
        if operation_id == "layer0.6.attention.probability":
            entered[peer.state.party].set()
            await blocked.wait()
        return await exchange(peer, kind, operation_id, payload)

    monkeypatch.setattr(SharedPeerConnection, "exchange", interrupt)
    task = asyncio.create_task(_component(plan, prompt, scores, threads=0, on_parties=parties.extend))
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
