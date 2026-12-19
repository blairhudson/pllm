import asyncio
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_embedding_precompute_probe import _fixture
from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_layer_probe import measure_shared_steps
from pllm.metrics.shared_sustained_probe import sustained_fixture, sustained_oracle
from pllm.runtime.shared_embedding_precompute import _PublicEmbeddingPrecompute
from pllm.runtime.shared_mpc import PartyRuntime, ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import norm_oracle
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection
from pllm.runtime.shared_sustained import NetworkSustainedFeedback


def test_projection_matches_integer_oracle_and_affine_selection():
    baseline, _ = _fixture(4)
    optimized = replace(baseline, precompute_embeddings=True)
    layer, *_ = optimized.feedback.layers
    embeddings = optimized.feedback.embeddings
    normalized, _ = norm_oracle(embeddings, layer.before_attention, True)
    matrix = layer.attention.projection
    expected = normalized @ matrix.coefficients.T * matrix.row_multipliers // matrix.scale
    table = optimized._embedding_precompute
    np.testing.assert_array_equal(table.qkv, expected)
    assert (expected < 0).any()
    dealer = ReferenceDealer("public-row-oracle")
    for bit in (0, 1):
        token = dealer.split(np.array([[[bit]]], dtype=np.int64), "decision")
        left, right = [
            table.share_rows(PartyRuntime(dealer.session_id, share.party), share) for share in token
        ]
        for a, b, public in zip(left, right, (embeddings, expected), strict=True):
            np.testing.assert_array_equal(reconstruct(a, b).view(np.int64)[0], public[[bit, 0, 1]])
            assert a.scale == b.scale == layer.attention.scale


def test_full_2048_row_projection_matches_oracle_and_rejects_larger_table():
    plan, _ = vocabulary_graph_scale_fixture(width=16, decisions=2, candidates=2048, single_opening=True)
    layer = plan.layers[0]
    embeddings = plan.vocabulary.embeddings
    table = _PublicEmbeddingPrecompute.compile(embeddings, layer)
    normalized, _ = norm_oracle(embeddings, layer.before_attention, True)
    matrix = layer.attention.projection
    expected = normalized @ matrix.coefficients.T * matrix.row_multipliers // matrix.scale
    np.testing.assert_array_equal(table.embeddings, embeddings)
    np.testing.assert_array_equal(table.qkv, expected)
    with pytest.raises(SharedMPCError, match="public embedding rows"):
        _PublicEmbeddingPrecompute.compile(np.tile(embeddings, (2, 1)), layer)


def test_schedules_omit_only_later_first_layer_pre_norm_and_qkv():
    baseline, _ = _fixture(6)
    optimized = replace(baseline, precompute_embeddings=True)
    original_lookups, optimized_lookups = [], []
    original = baseline.schedule(lookup_stages=original_lookups)
    changed = optimized.schedule(lookup_stages=optimized_lookups)
    assert original_lookups == optimized_lookups
    assert original[0][0] == changed[0][0]
    first_commit = optimized._commit_operation(2)
    assert first_commit.endswith(optimized._embedding_precompute.fingerprint)
    assert changed[0][1] == {
        first_commit if name == "commit.2" else name: shape for name, shape in original[0][1].items()
    }
    for stop, (before, after) in enumerate(zip(original[1:], changed[1:], strict=True), start=2):
        base = f"layer0.{2 * stop}"
        omit = (f"{base}.pre.", f"{base}.qkv.")
        assert after[0] == [slot for slot in before[0] if not slot[0].startswith(omit)]
        assert after[1] == {name: shape for name, shape in before[1].items() if not name.startswith(omit)}
    with pytest.raises(SharedMPCError, match="two-decision lookahead"):
        replace(optimized, lookahead=False, compact_lookups=False)


async def _measure(plan, prompt, verify, *, runtime_plan=None, repeat_prompt=False):
    runners = []

    def prepare(dealer, index):
        if index and not repeat_prompt:
            return None, None
        return dealer.split(prompt, "prompt", scale=plan.feedback.layers[0].attention.scale)

    async def execute(parties, index, inputs):
        if not index:
            runners.extend(NetworkSustainedFeedback(party, runtime_plan or plan) for party in parties)
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(runner.run(value))
                    for runner, value in zip(runners, inputs, strict=True)
                ]
            return tuple(task.result() for task in tasks)
        except BaseException:
            for runner in runners:
                assert runner.position == index * plan.step_width
                assert runner.party.peer.state.status is SessionStatus.ABORTED
                assert runner.party.preprocessing.remaining == 0
                assert runner._next_token is None
                with pytest.raises(SharedMPCError, match="inactive"):
                    runner.cache_tensors()
            raise

    graph = json.dumps(asdict(plan), sort_keys=True, default=np.ndarray.tolist)
    await measure_shared_steps(
        LinkConditions(), graph, plan.schedule(), "hybrid_tree", prepare, execute,
        lambda index, results: verify(index, results, runners),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("row", "previous_bit"), [
    ([45, 68, 49, -51], 1),
    ([80, 24, 0, -23], 0),
])
async def test_preprojected_feedback_uses_resident_bit_and_commits_only_selected_kv(row, previous_bit):
    baseline, _ = sustained_fixture(decisions=4)
    plan = replace(baseline, precompute_embeddings=True)
    prompt = np.array([[row]], dtype=np.int64)
    expected = sustained_oracle(baseline, prompt)
    assert expected[1][0] == previous_bit

    def verify(index, results, runners):
        stop = 2 * (index + 1)
        np.testing.assert_array_equal(reconstruct(*results), [[tok for tok, _ in expected[stop - 2:stop]]])
        committed = [reconstruct(*pair).view(np.int64)
                     for pair in zip(*(runner.cache_tensors() for runner in runners), strict=True)]
        for decision in (stop - 1, stop):
            for actual, reference in zip(committed, expected[decision - 1][1], strict=True):
                np.testing.assert_array_equal(actual[:, :, :decision], reference)
        for runner in runners:
            assert runner.projected_rows == (3, 3 * (index + 1))
        # A consumed response share must be independent of the next resident bit.
        results[0].values[0, -1] ^= np.uint64(1)
        return {}

    await _measure(plan, prompt, verify)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["mismatched_table", "replacement_prompt", "later_commit"])
async def test_precompute_retires_on_binding_input_or_commit_failure(fault, monkeypatch):
    baseline, prompt = sustained_fixture(decisions=6)
    plan = replace(baseline, precompute_embeddings=True)
    runtime_plan = plan
    if fault == "mismatched_table":
        embeddings = plan.feedback.embeddings.copy()
        embeddings[0, 0] += 1
        runtime_plan = replace(plan, feedback=replace(plan.feedback, embeddings=embeddings))
        assert runtime_plan._commit_operation(2) != plan._commit_operation(2)
    elif fault == "later_commit":
        exchange = SharedPeerConnection.exchange

        async def reject_commit(peer, kind, operation_id, payload):
            if operation_id == "commit.4":
                raise SharedMPCError("injected specialized commit failure")
            return await exchange(peer, kind, operation_id, payload)

        monkeypatch.setattr(SharedPeerConnection, "exchange", reject_commit)

    def verify(index, results, runners):
        assert fault != "mismatched_table" and index == 0
        return {}

    with pytest.raises(ExceptionGroup) as error:
        await _measure(plan, prompt, verify, runtime_plan=runtime_plan,
                       repeat_prompt=fault == "replacement_prompt")
    expected = {
        "mismatched_table": "preprocessing is unavailable",
        "replacement_prompt": "must use resident history",
        "later_commit": "injected specialized commit failure",
    }[fault]
    assert all(isinstance(exc, SharedMPCError) and expected in str(exc) for exc in error.value.exceptions)
