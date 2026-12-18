import hashlib
from dataclasses import replace

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics import shared_vocabulary_probe
from pllm.metrics.shared_vocabulary_probe import measure_vocabulary_feedback, measure_vocabulary_selection, vocabulary_fixture
from pllm.metrics.shared_vocabulary_radix_probe import vocabulary_radix_admission_refusals
from pllm.runtime.shared_attention import NetworkSharedKVAttention
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_norm_probe import norm_oracle
from pllm.runtime.shared_session import SessionStatus
from pllm.runtime.shared_vocabulary import PrivateVocabularyPlan
from pllm.runtime.shared_vocabulary_feedback import NetworkVocabularyFeedback


_LINK = LinkConditions(latency_ms=0.5)


def _plans(count):
    base, prompt = vocabulary_fixture(count)
    radix = replace(base, vocabulary=replace(base.vocabulary, algorithm="radix_fss"))
    return radix, replace(radix, precompute_embeddings=True), prompt


def test_projection_uses_original_integer_floors_and_binds_only_continuations():
    radix, precomputed, _ = _plans(32)
    table = precomputed._selector(1).projected_embeddings
    layer = radix.layers[0]
    normalized, _ = norm_oracle(radix.vocabulary.embeddings, layer.before_attention, True)
    matrix = layer.attention.projection
    reference = normalized @ matrix.coefficients.T * matrix.row_multipliers // matrix.scale
    np.testing.assert_array_equal(table, reference)
    assert reference.min() < 0
    with pytest.raises(ValueError):
        table.setflags(write=True)
    assert precomputed.graph() != radix.graph()
    assert precomputed.comparison_schedule()[0] != radix.comparison_schedule()[0]
    assert precomputed.comparison_schedule()[-1] == radix.comparison_schedule()[-1]
    assert precomputed._selector(precomputed.decisions).projected_embeddings is None
    for index, ((original_floors, original_moves), (floors, moves)) in enumerate(
        zip(radix.schedule(), precomputed.schedule(), strict=True), start=1,
    ):
        omitted = (f"layer0.{index}.pre.", f"layer0.{index}.qkv.") if index > 1 else ()
        assert floors == [slot for slot in original_floors if not slot[0].startswith(omitted)]
        assert {n: s for n, s in moves.items() if n.startswith("layer")} == {
            n: s for n, s in original_moves.items() if n.startswith("layer") and not n.startswith(omitted)
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [8, 256])
async def test_radix_ties_select_matching_signed_embedding_and_projected_row(count):
    embeddings = np.arange(count * 4, dtype=np.int64).reshape(count, 4)
    projected = np.arange(count * 8, dtype=np.int64).reshape(count, 8)
    winner = count // 2 + 1
    projected[winner, :2] = [np.iinfo(np.int64).min, np.iinfo(np.int64).max]
    plan = PrivateVocabularyPlan(embeddings, 128, 256, "radix_fss", projected)
    assert plan._compact_records == (count == 8)
    expected = hashlib.sha256(projected[winner].astype("<i8").tobytes()).hexdigest()
    projected[winner] = 0
    logits = np.full((1, count), -128, dtype=np.int64)
    logits[0, [winner, count - 1]] = 128
    measured = await measure_vocabulary_selection(_LINK, plan, logits)
    assert measured["steps"][0]["token"] == winner
    assert measured["steps"][0]["projected_embedding_sha256"] == expected


@pytest.mark.asyncio
async def test_precomputed_feedback_projects_only_prompt_and_keeps_exact_kv():
    radix, precomputed, prompt = _plans(32)
    control = await measure_vocabulary_feedback(_LINK, radix, prompt)
    optimized = await measure_vocabulary_feedback(_LINK, precomputed, prompt)
    for index, (a, b) in enumerate(zip(control["steps"], optimized["steps"], strict=True), start=1):
        assert a["projected_rows_by_layer"] == (index, index)
        assert b["projected_rows_by_layer"] == (1, index)
        for key in ("token", "embedding_sha256", "kv_sha256"):
            assert a[key] == b[key]


@pytest.mark.asyncio
async def test_precomputed_feedback_retires_on_invalid_projected_share(monkeypatch):
    _, plan, prompt = _plans(8)
    runners = []
    run = NetworkSharedKVAttention._run

    def capture(party, value):
        runner = NetworkVocabularyFeedback(party, value)
        runners.append(runner)
        return runner

    async def substitute(attention, value, *, position, hidden_bound, preprojected=False):
        if preprojected:
            value = replace(value, scale=value.scale * 2)
        return await run(attention, value, position=position, hidden_bound=hidden_bound, preprojected=preprojected)

    monkeypatch.setattr(shared_vocabulary_probe, "NetworkVocabularyFeedback", capture)
    monkeypatch.setattr(NetworkSharedKVAttention, "_run", substitute)
    with pytest.raises(ExceptionGroup) as failure:
        await measure_vocabulary_feedback(_LINK, plan, prompt)
    assert failure.value.subgroup(SharedMPCError) is not None
    assert len(runners) == 2
    for runner in runners:
        assert runner.position == 1
        assert runner.party.peer.state.status is SessionStatus.ABORTED
        assert runner.party.preprocessing.remaining == 0
        assert runner._next_projection is None
        with pytest.raises(SharedMPCError, match="inactive"):
            runner.cache_tensors()


@pytest.mark.asyncio
async def test_precomputed_graph_cannot_use_stock_feedback_admission(monkeypatch):
    radix, precomputed, prompt = _plans(8)
    mismatches = []

    def substitute(party, _):
        mismatches.append(party)
        return NetworkVocabularyFeedback(party, precomputed)

    monkeypatch.setattr(shared_vocabulary_probe, "NetworkVocabularyFeedback", substitute)
    with pytest.raises(SharedMPCError, match="graph differs"):
        await measure_vocabulary_feedback(_LINK, radix, prompt)
    assert mismatches and all(p.peer.stats.sent_frames == 0 and p.preprocessing.remaining == 0 for p in mismatches)


def test_larger_vocabulary_schedules_report_unchanged_admission_caps():
    refusals = vocabulary_radix_admission_refusals()
    assert len(refusals) == 5
    tree, = [r for r in refusals if r["algorithm"] == "tree"]
    assert tree["decisions"] == 24
    assert tree["required_masks_per_party"] > 16_384
    assert "aggregate opening budget exceeded" in tree["error"]
    for radix in (r for r in refusals if r["algorithm"] == "radix_fss"):
        assert "/2097152 key bytes" in radix["error"]
        stage = "with stock floors" if radix["decisions"] == 16 else "before stock floors"
        assert stage in radix["error"]
