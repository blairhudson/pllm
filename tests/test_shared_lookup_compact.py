from contextlib import nullcontext
from dataclasses import replace
from itertools import product
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_context_probe import reuse_prefix_attention
from pllm.metrics.shared_lookup_compact_probe import _fixture
from pllm.metrics.shared_sustained_probe import sustained_fixture
from pllm.runtime import shared_indexed
from pllm.runtime.shared_attention_reuse import PrefixAttentionRows
from pllm.runtime.shared_compact_prep import _Cursor
from pllm.runtime.shared_indexed import IndexedLookup, IndexedTableRow, IntervalIndexedLookup
from pllm.runtime.shared_lookup_compact import _PublicFeedbackScores
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_norm_probe import norm_oracle


@pytest.mark.parametrize("native", [False, True])
def test_cyclic_lookup_round_trip_all_shifts_and_openings(monkeypatch, native):
    scope = nullcontext()
    if native:
        module = pytest.importorskip("pllm._native")
        if not hasattr(module, "_ScoreIntervalExecutor"):
            pytest.skip("native score interval wheel required")
        scope = NativeScoreExecutor(threads=2).activate()

    rows = (
        IndexedTableRow(-7, (-3, -3, 9, 0, -1, 7, 7, -9, 0, 5, 11, 12, 4)),
        IndexedTableRow(20, (-9,) * 16),
        IndexedTableRow(-1, (1, -4)),
    )
    dense = IndexedLookup("cycle", (16, 16, 3, 1), 16, 64, rows)
    compact = IntervalIndexedLookup.from_dense(dense)
    assert compact.key_bytes < dense.key_bytes
    assert compact.fingerprint != dense.fingerprint
    # Constant row has one output column with no transitions; tiny row stays dense.
    assert compact._changes[1:] == (((),), None)

    points = np.arange(16, dtype=np.uint64)
    hidden = np.broadcast_to(points[:, None, None, None], compact.shape)
    opened = np.broadcast_to(points[None, :, None, None], compact.shape).copy()
    opened[:, :, 2] &= 1
    random_ring = shared_indexed._random_ring
    for slot in (dense, compact):
        first_draw = iter((hidden,))
        # Force every cyclic rotation while leaving all individual shift
        # shares and point-key roots freshly sampled.
        def draw(shape):
            fixed = next(first_draw, None)
            return random_ring(shape) if fixed is None else fixed

        executor = scope if slot is compact else nullcontext()
        with monkeypatch.context() as context, executor:
            context.setattr(shared_indexed, "_random_ring", draw)
            pair = shared_indexed._issue_shares(slot, uuid4().hex)
            outputs = []
            for party, share in enumerate(pair):
                packed = share.pack()
                assert len(packed) == slot.body_bytes
                cursor = _Cursor(memoryview(packed))
                restored = shared_indexed._IndexedShare.read(cursor.take, slot)
                assert not cursor.remaining
                outputs.append(restored.evaluate(slot, party, opened))

        expected = np.empty(slot.shape, dtype=np.int64)
        for ordinal, row in enumerate(rows):
            padded = np.array(row.values + (0,) * (row.domain - len(row.values)), dtype=np.int64)
            expected[:, :, ordinal, 0] = padded[(points[None] - points[:, None]) & (row.domain - 1)]
        np.testing.assert_array_equal((outputs[0] + outputs[1]).view(np.int64), expected)


def test_certified_feedback_pairs_and_prompt_column():
    plan, _ = sustained_fixture(decisions=16, score_method="fusion", reciprocal_method="indexed")
    plan = reuse_prefix_attention(plan)
    first = plan.feedback.layers[0]
    attention = first.attention
    scores = _PublicFeedbackScores.certify(plan.feedback)
    assert scores is not None

    norm, _ = norm_oracle(plan.feedback.embeddings, first.before_attention, True)
    matrix = attention.projection
    projected = (norm @ matrix.coefficients.T) * matrix.row_multipliers // matrix.scale
    n, h, k = attention.width, attention.query_heads, attention.kv_heads
    queries = projected[:, :h * n].reshape(2, h, n)
    keys = projected[:, h * n:(h + k) * n].reshape(2, k, n).repeat(h // k, axis=1)
    lookups = []
    plan.schedule(lookup_stages=lookups)
    original = lookups[-1][0]
    for query, key in product(queries, keys):
        expected = original.scale + (
            (query * key).sum(axis=-1) // original.scale
        ) * original.coefficient // original.scale
        assert tuple(expected) == scores.values

    slot = scores.slot(original)
    assert slot.elements == 3 * h
    assert (slot.scale, slot.coefficient, slot.raw_bound, slot.bits) == (
        original.scale, original.coefficient, original.raw_bound, original.bits,
    )
    assert replace(scores, values=(0,) * h).slot(original).operation_id != slot.operation_id
    rng = np.random.default_rng(13)
    prompt = tuple(rng.integers(0, 1 << 64, size=slot.shape, dtype=np.uint64) for _ in range(2))
    layout = PrefixAttentionRows(original.shape[-1])
    left, right = (scores.expand(value, layout, role) for role, value in enumerate(prompt))
    np.testing.assert_array_equal((left + right)[..., 0], (prompt[0] + prompt[1])[:, :, 0])
    expected = np.asarray(scores.values, dtype=np.uint64)[None, :, None, None] * layout.active()
    np.testing.assert_array_equal((left + right)[..., 1:], expected[..., 1:])
    assert not (left[..., 0, -1].any() or right[..., 0, -1].any())

    embeddings = plan.feedback.embeddings.copy()
    embeddings[1] = -first.input_bound
    feedback = replace(plan.feedback, embeddings=embeddings)
    assert _PublicFeedbackScores.certify(feedback) is None
    fallback = replace(plan, feedback=feedback, compact_lookups=True)
    steps = []
    fallback.schedule(lookup_stages=steps)
    assert steps[-1][0] == original
    assert isinstance(steps[-1][1], IntervalIndexedLookup)


def test_exact_32_decision_lookup_budget():
    _, baseline = _fixture(32, False)
    _, compact = _fixture(32, True)
    assert [len(stage) for stage in baseline] == [len(stage) for stage in compact]
    assert compact[0][0] == baseline[0][0]
    assert all(later[2] == original[2] for original, later in zip(baseline, compact, strict=True))
    assert sum(slot.key_bytes for stage in baseline for slot in stage) == 1_181_120
    assert sum(slot.key_bytes for stage in compact for slot in stage) == 569_764
    assert sum(slot.body_bytes for stage in compact for slot in stage) == 574_700


def test_interval_record_rejects_noncanonical_shift():
    slot = IntervalIndexedLookup("interval", (1, 1, 1, 1), 16, 64, (
        IndexedTableRow(0, tuple(range(16))),
    ))
    body = bytearray(shared_indexed._issue_shares(slot, uuid4().hex)[0].pack())
    body[0] = 16
    cursor = _Cursor(memoryview(body))
    with pytest.raises(SharedMPCError, match="admitted domain"):
        shared_indexed._IndexedShare.read(cursor.take, slot)
