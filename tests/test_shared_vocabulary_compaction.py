from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from pllm.metrics.shared_vocabulary_probe import _feedback_oracle, vocabulary_fixture
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_vocabulary_compaction import (
    VocabularyCompaction,
    VocabularyRowCertificate,
    compile_vocabulary_compaction,
)
from pllm.runtime.shared_vocabulary_transform import compact_vocabulary_plan


def test_compaction_keeps_first_row_on_boundary_ties_and_zero_input():
    head = np.array([
        [0, 0], [0, 2], [-2, 2], [2, 2], [-2, -2], [2, -2], [0, -2], [0, 0],
    ], dtype=np.int8)
    compact = compile_vocabulary_compaction(head)
    # Row 1 comes before both endpoints of its exposed edge, so it wins (0, 1).
    # Row 6 comes after both endpoints of its edge and can never win.
    assert compact.retained_ids == (0, 1, 2, 3, 4, 5)
    assert compact.padded_ids == (0, 1, 2, 3, 4, 5, 5, 5)
    hidden = np.array(tuple(product(range(-8, 9), repeat=2)), dtype=np.int64)
    scores = hidden @ head.T
    ids = np.array(compact.padded_ids)
    np.testing.assert_array_equal(ids[scores[:, ids].argmax(axis=1)], scores.argmax(axis=1))


def test_compaction_certifies_rational_support_in_a_degenerate_head():
    head = np.array([[0, 5], [1, 5], [3, 5], [3, 5], [2, 5]], dtype=np.int64)
    compact = compile_vocabulary_compaction(head)
    assert compact.retained_ids == (0, 2)
    assert compact.padded_ids == (0, 2, 2, 2)
    assert compact.certificates[0].row_id == 1
    assert dict(compact.certificates[0].support) == {0: 2, 2: 1}


def test_verifier_uses_integer_arithmetic_without_machine_overflow():
    minimum = -(1 << 63)
    head = np.array([[0], [minimum]], dtype=np.int64)
    forged = VocabularyCompaction(2, (0,), (VocabularyRowCertificate(1, ((0, 2),)),))
    with pytest.raises(SharedMPCError, match="certificate"):
        forged.verify(head)
    valid = VocabularyCompaction(3, (0, 2), (VocabularyRowCertificate(1, ((0, 1), (2, 1))),))
    valid.verify(np.array([[minimum], [-1], [-minimum - 2]], dtype=np.int64))


def test_verifier_requires_exhaustive_coverage_and_earlier_positive_support():
    head = np.array([[0, 0], [0, 2], [-1, 2], [1, 2]], dtype=np.int8)
    forged = VocabularyCompaction(4, (0, 2, 3), (VocabularyRowCertificate(1, ((2, 1), (3, 1))),))
    with pytest.raises(SharedMPCError, match="certificate"):
        forged.verify(head)
    with pytest.raises(SharedMPCError, match="lacks certificates"):
        replace(forged, certificates=()).verify(head)
    with pytest.raises(SharedMPCError, match="mapping"):
        replace(forged, retained_ids=(1, 2, 3)).verify(head)


def test_untrusted_numerical_proposal_cannot_prune_without_exact_support(monkeypatch):
    monkeypatch.setattr(
        "pllm.runtime.shared_vocabulary_compaction._propose_support", lambda *_: (0, 1),
    )
    head = np.array([[0, 0], [0, 2], [2, 0]], dtype=np.int8)
    assert compile_vocabulary_compaction(head).retained_ids == (0, 1, 2)


def test_compact_fixture_keeps_original_tokens_embeddings_and_projected_rows():
    plan, prompt = vocabulary_fixture(256, decisions=3, single_opening=True)
    plan = replace(plan, precompute_embeddings=True)
    compact, certificate = compact_vocabulary_plan(plan)
    assert certificate.original_count == 256
    assert compact.vocabulary.candidates == 128
    assert compact.vocabulary.original_count == 256
    assert compact.vocabulary.original_ids == certificate.padded_ids
    ids = np.array(certificate.padded_ids)
    np.testing.assert_array_equal(compact.head_weight, plan.head_weight[ids])
    np.testing.assert_array_equal(compact.vocabulary.embeddings, plan.vocabulary.embeddings[ids])
    np.testing.assert_array_equal(
        compact._selector(1).projected_embeddings, plan._selector(1).projected_embeddings[ids],
    )
    assert compact.graph() != plan.graph()
    for expected, actual in zip(
        _feedback_oracle(plan, prompt), _feedback_oracle(compact, prompt), strict=True,
    ):
        assert actual[0] == expected[0]
        np.testing.assert_array_equal(actual[1], expected[1])
        for expected_state, actual_state in zip(expected[2], actual[2], strict=True):
            np.testing.assert_array_equal(actual_state, expected_state)
