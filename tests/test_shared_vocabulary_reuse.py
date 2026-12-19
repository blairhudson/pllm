from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from pllm.metrics.shared_layer_probe import _oracle
from pllm.metrics.shared_vocabulary_probe import vocabulary_fixture
from pllm.metrics.shared_vocabulary_reuse_probe import run_shared_vocabulary_reuse_probe
from pllm.runtime.shared_mpc import PublicQuantizedMatrix, SharedMPCError
from pllm.runtime.shared_norm_probe import norm_oracle
from pllm.runtime.shared_vocabulary_reuse import certify_vocabulary_reuse


def _next_qkv(layer, hidden):
    normalized, _ = norm_oracle(hidden[None], layer.before_attention, True)
    matrix = layer.attention.projection
    return (normalized @ matrix.coefficients.T * matrix.row_multipliers // matrix.scale)[0]


def test_every_small_roster_history_matches_both_enclosures():
    plan, fixture_prompt = vocabulary_fixture(4, decisions=3)
    first, second = plan.layers
    embeddings = plan.vocabulary.embeddings
    steps = certify_vocabulary_reuse(first, second, embeddings, decisions=plan.decisions)
    assert steps[0] is None
    bound = first.input_bound
    edge_prompts = np.asarray(list(product((-bound, 0, bound), repeat=embeddings.shape[1])))
    prompts = np.concatenate((fixture_prompt.reshape(-1, embeddings.shape[1]), edge_prompts))
    for step in steps[1:]:
        for history in product(range(len(embeddings)), repeat=step.position):
            token = history[-1]
            for prompt in prompts:
                rows = np.concatenate((prompt[None], embeddings[list(history)]))
                output, _, _ = _oracle(first, rows[None], check_decode=False)
                hidden = output[0, -1]
                next_qkv = _next_qkv(second, hidden)
                for actual, enclosure in (
                    (hidden, step.layer_output[token]), (next_qkv, step.next_qkv[token]),
                ):
                    assert all(lo <= word <= hi for word, (lo, hi) in zip(actual, enclosure, strict=True))


def test_history_independent_layer_has_exact_residual_and_projection_tables():
    plan, prompt = vocabulary_fixture(4, decisions=4)
    first, second = plan.layers
    embeddings = plan.vocabulary.embeddings
    first = replace(first, output=PublicQuantizedMatrix.unit(np.zeros_like(first.output.coefficients)))
    steps = certify_vocabulary_reuse(first, second, embeddings, decisions=plan.decisions)
    for step in steps[1:]:
        assert step.layer_output_table is not None
        assert step.qkv_lanes == tuple(range(second.attention.projection.coefficients.shape[0]))
        for token, row in enumerate(embeddings):
            prefix = np.repeat(embeddings[None, -1:], step.position - 1, axis=1)
            hidden, _, _ = _oracle(first, np.concatenate((prompt, prefix, row[None, None]), axis=1),
                                   check_decode=False)
            np.testing.assert_array_equal(step.layer_output_table[token], hidden[0, -1])
            np.testing.assert_array_equal(step.qkv_table[token], _next_qkv(second, hidden[0, -1]))


def test_rejects_an_embedding_outside_the_public_signed_contract():
    plan, _ = vocabulary_fixture(4, decisions=3)
    embeddings = plan.vocabulary.embeddings.copy()
    embeddings[-1, 0] = plan.layers[0].input_bound + 1
    with pytest.raises(SharedMPCError, match="exact first-layer contract"):
        certify_vocabulary_reuse(*plan.layers, embeddings, decisions=3)


def test_256_vocabulary_has_counterexamples_at_every_position():
    (case,) = run_shared_vocabulary_reuse_probe(counts=(256,))["cases"]
    assert len(case["positions"]) == 16
    assert all(position["counterexample"] for position in case["positions"])
    assert not any(position["whole_layer_table_eligible"] for position in case["positions"])
    for position in case["positions"][1:]:
        coverage = position["qkv_certified_candidates_by_lane"]
        assert len(coverage) == case["qkv_width"]
        assert all(0 < count < 256 for count in coverage)
        assert not position["qkv_lanes_certified_for_all_candidates"]
