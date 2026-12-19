from dataclasses import replace
from math import prod

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_context_probe import reuse_prefix_attention
from pllm.metrics.shared_cycle_probe import _measure_cycles
from pllm.metrics.shared_graph_scale_probe import (
    combined_graph_scale_plan,
    graph_scale_fixture,
    integrated_graph_scale_plan,
)
from pllm.metrics.shared_layer_probe import _oracle
from pllm.metrics.shared_sustained_probe import sustained_fixture, sustained_oracle
from pllm.metrics.shared_width_admission_probe import _width_arm
from pllm.runtime.shared_graph_scale import quote_binary_graph_scale
from pllm.runtime.shared_mpc import PublicQuantizedMatrix, SharedMPCError
from pllm.runtime.shared_norm_probe import norm_oracle
from pllm.runtime.shared_qkv_projection import CompactQKV


def _mixed_plan(decisions, *, compact, score_encoding="packed_feedback"):
    plan, prompt = sustained_fixture(decisions=decisions, score_method="fusion", reciprocal_method="indexed")
    plan = reuse_prefix_attention(plan)
    layers = []
    for index, layer in enumerate(plan.feedback.layers):
        attention = replace(layer.attention, compact_qkv=compact)
        if index == 1:
            attention = replace(attention, score_fusion_encoding=score_encoding, probability_method="indexed_vector")
        layers.append(replace(
            layer, attention=attention, fuse_norm_tail=True,
            norm_lookup="square_inverse_interval", gate_fusion="projection_vector",
        ))
    return replace(
        plan, feedback=replace(plan.feedback, layers=tuple(layers)),
        compact_lookups=True, precompute_embeddings=True, aggregate_equal_scores=True, prune_certified_qk=True,
    ), prompt


def _qkv_elements(plan):
    return sum(prod(shape) for floors, _ in plan.schedule(lookup_stages=[])
               for name, shape, _ in floors if ".qkv." in name)


def _compact_qkv(plan):
    layers = tuple(replace(layer, attention=replace(layer.attention, compact_qkv=True))
                   for layer in plan.feedback.layers)
    return replace(plan, feedback=replace(plan.feedback, layers=layers))


def test_public_forms_reduce_duplicate_and_divisible_rows():
    matrix = PublicQuantizedMatrix(
        np.array([[1, -1], [2, -2], [2, -4], [3, -1], [0, 0]]), np.array([2, 1, 2, 4, 1]), 4,
    )
    plan = CompactQKV.compile(matrix, (1, 1), "attention.1")
    assert plan.opened == (0,)
    assert plan.destinations == (0, 1)
    assert plan.sources == (0, 0)
    assert plan.exact_lanes == (2, 3, 4)
    np.testing.assert_array_equal(plan.exact_matrix.coefficients, [[1, -2], [3, -1], [0, 0]])
    np.testing.assert_array_equal(plan.exact_matrix.row_multipliers, [1, 1, 1])
    distinct = PublicQuantizedMatrix(np.eye(2, dtype=np.int64), np.ones(2, dtype=np.int64), 4)
    assert CompactQKV.compile(distinct, (1, 1), "attention.1") is None


def test_candidates_fit_mixed64_budget_with_original_input_contract():
    stock, _ = _mixed_plan(64, compact=False)
    compact, _ = _mixed_plan(64, compact=True)
    assert (_qkv_elements(stock), _qkv_elements(compact)) == (792, 306)
    initial = quote_binary_graph_scale(stock)
    reduced = quote_binary_graph_scale(compact)
    assert initial["minimum_key"]["total"]["floor_elements"] == 16_509
    assert reduced["minimum_key"]["total"]["floor_elements"] == 16_023
    assert reduced["binding"] == ["key_bytes"]
    assert reduced["limits"] == initial["limits"]
    boolean, _ = _mixed_plan(64, compact=False, score_encoding="boolean_feedback")
    assert quote_binary_graph_scale(boolean)["binding"] == ["floor_elements"]
    assert quote_binary_graph_scale(_compact_qkv(boolean))["status"] == "quoted"
    ungrouped = replace(compact, aggregate_equal_scores=False)
    assert ungrouped._candidate_qkv == ()
    assert _qkv_elements(ungrouped) == _qkv_elements(stock)


def test_certified_candidate_values_match_independent_arbitrary_histories():
    plan, prompt = _mixed_plan(64, compact=True)
    first, second = plan.feedback.layers
    embeddings = plan.feedback.embeddings
    rng = np.random.default_rng(516)
    bound = first.input_bound
    all_prompts = [prompt, np.full_like(prompt, -bound), np.full_like(prompt, bound)]
    all_prompts.extend(rng.integers(-bound, bound + 1, size=prompt.shape) for _ in range(4))
    query_end = second.attention.query_heads * second.attention.width
    for stop in (4, 6, 8, 16, 32, 64):
        constants = plan._candidate_qkv[stop // 2 - 1]
        assert constants is not None
        histories = [np.zeros(stop - 2, dtype=int), np.ones(stop - 2, dtype=int)]
        histories.extend(rng.integers(0, 2, size=stop - 2) for _ in range(3))
        for initial in all_prompts:
            for history in histories:
                for candidate, certified in enumerate(constants):
                    rows = np.concatenate((initial, embeddings[None, [*history, candidate]]), axis=1)
                    hidden, _, _ = _oracle(first, rows, check_decode=False)
                    normalized, _ = norm_oracle(hidden[0], second.before_attention, True)
                    matrix = second.attention.projection
                    qkv = normalized[-1] @ matrix.coefficients.T * matrix.row_multipliers // matrix.scale
                    assert any(word is not None for word in certified[query_end:])
                    assert all(actual == word for actual, word in zip(qkv, certified, strict=True) if word is not None)


def test_layer_tables_require_both_visible_lengths_and_both_private_choices():
    stock, prompt = _mixed_plan(64, compact=True)
    plan = replace(stock, precompute_layer=True)
    first, second = plan.feedback.layers
    embeddings = plan.feedback.embeddings
    # At ten the candidate outputs are fixed but the shorter common row
    # remains unresolved. Its attention must still run.
    assert all(table is None for table in plan._layer_tables[:5])
    assert all(table is not None for table in plan._layer_tables[5:])
    assert quote_binary_graph_scale(plan)["minimum_key"]["total"]["floor_elements"] == 11_433
    with pytest.raises(SharedMPCError, match="layer precomputation"):
        replace(plan, aggregate_equal_scores=False)
    rng = np.random.default_rng(147)
    for stop in (12, 24, 64):
        table = plan._layer_table(stop - 2)
        for length in (stop - 1, stop):
            for choice in (0, 1):
                for initial in (prompt, np.full_like(prompt, first.input_bound), np.full_like(prompt, -first.input_bound)):
                    history = rng.integers(0, 2, size=length - 2)
                    rows = np.concatenate((initial, embeddings[None, [*history, choice]]), axis=1)
                    hidden, _, _ = _oracle(first, rows, check_decode=False)
                    np.testing.assert_array_equal(hidden[0, -1], table.embeddings[choice])
                    normalized, _ = norm_oracle(hidden[0], second.before_attention, True)
                    matrix = second.attention.projection
                    qkv = normalized[-1] @ matrix.coefficients.T * matrix.row_multipliers // matrix.scale
                    np.testing.assert_array_equal(qkv, table.qkv[choice])


@pytest.mark.asyncio
async def test_precomputed_layer_preserves_full_kv_across_exact_to_table_transition():
    stock, prompt = _mixed_plan(14, compact=False)
    plan = replace(_compact_qkv(stock), precompute_layer=True)
    reference = sustained_oracle(stock, prompt)
    result = await _measure_cycles(LinkConditions(), plan, prompt, reference, "global_floor_target", 0, 1)
    assert result["status"] == "measured"
    execution = result["cycles"][0]["execution"]
    assert execution["steps"][-1]["kv_words"] == sum(tensor.size for tensor in reference[-1][1])
    assert execution["depleted_entries_by_party"] == [0, 0]
    assert execution["peers_closed"]


@pytest.mark.asyncio
async def test_compact_prefix_executes_and_retires_with_exact_token_and_kv_parity():
    stock, prompt = _mixed_plan(6, compact=False)
    compact, _ = _mixed_plan(6, compact=True)
    for initial in (prompt, np.array([[[-15, 15, -15, 15]]], dtype=np.int64)):
        expected = sustained_oracle(stock, initial)
        result = await _measure_cycles(LinkConditions(), compact, initial, expected, "global_full_wide_fused", 0, 1)
        assert result["status"] == "measured"
        execution = result["cycles"][0]["execution"]
        assert execution["depleted_entries_by_party"] == [0, 0]
        assert execution["peers_closed"]


@pytest.mark.asyncio
async def test_width32_periodicity_halves_qkv_floors_and_retains_full_width_kv():
    stock, prompt = graph_scale_fixture(width=32, decisions=4)
    base = integrated_graph_scale_plan(combined_graph_scale_plan(stock))
    independent = _width_arm(base, "projection_vector")
    assert _qkv_elements(_compact_qkv(independent)) == _qkv_elements(independent) == 576

    periodic = _width_arm(base, "periodic_projection_vector")
    compact = _compact_qkv(periodic)
    assert (_qkv_elements(periodic), _qkv_elements(compact)) == (576, 288)
    invalid = prompt.copy()
    invalid[..., -1] = invalid[..., -1] - 1
    with pytest.raises(SharedMPCError, match="requires repeated lanes"):
        compact.encode_prompt(invalid)

    reference = sustained_oracle(stock, prompt)
    result = await _measure_cycles(LinkConditions(), compact, prompt, reference, "global_full_wide_fused", 0, 1)
    assert result["status"] == "measured"
    execution = result["cycles"][0]["execution"]
    assert execution["steps"][-1]["kv_words"] == sum(tensor.size for tensor in reference[-1][1])
    assert execution["depleted_entries_by_party"] == [0, 0]
    assert execution["peers_closed"]
