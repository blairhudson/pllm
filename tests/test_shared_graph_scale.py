from dataclasses import replace

import pytest

from pllm.metrics.shared_graph_scale_probe import (
    HORIZONS,
    VOCABULARIES,
    WIDTHS,
    combined_graph_scale_plan,
    graph_scale_fixture,
    graph_scale_sweep,
    public_embedding_precompute_sweep,
    vocabulary_graph_scale_fixture,
)
from pllm.runtime.shared_graph_scale import quote_binary_graph_scale, quote_vocabulary_graph_scale
from pllm.runtime.shared_width import quote_shared_width


def test_binary_split_quote_matches_existing_width_quote():
    control, _ = graph_scale_fixture(width=8, decisions=16)
    plan = combined_graph_scale_plan(control)
    existing = quote_shared_width(plan)
    quote = quote_binary_graph_scale(plan, wide_arithmetic=False, global_allocation=False)
    assert quote["status"] == existing["status"] == "quoted"
    assert quote["lookup_key_bytes"] == existing["lookup_key_bytes"]
    for actual, expected in (
        (quote["minimum_key"], existing["baseline_demand"]),
        (quote["allocated"], existing["allocated_demand"]),
    ):
        assert {name: actual["total"][name] for name in expected} == expected
        for name, total in actual["total"].items():
            assert sum(line[name] for line in actual["by_operation"].values()) == total
        assert sum(actual["exchanges_by_step"]) == actual["total"]["exchanges"]


def test_scale_matrix_preserves_refusals_and_applies_combined_transform():
    inputs = []

    def transform(plan):
        inputs.append((plan.feedback.embeddings.shape[1], plan.decisions))
        return replace(plan, compact_lookups=False)

    cases = graph_scale_sweep(transform=transform, include_integrated=True)
    assert [(r["width"], r["decisions"], r["candidates"]) for r in cases] == [
        (width, decisions, count) for width in WIDTHS for decisions in HORIZONS for count in VOCABULARIES
    ]
    assert inputs == [(w, n) for w in WIDTHS for n in HORIZONS]
    by_shape = {(r["width"], r["decisions"], r["candidates"]): r["arms"] for r in cases}
    assert by_shape[4, 16, 2]["transformed"]["lookup_key_bytes"] > by_shape[4, 16, 2]["combined"]["lookup_key_bytes"]
    width32 = by_shape[32, 16, 2]["combined"]
    assert width32["status"] == "refused"
    assert "floor_elements" in width32["binding"]
    assert by_shape[4, 32, 2]["control"]["status"] == "quoted"
    assert by_shape[4, 48, 2]["combined"]["status"] == "refused"
    assert by_shape[4, 48, 2]["integrated"]["status"] == "quoted"
    assert by_shape[4, 48, 2]["integrated"]["allocated"]["total"]["floor_elements"] == 16_141
    assert by_shape[32, 16, 2]["integrated"]["binding"] == ["norm_lookup_domain"]
    assert "radix_opening_slots" in by_shape[32, 48, 256]["radix_fss"]["binding"]


def test_transform_rejects_a_changed_horizon():
    with pytest.raises(ValueError, match="changed decisions"):
        graph_scale_sweep(transform=lambda plan: replace(plan, decisions=2))


def test_serial_vocabulary_quote_separates_radix_comparison_and_record_products():
    plan, _ = vocabulary_graph_scale_fixture(width=32, decisions=2, candidates=256)
    quotes = {
        name: quote_vocabulary_graph_scale(replace(plan, vocabulary=replace(plan.vocabulary, algorithm=name)))
        for name in ("tree", "radix_fss")
    }
    assert all(quote["status"] == "quoted" for quote in quotes.values())
    assert quotes["radix_fss"]["ledger"]["total"]["exchanges"] < quotes["tree"]["ledger"]["total"]["exchanges"]
    for quote in quotes.values():
        ops = quote["ledger"]["by_operation"]
        assert sum(x["floor_elements"] for name, x in ops.items() if name.startswith("vocabulary.")) == 2 * 255
        assert ops["vocabulary.0.compare"]["key_bytes"] > 0
        assert ops["vocabulary.0.move"]["ring_words"] == 2 * 2 * 128
        assert ops["vocabulary.0.move"]["floor_elements"] == 0


def test_public_score_precompute_requires_equal_values_over_every_candidate_pair():
    results = {(r["width"], r["candidates"]): r for r in public_embedding_precompute_sweep()}
    assert len(results) == len(WIDTHS) * len(VOCABULARIES)
    assert results[4, 2]["runtime_binary_score_shortcut"]
    assert not results[32, 2]["runtime_binary_score_shortcut"]
    assert all(not results[w, count]["all_scores_constant_per_head"]
               for w in WIDTHS for count in VOCABULARIES[1:])
    assert results[32, 256]["int64_full_score_table_bytes"] == 2 * 256**2 * 8
