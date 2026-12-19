from dataclasses import replace

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import run_shared_vocabulary_cycle_probe
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mlp import linearized_gate_projection
from pllm.runtime.shared_mpc import PublicQuantizedMatrix
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan


def test_linearized_gate_projection_uses_exact_signed_floor_and_rejects_boundary():
    gate = PublicQuantizedMatrix(np.array([[1]], dtype=np.int8), np.array([1]), 4)
    scale = 256
    folded = linearized_gate_projection(gate, 88, scale)
    assert folded is not None and folded.scale == 8
    for raw in range(-88, 89):
        word = raw // gate.scale
        assert raw // folded.scale == word * (2 * scale + word) // (4 * scale)
    assert linearized_gate_projection(gate, 89, scale) is None
    word = -89 // gate.scale
    assert word // 2 != word * (2 * scale + word) // (4 * scale)


def test_width16_vocabulary_reduces_full_head_material_under_original_limits():
    original, _ = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=256, single_opening=True)
    fused = replace(fused_vocabulary_plan(original), precompute_embeddings=True)
    reduced = width_vocabulary_plan(fused)
    assert reduced.decisions == fused.decisions
    assert reduced.vocabulary is fused.vocabulary
    np.testing.assert_array_equal(reduced.head_weight, original.head_weight)
    assert tuple(layer.gate_fusion for layer in reduced.layers) == ("projection_product", "linearized_projection")
    assert reduced.graph_fingerprint() != fused.graph_fingerprint()
    fused_quote, reduced_quote = map(quote_vocabulary_graph_scale, (fused, reduced))
    assert fused_quote["limits"] == reduced_quote["limits"]
    assert reduced_quote["minimum_key"]["total"]["key_bytes"] < fused_quote["minimum_key"]["total"]["key_bytes"]


@pytest.mark.asyncio
async def test_width16_replenished_decoder_matches_original_integer_oracle():
    report = await run_shared_vocabulary_cycle_probe(
        width=16, candidates=256, decisions=3, single_opening=True, fused_decoder=True,
        compressed_moves=True, transformed_only=True, rtt_ms=1, fold_gates=True, split_selector_levels=2,
    )
    assert report["parity_verified"]
    assert report["arms"][0]["committed_tokens"] == 6
    assert report["arms"][0]["folded_gate_layers"] == [1]
    assert report["arms"][0]["selector_exchanges_by_decision"] == [21, 21, 21]
