from dataclasses import replace

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import run_shared_vocabulary_cycle_probe
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mlp import (
    SharedMLPWeights,
    batched_linearized_projection,
    linearized_gate_projection,
    network_mlp_schedule,
)
from pllm.runtime.shared_mpc import PublicQuantizedMatrix, SharedMPCError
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


def test_aligned_gate_up_preserves_negative_floors_and_rejects_overflow():
    gate = PublicQuantizedMatrix(np.array([[1]]), np.array([1]), 4)
    up = PublicQuantizedMatrix(np.array([[-1]]), np.array([3]), 4)
    folded = linearized_gate_projection(gate, 88, 256)
    combined = batched_linearized_projection(folded, up, 88)
    raw = np.arange(-88, 89)[:, None]
    result = (raw @ combined.coefficients.T) * combined.row_multipliers // combined.scale
    np.testing.assert_array_equal(result, np.hstack((raw // 4 // 2, (-3 * raw) // 4)))
    with pytest.raises(SharedMPCError, match="signed truncation range"):
        batched_linearized_projection(folded, replace(up, row_multipliers=np.array([1 << 61])), 1)
    with pytest.raises(SharedMPCError, match="incompatible"):
        batched_linearized_projection(folded, replace(up, row_multipliers=np.array([1 << 62])), 1)


def test_unit_scale_up_stays_local_when_gate_is_folded():
    weights = SharedMLPWeights(np.array([[1]]), np.array([[-3]]), np.array([[1]]))
    floors, _, _ = network_mlp_schedule(
        weights, (3, 1), hidden_bound=12, scale=256, prefix="mlp",
        batch_gate_up=True, gate_fusion="linearized_projection",
    )
    assert floors == [("mlp.gate_linearized.truncate", (3, 1), 1), ("mlp.product_truncate", (3, 1), 8)]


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
    batched = width_vocabulary_plan(fused, batch_folded_gates=True)
    assert batched.graph_fingerprint() != reduced.graph_fingerprint()
    for levels, peak in ((2, 69), (3, 70)):
        quote = quote_vocabulary_graph_scale(batched, split_selector_levels=levels)
        assert max(quote["allocated"]["exchanges_by_step"][1:]) == peak


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_width16_replenished_decoder_matches_original_integer_oracle(batch):
    report = await run_shared_vocabulary_cycle_probe(
        width=16, candidates=256, decisions=3, single_opening=True, fused_decoder=True,
        compressed_moves=True, transformed_only=True, rtt_ms=1, fold_gates=True, split_selector_levels=2,
        batch_folded_gates=batch,
    )
    assert report["parity_verified"]
    assert report["arms"][0]["committed_tokens"] == 6
    assert report["arms"][0]["folded_gate_layers"] == [1]
    assert report["arms"][0]["batched_folded_gate_layers"] == ([1] if batch else [])
    assert report["arms"][0]["selector_exchanges_by_decision"] == [21, 21, 21]
