from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from pllm.metrics.shared_gate_fusion_probe import _measure as measure_mlp
from pllm.metrics.shared_gate_fusion_probe import integer_mlp_oracle
from pllm.metrics.shared_graph_scale_probe import graph_scale_fixture
from pllm.metrics.shared_norm_fusion_probe import _NormCall
from pllm.metrics.shared_norm_fusion_probe import _measure as measure_norm
from pllm.metrics.shared_sustained_probe import sustained_fixture
from pllm.runtime.shared_indexed import IntervalIndexedLookup
from pllm.runtime.shared_mlp import SharedMLPWeights, network_mlp_schedule
from pllm.runtime.shared_mpc import PublicQuantizedMatrix, SharedMPCError
from pllm.runtime.shared_projection_reuse import GateProjectionReuse


@pytest.mark.parametrize("width", (3, 32))
def test_norm_mean_lookup_matches_original_floors_over_all_raw_sums(width):
    layer = graph_scale_fixture(width=32, decisions=2)[0].feedback.layers[1]
    norm = replace(layer.before_attention, weight=layer.before_attention.weight[:width])
    bound = layer.input_bound
    lookups = []
    floors = norm.exact_truncation_schedule(
        (1, 3, width), bound, prefix="norm", refine_inverse=True, staircase=True,
        lookup_method="inverse_mean_interval", lookups=lookups,
    )
    (slot,) = lookups
    assert isinstance(slot, IntervalIndexedLookup)
    assert [bits for name, _, bits in floors if name == "norm.staircase_mean_truncate"] == (
        [10] if width == 3 else [5]
    )
    mean_scale = norm.scale << (width - 1).bit_length()
    coefficient = round(Fraction(mean_scale, width))
    row = slot.rows[0]
    assert row.origin == 0
    for total in range(width * (bound**2 // norm.scale) + 1):
        index = total * coefficient // mean_scale
        statistic = norm.epsilon + index
        inv = norm.intercept + statistic * norm.slope // norm.scale
        refined = inv * (3 * norm.scale - statistic * (inv**2 // norm.scale) // norm.scale) // (2 * norm.scale)
        assert row.values[index] == refined
    if width == 32:
        with pytest.raises(SharedMPCError, match="staircase sum exceeds|indexed lookup row"):
            norm.exact_truncation_schedule(
                (1, 3, width), 92, prefix="norm", refine_inverse=True, staircase=True,
                lookup_method="inverse_interval", lookups=[],
            )


@pytest.mark.asyncio
async def test_width32_norm_lookup_matches_independent_oracle_and_exact_compact_staircase():
    layer = graph_scale_fixture(width=32, decisions=2)[0].feedback.layers[1]
    norm, bound = layer.before_attention, layer.input_bound
    rows = np.random.default_rng(26).integers(-bound, bound + 1, (1, 3, 32))
    rows[0, 0] = np.tile([-bound, bound], 16)
    calls = ((_NormCall("wide", norm, bound, rows, False),),)
    control = await measure_norm(calls, compact_staircase=True)
    reduced = await measure_norm(calls, lookup_method="inverse_mean_interval")
    assert reduced["output_sha256"] == control["output_sha256"]
    assert reduced["floor_elements"] + reduced["lookup_elements"] < control["floor_elements"]


def test_projection_reuse_covers_negative_floors_and_binds_lane_mapping():
    gate = PublicQuantizedMatrix(np.array([[1, -2], [0, -3]]), np.array([3, 1]), 8)
    up = PublicQuantizedMatrix(np.array([[0, -1], [1, -2]]), np.array([3, 6]), 4)
    args = dict(hidden_bound=9, scale=16, prefix="mlp")
    single = GateProjectionReuse.compile(gate, up, (1, 2), **args)
    vector = GateProjectionReuse.compile(gate, up, (1, 2), vector=True, **args)
    assert vector.raw_matrix is not None and vector.up_lanes == single.up_lanes == (1, 0)
    for x in range(-9, 10):
        for y in range(-9, 10):
            for i, (raw, g, u) in enumerate(zip(
                (x - 2 * y, -y), (3 * (x - 2 * y) // 8, -3 * y // 8),
                (6 * (x - 2 * y) // 4, -3 * y // 4), strict=True,
            )):
                expected = g * (g + 32) // 64
                single_row, vector_row = single.slot.rows[i], vector.slot.rows[i]
                assert single_row.values[u - single_row.origin] == expected
                assert vector_row.values[raw - vector_row.origin] == expected
                assert vector.slot.additional_columns[0][i].values[raw - vector_row.origin] == u
    reordered = PublicQuantizedMatrix(up.coefficients[::-1], up.row_multipliers[::-1], up.scale)
    other = GateProjectionReuse.compile(gate, reordered, (1, 2), **args)
    assert other.slot.rows == single.slot.rows
    assert other.slot.fingerprint != single.slot.fingerprint
    wrong = PublicQuantizedMatrix(-up.coefficients, up.row_multipliers, up.scale)
    with pytest.raises(SharedMPCError, match="matching dyadic up row"):
        GateProjectionReuse.compile(gate, wrong, (1, 2), **args)


@pytest.mark.asyncio
async def test_projection_reuse_consumes_admitted_material_and_preserves_mlp_oracle():
    plan, _ = sustained_fixture(decisions=2)
    layer = plan.feedback.layers[0]
    gate = np.concatenate((np.eye(4, dtype=np.int8), np.array([[-1, 0, 0, 0], [0, -1, 0, 0]], dtype=np.int8)))
    layer = replace(layer, mlp=SharedMLPWeights(
        gate, 4 * np.roll(gate, 1, axis=0), layer.mlp.down, gate_scale=16, up_scale=16, down_scale=128,
    ))
    rows = np.array([[[-263, 263, 7, -7], [8, -8, 15, -15], [0, -1, -17, 31]]])
    expected = [[integer_mlp_oracle(rows, layer.mlp, layer.attention.scale)]]
    arms = [await measure_mlp((layer,), [(rows,)], expected, method)
            for method in ("interval", "projection_interval", "projection_vector")]
    assert len({arm["outputs_sha256"] for arm in arms}) == 1
    assert [arm["floor_and_lookup_elements"] for arm in arms] == [84, 66, 48]


def test_width32_vector_uses_bounded_public_fallback():
    layers = graph_scale_fixture(width=32, decisions=16)[0].feedback.layers
    for layer, fused in zip(layers, (True, False), strict=True):
        bound = layer.before_mlp.staircase_output_bound(layer.bounds[2], compact_staircase=True)
        floors, _, slot = network_mlp_schedule(
            layer.mlp, (1, 3, 32), hidden_bound=bound, scale=layer.attention.scale,
            prefix="mlp", gate_fusion="projection_vector",
        )
        assert bool(slot.additional_columns) is fused
        assert ("mlp.up_quantize.truncate" not in {name for name, _, _ in floors}) is fused
