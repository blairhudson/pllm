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
from pllm.metrics.shared_width_admission_probe import run_shared_width_admission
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


@pytest.mark.parametrize("bound, uses_mean", ((16, False), (92, True)))
def test_auto_norm_lookup_matches_explicit_indexing(bound, uses_mean):
    norm = graph_scale_fixture(width=32, decisions=2)[0].feedback.layers[1].before_attention
    auto, explicit = [], []
    args = dict(prefix="norm", refine_inverse=True, staircase=True)
    expected_method = "inverse_mean_interval" if uses_mean else "inverse_interval"
    auto_floors = norm.exact_truncation_schedule(
        (1, 3, 32), bound, **args, lookup_method="inverse_auto_interval", lookups=auto,
    )
    explicit_floors = norm.exact_truncation_schedule(
        (1, 3, 32), bound, **args, lookup_method=expected_method, lookups=explicit,
    )
    assert auto_floors == explicit_floors
    assert [slot.fingerprint for slot in auto] == [slot.fingerprint for slot in explicit]
    assert any(name.endswith("staircase_mean_truncate") for name, _, _ in auto_floors) is uses_mean


def test_periodic_prompt_and_public_projections_are_certified_before_sharing():
    base, prompt = graph_scale_fixture(width=32, decisions=16)
    periodic = replace(base, lane_repeats=2)
    encoded = periodic.encode_prompt(prompt)
    assert encoded.shape == (1, 1, 16)
    assert not np.shares_memory(encoded, prompt)
    np.testing.assert_array_equal(np.tile(encoded, (1, 1, 2)), prompt)

    nonperiodic = prompt.copy()
    nonperiodic[0, 0, -1] += 1
    with pytest.raises(SharedMPCError, match="repeated lanes"):
        periodic.encode_prompt(nonperiodic)
    with pytest.raises(SharedMPCError, match="signed bound"):
        periodic.encode_prompt(np.full_like(prompt, base.feedback.layers[0].input_bound + 1))
    with pytest.raises(SharedMPCError, match="positive power of two"):
        replace(base, lane_repeats=3)

    first, second = base.feedback.layers
    coefficients = second.output.coefficients.copy()
    coefficients[-1, 0] += 1
    altered = replace(second, output=replace(second.output, coefficients=coefficients))
    with pytest.raises(SharedMPCError, match="repeated lanes"):
        replace(base, feedback=replace(base.feedback, layers=(first, altered)), lane_repeats=2)
    with pytest.raises(ValueError, match="WRITEABLE"):
        periodic.feedback.layers[1].output.coefficients.setflags(write=True)


def test_periodic_mlp_matches_full_signed_integer_oracle():
    base, _ = graph_scale_fixture(width=32, decisions=2)
    periodic = replace(base, lane_repeats=2)
    for layer, compact in zip(base.feedback.layers, periodic._periodic_layers, strict=True):
        bound = layer.before_mlp.staircase_output_bound(layer.bounds[2], compact_staircase=True)
        representatives = np.random.default_rng(12).integers(-bound, bound + 1, (1, 16, 16))
        representatives[0, 0, :4] = [-bound, -1, 1, bound]
        full = integer_mlp_oracle(np.tile(representatives, (1, 1, 2)), layer.mlp, layer.attention.scale)
        reduced = integer_mlp_oracle(representatives, compact.mlp, layer.attention.scale)
        np.testing.assert_array_equal(np.tile(reduced, (1, 1, 2)), full)


@pytest.mark.asyncio
async def test_periodic_width32_16_passes_unchanged_opening_key_body_and_work_limits():
    result = await run_shared_width_admission(horizons=(16,), arms=(
        "projection_vector", "periodic_projection_interval", "periodic_projection_vector",
    ))
    (case,) = result["cases"]
    control = case["arms"]["projection_vector"]
    assert control["quote"]["binding"] == ["floor_elements"]
    assert control["quote"]["minimum_key"]["total"]["floor_elements"] == 20_062
    assert control["aggregate_lookup_hmac_bound"] > control["aggregate_lookup_hmac_limit"]
    for name in ("periodic_projection_interval", "periodic_projection_vector"):
        arm = case["arms"][name]
        assert arm["quote"]["status"] == "quoted"
        assert arm["prompt_share_width"] == 16
        assert arm["aggregate_lookup_hmac_bound"] <= 8_000_000
        for metric, limit in arm["quote"]["limits"].items():
            assert arm["quote"]["allocated"]["total"][metric] <= limit
