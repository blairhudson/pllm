from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from pllm.metrics.shared_norm_fusion_probe import _NormCall, _fixture, _measure, _schedule
from pllm.runtime.shared_indexed import IndexedLookupSchedule, IntervalIndexedLookup
from pllm.runtime.shared_mpc import SharedMPCError


def _inverse(norm, total):
    width, scale = norm.weight.size, norm.scale
    denominator = scale * (1 << (width - 1).bit_length())
    statistic = norm.epsilon + total * round(Fraction(denominator, width)) // denominator
    tangent = norm.intercept + norm.slope * statistic // scale
    return tangent * (3 * scale - statistic * (tangent**2 // scale) // scale) // (2 * scale)


@pytest.mark.parametrize("width", (3, 4))
@pytest.mark.parametrize("method", ("inverse_dense", "inverse_interval", "square_inverse_interval"))
def test_lookup_contract_covers_every_signed_input_and_raw_sum(width, method):
    call = _fixture(2, fuse_tail=False)[0][0]
    norm = replace(call.approximation, weight=call.approximation.weight[:width])
    bound, scale = call.signed_bound, norm.scale
    slots = []
    floors = norm.exact_truncation_schedule(
        (2, 3, width), bound, prefix="norm", refine_inverse=True, staircase=True,
        compact_staircase=True, lookup_method=method, lookups=slots,
    )
    inverse = slots[-1]
    assert inverse.operation_id == "norm.staircase_lookup"
    assert inverse.elements == 6
    assert (inverse.input_scale, inverse.output_scale) == (scale, scale)
    assert isinstance(inverse, IntervalIndexedLookup) == (method != "inverse_dense")
    row = inverse.rows[0]
    assert row.origin == 0
    assert row.values == tuple(_inverse(norm, total) for total in range(width * (bound**2 // scale) + 1))
    operations = [name for name, _, _ in floors]
    assert not any("staircase" in name or "mean" in name for name in operations)
    if method == "square_inverse_interval":
        square = slots[0]
        assert square.operation_id == "norm.square_lookup"
        assert square.elements == 6 * width
        assert square.rows[0].origin == -bound
        assert square.rows[0].values == tuple(x**2 // scale for x in range(-bound, bound + 1))
        assert "norm.square_truncate" not in operations
    else:
        assert len(slots) == 1 and "norm.square_truncate" in operations


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("inverse_dense", "inverse_interval", "square_inverse_interval"))
async def test_lookup_online_keeps_per_lane_and_signed_floors(method):
    call = _fixture(2, fuse_tail=False)[0][0]
    norm = call.approximation
    row = [42, -41, -57, -63]
    energy = sum(x**2 // norm.scale for x in row)
    late_floor = sum(x**2 for x in row) // norm.scale
    assert (energy, late_floor) == (39, 41)
    assert (_inverse(norm, energy), _inverse(norm, late_floor)) == (252, 251)
    counterexample = replace(call, rows=np.array([[row, [-80, 80, -80, 80], [-15, 0, 15, 0]]]))
    np.testing.assert_array_equal(counterexample.oracle[0, 0], [41, -39, -50, -63])
    wrong = [(x * 251 // 256) * int(w) // 256 for x, w in zip(row, norm.weight, strict=True)]
    assert wrong == [41, -39, -49, -62]

    odd = replace(norm, weight=np.array([-257, 255, -128], dtype=np.int64))
    signed = _NormCall("odd", odd, 80, np.array([[-80, 80, -80], [-16, 16, -23], [15, -15, 0]]), True)
    calls = ((counterexample, signed),)
    baseline = await _measure(calls)
    fused = await _measure(calls, lookup_method=method)
    assert fused["output_sha256"] == baseline["output_sha256"]
    saved = len(calls[0]) if method == "square_inverse_interval" else 0
    assert fused["dependent_duplex_exchanges"] == baseline["dependent_duplex_exchanges"] - saved
    assert fused["floor_elements"] + fused["lookup_elements"] < baseline["floor_elements"]
    assert fused["ring_opened_elements_per_party"][0] < baseline["ring_opened_elements_per_party"][0]


def test_lookup_schedule_omits_constant_inverse_and_preserves_budget():
    call = replace(_fixture(2, fuse_tail=False)[0][0], signed_bound=15)
    stages, lookup_stages = _schedule(((call,),), compact_staircase=False, lookup_method="square_inverse_interval")
    (square,) = lookup_stages[0]
    assert square.operation_id.endswith(".square_lookup")
    assert len(stages[0][1]) == 1
    schedule = IndexedLookupSchedule("a" * 64, tuple(lookup_stages))
    assert schedule.residual_budget(opened_elements=16_384, key_bytes=2 << 20, body_bytes=8 << 20) == (
        16_384 - square.elements, (2 << 20) - square.key_bytes, (8 << 20) - square.body_bytes,
    )
    with pytest.raises(SharedMPCError, match="aggregate opening"):
        schedule.residual_budget(opened_elements=square.elements, key_bytes=2 << 20, body_bytes=8 << 20)


def test_lookup_requires_exact_staircase_and_typed_schedule():
    call = _fixture(2, fuse_tail=False)[0][0]
    norm, shape = call.approximation, call.rows.shape
    args = dict(prefix="norm", refine_inverse=True, lookup_method="inverse_interval")
    with pytest.raises(SharedMPCError, match="requires an exact staircase"):
        norm.exact_truncation_schedule(shape, 80, **args)
    with pytest.raises(SharedMPCError, match="requires a typed lookup schedule"):
        norm.exact_truncation_schedule(shape, 80, staircase=True, **args)

    scaled = replace(norm, **{
        name: getattr(norm, name) * 8 for name in (
            "weight", "scale", "epsilon", "intercept", "slope", "minimum_statistic", "maximum_statistic",
        )
    })
    with pytest.raises(SharedMPCError, match="square lookup exceeds"):
        scaled.exact_truncation_schedule(
            shape, 512, prefix="norm", refine_inverse=True, staircase=True,
            lookup_method="square_inverse_interval", lookups=[],
        )
