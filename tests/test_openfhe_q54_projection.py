"""CPU checks for the dormant generated Q54 projection schedule."""

import re
from pathlib import Path

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_qk as qk
from examples.benchmarks import openfhe_q54_execution_error_qkv as qkv
from examples.benchmarks import openfhe_q54_execution_error_repack as repack


NATIVE = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"
HEADER = (NATIVE / "q54_projection.h").read_text()
PROVIDER = (NATIVE / "provider_probe.cpp").read_text()
HELPER = PROVIDER.split("class Q54ModeledProjection {", 1)[1].split("\n};", 1)[0]


def _rotations(text, name):
    return tuple(map(int, re.search(rf"{name}\{{([^}}]+)\}}", text)[1].split(",")))


@pytest.mark.parametrize(("role", "arguments"), [("client", 2), ("evaluator", 4)])
def test_delayed_attention_abi_refuses_without_touching_descriptors(role, arguments):
    signature = ", ".join(["int"] * arguments)
    assert re.search(
        rf'extern "C" int pllm_openfhe_probe_generated_q54_delayed_attention_{role}'
        rf'\({signature}\) noexcept \{{\s*return 1;\s*\}}',
        PROVIDER,
    )


def test_q54_projection_raw_schedule_uses_existing_stage_keys():
    qkv._check_source(PROVIDER)
    repack._check_source(PROVIDER)
    qkv._check_arm(qkv.RAW)
    dense = _rotations(HEADER, "dense_rotations")
    physical = _rotations(HEADER, "repack_rotations")
    assert dense == (qkv.RAW.baby_step, qkv.RAW.giant_step)
    assert physical == repack.ROTATIONS
    for stage, shifts in [("Qkv", dense), ("Repack", physical)]:
        assert shifts == _rotations(PROVIDER, rf"case KeyStage::{stage}: return ")
    assert "check(gamma, gamma_towers, 2, big(gamma_towers))" in HELPER
    assert HELPER.index("next = rotate(gamma,") < HELPER.index("inputs[baby] = drop(std::move(gamma)")
    assert HELPER.index("inputs[baby] = drop(std::move(gamma)") < HELPER.index("gamma = std::move(next)")
    assert HELPER.index("outputs[tile] = drop(") < HELPER.index("EvalAddInPlace(outputs[tile], plain)")
    assert PROVIDER.count("Q54ModeledProjection") == 2  # Definition and constructor.


def test_q54_repack_preserves_modeled_scale_and_drop_order():
    route_table = HEADER.split("routes{{", 1)[1].split("}};", 1)[0]
    assert re.findall(r"\{([^{}]+)\}", route_table) == [
        "0, 0, projected_towers, 1.0 / 16, true",
        "0, rows_per_lane, projected_towers, 1.0 / 16, true",
        "1, 0, projected_towers, 1.0 / 8, false",
        "1, rows_per_lane, value_mask_towers, 1.0, false",
    ]
    assert "gamma_towers = 46, dense_towers = 45, projected_towers = 44, value_mask_towers = 25" in HEADER
    assert "return {stride + source_row - destination, route.lane_offset + source_row, true};" in HEADER
    assert "const auto correction = scale(route.towers) / scale(projected_towers)" in HELPER
    assert "check(trimmed, route.towers, 1, scale(projected_towers))" in HELPER
    assert HELPER.index("auto term = multiply(input, mask") < HELPER.index("term = rotate(term,")
    assert HELPER.index("add(sum, rotate(sum, repack_rotations[3]") < HELPER.index("drop_repack(")
    assert "return drop(resident->Clone(), towers)" in HELPER

    public = qkv.parameters.public_profile()
    for towers in (46, 45, 44, 25):
        assert qkv.binary64(public.big(towers) / public.q[towers - 1][0]) == public.scale(towers - 1)
    value = repack._profile(public)
    assert value.source_scale != value.mask_scale
    assert value.correction == qkv.binary64(value.mask_scale / value.source_scale)


@pytest.mark.parametrize("rows,prefix", qkv.U.TWO_DECODE_SHAPES)
@pytest.mark.parametrize("lane", range(4))
def test_q54_projection_source_masks_cover_physical_replicas(rows, prefix, lane):
    stride, half, period, orbit = repack.STRIDE, repack.HALF, repack.PERIOD, repack.ORBIT
    shifts = _rotations(HEADER, "repack_rotations")
    rows_per_lane = repack.ROWS
    lane_offset = (lane % 2) * rows_per_lane
    slots = np.arange(orbit)
    bases = slots[(slots % period < half) & (slots % stride == 0)]
    masks = {}
    for destination in range(stride):
        row = destination % rows_per_lane
        token = (destination // rows_per_lane + row) % (stride // rows_per_lane)
        append = prefix - rows
        if lane < 2:
            if row >= rows or token > append + row:
                continue
            source_row = row
        else:
            if not append <= token < prefix:
                continue
            source_row = token - append
        masks.setdefault(stride + source_row - destination, []).append(bases + lane_offset + source_row)

    result = np.zeros(orbit, dtype=int)
    for giant in range(max(masks) // rows_per_lane, -1, -1):
        result = np.roll(result, -shifts[2])
        for baby in range(rows_per_lane):
            groups = masks.get(giant * rows_per_lane + baby)
            if groups:
                at = np.concatenate(groups)
                assert len(np.unique(at)) == len(at)
                term = np.zeros_like(result)
                term[at] = at + 1
                term = np.roll(term, -baby * shifts[1])
                assert not np.any((result != 0) & (term != 0))
                result += term
    result = np.roll(result, -shifts[0])
    if lane_offset:
        result = np.roll(result, -shifts[2])
    repeated = result + np.roll(result, -shifts[3])

    if lane == 3:
        expected = repack._expected_tags(rows, prefix, 0)
    else:
        _, first_half, _ = qk._route_inputs(rows, prefix, lane if lane < 2 else None, slots)
        expected = first_half + np.roll(first_half, -half)
    np.testing.assert_array_equal(repeated, expected)
