"""Generated Python Q/RoPE numeric reference. No native BFV Q or trained inference."""

from fractions import Fraction
import math

import numpy as np
import pytest

from examples.benchmarks import qwen_bumblebee_linear as linear
from pllm.runtime.rotary_coefficients import default_rotary_coefficients
from pllm.runtime.shared_attention_bounds import common_scale_factor, common_scale_qk_bound


HEADS, DIM = 14, 64
WIDTH = HEADS * DIM
MODULUS = linear.MODULUS
TARGET, SHIFT = Fraction(1, 4096), 20


@pytest.fixture
def generated_query():
    rng = np.random.default_rng(519)
    inputs = rng.integers(-127, 128, (5, WIDTH), dtype=np.int64)
    weights = rng.integers(-7, 8, (WIDTH, WIDTH), dtype=np.int64)
    scales = np.ldexp(rng.choice([3, 5, 7], WIDTH).astype(np.float64), -10)
    activation_scales = np.ldexp(np.arange(1, 6, dtype=np.float64), -9)
    bias = np.ldexp(rng.integers(-31, 32, WIDTH).astype(np.float64), -16)
    return inputs, weights, scales, activation_scales, bias


def _plan(weights, scales, activation_scales, bias, positions):
    """Fixture admission for full-width Q; the existing generated K wrapper is narrower."""
    if (weights.shape != (WIDTH, WIDTH) or scales.shape != (WIDTH,)
            or bias.shape != (WIDTH,) or activation_scales.shape != (len(positions),)):
        raise ValueError("invalid generated Q geometry")
    if any(not np.all(np.isfinite(scale) & (scale > 0)) for scale in (scales, activation_scales)):
        raise ValueError("invalid generated Q scale")
    bias_codes = np.rint(bias / (activation_scales[:, None] * scales))
    if not np.all(np.isfinite(bias_codes) & (np.abs(bias_codes) <= MODULUS // 2)):
        raise ValueError("generated Q bias exceeds centered range")
    bias_codes = bias_codes.astype(np.int64)
    cosine, sine = default_rotary_coefficients(np.asarray(positions), DIM, linear.QWEN_THETA)
    cosine, sine = (np.tile(table[0, 0], (1, HEADS)) for table in (cosine, sine))
    rotation, weight_units, _, bits, _ = linear._fixed_point_rotation(weights, scales, cosine, sine, DIM)
    diagonal, cross, partner = rotation
    projection_bounds = 127 * np.abs(weights).sum(axis=1) + np.abs(bias_codes)
    bounds = np.abs(diagonal) * projection_bounds + np.abs(cross) * projection_bounds[:, partner]
    if np.any(2 * bounds >= MODULUS):
        raise ValueError("generated Q RoPE exceeds centered range")
    units = tuple(tuple(Fraction(float(a)) * Fraction(float(w)) for w in weight_units)
                  for a in activation_scales)
    for row in units:
        for unit in row:
            common_scale_factor(unit, TARGET, SHIFT)
    return rotation, bits, bias_codes, bounds, units


def test_generated_query_rope_role_local_integer_parity(generated_query):
    inputs, weights, scales, activation_scales, bias = generated_query
    rng = np.random.default_rng(62)
    offset = 0
    for phase, positions in linear.GENERATED_PHASES.items():
        assert (phase, positions) in (("prefill", (0, 1, 2, 3)), ("decode", (4,)))
        span = slice(offset, offset + len(positions))
        activation = activation_scales[span]
        rotation, bits, bias_codes, bounds, units = _plan(weights, scales, activation, bias, positions)
        projected = inputs[span] @ weights.T
        evaluator = rng.integers(0, MODULUS, projected.shape, dtype=np.int64)
        client = ((projected - evaluator) + bias_codes) % MODULUS
        client_rotated = linear._rotate_codes(client, *rotation)
        evaluator_rotated = linear._rotate_codes(evaluator, *rotation)
        coefficients = weights.tolist()
        for row, (position, input_codes) in enumerate(zip(positions, inputs[span].tolist(), strict=True)):
            for head in range(HEADS):
                query_lanes = []
                aligned_bounds = []
                for lane in range(DIM):
                    channel = head * DIM + lane
                    mate = head * DIM + (lane + DIM // 2) % DIM
                    angle = position / linear.QWEN_THETA ** (2 * (lane % (DIM // 2)) / DIM)
                    trig = math.cos(angle), math.sin(angle) * (-1 if lane < DIM // 2 else 1)
                    pair = channel, mate
                    paired_scale = max(float(scales[index]) for index in pair)
                    factors = [round(t * float(scales[index]) / paired_scale * (1 << bits))
                               for t, index in zip(trig, pair, strict=True)]
                    raw_unit = Fraction(float(activation[row]))
                    expected, bound = 0, 0
                    for factor, index in zip(factors, pair, strict=True):
                        bias_code = round(Fraction(float(bias[index])) / (raw_unit * Fraction(float(scales[index]))))
                        dot = sum(a * w for a, w in zip(input_codes, coefficients[index], strict=True))
                        expected += factor * (dot + bias_code)
                        bound += abs(factor) * (127 * sum(map(abs, coefficients[index])) + abs(bias_code))
                    unit = raw_unit * Fraction(paired_scale) / (1 << bits)
                    assert units[row][channel] == unit
                    assert bounds[row, channel] == bound and abs(expected) <= bound < MODULUS / 2
                    for residue, rotated in ((client, client_rotated), (evaluator, evaluator_rotated)):
                        reference = sum(f * int(residue[row, index]) for f, index in zip(factors, pair, strict=True))
                        assert rotated[row, channel] == reference % MODULUS
                    # Terminal fixture oracle only; no opened value feeds the next row.
                    opened = int(client_rotated[row, channel] + evaluator_rotated[row, channel]) % MODULUS
                    assert opened - MODULUS * (opened > MODULUS // 2) == expected
                    factor = round(unit / TARGET * (1 << SHIFT))
                    assert common_scale_factor(unit, TARGET, SHIFT) == factor
                    query_lanes.append((bound, unit))
                    aligned_bounds.append(round(Fraction(bound * factor, 1 << SHIFT)))
                code_bound, real_bound, _ = common_scale_qk_bound(
                    query_lanes, [(3, TARGET)] * DIM, target_scale=TARGET, shift=SHIFT,
                    source_modulus=MODULUS, accumulator_bits=64,
                )
                assert code_bound == 3 * sum(aligned_bounds)
                assert real_bound == code_bound * TARGET ** 2
        offset += len(positions)
    assert offset == 5


@pytest.mark.parametrize(("field", "replace", "error"), [
    ("weights", lambda a: a[:-1], "geometry"),
    ("scales", lambda a: a[:, None], "geometry"),
    ("bias", lambda a: a[:-1], "geometry"),
    ("activation", lambda a: a[:-1], "geometry"),
    ("scales", lambda a: a * 0, "scale"),
    ("scales", lambda a: a * -1, "scale"),
    ("scales", lambda a: a * np.nan, "scale"),
    ("activation", lambda a: a * np.inf, "scale"),
    ("scales", lambda a: a * (1 << 30), "common-scale ratio"),
    ("bias", lambda a: np.full_like(a, 1e6), "bias exceeds"),
    ("bias", lambda a: np.full_like(a, 32), "RoPE exceeds"),
])
def test_generated_query_admission_rejects_bad_shape_scale_and_wrap(generated_query, field, replace, error):
    _, weights, scales, activation, bias = generated_query
    values = dict(weights=weights, scales=scales, activation=activation, bias=bias)
    values[field] = replace(values[field])
    with pytest.raises(ValueError, match=error):
        _plan(values["weights"], values["scales"], values["activation"], values["bias"], tuple(range(5)))
