from dataclasses import replace
from decimal import Decimal, localcontext
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks.qwen_ckks_qkv import folded_projection
from pllm.runtime.ckks_diagonal_chain import _QUARTER_EXP
from pllm.runtime.ckks_normalization import _INVERSE_RMS
from pllm.runtime.rotary_coefficients import default_rotary_coefficients


@pytest.fixture(scope="module")
def control():
    staged, binding, skip = upstream.generated_control()
    return staged, binding, skip, upstream.serialize_candidate(staged, binding, skip)


def test_seed_642_refuses_out_of_range_without_retuning(control):
    report = upstream.discriminate(*control)
    assert report["tower_path"] == (54, 45, 44, (43, 24), 21, 20)
    assert report["status"] == "input-energy-refusal"
    assert report["positions"] == list(range(6))
    assert all(0.35 < lo <= hi < 0.41 for lo, hi in report["scaled_energy"])


@pytest.mark.parametrize(("word", "value"), [(0, 53), (2, 43), (3, 1), (7, 3), (8, 4)])
def test_fixed_candidate_rejects_wrong_profile_position_or_append(control, word, value):
    staged, binding, skip, wire = control
    offset = len(upstream._MANIFEST) + 2 * word + (32 if word >= 4 else 0)
    changed = wire[:offset] + pack("<H", value) + wire[offset + 2:]
    with pytest.raises(ValueError, match="profile, position, append or operand binding differs"):
        upstream.discriminate(staged, binding, skip, changed)


def test_fixed_candidate_rejects_changed_operand_and_skip(control):
    staged, binding, skip, wire = control
    with pytest.raises(ValueError, match="operand digest differs"):
        upstream.discriminate((*staged[:3], -staged[3], *staged[4:]), binding, skip, wire)
    with pytest.raises(ValueError, match="skip differs"):
        upstream.discriminate(staged, binding, -skip, wire)


def test_fixed_candidate_rejects_stale_decode_cache_prefix(control):
    staged, binding, skip, wire = control
    report = upstream.discriminate(*control)
    prefill = report["phases"][0]
    decode = len(upstream._MANIFEST) + 8 + 32 + 28 + (
        prefill["rms_bytes"] + prefill["qkv_bytes"] + prefill["attention"]["plan_bytes"] + prefill["skip_bytes"]
    )
    assert wire[decode:decode + 8] == pack("<4H", 1, 1, 5, 4)
    cache_prefix = decode + 6
    stale = wire[:cache_prefix] + pack("<H", 3) + wire[cache_prefix + 2:]
    with pytest.raises(ValueError, match="profile, position, append or operand binding differs"):
        upstream.discriminate(staged, binding, skip, stale)


def _dense_decimal(staged, skip):
    """Independent dense evaluation of the serialized scalar semantics."""
    d = lambda x: Decimal.from_float(float(x))

    def dot(left, right):
        return sum(a * b for a, b in zip(left, right, strict=True))

    def polynomial(x, coefficients):
        result = Decimal(0)
        for coefficient in reversed(coefficients):
            result = result * x + d(coefficient)
        return result

    def reciprocal(u, iterations, low, high):
        e = 1 - u
        product = 1 + e
        amplitude = (high - low) / (high + low)
        at_zero = 1.0
        for _ in range(1, iterations):
            amplitude = amplitude**2 / 2
            at_zero = at_zero**2 - amplitude
            e = e**2 - d(amplitude)
            product *= e + d(at_zero)
        amplitude = amplitude**2 / 2
        factor = at_zero**2 - amplitude
        return product, factor, amplitude / factor

    def square_normalize(values, iterations, low, high):
        inverse, factor, error = reciprocal(sum(values), iterations, low, high)
        low, high = (1 - error)**2 / 6, (1 + error)**2
        scale = d(2 / ((low + high) * factor**2))
        return [v**2 * scale * inverse**2 for v in values], low, high

    embeddings, gamma, projections, output, _, _, epsilon, theta = staged
    cos, sin = default_rotary_coefficients(np.arange(6), 64, theta)
    projected = []
    with localcontext() as ctx:
        ctx.prec = 70
        norm = []
        for row in embeddings:
            scaled = [64 * d(x) for x in row]
            x = dot(scaled, scaled) * d(1 / (0.75 * 896)) + d((epsilon * 4096 - 1.25) / 0.75)
            norm.append([v * polynomial(x, _INVERSE_RMS) * d(g) for v, g in zip(scaled, gamma, strict=True)])
        for index, (w, b) in enumerate(projections):
            if index < 2:
                w, b = folded_projection(w, b, cos[0, 0].astype(float), sin[0, 0].astype(float))
            else:
                w, b = np.broadcast_to(w, (6, *w.shape)), np.broadcast_to(b, (6, *b.shape))
            projected.append([[dot(row, map(d, coeff)) + d(bias) for coeff, bias in zip(wi, bi, strict=True)]
                              for row, wi, bi in zip(norm, w, b, strict=True)])
        q, k, v = projected
        answer = []
        for position, query in enumerate(q):
            joined = []
            count = position + 1
            for head in range(2):
                scores = [dot(query[head * 64:(head + 1) * 64], key) / 128 for key in k[:count]]
                shift = sum(scores) * d(-1 / count)
                low, high = 0.999975, 10.613 * 1.000025
                coeffs = [c * (2 / (low + high)) / count for c in _QUARTER_EXP]
                quarter = [polynomial(score + shift, coeffs) for score in scores]
                half, low, high = square_normalize(quarter, 2, low, high)
                weights, low, high = square_normalize(half, 3, low, high)
                inverse, factor, _ = reciprocal(sum(weights), 4, low, high)
                joined.extend(dot(weights, column) * d(1 / factor) * inverse
                              for column in zip(*v[:count], strict=True))
            answer.append([dot(joined, map(d, coeff)) + d(residual)
                           for coeff, residual in zip(output, skip[position], strict=True)])
    return answer


def test_separate_in_domain_dense_fixture_checks_every_replayed_coordinate(control, monkeypatch):
    # Exercise the downstream discriminator with a distinct in-domain test.
    # The seed-642 control and its low-energy refusal remain unchanged.
    staged, binding, _, _ = control
    bits = np.random.default_rng(643).integers(0, 2, (6, upstream.HIDDEN))
    embeddings = np.copysign((15 + bits) / 1024, staged[0]).astype(np.float32)
    staged = (embeddings, *staged[1:])
    binding = replace(binding, sha256=upstream.descriptor_operand_digest(staged))
    skip = embeddings[:, :128].copy()
    expected = _dense_decimal(staged, skip)
    compare = upstream._row_deficits

    def check(candidate, ideal, prefix, rows):
        lo, hi = (upstream._packed_rows(v, rows) for v in candidate)
        for lower, upper, row in zip(lo, hi, expected[prefix - rows:prefix], strict=True):
            assert all(Decimal.from_float(a) <= x <= Decimal.from_float(b)
                       for a, b, x in zip(lower, upper, row, strict=True))
        return compare(candidate, ideal, prefix, rows)

    monkeypatch.setattr(upstream, "_row_deficits", check)
    wire = upstream.serialize_candidate(staged, binding, skip)
    report = upstream.discriminate(staged, binding, skip, wire)
    assert report["status"] == "deterministic-slack"
    assert [row["position"] for row in report["rows"]] == list(range(6))
    assert all(0 <= row["l2_lower"] <= row["l2_upper"] < 0.001 and row["remaining_slack"] > 0
               for row in report["rows"])
