from dataclasses import replace
from decimal import Decimal, localcontext
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks.qwen_ckks_qkv import folded_projection, projection_table
from pllm.runtime.ckks_diagonal_chain import _QUARTER_EXP
from pllm.runtime.ckks_normalization import _INVERSE_RMS
from pllm.runtime.rotary_coefficients import default_rotary_coefficients


@pytest.fixture(scope="module")
def control():
    staged, binding, skip = upstream.generated_control()
    return staged, binding, skip, upstream.serialize_candidate(staged, binding, skip)


@pytest.fixture(scope="module")
def in_domain(control):
    # Separate fixture; seed 642 remains unchanged and below the energy floor.
    staged, binding, _, _ = control
    bits = np.random.default_rng(643).integers(0, 2, (6, upstream.HIDDEN))
    embeddings = np.copysign((15 + bits) / 1024, staged[0]).astype(np.float32)
    staged = (embeddings, *staged[1:])
    return staged, replace(binding, sha256=upstream.descriptor_operand_digest(staged)), embeddings[:, :128].copy()


def test_seed_642_refuses_out_of_range_without_retuning(control):
    report = upstream.discriminate(*control)
    assert report["tower_path"] == (54, 45, 44, (43, 24), 21, 20)
    assert report["status"] == "input-energy-refusal"
    assert report["positions"] == list(range(6))
    assert all(0.35 < lo <= hi < 0.41 for lo, hi in report["scaled_energy"])
    assert report["sha256"] == "4339188984c3c3d67c1bad3590cef1513e70652fb7fc2fee8238b205286d4794"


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


@pytest.mark.parametrize("opcode", [2, 3, 6])
def test_packed_wire_domains_are_inclusive_and_finite(opcode):
    count = 1 if opcode == 2 else upstream.SLOTS

    def wire(value):
        return pack("<4H", 1, opcode, 0, 0) + np.full(count, value, dtype="<f8").tobytes()

    for value in (-2, 2):
        upstream._audit_packed_wire(wire(value), "Q54 packed")
    for value in (np.nextafter(-2., -np.inf), np.nextafter(2., np.inf), np.inf, np.nan):
        with pytest.raises(ValueError, match="Q54 packed coefficient outside profile"):
            upstream._audit_packed_wire(wire(value), "Q54 packed")


@pytest.mark.parametrize(("index", "bound", "label"), [(0, 2, "QKV"), (-1, 256, "QKV bias")])
def test_qkv_wire_domains_are_inclusive_and_finite(index, bound, label):
    values = np.zeros(2 * upstream.TILE_WIDTH**2 + 2 * upstream.SLOTS, dtype="<f8")
    for value in (-bound, bound):
        values[index] = value
        upstream._audit_qkv_wire(values.tobytes(), 1)
    for value in (np.nextafter(-float(bound), -np.inf), np.nextafter(float(bound), np.inf), -np.inf, np.nan):
        values[index] = value
        with pytest.raises(ValueError, match=f"Q54 {label} coefficient outside profile"):
            upstream._audit_qkv_wire(values.tobytes(), 1)


@pytest.mark.parametrize(("bound", "label"), [(2, "QKV"), (256, "QKV bias")])
def test_qkv_rejects_post_fold_domain_overflow(in_domain, bound, label):
    staged, binding, skip = in_domain
    q, k, v = staged[2]
    weights, bias = (value.copy() for value in q)
    operand = weights[:, 0] if bound == 2 else bias
    # Position zero is identity; position one folds these individually
    # admissible source values into bound * (cos(1) + sin(1)).
    operand[0], operand[32] = bound, -bound
    staged = (*staged[:2], ((weights, bias), k, v), *staged[3:])
    binding = replace(binding, sha256=upstream.descriptor_operand_digest(staged))
    with pytest.raises(ValueError, match=f"Q54 {label} coefficient outside profile"):
        upstream.serialize_candidate(staged, binding, skip)


@pytest.mark.parametrize(("bound", "label"), [(2, "QKV"), (256, "QKV bias")])
def test_qkv_post_fold_audit_preserves_binary64_boundary(in_domain, bound, label):
    staged, _, _ = in_domain
    q, k, v = staged[2]
    weights, bias = (np.zeros_like(value) for value in q)
    operand = weights[:, 0] if bound == 2 else bias
    c, s = default_rotary_coefficients(np.arange(6), upstream.FEATURES, upstream.THETA)
    c, s = (value[0, 0, 1:2].astype(np.float64) for value in (c, s))
    operand[0] = bound * 0.75
    partner = (bound - c[0, 0] * float(operand[0])) / s[0, 0]
    operand[32] = -np.nextafter(np.float32(partner), np.float32(np.inf))
    folded = c[0, 0] * float(operand[0]) - s[0, 0] * float(operand[32])
    assert folded > bound and np.float32(folded) == bound
    table = projection_table(((weights, bias), k, v), c, s, attention_layout=True)
    with pytest.raises(ValueError, match=f"Q54 {label} coefficient outside profile"):
        upstream._audit_qkv_wire(table, 1)


def test_rebound_in_domain_o_accepts_boundary_and_refuses_next_float32(in_domain, monkeypatch):
    staged, binding, skip = in_domain
    output = staged[3].copy()
    staged = (*staged[:3], output, *staged[4:])
    output[0, :2] = 2, -2
    binding = replace(binding, sha256=upstream.descriptor_operand_digest(staged))
    wire = upstream.serialize_candidate(staged, binding, skip)
    output[0, 0] = np.nextafter(np.float32(2), np.float32(np.inf))
    binding = replace(binding, sha256=upstream.descriptor_operand_digest(staged))

    def unexpected(*args, **kwargs):
        pytest.fail("coefficient refusal must precede replay")

    monkeypatch.setattr(upstream, "_program", unexpected)
    with pytest.raises(ValueError, match="Q54 O coefficient outside profile"):
        upstream.discriminate(staged, binding, skip, wire)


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


def test_separate_in_domain_dense_fixture_checks_every_replayed_coordinate(in_domain, monkeypatch):
    staged, binding, skip = in_domain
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
    assert max(row["l2_upper"] for row in report["rows"]) == pytest.approx(
        9.140600058213551e-8, rel=0, abs=1e-14
    )
    assert min(row["remaining_slack"] for row in report["rows"]) == pytest.approx(
        0.0009999085939994177, rel=0, abs=1e-14
    )
