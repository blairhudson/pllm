"""Exact wire and generated clear checks for the Q54 input RMS gain split."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import zip_longest
from struct import unpack_from
from unittest.mock import Mock

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks.openfhe_post_rms_replacement_control import blocked_chebyshev


_OPTIONS = dict(tail_profile=upstream.TailProfile.CONTINUATION_PRE64, refined=True, refined_rms=True)
_K1 = (
    "3a3e28b1f2b356dd3faa7a43e2990219a1e49f66d30e97b1eec139101acde7b0",
    "2c4fd4ff1a8946cba4e87fd2735d87b0eae5f09e95e85ea3bf59dda787ae4130",
)
# SHA-256 from the independent scratch K4 wire transformation.
_K4 = (
    "cca4688643aa81d9f91862dac0d0a271a1c101ba64a80c794e68c5556cc0a614",
    "7e5d902d3e4d8999ce130ce2066ad8becfd0e23df5dd7e552948243d098fd683",
)


@pytest.fixture(scope="module")
def operands():
    return upstream._generated_composition_operands()


@pytest.fixture(scope="module")
def rescaled(operands):
    return upstream._candidate(*operands, **_OPTIONS, rms_rescale=4)


def _inverse_polynomial(records, end):
    """Interpret the binary64 wire exactly over Q[t] with the coordinate at SSA35."""
    values = {35: (Fraction(0), Fraction(1))}
    for ssa, record in enumerate(records[35:end], 36):
        op, left, right = unpack_from("<HHH", record)
        a = values[left]
        if op == 4:
            result = tuple(-x for x in a)
        elif op == 1:
            b = values[right]
            product = [Fraction(0)] * (len(a) + len(b) - 1)
            for i, x in enumerate(a):
                for j, y in enumerate(b):
                    product[i + j] += x * y
            result = tuple(product)
        elif op == 3:
            slots = np.frombuffer(record, "<f8", offset=6)
            assert np.all(slots == slots[0])
            result = tuple(x * Fraction(float(slots[0])) for x in a)
        else:
            assert op in (0, 2)
            b = values[right] if op == 0 else (Fraction(unpack_from("<d", record, 6)[0]),)
            result = tuple(x + y for x, y in zip_longest(a, b, fillvalue=0))
        values[ssa] = result
    return values[end]


def test_gain_split_matches_scratch_wire_and_exact_polynomial(operands, rescaled):
    original = upstream._candidate(*operands, **_OPTIONS)
    assert original.wire.startswith(upstream._REFINED_RMS_CLEAR)
    assert sha256(original.wire).hexdigest() == "b82af8a066546b356a4b4c80e14b2e62435e6ecde23c432c5118cba72eae52be"
    assert rescaled.wire.startswith(upstream._RESCALED_RMS_CLEAR)
    for ordinal, (baseline, scaled) in enumerate(zip(original.phases, rescaled.phases, strict=True)):
        k1, k4 = baseline[1], scaled[1]
        assert sha256(k1).hexdigest() == _K1[min(ordinal, 1)]
        assert sha256(k4).hexdigest() == _K4[min(ordinal, 1)]
        before = upstream._audit_packed_wire(k1, "K1 test")
        after = upstream._audit_packed_wire(k4, "K4 test")
        assert len(before) == 101 and len(after) == 102
        quote = rescaled.quotes[ordinal]["input_norm"]
        assert (quote["plan_bytes"], quote["live_values"], quote["live_towers"], quote["output_towers"]) == (
            721_598, 10, 505, 45,
        )
        assert before[:35] == after[:35]
        assert unpack_from("<HHH", before[6]) == (1, 6, 6)
        assert unpack_from("<HHH", before[-2]) == (1, 6, 99)
        assert unpack_from("<HHH", after[-2]) == (1, 4, 100)
        assert before[-1][6:] == after[-1][6:]  # Unchanged gamma and lane mask.
        assert baseline[2:] == scaled[2:]  # Unchanged QKV, attention and skip.
        inverse = _inverse_polynomial(before, 99)
        assert len(inverse) == 25 and inverse[-1]
        assert _inverse_polynomial(after, 100) == tuple(4 * coefficient for coefficient in inverse)


def test_oversized_finite_constant_refuses_before_split_emission():
    arithmetic = Mock()
    coefficients = np.array([np.finfo(np.float64).max, 0.25])
    with pytest.raises(ValueError, match="exceeds one dyadic split"):
        blocked_chebyshev(arithmetic, 0, coefficients, coefficient_limit=2)
    arithmetic.add_plain.assert_not_called()


@pytest.mark.parametrize("factor", [True, False, 1.0, 4.0, np.int64(4), None, 0, 2, 8])
def test_rescale_requires_exact_supported_integer(factor):
    with pytest.raises(ValueError, match="unsupported Q54 RMS rescale"):
        upstream._candidate(None, None, None, **_OPTIONS, rms_rescale=factor)


@pytest.mark.parametrize("missing", _OPTIONS)
def test_k4_requires_combined_pre64(missing):
    options = {key: value for key, value in _OPTIONS.items() if key != missing}
    with pytest.raises(ValueError, match="requires combined refined PRE64"):
        upstream._candidate(None, None, None, **options, rms_rescale=4)


def test_k4_requires_generated_composition_operands():
    with pytest.raises(ValueError, match="requires generated composition operands"):
        upstream._candidate(*upstream.generated_control(), **_OPTIONS, rms_rescale=4)


def test_k4_replay_refuses_non_generated_limits_and_k1_program_swap(operands, rescaled):
    staged, binding, _ = operands
    with pytest.raises(ValueError, match="requires generated clear replay"):
        upstream._fourfold_clear(staged, binding, rescaled, generated_limits=False)
    rows, _ = upstream.TWO_DECODE_SHAPES[0]
    k1 = upstream.normalization_plan(
        staged[1], upstream.EPSILON, rows, input_towers=upstream.Q, rotation_keys=upstream.ROTATION_KEYS,
        early_reductions=True, inverse_root=upstream._refined_input_inverse,
    )
    assert sha256(k1).hexdigest() == _K1[0]
    source, _, *suffix = rescaled.phases[0]
    changed = replace(rescaled, phases=[(source, k1, *suffix), *rescaled.phases[1:]])
    with pytest.raises(ValueError, match="semantic wire parts differ"):
        upstream._fourfold_clear(staged, binding, changed)


def test_k4_clear_matches_dense_reference_in_all_phases(operands, rescaled):
    staged, binding, _ = operands
    report, terminals = upstream._compare_delayed_value_clear(staged, binding, rescaled)
    assert report["status"] == "deterministic-slack"
    assert tuple(row["position"] for row in report["rows"]) == upstream.POSITIONS
    assert all(Fraction(row["l2_upper"]) < upstream.UPSTREAM_L2 for row in report["rows"])
    reference = upstream._generated_q54_reference(staged, binding)
    checked_slots = 0
    for (prefix, rows), actual, expected, phase in zip(
        upstream.MIXED_PHASES, terminals, reference, report["phases"], strict=True,
    ):
        assert (phase["prefix"], phase["rows"]) == (prefix, rows)
        metrics = upstream._terminal_metrics(actual, expected, rows)
        assert max(metrics["rms_relative_l2_per_row"]) <= 1.701e-8
        assert metrics["mlp_max_abs_error_all_slots"] <= 3.608e-8
        assert metrics["max_abs_inactive_by_terminal"] == [0.0, 0.0]
        checked_slots += metrics["checked_terminal_slots"]
    assert checked_slots == 24_576
