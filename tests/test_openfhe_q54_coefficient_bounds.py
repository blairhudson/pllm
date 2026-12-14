from fractions import Fraction
from math import prod

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_coefficient_bounds as bounds


@pytest.fixture
def tables():
    return (
        np.zeros((2, 64, 128), dtype="<f8"),
        np.zeros((3, 128, 128), dtype="<f8"),
        np.zeros((3, 128, 32), dtype="<f8"),
    )


def check(tables, **cuts):
    output, mlp, skips = tables
    suffix, _ = bounds.tail.control._mlp_suffix((np.zeros((128, 128)),) * 3)
    defaults = dict(context_caps=((1., 1.),) * 3, normalized_caps=(1.,) * 3, gated_caps=(1.,) * 3)
    return bounds._check_delayed_fourfold_coefficients(
        output.tobytes(),
        tuple(skip.tobytes() for skip in skips),
        suffix[:-mlp.nbytes] + mlp.tobytes(),
        **(defaults | cuts),
    )


def test_slightly_over_generated_limits_still_fit(tables):
    output, mlp, skips = tables
    output[:, 0, 0] = np.nextafter(2**-14, np.inf)
    skips[:, 0, 0] = np.nextafter(1 / 64, np.inf)
    mlp[1, 0, 0] = np.nextafter(1 / 32, np.inf)
    mlp[2, 0, 0] = np.nextafter(1 / 16, np.inf)
    visits = []
    assert check(tables, check_work=lambda: visits.append(None)) is None
    assert len(visits) == 3


def test_ordered_public_scale_and_strict_boundaries():
    scales, q = bounds._profile()
    assert [float(scales[n]).hex() for n in (21, 20, 10, 9, 3, 2)] == [
        "0x1.0002e4f8d0e17p+42", "0x1.0002f7f1a2eadp+42",
        "0x1.00033c9dc3730p+42", "0x1.00031a3b8b443p+42",
        "0x1.00033eea2aad6p+42", "0x1.0003f5d4d7cb4p+42",
    ]
    # Using 2**42 in place of the actual scale would accept this boundary.
    limit = Fraction(2**52 - 1) / scales[20]
    assert scales[20] > 2**42
    bounds._encoding_range(scales[20], limit - Fraction(1, 2**20), "skip")
    with pytest.raises(ValueError, match="encoding range exhausted"):
        bounds._encoding_range(scales[20], limit, "skip")
    limit = Fraction(prod(q[:3]), 2**105)
    bounds._wrap(prod(q[:3]), 2, limit - Fraction(1, 2**20), "folded-down pre-drop")
    with pytest.raises(ValueError, match="centered headroom exhausted"):
        bounds._wrap(prod(q[:3]), 2, limit, "folded-down pre-drop")


def test_folded_down_uses_wire_value_and_checks_cancelling_giants(tables):
    _, mlp, _ = tables
    _, q = bounds._profile()
    cap = float(Fraction(prod(q[:3]), 2**105) * Fraction(3, 4))
    mlp[2, 0, 0] = 1
    # A second doubling of Down would reject this table.
    assert check(tables, gated_caps=(cap,) * 3) is None
    # Step 8's coefficient at feature 8 aligns with step 0, feature 0.
    # On unit-equal input slots they cancel, but the certified absolute
    # contraction must also cover input slots with opposite signs.
    mlp[2, 8, 8] = -1
    with pytest.raises(ValueError, match="folded-down pre-drop"):
        check(tables, gated_caps=(cap,) * 3)


def test_both_output_heads_are_charged(tables):
    output, _, _ = tables
    scales, q = bounds._profile()
    assert q[20] > 2**42
    limit = Fraction(prod(q[:21]), 2**105)
    # The two reduced heads fit independently but their sum exceeds Q20.
    gain = scales[21]**2 / (q[20] * scales[20])
    cap = float((limit + Fraction(prod(q[:20]), 2**63) / gain) / 2)
    output[0, 0, 0] = 0.25
    assert check(tables, context_caps=((cap, 0.),) * 3) is None
    output[1, 0, 0] = -0.25
    with pytest.raises(ValueError, match="O both heads"):
        check(tables, context_caps=((cap, cap),) * 3)


@pytest.mark.parametrize(("table", "index", "value", "reason"), [
    (0, (0, 0, 0), np.inf, "Q54 O coefficient outside profile"),
    (0, (0, 0, 0), np.nextafter(2., np.inf), "Q54 O coefficient outside profile"),
    (1, (1, 0, 0), np.nan, "Q54 dense coefficient outside profile"),
    (1, (2, 0, 0), np.nextafter(2., np.inf), "Q54 dense coefficient outside profile"),
    (2, (0, 0, 0), np.nan, "invalid fixed-tail residual slots"),
    (2, (2, 0, 1), 1., "residual padding"),
    (2, (1, 0, 0), np.finfo(float).max, "inexact Q54 skip scaling"),
    (2, (1, 0, 0), 256., "skip ideal encoding range exhausted"),
])
def test_refuses_bad_wire_slots(tables, table, index, value, reason):
    tables[table][index] = value
    with pytest.raises(ValueError, match=reason):
        check(tables)


def test_requires_real_six_row_coverage_and_finite_cut_bounds(tables):
    with pytest.raises(ValueError, match="phase or head coverage"):
        check(tables, context_caps=((1.,),) * 3)
    with pytest.raises(ValueError, match="absolute cut bound"):
        check(tables, normalized_caps=(1., 1., float("nan")))


def test_requires_exact_wire_extents_and_suffix_prefix(tables):
    output, mlp, skips = tables
    suffix = bounds._silu_wire() + mlp.tobytes()
    with pytest.raises(ValueError, match="O wire extent"):
        bounds._tables(output.tobytes()[:-1], suffix)
    with pytest.raises(ValueError, match="MLP wire extent"):
        bounds._tables(output.tobytes(), suffix + b"\0")
    with pytest.raises(ValueError, match="MLP wire prefix"):
        bounds._tables(output.tobytes(), bytes([suffix[0] ^ 1]) + suffix[1:])
    with pytest.raises(ValueError, match="skip wire extent"):
        bounds._skip(skips[0].tobytes()[:-1], 4)
