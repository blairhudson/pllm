from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import inf, nextafter, sqrt
from struct import pack

import pytest

from examples.benchmarks import openfhe_q54_execution_error_residual as oracle


def endpoints(lo, hi=None):
    hi = lo if hi is None else hi
    return pack(f"<{2 * len(lo)}d", *lo, *hi)


def test_nonconstant_signed_polynomial_against_independent_high_precision_roots():
    # N=4: slot exponents are literally 1 and 5; the other two are their
    # conjugates. Compute each real/imaginary evaluation without the FFT.
    words = (1, 2, -3, 4)
    result = oracle.residual_bounds(words, F(3, 2), endpoints((-1, 2)), size=4, slots=2)
    with localcontext() as ctx:
        ctx.prec = 70
        q = Decimal(2).sqrt() / 2
        radii = []
        for sign, clear in ((1, -1), (-1, 2)):
            real = (1 - sign * 2 * q) * 2 / 3 - clear
            imag = (sign * 6 * q - 3) * 2 / 3
            radii.append(F((real**2 + imag**2).sqrt()))
    exact = max(radii)
    assert result.lower < exact < result.upper
    assert result.upper - exact < result.upper_slack
    assert result.upper_slack < F(1, 10**12)


def test_permuted_slots_cannot_pass():
    # X - X**3 = 2 cos(theta) on odd roots of X**4+1.
    root = sqrt(2)
    lo, hi = nextafter(root, -inf), nextafter(root, inf)
    words = (0, 1, 0, -1)
    matched = oracle.residual_bounds(words, 1, endpoints((lo, -hi), (hi, -lo)), size=4, slots=2)
    swapped = oracle.residual_bounds(words, 1, endpoints((-hi, lo), (-lo, hi)), size=4, slots=2)
    assert matched.upper < F(1, 10**12)
    assert swapped.lower > F(28, 10)


def test_sparse_replica_and_zero_padding_are_both_checked():
    # First replica of slot 0 is exponent 1; replica 2 uses exponent 9,
    # where X-X**7 has the opposite value. Slot 1 is padding here.
    words = (0, 1, 0, 0, 0, 0, 0, -1)
    with localcontext() as ctx:
        ctx.prec = 70
        positive = (2 + Decimal(2).sqrt()).sqrt()
        data = endpoints((float(positive), 0))
        result = oracle.residual_bounds(words, 1, data, size=8, slots=2)
        exact = F(positive) + F(float(positive))
    assert result.lower < exact < result.upper
    # X**2-X**6 on N=8 matches sqrt(2) in slot 0 and all its replicas.
    # The padded slot 1 is zero and sees the only large residual.
    result = oracle.residual_bounds((0, 0, 1, 0, 0, 0, -1, 0), 1,
                                    endpoints((sqrt(2), 0)), size=8, slots=2)
    assert F(14, 10) < result.lower <= result.upper < F(15, 10)


def test_imaginary_only_error_and_endpoint_interval():
    # X**2 at N=4 has zero real part at every odd root, including padding.
    data = endpoints((0, 0))
    words = (0, 0, 1, 0)
    passing = oracle.residual_bounds(words, 1001, data, size=4, slots=2)
    failing = oracle.residual_bounds(words, 999, data, size=4, slots=2)
    assert passing.lower <= F(1, 1001) <= passing.upper < F(1, 1000)
    assert F(1, 1000) < failing.lower <= F(1, 999) <= failing.upper
    box = oracle.residual_bounds((1, 0, 0, 0), 3, endpoints((0, 0), (1, 1)), size=4, slots=2)
    assert box.lower == 0
    assert F(2, 3) <= box.upper <= F(2, 3) + box.upper_slack


@pytest.mark.parametrize("scale", (0, -1, True, 1.0, F(-1, 3)))
def test_nonpositive_or_inexact_scale_refuses(scale):
    with pytest.raises(ValueError, match="exact positive polynomial scale"):
        oracle.residual_bounds((0,)*4, scale, endpoints((0, 0)), size=4, slots=2)


def test_malformed_scale_and_polynomial_refuse():
    bad_scale = F(1, 2)
    bad_scale._denominator = 0
    with pytest.raises(ValueError, match="exact positive polynomial scale"):
        oracle.residual_bounds((0,)*4, bad_scale, endpoints((0, 0)), size=4, slots=2)
    for words, size, slots in (((0,)*3, 4, 2), ((0,)*6, 6, 2), ((0,)*4, 4, 3), ((0, 0, 0, True), 4, 2)):
        with pytest.raises(ValueError, match="polynomial or packing extent"):
            oracle.residual_bounds(words, 1, endpoints((0, 0)), size=size, slots=slots)


@pytest.mark.parametrize("data", (b"", bytes(33), bytearray(32),
                                  endpoints((inf, 0)), endpoints((float("nan"), 0)),
                                  endpoints((0, 1), (0, 0))))
def test_bad_endpoint_refuses(data):
    with pytest.raises(ValueError, match="clear endpoint"):
        oracle.residual_bounds((0,)*4, 1, data, size=4, slots=2)


def test_swapped_mutated_or_missing_replay_endpoints_refuse_before_evaluation(monkeypatch):
    replay = oracle.base.generated_replay()
    a, b, *rest = replay.source_endpoints

    def fail(*args, **kwargs):
        pytest.fail("evaluation began before replay validation")

    monkeypatch.setattr(oracle, "residual_bounds", fail)
    for data in ((b, a, *rest), (a, a, *rest), (a, *rest), (bytes(len(a)), b, *rest)):
        forged = replace(replay, source_endpoints=data)
        with pytest.raises(ValueError, match="differs from trusted"):
            oracle.generated_residual_rows(forged, imaginary_units=0)


@pytest.mark.parametrize("units, worst", ((2**28, 967664059), (2**29, 1334303905)))
def test_full_degree_synthetic_cut_radii_and_threshold(units, worst):
    replay = oracle.base.generated_replay()
    radii, rows = oracle.generated_residual_rows(replay, imaginary_units=units)
    assert len(radii) == 15 and len(rows) == 6
    assert tuple(cut for cut, _ in radii) == oracle.base.source_cut_sites(replay)
    # ±i*offset is exact on all roots. Small certified slack around it
    # independently checks the real-slot proposal and directed evaluation.
    offset = F(units, oracle._SCALE)
    assert all(offset <= bound.upper < offset + F(10, 10**9) for _, bound in radii)
    assert oracle.base._ceil_units(max(bound.upper_slack for _, bound in radii)) == 18627
    # FFT proposal coefficients may differ by a rounding unit across platforms.
    assert abs(oracle.base._ceil_units(max(rows)) - worst) < 1000
    assert (max(rows) <= oracle.base.upstream.UPSTREAM_L2) == (units == 2**28)
