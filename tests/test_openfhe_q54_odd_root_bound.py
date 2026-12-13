"""CPU-only numeric oracle and public fixture pins for the dormant Q54 checker."""

from fractions import Fraction
from math import isqrt
from pathlib import Path
import re

import pytest

from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_lift_bound as lift
from examples.benchmarks.openfhe_q54_execution_error_reciprocal import _inverse_odd_ntt


N, S, T = 2**17, 2**46, 2**60
CAP = 500 * S
Q, ROOT, H = 4398128037889, 30665003, 4398126361939
EXPONENTS = (1, 9, 5, 13, 3, 11, 7, 15)
X = (8, 89, 79, 18, 27, 70, 12, 85)
TOY_BOUNDS = {
    (1, 1): (725450970865, 725450970940),
    (1, 37): (26841685923400, 26841685923475),
    (-1, 1): (725450970867, 725450970942),
    (-1, 37): (26841685923402, 26841685923477),
}
FULL_BOUNDS = {
    "dense": (18014092480022018, 18014092481335165),
    "concentrated": (2935890503350928880, 2935890503352242027),
}
SRC = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"


def dyadic_cells():
    cosine = (0, 0)
    cells = []
    for _ in range(16):
        cosine, sine = lift.half_angle(cosine)
        cell = tuple(lo >> 20 for lo, _ in (cosine, sine))
        assert cell == tuple(hi >> 20 for _, hi in (cosine, sine))
        cells.append(cell)
    return tuple(cells)


def product(a, b, scale):
    x, y = a
    u, v = b
    return (x * u - y * v) // scale, (x * v + y * u) // scale


def from_factors(width, j, cells):
    # Build pi*(2j+1)/(2w) from binary fractions, using exact i last.
    bits = f"{2 * j + 1:0{width.bit_length()}b}"
    value = (T, 0)
    factors = zip(bits[:0:-1], reversed(cells[: len(bits) - 1]), strict=True)
    for bit, factor in factors:
        if bit == "1":
            value = product(value, factor, T)
    x, y = value
    return (-y, x) if bits[0] == "1" else value


def transform(words):
    # Reproduce the fixed-word arithmetic with Python integer floors and
    # string-based bit reversal.
    n = len(words)
    cells = dyadic_cells()
    order = tuple(int(f"{i:0{n.bit_length() - 1}b}"[::-1], 2) for i in range(n))
    stages = tuple(
        tuple(from_factors(w, j, cells) for j in range(w))
        for w in (2**i for i in range(n.bit_length() - 1))
    )
    result = [(words[i], 0) for i in order]
    error = 2
    for twiddles in stages:
        w = len(twiddles)
        for start in range(0, n, 2 * w):
            for j, twiddle in enumerate(twiddles):
                a, b = start + j, start + j + w
                r, i = result[a]
                u, v = product(twiddle, result[b], T)
                result[a], result[b] = (r + u, i + v), (r - u, i - v)
        error = 2 * error + 2 + -(-(80 * (w // 2 + 1) * S) // T)
        assert error < S
        assert all(max(abs(r), abs(i)) <= (n // 2 + 1) * S for r, i in result)
    return result, error


def centered(word, q, h):
    residue = word * h % q
    return residue if residue <= q // 2 else residue - q


def bounds(points, error):
    return lift.magnitude_bounds(max(r * r + i * i for r, i in points), error)


def exact_modular_coefficients(words, q, root, exponents):
    return tuple(
        sum(word * pow(root, -exponent * k, q)
            for word, exponent in zip(words, exponents, strict=True))
        * pow(len(words), -1, q) % q
        for k in range(len(words))
    )


def test_public_parameters_and_q60_cells():
    public = parameters.public_profile()
    assert public.q[28] == (Q, ROOT)
    assert public.scalar(30, 28) == H
    header = (SRC / "odd_root_bound.h").read_text()
    assert tuple((int(a), int(b)) for a, b in re.findall(r"\{(\d+)LL, (\d+)LL\}", header)) == dyadic_cells()
    parser = (SRC / "q54_parser_test.cpp").read_text()
    toy_block = parser.split("toy_bounds{{", 1)[1].split("}};", 1)[0]
    assert tuple((int(a), int(b)) for a, b in re.findall(r"\{(\d+)ULL, (\d+)ULL\}", toy_block)) == tuple(
        TOY_BOUNDS.values()
    )
    for mode, interval in FULL_BOUNDS.items():
        assert re.search(rf"\b{mode}_bounds\{{{interval[0]}ULL, {interval[1]}ULL\}}", parser)
    # Inductive twiddle certificate, including floor and factor errors in
    # Euclidean norm. The exact final i multiplication adds no error.
    error = Fraction(0)
    for k in range(1, 17):
        error = (1 + Fraction(2, T)) * error + 4
        assert error < 5 * k <= 80


@pytest.mark.parametrize("sign,h", [(1, 1), (-1, 1), (1, 37), (-1, 37)])
def test_literal_ntt_order_and_signed_monomials(sign, h):
    words = tuple(sign * word % 97 for word in X)
    assert X == tuple(pow(8, e, 97) for e in EXPONENTS)
    coeff = (0, sign % 97, 0, 0, 0, 0, 0, 0)
    assert exact_modular_coefficients(words, 97, 8, EXPONENTS) == coeff
    assert tuple(_inverse_odd_ntt(words, 97, 8)) == coeff
    assert tuple(_inverse_odd_ntt(words, 97, pow(8, 3, 97))) != coeff
    assert tuple(_inverse_odd_ntt(sorted(words), 97, 8)) != coeff
    values = [centered(word, 97, h) * S // 97 for word in coeff]
    points, error = transform(values)
    assert [(sign * r > 0, sign * i > 0) for r, i in points] == [
        (True, True), (True, True), (False, True), (False, True),
        (False, False), (False, False), (True, False), (True, False),
    ]
    # Independently enclosed exact points: consecutive odd 16th roots,
    # obtained by angle bisection/reflection, with rational coefficients.
    c4, _ = lift.half_angle((0, 0))
    c8, s8 = lift.half_angle(c4)
    c3, s3 = lift.half_angle((-c4[1], -c4[0]))  # Half of 3*pi/4.
    first = ((c8, s8), (c3, s3))
    roots = first + tuple(((-c[1], -c[0]), s) for c, s in reversed(first))
    roots += tuple(((-c[1], -c[0]), (-s[1], -s[0])) for c, s in roots)
    # The per-coordinate difference plus a two-coordinate norm check uses
    # the farthest Q80 endpoint, not float agreement.
    for point, root in zip(points, roots, strict=True):
        distances = [
            max(abs(97 * lift.INTERVAL * v - sign * h * S * a) for a in interval)
            for v, interval in zip(point, root, strict=True)
        ]
        assert sum(d * d for d in distances) <= (97 * lift.INTERVAL * error) ** 2
    lower, upper = bounds(points, error)
    assert (lower, upper) == TOY_BOUNDS[sign, h]
    assert 97 * lower <= h * S <= 97 * upper


def test_wrong_shape_root_order_and_noncanonical_controls():
    assert pow(8, 8, 97) == 96 and pow(8, 4, 97) != 96  # Wrong shape changes required order.
    assert pow(27, 8, 97) == 96 and pow(1, 8, 97) != 96  # Another primitive root still mismatches the pin.
    permuted = X[:1] + (X[2], X[1]) + X[3:]
    assert exact_modular_coefficients(permuted, 97, 8, EXPONENTS) != (0, 1, 0, 0, 0, 0, 0, 0)
    noncanonical = X[:-1] + (X[-1] + 97,)
    assert max(X) < 97 <= max(noncanonical)
    # Reduction would silently hide the noncanonical encoding, so refuse it
    # before modular arithmetic.
    assert exact_modular_coefficients(noncanonical, 97, 8, EXPONENTS) == (0, 1, 0, 0, 0, 0, 0, 0)


def test_directed_floors_interval_edges_and_integer_widths():
    assert [centered(v, 97, 1) * S // 97 for v in (0, 48, 49, 96)] == [
        0, 48 * S // 97, -1 - 48 * S // 97, -1 - S // 97,
    ]
    assert centered(48, 97, 37) == 30
    q = 2**63 - 1
    assert ((q - 1) ** 2).bit_length() == 126
    assert centered(q - 1, q, 2**64 - 1) == -1
    assert ((q // 2) * S).bit_length() < 127
    limit = (N // 2 + 1) * S
    assert limit < 2**63 and 2 * (2 * T) * limit < 2**127
    assert 2 * limit**2 < 2**128 and 2 * limit + S < 2**64
    for error in (0, 656573):
        for delta, expected in (
            (-error, "fit"), (-error + 1, "definite rejection" if not error else "unresolved refusal"),
            (error, "fit" if not error else "unresolved refusal"), (error + 1, "definite rejection"),
        ):
            square = (CAP + delta) ** 2
            assert lift.classify(*lift.magnitude_bounds(square, error), CAP) == expected
    assert lift.magnitude_bounds(CAP**2 + 1, 0) == (CAP, CAP + 1)
    assert lift.classify(*lift.magnitude_bounds(CAP**2, 656573), CAP) == "unresolved refusal"
    assert isqrt(2 * limit**2) ** 2 <= 2 * limit**2 < (isqrt(2 * limit**2) + 1) ** 2


@pytest.fixture(scope="module", params=["dense", "concentrated"])
def full_degree(request):
    magnitude = Q // 2
    # Rudin–Shapiro signs; concentrated control uses the same positive
    # coefficient at every index. Both are dense in the coefficient domain.
    raw = [
        -magnitude if request.param == "dense" and (i & (i >> 1)).bit_count() % 2 else magnitude
        for i in range(N)
    ]
    points, error = transform([r * S // Q for r in raw])
    assert error == 656573
    if request.param == "dense":
        h_inverse = pow(H, -1, Q)
        assert all(centered(r * h_inverse % Q, Q, H) == r for r in raw)
    return request.param, raw, bounds(points, error)


def test_full_degree_against_independent_directed_transform(full_degree):
    mode, raw, (lower, upper) = full_degree
    assert (lower, upper) == FULL_BOUNDS[mode]
    # Independent Q50 breadth-first half-angle intervals (no Q60 factor
    # products). Two input summands in lift's plan conservatively bound the
    # magnitude and input error of a single centered summand.
    order, stages, error = lift.transform_plan(N, 2)
    real, imag = lift.transform([r * lift.S // Q for r in raw], order, stages)
    reference_lower, reference_upper = lift.magnitude_bounds(
        max(r * r + i * i for r, i in zip(real, imag, strict=True)), error
    )
    assert lower * (lift.S // S) <= reference_lower <= reference_upper <= upper * (lift.S // S)
    if mode == "dense":
        assert upper <= 256 * S + 2 * 656573 + 1  # Exact Rudin–Shapiro norm <= sqrt(2N) / 2.
        assert lift.classify(lower, upper, CAP) == "fit"
    else:
        sine = (lift.INTERVAL, lift.INTERVAL)
        cosine = (0, 0)
        for _ in range(17):
            cosine, sine = lift.half_angle(cosine)
        # Geometric series maximum is (floor(q/2)/q) / sin(pi/(2N)).
        assert lower * Q * sine[1] <= (Q // 2) * S * lift.INTERVAL <= upper * Q * sine[0]
        assert lift.classify(lower, upper, CAP) == "definite rejection"
