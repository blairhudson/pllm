"""Check stored OpenFHE inversion tables; reads hexadecimal doubles on stdin."""

from fractions import Fraction
from math import ceil
import sys

from benchmarks.research.rosetta_guarded_q25 import (
    DIGIT_BOUND, FORWARD_WIDTH, N, Q25, RING_Q, SCALE, passes_thresholds, pbs_bound,
)


def exp_bounds(x):
    """Enclose exp(-x) via adjacent alternating sums at x/128."""
    y = x / 128
    assert 0 < y < 1
    term = total = Fraction(1)
    for i in range(1, 22):
        term *= -y / i
        total += term
        if i == 20:
            upper = total
    # Round outward to a dyadic interval before powering to keep integers small.
    grid = 1 << 80
    lower = Fraction(total * grid // 1, grid)
    upper = Fraction(ceil(upper * grid), grid)
    return lower**128, upper**128


def check_tables(lines):
    sigma = Fraction(319, 100)
    weights = [exp_bounds(Fraction(k*k, 2) / sigma**2) for k in range(1, 40)]
    z_lo = 1 + 2 * sum(lo for lo, _ in weights)
    z_hi = 1 + 2 * sum(hi for _, hi in weights)
    intervals = [(1 / z_hi, 1 / z_lo)]
    lo = hi = Fraction(0)
    for low_weight, high_weight in weights:
        lo += low_weight
        hi += high_weight
        intervals.append((lo / z_hi, hi / z_lo))

    # Finite-law coupling allowance from the 80 signed boundaries. Inversion
    # exceptions map to zero for moments and remain operational refusals.
    discrepancy = Fraction(1, 2**43)
    max_deviation = max_variance = Fraction(0)
    for label, line in zip(("lwe", "ksk", "ring"), lines, strict=True):
        observed_label, *fields = line.split()
        assert observed_label == label
        mass, *thresholds = values = [Fraction(float.fromhex(field)) for field in fields]
        for value, (lo, hi) in zip(values, intervals, strict=True):
            max_deviation = max(max_deviation, abs(value - lo), abs(value - hi))
        endpoints = [min(Fraction(1, 2), mass / 2 + t) for t in (0, *thresholds)]
        assert 0 < endpoints[0] and endpoints == sorted(endpoints)
        second_moment = sum(
            2 * k*k * (endpoints[k] - endpoints[k-1]) for k in range(1, 40)
        )
        max_variance = max(max_variance, second_moment + 39**2 * discrepancy)
    assert max_deviation <= Fraction(1, 2**40)
    assert max_variance <= 11

    drift = 78 * discrepancy * ((1 + FORWARD_WIDTH * 8 * N * 2 * DIGIT_BOUND) * SCALE
                               + Fraction(7 * N, 1024))
    bound_before_ceiling = (
        2 * 1000 * DIGIT_BOUND * 1501 * SCALE + Fraction(1501, 1024)
        + Fraction(1, 2) + Fraction(1000, 2048)
        + Q25 * Fraction(RING_Q % Q25, RING_Q) + 97 + drift
    )
    bound = ceil(bound_before_ceiling)
    assert bound == pbs_bound(1000, 1500, 97) == 833
    assert passes_thresholds(2944, 190, bound) and not passes_thresholds(2944, 191, bound)
    print(f"3 tables × 39 thresholds: max deviation <= {float(max_deviation):.9g}; "
          f"finite variance <= {float(max_variance):.12g}; drift <= {float(drift):.9g}; "
          f"B1={bound}, ingress 190 accepted / 191 refused (ideal independent engine words)")


if __name__ == "__main__":
    check_tables(sys.stdin)
