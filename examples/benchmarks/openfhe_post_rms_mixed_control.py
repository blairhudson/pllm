"""Checkpoint-free exact discriminator for mixed causal residual bounds."""

from fractions import Fraction
from itertools import product
import json

from examples.benchmarks.openfhe_ckks_continuation import TRAINED_POST_RMS, WIDTH
from examples.benchmarks.openfhe_post_rms_certificate import _outward_float, _sqrt_bounds
from examples.benchmarks.openfhe_post_rms_replacement_control import REPEATED_CONTROL


def _energy(norm):
    return Fraction(TRAINED_POST_RMS.gain)**2 * (norm**2 / WIDTH + Fraction(TRAINED_POST_RMS.epsilon))


def screen(squared_norms, *, error):
    """Reduce outward squared-norm intervals into independent min/max witnesses."""
    error = Fraction(error)
    if error < 0:
        raise ValueError("upstream error must be nonnegative")
    low, high = map(Fraction, REPEATED_CONTROL)
    extrema = {}
    for lower, upper in squared_norms:
        lower, upper = Fraction(lower), Fraction(upper)
        if not 0 <= lower <= upper:
            raise ValueError("invalid squared norm enclosure")
        norm_low = _sqrt_bounds(lower)[0]
        norm_high = _sqrt_bounds(upper)[1]
        row = {
            "ideal": (_energy(norm_low), _energy(norm_high)),
            # Each row's attainable minimum/maximum over the L2 error ball.
            "minimum_with_error": (_energy(max(0, norm_low - error)), _energy(max(0, norm_high - error))),
            "maximum_with_error": (_energy(norm_low + error), _energy(norm_high + error)),
        }
        for key, (lo, hi) in row.items():
            a, b, c, d = extrema.get(key, (lo, hi, lo, hi))
            extrema[key] = min(a, lo), min(b, hi), max(c, lo), max(d, hi)
    if not extrema:
        raise ValueError("empty residual screen")
    ideal = extrema["ideal"]
    minimum = extrema["minimum_with_error"]
    maximum = extrema["maximum_with_error"]
    return {
        "ideal_minimum": [_outward_float(x, d) for x, d in zip(ideal[:2], (-1, 1))],
        "ideal_maximum": [_outward_float(x, d) for x, d in zip(ideal[2:], (-1, 1))],
        "error_ball_minimum": [_outward_float(x, d) for x, d in zip(minimum[:2], (-1, 1))],
        "error_ball_maximum": [_outward_float(x, d) for x, d in zip(maximum[2:], (-1, 1))],
        "all_screened_rows_robust": minimum[0] >= low and maximum[3] <= high,
        "ideal_refusal": {"below": ideal[1] < low, "above": ideal[2] > high},
        "refutes_uniform_margin": {"below": minimum[1] < low, "above": maximum[2] > high},
        "outside_for_entire_error_ball": {"below": maximum[1] < low, "above": minimum[2] > high},
    }


def generated_control():
    # Embed one rational coordinate in the 128-wide row. Both output heads
    # are V/2, with all Q/K logits zero: causal weights are exactly uniform.
    value = (Fraction(0), Fraction(1, 4), Fraction(-1, 4))
    skip = tuple(Fraction(1, 8) - v for v in value)
    repeated = [(s + v)**2 for s, v in zip(skip, value)]
    # Compute directly from skip and attended V, independent of the
    # repeated-plus-deviation identity used in the proof.
    mixed = [
        (skip[i] + (value[i] + value[j]) / 2)**2
        for i, j in product(range(len(value)), repeat=2) if i != j
    ]
    return {
        "scope": "generated exact causal rows only",
        "upstream_l2_stress": 0.001,
        "repeated": screen(((x, x) for x in repeated), error=Fraction(1, 1000)),
        "mixed": screen(((x, x) for x in mixed), error=Fraction(1, 1000)),
    }


if __name__ == "__main__":
    print(json.dumps(generated_control(), indent=2))
