"""Bounded interval screen for the six-position single-distractor family."""

from fractions import Fraction
from itertools import product
import json
from math import factorial

import numpy as np

from examples.benchmarks.openfhe_post_rms_batch import (
    HEAD_WIDTH, MAX_BATCH_ROWS, _dot, _down, _project, _squares_sum, _up, normalized_bounds,
)
from examples.benchmarks.openfhe_post_rms_mixed_control import screen


POSITIONS = 6
TAIL = 32
UPSTREAM_ERROR = Fraction(1, 1000)


class Shortlist:
    def __init__(self):
        self.low = []
        self.high = []

    def observe(self, start, rows, lower, upper):
        def merge(previous, endpoint):
            keys = np.argsort(endpoint, kind="stable")[:TAIL]
            candidates = [(float(endpoint[k]), start + int(k), rows[k].copy()) for k in keys]
            return sorted(previous + candidates, key=lambda item: item[:2])[:TAIL]

        self.low = merge(self.low, lower)
        self.high = merge(self.high, -upper)

    def rows(self):
        by_index = {index: row for _, index, row in self.low + self.high}
        return np.stack([by_index[index] for index in sorted(by_index)])


def _add(a, b):
    return _down(a[0] + b[0]), _up(a[1] + b[1])


def _sub(a, b):
    return _add(a, (-b[1], -b[0]))


def _mul(a, b):
    corners = [x * y for x, y in product(a, b)]
    return _down(np.minimum.reduce(corners)), _up(np.maximum.reduce(corners))


def _sum_last(pair):
    total = (0., 0.)
    for column in zip(*(np.moveaxis(x, -1, 0) for x in pair), strict=True):
        total = _add(total, column)
    return total


def _rope_intervals(theta, *, check):
    # Exact rational bisection of theta^(-k/32); evaluate Taylor at one
    # bracket endpoint and add angle uncertainty using |sin'|, |cos'| <= 1.
    theta = Fraction(theta)
    if theta < 1:
        raise ValueError("single-distractor screen requires RoPE theta >= 1")
    intervals = np.empty((2, 2, POSITIONS, HEAD_WIDTH))
    for k in range(HEAD_WIDTH // 2):
        check()
        target = theta**-k
        lo, hi = Fraction(), Fraction(1)
        for _ in range(60):
            mid = (lo + hi) / 2
            if mid**32 <= target:
                lo = mid
            else:
                hi = mid
        for pos in range(POSITIONS):
            angle = pos * lo
            for trig in (0, 1):  # cosine, sine
                degree = 48 + trig
                approx = sum((-1)**(n // 2) * angle**n / factorial(n)
                             for n in range(trig, degree + 1, 2))
                radius = pos * (hi - lo) + angle**(degree + 2) / factorial(degree + 2)
                for index in (k, k + HEAD_WIDTH // 2):
                    intervals[trig, :, pos, index] = _down(float(approx - radius)), _up(float(approx + radius))
    return intervals


def _rotate(bounds, cosine, sine):
    (lo_left, lo_right), (hi_left, hi_right) = [np.split(x, 2, axis=-1) for x in bounds]
    partner = (np.concatenate((-hi_right, lo_left), axis=-1),
               np.concatenate((-lo_right, hi_left), axis=-1))
    return _add(_mul(bounds, cosine), _mul(partner, sine))


def _exp_nonpositive(x):
    """Enclose exp(x) without an unverified vector libm error assumption."""
    # x < -750 can use zero below and exp(-750) above. Divide by an
    # exact power of two so the degree-14 Taylor remainder is < 2^-54.
    scaled = np.maximum(x, -750.) / 2048
    value = (1., 1.)
    for k in range(14, 0, -1):
        term = (_down(scaled / k), _up(scaled / k))
        value = _add((1., 1.), _mul(value, term))
    lo, hi = _sub(value, (-2.**-54, 2.**-54))
    for _ in range(11):
        lo, hi = np.maximum(0., _down(lo * lo)), _up(hi * hi)
    return np.where(x < -750., 0., lo), hi


def _weight(scores, distractor):
    # Shift by a common exactly represented number; cap rounding spill at
    # zero since every true shifted score is nonpositive.
    shift = scores[1].max(axis=-1, keepdims=True)
    lo, hi = _sub(scores, (shift, shift))
    exponentials = (_exp_nonpositive(lo)[0], _exp_nonpositive(np.minimum(0., hi))[1])
    lo, hi = _sum_last(exponentials)
    numerator_lo, numerator_hi = (x[..., distractor] for x in exponentials)
    # If the score intervals cannot bound the denominator away from zero,
    # [0,1] remains valid and can only make the screen less decisive.
    lower = np.maximum(0., _down(numerator_lo / hi))
    upper = np.minimum(1., _up(numerator_hi / np.where(lo > 0., lo, 1.)))
    return lower[..., None], np.where(lo > 0., upper, 1.)[..., None]


def _scores(query, key):
    bounds = _sum_last(_mul(query, key))
    return _down(bounds[0] / 8), _up(bounds[1] / 8)


def squared_norm_batches(rows, gamma, qkv, output, epsilon, theta, *, check):
    """Stream candidate squared-norm bounds; no row identities leave this iterator."""
    if not 2 <= len(rows) <= 2 * TAIL:
        raise ValueError("invalid single-distractor shortlist size")
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        norm = normalized_bounds(rows, gamma, epsilon)
        q, k = [tuple(x.reshape(len(rows), -1, HEAD_WIDTH) for x in _dot(*norm, weight, bias))
                for weight, bias in qkv[:2]]
        v = _project(rows, gamma, *qkv[2], output, epsilon)
        cosine, sine = _rope_intervals(theta, check=check)
        queries = [_rotate(q, cosine[:, pos], sine[:, pos]) for pos in range(POSITIONS)]
        keys = [_rotate(k, cosine[:, pos], sine[:, pos]) for pos in range(POSITIONS)]
        ii, jj = np.where(~np.eye(len(rows), dtype=bool))
        for current in range(1, POSITIONS):
            query = queries[current]
            self_scores = np.stack([_scores(query, key) for key in keys[:current + 1]], axis=-1)
            for earlier in range(current):
                for start in range(0, len(ii), MAX_BATCH_ROWS):
                    check()
                    block = slice(start, start + MAX_BATCH_ROWS)
                    i, j = ii[block], jj[block]
                    scores = self_scores[:, i].copy()
                    scores[..., earlier] = _scores(tuple(x[i] for x in query),
                                                   tuple(x[j] for x in keys[earlier]))
                    mass = _weight(scores, earlier)
                    residual = (rows[i, :2 * HEAD_WIDTH],) * 2
                    for head, projection in enumerate(v):
                        self_v, other_v = (tuple(x[index] for x in projection) for index in (i, j))
                        delta = _sub(other_v, self_v)
                        residual = _add(residual, _add(self_v, _mul(delta, tuple(x[:, head] for x in mass))))
                    lo, hi = residual
                    if not np.isfinite(residual).all():
                        raise ValueError("nonfinite mixed residual arithmetic")
                    yield (_squares_sum(np.maximum(0., np.maximum(lo, -hi)), _down),
                           _squares_sum(np.maximum(abs(lo), abs(hi)), _up))


def discriminate(batches, *, check):
    minimum = np.full(2, np.inf)
    maximum = np.zeros(2)
    count = 0
    for lo, hi in batches:
        check()
        minimum = np.minimum(minimum, (lo.min(), hi.min()))
        maximum = np.maximum(maximum, (lo.max(), hi.max()))
        count += len(lo)
    if not count:
        raise ValueError("empty single-distractor candidate family")
    result = screen((minimum, maximum), error=UPSTREAM_ERROR)
    if any(result["ideal_refusal"].values()):
        status = "refused-ideal"
    elif any(result["refutes_uniform_margin"].values()):
        status = "refused-uniform-error-ball"
    elif result["all_screened_rows_robust"]:
        status = "passes-screened-family-only"
    else:
        status = "inconclusive"
    return {"candidate_count": count, "status": status, **result}


def generated_full_count_control():
    """Dense generated fixture for timing the bounded candidate stage."""
    from examples.benchmarks.openfhe_ckks_continuation import HIDDEN, WIDTH

    rng = np.random.default_rng(42)
    rows = rng.normal(0, .01, (2 * TAIL, HIDDEN))
    qkv = tuple((rng.normal(0, .01, (n, HIDDEN)), rng.normal(0, .01, n))
                for n in (WIDTH, HEAD_WIDTH, HEAD_WIDTH))
    output = rng.normal(0, .01, (WIDTH, WIDTH))
    def check():
        pass

    return discriminate(squared_norm_batches(
        rows, np.ones(HIDDEN), qkv, output, 1e-6, 1e6, check=check,
    ), check=check)


if __name__ == "__main__":
    print(json.dumps(generated_full_count_control(), indent=2))
