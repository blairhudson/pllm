"""Checkpoint-free post-RMS inverse-root domain and packed cost comparison."""

import json
import math

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import (
    ROTATION_KEYS, SLOTS, TRAINED_POST_RMS, RoundedArithmetic, _schedule_quote, post_plan,
)
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from pllm.runtime.ckks_normalization import SCALED_ENERGY_RANGE, _INVERSE_RMS
from pllm.runtime.ckks_softmax import polynomial


BROAD_ENERGY = (2**-12, 3 / 4)
CONDITIONAL_ENERGY = (5 / 32, 3 / 4)
RELATIVE_TARGET = 1e-7
PLAN_LIMIT = 128  # provider_probe.cpp: max_packed_operations


def _parameters(domain):
    lower, upper = map(math.sqrt, domain)
    return ((lower + upper) / 2)**2, (upper - lower) / (upper + lower)


def chebyshev_seed(domain, *, tail_target=RELATIVE_TARGET / 2):
    """Return ascending Chebyshev weights with spare approximation allowance."""
    center, ratio = _parameters(domain)
    k, beta, power = 1, 0.5, ratio
    # Energy is center * (1 + 2*ratio*t + ratio**2). Convolve the
    # binomial series at exp(±iθ), where t = cos θ. For k above the
    # truncation degree, beta[j+k] <= beta[k], so the sum of both
    # signed-frequency tails, times sqrt(maximum energy), has this bound.
    tail = 4 * beta * power / math.sqrt(1 - ratio**2)
    while tail > tail_target:
        k += 1
        beta *= (2 * k - 1) / (2 * k)
        power *= ratio
        tail = 4 * beta * power / math.sqrt(1 - ratio**2)
    degree = k - 1
    # beta[j] = binom(2j, j) / 4**j. The omitted convolution is
    # bounded using beta[j] <= 1 and a geometric series.
    terms = 1024
    beta = np.ones(terms + degree)
    j = np.arange(1, len(beta))
    beta[1:] = np.cumprod((2 * j - 1) / (2 * j))
    window = beta[:terms] * ratio**(2 * np.arange(terms))
    coeff = np.array([
        math.fsum(window * beta[k:k + terms]) * (-ratio)**k / math.sqrt(center)
        for k in range(degree + 1)
    ])
    coeff[1:] *= 2
    convolution_tail = 2 * math.sqrt(domain[1] / center) * ratio**(2 * terms) / (
        (1 - ratio**2) * (1 - ratio)
    )
    return coeff, tail + convolution_tail


def inverse_root(a, t, coeff):
    """Evaluate Chebyshev basis with balanced depth and bounded clear intermediates."""
    basis = [None, t]
    negative_t = a.negate(t)
    result = a.multiply_plain(t, float(coeff[1]))
    for k in range(2, len(coeff)):
        half = k // 2
        term = a.multiply(basis[half], basis[k - half])
        term = a.add(term, term)
        term = a.add(term, negative_t) if k % 2 else a.add_plain(term, -1)
        basis.append(term)
        result = a.add(result, a.multiply_plain(term, float(coeff[k])))
    return a.add_plain(result, float(coeff[0]))


def degree_error_floor(domain, degree):
    """Lower bound on the uniform relative error of any degree-d polynomial."""
    center, ratio = _parameters(domain)
    k = degree + 1
    beta = math.comb(2 * k, k) / 4**k
    return math.sqrt(domain[0] / center) * beta * ratio**k


def _sample_errors(domain, bits, coeff):
    low, high = domain
    old_low, old_high = SCALED_ENERGY_RANGE
    # Endpoint-heavy and uniform grids. This checks computation and coefficient
    # rounding at sampled points; the analytic tail addresses unsampled points.
    points = np.linspace(0, 1, 65_537)
    energy = low + (high - low) * np.concatenate((points, (1 - np.cos(np.pi * points)) / 2))
    a = RoundedArithmetic(bits)
    old_error = new_error = 0.0
    for start in range(0, len(energy), SLOTS):
        batch = energy[start:start + SLOTS]
        root = np.sqrt(batch)
        scaled = a.encode(batch)
        t = a.add_plain(a.multiply_plain(scaled, 2 / (high - low)), -(high + low) / (high - low))
        old_t = a.add_plain(a.multiply_plain(scaled, 2 / (old_high - old_low)),
                            -(old_high + old_low) / (old_high - old_low))
        old_error = max(old_error, float(np.max(np.abs(root * polynomial(a, old_t, _INVERSE_RMS) - 1))))
        new_error = max(new_error, float(np.max(np.abs(root * inverse_root(a, t, coeff) - 1))))
    return len(energy), old_error, new_error


def _comparison(domain, bits):
    coeff, tail = chebyshev_seed(domain)
    degree = len(coeff) - 1
    samples, old_error, new_error = _sample_errors(domain, bits, coeff)

    entry = 19
    baseline, baseline_out = post_plan(entry, np.ones(TRAINED_POST_RMS.width), 4, TRAINED_POST_RMS)
    old_poly = PackedSchedule(SLOTS, entry, unary=True)
    old_quote = _schedule_quote(old_poly, polynomial(old_poly, 0, _INVERSE_RMS))
    new_poly = PackedSchedule(SLOTS, entry, unary=True)
    new_quote = _schedule_quote(new_poly, inverse_root(new_poly, 0, coeff))
    extra_drops = old_quote["output_towers"] - new_quote["output_towers"]
    records = len(baseline.records) - old_quote["operations"] + new_quote["operations"]
    return {
        "scaled_energy": list(domain), "degree": degree, "samples": samples,
        "ideal_relative_tail_bound_before_coefficient_rounding": tail,
        "degree_64_relative_error_floor": degree_error_floor(domain, 64),
        "old_max_sampled_relative_error": old_error,
        "candidate_max_sampled_relative_error": new_error,
        "packed_post_rms": {
            "operations": records, "operation_limit": PLAN_LIMIT,
            "extra_tower_drops": extra_drops,
            "input_towers": entry,
            "output_towers": baseline.towers[baseline_out] - extra_drops,
            "additional_rotation_keys": sorted(set(new_quote["logical_rotations"]) - set(ROTATION_KEYS)),
            "additional_relinearization_keys": 0,
        },
    }


def compare(bits=43):
    return {
        "scope": "generated ideal and rounded-slot comparison; no RLWE error or native run",
        "bits_per_slot": bits, "inverse_relative_target": RELATIVE_TARGET,
        "broad": _comparison(BROAD_ENERGY, bits),
        "conditional": _comparison(CONDITIONAL_ENERGY, bits),
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
