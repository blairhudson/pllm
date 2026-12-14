"""Generated comparison after the all-vocabulary repeated-token refusal."""

import json
import math
from functools import reduce
from struct import unpack_from

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import (
    ROTATION_KEYS, SLOTS, TRAINED_POST_RMS, TWO_DECODE_SHAPES, RoundedArithmetic,
    _schedule_quote, mean_centered_attention_context, post_plan, quote_control,
)
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_post_rms_domain_control import (
    BROAD_ENERGY, PLAN_LIMIT, RELATIVE_TARGET, chebyshev_seed, degree_error_floor, inverse_root,
)
from examples.benchmarks.openfhe_refresh_roles import refresh_memory_quote
from pllm.runtime.ckks_normalization import _INVERSE_RMS, packed_rms_norm
from pllm.runtime.ckks_softmax import polynomial


# Outward extremes from the retained aggregate report, not a mixed-token bound.
REPEATED_ENERGY = (0.00820101186486782, 0.15343230338419195)
UPSTREAM_L2_MARGIN = 1e-3
REPEATED_CONTROL = (1 / 128, 5 / 32)


def inflate_energy(domain, margin):
    """Energy enclosure for a perturbation with the given residual L2 bound."""
    profile = TRAINED_POST_RMS
    floor = profile.epsilon * profile.gain**2
    increment = margin * profile.gain / math.sqrt(profile.width)
    lower, upper = (math.sqrt(max(0, energy - floor)) for energy in domain)
    return floor + max(0, lower - increment)**2, floor + (upper + increment)**2


def blocked_chebyshev(a, t, coeff, *, output_gain=1, coefficient_limit=math.inf):
    """Factor Chebyshev blocks, scaling weights while preserving the basis recurrence."""
    if (type(output_gain) is not int or output_gain < 1 or output_gain.bit_count() != 1
            or not coefficient_limit >= 1):
        raise ValueError("invalid blocked Chebyshev gain or coefficient limit")
    basis = {1: t}
    negative_t = a.negate(t)

    def term(k):
        if k not in basis:
            half = k // 2
            product = a.multiply(term(half), term(k - half))
            doubled = a.add(product, product)
            basis[k] = a.add(doubled, negative_t) if k % 2 else a.add_plain(doubled, -1.0)
        return basis[k]

    def bounded_weight(weight):
        weight *= output_gain
        if not math.isfinite(weight):
            raise ValueError("nonfinite blocked Chebyshev weight")
        if abs(weight) <= coefficient_limit:
            return weight, False
        half = weight / 2
        if abs(half) > coefficient_limit:
            raise ValueError("blocked Chebyshev weight exceeds one dyadic split")
        return half, True

    def add_weight(value, weight):
        weight, split = bounded_weight(weight)
        value = a.add_plain(value, weight)
        return a.add_plain(value, weight) if split else value

    def multiply_weight(value, weight):
        weight, split = bounded_weight(weight)
        value = a.multiply_plain(value, weight)
        return a.add(value, value) if split else value

    def block_sum(weights):
        degree = len(weights) - 1
        if degree < 4:
            terms = (multiply_weight(term(k), weight) for k, weight in enumerate(weights[1:], 1))
            return add_weight(reduce(a.add, terms), weights[0])
        m = 1 << (degree.bit_length() - 1)
        low = weights[:m].copy()
        high = weights[m:].copy()
        for k in range(1, len(high)):
            low[m - k] -= high[k]
            high[k] *= 2
        low_sum = block_sum(low)
        if len(high) == 1:
            product = multiply_weight(term(m), high[0])
        else:
            high_sum = block_sum(high)
            product = a.multiply(term(m), high_sum)
        return a.add(low_sum, product)

    return block_sum(coeff)


def newton_seed(domain, rounds):
    # |u' - 1| <= e²(3+e)/2 for |u-1| <= e, u = sqrt(energy)*p.
    seed_target = RELATIVE_TARGET / 2
    for _ in range(rounds):
        seed_target = math.sqrt(seed_target / 2)
    coeff, bound = chebyshev_seed(domain, tail_target=seed_target)
    for _ in range(rounds):
        bound = bound**2 * (3 + bound) / 2
    return coeff, bound


def refine(a, initial, half_energy, rounds):
    value = initial
    for _ in range(rounds):
        square = a.multiply(value, value)
        correction = a.add_plain(a.negate(a.multiply(half_energy, square)), 1.5)
        value = a.multiply(value, correction)
    return value


def replacement_plan(evaluate, domain, rounds, entry, gamma, rows):
    """Build the generated replacement with the same packing as post_plan."""
    profile = TRAINED_POST_RMS
    plan, old_out = post_plan(entry, gamma, rows, profile)
    old = PackedSchedule(SLOTS, entry - 2, unary=True)
    polynomial(old, 0, _INVERSE_RMS)
    # Keep the shared reduction and final gamma mask; replace the affine
    # coordinate and polynomial between them in this generated plan only.
    gamma = np.frombuffer(plan.records[-1], dtype="<f8", offset=6)
    scaled = unpack_from("<HHH", plan.records[-2])[1]
    prefix_len = len(plan.records) - len(old.records) - 4
    assert unpack_from("<HHH", plan.records[prefix_len]) == (3, prefix_len, 0)
    assert plan.towers[scaled] == entry and plan.towers[prefix_len] == entry - 1
    old_bytes = len(plan.encode(old_out, output_towers=entry - 9))
    del plan.records[prefix_len:]
    del plan.towers[prefix_len + 1:]
    active = np.tile(np.arange(profile.row_stride) < rows, profile.width)
    low, high = domain
    eps = profile.epsilon * profile.gain**2
    t = plan.add_plain(
        plan.multiply_plain(prefix_len, active * (2 / ((high - low) * profile.width))),
        active * ((2 * eps - high - low) / (high - low)),
    )
    half_energy = None
    if rounds:
        half_energy = plan.add_plain(plan.multiply_plain(prefix_len, active * (0.5 / profile.width)),
                                     active * (0.5 * eps))
    inverse = evaluate(plan, t, half_energy)
    weighted = plan.multiply_plain(plan.multiply(scaled, inverse), gamma)
    return plan, weighted, old_bytes


def _cost(evaluate, domain, rounds, entry):
    plan, weighted, old_bytes = replacement_plan(
        evaluate, domain, rounds, entry, np.ones(TRAINED_POST_RMS.width), 4,
    )
    quote = _schedule_quote(plan, weighted)
    output = quote["output_towers"]
    return {
        "operations": quote["operations"], "operation_limit": PLAN_LIMIT,
        "input_towers": entry, "output_towers": output, "terminal_towers": output - 8,
        "additional_rotation_keys": [], "additional_relinearization_keys": 0,
        "peak_live_towers": quote["live_towers"],
        "current_native_post_live_tower_limit": 195,
        "public_plan_bytes_delta_per_phase": quote["plan_bytes"] - old_bytes,
    }


def _candidate(domain, circuit, bits, *, rounds=0):
    coeff, bound = newton_seed(domain, rounds)

    def evaluate(a, t, half_energy):
        result = circuit(a, t, coeff)
        return refine(a, result, half_energy, rounds)

    low, high = domain
    grid = np.linspace(0, 1, 16_385)
    energy = low + (high - low) * np.concatenate((grid, (1 - np.cos(np.pi * grid)) / 2))
    if domain == REPEATED_CONTROL:
        inflated = inflate_energy(REPEATED_ENERGY, UPSTREAM_L2_MARGIN)
        energy = np.concatenate((energy, REPEATED_ENERGY, inflated))
    a = RoundedArithmetic(bits)
    error = 0.0
    for start in range(0, len(energy), SLOTS):
        batch = energy[start:start + SLOTS]
        encoded = a.encode(batch)
        t = a.add_plain(a.multiply_plain(encoded, 2 / (high - low)), -(high + low) / (high - low))
        half_energy = a.multiply_plain(encoded, 0.5) if rounds else None
        result = evaluate(a, t, half_energy)
        error = max(error, float(np.max(np.abs(result * np.sqrt(batch) - 1))))
    return {
        "seed_degree": len(coeff) - 1, "newton_rounds": rounds, "samples": len(energy),
        "ideal_relative_bound_before_coefficient_rounding": bound,
        "max_sampled_relative_error": error,
        "packed_post_rms": _cost(evaluate, domain, rounds, 19 if bits == 43 else 20),
    }


def _provisional_budget(post):
    """Adjust dominant stages in the existing trained-continuation quote for Q54."""
    baseline = quote_control(43, trained=True)
    q = 54
    live = []
    attention_live = []
    for phase, (rows, _) in enumerate(TWO_DECODE_SHAPES):
        norm = PackedSchedule(SLOTS, q, unary=True)
        out = packed_rms_norm(
            norm, 0, np.ones(896), active_rows=rows, row_stride=4, epsilon=1e-6,
            input_gain=64, rotation_keys=ROTATION_KEYS,
        )
        live.append(_schedule_quote(norm, out)["live_towers"])
        attention = PackedSchedule(SLOTS, norm.towers[out] - 2, value_towers=q - 30)
        context = mean_centered_attention_context(attention, 0, 1, 2, ordinal=phase, shapes=TWO_DECODE_SHAPES)
        assert attention.towers[context] - 1 == post["input_towers"]
        attention_live.append(_schedule_quote(attention, context)["live_towers"])
    assert post["peak_live_towers"] < max(live)
    tower_bytes = (1 << 17) * 8
    key_bytes = 4 * (q + 20) * tower_bytes
    live_allowance = max(live) + 2 * post["terminal_towers"] + (q - 11) + (q - 30) + q
    old_owners = baseline["phase_owners_bytes"]["evaluation"]
    evaluation_delta = (
        8 * (key_bytes - baseline["coefficient_bytes_per_key"])
        + 2 * live_allowance * tower_bytes - old_owners["live_ciphertext_coefficients"]
    )
    memory = refresh_memory_quote(
        baseline["memory"]["rss_basis_bytes"] + evaluation_delta,
        baseline["memory"]["payload_allowance_bytes"]
        + 2 * len(TWO_DECODE_SHAPES) * post["public_plan_bytes_delta_per_phase"],
    )
    return {
        "status": "provisional same-owner model; reprice and measure before native admission",
        "bytes_per_key": key_bytes, "max_stage_key_count": 7, "spool_coefficient_bytes": 9 * key_bytes,
        "live_tower_allowance": live_allowance,
        "input_norm_peak_live_towers": max(live),
        "attention_peak_live_towers": max(attention_live),
        "estimated_peak_bytes": memory["estimated_peak_bytes"],
        "estimated_launch_available_bytes": max(
            baseline["memory"]["launch_available_bytes"],
            memory["launch_available_bytes"] + baseline["key_spool"]["cache_allowance_bytes"],
        ),
    }


def compare():
    blocked_42 = _candidate(REPEATED_CONTROL, blocked_chebyshev, 42)
    # ||gain*x/sqrt(E)||₂ <= sqrt(width), so relative inverse error
    # transfers directly to normalized output L2 divided by sqrt(width).
    width_root = math.sqrt(TRAINED_POST_RMS.width)
    bound = blocked_42["ideal_relative_bound_before_coefficient_rounding"]
    inflated = inflate_energy(REPEATED_ENERGY, UPSTREAM_L2_MARGIN)
    return {
        "scope": "generated rounded-slot control, not native accuracy or mixed-token certification",
        "target": RELATIVE_TARGET,
        "repeated_ideal_energy": REPEATED_ENERGY,
        "assumed_upstream_residual_l2": UPSTREAM_L2_MARGIN,
        "repeated_inflated_energy": inflated,
        "repeated_control_energy": REPEATED_CONTROL,
        "degree_16_ideal_relative_error_floor": degree_error_floor(REPEATED_CONTROL, 16),
        "repeated_balanced_43": _candidate(REPEATED_CONTROL, inverse_root, 43),
        "repeated_blocked_43": _candidate(REPEATED_CONTROL, blocked_chebyshev, 43),
        "repeated_blocked_42": blocked_42,
        "repeated_blocked_42_ideal_normalized_l2_bound_per_unit_max_gamma": width_root * bound,
        "upstream_l2_margin_normalized_l2_bound_per_unit_max_gamma": (
            TRAINED_POST_RMS.gain * UPSTREAM_L2_MARGIN / math.sqrt(inflated[0])
        ),
        "repeated_blocked_42_provisional_budget": _provisional_budget(blocked_42["packed_post_rms"]),
        "repeated_newton_42": [_candidate(REPEATED_CONTROL, blocked_chebyshev, 42, rounds=n) for n in (1, 2)],
        "public_box_control_energy": BROAD_ENERGY,
        "inflated_public_box_from_prior_ideal_bound": inflate_energy(
            (0.00025599999999999993, 0.7052141270091181), UPSTREAM_L2_MARGIN,
        ),
        "public_box_blocked_42": _candidate(BROAD_ENERGY, blocked_chebyshev, 42),
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
