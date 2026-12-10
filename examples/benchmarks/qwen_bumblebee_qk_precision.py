"""Generated-only dense Q/K precision attribution and signed score comparison."""

from dataclasses import dataclass
import json

import numpy as np

from examples.benchmarks import qwen_bumblebee_clear_diagnostic as clear
from examples.benchmarks import qwen_bumblebee_clear_qk as audit
from examples.benchmarks import qwen_bumblebee_trained_key as key
from examples.benchmarks import qwen_bumblebee_wide_rope as wide


def _fixture():
    rng = np.random.default_rng(144)
    gamma = np.ones(key.WIDTH, dtype=np.float32)
    gamma[0] = 1.5
    rows = rng.standard_normal((5, key.WIDTH))
    rows = (rows / np.sqrt(np.mean(rows**2, axis=1, keepdims=True)) * gamma).astype(np.float32)
    source = tuple((rng.normal(0, 0.06, (heads * key.DIM, key.WIDTH)).astype(np.float32),
                    rng.normal(0, 0.1, heads * key.DIM).astype(np.float32))
                   for heads in (audit.QUERY_HEADS, key.HEADS))
    return rows, gamma, source


def _scores(query, keys):
    return np.stack([np.sum(query * k[np.arange(audit.QUERY_HEADS) // audit.REPEATS], axis=1)
                     for k in keys], axis=1)


@dataclass(frozen=True)
class ClearRadixWeights:
    values: np.ndarray
    scales: np.ndarray


def _radix_weights(matrix):
    limit = wide.PROFILES["radix255"]
    if matrix.ndim != 2 or matrix.dtype != np.float32 or not np.all(np.isfinite(matrix)):
        raise ValueError("clear radix weights require a finite binary32 matrix")
    maxima = np.max(np.abs(matrix), axis=1)
    scales = np.where(maxima == 0, np.float32(1), maxima / limit)
    if np.any(~np.isfinite(scales) | (scales <= 0)):
        raise ValueError("invalid clear radix weight unit")
    codes = np.rint(matrix.astype(np.float64) / scales[:, None]).astype(np.int32)
    codes.flags.writeable = scales.flags.writeable = False
    return ClearRadixWeights(codes, scales)


def _radix_dot_bounds(weight_digits):
    bounds = tuple(tuple(map(int, 127 * np.abs(digit.astype(np.int64)).sum(axis=1)))
                   for digit in weight_digits)
    if any(2 * max(lane_bounds) >= key.MODULUS for lane_bounds in bounds):
        raise wide.PublicWideRefusal("radix limb dot exceeds signed BFV range")
    return bounds


def _radix_dot_words(digits, weight_digits, bounds):
    """Clear model of centering each of four products before recombination."""
    raw = np.zeros(len(bounds[0]), dtype=np.int64)
    for a, activation in enumerate(digits):
        for w, matrix in enumerate(weight_digits):
            dot = matrix @ activation.astype(np.int64)
            if np.any(np.abs(dot) > bounds[w]):
                raise RuntimeError("radix limb dot exceeds its certificate")
            residue = dot % key.MODULUS
            centered = np.where(2 * residue < key.MODULUS, residue, residue - key.MODULUS)
            if not np.array_equal(centered, dot):
                raise RuntimeError("radix limb does not survive signed centering")
            raw += centered * wide.RADIX ** (a + w)
    return raw


def _radix_projection(row, plan, encoded_bias, weights, bias, weight_digits, bounds, raw_bounds):
    digits = plan.codebook.encode(row[None, :])
    raw = _radix_dot_words(digits, weight_digits, bounds)
    activation = np.rint(row.astype(np.float64) / float(plan.input_scale)).astype(np.int64)
    if (not np.array_equal(raw, weights.values.astype(np.int64) @ activation)
            or np.any(np.abs(raw) > raw_bounds)):
        raise RuntimeError("radix recombined dot disagrees with the full-word oracle or bound")
    actual = plan.wide_row(0, raw.view("<u8"), encoded_bias).ravel().view("<i8")
    oracle = wide._scalar_oracle(row, weights, bias, plan.codebook, plan.position, plan.target_scale)
    if actual.tolist() != oracle or any(abs(v) > b for v, b in zip(oracle, plan.wide_bounds, strict=True)):
        raise RuntimeError("radix signed projection oracle disagreement")
    return actual, oracle


def _projection_stages(rows, steps, source, book, heads, *, radix_weights=False, ids=(bytes(32),) * 3):
    matrix, bias = source
    weights = _radix_weights(matrix) if radix_weights else wide._binary32_weights(matrix)
    quantized = weights.values.astype(np.float64) * weights.scales[:, None]
    if radix_weights:
        if book.profile != "radix255":
            raise ValueError("two-by-two reference requires radix activation digits")
        weight_digits = tuple(digit.astype(np.int64) for digit in wide._radix_digits(weights.values))
        limb_bounds = _radix_dot_bounds(weight_digits)
        digit_bounds = tuple(map(max, zip(*limb_bounds, strict=True)))
        raw_bounds = wide.PROFILES[book.profile] * np.abs(weights.values.astype(np.int64)).sum(axis=1)
    plans, words, stages = [], [], []
    for row, step in zip(rows, steps, strict=True):
        if radix_weights:
            plan, encoded_bias = wide._plan_rotation(
                *ids, weights, bias, step, book, heads, digit_bounds, tuple(map(int, raw_bounds)))
            words.append(_radix_projection(
                row, plan, encoded_bias, weights, bias, weight_digits, limb_bounds, raw_bounds))
        else:
            plan, encoded_bias = wide._plan_row(*ids, weights, bias, step, book, heads=heads)
            words.append(audit._projection_codes(row, plan, encoded_bias, weights, bias))
        plans.append(plan)
        activation = np.rint(row.astype(np.float64) / float(book.scale)) * float(book.scale)
        rounded_bias = encoded_bias * (float(book.scale) * weights.scales.astype(np.float64))
        stages.append((
            audit._float_rope(row.astype(np.float64), matrix, bias, plan.position),
            audit._float_rope(activation, matrix, bias, plan.position),
            audit._float_rope(activation, quantized, bias, plan.position),
            audit._float_rope(activation, quantized, rounded_bias, plan.position),
            words[-1][0].reshape(heads, key.DIM) * float(plan.target_scale),
        ))
    counts = {"limb_dot_bounds": [max(bounds) for bounds in limb_bounds],
              "recombined_dot_bound": int(max(raw_bounds))} if radix_weights else {}
    return plans, words, tuple(zip(*stages, strict=True)), counts


def _attribution(q_stages, k_stages, reference, rms):
    """Ordered score deltas; vector deltas telescope, their norms do not."""
    result = {}
    q, = q_stages[0]
    k = k_stages[0]
    previous = reference
    for i, step in enumerate(("activation", "weight", "bias", "f16_rope"), start=1):
        (q_next,) = q_stages[i]
        k_next = k_stages[i]
        q_changed = _scores(q_next, k)
        both_changed = _scores(q_next, k_next)
        result[step] = {
            "q_delta_nrmse": clear._metrics(q_changed, previous, rms)["nrmse"],
            "k_delta_nrmse": clear._metrics(both_changed, q_changed, rms)["nrmse"],
            "cumulative_error": clear._metrics(both_changed, reference, rms),
        }
        q, k, previous = q_next, k_next, both_changed
    return result


def run():
    rows, gamma, (q_source, k_source) = _fixture()
    q = {}
    k = {}
    for profile in wide.PROFILES:
        book = wide.codebook(profile, gamma)
        q[profile] = _projection_stages(rows[-1:], key.SCHEDULE[-1:], q_source, book, audit.QUERY_HEADS)
        k[profile] = _projection_stages(rows, key.SCHEDULE, k_source, book, key.HEADS)
    profiles = {}
    for q_profile, q_stages in q.items():
        for k_profile, k_stages in k.items():
            profiles[f"{q_profile}/{k_profile}"] = _compare(q_stages, k_stages, (0, 8, 9, 12, 13, 16, 17, 18, 24))
    book = wide.codebook("radix255", gamma)
    # Dyadic rescaling leaves K's relative precision unchanged and exercises
    # independent units, rather than accidentally testing a common Q/K unit.
    k_rescaled = tuple(array * np.float32(.5) for array in k_source)
    q_radix = _projection_stages(rows[-1:], key.SCHEDULE[-1:], q_source, book, audit.QUERY_HEADS, radix_weights=True)
    k_radix = _projection_stages(rows, key.SCHEDULE, k_rescaled, book, key.HEADS, radix_weights=True)
    profiles["radix255-activation-weight"] = _compare(q_radix, k_radix, (0, 23, 24, 25, 26, 29))
    return {"fixture": "generated-dense-seed144", "thresholds": audit.SCREENS, "profiles": profiles}


def radix_comparison(rows, gamma, query, keys, shifts, *, ids):
    """Use unchanged source matrices and keep Q/K units internal to scoring."""
    book = wide.codebook("radix255", gamma)
    q = _projection_stages(rows[-1:], key.SCHEDULE[-1:], query, book, audit.QUERY_HEADS,
                           radix_weights=True, ids=ids)
    k = _projection_stages(rows, key.SCHEDULE, keys, book, key.HEADS, radix_weights=True, ids=ids)
    return _compare(q, k, shifts, include_units=False)


def _compare(q, k, shifts, *, include_units=True):
    (q_plan,), (q_words,), q_stages, q_bounds = q
    k_plans, k_words, k_stages, k_bounds = k
    reference = _scores(q_stages[0][0], k_stages[0])
    rms = float(np.sqrt(np.mean(reference**2)))
    report = {
        "signed_projection_codes": sum(len(codes) for _, codes in (q_words, *k_words)),
        "bfv_dot_bounds": [max(q_plan.dot_bounds), max(k_plans[0].dot_bounds)],
        "maximum_wide_bounds": [max(q_plan.wide_bounds), max(max(row.wide_bounds) for row in k_plans)],
        "q_radix_bounds": q_bounds,
        "k_radix_bounds": k_bounds,
        "ordered_score_deltas": _attribution(q_stages, k_stages, reference, rms),
        "shifts": {bits: audit._score_profile(q_plan, k_plans, q_words, k_words, reference, rms, bits)
                   for bits in shifts},
    }
    if include_units:
        report["inverse_units"] = [q_plan.target_scale.denominator, k_plans[0].target_scale.denominator]
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
