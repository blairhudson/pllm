"""Generated-only dense Q/K precision attribution and signed score comparison."""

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


def _projection_stages(rows, steps, source, book, heads):
    matrix, bias = source
    weights = wide._binary32_weights(matrix)
    quantized = weights.values.astype(np.float64) * weights.scales[:, None]
    plans, words, stages = [], [], []
    for row, step in zip(rows, steps, strict=True):
        plan, encoded_bias = wide._plan_row(*(bytes(32),) * 3, weights, bias, step, book, heads=heads)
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
    return plans, words, tuple(zip(*stages, strict=True))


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
    for q_profile, (q_plans, q_words, q_stages) in q.items():
        for k_profile, (k_plans, k_words, k_stages) in k.items():
            q_plan, = q_plans
            reference = _scores(q_stages[0][0], k_stages[0])
            rms = float(np.sqrt(np.mean(reference**2)))
            profiles[f"{q_profile}/{k_profile}"] = {
                "signed_projection_codes": sum(len(codes) for _, codes in (*q_words, *k_words)),
                "bfv_dot_bounds": [max(q_plan.dot_bounds), max(k_plans[0].dot_bounds)],
                "ordered_score_deltas": _attribution(q_stages, k_stages, reference, rms),
                "shifts": {bits: audit._score_profile(q_plan, k_plans, q_words[0], k_words, reference, rms, bits)
                           for bits in (0, 8, 9, 12, 13, 16, 17, 18, 24)},
            }
    return {"fixture": "generated-dense-seed144", "thresholds": audit.SCREENS, "profiles": profiles}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
