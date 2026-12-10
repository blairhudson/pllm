"""Offline CPU-only Qwen layer-0 Q/K source and raw grouped-score audit."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from examples.benchmarks import qwen_bumblebee_clear_diagnostic as clear
from examples.benchmarks import qwen_bumblebee_trained_key as key
from examples.benchmarks import qwen_bumblebee_wide_rope as wide
from pllm.runtime.shared_attention_bounds import signed_qk_code_bound


PROFILE = "pllm.bumblebee.layer0-qk.clear.v1"
RADIX_PROFILE = "pllm.bumblebee.layer0-qk.clear-radix255-activation-weight.v1"
RADIX_FLOORS = (24, 25)
FLOOR_BITS = 16  # Explicit comparison, never an automatic precision fallback.
SCREENS = {"nrmse": 0.01, "max_over_reference_rms": 0.05}
QUERY_HEADS = key.WIDTH // key.DIM
REPEATS = QUERY_HEADS // key.HEADS


def resource_quote(*, radix=False):
    base = clear.resource_quote()
    # Process one projection matrix at a time. Allow six 8-byte matrix
    # equivalents for radix codes/digits, float oracle and expression
    # temporaries, plus 1 MiB for vectors, bounds and attribution stages.
    radix_scratch = (48 * key.WIDTH**2 + key.MIB) if radix else 0
    increment = 32 * key.MIB + radix_scratch
    quote = {**base, "cpu_scratch_bytes": base["cpu_scratch_bytes"] + increment,
             "margin_bytes": base["margin_bytes"] + increment // 4,
             "launch_available_bytes": base["launch_available_bytes"] + increment * 5 // 4}
    if radix:
        quote["radix_cpu_scratch_bytes"] = radix_scratch
    return quote


def _projection_codes(row, plan, encoded_bias, weights, bias):
    digits = plan.codebook.encode(row[None, :])
    words = wide._clear_limb_words(plan, weights.values.astype(np.int64), digits)
    actual = plan.wide_row(0, words, encoded_bias).ravel().view("<i8")
    oracle = wide._scalar_oracle(row, weights, bias, plan.codebook, plan.position, plan.target_scale)
    if actual.tolist() != oracle or any(abs(v) > b for v, b in zip(oracle, plan.wide_bounds, strict=True)):
        raise RuntimeError("clear Q+K signed projection oracle disagreement")
    return actual, oracle


def _float_rope(row, matrix, bias, position):
    projected = (matrix.astype(np.float64) @ row + bias).reshape(-1, key.DIM)
    half = key.DIM // 2
    angle = position / np.power(key.linear.QWEN_THETA, np.arange(half) / half)
    cosine, sine = np.cos(angle), np.sin(angle)
    first, second = projected[:, :half], projected[:, half:]
    return np.concatenate((cosine * first - sine * second, cosine * second + sine * first), axis=1)


def _score_profile(q, keys, q_words, k_words, reference, rms, bits):
    for row in (q, *keys):
        row.validate_scale()
    if any(k.target_scale != keys[0].target_scale for k in keys):
        raise ValueError("clear Q+K resident units changed")
    divisor = 1 << bits
    unit = q.target_scale * keys[0].target_scale
    q_actual, q_oracle = q_words
    certified = []
    projected_scores = []
    increment = []
    increment_bound = []
    if bits and any(max(row.wide_bounds) >= 1 << 62 or row.target_scale.denominator % divisor
                    for row in (q, *keys)):
        return {"status": "truncate_signed_gap_or_scale"}
    for h in range(QUERY_HEADS):
        qs = slice(h * key.DIM, (h + 1) * key.DIM)
        kh = h // REPEATS
        ks = slice(kh * key.DIM, (kh + 1) * key.DIM)
        for k, (k_actual, k_oracle) in zip(keys, k_words, strict=True):
            qb, kb = q.wide_bounds[qs], k.wide_bounds[ks]
            coarse_bounds = [[(bound + divisor - 1) // divisor for bound in lane] for lane in (qb, kb)]
            box = sum(a * b for a, b in zip(*coarse_bounds, strict=True))
            certified.append(box)
            if box < 1 << 63:
                signed_qk_code_bound(*coarse_bounds, accumulator_bits=64)
                actual = int((q_actual[qs] // divisor) @ (k_actual[ks] // divisor))
            else:
                # Refused for ring64. Still measure CPU approximation without wrap.
                actual = sum((int(a) // divisor) * (int(b) // divisor)
                             for a, b in zip(q_actual[qs], k_actual[ks], strict=True))
            unshifted = sum(a * b for a, b in zip(q_oracle[qs], k_oracle[ks], strict=True))
            # Python's signed divmod specifies the scalar oracle, including negative ties.
            oracle = sum(divmod(a, divisor)[0] * divmod(b, divisor)[0]
                         for a, b in zip(q_oracle[qs], k_oracle[ks], strict=True))
            delta = abs(oracle * divisor**2 - unshifted)
            error = (divisor - 1) * (sum(qb) + sum(kb)) + key.DIM * (divisor - 1)**2
            if actual != oracle or abs(oracle) > box or delta > error:
                raise RuntimeError("clear Q+K signed score oracle disagreement")
            projected_scores.append(float(actual * (unit * divisor**2)))
            increment.append(delta)
            increment_bound.append(error)
    metrics = clear._metrics(np.asarray(projected_scores).reshape(reference.shape), reference, rms)
    zero_mismatch = metrics.pop("status", None) == "zero_reference_mismatch"
    accurate = (not zero_mismatch and metrics["nrmse"] <= SCREENS["nrmse"]
                and metrics["max_over_reference_rms"] <= SCREENS["max_over_reference_rms"])
    return {"status": ("ring64_refusal" if max(certified) >= 1 << 63 else
                       "pass" if accurate else "accuracy_refusal"),
            "fp64_pass": accurate, "zero_reference_mismatch": zero_mismatch,
            **metrics, "signed_scores": len(certified),
            "ring64_certified_scores": sum(bound < 1 << 63 for bound in certified),
            "maximum_score_bound": max(certified),
            "maximum_floor_delta": float(max(increment) * unit),
            "maximum_floor_delta_bound": float(max(increment_bound) * unit)}


def _floor_quote(bits):
    lanes = key.WIDTH + len(key.SCHEDULE) * key.CHANNELS
    return {"bits": bits, "lanes": lanes, "one_use_masks": lanes,
            "one_use_carry_products": lanes * (bits - 1), "exchanges_per_cohort": bits,
            "opening_array_bytes_both_directions": lanes * (16 + 32 * (bits - 1))}


def diagnose(x, gamma, key_source, query_source, *, source_sha256):
    source = bytes.fromhex(key._source_digest(source_sha256))
    kw, kb = key_source
    qw, qb = query_source
    x64, _, _, gamma64 = clear._validated_source(x, kw, kb, gamma)
    if (qw.shape != (key.WIDTH, key.WIDTH) or qb.shape != (key.WIDTH,)
            or any(v.dtype != np.float32 or not np.all(np.isfinite(v)) for v in (qw, qb))):
        raise ValueError("invalid clear Q diagnostic source geometry or dtype")
    schedule_id = sha256(repr((PROFILE, key.TOKENS, key.SCHEDULE, len(key.SCHEDULE),
                              FLOOR_BITS)).encode() + source).digest()
    ids = schedule_id, bytes(32), source
    book = wide.codebook("int8", gamma64)
    kweights, qweights = wide._binary32_weights(kw), wide._binary32_weights(qw)
    try:
        planned_keys = tuple(wide._plan_row(*ids, kweights, kb, step, book) for step in key.SCHEDULE)
        q, q_bias = wide.admit_query(*ids, qweights, qb, public_codebook=book)
    except wide.PublicWideRefusal:
        return {"status": "public_projection_certificate_refusal"}
    keys = tuple(plan for plan, _ in planned_keys)
    if any(k.target_scale != keys[0].target_scale for k in keys):
        raise RuntimeError("clear Q+K resident units changed")
    q_words = _projection_codes(x[-1], q, q_bias, qweights, qb)
    k_words = [_projection_codes(row, plan, bias, kweights, kb)
               for row, (plan, bias) in zip(x, planned_keys, strict=True)]
    q_ref = _float_rope(x64[-1], qw, qb, q.position)
    k_ref = [_float_rope(row, kw, kb, plan.position) for row, plan in zip(x64, keys, strict=True)]
    reference = np.array([[q_ref[h] @ k[h // REPEATS] for k in k_ref] for h in range(QUERY_HEADS)])
    rms = float(np.linalg.norm(reference) / np.sqrt(reference.size))
    lanes = key.WIDTH + len(keys) * key.CHANNELS
    return {"schedule_sha256": schedule_id.hex(), "thresholds": SCREENS, "signed_projection_codes": lanes,
            "bfv_dot_bounds": {"q_max": max(q.dot_bounds), "k_max": max(keys[0].dot_bounds),
                               "modulus": key.MODULUS},
            "profiles": {
                "int8-wide-f16": _score_profile(q, keys, q_words, k_words, reference, rms, 0),
                "int8-wide-f16-floor16": _score_profile(q, keys, q_words, k_words, reference, rms, FLOOR_BITS),
            },
             "protected_floor_estimate": _floor_quote(FLOOR_BITS)}


def diagnose_radix(x, gamma, key_source, query_source, *, source_sha256):
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision

    control = diagnose(x, gamma, key_source, query_source, source_sha256=source_sha256)
    source = bytes.fromhex(key._source_digest(source_sha256))
    schedule_id = sha256(repr((RADIX_PROFILE, key.TOKENS, key.SCHEDULE, len(key.SCHEDULE),
                               RADIX_FLOORS)).encode() + source).digest()
    try:
        result = precision.radix_comparison(x, gamma, query_source, key_source, RADIX_FLOORS,
                                            ids=(schedule_id, bytes(32), source))
    except wide.PublicWideRefusal as refusal:
        result = {"status": "public_projection_certificate_refusal", "reason": str(refusal)}
    return {"schedule_sha256": schedule_id.hex(), "thresholds": SCREENS,
            "bfv_modulus": key.MODULUS, "int8_control": control,
            "radix255_activation_weight": result,
            "protected_floor_estimates": [_floor_quote(bits) for bits in RADIX_FLOORS]}


def publish(output, expected_source, *, cache_root, radix=False):
    if radix:
        expected_source = key._source_digest(expected_source)
    quote = resource_quote(radix=radix)
    policy = key._priced_policy(quote["launch_available_bytes"] - quote["reserve_bytes"], quote["reserve_bytes"])

    def run(resources):
        x, gamma, k, q, accounting = key._bounded_checkpoint(
            include_query=True, cache_root=cache_root, expected_source_digest=expected_source,
            whole_file_pins=(key.PUBLISHER_CONFIG_SHA256, key.PUBLISHER_SHARD_SHA256),
        )
        resources.observe()
        evaluate = diagnose_radix if radix else diagnose
        result = evaluate(x, gamma, k, q, source_sha256=accounting["verified_source_sha256"])
        resources.observe()
        return {"profile": RADIX_PROFILE if radix else PROFILE, "model": key.linear.MODEL, "revision": key.linear.REVISION,
                "source": accounting, "resource_quote": quote, **result}

    key._controlled_report(output, policy, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-qk-source-sha256", type=key._source_digest)
    parser.add_argument("--radix255-activation-weight", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    if not args.cache_root.is_absolute() or ".." in args.cache_root.parts:
        parser.error("--cache-root must be an absolute path without parent traversal")
    if args.radix255_activation_weight and args.expected_qk_source_sha256 is None:
        parser.error("--radix255-activation-weight requires --expected-qk-source-sha256")
    publish(args.output, args.expected_qk_source_sha256, cache_root=args.cache_root,
            radix=args.radix255_activation_weight)


if __name__ == "__main__":
    main()
