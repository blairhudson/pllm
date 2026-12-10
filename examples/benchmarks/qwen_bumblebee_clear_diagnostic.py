"""Pinned layer-0 K/RoPE CPU precision diagnostic; no BFV provider."""

import argparse
from fractions import Fraction
import math
from pathlib import Path

import numpy as np

from examples.benchmarks import qwen_bumblebee_trained_key as key


PROFILE = "pllm.bumblebee.layer0-k.clear.v2"
QMAX = 127
FLOOR_BITS = (-24, 16)
DOMAIN_SLACK = 1 + 2**-16  # Float32 RMSNorm staging slack, checked locally.
SCREENS = {"nrmse": 0.05, "max_over_reference_rms": 0.25, "nrmse_delta": 0.01}
CPU_SCRATCH = 16 * key.MIB


class ProfileRefusal(ValueError):
    """A fixed, publishable profile refusal category."""


def resource_quote():
    source = key.resource_quote()["phase_live_bytes_estimate"]["checkpoint_slice"]
    subtotal = source + CPU_SCRATCH
    margin = (subtotal + 3) // 4
    reserve = 2 << 30
    return {"source_backing_bytes": key.CHECKPOINT_BYTES, "source_phase_bytes": source,
            "cpu_scratch_bytes": CPU_SCRATCH, "margin_bytes": margin, "reserve_bytes": reserve,
            "launch_available_bytes": subtotal + margin + reserve}


def _absmax(values, axis=None):
    return np.max(np.abs(values), axis=axis)


def _codes(values, scales):
    # Explicit float64 division and round-to-nearest ties-to-even, no clipping.
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0):
        raise ProfileRefusal("scale")
    rounded = np.rint(values / scales)
    if not np.all(np.isfinite(rounded)) or np.any(np.abs(rounded) > QMAX):
        raise ProfileRefusal("code_range")
    return rounded.astype(np.int8)


def _adaptive(values):
    maximum = _absmax(values, axis=1)
    return np.where(maximum == 0, 1.0, maximum / QMAX)


def _tables(position):
    angles = [position / key.linear.QWEN_THETA ** (lane / (key.DIM // 2))
              for lane in range(key.DIM // 2)]
    return tuple(np.tile([f(angle) for angle in angles], 2 * key.HEADS) for f in (math.cos, math.sin))


def _bias_bound(bias, scales, floor):
    bounds = [math.ceil(abs(Fraction(float(b))) / (Fraction(floor) * Fraction(float(s))))
              for b, s in zip(bias, scales, strict=True)]
    if max(bounds) > key.MODULUS // 2:
        raise ProfileRefusal("public_wrap")
    return np.array(bounds, dtype=np.int64)


def _plans(weights, scales, bias, floor, minimum):
    extra = _bias_bound(bias, scales, floor)
    try:
        return tuple(key.linear._fixed_point_rotation(
            weights, scales, *_tables(position), key.DIM, extra_bound=extra,
            combined_support=True, minimum_bits=minimum,
        ) for _, position in key.SCHEDULE)
    except ValueError as error:
        if str(error) == "RoPE public coefficient bound exceeds the signed BFV range":
            raise ProfileRefusal("public_wrap") from None
        raise


def _fixed_scale(gamma, maximum=QMAX):
    # Smallest dyadic scale covering the public RMSNorm domain, including slack.
    radius_squared = key.WIDTH * (Fraction(DOMAIN_SLACK) * Fraction(float(_absmax(gamma)))) ** 2
    for exponent in range(FLOOR_BITS[0], FLOOR_BITS[1] + 1):
        step = math.ldexp(1.0, exponent)
        if (maximum * Fraction(step)) ** 2 >= radius_squared:
            return step
    raise ProfileRefusal("scale")


def _restricted_floor(weights, scales, bias):
    # The grid and minimum precision are frozen. Only public data selects a floor.
    for exponent in range(FLOOR_BITS[0], FLOOR_BITS[1] + 1):
        floor = math.ldexp(1.0, exponent)
        try:
            return floor, _plans(weights, scales, bias, floor, 5)
        except ProfileRefusal as error:
            if str(error) != "public_wrap":
                raise
    raise ProfileRefusal("public_wrap")


def _scalar_key(position, lane, x, weights, scales, bias_codes, bits):
    half = key.DIM // 2
    within = lane % key.DIM
    partner = lane - within + (within + half) % key.DIM
    angle = position / key.linear.QWEN_THETA ** ((within % half) / half)
    sine = math.sin(angle) * (-1 if within < half else 1)
    common = max(float(scales[lane]), float(scales[partner]))
    unit = 1 << bits
    return sum(
        (sum(int(a) * int(w) for a, w in zip(x, weights[index], strict=True)) + int(bias_codes[index]))
        * round(factor * float(scales[index]) / common * unit)
        for index, factor in ((lane, math.cos(angle)), (partner, sine))
    )


def _rotated(row, position):
    cosine, sine = _tables(position)
    heads = row.reshape(key.HEADS, key.DIM)
    left, right = np.split(heads, 2, axis=1)
    partner = np.concatenate((right, -left), axis=1).ravel()
    return cosine * row - sine * partner


def _float_reference(x, weights, bias):
    weight_rows = weights.tolist()
    bias_values = bias.tolist()
    rows = []
    for activation, (_, position) in zip(x.tolist(), key.SCHEDULE, strict=True):
        projection = [math.fsum(a * v for a, v in zip(activation, w, strict=True)) + b
                      for w, b in zip(weight_rows, bias_values, strict=True)]
        row = []
        for lane, value in enumerate(projection):
            half = key.DIM // 2
            base, within = divmod(lane, key.DIM)
            other = base * key.DIM + (within + half) % key.DIM
            angle = position / key.linear.QWEN_THETA ** ((within % half) / half)
            sine = math.sin(angle) if within >= half else -math.sin(angle)
            row.append(math.fsum((math.cos(angle) * value, sine * projection[other])))
        rows.append(row)
    return np.array(rows, dtype=np.float64)


def _metrics(actual, reference, rms):
    error = np.abs(actual - reference)
    maximum = float(np.max(error))
    if not math.isfinite(maximum) or not math.isfinite(rms):
        raise RuntimeError("nonfinite clear accuracy calculation")
    if rms == 0:
        if maximum != 0:
            return {"status": "zero_reference_mismatch", "max_abs_error": maximum}
        return {"nrmse": 0.0, "max_over_reference_rms": 0.0}
    metrics = {"nrmse": float(np.linalg.norm(error) / math.sqrt(error.size) / rms),
               "max_over_reference_rms": maximum / rms}
    if not all(math.isfinite(value) for value in metrics.values()):
        raise RuntimeError("nonfinite clear accuracy calculation")
    return metrics


def _screen(actual, reference, rms, baseline):
    metrics = _metrics(actual, reference, rms)
    if (metrics.get("status") == "zero_reference_mismatch" or metrics["nrmse"] > SCREENS["nrmse"]
            or metrics["max_over_reference_rms"] > SCREENS["max_over_reference_rms"]
            or (rms != 0 and metrics["nrmse"] > baseline["nrmse"] + SCREENS["nrmse_delta"])):
        raise ProfileRefusal("accuracy")
    return metrics


def _evaluate(x, w, bias, weights, scales, activation_scales, floor, plans, reference, rms, baseline):
    if np.any(activation_scales < floor):
        raise ProfileRefusal("underfloor")
    codes = _codes(x, activation_scales[:, None])
    bias_limit = _bias_bound(bias, scales, floor)
    actual = np.empty_like(reference)
    parts = np.zeros(4)
    quant_w = weights * scales[:, None]
    for row, ((_, position), (rotation, output_scale, _, bits, bound)) in enumerate(
            zip(key.SCHEDULE, plans, strict=True)):
        diagonal, cross, partner = rotation
        raw_scale = activation_scales[row] * scales
        a = Fraction(float(activation_scales[row]))
        rounded = [round(Fraction(float(b)) / (a * Fraction(float(s))))
                   for b, s in zip(bias, scales, strict=True)]
        if any(abs(code) > limit for code, limit in zip(rounded, bias_limit.tolist(), strict=True)):
            raise ProfileRefusal("bias_code")
        bias_codes = np.array(rounded, dtype=np.int64)
        projection = weights.astype(np.int64) @ codes[row].astype(np.int64) + bias_codes
        signed = diagonal * projection + cross * projection[partner]
        if np.any(np.abs(signed) > bound) or np.any(2 * np.abs(signed) >= key.MODULUS):
            raise RuntimeError("clear RoPE signed certificate disagreement")
        expected = [_scalar_key(position, lane, codes[row], weights, scales, bias_codes, bits)
                    for lane in range(key.CHANNELS)]
        if not np.array_equal(signed, expected):
            raise RuntimeError("clear RoPE integer oracle disagreement")
        actual[row] = signed * output_scale * activation_scales[row]

        quant_x = codes[row] * activation_scales[row]
        activation_error = (quant_x - x[row]) @ w.T
        weight_error = quant_x @ (quant_w - w).T
        bias_error = bias_codes * raw_scale - bias
        rotation_error = actual[row] - _rotated(projection * raw_scale, position)
        parts = np.maximum(parts, [_absmax(_rotated(e, position))
                                  for e in (activation_error, weight_error, bias_error)] + [_absmax(rotation_error)])
    metrics = _screen(actual, reference, rms, baseline)
    return {"status": "pass", **metrics, "exact_codes": actual.size,
            "fraction_bits": [plan[3] for plan in plans],
            "max_abs_error_parts": dict(zip(("activation", "weight", "bias", "rotation"), parts.tolist(), strict=True))}


def _validated_source(x, w, bias, gamma):
    rows = len(key.SCHEDULE)
    if (x.shape != (rows, key.WIDTH) or w.shape != (key.CHANNELS, key.WIDTH)
            or bias.shape != (key.CHANNELS,) or gamma.shape != (key.WIDTH,)
            or any(v.dtype != np.float32 or not np.all(np.isfinite(v)) for v in (x, w, bias, gamma))):
        raise ValueError("invalid clear diagnostic source geometry or dtype")
    x, w, bias, gamma = (v.astype(np.float64) for v in (x, w, bias, gamma))
    active = gamma != 0
    if (np.any(x[:, ~active] != 0)
            or np.any(np.sum((x[:, active] / gamma[active]) ** 2, axis=1) > key.WIDTH * DOMAIN_SLACK**2)):
        raise ValueError("clear diagnostic input outside RMSNorm domain")
    return x, w, bias, gamma


def _references(x, w, bias):
    scales = _adaptive(w)
    weights = _codes(w, scales[:, None])
    adaptive = _adaptive(x)
    quant_x = _codes(x, adaptive[:, None]) * adaptive[:, None]
    quant_w = weights * scales[:, None]
    reference = _float_reference(x, w, bias)
    comparator = np.array([_rotated(row, position)
                           for row, (_, position) in zip(quant_x @ quant_w.T + bias, key.SCHEDULE, strict=True)])
    rms = float(np.linalg.norm(reference) / math.sqrt(reference.size))
    baseline = _metrics(comparator, reference, rms)
    return weights, scales, adaptive, reference, rms, baseline


def diagnose(x, w, bias, gamma):
    x, w, bias, gamma = _validated_source(x, w, bias, gamma)
    rows = len(key.SCHEDULE)
    weights, scales, adaptive, reference, rms, baseline = _references(x, w, bias)
    profiles = {}
    for name in ("fixed", "restricted"):
        try:
            if name == "fixed":
                floor = _fixed_scale(gamma)
                plans = _plans(weights, scales, bias, floor, 4)
                local_scales = np.full(rows, floor)
            else:
                floor, plans = _restricted_floor(weights, scales, bias)
                # A zero row is valid at the floor; its codes are exactly zero.
                local_scales = np.where(_absmax(x, axis=1) == 0, floor, adaptive)
            profiles[name] = {"public_scale_floor": floor, **_evaluate(
                x, w, bias, weights, scales, local_scales, floor, plans, reference, rms, baseline,
            )}
        except ProfileRefusal as error:
            profiles[name] = {"status": str(error)}
    return {"profile": PROFILE, "shape": [1, key.HEADS, rows, key.DIM], "thresholds": SCREENS,
            "nrmse_delta_available": rms != 0, "high_precision_q8": baseline, "profiles": profiles}


def publish(output, source_digest, evaluate):
    quote = resource_quote()
    policy = key._priced_policy(quote["launch_available_bytes"] - quote["reserve_bytes"], quote["reserve_bytes"])

    def run(resources):
        x, w, bias, accounting, gamma = key._bounded_checkpoint(
            expected_source_digest=source_digest, include_norm=True,
        )
        resources.observe()
        report = evaluate(x, w, bias, gamma)
        resources.observe()
        return {**report, "model": key.linear.MODEL, "revision": key.linear.REVISION,
                "source_sha256": accounting["verified_source_sha256"], "resource_quote": quote}

    key._controlled_report(output, policy, run)


def main(*, evaluate=diagnose, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", type=key._source_digest, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    publish(args.output, args.expected_source_sha256, evaluate)


if __name__ == "__main__":
    main()
