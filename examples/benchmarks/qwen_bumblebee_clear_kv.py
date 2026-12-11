"""CPU-only diagnostic for the distinct ordered BumbleBee K+V selection."""

import argparse
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np

from examples.benchmarks import qwen_bumblebee_clear_diagnostic as clear
from examples.benchmarks import qwen_bumblebee_qk_precision as precision
from examples.benchmarks import qwen_bumblebee_trained_key as key
from examples.benchmarks import qwen_bumblebee_wide_rope as wide


PROFILE = "pllm.bumblebee.layer0-kv.clear-radix255-floor25.v1"
SCREENS = {"nrmse": 0.01, "max_over_reference_rms": 0.05}


def _scalar_value_codes(rows, matrix, bias, activation_unit):
    """Full-word Python integer oracle, independent of admitted limbs and coefficients."""
    scales = [Fraction(float(np.float32(float(np.max(np.abs(lane))) / 32512 or 1.0))) for lane in matrix]
    largest = max(scales)
    envelope = Fraction(1)
    while envelope < largest:
        envelope *= 2
    while envelope / 2 >= largest:
        envelope /= 2
    inverse = (1 << 16) / (activation_unit * envelope) / (1 << 25)
    if inverse.denominator != 1 or inverse <= 0:
        raise RuntimeError("scalar V oracle has no integral floor25 inverse unit")
    lanes = []
    for weights, source_bias, scale in zip(matrix, bias, scales, strict=True):
        lane_unit = activation_unit * scale
        lanes.append((
            [round(Fraction(float(w)) / scale) for w in weights],
            round(Fraction(float(source_bias)) / lane_unit),
            round(lane_unit * inverse * (1 << 25)),
        ))
    codes = []
    for row in rows:
        words = [round(Fraction(float(a)) / activation_unit) for a in row]
        codes.append([
            divmod((sum(a * w for a, w in zip(words, weights, strict=True)) + b) * diagonal, 1 << 25)[0]
            for weights, b, diagonal in lanes
        ])
    return codes, inverse.numerator


def _certified_codes(x, projection):
    weights, bindings, _, _, _, _, _ = projection
    planes = tuple(p.astype(np.int64) for p in bindings[0].bfv_weight_planes(weights))
    raw_bounds = wide.PROFILES["radix255"] * np.abs(weights.values.astype(np.int64)).sum(axis=1)
    if not np.array_equal(planes[0] + wide.RADIX * planes[1], weights.values):
        raise RuntimeError("BFV digit weights disagree with admitted full words")
    if np.any(raw_bounds >= 1 << 63):
        raise RuntimeError("recombined raw bound exceeds signed ring64")
    bounds = tuple(tuple(map(int, 127 * np.abs(plane).sum(axis=1))) for plane in planes)
    if any(row.weight_limb_bounds != bounds for row in bindings) or any(
            2 * b >= key.MODULUS for plane in bounds for b in plane):
        raise RuntimeError("BFV product exceeds its signed bound")
    actual = []
    full_weights = weights.values.astype(np.int64)
    for row, (binding, digits), bias in zip(x, projection[-1], projection[5], strict=True):
        dot = precision._radix_dot_words(digits, planes, binding.weight_limb_bounds)
        activation = np.rint(row.astype(np.float64) / float(binding.input_scale)).astype(np.int64)
        if (not np.array_equal(digits[0] + wide.RADIX * digits[1].astype(np.int64), activation)
                or not np.array_equal(dot, full_weights @ activation)
                or np.any(np.abs(dot) > raw_bounds)):
            raise RuntimeError("radix recombination disagrees with full words or signed raw bound")
        words = binding.wide_row(0, dot.view("<u8"), bias).ravel().view("<i8")
        codes = words >> wide.RADIX_FLOOR_BITS
        if any(abs(int(w)) > bound or abs(int(c)) > floor_bound
               for w, c, bound, floor_bound in zip(words, codes, binding.wide_bounds, binding.floor_bounds, strict=True)):
            raise RuntimeError("wide or floor25 code exceeds its signed certificate")
        actual.append(codes)
    return np.stack(actual), {
        "bfv_dot_bounds_per_product": [max(bounds[w]) for _, w in wide.RADIX_PRODUCTS],
        "recombined_dot_bound": int(max(raw_bounds)),
        "wide_bound": max(max(row.wide_bounds) for row in bindings),
        "floor25_bound": max(max(row.floor_bounds) for row in bindings),
    }


def diagnose(x, gamma, key_source, value_source, *, selection_sha256):
    selected = bytes.fromhex(key._source_digest(selection_sha256))
    diagnostic_id = sha256(PROFILE.encode() + b"\0" + selected).digest()
    ids = diagnostic_id, bytes(32), selected
    book = wide.codebook("radix255", gamma)
    k = wide.prepare_radix_kv_projection(key_source, ids, book, x, rotate=True)
    v = wide.prepare_radix_kv_projection(value_source, ids, book, x, rotate=False)
    contract, _, _, _ = key._radix_kv_schedule((k[0], k[-1]), (v[0], v[-1]))
    _, k_certificate = _certified_codes(x, k)
    actual, v_certificate = _certified_codes(x, v)
    expected, inverse = _scalar_value_codes(x, *value_source, book.scale)
    if inverse != contract.values[0].floor_scale or not np.array_equal(actual, expected):
        raise RuntimeError("V floor25 units or codes disagree with the independent scalar oracle")
    matrix, bias = value_source
    reference = x.astype(np.float64) @ matrix.astype(np.float64).T + bias.astype(np.float64)
    rms = float(np.linalg.norm(reference) / np.sqrt(reference.size))
    metrics = clear._metrics(actual.astype(np.float64) / inverse, reference, rms)
    passed = all(metrics.get(name, float("inf")) <= limit for name, limit in SCREENS.items())
    return {"diagnostic_sha256": diagnostic_id.hex(), "signed_v_codes": actual.size,
            "bfv_modulus": key.MODULUS, "certificates": {"k": k_certificate, "v": v_certificate},
            "fp64": metrics, "thresholds": SCREENS, "status": "pass" if passed else "accuracy_refusal"}


def publish(output, *, cache_root):
    quote = wide.radix_kv_resource_quote(source_backing_bytes=key.CHECKPOINT_BYTES)
    policy = key._priced_policy(quote["launch_available_bytes"] - quote["reserve_bytes"], quote["reserve_bytes"])

    def run(resources):
        x, gamma, k, v, accounting = key.derive_kv_diagnostic_source(cache_root)
        resources.observe()
        candidate = accounting.pop("verified_source_sha256")
        result = diagnose(x, gamma, k, v, selection_sha256=candidate)
        resources.observe()
        return {"profile": PROFILE, "diagnostic_only": True, "candidate_selection_sha256": candidate,
                "model": key.linear.MODEL, "revision": key.linear.REVISION,
                "source_accounting": accounting, "resource_quote": quote, **result}

    key._controlled_report(output, policy, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.cache_root.is_absolute() or ".." in args.cache_root.parts:
        parser.error("--cache-root must be an absolute path without parent traversal")
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    publish(args.output, cache_root=args.cache_root)


if __name__ == "__main__":
    main()
