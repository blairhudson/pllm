"""One-shot public-model-only screen of the ideal post-attention residual."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from examples.benchmarks import openfhe_ckks_continuation as continuation
from examples.benchmarks.openfhe_post_rms_batch import HEAD_WIDTH, MAX_BATCH_ROWS, _energy_bounds
from examples.benchmarks.openfhe_post_rms_certificate import _outward_float, _sqrt_bounds


VOCABULARY_SIZE = 151936
WORK_SECONDS = 285


def _ideal_report(lower, upper, profile):
    if not np.isfinite([lower, upper]).all() or not 0 <= lower <= upper:
        raise ValueError("nonfinite or invalid ideal energy enclosure")
    low, high = profile.binding()["scaled_energy"]
    report = {
        "scope": "public-model ideal residual only; no CKKS error qualification",
        "source": {
            "revision": continuation.CHECKPOINT_REVISION,
            "config_sha256": continuation.CONFIG_SHA256,
            "weights_sha256": continuation.CHECKPOINT_SHA256,
            "vocabulary_size": VOCABULARY_SIZE,
        },
        "geometry": {"hidden": continuation.HIDDEN, "query_heads": 2, "kv_heads": 1, "head_width": HEAD_WIDTH},
        "profile": profile.binding(),
        "ideal_scaled_energy_bounds": [lower, upper],
        "status": "not-certified",
    }
    if low <= lower <= upper <= high:
        def norm(scaled):
            square = (Fraction(scaled) / profile.gain**2 - Fraction(profile.epsilon)) * profile.width
            return _sqrt_bounds(max(0, square))

        low_margin = norm(lower)[0] - norm(low)[1]
        high_margin = norm(high)[0] - norm(upper)[1]
        report["status"] = "fits-ideal"
        report["available_uniform_residual_error_l2"] = _outward_float(
            max(Fraction(), min(low_margin, high_margin)), -1,
        )
    return report


def _screen(checkpoint, resources, deadline):
    def check():
        resources.check()
        if monotonic() >= deadline:
            raise TimeoutError("public residual screen exceeded its work budget")

    check()
    if checkpoint.name != continuation.CHECKPOINT_REVISION:
        raise ValueError("expected pinned local Qwen snapshot")
    profile = continuation.TRAINED_POST_RMS
    hidden, width = continuation.HIDDEN, continuation.WIDTH
    with continuation._locked_checkpoint_reader(checkpoint, SimpleNamespace(check=check)) as (_, read):
        prefix = "model.layers.0.self_attn."
        gamma = read("model.layers.0.input_layernorm.weight", (hidden,), slice(None)).astype(np.float64)
        value = read(prefix + "v_proj.weight", (2 * HEAD_WIDTH, hidden), slice(HEAD_WIDTH)).astype(np.float64)
        bias = read(prefix + "v_proj.bias", (2 * HEAD_WIDTH,), slice(HEAD_WIDTH)).astype(np.float64)
        output = read(prefix + "o_proj.weight", (hidden, hidden), slice(width))[:, :width].astype(np.float64)
        if not all(np.isfinite(array).all() for array in (gamma, value, bias, output)):
            raise ValueError("nonfinite public source weights")

        def batches():
            for start in range(0, VOCABULARY_SIZE, MAX_BATCH_ROWS):
                check()
                yield read(
                    "model.embed_tokens.weight", (VOCABULARY_SIZE, hidden),
                    slice(start, min(start + MAX_BATCH_ROWS, VOCABULARY_SIZE)), preserve_bf16=True,
                )

        try:
            with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
                bounds = _energy_bounds(batches(), gamma, value, bias, output, profile.epsilon, 0, profile.gain,
                                        check=check)
        except FloatingPointError as exc:
            raise ValueError("nonfinite ideal residual arithmetic") from exc
    check()
    return _ideal_report(*bounds, profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    deadline = monotonic() + WORK_SECONDS

    def stage(report):
        if monotonic() >= deadline:
            raise TimeoutError("public residual screen exceeded its work budget")
        # Shared supervision appends telemetry; this command publishes only
        # its deliberately limited aggregate certificate fields.
        return json.dumps({key: value for key, value in report.items()
                           if key not in ("resource_policy", "resource_quote")}, allow_nan=False) + "\n"

    staged = continuation._supervise_trained(
        lambda resources: _screen(args.checkpoint, resources, deadline), live=False, stage_report=stage,
    )
    if monotonic() >= deadline:
        raise TimeoutError("public residual screen exceeded its work budget")
    print(staged, end="", flush=True)


if __name__ == "__main__":
    main()
