"""One-shot public-model-only screen of the ideal post-attention residual."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from examples.benchmarks import openfhe_ckks_continuation as continuation
from examples.benchmarks.openfhe_post_rms_batch import (
    HEAD_WIDTH, MAX_BATCH_ROWS, _energy_bounds, repeated_token_energy_extrema,
)
from examples.benchmarks.openfhe_post_rms_certificate import _outward_float, _sqrt_bounds
from examples.benchmarks.openfhe_post_rms_replacement_control import REPEATED_CONTROL
from examples.benchmarks.openfhe_post_rms_single_distractor import (
    POSITIONS, Shortlist, UPSTREAM_ERROR, discriminate, squared_norm_batches,
)


VOCABULARY_SIZE = 151936
WORK_SECONDS = 285


def _source_report(profile):
    return {
        "scope": "public-model ideal residual only; no CKKS error qualification",
        "source": {
            "revision": continuation.CHECKPOINT_REVISION,
            "config_sha256": continuation.CONFIG_SHA256,
            "weights_sha256": continuation.CHECKPOINT_SHA256,
            "vocabulary_size": VOCABULARY_SIZE,
        },
        "geometry": {"hidden": continuation.HIDDEN, "query_heads": 2, "kv_heads": 1, "head_width": HEAD_WIDTH},
        "profile": profile.binding(),
    }


def _ideal_report(lower, upper, profile):
    if not np.isfinite([lower, upper]).all() or not 0 <= lower <= upper:
        raise ValueError("nonfinite or invalid ideal energy enclosure")
    low, high = profile.binding()["scaled_energy"]
    report = {
        **_source_report(profile),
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


def _repeated_token_report(minimum, maximum, profile):
    low, high = profile.binding()["scaled_energy"]
    if minimum[1] < low or maximum[0] > high:
        status = "refused"
    elif low <= minimum[0] and maximum[1] <= high:
        status = "passes-necessary-condition"
    else:
        status = "indeterminate"
    return {
        **_source_report(profile),
        "token_domain": "every vocabulary entry in all-equal causal prefixes",
        "ideal_min_scaled_energy_bounds": list(minimum),
        "ideal_max_scaled_energy_bounds": list(maximum),
        "status": status,
    }


def _screen(checkpoint, resources, deadline, *, repeated_tokens=False, single_distractor=False):
    def check():
        resources.check()
        if monotonic() >= deadline:
            raise TimeoutError("public residual screen exceeded its work budget")

    check()
    if checkpoint.name != continuation.CHECKPOINT_REVISION:
        raise ValueError("expected pinned local Qwen snapshot")
    profile = continuation.TRAINED_POST_RMS
    hidden, width = continuation.HIDDEN, continuation.WIDTH
    with continuation._locked_checkpoint_reader(checkpoint, SimpleNamespace(check=check)) as (config, read):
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

        shortlist = Shortlist() if single_distractor else None
        if repeated_tokens or single_distractor:
            bounds = repeated_token_energy_extrema(
                batches(), gamma, value, bias, output, profile, vocabulary_size=VOCABULARY_SIZE,
                observe_batch=None if shortlist is None else shortlist.observe,
            )
        else:
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
                    bounds = _energy_bounds(batches(), gamma, value, bias, output, profile.epsilon, 0, profile.gain,
                                             check=check)
            except FloatingPointError as exc:
                raise ValueError("nonfinite ideal residual arithmetic") from exc
        if shortlist is not None:
            projections = []
            for name, full, selected in (("q", hidden, width), ("k", 2 * HEAD_WIDTH, HEAD_WIDTH)):
                weight = read(prefix + f"{name}_proj.weight", (full, hidden), slice(selected)).astype(np.float64)
                offset = read(prefix + f"{name}_proj.bias", (full,), slice(selected)).astype(np.float64)
                if not (np.isfinite(weight).all() and np.isfinite(offset).all()):
                    raise ValueError("nonfinite public query/key weights")
                projections.append((weight, offset))
            mixed = discriminate(squared_norm_batches(
                shortlist.rows(), gamma, (*projections, (value, bias)), output,
                config["rms_norm_eps"], config["rope_theta"], check=check,
            ), check=check)
    check()
    if single_distractor:
        report = _source_report(profile)
        report.pop("profile")
        return {
            **report,
            "token_domain": "shortlisted ordered token pairs, one distractor at each earlier causal position",
            "positions": POSITIONS,
            "width": width,
            "gain": profile.gain,
            "epsilon": profile.epsilon,
            "target_scaled_energy": REPEATED_CONTROL,
            "upstream_l2_stress": float(UPSTREAM_ERROR),
            "repeated_ideal_minimum": bounds[0],
            "repeated_ideal_maximum": bounds[1],
            **mixed,
        }
    report = _repeated_token_report if repeated_tokens else _ideal_report
    return report(*bounds, profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--repeated-tokens", action="store_true",
                       help="screen the necessary condition for all-equal causal prefixes")
    modes.add_argument("--single-distractor", action="store_true",
                       help="screen a bounded mixed-token family against the generated domain")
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
        lambda resources: _screen(args.checkpoint, resources, deadline, repeated_tokens=args.repeated_tokens,
                                  single_distractor=args.single_distractor),
        live=False, stage_report=stage,
    )
    if monotonic() >= deadline:
        raise TimeoutError("public residual screen exceeded its work budget")
    print(staged, end="", flush=True)


if __name__ == "__main__":
    main()
