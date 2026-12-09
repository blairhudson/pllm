"""Compare existing SIGMA/FuseFSS projection probes on a generated Qwen-shaped tile.

    python -m examples.benchmarks.qwen_matched_projection --sigma-probe PATH --fusefss-probe PATH

Both arms run two evaluator processes locally. Optional --trained-tile runs the
same boundary on the cached pinned Qwen checkpoint with real token feedback.
"""

import argparse
from itertools import chain
import json
from pathlib import Path
from random import Random
from time import perf_counter

from examples.benchmarks.qwen_fusefss_gated_projection import (
    PAPER_PROMPT, fusefss_projection, fusefss_projection_oracle,
    generation_projection_trial, run_projection_probe,
)
from examples.benchmarks.qwen_fusefss_silu import MASK, Q12, generate, load_model
from examples.benchmarks.qwen_sigma_masked_projection import (
    Q24, TILE_LANES, projected_oracle, validate_evaluator_pids,
)
from examples.papers.common import MODEL

ROWS = 4
WIDTH = 896
CHANNELS = 4864


def sigma_projection(executable, gate_q24, up_q24, weights):
    # One tile: SIGMA packs output-major; FuseFSS packs lane-major.
    report = run_projection_probe(executable, [gate_q24, up_q24, list(chain.from_iterable(weights)), WIDTH])
    if "evaluator_pids" in report:  # Older release probes attest process count only.
        validate_evaluator_pids(report)
    if report["max_tile_lanes"] != TILE_LANES or report["masked_residual_add"]:
        raise RuntimeError("unexpected SIGMA projection boundary")
    if (any(abs(word) > report["gate_bound"] * Q24 for word in chain.from_iterable(gate_q24))
            or any(abs(word) > report["up_bound"] * Q24 for word in chain.from_iterable(up_q24))):
        raise RuntimeError("SIGMA input exceeds the admitted bounds")
    values = report.pop("outputs_q24")
    if len(values) != len(gate_q24) or any(len(row) != WIDTH for row in values):
        raise RuntimeError("unexpected SIGMA output shape")
    return values, report


def verified(arm, values, expected, report):
    if any(not -(1 << 49) <= value <= MASK >> 1 for value in expected):
        raise RuntimeError(f"{arm}: oracle exceeds signed Q24 ring")
    if any(type(value) is not int for value in values) or values != expected:
        raise RuntimeError(f"{arm}: released Q24 values disagree with independent oracle")
    role_bytes = (report.pop("bytes") if arm == "sigma" else
                  {name: report.pop(name) for name in list(report) if name.endswith("_bytes")})
    return {**report, "exact_q24_outputs": len(expected),
            "max_abs_q24_output_word": max(map(abs, expected)), "role_link_bytes": role_bytes,
            "all_role_link_bytes": sum(role_bytes.values())}


def generated_tile(sigma_probe, fusefss_probe):
    random = Random(0)
    # Signed within native admission and the unsaturated LUT domain.
    gate = [[random.randrange(-4 * Q12, 4 * Q12) for _ in range(TILE_LANES)] for _ in range(ROWS)]
    up = [[random.randrange(-2 * Q12, 2 * Q12) for _ in range(TILE_LANES)] for _ in range(ROWS)]
    weights = [[random.randrange(-Q12 // 8, Q12 // 8) for _ in range(TILE_LANES)] for _ in range(WIDTH)]
    gate_q24, up_q24 = ([[value * Q12 for value in row] for row in values] for values in (gate, up))
    expected = list(chain.from_iterable(projected_oracle(gate_q24, up_q24, weights)))

    sigma, sigma_report = sigma_projection(sigma_probe, gate_q24, up_q24, weights)
    fusefss, fusefss_report = fusefss_projection(
        fusefss_probe, list(chain.from_iterable(gate)), list(chain.from_iterable(up)),
        TILE_LANES, WIDTH, list(chain.from_iterable(zip(*weights, strict=True))), split=False,
    )
    return {
        "scope": "Generated signed Q12 tile, losslessly shifted to SIGMA Q24 inputs; local unshaped.",
        "input_rows": ROWS, "tile_lanes": TILE_LANES, "qwen_mlp_channels": CHANNELS, "output_width": WIDTH,
        "max_abs_gate_q12_word": max(abs(word) for word in chain.from_iterable(gate)),
        "max_abs_up_q12_word": max(abs(word) for word in chain.from_iterable(up)),
        "sigma": verified("sigma", list(chain.from_iterable(sigma)), expected, sigma_report),
        "fusefss": verified("fusefss", fusefss, expected, fusefss_report),
    }


def trained_tile(sigma_probe, fusefss_probe):
    import torch
    from torch.nn import functional as F

    model, tokens = load_model(prompt=PAPER_PROMPT, expected_input_tokens=ROWS)
    down = model.model.layers[0].mlp.down_proj
    if down.weight.shape != (WIDTH, CHANNELS) or down.bias is not None:
        raise ValueError("unexpected Qwen layer-zero down projection")
    selected_weights = down.weight[:, :TILE_LANES]
    sigma_weights = (selected_weights.double() * Q12).floor().to(torch.int64).tolist()
    fusefss_weights = (selected_weights.T.double() * Q12).round().to(torch.int64).contiguous()
    fusefss_wire_weights = fusefss_weights.flatten().tolist()
    start = perf_counter()
    control = generate(model, tokens, decode=True)
    control_seconds = perf_counter() - start

    def trial(arm):
        def replace(_, hidden, gate, up):
            tile = (gate[0, :, :TILE_LANES], up[0, :, :TILE_LANES])
            if arm == "sigma":
                gate_q24, up_q24 = [(x.double() * Q24).floor().to(torch.int64).tolist() for x in tile]
                values, report = sigma_projection(sigma_probe, gate_q24, up_q24, sigma_weights)
                expected = projected_oracle(gate_q24, up_q24, sigma_weights)
                values, expected = (list(chain.from_iterable(rows)) for rows in (values, expected))
            else:
                gate_q12, up_q12 = [(x.double() * Q12).round().to(torch.int64).flatten().tolist() for x in tile]
                values, report = fusefss_projection(
                    fusefss_probe, gate_q12, up_q12, TILE_LANES, WIDTH, fusefss_wire_weights, split=False,
                )
                expected = fusefss_projection_oracle(gate_q12, up_q12, fusefss_weights).flatten().tolist()
            report = verified(arm, values, expected, report)
            projected = hidden.new_tensor(values).reshape(*hidden.shape[:-1], WIDTH) / Q24
            control_tile = F.linear(F.silu(tile[0]) * tile[1], selected_weights)
            report["max_abs_error_vs_fp32_tile"] = float((projected[0] - control_tile).abs().max())
            remaining = F.silu(gate[..., TILE_LANES:]) * up[..., TILE_LANES:]
            return projected + F.linear(remaining, down.weight[:, TILE_LANES:]), report

        return generation_projection_trial(model, tokens, control, replace)

    return {
        "scope": "Pinned trained Qwen 4+2 with native per-arm rounding; unselected channels run in FP32.",
        "model": MODEL.source, "revision": MODEL.revision, "prompt": PAPER_PROMPT,
        "input_rows": ROWS, "tile_lanes": TILE_LANES, "qwen_mlp_channels": CHANNELS, "output_width": WIDTH,
        "fp32_control_ids": control, "fp32_control_seconds": control_seconds,
        "sigma": trial("sigma"), "fusefss": trial("fusefss"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sigma-probe", type=Path, required=True)
    parser.add_argument("--fusefss-probe", type=Path, required=True)
    parser.add_argument("--trained-tile", action="store_true")
    args = parser.parse_args()
    experiment = trained_tile if args.trained_tile else generated_tile
    print(json.dumps(experiment(args.sigma_probe, args.fusefss_probe), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
