"""Evaluate masked Qwen projection or the local synthetic residual-floor handoff."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

from examples.benchmarks.qwen_fusefss_silu import PROMPT, generate, load_model, oracle
from examples.papers.common import MODEL

Q12 = 1 << 12
Q24 = 1 << 24
TILE_LANES = 256


def projected_oracle(gate, up, weights):
    """Independent Decimal LUT and unwrapped integer dot products."""
    gate_q12 = [value // Q12 for row in gate for value in row]
    silu = iter((value ^ (1 << 49)) - (1 << 49) for value in oracle(gate_q12))
    projected = []
    for up_row in up:
        gated = [next(silu) * (value // Q12) // Q12 for value in up_row]
        projected.append([
            sum(value * coefficient for value, coefficient in zip(gated, weight, strict=True))
            for weight in weights
        ])
    return projected


def benchmark_local_residual_floor(executable):
    """Exercise the native handoff on signed Q24 rows without loading a checkpoint."""
    width = TILE_LANES + 1
    weights = [[4096, -2048, 3] if i % 2 == 0 else [-4096, 2048, -3] for i in range(width)]
    gate = [[Q24, -Q24 - 1, Q24 // 2], [0, 0, 0]]
    up = [[Q24, Q24 // 2, -Q24 - 1], [Q24] * 3]
    projected = projected_oracle(gate, up, weights)
    if not all(projected[0]) or any(projected[1]):
        raise RuntimeError("fixture must exercise both nonzero and zero projections")
    # Native public envelope: |gated SiLU| <= 6 * 4 whole units in Q12.
    bound = max(sum(abs(x) for x in row) for row in weights) * 6 * 4 * Q12
    limit = (1 << 38) - 1 - bound
    # Signed floor edges on both sides of zero. The tail is a negative
    # nonmultiple so a truncation-towards-zero or lost tail fails equality.
    edges = [-Q12 - 1, -Q12, -Q12 + 1, -1, 0, 1, Q12 - 1, Q12, Q12 + 1]
    sums = [edges[i % len(edges)] for i in range(width - 1)] + [-Q12 - 1]
    residual = [
        [total - product for total, product in zip(sums, projected[0], strict=True)],
        [limit if i % 2 == 0 else -limit for i in range(width)],
    ]
    expected = [
        [(product + addend) // Q12 for product, addend in zip(p_row, r_row, strict=True)]
        for p_row, r_row in zip(projected, residual, strict=True)
    ]
    command = [executable.resolve(), "--local-residual-floor"]
    tiled_weights = [x for row in weights for x in row]

    def invoke(gate_rows, up_rows, residual_rows):
        return subprocess.run(
            command,
            input=json.dumps([gate_rows, up_rows, tiled_weights, width, residual_rows]),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )

    result = invoke(gate, up, residual)
    if result.returncode:
        raise RuntimeError(f"local residual floor probe failed: {result.stderr.strip()}")
    report = json.loads(result.stdout)
    if (
        report["debug_assertions"]
        or report["execution"] != "in_process_reference"
        or report["evaluator_processes"] != 0
        or report["evaluator_roles"] != 2
        or report["output_ring_bits"] != 50
        or report["max_tile_lanes"] != TILE_LANES
        or (report["gate_bound"], report["up_bound"]) != (6, 4)
        or "outputs_q24" in report
    ):
        raise RuntimeError("unexpected native residual floor profile")
    if report.pop("outputs_q12") != expected:
        raise RuntimeError("masked Q12 residual floor differs from the integer oracle")

    # Violate the advertised combined bound by one on either side. The
    # actual sum is still inside the quarter ring; admission must use the
    # declared public projection envelope and fail before publishing outputs.
    for outside in (-limit - 1, limit + 1):
        rejected = invoke(gate[1:], up[1:], [[outside] + residual[1][1:]])
        if not rejected.returncode or rejected.stdout or "masked projection: Domain" not in rejected.stderr:
            raise RuntimeError("residual floor probe accepted an out-of-envelope residual")
    return {
        "scope": (
            "Synthetic in-process reference with two role-local evaluators and a trusted dealer/client. "
            "Masked gated SiLU, public projection, residual addition and wide GapARS execute natively. "
            "Only the signed Q12 result is released for validation. No checkpoint, process transport, "
            "WAN measurement or normalization."
        ),
        "rows": len(gate),
        "input_width": len(gate[0]),
        "output_width": width,
        "exact_q12_outputs": sum(map(len, expected)),
        "rejected_out_of_envelope_cases": 2,
        **report,
    }


def benchmark(executable, selected_channels, *, masked_residual=False):
    import torch
    from torch.nn import functional as F

    model, tokens = load_model()
    start = perf_counter()
    control = generate(model, tokens, decode=True)
    control_seconds = perf_counter() - start
    layer = model.model.layers[0]
    mlp = layer.mlp
    width, channels = mlp.down_proj.weight.shape
    if (width, channels) != (896, 4864) or mlp.down_proj.bias is not None:
        raise ValueError("unexpected Qwen layer-zero down projection")
    if not 1 <= selected_channels <= channels:
        raise ValueError("selected channels exceed Qwen MLP width")
    if masked_residual and selected_channels != channels:
        raise ValueError("masked residual requires all MLP channels")
    selected_weights = mlp.down_proj.weight[:, :selected_channels]
    quantized = (selected_weights.double() * Q12).floor().to(torch.int64)
    weights = quantized.tolist()
    tiled_weights = torch.cat([tile.flatten() for tile in quantized.split(TILE_LANES, dim=1)]).tolist()
    phases = iter(("prefill", "decode"))
    reports = {}

    def replace(hidden_states, residual=None):
        phase = next(phases)
        gate, up = mlp.gate_proj(hidden_states), mlp.up_proj(hidden_states)
        gate_tile, up_tile = gate[0, :, :selected_channels], up[0, :, :selected_channels]
        if not (torch.isfinite(gate_tile).all() and torch.isfinite(up_tile).all()):
            raise ValueError("nonfinite masked projection inputs")
        gate_q24 = (gate_tile.double() * Q24).floor().to(torch.int64).tolist()
        up_q24 = (up_tile.double() * Q24).floor().to(torch.int64).tolist()
        inputs = [gate_q24, up_q24, tiled_weights, width]
        command = [executable.resolve()]
        if residual is not None:
            if not torch.isfinite(residual).all():
                raise ValueError("nonfinite residual")
            scaled = (residual[0].double() * Q24).floor()
            if (scaled.abs() >= 1 << 49).any():
                raise ValueError("residual exceeds the signed Q24 ring")
            residual_q24 = scaled.to(torch.int64).tolist()
            inputs.append(residual_q24)
            command.append("--masked-residual")
        before = os.times()
        result = subprocess.run(
            command,
            input=json.dumps(inputs),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
            timeout=240,
        )
        after = os.times()
        report = json.loads(result.stdout)
        if report["debug_assertions"] or report["max_tile_lanes"] != TILE_LANES or report["evaluator_processes"] != 2:
            raise RuntimeError("expected release probe with two evaluators and matching tile width")
        if report.get("masked_residual_add", False) != masked_residual:
            raise RuntimeError("unexpected release boundary")
        values = report.pop("outputs_q24")
        expected = projected_oracle(gate_q24, up_q24, weights)
        if residual is not None:
            expected = [
                [x + y for x, y in zip(row, addend, strict=True)]
                for row, addend in zip(expected, residual_q24, strict=True)
            ]
        if values != expected:
            raise RuntimeError(f"{phase}: result differs from the Q24 integer oracle")
        projected = gate.new_tensor(values).unsqueeze(0) / Q24
        # FP32 tile is only for measuring error; the protected result drives the decoder.
        control_tile = F.linear(F.silu(gate_tile) * up_tile, selected_weights)
        if residual is not None:
            control_tile = control_tile + residual[0]
        metric = "max_abs_error_vs_fp32_residual_sum" if masked_residual else "max_abs_error_vs_fp32_projection"
        report[metric] = float((projected[0] - control_tile).abs().max())
        report["exact_q24_outputs"] = gate_tile.shape[0] * width
        report["all_link_bytes"] = sum(report["bytes"].values())
        report["seconds"]["child_cpu"] = (
            after.children_user - before.children_user + after.children_system - before.children_system
        )
        reports[phase] = report
        if selected_channels < channels:
            remaining = F.silu(gate[..., selected_channels:]) * up[..., selected_channels:]
            projected = projected + F.linear(remaining, mlp.down_proj.weight[:, selected_channels:])
        return projected

    def replace_layer(hidden_states, **attention_kwargs):
        attention, _ = layer.self_attn(
            hidden_states=layer.input_layernorm(hidden_states), **attention_kwargs
        )
        residual = hidden_states + attention
        return replace(layer.post_attention_layernorm(residual), residual)

    owner, forward = (layer, replace_layer) if masked_residual else (mlp, replace)
    start = perf_counter()
    with patch.object(owner, "forward", forward):
        selected = generate(model, tokens, decode=True)
    generation_seconds = perf_counter() - start
    if selected != control or set(reports) != {"prefill", "decode"}:
        raise RuntimeError("the protected prefill/decode path changed Qwen token selection")
    return {
        "model": MODEL.source,
        "revision": MODEL.revision,
        "prompt": PROMPT,
        "scope": (
            f"Same-host non-colluding evaluator reference. The trusted harness supplies {selected_channels} "
            "layer-zero gate/up channels after FP32 projection. Two separate evaluators run SIGMA "
            "Q12 gated SiLU and its public-weight Q24 down projection to all 896 outputs. The gated "
            "wire remains masked between the two operations; each evaluator accumulates masked Q24 "
            "tile projections. "
            + ("The evaluators add a re-masked private residual and return only the masked sum. "
               if masked_residual else "The evaluators return the masked projection. ")
            + "The trusted decoder uses the released row for prefill and actual token-feedback decode. "
            "Any unselected channels use FP32; "
            "an independent oracle is computed only for validation."
        ),
        "provider_view": {
            "public": ["dimensions", "phase row counts", "session binding", "Q12 projection weights"],
            "protected": [
                "one party's one-use material", "masked gate/up inputs", "masked projection correction",
                "masked peer frames",
            ] + (["re-masked residual addend", "masked residual sum"] if masked_residual else ["masked projected output"]),
            "plaintext_prompt_or_token_ids_sent": False,
            "clear_gated_wire_sent": False,
        },
        "channels": selected_channels,
        "output_width": width,
        "control_ids": control,
        "selected_ids": selected,
        "generation_seconds_with_oracle": generation_seconds,
        "fp32_control_seconds": control_seconds,
        **reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--channels", type=int)
    boundary = parser.add_mutually_exclusive_group()
    boundary.add_argument("--masked-residual", action="store_true")
    boundary.add_argument(
        "--local-residual-floor",
        action="store_true",
        help="run the bounded synthetic Q24→Q12 ring-50 reference, without a checkpoint",
    )
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    if args.local_residual_floor:
        if args.channels is not None:
            parser.error("--channels is only for the Qwen run")
        report = benchmark_local_residual_floor(args.probe)
    else:
        channels = 4864 if args.channels is None else args.channels
        report = benchmark(args.probe, channels, masked_residual=args.masked_residual)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
