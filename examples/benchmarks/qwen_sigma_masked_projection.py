"""Evaluate masked Qwen layer-zero gated SiLU, down projection, and optional residual."""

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
    parser.add_argument("--channels", type=int, default=4864)
    parser.add_argument("--masked-residual", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    report = benchmark(args.probe, args.channels, masked_residual=args.masked_residual)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
