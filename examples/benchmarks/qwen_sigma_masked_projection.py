"""Evaluate Qwen layer-zero gated SiLU and down projection without releasing the gated wire."""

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
RING_MASK = (1 << 40) - 1
CHANNELS = 32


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


def benchmark(executable):
    import torch
    from torch.nn import functional as F

    model, tokens = load_model()
    start = perf_counter()
    control = generate(model, tokens, decode=True)
    control_seconds = perf_counter() - start
    mlp = model.model.layers[0].mlp
    width, channels = mlp.down_proj.weight.shape
    if (width, channels) != (896, 4864) or mlp.down_proj.bias is not None:
        raise ValueError("unexpected Qwen layer-zero down projection")
    selected_weights = mlp.down_proj.weight[:, :CHANNELS]
    weights = (selected_weights.double() * Q12).floor().to(torch.int64).tolist()
    residues = [weight & RING_MASK for row in weights for weight in row]
    phases = iter(("prefill", "decode"))
    reports = {}

    def replace(hidden_states):
        phase = next(phases)
        gate, up = mlp.gate_proj(hidden_states), mlp.up_proj(hidden_states)
        gate_tile, up_tile = gate[0, :, :CHANNELS], up[0, :, :CHANNELS]
        gate_q24 = (gate_tile.double() * Q24).floor().to(torch.int64).tolist()
        up_q24 = (up_tile.double() * Q24).floor().to(torch.int64).tolist()
        before = os.times()
        result = subprocess.run(
            [executable.resolve()],
            input=json.dumps([gate_q24, up_q24, residues, width]),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
            timeout=90,
        )
        after = os.times()
        report = json.loads(result.stdout)
        if report["debug_assertions"]:
            raise RuntimeError("build masked_projection_probe in release mode")
        values = report.pop("outputs_q24")
        if values != projected_oracle(gate_q24, up_q24, weights):
            raise RuntimeError(f"{phase}: projected result differs from the Q24 integer oracle")
        projected = gate.new_tensor(values).unsqueeze(0) / Q24
        # FP32 tile is only for measuring error; the protected result drives the decoder.
        control_tile = F.linear(F.silu(gate_tile) * up_tile, selected_weights)
        report["max_abs_error_vs_fp32_projection"] = float((projected[0] - control_tile).abs().max())
        report["exact_q24_outputs"] = gate_tile.shape[0] * width
        report["all_link_bytes"] = sum(report["bytes"].values())
        report["seconds"]["child_cpu"] = (
            after.children_user - before.children_user + after.children_system - before.children_system
        )
        reports[phase] = report
        remaining = F.silu(gate[..., CHANNELS:]) * up[..., CHANNELS:]
        return projected + F.linear(remaining, mlp.down_proj.weight[:, CHANNELS:])

    start = perf_counter()
    with patch.object(mlp, "forward", replace):
        selected = generate(model, tokens, decode=True)
    generation_seconds = perf_counter() - start
    if selected != control or set(reports) != {"prefill", "decode"}:
        raise RuntimeError("the protected prefill/decode path changed Qwen token selection")
    return {
        "model": MODEL.source,
        "revision": MODEL.revision,
        "prompt": PROMPT,
        "scope": (
            "Same-host non-colluding evaluator reference. The trusted harness supplies the first 32 "
            "layer-zero gate/up channels after FP32 projection. Two separate evaluators run SIGMA "
            "Q12 gated SiLU and its public-weight Q24 down projection to all 896 outputs. The gated "
            "wire remains masked between the two operations; the client receives only masked "
            "projected outputs from the two evaluators. The trusted decoder uses the released "
            "projection with the remaining FP32 channels; an independent oracle is computed only "
            "for validation."
        ),
        "provider_view": {
            "public": ["dimensions", "phase row counts", "session binding", "Q12 projection weights"],
            "protected": [
                "one party's one-use material", "masked gate/up inputs", "masked projection correction",
                "masked peer frames", "masked projected output",
            ],
            "plaintext_prompt_or_token_ids_sent": False,
            "clear_gated_wire_sent": False,
        },
        "channels": CHANNELS,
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
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    report = benchmark(args.probe)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
