"""Compare joined and split FuseFSS rescale in live, full-width Qwen MLP."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

from examples.benchmarks.qwen_fusefss_silu import MASK, PROMPT, Q12, generate, load_model, oracle
from examples.papers.common import MODEL


PAPER_PROMPT = "The quick brown fox"


def signed(word):
    return (word ^ (1 << 49)) - (1 << 49)


def benchmark(executable, samples, *, paper_prompt=False):
    import torch
    from torch.nn import functional as F

    prompt, prompt_tokens = (PAPER_PROMPT, 4) if paper_prompt else (PROMPT, 3)
    model, tokens = load_model(prompt=prompt, expected_input_tokens=prompt_tokens)
    mlp = model.model.layers[0].mlp
    width, lanes = mlp.down_proj.weight.shape
    if (width, lanes) != (896, 4864) or mlp.down_proj.bias is not None:
        raise ValueError("unexpected Qwen layer-zero down projection")
    weights = torch.round(mlp.down_proj.weight.T.double() * Q12).to(torch.int64).contiguous()
    public_weights = weights.flatten().tolist()
    start = perf_counter()
    control = generate(model, tokens, decode=True)
    control_seconds = perf_counter() - start
    results = {"joined_ars": [], "split_tr_sign_extend": []}

    def trial(split):
        phases = iter(("prefill", "decode"))
        reports = {}
        projected_rows = []

        def replace(hidden):
            phase = next(phases)
            gate, up = mlp.gate_proj(hidden), mlp.up_proj(hidden)
            if not (torch.isfinite(gate).all() and torch.isfinite(up).all()):
                raise ValueError("nonfinite gated projection inputs")
            gate_q12, up_q12 = [
                torch.round(x.double() * Q12).to(torch.int64).flatten().tolist()
                for x in (gate, up)
            ]
            start = perf_counter()
            request = json.dumps([gate_q12, up_q12, lanes, width, public_weights, split])
            before = os.times()
            execution = subprocess.run(
                [executable.resolve(), "--process-projection"], input=request,
                text=True, stdout=subprocess.PIPE, timeout=240, check=True,
            )
            after = os.times()
            report = json.loads(execution.stdout)
            if report.pop("debug_assertions"):
                raise RuntimeError("build fusefss_silu in release mode")
            if report["evaluator_processes"] != 2:
                raise RuntimeError("expected two FuseFSS evaluators")
            projected = [signed(word) for word in report.pop("outputs")]
            gated = [signed(x) * y // Q12 for x, y in zip(oracle(gate_q12), up_q12, strict=True)]
            # Integer contraction is independent of the native public-matrix traversal.
            expected = torch.tensor(gated).reshape(-1, lanes) @ weights
            if (expected.abs() > MASK >> 1).any() or projected != expected.flatten().tolist():
                raise RuntimeError(f"{phase}: Q24 projection disagrees with integer oracle")
            output = hidden.new_tensor(projected).reshape(*hidden.shape[:-1], width) / (Q12**2)
            fp32 = mlp.down_proj(F.silu(gate) * up)
            report["max_abs_error_vs_fp32"] = float((output - fp32).abs().max())
            report["exact_q24_outputs"] = len(projected)
            report["all_role_link_bytes"] = sum(value for key, value in report.items() if key.endswith("_bytes"))
            report["seconds"]["child_cpu"] = (
                after.children_user - before.children_user + after.children_system - before.children_system
            )
            report["seconds"]["through_integer_verification"] = perf_counter() - start
            reports[phase] = report
            projected_rows.append(projected)
            return output

        start = perf_counter()
        with patch.object(mlp, "forward", replace):
            selected = generate(model, tokens, decode=True)
        seconds = perf_counter() - start
        if selected != control or set(reports) != {"prefill", "decode"}:
            raise RuntimeError("FuseFSS prefill/decode changed the FP32 token selection")
        return {"selected_ids": selected, "generation_seconds_with_oracle": seconds, **reports}, projected_rows

    modes = [("joined_ars", False), ("split_tr_sign_extend", True)]
    for sample in range(samples):
        reference = None
        for name, split in modes if sample % 2 == 0 else reversed(modes):
            report, outputs = trial(split)
            if reference is not None and outputs != reference:
                raise RuntimeError("joined and split rescale produced different projections")
            reference = outputs
            results[name].append(report)
    return {
        "model": MODEL.source,
        "revision": MODEL.revision,
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "scope": (
            "Same-host reference covering the entire layer-zero gated MLP activation and down projection. "
            "Trusted harness computes gate/up projections, splits Q12 inputs and issues one-use material. "
            "Two evaluators compute source SiLU, multiply, signed floor and public Q12 down projection; "
            "only final Q24 projection shares return to the client. The trusted decoder consumes the result "
            "in prefill and actual token-feedback decode. All-role bytes include public weight setup, "
            "one-use dealer packets, client share frames, peer frames and telemetry."
        ),
        "provider_view": {
            "public": ["shape", "rescale schedule", "public Q12 down weights"],
            "protected": ["one role's input shares, dealer packets, peer frames and projected output shares"],
            "clear_intermediate_gated_activation_sent": False,
            "plaintext_prompt_or_token_ids_sent": False,
        },
        "channels": lanes,
        "output_width": width,
        "control_ids": control,
        "fp32_control_seconds": control_seconds,
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--paper-prompt", action="store_true", help="use Paper 1's four-token prompt")
    args = parser.parse_args()
    if args.samples < 1 or args.output.exists() or not args.output.parent.is_dir():
        parser.error("provide positive --samples and a new output path in an existing directory")
    report = benchmark(args.probe, args.samples, paper_prompt=args.paper_prompt)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
