"""Time PLLM's full protected SiLU gate on layer-zero Qwen 0.5B activations."""

import argparse
from decimal import Decimal, localcontext
import json
import os
from pathlib import Path
import subprocess

from examples.papers.common import MODEL

PROMPT = "user: hi"
Q12 = 1 << 12
MASK = (1 << 50) - 1


def capture():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = {"revision": MODEL.revision, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL.source, **options)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL.source, dtype=torch.float32, attn_implementation="eager", **options,
    ).eval()
    tokens = tokenizer(PROMPT, return_tensors="pt", add_special_tokens=False).input_ids
    if tokens.shape != (1, 3):
        raise ValueError("expected three tokens from the pinned Qwen tokenizer")
    captured = []

    def record(_, __, output):
        captured.append(output)

    hook = model.model.layers[0].mlp.gate_proj.register_forward_hook(record)
    try:
        with torch.inference_mode():
            model(tokens, use_cache=False, logits_to_keep=1)
    finally:
        hook.remove()
    (activations,) = captured
    if activations.shape != (1, 3, 4864) or not torch.isfinite(activations).all():
        raise ValueError("unexpected Qwen layer-zero gate projection")
    return [round(x * Q12) for x in activations.flatten().tolist()]


def oracle(values):
    with localcontext() as context:
        context.prec = 80
        grid = [Decimal(i) / 64 for i in range(1024)]
        correction = [int(Q12 * x / (1 + x.exp())) for x in grid]
    return [
        ((x if x >= 0 else 0) - correction[min(abs(x // 64), 1023)]) & MASK
        for x in values
    ]


def benchmark(executables, samples):
    values = capture()
    expected = oracle(values)
    results = {executable.name: [] for executable in executables}
    for sample in range(samples):
        order = executables if sample % 2 == 0 else reversed(executables)
        for executable in order:
            name = executable.name
            before = os.times()
            result = subprocess.run(
                [executable.resolve()], input=json.dumps(values), text=True,
                stdout=subprocess.PIPE, check=True, timeout=180,
            )
            after = os.times()
            report = json.loads(result.stdout)
            if report["debug_assertions"]:
                raise RuntimeError(f"{name}: build the example with --release")
            if report.pop("outputs") != expected:
                raise RuntimeError(f"{name}: protected SiLU disagrees with the Q12 oracle")
            report["seconds"]["child_cpu"] = (
                after.children_user - before.children_user
                + after.children_system - before.children_system
            )
            results[name].append(report)
    return {
        "model": MODEL.source,
        "revision": MODEL.revision,
        "prompt": PROMPT,
        "layer": 0,
        "exact_q12_outputs_per_run": len(values),
        "scope": (
            "FP32 gate projection encoded to Q12; protected SiLU only. "
            "Trusted local coordinator, workers run serially in-process. "
            "Dealer packets are exported/imported and peer frames exchanged locally; no socket waits."
        ),
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, nargs="+")
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if len({path.name for path in args.executable}) != len(args.executable):
        parser.error("executable basenames must be distinct")
    print(json.dumps(benchmark(args.executable, args.samples), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
