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


def load_model(*, prompt=PROMPT, expected_input_tokens=3):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = {"revision": MODEL.revision, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL.source, **options)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL.source, dtype=torch.float32, attn_implementation="eager", **options,
    ).eval()
    tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    if tokens.shape != (1, expected_input_tokens):
        raise ValueError(f"expected {expected_input_tokens} tokens from the pinned Qwen tokenizer")
    return model, tokens


def generate(model, tokens, *, decode):
    import torch

    with torch.inference_mode():
        prefill = model(tokens, use_cache=decode, logits_to_keep=1)
        feedback = prefill.logits.argmax(dim=-1)
        selected = [feedback.item()]
        if decode:
            output = model(feedback, past_key_values=prefill.past_key_values, use_cache=True, logits_to_keep=1)
            selected.append(output.logits.argmax(dim=-1).item())
    return selected


def oracle(values):
    with localcontext() as context:
        context.prec = 80
        grid = [Decimal(i) / 64 for i in range(1024)]
        correction = [int(Q12 * x / (1 + x.exp())) for x in grid]
    return [
        ((x if x >= 0 else 0) - correction[min(abs(x // 64), 1023)]) & MASK
        for x in values
    ]


def evaluate(executable, values, phase, *, process_workers):
    arguments = ["--process-workers"] if process_workers else []
    before = os.times()
    result = subprocess.run(
        [executable.resolve(), *arguments], input=json.dumps(values), text=True,
        stdout=subprocess.PIPE, check=True, timeout=180,
    )
    after = os.times()
    report = json.loads(result.stdout)
    if report["debug_assertions"]:
        raise RuntimeError(f"{executable.name}: build the example with --release")
    outputs = report.pop("outputs")
    if outputs != oracle(values):
        raise RuntimeError(f"{executable.name}: {phase} SiLU disagrees with the Q12 oracle")
    report["seconds"]["child_cpu"] = (
        after.children_user - before.children_user + after.children_system - before.children_system
    )
    return outputs, report


def quantized(activations, rows):
    import torch

    if activations.shape != (1, rows, 4864) or not torch.isfinite(activations).all():
        raise ValueError("unexpected Qwen layer-zero gate projection")
    return [round(x * Q12) for x in activations.flatten().tolist()]


def generation_trial(model, tokens, executable):
    reports = {}
    phases = iter((("prefill", tokens.shape[1]), ("decode", 1)))

    def replace(_, args, original):
        phase, rows = next(phases)
        values = quantized(args[0], rows)
        outputs, report = evaluate(executable, values, phase, process_workers=True)
        sign = 1 << 49
        released = original.new_tensor([((x ^ sign) - sign) / Q12 for x in outputs]).reshape_as(original)
        report["exact_q12_outputs"] = len(outputs)
        report["max_abs_error_vs_fp32_silu"] = float((released - original).abs().max())
        reports[phase] = report
        return released

    hook = model.model.layers[0].mlp.act_fn.register_forward_hook(replace)
    try:
        selected = generate(model, tokens, decode=True)
    finally:
        hook.remove()
    if set(reports) != {"prefill", "decode"}:
        raise RuntimeError("missing protected SiLU in prefill or cached decode")
    return {**reports, "selected_ids": selected}


def benchmark(executables, samples, *, process_workers=False):
    model, tokens = load_model()
    scope = (
        "FP32 gate projection encoded to Q12; protected SiLU only. "
        "Trusted local coordinator, workers run serially in-process. "
        "Dealer packets are exported/imported and peer frames exchanged locally; no socket waits."
    )
    control = None
    if process_workers:
        scope = (
            "Full-width Q12 SiLU in layer zero of a local Qwen decoder. "
            "Client/dealer sends one input share to each evaluator process; "
            "evaluators exchange frames directly and return output shares. "
            "The decoder consumes the reconstructed Q12 values in prefill and cached decode."
        )
        control = generate(model, tokens, decode=True)
    else:
        captured = []
        hook = model.model.layers[0].mlp.gate_proj.register_forward_hook(
            lambda _, __, output: captured.append(output),
        )
        try:
            generate(model, tokens, decode=False)
        finally:
            hook.remove()
        (activation,) = captured
        values = quantized(activation, tokens.shape[1])
    results = {executable.name: [] for executable in executables}
    for sample in range(samples):
        order = executables if sample % 2 == 0 else reversed(executables)
        for executable in order:
            if process_workers:
                report = generation_trial(model, tokens, executable)
                if report["selected_ids"] != control:
                    raise RuntimeError(f"{executable.name}: fixed-point generation differs from FP32 control")
                checked = sum(report[phase]["exact_q12_outputs"] for phase in ("prefill", "decode"))
            else:
                _, report = evaluate(executable, values, "prefill", process_workers=False)
                checked = len(values)
            results[executable.name].append(report)
    return {
        "model": MODEL.source,
        "revision": MODEL.revision,
        "prompt": PROMPT,
        "layer": 0,
        "exact_q12_outputs_per_run": checked,
        "scope": scope,
        **({"fp32_selected_ids": control} if process_workers else {}),
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, nargs="+")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--process-workers", action="store_true")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if len({path.name for path in args.executable}) != len(args.executable):
        parser.error("executable basenames must be distinct")
    report = benchmark(args.executable, args.samples, process_workers=args.process_workers)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
