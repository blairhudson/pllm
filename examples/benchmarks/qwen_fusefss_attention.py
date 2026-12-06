"""Run FuseFSS softmax and its shared weighted value sum during Qwen generation."""

import argparse
from decimal import Decimal, localcontext
from functools import partial
import json
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

import numpy as np

from examples.benchmarks.qwen_cachemir_gqa import MODEL, REVISION, generate

PROMPT = "The quick brown fox"
Q12 = 1 << 12
RING = 1 << 50
TRAFFIC_FIELDS = ("client_setup_bytes", "client_share_bytes", "dealer_packet_bytes", "peer_frame_bytes")


def reference_context(scores_q12, values_q12):
    """Recompute the source Q12 exp tables and reciprocal from their equations."""
    shift = np.minimum(scores_q12.max() - scores_q12, 65535)
    with localcontext() as context:
        context.prec = 60
        exp = np.array([
            int(Q12 * (-Decimal(int(code) % 256) / Q12).exp())
            * int(Q12 * (-Decimal(int(code) // 256) / 16).exp()) // Q12
            for code in shift
        ], dtype=np.int64)
    denominator = int(exp.sum()) // 64
    probabilities = exp * ((1 << 18) // denominator) // Q12
    return probabilities @ values_q12


def run_row(executable, split, scores, values):
    if not np.isfinite(scores).all() or np.max(np.abs(scores)) > 4096:
        raise ValueError("Qwen scores exceed the public Q12 interval")
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 32:
        raise ValueError("Qwen values exceed the public Q12 interval")
    scores_q12 = np.rint(scores * Q12).astype(np.int64)
    values_q12 = np.rint(values * Q12).astype(np.int64)
    mode = "--process-attention-split" if split else "--process-attention"
    completed = subprocess.run(
        [str(executable), mode],
        input=json.dumps([scores_q12.tolist(), values_q12.tolist()]),
        text=True, capture_output=True, check=False, timeout=120,
    )
    if completed.returncode:
        raise RuntimeError(f"FuseFSS attention probe failed: {completed.stderr}")
    report = json.loads(completed.stdout)
    actual = np.asarray(report.pop("context_q24"), dtype=np.int64)
    signed = (actual + RING // 2) % RING - RING // 2
    reference = reference_context(scores_q12, values_q12)
    if not np.array_equal(signed, reference):
        raise RuntimeError("FuseFSS weighted value sum differs from the Q24 oracle")
    report["checked_context_values"] = signed.size
    report["causal_width"] = scores.size
    return signed.astype(np.float64) / Q12**2, report


def attention(run, eager, phases, module, query, key, value, attention_mask, scaling, **kwargs):
    output, weights = eager(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    if module.layer_idx != 0:
        return output, weights
    rows, prefix = query.shape[2], key.shape[2]
    if (rows, prefix) not in ((4, 4), (1, 5)):
        raise ValueError("Qwen attention geometry differs from the benchmark")
    q, k, v = (tensor[0, 0].numpy().astype(np.float64) for tensor in (query, key, value))
    scores = q @ k.T * scaling
    reports = []
    for row, width in enumerate(range(prefix - rows + 1, prefix + 1)):
        result, report = run(scores[row, :width], v[:width])
        fp32 = output[0, row, 0].numpy()
        report["max_abs_approximation_error_vs_fp32"] = float(np.max(np.abs(result - fp32)))
        if report["max_abs_approximation_error_vs_fp32"] > 0.005:
            raise RuntimeError("FuseFSS Q12 attention exceeded the benchmark's FP32 error bound")
        output[0, row, 0] = output.new_tensor(result)
        reports.append(report)
    phases.append({"phase": "prefill" if rows > 1 else "decode", "rows": reports})
    return output, weights


def benchmark(executable, *, split=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen2 import modeling_qwen2

    options = {"revision": REVISION, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="eager", **options,
    ).eval()
    tokens = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids
    control, control_seconds, _ = generate(model, tokens)
    phases = []
    started = perf_counter()
    eager = modeling_qwen2.eager_attention_forward
    run = partial(run_row, executable, split)
    with patch.object(modeling_qwen2, "eager_attention_forward", partial(attention, run, eager, phases)):
        selected, seconds, first_token_seconds = generate(model, tokens)
    if selected != control or [phase["phase"] for phase in phases] != ["prefill", "decode"]:
        raise RuntimeError("FuseFSS Qwen coverage or generated-token parity failed")
    rows = [row for phase in phases for row in phase["rows"]]
    traffic = {field: sum(row[field] for row in rows) for field in TRAFFIC_FIELDS}
    return {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "layer": 0, "query_head": 0,
        "schedule": "split-circuits" if split else "combined-circuit",
        "scope": "One Qwen head. The trusted harness computes QK and shares scores and V with two "
                 "non-colluding evaluator processes. The evaluators consume their probability shares "
                 "locally in the value sum and return only Q24 context shares. The harness issues "
                 "input-independent dealer material and independently computes clear controls. Processes "
                 "restart per row. Selected token feedback drives cached decode; remaining model "
                 "operations stay with the trusted harness.",
        "selected_ids": selected, "fp32_selected_ids": control,
        "checked_context_values": sum(row["checked_context_values"] for row in rows),
        "max_abs_approximation_error_vs_fp32": max(row["max_abs_approximation_error_vs_fp32"] for row in rows),
        "protocol_error_q24": 0,
        "peer_rounds": sum(row["peer_rounds"] for row in rows),
        "dealer_material_steps": sum(row["dealer_material_steps"] for row in rows),
        "dealer_issue_seconds": sum(row["dealer_issue_seconds"] for row in rows),
        **traffic, "all_role_link_bytes": sum(traffic.values()),
        "first_token_seconds_with_oracle": first_token_seconds,
        "generation_seconds_with_oracle": seconds,
        "wall_seconds": perf_counter() - started,
        "control_seconds": control_seconds, "phases": phases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", action="store_true", help="Run separate softmax and value-sum circuits.")
    args = parser.parse_args()
    report = benchmark(args.probe.resolve(strict=True), split=args.split)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
