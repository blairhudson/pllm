"""Measure upper-diagonal CKKS score and value contractions in Qwen generation."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from examples.benchmarks.qwen_cachemir_gqa import MODEL, REVISION, generate
from pllm import _native
from pllm.runtime import ckks_provider
from pllm.runtime.ckks_diagonal_attention import FEATURES, POSITIONS, QUERIES, SLOTS, DiagonalAttention

PROMPT = "The quick brown fox"


def attention(engine, eager, phases, module, query, key, value, attention_mask, scaling, **kwargs):
    output, weights = eager(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    if module.layer_idx != 0:
        return output, weights
    rows, prefix = query.shape[2], key.shape[2]
    if query.shape[-1] != FEATURES or (rows, prefix) not in ((4, 4), (1, 5)):
        raise ValueError("Qwen attention geometry differs from the benchmark")
    q, k, v = (tensor[0, 0].numpy().astype(np.float64) for tensor in (query, key, value))
    counts = engine.operation_counts
    request_bytes, reply_bytes = engine.provider.request_bytes, engine.provider.reply_bytes
    started = perf_counter()
    scores = engine.scores(q, k, scaling)
    expected_scores = np.zeros((POSITIONS, POSITIONS))
    expected_scores[:rows, :prefix] = q @ k.T * scaling
    score_error = float(np.max(np.abs(scores - expected_scores)))
    # Use the absolute position of each live query, including the cached prefix.
    valid = np.arange(prefix)[None, :] <= np.arange(prefix - rows, prefix)[:, None]
    causal_scores = np.where(valid, scores[:rows, :prefix], -np.inf)
    probabilities = np.exp(causal_scores - causal_scores.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    context = engine.values(probabilities, v)
    expected_context = np.zeros((POSITIONS, FEATURES))
    expected_context[:rows] = probabilities @ v
    value_error = float(np.max(np.abs(context - expected_context)))
    fp32_error = float(np.max(np.abs(context[:rows] - output[0, :, 0].numpy())))
    if score_error > 0.003 or value_error > 1e-5 or fp32_error > 1e-4:
        raise ValueError(f"CKKS diagonal attention exceeds tolerance: {score_error=}, {value_error=}, {fp32_error=}")
    output[0, :, 0] = output.new_tensor(context[:rows])
    weights = weights.clone()
    weights[0, 0] = weights.new_tensor(probabilities)
    phases.append({
        "phase": "prefill" if rows > 1 else "decode", "query_rows": rows, "key_prefix": prefix,
        "score_lanes_checked": scores.size, "context_lanes_checked": context.size,
        "max_abs_ckks_score_error": score_error, "max_abs_ckks_value_error": value_error,
        "max_abs_context_error_vs_fp32": fp32_error,
        "request_bytes": engine.provider.request_bytes - request_bytes,
        "reply_bytes": engine.provider.reply_bytes - reply_bytes,
        "operation_counts": {name: total - counts.get(name, 0) for name, total in engine.operation_counts.items()},
        "seconds_with_oracle": perf_counter() - started,
    })
    return output, weights


def benchmark():
    import _sealapi_cpp as seal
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
    operator = ckks_provider.DIAGONAL_ATTENTION
    with TemporaryDirectory(prefix="pllm-ckks-diagonal-") as directory:
        started = perf_counter()
        client, provider = ckks_provider.open_session(
            seal, _native, Path(directory), operator=operator, width=SLOTS, queries=QUERIES,
            binding=hashlib.sha256(f"{operator}|{MODEL}|{REVISION}|0|0".encode()).digest(),
        )
        setup_seconds = perf_counter() - started
        try:
            engine = DiagonalAttention(client, provider)
            eager = modeling_qwen2.eager_attention_forward
            with patch.object(modeling_qwen2, "eager_attention_forward", partial(attention, engine, eager, phases)):
                selected, seconds, first_token_seconds = generate(model, tokens)
            if client.next_ordinal != QUERIES:
                raise RuntimeError("incomplete encrypted diagonal attention schedule")
        finally:
            client.retire()
            provider.close()
    if provider.process.returncode != 0 or selected != control:
        raise RuntimeError("CKKS evaluator retirement or generated-token parity failed")
    return {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "layer": 0, "query_head": 0, "kv_head": 0,
        "scope": "The client packs post-RoPE Q and K; the evaluator contracts upper-diagonal CKKS slots. "
                 "The client decrypts scores, computes exact causal softmax and packs weights with V; "
                 "the evaluator contracts those ciphertext slots and the client feeds context into Qwen. "
                 "One local evaluator process receives only ciphertexts and public keys. No bootstrap.",
        "physical_slots": SLOTS, "positions": POSITIONS, "head_width": FEATURES,
        "setup_bytes": provider.setup_bytes, "setup_seconds": setup_seconds,
        "all_link_bytes": provider.setup_bytes + provider.request_bytes + provider.reply_bytes,
        "first_token_seconds_with_setup_and_oracle": setup_seconds + first_token_seconds,
        "generation_seconds_with_oracle": seconds, "control_seconds": control_seconds,
        "selected_ids": selected, "fp32_selected_ids": control, "phases": phases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    report = benchmark()
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
