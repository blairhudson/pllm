"""Measure one full Qwen GQA group over a process-resident encrypted KV cache."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from pllm import _native
from pllm.runtime import ckks_provider
from pllm.runtime.ckks_interleaved_cache import ClientInterleavedGQA, InterleavedGQACache

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROMPT = "The quick brown fox jumps over the lazy"


def generate(model, tokens):
    import torch

    started = perf_counter()
    with torch.inference_mode():
        prefill = model(tokens, use_cache=True, logits_to_keep=1)
        feedback = prefill.logits.argmax(dim=-1)
        first_token_seconds = perf_counter() - started
        decode = model(feedback, past_key_values=prefill.past_key_values, use_cache=True, logits_to_keep=1)
        selected = [feedback.item(), decode.logits.argmax(dim=-1).item()]
    return selected, perf_counter() - started, first_token_seconds


def attention(cache, eager, phases, module, query, key, value, attention_mask, scaling, **kwargs):
    output, weights = eager(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    if module.layer_idx != 0:
        return output, weights
    c = InterleavedGQACache
    rows, prefix = query.shape[2], key.shape[2]
    group = module.num_key_value_groups
    if (query.shape[-1] != c.HEAD_WIDTH or scaling != 1 / np.sqrt(c.HEAD_WIDTH)
            or cache.active + rows != prefix or not 1 < group <= c.HEADS):
        raise ValueError("Qwen GQA geometry differs from the benchmark")
    q = query[0, :group].numpy().astype(np.float64)
    k = key[0, 0].numpy().astype(np.float64)
    v = value[0, 0].numpy().astype(np.float64)
    score_error = value_error = attention_error = 0.0
    counts = cache.operation_counts.copy()
    request_bytes, reply_bytes = cache.provider.request_bytes, cache.provider.reply_bytes
    checked_scores = checked_values = 0
    started = perf_counter()
    for row, position in enumerate(range(cache.active, prefix)):
        decoded, scores = cache.attention_row(q[:, row], k[position], v[position])
        expected_scores = k[:position + 1] @ q[:, row].T * scaling
        score_error = max(score_error, float(np.max(np.abs(scores - expected_scores))))
        # Isolate the encrypted value reduction from the error in the score read.
        student_weights = np.exp(scores[0] - scores[0].max(axis=0))
        student_weights /= student_weights.sum(axis=0)
        expected_values = student_weights.T @ v[:position + 1]
        value_error = max(value_error, float(np.max(np.abs(decoded - expected_values))))
        fp32_values = output[0, row, :group].numpy()
        attention_error = max(attention_error, float(np.max(np.abs(decoded - fp32_values))))
        checked_scores += scores.size
        checked_values += decoded.size
        output[0, row, :group] = output.new_tensor(decoded[0])
    if score_error > 0.003 or value_error > 1e-5 or attention_error > 1e-4:
        raise ValueError(f"CKKS GQA error exceeded bound: {score_error=}, {value_error=}, {attention_error=}")
    phases.append({
        "phase": "prefill" if rows > 1 else "decode", "rows": rows, "prefix": prefix,
        "encrypted_cache_ciphertexts": cache.ciphertext_counts, "score_lanes_checked": checked_scores,
        "value_lanes_checked": checked_values, "max_abs_ckks_score_error": score_error,
        "max_abs_ckks_value_error": value_error, "max_abs_attention_error_vs_fp32": attention_error,
        "request_bytes": cache.provider.request_bytes - request_bytes,
        "reply_bytes": cache.provider.reply_bytes - reply_bytes,
        "operation_counts": {name: total - counts.get(name, 0) for name, total in cache.operation_counts.items()},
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
    c = InterleavedGQACache
    if tokens.shape != (1, c.TOKENS - 1):
        raise ValueError("prompt must end immediately before the value-cache packing boundary")
    control, control_seconds, _ = generate(model, tokens)
    phases = []
    with TemporaryDirectory(prefix="pllm-ckks-gqa-") as directory:
        started = perf_counter()
        client, provider = ckks_provider.open_session(
            seal, _native, Path(directory), operator=ckks_provider.GQA_CACHE,
            width=c.SLOTS, queries=c.QUERY_COUNT,
            binding=hashlib.sha256(f"{ckks_provider.GQA_CACHE}|{MODEL}|{REVISION}|0|0".encode()).digest(),
        )
        setup_seconds = perf_counter() - started
        try:
            cache = ClientInterleavedGQA(client, provider)
            eager = modeling_qwen2.eager_attention_forward
            with patch.object(modeling_qwen2, "eager_attention_forward", partial(attention, cache, eager, phases)):
                selected, generation_seconds, first_token_seconds = generate(model, tokens)
            if client.next_ordinal != c.QUERY_COUNT:
                raise RuntimeError("incomplete encrypted GQA schedule")
        finally:
            client.retire()
            provider.close()
    if provider.process.returncode != 0 or selected != control:
        raise RuntimeError("CKKS evaluator retirement or generated-token parity failed")
    if [(p["prefix"], p["encrypted_cache_ciphertexts"]) for p in phases] != [
        (8, {"key": 4, "value": 4}), (9, {"key": 5, "value": 8}),
    ]:
        raise RuntimeError("the same evaluator did not cross both encrypted packing boundaries during decode")
    return {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "layer": 0, "kv_head": 0,
        "query_heads": model.model.layers[0].self_attn.num_key_value_groups, "head_width": c.HEAD_WIDTH,
        "scope": "One full GQA group uses a separate local process for encrypted K/V append, score reads, "
                 "and weighted V reads. Trusted client decrypts scores and re-encrypts exact softmax weights. "
                 "Evaluator receives public material and ciphertext only. No cache refresh or remote transport.",
        "setup_bytes": provider.setup_bytes, "setup_seconds": setup_seconds,
        "all_link_bytes": provider.setup_bytes + provider.request_bytes + provider.reply_bytes,
        "first_token_seconds_with_setup_and_oracle": setup_seconds + first_token_seconds,
        "generation_seconds_with_oracle": generation_seconds, "control_seconds": control_seconds,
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
