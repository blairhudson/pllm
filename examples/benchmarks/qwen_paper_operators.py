"""Run eight paper-inspired PLLM operators on one local Qwen checkpoint forward pass."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
import math
from pathlib import Path

from pllm.metrics import benchmark_operator
from pllm.nonlinear import MaskedWireGatedMultiplyQ12, PackedEncryptedSoftmax, SharedRescale
from pllm.protocols import MaverickDelegatedLinear, PrivateEmbeddingLookup
from pllm.runtime.quantization import (
    dequantize_linear_output,
    quantize_activation_per_row,
    quantize_weight_per_row,
)

from examples.benchmarks import encrypted_affine_lookup, encrypted_interleaved_cache
from examples.papers.common import MODEL


PROMPT = "The quick brown fox jumps over the fence"
LANES = 32
FRACTION_BITS = 24


def _q24(values):
    return [math.floor(value * (1 << FRACTION_BITS)) for value in values.tolist()]


def _mlp(gate, up, product):
    gate, up, product = (tensor[0, -1, :LANES] for tensor in (gate, up, product))
    return {
        "sigma": benchmark_operator(
            MaskedWireGatedMultiplyQ12(layout="fused"), lanes=LANES, samples=1,
            inputs={"gate_q24": _q24(gate), "up_q24": _q24(up)},
        ).to_dict(),
        "fusefss": benchmark_operator(
            SharedRescale(bits=32, shift=12, rounding="floor", layout="fused"),
            lanes=LANES, samples=1, inputs={"values": _q24(product)},
        ).to_dict(),
    }


def _projection(hidden, projection, projected):
    # Qwen's source bias is outside the coded product. Include it only in the
    # float comparison, after dequantizing the independently checked integer dot.
    weight = quantize_weight_per_row(projection.weight.detach().numpy(), bits=8)
    activation = quantize_activation_per_row(hidden[0, -1].numpy(), bits=8)
    rows, columns = weight.values.shape
    report = benchmark_operator(
        MaverickDelegatedLinear(), lanes=1, samples=1,
        geometry={"rows": rows, "columns": columns},
        inputs={"weights": weight.values.ravel().tolist(), "vectors": activation.values.ravel().tolist()},
    ).to_dict()
    dot = activation.values.astype("int32") @ weight.values.astype("int32").T
    approximation = dequantize_linear_output(dot, activation.scales, weight.scales)
    approximation += projection.bias.detach().numpy()
    report["max_abs_dequantized_projection_error"] = float(
        abs(approximation - projected[0, -1].numpy()).max()
    )
    return report


def _embedding(weights, token):
    # Look up the actual prompt ID after rebasing it into one contiguous
    # vocabulary block. The evaluator gets the whole block, not a one-row table.
    start = token // LANES * LANES
    index = token - start
    rows = weights[start:start + LANES, :LANES].detach().numpy()
    table = quantize_weight_per_row(rows, bits=8)
    report = benchmark_operator(
        PrivateEmbeddingLookup(vocabulary_size=LANES, precision="int8",
                               repacking="pack_lwes", conversion="party_local"),
        lanes=LANES, samples=1,
        inputs={"table": table.values.ravel().tolist(), "token": [index]},
    ).to_dict()
    report["max_abs_dequantized_embedding_error"] = float(
        abs(table.values[index] * table.scales[index] - rows[index]).max()
    )
    return report


def _attention(query, key, value, scaling):
    results = {}
    # Head zero belongs to KV group zero. A power-of-two, eight-token row
    # fits the packed softmax ABI. Use only the visible prefix at each position.
    scores = query[0] @ key[0].T * scaling
    row = scores[-1].double()
    span = (row.max() - row.min()).item()
    centered = row - (row.min() + row.max()) / 2
    adapted = centered / 8
    distortion = (adapted.softmax(-1) - row.softmax(-1)).abs().max().item()
    for name, method in (("nexus", "repeated_squaring"), ("thor", "square_normalize")):
        report = benchmark_operator(
            PackedEncryptedSoftmax(method=method), lanes=1, samples=1,
            geometry={"width": len(row)}, inputs={"scores": adapted.tolist()},
        ).to_dict()
        report["score_adaptation"] = {
            "original_span": span, "divisor_after_midrange_centering": 8,
            "max_abs_softmax_change_from_adaptation": distortion,
        }
        results[name] = report

    # Choose a public two-feature slice that fits the small-score profile.
    # Both query heads use KV head zero. Pre-scale Q to preserve Qwen's
    # 1/sqrt(64) scaling when the bounded helper applies 1/sqrt(2).
    heads = [0, 2]
    features = slice(37, 39)
    cache_query = query[heads, 4, features].double()
    keys = key[0, :5, features].double()
    values = value[0, :5, features]
    max_score = (cache_query @ keys.T * scaling).abs().max().item()
    results["cachemir"] = encrypted_interleaved_cache.benchmark(
        keys=keys.repeat(1, 2).tolist(), values=values.repeat(1, 2).tolist(),
        query=(cache_query * (math.sqrt(2) * scaling)).flatten().tolist(),
    ) | {
        "query_heads": heads, "kv_head": 0, "features": [37, 38], "query_position": 4,
        "checkpoint_attention_scale": scaling, "max_abs_slice_score": max_score,
    }

    denominators = []
    for position, scores_at_position in enumerate(scores, start=1):
        prefix = scores_at_position[:position].double()
        denominators.append((prefix - prefix.max()).exp().sum().item())
    results["rosetta"] = encrypted_affine_lookup.benchmark(denominators=denominators)
    return results


def benchmark():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    options = {"revision": MODEL.revision, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL.source, **options)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL.source, dtype=torch.float32, attn_implementation="eager", **options,
    ).eval()
    tokens = tokenizer(PROMPT, return_tensors="pt", add_special_tokens=False).input_ids
    length = tokens.shape[-1]
    if length != 8:
        raise ValueError("expected eight tokens from the pinned Qwen tokenizer")
    layer = model.model.layers[0]
    attention = layer.self_attn
    captured = {}

    def capture(name, _, inputs, output):
        captured[name] = inputs[0] if name == "product" else output
        if name == "q":
            captured["attention_input"] = inputs[0]

    modules = {
        "q": attention.q_proj, "k": attention.k_proj, "v": attention.v_proj,
        "gate": layer.mlp.gate_proj, "up": layer.mlp.up_proj,
        "product": layer.mlp.down_proj, "rope": model.model.rotary_emb,
    }
    with torch.inference_mode(), ExitStack() as hooks:
        for name, module in modules.items():
            hooks.callback(module.register_forward_hook(partial(capture, name)).remove)
        logits = model(tokens, use_cache=False, logits_to_keep=1).logits
        if not torch.isfinite(logits).all():
            raise RuntimeError("nonfinite Qwen reference logits")
        next_token = logits[0, -1].argmax().item()
        query, key, value = (
            captured[name].view(1, length, -1, attention.head_dim).transpose(1, 2)
            for name in ("q", "k", "v")
        )
        query, key = apply_rotary_pos_emb(query, key, *captured["rope"])
        results = _mlp(captured["gate"], captured["up"], captured["product"])
        results["maverick"] = _projection(
            captured["attention_input"], attention.q_proj, captured["q"],
        )
        results["bumblebee"] = _embedding(model.model.embed_tokens.weight, tokens[0, 0].item())
        results.update(_attention(query[0], key[0], value[0], attention.scaling))

    return {
        "model": MODEL.source, "revision": MODEL.revision, "prompt": PROMPT, "input_tokens": length,
        "reference_next_token": next_token,
        "scope": "public FP32 Qwen forward; independent local operator evaluations outside the decoder",
        "operators": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("output exists; choose a fresh report path")
    report = json.dumps(benchmark(), indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
