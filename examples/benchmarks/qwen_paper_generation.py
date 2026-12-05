"""Run a live paper-inspired operator during local Qwen prefill and decode."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from math import sqrt
from pathlib import Path
from secrets import token_bytes
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from pllm.metrics.encrypted_softmax import _oracles
from pllm.metrics.packed_embedding import table_allocation_bound
from pllm.metrics.repacked_embedding import lookup_sample
from pllm.protocols import MaverickDelegatedLinear
from pllm.runtime import ckks_reference, ckks_softmax
from pllm.runtime.ckks_interleaved_cache import InterleavedCKKSCache
from pllm.runtime.quantization import (
    dequantize_linear_output,
    quantize_activation_per_row,
    quantize_weight_per_row,
)

from examples.benchmarks import encrypted_interleaved_cache as cache_reference
from examples.benchmarks.encrypted_affine_lookup import evaluate_reciprocals
from examples.papers.common import MODEL


PROMPT = "The quick brown fox"
ATTENTION_PATH = "pllm_local_generation"
CKKS_METHODS = {"nexus": "repeated_squaring", "thor": "square_normalize"}
CACHE_HEADS = [0, 2]
CACHE_FEATURES = slice(37, 39)
EMBEDDING_BLOCK_ROWS = 256
EMBEDDING_TILE_WIDTH = 128
RESCALE_CHANNELS = 32


def _coded_projection(torch, projection, records, _, inputs, output):
    from pllm import _native

    hidden = inputs[0]
    weight = quantize_weight_per_row(projection.weight.detach().numpy(), bits=8)
    activation = quantize_activation_per_row(hidden.numpy(), bits=8)
    rows, columns = weight.values.shape
    seed = bytes.fromhex(MaverickDelegatedLinear().get_params()["public_code_seed"])
    queries = activation.rows
    encoded, measurements = _native.coded_delegation_benchmark(
        rows, columns, queries, seed, weight.values.tobytes(), activation.values.tobytes(),
    )
    result = dequantize_linear_output(
        np.frombuffer(encoded, dtype="<i4").reshape(queries, rows),
        activation.scales, weight.scales,
    ).reshape(output.shape)
    result += projection.bias.detach().numpy()
    replacement = torch.from_numpy(result)
    records.append({
        "checked_integer_outputs": queries * rows, "query_rows": queries,
        "max_abs_projection_difference": (replacement - output).abs().max().item(),
        "native": json.loads(measurements),
    })
    return replacement


def _fused_rescale(torch, records, _, inputs):
    from pllm import _native

    (activation,) = inputs
    selected = activation[..., :RESCALE_CHANNELS]
    bits, shift = 32, 12
    limit = 1 << (bits - 1)
    q24 = np.floor(selected.numpy().astype(np.float64) * (1 << (2 * shift)))
    if not np.isfinite(q24).all() or ((q24 < -limit) | (q24 >= limit)).any():
        raise ValueError("MLP activation exceeds the signed Q24 input range")
    codes = q24.astype("<i8")
    encoded, measurements = _native.shared_rescale_benchmark(
        codes.tobytes(), (bits, shift, "floor", "fused", "interval_dcf"),
        b"generation-fused-rescale-q24".ljust(32, b"\0"), token_bytes(32),
    )
    decoded = np.frombuffer(encoded, dtype="<i4").reshape(*codes.shape, 2)
    recovered, nonnegative = decoded[..., 0], decoded[..., 1]
    if not np.array_equal(recovered, codes // (1 << shift)) or not np.array_equal(nonnegative, codes >= 0):
        raise RuntimeError("fused rescale differs from the clear floor and sign oracle")
    replacement = activation.clone()
    replacement[..., :RESCALE_CHANNELS] = torch.from_numpy(recovered.astype(np.float32) / (1 << shift))
    records.append({
        "activation_rows": activation.shape[-2], "channels": RESCALE_CHANNELS,
        "checked_integer_outputs": 2 * codes.size,
        "max_abs_activation_difference": (replacement[..., :RESCALE_CHANNELS] - selected).abs().max().item(),
        "native": json.loads(measurements),
    })
    return (replacement,)


def _packed_embeddings(torch, weights, records, tokens):
    import _sealapi_cpp as seal
    from pllm import _native

    precision, repacking = "int8", "pack_lwes"
    binding = b"generation-packed-embedding".ljust(32, b"\0")
    rows = []
    blocks = []
    checked = tiles = 0
    min_noise = float("inf")
    max_error = 0.0
    with TemporaryDirectory(prefix="pllm-generation-embedding-") as directory:
        for token in tokens.flatten().tolist():
            # Only the row offset within this public block is passed to BFV lookup.
            block, offset = divmod(token, EMBEDDING_BLOCK_ROWS)
            start = block * EMBEDDING_BLOCK_ROWS
            table = weights[start:start + EMBEDDING_BLOCK_ROWS].numpy()
            quantized = quantize_weight_per_row(table, bits=8)
            codes = []
            for column in range(0, table.shape[1], EMBEDDING_TILE_WIDTH):
                tile = quantized.values[:, column:column + EMBEDDING_TILE_WIDTH]
                row_count, width = tile.shape
                padded, polynomials, _ = table_allocation_bound(row_count, width, precision, repacking)
                texts, raw_shape = _native.packed_embedding_table(row_count, width, precision, tile.tobytes())
                shape = json.loads(raw_shape)
                if shape["padded_rows"] != padded or shape["polynomials"] != polynomials:
                    raise RuntimeError("packed embedding geometry differs from preflight")
                actual, _, _, _, noise = lookup_sample(
                    seal, _native, texts, shape, precision, offset, Path(directory), repacking, True, binding,
                )
                if actual != tile[offset].tolist():
                    raise RuntimeError("repacked embedding differs from the signed checkpoint codes")
                codes.extend(actual)
                checked += width
                tiles += 1
                min_noise = min(min_noise, noise)
            recovered = np.asarray(codes, dtype=np.float32) * quantized.scales[offset]
            max_error = max(max_error, float(np.abs(recovered - table[offset]).max()))
            rows.append(recovered)
            blocks.append(block)
    records.append({
        "embedding_rows": len(rows), "public_block_rows": EMBEDDING_BLOCK_ROWS,
        "public_blocks": blocks, "feature_width": weights.shape[1], "repacked_tiles": tiles,
        "checked_integer_outputs": checked, "minimum_bfv_noise_budget_bits": min_noise,
        "max_abs_embedding_difference": max_error,
    })
    return torch.from_numpy(np.stack(rows)).reshape(*tokens.shape, weights.shape[1])


def _ckks_rows(torch, client, provider, method, visible_rows):
    width = 8
    outputs = []
    metrics = {"max_abs_score_adaptation_error": 0.0, "max_abs_ckks_profile_error": 0.0,
               "max_abs_renormalized_error": 0.0, "max_score_divisor": 1.0,
               "request_bytes": 0, "reply_bytes": 0, "evaluation_seconds": 0.0}
    for row in visible_rows:
        if not 1 <= len(row) <= width or not torch.isfinite(row).all():
            raise ValueError("CKKS generation requires up to eight finite visible scores")
        # Centering preserves softmax; bound any excess range before encryption.
        # Padded scores are public zeros. Drop them and renormalize after decryption.
        center = (row.max() + row.min()) / 2
        centered = row - center
        divisor = max(1.0, centered.abs().max().item() / ckks_softmax.BOUND)
        adapted = centered / divisor
        padded = adapted.tolist() + [0.0] * (width - len(row))
        raw, (request, reply), duration = ckks_softmax.exchange_row(client, provider, padded, method)
        profile, _ = _oracles(padded, width, method)
        error = max(abs(a - b) for a, b in zip(raw, profile, strict=True))
        decoded = torch.tensor(raw[:len(row)], dtype=row.dtype)
        if error > 2e-4 or not torch.isfinite(decoded).all() or not (decoded > 0).all():
            raise RuntimeError("CKKS row failed its numeric check")
        decoded /= decoded.sum()
        adapted_reference = adapted.softmax(-1)
        metrics["max_abs_score_adaptation_error"] = max(
            metrics["max_abs_score_adaptation_error"], (adapted_reference - row.softmax(-1)).abs().max().item(),
        )
        metrics["max_abs_renormalized_error"] = max(
            metrics["max_abs_renormalized_error"], (decoded - adapted_reference).abs().max().item(),
        )
        metrics["max_abs_ckks_profile_error"] = max(metrics["max_abs_ckks_profile_error"], error)
        metrics["max_score_divisor"] = max(metrics["max_score_divisor"], divisor)
        metrics["request_bytes"] += request
        metrics["reply_bytes"] += reply
        metrics["evaluation_seconds"] += duration
        outputs.append(decoded)
    return outputs, metrics


def _bfv_rows(visible_rows):
    exponentials = [(row - row.max()).exp() for row in visible_rows]
    denominators = [row.sum().item() for row in exponentials]
    reciprocals, metrics = evaluate_reciprocals(denominators)
    weights = [row * inverse for row, inverse in zip(exponentials, reciprocals, strict=True)]
    return weights, metrics | {
        "max_abs_softmax_error": max(
            (actual - scores.softmax(-1)).abs().max().item()
            for actual, scores in zip(weights, visible_rows, strict=True)
        ),
        "max_abs_probability_mass_error": max(abs(row.sum().item() - 1) for row in weights),
    }


def _normalized_attention(torch, evaluate_rows, records, query, keys, values, mask, scaling):
    scores = (query @ keys.transpose(2, 3) * scaling) + mask
    visible = torch.isfinite(mask[0, 0]) & (mask[0, 0] != torch.finfo(mask.dtype).min)
    prefixes = [row[keep].double() for row, keep in zip(scores[0, 0], visible, strict=True)]
    replacement, metrics = evaluate_rows(prefixes)
    weights = scores.softmax(dim=-1, dtype=torch.float32)
    for index, (keep, evaluated) in enumerate(zip(visible, replacement, strict=True)):
        weights[0, 0, index].zero_()
        weights[0, 0, index, keep] = evaluated.float()
    records.append({
        "rows": len(prefixes), "visible_tokens": [len(row) for row in prefixes], **metrics,
    })
    return (weights @ values).transpose(1, 2).contiguous(), weights


def _cached_attention(torch, seal, client, cache, records, query, keys, values, mask, scaling):
    scores = query @ keys.transpose(2, 3) * scaling + mask
    weights = scores.softmax(dim=-1, dtype=torch.float32)
    output = weights @ values
    if torch.count_nonzero(mask[0, 0, -1]):
        raise RuntimeError("expected an unpadded final row")

    def pack(tensor):
        return tensor[0, CACHE_HEADS, :, CACHE_FEATURES].transpose(0, 1).flatten(1)

    count = cache.active
    before = cache.ciphertext_counts
    packed_keys, packed_values = pack(keys).tolist(), pack(values).tolist()
    packed_query = (pack(query)[-1].double() * (sqrt(cache_reference.HEAD_DIM) * scaling)).tolist()
    approximate, exact = cache_reference.dense_attention_oracle(packed_keys, packed_values, packed_query)
    for key, value in zip(packed_keys[count:], packed_values[count:], strict=True):
        cache.append(
            cache_reference.encrypt_row(seal, client, cache, key),
            cache_reference.encrypt_row(seal, client, cache, value),
        )
    encrypted_query = cache_reference.encrypt_row(seal, client, cache, packed_query)
    actual, error = cache_reference.decode_attention(
        seal, client, cache, cache.attention(encrypted_query), approximate,
    )
    replacement = torch.tensor(actual, dtype=output.dtype).reshape(len(CACHE_HEADS), -1)
    reference = output[0, CACHE_HEADS, -1, CACHE_FEATURES]
    output[0, CACHE_HEADS, -1, CACHE_FEATURES] = replacement
    records.append({
        "visible_tokens": cache.active, "appended_tokens": cache.active - count,
        "ciphertexts_before": before, "ciphertexts_after": cache.ciphertext_counts,
        "checked_slots": cache.slots * cache.repeats, "max_abs_ckks_error": error,
        "max_abs_error_vs_slice_softmax": max(abs(a - b) for a, b in zip(actual, exact, strict=True)),
        "max_abs_change_vs_full_head": (replacement - reference).abs().max().item(),
    })
    return output.transpose(1, 2).contiguous(), weights


def _attention(qwen, replace_attention, module, query, key, value, mask, scaling, **kw):
    if module.layer_idx != 0:
        return qwen.eager_attention_forward(module, query, key, value, mask, scaling, **kw)
    if kw.get("dropout", 0) or query.shape[0] != 1 or mask is None:
        raise ValueError("experiment requires one explicitly masked greedy CPU request without dropout")
    keys = qwen.repeat_kv(key, module.num_key_value_groups)
    values = qwen.repeat_kv(value, module.num_key_value_groups)
    return replace_attention(query, keys, values, mask, scaling)


def _encrypted_cache(torch, stack, records):
    import _sealapi_cpp as seal
    from pllm import _native

    directory = stack.enter_context(TemporaryDirectory(prefix="pllm-generation-kv-"))
    layout = json.loads(_native.ckks_interleaved_cache_layout(
        cache_reference.PERIOD, cache_reference.HEADS, cache_reference.HEAD_DIM, 5,
    ))
    client, provider, _ = ckks_reference.setup(
        seal, _native, Path(directory), depth=7, rotation_steps=(1, 2, 4),
        relinearization=True, live_ciphertexts=32, queries=2,
        binding=b"generation-cachemir".ljust(32, b"\0"),
    )
    stack.callback(client.retire)
    stack.callback(provider.retire)
    cache = InterleavedCKKSCache(provider.arithmetic, layout)
    return partial(_cached_attention, torch, seal, client, cache, records)


def _generate(torch, model, prompt, embed=None):
    def model_input(tokens):
        return {"input_ids": tokens} if embed is None else {"inputs_embeds": embed(tokens)}

    started = perf_counter()
    positions = torch.arange(prompt.shape[-1])
    causal = torch.zeros((1, 1, len(positions), len(positions)))
    causal.masked_fill_(positions[:, None] < positions, float("-inf"))
    prefill = model(**model_input(prompt), attention_mask=causal, use_cache=True, logits_to_keep=1)
    first = _next_token(torch, prefill.logits)
    decode = model(
        **model_input(first), attention_mask=torch.zeros((1, 1, 1, len(positions) + 1)),
        past_key_values=prefill.past_key_values, use_cache=True, logits_to_keep=1,
    )
    second = _next_token(torch, decode.logits)
    return [first.item(), second.item()], perf_counter() - started


def _next_token(torch, logits):
    if not torch.isfinite(logits).all():
        raise RuntimeError("nonfinite live decoder logits")
    return logits[:, -1].argmax(dim=-1, keepdim=True)


def benchmark(method):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen2 import modeling_qwen2 as qwen

    options = {"revision": MODEL.revision, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL.source, **options)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL.source, dtype=torch.float32, attn_implementation="eager", **options,
    ).eval()
    prompt = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids
    if prompt.shape != (1, 4):
        raise RuntimeError("expected four prompt tokens with the pinned tokenizer")

    records = []
    embed = None
    with torch.inference_mode(), ExitStack() as stack:
        control, control_seconds = _generate(torch, model, prompt)
        if method == "maverick":
            projection = model.model.layers[0].self_attn.q_proj
            hook = projection.register_forward_hook(partial(_coded_projection, torch, projection, records))
            stack.callback(hook.remove)
        elif method == "fusefss":
            projection = model.model.layers[0].mlp.down_proj
            hook = projection.register_forward_pre_hook(partial(_fused_rescale, torch, records))
            stack.callback(hook.remove)
        elif method == "bumblebee":
            embed = partial(_packed_embeddings, torch, model.model.embed_tokens.weight.detach(), records)
        else:
            evaluate_rows = _bfv_rows
            if method in CKKS_METHODS:
                import _sealapi_cpp as seal
                from pllm import _native

                directory = stack.enter_context(TemporaryDirectory(prefix="pllm-generation-ckks-"))
                client, provider, _ = ckks_reference.setup(
                    seal, _native, Path(directory), depth=ckks_softmax.DEPTH, rotation_steps=(1,),
                    relinearization=True, live_ciphertexts=32, queries=5, softmax_width=8,
                    binding=f"generation-{method}".encode().ljust(32, b"\0"),
                )
                stack.callback(client.retire)
                stack.callback(provider.retire)
                evaluate_rows = partial(_ckks_rows, torch, client, provider, CKKS_METHODS[method])
            replace_attention = (
                _encrypted_cache(torch, stack, records) if method == "cachemir"
                else partial(_normalized_attention, torch, evaluate_rows, records)
            )
            qwen.ALL_ATTENTION_FUNCTIONS[ATTENTION_PATH] = partial(_attention, qwen, replace_attention)
            stack.callback(qwen.ALL_ATTENTION_FUNCTIONS.__delitem__, ATTENTION_PATH)
            model.config._attn_implementation = ATTENTION_PATH
            stack.callback(setattr, model.config, "_attn_implementation", "eager")
        tokens, elapsed = _generate(torch, model, prompt, embed)
        expected = [4, 1]
        if method == "maverick":
            if [record["query_rows"] for record in records] != expected:
                raise RuntimeError("expected live coded projection during both phases")
        elif method == "fusefss":
            if [record["activation_rows"] for record in records] != expected:
                raise RuntimeError("expected live fused rescale during both phases")
        elif method == "bumblebee":
            if [record["embedding_rows"] for record in records] != expected:
                raise RuntimeError("expected live packed embeddings during both phases")
        elif method == "cachemir":
            if ([record["appended_tokens"] for record in records] != expected
                    or records[1]["ciphertexts_before"] != {"key": 2, "value": 2}
                    or records[1]["ciphertexts_after"] != {"key": 3, "value": 4}):
                raise RuntimeError("cached decode did not append across both packing boundaries")
        elif [record["visible_tokens"] for record in records] != [[1, 2, 3, 4], [5]]:
            raise RuntimeError("expected matching causal prefixes during prefill and cached decode")

    return {
        "model": MODEL.source, "revision": MODEL.revision, "prompt": PROMPT, "method": method,
        "input_tokens": 4, "output_tokens": 2, "generated_ids": tokens, "control_ids": control,
        "generated_text": tokenizer.decode(tokens),
        "scope": (
            "Local packed embedding lookup with public vocabulary blocks in a Transformers decoder"
            if method == "bumblebee" else "Local first-layer operator adaptation in a Transformers decoder"
        ),
        "generation_seconds": elapsed, "control_generation_seconds": control_seconds,
        "prefill": records[0], "decode": records[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("maverick", "rosetta", *CKKS_METHODS, "cachemir", "bumblebee", "fusefss"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; choose a fresh report path")
    report = json.dumps(benchmark(args.method), indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(report)


if __name__ == "__main__":
    main()
