"""BumbleBee: encrypted lookup of Qwen embeddings within a public vocabulary block."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from pllm import _native
from pllm.metrics.packed_embedding import table_allocation_bound
from pllm.metrics.repacked_embedding import lookup_sample
from pllm.runtime.quantization import quantize_weight_per_row

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROMPT = "The quick brown fox"
BLOCK_ROWS = 256
TILE_WIDTH = 128


def packed_embeddings(torch, np, seal, weights, records, tokens):
    precision, repacking = "int8", "pack_lwes"
    binding = b"generation-packed-embedding".ljust(32, b"\0")
    rows, blocks = [], []
    checked = tiles = 0
    min_noise, max_error = float("inf"), 0.0
    with TemporaryDirectory(prefix="pllm-generation-embedding-") as directory:
        for token in tokens.flatten().tolist():
            # BFV hides the row offset; the vocabulary block is public.
            block, offset = divmod(token, BLOCK_ROWS)
            start = block * BLOCK_ROWS
            table = weights[start:start + BLOCK_ROWS].numpy()
            quantized = quantize_weight_per_row(table, bits=8)
            codes = []
            for column in range(0, table.shape[1], TILE_WIDTH):
                tile = quantized.values[:, column:column + TILE_WIDTH]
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
        "embedding_rows": len(rows), "public_block_rows": BLOCK_ROWS,
        "public_blocks": blocks, "feature_width": weights.shape[1], "repacked_tiles": tiles,
        "checked_integer_outputs": checked, "minimum_bfv_noise_budget_bits": min_noise,
        "max_abs_embedding_difference": max_error,
    })
    return torch.from_numpy(np.stack(rows)).reshape(*tokens.shape, weights.shape[1])


def generate(torch, model, prompt, embed=None):
    def model_input(tokens):
        return {"input_ids": tokens} if embed is None else {"inputs_embeds": embed(tokens)}

    started = perf_counter()
    positions = torch.arange(prompt.shape[-1])
    causal = torch.zeros((1, 1, len(positions), len(positions)))
    causal.masked_fill_(positions[:, None] < positions, float("-inf"))
    prefill = model(**model_input(prompt), attention_mask=causal, use_cache=True, logits_to_keep=1)
    first = prefill.logits[:, -1].argmax(dim=-1, keepdim=True)
    decode = model(
        **model_input(first), attention_mask=torch.zeros((1, 1, 1, len(positions) + 1)),
        past_key_values=prefill.past_key_values, use_cache=True, logits_to_keep=1,
    )
    if not torch.isfinite(prefill.logits).all() or not torch.isfinite(decode.logits).all():
        raise RuntimeError("nonfinite live decoder logits")
    return [first.item(), decode.logits[:, -1].argmax().item()], perf_counter() - started


def experiment():
    import _sealapi_cpp as seal
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = {"revision": REVISION, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **source)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="eager", **source,
    ).eval()
    prompt = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids
    if prompt.shape != (1, 4):
        raise RuntimeError("expected four prompt tokens with the pinned tokenizer")
    records = []
    with torch.inference_mode():
        control, control_seconds = generate(torch, model, prompt)
        weights = model.model.embed_tokens.weight.detach()

        def embed(ids):
            return packed_embeddings(torch, np, seal, weights, records, ids)

        tokens, elapsed = generate(torch, model, prompt, embed)
    if [record["embedding_rows"] for record in records] != [4, 1]:
        raise RuntimeError("expected live packed embeddings during prefill and cached decode")
    return {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "method": "bumblebee",
        "input_tokens": 4, "output_tokens": 2, "generated_ids": tokens, "control_ids": control,
        "generated_text": tokenizer.decode(tokens),
        "scope": "Local packed embedding lookup with public vocabulary blocks in a Transformers decoder",
        "generation_seconds": elapsed, "control_generation_seconds": control_seconds,
        "prefill": records[0], "decode": records[1],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="write JSON to a new file")
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    report = experiment()
    document = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(document)
    print(f"Generated {report['generated_text']!r}; report: {args.output}")


if __name__ == "__main__":
    main()
