"""CacheMir: keep a Qwen K/V slice encrypted between prefill and cached decode."""

import argparse
from contextlib import ExitStack
import json
from math import exp, isfinite, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from pllm import _native
from pllm.runtime import ckks_reference
from pllm.runtime.ckks_interleaved_cache import InterleavedCKKSCache

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROMPT = "The quick brown fox"
HEADS = [0, 2]
FEATURES = slice(37, 39)
HEAD_DIM = 2


def dense_attention_oracle(keys, values, query):
    approximate, exact = [], []
    for start in range(0, len(query), HEAD_DIM):
        columns = range(start, start + HEAD_DIM)
        scores = [sum(query[i] * key[i] for i in columns) / sqrt(HEAD_DIM) for key in keys]
        if any(not abs(score) <= 0.25 for score in scores):
            raise ValueError("attention slice scores must be in [-1/4, 1/4]")
        weights = [(1 + score / 2)**2 / len(scores) for score in scores]
        denominator = sum(weights)
        inverse = (1 - (1 - denominator)**4) / denominator
        exact_weights = [exp(score) for score in scores]
        for i in columns:
            approximate.append(inverse * sum(w * value[i] for w, value in zip(weights, values, strict=True)))
            exact.append(sum(w * value[i] for w, value in zip(exact_weights, values, strict=True))
                         / sum(exact_weights))
    return approximate, exact


def install_attention(torch, seal, model, stack, records):
    from transformers.models.qwen2 import modeling_qwen2 as qwen

    directory = Path(stack.enter_context(TemporaryDirectory(prefix="pllm-cachemir-")))
    layout = json.loads(_native.ckks_interleaved_cache_layout(8, len(HEADS), HEAD_DIM, 5))
    client, provider, _ = ckks_reference.setup(
        seal, _native, directory, depth=7, rotation_steps=(1, 2, 4),
        relinearization=True, live_ciphertexts=32, queries=2,
        binding=b"generation-cachemir".ljust(32, b"\0"),
    )
    stack.callback(client.retire)
    stack.callback(provider.retire)
    cache = InterleavedCKKSCache(provider.arithmetic, layout)
    output_slots = [slot for head in cache.outputs for slot in head]

    def pack(tensor):
        return tensor[0, HEADS, :, FEATURES].transpose(0, 1).flatten(1)

    def encrypt_row(row):
        # Poison inactive slots to check that the placement masks isolate them.
        slots = [.9375] * cache.slots
        for slot, value in zip(output_slots, row, strict=True):
            slots[slot] = value
        plain, cipher = seal.Plaintext(), seal.Ciphertext()
        client.encoder.encode(slots * cache.repeats, float(2**40), plain)
        client.encryptor.encrypt(plain, cipher)
        return cipher

    def attention(module, query, key, value, mask, scaling, **kwargs):
        if module.layer_idx != 0:
            return qwen.eager_attention_forward(module, query, key, value, mask, scaling, **kwargs)
        if kwargs.get("dropout", 0) or query.shape[0] != 1 or mask is None:
            raise ValueError("expected one explicitly masked request without dropout")
        keys = qwen.repeat_kv(key, module.num_key_value_groups)
        values = qwen.repeat_kv(value, module.num_key_value_groups)
        scores = query @ keys.transpose(2, 3) * scaling + mask
        weights = scores.softmax(dim=-1, dtype=torch.float32)
        output = weights @ values
        if torch.count_nonzero(mask[0, 0, -1]):
            raise RuntimeError("expected an unpadded final row")
        previous = cache.active
        before = cache.ciphertext_counts
        packed_keys, packed_values = pack(keys).tolist(), pack(values).tolist()
        packed_query = (pack(query)[-1].double() * (sqrt(HEAD_DIM) * scaling)).tolist()
        approximate, exact = dense_attention_oracle(packed_keys, packed_values, packed_query)
        # Only append the new K/V rows; the encrypted prefix persists into decode.
        for key_row, value_row in zip(packed_keys[previous:], packed_values[previous:], strict=True):
            cache.append(encrypt_row(key_row), encrypt_row(value_row))
        encrypted = cache.attention(encrypt_row(packed_query))
        plain = seal.Plaintext()
        client.decryptor.decrypt(encrypted, plain)
        decoded = client.encoder.decode_double(plain)
        expected = [0.0] * cache.slots
        for slot, reference in zip(output_slots, approximate, strict=True):
            expected[slot] = reference
        if len(decoded) != cache.slots * cache.repeats or not all(map(isfinite, decoded)):
            raise RuntimeError("encrypted attention decoded invalid slots")
        error = max(abs(sample - reference) for sample, reference in zip(
            decoded, expected * cache.repeats, strict=True,
        ))
        if error > 1e-5:
            raise RuntimeError("encrypted attention disagrees with the dense oracle")
        actual = [decoded[slot] for slot in output_slots]
        replacement = torch.tensor(actual, dtype=output.dtype).reshape(len(HEADS), HEAD_DIM)
        reference = output[0, HEADS, -1, FEATURES]
        output[0, HEADS, -1, FEATURES] = replacement
        records.append({
            "visible_tokens": cache.active, "appended_tokens": cache.active - previous,
            "ciphertexts_before": before, "ciphertexts_after": cache.ciphertext_counts,
            "checked_slots": len(decoded), "max_abs_ckks_error": error,
            "max_abs_error_vs_slice_softmax": max(abs(a - b) for a, b in zip(actual, exact, strict=True)),
            "max_abs_change_vs_full_head": (replacement - reference).abs().max().item(),
        })
        return output.transpose(1, 2).contiguous(), weights

    name = "pllm_cachemir_example"
    qwen.ALL_ATTENTION_FUNCTIONS[name] = attention
    stack.callback(qwen.ALL_ATTENTION_FUNCTIONS.__delitem__, name)
    stack.callback(setattr, model.config, "_attn_implementation", model.config._attn_implementation)
    model.config._attn_implementation = name


def generate(torch, model, prompt):
    started = perf_counter()
    positions = torch.arange(prompt.shape[-1])
    causal = torch.zeros((1, 1, len(positions), len(positions)))
    causal.masked_fill_(positions[:, None] < positions, float("-inf"))
    prefill = model(input_ids=prompt, attention_mask=causal, use_cache=True, logits_to_keep=1)
    first = prefill.logits[:, -1].argmax(dim=-1, keepdim=True)
    decode = model(
        input_ids=first, attention_mask=torch.zeros((1, 1, 1, len(positions) + 1)),
        past_key_values=prefill.past_key_values, use_cache=True, logits_to_keep=1,
    )
    if not torch.isfinite(prefill.logits).all() or not torch.isfinite(decode.logits).all():
        raise RuntimeError("nonfinite live decoder logits")
    return [first.item(), decode.logits[:, -1].argmax().item()], perf_counter() - started


def experiment():
    import _sealapi_cpp as seal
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
    with torch.inference_mode(), ExitStack() as stack:
        control, control_seconds = generate(torch, model, prompt)
        install_attention(torch, seal, model, stack, records)
        tokens, elapsed = generate(torch, model, prompt)
    if ([record["appended_tokens"] for record in records] != [4, 1]
            or records[1]["ciphertexts_before"] != {"key": 2, "value": 2}
            or records[1]["ciphertexts_after"] != {"key": 3, "value": 4}):
        raise RuntimeError("cached decode did not append across both packing boundaries")
    return {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "method": "cachemir",
        "input_tokens": 4, "output_tokens": 2, "generated_ids": tokens, "control_ids": control,
        "generated_text": tokenizer.decode(tokens),
        "scope": "Local first-layer operator adaptation in a Transformers decoder",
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
