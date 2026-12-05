"""NEXUS: normalize one Qwen attention head with repeated-squaring CKKS softmax."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from pllm import _native
from pllm.metrics.encrypted_softmax import _oracles
from pllm.runtime import ckks_reference, ckks_softmax

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROMPT = "The quick brown fox"
METHOD = "repeated_squaring"
WIDTH = 8


def normalize_row(torch, client, provider, row):
    if not 1 <= len(row) <= WIDTH or not torch.isfinite(row).all():
        raise ValueError("CKKS generation requires up to eight finite visible scores")
    # Centering preserves softmax; range fitting changes it. Measure that separately.
    centered = row - (row.max() + row.min()) / 2
    divisor = max(1.0, centered.abs().max().item() / ckks_softmax.BOUND)
    adapted = centered / divisor
    padded = adapted.tolist() + [0.0] * (WIDTH - len(row))
    raw, (request, reply), duration = ckks_softmax.exchange_row(client, provider, padded, METHOD)
    profile, _ = _oracles(padded, WIDTH, METHOD)
    error = max(abs(a - b) for a, b in zip(raw, profile, strict=True))
    decoded = torch.tensor(raw[:len(row)], dtype=row.dtype)
    if error > 2e-4 or not torch.isfinite(decoded).all() or not (decoded > 0).all():
        raise RuntimeError("CKKS row failed its numeric check")
    decoded /= decoded.sum()
    return decoded, {
        "max_abs_score_adaptation_error": (adapted.softmax(-1) - row.softmax(-1)).abs().max().item(),
        "max_abs_ckks_profile_error": error,
        "max_abs_renormalized_error": (decoded - adapted.softmax(-1)).abs().max().item(),
        "max_score_divisor": divisor, "request_bytes": request, "reply_bytes": reply,
        "evaluation_seconds": duration,
    }


def install_attention(torch, seal, model, stack, records):
    from transformers.models.qwen2 import modeling_qwen2 as qwen

    directory = Path(stack.enter_context(TemporaryDirectory(prefix="pllm-nexus-")))
    client, provider, _ = ckks_reference.setup(
        seal, _native, directory, depth=ckks_softmax.DEPTH, rotation_steps=(1,),
        relinearization=True, live_ciphertexts=32, queries=5, softmax_width=WIDTH,
        binding=b"generation-nexus".ljust(32, b"\0"),
    )
    stack.callback(client.retire)
    stack.callback(provider.retire)

    def attention(module, query, key, value, mask, scaling, **kwargs):
        if module.layer_idx != 0:
            return qwen.eager_attention_forward(module, query, key, value, mask, scaling, **kwargs)
        if kwargs.get("dropout", 0) or query.shape[0] != 1 or mask is None:
            raise ValueError("expected one explicitly masked request without dropout")
        keys = qwen.repeat_kv(key, module.num_key_value_groups)
        values = qwen.repeat_kv(value, module.num_key_value_groups)
        scores = query @ keys.transpose(2, 3) * scaling + mask
        weights = scores.softmax(dim=-1, dtype=torch.float32)
        visible = torch.isfinite(mask[0, 0]) & (mask[0, 0] != torch.finfo(mask.dtype).min)
        lengths, measurements = [], []
        for index, keep in enumerate(visible):
            row = scores[0, 0, index, keep].double()
            normalized, measurement = normalize_row(torch, client, provider, row)
            weights[0, 0, index].zero_()
            weights[0, 0, index, keep] = normalized.float()
            lengths.append(len(row))
            measurements.append(measurement)
        metrics = {
            name: (max if name.startswith("max_") else sum)(row[name] for row in measurements)
            for name in measurements[0]
        }
        records.append({"rows": len(lengths), "visible_tokens": lengths, **metrics})
        return (weights @ values).transpose(1, 2).contiguous(), weights

    name = "pllm_nexus_example"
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
    if [record["visible_tokens"] for record in records] != [[1, 2, 3, 4], [5]]:
        raise RuntimeError("expected matching causal prefixes during prefill and cached decode")
    return {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "method": "nexus",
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
