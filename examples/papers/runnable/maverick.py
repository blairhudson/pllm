"""Maverick: use coded delegation for Qwen's first query projection."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

from pllm import _native
from pllm.protocols import MaverickDelegatedLinear
from pllm.runtime.quantization import (
    dequantize_linear_output,
    quantize_activation_per_row,
    quantize_weight_per_row,
)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROMPT = "The quick brown fox"


def coded_projection(torch, np, records, projection, inputs, output):
    # Delegate INT8 activation rows against the public INT8 weight matrix.
    weight = quantize_weight_per_row(projection.weight.detach().numpy(), bits=8)
    activation = quantize_activation_per_row(inputs[0].numpy(), bits=8)
    rows, columns = weight.values.shape
    seed = bytes.fromhex(MaverickDelegatedLinear().get_params()["public_code_seed"])
    queries = activation.rows
    encoded, measurements = _native.coded_delegation_benchmark(
        rows, columns, queries, seed, weight.values.tobytes(), activation.values.tobytes(),
    )
    result = dequantize_linear_output(
        np.frombuffer(encoded, dtype="<i4").reshape(queries, rows), activation.scales, weight.scales,
    ).reshape(output.shape)
    result += projection.bias.detach().numpy()
    replacement = torch.from_numpy(result)
    records.append({
        "checked_integer_outputs": queries * rows, "query_rows": queries,
        "max_abs_projection_difference": (replacement - output).abs().max().item(),
        "native": json.loads(measurements),
    })
    return replacement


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
    with torch.inference_mode(), ExitStack() as stack:
        control, control_seconds = generate(torch, model, prompt)
        projection = model.model.layers[0].self_attn.q_proj
        hook = projection.register_forward_hook(
            lambda module, inputs, output: coded_projection(torch, np, records, module, inputs, output),
        )
        stack.callback(hook.remove)
        tokens, elapsed = generate(torch, model, prompt)
    if [record["query_rows"] for record in records] != [4, 1]:
        raise RuntimeError("expected live coded projection during prefill and cached decode")
    return {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "method": "maverick",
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
