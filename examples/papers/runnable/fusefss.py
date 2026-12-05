"""FuseFSS: evaluate fused secret-shared floor rescaling and sign in Qwen's MLP."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from secrets import token_bytes
from time import perf_counter

from pllm import _native

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROMPT = "The quick brown fox"
CHANNELS = 32


def fused_rescale(torch, np, records, inputs):
    (activation,) = inputs
    selected = activation[..., :CHANNELS]
    # An in-process dealer and two evaluators fuse Q24 → Q12 floor and sign.
    bits, shift = 32, 12
    limit = 1 << (bits - 1)
    scaled = np.floor(selected.numpy().astype(np.float64) * (1 << (2 * shift)))
    if not np.isfinite(scaled).all() or ((scaled < -limit) | (scaled >= limit)).any():
        raise ValueError("MLP activation exceeds the signed Q24 input range")
    codes = scaled.astype("<i8")
    encoded, measurements = _native.shared_rescale_benchmark(
        codes.tobytes(), (bits, shift, "floor", "fused", "interval_dcf"),
        b"generation-fused-rescale-q24".ljust(32, b"\0"), token_bytes(32),
    )
    decoded = np.frombuffer(encoded, dtype="<i4").reshape(*codes.shape, 2)
    recovered, sign = decoded[..., 0], decoded[..., 1]
    if not np.array_equal(recovered, codes // (1 << shift)) or not np.array_equal(sign, codes >= 0):
        raise RuntimeError("fused rescale differs from the clear floor and sign oracle")
    replacement = activation.clone()
    replacement[..., :CHANNELS] = torch.from_numpy(recovered.astype(np.float32) / (1 << shift))
    records.append({
        "activation_rows": activation.shape[-2], "channels": CHANNELS,
        "checked_integer_outputs": 2 * codes.size,
        "max_abs_activation_difference": (replacement[..., :CHANNELS] - selected).abs().max().item(),
        "native": json.loads(measurements),
    })
    return (replacement,)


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
        projection = model.model.layers[0].mlp.down_proj
        hook = projection.register_forward_pre_hook(lambda _, inputs: fused_rescale(torch, np, records, inputs))
        stack.callback(hook.remove)
        tokens, elapsed = generate(torch, model, prompt)
    if [record["activation_rows"] for record in records] != [4, 1]:
        raise RuntimeError("expected live fused rescale during prefill and cached decode")
    return {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "method": "fusefss",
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
