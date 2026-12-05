"""ROSETTA: normalize a Qwen attention head with a BFV affine reciprocal lookup."""

import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

from pllm.runtime.bfv_lookup import encrypted_affine_lookup

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROMPT = "The quick brown fox"
DEGREE, MODULUS, SCALE = 16384, 65537, 1024
CELLS, INDEX_BITS = 16, 4


def reciprocals(seal, denominators):
    # Four secants per dyadic segment, with four local coordinates per secant.
    cells = [(Fraction((4 + i) << segment, 4), Fraction((5 + i) << segment, 4))
             for segment in range(4) for i in range(4)]
    slopes = [round(SCALE * (1 / right - 1 / left) / 4) for left, right in cells]
    offsets = [round(SCALE / left) for left, _ in cells]
    grid = {
        (index, local): left + (right - left) * Fraction(local, 4)
        for index, (left, right) in enumerate(cells) for local in range(4)
    }
    if not 1 <= len(denominators) <= DEGREE // (2 * CELLS):
        raise ValueError("denominator count must fit in one BFV row")
    inputs = [Fraction(value) for value in denominators]
    if any(not 1 <= value < 16 for value in inputs):
        raise ValueError("denominators must be in [1, 16)")
    cases = [min(grid, key=lambda case: abs(grid[case] - value)) for value in inputs]

    started = perf_counter()
    security = seal.SEC_LEVEL_TYPE.TC128
    parameters = seal.EncryptionParameters(seal.SCHEME_TYPE.BFV)
    parameters.set_poly_modulus_degree(DEGREE)
    parameters.set_coeff_modulus(seal.CoeffModulus.BFVDefault(DEGREE, security))
    parameters.set_plain_modulus(seal.Modulus(MODULUS))
    context = seal.SEALContext(parameters, True, security)
    if not context.parameters_set():
        raise ValueError(context.parameters_error_message())
    encoder = seal.BatchEncoder(context)
    generator = seal.KeyGenerator(context)
    encryptor = seal.Encryptor(context, generator.secret_key())
    decryptor = seal.Decryptor(context, generator.secret_key())
    galois, relin = seal.GaloisKeys(), seal.RelinKeys()
    generator.create_galois_keys([pow(3, 1 << bit, 2 * DEGREE) for bit in range(INDEX_BITS)], galois)
    generator.create_relin_keys(relin)
    setup_seconds = perf_counter() - started

    def encode(values):
        plain = seal.Plaintext()
        encoder.encode(values, plain)
        return plain

    def encrypt(values):
        cipher = seal.Ciphertext()
        encryptor.encrypt_symmetric(encode(values), cipher)
        return cipher

    slots = encoder.slot_count()
    pad = [0] * (slots - len(cases) * CELLS)
    encrypted_slope = encrypt([s % MODULUS for s in slopes] * len(cases) + pad)
    encrypted_offset = encrypt(offsets * len(cases) + pad)
    encrypted_local = encrypt([local for _, local in cases for _ in range(CELLS)] + pad)
    encrypted_bits = tuple(
        encrypt([(index >> bit) & 1 for index, _ in cases for _ in range(CELLS)] + pad)
        for bit in range(INDEX_BITS)
    )
    mask = encode(([1] + [0] * (CELLS - 1)) * len(cases) + pad)
    started = perf_counter()
    result = encrypted_affine_lookup(
        seal, seal.Evaluator(context), encrypted_slope, encrypted_offset,
        encrypted_local, encrypted_bits, galois=galois, relin=relin, output_mask=mask,
    )
    evaluation_seconds = perf_counter() - started
    noise_bits = decryptor.invariant_noise_budget(result)
    if noise_bits <= 0:
        raise RuntimeError("BFV affine lookup exhausted its noise budget")
    output = seal.Plaintext()
    decryptor.decrypt(result, output)
    decoded = encoder.decode_uint64(output)
    expected = [0] * slots
    for lane, (index, local) in enumerate(cases):
        expected[lane * CELLS] = offsets[index] + slopes[index] * local
    if decoded != expected:
        raise RuntimeError("encrypted lookup disagrees with the clear affine oracle")
    recovered = [Fraction(decoded[lane * CELLS], SCALE) for lane in range(len(cases))]
    return [float(value) for value in recovered], {
        "experiment": "rosetta-inspired-encrypted-affine-lookup",
        "scheme": "BFV", "degree": DEGREE, "plaintext_modulus": MODULUS,
        "segments": 4, "cells_per_segment": 4, "checked_outputs": len(cases),
        "checked_zero_slots": slots - len(cases),
        "encrypted_index_bits": INDEX_BITS, "rotations": INDEX_BITS,
        "ciphertext_products": INDEX_BITS + 1, "final_noise_budget_bits": noise_bits,
        "max_abs_reciprocal_error": float(max(abs(y - 1 / x) for y, x in zip(recovered, inputs, strict=True))),
        "max_abs_input_quantization_error": float(max(
            abs(grid[case] - value) for case, value in zip(cases, inputs, strict=True)
        )),
        "setup_seconds": setup_seconds, "evaluation_seconds": evaluation_seconds,
    }


def install_attention(torch, seal, model, stack, records):
    from transformers.models.qwen2 import modeling_qwen2 as qwen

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
        rows = [scores[0, 0, index, keep].double() for index, keep in enumerate(visible)]
        # The trusted host forms denominators; BFV evaluates the encoded selector.
        exponentials = [(row - row.max()).exp() for row in rows]
        inverses, metrics = reciprocals(seal, [row.sum().item() for row in exponentials])
        normalized = [row * inverse for row, inverse in zip(exponentials, inverses, strict=True)]
        for index, (keep, row) in enumerate(zip(visible, normalized, strict=True)):
            weights[0, 0, index].zero_()
            weights[0, 0, index, keep] = row.float()
        records.append({
            "rows": len(rows), "visible_tokens": [len(row) for row in rows], **metrics,
            "max_abs_softmax_error": max(
                (actual - scores.softmax(-1)).abs().max().item()
                for actual, scores in zip(normalized, rows, strict=True)
            ),
            "max_abs_probability_mass_error": max(abs(row.sum().item() - 1) for row in normalized),
        })
        return (weights @ values).transpose(1, 2).contiguous(), weights

    name = "pllm_rosetta_example"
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
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "method": "rosetta",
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
