"""Replay Qwen prefill/decode projection tiles through Maverick Protocol 2."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from examples.benchmarks.qwen_bumblebee_linear import MODEL, REVISION, _generate

SOURCES = {
    MODEL: REVISION,
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
}
FIELD = 2_013_265_921
DIMENSION = 64
LAYERS = (0, 1)
Q8 = 256


def _code(rng, dimension):
    length = 8 * dimension
    return {
        "first_permutation": rng.permutation(length).tolist(),
        "second_permutation": rng.permutation(length).tolist(),
        "first_scale": rng.integers(1, FIELD, size=length).tolist(),
        "second_scale": rng.integers(1, FIELD, size=length).tolist(),
    }


def benchmark(binary, source=MODEL):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = SOURCES[source]
    options = {"revision": revision, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32, **options).eval()
    tokens = tokenizer("The quick brown fox", return_tensors="pt", add_special_tokens=False).input_ids
    if tokens.shape != (1, 4):
        raise ValueError("expected four tokens from the pinned Qwen tokenizer")
    projections = [model.model.layers[layer].self_attn.q_proj for layer in LAYERS]
    weights = [projection.weight[:DIMENSION, :DIMENSION].detach().numpy() for projection in projections]
    captured = [[] for _ in LAYERS]
    hooks = [
        projection.register_forward_pre_hook(
            lambda _, args, rows=rows: rows.append(args[0][0, -1, :DIMENSION].detach().numpy().copy()),
        )
        for projection, rows in zip(projections, captured, strict=True)
    ]
    try:
        selected = _generate(model, tokens)
    finally:
        for hook in hooks:
            hook.remove()
    if any(len(rows) != 2 for rows in captured):
        raise RuntimeError("expected one prefill and one cached-decode capture per layer")
    activations = np.asarray(captured, dtype=np.float64).transpose(1, 0, 2)
    weights = np.asarray(weights, dtype=np.float64)
    matrix_codes = np.rint(weights * Q8).astype(np.int64)
    input_codes = np.rint(activations * Q8).astype(np.int64)
    bound = np.einsum("loi,pli->plo", np.abs(matrix_codes), np.abs(input_codes))
    if np.max(bound) >= FIELD // 2:
        raise ValueError("Q8 tile exceeds the signed no-wrap bound")

    # Reproducible public code descriptions for algebra evidence only.
    rng = np.random.default_rng(2088)
    workload = {
        "matrices": (matrix_codes.reshape(2, -1) % FIELD).tolist(),
        "inputs": (input_codes % FIELD).tolist(),
        "codes": [_code(rng, dimension) for dimension in (64, 64, 64, 128)],
    }
    result = subprocess.run(
        [str(binary.resolve())], input=json.dumps(workload), text=True, stdout=subprocess.PIPE,
        check=True, timeout=90,
    )
    report = json.loads(result.stdout)
    honest = report["honest"]
    residues = np.asarray(honest.pop("accepted_field_outputs"), dtype=np.int64)
    expected = np.einsum("loi,pli->plo", matrix_codes, input_codes)
    np.testing.assert_array_equal(residues, expected % FIELD)
    signed = np.where(residues > FIELD // 2, residues - FIELD, residues)
    float_reference = np.einsum("loi,pli->plo", weights, activations)
    errors = np.max(np.abs(signed / (Q8 * Q8) - float_reference), axis=-1)
    report["honest"]["verified_field_outputs"] = int(expected.size)
    return {
        "model": source, "revision": revision,
        "scope": (
            "Protocol 2 replay of two layer Q-projection tiles across prefill and cached decode. "
            "The FP32 control generates the feedback token. The accepted tiles do not drive "
            "generation. Native client and server objects share one trusted process; traffic "
            "counts are logical payload sizes. Public RAA codes are uncertified."
        ),
        "layers": list(LAYERS), "tile_shape": [DIMENSION, DIMENSION],
        "control_selected_ids": selected, "q_fraction_bits": 8,
        "max_signed_bound": int(np.max(bound)),
        "max_abs_error_vs_float_tile_by_phase_and_layer": errors.tolist(),
        **report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--model", choices=SOURCES, default=MODEL)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    report = benchmark(args.probe, args.model)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
