"""Evaluate Maverick Protocol 2 on replayed or live Qwen projection tiles."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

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


def _load(source, prompt):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = SOURCES[source]
    options = {"revision": revision, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForCausalLM.from_pretrained(source, dtype="float32", **options).eval()
    tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    return model, tokens


def _evaluate(binary, matrices, inputs, codes):
    if not np.isfinite(matrices).all() or not np.isfinite(inputs).all():
        raise ValueError("nonfinite Protocol 2 inputs")
    matrix_codes = np.rint(matrices * Q8)
    input_codes = np.rint(inputs * Q8)
    if np.max(np.abs(matrix_codes)) >= FIELD // 2 or np.max(np.abs(input_codes)) >= FIELD // 2:
        raise ValueError("Q8 codes exceed the signed field range")
    matrix_codes = matrix_codes.astype(np.int64)
    input_codes = input_codes.astype(np.int64)
    # Each code is bounded by half the field. Check the sum without int64
    # overflow even if a future workload supplies large but canonical codes.
    bound = (
        np.abs(matrix_codes).astype(object)[None, :, :, :]
        * np.abs(input_codes).astype(object)[:, :, None, :]
    ).sum(axis=-1)
    if np.max(bound) >= FIELD // 2:
        raise ValueError("Q8 tile exceeds the signed no-wrap bound")
    workload = {
        "matrices": (matrix_codes.reshape(2, -1) % FIELD).tolist(),
        "inputs": (input_codes % FIELD).tolist(),
        "codes": codes,
    }
    start = perf_counter()
    result = subprocess.run(
        [str(binary.resolve())], input=json.dumps(workload), text=True, stdout=subprocess.PIPE,
        check=True, timeout=90,
    )
    wall_seconds = perf_counter() - start
    report = json.loads(result.stdout)
    honest = report["honest"]
    residues = np.asarray(honest.pop("accepted_field_outputs"), dtype=np.int64)
    expected = np.einsum("loi,bli->blo", matrix_codes, input_codes)
    np.testing.assert_array_equal(residues, expected % FIELD)
    signed = np.where(residues > FIELD // 2, residues - FIELD, residues)
    values = signed / (Q8 * Q8)
    errors = np.max(np.abs(values - np.einsum("loi,bli->blo", matrices, inputs)), axis=-1)
    honest["verified_field_outputs"] = int(expected.size)
    return values, {
        "max_signed_bound": int(np.max(bound)),
        "max_abs_error_vs_float_tile": errors.tolist(),
        "probe_wall_seconds_including_setup_and_fault_checks": wall_seconds,
        **report,
    }


def _codes():
    # Reproducible public code descriptions for algebra evidence only.
    rng = np.random.default_rng(2088)
    return [_code(rng, dimension) for dimension in (64, 64, 64, 128)]


def benchmark(binary, source=MODEL):
    model, tokens = _load(source, "The quick brown fox")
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
    _, report = _evaluate(binary, weights, activations, _codes())
    errors = report.pop("max_abs_error_vs_float_tile")
    return {
        "model": source, "revision": SOURCES[source],
        "scope": (
            "Protocol 2 replay of two layer Q-projection tiles across prefill and cached decode. "
            "The FP32 control generates the feedback token. The accepted tiles do not drive "
            "generation. Native client and server objects share one trusted process; traffic "
            "counts are logical payload sizes. Public RAA codes are uncertified."
        ),
        "layers": list(LAYERS), "tile_shape": [DIMENSION, DIMENSION],
        "control_selected_ids": selected, "q_fraction_bits": 8,
        "max_abs_error_vs_float_tile_by_phase_and_layer": errors,
        **report,
    }


def benchmark_live(binary, source=MODEL):
    import torch
    from torch.nn import functional as F

    model, tokens = _load(source, "The quick brown fox")
    if tokens.shape != (1, 4):
        raise ValueError("expected four tokens from the pinned Qwen tokenizer")
    control = _generate(model, tokens)
    attention = model.model.layers[0].self_attn
    projections = (attention.q_proj, attention.k_proj)
    matrices = np.asarray([
        projection.weight[:DIMENSION, :DIMENSION].detach().numpy() for projection in projections
    ], dtype=np.float64)
    codes = _codes()
    forward = attention.forward
    phases = iter((("prefill", 4), ("decode", 1)))
    reports = {}

    def project(hidden, projection, tile):
        # Exclude the delegated tile from the local linear computation.
        weight, bias = projection.weight, projection.bias
        head_bias = bias[:DIMENSION] if bias is not None else None
        tail_bias = bias[DIMENSION:] if bias is not None else None
        head = F.linear(hidden[..., DIMENSION:], weight[:DIMENSION, DIMENSION:], head_bias)
        tail = F.linear(hidden, weight[DIMENSION:], tail_bias)
        return torch.cat((head + hidden.new_tensor(tile), tail), dim=-1)

    def replace(hidden_states, **kwargs):
        phase, rows = next(phases)
        if hidden_states.shape[:2] != (1, rows):
            raise ValueError(f"unexpected Qwen {phase} shape")
        inputs = hidden_states[0, :, :DIMENSION].detach().numpy().astype(np.float64)
        reports[phase] = []
        tiles = []
        for start in range(0, rows, 2):
            batch = inputs[start:start + 2]
            padded = np.zeros((2, 2, DIMENSION), dtype=np.float64)
            padded[:len(batch)] = batch[:, None]
            accepted, report = _evaluate(binary, matrices, padded, codes)
            if report["rejected_tampering"] != ["original", "auxiliary"]:
                raise RuntimeError("Protocol 2 fault checks did not complete")
            report["live_field_outputs"] = len(batch) * 2 * DIMENSION
            tiles.append(accepted[:len(batch)])
            reports[phase].append(report)
        q, k = np.concatenate(tiles).transpose(1, 0, 2)
        q = project(hidden_states, projections[0], q)
        k = project(hidden_states, projections[1], k)
        # Both checks finished before attention can write Qwen's KV cache.
        with patch.object(projections[0], "forward", return_value=q) as q_forward, patch.object(
            projections[1], "forward", return_value=k
        ) as k_forward:
            result = forward(hidden_states, **kwargs)
        q_forward.assert_called_once_with(hidden_states)
        k_forward.assert_called_once_with(hidden_states)
        return result

    start = perf_counter()
    with patch.object(attention, "forward", replace):
        selected = _generate(model, tokens)
    generation_seconds = perf_counter() - start
    if selected != control or set(reports) != {"prefill", "decode"}:
        raise RuntimeError("Protocol 2 tiles changed Qwen token selection or skipped a phase")
    return {
        "model": source, "revision": SOURCES[source],
        "scope": (
            "Live Q8 layer-zero Q/K projection tiles; each 2-row batch passes Protocol 2 before "
            "local attention updates KV or returns logits. Cached decode uses the selected prefill "
            "token. The remainder of Qwen executes locally in FP32. Each batch starts a new "
            "same-process native client/evaluator reference with public uncertified RAA codes."
        ),
        "prompts_or_token_ids_sent_to_evaluator": False,
        "evaluator_view": ["public setup", "masked Q8 requests", "primary challenges"],
        "tile_shape": [DIMENSION, DIMENSION],
        "q_fraction_bits": 8,
        "prompt_tokens": tokens.shape[1],
        "control_selected_ids": control,
        "verified_selected_ids": selected,
        "generation_seconds_including_oracles_and_fault_checks": generation_seconds,
        **reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--model", choices=SOURCES, default=MODEL)
    parser.add_argument("--live", action="store_true", help="feed verified Q/K tiles into Qwen attention")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    run = benchmark_live if args.live else benchmark
    report = run(args.probe, args.model)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
