"""Qualify encrypted checkpoint-backed Qwen input RMSNorm, dense QKV and RoPE."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from examples.benchmarks.openfhe_refresh_roles import UNARY_INPUT_TOWERS, run_roles
from examples.benchmarks.qwen_ckks_backend_residual import CHECKPOINT_TOKENS, SLOTS, TWO_DECODE_SHAPES, checkpoint_reader
from examples.benchmarks.qwen_ckks_rms_norm import (
    HIDDEN,
    normalization_oracle,
    normalization_plan,
    pack_rows,
    read_normalization_inputs,
)
from pllm.runtime.ckks_diagonal_chain import CONTEXT_CKKS_ATOL, FEATURES, ROWS, dense_projection_diagonals
from pllm.runtime.rotary_coefficients import default_rotary_coefficients

TILE_WIDTH = SLOTS // ROWS
INPUT_TOWERS = UNARY_INPUT_TOWERS + 1
KV_WIDTH = 2 * FEATURES


def folded_projection(weights, bias, cosine, sine):
    # Fold the public rotation into weights and bias along the output axis.
    # Each lane uses its own absolute token position in the dense transform.
    heads = len(bias) // FEATURES
    indices = np.arange(len(bias)).reshape(heads, FEATURES)
    partner = np.roll(indices, FEATURES // 2, axis=1).ravel()
    signs = np.where(np.tile(np.arange(FEATURES), heads) < FEATURES // 2, -1, 1)
    c = np.tile(cosine, (1, heads))
    s = np.tile(sine, (1, heads)) * signs
    return (
        c[..., None] * weights + s[..., None] * weights[partner],
        c * bias + s * bias[partner],
    )


def qkv_oracle(normalized, projections, cosine, sine):
    expected = []
    for index, (weights, bias) in enumerate(projections):
        # Independent order: dense float64 matmul, add bias, then rotate Q/K.
        value = normalized @ weights.T + bias
        if index < 2:
            left, right = np.split(value.reshape(len(value), -1, FEATURES), 2, axis=-1)
            value = (value.reshape(len(value), -1, FEATURES) * cosine[:, None]
                     + np.concatenate((-right, left), axis=-1) * sine[:, None]).reshape(value.shape)
        expected.append(value)
    return expected

def projection_table(projections, cosine, sine, *, attention_layout=False):
    rows = len(cosine)
    matrices = np.zeros((rows, 2 * TILE_WIDTH, TILE_WIDTH))
    offsets = np.zeros((rows, 2 * TILE_WIDTH))
    groups = len(projections[1][1]) // FEATURES
    lanes = TILE_WIDTH // (2 * FEATURES)
    for index, (weights, bias) in enumerate(projections):
        if attention_layout:
            head, feature = np.indices((len(bias) // FEATURES, FEATURES))
            if index == 0:
                slots = (head // lanes) * (TILE_WIDTH // 2) + feature * lanes + head % lanes
            else:
                slots = TILE_WIDTH + feature * lanes + head + (index - 1) * groups
            features = slots.ravel()
        else:
            start = (0, TILE_WIDTH, TILE_WIDTH + KV_WIDTH)[index]
            features = slice(start, start + len(bias))
        if index < 2:
            weights, bias = folded_projection(weights, bias, cosine, sine)
        matrices[:, features, :HIDDEN] = weights
        offsets[:, features] = bias
    diagonals = dense_projection_diagonals(matrices, input_width=TILE_WIDTH, tile_width=TILE_WIDTH)
    # Evaluator consumes tile, diagonal, feature, then active row.
    return (np.moveaxis(diagonals[:, 0], 0, -1).astype("<f8", copy=False).tobytes()
            + b"".join(pack_rows(part).tobytes() for part in np.split(offsets, 2, axis=1)))


def qkv_plan(embeddings, gamma, projections, epsilon, theta, *, input_towers=INPUT_TOWERS, attention_layout=False,
             norm_rotation_keys=None):
    normalized = normalization_oracle(embeddings, gamma, epsilon)
    cosine, sine = default_rotary_coefficients(np.arange(len(embeddings)), FEATURES, theta)
    cosine, sine = cosine[0, 0].astype(np.float64), sine[0, 0].astype(np.float64)
    plans, tables = [], []
    for rows, prefix in TWO_DECODE_SHAPES:
        active = slice(prefix - rows, prefix)
        options = {} if norm_rotation_keys is None else {"rotation_keys": norm_rotation_keys}
        plans.append(normalization_plan(gamma, epsilon, rows, input_towers=input_towers, **options))
        tables.append(projection_table(projections, cosine[active], sine[active], attention_layout=attention_layout))
    return b"".join((*plans, *tables)), qkv_oracle(normalized, projections, cosine, sine)


def qkv_fixture(embeddings, gamma, projections, epsilon, theta):
    plan, (q, k, v) = qkv_plan(embeddings, gamma, projections, epsilon, theta)
    inputs, oracle = [], []
    for rows, prefix in TWO_DECODE_SHAPES:
        active = slice(prefix - rows, prefix)
        inputs.append(pack_rows(embeddings[active]))
        oracle.append((pack_rows(q[active]), pack_rows(np.concatenate((k[active], v[active]), axis=1))))
    return np.asarray(inputs).tobytes(), plan, np.asarray(oracle)


def read_qkv_projections(read, heads=HIDDEN // FEATURES, groups=KV_WIDTH // FEATURES):
    projections = []
    for name, width, count in (("q", HIDDEN, heads), ("k", KV_WIDTH, groups), ("v", KV_WIDTH, groups)):
        prefix = f"model.layers.0.self_attn.{name}_proj"
        selected = slice(count * FEATURES)
        projections.append((read(f"{prefix}.weight", (width, HIDDEN), selected),
                             read(f"{prefix}.bias", (width,), selected)))
    return projections


def benchmark(checkpoint, probe):
    started = perf_counter()
    config, read, monitor = checkpoint_reader(checkpoint)
    embeddings, gamma = read_normalization_inputs(read)
    projections = read_qkv_projections(read)
    fixture, plan, expected = qkv_fixture(
        embeddings, gamma, projections, config["rms_norm_eps"], config["rope_theta"],
    )
    monitor.observe()
    staging = monitor.report(
        scope="driver sampled before and between checkpoint reads and after planning; inter-sample peaks may be missed",
    )
    memory = {}
    output = run_roles(probe, fixture, packed_plan=plan, unary_dense=True, two_decodes=True,
                       timeout=600, resource_report=memory)
    actual = np.frombuffer(output, dtype="<f8").reshape(expected.shape)
    difference = np.abs(actual - expected).reshape(len(TWO_DECODE_SHAPES), 2, TILE_WIDTH, ROWS)
    errors = {
        "q": difference[:, 0, :HIDDEN].max(axis=(1, 2)).tolist(),
        "k": difference[:, 1, :KV_WIDTH].max(axis=(1, 2)).tolist(),
        "v": difference[:, 1, KV_WIDTH:2 * KV_WIDTH].max(axis=(1, 2)).tolist(),
        "padding_features": np.maximum(difference[:, 0, HIDDEN:].max(axis=(1, 2)),
                                       difference[:, 1, 2 * KV_WIDTH:].max(axis=(1, 2))).tolist(),
    }
    if not np.all(difference <= CONTEXT_CKKS_ATOL):
        raise ValueError(f"encrypted QKV/RoPE differs from dense checkpoint oracle: {errors}")
    return {
        "scope": "local checkpoint-backed Qwen2.5 layer-0 input RMSNorm, dense QKV and RoPE",
        "checkpoint": checkpoint.name,
        "token_ids": CHECKPOINT_TOKENS,
        "hidden_channels": HIDDEN,
        "query_heads": HIDDEN // FEATURES,
        "kv_heads": KV_WIDTH // FEATURES,
        "input_towers": INPUT_TOWERS,
        "output_towers": 2,
        "slots_checked_per_phase": 2 * SLOTS,
        "max_abs_error_per_phase": errors,
        "tolerance": CONTEXT_CKKS_ATOL,
        "plan_bytes": len(plan),
        "memory": memory,
        "checkpoint_staging": staging,
        "elapsed_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--openfhe-probe", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.checkpoint, args.openfhe_probe.resolve()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
