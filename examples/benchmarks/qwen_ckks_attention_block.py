"""Qualify checkpoint-backed encrypted GQA and dense O projection with OpenFHE."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_refresh_roles import (
    BLOCK_SCORE_TOWERS,
    BLOCK_VALUE_TOWERS,
    COMPOSED_INPUT_TOWERS,
    run_roles,
)
from examples.benchmarks.qwen_ckks_backend_residual import (
    CHECKPOINT_TOKENS,
    SLOTS,
    TWO_DECODE_SHAPES,
    checkpoint_layer,
    checkpoint_reader,
)
from examples.benchmarks.qwen_ckks_qkv import qkv_plan, read_qkv_projections
from examples.benchmarks.qwen_ckks_rms_norm import HIDDEN, pack_rows, read_normalization_inputs
from pllm.runtime.ckks_diagonal_chain import (
    CONTEXT_CKKS_ATOL,
    FEATURES,
    MEAN_CENTERED_SCORE_RANGE,
    OUTPUT_DEPTH,
    POSITIONS,
    ROWS,
    attention_context,
    dense_projection_diagonals,
    mean_centered_attention_context,
    pack_attention_anchor,
    pack_attention_operands,
    pack_diagonal_zero,
    pack_score_shift,
)


# Approximate exp(score/2) on [-20, 0], after the encrypted row-max shift.
# Degree-15 Chebyshev interpolation of exp(4*x - 5) for x in [-1.25, 1.25],
# converted to the power basis for the shared balanced polynomial evaluator.
SCORE_RANGE = 20
EXPONENTIAL = tuple(value / 2**i for i, value in enumerate((
    0.006737944924624373, 0.05390357504865151, 0.21561498332245443, 0.5749717864328886,
    1.149906544180418, 1.8398921516333098, 2.453952893643514, 2.8040080908934972,
    2.7962894370283533, 2.488786115323244, 2.0333724989179696, 1.4680873005775015,
    0.8501294696160002, 0.5414965760768001, 0.5126730174464005, 0.26088847861350417,
)))


def balanced_operands(q, k):
    """Transfers public power-of-two feature gains between Q and K.

    The local fixture derives the packing gains on the client. The evaluator's
    plan does not receive gains, actual logits, or the location of a maximum.
    """
    k = k.astype(np.float64)
    k -= (k.max(axis=0) + k.min(axis=0)) / 2
    gain = np.exp2(np.ceil(np.log2(np.maximum(0.125, np.max(np.abs(k), axis=0) / 2))))
    return q * np.repeat(gain, q.shape[1] // k.shape[1], axis=0), k / gain


def block_fixture(qkv, inputs, weights, *, evaluator_centered=False, composed_attention=False,
                  continuation=False):
    q, k, v = (array.astype(np.float64) for array in qkv)
    heads, groups = q.shape[1], k.shape[1]
    grouped = np.arange(heads) // (heads // groups)
    # Fixed gains preserve QK and bound packing magnitude without looking
    # at the prompt, forecasting decode rows or measuring feature extrema.
    query, key = (q * 8, k / 8) if evaluator_centered else balanced_operands(q, k)
    fixture, plans, expected = [], [], []
    for ordinal, (rows, prefix) in enumerate(TWO_DECODE_SHAPES):
        start = prefix - rows
        keep = np.arange(prefix) <= np.arange(start, prefix)[:, None]
        # Clear arithmetic here is the independent oracle and numeric
        # fixture check. The evaluator-centered request never carries it.
        scores = np.einsum("rhd,phd->hrp", q[start:prefix], k[:prefix, grouped]) / math.sqrt(FEATURES)
        maxima = np.max(np.where(keep, scores, -np.inf), axis=2, keepdims=True)
        probabilities = np.where(keep, np.exp(np.where(keep, scores - maxima, 0)), 0)
        denominator = probabilities.sum(axis=-1, keepdims=True)
        probabilities /= denominator
        heads_out = np.einsum("hrp,phd->rhd", probabilities, v[:prefix, grouped]).reshape(rows, -1)
        projected = heads_out @ weights.T + inputs[start:prefix]
        # Independent exact-softmax and dense-matrix oracle; each 4096-slot
        # output carries two distinct 64-channel blocks, with zero padding.
        stride = POSITIONS * ROWS
        block = np.zeros((heads // 2, 2 * FEATURES, stride))
        block[:, :, :rows] = projected.T.reshape(heads // 2, 2 * FEATURES, rows)
        packed = block.reshape(heads // 2, SLOTS)
        expected.append((packed, np.square(packed)))

        if evaluator_centered:
            means = np.where(keep, scores, 0).sum(axis=-1, keepdims=True) / keep.sum(axis=-1, keepdims=True)
            centered = (scores - means)[:, keep]
            lower, upper = MEAN_CENTERED_SCORE_RANGE
            if centered.min() < lower or centered.max() > upper:
                raise ValueError("checkpoint scores exceed the mean-centered polynomial profile")
            shift = 17 if continuation else 0
            program = PackedSchedule(SLOTS, BLOCK_SCORE_TOWERS + shift, value_towers=BLOCK_VALUE_TOWERS + shift)
            result = mean_centered_attention_context(program, 0, 1, 2, ordinal=ordinal, shapes=TWO_DECODE_SHAPES)
        else:
            anchored = scores - scores[:, :, :1]
            anchored_maxima = np.max(np.where(keep, anchored, -np.inf), axis=2)
            if (anchored - anchored_maxima[:, :, None])[:, keep].min() < -SCORE_RANGE:
                raise ValueError("checkpoint scores exceed the shifted polynomial profile")
            offsets = 1.25 - anchored_maxima / 8
            program = PackedSchedule(SLOTS, OUTPUT_DEPTH + 2, score_shift=True)
            result = attention_context(
                program, 0, 1, 2, ordinal=ordinal, shapes=TWO_DECODE_SHAPES,
                score_shift=3, exponential=EXPONENTIAL, row_scale=lambda active: 2 / (active + 1),
            )
        plans.append(program.encode(result, output_towers=20 if continuation else 3))

        if not composed_attention:
            dummy = query[start:prefix, 0]
            for group in range(groups):
                _, packed_k, packed_v = pack_attention_operands(
                    dummy, key[start:prefix, group], v[start:prefix, group], 1 / math.sqrt(FEATURES),
                    ordinal=ordinal, slots=SLOTS, resident=True, shapes=TWO_DECODE_SHAPES,
                )
                fixture.extend((packed_k, packed_v))
                if ordinal == 0 and not evaluator_centered:
                    fixture.append(pack_attention_anchor(key[0, group], SLOTS))
            for head, group in enumerate(grouped):
                packed_q, _, _ = pack_attention_operands(
                    query[start:prefix, head], key[start:prefix, group], v[start:prefix, group],
                    1 / ((8 if evaluator_centered else 4) * math.sqrt(FEATURES)),
                    ordinal=ordinal, slots=SLOTS, resident=True, shapes=TWO_DECODE_SHAPES,
                )
                fixture.append(packed_q)
                if not evaluator_centered:
                    fixture.append(pack_score_shift(offsets[head], SLOTS, ordinal=ordinal, shapes=TWO_DECODE_SHAPES))
        for tile in range(heads // 2):
            residual = inputs[start:prefix, tile * 2 * FEATURES:(tile + 1) * 2 * FEATURES]
            first, second = np.split(residual, 2, axis=1)
            fixture.append(pack_diagonal_zero(first, SLOTS)[:SLOTS // 2] + pack_diagonal_zero(second, SLOTS)[:SLOTS // 2])
    plan = b"".join(plans) + dense_projection_diagonals(weights).astype("<f8").tobytes()
    return np.asarray(fixture, dtype="<f8").tobytes(), plan, np.asarray(expected)


def composed_fixture(checkpoint, head_count):
    config, read, monitor = checkpoint_reader(checkpoint)
    embeddings, gamma = read_normalization_inputs(read)
    heads, groups = (head_count, 1) if head_count is not None else (HIDDEN // FEATURES, 2)
    projections = read_qkv_projections(read, heads, groups)
    hidden = heads * FEATURES
    weights = read("model.layers.0.self_attn.o_proj.weight", (HIDDEN, HIDDEN), slice(hidden))[:, :hidden]
    qkv_evaluation, qkv = qkv_plan(
        embeddings, gamma, projections, config["rms_norm_eps"], config["rope_theta"],
        input_towers=COMPOSED_INPUT_TOWERS, attention_layout=True,
    )
    q, k, v = (values.reshape(len(values), -1, FEATURES) for values in qkv)
    residual, attention_plan, expected = block_fixture(
        (q, k, v), embeddings[:, :hidden], weights, evaluator_centered=True, composed_attention=True,
    )
    tiles = np.frombuffer(residual, dtype="<f8").reshape(len(TWO_DECODE_SHAPES), heads // 2, SLOTS)
    inputs = np.stack([pack_rows(embeddings[prefix - rows:prefix]) for rows, prefix in TWO_DECODE_SHAPES])
    fixture = np.concatenate((inputs[:, None], tiles), axis=1).tobytes()
    monitor.observe()
    staging = monitor.report(
        scope="driver sampled before and between checkpoint reads and after planning; inter-sample peaks may be missed",
    )
    return fixture, attention_plan + qkv_evaluation, expected[:, :1], staging, heads, groups


def benchmark(checkpoint, probe, *, head_count=None, evaluator_centered=False, composed_attention=False):
    started = perf_counter()
    if composed_attention:
        fixture, plan, expected, staging, heads, groups = composed_fixture(checkpoint, head_count)
        evaluator_centered = True
    else:
        (qkv, inputs, weights), staging = checkpoint_layer(checkpoint, TWO_DECODE_SHAPES[-1][1], full_attention=True)
        if head_count is not None:
            q, k, v = qkv
            qkv = q[:, :head_count], k[:, :1], v[:, :1]
            inputs, weights = inputs[:, :head_count * FEATURES], weights[:head_count * FEATURES, :head_count * FEATURES]
        heads, groups = qkv[0].shape[1], qkv[1].shape[1]
        fixture, plan, expected = block_fixture(qkv, inputs, weights, evaluator_centered=evaluator_centered)
    memory = {}
    output = run_roles(probe, fixture, packed_plan=plan, resident_kv=True, two_decodes=True,
                       attention_block=(heads, groups), evaluator_centered=evaluator_centered,
                       composed_attention=composed_attention, timeout=2700 if composed_attention else 900,
                       resource_report=memory)
    actual = np.frombuffer(output, dtype="<f8").reshape(expected.shape)
    errors = np.max(np.abs(actual - expected), axis=(2, 3))
    if not np.all(errors <= CONTEXT_CKKS_ATOL):
        raise ValueError(f"encrypted attention differs from exact causal softmax and dense O oracle: {errors.tolist()}")
    return {
        "scope": (
            "local checkpoint-backed Qwen2 layer-0 input RMSNorm, dense QKV/RoPE, resident GQA, dense O and residual"
            if composed_attention else
            "local checkpoint-backed Qwen2 layer-0 GQA, dense O, residual, refresh, square and rescale"
        ),
        "checkpoint": str(checkpoint.name),
        "token_ids": CHECKPOINT_TOKENS,
        "query_heads": heads,
        "kv_heads": groups,
        "hidden_channels": heads * FEATURES,
        "score_stabilization": (
            "evaluator-computed encrypted row mean and staged normalization" if evaluator_centered
            else "client-computed row maximum, encrypted before sending"
        ),
        "qk_input_towers": BLOCK_SCORE_TOWERS if evaluator_centered else OUTPUT_DEPTH + 2,
        "context_towers": 3,
        "tolerance": CONTEXT_CKKS_ATOL,
        "input_towers": COMPOSED_INPUT_TOWERS if composed_attention else None,
        "results": [
            {"rows": rows, "causal_prefix": prefix, "slots_checked_per_output": expected[phase, 0].size,
             "max_abs_error": float(error[0]),
             **({"square_max_abs_error": float(error[1])} if not composed_attention else {})}
            for phase, ((rows, prefix), error) in enumerate(zip(TWO_DECODE_SHAPES, errors, strict=True))
        ],
        "memory": memory,
        "checkpoint_staging": staging,
        "elapsed_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--openfhe-probe", type=Path, required=True)
    parser.add_argument("--two-head-control", action="store_true", help="run only the first dense 128×128 tile")
    parser.add_argument("--evaluator-centered", action="store_true", help="stabilize scores without a client shift")
    parser.add_argument("--composed-attention", action="store_true",
                        help="consume encrypted embeddings and compose RMSNorm/QKV/RoPE without bootstrapping")
    args = parser.parse_args()
    report = benchmark(args.checkpoint, args.openfhe_probe.resolve(), head_count=2 if args.two_head_control else None,
                        evaluator_centered=args.evaluator_centered, composed_attention=args.composed_attention)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
