"""Qualify encrypted Qwen2.5-0.5B layer-0 input RMSNorm on local OpenFHE."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_refresh_roles import UNARY_INPUT_TOWERS, run_roles
from examples.benchmarks.qwen_ckks_backend_residual import CHECKPOINT_TOKENS, SLOTS, TWO_DECODE_SHAPES, checkpoint_reader
from pllm.runtime.ckks_diagonal_chain import CONTEXT_CKKS_ATOL, ROWS
from pllm.runtime.ckks_normalization import SCALED_ENERGY_RANGE, packed_rms_norm

HIDDEN = 896
INPUT_GAIN = 64
OUTPUT_TOWERS = 2
# Subset of the existing refresh key map. No additional keys.
ROTATIONS = (4, 16, 32, 64, 256, 512)


def pack_rows(features):
    packed = np.zeros((SLOTS // ROWS, ROWS), dtype="<f8")
    packed[:features.shape[1], :len(features)] = features.T
    return packed.ravel()


def normalization_fixture(embeddings, gamma, epsilon):
    # Independent float64 RMSNorm applied to checkpoint BF16 values widened
    # on read. No BF16 activation rounding is emulated in this profile.
    energy = np.mean(embeddings.astype(np.float64)**2, axis=1, keepdims=True) + epsilon
    lower, upper = SCALED_ENERGY_RANGE
    if np.any(energy * INPUT_GAIN**2 < lower) or np.any(energy * INPUT_GAIN**2 > upper):
        raise ValueError("fixture exceeds the public CKKS RMSNorm energy profile")
    expected = embeddings / np.sqrt(energy) * gamma
    inputs, plans, outputs = [], [], []
    for rows, prefix in TWO_DECODE_SHAPES:
        block = slice(prefix - rows, prefix)
        program = PackedSchedule(SLOTS, UNARY_INPUT_TOWERS, unary=True)
        result = packed_rms_norm(
            program, 0, gamma, active_rows=rows, row_stride=ROWS, epsilon=epsilon,
            input_gain=INPUT_GAIN, rotation_keys=ROTATIONS,
        )
        inputs.append(pack_rows(embeddings[block]))
        plans.append(program.encode(result, output_towers=OUTPUT_TOWERS))
        reference = pack_rows(expected[block])
        outputs.append((reference, np.square(reference)))
    return np.asarray(inputs).tobytes(), b"".join(plans), np.asarray(outputs)


def benchmark(checkpoint, probe):
    started = perf_counter()
    config, read, monitor = checkpoint_reader(checkpoint)
    embeddings = np.concatenate([
        read("model.embed_tokens.weight", (151936, HIDDEN), slice(token, token + 1)) for token in CHECKPOINT_TOKENS
    ])
    gamma = read("model.layers.0.input_layernorm.weight", (HIDDEN,), slice(None))
    epsilon = config["rms_norm_eps"]
    fixture, plan, expected = normalization_fixture(embeddings, gamma, epsilon)
    staging = monitor.report(
        scope="driver sampled before and between checkpoint reads; inter-sample peaks may be missed",
    )
    memory = {}
    output = run_roles(probe, fixture, packed_plan=plan, unary=True, two_decodes=True, resource_report=memory)
    actual = np.frombuffer(output, dtype="<f8").reshape(expected.shape)
    error = np.max(np.abs(actual - expected), axis=2)
    if not np.all(error <= CONTEXT_CKKS_ATOL):
        raise ValueError(f"encrypted RMSNorm differs from the checkpoint oracle: {error.tolist()}")
    return {
        "scope": "local checkpoint-backed Qwen2.5 layer-0 input RMSNorm, refresh, square and rescale",
        "checkpoint": checkpoint.name,
        "token_ids": CHECKPOINT_TOKENS,
        "hidden_channels": HIDDEN,
        "epsilon": epsilon,
        "scaled_energy_range": SCALED_ENERGY_RANGE,
        "input_gain": INPUT_GAIN,
        "input_towers": UNARY_INPUT_TOWERS,
        "refresh_entry_towers": OUTPUT_TOWERS,
        "refreshed_towers": 4,
        "square_output_towers": 3,
        "slots_checked_per_output_per_phase": SLOTS,
        "max_abs_error_per_phase": error[:, 0].tolist(),
        "square_max_abs_error_per_phase": error[:, 1].tolist(),
        "tolerance": CONTEXT_CKKS_ATOL,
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
