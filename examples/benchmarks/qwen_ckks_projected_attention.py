"""Compare context, fused O tile and encrypted residual on a generated Qwen2 slice."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import Mock

import numpy as np

from pllm.runtime import ckks_provider as provider
from pllm.runtime.ckks_diagonal_chain import (
    CONTEXT_CKKS_ATOL,
    EXP_COEFFICIENTS,
    FEATURES,
    NEXUS_DENOMINATOR,
    NEXUS_RECIPROCAL_ITERATIONS,
    NEXUS_ROW_SCALE,
    OUTPUT_DEPTH,
    POSITIONS,
    RECIPROCAL_ITERATIONS,
    ROW_SCALE,
    SHAPES,
    EncryptedDiagonalAttention,
    residual_cost,
)


def generated_layer(*, with_inputs=False, tokens=SHAPES[-1][1]):
    """Generate one 64-wide query head and its KV head from a 128-wide input."""
    rng = np.random.default_rng(625)
    hidden = 2 * FEATURES
    inputs = rng.normal(0, 0.25, (tokens, hidden))
    q, k, v = [
        inputs @ rng.normal(0, 1 / np.sqrt(hidden), (hidden, FEATURES))
        + rng.normal(0, 0.025, FEATURES)
        for _ in range(3)
    ]
    frequencies = 10000 ** (-np.arange(0, FEATURES, 2) / FEATURES)
    angles = np.outer(np.arange(len(inputs)), np.tile(frequencies, 2))

    def rope(x):
        left, right = np.split(x, 2, axis=-1)
        return x * np.cos(angles) + np.concatenate((-right, left), axis=-1) * np.sin(angles)

    qkv = (rope(q), rope(k), v)
    return (qkv, inputs) if with_inputs else qkv


def oracle(q, k, v, *, nexus, projected, residual_input=None):
    rows, prefix = len(q), len(k)
    active = np.arange(prefix - rows + 1, prefix + 1)
    visible = np.arange(prefix) < active[:, None]
    scores = q @ (k - k[0]).T / np.sqrt(FEATURES)
    if np.max(np.abs(scores[visible])) > 2:
        raise ValueError("generated scores exceed the qualified exponential interval")
    if nexus:
        exponent = (1 + scores / NEXUS_DENOMINATOR) ** NEXUS_DENOMINATOR
        scale, steps = NEXUS_ROW_SCALE, NEXUS_RECIPROCAL_ITERATIONS
    else:
        exponent = np.polynomial.polynomial.polyval(scores / 2, EXP_COEFFICIENTS) ** 2
        scale, steps = ROW_SCALE, RECIPROCAL_ITERATIONS
    weights = np.where(visible, exponent * scale / active[:, None], 0)
    denominator = weights.sum(axis=1)
    if np.any(np.abs(1 - denominator) >= 1):
        raise ValueError("generated denominators exceed the qualified reciprocal interval")
    inverse = (1 - (1 - denominator) ** (2**steps)) / denominator
    context = (weights @ v) * inverse[:, None]
    if projected:
        projection = np.eye(FEATURES) * 0.5
        for feature in range(FEATURES):
            projection[feature, (feature + 1) % FEATURES] = -0.25
        # Dense oracle selects the original second half, independently of
        # the encrypted layout and the residual frame metadata.
        block = context @ projection.T
        return block if residual_input is None else block + residual_input[:, 64:128]
    return context


def run_arm(seal, native, qkv, operator, *, nexus, resident, projected, residual_inputs=None):
    q, k, v = qkv
    with TemporaryDirectory(prefix="pllm-ckks-projection-") as work:
        started = perf_counter()
        client, connection = provider.open_session(
            seal, native, Path(work), operator=operator, width=POSITIONS, queries=len(SHAPES),
            binding=hashlib.sha256(f"generated-qwen2|625|{operator}".encode()).digest(),
        )
        setup_seconds = perf_counter() - started
        setup_bytes = connection.setup_bytes
        decryptor = Mock(wraps=client.decryptor)
        client.decryptor = decryptor
        try:
            engine = EncryptedDiagonalAttention(client, connection, nexus=nexus, resident_cache=resident)
            phases = []
            for ordinal, (rows, prefix) in enumerate(SHAPES):
                queries = q[prefix - rows:prefix]
                residual = None if residual_inputs is None else residual_inputs[prefix - rows:prefix]
                expected = oracle(queries, k[:prefix], v[:prefix], nexus=nexus, projected=projected,
                                  residual_input=residual)
                append_start = prefix - rows if resident else 0
                request_before, reply_before = connection.request_bytes, connection.reply_bytes
                counts = Counter(engine.operation_counts)
                started = perf_counter()
                actual = engine.context(
                    queries, k[append_start:prefix], v[append_start:prefix], 1 / np.sqrt(FEATURES),
                    residual_input=residual,
                )
                seconds = perf_counter() - started
                error = float(np.max(np.abs(actual - expected)))
                if error > CONTEXT_CKKS_ATOL or decryptor.decrypt.call_count != ordinal + 1:
                    raise ValueError(f"CKKS output or client decryption count differs: {error=}")
                if resident and engine.cache_remaining_levels != [OUTPUT_DEPTH, OUTPUT_DEPTH]:
                    raise ValueError("resident K/V did not retain input levels")
                # Client.receive independently checks expected level, scale and size before decryption.
                state = {"remaining_levels": client.parameters["depth"] - OUTPUT_DEPTH, "scale": float(2**40)}
                if projected and engine.output_state != state:
                    raise ValueError("evaluator output metadata differs from client contract")
                phases.append({
                    "rows": rows, "causal_prefix": prefix, "new_kv_rows_sent": prefix - append_start,
                    "final_outputs_checked": actual.size, "max_abs_error_vs_dense_recipe": error,
                    "client_decryptions": 1, "output_state": state,
                    "cache_remaining_levels": engine.cache_remaining_levels,
                    "request_bytes": connection.request_bytes - request_before,
                    "reply_bytes": connection.reply_bytes - reply_before,
                    "seconds": seconds, "operation_counts": dict(Counter(engine.operation_counts) - counts),
                })
            sent = connection.request_bytes
            try:
                engine.context(q[-1:], k[-1:], v[-1:], 1 / np.sqrt(FEATURES))
            except ValueError as error:
                if str(error) != "encrypted diagonal attention schedule is complete":
                    raise
            else:
                raise RuntimeError("accepted an attention schedule overrun")
            if connection.request_bytes != sent or client.alive or decryptor.decrypt.call_count != len(SHAPES):
                raise RuntimeError("overrun did not preserve retired client state")
        finally:
            client.retire()
            connection.close()
    if connection.process.returncode != 0:
        raise RuntimeError("CKKS evaluator did not retire cleanly")
    report = {"setup_bytes": setup_bytes, "setup_seconds": setup_seconds, "phases": phases, "overrun_rejected": True}
    if residual_inputs is not None:
        report["residual_capacity_charge"] = residual_cost(client.parameters)
        report["residual_input_remaining_levels"] = client.parameters["depth"]
    if projected:
        report["allocation_bytes_estimate"] = client.parameters["allocation_bytes_estimate"]
    return report


def benchmark(*, residual=False):
    import _sealapi_cpp as seal
    from pllm import _native

    qkv, inputs = generated_layer(with_inputs=True)
    methods = (
        ("thor", provider.ENCRYPTED_DIAGONAL_ATTENTION, provider.PROJECTED_DIAGONAL_ATTENTION,
         provider.RESIDUAL_DIAGONAL_ATTENTION),
        ("nexus", provider.NEXUS_DIAGONAL_ATTENTION, provider.PROJECTED_NEXUS_ATTENTION,
         provider.RESIDUAL_NEXUS_ATTENTION),
        ("cachemir", provider.RESIDENT_DIAGONAL_ATTENTION, provider.PROJECTED_RESIDENT_ATTENTION,
         provider.RESIDUAL_RESIDENT_ATTENTION),
    )
    arms = {}
    for method, baseline_operator, projected_operator, residual_operator in methods:
        options = {"nexus": method == "nexus", "resident": method == "cachemir"}
        baseline = run_arm(seal, _native, qkv, projected_operator if residual else baseline_operator,
                           projected=residual, **options)
        projected = run_arm(seal, _native, qkv, residual_operator if residual else projected_operator,
                            projected=True, residual_inputs=inputs if residual else None, **options)
        expected_delta = (
            {"ciphertext_additions": 1, "modulus_switches": 1} if residual else
            {"ciphertext_additions": 1, "plaintext_multiplications": 1, "rescales": 1,
             "rotations": 1, "scale_normalizations": 1}
        )
        deltas = []
        for start, end in zip(baseline["phases"], projected["phases"], strict=True):
            initial_counts, final_counts = start["operation_counts"], end["operation_counts"]
            delta = {key: final_counts.get(key, 0) - initial_counts.get(key, 0)
                     for key in sorted(initial_counts.keys() | final_counts.keys())}
            delta = {key: value for key, value in delta.items() if value}
            if delta != expected_delta:
                raise RuntimeError(f"output cost differs from the declared schedule: {delta}")
            request_delta = end["request_bytes"] - start["request_bytes"]
            if residual and request_delta != projected["residual_capacity_charge"]["request_bytes"]:
                raise RuntimeError("observed residual request cost differs from the admitted frame")
            deltas.append({
                **{key: end[key] - start[key] for key in ("request_bytes", "reply_bytes", "seconds")},
                "remaining_levels": end["output_state"]["remaining_levels"] - start["output_state"]["remaining_levels"],
                "scale": end["output_state"]["scale"] - start["output_state"]["scale"],
                "operation_counts": delta,
            })
        arms[method] = {
            "projected_control" if residual else "baseline": baseline,
            "projected_residual" if residual else "projected": projected,
            "phase_deltas": deltas,
            "setup_bytes_delta": projected["setup_bytes"] - baseline["setup_bytes"],
        }
    scope = "local, generated Qwen2 one-head O tile; prefill 4 plus decode 1"
    if residual:
        scope += "; encrypted original input channels [64, 128)"
    return {"scope": scope, "arms": arms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residual", action="store_true", help="compare projected control against projected plus residual")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    report = benchmark(residual=args.residual)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(args.output)
