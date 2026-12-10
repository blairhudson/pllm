"""Compare local CKKS residual adapters or check OpenFHE refresh and continuation."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from examples.benchmarks.openfhe_refresh_roles import run_roles
from examples.benchmarks.qwen_ckks_projected_attention import generated_layer, oracle
from pllm.runtime import ckks_reference
from pllm.runtime.ckks_backend import Capability, Profile
from pllm.runtime.ckks_diagonal_chain import (
    CONTEXT_CKKS_ATOL,
    FEATURES,
    OUTPUT_CHANNEL_OFFSET,
    POSITIONS,
    ROWS,
    SHAPES,
    add_residual,
    pack_diagonal_zero,
)


SLOTS = 4096
SCALE_BITS = 40
SECURITY_BITS = 128
SEAL = Profile("seal-4.3.3-ckks-residual-v1", SLOTS, SCALE_BITS, SECURITY_BITS,
               frozenset({Capability.RESIDUAL_ADD}))
OPENFHE = Profile("openfhe-1.6.1-ckks-residual-v1", SLOTS, SCALE_BITS, SECURITY_BITS,
                   frozenset({Capability.RESIDUAL_ADD}))
# Explicit conformance candidate; never selected for shallow runs.
OPENFHE_REFRESH = Profile("openfhe-1.6.1-ckks-real-refresh-v1", SLOTS, 57, SECURITY_BITS,
                           frozenset({Capability.RESIDUAL_ADD, Capability.REAL_REFRESH}))


def seal_residual(operands):
    import _sealapi_cpp as seal
    from pllm import _native

    binding = hashlib.sha256(SEAL.id.encode()).digest()
    with TemporaryDirectory(prefix="pllm-seal-residual-") as directory:
        client, provider, _ = ckks_reference.setup(
            seal, _native, Path(directory), depth=1, rotation_steps=(), relinearization=False,
            live_ciphertexts=4, queries=len(operands), binding=binding,
        )
        try:
            if client.encoder.slot_count() != SLOTS:
                raise ValueError("SEAL slot count differs from the admitted profile")
            outputs = []
            for projection, residual in operands:
                request = client.request(projection)
                operand = client.encrypt_frame(residual)

                def evaluate(arithmetic, encrypted_projection):
                    depleted = arithmetic.multiply_plain(encrypted_projection, 1.0)
                    return add_residual(arithmetic, depleted, lambda: provider.load_input(operand))

                outputs.append(client.receive(provider.evaluate(request, evaluate), output_depth=1))
            return outputs
        finally:
            provider.retire()
            client.retire()


def openfhe_residual(executable, operands):
    fixture = np.asarray(operands, dtype="<f8")
    reply = subprocess.run(
        [str(executable), "residual-add-v1"], input=fixture.tobytes(),
        stdout=subprocess.PIPE, check=True, timeout=30,
    ).stdout
    if len(reply) != len(operands) * SLOTS * fixture.itemsize:
        raise ValueError("OpenFHE output length differs from the admitted profile")
    return np.frombuffer(reply, dtype="<f8").reshape(len(operands), SLOTS)


def openfhe_refresh(executable, operands, *, resource_report):
    fixture = np.asarray(operands, dtype="<f8")
    reply = run_roles(executable, fixture.tobytes(), resource_report=resource_report)
    if len(reply) != len(operands) * SLOTS * fixture.itemsize:
        raise ValueError("OpenFHE refresh output length differs from the admitted profile")
    return np.frombuffer(reply, dtype="<f8").reshape(len(operands), SLOTS)


def benchmark(backends, *, require_refresh=False, scale_bits=SCALE_BITS):
    backends = tuple(backends)
    if not backends:
        raise ValueError("select at least one CKKS backend")
    capabilities = {Capability.RESIDUAL_ADD}
    if require_refresh:
        capabilities.add(Capability.REAL_REFRESH)
    # Admit every selected arm before generating inputs or opening a session.
    for profile, _ in backends:
        profile.admit(slots=SLOTS, scale_bits=scale_bits, classical_security_bits=SECURITY_BITS,
                      capabilities=capabilities)

    (q, k, v), inputs = generated_layer(with_inputs=True)
    operands, expected_outputs = [], []
    for rows, prefix in SHAPES:
        start = prefix - rows
        projection = oracle(q[start:prefix], k[:prefix], v[:prefix], nexus=False, projected=True)
        residual = inputs[start:prefix, OUTPUT_CHANNEL_OFFSET:OUTPUT_CHANNEL_OFFSET + FEATURES]
        if max(np.abs(projection).max(), np.abs(residual).max()) > 1:
            raise ValueError("generated residual fixture exceeds the admitted input range")
        operands.append((pack_diagonal_zero(projection, SLOTS), pack_diagonal_zero(residual, SLOTS)))

        # Dense oracle places valid rows independently of the shared packer.
        expected = np.zeros(SLOTS)
        block = projection + residual
        for base in range(0, SLOTS, FEATURES * POSITIONS * ROWS):
            for feature in range(FEATURES):
                offset = base + feature * POSITIONS * ROWS
                expected[offset:offset + rows] = block[:, feature]

        expected_outputs.append(np.square(expected) if require_refresh else expected)

    results = []
    for profile, run_session in backends:
        outputs = np.asarray(run_session(operands))
        if outputs.shape != (len(SHAPES), SLOTS) or not np.isfinite(outputs).all():
            raise ValueError(f"{profile.id} returned an invalid output")
        failures = []
        for (rows, prefix), actual, expected in zip(SHAPES, outputs, expected_outputs, strict=True):
            phase = "prefill" if prefix == rows else "decode"
            max_error = float(np.max(np.abs(actual - expected)))
            if max_error > CONTEXT_CKKS_ATOL:
                failures.append(f"{phase}={max_error:.6g}")
            results.append({
                "profile": profile.id, "phase": phase,
                "rows": rows, "slots_checked": SLOTS, "max_abs_error": max_error,
            })
        if failures:
            raise ValueError(f"{profile.id} output error exceeds {CONTEXT_CKKS_ATOL:g}: {', '.join(failures)}")
    return {
        "scope": ("local generated Qwen2 residual add, refresh, square and rescale; clear dense projection fixture"
                  if require_refresh else "local generated Qwen2 residual add; clear dense projection fixture"),
        "tolerance": CONTEXT_CKKS_ATOL,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("seal", "openfhe", "both", "openfhe-refresh"), default="both")
    parser.add_argument("--openfhe-probe", type=Path)
    parser.add_argument("--require-refresh", action="store_true", help="require qualified real-slot refresh")
    args = parser.parse_args()
    backends = []
    if args.backend in ("seal", "both"):
        backends.append((SEAL, seal_residual))
    if args.backend in ("openfhe", "both"):
        if args.openfhe_probe is None:
            parser.error("--openfhe-probe is required for OpenFHE")
        executable = args.openfhe_probe.resolve()
        backends.append((OPENFHE, lambda operands: openfhe_residual(executable, operands)))
    refresh = args.backend == "openfhe-refresh"
    resource_report = {}
    if refresh:
        if args.openfhe_probe is None:
            parser.error("--openfhe-probe is required for OpenFHE refresh")
        executable = args.openfhe_probe.resolve()
        backends.append((OPENFHE_REFRESH, lambda operands: openfhe_refresh(
            executable, operands, resource_report=resource_report,
        )))
    try:
        report = benchmark(
            backends, require_refresh=args.require_refresh or refresh,
            scale_bits=OPENFHE_REFRESH.scale_bits if refresh else SCALE_BITS,
        )
    except ValueError as error:
        parser.error(str(error))
    if resource_report:
        report["memory"] = resource_report
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
