"""Run the same generated Qwen residual add against two local CKKS adapters."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from examples.benchmarks.qwen_ckks_projected_attention import generated_layer, oracle
from pllm.runtime import ckks_reference
from pllm.runtime.ckks_backend import Capability, Profile
from pllm.runtime.ckks_diagonal_chain import (
    CONTEXT_CKKS_ATOL,
    FEATURES,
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


def seal_residual(projection, residual):
    import _sealapi_cpp as seal
    from pllm import _native

    binding = hashlib.sha256(SEAL.id.encode()).digest()
    with TemporaryDirectory(prefix="pllm-seal-residual-") as directory:
        client, provider, _ = ckks_reference.setup(
            seal, _native, Path(directory), depth=1, rotation_steps=(), relinearization=False,
            live_ciphertexts=4, queries=1, binding=binding,
        )
        try:
            if client.encoder.slot_count() != SLOTS:
                raise ValueError("SEAL slot count differs from the admitted profile")
            request = client.request(projection)
            operand = client.encrypt_frame(residual)

            def evaluate(arithmetic, encrypted_projection):
                depleted = arithmetic.multiply_plain(encrypted_projection, 1.0)
                return add_residual(arithmetic, depleted, lambda: provider.load_input(operand))

            return client.receive(provider.evaluate(request, evaluate), output_depth=1)
        finally:
            provider.retire()
            client.retire()


def openfhe_residual(executable, projection, residual):
    fixture = np.asarray((projection, residual), dtype="<f8")
    reply = subprocess.run(
        [str(executable), "residual-add-v1"], input=fixture.tobytes(),
        stdout=subprocess.PIPE, check=True, timeout=30,
    ).stdout
    if len(reply) != SLOTS * fixture.itemsize:
        raise ValueError("OpenFHE output length differs from the admitted profile")
    return np.frombuffer(reply, dtype="<f8")


def benchmark(backends, *, require_refresh=False):
    backends = tuple(backends)
    if not backends:
        raise ValueError("select at least one CKKS backend")
    capabilities = {Capability.RESIDUAL_ADD}
    if require_refresh:
        capabilities.add(Capability.REAL_REFRESH)
    # Admit every selected arm before generating inputs or opening a session.
    for profile, _ in backends:
        profile.admit(slots=SLOTS, scale_bits=SCALE_BITS, classical_security_bits=SECURITY_BITS,
                      capabilities=capabilities)

    (q, k, v), inputs = generated_layer(with_inputs=True)
    results = []
    for rows, prefix in SHAPES:
        start = prefix - rows
        projection = oracle(q[start:prefix], k[:prefix], v[:prefix], nexus=False, projected=True)
        residual = inputs[start:prefix, 64:128]
        if max(np.abs(projection).max(), np.abs(residual).max()) > 1:
            raise ValueError("generated residual fixture exceeds the admitted input range")
        packed_projection = pack_diagonal_zero(projection, SLOTS)
        packed_residual = pack_diagonal_zero(residual, SLOTS)

        # Dense oracle places valid rows independently of the shared packer.
        expected = np.zeros(SLOTS)
        block = projection + residual
        for base in range(0, SLOTS, FEATURES * POSITIONS * ROWS):
            for feature in range(FEATURES):
                offset = base + feature * POSITIONS * ROWS
                expected[offset:offset + rows] = block[:, feature]

        for profile, evaluate in backends:
            actual = np.asarray(evaluate(packed_projection, packed_residual))
            if actual.shape != expected.shape or not np.isfinite(actual).all():
                raise ValueError(f"{profile.id} returned an invalid residual output")
            max_error = float(np.max(np.abs(actual - expected)))
            if max_error > CONTEXT_CKKS_ATOL:
                raise ValueError(f"{profile.id} residual error {max_error:.3g} exceeds tolerance")
            results.append({
                "profile": profile.id, "phase": "prefill" if start == 0 else "decode",
                "rows": rows, "slots_checked": SLOTS, "max_abs_error": max_error,
            })
    return {
        "scope": "local generated Qwen2 residual add; clear dense projection fixture",
        "tolerance": CONTEXT_CKKS_ATOL,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("seal", "openfhe", "both"), default="both")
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
        backends.append((OPENFHE, lambda x, y: openfhe_residual(executable, x, y)))
    try:
        report = benchmark(backends, require_refresh=args.require_refresh)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
