"""Compare local CKKS residual adapters or check OpenFHE refresh and continuation."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from examples.benchmarks.openfhe_refresh_roles import run_roles
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.qwen_ckks_projected_attention import generated_layer, oracle
from pllm.runtime import ckks_reference
from pllm.runtime.ckks_backend import Capability, Profile
from pllm.runtime.ckks_diagonal_chain import (
    CONTEXT_CKKS_ATOL,
    FEATURES,
    OUTPUT_CHANNEL_OFFSET,
    OUTPUT_DEPTH,
    POSITIONS,
    ROTATIONS,
    ROWS,
    SHAPES,
    add_residual,
    evaluate,
    output_projection_terms,
    pack_attention_anchor,
    pack_attention_operands,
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
OPENFHE_PROJECTED_REFRESH = Profile(
    "openfhe-1.6.1-ckks-projected-refresh-v1", SLOTS, OPENFHE_REFRESH.scale_bits, SECURITY_BITS,
    OPENFHE_REFRESH.capabilities | {Capability.PACKED_PUBLIC_PROJECTION},
)
OPENFHE_ATTENTION_REFRESH = Profile(
    "openfhe-1.6.1-ckks-attention-refresh-v1", SLOTS, OPENFHE_REFRESH.scale_bits, SECURITY_BITS,
    OPENFHE_PROJECTED_REFRESH.capabilities | {Capability.PACKED_ATTENTION},
)
OPENFHE_NEXUS_REFRESH = Profile(
    "openfhe-1.6.1-ckks-nexus-refresh-v1", SLOTS, OPENFHE_REFRESH.scale_bits, SECURITY_BITS,
    OPENFHE_ATTENTION_REFRESH.capabilities,
)
OPENFHE_RESIDENT_REFRESH = Profile(
    "openfhe-1.6.1-ckks-resident-refresh-v1", SLOTS, OPENFHE_REFRESH.scale_bits, SECURITY_BITS,
    OPENFHE_ATTENTION_REFRESH.capabilities | {Capability.RESIDENT_ENCRYPTED_KV},
)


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


def openfhe_refresh(executable, operands, *, resource_report, projected=False, packed_plan=None, anchor=None):
    fixture = np.asarray(operands, dtype="<f8").tobytes()
    if anchor is not None:
        fixture += np.asarray(anchor, dtype="<f8").tobytes()
    reply = run_roles(
        executable, fixture, resource_report=resource_report,
        projection_rotation=ROTATIONS[1] if projected and packed_plan is None else None,
        packed_plan=packed_plan, resident_kv=anchor is not None,
    )
    if len(reply) != len(operands) * SLOTS * np.dtype("<f8").itemsize:
        raise ValueError("OpenFHE refresh output length differs from the admitted profile")
    return np.frombuffer(reply, dtype="<f8").reshape(len(operands), SLOTS)


def benchmark(backends, *, require_refresh=False, projected=False, attention=False, nexus=False, resident=False,
              scale_bits=SCALE_BITS):
    backends = tuple(backends)
    if not backends:
        raise ValueError("select at least one CKKS backend")
    capabilities = {Capability.RESIDUAL_ADD}
    if resident:
        if nexus:
            raise ValueError("resident diagonal cache requires the polynomial softmax schedule")
        capabilities.add(Capability.RESIDENT_ENCRYPTED_KV)
    attention = attention or nexus or resident
    if attention:
        projected = True
        capabilities.add(Capability.PACKED_ATTENTION)
    if projected:
        require_refresh = True
        capabilities.add(Capability.PACKED_PUBLIC_PROJECTION)
    if require_refresh:
        capabilities.add(Capability.REAL_REFRESH)
    # Admit every selected arm before generating inputs or opening a session.
    for profile, _ in backends:
        profile.admit(slots=SLOTS, scale_bits=scale_bits, classical_security_bits=SECURITY_BITS,
                      capabilities=capabilities)

    (q, k, v), inputs = generated_layer(with_inputs=True)
    anchor = pack_attention_anchor(k[0], SLOTS) if resident else None
    operands, expected_outputs, plans = [], [], []
    for ordinal, (rows, prefix) in enumerate(SHAPES):
        start = prefix - rows
        phase_qkv = q[start:prefix], k[:prefix], v[:prefix]
        projection = oracle(*phase_qkv, nexus=nexus, projected=True)
        residual = inputs[start:prefix, OUTPUT_CHANNEL_OFFSET:OUTPUT_CHANNEL_OFFSET + FEATURES]
        packed_residual = pack_diagonal_zero(residual, SLOTS)
        if attention:
            program = PackedSchedule(SLOTS, OUTPUT_DEPTH + 2)
            plans.append(program.encode(evaluate(program, 0, 1, 2, ordinal=ordinal, nexus=nexus, projected=True)))
            key_start = start if resident else 0
            packed_qkv = pack_attention_operands(
                phase_qkv[0], k[key_start:prefix], v[key_start:prefix], 1 / np.sqrt(FEATURES),
                ordinal=ordinal, slots=SLOTS, nexus=nexus, resident=resident,
            )
            operands.append((*packed_qkv, packed_residual))
        else:
            source = oracle(*phase_qkv, nexus=False, projected=False) if projected else projection
            if max(np.abs(source).max(), np.abs(residual).max()) > 1:
                raise ValueError("generated residual fixture exceeds the admitted input range")
            packed_source = pack_diagonal_zero(source, SLOTS)
            diagonals = ()
            if projected:
                diagonals = tuple(coefficients for _, coefficients in output_projection_terms(rows, SLOTS))
                support = pack_diagonal_zero(np.ones_like(source), SLOTS)
                # Nonzero unused input lanes exercise the fused output mask.
                packed_source = np.where(support, packed_source, 0.125)
            operands.append((packed_source, packed_residual, *diagonals))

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
        arguments = (operands, b"".join(plans)) if attention else (operands,)
        outputs = np.asarray(run_session(*arguments, anchor=anchor) if resident else run_session(*arguments))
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
    scope = "local generated Qwen2 residual add; clear dense projection fixture"
    if attention:
        recipe = "CacheMir resident K/V" if resident else ("NEXUS" if nexus else "THOR")
        scope = (f"local generated Qwen2 encrypted one-head {recipe} attention, O tile, residual add, refresh, "
                 "square and rescale")
    elif projected:
        scope = "local generated Qwen2 encrypted O tile, residual add, refresh, square and rescale; clear context fixture"
    elif require_refresh:
        scope = "local generated Qwen2 residual add, refresh, square and rescale; clear dense projection fixture"
    return {"scope": scope, "tolerance": CONTEXT_CKKS_ATOL, "results": results}


def compare_resident_refresh(executable):
    decoded, arms = [], {}
    for name, profile in (("full_prefix", OPENFHE_ATTENTION_REFRESH), ("resident", OPENFHE_RESIDENT_REFRESH)):
        memory = {}

        def run(operands, plan, anchor=None):
            actual = openfhe_refresh(executable, operands, resource_report=memory, packed_plan=plan, anchor=anchor)
            decoded.append(actual)
            return actual

        arms[name] = benchmark(
            [(profile, run)], attention=True, resident=name == "resident", scale_bits=profile.scale_bits,
        )
        arms[name]["memory"] = memory
    baseline, resident = decoded
    errors = np.max(np.abs(baseline - resident), axis=1)
    if np.any(errors > CONTEXT_CKKS_ATOL):
        raise ValueError("resident K/V differs from the encrypted full-prefix baseline")
    return {"arms": arms, "tolerance": CONTEXT_CKKS_ATOL,
            "max_abs_difference": {"prefill": float(errors[0]), "decode": float(errors[1])}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("seal", "openfhe", "both", "openfhe-refresh",
                              "openfhe-projected-refresh", "openfhe-attention-refresh",
                              "openfhe-nexus-refresh", "openfhe-resident-refresh"), default="both",
    )
    parser.add_argument("--openfhe-probe", type=Path)
    parser.add_argument("--require-refresh", action="store_true", help="require qualified real-slot refresh")
    parser.add_argument("--compare-full-prefix", action="store_true", help="compare resident K/V with full-prefix resend")
    args = parser.parse_args()
    if args.compare_full_prefix:
        if args.backend != "openfhe-resident-refresh" or args.openfhe_probe is None:
            parser.error("--compare-full-prefix requires --backend openfhe-resident-refresh and --openfhe-probe")
        try:
            report = compare_resident_refresh(args.openfhe_probe.resolve())
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    backends = []
    if args.backend in ("seal", "both"):
        backends.append((SEAL, seal_residual))
    if args.backend in ("openfhe", "both"):
        if args.openfhe_probe is None:
            parser.error("--openfhe-probe is required for OpenFHE")
        executable = args.openfhe_probe.resolve()
        backends.append((OPENFHE, lambda operands: openfhe_residual(executable, operands)))
    nexus = args.backend == "openfhe-nexus-refresh"
    resident = args.backend == "openfhe-resident-refresh"
    attention = args.backend == "openfhe-attention-refresh" or nexus or resident
    refresh = attention or args.backend in ("openfhe-refresh", "openfhe-projected-refresh")
    projected = args.backend == "openfhe-projected-refresh"
    resource_report = {}
    if refresh:
        if args.openfhe_probe is None:
            parser.error("--openfhe-probe is required for OpenFHE refresh")
        executable = args.openfhe_probe.resolve()
        profile = OPENFHE_PROJECTED_REFRESH if projected else OPENFHE_REFRESH
        if resident:
            profile = OPENFHE_RESIDENT_REFRESH
        elif nexus:
            profile = OPENFHE_NEXUS_REFRESH
        elif attention:
            profile = OPENFHE_ATTENTION_REFRESH
        backends.append((profile, lambda operands, plan=None, anchor=None: openfhe_refresh(
            executable, operands, resource_report=resource_report, projected=projected, packed_plan=plan, anchor=anchor,
        )))
    try:
        report = benchmark(
            backends, require_refresh=args.require_refresh or refresh, projected=projected, attention=attention,
            nexus=nexus, resident=resident,
            scale_bits=OPENFHE_REFRESH.scale_bits if refresh else SCALE_BITS,
        )
    except ValueError as error:
        parser.error(str(error))
    if resource_report:
        report["memory"] = resource_report
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
