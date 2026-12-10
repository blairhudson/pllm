"""Compare local CKKS residual adapters or check OpenFHE refresh and continuation."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from examples.benchmarks.openfhe_refresh_roles import DarwinRefreshMemory, refresh_memory_quote, run_roles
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
TWO_DECODE_SHAPES = (*SHAPES, (1, SHAPES[-1][1] + 1))
PHASE_NAMES = ("prefill", "decode", "decode_2")
CHECKPOINT_TOKENS = (9707, 11, 1495, 0, 198, 785)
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
    packed = np.asarray(operands, dtype="<f8")
    limit = 2 if packed_plan is not None else 1
    if not np.all(np.abs(packed) <= limit):
        raise ValueError("OpenFHE fixture slot is outside the admitted range")
    fixture = packed.tobytes()
    if anchor is not None:
        anchor = np.asarray(anchor, dtype="<f8")
        if not np.all(np.abs(anchor) <= limit):
            raise ValueError("OpenFHE anchor slot is outside the admitted range")
        fixture += anchor.tobytes()
    reply = run_roles(
        executable, fixture, resource_report=resource_report,
        projection_rotation=ROTATIONS[1] if projected and packed_plan is None else None,
        packed_plan=packed_plan, resident_kv=anchor is not None, two_decodes=len(operands) == len(TWO_DECODE_SHAPES),
    )
    if len(reply) != len(operands) * SLOTS * np.dtype("<f8").itemsize:
        raise ValueError("OpenFHE refresh output length differs from the admitted profile")
    return np.frombuffer(reply, dtype="<f8").reshape(len(operands), SLOTS)


def checkpoint_reader(path):
    """Read bounded BF16 slices from the local Qwen2.5-0.5B checkpoint."""
    import sys

    from pllm.runtime.safetensors_store import SafeTensorStore

    if sys.platform != "darwin":
        raise ValueError("checkpoint staging currently requires native Darwin resource monitoring")
    config = json.loads((path / "config.json").read_text())
    shape = ("qwen2", 896, 14, 2, 151936)
    fields = ("model_type", "hidden_size", "num_attention_heads", "num_key_value_heads", "vocab_size")
    if tuple(config.get(key) for key in fields) != shape or config.get("rope_scaling"):
        raise ValueError("checkpoint differs from the Qwen2.5-0.5B head profile")
    source = path / "model.safetensors"
    if list(path.glob("*.safetensors")) != [source] or any(path.glob("*.safetensors.index.json")):
        raise ValueError("checkpoint staging requires a single unindexed Safetensors file")
    checkpoint_bytes = source.stat().st_size
    # Charge the entire backing file even though the reader touches only slices.
    # 128 MiB covers Python and NumPy staging beyond that file allowance.
    monitor = DarwinRefreshMemory(quote=refresh_memory_quote(128 << 20, checkpoint_bytes))
    monitor.observe(launch=True)
    store = SafeTensorStore(path)

    def read(key, shape, selection):
        if store.tensor_shape(key) != shape or store.tensor_dtype(key) != "BF16":
            raise ValueError(f"checkpoint {key} differs from the admitted tensor profile")
        value = store.get_slice(key, selection)
        monitor.observe()
        return value

    return config, read, monitor


def checkpoint_layer(path, tokens, *, full_attention=False):
    """Stage local Qwen2.5-0.5B layer-0 attention tensors without loading the model."""
    from pllm.runtime.rotary_coefficients import default_rotary_coefficients

    config, read, monitor = checkpoint_reader(path)
    inputs = np.concatenate([
        read("model.embed_tokens.weight", (151936, 896), slice(token, token + 1))
        for token in CHECKPOINT_TOKENS[:tokens]
    ])
    layer = "model.layers.0"
    all_values = slice(None)
    gamma = read(f"{layer}.input_layernorm.weight", (896,), all_values)
    normalized = inputs / np.sqrt(np.mean(inputs**2, axis=1, keepdims=True) + config["rms_norm_eps"]) * gamma
    head = slice(None) if full_attention else slice(0, FEATURES)
    qkv = []
    for projection, width in (("q", 896), ("k", 128), ("v", 128)):
        prefix = f"{layer}.self_attn.{projection}_proj"
        weight = read(f"{prefix}.weight", (width, 896), (head, all_values))
        bias = read(f"{prefix}.bias", (width,), head)
        qkv.append(normalized @ weight.T + bias)
    cos, sin = default_rotary_coefficients(np.arange(tokens), FEATURES, config["rope_theta"])
    for index, value in enumerate(qkv):
        value = value.reshape(tokens, -1, FEATURES)
        if index < 2:
            left, right = np.split(value, 2, axis=-1)
            value = value * cos[0, 0, :, None, :] + np.concatenate((-right, left), axis=-1) * sin[0, 0, :, None, :]
        qkv[index] = value if full_attention else value[:, 0]
    block = slice(OUTPUT_CHANNEL_OFFSET, OUTPUT_CHANNEL_OFFSET + FEATURES)
    output = read(f"{layer}.self_attn.o_proj.weight", (896, 896), (head if full_attention else block, head))
    if not full_attention:
        rows = np.arange(FEATURES)
        output = output[rows, rows], output[rows, (rows + 1) % FEATURES]
    monitor.observe()
    return (qkv, inputs, output), monitor.report(
        scope="driver sampled before and between checkpoint reads; inter-sample peaks may be missed",
    )


def benchmark(backends, *, require_refresh=False, projected=False, attention=False, nexus=False, resident=False,
              scale_bits=SCALE_BITS, two_decodes=False, zero_first_append=False, checkpoint=None):
    backends = tuple(backends)
    if not backends:
        raise ValueError("select at least one CKKS backend")
    capabilities = {Capability.RESIDUAL_ADD}
    if resident:
        if nexus:
            raise ValueError("resident diagonal cache requires the polynomial softmax schedule")
        capabilities.add(Capability.RESIDENT_ENCRYPTED_KV)
    attention = attention or nexus or resident
    if two_decodes and not attention:
        raise ValueError("two decodes require packed attention")
    if zero_first_append and not (two_decodes and resident):
        raise ValueError("zeroed append control requires two resident decodes")
    if checkpoint is not None and not resident:
        raise ValueError("checkpoint probe requires resident packed attention")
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

    shapes = TWO_DECODE_SHAPES if two_decodes else SHAPES
    projection_diagonals = (0.5, -0.25)
    if checkpoint is None:
        (q, k, v), inputs = generated_layer(with_inputs=True, tokens=shapes[-1][1])
    else:
        ((q, k, v), inputs, projection_diagonals), staging = checkpoint_layer(checkpoint, shapes[-1][1])
        feature = np.arange(FEATURES)
        dense_tile = np.zeros((FEATURES, FEATURES))
        dense_tile[feature, feature] = projection_diagonals[0]
        dense_tile[feature, (feature + 1) % FEATURES] = projection_diagonals[1]
    if zero_first_append:
        # Send a zero row through the same encrypted append path. Keep its
        # causal position and score normalization identical to the primary run.
        first_append = shapes[0][1]
        k[first_append] = 0
        v[first_append] = 0
    query_input, key_input = q, k
    if checkpoint is not None:
        # This fixture knows all inputs in advance. Client-side feature gains
        # keep the encrypted operands in range without changing attention
        # logits (up to the common key shift canceled by the anchor).
        key_input = k.astype(np.float64)
        key_input -= (key_input.max(axis=0) + key_input.min(axis=0)) / 2
        gain = np.exp2(np.ceil(np.log2(np.maximum(0.125, np.max(np.abs(key_input), axis=0) / 2))))
        key_input /= gain
        query_input = q * gain
    anchor = pack_attention_anchor(key_input[0], SLOTS) if resident else None
    operands, expected_outputs, plans = [], [], []
    for ordinal, (rows, prefix) in enumerate(shapes):
        start = prefix - rows
        phase_qkv = q[start:prefix], k[:prefix], v[:prefix]
        projection = oracle(*phase_qkv, nexus=nexus, projected=checkpoint is None)
        if checkpoint is not None:
            projection = projection @ dense_tile.T
        residual = inputs[start:prefix, OUTPUT_CHANNEL_OFFSET:OUTPUT_CHANNEL_OFFSET + FEATURES]
        packed_residual = pack_diagonal_zero(residual, SLOTS)
        if attention:
            program = PackedSchedule(SLOTS, OUTPUT_DEPTH + 2)
            plans.append(program.encode(evaluate(
                program, 0, 1, 2, ordinal=ordinal, nexus=nexus, projected=True, shapes=shapes,
                projection_diagonals=projection_diagonals,
            )))
            key_start = start if resident else 0
            packed_qkv = pack_attention_operands(
                query_input[start:prefix], key_input[key_start:prefix], v[key_start:prefix], 1 / np.sqrt(FEATURES),
                ordinal=ordinal, slots=SLOTS, nexus=nexus, resident=resident, shapes=shapes,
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
        if outputs.shape != (len(shapes), SLOTS) or not np.isfinite(outputs).all():
            raise ValueError(f"{profile.id} returned an invalid output")
        failures = []
        for phase, (rows, prefix), actual, expected in zip(
            PHASE_NAMES[:len(shapes)], shapes, outputs, expected_outputs, strict=True,
        ):
            max_error = float(np.max(np.abs(actual - expected)))
            if max_error > CONTEXT_CKKS_ATOL:
                failures.append(f"{phase}={max_error:.6g}")
            results.append({
                "profile": profile.id, "phase": phase,
                "rows": rows, "causal_prefix": prefix, "slots_checked": SLOTS, "max_abs_error": max_error,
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
    report = {"scope": scope, "tolerance": CONTEXT_CKKS_ATOL, "results": results}
    if checkpoint is not None:
        report.update(
            scope="local checkpoint-backed Qwen2 layer-0 single head; float32 QKV/RoPE, two trained O diagonals",
            checkpoint=checkpoint.name, token_ids=CHECKPOINT_TOKENS[:shapes[-1][1]], checkpoint_staging=staging,
        )
    return report


def compare_resident_refresh(executable, *, two_decodes=False):
    decoded, arms = {}, {}
    modes = ["full_prefix", "resident"]
    if two_decodes:
        modes.append("zero_first_append")
    for name in modes:
        resident = name != "full_prefix"
        profile = OPENFHE_RESIDENT_REFRESH if resident else OPENFHE_ATTENTION_REFRESH
        memory = {}

        def run(operands, plan, anchor=None):
            actual = openfhe_refresh(executable, operands, resource_report=memory, packed_plan=plan, anchor=anchor)
            decoded[name] = actual
            return actual

        arms[name] = benchmark(
            [(profile, run)], attention=True, resident=resident, scale_bits=profile.scale_bits,
            two_decodes=two_decodes, zero_first_append=name == "zero_first_append",
        )
        arms[name]["memory"] = memory
    errors = np.max(np.abs(decoded["full_prefix"] - decoded["resident"]), axis=1)
    if np.any(errors > CONTEXT_CKKS_ATOL):
        raise ValueError("resident K/V differs from the encrypted full-prefix baseline")
    report = {
        "arms": arms, "tolerance": CONTEXT_CKKS_ATOL,
        "max_abs_difference": dict(zip(PHASE_NAMES[:len(errors)], errors.tolist(), strict=True)),
    }
    if two_decodes:
        control_error = float(np.max(np.abs(decoded["zero_first_append"][-1] - decoded["full_prefix"][-1])))
        if control_error <= CONTEXT_CKKS_ATOL:
            raise ValueError("second decode did not distinguish loss of the first appended K/V row")
        report["zero_first_append_decode_2_max_difference"] = control_error
    return report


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
    parser.add_argument("--two-decodes", action="store_true", help="run two decode steps after prefill")
    parser.add_argument("--checkpoint", type=Path, help="local Qwen2.5-0.5B checkpoint for the resident head probe")
    args = parser.parse_args()
    if args.compare_full_prefix:
        if args.checkpoint is not None:
            parser.error("--compare-full-prefix currently uses the generated fixture")
        if args.backend != "openfhe-resident-refresh" or args.openfhe_probe is None:
            parser.error("--compare-full-prefix requires --backend openfhe-resident-refresh and --openfhe-probe")
        try:
            report = compare_resident_refresh(args.openfhe_probe.resolve(), two_decodes=args.two_decodes)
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
            nexus=nexus, resident=resident, two_decodes=args.two_decodes,
            scale_bits=OPENFHE_REFRESH.scale_bits if refresh else SCALE_BITS,
            checkpoint=args.checkpoint,
        )
    except ValueError as error:
        parser.error(str(error))
    if resource_report:
        report["memory"] = resource_report
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
