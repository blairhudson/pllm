"""Checkpoint-backed layer-0 K: coefficient BFV, bias and share-local RoPE."""

import argparse
from contextlib import ExitStack
import json
import math
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from examples.benchmarks import qwen_bumblebee_coefficient_pair as coefficient
from examples.benchmarks import qwen_bumblebee_linear as linear
from pllm.runtime.framing import decode_frame, encode_frame
from pllm.runtime.hf_hub import resolve_huggingface_source
from pllm.runtime.quantization import (
    centered_residues,
    quantize_activation_per_row,
    quantize_weight_per_row,
    signed_dot_bound,
)
from pllm.runtime.safetensors_store import SafeTensorStore
from pllm.runtime.semantic_tensors import attention_layout


WIDTH, CHANNELS = linear.QWEN_HIDDEN_WIDTH, linear.QWEN_K_WIDTH
HEADS, DIM = linear.QWEN_KV_HEADS, linear.QWEN_HEAD_DIM
MODULUS = linear.MODULUS
TOKENS = (9707, 11, 1495, 0, 198)
SCHEDULE = tuple((phase, position) for phase, positions in linear.GENERATED_PHASES.items()
                 for position in positions)
_, GALOIS_ELEMENTS, AUTOMORPHISMS = coefficient.packing.geometry(coefficient.DEGREE, CHANNELS)
SHARE_BYTES = CHANNELS * linear.SHARE_DTYPE.itemsize
KEY_SHAPE = (1, HEADS, 1, DIM)
# Build the permutation through the semantic layout owner. Only channel indices
# pass through its float32 API; actual residues remain full-width integers.
KEY_CHANNELS = attention_layout(
    np.arange(CHANNELS, dtype=np.float32)[None, :],
    input_layout="batch_sequence_hidden", output_layout="batch_heads_sequence_feature",
    output_shape=KEY_SHAPE,
).astype(np.intp)
KEY_CHANNELS.flags.writeable = False


def _checkpoint():
    path = resolve_huggingface_source(linear.MODEL, revision=linear.REVISION, local_files_only=True).path
    config = json.loads((path / "config.json").read_text())
    fields = ("model_type", "hidden_size", "num_attention_heads", "num_key_value_heads", "vocab_size", "rope_theta")
    expected = ("qwen2", WIDTH, 14, HEADS, 151936, linear.QWEN_THETA)
    if (tuple(config.get(key) for key in fields) != expected or config.get("rope_scaling")
            or config.get("head_dim", DIM) != DIM or config.get("rms_norm_eps") != 1e-6):
        raise ValueError("checkpoint differs from the pinned Qwen K and RMSNorm profile")
    store = SafeTensorStore(path)

    def read(key, shape, selection=slice(None)):
        if store.tensor_shape(key) != shape or store.tensor_dtype(key) != "BF16":
            raise ValueError(f"{key} does not match the pinned checkpoint tensor contract")
        return store.get_slice(key, selection)

    # Slice only the public diagnostic fixture's rows; no full model or tokenizer load.
    inputs = np.concatenate([
        read("model.embed_tokens.weight", (151936, WIDTH), slice(token, token + 1))
        for token in TOKENS
    ])
    layer = "model.layers.0"
    gamma = read(f"{layer}.input_layernorm.weight", (WIDTH,))
    normalized = inputs / np.sqrt(np.mean(inputs ** 2, axis=1, keepdims=True) + config["rms_norm_eps"]) * gamma
    key = f"{layer}.self_attn.k_proj"
    return normalized, read(f"{key}.weight", (CHANNELS, WIDTH)), read(f"{key}.bias", (CHANNELS,))


def _header(kind, phase, position):
    return {
        "kind": kind, "phase": phase, "positions": [position],
        "input_shape": [1, WIDTH], "key_shape": list(KEY_SHAPE),
        "layout": "head_major_contiguous_coefficients", "first_coefficient": 0, "channels": CHANNELS,
    }


def _payload(frame_bytes, kind, phase, position, size):
    frame = decode_frame(frame_bytes, max_header=linear.SHARE_HEADER_LIMIT, max_payload=size)
    if (not linear._matches_generated_header(frame.header, _header(kind, phase, position))
            or len(frame.payload) != size):
        raise ValueError("coefficient K frame disagrees with the expected phase, position or layout")
    return frame.payload


def _key_layout(residues):
    if residues.shape != (1, CHANNELS) or residues.dtype != linear.SHARE_DTYPE:
        raise ValueError("invalid coefficient share geometry")
    return residues[0, KEY_CHANNELS]


def _provider(connection, terminal, weights, schedule):
    from tenseal import sealapi as seal
    from pllm import _native as native

    with connection, terminal, TemporaryDirectory(prefix="pllm-full-key-provider-") as scratch:
        directory = Path(scratch)
        parameters = coefficient.load_frame(
            seal.EncryptionParameters(seal.SCHEME_TYPE.BFV), None,
            coefficient._receive(connection, coefficient.PARAMS_BYTES), directory / "parameters",
            coefficient.PARAMS_BYTES,
        )
        context = coefficient._context(seal, parameters)
        keys = coefficient.load_frame(
            seal.GaloisKeys(), context, coefficient._receive(connection, coefficient.GALOIS_BYTES),
            directory / "galois", coefficient.GALOIS_BYTES,
        )
        for phase, position in schedule:
            request = coefficient._receive(connection, coefficient.CIPHERTEXT_BYTES)
            query = _payload(request, "coefficient_query", phase, position, coefficient.CIPHERTEXT_BYTES)
            rotation, *_ = linear._generated_rotation(weights.values, weights.scales, (position,))
            packed, share = coefficient._project_and_mask(
                query, seal, native, context, keys, directory, weights.values,
            )
            response = coefficient.save_frame(packed, directory / "reply", coefficient.CIPHERTEXT_BYTES)
            connection.send_bytes(encode_frame(_header("masked_coefficient_reply", phase, position), response))
            rotated = _key_layout(linear._rotate_codes(share, *rotation).astype(linear.SHARE_DTYPE))
            terminal.send_bytes(encode_frame(_header("rotated_provider_key", phase, position), rotated.tobytes()))


def _biased_plan(weights, bias, activation_scale, position):
    rotation, scales, bits, _ = linear._generated_rotation(weights.values, weights.scales, (position,))
    raw_scale = float(activation_scale) * weights.scales.astype(np.float64)
    encoded_bias = np.rint(bias.astype(np.float64) / raw_scale)
    if not np.all(np.isfinite(encoded_bias)) or np.any(np.abs(encoded_bias) >= MODULUS // 2):
        raise ValueError("trained K bias cannot be safely encoded in the BFV plaintext ring")
    codes = encoded_bias.astype(np.int64)
    diagonal, cross, partner = rotation
    dot = 127 * np.abs(weights.values.astype(np.int64)).sum(axis=1) + np.abs(codes)
    bound = int(np.max(np.abs(diagonal) * dot + np.abs(cross) * dot[partner]))
    if not 0 < 2 * bound < MODULUS:
        raise ValueError("trained K with bias exceeds its no-wrap BFV range")
    return rotation, scales, bits, codes, bound


def _check_oracle(key, positions, activation, weights, bias, fractions, fp_activation, fp_weights):
    """Independent head/lane, dot-product and bias oracle; no framing or layout reuse."""
    for row, (position, bits) in enumerate(zip(positions, fractions, strict=True)):
        scale = float(activation.scales[row])
        inputs = activation.values[row].tolist()
        for head in range(HEADS):
            for lane in range(DIM):
                partner = (lane + DIM // 2) % DIM
                first, second = head * DIM + lane, head * DIM + partner
                angle = position / linear.QWEN_THETA ** ((lane % (DIM // 2)) / (DIM // 2))
                cosine, sine = math.cos(angle), math.sin(angle) * (-1 if lane < DIM // 2 else 1)
                unit = 1 << bits
                scales = float(weights.scales[first]), float(weights.scales[second])
                denominator = max(scales)
                expected = 0
                for channel, weight_scale, factor in zip((first, second), scales, (cosine, sine), strict=True):
                    dot = sum(x * w for x, w in zip(inputs, weights.values[channel].tolist(), strict=True))
                    bias_code = round(float(bias[channel]) / (scale * weight_scale))
                    expected += (dot + bias_code) * round(factor * weight_scale / denominator * unit)
                if key[0, head, row, lane] != expected:
                    raise RuntimeError(f"checkpoint K disagrees with scalar oracle at {(position, head, lane)}")

    fp = (fp_activation.astype(np.float64) @ fp_weights.astype(np.float64).T + bias).reshape(-1, HEADS, DIM)
    angle = np.asarray(positions)[:, None, None] / linear.QWEN_THETA ** (np.arange(DIM // 2) / (DIM // 2))
    left, right = np.split(fp, 2, axis=2)
    fp = np.concatenate((left * np.cos(angle) - right * np.sin(angle),
                         right * np.cos(angle) + left * np.sin(angle)), axis=2)
    packed = key[0].transpose(1, 0, 2).reshape(-1, CHANNELS)
    scale = weights.scales.reshape(HEADS, DIM).astype(np.float64)
    paired_scale = np.maximum(scale, np.roll(scale, DIM // 2, axis=1)).ravel()
    actual = packed * activation.scales[:, None] * paired_scale / np.exp2(fractions)[:, None]
    return float(np.max(np.abs(actual - fp.reshape(-1, CHANNELS))))


def benchmark():
    started = perf_counter()
    normalized, fp_weights, bias = _checkpoint()
    checkpoint_seconds = perf_counter() - started
    return {
        "model": linear.MODEL, "revision": linear.REVISION, "operator": "layer 0 K+bias+RoPE",
        "scope": "Checkpoint-sliced public-weight component. Fixed decode-position token fixture; "
                 "RMSNorm inputs staged locally, no private feedback, resident KV or protected attention. "
                 "Provider never receives token IDs, plaintext activations, activation scales or a secret key. "
                 "Only the trusted terminal opens K, after provider retirement. "
                 "No circuit-privacy, malicious-input, or distributed-OT claim.",
        "token_fixture": TOKENS,
        **_run_projection(normalized, fp_weights, bias, SCHEDULE),
        "checkpoint_slice_seconds": checkpoint_seconds,
    }


def _run_projection(normalized, fp_weights, bias, schedule):
    from tenseal import sealapi as seal

    activation = quantize_activation_per_row(normalized, bits=8)
    weights = quantize_weight_per_row(fp_weights, bits=8)
    if (2 * coefficient.DOT_COEFFICIENT >= coefficient.DEGREE
            or 2 * signed_dot_bound(WIDTH, 8, 8) >= MODULUS
            or np.any(~np.any(weights.values, axis=1))):
        raise ValueError("trained coefficient K projection is outside its admitted geometry")
    plans = [_biased_plan(weights, bias, a, pos) for a, (_, pos) in zip(activation.scales, schedule, strict=True)]
    parameters = seal.EncryptionParameters(seal.SCHEME_TYPE.BFV)
    parameters.set_poly_modulus_degree(coefficient.DEGREE)
    parameters.set_coeff_modulus(seal.CoeffModulus.Create(coefficient.DEGREE, list(coefficient.COEFFICIENT_BITS)))
    parameters.set_plain_modulus(MODULUS)
    local = coefficient._context(seal, parameters)
    keygen = seal.KeyGenerator(local)
    galois = seal.GaloisKeys()
    keygen.create_galois_keys(list(GALOIS_ELEMENTS), galois)
    encryptor, decryptor = seal.Encryptor(local, keygen.secret_key()), seal.Decryptor(local, keygen.secret_key())

    spawn = multiprocessing.get_context("spawn")
    shares, records = [], []
    with ExitStack() as stack:
        directory = Path(stack.enter_context(TemporaryDirectory(prefix="pllm-full-key-client-")))
        connection, child, terminal, sender = (
            stack.enter_context(pipe) for pipe in (*spawn.Pipe(), *spawn.Pipe(duplex=False))
        )
        parameter_frame = coefficient.save_frame(parameters, directory / "parameters", coefficient.PARAMS_BYTES)
        galois_frame = coefficient.save_frame(galois, directory / "galois", coefficient.GALOIS_BYTES)
        process = spawn.Process(target=_provider, args=(child, sender, weights, schedule))
        process.start()
        child.close()
        sender.close()
        try:
            connection.send_bytes(parameter_frame)
            connection.send_bytes(galois_frame)
            for row, (phase, position) in enumerate(schedule):
                rotation, _, bits, bias_codes, bound = plans[row]
                started = perf_counter()
                query = seal.Ciphertext()
                encryptor.encrypt_symmetric(coefficient._polynomial(seal, activation.values[row]), query)
                payload = coefficient.save_frame(query, directory / "query", coefficient.CIPHERTEXT_BYTES)
                request = encode_frame(_header("coefficient_query", phase, position), payload)
                connection.send_bytes(request)
                reply = coefficient._receive(connection, coefficient.CIPHERTEXT_BYTES)
                reply_payload = _payload(reply, "masked_coefficient_reply", phase, position, coefficient.CIPHERTEXT_BYTES)
                client_share, noise = coefficient._decrypt_coefficients(
                    reply_payload, seal, local, decryptor, directory, CHANNELS,
                )
                rotated = _key_layout(
                    linear._rotate_codes((client_share + bias_codes) % MODULUS, *rotation).astype(linear.SHARE_DTYPE),
                )
                frame = coefficient._receive(terminal, SHARE_BYTES)
                raw = _payload(frame, "rotated_provider_key", phase, position, SHARE_BYTES)
                shares.append((rotated, np.frombuffer(raw, dtype=linear.SHARE_DTYPE).reshape(rotated.shape)))
                records.append({
                    "phase": phase, "position": position, "rotation_fraction_bits": bits,
                    "signed_code_bound_with_bias": bound, "masked_reply_noise_bits": noise,
                    "query_bytes": len(request), "reply_bytes": len(reply), "terminal_only_bytes": len(frame),
                    "local_operator_seconds": perf_counter() - started,
                })
            process.join(linear.TIMEOUT)
            if process.exitcode != 0:
                raise RuntimeError("trained K provider did not retire cleanly")
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()

    # This is the only opening. No reconstructed K is fed into another role or stage.
    key = np.concatenate([_open_terminal(client, provider) for client, provider in shares], axis=2)
    if np.any(np.abs(key) > np.asarray([plan[4] for plan in plans])[None, None, :, None]):
        raise RuntimeError("terminal K exceeded its no-wrap certificate")
    fp_error = _check_oracle(key, [position for _, position in schedule], activation, weights, bias,
                             [plan[2] for plan in plans], normalized, fp_weights)
    return {
        "layout": "batch_heads_sequence_feature", "key_shape": key.shape,
        "exact_terminal_codes_checked": key.size, "max_abs_error_vs_float_projection_and_rope": fp_error,
        "plaintext_modulus": MODULUS, "degree": coefficient.DEGREE,
        "coefficient_modulus_bits": coefficient.COEFFICIENT_BITS,
        "pack_automorphisms_per_row": AUTOMORPHISMS, "masked_coefficients_per_row": coefficient.DEGREE,
        "local_setup_bytes": len(parameter_frame) + len(galois_frame),
        "rows": records,
    }


def _open_terminal(client, provider):
    if any(share.shape != KEY_SHAPE or share.dtype != linear.SHARE_DTYPE
           or np.any(share >= MODULUS) for share in (client, provider)):
        raise ValueError("invalid trained K additive residues")
    return centered_residues(client.astype(np.int64) + provider, MODULUS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    report = benchmark()
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
