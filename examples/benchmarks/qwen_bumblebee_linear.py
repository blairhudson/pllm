"""Run BFV packed projection and optionally consume output shares in Qwen RoPE."""

import argparse
from contextlib import ExitStack
import json
import math
import multiprocessing
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pllm.runtime.framing import PREFIX, decode_frame, encode_frame
from pllm.runtime.quantization import (
    dequantize_matmul,
    quantize_activation_per_row,
    quantize_weight_per_row,
    signed_dot_bound,
)
from pllm.runtime.rotary_coefficients import default_rotary_coefficients
from pllm.runtime.semantic_tensors import attention_layout
from pllm.runtime.tiled_bfv import TiledBFVClient, TiledBFVError, TiledBFVServer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MODULUS = 1_073_692_673
TIMEOUT = 90
QWEN_HIDDEN_WIDTH = 896
QWEN_KV_HEADS = 2
QWEN_HEAD_DIM = 64
QWEN_K_WIDTH = QWEN_KV_HEADS * QWEN_HEAD_DIM
QWEN_THETA = 1_000_000.0
GENERATED_PHASES = {"prefill": (0, 1, 2, 3), "decode": (4,)}
SHARE_DTYPE = np.dtype("<u4")
SHARE_HEADER_LIMIT = 256


def _rotate_codes(residues, diagonal, cross, other):
    return (residues * diagonal + residues[:, other] * cross) % MODULUS


def _evaluate(connection, oracle, public_context, weights, rotations, *, guarded_handoff=False):
    with connection, oracle:
        server = TiledBFVServer(public_context, weights)
        connection.send({"ready": True, "secret_key": server.has_secret_key})
        for index, rotation in enumerate(rotations):
            payloads = connection.recv()
            if guarded_handoff:
                header = _generated_header(tuple(GENERATED_PHASES)[index])
                request_header, payloads = payloads
                if not _matches_generated_header(request_header, header):
                    raise ValueError("BFV request does not match the K layout and position schedule")
                if rotation is None:
                    raise ValueError("guarded K handoff requires a share-local RoPE plan")
            started = time.perf_counter()
            responses, share = server.evaluate_to_shares(payloads, guarded_handoff=guarded_handoff)
            if guarded_handoff:
                _require_generated_share(share, header)
            if rotation is not None:
                share = _rotate_codes(share.astype(np.int64), *rotation)
            seconds = time.perf_counter() - started
            frame = share.astype(SHARE_DTYPE, copy=False).tobytes()
            if guarded_handoff:
                frame = encode_frame(header, frame)
            connection.send((responses, seconds))
            # Only the terminal clear-share oracle link is opened by the harness.
            oracle.send_bytes(frame)


def _receive(connection):
    if not connection.poll(TIMEOUT):
        raise TimeoutError("BFV evaluator did not reply")
    return connection.recv()


def _generate(model, tokens):
    import torch

    with torch.inference_mode():
        prefill = model(tokens, use_cache=True, logits_to_keep=1)
        feedback = prefill.logits.argmax(dim=-1)
        decode = model(feedback, past_key_values=prefill.past_key_values, use_cache=True, logits_to_keep=1)
    return [feedback.item(), decode.logits.argmax(dim=-1).item()]


def _fixed_point_rotation(weight_codes, scales, cosine, sine, head_dim, *, extra_bound=None,
                          combined_support=False, minimum_bits=4):
    if not 4 <= minimum_bits <= 8 or (combined_support and extra_bound is None):
        raise ValueError("invalid public RoPE precision or support contract")
    if extra_bound is not None:
        signed_limit = MODULUS // 2
        if (not isinstance(extra_bound, np.ndarray)
                or weight_codes.ndim != 2 or weight_codes.dtype != np.int8
                or not 0 < weight_codes.shape[1] <= signed_limit // (127 * 128)
                or np.any(weight_codes == -128)
                or scales.shape != (weight_codes.shape[0],) or scales.dtype.kind != "f"
                or np.any(~np.isfinite(scales)) or np.any(scales <= 0)
                or extra_bound.shape != scales.shape or extra_bound.dtype.kind not in "iu"
                or np.any(extra_bound < 0) or np.any(extra_bound > signed_limit)
                or cosine.shape != sine.shape or cosine.shape[-1:] != scales.shape
                or np.any(~np.isfinite(cosine)) or np.any(np.abs(cosine) > 1)
                or np.any(~np.isfinite(sine)) or np.any(np.abs(sine) > 1)):
            raise ValueError("invalid public RoPE projection envelope")
    width = weight_codes.shape[0]
    heads, remainder = divmod(width, head_dim)
    if remainder or head_dim % 2:
        raise ValueError("RoPE requires complete pairs within each head")
    other = np.roll(np.arange(width).reshape(heads, head_dim), head_dim // 2, axis=1).ravel()
    sign = np.tile(np.repeat([-1, 1], head_dim // 2), heads)
    sine = sine * sign
    # Absorb both per-output weight scales into a common scale for each pair.
    paired_scale = np.maximum(scales, scales[other])
    projection_bound = 127 * np.abs(weight_codes.astype(np.int64)).sum(axis=1)
    if extra_bound is not None:
        # The validated operands cap each weighted sum at < 2**40.
        extra_bound = extra_bound.astype(np.int64)
        projection_bound += extra_bound
    if combined_support:
        weights = weight_codes.astype(np.int64)
    for bits in range(8, minimum_bits - 1, -1):
        unit = 1 << bits
        diagonal = np.rint(cosine * scales / paired_scale * unit).astype(np.int64)
        cross = np.rint(sine * scales[other] / paired_scale * unit).astype(np.int64)
        if combined_support:
            combined = diagonal[..., None] * weights + cross[..., None] * weights[other]
            bound = np.max(127 * np.abs(combined).sum(axis=-1)
                           + np.abs(diagonal) * extra_bound + np.abs(cross) * extra_bound[other])
        else:
            bound = np.max(np.abs(diagonal) * projection_bound + np.abs(cross) * projection_bound[other])
        if 2 * bound < MODULUS:
            break
    else:
        raise ValueError("RoPE public coefficient bound exceeds the signed BFV range")
    return (diagonal, cross, other), paired_scale / unit, sine, bits, int(bound)


def _rope_plan(model, tokens, weights, head_dim):
    import torch

    positions = torch.arange(tokens.shape[1] + 1).unsqueeze(0)
    cosine, sine = model.model.rotary_emb(torch.empty((), dtype=torch.float32), positions)
    heads = weights.out_features // head_dim
    cosine = np.tile(cosine[0].numpy(), (1, heads))
    sine = np.tile(sine[0].numpy(), (1, heads))
    (diagonal, cross, other), output_scales, sine, bits, bound = _fixed_point_rotation(
        weights.values, weights.scales, cosine, sine, head_dim,
    )
    split = tokens.shape[1]
    rotations = [(diagonal[part], cross[part], other) for part in (slice(None, split), slice(split, None))]
    return rotations, output_scales, cosine, sine, bits, bound


def _projection(model, tokens, projection, *, shared_rope):
    weights = quantize_weight_per_row(projection.weight.detach().numpy(), bits=8)
    if signed_dot_bound(weights.in_features, 8, 8) > MODULUS // 2:
        raise ValueError("BFV modulus does not cover the signed projection range")
    started = time.perf_counter()
    client = TiledBFVClient(weights.in_features, weights.out_features, plain_modulus=MODULUS)
    public_context = client.public_context
    rotations = [None, None]
    if shared_rope:
        from transformers.models.qwen2 import modeling_qwen2

        head_dim = model.model.layers[0].self_attn.head_dim
        rotations, output_scales, cosine, sine, fraction, signed_bound = _rope_plan(
            model, tokens, weights, head_dim,
        )
        original_rope = modeling_qwen2.apply_rotary_pos_emb
        pending = []

        def replace_rope(query, key, cos, sin):
            q, k = original_rope(query, key, cos, sin)
            if pending:
                output, record, take = pending.pop()
                np.testing.assert_array_equal(cos[0].numpy(), cosine[take, :head_dim])
                signs = np.repeat([-1, 1], head_dim // 2)
                np.testing.assert_array_equal(sin[0].numpy(), sine[take, :head_dim] * signs)
                output = output.view(1, q.shape[-2], q.shape[1], head_dim).transpose(1, 2)
                record["max_abs_error_vs_fp32_rotated_query"] = float((output - q).abs().max())
                return output, k
            return q, k

    context = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        connection, child, oracle, share_sender = (
            stack.enter_context(channel) for channel in (*context.Pipe(), *context.Pipe(duplex=False))
        )
        process = context.Process(
            target=_evaluate, args=(child, share_sender, public_context, weights.values, rotations),
        )
        process.start()
        child.close()
        share_sender.close()
        try:
            if _receive(connection) != {"ready": True, "secret_key": False}:
                raise ValueError("invalid BFV evaluator setup")
            setup_seconds = time.perf_counter() - started
            records = []
            phases = iter(enumerate((("prefill", tokens.shape[1]), ("decode", 1))))

            def replace(module, args, original):
                index, (phase, rows) = next(phases)
                started = time.perf_counter()
                activation = quantize_activation_per_row(args[0].numpy(), bits=8)
                if activation.rows != rows:
                    raise ValueError(f"unexpected Qwen row count during {phase}")
                payloads = client.encrypt_many(activation.values)
                connection.send(payloads)
                responses, seconds = _receive(connection)
                client_share = client.decrypt_many(responses, client.group_sizes(rows))
                rotation = rotations[index]
                if rotation is not None:
                    client_share = _rotate_codes(client_share.astype(np.int64), *rotation)
                if not oracle.poll(TIMEOUT):
                    raise TimeoutError("BFV oracle share did not arrive")
                provider_share = np.frombuffer(oracle.recv_bytes(client_share.size * 4), dtype="<u4")
                reconstructed = (client_share + provider_share.reshape(client_share.shape)) % MODULUS
                signed = reconstructed.astype(np.int64)
                signed[signed > MODULUS // 2] -= MODULUS
                scales = weights.scales if rotation is None else output_scales
                result = dequantize_matmul(signed, activation.scales, scales, output_shape=original.shape)
                output = original.new_tensor(result)
                expected = activation.values.astype(np.int64) @ weights.values.astype(np.int64).T
                if rotation is None and module.bias is not None:
                    output += module.bias
                if rotation is not None:
                    diagonal, cross, other = rotation
                    first = 0 if index == 0 else tokens.shape[1]
                    take = slice(first, first + rows)
                    unrotated_reference = dequantize_matmul(expected, activation.scales, weights.scales)
                    rotated_reference = (
                        unrotated_reference * cosine[take] + unrotated_reference[:, other] * sine[take]
                    )
                    rotation_error = float(np.max(np.abs(result.reshape(rows, -1) - rotated_reference)))
                    expected = expected * diagonal + np.take(expected, other, axis=1) * cross
                    if module.bias is not None:
                        bias = module.bias.detach().numpy()
                        output += output.new_tensor(cosine[take] * bias + sine[take] * bias[other])
                np.testing.assert_array_equal(signed, expected)
                record = {
                    "phase": phase, "rows": rows, "exact_residues": int(expected.size),
                    "encrypted_input_bytes": sum(map(len, payloads)),
                    "encrypted_client_share_bytes": sum(map(len, responses)),
                    "oracle_share_bytes": int(provider_share.nbytes), "evaluation_seconds": seconds,
                    "operator_seconds": time.perf_counter() - started,
                }
                records.append(record)
                if rotation is None:
                    record["max_abs_error_vs_fp32_projection"] = float((output - original).abs().max())
                    return output
                record["max_abs_error_vs_w8a8_exact_rope"] = rotation_error
                pending.append((output, record, take))
                return original

            hook = projection.register_forward_hook(replace)
            generation_started = time.perf_counter()
            try:
                if shared_rope:
                    with patch.object(modeling_qwen2, "apply_rotary_pos_emb", replace_rope):
                        selected = _generate(model, tokens)
                    if pending or any("max_abs_error_vs_fp32_rotated_query" not in record for record in records):
                        raise RuntimeError("Qwen did not consume both share-rotated queries")
                else:
                    selected = _generate(model, tokens)
            finally:
                hook.remove()
            if len(records) != 2:
                raise RuntimeError("missing protected projection during prefill or cached decode")
            generation_seconds = time.perf_counter() - generation_started
            process.join(TIMEOUT)
            if process.exitcode != 0:
                raise RuntimeError("BFV evaluator did not retire cleanly")
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    report = {
        "public_context_bytes": len(public_context), "setup_seconds": setup_seconds,
        "phases": records, "selected_ids": selected, "generation_seconds_with_oracle": generation_seconds,
    }
    if shared_rope:
        report.update(
            rotation_fraction_bits=fraction, public_signed_bound=signed_bound,
            public_rotation_array_bytes=sum(x.nbytes for rotation in rotations for x in rotation),
        )
    return report


def benchmark(*, shared_rope=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = {"revision": REVISION, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, **options).eval()
    tokens = tokenizer("The quick brown fox", return_tensors="pt", add_special_tokens=False).input_ids
    projection = model.model.layers[0].self_attn.q_proj
    if tokens.shape != (1, 4):
        raise ValueError("expected four tokens from the pinned Qwen tokenizer")
    control = _generate(model, tokens)
    report = _projection(model, tokens, projection, shared_rope=shared_rope)
    if report["selected_ids"] != control:
        raise RuntimeError("BFV projection changed the two-token generation result")
    scope = (
        "Packed BFV W8A8 projection in prefill and cached decode. The trusted harness "
        "reconstructs output shares and feeds the dequantized projection into attention."
    )
    if shared_rope:
        scope = (
            "Packed BFV W8A8 projection with a public fixed-point RoPE consumer on each additive share. "
            "The evaluator holds no decryption key and receives no plaintext token IDs or activations. "
            "The trusted harness reconstructs only the rotated share output, adds the public rotated bias, "
            "and supplies it to attention. The clear projection runs separately as the FP32 oracle. "
            "This uses tiled slot BFV and does not qualify coefficient OLT or circuit privacy."
        )
    return {
        "model": MODEL, "revision": REVISION, "projection": "layer 0 Q",
        "scope": scope,
        "output_width": projection.out_features, "input_width": projection.in_features,
        "modulus": MODULUS, "fp32_selected_ids": control, **report,
    }


def _generated_header(phase):
    positions = GENERATED_PHASES[phase]
    return {
        "phase": phase, "positions": list(positions),
        "layout": "batch_heads_sequence_feature",
        "shape": [1, QWEN_KV_HEADS, len(positions), QWEN_HEAD_DIM],
        "wire_layout": "batch_sequence_hidden",
    }


def _matches_generated_header(header, expected):
    if type(header) is not dict:
        return False
    for field, value in expected.items():
        actual = header.get(field)
        if type(actual) is not type(value):
            return False
        if type(actual) is list and any(type(item) is not int for item in actual):
            return False
    return header == expected


def _generated_rotation(weights, scales, positions, *, extra_bound=None):
    cosine, sine = default_rotary_coefficients(np.asarray(positions), QWEN_HEAD_DIM, QWEN_THETA)
    head_shape = (1, QWEN_KV_HEADS, len(positions), QWEN_HEAD_DIM)
    cosine, sine = (
        attention_layout(
            np.broadcast_to(table, head_shape),
            input_layout="batch_heads_sequence_feature", output_layout="batch_sequence_hidden",
            output_shape=(len(positions), QWEN_K_WIDTH),
        )
        for table in (cosine, sine)
    )
    rotation, output_scales, _, bits, bound = _fixed_point_rotation(
        weights, scales, cosine, sine, QWEN_HEAD_DIM, extra_bound=extra_bound,
    )
    return rotation, output_scales, bits, bound


def _require_generated_share(share, header):
    _, heads, rows, dim = header["shape"]
    if (not isinstance(share, np.ndarray) or share.shape != (rows, heads * dim) or share.dtype.kind not in "iu"
            or np.any(share < 0) or np.any(share >= MODULUS)):
        raise ValueError("invalid or incomplete rotated BFV share")


def _terminal_key_codes(client_share, provider_frame, phase, rotation):
    header = _generated_header(phase)
    expected_bytes = len(header["positions"]) * QWEN_K_WIDTH * SHARE_DTYPE.itemsize
    frame = decode_frame(provider_frame, max_header=SHARE_HEADER_LIMIT, max_payload=expected_bytes)
    if not _matches_generated_header(frame.header, header) or len(frame.payload) != expected_bytes:
        raise ValueError("BFV oracle share does not match K layout, position schedule or length")
    _require_generated_share(client_share, header)
    provider = np.frombuffer(frame.payload, dtype=SHARE_DTYPE).reshape(client_share.shape)
    _require_generated_share(provider, header)
    recovered = (_rotate_codes(client_share, *rotation) + provider) % MODULUS
    recovered[recovered > MODULUS // 2] -= MODULUS
    return recovered


def _check_generated_codes(recovered, activation, weights, activation_scales, weight_scales,
                           output_scales, positions, bits, bound):
    """Scalar oracle: no share arithmetic, runtime coefficient table or gather indices."""
    unit = 1 << bits
    inputs = activation.tolist()
    matrix = weights.tolist()
    dot_bounds = [127 * sum(map(abs, row)) for row in matrix]
    expected = np.empty_like(recovered)
    expected_scaled = np.empty(recovered.shape, dtype=np.float64)
    scaled = dequantize_matmul(recovered, activation_scales, output_scales)
    oracle_bound = 0
    max_error = 0.0
    half = QWEN_HEAD_DIM // 2
    for row, (values, position) in enumerate(zip(inputs, positions, strict=True)):
        dots = [sum(x * w for x, w in zip(values, channel, strict=True)) for channel in matrix]
        for head in range(QWEN_KV_HEADS):
            for lane in range(half):
                first = head * QWEN_HEAD_DIM + lane
                second = first + half
                angle = position / QWEN_THETA ** (lane / half)
                cosine, sine = math.cos(angle), math.sin(angle)
                pair_scale = max(weight_scales[first], weight_scales[second])
                for out, other, signed_sine in ((first, second, -sine), (second, first, sine)):
                    diagonal = round(cosine * weight_scales[out] / pair_scale * unit)
                    cross = round(signed_sine * weight_scales[other] / pair_scale * unit)
                    expected[row, out] = diagonal * dots[out] + cross * dots[other]
                    oracle_bound = max(oracle_bound, abs(diagonal) * dot_bounds[out]
                                       + abs(cross) * dot_bounds[other])
                    if output_scales[out] != pair_scale / unit:
                        raise ValueError("BFV RoPE output scale does not match the paired weight scale")
                    expected_scaled[row, out] = expected[row, out] * activation_scales[row] * pair_scale / unit
                    ideal = activation_scales[row] * (
                        cosine * dots[out] * weight_scales[out]
                        + signed_sine * dots[other] * weight_scales[other]
                    )
                    max_error = max(max_error, abs(scaled[row, out] - ideal))
    if bound != oracle_bound or 2 * oracle_bound >= MODULUS:
        raise ValueError("BFV RoPE signed range does not match the no-wrap bound")
    np.testing.assert_array_equal(recovered, expected)
    # The generated scales are dyadic; these codes represent exactly in float32.
    np.testing.assert_array_equal(scaled, expected_scaled)
    return max_error


def _generated_key_weights(rng):
    weights = rng.integers(-7, 8, size=(QWEN_K_WIDTH, QWEN_HIDDEN_WIDTH), dtype=np.int8)
    # Unequal dyadic scales exercise scale alignment within each rotary pair.
    weight_scales = np.exp2(-(4 + np.arange(QWEN_K_WIDTH) % 3)).astype(np.float32)
    return weights, weight_scales


def generated_handoff():
    """Run the guarded W8A8 K projection and share-local split-half RoPE."""
    rng = np.random.default_rng(712)
    weights, weight_scales = _generated_key_weights(rng)
    phases = tuple(GENERATED_PHASES)
    headers = [_generated_header(phase) for phase in phases]
    plans = [_generated_rotation(weights, weight_scales, GENERATED_PHASES[phase]) for phase in phases]
    if 2 * signed_dot_bound(QWEN_HIDDEN_WIDTH, 8, 8) >= MODULUS:
        raise ValueError("BFV modulus does not cover the signed projection range")
    client = TiledBFVClient(QWEN_HIDDEN_WIDTH, QWEN_K_WIDTH, plain_modulus=MODULUS, guarded_handoff=True)
    spawn = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        connection, child, oracle, sender = (
            stack.enter_context(pipe) for pipe in (*spawn.Pipe(), *spawn.Pipe(duplex=False))
        )
        process = spawn.Process(
            target=_evaluate,
            args=(child, sender, client.public_context, weights, [plan[0] for plan in plans]),
            kwargs={"guarded_handoff": True},
        )
        process.start()
        child.close()
        sender.close()
        try:
            if _receive(connection) != {"ready": True, "secret_key": False}:
                raise ValueError("invalid BFV evaluator setup")
            results = {}
            for phase, header, (rotation, output_scales, bits, bound) in zip(
                phases, headers, plans, strict=True,
            ):
                positions = GENERATED_PHASES[phase]
                rows = len(positions)
                activation = rng.integers(-127, 128, size=(rows, QWEN_HIDDEN_WIDTH), dtype=np.int8)
                activation_scales = np.exp2(-(5 + np.asarray(positions) % 3))
                payloads = client.encrypt_many(activation)
                connection.send((header, payloads))
                responses, seconds = _receive(connection)
                groups = client.group_sizes(rows)
                # A legacy decoder must refuse the guarded layout before decryption.
                try:
                    client.decrypt_many(responses, groups)
                except TiledBFVError as exc:
                    if str(exc) != "invalid envelope kind, expected response":
                        raise
                else:
                    raise RuntimeError("legacy decoder accepted a guarded BFV handoff")
                client_share = client.decrypt_many(responses, groups, guarded_handoff=True)
                if not oracle.poll(TIMEOUT):
                    raise TimeoutError("rotated BFV oracle share did not arrive")
                max_frame_bytes = PREFIX.size + SHARE_HEADER_LIMIT + rows * QWEN_K_WIDTH * SHARE_DTYPE.itemsize
                frame = oracle.recv_bytes(max_frame_bytes)
                recovered = _terminal_key_codes(client_share, frame, phase, rotation)
                error = _check_generated_codes(recovered, activation, weights, activation_scales, weight_scales,
                                               output_scales, positions, bits, bound)
                results[phase] = {
                    "rows": rows,
                    "positions": list(positions),
                    "exact_outputs": int(recovered.size),
                    "rotation_fraction_bits": bits,
                    "public_signed_bound": bound,
                    "max_abs_signed_code": int(np.abs(recovered).max()),
                    "max_abs_error_vs_w8a8_exact_rope": error,
                    "handoff_row_rotations": len(groups) * client.output_tiles,
                    "encrypted_input_bytes": sum(map(len, payloads)),
                    "encrypted_client_share_bytes": sum(map(len, responses)),
                    "oracle_share_bytes": len(frame),
                    "legacy_layout_refused": True,
                    "evaluation_handoff_and_codec_seconds": seconds,
                }
            process.join(TIMEOUT)
            if process.exitcode != 0:
                raise RuntimeError("BFV projection evaluator did not retire cleanly")
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    return {
        "scope": "Local generated Qwen layer-0 K shared encrypted projection handoff: tiled BFV, "
                 "one guarded slot shift and full-slot masking per output ciphertext, then position-aware "
                 "RoPE on each share. Only the terminal oracle combines rotated shares. "
                 "No coefficient-to-slot conversion, distributed OT or circuit-privacy qualification.",
        "model": MODEL,
        "shape_revision": REVISION,
        "projection": "layer 0 K",
        "input_width": QWEN_HIDDEN_WIDTH,
        "output_width": QWEN_K_WIDTH,
        "kv_heads": QWEN_KV_HEADS,
        "head_dim": QWEN_HEAD_DIM,
        "rope_theta": QWEN_THETA,
        "evaluator_has_secret_key": False,
        "bfv_degree": client.slot_count,
        "plaintext_modulus": MODULUS,
        "public_setup_bytes": len(client.public_context),
        "phases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shared-rope", action="store_true", help="Carry projection shares into query RoPE.")
    mode.add_argument("--generated-handoff", action="store_true", help="Run the generated BFV K handoff into RoPE.")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    report = generated_handoff() if args.generated_handoff else benchmark(shared_rope=args.shared_rope)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
