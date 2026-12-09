"""Run BFV packed projection and optionally consume output shares in Qwen RoPE."""

import argparse
from contextlib import ExitStack
import json
import multiprocessing
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pllm.runtime.quantization import (
    dequantize_matmul,
    quantize_activation_per_row,
    quantize_weight_per_row,
    signed_dot_bound,
)
from pllm.runtime.tiled_bfv import TiledBFVClient, TiledBFVError, TiledBFVServer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MODULUS = 1_073_692_673
TIMEOUT = 90
QWEN_Q_WIDTH = 896
GENERATED_PHASES = {"prefill": 4, "decode": 1}


def _rotate_codes(residues, diagonal, cross, other):
    return (residues * diagonal + residues[:, other] * cross) % MODULUS


def _evaluate(connection, oracle, public_context, weights, rotations, guarded_handoff=False):
    with connection, oracle:
        server = TiledBFVServer(public_context, weights)
        connection.send({"ready": True, "secret_key": server.has_secret_key})
        for rotation in rotations:
            payloads = connection.recv()
            started = time.perf_counter()
            responses, share = server.evaluate_to_shares(payloads, guarded_handoff=guarded_handoff)
            if rotation is not None:
                share = _rotate_codes(share.astype(np.int64), *rotation)
            connection.send((responses, time.perf_counter() - started))
            # Only the terminal clear-share oracle link is opened by the harness.
            oracle.send_bytes(share.astype("<u4", copy=False).tobytes())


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


def _rope_plan(model, tokens, weights, head_dim):
    import torch

    positions = torch.arange(tokens.shape[1] + 1).unsqueeze(0)
    cosine, sine = model.model.rotary_emb(torch.empty((), dtype=torch.float32), positions)
    heads, remainder = divmod(weights.out_features, head_dim)
    if remainder or head_dim % 2:
        raise ValueError("RoPE requires complete pairs within each head")
    other = np.roll(np.arange(weights.out_features).reshape(heads, head_dim), head_dim // 2, axis=1).ravel()
    sign = np.tile(np.repeat([-1, 1], head_dim // 2), heads)
    cosine = np.tile(cosine[0].numpy(), (1, heads))
    sine = np.tile(sine[0].numpy(), (1, heads)) * sign
    # Absorb both per-output weight scales into a common scale for each pair.
    scales = weights.scales
    paired_scale = np.maximum(scales, scales[other])
    projection_bound = 127 * np.abs(weights.values.astype(np.int64)).sum(axis=1)
    for bits in (8, 7, 6, 5, 4):
        unit = 1 << bits
        diagonal = np.rint(cosine * scales / paired_scale * unit).astype(np.int64)
        cross = np.rint(sine * scales[other] / paired_scale * unit).astype(np.int64)
        bound = np.max(np.abs(diagonal) * projection_bound + np.abs(cross) * projection_bound[other])
        if 2 * bound < MODULUS:
            break
    else:
        raise ValueError("RoPE public coefficient bound exceeds the signed BFV range")
    split = tokens.shape[1]
    rotations = [(diagonal[part], cross[part], other) for part in (slice(None, split), slice(split, None))]
    return rotations, paired_scale / unit, cosine, sine, bits, int(bound)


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


def generated_handoff():
    """Run the existing projection evaluator on generated W8A8 integers."""
    rng = np.random.default_rng(712)
    width = QWEN_Q_WIDTH
    weights = rng.integers(-7, 8, size=(width, width), dtype=np.int8)
    client = TiledBFVClient(width, width, plain_modulus=MODULUS, guarded_handoff=True)
    spawn = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        connection, child, oracle, sender = (
            stack.enter_context(pipe) for pipe in (*spawn.Pipe(), *spawn.Pipe(duplex=False))
        )
        process = spawn.Process(
            target=_evaluate,
            args=(child, sender, client.public_context, weights, [None] * len(GENERATED_PHASES), True),
        )
        process.start()
        child.close()
        sender.close()
        try:
            if _receive(connection) != {"ready": True, "secret_key": False}:
                raise ValueError("invalid BFV evaluator setup")
            results = {}
            for phase, rows in GENERATED_PHASES.items():
                activation = rng.integers(-127, 128, size=(rows, width), dtype=np.int8)
                payloads = client.encrypt_many(activation)
                connection.send(payloads)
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
                    raise TimeoutError("BFV projection oracle share did not arrive")
                provider = np.frombuffer(oracle.recv_bytes(4 * rows * width), dtype="<u4").reshape(rows, width)
                expected = activation.astype(np.int64) @ weights.astype(np.int64).T
                recovered = (client_share + provider) % MODULUS
                recovered[recovered > MODULUS // 2] -= MODULUS
                np.testing.assert_array_equal(recovered, expected)
                results[phase] = {
                    "rows": rows,
                    "exact_outputs": int(expected.size),
                    "handoff_row_rotations": len(groups) * client.output_tiles,
                    "encrypted_input_bytes": sum(map(len, payloads)),
                    "encrypted_client_share_bytes": sum(map(len, responses)),
                    "oracle_share_bytes": provider.nbytes,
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
        "scope": "Local generated Qwen layer-0 Q projection; tiled BFV, one guarded slot shift and "
                 "full-slot masking per output ciphertext; only the terminal oracle combines shares. "
                 "No coefficient repacking or circuit-privacy qualification.",
        "model": MODEL,
        "shape_revision": REVISION,
        "input_width": width,
        "output_width": width,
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
    mode.add_argument("--generated-handoff", action="store_true", help="Run a generated BFV slot handoff.")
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
