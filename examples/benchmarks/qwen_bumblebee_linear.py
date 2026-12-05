"""Run BFV packed projection and output-share conversion during Qwen generation."""

import argparse
from contextlib import ExitStack
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

from pllm.runtime.quantization import (
    dequantize_matmul,
    quantize_activation_per_row,
    quantize_weight_per_row,
    signed_dot_bound,
)
from pllm.runtime.tiled_bfv import TiledBFVClient, TiledBFVServer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MODULUS = 1_073_692_673
TIMEOUT = 90


def _evaluate(connection, oracle, public_context, weights):
    with connection, oracle:
        server = TiledBFVServer(public_context, weights)
        connection.send({"ready": True, "secret_key": server.has_secret_key})
        for _ in range(2):
            payloads = connection.recv()
            started = time.perf_counter()
            responses, share = server.evaluate_to_shares(payloads)
            connection.send((responses, time.perf_counter() - started))
            # Test oracle link. The evaluator's share stays off the BFV reply.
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


def _projection(model, tokens, projection):
    weights = quantize_weight_per_row(projection.weight.detach().numpy(), bits=8)
    if signed_dot_bound(weights.in_features, 8, 8) > MODULUS // 2:
        raise ValueError("BFV modulus does not cover the signed projection range")
    started = time.perf_counter()
    client = TiledBFVClient(weights.in_features, weights.out_features, plain_modulus=MODULUS)
    public_context = client.public_context
    context = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        connection, child, oracle, share_sender = (
            stack.enter_context(channel) for channel in (*context.Pipe(), *context.Pipe(duplex=False))
        )
        process = context.Process(target=_evaluate, args=(child, share_sender, public_context, weights.values))
        process.start()
        child.close()
        share_sender.close()
        try:
            if _receive(connection) != {"ready": True, "secret_key": False}:
                raise ValueError("invalid BFV evaluator setup")
            setup_seconds = time.perf_counter() - started
            records = []
            phases = iter((("prefill", tokens.shape[1]), ("decode", 1)))

            def replace(module, args, original):
                phase, rows = next(phases)
                # The clear projection is used only for the approximation metric.
                started = time.perf_counter()
                activation = quantize_activation_per_row(args[0].numpy(), bits=8)
                if activation.rows != rows:
                    raise ValueError(f"unexpected Qwen row count during {phase}")
                payloads = client.encrypt_many(activation.values)
                connection.send(payloads)
                responses, seconds = _receive(connection)
                client_share = client.decrypt_many(responses, client.group_sizes(rows))
                if not oracle.poll(TIMEOUT):
                    raise TimeoutError("BFV oracle share did not arrive")
                provider_share = np.frombuffer(oracle.recv_bytes(client_share.size * 4), dtype="<u4")
                reconstructed = (client_share + provider_share.reshape(client_share.shape)) % MODULUS
                signed = reconstructed.astype(np.int64)
                signed[signed > MODULUS // 2] -= MODULUS
                result = dequantize_matmul(signed, activation.scales, weights.scales, output_shape=original.shape)
                output = original.new_tensor(result)
                if module.bias is not None:
                    output += module.bias
                operator_seconds = time.perf_counter() - started
                expected = activation.values.astype(np.int64) @ weights.values.astype(np.int64).T
                np.testing.assert_array_equal(signed, expected)
                records.append({
                    "phase": phase, "rows": rows, "exact_residues": int(expected.size),
                    "encrypted_input_bytes": sum(map(len, payloads)),
                    "encrypted_client_share_bytes": sum(map(len, responses)),
                    "oracle_share_bytes": int(provider_share.nbytes), "evaluation_seconds": seconds,
                    "operator_seconds": operator_seconds,
                    "max_abs_error_vs_fp32_projection": float((output - original).abs().max()),
                })
                return output

            hook = projection.register_forward_hook(replace)
            try:
                selected = _generate(model, tokens)
            finally:
                hook.remove()
            if len(records) != 2:
                raise RuntimeError("missing protected projection during prefill or cached decode")
            process.join(TIMEOUT)
            if process.exitcode != 0:
                raise RuntimeError("BFV evaluator did not retire cleanly")
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    return {
        "public_context_bytes": len(public_context), "setup_seconds": setup_seconds,
        "phases": records, "selected_ids": selected,
    }


def benchmark():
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
    report = _projection(model, tokens, projection)
    if report["selected_ids"] != control:
        raise RuntimeError("BFV projection changed the two-token generation result")
    return {
        "model": MODEL, "revision": REVISION, "projection": "layer 0 Q",
        "scope": "Packed BFV W8A8 projection in prefill and cached decode. The trusted harness "
                 "reconstructs output shares and feeds the dequantized projection into attention.",
        "output_width": projection.out_features, "input_width": projection.in_features,
        "modulus": MODULUS, "fp32_selected_ids": control, **report,
    }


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
