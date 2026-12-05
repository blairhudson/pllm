"""Check BFV packed projection and output shares on Qwen prefill/decode tensors."""

import argparse
from contextlib import ExitStack
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

from pllm.runtime.quantization import quantize_activation_per_row, quantize_weight_per_row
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


def _projection(activations, weights):
    client = TiledBFVClient(weights.shape[1], weights.shape[0], plain_modulus=MODULUS)
    context = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        connection, child, oracle, share_sender = (
            stack.enter_context(channel) for channel in (*context.Pipe(), *context.Pipe(duplex=False))
        )
        process = context.Process(target=_evaluate, args=(child, share_sender, client.public_context, weights))
        process.start()
        child.close()
        share_sender.close()
        try:
            if _receive(connection) != {"ready": True, "secret_key": False}:
                raise ValueError("invalid BFV evaluator setup")
            records = []
            for phase, activation in zip(("prefill", "decode"), activations, strict=True):
                values = quantize_activation_per_row(activation, bits=8).values
                payloads = client.encrypt_many(values)
                connection.send(payloads)
                responses, seconds = _receive(connection)
                client_share = client.decrypt_many(responses, client.group_sizes(len(values)))
                if not oracle.poll(TIMEOUT):
                    raise TimeoutError("BFV oracle share did not arrive")
                provider_share = np.frombuffer(oracle.recv_bytes(client_share.size * 4), dtype="<u4")
                reconstructed = (client_share + provider_share.reshape(client_share.shape)) % MODULUS
                expected = values.astype(np.int64) @ weights.astype(np.int64).T % MODULUS
                np.testing.assert_array_equal(reconstructed, expected)
                records.append({
                    "phase": phase, "rows": len(values), "exact_residues": int(expected.size),
                    "encrypted_input_bytes": sum(map(len, payloads)),
                    "encrypted_client_share_bytes": sum(map(len, responses)),
                    "oracle_share_bytes": int(provider_share.nbytes), "evaluation_seconds": seconds,
                })
            process.join(TIMEOUT)
            if process.exitcode != 0:
                raise RuntimeError("BFV evaluator did not retire cleanly")
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    return {"public_context_bytes": len(client.public_context), "phases": records}


def benchmark():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = {"revision": REVISION, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, **options).eval()
    tokens = tokenizer("The quick brown fox", return_tensors="pt", add_special_tokens=False).input_ids
    projection = model.model.layers[0].self_attn.q_proj
    captured = []
    hook = projection.register_forward_pre_hook(lambda _, args: captured.append(args[0][0].numpy().copy()))
    try:
        with torch.inference_mode():
            prefill = model(tokens, use_cache=True, logits_to_keep=1)
            feedback = prefill.logits.argmax(dim=-1)
            model(feedback, past_key_values=prefill.past_key_values, use_cache=True, logits_to_keep=1)
    finally:
        hook.remove()
    weights = quantize_weight_per_row(projection.weight.detach().numpy(), bits=8).values
    return {
        "model": MODEL, "revision": REVISION, "projection": "layer 0 Q",
        "scope": "Packed BFV W8A8 projection replay on prefill and cached-decode inputs. "
                 "Trusted test oracle reconstructs shares outside the decoder.",
        "output_width": weights.shape[0], "input_width": weights.shape[1], "modulus": MODULUS,
        **_projection(captured, weights),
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
