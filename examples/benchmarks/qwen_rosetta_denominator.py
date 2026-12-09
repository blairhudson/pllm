"""Reduce a generated Qwen2 weight row in CKKS and probe ROSETTA's conversion gate."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import Mock

import numpy as np

from examples.benchmarks.qwen_ckks_projected_attention import generated_layer
from pllm.runtime import ckks_reference as ckks
from pllm.runtime.ckks_softmax import row_sum
from pllm.runtime.rosetta_conversion import (
    DenominatorConversionUnavailable,
    require_live_denominator_conversion,
)

WIDTH = 4
FRACTION_BITS = 12
ATOL = 1e-5


def benchmark():
    import _sealapi_cpp as seal
    from pllm import _native

    # Final query of the four-token causal prefix; use one generated Q/K head.
    # Begin at the dyadic weight row. The clear fixture exponential and rounding
    # do not stand in for ROSETTA's encrypted exponential or selector.
    q, k, _ = generated_layer()
    scores = k[:WIDTH] @ q[WIDTH - 1] / np.sqrt(q.shape[1])
    unit = 1 << FRACTION_BITS
    weight_numerators = np.rint(np.exp(scores - scores.max()) * unit).astype(int).tolist()
    weights = [value / unit for value in weight_numerators]
    expected = sum(weight_numerators) / unit

    binding = hashlib.sha256(b"rosetta|generated-qwen2|625|causal-width4|dyadic-q12").digest()
    rotation_keys = (1,)
    with TemporaryDirectory(prefix="pllm-rosetta-denominator-") as work:
        client, provider, setup = ckks.setup(
            seal, _native, Path(work), depth=1, rotation_steps=rotation_keys,
            relinearization=False, live_ciphertexts=4, queries=1, binding=binding,
        )
        decryptor = Mock(wraps=client.decryptor)
        client.decryptor = decryptor
        try:
            slots = client.encoder.slot_count()
            request = client.request(weights * (slots // WIDTH))
            states = {}
            conversion = {}

            def evaluate(arithmetic, encrypted_weights):
                states["input"] = {
                    "remaining_levels": arithmetic.level(encrypted_weights),
                    "scale": encrypted_weights.scale,
                }
                denominator = row_sum(arithmetic, encrypted_weights, WIDTH)
                try:
                    require_live_denominator_conversion(arithmetic, denominator, source_slot=0)
                except DenominatorConversionUnavailable as error:
                    conversion.update(
                        refusal=error.code, source_slot=error.source_slot,
                        missing_requirements=error.missing_requirements,
                    )
                    states["output"] = {
                        "remaining_levels": error.remaining_levels, "scale": error.scale,
                    }
                else:
                    raise RuntimeError("expected the installed conversion adapter to refuse")
                # Return CKKS only to the terminal oracle after the live gate refuses.
                return denominator

            started = perf_counter()
            reply = provider.evaluate(request, evaluate)
            evaluation_seconds = perf_counter() - started
            if decryptor.decrypt.call_count != 0:
                raise RuntimeError("denominator was opened before the terminal oracle")
            actual = client.receive(reply, output_depth=0)
            error = max(abs(value - expected) for value in actual)
            if error > ATOL or decryptor.decrypt.call_count != 1:
                raise RuntimeError(f"CKKS denominator oracle failed: {error=}")
            if states["input"] != states["output"]:
                raise RuntimeError("rotate/add changed the CKKS level or scale")
        finally:
            client.retire()
            provider.retire()

    return {
        "scope": "local generated Qwen2 one-head slice; separate SEAL contexts in one process",
        "causal_prefix": WIDTH,
        "head_width": q.shape[1],
        "weight_numerators": weight_numerators,
        "weight_fraction_bits": FRACTION_BITS,
        "expected_denominator": expected,
        "checked_slots": slots,
        "max_abs_error": error,
        "abs_tolerance": ATOL,
        "terminal_decryptions": decryptor.decrypt.call_count,
        "rotation_keys": rotation_keys,
        "operation_counts": dict(provider.arithmetic.counts),
        "ckks_state": states,
        "conversion": conversion,
        "setup_frame_bytes": setup["setup_frame_bytes"],
        "request_bytes": provider.request_bytes,
        "reply_bytes": provider.reply_bytes,
        "evaluation_seconds": evaluation_seconds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(benchmark(), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as stream:
            stream.write(report + "\n")
    print(report)
