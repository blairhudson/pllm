"""CacheMir-inspired CKKS append and attention across a KV packing boundary."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile
import time

from pllm.runtime import ckks_reference
from pllm.runtime.ckks_interleaved_cache import InterleavedCKKSCache

HEADS, HEAD_DIM, PERIOD = 2, 2, 8
SCORE_BOUND = 0.25
KEYS = (
    (.25, -.125, -.375, .125),
    (.125, .25, .5, -.25),
    (-.25, .375, .125, .5),
    (.5, .25, -.125, -.25),
    (-.375, -.25, .25, -.5),
)
VALUES = (
    (-.25, .125, .5, -.125),
    (.375, .25, -.375, .125),
    (-.125, -.25, .375, .625),
    (.25, -.5, .25, -.5),
    (.75, .875, -.75, .375),
)
QUERY = (.375, -.25, -.125, .375)


def dense_attention_oracle(keys, values, query):
    # Direct dense reference: it does not use ciphertext placement, masks,
    # rotations or the multiplication-tree implementation of the reciprocal.
    approximate, exact = [], []
    for head in range(HEADS):
        columns = range(head * HEAD_DIM, (head + 1) * HEAD_DIM)
        scores = [sum(query[i] * key[i] for i in columns) / math.sqrt(HEAD_DIM) for key in keys]
        if any(not abs(score) <= SCORE_BOUND for score in scores):
            raise ValueError("attention slice scores must be in [-1/4, 1/4]")
        weights = [(1 + score / 2)**2 / len(scores) for score in scores]
        denominator = sum(weights)
        inverse = (1 - (1 - denominator)**4) / denominator
        exact_weights = [math.exp(score) for score in scores]
        for i in columns:
            approximate.append(inverse * sum(w * value[i] for w, value in zip(weights, values, strict=True)))
            exact.append(sum(w * value[i] for w, value in zip(exact_weights, values, strict=True))
                         / sum(exact_weights))
    return approximate, exact


def encrypt_row(seal, client, cache, row):
    # Poison unused lanes so full-slot checks catch missing placement masks.
    slots = [.9375] * cache.slots
    for slot, value in zip((i for head in cache.outputs for i in head), row, strict=True):
        slots[slot] = value
    plain, cipher = seal.Plaintext(), seal.Ciphertext()
    client.encoder.encode(slots * cache.repeats, float(2**40), plain)
    client.encryptor.encrypt(plain, cipher)
    return cipher


def decode_attention(seal, client, cache, result, approximate):
    plain = seal.Plaintext()
    client.decryptor.decrypt(result, plain)
    decoded = client.encoder.decode_double(plain)
    output_slots = [slot for head in cache.outputs for slot in head]
    expected = [0.0] * cache.slots
    for slot, ref in zip(output_slots, approximate, strict=True):
        expected[slot] = ref
    if len(decoded) != cache.slots * cache.repeats or any(not math.isfinite(v) for v in decoded):
        raise RuntimeError("encrypted attention decoded invalid slots")
    error = max(abs(value - expected[i % cache.slots]) for i, value in enumerate(decoded))
    if error > 1e-5:
        raise RuntimeError("encrypted attention disagrees with the dense oracle")
    return [decoded[slot] for slot in output_slots], error


def benchmark(*, keys=KEYS, values=VALUES, query=QUERY):
    """Run the five-token boundary workload with generated or caller-owned rows."""
    import _sealapi_cpp as seal
    from pllm import _native

    if len(keys) != len(KEYS) or len(values) != len(KEYS):
        raise ValueError("boundary workload requires five key rows and five value rows")
    if any(len(row) != HEADS * HEAD_DIM or not all(map(math.isfinite, row))
           for row in (*keys, *values, query)):
        raise ValueError("cache inputs require one finite value per head feature")
    approximate, exact = dense_attention_oracle(keys, values, query)
    layout = json.loads(_native.ckks_interleaved_cache_layout(PERIOD, HEADS, HEAD_DIM, len(keys)))
    with tempfile.TemporaryDirectory(prefix="pllm-ckks-kv-") as directory:
        client, provider, metadata = ckks_reference.setup(
            seal, _native, Path(directory), depth=7, rotation_steps=(1, 2, 4),
            relinearization=True, live_ciphertexts=32, queries=1,
            binding=b"interleaved-cache-reference-v1".ljust(32, b"\0"),
        )
        arithmetic = provider.arithmetic
        cache = InterleavedCKKSCache(arithmetic, layout)

        for key, value in zip(keys[:-1], values[:-1], strict=True):
            cache.append(encrypt_row(seal, client, cache, key), encrypt_row(seal, client, cache, value))
        before = cache.ciphertext_counts
        key = encrypt_row(seal, client, cache, keys[-1])
        value = encrypt_row(seal, client, cache, values[-1])
        encrypted_query = encrypt_row(seal, client, cache, query)
        started = time.perf_counter()
        cache.append(key, value)
        append_seconds = time.perf_counter() - started
        after = cache.ciphertext_counts
        started = time.perf_counter()
        result = cache.attention(encrypted_query)
        read_seconds = time.perf_counter() - started
        remaining_depth = arithmetic.level(result)
        decoded, error = decode_attention(seal, client, cache, result, approximate)
        client.retire()
        provider.retire()
    if before != {"key": 2, "value": 2} or after != {"key": 3, "value": 4}:
        raise RuntimeError("encrypted attention did not cross both packing boundaries")
    return {
        "experiment": "cachemir-inspired-encrypted-interleaved-cache",
        "scheme": "CKKS", "degree": metadata["parameters"]["degree"],
        "heads": HEADS, "head_dim": HEAD_DIM, "logical_slots": PERIOD,
        "checked_slots": cache.slots * cache.repeats, "attention_tokens": len(keys),
        "ciphertexts_before_append": before, "ciphertexts_after_append": after,
        "max_abs_ckks_error": error,
        "max_abs_softmax_error": max(abs(value - ref) for value, ref in zip(decoded, exact, strict=True)),
        "remaining_depth": remaining_depth, "operations": dict(arithmetic.counts),
        "setup_seconds": metadata["setup_seconds"], "boundary_append_seconds": append_seconds,
        "attention_read_seconds": read_seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(benchmark(), indent=2) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(report)
    print(report, end="")


if __name__ == "__main__":
    main()
