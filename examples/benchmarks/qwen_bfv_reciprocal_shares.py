"""Local BFV reciprocal-to-shares cut on generated Qwen2.5-0.5B head denominators."""

import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
import multiprocessing
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from pllm.runtime.bfv_lookup import (
    DEGREE, MODULUS, SCALE,
    _new_lookup_context,
    encrypt_reciprocal_selectors,
    evaluate_reciprocal_selection,
    reciprocal_slots,
)
from pllm.runtime.tiled_bfv import (
    TiledBFVError, _load_parameters, _load_with_context, _save_seal,
    guarded_bfv_galois_element, handoff_bfv_slots_to_shares, import_tenseal,
)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
HEADS = 14
TIMEOUT = 90
_ORACLE_SHARE_DTYPE = np.dtype("<u8")


def _denominators(rows, cached_tokens, rng):
    # One maximum-shift exponential is exactly one. Other causal entries are
    # generated dyadics in (0, 1], so the sum is an exact rational.
    return [
        1 + sum(Fraction(rng.randrange(1, 65), 64) for _ in range(cached_tokens + row))
        for row in range(rows) for _ in range(HEADS)
    ]


def _exact_reciprocal_code(denominator):
    # Exhaustive nearest-point oracle on the reference grid. It does not use
    # selector bit packing, midpoint thresholds, BFV slots or runtime tables.
    best = None
    for segment in (1, 2, 4, 8):
        for step in range(16):
            point = Fraction(segment * (16 + step), 16)
            distance = abs(point - denominator)
            if best is None or distance < best[0]:
                cell, offset = divmod(step, 4)
                left = Fraction(segment * (4 + cell), 4)
                right = left + Fraction(segment, 4)
                intercept = round(Fraction(1024, 1) / left)
                increment = round(256 * (1 / right - 1 / left))
                best = (distance, intercept + offset * increment)
    return best[1]


def _evaluate(connection, oracle, parameters, galois_payload, relin_payload, counts):
    with connection, oracle:
        seal = import_tenseal()
        parameters = _load_parameters(seal, parameters)
        context = seal.SEALContext(parameters, True, seal.SEC_LEVEL_TYPE.TC128)
        encoder, evaluator = seal.BatchEncoder(context), seal.Evaluator(context)
        galois = _load_with_context(seal, seal.GaloisKeys, context, galois_payload, "Galois keys")
        relin = _load_with_context(seal, seal.RelinKeys, context, relin_payload, "relinearization keys")
        for count in counts:
            positions = reciprocal_slots(count)
            payloads = connection.recv()
            started = perf_counter()
            bits = tuple(
                _load_with_context(seal, seal.Ciphertext, context, payload, "selector bit")
                for payload in payloads
            )
            selected = evaluate_reciprocal_selection(
                seal, evaluator, encoder, bits, count, galois=galois, relin=relin,
            )
            try:
                handoff_bfv_slots_to_shares(
                    seal, context, evaluator, encoder, selected, positions, positions, galois=galois,
                )
            except TiledBFVError as exc:
                if str(exc) != "guarded BFV destination does not match source layout":
                    raise
            else:
                raise RuntimeError("unshifted reciprocal destination passed guarded BFV layout binding")
            selected, mask = handoff_bfv_slots_to_shares(
                seal, context, evaluator, encoder, selected, positions,
                [slot + 1 for slot in positions], galois=galois,
            )
            connection.send((_save_seal(selected), perf_counter() - started))
            # Separate terminal test-only link. The evaluator never sees the
            # key-owner share; neither share is included in the report.
            oracle.send_bytes(mask.astype(_ORACLE_SHARE_DTYPE, copy=False).tobytes())


def _check_phase(seal, decryptor, encoder, context, connection, oracle, denominators, encrypt):
    payloads = encrypt_reciprocal_selectors(denominators, encrypt)
    connection.send(payloads)
    if not connection.poll(TIMEOUT):
        raise TimeoutError("BFV reciprocal evaluator did not reply")
    response, seconds = connection.recv()
    ciphertext = _load_with_context(seal, seal.Ciphertext, context, response, "masked reciprocal")
    noise = decryptor.invariant_noise_budget(ciphertext)
    if noise <= 0:
        raise RuntimeError("masked BFV reciprocal exhausted its noise budget")
    output = seal.Plaintext()
    decryptor.decrypt(ciphertext, output)
    positions = [slot + 1 for slot in reciprocal_slots(len(denominators))]
    client = np.asarray(encoder.decode_uint64(output), dtype=np.uint64)[positions]
    if not oracle.poll(TIMEOUT):
        raise TimeoutError("BFV reciprocal oracle share did not arrive")
    expected_bytes = len(denominators) * _ORACLE_SHARE_DTYPE.itemsize
    frame = oracle.recv_bytes(expected_bytes)
    if len(frame) != expected_bytes:
        raise ValueError("invalid BFV reciprocal oracle share frame length")
    provider = np.frombuffer(frame, dtype=_ORACLE_SHARE_DTYPE)
    recovered = (client + provider) % MODULUS
    np.testing.assert_array_equal(recovered, [_exact_reciprocal_code(x) for x in denominators])
    return {
        "rows": len(denominators) // HEADS,
        "exact_outputs": len(denominators),
        "masked_slots": DEGREE,
        "handoff_row_rotations": 1,
        "unshifted_destination_refused": True,
        "encrypted_input_bytes": sum(map(len, payloads)),
        "masked_ciphertext_bytes": len(response),
        "oracle_share_bytes": provider.nbytes,
        "final_noise_budget_bits": noise,
        "evaluation_mask_and_codec_seconds": seconds,
        "max_abs_reciprocal_error": float(max(
            abs(Fraction(int(code), SCALE) - 1 / value)
            for code, value in zip(recovered, denominators, strict=True)
        )),
    }


def benchmark():
    setup = perf_counter()
    seal = import_tenseal()
    parameters, context = _new_lookup_context(seal)
    encoder = seal.BatchEncoder(context)
    generator = seal.KeyGenerator(context)
    encryptor = seal.Encryptor(context, generator.secret_key())
    decryptor = seal.Decryptor(context, generator.secret_key())
    galois, relin = seal.GaloisKeys(), seal.RelinKeys()
    rotations = [pow(3, 1 << bit, 2 * DEGREE) for bit in range(6)]
    generator.create_galois_keys([*rotations, guarded_bfv_galois_element(DEGREE)], galois)
    generator.create_relin_keys(relin)
    public_setup = tuple(map(_save_seal, (parameters, galois, relin)))

    def encrypt(values):
        plain, ciphertext = seal.Plaintext(), seal.Ciphertext()
        encoder.encode(values, plain)
        encryptor.encrypt_symmetric(plain, ciphertext)
        return _save_seal(ciphertext)

    rng = Random(712)
    phases = {"prefill": _denominators(4, 0, rng), "decode": _denominators(1, 4, rng)}
    setup_seconds = perf_counter() - setup
    spawn = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        connection, child, oracle, sender = (
            stack.enter_context(link) for link in (*spawn.Pipe(), *spawn.Pipe(duplex=False))
        )
        process = spawn.Process(
            target=_evaluate, args=(child, sender, *public_setup, [len(x) for x in phases.values()]),
        )
        process.start()
        child.close()
        sender.close()
        try:
            results = {
                phase: _check_phase(seal, decryptor, encoder, context, connection, oracle, values, encrypt)
                for phase, values in phases.items()
            }
            process.join(TIMEOUT)
            if process.exitcode != 0:
                raise RuntimeError("BFV reciprocal evaluator did not retire cleanly")
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()

    return {
        "scope": (
            "Local generated denominator fixture; key owner supplies encrypted bit slices. "
            "A separate evaluator with public parameters and evaluation keys runs BFV slot selection "
            "then a guarded slot shift and full-slot masking. Only the terminal test oracle reconstructs "
            "the live reciprocal codes. "
            "No trained weights, encrypted denominator generation, CKKS/TFHE conversion, coefficient OLT "
            "or circuit-privacy qualification."
        ),
        "model": MODEL,
        "shape_revision": REVISION,
        "query_heads": HEADS,
        "bfv_degree": DEGREE,
        "plaintext_modulus": MODULUS,
        "owner_setup_seconds": setup_seconds,
        "public_setup_bytes": sum(map(len, public_setup)),
        "phases": results,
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
