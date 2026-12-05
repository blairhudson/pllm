"""ROSETTA-inspired four-segment reciprocal using an encrypted BFV accumulator."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import time

from pllm.runtime.bfv_lookup import encrypted_affine_lookup

DEGREE = 16384
MODULUS = 65537
SCALE = 1024
CELLS = 16
INDEX_BITS = 4


def benchmark(*, denominators=None):
    """Check the default cell fixture or quantize caller-owned denominators."""
    _, report = evaluate_reciprocals(denominators)
    return report


def evaluate_reciprocals(denominators):
    """Return decrypted BFV results and oracle measurements for the local reference."""
    import _sealapi_cpp as seal

    # Four dyadic intervals [1,2), [2,4), [4,8), [8,16), four secants
    # apiece. Coordinate is in quarter-cell units; right endpoints belong
    # to the next cell (local zero). Each case occupies one packed block.
    cells = [(Fraction((4 + i) << segment, 4), Fraction((5 + i) << segment, 4))
             for segment in range(4) for i in range(4)]
    slopes = [round(SCALE * (1 / right - 1 / left) / 4) for left, right in cells]
    offsets = [round(SCALE / left) for left, _ in cells]
    grid = {
        (index, local): left + (right - left) * Fraction(local, 4)
        for index, (left, right) in enumerate(cells) for local in range(4)
    }
    if denominators is None:
        cases = [(index, local) for index, local in grid if local != 2]
        inputs = [grid[case] for case in cases]
    else:
        if not 1 <= len(denominators) <= DEGREE // (2 * CELLS):
            raise ValueError("denominator count must fit in one BFV row")
        inputs = [Fraction(value) for value in denominators]
        if any(not 1 <= value < 16 for value in inputs):
            raise ValueError("denominators must be in [1, 16)")
        cases = [min(grid, key=lambda case: abs(grid[case] - value)) for value in inputs]

    started = time.perf_counter()
    security = seal.SEC_LEVEL_TYPE.TC128
    parameters = seal.EncryptionParameters(seal.SCHEME_TYPE.BFV)
    parameters.set_poly_modulus_degree(DEGREE)
    parameters.set_coeff_modulus(seal.CoeffModulus.BFVDefault(DEGREE, security))
    parameters.set_plain_modulus(seal.Modulus(MODULUS))
    context = seal.SEALContext(parameters, True, security)
    if not context.parameters_set():
        raise ValueError(context.parameters_error_message())
    encoder = seal.BatchEncoder(context)
    generator = seal.KeyGenerator(context)
    encryptor = seal.Encryptor(context, generator.secret_key())
    decryptor = seal.Decryptor(context, generator.secret_key())
    galois, relin = seal.GaloisKeys(), seal.RelinKeys()
    generator.create_galois_keys([pow(3, 1 << bit, 2 * DEGREE) for bit in range(INDEX_BITS)], galois)
    generator.create_relin_keys(relin)
    setup_seconds = time.perf_counter() - started

    def encode(values):
        plaintext = seal.Plaintext()
        encoder.encode(values, plaintext)
        return plaintext

    def encrypt(values):
        result = seal.Ciphertext()
        encryptor.encrypt_symmetric(encode(values), result)
        return result

    slots = encoder.slot_count()
    pad = [0] * (slots - len(cases) * CELLS)
    encrypted_slope = encrypt([s % MODULUS for s in slopes] * len(cases) + pad)
    encrypted_offset = encrypt(offsets * len(cases) + pad)
    encrypted_local = encrypt([local for _, local in cases for _ in range(CELLS)] + pad)
    encrypted_bits = tuple(
        encrypt([(index >> bit) & 1 for index, _ in cases for _ in range(CELLS)] + pad)
        for bit in range(INDEX_BITS)
    )
    mask = encode(([1] + [0] * (CELLS - 1)) * len(cases) + pad)

    started = time.perf_counter()
    result = encrypted_affine_lookup(
        seal, seal.Evaluator(context), encrypted_slope, encrypted_offset,
        encrypted_local, encrypted_bits, galois=galois, relin=relin, output_mask=mask,
    )
    evaluation_seconds = time.perf_counter() - started
    output = seal.Plaintext()
    noise_bits = decryptor.invariant_noise_budget(result)
    if noise_bits <= 0:
        raise RuntimeError("BFV affine lookup exhausted its noise budget")
    decryptor.decrypt(result, output)
    decoded = encoder.decode_uint64(output)
    expected = [0] * slots
    for lane, (index, local) in enumerate(cases):
        expected[lane * CELLS] = offsets[index] + slopes[index] * local
    if decoded != expected:
        raise RuntimeError("encrypted lookup disagrees with the clear affine oracle")
    reciprocals = [Fraction(decoded[lane * CELLS], SCALE) for lane in range(len(cases))]
    max_reciprocal_error = max(abs(y - 1 / x) for y, x in zip(reciprocals, inputs, strict=True))
    if denominators is None and max_reciprocal_error > Fraction(1, 100):
        raise RuntimeError("affine approximation exceeds the fixture's reciprocal error bound")
    return [float(value) for value in reciprocals], {
        "experiment": "rosetta-inspired-encrypted-affine-lookup",
        "scheme": "BFV", "degree": DEGREE, "plaintext_modulus": MODULUS,
        "segments": 4, "cells_per_segment": 4, "checked_outputs": len(cases),
        "checked_zero_slots": slots - len(cases),
        "encrypted_index_bits": INDEX_BITS, "rotations": INDEX_BITS,
        "ciphertext_products": INDEX_BITS + 1, "final_noise_budget_bits": noise_bits,
        "max_abs_reciprocal_error": float(max_reciprocal_error),
        "max_abs_input_quantization_error": float(max(
            abs(grid[case] - value) for case, value in zip(cases, inputs, strict=True)
        )),
        "setup_seconds": setup_seconds, "evaluation_seconds": evaluation_seconds,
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
