"""Bounded encrypted-accumulator lookup using SEAL BFV row rotations."""
from __future__ import annotations

from fractions import Fraction
from time import perf_counter

DEGREE, MODULUS, SCALE = 16384, 65537, 1024
CELLS, INDEX_BITS = 16, 4


def blind_rotate_rows(seal, evaluator, accumulator, index_bits, *, galois, relin):
    """Select a cyclic shift using little-endian encrypted SIMD bits.

    Each step applies CMUX to two ciphertexts under the same key and context:
    acc + bit * (rotate(acc, 2**step) - acc). The caller supplies binary,
    correctly packed selectors and budgets one product per bit. No index
    extraction, decryption, bootstrap, or fresh lookup accumulator occurs.
    """
    if not 1 <= len(index_bits) <= 4:
        raise ValueError("bounded BFV lookup requires one to four encrypted bits")
    for step, bit in enumerate(index_bits):
        shifted, delta, selected, result = (seal.Ciphertext() for _ in range(4))
        evaluator.rotate_rows(accumulator, 1 << step, galois, shifted)
        evaluator.sub(shifted, accumulator, delta)
        evaluator.multiply(bit, delta, selected)
        evaluator.relinearize_inplace(selected, relin)
        evaluator.add(accumulator, selected, result)
        accumulator = result
    return accumulator


def encrypted_affine_lookup(seal, evaluator, slope, offset, coordinate, index_bits,
                            *, galois, relin, output_mask):
    """Build an encrypted affine accumulator, rotate it, and mask released slots."""
    accumulator = seal.Ciphertext()
    evaluator.multiply(slope, coordinate, accumulator)
    evaluator.relinearize_inplace(accumulator, relin)
    evaluator.add_inplace(accumulator, offset)
    selected = blind_rotate_rows(seal, evaluator, accumulator, index_bits, galois=galois, relin=relin)
    result = seal.Ciphertext()
    evaluator.multiply_plain(selected, output_mask, result)
    return result


def affine_reciprocals(seal, denominators=None):
    """Evaluate a bounded batch of encrypted reciprocal selectors on public secants."""
    # Four dyadic segments, four secants per segment, four coordinates per cell.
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

    started = perf_counter()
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
    setup_seconds = perf_counter() - started

    def encode(values):
        plain = seal.Plaintext()
        encoder.encode(values, plain)
        return plain

    def encrypt(values):
        cipher = seal.Ciphertext()
        encryptor.encrypt_symmetric(encode(values), cipher)
        return cipher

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
    started = perf_counter()
    result = encrypted_affine_lookup(
        seal, seal.Evaluator(context), encrypted_slope, encrypted_offset,
        encrypted_local, encrypted_bits, galois=galois, relin=relin, output_mask=mask,
    )
    evaluation_seconds = perf_counter() - started
    noise_bits = decryptor.invariant_noise_budget(result)
    if noise_bits <= 0:
        raise RuntimeError("BFV affine lookup exhausted its noise budget")
    output = seal.Plaintext()
    decryptor.decrypt(result, output)
    decoded = encoder.decode_uint64(output)
    expected = [0] * slots
    for lane, (index, local) in enumerate(cases):
        expected[lane * CELLS] = offsets[index] + slopes[index] * local
    if decoded != expected:
        raise RuntimeError("encrypted lookup disagrees with the clear affine oracle")
    recovered = [Fraction(decoded[lane * CELLS], SCALE) for lane in range(len(cases))]
    reciprocal_error = max(abs(y - 1 / x) for y, x in zip(recovered, inputs, strict=True))
    if denominators is None and reciprocal_error > Fraction(1, 100):
        raise RuntimeError("affine approximation exceeds the fixture's reciprocal error bound")
    return [float(value) for value in recovered], {
        "experiment": "rosetta-inspired-encrypted-affine-lookup",
        "scheme": "BFV", "degree": DEGREE, "plaintext_modulus": MODULUS,
        "segments": 4, "cells_per_segment": 4, "checked_outputs": len(cases),
        "checked_zero_slots": slots - len(cases),
        "encrypted_index_bits": INDEX_BITS, "rotations": INDEX_BITS,
        "ciphertext_products": INDEX_BITS + 1, "final_noise_budget_bits": noise_bits,
        "max_abs_reciprocal_error": float(reciprocal_error),
        "max_abs_input_quantization_error": float(max(
            abs(grid[case] - value) for case, value in zip(cases, inputs, strict=True)
        )),
        "setup_seconds": setup_seconds, "evaluation_seconds": evaluation_seconds,
    }
