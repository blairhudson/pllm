"""Bounded encrypted-accumulator lookup using SEAL BFV row rotations."""
from __future__ import annotations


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
