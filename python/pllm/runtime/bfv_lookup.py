"""Bounded encrypted-accumulator lookup using SEAL BFV row rotations."""
from __future__ import annotations

from fractions import Fraction
from itertools import pairwise
from math import ceil
from time import perf_counter

DEGREE, MODULUS, SCALE = 16384, 65537, 1024
CELLS, INDEX_BITS = 16, 4
_RECIPROCAL_STRIDE = 128
_DENOMINATOR_BITS = 10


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


def _reciprocal_table():
    # Four dyadic segments, four secants per segment, four coordinates per cell.
    cells = [(Fraction((4 + i) << segment, 4), Fraction((5 + i) << segment, 4))
             for segment in range(4) for i in range(4)]
    slopes = [round(SCALE * (1 / right - 1 / left) / 4) for left, right in cells]
    offsets = [round(SCALE / left) for left, _ in cells]
    grid = {
        (index, local): left + (right - left) * Fraction(local, 4)
        for index, (left, right) in enumerate(cells) for local in range(4)
    }
    return grid, offsets, slopes


def _new_lookup_context(seal):
    security = seal.SEC_LEVEL_TYPE.TC128
    parameters = seal.EncryptionParameters(seal.SCHEME_TYPE.BFV)
    parameters.set_poly_modulus_degree(DEGREE)
    parameters.set_coeff_modulus(seal.CoeffModulus.BFVDefault(DEGREE, security))
    parameters.set_plain_modulus(seal.Modulus(MODULUS))
    context = seal.SEALContext(parameters, True, security)
    if not context.parameters_set():
        raise ValueError(context.parameters_error_message())
    return parameters, context


def affine_reciprocals(seal, denominators=None, *, encrypted_selection=False):
    """Evaluate a bounded batch on public secants with either selector contract."""
    grid, offsets, slopes = _reciprocal_table()
    if denominators is None:
        cases = [(index, local) for index, local in grid if local != 2]
        inputs = [grid[case] for case in cases]
    else:
        stride = _RECIPROCAL_STRIDE if encrypted_selection else CELLS
        if not 1 <= len(denominators) <= DEGREE // (2 * stride):
            raise ValueError("denominator count must fit in one BFV row")
        inputs = [Fraction(value) for value in denominators]
        if any(not 1 <= value < 16 for value in inputs):
            raise ValueError("denominators must be in [1, 16)")

    started = perf_counter()
    _, context = _new_lookup_context(seal)
    encoder = seal.BatchEncoder(context)
    generator = seal.KeyGenerator(context)
    encryptor = seal.Encryptor(context, generator.secret_key())
    decryptor = seal.Decryptor(context, generator.secret_key())
    galois, relin = seal.GaloisKeys(), seal.RelinKeys()
    rotations = 6 if encrypted_selection else INDEX_BITS
    generator.create_galois_keys([pow(3, 1 << bit, 2 * DEGREE) for bit in range(rotations)], galois)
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
    if encrypted_selection:
        return _select_reciprocals(
            seal, seal.Evaluator(context), encoder, decryptor, encrypt,
            galois, relin, grid, inputs, offsets, slopes, setup_seconds,
        )

    if denominators is not None:
        cases = [min(grid, key=lambda case: abs(grid[case] - value)) for value in inputs]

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


def _encrypted_gt_public(seal, evaluator, bits, thresholds, encode, relin):
    """Compare encrypted little-endian bits to a vector of public thresholds."""
    states = []
    for i, bit in enumerate(bits):
        threshold_bits = [(value >> i) & 1 for value in thresholds]
        complement = [1 - value for value in threshold_bits]
        greater, equal = seal.Ciphertext(), seal.Ciphertext()
        evaluator.multiply_plain(bit, encode(complement), greater)
        evaluator.multiply_plain(bit, encode([(2 * value - 1) % MODULUS for value in threshold_bits]), equal)
        evaluator.add_plain_inplace(equal, encode(complement))
        states.append((equal, greater))

    # Each step combines contiguous low/high blocks. The two terms in the
    # resulting greater-than predicate are disjoint, so Boolean OR is addition.
    while len(states) > 1:
        combined = []
        for (low_equal, low_gt), (high_equal, high_gt) in zip(states[::2], states[1::2]):
            equal, greater = seal.Ciphertext(), seal.Ciphertext()
            evaluator.multiply(high_equal, low_equal, equal)
            evaluator.relinearize_inplace(equal, relin)
            evaluator.multiply(high_equal, low_gt, greater)
            evaluator.relinearize_inplace(greater, relin)
            evaluator.add_inplace(greater, high_gt)
            combined.append((equal, greater))
        if len(states) % 2:
            combined.append(states[-1])
        states = combined
    return states[0][1]


def reciprocal_slots(count):
    """Live outputs of the reference lookup, confined to the first BFV row."""
    if type(count) is not int or not 1 <= count <= DEGREE // (2 * _RECIPROCAL_STRIDE):
        raise ValueError("denominator count must fit in one BFV row")
    return range(0, count * _RECIPROCAL_STRIDE, _RECIPROCAL_STRIDE)


def encrypt_reciprocal_selectors(inputs, encrypt):
    """Pack client-owned denominators as encrypted, little-endian Q5 selector bits."""
    positions = reciprocal_slots(len(inputs))
    values = [Fraction(value) for value in inputs]
    if any(not 1 <= value < 16 for value in values):
        raise ValueError("denominators must be in [1, 16)")
    tail = [0] * (DEGREE - positions.stop)
    codes = [ceil(value * 32) for value in values]
    return tuple(
        encrypt([(value >> bit) & 1 for value in codes for _ in range(_RECIPROCAL_STRIDE)] + tail)
        for bit in range(_DENOMINATOR_BITS)
    )


def evaluate_reciprocal_selection(seal, evaluator, encoder, encrypted_bits, count, *, galois, relin):
    """Evaluate packed selectors without a decryptor or plaintext inputs.

    Correct, binary selector packing and same-key ciphertexts/evaluation keys
    are caller preconditions for this honest-execution reference.
    """
    positions = reciprocal_slots(count)
    if len(encrypted_bits) != _DENOMINATOR_BITS or encoder.slot_count() != DEGREE:
        raise ValueError("invalid BFV reciprocal selector layout")

    def encode(values):
        plain = seal.Plaintext()
        encoder.encode(values, plain)
        return plain

    grid, offsets, slopes = _reciprocal_table()
    # Midpoints of the public grid are exactly representable in Q5. Ceiling
    # preserves the strict test x > midpoint, including the lower-cell tie rule.
    thresholds = [31, *(int(16 * (a + b)) for a, b in pairwise(grid.values())), 512]
    values = [offsets[index] + slopes[index] * local for index, local in grid]
    stride = _RECIPROCAL_STRIDE
    tail = DEGREE - positions.stop
    pad = [0] * (stride - len(values))
    # Dummy slots keep the plaintext comparison masks nonzero even for the
    # high threshold bit. The affine-value and release masks clear them.
    packed_thresholds = (thresholds + [1023] + [0] * (len(pad) - 2)) * count + [0] * tail
    greater = _encrypted_gt_public(seal, evaluator, encrypted_bits, packed_thresholds, encode, relin)
    shifted = seal.Ciphertext()
    evaluator.rotate_rows(greater, 1, galois, shifted)
    evaluator.sub_inplace(greater, shifted)
    evaluator.multiply_plain_inplace(greater, encode((values + pad) * count + [0] * tail))
    for bit in range(6):
        evaluator.rotate_rows(greater, 1 << bit, galois, shifted)
        evaluator.add_inplace(greater, shifted)
    evaluator.multiply_plain_inplace(
        greater, encode(([1] + [0] * (stride - 1)) * count + [0] * tail),
    )
    return greater


def _select_reciprocals(seal, evaluator, encoder, decryptor, encrypt, galois, relin,
                        grid, inputs, offsets, slopes, setup_seconds):
    count, slots = len(inputs), encoder.slot_count()
    positions = reciprocal_slots(count)
    encrypted_bits = encrypt_reciprocal_selectors(inputs, encrypt)
    started = perf_counter()
    greater = evaluate_reciprocal_selection(
        seal, evaluator, encoder, encrypted_bits, count, galois=galois, relin=relin,
    )
    evaluation_seconds = perf_counter() - started
    noise_bits = decryptor.invariant_noise_budget(greater)
    if noise_bits <= 0:
        raise RuntimeError("BFV encrypted reciprocal selection exhausted its noise budget")
    output = seal.Plaintext()
    decryptor.decrypt(greater, output)
    decoded = encoder.decode_uint64(output)
    expected = [0] * slots
    for position, denominator in zip(positions, inputs, strict=True):
        cell, local = min(grid, key=lambda case: abs(grid[case] - denominator))
        expected[position] = offsets[cell] + slopes[cell] * local
    if decoded != expected:
        raise RuntimeError("encrypted reciprocal selection disagrees with the clear affine oracle")
    reciprocals = [Fraction(decoded[position], SCALE) for position in positions]
    return [float(value) for value in reciprocals], {
        "experiment": "rosetta-inspired-encrypted-denominator-selection",
        "scheme": "BFV", "degree": DEGREE, "plaintext_modulus": MODULUS,
        "denominator_bits": _DENOMINATOR_BITS, "input_fractional_bits": 5,
        "public_grid_points": len(grid), "checked_outputs": count,
        "checked_zero_slots": slots - count, "final_noise_budget_bits": noise_bits,
        "max_abs_reciprocal_error": float(max(
            abs(value - 1 / denominator) for value, denominator in zip(reciprocals, inputs, strict=True)
        )),
        "setup_seconds": setup_seconds, "evaluation_seconds": evaluation_seconds,
    }
