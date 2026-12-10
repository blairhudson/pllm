"""Bounded SEAL BFV coefficient projection/interleaving, using public ciphertexts.

Independent implementation of trace algebra and BumbleBee Figure 6. Native RNS
division precedes the complete trace; plaintext-ring division is never used.
"""
from __future__ import annotations

import struct

DEGREE = 4096


def geometry(stride: int, count: int) -> tuple[int, tuple[int, ...], int]:
    if (type(stride) is not int or stride < 1 or stride > DEGREE or stride & (stride - 1)
            or type(count) is not int or not 1 <= count <= min(stride, 256)):
        raise ValueError("invalid bounded coefficient repacking geometry")
    if count == 1:
        return 1, (), 0
    padded = 1 << (count - 1).bit_length()
    elements = tuple(DEGREE // (1 << i) + 1 for i in range(stride.bit_length() - 1))
    return padded, elements, padded * (stride.bit_length() - padded.bit_length()) + padded - 1


def _words(context, ciphertext, header):
    # The binding has no mutable coefficient view. Construct only an uncompressed
    # SEAL 4.1/4.3 size-two BFV frame, then use SEAL's checked context-bound loader.
    if (len(header) != 16 or header[:4] != b"\x5e\xa1\x10\x04" or header[4] not in (1, 3)
            or ciphertext.is_ntt_form() or ciphertext.size() != 2
            or ciphertext.poly_modulus_degree() != DEGREE or ciphertext.scale != 1.0
            or ciphertext.parms_id() != context.first_parms_id()):
        raise ValueError("unsupported SEAL coefficient representation")
    moduli = [q.value() for q in context.first_context_data().parms().coeff_modulus()]
    if ciphertext.coeff_modulus_size() != len(moduli) or not 1 <= len(moduli) <= 2:
        raise ValueError("unsupported SEAL RNS geometry")
    data = ciphertext.dyn_array()
    count = 2 * DEGREE * len(moduli)
    if data.size() != count:
        raise ValueError("noncanonical SEAL coefficient buffer")
    words = struct.pack(f"<{count}Q", *(data[i] for i in range(count)))
    return words, moduli


def _load_words(seal, context, template, words, moduli, header, path):
    count = 2 * DEGREE * len(moduli)
    if len(words) != count * 8:
        raise ValueError("noncanonical rebuilt RNS frame")

    def frame(body):
        return header[:5] + bytes(3) + struct.pack("<Q", 16 + len(body)) + body

    body = struct.pack("<4QBQQQdQ", *template.parms_id(), 0, 2, DEGREE, len(moduli), 1.0, 1)
    body += frame(struct.pack("<Q", count) + words)
    path.write_bytes(frame(body))
    try:
        result = seal.Ciphertext()
        result.load(context, str(path))
    finally:
        path.unlink(missing_ok=True)
    return result


def _divide(seal, native, context, ciphertext, divisor, header, path):
    words, moduli = _words(context, ciphertext, header)
    scaled = native.coefficient_repacking_divide(words, moduli, divisor)
    return _load_words(seal, context, ciphertext, scaled, moduli, header, path)


def _embed_coefficient(seal, native, context, template, coefficient, header, path):
    words, moduli = _words(context, template, header)
    lwe = native.coefficient_repacking_extract(words, moduli, coefficient)
    words = native.coefficient_repacking_embed(lwe, moduli)
    return _load_words(seal, context, template, words, moduli, header, path)


def pack_lwes(seal, native, context, evaluator, encryptor, keys, ciphertexts, positions, header, path):
    """Sample-extract arbitrary RLWE coefficients and pack their LWE messages.

    Extracted (b,a) contains no secret key or plaintext. Its RLWE embedding has
    the correct constant term; trace/interleaving removes the other terms.
    """
    geometry(DEGREE, len(positions))
    if any(type(owner) is not int or type(coefficient) is not int
           or not 0 <= owner < len(ciphertexts) or not 0 <= coefficient < DEGREE
           for owner, coefficient in positions):
        raise ValueError("invalid LWE extraction address")
    embedded = [
        _embed_coefficient(seal, native, context, ciphertexts[owner], coefficient, header, path)
        for owner, coefficient in positions
    ]
    out, _, operations = interleave(seal, native, context, evaluator, encryptor, keys,
        embedded, DEGREE, header, path, source_offset=0)
    return out, [(0, i) for i in range(len(positions))], operations


class _Repacking:
    def __init__(self, seal, native, context, evaluator, keys, header, path):
        self.seal = seal
        self.native = native
        self.context = context
        self.evaluator = evaluator
        self.keys = keys
        self.header = header
        self.path = path

    def shift(self, x, exponent):
        exponent %= 2 * DEGREE
        negative = exponent >= DEGREE
        exponent %= DEGREE
        out = self.seal.Ciphertext()
        self.evaluator.multiply_plain(x, self.seal.Plaintext("1" + (f"x^{exponent}" if exponent else "")), out)
        # Negate in the ciphertext ring. Multiplying by plaintext t-1 is also
        # congruent to -1 after decryption, but unnecessarily amplifies noise.
        if negative:
            self.evaluator.negate_inplace(out)
        return out

    def auto(self, x, element):
        out = self.seal.Ciphertext()
        self.evaluator.apply_galois(x, element, self.keys, out)
        return out

    def combine(self, x, y, subtract=False):
        out = self.seal.Ciphertext()
        (self.evaluator.sub if subtract else self.evaluator.add)(x, y, out)
        return out

    def trace(self, x, stride, padded):
        x = _divide(self.seal, self.native, self.context, x, stride, self.header, self.path)
        h = padded
        while h < stride:
            x = self.combine(x, self.auto(x, DEGREE // h + 1))
            h *= 2
        return x

    def pair(self, values, j, h, *, retire=False):
        left, right = values[j], values[j + h]
        if retire:
            values[j] = values[j + h] = None
        shifted = self.shift(right, h)
        del right
        total = self.combine(left, shifted)
        diff = self.combine(left, shifted, True)
        del left
        diff = self.auto(diff, DEGREE // h + 1)
        return self.combine(total, diff)


def pack_lwes_owned(seal, native, context, evaluator, keys, *, count, take_product, coefficient, header, path):
    """Pack a power-of-two set of one-use products from increasing lane indices.

    The producer transfers ownership when called. The receiver retains only the
    traced frontier and the active lane/pair. Output is returned only after all
    products and reduction levels succeed.
    """
    padded, _, operations = geometry(DEGREE, count)
    if (padded != count or count < 2 or not callable(take_product)
            or type(coefficient) is not int or not 0 <= coefficient < DEGREE):
        raise ValueError("invalid owned LWE extraction geometry")
    repacking = _Repacking(seal, native, context, evaluator, keys, header, path)
    values = []
    for lane in range(count):
        values.append(repacking.trace(
            _embed_coefficient(seal, native, context, take_product(lane), coefficient, header, path),
            DEGREE, padded,
        ))
    h = padded // 2
    while h:
        for j in range(h):
            values[j] = repacking.pair(values, j, h, retire=True)
        del values[h:]
        h //= 2
    return values[0], [(0, i) for i in range(count)], operations


def interleave(seal, native, context, evaluator, encryptor, keys, ciphertexts, stride, header, path, *, source_offset=None):
    """Retain input j's coefficients at k*stride+stride-1 at k*stride+j.

    All other coefficients vanish. Caller masks every coefficient before sending
    the result. Public geometry bounds all allocations and Galois operations.
    """
    count = len(ciphertexts)
    padded, elements, operations = geometry(stride, count)
    offset = stride - 1 if source_offset is None else source_offset
    if type(offset) is not int or not 0 <= offset < stride:
        raise ValueError("invalid public coefficient offset")
    if not elements:
        return ciphertexts[0], lambda owner, coefficient: coefficient, operations

    repacking = _Repacking(seal, native, context, evaluator, keys, header, path)
    values = []
    for index in range(padded):
        if index < count:
            x = repacking.shift(ciphertexts[index], -offset) if offset else ciphertexts[index]
        else:
            x = seal.Ciphertext()
            encryptor.encrypt_zero(x)
        values.append(repacking.trace(x, stride, padded))
        del x
    h = padded // 2
    while h:
        next_values = []
        for j in range(h):
            next_values.append(repacking.pair(values, j, h))
        values = next_values
        h //= 2
    return values[0], lambda owner, coefficient: coefficient - offset + owner, operations
