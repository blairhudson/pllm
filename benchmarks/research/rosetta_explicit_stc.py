"""Exact word and directed diagonal check for the explicit no-key StC probe."""

import argparse
from fractions import Fraction as F
from functools import lru_cache
from math import ceil, prod
import struct
import sys

from .rosetta_public_encoder import (
    binary64, coefficient_intervals, cosines, half_away, profile, sqrt_interval, times,
)

VERSION = b"pllm-rosetta-explicit-stc-v1\n"
N = 65536
GRID = 4096
DIM = N // GRID
LIMIT = F(1, 10**8)
S19 = F(float.fromhex("0x1.0002998526e61p+40"))
S20 = F(float.fromhex("0x1.0002b70a50339p+40"))
DENOMINATOR = F(11705, 4096)
IMPULSE = [0, -(1 << 37), *([0] * (DIM - 2))]
FAULTS = ("layout", "diagonal-order", "order", "scale", "early", "late", "off-grid")
WORD = struct.Struct("<Q")
TOWER_BYTES = N * WORD.size
ZERO_GAP = bytes((GRID - 1) * WORD.size)
FRAME_BYTES = len(VERSION) + 8 * (
    2 + 2 * 29 + 4 * (4 + 1 + 20) + 2 * (16 + 5 + 2 * 5 + 2 * 3) + 56 * N
)


def basis():
    q, p, _ = profile()
    return q, p, q[:2] + p


def gain():
    return binary64(binary64(F(basis()[0][0][0])) / S20) / 4096


@lru_cache(maxsize=4)
def ideal_diagonal(shift):
    # Independent dense construction, then direct inverse evaluation at the
    # eight roots 5^j mod 32 and their conjugates. No FFT or libm.
    even = cosines()
    first = [even[0]]
    for k in range(1, 9):
        first.append(even[k // 2] if k % 2 == 0 else
                     sqrt_interval(tuple((1 + x) / 2 for x in even[k])))
    top = first + [times(first[k], -1) for k in range(7, -1, -1)]
    cosine = top + top[-2:0:-1]
    matrix = [[(2 * pow(5, row, 16) * (col % 4) + 8 * (col >= 4)) % 32
               for col in range(8)] for row in range(4)]
    # The cyclic rotation is left, so an entry in column c contributes at
    # row c-shift in the period-eight diagonal.
    phases = [matrix[(col - shift) % 4][col] for col in range(shift, 8)]
    phases += [matrix[(col - shift) % 4][col] for col in range(shift)]
    return [tuple(map(sum, zip(*(times(cosine[(phase - i * pow(5, j, 32)) % 32], F(1, 8))
                               for j, phase in enumerate(phases)), strict=True)))
            for i in range(DIM)]


def rotate(poly, index):
    result = [0] * DIM
    for i, value in enumerate(poly):
        quotient, position = divmod(i * index, DIM)
        result[position] = -value if quotient % 2 else value
    return result


def multiply(left, right):
    result = [0] * DIM
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            quotient, position = divmod(i + j, DIM)
            result[position] += -a * b if quotient else a * b
    return result


def folded_words(input_words, diagonals):
    # c0-only extension is multiplication by P with zero P limbs. Public
    # automorphisms preserve that ideal; down is exact division by P.
    accumulated = [0] * DIM
    for shift, diagonal in enumerate(diagonals):
        terms = multiply(rotate(input_words, 5**shift), diagonal)
        accumulated = [a + b for a, b in zip(accumulated, terms, strict=True)]
    return [a + b for a, b in zip(accumulated, rotate(accumulated, 625), strict=True)]


def bottom(folded):
    q, _, _ = basis()
    modulus, drop = q[0][0], q[1][0]
    # DropLastElementAndScale uses the two-argument NativeVector copy,
    # which maps the centered last-limb representative into the kept limb.
    return [((value + drop // 2) // drop) % modulus for value in folded]


def pack_words(words):
    return struct.pack(f"<{len(words)}Q", *words)


def basis_bytes(towers):
    return pack_words([len(towers), *(value for tower in towers for value in tower)])


def metadata(level, degree, slots, scale):
    return struct.pack("<QQQd", level, degree, slots, float(scale))


@lru_cache(maxsize=4)
def crt(towers):
    modulus = prod(q for q, _ in towers)
    lifts = [(modulus // q) * pow(modulus // q, -1, q) for q, _ in towers]
    return modulus, lifts


def centered(value, modulus):
    return (value + modulus // 2) % modulus - modulus // 2


class Reader:
    def __init__(self, data):
        if len(data) != FRAME_BYTES:
            raise ValueError("incorrect transcript size")
        self.data = memoryview(data)
        self.offset = 0

    def take(self, size):
        start = self.offset
        self.offset += size
        return self.data[start:self.offset]

    def expect(self, expected):
        if self.take(len(expected)) != expected:
            raise ValueError("incorrect transcript metadata or basis")

    def polynomial(self, towers, *, signed=True):
        self.expect(basis_bytes(towers))
        columns = []
        for q, _ in towers:
            data = self.take(TOWER_BYTES)
            residues = []
            for offset in range(0, TOWER_BYTES, GRID * WORD.size):
                value, = WORD.unpack_from(data, offset)
                if value >= q or data[offset + WORD.size:offset + GRID * WORD.size] != ZERO_GAP:
                    raise ValueError("noncanonical word or off-grid support")
                residues.append(value)
            columns.append(residues)
        if not signed:
            return columns[0]
        modulus, lifts = crt(towers)
        return [centered(sum(x * y for x, y in zip(row, lifts, strict=True)), modulus)
                for row in zip(*columns, strict=True)]


def error(words, intervals, scale):
    return sum(max(abs(F(word) / scale - endpoint) for endpoint in interval)
               for word, interval in zip(words, intervals, strict=True))


def denominator_intervals():
    sparse = coefficient_intervals([DENOMINATOR, F(0), F(0), F(0)])
    return [sparse[i // 2] if i % 2 == 0 else (F(0), F(0)) for i in range(DIM)]


def verify(data):
    q, p, qp = basis()
    reader = Reader(data)
    reader.expect(VERSION + basis_bytes(q) + basis_bytes(p))
    diagonals = []
    radius = F(0)
    for shift in range(4):
        reader.expect(metadata(19, 1, N // 2, S19))
        words = reader.polynomial(qp)
        diagonals.append(words)
        radius += error(words, ideal_diagonal(shift), S19 * gain())
        if radius > LIMIT:
            raise ValueError("diagonal error exceeds bound")
    for impulse in (False, True):
        reader.expect(metadata(19, 1, 4, S19))
        input_words = reader.polynomial(q[:2])
        if impulse:
            if input_words != IMPULSE:
                raise ValueError("wrong impulse")
        elif error(input_words, denominator_intervals(), S19) > F(1, 10**11):
            raise ValueError("denominator carrier outside bound")
        reader.expect(metadata(19, 2, 4, binary64(S19**2)) * 2)
        folded = folded_words(input_words, diagonals)
        q_product, _ = crt(q[:2])
        if reader.polynomial(q[:2]) != [centered(x, q_product) for x in folded]:
            raise ValueError("down c0 mismatch")
        if any(reader.polynomial(q[:2])):
            raise ValueError("down c1 is not zero")
        reader.expect(metadata(20, 1, 4, S20))
        if reader.polynomial(q[:1], signed=False) != bottom(folded):
            raise ValueError("bottom c0 mismatch")
        if any(reader.polynomial(q[:1], signed=False)):
            raise ValueError("bottom c1 is not zero")
    if reader.offset != len(data):
        raise ValueError("unexpected trailing data")
    return radius


def synthetic_poly(towers, coefficients):
    out = bytearray(basis_bytes(towers))
    for q, _ in towers:
        data = bytearray(TOWER_BYTES)
        for i, value in enumerate(coefficients):
            WORD.pack_into(data, i * GRID * WORD.size, value % q)
        out.extend(data)
    return out


def midpoint_words(intervals, scale):
    return [half_away((low + high) * scale / 2) for low, high in intervals]


def synthetic():
    q, p, qp = basis()
    out = bytearray(VERSION + basis_bytes(q) + basis_bytes(p))
    diagonals = [midpoint_words(ideal_diagonal(shift), S19 * gain()) for shift in range(4)]
    for diagonal in diagonals:
        out.extend(metadata(19, 1, N // 2, S19))
        out.extend(synthetic_poly(qp, diagonal))
    for words in (midpoint_words(denominator_intervals(), S19), IMPULSE):
        out.extend(metadata(19, 1, 4, S19))
        out.extend(synthetic_poly(q[:2], words))
        out.extend(metadata(19, 2, 4, binary64(S19**2)) * 2)
        folded = folded_words(words, diagonals)
        out.extend(synthetic_poly(q[:2], folded))
        out.extend(synthetic_poly(q[:2], [0] * DIM))
        out.extend(metadata(20, 1, 4, S20))
        out.extend(synthetic_poly(q[:1], bottom(folded)))
        out.extend(synthetic_poly(q[:1], [0] * DIM))
    return out


def mutate(data, fault):
    q, p, qp = basis()
    first = len(VERSION) + len(basis_bytes(q)) + len(basis_bytes(p))
    diagonal_bytes = 32 + len(basis_bytes(qp)) + 10 * TOWER_BYTES
    first_word = first + 32 + len(basis_bytes(qp))
    last_word = first_word + 3 * diagonal_bytes + 9 * TOWER_BYTES + (DIM - 1) * GRID * WORD.size
    changed = bytearray(data)
    if fault == "diagonal-order":
        middle = first + diagonal_bytes
        end = middle + diagonal_bytes
        changed[first:end] = data[middle:end] + data[first:middle]
        return changed
    offsets = {"layout": first + 16, "order": first + 40,
               "scale": first + 24, "early": first_word,
               "late": last_word, "off-grid": first_word + 8}
    offset = offsets[fault]
    if fault == "order":
        # Exchange two modulus/root pairs, preserving both valid pairs.
        changed[offset:offset + 32] = changed[offset + 16:offset + 32] + changed[offset:offset + 16]
    else:
        value, = WORD.unpack_from(changed, offset)
        WORD.pack_into(changed, offset, value + 1)
    return changed


def self_check():
    data = synthetic()
    radius = verify(data)
    q, _, _ = basis()
    # Independently reconstruct the fixed late scales from the ordered Q
    # drop schedule before checking the geometry and gain of the transform.
    scale = F(q[-1][0])
    for modulus, _ in reversed(q[2:]):
        scale = binary64(binary64(scale**2) / modulus)
    assert scale == S19 and binary64(binary64(scale**2) / q[1][0]) == S20
    diagonals = [midpoint_words(ideal_diagonal(i), S19 * gain()) for i in range(4)]
    result = bottom(folded_words(midpoint_words(denominator_intervals(), S19), diagonals))
    # Real extraction sees the denominator at zero; the other nonzero
    # ideal coefficient is its imaginary-embedding copy at N/2.
    for i, value in enumerate(result):
        expected = DENOMINATOR if i in (0, DIM // 2) else F(0)
        assert abs(F(centered(value, q[0][0]) * 4096, q[0][0]) - expected) < F(1, 10**10)
    assert rotate(IMPULSE, 5)[5] == IMPULSE[1] and rotate(IMPULSE, 625)[1] == -IMPULSE[1]
    assert all(x == 0 for x in folded_words(IMPULSE, diagonals)[1::2])
    drop = q[1][0]
    assert bottom([-1, 0, drop // 2, drop // 2 + 1, drop]) == [0, 0, 0, 1, 1]
    for fault in FAULTS:
        try:
            verify(mutate(data, fault))
        except ValueError:
            continue
        raise ValueError(f"accepted {fault} mutation")
    return radius


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--fault", choices=FAULTS)
    args = parser.parse_args()
    try:
        if args.self_check:
            if args.fault:
                raise ValueError("self-check already covers all faults")
            radius = self_check()
        else:
            data = sys.stdin.buffer.read(FRAME_BYTES + 1)
            if len(data) != FRAME_BYTES:
                raise ValueError("incorrect transcript size")
            radius = verify(mutate(data, args.fault) if args.fault else data)
    except ValueError as error:
        print(f"explicit StC verifier refused: {error}", file=sys.stderr)
        return 1
    print(f"explicit StC {'synthetic ' if args.self_check else ''}pass: normalized l1 <= {ceil(radius * 10**18)}e-18")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
