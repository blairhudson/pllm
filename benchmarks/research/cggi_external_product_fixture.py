"""Public pinned-size CGGI external-product fixture; no security claim.

Run with no arguments for Python NTT versus signed schoolbook parity.
For a future native adapter, --emit-input writes 163,840 bytes: ten
canonical polynomials as little-endian u64 words, (mask, body) followed
by four (mask, body) rows in ascending gadget power, mask row first.
--check-output PATH checks a 32,768-byte (mask, body) result in the same
encoding. The adapter only needs exact bounded frame reads, excess-H
digits, and the existing NTT and pointwise arithmetic. It publishes
only after both inverse transforms succeed. Fixture generation, the
independent oracle and the terminal opening stay here.
"""

import argparse
import struct
import sys
from pathlib import Path
from random import Random

from benchmarks.research.coefficient_extraction import extract_constant


N = 2048
Q = 18014398509404161
G = 1 << 18
HALF = G // 2
ROOT = 1825344359057201
INPUT = struct.Struct(f"<{10 * N}Q")
OUTPUT = struct.Struct(f"<{2 * N}Q")
SECRET = ((0, 1), (1, -1), (173, 1), (N - 1, -1))
ERRORS = (((0, -2), (N - 1, 1)), ((17, 3),), ((1, -1),), ((N // 2, 2), (N - 1, -3)))
EDGE_WORDS = (0, HALF - 1, HALF, Q - HALF, Q - HALF - 1, Q // 2 - 1, Q // 2, Q // 2 + 1, Q - 1)


def sparse_product(poly, terms):
    result = [0] * N
    for shift, weight in terms:
        for index, word in enumerate(poly):
            position = index + shift
            if position < N:
                result[position] += weight * word
            else:
                result[position - N] -= weight * word
    return result


def accumulator(random):
    mask = list(EDGE_WORDS) + [random.randrange(Q) for _ in range(N - len(EDGE_WORDS))]
    masked = sparse_product(mask, SECRET)
    plaintext = [random.randrange(Q) for _ in range(N)]
    for index, edge in enumerate(reversed(EDGE_WORDS)):
        plaintext[index] = (edge - masked[index]) % Q
    body = [(x + y) % Q for x, y in zip(masked, plaintext, strict=True)]
    return mask, body


def polynomials():
    random = Random(93)
    mask, body = accumulator(random)
    rows = [poly for row in indicator_rows(1, random) for poly in row]
    return (mask, body, *rows)


def indicator_rows(bit, random):
    for index, error in enumerate(ERRORS):
        row_mask = [random.randrange(Q) for _ in range(N)]
        row_body = [value % Q for value in sparse_product(row_mask, SECRET)]
        for at, value in error:
            row_body[at] = (row_body[at] + value) % Q
        # Gadget enters the designated component only.
        component = (row_mask, row_body)[index % 2]
        component[0] = (component[0] + bit * G ** (1 + index // 2)) % Q
        yield row_mask, row_body


def biased_digits(poly):
    bias = HALF * (1 + G + G * G)
    middle, high = [], []
    for word in poly:
        shifted = word + bias - (Q if word >= Q // 2 else 0)
        middle.append(((shifted >> 18) & (G - 1)) - HALF)
        high.append((shifted >> 36) - HALF)
    return middle, high


def euclidean_digits(poly):
    middle, high = [], []
    for word in poly:
        signed = word if word < Q // 2 else word - Q
        quotient, low = divmod(signed + HALF, G)
        top, digit = divmod(quotient + HALF, G)
        digit -= HALF
        if signed != low - HALF + G * digit + G * G * top:
            raise AssertionError("signed digits failed to reconstruct source")
        middle.append(digit)
        high.append(top)
    return middle, high


def paired_digits(polys, decompose):
    a_mid, a_high = decompose(polys[0])
    b_mid, b_high = decompose(polys[1])
    return a_mid, b_mid, a_high, b_high


def schoolbook(digits, rows):
    """Independent output diagonals; four rows of N terms stay below 2^84."""
    result = []
    for lane in range(2):
        output = [0] * N
        for digit, row in zip(digits, rows[lane::2], strict=True):
            # The diagonal splits into powers k and k+N; the latter wraps with sign −.
            for k in range(N):
                output[k] += sum(digit[j] * row[k - j] for j in range(k + 1))
                output[k] -= sum(digit[j] * row[N + k - j] for j in range(k + 1, N))
        result.append(tuple(word % Q for word in output))
    return tuple(result)


def powers(root, count, first=1):
    values = [first]
    for _ in range(1, count):
        values.append(values[-1] * root % Q)
    return tuple(values)


def stage_twiddles(root):
    stages = []
    width = 2
    while width <= N:
        stages.append(powers(pow(root, 2 * N // width, Q), width // 2))
        width *= 2
    return tuple(stages)


_INDEX_BITS = N.bit_length() - 1
BIT_REVERSAL = tuple(int(f"{index:0{_INDEX_BITS}b}"[::-1], 2) for index in range(N))
INVERSE_ROOT = pow(ROOT, -1, Q)
_FORWARD_TWIST = powers(ROOT, N)
FORWARD_TWIST_REVERSED = tuple(_FORWARD_TWIST[index] for index in BIT_REVERSAL)
INVERSE_TWIST = powers(INVERSE_ROOT, N, pow(N, -1, Q))
FORWARD_TWIDDLES = stage_twiddles(ROOT)
INVERSE_TWIDDLES = stage_twiddles(INVERSE_ROOT)


def transform(poly, *, inverse=False):
    """Local NTT comparator, using cyclic butterflies plus the negacyclic twist."""
    q = Q
    if inverse:
        output = [poly[index] % q for index in BIT_REVERSAL]
        stages = INVERSE_TWIDDLES
    else:
        output = [poly[index] * twist % q for index, twist in zip(BIT_REVERSAL, FORWARD_TWIST_REVERSED)]
        stages = FORWARD_TWIDDLES
    for twiddles in stages:
        half_width = len(twiddles)
        for start in range(0, N, 2 * half_width):
            for left, twiddle in enumerate(twiddles, start):
                right = left + half_width
                a, b = output[left], output[right] * twiddle % q
                summed, difference = a + b, a - b
                output[left] = summed - q if summed >= q else summed
                output[right] = difference + q if difference < 0 else difference
    if inverse:
        return tuple(value * twist % q for value, twist in zip(output, INVERSE_TWIST))
    return tuple(output)


def ntt_product(digits, rows):
    return ntt_product_from_spectra(map(transform, digits), rows)


def ntt_product_from_spectra(spectra, rows):
    sums = [[0] * N, [0] * N]
    for index, spectrum in enumerate(spectra):
        for lane, total in enumerate(sums):
            key = transform(rows[2 * index + lane])
            for k, (d, r) in enumerate(zip(spectrum, key, strict=True)):
                total[k] = (total[k] + d * r) % Q
    return tuple(transform(total, inverse=True) for total in sums)


def check_terminal(actual, digits):
    """One constant-word opening against a direct phase diagonal and noise sum."""
    mask, body = actual
    words = extract_constant(mask, body, Q)
    phase = (words[-1] - sum(words[index] * value for index, value in SECRET)) % Q
    diagonal = body[0] - mask[0] * SECRET[0][1]
    diagonal += sum(mask[N - index] * value for index, value in SECRET[1:])
    a_mid, b_mid, a_high, b_high = digits
    high_mask = [G * m + G * G * h for m, h in zip(a_mid, a_high, strict=True)]
    # Approximate product uses only the two retained powers of each component.
    expected = G * b_mid[0] + G * G * b_high[0] - sparse_product(high_mask, SECRET)[0]
    expected += sum(sparse_product(digit, error)[0] for digit, error in zip(digits, ERRORS, strict=True))
    if phase != diagonal % Q or phase != expected % Q:
        raise AssertionError("constant minus-phase mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--emit-input", action="store_true")
    operation.add_argument("--check-output", type=Path)
    args = parser.parse_args()
    polys = polynomials()
    if args.emit_input:
        sys.stdout.buffer.write(INPUT.pack(*(word for poly in polys for word in poly)))
        return

    digits = paired_digits(polys, euclidean_digits)
    if paired_digits(polys, biased_digits) != digits:
        raise AssertionError("signed decomposition mismatch")
    for edge, mid, top in (
        (HALF - 1, 0, 0), (HALF, 1, 0), (Q - HALF, 0, 0),
        (Q - HALF - 1, -1, 0), (Q // 2 - 1, 0, HALF), (Q // 2, 0, -HALF),
    ):
        at = EDGE_WORDS.index(edge)
        if (digits[0][at], digits[2][at]) != (mid, top):
            raise AssertionError(f"boundary digit mismatch at {edge}")
    if args.check_output is None:
        if pow(ROOT, N, Q) != Q - 1:
            raise AssertionError("invalid NTT root")
        actual = ntt_product(paired_digits(polys, biased_digits), polys[2:])
    else:
        with args.check_output.open("rb") as result:
            data = result.read(OUTPUT.size + 1)
        if len(data) != OUTPUT.size:
            raise ValueError(f"expected exactly {OUTPUT.size} result bytes")
        words = OUTPUT.unpack(data)
        if any(word >= Q for word in words):
            raise ValueError("noncanonical result coefficient")
        actual = words[:N], words[N:]
    expected = schoolbook(digits, polys[2:])
    for lane, (candidate, oracle) in enumerate(zip(actual, expected, strict=True)):
        for index, (got, want) in enumerate(zip(candidate, oracle, strict=True)):
            if got != want:
                raise AssertionError(f"coefficient mismatch at lane {lane}, index {index}: {got} != {want}")
    check_terminal(actual, digits)
    print(f"CGGI public fixture: {INPUT.size} input bytes; four rows; "
          f"{2 * N} exact coefficients matched; one terminal minus-phase matched")


if __name__ == "__main__":
    main()
