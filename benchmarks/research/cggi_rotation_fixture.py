"""Public two-coordinate pinned CGGI control. See standalone adapter README."""

import argparse
import hashlib
import math
import struct
import subprocess
import tempfile
from pathlib import Path
from random import Random

from benchmarks.research import cggi_external_product_fixture as ring
from benchmarks.research.coefficient_extraction import extract_constant
from benchmarks.research.lwe_key_switch_rows import Geometry, Rounding, switch_extracted
from benchmarks.research.lwe_packed_rows import Binding, Limits, publish_rows


N, Q = ring.N, ring.Q
GRID = 2 * N
BODY = 7
STEPS = ((1, 1), (N + 3, -1))
DOMAIN = b"pllm/cggi-public-rotation/v1\0"
RING_ROW = ring.OUTPUT
SAMPLE = struct.Struct(f"<{N + 1}Q")
COUNTS = struct.Struct("<2Q")
ROW_COUNT = 16
TRANSCRIPT_BYTES = COUNTS.size + 2 * RING_ROW.size + SAMPLE.size
SWITCH_Q = 1 << 35
GEOMETRY = Geometry(N, 2, SWITCH_Q, 2)
SWITCH_ROWS = N * 35
LIMITS = Limits(112 + SWITCH_ROWS * 14, 14, SWITCH_ROWS * 32)
BINDING = Binding(1, b"public cggi ring fixture key".ljust(32), b"public cggi target key".ljust(32), GEOMETRY)
TARGET = (1, -1)
SOURCE = tuple(dict(ring.SECRET).get(index, 0) for index in range(N))


def generated_rows():
    random = Random(203)
    for _, sign in STEPS:
        for polarity in (1, -1):
            yield from ring.indicator_rows(int(sign == polarity), random)


def initial():
    # The single-product fixture gives a dense encrypted polynomial. Define
    # the public anti-periodic table by plaintext coefficient j = table(-j).
    mask, body = ring.accumulator(Random(93))
    return tuple(mask), tuple(body)


def rotated(poly, shift):
    """Independent destination-index formula for multiplication by X^shift."""
    output = []
    for index in range(N):
        winding, source = divmod(index - shift, N)
        output.append((-poly[source] if winding % 2 else poly[source]) % Q)
    return tuple(output)


def reference(start):
    accumulator = tuple(rotated(poly, BODY) for poly in start)
    rows = iter(generated_rows())
    for step, _ in STEPS:
        digits = ring.paired_digits(accumulator, ring.euclidean_digits)
        for shift in (step, -step):
            matrix = tuple(poly for _ in range(4) for poly in next(rows))
            product = ring.schoolbook(digits, matrix)
            accumulator = tuple(
                tuple((word + moved - source) % Q for word, moved, source in zip(
                    poly, rotated(delta, shift), delta, strict=True,
                ))
                for poly, delta in zip(accumulator, product, strict=True)
            )
        yield accumulator


def tag(ordinal, row):
    return hashlib.sha256(DOMAIN + ordinal.to_bytes(8, "little") + row).digest()


def stage_rows(path, corrupt):
    tags = bytearray()
    with path.open("xb", buffering=0) as output:
        for ordinal, (mask, body) in enumerate(generated_rows()):
            payload = RING_ROW.pack(*mask, *body)
            tags.extend(tag(ordinal, payload))
            if corrupt and ordinal == ROW_COUNT - 1:
                payload = bytes((payload[0] ^ 1,)) + payload[1:]
            if output.write(payload) != RING_ROW.size:
                raise OSError("short rotation row write")
    if len(tags) != 32 * ROW_COUNT or path.stat().st_size != RING_ROW.size * ROW_COUNT:
        raise AssertionError("wrong generated rotation row count")
    return bytes(tags)


def pinned(word, source, destination):
    return math.floor(0.5 + (float(word) * float(destination)) / float(source)) % destination


def key_mask(coordinate, digit):
    seed = struct.pack("<2I", coordinate, digit)
    a, b = struct.unpack("<2Q", hashlib.shake_256(b"public switch mask/v1\0" + seed).digest(16))
    return a % SWITCH_Q, b % SWITCH_Q


def row_error(coordinate, digit):
    return (coordinate + digit) % 3 - 1


def switch_rows():
    for coordinate, secret in enumerate(SOURCE):
        for digit in range(35):
            a, b = key_mask(coordinate, digit)
            yield a, b, (a - b + secret * (1 << digit) + row_error(coordinate, digit)) % SWITCH_Q


class CountedRows:
    geometry = GEOMETRY

    def __init__(self, rows):
        self.rows = rows
        self.reads = 0

    def read(self, coordinate, position, digit):
        row = self.rows.read(coordinate, position, digit)
        self.reads += 1
        return row


def require_words(actual, expected, label):
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        if got != want:
            raise AssertionError(f"{label}: coefficient {index} differs")


def extract_checked(accumulator, extracted):
    mask, body = accumulator
    expected = (mask[0], *(-mask[N - i] % Q for i in range(1, N)), body[0])
    require_words(extracted, expected, "extraction diagonal")
    require_words(extracted, extract_constant(mask, body, Q), "shared extraction")
    diagonal = body[0] - mask[0] * SOURCE[0]
    diagonal += sum(mask[N - index] * weight for index, weight in ring.SECRET[1:])
    if (extracted[-1] - sum(extracted[index] * weight for index, weight in ring.SECRET) - diagonal) % Q:
        raise AssertionError("ring and LWE minus-phase equations differ")


def switch_checked(extracted, directory):
    converted = tuple(pinned(word, Q, SWITCH_Q) for word in extracted)
    a_sum, b_sum, error_sum, selects = 0, 0, 0, 0
    for coordinate, word in enumerate(converted[:-1]):
        for power in range(35):
            if word & (1 << power):
                a, b = key_mask(coordinate, power)
                a_sum += a
                b_sum += b
                error_sum += row_error(coordinate, power)
                selects += 1
    # Independent word oracle: derive the body from the phase relation, not
    # from decoded packed rows or the switch evaluator's subtraction loop.
    phase = converted[-1] - sum(a * s for a, s in zip(converted[:-1], SOURCE, strict=True)) - error_sum
    expected = tuple(pinned(word % SWITCH_Q, SWITCH_Q, GRID) for word in (
        -a_sum, -b_sum, phase - a_sum + b_sum,
    ))
    with publish_rows(directory, BINDING, LIMITS, switch_rows()) as rows:
        counted = CountedRows(rows)
        actual = switch_extracted(counted, extracted, Q, GRID, Rounding.PINNED_BINARY64)
    if counted.reads != selects or not 0 < selects <= SWITCH_ROWS:
        raise AssertionError("packed switch row-read count mismatch")
    require_words(actual, expected, "switch")
    # One terminal opening, after exact coefficient, extraction and switch checks.
    opened = (actual[-1] - sum(a * s for a, s in zip(actual[:-1], TARGET, strict=True))) % GRID
    if opened != (expected[2] - expected[0] + expected[1]) % GRID:
        raise AssertionError("terminal minus-phase mismatch")
    return selects


def run(directory, binary, corrupt):
    start = initial()
    row_path = directory / "rotation.rows"
    tags = stage_rows(row_path, corrupt)
    if binary is None:
        # Lightweight fixture validation; this arm never claims NTT parity.
        for step, accumulator in enumerate(reference(start), start=1):
            if step == len(STEPS):
                extracted = extract_constant(*accumulator, Q)
        extract_checked(accumulator, extracted)
        reads = switch_checked(extracted, directory)
        print(f"Python reference and packed switch passed; {reads} selected rows, {reads * 14} B")
        return

    request = directory / "request"
    request.write_bytes(RING_ROW.pack(*start[0], *start[1]) + tags)
    with request.open("rb") as data, tempfile.TemporaryFile(dir=directory) as errors:
        with subprocess.Popen(
            [binary, "--rotation-test", row_path], stdin=data, stdout=subprocess.PIPE, stderr=errors,
        ) as native:
            assert native.stdout is not None
            transcript = native.stdout.read(TRANSCRIPT_BYTES + 1)
            if len(transcript) > TRANSCRIPT_BYTES:
                native.kill()
                raise ValueError("oversized native transcript")
            status = native.wait()
        errors.seek(0)
        diagnostic = errors.read(1024)
    if corrupt:
        if status != 1 or transcript or b"rotation row 15 digest mismatch" not in diagnostic:
            raise AssertionError("late second-coordinate row fault published output or wrong exit")
        raise SystemExit("verified late rotation-row refusal: exit 1, empty native stdout")
    if status or len(transcript) != TRANSCRIPT_BYTES:
        raise ValueError(f"incomplete native transcript: exit {status}, {len(transcript)} bytes: {diagnostic!r}")
    counts = COUNTS.unpack_from(transcript)
    if counts != (ROW_COUNT, ROW_COUNT * RING_ROW.size):
        raise AssertionError("native rotation row-read count mismatch")
    offset = COUNTS.size
    for step, accumulator in enumerate(reference(start), start=1):
        require_words(RING_ROW.unpack_from(transcript, offset), (*accumulator[0], *accumulator[1]), f"step {step}")
        offset += RING_ROW.size
    extracted = SAMPLE.unpack_from(transcript, offset)
    extract_checked(accumulator, extracted)
    del transcript
    reads = switch_checked(extracted, directory)
    print(f"8192 rotation coefficients, 2049 extracted words, 3 switched words, one terminal minus-phase")
    print(f"rotation: {counts[0]} rows / {counts[1]} B; switch: {reads} rows / {reads * 14} B")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--native", type=Path)
    mode.add_argument("--reference-only", action="store_true")
    parser.add_argument("--corrupt-late-row", action="store_true")
    args = parser.parse_args()
    if args.corrupt_late_row and args.native is None:
        parser.error("--corrupt-late-row requires --native")
    with tempfile.TemporaryDirectory(dir="target") as tmp:
        run(Path(tmp), args.native.resolve() if args.native else None, args.corrupt_late_row)


if __name__ == "__main__":
    main()
