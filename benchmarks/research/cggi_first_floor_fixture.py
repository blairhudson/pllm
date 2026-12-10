"""Generated first-floor PBS splice; fixed public keys and sparse fixture rows."""

import argparse
import hashlib
import struct
import subprocess
import tempfile
from pathlib import Path
from random import Random

from benchmarks.research import cggi_external_product_fixture as ring
from benchmarks.research.cggi_rotation_fixture import (
    COUNTS, RING_ROW, ROW_COUNT, SAMPLE, pinned, require_words, rotated,
)
from benchmarks.research.coefficient_extraction import extract_constant
from benchmarks.research.lwe_key_switch_rows import Geometry, Rounding, switch_extracted
from benchmarks.research.lwe_packed_rows import Binding, Layout, Limits, Manifest, PackedRows


N, Q = ring.N, ring.Q
DIM, GRID, MODULUS, SWITCH_Q = 1305, 2 * N, 1 << 25, 1 << 35
EPOCH, BETA = 2, 128
KEY = b"public CGGI first floor LWE key!"
ACTIVE = ((0, 1), (DIM - 1, -1))
SOURCE_KEY = dict(ring.SECRET)
ROTATION_DOMAIN = b"pllm/cggi-public-first-floor/v1\0"
PACKED_READS, LAST_ORDINAL = 13_907, 444_261
GEOMETRY = Geometry(N, DIM, SWITCH_Q, 32)
BINDING = Binding(EPOCH, b"public first-floor ring key".ljust(32), KEY, GEOMETRY)
LIMITS = Limits(2_539_393_136, 5714, 14_221_312)
LWE = struct.Struct(f"<{DIM + 1}Q")
TRANSCRIPT_BYTES = COUNTS.size + RING_ROW.size + SAMPLE.size


def ingress():
    # Only two low-word residues are nonzero; every mask lane carries high
    # bits so that a rounded q25→q12 switch cannot pass as a projection.
    mask = [GRID * (1 + (747 * index) % 8190) for index in range(DIM)]
    mask[0] += 2051
    mask[-1] += 2047
    return (*mask, (27 << 12) + 1923)


def rotation_rows():
    random = Random(431)
    for _, secret in ACTIVE:
        for branch in (1, -1):
            yield from ring.indicator_rows(int(secret == branch), random)


def reference(words):
    body = (words[-1] + BETA) % GRID
    high = MODULUS - GRID // 4
    lut = tuple((Q // MODULUS) * (high if (body - j) % GRID < N else GRID // 4) for j in range(N))
    phase = (body - sum(words[index] * secret for index, secret in ACTIVE)) % GRID
    if phase != N - 1 or pinned(words[0], MODULUS, GRID) == words[0] % GRID:
        raise AssertionError("fixture lost its phase edge or projection witness")
    shift = sum(-(words[i] % GRID) * s for i, s in ACTIVE)
    if shift != -4 or rotated(lut, shift)[0] != (Q // MODULUS) * high:
        raise AssertionError("signed wrap no longer lands on the negative LUT branch")

    acc = ((0,) * N, lut)
    rows = iter(rotation_rows())
    for index, _ in ACTIVE:
        digits = ring.paired_digits(acc, ring.euclidean_digits)
        for exponent in (-words[index] % GRID, words[index] % GRID):
            matrix = tuple(poly for _ in range(4) for poly in next(rows))
            delta = ring.schoolbook(digits, matrix)
            acc = tuple(
                tuple((a + b - c) % Q for a, b, c in zip(poly, rotated(d, exponent), d, strict=True))
                for poly, d in zip(acc, delta, strict=True)
            )
    return acc


def oracle_extract(acc):
    a, b = acc
    # Constant diagonal of a(X)*s(X): X^i*X^(N-i) contributes with a minus.
    extracted = (a[0], *((-a[N - i]) % Q for i in range(1, N)), b[0])
    require_words(extract_constant(a, b, Q), extracted, "constant diagonal")
    direct = b[0] - a[0] + sum(a[N - index] * secret for index, secret in ring.SECRET[1:])
    if (extracted[-1] - sum(extracted[i] * s for i, s in ring.SECRET) - direct) % Q:
        raise AssertionError("ring and extracted minus-phase diagonals differ")
    return extracted


def selected_rows(extracted):
    for index, word in enumerate(extracted[:-1]):
        converted = pinned(word, Q, SWITCH_Q)
        for power in range(7):
            digit = (converted >> (5 * power)) & 31
            if digit:
                yield index, power, digit


def mask_terms(index, power, digit):
    # Sparse public masks spread over all 1305 lanes, including the target
    # secret lanes. Generated tuples are real radix-32 gadget rows, not samples
    # from STD128. A zero row is never silently supplied for an absent slot.
    lane = (137 * index + 17 * power + digit) % (DIM - 2) + 1
    value = (index * 79_291 + power * 2_125_003 + digit * 537_113_017) % SWITCH_Q
    return ((0, value), (lane, value ^ 0x5AA551234), (DIM - 1, (3 * value + 19) % SWITCH_Q))


def switch_oracle(extracted, selection):
    mask = [0] * DIM
    for coordinate, power, digit in selection:
        for lane, value in mask_terms(coordinate, power, digit):
            mask[lane] -= value
    phase = pinned(extracted[-1], Q, SWITCH_Q) - sum(
        pinned(extracted[index], Q, SWITCH_Q) * secret for index, secret in ring.SECRET
    )
    body = phase + mask[0] - mask[-1]
    return tuple(pinned(word % SWITCH_Q, SWITCH_Q, MODULUS) for word in (*mask, body))


def stage_switch(path, layout, selection, corrupt):
    tags = bytearray(layout.row_count * 32)
    with path.open("xb", buffering=0) as output:
        if output.write(layout.header) != len(layout.header):
            raise OSError("short switch header write")
        output.truncate(layout.file_bytes)
        for entry in selection:
            coordinate, position, digit = entry
            # Independent serial radix-32 ordinal: every nonzero digit has
            # all seven power slots because qKS is exactly 32**7.
            ordinal = coordinate * 217 + (digit - 1) * 7 + position
            mask = [0] * DIM
            for lane, value in mask_terms(*entry):
                mask[lane] = value
            gadget = SOURCE_KEY.get(coordinate, 0) * digit * 32**position
            body = (mask[0] - mask[-1] + gadget) % SWITCH_Q
            payload = layout.pack((*mask, body))
            start = ordinal * 32
            tags[start:start + 32] = layout.tag(ordinal, payload)
            if corrupt and entry == selection[-1]:
                payload = bytes((payload[0] ^ 1,)) + payload[1:]
            output.seek(len(layout.header) + ordinal * layout.row_bytes)
            if output.write(payload) != layout.row_bytes:
                raise OSError("short switch row write")
    return Manifest(BINDING, bytes(tags))


class CheckedRows:
    geometry = GEOMETRY

    def __init__(self, rows, selection):
        self.rows = rows
        self.selection = selection
        self.reads = 0

    def read(self, coordinate, position, digit):
        entry = coordinate, position, digit
        if self.reads == len(self.selection) or entry != self.selection[self.reads]:
            raise AssertionError("unexpected packed read ordinal or order")
        row = self.rows.read(*entry)
        self.reads += 1
        return row


def checked_switch(path, extracted, selection, manifest, corrupt):
    with path.open("rb", buffering=0) as handle:
        rows = PackedRows(handle.fileno(), manifest, BINDING, LIMITS)
        path.unlink()
        checked = CheckedRows(rows, selection)
        try:
            result = switch_extracted(checked, extracted, Q, MODULUS, Rounding.PINNED_BINARY64)
        except ValueError as error:
            if not corrupt or str(error) != "row authentication mismatch" or checked.reads != len(selection) - 1:
                raise
            ordinal = Layout.checked(BINDING, LIMITS).ordinal(*selection[-1])
            raise SystemExit(f"verified late packed refusal: ordinal {ordinal}, {checked.reads} successful reads")
        finally:
            rows.retire()
    if corrupt or checked.reads != len(selection):
        raise AssertionError("packed read count or fault outcome differs")
    return result


def native_rotation(directory, binary, words, fault):
    backing = directory / "rotation.rows"
    tags = bytearray()
    with backing.open("xb", buffering=0) as output:
        for ordinal, (mask, body) in enumerate(rotation_rows()):
            row = RING_ROW.pack(*mask, *body)
            tags.extend(hashlib.sha256(ROTATION_DOMAIN + ordinal.to_bytes(8, "little") + row).digest())
            if output.write(row) != RING_ROW.size:
                raise OSError("short rotation row write")
    epoch = EPOCH + (fault == "epoch")
    modulus = GRID if fault == "modulus" else MODULUS
    request = struct.pack("<2Q32s", epoch, modulus, KEY) + LWE.pack(*words) + tags
    with tempfile.TemporaryFile(dir=directory) as frame, tempfile.TemporaryFile(dir=directory) as errors:
        frame.write(request)
        frame.seek(0)
        with subprocess.Popen(
            [binary, "--first-floor-test", backing], stdin=frame, stdout=subprocess.PIPE, stderr=errors,
        ) as child:
            assert child.stdout is not None
            transcript = child.stdout.read(TRANSCRIPT_BYTES + 1)
            if len(transcript) > TRANSCRIPT_BYTES:
                child.kill()
                raise ValueError("oversized first-floor transcript")
            status = child.wait()
        errors.seek(0)
        diagnostic = errors.read(1024)
    backing.unlink()
    if fault in ("epoch", "modulus"):
        if status != 1 or transcript or f"wrong first-floor {fault}".encode() not in diagnostic:
            raise AssertionError(f"first-floor {fault} was not refused at ingress")
        raise SystemExit(f"verified first-floor {fault} refusal: exit 1, empty native stdout")
    if status or len(transcript) != TRANSCRIPT_BYTES:
        raise ValueError(f"bad first-floor transcript: {status}, {len(transcript)} bytes: {diagnostic!r}")
    counts = COUNTS.unpack_from(transcript)
    if counts != (ROW_COUNT, ROW_COUNT * RING_ROW.size):
        raise AssertionError("first-floor rotation read count differs")
    return RING_ROW.unpack_from(transcript, COUNTS.size), SAMPLE.unpack_from(transcript, COUNTS.size + RING_ROW.size)


def run(directory, binary, fault):
    words = ingress()
    if binary is not None:
        accumulator_words, extracted = native_rotation(directory, binary, words, fault)
    acc = reference(words)
    expected = oracle_extract(acc)
    layout = Layout.checked(BINDING, LIMITS)
    selection = tuple(selected_rows(expected))
    if (
        len(selection) != PACKED_READS
        or layout.ordinal(*selection[-1]) != LAST_ORDINAL
        or not any(power == 6 for _, power, _ in selection)
    ):
        raise AssertionError("missing full-width radix-32 coverage")
    if binary is None:
        opened = switch_oracle(expected, selection)
    else:
        require_words(accumulator_words, (*acc[0], *acc[1]), "first-floor accumulator")
        require_words(extracted, expected, "first-floor extraction")
        del accumulator_words, acc
        path = directory / "switch.rows"
        corrupt = fault == "late-row"
        manifest = stage_switch(path, layout, selection, corrupt)
        opened = checked_switch(path, extracted, selection, manifest, corrupt)
        del manifest
        require_words(opened, switch_oracle(expected, selection), "first-floor switch")
    # Client-only public-fixture opening of the subtraction at q25.
    source_phase = words[-1] + BETA - words[0] + words[-2]
    result_phase = (source_phase - opened[-1] + opened[0] - opened[-2]) % MODULUS
    target = (source_phase + GRID // 4) % MODULUS
    error = (result_phase - target + MODULUS // 2) % MODULUS - MODULUS // 2
    if abs(error) > 4:
        raise AssertionError(f"unexpected first-floor subtraction phase error: {error}")
    if binary is None:
        print(f"public oracle: {len(selection)} selected rows / {len(selection) * layout.row_bytes} B")
        print(f"last packed ordinal: {layout.ordinal(*selection[-1])}; modulus: {MODULUS}")
    else:
        print("parity: 4096 accumulator, 2049 extraction, 1306 return words; rotation: 16 rows / 524288 B")
        print(f"packed: {len(selection)} rows / {len(selection) * layout.row_bytes} B")
    print(f"first subtraction: q25 phase error {error:+d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--native", type=Path)
    mode.add_argument("--reference-only", action="store_true")
    parser.add_argument("--fault", choices=("modulus", "epoch", "late-row"))
    args = parser.parse_args()
    if args.fault and args.native is None:
        parser.error("--fault requires --native")
    with tempfile.TemporaryDirectory(dir="target") as tmp:
        run(Path(tmp), args.native.resolve() if args.native else None, args.fault)


if __name__ == "__main__":
    main()
