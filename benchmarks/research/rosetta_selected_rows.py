"""Compact, one-extraction ROSETTA sampler pilot; no ciphertext return."""

import hashlib
import math
import os
import stat
import struct
from dataclasses import dataclass
from bisect import bisect_left
from contextlib import contextmanager

from benchmarks.research.cggi_external_product_fixture import N, Q
from benchmarks.research.lwe_key_switch_rows import Geometry, Rounding, switch_extracted, switch_modulus
from benchmarks.research.lwe_packed_rows import Binding, Layout, Limits

COUNT = 256
MAX_ROWS = N * 7
RETURN_Q = 1 << 25
GEOMETRY = Geometry(N, 1305, 1 << 35, 32)
DOMAIN = b"pllm/cggi-selected-row-pilot/v1\0"
RETURN_DOMAIN = b"pllm/cggi-selected-return/v1\0"
EXTRACTION = struct.Struct(f"<{N + 1}Q")
RECORD = struct.Struct(f"<I{GEOMETRY.output_dimension + 1}Q")
LAYOUT = Layout.checked(Binding(1, b"r" * 32, b"l" * 32, GEOMETRY), Limits(1 << 32, 8192, 1 << 24))


def consumption_order(extraction):
    words = switch_modulus(EXTRACTION.unpack(extraction), Q, GEOMETRY.modulus, Rounding.PINNED_BINARY64)
    for coordinate, word in enumerate(words[:-1]):
        for position in range(7):
            word, digit = divmod(word, GEOMETRY.base)
            if digit:
                yield LAYOUT.ordinal(coordinate, position, digit)


def selected_ordinals(extraction, full=False):
    order = sorted(consumption_order(extraction))
    if len(order) < COUNT:
        raise ValueError("insufficient selected rows")
    return tuple(order if full else order[:COUNT])


@dataclass(frozen=True)
class Manifest:
    binding: bytes
    ordinals: tuple[int, ...]
    tags: tuple[bytes, ...]


def row_tag(binding, ordinal, row):
    return hashlib.sha256(DOMAIN + binding + struct.pack("<I", ordinal) + row).digest()


class ReturnOracle:
    """Independent word arithmetic from the raw client stream, before packing."""

    def __init__(self, extraction):
        self.sums = [0] * LAYOUT.width
        self.ordinals = []
        for coordinate, word in enumerate(EXTRACTION.unpack(extraction)):
            converted = math.floor(0.5 + (float(word) * (1 << 35)) / float(Q)) & ((1 << 35) - 1)
            if coordinate == N:
                self.body = converted
                break
            for position in range(7):
                digit = (converted >> (5 * position)) & 31
                if digit:
                    self.ordinals.append(217 * coordinate + 7 * (digit - 1) + position)
        self.ordinals.sort()

    def add(self, words):
        self.sums = [total + word for total, word in zip(self.sums, words, strict=True)]

    def finish(self):
        self.sums[-1] -= self.body
        return tuple((((-total % (1 << 35)) + 512) >> 10) % RETURN_Q for total in self.sums)


def stage(path, binding, extraction, records, *, corrupt=False, oracle=None):
    full = oracle is not None
    ordinals = selected_ordinals(extraction, full)
    if full and ordinals != tuple(oracle.ordinals):
        raise ValueError("independent selected set mismatch")
    fault_ordinal = tuple(consumption_order(extraction))[-1] if full else ordinals[-1]
    tags = []
    with path.open("xb") as out:
        for expected in ordinals:
            ordinal, *words = RECORD.unpack(next(records))
            if ordinal != expected:
                raise ValueError("unexpected selected row ordinal")
            row = LAYOUT.pack(tuple(words))
            # Independent wide-integer packing oracle, including padding.
            packed = 0
            for word in reversed(words):
                packed = (packed << LAYOUT.bits) | word
            if row != packed.to_bytes(LAYOUT.row_bytes, "little"):
                raise ValueError("selected row packing mismatch")
            if full:
                oracle.add(words)
            tags.append(row_tag(binding, ordinal, row))
            if corrupt and ordinal == fault_ordinal:
                row = row[:-1] + bytes([row[-1] ^ 1])
            if out.write(row) != LAYOUT.row_bytes:
                raise OSError("short selected row write")
        if next(records, None) is not None:
            raise ValueError("extra selected row")
    path.chmod(0o400)
    return Manifest(binding, ordinals, tuple(tags))


class RowMismatch(ValueError):
    def __init__(self, ordinal, verified):
        super().__init__(f"selected row {ordinal} digest mismatch after {verified} authenticated reads")
        self.ordinal = ordinal
        self.verified = verified


class CompactRows:
    geometry = GEOMETRY

    def __init__(self, backing, manifest):
        self.backing = backing
        self.manifest = manifest
        self.verified = 0

    def read(self, coordinate, position, digit):
        ordinal = LAYOUT.ordinal(coordinate, position, digit)
        index = bisect_left(self.manifest.ordinals, ordinal)
        if index == len(self.manifest.ordinals) or self.manifest.ordinals[index] != ordinal:
            raise ValueError("selected ordinal not in compact backing")
        return self.read_index(index)

    def read_index(self, index):
        ordinal = self.manifest.ordinals[index]
        row = os.pread(self.backing.fileno(), LAYOUT.row_bytes, index * LAYOUT.row_bytes)
        if len(row) != LAYOUT.row_bytes or row_tag(self.manifest.binding, ordinal, row) != self.manifest.tags[index]:
            raise RowMismatch(ordinal, self.verified)
        words = LAYOUT.unpack(row)
        self.verified += 1
        return words


@contextmanager
def open_rows(path, binding, extraction, manifest, full):
    expected = selected_ordinals(extraction, full)
    if (
        manifest.binding != binding or manifest.ordinals != expected
        or len(manifest.tags) != len(expected) or any(len(tag) != 32 for tag in manifest.tags)
    ):
        raise ValueError("selected row manifest mismatch")
    with path.open("rb", buffering=0) as backing:
        info = os.fstat(backing.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != len(expected) * LAYOUT.row_bytes:
            raise ValueError("invalid compact row backing")
        path.unlink()
        yield CompactRows(backing, manifest)


def verify(path, binding, extraction, manifest, oracle=None):
    with open_rows(path, binding, extraction, manifest, oracle is not None) as rows:
        if oracle is None:
            for index in range(COUNT):
                rows.read_index(index)
            return rows.verified
        words = switch_extracted(rows, EXTRACTION.unpack(extraction), Q, RETURN_Q, Rounding.PINNED_BINARY64)
        if rows.verified != len(manifest.ordinals) or words != oracle.finish():
            raise ValueError("selected return word or read count mismatch")
        return words
