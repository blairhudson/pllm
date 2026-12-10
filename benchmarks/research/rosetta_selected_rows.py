"""Compact, one-extraction ROSETTA sampler pilot; no ciphertext return."""

import hashlib
import os
import stat
import struct
from dataclasses import dataclass

from benchmarks.research.cggi_external_product_fixture import N, Q
from benchmarks.research.lwe_key_switch_rows import Geometry, Rounding, switch_modulus
from benchmarks.research.lwe_packed_rows import Binding, Layout, Limits

COUNT = 256
GEOMETRY = Geometry(N, 1305, 1 << 35, 32)
DOMAIN = b"pllm/cggi-selected-row-pilot/v1\0"
EXTRACTION = struct.Struct(f"<{N + 1}Q")
RECORD = struct.Struct(f"<I{GEOMETRY.output_dimension + 1}Q")
LAYOUT = Layout.checked(Binding(1, b"r" * 32, b"l" * 32, GEOMETRY), Limits(1 << 32, 8192, 1 << 24))


def selected_ordinals(extraction):
    words = switch_modulus(EXTRACTION.unpack(extraction), Q, GEOMETRY.modulus, Rounding.PINNED_BINARY64)
    ordinals = []
    for coordinate, word in enumerate(words[:-1]):
        coordinate_rows = []
        for position in range(7):
            word, digit = divmod(word, GEOMETRY.base)
            if digit:
                coordinate_rows.append(LAYOUT.ordinal(coordinate, position, digit))
        ordinals.extend(sorted(coordinate_rows))
        if len(ordinals) >= COUNT:
            return tuple(ordinals[:COUNT])
    raise ValueError("insufficient selected rows for pilot")


@dataclass(frozen=True)
class Manifest:
    binding: bytes
    ordinals: tuple[int, ...]
    tags: tuple[bytes, ...]


def row_tag(binding, ordinal, row):
    return hashlib.sha256(DOMAIN + binding + struct.pack("<I", ordinal) + row).digest()


def stage(path, binding, extraction, records, *, corrupt=False):
    ordinals = selected_ordinals(extraction)
    tags = []
    with path.open("xb") as out:
        for index, expected in enumerate(ordinals):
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
            tags.append(row_tag(binding, ordinal, row))
            if corrupt and index == COUNT - 1:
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


def verify(path, binding, extraction, manifest):
    if (
        manifest.binding != binding or manifest.ordinals != selected_ordinals(extraction)
        or len(manifest.tags) != COUNT or any(len(tag) != 32 for tag in manifest.tags)
    ):
        raise ValueError("selected row manifest mismatch")
    with path.open("rb", buffering=0) as backing:
        info = os.fstat(backing.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != COUNT * LAYOUT.row_bytes:
            raise ValueError("invalid compact row backing")
        path.unlink()
        for index, (ordinal, tag) in enumerate(zip(manifest.ordinals, manifest.tags, strict=True)):
            row = os.pread(backing.fileno(), LAYOUT.row_bytes, index * LAYOUT.row_bytes)
            if len(row) != LAYOUT.row_bytes or row_tag(binding, ordinal, row) != tag:
                raise RowMismatch(ordinal, index)
            LAYOUT.unpack(row)
    return COUNT
