"""Research-only immutable expanded LWE rows; never generates key material."""

import fcntl
import os
import stat
import struct
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from typing import BinaryIO

from benchmarks.research.lwe_key_switch_rows import Geometry

_HEADER = struct.Struct("<8sQ32s32sQQQQ")
_MAGIC = b"PLLMKSR1"
_TAG_BYTES = 32
_END = object()


@dataclass(frozen=True)
class Binding:
    epoch: int
    source_id: bytes
    target_id: bytes
    geometry: Geometry


@dataclass(frozen=True)
class Limits:
    file_bytes: int
    row_bytes: int
    tag_bytes: int


@dataclass(frozen=True)
class Manifest:
    """Trusted-channel input, independent of the backing file."""

    binding: Binding
    tags: bytes


@dataclass(frozen=True)
class Layout:
    header: bytes
    width: int
    modulus: int
    bits: int
    row_bytes: int
    extents: tuple[int, ...]
    rows_per_coordinate: int
    row_count: int
    file_bytes: int

    @classmethod
    def checked(cls, binding: Binding, limits: Limits) -> "Layout":
        geometry = binding.geometry
        unsigned = (
            binding.epoch, geometry.input_dimension, geometry.output_dimension,
            geometry.modulus, geometry.base,
        )
        if (
            any(type(value) is not int or not 1 <= value < 2**64 for value in unsigned)
            or not 2 <= geometry.base <= geometry.modulus
            or any(type(key) is not bytes or len(key) != 32
                   for key in (binding.source_id, binding.target_id))
            or binding.source_id == binding.target_id
        ):
            raise ValueError("invalid row backing descriptor")
        extents = geometry.digit_extents()
        rows_per_coordinate = sum(extent - 1 for extent in extents)
        row_count = geometry.input_dimension * rows_per_coordinate
        bits = (geometry.modulus - 1).bit_length()
        width = geometry.output_dimension + 1
        row_bytes = (width * bits + 7) // 8
        file_bytes = _HEADER.size + row_bytes * row_count
        if (
            row_bytes > limits.row_bytes or row_count * _TAG_BYTES > limits.tag_bytes
            or file_bytes > min(limits.file_bytes, (1 << 63) - 1)
        ):
            raise ValueError("row backing exceeds limits")
        header = _HEADER.pack(
            _MAGIC, binding.epoch, binding.source_id, binding.target_id,
            geometry.input_dimension, geometry.output_dimension, geometry.modulus, geometry.base,
        )
        return cls(
            header, width, geometry.modulus, bits, row_bytes, extents,
            rows_per_coordinate, row_count, file_bytes,
        )

    def ordinal(self, coordinate: int, position: int, digit: int) -> int:
        if (
            not 0 <= coordinate < self.row_count // self.rows_per_coordinate
            or not 0 <= position < len(self.extents)
            or not 0 < digit < self.extents[position]
        ):
            raise ValueError("nonexistent row")
        # Match pinned serial generation: all lower positions for each digit,
        # plus one top position for digits below the reduced top extent.
        preceding_digits = digit - 1
        offset = preceding_digits * (len(self.extents) - 1)
        offset += min(preceding_digits, self.extents[-1] - 1)
        return coordinate * self.rows_per_coordinate + offset + position

    def pack(self, words: tuple[int, ...]) -> bytes:
        if len(words) != self.width or any(
            type(word) is not int or not 0 <= word < self.modulus for word in words
        ):
            raise ValueError("noncanonical row")
        # At most one byte of carry at each lane boundary.
        encoded = bytearray(self.row_bytes)
        for lane, word in enumerate(words):
            start, shift = divmod(lane * self.bits, 8)
            stop = start + (self.bits + shift + 7) // 8
            encoded[start] |= (word << shift) & 255
            encoded[start + 1:stop] = ((word << shift) >> 8).to_bytes(stop - start - 1, "little")
        return bytes(encoded)

    def unpack(self, encoded: bytes) -> tuple[int, ...]:
        if int.from_bytes(encoded[-1:], "little") >> ((self.width * self.bits - 1) % 8 + 1):
            raise ValueError("noncanonical row padding")
        words = []
        for lane in range(self.width):
            start, shift = divmod(lane * self.bits, 8)
            stop = start + (self.bits + shift + 7) // 8
            word = (int.from_bytes(encoded[start:stop], "little") >> shift) & ((1 << self.bits) - 1)
            if word >= self.modulus:
                raise ValueError("noncanonical row")
            words.append(word)
        return tuple(words)

    def tag(self, ordinal: int, encoded: bytes) -> bytes:
        digest = sha256(self.header)
        digest.update(ordinal.to_bytes(8, "little"))
        digest.update(encoded)
        return digest.digest()


def write_rows(
    output: BinaryIO, binding: Binding, limits: Limits, rows: Iterable[tuple[int, ...]],
) -> Manifest:
    """Write to a fresh, unpublished file in coordinate/digit/position order."""
    layout = Layout.checked(binding, limits)
    tags = bytearray(layout.row_count * _TAG_BYTES)
    if output.write(layout.header) != _HEADER.size:
        raise OSError("short row backing write")
    source = iter(rows)
    for ordinal in range(layout.row_count):
        row = next(source, None)
        if row is None:
            raise ValueError("missing row during generation")
        encoded = layout.pack(row)
        if output.write(encoded) != layout.row_bytes:
            raise OSError("short row backing write")
        start = ordinal * _TAG_BYTES
        tags[start:start + _TAG_BYTES] = layout.tag(ordinal, encoded)
    if next(source, _END) is not _END:
        raise ValueError("extra row during generation")
    output.flush()
    return Manifest(binding, bytes(tags))


class PackedRows:
    """Borrow a read-only file handle for the duration of an evaluation."""

    def __init__(self, fd: int, manifest: Manifest, expected: Binding, limits: Limits) -> None:
        layout = Layout.checked(expected, limits)
        if (
            manifest.binding != expected
            or type(manifest.tags) is not bytes or len(manifest.tags) != layout.row_count * _TAG_BYTES
        ):
            raise ValueError("row manifest binding mismatch")
        info = os.fstat(fd)
        if (
            fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY
            or not stat.S_ISREG(info.st_mode) or info.st_size != layout.file_bytes
            or os.pread(fd, _HEADER.size, 0) != layout.header
        ):
            raise ValueError("invalid row backing file")
        self._fd: int | None = fd
        self._layout = layout
        self._tags = manifest.tags
        self.geometry = expected.geometry

    def read(self, coordinate: int, position: int, digit: int) -> tuple[int, ...]:
        if self._fd is None:
            raise ValueError("row backing retired")
        layout = self._layout
        ordinal = layout.ordinal(coordinate, position, digit)
        encoded = os.pread(self._fd, layout.row_bytes, _HEADER.size + ordinal * layout.row_bytes)
        if len(encoded) != layout.row_bytes:
            raise ValueError("short row read")
        start = ordinal * _TAG_BYTES
        if not compare_digest(layout.tag(ordinal, encoded), self._tags[start:start + _TAG_BYTES]):
            raise ValueError("row authentication mismatch")
        return layout.unpack(encoded)

    def retire(self) -> None:
        self._fd = None
        self._tags = b""


@contextmanager
def publish_rows(
    directory: Path, binding: Binding, limits: Limits, rows: Iterable[tuple[int, ...]],
) -> Iterator[PackedRows]:
    """Single-process experiment: close writer, pin read handle, unlink path."""
    Layout.checked(binding, limits)
    with tempfile.TemporaryDirectory(dir=directory) as stage:
        path = Path(stage) / "rows"
        with path.open("xb", buffering=0) as output:
            manifest = write_rows(output, binding, limits, rows)
        with path.open("rb", buffering=0) as input_file:
            backing = PackedRows(input_file.fileno(), manifest, binding, limits)
            path.unlink()
            try:
                yield backing
            finally:
                backing.retire()
