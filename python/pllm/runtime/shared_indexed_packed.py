"""Exact narrow lookup codes from stock packed point keys and daBits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .shared_compact_fss import _PackedPointShare, packed_point_key_bytes
from .shared_dpf import PointKeyDealer
from .shared_score_fusion_packed import MAX_PACKED_SCORE_BITS, _point_bodies, _score_code_share

if TYPE_CHECKING:
    from .shared_indexed import IndexedTableRow


@dataclass(frozen=True, slots=True)
class PackedIndexedRow:
    bits: int
    widths: tuple[int, ...]
    minimums: tuple[int, ...]
    flips: tuple[tuple[int, int], ...]
    last: int

    @property
    def code_bits(self) -> int:
        return sum(self.widths)

    @property
    def point_bytes(self) -> int:
        return packed_point_key_bytes(self.bits)

    @classmethod
    def compile(cls, columns: tuple[IndexedTableRow, ...]) -> PackedIndexedRow | None:
        domain = columns[0].domain
        bits = domain.bit_length() - 1
        if not 1 <= bits <= MAX_PACKED_SCORE_BITS:
            return None
        padded = tuple(column.values + (0,) * (domain - len(column.values)) for column in columns)
        minimums = tuple(min(words) for words in padded)
        widths = tuple((max(words) - low).bit_length() for words, low in zip(padded, minimums, strict=True))
        if not 1 <= sum(widths) <= 64:
            return None
        # The concatenated code represents all public output columns, including
        # exact zero padding. One point key evaluates every output coordinate.
        codes = [0] * domain
        shift = 0
        for values, low, width in zip(padded, minimums, widths, strict=True):
            if width:
                for i, word in enumerate(values):
                    codes[i] |= (word - low) << shift
                shift += width
        flips = tuple(
            (i, previous ^ current)
            for i, (previous, current) in enumerate(zip(codes, codes[1:]), start=1)
            if previous != current
        )
        return cls(bits, widths, minimums, flips, codes[-1])

    def issue(self, session: str, operation: str, points: np.ndarray) -> tuple[bytes, bytes]:
        dealer = PointKeyDealer(session)
        bodies = bytearray(), bytearray()
        for lane, point in enumerate(points.flat):
            keys = _point_bodies(dealer, f"{operation}.{lane}", int(point), self.bits)
            for body, key in zip(bodies, keys, strict=True):
                body.extend(key)
        return bytes(bodies[0]), bytes(bodies[1])

    def code_shares(self, body: bytes, party: int, opened: np.ndarray) -> np.ndarray:
        width = self.point_bytes
        words = np.fromiter((
            _score_code_share(
                _PackedPointShare("", "", party, self.bits, body[i * width:(i + 1) * width]),
                party, self.bits, int(query), self.flips, self.last,
            )
            for i, query in enumerate(opened.flat)
        ), dtype=np.uint64, count=opened.size)
        shifts = np.arange(self.code_bits, dtype=np.uint64)
        return (words[:, None] >> shifts) & np.uint64(1)

    def decode(self, converted: np.ndarray, party: int) -> np.ndarray:
        values = np.zeros((converted.shape[0], len(self.widths)), dtype=np.uint64)
        start = 0
        for column, (minimum, width) in enumerate(zip(self.minimums, self.widths, strict=True)):
            if width:
                weights = np.uint64(1) << np.arange(width, dtype=np.uint64)
                values[:, column] = np.sum(converted[:, start:start + width] * weights, axis=1, dtype=np.uint64)
                start += width
            if party == 0:
                values[:, column] += np.uint64(minimum % (1 << 64))
        return values
