"""Deterministic storage parity control; no secrets, noise sampling, or keygen.

Run with python -m benchmarks.research.lwe_key_switch_rows.
All row bodies and the expansion seed are public fixture data. This checks
ciphertext word arithmetic and row addressing, not encryption or security.
"""

from dataclasses import dataclass
from enum import Enum
from hashlib import shake_256
from itertools import product
from math import floor
from typing import Protocol


@dataclass(frozen=True)
class Geometry:
    input_dimension: int
    output_dimension: int
    modulus: int
    base: int

    def digit_extents(self) -> tuple[int, ...]:
        extents = []
        remaining = self.modulus - 1
        while remaining >= self.base:
            extents.append(self.base)
            remaining //= self.base
        return (*extents, remaining + 1)


class Rows(Protocol):
    geometry: Geometry

    def read(self, coordinate: int, position: int, digit: int) -> tuple[int, ...]:
        """Return one canonical row (mask words, then body), or fail."""
        ...


class Rounding(Enum):
    PINNED_BINARY64 = "pinned-binary64"
    EXACT_HALF_UP = "exact-half-up"


def switch_modulus(
    words: tuple[int, ...], source: int, target: int, rounding: Rounding,
) -> tuple[int, ...]:
    if (
        not 2 <= source < 2**64 or not 2 <= target < 2**64
        or any(type(word) is not int or not 0 <= word < source for word in words)
    ):
        raise ValueError("invalid modulus or noncanonical input")
    if rounding is Rounding.PINNED_BINARY64:
        return tuple(floor(0.5 + float(word) * float(target) / float(source)) % target for word in words)
    if rounding is Rounding.EXACT_HALF_UP:
        return tuple(((2 * word * target + source) // (2 * source)) % target for word in words)
    raise ValueError("unknown modulus-switch rounding")


def switch_extracted(
    rows: Rows, words: tuple[int, ...], source: int, target: int, rounding: Rounding,
) -> tuple[int, ...]:
    """Convert extracted mask+body through the bound row inventory."""
    if len(words) != rows.geometry.input_dimension + 1:
        raise ValueError("wrong extracted ciphertext dimension")
    intermediate = switch_modulus(words, source, rows.geometry.modulus, rounding)
    switched = switch_at_same_modulus(rows, intermediate[:-1], intermediate[-1])
    return switch_modulus(switched, rows.geometry.modulus, target, rounding)


def switch_at_same_modulus(
    rows: Rows, mask: tuple[int, ...], body: int,
) -> tuple[int, ...]:
    """Subtract one row per nonzero low-to-high digit; publish only on success."""
    geometry = rows.geometry
    modulus = geometry.modulus
    if (
        geometry.input_dimension < 1 or geometry.output_dimension < 1
        or modulus < 2 or not 2 <= geometry.base <= modulus
        or len(mask) != geometry.input_dimension
        or any(type(word) is not int or not 0 <= word < modulus for word in (*mask, body))
    ):
        raise ValueError("invalid geometry or noncanonical input")

    width = geometry.output_dimension + 1
    output = [0] * geometry.output_dimension + [body]
    extents = geometry.digit_extents()
    for coordinate, coefficient in enumerate(mask):
        for position, extent in enumerate(extents):
            coefficient, digit = divmod(coefficient, geometry.base)
            if digit == 0:
                continue
            if digit >= extent:
                raise ValueError("digit exceeds row extent")
            row = rows.read(coordinate, position, digit)
            if len(row) != width or any(
                type(word) is not int or not 0 <= word < modulus for word in row
            ):
                raise ValueError("invalid row")
            for lane, value in enumerate(row):
                output[lane] = (output[lane] - value) % modulus
    return tuple(output)


GEOMETRY = Geometry(3, 2, 32, 4)
BODY_WORDS = (
    (31, 1, 5, 0, 19, 20, 3),
    (13, 30, 18, 11, 8, 25, 2),
    (6, 4, 0, 7, 2, 31, 13),
)


def fixture_bytes(coordinate: int, position: int, digit: int) -> bytes:
    # Deliberately public and fixture-specific; this is not a runtime PRG.
    domain = b"pllm/lwe-row-parity-fixture/v1\0"
    return shake_256(domain + bytes((coordinate, position, digit))).digest(2)


class FixtureRows:
    geometry = GEOMETRY

    def __init__(self) -> None:
        packed = 0
        for row in reversed(BODY_WORDS):
            for body in reversed(row):
                packed = (packed << 5) | body
        self._bodies = packed.to_bytes(14, "little")

    def read(self, coordinate: int, position: int, digit: int) -> tuple[int, ...]:
        extents = self.geometry.digit_extents()
        if not (0 <= coordinate < 3 and 0 <= position < 3 and 0 < digit < extents[position]):
            raise ValueError("nonexistent row")
        row = coordinate * 7 + sum(extent - 1 for extent in extents[:position]) + digit - 1
        byte_offset, bit_offset = divmod(row * 5, 8)
        body = int.from_bytes(self._bodies[byte_offset:byte_offset + 2], "little")
        mask = int.from_bytes(fixture_bytes(coordinate, position, digit), "little")
        return (mask & 31, (mask >> 5) & 31, (body >> bit_offset) & 31)


def run() -> None:
    # Expanded oracle addresses digit slots directly, with independent
    # quotient extraction and reduction. The padded top digit has two slots.
    def dense_mask(coordinate: int, position: int, digit: int) -> tuple[int, int]:
        low, high = fixture_bytes(coordinate, position, digit)
        return low % 32, low // 32 + 8 * (high % 4)

    dense = tuple(
        (
            ((0, 0, 0), *(dense_mask(i, 0, d) + (bodies[d - 1],) for d in (1, 2, 3))),
            ((0, 0, 0), *(dense_mask(i, 1, d) + (bodies[d + 2],) for d in (1, 2, 3))),
            ((0, 0, 0), dense_mask(i, 2, 1) + (bodies[6],)),
        )
        for i, bodies in enumerate(BODY_WORDS)
    )
    fixture = FixtureRows()
    checked = 0
    for mask in product(range(32), repeat=3):
        body = (7 * mask[0] + mask[2]) % 32
        selected = [
            dense[i][j][(coefficient // place) % 4]
            for i, coefficient in enumerate(mask)
            for j, place in enumerate((1, 4, 16))
        ]
        expected = tuple(
            (start - sum(words[lane] for words in selected)) % 32
            for lane, start in enumerate((0, 0, body))
        )
        if switch_at_same_modulus(fixture, mask, body) != expected:
            raise AssertionError("key-switch row parity mismatch")
        checked += 1

    class IncompleteRows(FixtureRows):
        def read(self, coordinate: int, position: int, digit: int) -> tuple[int, ...]:
            return super().read(coordinate, position, digit)[:-1]

    try:
        switch_at_same_modulus(IncompleteRows(), (31, 0, 0), 0)
    except ValueError as error:
        if str(error) != "invalid row":
            raise
    else:
        raise AssertionError("incomplete row accepted")
    print(f"{checked} exact expanded/seeded word comparisons; incomplete row rejected")


if __name__ == "__main__":
    run()
