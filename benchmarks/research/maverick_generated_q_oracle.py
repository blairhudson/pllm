"""Exact clear oracle for a generated 256×256, eight-position BF16 Q.

Run with ``python -B -m benchmarks.research.maverick_generated_q_oracle``.
The input words represent a generated activation at the first-norm output
edge. This checks projection arithmetic only; it executes neither RMSNorm
nor the native source, receipt or release path.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json

from .maverick_numeric_encoding_oracle import (
    BABYBEAR, centered_reply, decode_bf16, q8_i64, round_bf16_bits,
)

SIDE = 256
TILE = 64
POSITIONS = 8
CENTERED_LIMIT = BABYBEAR // 2
Q16_SCALE = 1 << 16


def generated_weights_bf16() -> tuple[tuple[int, ...], ...]:
    """Row-major BF16 words for a bias-free projection."""
    eight = 0x4100
    # Rows 0 and 1 cross the full-row lift limit with position 0 or 7.
    rows = [(eight,) * SIDE, (0xC100,) * SIDE]
    # Rows 2–7 straddle the BF16 midpoints 257 and 259 by one Q16 unit.
    # The midpoint itself is entirely in the first column tile.
    for adjustment in (0x3E00, 0x3EC0):  # 1/8 or 3/8, multiplied by 8
        for nudge in (0xBB80, 0, 0x3B80):  # -1, 0, 1 in Q8
            rows.append((eight,) * 4 + (adjustment,) + (0,) * (SIDE - 6) + (nudge,))
    pattern = (0x4100, 0xC0E0, 0x3F80, 0xBF40, 0x3E80, 0, 0x3B00, 0x3BC0)
    rows.extend(
        tuple(pattern[(row * 11 + column * 5 + column // TILE) % len(pattern)]
              for column in range(SIDE))
        for row in range(len(rows), SIDE)
    )
    return tuple(rows)


def generated_activations_bf16() -> tuple[tuple[int, ...], ...]:
    """Position-major BF16 words, including signed witnesses."""
    pattern = (0x4100, 0xC100, 0x3F80, 0xBF80, 0x3F00, 0xBF00, 0x4000)
    positions = [(0x4100,) * SIDE]
    for position in range(1, POSITIONS - 1):
        sign = 0x8000 if position % 2 == 0 else 0
        middle = tuple(pattern[(column + position * 3) % len(pattern)]
                       for column in range(5, SIDE - 1))
        positions.append((0x4100 | sign,) * 5 + middle + (0x3B80 | sign,))
    positions.append((0xC100,) * SIDE)
    return tuple(positions)


@dataclass(frozen=True)
class ProjectionOracle:
    dots_q16: tuple[tuple[int, ...], ...]
    bf16_words: tuple[tuple[int, ...], ...]
    max_tile_bound: int
    whole_row_wraps: int
    tile_rounding_mismatches: int

    def bf16_sha256(self) -> str:
        return sha256(b"".join(
            word.to_bytes(2, "little") for position in self.bf16_words for word in position
        )).hexdigest()


def generated_q_oracle() -> ProjectionOracle:
    def q8(words: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(q8_i64(decode_bf16(word).value) for word in words)

    weights = tuple(map(q8, generated_weights_bf16()))
    inputs = tuple(map(q8, generated_activations_bf16()))
    dots_q16, outputs = [], []
    max_bound = wraps = premature_rounding = 0
    for activation in inputs:
        dots, bits = [], []
        for row in weights:
            # Independent dense integer oracle. Check the lift/reduce path
            # against it before comparing any rounded output.
            dense = sum(weight * value for weight, value in zip(row, activation, strict=True))
            lifted = []
            for column in range(0, SIDE, TILE):
                terms = tuple(weight * value for weight, value in zip(
                    row[column:column + TILE], activation[column:column + TILE], strict=True
                ))
                bound = sum(map(abs, terms))
                if bound > CENTERED_LIMIT:
                    raise ValueError("generated row/position tile exceeds the signed lift bound")
                max_bound = max(max_bound, bound)
                lifted.append(centered_reply(sum(terms) % BABYBEAR))
            total = sum(lifted)
            if total != dense:
                raise ValueError("tile lifts did not reproduce the dense integer dot")
            rounded = round_bf16_bits(Fraction(total, Q16_SCALE))
            early = sum(
                decode_bf16(round_bf16_bits(Fraction(partial, Q16_SCALE))).value
                for partial in lifted
            )
            premature_rounding += round_bf16_bits(early) != rounded
            wraps += abs(dense) > CENTERED_LIMIT
            dots.append(total)
            bits.append(rounded)
        dots_q16.append(tuple(dots))
        outputs.append(tuple(bits))
    return ProjectionOracle(tuple(dots_q16), tuple(outputs), max_bound, wraps, premature_rounding)


def main() -> None:
    result = generated_q_oracle()
    print(json.dumps({
        "rows": SIDE,
        "columns": SIDE,
        "positions": POSITIONS,
        "geometry_tiles": (SIDE // TILE) ** 2,
        "row_position_tile_dots": POSITIONS * SIDE * (SIDE // TILE),
        "output_words": POSITIONS * SIDE,
        "max_tile_abs_product_sum_q16": result.max_tile_bound,
        "whole_row_wraps": result.whole_row_wraps,
        "tile_rounding_mismatches": result.tile_rounding_mismatches,
        "bf16_le_position_major_sha256": result.bf16_sha256(),
    }, indent=2))


if __name__ == "__main__":
    main()
