"""Reuse an exact finer public projection in place of a nested dyadic floor."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd, prod

import numpy as np

from .shared_indexed import IndexedTableRow, IntervalIndexedLookup, _digest
from .shared_mpc import PublicQuantizedMatrix, SharedMPCError, SharedTensor, _shape


def _row_key(row: np.ndarray) -> tuple[tuple[int, ...], int]:
    words = tuple(map(int, row))
    factor = gcd(*words)
    return (tuple(word // factor for word in words) if factor else words), factor


@dataclass(frozen=True, slots=True, kw_only=True)
class _ProjectionActivationLookup(IntervalIndexedLookup):
    projection_digest: str

    def __post_init__(self) -> None:
        IntervalIndexedLookup.__post_init__(self)
        object.__setattr__(self, "fingerprint", _digest([
            "pllm.projection-activation.v1", self.fingerprint, self.projection_digest,
        ]))


@dataclass(frozen=True, slots=True)
class GateProjectionReuse:
    """Read the existing quantized up projection into the activation lookup.

    A gate projection is eligible only if a public up row represents the same
    rational linear form times an integral power of two. For positive integer
    D and signed real x, floor(floor(D*x)/D) == floor(x).
    """

    up_lanes: tuple[int, ...]
    slot: IntervalIndexedLookup
    raw_matrix: PublicQuantizedMatrix | None = None

    @classmethod
    def compile(
        cls, gate: PublicQuantizedMatrix, up: PublicQuantizedMatrix, hidden_shape: tuple[int, ...],
        *, hidden_bound: int, scale: int, prefix: str, vector: bool = False,
    ) -> GateProjectionReuse:
        shape = _shape(hidden_shape)
        if (
            not prefix or shape[-1] != gate.coefficients.shape[1]
            or gate.coefficients.shape != up.coefficients.shape
            or type(hidden_bound) is not int or hidden_bound <= 0
            or type(scale) is not int or scale < 2 or scale & (scale - 1)
            or type(vector) is not bool
        ):
            raise SharedMPCError("gate projection reuse geometry is invalid")
        # Preserve the original signed-gap and quadratic calibration contracts.
        if gate.output_bound(hidden_bound) > scale:
            raise SharedMPCError("gate projection reuse exceeds the calibrated quadratic SiLU range")
        up.scaled_bound(hidden_bound)

        candidates: dict[tuple[int, ...], list[tuple[int, int]]] = {}
        for lane, (row, multiplier) in enumerate(zip(up.coefficients, up.row_multipliers, strict=True)):
            key, factor = _row_key(row)
            candidates.setdefault(key, []).append((lane, factor * int(multiplier)))

        sources, rows, tables, raw_tables, up_tables = [], [], [], [], []
        for row, multiplier in zip(gate.coefficients, gate.row_multipliers, strict=True):
            key, factor = _row_key(row)
            denominator = factor * int(multiplier) * up.scale
            matches = []
            for lane, up_factor in candidates.get(key, ()):
                divisor, remainder = divmod(up_factor * gate.scale, denominator) if denominator else (1, 0)
                if divisor and not remainder and not divisor & (divisor - 1):
                    matches.append((divisor, lane, up_factor))
            if not matches:
                raise SharedMPCError("gate projection reuse requires a matching dyadic up row")
            # Prefer the least fine exact projection, then the lowest public lane index.
            divisor, lane, up_factor = min(matches)
            raw_bound = hidden_bound * sum(map(abs, key))
            bound = raw_bound * up_factor
            low, high = (-bound) // up.scale, bound // up.scale
            if high - low + 1 > 1024:
                raise SharedMPCError("gate projection reuse exceeds the indexed lookup domain limit")
            gates = (word // divisor for word in range(low, high + 1))
            sources.append(lane)
            rows.append(key)
            tables.append(IndexedTableRow(low, tuple(g * (g + 2 * scale) // (4 * scale) for g in gates)))
            if vector and 2 * raw_bound + 1 <= 1024:
                up_words = tuple(raw * up_factor // up.scale for raw in range(-raw_bound, raw_bound + 1))
                raw_gates = (word // divisor for word in up_words)
                raw_values = tuple(g * (g + 2 * scale) // (4 * scale) for g in raw_gates)
                raw_tables.append(IndexedTableRow(-raw_bound, raw_values))
                up_tables.append(IndexedTableRow(-raw_bound, up_words))

        raw_matrix = None
        columns = ()
        if len(raw_tables) == len(tables) and len(set(sources)) == len(sources):
            raw_matrix = PublicQuantizedMatrix.unit(np.asarray(rows, dtype=np.int64))
            tables, columns = raw_tables, (tuple(up_tables),)
        leading_rows = prod(shape[:-1])
        if all(table == tables[0] for table in tables) and all(
            all(row == column[0] for row in column) for column in columns
        ):
            # Vectorize identical rows through the existing evaluator's head axis.
            lookup_shape, tables = (leading_rows, len(tables), 1, 1), tables[:1]
            columns = tuple(column[:1] for column in columns)
        else:
            lookup_shape = (leading_rows, 1, len(tables), 1)
        projection_digest = _digest([
            shape, hidden_bound, sources,
            [(matrix.scale, matrix.coefficients.tolist(), matrix.row_multipliers.tolist()) for matrix in (gate, up)],
        ])
        slot = _ProjectionActivationLookup(
            f"{prefix}.gate_activation", lookup_shape, scale, scale, tuple(tables),
            projection_digest=projection_digest, additional_columns=columns,
        )
        return cls(tuple(sources), slot, raw_matrix)

    def gate_inputs(self, up: SharedTensor) -> SharedTensor:
        selected = np.ascontiguousarray(up.values[..., self.up_lanes]).reshape(self.slot.shape)
        return SharedTensor(up.session_id, up.tensor_id, up.party, selected, up.scale)
