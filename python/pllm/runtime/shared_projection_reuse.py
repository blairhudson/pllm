"""Reuse public MLP projections for exact signed activation and product lookups."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from math import gcd, prod

import numpy as np

from .shared_indexed import IndexedTableRow, IntervalIndexedLookup, _digest
from .shared_mpc import PublicQuantizedMatrix, SharedMPCError, SharedTensor, _shape


def _row_key(row: np.ndarray) -> tuple[tuple[int, ...], int]:
    words = tuple(map(int, row))
    factor = gcd(*words)
    return (tuple(word // factor for word in words) if factor else words), factor


class _ProjectionReuseIneligible(SharedMPCError):
    """Public rows cannot use the existing bounded activation lookup."""


@dataclass(frozen=True, slots=True, kw_only=True)
class _ProjectionLookup(IntervalIndexedLookup):
    projection_digest: str

    def __post_init__(self) -> None:
        IntervalIndexedLookup.__post_init__(self)
        object.__setattr__(self, "fingerprint", _digest([
            "pllm.projection-activation.v1", self.fingerprint, self.projection_digest,
        ]))


def _lookup_layout(
    shape: tuple[int, ...], tables: tuple[IndexedTableRow, ...],
    columns: tuple[tuple[IndexedTableRow, ...], ...] = (),
) -> tuple[tuple[int, int, int, int], tuple[IndexedTableRow, ...], tuple[tuple[IndexedTableRow, ...], ...]]:
    leading_rows = prod(shape[:-1])
    if all(table == tables[0] for table in tables) and all(
        all(row == column[0] for row in column) for column in columns
    ):
        # Vectorize identical rows through the existing evaluator's head axis.
        return (leading_rows, len(tables), 1, 1), tables[:1], tuple(column[:1] for column in columns)
    return (leading_rows, 1, len(tables), 1), tables, columns


def _check_projection_bounds(
    gate: PublicQuantizedMatrix, up: PublicQuantizedMatrix, shape: tuple[int, ...],
    hidden_bound: int, scale: int, prefix: str,
) -> tuple[int, int]:
    if (
        not prefix or shape[-1] != gate.coefficients.shape[1]
        or gate.coefficients.shape != up.coefficients.shape
        or type(hidden_bound) is not int or hidden_bound <= 0
        or type(scale) is not int or scale < 2 or scale & (scale - 1)
    ):
        raise SharedMPCError("gate projection reuse geometry is invalid")
    gate_bound = gate.output_bound(hidden_bound)
    if gate_bound > scale:
        raise SharedMPCError("gate projection reuse exceeds the calibrated quadratic SiLU range")
    return gate_bound, up.output_bound(hidden_bound)


def _matrix_identity(matrix: PublicQuantizedMatrix) -> tuple[int, list, list]:
    return matrix.scale, matrix.coefficients.tolist(), matrix.row_multipliers.tolist()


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
    fused_product: bool = False

    @classmethod
    def compile(
        cls, gate: PublicQuantizedMatrix, up: PublicQuantizedMatrix, hidden_shape: tuple[int, ...],
        *, hidden_bound: int, scale: int, prefix: str, vector: bool = False,
    ) -> GateProjectionReuse:
        shape = _shape(hidden_shape)
        if type(vector) is not bool:
            raise SharedMPCError("gate projection reuse geometry is invalid")
        _check_projection_bounds(gate, up, shape, hidden_bound, scale, prefix)

        candidates: dict[tuple[int, ...], list[tuple[int, int]]] = {}
        for lane, (row, multiplier) in enumerate(zip(up.coefficients, up.row_multipliers, strict=True)):
            key, factor = _row_key(row)
            candidates.setdefault(key, []).append((lane, factor * int(multiplier)))

        sources, rows, domains = [], [], []
        for row, multiplier in zip(gate.coefficients, gate.row_multipliers, strict=True):
            key, factor = _row_key(row)
            denominator = factor * int(multiplier) * up.scale
            matches = []
            for lane, up_factor in candidates.get(key, ()):
                divisor, remainder = divmod(up_factor * gate.scale, denominator) if denominator else (1, 0)
                if divisor and not remainder and not divisor & (divisor - 1):
                    matches.append((divisor, lane, up_factor))
            if not matches:
                raise _ProjectionReuseIneligible("gate projection reuse requires a matching dyadic up row")
            # Prefer the least fine exact projection, then the lowest public lane index.
            divisor, lane, up_factor = min(matches)
            raw_bound = hidden_bound * sum(map(abs, key))
            bound = raw_bound * up_factor
            low, high = (-bound) // up.scale, bound // up.scale
            if high - low + 1 > 1024:
                raise _ProjectionReuseIneligible("gate projection reuse exceeds the indexed lookup domain limit")
            sources.append(lane)
            rows.append(key)
            domains.append((raw_bound, up_factor, divisor))

        use_raw = (vector and len(set(sources)) == len(sources)
                   and all(2 * bound + 1 <= 1024 for bound, _, _ in domains))
        raw_matrix = PublicQuantizedMatrix.unit(np.asarray(rows, dtype=np.int64)) if use_raw else None

        # Only public functions repeat. Each lane keeps its own projection and mask.
        @cache
        def table_rows(raw_bound: int, up_factor: int, divisor: int) -> tuple[IndexedTableRow, ...]:
            if use_raw:
                low = -raw_bound
                words = tuple(raw * up_factor // up.scale for raw in range(low, raw_bound + 1))
                extra = (IndexedTableRow(low, words),)
            else:
                bound = raw_bound * up_factor
                low = (-bound) // up.scale
                words = range(low, bound // up.scale + 1)
                extra = ()
            gates = (word // divisor for word in words)
            values = tuple(g * (g + 2 * scale) // (4 * scale) for g in gates)
            return (IndexedTableRow(low, values), *extra)

        tables, *columns = zip(*(table_rows(*domain) for domain in domains), strict=True)
        lookup_shape, tables, columns = _lookup_layout(shape, tables, tuple(columns))
        projection_digest = _digest([
            shape, hidden_bound, sources, [_matrix_identity(gate), _matrix_identity(up)],
        ])
        slot = _ProjectionLookup(
            f"{prefix}.gate_activation", lookup_shape, scale, scale, tables,
            projection_digest=projection_digest, additional_columns=columns,
        )
        return cls(tuple(sources), slot, raw_matrix)

    @classmethod
    def vector_fallback(
        cls, gate: PublicQuantizedMatrix, up: PublicQuantizedMatrix, hidden_shape: tuple[int, ...],
        *, hidden_bound: int, scale: int, prefix: str,
    ) -> GateProjectionReuse | None:
        try:
            return cls.compile(gate, up, hidden_shape, hidden_bound=hidden_bound, scale=scale, prefix=prefix, vector=True)
        except _ProjectionReuseIneligible:
            return None

    @classmethod
    def compile_product(
        cls, gate: PublicQuantizedMatrix, up: PublicQuantizedMatrix, hidden_shape: tuple[int, ...],
        *, hidden_bound: int, scale: int, prefix: str,
    ) -> GateProjectionReuse | None:
        """Use one scalar index for the actual same-lane gate and up, or decline."""
        shape = _shape(hidden_shape)
        gate_bound, up_bound = _check_projection_bounds(gate, up, shape, hidden_bound, scale, prefix)
        numerator_bound = gate_bound * (2 * scale + gate_bound)
        product_bound = (numerator_bound // (4 * scale) + 1) * up_bound
        if numerator_bound >= 1 << 62 or not 0 < product_bound < 1 << 62:
            return None

        def product_word(gate_word: int, up_word: int) -> int:
            activation = gate_word * (gate_word + 2 * scale) // (4 * scale)
            return activation * up_word // scale

        rows, raw_tables, up_tables = [], [], []
        for gate_row, up_row, gate_multiplier, up_multiplier in zip(
            gate.coefficients, up.coefficients, gate.row_multipliers, up.row_multipliers, strict=True,
        ):
            key, gate_factor = _row_key(gate_row)
            up_key, up_factor = _row_key(up_row)
            if not gate_factor or not up_factor:
                # One factor is identically zero, so the product needs no input coordinate.
                rows.append((0,) * shape[-1])
                raw_tables.append(IndexedTableRow(0, (0,)))
                up_tables.append(IndexedTableRow(0, (0,)))
                continue
            if key != up_key:
                if key != tuple(-word for word in up_key):
                    return None
                up_factor = -up_factor
            gate_factor *= int(gate_multiplier)
            up_factor *= int(up_multiplier)
            rows.append(key)

            # The primitive signed linear form is exact locally. Compute each original
            # projection floor separately, then the activation and final product floors.
            raw_bound = hidden_bound * sum(map(abs, key))
            if 2 * raw_bound + 1 <= 1024:
                raw_tables.append(IndexedTableRow(-raw_bound, tuple(
                    product_word(raw * gate_factor // gate.scale, raw * up_factor // up.scale)
                    for raw in range(-raw_bound, raw_bound + 1)
                )))

            # If the raw domain is too wide, a finer quantized same-lane up code
            # still determines the gate code when the ratio is a positive integer.
            divisor, remainder = divmod(up_factor * gate.scale, gate_factor * up.scale)
            bound = raw_bound * abs(up_factor)
            low, high = (-bound) // up.scale, bound // up.scale
            if divisor > 0 and not remainder and high - low + 1 <= 1024:
                up_tables.append(IndexedTableRow(low, tuple(
                    product_word(word // divisor, word) for word in range(low, high + 1)
                )))

        raw_matrix = None
        if len(raw_tables) == len(rows):
            raw_matrix = PublicQuantizedMatrix.unit(np.asarray(rows, dtype=np.int64))
            tables = raw_tables
        elif len(up_tables) == len(rows):
            tables = up_tables
        else:
            return None

        lookup_shape, tables, _ = _lookup_layout(shape, tuple(tables))
        slot = _ProjectionLookup(
            f"{prefix}.gate_product_lookup", lookup_shape, scale, scale, tables,
            projection_digest=_digest([
                "pllm.projection-gated-product.v1", shape, hidden_bound,
                "raw" if raw_matrix is not None else "up", _matrix_identity(gate), _matrix_identity(up),
            ]),
        )
        return cls(tuple(range(len(rows))), slot, raw_matrix, fused_product=True)

    def gate_inputs(self, up: SharedTensor) -> SharedTensor:
        selected = np.ascontiguousarray(up.values[..., self.up_lanes]).reshape(self.slot.shape)
        return SharedTensor(up.session_id, up.tensor_id, up.party, selected, up.scale)
