"""Exact finite-alphabet probabilities using the admitted reciprocal table."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from .shared_attention_reuse import PREFIX_ROWS, PrefixAttentionRows
from .shared_indexed import IndexedLookup, IndexedTableRow, IntervalIndexedLookup
from .shared_mpc import SharedMPCError, SharedTensor, _bounded_elements

if TYPE_CHECKING:
    from .shared_party import SharedComputeParty


@dataclass(frozen=True, slots=True)
class IndexedProbability:
    """One indexed probability vector per denominator; select with shared threshold bits."""

    lookup: IntervalIndexedLookup
    active_shape: tuple[int, int, int]
    positions: PrefixAttentionRows
    selection_operation: str

    @classmethod
    def from_reciprocal(
        cls, reciprocal: IndexedLookup, *, alphabet: tuple[int, ...], prefix: str,
        positions: PrefixAttentionRows,
    ) -> IndexedProbability:
        if (
            not 1 <= len(alphabet) <= 32
            or any(type(value) is not int or value <= 0 for value in alphabet)
            or any(current <= previous for previous, current in pairwise(alphabet))
        ):
            raise SharedMPCError("indexed probability requires an increasing positive score alphabet of at most 32 codes")
        batch, heads, queries, _ = reciprocal.shape
        if (batch, queries) != PREFIX_ROWS:
            raise SharedMPCError("indexed probability requires reused causal prefix rows")
        active_shape = (batch, heads, queries * positions.key_tokens - 1)
        _bounded_elements((*active_shape, len(alphabet)), 16_384)

        columns: list[list[IndexedTableRow]] = [[] for _ in alphabet]
        for row, count in zip(reciprocal.rows, (positions.key_tokens - 1, *(positions.key_tokens,) * (queries - 1)),
                              strict=True):
            if row.origin > count * alphabet[0] or row.origin + len(row.values) <= count * alphabet[-1]:
                raise SharedMPCError("probability alphabet exceeds the admitted denominator range")
            # Same inverse and same floor as the unfused multiplication, for
            # each possible exponential and every admitted denominator.
            previous = (0,) * len(row.values)
            for exponential, rows in zip(alphabet, columns, strict=True):
                probability = tuple(exponential * inverse // reciprocal.input_scale for inverse in row.values)
                rows.append(IndexedTableRow(row.origin, tuple(
                    current - prior for current, prior in zip(probability, previous, strict=True)
                )))
                previous = probability
        lookup = IntervalIndexedLookup(
            f"{prefix}.probability_indexed", reciprocal.shape, reciprocal.input_scale, reciprocal.output_scale,
            tuple(columns[0]), additional_columns=tuple(tuple(column) for column in columns[1:]),
        )
        return cls(lookup, active_shape, positions, f"{prefix}.probability_select")

    @property
    def selection_shape(self) -> tuple[int, ...] | None:
        width = self.lookup.output_shape[-1] - 1
        return (*self.active_shape, width) if width else None

    async def evaluate(
        self, party: SharedComputeParty, denominator: SharedTensor, selectors: SharedTensor | None,
    ) -> SharedTensor:
        rows, cols = np.nonzero(self.positions.active())
        shape = (*denominator.shape[:-1], self.positions.key_tokens)
        width = self.lookup.output_shape[-1] - 1
        if width:
            if selectors is None or selectors.shape != (*shape, width) or selectors.scale != 1:
                raise SharedMPCError("indexed probability selectors differ from the admitted score geometry")
            party.runtime._check(selectors)
        vector = await party.lookup_indexed(denominator, self.lookup)
        active = vector.values[..., rows, 0]
        if self.selection_shape is not None:
            weights = SharedTensor(
                vector.session_id, "probability.steps", vector.party,
                np.ascontiguousarray(vector.values[..., rows, 1:]), vector.scale,
            )
            selected = SharedTensor(
                selectors.session_id, "probability.selectors", selectors.party,
                np.ascontiguousarray(selectors.values[..., rows, cols, :]), 1,
            )
            product = await party.multiply(weights, selected, self.selection_operation)
            # Sum consecutive level differences up to the private exponential.
            active += product.values.sum(axis=-1, dtype=np.uint64)
        result = np.zeros(shape, dtype=np.uint64)
        result[..., rows, cols] = active
        return SharedTensor(vector.session_id, "probability.value", vector.party, result, vector.scale)
