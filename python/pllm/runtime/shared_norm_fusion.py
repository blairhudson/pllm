"""Bounded masked lookups for exact fixed-point RMSNorm."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import prod
from typing import Literal

import numpy as np

from .shared_indexed import (
    IndexedLookup, IndexedTableRow, IntervalIndexedLookup, IntervalOnlyTableRow, _MAX_INTERVAL_TABLE_WORDS,
)
from .shared_mpc import SharedMPCError, SharedTensor
from .shared_party import SharedComputeParty
from .shared_score_fusion_interval import MAX_INTERVAL_BITS

RMSNormLookupMethod = Literal[
    "inverse_dense", "inverse_interval", "square_inverse_interval", "inverse_mean_interval",
    "inverse_auto_interval", "square_inverse_tail_interval", "square_inverse_ranked_tail_interval",
    "square_staircase_tail_interval",
]

_METHODS = (
    "inverse_dense", "inverse_interval", "square_inverse_interval", "inverse_mean_interval",
    "inverse_auto_interval", "square_inverse_tail_interval", "square_inverse_ranked_tail_interval",
    "square_staircase_tail_interval",
)
_MAX_TABLE_VALUES = 1024


def uses_square_lookup(method: RMSNormLookupMethod | None) -> bool:
    return method == "square_inverse_interval" or uses_joint_tail_lookup(method)


def uses_joint_tail_lookup(method: RMSNormLookupMethod | None) -> bool:
    return method in (
        "square_inverse_tail_interval", "square_inverse_ranked_tail_interval", "square_staircase_tail_interval",
    )


def check_norm_lookup_method(method: RMSNormLookupMethod | None, *, staircase: bool) -> None:
    if method is not None and (type(method) is not str or method not in _METHODS or not staircase):
        raise SharedMPCError("RMSNorm lookup requires an exact staircase and supported lookup method")


@dataclass(frozen=True, slots=True)
class _NormLookups:
    square: IndexedLookup | None
    inverse: IndexedLookup | None
    tail: _NormTailLookup | None = None

    @property
    def slots(self) -> tuple[IndexedLookup, ...]:
        return tuple(slot for slot in (self.square, self.inverse, self.tail.slot if self.tail else None)
                     if slot is not None)

    @classmethod
    def compile(
        cls, shape: tuple[int, ...], scale: int, signed_bound: int, *, prefix: str,
        method: RMSNormLookupMethod, index_bound: int, thresholds: tuple[int, ...],
        differences: tuple[int, ...], last: int, weight: tuple[int, ...],
    ) -> _NormLookups:
        def slot(name: str, origin: int, values: tuple[int, ...], elements: int) -> IndexedLookup:
            # All lanes use the same public row, with an independently issued mask per lane.
            lookup = IndexedLookup(f"{prefix}.{name}", (1, elements, 1, 1), scale, scale,
                                   (IndexedTableRow(origin, values),))
            return lookup if method == "inverse_dense" else IntervalIndexedLookup.from_dense(lookup)

        square = inverse = None
        if uses_square_lookup(method):
            if 2 * signed_bound + 1 > _MAX_TABLE_VALUES:
                raise SharedMPCError("RMSNorm square lookup exceeds its supported signed domain")
            values = tuple(x * x // scale for x in range(-signed_bound, signed_bound + 1))
            square = slot("square_lookup", -signed_bound, values, prod(shape))
        values = []
        if thresholds or method == "square_staircase_tail_interval":
            changes = dict(zip(thresholds, differences, strict=True))
            current = last - sum(differences)
            for index in range(index_bound + 1):
                current += changes.get(index, 0)
                values.append(current)
        if method == "square_staircase_tail_interval":
            assert isinstance(square, IntervalIndexedLookup)
            square, tail = _NormTailLookup.compile_staircase(square, signed_bound, weight, tuple(values), prefix)
            return cls(square, None, tail)
        if thresholds:
            inverse = slot("staircase_lookup", 0, tuple(values), prod(shape[:-1]))
        tail = None
        if uses_joint_tail_lookup(method):
            # The inverse is piecewise constant. Every plateau lies between
            # the minimum and maximum of its first value and successive deltas.
            current = last - sum(differences)
            low = high = current
            for delta in differences:
                current += delta
                low, high = min(low, current), max(high, current)
            tail = _NormTailLookup.compile(shape, scale, signed_bound, low, high, weight, prefix)
            if method == "square_inverse_ranked_tail_interval":
                assert isinstance(square, IntervalIndexedLookup)
                square, tail = tail.rank_square(square)
        return cls(square, inverse, tail)

    async def evaluate_square(
        self, party: SharedComputeParty, value: SharedTensor,
    ) -> tuple[SharedTensor, SharedTensor | None]:
        assert self.square is not None
        if self.square.output_shape == self.square.shape:
            return await _evaluate_norm_lookup(party, value, self.square), None
        packed = SharedTensor(value.session_id, value.tensor_id, value.party,
                              value.values.reshape(self.square.shape), value.scale)
        result = await party.lookup_indexed(packed, self.square)
        square, rank = (
            SharedTensor(result.session_id, f"{result.tensor_id}.{name}", result.party,
                         np.ascontiguousarray(result.values[..., column].reshape(value.shape)), result.scale)
            for column, name in enumerate(("square", "rank"))
        )
        return square, rank


@lru_cache(maxsize=32)
def _tail_row(scale: int, bound: int, low: int, high: int, weight: int) -> tuple[int, IntervalOnlyTableRow]:
    # Subtract an integer linear term to reduce interval transitions. It is
    # added back locally after the lookup, so both original floors stay exact.
    linear = round(Fraction(weight * high, scale * scale))
    values = tuple(
        (x * inverse // scale) * weight // scale - linear * x
        for inverse in range(low, high + 1)
        for x in range(-bound, bound + 1)
    )
    return linear, IntervalOnlyTableRow(-bound, values)


@lru_cache(maxsize=32)
def _ranked_tail_rows(
    row: IndexedTableRow, stride: int,
) -> tuple[IndexedTableRow, IndexedTableRow, int]:
    # Two inputs are interchangeable in the tail exactly when their correction
    # words agree at every admitted inverse. Keep x itself for the linear term.
    profiles = tuple(row.values[offset::stride] for offset in range(stride))
    unique = tuple(dict.fromkeys(profiles))
    ranks = {profile: rank for rank, profile in enumerate(unique)}
    values = tuple(word for inverse_block in zip(*unique, strict=True) for word in inverse_block)
    table_type = IntervalOnlyTableRow if len(values) > 1 else IndexedTableRow
    return IndexedTableRow(row.origin, tuple(ranks[profile] for profile in profiles)), table_type(0, values), len(ranks)


@lru_cache(maxsize=32)
def _staircase_tail_row(
    scale: int, bound: int, inverses: tuple[int, ...], weight: int,
) -> tuple[int, IndexedTableRow, IndexedTableRow]:
    # Rank x by its complete correction function over the staircase plateaus.
    # Lay out each profile contiguously so a plateau change is charged once
    # per profile regardless of how many sum codes belong to that plateau.
    linear = round(Fraction(weight * max(inverses), scale * scale))
    distinct = tuple(dict.fromkeys(inverses))
    by_inverse = {value: index for index, value in enumerate(distinct)}
    profiles = tuple(
        tuple((x * inverse // scale) * weight // scale - linear * x for inverse in distinct)
        for x in range(-bound, bound + 1)
    )
    unique = tuple(dict.fromkeys(profiles))
    ranks = {profile: rank for rank, profile in enumerate(unique)}
    if len(unique) * len(inverses) > 1 << MAX_INTERVAL_BITS:
        raise SharedMPCError("RMSNorm staircase tail exceeds the interval domain limit")
    indices = tuple(by_inverse[inverse] for inverse in inverses)
    values = tuple(profile[index] for profile in unique for index in indices)
    table_type = IntervalOnlyTableRow if len(values) > 1 else IndexedTableRow
    return linear, IndexedTableRow(-bound, tuple(ranks[profile] for profile in profiles)), table_type(0, values)


@dataclass(frozen=True, slots=True)
class _NormTailLookup:
    slot: IntervalIndexedLookup
    stride: int | tuple[int, ...]
    inverse_origin: int
    linear: tuple[int, ...]
    staircase_stride: int = 0

    @classmethod
    def compile(
        cls, shape: tuple[int, ...], scale: int, bound: int, low: int, high: int,
        weight: tuple[int, ...], prefix: str,
    ) -> _NormTailLookup:
        # Each inverse gets a disjoint block covering every admitted signed input.
        stride = 2 * bound + 1
        domain_size = stride * (high - low + 1)
        if domain_size > 1 << MAX_INTERVAL_BITS:
            raise SharedMPCError("RMSNorm joint tail exceeds the interval domain limit")
        if domain_size * len(weight) > _MAX_INTERVAL_TABLE_WORDS:
            raise SharedMPCError("RMSNorm joint tail exceeds the public table size limit")
        linear, rows = zip(*(_tail_row(scale, bound, low, high, word) for word in weight), strict=True)
        slot = IntervalIndexedLookup(
            f"{prefix}.tail_lookup", (1, prod(shape[:-1]), shape[-1], 1), scale, scale, rows,
        )
        return cls(slot, stride, low, linear)

    @classmethod
    def compile_staircase(
        cls, square: IntervalIndexedLookup, bound: int, weight: tuple[int, ...],
        inverses: tuple[int, ...], prefix: str,
    ) -> tuple[IntervalIndexedLookup, _NormTailLookup]:
        scale = square.input_scale
        linear, ranks, rows = [], [], []
        words = 0
        for value in weight:
            slope, rank, row = _staircase_tail_row(scale, bound, inverses, value)
            words += len(row.values)
            if words > _MAX_INTERVAL_TABLE_WORDS:
                raise SharedMPCError("RMSNorm staircase tail exceeds the public table size limit")
            linear.append(slope)
            ranks.append(rank)
            rows.append(row)
        shape = (1, square.shape[1] // len(weight), len(weight), 1)
        square = IntervalIndexedLookup(
            square.operation_id, shape, scale, scale, square.rows * len(weight), additional_columns=(tuple(ranks),),
        )
        tail = IntervalIndexedLookup(
            f"{prefix}.staircase_tail_lookup", shape, scale, scale, tuple(rows), prefix_work_bound=True,
            forced_prefix_work_bound=any(isinstance(row, IntervalOnlyTableRow) for row in rows),
        )
        return square, cls(tail, 0, 0, tuple(linear), staircase_stride=len(inverses))

    def rank_square(self, square: IntervalIndexedLookup) -> tuple[IntervalIndexedLookup, _NormTailLookup]:
        assert isinstance(self.stride, int)
        ranks, rows, strides = zip(
            *(_ranked_tail_rows(row, self.stride) for row in self.slot.rows), strict=True,
        )
        square = IntervalIndexedLookup(
            square.operation_id, self.slot.shape, square.input_scale, square.output_scale,
            square.rows * self.slot.shape[2], additional_columns=(ranks,),
        )
        tail = IntervalIndexedLookup(
            self.slot.operation_id, self.slot.shape, self.slot.input_scale, self.slot.output_scale, rows,
        )
        return square, _NormTailLookup(tail, strides, self.inverse_origin, self.linear)

    async def run(
        self, party: SharedComputeParty, value: SharedTensor, inverse: SharedTensor,
        rank: SharedTensor | None = None,
    ) -> SharedTensor:
        runtime = party.runtime
        base = self.slot.operation_id
        if self.staircase_stride:
            assert rank is not None
            block = runtime.mul_public(rank, self.staircase_stride, f"{base}.block")
            offset = runtime.broadcast_last(inverse, value.shape[-1], f"{base}.broadcast")
            index = runtime.add(block, offset, f"{base}.index")
        elif rank is None:
            assert isinstance(self.stride, int)
            offset = runtime.add_public(inverse, -self.inverse_origin, f"{base}.offset")
            upper = runtime.mul_public(offset, self.stride, f"{base}.upper")
            upper = runtime.broadcast_last(upper, value.shape[-1], f"{base}.broadcast")
            index = runtime.add(value, upper, f"{base}.index")
        else:
            assert isinstance(self.stride, tuple)
            offset = runtime.add_public(inverse, -self.inverse_origin, f"{base}.offset")
            upper = runtime.broadcast_last(offset, value.shape[-1], f"{base}.broadcast")
            upper = runtime.mul_public_tensor(upper, self.stride, f"{base}.upper")
            index = runtime.add(rank, upper, f"{base}.index")
        result = await _evaluate_norm_lookup(party, index, self.slot)
        linear = runtime.mul_public_tensor(value, self.linear, f"{base}.linear")
        return runtime.add(result, linear, f"{base}.weighted")


async def _evaluate_norm_lookup(
    party: SharedComputeParty, value: SharedTensor, slot: IndexedLookup,
) -> SharedTensor:
    """Reshape local words only; the admitted indexed evaluator owns the mask and exchange."""
    packed = SharedTensor(value.session_id, value.tensor_id, value.party,
                          value.values.reshape(slot.shape), value.scale)
    result = await party.lookup_indexed(packed, slot)
    return SharedTensor(result.session_id, result.tensor_id, result.party,
                        result.values.reshape(value.shape), result.scale)
