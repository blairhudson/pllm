"""Bounded masked lookups for exact fixed-point RMSNorm."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import prod
from typing import Literal

from .shared_indexed import (
    IndexedLookup, IndexedTableRow, IntervalIndexedLookup, IntervalOnlyTableRow, _MAX_INTERVAL_TABLE_WORDS,
)
from .shared_mpc import SharedMPCError, SharedTensor
from .shared_party import SharedComputeParty
from .shared_score_fusion_interval import MAX_INTERVAL_BITS

RMSNormLookupMethod = Literal[
    "inverse_dense", "inverse_interval", "square_inverse_interval", "inverse_mean_interval",
    "inverse_auto_interval", "square_inverse_tail_interval",
]

_METHODS = (
    "inverse_dense", "inverse_interval", "square_inverse_interval", "inverse_mean_interval",
    "inverse_auto_interval", "square_inverse_tail_interval",
)
_MAX_TABLE_VALUES = 1024


def uses_square_lookup(method: RMSNormLookupMethod | None) -> bool:
    return method in ("square_inverse_interval", "square_inverse_tail_interval")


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
        if thresholds:
            changes = dict(zip(thresholds, differences, strict=True))
            current = last - sum(differences)
            values = []
            for index in range(index_bound + 1):
                current += changes.get(index, 0)
                values.append(current)
            inverse = slot("staircase_lookup", 0, tuple(values), prod(shape[:-1]))
        tail = None
        if method == "square_inverse_tail_interval":
            # The inverse is piecewise constant. Every plateau lies between
            # the minimum and maximum of its first value and successive deltas.
            current = last - sum(differences)
            low = high = current
            for delta in differences:
                current += delta
                low, high = min(low, current), max(high, current)
            tail = _NormTailLookup.compile(shape, scale, signed_bound, low, high, weight, prefix)
        return cls(square, inverse, tail)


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


@dataclass(frozen=True, slots=True)
class _NormTailLookup:
    slot: IntervalIndexedLookup
    stride: int
    inverse_origin: int
    linear: tuple[int, ...]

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

    async def run(self, party: SharedComputeParty, value: SharedTensor, inverse: SharedTensor) -> SharedTensor:
        runtime = party.runtime
        base = self.slot.operation_id
        offset = runtime.add_public(inverse, -self.inverse_origin, f"{base}.offset")
        upper = runtime.mul_public(offset, self.stride, f"{base}.upper")
        upper = runtime.broadcast_last(upper, value.shape[-1], f"{base}.broadcast")
        index = runtime.add(value, upper, f"{base}.index")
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
