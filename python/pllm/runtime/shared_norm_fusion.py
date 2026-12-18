"""Bounded masked lookups for exact fixed-point RMSNorm."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Literal

from .shared_indexed import IndexedLookup, IndexedTableRow, IntervalIndexedLookup
from .shared_mpc import SharedMPCError, SharedTensor
from .shared_party import SharedComputeParty

RMSNormLookupMethod = Literal[
    "inverse_dense", "inverse_interval", "square_inverse_interval", "inverse_mean_interval",
    "inverse_auto_interval",
]

_METHODS = (
    "inverse_dense", "inverse_interval", "square_inverse_interval", "inverse_mean_interval",
    "inverse_auto_interval",
)
_MAX_TABLE_VALUES = 1024


def check_norm_lookup_method(method: RMSNormLookupMethod | None, *, staircase: bool) -> None:
    if method is not None and (type(method) is not str or method not in _METHODS or not staircase):
        raise SharedMPCError("RMSNorm lookup requires an exact staircase and supported lookup method")


@dataclass(frozen=True, slots=True)
class _NormLookups:
    square: IndexedLookup | None
    inverse: IndexedLookup | None

    @property
    def slots(self) -> tuple[IndexedLookup, ...]:
        return tuple(slot for slot in (self.square, self.inverse) if slot is not None)

    @classmethod
    def compile(
        cls, shape: tuple[int, ...], scale: int, signed_bound: int, *, prefix: str,
        method: RMSNormLookupMethod, index_bound: int, thresholds: tuple[int, ...],
        differences: tuple[int, ...], last: int,
    ) -> _NormLookups:
        def slot(name: str, origin: int, values: tuple[int, ...], elements: int) -> IndexedLookup:
            # All lanes use the same public row, with an independently issued mask per lane.
            lookup = IndexedLookup(f"{prefix}.{name}", (1, elements, 1, 1), scale, scale,
                                   (IndexedTableRow(origin, values),))
            return lookup if method == "inverse_dense" else IntervalIndexedLookup.from_dense(lookup)

        square = inverse = None
        if method == "square_inverse_interval":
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
        return cls(square, inverse)


async def _evaluate_norm_lookup(
    party: SharedComputeParty, value: SharedTensor, slot: IndexedLookup,
) -> SharedTensor:
    """Reshape local words only; the admitted indexed evaluator owns the mask and exchange."""
    packed = SharedTensor(value.session_id, value.tensor_id, value.party,
                          value.values.reshape(slot.shape), value.scale)
    result = await party.lookup_indexed(packed, slot)
    return SharedTensor(result.session_id, result.tensor_id, result.party,
                        result.values.reshape(value.shape), result.scale)
