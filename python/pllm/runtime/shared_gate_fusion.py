"""Exact lookup for the quadratic activation of quantized, shared MLP gates."""

from __future__ import annotations

from math import prod
from typing import Literal

from .shared_indexed import IndexedLookup, IndexedTableRow, IntervalIndexedLookup
from .shared_mpc import PublicQuantizedMatrix, SharedMPCError, _shape

GateFusion = Literal["dense", "interval"]


def gate_activation_slot(
    matrix: PublicQuantizedMatrix,
    hidden_shape: tuple[int, ...],
    *,
    hidden_bound: int,
    scale: int,
    prefix: str,
    method: str,
) -> IndexedLookup:
    """Certify a common signed code interval and create its delivered lookup slot."""
    shape = _shape(hidden_shape)
    if (
        not prefix or shape[-1] != matrix.coefficients.shape[1]
        or type(hidden_bound) is not int or hidden_bound <= 0
        or type(scale) is not int or scale < 2 or scale & (scale - 1)
        or method not in ("dense", "interval")
    ):
        raise SharedMPCError("gate fusion geometry, bound, scale or method is invalid")

    # Before the projection floor, |g_raw| <= B_h * max_j(||W_j||_1 * m_j).
    # Floor is monotone, with asymmetric endpoints when the bound has a remainder.
    raw_bound = matrix.scaled_bound(hidden_bound)
    low, high = (-raw_bound) // matrix.scale, raw_bound // matrix.scale
    legacy_bound = high + (matrix.scale != 1)
    if legacy_bound > scale or legacy_bound * (2 * scale + legacy_bound) >= 1 << 62:
        raise SharedMPCError("gate fusion exceeds the calibrated quadratic SiLU range")
    if high - low + 1 > 1024:
        raise SharedMPCError("gate fusion exceeds the indexed lookup domain limit")

    # Every lane uses the same public function, with independent one-use material
    # for each leading row and lane on the existing batch/head axes.
    row = IndexedTableRow(low, tuple(g * (g + 2 * scale) // (4 * scale) for g in range(low, high + 1)))
    slot_type = IntervalIndexedLookup if method == "interval" else IndexedLookup
    return slot_type(f"{prefix}.gate_activation", (prod(shape[:-1]), matrix.coefficients.shape[0], 1, 1),
                     scale, scale, (row,))
