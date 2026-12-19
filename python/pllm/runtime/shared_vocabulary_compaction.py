"""Public, exact compaction for an unrounded integer output head."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import lcm

import numpy as np

from .shared_mpc import SharedMPCError


@dataclass(frozen=True, slots=True)
class VocabularyRowCertificate:
    """Positive integer weights for a convex combination of original rows."""

    row_id: int
    support: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class VocabularyCompaction:
    """Original IDs in first-tie order, with one certificate per omitted row."""

    original_count: int
    retained_ids: tuple[int, ...]
    certificates: tuple[VocabularyRowCertificate, ...]

    @property
    def padded_ids(self) -> tuple[int, ...]:
        """Arrange rows for a stock tournament by repeating the last row."""
        count = len(self.retained_ids)
        padded = max(4, 1 << (count - 1).bit_length())
        return self.retained_ids + (self.retained_ids[-1],) * (padded - count)

    def verify(self, head_weight: np.ndarray) -> None:
        """Check against the complete source head using Python integers only."""
        rows = _head_rows(head_weight)
        if (
            type(self.original_count) is not int
            or self.original_count != len(rows)
            or type(self.retained_ids) is not tuple
            or not self.retained_ids
            or any(type(i) is not int or not 0 <= i < len(rows) for i in self.retained_ids)
            or self.retained_ids[0] != 0
            or any(a >= b for a, b in zip(self.retained_ids, self.retained_ids[1:]))
            or type(self.certificates) is not tuple
        ):
            raise SharedMPCError("invalid vocabulary compaction row mapping")
        uncovered = set(range(len(rows))).difference(self.retained_ids)
        for certificate in self.certificates:
            if (
                type(certificate) is not VocabularyRowCertificate
                or type(certificate.row_id) is not int
                or certificate.row_id not in uncovered
                or not _check_support(rows, certificate)
            ):
                raise SharedMPCError("invalid vocabulary compaction certificate")
            uncovered.remove(certificate.row_id)
        if uncovered:
            raise SharedMPCError("vocabulary compaction lacks certificates for omitted rows")


def _head_rows(head_weight: np.ndarray) -> list[tuple[int, ...]]:
    if (
        not isinstance(head_weight, np.ndarray)
        or head_weight.ndim != 2
        or not head_weight.size
        or not np.issubdtype(head_weight.dtype, np.integer)
    ):
        raise SharedMPCError("vocabulary compaction needs a nonempty integer head matrix")
    return [tuple(map(int, row)) for row in head_weight]


def _check_support(rows: list[tuple[int, ...]], certificate: VocabularyRowCertificate) -> bool:
    row_id, support = certificate.row_id, certificate.support
    if (
        type(support) is not tuple
        or not support
        or any(
            type(pair) is not tuple or len(pair) != 2
            or type(pair[0]) is not int or not 0 <= pair[0] < len(rows) or pair[0] == row_id
            or type(pair[1]) is not int or pair[1] <= 0
            for pair in support
        )
        or len({candidate for candidate, _ in support}) != len(support)
        or all(candidate > row_id for candidate, _ in support)
    ):
        return False
    denominator = sum(weight for _, weight in support)
    return all(
        sum(weight * rows[candidate][column] for candidate, weight in support) == denominator * value
        for column, value in enumerate(rows[row_id])
    )


def _propose_support(public: np.ndarray, row_id: int, candidates: np.ndarray) -> tuple[int, ...]:
    # Seek nonnegative coefficients with sum(c * (row - target)) = 0 and
    # sum(c for earlier rows) = 1. Phase I minimizes artificial slack only.
    differences = (public[candidates] - public[row_id]).T
    differences /= np.maximum(1, np.abs(differences).max(axis=1, keepdims=True))
    constraints = np.vstack((differences, candidates < row_id))
    columns = len(candidates)
    equations = len(constraints)
    tableau = np.hstack((constraints, np.eye(equations)))
    rhs = np.zeros(equations)
    rhs[-1] = 1
    basis = np.arange(columns, columns + equations)
    cost = np.concatenate((np.zeros(columns), np.ones(equations)))
    tolerance = 1e-9
    for _ in range(128):
        artificial = basis >= columns
        if np.any(rhs < -tolerance):
            break
        if rhs[artificial].sum() <= tolerance:
            return tuple(map(int, candidates[basis[~artificial & (rhs > tolerance)]]))
        reduced = cost - tableau[artificial].sum(axis=0)
        reduced[basis] = 0
        entering = int(reduced.argmin())
        choices = np.flatnonzero(tableau[:, entering] > tolerance)
        if reduced[entering] >= -tolerance or not len(choices):
            break
        ratios = np.maximum(rhs[choices], 0) / tableau[choices, entering]
        leaving = choices[np.argmin(ratios)]
        pivot = tableau[leaving, entering]
        rhs[leaving] /= pivot
        tableau[leaving] /= pivot
        factors = tableau[:, entering].copy()
        factors[leaving] = 0
        rhs -= factors * rhs[leaving]
        tableau -= factors[:, None] * tableau[leaving]
        basis[leaving] = entering
    return ()


def _certify_support(
    rows: list[tuple[int, ...]], row_id: int, candidates: tuple[int, ...],
) -> VocabularyRowCertificate | None:
    if not candidates:
        return None
    # Recover exact coefficients for the proposed sparse basis. Work in the
    # same system used for the proposal, including the earlier-row equation.
    equations = [
        [Fraction(rows[candidate][column] - value) for candidate in candidates] + [Fraction(0)]
        for column, value in enumerate(rows[row_id])
    ]
    equations.append([Fraction(candidate < row_id) for candidate in candidates] + [Fraction(1)])
    for column in range(len(candidates)):
        pivot = next((i for i in range(column, len(equations)) if equations[i][column]), None)
        if pivot is None:
            return None
        equations[column], equations[pivot] = equations[pivot], equations[column]
        row = equations[column]
        equations[column] = row = [value / row[column] for value in row]
        for i, other in enumerate(equations):
            if i != column and other[column]:
                factor = other[column]
                equations[i] = [a - factor * b for a, b in zip(other, row, strict=True)]
    weights = [row[-1] for row in equations[:len(candidates)]]
    denominator = lcm(*(weight.denominator for weight in weights))
    certificate = VocabularyRowCertificate(
        row_id,
        tuple(
            (candidate, int(weight * denominator))
            for candidate, weight in zip(candidates, weights, strict=True)
        ),
    )
    return certificate if _check_support(rows, certificate) else None


def compile_vocabulary_compaction(head_weight: np.ndarray) -> VocabularyCompaction:
    """Conservatively prune rows that can never win first-index integer argmax.

    If an omitted row were the winner, every row contributing to its convex
    combination would have the same maximum score, including an earlier row.
    This contradicts first-index tie breaking even when all scores are zero.
    Supports may include other omitted rows: the argument uses the winner of
    the full original head. Numerical search only proposes supports; absent or
    failed certificates leave the row in place. No runtime data is consulted.
    Scores must be exact integer dot products without rounding or wraparound.
    """
    rows = _head_rows(head_weight)
    first_ids: dict[tuple[int, ...], int] = {}
    certificates = []
    for row_id, row in enumerate(rows):
        earlier = first_ids.setdefault(row, row_id)
        if earlier != row_id:
            certificates.append(VocabularyRowCertificate(row_id, ((earlier, 1),)))
    public = np.asarray(head_weight, dtype=np.float64)
    unique = np.array(tuple(first_ids.values()), dtype=np.intp)
    for row_id in map(int, unique[1:]):
        support = _propose_support(public, row_id, unique[unique != row_id])
        certificate = _certify_support(rows, row_id, support)
        if certificate is not None:
            certificates.append(certificate)
    omitted = {certificate.row_id for certificate in certificates}
    compaction = VocabularyCompaction(
        len(rows), tuple(i for i in range(len(rows)) if i not in omitted),
        tuple(sorted(certificates, key=lambda certificate: certificate.row_id)),
    )
    compaction.verify(head_weight)
    return compaction
