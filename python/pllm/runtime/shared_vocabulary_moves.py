"""Affine-compressed record moves for the private vocabulary tournament."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .shared_mpc import SharedTensor
from .shared_party import SharedComputeParty


def complete_vocabulary_weights(prefix: np.ndarray, mass: np.ndarray | np.uint64) -> np.ndarray:
    """Restore an omitted last weight from the public or secret total mass."""
    return np.concatenate((prefix, mass - prefix.sum(axis=-1, keepdims=True)), axis=-1)


@dataclass(frozen=True, slots=True)
class VocabularyMoveLayout:
    candidates: int
    field_width: int
    split: int = 0

    @classmethod
    def choose(cls, candidates: int, field_width: int, legacy_compact: bool) -> VocabularyMoveLayout:
        inline = cls(candidates, field_width)
        if inline.levels <= 3:
            return inline
        # Prefer the original exchange count. Defer the record join by one
        # exchange only when needed to halve legacy move material.
        legacy = candidates // 2 + sum(
            (candidates >> (level + 1))
            * ((1 << (level + 1) if legacy_compact else field_width) + int(level < inline.levels - 1))
            for level in range(1, inline.levels)
        )
        if 2 * inline.elements <= legacy:
            return inline
        grouped = replace(inline, split=2)
        return grouped if 2 * grouped.elements <= legacy else inline

    @property
    def levels(self) -> int:
        return self.candidates.bit_length() - 1

    @property
    def elements(self) -> int:
        return sum(rows * cols for rows, cols in self.shapes().values())

    def stage(self, level: int) -> tuple[int, bool]:
        """Record product columns and whether they represent actual fields."""
        relative = level - self.split if level >= self.split else level
        prefix_columns = (1 << (relative + 1)) - 2
        fields = not self.split and self.field_width < prefix_columns
        return (self.field_width if fields else prefix_columns), fields

    def shapes(self, operation: str = "") -> dict[str, tuple[int, int]]:
        moves = {
            f"{operation}.{level}.move": (
                self.candidates >> (level + 1), self.stage(level)[0] + int(level < self.levels - 1),
            )
            for level in range(self.levels)
        }
        if self.split:
            moves[f"{operation}.join.move"] = (self.candidates >> self.split, (1 << self.split) - 1)
        return moves


class CompressedVocabularyMoves:
    """Carry affine one-hot prefixes, optionally in two disjoint tournament bands."""

    def __init__(self, party: SharedComputeParty, layout: VocabularyMoveLayout, public_fields: list[np.ndarray]):
        self.party = party
        self.layout = layout
        self.public_fields = public_fields
        # Public constants are injected exactly once across the two additive shares.
        self.one = np.uint64(1 - party.runtime.party)
        self.records: np.ndarray | None = None
        self.bottom: np.ndarray | None = None
        self.fields = False

    async def _multiply(self, choice: SharedTensor, delta: np.ndarray, operation: str) -> np.ndarray:
        runtime = self.party.runtime
        expanded = runtime.broadcast_last(choice, delta.shape[1], f"{operation}.packed_choice")
        operand = SharedTensor(runtime.session_id, f"{operation}.delta", runtime.party, delta, 1)
        return (await self.party.multiply(expanded, operand, operation)).values

    def _project(self, weights: np.ndarray) -> np.ndarray:
        # Project public fields separately so even wide tables need no packed copy.
        return np.concatenate([
            (weights[:, None, :] @ rows.reshape(*weights.shape, -1))[:, 0, :]
            for rows in self.public_fields
        ], axis=1)

    async def move(self, level: int, choice: SharedTensor, scores: np.ndarray, operation: str) -> np.ndarray:
        columns, fields = self.layout.stage(level)
        left, right = scores[::2], scores[1::2]
        keep_score = level < self.layout.levels - 1
        if not columns:
            # First pair of each band: its left indicator is 1 - choose_right.
            if level:
                self.bottom = self.records
            self.records = self.one - choice.values
            return left + await self._multiply(choice, right - left, operation)

        records = self.records
        assert records is not None
        if fields:
            if not self.fields:
                records = self._project(complete_vocabulary_weights(records, self.one))
            self.fields = True
            base = records[::2]
            delta = records[1::2] - base
        else:
            # The two gated child prefixes have disjoint supports. Their missing
            # entries follow from their respective masses (1-choice and choice).
            base = np.concatenate((records[::2], np.zeros_like(records[1::2])), axis=1)
            delta = np.concatenate((-records[::2], records[1::2]), axis=1)
        if keep_score:
            base = np.concatenate((left, base), axis=1)
            delta = np.concatenate((right - left, delta), axis=1)
        updated = base + await self._multiply(choice, delta, operation)
        if keep_score:
            scores, updated = updated[:, :1], updated[:, 1:]
        if fields:
            self.records = updated
        else:
            left_prefix, right_prefix = np.split(updated, 2, axis=1)
            left_last = self.one - choice.values - left_prefix.sum(axis=1, keepdims=True)
            self.records = np.concatenate((left_prefix, left_last, right_prefix), axis=1)
        return scores

    async def finish(self, operation: str) -> np.ndarray:
        records = self.records
        assert records is not None
        if self.bottom is None:
            return records if self.fields else self._project(complete_vocabulary_weights(records, self.one))
        # Join upper-band block weights with lower-band winner prefixes. Each
        # block's missing last weight is its mass minus its other weights.
        masses = complete_vocabulary_weights(records, self.one).T
        runtime = self.party.runtime
        join = f"{operation}.join.move"
        choice = SharedTensor(runtime.session_id, f"{join}.choice", runtime.party, masses, 1)
        weighted = await self._multiply(choice, self.bottom, join)
        weights = complete_vocabulary_weights(weighted, masses)
        return self._project(weights.reshape(1, -1))
