"""Parallel exact comparisons and winner moves for a tournament suffix."""

from dataclasses import dataclass

import numpy as np

from .shared_floor_pack import WIDE_ARITHMETIC_BITS
from .shared_indexed import IndexedLookup, IndexedTableRow
from .shared_mpc import SharedTensor
from .shared_party import SharedComputeParty

WINNER_MOVE_LEVELS = 5  # Replace the last five binary levels by groups of four and eight.


@dataclass(frozen=True, slots=True)
class VocabularyWinnerMove:
    operation: str
    group_size: int
    groups: int
    record_width: int
    compact: bool

    @property
    def lanes(self) -> int:
        return self.groups * self.group_size

    @property
    def comparison(self) -> tuple[str, tuple[int, int], int]:
        pairs = self.group_size * (self.group_size - 1) // 2
        return f"{self.operation}.compare", (self.groups * pairs, 1), WIDE_ARITHMETIC_BITS

    @property
    def lookup(self) -> IndexedLookup:
        row = IndexedTableRow(0, (0,) * (self.group_size - 1) + (1,))
        return IndexedLookup(f"{self.operation}.winner", (1, 1, self.lanes, 1), 1, 1, (row,) * self.lanes)

    @property
    def move(self) -> tuple[str, tuple[int, int]]:
        return f"{self.operation}.move", (self.lanes, self.record_width + int(self.groups > 1))

    async def execute(
        self, party: SharedComputeParty, scores: np.ndarray, records: np.ndarray, logit_bound: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return winning score (if needed) and record shares per public group."""
        runtime = party.runtime

        def share(name: str, values: np.ndarray, scale: int = 1) -> SharedTensor:
            return SharedTensor(runtime.session_id, name, runtime.party, np.ascontiguousarray(values), scale)

        compare, shape, bits = self.comparison
        grouped = scores.reshape(self.groups, self.group_size)
        left, right = np.triu_indices(self.group_size, 1)
        differences = (grouped[:, left] - grouped[:, right]).reshape(shape)
        sign = await party.truncate(share(compare, differences, 1 << bits), compare,
                                    bits=bits, signed_bound=2 * logit_bound)

        # Earlier row wins a tie. Begin with all earlier rows winning their
        # pair, then move one win from left to right for each negative sign.
        wins = np.zeros((self.group_size, self.groups), dtype=np.uint64)
        if runtime.party == 0:
            wins[:] = np.arange(self.group_size - 1, -1, -1, dtype=np.uint64)[:, None]
        signs = sign.values.reshape(self.groups, -1).T
        np.add.at(wins, left, signs)
        np.subtract.at(wins, right, signs)
        # Score then row order is a strict total order. Exactly one candidate
        # in each group wins all its matches. Lookup exposes only masked counts.
        slot = self.lookup
        choice = await party.lookup_indexed(share(slot.operation_id, wins.T.reshape(slot.shape)), slot)

        move, (_, columns) = self.move
        keep_score = self.groups > 1
        operands = np.concatenate((scores, records), axis=1) if keep_score else records
        weight = share(f"{move}.choice", choice.values.reshape(-1, 1))
        selected = (await party.multiply(
            runtime.broadcast_last(weight, columns, f"{move}.weight"),
            share(f"{move}.record", operands), move,
        )).values.reshape(self.groups, self.group_size, columns)

        if keep_score:
            scores = selected[:, :, :1].sum(axis=1)
            selected = selected[:, :, 1:]
        # Compact records have disjoint public support. Actual fields have
        # shared support, and each group has exactly one nonzero clear record.
        records = selected.reshape(self.groups, -1) if self.compact else selected.sum(axis=1)
        return scores, records
