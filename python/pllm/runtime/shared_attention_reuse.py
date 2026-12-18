"""Public causal geometry for one common query and two speculative queries."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .shared_mpc import SharedMPCError
from .shared_reciprocal import ReciprocalLookup


PREFIX_ROWS = (1, 3)


@dataclass(frozen=True, slots=True)
class PrefixAttentionRows:
    key_tokens: int

    def __post_init__(self) -> None:
        if type(self.key_tokens) is not int or self.key_tokens < 2:
            raise SharedMPCError("shared prefix attention needs room for two rows")

    def expand_kv(self, current: np.ndarray, history: np.ndarray | None) -> np.ndarray:
        """Arrange [batch, KV heads, queries, keys, width] without reconstruction."""
        batch, heads, queries, width = current.shape
        past = self.key_tokens - 2
        if (batch, queries) != PREFIX_ROWS or (
            history.shape if history is not None else (1, heads, 0, width)
        ) != (1, heads, past, width):
            raise SharedMPCError("shared prefix KV does not match resident history geometry")
        rows = np.zeros((1, heads, PREFIX_ROWS[1], self.key_tokens, width), dtype=np.uint64)
        if history is not None:
            rows[..., :past, :] = history[:, :, None, :, :]
        rows[..., past, :] = current[:, :, :1, :]
        rows[:, :, 1:, past + 1, :] = current[:, :, 1:, :]
        return rows

    def active(self) -> np.ndarray:
        """Only the common row has a padded (invisible) position."""
        mask = np.ones((PREFIX_ROWS[1], self.key_tokens), dtype=bool)
        mask[0, -1] = False
        return mask

    def initializer(self, two_rows: np.ndarray) -> np.ndarray:
        # Both candidate rows use the same public visible-key count.
        return two_rows[:, :, [0, 1, 1], :]

    def reciprocal(self, branch_table: ReciprocalLookup) -> ReciprocalLookup:
        # The table was certified against both full branch lanes. Duplicating
        # only the long row's thresholds stays within that admission envelope.
        common, candidate = branch_table.rows
        comparisons = len(common.thresholds) + 2 * len(candidate.thresholds)
        return replace(branch_table, rows=(common, candidate, candidate),
                       shape=(1, branch_table.shape[1], comparisons))
