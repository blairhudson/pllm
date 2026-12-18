"""Exact probability aggregation for certified public feedback scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .shared_attention_reuse import PrefixAttentionRows
from .shared_mpc import SharedMPCError


@dataclass(frozen=True, slots=True)
class _EqualFeedbackAttentionGroup:
    layout: PrefixAttentionRows
    exponentials: tuple[int, ...]

    @property
    def score_shape(self) -> tuple[int, int, int, int]:
        return (1, len(self.exponentials), 3, 2)

    def pack_exponential(self, prompt_column: np.ndarray, party: int) -> np.ndarray:
        values = np.zeros(self.score_shape, dtype=np.uint64)
        values[..., 0] = prompt_column[:, :, 0, :]
        if party == 0:
            values[..., 1] = np.asarray(self.exponentials, dtype=np.uint64)[None, :, None]
        return values

    def multiplicities(self) -> np.ndarray:
        keys = self.layout.key_tokens
        return np.array([[1, keys - 2], [1, keys - 1], [1, keys - 1]], dtype=np.int64)

    def sum_values(self, value: np.ndarray) -> np.ndarray:
        # Column zero stays private and separate. The common query omits the
        # padded candidate column; both other queries see the full group.
        grouped = value[..., 1:, :].sum(axis=-2, keepdims=True, dtype=np.uint64)
        grouped[:, :, 0, 0] -= value[:, :, 0, -1]
        return np.concatenate((value[..., :1, :], grouped), axis=-2)

    def schedule(
        self, floors: list, products: dict, *, prefix: str, width: int, key_tile_size: int,
    ) -> tuple[list, dict]:
        """Replace only weighted-attention shapes in an already certified schedule."""
        shape = self.score_shape
        baseline = (*shape[:-1], self.layout.key_tokens)
        probability = f"{prefix}.probability"
        truncate = f"{prefix}.probability_truncate"
        value_prefix = f"{prefix}.value."

        def tiles(score):
            return {
                f"{value_prefix}{index}": (*score[:-1], min(key_tile_size, score[-1] - start), width)
                for index, start in enumerate(range(0, score[-1], key_tile_size))
            }

        floor_shapes = [dims for operation, dims, _ in floors if operation == truncate]
        if (floor_shapes != [baseline] or products.get(probability) != baseline
                or {name: dims for name, dims in products.items() if name.startswith(value_prefix)}
                != tiles(baseline)):
            raise SharedMPCError("grouped feedback attention schedule does not match its baseline")
        grouped_tiles = tiles(shape)
        return (
            [(name, shape if name == truncate else dims, shift) for name, dims, shift in floors],
            {name: shape if name == probability else grouped_tiles.get(name, dims)
             for name, dims in products.items()
             if not name.startswith(value_prefix) or name in grouped_tiles},
        )
