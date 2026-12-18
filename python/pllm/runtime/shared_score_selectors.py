"""Threshold shares from the score interval's single admitted masked opening."""

from __future__ import annotations

import numpy as np

from .shared_score_fusion_interval import evaluate_interval_batch


def evaluate_score_selectors(
    body: bytes, party: int, bits: int, opened: np.ndarray, changes: tuple[tuple[int, int], ...],
) -> np.ndarray:
    """At each score change, share the bit that the original input crossed it."""
    if not changes:
        return np.empty((*opened.shape, 0), dtype=np.uint64)
    return np.stack(tuple(
        evaluate_interval_batch(body, party, bits, opened, ((threshold, 1),), 1).reshape(opened.shape)
        for threshold, _ in changes
    ), axis=-1)
