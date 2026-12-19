"""Public difference bounds for compact packed split comparisons."""

from typing import TYPE_CHECKING

import numpy as np

from .shared_mpc import SharedMPCError
from .shared_vocabulary_domains import compile_vocabulary_domains
from .shared_wide import PACKED_SPLIT_COMPACT_BITS

if TYPE_CHECKING:
    from .shared_vocabulary import PrivateVocabularyPlan


def compact_split_comparison_bound(head_weight: np.ndarray, *, hidden_bound: int) -> int | None:
    """Return a full-head bound, or keep the 16-bit schedule if it will not fit."""
    domains = compile_vocabulary_domains(head_weight, hidden_bound=hidden_bound)
    # Each distinct pair of rows is separated by one binary subtree boundary.
    # The maximum therefore covers mixed-arity comparisons as well.
    bound = max(domains.level_bounds)
    return bound if bound < 1 << PACKED_SPLIT_COMPACT_BITS else None


def verify_split_comparison_bound(
    vocabulary: "PrivateVocabularyPlan", head_weight: np.ndarray, *, hidden_bound: int,
) -> None:
    claimed = vocabulary.split_comparison_bound
    if claimed is None:
        return
    certified = compact_split_comparison_bound(head_weight, hidden_bound=hidden_bound)
    if certified is None or certified > claimed:
        raise SharedMPCError("compact split comparison bound does not cover the public output head")
