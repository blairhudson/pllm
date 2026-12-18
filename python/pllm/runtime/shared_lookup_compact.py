"""Public specialization for exact binary-feedback attention."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from .shared_attention_group import _EqualFeedbackAttentionGroup
from .shared_attention_bounds import score_coefficient
from .shared_attention_reuse import PrefixAttentionRows
from .shared_embedding_precompute import _PublicEmbeddingPrecompute
from .shared_mpc import SharedMPCError
from .shared_score_fusion import ScoreFloorFusion

if TYPE_CHECKING:
    from .shared_feedback import BinaryFeedbackPlan


@dataclass(frozen=True, slots=True)
class _PublicFeedbackScores:
    """One exponential per head, certified for all four embedding pairs."""

    values: tuple[int, ...]
    aggregate_equal_scores: bool = False

    @classmethod
    def certify(
        cls, feedback: BinaryFeedbackPlan, *, aggregate_equal_scores: bool = False,
    ) -> _PublicFeedbackScores | None:
        if type(aggregate_equal_scores) is not bool:
            raise SharedMPCError("equal feedback score aggregation flag must be Boolean")
        # The sustained runner commits the prompt once, then only embedding
        # rows at this layer. Both candidates and either selected row come
        # from the same two-element public set.
        first = feedback.layers[0]
        attention = first.attention
        scale = attention.scale
        projected = _PublicEmbeddingPrecompute.compile(feedback.embeddings, first).qkv
        coefficient = score_coefficient(scale, attention.width)
        raw_bound = attention.fused_raw_bound(first.bounds[0], first.bounds[0])
        width = attention.width
        query_end = attention.query_heads * width
        repeats = attention.query_heads // attention.kv_heads
        values = []
        for head in range(attention.query_heads):
            q_start = head * width
            k_start = query_end + (head // repeats) * width
            raws = tuple(sum(q * k for q, k in zip(
                query[q_start:q_start + width], key[k_start:k_start + width], strict=True,
            )) for query in projected for key in projected)
            if any(abs(raw) > raw_bound for raw in raws):
                raise SharedMPCError("public feedback pair exceeds the certified raw score range")
            exponential = {scale + (raw // scale) * coefficient // scale for raw in raws}
            if len(exponential) != 1:
                return None
            values.append(exponential.pop())
        return cls(tuple(values), aggregate_equal_scores)

    def slot(self, original: ScoreFloorFusion) -> ScoreFloorFusion:
        """Later steps retain exactly the score against the initial prompt in each query."""
        batch, heads, queries, keys = original.shape
        if (batch, heads, queries) != (1, len(self.values), 3) or keys < 4 or not original.reuse_rows:
            raise SharedMPCError("public feedback score slot has incompatible causal geometry")
        proof = hashlib.sha256(repr((original.operation_id, original.fingerprint, self.values)).encode()).hexdigest()
        return replace(original, operation_id=f"score.feedback.{proof}",
                       shape=(batch, heads, 1, queries), reuse_rows=False)

    def expand(self, prompt_column: np.ndarray, layout: PrefixAttentionRows, party: int) -> np.ndarray:
        if party == 0:
            constants = np.array(self.values, dtype=np.uint64)[None, :, None, None]
            values = constants * layout.active()[None, None, :, :]
        else:
            values = np.zeros((1, len(self.values), 3, layout.key_tokens), dtype=np.uint64)
        values[..., 0] = prompt_column[:, :, 0, :]
        return values

    def group(self, layout: PrefixAttentionRows) -> _EqualFeedbackAttentionGroup | None:
        if self.aggregate_equal_scores:
            if layout.key_tokens < 4:
                raise SharedMPCError("grouped feedback attention requires committed prompt and feedback rows")
            return _EqualFeedbackAttentionGroup(layout, self.values)
        return None
