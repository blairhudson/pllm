"""Public certificates for history-independent serial vocabulary feedback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .shared_attention import _ScoreBounds
from .shared_embedding_precompute import _PublicEmbeddingPrecompute
from .shared_mpc import SharedMPCError
from .shared_qkv_bounds import Box, _clip, _dot, _layer_tail, _linear, _normalize

if TYPE_CHECKING:
    from .shared_layer import SharedLayerPlan


@dataclass(frozen=True, slots=True)
class VocabularyReuseStep:
    """Per-candidate integer enclosures, in public token-ID and lane order."""

    position: int
    layer_output: tuple[Box, ...]
    next_qkv: tuple[Box, ...]

    @property
    def layer_output_table(self) -> tuple[tuple[int, ...], ...] | None:
        """Exact residual table, only when every candidate's whole row is known."""
        if any(lo != hi for row in self.layer_output for lo, hi in row):
            return None
        return tuple(tuple(lo for lo, _ in row) for row in self.layer_output)

    @property
    def qkv_lanes(self) -> tuple[int, ...]:
        """Lanes that can use one public selection table for every private token."""
        return tuple(
            lane for lane, bounds in enumerate(zip(*self.next_qkv, strict=True))
            if all(lo == hi for lo, hi in bounds)
        )

    @property
    def qkv_table(self) -> tuple[tuple[int, ...], ...]:
        """Exact next-layer QKV words for ``qkv_lanes``, in public token-ID order."""
        lanes = self.qkv_lanes
        return tuple(tuple(row[lane][0] for lane in lanes) for row in self.next_qkv)


@dataclass(slots=True)
class _CandidateHead:
    prompt_scores: range
    prompt_values: Box
    current_score: int
    current_value: np.ndarray
    history_scores: np.ndarray
    history_lo: np.ndarray
    history_hi: np.ndarray

    def attended(
        self, *, context: int, origin: int, inverse: np.ndarray, scale: int, probability: int,
    ) -> Box:
        history = context - 2
        min_score, max_score = int(self.history_scores[0]), int(self.history_scores[-1])
        value_lo, value_hi = (np.array(words, dtype=np.int64) for words in zip(*self.prompt_values, strict=True))
        bounds = []
        for prompt_score in self.prompt_scores:
            base = self.current_score + prompt_score
            if history:
                totals = np.arange(history * min_score, history * max_score + 1, dtype=np.int64)
                rest = totals[:, None] - self.history_scores
                feasible = (rest >= (history - 1) * min_score) & (rest <= (history - 1) * max_score)
                active = feasible.any(axis=1)
                totals, feasible = totals[active], feasible[active]
            else:
                totals = np.array([0], dtype=np.int64)
            indices = base - origin + totals
            if indices[0] < 0 or indices[-1] >= inverse.size:
                raise SharedMPCError("vocabulary reuse exceeds the enumerated reciprocal domain")
            inv = inverse[indices, None]
            prompt_weight = prompt_score * inv // scale
            current = (self.current_score * inv // scale) * self.current_value
            lo, hi = current + prompt_weight * value_lo, current + prompt_weight * value_hi
            if history:
                # Every old token can be any candidate. Given this sum of old
                # scores, discard a score only if the remaining tokens cannot
                # supply the rest. The inverse stays common to every term.
                weights = (inv * self.history_scores // scale)[..., None]
                include = feasible[..., None]
                lo += history * np.min(weights * self.history_lo, axis=1, where=include, initial=1 << 62)
                hi += history * np.max(weights * self.history_hi, axis=1, where=include, initial=-(1 << 62))
            lower = (lo.min(axis=0) // probability).tolist()
            upper = (hi.max(axis=0) // probability).tolist()
            bounds.append(tuple(zip(lower, upper, strict=True)))
        return tuple(
            (min(lo for lo, _ in lane), max(hi for _, hi in lane))
            for lane in zip(*bounds, strict=True)
        )


def _candidate_heads(
    projected: np.ndarray, prompt: Box, layer: SharedLayerPlan, score_bound: _ScoreBounds,
) -> tuple[tuple[_CandidateHead, ...], ...]:
    attention = layer.attention
    width, scale = attention.width, attention.scale
    query_end = attention.query_heads * width
    key_end = query_end + attention.kv_heads * width

    def exponential(raw: int | np.ndarray) -> int | np.ndarray:
        score = (raw // scale) * score_bound.coefficient // scale
        return scale + score + score**2 // (2 * scale)

    heads = []
    for head in range(attention.query_heads):
        kv = head // (attention.query_heads // attention.kv_heads)
        key_start, value_start = query_end + kv * width, key_end + kv * width
        keys = projected[:, key_start:key_start + width]
        values = projected[:, value_start:value_start + width]
        prompt_keys = prompt[key_start:key_start + width]
        prompt_values = prompt[value_start:value_start + width]
        candidates = []
        for choice, query in enumerate(projected[:, head * width:(head + 1) * width]):
            # Score bounds provide the signed ring gap for these two floors.
            scores = exponential(keys @ query)
            alphabet, inverse = np.unique(scores, return_inverse=True)
            value_shape = (alphabet.size, width)
            lows = np.full(value_shape, 1 << 62, dtype=np.int64)
            highs = np.full(value_shape, -(1 << 62), dtype=np.int64)
            np.minimum.at(lows, inverse, values)
            np.maximum.at(highs, inverse, values)
            lo, hi = map(exponential, _dot(prompt_keys, query.tolist()))
            candidates.append(_CandidateHead(
                range(lo, hi + 1), prompt_values, int(scores[choice]), values[choice], alphabet, lows, highs,
            ))
        heads.append(candidates)
    return tuple(zip(*heads, strict=True))


def certify_vocabulary_reuse(
    first: SharedLayerPlan, second: SharedLayerPlan, embeddings: np.ndarray, *, decisions: int,
) -> tuple[VocabularyReuseStep | None, ...]:
    """Audit two serial layers using public inputs only, with no execution changes.

    Position zero contains a private prompt and is intentionally ineligible.
    Every continued position covers any prompt within the first signed input
    bound and every prior token ID independently, including histories greedy
    feedback would never produce. A non-singleton bound confers no reuse right.
    This is an audit of exact arithmetic, not a runtime plan or session
    admission. In particular, a certificate for an output does not replace
    the layer's obligation to append the original KV.
    """
    attention = first.attention
    if (type(decisions) is not int or not 1 <= decisions <= min(first.capacity, second.capacity)
            or second.input_bound < first.output_bound or second.attention.scale != attention.scale
            or second.before_attention.weight.size != first.before_attention.weight.size):
        raise SharedMPCError("vocabulary reuse has incompatible layer contracts")
    if (attention.score_method not in ("standard", "zero_square") or attention.probability_method != "floor"
            or attention.reciprocal_iterations != 4):
        raise SharedMPCError("vocabulary reuse requires serial fixed-point attention with four reciprocal steps")
    if (not isinstance(embeddings, np.ndarray) or embeddings.ndim != 2
            or not 2 <= len(embeddings) <= 1024 or len(embeddings) & (len(embeddings) - 1)):
        raise SharedMPCError("vocabulary reuse needs 2–1024 power-of-two public rows")
    if any(type(word) is not int for norm in (first.before_mlp, second.before_attention)
           for word in (norm.scale, norm.epsilon, norm.intercept, norm.slope)):
        raise SharedMPCError("vocabulary reuse requires integer normalization parameters")

    table = _PublicEmbeddingPrecompute.compile(embeddings, first)
    projected = np.array(table.qkv, dtype=np.int64)
    normalized, attended_bound, _, _ = first.bounds
    second_normalized = second.bounds[0]
    prompt = ((-first.input_bound, first.input_bound),) * embeddings.shape[1]
    prompt_qkv = _linear(_clip(_normalize(prompt, first.before_attention), normalized), attention.projection)
    projected_bound = attention.projection.output_bound(normalized)
    bounds = _ScoreBounds.build(attention.scale, attention.width, projected_bound, projected_bound)
    if attention.score_method == "zero_square":
        bounds.require_zero_square(attention.scale)
    if decisions == 1:
        return (None,)

    steps = [None]
    candidates = None
    for context in range(2, decisions + 1):
        # Reuse the public reciprocal enumeration of the actual arithmetic.
        # It checks every intermediate against the signed ring and size limits
        # before NumPy evaluates the bounded score and value products.
        (row,) = bounds.lookup(
            batch=1, heads=attention.query_heads, query_tokens=1, key_tokens=context,
            width=attention.width, key_tile_size=attention.key_tile_size, scale=attention.scale,
            probability_scale=attention.probability_scale, value_bound=projected_bound,
            indexed_operation_id="vocabulary.certify.inverse",
        ).rows
        inverse = np.asarray(row.values, dtype=np.int64)
        if inverse.min() < 0:
            raise SharedMPCError("vocabulary reuse requires nonnegative reciprocal words")
        if candidates is None:
            candidates = _candidate_heads(projected, prompt_qkv, first, bounds)

        outputs, qkv_rows = [], []
        for embedding, heads in zip(table.embeddings, candidates, strict=True):
            attended = tuple(
                interval for head in heads for interval in head.attended(
                    context=context, origin=row.origin, inverse=inverse, scale=attention.scale,
                    probability=attention.probability_scale,
                )
            )
            hidden = _layer_tail(first, _clip(attended, attended_bound), embedding)
            norm = _clip(_normalize(hidden, second.before_attention), second_normalized)
            qkv_rows.append(_linear(norm, second.attention.projection))
            outputs.append(hidden)
        steps.append(VocabularyReuseStep(context - 1, tuple(outputs), tuple(qkv_rows)))
    return tuple(steps)
