"""Certify continued binary candidate QKV over all prompt and token histories."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .shared_attention import _ScoreBounds
from .shared_attention_reuse import PrefixAttentionRows
from .shared_embedding_precompute import _PublicEmbeddingPrecompute
from .shared_mpc import SharedMPCError
from .shared_qkv_projection import CandidateQKV

if TYPE_CHECKING:
    from .shared_layer import SharedLayerPlan
    from .shared_lookup_compact import _PublicFeedbackScores
    from .shared_mpc import PublicQuantizedMatrix
    from .shared_norm import RMSNormApproximation


Interval = tuple[int, int]
Box = tuple[Interval, ...]


def _times(interval: Interval, coefficient: int) -> Interval:
    start, stop = interval
    return (start * coefficient, stop * coefficient) if coefficient >= 0 else (stop * coefficient, start * coefficient)


def _dot(intervals: Box, coefficients: tuple[int, ...] | list[int]) -> Interval:
    low = high = 0
    for interval, coefficient in zip(intervals, coefficients, strict=True):
        if coefficient:
            start, stop = _times(interval, coefficient)
            low += start
            high += stop
    return low, high


def _linear(intervals: Box, matrix: PublicQuantizedMatrix) -> Box:
    return tuple(
        (low * multiplier // matrix.scale, high * multiplier // matrix.scale)
        for (low, high), multiplier in zip(
            (_dot(intervals, row) for row in matrix.coefficients.tolist()),
            matrix.row_multipliers.tolist(), strict=True,
        )
    )


def _add(left: Box, right: Box) -> Box:
    return tuple((lo + other_lo, hi + other_hi) for (lo, hi), (other_lo, other_hi) in zip(left, right, strict=True))


def _mul(left: Interval, right: Interval) -> Interval:
    corners = tuple(x * y for x in left for y in right)
    return min(corners), max(corners)


def _clip(box: Box, signed_bound: int) -> Box:
    result = tuple((max(low, -signed_bound), min(high, signed_bound)) for low, high in box)
    if any(low > high for low, high in result):
        raise SharedMPCError("public QKV proof contradicts a signed layer bound")
    return result


def _square_energy(box: Box, scale: int) -> Interval:
    low = sum(0 if lo <= 0 <= hi else min(lo * lo, hi * hi) // scale for lo, hi in box)
    high = sum(max(lo * lo, hi * hi) // scale for lo, hi in box)
    return low, high


def _normalize(box: Box, norm: RMSNormApproximation) -> Box:
    scale = norm.scale
    min_sum, max_sum = _square_energy(box, scale)
    table = norm._inverse_staircase(max_sum, compact=True)
    mean = table.mean
    low_index = min_sum * mean.coefficient >> mean.bits
    high_value = table.last
    values = [high_value]
    for threshold, delta in reversed(tuple(zip(table.thresholds, table.differences, strict=True))):
        if threshold <= low_index:
            break
        high_value -= delta
        values.append(high_value)
    inverse = min(values), max(values)
    normalized = []
    for interval, weight in zip(box, norm.weight.tolist(), strict=True):
        low, high = _times(tuple(word // scale for word in _mul(interval, inverse)), weight)
        normalized.append((low // scale, high // scale))
    return tuple(normalized)


def _layer_tail(layer: SharedLayerPlan, attended: Box, embedding: tuple[int, ...]) -> Box:
    scale = layer.attention.scale
    residual = _clip(_add(tuple((word, word) for word in embedding), _linear(attended, layer.output)), layer.bounds[2])
    normalized = _normalize(residual, layer.before_mlp)
    gate = _linear(normalized, layer.mlp.gate_matrix)
    if any(lo < -scale or hi > scale for lo, hi in gate):
        raise SharedMPCError("public feedback proof exceeds the calibrated gate range")
    up = _linear(normalized, layer.mlp.up_matrix)
    # x*(x+2*S) is monotone on the enforced gate range [-S,S].
    activated = tuple(tuple(x * (x + 2 * scale) // (4 * scale) for x in interval) for interval in gate)
    product = tuple((lo // scale, hi // scale) for lo, hi in map(_mul, activated, up))
    return _add(residual, _linear(product, layer.mlp.down_matrix))


def _candidate_attention(
    layer: SharedLayerPlan, stop: int, choice: int, projected: _PublicEmbeddingPrecompute,
    scores: _PublicFeedbackScores, prompt: Box, score_bound: _ScoreBounds,
) -> Box:
    attention = layer.attention
    width, scale, probability_scale = attention.width, attention.scale, attention.probability_scale
    query_end = attention.query_heads * width
    key_end = query_end + attention.kv_heads * width
    candidate = projected.qkv[choice]
    inverse = score_bound.lookup(
        batch=1, heads=attention.query_heads, query_tokens=3, key_tokens=stop, width=width,
        key_tile_size=attention.key_tile_size, scale=scale, probability_scale=probability_scale,
        value_bound=attention.projection.output_bound(layer.bounds[0]), prefix_rows=PrefixAttentionRows(stop),
        indexed_operation_id="qkv.certify.inverse",
    ).rows[-1]
    result = []
    for head, feedback_score in enumerate(scores.values):
        kv_head = head // (attention.query_heads // attention.kv_heads)
        k, v = query_end + kv_head * width, key_end + kv_head * width
        lo, hi = _dot(prompt[k:k + width], candidate[head * width:(head + 1) * width])
        # Fusion has already certified that the square term vanishes.
        exp_min, exp_max = (scale + x // scale * score_bound.coefficient // scale for x in (lo, hi))
        history_score = (stop - 1) * feedback_score
        if exp_min + history_score < inverse.origin or exp_max + history_score >= inverse.origin + len(inverse.values):
            raise SharedMPCError("public QKV proof exceeds the reciprocal domain")
        weights = []
        for prompt_score in range(exp_min, exp_max + 1):
            inverse_word = inverse.values[prompt_score + history_score - inverse.origin]
            weights.append((prompt_score * inverse_word // scale, feedback_score * inverse_word // scale))
        for lane in range(v, v + width):
            word = candidate[lane]
            history = [row[lane] for row in projected.qkv]
            # The candidate contributes once; all other non-prompt keys may
            # independently be either embedding, including the common row.
            values = word + (stop - 2) * min(history), word + (stop - 2) * max(history)
            terms = []
            for prompt_weight, feedback_weight in weights:
                prompt_lo, prompt_hi = _times(prompt[lane], prompt_weight)
                history_lo, history_hi = _times(values, feedback_weight)
                terms.append((prompt_lo + history_lo, prompt_hi + history_hi))
            result.append((min(lo for lo, _ in terms) // probability_scale,
                           max(hi for _, hi in terms) // probability_scale))
    return tuple(result)


def certify_feedback_rows(
    first: SharedLayerPlan, second: SharedLayerPlan, decisions: int,
    projected: _PublicEmbeddingPrecompute, scores: _PublicFeedbackScores, *, precompute_layer: bool,
) -> tuple[tuple[CandidateQKV | None, ...], tuple[_PublicEmbeddingPrecompute | None, ...]]:
    """Certify candidate lanes, and optionally a history-independent map for both row lengths."""
    normalized = first.bounds[0]
    attention = first.attention
    projected_bound = attention.projection.output_bound(normalized)
    prompt = _linear(((-normalized, normalized),) * attention.projection.coefficients.shape[1], attention.projection)
    score_bound = _ScoreBounds.build(attention.scale, attention.width, projected_bound, projected_bound)
    score_bound.require_zero_square(attention.scale)
    certificates = [None]
    tables = [None]

    def output(count, choice, embedding):
        attended = _candidate_attention(first, count, choice, projected, scores, prompt, score_bound)
        return _layer_tail(first, attended, embedding)

    for stop in range(4, decisions + 1, 2):
        candidates = []
        rows = []
        tables.append(None)
        try:
            for choice, embedding in enumerate(projected.embeddings):
                hidden = output(stop, choice, embedding)
                rows.append(hidden)
                normalized_box = _clip(_normalize(hidden, second.before_attention), second.bounds[0])
                qkv = _linear(normalized_box, second.attention.projection)
                candidates.append(tuple(lo if lo == hi else None for lo, hi in qkv))
        except SharedMPCError:
            # A conservative interval can exceed the optional proof domain.
            # Keep the ordinary authenticated exact QKV path for this step.
            certificates.append(None)
            continue
        zero, one = candidates
        certificates.append((zero, one) if any(word is not None for word in (*zero, *one)) else None)
        if not precompute_layer or any(lo != hi for row in rows for lo, hi in row):
            continue
        # The common row has one fewer visible key. Prove the same singleton
        # output for either private token, independently of all prior choices.
        try:
            if all(output(stop - 1, i, embedding) == rows[i] for i, embedding in enumerate(projected.embeddings)):
                words = np.array([[lo for lo, _ in row] for row in rows], dtype=np.int64)
                tables[-1] = _PublicEmbeddingPrecompute.compile(words, second)
        except SharedMPCError:
            continue
    return tuple(certificates), tuple(tables) if precompute_layer else ()
