"""Public first-layer row precomputation for exact feedback."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from .shared_mpc import PartyRuntime, SharedMPCError, SharedTensor

if TYPE_CHECKING:
    from .shared_layer import SharedLayerPlan


@dataclass(frozen=True, slots=True)
class _PublicEmbeddingPrecompute:
    """Immutable outputs of the row-local public exact map."""

    embeddings: tuple[tuple[int, ...], ...]
    qkv: tuple[tuple[int, ...], ...]
    scale: int
    fingerprint: str

    @classmethod
    def compile(cls, embeddings: np.ndarray, layer: SharedLayerPlan) -> _PublicEmbeddingPrecompute:
        norm, attention = layer.before_attention, layer.attention
        matrix = attention.projection
        scale = attention.scale
        if (not isinstance(embeddings, np.ndarray) or embeddings.dtype != np.int64
                or embeddings.ndim != 2 or embeddings.shape[1] != norm.weight.size
                or not (2 <= embeddings.shape[0] <= 256 or embeddings.shape[0] in (512, 1024, 2048))
                or int(embeddings.min()) < -layer.input_bound or int(embeddings.max()) > layer.input_bound
                or any(type(word) is not int for word in (scale, norm.epsilon, norm.intercept, norm.slope))):
            raise SharedMPCError("public embedding rows do not match the exact first-layer contract")
        normalized_bound = layer.bounds[0]
        projected_bound = matrix.output_bound(normalized_bound)
        mean_denominator = scale << (norm.weight.size - 1).bit_length()
        mean_coefficient = round(Fraction(mean_denominator, norm.weight.size))
        weights = norm.weight.tolist()
        coefficients = matrix.coefficients.tolist()
        multipliers = matrix.row_multipliers.tolist()
        candidates = tuple(tuple(row) for row in embeddings.tolist())
        qkv = []
        for row in candidates:
            # The staircase and fused tail are alternate implementations of
            # these same signed floors. Keep each floor at its original scale.
            square_sum = sum(x**2 // scale for x in row)
            statistic = norm.epsilon + square_sum * mean_coefficient // mean_denominator
            inverse = norm.intercept + statistic * norm.slope // scale
            residual = 3 * scale - statistic * (inverse**2 // scale) // scale
            inverse = inverse * residual // (2 * scale)
            normalized = tuple(x * inverse // scale * weight // scale
                               for x, weight in zip(row, weights, strict=True))
            projected = tuple(
                sum(x * coefficient for x, coefficient in zip(normalized, output_weights, strict=True))
                * multiplier // matrix.scale
                for output_weights, multiplier in zip(coefficients, multipliers, strict=True)
            )
            if max(map(abs, normalized)) > normalized_bound or max(map(abs, projected)) > projected_bound:
                raise SharedMPCError("public embedding projection exceeds the first-layer bound")
            qkv.append(projected)
        projected_rows = tuple(qkv)
        commitment = ("shared-embedding-precompute.v1", scale, candidates, projected_rows,
                      attention.query_heads, attention.kv_heads, attention.width)
        fingerprint = hashlib.sha256(repr(commitment).encode()).hexdigest()
        return cls(candidates, projected_rows, scale, fingerprint)

    def share_rows(self, runtime: PartyRuntime, token: SharedTensor) -> tuple[SharedTensor, SharedTensor]:
        """Derive the binary prefix rows from its resident decision bit share."""
        runtime._check(token)
        if len(self.embeddings) != 2 or token.shape != (1, 1, 1) or token.scale != 1:
            raise SharedMPCError("public embedding selection requires a scalar feedback bit share")

        def select(name, rows):
            public = np.asarray(rows, dtype=np.int64).view(np.uint64)
            values = np.zeros((1, 3, public.shape[-1]), dtype=np.uint64)
            values[:, :1] = token.values * (public[1] - public[0])
            if runtime.party == 0:
                values[:, :1] += public[0]
                values[:, 1:] = public
            return SharedTensor(runtime.session_id, name, runtime.party, values, self.scale)

        return select("branches", self.embeddings), select("feedback.qkv", self.qkv)
