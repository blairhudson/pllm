from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .shared_attention_bounds import score_coefficient
from .shared_attention_capacity import SerialAttentionProbability
from .shared_attention_group import _EqualFeedbackAttentionGroup
from .shared_attention_reuse import PREFIX_ROWS, PrefixAttentionRows
from .shared_contraction import MatrixProduct, multiply_matrix
from .shared_indexed import IndexedLookup, IntervalIndexedLookup
from .shared_lookup_compact import _PublicFeedbackScores
from .shared_mpc import PublicQuantizedMatrix, SharedMPCError, SharedTensor, _bounded_elements
from .shared_party import SharedComputeParty
from .shared_probability import IndexedProbability
from .shared_qkv_projection import CandidateQKV, CompactQKV
from .shared_reciprocal import ReciprocalLookup, build_indexed_reciprocal, check_signed_gap
from .shared_score_lookup import ScoreLookup
from .shared_score_fusion import ScoreFloorFusion, projected_score_raw_bound
from .shared_session import SessionStatus


_LOOKUP_MAX_ATTENTION_ELEMENTS = 16_384


@dataclass(slots=True)
class SharedKVCache:
    session_id: str
    party: int
    maximum_tokens: int
    key: SharedTensor | None = None
    value: SharedTensor | None = None
    _invalidated: bool = field(default=False, init=False, repr=False)

    @property
    def length(self) -> int:
        self._require_valid()
        return 0 if self.key is None else self.key.shape[2]

    def invalidate(self) -> None:
        self.key = self.value = None
        self._invalidated = True

    def _require_valid(self) -> None:
        if self._invalidated:
            raise SharedMPCError("shared KV cache was invalidated")

    def append(
        self, key: SharedTensor, value: SharedTensor, *,
        independent_units: bool = False, position: int | None = None,
    ) -> None:
        length = self.length
        if position is not None and (type(position) is not int or position != length):
            raise SharedMPCError("shared KV cache position is stale or out of order")
        if (
            key.session_id != self.session_id
            or value.session_id != self.session_id
            or key.party != self.party
            or value.party != self.party
        ):
            raise SharedMPCError("KV share belongs to another party or session")
        if key.shape != value.shape or key.values.ndim != 4 or (not independent_units and key.scale != value.scale):
            raise SharedMPCError("KV shares are incompatible")
        if length + key.shape[2] > self.maximum_tokens:
            raise SharedMPCError("shared KV cache token budget exceeded")
        if self.key is None:
            next_key, next_value = key.values.copy(), value.values.copy()
        else:
            assert self.value is not None
            if self.key.scale != key.scale or self.value.scale != value.scale:
                raise SharedMPCError("KV share scale changed within session")
            if self.key.shape[:2] != key.shape[:2] or self.key.shape[3:] != key.shape[3:]:
                raise SharedMPCError("KV share shape changed within session")
            next_key = np.concatenate((self.key.values, key.values), axis=2)
            next_value = np.concatenate((self.value.values, value.values), axis=2)
        self.key = SharedTensor(self.session_id, "kv.key", self.party, next_key, key.scale)
        self.value = SharedTensor(self.session_id, "kv.value", self.party, next_value, value.scale)

    def tensors(self) -> tuple[SharedTensor, SharedTensor]:
        self._require_valid()
        if self.key is None or self.value is None:
            raise SharedMPCError("shared KV cache is empty")
        return self.key, self.value


def _local_tensor(source: SharedTensor, tensor_id: str, values: np.ndarray) -> SharedTensor:
    return SharedTensor(
        source.session_id,
        tensor_id,
        source.party,
        np.ascontiguousarray(values),
        source.scale,
    )


def _initial_inverse(probability_scale: int, query_tokens: int, key_tokens: int) -> np.ndarray:
    counts = np.arange(key_tokens - query_tokens + 1, key_tokens + 1, dtype=np.float64)
    return np.rint(probability_scale / counts).astype(np.int64)[None, None, :, None]


def _initial_inverse_floors(
    initializer: np.ndarray, scale: int, probability_scale: int,
) -> tuple[bool, bool]:
    # Only fold a floor into its public multiplier when every row divides exactly.
    return bool(np.any(initializer % scale)), bool(np.any(initializer % probability_scale))


def _fuse_half_square(bits: int, reduced_rounds: bool) -> bool:
    # Keep ten-bit schedules usable with pure FSS and avoid crossing the
    # short-comparison threshold for the hybrid backend.
    return reduced_rounds and bits != 10


_INDEXED_RECIPROCALS = ("indexed", "indexed_interval")


def _validate_reciprocal_method(method: str, iterations: int) -> None:
    if method not in ("newton", "lookup", *_INDEXED_RECIPROCALS):
        raise ValueError("attention reciprocal method is unsupported")
    if method != "newton" and iterations != 4:
        raise ValueError("attention reciprocal lookup requires four Newton refinements")


_SCORE_LOOKUPS = ("raw", "after_first_floor")


def _validate_score_method(method: str) -> None:
    if method not in ("standard", "zero_square", "fusion", *_SCORE_LOOKUPS):
        raise ValueError("attention score method is unsupported")


_FEEDBACK_ENCODINGS = {"packed_feedback": "packed_point", "boolean_feedback": "boolean_selectors"}
SCORE_FUSION_ENCODINGS = ("interval", *_FEEDBACK_ENCODINGS.values(), *_FEEDBACK_ENCODINGS)
_SERIAL_BOOLEAN_ENCODING = "boolean_serial"
_SERIAL_PAIRED_ENCODING = "boolean_paired_serial"
_SERIAL_CARRY_ENCODING = "boolean_carry_serial"
_SERIAL_SEEDED_CARRY_ENCODING = "serial_seeded_carry_selectors"
_SERIAL_SCORE_ENCODINGS = {
    _SERIAL_BOOLEAN_ENCODING: "boolean_selectors",
    _SERIAL_PAIRED_ENCODING: "boolean_paired_selectors",
    _SERIAL_CARRY_ENCODING: "boolean_carry_selectors",
    _SERIAL_SEEDED_CARRY_ENCODING: "boolean_seeded_carry_selectors",
}


def _validate_probability_method(method: str, reciprocal_method: str, score_method: str, encoding: str) -> None:
    if (encoding not in ("interval", *_FEEDBACK_ENCODINGS.values(), *_SERIAL_SCORE_ENCODINGS.values())
            or (encoding != "interval" and score_method != "fusion")):
        raise SharedMPCError("score fusion encoding requires a supported fusion method")
    indexed = method in ("indexed_vector", "serial_indexed")
    if encoding in _SERIAL_SCORE_ENCODINGS.values() and not indexed:
        raise SharedMPCError("Boolean score selectors require indexed probability")
    if method not in ("floor", "indexed_vector", "serial_indexed") or (
        indexed and (reciprocal_method != "indexed" or score_method != "fusion")
    ):
        raise SharedMPCError("indexed probability requires indexed reciprocal and score fusion")


def _score_fusion_options(encoding: str, probability_method: str) -> dict:
    options = {}
    if encoding != "interval":
        options["encoding"] = encoding
    if probability_method in ("indexed_vector", "serial_indexed"):
        options["selector_outputs"] = True
    return options


@dataclass(frozen=True, slots=True)
class _ScoreBounds:
    raw: int
    coefficient: int
    scaled: int
    score: int
    square: int
    half_square: int
    exponential: int

    @classmethod
    def build(cls, scale: int, width: int, query_bound: int, key_bound: int) -> _ScoreBounds:
        return cls.from_raw(scale, width, query_bound * key_bound * width)

    @classmethod
    def from_raw(cls, scale: int, width: int, raw: int) -> _ScoreBounds:
        coefficient = score_coefficient(scale, width)
        scaled = (raw // scale + 1) * coefficient
        score = scaled // scale + 1
        square = score**2
        half_square = (square // scale + 1) * (scale // 2)
        exponential = scale + score + half_square // scale + 1
        return cls(raw, coefficient, scaled, score, square, half_square, exponential)

    def require_zero_square(self, scale: int) -> None:
        for bound in (self.raw, self.scaled, self.square, self.half_square):
            check_signed_gap(bound)
        if self.score > scale // 2:
            raise SharedMPCError("attention score bound exceeds polynomial approximation range")
        # Both exact schedules compute floor(score**2 / (2*S)).
        # Keep the existing conservative bounds for all remaining arithmetic.
        if self.square >= 2 * scale:
            raise SharedMPCError("attention zero_square requires a square bound strictly below 2*S")

    def lookup(
        self, *, batch: int, heads: int, query_tokens: int, key_tokens: int, width: int,
        key_tile_size: int, scale: int, probability_scale: int, value_bound: int,
        prefix_rows: PrefixAttentionRows | None = None, indexed_operation_id: str | None = None,
    ) -> ReciprocalLookup | IndexedLookup:
        if prefix_rows is not None:
            # Certify the original two-lane envelope, including the public
            # Newton initializer at key_tokens - 1 and all admission limits.
            batch, query_tokens = 2, 2
        if not 0 < query_tokens <= key_tokens <= probability_scale or min(batch, heads, width) <= 0:
            raise SharedMPCError("reciprocal lookup attention geometry is invalid")
        if self.score > scale // 2:
            raise SharedMPCError("attention score bound exceeds polynomial approximation range")
        _bounded_elements((batch, heads, query_tokens, key_tokens), _LOOKUP_MAX_ATTENTION_ELEMENTS)
        _bounded_elements(
            (batch, heads, query_tokens, min(key_tile_size, key_tokens), width), _LOOKUP_MAX_ATTENTION_ELEMENTS,
        )
        weighted_probability = self.exponential * (2 * probability_scale + 2)
        for bound in (self.raw, self.scaled, self.square, self.half_square, weighted_probability,
                      (weighted_probability // scale + 1) * value_bound * key_tokens):
            check_signed_gap(bound)
        if probability_scale.bit_length() > 63:
            raise SharedMPCError("reciprocal lookup probability shift is unsupported")

        # Both score floors are monotone, as is x + floor(x*x/(2*S))
        # over the enforced interval [-S/2, S/2]. This holds for both
        # the original and fused half-square schedules.
        low = ((-self.raw // scale) * self.coefficient) // scale
        high = ((self.raw // scale) * self.coefficient) // scale
        certificate = dict(
            batch=batch, heads=heads, query_tokens=query_tokens, key_tokens=key_tokens,
            scale=scale, probability_scale=probability_scale, exponential_bound=self.exponential,
            offset_min=low + low**2 // (2 * scale), offset_max=high + high**2 // (2 * scale),
        )
        if indexed_operation_id is not None:
            return build_indexed_reciprocal(
                operation_id=indexed_operation_id, reuse_attention=prefix_rows is not None, **certificate,
            )
        lookup = ReciprocalLookup.build(**certificate)
        return lookup if prefix_rows is None else prefix_rows.reciprocal(lookup)


def _score_lookup(
    shape: tuple[int, int, int, int], scale: int, bounds: _ScoreBounds,
    method: str, prefix_rows: PrefixAttentionRows | None,
) -> ScoreLookup:
    if prefix_rows is not None:
        # One synthetic lookup row covers exactly the public visible positions.
        shape = (*shape[:2], 1, shape[2] * shape[3] - 1)
    return ScoreLookup(shape, scale, bounds.coefficient, bounds.raw, method)


def _key_rows(values: np.ndarray, start: int, stop: int, shape: tuple[int, ...]) -> np.ndarray:
    if values.ndim == 4:
        values = values[:, :, None]
    return np.broadcast_to(values[..., start:stop, :], shape)


def _attention_product(
    score_shape: tuple[int, ...], kv_heads: int, width: int, *, scores: bool,
) -> MatrixProduct:
    batch, query_heads, query_tokens, key_tokens = score_shape
    # The matrix rows contain all query rows from the KV head's query group.
    rows = query_heads // kv_heads * query_tokens
    contracted, columns = (width, key_tokens) if scores else (key_tokens, width)
    return MatrixProduct((batch, kv_heads), rows, contracted, columns)


class NetworkSharedAttention:
    """Causal polynomial attention that never opens scores or KV state."""

    def __init__(
        self,
        party: SharedComputeParty,
        *,
        scale: int,
        prefix: str,
        reciprocal_iterations: int = 4,
        probability_scale: int = 1 << 24,
        key_tile_size: int = 64,
        reduced_rounds: bool = False,
        reciprocal_method: str = "newton",
        score_method: str = "standard",
        fused_raw_bound: int | None = None,
        score_fusion_encoding: str = "interval",
        probability_method: str = "floor",
        contracted_products: bool = False,
        _compact_indexed: bool = False,
        _public_feedback_scores: _PublicFeedbackScores | None = None,
        _prune_certified_qk: bool = False,
    ) -> None:
        if scale < 2 or scale & (scale - 1):
            raise ValueError("attention scale must be a power of two of at least two")
        if not prefix:
            raise ValueError("attention operation prefix cannot be empty")
        if reciprocal_iterations < 1:
            raise ValueError("attention reciprocal needs at least one refinement")
        if probability_scale < scale or probability_scale & (probability_scale - 1):
            raise ValueError("attention probability scale must be a power of two at least scale")
        if key_tile_size <= 0 or key_tile_size > 4096:
            raise ValueError("attention key tile size is invalid")
        if type(reduced_rounds) is not bool:
            raise ValueError("attention reduced_rounds must be a boolean")
        if type(contracted_products) is not bool or (
            contracted_products and party.truncation_method == "probabilistic"
        ):
            raise SharedMPCError("contracted attention requires exact truncation")
        _validate_reciprocal_method(reciprocal_method, reciprocal_iterations)
        _validate_score_method(score_method)
        _validate_probability_method(probability_method, reciprocal_method, score_method, score_fusion_encoding)
        if score_method != "standard" and party.truncation_method == "probabilistic":
            raise SharedMPCError(f"attention {score_method} requires exact truncation")
        if reciprocal_method != "newton" and party.truncation_method == "probabilistic":
            raise SharedMPCError("attention reciprocal lookup requires exact truncation")
        if reduced_rounds and party.truncation_method == "probabilistic":
            raise SharedMPCError("reduced-round attention requires exact truncation")
        if (_public_feedback_scores is not None and _public_feedback_scores.aggregate_equal_scores
                and (not _compact_indexed or score_method != "fusion" or reciprocal_method != "indexed")):
            raise SharedMPCError("grouped feedback attention requires compact score and reciprocal lookups")
        if type(_prune_certified_qk) is not bool or (_prune_certified_qk and (
            _public_feedback_scores is None or not _compact_indexed
            or score_method != "fusion" or reciprocal_method != "indexed"
        )):
            raise SharedMPCError("prompt QK pruning requires certified compact feedback scores")
        if probability_method != "floor" and _public_feedback_scores is not None:
            raise SharedMPCError("indexed probability requires private per-entry score fusion")
        self.party = party
        self.scale = scale
        self.prefix = prefix
        self.reciprocal_iterations = reciprocal_iterations
        self.probability_scale = probability_scale
        self.key_tile_size = key_tile_size
        self.reduced_rounds = reduced_rounds
        self.reciprocal_method = reciprocal_method
        self.score_method = score_method
        self.fused_raw_bound = fused_raw_bound
        self.score_fusion_encoding = score_fusion_encoding
        self.probability_method = probability_method
        self.contracted_products = contracted_products
        self._compact_indexed = _compact_indexed
        self._public_feedback_scores = _public_feedback_scores
        self._prune_certified_qk = _prune_certified_qk

    @staticmethod
    def _causal_mask(query_tokens: int, key_tokens: int) -> np.ndarray:
        if query_tokens <= 0 or key_tokens < query_tokens:
            raise SharedMPCError("causal attention dimensions are invalid")
        past = key_tokens - query_tokens
        query = np.arange(query_tokens)[:, None]
        key = np.arange(key_tokens)[None, :]
        return (key <= past + query).astype(np.int64)

    def _initial_inverse(self, *, past: int, query_tokens: int) -> np.ndarray:
        return _initial_inverse(self.probability_scale, query_tokens, past + query_tokens)

    async def run(
        self,
        query: SharedTensor,
        key: SharedTensor,
        value: SharedTensor,
        *,
        query_bound: int,
        key_bound: int,
        value_bound: int,
        prefix_rows: PrefixAttentionRows | None = None,
    ) -> SharedTensor:
        if query.scale != self.scale or key.scale != self.scale or value.scale != self.scale:
            raise SharedMPCError("attention share scale mismatch")
        if (query.values.ndim != 4 or key.values.ndim != (4 if prefix_rows is None else 5)
                or value.shape != key.shape):
            raise SharedMPCError("attention shares must be [batch, heads, tokens, width]"
                                 " with an extra query axis for reused prefix KV")
        if query.shape[0] != key.shape[0] or query.shape[3] != key.shape[-1]:
            raise SharedMPCError("attention query and KV shapes are incompatible")
        if min(query_bound, key_bound, value_bound) <= 0:
            raise SharedMPCError("attention signed bounds must be positive")
        batch, heads, query_tokens, width = query.shape
        key_tokens = key.shape[-2]
        if prefix_rows is not None and (
            (batch, query_tokens) != PREFIX_ROWS or key.shape[2:-1] != (query_tokens, prefix_rows.key_tokens)
            or self.party.truncation_method == "probabilistic"
        ):
            raise SharedMPCError("reused prefix attention requires its three-row geometry and exact truncation")
        if self.contracted_products and prefix_rows is not None:
            raise SharedMPCError("contracted attention requires ordinary KV rows")
        if key_tokens > self.probability_scale:
            raise SharedMPCError("attention context exceeds probability precision")
        kv_heads = key.shape[1]
        if heads % kv_heads:
            raise SharedMPCError("query heads must be divisible by KV heads")
        zero_square = self.score_method in ("zero_square", "fusion")
        if (self.score_method != "standard" or self.reciprocal_method != "newton") and any(
            type(bound) is not int for bound in (query_bound, key_bound, value_bound)
        ):
            method = f"attention {self.score_method}" if self.score_method != "standard" else "reciprocal lookup"
            raise SharedMPCError(f"{method} requires integer signed bounds")
        serial_probability = self.probability_method == "serial_indexed"
        if serial_probability:
            if prefix_rows is not None or query_tokens != 1 or self.fused_raw_bound is None:
                raise SharedMPCError("serial indexed probability requires one causal query and a certified raw bound")
            bounds = _ScoreBounds.from_raw(self.scale, width, self.fused_raw_bound)
        else:
            bounds = _ScoreBounds.build(self.scale, width, query_bound, key_bound)
        if zero_square:
            bounds.require_zero_square(self.scale)
        fusion = None
        if self.score_method == "fusion":
            if self.party.score_fusion is None:
                raise SharedMPCError("score fusion requires admitted material")
            if prefix_rows is None and not serial_probability and (
                self.score_fusion_encoding != "interval" or self.probability_method != "floor"
            ):
                raise SharedMPCError("serial score fusion requires interval scores and ordinary probability floors")
            if prefix_rows is not None and self.fused_raw_bound is None:
                raise SharedMPCError("reused score fusion requires a certified raw bound")
            fusion = ScoreFloorFusion(
                f"{self.prefix}.score_fusion", (batch, heads, query_tokens, key_tokens),
                self.scale, bounds.coefficient, bounds.raw if prefix_rows is None else self.fused_raw_bound,
                reuse_rows=prefix_rows is not None,
                **_score_fusion_options(self.score_fusion_encoding, self.probability_method),
            )
            if self._public_feedback_scores is not None:
                fusion = self._public_feedback_scores.slot(fusion)
            self.party.score_fusion.check(fusion)
        score_table = None
        if self.score_method in _SCORE_LOOKUPS:
            score_table = _score_lookup(
                (batch, heads, query_tokens, key_tokens), self.scale, bounds, self.score_method, prefix_rows,
            )
            score_table.check_peer(self.party, prefix=self.prefix)
        lookup = None
        if self.reciprocal_method != "newton":
            lookup = bounds.lookup(
                batch=batch, heads=heads, query_tokens=query_tokens, key_tokens=key_tokens, width=width,
                key_tile_size=self.key_tile_size, scale=self.scale, probability_scale=self.probability_scale,
                value_bound=value_bound, prefix_rows=prefix_rows,
                indexed_operation_id=(
                    f"{self.prefix}.inverse_indexed" if self.reciprocal_method in _INDEXED_RECIPROCALS else None
                ),
            )
            if isinstance(lookup, IndexedLookup):
                if serial_probability:
                    lookup = SerialAttentionProbability.build(self.prefix, fusion, lookup, value_bound=value_bound)
                    if lookup.lookup is not None:
                        self.party.check_indexed_lookup(lookup.lookup)
                elif self.probability_method == "indexed_vector":
                    lookup = IndexedProbability.from_reciprocal(
                        lookup, alphabet=fusion.score_alphabet, prefix=self.prefix, positions=prefix_rows,
                    )
                elif self._compact_indexed or self.reciprocal_method == "indexed_interval":
                    lookup = IntervalIndexedLookup.from_dense(lookup)
                if not serial_probability:
                    self.party.check_indexed_lookup(lookup.lookup if isinstance(lookup, IndexedProbability) else lookup)
            else:
                lookup.check_peer(self.party, f"{self.prefix}.inverse_lookup")
        if heads != kv_heads and not self.contracted_products:
            repeats = heads // kv_heads
            key = _local_tensor(
                key, f"{self.prefix}.key_groups", np.repeat(key.values, repeats, axis=1)
            )
        runtime = self.party.runtime
        bits = self.scale.bit_length() - 1

        # The certified fusion slot only consumes the private prompt column.
        # Keep full context geometry for reciprocal and value arithmetic.
        qk_columns = 1 if self._prune_certified_qk else key_tokens
        score_chunks = []
        for index, start in enumerate(range(0, qk_columns, self.key_tile_size)):
            stop = min(start + self.key_tile_size, qk_columns)
            if self.contracted_products:
                shape = (batch, heads, query_tokens, stop - start)
                spec = _attention_product(shape, kv_heads, width, scores=True)
                query_rows = _local_tensor(query, query.tensor_id, query.values.reshape(spec.left_shape))
                key_rows = _local_tensor(key, key.tensor_id, key.values[..., start:stop, :].swapaxes(-1, -2))
                score = await multiply_matrix(self.party, query_rows, key_rows, f"{self.prefix}.qk.{index}", spec)
                score_chunks.append(score.values.reshape(shape))
                continue
            q_values = np.broadcast_to(
                query.values[:, :, :, None, :],
                (batch, heads, query_tokens, stop - start, width),
            )
            k_values = _key_rows(key.values, start, stop, q_values.shape)
            q_expanded = _local_tensor(query, f"{self.prefix}.query_expanded.{index}", q_values)
            k_expanded = _local_tensor(key, f"{self.prefix}.key_expanded.{index}", k_values)
            operation = (prefix_rows.prompt_qk_operation(self.prefix) if self._prune_certified_qk
                         else f"{self.prefix}.qk.{index}")
            products = await self.party.multiply(q_expanded, k_expanded, operation)
            score_chunks.append(runtime.sum_axis(products, -1, f"{self.prefix}.score_sum.{index}").values)
        scores = _local_tensor(
            query,
            f"{self.prefix}.score_sum",
            np.concatenate(score_chunks, axis=-1),
        )
        active = None if prefix_rows is None else prefix_rows.active()
        equal_group = None
        selectors = None
        if fusion is not None:
            if isinstance(lookup, (IndexedProbability, SerialAttentionProbability)):
                exponential, selectors = await self.party.score_fusion.evaluate_with_selectors(fusion, scores)
            elif self._public_feedback_scores is None:
                exponential = await self.party.score_fusion.evaluate(fusion, scores)
            else:
                prompt = _local_tensor(scores, scores.tensor_id, scores.values[..., :1].swapaxes(-1, -2))
                result = await self.party.score_fusion.evaluate(fusion, prompt)
                equal_group = self._public_feedback_scores.group(prefix_rows)
                values = (
                    self._public_feedback_scores.expand(result.values, prefix_rows, runtime.party)
                    if equal_group is None else equal_group.pack_exponential(result.values, runtime.party)
                )
                exponential = _local_tensor(result, result.tensor_id, values)
        elif score_table is None:
            exponential = await self._polynomial(scores, bounds, bits, active=active)
        elif active is None:
            exponential = await score_table.evaluate(self.party, scores, prefix=self.prefix)
        else:
            packed = _local_tensor(scores, scores.tensor_id, scores.values[..., active][:, :, None])
            result = await score_table.evaluate(self.party, packed, prefix=self.prefix)
            values = np.zeros(scores.shape, dtype=np.uint64)
            values[..., active] = result.values[:, :, 0]
            exponential = _local_tensor(result, result.tensor_id, values)
        return await self._weighted_sum(
            exponential, value, bounds, value_bound, lookup, prefix_rows=prefix_rows, equal_group=equal_group,
            selectors=selectors, kv_heads=kv_heads,
        )

    async def _polynomial(
        self, scores: SharedTensor, bounds: _ScoreBounds, bits: int, *, active: np.ndarray | None = None,
    ) -> SharedTensor:
        runtime = self.party.runtime
        scores = await self.party.truncate(
            scores,
            f"{self.prefix}.score_truncate",
            bits=bits,
            signed_bound=bounds.raw,
        )
        scores = runtime.mul_public(scores, bounds.coefficient, f"{self.prefix}.score_scale")
        scores = runtime.reinterpret_scale(
            scores, self.scale * self.scale, f"{self.prefix}.score_scaled"
        )
        scores = await self.party.truncate(
            scores,
            f"{self.prefix}.scale_truncate",
            bits=bits,
            signed_bound=bounds.scaled,
        )
        if bounds.score > self.scale // 2:
            raise SharedMPCError("attention score bound exceeds polynomial approximation range")
        mask = self._causal_mask(*scores.shape[-2:]) if active is None else active.astype(np.int64)
        mask = mask[None, None, :, :]
        scores = runtime.mul_public_tensor(scores, mask, f"{self.prefix}.causal_score")

        exponential = scores
        if self.score_method != "zero_square":
            score_square = await self.party.multiply(scores, scores, f"{self.prefix}.square")
            if _fuse_half_square(bits, self.reduced_rounds):
                # floor(floor(square / S) / 2) = floor(square / (2*S)).
                check_signed_gap(bounds.half_square)
                half_square = await self.party.truncate(
                    score_square, f"{self.prefix}.half_truncate",
                    bits=bits + 1, signed_bound=bounds.square,
                )
                half_square = runtime.reinterpret_scale(
                    half_square, self.scale, f"{self.prefix}.half_scaled"
                )
            else:
                score_square = await self.party.truncate(
                    score_square, f"{self.prefix}.square_truncate", bits=bits, signed_bound=bounds.square,
                )
                half_square = runtime.mul_public(
                    score_square, self.scale // 2, f"{self.prefix}.half_square"
                )
                half_square = runtime.reinterpret_scale(
                    half_square, self.scale * self.scale, f"{self.prefix}.half_scaled"
                )
                half_square = await self.party.truncate(
                    half_square, f"{self.prefix}.half_truncate", bits=bits, signed_bound=bounds.half_square,
                )
            exponential = runtime.add(scores, half_square, f"{self.prefix}.exponential_terms")
        return runtime.add_public(
            exponential, mask * self.scale, f"{self.prefix}.exponential"
        )

    async def _weighted_sum(
        self, exponential: SharedTensor, value: SharedTensor, bounds: _ScoreBounds,
        value_bound: int, lookup: ReciprocalLookup | IndexedLookup | IndexedProbability | SerialAttentionProbability | None, *,
        prefix_rows: PrefixAttentionRows | None,
        equal_group: _EqualFeedbackAttentionGroup | None = None,
        selectors: SharedTensor | None = None,
        kv_heads: int,
    ) -> SharedTensor:
        runtime = self.party.runtime
        bits = self.scale.bit_length() - 1
        probability_bits = self.probability_scale.bit_length() - 1
        key_tokens, width = value.shape[-2:]
        if isinstance(lookup, SerialAttentionProbability) and lookup.lookup is None:
            return await lookup.singleton_value(self.party, value, selectors, value_bound=value_bound)
        denominator_terms = exponential
        if not self.contracted_products and exponential.shape[1] != kv_heads:
            value = _local_tensor(
                value, f"{self.prefix}.value_groups", np.repeat(value.values, exponential.shape[1] // kv_heads, axis=1)
            )
        if equal_group is not None:
            denominator_terms = runtime.mul_public_tensor(
                exponential, equal_group.multiplicities(), f"{self.prefix}.denominator_terms",
            )
        denominator = runtime.sum_axis(denominator_terms, -1, f"{self.prefix}.denominator", keepdims=True)
        inverse_bound = 2 * self.probability_scale + 2
        if isinstance(lookup, SerialAttentionProbability):
            probability = await lookup.evaluate(
                self.party, denominator, selectors, contracted=self.contracted_products,
            )
        elif isinstance(lookup, IndexedProbability):
            probability = await lookup.evaluate(self.party, denominator, selectors)
        else:
            if lookup is None:
                inverse = await self._newton_inverse(
                    denominator, bounds.exponential * key_tokens, key_tokens, prefix_rows=prefix_rows,
                )
            elif isinstance(lookup, IndexedLookup):
                inverse = await self.party.lookup_indexed(denominator, lookup)
            else:
                inverse = await lookup.evaluate(self.party, denominator, prefix=self.prefix)
            inverse = runtime.broadcast_last(inverse, exponential.shape[-1], f"{self.prefix}.inverse_broadcast")
            probability = await self.party.multiply(exponential, inverse, f"{self.prefix}.probability")
            probability = await self.party.truncate(
                probability, f"{self.prefix}.probability_truncate",
                bits=bits, signed_bound=bounds.exponential * inverse_bound,
            )

        if equal_group is not None:
            # Sum private V shares only for the post-floor multiplication.
            value = _local_tensor(value, value.tensor_id, equal_group.sum_values(value.values))
        weighted = None
        for index, start in enumerate(range(0, value.shape[-2], self.key_tile_size)):
            stop = min(start + self.key_tile_size, value.shape[-2])
            operation = f"{self.prefix}.value.{index}"
            if self.contracted_products:
                spec = _attention_product((*probability.shape[:-1], stop - start), kv_heads, width, scores=False)
                rows = _local_tensor(probability, probability.tensor_id,
                                     probability.values[..., start:stop].reshape(spec.left_shape))
                tile = _local_tensor(value, value.tensor_id, value.values[..., start:stop, :])
                product = await multiply_matrix(self.party, rows, tile, operation, spec)
                partial = _local_tensor(product, product.tensor_id,
                                        product.values.reshape(*probability.shape[:-1], width))
            else:
                probability_values = np.broadcast_to(
                    probability.values[..., start:stop, None],
                    (*probability.shape[:-1], stop - start, width),
                )
                value_values = _key_rows(value.values, start, stop, probability_values.shape)
                probability_expanded = _local_tensor(
                    probability, f"{self.prefix}.probability_expanded.{index}", probability_values
                )
                value_expanded = _local_tensor(
                    value, f"{self.prefix}.value_expanded.{index}", value_values
                )
                product = await self.party.multiply(probability_expanded, value_expanded, operation)
                partial = runtime.sum_axis(product, -2, f"{self.prefix}.value_sum.{index}")
            weighted = (
                partial
                if weighted is None
                else runtime.add(weighted, partial, f"{self.prefix}.value_accumulate.{index}")
            )
        if weighted is None:
            raise SharedMPCError("attention value product is empty")
        probability_bound = (bounds.exponential * inverse_bound >> bits) + 1
        return await self.party.truncate(
            weighted,
            f"{self.prefix}.value_truncate",
            bits=probability_bits,
            signed_bound=(lookup.mass_bound if isinstance(lookup, SerialAttentionProbability)
                          else probability_bound * key_tokens) * value_bound,
        )

    async def _newton_inverse(
        self, denominator: SharedTensor, denominator_bound: int, key_tokens: int, *,
        prefix_rows: PrefixAttentionRows | None,
    ) -> SharedTensor:
        runtime = self.party.runtime
        bits = self.scale.bit_length() - 1
        probability_bits = self.probability_scale.bit_length() - 1
        query_tokens = denominator.shape[2]
        if prefix_rows is not None:
            query_tokens = 2
        initial_inverse = self._initial_inverse(past=key_tokens - query_tokens, query_tokens=query_tokens)
        if prefix_rows is not None:
            initial_inverse = prefix_rows.initializer(initial_inverse)
        first_product_floor, first_update_floor = (
            _initial_inverse_floors(initial_inverse, self.scale, self.probability_scale)
            if self.reduced_rounds else (True, True)
        )
        inverse = runtime.mul_public(denominator, 0, f"{self.prefix}.inverse_zero")
        inverse = runtime.reinterpret_scale(
            inverse,
            self.probability_scale,
            f"{self.prefix}.inverse_scaled",
        )
        inverse = runtime.add_public(inverse, initial_inverse, f"{self.prefix}.inverse")
        # On the enforced score interval, 1 + x + x^2/2 is in [5/8, 13/8].
        # Public 1/count is therefore inside Newton's convergence interval.
        inverse_bound = int(np.max(initial_inverse)) + 1
        for iteration in range(self.reciprocal_iterations):
            refine = f"{self.prefix}.inverse_refine_{iteration}"
            public_inverse = self.reduced_rounds and iteration == 0
            product_bound = denominator_bound * inverse_bound
            if public_inverse:
                multiplier = initial_inverse if first_product_floor else initial_inverse // self.scale
                product = runtime.mul_public_tensor(denominator, multiplier, f"{refine}.product")
                product = runtime.reinterpret_scale(
                    product, self.scale * self.probability_scale if first_product_floor
                    else self.probability_scale, f"{refine}.product_scaled",
                )
            else:
                product = await self.party.multiply(denominator, inverse, f"{refine}.product")
            if not public_inverse or first_product_floor:
                product = await self.party.truncate(
                    product, f"{refine}.truncate", bits=bits, signed_bound=product_bound,
                )
            else:
                check_signed_gap(product_bound)
            residual = runtime.mul_public(product, -1, f"{refine}.negate")
            residual = runtime.add_public(
                residual, 2 * self.probability_scale, f"{refine}.residual",
            )
            residual_bound = 2 * self.probability_scale + 1
            update_bound = inverse_bound * residual_bound
            if public_inverse:
                multiplier = (
                    initial_inverse if first_update_floor else initial_inverse // self.probability_scale
                )
                inverse = runtime.mul_public_tensor(residual, multiplier, f"{refine}.update")
                if first_update_floor:
                    inverse = runtime.reinterpret_scale(
                        inverse, self.probability_scale**2, f"{refine}.update_scaled"
                    )
            else:
                inverse = await self.party.multiply(inverse, residual, f"{refine}.update")
            if not public_inverse or first_update_floor:
                inverse = await self.party.truncate(
                    inverse, f"{refine}.update_truncate", bits=probability_bits, signed_bound=update_bound,
                )
            else:
                check_signed_gap(update_bound)
            inverse_bound = 2 * self.probability_scale + 2
        return inverse


@dataclass(frozen=True, slots=True)
class SharedAttentionOperation:
    operation_id: str
    shape: tuple[int, ...]
    shift: int = 0  # Zero without a lookup means a Beaver multiplication.
    indexed: IndexedLookup | None = None
    fusion: ScoreFloorFusion | None = None
    contraction: MatrixProduct | None = None


@dataclass(frozen=True, slots=True)
class SharedKVAttentionPlan:
    """Public geometry and row-local Q/K/V projection for one reference layer."""

    projection: PublicQuantizedMatrix
    query_heads: int
    kv_heads: int
    width: int
    scale: int
    probability_scale: int = 1 << 24
    reciprocal_iterations: int = 4
    key_tile_size: int = 64
    reduced_rounds: bool = False
    reciprocal_method: str = "newton"
    score_method: str = field(default="standard", kw_only=True)
    score_fusion_encoding: str = field(default="interval", kw_only=True)
    probability_method: str = field(default="floor", kw_only=True)
    compact_qkv: bool = field(default=False, kw_only=True)
    contracted_products: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if (
            min(self.query_heads, self.kv_heads, self.width) <= 0
            or self.query_heads % self.kv_heads
            or self.projection.coefficients.shape[0] != (self.query_heads + 2 * self.kv_heads) * self.width
        ):
            raise ValueError("shared QKV projection geometry is invalid")
        if (
            self.scale < 2 or self.scale & (self.scale - 1)
            or self.probability_scale < self.scale
            or self.probability_scale & (self.probability_scale - 1)
            or self.reciprocal_iterations < 1 or not 1 <= self.key_tile_size <= 4096
            or type(self.reduced_rounds) is not bool
            or type(self.compact_qkv) is not bool
            or type(self.contracted_products) is not bool
        ):
            raise ValueError("shared KV attention schedule is invalid")
        _validate_reciprocal_method(self.reciprocal_method, self.reciprocal_iterations)
        _validate_score_method(self.score_method)
        _validate_probability_method(
            self.probability_method, self.reciprocal_method, self.score_method, self.score_encoding_for(4),
        )

    def score_encoding_for(self, key_tokens: int) -> str:
        """Use the interval format on the initial serial row or prefix pair."""
        if self.score_fusion_encoding in _SERIAL_SCORE_ENCODINGS and self.probability_method == "serial_indexed":
            return "interval" if key_tokens == 1 else _SERIAL_SCORE_ENCODINGS[self.score_fusion_encoding]
        if self.score_fusion_encoding in _FEEDBACK_ENCODINGS:
            return "interval" if key_tokens == 2 else _FEEDBACK_ENCODINGS[self.score_fusion_encoding]
        return self.score_fusion_encoding

    def fused_raw_bound(self, hidden_bound: int, kv_hidden_bound: int) -> int:
        return projected_score_raw_bound(
            self.projection, query_heads=self.query_heads, kv_heads=self.kv_heads, width=self.width,
            query_hidden_bound=hidden_bound, key_hidden_bound=kv_hidden_bound,
        )

    def _compact_projection(
        self, base: str, rows: tuple[int, int], constants: CandidateQKV | None, input_repeats: int,
    ) -> CompactQKV | None:
        if constants is not None and not self.compact_qkv:
            raise SharedMPCError("certified candidate QKV requires compact projection")
        if not self.compact_qkv:
            return None
        return CompactQKV.compile(self.projection, rows, base, constants, input_repeats=input_repeats)

    async def _project(
        self, party: SharedComputeParty, value: SharedTensor, base: str, *,
        hidden_bound: int, constants: CandidateQKV | None = None, input_repeats: int = 1,
    ) -> tuple[SharedTensor, int]:
        compact = self._compact_projection(base, value.shape[:2], constants, input_repeats)
        if compact is None:
            return await party.quantized_linear(value, self.projection, f"{base}.qkv", signed_bound=hidden_bound)
        if party.truncation_method == "probabilistic":
            raise SharedMPCError("compact QKV requires exact truncation")
        return await compact.project(party, value, self.projection, signed_bound=hidden_bound)

    def operations(
        self, prefix: str, *, batch: int, query_tokens: int, key_tokens: int,
        hidden_bound: int | None = None, kv_hidden_bound: int | None = None,
        reuse_attention: bool = False, qkv_rows: tuple[int, int] | None = None,
        qkv_constants: CandidateQKV | None = None, _qkv_input_repeats: int = 1,
    ) -> tuple[SharedAttentionOperation, ...]:
        """Preparation slots before backend expansion.

        Lookup, indexed and zero_square require the public bound on current hidden rows.
        For varying bounds, also pass the maximum across cached and current rows.
        """
        if not prefix or min(batch, query_tokens) <= 0 or not (
            query_tokens <= key_tokens <= self.probability_scale
        ):
            raise ValueError("shared attention step geometry is invalid")
        if type(reuse_attention) is not bool or (reuse_attention and (batch, query_tokens) != (2, 2)):
            raise ValueError("attention reuse requires two rows and two branches")
        if self.contracted_products and reuse_attention:
            raise SharedMPCError("contracted attention requires ordinary KV rows")
        base = f"{prefix}.{key_tokens}"
        score = (batch, self.query_heads, query_tokens, key_tokens)
        prefix_rows = PrefixAttentionRows(key_tokens) if reuse_attention else None
        if prefix_rows is not None:
            score = (PREFIX_ROWS[0], self.query_heads, PREFIX_ROWS[1], key_tokens)
        scalar = (*score[:-1], 1)
        bits, probability_bits = self.scale.bit_length() - 1, self.probability_scale.bit_length() - 1
        projection_bits = self.projection.scale.bit_length() - 1
        lookup = None
        serial_probability = self.probability_method == "serial_indexed"
        if serial_probability and (reuse_attention or query_tokens != 1):
            raise SharedMPCError("serial indexed probability requires one causal query")
        zero_square = self.score_method in ("zero_square", "fusion")
        if self.score_method != "standard" or self.reciprocal_method != "newton":
            if kv_hidden_bound is None:
                kv_hidden_bound = hidden_bound
            if (type(hidden_bound) is not int or type(kv_hidden_bound) is not int
                    or not 0 < hidden_bound <= kv_hidden_bound):
                method = f"attention {self.score_method}" if self.score_method != "standard" else "reciprocal lookup"
                raise SharedMPCError(f"{method} requires positive hidden and KV bounds")
            kv_bound = self.projection.output_bound(kv_hidden_bound)
            if serial_probability:
                bounds = _ScoreBounds.from_raw(self.scale, self.width, self.fused_raw_bound(hidden_bound, kv_hidden_bound))
            else:
                query_bound = self.projection.output_bound(hidden_bound)
                bounds = _ScoreBounds.build(self.scale, self.width, query_bound, kv_bound)
            if zero_square:
                bounds.require_zero_square(self.scale)
            if self.reciprocal_method != "newton":
                lookup = bounds.lookup(
                    batch=batch, heads=self.query_heads, query_tokens=query_tokens, key_tokens=key_tokens,
                    width=self.width, key_tile_size=self.key_tile_size, scale=self.scale,
                    probability_scale=self.probability_scale, value_bound=kv_bound, prefix_rows=prefix_rows,
                    indexed_operation_id=(
                        f"{base}.attention.inverse_indexed" if self.reciprocal_method in _INDEXED_RECIPROCALS else None
                    ),
                )
                if self.reciprocal_method == "indexed_interval":
                    lookup = IntervalIndexedLookup.from_dense(lookup)
        operations = []
        rows = qkv_rows if qkv_rows is not None else (PREFIX_ROWS if reuse_attention else (batch, query_tokens))
        compact = self._compact_projection(base, rows, qkv_constants, _qkv_input_repeats)
        if compact is not None:
            if compact.opened:
                operations.append(SharedAttentionOperation(compact.operation_id, compact.floor_shape, projection_bits))
        elif projection_bits:
            operations.append(SharedAttentionOperation(
                f"{base}.qkv.truncate", (*rows, self.projection.coefficients.shape[0]), projection_bits,
            ))

        def append(name: str, shape: tuple[int, ...], shift: int = 0, *, contraction=None) -> None:
            operations.append(SharedAttentionOperation(f"{base}.attention.{name}", shape, shift, contraction=contraction))

        def append_product(name: str, tile: tuple[int, ...], *, scores: bool) -> None:
            contraction = (
                _attention_product(tile[:-1], self.kv_heads, self.width, scores=scores)
                if self.contracted_products else None
            )
            append(name, tile, contraction=contraction)

        tiles = tuple(
            (*score[:-1], min(self.key_tile_size, key_tokens - start), self.width)
            for start in range(0, key_tokens, self.key_tile_size)
        )
        for index, tile in enumerate(tiles):
            append_product(f"qk.{index}", tile, scores=True)
        if self.score_method == "fusion":
            encoding = self.score_encoding_for(key_tokens)
            if not reuse_attention and not serial_probability and (
                encoding != "interval" or self.probability_method != "floor"
            ):
                raise SharedMPCError("serial score fusion requires interval scores and ordinary probability floors")
            raw_bound = self.fused_raw_bound(hidden_bound, kv_hidden_bound) if reuse_attention else bounds.raw
            slot = ScoreFloorFusion(
                f"{base}.attention.score_fusion", score, self.scale, bounds.coefficient,
                raw_bound, reuse_rows=reuse_attention,
                **_score_fusion_options(encoding, self.probability_method),
            )
            operations.append(SharedAttentionOperation(slot.operation_id, score, fusion=slot))
        elif self.score_method in _SCORE_LOOKUPS:
            table = _score_lookup(score, self.scale, bounds, self.score_method, prefix_rows)
            operations.extend(SharedAttentionOperation(*slot) for slot in table.exact_truncation_schedule(
                prefix=f"{base}.attention",
            ))
        else:
            append("score_truncate", score, bits)
            append("scale_truncate", score, bits)
        if self.score_method == "standard":
            append("square", score)
            fuse_half_square = _fuse_half_square(bits, self.reduced_rounds)
            if not fuse_half_square:
                append("square_truncate", score, bits)
            append("half_truncate", score, bits + int(fuse_half_square))
        if serial_probability:
            probability = SerialAttentionProbability.build(
                f"{base}.attention", slot, lookup, value_bound=kv_bound,
            )
            if probability.lookup is None:
                operations.extend(SharedAttentionOperation(*op) for op in probability.singleton_schedule(
                    kv_heads=self.kv_heads, width=self.width, value_bound=kv_bound,
                ))
                return tuple(operations)
            indexed = probability.lookup
            operations.append(SharedAttentionOperation(indexed.operation_id, indexed.shape, indexed=indexed))
            if probability.selection_shape is not None:
                operations.append(SharedAttentionOperation(
                    probability.selection_operation, probability.selection_shape,
                    contraction=probability.selection_contraction if self.contracted_products else None,
                ))
        elif self.probability_method == "indexed_vector":
            vector = IndexedProbability.from_reciprocal(
                lookup, alphabet=slot.score_alphabet, prefix=f"{base}.attention", positions=prefix_rows,
            )
            indexed = vector.lookup
            operations.append(SharedAttentionOperation(indexed.operation_id, indexed.shape, indexed=indexed))
            if vector.selection_shape is not None:
                operations.append(SharedAttentionOperation(vector.selection_operation, vector.selection_shape))
        elif isinstance(lookup, IndexedLookup):
            operations.append(SharedAttentionOperation(lookup.operation_id, lookup.shape, indexed=lookup))
        elif lookup is not None:
            if lookup.shape[-1]:
                append("inverse_lookup", lookup.shape, lookup.bits)
        else:
            if self.reduced_rounds:
                initializer = _initial_inverse(self.probability_scale, query_tokens, key_tokens)
                first_product_floor, first_update_floor = _initial_inverse_floors(
                    initializer, self.scale, self.probability_scale,
                )
            for index in range(self.reciprocal_iterations):
                refine = f"inverse_refine_{index}"
                if self.reduced_rounds and index == 0:
                    if first_product_floor:
                        append(f"{refine}.truncate", scalar, bits)
                    if first_update_floor:
                        append(f"{refine}.update_truncate", scalar, probability_bits)
                else:
                    append(f"{refine}.product", scalar)
                    append(f"{refine}.truncate", scalar, bits)
                    append(f"{refine}.update", scalar)
                    append(f"{refine}.update_truncate", scalar, probability_bits)
        if self.probability_method == "floor":
            append("probability", score)
            append("probability_truncate", score, bits)
        for index, tile in enumerate(tiles):
            append_product(f"value.{index}", tile, scores=False)
        append("value_truncate", (*score[:-1], self.width), probability_bits)
        return tuple(operations)


class NetworkSharedKVAttention:
    """One party's serial append-only layer runner; return only new attention rows.

    Input has shape [batch, new tokens, input width]. Positions count committed
    rows. This reference runner has no model-specific Q/K positional transform.
    A failed in-flight step retires the local cache, peer state and inventory.
    The caller must coordinate retirement across parties and other layers.
    """

    def __init__(
        self, party: SharedComputeParty, plan: SharedKVAttentionPlan, *,
        prefix: str, maximum_tokens: int, _qkv_input_repeats: int = 1,
    ) -> None:
        if not prefix or not 1 <= maximum_tokens <= plan.probability_scale:
            raise ValueError("shared KV attention identity or capacity is invalid")
        if plan.score_method != "standard" and party.truncation_method == "probabilistic":
            raise SharedMPCError(f"attention {plan.score_method} requires exact truncation")
        if plan.reciprocal_method != "newton" and party.truncation_method == "probabilistic":
            raise SharedMPCError("attention reciprocal lookup requires exact truncation")
        if plan.contracted_products and party.truncation_method == "probabilistic":
            raise SharedMPCError("contracted attention requires exact truncation")
        self.party = party
        self.plan = plan
        self.prefix = prefix
        self._cache = SharedKVCache(party.runtime.session_id, party.runtime.party, maximum_tokens)
        self._busy = False
        self._projected_rows = 0
        self._kv_bound = 0
        self._kv_hidden_bound = 0
        self._qkv_input_repeats = _qkv_input_repeats

    def _require_active(self) -> None:
        if self.party.peer.state.status is not SessionStatus.ACTIVE:
            self._cache.invalidate()
            raise SharedMPCError("shared KV attention session is inactive")

    def cache_tensors(self) -> tuple[SharedTensor, SharedTensor]:
        """Copy party-local state for inspection after the step completes."""
        self._require_active()
        if self._busy:
            raise SharedMPCError("shared KV attention step is in flight")
        key, value = self._cache.tensors()
        return (
            _local_tensor(key, key.tensor_id, key.values.copy()),
            _local_tensor(value, value.tensor_id, value.values.copy()),
        )

    @property
    def projected_rows(self) -> int:
        return self._projected_rows

    @property
    def position(self) -> int:
        return self._cache.length

    def cancel(self) -> None:
        self._cache.invalidate()
        self.party.peer.state.abort("shared KV attention cancelled")
        self.party.preprocessing.cancel()

    async def run(
        self, hidden: SharedTensor, *, position: int, hidden_bound: int,
    ) -> SharedTensor:
        return await self._run(hidden, position=position, hidden_bound=hidden_bound)

    async def _run(
        self, value: SharedTensor, *, position: int, hidden_bound: int, preprojected: bool = False,
    ) -> SharedTensor:
        self._require_active()
        if self._busy:
            raise SharedMPCError("shared KV attention step is in flight")
        if type(position) is not int or position != self._cache.length:
            raise SharedMPCError("shared KV cache position is stale or out of order")
        if value.session_id != self.party.runtime.session_id or value.party != self.party.runtime.party:
            raise SharedMPCError("shared KV input belongs to another party or session")
        plan = self.plan
        projection = plan.projection
        if (
            len(value.shape) != 3 or value.scale != plan.scale
            or value.shape[-1] != projection.coefficients.shape[0 if preprojected else 1]
            or (preprojected and (not position or value.shape[1] != 1))
            or hidden_bound <= 0
            or ((plan.score_method != "standard" or plan.reciprocal_method != "newton")
                and type(hidden_bound) is not int)
        ):
            raise SharedMPCError("shared KV attention input geometry or bound is invalid")
        batch, rows, _ = value.shape
        serial_probability = plan.probability_method == "serial_indexed"
        if serial_probability and rows != 1:
            raise SharedMPCError("serial indexed probability requires one causal query")
        stop = position + rows
        if stop > self._cache.maximum_tokens:
            raise SharedMPCError("shared KV cache token budget exceeded")
        if position and self._cache.tensors()[0].shape[0] != batch:
            raise SharedMPCError("shared KV cache batch changed within session")
        base = f"{self.prefix}.{stop}"
        self._busy = True
        try:
            if preprojected:
                projected, bound = value, projection.output_bound(hidden_bound)
            else:
                projected, bound = await plan._project(
                    self.party, value, base, hidden_bound=hidden_bound, input_repeats=self._qkv_input_repeats,
                )
                self._projected_rows += batch * rows
            query_end = plan.query_heads * plan.width
            key_end = query_end + plan.kv_heads * plan.width
            tensors = tuple(
                _local_tensor(
                    projected, f"{base}.{name}",
                    projected.values[..., start:end].reshape(batch, rows, heads, plan.width)
                    .transpose(0, 2, 1, 3),
                )
                for name, start, end, heads in (
                    ("query", 0, query_end, plan.query_heads),
                    ("key", query_end, key_end, plan.kv_heads),
                    ("value", key_end, projected.shape[-1], plan.kv_heads),
                )
            )
            query, key, value = tensors
            self._cache.append(key, value, position=position)
            self._kv_bound = max(self._kv_bound, bound)
            if serial_probability:
                self._kv_hidden_bound = max(self._kv_hidden_bound, hidden_bound)
            attention = NetworkSharedAttention(
                self.party, scale=plan.scale, prefix=f"{base}.attention",
                probability_scale=plan.probability_scale,
                reciprocal_iterations=plan.reciprocal_iterations,
                key_tile_size=plan.key_tile_size,
                reduced_rounds=plan.reduced_rounds,
                reciprocal_method=plan.reciprocal_method,
                score_method=plan.score_method,
                fused_raw_bound=plan.fused_raw_bound(hidden_bound, self._kv_hidden_bound) if serial_probability else None,
                score_fusion_encoding=plan.score_encoding_for(stop),
                probability_method=plan.probability_method,
                contracted_products=plan.contracted_products,
            )
            output = await attention.run(
                query, *self._cache.tensors(),
                query_bound=bound, key_bound=self._kv_bound, value_bound=self._kv_bound,
            )
            self._require_active()
            return output
        except BaseException:
            self.cancel()
            raise
        finally:
            self._busy = False
