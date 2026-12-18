from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .shared_mpc import PublicQuantizedMatrix, SharedMPCError, SharedTensor
from .shared_party import SharedComputeParty
from .shared_session import SessionStatus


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


def _check_elided_floor_bound(signed_bound: int) -> None:
    if type(signed_bound) is not int or not 0 < signed_bound < 1 << 62:
        raise SharedMPCError("exact truncation requires a strict signed gap")


def _fuse_half_square(bits: int, reduced_rounds: bool) -> bool:
    # Keep ten-bit schedules usable with pure FSS and avoid crossing the
    # short-comparison threshold for the hybrid backend.
    return reduced_rounds and bits != 10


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
        if reduced_rounds and party.truncation_method == "probabilistic":
            raise SharedMPCError("reduced-round attention requires exact truncation")
        self.party = party
        self.scale = scale
        self.prefix = prefix
        self.reciprocal_iterations = reciprocal_iterations
        self.probability_scale = probability_scale
        self.key_tile_size = key_tile_size
        self.reduced_rounds = reduced_rounds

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
    ) -> SharedTensor:
        if query.scale != self.scale or key.scale != self.scale or value.scale != self.scale:
            raise SharedMPCError("attention share scale mismatch")
        if query.values.ndim != 4 or key.values.ndim != 4 or value.shape != key.shape:
            raise SharedMPCError("attention shares must be [batch, heads, tokens, width]")
        if query.shape[0] != key.shape[0] or query.shape[3] != key.shape[3]:
            raise SharedMPCError("attention query and KV shapes are incompatible")
        if min(query_bound, key_bound, value_bound) <= 0:
            raise SharedMPCError("attention signed bounds must be positive")
        batch, heads, query_tokens, width = query.shape
        key_tokens = key.shape[2]
        if key_tokens > self.probability_scale:
            raise SharedMPCError("attention context exceeds probability precision")
        kv_heads = key.shape[1]
        if heads % kv_heads:
            raise SharedMPCError("query heads must be divisible by KV heads")
        if heads != kv_heads:
            repeats = heads // kv_heads
            key = _local_tensor(
                key, f"{self.prefix}.key_groups", np.repeat(key.values, repeats, axis=1)
            )
            value = _local_tensor(
                value, f"{self.prefix}.value_groups", np.repeat(value.values, repeats, axis=1)
            )
        runtime = self.party.runtime
        bits = self.scale.bit_length() - 1
        probability_bits = self.probability_scale.bit_length() - 1

        score_chunks = []
        for index, start in enumerate(range(0, key_tokens, self.key_tile_size)):
            stop = min(start + self.key_tile_size, key_tokens)
            q_values = np.broadcast_to(
                query.values[:, :, :, None, :],
                (batch, heads, query_tokens, stop - start, width),
            )
            k_values = np.broadcast_to(key.values[:, :, None, start:stop, :], q_values.shape)
            q_expanded = _local_tensor(query, f"{self.prefix}.query_expanded.{index}", q_values)
            k_expanded = _local_tensor(key, f"{self.prefix}.key_expanded.{index}", k_values)
            products = await self.party.multiply(
                q_expanded, k_expanded, f"{self.prefix}.qk.{index}"
            )
            score_chunks.append(runtime.sum_axis(products, -1, f"{self.prefix}.score_sum.{index}"))
        scores = _local_tensor(
            query,
            f"{self.prefix}.score_sum",
            np.concatenate([chunk.values for chunk in score_chunks], axis=-1),
        )
        score_bound = query_bound * key_bound * width
        scores = await self.party.truncate(
            scores,
            f"{self.prefix}.score_truncate",
            bits=bits,
            signed_bound=score_bound,
        )
        scale_coefficient = max(1, round(self.scale / np.sqrt(width)))
        scores = runtime.mul_public(scores, scale_coefficient, f"{self.prefix}.score_scale")
        scores = runtime.reinterpret_scale(
            scores, self.scale * self.scale, f"{self.prefix}.score_scaled"
        )
        score_bound = ((score_bound >> bits) + 1) * scale_coefficient
        scores = await self.party.truncate(
            scores,
            f"{self.prefix}.scale_truncate",
            bits=bits,
            signed_bound=score_bound,
        )
        bounded_score = (score_bound >> bits) + 1
        if bounded_score > self.scale // 2:
            raise SharedMPCError("attention score bound exceeds polynomial approximation range")
        mask = self._causal_mask(query_tokens, key_tokens)[None, None, :, :]
        scores = runtime.mul_public_tensor(scores, mask, f"{self.prefix}.causal_score")

        score_square = await self.party.multiply(scores, scores, f"{self.prefix}.square")
        square_bound = bounded_score * bounded_score
        half_square_bound = ((square_bound >> bits) + 1) * (self.scale // 2)
        if _fuse_half_square(bits, self.reduced_rounds):
            # floor(floor(square / S) / 2) = floor(square / (2*S)).
            _check_elided_floor_bound(half_square_bound)
            half_square = await self.party.truncate(
                score_square, f"{self.prefix}.half_truncate",
                bits=bits + 1, signed_bound=square_bound,
            )
            half_square = runtime.reinterpret_scale(
                half_square, self.scale, f"{self.prefix}.half_scaled"
            )
        else:
            score_square = await self.party.truncate(
                score_square, f"{self.prefix}.square_truncate", bits=bits, signed_bound=square_bound,
            )
            half_square = runtime.mul_public(
                score_square, self.scale // 2, f"{self.prefix}.half_square"
            )
            half_square = runtime.reinterpret_scale(
                half_square, self.scale * self.scale, f"{self.prefix}.half_scaled"
            )
            half_square = await self.party.truncate(
                half_square, f"{self.prefix}.half_truncate", bits=bits, signed_bound=half_square_bound,
            )
        exponential = runtime.add(scores, half_square, f"{self.prefix}.exponential_terms")
        exponential = runtime.add_public(
            exponential, mask * self.scale, f"{self.prefix}.exponential"
        )

        denominator = runtime.sum_axis(exponential, -1, f"{self.prefix}.denominator", keepdims=True)
        initial_inverse = self._initial_inverse(past=key_tokens - query_tokens, query_tokens=query_tokens)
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
        exponential_bound = self.scale + bounded_score + (half_square_bound >> bits) + 1
        denominator_bound = exponential_bound * key_tokens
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
                _check_elided_floor_bound(product_bound)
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
                _check_elided_floor_bound(update_bound)
            inverse_bound = 2 * self.probability_scale + 2
        inverse = runtime.broadcast_last(inverse, key_tokens, f"{self.prefix}.inverse_broadcast")
        probability = await self.party.multiply(exponential, inverse, f"{self.prefix}.probability")
        probability = await self.party.truncate(
            probability,
            f"{self.prefix}.probability_truncate",
            bits=bits,
            signed_bound=exponential_bound * inverse_bound,
        )

        weighted = None
        for index, start in enumerate(range(0, key_tokens, self.key_tile_size)):
            stop = min(start + self.key_tile_size, key_tokens)
            probability_values = np.broadcast_to(
                probability.values[..., start:stop, None],
                (*probability.shape[:-1], stop - start, width),
            )
            value_values = np.broadcast_to(
                value.values[:, :, None, start:stop, :], probability_values.shape
            )
            probability_expanded = _local_tensor(
                probability, f"{self.prefix}.probability_expanded.{index}", probability_values
            )
            value_expanded = _local_tensor(
                value, f"{self.prefix}.value_expanded.{index}", value_values
            )
            product = await self.party.multiply(
                probability_expanded, value_expanded, f"{self.prefix}.value.{index}"
            )
            partial = runtime.sum_axis(product, -2, f"{self.prefix}.value_sum.{index}")
            weighted = (
                partial
                if weighted is None
                else runtime.add(weighted, partial, f"{self.prefix}.value_accumulate.{index}")
            )
        if weighted is None:
            raise SharedMPCError("attention value product is empty")
        probability_bound = (exponential_bound * inverse_bound >> bits) + 1
        return await self.party.truncate(
            weighted,
            f"{self.prefix}.value_truncate",
            bits=probability_bits,
            signed_bound=probability_bound * value_bound * key_tokens,
        )


@dataclass(frozen=True, slots=True)
class SharedAttentionOperation:
    operation_id: str
    shape: tuple[int, ...]
    shift: int = 0  # Zero means a Beaver multiplication.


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
        ):
            raise ValueError("shared KV attention schedule is invalid")

    def operations(
        self, prefix: str, *, batch: int, query_tokens: int, key_tokens: int,
    ) -> tuple[SharedAttentionOperation, ...]:
        """Preparation slots in execution order, before truncation backend expansion."""
        if not prefix or min(batch, query_tokens) <= 0 or not (
            query_tokens <= key_tokens <= self.probability_scale
        ):
            raise ValueError("shared attention step geometry is invalid")
        base = f"{prefix}.{key_tokens}"
        score = (batch, self.query_heads, query_tokens, key_tokens)
        scalar = (*score[:-1], 1)
        bits, probability_bits = self.scale.bit_length() - 1, self.probability_scale.bit_length() - 1
        projection_bits = self.projection.scale.bit_length() - 1
        operations = []
        if projection_bits:
            operations.append(SharedAttentionOperation(
                f"{base}.qkv.truncate",
                (batch, query_tokens, self.projection.coefficients.shape[0]),
                projection_bits,
            ))

        def append(name: str, shape: tuple[int, ...], shift: int = 0) -> None:
            operations.append(SharedAttentionOperation(f"{base}.attention.{name}", shape, shift))

        tiles = tuple(
            (*score[:-1], min(self.key_tile_size, key_tokens - start), self.width)
            for start in range(0, key_tokens, self.key_tile_size)
        )
        for index, tile in enumerate(tiles):
            append(f"qk.{index}", tile)
        append("score_truncate", score, bits)
        append("scale_truncate", score, bits)
        append("square", score)
        fuse_half_square = _fuse_half_square(bits, self.reduced_rounds)
        if not fuse_half_square:
            append("square_truncate", score, bits)
        append("half_truncate", score, bits + int(fuse_half_square))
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
        append("probability", score)
        append("probability_truncate", score, bits)
        for index, tile in enumerate(tiles):
            append(f"value.{index}", tile)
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
        prefix: str, maximum_tokens: int,
    ) -> None:
        if not prefix or not 1 <= maximum_tokens <= plan.probability_scale:
            raise ValueError("shared KV attention identity or capacity is invalid")
        self.party = party
        self.plan = plan
        self.prefix = prefix
        self._cache = SharedKVCache(party.runtime.session_id, party.runtime.party, maximum_tokens)
        self._busy = False
        self._projected_rows = 0
        self._kv_bound = 0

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

    def cancel(self) -> None:
        self._cache.invalidate()
        self.party.peer.state.abort("shared KV attention cancelled")
        self.party.preprocessing.cancel()

    async def run(
        self, hidden: SharedTensor, *, position: int, hidden_bound: int,
    ) -> SharedTensor:
        self._require_active()
        if self._busy:
            raise SharedMPCError("shared KV attention step is in flight")
        if type(position) is not int or position != self._cache.length:
            raise SharedMPCError("shared KV cache position is stale or out of order")
        if hidden.session_id != self.party.runtime.session_id or hidden.party != self.party.runtime.party:
            raise SharedMPCError("shared KV input belongs to another party or session")
        plan = self.plan
        if (
            len(hidden.shape) != 3 or hidden.scale != plan.scale
            or hidden.shape[-1] != plan.projection.coefficients.shape[1]
            or hidden_bound <= 0
        ):
            raise SharedMPCError("shared KV attention input geometry or bound is invalid")
        batch, rows, _ = hidden.shape
        stop = position + rows
        if stop > self._cache.maximum_tokens:
            raise SharedMPCError("shared KV cache token budget exceeded")
        if position and self._cache.tensors()[0].shape[0] != batch:
            raise SharedMPCError("shared KV cache batch changed within session")
        base = f"{self.prefix}.{stop}"
        self._busy = True
        try:
            projected, bound = await self.party.quantized_linear(
                hidden, plan.projection, f"{base}.qkv", signed_bound=hidden_bound,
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
            attention = NetworkSharedAttention(
                self.party, scale=plan.scale, prefix=f"{base}.attention",
                probability_scale=plan.probability_scale,
                reciprocal_iterations=plan.reciprocal_iterations,
                key_tile_size=plan.key_tile_size,
                reduced_rounds=plan.reduced_rounds,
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
