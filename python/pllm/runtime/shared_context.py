"""Bounded decode context over existing ring64 score and resident value shares."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import prod

import numpy as np

from .shared_mpc import ExactSessionSlot, SharedMPCError, SharedTensor


_BITS = 20
_UNIT = 1 << _BITS
_ITERATIONS = 4


@dataclass(frozen=True)
class ExactDecodeContext:
    """Generated quadratic-softmax discriminator for one row and five causal keys."""

    score_id: str
    score_scale: int
    score_bounds: tuple[tuple[int, ...], ...]
    value_ids: tuple[str, ...]
    value_scale: int
    value_bounds: tuple[tuple[int, ...], ...]
    head_width: int = 64
    _prefix: str = field(init=False, repr=False)
    _shift: int = field(init=False, repr=False)
    _weighted_bound: int = field(init=False, repr=False)

    def __post_init__(self):
        if (self.head_width != 64 or len(self.value_ids) != 5 or len(set(self.value_ids)) != 5
                or len(self.value_bounds) != 5 or not self.score_bounds
                or any(len(row) != 5 for row in self.score_bounds)
                or not self.value_bounds[0] or len(self.value_bounds[0]) % self.head_width
                or any(len(row) != len(self.value_bounds[0]) for row in self.value_bounds)
                or len(self.score_bounds) % self.value_heads):
            raise ValueError("exact decode context geometry differs")
        for scale in (self.score_scale, self.value_scale):
            if type(scale) is not int or scale < 1 or scale & (scale - 1):
                raise ValueError("exact decode context requires dyadic scales")
        if any(type(bound) is not int or bound < 0 for rows in (self.score_bounds, self.value_bounds)
               for row in rows for bound in row):
            raise ValueError("invalid exact decode context bound")
        bound = max(map(max, self.score_bounds))
        logit_scale = self.score_scale * 8
        if 2 * bound > logit_scale or bound >= 1 << 62:
            raise ValueError("public logit bound exceeds quadratic softmax range")
        weighted = 2 * _UNIT * max(map(sum, zip(*self.value_bounds, strict=True)))
        if weighted >= 1 << 62:
            raise ValueError("weighted resident V exceeds strict signed gap")
        shift = logit_scale.bit_length() - 1 - _BITS
        if shift > 61:
            raise ValueError("exact logit shift exceeds supported width")
        digest = sha256(json.dumps([
            "pllm.generated.exact-decode-context.q20.v1", self.score_id,
            self.score_scale, self.score_bounds, self.value_ids, self.value_scale, self.value_bounds,
            (0, 1, 2, 3, 4), self.head_width, _BITS, _ITERATIONS,
        ], separators=(",", ":")).encode()).hexdigest()
        object.__setattr__(self, "_prefix", digest)
        object.__setattr__(self, "_shift", shift)
        object.__setattr__(self, "_weighted_bound", max(1, weighted))

    @property
    def value_heads(self):
        return len(self.value_bounds[0]) // self.head_width

    @property
    def score_shape(self):
        return 1, len(self.score_bounds), 1, 5

    def operation(self, suffix):
        return f"{self._prefix}.{suffix}"

    def exact_slots(self):
        rows = (*self.score_shape[:-1], 1)
        output = (*rows[:-1], self.head_width)
        shifts = [("logits", self.score_shape, self._shift)] if self._shift > 0 else []
        shifts.append(("half_square", self.score_shape, _BITS + 1))
        for i in range(_ITERATIONS):
            shifts.extend(((f"inverse.{i}.product_floor", rows, _BITS),
                           (f"inverse.{i}.update_floor", rows, _BITS)))
        shifts.extend((("probability_floor", self.score_shape, _BITS), ("context_floor", output, _BITS)))
        return tuple(ExactSessionSlot(self.operation(name), shape, bits, "beaver") for name, shape, bits in shifts)

    def triples(self):
        rows = (*self.score_shape[:-1], 1)
        products = [("square", self.score_shape)]
        for i in range(_ITERATIONS):
            products.extend(((f"inverse.{i}.product", rows), (f"inverse.{i}.update", rows)))
        products.extend((("probability", self.score_shape), ("weighted", (*self.score_shape, self.head_width))))
        return tuple((self.operation(name), shape) for name, shape in products)

    def element_estimate(self):
        slots = self.exact_slots()
        return {
            "estimated_beaver_elements": sum(prod(shape) for _, shape in self.triples()),
            "estimated_exact_mask_elements": sum(prod(slot.shape) for slot in slots),
            "estimated_carry_elements": sum((slot.bits - 1) * prod(slot.shape) for slot in slots),
        }

    async def run(self, party, scores, values):
        rt = party.runtime
        if (scores.tensor_id != self.score_id or scores.shape != self.score_shape or scores.scale != self.score_scale
                or values.shape != (1, self.value_heads, 5, self.head_width) or values.scale != self.value_scale
                or scores.session_id != rt.session_id or values.session_id != rt.session_id
                or scores.party != rt.party or values.party != rt.party):
            raise SharedMPCError("exact decode context input binding differs")
        op = self.operation

        async def floor(value, name, bits, bound):
            return await party.truncate_exact(value, op(name), bits=bits, signed_bound=bound)

        x = rt.reinterpret_scale(scores, 8 * scores.scale, op("logit_unit"))
        if self._shift > 0:
            x = await floor(x, "logits", self._shift, max(1, max(map(max, self.score_bounds))))
        elif self._shift < 0:
            x = rt.mul_public(x, 1 << -self._shift, op("logit_expand"))
            x = rt.reinterpret_scale(x, _UNIT, op("logits"))

        square = await party.multiply(x, x, op("square"))
        square = rt.reinterpret_scale(square, 2 * _UNIT**2, op("square_unit"))
        half_square = await floor(square, "half_square", _BITS + 1, (_UNIT // 2)**2)
        exponential = rt.add_public(rt.add(x, half_square, op("quadratic")), _UNIT, op("exponential"))
        denominator = rt.sum_last(exponential, op("denominator"))
        inverse = rt.add_public(rt.mul_public(denominator, 0, op("inverse_zero")),
                                round(_UNIT / 5), op("inverse_initial"))
        # D <= 65L/8, 0 < u < R, and the Newton residual is in (0, 2R].
        for i in range(_ITERATIONS):
            name = f"inverse.{i}"
            product = await party.multiply(denominator, inverse, op(f"{name}.product"))
            product = await floor(product, f"{name}.product_floor", _BITS, 65 * _UNIT**2 // 8)
            residual = rt.add_public(rt.mul_public(product, -1, op(f"{name}.negate")),
                                     2 * _UNIT, op(f"{name}.residual"))
            update = await party.multiply(inverse, residual, op(f"{name}.update"))
            inverse = await floor(update, f"{name}.update_floor", _BITS, 2 * _UNIT**2)
        reciprocal = rt.broadcast_last(inverse, 5, op("reciprocal"))
        probability = await party.multiply(exponential, reciprocal, op("probability"))
        probability = await floor(probability, "probability_floor", _BITS, 13 * _UNIT**2 // 8)
        shape = (*self.score_shape, self.head_width)
        grouped = np.repeat(values.values, self.score_shape[1] // self.value_heads, axis=1)
        p = SharedTensor(rt.session_id, probability.tensor_id, rt.party,
                         np.ascontiguousarray(np.broadcast_to(probability.values[..., None], shape)), _UNIT)
        v = SharedTensor(rt.session_id, values.tensor_id, rt.party,
                         np.ascontiguousarray(grouped[:, :, None]), values.scale)
        products = await party.multiply(p, v, op("weighted"))
        weighted = rt.sum_axis(products, -2, op("weighted_sum"))
        return await floor(weighted, "context_floor", _BITS, self._weighted_bound)
