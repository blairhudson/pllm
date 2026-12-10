"""Generated role-local K handoff contract for the existing centered-lift circuit."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json

import numpy as np

from examples.benchmarks import qwen_bumblebee_trained_key as key
from pllm.runtime.framing import decode_frame, encode_frame
from pllm.runtime.semantic_attention import _grouped_heads
from pllm.runtime.shared_attention import SharedKVCache
from pllm.runtime.shared_attention_bounds import common_scale_factor, common_scale_qk_bound
from pllm.runtime.shared_mpc import SharedTensor


_KIND = "pllm.bumblebee.generated_k_lift.v1"
_QUERY_HEADS = key.WIDTH // key.DIM
_GROUPED_QUERY_HEADS = _grouped_heads(
    np.arange(_QUERY_HEADS, dtype=np.float32).reshape(1, _QUERY_HEADS, 1, 1),
    key.HEADS, _QUERY_HEADS // key.HEADS,
).astype(int).ravel()
_GROUPED_QUERY_HEADS.flags.writeable = False


@dataclass(frozen=True)
class KeyPlan:
    plan: bytes
    session: bytes
    request: bytes
    phase: str
    position: int
    lanes: tuple[tuple[int, Fraction], ...]
    target_scale: Fraction
    shift: int

    def __post_init__(self):
        if (any(type(digest) is not bytes or len(digest) != 32
                for digest in (self.plan, self.session, self.request))
                or type(self.position) is not int or (self.phase, self.position) not in key.SCHEDULE
                or type(self.lanes) is not tuple or len(self.lanes) != key.CHANNELS):
            raise ValueError("invalid generated K binding")
        for lane in self.lanes:
            if (type(lane) is not tuple or len(lane) != 2 or type(lane[0]) is not int
                    or not 0 <= lane[0] <= key.MODULUS // 2):
                raise ValueError("invalid generated K lane bound")
            common_scale_factor(lane[1], self.target_scale, self.shift)

    def operation(self):
        # Canonical exact fractions; equal rounded factors do not imply equal
        # source units. Bind scale and layout as well as the operation position.
        data = [
            _KIND, self.request.hex(), self.phase, self.position, key.KEY_SHAPE,
            _QUERY_HEADS, key.MODULUS, self.shift,
            [self.target_scale.numerator, self.target_scale.denominator],
            [[bound, scale.numerator, scale.denominator] for bound, scale in self.lanes],
        ]
        return sha256(json.dumps(data, separators=(",", ":")).encode()).digest()

    def quote_query_heads(self, query_lanes, *, accumulator_bits):
        """Public score certificates in query-head order for this key row."""
        if len(query_lanes) != _QUERY_HEADS or any(len(head) != key.DIM for head in query_lanes):
            raise ValueError("invalid generated query geometry")
        return tuple(
            common_scale_qk_bound(
                query_lanes[query_head], self.lanes[kv * key.DIM:(kv + 1) * key.DIM],
                target_scale=self.target_scale, shift=self.shift, source_modulus=key.MODULUS,
                accumulator_bits=accumulator_bits,
            )
            for kv, group in enumerate(_GROUPED_QUERY_HEADS.reshape(key.HEADS, -1))
            for query_head in group
        )


def bind_bfv_rows(plan, session, request, activation, weights, projections, *, target_scale, shift):
    """Bind the actual admitted BFV coefficient units and bias-inclusive public bounds."""
    bindings = []
    for (phase, position), activation_scale, projection in zip(
        key.SCHEDULE, activation.scales, projections, strict=True,
    ):
        (diagonal, cross, partner), _, bits, bias, bound = projection
        dot = 127 * np.abs(weights.values.astype(np.int64)).sum(axis=1) + np.abs(bias)
        lane_bounds = np.abs(diagonal[0]) * dot + np.abs(cross[0]) * dot[partner]
        if int(lane_bounds.max()) != bound:
            raise ValueError("generated BFV lane bounds differ from projection admission")
        scales = np.maximum(weights.scales, weights.scales[partner])
        lanes = tuple(
            (int(limit), Fraction(float(activation_scale)) * Fraction(float(scale)) / (1 << bits))
            for limit, scale in zip(lane_bounds, scales, strict=True)
        )
        bindings.append(KeyPlan(plan, session, request, phase, position, lanes, target_scale, shift))
    return tuple(bindings)


def _header(binding, role):
    if type(role) is not int or role not in (0, 1):
        raise ValueError("invalid generated K role")
    return {
        "kind": _KIND,
        "plan": binding.plan, "session": binding.session,
        "operation": binding.operation(), "role": role,
    }


def key_frame(binding, role, local_residues):
    """Encode one party's post-RoPE K row in existing integer key layout."""
    if (type(local_residues) is not np.ndarray or local_residues.shape != key.KEY_SHAPE
            or local_residues.dtype != key.linear.SHARE_DTYPE or np.any(local_residues >= key.MODULUS)):
        raise ValueError("noncanonical generated K residues")
    return encode_frame(_header(binding, role), local_residues.tobytes())


@dataclass(frozen=True)
class LocalKeyRow:
    binding: KeyPlan
    role: int
    words: bytes

    def kv_row(self):
        """Read-only ring64 share with the existing KV head/sequence geometry."""
        return np.frombuffer(self.words, dtype="<u8").reshape(key.KEY_SHAPE)


class KeyHandoff:
    """One-use, role-local consumer. Transport owns circuit material and peer exchange."""

    def __init__(self, binding, role):
        self._binding = binding
        self._header = _header(binding, role)
        self._spent = False

    async def consume(self, frame, lift_lane):
        """Invoke role-local centered lift; return only the completed local KV row.

        ``lift_lane`` receives (role, residue, modulus, factor, shift, context).
        Context fields match Rust ``shared_rescale_reference::Context``. The
        caller supplies a role-local transport, not a reconstruction function.
        """
        if self._spent:
            raise ValueError("generated K handoff already consumed")
        self._spent = True
        if type(frame) is not bytes:
            raise ValueError("generated K handoff requires immutable frame bytes")
        decoded = decode_frame(
            frame, max_header=key.linear.SHARE_HEADER_LIMIT, max_payload=key.SHARE_BYTES,
        )
        header, payload = decoded.header, decoded.payload
        if (header != self._header or type(header.get("role")) is not int or len(payload) != key.SHARE_BYTES):
            raise ValueError("generated K handoff binding differs")
        residues = np.frombuffer(payload, dtype=key.linear.SHARE_DTYPE)
        if np.any(residues >= key.MODULUS):
            raise ValueError("noncanonical generated K residues")
        binding = self._binding
        operation = self._header["operation"]
        role = self._header["role"]
        words = bytearray()
        for lane, (residue, (_, scale)) in enumerate(zip(residues, binding.lanes, strict=True)):
            factor = common_scale_factor(scale, binding.target_scale, binding.shift)
            word = await lift_lane(
                role, int(residue), key.MODULUS, factor, binding.shift,
                {"plan": binding.plan, "session": binding.session, "operation": operation,
                 "first_tensor_index": lane},
            )
            if type(word) is not int or not 0 <= word < 1 << 64:
                raise ValueError("centered lift returned an invalid local ring64 share")
            words += word.to_bytes(8, "little")
        return LocalKeyRow(binding, role, bytes(words))


class NativeKeyCache:
    """Generated-only role-local centered lift and shared KV append."""

    def __init__(self, compute, bindings):
        self._bindings = tuple(bindings)
        schedule = tuple((binding.phase, binding.position) for binding in self._bindings)
        if not schedule or schedule != key.SCHEDULE[:len(schedule)]:
            raise ValueError("generated KV schedule must be a nonempty benchmark prefix")
        commitment = compute.peer.state.commitment
        if (
            any(
                binding.plan.hex() != commitment.model_fingerprint
                or binding.session.hex() != commitment.session_id
                or binding.request.hex() != commitment.graph_fingerprint
                for binding in self._bindings
            )
            or commitment.scale_fingerprint
            != sha256(b"".join(binding.operation() for binding in self._bindings)).hexdigest()
        ):
            raise ValueError("generated KV peer commitment differs")
        self._compute = compute
        self._next = 0
        self._busy = False
        self._retired = False
        self._cache = SharedKVCache(compute.runtime.session_id, compute.runtime.party, len(schedule))

    async def append(self, binding, frame, value, take_endpoint):
        """Take one native endpoint per lane; the dealer receives no residue."""
        if self._busy:
            raise ValueError("generated KV append already active")
        if self._retired:
            raise ValueError("generated KV owner retired")
        self._busy = True
        peer = self._compute.peer
        role = self._cache.party
        try:
            scale = binding.target_scale.denominator
            if (self._next >= len(self._bindings) or binding != self._bindings[self._next]
                    or binding.target_scale.numerator != 1 or scale < 2 or scale & (scale - 1)
                    or value.session_id != self._cache.session_id or value.party != role
                    or value.shape != key.KEY_SHAPE or value.scale != scale
                    or (self._cache.key is not None and self._cache.key.scale != scale)):
                raise ValueError("generated KV append binding differs")
            operation = binding.operation().hex()
            row = await KeyHandoff(binding, role).consume(
                frame, lambda *lane: self._lift_lane(take_endpoint, *lane),
            )
            keys = SharedTensor(self._cache.session_id, operation, role, row.kv_row(), scale)
            # Stage the complete row locally before either side commits.
            staged = SharedKVCache(self._cache.session_id, role, self._cache.maximum_tokens,
                                   self._cache.key, self._cache.value)
            staged.append(keys, value)
            for tensor in staged.tensors():
                tensor.values.flags.writeable = False
            if await peer.exchange("centered_lift.kv_ready", operation, b"") != b"":
                raise ValueError("invalid generated KV readiness frame")
            self._cache = staged
            self._next += 1
        except BaseException:
            self._retired = True
            peer.state.abort("generated KV append failed")
            self._compute.preprocessing.cancel()
            await peer.close()
            raise
        finally:
            self._busy = False

    async def _lift_lane(self, take_endpoint, role, residue, modulus, factor, shift, context):
        peer = self._compute.peer
        endpoint = take_endpoint(role, modulus, factor, shift, context)
        lane = context["first_tensor_index"]
        index = f"{context['operation'].hex()}.{lane}"
        try:
            outbound = endpoint.start(
                self._cache.party, residue, modulus, factor, shift,
                context["plan"], context["session"], context["operation"], lane,
            )
            inbound = await peer.exchange("centered_lift.input", f"{index}.input", outbound)
            outbound, word = endpoint.advance(inbound)
            if type(outbound) is not bytes or word is not None:
                raise ValueError("unexpected centered lift input phase")
            inbound = await peer.exchange("centered_lift.labels", f"{index}.labels", outbound)
            outbound, word = endpoint.advance(inbound)
            if outbound is not None or type(word) is not int:
                raise ValueError("unexpected centered lift completion phase")
            return word
        finally:
            endpoint.cancel()

    def tensors(self):
        if self._busy or self._retired:
            raise ValueError("generated KV owner unavailable")
        return self._cache.tensors()

    async def retire(self):
        if self._busy:
            raise ValueError("generated KV append already active")
        self._retired = True
        self._compute.preprocessing.cancel()
        await self._compute.peer.close()

    async def raw_qk(self, query, query_lanes, *, operation):
        keys, _ = self.tensors()
        if (query.session_id != keys.session_id or query.party != keys.party or query.scale != keys.scale
                or query.shape != (1, _QUERY_HEADS, 1, key.DIM)):
            raise ValueError("generated raw QK binding differs")
        if any(scale != Fraction(1, keys.scale) for head in query_lanes for _, scale in head):
            raise ValueError("generated raw QK query scale differs")
        for binding in self._bindings[:self._next]:
            binding.quote_query_heads(query_lanes, accumulator_bits=64)
        repeats = _QUERY_HEADS // key.HEADS
        grouped = np.repeat(keys.values, repeats, axis=1)
        shape = (1, _QUERY_HEADS, 1, keys.shape[2], key.DIM)
        left = SharedTensor(keys.session_id, query.tensor_id, query.party,
                            np.ascontiguousarray(np.broadcast_to(query.values[..., None, :], shape)), query.scale)
        right = SharedTensor(keys.session_id, keys.tensor_id, keys.party,
                             np.ascontiguousarray(grouped[:, :, None, :, :]), keys.scale)
        products = await self._compute.multiply(left, right, operation)
        return self._compute.runtime.sum_axis(products, -1, f"{operation}.sum")
