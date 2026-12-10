"""Generated role-local K handoff contract for the existing centered-lift circuit."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json

import numpy as np

from examples.benchmarks import qwen_bumblebee_trained_key as key
from pllm.runtime.framing import decode_frame, encode_frame
from pllm.runtime.semantic_attention import _grouped_heads
from pllm.runtime.shared_attention_bounds import common_scale_factor, common_scale_qk_bound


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

    def consume(self, frame, lift_lane):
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
            word = lift_lane(
                role, int(residue), key.MODULUS, factor, binding.shift,
                {"plan": binding.plan, "session": binding.session, "operation": operation,
                 "first_tensor_index": lane},
            )
            if type(word) is not int or not 0 <= word < 1 << 64:
                raise ValueError("centered lift returned an invalid local ring64 share")
            words += word.to_bytes(8, "little")
        return LocalKeyRow(binding, role, bytes(words))
