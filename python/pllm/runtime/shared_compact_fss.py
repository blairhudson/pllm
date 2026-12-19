"""Bounded test-dealer comparison keys for exact floors.

Arithmetic keys use Boyle et al., FSS for Mixed-Mode Secure Computation,
ePrint 2020/1392, Figure 1, with the correction algebra also used by
``pllm-garble/src/compact_dcf.rs``. The Python reference uses domain-separated
HMAC expansion and the full additive ring 2**64. The test dealer's offline
delivery codec lives in ``shared_cycle_wide``.
"""

from __future__ import annotations

import hmac
import secrets
from collections.abc import Callable
from struct import Struct
from threading import Lock

import numpy as np

from .shared_dense_floor import _DenseBooleanShare, _dense_boolean_keys
from .shared_dpf import PointKeyDealer, _SEED_BYTES, _stretch, _xor
from .shared_floor_pack import (
    WIDE_ARITHMETIC_BITS as WIDE_ARITHMETIC_BITS,
    pack_floor_keys,
    packed_floor_key_bytes,
    unpack_floor_keys,
    validate_floor_keys,
)
from .shared_mpc import FssTruncationMaskShare, ReferenceDealer, SharedMPCError, _random_ring
from .shared_native_arithmetic import _arithmetic_executor

_MAX_BITS = 10
_RING_MASK = (1 << 64) - 1
_DCF_DOMAIN = b"pllm.shared_compact_fss.dcf.v1"
_PACKED_DOMAIN = b"pllm.shared_compact_fss.point_leaf.v1"
_DCF_WORD = Struct("<16sQB")
_POINT_WORD = Struct("<16sB")
_FINAL = Struct("<Q")


def arithmetic_key_bytes(bits: int) -> int:
    return _SEED_BYTES + _DCF_WORD.size * bits + _FINAL.size


def arithmetic_body_bytes(bits: int, lanes: int, *, packed_controls: bool = False) -> int:
    if packed_controls:
        return packed_floor_key_bytes(bits, lanes)
    return lanes * arithmetic_key_bytes(bits)


def _dcf_branch(seed: bytes, direction: int) -> tuple[bytes, int, int]:
    output = hmac.digest(seed, _DCF_DOMAIN + bytes((direction,)), "sha256")
    return output[:_SEED_BYTES], output[_SEED_BYTES] & 1, int.from_bytes(output[17:25], "little")


def _dcf_leaf(seed: bytes) -> int:
    return int.from_bytes(hmac.digest(seed, _DCF_DOMAIN + b"\x02", "sha256")[:8], "little")


def _arithmetic_domain(bits: int, wide: bool) -> bool:
    return type(bits) is int and type(wide) is bool and (
        bits == WIDE_ARITHMETIC_BITS if wide else 1 <= bits <= _MAX_BITS
    )


def _dcf_keys(point: int, bits: int, *, wide: bool = False) -> tuple[bytes, bytes]:
    if not _arithmetic_domain(bits, wide) or not 0 <= point < 1 << bits:
        raise SharedMPCError("compact arithmetic comparison domain is invalid")
    roots = [secrets.token_bytes(_SEED_BYTES) for _ in range(2)]
    seeds, controls = roots.copy(), [0, 1]
    words = bytearray()
    path_value = 0
    for level in range(bits - 1, -1, -1):
        keep = (point >> level) & 1
        lose = 1 - keep
        children = [tuple(_dcf_branch(seed, i) for i in (0, 1)) for seed in seeds]
        party0, party1 = children
        control_word = (party0[0][1] ^ party1[0][1] ^ (1 - keep)) | (
            (party0[1][1] ^ party1[1][1] ^ keep) << 1
        )
        seed_word = _xor(party0[lose][0], party1[lose][0])
        # Make the losing branch's reconstructed sum 1 for left-of-point,
        # 0 for right-of-point. Its two corrected states then coincide.
        sign = 1 - 2 * controls[1]
        delta = party1[lose][2] - party0[lose][2] - path_value + keep
        value_word = (sign * delta) & _RING_MASK
        words.extend(_DCF_WORD.pack(seed_word, value_word, control_word))
        path_value = (path_value + party0[keep][2] - party1[keep][2] + delta) & _RING_MASK
        for party in (0, 1):
            seed, control, _ = children[party][keep]
            if controls[party]:
                seed = _xor(seed, seed_word)
                control ^= (control_word >> keep) & 1
            seeds[party], controls[party] = seed, control
    # Equality follows the keep path to the leaf. Cancel its remaining sum.
    final = (1 - 2 * controls[1]) * (_dcf_leaf(seeds[1]) - _dcf_leaf(seeds[0]) - path_value)
    words.extend(_FINAL.pack(final & _RING_MASK))
    return roots[0] + words, roots[1] + words


def _dcf_share(body: bytes, party: int, bits: int, query: int) -> int:
    seed, control, total = body[:_SEED_BYTES], party, 0
    for level in range(bits):
        direction = (query >> (bits - 1 - level)) & 1
        seed_word, value_word, control_word = _DCF_WORD.unpack_from(body, _SEED_BYTES + _DCF_WORD.size * level)
        if control_word > 3:
            raise SharedMPCError("compact arithmetic control word is invalid")
        seed, child_control, value = _dcf_branch(seed, direction)
        total += value + control * value_word
        if control:
            seed = _xor(seed, seed_word)
            child_control ^= (control_word >> direction) & 1
        control = child_control
    final, = _FINAL.unpack_from(body, len(body) - _FINAL.size)
    return ((1 - 2 * party) * (total + _dcf_leaf(seed) + control * final)) & _RING_MASK


class ArithmeticComparisons:
    """Party-local packed DCF bodies, retired before evaluation."""

    def __init__(
        self, body: bytes, bits: int, party: int, *, wide: bool = False, packed_controls: bool = False,
    ):
        self._body: bytes | None = body
        self._lock = Lock()
        self.bits = bits
        self.party = party
        self._wide = wide
        self._packed_controls = packed_controls

    @classmethod
    def read_delivery(
        cls, take: Callable[[int], memoryview], bits: int, lanes: int, party: int, *,
        packed_controls: bool = False,
    ) -> ArithmeticComparisons:
        wide = bits == WIDE_ARITHMETIC_BITS
        if not _arithmetic_domain(bits, wide) or party not in (0, 1):
            raise SharedMPCError("compact arithmetic comparison domain is invalid")
        body = take(arithmetic_body_bytes(bits, lanes, packed_controls=packed_controls)).tobytes()
        if packed_controls:
            validate_floor_keys(body, bits, lanes)
        return cls(body, bits, party, wide=wide, packed_controls=packed_controls)

    def __reduce_ex__(self, _):
        raise TypeError("compact FSS key bodies cannot be copied or serialized")

    @property
    def nbytes(self) -> int:
        with self._lock:
            return len(self._body) if self._body is not None else 0

    def cancel(self) -> None:
        with self._lock:
            self._body = None

    def _pack_controls(self, lanes: int) -> None:
        with self._lock:
            body, self._body = self._body, None
            if body is None or self._packed_controls:
                raise SharedMPCError("floor body is unavailable for packing")
            self._body = pack_floor_keys(body, self.bits, lanes)
            self._packed_controls = True

    def _take_body(self) -> bytes:
        with self._lock:
            body, self._body = self._body, None
        if body is None:
            raise SharedMPCError("compact arithmetic comparison material is incomplete")
        return body

    def compare_once(self, indexes: np.ndarray) -> np.ndarray:
        body = self._take_body()
        native = _arithmetic_executor.get()
        if not _arithmetic_domain(self.bits, self._wide) or self.party not in (0, 1):
            raise SharedMPCError("compact arithmetic comparison domain is invalid")
        if indexes.ndim != 1 or not _valid_indexes(indexes, self.bits):
            raise SharedMPCError("compact arithmetic comparison query is invalid")
        if self._packed_controls:
            body = unpack_floor_keys(body, self.bits, indexes.size)
        lane_bytes = arithmetic_key_bytes(self.bits)
        if len(body) != lane_bytes * indexes.size:
            raise SharedMPCError("compact arithmetic comparison material is incomplete")
        if native is not None:
            return native._evaluate(body, self.party, self.bits, indexes, lane_bytes, wide=self._wide)
        return np.fromiter((
            _dcf_share(body[start:start + lane_bytes], self.party, self.bits, int(index))
            for start, index in zip(range(0, len(body), lane_bytes), indexes, strict=True)
        ), dtype=np.uint64, count=indexes.size)


def _valid_indexes(values: np.ndarray, bits: int) -> bool:
    # Validate before narrowing to the binding's u16 representation.
    return values.dtype.kind in "iu" and not (values < 0).any() and not (values >= 1 << bits).any()


def issue_arithmetic_comparisons(
    low_mask: np.ndarray, bits: int, *, wide: bool = False,
) -> tuple[ArithmeticComparisons, ArithmeticComparisons]:
    if not _arithmetic_domain(bits, wide) or not _valid_indexes(low_mask, bits):
        raise SharedMPCError("compact arithmetic comparison domain is invalid")
    native = _arithmetic_executor.get()
    if native is not None:
        left, right = native._issue(low_mask, bits, wide=wide)
    else:
        bodies = (bytearray(), bytearray())
        for point in low_mask.flat:
            keys = _dcf_keys(int(point), bits, wide=True) if wide else _dcf_keys(int(point), bits)
            for body, key in zip(bodies, keys, strict=True):
                body.extend(key)
        left, right = (bytes(body) for body in bodies)
    return ArithmeticComparisons(left, bits, 0, wide=wide), ArithmeticComparisons(right, bits, 1, wide=wide)


def packed_point_key_bytes(bits: int) -> int:
    leaf = min(bits, 7)
    return _SEED_BYTES + (bits - leaf) * _POINT_WORD.size + ((1 << leaf) + 7) // 8


class _PackedPointShare:
    """XOR-DPF with a terminal group of up to 128 point values per leaf.

    Expand into the same packed strict-suffix lookup used by stock Boolean
    comparisons, then discard the original key body. One role, one query.
    """

    def __init__(self, session_id: str, gate_id: str, party: int, bits: int, body: bytes):
        self.session_id, self.gate_id, self.party, self.bits = session_id, gate_id, party, bits
        self._body: bytes | None = body
        self._prefix: bytes | None = None
        self._lock = Lock()

    def __reduce_ex__(self, _):
        raise TypeError("packed point keys cannot be copied or serialized")

    @property
    def key_bytes(self) -> int:
        return packed_point_key_bytes(self.bits)

    @property
    def expanded_bytes(self) -> int:
        return len(self._prefix) if self._prefix is not None else 0

    def cancel(self) -> None:
        with self._lock:
            self._body = self._prefix = None

    def _take_delivery_body(self) -> bytes:
        with self._lock:
            body, self._body = self._body, None
            self._prefix = None
        if body is None:
            raise SharedMPCError("packed point key is unavailable for delivery")
        return body

    def prepare(self, *, for_delivery: bool = False) -> None:
        with self._lock:
            body, self._body = self._body, None
            if body is None or self._prefix is not None:
                self._prefix = None
                raise SharedMPCError("packed point key is unavailable or already prepared")
            leaf_bits = min(self.bits, 7)
            depth = self.bits - leaf_bits
            leaf_size = 1 << leaf_bits
            leaf_bytes = (leaf_size + 7) // 8
            final = int.from_bytes(body[-leaf_bytes:], "little")
            level = [(body[:_SEED_BYTES], self.party)]
            for index in range(depth):
                seed_word, controls = _POINT_WORD.unpack_from(body, _SEED_BYTES + index * _POINT_WORD.size)
                level = [
                    (_xor(seed, seed_word), bit ^ ((controls >> direction) & 1)) if control else (seed, bit)
                    for parent, control in level
                    for direction, (seed, bit) in enumerate(_stretch(parent))
                ]
            points = 0
            for index, (seed, control) in enumerate(level):
                points |= (_point_leaf(seed, leaf_size) ^ (control * final)) << (index * leaf_size)
            # Parallel suffix parity, then discard the queried point itself.
            for shift in range(self.bits):
                points ^= points >> (1 << shift)
            self._prefix = (points >> 1).to_bytes(((1 << self.bits) + 7) // 8, "little")
            # Only temporary dealer inventories need the original wire body.
            if for_delivery:
                self._body = body

    def less_than_share(self, public_value: int) -> int:
        with self._lock:
            prefix, self._prefix = self._prefix, None
            self._body = None
        if prefix is None or type(public_value) is not int or not 0 <= public_value < 1 << self.bits:
            raise SharedMPCError("packed point key is unavailable or public query is invalid")
        return (prefix[public_value // 8] >> (public_value % 8)) & 1


def _point_leaf(seed: bytes, leaf_size: int) -> int:
    return int.from_bytes(hmac.digest(seed, _PACKED_DOMAIN, "sha256")[:16], "little") & ((1 << leaf_size) - 1)


def _packed_point_keys(dealer: PointKeyDealer, gate_id: str, point: int, bits: int) -> tuple[_PackedPointShare, ...]:
    if not 1 <= bits <= _MAX_BITS or not 0 <= point < 1 << bits:
        raise SharedMPCError("packed point comparison domain is invalid")
    leaf = min(bits, 7)
    depth = bits - leaf
    if depth:
        roots, seeds, _, corrections = dealer._issue_tree(gate_id, point >> leaf, depth)
    else:
        roots = seeds = [secrets.token_bytes(_SEED_BYTES) for _ in range(2)]
        corrections = ()
    leaf_size = 1 << leaf
    correction = _point_leaf(seeds[0], leaf_size) ^ _point_leaf(seeds[1], leaf_size) ^ (
        1 << (point & (leaf_size - 1))
    )
    words = b"".join(_POINT_WORD.pack(w.seed, w.left | (w.right << 1)) for w in corrections)
    suffix = words + correction.to_bytes((leaf_size + 7) // 8, "little")
    return tuple(
        _PackedPointShare(dealer.session_id, gate_id, party, bits, root + suffix)
        for party, root in enumerate(roots)
    )


def issue_packed_masks(
    dealer: ReferenceDealer, operation: str, shape: tuple[int, ...], bits: int, opening_budget: int,
    *, dense_tables: bool = False,
) -> tuple[FssTruncationMaskShare, ...]:
    """Create independent exact-mask and daBit shares, reusing SDK online FSS."""
    mask = _random_ring(shape)
    boolean = (_random_ring(shape) & np.uint64(1)).astype(np.uint8)
    first = (_random_ring(shape) & np.uint64(1)).astype(np.uint8)
    value, shifted, sign, ring = (
        dealer.split(clear, operation) for clear in (mask, mask >> bits, mask >> 63, boolean.astype(np.uint64))
    )
    points = PointKeyDealer(dealer.session_id) if not dense_tables else None
    keys: tuple[list[_PackedPointShare | _DenseBooleanShare], ...] = ([], [])
    try:
        for index, point in enumerate((mask & np.uint64((1 << bits) - 1)).flat):
            gate = f"{operation}.{index}"
            if points is None:
                pair = _dense_boolean_keys(dealer.session_id, gate, int(point), bits)
            else:
                pair = _packed_point_keys(points, gate, int(point), bits)
            for own, key in zip(keys, pair, strict=True):
                own.append(key)
        return tuple(
            FssTruncationMaskShare(
                dealer.session_id, operation, party, bits, opening_budget,
                value[party].values, shifted[party].values, sign[party].values,
                tuple(keys[party]), xor_share, ring[party].values, bits,
                np.empty((*shape, 0), dtype=np.uint64),
            )
            for party, xor_share in enumerate((first, first ^ boolean))
        )
    except BaseException:
        for own in keys:
            for key in own:
                key.cancel()
        raise
