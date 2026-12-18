"""Packed Boolean point keys and stock daBit injection for exact score fusion."""

from __future__ import annotations

from secrets import token_bytes

import numpy as np

from .shared_compact_fss import _POINT_WORD, _PackedPointShare, _point_leaf, packed_point_key_bytes
from .shared_dpf import PointKeyDealer, _SEED_BYTES, unpack_bit_shares
from .shared_mpc import SharedMPCError, _random_ring


MAX_PACKED_SCORE_BITS = 12
_LEAF_BITS = 7
_RING_BYTES = 8


def packed_score_key_bytes(bits: int, lanes: int, output_bits: int) -> int:
    return lanes * packed_point_key_bytes(bits) + score_conversion_bytes(lanes, output_bits)


def score_conversion_bytes(lanes: int, output_bits: int) -> int:
    count = lanes * output_bits
    return _RING_BYTES * count + (count + 7) // 8


def packed_score_issue_hmacs(bits: int) -> int:
    return 4 * max(0, bits - _LEAF_BITS) + 2


def packed_score_eval_hmacs(bits: int) -> int:
    blocks = 1 << max(0, bits - _LEAF_BITS)
    return 2 * (blocks - 1) + blocks


def _point_bodies(dealer: PointKeyDealer, gate: str, point: int, bits: int) -> tuple[bytes, bytes]:
    """Use the stock 128-entry XOR leaf format with a bounded deeper prefix."""
    leaf_bits = min(bits, _LEAF_BITS)
    leaf_size = 1 << leaf_bits
    depth = bits - leaf_bits
    if depth:
        roots, seeds, _, words = dealer._issue_tree(gate, point >> leaf_bits, depth)
    else:
        roots = seeds = (token_bytes(_SEED_BYTES), token_bytes(_SEED_BYTES))
        words = ()
    leaf = _point_leaf(seeds[0], leaf_size) ^ _point_leaf(seeds[1], leaf_size)
    leaf ^= 1 << (point & (leaf_size - 1))
    tail = b"".join(_POINT_WORD.pack(w.seed, w.left | (w.right << 1)) for w in words)
    tail += leaf.to_bytes((leaf_size + 7) // 8, "little")
    return roots[0] + tail, roots[1] + tail


def issue_packed_score_batch(
    session_id: str, operation_id: str, points: np.ndarray, bits: int, output_bits: int,
) -> tuple[bytes, bytes]:
    """Fresh independent point keys and daBits; give each body only to its role."""
    bodies = bytearray(), bytearray()
    dealer = PointKeyDealer(session_id)
    for lane, point in enumerate(points.flat):
        for body, key in zip(bodies, _point_bodies(dealer, f"{operation_id}.{lane}", int(point), bits), strict=True):
            body.extend(key)

    for body, conversion in zip(bodies, issue_score_conversion(points.size, output_bits), strict=True):
        body.extend(conversion)
    return bytes(bodies[0]), bytes(bodies[1])


def issue_score_conversion(lanes: int, output_bits: int) -> tuple[bytes, bytes]:
    """Issue independent XOR and full-ring shares of each stock daBit."""
    shape = (lanes, output_bits)
    mask = _random_ring(shape) & np.uint64(1)
    xor_left = (_random_ring(shape) & np.uint64(1)).astype(np.uint8)
    ring_left = _random_ring(shape)
    return (
        _pack_flat_bits(xor_left) + ring_left.astype("<u8", copy=False).tobytes(),
        _pack_flat_bits(xor_left ^ mask.astype(np.uint8)) + (mask - ring_left).astype("<u8", copy=False).tobytes(),
    )


def _pack_flat_bits(bits: np.ndarray) -> bytes:
    return np.packbits(bits, bitorder="little").tobytes()


def score_conversion_input(body: bytes, code_bits: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Bind stock daBits to the Boolean output coordinates for one conversion."""
    count = code_bits.size
    bit_bytes = (count + 7) // 8
    if len(body) != bit_bytes + count * _RING_BYTES:
        raise SharedMPCError("score conversion body differs from its output shape")
    if count % 8 and body[bit_bytes - 1] >> (count % 8):
        raise SharedMPCError("score conversion body has invalid Boolean padding")
    local = bytes(left ^ right for left, right in zip(body[:bit_bytes], _pack_flat_bits(code_bits), strict=True))
    ring_share = np.frombuffer(body, dtype="<u8", count=count, offset=bit_bytes).reshape(code_bits.shape)
    return local, ring_share


def _score_code_share(
    key: _PackedPointShare, party: int, bits: int, opened: int,
    flips: tuple[tuple[int, int], ...], final_code: int,
) -> int:
    key.prepare()
    # One masked score opening defines all public queries into the same
    # prefix evaluation. Consume it once and return only the combined code.
    with key._lock:
        prefix, key._prefix = key._prefix, None
    if prefix is None:
        raise SharedMPCError("packed score prefix is unavailable")
    mask = (1 << bits) - 1
    result = final_code if party == 0 else 0
    opened_share = (prefix[opened // 8] >> (opened % 8)) & 1
    for threshold, toggle in flips:
        query = (opened - threshold) & mask
        carry = opened_share ^ ((prefix[query // 8] >> (query % 8)) & 1)
        # The excluded interval (y - threshold, y] wraps iff y < threshold.
        carry ^= int(party == 0 and opened < threshold)
        result ^= carry * toggle
    return result


def prepare_score_conversion(
    body: bytes, session_id: str, operation_id: str, party: int, bits: int, opened: np.ndarray,
    flips: tuple[tuple[int, int], ...], final_code: int, output_bits: int,
) -> tuple[bytes, np.ndarray]:
    """Consume a slot's packed keys and return only masked code bits and local daBits."""
    lanes = opened.size
    if len(body) != packed_score_key_bytes(bits, lanes, output_bits):
        raise SharedMPCError("packed score key body differs from its opening shape")
    width = packed_point_key_bytes(bits)
    start = lanes * width
    codes = np.fromiter((
        _score_code_share(
            _PackedPointShare(session_id, f"{operation_id}.{lane}", party, bits,
                              body[lane * width:(lane + 1) * width]),
            party, bits, int(y), flips, final_code,
        ) for lane, y in enumerate(opened.flat)
    ), dtype=np.uint64, count=lanes)
    shifts = np.arange(output_bits, dtype=np.uint64)
    code_bits = (codes[:, None] >> shifts) & np.uint64(1)
    return score_conversion_input(body[start:], code_bits)


def finish_score_conversion(
    local: bytes, remote: bytes, party: int, ring_share: np.ndarray,
) -> np.ndarray:
    """Apply stock bit injection, b + c - 2bc, to every coordinate."""
    local_bits = unpack_bit_shares(local, ring_share.size)
    remote_bits = unpack_bit_shares(remote, ring_share.size)
    public = np.fromiter(
        (left ^ right for left, right in zip(local_bits, remote_bits, strict=True)),
        dtype=np.uint64, count=ring_share.size,
    ).reshape(ring_share.shape)
    share = ring_share * (np.uint64(1) - np.uint64(2) * public)
    if party == 0:
        share += public
    return share
