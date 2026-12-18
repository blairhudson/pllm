"""Lossless packing for existing arithmetic comparison key bodies.

The standard wire layout has one byte for each two-bit control word. Keep
all seed and ring bytes verbatim; put the control words in a slot-local
trailer, ordered by lane, then level. Four controls fit in each byte.
"""

from __future__ import annotations

import numpy as np

from .shared_mpc import SharedMPCError

WIDE_ARITHMETIC_BITS = 16
_SHIFTS = (*range(1, 11), WIDE_ARITHMETIC_BITS)
_ROOT_BYTES = 16
_CORRECTION_BYTES = 24
_FINAL_BYTES = 8


def _sizes(bits: int, lanes: int) -> tuple[int, int]:
    if type(bits) is not int or bits not in _SHIFTS or type(lanes) is not int or lanes < 0:
        raise SharedMPCError("invalid floor packing dimensions")
    return lanes * (_ROOT_BYTES + bits * _CORRECTION_BYTES + _FINAL_BYTES), (lanes * bits + 3) // 4


def packed_floor_key_bytes(bits: int, lanes: int) -> int:
    return sum(_sizes(bits, lanes))


def _layout(bits: int) -> tuple[np.ndarray, np.ndarray]:
    controls = _ROOT_BYTES + _CORRECTION_BYTES + np.arange(bits) * (_CORRECTION_BYTES + 1)
    data = np.ones(_ROOT_BYTES + bits * (_CORRECTION_BYTES + 1) + _FINAL_BYTES, dtype=bool)
    data[controls] = False
    return data, controls


def pack_floor_keys(canonical: bytes, bits: int, lanes: int) -> bytes:
    data_size, trailer_size = _sizes(bits, lanes)
    control_count = lanes * bits
    if len(canonical) != data_size + control_count:
        raise SharedMPCError("floor canonical body has the wrong length")
    data, controls = _layout(bits)
    rows = np.frombuffer(canonical, dtype=np.uint8).reshape(lanes, data.size)
    values = rows[:, controls].reshape(-1)
    if (values > 3).any():
        raise SharedMPCError("floor control word is invalid")
    padded = np.zeros((trailer_size, 4), dtype=np.uint8)
    padded.flat[:control_count] = values
    trailer = np.bitwise_or.reduce(padded << np.array([0, 2, 4, 6], dtype=np.uint8), axis=1)
    return rows[:, data].tobytes() + trailer.tobytes()


def validate_floor_keys(packed: bytes, bits: int, lanes: int) -> None:
    if len(packed) != packed_floor_key_bytes(bits, lanes):
        raise SharedMPCError("floor packed body has the wrong length")
    remainder = (lanes * bits) % 4
    if remainder and packed[-1] >> (2 * remainder):
        raise SharedMPCError("floor packed padding is nonzero")


def unpack_floor_keys(packed: bytes, bits: int, lanes: int) -> bytes:
    validate_floor_keys(packed, bits, lanes)
    data_size, _ = _sizes(bits, lanes)
    data, controls = _layout(bits)
    rows = np.empty((lanes, data.size), dtype=np.uint8)
    rows[:, data] = np.frombuffer(packed, dtype=np.uint8, count=data_size).reshape(lanes, data.sum())
    trailer = np.frombuffer(packed, dtype=np.uint8, offset=data_size)
    values = (trailer[:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
    rows[:, controls] = values.reshape(-1)[:lanes * bits].reshape(lanes, bits)
    return rows.tobytes()
