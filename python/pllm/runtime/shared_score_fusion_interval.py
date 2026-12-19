"""Experimental additive interval sums from the SDK reference DPF tree."""

from __future__ import annotations

from struct import Struct

import numpy as np

from .shared_dpf import PointKeyDealer, _SEED_BYTES, _ring_leaf, _stretch, _xor
from .shared_mpc import SharedMPCError
from .shared_native_score import _score_executor


MAX_INTERVAL_BITS = 16
RING = 1 << 64
_WORD = Struct("<16sQB")


def interval_key_bytes(bits: int) -> int:
    return _SEED_BYTES + _WORD.size * bits


def interval_evaluation_hmac_bound(bits: int, query_count: int) -> int:
    """Worst-case work of one suffix trie, for every public cyclic translation."""
    # Each query visits one node per depth, even when duplicated or translated
    # across zero. At depth d there are only 2**d possible prefixes. Each
    # occupied prefix stretches at most two children and evaluates one leaf.
    return 3 * sum(min(1 << depth, query_count) for depth in range(bits))


def issue_interval_keys(dealer: PointKeyDealer, gate: str, point: int, bits: int) -> tuple[bytes, bytes]:
    """Issue one additive prefix-membership correction per DPF level.

    After the first off-point bit, both corrected seed/control states agree.
    On the point path their controls differ, so a single ring correction
    at each depth makes the signed sum of that prefix's outputs equal one.
    """
    roots, _, _, corrections = dealer._issue_tree(gate, point, bits, maximum_bits=MAX_INTERVAL_BITS)
    states = [(roots[0], 0), (roots[1], 1)]
    words = bytearray()
    for level, word in enumerate(corrections):
        direction = (point >> (bits - 1 - level)) & 1
        controls = word.left | (word.right << 1)
        states = [
            _correct(_stretch(seed)[direction], control, word.seed, controls >> direction)
            for seed, control in states
        ]
        (seed0, control0), (seed1, _) = states
        value = (2 * control0 - 1) * (1 - _ring_leaf(seed0, RING)[0] + _ring_leaf(seed1, RING)[0])
        words.extend(_WORD.pack(word.seed, value % RING, controls))
    return roots[0] + words, roots[1] + words


def issue_interval_batch(
    session_id: str, operation_id: str, points: np.ndarray, bits: int,
) -> tuple[bytes, bytes]:
    """Pack keys for the admitted slot; its dealer owns one-use issuance."""
    native = _score_executor.get()
    if native is not None:
        return native._issue(points, bits)
    bodies = (bytearray(), bytearray())
    dealer = PointKeyDealer(session_id)
    for lane, point in enumerate(points.flat):
        pair = issue_interval_keys(dealer, f"{operation_id}.{lane}", int(point), bits)
        for body, key in zip(bodies, pair, strict=True):
            body.extend(key)
    return bytes(bodies[0]), bytes(bodies[1])


def _correct(child: tuple[bytes, int], control: int, word: bytes, correction: int) -> tuple[bytes, int]:
    seed, bit = child
    return (_xor(seed, word), bit ^ (correction & 1)) if control else child


def weighted_strict_suffix(
    key: memoryview, party: int, bits: int, queries: tuple[tuple[int, int], ...],
) -> int:
    """Evaluate Σ weight * [query < hidden point], as one signed local share.

    Traverse the fixed public query trie. Siblings of zero bits partition
    each strict upper interval into disjoint prefixes. Merge its public
    weights by node so common paths need a single expansion.
    """
    root = bytes(key[:_SEED_BYTES])
    words = tuple(_WORD.iter_unpack(key[_SEED_BYTES:]))
    pending = [(root, party, 0, queries)]
    total = 0
    while pending:
        seed, control, level, prefix_queries = pending.pop()
        word, correction, controls = words[level]
        bit = 1 << (bits - 1 - level)
        zero = tuple(pair for pair in prefix_queries if not pair[0] & bit)
        one = tuple(pair for pair in prefix_queries if pair[0] & bit)
        left, right = _stretch(seed)
        right = _correct(right, control, word, controls >> 1)
        if zero:
            right_seed, right_control = right
            total += sum(weight for _, weight in zero) * (
                _ring_leaf(right_seed, RING)[0] + right_control * correction
            )
        if level + 1 < bits:
            if zero:
                pending.append((*_correct(left, control, word, controls), level + 1, zero))
            if one:
                pending.append((*right, level + 1, one))
    return (1 - 2 * party) * total


def score_interval_share(
    key: memoryview, party: int, bits: int, opened: int,
    changes: tuple[tuple[int, int], ...], last: int,
) -> int:
    # A threshold t contributes except when hidden r lies in (y-t, y]
    # on the cycle. This interval wraps iff y < t.
    mask = (1 << bits) - 1
    queries = ((opened, sum(delta for _, delta in changes)), *(
        ((opened - threshold) & mask, -delta) for threshold, delta in changes
    ))
    value = weighted_strict_suffix(key, party, bits, queries)
    if party == 0:
        value += last - sum(delta for threshold, delta in changes if opened < threshold)
    return value % RING


def evaluate_interval_batch(
    body: bytes, party: int, bits: int, opened: np.ndarray,
    changes: tuple[tuple[int, int], ...], last: int,
) -> np.ndarray:
    """Evaluate the party's already-consumed slot at its validated openings."""
    width = interval_key_bytes(bits)
    if len(body) != opened.size * width:
        raise SharedMPCError("score interval key body differs from its opening shape")
    native = _score_executor.get()
    if native is not None:
        return native._evaluate(body, party, bits, opened, width, changes, last)
    key = memoryview(body)
    return np.fromiter((
        score_interval_share(key[lane * width:(lane + 1) * width], party, bits, int(y), changes, last)
        for lane, y in enumerate(opened.flat)
    ), dtype=np.uint64, count=opened.size)
