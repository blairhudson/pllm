"""Experimental additive interval sums from the SDK reference DPF tree."""

from __future__ import annotations

from struct import Struct

from .shared_dpf import PointKeyDealer, _SEED_BYTES, _ring_leaf, _stretch, _xor


MAX_INTERVAL_BITS = 16
RING = 1 << 64
_WORD = Struct("<16sQB")


def interval_key_bytes(bits: int) -> int:
    return _SEED_BYTES + _WORD.size * bits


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
