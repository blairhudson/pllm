"""Party-local seeded delivery of Boolean triples and full-ring daBits."""

from dataclasses import dataclass
from hashlib import shake_256
from secrets import token_bytes

import numpy as np

from .shared_mpc import SharedMPCError
from .shared_score_selectors import _pack, _unpack

_SEED_BYTES = 32
_DOMAIN = b"pllm.seeded-boolean-material.v1\0"


@dataclass(frozen=True, slots=True)
class SeededBooleanMaterial:
    """Keep independent seeds and alternating dealer corrections until one-use take.

    Each role expands only its own fresh seed. Corrections complete the usual
    XOR Beaver triples and daBits; neither role receives the other's seed.
    The caller binds the format and geometry to the one-use inventory slot.
    """

    triples: int
    dabits: int

    def __post_init__(self) -> None:
        if any(type(count) is not int or count <= 0 for count in (self.triples, self.dabits)):
            raise SharedMPCError("seeded Boolean material requires positive triple and daBit counts")

    @property
    def _triple_correction_bytes(self) -> int:
        return (self.triples + 15) // 16

    @property
    def encoded_bytes(self) -> int:
        """Equal delivery and retained bytes per party, including odd-count padding."""
        return _SEED_BYTES + self._triple_correction_bytes + 8 * ((self.dabits + 1) // 2)

    @property
    def stream_bytes(self) -> int:
        """SHAKE output bytes per role; unused bits in each packed row are discarded."""
        return 3 * ((self.triples + 7) // 8) + (self.dabits + 7) // 8 + 8 * self.dabits

    @property
    def expanded_bytes(self) -> int:
        """Bytes of decoded material arrays for a single consumed slot."""
        return 3 * self.triples + 9 * self.dabits

    def _expand(self, seed: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        counts = self.triples.to_bytes(8, "little") + self.dabits.to_bytes(8, "little")
        stream = shake_256(_DOMAIN + counts + seed).digest(self.stream_bytes)
        packed = np.frombuffer(stream, dtype=np.uint8)
        row_bytes = (self.triples + 7) // 8
        triple_end = 3 * row_bytes
        bit_end = triple_end + (self.dabits + 7) // 8
        triples = np.unpackbits(packed[:triple_end].reshape(3, row_bytes), axis=-1,
                                count=self.triples, bitorder="little")
        xor = np.unpackbits(packed[triple_end:bit_end], count=self.dabits, bitorder="little")
        ring = np.frombuffer(stream, dtype="<u8", offset=bit_end).astype(np.uint64)
        return triples, xor, ring

    def issue(self) -> tuple[bytes, bytes]:
        seeds = token_bytes(_SEED_BYTES), token_bytes(_SEED_BYTES)
        left, right = (self._expand(seed) for seed in seeds)
        a, b, c = left[0] ^ right[0]
        triple_fix = (a & b) ^ c
        ring_fix = (left[1] ^ right[1]).astype(np.uint64) - left[2] - right[2]

        def encode(party: int) -> bytes:
            bits = _pack(triple_fix[party::2]).ljust(self._triple_correction_bytes, b"\0")
            words = ring_fix[party::2].astype("<u8", copy=False).tobytes()
            return seeds[party] + bits + words.ljust(8 * ((self.dabits + 1) // 2), b"\0")

        return encode(0), encode(1)

    def expand(self, body: bytes, party: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Expand one taken local body, checking all unused correction bits and words."""
        if type(party) is not int or party not in (0, 1) or len(body) != self.encoded_bytes:
            raise SharedMPCError("seeded Boolean body differs from its slot")
        end = _SEED_BYTES + self._triple_correction_bytes
        bit_count = (self.triples + 1 - party) // 2
        bit_bytes = (bit_count + 7) // 8
        ring_count = (self.dabits + 1 - party) // 2
        if any(body[_SEED_BYTES + bit_bytes:end]) or any(body[end + 8 * ring_count:]):
            raise SharedMPCError("seeded Boolean body has invalid correction padding")
        bits = _unpack(body[_SEED_BYTES:_SEED_BYTES + bit_bytes], bit_count)
        words = np.frombuffer(body, dtype="<u8", offset=end, count=ring_count)
        triples, xor, ring = self._expand(body[:_SEED_BYTES])
        triples[2, party::2] ^= bits
        ring[party::2] += words
        return triples, xor, ring
