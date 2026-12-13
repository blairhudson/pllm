"""Bounded, in-process coefficient parity contract for SSA 133.

At provider_probe.cpp's checked raw-result seam, borrow the result without
adding a strong owner. For each component, inverse-transform a copy of the
removed limb first, then copy and inverse-transform each retained limb in
turn. Hash the oracle's expected post-drop words per retained limb. Discard
the coefficient buffers before the reduction. At the checked post-drop
seam, before SetScalingFactor, inverse-transform one retained limb copy at
a time again and verify its digest. No shadow ciphertext, raw export,
disk capture, or digest reporting. The public fixture also checks every
word directly, independently of hashing; general paired-stream verification
is collision-resistant, not an exact equality proof against hostile streams.
If exact arbitrary-word equality is required, use paired inner-loop hooks
in DropLastElementAndScale to compare one retained limb at a time before
discarding its expected words. That is a different hook from the outer
SSA seams; this experiment does not qualify it.

Proposed native payload charge: a removed limb and one inverse-NTT copy
(2 MiB), plus 16 KiB for fixed chunk (512 words), digest table/state and
bookkeeping. Census actual backing capacity and any NTT allocations/cache
growth separately. Each head adds 48 pre-drop and 46 post-drop limb
inverse NTTs and scans 12,320,768 words at N=131072; no timing was measured.
Allocator retirement/custody of the observer's backing still needs review.
"""

from array import array
from dataclasses import dataclass
from hashlib import sha256
from struct import iter_unpack, pack

from examples.benchmarks.openfhe_fixed_upstream import _Q23_SCALE, _Q24_MODULI, _Q24_SCALE
from examples.benchmarks.openfhe_q54_switch_oracle import centered

RING = 131_072
MAX_CHUNK_WORDS = 512
OBSERVER_BYTES = 2 * RING * 8 + (16 << 10)
PRIME = _Q24_MODULI[-1]


@dataclass(frozen=True)
class State:
    ssa: int
    level: int
    degree: int
    scale: float
    basis: tuple[int, ...]
    components: int = 2
    format: str = "coefficient"


RAW = State(133, 30, 2, _Q24_SCALE * _Q24_SCALE, _Q24_MODULI)
DROPPED = State(133, 31, 1, RAW.scale / PRIME, _Q24_MODULI[:-1])


@dataclass(frozen=True)
class Chunk:
    component: int
    limb: int
    offset: int
    words: bytes  # canonical little-endian native64


def _dimensions(ring, chunk_words):
    if (type(ring) is not int or ring < 16 or ring > RING or ring & (ring - 1)
            or type(chunk_words) is not int or not 0 < chunk_words <= MAX_CHUNK_WORDS):
        raise ValueError("unsupported ring or chunk coverage")


def _layout(ring, chunk_words):
    # Raw: removed limb first so one bounded reference buffer suffices.
    for state, limbs in ((RAW, (23, *range(23))), (DROPPED, range(23))):
        yield state
        for component in range(state.components):
            for limb in limbs:
                for offset in range(0, ring, chunk_words):
                    yield component, limb, offset, min(chunk_words, ring - offset)


def _public_coefficients():
    # Port of the existing independent q54_drop_coefficients fixture
    # (q54_parser_test.cpp). Its signed-integer oracle does not use RNS factors.
    d, h = PRIME, PRIME // 2
    first, last = _Q24_MODULI[0], _Q24_MODULI[22]
    return (
        1, h, h + 1, d - 1, d, d + 1, -h, -h - 1, -d, -d - 1,
        first * d - 1, first * d + h + 1, -last * d - h, -last * d - h - 1,
        (first + last) * d - h - 1, -d + h,
    )


def _signed_word(component, coefficient, ring):
    spacing = ring // 16
    index, remainder = divmod(coefficient + 1, spacing)
    if remainder:
        return 0
    values = PUBLIC_COEFFICIENTS
    return values[index - 1] if component == 0 else -values[-index] + 2 * PRIME


PUBLIC_COEFFICIENTS = _public_coefficients()


def _round_drop(value):
    """Independent signed-integer nearest division from q54_round_drop."""
    quotient = (abs(value) + PRIME // 2) // PRIME
    return quotient if value >= 0 else -quotient


def _reduce_word(word, removed, modulus, inverse):
    return ((word - centered(removed, PRIME)) * inverse) % modulus


def generated_chunks(*, ring=32, chunk_words=7):
    """Small synthetic RNS source; uses centered residue algebra after drop."""
    _dimensions(ring, chunk_words)
    state = RAW
    for entry in _layout(ring, chunk_words):
        if type(entry) is State:
            state = entry
            yield entry
            continue
        component, limb, offset, count = entry
        modulus = state.basis[limb]
        inverse = pow(PRIME, -1, modulus) if state == DROPPED else None
        words = bytearray()
        for index in range(offset, offset + count):
            value = _signed_word(component, index, ring)
            word = value % modulus
            if inverse is not None:
                word = _reduce_word(word, value % PRIME, modulus, inverse)
            words.extend(pack("<Q", word))
        yield Chunk(component, limb, offset, bytes(words))


def check_drop(chunks, *, ring=RING, chunk_words=MAX_CHUNK_WORDS, public=False):
    """Verify exact framing/state, canonical words and all retained digests."""
    _dimensions(ring, chunk_words)
    chunks = iter(chunks)
    end = object()
    removed = array("Q", [0]) * ring
    expected = {}
    words = 0
    state = RAW
    digest = None
    if abs(DROPPED.scale / _Q23_SCALE - 1) >= 1e-12:
        raise ValueError("wrong pre-reset Q54 scale")
    for entry in _layout(ring, chunk_words):
        chunk = next(chunks, end)
        if type(entry) is State:
            if type(chunk) is not State or chunk != entry:
                raise ValueError("missing or wrong SSA 133 pre/post metadata")
            state = entry
            if state == DROPPED:
                del removed
            continue
        component, limb, offset, count = entry
        if (type(chunk) is not Chunk or any(type(x) is not int for x in (chunk.component, chunk.limb, chunk.offset))
                or (chunk.component, chunk.limb, chunk.offset) != (component, limb, offset)
                or type(chunk.words) is not bytes or len(chunk.words) != count * 8):
            raise ValueError("missing, oversized or out-of-order coefficient chunk")
        modulus = state.basis[limb]
        removed_limb = state == RAW and limb == 23
        if offset == 0 and not removed_limb:
            digest = sha256()
            inverse = pow(PRIME, -1, modulus) if state == RAW else None
        for index, (word,) in enumerate(iter_unpack("<Q", chunk.words), offset):
            if word >= modulus:
                raise ValueError("noncanonical coefficient")
            if public:
                value = _signed_word(component, index, ring)
                if word != (value if state == RAW else _round_drop(value)) % modulus:
                    raise ValueError("public signed-integer oracle mismatch")
            if removed_limb:
                removed[index] = word
            elif state == RAW:
                digest.update(pack("<Q", _reduce_word(word, removed[index], modulus, inverse)))
            else:
                digest.update(pack("<Q", word))
        words += count
        if offset + count == ring and not removed_limb:
            key = (component, limb)
            if state == RAW:
                expected[key] = digest.digest()
            elif digest.digest() != expected.pop(key):
                raise ValueError("centered-drop coefficient mismatch")
    if expected or next(chunks, end) is not end:
        raise ValueError("trailing or missing coefficient data")
    return words


def check_public_drop(chunks, *, ring=RING, chunk_words=MAX_CHUNK_WORDS):
    return check_drop(chunks, ring=ring, chunk_words=chunk_words, public=True)
