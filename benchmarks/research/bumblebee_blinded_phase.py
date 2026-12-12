"""Generated BumbleBee phase/carry discriminator. Run with ``python -m``.

Pure Python, deterministic fixtures, no HE or network. The harness sees both
roles; the recorded views describe the proposed separation only.
"""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import floor, prod
from operator import add, sub
from random import Random
import json


DEGREE = 4096
DATA_MODULI = (68_719_230_977, 68_719_403_009)
SPECIAL_MODULUS = 137_438_822_401
Q = prod(DATA_MODULI)
T = 1_073_692_673
SEAL_GAMMA = 2_305_843_009_213_489_153
LIMB_BITS = 36
INPUT_WIDTHS = (37, 37, 31)
PACKED_PRODUCTS = 56
SELECTED_COEFFICIENTS = 8_704
RING64 = 1 << 64

type Polynomial = tuple[int, ...]


def negacyclic(left: Polynomial, right: Polynomial, modulus: int) -> Polynomial:
    """Exact integer convolution with nonoverlapping packed coefficients."""
    n = len(left)
    if not n or len(right) != n:
        raise ValueError("polynomial shape mismatch")
    stride = (n * (modulus - 1)**2).bit_length()
    stride = (stride + 7) // 8

    def pack(poly):
        return int.from_bytes(b"".join((x % modulus).to_bytes(stride, "little") for x in poly), "little")

    convolution = (pack(left) * pack(right)).to_bytes(2 * n * stride, "little")
    words = [int.from_bytes(convolution[i:i + stride], "little") for i in range(0, len(convolution), stride)]
    return tuple((lo - hi) % modulus for lo, hi in zip(words[:n], words[n:], strict=True))


def phase_oracle(c0, c1, secret, modulus, index):
    """Independent signed coefficient formula, with no packing or dealer math."""
    return (c0[index] + sum(c1[index - j] * s if j <= index else -c1[index - j] * s
                            for j, s in enumerate(secret))) % modulus


def rounding_oracle(phase, modulus, plaintext):
    """Direct rational BFV scale-and-round, then use the centered lift."""
    residue = floor(Fraction(plaintext * (phase % modulus), modulus) + Fraction(1, 2)) % plaintext
    return residue - plaintext if residue > plaintext // 2 else residue


def uniform(rng, n, modulus):
    return tuple(rng.randrange(modulus) for _ in range(n))


def combine(modulus, op, left, right):
    return tuple(op(a, b) % modulus for a, b in zip(left, right, strict=True))


@dataclass(frozen=True)
class ProviderView:
    c0: Polynomial
    c1: Polynomial
    a: Polynomial
    cp: Polynomial
    sent_d: Polynomial
    received_e: Polynomial
    phase_share: Polynomial


@dataclass(frozen=True)
class ClientView:
    secret: Polynomial
    b: Polynomial
    cc: Polynomial
    sent_e: Polynomial
    received_d: Polynomial
    phase_share: Polynomial


class GeneratedDealer:
    """Fixture-only single-use slots; no cross-process custody or entropy claim."""

    def __init__(self, n, modulus, rng):
        self.n = n
        self.modulus = modulus
        self.rng = rng
        self.next_slot = 0
        self.pending = {}

    def issue(self):
        pads = tuple(uniform(self.rng, self.n, self.modulus) for _ in range(3))
        slot = self.next_slot
        self.next_slot += 1
        self.pending[slot] = pads
        return slot

    def burn(self, slot):
        if self.pending.pop(slot, None) is None:
            raise ValueError("unknown or consumed dealer slot")

    def exchange(self, slot, c0, c1, secret):
        pads = self.pending.pop(slot, None)
        if pads is None:
            raise ValueError("unknown or consumed dealer slot")
        return exchange_fixture(self.modulus, *pads, c0, c1, secret)


def exchange_fixture(modulus, a, b, cp, c0, c1, secret):
    """Pure fixture seam for exact enumeration of independent dealer draws."""
    cc = combine(modulus, sub, negacyclic(a, b, modulus), cp)
    d = combine(modulus, sub, c1, a)
    e = combine(modulus, sub, secret, b)
    provider = combine(modulus, add, combine(modulus, add, c0, cp), negacyclic(a, e, modulus))
    client = combine(modulus, add, cc, negacyclic(d, secret, modulus))
    return ProviderView(c0, c1, a, cp, d, e, provider), ClientView(secret, b, cc, e, d, client)


def local_words(share, modulus, plaintext, limb_bits, *, round_here):
    if not 0 <= share < modulus:
        raise ValueError("phase share must be canonical")
    quotient, remainder = divmod(plaintext * share + (modulus // 2 if round_here else 0), modulus)
    if modulus > 1 << (2 * limb_bits):
        raise ValueError("two limbs cannot hold the remainder")
    hi, lo = divmod(remainder, 1 << limb_bits)
    return lo, hi, quotient


def reduce_words(left, right, modulus, plaintext, limb_bits):
    """Clear model of the shared word sums and the one-bit remainder carry."""
    low_sum, high_sum, quotient_sum = (a + b for a, b in zip(left, right, strict=True))
    high_carry, low = divmod(low_sum, 1 << limb_bits)
    q_hi, q_lo = divmod(modulus, 1 << limb_bits)
    carry = (high_sum + high_carry, low) >= (q_hi, q_lo)
    value = quotient_sum + carry
    half = plaintext // 2 + 1
    # Two centered thresholds avoid a separate canonical reduction by t.
    return value - plaintext * ((value >= half) + (value >= half + plaintext))


class ClearBits:
    """Evaluate and count the same primitive wires in a fixed clear topology."""

    def __init__(self):
        self.counts = Counter()

    def xor(self, a, b):
        self.counts["xor"] += 1
        return a ^ b

    def and_(self, a, b):
        self.counts["and"] += 1
        return a & b

    def not_(self, a):
        self.counts["not"] += 1
        return a ^ 1

    def constant(self, value):
        self.counts["constant"] += 1
        return value

    def add(self, left, right, carry):
        out = []
        for a, b in zip(left, right, strict=True):
            different = self.xor(a, b)
            out.append(self.xor(different, carry))
            carry = self.xor(self.and_(a, b), self.and_(different, carry))
        return out

    def increment(self, word, bit):
        out = []
        for i, a in enumerate(word):
            out.append(self.xor(a, bit))
            if i + 1 < len(word):
                bit = self.and_(a, bit)
        return out

    def at_least(self, word, threshold):
        # Carry-out of adding 2^width - threshold; specialize public bits.
        complement = (1 << len(word)) - threshold
        carry = self.constant(0)
        for i, a in enumerate(word):
            both = self.and_(a, carry)
            carry = self.xor(self.xor(a, carry), both) if (complement >> i) & 1 else both
        return carry

    def subtract(self, left, right):
        # Match shared_circuit's masked-output subtract_unsigned.
        borrow = self.constant(0)
        out = []
        for a, b in zip(left, right, strict=True):
            different = self.xor(a, b)
            out.append(self.xor(different, borrow))
            borrow = self.xor(self.and_(self.not_(a), b), self.and_(borrow, self.not_(different)))
        return out


def bits(value, width):
    return [(value >> i) & 1 for i in range(width)]


def carry_circuit(left, right, mask):
    """One selected coefficient: three shared input words, one masked ring64 output."""
    b = ClearBits()
    b.counts["input"] = 2 * sum(INPUT_WIDTHS)
    low, high, quotient = (
        b.add(bits(a, width), bits(c, width), b.constant(0))
        for a, c, width in zip(left, right, INPUT_WIDTHS, strict=True)
    )
    remainder = low[:LIMB_BITS] + b.increment(high, low[LIMB_BITS])
    value = b.increment(quotient, b.at_least(remainder, Q))
    half = T // 2 + 1
    twice = b.at_least(value, half + T)
    once = b.xor(b.at_least(value, half), twice)
    zero = b.constant(0)
    corrections = (zero, once, twice, b.xor(once, twice))
    value = b.add(value, [corrections[a + 2 * c]
                          for a, c in zip(bits(-T, len(value)), bits(-2 * T, len(value)), strict=True)], zero)
    value += [value[-1]] * (64 - len(value))
    out = b.subtract(value, [b.constant(bit) for bit in bits(mask, 64)])
    return sum(bit << i for i, bit in enumerate(out)), b.counts


def seal_rounding_model(phase):
    """Source-derived SEAL RNS fast-conversion correction; no backend execution."""
    scaled = SEAL_GAMMA * T * (phase % Q)
    fast_base_sum = sum((scaled * pow(Q // qi, -1, qi) % qi) * (Q // qi) for qi in DATA_MODULI)
    # Integer lift of the post-conversion {-1/Q} residues in {t, gamma}.
    gamma_quotient = (scaled - fast_base_sum) // Q
    return ((gamma_quotient + SEAL_GAMMA // 2) // SEAL_GAMMA) % T


def seal_rounding_margin(phase, unwrapped_code):
    """Sufficient honest-code condition, in integer numerator units."""
    error = abs(T * phase - Q * unwrapped_code)
    return SEAL_GAMMA * (Q - 2 * error) > 3 * Q


def exact_opening_counts(secret, first_c1, second_c1):
    """Exact joint openings across two fresh slots sharing the same secret."""
    ring = list(product(range(3), repeat=2))
    def single(c1):
        counts = Counter()
        for a, b, cp in product(ring, repeat=3):
            provider, client = exchange_fixture(3, a, b, cp, (0, 0), c1, secret)
            counts[client.received_d, provider.received_e] += 1
        return counts

    return Counter({(a, b): n * m for a, n in single(first_c1).items() for b, m in single(second_c1).items()})


def boundary_pairs(modulus, plaintext, limb_bits):
    """Cross phase wrap, near halves, centered boundaries and limb carries."""
    rng = Random(47)
    phases = {0, 1, modulus // 2, modulus // 2 + 1, modulus - 1}
    for code in (0, 1, plaintext // 2, plaintext - 2, plaintext - 1):
        threshold = ((2 * code + 1) * modulus) // (2 * plaintext)
        phases.update((threshold + delta) % modulus for delta in (-1, 0, 1, 2))
    shares = (0, 1, (1 << limb_bits) - 1, 1 << limb_bits, modulus // 2, modulus - 1)
    for phase in sorted(phases):
        for a in (*shares, *(rng.randrange(modulus) for _ in range(8))):
            yield a, (phase - a) % modulus
    for _ in range(1024):
        yield rng.randrange(modulus), rng.randrange(modulus)


def carry_check(left, right, modulus=Q, plaintext=T, limb_bits=LIMB_BITS):
    words = (local_words(left, modulus, plaintext, limb_bits, round_here=True),
             local_words(right, modulus, plaintext, limb_bits, round_here=False))
    expected = rounding_oracle(left + right, modulus, plaintext)
    if reduce_words(*words, modulus, plaintext, limb_bits) != expected:
        raise AssertionError("split rounding differs from direct oracle")
    return words, expected


def cost_quote(counts):
    """Source formulas from shared_circuit::Resources, not executed GC or wire I/O."""
    inputs = sum(INPUT_WIDTHS)
    wires = sum(counts.values())
    tables = 32 * counts["and"]
    constants = 16 * counts["constant"]
    header = 78
    metadata = (32 + 4 * 8 + 64 * 8 + 2 * header + counts["constant"]
                + 9 * counts["not"] + 17 * counts["xor"] + 25 * counts["and"])
    provider_key = 96 * inputs + 8
    client_key = 17 * inputs + 64 * 64 + tables + constants
    online = 4 * header + 49 * inputs
    poly = DEGREE * len(DATA_MODULI) * 8
    return {
        "packed_products": PACKED_PRODUCTS, "selected_coefficients": SELECTED_COEFFICIENTS,
        "polynomial_bytes": poly,
        "dealer_payload_each_role_bytes": 2 * poly * PACKED_PRODUCTS,
        "dealer_payload_total_bytes": 4 * poly * PACKED_PRODUCTS,
        "polynomial_online_each_direction_bytes": poly * PACKED_PRODUCTS,
        "polynomial_online_total_bytes": 2 * poly * PACKED_PRODUCTS,
        "carry_words_per_role": len(INPUT_WIDTHS), "carry_wires_per_slot": wires,
        "carry_half_gate_bytes_per_slot": tables, "carry_constant_bytes_per_slot": constants,
        "carry_setup_role_key_bytes_per_slot": [provider_key, client_key],
        "carry_setup_role_keys_total_bytes": (provider_key + client_key) * SELECTED_COEFFICIENTS,
        "carry_setup_metadata_estimate_per_slot": metadata,
        "carry_setup_with_metadata_estimate_total_bytes": (provider_key + client_key + metadata) * SELECTED_COEFFICIENTS,
        "carry_online_each_direction_per_slot_bytes": [2 * header + 48 * inputs, 2 * header + inputs],
        "carry_online_per_slot_bytes": online, "carry_online_total_bytes": online * SELECTED_COEFFICIENTS,
        "return_plus_carry_online_total_bytes": 2 * poly * PACKED_PRODUCTS + online * SELECTED_COEFFICIENTS,
        "carry_builder_allocation_estimate_per_slot_bytes": wires * 384 + 1024 * (inputs + 64) + (1 << 20),
        "carry_builder_ceiling_per_slot_bytes": 65_536 * 384 + 1024 * (inputs + 64) + (1 << 20),
        "six_live_polynomial_payload_bytes": 6 * poly,
        "previous_inner_lift_total_bytes": 1_831 * SELECTED_COEFFICIENTS,
    }


def run():
    rng = Random(71)
    dealer = GeneratedDealer(DEGREE, Q, rng)
    c0, c1 = (uniform(rng, DEGREE, Q) for _ in range(2))
    # Sparse signed key allows independent full-ring phase checking in linear time.
    key_support = {0: 1, 3: -1, DEGREE - 1: 1}
    secret = tuple(key_support.get(i, 0) for i in range(DEGREE))
    provider, client = dealer.exchange(dealer.issue(), c0, c1, secret)
    phases = [(a + b) % Q for a, b in zip(provider.phase_share, client.phase_share, strict=True)]
    if any(phase != phase_oracle(c0, c1, secret, Q, i) for i, phase in enumerate(phases)):
        raise AssertionError("pinned ring phase mismatch")
    cases = 0
    for a, b in (*zip(provider.phase_share, client.phase_share, strict=True), *boundary_pairs(Q, T, LIMB_BITS)):
        words, expected = carry_check(a, b)
        mask = rng.getrandbits(64)
        masked, counts = carry_circuit(*words, mask)
        if (masked + mask) % RING64 != expected % RING64:
            raise AssertionError("clear circuit parity mismatch")
        cases += 1
    toy = 0
    for a, b in product(range(17), repeat=2):
        carry_check(a, b, 17, 5, 3)
        toy += 1
    near_half = ((Q + 1) // 2) * pow(T, -1, Q) % Q
    exact_at_half = rounding_oracle(near_half, Q, T) % T
    seal_at_half = seal_rounding_model(near_half)
    if exact_at_half == seal_at_half:
        raise AssertionError("expected source-model near-half disagreement")
    openings = exact_opening_counts((1, 2), (2, 1), (1, 0))
    if len(openings) != 6_561 or set(openings.values()) != {81} or openings != exact_opening_counts(
        (0, 1), (1, 1), (0, 2)
    ):
        raise AssertionError("toy repeated-opening counts differ from exact uniform law")
    return {
        "scope": "generated CPU only; no security or backend qualification",
        "measured_clear": {
            "phase_coefficients": len(phases), "pinned_circuit_cases": cases,
            "toy_share_pairs": toy, "toy_joint_opening_bins": len(openings),
            "toy_assignments_per_bin": next(iter(openings.values())), "primitive_wires_per_slot": counts,
            "nearest_above_half": {"phase": near_half, "ideal": exact_at_half, "seal_source_model": seal_at_half},
        },
        "estimated_only": cost_quote(counts),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
