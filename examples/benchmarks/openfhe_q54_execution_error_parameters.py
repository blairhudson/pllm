"""Public-only reconstruction of OpenFHE b59e1f29's Q54 FLEXIBLEAUTO profile."""

from fractions import Fraction as F
from functools import cache
from hashlib import blake2b
from math import gcd
from struct import pack, unpack
from typing import NamedTuple

from benchmarks.research.rosetta_public_encoder import binary64, half_away, mul_word, seek
from examples.benchmarks.openfhe_fixed_upstream import _Q23_SCALE, _Q24_MODULI, _Q24_SCALE
from examples.benchmarks.openfhe_q54_error_bound import require
from examples.benchmarks.openfhe_q54_lift_bound import P_BASIS


ORDER = 1 << 18
TOP, BOTTOM = 54, 20
BASIS_DIGEST = "1a4047c15edeac4aeb101f53fe0267bad62481e80d63b3fddfbdea3694f93d54"
DRIFT_DENOMINATOR = 500_000_000_000


def _bits(value):
    return unpack("<Q", pack("<d", float(value)))[0]


def _exact(word):
    return F(unpack("<d", pack("<Q", word))[0])


class PublicProfile(NamedTuple):
    q: tuple[tuple[int, int], ...]
    p: tuple[tuple[int, int], ...]
    scale_bits: tuple[int, ...]  # Q54 through Q20

    def scale(self, towers):
        require(type(towers) is int and BOTTOM <= towers <= TOP, "unsupported public scale level")
        return _exact(self.scale_bits[TOP - towers])

    def big(self, towers):
        return binary64(self.scale(towers)**2)

    def product_drift(self, towers):
        return _gain_drift(self.scale(towers)**2, self.q[towers - 1][0] * self.scale(towers - 1))

    def scalar(self, source, target):
        require(type(target) is int and type(source) is int and BOTTOM <= target < source <= TOP,
                "expected degree-one downward alignment")
        a = self.scale(source)
        operand = binary64(binary64(self.big(target + 1) / a) / a)
        require(2**41 < binary64(operand * a) < 2**43, "public alignment outside scalar rounding band")
        return mul_word(operand, a)

    def alignment_drift(self, source, target, scalar):
        require(type(scalar) is int and scalar == self.scalar(source, target), "wrong public alignment scalar")
        return _gain_drift(self.scale(source) * scalar, self.q[target][0] * self.scale(target))


def _gain_drift(lhs, rhs):
    # Compare cross-products before division: exact dyadic inputs, no
    # binary64 tolerance checks. Return signed residual for separate charging.
    require(abs(lhs - rhs) * DRIFT_DENOMINATOR <= rhs, "public scale gain drift exceeds 2e-12")
    return F(lhs - rhs, rhs)


def _least_root(modulus):
    for candidate in range(2, modulus):
        root = pow(candidate, (modulus - 1) // ORDER, modulus)
        if pow(root, ORDER // 2, modulus) == modulus - 1:
            break
    step = root * root % modulus
    least = point = root
    for _ in range(1, ORDER // 2):
        point = point * step % modulus
        least = min(least, point)
    return least


def _scale_words(q):
    scale = F(q[-1][0])
    words = [_bits(scale)]
    for modulus, _ in reversed(q[BOTTOM:]):
        scale = binary64(binary64(scale**2) / modulus)
        words.append(_bits(scale))
    return tuple(words)


def check_q29(q29, root):
    """Pocklington with known prime factors 2 and 13 of 2**18 * 13."""
    factor = ORDER * 13
    require(type(q29) is int and type(root) is int and q29 == 4398128037889 and root == 30665003
            and pow(root, ORDER // 2, q29) == q29 - 1, "wrong public q29 or primitive root")
    require((q29 - 1) % factor == 0 and factor**2 > q29 and pow(7, q29 - 1, q29) == 1
            and all(gcd(pow(7, (q29 - 1) // p, q29) - 1, q29) == 1 for p in (2, 13)),
            "public q29 Pocklington witness differs")


def check_profile(profile):
    require(type(profile) is PublicProfile and type(profile.q) is type(profile.p) is tuple
            and len(profile.q) == TOP and len(profile.p) == 20, "wrong public Q/P basis shape")
    ordered = profile.q + profile.p
    require(all(type(pair) is tuple and len(pair) == 2 and all(type(w) is int and 0 < w < 2**64 for w in pair)
                for pair in ordered), "malformed public ordered basis")
    words = b"".join(pack("<QQ", *pair) for pair in ordered)
    require(blake2b(words, digest_size=32).hexdigest() == BASIS_DIGEST, "wrong public ordered basis/root digest")
    check_q29(*profile.q[28])
    require(type(profile.scale_bits) is tuple and all(type(w) is int for w in profile.scale_bits)
            and profile.scale_bits == _scale_words(profile.q)
            and profile.scale_bits[TOP - 24] == _bits(_Q24_SCALE)
            and profile.scale_bits[TOP - 23] == _bits(_Q23_SCALE), "wrong public binary64 scale bits")
    require(all(9999 * 2**42 <= 10000 * profile.scale(n) <= 10001 * 2**42 for n in range(BOTTOM, TOP + 1)),
            "public scales outside retained envelope")
    for n in range(BOTTOM + 1, TOP + 1):
        profile.product_drift(n)
    for source in range(BOTTOM + 1, TOP + 1):
        for target in range(BOTTOM, source):
            profile.alignment_drift(source, target, profile.scalar(source, target))


@cache
def public_profile():
    # SinglePrimeModuliGen: alternate down/up about the running scale.
    drops = [seek(2**42 + 1, ORDER)]
    scale = F(drops[0])
    for index in range(TOP - 2):
        scale = binary64(binary64(scale**2) / drops[-1])
        step = -ORDER if index % 2 == 0 else ORDER
        center = half_away(scale) // ORDER * ORDER + 1
        drops.append(seek(center + 2 * step, step, drops))
    q = (seek(2**60 - ORDER + 1, -ORDER), *reversed(drops))
    require(q[:24] == _Q24_MODULI, "wrong reconstructed public Q24 prefix")
    # The existing pinned P basis is also regenerated from the Q54 maximum.
    p = []
    previous = seek(2**60 + 1, ORDER)
    for _ in P_BASIS:
        previous = seek(previous - ORDER, -ORDER, q)
        p.append(previous)
    require(tuple(p) == P_BASIS, "wrong reconstructed public P basis")
    q, p = (tuple((m, _least_root(m)) for m in basis) for basis in (q, p))
    profile = PublicProfile(q, p, _scale_words(q))
    check_profile(profile)
    return profile
