"""Exact toy HYBRID arithmetic in negacyclic rings; no encryption."""

from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
from math import prod
from random import Random
from struct import pack


Q_BASIS, P_BASIS = (17, 41), (73, 89)
Q, P = prod(Q_BASIS), prod(P_BASIS)


def check(ok):
    if not ok:
        raise ArithmeticError("toy switch identity or bound failed")


def add(*polys):
    return tuple(map(sum, zip(*polys, strict=True)))


def scale(k, f):
    return tuple(k * x for x in f)


def mul(f, g):
    out = [0] * 4
    for i, x in enumerate(f):
        for j, y in enumerate(g):
            out[(i + j) % 4] += x * y if i + j < 4 else -x * y
    return tuple(out)


def sigma(f):
    a, b, c, d = f
    return a, -b, c, -d  # X -> X^5


def lift(f, basis):
    m = prod(basis)
    return tuple(sum((x * pow(m // p, -1, p) % p) * (m // p) for p in basis) for x in f)


def centered(x, m):
    return (x + m // 2) % m - m // 2


def down(f):
    # Simulate the Q tower operations, independently of the integer lift oracle.
    def tower(x, q):
        u = x % 73 * pow(89, -1, 73) % 73
        v = x % 89 * pow(73, -1, 89) % 89
        return ((x % q - u * (89 % q) - v * (73 % q)) * pow(P, -1, q)) % q

    def combine(x):
        r, t = tower(x, 17), tower(x, 41)
        return r + 17 * ((t - r) * pow(17, -1, 41) % 41)

    return tuple(map(combine, f))


def fits(f, cap):
    # At the four odd eighth roots the squared magnitudes are A ± sqrt(2) B.
    a, b, c, d = f
    gap = cap**2 - sum(x * x for x in f)
    return gap >= 0 and gap**2 >= 2 * (a * b + b * c + c * d - a * d)**2


FULL_Q = (17, 41, 97, 113)
ACTIVE_Q = FULL_Q[:3]
EXTENDED = ACTIVE_Q + P_BASIS
FULL_KEY = FULL_Q + P_BASIS
DIGITS = (ACTIVE_Q[:2], ACTIVE_Q[2:])
KEY_COLUMNS = (0, 1, 2, 4, 5)
ZERO = (0,) * 4


@dataclass(frozen=True)
class Site:
    operation: str
    index: int
    epoch: str
    context: str
    key_tag: str
    level: int
    degree: int
    scale_bits: bytes
    slots: int
    encoding: str
    basis: tuple[int, ...]
    digits: tuple[tuple[int, ...], ...]
    key_basis: tuple[int, ...]
    components: tuple[str, str]
    key_columns: tuple[int, ...]
    phase: int
    head: int


@dataclass(frozen=True)
class Case:
    site: Site
    inputs: tuple[tuple[int, ...], ...]
    # By digit, then B/A; key polynomials stored over full QP.
    keys: tuple[tuple[tuple[tuple[int, ...], ...], ...], ...]


def generated_case(seed, operation, index=5):
    check(operation in ("product", "rotation") and (operation != "rotation" or index in (3, 5, 7)))
    rng = Random(seed)
    # Arbitrary nonzero toy key words. No encryption, sampler, or claim
    # that these keys implement a secret transition.
    def polynomial(modulus):
        return tuple(rng.randrange(1, modulus) for _ in range(4))

    keys = tuple(tuple(tuple(polynomial(q) for q in FULL_KEY) for _ in range(2)) for _ in DIGITS)
    inputs = tuple(polynomial(prod(ACTIVE_Q)) for _ in range(3 if operation == "product" else 2))
    site = Site(operation, 0 if operation == "product" else index, f"toy-epoch-{seed}",
                "toy-Q4P2", "toy-eval-key", 1, 2, pack(">d", 42.25), 2, "CKKS",
                EXTENDED, DIGITS, FULL_KEY, ("B", "A"), KEY_COLUMNS, seed % 3, seed % 2)
    return Case(site, inputs, keys)


def _signed_permute(poly, index):
    size = len(poly)
    out = [0] * size
    for j, coeff in enumerate(poly):
        k = j * index % (2 * size)
        out[k % size] = coeff if k < size else -coeff
    return tuple(out)


def _bit_reversed_odd(size):
    order = (1,)
    while len(order) < size:
        order = tuple(2 * odd - 1 for odd in order) + tuple(2 * odd + 1 for odd in order)
    return order


def _root(size, modulus):
    return next(x for x in range(2, modulus) if pow(x, size, modulus) == modulus - 1)


def _eval(poly, modulus):
    root = _root(len(poly), modulus)
    return tuple(sum(c * pow(root, j * odd, modulus) for j, c in enumerate(poly)) % modulus
                 for odd in _bit_reversed_odd(len(poly)))


def _coeff(words, modulus):
    size = len(words)
    root = _root(size, modulus)
    order = _bit_reversed_odd(size)
    return tuple(pow(size, -1, modulus) *
                 sum(c * pow(root, -j * odd, modulus) for c, odd in zip(words, order, strict=True))
                 % modulus for j in range(size))


def _eval_permute(words, index):
    order = _bit_reversed_odd(len(words))
    return tuple(words[order.index(index * odd % (2 * len(words)))] for odd in order)


def _mod(poly, modulus):
    return tuple(x % modulus for x in poly)


def _down_towers(component, basis=EXTENDED):
    # Work in Q residues, subtract each unsigned P CRT summand, then
    # multiply by the inverse of P. No centered reduction of the lift.
    u, v = basis[-2:]
    p0, p1 = component[-2:]
    lift_p = tuple((a * pow(v, -1, u) % u) * v + (b * pow(u, -1, v) % v) * u
                   for a, b in zip(p0, p1, strict=True))
    down_pair = []
    for tower, q in zip(component[:-2], basis[:-2], strict=True):
        inverse = pow(u * v, -1, q)
        down_pair.append(tuple((x - p) * inverse % q for x, p in zip(tower, lift_p, strict=True)))
    return tuple(down_pair)


def _merge_product(case, pair):
    active_q = case.site.basis[:-2]
    return tuple(tuple(_mod(add(tower, source), q) for tower, q in zip(component, active_q, strict=True))
                 for component, source in zip(pair, case.inputs[:2], strict=True))


def unsplit(case):
    """Coefficient-space path with both digits kept through the down-switch."""
    rotating = case.site.operation == "rotation"
    digits = tuple(lift(case.inputs[1 if rotating else 2], basis) for basis in DIGITS)
    pair = []
    for component in range(2):
        towers = []
        for column, modulus in zip(KEY_COLUMNS, EXTENDED, strict=True):
            poly = add(*(mul(digit, key[component][column]) for digit, key in zip(digits, case.keys, strict=True)))
            if rotating:
                if component == 0 and column < len(ACTIVE_Q):
                    poly = add(poly, scale(P, case.inputs[0]))
                poly = _signed_permute(poly, case.site.index)
            towers.append(_mod(poly, modulus))
        pair.append(tuple(towers))
    extended = tuple(pair)
    down_pair = tuple(map(_down_towers, extended))
    return extended, down_pair if rotating else _merge_product(case, down_pair)


def _validate_words(case):
    expected_inputs = 3 if case.site.operation == "product" else 2
    size = 2 * case.site.slots
    key_basis = case.site.key_basis

    def canonical(poly, modulus):
        return len(poly) == size and all(type(word) is int and 0 <= word < modulus for word in poly)

    if (size not in (4, 8) or len(case.inputs) != expected_inputs
            or any(not canonical(poly, prod(case.site.basis[:-2])) for poly in case.inputs)
            or len(case.keys) != len(case.site.digits) or any(len(key) != 2 for key in case.keys)
            or any(len(component) != len(key_basis) for key in case.keys for component in key)
            or any(not canonical(tower, q) for key in case.keys for component in key
                   for tower, q in zip(component, key_basis, strict=True))):
        raise ValueError("wrong input or full key RNS shape/word")


class SplitSwitch:
    """Toy ownership: digits -> completed extended (B,A) -> Q result."""

    def __init__(self, case, expected_site):
        if case.site != expected_site:
            raise ValueError("switch basis, metadata, index or epoch differs")
        _validate_words(case)
        self._case = case
        self._rotating = case.site.operation == "rotation"
        self._digits = tuple(
            tuple(_eval(lift(case.inputs[1 if self._rotating else 2], digit), q) for q in case.site.basis)
            for digit in case.site.digits
        )
        self._extended = None

    def stage_pair(self):
        if self._digits is None or self._extended is not None:
            raise ValueError("extended pair already staged or switch spent")
        # Claim on entry. Failure drops the local digits and leaves the
        # switch spent; only a complete (B,A) pair moves to retirement.
        digits, self._digits = self._digits, None
        case = self._case
        q_count = len(case.site.basis) - 2
        p = prod(case.site.basis[-2:])
        pair = []
        for component in range(2):
            towers = []
            for active_column, (key_column, q) in enumerate(zip(case.site.key_columns, case.site.basis, strict=True)):
                # Key P starts after full Q; digit P starts after active Q.
                terms = []
                for digit, key in zip(digits, case.keys, strict=True):
                    key_words = _eval(key[component][key_column], q)
                    terms.append(tuple(x * y % q for x, y in zip(digit[active_column], key_words, strict=True)))
                words = add(*terms)
                if self._rotating:
                    if component == 0 and active_column < q_count:
                        words = add(words, _eval(scale(p, case.inputs[0]), q))
                    words = _eval_permute(words, case.site.index)
                towers.append(_mod(words, q))
            pair.append(tuple(towers))
        self._extended = tuple(pair)
        self._digits = digits

    def retire_digits(self):
        if self._extended is None or self._digits is None:
            raise ValueError("retirement requires both extended components and live digits")
        self._digits = None

    def finish(self):
        if self._extended is None or self._digits is not None:
            raise ValueError("down-switch requires staged pair and retired digits")
        pair, self._extended = self._extended, None
        basis = self._case.site.basis
        extended = tuple(tuple(_coeff(tower, q) for tower, q in zip(component, basis, strict=True))
                         for component in pair)
        down_pair = tuple(_down_towers(component, basis) for component in extended)
        return extended, down_pair if self._rotating else _merge_product(self._case, down_pair)


def integer_reference(case):
    """Reconstruct full key coefficients, multiply over Z, divide over Z."""
    def crt(words, moduli, reduce):
        m = prod(moduli)
        total = sum((m // q) * (word * pow(m // q, -1, q) % q)
                    for q, word in zip(moduli, words, strict=True))
        return total % m if reduce else total

    rotating = case.site.operation == "rotation"
    source = case.inputs[1 if rotating else 2]
    digits = [tuple(crt((x % q for q in basis), basis, False) for x in source) for basis in DIGITS]
    raw_pair, final_pair = [], []
    for lane in range(2):
        accum = [0] * 8
        for digit, key in zip(digits, case.keys, strict=True):
            key_poly = [crt(words, FULL_KEY, True) for words in zip(*key[lane], strict=True)]
            for i, x in enumerate(digit):
                for j, y in enumerate(key_poly):
                    exponent = (i + j) * (case.site.index if rotating else 1) % 8
                    accum[exponent] += x * y
        if rotating and lane == 0:
            for j, x in enumerate(case.inputs[0]):
                accum[j * case.site.index % 8] += P * x
        raw = tuple(accum[j] - accum[j + 4] for j in range(4))
        final = []
        for j, x in enumerate(raw):
            remainder = crt((x % q for q in P_BASIS), P_BASIS, False)
            quotient, rem = divmod(x - remainder, P)
            check(rem == 0)
            final.append(quotient + (0 if rotating else case.inputs[lane][j]))
        raw_pair.append(tuple(_mod(raw, q) for q in EXTENDED))
        final_pair.append(tuple(_mod(final, q) for q in ACTIVE_Q))
    return tuple(raw_pair), tuple(final_pair)


def split_cases():
    return (generated_case(seed, op, index) for seed in (643, 644, 645)
            for op, index in (("product", 0), ("rotation", 3), ("rotation", 5), ("rotation", 7)))


def _check_noninvolutive_map():
    # Degree four uses root 2 modulo 17. Pin physical words as well as
    # inverse-transform parity, which also holds in natural order.
    check(_eval((0, 1, 0, 0), 17) == (2, 15, 8, 9))

    # Independent literals for X modulo 17, degree eight, root 3, and
    # X -> X^3. Here 3^-1 = 11 modulo 16, so inverse and forward differ.
    x = (0, 1, 0, 0, 0, 0, 0, 0)
    words = (3, 14, 5, 12, 10, 7, 11, 6)
    indices = (4, 5, 7, 6, 1, 0, 2, 3)
    expected = tuple(words[i] for i in indices)
    check(_eval(x, 17) == words and _eval_permute(words, 3) == expected
          and _coeff(expected, 17) == _mod(_signed_permute(x, 3), 17))

    # Use the real staged path with primes admitting primitive 16th roots.
    # c1=97 lifts to 97 in each digit. The Q limbs of each key hold P
    # times a monomial; the P limbs are zero, so unsigned down is exact.
    active_q = (17, 97, 113)
    p_basis = (241, 257)
    basis = active_q + p_basis
    key_basis = active_q + (193,) + p_basis
    p = prod(p_basis)
    site = replace(generated_case(643, "rotation", 3).site, slots=4, context="toy-N8",
                   basis=basis, digits=((17, 97), (113,)), key_basis=key_basis)

    def monomial(exponent, value):
        return tuple(value if j == exponent else 0 for j in range(8))

    keys = tuple(tuple(tuple(monomial(exponent, p % q) for q in key_basis) for exponent in pair)
                 for pair in ((1, 3), (2, 4)))
    case = Case(site, (monomial(5, 1), monomial(0, 97)), keys)
    switch = SplitSwitch(case, site)
    switch.stage_pair()
    switch.retire_digits()
    extended, final = switch.finish()
    # X -> X³: B = 97 X³ + 97 X⁶ - X⁷; A = -97 X - 97 X⁴.
    expected = ((0, 0, 0, 97, 0, 0, 97, -1), (0, -97, 0, 0, -97, 0, 0, 0))
    check(extended == tuple(tuple(_mod(scale(p, poly), q) for q in basis) for poly in expected))
    check(final == tuple(tuple(_mod(poly, q) for q in active_q) for poly in expected))


def _pin_split_cases(cases):
    # Freeze generated fixture fields independently of the three arithmetic
    # paths. Hashes cover case order, canonical words and full ordered QP keys.
    for case in cases:
        _validate_words(case)
    for field, pin in (
        ("site", "6d6d65bfd4b655c8d7a9de30c6f6324018c6009843b6b56af294af308d353c19"),
        ("inputs", "8923b1720cec63556758086ce127d8b5707e1765a828fcf985cdca9056fcb6d4"),
        ("keys", "bc69ddcc33d1a9b8af0436752b32840de661aae9bb7619d7f7aaa2727c1e21ed"),
    ):
        words = tuple(getattr(case, field) for case in cases)
        if sha256(repr(words).encode()).hexdigest() != pin:
            raise ValueError(f"generated split fixture {field} pin differs")


def compare_split_cases():
    generated = tuple(split_cases())
    _pin_split_cases(generated)
    _check_noninvolutive_map()
    cases = words = 0
    for case in generated:
        split = SplitSwitch(case, case.site)
        split.stage_pair()
        split.retire_digits()
        actual = split.finish()
        check(actual == unsplit(case) == integer_reference(case))
        cases += 1
        words += sum(len(tower) for pair in actual for component in pair for tower in component)
    return cases, words


def main():
    for sign in (-1, 1):
        check(fits((sign * P, 0, 0, 0), P))
        check(not fits((sign * (P + 1), 0, 0, 0), P))
        check(fits((1, sign, 0, 0), 2) and not fits((1, sign, 0, 0), 1))
    check([centered(x, P) for x in (P // 2, P // 2 + 1)] == [3248, -3248])
    check(lift((-1,), P_BASIS) == (P - 1,))  # unsigned, not nearest

    old = (1, -1, 0, 1)
    cases = wrong_round = wrong_order = 0
    for sign, err, x in product((-1, 1), (-39, 0, 39), (0, 1, -1, Q // 2, Q // 2 + 1)):
        s = (sign, 0, -1, 1)
        e = (err, -err, err, 0)
        digit = lift((x, -2, 3, -4), Q_BASIS)
        a = (-1, P // 2, P // 2 + 1, 2 * P + 7)
        b = add(scale(P, old), e, scale(-1, mul(a, s)))
        raw = [mul(digit, k) for k in (b, a)]
        f, g = map(sigma, raw)
        u, v = (lift(poly, P_BASIS) for poly in (f, g))
        secret = sigma(s)
        combined = add(down(f), mul(down(g), secret))
        actual = add(combined, scale(-1, sigma(mul(digit, old))))
        noise = sigma(mul(digit, e))
        numerator = add(noise, scale(-1, u), scale(-1, mul(v, secret)))
        check(all(abs(n) * 2 < Q * P and n == P * centered(y, Q)
                  for n, y in zip(numerator, actual, strict=True)))

        # Triangle bound at every root, in numerator units. Search the smallest
        # integer centered-lift caps exactly, including the adjacent rejected unit.
        check(all(0 <= y < 2 * Q for y in digit))
        bound = 4 * 2 * Q * 4 * abs(err)
        check(fits(noise, bound))
        for poly, weight in ((u, 1), (v, 3)):
            check(all(0 <= y < 2 * P for y in poly))
            residual = tuple(y - P for y in poly)
            lo, hi = -1, 4 * P
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if fits(residual, mid):
                    hi = mid
                else:
                    lo = mid
            check(fits(residual, hi) and (hi == 0 or not fits(residual, lo)))
            bound += weight * (4 * P + hi)
        check(fits(numerator, bound))
        nearest = [tuple((y - centered(y, P)) // P for y in poly) for poly in (f, g)]
        rounded = add(nearest[0], mul(nearest[1], secret))
        wrong_round += any((x - y) % Q for x, y in zip(rounded, combined, strict=True))
        wrong_order += [sigma(lift(poly, P_BASIS)) for poly in raw] != [u, v]
        cases += 1
    check(cases == wrong_round == wrong_order == 30)
    print("toy exact identities and bounds:", cases,
          "nearest mismatches:", wrong_round, "pre-permutation lift mismatches:", wrong_order)
    cases, words = compare_split_cases()
    print("toy split/unsplit/integer parity:", cases, "cases;", words, "extended and final words per path")


if __name__ == "__main__":
    main()
