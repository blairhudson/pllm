"""Exact toy one-digit HYBRID arithmetic in Z[X]/(X^4+1); no encryption."""

from itertools import product
from math import prod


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


if __name__ == "__main__":
    main()
