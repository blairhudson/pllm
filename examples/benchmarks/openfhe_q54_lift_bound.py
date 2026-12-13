"""Checkpoint-free, integer-enclosed Q54 second-lift experiment."""

from hashlib import sha256
from math import isqrt, prod
from random import Random
from struct import pack
from time import perf_counter

from examples.benchmarks import openfhe_q54_switch_oracle as oracle


DEGREE = 1 << 17
SCALE_BITS = 50
S = 1 << SCALE_BITS
INTERVAL = 1 << 80
CUTOFF = 14091
STREAMS = 42
P_BASIS = (
    1152921504598720513, 1152921504592429057, 1152921504581419009, 1152921504580894721,
    1152921504578273281, 1152921504577748993, 1152921504577486849, 1152921504568836097,
    1152921504565166081, 1152921504563331073, 1152921504556515329, 1152921504555466753,
    1152921504554156033, 1152921504552583169, 1152921504542883841, 1152921504538951681,
    1152921504537378817, 1152921504531873793, 1152921504521650177, 1152921504509853697,
)


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def coefficients(size, basis, towers):
    """Floor each unsigned CRT summand before subtracting the bias once."""
    modulus = prod(basis)
    bias = len(basis) // 2
    words = [0] * size
    for prime, (label, residues) in zip(basis, towers, strict=True):
        require(prime == label, "wrong residue tower order")
        inverse = pow(modulus // prime, -1, prime)
        for index, residue in zip(range(size), residues, strict=True):
            if not 0 <= residue < prime:
                raise ArithmeticError("noncanonical tower residue")
            words[index] += ((residue * inverse % prime) << SCALE_BITS) // prime
    return [word - bias * S for word in words]


def ceil_sqrt(square):
    root = isqrt(square)
    return root + (root * root < square)


def half_angle(cosine):
    low, high = cosine
    # Square Q80 endpoints using exact rational radicands; INTERVAL is even.
    return (
        (isqrt((INTERVAL + low) * (INTERVAL // 2)),
         ceil_sqrt((INTERVAL + high) * (INTERVAL // 2))),
        (isqrt((INTERVAL - high) * (INTERVAL // 2)),
         ceil_sqrt((INTERVAL - low) * (INTERVAL // 2))),
    )


def floor_cell(interval):
    low, high = interval
    cell = low >> (80 - SCALE_BITS)
    require(cell == high >> (80 - SCALE_BITS), "twiddle straddles a Q50 cell")
    return cell


def transform_plan(size, tower_count):
    """Build an immutable odd-root transform plan safe to share or cache."""
    require(size >= 2 and size & (size - 1) == 0, "degree must be a power of two")
    order = [0]
    stages = []
    intervals = [((0, 0), (INTERVAL, INTERVAL))]
    error = tower_count
    width = 1
    while width < size:
        order = [2 * index for index in order] + [2 * index + 1 for index in order]
        stages.append(tuple((floor_cell(real), floor_cell(imag)) for real, imag in intervals))
        # The exact partial sum has magnitude at most (tower_count/2)*width.
        # Inductive error < S adds at most one to that magnitude.
        require(error < S, "partial-sum error exceeds one unscaled unit")
        magnitude = (tower_count // 2) * width + 1
        error = 2 * error + 2 * magnitude + 2
        width *= 2
        if width < size:
            first_half = [half_angle(real) for real, _ in intervals]
            intervals = first_half + [((-hi, -lo), imag) for (lo, hi), imag in reversed(first_half)]
    return tuple(order), tuple(stages), error


def transform(words, order, stages):
    """Odd-root evaluations in increasing root exponent, in Q50 units."""
    real = [words[index] for index in order]
    imag = [0] * len(words)
    for twiddles in stages:
        width = len(twiddles)
        for start in range(0, len(words), 2 * width):
            for j, (cosine, sine) in enumerate(twiddles):
                a, b = start + j, start + j + width
                br, bi = real[b], imag[b]
                pr = (cosine * br - sine * bi) >> SCALE_BITS
                pi = (sine * br + cosine * bi) >> SCALE_BITS
                ar, ai = real[a], imag[a]
                real[a], real[b] = ar + pr, ar - pr
                imag[a], imag[b] = ai + pi, ai - pi
    return real, imag


def magnitude_bounds(square, error):
    return max(0, isqrt(square) - error), ceil_sqrt(square) + error


def classify(lower, upper, cutoff):
    if upper <= cutoff:
        return "fit"
    if lower > cutoff:
        return "definite rejection"
    return "unresolved refusal"


def check_toy():
    basis = oracle.P_BASIS
    modulus = prod(basis)
    order, stages, error = transform_plan(4, len(basis))
    for sign in (-1, 1):
        raw = (sign, -sign * 654, sign * 7111, -sign * 300)
        centered = tuple(value - modulus for value in oracle.lift(raw, basis))
        words = coefficients(4, basis, ((p, (value % p for value in raw)) for p in basis))
        require(all(0 <= value * S - word * modulus < len(basis) * modulus
                    for value, word in zip(centered, words, strict=True)),
                "toy lift disagrees with exact unsigned CRT")
        real, imag = transform(words, order, stages)
        square = max(r * r + i * i for r, i in zip(real, imag, strict=True))
        for cap in (1, 4):
            verdict = classify(*magnitude_bounds(square, error), cap * S)
            exact = oracle.fits(centered, cap * modulus)
            require(verdict == ("fit" if exact else "definite rejection"), "toy root bound disagrees")

        # X at successive odd eighth roots has signs ++, -+, --, +-.
        real, imag = transform([0, sign * S, 0, 0], order, stages)
        require([(r * sign > 0, i * sign > 0) for r, i in zip(real, imag, strict=True)]
                == [(True, True), (False, True), (False, False), (True, False)],
                "toy odd-root order or sign changed")
        for offset, verdict in ((0, "fit"), (1, "definite rejection")):
            cap = CUTOFF * S
            coordinate = sign * (cap + offset)
            require(oracle.fits((coordinate, 0, 0, 0), cap) == (offset == 0)
                    and classify(*magnitude_bounds(coordinate**2, 0), cap) == verdict,
                    "inclusive cutoff or adjacent rejection changed")
        require(classify(*magnitude_bounds(cap**2, error), cap) == "unresolved refusal",
                "overlapping enclosure must refuse without definite rejection")


def synthetic_towers(seed):
    rng = Random(seed)
    for prime in P_BASIS:
        yield prime, (rng.randrange(prime) for _ in range(DEGREE))


def main():
    start = perf_counter()
    check_toy()
    require(sha256(pack("<20Q", *P_BASIS)).hexdigest()
            == "35ca8f1c7be9aedce931627f98d2c1768c6e3188f135fc6cd769af2275fcdf0a",
            "ordered Q54 P basis changed")
    order, stages, error = transform_plan(DEGREE, len(P_BASIS))
    require(error == 25427964 and CUTOFF == 14091, "Q54 predicate changed")
    counts = dict.fromkeys(("fit", "definite rejection", "unresolved refusal"), 0)
    maximum = 0
    for stream in range(STREAMS):
        words = coefficients(DEGREE, P_BASIS, synthetic_towers(643 + stream))
        real, imag = transform(words, order, stages)
        square = max(r * r + i * i for r, i in zip(real, imag, strict=True))
        lower, upper = magnitude_bounds(square, error)
        maximum = max(maximum, square)
        counts[classify(lower, upper, CUTOFF * S)] += 1
        del words, real, imag
    print(f"public synthetic Q54: {STREAMS} streams, degree {DEGREE}, inclusive cutoff {CUTOFF}")
    print(f"maximum root magnitude: {magnitude_bounds(maximum, error)} / {S}")
    print(f"verdict counts: {counts}")
    print(f"elapsed: {perf_counter() - start:.3f} s")


if __name__ == "__main__":
    main()
