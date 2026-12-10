"""Independent word and error check for the pinned, no-key public CKKS control."""

import argparse
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt, prod
import sys

ORDER = 1 << 17
ALLOWANCE = F(1, 10**10)
SCORES = (F(0), F(-1, 4), F(-1, 2), F(-3, 4))
MASK = (F(1), F(0), F(0), F(0))
CONSTANTS = (F(1376, 3 * 4096), F(1944, 4096), F(12244, 3 * 4096), F(1))
VERSION = "pllm-rosetta-public-encoder-v1"
MAX_TRANSCRIPT = 32768
FAULTS = {
    "layout": ("scores-meta", 3, "2"),
    "scale": ("mask-meta", 4, "0x1p0"),
    "basis": ("P", 2, "1"),
    "packed-word": ("scores", 3, "1"),
    "carry": ("c0", 3, "0"),
    "alignment": ("align", 3, "1"),
    "half": ("half", 3, "0"),
}


def prime(n):
    """Deterministic Miller–Rabin for these unsigned 64-bit candidates."""
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        x = pow(base, d, n)
        if x in (0, 1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def seek(candidate, step, used=()):
    while candidate in used or not prime(candidate):
        candidate += step
    return candidate


def root(q):
    """Minimum primitive ORDER-th root, independent of generator selection."""
    for a in range(2, q):
        x = pow(a, (q - 1) // ORDER, q)
        if pow(x, ORDER // 2, q) == q - 1:
            break
    y = x
    minimum = x
    square = x * x % q
    for _ in range(1, ORDER // 2):
        y = y * square % q
        minimum = min(minimum, y)
    return minimum


def binary64(value):
    return F.from_float(float(value))


def half_away(value):
    if value < 0:
        return -half_away(-value)
    return int(value + F(1, 2))


@lru_cache(maxsize=1)
def profile():
    # Generate from public SinglePrimeModuliGen/PrecomputeCRTTables rules.
    drops = [seek(2**40 + 1, ORDER)]
    scale = F(drops[0])
    for i in range(19):
        scale = binary64(binary64(scale**2) / drops[-1])
        step = -ORDER if i % 2 == 0 else ORDER
        centered = half_away(scale) // ORDER * ORDER + 1
        drops.append(seek(centered + 2 * step, step, drops))
    top = 2**60 + 1
    q = (seek(top - ORDER, -ORDER), *reversed(drops))
    p = []
    previous = seek(top, ORDER)
    for _ in range(8):
        previous = seek(previous - ORDER, -ORDER, q)
        p.append(previous)
    scales = [F(q[-1])]
    for drop in drops[:3]:
        scales.append(binary64(binary64(scales[-1]**2) / drop))
    return tuple((m, root(m)) for m in q), tuple((m, root(m)) for m in p), tuple(scales)


def sqrt_interval(interval):
    denominator = 1 << 100
    lower, upper = (isqrt(int(x * denominator**2)) for x in interval)
    return F(lower, denominator), F(upper + 1, denominator)


def times(interval, value):
    return tuple(sorted(value * endpoint for endpoint in interval))


def cosines():
    """Directed cos(k*pi/8) via nested radicals and exact symmetries."""
    u = sqrt_interval((F(1, 2), F(1, 2)))
    c = sqrt_interval(tuple((1 + x) / 2 for x in u))
    s = sqrt_interval(tuple((1 - x) / 2 for x in reversed(u)))
    first = ((F(1), F(1)), c, u, s, (F(0), F(0)))
    top = first + tuple(times(first[i], -1) for i in (3, 2, 1, 0))
    return top + top[-2:0:-1]


def coefficient_intervals(lanes):
    # Invert the four roots zeta^1, zeta^5, zeta^9, zeta^13 and conjugates
    # directly; no FFT butterfly or libm evaluation from the backend.
    cos = cosines()
    intervals = []
    for index in range(8):
        pieces = [times(cos[(index * exponent) % 16], value / 4)
                  for exponent, value in zip((1, 5, 9, 13), lanes, strict=True)]
        intervals.append(tuple(map(sum, zip(*pieces, strict=True))))
    return intervals


def lift(interval, scale):
    low, high = times(interval, scale)
    word = half_away(low)
    if word != half_away(high):
        raise ValueError("undecided half cell")
    return word


def mul_word(operand, scale):
    product = binary64(binary64(operand) * scale)
    # Pinned operand range has logApprox=0, including the half-cell controls.
    # Accept contraction only when it cannot affect the integer lift.
    word = int(binary64(product + F(1, 2)))
    if int(binary64(binary64(operand) * scale + F(1, 2))) != word:
        raise ValueError("ambiguous scalar lift")
    return word


def artifacts():
    _, _, scales = profile()
    for name, lanes, level in (("scores", SCORES, 0), ("mask", MASK, 3)):
        ideal = coefficient_intervals(lanes)
        yield name, level, scales[level], ideal, [lift(i, scales[level]) for i in ideal]
    for i, (name, value) in enumerate(zip(("c3", "c2", "c1", "c0"), CONSTANTS, strict=True)):
        level = max(0, i - 1)
        scale = scales[level]
        word = mul_word(value, scale)
        if i:
            word *= half_away(scale)
            scale = binary64(scale**2)
        yield name, level, scale, [(value, value)], [word]
    for level in range(2):
        # The level-0 input starts at S0. Match the target degree-2 scale
        # before the common rescale. Include metadata retagging in the gain.
        target = binary64(scales[level]**2)
        operand = F(1) if level == 0 else binary64(binary64(target / scales[0]) / scales[0])
        word = mul_word(operand, scales[0])
        yield "align", level, target / scales[0], [(F(1), F(1))], [word]
    for delta in (-F(1, 2**42), F(0), F(1, 2**42)):
        value = F(1, 2) + delta
        yield "half", 0, scales[0], [(value, value)], [mul_word(value, scales[0])]


def expected():
    q, p, scales = profile()
    yield VERSION
    for name, basis in (("Q", q), ("P", p)):
        yield " ".join([name, *(str(word) for tower in basis for word in tower)])
    yield " ".join(["scales", *(float(value).hex() for scale in scales
                               for value in (scale, binary64(scale**2)))])
    for name, level, scale, _, words in artifacts():
        if name in ("scores", "mask"):
            yield f"{name}-meta {level} 1 4 {float(scale).hex()}"
        if name == "align":
            yield f"align-meta {level} 2 {float(binary64(scales[level]**2)).hex()}"
        active = q[:len(q) - level]
        if 2 * max(map(abs, words)) >= prod(modulus for modulus, _ in active):
            raise ValueError("nonunique centered lift")
        for modulus, unity_root in active:
            yield " ".join([name, str(modulus), str(unity_root),
                            *(str(word % modulus) for word in words)])


def normalize(line):
    tokens = line.split()
    if tokens and tokens[0] in ("scales", "scores-meta", "mask-meta", "align-meta"):
        start = 1 if tokens[0] == "scales" else len(tokens) - 1
        tokens[start:] = [float.fromhex(token).hex() for token in tokens[start:]]
    return " ".join(tokens)


def verify(data):
    if len(data) > MAX_TRANSCRIPT:
        raise ValueError("oversize transcript")
    lines = data.splitlines()
    for index, (actual, required) in enumerate(zip(lines, expected(), strict=True), 1):
        if normalize(actual) != required:
            raise ValueError(f"artifact mismatch at line {index} ({required.split()[0]})")
    bounds = []
    for name, level, scale, intervals, words in artifacts():
        radius = max(abs(F(word) / scale - endpoint)
                     for (lo, hi), word in zip(intervals, words, strict=True)
                     for endpoint in (lo, hi))
        if radius > ALLOWANCE:
            raise ValueError(f"error allowance exceeded for {name} level {level}")
        bounds.append((name, level, radius))
    return bounds


def mutate(data, fault):
    prefix, column, replacement = FAULTS[fault]
    lines = data.splitlines()
    for i, line in enumerate(lines):
        tokens = line.split()
        if tokens and tokens[0] == prefix:
            if len(tokens) <= column or tokens[column] == replacement:
                raise ValueError(f"cannot inject {fault}")
            tokens[column] = replacement
            lines[i] = " ".join(tokens)
            return "\n".join(lines)
    raise ValueError(f"cannot inject {fault}")


def self_check():
    q, p, scales = profile()
    assert tuple(m for m, _ in q[-1:-4:-1]) == (1099512938497, 1099510054913, 1099516870657)
    assert len(q) == 21 and len(p) == 8 and set(q).isdisjoint(p)
    assert float(binary64(scales[3]**2)).hex() == "0x1.000060002b400p+80"
    items = list(artifacts())
    assert items[0][-1][0] == half_away(-F(3, 8) * scales[0])
    assert items[1][-1][0] == half_away(scales[3] / 4)
    assert items[5][-1][0] > 2**64  # full scalar contains a high CRT carry
    assert [entry[-1][0] for entry in items[-3:]] == [int(scales[0]) // 2,
                                                     int(scales[0]) // 2 + 1,
                                                     int(scales[0]) // 2 + 1]
    assert lift((F(-1, 2), F(-1, 2)), 1) == -1
    data = "\n".join(expected())
    assert len(verify(data)) == len(items)
    for fault in FAULTS:
        mutated = mutate(data, fault)
        try:
            verify(mutated)
        except ValueError as error:
            assert str(error).startswith("artifact mismatch")
            continue
        raise AssertionError(f"accepted mutation: {fault}")
    try:
        lift((F(49, 100), F(51, 100)), 1)
    except ValueError:
        return
    raise AssertionError("accepted an undetermined half cell")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--fault", choices=FAULTS)
    args = parser.parse_args()
    if args.self_check:
        self_check()
        print("public encoder reference and refusal controls passed (synthetic transcript)")
        return
    try:
        data = sys.stdin.read(MAX_TRANSCRIPT + 1)
        if args.fault:
            verify(data)  # A broken source transcript is not fault evidence.
            data = mutate(data, args.fault)
        bounds = verify(data)
    except (ValueError, OverflowError) as error:
        parser.exit(1, f"public encoder certificate refused: {error}\n")
    for name, level, radius in bounds:
        # Round the published upper bound upward, in units of 1e-18.
        units = -(-radius.numerator * 10**18 // radius.denominator)
        print(f"{name} level={level} normalized_error_le={units}e-18")


if __name__ == "__main__":
    main()
