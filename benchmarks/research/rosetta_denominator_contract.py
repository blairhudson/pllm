"""Generated-only reference for a width-four pre-reciprocal ROSETTA tap.

Closed rational intervals stand in for outward-rounded producer certificates.
Bindings model equality checks, not authentication or proof of ciphertext
provenance. The exact export control is arithmetic only; no native path gets
an export budget from this module.
"""

from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, floor

from rosetta_guarded_q25 import BETA, GRID, MAX_FORWARD_NORM, PBS_ERROR, Q25, f1


WIDTH = 4
WEIGHT_UNIT = 1 << 12
PHASE_SCALE = Q25 // WEIGHT_UNIT
# Charge all four independent half-Q12 errors, even if one weight is exact.
Q12_RADIUS = Fraction(WIDTH * PHASE_SCALE, 2 * WEIGHT_UNIT)


@dataclass(frozen=True)
class TapBinding:
    source: str
    graph: str
    lane: int
    level: int
    context: str
    key: str
    request: str


@dataclass(frozen=True)
class ErrorBudget:
    producer: Fraction  # Denominator units, excluding the four Q12 rounds.
    export: Fraction  # Q25 codes, including all conversion steps.

    def radius(self):
        if self.producer < 0 or self.export < 0:
            raise ValueError("negative error allowance")
        return ceil(PHASE_SCALE * self.producer + Q12_RADIUS + self.export)


def tap_interval(weights, threshold):
    """Ideal sum of four max-shift weights, at least one exactly one.

    Producer trace: round each weight to nearest Q12 (ties to even), add
    the four integers, interpret as a real sum, subtract public threshold,
    then export with gain 8192 codes per denominator unit. No reciprocal.
    """
    if (
        len(weights) != WIDTH
        or type(threshold) not in (int, Fraction)
        or any(type(value) not in (int, Fraction) for interval in weights for value in interval)
        or any(not 0 <= lo <= hi <= 1 for lo, hi in weights)
        or (Fraction(1), Fraction(1)) not in weights
    ):
        raise ValueError("invalid maximum-shift weight intervals")
    lower, upper = (sum(endpoints) for endpoints in zip(*weights, strict=True))
    return PHASE_SCALE * (lower - threshold), PHASE_SCALE * (upper - threshold)


def exact_q12_phase(weights, threshold):
    numerator = sum(round(weight * WEIGHT_UNIT) for weight in weights)
    return PHASE_SCALE * (Fraction(numerator, WEIGHT_UNIT) - threshold)


def clearance(lower, upper, offset):
    """Minimum distance to a periodic boundary over a closed interval."""
    period = GRID // 2
    previous = offset + ((lower - offset) // period) * period
    return max(0, min(lower - previous, previous + period - upper))


def prove_ingress(expected, supplied, weights, threshold, alignment, errors):
    """Check a certificate against independently fixed threshold and alignment."""
    if supplied != expected:
        raise ValueError("wrong tap binding")
    if type(alignment) is not int:
        raise ValueError("alignment must be integral Q25 codes")
    lower, upper = tap_interval(weights, threshold)
    original = ((lower + BETA) // GRID, (upper + BETA) // GRID)
    start, end = lower + alignment + BETA, upper + alignment + BETA
    if original[0] != original[1] or (start // GRID, end // GRID) != original:
        raise ValueError("alignment does not preserve one original floor cell")
    radius = errors.radius()
    d1 = clearance(start, end, 0)
    if radius >= d1:
        raise ValueError("first LUT guard")
    correction = f1(start % GRID)
    d2 = clearance(start - correction, end - correction, GRID // 4)
    if radius + PBS_ERROR >= d2:
        raise ValueError("second LUT guard")
    return original[0] * GRID % Q25, d1, d2, radius


def word_rounding_witness(intermediate):
    """Canonical near-half masks align with a balanced norm-1000 ternary key.

    Works for odd 27-bit geometries; this is a worst-case arithmetic
    witness, not a distribution or reachability claim about OpenFHE.
    """
    if not (1 << 26) <= intermediate < (1 << 27) or intermediate % 2 == 0:
        raise ValueError("expected an odd 27-bit intermediate modulus")
    residue = (intermediate + 1) // 2 + 32
    mask = residue * pow(Q25, -1, intermediate) % intermediate
    key = (1,) * 500 + (-1,) * 500 + (0,) * 305
    masks = (mask,) * 500 + (intermediate - mask,) * 500 + (0,) * 305
    dot = sum(a * s for a, s in zip(masks, key, strict=True))
    nominal = 2944 + 17 * GRID
    body = (dot + round(Fraction(nominal * intermediate, Q25))) % intermediate
    words = (*masks, body)
    assert all(0 <= word < intermediate for word in words)
    # Mirror the pinned binary64 operation order, with an exact cross-check.
    rounded = tuple(floor(0.5 + float(v) * Q25 / intermediate) % Q25 for v in words)
    exact = tuple(floor(Fraction(1, 2) + Fraction(v * Q25, intermediate)) for v in words)
    assert rounded == tuple(word % Q25 for word in exact)
    assert sum(map(abs, key)) == MAX_FORWARD_NORM
    before = Fraction(((body - dot) % intermediate) * Q25, intermediate)
    assert abs(before - nominal) < Fraction(1, 2)
    after = rounded[-1] - sum(a * s for a, s in zip(rounded[:-1], key, strict=True))
    return (after - before + Q25 // 2) % Q25 - Q25 // 2


def refuses(reason, operation, *args):
    try:
        operation(*args)
    except ValueError as error:
        assert str(error) == reason
    else:
        raise AssertionError(f"expected refusal: {reason}")


def main():
    binding = TapBinding("generated", "width4-q12-sum-minus-threshold", 0, 2, "exact-control", "key", "request")
    weights = (Fraction(1), Fraction(3, 4), Fraction(1, 4), Fraction(1, 4))
    point = tuple((weight, weight) for weight in weights)
    exact = ErrorBudget(Fraction(0), Fraction(0))
    assert Q12_RADIUS == 4
    assert exact_q12_phase(weights, Fraction(2)) == 2048
    q12_ties = (Fraction(1), Fraction(1, 8192), Fraction(3, 8192), Fraction(0))
    assert exact_q12_phase(q12_ties, Fraction(1)) == 4  # even endpoints 0 and 2
    assert prove_ingress(binding, binding, point, Fraction(2), 896, exact) == (0, 1024, 1024, 4)
    assert prove_ingress(binding, binding, point, Fraction(5, 2), 896, exact)[0] == Q25 - GRID
    assert prove_ingress(binding, binding, point, Fraction(2) - Fraction(Q25, PHASE_SCALE), 896, exact)[0] == 0

    # Nonzero interval: one phase code either side of the nominal sum.
    delta = Fraction(1, PHASE_SCALE)
    enclosed = (*point[:-1], (weights[-1] - delta, weights[-1] + delta))
    assert prove_ingress(binding, binding, enclosed, Fraction(2), 896, exact)[1:] == (1023, 1023, 4)
    endpoint = ErrorBudget(Fraction(1, PHASE_SCALE), Fraction(185))
    assert prove_ingress(binding, binding, point, Fraction(2), 896, endpoint)[-1] == 190
    refuses("second LUT guard", prove_ingress, binding, binding, point, Fraction(2), 896,
            replace(endpoint, export=Fraction(186)))
    refuses("second LUT guard", prove_ingress, binding, binding, point, Fraction(2), 0, exact)

    # Original floor tie is at p=-128, with equality in the upper cell.
    tie = sum(weights) + Fraction(BETA, PHASE_SCALE)
    refuses("first LUT guard", prove_ingress, binding, binding, point, tie, 0, exact)
    refuses("first LUT guard", prove_ingress, binding, binding, point, tie, 4, exact)
    refuses("second LUT guard", prove_ingress, binding, binding, point, tie, 5, exact)
    assert prove_ingress(binding, binding, point, tie, 3072, exact)[0] == 0
    refuses("alignment does not preserve one original floor cell", prove_ingress,
            binding, binding, point, tie + delta, 3072, exact)
    refuses("alignment does not preserve one original floor cell", prove_ingress,
            binding, binding, enclosed, tie, 3072, exact)

    for field in ("source", "graph", "lane", "level", "context", "key", "request"):
        supplied = replace(binding, **{field: 1 if field == "lane" else 3 if field == "level" else "wrong"})
        refuses("wrong tap binding", prove_ingress, binding, supplied, point, Fraction(2), 896, exact)

    rounding = word_rounding_witness((1 << 27) - 4095)
    per_word_bound = Fraction(1 + MAX_FORWARD_NORM, 2)
    assert 499 < abs(rounding) <= per_word_bound
    refuses("second LUT guard", prove_ingress, binding, binding, point, Fraction(2), 896,
            replace(exact, export=per_word_bound))
    print("width-four denominator contract passed; exact control admits, coherent rounding exceeds 499 codes")


if __name__ == "__main__":
    main()
