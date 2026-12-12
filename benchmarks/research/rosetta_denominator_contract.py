"""Generated-only reference for a width-four pre-reciprocal ROSETTA tap.

Closed rational intervals stand in for outward-rounded producer certificates.
Bindings model equality checks, not authentication or proof of ciphertext
provenance. The exact export control is arithmetic only; no native path gets
an export budget from this module.
"""

from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, floor

from rosetta_guarded_q25 import (
    BETA, FAMILY_OFFSET, FORWARD_WIDTH, GRID, MAX_FORWARD_NORM, PBS_ERROR, Q25,
    centered, f1,
)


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

    Arithmetic after extraction and before either LUT. This does not imply
    the preceding keyed pipeline emits these words or that they are likely.
    """
    if not Q25 < intermediate or intermediate % 2 == 0:
        raise ValueError("expected an odd intermediate modulus above Q25")
    residue = (intermediate + 1) // 2 + 32
    mask = residue * pow(Q25, -1, intermediate) % intermediate
    half_norm = MAX_FORWARD_NORM // 2
    zeroes = FORWARD_WIDTH - MAX_FORWARD_NORM
    key = (1,) * half_norm + (-1,) * half_norm + (0,) * zeroes
    masks = (mask,) * half_norm + (intermediate - mask,) * half_norm + (0,) * zeroes
    dot = sum(a * s for a, s in zip(masks, key, strict=True))
    nominal = FAMILY_OFFSET + 17 * GRID
    body = (dot + round(Fraction(nominal * intermediate, Q25))) % intermediate
    words = (*masks, body)
    assert all(0 <= word < intermediate for word in words)
    scaled = tuple(Fraction(v * Q25, intermediate) for v in words)
    rounded = tuple(floor(Fraction(1, 2) + value) for value in scaled)
    errors = tuple(code - value for code, value in zip(rounded, scaled, strict=True))
    assert all(-Fraction(1, 2) < error <= Fraction(1, 2) for error in errors)
    # Cross-check each generated word against the pinned binary64 operation
    # order. The exact half-code bound is not a uniform binary64 guarantee.
    assert rounded == tuple(floor(0.5 + float(v) * Q25 / intermediate) for v in words)
    norm = sum(map(abs, key))
    assert norm == MAX_FORWARD_NORM
    bound = Fraction(1 + norm, 2)  # body plus norm-weighted mask errors
    before = Fraction(((body - dot) % intermediate) * Q25, intermediate)
    assert abs(before - nominal) < Fraction(1, 2)
    after = (rounded[-1] - sum(a * s for a, s in zip(rounded[:-1], key, strict=True))) % Q25
    error = centered(after - before, Q25)
    assert error == errors[-1] - sum(e * s for e, s in zip(errors[:-1], key, strict=True))
    assert 499 < abs(error) <= bound
    print(f"Extracted LWE → Q25 component switch, modulus {intermediate}, before guarded LUTs:")
    print("  Body generated by phase rounding (nearest, ties even); switch floor(1/2 + word*Q25/q).")
    print("  Switch ties go up; pinned binary64 multiply/divide/add agrees on these words.")
    print(f"  Mask words {mask} (+1, {half_norm} copies), {intermediate - mask} "
          f"(-1, {half_norm} copies), 0 (zero key, {zeroes} copies); body {body}.")
    print(f"  Rounded mask codes {rounded[0]}, {rounded[half_norm]}, 0; body {rounded[-1]}.")
    print(f"  Nominal {nominal}; exact pre-switch phase {before}; Q25 phase {after}; error {error}.")
    print(f"  Exact triangle bound (1 + {norm})/2 = {bound} Q25 codes.")
    return error


def check_selector_collision():
    # Keep the denominator in Q20 through selection. This is a separate
    # control from the Q12 producer above; it gives export an exact input.
    threshold = Fraction(2)
    q20 = 1 << 20
    cases = []
    for last_weight in (Fraction(1, 4) - Fraction(1, q20), Fraction(1, 4)):
        weights = (Fraction(1), Fraction(1, 2), Fraction(1, 4), last_weight)
        denominator = sum(weights)
        encoded = denominator * q20
        assert encoded.denominator == 1
        point = tuple((weight, weight) for weight in weights)
        phase, upper = tap_interval(point, threshold)
        assert phase == upper == PHASE_SCALE * (denominator - threshold)
        selector = int(denominator >= threshold)
        exported = floor(phase + Fraction(1, 2)) % Q25
        assert exported == round(phase) % Q25  # independent of the tie rule here
        absolute_phase = PHASE_SCALE * denominator
        absolute_export = floor(absolute_phase + Fraction(1, 2)) % Q25
        cases.append((encoded, selector, exported, absolute_export))
        print(f"  Q20 {encoded} = {denominator}; selector [d >= {threshold}] = {selector}; "
              f"exact phases {absolute_phase} unshifted / {phase} shifted; "
              f"Q25 exports {absolute_export} / {exported}.")
    lower, upper = cases
    assert upper[0] - lower[0] == 1
    assert lower[1] != upper[1] and lower[2:] == upper[2:]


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

    # Setting 35 from rosetta_intermediate.SETTINGS, one of the profiles
    # that fits the conditional ledger only with a separate rounding model.
    rounding = word_rounding_witness(34362359809)
    per_word_bound = Fraction(1 + MAX_FORWARD_NORM, 2)
    for export in (abs(rounding), per_word_bound):
        refuses("second LUT guard", prove_ingress, binding, binding, point, Fraction(2), 896,
                replace(exact, export=export))
    print(f"Exact Q20 denominator → threshold-subtracted export at {PHASE_SCALE} codes/unit "
          "(before LUTs or reciprocal):")
    print("  Selector equality goes to the upper segment; export rounds nearest, ties up "
          "(ties-even agrees here).")
    check_selector_collision()
    print("width-four denominator contract passed; component rounding refuses and exact export collides")


if __name__ == "__main__":
    main()
