"""Generated-only reference for a width-four pre-reciprocal ROSETTA tap.

Closed rational intervals stand in for outward-rounded producer certificates.
Bindings model equality checks, not authentication or proof of ciphertext
provenance. The exact export control is arithmetic only; no native path gets
an export budget from this module. The reciprocal selector controls likewise
use synthetic clear phases, with no encrypted implementation or qualification.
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

Q20 = 1 << 20
INPUT_PHASE_SCALE = 1 << 16
INPUT_PHASE_ERROR = INPUT_PHASE_SCALE // 64
SEGMENT_STARTS = tuple(Q20 << segment for segment in range(4))
RECIPROCAL_END = 16 * Q20
ROTATION_MODULUS = 4096
LOCAL_SWITCH = 1 << 35
SELECTOR_DIMENSION = 1024
# Synthetic odd 53-bit modulus, not an adopted prime or parameter.
SELECTOR_Q = (1 << 53) - 131071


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
    cases = []
    for last_weight in (Fraction(1, 4) - Fraction(1, Q20), Fraction(1, 4)):
        weights = (Fraction(1), Fraction(1, 2), Fraction(1, 4), last_weight)
        denominator = sum(weights)
        encoded = denominator * Q20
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


def comparison_phase(input_phase, threshold):
    """Affine comparison before any Q25 export, in original phase units."""
    return 2 * (input_phase - INPUT_PHASE_SCALE * threshold) + INPUT_PHASE_SCALE


def switched_phase(body, masks, secret, source, target):
    """Plus-phase clear oracle: component RNE, then exact modular accumulation."""
    phase = round(Fraction(body * target, source)) + sum(
        bit * round(Fraction(mask * target, source))
        for mask, bit in zip(masks, secret, strict=True)
    )
    return centered(phase, target)


def component_rounding_bound(secret_norm, target, units_per_turn):
    """Body plus norm-weighted masks, expressed in requested units per turn."""
    return Fraction((1 + secret_norm) * units_per_turn, 2 * target)


def check_comparison_switch():
    q = SELECTOR_Q
    inv2 = pow(2, -1, q)
    masks = (64,) * SELECTOR_DIMENSION
    secret = (1,) * SELECTOR_DIMENSION
    mask_phase = sum(mask * bit for mask, bit in zip(masks, secret, strict=True))
    perturbations = (-2 * INPUT_PHASE_ERROR, 0, 2 * INPUT_PHASE_ERROR)
    switch_cases = (
        (-1, q - 131072, (-16, 0, 16), (-1056, -1024, -992)),
        (0, 0, (1008, 1024, 1040), (992, 1024, 1056)),
    )
    margin = INPUT_PHASE_SCALE - 2 * INPUT_PHASE_ERROR
    assert margin == 63488
    bound46, bound47 = (
        component_rounding_bound(sum(secret), 1 << bits, q) for bits in (46, 47)
    )
    assert Fraction(margin) < bound46
    assert bound47 < 32800 < margin
    # Over the entire declared X grid the signed comparison stays centered.
    # Using 2^53 in the numerator also bounds every odd 53-bit source q.
    bound47_ceiling = component_rounding_bound(sum(secret), 1 << 47, 1 << 53)
    assert bound47_ceiling == 32800 and margin - bound47_ceiling == 30688
    for threshold in SEGMENT_STARTS[1:]:
        for endpoint in (Q20, RECIPROCAL_END - 1):
            assert abs(comparison_phase(endpoint * INPUT_PHASE_SCALE, threshold)) + (
                2 * INPUT_PHASE_ERROR + bound46
            ) < Fraction(q, 2)
        for offset, body, expected46, expected47 in switch_cases:
            nominal = comparison_phase(INPUT_PHASE_SCALE * (threshold + offset), threshold)
            assert nominal == (-65536 if offset == -1 else 65536)
            for error, word46, word47 in zip(
                perturbations, expected46, expected47, strict=True
            ):
                # Invert the affine map modulo q to check these are coherent
                # D components for a C_X with exactly the stated input error.
                perturbed_body = (body + error) % q
                input_body = (inv2 * (perturbed_body - INPUT_PHASE_SCALE)
                              + INPUT_PHASE_SCALE * threshold) % q
                input_mask_phase = inv2 * mask_phase % q
                input_phase = centered(input_body + input_mask_phase, q)
                assert input_phase == INPUT_PHASE_SCALE * (threshold + offset) + error // 2
                true_phase = centered(perturbed_body + mask_phase, q)
                assert true_phase == comparison_phase(input_phase, threshold) == nominal + error
                assert abs(true_phase) >= margin
                phase46 = switched_phase(perturbed_body, masks, secret, q, 1 << 46)
                phase47 = switched_phase(perturbed_body, masks, secret, q, 1 << 47)
                assert (phase46, phase47) == (word46, word47)
                assert abs(Fraction(phase46 * q, 1 << 46) - true_phase) <= bound46
                assert abs(Fraction(phase47 * q, 1 << 47) - true_phase) <= bound47
                assert (phase46 >= 0) == (offset == 0 or error >= 0)
                assert (phase47 >= 0) == (offset == 0)
    print(f"Q20 threshold D at all three K: nominal ±65536, perturbed margin {margin}.")
    print(f"  Synthetic q={q}, 1024 plus masks of 64, all-ones binary key.")
    print(f"  RNE switched K−1/K (b=q−131072/0) at D perturbations {perturbations}:")
    for offset, _, phases46, phases47 in switch_cases:
        print(f"  X=K{offset:+}: 46-bit {phases46}; 47-bit {phases47}.")
    for bits, bound in ((46, bound46), (47, bound47)):
        print(f"  {bits}-bit triangle bound {bound}; sign slack {margin - bound} (q phase units).")
    print(f"  Any odd 53-bit source: 47-bit switching < {bound47_ceiling}, "
          f"sign slack > {margin - bound47_ceiling} (q phase units).")


def local_index_cell(offset, step):
    return Fraction(2 * offset - step + 1, 2 * step)


def reciprocal_indices(encoded):
    if type(encoded) is not int or not Q20 <= encoded < RECIPROCAL_END:
        raise ValueError("outside reciprocal Q20 grid")
    segment = sum(encoded >= threshold for threshold in SEGMENT_STARTS[1:])
    step = 1 << (9 + segment)
    return segment, round(local_index_cell(encoded - SEGMENT_STARTS[segment], step))


def check_local_switch(step, grid_error, switch_bound):
    q = SELECTOR_Q
    # All active masks sit just below an RNE half-cell of the 35-bit modulus.
    mask = q // (2 * LOCAL_SWITCH)
    masks = (mask,) * SELECTOR_DIMENSION
    secret = (1,) * SELECTOR_DIMENSION
    source_encoding_bound = Fraction(ROTATION_MODULUS, 2 * q)
    assert grid_error + switch_bound + source_encoding_bound < Fraction(1, 2 * step)
    for offset in (0, step - 1, step, step + 1, 2048 * step - 1):
        expected, _ = divmod(offset, step)
        for error in (-grid_error, grid_error):
            requested_cell = local_index_cell(offset, step) + error
            source_phase = round(requested_cell * Fraction(q, ROTATION_MODULUS))
            source_cell = Fraction(source_phase * ROTATION_MODULUS, q)
            assert abs(source_cell - requested_cell) <= source_encoding_bound
            body = (source_phase - sum(masks)) % q
            switched = switched_phase(body, masks, secret, q, LOCAL_SWITCH)
            cell = Fraction(switched * ROTATION_MODULUS, LOCAL_SWITCH)
            assert abs(cell - source_cell) <= switch_bound
            assert round(cell) == expected


def check_local_floor():
    switch_bound = component_rounding_bound(SELECTOR_DIMENSION, LOCAL_SWITCH, ROTATION_MODULUS)
    assert switch_bound == Fraction(1025, 16777216)
    for segment, start in enumerate(SEGMENT_STARTS):
        step = 1 << (9 + segment)
        margin = Fraction(1, 2 * step)
        # Model up to 1/64 of an X grid unit at the local affine input.
        # This conditional term does not certify the actual retained Q1 path.
        grid_error = Fraction(1, 64 * step)
        slack = margin - grid_error - switch_bound
        assert slack > 0
        check_local_switch(step, grid_error, switch_bound)
        for interval in range(2048):
            # Include right ties and both neighbors where the segment is selected.
            for delta in (-1, 0, 1):
                offset = interval * step + delta
                if offset < 0:
                    continue
                expected, remainder = divmod(offset, step)
                assert expected == interval - (delta < 0) and remainder == delta % step
                cell = local_index_cell(offset, step)
                assert reciprocal_indices(start + offset) == (segment, expected)
                assert Fraction(1, 2) - abs(cell - expected) >= margin
                assert round(cell - grid_error - switch_bound) == expected
                assert round(cell + grid_error + switch_bound) == expected
        assert reciprocal_indices(start + 2048 * step - 1) == (segment, 2047)
        print(f"  Segment {segment}: cell margin {margin}; after grid error {margin - grid_error}; "
              f"after 35-bit switch {slack} (strict residual budget).")
    assert margin - grid_error == Fraction(31, 262144)
    assert slack == Fraction(959, 16777216)
    refuses("outside reciprocal Q20 grid", reciprocal_indices, RECIPROCAL_END)
    print(f"  512.5 × 4096 / 2^35 = {switch_bound} cells, assuming exact modular sum before final RNE.")


def check_tfhepp_selector():
    q, torus, rotations = SELECTOR_Q, 1 << 64, ROTATION_MODULUS
    mask = q // (3 * rotations)
    step = 1 << (9 + 3)
    interval_offset = step // 2
    interval_cell = local_index_cell(interval_offset, step)
    assert interval_cell == Fraction(1, 8192)
    assert reciprocal_indices(SEGMENT_STARTS[3] + interval_offset) == (3, 0)
    rotation = Fraction(rotations, torus)
    mask_word = -round(Fraction(torus * mask, q)) % torus
    for route, ideal_cell in (("segment", 0), ("interval", interval_cell)):
        phase = round(Fraction(q, rotations) * ideal_cell)
        body = q - 2 * mask + phase
        assert (body + 2 * mask) % q == phase
        body_word = round(Fraction(torus * body, q)) % torus
        # Other masks and secret bits are zero in the documented witnesses.
        naive = (floor(rotation * body_word)
                 - 2 * floor(rotation * mask_word + Fraction(1, 2))) % rotations
        expected = round(Fraction(rotations * phase, q)) % rotations
        assert (naive, expected) == (4095, 0)
        print(f"  TFHEpp {route} witness: floor/RHU J={naive} (−c2047), phase RNE J={expected} (c0).")


def check_selector_precision():
    check_comparison_switch()
    print("Corrected local floor (RNE), against integer divmod:")
    check_local_floor()
    check_tfhepp_selector()
    # Each width-preserving 3→2 compressor reduces word count by one.
    # Count allocated full-adder cells, including the top bit before pruning.
    full_adders = (SELECTOR_DIMENSION + 1 - 2) * 47
    assert full_adders == 48081
    print(f"  Naive 47-bit carry-save: {full_adders} bit full-adder cells before final carry;")
    print("  one PBS per cell would exceed 32 PBS/HomComp (cost assumption, not a lower bound).")
    print("  No selector credit from the 190-code Q25 ingress guard.")
    print("  Approximate CKKS inputs straddling a threshold can share an error interval;")
    print("  the discriminator assumes the declared grid and adds no widening or exclusion gap.")
    print("  Client alone owns HE secrets; encrypted sum/sign, β-bit outputs and CMUX bits")
    print("  for both odd-ring components need client-generated evaluation keys and")
    print("  noise, key-cycle, circuit privacy and cost qualification.")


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
    check_selector_precision()


if __name__ == "__main__":
    main()
