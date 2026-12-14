"""Pure generated bound for the existing shared_norm signed-floor schedule."""

from fractions import Fraction as F
from dataclasses import replace
import json

import numpy as np

from bumblebee_rmsnorm_handoff_controls import handoff
from bumblebee_rmsnorm_projection_controls import KEY, REQUEST, SESSION, _candidates, _refuse, _roles
from bumblebee_rmsnorm_screen_controls import _summarize


S = 1 << 18
E = 1
I = 3 * S // 2 - S // 1024
L = -S // 2
D = KEY.WIDTH
MEAN_SCALE = S << (D - 1).bit_length()
MEAN_COEFFICIENT = round(F(MEAN_SCALE, D))
MEAN_BITS = MEAN_SCALE.bit_length() - 1
MEAN_RATIO = F(MEAN_COEFFICIENT * D, MEAN_SCALE)
X = S
ROWS = len(KEY.SCHEDULE)
EPS = F(E, S)
SCORE_GAP = 1 << 62
MAX_CODE = 32_512
NARROW_MIN = 49 * S // 50


def certified_radius():
    # t bounds mean(x²)/S² from above. Two floors lose <2 codes.
    # This width's under-rounded public mean gain loses <1 more code.
    assert 0 < MEAN_RATIO <= 1 and S * (1 - MEAN_RATIO) < 1
    # For t=(m-E+3)/S, floored inverse/S <= A-t/2.
    a = F(I, S) + F(3 - E, 2 * S)
    positive_inverse_min = I + (L * (S + E + 2)) // S
    assert positive_inverse_min > 0
    # max t(A-t/2)^2 on [0,2A] occurs at t=2A/3.
    assert F(S + 3, S) < 2 * a
    upper = 1 - F(1, 2048)
    assert (2 * a / 3)**3 < upper**2
    # One normalized floor and one weighted floor, conservative for |G|>=S.
    radius = upper + F(2, S)
    assert radius < F(handoff._wide.DOMAIN_SLACK)
    return radius


def narrow_error():
    # On the public narrow range the exact reference including epsilon has
    # t >= m/S. Signed floor of the inverse loses strictly less than 1/S.
    c = F(I - 1, S)
    left, right = F(NARROW_MIN, S), F(S + E + 2, S)
    lower = F(998, 1000)
    # The squared lower envelope has a single maximum, so min is an endpoint.
    assert 0 < left <= right < 2 * c
    assert min(t * (c - t / 2)**2 for t in (left, right)) > lower**2
    a = F(I, S) + F(3, 2 * S)  # both statistic floors and mean coefficient
    assert (2 * a / 3)**3 < 1
    # Relative L2 to the exact fixed-input/epsilon RMSNorm, before gamma,
    # or with gamma = ±1. Exact per-lane signed floor retained.
    assert left > F(9, 10)
    reference_norm_fraction = F(99, 100)
    assert (left - EPS) / left > reference_norm_fraction**2
    return 1 - lower + F(1, S) / reference_norm_fraction


def norm(row, weights):
    assert len(row) == len(weights) == D and max(map(abs, row)) <= X
    squares = [(x * x) // S for x in row]
    m = (sum(squares) * MEAN_COEFFICIENT) // MEAN_SCALE + E
    inverse = I + (m * L) // S
    return m, tuple(((x * inverse) // S * g) // S for x, g in zip(row, weights, strict=True))


def rne(word, shift):
    base, remainder = divmod(word, 1 << shift)
    half = 1 << (shift - 1)
    return base + int(remainder > half or remainder == half and base & 1)


def limbs(code):
    if not -MAX_CODE <= code <= MAX_CODE:
        raise ValueError("radix code range")
    u = code + MAX_CODE
    high = ((u + 1 + (u >> 8)) >> 8) - 127
    return code - 255 * high, high


def cost(shift):
    # Compare exactly with existing SharedComputeParty.truncate_exact:
    # b+3 uint64 mask words and b-1 Beaver triples (3 words each) per role.
    norm_shifts = [(18, 3 * D * ROWS), (MEAN_BITS, ROWS), (18, ROWS)]
    conversion_shifts = [(shift, D * ROWS), (8, 2 * D * ROWS)]
    all_shifts = norm_shifts + conversion_shifts
    truncs = sum(elements for _, elements in all_shifts)
    carries = sum((bits - 1) * elements for bits, elements in all_shifts)
    norm_multiplications = 2 * D * ROWS
    triple_elements = norm_multiplications + carries
    mask_words = sum((bits + 3) * elements for bits, elements in all_shifts)
    # Include both roles and duplicated payload-sized sender/receiver staging
    # as a sizing subtotal only. Not a bound on Python object/backend overhead.
    per_role_bytes = 8 * (3 * triple_elements + mask_words)
    payload_per_direction = 8 * (2 * triple_elements + truncs)
    return {
        "norm_secret_products": norm_multiplications, "exact_shift_elements": truncs,
        "carry_secret_products": carries, "raw_material_bytes_per_role": per_role_bytes,
        "raw_material_both_roles_plus_four_payload_copies": 2 * per_role_bytes + 4 * payload_per_direction,
        "masked_array_payload_bytes_per_direction": payload_per_direction,
    }


def main():
    radius = certified_radius()
    error = narrow_error()
    # Original sampled-tolerance witness: floor arithmetic actually exceeds domain.
    old_s = 1024
    old_m = 1025
    old_inv = 1538 + (-512 * old_m) // old_s
    assert old_inv == 1025 and F(old_inv, old_s) > F(handoff._wide.DOMAIN_SLACK)
    # Match the conservative bounds from NetworkSharedRMSNorm.bounds.
    square = X * X
    mean_product = ((square >> 18) + 1) * D * MEAN_COEFFICIENT
    stat_hi = (mean_product >> MEAN_BITS) + 1 + E
    inv_product = stat_hi * abs(L)
    inverse_hi = (inv_product >> 18) + abs(I) + 1
    normalized_product = X * inverse_hi
    weight_product = ((normalized_product >> 18) + 1) * S
    assert stat_hi <= S + E + 2
    max_protected_operand = max(square, mean_product, inv_product, normalized_product, weight_product)
    assert max_protected_operand < SCORE_GAP

    _, gamma, *sources = handoff.generated.fixture()
    gamma = handoff._wide._freeze_array(gamma)
    sources = tuple(sources)
    for lo, hi in (limbs(-MAX_CODE), limbs(MAX_CODE)):
        assert -127 <= lo <= 127 and -127 <= hi <= 127
    for q in range(-MAX_CODE, MAX_CODE + 1):
        lo, hi = limbs(q)
        assert hi == (q + 127) // 255 and -127 <= lo <= 127 and lo + 255 * hi == q
    radix_faults = []
    for outside in (-MAX_CODE - 1, MAX_CODE + 1):
        radix_faults.append(_refuse("radix code range", lambda: limbs(outside)))

    book = handoff._wide.codebook("radix255", gamma)
    step_codes = S * book.scale
    assert step_codes.denominator == 1 and step_codes.numerator.bit_count() == 1
    shift = step_codes.numerator.bit_length() - 1
    assert I < MAX_CODE * step_codes  # cap covers full certified emitted interval for |G|=S
    for word in range(-I, I + 1):
        assert rne(word, shift) == round(F(word, 1 << shift))

    # Norm provenance and projection domain proof have separate obligations.
    # Five distinct generated rows, each satisfying the narrow window.
    raw_rows = [[(-1 if (col + row) % (row + 2) == 0 else 1) * S for col in range(D)]
                for row in range(ROWS)]
    normalized, planes = [], []
    maximum_error = F()
    for raw in raw_rows:
        m, output = norm(raw, (S,) * D)
        assert NARROW_MIN <= m <= stat_hi
        assert sum(F(word, S)**2 for word in output) <= D * radius**2
        codes = tuple(rne(word, shift) for word in output)
        low, high = zip(*(limbs(code) for code in codes), strict=True)
        assert max(map(abs, codes)) <= MAX_CODE
        normalized.append(np.array(output, dtype="<f4") / np.float32(S))
        frozen = tuple(handoff._wide._freeze_array(np.asarray(part, dtype=np.int8)) for part in (low, high))
        assert handoff.screen._same_planes(book.encode(normalized[-1][None]), frozen)
        planes.append(frozen)
        maximum_error = max(maximum_error, max(abs(F(code) * book.scale - F(word, S))
                                               for code, word in zip(codes, output, strict=True)))
    assert maximum_error <= book.scale / 2
    normalized = np.stack(normalized)
    raw = handoff._wide._freeze_array(np.asarray(raw_rows, dtype="<f4") / np.float32(S))

    def screen(projections):
        dry = handoff.screen._GeneratedScreen._from_emission(
            raw, gamma, projections, SESSION, REQUEST, None, normalized, tuple(planes),
            q18_fields=handoff.screen._Q18_FIELDS,
        )
        report = dry.run(dry._prepared)
        return dry, report, _summarize(dry, report)

    descriptor, admitted, admitted_witness = screen(sources)
    assert admitted["logit_range_pass"] and admitted["signed_gap_pass"] and admitted["weighted_range_pass"]
    aligned = (sources[0], sources[1], (sources[2][0] * np.float32(2048), sources[2][1]))
    _, rejected, rejected_witness = screen(aligned)
    assert not rejected["logit_range_pass"] and rejected["signed_gap_pass"]
    assert abs(rejected_witness["witness_position4"]) > rejected["logit_score_limit_inclusive"]
    exact_v_boundary = handoff.screen.box.range_oracle(((0,),), 1, ((1 << 41,),))
    assert not exact_v_boundary["weighted_range_pass"]
    zero_stat, zero_output = norm((0,) * D, (S,) * D)
    assert zero_stat == E and zero_stat < NARROW_MIN and not any(zero_output)
    numeric_pin, pin_faults = check_pin(descriptor, raw, gamma, sources, normalized, tuple(planes), radius)
    slot = ordered_slot(descriptor)
    prime = KEY.linear.MODULUS
    # Independent mod-p reduction of ring shares loses the wrap correction.
    assert ((2**64 - 1) % prime + 2 % prime) % prime != 1
    for limb in range(-127, 128):
        for pad in (0, 1, prime // 2, prime - 1):
            residue = limb + (prime if limb < 0 else 0)
            share = residue - pad
            share += prime if share < 0 else 0
            assert 0 <= share < prime and (share + pad) % prime == limb % prime
    print(json.dumps({
        "parameters": {"width": D, "scale": S, "epsilon_code": E, "intercept": I, "slope": L,
                       "narrow_stat_min": NARROW_MIN, "stat_upper": stat_hi,
                       "mean_coefficient": MEAN_COEFFICIENT, "mean_bits": MEAN_BITS},
        "radius_per_sqrt_width": str(radius), "normalized_relative_l2_narrow_upper": str(error),
        "radix_step": str(book.scale), "radix_max_quantization_error": str(maximum_error),
        "max_protected_operand": max_protected_operand, "old_emitted": str(F(old_inv, old_s)),
        "numeric_pin": numeric_pin, "numeric_pin_faults": pin_faults,
        "prospective_bfv_slot": slot,
        "score": handoff.screen.box._score_range_summary(admitted["intersected_bounds"],
                                                         admitted["logit_score_limit_inclusive"] // 4),
        "weighted_v": {k: v for k, v in admitted.items() if "weighted" in k},
        "aligned_refusal": {k: rejected[k] for k in (
            "score_code_bound", "logit_score_limit_inclusive", "logit_range_pass", "signed_gap_pass")},
        "aligned_position4_integer_score": rejected_witness["witness_position4"],
        "independently_checked_floor25_scores": admitted_witness["checked_codes"] + rejected_witness["checked_codes"],
        "strict_v_equality_refused": True, "zero_stat_outside_narrow_quality_window": True,
        "radix_faults": radix_faults,
        "signed_rne_inputs": 2 * I + 1, "radix_codes_checked": 2 * MAX_CODE + 1,
        "bfv_modulus": prime, "bfv_conversion_arithmetic_controls": 4 * 255,
        "boolean_conversion_1024_and_per_lane_half_gate_table_bytes": D * ROWS * 1024 * 32,
        "arithmetic_backend_subtotal": cost(shift),
    }, indent=2, sort_keys=True))


def check_pin(descriptor, raw, gamma, sources, normalized, planes, radius):
    fields = handoff.screen._Q18_FIELDS
    numeric = dict(fields)
    pin = handoff.screen._q18_pin(fields)
    assert pin == "f5dfa5e95064edfb969602b36bb3ec71d2b25c051cc931bc126b0433eca6d80c"
    assert (numeric["scale"], numeric["epsilon_word"], numeric["intercept_word"], numeric["slope_word"],
            numeric["mean_coefficient"], numeric["radius_per_sqrt_width"]) == (
                S, E, I, L, MEAN_COEFFICIENT, (radius.numerator, radius.denominator))
    roles = _roles()
    execution = handoff._execution_pin(descriptor._prepared)
    pins = handoff._Pins(*handoff._fixture_pins(raw, gamma, sources, None, q18_fields=fields), execution)
    old_pins = handoff._Pins(*handoff._fixture_pins(raw, gamma, sources, handoff.screen.EPSILON), execution)

    def issue(*, expected=pins, epsilon=None, profile=fields, session=SESSION, request=REQUEST,
              emitted=planes):
        return handoff._DryHandoff(
            raw, gamma, sources, pins=expected, roles=roles, session=session, request=request,
            epsilon=epsilon, _generated_emission=(normalized, emitted), _q18_fields=profile,
        )

    def change(name, value):
        return tuple((key, value if key == name else existing) for key, existing in fields)

    swapped_shifts = (("square", 28), ("mean", 18), *numeric["signed_floor_shifts"][2:])
    faults = {
        "old_contract": _refuse("numeric contract differs", lambda: issue(expected=old_pins)),
        "old_epsilon": _refuse("binary32 epsilon descriptor",
                               lambda: issue(epsilon=handoff.screen.EPSILON)),
        "wrong_epsilon_code": _refuse("numeric profile", lambda: issue(profile=change("epsilon_word", 0))),
        "wrong_mean_coefficient": _refuse("numeric profile",
                                          lambda: issue(profile=change("mean_coefficient", 299594))),
        "wrong_shifts": _refuse("signed-floor shifts",
                               lambda: issue(profile=change("signed_floor_shifts", swapped_shifts))),
        "wrong_session": _refuse("execution planes differ", lambda: issue(session=b"x" * 32)),
        "wrong_request": _refuse("execution planes differ", lambda: issue(request=b"x" * 32)),
        "wrong_execution_pin": _refuse("execution planes differ",
                                       lambda: issue(expected=replace(pins, execution="0" * 64))),
        "wrong_plane": _refuse("ordered planes differ", lambda: issue(emitted=(*planes[:-1], planes[-1][::-1]))),
    }
    for failure in ("missing_second", "wrong_second_peer", "accepted"):
        dry = issue()
        _refuse("not issued", lambda: handoff._resident._check_issued(dry.prepared, context=True))
        pair = _candidates(dry.claim(dry.prepared, lambda quote: bool(quote)), roles)
        if failure == "accepted":
            dry.bind_pair(*pair)
        else:
            second = None if failure == "missing_second" else (*pair[1][:2], roles[0].peer)
            faults[failure] = _refuse("missing or wrong role grant", lambda: dry.bind_pair(pair[0], second))
        faults[f"{failure}_replay"] = _refuse("not claimable", lambda: dry.bind_pair(*pair))
    return pin, faults


def ordered_slot(descriptor):
    """Record actual coefficient-query metadata; no stand-in for HE conversion."""
    prepared = descriptor._prepared
    owner, products, _, steps = KEY._radix_kv_schedule(
        (prepared.keys[0], prepared.keys[-1]), (prepared.values[0], prepared.values[-1]))
    assert owner == prepared.composition.kv
    product = products[0]
    assert steps[0] == ("prefill", 0) and product.digits == (0, 0)
    header = KEY._header("coefficient_query", *steps[0], product)

    ring, lane = 1 << 64, 7
    words = ring - 1, ring - 32639
    wrapped = sum(words) % ring
    signed = wrapped - ring
    assert sum(words) >= ring and signed == -32640
    assert round(F(signed, 256)) == rne(signed, 8) == -128
    assert limbs(-128) == (127, -1)
    assert sum(word % KEY.MODULUS for word in words) % KEY.MODULUS != signed % KEY.MODULUS
    return {
        "status": "blocked: no protected ring-to-radix BFV coefficient input adapter",
        "ordinal": 0, "phase": steps[0][0], "position": steps[0][1],
        "digits": product.digits, "lane_coefficient": lane,
        "query_frame_empty_payload_bytes": len(KEY.encode_frame(header)),
        "serialized_ciphertext_bytes": None, "protected_bridge_wire_bytes": None,
        "paired_oracle_weight_coefficient": D - 1 - lane,
        "ring_shares_hex": [f"{word:016x}" for word in words],
        "test_only_expected_q18": signed, "test_only_expected_radix": [127, -1],
    }


if __name__ == "__main__":
    main()
