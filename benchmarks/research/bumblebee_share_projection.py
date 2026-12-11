"""Generated Q18 public-weight projection screen, using frozen BumbleBee fixtures.

From the repository root, with the generated BumbleBee worktree at $SOURCE:
PYTHONPATH="$SOURCE/python:$SOURCE:$SOURCE/tests" .venv/bin/python \
    benchmarks/research/bumblebee_share_projection.py

The clear fixture oracle sees both roles. No live ingress, MAC, or receipt is
implemented or qualified here. Only the existing role-local linear primitive
is evaluated; the oracle checks downstream floor25 after recombination.

`_describe_radix` admits Q18 emissions only through its generated refined
descriptor, and `NativeKeyCache._consume_radix` expects BFV reply frames,
lift material and the four ordered products. A share-native composition would
need a separate source-bound ingress and operation identity before it could
reuse the admitted affine transform and exact-floor contract.
"""

import json

import numpy as np

from bumblebee_fixedpoint_norm_feasibility import D, I, REQUEST, S, SESSION, handoff, limbs, norm, rne
from pllm.runtime.shared_mpc import PartyRuntime, SharedTensor


def quote(projections, rows, radix_limit):
    coefficients = sum(weights.values.size for weights, _ in projections)
    applications = sum(weights.values.size * len(bindings) for weights, bindings in projections)
    outputs = sum(binding.heads * handoff._key.DIM for _, bindings in projections for binding in bindings)
    max_matrix = max(weights.values.size for weights, _ in projections)
    floor_bits = handoff._wide.RADIX_FLOOR_BITS
    return {
        "input_share_body_bytes_per_role_once": rows * D * 8,
        "derived_weight_planes_bytes_per_role": 2 * coefficients,
        "derived_weight_planes_transfer_bytes_if_one_peer_needs_copy": 2 * coefficients,
        "largest_numpy_int64_matrix_bytes_per_role": max_matrix * 8,
        "local_linear_multiply_accumulates_per_role": 2 * applications,
        "unfolded_four_limb_multiply_accumulates_per_role": 4 * applications,
        "projection_peer_exchanges_before_floor": 0,
        "floor25_peer_exchanges_if_all_batched": floor_bits,
        "floor25_peer_exchanges_if_serial": floor_bits * sum(len(bindings) for _, bindings in projections),
        "floor25_opening_body_bytes_both_roles": outputs * (16 + 32 * (floor_bits - 1)),
        "floor25_preload_body_bytes_per_role": outputs * (8 * (floor_bits + 3) + 24 * (floor_bits - 1)),
        "signed_limb_projection_bound": D * 127 * radix_limit,
        "signed_recombined_dot_bound_before_bias": D * radix_limit**2,
    }


def rne_from_floors(word, shift):
    """Clear model of three exact shifts at public offsets; no tie opening."""
    unit = 1 << shift
    rounded_up = word + unit // 2
    # At a tie, decrement exactly when the rounded-up quotient is odd.
    offset = rounded_up + unit
    tie_to_lower_even = (offset >> (shift + 1)) - ((offset - 1) >> (shift + 1))
    return (rounded_up >> shift) - tie_to_lower_even


def rne_quote(shift, elements):
    bits = (shift, shift + 1, shift + 1)
    return {
        "rounds_if_parallel": max(bits),
        "rounds_if_serial": sum(bits),
        "opening_body_bytes_both_roles": elements * sum(16 + 32 * (b - 1) for b in bits),
        "preload_body_bytes_per_role": elements * sum(8 * (b + 3) + 24 * (b - 1) for b in bits),
    }


def refuse(message, action):
    try:
        action()
    except ValueError as error:
        assert message in str(error)
    else:
        raise AssertionError(f"accepted invalid input: {message}")


def main():
    wide = handoff._wide
    key = handoff._key
    _, gamma, *sources = handoff.generated.fixture()
    gamma = wide._freeze_array(gamma)
    for index, (_, bias) in enumerate(sources, 1):
        bias[0] = np.float32(index * 2**-16)
    raw = np.array([[(-1 if (col + row) % (row + 2) == 0 else 1) * S for col in range(D)]
                    for row in range(len(key.SCHEDULE))], dtype=np.int64)
    normalized = np.array([norm(tuple(map(int, row)), (S,) * D)[1] for row in raw], dtype="<f4") / S
    book = wide.codebook("radix255", gamma)
    step = S * book.scale
    assert step.denominator == 1 and step.numerator.bit_count() == 1
    shift = step.numerator.bit_length() - 1
    for word in range(-I, I + 1):
        assert rne_from_floors(word, shift) == rne(word, shift)
    codes = np.array([[rne_from_floors(int(word * S), shift) for word in row] for row in normalized], dtype="<i8")
    planes = tuple(tuple(wide._freeze_array(np.array(part, dtype=np.int8))
                         for part in zip(*(limbs(int(code)) for code in row), strict=True))
                   for row in codes)
    screen = handoff.screen._GeneratedScreen._from_emission(
        wide._freeze_array(raw.astype("<f4") / S), gamma, tuple(sources), SESSION, REQUEST, None, normalized, planes,
        q18_fields=handoff.screen._Q18_FIELDS,
    )
    report = screen.run(screen._prepared)
    assert all(report[field] for field in ("logit_range_pass", "signed_gap_pass", "weighted_range_pass"))
    prepared = screen._prepared
    join = prepared.composition
    projections = (
        (prepared.keys[0], join.kv.keys, prepared.keys[-2], tuple(range(len(raw)))),
        (prepared.values[0], join.kv.values, prepared.values[-2], tuple(range(len(raw)))),
        (prepared.query_weights, (join.projection,), (prepared.query_bias,), (len(raw) - 1,)),
    )
    rng = np.random.default_rng(89)
    session = SESSION.hex()
    parties = tuple(PartyRuntime(session, role) for role in (0, 1))
    masks = rng.bit_generator.random_raw(codes.shape)
    shares = (masks, codes.view("<u8") - masks)
    radix_limit = wide.PROFILES["radix255"]
    floor_codes = []
    for weights, bindings, biases, rows in projections:
        altered = weights.values.copy()
        altered[0, 0] -= 1
        refuse("weights differ from commitment", lambda: bindings[0].validate_weights(
            wide.RadixWeights(altered, weights.scales)))
        for binding, bias, row in zip(bindings, biases, rows, strict=True):
            weight_planes = binding.bfv_weight_planes(weights)
            operation = binding.operation().hex()
            local_wide = []
            for role, party in enumerate(parties):
                local = SharedTensor(session, f"q18.row.{row}", role, shares[role][row])
                low, high = (party.linear_public(local, plane, f"{operation}.{digit}", signed_bound=radix_limit)
                             for digit, plane in enumerate(weight_planes))
                dot = low.values + np.uint64(255) * high.values
                local_wide.append(binding.wide_row(role, dot, bias if role == 0 else None))
                if role == 1:
                    refuse("provider cannot add bias", lambda: binding.wide_row(role, dot, bias))
            actual = (local_wide[0] + local_wide[1]).view("<i8").ravel()
            # Freeze the reference's original four limb products, not the folded identity.
            dot = sum(255 ** (a + w) * (weight_planes[w].astype("<i8") @ planes[row][a].astype("<i8"))
                      for a, w in wide.RADIX_PRODUCTS)
            np.testing.assert_array_equal(dot, weights.values.astype("<i8") @ codes[row])
            biased = dot + bias
            expected = np.array(binding.diagonal) * biased
            expected += np.array(binding.cross) * biased[list(binding.partner)]
            np.testing.assert_array_equal(actual, expected)
            assert all(abs(int(value)) <= bound for value, bound in zip(actual, binding.wide_bounds, strict=True))
            floor_codes.append(actual // (1 << wide.RADIX_FLOOR_BITS))
            np.testing.assert_array_equal(floor_codes[-1], expected // (1 << wide.RADIX_FLOOR_BITS))
    assert np.any(np.concatenate(floor_codes) < 0)
    print(json.dumps({
        "classification": "generated local arithmetic and unframed cost estimate",
        "q18_projection_numeric_pin": handoff.screen._q18_pin(handoff.screen._Q18_FIELDS),
        "rne_words_checked": 2 * I + 1,
        "rne_if_producer_keeps_its_q18_words_shared": rne_quote(shift, len(raw) * D),
        "wide_and_floor25_codes_checked": sum(values.size for values in floor_codes),
        **quote(tuple((weights, bindings) for weights, bindings, _, _ in projections), len(raw), radix_limit),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
