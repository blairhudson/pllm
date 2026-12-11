"""Clear generated discriminator and body quote for the BumbleBee score gate.

This models arithmetic and message shape, not a protected protocol. The clear
test oracle observes both roles. It never publishes hypothetical private output.

A public producer-domain certificate costs no score-dependent peer exchanges.
Private proof of producer membership, if needed, is separate and unpriced.
With independent fresh uniform masks and honest execution, candidate peers see
uniform masked words and fixed-size Beaver openings, with no range-bit opening.
Suppressing the response only on an out-of-range input would still reveal the
aggregate predicate to whoever observes publication. Returning the dummy would
change the output contract; neither behavior is authorized by this experiment.
"""

import json
import random


HEADS, KEYS, LANES = 14, 5, 64
SCORE_SCALE = 1 << 45
BOUND = 4 * SCORE_SCALE
UNIT = 1 << 20
RING_MASK = (1 << 64) - 1


def signed(word):
    return ((word + (1 << 63)) & RING_MASK) - (1 << 63)


def sign_from_masked_word(opening, mask, offset):
    """Clear model of subtracting a shared mask from a public shifted word.

    The offsets are sound signed comparisons because score and thresholds
    have independent public bounds strictly inside [-2^62, 2^62).
    """
    public = (opening + offset) & RING_MASK
    borrow = (mask & 1) * (1 - (public & 1))
    for index in range(1, 63):
        bit = (mask >> index) & 1
        product = bit * borrow
        borrow = product if (public >> index) & 1 else bit + borrow - product
    mask_sign = mask >> 63
    secret_xor = mask_sign + borrow - 2 * mask_sign * borrow
    return (public >> 63) ^ secret_xor


def oblivious_bound(scores, masks):
    """Simulate a fixed schedule: one opening per score, no opening of validity."""
    flags = []
    for score, mask in zip(scores, masks, strict=True):
        opening = (score + mask) & RING_MASK
        lower = 1 - sign_from_masked_word(opening, mask, BOUND)
        upper = sign_from_masked_word(opening, mask, -BOUND - 1)
        flags.append(lower * upper)
    while len(flags) > 1:
        pairs = len(flags) // 2
        flags = [flags[2 * i] * flags[2 * i + 1] for i in range(pairs)] + flags[2 * pairs :]
    return flags[0], tuple(flags[0] * score for score in scores)


def q20(score):
    return score * UNIT // (8 * SCORE_SCALE)


def context(scores, values):
    """Independent integer expression of the frozen quadratic Q20 schedule."""
    result = []
    for head in range(HEADS):
        row = scores[head * KEYS : (head + 1) * KEYS]
        logits = [q20(score) for score in row]
        assert all(-UNIT // 2 <= logit <= UNIT // 2 for logit in logits)
        exps = [UNIT + x + x * x // (2 * UNIT) for x in logits]
        denominator = sum(exps)
        reciprocal = (UNIT + 2) // 5
        for _ in range(4):
            reciprocal = reciprocal * (2 * UNIT - denominator * reciprocal // UNIT) // UNIT
        probabilities = [word * reciprocal // UNIT for word in exps]
        result.extend(
            sum(p * value[(head // 7) * LANES + lane]
                for p, value in zip(probabilities, values, strict=True)) // UNIT
            for lane in range(LANES)
        )
    return tuple(result)


def quote():
    scores = HEADS * KEYS
    comparisons = 2 * scores
    # Two public-offset predicates reuse one fresh uniform mask per score.
    # Each has 62 borrow ANDs and one sign XOR over additive ring64 shares.
    # Then combine the two bits, reduce all lane bits, and gate every score.
    triples = 63 * comparisons + scores + (scores - 1) + scores
    return {
        "online_exchanges_added": 1 + 62 + 1 + 1 + (scores - 1).bit_length() + 1,
        "opening_body_bytes_added_both_roles": 16 * scores + 32 * triples,
        "preprocessing_body_bytes_added_per_role": 8 * 65 * scores + 24 * triples,
        "largest_local_opening_body_bytes": comparisons * 2 * 8,
        "beaver_elements_added": triples,
    }


def main():
    rng = random.Random(89)
    keys = tuple(((word,) + (0,) * (LANES - 1)) for word in (-BOUND, -1, 0, 1, BOUND))
    query = (1,) + (0,) * (LANES - 1)
    values = tuple(tuple((row + 1) * (column - LANES) for column in range(2 * LANES))
                   for row in range(KEYS))
    expected = (-BOUND, -1, 0, 1, BOUND) * HEADS
    expected_logits = (-UNIT // 2, -1, 0, 0, UNIT // 2) * HEADS
    # The row's probability codes are (124830, 199727, 199728, 199728, 324558).
    # With V[row, column] = (row + 1) * (column - LANES), this collapses
    # the weighted-V reference to one independent multiply and floor per lane.
    expected_context = tuple(
        3_545_170 * ((head // 7) * LANES + lane - LANES) // UNIT
        for head in range(HEADS) for lane in range(LANES)
    )
    admitted = tuple(signed(sum(q * k for q, k in zip(query, key, strict=True)))
                     for _ in range(HEADS) for key in keys)
    assert admitted == expected
    assert tuple(map(q20, admitted)) == expected_logits
    assert context(admitted, values) == expected_context
    assert max(abs(score) for score in admitted) == BOUND
    for score in (-2**62 + 1, -BOUND - 1, -BOUND, -1, 0, BOUND, BOUND + 1, 2**62 - 1):
        for mask in (0, RING_MASK, 1 << 63, rng.getrandbits(64)):
            keep, bounded = oblivious_bound((score,), (mask,))
            assert keep == (-BOUND <= score <= BOUND)
            assert bounded == (score if keep else 0,)
    for outlier in (-BOUND - 1, BOUND + 1):
        fault = (outlier, *admitted[1:])
        assert max(abs(score) for score in fault) > BOUND  # generated singleton certificate
        masks = tuple(rng.getrandbits(64) for _ in admitted)
        good, unchanged = oblivious_bound(admitted, masks)
        bad, dummy = oblivious_bound(fault, tuple(rng.getrandbits(64) for _ in fault))
        assert good == 1 and unchanged == expected
        assert tuple(map(q20, unchanged)) == expected_logits
        assert context(unchanged, values) == expected_context
        assert bad == 0 and dummy == (0,) * len(expected)
        assert context(dummy, values) != expected_context
    assert q20(BOUND + 1) == UNIT // 2
    assert q20(-BOUND - 1) == -UNIT // 2 - 1
    print(json.dumps({
        "kind": "clear generated arithmetic; candidate shapes only",
        "exact_score_codes": len(expected),
        "exact_q20_logits": len(expected_logits),
        "exact_context_codes": HEADS * LANES,
        "signed_endpoint_and_first_outside_controls": "pass",
        "producer_range_check_added_peer_openings": 0,
        "oblivious_candidate": quote(),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
