"""Checkpoint-free oracle for the existing Q20 context profile and its owner bounds."""

from fractions import Fraction

from examples.benchmarks import qwen_bumblebee_generated_context as generated
from examples.benchmarks import qwen_bumblebee_resident_qk as resident


def owner_envelopes(composition):
    """Recompute public envelopes from projection endpoints, without shares or maxima."""
    width, group = 64, 7

    def floor_limits(row):
        # A negative endpoint can round away from zero under mathematical floor.
        return tuple(-(-bound // 2**25) for bound in row.wide_bounds)

    query = floor_limits(composition.projection)
    keys = tuple(map(floor_limits, composition.kv.keys))
    scores = []
    for index in range(14):
        q = query[index * width:(index + 1) * width]
        start = (index // group) * width
        scores.append(tuple(sum(a * b for a, b in zip(q, k[start:start + width], strict=True))
                            for k in keys))
    return tuple(scores), tuple(map(floor_limits, composition.kv.values))


def range_oracle(score_bounds, score_scale, value_bounds):
    """Exact arithmetic only; inputs must already have authenticated owner geometry."""
    score = max(map(max, score_bounds))
    weighted = 2**21 * max(map(sum, zip(*value_bounds, strict=True)))
    return {
        "score_code_bound": score,
        "logit_absolute_bound": Fraction(score, 8 * score_scale),
        "logit_score_limit_inclusive": 4 * score_scale,
        "weighted_code_bound": weighted,
        "weighted_code_limit_exclusive": 2**62,
        "logit_range_pass": score <= 4 * score_scale and score < 2**62,
        "weighted_range_pass": weighted < 2**62,
    }


def generated_proof():
    """Descriptors and estimated bytes; performs no MPC, I/O, or material issuance."""
    prepared = resident.prepare_generated(
        *generated.fixture(), session=b"s" * 32, request=b"r" * 32, context=True,
    )
    owner = prepared.composition
    context = owner.context_plan()
    q_scale = owner.projection.floor_scale
    k_scale = owner.kv.keys[0].floor_scale
    score_bounds, value_bounds = owner_envelopes(owner)
    envelopes = range_oracle(score_bounds, q_scale * k_scale, value_bounds)
    quote = generated.resource_quote(context)
    # What the same downstream schedule would add to the pinned score estimate.
    # No trained range certificate, plan, or admission is implied by this price.
    downstream = quote["subtotal_bytes"] - quote["base_score_subtotal_bytes"]
    pinned = resident.resource_quote(pinned=True)
    subtotal = pinned["subtotal_bytes"] + downstream
    return {
        "profile": "pllm.generated.exact-decode-context.q20.v1",
        "query_scale": q_scale,
        "key_scale": k_scale,
        "value_scale": owner.kv.values[0].floor_scale,
        "score_bounds_match_owner": score_bounds == context.score_bounds,
        "value_bounds_match_owner": value_bounds == context.value_bounds,
        **envelopes,
        "generated_estimate": quote,
        "conditional_pinned_estimate_bytes": subtotal + (subtotal + 3) // 4 + pinned["reserve_bytes"],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(generated_proof(), sort_dicts=False)
