"""Checkpoint-free oracle for the existing Q20 context profile and its owner bounds."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json

from examples.benchmarks import qwen_bumblebee_generated_context as generated
from examples.benchmarks import qwen_bumblebee_resident_qk as resident
from pllm.runtime.shared_context import ExactDecodeContext


@dataclass(frozen=True)
class SelectionPins:
    publisher_config: str
    publisher_shard: str
    query_key: str
    key_value: str

    def ordered(self):
        pins = self.publisher_config, self.publisher_shard, self.query_key, self.key_value
        if any(type(pin) is not str or len(pin) != 64
               or any(c not in "0123456789abcdef" for c in pin) for pin in pins):
            raise ValueError("invalid context selection pins")
        if self.query_key == self.key_value:
            raise ValueError("context selection transcripts must be distinct")
        return pins


@dataclass(frozen=True)
class ContextRangeCertificate:
    """Public producer envelope and commitment; carries no scores or shares."""

    binding_sha256: str
    score_code_bound: int
    weighted_code_bound: int


def certify_selected_owner(owner, authenticated_pins: SelectionPins):
    """Derive a certificate from one trusted owner's public descriptors.

    The caller must obtain the pins and owner together from authenticated
    preparation. Never supply pins from the certificate or an untrusted peer.
    This benchmark proof does not grant trained admission.
    """
    pins = authenticated_pins.ordered()
    query = owner.projection
    score_scale = query.floor_scale * owner.kv.keys[0].floor_scale
    value_bounds = tuple(row.floor_bounds for row in owner.kv.values)
    context = ExactDecodeContext(
        f"{owner.score_operation()}.sum", score_scale, owner.query.score_bounds,
        tuple(row.operation().hex() for row in owner.kv.values),
        owner.kv.values[0].floor_scale, value_bounds,
    )
    # The composition already commits ordered row and role digests; the
    # context digest also commits both bound tables, scales and Q20 schedule.
    binding = sha256(json.dumps([
        "pllm.bumblebee.selected-context-range.v1", pins,
        query.plan.hex(), query.session.hex(), query.request.hex(),
        owner.context_fingerprint(context),
    ], separators=(",", ":")).encode()).hexdigest()
    return ContextRangeCertificate(
        binding,
        max(map(max, context.score_bounds)),
        2**21 * max(map(sum, zip(*value_bounds, strict=True))),
    )


def check_selected_owner(certificate, owner, authenticated_pins: SelectionPins):
    if type(certificate) is not ContextRangeCertificate or certificate != certify_selected_owner(
        owner, authenticated_pins,
    ):
        raise ValueError("context range certificate differs from authenticated selection or owner")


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
