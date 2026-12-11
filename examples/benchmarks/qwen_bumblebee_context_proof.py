"""Checkpoint-free oracle for the existing Q20 context profile and its owner bounds."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from threading import Lock

import numpy as np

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


def _validate_producer(row, weights, bias):
    wide = resident.wide
    channels = row.heads * resident.key.DIM
    radius = wide.PROFILES["radix255"]
    if type(weights) is not wide.RadixWeights:
        raise ValueError("box proof requires canonical signed radix weight words")
    words, scales = weights.values, weights.scales
    if (type(words) is not np.ndarray or words.dtype != np.dtype("<i4")
            or words.shape != (channels, resident.key.WIDTH) or not words.flags.c_contiguous
            or type(scales) is not np.ndarray or scales.dtype != np.dtype("<f4")
            or scales.shape != (channels,) or not scales.flags.c_contiguous):
        raise ValueError("box proof requires canonical signed radix weight words and scales")
    if (np.any((words < -radius) | (words > radius))
            or not np.all(np.isfinite(scales) & (scales > 0))):
        raise ValueError("box proof weights outside radix quantization domain")
    if (type(bias) is not np.ndarray or bias.shape != (channels,) or bias.dtype != np.dtype("<i8")
            or not bias.flags.c_contiguous
            or sha256(bias.tobytes()).hexdigest() != row.bias_digest):
        raise ValueError("box proof bias differs from committed producer")

    # Same weight and limb validation used by the projection execution path.
    row.bfv_weight_planes(weights)


def floor_box_intervals(row, weights, bias):
    """Exact per-lane interval over the full signed radix input code box."""
    _validate_producer(row, weights, bias)
    wide = resident.wide
    radius = wide.PROFILES["radix255"]
    divisor = 1 << wide.RADIX_FLOOR_BITS
    words = weights.values.tolist()
    bias_codes = bias.tolist()
    result = []
    for i, (j, a, b) in enumerate(zip(row.partner, row.diagonal, row.cross, strict=True)):
        center = a * bias_codes[i] + b * bias_codes[j]
        spread = radius * sum(abs(a * x + b * y) for x, y in zip(words[i], words[j], strict=True))
        lo, hi = center - spread, center + spread
        if max(abs(lo), abs(hi)) > row.wide_bounds[i]:
            raise ValueError("box proof exceeds committed projection envelope")
        result.append((lo // divisor, hi // divisor))
    return tuple(result)


def producer_box_score_bounds(prepared):
    """Conservative score intervals from authenticated public Q/K producer coefficients."""
    owner = prepared.composition
    query = floor_box_intervals(owner.projection, prepared.query_weights, prepared.query_bias)
    weights, bindings, _, _, _, biases, _ = prepared.keys
    if bindings != owner.kv.keys:
        raise ValueError("box proof K rows differ from committed owner")
    keys = tuple(floor_box_intervals(row, weights, bias)
                 for row, bias in zip(bindings, biases, strict=True))
    width = resident.key.DIM
    repeats = resident.QUERY_HEADS // resident.key.HEADS
    score_bounds = []
    for h in range(resident.QUERY_HEADS):
        q = query[h * width:(h + 1) * width]
        start = h // repeats * width
        head = []
        for row in keys:
            lower, upper = 0, 0
            for (a, b), (c, d) in zip(q, row[start:start + width], strict=True):
                products = a * c, a * d, b * c, b * d
                lower += min(products)
                upper += max(products)
            head.append(max(abs(lower), abs(upper)))
        score_bounds.append(tuple(head))
    return tuple(score_bounds)


def certify_selected_owner(owner, authenticated_pins: SelectionPins, *, public_producer=None):
    """Derive a certificate from one trusted owner's public descriptors.

    The caller must obtain the pins and owner together from authenticated
    preparation. Never supply pins from the certificate or an untrusted peer.
    This benchmark proof does not grant trained admission.
    """
    pins = authenticated_pins.ordered()
    query = owner.projection
    score_scale = query.floor_scale * owner.kv.keys[0].floor_scale
    value_bounds = tuple(row.floor_bounds for row in owner.kv.values)
    score_bounds = owner.query.score_bounds
    proof = "owner-envelope"
    if public_producer is not None:
        if public_producer.composition is not owner:
            raise ValueError("box proof must use the same prepared owner")
        score_bounds = producer_box_score_bounds(public_producer)
        proof = "producer-box-v1"
    context = ExactDecodeContext(
        f"{owner.score_operation()}.sum", score_scale, score_bounds,
        tuple(row.operation().hex() for row in owner.kv.values),
        owner.kv.values[0].floor_scale, value_bounds,
    )
    # The composition already commits ordered row and role digests; the
    # context digest also commits both bound tables, scales and Q20 schedule.
    binding = sha256(json.dumps([
        "pllm.bumblebee.selected-context-range.v1", proof, pins,
        query.plan.hex(), query.session.hex(), query.request.hex(),
        owner.context_fingerprint(context),
    ], separators=(",", ":")).encode()).hexdigest()
    return ContextRangeCertificate(
        binding,
        max(map(max, context.score_bounds)),
        2**21 * max(map(sum, zip(*value_bounds, strict=True))),
    )


def check_selected_owner(certificate, owner, authenticated_pins: SelectionPins, *, public_producer=None):
    if type(certificate) is not ContextRangeCertificate or certificate != certify_selected_owner(
        owner, authenticated_pins, public_producer=public_producer,
    ):
        raise ValueError("context range certificate differs from authenticated selection or owner")


def _require_bytes_backing(array):
    backing = array
    while type(backing) is np.ndarray:
        if backing.flags.writeable:
            raise ValueError("context producer requires immutable bytes backing")
        backing = backing.base
    if type(backing) is not bytes:
        raise ValueError("context producer requires immutable bytes backing")


class _ContextApproval:
    """Internal, request-local approval with one claim and one attach per role."""

    def __init__(self, prepared):
        resident._check_issued(prepared, context=True)
        owner = prepared.composition
        if not owner.refined_context:
            raise ValueError("refined context owner required")
        pins = prepared.verified_pins
        if pins:
            pins = SelectionPins(*pins).ordered()
        k, k_rows, _, _, _, k_bias, _ = prepared.keys
        v, v_rows, _, _, _, v_bias, _ = prepared.values
        if k_rows != owner.kv.keys or v_rows != owner.kv.values:
            raise ValueError("context producer ordered rows differ from owner")
        for weights, biases in ((prepared.query_weights, (prepared.query_bias,)), (k, k_bias), (v, v_bias)):
            for array in (weights.values, weights.scales, *biases):
                _require_bytes_backing(array)
        for row, bias in zip(v_rows, v_bias, strict=True):
            _validate_producer(row, v, bias)
        q = owner.projection
        self._context = ExactDecodeContext(
            f"{owner.score_operation()}.sum", q.floor_scale * k_rows[0].floor_scale,
            producer_box_score_bounds(prepared), tuple(row.operation().hex() for row in v_rows),
            v_rows[0].floor_scale, tuple(row.floor_bounds for row in v_rows),
        )
        self._fingerprint = sha256(json.dumps([
            "pllm.bumblebee.producer-box-context-approval.v1", resident.PROFILE, pins,
            q.plan.hex(), q.session.hex(), q.request.hex(), owner.context_fingerprint(self._context),
        ], separators=(",", ":")).encode()).hexdigest()
        self._prepared = prepared
        self._state = "issued"
        self._roles = set()
        self._lock = Lock()

    @property
    def context(self):
        return self._context

    @property
    def fingerprint(self):
        return self._fingerprint

    def claim(self, prepared, resources):
        from examples.benchmarks import qwen_bumblebee_generated_context as generated

        with self._lock:
            if prepared is not self._prepared or self._state != "issued":
                raise ValueError("context approval belongs to another prepared owner or was already claimed")
            # Burn even if the resource check vetoes this attempt.
            resident._check_issued(prepared, context=True, consume=True)
            self._state = "retired"
            try:
                pinned = bool(prepared.verified_pins)
                quote = generated.resource_quote(self.context, approved=True, pinned=pinned)
                generated._observe_approval_quote(resources, quote, pinned=pinned, launch=True)
            except BaseException:
                self._prepared = None
                raise
            self._state = "claimed"
            return quote

    def check(self, owner, context):
        with self._lock:
            if self._state != "claimed" or owner is not self._prepared.composition or context is not self.context:
                raise ValueError("context approval owner, descriptor or lifecycle differs")

    def attach(self, role):
        with self._lock:
            if self._state != "claimed" or role not in (0, 1) or role in self._roles:
                raise ValueError("context approval role already attached or unavailable")
            self._roles.add(role)

    def require_pair(self):
        with self._lock:
            if self._state != "claimed" or self._roles != {0, 1}:
                raise ValueError("context approval requires both role owners")

    def retire(self):
        with self._lock:
            if self._state == "issued":
                resident._revoke(self._prepared)
            self._state = "retired"
            self._prepared = None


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
