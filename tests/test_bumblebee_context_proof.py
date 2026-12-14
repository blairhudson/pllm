"""Checkpoint-free boundary oracle for an existing generated-only profile."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import qwen_bumblebee_context_proof as proof
from examples.benchmarks import qwen_bumblebee_generated_context as generated
from examples.benchmarks import qwen_bumblebee_resident_qk as resident
from pllm.runtime import shared_mpc


@pytest.fixture(autouse=True)
def no_material(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("descriptor proof attempted material issuance or a pinned source read")

    monkeypatch.setattr(shared_mpc, "ReferenceDealer", forbidden)
    monkeypatch.setattr(resident.key, "_read_bounded_checkpoint", forbidden)
    monkeypatch.setattr(resident, "_read_joined_source", forbidden)


@pytest.fixture
def owner():
    return resident.prepare_generated(
        *generated.fixture(), session=b"s" * 32, request=b"r" * 32, context=True,
    ).composition


def test_generated_owner_and_exact_quote():
    evidence = proof.generated_proof()
    assert evidence["profile"] == "pllm.generated.exact-decode-context.q20.v1"
    assert evidence["score_bounds_match_owner"] and evidence["value_bounds_match_owner"]
    assert evidence["logit_range_pass"] and evidence["signed_gap_pass"] and evidence["weighted_range_pass"]
    assert evidence["logit_absolute_bound"] == Fraction(62_294_101_428_965, 140_737_488_355_328)
    assert evidence["weighted_code_bound"] == 10_909_216_931_840
    quote = evidence["generated_estimate"]
    assert quote["launch_available_bytes"] == generated.CONTEXT_LAUNCH_BYTES
    assert quote["reserve_bytes"] == generated.CONTEXT_RESERVE_BYTES
    assert quote["source_backing_bytes"] == 0
    assert evidence["conditional_pinned_estimate_bytes"] == 4_633_310_248


@pytest.mark.parametrize("delta", [0, 1])
def test_inclusive_logit_limit(owner, delta):
    context = owner.context_plan()
    bound = 4 * context.score_scale + delta
    scores = ((bound, *context.score_bounds[0][1:]), *context.score_bounds[1:])
    result = proof.range_oracle(scores, context.score_scale, context.value_bounds)
    assert result["logit_range_pass"] == (delta == 0)
    assert result["weighted_range_pass"]
    if delta:
        with pytest.raises(ValueError, match="public logit bound"):
            replace(context, score_bounds=scores)
    else:
        assert result["logit_absolute_bound"] == Fraction(1, 2)
        assert replace(context, score_bounds=scores).operation("context") != context.operation("context")


@pytest.mark.parametrize("delta", [-1, 0])
def test_strict_weighted_limit(owner, delta):
    context = owner.context_plan()
    channel_sum = 2**41 + delta
    width = len(context.value_bounds[0])
    # Sum the same channel over all five keys; unrelated lane bounds do not add.
    quotient, remainder = divmod(channel_sum, 5)
    values = tuple((quotient + int(row < remainder), quotient, *(0,) * (width - 2))
                   for row in range(5))
    result = proof.range_oracle(context.score_bounds, context.score_scale, values)
    assert result["logit_range_pass"]
    assert result["weighted_code_bound"] == 2**62 + delta * 2**21
    assert result["weighted_range_pass"] == (delta < 0)
    if delta == 0:
        with pytest.raises(ValueError, match="weighted resident V"):
            replace(context, value_bounds=values)
    else:
        assert replace(context, value_bounds=values).operation("context") != context.operation("context")


def test_score_only_owner_cannot_grant_context(owner):
    with pytest.raises(ValueError, match="generated-only admission"):
        replace(owner, generated_context=False).context_plan()


@pytest.fixture
def selected_owner():
    """Synthetic pins exercise binding without claiming trained authentication."""
    pins = proof.SelectionPins(*(str(n) * 64 for n in range(1, 5)))
    rows, gamma, k, v, q = generated.fixture()
    owner = resident._prepare(rows, gamma, (k, v, q), b"s" * 32, b"r" * 32,
                              pins=pins.ordered()).composition
    return owner, pins


def test_selected_certificate_agrees_with_independent_oracle(selected_owner):
    owner, pins = selected_owner
    certificate = proof.certify_selected_owner(owner, pins)
    proof.check_selected_owner(certificate, owner, pins)
    scores, values = proof.owner_envelopes(owner)
    expected = proof.range_oracle(scores, owner.projection.floor_scale * owner.kv.keys[0].floor_scale, values)
    assert certificate.score_code_bound == expected["score_code_bound"]
    assert certificate.weighted_code_bound == expected["weighted_code_bound"]
    # floor25 maps the largest allowed signed-magnitude endpoint to 2**37.
    # Even five such V endpoints fit the strict accumulator gap.
    assert certificate.weighted_code_bound <= 5 * 2**58 < 2**62
    with pytest.raises(ValueError, match="generated-only admission"):
        owner.context_plan()


@pytest.mark.parametrize("pin", ["publisher_config", "publisher_shard", "query_key", "key_value"])
def test_selected_certificate_refuses_wrong_pin(selected_owner, pin):
    owner, pins = selected_owner
    certificate = proof.certify_selected_owner(owner, pins)
    with pytest.raises(ValueError, match="differs from authenticated selection or owner"):
        proof.check_selected_owner(certificate, owner, replace(pins, **{pin: "f" * 64}))


@pytest.mark.parametrize("field", ["score_code_bound", "weighted_code_bound"])
def test_selected_certificate_refuses_changed_bound(selected_owner, field):
    owner, pins = selected_owner
    certificate = proof.certify_selected_owner(owner, pins)
    altered = replace(certificate, **{field: getattr(certificate, field) - 1})
    with pytest.raises(ValueError, match="differs from authenticated selection or owner"):
        proof.check_selected_owner(altered, owner, pins)


def test_selected_certificate_refuses_replay_into_another_request(selected_owner):
    owner, pins = selected_owner
    certificate = proof.certify_selected_owner(owner, pins)
    rows, gamma, k, v, q = generated.fixture()
    other = resident._prepare(
        rows, gamma, (k, v, q), b"s" * 32, b"x" * 32, pins=pins.ordered(),
    ).composition
    assert other.projection.plan == owner.projection.plan
    with pytest.raises(ValueError, match="differs from authenticated selection or owner"):
        proof.check_selected_owner(certificate, other, pins)


@pytest.mark.parametrize("role,index", [("keys", 2), ("values", 3), ("query", None)])
def test_selected_certificate_refuses_substituted_row_or_role(selected_owner, role, index):
    owner, pins = selected_owner
    certificate = proof.certify_selected_owner(owner, pins)
    # Simulate distinct producer bytes at one slot, retaining valid geometry
    # and units. A certificate from a different role or row cannot be reused.
    if role == "query":
        row = replace(owner.projection, row=replace(owner.projection.row, bias_digest="f" * 64))
        other = replace(owner, query=replace(owner.query, projection=row))
    else:
        rows = list(getattr(owner.kv, role))
        row = rows[index]
        rows[index] = replace(row, row=replace(row.row, bias_digest="f" * 64))
        kv = replace(owner.kv, **{role: tuple(rows)})
        other = replace(owner, kv=kv, query=replace(owner.query, keys=kv.keys))
    with pytest.raises(ValueError, match="differs from authenticated selection or owner"):
        proof.check_selected_owner(certificate, other, pins)


def test_selected_certificate_refuses_transposed_roles_and_schedule(selected_owner):
    owner, pins = selected_owner
    certificate = proof.certify_selected_owner(owner, pins)
    with pytest.raises(ValueError, match="differs from authenticated selection or owner"):
        proof.check_selected_owner(certificate, owner, replace(pins, query_key=pins.key_value, key_value=pins.query_key))
    for rows in (owner.kv.keys, tuple(reversed(owner.kv.values))):
        with pytest.raises(ValueError, match="row binding differs"):
            replace(owner.kv, values=rows)


def test_selected_certificate_refuses_context_wide_score_owner(selected_owner):
    _, pins = selected_owner
    rows, gamma, k, v, (qw, qb) = generated.fixture()
    owner = resident._prepare(rows, gamma, (k, v, (2 * qw, qb)), b"s" * 32, b"r" * 32,
                              pins=pins.ordered()).composition
    score_scale = owner.projection.floor_scale * owner.kv.keys[0].floor_scale
    bound = max(map(max, owner.query.score_bounds))
    assert 4 * score_scale < bound < 2**62
    with pytest.raises(ValueError, match="public logit bound"):
        proof.certify_selected_owner(owner, pins)


def test_box_certificate_checks_same_prepared_producer_and_bound():
    pins = proof.SelectionPins(*(str(n) * 64 for n in range(1, 5)))
    rows, gamma, k, v, q = generated.fixture()
    prepared = resident._prepare(rows, gamma, (k, v, q), b"s" * 32, b"r" * 32, pins=pins.ordered())
    owner = prepared.composition
    cert = proof.certify_selected_owner(owner, pins, public_producer=prepared)
    proof.check_selected_owner(cert, owner, pins, public_producer=prepared)
    assert cert.score_code_bound <= max(map(max, owner.query.score_bounds))
    with pytest.raises(ValueError, match="same prepared owner"):
        proof.check_selected_owner(cert, replace(owner), pins, public_producer=prepared)
    with pytest.raises(ValueError, match="differs from committed producer"):
        proof.certify_selected_owner(
            owner, pins, public_producer=replace(prepared, query_bias=prepared.query_bias + 1),
        )
    with pytest.raises(ValueError, match="weights differ from commitment"):
        proof.certify_selected_owner(owner, pins, public_producer=replace(
            prepared, query_weights=replace(prepared.query_weights, values=-prepared.query_weights.values),
        ))


@pytest.mark.parametrize("role,channels", [("Q", 896), ("K", 128)])
def test_box_certificate_refuses_same_byte_signed_view_in_certify_and_verify(role, channels):
    pins = proof.SelectionPins(*(str(n) * 64 for n in range(1, 5)))
    rows, gamma, k, v, q = generated.fixture()
    prepared = resident._prepare(rows, gamma, (k, v, q), b"s" * 32, b"r" * 32, pins=pins.ordered())
    owner = prepared.composition
    cert = proof.certify_selected_owner(owner, pins, public_producer=prepared)
    weights = prepared.query_weights if role == "Q" else prepared.keys[0]
    assert weights.values.dtype == np.int32 and weights.values.shape == (channels, 896)
    alias = weights.values.view(np.int8)
    assert alias.shape == (channels, 3584) and alias.tobytes() == weights.values.tobytes()
    alias_weights = replace(weights, values=alias)
    tampered = (replace(prepared, query_weights=alias_weights) if role == "Q" else
                replace(prepared, keys=(alias_weights, *prepared.keys[1:])))
    with pytest.raises(ValueError, match="canonical signed radix weight words"):
        proof.certify_selected_owner(owner, pins, public_producer=tampered)
    with pytest.raises(ValueError, match="canonical signed radix weight words"):
        proof.check_selected_owner(cert, owner, pins, public_producer=tampered)


def test_box_proof_checks_weight_layout_and_quantization_before_digest():
    rows, gamma, k, v, q = generated.fixture()
    prepared = resident.prepare_generated(rows, gamma, k, v, q, session=b"s" * 32, request=b"r" * 32)
    owner = prepared.composition
    weights, bias = prepared.query_weights, prepared.query_bias
    for values in (weights.values.view(np.uint32), weights.values.reshape(448, 1792),
                   np.asfortranarray(weights.values)):
        assert values.tobytes() == weights.values.tobytes()
        with pytest.raises(ValueError, match="canonical signed radix weight words"):
            proof.floor_box_intervals(owner.projection, replace(weights, values=values), bias)
    with pytest.raises(ValueError, match="canonical signed radix weight words"):
        proof.floor_box_intervals(owner.projection, replace(weights, scales=weights.scales.astype(np.float64)), bias)
    for malformed in (replace(weights, scales=np.zeros_like(weights.scales)),
                      replace(weights, values=np.full_like(weights.values, 32513))):
        with pytest.raises(ValueError, match="outside radix quantization domain"):
            proof.floor_box_intervals(owner.projection, malformed, bias)


def test_box_projection_matches_exhaustive_public_corners():
    rows, gamma, k, v, (qw, qb) = generated.fixture()
    qw[:, 1] = qw[:, 0]
    qw[1::2, 1] *= -1
    qb[:] = np.linspace(-0.01, 0.02, qb.size, dtype=np.float32)
    prepared = resident.prepare_generated(rows, gamma, k, v, (qw, qb), session=b"s" * 32, request=b"r" * 32)
    row = prepared.composition.projection
    weights, bias = prepared.query_weights, prepared.query_bias
    intervals = proof.floor_box_intervals(row, weights, bias)
    radius = resident.wide.PROFILES["radix255"]
    corners = []
    for x, y in product((-radius, radius), repeat=2):
        dot = [int(w0) * x + int(w1) * y + int(b) for (w0, w1), b in zip(weights.values[:, :2], bias, strict=True)]
        corners.append(tuple((a * dot[i] + b * dot[j]) // 2**25
                             for i, (j, a, b) in enumerate(zip(row.partner, row.diagonal, row.cross, strict=True))))
    assert intervals == tuple((min(values), max(values)) for values in zip(*corners, strict=True))
    assert any(lo != -hi for lo, hi in intervals)
    assert any(max(abs(lo), abs(hi)) < cap for (lo, hi), cap in zip(intervals, row.floor_bounds, strict=True))


def test_box_certificate_still_refuses_ring_safe_too_wide_owner():
    pins = proof.SelectionPins(*(str(n) * 64 for n in range(1, 5)))
    rows, gamma, k, v, (qw, qb) = generated.fixture()
    prepared = resident._prepare(rows, gamma, (k, v, (2 * qw, qb)), b"s" * 32, b"r" * 32,
                                 pins=pins.ordered())
    owner = prepared.composition
    scale = owner.projection.floor_scale * owner.kv.keys[0].floor_scale
    assert 4 * scale < max(map(max, proof.producer_box_score_bounds(prepared))) < 2**62
    with pytest.raises(ValueError, match="public logit bound"):
        proof.certify_selected_owner(owner, pins, public_producer=prepared)


def test_box_certificate_admits_owner_that_coarse_envelope_refuses():
    pins = proof.SelectionPins(*(str(n) * 64 for n in range(1, 5)))
    rows, gamma, k, v, (qw, qb) = generated.fixture()
    prepared = resident._prepare(rows, gamma, (k, v, (np.float32(1.25) * qw, qb)),
                                 b"s" * 32, b"r" * 32, pins=pins.ordered())
    owner = prepared.composition
    limit = 4 * owner.projection.floor_scale * owner.kv.keys[0].floor_scale
    assert limit == 140_737_488_355_328 < max(map(max, owner.query.score_bounds))
    with pytest.raises(ValueError, match="public logit bound"):
        proof.certify_selected_owner(owner, pins)
    cert = proof.certify_selected_owner(owner, pins, public_producer=prepared)
    assert cert.score_code_bound == 129_888_031_034_886 < limit
    proof.check_selected_owner(cert, owner, pins, public_producer=prepared)


@pytest.mark.parametrize("role", ["Q", "K", "V"])
def test_bytes_backed_producer_feeds_proof_and_projection_planes(role):
    rows, gamma, k, v, q = generated.fixture()
    prepared = resident.prepare_generated(rows, gamma, k, v, q, session=b"s" * 32, request=b"r" * 32)
    q_owner, kv = prepared.composition.projection, prepared.composition.kv
    if role == "Q":
        weights, bindings, biases = prepared.query_weights, (q_owner,), (prepared.query_bias,)
    else:
        weights, bindings, _, _, _, biases, _ = prepared.keys if role == "K" else prepared.values

    # Current quantizer clears the flag on an owning allocation; that is
    # reversible. Freeze once before both proof and use, using the existing
    # immutable bytes snapshot primitive on the caller's producer fields.
    weights.values.setflags(write=True)
    weights.values.setflags(write=False)
    freeze = resident.wide._freeze_array
    owned = replace(weights, values=freeze(weights.values), scales=freeze(weights.scales))
    owned_biases = tuple(map(freeze, biases))
    for value in (owned.values, owned.scales, *owned_biases):
        for alias in (value, value.view(), value.view(np.int8)):
            with pytest.raises(ValueError, match="WRITEABLE"):
                alias.setflags(write=True)
    for original, frozen in ((weights.values, owned.values), (weights.scales, owned.scales)):
        assert original.tobytes() == frozen.tobytes()
        assert not np.shares_memory(original, frozen)
    admitted_words = owned.values.tobytes()
    for binding, original_bias, bias in zip(bindings, biases, owned_biases, strict=True):
        assert original_bias.tobytes() == bias.tobytes()
        intervals = proof.floor_box_intervals(binding, owned, bias)
        assert max(max(abs(lo), abs(hi)) for lo, hi in intervals) <= max(binding.floor_bounds)
        low, high = binding.bfv_weight_planes(owned)
        used_words = low.astype(np.int32) + resident.wide.RADIX * high.astype(np.int32)
        assert used_words.tobytes() == admitted_words


def test_refined_descriptor_cannot_substitute_for_shared_owner_context():
    prepared = resident.prepare_generated(*generated.fixture(), session=b"s" * 32, request=b"r" * 32,
                                          context=True)
    owner = prepared.composition
    coarse = owner.context_plan()
    refined = replace(coarse, score_bounds=proof.producer_box_score_bounds(prepared))
    assert refined != coarse and owner.context_fingerprint(refined) != owner.context_fingerprint(coarse)
    # Existing shared constructor rejects before accessing material or peer
    # state. A caller-only substitution cannot exercise refined admission.
    with pytest.raises(ValueError, match="does not bind the resident QK/KV composition"):
        resident.handoff.NativeKeyCache(None, owner.kv.keys, composition=owner, context=refined)


@pytest.mark.parametrize("role", ["Q", "K", "V"])
def test_context_approval_rejects_writable_backing_even_with_readonly_flags(role):
    rows, gamma, *sources = generated.fixture()
    prepared = resident._prepare(rows, gamma, sources, b"s" * 32, b"r" * 32, refined_context=True)

    def aliased(weights):
        words = weights.values.copy()
        words.flags.writeable = False
        return replace(weights, values=words)

    if role == "Q":
        object.__setattr__(prepared, "query_weights", aliased(prepared.query_weights))
    else:
        name = {"K": "keys", "V": "values"}[role]
        weights, *rest = getattr(prepared, name)
        object.__setattr__(prepared, name, (aliased(weights), *rest))
    with pytest.raises(ValueError, match="immutable bytes backing"):
        proof._ContextApproval(prepared)


def test_paired_interval_contains_exhaustive_negative_biased_floor_products():
    radius, divisor = 2, 4
    inputs = tuple(product(range(-radius, radius + 1), repeat=2))

    def points(affine):
        c0, c1, columns = affine
        return tuple(
            ((c0 + sum(x * a for x, (a, _) in zip(row, columns, strict=True))) // divisor,
             (c1 + sum(x * b for x, (_, b) in zip(row, columns, strict=True))) // divisor)
            for row in inputs
        )

    affines = tuple((c0, c1, ((a, b), (b, -a)))
                    for c0, c1, a, b in product((-3, 1), (-5, 2), range(-2, 3), range(-2, 3)))
    samples = tuple((affine, points(affine)) for affine in affines)
    for (q, q_points), (k, k_points) in product(samples, repeat=2):
        q_box, k_box = (tuple((min(axis), max(axis)) for axis in zip(*pts)) for pts in (q_points, k_points))
        lo, hi = proof._paired_interval(q, q_box, k, k_box, radius, divisor)
        actual = [q0 * k0 + q1 * k1 for (q0, q1), (k0, k1) in product(q_points, k_points)]
        assert lo <= min(actual) <= max(actual) <= hi


def _prepared_paired(kind):
    rows, gamma, k, v, q = generated.fixture()
    if kind == "dense":
        rows, gamma, (q, k) = resident.precision._fixture()
        v = np.roll(k[0], 9, axis=1) * np.float32(8), -k[1] * np.float32(8)
    elif kind in ("cancel", "aligned"):
        for weights, _ in (q, k):
            weights[:, 0] = 2**-14  # Keep both BFV limb planes admissible.
            weights[31::64, 0] = weights[63::64, 0] = 2**-4
        if kind == "cancel":
            k[0][63::64, 0] *= -1
    elif kind == "rescued":
        q[0][:] *= np.float32(1.25)
    return resident._prepare(rows, gamma, (k, v, q), b"s" * 32, b"r" * 32, refined_context=True)


@pytest.mark.parametrize("kind", ["sparse", "rescued", "cancel", "aligned", "dense"])
def test_paired_producer_certificate_generated_profiles(kind, monkeypatch):
    prepared = _prepared_paired(kind)
    owner = prepared.composition
    scale = owner.projection.floor_scale * owner.kv.keys[0].floor_scale
    old = proof.producer_box_score_bounds(prepared)
    signed = proof.producer_paired_score_intervals(prepared)
    bounds = proof._score_bounds(signed)
    assert all(new <= original for row, prior in zip(bounds, old, strict=True)
               for new, original in zip(row, prior, strict=True))
    if kind == "cancel":
        assert max(map(max, old)) > 4 * scale >= max(map(max, bounds))
    # Approval must consume the paired result in the existing bound descriptor.
    monkeypatch.setattr(proof, "producer_paired_score_intervals", lambda instance: signed if instance is prepared else ())
    if kind in ("aligned", "dense"):
        with pytest.raises(ValueError, match="paired public score certificate refused") as exc:
            proof._ContextApproval(prepared)
        summary = json.loads(str(exc.value).split(": ", 1)[1])
        assert not summary["logit_range_pass"]
        assert summary["max_score_code_bound"] == bounds[summary["head"]][summary["key_index"]] > 4 * scale
        assert summary["signed_gap_pass"] == (summary["max_score_code_bound"] < 2**62)
    else:
        approval = proof._ContextApproval(prepared)
        assert approval.context.score_bounds == bounds
        assert owner.context_fingerprint(approval.context) != owner.context_fingerprint(
            replace(approval.context, score_bounds=((0,) * 5,) * resident.QUERY_HEADS)
        )
        approval.retire()
        with pytest.raises(ValueError, match="not issued"):
            proof._ContextApproval(prepared)


@pytest.mark.parametrize("bound,scale,ranged,gap", [
    (4, 1, True, True), (5, 1, False, True),
    (2**62, 2**60, True, False), (2**62, 1, False, False),
])
def test_score_diagnostic_keeps_range_and_signed_gap_independent(bound, scale, ranged, gap):
    assert proof._score_range_summary(((0, bound), (bound, 0)), scale) == {
        "max_score_code_bound": bound, "head": 0, "key_index": 1, "score_scale": scale,
        "logit_range_pass": ranged, "signed_gap_pass": gap,
    }


def test_paired_proof_rejects_substituted_k_rows_and_immutable_bias():
    prepared = _prepared_paired("sparse")
    weights, rows, products, inputs, steps, biases, limbs = prepared.keys
    with pytest.raises(ValueError, match="K rows differ"):
        proof.producer_paired_score_intervals(replace(
            prepared, keys=(weights, rows[::-1], products, inputs, steps, biases, limbs),
        ))
    altered = resident.wide._freeze_array(biases[0] + 1)
    with pytest.raises(ValueError, match="differs from committed producer"):
        proof.producer_paired_score_intervals(replace(
            prepared, keys=(weights, rows, products, inputs, steps, (altered, *biases[1:]), limbs),
        ))


@pytest.mark.parametrize("refuse", [False, True])
def test_paired_cpu_admission_reports_only_bounded_certificate(refuse, monkeypatch):
    from examples.benchmarks import qwen_bumblebee_context_admission as admission

    observed = []
    resources = SimpleNamespace(
        monitor_started=True, policy=generated.approval_policy(pinned=True),
        observe=lambda *, launch=False: observed.append(launch),
    )
    rows, gamma, *sources = generated.fixture()
    if refuse:
        sources[-1][0][:] *= 2
    ceiling = generated.approval_launch_quote(pinned=True)

    def read():
        assert observed == [True]
        return rows, gamma, sources, admission.PINS

    if refuse:
        def no_quote(*args, **kwargs):
            pytest.fail("range refusal reached exact quote")

        monkeypatch.setattr(proof._ContextApproval, "claim", no_quote)
        with pytest.raises(ValueError, match="paired public score certificate refused") as error:
            admission._admit(resources, read, ceiling)
        summary = json.loads(str(error.value).split(": ", 1)[1])
        assert observed == [True, False]
    else:
        report = admission._admit(resources, read, ceiling)
        summary = report["public_score_certificate"]
        assert report["approval_retired"] and report["replay_refused"]
        assert report["exact_quote"]["launch_available_bytes"] <= ceiling["launch_available_bytes"]
    assert set(summary) == {
        "max_score_code_bound", "head", "key_index", "score_scale", "logit_range_pass", "signed_gap_pass",
    }
    assert summary["logit_range_pass"] is not refuse and summary["signed_gap_pass"]
    assert 0 <= summary["head"] < 14 and 0 <= summary["key_index"] < 5
