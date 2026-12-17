from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
import hmac

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail_source as source


@pytest.fixture(scope="module")
def operands():
    rng = np.random.default_rng(642)

    def signed(shape, divisor):
        values = rng.integers(1, 17, shape) * rng.choice((-1, 1), shape)
        return (values / divisor).astype(np.float32)

    return (
        signed((6, 896), 1024), (1 + signed(896, 128)).astype(np.float32),
        ((signed((128, 896), 512), signed(128, 128)),
         (signed((64, 896), 512), signed(64, 128)),
         (signed((64, 896), 1024), signed(64, 256))),
        signed((128, 128), 8192), (1 + signed(128, 128)).astype(np.float32),
        tuple(signed((128, 128), 512) for _ in range(3)), 1e-6, 1e6,
    )


@pytest.fixture(scope="module")
def binding(operands):
    return source.FixedTailSource(
        (9707, 11, 1495, 0, 198, 785), (0, 1, 2, 3, 4, 5), ((4, 4), (5, 1), (6, 1)),
        source.descriptor_operand_digest(operands),
    )


def _decimal_residuals(operands, *, trace=None):
    """Dense full causal oracle; no interval, packing, or QKV helpers."""
    def vector(values):
        return [Decimal.from_float(float(x)) for x in values]

    def dot(x, y):
        return sum(a * b for a, b in zip(x, y, strict=True))

    def trig(angle):
        sin_term, cos_term = angle, Decimal(1)
        sine, cosine = sin_term, cos_term
        for n in range(1, 68):
            sin_term *= -angle**2 / (2 * n * (2 * n + 1))
            cos_term *= -angle**2 / (2 * n * (2 * n - 1))
            sine += sin_term
            cosine += cos_term
        return sine, cosine

    def rotate(vector, rotation):
        left = [vector[i] * cos - vector[i + 32] * sin for i, (sin, cos) in enumerate(rotation)]
        right = [vector[i + 32] * cos + vector[i] * sin for i, (sin, cos) in enumerate(rotation)]
        return left + right

    embeddings, gamma, projections, output, _, _, epsilon, theta = operands
    with localcontext() as ctx:
        ctx.prec = 85
        embeddings = [vector(row) for row in embeddings]
        gamma = vector(gamma)
        normalized = []
        energies = [dot(row, row) / 896 + Decimal.from_float(epsilon) for row in embeddings]
        for row, energy in zip(embeddings, energies, strict=True):
            denom = energy.sqrt()
            normalized.append([x * scale / denom for x, scale in zip(row, gamma, strict=True)])
        q, k, v = (
            [[dot(row, matrix_row) + bias for matrix_row, bias in zip(
                map(vector, weights), vector(biases), strict=True,
            )] for row in normalized]
            for weights, biases in projections
        )
        rotations = [[trig(pos * Decimal.from_float(theta)**(-Decimal(i) / 32))
                      for i in range(32)] for pos in range(6)]
        keys = [rotate(row, rotation) for row, rotation in zip(k, rotations, strict=True)]
        output = [vector(row) for row in output]
        residuals = []
        for pos, row in enumerate(q):
            joined, per_head_scores = [], []
            for head in range(2):
                query = rotate(row[64 * head:64 * (head + 1)], rotations[pos])
                scores = [dot(query, key) / 8 for key in keys[:pos + 1]]
                per_head_scores.append(scores)
                exponentials = [score.exp() for score in scores]
                total = sum(exponentials)
                joined.extend(dot(exponentials, features) / total for features in zip(*v[:pos + 1], strict=True))
            if trace is not None:
                trace.append((energies[pos] * 4096, normalized[pos], per_head_scores))
            residuals.append([x + dot(joined, weight) for x, weight in
                              zip(embeddings[pos][:128], output, strict=True)])
        return residuals


@pytest.fixture(scope="module")
def oracle(operands):
    return _decimal_residuals(operands)


def _rows(phases, field):
    return np.concatenate([getattr(p, field).reshape(128, 32).T[:p.rows] for p in phases])


def _contains(phases, oracle):
    lower, upper = (_rows(phases, field) for field in ("ideal_lower", "ideal_upper"))
    return all(Decimal.from_float(a) <= exact <= Decimal.from_float(b)
               for lo, hi, row in zip(lower, upper, oracle, strict=True)
               for a, b, exact in zip(lo, hi, row, strict=True))


def test_attention_boxes_enclose_causal_decimal_weights(operands, binding):
    trace = []
    _decimal_residuals(operands, trace=trace)
    _, attention = source._phases_and_attention(source._bind(operands, binding))
    with localcontext() as ctx:
        ctx.prec = 85
        for pos, ((_, _, scores), box) in enumerate(zip(trace, attention, strict=True)):
            assert box.shape == (2, 2, pos + 1)
            for head, row in enumerate(scores):
                weights = [x.exp() for x in row]
                total = sum(weights)
                for token, weight in enumerate(weights):
                    lo, hi = box[:, head, token]
                    assert Decimal.from_float(lo) <= weight / total <= Decimal.from_float(hi)


def test_fixed_tail_ideal_boxes_enclose_all_decimal_residuals(operands, binding, oracle):
    phases = source.enclose_fixed_tail(operands, binding)
    assert [(p.prefix, p.rows) for p in phases] == [(4, 4), (5, 1), (6, 1)]
    assert _contains(phases, oracle)
    assert np.max(_rows(phases, "ideal_upper") - _rows(phases, "ideal_lower")) < 1e-10
    for phase in phases:
        for slots in (phase.residual, phase.ideal_lower, phase.ideal_upper):
            assert not slots.reshape(128, 32)[:, phase.rows:].any()


@pytest.mark.parametrize("fault", ["bias", "head", "position", "causal", "rms-tail"])
def test_asymmetric_oracle_detects_wrong_layer_arithmetic(operands, binding, oracle, monkeypatch, fault):
    if fault == "position":
        rope = source._rope_intervals
        monkeypatch.setattr(source, "_rope_intervals", lambda *a, **kw: np.roll(rope(*a, **kw), 1, axis=2))
    elif fault == "head":
        scores = source._scores
        monkeypatch.setattr(source, "_scores", lambda q, k: scores(tuple(x[::-1] for x in q), k))
    elif fault == "causal":
        weight = source._weight
        monkeypatch.setattr(source, "_weight", lambda scores, i: weight(scores, scores[0].shape[-1] - i - 1))
    else:
        values = list(operands)
        if fault == "bias":
            values[2] = tuple((matrix, np.zeros_like(bias)) for matrix, bias in values[2])
        else:
            values[0] = values[0].copy()
            values[0][:, 128:] = 0
        operands = tuple(values)
        binding = replace(binding, sha256=source.descriptor_operand_digest(operands))
    assert not _contains(source.enclose_fixed_tail(operands, binding), oracle)


@pytest.mark.parametrize(("fault", "match"), [
    ("token-order", "binding differs"), ("absolute-position", "binding differs"),
    ("phase", "binding differs"), ("row-order", "digest differs"), ("bias", "digest differs"),
    ("digest", "digest differs"), ("post-gamma", "digest differs"), ("down", "digest differs"),
    ("dtype", "float32 dtype differs"), ("complex", "float32 dtype differs"),
    ("nonfinite", "nonfinite.*operand"), ("score", "nonfinite.*score"),
])
def test_fixed_tail_refuses_wrong_source_binding(operands, binding, monkeypatch, fault, match):
    values = list(operands)
    if fault == "token-order":
        binding = replace(binding, tokens=binding.tokens[::-1])
    elif fault == "absolute-position":
        binding = replace(binding, positions=(0, 1, 2, 3, 0, 1))
    elif fault == "phase":
        binding = replace(binding, phases=((4, 4), (6, 1), (5, 1)))
    elif fault == "row-order":
        values[0] = values[0][::-1]
    elif fault == "bias":
        q, k, v = values[2]
        values[2] = ((q[0], q[1][::-1]), k, v)
    elif fault == "digest":
        binding = replace(binding, sha256="0" * 64)
    elif fault == "post-gamma":
        values[4] = -values[4]
    elif fault == "down":
        values[5] = (*values[5][:2], values[5][2].T)
    elif fault in ("dtype", "complex"):
        values[0] = values[0].astype(np.float64 if fault == "dtype" else np.complex64)
    elif fault == "nonfinite":
        values[0] = values[0].copy()
        values[0][0, -1] = np.nan
    elif fault == "score":
        scores = source._scores
        monkeypatch.setattr(source, "_scores", lambda *args: tuple(x * np.inf for x in scores(*args)))
    with pytest.raises(ValueError, match=match):
        source.enclose_fixed_tail(tuple(values), binding)


@pytest.fixture(scope="module")
def proof(operands, binding):
    phases = source.enclose_fixed_tail(operands, binding)
    execution = sha256(b"generated protected-execution scope, no trained evidence").hexdigest()
    scope = source.protected_residual_scope(binding, phases, execution)
    return source.ProtectedResidualProof(scope, Fraction(1, 1000), b"generated verifier fixture")


def _proof_tag(claim):
    scope = claim.scope
    bound = claim.row_l2_bound
    message = "|".join((scope.source_sha256, scope.enclosure_sha256, scope.execution_sha256,
                        f"{bound.numerator}/{bound.denominator}")).encode("ascii")
    return hmac.digest(b"generated-only proof fixture key", message, "sha256")


def test_fixed_tail_cpu_replay_requires_separate_verified_evidence(operands, binding, proof):
    proof = replace(proof, evidence=_proof_tag(proof))

    def verify(claim):
        assert claim is proof
        assert claim.row_l2_bound == Fraction(1, 1000)
        return hmac.compare_digest(claim.evidence, _proof_tag(claim))

    report = source.replay_fixed_tail(
        operands, binding, execution_sha256=proof.scope.execution_sha256, proof=proof, verify_proof=verify,
    )
    assert report["status"] == "fixed-token-pass"
    assert report["checked_terminal_slots"] == 24_576
    assert report["profile"]["tower_path"] == (20, 10, 9, 4, 3, 2)
    assert all(max(p["rms_relative_l2_per_row"]) <= 1e-7 and p["mlp_max_abs_error_all_slots"] <= 5e-5
               and p["max_abs_inactive_by_terminal"] == [0, 0] for p in report["phases"])


@pytest.mark.parametrize("fault", ["missing", "source", "enclosure", "execution", "radius", "verifier", "rejected"])
def test_fixed_tail_rejects_missing_or_wrong_scope_proof(operands, binding, proof, fault, monkeypatch):
    def refuse_replay(*_):
        pytest.fail("unverified proof reached fixed-tail replay")

    monkeypatch.setattr(source, "fixed_tail_clear", refuse_replay)
    execution = proof.scope.execution_sha256

    def verify(_):
        pytest.fail("invalid proof reached the external verifier")

    if fault == "missing":
        proof = None
    elif fault in ("source", "enclosure", "execution"):
        proof = replace(proof, scope=replace(proof.scope, **{f"{fault}_sha256": "0" * 64}))
    elif fault == "radius":
        proof = replace(proof, row_l2_bound=Fraction(1001, 1_000_000))
    elif fault == "verifier":
        verify = None
    else:
        verify = lambda _: False
    with pytest.raises(ValueError, match="proof missing or out of scope"):
        source.replay_fixed_tail(operands, binding, execution_sha256=execution, proof=proof, verify_proof=verify)


class _NoncanonicalDigest(str):
    def __eq__(self, other):
        pytest.fail("digest subclass reached equality")

    def __ne__(self, other):
        pytest.fail("digest subclass reached inequality")


@pytest.mark.parametrize("field", ["source_sha256", "enclosure_sha256", "execution_sha256"])
def test_fixed_tail_rejects_authentic_noncanonical_scope_before_verifier(
    operands, binding, proof, monkeypatch, field,
):
    def verify(claim):
        calls.append("verifier")
        return hmac.compare_digest(claim.evidence, _proof_tag(claim))

    def replay(*_):
        calls.append("replay")

    expected_execution = proof.scope.execution_sha256
    different_digest = sha256(f"different {field}".encode()).hexdigest()
    if field == "execution_sha256":
        # The signature authenticates execution A, while replay requests B.
        expected_execution = different_digest
        different_digest = proof.scope.execution_sha256
    signed = replace(proof, scope=replace(proof.scope, **{field: different_digest}))
    signed = replace(signed, evidence=_proof_tag(signed))
    noncanonical = replace(signed, scope=replace(signed.scope, **{field: _NoncanonicalDigest(different_digest)}))
    assert noncanonical.evidence is signed.evidence
    assert hmac.compare_digest(noncanonical.evidence, _proof_tag(noncanonical))
    monkeypatch.setattr(source, "fixed_tail_clear", replay)

    for claim in (signed, noncanonical):
        calls = []
        with pytest.raises(ValueError, match="proof missing or out of scope"):
            source.replay_fixed_tail(
                operands, binding, execution_sha256=expected_execution, proof=claim, verify_proof=verify,
            )
        assert calls == []


@pytest.mark.parametrize("digest", [_NoncanonicalDigest("0" * 64), "A" * 64, "0" * 63, "g" * 64, b"0" * 64])
def test_fixed_tail_rejects_noncanonical_source_digest(operands, binding, digest):
    with pytest.raises(ValueError, match="source binding type or digest"):
        source.enclose_fixed_tail(operands, replace(binding, sha256=digest))


@pytest.mark.parametrize("which", ["source", "scope", "proof"])
def test_fixed_tail_rejects_substitute_objects_before_field_access(operands, binding, proof, which):
    if which == "source":
        class Substitute(source.FixedTailSource):
            def __getattribute__(self, name):
                pytest.fail(f"source substitute field accessed: {name}")

        binding = Substitute(binding.tokens, binding.positions, binding.phases, binding.sha256)
    elif which == "scope":
        class Substitute(source.ProtectedResidualScope):
            def __getattribute__(self, name):
                pytest.fail(f"scope substitute field accessed: {name}")

        scope = proof.scope
        proof = replace(proof, scope=Substitute(scope.source_sha256, scope.enclosure_sha256, scope.execution_sha256))
    else:
        class Substitute(source.ProtectedResidualProof):
            def __getattribute__(self, name):
                pytest.fail(f"proof substitute field accessed: {name}")

        proof = Substitute(proof.scope, proof.row_l2_bound, proof.evidence)

    def verify(_):
        pytest.fail("substitute object reached verifier")

    with pytest.raises(ValueError, match="source binding type or digest|proof missing or out of scope"):
        source.replay_fixed_tail(operands, binding, execution_sha256="0" * 64, proof=proof, verify_proof=verify)


class _NoIntCoercion(int):
    def __int__(self):
        pytest.fail("proof radius component was coerced to int")

    def __index__(self):
        pytest.fail("proof radius component was coerced to an index")


def _fraction_with_ratio(numerator, denominator):
    # The public constructor accepts float.as_integer_ratio() directly.
    class RatioFloat(float):
        def as_integer_ratio(self):
            return numerator, denominator

    return Fraction(RatioFloat())


@pytest.mark.parametrize(("bound", "expect_gcd"), [
    pytest.param(Fraction(np.int64(1), np.int64(1000)), False, id="fixed-width-components"),
    pytest.param(_fraction_with_ratio(_NoIntCoercion(1), 1000), False, id="custom-numerator"),
    pytest.param(_fraction_with_ratio(1, _NoIntCoercion(1000)), False, id="custom-denominator"),
    pytest.param(_fraction_with_ratio(True, 1000), False, id="bool-numerator"),
    pytest.param(_fraction_with_ratio(0, True), False, id="bool-denominator"),
    pytest.param(_fraction_with_ratio(1, 0), False, id="zero-denominator"),
    pytest.param(_fraction_with_ratio(0, -1), False, id="negative-denominator"),
    pytest.param(_fraction_with_ratio(2, 2000), True, id="unreduced"),
    pytest.param(_fraction_with_ratio(0, 1000), True, id="unreduced-zero"),
    pytest.param(Fraction(-1, 1000), False, id="negative-radius"),
    pytest.param(Fraction(1, 1000) + Fraction(1, 10**30), True, id="exact-increment-over-bound"),
])
def test_fixed_tail_rejects_authentic_invalid_radius_before_verifier(
    operands, binding, proof, monkeypatch, bound, expect_gcd,
):
    claim = replace(proof, row_l2_bound=bound)
    claim = replace(claim, evidence=_proof_tag(claim))
    assert hmac.compare_digest(claim.evidence, _proof_tag(claim))
    assert type(claim.row_l2_bound) is Fraction
    gcd_calls = []
    gcd = source.gcd

    def checked_gcd(numerator, denominator):
        assert expect_gcd and type(numerator) is int and type(denominator) is int
        gcd_calls.append((numerator, denominator))
        return gcd(numerator, denominator)

    def verify(_):
        pytest.fail("invalid authenticated radius reached verifier")

    def replay(*_):
        pytest.fail("invalid authenticated radius reached replay")

    monkeypatch.setattr(source, "gcd", checked_gcd)
    monkeypatch.setattr(source, "fixed_tail_clear", replay)
    with pytest.raises(ValueError, match="proof missing or out of scope"):
        source.replay_fixed_tail(
            operands, binding, execution_sha256=proof.scope.execution_sha256, proof=claim, verify_proof=verify,
        )
    assert bool(gcd_calls) is expect_gcd
