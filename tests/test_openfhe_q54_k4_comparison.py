"""Offline descriptor and generated K4 comparison custody on 4/1/1 operands."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks import openfhe_six_row_comparison as comparison
from examples.benchmarks import openfhe_six_row_observer as observer


@pytest.fixture(scope="module")
def operands():
    staged = observer._generated_operands(upstream, np, 643)
    binding = source.FixedTailSource(observer.TOKENS, observer.POSITIONS, observer.PHASES,
                                     source.descriptor_operand_digest(staged))
    return staged, binding, staged[0][:, :upstream.WIDTH].copy()


def test_k4_prepares_bound_fixture_and_independent_checked_references(operands, monkeypatch):
    staged, binding, skip = operands
    replay_clear = upstream._compare_delayed_value_clear
    seen = []

    def replay(owned, bound, candidate, **options):
        assert bound is binding
        assert owned[0] is not staged[0]
        assert candidate.wire.startswith(upstream._RESCALED_RMS_DESCRIPTOR_CLEAR)
        assert options["descriptor_k4"] is True and options["generated_limits"] is False
        replay, terminals = replay_clear(owned, bound, candidate, **options)
        seen.append((sha256(candidate.wire).hexdigest(), options["ideal"], terminals))
        return replay, terminals

    monkeypatch.setattr(upstream, "_compare_delayed_value_clear", replay)
    request, report = comparison._prepare_k4_comparison(*operands)
    (digest, ideal, delayed), = seen
    assert request.binding == (binding.sha256, digest, sha256(request.fixture).hexdigest())
    assert digest != upstream._CLEAR_PLAN
    assert request._delayed_role_quote() is None
    packed = np.frombuffer(request.fixture, dtype="<f8").reshape(3, 2, upstream.SLOTS)
    clear, phases, reference = request._pending
    assert clear["status"] == "deterministic-slack"
    assert phases is ideal
    assert tuple((phase.prefix, phase.rows) for phase in phases) == observer.PHASES

    for phase, (packed_source, packed_skip), expected, actual, checked in zip(
        phases, packed, reference, request._delayed_clear, delayed, strict=True,
    ):
        active = slice(phase.prefix - phase.rows, phase.prefix)
        np.testing.assert_array_equal(packed_source, upstream.pack_rows(staged[0][active]))
        np.testing.assert_array_equal(packed_skip, upstream._pack(skip[active]))
        independent, _ = upstream.tail_control._oracle(
            upstream._packed_rows(phase.residual, phase.rows), staged[4].astype(np.float64),
            np.asarray(staged[5], dtype=np.float64), active_rows=phase.rows,
        )
        np.testing.assert_array_equal(expected, independent)
        assert actual is checked and not np.shares_memory(expected, actual)
        assert not expected.flags.writeable and not actual.flags.writeable
        assert np.any(expected != actual)

    assert report == comparison.compare_delayed_clear(*operands, refined=True, refined_rms=True, rms_rescale=4)
    assert observer._delayed_report(report, semantic=True)["status"] == "delayed-clear-pass"
    terminals = np.concatenate([phase.ravel() for phase in delayed])
    assert comparison._assess(request._pending, terminals, None)["terminal_numeric_pass"] is True
    with pytest.raises(ValueError, match="requires the private role result"):
        request.assess(terminals)
    with pytest.raises(ValueError, match="already consumed"):
        request.assess(terminals)


def test_k4_cannot_launch_or_assess_a_role_frame_even_with_pinned_ingress():
    request, _ = comparison._prepare_k4_comparison(*upstream._generated_composition_operands())
    assert request.binding[2] == upstream._CLIENT_PIN[1]
    assert request._delayed_role_quote() is None
    with pytest.raises(ValueError, match="no delayed launch admission"):
        with request._delayed_launch(request.fixture):
            pytest.fail("offline comparison minted a launch identity")
    assert request._launch_identity is None

    _, size = roles._q54_result_layout(roles._GENERATED_Q54_DELAYED_ATTENTION_MODE)
    result = roles._Q54DelayedResult(None, bytes(size))
    with pytest.raises(ValueError, match="belongs to a different launch"):
        request._assess_delayed_result(result)
    with pytest.raises(ValueError, match="comparison already consumed"):
        request._assess_delayed_result(result)


@pytest.mark.parametrize(("fault", "reason"), [
    ("digest", "descriptor operand digest differs"),
    ("phases", "absolute position or phase binding differs"),
    ("skip", "independent skip differs"),
])
def test_k4_preparation_refuses_unbound_inputs(operands, fault, reason, monkeypatch):
    staged, binding, skip = operands
    if fault == "digest":
        binding = replace(binding, sha256="0" * 64)
    elif fault == "phases":
        binding = replace(binding, phases=binding.phases[::-1])
    else:
        skip = skip.copy()
        skip[-1, 0] = np.nextafter(skip[-1, 0], np.float32(np.inf))

    def unexpected(*args, **kwargs):
        pytest.fail("unbound operands reached delayed replay")

    monkeypatch.setattr(upstream, "_compare_delayed_value_clear", unexpected)
    with pytest.raises(ValueError, match=reason):
        comparison._prepare_k4_comparison(staged, binding, skip)


@pytest.fixture
def memory_checks(monkeypatch):
    checks = []

    class Memory:
        def __init__(self, *, quote):
            self.quote = quote

        def observe(self, *, launch=False):
            checks.append((self.quote, launch))

    monkeypatch.setattr(roles, "DarwinRefreshMemory", Memory)
    return checks


def test_generated_k4_prepares_one_pinned_candidate_and_private_references(monkeypatch, memory_checks):
    build = upstream._checked_generated_candidate
    seal = upstream._generated_k4_split_and_quote
    replay_clear = upstream._compare_delayed_value_clear
    seen = []

    def candidate(*args, **options):
        built = build(*args, **options)
        seen.append(built)
        return built

    def split_and_quote(built, **options):
        assert len(seen) == 1 and built is seen[0]
        return seal(built, **options)

    def replay(staged, binding, built, **options):
        assert len(seen) == 1 and built is seen[0]
        assert options["generated_limits"] is True and options["descriptor_k4"] is False
        report, terminals = replay_clear(staged, binding, built, **options)
        seen.extend((staged, options["ideal"], terminals))
        return report, terminals

    monkeypatch.setattr(upstream, "_checked_generated_candidate", candidate)
    monkeypatch.setattr(upstream, "_generated_k4_split_and_quote", split_and_quote)
    monkeypatch.setattr(upstream, "_compare_delayed_value_clear", replay)
    request, provider, quote, report = comparison._prepare_generated_k4_comparison(wan=True)
    built, staged, ideal, delayed = seen
    assert built.wire.startswith(upstream._RESCALED_RMS_CLEAR)
    assert request.binding == (upstream._GENERATED_OPERAND, upstream._RESCALED_RMS_CLEAR_PLAN,
                               upstream._CLIENT_PIN[1])
    assert quote["pins"]["clear_sha256"] == request.binding[1] == sha256(built.wire).hexdigest()
    assert provider.startswith(upstream._RESCALED_RMS_SEALED)
    assert sha256(provider).hexdigest() == quote["pins"]["provider"][1]
    assert request.fixture == comparison._client_fixture(built)
    assert quote["scope"] == "offline generated K4 PRE64 estimate only; no role admission"
    assert quote["preparation"]["stage_bytes"]["reference_replay"]["sealed_provider"] == len(provider)
    assert memory_checks[0] == (quote["preparation"]["memory"], True)
    assert len(memory_checks) > 1 and all(not launch for _, launch in memory_checks[1:])
    assert report["status"] == "delayed-clear-pass"
    assert report["checked_residual_rows"] == 6 and report["checked_terminal_slots"] == 24_576
    clear, phases, references = request._pending
    assert clear["status"] == "deterministic-slack"
    assert phases is ideal
    assert tuple((phase.prefix, phase.rows) for phase in phases) == observer.PHASES
    for phase, expected, actual in zip(phases, references, delayed, strict=True):
        independent, _ = upstream.tail_control._oracle(
            upstream._packed_rows(phase.residual, phase.rows), staged[4].astype(np.float64),
            np.asarray(staged[5], dtype=np.float64), active_rows=phase.rows,
        )
        np.testing.assert_array_equal(expected, independent)
        assert not expected.flags.writeable and not actual.flags.writeable
        assert not np.shares_memory(expected, actual) and np.any(expected != actual)

    # Equal ingress bytes do not make a generated K4 comparison or clear
    # candidate usable with the live Mode 8 profile.
    assert request._delayed_role_quote() is None
    with pytest.raises(ValueError, match="no delayed launch admission"):
        with request._delayed_launch(request.fixture):
            pytest.fail("offline K4 comparison minted a launch identity")
    with pytest.raises(ValueError, match="clear plan pin differs"):
        upstream._checked_delayed_value_terminals(staged, None, built, request.fixture)
    with pytest.raises(ValueError, match="belongs to a different launch"):
        request._assess_delayed_result(roles._Q54DelayedResult(object(), b"mode 8"))


@pytest.mark.parametrize(("profile", "reason"), [
    ("descriptor", "descriptor K4 is not part of"),
    ("mode8", "clear plan pin differs"),
])
def test_generated_k4_refuses_cross_profile_candidate(profile, reason, memory_checks, monkeypatch):
    def candidate(*args, check_work, rms_rescale):
        assert rms_rescale == 4
        k4 = profile == "descriptor"
        return upstream._candidate(
            *args, tail_profile=upstream.TailProfile.CONTINUATION_PRE64, check_work=check_work,
            refined=k4, refined_rms=k4, rms_rescale=4 if k4 else 1, descriptor_k4=k4,
        )

    monkeypatch.setattr(upstream, "_checked_generated_candidate", candidate)
    monkeypatch.setattr(source, "enclose_fixed_tail", lambda *args: pytest.fail("cross-use reached reference replay"))
    with pytest.raises(ValueError, match=reason):
        comparison._prepare_generated_k4_comparison()


def test_generated_k4_refuses_insufficient_memory_before_operands(monkeypatch):
    class InsufficientMemory:
        def __init__(self, *, quote):
            assert quote == upstream._delayed_preparation_quote(rms_rescale=4)["memory"]

        def observe(self, *, launch):
            assert launch
            raise RuntimeError("available floor violated")

    monkeypatch.setattr(roles, "DarwinRefreshMemory", InsufficientMemory)
    monkeypatch.setattr(upstream, "_generated_composition_operands", lambda: pytest.fail("generated operands"))
    with pytest.raises(RuntimeError, match="available floor violated"):
        comparison._prepare_generated_k4_comparison()


@pytest.mark.parametrize(("fault", "reason"), [
    ("quote", "differs from offline prequote"),
    ("replay", "clear replay plan differs"),
    ("terminal", "mixed generated MLP exceeds output bound"),
])
def test_generated_k4_refuses_drift(fault, reason, memory_checks, monkeypatch):
    if fault == "quote":
        prequote = upstream._k4_delayed_memory_prequote(wan=False)
        monkeypatch.setattr(upstream, "_k4_delayed_memory_prequote",
                            lambda *, wan: prequote | {"launch_available_bytes": 0})
        monkeypatch.setattr(source, "enclose_fixed_tail", lambda *args: pytest.fail("quote drift reached replay"))
    else:
        replay_clear = upstream._compare_delayed_value_clear

        def replay(*args, **options):
            report, terminals = replay_clear(*args, **options)
            if fault == "replay":
                report["sha256"] = upstream._CLEAR_PLAN
            else:
                first = terminals[0].copy()
                first[1, 0] += 1
                terminals = (first, *terminals[1:])
            return report, terminals

        monkeypatch.setattr(upstream, "_compare_delayed_value_clear", replay)
    with pytest.raises(ValueError, match=reason):
        comparison._prepare_generated_k4_comparison()
