"""Conditional input RMS bounds on the CPU-only descriptor K4 comparison."""

import builtins
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_six_row_comparison as comparison
from examples.benchmarks import openfhe_six_row_observer as observer


_K4 = dict(refined=True, refined_rms=True, rms_rescale=4)
_SCALE = 10**15


def test_seed_643_delayed_clear_reports_conditional_envelope(monkeypatch):
    from examples.benchmarks import openfhe_q54_execution_error_rms_residual as rms

    staged = observer._generated_operands(upstream, np, 643)
    binding = source.FixedTailSource(observer.TOKENS, observer.POSITIONS, observer.PHASES,
                                     source.descriptor_operand_digest(staged))
    skip = staged[0][:, :upstream.WIDTH].copy()
    assert binding.sha256 != upstream._GENERATED_OPERAND

    work = 0
    semantic_candidate_id = None
    owned_gamma_id = None
    semantic = upstream._compare_delayed_value_clear
    bound = rms._bound_k4_replay

    def observe_work():
        nonlocal work
        work += 1

    def replay(owned, binding, candidate, **options):
        nonlocal semantic_candidate_id, owned_gamma_id
        assert options["descriptor_k4"] is True
        assert candidate.wire.startswith(upstream._RESCALED_RMS_DESCRIPTOR_CLEAR)
        result = semantic(owned, binding, candidate, **options)
        semantic_candidate_id = id(candidate)
        owned_gamma_id = id(owned[1])
        return result

    def finite(candidate, gamma, *, check_work):
        assert id(candidate) == semantic_candidate_id
        assert id(gamma) == owned_gamma_id
        assert gamma is not staged[1]
        assert check_work is observe_work
        before = work
        phases = bound(candidate, gamma, check_work=check_work)
        assert work > before
        return phases

    monkeypatch.setattr(upstream, "_compare_delayed_value_clear", replay)
    monkeypatch.setattr(rms, "_bound_k4_replay", finite)
    report = comparison.compare_delayed_clear(staged, binding, skip, check_work=observe_work, rms_envelope=True, **_K4)
    print(report)
    assert report.keys() == {
        "status", "checked_residual_rows", "residual_l2_upper_max", "checked_terminal_slots",
        "rms_row_relative_l2_max", "mlp_all_slot_abs_error_max", "conditional_pre_gamma_e15",
        "conditional_raw_gamma_e15", "conditional_reset_gamma_e15",
    }
    assert report["status"] == "delayed-clear-pass"
    assert report["checked_residual_rows"] == 6
    assert report["checked_terminal_slots"] == 24576
    for key, expected in {
        "conditional_pre_gamma_e15": 6117423768,
        "conditional_raw_gamma_e15": 6884018483,
        "conditional_reset_gamma_e15": 7364576777,
    }.items():
        assert type(report[key]) is int and report[key] == expected


@pytest.mark.parametrize("value", [None, 0, 1, "true", np.bool_(True)])
def test_envelope_requires_builtin_boolean(value):
    with pytest.raises(ValueError, match="envelope requires a boolean"):
        comparison.compare_delayed_clear(None, None, None, rms_envelope=value, **_K4)


@pytest.mark.parametrize("options", [{}, {"refined": True, "refined_rms": True}, {"rms_rescale": 4}])
def test_envelope_rejects_other_profiles(options):
    with pytest.raises(ValueError, match="requires combined refined"):
        comparison.compare_delayed_clear(None, None, None, rms_envelope=True, **options)


def test_semantic_refusal_precedes_finite_replay(monkeypatch):
    def refuse(*args, **kwargs):
        raise ValueError("semantic refusal")

    def forbidden(*args, **kwargs):
        pytest.fail("finite bounds ran before semantic replay passed")

    monkeypatch.setattr(comparison, "_owned_staged", lambda *args: (None, None))
    monkeypatch.setattr(upstream, "_candidate", lambda *args, **kwargs: None)
    monkeypatch.setattr(comparison, "_check_refined_packed_schedule", lambda *args, **kwargs: None)
    ideal = tuple(SimpleNamespace(prefix=prefix, rows=rows) for prefix, rows in observer.PHASES)
    monkeypatch.setattr(source, "enclose_fixed_tail", lambda *args: ideal)
    monkeypatch.setattr(upstream, "_compare_delayed_value_clear", refuse)
    monkeypatch.setattr(comparison, "_conditional_rms_envelope", forbidden)
    with pytest.raises(ValueError, match="semantic refusal"):
        comparison.compare_delayed_clear(None, None, None, rms_envelope=True, **_K4)


@pytest.mark.parametrize(("stop_at", "expected"), [
    (1, ["check"]),
    (2, ["check", "import", "check"]),
    (3, ["check", "import", "check", "replay", "check"]),
])
def test_work_check_can_refuse_around_import_and_replay(monkeypatch, stop_at, expected):
    from examples.benchmarks import openfhe_q54_execution_error_rms_residual as rms

    events = []
    checks = 0
    original_import = builtins.__import__

    def audit_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "examples.benchmarks" and "openfhe_q54_execution_error_rms_residual" in (fromlist or ()):
            events.append("import")
        return original_import(name, globals, locals, fromlist, level)

    def observe_work():
        nonlocal checks
        checks += 1
        events.append("check")
        if checks == stop_at:
            raise RuntimeError("work refused")

    def bound(candidate, gamma, *, check_work):
        events.append("replay")
        assert check_work is observe_work
        return ()  # Cancellation must precede even phase validation.

    monkeypatch.setattr(rms, "_bound_k4_replay", bound)
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", audit_import)
        with pytest.raises(RuntimeError, match="work refused"):
            comparison._conditional_rms_envelope(None, None, check_work=observe_work)
    assert events == expected


@pytest.fixture
def finite_result(monkeypatch):
    from examples.benchmarks import openfhe_q54_execution_error_rms_residual as rms

    region = rms.RescaledRegion(*([Fraction(3, 2 * _SCALE)] * 7))
    raw, reset = Fraction(5, 2 * _SCALE), Fraction(7, 2 * _SCALE)
    trace = (rms.wrap.Check(101, "test", 46, 1),) * 224
    phases = [
        rms.RefinedPhase(shape, region, region, region if shape[0] < upstream.ROWS else None, raw, reset, trace)
        for shape in upstream.TWO_DECODE_SHAPES
    ]
    monkeypatch.setattr(rms, "_bound_k4_replay", lambda *args, **kwargs: tuple(phases))
    return phases


@pytest.mark.parametrize("region_name", ["active", "feature_padding", "inactive_rows"])
def test_envelope_rounds_up_maxima_across_phases_and_regions(finite_result, region_name):
    phases = finite_result
    region = replace(getattr(phases[1], region_name), t101=Fraction(9, 2 * _SCALE))
    phases[1] = replace(phases[1], **{region_name: region})
    phases[0] = replace(phases[0], gamma_reset_babies=Fraction(13, 2 * _SCALE))
    phases[2] = replace(phases[2], gamma_raw_babies=Fraction(11, 2 * _SCALE))
    assert comparison._conditional_rms_envelope(None, None, check_work=None) == {
        "conditional_pre_gamma_e15": 5, "conditional_raw_gamma_e15": 6, "conditional_reset_gamma_e15": 7,
    }


@pytest.mark.parametrize(("fault", "reason"), [
    ("missing_phase", "phase order"),
    ("reordered_phases", "phase order"),
    ("active", "region coverage"),
    ("feature_padding", "region coverage"),
    ("inactive_rows", "region coverage"),
    ("unexpected_inactive", "region coverage"),
    ("missing_check", "wrap coverage"),
    ("no_headroom", "headroom"),
    ("zero_headroom", "headroom"),
    ("zero_bound", "positive signed 64-bit"),
    ("overflow", "positive signed 64-bit"),
])
def test_incomplete_or_out_of_range_envelope_is_refused(finite_result, fault, reason):
    phases = finite_result
    phase = phases[2]
    if fault == "missing_phase":
        phases.pop()
    elif fault == "reordered_phases":
        phases.reverse()
    elif fault in ("active", "feature_padding", "inactive_rows"):
        phases[2] = replace(phase, **{fault: None})
    elif fault == "unexpected_inactive":
        phases[0] = replace(phases[0], inactive_rows=phase.active)
    elif fault == "missing_check":
        phases[2] = replace(phase, trace=phase.trace[:-1])
    elif fault in ("no_headroom", "zero_headroom"):
        check = replace(phase.trace[-1], headroom=None if fault == "no_headroom" else 0)
        phases[2] = replace(phase, trace=(*phase.trace[:-1], check))
    elif fault == "zero_bound":
        phases[:] = [replace(entry, gamma_raw_babies=Fraction(0)) for entry in phases]
    elif fault == "overflow":
        phases[2] = replace(phase, gamma_reset_babies=Fraction(2**63, _SCALE))
    with pytest.raises(ValueError, match=reason):
        comparison._conditional_rms_envelope(None, None, check_work=None)
