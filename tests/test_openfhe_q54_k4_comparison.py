"""Offline descriptor K4 comparison custody on generated 4/1/1 operands."""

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
