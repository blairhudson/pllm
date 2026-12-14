from dataclasses import replace
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail as tail
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks import openfhe_six_row_comparison as comparison
from examples.benchmarks import openfhe_six_row_observer as observer


def test_generated_comparison_uses_pinned_full_fixture_and_one_complete_assessment():
    request = comparison.generated_comparison()
    assert request.binding == (upstream._GENERATED_OPERAND, upstream._CLEAR_PLAN, upstream._CLIENT_PIN[1])
    fixture = np.frombuffer(request.fixture, dtype="<f8").reshape(3, 2, upstream.SLOTS)
    staged, _, skip = upstream._generated_composition_operands()
    for (prefix, rows), (packed, packed_skip) in zip(observer.PHASES, fixture, strict=True):
        active = slice(prefix - rows, prefix)
        np.testing.assert_array_equal(packed, upstream.pack_rows(staged[0][active]))
        np.testing.assert_array_equal(packed_skip, upstream._pack(skip[active]))

    # CPU stand-ins for the legacy terminal-only path.
    _, phases, reference = request._pending
    terminals = np.concatenate([phase.ravel() for phase in reference])
    report = request.assess(terminals)
    assert report["clear_observer"]["status"] == "deterministic-slack"
    assert len(report["clear_observer"]["l2"]) == 6
    assert [(p["prefix"], p["rows"]) for p in report["decoded_terminals"]] == list(observer.PHASES)
    assert sum(p["checked_terminal_slots"] for p in report["decoded_terminals"]) == 24_576
    assert all(p["rms_relative_l2_per_row"] == [0] * p["rows"] for p in report["decoded_terminals"])
    assert report["terminal_numeric_pass"] is True
    assert report["decoded_residuals"] is report["residual_below_0_001"] is None
    assert report["comparison_pass"] is False
    residual = np.concatenate([phase.residual for phase in phases])
    with pytest.raises(ValueError, match="already consumed"):
        request.assess(terminals, residual_slots=residual)


def test_generated_clear_replay_exercises_both_comparison_criteria():
    request = comparison.generated_comparison()
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._checked_generated_candidate(staged, binding, skip)
    _, boxes = upstream._replay_candidate(staged, binding, candidate.wire, candidate, fourfold=True)
    residuals = upstream._residual_midpoints(tuple(box for _, box in boxes))
    terminals = upstream._q54_fourfold_terminals(candidate.tail_plan, residuals)
    report = request.assess(np.concatenate([x.ravel() for x in terminals]),
                            residual_slots=np.concatenate(residuals))
    assert report["terminal_numeric_pass"] is True
    assert report["residual_below_0_001"] is True
    assert report["comparison_pass"] is True  # CPU arithmetic, not encrypted execution.


@pytest.mark.parametrize("scaled_wrong", [None, "residual", "mlp"])
def test_delayed_result_assesses_semantic_units_and_returns_only_metrics(scaled_wrong, monkeypatch):
    monkeypatch.setattr(roles.DarwinRefreshMemory, "observe", lambda self, **kwargs: None)
    request = comparison._generated_delayed_comparison()
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._checked_generated_candidate(staged, binding, skip)
    _, boxes = upstream._replay_candidate(
        staged, binding, candidate.wire, candidate, fourfold=True, delayed_value=True,
    )
    residuals = upstream._residual_midpoints(tuple(box for _, box in boxes))
    terminals = upstream._q54_fourfold_terminals(candidate.tail_plan, residuals)
    for owned, actual in zip(request._delayed_clear, terminals, strict=True):
        np.testing.assert_array_equal(owned, actual)

    # The client already supplies semantic units for Q20 and MLP; RMS is unchanged.
    if scaled_wrong == "residual":
        residuals[2][:] *= 4
    elif scaled_wrong == "mlp":
        terminals[2][1] *= 4
    residuals[2][-1] = 1e-7
    terminals[2][1, -1] = 1e-7
    diagnostics = b"".join(
        pack("<diBBBB", 2.0**42, 20 + phase, 1, phase, terminal, level)
        for phase in range(3) for terminal, level in enumerate((44, 52))
    )
    with request._delayed_launch(request.fixture) as identity:
        result = roles._Q54DelayedResult(
            identity, b"".join(value.tobytes() for value in (*terminals, *residuals)) + diagnostics,
        )
    # Substituting the decoded output for clear would zero the padding diagnostics.
    with pytest.raises(TypeError, match="unexpected keyword argument 'clear_terminals'"):
        request._assess_delayed_result(result, clear_terminals=terminals)
    report = request._assess_delayed_result(result)
    assert report["comparison_pass"] is (scaled_wrong is None)
    assert report["residual_below_0_001"] is (scaled_wrong != "residual")
    assert report["terminal_numeric_pass"] is (scaled_wrong != "mlp")
    assert all(phase["rms_pass"] for phase in report["decoded_terminals"])
    assert [row["position"] for row in report["decoded_residuals"]] == list(observer.POSITIONS)
    noise = report["decode_noise_diagnostics"]["phases"][2]
    assert noise["mlp"]["log_error"] == 22
    assert noise["mlp"]["padding_columns_4_to_31_rms"] == pytest.approx(1e-7 / np.sqrt(128 * 28))
    assert noise["rms"]["padding_columns_4_to_31_rms"] == 0
    assert noise["mlp"]["estimated_injected_real_slot_rms"] == noise["rms"]["estimated_injected_real_slot_rms"] / 4
    with pytest.raises(ValueError, match="already consumed"):
        request._assess_delayed_result(result)
    with pytest.raises(ValueError, match="already consumed"):
        result._take_frame(identity)


def test_swapped_terminals_fail_and_malformed_reply_consumes_comparison():
    request = comparison.generated_comparison()
    _, _, reference = request._pending
    swapped = np.concatenate([phase[::-1].ravel() for phase in reference])
    assert request.assess(swapped)["terminal_numeric_pass"] is False

    request = comparison.generated_comparison()
    with pytest.raises(ValueError, match="decoded slots"):
        request.assess(swapped[:-1])
    with pytest.raises(ValueError, match="already consumed"):
        request.assess(swapped)


@pytest.mark.parametrize(("error", "passes"), [(0.000999999999, True), (0.001, False), (0.002, False)])
def test_residual_contract_is_strict_and_checks_the_final_absolute_row(error, passes):
    zero = np.zeros(upstream.SLOTS)
    phases = tuple(tail.FixedTailPhase(prefix, rows, zero, zero, zero) for prefix, rows in observer.PHASES)
    decoded = np.zeros((3, upstream.SLOTS), dtype="<f8")
    decoded[2, 0] = error
    rows, accepted = comparison._residual_metrics(decoded.ravel(), phases)
    assert [row["position"] for row in rows] == list(observer.POSITIONS)
    assert rows[-1]["l2_lower"] <= error <= rows[-1]["l2_upper"]
    assert rows[-1]["l2_upper"] > max(row["l2_upper"] for row in rows[:-1])
    assert accepted is passes


@pytest.mark.parametrize("fault", ["truncated", "wrong-endian", "nonfinite", "misframed"])
def test_decoded_slots_require_an_exact_finite_little_endian_frame(fault):
    shape = (3, 2, upstream.SLOTS)
    slots = np.zeros(24_576, dtype="<f8")
    if fault == "truncated":
        slots = slots[:-1]
    elif fault == "wrong-endian":
        slots = slots.astype(">f8")
    elif fault == "nonfinite":
        slots[-1] = float("nan")
    else:
        slots = slots.reshape(shape)
    with pytest.raises(ValueError, match="decoded slots"):
        comparison._decoded(slots, shape)


@pytest.mark.parametrize("fault", ["digest", "phase", "skip"])
def test_fixture_rejects_changed_source_phase_or_independent_skip(fault):
    staged, binding, skip = upstream._generated_composition_operands()
    if fault == "digest":
        binding = replace(binding, sha256="0" * 64)
    elif fault == "phase":
        binding = replace(binding, phases=tuple(reversed(binding.phases)))
    else:
        skip[5, 0] = 0
    with pytest.raises(ValueError, match={"digest": "operand digest", "phase": "phase binding", "skip": "skip differs"}[fault]):
        comparison.SixRowComparison(staged, binding, skip)
