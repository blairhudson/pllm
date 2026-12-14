from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail as tail
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_six_row_comparison as comparison


def _bind(staged, binding):
    return staged, replace(binding, sha256=upstream.descriptor_operand_digest(staged)), staged[0][:, :128].copy()


def test_delayed_clear_checks_every_slot_with_all_four_generated_caps_exceeded():
    staged, binding, _ = upstream._generated_composition_operands()
    embeddings = staged[0].copy()
    embeddings[0, 0] = np.copysign(np.float32(17 / 1024), embeddings[0, 0])
    output = staged[3] * 2
    gate, up, down = staged[5]
    up, down = up * 2, down * 2
    staged = (embeddings, *staged[1:3], output, staged[4], (gate, up, down), *staged[6:])
    for values, exponent, cap, label in (
        (output, 2, 2**-12, "O"), (embeddings[:, :128], 2, 1 / 16, "skip"),
        (up, 2, 1 / 8, "up"), (down, 1, 1 / 16, "folded down"),
    ):
        scaled = np.ldexp(values, exponent)
        assert np.abs(scaled).max() > cap
        with pytest.raises(ValueError, match="coefficient outside profile"):
            if label == "folded down":
                tail._coefficient_limit(scaled, cap, label)
            else:
                tail._q54_fourfold(values, cap, label)

    report = comparison.compare_delayed_clear(*_bind(staged, binding))
    assert set(report) == {
        "status", "checked_residual_rows", "residual_l2_upper_max", "checked_terminal_slots",
        "rms_row_relative_l2_max", "mlp_all_slot_abs_error_max",
    }
    assert report["status"] == "delayed-clear-pass"
    assert report["checked_residual_rows"] == 6
    assert Fraction(report["residual_l2_upper_max"]) < Fraction("0.001")
    assert report["checked_terminal_slots"] == 24_576
    assert report["rms_row_relative_l2_max"] <= 1e-7
    assert report["mlp_all_slot_abs_error_max"] <= 5e-5


@pytest.mark.parametrize(("fault", "refusal"), [
    ("o", "Q54 O coefficient outside profile"),
    ("folded-down", "Q54 tail dense coefficient outside profile"),
    ("qkv-bias", "Q54 QKV bias coefficient outside profile"),
    ("input-energy", "input-energy-refusal"),
])
def test_trained_delayed_clear_keeps_hard_refusals(fault, refusal):
    staged, binding, _ = upstream._generated_composition_operands()
    staged = list(staged)
    if fault == "o":
        staged[3][0, 0] = 2.001
    elif fault == "folded-down":
        staged[5][2][0, 0] = 1.001
    elif fault == "qkv-bias":
        staged[2][2][1][0] = 1024
    else:
        staged[0][:] /= 2
    with pytest.raises(ValueError, match=refusal):
        comparison.compare_delayed_clear(*_bind(tuple(staged), binding))


@pytest.mark.parametrize("refined", [False, True])
def test_trained_delayed_clear_still_requires_the_exact_phase_program(monkeypatch, refined):
    name = "_REFINED_PROGRAMS" if refined else "_DELAYED_VALUE_PROGRAMS"
    pins = getattr(upstream, name)
    monkeypatch.setattr(upstream, name, (pins[1], pins[0], pins[2]))
    with pytest.raises(ValueError, match="phase program pin differs"):
        comparison.compare_delayed_clear(*upstream._generated_composition_operands(), refined=refined)


@pytest.mark.parametrize("refined_rms", [False, True])
def test_refined_attention_checks_ranges_and_charges_delayed_coowners(refined_rms):
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._candidate(staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
                                    refined=True, refined_rms=refined_rms)
    if refined_rms:
        assert candidate.wire.startswith(upstream._REFINED_RMS_CLEAR)
        for phase in candidate.quotes:
            rms = phase["input_norm"]
            assert (rms["operations"], rms["live_towers"], rms["output_towers"]) == (101, 505, 45)
    with pytest.raises(ValueError, match="trained-style clear replay"):
        upstream._fourfold_clear(staged, binding, candidate, delayed_value=True)
    replay, _ = upstream._replay_candidate(staged, binding, candidate.wire, candidate, fourfold=True,
                                           delayed_value=True, generated_limits=False)
    assert replay["status"] == "deterministic-slack"
    for phase in replay["phases"]:
        for head in phase["heads"]:
            assert len(head["denominators"]) == 3
            assert all(0 < lo <= hi for lo, hi in head["denominators"])
        quotes = phase["delayed_value_logical_attention"]
        assert len(quotes) == 2
        assert all(q["operations"] == 143 and q["operation_cap"] == 144 for q in quotes)
        assert max(q["live_towers"] for q in quotes) == 313
    # An out-of-domain centered score must refuse before the first reciprocal.
    rows, prefix = upstream.TWO_DECODE_SHAPES[0]
    mask = np.tile(upstream._layout(rows, prefix)[1].ravel(), upstream.SLOTS // upstream.STRIDE)
    q = np.zeros(upstream.SLOTS)
    q[np.flatnonzero(mask)[-1]] = 100
    one = upstream._point(np.ones(upstream.SLOTS))
    result, centered, denominators = upstream._program(
        candidate.phases[0][3], (upstream._point(q), one, one),
        (upstream.SCORE_TOWERS, upstream.SCORE_TOWERS, upstream.VALUE_TOWERS), upstream.CONTEXT_TOWERS,
        rows=rows, prefix=prefix,
    )
    assert result is None and centered[1] * 16 > 13 and not denominators


def test_refined_input_rms_retains_original_domain_and_mask():
    gamma = np.linspace(-1, 1, upstream.HIDDEN)
    plan = upstream.normalization_plan(
        gamma, upstream.EPSILON, 3, input_towers=upstream.Q, rotation_keys=upstream.ROTATION_KEYS,
        early_reductions=True, inverse_root=upstream._refined_input_inverse,
    )

    def evaluate(energies):
        scale = np.sqrt(np.array(energies) / upstream.INPUT_GAIN**2 - upstream.EPSILON)
        rows = np.broadcast_to(scale[:, None], (3, upstream.HIDDEN))
        result, coordinate, _ = upstream._program(
            plan, (upstream._point(upstream.pack_rows(rows)),), (upstream.Q,), upstream.RMS_TOWERS, rows=3,
        )
        return rows, result, coordinate

    rows, result, _ = evaluate([0.500001, 1.25, 1.999999])
    expected = upstream.pack_rows(rows * gamma / np.sqrt(rows**2 + upstream.EPSILON))
    for endpoint in result:
        np.testing.assert_allclose(endpoint, expected, rtol=1e-11, atol=0)
    for energy in (0.499999, 2.000001):
        _, result, coordinate = evaluate([1.25, 1.25, energy])
        assert result is None and max(map(abs, coordinate)) > 1


@pytest.mark.parametrize(("fault", "refusal"), [
    ("interval", "interval checks differ"),
    ("box", "changed semantic residual boxes"),
    ("terminal", "changed clear terminals or padding"),
])
def test_delayed_comparison_rejects_parity_drift_even_within_numeric_tolerances(monkeypatch, fault, refusal):
    def clear(*args, delayed_value=False, **kwargs):
        interval = (0.0, 0.0)
        residual = np.zeros(upstream.SLOTS, dtype=np.float64)
        terminal = np.zeros((2, upstream.SLOTS), dtype=np.float64)
        if delayed_value:
            if fault == "interval":
                interval = (0.0, 1e-15)
            elif fault == "box":
                residual[0] = -0.0
            else:
                terminal[0, 0] = -0.0
        replay = {"scaled_energy": [], "phases": [{"rms_coordinate": interval, "heads": []}]}
        return replay, ((None, (residual, residual)),) * 3, (terminal,) * 3

    monkeypatch.setattr(upstream, "_fourfold_clear", clear)
    with pytest.raises(ValueError, match=refusal):
        upstream._compare_delayed_value_clear(None, None, None)


@pytest.mark.parametrize(("value", "exponent"), [
    (float("inf"), 2),
    (np.finfo(np.float64).max, 2),
    (np.finfo(np.float64).smallest_subnormal, -2),
])
def test_gain_reversal_refuses_nonfinite_or_inexact_scaling(value, exponent):
    with pytest.raises(ValueError, match="inexact Q54 gain scaling"):
        tail._q54_exact_ldexp(np.array([value]), exponent, "gain")
