import re
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail as tail
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_six_row_comparison as comparison


@pytest.fixture(scope="module")
def combined_candidate():
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._candidate(staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
                                    refined=True, refined_rms=True)
    return candidate, staged[1]


def test_combined_schedule_checks_all_phases(combined_candidate):
    candidate, gamma = combined_candidate
    visits = []
    schedules = comparison._check_refined_packed_schedule(candidate, gamma, check_work=lambda: visits.append(None))
    assert len(visits) == 3
    assert len(schedules) == 3
    public = parameters.public_profile()
    for schedule in schedules:
        assert Counter(drop.edge for drop in schedule.drops) == {"output": 32, "left": 22, "right": 1}
        assert (schedule.gamma_ssa, schedule.gamma_towers, schedule.gamma_degree, schedule.eager_gamma_towers) == (
            101, 46, 2, 45,
        )
        assert schedule.drops[0] == comparison._RmsDrop(
            33, "output", 33, (31, 32), 54, 54, 53, 0, public.product_drift(54),
        )
        right, = (drop for drop in schedule.drops if drop.edge == "right")
        word = public.scalar(52, 50)
        assert right == comparison._RmsDrop(
            45, "right", 36, (44, 36), 52, 51, 50, word, public.alignment_drift(52, 50, word),
        )
        word = public.scalar(54, 47)
        assert schedule.drops[-2:] == (
            comparison._RmsDrop(100, "left", 6, (6, 99), 54, 48, 47, word, public.alignment_drift(54, 47, word)),
            comparison._RmsDrop(100, "output", 100, (6, 99), 47, 47, 46, 0, public.product_drift(47)),
        )
        assert all(abs(drop.nominal_drift) <= Fraction(1, parameters.DRIFT_DENOMINATOR)
                   for drop in schedule.drops)
    assert comparison.compare_delayed_clear(
        *upstream._generated_composition_operands(), refined=True, refined_rms=True,
    )["status"] == "delayed-clear-pass"


def test_legacy_rms_schedule_matches_native_rounding_sites():
    candidate = upstream._candidate(*upstream._generated_composition_operands(),
                                    tail_profile=upstream.TailProfile.CONTINUATION_PRE64)
    path = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/q54_rms_rounding.h"
    table = re.search(r"std::array<Site, (\d+)> sites\{\{(.*?)\}\};", path.read_text(), re.S)
    assert table is not None
    rows = re.findall(r"\{\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*\}", table[2])
    native = [
        (ssa, left, right, "left" if scalar else "output", left if scalar else ssa,
         src, dst + 1, dst, scalar)
        for ssa, left, right, src, dst, scalar in (map(int, row) for row in rows)
    ]
    assert len(native) == int(table[1])
    public = parameters.public_profile()
    for _, norm, _, _, _ in candidate.phases:
        nodes, _, levels, uses = comparison._packed_cuts(norm, (upstream.Q,), comparison._RMS_STAGE_KEYS)
        schedule = comparison._input_rms_schedule(nodes, levels, uses, public)
        assert [
            (drop.ssa, *drop.operands, drop.edge, drop.owner_ssa,
             drop.source_towers, drop.drop_input_towers, drop.target_towers, drop.scalar_word)
            for drop in schedule.drops
        ] == native


def _mutate_packed_phase(candidate, phase, program_index, ssa, header):
    parts = list(candidate.phases[phase])
    data = parts[program_index]
    records = upstream._audit_packed_wire(data, "test")
    inputs = ((upstream.Q,) if program_index == 1
              else (upstream.SCORE_TOWERS, upstream.SCORE_TOWERS, upstream.VALUE_TOWERS))
    index = ssa - len(inputs)
    record = records[index]
    records[index] = (pack("<HHH", *header) + record[6:] if header is not None
                      else record[:-8] + pack("<d", 1.0))
    parts[program_index] = mutated = data[:2] + b"".join(records)
    # Generic eager admission accepts the change: exercise the structural
    # check directly, before a phase digest can hide its diagnostic.
    quote = candidate.quotes[phase]["input_norm" if program_index == 1 else "attention"]
    upstream._packed_admission(mutated, "test", inputs, quote["output_towers"],
                               operation_cap=quote["operation_cap"], tower_cap=quote["live_tower_cap"],
                               retained_values=0 if program_index == 1 else 2)
    return tuple(parts)


@pytest.mark.parametrize(("phase", "program_index", "ssa", "header", "refusal"), [
    (0, 1, 7, (1, 5, 6), "RMS square operands"),
    (0, 1, 43, (0, 35, 40), "RMS drop schedule differs across phases"),
    (1, 1, 43, (1, 35, 38), "RMS drop schedule differs across phases"),
    (2, 1, 45, (0, 36, 44), "RMS drop schedule differs across phases"),
    (1, 1, 100, (1, 99, 6), "RMS energy or gamma cut"),
    (2, 1, 101, None, "RMS gamma payload"),
    (0, 3, 15, (5, 14, 512), "score rotation"),
    (1, 3, 103, (1, 102, 101), "weight fork levels"),
    (2, 3, 129, (1, 2, 103), "W\\*V operands"),
    (2, 3, 135, (5, 134, 32), "value rotation"),
    (0, 3, 135, (5, 134, 2048), "rotation outside stage keys"),
    (1, 3, 137, (0, 136, 135), "window owner escapes"),
    (2, 3, 144, None, "value scalar or terminal cut"),
])
def test_combined_schedule_rejects_native_cut_drift(combined_candidate, phase, program_index, ssa, header, refusal):
    candidate, gamma = combined_candidate
    phases = list(candidate.phases)
    phases[phase] = _mutate_packed_phase(candidate, phase, program_index, ssa, header)
    with pytest.raises(ValueError, match=refusal):
        comparison._check_refined_packed_schedule(replace(candidate, phases=phases), gamma)


def test_combined_schedule_rejects_uniform_high_right_swap(combined_candidate):
    candidate, gamma = combined_candidate
    phases = tuple(_mutate_packed_phase(candidate, phase, 1, 45, (0, 36, 44))
                   for phase in range(len(candidate.phases)))
    with pytest.raises(ValueError, match="RMS public drop binding differs"):
        comparison._check_refined_packed_schedule(replace(candidate, phases=phases), gamma)


def test_combined_schedule_rejects_in_band_wrong_alignment_word(combined_candidate, monkeypatch):
    candidate, gamma = combined_candidate
    public = parameters.public_profile()
    scalar = parameters.PublicProfile.scalar

    def wrong_scalar(self, source, target):
        return scalar(self, source, target) + ((source, target) == (52, 50))

    monkeypatch.setattr(parameters.PublicProfile, "scalar", wrong_scalar)
    # A one-word error can pass the tolerance and agree across all phases.
    assert abs(public.alignment_drift(52, 50, public.scalar(52, 50))) <= Fraction(1, parameters.DRIFT_DENOMINATOR)
    with pytest.raises(ValueError, match="RMS public drop binding differs"):
        comparison._check_refined_packed_schedule(candidate, gamma)


@pytest.mark.parametrize(("bit", "refusal"), [
    (0, "RMS public drop binding differs"),
    (52, "public scale gain drift exceeds"),
])
def test_combined_schedule_rejects_wrong_nominal_scale(combined_candidate, monkeypatch, bit, refusal):
    candidate, gamma = combined_candidate
    public = parameters.public_profile()
    words = list(public.scale_bits)
    words[parameters.TOP - 53] ^= 1 << bit
    faulty = public._replace(scale_bits=tuple(words))
    # Inject after reconstruction to exercise the per-drop checks and binding.
    monkeypatch.setattr(comparison, "public_profile", lambda: faulty)
    with pytest.raises(ValueError, match=refusal):
        comparison._check_refined_packed_schedule(candidate, gamma)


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
