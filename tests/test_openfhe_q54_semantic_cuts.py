from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_q54_coefficient_bounds as coefficient_bounds


@pytest.fixture(scope="module")
def combined():
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._candidate(
        staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
        refined=True, refined_rms=True,
    )
    return staged, binding, candidate


@pytest.fixture
def cuts(combined):
    candidate = combined[2]
    contexts, boxes = [], []
    for (rows, prefix), phase in zip(upstream.TWO_DECODE_SHAPES, candidate.phases, strict=True):
        contexts.extend((rows, prefix, head, 0.125) for head in range(2))
        center = np.frombuffer(phase[-1], dtype="<f8")
        boxes.append((SimpleNamespace(rows=rows, prefix=prefix), (center.copy(), center.copy())))
    return candidate, contexts, boxes


@pytest.mark.parametrize("fault", ["output", "skip", "upstream RMS", "tail RMS", "suffix", "phase order", "trailing"])
def test_combined_semantic_parts_must_match_wire(combined, fault):
    staged, binding, candidate = combined

    def changed(part):
        return part[:-1] + bytes([part[-1] ^ 1])

    if fault == "output":
        candidate = replace(candidate, output=changed(candidate.output))
    elif fault in ("skip", "upstream RMS"):
        phases = [list(phase) for phase in candidate.phases]
        index = -1 if fault == "skip" else 1
        phases[1][index] = changed(phases[1][index])
        candidate = replace(candidate, phases=phases)
    elif fault == "tail RMS":
        plan = candidate.tail_plan
        wire, quote = plan.rms[1]
        candidate = replace(candidate, tail_plan=replace(plan, rms=(plan.rms[0], (changed(wire), quote), plan.rms[2])))
    elif fault == "suffix":
        plan = candidate.tail_plan
        candidate = replace(candidate, tail_plan=replace(plan, suffix=changed(plan.suffix)))
    elif fault == "phase order":
        prefill, first, second = candidate.phases
        candidate = replace(candidate, phases=(prefill, second, first))
    else:
        candidate = replace(candidate, wire=candidate.wire + b"x")
    # Binding precedes ordinary and delayed clear replay.
    with pytest.raises(ValueError, match="combined Q54 semantic (wire|source)"):
        upstream._compare_delayed_value_clear(staged, binding, candidate, generated_limits=False)


@pytest.mark.parametrize("fault", ["missing context", "swapped heads", "swapped residuals", "missing residual"])
def test_semantic_cuts_require_strict_coverage(cuts, fault):
    candidate, contexts, boxes = cuts
    if fault == "missing context":
        contexts.pop()
    elif fault == "swapped heads":
        contexts[0], contexts[1] = contexts[1], contexts[0]
    elif fault == "swapped residuals":
        boxes[1], boxes[2] = boxes[2], boxes[1]
    else:
        boxes.pop()
    with pytest.raises(ValueError, match="cut order|zip"):
        upstream._check_refined_semantic_cuts(candidate, contexts, boxes)


@pytest.mark.parametrize("fault", ["nonfinite", "unordered", "short"])
def test_context_requires_a_finite_ordered_full_box(fault):
    lower = np.zeros(upstream.SLOTS)
    upper = lower.copy()
    if fault == "nonfinite":
        upper[-1] = np.inf
    elif fault == "unordered":
        lower[-1] = 1
    else:
        upper = upper[:-1]
    with pytest.raises(ValueError, match="invalid Q54 context semantic box"):
        upstream._semantic_cut_cap((lower, upper), "context")


def test_tail_rms_refuses_enclosure_when_midpoint_passes(cuts, monkeypatch):
    candidate, contexts, boxes = cuts
    calls = []
    monkeypatch.setattr(coefficient_bounds, "_check_delayed_fourfold_coefficients", lambda *a, **k: calls.append(k))
    upstream._check_refined_semantic_cuts(candidate, contexts, boxes)
    assert len(calls) == 1
    lo, hi = boxes[0][1]
    center = lo[0]
    lo[0], hi[0] = center - 4, center + 4
    assert lo[0] / 2 + hi[0] / 2 == center
    with pytest.raises(ValueError, match="RMS coordinate outside fixed domain"):
        upstream._check_refined_semantic_cuts(candidate, contexts, boxes)
    assert len(calls) == 1


@pytest.mark.parametrize(("fault", "refusal"), [
    ("rms padding", "normalized semantic padding"),
    ("gate padding", "gate semantic padding"),
    ("up padding", "up semantic padding"),
    ("gated padding", "gated semantic padding"),
    ("gate endpoint", "gate outside the fixed SiLU interval"),
])
def test_tail_cut_padding_and_gate_domain(cuts, monkeypatch, fault, refusal):
    replay = upstream._semantic_tail_program
    dense = upstream._dense_tiles
    times = upstream._times

    def with_pad(box):
        lo, hi = map(np.copy, box)
        lo[-1], hi[-1] = -3, 2
        return lo, hi

    def injected_replay(records, source, rows, *, affine_index=None):
        box = replay(records, source, rows, affine_index=affine_index)
        return with_pad(box) if affine_index is not None and fault == "rms padding" else box

    up_result = None

    def injected_dense(*args):
        nonlocal up_result
        gate, up = dense(*args)
        if fault == "gate endpoint":
            gate[0][0], gate[1][0] = -1.125, 1.125
        up_result = up
        return (with_pad(gate) if fault == "gate padding" else gate,
                with_pad(up) if fault == "up padding" else up)

    def injected_times(a, b):
        box = times(a, b)
        return with_pad(box) if b is up_result and fault == "gated padding" else box

    monkeypatch.setattr(upstream, "_semantic_tail_program", injected_replay)
    monkeypatch.setattr(upstream, "_dense_tiles", injected_dense)
    monkeypatch.setattr(upstream, "_times", injected_times)
    with pytest.raises(ValueError, match=refusal):
        upstream._check_refined_semantic_cuts(*cuts)


def test_silu_padding_is_allowed_and_masked_by_up(cuts, monkeypatch):
    calls = []
    monkeypatch.setattr(coefficient_bounds, "_check_delayed_fourfold_coefficients", lambda *a, **k: calls.append(k))
    upstream._check_refined_semantic_cuts(*cuts)
    replay = upstream._semantic_tail_program

    def injected_padding(records, source, rows, *, affine_index=None):
        box = replay(records, source, rows, affine_index=affine_index)
        if affine_index is None:
            box[0][-1], box[1][-1] = -1000, 1000
        return box

    monkeypatch.setattr(upstream, "_semantic_tail_program", injected_padding)
    upstream._check_refined_semantic_cuts(*cuts)
    assert calls[0] == calls[1]
    assert max(calls[1]["gated_caps"]) > 0


def test_generated_combined_checks_full_context_and_original_wires(combined, monkeypatch):
    staged, binding, candidate = combined
    replay = upstream._program
    coefficient_check = coefficient_bounds._check_delayed_fourfold_coefficients
    collected, calls, visits = [], [], []

    def context_with_other_diagonal_extremum(data, inputs, towers, terminal, **options):
        context, coordinate, denominators = replay(data, inputs, towers, terminal, **options)
        if options.get("value_schedule") is not None:
            # The O slice only consumes [:rows] on each lane's first diagonal.
            # Leave that slice unchanged and make the negative endpoint on
            # its last diagonal dominate the all-slot absolute maximum.
            lo, hi = map(np.copy, context)
            extreme = 8.0 + len(collected)
            lo[-1] = -extreme
            assert np.max(np.maximum(np.abs(lo), np.abs(hi))) == extreme
            collected.append(extreme)
            context = lo, hi
        return context, coordinate, denominators

    def checked(output, skips, suffix, **options):
        assert output is candidate.output and suffix is candidate.tail_plan.suffix
        assert all(skip is phase[-1] for skip, phase in zip(skips, candidate.phases, strict=True))
        assert options["context_caps"] == ((8.0, 9.0), (10.0, 11.0), (12.0, 13.0))
        assert all(len(options[key]) == 3 and min(options[key]) > 0 for key in ("normalized_caps", "gated_caps"))
        assert options["check_work"] is check_work
        calls.append(None)
        return coefficient_check(output, skips, suffix, **options)

    def check_work():
        visits.append(None)

    monkeypatch.setattr(upstream, "_program", context_with_other_diagonal_extremum)
    monkeypatch.setattr(coefficient_bounds, "_check_delayed_fourfold_coefficients", checked)
    report, terminals = upstream._compare_delayed_value_clear(
        staged, binding, candidate, generated_limits=False, check_work=check_work,
    )
    assert report["status"] == "deterministic-slack"
    assert len(terminals) == 3 and calls == [None] and len(visits) >= 3
    assert all("caps" not in key for key in report)
