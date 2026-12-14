"""Generated descriptor inputs for the explicit Q54 K4 delayed clear screen."""

from dataclasses import replace
from fractions import Fraction
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_q54_coefficient_bounds as coefficient_bounds
from examples.benchmarks import openfhe_six_row_comparison as comparison
from examples.benchmarks import openfhe_six_row_observer as observer


_K4 = dict(refined=True, refined_rms=True, rms_rescale=4)


@pytest.fixture(scope="module")
def operands():
    staged = observer._generated_operands(upstream, np, 643)
    binding = source.FixedTailSource(observer.TOKENS, observer.POSITIONS, observer.PHASES,
                                    source.descriptor_operand_digest(staged))
    return staged, binding, staged[0][:, :upstream.WIDTH].copy()


@pytest.fixture(scope="module")
def descriptor(operands):
    return upstream._candidate(*operands, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
                               descriptor_k4=True, **_K4)


def _replace_wire(candidate, offset, size, payload):
    wire = memoryview(candidate.wire)
    return replace(candidate, wire=b"".join((wire[:offset], payload, wire[offset + size:])))


def _replace_phase(candidate, ordinal, index, payload):
    phases = list(candidate.phases)
    parts = list(phases[ordinal])
    old = parts[index]
    parts[index] = payload
    phases[ordinal] = tuple(parts)
    cursor = len(upstream._RESCALED_RMS_DESCRIPTOR_CLEAR) + 8 + 32
    for phase, ((rows, prefix), packed) in enumerate(zip(upstream.TWO_DECODE_SHAPES, candidate.phases, strict=True)):
        cursor += len(upstream._phase_metadata(phase, rows, prefix))
        if phase == ordinal:
            break
        cursor += sum(map(len, packed[1:]))
    cursor += sum(map(len, packed[1:index]))
    return replace(_replace_wire(candidate, cursor, len(old), payload), phases=phases)


def test_seed_643_runs_descriptor_k4_and_real_semantic_gates(operands, monkeypatch):
    staged, binding, _ = operands
    assert binding.sha256 != upstream._GENERATED_OPERAND
    assert np.array_equal(staged[3], upstream.generated_control()[0][3])
    assert np.ldexp(np.abs(staged[3]).max(), 2) > 2**-12
    bind_wire = upstream._bind_refined_semantic_wire
    check_cuts = upstream._check_refined_semantic_cuts
    check_coefficients = coefficient_bounds._check_delayed_fourfold_coefficients
    check_terminals = upstream._check_q54_clear_terminals
    dense_metrics = upstream._terminal_metrics
    seen = []

    def bind(*args, manifest):
        assert manifest == upstream._RESCALED_RMS_DESCRIPTOR_CLEAR
        bind_wire(*args, manifest=manifest)
        seen.append("wire")

    def parity(*args):
        check_terminals(*args)
        seen.append("parity")

    def cuts(candidate, contexts, boxes, **options):
        assert candidate.wire.startswith(upstream._RESCALED_RMS_DESCRIPTOR_CLEAR)
        assert len(contexts) == 6 and len(boxes) == 3
        assert all(cap > 0 for _, _, _, cap in contexts)
        check_cuts(candidate, contexts, boxes, **options)
        seen.append("cuts")

    def coefficients(output, skips, suffix, **options):
        assert all(len(seq) == 3 for seq in (skips, options["context_caps"],
                                             options["normalized_caps"], options["gated_caps"]))
        assert min(options["normalized_caps"]) > 0 and min(options["gated_caps"]) > 0
        check_coefficients(output, skips, suffix, **options)
        seen.append("coefficients")

    def metrics(actual, expected, rows):
        result = dense_metrics(actual, expected, rows)
        assert result["max_abs_inactive_by_terminal"] == [0.0, 0.0]
        seen.append(rows)
        return result

    monkeypatch.setattr(upstream, "_bind_refined_semantic_wire", bind)
    monkeypatch.setattr(upstream, "_check_refined_semantic_cuts", cuts)
    monkeypatch.setattr(coefficient_bounds, "_check_delayed_fourfold_coefficients", coefficients)
    monkeypatch.setattr(upstream, "_check_q54_clear_terminals", parity)
    monkeypatch.setattr(upstream, "_terminal_metrics", metrics)
    report = comparison.compare_delayed_clear(*operands, **_K4)
    assert seen == ["wire", "wire", "parity", "coefficients", "cuts", 4, 1, 1]
    assert observer._delayed_report(report, semantic=True)["status"] == "delayed-clear-pass"
    print("seed 643 K4 maxima:", float(Fraction(report["residual_l2_upper_max"])),
          report["rms_row_relative_l2_max"], report["mlp_all_slot_abs_error_max"])


@pytest.mark.parametrize("factor", [True, False, 1.0, 4.0, np.int64(4), None, 0, 2, 8])
def test_public_rescale_factor_requires_supported_builtin_int(factor):
    with pytest.raises(ValueError, match="unsupported Q54 RMS rescale"):
        comparison.compare_delayed_clear(None, None, None, refined=True, refined_rms=True, rms_rescale=factor)


@pytest.mark.parametrize(("refined", "refined_rms"), [(False, False), (False, True), (True, False)])
def test_public_k4_requires_both_refined_flags(refined, refined_rms):
    with pytest.raises(ValueError, match="requires combined refined PRE64"):
        comparison.compare_delayed_clear(None, None, None, refined=refined, refined_rms=refined_rms, rms_rescale=4)


def test_descriptor_and_generated_profiles_cannot_swap(operands, descriptor):
    staged, binding, _ = operands
    as_generated = _replace_wire(descriptor, 0, len(upstream._RESCALED_RMS_DESCRIPTOR_CLEAR),
                                 upstream._RESCALED_RMS_CLEAR)
    for candidate, options in (
        (descriptor, {}), (descriptor, {"rms_rescale": 4}), (as_generated, {"rms_rescale": 4, "descriptor_k4": True}),
    ):
        with pytest.raises(ValueError, match="requires combined PRE64"):
            comparison._check_refined_packed_schedule(candidate, staged[1], **options)
    with pytest.raises(ValueError, match="requires the explicit descriptor clear profile"):
        upstream._fourfold_clear(staged, binding, descriptor, generated_limits=False)
    with pytest.raises(ValueError, match="requires the explicit descriptor clear profile"):
        upstream._fourfold_clear(staged, binding, descriptor, descriptor_k4=True)
    with pytest.raises(ValueError, match="requires the explicit descriptor clear profile"):
        upstream._fourfold_clear(staged, binding, as_generated, generated_limits=False, descriptor_k4=True)
    with pytest.raises(ValueError, match="pinned provider/client fixture"):
        upstream._split_generated_candidate(descriptor)


def test_public_k4_rejects_a_reserialized_k1_program(operands, descriptor, monkeypatch):
    staged, _, _ = operands
    rows, _ = upstream.TWO_DECODE_SHAPES[1]
    k1 = upstream.normalization_plan(
        staged[1], upstream.EPSILON, rows, input_towers=upstream.Q, rotation_keys=upstream.ROTATION_KEYS,
        early_reductions=True, inverse_root=upstream._refined_input_inverse,
    )
    changed = _replace_phase(descriptor, 1, 1, k1)
    monkeypatch.setattr(upstream, "_candidate", lambda *args, **options: changed)
    with pytest.raises(ValueError, match="rescaled Q54 RMS owner cut differs"):
        comparison.compare_delayed_clear(*operands, **_K4)


@pytest.mark.parametrize("phase", range(3))
@pytest.mark.parametrize(("ssa", "refusal"), [(35, "RMS program payload binding"), (102, "RMS gamma payload")])
def test_descriptor_k4_checks_program_and_gamma_for_every_phase(operands, descriptor, phase, ssa, refusal):
    norm = descriptor.phases[phase][1]
    records = upstream._audit_packed_wire(norm, "K4 mutation")
    record = records[ssa - 1]
    records[ssa - 1] = record[:6] + bytes([record[6] ^ 1]) + record[7:]
    changed = _replace_phase(descriptor, phase, 1, norm[:2] + b"".join(records))
    with pytest.raises(ValueError, match=refusal):
        comparison._check_refined_packed_schedule(changed, operands[0][1], rms_rescale=4, descriptor_k4=True)


def test_descriptor_k4_rejects_wrong_decode_attention(operands, descriptor):
    changed = _replace_phase(descriptor, 1, 3, descriptor.phases[2][3])
    with pytest.raises(ValueError, match="attention phase binding differs"):
        comparison._check_refined_packed_schedule(changed, operands[0][1], rms_rescale=4, descriptor_k4=True)


def test_descriptor_k4_checks_public_drop_pin(operands, descriptor, monkeypatch):
    derive = comparison._input_rms_schedule

    def reordered(*args, **options):
        schedule = derive(*args, **options)
        return replace(schedule, drops=tuple(reversed(schedule.drops)))

    monkeypatch.setattr(comparison, "_input_rms_schedule", reordered)
    with pytest.raises(ValueError, match="RMS public drop binding differs"):
        comparison._check_refined_packed_schedule(descriptor, operands[0][1], rms_rescale=4, descriptor_k4=True)


def test_public_k4_requires_the_descriptor_digest_and_independent_skip(operands):
    staged, binding, skip = operands
    with pytest.raises(ValueError, match="fixed-tail descriptor operand digest differs"):
        comparison.compare_delayed_clear(staged, replace(binding, sha256="0" * 64), skip, **_K4)
    changed = skip.copy()
    changed[0, 0] *= -1
    with pytest.raises(ValueError, match="independent skip differs"):
        comparison.compare_delayed_clear(staged, binding, changed, **_K4)


@pytest.mark.parametrize(("fault", "refusal"), [
    ("source", "semantic source or skip"),
    ("skip", "semantic source or skip"),
    ("binding", "bound PRE64 candidate"),
    ("output", "semantic wire parts"),
    ("tail", "bound PRE64 candidate"),
    ("trailing", "bound PRE64 candidate"),
])
def test_descriptor_k4_rejects_binding_mutations_before_replay(operands, descriptor, monkeypatch, fault, refusal):
    staged, binding, _ = operands
    if fault == "source":
        packed, *parts = descriptor.phases[0]
        changed = packed.copy()
        changed[0] *= -1
        candidate = replace(descriptor, phases=[(changed, *parts), *descriptor.phases[1:]])
    elif fault == "skip":
        wire = descriptor.phases[1][-1]
        candidate = _replace_phase(descriptor, 1, 4, pack("<d", 0.0) + wire[8:])
    elif fault == "binding":
        offset = len(upstream._RESCALED_RMS_DESCRIPTOR_CLEAR) + 8
        candidate = _replace_wire(descriptor, offset, 32, bytes(32))
    elif fault == "output":
        candidate = replace(descriptor, output=pack("<d", 9.0) + descriptor.output[8:])
    elif fault == "tail":
        tail = descriptor.tail_plan
        candidate = replace(descriptor, tail_plan=replace(tail, suffix=tail.suffix[:-1]))
    else:
        candidate = replace(descriptor, wire=descriptor.wire + b"x")
    monkeypatch.setattr(upstream, "_energy", lambda *args: pytest.fail("replayed an unbound candidate"))
    with pytest.raises(ValueError, match=refusal):
        upstream._compare_delayed_value_clear(staged, binding, candidate, generated_limits=False, descriptor_k4=True)


def test_public_k4_refuses_unsafe_replay_derived_context_cap(operands, monkeypatch):
    cut_cap = upstream._semantic_cut_cap

    def enlarged(box, label, *, rows=None):
        bound = cut_cap(box, label, rows=rows)
        return 2.0**1000 if label == "context" else bound

    monkeypatch.setattr(upstream, "_semantic_cut_cap", enlarged)
    with pytest.raises(ValueError, match="Q54 O head 0 input ideal centered headroom exhausted"):
        comparison.compare_delayed_clear(*operands, **_K4)
