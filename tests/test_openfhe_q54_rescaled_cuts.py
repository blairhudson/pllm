"""Generated-only CPU checks of the K4 ordered input RMS cuts."""

from collections import Counter
from dataclasses import replace
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_six_row_comparison as comparison


@pytest.fixture(scope="module")
def generated():
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._candidate(
        staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
        refined=True, refined_rms=True, rms_rescale=4,
    )
    return candidate, staged[1]


def _edit_record(candidate, phase, ssa, offset, payload):
    phases = list(candidate.phases)
    source, norm, *suffix = phases[phase]
    records = upstream._audit_packed_wire(norm, "K4 test")
    record = records[ssa - 1]
    end = offset + len(payload)
    assert end <= len(record)
    records[ssa - 1] = record[:offset] + payload + record[end:]
    phases[phase] = (source, norm[:2] + b"".join(records), *suffix)
    return replace(candidate, phases=phases)


def test_rescaled_owners_and_ordered_drops(generated):
    candidate, gamma = generated
    schedules = comparison._check_refined_packed_schedule(candidate, gamma, rms_rescale=4)
    assert len(schedules) == 3
    for (_, norm, *_), schedule in zip(candidate.phases, schedules, strict=True):
        _, _, levels, uses = comparison._packed_cuts(norm, (54,), comparison._RMS_STAGE_KEYS)
        assert uses[4] == [5, 5, 101]
        assert uses[6] == [7, 7]
        assert levels[7:34] == [53] * 27  # Eager; actual energy stays raw until SSA33's output drop.
        assert Counter(drop.edge for drop in schedule.drops) == {"output": 32, "left": 22, "right": 1}
        energy = schedule.drops[0]
        assert (energy.ssa, energy.edge, energy.owner_ssa) == (33, "output", 33)
        assert (energy.source_towers, energy.drop_input_towers, energy.target_towers) == (54, 54, 53)
        right, = (d for d in schedule.drops if d.edge == "right")
        assert (right.ssa, right.owner_ssa, right.operands, right.scalar_word) == (45, 36, (44, 36), 4398048608319)
        assert (right.source_towers, right.drop_input_towers, right.target_towers) == (52, 51, 50)
        left, output = schedule.drops[-2:]
        assert (left.ssa, left.edge, left.owner_ssa, left.operands, left.scalar_word) == (
            101, "left", 4, (4, 100), 4398112834714,
        )
        assert (left.source_towers, left.drop_input_towers, left.target_towers) == (54, 48, 47)
        assert (output.ssa, output.edge, output.owner_ssa, output.source_towers, output.target_towers) == (
            101, "output", 101, 47, 46,
        )
        assert (schedule.gamma_ssa, schedule.gamma_towers, schedule.gamma_degree, schedule.eager_gamma_towers) == (
            102, 46, 2, 45,
        )


@pytest.mark.parametrize("rescale", [True, 1.0, 4.0, np.int64(4), 0, 2, 8])
def test_rescale_requires_supported_builtin_int(rescale):
    with pytest.raises(ValueError, match="unsupported Q54 RMS rescale"):
        comparison._check_refined_packed_schedule(None, None, rms_rescale=rescale)


def test_rescaled_manifest_cannot_use_default_checker(generated):
    with pytest.raises(ValueError, match="requires combined PRE64"):
        comparison._check_refined_packed_schedule(*generated)


def test_default_k1_keeps_its_ordered_cuts():
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._candidate(
        staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
        refined=True, refined_rms=True,
    )
    schedules = comparison._check_refined_packed_schedule(candidate, staged[1])
    assert len(schedules) == 3
    for schedule in schedules:
        assert len(schedule.drops) == 55
        assert [(d.ssa, d.edge, d.owner_ssa) for d in schedule.drops[-2:]] == [
            (100, "left", 6), (100, "output", 100),
        ]
        assert (schedule.gamma_ssa, schedule.gamma_towers, schedule.gamma_degree) == (101, 46, 2)


def test_rescaled_checker_rejects_k1_manifest(generated):
    candidate, gamma = generated
    candidate = replace(candidate, wire=upstream._REFINED_RMS_CLEAR)
    with pytest.raises(ValueError, match="requires combined PRE64"):
        comparison._check_refined_packed_schedule(candidate, gamma, rms_rescale=4)


@pytest.mark.parametrize(("ssa", "operands", "reason"), [
    (7, (1, 4, 4), "square operands"),
    (33, (0, 32, 31), "energy reduction operands"),
    (45, (0, 36, 44), "owner cut"),
    (101, (1, 6, 100), "owner cut"),
    (102, (3, 100, 0), "energy or gamma cut"),
])
def test_rescaled_refuses_cut_operand_mutations(generated, ssa, operands, reason):
    candidate, gamma = generated
    mutated = _edit_record(candidate, 0, ssa, 0, pack("<3H", *operands))
    with pytest.raises(ValueError, match=reason):
        comparison._check_refined_packed_schedule(mutated, gamma, rms_rescale=4)


@pytest.mark.parametrize(("phase", "ssa"), [(0, 34), (1, 35), (2, 98)])
def test_rescaled_refuses_non_gamma_payload_mutations(generated, phase, ssa):
    candidate, gamma = generated
    record = upstream._audit_packed_wire(candidate.phases[phase][1], "K4 original")[ssa - 1]
    mutated = _edit_record(candidate, phase, ssa, 6, bytes([record[6] ^ 1]))
    with pytest.raises(ValueError, match="RMS program payload binding differs"):
        comparison._check_refined_packed_schedule(mutated, gamma, rms_rescale=4)


def test_rescaled_refuses_gamma_payload_mutation(generated):
    candidate, gamma = generated
    mutated = _edit_record(candidate, 1, 102, 6, pack("<d", 0.0))
    with pytest.raises(ValueError, match="RMS gamma payload differs"):
        comparison._check_refined_packed_schedule(mutated, gamma, rms_rescale=4)


def test_rescaled_refuses_serialized_phase_metadata_mutation(generated):
    candidate, gamma = generated
    wire = memoryview(candidate.wire)
    offset = len(upstream._RESCALED_RMS_CLEAR) + 8 + 32
    mutated = replace(candidate, wire=b"".join((wire[:offset], pack("<H", 1), wire[offset + 2:])))
    with pytest.raises(ValueError, match="phase binding differs"):
        comparison._check_refined_packed_schedule(mutated, gamma, rms_rescale=4)


def test_rescaled_refuses_wrong_decode_attention_even_when_serialized(generated):
    candidate, gamma = generated
    phases = list(candidate.phases)
    source, norm, table, attention, skip = phases[1]
    wrong_attention = phases[2][3]
    assert attention != wrong_attention and len(attention) == len(wrong_attention)
    phases[1] = (source, norm, table, wrong_attention, skip)
    offset = candidate.wire.index(attention)
    wire = memoryview(candidate.wire)
    mutated = replace(candidate, phases=phases,
                      wire=b"".join((wire[:offset], wrong_attention, wire[offset + len(attention):])))
    with pytest.raises(ValueError, match="attention phase binding differs"):
        comparison._check_refined_packed_schedule(mutated, gamma, rms_rescale=4)


def test_rescaled_drop_pin_rejects_event_reordering(generated, monkeypatch):
    derive = comparison._input_rms_schedule

    def reordered(*args, **kwargs):
        schedule = derive(*args, **kwargs)
        first, second, *suffix = schedule.drops
        return replace(schedule, drops=(second, first, *suffix))

    monkeypatch.setattr(comparison, "_input_rms_schedule", reordered)
    with pytest.raises(ValueError, match="RMS public drop binding differs"):
        comparison._check_refined_packed_schedule(*generated, rms_rescale=4)
