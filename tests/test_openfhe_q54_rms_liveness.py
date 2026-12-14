"""Generated-only delayed RMS owner and alignment-clone accounting."""

from struct import pack, unpack_from

import pytest

from examples.benchmarks import openfhe_q54_execution_error_energy as energy


U = energy.U


@pytest.fixture(scope="module")
def refined():
    return U._candidate(*U._generated_composition_operands(), tail_profile=U.TailProfile.CONTINUATION_PRE64,
                        refined=True, refined_rms=True)


@pytest.fixture(scope="module")
def refined_k4():
    return U._candidate(*U._generated_composition_operands(), tail_profile=U.TailProfile.CONTINUATION_PRE64,
                        refined=True, refined_rms=True, rms_rescale=4)


def _check_liveness(ledger, *, peak_ssa, pre_gamma, scale_ssa):
    public = energy.parameters.public_profile()
    assert (ledger.energy_peak, ledger.post_peak, ledger.pre_peak, ledger.clone_peak) == (216, 505, 505, 556)
    assert (ledger.value_peak, ledger.clone_value_peak) == (10, 11)
    assert [step.ssa for step in ledger.steps if step.clone_towers == 556] == [peak_ssa]
    assert ledger.steps[peak_ssa].alignment.source_towers == 51
    for step, owner in zip(ledger.steps, ledger.owners, strict=True):
        held = tuple(o for o in ledger.owners if o.ssa < step.ssa <= o.last)
        assert step.held == tuple(o.ssa for o in held)
        assert set(step.operands) <= set(step.held)
        towers = sum(o.after.towers for o in held)
        assert step.post_towers == towers + owner.after.towers
        assert step.pre_towers == towers + owner.before.towers

    right = ledger.steps[45]
    assert right.operands == (44, 36)
    assert right.alignment == energy.AlignmentClone("right", 36, 52, 50)
    assert (right.post_towers, right.pre_towers, right.clone_towers) == (359, 359, 411)
    for source, expected in ((4, (5, 5, pre_gamma) if scale_ssa == 4 else (5, 5)),
                             (6, (7, 7, pre_gamma) if scale_ssa == 6 else (7, 7))):
        reads = tuple(step.ssa for step in ledger.steps for operand in step.operands if operand == source)
        assert reads == expected
        assert ledger.owners[source].last == expected[-1]

    a54 = public.scale(54)
    raw = energy.Level(54, 2, a54**2, public.big(54))
    assert all(owner.before == owner.after == raw for owner in ledger.owners[7:33])
    assert ledger.owners[33].before == raw
    assert (ledger.owners[33].after.towers, ledger.owners[33].after.degree) == (53, 1)

    pre = ledger.steps[pre_gamma]
    assert pre.operands == pre.held == (scale_ssa, pre_gamma - 1)
    assert pre.alignment == energy.AlignmentClone("left", scale_ssa, 54, 47)
    assert (pre.post_towers, pre.pre_towers, pre.clone_towers, pre.values, pre.clone_values) == (147, 148, 202, 3, 4)
    a46 = public.scale(46)
    assert ledger.owners[pre_gamma].after == energy.Level(46, 1, a46, a46)
    step, gamma = ledger.steps[-1], ledger.owners[-1]
    assert step.operands == step.held == (pre_gamma,)
    assert step.alignment is None
    assert (step.post_towers, step.pre_towers, step.clone_towers) == (92, 92, 92)
    assert gamma.ssa == pre_gamma + 1 and gamma.last == gamma.ssa + 1
    assert gamma.before == gamma.after == energy.Level(46, 2, a46**2, public.big(46))


def test_refined_delayed_liveness_all_phases(refined):
    for (_, plan, *_), quote in zip(refined.phases, refined.quotes, strict=True):
        ledger = energy.audit_delayed_rms_liveness(plan)
        _check_liveness(ledger, peak_ssa=68, pre_gamma=100, scale_ssa=6)
        packed = quote["input_norm"]
        assert len(ledger.steps) - 1 == packed["operations"] == 101 < packed["operation_cap"]
        assert packed["live_values"] == ledger.value_peak < ledger.clone_value_peak < packed["live_value_cap"]
        assert packed["live_towers"] == ledger.post_peak < ledger.clone_peak < packed["live_tower_cap"]


def test_k4_generated_delayed_liveness_all_phases(refined_k4):
    shapes = [(quote["rows"], quote["prefix"]) for quote in refined_k4.quotes]
    assert tuple(shapes) == U.TWO_DECODE_SHAPES
    for (_, plan, *_), quote in zip(refined_k4.phases, refined_k4.quotes, strict=True):
        ledger = energy.audit_delayed_rms_liveness(plan, rms_rescale=4)
        _check_liveness(ledger, peak_ssa=69, pre_gamma=101, scale_ssa=4)
        packed = quote["input_norm"]
        assert len(ledger.steps) - 1 == packed["operations"] == 102 < packed["operation_cap"]
        assert packed["live_values"] == ledger.value_peak < ledger.clone_value_peak < packed["live_value_cap"]
        assert packed["live_towers"] == ledger.post_peak < ledger.clone_peak < packed["live_tower_cap"]


def test_rejects_k1_plan_with_k4_label(refined):
    with pytest.raises(ValueError, match="wrong refined RMS operation count"):
        energy.audit_delayed_rms_liveness(refined.phases[0][1], rms_rescale=4)


def test_rejects_k4_generated_plan_with_k1_label(refined_k4):
    with pytest.raises(ValueError, match="wrong refined RMS operation count"):
        energy.audit_delayed_rms_liveness(refined_k4.phases[0][1], rms_rescale=1)


@pytest.mark.parametrize("factor", (0, 2, 8, True, 4.0))
def test_rejects_unsupported_rescale_factor(refined, factor):
    with pytest.raises(ValueError, match="unsupported RMS liveness rescale"):
        energy.audit_delayed_rms_liveness(refined.phases[0][1], rms_rescale=factor)


@pytest.mark.parametrize(("cap_name", "cap", "charge"), (
    ("_RMS_LIVE_TOWERS", 555, "556/555 towers"),
    ("_LIVE_VALUES", 10, "11/10 values"),
))
def test_clone_overlap_can_exceed_cap_when_eager_fits(refined, monkeypatch, cap_name, cap, charge):
    plan = refined.phases[0][1]
    monkeypatch.setattr(U, cap_name, cap)
    quote = U._packed_admission(plan, "eager RMS", (U.Q,), U.RMS_TOWERS,
                               operation_cap=U._RMS_OPERATIONS, tower_cap=U._RMS_LIVE_TOWERS)
    assert quote["live_towers"] == 505 <= quote["live_tower_cap"]
    assert quote["live_values"] == 10 <= quote["live_value_cap"]
    with pytest.raises(ValueError, match=f"refined RMS clone liveness .*{charge}"):
        energy.audit_delayed_rms_liveness(plan)


def _mutate(plan, ssa, operands):
    records = U._audit_packed_wire(plan, "RMS mutation")
    record = records[ssa - 1]
    records[ssa - 1] = pack("<HHH", *operands) + record[6:]
    return pack("<H", len(records)) + b"".join(records)


def test_alignment_is_derived_from_either_actual_operand(refined):
    plan = refined.phases[0][1]
    original = energy.audit_delayed_rms_liveness(plan)
    swapped = energy.audit_delayed_rms_liveness(_mutate(plan, 45, (0, 36, 44)))
    assert swapped.owners == original.owners
    assert swapped.steps[45].operands == (36, 44)
    assert swapped.steps[45].alignment == energy.AlignmentClone("left", 36, 52, 50)
    assert swapped.steps[45].clone_towers == original.steps[45].clone_towers == 411


@pytest.mark.parametrize(("ssa", "record", "error"), (
    (7, (1, 5, 5), "energy endpoints"),
    (45, (0, 45, 36), "invalid packed operand"),
    (100, (1, 4, 99), "final multiply operands or gain lifetimes"),
))
def test_rejects_mutated_dependencies(refined, ssa, record, error):
    with pytest.raises(ValueError, match=error):
        energy.audit_delayed_rms_liveness(_mutate(refined.phases[0][1], ssa, record))


def test_ledger_rejects_stale_gain_lifetime_and_eager_gamma(refined):
    ledger = energy.audit_delayed_rms_liveness(refined.phases[0][1])
    plan = refined.phases[0][1]
    records = tuple(unpack_from("<HHH", record) for record in U._audit_packed_wire(plan, "RMS"))
    public = energy.parameters.public_profile()
    states = energy._states(records, public, (energy.CUT,), delayed_gamma=True)
    last = tuple(owner.last for owner in ledger.owners)
    stale = (*last[:6], 7, *last[7:])
    with pytest.raises(ValueError, match="stale RMS owner"):
        energy._ledger(records, states, stale, delayed_gamma=True)
    eager = energy._states(records, public, (energy.CUT,))
    with pytest.raises(ValueError, match="terminal RMS owner state"):
        energy._ledger(records, eager, last, delayed_gamma=True)
    with pytest.raises(ValueError, match="gamma handoff operation"):
        energy._states((*records[:-1], (3, 99, 0)), public, (energy.CUT,), delayed_gamma=True)


def test_rejects_operations_above_packed_cap(refined):
    plan = refined.phases[0][1]
    count, = unpack_from("<H", plan)
    extra = b"".join(pack("<HHH", 4, ssa, 0) for ssa in range(count, U._RMS_OPERATIONS + 1))
    with pytest.raises(ValueError, match="packed operation limit"):
        energy.audit_delayed_rms_liveness(pack("<H", U._RMS_OPERATIONS + 1) + plan[2:] + extra)
