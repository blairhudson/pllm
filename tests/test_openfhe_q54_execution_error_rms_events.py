from dataclasses import replace
from fractions import Fraction as F
from math import ceil

import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_events as rms


@pytest.fixture(scope="module")
def phases():
    return tuple(map(rms.replay, rms.U.TWO_DECODE_SHAPES))


def test_directed_pilot_bounds_and_padding(phases):
    expected = [
        (18741440464064, 18746510159302, 18742855717657, 18746713828894),
        (18745899558851, 1894391479438, 1894391479438, 1894391479438),
        (18747733199036, 1894391479438, 1894391479438, 1894391479438),
    ]
    for phase, bounds in zip(phases, expected, strict=True):
        rows, _ = phase.shape
        assert tuple(ceil(v * 10**12) for v in phase.row_bound) == bounds
        assert F("18.74") < max(phase.row_bound[:rows]) <= F("18.75")
        assert all(2 < v < F("2.031") for v in phase.active_feature_padding)
        assert all(F("1.89") < v < F("1.90") for v in phase.row_bound[rows:])
        assert sum(site.derivative[0].min() < 0 for site in phase.sensitivities) > 0


def _forward(graph, slot, event, impulse=F(0)):
    """Exact rational forward-mode oracle from an independent injection."""
    cut_error = int(event.ssa == 33)
    value = {ssa: F(data[slot]) for ssa, data in graph.leaves.items()}
    value[33] += cut_error * impulse
    tangent = {6: F(0), 33: F(cut_error)}

    def operand(ssa, edge, source):
        injected = int((event.ssa, event.edge) == (ssa, edge))
        return value[source] + injected * impulse, tangent[source] + injected

    for ssa in range(34, 72):
        op, lhs, rhs = graph.records[ssa - 1]
        a, da = operand(ssa, "left", lhs)
        if op in (0, 1):
            b, db = operand(ssa, "right", rhs)
        else:
            c = graph.coefficients[ssa]
            b, db = F(c[0 if len(c) == 1 else slot]), F(0)
        if op in (1, 3):
            y, dy = a * b, da * b + a * db
        else:
            y, dy = a + b, da + db
        injected = int((event.ssa, event.edge) == (ssa, "output"))
        value[ssa], tangent[ssa] = y + injected * impulse, dy + injected
    return value[71], tangent[71]


def test_reverse_intervals_contain_exact_forward_derivatives_and_clear(phases):
    for graph, phase in zip(rms._graphs(), phases, strict=True):
        clear = rms._clear(graph)[71]
        last_feature = (rms.U.HIDDEN - 1) * rms.U.ROWS
        for slot in (0, 1, 3, last_feature, last_feature + 4, 4095):
            for site in phase.sensitivities:
                value, tangent = _forward(graph, slot, site.event)
                lo, hi = site.derivative
                assert F(clear[0][slot]) <= value <= F(clear[1][slot])
                assert F(lo[slot]) <= tangent <= F(hi[slot])
                assert abs(tangent) <= site.row_max[slot % rms.U.ROWS]


def test_terminal_aligned_operand_impulse_differs_from_output_impulse(phases):
    for graph, phase in zip(rms._graphs(), phases, strict=True):
        operand, output = (site.event for site in phase.sensitivities[-2:])
        for slot in (0, 1, 4095):
            gain = _forward(graph, slot, operand)[1]
            assert gain != 1 and gain > 0
            for event, expected in ((operand, gain), (output, F(1))):
                baseline, _ = _forward(graph, slot, event)
                for epsilon in (F(1, 2**24), F(-1, 2**24)):
                    shifted, _ = _forward(graph, slot, event, epsilon)
                    assert shifted - baseline == epsilon * expected


def test_event_identity_basis_metadata_and_fanout(phases):
    public = rms.energy.parameters.public_profile()
    q = tuple(p for p, _ in public.q)
    expected_pairs = (
        (39, 36), (40, 35), (44, 37), (52, 42), (60, 39), (62, 61), (66, 65), (71, 6),
    )
    for graph, phase in zip(rms._graphs(), phases, strict=True):
        events = tuple(s.event for s in phase.sensitivities)
        assert len(set(e.identity for e in events)) == len(events) == 34
        assert sum(e.edge == "output" for e in events) == 26
        assert [(e.ssa, e.source_ssa) for e in events if e.edge == "left"] == list(expected_pairs)
        assert {e.stage for e in events} == {"input_norm"}
        assert {e.phase for e in events} == {phase.shape}
        assert graph.fanout[35] == ((36, "left"), (37, "left"), (37, "right"), (40, "left"))
        assert graph.fanout[6] == ((71, "left"),)
        assert not graph.fanout[71]
        assert all(record[0] != 5 for record in graph.records[33:71])
        for e in events:
            assert e.divisor_towers == e.target + 1
            assert e.prime == q[e.target]
            assert e.trim == tuple(reversed(q[e.divisor_towers:e.source]))
            a = public.scale(e.source)
            assert e.metadata == F(float(a**2))
            assert e.divided_metadata == F(float(e.metadata / e.prime))
            assert e.target_scale == public.scale(e.target)
            assert e.physical == a * (a if e.scalar is None else e.scalar)
            assert e.drift == e.physical / (e.prime * e.target_scale) - 1
        assert events[0].ssa == 33 and events[0].drift == 0
        a, p = events[-2:]
        assert (a.source, a.divisor_towers, a.target) == (54, 48, 47)
        assert a.prime == q[47] and len(a.trim) == 6
        assert a.divided_metadata != a.target_scale
        assert (p.source, p.divisor_towers, p.target) == (47, 47, 46)
        assert p.prime == q[46] and p.divided_metadata == p.target_scale
        assert rms.replay(phase.shape, events=events).row_bound == phase.row_bound


def test_rejects_wrong_order_prime_scales_phase_and_operand(phases):
    shape = phases[0].shape
    events = tuple(site.event for site in phases[0].sensitivities)
    alignment, product = events[-2:]
    for bad in (
        events[1:], (*events, events[-1]), (events[1], events[0], *events[2:]),
        (*events[:-2], product, alignment), (*events[:-2], product, product),
        (*events[:-2], alignment, alignment),
    ):
        with pytest.raises(ValueError, match="ordered event ledger"):
            rms.replay(shape, events=bad)
    for altered in (
        replace(alignment, prime=product.prime), replace(alignment, physical=alignment.metadata),
        replace(alignment, metadata=alignment.physical), replace(alignment, target_scale=product.target_scale),
        replace(alignment, phase=(1, 5)), replace(alignment, stage="post_attention_norm"),
        replace(alignment, source_ssa=70), replace(alignment, edge="right"),
        replace(alignment, trim=()), replace(alignment, scalar=None),
    ):
        with pytest.raises(ValueError, match="ordered event ledger"):
            rms.replay(shape, events=(*events[:-2], altered, product))
    with pytest.raises(ValueError, match="unknown RMS event phase"):
        rms.replay((4, 6), events=events)
    with pytest.raises(ValueError, match="ordered event ledger"):
        rms.replay((1, 5), events=events)


def test_mutated_points_graph_and_result_cannot_change_later_replay():
    _, _, _, points = rms.energy._generated()[0]
    points[33].square_sum.setflags(write=True)
    points[33].square_sum[:] = 0
    points.clear()

    shape = (4, 4)
    graph = rms._graphs()[0]
    first = rms.replay(shape)
    expected = tuple((v.numerator, v.denominator) for v in first.row_bound)
    graph.leaves[33][:] = 0
    graph.leaves.clear()
    graph.coefficients[34] = graph.coefficients[34].reshape(1024, 4)
    graph.coefficients.clear()
    graph.fanout.clear()
    object.__setattr__(graph.events[0], "prime", 3)

    first.sensitivities[0].derivative[0].setflags(write=True)
    first.sensitivities[0].derivative[0][:] = 0
    first.sensitivities[0].row_max[0]._numerator = 0
    first.row_bound[0]._numerator = 0
    first.sensitivities[0].event.target_scale._numerator = 1
    with pytest.raises(ValueError, match="ordered event ledger"):
        rms.replay(shape, events=tuple(site.event for site in first.sensitivities))
    later = rms.replay(shape)
    assert tuple((v.numerator, v.denominator) for v in later.row_bound) == expected
    assert later.sensitivities[0].derivative[0].any()
    assert later.sensitivities[0].event.target_scale == rms.energy.parameters.public_profile().scale(53)


def test_zeroed_prefix_six_input_cannot_lower_bound_with_original_events():
    shape = (1, 6)
    before = rms.replay(shape)
    original = tuple(site.event for site in before.sensitivities)
    rms._graphs()[2].leaves[6][:] = 0
    after = rms.replay(shape, events=original)
    assert after.row_bound == before.row_bound
    assert ceil(after.row_bound[0] * 10**12) == 18747733199036


@pytest.mark.parametrize(("original", "replacement", "reason"), (
    ("Ciphertext<DCRTPoly> evaluate_packed_plan(", "Ciphertext<DCRTPoly> renamed_packed_plan(",
     "audited Q54 source region differs"),
    ("case KeyStage::Norm: return {4, 32, 64, 256, 512, 2048};",
     "case KeyStage::Norm: return {4, 32, 64, 256, 512};", "wrong provider Norm key inventory"),
    ("case KeyStage::Norm: return {4, 32, 64, 256, 512, 2048};",
     "case KeyStage::Norm: return {4, 32, 64, 256, 512};\n"
     "            // case KeyStage::Norm: return {4, 32, 64, 256, 512, 2048};",
     "wrong provider Norm key inventory"),
))
def test_warm_replay_revalidates_provider_source(tmp_path, monkeypatch, original, replacement, reason):
    provider = tmp_path / "provider_probe.cpp"
    source = rms.energy.base._PROVIDER.read_text()
    provider.write_text(source)
    monkeypatch.setattr(rms.energy.base, "_PROVIDER", provider)

    shape = (1, 6)
    before = rms.replay(shape)
    events = tuple(site.event for site in before.sensitivities)
    changed = source.replace(original, replacement, 1)
    assert changed != source
    provider.write_text(changed)
    with pytest.raises(ValueError, match=reason):
        rms.replay(shape, events=events)

    provider.write_text(source)
    assert rms.replay(shape, events=events).row_bound == before.row_bound


def test_drop_scales_do_not_borrow_profile_fractions(monkeypatch):
    profile = rms.energy.parameters.PublicProfile
    original = profile.scale
    public = rms.energy.parameters.public_profile()
    shared = {n: original(public, n) for n in range(45, 55)}
    monkeypatch.setattr(profile, "scale", lambda self, n: shared[n])
    first = rms.replay((4, 4))
    scale = first.sensitivities[0].event.target_scale
    assert scale == shared[53] and scale is not shared[53]
    scale._denominator = 2
    second = rms.replay((4, 4))
    assert second.row_bound == first.row_bound
    assert second.sensitivities[0].event.target_scale == original(public, 53)


def test_ledger_rejects_true_aliases_and_forged_equality(phases):
    def forged_eq(*args):
        pytest.fail("caller equality invoked")

    class ForgedDrop(rms.Drop):
        __eq__ = forged_eq

    class ForgedInt(int):
        __eq__ = forged_eq

    class ForgedFraction(F):
        __eq__ = forged_eq

    class ForgedTuple(tuple):
        __eq__ = forged_eq

    class ForgedStr(str):
        __eq__ = forged_eq

    shape = (1, 5)
    events = tuple(site.event for site in phases[1].sensitivities)
    real = events[0]
    noncanonical = F(0)
    noncanonical._denominator = 2
    forged_limb = F(0)
    forged_limb._numerator = ForgedInt(0)
    cases = (
        replace(real, phase=(True, 5)),
        replace(real, phase=ForgedTuple(shape)),
        replace(real, prime=ForgedInt(real.prime)),
        replace(real, stage=ForgedStr(real.stage)),
        replace(real, drift=False),
        replace(real, drift=ForgedFraction(0)),
        replace(real, drift=noncanonical),
        replace(real, drift=forged_limb),
        replace(real, trim=ForgedTuple(())),
        ForgedDrop(**vars(real)),
        object.__new__(rms.Drop),
    )
    for event in cases:
        with pytest.raises(ValueError, match="ordered event ledger"):
            rms.replay(shape, events=(event, *events[1:]))
    with pytest.raises(ValueError, match="ordered event ledger"):
        rms.replay(shape, events=ForgedTuple(events))
    with pytest.raises(ValueError, match="unknown RMS event phase"):
        rms.replay((True, 5), events=events)
