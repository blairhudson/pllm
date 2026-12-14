from dataclasses import replace
from fractions import Fraction as F
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_residual as rms


@pytest.fixture(scope="module")
def generated():
    return rms.events._generated_refined()


def test_refined_finite_maxima_and_wrap_schedule():
    phases = rms.refined_replay()
    assert tuple(phase.shape for phase in phases) == rms.U.TWO_DECODE_SHAPES
    expected = (
        ((248381074, 13644164799, 1026028, 13892869507, 1029346042794375, 1917307, 15631391942),
         (122705957, 975212826, 7676, 1097926447, 1097926447, 3, 3),
         None, 15631391942, 16111950237),
        ((248274293, 13631893451, 1024435, 13881192177, 1029051385856573, 1916758, 15618257957),
         (122670830, 975071224, 7668, 1097749721, 1097749721, 3, 3),
         (106624030, 910383036, 11678, 1017018744, 1017018744, 2, 2), 15618257957, 16098816252),
        ((248514722, 13619527962, 1028007, 13869070690, 1029714718982819, 1917994, 15604622520),
         (122749907, 975390000, 7661, 1098147567, 1098147567, 3, 3),
         (106624030, 910383036, 11678, 1017018744, 1017018744, 2, 2), 15604622520, 16085180815),
    )
    for phase, (active, padding, inactive, raw, reset) in zip(phases, expected, strict=True):
        for region, values in zip((phase.active, phase.feature_padding, phase.inactive_rows),
                                  (active, padding, inactive), strict=True):
            if values is None:
                assert region is None
            else:
                assert tuple(map(rms._units, (region.fresh_linear, region.drop_linear, region.b100, region.t100,
                                              region.gamma_input, region.gamma_encoding, region.gamma_t))) == values
        assert rms._units(phase.gamma_raw_babies) == raw
        assert rms._units(phase.gamma_reset_babies) == reset
        assert phase.active.t100 > rms.PRE_GAMMA_PILOT and phase.gamma_raw_babies > rms.GAMMA_PILOT
        assert len(phase.trace) == 223 and min(c.headroom for c in phase.trace) == 1864
        assert [(c.state, c.towers) for c in phase.trace if c.ssa == 45 and c.state.startswith("right")] == [
            ("right alignment trim", 52), ("right predivision", 51), ("right reset", 50),
        ]
        terminal = [(c.state, c.towers) for c in phase.trace if c.ssa >= 101]
        expected_terminal = [("raw gamma product", 46)]
        for i in range(8):
            if i:
                expected_terminal.append((f"raw baby {i}", 46))
            expected_terminal.extend(((f"baby {i} predivision", 46), (f"baby {i} reset", 45)))
        assert terminal == expected_terminal


def _finite_sample(graph, public, states, slots):
    """Direct complex arithmetic on physical roots, with independent injection signs."""
    roots = np.arange(rms.ORBIT)
    y = graph.leaves[6][roots % rms.PERIOD]
    dy = 2.**-23 * (0.4j + 0.5 * np.exp(0.731j * roots))
    raw = float(public.scale(54)**2)
    actual_energy = {7: (y + dy)**2 + (0.5 + 0.5j) * 20 * rms.energy.N * (1 + rms.SECRET) / raw}
    for ssa, (op, left, right) in enumerate(graph.records[7:33], 8):
        if op == 5:
            actual_energy[ssa] = np.roll(actual_energy[left], -right) + (0.5 - 0.5j) * rms.CAP / raw
        else:
            assert op == 0
            actual_energy[ssa] = actual_energy[left] + actual_energy[right]
    orbit = (slots[:, None] + rms.ROWS * np.arange(1024)) % rms.ORBIT
    exact_linear = 2 * np.sum(y[orbit] * dy[orbit], axis=1)
    lanes = slots % rms.PERIOD
    clear = {6: y[slots], 33: graph.leaves[33][lanes]}
    actual = {6: y[slots] + dy[slots], 33: actual_energy[33][slots]}
    fresh = {6: dy[slots], 33: exact_linear}
    drops = {6: 0j, 33: 0j}
    ledger = {(site.ssa, site.edge): site for site in graph.events}
    seen = []

    def drop(ssa, edge, value, tangent):
        site = ledger.get((ssa, edge))
        if site is None:
            return value, tangent
        seen.append(site.identity)
        scale = public.scale(site.source)
        lift = scale if edge == "output" else public.scalar(site.source, site.target)
        target = public.scale(site.target)
        gain = float(scale * lift / (public.q[site.target][0] * target))
        injection = 0.9 * np.exp(1j * (0.138 * ssa + 0.293 * slots + (edge == "right")))
        injection *= float(F(65536 + 4096 * 500) / target)
        return gain * value + injection, tangent + injection

    actual[33], drops[33] = drop(33, "output", actual[33], drops[33])
    for ssa, (op, left, right) in enumerate(graph.records[33:graph.output], 34):
        a, da = drop(ssa, "left", actual[left], drops[left])
        x, dx = clear[left], fresh[left]
        if op == 4:
            clear[ssa], fresh[ssa] = -x, -dx
            actual[ssa], drops[ssa] = -a, -da
            continue
        level = states[ssa][0]
        if op in (0, 1):
            b, db = drop(ssa, "right", actual[right], drops[right])
            z, dz = clear[right], fresh[right]
        else:
            words = graph.coefficients[ssa]
            z, dz = (words[0] if words.size == 1 else words[lanes]), 0j
            radius = (8 if ssa <= 35 else 2) / float(public.scale(level.towers))
            b, db = z + (0.6 - 0.7j) * radius, 0j
        if op in (1, 3):
            clear[ssa], fresh[ssa] = x * z, x * dz + z * dx
            value = a * b
            if op == 1:
                value += (0.5 - 0.5j) * 20 * rms.energy.N * (1 + rms.SECRET) / float(level.physical)
            tangent = x * db + z * da
        else:
            clear[ssa], fresh[ssa] = x + z, dx + dz
            value, tangent = a + b, da + db
        actual[ssa], drops[ssa] = drop(ssa, "output", value, tangent)
    assert seen == [site.identity for site in graph.events]
    return tuple(values[graph.output] for values in (clear, actual, fresh, drops))


def test_finite_complex_samples_and_independent_reverse(generated):
    phase_data = rms.energy._generated()
    public = rms.energy.parameters.public_profile()
    candidate, weights = generated
    for graph, (_, _, _, points), (_, norm, *_) in zip(
            rms.events._refined_graphs(candidate, weights), phase_data, candidate.phases, strict=True):
        calc = rms.Replay(graph, public, points[33])
        states = rms.energy._states(graph.records, public, (33,))
        end = calc.run(graph, points, states)
        assert len(calc.applied) == 55
        reverse = rms.events._reverse(graph, rms.events._clear(graph))
        assert len(reverse) == 55
        for key, backward in zip(calc.applied, reverse, strict=True):
            forward = end.linear[key]
            assert np.all(forward[0] <= backward[1]) and np.all(backward[0] <= forward[1])
        assert any(c.state == "negation" for c in calc.trace)

        bases = np.array([0, 3, 4, 3580, 3584, 3585, 4095, 4096, 4097, 65528, 65535])
        slots = (bases[None, :] + rms.ROWS * np.arange(8)[:, None]) % rms.ORBIT
        clear, actual, fresh, drops = _finite_sample(graph, public, states, slots.ravel())
        slots = slots.ravel()
        total = calc.total(end)
        fresh_bound, drop_bound = calc.linear_parts(end)
        assert np.all(abs(fresh) <= fresh_bound[slots])
        assert np.all(abs(drops) <= drop_bound[slots])
        assert np.all(abs(actual - clear) <= total[slots])
        assert np.all(abs(actual - clear - fresh - drops) <= end.b[slots])
        assert actual[0] != actual[7] and slots[0] % rms.PERIOD == slots[7] % rms.PERIOD

        gamma = np.frombuffer(rms.U._audit_packed_wire(norm, "test refined gamma")[-1], "<f8", offset=6)
        gamma_t, _, raw, reset = calc.gamma(end, total, gamma)
        g = gamma[slots % rms.PERIOD]
        product = actual * (g + (0.6 + 0.7j) * 2.**-29)
        expected = clear * g
        assert np.all(abs(product - expected) <= gamma_t[slots])
        raw_scale = public.scale(46)**2
        gain = float(raw_scale / (public.q[45][0] * public.scale(45)))
        remainder = float(F(rms.REMAINDER) / public.scale(45))
        for i, (actual_baby, clear_baby) in enumerate(zip(product.reshape(8, -1), expected.reshape(8, -1), strict=True)):
            actual_baby = actual_baby + i * (0.5 + 0.5j) * rms.CAP / float(raw_scale)
            assert max(abs(actual_baby - clear_baby)) <= float(raw)
            reset_baby = gain * actual_baby + (0.6 - 0.7j) * remainder
            assert max(abs(reset_baby - clear_baby)) <= float(reset)


@pytest.mark.parametrize(("change", "reason"), [
    ("source", "energy source differs"),
    ("coefficient", "sensitivity suffix differs"),
    ("edge", "public drop binding differs"),
    ("gamma", "gamma payload differs"),
])
def test_finite_refined_replay_refuses_mutated_wire(generated, monkeypatch, change, reason):
    candidate, gamma = generated
    phases = []
    for source, plan, *suffix in candidate.phases:
        wire = rms.U._audit_packed_wire(plan, "test finite refined mutation")
        if change == "source":
            source = source.copy()
            source[0] = np.nextafter(source[0], np.inf)
        elif change == "coefficient":
            wire[33] = wire[33][:-1] + bytes([wire[33][-1] ^ 1])
        elif change == "edge":
            wire[44] = pack("<HHH", 0, 36, 44)
        else:
            wire[-1] = wire[-1][:-8] + pack("<d", 1.)
        phases.append((source, plan[:2] + b"".join(wire), *suffix))
    monkeypatch.setattr(rms.events, "_generated_refined", lambda: (replace(candidate, phases=tuple(phases)), gamma))
    with pytest.raises(ValueError, match=reason):
        rms.refined_replay()


@pytest.mark.parametrize("mutation", ["prefix", "cut", "order", "wrap"])
def test_finite_execution_refuses_inconsistent_binding(monkeypatch, mutation):
    if mutation == "order":
        graphs = rms.events._refined_graphs

        def reordered(*args):
            first, *others = graphs(*args)
            return (replace(first, events=(*first.events[:-2], *reversed(first.events[-2:]))), *others)

        monkeypatch.setattr(rms.events, "_refined_graphs", reordered)
        reason = "finite RMS ordered drops differ"
    elif mutation in ("prefix", "cut"):
        generated = rms.energy._generated

        def inconsistent():
            (rows, prefix, records, points), *others = generated()
            if mutation == "prefix":
                records = ((0, 0, 1), *records[1:])
            else:
                points[33] = replace(points[33], square_sum=points[33].square_sum + 1)
            return ((rows, prefix, records, points), *others)

        # Warm the event-side pins before altering the independent finite input.
        rms.events._pinned_inputs()
        monkeypatch.setattr(rms.energy, "_generated", inconsistent)
        reason = "refined finite RMS energy binding differs"
    else:
        strict_check = rms.wrap._strict_check

        def small_basis(prefix, head, ssa, state, towers, modulus, scale, clear, error):
            if (ssa, state) == (45, "right alignment trim"):
                modulus = 1
            return strict_check(prefix, head, ssa, state, towers, modulus, scale, clear, error)

        monkeypatch.setattr(rms.wrap, "_strict_check", small_basis)
        reason = "SSA45 right alignment trim Q52: strict centered wrap"
    with pytest.raises(ValueError, match=reason):
        rms.refined_replay()
