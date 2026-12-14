from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from functools import cache
from math import ceil
from struct import unpack_from

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_prefix as prefix
from examples.benchmarks import openfhe_q54_execution_error_window as window


@pytest.fixture(scope="module")
def sweep():
    caps = {cap: prefix.compare(centered_cap=cap) for cap in (500, 200, 100, None)}
    incoming = F(1, 4_000_000)
    caps["incoming"] = prefix.compare(centered_cap=100, query_radius=incoming, key_radius=incoming)
    return caps


def _worst(rows):
    return max(max(row.active_max, row.padding_max) for row in rows)


def test_delayed_sweep_retains_row_gate_after_cold_and_warm_charge_mutation():
    radius = F("5e-6")
    worst = []
    for _ in range(2):
        charges = prefix._charges(F(500), True)
        assert charges.rotation.min() > 0
        charges.rotation.fill(0)
        for table in (charges.rounds, charges.relin):
            assert min(table.values()) > 0
            table.update(dict.fromkeys(table, 0))
        sweep = prefix.wrap.integrated_sweep(delayed_score=True, centered_cap=500,
                                             query_radius=radius, key_radius=radius)
        bound = max(row.bound for row in sweep.rows)
        assert window.GATE < bound
        assert ceil(bound * 10**12) == 1004210134
        worst.append(bound)
    assert worst[0] == worst[1]


@pytest.mark.parametrize(("cap", "delayed"), [(None, False), (F(500), True)])
def test_charge_profiles_own_scale_fractions_and_moduli(cap, delayed, monkeypatch):
    baseline = prefix._charges(cap, delayed)
    altered = prefix._charges(cap, delayed)
    monkeypatch.setattr(altered.scales[43], "_numerator", 0)
    altered.scales.clear()
    altered.moduli[43] = 1
    result = prefix._charges(cap, delayed)
    assert result.scales == baseline.scales and result.scales[43] == prefix.parameters.public_profile().scale(43)
    assert result.moduli == baseline.moduli and result.moduli[43] > 1


def test_pinned_comparison(sweep):
    for cap, (eager, delayed) in sweep.items():
        assert [(h.prefix, h.head) for h in eager] == [(p, i) for p in (4, 5, 6) for i in range(2)]
        assert all(max(h.active_max, h.padding_max) > prefix.GATE for h in eager)
        for head, a, b in zip(prefix._clear_heads(), eager, delayed, strict=True):
            assert a.packed_sha256 == b.packed_sha256
            active = np.tile(np.frombuffer(head.active, np.bool_), prefix.ORBIT // prefix.PERIOD)
            for row in (a, b):
                slots = row.slots()
                assert slots.shape == (prefix.ORBIT,) and not slots.flags.writeable
                assert slots[active].max() == row.active_max
                assert slots[~active].max() == row.padding_max > 0
                assert row.min_wrap_bits >= 1480
        assert all(max(h.active_max, h.padding_max) <= prefix.GATE for h in delayed) == (cap in (100, 200, "incoming"))
    for cap, expected in ((500, 11.784e-6), (200, 4.715e-6), (100, 2.358e-6), ("incoming", 4.235e-6)):
        assert _worst(sweep[cap][1]) == pytest.approx(expected, rel=5e-4)
    assert _worst(sweep[500][0]) == pytest.approx(0.0019623, rel=5e-4)
    assert _worst(sweep[None][1]) > _worst(sweep[500][1])


def _exact_fixture(head, delayed):
    """Independent exact real-lane perturbation, with both drops forked by use."""
    public = prefix.parameters.public_profile()
    records = prefix.U._audit_packed_wire(head.program, "directed prefix fixture")
    ops = {i: unpack_from("<HHH", b) for i, b in enumerate(records, 3)}
    inp_radius = F(1, 4_000_000)
    charges = prefix._charges(F(100), delayed)
    branches = {16, 23}

    def injected(radius, i, j, perturbed):
        # Different signs on distinct physical sites/roots; same input at
        # shared uses, even when the route wraps back to this root.
        return F(float(radius)) * (-1 if (i * 19 + j * 41) % 17 < 8 else 1) / 2 if perturbed else F(0)

    def round_error(n, i, j, perturbed):
        return injected(charges.rounds[n], i, j, perturbed)

    def rescale(x, n, i, j, perturbed):
        return ((1 + public.product_drift(n)) * x + round_error(n - 1, i, j, perturbed)
                if perturbed else x)

    def align(x, m, n, i, j, perturbed):
        if not perturbed or m == n:
            return x
        g = public.alignment_drift(m, n, public.scalar(m, n))
        return (1 + g) * x + round_error(n, -i, j, perturbed)

    def coeff(i, j):
        return F(unpack_from("<d", records[i - 3], 6 + 8 * (j % prefix.PERIOD))[0])

    @cache
    def evaluate(i, j, perturbed):
        if i in (0, 1):
            lo, hi = prefix._box(head.endpoints[i])[:, j % prefix.PERIOD]
            return (F(float(lo)) + F(float(hi))) / 2 + injected(inp_radius, i, j, perturbed)
        op, a, b = ops[i]
        if op == 5:
            chain = prefix.U.ROTATION_CHAINS.get(b, (b,))
            x = evaluate(a, (j + b) % prefix.ORBIT, perturbed)
            for substep in range(len(chain)):
                slot = (j + sum(chain[substep + 1:])) % prefix.ORBIT
                radius = F(float(charges.rotation[slot]))
                if delayed:
                    radius /= 1 + public.product_drift(43)
                x += injected(radius, i * 8 + substep, slot, perturbed)
            return x
        x = evaluate(a, j, perturbed)
        if delayed and i in (24, 25) and a in branches:
            x = rescale(x, 43, a, j, perturbed)
        if op in (0, 1):
            y = evaluate(b, j, perturbed)
            # SSA3 is special: the eager arm drops immediately while the
            # delayed arm holds the degree-two normalization through SSA23.
            if i == 3:
                local = F(float(charges.relin[43])) / (1 + public.product_drift(43))
                value = x * y + injected(local, i, j, perturbed)
                return value if delayed else rescale(value, 43, i, j, perturbed)
            m, n = head.levels[a], head.levels[b]
            target = min(m, n)
            x, y = align(x, m, target, i, j, perturbed), align(y, n, target, i, j, perturbed)
            if op == 0:
                return x + y
            local = F(float(charges.relin[target])) / (1 + public.product_drift(target))
            return rescale(x * y + injected(local, i, j, perturbed), target, i, j, perturbed)
        c = coeff(i, j) + injected(prefix.base.E, i, j, perturbed)
        return x + c if op == 6 else rescale(x * c, head.levels[a], i, j, perturbed)

    return evaluate


@pytest.mark.parametrize("delayed", [False, True])
def test_exact_directed_perturbations(sweep, delayed):
    for head, row in zip(prefix._clear_heads(), sweep["incoming"][delayed], strict=True):
        evaluate = _exact_fixture(head, delayed)
        nominal = prefix._box(head.endpoints[54])
        slots = row.slots()
        active = np.flatnonzero(np.frombuffer(head.active, np.bool_))
        for slot in (int(active[0]), int(active[-1]), int(slots.argmax()), prefix.ORBIT - 1):
            lo, hi = nominal[:, slot % prefix.PERIOD]
            clear = evaluate(54, slot, False)
            actual = evaluate(54, slot, True)
            assert F(float(lo)) <= clear <= F(float(hi))
            assert 0 < abs(actual - clear) <= F(float(slots[slot]))


def test_shared_routes_cancel_before_taking_magnitude():
    route, independent = ((3, 0), 0), ((16, -1), 0)
    mask = np.full(prefix.ORBIT, -0.25)
    sources = {(3, 0): np.ones(prefix.ORBIT), (16, -1): np.ones(prefix.ORBIT)}
    bound, unsigned = prefix._route_sum(Counter({route: 1}), Counter({route: 4}), sources, mask)
    assert np.all(bound == 0) and np.all(unsigned >= 4)
    bound, _ = prefix._route_sum(Counter({route: 1, independent: 1}), Counter({route: 4}), sources, mask)
    assert np.all((1 <= bound) & (bound <= 1 + 1e-14))


def test_distinct_branch_drops_and_physical_wrap():
    head = prefix._clear_heads()[0]
    records = prefix.U._audit_packed_wire(head.program, "directed prefix fixture")
    graph = {i: unpack_from("<HHH", b) for i, b in enumerate(records, 3)}
    left, right = prefix._routes(graph, dict(prefix.measurement.SCORE_ROTATIONS), True)
    assert {(site, offset) for site, offset in left if site[1] == -1} == {((16, -1), 0)}
    assert {(site, offset) for site, offset in right if site[1] == -1} == {((23, -1), 0)}
    assert len({site for site, _ in right if site[1] >= 0}) == 16  # SSA3 + physical switches
    impulse = np.zeros(prefix.ORBIT)
    impulse[0] = 1
    assert np.flatnonzero(prefix._roll(impulse, 4)).tolist() == [prefix.ORBIT - 4]
    assert prefix._charges(100, False).rotation[0] > 4 * prefix._charges(100, False).rotation[1]


@pytest.mark.parametrize("bad_cap", [-1, 10**5, 100., True])
def test_reject_invalid_cap(bad_cap):
    with pytest.raises(ValueError, match="invalid centered root cap"):
        prefix.compare(centered_cap=bad_cap)


def test_reject_invalid_radius_and_wrap():
    with pytest.raises(ValueError, match="invalid incoming"):
        prefix.compare(centered_cap=100, key_radius=-1)
    with pytest.raises(prefix.wrap.WrapRefusal, match="strict centered wrap"):
        prefix.compare(centered_cap=100, query_radius=10**300, key_radius=10**300)


def test_reject_level_mismatch():
    head = prefix._clear_heads()[0]
    levels = (*head.levels[:54], 37)
    with pytest.raises(ValueError, match="order or levels differ"):
        prefix._head_radius(replace(head, levels=levels), 100, True, 0., 0.)


def test_reject_score_inputs_changed(monkeypatch):
    head = prefix._clear_heads()[0]
    original = prefix.U._audit_packed_wire

    def changed(program, domain):
        records = original(program, domain)
        # Replace SSA25's operand SSA16 with the already retired SSA18.
        record = bytearray(records[25 - 3])
        record[2] = 18
        return (*records[:25 - 3], bytes(record), *records[25 - 2:])

    monkeypatch.setattr(prefix.U, "_audit_packed_wire", changed)
    with pytest.raises(ValueError, match="score graph or order"):
        prefix._head_radius(head, 100, True, 0., 0.)
