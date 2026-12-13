from dataclasses import replace
from fractions import Fraction as F
from math import ceil, prod

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_energy as energy


@pytest.fixture(scope="module")
def phases():
    return energy.compare()


def test_all_generated_phases_have_exact_energy_and_separate_bounds(phases):
    assert [(p.rows, p.prefix) for p in phases] == [(4, 4), (1, 5), (1, 6)]
    assert [tuple(v * 256 for v in p.energy) for p in phases] == [
        (216356, 215581, 216139, 215550), (215674, 0, 0, 0), (215395, 0, 0, 0),
    ]
    assert [ceil(p.ordinary.active.total * 10**15) for p in phases] == [
        9384679383802, 9384351558256, 9384217447805,
    ]
    assert [ceil(p.delayed.active.total * 10**15) for p in phases] == [
        207845136086, 207517310540, 207383200089,
    ]
    public = energy.parameters.public_profile()
    for phase in phases:
        old, new = phase.ordinary.active, phase.delayed.active
        assert old.fresh == new.fresh and old.relin == new.relin
        assert old.drift == new.drift == 0
        assert old.remainder == 1024 * new.remainder
        assert new.remainder == (energy.N // 2 + energy.base.S * energy.CAP) / public.scale(53)
        assert F("0.0086") < old.rotation < F("0.0087")
        assert 0 < new.rotation < F("2e-15")
        for arm in (phase.ordinary, phase.delayed):
            assert len(arm.trace) == 37
            assert min(check.headroom for check in arm.trace) == 2191
    assert phases[0].ordinary.padding is phases[0].delayed.padding is None
    for phase in phases[1:]:
        old, new = phase.ordinary.padding, phase.delayed.padding
        assert old.fresh == new.fresh == 1024 * (64 * energy.FRESH)**2
        assert 0 < new.rotation < old.rotation < phase.ordinary.active.rotation
        assert ceil(new.total * 10**15) == 480576911


def test_generated_replay_isolated_from_replaced_points_and_mutated_arrays(phases):
    first, second, _ = energy._generated()
    points = first[3]
    cut = points[energy.CUT]
    points[energy.CUT] = replace(cut, uses=0, bias_sum=np.zeros_like(cut.bias_sum))

    bias = second[3][energy.CUT].bias_sum
    bias.setflags(write=True)
    bias.fill(0)

    replay = energy.compare()
    for actual, original in zip(replay, phases, strict=True):
        assert actual.ordinary == original.ordinary
        assert actual.delayed == original.delayed


def test_physical_orbit_isolated_from_mutated_array():
    exponents = energy._orbit()
    original = exponents.copy()
    exponents.setflags(write=True)
    exponents.fill(0)
    np.testing.assert_array_equal(energy._orbit(), original)


def test_lifetimes_and_true_scale_at_energy_cut_and_rejoin(phases):
    public = energy.parameters.public_profile()
    for phase in phases:
        old, new = phase.ordinary.ledger, phase.delayed.ledger
        assert (old.energy_peak, new.energy_peak) == (213, 216)
        assert (old.post_peak, old.pre_peak) == (new.post_peak, new.pre_peak) == (634, 635)
        assert len(old.owners) == len(new.owners) == 73
        assert new.owners[6].last == 71
        assert (new.owners[7].last, new.owners[8].last, new.owners[33].last) == (9, 9, 34)
        raw = new.owners[7].before
        assert raw.towers == 54 and raw.degree == 2
        assert raw.physical == public.scale(54)**2 != raw.nominal == public.big(54)
        assert all(o.after == raw for o in new.owners[7:33])
        assert all((o.after.towers, o.after.degree) == (53, 1) for o in old.owners[7:34])
        assert new.owners[33].before == raw
        assert new.owners[33].after == old.owners[33].after
        assert new.owners[34:] == old.owners[34:]
        assert new.owners[34].after.towers == 52 and new.owners[72].after.towers == 45
        assert new.owners[72].last == 73
        for arm in (old, new):
            # Independent interval sum: each output is born before the
            # same-stage last-use retirements, including retained SSA6.
            held = [sum(o.after.towers for o in arm.owners if o.ssa < s <= o.last)
                    for s in range(73)]
            post = [held[o.ssa] + o.after.towers for o in arm.owners]
            pre = [held[o.ssa] + o.before.towers for o in arm.owners]
            assert max(post[:34]) == arm.energy_peak
            assert max(post) == arm.post_peak and max(pre) == arm.pre_peak
            assert arm.owners[6].ssa < post[:34].index(arm.energy_peak) <= arm.owners[6].last


def test_physical_offsets_across_replica_boundary_and_key_inventory():
    _, _, records, points = energy._generated()[0]
    routes, keys = energy._route(records)
    assert [key for _, key in keys] == [4] * 7 + [32] + [64] * 3 + [256] + [512] * 3 + [2048]
    cut = routes[33]
    assert len(cut[7]) == 1024 and sum(len(cut[site]) for site, _ in keys) == 1681
    for j in (0, 4092, 65532, 65535):
        indices = [(j + k) % 65536 for k in cut[7]]
        assert len(set(indices)) == 1024
        assert all(i % 4 == j % 4 for i in indices)
        assert sum(points[7].square_sum[i] for i in indices) == points[33].square_sum[j]
    assert (65535 + cut[7][1]) % 65536 == 3
    assert len(set(np.abs(energy._orbit() - energy.N))) == energy.ORBIT
    public = energy.parameters.public_profile()
    p = prod(prime for prime, _ in public.p)
    for n in (54, 53):
        q = tuple(prime for prime, _ in public.q[:n])
        expected = F(39 * energy.N**2 * (27 * prod(q[:27]) + (n - 27) * prod(q[27:])), p)
        assert energy.wrap._switch_numerator(q, tuple(m for m, _ in public.p)) == (
            expected + 20 * energy.N * (1 + energy.base.S)
        )


def test_rejects_route_key_orbit_scale_drop_and_stale_lifetimes():
    _, _, canonical, _ = energy._generated()[0]
    public = energy.parameters.public_profile()
    route = list(canonical)
    route[7] = (5, 7, 32)
    with pytest.raises(ValueError, match="offsets"):
        energy._route(tuple(route))
    with pytest.raises(ValueError, match="key index"):
        energy._check_keys(energy.KEYS | {4: 5}, energy._orbit())
    with pytest.raises(ValueError, match="physical slot orbit"):
        energy._check_keys(energy.KEYS, np.tile(energy._orbit()[:4096], 16))
    with pytest.raises(ValueError, match="metadata scale"):
        energy._states(canonical, public._replace(scale_bits=(public.scale_bits[0] + 1, *public.scale_bits[1:])),
                       (33,))
    for drops in ((8,), (7, 33), (33, 33), ()):
        with pytest.raises(ValueError, match="drop site or multiplicity"):
            energy._states(canonical, public, drops)
    states = energy._states(canonical, public, (33,))
    last = list(energy._last_uses(canonical))
    last[6] = 7
    with pytest.raises(ValueError, match="stale RMS owner"):
        energy._ledger(canonical, states, tuple(last))


def test_wrap_and_hostile_fresh_or_cap_refuse():
    class HostileFraction(F):
        def __ge__(self, other):
            pytest.fail("caller comparison invoked")

    for name in ("fresh_radius", "switch_cap", "remainder_cap"):
        for value in (True, 0.5, -1, HostileFraction(1, 2)):
            with pytest.raises(ValueError, match="exact nonnegative"):
                energy.compare(**{name: value})
    with pytest.raises(energy.wrap.WrapRefusal, match="square before relinearization"):
        energy.compare(fresh_radius=2**1200)
    for phase in energy.compare():
        for result, ssa in ((phase.ordinary, 7), (phase.delayed, 33)):
            assert [(c.ssa, c.towers) for c in result.trace if c.state.startswith("predivision")] == [(ssa, 54)]
