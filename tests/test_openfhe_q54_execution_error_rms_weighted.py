from dataclasses import replace
from fractions import Fraction as F
from random import Random

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_weighted as weighted


@pytest.fixture(scope="module")
def graph():
    return weighted.events._graphs()[0]


@pytest.fixture(scope="module")
def geometry():
    slots = weighted.roots._slot_roots(weighted.N)
    return slots, weighted._geometry(4)


def test_odd_root_indices_and_physical_wrap(geometry):
    slots, (destinations, supports, weights) = geometry
    for j in (0, 1348, 63460, 65535):
        t = pow(5, j, 262144) // 2
        assert slots[j] == t
        assert 2 * (weighted.N - 1 - t) + 1 == 262144 - pow(5, j, 262144)
    index = destinations.index(63460)
    support = supports[index]
    assert len(set(support)) == 896 and 0 in support
    assert support[np.where(support == 0)[0][0] - 1] == 65536 - 4096 + 4 * 895
    v = weighted.U._generated_composition_operands()[0]
    feature = 63460 % 4096 // 32
    logical = support % 4096 // 4
    assert np.array_equal(weights[index], np.abs(v[2][2][0][feature, logical] * v[1][logical]))


def test_majorant_checks_both_root_indices(monkeypatch):
    n, scale = weighted.N, weighted.lift.S
    slots = weighted.roots._slot_roots(n)
    root = slots[63460]
    real, imag = [0] * n, [0] * n
    real[root], imag[n - 1 - root] = scale, 2 * scale
    monkeypatch.setattr(weighted.lift, "transform", lambda *_: (real, imag))
    low, high = weighted._centered_roots((0,) * n, 17, slots)
    assert low[63460] < 2 * scale < high[63460]
    assert max(high) == high[63460]


def test_weighted_rounding_encloses_exact_integer_square_sum():
    words = [2**60 + 1 - 257 * j for j in range(896)]
    support = np.arange(896)[None, :]
    h = np.arange(896)[None, :] % 137
    lo, _ = weighted._weighted_squared(words, support, h / 2**17, upper=False)
    hi, _ = weighted._weighted_squared(words, support, h / 2**17, upper=True)
    exact = F(sum((a * int(b))**2 for a, b in zip(words, h[0], strict=True)), (2**17 * weighted.lift.S)**2)
    assert lo < exact < hi


@pytest.mark.parametrize("words", [(), (True,), (np.int64(1),), (-1,), (17,)])
@pytest.mark.parametrize("component", [0, 1])
def test_rejects_noncanonical_residues(words, component, graph):
    bad = words + (0,) * (weighted.N - 1) if words else words
    site = replace(weighted._site(graph, 0, bad, component=component), prime=17)
    with pytest.raises(ValueError, match="noncanonical weighted RMS"):
        if component == 0:
            weighted._c0_bound(site, ())
        else:
            weighted._bound(site, (), ((), (), ()))


def test_stream_rejects_missing_reordered_and_misbound_sites(graph, monkeypatch):
    inputs = tuple(weighted._site(graph, k, (), component=component)
                   for k in range(34) for component in (0, 1))
    monkeypatch.setattr(weighted, "_c0_bound", lambda *_: weighted.RootBound(F(0), F(0)))
    monkeypatch.setattr(
        weighted, "_bound", lambda *_: weighted.Bound(F(0), F(0), F(0), F(0), 4)
    )
    first = inputs[0]
    good = weighted._check_phase(graph, iter(inputs), (), ())
    assert len(good) == 34
    good[0].c0.root_upper._numerator = 1000
    assert not good[0].passes and good[0].c1.passes
    assert weighted._check_phase(graph, iter(inputs), (), ())[0].passes
    for bad in (inputs[:-1], inputs[1:], (first, *inputs[2:]), (*inputs, first),
                (inputs[1], first, *inputs[2:]), (first, first, *inputs[2:]),
                (first, inputs[3], inputs[2], inputs[1], *inputs[4:]),
                (replace(first, component=False), *inputs[1:]),
                (replace(first, phase=(1, 5)), *inputs[1:]),
                (replace(first, ordinal=True), *inputs[1:]),
                (replace(first, event=replace(first.event, stage="other")), *inputs[1:]),
                (replace(first, event=replace(first.event, target_scale=F(1))), *inputs[1:]),
                (replace(first, prime=first.prime + 2), *inputs[1:]),
                (replace(first, stage="pre-scalar"), *inputs[1:])):
        with pytest.raises(ValueError, match="site binding"):
            weighted._check_phase(graph, iter(bad), (), ())

    def wrong_first():
        yield inputs[1]
        pytest.fail("consumed another limb after a failed binding")

    with pytest.raises(ValueError, match="site binding"):
        weighted._check_phase(graph, wrong_first(), (), ())


def test_single_monomial_enclosure_and_repeated_result_isolation(graph):
    expected = graph.events[0].prime
    constant = expected // 3
    residues = (constant,) + (0,) * (weighted.N - 1)
    geometry = ((4,), np.asarray([[0]]), np.asarray([[1 / 2**17]]))
    site = weighted._site(graph, 0, residues)
    # A constant polynomial has the same exact value at every root.
    exact = F(constant, expected)
    bound = weighted._bound(site, (0,), geometry)
    weighted_square = (exact / 2**17)**2
    assert bound.root_lower <= exact <= bound.root_upper
    assert bound.weighted_lower_squared <= weighted_square <= bound.weighted_upper_squared
    reference = bound.root_upper.as_integer_ratio()
    bound.root_upper._numerator = 0
    assert weighted._bound(site, (0,), geometry).root_upper == F(*reference)


def test_pilot_emits_post_scalar_residues_at_the_bound_site(graph, monkeypatch):
    monkeypatch.setattr(weighted, "N", 5)
    c0, c1 = (s for s in weighted._pilot(graph) if s.ordinal == 11)
    assert (c0.component, c1.component) == (0, 1) and c0.residues != c1.residues
    for site, offset in ((c0, weighted.C0_SEED_OFFSET), (c1, 0)):
        assert site.event.ssa == 44 and site.event.edge == "left" and site.event.scalar is not None
        rng = Random(54 + 6 * 44 + 11 + offset)
        assert site.residues == tuple(rng.randrange(site.prime) * site.event.scalar % site.prime for _ in range(5))


def test_concentrated_and_centered_wave_discriminate_the_gates(graph, geometry):
    slots, (destinations, supports, weights) = geometry
    assert graph.events[0].ssa == 33
    prime = graph.events[0].prime
    concentrated = weighted._concentrated(prime, slots, destinations.index(1348), supports, weights)
    high_weight = weighted._bound(weighted._site(graph, 0, concentrated), slots, geometry[1])
    assert high_weight.root_upper < 491
    assert high_weight.weighted_lower_squared > 40**2 and not high_weight.passes
    wave = tuple(w % prime for w in weighted.reciprocal._centered_wave(prime, weighted.N))
    high_root = weighted._bound(weighted._site(graph, 0, wave), slots, geometry[1])
    assert high_root.root_lower > 655
    assert high_root.weighted_upper_squared < 10**2 and not high_root.passes
    c0_wave = weighted._c0_bound(weighted._site(graph, 0, wave, component=0), slots)
    passing_c1 = weighted._bound(weighted._pilot_component(graph, 0, 1), slots, geometry[1])
    assert c0_wave.root_lower > 655 and passing_c1.passes
    assert not weighted.DropBound(c0_wave, passing_c1).passes
    reference = high_root.root_upper.as_integer_ratio()
    high_weight.root_upper._numerator = 0
    assert high_root.root_upper == F(*reference)
