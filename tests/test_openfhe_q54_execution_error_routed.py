from dataclasses import replace
from fractions import Fraction as F
from math import ceil, pi, prod, sin

import pytest

from examples.benchmarks import openfhe_q54_execution_error_routed as routed


@pytest.fixture(scope="module")
def replay():
    return routed.base.generated_replay()


def test_q32_head_radii_match_independent_replica_sum(replay):
    radii = routed.head_radii(replay)
    assert type(radii) is tuple and len(radii) == 6
    assert all(type(head) is tuple and len(head) == 4096 and head == radii[0] for head in radii)
    assert all(type(radius) is int and radius >= 0 for radius in radii[0])
    public = routed.parameters.public_profile()
    scale = public.scale(32)
    q = [p for p, _ in public.q]
    assert routed._digit_cap(public) == F(
        39 * routed.N**2 * (27 * prod(q[:27]) + 5 * prod(q[27:32])), prod(routed.lift.P_BASIS))
    offsets = (0, 8, 16, 24, 4, 20, 0, 16, 12, 8, 4, 0)
    for slot in (0, 1, 4094, 4095):
        def point(j):
            exponent = pow(5, j % 65536, 2 * routed.N)
            r = min(exponent, 2 * routed.N - exponent)
            assert exponent % 4 == 1
            envelope = F(637, 1000) if r <= 1024 else F(1)
            bias = 10 * ceil(envelope * routed.N / r)
            assert bias >= 10 / sin(pi * r / (2 * routed.N))
            return ceil(routed.Q50 * (4097 * (1600 + bias) + F(65, 1000)) / scale)

        assert radii[0][slot] == max(sum(point(slot + 4096 * replica + offset) for offset in offsets)
                                     for replica in range(16))
    peak = F(max(radii[0]), routed.Q50)
    assert max(radii[0]) == 2650160000625
    assert ceil(peak * 10**12) == 2353814922
    assert peak > 12 * (4097 * 1600 + F(65, 1000)) / scale  # unsigned bias is mandatory
    with pytest.raises(ValueError, match="ordered basis"):
        routed._digit_cap(public._replace(p=(public.p[1], public.p[0], *public.p[2:])))


def test_fold_routes_before_replica_max_with_positive_wrapped_offsets(replay):
    _, switches = routed._heads(replay)[0]
    point = [0] * 65536
    point[0] = 10
    point[4096 + 8] = 13
    points = (point,) * len(switches)
    radii = routed._fold_radii(points, switches, 4096)
    assert radii[0] == 30  # three offset-zero occurrences; offset-eight spike is in another replica
    assert radii[-24] == 10  # physical orbit wraps in the positive direction
    assert radii[24] == 0
    with pytest.raises(ValueError, match="replica"):
        routed._fold_radii((point[:-4096], *points[1:]), switches, 4096)
    with pytest.raises(ValueError, match="replica"):
        routed._fold_radii(points, switches, 8192)


@pytest.mark.parametrize("failure", ("repeat offset", "repeat substep", "wrong degree", "zero towers",
                                     "wrong rotation", "missing switch"))
def test_malformed_physical_schedule_refuses(replay, failure):
    _, switches = routed._heads(replay)[0]
    if failure == "repeat offset":
        switches = (replace(switches[0], offsets=(0, 8, 16, 16)), *switches[1:])
    elif failure == "repeat substep":
        switches = (*switches[:-1], replace(switches[-1], substep=2))
    elif failure == "wrong degree":
        switches = (replace(switches[0], degree=2), *switches[1:])
    elif failure == "zero towers":
        switches = (replace(switches[0], towers=0), *switches[1:])
    elif failure == "wrong rotation":
        switches = (replace(switches[0], rotation=-4), *switches[1:])
    else:
        switches = switches[:-1]
    with pytest.raises(ValueError, match="schedule"):
        routed._fold_radii(((0,) * 65536,) * len(switches), switches, 4096)


def test_post_automorphism_mapping_is_negacyclic_and_uses_correct_index():
    size, prime = 32, 97
    words = tuple(range(size))
    expected = [0] * size
    for src, word in enumerate(words):
        exponent = 625 * src % (2 * size)
        expected[exponent % size] = (-word if exponent >= size else word) % prime
    mapping = routed._automorphism(size, 625)
    assert tuple(routed._after_automorphism(words, prime, mapping)) == tuple(expected)
    assert tuple(expected) != tuple(words[source] for source, _ in mapping)
    for bad in (0, -625, 5, 625.0):
        with pytest.raises(ValueError, match="automorphism"):
            routed._automorphism(size, bad)


def test_centered_tail_controls_check_basis_components_and_cap(monkeypatch):
    size = 32
    basis = routed.lift.P_BASIS
    plan = routed.lift.transform_plan(size, len(basis))
    mapping = routed._automorphism(size, 625)
    seen = []

    def towers(seed):
        seen.append(seed)
        # Force every unsigned CRT summand to floor to zero or near 1/p.
        # Centering by ten must happen exactly once; zero residues are legal.
        for p in basis:
            out = (0,) * size if seed == 643 else (prod(basis) // p % p,) + (0,) * (size - 1)
            yield p, iter(out)

    monkeypatch.setattr(routed.lift, "synthetic_towers", towers)
    # All-zero towers still produce the negative all-ones bias. A tiny
    # positive residue sum at coefficient zero stays within this enclosure.
    lo_b, hi_b = routed._centered_tail(size, basis, "B", 0, mapping, plan)
    lo_a, hi_a = routed._centered_tail(size, basis, "A", 1, mapping, plan)
    assert lo_b <= lo_a <= hi_a and lo_b <= hi_b and seen == [643, 644]
    assert lo_b > 10 * routed.Q50
    with pytest.raises(ValueError, match="component"):
        routed._centered_tail(size, basis, "A", 0, mapping, plan)
    for bad in ((), tuple(reversed(basis))):
        with pytest.raises(ValueError, match="P basis"):
            routed._centered_tail(size, bad, "B", 0, mapping, plan)
    near_cap = routed.CENTERED_CAP * routed.Q50
    for lo, hi, verdict in ((near_cap - 1, near_cap, "fit"),
                            (near_cap, near_cap + 1, "unresolved refusal"),
                            (near_cap + 1, near_cap + 2, "definite rejection")):
        assert routed.TailBound(4, 0, 76, 0, "B", lo, hi).verdict == verdict


def test_generated_tail_iteration_orders_all_physical_sites_and_components(replay, monkeypatch):
    calls = []

    def tail(size, basis, component, stream, mapping, plan):
        calls.append((component, stream))
        assert len(mapping) == size and basis == routed.lift.P_BASIS
        return 0, 10

    monkeypatch.setattr(routed, "_centered_tail", tail)
    results = routed.generated_tails(replay)
    assert not calls
    first = next(results)
    assert calls == [("B", 0)]
    assert tuple((t.prefix, t.head, t.site, t.substep, t.component) for t in (first, *results)) == tuple(
        (prefix, head, site, substep, component)
        for prefix in (4, 5, 6) for head in (0, 1)
        for site, substep in ((76, 0), (78, 0), (79, 0), (81, 0), (81, 1), (81, 2), (81, 3))
        for component in ("B", "A"))
    assert calls == [(("B", "A")[i % 2], i) for i in range(84)]


def _tail_bounds(heads, b, a):
    return tuple(routed.TailBound(head.phase.prefix, head.index, s.site, s.substep, component, 0, upper)
                 for head, switches in heads for s in switches
                 for component, upper in (("B", b), ("A", a)))


@pytest.mark.parametrize("defect", ("missing", "reordered", "mixed head", "wrong substep", "swapped components",
                                    "duplicate", "extra", "inverted interval", "wrong type", "deleted field"))
def test_generated_radii_refuse_before_composing(replay, monkeypatch, defect):
    heads = routed._heads(replay)
    tails = list(_tail_bounds(heads, routed.Q50, 2 * routed.Q50))
    if defect == "missing":
        tails.pop()
    elif defect == "reordered":
        tails[:4] = tails[2:4] + tails[:2]
    elif defect == "mixed head":
        tails[0] = tails[14]
    elif defect == "wrong substep":
        tails[8] = replace(tails[8], substep=0)
    elif defect == "swapped components":
        tails[:2] = tails[1::-1]
    elif defect == "duplicate":
        tails[1] = tails[0]
    elif defect == "extra":
        tails.append(tails[-1])
    elif defect == "inverted interval":
        tails[-1] = replace(tails[-1], lower_q50=tails[-1].upper_q50 + 1)
    elif defect == "deleted field":
        del tails[-1].__dict__["upper_q50"]
    else:
        tails[-1] = replace(tails[-1], upper_q50=True)

    monkeypatch.setattr(routed, "_generated_tails", lambda _: iter(tails))

    def unpublished(*args):
        pytest.fail("started composition before validating all 84 tail components")

    monkeypatch.setattr(routed, "_point_radii", unpublished)
    with pytest.raises(ValueError, match="coverage|enclosure"):
        routed.generated_head_radii(replay)


@pytest.mark.parametrize("mutation", ("recycle", "at EOF"))
def test_ordered_tail_snapshots_survive_producer_mutation(replay, monkeypatch, mutation):
    heads = routed._heads(replay)
    max_b, max_a = 1600 * routed.Q50, 1601 * routed.Q50
    reference = tuple(replace(bound, upper_q50=0) if bound.substep == 3 else bound
                      for bound in _tail_bounds(heads, max_b, max_a))
    monkeypatch.setattr(routed, "_generated_tails", lambda _: iter(reference))
    fresh = routed.generated_head_radii(replay)
    assert (fresh.max_b_q50, fresh.max_a_q50) == (max_b, max_a)
    assert all(max(local) < max(global_bound)
               for local, global_bound in zip(fresh.per_switch, fresh.worst_global, strict=True))

    originals = tuple(replace(bound) for bound in reference)

    def mutating_stream(_):
        if mutation == "recycle":
            reused = replace(originals[0])
            for bound in originals:
                reused.__dict__.update(bound.__dict__)
                yield reused
        else:
            yield from originals
            for bound in originals:
                bound.__dict__.update(upper_q50=0, component="A")

    monkeypatch.setattr(routed, "_generated_tails", mutating_stream)
    detached = routed.generated_head_radii(replay)
    assert detached.tails == reference
    assert len({id(bound) for bound in detached.tails}) == 84
    assert all(snapshot is not original for snapshot, original in zip(detached.tails, originals, strict=True))
    assert (detached.max_b_q50, detached.max_a_q50) == (max_b, max_a)
    assert detached.per_switch == fresh.per_switch
    assert detached.worst_global == fresh.worst_global


def test_zero_centered_tails_keep_both_unsigned_biases_and_digit():
    scale, digit = F(47, 8), F(3, 35)
    radius = routed._point_radii(0, 0, digit, scale)
    for slot in (0, 2, 4095):
        bias = routed._bias_radii()[slot]
        assert radius[slot] == ceil(routed.Q50 * (4097 * bias + digit) / scale)
        assert radius[slot] > ceil(routed.Q50 * digit / scale)
    b_only = routed._point_radii(routed.Q50, 0, digit, scale)[0]
    a_only = routed._point_radii(0, routed.Q50, digit, scale)[0]
    assert abs((b_only - radius[0]) - routed.Q50 / scale) < 1
    assert abs((a_only - radius[0]) - 4096 * routed.Q50 / scale) < 1


def test_uniform_observed_caps_recover_fixed_comparison(replay):
    heads = routed._heads(replay)
    cap = 1600 * routed.Q50
    tails = _tail_bounds(heads, cap, cap)
    scale = routed.parameters.public_profile().scale(32)
    generated = routed._compose_generated(heads, iter(tails), routed.KEY_CAP, scale)
    assert generated.per_switch == generated.worst_global == routed.head_radii(replay)
    assert generated.tails == tails and generated.max_b_q50 == generated.max_a_q50 == cap


def test_generated_radii_use_each_upper_once_and_keep_worst_global_control(replay, monkeypatch):
    calls = []

    def tail(size, basis, component, stream, mapping, plan):
        calls.append(stream)
        return 0, (stream + 1) * routed.Q50 + stream

    monkeypatch.setattr(routed, "_centered_tail", tail)
    generated = routed.generated_head_radii(replay)
    assert calls == list(range(84))  # same transforms serve both comparison arms
    assert (generated.max_b_q50, generated.max_a_q50) == (83 * routed.Q50 + 82, 84 * routed.Q50 + 83)
    assert all(local < global_bound
               for local_head, global_head in zip(generated.per_switch, generated.worst_global, strict=True)
               for local, global_bound in zip(local_head, global_head, strict=True))
    public = routed.parameters.public_profile()
    scale, digit = public.scale(32), routed._digit_cap(public)
    offsets = ((0, 8, 16, 24), (4, 20), (0, 16), (12,), (8,), (4,), (0,))

    def expected(head, slot):
        def point(j, site):
            exponent = pow(5, j % 65536, 2 * routed.N)
            r = min(exponent, 2 * routed.N - exponent)
            c = F(637, 1000) if r <= 1024 else F(1)
            bias = 10 * ceil(c * routed.N / r)
            index = 14 * head + 2 * site
            b = F(index + 1) + F(index, routed.Q50)
            a = F(index + 2) + F(index + 1, routed.Q50)
            return ceil(routed.Q50 * (b + bias + 4096 * (a + bias) + digit) / scale)

        return max(sum(point(slot + 4096 * replica + offset, site)
                       for site, routes in enumerate(offsets) for offset in routes)
                   for replica in range(16))

    for head, slot in ((0, 0), (1, 4072), (5, 4095)):
        assert generated.per_switch[head][slot] == expected(head, slot)
