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
    radii = routed._fold_radii(point, switches, 4096)
    assert radii[0] == 30  # three offset-zero occurrences; offset-eight spike is in another replica
    assert radii[-24] == 10  # physical orbit wraps in the positive direction
    assert radii[24] == 0
    with pytest.raises(ValueError, match="replica"):
        routed._fold_radii(point[:-4096], switches, 4096)
    with pytest.raises(ValueError, match="replica"):
        routed._fold_radii(point, switches, 8192)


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
        routed._fold_radii((0,) * 65536, switches, 4096)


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
