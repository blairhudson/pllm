from dataclasses import replace
from fractions import Fraction as F
from math import prod

import pytest

from examples.benchmarks import openfhe_q54_execution_error_reciprocal as bound


@pytest.fixture(scope="module")
def replay():
    return bound.base.generated_replay()


def test_both_ordered_hybrid_digits_are_bounded():
    first, second = bound._digit_noise((27, 1))
    modulus_p = prod(bound.base.P_BASIS)
    max_prime = 2**43
    coeff_to_root_l2 = 39 * bound.base.N**2
    assert first == F(27 * prod(bound.U._Q24_MODULI) * max_prime**3 * coeff_to_root_l2, modulus_p)
    assert second == F(max_prime * coeff_to_root_l2, modulus_p)
    lift = 20 * bound.base.N * (1 + bound.base.S)
    assert bound._switch_l2() == (first + second + lift) / bound.base.D**2
    for wrong in ((27,), (1,), (28,), (1, 27), (27, 2)):
        with pytest.raises(ValueError, match="both ordered"):
            bound._digit_noise(wrong)


def test_q28_charges_all_42_physical_uses_and_refuses_missing_substep(replay):
    expected = [(104, 0), (106, 0), (107, 0), (109, 0), (109, 1), (109, 2), (109, 3)]
    routed = ((0, 8, 16, 24), (4, 20), (0, 16), (12,), (8,), (4,), (0,))
    for head in replay.heads:
        switches = bound._window_switches(head)
        assert [(site.site, site.substep) for site in switches] == expected
        assert tuple(tuple(sorted(site.offsets)) for site in switches) == routed
        assert {(site.rotation, site.key_index, site.towers, site.degree) for site in switches} == {(4, 625, 28, 2)}
    head = replay.heads[-1]
    nodes = tuple(replace(node, rotations=node.rotations[:-1]) if node.ssa == 109 else node
                  for node in head.reciprocal)
    stripped = replace(head, reciprocal=nodes)
    with pytest.raises(ValueError, match="physical switch order"):
        bound._window_switches(stripped)
    with pytest.raises(ValueError, match="differs from trusted"):
        bound.conditional_rows(replace(replay, heads=(*replay.heads[:-1], stripped)))


def test_two_separate_drops_and_overlapping_fork_owners(replay):
    for program in replay.programs:
        events = tuple(bound._allocation_events(program, True))
        by_id = {event.event: event for event in events}
        assert {i for i in (*range(103, 111), bound.W_FORK)
                if by_id[i].allocated != by_id[i].resident} == {110, bound.W_FORK}
        assert by_id[103].allocated == by_id[103].resident == 28
        assert by_id[109].chain_overlap == 28
        fork = by_id[bound.W_FORK]
        assert (fork.dependencies, fork.allocated, fork.resident) == ((103,), 28, 27)
        assert by_id[126].dependencies == (bound.W_FORK, 2)
        quote = bound._quote(events, bound.U.SCORE_TOWERS)
        # KV 43+24, sibling 43, SSA110/Q27, original W/Q28, and new W/Q28.
        assert quote.fork_towers == 43 + 24 + 43 + 27 + 28 + 28 == 193
        without_fork = tuple(event for event in events if event.event != bound.W_FORK)
        with pytest.raises(ValueError, match="retired allocation dependency"):
            bound._quote(without_fork, bound.U.SCORE_TOWERS)

    for early, delayed in bound._liveness(replay):
        assert [head.peak_towers for head in early] == [412, 389]
        assert [head.peak_with_chain_overlap for head in delayed] == [412, 389]
        assert [head.peak_values for head in delayed] == [12, 12]
        assert [head.window_towers for head in delayed] == [222, 199]
        assert [head.value_product_towers for head in delayed] == [184, 161]


def test_no_wrap_strict_boundary_and_invalid_radii_refuse(replay):
    floor = prod(bound.U._Q24_MODULI)
    scale = 2 * bound._COEFF_SCALE_LIMIT
    bound._centered(F(floor - 1, scale))
    with pytest.raises(ValueError, match="centered-wrap"):
        bound._centered(F(floor, scale))
    with pytest.raises(ValueError, match="centered-wrap"):
        bound.conditional_rows(replay, floor)
    for bad in (0.0, False, -1, float("nan"), "verified"):
        with pytest.raises(ValueError, match="exact nonnegative"):
            bound.conditional_rows(replay, bad)
        with pytest.raises(ValueError, match="exact SSA101"):
            bound.conditional_rows(replay, alignment_l2=bad)


def test_residual_bounds_and_adjacent_alignment_threshold(replay):
    upper = bound.base._ceil_units
    target, unit = bound.U.UPSTREAM_L2, bound.base.UNIT
    early = bound.conditional_rows(replay, delayed=False)
    delayed = bound.conditional_rows(replay)
    assert max(early) > max(delayed) > target
    assert upper(max(early)) == 40067369990
    assert list(map(upper, delayed)) == [
        430961114, 430961837, 430960163, 430959476, 2920551293, 2774062615,
    ]
    exact_align = bound.conditional_rows(replay, alignment_l2=0)
    assert upper(max(exact_align)) == 873121197
    alignment_cap = 3797876 * unit
    assert max(bound.conditional_rows(replay, alignment_l2=alignment_cap)) <= target
    assert max(bound.conditional_rows(replay, alignment_l2=alignment_cap + unit)) > target
    input_cap = 1228256 * unit
    assert max(bound.conditional_rows(replay, input_cap, alignment_l2=0)) <= target
    assert max(bound.conditional_rows(replay, input_cap + unit, alignment_l2=0)) > target
