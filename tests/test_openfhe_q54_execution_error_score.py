from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import prod
from struct import pack

import pytest

from examples.benchmarks import openfhe_q54_execution_error_score as score


window = score.window
Q = score.Q


def test_score_directional_bounds_enclose_exact_cut_polynomials():
    c = F(-0.34261572683415065) + F(0.6573842731658494)

    def cubic(x):
        return (x + 1) * (x * x + c)

    z, x, k = F(1, 4), F(3, 4), F(9)
    y = cubic(x)
    own, neighbor, switch = F(1, 32768), F(1, 65536), F(1, 16384)
    shifted = 7 * neighbor + switch
    bounds = score._slot(*map(window._fixed, (z, x, y, k)), int(own * Q),
                         int(shifted * Q), 0, window._fixed(8 * own))
    assert bounds.coupled75 < bounds.separate75
    for signs in product((-1, 1), repeat=9):
        local = signs[0] * own
        routes = local + sum(signs[1:8]) * neighbor + signs[-1] * switch
        perturbed = cubic(x - routes)
        assert abs(perturbed - y) <= F(bounds.e68, Q)
        assert abs((z + local)**2 - z**2) <= F(bounds.squared54, Q)
        assert abs(perturbed**2 - y**2) <= F(bounds.squared68, Q)
        assert abs(k * ((z + local)**2 * perturbed**2 - z**2 * y**2)) <= F(bounds.coupled75, Q)
    assert 0 < F(bounds.witness68, Q) <= abs(cubic(x - 8 * own) - y)


def test_shared_source_cancels_but_distinct_switch_has_first_order_response():
    # x=0, z=1 makes the two same-origin SSA75 slopes equal and opposite.
    c = F(-0.34261572683415065) + F(0.6573842731658494)
    own = Q // 32768
    boxes = tuple(map(window._fixed, (F(1), F(0), c, F(1))))
    shared = score._slot(*boxes, own, 0, 0, (0, 0))
    shifted = score._slot(*boxes, own, own, 0, (0, 0))
    assert 0 < shared.coupled75 < shared.separate75 / 100
    assert shifted.coupled75 > 100 * shared.coupled75


def test_pinned_digit_and_signed_full_orbit_routing():
    profile = window.parameters.public_profile()
    q = [prime for prime, _ in profile.q]
    expected = F(39 * 131072**2 * (27 * prod(q[:27]) + 9 * prod(q[27:36])),
                 prod(prime for prime, _ in profile.p))
    assert score._digit_bound(profile) == expected
    with pytest.raises(ValueError, match="unchecked pinned"):
        score._digit_bound(profile._replace(q=profile.q[::-1]))
    roots = score.residual._slot_roots(score.base.N)
    period = score.base.prior.SLOTS
    assert len(roots) == period * 16
    start = len(roots) - 4
    for j in (0, period // 2, period, start):
        for sign in (-1, 1):
            assert (sign * (2 * roots[j] + 1)) % (2 * score.base.N) == sign * pow(5, j, 2 * score.base.N) % (
                2 * score.base.N
            )
    point = [0] * len(roots)
    point[start], point[0], point[16] = 11, 7, 3
    folded = score._fold(point, roots, period)
    # Offsets for the seven distinct switch outputs in emission order.
    physical_offsets = [0, 8, 16, 24, 4, 20, 0, 16, 12, 8, 4, 0]
    for slot in (0, period // 2, period - 8, period - 4):
        expected = max(sum(point[(j + h) % len(roots)] for h in physical_offsets)
                       for j in range(slot, len(roots), period))
        assert folded[slot] == expected
    with pytest.raises(ValueError, match="direction"):
        score._fold(point, (roots[0], *roots[:0:-1]), period)
    with pytest.raises(ValueError, match="coverage"):
        score._fold(point[:-1], roots, period)


def test_score_refuses_wrong_graph_constant_level_order_and_physical_chain(monkeypatch):
    replay = score.base.generated_replay()
    records = tuple(score.U._audit_packed_wire(replay.programs[0], "score test"))
    levels = [0] * 54 + [36] * 11 + [35] * 3 + [34]
    order = score.U._DELAYED_VALUE_ORDER
    score._check_graph(records, levels, order)
    changed = list(records)
    changed[60 - 3] = pack("<HHH", 5, 59, 4)
    with pytest.raises(ValueError, match="graph"):
        score._check_graph(changed, levels, order)
    changed = list(records)
    changed[66 - 3] = changed[66 - 3][:6] + pack("<d", -0.3426157268341506)
    with pytest.raises(ValueError, match="constants"):
        score._check_graph(changed, levels, order)
    with pytest.raises(ValueError, match="levels"):
        score._check_graph(records, levels[:-1] + [35], order)
    with pytest.raises(ValueError, match="order"):
        score._check_graph(records, levels, tuple(reversed(order)))
    monkeypatch.setitem(score.U.ROTATION_CHAINS, 16, (-4,) * 4)
    with pytest.raises(ValueError, match="rotation sign"):
        score._check_graph(records, levels, order)


def test_generated_all_slots_discriminate_assumed_cut_and_route_bias():
    heads = window._clear_heads()
    assert [(h.phase.prefix, h.index) for h in heads] == list(product((4, 5, 6), range(2)))
    assert 2356135550 < score.base._ceil_units(F(max(score._switch_radii()), Q)) < 2356135560
    for head in heads:
        no_switch = score._slot_bounds(head, False)
        switched = score._slot_bounds(head, True)
        assert len(no_switch) == len(switched) == score.base.prior.SLOTS
        assert all(a.e68 <= b.e68 for a, b in zip(no_switch, switched, strict=True))
        assert len(set(score._switch_radii())) > 100
        for e68, witness, combined, separate, _ in score._summary(head, no_switch):
            assert score.E68 < F(witness, Q) <= F(e68, Q)
            assert F(e68 - witness, Q) < F(15, 10**9)
            assert 0 < combined <= separate
    with pytest.raises(ValueError, match="exact score switch mode"):
        score._slot_bounds(heads[0], 1)
    r = score.base.generated_replay()
    with pytest.raises(ValueError, match="trusted source and wire"):
        window._early_alignment_rows(replace(r, programs=()), heads, (), None, 0, (500, 500),
                                     slotwise=True, noise=window.EarlyNoise(F(0), F(0), 500, F(0)),
                                     score_switches=False)
