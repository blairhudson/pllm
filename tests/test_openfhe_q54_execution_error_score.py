from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import prod
from struct import pack

import numpy as np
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


def test_pinned_cubic_charges_and_refusals(monkeypatch):
    public = window.parameters.public_profile()
    charges = score._cubic_parameters(public, 500)
    q = [prime for prime, _ in public.q]
    p = prod(prime for prime, _ in public.p)
    a36, a35, a34 = (public.scale(n) for n in (36, 35, 34))
    assert score._ADD_WORDS == (4398116429269, 4398116429269, -1506863023333, 2891250972357)
    assert charges.add_one == score._fixed(abs(F(4398116429269) / a36 - 1))[1] > 0
    assert charges.add_pair == score._fixed(abs(F(1384387949024) / a35 - score._C))[1] > 0
    assert charges.align_drift == score._fixed(4398116429269 * a36 / (q[35] * a35) - 1)
    assert charges.square_drift == score._fixed(a36**2 / (q[35] * a35) - 1)
    assert charges.product_drift == score._fixed(a35**2 / (q[34] * a34) - 1)
    rounding_numerator = 131072 // 2 + 4096 * 500
    assert charges.align_round == score._fixed(rounding_numerator / a35)[1]
    for towers, scale, bound in ((36, a35, charges.square_noise), (35, a34, charges.product_noise)):
        gadget = F(39 * 131072**2 * (27 * prod(q[:27]) + (towers - 27) * prod(q[27:towers])), p)
        expected = (20 * 131072 * 4097 + gadget) / (q[towers - 1] * scale) + rounding_numerator / scale
        assert bound == score._fixed(expected)[1]

    for mode in (False, 500.0, F(500), "zero"):
        with pytest.raises(ValueError, match="generic or centered C500"):
            score._cubic_parameters(public, mode)
    with pytest.raises(ValueError, match="unchecked pinned"):
        score._cubic_parameters(public._replace(q=public.q[::-1]), 500)
    with pytest.raises(ValueError, match="routed Q36 switch arm"):
        score._slot_bounds(window._clear_heads()[0], False, charges)
    monkeypatch.setattr(score, "_ADD_WORDS", (4398116429269, 4398116429269, 1506863023333, 2891250972357))
    with pytest.raises(ValueError, match="encoder words or signed gains"):
        score._cubic_parameters(public, 500)


def test_cubic_perturbations_preserve_shared_source_cancellation():
    # Deliberately magnify every charge and use x=0 for exact opposite
    # first-order responses at SSA75. Exercise both signs of each injection.
    d, f, g, u, v, align, square, last = (F(1, 2**i) for i in (20, 21, 20, 22, 19, 22, 21, 20))
    charges = score.CubicCharges(
        int(d * Q), int(f * Q), score._fixed(g), score._fixed(-u), score._fixed(v),
        int(align * Q), int(square * Q), int(last * Q),
    )
    own, shifted = F(1, 128), F(1, 2**18)
    c = score._C
    bounds = score._slot(*map(score._fixed, (1, 0, c, 1)), int(own * Q), int(shifted * Q),
                         0, (0, 0), charges)
    assert 0 < bounds.cubic_charge and bounds.coupled75 < bounds.separate75 / 20
    for s, t, err, ea, eb, ec, ef in product((-1, 1), repeat=7):
        x = -s * own - t * shifted
        a = (1 + g) * (x + 1 + 2 * err * d) + ea * align
        b = (1 - u) * (x + err * d)**2 + square * eb + c + f * ef
        cubic = (1 + v) * a * b + last * ec
        assert abs(cubic - (x + 1) * (x**2 + c)) <= F(bounds.cubic_charge, Q)
        assert abs(cubic - c) <= F(bounds.e68, Q)
        assert abs(cubic**2 - c**2) <= F(bounds.squared68, Q)
        assert abs((1 + s * own)**2 * cubic**2 - c**2) <= F(bounds.coupled75, Q)


def test_generated_cubic_charges_reach_all_six_suffix_rows():
    generic, centered = score._charged_rows(window._clear_heads())
    assert (generic[0], centered[0]) == ("generic", 500)
    assert 0 < F(centered[1], Q) < F(3361, 10**9) < F(generic[1], Q)
    assert 10353581013 < score.base._ceil_units(F(centered[2], Q)) < score.base._ceil_units(F(generic[2], Q))
    assert all(c < g < window.GATE for c, g in zip(centered[3], generic[3], strict=True))
    assert tuple(map(score.base._ceil_units, centered[3])) == (
        500094705, 500095427, 500093754, 500093066, 960666235, 928425784,
    )
    assert tuple(map(score.base._ceil_units, generic[3])) == (
        512046451, 512047174, 512045500, 512044813, 970026192, 937829966,
    )


def _physical_row(expected, radii):
    prefix = score.prefix
    active = np.tile(np.frombuffer(expected.active, np.bool_), prefix.ORBIT // prefix.PERIOD)
    return prefix.HeadRadius(expected.prefix, expected.index, sha256(expected.program).hexdigest(),
                             radii.tobytes(), float(radii[active].max()), float(radii[~active].max()), 0)


def test_physical_prefix_binding_snapshot_and_refusals(monkeypatch):
    prefix = score.prefix
    expected = prefix._clear_heads()[0]
    clear = window._clear_heads()[0]
    radii = np.zeros(prefix.ORBIT, dtype="<f8")
    padding = np.flatnonzero(~np.frombuffer(expected.active, np.bool_))[0]
    radii[padding] = np.nextafter(2.0 / Q, np.inf)
    row = _physical_row(expected, radii)
    units = score._bound_prefix_radii(clear, expected, row)
    assert units[padding] == sum(units) == 3
    radii.fill(1)
    assert row.slots()[padding] < 3 / Q and units[padding] == 3
    with pytest.raises(ValueError):
        row.slots()[padding] = 0

    for row_change, match in (
        ({"head": True}, "phase/head"),
        ({"head": 1}, "phase/head"),
        ({"prefix": 5}, "phase/head"),
        ({"packed_sha256": "0" * 64}, "packed digest"),
        ({"radii54": row.radii54[::-1]}, "radius"),
        ({"radii54": row.radii54[:8]}, "full physical"),
        ({"radii54": bytearray(row.radii54)}, "immutable"),
        ({"padding_max": 0.0}, "summary"),
    ):
        with pytest.raises(ValueError, match=match):
            score._bound_prefix_radii(clear, expected, replace(row, **row_change))
    for rejected in (np.nan, np.inf, -1.0):
        radii[padding] = rejected
        with pytest.raises(ValueError, match="invalid physical SSA54 radius"):
            score._bound_prefix_radii(clear, expected, _physical_row(expected, radii))
    with pytest.raises(ValueError, match="SSA54 prefix clear cut or level"):
        score._bound_prefix_radii(clear, replace(expected, levels=expected.levels[:-1] + (35,)), row)
    monkeypatch.setattr(score.U, "_DELAYED_VALUE_ORDER", score.U._DELAYED_VALUE_ORDER[::-1])
    with pytest.raises(ValueError, match="score execution order"):
        score._bound_prefix_radii(clear, expected, row)


def test_physical_coupling_routes_positive_padding_spikes_before_replica_maxima():
    prefix = score.prefix
    clear = window._clear_heads()[0]
    expected = prefix._clear_heads()[0]
    active = np.frombuffer(expected.active, np.bool_)
    period, orbit = prefix.PERIOD, prefix.ORBIT
    j = next(j for j in range(period) if active[j] and not active[(j + 4) % period])
    target = j + (orbit - period)
    padding = (target + 4) % orbit
    own, incoming, bias = Q // 7, Q // 17, Q // 31
    radii, switches = [0] * orbit, [0] * orbit
    radii[j], radii[padding], switches[target] = own, incoming, bias
    charges = score._cubic_parameters(window.parameters.public_profile(), "generic")
    slots = score._couple_physical(clear, tuple(radii), tuple(switches), charges)
    z, x, y = (window._clear_fixed(clear.score[i])[j] for i in (0, 2, 3))
    k = score._fixed(8 * clear.coefficients[0])

    def bound(a, b):
        return score._slot(z, x, y, k, a, b, 0, (0, 0), charges)

    for field in ("e68", "squared54", "squared68", "coupled75", "cubic_charge"):
        assert getattr(slots[j], field) == max(getattr(bound(own, 0), field),
                                               getattr(bound(0, incoming + bias), field))
    assert slots[j].cubic_charge < bound(own, incoming + bias).cubic_charge
    assert slots[padding % period].squared54 > 0
    assert slots[(padding + 4) % period].squared54 == 0


def test_uniform_physical_radius_matches_existing_charged_score():
    clear = window._clear_heads()[0]
    charges = score._cubic_parameters(window.parameters.public_profile(), "generic")
    own = score._fixed(score.E54)[1]
    slots = score._couple_physical(clear, (own,) * score.prefix.ORBIT, score._physical_switch_radii(), charges)
    old = score._slot_bounds(clear, True, charges)
    assert tuple(replace(s, independent75=0) for s in slots) == tuple(
        replace(s, independent75=0) for s in old)


def test_c500_generated_prefix_projects_six_rows_and_refuses_impossible_bounds():
    prefix = score.prefix
    eager, delayed = prefix.compare(centered_cap=500)
    _, incoming = prefix.compare(centered_cap=500, query_radius=F(1, 4_000_000), key_radius=F(1, 4_000_000))
    expected_rows = (
        (522647244, 522647966, 522646293, 522645605, 980494588, 949265829),
        (523961955, 523962677, 523961004, 523960316, 981676412, 950558316),
        (802988691, 802989414, 802987740, 802987053, 1835478785, 1716163502),
    )
    for heads, n_pass, expected in zip((delayed, incoming, eager), (6, 6, 4), expected_rows, strict=True):
        report = score.project_prefix_radii(heads)
        assert score.E54 < report.e54_max
        assert 0 < report.e54_padding < report.e54_max
        assert 0 < report.cubic_max < report.e68_max < report.ssa75_max
        assert sum(row <= window.GATE for row in report.rows) == n_pass
        assert tuple(map(score.base._ceil_units, report.rows)) == expected

    with pytest.raises(ValueError, match="phase/head"):
        score.project_prefix_radii(delayed[::-1])
    # Finite, immutable full orbit, but too large for the checked suffix.
    radii = np.full(prefix.ORBIT, 1e60, dtype="<f8")
    impossible = _physical_row(prefix._clear_heads()[0], radii)
    with pytest.raises(ValueError, match="centered-wrap budget exceeded"):
        score.project_prefix_radii((impossible, *delayed[1:]))
