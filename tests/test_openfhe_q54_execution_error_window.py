from dataclasses import replace
from fractions import Fraction as F
from inspect import GEN_CREATED, getgeneratorstate
from itertools import product
from math import ceil, prod
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_window as window


Q = window.Q


def test_combination_cancels_only_within_component_and_charges_exact_square_gain():
    # clear75 = 1/2. Write the desired cancellation using an independently
    # derived gain: (a31/a32) * a32²/(q32*a31) = a32/q32.
    ratio = F(window.A32, window.Q32)
    ((factor, radius),) = window._factors(((Q // 2, Q // 2),))
    assert abs(F(factor, Q) - ratio) <= F(radius, Q)
    c0 = window._component((0, Q * 100, 0), (0, -Q * 100, 0), factor, radius)
    c1 = window._component((Q * 300, 0, 0), (-Q * 300, 0, 0), factor, radius)
    for secret in window.SECRETS:
        joint, separate, square = (F(value, Q) for value in window._effective(c0, c1, secret))
        independent = F(window.A31, secret) * window.GAIN94 * (
            F(100 + secret * 300, window.A32))**2
        assert independent <= square <= independent + F(1, Q)
        assert independent + (ratio - 1) * (300 + F(100, secret)) <= joint < F(1, 100)
        assert separate > 600


def test_component_interval_accounts_for_complex_coordinate_and_clear_uncertainty():
    factor, radius = window._factors(((-Q // 2, Q // 4),))[0]
    joint, separate, _ = window._component((Q, -Q, 10), (0, Q, 7), factor, radius)
    for clear in (-0.5, 0.25):
        t = float(2 * window.GAIN94 * F(window.A31, window.A32)) * clear
        assert abs(1j + (1 - 1j) * t) < joint / Q
    assert joint <= separate


def test_route_sign_replica_half_and_wrap_independent_integer_oracle():
    size, slots = window.base.N, window.base.prior.SLOTS
    roots = window.residual._slot_roots(size)
    assert size // (2 * slots) == 16
    assert set(roots).isdisjoint(size - 1 - root for root in roots)
    for j in (0, slots // 2 - 1, slots // 2, slots, 15 * slots, len(roots) - 4):
        for sign in (1, -1):
            index = roots[j] if sign == 1 else size - 1 - roots[j]
            assert 2 * index + 1 == sign * pow(5, j, 2 * size) % (2 * size)
            for h in window.ROUTES:
                root = roots[(j + h) % len(roots)]
                target = root if sign == 1 else size - 1 - root
                assert 2 * target + 1 == ((2 * index + 1) * pow(5, h, 2 * size)) % (2 * size)
    # Spread eight concentrated roots across ring wrap. Reducing j mod slots,
    # moving by 1 or 16 only, or averaging just the leading replica loses this maximum.
    values = [0] * len(roots)
    start = len(roots) - 12
    for h in range(0, 32, 4):
        values[(start + h) % len(roots)] = 240
    assert window._route_maximum(values) == (240, 240)
    values[(start + 4) % len(roots)] = 800
    assert window._route_maximum(values) == (800, 310)
    assert window._route_maximum(values[:slots])[1] < 310


def test_extrema_include_padding_conjugates_and_last_replica():
    head = window._clear_heads()[0]
    size, slots = window.base.N, window.base.prior.SLOTS
    active = np.tile(window.U._layout(head.phase.active_rows, head.phase.prefix)[1].ravel(),
                     slots // window.base.prior.STRIDE)
    start = size // 2 - slots
    active_slot = start + next(i for i in range(slots // 2, slots) if active[i])
    inactive_slot = start + next(i for i in range(slots // 2, slots) if not active[i])
    roots = window.residual._slot_roots(size)
    signed_r94 = [0] * size
    signed_r94[size - 1 - roots[active_slot]] = 100 * Q
    signed_r94[size - 1 - roots[inactive_slot]] = 700 * Q
    zeros = [0] * size
    zero = (zeros, zeros, 0)
    # Diagnostic artificial root values and uniform nonzero clear weights:
    # padding is still eligible for the extrema, regardless of the active mask.
    a = np.ones((2, slots), dtype="<f8")
    uniform = window.ClearHead(head.phase, head.index, head.x75, a.tobytes())
    metrics = window._measure(uniform, (zero, zero, zero, (signed_r94, zeros, 0)))[4096]
    assert (metrics.unweighted_active, metrics.unweighted_inactive) == (100 * Q, 700 * Q)
    assert metrics.point == 700 * Q
    assert metrics.mean == max(sum(signed_r94[size - 1 - roots[(j + h) % len(roots)]]
                                   for h in range(0, 32, 4)) // 8 for j in range(len(roots)))


def test_full_degree_directed_transform_contains_analytic_complex_remainder():
    size, modulus = window.base.N, window.Q33
    # A constant plus x^(N/2); all odd roots are exactly ±i for that term.
    coefficients = [0] * size
    coefficients[0], coefficients[size // 2] = -17, modulus // 3
    real, imag, error = window._eval_centered(coefficients, modulus)
    for k, (x, y) in enumerate(zip(real, imag, strict=True)):
        target_y = (-1 if k % 2 else 1) * coefficients[size // 2] * Q
        assert (x * modulus - coefficients[0] * Q)**2 + (y * modulus - target_y)**2 <= (error * modulus)**2
    coefficients[0] = modulus // 2 + 1
    with pytest.raises(ValueError, match="coefficient"):
        window._eval_centered(coefficients, modulus)


def test_regenerated_heads_and_directed_weight_endpoints():
    heads = window._clear_heads()
    assert [(h.phase.prefix, h.index) for h in heads] == [(p, h) for p in (4, 5, 6) for h in range(2)]
    for head in heads:
        lo, hi = window.residual._endpoints(head.x102, window.base.prior.SLOTS)
        assert np.array_equal(*np.split(lo, 2)) and np.array_equal(*np.split(hi, 2))
        weights = window._weights(window._clear_fixed(head.x102))
        assert max(weights) == Q
        samples = (lo + hi) / 2
        assert np.all(np.abs(samples) / max(np.abs(samples)) <= np.asarray(weights) / Q)
    with pytest.raises(ValueError, match="normalization"):
        window._weights(((0, 0),))


def test_concentrated_fixtures_discriminate_point_and_mean_budgets():
    head = window._clear_heads()[0]
    single = window._generated_head(head, 0, "single")[4096]
    cluster = window._generated_head(head, 0, "cluster")[4096]
    assert single.point > 410 * Q and single.mean < 200 * Q
    assert cluster.point > 410 * Q and cluster.mean > 200 * Q
    assert single.point < single.separate_point and cluster.mean < cluster.separate_mean
    assert 0 < single.nonlinear < Q and 0 < cluster.nonlinear < Q


def test_coupled_arm_uses_distinct_unit_gain_profile():
    assert abs(window.GAIN94 - 1) > window.base.DRIFT
    assert len(set(window.PRIMES.values())) == 9
    for q, prime in window.PRIMES.items():
        assert window.SCALES[q] ** 2 / (prime * window.SCALES[q - 1]) == 1
    assert window.SECRET == 4096 and window.GATE == F(1, 1000)


@pytest.mark.parametrize("arm", ["coupled75+94", "via69", "joint"])
def test_directed_remainders_enclose_independent_exact_eight_route_perturbations(arm):
    c73, c84, c85, c87, c88, c91, c92, c101 = window._clear_heads()[0].coefficients
    constants = c84, c85, c87, c88, c91, c92
    clear = [F(j + 1, 100) for j in range(8)]
    x74 = [F(2 * j + 1, 32) for j in range(8)]
    own75 = [F((-1) ** j * (j + 1), 7000) for j in range(8)]
    via69 = [8 * c73 * x74[j] * F(j + 3, 11000) for j in range(8)]
    d94 = F(-1, 6000) if arm != "via69" else F(0)
    errors = [a + b if arm == "joint" else a if arm == "coupled75+94" else b
              for a, b in zip(own75, via69, strict=True)]
    a, same, z, total = clear[0], errors[0], sum(clear), sum(errors)
    k = 64 * c101

    def factor(x):
        return ((c84 + c85 - x) * ((c84 - x) ** 2 + c87 + c88)
                * (((c84 - x) ** 2 + c87) ** 2 + c91 + c92)) ** 2

    b = factor(z)
    taylor = window._factor_taylor(window._fixed(z), constants)
    assert F(taylor[0][0], Q) <= b <= F(taylor[0][1], Q)
    linear_factor = tuple(F(edge, Q) * total for edge in taylor[1])
    linear_factor = min(linear_factor), max(linear_factor)
    change_factor = factor(z + total) - b
    numerator, nonlinear_factor, cross = (F(bound, Q) for bound in window._remainders(
        *(window._mag(window._fixed(v)) for v in (a, b, k)),
        window._mag(taylor[1]), tuple(map(window._mag, taylor[2:])),
        *(window._mag(window._fixed(v)) for v in (same, sum(map(abs, errors)), d94)),
    ))
    assert abs(k * b * same**2) <= numerator
    assert max(abs(k * a**2 * (change_factor - edge)) for edge in linear_factor) <= nonlinear_factor
    assert abs(k * (2 * a * same + same**2 + d94) * change_factor) <= cross
    expected = k * (((a + same)**2 + d94) * factor(z + total) - a**2 * b)
    linear = [k * (b * (2 * a * same + d94) + a**2 * edge) for edge in linear_factor]
    assert max(abs(expected - endpoint) for endpoint in linear) <= numerator + nonlinear_factor + cross
    assert cross > 0


def test_same_root_linear_combination_preserves_sign_and_complex_error():
    same = (Q // 4, Q // 4)
    t94 = (Q // 2, Q // 2)
    e75 = (Q // 16, -Q // 8, 2)
    e94 = (-Q // 32, Q // 16, 2)
    magnitude = window._combined_magnitude(window._weighted_complex(e75, same), window._weighted_complex(e94, t94))
    assert 0 < magnitude < 10


def test_coupled_bounds_keep_shifted_perturbations_on_inactive_roots(monkeypatch):
    head = window._clear_heads()[0]
    n = 64
    orbit = window.residual._slot_roots(n)
    monkeypatch.setattr(window.base, "N", n)
    monkeypatch.setattr(window.residual, "_slot_roots", lambda size: orbit)
    active = window.U._layout(head.phase.active_rows, head.phase.prefix)[1].ravel()
    target = next(j for j in range(len(orbit)) if not active[j])
    source = (target + 4) % len(orbit)
    # Inject only a known real SSA75 perturbation in the reflected orbit.
    # The chosen target is shifted-only: its numerator does not change.
    real = [0] * n
    real[n - 1 - orbit[source]] = Q
    zero = ([0] * n, [0] * n, 0)
    components = {}
    for site, parts in {69: (zero, zero), 75: ((real, zero[1], 0), zero), 94: (zero, zero)}.items():
        prime, _, sign = window._drop_parameters(site, None)
        components[site] = window.DropFixture(site, prime, sign, None, parts)
    _, c84, c85, c87, c88, c91, c92, c101 = head.coefficients
    a = F(1, 32)
    b = 8 * a

    def factor(x):
        square = (c84 - x)**2
        return ((c85 + c84 - x) * (square + c87 + c88) * ((square + c87)**2 + c91 + c92))**2

    volume = (2, window.base.prior.SLOTS)
    def constant(value):
        return np.full(volume, float(value), dtype="<f8").tobytes()

    head = window.ClearHead(head.phase, head.index, constant(a), constant(factor(b)), head.x74, constant(b),
                            head.coefficients)
    budget = window._coupled_measure(head, components, None)["coupled75+94"]
    change = abs(64 * c101 * a**2 * (factor(b - 1 / window.SCALES[32]) - factor(b)))
    assert 0 < change <= F(budget.inactive_point, Q)
    assert F(budget.point, Q) >= F(budget.mean, Q) > 0


@pytest.mark.parametrize("point,total", [(3, 0), (3, 2), (3, 5), (3, 12), (0, 12), (3, 20)])
def test_greedy_route_support_matches_exhaustive_allocation(point, total):
    weights = (2, 7, 0, 7)
    maximum = max(sum(w * e for w, e in zip(weights, errors, strict=True))
                  for errors in product(range(point + 1), repeat=len(weights)) if sum(errors) <= total)
    assert window._route_support((w * Q for w in weights), point * Q, total * Q) == maximum * Q


def test_suffix_joint_bound_encloses_exact_degree_15_perturbations():
    suffix = window._clear_heads()[0].suffix
    c112, c113, c115, c116, c119, c120, c123, c124 = suffix.constants

    def reciprocal(x):
        a = c112 - x
        b = a**2 + c115
        c = b**2 + c119
        d = c**2 + c123
        return (a + c113) * (b + c116) * (c + c120) * (d + c124)

    z = F(3, 4)
    value = F(1, 32)
    gains = tuple(F(j - 3, 16) for j in range(8))
    point = Q // 2048
    total = Q // 512
    clear_i = reciprocal(z)
    constant, slope, *higher = window._reciprocal_taylor(window._fixed(z), suffix.constants)
    assert F(constant[0], Q) <= clear_i <= F(constant[1], Q)
    assert len(higher) == 14
    linear, pure, cross, delta_i = (F(x, Q) for x in window._suffix_point(
        window._fixed(clear_i), window._fixed(value), slope, higher, tuple(map(window._fixed, gains)), point, total))

    # Independent exact derivative via the product rule on the factored polynomial.
    a = c112 - z
    b = a**2 + c115
    c = b**2 + c119
    d = c**2 + c123
    factors = a + c113, b + c116, c + c120, d + c124
    derivatives = -1, -2 * a, -4 * a * b, -8 * a * b * c
    derivative = sum(t * prod(f for j, f in enumerate(factors) if j != i)
                     for i, t in enumerate(derivatives))
    assert F(slope[0], Q) <= derivative <= F(slope[1], Q)
    for signs in ((1, 1, 1, 1), (1, -1, 1, 1), (-1, -1, -1, -1)):
        errors = tuple(F(sign * point, Q) for sign in signs) + (0,) * 4
        perturbation = sum(errors)
        delta_t = sum(g * e for g, e in zip(gains, errors, strict=True))
        i_change = reciprocal(z + perturbation) - clear_i
        shared = sum((g * clear_i + value * derivative) * e for g, e in zip(gains, errors, strict=True))
        assert abs(shared) <= linear
        assert abs(value * (i_change - derivative * perturbation)) <= pure
        assert abs(delta_t * i_change) <= cross
        assert abs(i_change) <= delta_i
        assert abs((value + delta_t) * reciprocal(z + perturbation) - value * clear_i) <= linear + pure + cross


def test_suffix_signed_weights_cancel_before_greedy_allocation():
    factors = (Q, Q)
    result = window._suffix_point(factors, factors, (-Q, -Q), (), (factors,) * 8, Q // 16, Q // 8)
    linear, remainder, cross, delta_i = result
    assert linear == remainder == 0
    assert cross == Q // 64 and delta_i == Q // 8


def test_suffix_projection_and_fourfold_row_normalization():
    replay = window.base.generated_replay()
    radii = tuple((F(n, 1000), F(n, 2000)) for n in range(1, 7))
    rows = window._suffix_rows(replay, radii)
    additions = [tuple(bound - clear for bound in pair) for pair, clear in zip(rows, replay.clear_rows, strict=True)]
    phases = ((0, 4), (4, 5), (5, 6))
    for phase, (start, end) in enumerate(phases):
        left, right = (p.weight_l2 for p in replay.projections)
        expected = (left * radii[2 * phase][0] + right * radii[2 * phase + 1][0]) / 4
        assert additions[start:end] == [(expected, expected / 2)] * (end - start)
    assert window.SCALES[27] < window.base.D


@pytest.fixture
def joint_budgets():
    # Rounded-up joint S=4096 diagnostics; avoid repeating the N=131072
    # transforms in the suffix regression.
    point_mean = ((213336601, 76138063), (200261265, 63791123), (161177827, 77453577),
                  (151954277, 73194664), (159105737, 87154586), (155184877, 88164399))
    return tuple(window.CoupledBudget(window._up(p * Q, 10**12), window._up(m * Q, 10**12), 0, 0, 0, 0, 0)
                 for p, m in point_mean)


def test_suffix_rows_discriminate_generic_and_coupled_joint_bounds(joint_budgets):
    replay = window.base.generated_replay()
    budgets = joint_budgets
    radii = tuple(window._suffix_radii(clear, audited, budget) for clear, audited, budget in
                  zip(window._clear_heads(), replay.heads, budgets, strict=True))
    existing = window._existing_generic_rows(replay, budgets)
    rows = window._suffix_rows(replay, radii)
    assert tuple(bound <= window.GATE for bound in existing) == (True,) * 4 + (False,) * 2
    assert tuple(generic <= window.GATE for generic, _ in rows) == (True,) * 4 + (False,) * 2
    assert max(coupled for _, coupled in rows) < F(44, 100000)

    base = window.base
    coupled = tuple(bound for _, bound in radii)
    charged = window._charged_rows(replay, coupled)
    assert tuple(row.ideal for row in charged) == tuple(bound for _, bound in rows)
    assert max(row.total for row in charged) < window.GATE
    cursor = 0
    skip = base.prior.ROW_NORM * base.E + 39 * base.N / base.D
    for pair, head in enumerate(replay.heads[::2]):
        projected = sum(base._project(h, p, radius) for h, p, radius in
                        zip(replay.heads[2 * pair:2 * pair + 2], replay.projections,
                            coupled[2 * pair:2 * pair + 2], strict=True))
        for row, clear in zip(charged[cursor:cursor + head.phase.active_rows],
                              replay.clear_rows[cursor:cursor + head.phase.active_rows], strict=True):
            assert row.skip_charge == skip / 4
            assert row.projection_charge == projected / 4 - (row.ideal - clear) > 0
            assert row.total == clear + (projected + skip) / 4
        cursor += head.phase.active_rows
    assert cursor == 6

    cap = window._charged_headroom(replay, coupled)
    assert cap > 0
    at = max(row.total for row in window._charged_rows(replay, coupled, cap * base.UNIT))
    after = max(row.total for row in window._charged_rows(replay, coupled, (cap + 1) * base.UNIT))
    assert at <= window.GATE < after
    assert window._charged_headroom(replay, tuple(radius + (cap + 1) * base.UNIT for radius in coupled)) is None


def test_sensitivity_zero_recovery_and_route_fanout(joint_budgets):
    base = window.base
    budget = joint_budgets[0]
    point, total = window._window_bounds(budget)
    assert window._add_weight_split(budget, F(0), F(0)) == (point, total)
    radius = F(1, 1024)
    assert window._add_weight_split(budget, radius, F(0)) == (point + Q // 1024, total + 8 * Q // 1024)
    _, routed = window._add_weight_split(budget, F(0), radius)
    assert routed == total + 2 * Q // 1024
    public = window.parameters.public_profile()
    a30, a28 = map(public.scale, (30, 28))
    for scale in (a30, a28):
        assert window._remainder_split("zero", scale) == (0, 0)
        assert window._remainder_split(0, scale) == (F(base.N, 2) / scale, 0)
        assert window._remainder_split(500, scale) == ((F(base.N, 2) + 500 * base.S) / scale, 0)
        assert window._remainder_split("generic", scale) == (0, base._round_l2() * base.D / scale)
    assert window._remainder_split(500, a30) != window._remainder_split(500, a28)


def test_q29_relinearization_uses_both_pinned_digits_and_post_drop_scale():
    base = window.base
    public = window.parameters.public_profile()
    q = tuple(p for p, _ in public.q)
    p_product = prod(p for p, _ in public.p)
    noise = 20 * base.N * (1 + base.S)
    first = F(39 * base.N**2 * 27 * prod(q[:27]), p_product)
    second = F(39 * base.N**2 * 2 * q[27] * q[28], p_product)
    assert F(6434, 10**5) < first < F(6435, 10**5)
    assert F(15, 10**325) < second < F(16, 10**325)
    assert q[28] == 4398128037889
    assert window._q29_switch_l2(public, (27, 2)) == (noise + first + second) / (q[28] * public.scale(28))
    with pytest.raises(ValueError, match="explicit Q29 HYBRID"):
        window._q29_switch_l2(public, (27, 1))


def test_weight_split_charges_signed_complex_mixed_terms():
    # Exact Gaussian integers with conjugate copies, two roots per orbit.
    u_sup = (3 + 4j, -3 - 4j)
    v_sup = (-5 + 12j, 5 - 12j)
    u_l2 = (4 - 3j, 0j)
    v_l2 = (-12 - 5j, 0j)
    l, b = 2, 3
    u_norm, v_norm = F(71, 10), F(184, 10)
    assert u_norm**2 >= 2 * 25 and v_norm**2 >= 2 * 169
    sup, norm = window._product_split(l, b, (5, u_norm), (13, v_norm))
    residual_l2_sq = 0
    for us, vs, un, vn in zip(u_sup, v_sup, u_l2, v_l2, strict=True):
        u, v = us + un, vs + vn
        full = (l + u) * (b + v) - l * b
        fixed = b * us + l * vs + us * vs
        rest = full - fixed
        residual_l2_sq += 2 * (F(rest.real)**2 + F(rest.imag)**2)
        assert F(fixed.real)**2 + F(fixed.imag)**2 <= sup**2
    assert residual_l2_sq <= norm**2
    assert norm > b * u_norm + l * v_norm


@pytest.mark.parametrize("site,limb,out,sign", [(69, 36, 35, 1), (75, 33, 32, -1), (94, 32, 31, 1)])
def test_pinned_drop_uses_checked_limb_output_scale_and_negative_remainder(site, limb, out, sign):
    public = window.parameters.public_profile()
    prime, scale, actual_sign = window._drop_parameters(site, public)
    assert (prime, scale, actual_sign) == (public.q[limb - 1][0], public.scale(out), sign)
    fixture = window.DropFixture(site, prime, sign, public, (([sign * Q], [0], 0),) * 2)
    assert window._rounding_orbit(fixture, [0], site, public)[0][0] == (-sign * Q // scale, 0, 2)
    for wrong in (replace(fixture, prime=public.q[limb][0]), replace(fixture, sign=-sign)):
        with pytest.raises(ValueError, match="wrong window fixture site, limb or sign"):
            window._rounding_orbit(wrong, [0], site, public)
    with pytest.raises(ValueError, match="mixed window fixture profile"):
        window._rounding_orbit(replace(fixture, public=None), [0], site, public)
    with pytest.raises(ValueError, match="mixed or unchecked pinned window profile"):
        window._rounding_orbit(fixture, [0], site, public._replace(q=public.q[::-1]))


@pytest.fixture(scope="module")
def pinned_budgets():
    public = window.parameters.public_profile()
    return tuple(window._coupled_head(head, i, public=public)["joint"]
                 for i, head in enumerate(window._clear_heads()))


def test_sensitivity_charged_value_gate_at_adjacent_grid_points(joint_budgets, pinned_budgets):
    base = window.base
    replay = base.generated_replay()
    public = window.parameters.public_profile()
    q29_switch = window._q29_switch_l2(public, (27, 2))
    clear = window._clear_heads()
    pinned = pinned_budgets
    inputs = window._sensitivity_inputs(replay, clear, pinned, public, drift=True, encoder=True)
    fixture = window._sensitivity_inputs(replay, clear, pinned, public, drift=False, encoder=False)
    early = window._sensitivity_inputs(replay, clear, pinned, public, drift=True, encoder=True, early_rounding=True)
    for base_args, overlay_args in zip(fixture, inputs, strict=True):
        assert base_args[-1][1] == 0 < overlay_args[-1][1]
        assert all(a < b for a, b in zip(base_args[-1][0], overlay_args[-1][0], strict=True))
    with pytest.raises(ValueError, match="mixed window sensitivity profile"):
        window._sensitivity_head(*inputs[0][:2], joint_budgets[0], inputs[0][3], (500, 500, 500),
                                 public=public, q29_switch=q29_switch)

    def for_modes(modes, arms=inputs):
        return tuple(window._sensitivity_head(*args, modes, public=public, q29_switch=q29_switch) for args in arms)

    heads = for_modes((500, 500, 500))
    rows = window._sensitivity_rows(replay, heads, F(1, 10**5))
    assert len(rows) == 6 and max(rows) < window.GATE
    fixture_rows = window._sensitivity_rows(replay, for_modes((500, 500, 500), fixture), F(1, 10**5))
    early_rows = window._sensitivity_rows(replay, for_modes((500, 500, 500), early), F(1, 10**5))
    assert base._ceil_units(max(fixture_rows)) == 996880464
    assert max(fixture_rows) < max(rows) < window.GATE < max(early_rows)
    cap = window._value_headroom(replay, heads)
    assert cap is not None and 15_000_000 < cap < 15_100_000
    assert max(window._sensitivity_rows(replay, heads, cap * base.UNIT)) <= window.GATE
    assert max(window._sensitivity_rows(replay, heads, (cap + 1) * base.UNIT)) > window.GATE
    generic = for_modes(("generic", "generic", "zero"))
    assert all(bound > window.GATE for bound in window._sensitivity_rows(replay, generic, F(0)))
    assert window._value_headroom(replay, generic) is None

    def early_rows(modes):
        return window._early_alignment_rows(replay, clear, pinned, public, q29_switch, modes)

    assert early_rows(("zero", "zero")) == rows
    exact500 = max(early_rows(("zero", 500)))
    c0 = max(early_rows((0, 0)))
    high = early_rows((500, 500))
    threshold = base.prior.floor_cap(lambda c: max(early_rows((c, 500))), 1, 500, target=window.GATE)
    assert threshold is not None
    at, after = (max(early_rows((c, 500))) for c in (threshold, threshold + 1))
    assert max(rows) < exact500 < c0 < at <= window.GATE < after
    assert [i for i, value in enumerate(high) if value > window.GATE] == [4, 5]
    local = window._early_alignment_rows(replay, clear, pinned, public, q29_switch, (500, 500), slotwise=True)
    assert all(value < window.GATE for value in local)
    assert all(a < b for a, b in zip(local, high, strict=True))
    for budget in pinned:
        assert max(budget.slots) == budget.point
        assert len(budget.slots) < base.N // 2


def test_early_alignment_uses_degree_one_target_and_retains_c0():
    public = window.parameters.public_profile()
    for source, target, scalar in ((34, 33, 4398131410841), (32, 31, 4398128946798)):
        assert public.scalar(source, target) == scalar
        fixture = F(window.base.N, 2) / public.scale(target)
        assert window._early_alignment(public, source, target, "zero")[0] == 0
        assert window._early_alignment(public, source, target, 0)[0] == window._fixed(fixture)[1] > 0
        assert window._early_alignment(public, source, target, 500)[0] == window._fixed(
            fixture + 500 * 4096 / public.scale(target))[1]


def test_early_alignment_signed_coefficients_and_mixed_product_residual():
    def box(value):
        return window._fixed(F(value))

    # +2 from the direct numerator and -2 from the shared factor cancel.
    assert window._alignment_coefficients(*map(box, (-3, 1, 1, 1, -2, 2, -3, 4))) == (0, 2 * Q, 48 * Q, 0)
    assert window._increment_product((2 * Q, 3 * Q), (5 * Q, 7 * Q),
                                     (11 * Q, 13 * Q), (17 * Q, 19 * Q)) == (
        (2 * 17 + 5 * 11) * Q,
        (2 * 19 + 5 * 13 + 3 * 36 + 7 * 24 + 24 * 36) * Q,
    )


def test_slotwise_suffix_recovers_uniform_support_and_preserves_shifted_mixed_terms():
    i, t, slope, higher = ((Q, Q), (2 * Q, 2 * Q), (-Q, -Q), ((Q, Q),))
    gains = ((2 * Q, 2 * Q), (3 * Q, 3 * Q)) + ((0, 0),) * 6
    assert window._suffix_slot_point(i, t, slope, higher, gains, (Q,) * 8, 0, 0) == (
        window._suffix_point(i, t, slope, higher, gains, Q, 8 * Q)
    )
    left = window._suffix_slot_point(i, t, slope, higher, gains, (Q,) + (0,) * 7, 0, 0)
    shifted = window._suffix_slot_point(i, t, slope, higher, gains, (0, Q) + (0,) * 6, 0, 0)
    assert left == (0, 2 * Q, 4 * Q, 2 * Q)
    assert shifted == (Q, 2 * Q, 6 * Q, 2 * Q)
    shared = window._suffix_slot_point(i, t, slope, higher, gains, (0,) * 8, Q, Q)
    assert shared == window._suffix_point(i, t, slope, higher, gains, Q, Q)


def test_slotwise_suffix_routes_across_repeated_feature_boundaries():
    suffix = window._clear_heads()[0].suffix
    routes = tuple(indices for _, indices in window._iter_suffix_slots(suffix))
    slots = len(routes)
    assert routes[-4] == (slots - 4, 0, 4, 8, 12, 16, 20, 24)
    assert routes[0] == window.ROUTES
    # A physical route crossing a replica boundary reads slot zero of the
    # next replica, not the last slot of the current one.
    assert tuple((slots - 4 + h) % slots for h in window.ROUTES) == routes[-4]


def test_remaining_noise_exact_site_charges_and_physical_use_counts():
    public = window.parameters.public_profile()
    q = tuple(modulus for modulus, _ in public.q)
    p = prod(modulus for modulus, _ in public.p)
    n, s = 131072, 4096
    relins = {69: 36, 74: 34, 75: 33, 86: 32, 89: 31, 90: 31, 93: 30, 94: 32}
    drops = {74: 33, 86: 31, 89: 30, 90: 30, 93: 29}
    exact = dict.fromkeys((84, 85, 87, 88, 91, 92), window.base.E)

    def switch(towers):
        return 20 * n * (1 + s) + F(39 * n**2 * (27 * prod(q[:27])
                                                    + (towers - 27) * prod(q[27:towers])), p)

    for site, towers in relins.items():
        exact[site] = switch(towers) / (q[towers - 1] * public.scale(towers - 1))
    for site, out in drops.items():
        exact[site] += window.base._routed_l2((0,)) * F(n * (1 + s), 2) / public.scale(out)
    exact[73] = F(n // 2 + 500 * s) / public.scale(34)
    noise = window.EarlyNoise(F(1, 200_000), F(1, 100_000), 500, "generic")
    charges = window._early_noise_charges(public, noise)
    assert charges == {i: window._fixed(e)[1] for i, e in exact.items()}
    assert 101 not in charges and 102 not in charges and 103 not in charges
    rotation = window._fixed(switch(32) / public.scale(32))[1]
    assert window._early_rotation_radii(public, noise, None, 2) == (12 * rotation,) * 2
    assert window.EARLY_ROUTES == ((76, 0, 4), (78, 0, 2), (79, 0, 2), (81, 0, 1),
                                   (81, 1, 1), (81, 2, 1), (81, 3, 1))
    shortened = dict(zip(range(76, 83), window.WINDOW, strict=True))
    shortened[81] = (5, 80, 4)
    assert window._early_rotation_uses(shortened.__getitem__) != window.EARLY_ROUTES


def test_remaining_noise_zero_recovery_and_upstream_mixed_terms(monkeypatch):
    clear = window._clear_heads()[0]
    public = window.parameters.public_profile()
    prior = window._early_alignment_window(clear, public, ("zero", "zero"))
    zero = window.EarlyNoise(F(0), F(0), "zero", F(0))
    monkeypatch.setattr(window, "_early_noise_charges", lambda *args: dict.fromkeys((69, 73, 74, 75), 0))
    assert window._early_alignment_window(clear, public, ("zero", "zero"), noise=zero) == prior

    envelope, *_ = window._early_slots(clear, public)
    r75 = window._early_alignment(public, 34, 33, 500)[0]
    g75 = window._mag(window._fixed(public.product_drift(33)))
    caps = window._early_input_increments
    # The mixed product must exceed the sum of the two isolated increments
    # above a matched alignment baseline at a slot with both paths present.
    errors = dict.fromkeys((69, 73, 74), 0)
    a = replace(zero, e54=F(1, 1000))
    b = replace(zero, e68=F(1, 1000))
    both = replace(a, e68=b.e68)
    outputs = [caps(clear, public, envelope, noise, errors, r75, g75) for noise in (zero, a, b, both)]
    assert any(sum(ab) + sum(z) > sum(x) + sum(y) for z, x, y, ab in zip(*outputs, strict=True))


def test_routed_ssa82_charge_keeps_slot_identity_and_rejects_double_charge():
    public = window.parameters.public_profile()
    clear = window._clear_heads()[0]
    uniform = window.EarlyNoise(F(1, 200_000), F(1, 100_000), 500, F(1, 20_000))
    routed = replace(uniform, rotation=None)
    omitted = replace(uniform, rotation=F(0))
    modes = (500, 500)

    def run(noise, radii=None):
        return window._early_alignment_window(clear, public, modes, noise=noise, routed82=radii)

    _, _, before = run(omitted)
    size = len(before)
    all_equal = window._early_rotation_radii(public, uniform, None, size)
    assert run(routed, all_equal) == run(uniform)
    assert run(routed, (0,) * size) == run(omitted)
    # A bound folded from a single physical replica, even at a padding
    # slot, enters the factor path here without broadcasting onto other slots.
    single = (0,) * (size - 1) + (all_equal[-1],)
    _, _, after = run(routed, single)
    assert after[:-1] == before[:-1]
    assert after[-1] > before[-1]
    for malformed in (None, single[:-1], single[:-1] + (-1,), single[:-1] + (True,)):
        with pytest.raises(ValueError, match="invalid all-replica routed SSA82 radii"):
            run(routed, malformed)
    with pytest.raises(ValueError, match="cannot combine routed and uniform"):
        run(uniform, single)
    with pytest.raises(ValueError, match="require the slotwise suffix"):
        window._early_alignment_rows(None, (), (), public, 0, modes, noise=routed, routed82=(single,))


def test_routed_row_entry_rejects_malformed_coverage_before_callbacks(monkeypatch):
    uniform = window.EarlyNoise(F(0), F(0), 500, F(0))
    noise = replace(uniform, rotation=None)
    row = (0,) * 4096
    valid = (row,) * 6
    replay = SimpleNamespace(heads=(None,) * 6)

    def mutate_while_iterating():
        object.__setattr__(noise, "rotation", F(0))
        yield from (None,) * 6
        object.__setattr__(noise, "rotation", None)

    def unexpected(*args, **kwargs):
        pytest.fail("propagation started before routed SSA82 validation")

    monkeypatch.setattr(window, "_early_alignment_window", unexpected)
    monkeypatch.setattr(window, "_sensitivity_rows", unexpected)

    def run(mode, radii):
        return window._early_alignment_rows(replay, valid, valid, None, 0, (500, 500),
                                            slotwise=True, noise=mode, routed82=radii)

    for malformed in (list(valid), valid[:-1], valid + (row,), valid[:-1] + (list(row),),
                      valid[:-1] + (row[:-1],), valid[:-1] + (row[:-1] + (True,),),
                      valid[:-1] + (row[:-1] + (-1,),)):
        with pytest.raises(ValueError, match="six exact routed SSA82 rows"):
            run(noise, malformed)
    callback = mutate_while_iterating()
    with pytest.raises(ValueError, match="six exact routed SSA82 rows"):
        run(noise, callback)
    assert getgeneratorstate(callback) == GEN_CREATED
    assert noise.rotation is None
    for mode, radii in ((uniform, (None,) * 6), (None, valid), (noise, None)):
        with pytest.raises(ValueError, match="must match the rotation mode"):
            run(mode, radii)
    for heads in (valid[:-1], valid + (None,)):
        replay.heads = heads
        with pytest.raises(ValueError, match="six replay heads"):
            run(noise, valid)


def test_generated_routed_rows_share_one_stream_and_require_rowwise_dominance(monkeypatch):
    replay = object()
    per_switch = ((1,) * 4096,) * 6
    worst_global = ((2,) * 4096,) * 6
    calls = []
    local = (F(1, 10_000),) * 6
    control = (F(1, 5_000),) * 6

    def generate(arg):
        assert arg is replay
        calls.append("stream")
        return SimpleNamespace(per_switch=per_switch, worst_global=worst_global)

    def propagate(arg, clear, budgets, public, switch, modes, *, slotwise, noise, routed82):
        assert arg is replay and slotwise and modes == (500, 500)
        assert (noise.e54, noise.e68, noise.c73, noise.rotation) == (F(1, 200_000), F(1, 100_000), 500, None)
        if routed82 is per_switch:
            calls.append("per-switch")
            return local
        assert routed82 is worst_global
        calls.append("worst-global")
        return control

    monkeypatch.setattr(window.routed, "generated_head_radii", generate)
    monkeypatch.setattr(window, "_early_alignment_rows", propagate)
    assert window._generated_routed_rows(replay, (), (), None, 0) == (local, control)
    assert calls == ["stream", "per-switch", "worst-global"]
    control = control[:-1] + (F(0),)
    with pytest.raises(ValueError, match="per-switch row bound exceeds worst-global control"):
        window._generated_routed_rows(replay, (), (), None, 0)


def test_c73_is_charged_once_after_scalar_product_and_before_alignment():
    public = window.parameters.public_profile()
    clear = window._clear_heads()[0]
    envelope, _, slots = window._early_slots(clear, public)
    # The pinned Q35 drift is too small to distinguish the two orderings
    # after Q50 rounding. Exaggerate only that earlier product's drift.
    exaggerated = F(1, 4)
    profile = SimpleNamespace(
        scalar=public.scalar,
        alignment_drift=public.alignment_drift,
        product_drift=lambda towers: exaggerated if towers == 35 else public.product_drift(towers),
    )
    noise = window.EarlyNoise(F(0), F(0), 500, F(0))
    charges = window._early_noise_charges(public, noise)
    q50 = window.Q
    alignment = 1 + public.alignment_drift(34, 33, public.scalar(34, 33))
    after_alignment = ceil(F(ceil(alignment * q50) * charges[73], q50))
    with_extra_product_gain = ceil(F(ceil(alignment * (1 + exaggerated) * q50) * charges[73], q50))
    assert with_extra_product_gain > after_alignment
    baseline74 = ceil(envelope.e74 * q50)
    expected = tuple((0, ceil(F(slot.x74 * after_alignment, q50))
                         + ceil(F(baseline74 * after_alignment, q50))) for slot in slots)
    isolated = {69: 0, 73: charges[73], 74: 0}
    assert window._early_input_increments(clear, profile, envelope, noise, isolated, 0, 0) == expected
    assert any(residual > 0 for _, residual in expected)


def test_score_overlay_charges_gain_and_fixture_cross_terms():
    a, b, k, alpha, beta = F(2), F(3), F(2), F(9, 4), F(7, 8)
    eta_a, eta_b, du, dv = F(1, 16), -F(1, 8), F(1, 16), -F(1, 32)
    unit = b * k * du + a * dv + k * du * dv
    slot = SimpleNamespace(squared54=abs(int(du * Q)), squared68=abs(int(dv * Q)), coupled75=abs(int(unit * Q)))
    encoder = F(1, 64)
    gains = window._fixed(k), window._fixed(alpha), int(encoder * Q), window._fixed(beta)
    bounds = window._score_product_overlay(slot, int(a * Q), int(b * Q),
                                           abs(int(eta_a * Q)), abs(int(eta_b * Q)), gains)
    for sign_a, sign_b, sign_u, sign_v, sign_alpha in product((-1, 1), repeat=5):
        u, v = sign_u * du, sign_v * dv
        aa, bb = a + sign_a * eta_a, b + sign_b * eta_b
        unit = (a + k * u) * (b + v) - a * b
        perturbed = (aa + (alpha + sign_alpha * encoder) * u) * (bb + beta * v) - aa * bb
        assert abs(perturbed - unit) <= F(bounds - slot.coupled75, Q)
    assert bounds > slot.coupled75
    assert window._score_product_overlay(slot, int(a * Q), int(b * Q), 0, 0,
                                         (gains[0], gains[0], 0, (Q, Q))) == slot.coupled75


def test_remaining_noise_slotwise_sweep_crosses_row_gate(pinned_budgets):
    replay = window.base.generated_replay()
    clear = window._clear_heads()
    public = window.parameters.public_profile()
    switch = window._q29_switch_l2(public, (27, 2))

    def sweep(rotation, c73=500, routed82=None):
        noise = window.EarlyNoise(F(1, 200_000), F(1, 100_000), c73, rotation)
        rows = window._early_alignment_rows(replay, clear, pinned_budgets, public, switch, (500, 500),
                                            slotwise=True, noise=noise, routed82=routed82)
        assert len(rows) == 6
        return max(rows)

    uniform = window.EarlyNoise(F(1, 200_000), F(1, 100_000), 500, F(1, 20_000))
    same_routed = tuple(window._early_rotation_radii(public, uniform, None, len(b.slots)) for b in pinned_budgets)
    results = [sweep(F(0)), sweep(None, routed82=same_routed), sweep(F(1, 10_000)), sweep(F(3, 20_000))]
    assert list(map(window.base._ceil_units, results[:3])) == [621741385, 754428066, 905464777]
    assert results[0] < results[1] < results[2] < window.GATE < results[3]
    assert sweep("generic") > window.GATE
    assert sweep(F(1, 20_000), "generic") > window.GATE
