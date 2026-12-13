from fractions import Fraction as F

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
