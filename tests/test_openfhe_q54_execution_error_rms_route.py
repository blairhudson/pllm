from dataclasses import replace
from fractions import Fraction as F
from struct import unpack_from

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_route as rms


@pytest.fixture(scope="module")
def public_fixture():
    staged, binding, skip = rms.U._generated_composition_operands()
    candidate = rms.U._checked_generated_candidate(staged, binding, skip)
    records = rms.U._audit_packed_wire(candidate.phases[-1][1], "independent RMS oracle")
    return staged[0][-1], staged[1], staged[2][2], records, rms.parameters.public_profile()


def _oracle_drop(public, level):
    return public.scale(level)**2 / (public.q[level - 1][0] * public.scale(level - 1))


def _oracle_align(public, source, target):
    if source == target:
        return F(1)
    return (public.scale(source) * public.scalar(source, target)
            / (public.q[target][0] * public.scale(target)))


def _oracle_inverse(energy, records, public):
    """Independent scalar forward-mode execution, with an energy unit tangent."""
    gain = _oracle_drop(public, 54)
    values = {33: (gain * energy, gain, 53)}
    for ssa in range(34, 71):
        record = records[ssa - 1]
        op, left, right = unpack_from("<HHH", record)
        a, da, level = values[left]
        if op in (0, 1):
            b, db, other = values[right]
            target = min(level, other)
            ah = _oracle_align(public, level, target)
            bh = _oracle_align(public, other, target)
            if op == 0:
                values[ssa] = ah * a + bh * b, ah * da + bh * db, target
            else:
                scale = ah * bh * _oracle_drop(public, target)
                values[ssa] = scale * a * b, scale * (da * b + a * db), target - 1
        else:
            coefficient = F(unpack_from("<d", record, 6)[0])
            if op == 3:
                scale = _oracle_drop(public, level) * coefficient
                values[ssa] = scale * a, scale * da, level - 1
            else:
                assert op in (2, 6)
                values[ssa] = a + coefficient, da, level
    h, dh, level = values[70]
    assert level == 47
    gain = (_oracle_align(public, 54, 47) * _oracle_drop(public, 47)
            * _oracle_drop(public, 46) * _oracle_drop(public, 45))
    return gain * h, gain * dh


def _oracle_v(public_fixture, destination, errors, impulse=None):
    """Evaluate unfolded weights against explicit physical windows, no prefix sums."""
    x, gamma, (projection, bias), records, public = public_fixture
    orbit = 65536
    channel = ((destination // 4) % 1024 - 1) // 8

    def clear(slot):
        feature = slot // 4 % 1024
        return 64 * F(float(x[feature])) if feature < len(x) else F(0)

    energy0 = sum((64 * F(float(value)))**2 for value in x)
    # Sparse impulses change only the windows containing those physical
    # roots. Use the independent cyclic membership predicate for each term.
    changes = {slot: (clear(slot) + 64 * e)**2 - clear(slot)**2 for slot, e in errors.items()}
    result = F(float(bias[channel]))
    derivative = F(0)
    cache = {}
    for feature, (weight, g) in enumerate(zip(projection[channel], gamma, strict=True)):
        offset = (feature - destination // 4) % 1024
        slot = (destination + 4 * offset) % orbit
        delta = sum(change for root, change in changes.items() if (root - slot) % orbit < 4096)
        if delta not in cache:
            cache[delta] = _oracle_inverse(energy0 + delta, records, public)
        h, dh = cache[delta]
        w = F(float(weight)) * F(float(g))
        y = clear(slot) + 64 * errors.get(slot, F(0))
        result += w * y * h
        if impulse is not None:
            if slot == impulse:
                derivative += w * 64 * h
            if (impulse - slot) % orbit < 4096:
                derivative += w * y * dh * 128 * clear(impulse)
    return result, derivative


def _encloses(signed, index, expected):
    lower, upper = (F(float(endpoint[index])) for endpoint in signed)
    assert lower <= expected <= upper
    assert upper - lower < F("1e-12")


def test_signed_impulses_at_wrap_with_one_energy_only_root_and_padding(public_fixture):
    fixture = rms._fixtures()[-1]
    dest = 65536 - 4096 + (8 * 63 + 1) * 4
    slots, signed, _, _, _ = rms._route(fixture, dest)
    # At this destination the dense window already wraps. The extended
    # energy window includes another physical copy of clear feature 505.
    assert (slots[0], slots[519], slots[1024], slots[-1]) == (63460, 0, 2020, 6108)
    assert np.unique(slots).size == 2047
    assert slots[0] % 4096 == slots[1024] % 4096 and slots[0] != slots[1024]
    slopes = []
    for index in (0, 395, 519, 1024):
        _, expected = _oracle_v(public_fixture, dest, {}, impulse=int(slots[index]))
        _encloses(signed, index, expected)
        slopes.append(expected)
    assert slopes[1] == 0  # Clear feature 900: gamma/direct and linear energy vanish.
    assert slopes[0] != slopes[3] and slopes[3] != 0
    assert min(slopes) < 0 < max(slopes)

    _, first, _, _, _ = rms._route(fixture, dest % 4096)
    assert all(np.array_equal(a, b) for a, b in zip(signed, first, strict=True))


def test_signed_paths_cancel_without_folding_distinct_physical_aliases():
    fixture = rms._fixtures()[-1]
    weights = np.zeros_like(fixture.weights)
    weights[0, 0, :2] = rms.WEIGHT_UNITS
    fixture = replace(fixture, source=np.full_like(fixture.source, rms.Y_UNITS),
                      weights=weights, series=((F(1), -F(1, 4)),))
    slots, signed, _, _, _ = rms._route(fixture, 65536 - 4096 + 4)
    assert tuple(slots[[0, 1, 1023, 1024]]) == (61444, 61448, 0, 4)
    for index, value in [(0, 32), (1, 0), (1023, -64), (1024, -32), (1025, 0)]:
        _encloses(signed, index, F(value))
    assert 65472 <= rms._sum_positive(np.maximum(np.abs(signed[0]), np.abs(signed[1]))) < 65473


def test_nonlinear_remainder_covers_wrapped_nonperiodic_impulses(public_fixture):
    fixture = rms._fixtures()[-1]
    dest = 63460
    slots, signed, y, w, weighted = rms._route(fixture, dest)
    rho = F("1e-5")
    errors = {int(slots[k]): rho * sign for k, sign in [(0, 1), (519, -1), (1024, -1), (395, 1)]}
    actual, _ = _oracle_v(public_fixture, dest, errors)
    baseline, _ = _oracle_v(public_fixture, dest, {})
    lower, upper = (
        sum(F(float(signed[endpoint if e > 0 else 1 - endpoint][k])) * e
            for k, root in enumerate(slots) if (e := errors.get(int(root))))
        for endpoint in (0, 1)
    )
    rest = rms._remainder(rms._remainder_factors(fixture.series[0], rho, y), w, weighted)
    assert lower - rest <= actual - baseline <= upper + rest
    assert not lower <= actual - baseline <= upper


def test_pilot_units_and_fresh_only_gate():
    phases = rms.compare()
    assert tuple((p.prefix, p.active_roots) for p in phases) == ((4, 8192), (5, 2048), (6, 2048))
    assert F("8.1397") < max(p.l1 for p in phases) / 64 < F("8.1398")
    assert F("0.2977") < max(p.l2 for p in phases) / 64 < F("0.2978")
    for phase in phases:
        assert phase.linear == phase.l1 * rms.FRESH
        assert phase.linear < phase.fresh <= phase.linear + phase.remainder
        assert 0 < phase.remainder < F("3.6e-13")
        assert phase.remaining_v_headroom > F("7.42e-6")
    assert all(p.fresh == p.linear == p.remainder == 0 for p in rms.compare(0))
    assert all(p.remaining_v_headroom < 0 for p in rms.compare(F("2e-8")))
    with pytest.raises(ValueError, match="exact nonnegative"):
        rms.compare(float(rms.FRESH))


def test_warm_replay_isolated_from_fixture_mutations():
    radius = F("2e-8")
    baseline = rms.compare(radius)
    assert baseline[0].remaining_v_headroom < 0
    first, second, third = rms._fixtures()

    first.weights.setflags(write=True)
    first.weights.fill(0)  # Previously turned the failing first phase into a pass.
    second.source.setflags(write=True)
    second.source.fill(0)
    for coefficient in third.series[0]:
        coefficient._numerator = 0
    object.__setattr__(third, "prefix", 99)

    assert rms.compare(radius) == baseline


def test_warm_replay_refuses_changed_provider_stride(tmp_path, monkeypatch):
    source = rms.base._PROVIDER.read_text()
    provider = tmp_path / "provider_probe.cpp"
    provider.write_text(source)
    monkeypatch.setattr(rms.base, "_PROVIDER", provider)
    baseline = rms.compare()

    changed = source.replace("unary_dense_stride = 4", "unary_dense_stride = 8")
    assert changed != source
    rms.base._check_source(changed)  # The shared base pins alone miss this drift.
    provider.write_text(changed)
    with pytest.raises(ValueError, match="audited Q54 QKV unary dense geometry differs"):
        rms.compare()
    provider.write_text(source)
    assert rms.compare() == baseline


def test_energy_sign_and_padding_refusals(public_fixture):
    graph = [unpack_from("<HHH", record) for record in public_fixture[-2]]
    graph[7] = (5, 7, 4092)
    with pytest.raises(ValueError, match="energy rotation"):
        rms._energy_route(tuple(graph))
    graph[7] = (5, 7, 32)
    with pytest.raises(ValueError, match="1024 distinct forward"):
        rms._energy_route(tuple(graph))
    fixture = rms._fixtures()[-1]
    for padding in (0, 5, 4092, 65536):
        with pytest.raises(ValueError, match="active physical V slot"):
            rms._route(fixture, padding)
