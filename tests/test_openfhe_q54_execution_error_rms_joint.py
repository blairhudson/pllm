from dataclasses import replace
from fractions import Fraction as F
from math import ceil, floor

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_joint as joint


@pytest.mark.parametrize("destination", [joint.PILOT_SLOT, 63460, 63463])
def test_matched_support_is_strided_and_wraps_physically(destination):
    support = joint.physical_support(destination, 4)
    expected = []
    for i in range(1024):
        root = (destination + 4 * i) % 65536
        if root % 4096 // 4 < 896:
            expected.append(root)
    assert len(support) == len(set(expected)) == 896
    assert support.tolist() == expected
    assert np.all(support % 4 == destination % 4)
    assert sorted(support % 4096 // 4) == list(range(896))
    if destination == joint.PILOT_SLOT:
        assert np.any(support // 4096 != destination // 4096)
    else:
        wrap = np.flatnonzero(np.diff(support) < 0)
        assert wrap.size == 1 and support[wrap[0] + 1] == destination % 4


@pytest.mark.parametrize(("destination", "rows"), [(42085, 1), (42080, 4), (65536, 4), (4, 0), (4, 5)])
def test_rejects_inactive_or_wrong_physical_support(destination, rows):
    with pytest.raises(ValueError, match="selected physical V"):
        joint.physical_support(destination, rows)


def test_all_charges_use_exact_units_and_apply_only_their_own_gains():
    raw_qkv, fresh = F("5.8e-6"), F("0.97e-6")
    h, w, gain = F(7), F(8), F(3, 2)
    charges = joint._charges(raw_qkv, fresh, h, w, gain, 10000)
    encoder = F(1, 2**29)
    drop = F("18.75") * gain / 4_398_000_000_000
    terms = (raw_qkv, fresh, drop * 500 * h, drop * 36 * 10000,
             gain * encoder * F("1.04") * w,
             gain * encoder * 1024 * F("12e-6"), F("0.006e-6"))
    assert (charges.raw_qkv, charges.fresh, charges.centered_c0, charges.matched_c1,
            charges.gamma_encoder, charges.diagonal_cross, charges.residual) == terms
    assert charges.total == sum(terms)


def test_joint_pilots_split_repack_and_gate_neighbors():
    larger, smaller = map(joint.compare, (12500, 10000))
    gain, phases = joint._inputs()
    _, gamma, output = joint.qkv._profiles()
    assert gain == gamma.gain * output.gain != 1
    assert [p.prefix for p in phases] == [4, 5, 6]
    assert max(p.total for p in larger.pilot) == larger.selected_radius
    assert max(p.total for p in smaller.pilot) == smaller.selected_radius
    assert ceil(larger.selected_radius * 10**12) == 8758669
    assert ceil(smaller.selected_radius * 10**12) == 8374971
    assert ceil(larger.resident[-1] * 10**12) == 10317650
    assert ceil(smaller.resident[-1] * 10**12) == 9933953
    assert not larger.passes and smaller.passes
    assert larger.global_kv == smaller.global_kv == max(p.global_kv for p in phases)
    assert ceil(smaller.global_kv * 10**12) == 194564179
    assert min(p.local_wrap_bits for p in phases) >= 1816
    limit = joint.secret_limit()
    grid = floor(limit * 10**6)
    assert grid == 10163078128
    below, above = (joint.compare(F(n, 10**6)) for n in (grid, grid + 1))
    assert below.passes and not above.passes
    assert below.selected_radius < joint.qkv.V_GATE < above.selected_radius
    assert max(above.resident) < joint.repack.GATE  # The source V gate is binding here.


def test_returned_fraction_tampering_cannot_turn_failing_cap_into_pass():
    baseline = joint.compare(12500)
    limit = joint.secret_limit().as_integer_ratio()
    radius = baseline.selected_radius.as_integer_ratio()
    global_kv = baseline.global_kv.as_integer_ratio()
    for phase in (*baseline.selected, *baseline.pilot):
        phase.raw_qkv._numerator = 0
        phase.fresh._numerator = 0
        phase.residual._numerator = 0
    baseline.global_kv._numerator = 0
    assert baseline.selected_radius < joint.qkv.V_GATE

    replay = joint.compare(12500)
    assert not replay.passes
    assert replay.selected_radius == F(*radius)
    assert replay.global_kv == F(*global_kv)
    assert all(phase.residual == F("0.006e-6") for phase in replay.selected)
    assert joint.secret_limit() == F(*limit)


def test_qkv_tampering_cannot_poison_cold_joint_inputs():
    joint._input_values.cache_clear()
    _, raw = joint.qkv.replay()
    for phase in raw:
        phase.selected_floor._numerator = 0
        phase.selected_floor._denominator = 1
    assert all(phase.selected_floor == 0 for phase in raw)

    replay = joint.compare(12500)
    assert not replay.passes
    assert ceil(replay.selected_radius * 10**12) == 8758669
    assert floor(joint.secret_limit() * 10**6) == 10163078128


@pytest.fixture(scope="module")
def finite_phases():
    return joint.finite.replay()


@pytest.mark.parametrize(("entry", "indices"), [
    (lambda: joint.compare(12500), (1, 0, 2)),
    (joint.secret_limit, (0, 2)),
])
def test_cold_joint_entry_points_require_exact_finite_phases(monkeypatch, finite_phases, entry, indices):
    monkeypatch.setattr(joint.finite, "replay", lambda: tuple(finite_phases[i] for i in indices))
    joint._input_values.cache_clear()
    with pytest.raises(ValueError, match="finite RMS phase coverage"):
        entry()
    assert joint._input_values.cache_info().currsize == 0


@pytest.fixture(scope="module")
def check_prefix_six(finite_phases):
    staged = joint.U._generated_composition_operands()
    weights = staged[0][2][2][0]
    mass = max(h for h, _ in joint._l1_norms(weights, staged[0][1]))
    plan = joint.U._checked_generated_candidate(*staged).phases[-1][1]
    shape = joint.SHAPES[-1]
    event_phase = joint.drops.replay(shape)
    public = joint.drops.energy.parameters.public_profile()

    def check(phase):
        joint._check_finite_phase(phase, shape, event_phase, plan, mass, public)

    check(finite_phases[-1])
    return check


@pytest.mark.parametrize(("modify", "error"), [
    (lambda p: replace(p, feature_padding=None), "region coverage"),
    (lambda p: replace(p, inactive_rows=None), "region coverage"),
    (lambda p: replace(p, active=replace(p.active, gamma_input=F("1.041"))), "region pilot"),
    (lambda p: replace(p, feature_padding=replace(p.feature_padding, gamma_t=F("12.01e-6"))), "region pilot"),
    (lambda p: replace(p, inactive_rows=replace(p.inactive_rows, t71=F("9.261e-6"))), "region pilot"),
    (lambda p: replace(p, gamma_raw_babies=F("12.01e-6")), "baby disk"),
    (lambda p: replace(p, projected_b71=F("6.01e-9")), "projected residual"),
    (lambda p: replace(p, trace=p.trace[:-1]), "centered wrap coverage"),
    (lambda p: replace(p, trace=(*p.trace[:-1], p.trace[0])), "centered wrap coverage"),
    (lambda p: replace(p, trace=(*p.trace[:-1], replace(p.trace[-1], headroom=None))), "centered wrap coverage"),
    (lambda p: replace(p, trace=(*p.trace[:-1], replace(p.trace[-1], towers=46))), "centered wrap coverage"),
])
def test_rejects_bad_finite_pilots_and_centered_coverage(check_prefix_six, finite_phases, modify, error):
    with pytest.raises(ValueError, match=error):
        check_prefix_six(modify(finite_phases[-1]))


def test_joint_rejects_mismatched_all_root_remainder_contract(monkeypatch):
    monkeypatch.setattr(joint.finite, "REMAINDER", joint.finite.REMAINDER - 1)
    with pytest.raises(ValueError, match="joint RMS/QKV contract"):
        joint.secret_limit()


@pytest.mark.parametrize(("before", "after", "error"), [
    ("unary_dense_stride = 4", "unary_dense_stride = 8", "Q54 QKV unary dense geometry differs"),
    ("case KeyStage::Norm: return {4, 32, 64, 256, 512, 2048};",
     "case KeyStage::Norm: return {4, 32, 64, 256, 512};", "wrong provider Norm key inventory"),
])
def test_warm_comparison_and_limit_revalidate_provider(tmp_path, monkeypatch, before, after, error):
    source = joint.qkv.base._PROVIDER.read_text()
    provider = tmp_path / "provider_probe.cpp"
    provider.write_text(source)
    monkeypatch.setattr(joint.qkv.base, "_PROVIDER", provider)
    baseline, limit = joint.compare(12500), joint.secret_limit()

    assert source.count(before) == 1
    provider.write_text(source.replace(before, after))
    with pytest.raises(ValueError, match=error):
        joint.compare(12500)
    with pytest.raises(ValueError, match=error):
        joint.secret_limit()

    provider.write_text(source)
    assert joint.compare(12500) == baseline
    assert joint.secret_limit() == limit
