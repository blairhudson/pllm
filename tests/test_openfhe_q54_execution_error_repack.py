import sys
from fractions import Fraction as F
from math import ceil, prod

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_repack as repack


@pytest.fixture(scope="module")
def pilot():
    return repack.replay()


def test_physical_and_metadata_scales(pilot):
    profile, _ = pilot
    public = repack.parameters.public_profile()
    a44, a25, a24 = (public.scale(n) for n in (44, 25, 24))
    state = profile.transition
    assert (profile.source_scale, profile.mask_scale, profile.product_scale) == (a44, a25, a44 * a25)
    assert (state.before, state.after) == ((25, 2, 2), (24, 1, 2))
    assert state.big_scale == public.big(25) != profile.product_scale
    assert state.divided_metadata_scale == state.output_scale == a24
    assert profile.correction == F(2251815755279565, 2251799813685248)
    assert -F("1.23e-16") < profile.gain - 1 < -F("1.21e-16")
    assert (profile.moduli[0], profile.moduli[-1]) == tuple(
        prod(prime for prime, _ in public.q[:n]) for n in (24, 44)
    )
    assert state.digits[1] == F(
        25 * 39 * repack.N**2 * prod(prime for prime, _ in public.q[:25]),
        prod(prime for prime, _ in public.p),
    )
    with pytest.raises(ValueError, match="basis/root digest"):
        repack._profile(public._replace(p=public.p[::-1]))


def test_generated_conditional_budget_and_wrap(pilot):
    profile, phases = pilot
    assert repack.replay(repack.PILOT, global_radius=repack.PILOT) == pilot
    assert [phase.live_slots for phase in phases] == [32768, 40960, 49152]
    assert [phase.rotations for phase in phases] == [(12, 8, 2, 1), (6, 6, 2, 1), (6, 5, 2, 1)]
    assert [phase.pinned_rotations for phase in phases] == [(13, 1), (11, 1), (10, 1)]
    assert [phase.adds for phase in phases] == [7, 5, 5]
    assert [phase.masks for phase in phases] == [7, 4, 4]
    assert [tuple(ceil(x * 10**9) for x in p.magnitudes) for p in phases] == [
        (2081442410, 758471251, 758471251),
        (1275488760, 648339813, 758471251),
        (1587067394, 586662536, 758471251),
    ]
    last = phases[-1].charges
    assert last.live == profile.gain * repack.PILOT
    assert last.drift == abs(profile.gain - 1)
    assert last.leakage == 30 * repack.MASK_ERROR * (repack.KV_CAP + repack.PILOT) * profile.normalized
    denominator = profile.transition.dropped_prime * profile.transition.output_scale
    assert last.switches == 101 * profile.switch_numerator / denominator
    assert last.drops == 3 * F(65536 + 4096 * 500, profile.transition.output_scale)
    assert [ceil(p.charges.total * 10**15) for p in phases] == [8935303175, 9447137083, 9958970991]
    assert last.total < F("9.959e-6") < repack.GATE
    for p, checks in zip(phases, (91, 66, 64), strict=True):
        assert len(p.trace) == checks
        assert [c.towers for c in p.trace[:20]] == list(range(44, 24, -1))
        assert [c.towers for c in p.trace[-3:]] == [25, 24, 24]
        assert min(c.headroom for c in p.trace) == 983


def test_uniform_envelope_matches_generated_caps_without_using_generated_data(pilot, monkeypatch):
    def refuse(*_):
        pytest.fail("explicit extents must not inspect generated samples")

    monkeypatch.setattr(repack, "_generated_magnitude_ratios", refuse)
    profile, phases = repack.conditional_uniform_envelope(
        repack.PILOT, global_radius=repack.PILOT, clear_v_extent=repack.V_CAP, clear_kv_extent=repack.KV_CAP
    )
    assert profile == pilot[0]
    for explicit, generated in zip(phases, pilot[1], strict=True):
        assert explicit.charges == generated.charges
        assert explicit.trace == generated.trace


@pytest.mark.parametrize(
    ("selected_units", "total_units", "raw_units", "passes"),
    [
        (5094942237, (8975745165, 11399293219, 13822841271), (8975745165, 10918751668, 12861758170),
         (True, False, False)),
        (9194944652, (13075747580, 15499295634, 17922843686), (13075747580, 15018754083, 16961760585),
         (False, False, False)),
    ],
    ids=("zero-incoming", "rms-included"),
)
def test_uniform_and_raw_prefix_envelopes_with_trained_k4_observer_bounds(
    selected_units, total_units, raw_units, passes
):
    # openfhe_six_row_observer.md at 59d3593d: same full KV bound and
    # extents for both cases, even when the selected V floor omits RMS error.
    unit = F(1, 10**15)
    selected, global_kv = selected_units * unit, 110506747584 * unit
    clear_v, clear_kv = 304634720141883 * unit, 130393770696242882 * unit
    profile, phases = repack.conditional_uniform_envelope(
        selected, global_radius=global_kv, clear_v_extent=clear_v, clear_kv_extent=clear_kv
    )
    raw_profile, raw_phases = repack.conditional_prefix_envelope(
        selected, global_radius=global_kv, clear_v_extent=clear_v, clear_kv_extent=clear_kv
    )
    assert raw_profile == profile
    scale = profile.transition.output_scale
    denominator = profile.transition.dropped_prime * scale
    for count, (phase, masks, switches, checks) in enumerate(zip(
        phases, (14, 22, 30), (45, 74, 101), (91, 66, 64), strict=True
    ), 1):
        assert phase.magnitudes == (clear_kv, clear_v, clear_v)
        assert phase.charges == repack.Charges(
            live=profile.gain * selected,
            drift=abs(profile.gain - 1) * clear_v,
            leakage=masks * repack.MASK_ERROR * (clear_kv + global_kv) * profile.normalized,
            switches=switches * profile.switch_numerator / denominator,
            drops=count * F(65536 + 4096 * 500, scale),
        )
        assert len(phase.trace) == checks
        assert min(check.headroom for check in phase.trace) == 984
    assert tuple(ceil(p.charges.total / unit) for p in phases) == total_units
    assert tuple(p.charges.total <= repack.GATE for p in phases) == passes
    assert tuple(ceil(p.charges.total / unit) for p in raw_phases) == raw_units
    assert tuple(p.charges.total <= repack.GATE for p in raw_phases) == passes
    for ordinal, (legacy, raw) in enumerate(zip(phases, raw_phases, strict=True)):
        assert (raw.prefix, raw.selected_slots, raw.live_slots) == (
            legacy.prefix, legacy.selected_slots, legacy.live_slots,
        )
        # Every source, mask, add, repeat and rotation check is identical.
        transport_checks = len(legacy.trace) - 4
        assert raw.trace[:transport_checks] == legacy.trace[:transport_checks]
        states = [("raw append", 25)]
        if ordinal:
            states.append(("raw prefix add", 25))
        states += [("raw prefix pre-division with centered remainder", 25), ("raw prefix copy drop / SSA2", 24)]
        assert [(c.state, c.towers) for c in raw.trace[transport_checks:]] == states
        assert min(c.headroom for c in raw.trace) == 984
        old, new = legacy.charges, raw.charges
        assert (new.live, new.drift, new.leakage, new.switches) == (old.live, old.drift, old.leakage, old.switches)
        assert new.drops == profile.transition.rounding
        assert old.total - new.total == ordinal * new.drops


@pytest.mark.parametrize(
    ("include_remainder", "state"),
    [(False, "raw prefix add"), (True, "raw prefix pre-division with centered remainder")],
)
def test_raw_prefix_wrap_checks_combined_q25_owner(include_remainder, state):
    profile = repack._profile(repack.parameters.public_profile())
    v_extent, kv_extent = F(1, 3), F(131)
    q25_half = F(profile.moduli[1], 2)
    remainder = profile.transition.rounding / profile.normalized if include_remainder else 0
    boundary = ((q25_half - 101 * profile.switch_numerator) / profile.product_scale
                - profile.correction * v_extent - remainder)
    global_kv = boundary / (30 * repack.MASK_ERROR) - kv_extent
    with pytest.raises(repack.wrap.WrapRefusal) as refused:
        repack.conditional_prefix_envelope(
            0, global_radius=global_kv, clear_v_extent=v_extent, clear_kv_extent=kv_extent,
        )
    assert refused.value.prefix == 6
    assert (refused.value.check.towers, refused.value.check.state) == (25, state)


@pytest.mark.parametrize(("selected", "total_units"), [
    (F("5.094942237e-6"), (5818639978, 5818924524, 5818925362)),
    (F("9.194944652e-6"), (9918642393, 9918926939, 9918927777)),
])
def test_structured_raw_prefix_uses_support_mass_once(selected, total_units):
    from examples.benchmarks import openfhe_q54_repack_support as support

    extents = dict(global_radius=F("0.000110506747584"), clear_v_extent=F("0.304634720141883"),
                   clear_kv_extent=F("130.393770696242882"))
    profile, uniform = repack.conditional_prefix_envelope(selected, **extents)
    structured_profile, structured = repack.conditional_prefix_envelope(selected, structured=True, **extents)
    assert structured_profile == profile
    assert tuple(ceil(p.charges.total * 10**15) for p in structured) == total_units
    assert all(p.charges.total <= repack.GATE for p in structured)
    mask_error = min(repack.MASK_ERROR, F(4096, 1) / profile.mask_scale)
    for coarse, tight in zip(uniform, structured, strict=True):
        mass = support.prefix_mask_mass(tight.prefix, **extents)
        assert tight.charges.leakage == mass * mask_error * profile.normalized < coarse.charges.leakage
        assert coarse.charges.total - tight.charges.total == coarse.charges.leakage - tight.charges.leakage
        assert tight.trace[:-2] == coarse.trace[:-2]


def test_tagged_repeat_wraps_across_physical_replicas():
    term, *_ = repack._repack(4, 4, 0, lambda *_: None)
    assert tuple(term.tags[[0, repack.HALF, repack.ORBIT - repack.HALF]]) == (
        5, repack.PERIOD + 5, 5,
    )
    padded = np.arange(repack.ORBIT) % repack.PERIOD % repack.STRIDE == 16
    assert not term.tags[padded].any()
    with pytest.raises(ValueError, match="overlap|tagged V append"):
        repack._repack(4, 4, 0, lambda *_: None, baby_step=-1)


def test_replay_magnitude_diagnostics_are_isolated(monkeypatch):
    _, phases = repack.replay()
    expected = tuple(tuple(x.as_integer_ratio() for x in p.magnitudes) for p in phases)
    assert ceil(phases[0].magnitudes[0] * 10**9) == 2081442410
    for phase in phases:
        for magnitude in phase.magnitudes:
            monkeypatch.setattr(magnitude, "_numerator", 0)

    _, replayed = repack.replay()
    assert tuple(tuple(x.as_integer_ratio() for x in p.magnitudes) for p in replayed) == expected
    assert tuple(p.charges for p in replayed) == tuple(p.charges for p in phases)


def test_larger_source_radius_and_stale_gain_fail_gate():
    _, phases = repack.replay(F("8.5e-6"))
    assert phases[1].charges.total < repack.GATE < phases[2].charges.total
    _, stale = repack.replay(compensate=False)
    assert stale[-1].charges.drift > F("7e-6")
    assert stale[-1].charges.total > repack.GATE
    with pytest.raises(ValueError, match="exact nonnegative"):
        repack.replay(8.4e-6)


def test_split_disk_exact_global_limit_and_neighbors(pilot):
    profile, common = pilot
    lo, hi = F("0.734256328865"), F("0.734256328866")
    limit = repack.global_radius_limit()
    assert lo < limit < hi
    slope = 30 * repack.MASK_ERROR * profile.normalized
    assert (limit - repack.PILOT) * slope == repack.GATE - common[-1].charges.total
    for global_kv in (lo, limit, hi):
        _, split = repack.replay(global_radius=global_kv)
        for old, new in zip(common, split, strict=True):
            a, b = old.charges, new.charges
            assert (a.live, a.drift, a.switches, a.drops) == (b.live, b.drift, b.switches, b.drops)
            assert new.trace[-1].headroom >= 983
        assert split[1].charges.total < repack.GATE
        assert split[-1].charges.total - repack.GATE == (global_kv - limit) * slope
    assert repack.global_radius_limit(F("8.5e-6")) is None


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], "Uniform global KV limit in 1e-12 units: 734256328865 within bound; "
             "734256328866 exceeds bound."),
        (["--source-radius", "8.44102900753389e-6"],
         "No admissible 1e-12 grid point for the uniform global KV radius."),
        (["--source-radius", "8.5e-6"], "No global radius >= selected passes this uniform bound."),
    ],
)
def test_cli_uniform_global_radius_grid(args, expected, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["repack", *args])
    repack.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2] == expected


@pytest.mark.parametrize("kv_extent", ["0", "1/3"])
def test_cli_explicit_extents_accept_exact_zero_and_fraction(kv_extent, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "repack", "--source-radius", "0", "--global-radius", "0",
        "--clear-v-extent", "0", "--clear-kv-extent", kv_extent,
    ])
    repack.main()
    output = capsys.readouterr().out
    assert output.startswith("Conditional uniform 4/1/1 V only (caller-supplied bounds)")
    assert f"selected V radius=0, global KV radius=0, clear KV<={kv_extent}, clear V<=0" in output
    assert output.count(": PASS") == 3
    assert "Generated" not in output


@pytest.mark.parametrize("flag", ["--clear-v-extent", "--clear-kv-extent"])
def test_cli_requires_paired_explicit_extents(flag, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["repack", flag, "0"])
    with pytest.raises(SystemExit) as refused:
        repack.main()
    assert refused.value.code == 2
    assert "--clear-v-extent and --clear-kv-extent must be supplied together" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--structured-masks", "--clear-v-extent", "0", "--clear-kv-extent", "0"],
         "--structured-masks requires --raw-prefix"),
        (["--raw-prefix"], "--raw-prefix requires both --clear-v-extent and --clear-kv-extent"),
        (["--raw-prefix", "--structured-masks", "--clear-kv-extent", "0"],
         "--raw-prefix requires both --clear-v-extent and --clear-kv-extent"),
    ],
)
def test_cli_raw_prefix_requires_explicit_extents_and_structured_requires_raw(
    args, message, monkeypatch, capsys
):
    monkeypatch.setattr(sys, "argv", ["repack", *args])
    with pytest.raises(SystemExit) as refused:
        repack.main()
    assert refused.value.code == 2
    assert message in capsys.readouterr().err


def test_cli_raw_prefix(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "repack", "--raw-prefix", "--clear-v-extent", "0", "--clear-kv-extent", "1/3",
    ])
    repack.main()
    output = capsys.readouterr().out
    assert output.startswith("Conditional raw-prefix 4/1/1 V only (uniform masks, caller-supplied bounds)")
    assert "one drop term per SSA2 copy" in output
    assert output.count(": PASS") == 3
    assert "Uniform global KV limit" not in output


def test_all_physical_masks_use_only_selected_post_bias_v_slots(pilot):
    _, phases = pilot
    assert [phase.selected_slots for phase in phases] == [4096, 1024, 1024]
    for count, ((rows, prefix), phase) in enumerate(zip(repack.SHAPES, phases, strict=True)):
        masks = []

        def capture(state, term):
            if state == "mask plaintext":
                masks.append(term.tags != 0)

        repack._repack(rows, prefix, count, capture)
        assert len(masks) == phase.masks
        visits = sum(masks).reshape(16, 2, 64, 32)
        expected = np.zeros_like(visits)
        expected[:, 0, :, 4:4 + rows] = 4
        assert np.array_equal(visits, expected)


@pytest.mark.parametrize("explicit", [False, True])
def test_split_disk_wrap_uses_global_kv_before_restriction_and_in_products(explicit):
    clear_v, clear_kv = (F(1, 3), F(131)) if explicit else (repack.V_CAP, repack.KV_CAP)

    def run(global_radius):
        if explicit:
            return repack.conditional_uniform_envelope(
                repack.PILOT, global_radius=global_radius, clear_v_extent=clear_v, clear_kv_extent=clear_kv
            )
        return repack.replay(global_radius=global_radius)

    profile, phases = run(repack.PILOT)
    q24, q25, *_, q44 = profile.moduli
    for modulus, towers, state in ((q44, 44, "source input"), (q25, 25, "exact level restriction")):
        # At exact half-modulus, uniqueness already fails; small selected
        # radius must not conceal the much larger all-slot global debt.
        boundary = modulus / (2 * profile.source_scale) - clear_kv
        with pytest.raises(repack.wrap.WrapRefusal) as refused:
            run(boundary)
        assert (refused.value.check.towers, refused.value.check.state) == (towers, state)

    boundary = q25 / (2 * profile.product_scale)
    global_kv = ((boundary - profile.correction * (clear_v + repack.PILOT))
                 / repack.MASK_ERROR - clear_kv)
    assert 2 * profile.source_scale * (clear_kv + global_kv) < q25
    with pytest.raises(repack.wrap.WrapRefusal) as refused:
        run(global_kv)
    assert (refused.value.check.towers, refused.value.check.state) == (25, "plaintext product")

    boundary = q24 / (2 * profile.transition.output_scale)
    slope = 30 * repack.MASK_ERROR * profile.normalized
    global_kv = repack.PILOT + (boundary - clear_v - phases[-1].charges.total) / slope
    with pytest.raises(repack.wrap.WrapRefusal) as refused:
        run(global_kv)
    assert refused.value.prefix == 6
    assert (refused.value.check.towers, refused.value.check.state) == (24, "resident cache / SSA2")


def test_split_disk_refuses_hostile_values_and_caller_routes():
    class HostileFraction(F):
        def __ge__(self, other):
            pytest.fail("caller comparison invoked")

    class HostileInt(int):
        def __int__(self):
            pytest.fail("caller conversion invoked")

    forged = F(1, 2)
    object.__setattr__(forged, "_denominator", 0)
    for invalid in (True, 0.75, F(-1, 2), HostileFraction(3, 4), HostileInt(1), forged):
        with pytest.raises(ValueError, match="exact nonnegative global"):
            repack.replay(global_radius=invalid)
        with pytest.raises(ValueError, match="exact nonnegative selected"):
            repack.replay(invalid, global_radius=1)
        with pytest.raises(ValueError, match="exact nonnegative clear V extent"):
            repack.conditional_uniform_envelope(0, global_radius=0, clear_v_extent=invalid, clear_kv_extent=1)
        with pytest.raises(ValueError, match="exact nonnegative clear KV extent"):
            repack.conditional_uniform_envelope(0, global_radius=0, clear_v_extent=0, clear_kv_extent=invalid)
    with pytest.raises(ValueError, match="global KV radius must cover selected"):
        repack.replay(global_radius=repack.PILOT / 2)
    with pytest.raises(TypeError, match="routes"):
        repack.replay(global_radius=1, routes=())


def test_uniform_envelope_requires_nested_bounds():
    with pytest.raises(ValueError, match="global KV radius must cover selected"):
        repack.conditional_uniform_envelope(1, global_radius=0, clear_v_extent=0, clear_kv_extent=0)
    with pytest.raises(ValueError, match="clear KV extent must cover clear V extent"):
        repack.conditional_uniform_envelope(0, global_radius=0, clear_v_extent=1, clear_kv_extent=0)
    with pytest.raises(ValueError, match="exact nonnegative global"):
        repack.conditional_uniform_envelope(0, global_radius=None, clear_v_extent=0, clear_kv_extent=0)


def test_raw_prefix_requires_nested_bounds_and_boolean_mask_control():
    with pytest.raises(ValueError, match="global KV radius must cover selected"):
        repack.conditional_prefix_envelope(1, global_radius=0, clear_v_extent=0, clear_kv_extent=0)
    with pytest.raises(ValueError, match="clear KV extent must cover clear V extent"):
        repack.conditional_prefix_envelope(0, global_radius=0, clear_v_extent=1, clear_kv_extent=0)
    with pytest.raises(ValueError, match="invalid structured mask control"):
        repack.conditional_prefix_envelope(0, global_radius=0, clear_v_extent=0, clear_kv_extent=0, structured=1)
