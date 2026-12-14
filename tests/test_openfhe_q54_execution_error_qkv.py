from dataclasses import replace
from fractions import Fraction as F
from math import ceil, floor, prod
from struct import pack_into

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_qkv as qkv


def test_physical_scales_digits_and_directed_keys():
    public, gamma, output = qkv._profiles()
    a46, a45, a44 = (public.scale(n) for n in (46, 45, 44))
    assert gamma.product == a46**2 != public.big(46)
    assert output.product == a45**2 != public.big(45)
    assert (gamma.metadata_after, output.metadata_after) == (a45, a44)
    assert (gamma.prime, output.prime) == (4398088716289, 4398070628353)
    assert F("1.65e-17") < gamma.gain - 1 < F("1.66e-17")
    assert -F("1.88e-16") < output.gain - 1 < -F("1.87e-16")
    assert gamma.error * a45 == output.error * a44 == qkv.N // 2 + qkv.base.S * 500
    q, p = (tuple(prime for prime, _ in limbs) for limbs in (public.q, public.p))
    for towers in (45, 46):
        assert qkv._digits(public, towers) == tuple(
            F(len(digit) * 39 * qkv.N**2 * prod(digit), prod(p))
            for digit in (q[:27], q[27:towers])
        )
    qkv._orbits()  # Complete directed automorphism/replica check.
    stock, stock_giants = qkv._switches(qkv.STOCK)
    raw, raw_giants = qkv._switches(qkv.RAW)
    assert not stock[0].any() and not raw[0].any()
    assert np.array_equal(stock_giants, raw_giants)
    for root in (0, 1, qkv.ORBIT - 4):
        numerator = F(float(qkv._numerator(45)[root]))
        assert numerator / a45 <= F(float(stock[1][root]))
        numerator = F(float(qkv._numerator(46)[root]))
        assert numerator / (gamma.prime * a45) <= F(float(raw[1][root]))
        assert raw[1][root] < stock[1][root] / 10**12
        # Earlier switches enter the last baby through successive +4 reads.
        chain = sum(F(float(qkv._numerator(45)[(root + i * 4) % qkv.ORBIT])) for i in range(7)) / a45
        assert chain <= F(float(stock[7][root]))


@pytest.mark.parametrize("field", ["product", "scale", "metadata_after"])
def test_drop_fractions_are_caller_owned(field, monkeypatch):
    clean_public, *clean = qkv._profiles()
    public, *drops = qkv._profiles()
    assert public == clean_public and drops == clean
    for drop in drops:
        value = getattr(drop, field)
        monkeypatch.setattr(value, "_numerator", 2 * value.numerator)
    assert drops != clean
    assert qkv._profiles() == (clean_public, *clean)
    for drop in clean:
        assert drop.scale == clean_public.scale(drop.towers - 1)


@pytest.mark.parametrize("towers", [45, 46])
def test_numerator_views_share_only_readonly_bytes(towers):
    baseline = qkv._numerator(towers)
    values = qkv._numerator(towers)
    assert values is not baseline and type(values.base) is bytes and values[0] > 0
    with pytest.raises(ValueError, match="WRITEABLE"):
        values.setflags(write=True)
    np.testing.assert_array_equal(qkv._numerator(towers), baseline)


def test_switch_work_arrays_and_orbit_cannot_change_warm_raw_bounds():
    baseline = qkv.replay()
    babies, giants = qkv._switches(qkv.RAW)
    assert babies[1].any() and giants.any()
    babies[1].fill(0)
    babies[-1] = np.zeros(qkv.ORBIT)
    giants.fill(0)
    slots = qkv._orbits()
    slots.setflags(write=True)
    slots[:] = 0
    assert qkv.replay() == baseline


@pytest.mark.parametrize(("arm", "changes", "error"), [
    (qkv.STOCK, {"baby_step": -4}, "direction"),
    (qkv.RAW, {"giant_step": -32}, "direction"),
    (qkv.RAW, {"baby_state": (46, 1)}, "scale degree"),
    (qkv.RAW, {"giant_state": (45, 1)}, "scale degree"),
    (qkv.STOCK, {"gamma_drops": 8}, "multiplicity"),
    (qkv.RAW, {"gamma_drops": 1}, "multiplicity"),
    (qkv.RAW, {"gamma_drops": 7}, "multiplicity"),
    (qkv.STOCK, {"giant_switches": 128}, "multiplicity"),
    (qkv.RAW, {"output_drops": 0}, "multiplicity"),
])
def test_rejects_wrong_schedule(arm, changes, error):
    with pytest.raises(ValueError, match=error):
        qkv._switches(replace(arm, **changes))


def test_rejects_changed_stock_source_rotation():
    source = qkv.base._PROVIDER.read_text()
    bad = source.replace("EvalRotate(input, stride);", "EvalRotate(input, -stride);", 1)
    with pytest.raises(ValueError, match="audited Q54 source region differs: void accumulate_dense_projection"):
        qkv._check_source(bad)


@pytest.mark.parametrize(("before", "after", "region"), [
    ("unary_dense_width = refresh_slots / unary_dense_stride", "unary_dense_width = 512", "unary dense geometry"),
    ("unary_dense_tiles = 2", "unary_dense_tiles = 1", "unary dense geometry"),
    ("unary_dense_stride = 4", "unary_dense_stride = 8", "unary dense geometry"),
    ("refresh_slots = 4096", "refresh_slots = 2048", "refresh geometry"),
])
def test_rejects_provider_geometry_drift(before, after, region):
    original = f"constexpr uint32_t {before};"
    changed = f"constexpr uint32_t {after};"
    source = qkv.base._PROVIDER.read_text()
    assert source.count(original) == 1
    for replacement in (changed, f"/*\n{original}\n*/\n{changed}", f"// {original}\n{changed}"):
        with pytest.raises(ValueError, match=f"audited Q54 QKV {region} differs"):
            qkv._check_source(source.replace(original, replacement))


def test_rejects_commented_geometry_region():
    source = qkv.base._PROVIDER.read_text()
    start = source.index("\nstd::vector<double> read_block_diagonals(")
    operator = source.index("\nstd::vector<uint32_t> operator_indices(", start)
    end = source.index("\n}", operator) + 2
    region = source[start:end]
    changed = region.replace("unary_dense_tiles = 2;", "unary_dense_tiles = 1;")
    bad = source[:start] + f"\n/*{region}\n*/" + changed + source[end:]
    with pytest.raises(ValueError, match="audited Q54 QKV unary dense geometry differs"):
        qkv._check_source(bad)


@pytest.mark.parametrize(("name", "value"), [
    ("ROWS", 8), ("WIDTH", 512), ("TILES", 1), ("PERIOD", 2048), ("BABIES", 4),
])
def test_rejects_python_geometry_drift(monkeypatch, name, value):
    source = qkv.base._PROVIDER.read_text()
    qkv._check_source(source)
    monkeypatch.setattr(qkv, name, value)
    with pytest.raises(ValueError, match="Python Q54 QKV geometry differs"):
        qkv._check_source(source)


def test_generated_gates_exact_boundary_and_local_wrap():
    stock, raw = qkv.replay()
    assert [p.selected_count for p in raw] == [4096, 1024, 1024]
    assert [ceil(p.baby_only * 10**12) for p in stock] == [20940149, 19960965, 19960965]
    assert all(p.incoming_limit is None and p.selected_floor > qkv.V_GATE for p in stock)
    assert [ceil(p.selected_floor * 10**12) for p in raw] == [5832652, 5832588, 5832443]
    boundary = min((p.boundary for p in raw), key=lambda b: b.limit)
    rounded = floor(boundary.limit * 10**12)
    assert rounded == 334048
    assert boundary.slot % 32 in range(4, 8)
    assert boundary.error(boundary.limit) == qkv.V_GATE
    assert boundary.error(F(rounded, 10**12)) <= qkv.V_GATE < boundary.error(F(rounded + 1, 10**12))
    assert all(p.boundary.error(boundary.limit) <= qkv.V_GATE for p in raw)
    assert [ceil(p.all_slots(F("1e-5")) * 10**12) for p in (*stock, *raw)] == [
        331484454, 316047384, 331283770, 163728238, 163723185, 163721773,
    ]
    assert all(p.global_floor >= p.selected_floor and p.all_slots(F("1e-5")) < qkv.KV_GATE
               and p.wrap_bits >= 1816 for p in (*stock, *raw))


def test_returned_phases_and_nested_boundaries_are_caller_owned():
    original = qkv.replay()
    stock, raw = qkv.replay()
    assert (stock, raw) == original
    for phase in (*stock, *raw):
        for field in ("clear_extent", "selected_floor", "baby_only", "global_floor", "global_slope"):
            getattr(phase, field)._numerator = 0
        object.__setattr__(phase, "prefix", -1)
        if phase.boundary is not None:
            phase.boundary.slope._numerator = 0
            phase.boundary.constant._numerator = 0
            object.__setattr__(phase.boundary, "slot", -1)
    assert (stock, raw) != original
    assert qkv.replay() == original


def test_warm_replay_rechecks_provider_and_schedule(tmp_path, monkeypatch):
    source = qkv.base._PROVIDER.read_text()
    provider = tmp_path / "provider_probe.cpp"
    provider.write_text(source)
    monkeypatch.setattr(qkv.base, "_PROVIDER", provider)
    original = qkv.replay()

    stride = "unary_dense_stride = 4"
    assert source.count(stride) == 1
    provider.write_text(source.replace(stride, "unary_dense_stride = 8"))
    with pytest.raises(ValueError, match="Q54 QKV unary dense geometry differs"):
        qkv.replay()

    provider.write_text(source)
    with monkeypatch.context() as changed:
        changed.setattr(qkv.U, "QKV_TOWERS", 43)
        with pytest.raises(ValueError, match="wrong generated QKV phase/state schedule"):
            qkv.replay()
    assert qkv.replay() == original


def test_generated_gamma_mask_weights_and_projection_padding(monkeypatch):
    u = qkv.U
    staged, binding, skip = u._generated_composition_operands()
    source, norm, table, _, _ = u._checked_generated_candidate(staged, binding, skip).phases[-1]
    box = qkv._normalized(source, norm, staged[1], 1)
    changed = bytearray(norm)
    pack_into("<d", changed, len(changed) - qkv.PERIOD * 8 + 8, 1.0)  # inactive row of first gamma feature
    with pytest.raises(ValueError, match="gamma weight or row/feature mask"):
        qkv._normalized(source, changed, staged[1], 1)
    cosine, sine = u.default_rotary_coefficients(np.array(u.POSITIONS), u.FEATURES, u.THETA)
    diags, bias = qkv._read_table(table, 1)
    diags, bias = diags.copy(), bias.copy()
    # Inject a term on an unused output channel instead of a selected V slot.
    diags[1, 0, 2, 0] = 1 / 1024
    monkeypatch.setattr(qkv, "_read_table", lambda *_: (diags, bias))
    with pytest.raises(ValueError, match="weight or diagonal padding"):
        qkv._dense(1, 6, box, table, staged[2], cosine[0, 0].astype(np.float64), sine[0, 0].astype(np.float64))
    diags[1, 0, 2, 0] = 0
    bias[1, 5] = 1 / 256
    with pytest.raises(ValueError, match="bias or inactive padding"):
        qkv._dense(1, 6, box, table, staged[2], cosine[0, 0].astype(np.float64), sine[0, 0].astype(np.float64))
