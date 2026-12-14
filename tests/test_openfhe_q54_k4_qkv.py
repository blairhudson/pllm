"""Generated CPU tests for the conditional raw K4-to-KV diagnostic."""

from dataclasses import astuple, replace
from fractions import Fraction as F
from functools import partial
from struct import pack_into

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_qkv as qkv
from examples.benchmarks.qwen_ckks_qkv import projection_table


def _table(rows, prefix, projections):
    u = qkv.U
    c, s = u.default_rotary_coefficients(np.array(u.POSITIONS), u.FEATURES, u.THETA)
    active = slice(prefix - rows, prefix)
    return projection_table(projections, c[0, 0, active].astype(np.float64),
                            s[0, 0, active].astype(np.float64), attention_layout=True)


@pytest.fixture(scope="module")
def phase():
    u = qkv.U
    staged, _, _ = u._generated_composition_operands()
    rows, prefix = 1, 6
    plan = u.normalization_plan(staged[1], u.EPSILON, rows, input_towers=54, rotation_keys=u.ROTATION_KEYS,
                                early_reductions=True, inverse_gain=4,
                                inverse_root=partial(u._refined_input_inverse, rms_rescale=4))
    box, _, _ = u._program(plan, (u._point(u.pack_rows(staged[0][-rows:])),), (54,), 45, rows=rows)
    return rows, prefix, box, _table(rows, prefix, staged[2]), staged[2]


def test_generated_k4_screen_reports_pilot_miss_without_native_reads(phase, monkeypatch):
    def forbidden(*args):
        pytest.fail("K4 diagnostic called a legacy replay/source path")

    monkeypatch.setattr(qkv, "_normalized", forbidden)
    monkeypatch.setattr(qkv, "_check_source", forbidden)
    monkeypatch.setattr(qkv.base, "_PROVIDER", None)
    radius = np.zeros(qkv.ORBIT)
    zero = qkv._k4_screen(*phase, radius)
    assert all(type(bound) is F and bound > 0 for bound in astuple(zero)[:-1])
    assert type(zero.wrap_bits) is int and zero.wrap_bits > 0
    assert zero.selected_floor == zero.selected_error < qkv.V_GATE
    assert zero.global_error >= zero.selected_error
    assert zero.clear_extent >= zero.clear_v_extent

    # Increase the raw all-root radius far above the pilot. The screen still
    # reports finite diagnostics and checks wrap at this actual radius.
    radius[:] = 1
    miss = qkv._k4_screen(*phase, radius)
    assert miss.selected_floor == zero.selected_floor
    assert miss.selected_error > qkv.V_GATE and miss.global_error > qkv.KV_GATE
    assert miss.wrap_bits < zero.wrap_bits


def test_high_v_mass_reports_zero_incoming_intercept_miss(phase):
    rows, prefix, box, _, (q, k, (v, vb)) = phase
    projections = (q, k, (v * 32, vb))
    result = qkv._k4_screen(rows, prefix, box, _table(rows, prefix, projections),
                            projections, np.zeros(qkv.ORBIT))
    assert result.selected_error == result.selected_floor > qkv.V_GATE


def test_directed_sparse_oracle_crosses_replicas_and_charges_encoded_zeros(monkeypatch):
    n, period = qkv.ORBIT, qkv.PERIOD
    _, gamma, output = qkv._profiles()
    weights = np.zeros((1024, 1024, 1))
    dest = n - 60
    # Giant +32, then baby +28: the unique nonzero V coefficient
    # reaches raw root 0 across the physical orbit boundary.
    weights[15, ((dest + 32) % period) // 4, 0] = -2
    x = np.zeros(period)
    x[0] = 1 / 8
    pre_bias = np.zeros((2, period))
    pre_bias[:, dest % period] = -1 / 4
    clear = pre_bias.copy()
    clear[:, dest % period] += 1 / 2
    clear[:, 0] = 2  # K bias dominates the clear KV extent.
    slots_v = np.flatnonzero(np.arange(n) % 32 == 4)
    giants = np.zeros(n)
    giants[5 * period + 4] = 2**-16  # Different replica dominates intercept.
    babies = np.zeros((8, n))
    babies[7, n - 28] = 2**-24  # At dest after +32; this is already Q45-normalized.
    monkeypatch.setattr(qkv, "_switches", lambda *_, **__: (babies, giants))

    error = np.zeros(n)
    error[0] = 2**-16
    error[period + 2] = 2**16  # Inactive row: only encoded-zero paths can read it.
    result = qkv._phase(qkv.RAW, 6, (x, x), weights, clear, pre_bias, slots_v, gamma_error=error)
    gain = output.gain * gamma.gain
    enc = qkv.E
    base = output.gain * (gamma.error * 1024 * enc + gamma.gain * enc / 8) + output.error + enc
    floor = base + output.gain * F(2)**-16
    selected = (base + output.gain * (2 * gamma.error + (2 + enc) * F(2)**-24)
                + abs(gain - 1) / 4 + gain * (2 + enc) * F(2)**-16)
    all_roots = base - gain * enc / 8 + gain * enc * 2**16
    for observed, exact in ((result.selected_floor, floor), (result.selected_error, selected),
                            (result.global_error, all_roots)):
        assert exact <= observed <= exact * (1 + F(2)**-39)
    assert result.selected_floor > qkv.V_GATE
    assert result.clear_v_extent == F(1, 4) and result.clear_extent == 2


@pytest.mark.parametrize("kind", ["box-dtype", "box-order", "box-padding", "box-nonfinite", "error-dtype",
                                 "error-shape", "error-negative", "error-nonfinite", "phase", "state"])
def test_refuses_invalid_inputs(phase, kind, monkeypatch):
    rows, prefix, box, table, projections = phase
    error = np.zeros(qkv.ORBIT)
    if kind == "box-dtype":
        box = tuple(x.astype(np.float32) for x in box)
    elif kind == "box-order":
        box = (np.ones(qkv.PERIOD), np.zeros(qkv.PERIOD))
    elif kind in ("box-padding", "box-nonfinite"):
        box = tuple(x.copy() for x in box)
        box[1][1] = np.inf if kind == "box-nonfinite" else 1
    elif kind == "error-dtype":
        error = error.astype(np.float32)
    elif kind == "error-shape":
        error = error[:qkv.PERIOD]
    elif kind in ("error-negative", "error-nonfinite"):
        error[-1] = -1 if kind == "error-negative" else np.nan
    elif kind == "phase":
        prefix = 4
    elif kind == "state":
        monkeypatch.setattr(qkv, "RAW", qkv.STOCK)
    with pytest.raises(ValueError, match="K4"):
        qkv._k4_screen(rows, prefix, box, table, projections, error)


@pytest.mark.parametrize(("location", "error"), [
    (1024**2, "KV weight"),  # K coefficient
    (1024**2 + 1, "KV weight"),  # V coefficient
    (1024**2 + 2, "KV weight or diagonal padding"),  # unused output channel
    (-4096, "KV bias"),  # K bias
    (-4096 + 5, "KV bias or inactive padding"),  # inactive row of V bias
])
def test_binds_kv_weights_bias_and_padding(phase, location, error):
    rows, prefix, box, table, projections = phase
    changed = bytearray(table)
    pack_into("<d", changed, (location % (len(table) // 8)) * 8, 1.0)
    with pytest.raises(ValueError, match=error):
        qkv._k4_screen(rows, prefix, box, bytes(changed), projections, np.zeros(qkv.ORBIT))


@pytest.mark.parametrize("tile", [0, 1], ids=["query", "kv"])
def test_refuses_skipped_plaintext_diagonals_in_both_tiles(phase, tile):
    rows, prefix, box, _, projections = phase
    # Leave biases intact. Zero all weights on the tested tile in both the
    # source operands and table, so equality alone cannot catch the omission.
    projections = tuple(
        (np.zeros_like(weights), bias) if int(index > 0) == tile else (weights, bias)
        for index, (weights, bias) in enumerate(projections)
    )
    with pytest.raises(ValueError, match="encoded term or giant count"):
        qkv._k4_screen(rows, prefix, box, _table(rows, prefix, projections),
                       projections, np.zeros(qkv.ORBIT))


def test_refuses_centered_wrap_at_actual_radius(phase, monkeypatch):
    _, gamma, output = qkv._profiles()
    profile = qkv._profiles()[0]
    # Keep hypotheses unchanged except the terminal centered modulus, so a
    # pilot-radius check passes while the tested raw radius must refuse.
    monkeypatch.setattr(qkv, "_profiles", lambda: (profile, gamma, replace(output, output_modulus=2**58)))
    qkv._k4_screen(*phase, np.zeros(qkv.ORBIT))
    with pytest.raises(ValueError, match="centered wrap"):
        qkv._k4_screen(*phase, np.ones(qkv.ORBIT) * 1000)


def test_work_check_interrupts_during_incoming_accumulation(phase, monkeypatch):
    original = qkv._switches
    in_error_loop = False

    class Cancelled(Exception):
        pass

    def switches(*args, **kwargs):
        nonlocal in_error_loop
        result = original(*args, **kwargs)
        in_error_loop = True
        return result

    def check_work():
        if in_error_loop:
            raise Cancelled

    monkeypatch.setattr(qkv, "_switches", switches)
    with pytest.raises(Cancelled):
        qkv._k4_screen(*phase, np.zeros(qkv.ORBIT), check_work=check_work)
