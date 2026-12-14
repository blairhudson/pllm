"""Generated CPU tests for the descriptor K4 RMS-to-QKV screen binding."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_residual as rms
from examples.benchmarks import openfhe_six_row_comparison as comparison


U = rms.U
_K4 = dict(refined=True, refined_rms=True, rms_rescale=4)
_SCALE = 10**15


@dataclass(frozen=True)
class Bound:
    selected_floor: F = F(3, 2 * _SCALE)
    selected_error: F = F(5, 2 * _SCALE)
    global_error: F = F(7, 2 * _SCALE)
    clear_extent: F = F(9, 2 * _SCALE)
    clear_v_extent: F = F(7, 2 * _SCALE)
    wrap_bits: int = 1


@pytest.mark.parametrize("value", [None, 0, 1, "true", np.bool_(True)])
def test_qkv_requires_a_builtin_boolean(value):
    with pytest.raises(ValueError, match="QKV envelope requires a boolean"):
        comparison.compare_delayed_clear(None, None, None, qkv_envelope=value, rms_envelope=True, **_K4)


def test_qkv_requires_rms_envelope():
    with pytest.raises(ValueError, match="QKV envelope requires the RMS envelope"):
        comparison.compare_delayed_clear(None, None, None, qkv_envelope=True, **_K4)


@pytest.mark.parametrize("use_kernel", [False, True], ids=["stub", "kernel"])
def test_generated_descriptor_streams_bound_raw_gamma_and_only_publishes_maxima(monkeypatch, use_kernel):
    observer, source = comparison.observer, comparison.source
    staged = observer._generated_operands(U, np, 643)
    binding = source.FixedTailSource(observer.TOKENS, observer.POSITIONS, observer.PHASES,
                                     source.descriptor_operand_digest(staged))
    skip = staged[0][:, :U.WIDTH].copy()
    semantic = U._compare_delayed_value_clear
    finite = rms._bound_k4_replay
    gamma = rms.Replay.gamma
    kernel = rms.qkv._k4_screen
    provider = rms.energy.base._PROVIDER
    read_text = type(provider).read_text
    live = []
    phases = []
    work = 0

    def check_work():
        nonlocal work
        work += 1

    def read_path(path, *args, **kwargs):
        assert path != provider, "descriptor QKV screen read provider source"
        return read_text(path, *args, **kwargs)

    def compare(owned, bound, candidate, **options):
        nonlocal descriptor, snapshot
        assert bound is binding and options["descriptor_k4"]
        assert candidate.wire.startswith(U._RESCALED_RMS_DESCRIPTOR_CLEAR)
        assert owned[1] is not staged[1] and owned[2] is not staged[2]
        descriptor, snapshot = candidate, owned
        return semantic(owned, bound, candidate, **options)

    def replay(candidate, weights, *, check_work, on_gamma):
        assert candidate is descriptor and weights is snapshot[1]
        assert check_work is observe
        return finite(candidate, weights, check_work=check_work, on_gamma=on_gamma)

    def capture_gamma(self, *args):
        nonlocal raw_debt
        assert all(array() is None for array in live)
        result = gamma(self, *args)
        raw_debt = ref(result[0])
        return result

    def screen(rows, prefix, box, table, projections, gamma_error, *, check_work):
        assert check_work is observe and work > 0
        check_work()
        ordinal = len(phases)
        assert (rows, prefix) == U.TWO_DECODE_SHAPES[ordinal]
        packed, norm, phase_table, *_ = descriptor.phases[ordinal]
        assert table is phase_table and projections is snapshot[2]
        assert gamma_error is raw_debt()
        assert gamma_error.shape == (65536,) and gamma_error.dtype == np.float64
        assert np.all(np.isfinite(gamma_error)) and np.all(gamma_error >= 0)
        assert np.any(gamma_error[np.arange(65536) % 4096 >= U.HIDDEN * U.ROWS] > 0)
        expected, _, _ = U._program(norm, (U._point(packed),), (U.Q,), U.RMS_TOWERS, rows=rows)
        for endpoint, known in zip(box, expected, strict=True):
            assert endpoint.shape == (4096,) and endpoint.dtype == np.float64
            np.testing.assert_array_equal(endpoint.view("<u8"), known.view("<u8"))
            lanes = endpoint.reshape(-1, U.ROWS)
            assert not lanes[U.HIDDEN:].any() and not lanes[:, rows:].any()
            assert np.all(np.any(lanes[:U.HIDDEN, :rows] != 0, axis=0))
        live[:] = [ref(gamma_error), *map(ref, box)]
        phases.append((rows, prefix))
        if use_kernel:
            return kernel(rows, prefix, box, table, projections, gamma_error, check_work=check_work)
        return (
            Bound(selected_floor=F(5, 2 * _SCALE), selected_error=F(9, 2 * _SCALE), global_error=F(9, 2 * _SCALE)),
            Bound(global_error=F(13, 2 * _SCALE), clear_v_extent=F(11, 2 * _SCALE), clear_extent=F(11, 2 * _SCALE)),
            Bound(clear_extent=F(15, 2 * _SCALE)),
        )[ordinal]

    descriptor = snapshot = raw_debt = None
    observe = check_work
    monkeypatch.setattr(type(provider), "read_text", read_path)
    monkeypatch.setattr(U, "_compare_delayed_value_clear", compare)
    monkeypatch.setattr(rms, "_bound_k4_replay", replay)
    monkeypatch.setattr(rms.Replay, "gamma", capture_gamma)
    monkeypatch.setattr(rms.qkv, "_k4_screen", screen, raising=False)
    report = comparison.compare_delayed_clear(staged, binding, skip, check_work=observe, rms_envelope=True,
                                              qkv_envelope=True, **_K4)
    assert tuple(phases) == U.TWO_DECODE_SHAPES
    assert all(array() is None for array in live)
    expected = {
        "conditional_pre_gamma_e15": 6117423768,
        "conditional_raw_gamma_e15": 6884018483,
        "conditional_reset_gamma_e15": 7364576777,
    }
    stub = {
        "conditional_v_floor_e15": 3,
        "conditional_v_error_e15": 5,
        "conditional_kv_error_e15": 7,
        "clear_kv_extent_e15": 8,
        "clear_v_extent_e15": 6,
    }
    assert report.keys() == expected.keys() | stub.keys() | {
        "status", "checked_residual_rows", "residual_l2_upper_max", "checked_terminal_slots",
        "rms_row_relative_l2_max", "mlp_all_slot_abs_error_max",
    }
    assert report["status"] == "delayed-clear-pass"
    assert all(type(report[key]) is int and report[key] == value for key, value in expected.items())
    if use_kernel:
        assert all(type(report[key]) is int and 0 < report[key] <= 2**63 - 1 for key in stub)
        assert report["conditional_v_error_e15"] > rms._units(rms.qkv.V_GATE)
    else:
        assert all(type(report[key]) is int and report[key] == value for key, value in stub.items())


@pytest.fixture(scope="module")
def generated():
    return rms.events._generated_refined(rms_rescale=4)


@pytest.mark.parametrize(("part", "reason"), [
    ("source", "source or padding"),
    ("norm", "program payload binding"),
    ("gamma", "gamma payload differs"),
    ("table", "phase binding differs"),
    ("order", "phase binding differs|program payload binding"),
])
def test_mismatched_candidate_never_reaches_screen(generated, part, reason):
    candidate, gamma = generated
    first, second, third = candidate.phases
    packed, norm, table, *tail = third
    if part == "order":
        phases = first, third, second
    else:
        if part == "source":
            packed = packed.copy()
            packed[0] = np.nextafter(packed[0], np.inf)
        elif part == "norm":
            records = U._audit_packed_wire(norm, "test K4 norm")
            affine = records[33]
            records[33] = affine[:6] + bytes([affine[6] ^ 1]) + affine[7:]
            norm = norm[:2] + b"".join(records)
        elif part == "gamma":
            gamma = gamma.copy()
            gamma[0] = np.nextafter(gamma[0], np.float32(np.inf))
        else:
            table = bytes([table[0] ^ 1]) + table[1:]
        phases = first, second, (packed, norm, table, *tail)
    with pytest.raises(ValueError, match=reason):
        rms._bound_k4_replay(replace(candidate, phases=phases), gamma,
                             on_gamma=lambda *_: pytest.fail("unbound phase reached QKV"))


@pytest.fixture
def stub_replay(monkeypatch):
    region = rms.RescaledRegion(*([F(1, _SCALE)] * 7))
    trace = (rms.wrap.Check(101, "test", 46, 1),) * 224
    phases = tuple(rms.RefinedPhase(shape, region, region, None if shape[0] == U.ROWS else region,
                                    F(1, _SCALE), F(1, _SCALE), trace)
                   for shape in U.TWO_DECODE_SHAPES)
    order = list(U.TWO_DECODE_SHAPES)

    def replay(_, __, *, check_work, on_gamma):
        for rows, prefix in order:
            on_gamma(rows, prefix, None, None, None)
        return phases

    monkeypatch.setattr(rms, "_bound_k4_replay", replay)
    return order


@pytest.mark.parametrize(("result", "reason"), [
    (SimpleNamespace(), "result structure"),
    (Bound, "result structure"),
    (replace(Bound(), selected_floor=1), "positive Fraction"),
    (replace(Bound(), clear_v_extent=F(0)), "positive Fraction"),
    (replace(Bound(), wrap_bits=True), "wrap headroom"),
    (replace(Bound(), wrap_bits=0), "wrap headroom"),
    (replace(Bound(), selected_floor=F(3)), "bound ordering"),
    (replace(Bound(), selected_error=F(3)), "bound ordering"),
    (replace(Bound(), clear_v_extent=F(3)), "bound ordering"),
    (replace(Bound(), global_error=F(2**63, _SCALE)), "positive signed 64-bit"),
])
def test_invalid_screen_result_is_refused(stub_replay, monkeypatch, result, reason):
    monkeypatch.setattr(rms.qkv, "_k4_screen", lambda *args, **kwargs: result, raising=False)
    with pytest.raises(ValueError, match=reason):
        comparison._conditional_rms_envelope(None, None, check_work=None, projections=())


@pytest.mark.parametrize(("order", "reason"), [
    ((0, 1), "phase coverage"),
    ((0, 2, 1), "phase order"),
    ((0, 1, 2, 2), "phase order"),
])
def test_screen_requires_exact_phase_coverage(stub_replay, monkeypatch, order, reason):
    stub_replay[:] = [U.TWO_DECODE_SHAPES[index] for index in order]
    monkeypatch.setattr(rms.qkv, "_k4_screen", lambda *args, **kwargs: Bound(), raising=False)
    with pytest.raises(ValueError, match=reason):
        comparison._conditional_rms_envelope(None, None, check_work=None, projections=())


def test_work_check_refuses_after_first_screen(stub_replay, monkeypatch):
    screened = []

    def check_work():
        if screened:
            raise RuntimeError("work refused")

    def screen(rows, prefix, *args, **kwargs):
        assert kwargs["check_work"] is check_work
        screened.append((rows, prefix))
        return Bound()

    monkeypatch.setattr(rms.qkv, "_k4_screen", screen, raising=False)
    with pytest.raises(RuntimeError, match="work refused"):
        comparison._conditional_rms_envelope(None, None, check_work=check_work, projections=())
    assert screened == [U.TWO_DECODE_SHAPES[0]]
