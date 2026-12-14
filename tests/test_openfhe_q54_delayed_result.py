from copy import copy
from struct import pack, pack_into
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks import openfhe_six_row_comparison as comparison


@pytest.mark.parametrize(("selector", "numeric_bytes", "trailer_bytes"), [
    ("MODE", 196_608, 0),
    ("FRESH_TAIL_MODE", 196_608, 0),
    ("ROTATION_PARITY_MODE", 196_608, 0),
    ("DIAGNOSTIC_MODE", 196_608, 96),
    ("BALANCED_MLP_MODE", 196_608, 96),
    ("FOURFOLD_MODE", 196_608, 96),
    ("EARLY_VALUE_MODE", 196_608, 96),
    ("DELAYED_ATTENTION_MODE", 294_912, 96),
])
def test_result_layout_is_selector_bound(selector, numeric_bytes, trailer_bytes):
    assert roles._q54_result_layout(getattr(roles, "_GENERATED_Q54_" + selector)) == (
        numeric_bytes, numeric_bytes + trailer_bytes,
    )


@pytest.mark.parametrize(("fault", "message"), [
    ("none", None),
    ("legacy", "premature"),
    ("extra", "byte limit"),
    ("nan", "nonfinite"),
    ("no_eof", "deadline"),
    ("child_failure", "observed client exit status"),
    ("underquoted", "quoted allowances"),
])
def test_delayed_role_handoff_requires_exact_finite_frame_and_eof(monkeypatch, fault, message):
    wire = (pack("<d", 1.5) * 24_576
            + pack("<d", -0.25) * 12_288
            + b"t" * 96)
    if fault == "legacy":
        wire = wire[:196_608] + wire[-96:]
    elif fault == "extra":
        wire += b"x"
    elif fault == "nan":
        wire = wire[:294_904] + pack("<d", float("nan")) + wire[-96:]
    registered = {}
    received = 0
    eof = False
    closed = []

    def readv(fd, buffers):
        nonlocal received, eof
        target, = buffers
        data = wire[received:received + min(len(target), 32_000)]
        target[:len(data)] = data
        received += len(data)
        if not data:
            if fault == "no_eof":
                raise TimeoutError("deadline")
            eof = True
        return len(data)

    def acknowledge(child, **kwargs):
        if eof:
            return 3 if fault == "child_failure" else 0

    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(upstream, "_require_generated_payload", lambda *args: None)
    monkeypatch.setattr(roles, "os", SimpleNamespace(
        set_blocking=lambda *args: None, write=lambda fd, data: len(data), readv=readv,
    ))
    monkeypatch.setattr(roles.select, "poll", lambda: SimpleNamespace(
        register=registered.__setitem__, unregister=registered.pop, poll=lambda timeout: list(registered.items()),
    ))
    resources = SimpleNamespace(policy=SimpleNamespace(interval_seconds=0.05),
                                remaining=lambda deadline: 1, check=lambda **kwargs: None,
                                acknowledge_child_exit=acknowledge)

    def measure(probe, data, path, scratch_fd, pin, floor, resources, deadline, **mode):
        assert mode == dict(diagnostics=True, fourfold=True, delayed_attention=True)
        return roles._q54_duplex(
            data, 3, 4, lambda: closed.append("fixture"), lambda: closed.append("result"),
            [("client", object())], resources, deadline, mode=roles._q54_selector(
                False, True, False, False, True, False, True,
            ),
        )

    monkeypatch.setattr(roles, "_measure_generated_q54_roles", measure)
    quote = {"common_bytes": {"pipe_buffers": 2_170_880,
                              "client_slot_workspace": 917_793 - (fault == "underquoted")},
             "minimum_scratch_disk_bytes": 4096}

    def run():
        return roles._run_generated_q54_roles(
            "probe", b"fixture", "plan", 5, quote=quote, resources=resources,
            deadline=50, assessment_bytes=0, diagnostics=True, fourfold=True, delayed_attention=True,
        )

    if message:
        with pytest.raises((ValueError, TimeoutError, RuntimeError), match=message):
            run()
        if fault == "underquoted":
            assert not closed and not received
    else:
        result = run()
        assert type(result) is roles._Q54DelayedResult
        assert eof and closed == ["fixture", "result"]
        assert result._take_frame() == wire


@pytest.fixture(scope="module")
def comparison_reply():
    request = comparison.generated_comparison()
    _, phases, reference = request._pending
    return request, reference, b"".join(
        [phase.tobytes() for phase in reference]
        + [phase.residual.tobytes() for phase in phases]
        + [pack("<diBBBB", 2.0**42, 20, 1, index, terminal, level)
           for index in range(3) for terminal, level in enumerate((44, 52))]
    )


@pytest.mark.parametrize(("fault", "message"), [
    ("wrong_mode", "requires a delayed attention result"),
    ("short", "result size"),
    ("extra", "result size"),
    ("nan_terminal", "decoded slots"),
    ("inf_residual", "decoded slots"),
    ("diagnostic_order", "diagnostic version, order or level"),
    ("diagnostic_scale", "diagnostic scale or log error"),
])
def test_invalid_delayed_reply_burns_the_attempt(comparison_reply, fault, message):
    reusable, clear, frame = comparison_reply
    request = copy(reusable)
    if fault == "short":
        frame = frame[:-1]
    elif fault == "extra":
        frame += b"x"
    elif fault in ("nan_terminal", "inf_residual", "diagnostic_order", "diagnostic_scale"):
        frame = bytearray(frame)
        if fault == "nan_terminal":
            pack_into("<d", frame, 0, np.nan)
        elif fault == "inf_residual":
            pack_into("<d", frame, 294_904, np.inf)
        elif fault == "diagnostic_order":
            frame[-2] = 0
        else:
            pack_into("<d", frame, 294_912, np.inf)
        frame = bytes(frame)
    result = (None, b"legacy trailer") if fault == "wrong_mode" else roles._Q54DelayedResult(frame)
    with pytest.raises(ValueError, match=message):
        request._assess_delayed_result(result, clear_terminals=clear)
    with pytest.raises(ValueError, match="comparison already consumed"):
        request._assess_delayed_result(roles._Q54DelayedResult(frame), clear_terminals=clear)
    if fault != "wrong_mode":
        with pytest.raises(ValueError, match="delayed result already consumed"):
            result._take_frame()
