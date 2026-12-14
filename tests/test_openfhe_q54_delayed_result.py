from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from pickle import dumps
from struct import pack, pack_into
from threading import Barrier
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


@pytest.fixture(scope="module")
def sealed_candidate():
    return upstream._checked_generated_candidate(*upstream._generated_composition_operands())


def test_delayed_quote_prices_spool_lifetimes_and_reply_staging(sealed_candidate):
    quote = upstream._delayed_attention_quote(sealed_candidate)
    mib = 1 << 20
    assert quote["key_spool"]["coefficient_bytes_on_disk"] == 9 * 296 * mib
    assert quote["reply_frame_count"] == 9
    assert quote["reply_frame_bytes"] == (40 * mib + 8, 20 * mib + 8, 4 * mib + 8)
    assert quote["ciphertext_spools"] == {
        "raw_kv": 136 * mib + 16, "residual": 40 * mib + 8, "replies": 192 * mib + 72,
    }
    assert quote["ciphertext_spool_phases"] == [
        {"prefix": 4, "live_bytes": {
            "phase_entry": 0, "seal_raw_kv": 136 * mib + 16, "seal_residual": 176 * mib + 24,
            "append_borrowed_residual": 216 * mib + 32, "tail_close_residual": 176 * mib + 24,
            "append_terminal_pair": 200 * mib + 40,
        }},
        {"prefix": 5, "live_bytes": {
            "phase_entry": 200 * mib + 40, "restore_close_raw_kv": 64 * mib + 24,
            "seal_raw_kv": 200 * mib + 40, "seal_residual": 240 * mib + 48,
            "append_borrowed_residual": 280 * mib + 56, "tail_close_residual": 240 * mib + 48,
            "append_terminal_pair": 264 * mib + 64,
        }},
        {"prefix": 6, "live_bytes": {
            "phase_entry": 264 * mib + 64, "restore_close_raw_kv": 128 * mib + 48,
            "discard_final_kv": 128 * mib + 48, "seal_residual": 168 * mib + 56,
            "append_borrowed_residual": 208 * mib + 64, "tail_close_residual": 168 * mib + 56,
            "append_terminal_pair": 192 * mib + 72,
        }},
    ]
    assert quote["ciphertext_spool_live_peak"] == 280 * mib + 56
    assert quote["allowance_bytes"]["ciphertext_spool_cache"] == 368 * mib + 96
    assert quote["reply_buffers"] == {"append_codec": 4096, "replay_codec": 4096, "spool_stdio": 0}
    assert quote["disk_artifact_bytes"] == {
        "keys": 9 * 296 * mib, "provider_plan": 107_584_483, "client_fixture": 196_608,
    }
    assert quote["disk_bytes"] == 3_194_788_891
    assert quote["conservative_disk_bytes"] == 3_194_887_194
    assert quote["minimum_scratch_disk_bytes"] - quote["conservative_disk_bytes"] == 26_338_278
    assert quote["client_numeric_bytes"] == 294_912
    assert quote["client_result_bytes"] == 295_008
    assert quote["client_reply_staging_bytes"] == {
        "native_result": 295_008, "parent_receive_with_overflow_byte": 295_009,
        "immutable_handoff": 295_008, "native_slot_vector": 32_768, "assessment": 0,
    }
    assert quote["client_slot_workspace_bytes"] == mib
    assert quote["client_comparison_bytes"] == {
        "ideal_terminals": 196_608, "delayed_clear_terminals": 196_608,
        "residual_center_and_enclosure": 294_912,
        "phase_assessment_workspace": 262_144, "aggregate_diagnostics_workspace": 8192,
    }
    extra = quote["allowance_bytes"]["delayed_comparison_workspace"]
    assert extra == sum(quote["client_comparison_bytes"].values()) == 958_464
    assert extra + sum(quote["client_reply_staging_bytes"].values()) > mib
    assert sum(quote["client_reply_decode_bytes"].values()) == 494 * mib + 72


@pytest.mark.parametrize(("phase", "early_event", "late_event"), [
    (1, "restore_close_raw_kv", "seal_raw_kv"),
    (1, "tail_close_residual", "append_terminal_pair"),
    (2, "discard_final_kv", "seal_raw_kv"),
])
def test_delayed_quote_refuses_unpriced_spool_overlap(sealed_candidate, phase, early_event, late_event):
    phases = list(upstream._Q54_DELAYED_SPOOL_EVENTS)
    events = list(phases[phase])
    early = events.index(early_event)
    if late_event in events:
        late = events.index(late_event)
        events[early], events[late] = events[late], events[early]
    else:
        events[early] = late_event
    phases[phase] = tuple(events)
    with pytest.raises(ValueError, match="unpriced overlap"):
        upstream._delayed_attention_quote(sealed_candidate, phase_events=tuple(phases))


def test_delayed_quote_refuses_underquoted_disk_and_client_staging(sealed_candidate, monkeypatch):
    assessment_headroom = (1 << 20) - 917_793
    quote = upstream._delayed_attention_quote(sealed_candidate, assessment_bytes=assessment_headroom)
    assert sum(quote["client_reply_staging_bytes"].values()) == quote["client_slot_workspace_bytes"]
    with pytest.raises(ValueError, match="buffers exceed the quoted allowances"):
        upstream._delayed_attention_quote(sealed_candidate, assessment_bytes=assessment_headroom + 1)
    # A floor that fits exactly until the separately staged fixture is charged.
    monkeypatch.setattr(upstream, "TRAINED_LIVE_SCRATCH_FLOOR", 3_194_887_194 - 196_608)
    with pytest.raises(ValueError, match="delayed scratch estimate exceeds"):
        upstream._delayed_attention_quote(sealed_candidate)


@pytest.mark.parametrize(("fault", "message"), [
    ("none", None),
    ("legacy", "premature"),
    ("extra", "byte limit"),
    ("nan", "nonfinite"),
    ("no_eof", "deadline"),
    ("child_failure", "observed client exit status"),
    ("underquoted_staging", "quoted allowances"),
    ("underquoted_handoff", "quoted allowances"),
    ("underquoted_comparison", "quoted allowances"),
    ("underquoted_references", "quoted allowances"),
    ("inflated_slot_floor", "quoted allowances"),
    ("unowned_fixture", "requires the owned fixture"),
])
def test_delayed_role_handoff_requires_exact_finite_frame_and_eof(sealed_candidate, monkeypatch, fault, message):
    request = comparison._generated_delayed_comparison()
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
    launched = []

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
        launched.append(True)
        return roles._q54_duplex(
            data, 3, 4, lambda: closed.append("fixture"), lambda: closed.append("result"),
            [("client", object())], resources, deadline, mode=roles._q54_selector(
                False, True, False, False, True, False, True,
            ),
        )

    monkeypatch.setattr(roles, "_measure_generated_q54_roles", measure)
    quote = upstream._delayed_attention_quote(sealed_candidate)
    if fault == "underquoted_staging":
        quote["common_bytes"]["client_slot_workspace"] = 917_792
    elif fault == "underquoted_handoff":
        quote["client_reply_staging_bytes"]["immutable_handoff"] -= 1
    elif fault == "underquoted_comparison":
        quote["allowance_bytes"]["delayed_comparison_workspace"] -= 1
    elif fault == "underquoted_references":
        quote["client_comparison_bytes"]["delayed_clear_terminals"] = 0
    elif fault == "inflated_slot_floor":
        quote["common_bytes"]["client_slot_workspace"] += 1
    fixture = memoryview(request.fixture).tobytes() if fault == "unowned_fixture" else request.fixture

    def run():
        return roles._run_generated_q54_roles(
            "probe", fixture, "plan", 5, quote=quote, resources=resources,
            deadline=50, assessment_bytes=0, diagnostics=True, fourfold=True, delayed_attention=True,
            _comparison=request,
        )

    if message:
        with pytest.raises((ValueError, TimeoutError, RuntimeError), match=message):
            run()
        if fault.startswith("underquoted") or fault in ("inflated_slot_floor", "unowned_fixture"):
            assert not launched and not closed and not received
        assert request._pending is request._delayed_clear is None
    else:
        result = run()
        assert type(result) is roles._Q54DelayedResult
        assert eof and closed == ["fixture", "result"]
        assert result._take_frame(request._launch_identity) == wire
    with pytest.raises(ValueError, match="already launched or consumed"):
        run()


@pytest.fixture(scope="module")
def comparison_frame():
    request = comparison._generated_delayed_comparison()
    _, phases, reference = request._pending
    return b"".join(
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
def test_invalid_delayed_reply_burns_the_attempt(comparison_frame, fault, message):
    request = comparison._generated_delayed_comparison()
    frame = comparison_frame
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
    with request._delayed_launch(request.fixture) as identity:
        result = (None, b"legacy trailer") if fault == "wrong_mode" else roles._Q54DelayedResult(identity, frame)
    with pytest.raises(ValueError, match=message):
        request._assess_delayed_result(result)
    with pytest.raises(ValueError, match="comparison already consumed"):
        request._assess_delayed_result(result)
    if fault != "wrong_mode":
        with pytest.raises(ValueError, match="delayed result already consumed"):
            result._take_frame(identity)


@pytest.fixture
def launch_reply(sealed_candidate, comparison_frame, monkeypatch):
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(roles, "_measure_generated_q54_roles", lambda *args, **kwargs: comparison_frame + b"\0")
    quote = upstream._delayed_attention_quote(sealed_candidate)

    def launch(request):
        return roles._run_generated_q54_roles(
            "probe", request.fixture, "plan", 5, quote=quote, resources=None, deadline=50,
            assessment_bytes=0, diagnostics=True, fourfold=True, delayed_attention=True, _comparison=request,
        )

    return launch


def test_delayed_handoff_refuses_swapped_results_for_identical_pins(launch_reply):
    first, second = (comparison._generated_delayed_comparison() for _ in range(2))
    assert first.binding == second.binding and first.fixture == second.fixture
    first_result, second_result = launch_reply(first), launch_reply(second)
    for request, wrong_result, own_result in (
        (first, second_result, first_result), (second, first_result, second_result),
    ):
        with pytest.raises(ValueError, match="belongs to a different launch"):
            request._assess_delayed_result(wrong_result)
        with pytest.raises(ValueError, match="comparison already consumed"):
            request._assess_delayed_result(own_result)


def test_delayed_handoff_refuses_copies_and_only_one_concurrent_assessment(launch_reply):
    request = comparison._generated_delayed_comparison()

    def race(action):
        start = Barrier(2)

        def attempt():
            start.wait(timeout=5)
            try:
                return action()
            except ValueError as exc:
                return str(exc)

        with ThreadPoolExecutor(max_workers=2) as pool:
            attempts = [pool.submit(attempt) for _ in range(2)]
            return [attempt.result(timeout=10) for attempt in attempts]

    launches = race(lambda: launch_reply(request))
    result, = (value for value in launches if type(value) is roles._Q54DelayedResult)
    assert "Q54 comparison already launched or consumed" in launches
    for owner in (request, result):
        for duplicate in (copy, deepcopy, dumps):
            with pytest.raises(TypeError, match="cannot be copied or serialized"):
                duplicate(owner)
    reports = race(lambda: request._assess_delayed_result(result))
    report, = (value for value in reports if type(value) is dict)
    assert report["comparison_pass"] is True
    assert "Q54 comparison already consumed" in reports


def test_delayed_handoff_refuses_to_return_after_a_premature_assessment(launch_reply, comparison_frame, monkeypatch):
    request = comparison._generated_delayed_comparison()

    def measure(*args, **kwargs):
        with pytest.raises(ValueError, match="requires a delayed attention result"):
            request._assess_delayed_result(None)
        return comparison_frame + b"\0"

    monkeypatch.setattr(roles, "_measure_generated_q54_roles", measure)
    with pytest.raises(ValueError, match="comparison consumed before delayed handoff"):
        launch_reply(request)
    with pytest.raises(ValueError, match="already launched or consumed"):
        launch_reply(request)
