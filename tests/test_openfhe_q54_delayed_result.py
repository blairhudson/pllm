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
