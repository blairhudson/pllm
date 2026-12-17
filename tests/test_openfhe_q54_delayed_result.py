import errno
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import replace
from hashlib import blake2b, sha256
from pickle import dumps
from struct import pack, pack_into, unpack_from
from threading import Barrier, Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_ckks_continuation as ckks
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks import openfhe_six_row_comparison as comparison
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime import benchmark_resources, host_swap, native_wan
from pllm.runtime.benchmark_resources import ExecutionResourceScope
from pllm.runtime.native_wan import SharedPacer


def _host_sample(available):
    page = 4096
    pages = available // page
    return dict(
        schema="pllm.host_swap_observation.v1", abi=host_swap.ABI,
        counter_source=host_swap.COUNTER_SOURCE, page_size_source=host_swap.PAGE_SOURCE,
        available_estimate_source=host_swap.AVAILABLE_SOURCE, free_source=host_swap.FREE_SOURCE,
        headroom_metric="available_estimate_bytes", page_bytes=page,
        free_count_including_speculative=pages, inactive_count=0, speculative_count=0,
        free_bytes=pages * page, available_estimate_bytes=pages * page, physical_total_bytes=64 << 30,
        swap_used_bytes=0, swapout_pages=0, swapout_bytes=0, pageout_bytes_diagnostic=0, pressure="normal",
    )


@pytest.fixture(scope="module", autouse=True)
def generated_headroom():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(host_swap, "host_snapshot", lambda: _host_sample(16 << 30))
        yield


@pytest.mark.parametrize(("selector", "numeric_bytes", "trailer_bytes"), [
    ("MODE", 196_608, 0),
    ("FRESH_TAIL_MODE", 196_608, 0),
    ("ROTATION_PARITY_MODE", 196_608, 0),
    ("DIAGNOSTIC_MODE", 196_608, 96),
    ("BALANCED_MLP_MODE", 196_608, 96),
    ("FOURFOLD_MODE", 196_608, 96),
    ("EARLY_VALUE_MODE", 196_608, 96),
    ("DELAYED_ATTENTION_MODE", 294_912, 96),
    ("K4_PRE64_MODE", 294_912, 96),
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
        "raw_kv": 138 * mib + 16, "residual": 40 * mib + 8, "replies": 192 * mib + 72,
    }
    assert quote["ciphertext_spool_phases"] == [
        {"prefix": 4, "live_bytes": {
            "phase_entry": 0, "seal_raw_kv": 138 * mib + 16, "seal_residual": 178 * mib + 24,
            "append_borrowed_residual": 218 * mib + 32, "tail_close_residual": 178 * mib + 24,
            "append_terminal_pair": 202 * mib + 40,
        }},
        {"prefix": 5, "live_bytes": {
            "phase_entry": 202 * mib + 40, "restore_close_raw_kv": 64 * mib + 24,
            "seal_raw_kv": 202 * mib + 40, "seal_residual": 242 * mib + 48,
            "append_borrowed_residual": 282 * mib + 56, "tail_close_residual": 242 * mib + 48,
            "append_terminal_pair": 266 * mib + 64,
        }},
        {"prefix": 6, "live_bytes": {
            "phase_entry": 266 * mib + 64, "restore_close_raw_kv": 128 * mib + 48,
            "discard_final_kv": 128 * mib + 48, "seal_residual": 168 * mib + 56,
            "append_borrowed_residual": 208 * mib + 64, "tail_close_residual": 168 * mib + 56,
            "append_terminal_pair": 192 * mib + 72,
        }},
    ]
    assert quote["ciphertext_spool_live_peak"] == 282 * mib + 56
    assert quote["allowance_bytes"]["ciphertext_spool_cache"] == 370 * mib + 96
    assert quote["reply_buffers"] == {"append_codec": 4096, "replay_codec": 4096, "spool_stdio": 0}
    assert quote["disk_artifact_bytes"] == {
        "keys": 9 * 296 * mib, "provider_plan": 107_584_483, "client_fixture": 196_608,
    }
    assert quote["disk_bytes"] == 3_196_886_043
    assert quote["conservative_disk_bytes"] == 3_196_984_346
    assert quote["minimum_scratch_disk_bytes"] - quote["conservative_disk_bytes"] == 24_241_126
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
    prep = quote["preparation"]
    assert prep == upstream._delayed_preparation_quote()
    stages = prep["stage_bytes"]
    assert stages["candidate_join"] == {"wire_parts": upstream._CLEAR_BYTES, "full_wire": upstream._CLEAR_BYTES}
    assert stages["reference_replay"]["temporary_references"] > 0
    assert prep["memory"]["payload_allowance_bytes"] == (
        prep["operand_staging_bytes"] + max(sum(stage.values()) for stage in stages.values())
    )
    assert prep["memory"]["payload_allowance_bytes"] > 2 * upstream._CLEAR_BYTES
    sealed = upstream._sealed_continuation_quote(sealed_candidate)
    baseline = sealed["memory"]
    assert "delayed_attention_remap" not in sealed["allowance_bytes"]
    assert quote["allowance_bytes"]["delayed_attention_remap"] == mib
    assert [(unpack_from("<H", phase[3])[0], len(phase[3])) for phase in sealed_candidate.phases] == [
        (136, 2 + 136 * 6 + 491_664),
    ] * 3
    assert quote["memory"]["payload_allowance_bytes"] - baseline["payload_allowance_bytes"] == (
        125 * mib + 24 + extra
    )
    memory = quote["memory"]
    evaluation = sum(sealed["evaluation_owners"].values())
    assert evaluation == sealed["concurrent_stage_bytes"]["evaluation"]
    assert evaluation > max(sealed["concurrent_stage_bytes"]["key_ingress"],
                            sum(quote["client_reply_decode_bytes"].values()) + 4 * upstream._CLIENT_PIN[0])
    assert memory["rss_basis_bytes"] == sum(quote["common_bytes"].values()) + evaluation == 5_624_561_664
    subtotal = memory["rss_basis_bytes"] + memory["payload_allowance_bytes"]
    assert memory["estimated_peak_bytes"] == subtotal + (subtotal + 3) // 4 == 8_058_659_810
    assert memory["launch_available_bytes"] == 9_384_099_344
    assert memory == upstream._delayed_live_memory_prequote()
    policy = ckks.ckks_resource_policy(memory)
    assert policy.ongoing_available_bytes == 1 << 30
    assert policy.aggregate_rss_bytes == 8 << 30
    assert policy.allowed_swap_growth_bytes == 0

    wan = upstream._delayed_attention_quote(sealed_candidate, wan=True)
    assert wan["common_bytes"] == dict(quote["common_bytes"], pipe_buffers=5 * mib)
    assert wan["preparation"] == upstream._delayed_preparation_quote(wan=True)
    assert wan["memory"] == upstream._delayed_live_memory_prequote(wan=True)
    assert wan["memory"]["rss_basis_bytes"] == memory["rss_basis_bytes"] + 2 * mib
    assert wan["memory"]["payload_allowance_bytes"] == memory["payload_allowance_bytes"]
    assert wan["memory"]["launch_available_bytes"] == 9_386_720_784
    assert wan["memory"]["estimated_peak_bytes"] == 8_061_281_250
    margin_inclusive = 5 * mib // 2
    assert wan["memory"]["estimated_peak_bytes"] - memory["estimated_peak_bytes"] == margin_inclusive
    assert wan["preparation"]["memory"] == dict(
        prep["memory"],
        rss_basis_bytes=prep["memory"]["rss_basis_bytes"] + 2 * mib,
        launch_available_bytes=prep["memory"]["launch_available_bytes"] + margin_inclusive,
        estimated_peak_bytes=prep["memory"]["estimated_peak_bytes"] + margin_inclusive,
    )
    assert dict(wan, common_bytes=quote["common_bytes"], preparation=prep, memory=memory) == quote
    assert ckks.ckks_resource_policy(wan["memory"]) == replace(policy, launch_available_bytes=9_386_720_784)


def test_delayed_preparation_refuses_short_headroom_before_generating_operands(monkeypatch):
    required = upstream._delayed_preparation_quote()["memory"]["launch_available_bytes"]
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _host_sample(required - 1))
    monkeypatch.setattr(upstream, "_generated_composition_operands", lambda: pytest.fail("generated operands"))
    with pytest.raises(RuntimeError, match="available floor violated"):
        comparison._generated_delayed_comparison()


@pytest.mark.parametrize("wan", [False, True])
def test_supervised_delayed_preflights_before_generation(tmp_path, monkeypatch, wan):
    required = upstream._delayed_live_memory_prequote(wan=wan)["launch_available_bytes"]
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _host_sample(required - 1))
    monkeypatch.setattr(upstream, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(upstream, "_generated_composition_operands", lambda: pytest.fail("generated operands"))
    monkeypatch.setattr(roles, "DarwinRefreshMemory", lambda **kwargs: pytest.fail("standalone memory path"))
    with pytest.raises(RuntimeError, match="available floor violated"):
        upstream._run_generated_q54_delayed_comparison("probe", "plan", tmp_path, timeout=60, wan=wan)


@pytest.mark.parametrize("wan", [None, 1, "true"])
def test_delayed_wan_rejects_non_boolean_selection(tmp_path, monkeypatch, wan):
    monkeypatch.setattr(upstream, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(upstream, "supervise_ckks_control", lambda *args, **kwargs: pytest.fail("admission"))
    with pytest.raises(ValueError, match="WAN selection requires a boolean"):
        upstream._run_generated_q54_delayed_comparison("probe", "plan", tmp_path, timeout=60, wan=wan)


def test_delayed_preparation_refuses_quote_drift_before_replay(monkeypatch):
    tampered = upstream._delayed_preparation_quote()
    tampered["memory"]["payload_allowance_bytes"] -= 1
    monkeypatch.setattr(upstream, "_generated_composition_operands", lambda: (None, None, None))
    monkeypatch.setattr(upstream, "_checked_generated_candidate", lambda *args, **kwargs: None)
    monkeypatch.setattr(upstream, "_delayed_attention_quote", lambda candidate, *, wan: {"preparation": tampered})
    monkeypatch.setattr(comparison.SixRowComparison, "_prepare", lambda *args, **kwargs: pytest.fail("replay"))
    with pytest.raises(ValueError, match="preparation quote differs"):
        comparison._generated_delayed_comparison()


@pytest.mark.parametrize("fault", ["live_quote", "preparation_coverage", "work_cutoff", "monitor"])
def test_supervised_delayed_stops_during_preparation(sealed_candidate, tmp_path, monkeypatch, capsys, fault):
    scopes = []
    events = []
    enclosure_active = Event()
    monitor_veto = Event()
    admission = upstream._delayed_attention_quote(sealed_candidate)
    now = 100.0
    observe = ExecutionResourceScope.observe

    def snapshot():
        row = _host_sample(16 << 30)
        if enclosure_active.is_set():
            row.update(swapout_pages=1, swapout_bytes=row["page_bytes"])
        return row

    def create_scope(policy):
        scope = ExecutionResourceScope(policy, snapshot=snapshot, clock=lambda: now)
        scopes.append(scope)
        return scope

    def sample(resources, **kwargs):
        try:
            return observe(resources, **kwargs)
        except RuntimeError:
            if enclosure_active.is_set() and current_thread() is resources.thread:
                monitor_veto.set()
            raise

    def generate():
        scope, = scopes
        assert scope.thread.is_alive()
        events.append("generated")
        return None, None, None

    def enclose(*args):
        nonlocal now
        scope, = scopes
        events.append("enclosure")
        if fault == "work_cutoff":
            now = scope.child_work_deadline(scope.command_deadline) + 0.1
            assert now < scope.command_deadline
        elif fault == "monitor":
            enclosure_active.set()
            assert monitor_veto.wait(timeout=3)
        else:
            pytest.fail("drift reached replay preparation")

    if fault == "live_quote":
        admission["memory"]["launch_available_bytes"] += 1
    elif fault == "preparation_coverage":
        preparation = upstream._delayed_preparation_quote()
        preparation["memory"]["estimated_peak_bytes"] = upstream._delayed_live_memory_prequote()[
            "estimated_peak_bytes"
        ] + 1
        monkeypatch.setattr(upstream, "_delayed_preparation_quote", lambda *, wan: preparation)
    if fault == "work_cutoff":
        # Put work near the cutoff without spending the cleanup reserve.
        now = 129.9

    monkeypatch.setattr(upstream, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(upstream, "monotonic", lambda: 100.0)
    monkeypatch.setattr(benchmark_resources, "ExecutionResourceScope", create_scope)
    monkeypatch.setattr(ExecutionResourceScope, "observe", sample)
    monkeypatch.setattr(roles, "DarwinRefreshMemory", lambda **kwargs: pytest.fail("standalone memory path"))
    monkeypatch.setattr(upstream, "_generated_composition_operands", generate)
    monkeypatch.setattr(upstream, "_checked_generated_candidate", lambda *args, **kwargs: sealed_candidate)
    monkeypatch.setattr(upstream, "_delayed_attention_quote", lambda candidate, *, wan: admission)
    monkeypatch.setattr(comparison.source, "enclose_fixed_tail", enclose)
    monkeypatch.setattr(upstream, "_replay_candidate", lambda *args, **kwargs: pytest.fail("replay"))
    monkeypatch.setattr(upstream, "_run_generated_q54_roles", lambda *args, **kwargs: pytest.fail("roles"))
    monkeypatch.setattr(upstream, "_encode_report", lambda report: pytest.fail("report staging"))
    errors = {
        "live_quote": (ValueError, "differs from pre-preparation admission", ["generated"]),
        "preparation_coverage": (ValueError, "does not cover preparation", []),
        "work_cutoff": (benchmark_resources.ResourcePolicyViolation, "deadline expired",
                        ["generated", "enclosure"]),
        "monitor": (benchmark_resources.ResourcePolicyViolation, "swap", ["generated", "enclosure"]),
    }
    error, message, expected = errors[fault]
    with pytest.raises(error, match=message):
        upstream._run_generated_q54_delayed_comparison("probe", "plan", tmp_path, timeout=60)
    assert events == expected
    scope, = scopes
    assert scope.monitor_joined and not scope.thread.is_alive()
    assert scope._scopefull.launches is None
    assert capsys.readouterr().out == ""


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


@pytest.mark.parametrize(("ordinal", "mutate"), [
    (1, lambda program: pack("<H", 137) + program[2:]),
    (2, lambda program: program + b"\0"),
])
def test_delayed_quote_refuses_unpriced_attention_remap_geometry(sealed_candidate, ordinal, mutate):
    phases = list(sealed_candidate.phases)
    source, norm, projection, program, skip = phases[ordinal]
    phases[ordinal] = (source, norm, projection, mutate(program), skip)
    with pytest.raises(ValueError, match="attention remap has unpriced geometry"):
        upstream._delayed_attention_quote(replace(sealed_candidate, phases=phases))


def test_delayed_quote_refuses_underquoted_disk_and_client_staging(sealed_candidate, monkeypatch):
    assessment_headroom = (1 << 20) - 917_793
    quote = upstream._delayed_attention_quote(sealed_candidate, assessment_bytes=assessment_headroom)
    assert sum(quote["client_reply_staging_bytes"].values()) == quote["client_slot_workspace_bytes"]
    with pytest.raises(ValueError, match="buffers exceed the quoted allowances"):
        upstream._delayed_attention_quote(sealed_candidate, assessment_bytes=assessment_headroom + 1)
    # A floor that fits exactly until the separately staged fixture is charged.
    monkeypatch.setattr(upstream, "TRAINED_LIVE_SCRATCH_FLOOR", 3_196_984_346 - 196_608)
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
    ("underquoted_remap", "quoted allowances"),
    ("underquoted_comparison", "quoted allowances"),
    ("underquoted_references", "quoted allowances"),
    ("underquoted_preparation", "quoted allowances"),
    ("underquoted_launch", "quoted allowances"),
    ("underquoted_wan_pipes", "quoted allowances"),
    ("underquoted_disk", "quoted allowances"),
    ("short_disk", "insufficient temporary disk"),
    ("short_launch", "available floor violated"),
    ("unpriced_policy", "admitted resource policy"),
    ("inflated_slot_floor", "quoted allowances"),
    ("unowned_fixture", "requires the owned fixture"),
])
def test_delayed_role_handoff_requires_exact_finite_frame_and_eof(monkeypatch, fault, message):
    wan = fault == "underquoted_wan_pipes"
    request = comparison._generated_delayed_comparison(wan=wan)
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
        fstatvfs=lambda fd: SimpleNamespace(
            f_frsize=1, f_bavail=upstream.TRAINED_LIVE_SCRATCH_FLOOR - int(fault == "short_disk"),
        ),
    ))
    monkeypatch.setattr(roles.select, "poll", lambda: SimpleNamespace(
        register=registered.__setitem__, unregister=registered.pop, poll=lambda timeout: list(registered.items()),
    ))
    quote = request._delayed_role_quote()
    policy = ckks.ckks_resource_policy(quote["memory"])
    monitor = roles.DarwinRefreshMemory(quote=quote["memory"])
    if fault == "short_launch":
        available = quote["memory"]["launch_available_bytes"] - 1
        monkeypatch.setattr(host_swap, "host_snapshot", lambda: _host_sample(available))
    resources = SimpleNamespace(policy=object() if fault == "unpriced_policy" else policy,
                                remaining=lambda deadline: 1, check=lambda **kwargs: None,
                                observe=lambda *, launch, _deadline: monitor.observe(launch=launch),
                                acknowledge_child_exit=acknowledge)

    def measure(probe, data, path, scratch_fd, pin, floor, resources, deadline, **mode):
        assert mode == dict(diagnostics=True, fourfold=True, delayed_attention=True)
        assert floor == upstream.TRAINED_LIVE_SCRATCH_FLOOR
        launched.append(True)
        return roles._q54_duplex(
            data, 3, 4, lambda: closed.append("fixture"), lambda: closed.append("result"),
            [("client", object())], resources, deadline, mode=roles._q54_selector(
                False, True, False, False, True, False, True,
            ),
        )

    monkeypatch.setattr(roles, "_measure_generated_q54_roles", measure)
    if fault == "underquoted_staging":
        quote["common_bytes"]["client_slot_workspace"] = 917_792
    elif fault == "underquoted_handoff":
        quote["client_reply_staging_bytes"]["immutable_handoff"] -= 1
    elif fault == "underquoted_remap":
        quote["allowance_bytes"]["delayed_attention_remap"] -= 1
    elif fault == "underquoted_comparison":
        quote["allowance_bytes"]["delayed_comparison_workspace"] -= 1
    elif fault == "underquoted_references":
        quote["client_comparison_bytes"]["delayed_clear_terminals"] = 0
    elif fault == "underquoted_preparation":
        quote["preparation"]["memory"]["payload_allowance_bytes"] -= 1
    elif fault == "underquoted_launch":
        quote["memory"]["launch_available_bytes"] -= 1
    elif fault == "underquoted_wan_pipes":
        quote["common_bytes"]["pipe_buffers"] -= 1
    elif fault == "underquoted_disk":
        quote["minimum_scratch_disk_bytes"] = quote["conservative_disk_bytes"]
    elif fault == "inflated_slot_floor":
        quote["common_bytes"]["client_slot_workspace"] += 1
    fixture = memoryview(request.fixture).tobytes() if fault == "unowned_fixture" else request.fixture

    def run():
        return roles._run_generated_q54_roles(
            "probe", fixture, "plan", 5, quote=quote, resources=resources,
            deadline=50, assessment_bytes=0, diagnostics=True, fourfold=True, delayed_attention=True,
            _comparison=request, **({"wan_pacer": SharedPacer(BENCHMARK_WAN, ("client", "evaluator"))} if wan else {}),
        )

    if message:
        with pytest.raises((ValueError, TimeoutError, RuntimeError), match=message):
            run()
        if fault.startswith("underquoted") or fault in (
            "inflated_slot_floor", "unowned_fixture", "short_disk", "short_launch", "unpriced_policy",
        ):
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


@pytest.mark.parametrize(("wan", "fault", "message"), [
    (False, None, None),
    (False, "short_disk", "insufficient temporary disk"),
    (False, "short_launch", "available floor violated"),
    (False, "role_exit", "observed evaluator exit status"),
    (False, "dirty_scratch", "scratch is not empty"),
    (False, "publication", "failed publication"),
    (True, None, None),
    (True, "missing_reply", "positive counts on exactly both directed links"),
    (True, "extra_link", "positive counts on exactly both directed links"),
    (True, "wrong_length", "counts differ from exact Mode 8 wire lengths"),
    (True, "nonconserving", "link conservation failed"),
    (True, "publication", "failed publication"),
])
def test_supervised_delayed_uses_owned_admission_and_stages_privately(
    comparison_frame, tmp_path, monkeypatch, capsys, wan, fault, message,
):
    events = []
    observed = []
    scopes = []
    prepared = []
    scratch_descriptors = []
    work_start = upstream.monotonic()
    generate = upstream._generated_composition_operands
    prepare = comparison._generated_delayed_comparison
    observe = ExecutionResourceScope.observe
    assess = comparison.SixRowComparison._assess_delayed_result
    encode = upstream._encode_report

    def generate_request():
        scope, = scopes
        assert scope.thread.is_alive()
        assert not events
        events.append("generated")
        return generate()

    def prepare_request(**kwargs):
        request = prepare(**kwargs)
        prepared.append(request)
        events.append("prepared")
        return request

    def sample(resources, *, launch=False, _deadline=None, **kwargs):
        if launch:
            observed.append((resources.policy, _deadline))
            if not scopes:
                assert not events
                scopes.append(resources)
            else:
                assert events == ["generated", "prepared"]
                assert resources is scopes[0]
                if fault == "short_launch":
                    required = resources.policy.launch_available_bytes
                    resources.snapshot = lambda: _host_sample(required - 1)
        return observe(resources, launch=launch, _deadline=_deadline, **kwargs)

    def check_disk(fd, floor):
        assert floor == prepared[0]._delayed_role_quote()["minimum_scratch_disk_bytes"]
        events.append("disk")
        if fault == "short_disk":
            raise ValueError("insufficient temporary disk")

    def measure(probe, fixture, path, scratch_fd, pin, floor, resources, deadline, **mode):
        request, = prepared
        assert probe == "probe" and path == "plan" and fixture is request.fixture
        assert pin == upstream._PROVIDER_PIN and floor == upstream.TRAINED_LIVE_SCRATCH_FLOOR
        if wan:
            pacer = mode.pop("wan_pacer")
            assert type(pacer) is SharedPacer and pacer.conditions is BENCHMARK_WAN
            assert pacer.links == {}

            now = pacer.started
            monkeypatch.setattr(native_wan, "time", SimpleNamespace(monotonic=lambda: now))

            def pace(source, destination, size):
                nonlocal now
                while size:
                    chunk = min(native_wan.CHUNK_BYTES, size)
                    now += 0.004  # Enough for a burst on both access ports.
                    assert pacer.try_reserve(source, destination, chunk) == 0
                    size -= chunk

            # Wrong-length case conserves bytes, including the grand total.
            pace("client", "evaluator", 3_258_975_419 + (fault == "wrong_length"))
            if fault != "missing_reply":
                pace("evaluator", "client", 201_327_070 - (fault == "wrong_length"))
            if fault == "extra_link":
                pace("client", "client", 1)
            if fault == "nonconserving":
                snapshot = pacer.snapshot
                monkeypatch.setattr(pacer, "snapshot", lambda: dict(snapshot(), total_stream_bytes=1))
        assert mode == dict(diagnostics=True, fourfold=True, delayed_attention=True)
        assert resources is scopes[0] and resources.thread.is_alive()
        assert resources.command_deadline == work_start + 60
        assert deadline == resources.child_work_deadline(resources.command_deadline)
        assert scratch_fd >= 3
        events.append("roles")
        if fault == "role_exit":
            raise RuntimeError("generated Q54 observed evaluator exit status +3")
        if fault == "dirty_scratch":
            (tmp_path / "unretired-spool").touch()
        events.append("retired")
        return comparison_frame + b"\0"

    def assess_result(request, result):
        assert events == ["generated", "prepared", "disk", "roles", "retired", "disk"]
        events.append("assessed")
        return assess(request, result)

    def stage_report(report):
        assert scopes[0].thread.is_alive()
        events.append("staged")
        return encode(report)

    monkeypatch.setattr(upstream, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(upstream, "monotonic", lambda: work_start)
    monkeypatch.setattr(upstream, "_generated_composition_operands", generate_request)
    monkeypatch.setattr(comparison, "_generated_delayed_comparison", prepare_request)
    monkeypatch.setattr(roles, "DarwinRefreshMemory", lambda **kwargs: pytest.fail("standalone memory path"))
    monkeypatch.setattr(ExecutionResourceScope, "observe", sample)
    monkeypatch.setattr(ExecutionResourceScope, "launch", lambda *args, **kwargs: pytest.fail("native launch"))
    monkeypatch.setattr(roles, "_measure_generated_q54_roles", measure)
    monkeypatch.setattr(roles, "_check_generated_q54_disk", check_disk)
    monkeypatch.setattr(upstream, "_check_generated_q54_disk", check_disk)
    monkeypatch.setattr(comparison.SixRowComparison, "_assess_delayed_result", assess_result)
    monkeypatch.setattr(upstream, "_encode_report", stage_report)

    open_scratch = upstream._generated_q54_scratch

    @contextmanager
    def track_scratch(path, resources):
        with open_scratch(path, resources) as fd:
            scratch_descriptors.append(fd)
            yield fd

    monkeypatch.setattr(upstream, "_generated_q54_scratch", track_scratch)
    if fault == "publication":
        def refuse_publication(resources):
            assert events[-1] == "staged"
            raise RuntimeError("failed publication")

        monkeypatch.setattr(ExecutionResourceScope, "publication_eligible", refuse_publication)

    def run():
        return upstream._run_generated_q54_delayed_comparison("probe", "plan", tmp_path, timeout=60, wan=wan)

    if fault is None:
        report = json.loads(run())
        assert report["comparison_pass"] is True
        assert [row["position"] for row in report["decoded_residuals"]] == list(range(6))
        assert report["resource_quote"] == prepared[0]._delayed_role_quote()["memory"]
        assert report["admission_estimate"] == json.loads(json.dumps(prepared[0]._delayed_role_quote()))
        if wan:
            network = report["wan_emulation"]
            assert network["schema"] == "pllm.openfhe_q54_pipe_wan.v1"
            assert network["backend"] == "native-shared-pipe-pacer" and network["enforced"] is True
            assert network["conditions"] == BENCHMARK_WAN.to_spec()
            assert network["conditions_digest"] == BENCHMARK_WAN.digest
            assert network["scope"] == (
                "rate-admitted encrypted request (including evaluation keys) and encrypted reply over local pipes"
            )
            assert network["excluded"] == ["local client fixture", "local provider plan", "local decoded result"]
            assert network["latency_emulated"] is False and network["elapsed_seconds"] > 0
            assert network["directed_stream_bytes"] == {
                "client->evaluator": 3_258_975_419, "evaluator->client": 201_327_070,
            }
            assert network["total_stream_bytes"] == network["client_stream_bytes"] == 3_460_302_489
            assert network["conservation"] == {
                "verified": True, "upload_bytes": 3_460_302_489, "download_bytes": 3_460_302_489,
            }
            for party in network["parties"].values():
                assert party["upload"]["bytes_per_second"] == 5_000_000
                assert party["download"]["bytes_per_second"] == 12_500_000
            assert not {"max_connections", "read_chunk_bytes", "link_conditions"} & network.keys()
        else:
            assert "wan_emulation" not in report
        assert events[-2:] == ["assessed", "staged"]
        assert prepared[0]._pending is None
    else:
        with pytest.raises((RuntimeError, ValueError), match=message):
            run()
        if fault in ("missing_reply", "extra_link", "wrong_length", "nonconserving"):
            assert "assessed" in events and "staged" not in events
        elif fault != "publication":
            assert "assessed" not in events and "staged" not in events
        if fault in ("short_disk", "short_launch", "role_exit"):
            assert prepared[0]._pending is None
        if fault == "short_launch":
            assert events == ["generated", "prepared"]
    scope, = scopes
    assert scope.monitor_joined and not scope.thread.is_alive()
    fd, = scratch_descriptors
    with pytest.raises(OSError) as closed:
        os.fstat(fd)
    assert closed.value.errno == errno.EBADF
    policy = ckks.ckks_resource_policy(prepared[0]._delayed_role_quote()["memory"])
    assert policy == ckks.ckks_resource_policy(upstream._delayed_live_memory_prequote(wan=wan))
    assert scope.command_deadline == work_start + 60
    assert observed[0] == (policy, None)
    _, (role_policy, role_deadline) = observed
    assert role_policy == policy and role_deadline < scope.command_deadline
    assert capsys.readouterr().out == ""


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
def launch_reply(comparison_frame, monkeypatch):
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(roles, "_measure_generated_q54_roles", lambda *args, **kwargs: comparison_frame + b"\0")
    monkeypatch.setattr(roles, "_check_generated_q54_disk", lambda fd, floor: None)

    def launch(request):
        quote = request._delayed_role_quote()
        resources = SimpleNamespace(policy=ckks.ckks_resource_policy(quote["memory"]), observe=lambda **kwargs: None)
        return roles._run_generated_q54_roles(
            "probe", request.fixture, "plan", 5, quote=quote, resources=resources, deadline=50,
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


@pytest.fixture
def local_q54_launch(tmp_path, monkeypatch):
    fixture = b"fixture"
    k1_plan, k4_plan, compact_plan = b"1 PRE64", b"4 PRE64", b"4 CMP48"
    path = tmp_path / "plan"
    path.write_bytes(k4_plan)
    quote = {
        "evaluator_threads": 1,
        "memory": upstream._delayed_live_memory_prequote(),
        "minimum_scratch_disk_bytes": 1,
        "common_bytes": {"pipe_buffers": 3 << 20, "client_slot_workspace": 1 << 20},
    }
    frame = b"\0" * 295_008
    launches, observed, launch_profiles = [], [], []
    delayed_launch = comparison.SixRowComparison._delayed_launch

    def pin(payload):
        return len(payload), sha256(payload).hexdigest(), blake2b(payload, digest_size=32).hexdigest()

    def check_fixture(payload, expected, label):
        assert payload is fixture and label == "client fixture"
        assert expected == upstream._CLIENT_PIN

    def bind_launch(request, payload, **profile):
        launch_profiles.append(profile)
        return delayed_launch(request, payload, **profile)

    def new_request(*, k4):
        request = object.__new__(comparison.SixRowComparison)
        request._set_pending(fixture, "source", "candidate", object(), object(), (k4, quote))
        return request

    def launch(popen, argv, **kwargs):
        assert popen is roles.subprocess.Popen
        launches.append((argv, kwargs))
        return object()

    resources = SimpleNamespace(
        policy=ckks.ckks_resource_policy(quote["memory"]), launch=launch,
        observe=lambda **kwargs: observed.append(kwargs),
        check=lambda **kwargs: None, remaining=lambda deadline: 1,
    )
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(roles.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("native role"))
    monkeypatch.setattr(upstream, "_PROVIDER_PIN", pin(k1_plan))
    monkeypatch.setattr(upstream, "_RESCALED_RMS_PROVIDER_PIN", pin(k4_plan))
    monkeypatch.setattr(upstream, "_COMPACT48_PROVIDER_PIN", pin(compact_plan))
    monkeypatch.setattr(upstream, "_require_generated_payload", check_fixture)
    monkeypatch.setattr(comparison.SixRowComparison, "_delayed_launch", bind_launch)

    def run(request, **overrides):
        settings = dict(quote=request._delayed_role_quote(), resources=resources, deadline=50,
                        assessment_bytes=0, diagnostics=True, fourfold=True, delayed_attention=True,
                        _comparison=request, k4=True)
        settings.update(overrides)
        with roles._generated_q54_scratch(tmp_path, resources) as scratch_fd:
            return roles._run_generated_q54_roles("probe", fixture, path, scratch_fd, **settings)

    return SimpleNamespace(
        run=run, request=new_request, resources=resources, quote=quote, frame=frame,
        path=path, k1_plan=k1_plan, compact_plan=compact_plan, launches=launches, observed=observed,
        launch_profiles=launch_profiles,
    )


@pytest.mark.parametrize(("override", "message"), [
    ({"k4": 1}, "K4 selection requires a boolean"),
    ({"delayed_attention": False}, "requires delayed attention, diagnostics and fourfold"),
    ({"diagnostics": False}, "requires delayed attention, diagnostics and fourfold"),
    ({"fourfold": False}, "requires delayed attention, diagnostics and fourfold"),
    ({"fresh_tail": True}, "full fourfold with diagnostics alone"),
    ({"balanced_mlp": True}, "full fourfold with diagnostics alone"),
    ({"rotation_parity": True}, "full fourfold with diagnostics alone"),
    ({"early_value": True}, "full fourfold with diagnostics alone"),
    ({"wan_pacer": object()}, "requires local roles"),
    ({"compact48": True, "wan_pacer": object()}, "requires local roles"),
    ({"compact48": True, "k4": False}, "compact48 requires generated K4"),
    ({"_comparison": None}, "requires a private comparison"),
])
def test_local_q54_k4_refuses_other_selectors_before_binding(local_q54_launch, override, message):
    launch = local_q54_launch
    with pytest.raises(ValueError, match=message):
        launch.run(launch.request(k4=True), **override)
    assert not launch.launch_profiles and not launch.observed and not launch.launches


@pytest.mark.parametrize("k4", [False, True])
def test_local_q54_refuses_cross_profile_before_admission(local_q54_launch, k4):
    launch = local_q54_launch
    with pytest.raises(ValueError, match="delayed launch profile differs from admission"):
        launch.run(launch.request(k4=not k4), k4=k4)
    assert launch.launch_profiles == ([{"k4": True}] if k4 else [{}])
    assert not launch.observed and not launch.launches


@pytest.mark.parametrize("fault", ["plan", "post_run_plan", "policy", "quote", "threads", "assessment"])
def test_local_q54_k4_burns_refused_launch(local_q54_launch, monkeypatch, fault):
    launch = local_q54_launch
    request = launch.request(k4=True)
    overrides = {}
    if fault == "plan":
        launch.path.write_bytes(launch.k1_plan)
    elif fault == "post_run_plan":
        def mutate_plan(*args, **kwargs):
            launch.path.write_bytes(launch.k1_plan)
            return launch.frame + b"\0"

        monkeypatch.setattr(roles, "_q54_duplex", mutate_plan)
    elif fault == "policy":
        policy = launch.resources.policy
        launch.resources.policy = replace(policy, launch_available_bytes=policy.launch_available_bytes - 1)
    elif fault == "quote":
        overrides["quote"] = dict(launch.quote, minimum_scratch_disk_bytes=0)
    elif fault == "threads":
        overrides["quote"] = dict(launch.quote, evaluator_threads=4)
    else:
        overrides["assessment_bytes"] = 1
    messages = {
        "plan": "provider plan pin differs", "post_run_plan": "provider plan pin differs",
        "policy": "admitted resource policy", "quote": "quoted allowances", "assessment": "quoted allowances",
        "threads": "quoted allowances",
    }
    with pytest.raises(ValueError, match=messages[fault]):
        launch.run(request, **overrides)
    assert len(launch.launches) == (2 if fault == "post_run_plan" else 0)
    assert request._pending is request._delayed_clear is None
    with pytest.raises(ValueError, match="already launched or consumed"):
        launch.run(request)


@pytest.mark.parametrize("compact", [False, True])
def test_local_q54_k4_rejects_other_precision_plan_before_spawn(local_q54_launch, compact):
    launch = local_q54_launch
    launch.quote["compact48"] = compact
    if not compact:
        launch.path.write_bytes(launch.compact_plan)
    request = launch.request(k4=True)
    with pytest.raises(ValueError, match="provider plan pin differs"):
        launch.run(request, compact48=compact)
    assert not launch.launches
    assert request._pending is request._delayed_clear is None


@pytest.mark.parametrize("has_eof", [False, True])
@pytest.mark.parametrize(("threads", "compact"), [(1, False), (4, False), (1, True)])
def test_local_q54_k4_uses_exact_selector_and_one_use_handoff(local_q54_launch, monkeypatch, has_eof, threads, compact):
    launch = local_q54_launch
    launch.quote["evaluator_threads"] = threads
    if compact:
        launch.quote["compact48"] = True
        launch.path.write_bytes(launch.compact_plan)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    request = launch.request(k4=True)
    duplex = roles._q54_duplex
    selector = ("--packed-inputs", "--generated-q54-k4-compact48-v1" if compact else "--generated-q54-k4-pre64-v1")
    registered = {}
    chunks = iter((launch.frame, b""))
    eof = False

    def readv(fd, buffers):
        nonlocal eof
        chunk = next(chunks)
        if not chunk and not has_eof:
            raise TimeoutError("deadline waiting for result EOF")
        buffers[0][:len(chunk)] = chunk
        eof = not chunk
        return len(chunk)

    def read_result(*args, **kwargs):
        assert kwargs == {"mode": selector}
        with monkeypatch.context() as io:
            io.setattr(roles, "os", SimpleNamespace(close=os.close, set_blocking=os.set_blocking,
                                                    write=lambda fd, payload: len(payload), readv=readv))
            io.setattr(roles.select, "poll", lambda: SimpleNamespace(
                register=registered.__setitem__, unregister=registered.pop, poll=lambda timeout: list(registered.items()),
            ))
            return duplex(*args, **kwargs)

    monkeypatch.setattr(roles, "_q54_duplex", read_result)
    launch.resources.acknowledge_child_exit = lambda *args, **kwargs: 0 if eof else None
    if has_eof:
        result = launch.run(request, compact48=compact)
        assert type(result) is roles._Q54DelayedResult
        assert result._take_frame(request._launch_identity) == launch.frame
        with pytest.raises(ValueError, match="delayed result already consumed"):
            result._take_frame(request._launch_identity)
    else:
        with pytest.raises(TimeoutError, match="deadline waiting for result EOF"):
            launch.run(request, compact48=compact)
        assert request._pending is request._delayed_clear is None
    assert eof is has_eof
    assert launch.launch_profiles == ([{"k4": True, "compact48": True}] if compact else [{"k4": True}])
    assert launch.observed == [{"launch": True, "_deadline": 50}]
    (evaluator, evaluator_args), (client, client_args) = launch.launches
    assert evaluator == [
        "probe", "refresh-evaluator-v1", *map(str, evaluator_args["pass_fds"]), *selector,
        f"--evaluator-threads={threads}",
    ]
    assert evaluator_args["env"]["OMP_NUM_THREADS"] == str(threads)
    assert evaluator_args["env"]["OMP_DYNAMIC"] == "FALSE"
    assert "env" not in client_args and os.environ["OMP_NUM_THREADS"] == "1"
    assert client == ["probe", "refresh-client-v1", *map(str, client_args["pass_fds"]), *selector]
    for role_args in (evaluator_args, client_args):
        assert role_args["exact_exit_deadline"] == 50
        for fd in role_args["pass_fds"]:
            with pytest.raises(OSError) as closed:
                os.fstat(fd)
            assert closed.value.errno == errno.EBADF
    with pytest.raises(ValueError, match="already launched or consumed"):
        launch.run(request, compact48=compact)


@pytest.mark.parametrize("extra", [("--generated-q54-delayed-attention-v1",), ("--wan",)])
def test_local_q54_k4_refuses_extra_selector_args(extra):
    with pytest.raises(ValueError, match="an exact generated Q54 selector"):
        roles._q54_result_layout(("--packed-inputs", "--generated-q54-k4-pre64-v1", *extra))
