"""Offline descriptor and generated K4 comparison custody on 4/1/1 operands."""

import json
import os
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks import openfhe_six_row_comparison as comparison
from examples.benchmarks import openfhe_six_row_observer as observer
from pllm.runtime import host_swap
from pllm.runtime.benchmark_resources import ExecutionResourceScope


@pytest.fixture(scope="module")
def operands():
    staged = observer._generated_operands(upstream, np, 643)
    binding = source.FixedTailSource(observer.TOKENS, observer.POSITIONS, observer.PHASES,
                                     source.descriptor_operand_digest(staged))
    return staged, binding, staged[0][:, :upstream.WIDTH].copy()


def test_k4_prepares_bound_fixture_and_independent_checked_references(operands, monkeypatch):
    staged, binding, skip = operands
    replay_clear = upstream._compare_delayed_value_clear
    seen = []

    def replay(owned, bound, candidate, **options):
        assert bound is binding
        assert owned[0] is not staged[0]
        assert candidate.wire.startswith(upstream._RESCALED_RMS_DESCRIPTOR_CLEAR)
        assert options["descriptor_k4"] is True and options["generated_limits"] is False
        replay, terminals = replay_clear(owned, bound, candidate, **options)
        seen.append((sha256(candidate.wire).hexdigest(), options["ideal"], terminals))
        return replay, terminals

    monkeypatch.setattr(upstream, "_compare_delayed_value_clear", replay)
    request, report = comparison._prepare_k4_comparison(*operands)
    (digest, ideal, delayed), = seen
    assert request.binding == (binding.sha256, digest, sha256(request.fixture).hexdigest())
    assert digest != upstream._CLEAR_PLAN
    assert request._delayed_role_quote() is None
    packed = np.frombuffer(request.fixture, dtype="<f8").reshape(3, 2, upstream.SLOTS)
    clear, phases, reference = request._pending
    assert clear["status"] == "deterministic-slack"
    assert phases is ideal
    assert tuple((phase.prefix, phase.rows) for phase in phases) == observer.PHASES

    for phase, (packed_source, packed_skip), expected, actual, checked in zip(
        phases, packed, reference, request._delayed_clear, delayed, strict=True,
    ):
        active = slice(phase.prefix - phase.rows, phase.prefix)
        np.testing.assert_array_equal(packed_source, upstream.pack_rows(staged[0][active]))
        np.testing.assert_array_equal(packed_skip, upstream._pack(skip[active]))
        independent, _ = upstream.tail_control._oracle(
            upstream._packed_rows(phase.residual, phase.rows), staged[4].astype(np.float64),
            np.asarray(staged[5], dtype=np.float64), active_rows=phase.rows,
        )
        np.testing.assert_array_equal(expected, independent)
        assert actual is checked and not np.shares_memory(expected, actual)
        assert not expected.flags.writeable and not actual.flags.writeable
        assert np.any(expected != actual)

    assert report == comparison.compare_delayed_clear(*operands, refined=True, refined_rms=True, rms_rescale=4)
    assert observer._delayed_report(report, semantic=True)["status"] == "delayed-clear-pass"
    terminals = np.concatenate([phase.ravel() for phase in delayed])
    assert comparison._assess(request._pending, terminals, None)["terminal_numeric_pass"] is True
    with pytest.raises(ValueError, match="requires the private role result"):
        request.assess(terminals)
    with pytest.raises(ValueError, match="already consumed"):
        request.assess(terminals)


def test_residual_replay_distinguishes_propagated_and_terminal_errors(operands):
    staged, _, _ = operands
    request, _ = comparison._prepare_k4_comparison(*operands)
    _, phases, reference = request._pending
    decoded = np.stack([phase.residual for phase in phases])
    terminals = np.stack(reference)
    gamma = staged[4].astype(np.float64)
    for index, phase in enumerate(phases):
        decoded[index, 0] += -1e-6 if index == 2 else 1e-6
        rows = upstream._packed_rows(decoded[index], phase.rows)
        normalized = rows / np.sqrt(np.mean(rows**2, axis=1, keepdims=True) + upstream.tail_control.TRAINED_POST_RMS.epsilon)
        terminals[index, 0] = upstream._pack(normalized * gamma)
        decoded[index, -1] = 0.25  # Padding is not an active input to the replay.
    terminals[0, 0, 1] += 1e-3
    report = comparison._rms_residual_replay(phases, reference, terminals.ravel(), decoded.ravel(), gamma)
    assert report["first_column_residual_error_cosines"] == pytest.approx([1, -1, -1])
    for row in report["rows"]:
        propagated = row["replay_vs_ideal_relative_l2"]
        remainder = row["decoded_vs_replay_relative_l2"]
        assert (propagated > 1e-9) == (row["position"] in (0, 4, 5))
        assert (remainder > 1e-9) == (row["position"] == 1)
    assert not comparison._assess(request._pending, terminals.ravel(), decoded.ravel(),
                                  encrypted_residual=True)["comparison_pass"]


def test_k4_cannot_launch_or_assess_a_role_frame_even_with_pinned_ingress():
    staged, binding, skip = upstream._generated_composition_operands()
    # Different weights, identical generated ingress. The generated operand
    # itself cannot cross the descriptor split.
    staged[1][0] = 1.0
    binding = replace(binding, sha256=source.descriptor_operand_digest(staged))
    assert binding.sha256 != upstream._GENERATED_OPERAND
    request, _ = comparison._prepare_k4_comparison(staged, binding, skip)
    assert request.binding[2] == upstream._CLIENT_PIN[1]
    assert request._delayed_role_quote() is None
    with pytest.raises(ValueError, match="no delayed launch admission"):
        with request._delayed_launch(request.fixture):
            pytest.fail("offline comparison minted a launch identity")
    assert request._launch_identity is None

    _, size = roles._q54_result_layout(roles._GENERATED_Q54_DELAYED_ATTENTION_MODE)
    result = roles._Q54DelayedResult(None, bytes(size))
    with pytest.raises(ValueError, match="belongs to a different launch"):
        request._assess_delayed_result(result)
    with pytest.raises(ValueError, match="comparison already consumed"):
        request._assess_delayed_result(result)


@pytest.mark.parametrize(("fault", "reason"), [
    ("digest", "descriptor operand digest differs"),
    ("phases", "absolute position or phase binding differs"),
    ("skip", "independent skip differs"),
])
def test_k4_preparation_refuses_unbound_inputs(operands, fault, reason, monkeypatch):
    staged, binding, skip = operands
    if fault == "digest":
        binding = replace(binding, sha256="0" * 64)
    elif fault == "phases":
        binding = replace(binding, phases=binding.phases[::-1])
    else:
        skip = skip.copy()
        skip[-1, 0] = np.nextafter(skip[-1, 0], np.float32(np.inf))

    def unexpected(*args, **kwargs):
        pytest.fail("unbound operands reached delayed replay")

    monkeypatch.setattr(upstream, "_compare_delayed_value_clear", unexpected)
    with pytest.raises(ValueError, match=reason):
        comparison._prepare_k4_comparison(staged, binding, skip)


@pytest.fixture
def memory_checks(monkeypatch):
    checks = []

    class Memory:
        def __init__(self, *, quote):
            self.quote = quote

        def observe(self, *, launch=False):
            checks.append((self.quote, launch))

    monkeypatch.setattr(roles, "DarwinRefreshMemory", Memory)
    return checks


def test_generated_k4_prepares_one_pinned_candidate_and_private_references(monkeypatch, memory_checks):
    build = upstream._checked_generated_candidate
    seal = upstream._generated_k4_split_and_quote
    replay_clear = upstream._compare_delayed_value_clear
    seen = []

    def candidate(*args, **options):
        built = build(*args, **options)
        seen.append(built)
        return built

    def split_and_quote(built, **options):
        assert len(seen) == 1 and built is seen[0]
        return seal(built, **options)

    def replay(staged, binding, built, **options):
        assert len(seen) == 1 and built is seen[0]
        assert options["generated_limits"] is True and options["descriptor_k4"] is False
        report, terminals = replay_clear(staged, binding, built, **options)
        seen.extend((staged, options["ideal"], terminals))
        return report, terminals

    monkeypatch.setattr(upstream, "_checked_generated_candidate", candidate)
    monkeypatch.setattr(upstream, "_generated_k4_split_and_quote", split_and_quote)
    monkeypatch.setattr(upstream, "_compare_delayed_value_clear", replay)
    request, provider, quote, report = comparison._prepare_generated_k4_comparison(wan=True)
    built, staged, ideal, delayed = seen
    assert built.wire.startswith(upstream._RESCALED_RMS_CLEAR)
    assert request.binding == (upstream._GENERATED_OPERAND, upstream._RESCALED_RMS_CLEAR_PLAN,
                               upstream._CLIENT_PIN[1])
    assert quote["pins"]["clear_sha256"] == request.binding[1] == sha256(built.wire).hexdigest()
    assert provider.startswith(upstream._RESCALED_RMS_SEALED)
    assert sha256(provider).hexdigest() == quote["pins"]["provider"][1]
    assert request.fixture == comparison._client_fixture(built)
    assert quote["scope"] == "offline generated K4 PRE64 estimate only; no role admission"
    assert quote["preparation"]["stage_bytes"]["reference_replay"]["sealed_provider"] == len(provider)
    assert memory_checks[0] == (quote["preparation"]["memory"], True)
    assert len(memory_checks) > 1 and all(not launch for _, launch in memory_checks[1:])
    assert report["status"] == "delayed-clear-pass"
    assert report["checked_residual_rows"] == 6 and report["checked_terminal_slots"] == 24_576
    clear, phases, references = request._pending
    assert clear["status"] == "deterministic-slack"
    assert phases is ideal
    assert tuple((phase.prefix, phase.rows) for phase in phases) == observer.PHASES
    for phase, expected, actual in zip(phases, references, delayed, strict=True):
        independent, _ = upstream.tail_control._oracle(
            upstream._packed_rows(phase.residual, phase.rows), staged[4].astype(np.float64),
            np.asarray(staged[5], dtype=np.float64), active_rows=phase.rows,
        )
        np.testing.assert_array_equal(expected, independent)
        assert not expected.flags.writeable and not actual.flags.writeable
        assert not np.shares_memory(expected, actual) and np.any(expected != actual)

    # Equal ingress bytes do not make a generated K4 comparison or clear
    # candidate usable with the live Mode 8 profile.
    assert request._delayed_role_quote() is None
    with pytest.raises(ValueError, match="no delayed launch admission"):
        with request._delayed_launch(request.fixture):
            pytest.fail("offline K4 comparison minted a launch identity")
    with pytest.raises(ValueError, match="clear plan pin differs"):
        upstream._checked_delayed_value_terminals(staged, None, built, request.fixture)
    with pytest.raises(ValueError, match="belongs to a different launch"):
        request._assess_delayed_result(roles._Q54DelayedResult(object(), b"mode 8"))


@pytest.mark.parametrize(("profile", "reason"), [
    ("descriptor", "descriptor K4 is not part of"),
    ("mode8", "clear plan pin differs"),
])
def test_generated_k4_refuses_cross_profile_candidate(profile, reason, memory_checks, monkeypatch):
    def candidate(*args, check_work, rms_rescale):
        assert rms_rescale == 4
        k4 = profile == "descriptor"
        return upstream._candidate(
            *args, tail_profile=upstream.TailProfile.CONTINUATION_PRE64, check_work=check_work,
            refined=k4, refined_rms=k4, rms_rescale=4 if k4 else 1, descriptor_k4=k4,
        )

    monkeypatch.setattr(upstream, "_checked_generated_candidate", candidate)
    monkeypatch.setattr(source, "enclose_fixed_tail", lambda *args: pytest.fail("cross-use reached reference replay"))
    with pytest.raises(ValueError, match=reason):
        comparison._prepare_generated_k4_comparison()


def test_generated_k4_refuses_insufficient_memory_before_operands(monkeypatch):
    class InsufficientMemory:
        def __init__(self, *, quote):
            assert quote == upstream._delayed_preparation_quote(rms_rescale=4)["memory"]

        def observe(self, *, launch):
            assert launch
            raise RuntimeError("available floor violated")

    monkeypatch.setattr(roles, "DarwinRefreshMemory", InsufficientMemory)
    monkeypatch.setattr(upstream, "_generated_composition_operands", lambda: pytest.fail("generated operands"))
    with pytest.raises(RuntimeError, match="available floor violated"):
        comparison._prepare_generated_k4_comparison()


@pytest.mark.parametrize(("fault", "reason"), [
    ("quote", "differs from offline prequote"),
    ("replay", "clear replay plan differs"),
    ("terminal", "mixed generated MLP exceeds output bound"),
])
def test_generated_k4_refuses_drift(fault, reason, memory_checks, monkeypatch):
    if fault == "quote":
        prequote = upstream._k4_delayed_memory_prequote(wan=False)
        monkeypatch.setattr(upstream, "_k4_delayed_memory_prequote",
                            lambda **kwargs: prequote | {"launch_available_bytes": 0})
        monkeypatch.setattr(source, "enclose_fixed_tail", lambda *args: pytest.fail("quote drift reached replay"))
    else:
        replay_clear = upstream._compare_delayed_value_clear

        def replay(*args, **options):
            report, terminals = replay_clear(*args, **options)
            if fault == "replay":
                report["sha256"] = upstream._CLEAR_PLAN
            else:
                first = terminals[0].copy()
                first[1, 0] += 1
                terminals = (first, *terminals[1:])
            return report, terminals

        monkeypatch.setattr(upstream, "_compare_delayed_value_clear", replay)
    with pytest.raises(ValueError, match=reason):
        comparison._prepare_generated_k4_comparison()


@pytest.mark.parametrize(("wan", "k4", "error"), [
    (True, True, "requires local transport"),
    (False, 1, "K4 selection requires a boolean"),
])
def test_supervised_k4_delayed_rejects_invalid_profile(wan, k4, error, tmp_path, monkeypatch):
    monkeypatch.setattr(upstream, "supervise_ckks_control", lambda *a, **kw: pytest.fail("supervisor started"))
    with pytest.raises(ValueError, match=error):
        upstream._run_generated_q54_delayed_comparison("probe", "plan", tmp_path, timeout=60, wan=wan, k4=k4)


@pytest.mark.parametrize("k4, threads", [(False, 4), (True, True), (True, 4.0), (True, 2), (True, 8)])
def test_delayed_thread_budget_refused_before_preparation(k4, threads):
    with pytest.raises(ValueError, match="one evaluator thread"):
        upstream._run_generated_q54_delayed_comparison(
            "probe", "plan", "scratch", timeout=60, k4=k4, evaluator_threads=threads,
        )


@pytest.mark.parametrize("profile", [None, False, True], ids=["offline", "K1", "K4"])
def test_delayed_launch_profile_binding_with_identical_fixture(profile):
    fixture = b"shared ingress"
    request = object.__new__(comparison.SixRowComparison)
    admission = None if profile is None else (profile, {"memory": {}})
    request._set_pending(fixture, "source", "candidate", (), (), admission=admission)
    for k4 in ((False, True) if profile is None else (not profile,)):
        error = "no delayed launch admission" if profile is None else "profile differs from admission"
        with pytest.raises(ValueError, match=error):
            with request._delayed_launch(fixture, k4=k4):
                pytest.fail("minted a launch identity for the wrong admission")
        assert request._launch_identity is None
    if profile is not None:
        with request._delayed_launch(fixture, k4=profile) as identity:
            assert request._launch_identity is identity


@pytest.mark.parametrize("compact", [False, True], ids=["pre64", "compact48"])
def test_k4_cross_profile_refused_before_staging(compact):
    memory = upstream._k4_delayed_memory_prequote(wan=False, compact48=compact)
    with pytest.raises(ValueError, match="exact supervised memory"):
        comparison._generated_delayed_comparison(
            admitted_memory=memory, k4=True, compact48=not compact, check_work=lambda: None,
        )
    request = object.__new__(comparison.SixRowComparison)
    request._set_pending(b"fixture", "source", "candidate", (), (), admission=(True, {"compact48": compact}))
    with pytest.raises(ValueError, match="profile differs"):
        with request._delayed_launch(request.fixture, k4=True, compact48=not compact):
            pytest.fail("cross-profile admission")
    assert request._launch_identity is None


@pytest.mark.parametrize(("fault", "error"), [
    (None, None),
    ("compact48", None),
    ("wrong_scale", "diagnostic scale"),
    ("headroom", "available floor violated"),
    ("quote", "live memory differs from pre-preparation admission"),
    ("scratch", "scratch is not empty"),
    ("publication", "publication refused"),
])
def test_supervised_k4_delayed_custody(fault, error, tmp_path, monkeypatch, capsys):
    threads = 4 if fault is None else 1
    compact = fault in ("compact48", "wrong_scale")
    memory = upstream._k4_delayed_memory_prequote(wan=False, compact48=compact)
    preparation = upstream._delayed_preparation_quote(wan=False, rms_rescale=4)
    offline_quote = {
        "scope": "offline generated K4 PRE64 estimate only; no role admission",
        "memory": dict(memory), "preparation": preparation, "minimum_scratch_disk_bytes": 1,
        "pins": {"provider": upstream._COMPACT48_PROVIDER_PIN if compact else upstream._RESCALED_RMS_PROVIDER_PIN},
    }
    if fault == "quote":
        offline_quote["memory"]["launch_available_bytes"] += 1
    page = 4096
    available = memory["launch_available_bytes"] // page * page if fault == "headroom" else 16 << 30
    snapshot = {
        "schema": "pllm.host_swap_observation.v1", "abi": host_swap.ABI,
        "counter_source": host_swap.COUNTER_SOURCE, "page_size_source": host_swap.PAGE_SOURCE,
        "available_estimate_source": host_swap.AVAILABLE_SOURCE, "free_source": host_swap.FREE_SOURCE,
        "headroom_metric": "available_estimate_bytes", "page_bytes": page,
        "free_count_including_speculative": available // page, "inactive_count": 0, "speculative_count": 0,
        "free_bytes": available, "available_estimate_bytes": available, "physical_total_bytes": 64 << 30,
        "swap_used_bytes": 0, "swapout_pages": 0, "swapout_bytes": 0, "pageout_bytes_diagnostic": 0,
        "pressure": "normal",
    }
    events, scopes, scratch_fds, requests = [], [], [], []
    observe = ExecutionResourceScope.observe
    binding = SimpleNamespace(sha256=upstream._GENERATED_OPERAND)
    staged, candidate, fixture = (None, (), None, None, (), ((),)), object(), b"mock split fixture"
    zeros = np.zeros(upstream.SLOTS, dtype="<f8")
    phases = tuple(SimpleNamespace(prefix=prefix, rows=rows, ideal_lower=zeros, ideal_upper=zeros)
                   for prefix, rows in observer.PHASES)

    def terminal(phase, *args):
        slots = np.zeros((2, upstream.WIDTH, upstream.STRIDE), dtype="<f8")
        slots[0, :, :phase.rows] = 1
        return slots.reshape(2, upstream.SLOTS)

    def sample(resources, *, launch=False, **options):
        if launch:
            scopes.append(resources)
            assert not events and resources.policy.launch_available_bytes == memory["launch_available_bytes"]
        return observe(resources, launch=launch, **options)

    def generate():
        scope, = scopes
        assert scope.thread.is_alive()
        events.append("generated")
        return staged, binding, None

    def build(owned, bound, skip, *, check_work, rms_rescale):
        assert owned is staged and bound is binding and rms_rescale == 4
        check_work()
        events.append("candidate")
        return candidate

    def seal(built, *, wan, compact48):
        assert compact48 is compact
        assert built is candidate and wan is False
        events.append("sealed")
        return b"mock sealed provider", fixture, offline_quote

    def schedule(built, gamma, *, check_work, rms_rescale):
        assert built is candidate and rms_rescale == 4
        check_work()
        events.append("schedule")

    def replay(owned, bound, built, *, check_work, generated_limits, ideal, descriptor_k4):
        assert owned is staged and bound is binding and built is candidate and ideal is phases
        assert generated_limits is True and descriptor_k4 is False
        check_work()
        events.append("references")
        return ({"status": "deterministic-slack", "sha256": upstream._RESCALED_RMS_CLEAR_PLAN,
                 "rows": [{"l2_upper": 0}] * 6}, tuple(terminal(phase) for phase in phases))

    def launch(probe, payload, plan, fd, *, quote, resources, deadline, _comparison, **mode):
        assert (probe, plan) == ("probe", "external-pinned-plan")
        assert mode.pop("compact48", False) is compact
        assert mode == dict(assessment_bytes=0, diagnostics=True, fourfold=True, delayed_attention=True, k4=True)
        assert payload is fixture is _comparison.fixture
        assert quote["scope"].endswith("supervised admission estimate") and quote["memory"] == memory
        assert quote["evaluator_threads"] == threads
        assert quote["pins"] == offline_quote["pins"] and offline_quote["scope"].startswith("offline")
        assert resources is scopes[0] and deadline == resources.child_work_deadline(resources.command_deadline)
        assert all(not ref.flags.writeable for ref in (*_comparison._delayed_clear, *_comparison._pending[2]))
        scratch_fds.append(fd)
        requests.append(_comparison)
        events.append("roles")
        if fault == "scratch":
            (tmp_path / "unretired-spool").touch()
        bits = 48 if fault == "compact48" else upstream.SCALE_BITS
        trailer = b"".join(
            roles._Q54_DIAGNOSTIC_RECORD.pack(2.0**bits, 0, 1, index, kind, upstream.Q - depth)
            for index in range(3) for kind, depth in enumerate((10, 2))
        )
        with _comparison._delayed_launch(payload, k4=True, compact48=compact) as identity:
            return roles._Q54DelayedResult(identity, b"".join(terminal(p).tobytes() for p in phases)
                                           + zeros.tobytes() * 3 + trailer)

    def assess(request, result):
        assert scopes[0].thread.is_alive()
        with pytest.raises(OSError):
            os.fstat(scratch_fds[0])
        events.append("assessed")
        return assess_result(request, result)

    def stage(report):
        assert scopes[0].thread.is_alive()
        events.append("staged")
        return json.dumps(report)

    def publish(resources):
        assert events[-1] == "staged" and resources is scopes[0]
        raise RuntimeError("publication refused")

    assess_result = comparison.SixRowComparison._assess_delayed_result
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: snapshot)
    monkeypatch.setattr(ExecutionResourceScope, "observe", sample)
    monkeypatch.setattr(ExecutionResourceScope, "launch", lambda *a, **kw: pytest.fail("native launch"))
    monkeypatch.setattr(roles, "DarwinRefreshMemory", lambda **kw: pytest.fail("standalone memory scope"))
    monkeypatch.setattr(upstream, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(upstream, "_generated_composition_operands", generate)
    monkeypatch.setattr(upstream, "_checked_generated_candidate", build)
    monkeypatch.setattr(upstream, "_generated_k4_split_and_quote", seal)
    monkeypatch.setattr(comparison, "_check_refined_packed_schedule", schedule)
    monkeypatch.setattr(source, "enclose_fixed_tail", lambda *args: phases)
    monkeypatch.setattr(upstream, "_compare_delayed_value_clear", replay)
    monkeypatch.setattr(observer, "_project", lambda report: {"status": report["status"]})
    monkeypatch.setattr(comparison.tail, "_row_domain", lambda *args: {"status": "fixed-token-pass"})
    monkeypatch.setattr(comparison.tail, "_gate_ball", lambda *args: None)
    monkeypatch.setattr(comparison, "_terminal_reference", terminal)
    monkeypatch.setattr(upstream, "_run_generated_q54_roles", launch)
    monkeypatch.setattr(comparison.SixRowComparison, "_assess_delayed_result", assess)
    monkeypatch.setattr(upstream, "_encode_report", stage)
    if fault == "publication":
        monkeypatch.setattr(ExecutionResourceScope, "publication_eligible", publish)

    def run():
        return upstream._run_generated_q54_delayed_comparison(
            "probe", "external-pinned-plan", tmp_path, timeout=60, k4=True, evaluator_threads=threads,
            compact48=compact,
        )

    expected = [] if fault == "headroom" else ["generated", "candidate", "sealed"]
    if fault not in ("headroom", "quote"):
        expected += ["schedule", "references", "roles"]
    if fault in (None, "publication", "compact48", "wrong_scale"):
        expected.append("assessed")
        if fault != "wrong_scale":
            expected.append("staged")
    if error:
        with pytest.raises((ValueError, RuntimeError), match=error):
            run()
    else:
        report = json.loads(run())
        assert report["comparison_pass"] is True and report["resource_quote"] == memory
        assert report["evaluator_threads"] == report["admission_estimate"]["evaluator_threads"] == threads
        assert report["decode_noise_diagnostics"]["phases"][0]["rms"]["rounded_complex_slot_proxy"] == (
            2.0**(-48 if compact else -upstream.SCALE_BITS)
        )
        assert "wan_emulation" not in report and requests[0]._pending is None
    assert events == expected
    scope, = scopes
    if fault == "headroom":
        assert scope.thread is None
    else:
        assert scope.monitor_joined and not scope.thread.is_alive()
    for fd in scratch_fds:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert capsys.readouterr().out == ""
