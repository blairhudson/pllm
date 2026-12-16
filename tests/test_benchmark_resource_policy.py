"""Resource policy regressions using mock host observations and harmless children."""
from copy import deepcopy
import ctypes
import json
import math
import os
import signal
import subprocess
import sys
import time
from io import BytesIO
from types import FunctionType, SimpleNamespace as NS

import psutil
import pytest

from pllm._benchmark_contract import (
    BenchmarkCase, BenchmarkResourcePolicy, BenchmarkSuite, BenchmarkTarget,
    RESOURCE_AVAILABILITY, Sampling, canonical, digest,
)
from pllm.metrics import benchmark_runner as runner
from pllm.runtime import benchmark_resources as resources
from pllm.runtime.benchmark_memory import BenchmarkMemoryError, ResourcePolicyReadings
from pllm.runtime import host_swap


GiB = 1 << 30
_CLAIM_CONTROLLED_ENTRY = resources._claim_controlled_entry
_RELEASE_CONTROLLED_ENTRY = resources._release_controlled_entry
_RETAINED_REGISTRY_DOMAINS = []


def _install_registry_domain(monkeypatch):
    domain = dict(_CLAIM_CONTROLLED_ENTRY.__globals__)
    domain["_CONTROLLED_ENTRY"] = None
    domain["_CONTROLLED_ENTRY_LOCK"] = resources.threading.Lock()
    for original in (_CLAIM_CONTROLLED_ENTRY, _RELEASE_CONTROLLED_ENTRY):
        clone = FunctionType(original.__code__, domain, original.__name__,
                             original.__defaults__, original.__closure__)
        clone.__kwdefaults__ = original.__kwdefaults__
        domain[original.__name__] = clone
    # Retain every domain BEFORE claim, including unresolved mock owners/history.
    # These inert episodes have no live threads, finalizers or teardown drain.
    # Bound owner methods still use module globals: NEVER re-enter or clean up an
    # old episode after switching/restoring the module's function bindings.
    _RETAINED_REGISTRY_DOMAINS.append(domain)
    monkeypatch.setattr(resources, "_claim_controlled_entry", domain["_claim_controlled_entry"])
    monkeypatch.setattr(resources, "_release_controlled_entry", domain["_release_controlled_entry"])
    return domain


def policy(**changes):
    return BenchmarkResourcePolicy(**(dict(launch_available_bytes=24 * GiB,
        ongoing_available_bytes=16 * GiB, aggregate_rss_bytes=8 * GiB,
        allowed_swap_growth_bytes=0, interval_seconds=0.1,
        availability_identity=RESOURCE_AVAILABILITY) | changes))


def observation(**changes):
    page = 16384
    free, inactive, spec = 20 * GiB // page, 8 * GiB // page, 100
    return dict(schema="pllm.host_swap_observation.v1", abi=host_swap.ABI,
        counter_source=host_swap.COUNTER_SOURCE, page_size_source=host_swap.PAGE_SOURCE,
        available_estimate_source=RESOURCE_AVAILABILITY, free_source=host_swap.FREE_SOURCE,
        headroom_metric="available_estimate_bytes", page_bytes=page,
        free_count_including_speculative=free, inactive_count=inactive,
        speculative_count=spec, free_bytes=(free - spec) * page,
        available_estimate_bytes=(free + inactive) * page, physical_total_bytes=64 * GiB,
        swap_used_bytes=1000, swapout_pages=100, swapout_bytes=100 * page,
        pageout_bytes_diagnostic=900 * page, pressure="normal") | changes


def available(value):
    row = observation()
    page = row["page_bytes"]
    row.update(free_count_including_speculative=value // page, inactive_count=0,
               speculative_count=0, free_bytes=value, available_estimate_bytes=value)
    return row


@pytest.fixture
def isolated_scope(monkeypatch):
    if not hasattr(os, "waitid"):
        pytest.skip("requires POSIX waitid with WNOWAIT")
    domain = _install_registry_domain(monkeypatch)
    constructor = resources.ExecutionResourceScope
    monkeypatch.setattr(resources, "ExecutionResourceScope",
                        lambda policy: constructor(policy, snapshot=observation))
    return domain


def _supervise_group(measure, **kwargs):
    from examples.benchmarks.openfhe_ckks_continuation import supervise_ckks_control

    return supervise_ckks_control(measure, {
        "launch_available_bytes": 8 * GiB, "host_reserve_bytes": GiB,
    }, **kwargs)


def test_isolated_group_normal_retirement_and_next_launch(isolated_scope, monkeypatch):
    killpg = os.killpg
    probes = []

    def track(pgid, sig):
        probes.append((pgid, sig))
        return killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", track)
    children = []

    def measure(scope):
        for _ in range(2):
            child = scope.launch(subprocess.Popen, [sys.executable, "-c", "pass"],
                                 stdin=subprocess.DEVNULL, isolated_group=True)
            children.append(child.pid)
            assert scope.communicate(child, timeout=3) == (None, None)
            scope.retire()
        return {"artifact": "eligible"}

    assert _supervise_group(measure)["artifact"] == "eligible"
    assert probes == [(pid, 0) for pid in children]
    assert isolated_scope["_CONTROLLED_ENTRY"] is None


def test_supervised_check_deadline_and_publication(tmp_path, isolated_scope):
    from pllm.metrics import BenchmarkChecks, SupervisedCheck, benchmark_check

    quote = {"phases": {"replay": 256}}

    def measure(scope, deadline):
        assert scope.state == "ACTIVE" and scope.monitor_started
        assert time.monotonic() < deadline < scope.command_deadline
        scope.check(deadline=deadline)
        quote["phases"]["replay"] = 512
        return {"rows": 6}

    suite = BenchmarkChecks((SupervisedCheck("clear", measure, quote),), policy(), 0)
    result = benchmark_check(suite, scratch_dir=tmp_path)
    assert result["resource_quote"]["checks"][0]["quote"]["phases"]["replay"] == 256
    assert result["checks"] == [{"name": "clear", "measurements": {"rows": 6}}]
    assert result["resource_policy"]["first_failure"] is None
    assert isolated_scope["_CONTROLLED_ENTRY"] is None


@pytest.mark.parametrize("case", ["exception", "nan", "oversized", "no_work_budget"])
def test_supervised_check_refuses_invalid_results(tmp_path, isolated_scope, case):
    from pllm.metrics import BenchmarkChecks, SupervisedCheck, benchmark_check

    def measure(scope, deadline):
        if case == "exception":
            raise ValueError("private checkpoint path")
        if case == "no_work_budget":
            pytest.fail("measurement started without cleanup reserve")
        return {"bad": math.nan if case == "nan" else "x" * 262144}

    check = SupervisedCheck("clear", measure, {})
    suite = BenchmarkChecks((check,), policy(), 0, timeout_seconds=1 if case == "no_work_budget" else 600)
    with pytest.raises(RuntimeError, match="clear failed") as failure:
        benchmark_check(suite, scratch_dir=tmp_path)
    assert failure.value.__cause__.__context__ is None
    assert isolated_scope["_CONTROLLED_ENTRY"] is None
    assert not list(tmp_path.iterdir())


@pytest.fixture
def check_tool(tmp_path, isolated_scope):
    if not os.access("/usr/bin/timeout", os.X_OK):
        pytest.skip("requires the system timeout utility")
    tool = tmp_path / "fixture"
    tool.write_text("""#!/bin/sh
set -eu
case "$1" in
    first) test "$(cat "$2")" = shared ;;
    second) test "$(cat "$2")" = shared; echo 42 ;;
    extra) echo unexpected ;;
    dirty) touch "$TMPDIR/unretired" ;;
    fail) echo "PASS $1"; exit 7 ;;
    trailing) echo "PASS $1"; echo junk; exit 0 ;;
    oversized) head -c 65536 /dev/zero ;;
    truncated) printf '42' ;;
    overflow) head -c 262144 /dev/zero; echo ;;
    timeout) sleep 10 ;;
esac
echo "PASS $1"
""")
    tool.chmod(0o700)
    return tool


def test_benchmark_check_cli_shared_input_and_retirement(check_tool, isolated_scope, capsys, monkeypatch):
    from pllm._cli.app import main

    root = check_tool.parent
    target = root / "checks.py"
    monkeypatch.syspath_prepend(str(root))
    (root / "generated_control.py").write_text("""import json, os
from pathlib import Path
assert Path.cwd().samefile(os.environ["TMPDIR"])
print(json.dumps({"threads": int(os.environ["OMP_NUM_THREADS"])}))
""")
    target.write_text(f"""from pllm.metrics import BenchmarkCheck, BenchmarkChecks, BenchmarkResourcePolicy, PythonModuleCheck
from pathlib import Path
def prepare(needed):
    assert needed == {{"input"}}
    Path(__file__).with_suffix(".prepared").touch(exist_ok=False)
    yield "input", b"shared"
suite = BenchmarkChecks((
    BenchmarkCheck("first", "fixture", ("input",)),
    PythonModuleCheck("generated", "generated_control"),
    BenchmarkCheck("second", "fixture", ("input",), lambda data: {{"value": int(data)}}),
    BenchmarkCheck("excluded", "missing", ("other",)),
), BenchmarkResourcePolicy(**{policy().to_spec()!r}), 0, prepare)
""")
    args = ["benchmark", "check", f"{target}:suite", "--format", "json",
            "--bin-dir", str(root), "--only", "second", "--only", "first"]
    with pytest.raises(SystemExit):
        main(args + ["--dry-run"])
    assert "PYTHON_TRUST_REQUIRED" in capsys.readouterr().err
    args += ["--trust-python", "--only", "generated"]
    main(args + ["--dry-run"])
    preview = json.loads(capsys.readouterr().out)["data"]
    assert preview["dry_run"] and not target.with_suffix(".prepared").exists()
    main(args)
    result = json.loads(capsys.readouterr().out)["data"]
    assert not result["dry_run"] and target.with_suffix(".prepared").exists()
    assert result["checks"] == [{"name": "first", "measurements": {}},
                                {"name": "generated", "measurements": {"threads": 1}},
                                {"name": "second", "measurements": {"value": 42}}]
    assert result["resource_quote"]["checks"] == preview["checks"]
    assert result["resource_policy"]["first_failure"] is None
    assert isolated_scope["_CONTROLLED_ENTRY"] is None
    assert not list(root.glob("pllm-check-*"))


@pytest.mark.parametrize("output", [
    '[]', '{"x": NaN}', '{"x": 1e400}', '{"n": {"x": 1, "x": 2}}', '{}\n{}', '{} trailing',
    '{"x": "' + 'x' * 262144 + '"}',
], ids=["array", "nan", "overflow", "duplicate", "multiple", "extra", "oversized"])
def test_module_check_rejects_invalid_metrics(check_tool, isolated_scope, monkeypatch, output):
    from pllm.metrics import BenchmarkChecks, PythonModuleCheck, benchmark_check

    root = check_tool.parent
    monkeypatch.syspath_prepend(str(root))
    (root / "bad_control.py").write_text(f"print({output!r})\n")
    suite = BenchmarkChecks((PythonModuleCheck("bad", "bad_control"),), policy(), 0)
    with pytest.raises(RuntimeError, match="bad failed"):
        benchmark_check(suite, scratch_dir=root)
    assert isolated_scope["_CONTROLLED_ENTRY"] is None
    assert not list(root.glob("pllm-check-*"))


def test_benchmark_check_disk_floor_precedes_preparation(check_tool, isolated_scope):
    from pllm.metrics import BenchmarkCheck, BenchmarkChecks, benchmark_check

    root = check_tool.parent
    suite = BenchmarkChecks(
        (BenchmarkCheck("first", check_tool.name, ("input",)),), policy(), (1 << 63) - 1,
        prepare=lambda names: pytest.fail("unexpected preparation"),
    )
    with pytest.raises(RuntimeError, match="below disk floor"):
        benchmark_check(suite, bin_dir=root, scratch_dir=root)
    assert isolated_scope["_CONTROLLED_ENTRY"] is None
    assert not list(root.glob("pllm-check-*"))


@pytest.mark.parametrize("name", ["truncated", "overflow"])
def test_benchmark_check_rejects_bad_measurement_framing(check_tool, isolated_scope, name):
    from pllm.metrics import BenchmarkCheck, BenchmarkChecks, benchmark_check

    root = check_tool.parent
    check = BenchmarkCheck(name, check_tool.name, measurements=lambda data: pytest.fail("unframed metrics"))
    with pytest.raises(RuntimeError, match="failed"):
        benchmark_check(BenchmarkChecks((check,), policy(), 0), bin_dir=root, scratch_dir=root)
    assert isolated_scope["_CONTROLLED_ENTRY"] is None
    assert not list(root.glob("pllm-check-*"))


@pytest.mark.parametrize("name", ["extra", "dirty", "fail", "trailing", "oversized", "timeout"])
def test_benchmark_check_rejects_partial_success(check_tool, isolated_scope, name, capsys):
    from pllm.metrics import BenchmarkCheck, BenchmarkChecks, benchmark_check

    root = check_tool.parent
    suite = BenchmarkChecks((BenchmarkCheck(name, check_tool.name),), policy(), 0, timeout_seconds=1)
    with pytest.raises(RuntimeError, match="failed|scratch not empty"):
        benchmark_check(suite, bin_dir=root, scratch_dir=root)
    captured = capsys.readouterr()
    assert not captured.out
    assert "pllm.benchmark_failure_custody.v1" in captured.err
    assert isolated_scope["_CONTROLLED_ENTRY"] is None
    assert not list(root.glob("pllm-check-*"))


@pytest.mark.parametrize("exit_code", [None, 7])
def test_isolated_group_aborts_unobserved_reparented_child(
        isolated_scope, monkeypatch, tmp_path, exit_code):
    # Deterministically model a missed sample: the intermediate exits and the
    # sleeper is reparented before we ask for timeout/nonzero-exit retirement.
    monkeypatch.setattr(psutil.Process, "children", lambda *args, **kwargs: [])
    ready = tmp_path / "ready"
    command = [sys.executable, "-c", """
import os, sys, time
from pathlib import Path
if not (intermediate := os.fork()):
    parent = os.getpid()
    if os.fork():
        os._exit(0)
    while os.getppid() == parent:
        time.sleep(0.01)
    Path(sys.argv[1]).write_text(str(os.getpid()))
    time.sleep(5)
    os._exit(0)
os.waitpid(intermediate, 0)
while not Path(sys.argv[1]).exists():
    time.sleep(0.01)
if sys.argv[2] == "None":
    time.sleep(5)
else:
    sys.exit(int(sys.argv[2]))
""", str(ready), str(exit_code)]
    killpg = os.killpg
    events = []

    def retry_kill(pgid, sig):
        events.append((pgid, sig))
        if sig and sum(bool(item[1]) for item in events) == 1:
            raise OSError("injected transient abort signal failure")
        return killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", retry_kill)
    leaders = []

    def measure(scope):
        leader = scope.launch(subprocess.Popen, command, stdin=subprocess.DEVNULL, isolated_group=True)
        leaders.append(leader.pid)
        deadline = scope.operation_deadline(3)
        while not ready.exists() or not ready.read_text():
            time.sleep(min(0.01, scope.remaining(deadline)))
        orphan = int(ready.read_text())
        assert os.getpgid(orphan) == leader.pid
        assert psutil.Process(orphan).ppid() != leader.pid
        assert all(identity[0] != orphan for identity in scope.members)
        scope.communicate(leader, timeout=0.2 if exit_code is None else 3)
        pytest.fail("failed stage returned an artifact")

    expected = resources.ResourcePolicyViolation if exit_code is None else subprocess.CalledProcessError
    with pytest.raises(expected):
        _supervise_group(measure)
    assert [sig for _, sig in events[:2]] == [signal.SIGKILL, signal.SIGKILL]
    assert len(events) >= 3 and all(event == (leaders[0], 0) for event in events[2:])
    with pytest.raises(ProcessLookupError):
        killpg(leaders[0], 0)
    entry = isolated_scope["_CONTROLLED_ENTRY"]
    assert entry is None, [(record.phase, record.raw_error, record.capture_error)
                           for record in entry.records_iter() if record.started and
                           (record.raw_error or record.capture_error)]


@pytest.mark.parametrize("fault", ["lost_anchor", "reap_ack", "group_present", "group_permission"])
def test_isolated_group_uncertainty_vetoes_artifact_without_post_reap_signal(
        isolated_scope, monkeypatch, fault):
    waitpid, waitid = os.waitpid, os.waitid
    signals = []
    reaped = []
    monkeypatch.setattr(resources, "_POLICY_CLEANUP_SECONDS", 0.25)

    def observed_wait(pid, flags):
        result = waitpid(pid, flags)
        if result[0] == pid:
            reaped.append(pid)
            if fault == "reap_ack":
                raise OSError("lost reap acknowledgement")
        return result

    def observe_exit(kind, pid, flags):
        result = waitid(kind, pid, flags)
        if result is not None and fault == "lost_anchor":
            # Adversarial fault injection: another reaper consumed the child.
            assert waitpid(pid, os.WNOHANG)[0] == pid
            reaped.append(pid)
            raise ChildProcessError("isolated group leader is no longer waitable")
        return result

    def uncertain_group(pgid, sig):
        assert reaped == [pgid]
        signals.append(sig)
        if fault == "group_permission":
            raise PermissionError("group visibility uncertain")
        return None  # Group still present throughout the observation budget.

    monkeypatch.setattr(os, "waitpid", observed_wait)
    monkeypatch.setattr(os, "waitid", observe_exit)
    monkeypatch.setattr(os, "killpg", uncertain_group)

    def measure(scope):
        child = scope.launch(subprocess.Popen, [sys.executable, "-c", "pass"],
                             stdin=subprocess.DEVNULL, isolated_group=True)
        scope.communicate(child, timeout=3)
        pytest.fail("uncertain retirement returned an artifact")

    with pytest.raises((OSError, resources.ResourcePolicyViolation)):
        _supervise_group(measure)
    assert reaped and set(signals) <= {0}
    assert bool(signals) == fault.startswith("group_")
    entry = isolated_scope["_CONTROLLED_ENTRY"]
    assert entry.state == "QUARANTINED"
    assert not resources._physical_custody_complete(entry)
    with pytest.raises(RuntimeError, match="controlled benchmark custody unavailable"):
        _supervise_group(lambda scope: pytest.fail("quarantined slot was reused"))


@pytest.mark.parametrize("changes", [
    {"launch_available_bytes": True}, {"ongoing_available_bytes": False},
    {"aggregate_rss_bytes": True}, {"aggregate_rss_bytes": 0},
    {"allowed_swap_growth_bytes": True}, {"allowed_swap_growth_bytes": -1},
    {"launch_available_bytes": 1 << 63}, {"ongoing_available_bytes": 25 * GiB},
    {"interval_seconds": True}, {"interval_seconds": 0},
    {"interval_seconds": float("nan")}, {"interval_seconds": float("inf")},
    {"interval_seconds": -float("inf")}, {"interval_seconds": 1.01},
    {"interval_seconds": 1 << 4096},
    {"availability_identity": "psutil_available"}, {"availability_identity": None},
])
def test_policy_validation(changes):
    with pytest.raises(ValueError):
        policy(**changes)


def test_nested_policy_unknown_fields_and_mutability():
    spec = policy().to_spec()
    sampling = Sampling(resource_policy=spec)
    spec["aggregate_rss_bytes"] = 1
    assert sampling.resource_policy == policy()
    assert hash(sampling.resource_policy) == hash(policy())
    with pytest.raises((AttributeError, TypeError)):
        sampling.resource_policy.aggregate_rss_bytes = 1
    for bad in (dict(policy().to_spec(), unknown=1), {}, True, [], "policy"):
        with pytest.raises(ValueError):
            Sampling(resource_policy=bad)


def test_absent_policy_has_exact_legacy_bytes_and_topology_budget():
    expected = dict(processes=3, repetitions=1, warmups=0, timeout_seconds=300,
                    order="balanced", threads=1, memory_bytes=512 << 20)
    assert canonical(Sampling().to_spec()) == canonical(expected)
    assert Sampling(resource_policy=None).to_spec() == expected
    assert Sampling(memory_bytes=8 * GiB, resource_policy=policy()).memory_bytes == 8 * GiB


def test_suite_policy_roundtrip_and_declaration_identity():
    case = BenchmarkCase("python", BenchmarkTarget.runtime("python"))
    suite = BenchmarkSuite((case,), Sampling(resource_policy=policy().to_spec()))
    assert BenchmarkSuite.from_spec(suite.to_spec()) == suite
    assert suite.sampling == Sampling(**suite.sampling.to_spec())
    weaker = BenchmarkSuite((case,), Sampling(resource_policy=policy(aggregate_rss_bytes=10 * GiB)))
    assert suite.digest != weaker.digest
    assert "qualified" not in canonical(weaker.to_spec()).decode()


@pytest.mark.parametrize("launch,floor", [(True, 24 * GiB), (False, 16 * GiB)])
def test_exact_available_thresholds(launch, floor):
    readings = ResourcePolicyReadings(policy())
    readings.observe(available(floor), launch=launch)
    with pytest.raises(BenchmarkMemoryError, match="floor"):
        readings.observe(available(floor - 16384), launch=launch)


def test_actual_swapouts_not_pageouts():
    readings = ResourcePolicyReadings(policy())
    readings.observe(observation())
    readings.observe(observation(pageout_bytes_diagnostic=100000000 * 16384))
    with pytest.raises(BenchmarkMemoryError, match="swap growth"):
        readings.observe(observation(swapout_pages=101, swapout_bytes=101 * 16384))


def test_used_drop_then_rise_is_not_initial_baseline_credit():
    readings = ResourcePolicyReadings(policy())
    readings.observe(observation(swap_used_bytes=1000))
    readings.observe(observation(swap_used_bytes=500))
    with pytest.raises(BenchmarkMemoryError, match="swap growth"):
        readings.observe(observation(swap_used_bytes=501))
    assert readings.maximum_used_growth == 1


def test_generic_nonzero_growth_is_distinct_and_running_minimum():
    readings = ResourcePolicyReadings(policy(allowed_swap_growth_bytes=10))
    readings.observe(observation())
    readings.observe(observation(swap_used_bytes=500))
    readings.observe(observation(swap_used_bytes=510))
    with pytest.raises(BenchmarkMemoryError):
        readings.observe(observation(swap_used_bytes=511))


@pytest.mark.parametrize("changes", [
    {"swapout_pages": 99, "swapout_bytes": 99 * 16384},
    {"page_bytes": 4096}, {"abi": "unknown"},
    {"counter_source": "darwin.psutil.sout"}, {"page_size_source": "SC_PAGE_SIZE"},
    {"available_estimate_source": "psutil_available"}, {"physical_total_bytes": 128 * GiB},
    {"free_bytes": 1}, {"speculative_count": 1 << 32},
    {"swap_used_bytes": True}, {"swapout_bytes": float("nan")},
    {"pressure": None}, {"pressure": "unknown"},
])
def test_malformed_or_changed_telemetry_fails_closed(changes):
    readings = ResourcePolicyReadings(policy())
    readings.observe(observation())
    with pytest.raises((RuntimeError, BenchmarkMemoryError)):
        readings.observe(observation(**changes))


@pytest.mark.parametrize("pressure", ["warning", "critical"])
def test_pressure_refuses_launch_and_ongoing(pressure):
    for launch in (False, True):
        with pytest.raises(BenchmarkMemoryError, match="pressure"):
            ResourcePolicyReadings(policy()).observe(observation(pressure=pressure), launch=launch)


def test_mach_abi_and_read_algorithm_with_fake_library():
    events = []
    class Library:
        def mach_host_self(self): return 7
        def host_statistics64(self, host, flavor, stats, count):
            assert (host, flavor, count._obj.value) == (7, 4, 38)
            stats._obj.free_count = 20 * GiB // 16384
            stats._obj.inactive_count = 8 * GiB // 16384
            stats._obj.speculative_count = 100
            stats._obj.swapouts, stats._obj.pageouts = 3, 999
            return 0
        def host_page_size(self, host, page):
            assert type(page._obj) is ctypes.c_size_t
            assert ctypes.sizeof(page._obj) == 8
            page._obj.value = 16384
            return 0
        def mach_port_deallocate(self, task, host):
            events.append((task, host))
            return 0
        def sysctlbyname(self, name, value, size, new, newsize):
            if name == b"vm.swapusage":
                value._obj.xsu_used = 15
            else:
                value._obj.value = 64 * GiB if name == b"hw.memsize" else 1
            return 0
    row = host_swap._HostReader((Library(), 8)).read()
    assert row["swapout_bytes"] == 3 * 16384
    assert row["pageout_bytes_diagnostic"] == 999 * 16384
    assert row["available_estimate_bytes"] == 28 * GiB
    assert row["free_bytes"] == 20 * GiB - 100 * 16384
    assert row["swap_used_bytes"] == 15
    assert events == [(8, 7)]


@pytest.fixture
def host_reader_domain():
    """Captured synthetic backends only; never enter/reset the production reader."""
    def make(*, owner_factory=host_swap._HostReadOwner):
        m = NS(events=[], faults={}, acquire_result=7, release_status=0,
               swap_used=15, swap_length=32, pressure=1)
        def acquire():
            m.events.append("acquire")
            if "acquire" in m.faults: raise m.faults["acquire"]
            return m.acquire_result
        def statistics(host, flavor, stats, count):
            assert (host, flavor, count._obj.value) == (7, 4, 38)
            m.events.append("statistics")
            if "statistics" in m.faults: raise m.faults["statistics"]
            stats._obj.free_count = 20 * GiB // 16384
            stats._obj.inactive_count = 8 * GiB // 16384
            stats._obj.speculative_count = 100
            stats._obj.swapouts, stats._obj.pageouts = 3, 999
            return 0
        def page(host, value):
            assert host == 7 and type(value._obj) is ctypes.c_size_t
            m.events.append("page")
            if "page" in m.faults: raise m.faults["page"]
            value._obj.value = 16384
            return 0
        def release(task, host):
            assert (task, host) == (8, 7)
            m.events.append("release")
            if "release" in m.faults: raise m.faults["release"]
            return m.release_status
        def sysctl(name, value, size, new, newsize):
            m.events.append(("sysctl", name))
            if name in m.faults: raise m.faults[name]
            if name == b"vm.swapusage":
                assert size._obj.value == 32
                value._obj.xsu_used, value._obj.xsu_pagesize = m.swap_used, 16384
                size._obj.value = m.swap_length
            else:
                value._obj.value = 64 * GiB if name == b"hw.memsize" else m.pressure
            return 0
        m.lib = NS(mach_host_self=acquire, host_statistics64=statistics,
                   host_page_size=page, mach_port_deallocate=release, sysctlbyname=sysctl)
        m.reader = host_swap._HostReader((m.lib, 8), owner_factory=owner_factory)
        return m
    return make


@pytest.mark.parametrize("failure_type", [MemoryError, RuntimeError])
def test_reader_preacquisition_allocation_failure(host_reader_domain, failure_type):
    original = failure_type("synthetic owner preallocation failure")
    def allocate(): raise original
    m = host_reader_domain(owner_factory=allocate)
    with pytest.raises(failure_type) as raised: m.reader.read()
    assert raised.value is original and m.events == []
    assert m.reader.active is m.reader.last is None


def test_reader_null_acquisition_has_no_release(host_reader_domain):
    m = host_reader_domain()
    m.acquire_result = 0
    with pytest.raises(RuntimeError) as raised: m.reader.read()
    owner = m.reader.last
    assert owner.primary is raised.value is owner.acquire_failure
    assert owner.acquire_attempted and owner.acquire_ack and owner.acquire_raw == owner.port == 0
    assert not owner.release_attempted and not owner.release_ack and owner.outstanding_rights == 0
    assert m.reader.active is None and m.events == ["acquire"]


def test_reader_success_releases_once(host_reader_domain):
    m = host_reader_domain()
    row = m.reader.read()
    owner = m.reader.last
    assert owner.acquire_attempted and owner.acquire_ack and owner.acquire_raw == owner.port == 7
    assert owner.release_attempted and owner.release_ack and owner.release_raw == 0
    assert owner.primary is owner.release_error is None and owner.outstanding_rights == 0
    assert m.reader.active is None and row["swap_used_bytes"] == 15
    assert m.events == ["acquire", "statistics", "page", "release", ("sysctl", b"hw.memsize"),
                        ("sysctl", b"kern.memorystatus_vm_pressure_level"), ("sysctl", b"vm.swapusage")]


@pytest.mark.parametrize("phase,original", [
    ("statistics", RuntimeError("statistics failed")), ("page", RuntimeError("page failed")),
    ("statistics", KeyboardInterrupt("statistics interrupted")), ("page", SystemExit(61)),
])
def test_reader_primary_failure_preserved(host_reader_domain, phase, original):
    m = host_reader_domain()
    m.faults[phase] = original
    with pytest.raises(type(original)) as raised: m.reader.read()
    owner = m.reader.last
    assert raised.value is owner.primary is original
    assert owner.release_ack and owner.release_raw == 0 and owner.release_error is None
    assert owner.outstanding_rights == 0 and m.reader.active is None
    assert m.events.count("acquire") == m.events.count("release") == 1
    assert not any(isinstance(event, tuple) for event in m.events)


@pytest.mark.parametrize("failure", ["status", "raised"])
def test_reader_release_failure_quarantines(host_reader_domain, failure):
    m = host_reader_domain()
    original = OSError("release raised")
    if failure == "status": m.release_status = 17
    else: m.faults["release"] = original
    with pytest.raises((RuntimeError, OSError)) as raised: m.reader.read()
    owner = m.reader.active
    expected = owner.release_failure if failure == "status" else original
    assert raised.value is owner.primary is owner.release_error is expected
    assert owner.release_raw == (17 if failure == "status" else None)
    assert owner.acquire_ack and owner.release_attempted and not owner.release_ack
    assert owner.outstanding_rights == 1 and m.reader.last is None
    with pytest.raises(RuntimeError, match="unresolved") as first: m.reader.read()
    with pytest.raises(RuntimeError, match="unresolved") as second: m.reader.read()
    assert first.value is not second.value and m.reader.active is owner
    assert m.events == ["acquire", "statistics", "page", "release"]


@pytest.mark.parametrize("original,release_error", [
    (KeyboardInterrupt("read interrupted"), OSError("release failed")),
    (SystemExit(62), KeyboardInterrupt("release interrupted")),
])
def test_reader_dual_failure_preserves_primary_and_release(host_reader_domain, original, release_error):
    m = host_reader_domain()
    m.faults.update(statistics=original, release=release_error)
    with pytest.raises(type(original)) as raised: m.reader.read()
    owner = m.reader.active
    assert raised.value is owner.primary is original and owner.release_error is release_error
    assert owner.release_attempted and not owner.release_ack and owner.release_raw is None
    assert owner.outstanding_rights == 1 and m.reader.last is None
    with pytest.raises(RuntimeError, match="unresolved"): m.reader.read()
    assert m.reader.active is owner and m.events == ["acquire", "statistics", "release"]


@pytest.mark.parametrize("seam", ["storage", "ack"])
def test_reader_unknown_acquisition_blocks_later_call(host_reader_domain, seam):
    gap = MemoryError("synthetic post-acquire-return " + seam)
    class Owner(host_swap._HostReadOwner):
        def store_acquire(self, raw):
            if seam == "storage": raise gap
            super().store_acquire(raw)
        def ack_acquire(self): raise gap
    m = host_reader_domain(owner_factory=Owner)
    with pytest.raises(MemoryError) as raised: m.reader.read()
    owner = m.reader.active
    assert raised.value is owner.primary is gap
    assert owner.acquire_attempted and not owner.acquire_ack and owner.port is None
    assert owner.acquire_raw == (None if seam == "storage" else 7)
    assert owner.outstanding_rights == 1 and not owner.release_attempted
    with pytest.raises(RuntimeError, match="unresolved"): m.reader.read()
    assert m.reader.active is owner and m.reader.last is None and m.events == ["acquire"]
    # These fake post-return seams do NOT prove physical ctypes result delivery.


def test_reader_unknown_release_never_retries(host_reader_domain):
    gap = MemoryError("synthetic post-release-return ACK gap")
    class Owner(host_swap._HostReadOwner):
        def ack_release(self): raise gap
    m = host_reader_domain(owner_factory=Owner)
    with pytest.raises(MemoryError) as raised: m.reader.read()
    owner = m.reader.active
    assert raised.value is owner.primary is owner.release_error is gap
    assert owner.release_attempted and owner.release_raw == 0 and not owner.release_ack
    assert owner.outstanding_rights == 1
    with pytest.raises(RuntimeError, match="unresolved"): m.reader.read()
    assert m.reader.active is owner and m.reader.last is None
    assert m.events == ["acquire", "statistics", "page", "release"]


def test_reader_busy_refuses_without_acquisition(host_reader_domain):
    m = host_reader_domain()
    assert m.reader._lock.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeError, match="busy") as first: m.reader.read()
        with pytest.raises(RuntimeError, match="busy") as second: m.reader.read()
        assert first.value is not second.value and m.reader._backend is None
        assert m.reader.active is m.reader.last is None and m.events == []
    finally:
        m.reader._lock.release()  # Test-held lock only; no owner recovery.


def test_reader_domains_do_not_mutate_production(host_reader_domain):
    production = host_swap._HOST_READER
    before = (production.active, production.last, production._backend, production._lock)
    a, b = host_reader_domain(), host_reader_domain()
    a.release_status = 17
    with pytest.raises(RuntimeError): a.reader.read()
    owner = a.reader.active
    assert b.reader.read()["swap_used_bytes"] == 15
    assert a.reader.active is owner and owner.outstanding_rights == 1
    assert b.reader.active is None and b.reader.last.outstanding_rights == 0
    assert all(old is new for old, new in zip(before,
        (production.active, production.last, production._backend, production._lock)))


@pytest.mark.parametrize("fault", ["layout", "length"])
def test_swapusage_layout_and_length_rejected_before_acceptance(host_reader_domain, monkeypatch, fault):
    assert ctypes.sizeof(host_swap._SwapUsage) == 32 and ctypes.alignment(host_swap._SwapUsage) == 8
    assert [getattr(host_swap._SwapUsage, name).offset for name, _ in host_swap._SWAP_FIELDS] == [0, 8, 16, 24, 28]
    assert host_swap._SwapUsage._fields_[-1] == ("xsu_encrypted", ctypes.c_int)
    assert [ctypes.sizeof(kind) for _, kind in host_swap._SwapUsage._fields_] == [8, 8, 8, 4, 4]
    m = host_reader_domain()
    if fault == "layout":
        class Bad(ctypes.Structure):
            _fields_ = [*host_swap._SWAP_FIELDS[:-1], ("xsu_encrypted", ctypes.c_bool)]
        monkeypatch.setattr(host_swap, "_SwapUsage", Bad)
    else:
        m.swap_length = 31
    with pytest.raises(RuntimeError): m.reader.read()
    assert m.reader.active is None
    if fault == "layout":
        assert m.events == [] and m.reader.last is None and m.reader._backend is None
    else:
        assert m.reader.last.release_ack and m.reader.last.outstanding_rights == 0
        assert m.events.count("release") == 1


def test_swapusage_uses_sysctl_without_psutil_mach(host_reader_domain, monkeypatch):
    def forbidden(): pytest.fail("unexpected psutil Mach acquisition or native loader")
    monkeypatch.setattr(psutil, "swap_memory", forbidden)
    monkeypatch.setattr(psutil, "virtual_memory", forbidden)
    monkeypatch.setattr(host_swap, "_libsystem", forbidden)
    m = host_reader_domain()
    m.swap_used = 12345
    row = m.reader.read()
    assert row["swap_used_bytes"] == 12345  # Already bytes, NOT pages * page_bytes.
    assert m.events[3:] == ["release", ("sysctl", b"hw.memsize"),
        ("sysctl", b"kern.memorystatus_vm_pressure_level"), ("sysctl", b"vm.swapusage")]
    assert m.events.count("acquire") == 1 and m.reader.last.release_ack


@pytest.mark.parametrize("fault", ["sysctl", "validation"])
def test_postrelease_observation_failure_has_no_outstanding_right(host_reader_domain, fault):
    m = host_reader_domain()
    original = OSError("post-release sysctl failure")
    if fault == "sysctl": m.faults[b"hw.memsize"] = original
    else: m.pressure = 0
    with pytest.raises((OSError, RuntimeError)) as raised: m.reader.read()
    owner = m.reader.last
    assert owner.primary is raised.value
    if fault == "sysctl": assert raised.value is original
    assert owner.release_ack and owner.outstanding_rights == 0 and m.reader.active is None
    assert m.events.count("acquire") == m.events.count("release") == 1


def test_reader_unresolved_owner_cannot_be_overwritten(host_reader_domain):
    m = host_reader_domain()
    m.reader.read()
    last = m.reader.last
    m.acquire_result = (1 << 32) - 1  # MACH_PORT_DEAD is UNKNOWN, not null/absence.
    with pytest.raises(RuntimeError) as raised: m.reader.read()
    owner = m.reader.active
    assert raised.value is owner.primary is owner.acquire_failure
    assert owner.acquire_raw == (1 << 32) - 1 and not owner.acquire_ack
    assert owner.outstanding_rights == 1 and not owner.release_attempted
    assert owner is not last and m.reader.last is last and last.outstanding_rights == 0
    events = list(m.events)
    with pytest.raises(RuntimeError, match="unresolved"): m.reader.read()
    assert m.reader.active is owner and m.reader.last is last and m.events == events
    assert m.events.count("acquire") == 2 and m.events.count("release") == 1


def test_reader_successive_acknowledged_reads_use_distinct_owners(host_reader_domain):
    m = host_reader_domain()
    m.reader.read()
    first = m.reader.last
    assert m.reader.active is None and first.outstanding_rights == 0
    def rebound(*args): pytest.fail("backend callable rebound after initial capture")
    for name in vars(m.lib): setattr(m.lib, name, rebound)
    m.reader.read()
    second = m.reader.last
    assert second is not first and second.release_ack and second.outstanding_rights == 0
    assert m.reader.active is None and not hasattr(second, "previous")
    assert all(value is not first for value in vars(m.reader).values())
    assert m.events.count("acquire") == m.events.count("release") == 2


@pytest.fixture
def machine(monkeypatch, request):
    """All process handles, clocks, threads, swap and OS identity are fake."""
    state = NS(now=0.0, row=observation(), events=[], processes={}, next_pid=200,
               denial=None, snapshot_error=None, hooks={}, stdout=b"{}", queued_writers=[])

    def add(pid, *, parent=100, rss=100, born=None):
        state.processes[pid] = NS(pid=pid, born=float(pid if born is None else born),
            parent=parent, rss=rss, exists=True, children=[], zombie=False)
        if parent in state.processes:
            state.processes[parent].children.append(pid)
        return state.processes[pid]

    class Handle:
        def __init__(self, pid):
            self.pid = pid
            self.born = self.row().born
        def row(self):
            if state.denial == self.pid:
                raise psutil.AccessDenied(self.pid)
            row = state.processes.get(self.pid)
            if row is None or not row.exists:
                raise psutil.NoSuchProcess(self.pid)
            return row
        def create_time(self): return self.born
        def memory_info(self):
            hook = state.hooks.get(self.pid)
            if hook: hook()
            return NS(rss=self.row().rss)
        def ppid(self): return self.row().parent
        def children(self, recursive=False):
            assert not recursive and self.pid != 100, "controller child adoption forbidden"
            state.events.append(("children", self.pid))
            return [Handle(pid) for pid in self.row().children if state.processes[pid].exists]
        def send_signal(self, sig):
            assert self.pid != 100 and self.pid != 999
            state.events.append(("signal", self.pid, sig))
            self.row().exists = False
        def kill(self): self.send_signal(9)
        def status(self): return "zombie" if self.row().zombie else "running"

    class Thread:
        def __init__(self, **kw):
            self.target, self.alive = kw["target"], False
            self.writer = kw.get("name") == "pllm-report-stage"
            self.ran = False
        def start(self):
            self.alive = True
            if self.writer:
                if state.hooks.get("defer_writer"):
                    state.queued_writers.append(self)
                else:
                    self.run()
            else:
                state.events.append("monitor-start")
        def run(self):
            assert self.writer and self.alive and not self.ran
            self.ran = True
            try:
                self.target()
            finally:
                self.alive = False
        def join(self, timeout):
            if self.writer:
                return
            state.events.append(("monitor-join", timeout))
            hook = state.hooks.get("join")
            if hook: hook()
            self.alive = False
            entry = state.scope._scopefull
            entry.attempt(entry.records["monitor_exit"])
        def is_alive(self): return self.alive

    class Event:
        def __init__(self): self.stopped = False
        def set(self):
            self.stopped = True
            # Deterministic scheduling of the requested monitor observation;
            # dedicated tests below drive the actual stored _run target too.
            scope = getattr(state, "scope", None)
            if (scope is not None and self is scope.wake_event and scope.final_request
                    and not scope.stop_intent):
                hook = state.hooks.get("final_sample")
                if hook: hook()
                scope.observe()
        def clear(self): self.stopped = False
        def is_set(self): return self.stopped
        def wait(self, timeout=None):
            if not self.stopped and timeout is not None and math.isfinite(timeout):
                state.now += max(0, timeout)
            return self.stopped

    def snapshot():
        state.events.append("observe")
        if state.snapshot_error: raise state.snapshot_error
        return dict(state.row)

    class FakePopen:
        def __init__(self, args, **kwargs):
            owner = state.scope._scopefull.launches
            assert owner.process is self and not owner.initialized
            assert kwargs["start_new_session"] is True
            self.stdin, self.stdout, self.stderr = BytesIO(), BytesIO(), BytesIO()
            hook = state.hooks.get("popen_init")
            if hook: hook(self)
            self.args, self.pid = args, state.next_pid
            state.next_pid += 1
            add(self.pid)
            self.returncode = None
            state.events.append(("launch", self.pid))
            hook = state.hooks.get("popen_registered")
            if hook: hook(self)
        def communicate(self, body=None, *, timeout):
            if body is not None:
                assert (self.pid, float(self.pid)) in state.scope.members
                assert state.events[-1] == ("children", self.pid)
                state.events.append(("stdin", body))
            self.returncode = 0
            state.processes[self.pid].exists = False
            return state.stdout, b""
        def wait(self, *, timeout):
            assert timeout <= 30
            state.events.append(("wait", self.pid, timeout))
            hook = state.hooks.get("trusted_wait")
            self.returncode = hook(self, timeout=timeout) if hook else 0
            return self.returncode

    add(100, parent=1)
    add(999)  # unrelated controller child: never discovered or signaled
    monkeypatch.setattr(resources, "os", NS(getpid=lambda: 100))
    monkeypatch.setattr(resources.threading, "Thread", Thread)
    monkeypatch.setattr(resources.threading, "Event", Event)
    # Capture the same fake class/methods before scope construction; do not
    # replace launch, pre-initializer rooting, adapters or the trusted wait path.
    monkeypatch.setattr(runner.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(resources, "_TRUSTED_POPEN", FakePopen)
    monkeypatch.setattr(resources, "_TRUSTED_POPEN_INIT", FakePopen.__init__)
    monkeypatch.setattr(resources, "_TRUSTED_POPEN_WAIT", FakePopen.wait)
    state.production_registry = (resources._CONTROLLED_ENTRY, resources._CONTROLLED_ENTRY_LOCK)
    state.registry_domain = _install_registry_domain(monkeypatch)
    scope = resources.ExecutionResourceScope(policy(), snapshot=snapshot,
        clock=lambda: state.now, process_factory=Handle, **getattr(request, "param", {}))
    state.scope, state.add, state.Popen = scope, add, FakePopen
    state.reports, state.commits = [], []

    class Stage(runner._ReportStage):
        def __init__(self, path, document, scope):
            super().__init__(path, document, scope)
            state.reports.append(deepcopy(self.document))
        def _prepare(self):
            result = super()._prepare()
            hook = state.hooks.get("stage")
            if hook: hook(self)
            self.scope.remaining(self.deadline)
            return result

    class ReportStream(BytesIO):
        def fileno(self): return 123
        def write(self, value):
            hook = state.hooks.get("stream_write")
            if hook: hook(self, value)
            return super().write(value)

    real_close = runner.os.close
    stage_os = NS(**vars(runner.os))
    def close(fd):
        if fd == 123:
            state.events.append(("raw-close", fd))
            return
        return real_close(fd)
    stage_os.close = close
    monkeypatch.setattr(runner, "os", stage_os)
    # Real Stage records own the private temp and perform publication/cleanup;
    # only filesystem and scheduling boundaries are mocked.
    RealPath = type(runner.Path())
    class StagePath(RealPath):
        def mkdir(self, *args, **kwargs): return None
        def unlink(self, **kwargs): state.events.append(("unlink", str(self)))
    monkeypatch.setattr(runner, "Path", StagePath)
    monkeypatch.setattr(runner, "tempfile", NS(**vars(runner.tempfile)))
    monkeypatch.setattr(runner.tempfile, "mkstemp", lambda **kw: (123, "private-stage"))
    monkeypatch.setattr(runner.os, "fdopen", lambda fd, mode: ReportStream())
    monkeypatch.setattr(runner.os, "fsync", lambda fd: None)

    def progress(scope, path, document, *, failure=False):
        if failure:
            raise scope.correction_refusal
        assert document["complete"] is False
        state.reports.append(deepcopy(document))
        hook = state.hooks.get("progress")
        if hook: hook(document)

    state.Stage, state.RealStage = Stage, runner._ReportStage
    monkeypatch.setattr(runner, "_ReportStage", Stage)
    monkeypatch.setattr(runner, "_policy_checkpoint", progress)
    monkeypatch.setattr(runner.os, "replace", lambda source, dest:
        state.commits.append((source, dest, state.scope.state)))
    return state


@pytest.fixture
def floor_machine(request):
    # machine installs a retained test-owned registry, never a production reset.
    return request.getfixturevalue("machine")


def test_launch_floor_diagnostic_preserves_baseline_cause_and_blocks_acquisitions(
        floor_machine, monkeypatch):
    m = floor_machine
    m.row = available(22 * GiB)
    # Keep availability distinct from free_bytes, as on Darwin with speculative
    # pages. Diagnostic must use validated free_count + inactive_count.
    m.row.update(speculative_count=100, free_bytes=22 * GiB - 100 * 16384)
    suite = suite_fixture(m, monkeypatch)
    def no_acquisition(*args, **kwargs):
        pytest.fail("acquisition after baseline refusal")
    monkeypatch.setattr(runner, "_prepare_suite", no_acquisition)
    monkeypatch.setattr(runner, "inspect_build", no_acquisition)
    with pytest.raises(resources.ResourcePolicyViolation) as raised:
        runner.benchmark_suite(suite, _private_setup=no_acquisition)
    original = raised.value.__cause__
    assert type(original) is BenchmarkMemoryError
    assert original.args == ("resource policy available floor violated",)
    message = str(raised.value)
    assert "phase=launch" in message
    assert "available=23622320128 bytes (22.000 GiB)" in message
    assert "required=25769803776 bytes (24.000 GiB)" in message
    assert f"availability_identity={RESOURCE_AVAILABILITY}" in message
    assert "reason=available_floor_violated" in message
    entry = m.scope._scopefull
    record = next(r for r in entry.records_iter() if r.phase == "observation")
    assert entry.primaryraw is m.scope.primary_error is record.raw_error is original
    assert record.fulloutcome.error is original
    assert record.raw_value == m.row
    assert record.format_record.args == (m.row, "launch", 24 * GiB, RESOURCE_AVAILABILITY)
    assert record.format_record.fulloutcome.value == message
    assert m.scope.thread is None and "monitor-start" not in m.events
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in m.events)
    assert not m.commits


def test_ongoing_floor_diagnostic_is_numeric_and_sticky(floor_machine):
    m = floor_machine
    m.scope.start()
    m.row = available(15 * GiB)
    with pytest.raises(resources.ResourcePolicyViolation) as raised:
        m.scope.observe()
    original = raised.value.__cause__
    message = str(raised.value)
    assert "phase=ongoing" in message
    assert "available=16106127360 bytes (15.000 GiB)" in message
    assert "required=17179869184 bytes (16.000 GiB)" in message
    assert f"availability_identity={RESOURCE_AVAILABILITY}" in message
    assert "reason=available_floor_violated" in message
    entry = m.scope._scopefull
    record = next(r for r in entry.records_iter()
                  if r.phase == "observation" and r.raw_error is original)
    assert type(original) is BenchmarkMemoryError
    assert entry.primaryraw is m.scope.primary_error is record.fulloutcome.error is original
    first_failure = dict(m.scope.first_failure)
    samples = m.events.count("observe")
    m.row = available(28 * GiB)
    with pytest.raises(resources.ResourcePolicyViolation, match="15.000 GiB"):
        m.scope.check()
    assert m.events.count("observe") == samples
    assert m.scope.first_failure == first_failure
    assert entry.primaryraw is record.raw_error is original


@pytest.mark.parametrize("kind", ["probe", "probe_floor_text", "malformed_low", "pressure_low"])
def test_nonfloor_observation_failures_keep_generic_cause(floor_machine, kind):
    m = floor_machine
    probe_error = (BenchmarkMemoryError("resource policy available floor violated")
                   if kind == "probe_floor_text" else RuntimeError("host probe unavailable"))
    if kind in ("probe", "probe_floor_text"):
        m.snapshot_error = probe_error
    else:
        m.row = available(15 * GiB)
        if kind == "malformed_low":
            m.row["free_bytes"] = 1
        else:
            m.row["pressure"] = "warning"
    with pytest.raises(resources.ResourcePolicyViolation, match="^resource observation failed$") as raised:
        m.scope.start()
    original = raised.value.__cause__
    entry = m.scope._scopefull
    record = next(r for r in entry.records_iter() if r.phase == "observation")
    assert entry.primaryraw is m.scope.primary_error is record.raw_error is original
    assert record.fulloutcome.error is original
    if kind in ("probe", "probe_floor_text"):
        assert original is probe_error
    elif kind == "pressure_low":
        assert original.args == ("resource policy memory pressure refusal",)
    assert record.format_record.action is not resources._format_available_floor
    assert "reason=available_floor_violated" not in str(raised.value)
    assert m.scope.thread is None


def test_floor_formatter_failure_retains_original_and_formats_once(floor_machine, monkeypatch):
    m = floor_machine
    m.row = available(22 * GiB)
    fault = RuntimeError("formatter failed")
    calls = []
    def formatter(*args):
        calls.append(args)
        raise fault
    monkeypatch.setattr(resources, "_format_available_floor", formatter)
    with pytest.raises(resources.ResourcePolicyViolation) as raised:
        m.scope.start()
    assert str(raised.value) == (
        "resource policy available floor violated; diagnostic formatting unavailable")
    original = raised.value.__cause__
    entry = m.scope._scopefull
    record = next(r for r in entry.records_iter() if r.phase == "observation")
    full = record.fulloutcome
    formatting = record.format_record
    assert type(original) is BenchmarkMemoryError
    assert entry.primaryraw is m.scope.primary_error is record.raw_error is full.error is original
    assert formatting.raw_error is formatting.fulloutcome.error is fault
    assert formatting.capture_error is None and record.bookkeeping_error is None
    for _ in range(2):
        m.scope._fail_safely(original, record)
    assert len(calls) == 1
    assert record.fulloutcome is full and full.error is original
    assert formatting.raw_error is formatting.fulloutcome.error is fault
    assert m.scope.first_failure["message"] == str(raised.value)


def test_floor_formatter_and_reserved_cleanup_failures_remain_independent(floor_machine, monkeypatch):
    m = floor_machine
    m.scope.start()
    m.row = available(15 * GiB)
    formatting_fault = RuntimeError("formatter failed")
    cleanup_fault = RuntimeError("reserved monitor join failed")
    calls = []
    def formatter(*args):
        calls.append("format")
        raise formatting_fault
    monkeypatch.setattr(resources, "_format_available_floor", formatter)
    entry = m.scope._scopefull
    def failed_join():
        calls.append("join")
        raise cleanup_fault
    entry.records["monitor_join"].bind(failed_join)
    with pytest.raises(resources.ResourcePolicyViolation) as raised:
        m.scope.observe()
    original = raised.value.__cause__
    assert type(original) is BenchmarkMemoryError
    assert str(raised.value) == resources._FLOOR_DIAGNOSTIC_FALLBACK
    entry.fail(original)
    record = next(r for r in entry.records_iter()
                  if r.phase == "observation" and r.raw_error is original)
    assert entry.primaryraw is m.scope.primary_error is record.fulloutcome.error is original
    assert record.format_record.raw_error is record.format_record.fulloutcome.error is formatting_fault
    join = entry.records["monitor_join"]
    assert join.raw_error is join.fulloutcome.error is cleanup_fault
    for phase in ("retire", "prompt_close", "monitor_stop", "parent", "association", "releaseprep"):
        assert entry.records[phase].started
    assert entry.records["monitor_stop"].action_ack
    assert calls == ["format", "join"]
    assert not m.scope.monitor_joined and not resources._physical_custody_complete(entry)
    assert not entry.records["releaseprep"].action_ack
    assert m.registry_domain["_CONTROLLED_ENTRY"] is entry and entry.state == "QUARANTINED"
    assert not m.commits


def test_controller_only_and_no_unrelated_adoption(machine):
    m = machine
    m.scope.start()
    assert m.scope.peak_rss == 100
    assert m.scope.members == {} and ("children", 100) not in m.events
    m.scope.finish()
    assert m.processes[999].exists


def test_launch_admit_register_observe_before_stdin(machine):
    m = machine
    m.scope.start()
    child = m.scope.launch(m.Popen, ["worker"])
    m.scope.communicate(child, b"private request", timeout=300)
    assert m.events.index("observe") < m.events.index(("launch", child.pid))
    assert any(e[0] == "stdin" for e in m.events if isinstance(e, tuple))
    m.scope.retire()
    assert not m.scope.roots and m.processes[999].exists


def test_launch_floor_blocks_before_factory(machine):
    m = machine
    m.scope.start()
    m.row = available(24 * GiB - 16384)
    calls = []
    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return m.Popen(*args, **kwargs)
    with pytest.raises(resources.ResourcePolicyViolation, match="available floor violated") as raised:
        m.scope.launch(factory, ["worker"])
    assert type(raised.value.__cause__) is BenchmarkMemoryError
    assert raised.value.__cause__.args == ("resource policy available floor violated",)
    assert calls == [] and m.scope._scopefull.launches is None


def test_registry_domains_isolate_owners_without_resetting_production(machine, monkeypatch):
    m = machine
    production = _CLAIM_CONTROLLED_ENTRY.__globals__
    original_slot, original_lock = m.production_registry
    assert production["_CONTROLLED_ENTRY"] is original_slot
    assert production["_CONTROLLED_ENTRY_LOCK"] is original_lock
    domain_a, scope_a = m.registry_domain, m.scope
    owner_a = scope_a._scopefull
    assert domain_a["_CONTROLLED_ENTRY"] is owner_a
    assert scope_a.thread is None and owner_a.state == "ACTIVE"
    with pytest.raises(RuntimeError, match="controlled benchmark custody unavailable"):
        resources.ExecutionResourceScope(policy(), snapshot=scope_a.snapshot,
            clock=scope_a.clock, process_factory=scope_a.process_factory)
    assert domain_a["_CONTROLLED_ENTRY"] is owner_a
    domain_b = _install_registry_domain(monkeypatch)
    scope_b = resources.ExecutionResourceScope(policy(), snapshot=scope_a.snapshot,
        clock=scope_a.clock, process_factory=scope_a.process_factory)
    owner_b = scope_b._scopefull
    assert owner_b is not owner_a and owner_b.state == "ACTIVE" and scope_b.thread is None
    assert domain_a["_CONTROLLED_ENTRY"] is owner_a
    assert domain_b["_CONTROLLED_ENTRY"] is owner_b
    assert any(domain is domain_a for domain in _RETAINED_REGISTRY_DOMAINS)
    assert any(domain is domain_b for domain in _RETAINED_REGISTRY_DOMAINS)
    assert domain_a["_CONTROLLED_ENTRY_LOCK"] is not domain_b["_CONTROLLED_ENTRY_LOCK"]
    for domain in (domain_a, domain_b):
        assert domain["_CONTROLLED_ENTRY_LOCK"] is not original_lock
        for original in (_CLAIM_CONTROLLED_ENTRY, _RELEASE_CONTROLLED_ENTRY):
            clone = domain[original.__name__]
            assert clone.__globals__ is domain and clone.__code__ is original.__code__
            assert clone.__defaults__ is original.__defaults__
            assert clone.__closure__ is original.__closure__
            assert clone.__kwdefaults__ is original.__kwdefaults__
    assert production["_CONTROLLED_ENTRY"] is original_slot
    assert production["_CONTROLLED_ENTRY_LOCK"] is original_lock
    # Neither inert scope is re-entered or cleaned up after the domain switch.


def test_untrusted_factory_rejected_before_callback(machine):
    m = machine
    m.scope.start()
    calls = []
    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return m.Popen(*args, **kwargs)
    with pytest.raises(resources.ResourcePolicyViolation, match="untrusted controlled process constructor"):
        m.scope.launch(factory, ["worker"])
    assert calls == [] and m.scope._scopefull.launches is None
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in m.events)


def test_changed_initializer_rejected_before_callback(machine, monkeypatch):
    m = machine
    m.scope.start()
    calls = []
    def initializer(self, *args, **kwargs):
        calls.append((self, args, kwargs))
    monkeypatch.setattr(m.Popen, "__init__", initializer)
    with pytest.raises(resources.ResourcePolicyViolation, match="untrusted controlled process constructor"):
        m.scope.launch(m.Popen, ["worker"])
    assert calls == [] and m.scope._scopefull.launches is None
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in m.events)


def test_deduplicated_roles_helpers_and_owned_orphans(machine):
    m = machine
    m.scope.start()
    worker = m.scope.launch(m.Popen, ["worker"])
    for pid in (300, 301, 302): m.add(pid, parent=worker.pid, rss=200)
    m.add(400, parent=300, rss=50)
    m.scope.observe()
    assert m.scope.peak_rss == 100 + 100 + 3 * 200 + 50
    m.processes[worker.pid].exists = False
    m.processes[300].parent = 1
    m.processes[300].children = [400]
    m.scope.observe()
    assert (300, 300.0) in m.scope.members and (400, 400.0) in m.scope.members
    m.scope.retire()
    assert m.processes[999].exists


def test_rss_exact_ceiling_then_one_byte_over(machine):
    m = machine
    m.processes[100].rss = 8 * GiB
    m.scope.start()
    m.processes[100].rss += 1
    sequence = m.scope.sample_sequence
    with pytest.raises(resources.ResourcePolicyViolation, match="RSS ceiling") as raised:
        m.scope.observe()
    entry = m.scope._scopefull
    record = next(r for r in entry.records_iter() if r.raw_error is raised.value)
    assert entry.primaryraw is m.scope.primary_error is record.fulloutcome.error is raised.value
    assert record.enforcement_error is raised.value
    assert m.scope.first_failure["message"] == str(raised.value)
    assert m.scope.peak_rss == 8 * GiB + 1 and m.scope.sample_sequence == sequence


@pytest.mark.parametrize("error_type", [RuntimeError, resources.ResourcePolicyViolation])
def test_observation_probe_error_keeps_distinct_diagnostic_and_original(machine, error_type):
    m = machine
    m.scope.start()
    original = error_type("aggregate controller/owned RSS ceiling violated")
    m.snapshot_error = original
    sequence = m.scope.sample_sequence
    with pytest.raises(resources.ResourcePolicyViolation, match="^resource observation failed$") as raised:
        m.scope.observe()
    assert raised.value.__cause__ is original
    entry = m.scope._scopefull
    record = next(r for r in entry.records_iter() if r.raw_error is original)
    assert entry.primaryraw is m.scope.primary_error is record.fulloutcome.error is original
    assert record.enforcement_error is None
    assert m.scope.first_failure["message"] == str(original)
    assert m.scope.sample_sequence == sequence


def test_owned_runner_rss_refusal_preserves_first_violation_and_cleans_child(
        machine, monkeypatch, tmp_path):
    from pllm.runtime import client_process_usage

    m = machine
    monkeypatch.setattr(client_process_usage, "client_popen_factory", lambda factory: factory)
    def no_finalize(*args):
        pytest.fail("worker never returned from launch")
    monkeypatch.setattr(client_process_usage, "finalize_client_payload", no_finalize)
    m.scope.start()
    # Launch admission passes; the newly owned worker puts the aggregate exactly
    # one byte over the unchanged ceiling before any private request is sent.
    def registered(child):
        m.processes[child.pid].rss = 8 * GiB + 1 - m.processes[100].rss
    m.hooks["popen_registered"] = registered
    case = BenchmarkCase("one", BenchmarkTarget.runtime("python"))
    with pytest.raises(resources.ResourcePolicyViolation, match="owned process launch failed") as raised:
        runner._execute(case, Sampling(processes=1, resource_policy=policy()), {},
            bytes(32), tmp_path, _resources=m.scope)
    original = raised.value.__cause__
    assert type(original) is resources.ResourcePolicyViolation
    assert str(original) == "aggregate controller/owned RSS ceiling violated"
    entry, owner = m.scope._scopefull, m.scope._scopefull.launches
    record = next(r for r in entry.records_iter() if r.phase == "observation"
                  and r.raw_error is original)
    assert entry.primaryraw is m.scope.primary_error is record.fulloutcome.error is original
    assert m.scope.first_failure["message"] == str(original)
    assert owner.initialized and owner.birth == (owner.process.pid, float(owner.process.pid))
    assert owner.records["wait"].action_ack and owner.physical_complete()
    assert not m.processes[owner.process.pid].exists
    assert not m.scope.roots and not m.scope.members
    assert not any(isinstance(event, tuple) and event[0] == "stdin" for event in m.events)
    body = next(r for r in entry.records_iter() if r.phase == "execution_body")
    assert not body.action_ack and body.raw_error is raised.value
    m.scope.abort(raised.value)
    assert entry.primaryraw is original and m.scope.monitor_joined
    assert m.scope.state != "DECIDED" and not m.commits and not m.reports
    assert m.processes[999].exists


@pytest.mark.parametrize("kind", ["reused", "denied", "stale", "overflow"])
def test_uncertain_resource_observations_are_sticky(machine, kind):
    m = machine
    m.scope.start()
    worker = m.scope.launch(m.Popen, ["worker"])
    if kind == "reused": m.processes[worker.pid].born += 1
    elif kind == "denied": m.denial = worker.pid
    elif kind == "stale": m.now += 1
    else:
        for pid in range(1000, 1257): m.add(pid, parent=worker.pid)
    with pytest.raises(resources.ResourcePolicyViolation): m.scope.observe()
    first = deepcopy(m.scope.first_failure)
    m.scope._fail(RuntimeError("later callback error"))
    assert m.scope.first_failure == first
    with pytest.raises(resources.ResourcePolicyViolation): m.scope.check()


def test_observation_span_bound(machine):
    m = machine
    m.scope.start()
    sequence, ack = m.scope.sample_sequence, m.scope.final_ack
    m.scope.final_request = ack + 1
    m.hooks[100] = lambda: setattr(m, "now", m.now + 0.51)
    with pytest.raises(resources.ResourcePolicyViolation, match="^resource observation failed$") as raised:
        m.scope.observe()
    cause = raised.value.__cause__
    assert isinstance(cause, resources.ResourcePolicyViolation)
    assert str(cause) == "resource observation/traversal stale"
    assert m.scope.sample_sequence == sequence and m.scope.final_ack == ack
    assert not m.scope.ack_event.is_set()
    assert m.scope.state != "DECIDED" and not m.scope.finished


def test_monitor_exception_remains_suite_visible(machine):
    m = machine
    m.scope.start()
    m.snapshot_error = RuntimeError("callback/telemetry failed")
    calls = [0]
    def wait(*, timeout):
        calls[0] += 1
        if calls[0] == 2: m.scope.stop_intent = True
        return False
    m.scope.wake_event.wait = wait
    m.scope.thread.target()
    assert m.scope.first_failure["message"] == "callback/telemetry failed"
    with pytest.raises(resources.ResourcePolicyViolation): m.scope.check()


def test_cleanup_monitor_alive_and_shared_deadline(machine):
    m = machine
    m.scope.start()
    m.scope.launch(m.Popen, ["worker"])
    m.scope.launch(m.Popen, ["helper"])
    owner = m.scope._scopefull.launches
    owners = (owner, owner.previous)
    seen = []
    def wait(process, *, timeout):
        assert m.scope.thread.is_alive() and not m.scope.stop_event.is_set()
        seen.append((process.pid, timeout))
        m.now += 5
        return 0
    m.hooks["trusted_wait"] = wait
    m.scope.retire()
    assert len(seen) == 2 and seen[1][1] == seen[0][1] - 5
    assert {pid for pid, _ in seen} == {owner.process.pid for owner in owners}
    assert all(owner.records["wait"].action_ack and owner.records["wait"].raw_value == 0
               and owner.records["wait"].fulloutcome.value == 0 for owner in owners)
    assert not m.scope.stop_event.is_set()


def test_cleanup_uncertainty_keeps_handles_and_never_kills_unrelated(machine):
    m = machine
    m.scope.start()
    child = m.scope.launch(m.Popen, ["worker"])
    original = RuntimeError("first pressure violation")
    m.scope._fail(original)
    entry, owner = m.scope._scopefull, m.scope._scopefull.launches
    m.denial = child.pid
    with pytest.raises(resources.ResourcePolicyViolation): m.scope.retire()
    assert m.scope.first_failure["message"] == "first pressure violation"
    assert entry.primaryraw is original and m.scope.roots and m.scope.members
    assert any(record.raw_error is original and record.fulloutcome is not None
               and record.fulloutcome.error is original for record in entry.records_iter())
    for name in ("discovery_before", "term", "kill", "discovery_after"):
        record = owner.records[name]
        assert isinstance(record.raw_error, psutil.AccessDenied) and record.raw_error.pid == child.pid
        assert record.fulloutcome.error is record.raw_error
    assert not resources._physical_custody_complete(entry)
    assert m.processes[999].exists
    assert not any(isinstance(event, tuple) and event[:2] == ("signal", 999) for event in m.events)
    deadline = m.scope.cleanup_deadline
    terminal_deadline = m.scope.terminal_deadline
    native_actions = [event for event in m.events if isinstance(event, tuple)
                      and event[0] in ("signal", "wait", "stdin")]
    m.now += 31
    with pytest.raises(resources.ResourcePolicyViolation): m.scope.retire()
    assert m.scope.cleanup_deadline == deadline
    assert m.scope.terminal_deadline == terminal_deadline and entry.primaryraw is original
    assert [event for event in m.events if isinstance(event, tuple)
            and event[0] in ("signal", "wait", "stdin")] == native_actions


def suite_fixture(machine, monkeypatch):
    m = machine
    build = {"attributes": {"fixture": True}, "digest": digest({"fixture": True})}
    m.stdout = canonical(build)
    monkeypatch.setattr(resources, "ExecutionResourceScope", lambda policy: m.scope)
    suite = BenchmarkSuite(tuple(BenchmarkCase(name, BenchmarkTarget.runtime("python"))
        for name in ("one", "two")), Sampling(processes=1, resource_policy=policy()))
    return suite


def test_suite_baseline_before_inspection_and_policy_failure_aborts_next_case(machine, monkeypatch):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    executed, reports = [], []
    original = RuntimeError("policy violation in warmup")
    handoffs = []
    handoff = m.scope._success_handoff
    monkeypatch.setattr(m.scope, "_success_handoff", lambda: handoffs.append(True) or handoff())
    def execute(case, *args, **kwargs):
        executed.append(case.name)
        m.scope._fail(original)
        return {"status": "failed", "failure_code": "worker_failed"}
    monkeypatch.setattr(runner, "_execute", execute)
    def progress(scope, path, doc, *, failure=False):
        if failure: raise scope.correction_refusal
        assert not doc["complete"]
        reports.append(deepcopy(doc))
    monkeypatch.setattr(runner, "_policy_checkpoint", progress)
    with pytest.raises(RuntimeError, match="incomplete"):
        runner.benchmark_suite(suite)
    assert executed == ["one"] and not reports[-1]["complete"]
    assert m.events.index("observe") < next(i for i, e in enumerate(m.events)
        if isinstance(e, tuple) and e[0] == "launch")
    entry = m.scope._scopefull
    assert entry.primaryraw is original
    assert any(record.raw_error is original and record.fulloutcome is not None
               and record.fulloutcome.error is original for record in entry.records_iter())
    refusal = entry.records["refusal"]
    assert refusal.raw_error is refusal.fulloutcome.error is m.scope.correction_refusal
    assert all(entry.records[name].started for name in
               ("retire", "prompt_close", "monitor_stop", "monitor_join", "parent", "association", "releaseprep"))
    assert not m.scope.finished and m.scope.state != "DECIDED" and not handoffs


@pytest.mark.parametrize("phase", ["final_write", "postinspect", "report_error"])
def test_late_failures_never_return_completed_run(machine, monkeypatch, phase):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    reports = []
    original = (OSError("final report write failed") if phase == "report_error"
                else RuntimeError("late " + phase + " violation"))
    handoffs = []
    handoff = m.scope._success_handoff
    monkeypatch.setattr(m.scope, "_success_handoff", lambda: handoffs.append(True) or handoff())
    monkeypatch.setattr(runner, "_execute", lambda *a, **k:
        {"status": "failed", "failure_code": "worker_failed"})
    original_inspect = runner.inspect_build
    inspections = [0]
    def inspect(*args, **kwargs):
        inspections[0] += 1
        result = original_inspect(*args, **kwargs)
        if inspections[0] == 2 and phase == "postinspect":
            m.scope._fail(original)
        return result
    monkeypatch.setattr(runner, "inspect_build", inspect)
    def stage(stage):
        assert not m.scope.stop_event.is_set()
        m.scope._fail(original)
    if phase == "final_write":
        m.hooks["stage"] = stage
    elif phase == "report_error":
        def write(stream, value): raise original
        m.hooks["stream_write"] = write
    def progress(scope, path, doc, *, failure=False):
        if failure: raise scope.correction_refusal
        assert not doc["complete"]
        reports.append(deepcopy(doc))
    monkeypatch.setattr(runner, "_policy_checkpoint", progress)
    with pytest.raises((RuntimeError, OSError)):
        runner.benchmark_suite(suite, output="fake-never-published.json")
    entry = m.scope._scopefull
    assert inspections == [2] and reports and all(not doc["complete"] for doc in reports)
    assert entry.primaryraw is original
    assert any(record.raw_error is original and record.fulloutcome is not None
               and record.fulloutcome.error is original for record in entry.records_iter())
    refusal = entry.records["refusal"]
    assert refusal.raw_error is refusal.fulloutcome.error is m.scope.correction_refusal
    if phase == "postinspect":
        assert entry.writers is None
    else:
        publication = entry.writers
        assert publication is m.scope.publication and publication.document["complete"]
        assert not publication.publish_record.started
        if phase == "final_write":
            assert publication.prepare_record.action_ack and publication.records["write"].action_ack
        else:
            write_record = publication.records["write"]
            assert write_record.raw_error is write_record.fulloutcome.error is original
            assert all(publication.records[name].started for name in ("flush", "fsync", "streamclose", "discard"))
    assert m.commits == [] and not handoffs and not m.scope.finished and m.scope.state != "DECIDED"


def test_failure_to_correct_report_is_terminal(machine, monkeypatch):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    monkeypatch.setattr(runner, "_execute", lambda *a, **k:
        {"status": "failed", "failure_code": "worker_failed"})
    original = RuntimeError("late policy violation")
    handoffs = []
    handoff = m.scope._success_handoff
    monkeypatch.setattr(m.scope, "_success_handoff", lambda: handoffs.append(True) or handoff())
    def stage(stage):
        m.scope._fail(original)
    m.hooks["stage"] = stage
    with pytest.raises(RuntimeError, match="incomplete"):
        runner.benchmark_suite(suite, output="fake-never-published.json")
    assert m.commits == []
    entry = m.scope._scopefull
    assert entry.primaryraw is original
    refusal = entry.records["refusal"]
    assert refusal.started and refusal.raw_error is refusal.fulloutcome.error is m.scope.correction_refusal
    assert not entry.writers.publish_record.started and entry.writers.discard_record.started
    assert all(not doc["complete"] for doc in m.reports[:-1])
    assert all(event[1] == entry.writers.path for event in m.events
               if isinstance(event, tuple) and event[0] == "unlink")
    assert not handoffs and not m.scope.finished and m.scope.state != "DECIDED"


def test_normal_failed_payload_can_continue_without_policy_violation(machine, monkeypatch):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    seen = []
    def execute(case, *a, **k):
        seen.append(case.name)
        return {"status": "failed", "failure_code": "worker_failed"}
    monkeypatch.setattr(runner, "_execute", execute)
    result = runner.benchmark_suite(suite)
    assert seen == ["one", "two"] and result.to_dict()["complete"]
    assert m.scope.finished and m.processes[999].exists


def test_policy_changes_existing_comparison_commitment_without_changing_worker_measurement():
    case = BenchmarkCase("one", BenchmarkTarget.runtime("python"))
    build = {"attributes": {}, "digest": digest({})}
    original = {key: "a" * 64 for key in ("source_digest", "numeric_digest", "privacy_digest",
        "state_digest", "workload_digest", "output_digest", "measurement_digest")}
    values = []
    for selected in (policy(), policy(aggregate_rss_bytes=10 * GiB)):
        suite = BenchmarkSuite((case,), Sampling(resource_policy=selected))
        row = runner._result(case, suite, 0, "b" * 64, build,
            {"status": "failed", "failure_code": "worker_failed", "comparison": dict(original)}).to_dict()
        execution = row["execution"]
        assert execution["details"]["resource_control"]["worker_measurement_digest"] == "a" * 64
        values.append(execution["comparison"]["measurement_digest"])
    assert values[0] != values[1]


def test_worker_measurement_and_evidence_consumers_normalize_policy(tmp_path):
    from pllm._benchmark_worker import Measurement
    from pllm._benchmark_evidence import validate_execution

    sampling = Sampling(processes=1, resource_policy=policy().to_spec())
    # Measurement construction only: no target/admission/import execution.
    measured = Measurement(dict(sampling=sampling.to_spec(), salt="ab" * 32,
        inputs={}, directory=str(tmp_path)))
    assert measured.sampling == sampling
    assert measured.admission["limit_bytes"] == Sampling().memory_bytes
    case = BenchmarkCase("one", BenchmarkTarget.runtime("python"))
    suite = BenchmarkSuite((case,), sampling)
    build = {"attributes": {}, "digest": digest({})}
    row = runner._result(case, suite, 0, "b" * 64, build,
        {"status": "failed", "failure_code": "worker_failed"}).to_dict()
    assert validate_execution(row["execution"], row)["sampling"] == sampling.to_spec()


def test_absent_policy_uses_legacy_inspection_and_no_scope(monkeypatch):
    calls = []
    build = {"attributes": {}, "digest": digest({})}
    def run(command, **kwargs):
        calls.append(kwargs)
        return NS(stdout=canonical(build))
    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(resources, "ExecutionResourceScope", lambda *a, **k:
        pytest.fail("absent policy created resource scope"))
    assert runner.inspect_build() == build
    assert calls == [dict(capture_output=True, timeout=120, env=runner._environment(), check=True)]
    monkeypatch.setattr(runner, "_execute", lambda *a, **k:
        {"status": "failed", "failure_code": "worker_failed"})
    suite = BenchmarkSuite((BenchmarkCase("one", BenchmarkTarget.runtime("python")),),
                           Sampling(processes=1))
    result = runner.benchmark_suite(suite).to_dict()
    assert result["complete"] and "resource_policy" not in result


def test_missing_policy_run_diagnostics_cannot_claim_complete():
    suite = BenchmarkSuite((BenchmarkCase("one", BenchmarkTarget.runtime("python")),),
                           Sampling(processes=1, resource_policy=policy()))
    with pytest.raises(ValueError, match="requires policy diagnostics"):
        runner.BenchmarkRun(dict(schema="pllm.benchmark_run.v1", suite=suite.to_spec(),
            cohort="a" * 64, complete=False, results=[]))


def test_failed_birth_capture_keeps_launch_handle_without_sending_stdin(machine):
    m = machine
    m.scope.start()
    def registered(child):
        m.denial = child.pid
    m.hooks["popen_registered"] = registered
    with pytest.raises(resources.ResourcePolicyViolation) as raised:
        m.scope.launch(m.Popen, ["worker"])
    entry, owner = m.scope._scopefull, m.scope._scopefull.launches
    assert len(m.scope.roots) == 1
    assert next(iter(m.scope.roots.values())) == (owner.process, None)
    assert owner.initialized and owner.birth is None and all(pipe is not None for pipe in owner.pipes)
    assert all(adapter is not None for adapter in owner.adapters)
    assert owner.records["pipes"].action_ack and owner.records["adapters"].action_ack
    original = owner.records["adopt"].raw_error
    assert isinstance(original, psutil.AccessDenied) and original.pid == owner.process.pid
    assert entry.primaryraw is raised.value.__cause__ is original
    assert owner.records["adopt"].fulloutcome.error is original
    assert not any(isinstance(e, tuple) and e[0] == "stdin" for e in m.events)


def test_vanished_child_does_not_hide_live_root_rss(machine):
    m = machine
    m.scope.start()
    child = m.scope.launch(m.Popen, ["worker"])
    m.add(300, parent=child.pid)
    m.scope.observe()
    m.processes[300].exists = False
    m.processes[child.pid].rss = 8 * GiB
    with pytest.raises(resources.ResourcePolicyViolation, match="RSS ceiling"):
        m.scope.observe()


def test_finish_samples_after_final_work_then_joins_without_revalidation(machine):
    m = machine
    m.scope.start()
    m.events.append("final-report-written")
    m.scope.finish()
    assert m.events[-1][0] == "monitor-join"
    assert m.scope.final_ack == m.scope.final_request == 1 and m.scope.state == "DECIDED"
    events = list(m.events)
    m.scope.finish()
    assert m.events == events


def test_owned_worker_protocol_withholds_request_and_retires_before_return(machine, monkeypatch, tmp_path):
    from pllm._benchmark_worker import PROTOCOL
    from pllm.runtime import client_process_usage

    m = machine
    finalized = []
    monkeypatch.setattr(client_process_usage, "client_popen_factory", lambda factory: factory)
    monkeypatch.setattr(client_process_usage, "finalize_client_payload", lambda payload, child:
        finalized.append((payload, child.pid, not m.scope.roots)))
    m.stdout = canonical(dict(protocol=PROTOCOL, status="failed", failure_code="worker_failed"))
    m.scope.start()
    case = BenchmarkCase("one", BenchmarkTarget.runtime("python"))
    result = runner._execute(case, Sampling(processes=1, resource_policy=policy()),
        {}, bytes(32), tmp_path, _resources=m.scope)
    assert result["protocol"] == PROTOCOL
    assert finalized[0][2] and not m.scope.roots
    assert not m.scope.stop_event.is_set()


def test_communication_deadline_never_refreshes_and_stdin_sent_once(machine):
    m = machine
    m.scope.start()
    child = m.scope.launch(m.Popen, ["worker"])
    bodies = []
    def communicate(body=None, *, timeout):
        bodies.append(body)
        m.now += timeout
        raise runner.subprocess.TimeoutExpired(child.args, timeout)
    child.communicate = communicate
    with pytest.raises(runner.subprocess.TimeoutExpired):
        m.scope.communicate(child, b"request", timeout=0.3)
    assert bodies[0] == b"request" and all(body is None for body in bodies[1:])
    assert m.now == pytest.approx(0.3)


@pytest.mark.parametrize("failure", ["count", "page", "deallocate", "sysctl", "pressure",
    "statistics_status", "page_status", "zero_port", "sysctl_size"])
def test_mach_read_failures_are_closed_with_no_real_host_calls(failure):
    class Library:
        def mach_host_self(self): return 0 if failure == "zero_port" else 7
        def host_statistics64(self, host, flavor, stats, count):
            count._obj.value = 37 if failure == "count" else 38
            stats._obj.free_count = 100
            return int(failure == "statistics_status")
        def host_page_size(self, host, page):
            assert type(page._obj) is ctypes.c_size_t
            assert ctypes.sizeof(page._obj) == 8
            page._obj.value = 123 if failure == "page" else 16384
            return int(failure == "page_status")
        def mach_port_deallocate(self, task, host): return int(failure == "deallocate")
        def sysctlbyname(self, name, value, size, new, newsize):
            if failure == "sysctl": return 1
            if failure == "sysctl_size": size._obj.value -= 1
            if name == b"vm.swapusage":
                value._obj.xsu_used = 0
            else:
                value._obj.value = (64 * GiB if name == b"hw.memsize" else
                                     (0 if failure == "pressure" else 1))
            return 0
    with pytest.raises(RuntimeError): host_swap._HostReader((Library(), 8)).read()


@pytest.fixture
def mach_loader(monkeypatch):
    """Exercise the real loader configuration without any SDK library load."""
    state = NS(loads=[], task_reads=[])
    lib = NS(**{name: NS() for name in ("mach_host_self", "host_statistics64",
        "host_page_size", "sysctlbyname", "mach_port_deallocate")})

    class Port(ctypes.c_uint32):
        @classmethod
        def in_dll(cls, library, name):
            assert library is lib and name == "mach_task_self_"
            state.task_reads.append(name)
            return cls(8)

    def load(path):
        state.loads.append(path)
        return lib

    # Replace only host_swap's ctypes reference, not the global ctypes module.
    # Port.in_dll and CDLL are both fake; no native symbol lookup can occur.
    shim = NS(**{name: getattr(ctypes, name) for name in ("sizeof", "alignment",
        "c_size_t", "c_void_p", "c_long", "c_uint64", "c_int", "POINTER", "c_char_p")})
    shim.c_uint32, shim.CDLL = Port, load
    monkeypatch.setattr(host_swap, "ctypes", shim)
    monkeypatch.setattr(host_swap, "sys", NS(platform="darwin"))
    state.lib, state.shim, state.Port = lib, shim, Port
    return state


def test_loader_binds_host_page_size_to_lp64_vm_size_pointer(mach_loader):
    m = mach_loader
    # Bypass the cache: this tests binding configuration, not a cached library.
    lib, task = host_swap._libsystem.__wrapped__()
    assert lib is m.lib and task == 8
    assert m.loads == ["/usr/lib/libSystem.B.dylib"]
    assert m.task_reads == ["mach_task_self_"]
    assert lib.host_page_size.argtypes == [m.Port, ctypes.POINTER(ctypes.c_size_t)]
    assert lib.host_page_size.restype is ctypes.c_int
    assert ctypes.sizeof(lib.host_page_size.argtypes[0]) == 4
    assert ctypes.sizeof(lib.host_page_size.argtypes[1]._type_) == 8
    assert lib.host_statistics64.argtypes == [m.Port, ctypes.c_int,
        ctypes.POINTER(host_swap._VmStatisticsRev1), ctypes.POINTER(m.Port)]
    assert ctypes.sizeof(host_swap._VmStatisticsRev1) == 152


@pytest.mark.parametrize("kind", ["c_size_t", "c_void_p", "c_long", "c_uint64",
                                  "c_uint32", "c_int"])
def test_loader_rejects_unsupported_abi_width_before_loading(mach_loader, kind):
    m = mach_loader
    selected = getattr(m.shim, kind)
    real_sizeof = m.shim.sizeof
    m.shim.sizeof = lambda actual: (4 if kind not in {"c_uint32", "c_int"} else 8) \
        if actual is selected else real_sizeof(actual)
    with pytest.raises(RuntimeError, match="LP64 vm_size_t/host ABI"):
        host_swap._libsystem.__wrapped__()
    assert m.loads == [] and m.task_reads == []


@pytest.mark.parametrize("changes", [
    {"physical_total_bytes": 0}, {"physical_total_bytes": 28 * GiB - 16384},
    {"physical_total_bytes": 64 * GiB + 1}, {"physical_total_bytes": 1 << 64},
    {"free_count_including_speculative": 1 << 32}, {"inactive_count": 1 << 32},
    {"swapout_pages": 1 << 64},
    {"swapout_pages": (1 << 64) - 1, "swapout_bytes": ((1 << 64) - 1) * 16384},
    {"swapout_pages": (1 << 64) - 1, "swapout_bytes": (((1 << 64) - 1) * 16384) % (1 << 64)},
])
def test_host_physical_bounds_and_swapout_product_overflow_reject(changes):
    with pytest.raises(RuntimeError):
        host_swap.validate_observation(observation(**changes))


def test_host_swapout_product_uint64_boundary_is_exact():
    page = 16384
    pages = ((1 << 64) - 1) // page
    row = observation(swapout_pages=pages, swapout_bytes=pages * page)
    assert host_swap.validate_observation(row) is row
    with pytest.raises(RuntimeError):
        host_swap.validate_observation(observation(swapout_pages=pages + 1,
            swapout_bytes=(pages + 1) * page))


def test_repaired_host_reader_still_makes_telemetry_failure_sticky(machine, monkeypatch):
    m = machine
    m.scope.start()
    class Library:
        def mach_host_self(self): return 7
        def host_statistics64(self, host, flavor, stats, count):
            return 0
        def host_page_size(self, host, page):
            assert type(page._obj) is ctypes.c_size_t
            assert ctypes.sizeof(page._obj) == 8
            return 1
        def mach_port_deallocate(self, task, host): return 0
        def sysctlbyname(self, *args): pytest.fail("read past failed Mach telemetry")
    m.scope.snapshot = host_swap._HostReader((Library(), 8)).read
    with pytest.raises(resources.ResourcePolicyViolation): m.scope.observe()
    first = deepcopy(m.scope.first_failure)
    assert first["message"] == "host_page_size failed"
    m.scope.snapshot = lambda: observation()
    with pytest.raises(resources.ResourcePolicyViolation): m.scope.observe()
    assert m.scope.first_failure == first


@pytest.mark.parametrize("which", ["state", "ownership"])
def test_timed_lock_failure_diagnostics_never_reacquire_failed_lock(machine, which):
    m = machine
    m.scope.start()
    class RefusingLock:
        calls = 0
        def acquire(self, *, timeout):
            assert 0 <= timeout <= 0.5
            self.calls += 1
            m.now += timeout
            return False
        def release(self): pytest.fail("unacquired lock released")
    lock = RefusingLock()
    if which == "state": m.scope.state_lock = lock
    else: m.scope.lock = lock
    operation = m.scope.check if which == "state" else m.scope.observe
    with pytest.raises(resources.ResourcePolicyViolation) as initial:
        operation()
    first = m.scope.local_error
    assert initial.value is first
    diagnostic = m.scope.diagnostics()
    if which == "state":
        with pytest.raises(RuntimeError, match="^resource-controlled benchmark incomplete$") as repeated:
            m.scope.check()
        assert repeated.value is m.scope.terminal_failure
        assert m.scope.custody_incomplete and m.scope._scopefull.primaryraw is first
    else:
        with pytest.raises(resources.ResourcePolicyViolation) as repeated:
            m.scope.check()
        assert repeated.value is first
    assert lock.calls == 1 and m.scope.local_error is first
    assert diagnostic["first_failure"]["message"] == str(first)
    assert diagnostic["cleanup_errors"]
    assert m.scope.state != "DECIDED"


def test_ordinary_retirement_resets_episode_not_terminal(machine):
    m = machine
    m.scope.start()
    m.scope.retire()
    assert m.scope.cleanup_deadline is None and m.scope.terminal_deadline is None
    assert m.scope.state == "ACTIVE"
    m.scope.launch(m.Popen, ["next-worker"])
    m.scope.begin_terminal()
    terminal = m.scope.terminal_deadline
    m.scope.retire()
    assert m.scope.cleanup_deadline is None and m.scope.terminal_deadline == terminal
    m.now += 1
    m.scope.begin_terminal()
    assert m.scope.terminal_deadline == terminal
    assert m.scope.operation_deadline(30) == terminal


def test_ckks_command_deadline_caps_retirement_and_vetoes_late_report(machine, monkeypatch, capsys):
    from examples.benchmarks.openfhe_ckks_continuation import supervise_ckks_control

    m = machine
    m.now = 270
    monkeypatch.setattr(resources, "ExecutionResourceScope", lambda policy: m.scope)
    quote = {"launch_available_bytes": 8 << 30, "host_reserve_bytes": 1 << 30}

    def measure(scope):
        assert scope.command_deadline == 285
        scope.launch(m.Popen, ["worker"])
        return {"result": "private"}

    def wait(process, *, timeout):
        assert timeout == 15
        return 0

    def stage(report):
        assert report["result"] == "private"
        m.now = 285
        return "private serialized report"

    m.hooks["trusted_wait"] = wait
    with pytest.raises(resources.ResourcePolicyViolation, match="shared terminal deadline expired"):
        supervise_ckks_control(measure, quote, stage_report=stage, deadline=285)
    assert m.scope.terminal_deadline == 285
    assert m.scope._scopefull.launches.records["wait"].action_ack
    assert not m.scope.finished
    assert "pllm.ckks_failure_custody.v1" not in capsys.readouterr().err


@pytest.mark.parametrize("fault", [
    "ok", "stall", "role_status_wait", "launch_cutoff", "short_window", "sigchld",
    "cached_zero", "lost_status", "lost_reap", "missing_birth", "wrong_pid",
    "bad_status", "wrong_reap", "changed_exit", "nonzero", "terminal_veto",
    "status_cutoff", "reap_cutoff", "reap_cutoff_echild",
])
def test_q54_exact_exit_and_reserved_retirement(machine, monkeypatch, fault):
    from examples.benchmarks import openfhe_refresh_roles as roles
    from examples.benchmarks.openfhe_ckks_continuation import supervise_ckks_control

    m = machine
    m.now = 60 if fault == "short_window" else 59
    scope = m.scope
    entry = scope._scopefull
    monkeypatch.setattr(resources, "ExecutionResourceScope", lambda policy: scope)
    monkeypatch.setattr(resources.signal, "getsignal", lambda sig: (
        signal.SIG_IGN if fault == "sigchld" else signal.SIG_DFL))
    native, published = [], []

    def forbidden(*args, **kwargs):
        pytest.fail("direct child must never use a second/Popen reaper")

    monkeypatch.setattr(resources, "_TRUSTED_POPEN_WAIT", forbidden)
    monkeypatch.setattr(resources, "_TRUSTED_POPEN_POLL", forbidden)

    def signal_child(process, sig):
        native.append(("signal", sig))
        process.row().zombie = True

    # Mock TERM/KILL leaves a waitable zombie; only native waitpid reaps it.
    monkeypatch.setattr(scope.process_factory, "send_signal", signal_child)

    def waitid(kind, pid, options):
        assert kind == 1 and options == 14 and pid == 200
        assert m.now < 60
        native.append(("observe", pid))
        if fault == "lost_status":
            raise ChildProcessError("ECHILD")
        if fault in {"stall", "role_status_wait"}:
            return None
        if fault == "status_cutoff":
            m.now = 60
        return NS(si_pid=pid + (fault == "wrong_pid"), si_code=1,
                  si_status=None if fault == "bad_status" else 7 if fault == "nonzero" else 0)

    def waitpid(pid, options):
        assert options == 2 and pid == 200
        native.append(("reap", m.now))
        if fault in {"lost_reap", "reap_cutoff_echild"}:
            entry.launches.process.returncode = 0  # Even a cached zero is not evidence.
            raise ChildProcessError("ECHILD")
        if fault == "lost_status":
            raise ChildProcessError("ECHILD")
        if fault == "wrong_reap":
            return 0, 0
        m.processes[pid].exists = False
        return pid, (7 if fault == "nonzero" else 8 if fault == "changed_exit" else 0)

    for name, value in dict(waitid=waitid, waitpid=waitpid, WNOWAIT=8, WEXITED=4, WNOHANG=2,
                            P_PID=1, CLD_EXITED=1, CLD_KILLED=2, CLD_DUMPED=3,
                            waitstatus_to_exitcode=lambda status: status).items():
        setattr(resources.os, name, value)

    def launch_setup(child):
        child.stdin = child.stdout = child.stderr = None
        child._waitpid_lock = resources.threading.Lock()
        child.poll = child.wait = forbidden

    m.hooks["popen_registered"] = launch_setup

    if fault in {"reap_cutoff", "reap_cutoff_echild"}:
        reap_child = resources._LaunchEpisode._reap_child

        def cross_cutoff(owner, pid, *args, **kwargs):
            record = owner.records["wait"]
            assert m.now == 59 and record.started and not record.action_ack
            assert m.processes[pid].zombie and m.processes[pid].exists
            m.now = 60
            assert scope.remaining(scope.command_deadline) == 30
            return reap_child(owner, pid, *args, **kwargs)

        monkeypatch.setattr(resources._LaunchEpisode, "_reap_child", cross_cutoff)

    def measure(resources_scope):
        cutoff = resources_scope.child_work_deadline(90)
        assert cutoff == 60 and resources_scope.command_deadline == 90
        if fault == "launch_cutoff":
            m.hooks[100] = lambda: setattr(m, "now", cutoff)
        child = resources_scope.launch(m.Popen, ["mock"], exact_exit_deadline=cutoff)
        owner = entry.launches
        assert entry.members.launch_owner is owner
        if fault == "missing_birth":
            owner.birth = None
        if fault == "cached_zero":
            child.returncode = 0
        if fault in {"reap_cutoff", "reap_cutoff_echild", "status_cutoff"}:
            m.processes[child.pid].zombie = True

        if fault in {"stall", "role_status_wait"}:
            registered = {}
            result_read = False

            def readv(fd, bufs):
                nonlocal result_read
                if result_read:
                    return 0
                result_read = True
                return roles._Q54_RESULT_BYTES  # Pre-zeroed finite payload.

            def poll(timeout):
                assert 0 <= timeout <= (cutoff - m.now) * 1000
                if fault == "stall" or not registered:
                    m.now = cutoff
                    return []
                return list(registered.items())

            monkeypatch.setattr(roles, "os", NS(set_blocking=lambda fd, value: None,
                                               write=lambda fd, view: len(view), readv=readv))
            monkeypatch.setattr(roles.select, "poll", lambda: NS(
                register=registered.__setitem__, unregister=registered.pop, poll=poll))
            roles._q54_duplex(b"x", 3, 4, lambda: None, lambda: None, [("client", child)], resources_scope, cutoff)
            pytest.fail("stalled work returned a result")
        if resources_scope.acknowledge_child_exit(child, deadline=cutoff) != 0:
            raise RuntimeError("role exit failed")
        assert owner.records["wait"].action_ack
        return {"private_slots": b"private"}

    def run():
        staged = supervise_ckks_control(measure, {"launch_available_bytes": 8 << 30,
            "host_reserve_bytes": 1 << 30}, stage_report=lambda report: report["private_slots"], deadline=90)
        published.append(staged)

    if fault == "terminal_veto":
        m.hooks["join"] = lambda: setattr(m, "now", 90)
    if fault == "ok":
        run()
        assert published == [b"private"]
    elif fault == "reap_cutoff_echild":
        with pytest.raises(ChildProcessError, match="ECHILD"):
            run()
        assert published == []
    elif fault in {"status_cutoff", "reap_cutoff"}:
        with pytest.raises(resources.ResourcePolicyViolation, match="shared terminal deadline expired"):
            run()
        assert published == []
    else:
        with pytest.raises((RuntimeError, ChildProcessError)):
            run()
        assert published == []

    if fault in {"short_window", "sigchld", "launch_cutoff"}:
        assert entry.launches is None
    if fault in {"stall", "role_status_wait"}:
        assert native[-3:] == [("signal", signal.SIGTERM), ("signal", signal.SIGKILL), ("reap", 60)]
        assert ("monitor-join", 30) in m.events
        assert scope.monitor_exited and entry.launches.records["wait"].action_ack
    if fault in {"lost_status", "lost_reap", "wrong_reap", "changed_exit"}:
        assert native.count(("reap", 59)) == 1
        assert not entry.launches.records["wait"].action_ack
        assert entry.state == "QUARANTINED"
    if fault in {"status_cutoff", "reap_cutoff", "reap_cutoff_echild"}:
        signals = [("signal", signal.SIGTERM), ("signal", signal.SIGKILL)]
        expected = [("observe", 200)]
        if fault == "status_cutoff":
            expected += signals  # No wait record claimed; ordinary cleanup reaps.
        expected += [("reap", 60)]
        if fault == "reap_cutoff_echild":
            expected += signals  # No second reap after the ambiguous syscall.
        assert native == expected
        assert ("monitor-join", 30) in m.events and scope.monitor_exited
        assert entry.records["monitor_stop"].action_ack and entry.records["monitor_join"].action_ack
        reaped = fault != "reap_cutoff_echild"
        assert entry.launches.records["wait"].action_ack == reaped
        assert entry.records["retire"].action_ack == reaped
        assert m.processes[200].exists != reaped
        assert entry.state == ("RELEASED" if reaped else "QUARANTINED")
    if fault in {"cached_zero", "missing_birth"}:
        assert not any(action in {"observe", "reap"} for action, _ in native)
    assert not any(event[0] == "wait" for event in m.events if isinstance(event, tuple))


@pytest.mark.parametrize("fault", [
    "nonzero", "missing_birth", "lost_reap", "missing_monitor_exit", "failed_monitor_exit", "overflow",
])
def test_ckks_exact_child_failure_custody_projection(machine, monkeypatch, capsys, fault):
    m = machine
    scope = m.scope
    entry = scope._scopefull
    original = RuntimeError("generated Q54 observed evaluator exit status +7")
    launch_errors = []
    reaps = []
    monkeypatch.setattr(resources, "ExecutionResourceScope", lambda policy: scope)
    monkeypatch.setattr(resources.signal, "getsignal", lambda sig: signal.SIG_DFL)

    def forbidden(*args, **kwargs):
        pytest.fail("exact child custody must not use group actions or a Popen reaper")

    monkeypatch.setattr(resources, "_TRUSTED_POPEN_WAIT", forbidden)
    monkeypatch.setattr(resources, "_TRUSTED_POPEN_POLL", forbidden)

    def install_child(child):
        child.stdin = child.stdout = child.stderr = None
        child._waitpid_lock = resources.threading.Lock()
        child.poll = child.wait = forbidden

    def signal_child(process, sig):
        m.events.append(("signal", process.pid, sig))
        process.row().zombie = True

    def waitid(kind, pid, options):
        assert (kind, pid, options) == (1, 200, 14)
        m.events.append(("waitid", pid))
        return NS(si_pid=pid, si_code=1, si_status=7)

    def waitpid(pid, options):
        assert options == 2 and pid not in reaps
        reaps.append(pid)
        if pid == 201 and fault == "lost_reap":
            entry.launches.process.returncode = 0  # Cached status cannot prove retirement.
            raise ChildProcessError("private reap error")
        m.processes[pid].exists = False
        return pid, 7 if pid == 200 else -signal.SIGTERM

    m.hooks["popen_registered"] = install_child
    monkeypatch.setattr(scope.process_factory, "send_signal", signal_child)
    for name, value in dict(waitid=waitid, waitpid=waitpid, killpg=forbidden,
                            WNOWAIT=8, WEXITED=4, WNOHANG=2, P_PID=1, CLD_EXITED=1,
                            waitstatus_to_exitcode=lambda status: status).items():
        setattr(resources.os, name, value)

    if fault == "missing_birth":
        identity = scope._identity

        def missing_identity(pid):
            if pid == 201:
                raise OSError("private birth lookup error")
            return identity(pid)

        monkeypatch.setattr(scope, "_identity", missing_identity)

    project = resources._ControlledEntry._failure_custody

    def projection(owner, *, cleanup_returned):
        before = m.events[:], reaps[:], owner.state
        with monkeypatch.context() as patch:
            patch.setattr(scope, "process_factory", forbidden)
            result = project(owner, cleanup_returned=cleanup_returned)
            assert result == project(owner, cleanup_returned=cleanup_returned)
        assert (m.events, reaps, owner.state) == before
        return result

    monkeypatch.setattr(resources._ControlledEntry, "_failure_custody", projection)

    def measure(scope):
        if fault == "missing_monitor_exit":
            scope.thread.join = lambda timeout: setattr(scope.thread, "alive", False)
        cutoff = scope.child_work_deadline(90)
        evaluator = scope.launch(m.Popen, ["private-evaluator"], exact_exit_deadline=cutoff)
        assert scope.acknowledge_child_exit(evaluator, deadline=cutoff) == 7
        for _ in range(5 if fault == "overflow" else 1):
            try:
                scope.launch(m.Popen, ["private-client"], exact_exit_deadline=cutoff)
            except resources.ResourcePolicyViolation as error:
                launch_errors.append(error)
                raise
        if fault == "failed_monitor_exit":
            entry.attempt(entry.records["monitor_exit"])
        raise original

    with pytest.raises(RuntimeError) as raised:
        _supervise_group(measure, deadline=90, stage_report=lambda report: pytest.fail("staged failure"))
    assert raised.value is (launch_errors[0] if fault == "missing_birth" else original)
    assert not entry.records["result"].started and not entry.records["finish"].started
    expected_pids = list(range(205, 200, -1)) if fault == "overflow" else [201, 200]
    peers = [pid for pid in expected_pids if pid != 200 and fault != "missing_birth"]
    assert reaps == [200, *peers]
    signals = [event[1:] for event in m.events if isinstance(event, tuple) and event[0] == "signal"]
    assert signals == [(pid, sig) for pid in peers for sig in (signal.SIGTERM, signal.SIGKILL)]
    assert m.processes[999].exists and ("children", 999) not in m.events
    captured = capsys.readouterr()
    assert not captured.out and "private" not in captured.err and len(captured.err) <= 4096
    line, = captured.err.splitlines()
    prefix, payload = line.split(" ", 1)
    assert prefix == "pllm.ckks_failure_custody.v1"
    report = json.loads(payload)
    unresolved = fault in {"missing_birth", "lost_reap"}
    assert report["state"] == ("QUARANTINED" if unresolved else "RELEASED")
    assert report["cleanup_returned"]
    assert (m.registry_domain["_CONTROLLED_ENTRY"] is entry) is unresolved
    evidence = report["evidence"]
    assert evidence["unknown"] is (fault != "nonzero")
    assert evidence["launch_overflow"] is (fault == "overflow")
    assert evidence["cleanup"]["retire"]["ack"] is not unresolved
    assert [launch["pid"] for launch in evidence["launches"]] == expected_pids
    ack = {"started": True, "ack": True, "error": False}
    assert evidence["monitor"] == {"start_attempted": True, "joined": True,
                                   "exited": fault != "missing_monitor_exit"}
    assert evidence["cleanup"]["monitor_exit"] == {
        "missing_monitor_exit": {"started": False, "ack": False, "error": False},
        "failed_monitor_exit": {"started": True, "ack": False, "error": True},
    }.get(fault, ack)
    if fault == "failed_monitor_exit":
        assert evidence["cleanup"]["monitor_join"] == ack
    for launch in evidence["launches"]:
        pid = launch["pid"]
        missing_birth = pid == 201 and fault == "missing_birth"
        assert not launch.keys() & {"pgid", "group_absent", "group_kill"}
        assert launch["birth"] == (None if missing_birth else [pid, float(pid)])
        assert launch["adopt"] == ({"started": True, "ack": False, "error": True} if missing_birth else ack)
        wait_failed = pid == 201 and unresolved
        assert launch["wait_status"] == (None if wait_failed else 7 if pid == 200 else -signal.SIGTERM)
        assert launch["wait"] == ({"started": True, "ack": False, "error": True} if wait_failed else ack)
        assert launch["stdio_complete"]
        assert launch["cleanup"]["discovery_before"] == launch["cleanup"]["drain"] == ack
        assert launch["cleanup"]["term"] == launch["cleanup"]["kill"] == (
            {"started": True, "ack": False, "error": True} if missing_birth else ack)


@pytest.mark.parametrize("fault, state", [
    ("nonzero", "RELEASED"), ("lost_anchor", "QUARANTINED"), ("lost_reap", "QUARANTINED"),
    ("group_permission", "QUARANTINED"), ("missing_birth", "QUARANTINED"),
    ("missing_exit", "RELEASED"), ("failed_monitor_exit", "RELEASED"), ("live_after_join", "QUARANTINED"),
    ("interrupted", "UNKNOWN"), ("overflow", "RELEASED"),
    ("projection", "UNKNOWN"), ("sink", None),
])
def test_ckks_isolated_failure_custody_projection(machine, monkeypatch, capsys, fault, state):
    m = machine
    entry = m.scope._scopefull
    original = subprocess.CalledProcessError(7, ["private-argv"], output="private-payload")
    monkeypatch.setattr(resources, "ExecutionResourceScope", lambda policy: m.scope)
    actions = []
    fail = resources._ControlledEntry.fail
    project = resources._ControlledEntry._failure_custody
    failed, projected = [], []

    def fail_once(owner, exc):
        assert exc is original
        failed.append(exc)
        return fail(owner, exc)

    def projection(owner, *, cleanup_returned):
        assert failed == [original]
        before = m.events[:], actions[:], owner.state
        evidence = project(owner, cleanup_returned=cleanup_returned)
        assert evidence == project(owner, cleanup_returned=cleanup_returned)
        assert (m.events, actions, owner.state) == before
        projected.append(evidence)
        if fault == "projection":
            raise KeyboardInterrupt("private projection failure")
        return evidence

    monkeypatch.setattr(resources._ControlledEntry, "fail", fail_once)
    monkeypatch.setattr(resources._ControlledEntry, "_failure_custody", projection)
    writes = []
    if fault == "sink":
        def broken_write(line):
            writes.append(line)
            raise OSError("private sink error")

        monkeypatch.setattr(resources, "sys", NS(stderr=NS(write=broken_write)))

    def record_action(pid, name, error=None, value=None):
        actions.append((pid, name))
        if error is not None:
            raise error
        return value

    def launch(pid, *, last):
        owner = resources._LaunchEpisode(m.scope, None, None, ("private-path",), {}, None, None, True)
        owner.process = NS(pid=pid)
        owner.group_pid, owner.initialized = pid, True
        owner.birth = None if last and fault == "missing_birth" else (pid, float(pid))
        owner.pipe_states = ["ABSENT"] * 3
        errors = {"group_kill": ChildProcessError("private lost anchor"),
                  "wait": OSError("private lost reap"),
                  "group_absent": PermissionError("private group permission")}
        refused = set()
        if last:
            refused = {"lost_anchor": {"group_kill", "wait", "group_absent"},
                       "lost_reap": {"wait", "group_absent"},
                       "group_permission": {"group_absent"}}.get(fault, set())
        for name in ("create", "pipes", "group_kill", "wait", "group_absent"):
            owner.records[name].bind(record_action, pid, name, errors.get(name) if name in refused else None,
                                     (7 if last else 0) if name == "wait" else None)
        entry.run(owner.records["create"])
        if not last:
            for name in ("wait", "group_absent"):
                entry.run(owner.records[name])
        if last and fault == "interrupted":
            def interrupted_cleanup():
                raise KeyboardInterrupt("private interruption")
            owner.cleanup = interrupted_cleanup

    def measure(scope):
        if fault == "live_after_join":
            scope.thread.join = lambda timeout: None
        elif fault == "missing_exit":
            scope.thread.join = lambda timeout: setattr(scope.thread, "alive", False)
        count = 6 if fault == "overflow" else 2
        for index in range(count):
            launch(201 + index, last=index == count - 1)
        if fault == "failed_monitor_exit":
            entry.attempt(entry.records["monitor_exit"])
        raise original

    with pytest.raises(subprocess.CalledProcessError) as raised:
        _supervise_group(measure, stage_report=lambda report: pytest.fail("failure staged a report"))
    assert raised.value is original and failed == [original] and len(projected) == 1
    assert raised.value.__context__ is None
    assert len(actions) == len(set(actions))
    assert not entry.records["result"].started and not entry.records["finish"].started
    assert not m.reports and not m.commits
    captured = capsys.readouterr()
    assert not captured.out
    if fault == "sink":
        assert len(writes) == 1 and not captured.err
        return
    assert "private" not in captured.err and len(captured.err) <= 4096
    line, = captured.err.splitlines()
    assert line.startswith("pllm.ckks_failure_custody.v1 ")
    report = json.loads(line.split(" ", 1)[1])
    assert report["state"] == state
    assert report["cleanup_returned"] is (fault != "interrupted")
    evidence = report["evidence"]
    if fault == "projection":
        assert evidence is None and entry.state == "RELEASED"
        return
    assert evidence["controller_pid"] == 100
    assert evidence["launch_overflow"] is (fault == "overflow")
    assert evidence["unknown"] is (fault not in {"nonzero", "failed_monitor_exit"})
    launches = evidence["launches"]
    assert [launch["pgid"] for launch in launches] == (
        [206, 205, 204, 203, 202] if fault == "overflow" else [202, 201])
    latest = launches[0]
    assert latest["birth"] == (None if fault == "missing_birth" else [latest["pgid"], float(latest["pgid"])])
    wait_failed = fault in {"lost_anchor", "lost_reap", "interrupted"}
    assert latest["wait_status"] == (None if wait_failed else 7)
    assert latest["wait"]["ack"] is not wait_failed
    assert latest["group_absent"]["ack"] is (not wait_failed and fault != "group_permission")
    assert latest["wait"]["error"] is (fault in {"lost_anchor", "lost_reap"})
    assert latest["group_absent"]["error"] is (fault in {"lost_anchor", "lost_reap", "group_permission"})
    assert evidence["monitor"] == {"start_attempted": True, "joined": fault != "live_after_join",
                                   "exited": fault not in {"live_after_join", "missing_exit"}}
    if fault in {"live_after_join", "missing_exit"}:
        assert evidence["cleanup"]["monitor_join"] == {"started": True, "ack": True, "error": True}
    if fault == "failed_monitor_exit":
        assert evidence["cleanup"]["monitor_exit"] == {"started": True, "ack": False, "error": True}
    if fault == "nonzero":
        assert evidence["history_complete"] and not evidence["incomplete"]
        assert all(phase == {"started": True, "ack": True, "error": False}
                   for phase in evidence["cleanup"].values())
    if fault == "interrupted":
        assert evidence["cleanup"]["releaseprep"] == {"started": False, "ack": False, "error": False}
        assert m.registry_domain["_CONTROLLED_ENTRY"] is entry
    if state != "UNKNOWN":
        assert entry.state == state
        assert (m.registry_domain["_CONTROLLED_ENTRY"] is None) is (state == "RELEASED")


def test_retirement_wait_and_drain_consume_same_episode(machine):
    m = machine
    m.scope.start()
    child = m.scope.launch(m.Popen, ["worker"])
    owner = m.scope._scopefull.launches
    waits = []
    def wait(process, *, timeout):
        assert process is child and m.scope.thread.is_alive() and not m.scope.stop_intent
        waits.append(("wait", timeout))
        m.now += 5
        return 0
    def drain(*, timeout):
        waits.append(("drain", timeout))
        m.now += 5
        return b"drained stdout", b"drained stderr"
    m.hooks["trusted_wait"], child.communicate = wait, drain
    m.scope.retire()
    assert len(waits) == 2 and [name for name, _ in waits] == ["wait", "drain"]
    assert waits[1][1] == waits[0][1] - 5
    assert owner.records["wait"].action_ack and owner.records["wait"].raw_value == 0
    assert owner.records["drain"].action_ack
    assert owner.records["drain"].fulloutcome.value == (b"drained stdout", b"drained stderr")
    assert m.scope.terminal_deadline is None


@pytest.mark.parametrize("failure", [KeyboardInterrupt("wait cancellation"), SystemExit("wait exit")])
def test_actual_scheduled_monitor_target_catches_event_wait_baseexception(machine, failure):
    m = machine
    m.scope.start()
    calls = [0]
    def wait(*, timeout):
        calls[0] += 1
        if calls[0] == 2: raise failure
        return False
    m.scope.wake_event.wait = wait
    # Invoke the actual target retained by the fake scheduler, not a replacement
    # observe callback or a real thread. First tick samples, second tick fails.
    m.scope.thread.target()
    assert m.scope.monitor_exited and m.scope.sample_sequence >= 2
    assert m.scope.first_failure["error_class"] == type(failure).__name__
    assert m.scope.terminal_deadline is not None
    with pytest.raises(resources.ResourcePolicyViolation): m.scope.check()


def test_actual_monitor_target_expected_stop_publishes_exit(machine):
    m = machine
    m.scope.start()
    calls = [0]
    def wait(*, timeout):
        calls[0] += 1
        if calls[0] == 2: m.scope.stop_intent = True
        return False
    m.scope.wake_event.wait = wait
    m.scope.thread.target()
    assert calls[0] == 2 and m.scope.monitor_exited
    assert m.scope.first_failure is None


def test_silent_monitor_death_blocks_launch_before_factory(machine):
    m = machine
    m.scope.start()
    m.scope.thread.alive = False
    with pytest.raises(resources.ResourcePolicyViolation, match="unexpectedly"):
        m.scope.launch(lambda *a, **kw: pytest.fail("launched after monitor death"), ["worker"])
    assert m.scope.first_failure is not None


@pytest.mark.parametrize("original", [KeyboardInterrupt("controller cancelled"), SystemExit(17)])
def test_controller_cancellation_identity_survives_cleanup_failure(machine, monkeypatch, original):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    cleanup_failure = RuntimeError("independent cleanup failure")
    retire_calls = []
    def execute(*a, **kw):
        def retire(**kwargs):
            retire_calls.append(kwargs)
            raise cleanup_failure
        # The entry's real cleanup wrapper retains its finally-owner traversal.
        monkeypatch.setattr(m.scope, "_retire", retire)
        raise original
    monkeypatch.setattr(runner, "_execute", execute)
    with pytest.raises(type(original)) as raised:
        runner.benchmark_suite(suite)
    assert raised.value is original
    entry = m.scope._scopefull
    assert retire_calls == [{"_check": False}] and entry.primaryraw is original
    assert entry.records["retire"].raw_error is cleanup_failure
    assert entry.records["retire"].fulloutcome.error is cleanup_failure
    assert m.scope.state != "DECIDED"
    assert m.commits == []


@pytest.mark.parametrize("where", ["final_sample", "join"])
def test_late_monitor_or_shutdown_failure_prevents_successful_completion(machine, monkeypatch, where):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    monkeypatch.setattr(runner, "_execute", lambda *a, **kw:
        {"status": "failed", "failure_code": "worker_failed"})
    original = RuntimeError("late " + where)
    def fail_after_publication():
        if m.commits:
            m.scope._fail(original)
    m.hooks[where] = fail_after_publication
    handoffs = []
    handoff = m.scope._success_handoff
    def success_handoff():
        handoffs.append("handoff")
        return handoff()
    monkeypatch.setattr(m.scope, "_success_handoff", success_handoff)
    with pytest.raises(RuntimeError, match="incomplete"):
        runner.benchmark_suite(suite, output="mock-output.json")
    assert m.reports[-1]["complete"]  # Complete candidate may remain, NOT accepted evidence.
    assert len(m.commits) == 1 and m.scope.state != "DECIDED" and not handoffs
    entry = m.scope._scopefull
    assert entry.primaryraw is original
    assert any(record.raw_error is original and record.fulloutcome is not None
               and record.fulloutcome.error is original for record in entry.records_iter())
    assert entry.records["refusal"].raw_error is m.scope.correction_refusal
    assert entry.records["refusal"].fulloutcome.error is m.scope.correction_refusal
    assert not any(isinstance(event, tuple) and event[0] == "unlink" for event in m.events)
    assert m.scope.publication.file_state == "PUBLISHED"


def test_public_progress_incomplete_and_monitor_publication_render_precede_final_decision(machine, monkeypatch):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    monkeypatch.setattr(runner, "_execute", lambda *a, **kw:
        {"status": "failed", "failure_code": "worker_failed"})
    public = []
    def progress(scope, path, document, **kw):
        if kw.get("failure"):
            raise scope.correction_refusal
        assert not document["complete"]
        public.append(deepcopy(document))
    monkeypatch.setattr(runner, "_policy_checkpoint", progress)
    def commit(source, destination):
        assert m.scope.state == "TERMINATING" and not m.scope.finished
        assert m.scope.thread.is_alive() and not m.scope.stop_intent
        m.events.append("monitor-active-publication")
        m.commits.append((source, str(destination)))
    monkeypatch.setattr(runner.os, "replace", commit)
    def render(result, remaining):
        assert result.to_dict()["complete"]
        assert m.scope.thread.is_alive() and not m.scope.stop_intent
        remaining()
        m.events.append("render-flush")
    def final_sample():
        assert m.scope.thread.is_alive() and not m.scope.stop_intent
        m.events.append("fresh-final-observation")
    m.hooks["final_sample"] = final_sample
    check = m.scope.check
    def sticky_check():
        result = check()
        if m.scope.monitor_exited:
            m.events.append("post-shutdown-sticky-check")
        return result
    monkeypatch.setattr(m.scope, "check", sticky_check)
    handoff = m.scope._success_handoff
    def success_handoff():
        assert m.scope.state == "DECIDED" and m.scope.finished
        result = handoff()
        m.events.append("success-handoff")
        return result
    monkeypatch.setattr(m.scope, "_success_handoff", success_handoff)
    result = runner.benchmark_suite(suite, output="mock-output.json", _publication=render)
    assert result.to_dict()["complete"] and public
    assert m.commits == [("private-stage", "mock-output.json")]
    published = m.events.index("monitor-active-publication")
    rendered = m.events.index("render-flush")
    final = max(i for i, event in enumerate(m.events) if event == "fresh-final-observation")
    joined = next(i for i, event in enumerate(m.events)
                  if isinstance(event, tuple) and event[0] == "monitor-join")
    sticky = m.events.index("post-shutdown-sticky-check")
    assert published < rendered < final < joined < sticky < m.events.index("success-handoff")


def test_final_rename_failure_propagates_without_retry_or_incomplete_rewrite(machine, monkeypatch):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    monkeypatch.setattr(runner, "_execute", lambda *a, **kw:
        {"status": "failed", "failure_code": "worker_failed"})
    original = OSError("atomic commit refused")
    calls = []
    inspections = []
    def exists(path):
        inspections.append((str(path), len(calls)))
        return False
    monkeypatch.setattr(runner.Path, "exists", exists)
    def commit(*args):
        calls.append(args)
        raise original
    monkeypatch.setattr(runner.os, "replace", commit)
    handoffs = []
    handoff = m.scope._success_handoff
    def success_handoff():
        handoffs.append("handoff")
        return handoff()
    monkeypatch.setattr(m.scope, "_success_handoff", success_handoff)
    with pytest.raises((RuntimeError, OSError)) as raised:
        runner.benchmark_suite(suite, output="mock-output.json")
    entry = m.scope._scopefull
    assert entry.primaryraw is original and len(calls) == 1
    assert raised.value is original or raised.value.__cause__ is original
    assert any(record.raw_error is original and record.fulloutcome is not None
               and record.fulloutcome.error is original for record in entry.records_iter())
    assert entry.records["refusal"].raw_error is m.scope.correction_refusal
    assert entry.records["refusal"].fulloutcome.error is m.scope.correction_refusal
    assert m.scope.state != "DECIDED" and not handoffs and m.reports[-1]["complete"]
    stage = m.scope.publication
    assert stage.rename_unknown and not stage.physical_complete()
    assert stage.publish_record.raw_error is original and not stage.publish_record.action_ack
    assert inspections == [("mock-output.json", 0)]  # Initial check only; none after rename failure.
    unlink = stage.records["unlink"]
    assert unlink.started and unlink.action_ack
    assert unlink.retirement_state == "RETURNED"
    assert unlink.raw_error is None and unlink.capture_error is None
    assert unlink.fulloutcome is not None and unlink.fulloutcome.error is None
    assert stage.file_state == "REMOVED"
    assert stage.path != str(stage.destination)
    assert [event for event in m.events if isinstance(event, tuple)
            and event[0] == "unlink"] == [("unlink", stage.path)]
    assert entry.writers is stage
    assert m.registry_domain["_CONTROLLED_ENTRY"] is entry
    assert entry.state == "QUARANTINED"


def test_complete_validation_precedes_staging_and_decision(machine, monkeypatch):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    monkeypatch.setattr(runner, "_execute", lambda *a, **kw:
        {"status": "failed", "failure_code": "worker_failed"})
    def validate(document):
        assert m.scope.state == "TERMINATING" and document["complete"]
        raise ValueError("prepared complete document invalid")
    monkeypatch.setattr(runner, "BenchmarkRun", validate)
    m.hooks["stage"] = lambda stage: pytest.fail("staging before validation")
    with pytest.raises(RuntimeError, match="incomplete"):
        runner.benchmark_suite(suite, output="mock-output.json")
    assert m.commits == [] and m.scope.state != "DECIDED"


@pytest.mark.parametrize("where", ["stage", "final_sample", "join"])
def test_one_terminal_budget_includes_stage_final_ack_and_join(machine, monkeypatch, where):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    monkeypatch.setattr(runner, "_execute", lambda *a, **kw:
        {"status": "failed", "failure_code": "worker_failed"})
    deadlines, initial_deadlines = [], []
    begin_terminal = m.scope.begin_terminal
    def terminal(*args, **kwargs):
        result = begin_terminal(*args, **kwargs)
        if not initial_deadlines:
            initial_deadlines.append(m.scope.terminal_deadline)
        return result
    monkeypatch.setattr(m.scope, "begin_terminal", terminal)
    def consume(*args):
        deadlines.append(m.scope.terminal_deadline)
        m.now += 31
        m.scope.last_observed = m.now  # simulated intervening periodic ticks
    m.hooks[where] = consume
    handoffs = []
    handoff = m.scope._success_handoff
    def success_handoff():
        handoffs.append("handoff")
        return handoff()
    monkeypatch.setattr(m.scope, "_success_handoff", success_handoff)
    with pytest.raises(RuntimeError):
        runner.benchmark_suite(suite, output="mock-output.json")
    assert initial_deadlines and deadlines
    assert all(deadline == initial_deadlines[0] for deadline in deadlines)
    assert m.scope.terminal_deadline == initial_deadlines[0]
    assert len(m.commits) == (1 if where == "join" else 0)
    if where == "join":
        assert m.reports[-1]["complete"] and m.scope.publication.file_state == "PUBLISHED"
        assert m.scope.publication.publish_record.action_ack
        assert not m.scope._scopefull.acceptance_complete()  # Candidate is not accepted evidence.
    else:
        assert not m.scope.publication.publish_record.started
    assert m.scope.state != "DECIDED" and not handoffs


def test_no_output_path_still_requires_new_monitor_ack_and_shutdown(machine, monkeypatch):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    monkeypatch.setattr(runner, "_execute", lambda *a, **kw:
        {"status": "failed", "failure_code": "worker_failed"})
    m.hooks["stage"] = lambda stage: pytest.fail("stage for no output")
    observations, shutdown = [], []
    final_observation = m.scope._final_observation
    def observe_final():
        before = (m.scope.final_request, m.scope.sample_sequence)
        assert m.scope.thread.is_alive() and not m.scope.stop_intent
        result = final_observation()
        assert m.scope.thread.is_alive() and not m.scope.stop_intent
        observations.append((*before, m.scope.final_request, m.scope.sample_sequence))
        return result
    monkeypatch.setattr(m.scope, "_final_observation", observe_final)
    m.hooks["join"] = lambda: shutdown.append(
        (m.scope.final_request, m.scope.final_ack, m.scope.sample_sequence))
    before = m.scope.sample_sequence
    result = runner.benchmark_suite(suite)
    assert result.to_dict()["complete"] and m.scope.sample_sequence > before
    assert m.scope.final_request == m.scope.final_ack == 3
    assert [(before, after) for before, _, after, _ in observations] == [(1, 2), (2, 3)]
    assert all(after > before for _, before, _, after in observations)
    assert observations[1][3] > observations[0][3]
    assert shutdown == [(3, 3, observations[1][3])]
    assert m.scope.monitor_exited and m.scope.state == "DECIDED" and m.commits == []


def test_final_ack_cannot_reuse_old_sample_or_call_foreground_observe(machine):
    m = machine
    m.scope.start()
    before = m.scope.sample_sequence
    m.scope.wake_event.set = lambda: None  # monitor is stuck; no acknowledgement
    m.scope.observe = lambda **kw: pytest.fail("foreground telemetry during finish")
    def wait(*, timeout):
        m.now += 31
        return False
    m.scope.ack_event.wait = wait
    with pytest.raises(resources.ResourcePolicyViolation): m.scope.finish()
    assert m.scope.sample_sequence == before and m.scope.final_ack == 0
    assert m.scope.state != "DECIDED"


def test_stuck_monitor_join_is_local_uncertainty_without_ownership_lock(machine):
    m = machine
    m.scope.start()
    m.scope.thread.join = lambda timeout: None
    with pytest.raises(resources.ResourcePolicyViolation, match="shutdown"):
        m.scope.finish()
    assert m.scope.local_error is not None and m.scope.state != "DECIDED"
    assert m.scope.diagnostics()["cleanup_errors"]


@pytest.mark.parametrize("scenario", ["queued_before_acquire", "acquired_over_budget"])
def test_hung_private_stage_late_completion_cannot_publish(machine, scenario):
    m = machine
    m.scope.start()
    m.scope.begin_terminal()
    deadline = m.scope.terminal_deadline
    if scenario == "queued_before_acquire":
        m.hooks["defer_writer"] = True
    else:
        def write(stream, value):
            assert m.scope.terminal_deadline == deadline
            m.now = deadline + 1
        m.hooks["stream_write"] = write
    stage = m.RealStage("mock-output.json", {"complete": True}, m.scope)
    with pytest.raises(resources.ResourcePolicyViolation) as raised:
        stage.prepare(m.scope, deadline)
    entry = m.scope._scopefull
    assert stage.revoked and not stage.eligible and entry.writers is stage
    assert m.registry_domain["_CONTROLLED_ENTRY"] is entry
    assert stage.deadline == m.scope.terminal_deadline == deadline
    assert not stage.physical_complete() and not stage.joined
    assert not stage.records["join"].action_ack
    assert stage.prepare_record.raw_error is stage.prepare_record.fulloutcome.error is raised.value
    if scenario == "queued_before_acquire":
        assert raised.value.args == ("private report staging uncertain",)
        assert m.queued_writers == [stage.thread] and stage.thread.is_alive()
        assert m.now == deadline and not stage.ready.is_set()
        # Run the queued REAL target exactly once, in its still-installed domain.
        stage.thread.run()
        assert stage.exited and stage.ready.is_set() and not stage.thread.is_alive()
        assert not stage.create_attempted and stage.path is None and stage.file_state == "UNACQUIRED"
        assert not stage.records["mkdir"].started and not stage.records["create"].started
    else:
        assert raised.value.args == ("resource operation/shared terminal deadline expired",)
        assert stage.exited and stage.ready.is_set() and stage.stream is not None
        assert stage.acquisition == (123, "private-stage") and stage.file_state == "PRIVATE"
        assert stage.records["fdwrap"].raw_value is stage.stream and stage.fd_transfer_ack
        assert stage.records["write"].action_ack and not stage.stream.closed
        for name in ("flush", "fsync", "streamclose"):
            record = stage.records[name]
            assert record.started and not record.action_ack
            assert isinstance(record.raw_error, resources.ResourcePolicyViolation)
            assert record.raw_error.args == ("resource operation/shared terminal deadline expired",)
            assert record.fulloutcome.error is record.raw_error
    assert not stage.physical_complete() and not stage.records["join"].action_ack
    assert m.commits == [] and not stage.publish_record.started
    assert not any(isinstance(event, tuple) and event[0] in ("unlink", "raw-close") for event in m.events)


@pytest.mark.parametrize("changes", [
    {"unknown": 1}, {"scope": "target_only"}, {"snapshot_window": "after_shutdown"},
    {"limitations": "no limitations"}, {"sampled_peak_aggregate_rss_bytes": True},
    {"sampled_peak_aggregate_rss_bytes": -1}, {"maximum_swap_used_growth_bytes": False},
    {"maximum_swapout_growth_bytes": 1.5}, {"minimum_available_bytes": True},
    {"cleanup_errors": ("error",)}, {"cleanup_errors": ["x"] * 9},
    {"cleanup_errors": [1]}, {"cleanup_errors": ["x" * 339]},
    {"first_failure": {"error_class": "Error", "message": "x", "unknown": 1}},
    {"first_failure": {"error_class": True, "message": "x"}},
    {"first_failure": {"error_class": "x" * 81, "message": "x"}},
    {"first_failure": {"error_class": "Error", "message": 1}},
    {"first_failure": {"error_class": "Error", "message": "x" * 513}},
    {"last_observation": {}}, {"last_observation": observation(abi="wrong")},
    {"last_observation": dict(observation(), unknown="unbounded extra metadata")},
    {"policy": policy(aggregate_rss_bytes=10 * GiB).to_spec()},
    {"policy": dict(policy().to_spec(), allowed_swap_growth_bytes=False)},
])
def test_strict_resource_diagnostic_schema_rejects_malformed_values(machine, changes):
    m = machine
    m.scope.start()
    metadata = m.scope.diagnostics() | changes
    with pytest.raises(ValueError):
        runner._validate_policy_diagnostics(metadata, Sampling(resource_policy=policy()), complete=False)


def test_diagnostic_schema_requires_every_field_and_complete_observation(machine):
    m = machine
    m.scope.start()
    metadata = m.scope.diagnostics()
    sampling = Sampling(resource_policy=policy())
    for key in metadata:
        shortened = dict(metadata)
        del shortened[key]
        with pytest.raises(ValueError):
            runner._validate_policy_diagnostics(shortened, sampling, complete=False)
    runner._validate_policy_diagnostics(metadata, sampling, complete=True)
    for changes in ({"last_observation": None}, {"minimum_available_bytes": None},
            {"cleanup_errors": ["uncertain"]},
            {"first_failure": {"error_class": "Error", "message": "failed"}}):
        with pytest.raises(ValueError):
            runner._validate_policy_diagnostics(metadata | changes, sampling, complete=True)
    incomplete = metadata | {"last_observation": None, "minimum_available_bytes": None}
    runner._validate_policy_diagnostics(incomplete, sampling, complete=False)


def test_resource_diagnostic_failure_mapping_is_copied_by_value(machine):
    m = machine
    m.scope.start()
    m.scope._fail(RuntimeError("first failure"))
    metadata = m.scope.diagnostics()
    metadata["first_failure"]["message"] = "caller mutation"
    metadata["policy"]["aggregate_rss_bytes"] = 1
    metadata["cleanup_errors"].append("caller mutation")
    again = m.scope.diagnostics()
    assert again["first_failure"]["message"] == "first failure"
    assert again["policy"] == policy().to_spec() and again["cleanup_errors"] == []


@pytest.mark.parametrize("final_available_gib", [20, 15], ids=["accepted", "below-ongoing-floor"])
def test_snapshot_label_does_not_claim_final_observation_extrema(machine, final_available_gib):
    m = machine
    m.scope.start()
    before = m.scope.diagnostics()
    m.row = available(final_available_gib * GiB)
    if final_available_gib < policy().ongoing_available_bytes // GiB:
        with pytest.raises(resources.ResourcePolicyViolation, match="phase=ongoing"):
            m.scope.finish()
        assert m.scope.final_ack < m.scope.final_request
        assert m.scope.state != "DECIDED" and not m.scope.finished
    else:
        m.scope.finish()
        assert m.scope.final_ack == m.scope.final_request > 0
        assert m.scope.state == "DECIDED" and m.scope.finished
    after = m.scope.diagnostics()
    assert before["snapshot_window"] == after["snapshot_window"] == "before_final_observation"
    assert before["minimum_available_bytes"] == 28 * GiB
    assert after["minimum_available_bytes"] == 28 * GiB
    assert m.scope.readings.minimum_available == final_available_gib * GiB
    assert "Enforcement continues through publication and monitor retirement" in before["limitations"]
    assert "serialized extrema precede final observations, not shutdown" in before["limitations"]


@pytest.mark.parametrize(("machine", "capacity"), [({}, 256), ({"high_churn": True}, 1024)], indirect=["machine"])
def test_registry_capacity_blocks_owned_controller_launch_before_factory(machine, capacity):
    m = machine
    m.scope.start()
    child = m.scope.launch(m.Popen, ["worker"])
    existing = m.scope._scopefull.launches
    assert existing.process is child and existing.initialized
    assert existing.records["create"].action_ack
    # Keep each individual child list below the independent traversal limit.
    for index in range(capacity - 2):
        m.add(1000 + index, parent=child.pid if index < 254 else 1000 + index // 254)
    m.scope.observe()
    assert len(m.scope.members) + 1 == capacity
    calls, next_pid = [], m.next_pid
    def initializer(child):
        calls.append(child)
        pytest.fail("initializer beyond capacity")
    m.hooks["popen_init"] = initializer
    with pytest.raises(resources.ResourcePolicyViolation) as raised:
        m.scope.launch(m.Popen, ["worker"])
    assert isinstance(raised.value.__cause__, resources.ResourcePolicyViolation)
    assert raised.value.__cause__.args == ("owned registry capacity before launch",)
    assert calls == [] and m.next_pid == next_pid
    owner = m.scope._scopefull.launches
    assert owner is not existing and owner.previous is existing
    assert existing.process is child and existing.initialized
    assert existing.records["create"].action_ack
    assert owner.process is None and not owner.initialized and owner.birth is None
    create = owner.records["create"]
    assert create.started and not create.action_ack
    assert create.raw_error is create.fulloutcome.error is raised.value.__cause__
    assert not owner.records["adapters"].started
    assert not owner.records["adopt"].started


def test_benchmark_run_validates_policy_diagnostic_schema_at_load_boundary(machine):
    m = machine
    m.scope.start()
    case = BenchmarkCase("one", BenchmarkTarget.runtime("python"))
    suite = BenchmarkSuite((case,), Sampling(processes=1, resource_policy=policy()))
    document = dict(schema="pllm.benchmark_run.v1", suite=suite.to_spec(), cohort="a" * 64,
        complete=False, results=[], resource_policy=m.scope.diagnostics())
    assert runner.BenchmarkRun(document).to_dict() == document
    document["resource_policy"]["snapshot_window"] = "after_shutdown"
    with pytest.raises(ValueError, match="scope/window"):
        runner.BenchmarkRun(document)


@pytest.mark.parametrize("original", [KeyboardInterrupt("inspection cancellation"), SystemExit(23)])
def test_inspection_preserves_original_cancellation_over_retirement_failure(machine, monkeypatch, original):
    m = machine
    m.scope.start()
    cleanup_failure = RuntimeError("inspection retirement failure")
    retire_calls = []
    def communicate(*a, **kw): raise original
    def retire(**kwargs):
        retire_calls.append(kwargs)
        raise cleanup_failure
    monkeypatch.setattr(m.scope, "communicate", communicate)
    monkeypatch.setattr(m.scope, "_retire", retire)
    with pytest.raises(type(original)) as raised:
        runner.inspect_build(_resources=m.scope)
    assert raised.value is original
    entry = m.scope._scopefull
    assert entry.primaryraw is original and retire_calls == [{"_check": False}]
    for phase, error in (("execution_body", original), ("execution_retire", cleanup_failure)):
        record = next(record for record in entry.records_iter() if record.phase == phase)
        assert record.raw_error is record.fulloutcome.error is error
    finalize = next(record for record in entry.records_iter() if record.phase == "execution_finalize")
    assert finalize.action_ack and finalize.fulloutcome.error is None
    refusal = entry.records["refusal"]
    assert refusal.raw_error is refusal.fulloutcome.error is m.scope.correction_refusal
    assert not entry.launches.records["wait"].action_ack and m.scope.state != "DECIDED"


@pytest.mark.parametrize("original", [KeyboardInterrupt("worker cancellation"), SystemExit(29)])
def test_worker_preserves_original_cancellation_over_cleanup_and_finalizer_failures(
        machine, monkeypatch, tmp_path, original):
    from pllm.runtime import client_process_usage

    m = machine
    m.scope.start()
    monkeypatch.setattr(client_process_usage, "client_popen_factory", lambda factory: factory)
    cleanup_failure = RuntimeError("worker retirement failure")
    finalizer_failure = RuntimeError("worker finalization failure")
    retire_calls, finalized = [], []
    def communicate(*a, **kw): raise original
    def retire(**kwargs):
        retire_calls.append(kwargs)
        raise cleanup_failure
    def finalize(payload, process):
        finalized.append((payload, process))
        raise finalizer_failure
    monkeypatch.setattr(m.scope, "communicate", communicate)
    monkeypatch.setattr(m.scope, "_retire", retire)
    monkeypatch.setattr(client_process_usage, "finalize_client_payload", finalize)
    case = BenchmarkCase("one", BenchmarkTarget.runtime("python"))
    with pytest.raises(type(original)) as raised:
        runner._execute(case, Sampling(processes=1, resource_policy=policy()), {},
            bytes(32), tmp_path, _resources=m.scope)
    assert raised.value is original
    entry = m.scope._scopefull
    assert entry.primaryraw is original and retire_calls == [{"_check": False}]
    assert finalized == [(None, entry.launches.process)]
    for phase, error in (("execution_body", original), ("execution_retire", cleanup_failure),
                         ("execution_finalize", finalizer_failure)):
        record = next(record for record in entry.records_iter() if record.phase == phase)
        assert record.raw_error is record.fulloutcome.error is error
    refusal = entry.records["refusal"]
    assert refusal.raw_error is refusal.fulloutcome.error is m.scope.correction_refusal
    assert not entry.launches.records["wait"].action_ack and m.scope.state != "DECIDED"


def test_policy_failure_with_resolved_cleanup_does_not_invent_cleanup_uncertainty(machine):
    m = machine
    m.scope.start()
    m.scope.launch(m.Popen, ["worker"])
    m.scope._fail(RuntimeError("first policy failure"))
    m.scope.abort(RuntimeError("later controller failure"))
    assert m.scope.first_failure["message"] == "first policy failure"
    assert m.scope.cleanup_errors == [] and not m.scope.roots and not m.scope.members
    assert m.scope.state == "TERMINATING" and m.scope.state != "DECIDED"


def test_fake_event_keyword_wait_set_flag_and_finite_clock_semantics(machine):
    m = machine
    event = m.scope.ack_event
    before = m.now
    assert event.wait(timeout=0.25) is False
    assert m.now == before + 0.25
    event.set()
    assert event.wait(timeout=30) is True and event.wait(1) is True
    assert m.now == before + 0.25
    event.clear()
    assert event.wait() is False
    assert event.wait(timeout=float("inf")) is False
    assert event.wait(timeout=float("nan")) is False
    assert event.wait(timeout=-1) is False
    assert m.now == before + 0.25


@pytest.fixture
def uncontrolled_machine(monkeypatch):
    """Real uncontrolled orchestration, inert external process/FS boundaries."""
    state = NS(reports=[], inspections=[], directories=[], checkpoint_error=None)
    state.suite = BenchmarkSuite((BenchmarkCase("one", BenchmarkTarget.runtime("python")),),
        Sampling(resource_policy=None, processes=1))
    build = {"attributes": {"fixture": True}, "digest": digest({"fixture": True})}
    def unexpected(*args, **kwargs): pytest.fail("unexpected uncontrolled external boundary")
    def inspect(build_ref):
        state.inspections.append(build_ref)
        return deepcopy(build)
    class Directory:
        def __init__(self, *, prefix):
            assert prefix == "pllm-benchmark-"
        def __enter__(self):
            state.directories.append("enter")
            return "mock-uncontrolled-directory"
        def __exit__(self, kind, error, traceback):
            state.directories.append(error)
            return False  # Inert teardown; this packet does NOT fault directory exit.
    def checkpoint(path, document):
        assert path is None and not document["complete"]
        state.reports.append(deepcopy(document))
        if len(state.reports) > 1 and state.checkpoint_error is not None:
            raise state.checkpoint_error
    monkeypatch.setattr(runner, "inspect_build", inspect)
    monkeypatch.setattr(runner, "_execute", unexpected)
    monkeypatch.setattr(runner, "_checkpoint", checkpoint)
    monkeypatch.setattr(runner.tempfile, "TemporaryDirectory", Directory)
    monkeypatch.setattr(runner.subprocess, "Popen", unexpected)
    monkeypatch.setattr(resources, "ExecutionResourceScope", unexpected)
    monkeypatch.setattr(host_swap, "host_snapshot", unexpected)
    monkeypatch.setattr(resources.threading, "Thread", unexpected)
    return state


@pytest.mark.parametrize("failure_type", [ValueError, MemoryError])
def test_uncontrolled_cancelled_row_failure_preserves_original_keyboardinterrupt(
        uncontrolled_machine, monkeypatch, failure_type):
    m = uncontrolled_machine
    original = KeyboardInterrupt("uncontrolled original worker interrupt")
    secondary = failure_type("cancelled row construction failed")
    m.checkpoint_error = RuntimeError("independent incomplete checkpoint fault")
    result_calls, workers = [], []
    def execute(*args, **kwargs):
        workers.append(args[0].name)
        raise original
    def result(*args, **kwargs):
        assert args[1] is m.suite
        assert args[-1] == {"status": "cancelled", "failure_code": "cancelled"}
        result_calls.append(args[-1])
        raise secondary
    monkeypatch.setattr(runner, "_execute", execute)
    monkeypatch.setattr(runner, "_result", result)
    with pytest.raises(KeyboardInterrupt) as raised:
        runner.benchmark_suite(m.suite, output=None)
    assert raised.value is original and workers == ["one"] and len(result_calls) == 1
    assert len(m.inspections) == 1 and m.directories == ["enter", original]
    assert len(m.reports) == 2 and all(not doc["complete"] and doc["results"] == [] for doc in m.reports)
    assert f"cancelled result recording failed: {failure_type.__name__}" in original.__notes__
    assert "incomplete checkpoint failed: RuntimeError" in original.__notes__


def test_uncontrolled_systemexit_skips_cancelled_row_construction(uncontrolled_machine, monkeypatch):
    m = uncontrolled_machine
    original = SystemExit("uncontrolled original worker exit")
    workers, result_calls = [], []
    def execute(*args, **kwargs):
        workers.append(args[0].name)
        raise original
    def result(*args, **kwargs):
        result_calls.append(args)
        pytest.fail("SystemExit must not construct a cancelled row")
    monkeypatch.setattr(runner, "_execute", execute)
    monkeypatch.setattr(runner, "_result", result)
    with pytest.raises(SystemExit) as raised:
        runner.benchmark_suite(m.suite, output=None)
    assert raised.value is original and workers == ["one"] and result_calls == []
    assert len(m.inspections) == 1 and m.directories == ["enter", original]
    assert len(m.reports) == 2 and all(not doc["complete"] and doc["results"] == [] for doc in m.reports)


@pytest.mark.parametrize("original", [KeyboardInterrupt("directory cancellation"), SystemExit(41)])
def test_controlled_directory_cancellation_skips_result_construction(machine, monkeypatch, original):
    m = machine
    suite = suite_fixture(m, monkeypatch)
    removed, result_calls = [], []
    monkeypatch.setattr(runner.tempfile, "mkdtemp", lambda **kwargs: "owned-cancelled-directory")
    monkeypatch.setattr(runner.shutil, "rmtree", lambda path: removed.append(path))
    def execute(*args, **kwargs): raise original
    def result(*args, **kwargs):
        result_calls.append(args)
        pytest.fail("controlled directory cancellation must skip result construction")
    monkeypatch.setattr(runner, "_execute", execute)
    monkeypatch.setattr(runner, "_result", result)
    with pytest.raises(type(original)) as raised:
        runner.benchmark_suite(suite)
    entry, directory = m.scope._scopefull, m.scope._scopefull.directories
    assert raised.value is entry.primaryraw is original and result_calls == []
    assert directory.records["body"].raw_error is directory.records["body"].fulloutcome.error is original
    cleanup = directory.records["cleanup"]
    assert cleanup.started and cleanup.action_ack and cleanup.fulloutcome.error is None
    assert removed == [directory.path] and directory.removed
    refusal = entry.records["refusal"]
    assert refusal.raw_error is refusal.fulloutcome.error is m.scope.correction_refusal
    assert not entry.acceptance_complete() and not m.scope.finished and m.scope.state != "DECIDED"
    assert m.commits == [] and all(not document["complete"] for document in m.reports)
