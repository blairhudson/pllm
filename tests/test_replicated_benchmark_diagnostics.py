"""Owned local benchmark windows; no native work or real process launches."""
import asyncio
import builtins
import json
import socket
import socketserver
import threading
import time
from types import SimpleNamespace as NS

import httpx
import pytest

from pllm.runtime import benchmark_replicated_diagnostics as diagnostics
from pllm.runtime.process_usage import UsagePopen
from pllm.runtime.replicated_protocol import ROLES
from pllm.runtime.servers import LocalTopology


def counts(**changes):
    return dict.fromkeys(diagnostics.COUNTERS, 0) | changes


@pytest.fixture
def local(monkeypatch):
    # Exact owner type, but no real child. All OS operations intercepted.
    monkeypatch.setattr(UsagePopen, "poll", lambda self: getattr(self, "test_exit", None))
    monkeypatch.setattr(UsagePopen, "__del__", lambda self: None)
    children = {role: object.__new__(UsagePopen) for role in ROLES}
    topology = NS(_privacy_mode="replicated_public", _started=True, _closed=False,
        _stopping=threading.Event(), _role_ids=ROLES, _processes=children,
        _role_urls={role: f"http://127.0.0.1:{19000 + i}" for i, role in enumerate(ROLES)},
        _role_credentials={role: f"private-launch-secret-{role}" for role in ROLES},
        _close_lock=threading.Lock(), _process_lock=threading.Lock(), _retirement_generation=3)
    topology._replicated_metric_children = {role: diagnostics._ChildBinding(
        children[role], topology._role_urls[role], topology._role_credentials[role], "http") for role in ROLES}
    runtime = NS(_lock=threading.Lock(), _active_run=None, _stopping=threading.Event(),
                 _topology=topology)
    state = NS(counts={role: counts() for role in ROLES}, requests=[], damage=None, wire="http-v1")

    state.read_metrics = diagnostics._read_metrics

    async def get(client, url, key):
        role = next(role for role in ROLES if url.startswith(topology._role_urls[role] + "/"))
        assert url == topology._role_urls[role] + "/v1/replicated/metrics"
        assert key == f"private-launch-secret-{role}"
        assert client.trust_env is False and client.follow_redirects is False
        assert not topology._close_lock.locked() and not topology._process_lock.locked()
        state.requests.append(role)
        value = {"schema": "pllm.replicated_worker_process_metrics.v1", "role": role,
                 "peer_transport": state.wire, "active_sessions": 0,
                 "barrier_diagnostics": state.counts[role],
                 "future_private_field": "private-payload-never-copy"}
        if state.damage is not None:
            state.damage(role, value)
        return value

    monkeypatch.setattr(diagnostics, "_read_metrics", get)
    return runtime, topology, state


def begin(runtime):
    window = diagnostics.register_local_window(runtime, "private-run-identifier", deadline=time.monotonic() + 10)
    capture = NS(run_id="private-run-identifier", window_retired=False)
    runtime._active_run = capture
    window.start(capture)
    return window, capture


def finish(window, capture):
    from pllm.runtime.response_execution import execute_run

    capture.window_retired = True
    execute_run(window.runtime, capture.run_id, None, 0, _retired=object())
    return window.collect()


def test_complete_window_zero_followers_and_disjoint_next_window(local):
    runtime, topology, state = local
    for expected in (4, 7):
        window, capture = begin(runtime)
        state.counts[ROLES[0]] = counts(outer_advances=expected,
            peer_waves=expected - 1, completed_peer_waves=expected - 1,
            local_controls=expected * 3, remote_controls=expected * 6)
        result = finish(window, capture)
        assert result["by_role"][ROLES[0]]["outer_advances"] == (4 if expected == 4 else 3)
        assert result["by_role"][ROLES[1]] == result["by_role"][ROLES[2]] == counts()
        public = json.dumps(result)
        for forbidden in ("private-", "127.0.0.1", "pid", "epoch", "request_id"):
            assert forbidden not in public
        reads = len(state.requests)
        assert window.collect() is None
        assert len(state.requests) == reads
        window.discard()
        runtime._active_run = None


@pytest.mark.parametrize("value", [None, {}, counts(outer_advances=True),
    counts(outer_advances=-1), counts(outer_advances=1 << 63),
    counts(completed_peer_waves=1), counts() | {"private_payload": 7}])
def test_malformed_counts_never_become_zero(value):
    assert diagnostics.barrier_delta(counts(), value) is None
    assert diagnostics.barrier_delta(value, counts()) is None


def test_reset_is_unknown():
    assert diagnostics.barrier_delta(counts(outer_advances=8), counts(outer_advances=7)) is None


@pytest.mark.parametrize("damage", ["role", "schema", "active", "bool_active", "counts", "death",
                                     "missing_transport", "changed_transport"])
def test_malformed_or_unretired_snapshot_is_unknown(local, damage):
    runtime, topology, state = local
    window, capture = begin(runtime)

    def corrupt(role, value):
        if damage == "role": value["role"] = "dealer"
        elif damage == "schema": value["schema"] = "foreign"
        elif damage == "active": value["active_sessions"] = 1
        elif damage == "bool_active": value["active_sessions"] = False
        elif damage == "counts": value.pop("barrier_diagnostics")
        elif damage == "death": topology._processes[role].test_exit = 0
        elif damage == "missing_transport": value.pop("peer_transport")
        elif damage == "changed_transport": value["peer_transport"] = diagnostics.TRANSPORT

    state.damage = corrupt
    assert finish(window, capture) is None


@pytest.mark.parametrize("damage", ["replacement", "key", "url", "missing_role", "close",
    "stop", "runtime_stop", "generation", "topology", "foreign_owner", "missing_launch"])
def test_same_live_launch_required_across_window(local, damage):
    runtime, topology, state = local
    window, capture = begin(runtime)
    role = ROLES[0]
    if damage == "replacement": topology._processes[role] = object.__new__(UsagePopen)
    elif damage == "key": topology._role_credentials[role] = "different-private-secret"
    elif damage == "url": topology._role_urls[role] = "http://127.0.0.1:19999"
    elif damage == "missing_role": topology._processes.pop(role)
    elif damage == "close": topology._closed = True
    elif damage == "stop": topology._stopping.set()
    elif damage == "runtime_stop": runtime._stopping.set()
    elif damage == "generation": topology._retirement_generation += 1
    elif damage == "topology": runtime._topology = NS()
    elif damage == "foreign_owner": topology._processes[role] = NS(poll=lambda: None)
    elif damage == "missing_launch": topology._replicated_metric_children.pop(role)
    reads = len(state.requests)
    assert finish(window, capture) is None
    assert len(state.requests) == reads


@pytest.mark.parametrize("lock_name", ["_close_lock", "_process_lock"])
def test_close_or_spawn_refusal_does_not_release_foreign_lock(local, lock_name):
    runtime, topology, state = local
    window, capture = begin(runtime)
    lock = getattr(topology, lock_name)
    lock.acquire()
    try:
        reads = len(state.requests)
        assert finish(window, capture) is None
        assert len(state.requests) == reads
        assert lock.locked()
    finally:
        lock.release()


def test_stop_during_read_invalidates_window(local):
    runtime, topology, state = local
    window, capture = begin(runtime)
    state.damage = lambda role, value: topology._stopping.set()
    assert finish(window, capture) is None


def test_registration_refusal_foreign_root_and_discard(local):
    runtime, topology, state = local
    window, capture = begin(runtime)
    assert diagnostics.register_local_window(runtime, "other", deadline=time.monotonic() + 10) is None
    foreign = NS(run_id=capture.run_id, window_retired=True)
    runtime._active_run = foreign
    assert finish(window, foreign) is None
    assert window.retired_capture is None
    window.discard()
    assert finish(window, capture) is None
    assert runtime._benchmark_barrier_window is None


def test_missing_before_or_http_failure_does_not_fabricate_delta(local):
    runtime, topology, state = local
    state.damage = lambda role, value: value.pop("barrier_diagnostics")
    window, capture = begin(runtime)
    state.damage = None
    assert finish(window, capture) is None
    window.discard()
    runtime._active_run = None

    def fail(role, value):
        raise httpx.ConnectError("private-network-detail")

    state.damage = fail
    window, capture = begin(runtime)
    assert finish(window, capture) is None


def test_spawn_binds_actual_launch_environment(monkeypatch, local):
    runtime, topology, state = local
    role = ROLES[0]
    process = topology._processes[role]
    topology._replicated_metric_children.clear()
    topology._supervised_role_group = False
    topology._log_dir = None
    topology._logs = {}
    topology._startup_breadcrumbs = {"spawned_roles": []}
    topology._environment = lambda _: {"PLLM_REPLICATED_API_KEY": topology._role_credentials[role],
                                       "PLLM_REPLICATED_PEER_TRANSPORT": "http"}
    launches = []

    def spawn(command, *, environment, **options):
        launches.append(environment.copy())
        return process

    monkeypatch.setattr("pllm.runtime.servers._spawn_role_process", spawn)
    assert LocalTopology._spawn(topology, role, ["python", "private-command"]) is process
    child = topology._replicated_metric_children[role]
    assert child.process is process
    assert child.key == launches[0]["PLLM_REPLICATED_API_KEY"]
    assert child.launch_transport == launches[0]["PLLM_REPLICATED_PEER_TRANSPORT"]
    assert child.key not in repr(child)


def test_launch_key_not_inferred_from_later_credential_map(monkeypatch, local):
    runtime, topology, state = local
    role = ROLES[0]
    topology._supervised_role_group = False
    topology._log_dir = None
    topology._logs = {}
    topology._startup_breadcrumbs = {"spawned_roles": []}
    topology._environment = lambda _: {"PLLM_REPLICATED_API_KEY": "actual-other-launch-secret",
                                       "PLLM_REPLICATED_PEER_TRANSPORT": "http"}
    monkeypatch.setattr("pllm.runtime.servers._spawn_role_process",
                        lambda *a, **kw: topology._processes[role])
    LocalTopology._spawn(topology, role, ["python"])
    assert topology._replicated_metric_children[role].key == "actual-other-launch-secret"
    window, capture = begin(runtime)
    assert window.before is None and finish(window, capture) is None
    assert not state.requests


def test_failed_launch_does_not_install_binding(monkeypatch, local):
    runtime, topology, state = local
    role = ROLES[0]
    topology._replicated_metric_children.pop(role)
    topology._supervised_role_group = False
    topology._log_dir = None
    topology._logs = {}
    topology._environment = lambda _: {"PLLM_REPLICATED_API_KEY": topology._role_credentials[role]}

    def fail(*args, **kwargs):
        raise OSError("launch failed")

    monkeypatch.setattr("pllm.runtime.servers._spawn_role_process", fail)
    with pytest.raises(OSError):
        LocalTopology._spawn(topology, role, ["python"])
    assert role not in topology._replicated_metric_children


@pytest.mark.parametrize("failure", [None, "delta", "late"])
def test_local_exact_token_dispatch_keeps_root_through_retirement(monkeypatch, local, failure):
    """Real _run_once -> run_local -> execute_run hooks, without SDK/native work."""
    from pllm.runtime import benchmark_cli, response_execution

    runtime, topology, state = local
    runtime._asgi_thread = None
    runtime._request_context = threading.local()
    runtime.config = NS(experiment=NS(budget=NS(requests=1, max_input_tokens=4, max_new_tokens=2)))
    runtime._run_outcomes, runtime._run_workers = {}, {}
    records = {}
    runtime.history = NS(get=records.get)
    runtime.snapshot = lambda: {"run": {}}
    runtime._audit_snapshot = lambda: {}
    runtime._set = lambda **kwargs: None
    topology.statuses = tuple(NS(role=role) for role in ROLES)
    topology.worker_process_metrics = lambda: {}
    runtime.store = NS(start_protocol_window=lambda: 0, begin_run_window=lambda *a, **kw: None)
    saved_delta = diagnostics.barrier_delta
    loop = asyncio.new_event_loop()
    event_thread = threading.Thread(target=loop.run_forever)
    event_thread.start()

    def body(runtime, run_id, prompt, outputs):
        assert prompt["kind"] == "token_ids" and tuple(prompt["ids"]) == (1, 2, 3, 4)
        state.counts[ROLES[0]] = counts(outer_advances=2)
        return "completed"

    monkeypatch.setattr(response_execution, "_execute_bound_run", body)

    def finish_run(capture, status, error):
        assert error is None
        capture.window_attempted = True
        capture.window_retired = True
        records[capture.run_id] = {"status": status}

    runtime._finish_run = finish_run

    def begin_run(prompt, outputs, *, request_id, temperature):
        assert runtime._active_run is None
        capture = NS(run_id=request_id, window_retired=False, report_attempted=False,
                     window_attempted=False)
        runtime._active_run = capture

        def join(timeout):
            outcome = response_execution.execute_run(runtime, request_id, prompt, outputs)
            state.counts[ROLES[0]]["outer_advances"] += 1
            assert runtime._active_run is capture
            assert diagnostics.register_local_window(runtime, "overlap", deadline=time.monotonic() + 10) is None
            async def retire():
                response_execution.execute_run(runtime, request_id, prompt, outputs, _retired=outcome)

            asyncio.run_coroutine_threadsafe(retire(), loop).result(timeout=2)
            runtime._run_outcomes[request_id] = outcome

        worker = NS(join=join, is_alive=lambda: False)
        runtime._run_workers[request_id] = worker
        return request_id, worker

    runtime._begin_run = begin_run
    def dispatch():
        return benchmark_cli._run_once(None, None,
            prompt={"kind": "token_ids", "ids": [1, 2, 3, 4]}, max_output_tokens=2,
            timeout_seconds=10, local_runtime=runtime)

    def check_loop_during_read(role, value):
        if runtime._active_run is None:
            assert threading.current_thread() is not event_thread
            ticked = threading.Event()
            loop.call_soon_threadsafe(ticked.set)
            assert ticked.wait(1)

    def raise_delta(*args):
        raise RuntimeError("diagnostic failed")

    state.damage = check_loop_during_read
    try:
        if failure == "delta":
            monkeypatch.setattr(diagnostics, "barrier_delta", raise_delta)
        if failure == "late":
            real_snapshot = diagnostics._snapshot

            def late(topology, previous=None, *, deadline):
                if previous is not None:
                    return None  # Final sampler's deadline expires, after response accepted.
                return real_snapshot(topology, previous, deadline=deadline)

            monkeypatch.setattr(diagnostics, "_snapshot", late)
        result = dispatch()
        assert result["status"] == "completed"
        if failure is None:
            assert result["barrier_diagnostics"]["by_role"][ROLES[0]]["outer_advances"] == 3
        else:
            assert "barrier_diagnostics" not in result
        assert runtime._active_run is None and runtime._benchmark_barrier_window is None
        assert "barrier_diagnostics" not in next(iter(records.values()))
        monkeypatch.setattr(diagnostics, "barrier_delta", saved_delta)
        if failure == "late":
            monkeypatch.setattr(diagnostics, "_snapshot", real_snapshot)
        assert "barrier_diagnostics" in dispatch()
    finally:
        loop.call_soon_threadsafe(loop.stop)
        event_thread.join(timeout=2)
        loop.close()


@pytest.mark.parametrize("error", [RuntimeError("refused"), TimeoutError("timeout")])
def test_local_refusal_or_timeout_discards_window(monkeypatch, local, error):
    from pllm.runtime import benchmark_cli, response_execution

    runtime, topology, state = local

    def refused(*args, **kwargs):
        raise error

    monkeypatch.setattr(response_execution, "run_local", refused)
    with pytest.raises((RuntimeError, benchmark_cli.LoopbackBenchmarkError)):
        benchmark_cli._run_once(None, None, prompt="hello", max_output_tokens=1,
                               timeout_seconds=1, local_runtime=runtime)
    assert runtime._benchmark_barrier_window is None and not state.requests


def test_actual_begin_run_refuses_overlap_at_baseline(local):
    from pllm.runtime.dashboard import DashboardRuntime

    runtime, topology, state = local
    runtime.config = NS(temperature=None)
    runtime._asgi_loop = NS(is_closed=lambda: False)
    runtime._state = {"phase": "ready"}
    runtime._run_workers, runtime.history = {}, None

    def competing_request(role, value):
        with pytest.raises(RuntimeError, match="not ready"):
            DashboardRuntime._begin_run(runtime, "other request", 1, request_id="other")

    state.damage = competing_request
    window, capture = begin(runtime)
    assert len(state.requests) == 3
    state.damage = None
    assert finish(window, capture) is not None
    assert len(state.requests) == 6


def test_http_read_does_not_delay_close_authority(local):
    runtime, topology, state = local
    window, capture = begin(runtime)

    def close_during_read(role, value):
        assert topology._close_lock.acquire(blocking=False)
        try:
            assert topology._process_lock.acquire(blocking=False)
            try:
                topology._closed = True
                topology._retirement_generation += 1
            finally:
                topology._process_lock.release()
        finally:
            topology._close_lock.release()

    state.damage = close_during_read
    assert finish(window, capture) is None


@pytest.mark.parametrize("same_id", [False, True])
def test_new_root_can_enter_during_final_read_and_invalidates_even_if_already_retired(local, same_id):
    from pllm.runtime.dashboard import DashboardRuntime
    from pllm.runtime.response_execution import execute_run

    runtime, topology, state = local
    runtime.config = NS(temperature=None)
    runtime._asgi_loop = NS(is_closed=lambda: False)
    runtime._state = {"phase": "ready"}
    runtime._run_workers, runtime.history = {}, None
    runtime._has_started_run = True
    runtime._services_healthy = lambda: True
    runtime._schedule_run = lambda job: None
    window, capture = begin(runtime)
    entered = []

    def competing_request(role, value):
        if entered:
            return
        request_id = capture.run_id if same_id else "other"
        DashboardRuntime._begin_run(runtime, "other request", 1, request_id=request_id)
        new_capture = runtime._active_run
        assert new_capture is not capture
        entered.append(new_capture)
        new_capture.window_retired = True
        execute_run(runtime, request_id, None, 0, _retired=object())
        assert runtime._active_run is None

    state.damage = competing_request
    assert finish(window, capture) is None
    assert entered and runtime._benchmark_barrier_window is None


@pytest.mark.parametrize("modes,wire,available", [
    (("streams",) * 3, diagnostics.TRANSPORT, True),
    (("streams", "http", "streams"), diagnostics.TRANSPORT, False),
    (("streams",) * 3, "http-v1", False),
    (("unknown",) * 3, "unknown", False),
])
def test_all_roles_must_match_exact_launch_transport(local, modes, wire, available):
    runtime, topology, state = local
    state.wire = wire
    for role, mode in zip(ROLES, modes):
        old = topology._replicated_metric_children[role]
        topology._replicated_metric_children[role] = diagnostics._ChildBinding(
            old.process, old.url, old.key, mode)
    window, capture = begin(runtime)
    assert (finish(window, capture) is not None) is available


def test_expired_window_does_not_read_or_publish(local):
    runtime, topology, state = local
    window, capture = begin(runtime)
    window.deadline = time.monotonic() - 1
    reads = len(state.requests)
    assert finish(window, capture) is None and len(state.requests) == reads


def test_deadline_crossed_during_http_read_is_unavailable(monkeypatch, local):
    runtime, topology, state = local
    window, capture = begin(runtime)

    def expire(role, value):
        monkeypatch.setattr(diagnostics.time, "monotonic", lambda: window.deadline + 1)

    state.damage = expire
    assert finish(window, capture) is None


def test_api_base_path_not_duplicated(monkeypatch, local):
    runtime, topology, state = local
    for role in ROLES:
        topology._role_urls[role] += "/v1"
        old = topology._replicated_metric_children[role]
        topology._replicated_metric_children[role] = diagnostics._ChildBinding(
            old.process, topology._role_urls[role], old.key, old.launch_transport)

    async def get(client, url, key):
        assert "/v1/v1" not in url
        role = next(role for role in ROLES if url.startswith(topology._role_urls[role] + "/"))
        return {
            "schema": "pllm.replicated_worker_process_metrics.v1", "role": role,
            "active_sessions": 0, "peer_transport": "http-v1", "barrier_diagnostics": counts()}

    monkeypatch.setattr(diagnostics, "_read_metrics", get)
    window, capture = begin(runtime)
    assert finish(window, capture) is not None


def test_unavailable_sample_absent_from_returned_report(monkeypatch, local):
    from pllm.runtime import benchmark_cli, response_execution

    runtime, topology, state = local
    monkeypatch.setattr(response_execution, "run_local",
                        lambda *a, **kw: ({"run": {}}, {"status": "completed"}))
    result = benchmark_cli._run_once(None, None, prompt="hello", max_output_tokens=1,
                                   timeout_seconds=1, local_runtime=runtime)
    assert "barrier_diagnostics" not in result
    assert runtime._benchmark_barrier_window is None


def fail_diagnostics_import(monkeypatch, error):
    original_import = builtins.__import__

    def import_module(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "benchmark_replicated_diagnostics" and level == 1:
            raise error
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_module)


@pytest.mark.parametrize("fault", ["import", "construct", "store", "interrupt", "exit"])
def test_optional_binding_failure_preserves_launched_process(monkeypatch, local, fault):
    _, topology, _ = local
    role = ROLES[0]
    old = topology._processes[role]
    process = object.__new__(UsagePopen)
    topology._supervised_role_group = False
    topology._log_dir = None
    topology._logs = {}
    topology._startup_breadcrumbs = {"spawned_roles": []}
    topology._environment = lambda _: {"PLLM_REPLICATED_API_KEY": topology._role_credentials[role],
                                       "PLLM_REPLICATED_PEER_TRANSPORT": "http"}
    monkeypatch.setattr("pllm.runtime.servers._spawn_role_process", lambda *a, **kw: process)

    if fault == "import":
        fail_diagnostics_import(monkeypatch, ImportError("optional diagnostics unavailable"))
    elif fault == "store":
        class RejectBinding(dict):
            def __setitem__(self, key, value):
                super().__setitem__(key, value)
                raise RuntimeError("cannot store diagnostic binding")
        topology._replicated_metric_children = RejectBinding(topology._replicated_metric_children)
    else:
        error = {"construct": ValueError("cannot construct optional binding"),
                 "interrupt": KeyboardInterrupt(), "exit": SystemExit()}[fault]

        def reject(*args):
            raise error

        monkeypatch.setattr(diagnostics, "_ChildBinding", reject)

    if fault in {"interrupt", "exit"}:
        with pytest.raises(type(error)):
            LocalTopology._spawn(topology, role, ["python"])
    else:
        assert LocalTopology._spawn(topology, role, ["python"]) is process
    assert topology._processes[role] is process and process is not old
    assert role not in topology._replicated_metric_children


@pytest.mark.parametrize("error", [ImportError("optional diagnostics unavailable"), KeyboardInterrupt(), SystemExit()])
def test_optional_benchmark_import_failure_preserves_dispatch(monkeypatch, local, error):
    from pllm.runtime import benchmark_cli, response_execution

    runtime, _, _ = local
    calls = []

    def run_local(*args, **kwargs):
        calls.append(kwargs)
        return {"run": {}}, {"status": "completed"}

    monkeypatch.setattr(response_execution, "run_local", run_local)
    fail_diagnostics_import(monkeypatch, error)

    def dispatch():
        return benchmark_cli._run_once(None, None, prompt="hello", max_output_tokens=1,
                                       timeout_seconds=1, local_runtime=runtime)

    if isinstance(error, Exception):
        assert dispatch() == {"status": "completed"}
        assert len(calls) == 1
    else:
        with pytest.raises(type(error)):
            dispatch()
        assert not calls


@pytest.mark.parametrize("mode", ["header_stall", "stall", "trickle"])
def test_real_loopback_abandons_body_and_closes_socket(monkeypatch, local, mode):
    _, topology, state = local
    monkeypatch.setattr(diagnostics, "_read_metrics", state.read_metrics)
    served = threading.Event()
    closed_by_client = threading.Event()
    stop = threading.Event()
    requests = []
    sent = []

    class MetricsHandler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(0.1)
            limit = time.monotonic() + 1.5  # Bound cleanup even if client timeout regresses.
            data = bytearray()
            while b"\r\n\r\n" not in data:
                if stop.is_set() or time.monotonic() >= limit:
                    return
                try:
                    chunk = self.request.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    return
                data.extend(chunk)
            requests.append(bytes(data))
            if mode != "header_stall":
                self.request.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 32768\r\n\r\n")
            served.set()
            while not stop.is_set() and time.monotonic() < limit:
                try:
                    self.request.settimeout(0.015)
                    if not self.request.recv(1):
                        closed_by_client.set()
                        return
                except socket.timeout:
                    if mode == "trickle":
                        try:
                            self.request.sendall(b"x")
                            sent.append(1)
                        except (BrokenPipeError, ConnectionResetError):
                            closed_by_client.set()
                            return
                except ConnectionResetError:
                    closed_by_client.set()
                    return

    with socketserver.TCPServer(("127.0.0.1", 0), MetricsHandler) as server:
        server.timeout = 1
        worker = threading.Thread(target=server.handle_request)
        worker.start()
        try:
            role = ROLES[0]
            old = topology._replicated_metric_children[role]
            url = f"http://127.0.0.1:{server.server_address[1]}"
            topology._role_urls[role] = url
            topology._replicated_metric_children[role] = diagnostics._ChildBinding(
                old.process, url, old.key, old.launch_transport)
            start = time.monotonic()
            assert diagnostics._snapshot(topology, deadline=start + 0.35) is None
            assert time.monotonic() - start < 1
            assert served.is_set()
            assert closed_by_client.wait(1)
            if mode == "trickle":
                assert len(sent) >= 2
            assert requests[0].startswith(b"GET /v1/replicated/metrics HTTP/1.1\r\n")
            assert f"authorization: bearer {old.key}\r\n".encode() in requests[0].lower()
        finally:
            stop.set()
            worker.join(timeout=2)
            assert not worker.is_alive()


@pytest.mark.parametrize("over_limit", [-1, 0, 1], ids=["below-cap", "at-cap", "above-cap"])
def test_metrics_stream_byte_cap(over_limit):
    cap = diagnostics.MAX_METRICS_BYTES
    value = {"active_sessions": 0}
    payload = json.dumps(value).encode().ljust(cap + over_limit)
    assert json.loads(payload) == value
    chunks = [payload[:cap // 2], payload[cap // 2:], b""]
    assert all(len(chunk) <= cap for chunk in chunks)
    reads = []
    closed = []

    class MetricsStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for index, chunk in enumerate(chunks):
                reads.append(index)
                yield chunk

        async def aclose(self):
            closed.append(True)

    async def read():
        # Valid JSON, immediately available; no network or deadline can mask
        # a missing cumulative byte check.
        transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=MetricsStream()))
        async with httpx.AsyncClient(transport=transport) as client:
            return await diagnostics._read_metrics(client, "http://127.0.0.1/v1/replicated/metrics", "key")

    result = asyncio.run(read())
    assert result == (None if over_limit > 0 else value)
    assert reads == ([0, 1] if over_limit > 0 else [0, 1, 2])
    assert closed


def test_external_cancellation_propagates_and_retires_read(monkeypatch, local):
    _, topology, _ = local

    async def cancel_read():
        entered = asyncio.Event()
        retired = asyncio.Event()

        async def read(*args):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                retired.set()

        monkeypatch.setattr(diagnostics, "_read_metrics", read)
        task = asyncio.create_task(diagnostics._snapshot_async(
            topology, None, deadline=time.monotonic() + 1))
        try:
            await asyncio.wait_for(entered.wait(), timeout=0.5)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert retired.is_set()

    asyncio.run(cancel_read())


def test_suite_projects_ordered_sanitized_barrier_windows(local, tmp_path):
    import pllm
    from pllm._benchmark_contract import digest
    from pllm._benchmark_worker import Measurement
    from pllm.metrics import BenchmarkCase, BenchmarkSuite, BenchmarkTarget, Sampling
    from pllm.metrics.benchmark_runner import _result
    from pllm.profiles import MaskedLinearCpu
    from pllm.runtime.benchmark_response_target import response_metrics

    runtime, _, state = local
    window, capture = begin(runtime)
    active = ROLES[0]
    valid_zero = finish(window, capture)
    window.discard()
    window, capture = begin(runtime)
    state.counts[active] = counts(outer_advances=3, peer_waves=2, completed_peer_waves=2)
    valid_nonzero = finish(window, capture)

    secret = "private-credential-must-not-survive-projection"
    extra = valid_zero | {"credential": secret, "elapsed_seconds": 0.01}
    roles = valid_zero["by_role"]
    malformed = [
        extra,
        valid_zero | {"by_role": roles | {secret: counts()}},
        valid_zero | {"by_role": roles | {active: counts() | {"request_id": secret}}},
        valid_zero | {"by_role": roles | {active: counts(outer_advances=True)}},
        valid_zero | {"by_role": roles | {active: counts(remote_controls=1 << 63)}},
        valid_zero | {"by_role": roles | {active: counts(completed_peer_waves=1)}},
        valid_zero | {"by_role": {active: counts()}},
        valid_zero | {"before_snapshot_in_full_response_time": 1},
    ]
    sampling = Sampling(processes=1)
    experiment = pllm.Experiment("barrier-projection", MaskedLinearCpu(pllm.Model.tiny()),
        pllm.Deployment.local(root=str(tmp_path / "roles")), pllm.ExecutionBudget(1, 4, 2))
    case = BenchmarkCase("barrier-projection", BenchmarkTarget.response(experiment))
    suite = BenchmarkSuite((case,), sampling)

    def project(kind, windows):
        runs = []
        for value in windows:
            run = {"status": "completed", "durations": {"full_seconds": 0.2},
                   "tokens": {"output_tokens": 2, "authoritative": True}}
            if value is not None:
                run["barrier_diagnostics"] = value
            runs.append(run)
        m = Measurement(dict(sampling=sampling.to_spec(), salt="ab" * 32,
                             inputs={}, directory=str(tmp_path)))
        m.comparison.update(dict.fromkeys(m.comparison, "b" * 64))
        m.oracle.update(kind="response", outcome="passed", checked_values=len(runs))
        m.admission.update(admitted=True, required_bytes=1, host_headroom_bytes=1)
        comparison = dict(m.comparison)
        response_metrics({"schema_version": "pllm.loopback_benchmark.v1",
                          "runtime_contract": {"runtime_kind": kind},
                          "configuration": {"roles": ["client", *ROLES]}, "runs": runs,
                          "warmup_runs": [runs[-1] | {"barrier_diagnostics": valid_nonzero}]}, m)
        assert m.comparison == comparison
        samples = [{"index": index, "kind": "measurement", "status": "completed",
                    "duration_seconds": 0.2, "artifact_digest": None} for index in range(len(runs))]
        result = _result(case, suite, 0, "a" * 64, {"digest": digest({}), "attributes": {}},
                         {"status": "completed", "details": m.details,
                          "metrics": m.metrics, "comparison": m.comparison, "samples": samples,
                          "oracle": m.oracle, "admission": m.admission}).to_dict()
        assert result["execution"]["comparison"] == comparison
        details = json.loads(json.dumps(result))["execution"]["details"]
        assert secret not in json.dumps(details)
        return details

    details = project("replicated", [valid_nonzero, None, *malformed, valid_zero])
    assert details["barrier_diagnostics"] == [valid_nonzero, *([None] * (len(malformed) + 1)), valid_zero]
    assert "barrier_diagnostics" not in project("replicated", [None, *malformed])
    assert "barrier_diagnostics" not in project("gkm", [valid_nonzero])
