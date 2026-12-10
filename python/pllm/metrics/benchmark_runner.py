"""One isolated, bounded lifecycle for installed benchmark targets."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import asyncio
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping
from copy import deepcopy

from pllm._benchmark_contract import (BenchmarkCase, BenchmarkSuite, BenchmarkTarget,
    BenchmarkResourcePolicy, BuildRef, Sampling, canonical, digest)
from pllm._benchmark_evidence import assess_budgets, comparable_key, measurement, metric_contract
from pllm.evidence import BenchmarkResult, environment_digest


def _environment(threads=1):
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith("PYTHON"):
            env.pop(key)
    env.update(OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads), VECLIB_MAXIMUM_THREADS=str(threads),
        NUMEXPR_NUM_THREADS=str(threads))
    return env


def _interpreter(python):
    """Resolve in the controller's directory without following venv symlinks."""
    path = os.path.expanduser(python)
    if not os.path.dirname(path):
        path = shutil.which(path) or path
    return os.path.abspath(path)


class _ExecutionEpisode:
    """Reserved body/retirement/finalizer phases for one admitted operation."""

    def __init__(self, resources, finalizer=None):
        self.resources, self.entry = resources, resources._scopefull
        self.primary = self.process = self.payload = None
        self.finalizer = finalizer
        # Link ALL phases before launch; required finally paths allocate no record.
        self.records = {name: resources._new_record("execution_" + name)
                        for name in ("body", "terminal", "retire", "finalize")}
        self.records["terminal"].bind(self._terminal)
        self.records["retire"].bind(resources.retire, _check=False)
        self.records["finalize"].bind(self._finalize)
        self.records["body"].started = True

    def _terminal(self):
        self.resources.begin_terminal(self.primary, _format=self.records["terminal"].format_record)

    def _finalize(self):
        if self.finalizer is not None and self.process is not None:
            return self.finalizer(self.payload, self.process)

    def failed(self, error):
        self.primary = error
        record = self.records["body"]
        if not record.action_ack:
            record.raw_error = error
        self.entry.root(error, record.phase)
        self.entry.capture(record)
        self.entry.attempt(self.entry.records["refusal"])
        self.entry.attempt(self.entry.records["terminal_budget"])
        self.entry.attempt(self.records["terminal"])

    def returned(self, value):
        record = self.records["body"]
        record.raw_value, record.action_ack = value, True
        self.entry.capture(record)
        return value

    def cleanup(self):
        self.entry.attempt(self.records["retire"])
        self.entry.attempt(self.records["finalize"])
        if self.primary is None:
            for name in ("retire", "finalize"):
                record = self.records[name]
                if record.raw_error is not None:
                    raise record.raw_error
                if record.capture_error is not None:
                    raise record.capture_error
            self.resources.check()


def inspect_build(build=BuildRef(), *, _resources=None):
    command = [_interpreter(build.python), "-I", "-m", "pllm._benchmark_build"]
    if _resources is None:
        process = subprocess.run(command,
            capture_output=True, timeout=120, env=_environment(), check=True)
    else:
        # Explicit ownership at launch; no snapshot-adoption of controller
        # children. Public no-policy inspect_build behavior stays unchanged.
        episode = _ExecutionEpisode(_resources)
        try:
            child = _resources.launch(subprocess.Popen, command,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=_environment())
            episode.process = child
            stdout, stderr = _resources.communicate(child, timeout=120)
            process = subprocess.CompletedProcess(command, child.returncode, stdout, stderr)
            process.check_returncode()
            episode.returned(process)
        except BaseException as exc:
            episode.failed(exc)
            raise
        finally:
            episode.cleanup()
    if len(process.stdout) > 4 << 20:
        raise ValueError("build record exceeds 4 MiB")
    observed = json.loads(process.stdout)
    if set(observed) != {"digest", "attributes"} or digest(observed["attributes"]) != observed["digest"]:
        raise ValueError("invalid installed build record")
    return observed


def _stop(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    # A leader can exit before its children. Retire the owned process group too.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _controller_memory_watchdog_details(monitor):
    """Copy only retained watchdog diagnostics, never sample the host again."""
    error_class = getattr(monitor, "error_class", None)
    error_message = getattr(monitor, "error", None)
    observation = getattr(monitor, "failure_observation", None)
    failure_observation = None
    if isinstance(observation, Mapping):
        available = observation.get("available_bytes")
        swap = observation.get("swap_used_bytes")
        pressure = observation.get("pressure")
        if ("pressure" in observation and type(available) is int and available >= 0
                and type(swap) is int and swap >= 0
                and (pressure is None or isinstance(pressure, str))):
            failure_observation = {"pressure": pressure,
                "available_bytes": available, "swap_used_bytes": swap}
    minimum = getattr(monitor, "minimum_available_bytes", None)
    maximum = getattr(monitor, "maximum_swap_growth_bytes", None)
    return {"error_class": error_class[:80] if isinstance(error_class, str) else None,
        "error_message": error_message[:512] if isinstance(error_message, str) else None,
        "failure_observation": failure_observation,
        "minimum_available_bytes": minimum if type(minimum) is int and minimum >= 0 else None,
        "maximum_swap_growth_bytes": maximum if type(maximum) is int and maximum >= 0 else None}


def _execute(case, sampling, inputs, salt, directory, *, _resources=None):
    if case.target.kind == "response":
        from pllm.runtime.response_execution import preflight_response_inputs as preflight_response
        inputs = preflight_response(case.target.to_spec()["parameters"], inputs)
    from pllm._benchmark_worker import PROTOCOL
    if _resources is not None:
        return _execute_with_resources(case, sampling, inputs, salt, directory, _resources)
    from pllm.runtime.benchmark_memory import BenchmarkMemoryError, MemoryWatchdog, host_memory
    host = host_memory()
    pressure = []
    target_spec = _response_dispatch_spec(case, inputs)
    request = {"protocol": PROTOCOL, "target": target_spec,
        "sampling": sampling.to_spec(), "inputs": inputs, "salt": salt.hex(),
        "directory": str(directory)}
    body = canonical(request)
    if len(body) > 16 << 20:
        raise ValueError("private target inputs exceed 16 MiB")
    from pllm.runtime.client_process_usage import client_popen_factory, finalize_client_payload
    process = client_popen_factory(subprocess.Popen)([_interpreter(case.build.python), "-I", "-m", "pllm._benchmark_worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
         cwd=directory, env=_environment(sampling.threads), start_new_session=True)
    # Providers can own separate process groups. Remember their process identities
    # before an interrupted worker becomes an orphan; never kill a reused PID.
    import psutil
    descendants, stop_tracking = {}, threading.Event()
    def track():
        while not stop_tracking.is_set():
            try:
                for child in psutil.Process(process.pid).children(recursive=True):
                    descendants[child.pid] = child.create_time()
            except psutil.Error:
                pass
            stop_tracking.wait(0.02)
    tracker = threading.Thread(target=track, daemon=True)
    tracker.start()
    watchdog_details = {"error_class": None, "error_message": None,
        "failure_observation": None, "minimum_available_bytes": None,
        "maximum_swap_growth_bytes": None}
    def abort(_):
        nonlocal watchdog_details
        try:
            watchdog_details = _controller_memory_watchdog_details(monitor)
        except Exception:
            pass
        pressure.append(True)
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    monitor = MemoryWatchdog({"host": {"reserve_bytes": host.reserve, "swap_used": host.swap_used,
                                        "available": host.available}}, abort)
    payload = None
    try:
        try:
            monitor.start()
        except BenchmarkMemoryError as error:
            watchdog_details = _controller_memory_watchdog_details(monitor)
            watchdog_details.update(error_class=type(error).__name__, error_message=str(error)[:512])
            return {"status": "blocked", "failure_code": "host_pressure",
                "details": {"controller_memory_watchdog": watchdog_details}}
        try:
            stdout, _ = process.communicate(body, timeout=sampling.timeout_seconds)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "failure_code": "timeout"}
        if pressure:
            return {"status": "blocked", "failure_code": "host_pressure",
                "details": {"controller_memory_watchdog": watchdog_details}}
        if process.returncode or len(stdout) > 16 << 20:
            return {"status": "failed", "failure_code": "worker_failed"}
        try:
            payload = json.loads(stdout)
            if payload["protocol"] != PROTOCOL:
                raise ValueError("worker protocol differs")
            return payload
        except (ValueError, KeyError, TypeError):
            return {"status": "failed", "failure_code": "invalid_worker_result"}
    finally:
        monitor.close()
        _stop(process)
        stop_tracking.set()
        tracker.join()
        for pid, born in descendants.items():
            try:
                child = psutil.Process(pid)
                if child.create_time() == born:
                    child.kill()
                    child.wait(timeout=5)
            except psutil.Error:
                pass

        finalize_client_payload(payload, process)


def _response_dispatch_spec(case, inputs):
    spec = case.target.to_spec()
    from pllm.runtime.prompt_input import _ResponseInputs
    if case.target.kind == "response" and type(inputs) is _ResponseInputs:
        # Transport the complete normalized A, not a profile override or caps alone.
        if (inputs.experiment.canonical_bytes() != inputs.canonical
                or inputs.experiment.pipeline.profile != inputs.label
                or spec["parameters"]["model"]["_input_identity"]["profile"] != inputs.label):
            raise ValueError("inline Experiment changed before worker serialization")
        spec["parameters"]["model"]["experiment"] = inputs.experiment.to_spec()
    return spec


def _execute_with_resources(case, sampling, inputs, salt, directory, resources):
    """Same worker protocol; stdin withheld until registration/first observation.

    Launch floor applies to controller-created children only. Internal role
    creation is not intercepted; ongoing floor/RSS cover observed owned roles.
    """
    if case.target.kind == "response":
        from pllm.runtime.response_execution import preflight_response_inputs as preflight_response
        inputs = preflight_response(case.target.to_spec()["parameters"], inputs)
    from pllm._benchmark_worker import PROTOCOL
    from pllm.runtime.client_process_usage import client_popen_factory, finalize_client_payload

    body = canonical({"protocol": PROTOCOL, "target": _response_dispatch_spec(case, inputs),
        "sampling": sampling.to_spec(), "inputs": inputs, "salt": salt.hex(),
        "directory": str(directory)})
    if len(body) > 16 << 20:
        raise ValueError("private target inputs exceed 16 MiB")
    process = payload = None
    episode = _ExecutionEpisode(resources, finalize_client_payload)
    try:
        env = _environment(sampling.threads)
        env.pop("_PLLM_BENCHMARK_WORK_DEADLINE", None)
        deadline = None
        if case.target.kind == "response" and "fss_expected_ids" in inputs:
            # Same host monotonic clock in both interpreters. Leave the ordinary
            # process owner time to join after cooperative loopback teardown.
            deadline = resources.clock() + sampling.timeout_seconds
            retirement_grace = min(30.0, sampling.timeout_seconds / 3)
            env["_PLLM_BENCHMARK_WORK_DEADLINE"] = str(deadline - retirement_grace)
        process = resources.launch(client_popen_factory(subprocess.Popen),
            [_interpreter(case.build.python), "-I", "-m", "pllm._benchmark_worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=directory, env=env)
        episode.process = process
        try:
            timeout = sampling.timeout_seconds if deadline is None else deadline - resources.clock()
            if timeout <= 0:
                raise subprocess.TimeoutExpired(process.args, sampling.timeout_seconds)
            stdout, _ = resources.communicate(process, body, timeout=timeout)
        except subprocess.TimeoutExpired:
            return episode.returned({"status": "timeout", "failure_code": "timeout"})
        if process.returncode or len(stdout) > 16 << 20:
            return episode.returned({"status": "failed", "failure_code": "worker_failed"})
        try:
            payload = json.loads(stdout)
            episode.payload = payload
            if payload["protocol"] != PROTOCOL:
                raise ValueError("worker protocol differs")
            return episode.returned(payload)
        except (ValueError, KeyError, TypeError):
            return episode.returned({"status": "failed", "failure_code": "invalid_worker_result"})
    except BaseException as exc:
        episode.failed(exc)
        raise
    finally:
        # Monitor covers TERM/KILL/wait/drain and descendant retirement, unlike
        # target-local measurement samplers. Any sticky failure escapes suite.
        episode.cleanup()


def _result(case, suite, replicate, cohort, build, payload):
    status, failure = payload["status"], payload.get("failure_code")
    comparison = payload.get("comparison", {key: None for key in ("source_digest", "numeric_digest",
        "privacy_digest", "state_digest", "workload_digest", "output_digest", "measurement_digest")})
    comparison["workload_digest"] = comparison["workload_digest"] or digest({"unmeasured": cohort, "target": case.target.digest})
    details = payload.get("details", {})
    if suite.sampling.resource_policy is not None and comparison["measurement_digest"] is not None:
        # Resource policy participates in the existing comparison commitment,
        # without changing target metrics or declaring any named qualification.
        comparison = dict(comparison)
        worker_measurement = comparison["measurement_digest"]
        policy = suite.sampling.resource_policy.to_spec()
        comparison["measurement_digest"] = digest({"worker_measurement_digest": worker_measurement,
            "resource_policy": policy})
        details = {**details, "resource_control": {"policy": policy,
            "worker_measurement_digest": worker_measurement,
            "scope": "controller/setup helpers/worker/observed owned descendants; not target-only sampling"}}
    environment = payload.get("environment", {"scope": "not_observed"})
    metrics = payload.get("metrics") or [measurement("target.latency", None, reason=failure or "unmeasured")]
    samples = payload.get("samples", [])
    model = details.get("model", {"id": "benchmark-fixture", "checkpoint_digest": None, "source_lock_digest": None})
    execution = {"case": case.to_spec(), "case_digest": digest(case.to_spec()), "suite_digest": suite.digest,
        "cohort": cohort, "replicate": replicate, "build": build, "sampling": suite.sampling.to_spec(),
        "isolation": {"fresh_process": True, "sample_owners": payload.get("sample_owners", ["benchmark_worker"]), "controller_included": False},
        "fixture": payload.get("fixture", {"kind": "none", "digest": None, "metadata": {}}),
        "oracle": payload.get("oracle", {"kind": "none", "outcome": "not_run", "checked_values": 0}),
        "admission": payload.get("admission", {"admitted": None, "required_bytes": None,
            "limit_bytes": suite.sampling.memory_bytes, "host_headroom_bytes": None,
            "scope": "target_working_set", "reason": failure}), "comparison": comparison,
        "details": details, "failure_code": failure, "budgets": assess_budgets(case, metrics)}
    return BenchmarkResult.from_dict({"schema_version": "pllm.benchmark_result.v2",
        "id": f"{case.name}/{cohort[:16]}/{replicate}", "created_at": datetime.now(timezone.utc).isoformat(),
        "status": status, "scope": {"artifacts": "artifact", "response": "deployment", "forward": "full_model"}.get(case.target.kind, case.target.kind),
        "profile": "pllm/benchmark-target/v1", "component_ids": details.get("component_ids", []),
        "model": model, "plan_lock_digest": details.get("plan_digest"), "configuration_digest": case.target.digest,
        "workload_digest": comparison["workload_digest"], "privacy_cohort": "target-local",
        "numeric_cohort": "target-bound", "environment": {"attributes": environment, "digest": environment_digest(environment)},
        "warmups": sum(s["kind"] == "warmup" for s in samples), "repetitions": sum(s["kind"] == "measurement" for s in samples),
        "samples": samples, "metrics": metrics, "limitations": payload.get("limitations", ["No completed target measurement."]),
        "execution": execution})


def _validate_policy_diagnostics(metadata, sampling, *, complete):
    from pllm.runtime.benchmark_resources import (
        _POLICY_SCOPE, _POLICY_WINDOW, _POLICY_LIMITATIONS, _policy_host_observation)

    fields = {"policy", "first_failure", "cleanup_errors", "last_observation",
        "sampled_peak_aggregate_rss_bytes", "minimum_available_bytes",
        "maximum_swap_used_growth_bytes", "maximum_swapout_growth_bytes",
        "scope", "limitations", "snapshot_window"}
    if not isinstance(metadata, Mapping) or set(metadata) != fields or sampling.resource_policy is None:
        raise ValueError("invalid benchmark resource policy diagnostic fields")
    try:
        parsed = BenchmarkResourcePolicy(**metadata["policy"])
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid diagnostic policy") from exc
    if parsed != sampling.resource_policy or canonical(metadata["policy"]) != canonical(parsed.to_spec()):
        raise ValueError("diagnostic policy differs")
    failure = metadata["first_failure"]
    if failure is not None and (not isinstance(failure, Mapping)
            or set(failure) != {"error_class", "message"}
            or type(failure["error_class"]) is not str or not 1 <= len(failure["error_class"]) <= 80
            or type(failure["message"]) is not str or len(failure["message"]) > 512):
        raise ValueError("invalid resource first failure")
    errors = metadata["cleanup_errors"]
    if (type(errors) is not list or len(errors) > 8
            or any(type(s) is not str or not 1 <= len(s) <= 338 for s in errors)):
        raise ValueError("invalid resource cleanup diagnostics")
    for key in ("sampled_peak_aggregate_rss_bytes", "maximum_swap_used_growth_bytes",
                "maximum_swapout_growth_bytes", "minimum_available_bytes"):
        value = metadata[key]
        if key == "minimum_available_bytes" and value is None and not complete:
            continue
        if type(value) is not int or value < 0:
            raise ValueError("invalid resource diagnostic counter")
    if (metadata["scope"] != _POLICY_SCOPE or metadata["snapshot_window"] != _POLICY_WINDOW
            or type(metadata["limitations"]) is not str or metadata["limitations"] != _POLICY_LIMITATIONS
            or len(metadata["limitations"]) > 512):
        raise ValueError("invalid resource diagnostic scope/window/limitations")
    row = metadata["last_observation"]
    if row is not None:
        try:
            _policy_host_observation(row)
        except (RuntimeError, TypeError, AttributeError) as exc:
            raise ValueError("invalid resource host observation") from exc
    if complete and (failure is not None or errors or row is None):
        raise ValueError("complete resource run requires valid observation and no failures")


@dataclass(frozen=True, slots=True, init=False)
class BenchmarkRun:
    """Immutable exact cohort, including blocked and failed cases."""

    _bytes: bytes

    def __init__(self, document):
        fields = {"schema", "suite", "cohort", "complete", "results"}
        if isinstance(document, Mapping) and "resource_policy" in document:
            fields.add("resource_policy")
        if (not isinstance(document, Mapping) or set(document) != fields
                or document["schema"] != "pllm.benchmark_run.v1" or type(document["complete"]) is not bool):
            raise ValueError("invalid benchmark run")
        suite = BenchmarkSuite.from_spec(document["suite"])
        if suite.sampling.resource_policy is not None and "resource_policy" not in document:
            raise ValueError("resource-controlled run requires policy diagnostics")
        if "resource_policy" in document:
            _validate_policy_diagnostics(document["resource_policy"], suite.sampling,
                                         complete=document["complete"])
        results = [BenchmarkResult.from_dict(r) for r in document["results"]]
        expected = {(case.name, rep) for case in suite.cases for rep in range(suite.sampling.processes)}
        actual = set()
        cases = {case.name: case for case in suite.cases}
        for result in results:
            e = result.to_dict()["execution"]
            name = e["case"]["name"]
            key = (name, e["replicate"])
            if (key not in expected or key in actual or e["case"] != cases[name].to_spec()
                    or e["suite_digest"] != suite.digest or e["cohort"] != document["cohort"]
                    or e["sampling"] != suite.sampling.to_spec()):
                raise ValueError("benchmark result differs from its cohort")
            actual.add(key)
        if document["complete"] and actual != expected:
            raise ValueError("complete benchmark run is missing trials")
        object.__setattr__(self, "_bytes", canonical(document))

    def to_dict(self):
        return json.loads(self._bytes)

    @property
    def results(self):
        return tuple(BenchmarkResult.from_dict(r) for r in self.to_dict()["results"])

    @property
    def digest(self):
        return hashlib.sha256(self._bytes).hexdigest()

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as source:
            payload = source.read((256 << 20) + 1)
        if len(payload) > 256 << 20:
            raise ValueError("benchmark run exceeds 256 MiB")
        return cls(json.loads(payload))

    def compare(self, control, candidate, metric, *, allow_build_changes=False, minimum_reduction=10):
        """Compare old point metrics unchanged, or opt into guarded client scopes.

        Owned-group selections are descriptive or bounded. An explicitly qualified
        existing client.peak_rss compares only the root's report-endpoint HWM.
        ``minimum_reduction`` applies only to qualified whole-lifetime intervals;
        missing optional scope does not change an accepted target's status.
        """
        """Paired ratios only inside the exact cohort and measurement contract."""
        import statistics
        if not self.to_dict()["complete"]:
            return {"status": "unranked", "reason": "incomplete_cohort"}
        groups = {name: {} for name in (control, candidate)}
        for result in self.results:
            e = result.to_dict()["execution"]
            if e["case"]["name"] in groups:
                groups[e["case"]["name"]][e["replicate"]] = result
        expected = set(range(self.to_dict()["suite"]["sampling"]["processes"]))
        if any(set(group) != expected for group in groups.values()):
            return {"status": "unranked", "reason": "missing_case"}
        from pllm._benchmark_evidence import client_memory_metric_id, compare_client_memory_pairs
        selected = client_memory_metric_id(metric)
        if selected is not None:
            return compare_client_memory_pairs([(groups[control][rep], groups[candidate][rep])
                for rep in sorted(expected)], selected, allow_build_changes=allow_build_changes,
                minimum_reduction=minimum_reduction)
        a, b, ratios = [], [], []
        for rep in sorted(expected):
            left, right = groups[control][rep], groups[candidate][rep]
            key = comparable_key(left, allow_build_changes=allow_build_changes)
            if key is None or key != comparable_key(right, allow_build_changes=allow_build_changes):
                return {"status": "unranked", "reason": "cohort_contract_differs"}
            x = next((m for m in left.to_dict()["metrics"] if m["id"] == metric), None)
            y = next((m for m in right.to_dict()["metrics"] if m["id"] == metric), None)
            if (x is None or y is None or x["value"] is None or y["value"] is None
                    or metric_contract(x) != metric_contract(y) or x["origin"] not in {"measured", "deterministic"}):
                return {"status": "unranked", "reason": "measurement_contract_differs"}
            a.append(x["value"])
            b.append(y["value"])
            ratios.append(None if y["value"] == 0 else x["value"] / y["value"])
        return {"status": "comparable", "control_median": statistics.median(a), "candidate_median": statistics.median(b),
            "paired_control_over_candidate": ratios, "process_pairs": len(a),
            "scope": "target-local", "confirmation": "separate finalist cohort required"}


def _checkpoint(path, document):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(canonical(document))
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class _DirectoryEpisode:
    """Explicit body/cleanup custody; directory teardown never replaces body P."""

    def __init__(self, scope, case, sampling, private, salt):
        from pllm.runtime.benchmark_resources import _ScopeRecord
        self.scope, self.entry = scope, scope._scopefull
        self.previous = self.entry.directories
        self.path = None
        self.deadline = None
        self.removed = False
        self.case, self.sampling, self.private, self.salt = case, sampling, private, salt
        self.records = {name: _ScopeRecord("directory_" + name)
                        for name in ("acquire", "body", "cleanup")}
        self.records["acquire"].bind(self._acquire)
        self.records["body"].bind(self._body)
        self.records["cleanup"].bind(self._cleanup)
        self.entry.directories = scope.directory = self  # BEFORE mkdtemp/body.

    def _acquire(self):
        self.path = tempfile.mkdtemp(prefix="pllm-benchmark-")
        self.records["acquire"].raw_value = self.path
        self.records["acquire"].action_ack = True
        return self.path

    def _body(self):
        private = self.private if self.case.target.kind == "response" else dict(self.private)
        return _execute(self.case, self.sampling, private, self.salt,
                        Path(self.path), _resources=self.scope)

    def _cleanup(self):
        if not self.records["acquire"].started:
            return
        if self.path is None:
            raise self.scope.terminal_failure  # Acquisition outcome remains unknown.
        if self.deadline is None:
            self.deadline = self.scope.operation_deadline(30.0)
            if self.scope.cleanup_deadline is None:
                self.scope.cleanup_deadline = self.deadline
        self.scope.remaining(self.deadline)
        shutil.rmtree(self.path)
        self.removed = True
        self.records["cleanup"].action_ack = True
        if (not self.entry.failed and not self.entry.incomplete
                and self.scope.terminal_deadline is None
                and self.records["body"].raw_error is None):
            self.scope.cleanup_deadline = None

    def execute(self):
        try:
            self.entry.run(self.records["acquire"])
            value = self.entry.run(self.records["body"])
        except BaseException:
            # Still in ORIGINAL exception handler. Secondary cleanup is captured
            # independently, then bare raise preserves KeyboardInterrupt/SystemExit.
            self.entry.attempt(self.entry.records["refusal"])
            self.entry.attempt(self.entry.records["terminal_budget"])
            self.entry.attempt(self.records["cleanup"])
            raise
        self.entry.run(self.records["cleanup"])
        return value

    def cleanup(self):
        self.entry.attempt(self.records["cleanup"])

    def physical_complete(self):
        return not self.records["acquire"].started or self.path is not None and self.removed


class _ReportStage:
    """Local writer owns only a private adjacent temp, NEVER publication.

    Revocation is permanent. A late writer may remove/retain its private file,
    but has no code path to rename it. An unresolved writer remains reachable
    through the scope's process-local physical custody root.
    """

    def __init__(self, path, document, scope, *, exclusive=False):
        from pllm.runtime.benchmark_resources import _ScopeRecord
        self.scope, self.entry = scope, scope._scopefull
        self.previous = self.entry.writers
        self.thread = self.ready = self.destination = self.document = None
        self.path = self.fd = self.stream = self.acquisition = None
        self.fd_transfer_fd = None
        self.fd_transfer_ack = self.raw_fd_closed = self.stream_closed = False
        self.start_attempted = self.join_return_ack = self.joined = self.exited = False
        self.file_state = "UNACQUIRED"
        self.rename_unknown = False
        self.exclusive = exclusive
        self.mkdir_attempted = self.create_attempted = False
        self.error = self.cleanup_error = self.deadline = None
        self.revoked = True
        self.eligible = False
        names = ("init", "prepare", "driver", "mkdir", "create", "fdwrap", "write", "flush",
                 "fsync", "streamclose", "rawfdclose", "unlink", "join", "ready",
                 "rename", "discard", "start")
        self.records = {name: _ScopeRecord("report_" + name) for name in names}
        self.records["init"].bind(self._initialize, path, document)
        for name, action in (("prepare", self._prepare), ("driver", self._write_body), ("mkdir", self._mkdir),
                ("create", self._create), ("fdwrap", self._fdwrap), ("write", self._body),
                ("flush", self._flush), ("fsync", self._fsync),
                ("streamclose", self._streamclose), ("rawfdclose", self._rawfdclose),
                ("unlink", self._unlink), ("join", self._join), ("ready", self._ready),
                ("rename", self._publish), ("discard", self._discard), ("start", self._start)):
            self.records[name].bind(action)
        self.prepare_record = self.records["prepare"]
        self.discard_record = self.records["discard"]
        self.publish_record = self.records["rename"]
        self.entry.writers = scope.publication = self  # BEFORE all owned work.
        self.entry.run(self.records["init"])

    def _initialize(self, path, document):
        self.destination = Path(path)
        self.document = deepcopy(document)
        self.ready = threading.Event()
        self.revoked = False
        self.thread = threading.Thread(target=self._write, name="pllm-report-stage", daemon=True)

    def _limit(self):
        self.scope.remaining(self.deadline)

    def _mkdir(self):
        self._limit()
        self.mkdir_attempted = True
        self.destination.parent.mkdir(parents=True, exist_ok=True)

    def _create(self):
        self._limit()
        self.create_attempted = True
        self.acquisition = tempfile.mkstemp(prefix=f".{self.destination.name}-", dir=self.destination.parent)
        self.records["create"].raw_value = self.acquisition
        self.fd, self.path = self.acquisition
        self.file_state = "PRIVATE"
        return self.acquisition

    def _fdwrap(self):
        self._limit()
        self.stream = os.fdopen(self.fd, "wb")
        self.records["fdwrap"].raw_value = self.stream
        self.fd_transfer_fd = self.fd
        self.fd_transfer_ack = True
        return self.stream

    def _body(self):
        self._limit()
        return self.stream.write(canonical(self.document))

    def _flush(self):
        self._limit()
        return self.stream.flush()

    def _fsync(self):
        self._limit()
        return os.fsync(self.stream.fileno())

    def _streamclose(self):
        self._limit()
        self.stream.close()
        self.stream_closed = True
        self.records["streamclose"].action_ack = True

    def _rawfdclose(self):
        self._limit()
        os.close(self.fd)
        self.raw_fd_closed = True
        self.records["rawfdclose"].action_ack = True

    def _ready(self):
        self.ready.set()

    def _start(self):
        self._limit()
        self.start_attempted = True
        return self.thread.start()

    def _write(self):
        try:
            self.entry.run(self.records["driver"])
        except BaseException as exc:
            if self.error is None:
                self.error = exc
        finally:
            self.exited = True

    def _write_body(self):
        try:
            for name in ("mkdir", "create", "fdwrap", "write"):
                if self.revoked or self.entry.incomplete:
                    break
                self.entry.attempt(self.records[name])
                record = self.records[name]
                if record.raw_error is not None or record.capture_error is not None:
                    self.error = record.raw_error if record.raw_error is not None else record.capture_error
                    break
        except BaseException as exc:
            record = self.records["driver"]
            record.raw_error = exc
            self.entry.root(exc, record.phase)
            self.entry.capture(record)
            raise
        finally:
            # Write P is rooted before EACH independent flush/fsync/close M.
            if self.stream is not None:
                for name in ("flush", "fsync", "streamclose"):
                    self.entry.attempt(self.records[name])
                    record = self.records[name]
                    if self.error is None:
                        self.error = record.raw_error if record.raw_error is not None else record.capture_error
            elif self.fd is not None and not self.fd_transfer_ack:
                self.entry.attempt(self.records["rawfdclose"])
            self.entry.attempt(self.records["ready"])

    def revoke(self):
        self.revoked = True
        self.eligible = False

    def prepare(self, scope, deadline):
        self.deadline = deadline
        try:
            return self.entry.run(self.prepare_record)
        except BaseException:
            self.revoke()
            raise

    def _prepare(self):
        scope, deadline = self.scope, self.deadline
        try:
            scope.remaining(deadline)
            self.entry.run(self.records["start"])
            if not self.ready.wait(timeout=scope.remaining(deadline)):
                raise scope._timeout("private report staging")
            self.entry.run(self.records["join"])
            scope.remaining(deadline)
            if self.error is not None:
                raise self.error
            if self.entry.incomplete or not self.stream_closed:
                raise scope.terminal_failure
            if self.revoked or self.path is None:
                raise RuntimeError("private report staging revoked or missing")
            self.eligible = True
            return self
        except BaseException as exc:
            self.prepare_record.raw_error = exc
            self.entry.root(exc, self.prepare_record.phase)
            self.entry.capture(self.prepare_record)
            self.revoke()
            raise

    def _join(self):
        if not self.start_attempted:
            return
        self.thread.join(timeout=self.scope.remaining(self.deadline))
        self.join_return_ack = True
        self.records["join"].action_ack = True
        if self.thread.is_alive():
            raise self.scope._timeout("private report writer shutdown")
        self.joined = True

    def publish(self):
        return self.entry.run(self.publish_record)

    def _publish(self):
        # Controller only. No retry on uncertain/failed rename.
        if self.entry.failed or self.revoked or not self.eligible or self.path is None:
            raise RuntimeError("private report publication revoked or missing")
        self.rename_unknown = True
        if self.exclusive:
            try:
                os.link(self.path, self.destination)
            except FileExistsError:
                self.rename_unknown = False
                raise
            os.unlink(self.path)
        else:
            os.replace(self.path, self.destination)
        self.file_state = "PUBLISHED"
        self.rename_unknown = False
        self.publish_record.action_ack = True  # No replay after rename returned.

    def _unlink(self):
        self._limit()
        if not self._retired():
            raise self.scope.terminal_failure
        Path(self.path).unlink(missing_ok=True)
        self.file_state = "REMOVED"
        self.records["unlink"].action_ack = True

    def discard(self, scope, deadline):
        """Revoke first; remove only this writer's private temp after join."""
        if self.deadline is None:
            self.deadline = deadline
        return self.entry.run(self.discard_record)

    def _discard(self):
        self.revoke()
        self.entry.attempt(self.records["join"])
        if self._retired():
            if self.stream is not None:
                self.entry.attempt(self.records["streamclose"])
            elif self.fd is not None and not self.fd_transfer_ack:
                self.entry.attempt(self.records["rawfdclose"])
            if self.file_state == "PRIVATE":
                self.entry.attempt(self.records["unlink"])

    def cleanup(self):
        if self.deadline is None:
            self.deadline = self.entry.deadline
        self.entry.attempt(self.discard_record)

    def physical_complete(self):
        if self.rename_unknown:
            return False
        if not self._retired():
            return False
        if self.mkdir_attempted and not self.records["mkdir"].action_ack:
            return False
        create = self.records["create"]
        if not self.create_attempted:
            return True
        if self.acquisition is None:
            return False  # Attempted acquisition without affirmative return.
        fd_retired = (self.raw_fd_closed or self.fd_transfer_ack
                      and self.fd_transfer_fd == self.fd and self.stream_closed)
        return fd_retired and self.file_state in ("REMOVED", "PUBLISHED")

    def _retired(self):
        return not self.start_attempted or self.joined


def _policy_checkpoint(scope, path, document, *, failure=False):
    """Only INCOMPLETE public progress, with finite local/terminal staging."""
    if failure:
        raise scope.correction_refusal
    if document["complete"] is not False:
        raise ValueError("policy progress cannot publish complete output")
    if path is None:
        return
    deadline = scope.operation_deadline(30.0)
    stage = _ReportStage(path, document, scope).prepare(scope, deadline)
    scope.check()
    scope.remaining(deadline)
    stage.publish()


@dataclass(frozen=True, slots=True)
class _ControlledSetup:
    inputs: object
    output: object


def benchmark_suite(suite, *, inputs=None, output=None, _publication=None, _private_force=False,
                    _private_setup=None):
    """Run fresh workers, optionally controlling suite-wide observed resources.

    _publication is PRIVATE CLI-only, trusted synchronous/non-reentrant rendering:
    no launches, ownership transfer, reentry or independent lifecycle. SDK uses
    None. Deadline checks cannot preempt callbacks, filesystems or blocking stdout.
    Controlled suites share one process-local custody slot; uncertain physical
    owners, association or journal quarantine it and refuse subsequent controlled
    suites. Exception reachability alone never releases physical custody.
    _private_setup is a trusted internal input adapter, deferred until claim so
    CLI prompt reads and SDK target input copies share the setup boundary.
    """
    if not isinstance(suite, BenchmarkSuite):
        raise TypeError("benchmark_suite requires a BenchmarkSuite")
    if suite.sampling.resource_policy is None:
        return _benchmark_suite(suite, inputs=inputs, output=output)
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    resources = ExecutionResourceScope(suite.sampling.resource_policy)
    return _benchmark_suite(suite, inputs=inputs, output=output, _resources=resources,
                             _publication=_publication, _private_force=_private_force,
                             _private_setup=_private_setup)


def _prepare_suite(suite, inputs, output, *, _private_force=False):
    """Run balanced fresh workers; persist only public specs and commitments.

    ``inputs`` maps case names to private input dictionaries. Completed trials
    checkpoint atomically; interruption never resumes one-use runtime state.
    """
    if not isinstance(suite, BenchmarkSuite):
        raise TypeError("benchmark_suite requires a BenchmarkSuite")
    if inputs is not None and (not isinstance(inputs, Mapping) or len(inputs) > len(suite.cases)
                              or set(inputs) - {c.name for c in suite.cases}):
        raise ValueError("inputs must map declared case names")
    from pllm.runtime.response_execution import preflight_response_inputs as preflight_response
    # First private-input copy and serialization must see owned IDs, never caller lists.
    inputs = {case.name: (preflight_response(case.target.to_spec()["parameters"],
                         {} if inputs is None else inputs.get(case.name, {}))
              if case.target.kind == "response" else inputs[case.name])
               for case in suite.cases if case.target.kind == "response"
               or inputs is not None and case.name in inputs}
    if _requires_exact_response(suite, inputs):
        from pllm.runtime.fss_benchmark_audit import admits_continuation_resource_policy
        if not admits_continuation_resource_policy(suite.sampling, cases=len(suite.cases)):
            raise ValueError("exact FuseFSS response requires the pinned benchmark resource policy")
    if any(not isinstance(v, Mapping) for v in inputs.values()) or len(canonical(inputs)) > 16 << 20:
        raise ValueError("private suite inputs must be bounded mappings")
    if output is not None and _private_force:
        Path(output).unlink(missing_ok=True)
    if output is not None and Path(output).exists():
        raise FileExistsError("benchmark output already exists")
    salt = secrets.token_bytes(32)
    cohort = hashlib.sha256(salt).hexdigest()
    document = {"schema": "pllm.benchmark_run.v1", "suite": suite.to_spec(), "cohort": cohort, "complete": False, "results": []}
    return inputs, salt, cohort, document


def _requires_exact_response(suite, inputs):
    return any(case.target.kind == "response" and "fss_expected_ids" in inputs[case.name]
               for case in suite.cases)


def _benchmark_suite(suite, *, inputs=None, output=None, _resources=None, _publication=None,
                     _private_force=False, _private_setup=None):
    """Balanced fresh workers; controlled setup begins inside terminal boundary."""
    if not isinstance(suite, BenchmarkSuite):
        raise TypeError("benchmark_suite requires a BenchmarkSuite")
    if _resources is not None:
        _resources._claim_entry()  # Pre-owner refusal, before controlled setup.
    document = None
    preparing = True
    success_only = False
    if _resources is None:
        inputs, salt, cohort, document = _prepare_suite(suite, inputs, output)
        builds = {python: inspect_build(BuildRef(python)) for python in dict.fromkeys(c.build.python for c in suite.cases)}
        _checkpoint(output, document)
    try:
        if _resources is not None:
            _resources._scopefull.render_required = _publication is not None
            # Baseline and monitor cover declaration, prompt acquisition, output
            # checks/force unlink and all private preparation, inside this guard.
            _resources.start()
            if _private_setup is not None:
                setup = _resources._action(_resources._scopefull.records["input_adapter"],
                    lambda: _private_setup(_resources._scopefull))
                if type(setup) is _ControlledSetup:
                    inputs, output = setup.inputs, setup.output
                else:
                    inputs = setup
            _resources._scopefull.output = output
            _resources._scopefull.setup_action = lambda: _prepare_suite(
                suite, inputs, output, _private_force=_private_force)
            inputs, salt, cohort, document = _resources._scopefull.run(
                _resources._scopefull.records["setup"])
            success_only = _requires_exact_response(suite, inputs)
            preparing = False
            builds = {python: inspect_build(BuildRef(python), _resources=_resources)
                      for python in dict.fromkeys(c.build.python for c in suite.cases)}
            document["resource_policy"] = _resources.diagnostics()
            if not success_only:
                _policy_checkpoint(_resources, output, document)
        preparing = False
        for rep in range(suite.sampling.processes):
            cases = list(suite.cases)
            if suite.sampling.order == "balanced":
                offset = (rep // 2) % len(cases)
                cases = cases[offset:] + cases[:offset]
                if rep % 2:
                    cases.reverse()
            for case in cases:
                if _resources is not None:
                    _resources.observe()
                build = builds[case.build.python]
                if case.build.expected_digest is not None and build["digest"] != case.build.expected_digest:
                    payload = {"status": "blocked", "failure_code": "build_mismatch"}
                elif _resources is None:
                    with tempfile.TemporaryDirectory(prefix="pllm-benchmark-") as folder:
                        try:
                            options = {} if _resources is None else {"_resources": _resources}
                            private = inputs.get(case.name, {})
                            payload = _execute(case, suite.sampling,
                                private if case.target.kind == "response" else dict(private),
                                salt, Path(folder), **options)
                        except KeyboardInterrupt as interrupted:
                            try:
                                payload = {"status": "cancelled", "failure_code": "cancelled"}
                                document["results"].append(_result(case, suite, rep, cohort, build, payload).to_dict())
                            except BaseException as secondary:
                                try:
                                    interrupted.add_note(f"cancelled result recording failed: {type(secondary).__name__}")
                                except BaseException:
                                    pass
                            raise
                else:
                    owner = _DirectoryEpisode(_resources, case, suite.sampling,
                                              inputs.get(case.name, {}), salt)
                    payload = owner.execute()
                document["results"].append(_result(case, suite, rep, cohort, build, payload).to_dict())
                if _resources is not None:
                    _resources.observe()
                    document["resource_policy"] = _resources.diagnostics()
                if _resources is None:
                    _checkpoint(output, document)
                elif not success_only:
                    _policy_checkpoint(_resources, output, document)
        # Editable installs can mutate during a run. Such trials remain evidence,
        # but never become completed measurements attributed to a stale lock.
        for python, before in builds.items():
            options = {} if _resources is None else {"_resources": _resources}
            after = inspect_build(BuildRef(python), **options)
            if after["digest"] != before["digest"]:
                for row in document["results"]:
                    if row["execution"]["case"]["build"]["python"] == python:
                        row["status"] = "failed"
                        row["execution"]["failure_code"] = "build_changed_during_run"
        if _resources is not None:
            # ONE terminal 30s begins before retirement/staging, not during
            # initial ordinary inspection retirement. Snapshot explicitly
            # precedes the final monitor observation/shutdown extrema.
            _resources.begin_terminal()
            _resources._scopefull.run(_resources._scopefull.records["retire"])
            document["resource_policy"] = _resources.freeze_diagnostics()
            document["complete"] = True
            result = _resources._action(_resources._scopefull.records["result"],
                lambda: BenchmarkRun(document))  # Immutable validation BEFORE decision.
            deadline = _resources.operation_deadline(30.0)
            _resources.remaining(deadline)
            if success_only and any(row["status"] != "completed" for row in document["results"]):
                output = _resources._scopefull.output = None
            stage = None
            if output is not None:
                writer = (_ReportStage(output, document, _resources, exclusive=True) if success_only
                          else _ReportStage(output, document, _resources))
                stage = writer.prepare(_resources, deadline)
            _resources.publication_eligible(publication=stage)
            # Sole final file publication. Scope remains the only owner through
            # ordinary CLI rendering/flush and the post-publication barrier.
            if stage is not None and not success_only:
                stage.publish()
            _resources.remaining(deadline)
            _resources.check()
            if _publication is not None:
                _resources._action(_resources._scopefull.records["render"],
                    lambda: _publication(result, lambda: _resources.remaining(deadline)))
            _resources.remaining(deadline)
            _resources.finish(publication=stage)
            if stage is not None and success_only:
                # Stage under supervision; expose the exact result only after
                # the final fresh sample and an observed monitor join.
                _resources.remaining(deadline)
                stage.publish()
            _resources._success_handoff()
            return result
        document["complete"] = True
        result = BenchmarkRun(document)
        _checkpoint(output, document)
        return result
    except BaseException as exc:
        if _resources is not None:
            # FIRST raw P is immutable; outer wrappers/cleanup never replace it.
            _resources._root_primary(exc, "setup" if preparing else "execution")
            _resources.terminal_error = exc
            preserve = (exc is _resources.terminal_failure and _resources._scopefull.primaryraw is exc
                        or isinstance(exc, (KeyboardInterrupt, SystemExit, asyncio.CancelledError))
                        or preparing and isinstance(exc, Exception))
            entry = _resources._scopefull
            delivery = exc if preserve else entry.primaryraw
            entry.fail(delivery, delivering_original=True, outward=exc)
            if preserve:
                raise  # EXACT original cancellation or business preparation error.
            raise _resources.terminal_failure from delivery
        raise
    finally:
        if _resources is None and document is not None and not document["complete"]:
            primary = sys.exception()
            try:
                _checkpoint(output, document)
            except BaseException as cleanup:
                if primary is None:
                    raise
                try:
                    primary.add_note(f"incomplete checkpoint failed: {type(cleanup).__name__}")
                except BaseException:
                    pass


def benchmark_target(target, *, sampling=Sampling(), build=BuildRef(), budgets=(), inputs=None, output=None):
    if not isinstance(target, BenchmarkTarget):
        raise TypeError("benchmark_target requires a BenchmarkTarget")
    if sampling.resource_policy is not None:
        return benchmark_suite(BenchmarkSuite((BenchmarkCase("target", target, build, budgets),), sampling),
            output=output, _private_setup=lambda entry=None: {
                "target": (inputs or {}) if target.kind == "response" else dict(inputs or {})})
    if target.kind == "response":
        from pllm.runtime.response_execution import preflight_response_inputs as preflight_response
        inputs = preflight_response(target.to_spec()["parameters"], inputs or {})
    return benchmark_suite(BenchmarkSuite((BenchmarkCase("target", target, build, budgets),), sampling),
                           inputs={"target": inputs if target.kind == "response" else dict(inputs or {})}, output=output)
