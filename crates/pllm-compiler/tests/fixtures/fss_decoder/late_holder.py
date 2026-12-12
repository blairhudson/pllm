"""Test-only FuseFSS late-holder arm; never selected by the ordinary launcher."""

import asyncio
from contextlib import ExitStack
import hashlib
from pathlib import Path
import sys
import time
from unittest.mock import patch


CASE = "pinned-literal-1-plus-2"
DETAIL = "fss_late_holder_refusal"
WITNESS = {
    "collector_rejected_replacement": True,
    "client_preserved_parser_failure": True,
    "channels_retired": True,
    "providers_retired": True,
    "no_sdk_result": True,
}
NOT_RUN = {"kind": "none", "outcome": "not_run", "checked_values": 0}


def _sampling_matches(sampling):
    from pllm.runtime.fss_benchmark_audit import trained_resource_policy

    return (sampling.processes, sampling.repetitions, sampling.warmups,
            sampling.memory_bytes, sampling.resource_policy) == (
                1, 1, 0, 8 << 30, trained_resource_policy())


class _WorkerFault:
    """One measurement, one peer owner, two collector tasks, one replacement."""

    def __init__(self):
        self.client = self.attempt = self.peers = self.binding = None
        self.owner = self.parser_error = self.a_ready = None
        self.tasks = {}
        self.arrived = set()
        self.replaced = self.propagated = self.client_failed = self.failed_record = False
        self.invalid = False

    def hooks(self, stack):
        from pllm.runtime import benchmark_cli, fss_transport
        from pllm.runtime.dashboard import DashboardRuntime
        from pllm.runtime.fss_client import FssClient

        for obj, name, wrapper in (
            (FssClient, "_execute", self.execute),
            (FssClient, "_validate_result", self.validate),
            (fss_transport, "_finish_receipts", self.collect),
            (fss_transport, "_receipt", self.parse),
            (fss_transport._Peers, "_post", self.post),
            (DashboardRuntime, "_finish_run", self.finish_run),
            (benchmark_cli._BenchmarkCleanupOwner, "_resume_cleanup", self.cleanup),
        ):
            original = getattr(obj, name)

            def hooked(*args, original=original, wrapper=wrapper, **kwargs):
                return wrapper(original, *args, **kwargs)

            stack.enter_context(patch.object(obj, name, hooked))

    def validate(self, original, client, *args):
        if client is self.client:
            self.invalid = True
        return original(client, *args)

    def finish_run(self, original, runtime, capture, status, error):
        result = original(runtime, capture, status, error)
        if self.client is not None and runtime._client._core is self.client:
            self.failed_record = (status == "failed" and capture.window_retired
                                  and not capture.token_usage_authoritative
                                  and runtime.history._has_failed_run(capture.run_id))
        return result

    def execute(self, original, client, source, ids, count, attempt):
        from pllm.runtime.fss_benchmark_audit import CHECKED_ENERGY, active_exact_check

        exact = active_exact_check.get()
        if (self.client is not None or client._active is not attempt
                or client._capacity != "decoder" or len(ids) != 1 or count != 2
                or exact is None or exact.numeric_profile != CHECKED_ENERGY or exact.program_pins is None
                or client.records or client.audit.generation_completed_responses
                or client.audit.generation_output_tokens):
            self.invalid = True
            return original(client, source, ids, count, attempt)
        self.client, self.attempt = client, attempt
        try:
            return original(client, source, ids, count, attempt)
        except BaseException as error:
            marker = attempt._diagnostic_boundary
            self.client_failed = (self.propagated and error is self.parser_error
                                  and attempt._diagnostic_failed and marker is not None
                                  and marker[:3] == ("worker_b", "finish", "failed"))
            raise

    def collect(self, original, peers, boundary, failure, **options):
        from pllm.runtime.fss_protocol import ROLES

        if (self.attempt is not None and peers.cancelled is self.attempt
                and peers.namespace == "fss" and peers.roles == ROLES
                and options == {"capacity": "decoder"}):
            if self.peers is not None or peers.live != [True, True, False]:
                self.invalid = True
            else:
                self.peers = peers
                self.binding = peers.request_id, peers.io.loop
        try:
            return original(peers, boundary, failure, **options)
        except BaseException as error:
            if peers is self.peers:
                self.propagated = self.replaced and error is self.parser_error
            raise

    async def post(self, original, peers, index, action, body, *, phase, limit,
                   timeout, expected=None):
        from pllm.runtime import fss_protocol
        from pllm.runtime.client import ProtocolError

        options = dict(phase=phase, limit=limit, timeout=timeout, expected=expected)
        if peers is not self.peers or index not in (0, 1) or action != "finish":
            return await original(peers, index, action, body, **options)
        task = asyncio.current_task()
        if (index in self.tasks or phase != "online" or body != b""
                or limit != fss_protocol.CONTROL_LIMIT or expected is not None
                or task is None or self.binding != (peers.request_id, asyncio.get_running_loop())):
            self.invalid = True
            return await original(peers, index, action, body, **options)
        self.tasks[index] = task
        if self.a_ready is None:
            self.a_ready = asyncio.Event()
        raw = await original(peers, index, action, body, **options)
        self.arrived.add(index)
        if index == 0:
            return raw
        async with asyncio.timeout(max(0, peers.deadline - time.monotonic())):
            await self.a_ready.wait()
        peers.check()
        if self.invalid or self.arrived != {0, 1} or peers.live != [False, True, False]:
            raise ProtocolError("late-holder injection prerequisites differ")
        # Validate genuine B with the saved parser, outside the witness hook.
        self.original_receipt(raw, "worker_b", capacity="decoder")
        del raw
        self.replaced = True
        return fss_protocol.pack({})

    def parse(self, original, raw, role, *, capacity="capsule"):
        from pllm.runtime.client import ProtocolError

        if self.peers is None or capacity != "decoder" or role not in ("worker_a", "worker_b"):
            return original(raw, role, capacity=capacity)
        try:
            task = asyncio.current_task()
        except RuntimeError:
            task = None
        index = 0 if role == "worker_a" else 1
        if task is None or task is not self.tasks.get(index):
            return original(raw, role, capacity=capacity)
        try:
            result = original(raw, role, capacity=capacity)
        except ProtocolError as error:
            if (index == 1 and self.replaced and self.parser_error is None
                    and str(error) == "FuseFSS completion envelope differs"):
                self.parser_error = error
            raise
        if index == 0:
            # The collector clears live[0] synchronously before B can resume.
            self.a_ready.set()
        else:
            self.invalid = True
        return result

    def cleanup(self, original, owner):
        if self.client is not None and getattr(owner.runtime, "_client", None) is not None:
            if owner.runtime._client._core is self.client:
                if self.owner is not None and self.owner is not owner:
                    self.invalid = True
                self.owner = owner
        return original(owner)

    def witnessed(self, measurement):
        from pllm.runtime.fss_protocol import ROLES

        peers, client, owner = self.peers, self.client, self.owner
        if self.invalid or not self.client_failed or not self.failed_record or owner is None:
            return False
        if (not peers._close_succeeded or peers.io.thread.is_alive()
                or peers.io._fss_finish_pending or client._completed_program is not None
                or client.records or client.audit.generation_completed_responses
                or client.audit.generation_output_tokens or client._active is not None
                or self.attempt.response_id is not None
                or measurement.samples or measurement.oracle != NOT_RUN
                or {"report", "fss_exact_continuation"} & measurement.details.keys()):
            return False
        # The operation already failed. The same owner records subsequent
        # housekeeping separately, even when it preserves that primary error.
        if (not owner.cleanup_complete or not owner.handle._physically_retired
                or not owner.sampler_retired
                or any(out.error is not None and out is not owner.escaped_outcome
                       for out in owner.failures)
                or owner.recovery_history):
            return False
        runtime = owner.runtime
        guard = runtime._memory_guard
        if guard is not None and guard.error is not None:
            return False
        report = runtime.owned_provider_retirement
        return (report["available"] is True and report["observation_complete"] is True
                and report["configured_roles"] == list(ROLES)
                and report["topology_close_outcome"] == "completed"
                and report["dashboard_topology_close_outcome"] == "completed"
                and sorted(row["roles"] for row in report["owners"]) == sorted([role] for role in ROLES)
                and all(row["initialized"] is True and row["state"] == "retired"
                        and row["returncode"] == 0 and row["observation_kind"] in {"wait", "poll"}
                        for row in report["owners"]))


def _execute_fault(original, target, measurement, target_digest):
    from pllm.runtime import fss_transport

    if (target.kind != "response" or target.digest != target_digest
            or not _sampling_matches(measurement.sampling)):
        raise ValueError("late-holder worker target differs")
    fault = _WorkerFault()
    fault.original_receipt = fss_transport._receipt
    with ExitStack() as stack:
        fault.hooks(stack)
        try:
            return original(target, measurement)
        except Exception:
            # Observations cannot replace the benchmark's primary exception.
            try:
                if fault.witnessed(measurement):
                    measurement.details[DETAIL] = dict(WITNESS)
            except Exception:
                pass
            raise
        finally:
            fault.tasks.clear()
            fault.parser_error = fault.a_ready = None


def _launch_adapter(execute, case, sampling, inputs, salt, directory, resources, *,
                    interpreter, bootstrap, operands, reviewed_target):
    from pllm.metrics import BenchmarkTarget
    from pllm.metrics import benchmark_runner

    if case.name != CASE:
        return execute(case, sampling, inputs, salt, directory, resources)
    if (not _sampling_matches(sampling) or benchmark_runner._interpreter(case.build.python) != interpreter
            or case.target.digest != reviewed_target.digest):
        raise ValueError("late-holder controller target differs")
    target_digest = BenchmarkTarget.from_spec(benchmark_runner._response_dispatch_spec(case, inputs)).digest
    launch = resources.launch
    replaced = False

    def intercepted(factory, argv, *args, **kwargs):
        nonlocal replaced
        if argv == [interpreter, "-I", "-m", "pllm._benchmark_worker"]:
            if replaced:
                raise ValueError("late-holder bootstrap is one-use")
            replaced = True
            argv = [interpreter, "-I", bootstrap, *operands, target_digest]
        return launch(factory, argv, *args, **kwargs)

    with patch.object(resources, "launch", intercepted):
        payload = execute(case, sampling, inputs, salt, directory, resources)
    if not replaced:
        raise ValueError("late-holder worker launch missing")
    return payload


def _require_qualified(document, output, scratch):
    # Suite completion is final resource retirement/ACK, not SDK success.
    row, = document["results"]
    resource = document["resource_policy"]
    execution = row["execution"]
    details = execution["details"]
    witness = details.get(DETAIL)
    if (document["complete"] is not True or resource["first_failure"] is not None
            or resource["cleanup_errors"] or row["status"] != "failed"
            or execution["failure_code"] != "target_execution_failed"
            or execution["oracle"] != NOT_RUN or row["samples"]
            or {"report", "fss_exact_continuation"} & details.keys()
            or type(witness) is not dict or witness.keys() != WITNESS.keys()
            or any(value is not True for value in witness.values())
            or any(output.parent.iterdir()) or any(scratch.iterdir())):
        raise ValueError("late-holder refusal unqualified")


def run(*, timeout, output, scratch, environment, wheel, wheel_digest,
        bootstrap_digest, verifier_digest):
    """Run a separately authorized fault arm; only return on qualification."""
    import os
    import tempfile
    from examples.papers.fusefss import qwen_checked_energy_tensor_private_feedback
    from examples.papers.fusefss_qwen_minimal import benchmark_private_feedback
    from pllm.metrics import BenchmarkTarget, Scenario, benchmark_runner

    output = Path(output).absolute()
    scratch = Path(scratch).resolve(strict=True)
    environment = Path(environment).resolve(strict=True)
    wheel = Path(wheel).resolve(strict=True)
    interpreter = str(environment / "bin/python")
    if (sys.executable != interpreter or any(output.parent.iterdir()) or any(scratch.iterdir())
            or Path(os.environ["TMPDIR"]) != scratch or Path(tempfile.gettempdir()).resolve() != scratch):
        raise ValueError("late-holder preflight differs")
    bootstrap = Path(__file__).resolve()
    with bootstrap.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != bootstrap_digest:
            raise ValueError("late-holder bootstrap digest differs")
    target = BenchmarkTarget.response(qwen_checked_energy_tensor_private_feedback(),
        scenario=Scenario.cold(max_output_tokens=2), backend="native", local_dispatch=True,
        expected_input_tokens=1, expected_output_tokens=2)
    execute = benchmark_runner._execute_with_resources
    invoked = False

    def fault(case, *args):
        nonlocal invoked
        if case.name == CASE:
            if invoked:
                raise ValueError("late-holder measurement is one-use")
            invoked = True
        return _launch_adapter(execute, case, *args, interpreter=interpreter,
                               bootstrap=str(bootstrap), reviewed_target=target,
                               operands=[str(environment), str(wheel), wheel_digest, verifier_digest])

    prepare = benchmark_runner._ReportStage.prepare

    def refuse_staging(stage, *args, **kwargs):
        if stage.destination == output:
            raise ValueError("late-holder fault reached success report staging")
        return prepare(stage, *args, **kwargs)

    with (patch.object(benchmark_runner, "_execute_with_resources", fault),
          patch.object(benchmark_runner._ReportStage, "prepare", refuse_staging)):
        result = benchmark_private_feedback(timeout=timeout, output=output, checked_energy=True)
    if not invoked:
        raise ValueError("late-holder measurement missing")
    _require_qualified(result.to_dict(), output, scratch)


def _bootstrap(args):
    environment, wheel, wheel_digest, verifier_digest, target_digest = args
    fixture = Path(__file__).resolve().parent
    verifier = fixture / "run_publisher_header.py"
    with verifier.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != verifier_digest:
            raise ValueError("late-holder verifier digest differs")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(fixture))
    from run_publisher_header import ExactWheelImports

    sys.meta_path.insert(0, ExactWheelImports(Path(environment), Path(wheel), wheel_digest))
    from pllm import _benchmark_worker, _native  # noqa: F401
    from pllm.runtime import benchmark_targets

    original = benchmark_targets.execute_target
    with patch.object(benchmark_targets, "execute_target",
                      lambda target, m: _execute_fault(original, target, m, target_digest)):
        _benchmark_worker.main()


if __name__ == "__main__":
    _bootstrap(sys.argv[1:])
