"""Non-interactive benchmark dispatch and loopback orchestration for the CLI."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import secrets
import signal
import socket
import statistics
import threading
import time
import webbrowser
from collections.abc import Callable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx
import uvicorn

if TYPE_CHECKING:
    from argparse import Namespace
    from pllm._benchmark_contract import BenchmarkSuite
    from pllm.configuration import Experiment


REPORT_SCHEMA = "pllm.loopback_benchmark.v1"
_PROMPT_IDS_MAX_BYTES = 16 << 10


def _token_json_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON field")
        value[key] = item
    return value


def _token_json_constant(_):
    raise ValueError("nonfinite JSON number")


def _read_suite_prompt_ids(stream, suite, parameters):
    from pllm._cli.errors import ResolutionError
    from .response_execution import preflight_response_inputs

    raw = stream.read(_PROMPT_IDS_MAX_BYTES + 1)
    if len(raw) <= _PROMPT_IDS_MAX_BYTES:
        try:
            value = json.loads(raw.decode("utf-8"), object_pairs_hook=_token_json_object,
                               parse_constant=_token_json_constant)
            if type(value) is dict:
                return {case.name: preflight_response_inputs(p, {"prompt": value})
                        for case, p in zip(suite.cases, parameters, strict=True)}
        except (ValueError, TypeError, RecursionError):
            pass
    # Keep parser exceptions, document and token values off the public error.
    raise ResolutionError("BENCHMARK_PROMPT_IDS", "invalid bounded token IDs prompt file")


def _suite_prompt_ids_eligible(parameters):
    """Refuse incompatible declarations without opening any input or model file."""
    from .response_execution import _normalize_token_response_experiment

    for p in parameters:
        scenario = p["scenario"]
        if (p["backend"] != "native" or p.get("local_dispatch") is not True
                or scenario["kind"] == "sequence" or p.get("concurrent_requests", 1) != 1):
            return False
        try:
            experiment = _normalize_token_response_experiment(p["model"])
        except (ValueError, TypeError, RecursionError):
            return False
        if (scenario["count"] > experiment.budget.requests
                or scenario["max_output_tokens"] > experiment.budget.max_new_tokens):
            return False
    return True


def _check_suite_prompt_ids_output(path, output):
    """Detect aliases at setup time for trusted local paths, not concurrent replacement."""
    from pllm._cli.errors import LocalIOError, ResolutionError

    try:
        resolved_output = output.resolve()
        same = path.resolve(strict=True) == resolved_output
        if not same:
            original = path.stat()
            try:
                destination = output.stat()
            except FileNotFoundError:
                # Missing parents may be created by publication. Check the
                # canonical spelling too before treating it as a new output.
                try:
                    destination = resolved_output.stat()
                except FileNotFoundError:
                    return
            same = (original.st_dev, original.st_ino) == (destination.st_dev, destination.st_ino)
    except (OSError, RuntimeError, ValueError):
        pass
    else:
        if same:
            raise ResolutionError("BENCHMARK_PROMPT_IDS_OUTPUT", "suite token IDs prompt and output must be separate")
        return
    raise LocalIOError("BENCHMARK_PROMPT_IDS_OUTPUT", "cannot verify suite token IDs prompt and output are separate")


def _suite_prompt_ids_paths(path, output):
    from pllm._cli.errors import LocalIOError

    try:
        path = path.expanduser()
    except RuntimeError:
        pass
    else:
        if output is not None:
            try:
                output = output.expanduser()
            except RuntimeError:
                raise LocalIOError("BENCHMARK_PROMPT_IDS_OUTPUT",
                                   "cannot verify suite token IDs prompt and output are separate") from None
            _check_suite_prompt_ids_output(path, output)
        return path, output
    raise LocalIOError("BENCHMARK_PROMPT_IDS_READ", "cannot read suite token IDs prompt file")


def _forward_suite_inputs(suite, args):
    """Keep private JSON out of public suite declarations and dry-run output."""
    from pllm._cli.errors import LocalIOError, ResolutionError
    from .forward_inputs import read_forward_inputs, inspect_forward_inputs

    path = getattr(args, "input_file", None)
    if path is None:
        raise ResolutionError("BENCHMARK_FORWARD_INPUTS", "forward suites require --input-file")
    try:
        value = read_forward_inputs(path.expanduser())
        for case in suite.cases:
            maximum = case.target.to_spec()["parameters"]["model"]["experiment"]["budget"]["max_input_tokens"]
            inspect_forward_inputs(value, maximum=maximum,
                domains={name: 1 << 63 for name in ("tokens", "positions", "segments")})
    except OSError as exc:
        raise LocalIOError("BENCHMARK_INPUT_READ", "cannot read forward input file") from exc
    except (ValueError, TypeError, RecursionError) as exc:
        raise ResolutionError("BENCHMARK_FORWARD_INPUTS", "invalid bounded forward input file") from exc
    private = {"schema_version": "pllm.forward_inputs.v1", "tokens": value.tokens}
    private.update({name: getattr(value, name) for name in ("positions", "segments", "attention_mask")
                    if getattr(value, name) is not None})
    return {case.name: private for case in suite.cases}


def _forward_suite_preflight(suite, args, output_format, output):
    from pllm.configuration import Experiment
    from pllm._cli.errors import LocalIOError, ResolutionError
    from pllm._cli.output import emit_machine
    from .benchmark_memory import BenchmarkMemoryError, benchmark_memory

    reports = {}
    for case in suite.cases:
        model = case.target.to_spec()["parameters"]["model"]
        experiment = Experiment.from_spec(model["experiment"]).with_params(pipeline__profile=model["profile"])
        try:
            reports[case.name] = benchmark_memory(experiment,
                memory_budget_bytes=suite.sampling.memory_bytes)
        except BenchmarkMemoryError as exc:
            raise ResolutionError("BENCHMARK_FORWARD_PREFLIGHT", str(exc)) from exc
    data = {"preflight_only": True, "execution_admitted": False,
        "numerical_finite_validated": False, "performance_measured": False,
        "suite": suite.to_spec(), "memory": reports}
    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("w" if args.force else "x", encoding="utf-8") as sink:
                json.dump(data, sink, sort_keys=True, allow_nan=False)
                sink.write("\n")
        except OSError as exc:
            raise LocalIOError("OUTPUT_WRITE", "cannot write forward preflight report") from exc
    if output_format == "human":
        for name, report in reports.items():
            print(f"{name}: descriptive host reservation {'admitted' if report['admitted'] else 'blocked'}; "
                  "no coefficient materialization, finite validation, execution admission, or performance measurement")
    else:
        emit_machine("benchmark.run", data, output_format)


def run_suite_factory_cli(suite: BenchmarkSuite, args: Namespace, output_format: str, dry_run: bool) -> None:
    """Dispatch a declared suite intact to the ordinary isolated suite engine.

    CLI defaults are legacy Experiment defaults, not suite overrides. Explicit
    values must match every case; no flattening, resampling or model resolution
    occurs in this controller. Private prompts are sent only through engine inputs.

    Ordinary invocation: ``pllm benchmark run --experiment campaign.py:campaign
    --factory --trust-python --prompt-file prompt.txt --output target/run.json``.
    Bind required build/memory arguments in that normal zero-argument factory;
    legacy CLI defaults cannot supply or change them. Output uses the public
    ``pllm.benchmark_run.v1`` schema, not the legacy loopback/WAN report schema.
    """
    from pllm._benchmark_contract import BenchmarkSuite
    from pllm._cli.errors import LocalIOError, ResolutionError
    from pllm._cli.output import emit_machine
    from pllm.metrics import benchmark_suite
    from .benchmark_context import validate_context

    if type(suite) is not BenchmarkSuite:
        raise TypeError("suite factory must produce a BenchmarkSuite")
    responses = all(case.target.kind == "response" for case in suite.cases)
    forwards = all(case.target.kind == "forward" for case in suite.cases)
    prompt_ids_file = getattr(args, "prompt_ids_file", None)
    controlled = suite.sampling.resource_policy is not None
    controlled_run = controlled and not dry_run and not (forwards and getattr(args, "preflight_only", False))
    parameters = inputs = output = None

    def prepare_declaration():
        parameters = [case.target.to_spec()["parameters"] for case in suite.cases]
        if any(case.target.kind == "forward" for case in suite.cases) and not forwards:
            raise ResolutionError("BENCHMARK_SUITE_INPUTS", "CLI forward suites must contain only forward targets")
        explicit = set(getattr(args, "benchmark_explicit_options", ()))
        common = {"warmups": suite.sampling.warmups, "repetitions": suite.sampling.repetitions,
                  "timeout": suite.sampling.timeout_seconds}
        if responses:
            common["temperature"] = 0
            for option, field in (("max_output_tokens", "scenario"), ("backend", "backend")):
                values = [p[field]["max_output_tokens"] if field == "scenario" else p.get(field) for p in parameters]
                if all(value == values[0] for value in values):
                    common[option] = values[0]
        allowed = {"output", "input_file"} if forwards else {"output", "prompt", "prompt_file"}
        allowed.add("prompt_ids_file")
        if forwards:
            allowed.add("preflight_only")
        conflicts = explicit - allowed - common.keys()
        conflicts.update(key for key in explicit & common.keys() if getattr(args, key) != common[key])
        conflicts.update(key for key in (
            "compare_feasible", "capture_output_digest", "compare_kernels", "isolate_candidates",
            "docker", "wan", "wan_estimate", "show_dashboard", "wan_party", "tiny",
        ) if getattr(args, key, None))
        if not forwards and getattr(args, "preflight_only", False):
            conflicts.add("preflight_only")
        if not forwards and getattr(args, "input_file", None) is not None:
            conflicts.add("input_file")
        if getattr(args, "benchmark_model_override", False):
            conflicts.add("model")
        if not responses and explicit & {"prompt", "prompt_file"}:
            conflicts.add("prompt")
        if prompt_ids_file is not None:
            conflicts.update(key for key in ("input_file", "preflight_only", "prompt_file",
                                             "warmup_prompt_file", "prompt_sequence_file")
                             if getattr(args, key, None))
            conflicts.update(explicit & {"prompt"})
        if conflicts:
            raise ResolutionError("BENCHMARK_SUITE_OVERRIDE", "declare suite options in the factory; conflicting CLI options: "
                                  + ", ".join(sorted(key.replace("_", "-") for key in conflicts)))
        if prompt_ids_file is not None and (not responses or not _suite_prompt_ids_eligible(parameters)):
            raise ResolutionError("BENCHMARK_SUITE_INPUTS",
                                  "--prompt-ids-file requires native local non-sequence response cases with inline Experiments")
        return parameters

    if not controlled_run:
        parameters = prepare_declaration()

    def prepare_inputs(entry=None):
        nonlocal output
        if responses:
            if prompt_ids_file is not None:
                path, output = _suite_prompt_ids_paths(prompt_ids_file, args.output)

                def open_ids():
                    return path.open("rb")

                def read_ids(stream):
                    return _read_suite_prompt_ids(stream, suite, parameters)

                try:
                    if entry is not None:
                        return _controlled_suite_prompt(entry, open_ids, read_ids)
                    with open_ids() as source:
                        return read_ids(source)
                except OSError:
                    pass
                raise LocalIOError("BENCHMARK_PROMPT_IDS_READ", "cannot read suite token IDs prompt file")
            if any(p["scenario"]["kind"] == "sequence" for p in parameters):
                raise ResolutionError("BENCHMARK_SUITE_INPUTS", "sequence suites require explicit per-case SDK inputs")
            try:
                prompt = args.prompt
                if entry is not None:
                    def read_text(stream):
                        return validate_context(prompt if stream is None else stream.read(16385).decode("utf-8"))

                    def open_text():
                        return args.prompt_file.expanduser().open("rb")

                    prompt = _controlled_suite_prompt(entry, open_text if args.prompt_file is not None else None, read_text)
                elif args.prompt_file is not None:
                    with args.prompt_file.expanduser().open("rb") as source:
                        prompt = source.read(16385).decode("utf-8")
                if entry is None:
                    prompt = validate_context(prompt)
            except OSError as exc:
                raise LocalIOError("BENCHMARK_PROMPT_READ", "cannot read suite prompt file") from exc
            except (ValueError, UnicodeError) as exc:
                raise ResolutionError("BENCHMARK_PROMPT", "suite prompt must contain 1 to 16384 UTF-8 bytes") from exc
            return {case.name: {"prompt": prompt} for case in suite.cases}
        if forwards:
            return _forward_suite_inputs(suite, args)
        return None

    if not controlled_run:
        inputs = prepare_inputs()
        if prompt_ids_file is None:
            output = args.output.expanduser() if args.output is not None else None
    if not controlled_run and output is not None and output.exists() and not args.force:
        raise LocalIOError("OUTPUT_EXISTS", f"output already exists; use --force to replace it: {output}")
    if dry_run:
        data = {"dry_run": True, "suite": suite.to_spec(), "output": str(output) if output else None,
                "report_schema": "pllm.benchmark_run.v1"}
        if output_format == "human":
            print(f"Would run {len(suite.cases)} suite cases in one isolated cohort")
        else:
            emit_machine("benchmark.run", data, output_format)
        return
    if forwards and getattr(args, "preflight_only", False):
        _forward_suite_preflight(suite, args, output_format, output)
        return
    def render(run):
        report = run.to_dict()  # Ordinary public projection, never a live scope.
        if output_format == "human":
            print(f"Recorded {len(report['results'])} trials in suite cohort {report['cohort']}")
            for row in report["results"]:
                print(f"{row['execution']['case']['name']}: {row['status']}")
            print("No ranking inferred; use BenchmarkRun.compare with a matched metric contract")
            if output is not None:
                print(f"Wrote {output}")
        else:
            emit_machine("benchmark.run", {"output": str(output) if output else None, "report": report}, output_format)

    def publish(run, remaining):
        # PRIVATE trusted synchronous/non-reentrant CLI renderer. No launches,
        # ownership transfers or independent lifecycle; blocking output cannot
        # be preempted by the scope's cooperative deadline checks.
        import sys
        render(run)
        remaining()
        sys.stdout.flush()  # Still inside the runner's sole resource lifetime.

    def controlled_setup(entry):
        from pllm.metrics.benchmark_runner import _ControlledSetup
        nonlocal parameters, output
        parameters = prepare_declaration()
        if prompt_ids_file is None:
            output = args.output.expanduser() if args.output is not None else None
        inputs = prepare_inputs(entry)
        return _ControlledSetup(inputs, output)

    try:
        if not controlled and output is not None and args.force:
            output.unlink(missing_ok=True)
        if controlled:
            benchmark_suite(suite, output=output, _publication=publish,
                _private_force=args.force, _private_setup=controlled_setup)
        else:
            run = benchmark_suite(suite, inputs=inputs, output=output)
    except OSError as exc:
        raise LocalIOError("OUTPUT_WRITE", "cannot write suite checkpoint") from exc
    if not controlled:
        render(run)


def _controlled_suite_prompt(entry, open_stream, body_action):
    """Use caller's exact entry capability; no global input/recovery service."""
    acquire = entry.records["prompt_acquire"]
    body = entry.records["prompt_body"]
    close = entry.records["prompt_close"]

    def acquire_stream():
        stream = open_stream()
        entry.prompt_stream = stream  # BEFORE return/carrier allocation.
        acquire.raw_value, acquire.action_ack = stream, True
        return stream

    acquire.bind(acquire_stream)
    body.bind(lambda: body_action(entry.prompt_stream if open_stream is not None else None))
    try:
        if open_stream is not None:
            entry.run(acquire)
        value = entry.run(body)
    except BaseException:
        # Original body/acquisition S already rooted/captured. Independent close
        # M cannot replace cancellation identity or legacy validation wrappers.
        entry.attempt(close)
        raise
    entry.run(close)
    return value


def accounted_benchmark_body_totals(accounting: Mapping[str, Any]) -> dict[str, int | None]:
    """Charge covered startup once plus ordered windows; missing phases stay unknown."""
    startup = accounting.get("startup")
    windows = [*accounting.get("warmups", []), *accounting.get("runs", [])]
    rows = [startup, *windows]
    from .topology_accounting import accounting_coverage_identity
    complete = accounting_coverage_identity(accounting) is not None and bool(windows) and all(
        type(row) is dict
        and row.get("tracked_body_counter_set_present") is True
        and type(row.get("all_link_serialized_body_bytes")) is int
        and row["all_link_serialized_body_bytes"] >= 0
        for row in rows
    )
    return {
        "total_accounted_benchmark_body_bytes": sum(
            row["all_link_serialized_body_bytes"] for row in rows
        )
        if complete
        else None,
        "accounted_setup_through_first_response_body_bytes": sum(
            row["all_link_serialized_body_bytes"] for row in rows[:2]
        )
        if complete
        else None,
    }


COMPARISON_REPORT_SCHEMA = "pllm.loopback_benchmark_comparison.v1"
ProgressCallback = Callable[[str], None]


class LoopbackBenchmarkError(RuntimeError):
    """Raised when the local benchmark roles cannot produce a complete run."""

    def __init__(self, *args, failure_diagnostics=None):
        super().__init__(*args)
        from .benchmark_failure import sanitize_failure_diagnostics
        self.failure_diagnostics = sanitize_failure_diagnostics(failure_diagnostics)


class _LoopbackNumericRefusal(LoopbackBenchmarkError):
    """Fresh presentation created only after clean benchmark owner retirement."""


def validate_benchmark_timeout(timeout_seconds: float, *, experiment: Experiment | None = None) -> None:
    """Extend the legacy window only for an explicitly admitted FSS Decoder.

    Recognition is declaration-only; native capability resolution must also
    succeed before a caller can spend more than the ordinary 3600-second window.
    Source/numeric admission remains in the existing benchmark startup path.
    """
    from pllm.configuration import Experiment
    from pllm.profiles import resolve_runtime_composition

    maximum = 3600
    decoder = False
    if isinstance(experiment, Experiment):
        linear = experiment.pipeline.components.get("linear")
        if linear is not None and linear.params.get("capacity") == "decoder":
            composition = resolve_runtime_composition(experiment.pipeline)
            decoder = composition is not None and composition.client_runtime == "compiled_fss_v1"
            if decoder:
                from .fss_transport import timeout_limit

                maximum = timeout_limit("decoder")
    if (type(timeout_seconds) not in (int, float) or not 1 <= timeout_seconds <= maximum
            or not math.isfinite(timeout_seconds)):
        raise ValueError(f"timeout must be between 1 and {maximum} seconds")
    if decoder and experiment is not None and timeout_seconds > 3600:
        # An exact Python composition alone cannot grant a larger runtime budget.
        if experiment.resolve().client_runtime != "compiled_fss_v1":
            raise ValueError("extended benchmark timeout requires native FuseFSS Decoder admission")


def _generation_metadata(value: dict[str, Any], *, capture_output_digest: bool) -> dict[str, Any]:
    """Terminal status/public reason; fingerprints only for opted-in diagnostics."""
    result = {"response_status": value.get("response_status")}
    details = value.get("incomplete_details")
    reason = details.get("reason") if type(details) is dict else None
    if (result["response_status"] == "incomplete" and type(reason) is str
            and reason in {"max_output_tokens", "content_filter"}):
        # Fixed enum-only observation inside the existing bounded report/details
        # allowance; no payload/history, new reserve credit or acceptance flag.
        result["incomplete_details"] = {"reason": reason}
    if capture_output_digest and "output_text_digest" in value:
        result["output_text_digest"] = value["output_text_digest"]
    return result


def _report_record(record: dict[str, Any], *, capture_output_digest: bool) -> dict[str, Any]:
    result = dict(record)
    if isinstance(result.get("generation"), dict):
        result["generation"] = _generation_metadata(
            result["generation"], capture_output_digest=capture_output_digest
        )
    return result


def _run_state(snapshot: dict[str, Any]) -> dict[str, Any]:
    run = snapshot.get("run")
    if not isinstance(run, dict):
        raise LoopbackBenchmarkError("benchmark dashboard returned an invalid snapshot")
    return run


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


_DASHBOARD_PORT: int | None = None
_DASHBOARD_TOKEN: str | None = None
_DASHBOARD_LOCK = threading.Lock()


class _BenchmarkRecoveryPass:
    """Pre-rooted full captures for one cleanup retry and its pacing attempt."""

    __slots__ = ("previous", "next", "resumed", "paused", "ready", "adoption_stage")

    def __init__(self):
        self.previous = self.next = self.resumed = self.paused = None
        self.ready = False
        self.adoption_stage = 0

    def __repr__(self):
        return "<private benchmark recovery pass>"

    def __reduce__(self):
        return (_BenchmarkRecoveryPass, ())


class _BenchmarkCleanupOwner:
    """Private custody for this benchmark's existing cleanup/recovery lifetime."""

    __slots__ = ("_transport_custody", "_transport_custody_lock", "handle",
                 "runtime", "memory_sampler", "operation", "failures", "outcome",
                 "progress", "previous_sigterm", "observation", "teardown",
                 "fallback", "close_attempted", "active_close_cache",
                 "active_progress", "active_closed", "active_close_stage",
                 "adoption_stage", "consumed", "wait_history", "wait_index",
                 "sampled", "sampler_launch_attempted", "sampler_join_outcome",
                 "sampler_retired", "signal_restored", "cleanup_complete",
                 "captured_outcome", "escaped_outcome", "recovery_head",
                 "recovery_tail", "recovery_cursor", "recovery_history",
                 "recovery_snapshot_count", "presentation_outcome", "numeric_refusal_verified")

    def __init__(self):
        # A terminal cache retains this owner too, including partially adopted
        # handles. No global registry or additional operational cleanup phase.
        self._transport_custody = [self]
        self._transport_custody_lock = threading.Lock()
        self.handle = self.runtime = self.memory_sampler = None
        self.operation = self.outcome = None
        self.failures = []
        self.progress = self.previous_sigterm = None
        self.observation = self.teardown = self.fallback = None
        self.close_attempted = False
        self.active_close_cache = self.active_progress = self.active_closed = None
        self.active_close_stage = self.adoption_stage = self.wait_index = 0
        self.consumed = self.wait_history = None
        self.sampled = self.signal_restored = None
        self.sampler_launch_attempted = False
        self.sampler_join_outcome = None
        self.sampler_retired = False
        self.cleanup_complete = False
        self.captured_outcome = self.escaped_outcome = None
        self.recovery_head = self.recovery_tail = self.recovery_cursor = None
        self.recovery_history = []
        self.recovery_snapshot_count = 0
        self.presentation_outcome = None
        self.numeric_refusal_verified = False

    def __repr__(self):
        return "<private benchmark cleanup owner>"

    def __reduce__(self):
        return (_BenchmarkCleanupOwner, ())

    def _retain_transport_cache(self, cache):
        with self._transport_custody_lock:
            cache.custody_root = self._transport_custody
            if not any(cache is previous for previous in self._transport_custody):
                self._transport_custody.append(cache)
        return cache

    def _new_transport_cache(self):
        from .dashboard import _DashboardTransportCache
        return self._retain_transport_cache(_DashboardTransportCache())

    def _record_failure(self, outcome):
        # An append which completed before later bookkeeping failed is already
        # committed. Retrying that stage must not duplicate its full history.
        if outcome is not None and not any(outcome is old for old in self.failures):
            self.failures.append(outcome)

    def _new_recovery_pass(self):
        record = _BenchmarkRecoveryPass()
        record.previous = self.recovery_tail
        # Link BEFORE either capture. Every older node remains rooted through
        # recovery/result life, even if adopting it raises in _record_failure.
        if self.recovery_tail is None:
            self.recovery_head = record
        else:
            self.recovery_tail.next = record
        self.recovery_tail = record
        if self.recovery_cursor is None:
            self.recovery_cursor = record
        return record

    def _adopt_recovery_history(self):
        record = self.recovery_cursor
        while record is not None and record.ready:
            if record.adoption_stage == 0:
                if record.resumed.error is not None:
                    self._record_recovery_failure(record.resumed)
                record.adoption_stage = 1
            if record.adoption_stage == 1:
                if record.paused is not None and record.paused.error is not None:
                    self._record_recovery_failure(record.paused)
                record.adoption_stage = 2
            # Advance only after both identity-deduplicated adoptions commit.
            # A failed append is captured in a NEW already-rooted pass, never
            # written over either pending full carrier in this one.
            self.recovery_cursor = record.next
            record = self.recovery_cursor

    def _record_recovery_failure(self, outcome):
        self._record_failure(outcome)
        if not any(outcome is old for old in self.recovery_history):
            self.recovery_history.append(outcome)

    def _close_owned(self):
        from .dashboard import DashboardRuntime, _lifecycle_carrier
        from .planned_client import _capture_worker
        if self.handle is None:
            return
        if self.active_close_cache is None:
            self.active_close_cache = self._new_transport_cache()
            self.active_close_stage = 0
        if self.active_close_stage == 0:
            if self.active_progress is None:
                self.active_progress = _capture_worker(
                    lambda: self.progress("Stopping benchmark roles") if self.progress is not None else None)
            self._record_failure(self.active_progress)
            self.active_close_stage = 1
        if self.active_close_stage == 1:
            if self.active_closed is None:
                if self.active_close_cache.started:
                    self.active_closed = self.active_close_cache.outcome
                else:
                    self.active_closed = _lifecycle_carrier(_capture_worker(self.handle.close),
                                                            cache=self.active_close_cache)
            self._record_failure(self.active_closed)
            self.active_close_stage = 2
        if self.active_close_stage == 2:
            # Explicit immediate-consumer handoff completed above. Reuse only
            # the frozen empty-success guard; meaningful custody stays rooted.
            DashboardRuntime._release_empty_transport_poll(
                self, self.active_close_cache, self.active_closed)
            self.active_close_stage = 3
        self.active_progress = self.active_closed = None
        self.active_close_cache = None

    def _teardown(self):
        from .shutdown import defer_termination_signals
        with defer_termination_signals():
            self.close_attempted = True
            self._close_owned()

    def _adopt_completed_history(self):
        from .planned_client import _WorkerOutcome
        handle = self.handle
        if self.adoption_stage == 0:
            self._adopt_handle_transport()
            self.adoption_stage = 1
        if self.adoption_stage == 1:
            self.consumed = handle._consumed_outcome
            self.adoption_stage = 2
        if self.adoption_stage == 2:
            self._record_failure(self.consumed)
            self.adoption_stage = 3
        if self.adoption_stage == 3:
            if self.consumed is not None and isinstance(self.consumed.value, _WorkerOutcome):
                self._record_failure(self.consumed.value)
            self.adoption_stage = 4
        if self.adoption_stage == 4:
            self.wait_history = tuple(handle._wait.failures)
            self.adoption_stage = 5
        if self.adoption_stage == 5:
            while self.wait_index < len(self.wait_history):
                self._record_failure(self.wait_history[self.wait_index])
                self.wait_index += 1
            self.adoption_stage = 6
        if self.adoption_stage == 6:
            # The original cached carrier stays on handle through ALL adoption,
            # including wait history. The owner keeps that exact snapshot too.
            handle._consumed_outcome = None
            self.adoption_stage = 7

    def _retire_sampler(self):
        from .planned_client import _WorkerOutcome, _capture_worker
        while not self.sampler_retired:
            if not self.sampler_launch_attempted:
                # Only DEFINITELY unattempted launch permits vacuous retirement.
                if self.sampled is None:
                    self.sampled = _WorkerOutcome()
                self._record_failure(self.sampled)
                self.sampler_retired = True
                break
            if self.sampled is None:
                self.sampled = _capture_worker(
                    lambda: self.memory_sampler.stop() if self.memory_sampler is not None else None)
            self._record_failure(self.sampled)
            # This is the sampler's own dedicated Thread, never a default-pool
            # worker. stop()'s bounded join alone is not physical retirement.
            thread = self.memory_sampler.thread
            alive = _capture_worker(thread.is_alive)
            if alive.error is not None:
                self._record_failure(alive)
            elif not alive.value or self.sampler_join_outcome is not None:
                # is_alive is only a hint for attempting the actual join.
                # ident=None/false liveness never authorizes retirement; an
                # ambiguous attempted start stays pending if join is premature.
                if self.sampler_join_outcome is None:
                    self.sampler_join_outcome = _capture_worker(thread.join)
                self._record_failure(self.sampler_join_outcome)
                if self.sampler_join_outcome.error is None:
                    self.sampler_retired = True
                    break
                self.sampler_join_outcome = None
            else:
                joined = _capture_worker(thread.join, 0.01)
                self._record_failure(joined)
            # Keep a failed full attempt committed before retrying stop on the
            # same still-live sampler. A retired sampler needs no second stop.
            if self.sampled.error is not None:
                self.sampled = None
            self._record_failure(_capture_worker(time.sleep, 0.01))

    def _resume_cleanup(self):
        """Same cleanup owner resumes failed bookkeeping, not a terminal escape."""
        global _DASHBOARD_PORT
        from .benchmark_failure import observe_failure
        from .dashboard import _launch_primary
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned
        self._adopt_recovery_history()
        if self.escaped_outcome is not None and self.escaped_outcome.error is not None:
            self._record_failure(self.escaped_outcome)
        if self.cleanup_complete:
            return self.outcome
        if self.observation is None:
            self.observation = (_capture_worker(observe_failure, self.runtime)
                                if self.runtime is not None else _WorkerOutcome())
        self._record_failure(self.observation)
        if self.teardown is None:
            self.teardown = _capture_worker(self._teardown)
        self._record_failure(self.teardown)
        if not self.close_attempted:
            if self.fallback is None:
                self.fallback = _capture_worker(self._close_owned)
            self._record_failure(self.fallback)
        while self.handle is not None:
            if self.active_close_cache is not None:
                self._record_failure(_capture_worker(self._close_owned))
            retired = _capture_worker(lambda: self.handle._physically_retired)
            if retired.error is None and retired.value and self.active_close_cache is None:
                adopted = _capture_worker(self._adopt_completed_history)
                if adopted.error is None:
                    break
                self._record_failure(adopted)
            else:
                self._record_failure(retired)
            self._record_failure(_capture_worker(time.sleep, 0.01))
            if retired.error is not None or not retired.value:
                self._record_failure(_capture_worker(self._close_owned))
        self._retire_sampler()
        _DASHBOARD_PORT = None
        while self.previous_sigterm is not None:
            if self.signal_restored is None:
                self.signal_restored = _capture_worker(signal.signal, signal.SIGTERM, self.previous_sigterm)
            self._record_failure(self.signal_restored)
            if self.signal_restored.error is None:
                break
            self.signal_restored = None
            self._record_failure(_capture_worker(time.sleep, 0.01))
        if self.outcome is None:
            operation = self.operation if self.operation is not None else _WorkerOutcome()
            self.recovery_snapshot_count = len(self.recovery_history)
            self.outcome = _settle_owned(operation, primary=_launch_primary(operation),
                                         secondary=self.failures)
        self.cleanup_complete = True
        return self.outcome

    def _adopt_handle_transport(self):
        handle = self.handle
        if handle is None or not handle._physically_retired:
            raise RuntimeError("benchmark dashboard custody is not retired")
        runtime = handle.runtime
        # Frozen dashboard's own handoff methods collect both control caches
        # and every task cache, including owners still rooted after a failure.
        with runtime._lock:
            owners = tuple(runtime._loop_jobs)
            workers = tuple(runtime._run_workers.values())
            background = tuple(runtime._background_jobs)
        for owner in owners:
            runtime._retain_async_transport(owner)
        runtime._retain_async_transport(runtime._startup_owner)
        runtime._retain_async_transport(getattr(runtime, "_supervisor_owner", None))
        for worker in workers:
            runtime._retain_run_job_transport(worker)
        for job in background:
            runtime._retain_async_transport(job["completion"])
        for cache in handle._transport_custody:
            self._retain_transport_cache(cache)
        with runtime._transport_custody_lock:
            caches = tuple(runtime._transport_custody)
        for cache in caches:
            self._retain_transport_cache(cache)
        # Never clear the handle here. Partial adoption keeps the original
        # owner rooted and identity-deduplicated inserts are safe to retry.


class _BenchmarkReport(dict):
    """Report plus custody; explicit dict/JSON/EvidenceReport are public projections.

    Public projections carry no private recovery authority. The original owner
    must stay live for any continuing recovery/diagnostics lifetime. Successful
    reports are created only after required cleanup and retirement complete.
    """

    __slots__ = ("_transport_custody",)

    def __init__(self, report, custody):
        super().__init__(report)
        self._transport_custody = custody

    def __reduce__(self):
        # Public mapping data keeps its ordinary pickle contract; private
        # histories/owners never become serialized report fields or payloads.
        return (dict, (dict(self),))

    def copy(self):
        return type(self)(self, self._transport_custody)

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        from copy import deepcopy
        copied = type(self)({}, self._transport_custody)
        memo[id(self)] = copied
        for key, value in self.items():
            copied[deepcopy(key, memo)] = deepcopy(value, memo)
        return copied


class _DashboardHandle:
    def __init__(self, app: Any, port: int) -> None:
        from .dashboard import _DashboardTransportCache
        from .planned_client import (_OwnedTicket, _OwnedWaitState, _neutral_boundary_call,
                                     _neutral_empty_context_method_call)
        self.error: BaseException | None = None
        self._ticket = _OwnedTicket()
        self._wait = _OwnedWaitState()
        self._launch_attempted = False
        self._joined = False
        self._taken = False
        self._consumed_outcome = None
        self._outcome = None
        self._transport_custody = []
        self._server_transport_cache = _DashboardTransportCache()
        self._server_transport_cache.custody_root = self._transport_custody
        self._transport_custody.append(self._server_transport_cache)
        self.runtime = app.state.dashboard_runtime
        self.server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                access_log=False,
            )
        )
        # Thread target and construction operands contain no app/request state.
        created = _neutral_boundary_call(_neutral_empty_context_method_call,
            (threading, "Thread", (), {"target": self._ticket.driver,
                "name": "pllm-benchmark-dashboard", "daemon": True}), {})
        self.thread = self._wait.boundary(created)
        self.runtime._request_shutdown = lambda: setattr(self.server, "should_exit", True)

    def _run(self):
        from .dashboard import _lifecycle_carrier
        from .planned_client import _capture_worker, _settle_owned
        served = _lifecycle_carrier(_capture_worker(lambda: self.server.run()),
                                    cache=self._server_transport_cache)
        retired = _capture_worker(self.runtime._take_lifecycle_outcome)
        outcome = _settle_owned(served, secondary=(retired,
            retired.value if retired.error is None else served))
        self._outcome = outcome
        self.error = outcome.error
        return outcome

    def start(self, deadline=None) -> None:
        from .response_execution import _raise_owned_presentation
        from contextvars import copy_context
        from .planned_client import (_OwnedFatalCapsule, _WorkerOutcome, _capture_worker,
            _neutral_boundary_call, _neutral_empty_context_method_call)
        if self.thread is None:
            _raise_owned_presentation(_OwnedFatalCapsule(self._wait.settle(_WorkerOutcome())))
        self._launch_attempted = True  # Retain the actual Thread BEFORE lookup/start.
        started = _neutral_boundary_call(_neutral_empty_context_method_call,
            (self.thread, "start", (), {}), {})
        self._wait.boundary(started)
        if started.role != "value":
            aborted = _capture_worker(self._ticket.abort)
            self._wait.fail(aborted)
            # Abort only rejects UNPUBLISHED payload. It never proves that this
            # actual Thread has retired, or that its launcher may be refunded.
            _raise_owned_presentation(_OwnedFatalCapsule(self._wait.settle(_WorkerOutcome())))
        while True:
            snapshot = self._ticket.snapshot()
            if snapshot["retired"]:
                self._wait.fail(RuntimeError("benchmark dashboard bootstrap retired"))
                break
            if deadline is not None and time.monotonic() >= deadline:
                self._wait.fail(TimeoutError("benchmark dashboard did not start before timeout"))
                self._ticket.abort()
                break
            if snapshot["started"]:
                if self._ticket.publish(copy_context(), self._run, ()):
                    return
                self._wait.fail(RuntimeError("benchmark dashboard publication rejected"))
                self._ticket.abort()
                break
            time.sleep(0.01)
        _raise_owned_presentation(_OwnedFatalCapsule(self._wait.settle(_WorkerOutcome())))

    def poll(self) -> int | None:
        if self._launch_attempted and not self._ticket.snapshot()["retired"]:
            return None
        return 1 if self.error is not None else 0

    @property
    def _physically_retired(self) -> bool:
        if self.thread is None or not self._launch_attempted:
            return True
        return self._joined and self._taken and self._ticket.snapshot()["retired"]

    def close(self) -> None:
        from .response_execution import _raise_owned_presentation
        from .planned_client import (_OwnedFatalCapsule, _WorkerOutcome, _capture_worker,
            _neutral_boundary_call, _neutral_empty_context_method_call, _settle_owned)
        self.server.should_exit = True
        if self._taken:
            return
        if self.thread is None or not self._launch_attempted:
            return
        if not self._ticket.snapshot()["published"]:
            aborted = _capture_worker(self._ticket.abort)
            self._wait.fail(aborted)
        # The existing lifecycle owner retains launcher, sampler and admission
        # lock beyond request deadline. Ambiguous nonretirement stays PENDING;
        # only the unchanged external watchdog may end an unretired process.
        while True:
            waited = _capture_worker(self._ticket.wait_retired, 0.01)
            if waited.error is None and waited.value:
                break
            if waited.error is not None:
                self._wait.fail(waited)
                # Normal wait supplies the checkpoint. If it fails immediately,
                # pacing requires this pause (or the next wait) to function.
                paused = _capture_worker(time.sleep, 0.01)
                if paused.error is not None:
                    self._wait.fail(paused)
        while not self._joined:
            joined = _neutral_boundary_call(_neutral_empty_context_method_call,
                (self.thread, "join", (), {}), {})
            self._wait.boundary(joined)
            if joined.role == "value":
                self._joined = True
            else:
                paused = _capture_worker(time.sleep, 0.01)
                if paused.error is not None:
                    self._wait.fail(paused)
        delivered = self._ticket.take_outcome()
        # Preserve the full consumed carrier before any fallible settlement.
        self._consumed_outcome = delivered
        self._taken = True
        outcome = delivered.value if isinstance(delivered.value, _WorkerOutcome) else delivered
        self._outcome = self._wait.settle(_settle_owned(outcome, secondary=(delivered,
            self._outcome if self._outcome is not None else _WorkerOutcome())))
        if self._outcome.error is not None:
            _raise_owned_presentation(_OwnedFatalCapsule(self._outcome))

    def diagnostic(self) -> str:
        return "" if self.error is None else "benchmark dashboard stopped"


def _wait_for_dashboard_listener(handle: _DashboardHandle, origin: str, deadline: float) -> None:
    while time.monotonic() < deadline:
        if handle.poll() is not None:
            raise LoopbackBenchmarkError("benchmark dashboard exited during startup")
        try:
            if (httpx.get(f"{origin}/api/snapshot", timeout=0.5).status_code == 200
                    and time.monotonic() < deadline):
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    raise LoopbackBenchmarkError("benchmark dashboard did not start before timeout")


def _median(records: list[dict[str, Any]], section: str, key: str) -> float | None:
    values = [record.get(section, {}).get(key) for record in records]
    # An unobserved phase (including empty accepted text) cannot disappear from
    # the cohort denominator and leave a seemingly complete median.
    if not values or any(value is None for value in values):
        return None
    return statistics.median(float(value) for value in values)


def build_loopback_report(
    *,
    model_id: str,
    tiny: bool,
    max_output_tokens: int,
    warmup_runs: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    roles: tuple[str, ...] = ("client", "preparation", "inference"),
    initial_preparation_audit: dict[str, int] | None = None,
    inventory_policy: str = "prewarm",
    bundle_compression: str = "none",
    prefill_cache_mib: int = 0,
    prefill_cache_mode: str = "exact",
    prefill_cache_bound_tokens: int | None = None,
    warmup_prompt_digest: str | None = None,
    prompt_digest: str | None = None,
    prompt_sequence_digest: str | None = None,
    source_lock_digest: str | None = None,
    client_model_ownership: dict[str, int | None] | None = None,
    cold_process_cpu: dict[str, dict[str, float | None] | None] | None = None,
    stage_snapshots: dict[str, Any] | None = None,
    temperature: float | None = None,
    capture_output_digest: bool = False,
    wan=None,
    runtime_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a text-free report from dashboard benchmark records."""
    from .topology_accounting import (
        client_owned_body_accounting,
        cold_process_cpu_accounting,
        prepared_body_accounting,
        private_boundary_body_accounting,
        prepared_stage_body_attribution,
        two_worker_body_accounting,
        replicated_body_accounting,
    )

    from .response_execution import _sampling_choice, _validate_output_digest_capture
    from .benchmark_delegated import fss_body_accounting

    capture_output_digest = _validate_output_digest_capture(capture_output_digest)
    sampling = _sampling_choice(temperature)
    runtime_kind = runtime_contract.get("runtime_kind") if runtime_contract is not None else None
    warmup_runs = [
        _report_record(run, capture_output_digest=capture_output_digest) for run in warmup_runs
    ]
    runs = [_report_record(run, capture_output_digest=capture_output_digest) for run in runs]
    all_runs = [*warmup_runs, *runs]
    checks = {
        "all_runs_completed": all(record.get("status") == "completed" for record in all_runs),
        "sampling_matches_request": all(
            record.get("sampling", sampling) == sampling for record in all_runs
        ),
        "authoritative_token_usage": all(
            record.get("tokens", {}).get("authoritative") is True for record in all_runs
        ),
        "model_fingerprint_present": all(
            bool(record.get("model_fingerprint")) for record in all_runs
        ),
        "no_plaintext_prompt_bytes_sent": all(
            record.get("privacy", {}).get("plaintext_prompt_bytes_sent") == 0 for record in all_runs
        ),
        "no_plaintext_token_ids_sent": all(
            record.get("privacy", {}).get("plaintext_token_ids_sent") == 0 for record in all_runs
        ),
        "no_online_preparation_requests": all(
            record.get("privacy", {}).get("preparation_requests_during_online") == 0
            for record in all_runs
        ),
    }
    if runtime_contract is not None and runtime_contract.get("runtime_kind") == "gkm":
        checks["fixed_count_verified_delivery"] = all(
            record.get("measurement", {}).get("output_delivery") == "buffered_until_verified"
            and record.get("tokens", {}).get("output_tokens") == max_output_tokens
            and record.get("durations", {}).get("tokens_per_second") is None
            and record.get("durations", {}).get("generation_seconds") is None
            for record in all_runs)
    if runtime_kind in {"replicated", "fss"}:
        checks["fixed_count_final_ids_delivery"] = all(
            record.get("measurement", {}).get("output_delivery") == "buffered_final_ids"
            and record.get("tokens", {}).get("output_tokens") == max_output_tokens
            and record.get("durations", {}).get("tokens_per_second") is None
            and record.get("durations", {}).get("generation_seconds") is None
            for record in all_runs)
        buffered_account = fss_body_accounting if runtime_kind == "fss" else replicated_body_accounting
        checks["three_role_bodies_tracked" if runtime_kind == "fss" else "three_worker_bodies_tracked"] = all(
            buffered_account(record)["tracked_body_counter_set_present"]
            for record in all_runs)
    if roles == ("client",):
        checks["no_provider_stage_traffic"] = all(
            client_owned_body_accounting(record)["tracked_body_counter_set_present"]
            for record in all_runs
        )
    if set(roles) == {"client", "worker_a", "worker_b"}:
        checks["two_worker_bodies_tracked"] = all(
            two_worker_body_accounting(record)["tracked_body_counter_set_present"]
            for record in all_runs
        )
    if set(roles) == {"client", "preparation", "inference", "boundary_a", "boundary_b"}:
        checks["prepared_and_boundary_bodies_tracked"] = all(
            private_boundary_body_accounting(record)["tracked_body_counter_set_present"]
            for record in all_runs
        )
    output_tokens = [
        int(record["tokens"]["output_tokens"])
        for record in runs
        if record.get("tokens", {}).get("output_tokens") is not None
    ]
    account = (
        client_owned_body_accounting
        if roles == ("client",)
        else two_worker_body_accounting
        if set(roles) == {"client", "worker_a", "worker_b"}
        else replicated_body_accounting
        if set(roles) == {"client", "worker_a", "worker_b", "worker_c"}
        else fss_body_accounting
        if set(roles) == {"client", "worker_a", "worker_b", "dealer"}
        else prepared_body_accounting
        if set(roles) == {"client", "preparation", "inference"}
        else private_boundary_body_accounting
        if set(roles) == {"client", "preparation", "inference", "boundary_a", "boundary_b"}
        else None
    )
    body_records = [account(record) for record in runs] if account is not None else []
    online_bodies = [row["online_all_link_serialized_body_bytes"] for row in body_records]
    covered_bodies = [row["all_link_serialized_body_bytes"] for row in body_records]
    from .topology_accounting import body_coverage_identity
    body_coverages = [body_coverage_identity(row) for row in body_records]
    median_online_bodies = (
        statistics.median(online_bodies)
        if online_bodies and all(type(value) is int and value >= 0 for value in online_bodies)
        else None
    )
    median_covered_bodies = (
        statistics.median(covered_bodies)
        if covered_bodies
        and None not in body_coverages and len(set(body_coverages)) == 1
        and all(
            row.get("tracked_body_counter_set_present") is True
            and type(value) is int
            and value >= 0
            for row, value in zip(body_records, covered_bodies, strict=True)
        )
        else None
    )
    stage_attribution = None
    if "preparation" in roles and stage_snapshots is not None:
        before_ready = stage_snapshots.get("before_ready", {})
        after_ready = stage_snapshots.get("after_ready", {})
        warm_pairs = stage_snapshots.get("warmups", [])
        run_pairs = stage_snapshots.get("runs", [])
        if len(warm_pairs) != len(warmup_runs) or len(run_pairs) != len(runs):
            raise ValueError("stage attribution does not cover the benchmark windows")
        stage_attribution = {
            "startup": (
                prepared_stage_body_attribution(
                    before_ready, after_ready, initial_preparation_audit
                )
                if initial_preparation_audit is not None
                else None
            ),
            "warmups": [
                prepared_stage_body_attribution(before, after, run["privacy"])
                for (before, after), run in zip(warm_pairs, warmup_runs, strict=True)
            ],
            "runs": [
                prepared_stage_body_attribution(before, after, run["privacy"])
                for (before, after), run in zip(run_pairs, runs, strict=True)
            ],
        }
    report = {
        "schema_version": REPORT_SCHEMA,
        "scope": "single-host-loopback-diagnostic",
        "configuration": {
            "model_id": model_id,
            "tiny": tiny,
            "max_output_tokens": max_output_tokens,
            "warmups": len(warmup_runs),
            "repetitions": len(runs),
            "roles": list(roles),
            "inventory_policy": inventory_policy,
            "bundle_compression": bundle_compression,
            "prefill_cache_mib": prefill_cache_mib,
            "prefill_cache_mode": prefill_cache_mode,
            "prefill_cache_bound_tokens": prefill_cache_bound_tokens,
            "warmup_prompt_digest": warmup_prompt_digest,
            "prompt_digest": prompt_digest,
            "prompt_sequence_digest": prompt_sequence_digest,
            "source_lock_digest": source_lock_digest,
            "sampling": sampling,
            "capture_output_digest": capture_output_digest,
        },
        "checks": {"passed": all(checks.values()), **checks},
        "privacy_admission": (
            {
                "independent_operators_verified": False,
                "reason": ("loopback boundary workers share one operator and host"
                           if {"boundary_a", "boundary_b"} <= set(roles)
                           else "loopback offset workers share one operator and host"),
            }
            if (set(roles) in ({"client", "worker_a", "worker_b"}, {"client", "worker_a", "worker_b", "worker_c"},
                              {"client", "worker_a", "worker_b", "dealer"})
                or {"boundary_a", "boundary_b"} <= set(roles))
            else None
        ),
        "summary": {
            "completed_runs": sum(record.get("status") == "completed" for record in runs),
            "median_full_seconds": _median(runs, "durations", "full_seconds"),
            "median_online_seconds": _median(runs, "durations", "online_seconds"),
            "median_ttft_seconds": _median(runs, "durations", "ttft_seconds"),
            "median_tokens_per_second": _median(runs, "durations", "tokens_per_second"),
            "median_online_all_link_serialized_body_bytes": median_online_bodies,
            "median_covered_all_link_serialized_body_bytes": median_covered_bodies,
            "total_run_online_all_link_serialized_body_bytes": (
                sum(online_bodies) if median_online_bodies is not None else None
            ),
            "total_run_covered_all_link_serialized_body_bytes": (
                sum(covered_bodies) if median_covered_bodies is not None else None
            ),
            "total_run_full_seconds": (
                sum(record["durations"]["full_seconds"] for record in runs)
                if all(
                    record.get("durations", {}).get("full_seconds") is not None for record in runs
                )
                else None
            ),
            "total_output_tokens": sum(output_tokens),
        },
        "warmup_runs": warmup_runs,
        "runs": runs,
        "process_cpu_accounting": cold_process_cpu_accounting(
            cold_process_cpu,
            roles=roles,
            first_measurement_is_cold=(
                not warmup_runs and bool(runs) and runs[0].get("cold") is True
            ),
        ),
        "topology_accounting": (
            {
                "startup": (
                    {"schema": "pllm.topology_model_ownership.v1", **client_model_ownership}
                    if client_model_ownership is not None
                    else None
                ),
                "warmups": [client_owned_body_accounting(run) for run in warmup_runs],
                "runs": [client_owned_body_accounting(run) for run in runs],
            }
            if roles == ("client",)
            else {
                "startup": (
                    account(
                        {"privacy": initial_preparation_audit},
                        initial_preparation=True,
                    )
                    if initial_preparation_audit is not None
                    else None
                ),
                "warmups": [account(run) for run in warmup_runs],
                "runs": [account(run) for run in runs],
                "stages": stage_attribution,
            }
            if "preparation" in roles
            else {
                "startup": (account({"privacy": initial_preparation_audit})
                            if initial_preparation_audit is not None else None),
                "warmups": [account(run) for run in warmup_runs],
                "runs": [account(run) for run in runs],
            }
            if set(roles) in ({"client", "worker_a", "worker_b"}, {"client", "worker_a", "worker_b", "worker_c"},
                              {"client", "worker_a", "worker_b", "dealer"})
            else None
        ),
        "limitations": [
            "single host and loopback network",
            "diagnostic record, not a canonical EvidenceReport",
            "does not establish model quality, energy, price, adversarial security, or non-collusion",
        ],
    }
    if report["topology_accounting"] is not None:
        report["summary"].update(accounted_benchmark_body_totals(report["topology_accounting"]))
        from .topology_accounting import accounting_coverage_identity
        report["summary"]["body_counter_coverage"] = accounting_coverage_identity(report["topology_accounting"])
    if runtime_contract is not None:
        report["runtime_contract"] = dict(runtime_contract)
        report["configuration"]["runtime_kind"] = runtime_contract["runtime_kind"]
        report["configuration"]["output_delivery"] = runtime_contract["output_delivery"]
        report["privacy_admission"]["reason"] = "loopback workers share one operator and host"
        report["limitations"].append(
            "Final-only token disclosure buffers all output; TTFT measures final disclosure and emission/decode TPS is unsupported."
            if runtime_kind in {"replicated", "fss"} else
            "Request-end verification buffers all output; TTFT measures first accepted text and emission/decode TPS is unsupported.")
    if runtime_kind == "fss":
        from .benchmark_delegated import fss_phase_timing

        report["summary"]["median_final_disclosure_seconds"] = report["summary"]["median_ttft_seconds"]
        report["summary"]["median_ttft_seconds"] = None
        report["summary"]["median_online_seconds"] = None
        report["configuration"]["preparation_roles"] = ["dealer"]
        for record in all_runs:
            record["phase_timing"] = fss_phase_timing(record)
            durations = record["durations"] = dict(record["durations"])
            durations["final_disclosure_seconds"] = durations["ttft_seconds"]
            durations["ttft_seconds"] = durations["online_seconds"] = None
            record["measurement"] = dict(record["measurement"],
                ttft_scope="sdk_call_to_final_disclosure_including_preprocessing")
        # Worker clocks have their own scopes. In particular, the maximum of
        # overlapping holder runs is not the client's complete online interval.
        for name, field in {
            "dealer_preparation": "preparation_seconds",
            "delivery_callback": "delivery_callback_seconds",
            "seal_callback": "seal_callback_seconds",
            "preparation_outside_callbacks": "preparation_outside_callbacks_seconds",
            "max_holder_native_run": "online_seconds",
        }.items():
            report["summary"][f"median_fss_{name}_seconds"] = _median(runs, "phase_timing", field)
        report["limitations"].append(
            "FuseFSS final-disclosure timing includes source admission and offline preprocessing inside the SDK call; "
            "the client online interval is unmeasured. Worker-local phase timings use their separately recorded scopes.")
    from pllm.metrics import communication_per_token, wan_readiness

    report["communication_per_token"] = communication_per_token(report)
    report["traffic_decomposition"] = report["communication_per_token"]["traffic_decomposition"]
    report["summary"].update(report["communication_per_token"]["summary"])
    report["wan_readiness"] = wan_readiness(report, wan)
    return report


def _comparison_key(report: dict[str, Any]) -> tuple[object, ...] | None:
    from .topology_accounting import accounting_coverage_identity
    coverage = accounting_coverage_identity(report.get("topology_accounting"))
    if coverage is None:
        return None
    runs = report.get("runs")
    if not isinstance(runs, list) or not runs:
        return None
    sampling = report.get("configuration", {}).get("sampling")
    if not isinstance(sampling, dict):
        return None  # Historical unreported sampling cannot be silently ranked.
    effective: Any = sampling.get("effective_temperature")
    if (
        type(effective) not in (int, float)
        or not 0 <= effective <= 2
        or not math.isfinite(effective)
        or sampling.get("mode") != ("greedy" if effective == 0 else "temperature")
        or sampling.get("top_p") is not None
        or any(run.get("sampling", sampling) != sampling for run in runs)
    ):
        return None
    sampling_key = (float(effective), sampling["mode"], None)
    configuration = report.get("configuration", {})
    transport_key = (configuration.get("provider_backend", "host"), configuration.get("link_conditions_digest"),
                     configuration.get("wan_emulation", False), configuration.get("wan_emulation_digest"))
    if report.get("configuration", {}).get("prompt_sequence_digest") is not None:
        if len({run.get("model_fingerprint") for run in runs}) != 1:
            return None
        return (
            runs[0].get("model_fingerprint"),
            tuple(run.get("tokens", {}).get("input_tokens") for run in runs),
            tuple(run.get("tokens", {}).get("output_tokens") for run in runs),
            tuple(run.get("max_output_tokens") for run in runs),
            tuple(run.get("warm") for run in runs),
            report["configuration"].get("warmup_prompt_digest"),
            report["configuration"]["prompt_sequence_digest"],
            sampling_key,
            transport_key,
            coverage,
        )
    keys = {
        (
            run.get("model_fingerprint"),
            run.get("tokens", {}).get("input_tokens"),
            run.get("tokens", {}).get("output_tokens"),
            run.get("max_output_tokens"),
            run.get("warm"),
            report.get("configuration", {}).get("warmup_prompt_digest"),
            report.get("configuration", {}).get("prompt_digest"),
            sampling_key,
            transport_key,
            coverage,
        )
        for run in runs
    }
    return next(iter(keys)) if len(keys) == 1 else None


def _comparison_nonlinear_component(components: dict[str, Any]) -> Any:
    nonlinear = components.get("nonlinear")
    if nonlinear and nonlinear["component"] == "pllm/masked-wire-gated-multiply-q12/v1":
        # Layout, dispatch and material encoding preserve the numeric profile. Preserve
        # other parameters so future numeric choices remain independent.
        return {**nonlinear, "params": {
            key: value for key, value in nonlinear.get("params", {}).items()
            if not (key == "layout" and value in ("unfused", "fused", "radix")
                    or key == "dispatch" and value in ("serial", "overlap")
                    or key == "material_encoding" and value in ("full", "seeded"))
        }}
    return nonlinear


def _matched_kernel_composition(candidates: list[tuple[Experiment, dict[str, Any]]]) -> bool:
    """Require recorded source, numeric and output identity for cross-kernel ranking."""
    from pllm.schedulers import _numeric_component
    identities = []
    source_by_roles: dict[tuple[str, ...], str] = {}
    for experiment, report in candidates:
        config = report.get("configuration", {})
        source = config.get("source_lock_digest")
        roles = tuple(sorted(config.get("roles", [])))
        prompt = config.get("prompt_sequence_digest") or config.get("prompt_digest")
        if not roles or not source or not prompt:
            return False
        if source_by_roles.setdefault(roles, source) != source:
            return False
        recorded = report.get("experiment", {})
        if (recorded.get("configuration_digest") != experiment.configuration_digest()
                or recorded.get("pipeline_digest") != experiment.pipeline.digest()):
            return False
        outputs = []
        for run in report.get("runs", []):
            digest = run.get("generation", {}).get("output_text_digest")
            if (not digest or not run.get("model_id") or run.get("status") != "completed"
                    or run.get("tokens", {}).get("authoritative") is not True):
                return False
            outputs.append((run["model_id"], digest))
        if not outputs:
            return False
        pipeline = experiment.pipeline.to_spec()
        identities.append(json.dumps({
            "model": pipeline["model"],
            "numeric": {
                "quantization": pipeline["components"].get("quantization"),
                "nonlinear": _comparison_nonlinear_component(pipeline["components"]),
                "scheduler": _numeric_component(pipeline["components"].get("scheduler")),
                "state": pipeline["components"].get("state"),
            },
            "outputs": outputs,
        }, sort_keys=True, allow_nan=False))
    return len(set(identities)) == 1


def build_comparison_report(
    candidates: list[tuple[Experiment, dict[str, Any]]], *, compare_kernels: bool = False,
) -> dict[str, Any]:
    """Build one matched report over independently executed Experiment pipelines."""
    from pllm.schedulers import _numeric_component
    from pllm._search_benchmark import _sharing_privacy
    if len(candidates) < 2:
        raise ValueError("comparison requires at least two Experiment pipelines")
    records = [
        {
            "name": experiment.name,
            "configuration_digest": experiment.configuration_digest(),
            "pipeline": experiment.pipeline.to_spec(),
            "report": report,
        }
        for experiment, report in candidates
    ]
    digests = [record["configuration_digest"] for record in records]
    names = [record["name"] for record in records]
    if len(set(digests)) != len(digests):
        raise ValueError("comparison Experiment pipelines must have unique configurations")
    if len(set(names)) != len(names):
        raise ValueError("comparison Experiment names must be unique")

    keys = [_comparison_key(report) for _, report in candidates]
    comparable = all(key is not None for key in keys) and len({key[:-1] for key in keys if key is not None}) == 1
    matched_coverage = all(key is not None for key in keys) and len({key[-1] for key in keys if key is not None}) == 1
    kernel_backends = {
        experiment.pipeline.components["kernels"].component for experiment, _ in candidates
    }
    matched_backend = len(kernel_backends) == 1
    kernel_admitted = _matched_kernel_composition(candidates) if compare_kernels else matched_backend
    matched_verification = len({
        json.dumps(experiment.pipeline.to_spec()["components"].get("verification"), sort_keys=True)
        for experiment, _ in candidates
    }) == 1
    sharing_contracts = [_sharing_privacy(experiment.pipeline) for experiment, _ in candidates]
    matched_sharing = len({json.dumps(value, sort_keys=True) for value in sharing_contracts}) == 1
    numeric_contracts = []
    for experiment, candidate_report in candidates:
        components = experiment.pipeline.to_spec()["components"]
        quantization = components.get("quantization", {}).get("params", {})
        numeric_contracts.append(json.dumps({
            "nonlinear": _comparison_nonlinear_component(components),
            "scheduler": _numeric_component(components.get("scheduler")),
            "state": components.get("state"),
            "causal_reduction": quantization.get("causal_reduction"),
            **{key: quantization[key] for key in ("attention_softmax", "embedding_lookup") if key in quantization},
            **({"gkm": candidate_report["runtime_contract"]["numeric"]}
               if candidate_report.get("runtime_contract", {}).get("runtime_kind") == "gkm" else {}),
        }, sort_keys=True))
    matched_numeric = len(set(numeric_contracts)) == 1
    comparison_key = cast(tuple[object, ...], keys[0]) if comparable else None
    metrics = {
        "full_seconds": ("median_full_seconds", False),
        "online_seconds": ("median_online_seconds", False),
        "ttft_seconds": ("median_ttft_seconds", False),
        "tokens_per_second": ("median_tokens_per_second", True),
        "online_all_link_serialized_body_bytes": (
            "median_online_all_link_serialized_body_bytes",
            False,
        ),
        "covered_all_link_serialized_body_bytes": (
            "median_covered_all_link_serialized_body_bytes",
            False,
        ),
        "accounted_setup_through_first_response_body_bytes": (
            "accounted_setup_through_first_response_body_bytes",
            False,
        ),
        "total_accounted_benchmark_body_bytes": ("total_accounted_benchmark_body_bytes", False),
    }
    if candidates[0][1].get("configuration", {}).get("prompt_sequence_digest") is not None:
        metrics.update(
            {
                "sequence_full_seconds": ("total_run_full_seconds", False),
                "sequence_online_all_link_serialized_body_bytes": (
                    "total_run_online_all_link_serialized_body_bytes",
                    False,
                ),
                "sequence_covered_all_link_serialized_body_bytes": (
                    "total_run_covered_all_link_serialized_body_bytes",
                    False,
                ),
            }
        )
    rankings: dict[str, list[dict[str, Any]]] = {metric: [] for metric in metrics}
    winners: dict[str, str | None] = {metric: None for metric in metrics}
    if (
        comparable
        and kernel_admitted
        and matched_verification
        and matched_sharing
        and matched_numeric
        and all(report.get("checks", {}).get("passed") is True for _, report in candidates)
    ):
        for metric, (summary_key, reverse) in metrics.items():
            # Coverage constrains traffic rankings, not matched CPU/latency
            # windows across topologies with different instrumented edges.
            if "body_bytes" in metric and not matched_coverage:
                continue
            values = [
                (
                    float(record["report"]["summary"][summary_key]),
                    str(record["configuration_digest"]),
                    str(record["name"]),
                )
                for record in records
                if record["report"]["summary"].get(summary_key) is not None
            ]
            values.sort(key=lambda item: ((-item[0]) if reverse else item[0], item[1]))
            rankings[metric] = [
                {
                    "rank": rank,
                    "name": name,
                    "configuration_digest": digest,
                    "value": value,
                }
                for rank, (value, digest, name) in enumerate(values, start=1)
            ]
            if values:
                winners[metric] = values[0][1]

    checks = {
        "all_candidates_passed": all(
            report.get("checks", {}).get("passed") is True for _, report in candidates
        ),
        "unique_configurations": len(set(digests)) == len(digests),
        "matched_workload": comparable,
        "matched_body_coverage": matched_coverage,
        "matched_verification": matched_verification,
        **({"matched_sharing_contract": matched_sharing} if any(sharing_contracts) else {}),
        "matched_numeric_contract": matched_numeric,
        ("matched_kernel_composition" if compare_kernels else "matched_kernel_backend"): kernel_admitted,
    }
    comparison = None
    if comparison_key is not None:
        effective_sampling = cast(tuple[float, str, None], comparison_key[7])
        comparison = {
            "model_fingerprint": comparison_key[0],
            "input_tokens": comparison_key[1],
            "output_tokens": comparison_key[2],
            "max_output_tokens": comparison_key[3],
            "warm": comparison_key[4],
            "warmup_prompt_digest": comparison_key[5],
            "prompt_digest": comparison_key[6],
            "effective_sampling": {
                "temperature": effective_sampling[0],
                "mode": effective_sampling[1],
                "top_p": effective_sampling[2],
            },
        }
    offset_references = [
        record
        for (experiment, _), record in zip(candidates, records, strict=True)
        if (
            experiment.pipeline.components.get("topology") is not None
            and experiment.pipeline.components["topology"].component
            == "pllm/two-online-offset-workers/v1"
        )
    ]
    cpu_comparison: dict[str, Any] | None = None
    if (
        comparable
        and matched_backend
        and matched_numeric
        and matched_sharing
        and checks["all_candidates_passed"]
        and len(offset_references) == 1
    ):
        baseline = offset_references[0]
        reference_cpu = (
            baseline["report"]
            .get("process_cpu_accounting", {})
            .get("aggregate_cold_first_response_cpu_seconds")
        )
        if (
            type(reference_cpu) in (int, float)
            and math.isfinite(reference_cpu)
            and reference_cpu > 0
        ):
            observations: list[dict[str, Any]] = []
            for record in records:
                value = (
                    record["report"]
                    .get("process_cpu_accounting", {})
                    .get("aggregate_cold_first_response_cpu_seconds")
                )
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    observations = []
                    break
                observations.append(
                    {
                        "configuration_digest": record["configuration_digest"],
                        "cpu_seconds": value,
                        "ratio_to_offset": value / reference_cpu,
                        "measured_cpu_not_above_offset": value <= reference_cpu,
                    }
                )
            if observations:
                cpu_comparison = {
                    "schema": "pllm.offset_cold_cpu_diagnostic.v1",
                    "reference_configuration_digest": baseline["configuration_digest"],
                    "reference_cpu_seconds": reference_cpu,
                    "observations": observations,
                    "full_response_compute_cap_admitted": False,
                    "scope": "single-host cold process CPU; one measured response per composition",
                    "limitation": (
                        "Diagnostic CPU ratios do not establish independent-operator privacy, "
                        "accelerator compute, full wire cost, or a representative cohort"
                    ),
                }
    return {
        "schema_version": COMPARISON_REPORT_SCHEMA,
        "scope": "single-host-loopback-diagnostic-comparison",
        "checks": {"passed": all(checks.values()), **checks},
        "comparison_key": comparison,
        "kernel_comparison": {
            "mode": "explicit-composition" if compare_kernels else "matched-backend",
            "backends": sorted(kernel_backends),
            "matched_backend": matched_backend,
        },
        "compute_cap_diagnostic": cpu_comparison,
        "candidates": records,
        "rankings": rankings,
        "winners": winners,
        "limitations": [
            "single host and loopback network",
            "diagnostic comparison, not a canonical EvidenceReport",
            "rankings require exact matched measured workloads and the declared kernel comparison policy",
            "rankings require matching verifier contracts; mixed-assurance observations remain available without a winner",
            "application-body rankings additionally require identical counter coverage; CPU and latency retain their own matched workload windows",
            "cross-kernel composition rankings require source, numeric and captured output identity; they are not CPU-only speedups",
            "does not establish model quality, energy, price, adversarial security, or non-collusion",
        ],
    }


def _wait_for_ready(
    client: httpx.Client,
    process: Any,
    deadline: float,
    progress: ProgressCallback | None,
) -> None:
    started = time.monotonic()
    last_status: tuple[str, str] | None = None
    next_update = started
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise LoopbackBenchmarkError("benchmark dashboard exited during startup")
        try:
            snapshot = client.get("/api/snapshot").raise_for_status().json()
        except (httpx.HTTPError, ValueError):
            time.sleep(0.2)
            continue
        run = _run_state(snapshot)
        phase = str(run.get("phase", "starting"))
        startup_step = str(run.get("startup_step", "dashboard"))
        if time.monotonic() >= deadline:
            break
        if phase == "ready":
            return
        status = (phase, startup_step)
        now = time.monotonic()
        if progress is not None and (status != last_status or now >= next_update):
            labels = {
                "dashboard": "Starting benchmark dashboard",
                "inference": "Loading inference role",
                "preparation": "Loading preparation role",
                "inventory": "Preparing offline inventory",
            }
            label = labels.get(startup_step, f"Starting benchmark ({startup_step})")
            progress(f"{label} ({int(now - started)}s)")
            last_status = status
            next_update = now + 10
        if phase == "error":
            raise LoopbackBenchmarkError(str(run.get("error") or "benchmark startup failed"))
        time.sleep(0.2)
    step = last_status[1] if last_status is not None else "dashboard"
    raise LoopbackBenchmarkError(f"benchmark startup timed out during {step}")


def _run_once(
    client: httpx.Client,
    process: Any,
    *,
    prompt: str | list[dict[str, str]],
    max_output_tokens: int,
    timeout_seconds: float,
    progress: ProgressCallback | None = None,
    progress_label: str = "Benchmark run",
    temperature: float | None = None,
    capture_output_digest: bool = False,
    local_runtime=None,
    _numeric_request=None,
    _work_deadline=None,
) -> dict[str, Any] | str:
    from .response_execution import _validate_output_digest_capture, _validate_request_temperature
    from .prompt_input import is_token_input, reject_prepared_input
    reject_prepared_input(prompt)
    if local_runtime is None and is_token_input(prompt):
        raise LoopbackBenchmarkError("token IDs cannot use HTTP dispatch")

    capture_output_digest = _validate_output_digest_capture(capture_output_digest)
    temperature = _validate_request_temperature(temperature)
    run_id = _numeric_request.run_id if _numeric_request is not None else f"bench-{secrets.token_hex(16)}"
    payload: dict[str, Any] = {
        "prompt": prompt,
        "max_output_tokens": max_output_tokens,
        "request_id": run_id,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    started = time.monotonic()
    deadline = started + timeout_seconds
    if _work_deadline is not None:
        deadline = min(deadline, _work_deadline)
        if started >= deadline:
            raise LoopbackBenchmarkError("benchmark work deadline expired")
    if local_runtime is not None:
        from .response_execution import run_local
        barrier_window = None
        with suppress(Exception):
            from .benchmark_replicated_diagnostics import register_local_window
            barrier_window = register_local_window(local_runtime, run_id, deadline=deadline)
        def dispatch():
            return run_local(local_runtime, prompt=prompt, max_output_tokens=max_output_tokens,
                             run_id=run_id, temperature=temperature, deadline=deadline)

        try:
            if is_token_input(prompt):
                from .dashboard import _raise_dashboard_boundary
                from .planned_client import _capture_worker
                # Local dispatch bypasses HTTP's fixed error presentation. Keep
                # provider arguments and nested failures in dashboard custody.
                outcome = _capture_worker(dispatch)
                if outcome.error is not None:
                    _raise_dashboard_boundary(outcome, cache=local_runtime._new_transport_cache(),
                                              ordinary_error=LoopbackBenchmarkError)
                snapshot, record = outcome.value
            else:
                try:
                    snapshot, record = dispatch()
                except TimeoutError as exc:
                    raise LoopbackBenchmarkError(str(exc)) from exc
            run = _run_state(snapshot)
            if (code := _verified_numeric_record(_numeric_request, record, run)) is not None:
                return code
            accepted = _accepted_response_record(record, run,
                                                capture_output_digest=capture_output_digest)
            if barrier_window is not None:
                with suppress(Exception):
                    result = barrier_window.collect()
                    if result is not None:
                        accepted["barrier_diagnostics"] = result
            return accepted
        finally:
            if barrier_window is not None:
                with suppress(Exception):
                    barrier_window.discard()
    response = client.post(
        "/api/run",
        json=payload,
    )
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise LoopbackBenchmarkError("benchmark run was rejected") from exc

    next_update = started + 10
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise LoopbackBenchmarkError("benchmark dashboard exited during a run")
        try:
            snapshot = client.get("/api/snapshot").raise_for_status().json()
        except (httpx.HTTPError, ValueError):
            time.sleep(0.2)
            continue
        run = _run_state(snapshot)
        now = time.monotonic()
        if now >= deadline:
            break
        if progress is not None and now >= next_update:
            progress(f"{progress_label} ({int(now - started)}s)")
            next_update = now + 10
        if run.get("run_id") != run_id or run.get("active_run") is not None:
            time.sleep(0.2)
            continue
        if run.get("phase") not in {"ready", "error"}:
            time.sleep(0.2)
            continue
        try:
            record = client.get(f"/api/runs/{run_id}").raise_for_status().json()
        except (httpx.HTTPError, ValueError) as exc:
            if run.get("phase") == "error" or run.get("error"):
                raise LoopbackBenchmarkError(
                    "benchmark execution failed"
                ) from exc
            raise LoopbackBenchmarkError("benchmark record could not be read") from exc
        if _numeric_request is not None:
            # Rows can be visible before their executor retires. Join even
            # for a purported success: HTTP cannot outrank a private witness.
            runtime = process.runtime
            with runtime._lock:
                worker = runtime._run_workers.get(run_id)
            if worker is None:
                raise LoopbackBenchmarkError("benchmark request owner unavailable")
            worker.join(max(0, deadline - time.monotonic()))
            if worker.is_alive() or time.monotonic() >= deadline:
                break
            from .planned_client import _WorkerOutcome, _resolve_owned
            with runtime._lock:
                outcome = runtime._run_outcomes.get(run_id)
                active = runtime._active_run
            if _numeric_request.code is not None:
                if type(outcome) is not _WorkerOutcome:
                    raise LoopbackBenchmarkError("benchmark request outcome unavailable")
                _resolve_owned(outcome)
                if active is not None or runtime._stopping.is_set():
                    raise LoopbackBenchmarkError("benchmark request did not retire cleanly")
        if (code := _verified_numeric_record(_numeric_request, record, run)) is not None:
            return code
        if record.get("status") != "completed":
            return _accepted_response_record(record, run, capture_output_digest=capture_output_digest)
        if time.monotonic() >= deadline:
            break
        return _accepted_response_record(record, run, capture_output_digest=capture_output_digest)
    raise LoopbackBenchmarkError("benchmark run did not complete before timeout")


def _verified_numeric_record(request, record, run):
    from .response_execution import _BenchmarkNumericRequest, _NUMERIC_REFUSAL

    # JSON only corroborates the privately verified owned row. No name, text
    # or code from the transport can grant refusal authority.
    if type(request) is not _BenchmarkNumericRequest or request.code is None:
        return None
    if (request.code is _NUMERIC_REFUSAL and type(record) is dict and record.get("status") == "failed"
            and record.get("run_id") == request.run_id and run.get("run_id") == request.run_id
            and run.get("active_run") is None and run.get("phase") == "ready"):
        return _NUMERIC_REFUSAL
    raise LoopbackBenchmarkError("benchmark numeric refusal conflicts with request record")


def _accepted_response_record(record, run, *, capture_output_digest):
    if record.get("status") != "completed":
        from .benchmark_history import _SAFE_FAILURE
        failure_record = record.get("failure")
        failure_record = failure_record if type(failure_record) is dict else {}
        failure = failure_record.get("type")
        if type(failure) is not str or not _SAFE_FAILURE.fullmatch(failure):
            failure = "unknown failure"
        raise LoopbackBenchmarkError(f"benchmark run failed: {failure}",
                                     failure_diagnostics=failure_record.get("diagnostics"))
    if run.get("phase") == "error" or run.get("error"):
        # Report staging can succeed before response finalization fails.
        raise LoopbackBenchmarkError("benchmark execution failed")
    for key in ("sampling", "generation"):
        if isinstance(run.get(key), dict):
            record[key] = run[key]
    return _report_record(record, capture_output_digest=capture_output_digest)


def _run_loopback_benchmark(
    *,
    _cleanup_owner,
    model: str,
    model_id: str | None,
    tiny: bool,
    prompt: str | list[dict[str, str]],
    max_output_tokens: int,
    warmups: int,
    repetitions: int,
    timeout_seconds: float,
    show_dashboard: bool = False,
    progress: ProgressCallback | None = None,
    experiment: Experiment | None = None,
    inventory_policy: str | None = None,
    bundle_compression: str | None = None,
    prefill_cache_mib: int = 0,
    prefill_cache_mode: str = "exact",
    prefill_cache_bound_tokens: int | None = None,
    warmup_prompt: str | list[dict[str, str]] | None = None,
    prompt_sequence: tuple[Any, ...] | list[Any] | None = None,
    _cohort_salt: bytes | None = None,
    temperature: float | None = None,
    capture_output_digest: bool = False,
    docker: bool = False,
    docker_image: str | None = None,
    docker_network=None,
    wan=None,
    emulate_wan: bool = False,
    backend: str | None = None,
    memory_budget_bytes: int | None = None,
    memory_safety_margin_percent: int = 25,
    local_dispatch: bool = False,
    public_model_ready: bool = False,
    _input_bindings=None,
    _local_graceful_stop: bool = False,
    _work_deadline: float | None = None,
) -> dict[str, Any] | str:
    from pllm.deployment.wan import BENCHMARK_WAN, WanConditions
    from .benchmark_delegated import admit_options, is_buffered
    from .prompt_input import admit_benchmark_prompts
    from .response_execution import preflight_token_source
    prompt, prompt_sequence, warmup_prompt = admit_benchmark_prompts(
        prompt, prompt_sequence, warmup_prompt, experiment=experiment, local_dispatch=local_dispatch,
        outputs=max_output_tokens, warmups=warmups, repetitions=repetitions)
    source_input = preflight_token_source(experiment, (prompt, warmup_prompt, *(prompt_sequence or ())))

    delegated = is_buffered(experiment)
    if delegated:
        admit_options(experiment, backend=backend, docker=docker, docker_image=docker_image,
            docker_network=docker_network, emulate_wan=emulate_wan, cache_bytes=prefill_cache_mib << 20,
            cache_mode=prefill_cache_mode, cache_bound=prefill_cache_bound_tokens,
            inventory_policy=inventory_policy, bundle_compression=bundle_compression,
            temperature=temperature, output_tokens=max_output_tokens,
            requests=warmups + repetitions * (len(prompt_sequence) if prompt_sequence is not None else 1))
        backend, temperature, inventory_policy = "native", 0.0, "none"
    from .benchmark_memory import process_memory
    memory_before = process_memory()
    if wan is not None and type(wan) is not WanConditions:
        raise TypeError("wan must be WanConditions")
    if type(emulate_wan) is not bool:
        raise TypeError("emulate_wan must be boolean")
    if emulate_wan:
        wan = wan or BENCHMARK_WAN
        docker = backend != "native"
        if docker_network is not None and docker_network.bytes_per_second is not None:
            raise ValueError("WAN emulation owns rates; Docker link rate cannot also be set")
    from .response_execution import _validate_output_digest_capture, _validate_request_temperature

    capture_output_digest = _validate_output_digest_capture(capture_output_digest)
    temperature = _validate_request_temperature(temperature)
    from .benchmark_context import context_bytes, validate_context
    if prompt_sequence is not None:
        if (
            not isinstance(prompt_sequence, (list, tuple))
            or not 1 <= len(prompt_sequence) <= 32
        ):
            raise ValueError(
                "prompt sequence requires 1-32 nonempty contexts of at most 16384 bytes"
            )
        if (
            experiment is not None
            and warmups + repetitions * len(prompt_sequence) > experiment.budget.requests
        ):
            raise ValueError("prompt sequence exceeds the Experiment request budget")
        prompt_sequence = tuple(validate_context(value, budget=None if experiment is None else experiment.budget,
            output_tokens=max_output_tokens, requests=warmups + repetitions * len(prompt_sequence))
            for value in prompt_sequence)
        prompt = prompt_sequence[0]
    selected_inventory_rows = None
    if experiment is not None:
        resolved = experiment.resolve()
        if "inventory" in experiment.pipeline.components:
            if inventory_policy is not None and inventory_policy != resolved.inventory_policy:
                raise ValueError("benchmark inventory flag conflicts with immutable Experiment")
            inventory_policy = resolved.inventory_policy
            selected_inventory_rows = resolved.prepared_inventory_rows
        if "delivery" in experiment.pipeline.components:
            if bundle_compression is not None and bundle_compression != resolved.bundle_compression:
                raise ValueError("benchmark bundle encoding conflicts with immutable Experiment")
            bundle_compression = resolved.bundle_compression
    inventory_policy = inventory_policy or "prewarm"
    bundle_compression = bundle_compression or "none"
    if inventory_policy not in ({"none"} if delegated else {"prewarm", "request-sized"}):
        raise ValueError("inventory policy must be prewarm or request-sized")
    if bundle_compression not in {"none", "zlib", "artifacts", "artifacts-zlib"}:
        raise ValueError("bundle compression must be none, zlib, artifacts, or artifacts-zlib")
    if type(public_model_ready) is not bool:
        raise ValueError("public model readiness must be a boolean")
    if public_model_ready:
        prepared = (
            experiment is not None and resolved.client_runtime == "masked_transformer_v1"
            and resolved.privacy_mode == "public" and resolved.requires_preparation
            and inventory_policy == "request-sized" and not resolved.background_inventory_refill
        )
        source_present = experiment is not None and (
            resolved.client_runtime in {"compiled_offset_v1", "compiled_gkm_v1"}
        )
        if (not (prepared or (source_present and repetitions == 1))
                or backend != "native" or docker or warmups or prompt_sequence is not None):
            raise ValueError(
                "public model staging requires native prepared responses with on-demand inventory, "
                "or one native offset or GKM response, without warmups or prompt sequences"
            )
    if type(prefill_cache_mib) is not int or not 0 <= prefill_cache_mib <= 256:
        raise ValueError("prefill cache must be in [0, 256] MiB")
    if experiment is not None:
        resolved = experiment.resolve()
        if resolved.prefix_cache_bytes:
            if prefill_cache_mib not in {0, resolved.prefix_cache_bytes >> 20} or (
                prefill_cache_bound_tokens is not None
                and prefill_cache_bound_tokens != resolved.prefix_cache_bound_tokens
            ):
                raise ValueError("benchmark cache flags conflict with immutable Experiment")
            prefill_cache_mib = max(1, resolved.prefix_cache_bytes >> 20)
            prefill_cache_mode = "prefix"
            prefill_cache_bound_tokens = resolved.prefix_cache_bound_tokens
    if prefill_cache_mode == "prefix":
        if (
            prefill_cache_mib < 1
            or type(prefill_cache_bound_tokens) is not int
            or not 2 <= prefill_cache_bound_tokens <= 4096
        ):
            raise ValueError("prefix cache requires memory and a fixed 2-4096 token input bound")
    elif prefill_cache_mode != "exact" or prefill_cache_bound_tokens is not None:
        raise ValueError("prefix cache bound requires prefix mode")
    if warmup_prompt is not None:
        if not warmups:
            raise ValueError("distinct warmup prompt requires at least one warmup")
        try:
            warmup_prompt = validate_context(warmup_prompt,
                budget=None if experiment is None else experiment.budget, output_tokens=max_output_tokens,
                requests=warmups + repetitions * (len(prompt_sequence) if prompt_sequence is not None else 1))
        except ValueError as exc:
            raise ValueError("warmup context is invalid") from exc
    if _cohort_salt is None:
        _cohort_salt = secrets.token_bytes(32)
    global _DASHBOARD_PORT, _DASHBOARD_TOKEN
    if _DASHBOARD_PORT is None:
        _DASHBOARD_PORT = _free_port()
    if _DASHBOARD_TOKEN is None:
        _DASHBOARD_TOKEN = secrets.token_urlsafe(32)
    port = _DASHBOARD_PORT
    roles = ("client", "preparation", "inference")
    effective_tiny = tiny
    if experiment is not None:
        if tiny:
            raise ValueError("Experiment pipelines cannot use the generated tiny model")
        experiment.resolve()
        from pllm.profiles import resolve_runtime_composition
        from pllm.roles.topology import graph_for_runtime

        runtime_options = resolve_runtime_composition(experiment.pipeline)
        if runtime_options is None:
            raise ValueError("Experiment profile is not supported by local benchmarking")
        roles = tuple(role.id for role in graph_for_runtime(runtime_options).roles)
        effective_tiny = experiment.pipeline.model.kind == "tiny"
        model = experiment.pipeline.model.source
        from pllm.model_loader import expected_model_id

        resolved_model_id = expected_model_id(experiment.pipeline.model)
    else:
        resolved_model_id = model_id or ("pllm-benchmark-tiny" if tiny else model)
    startup_inventory_rows = (
        min(64, len(context_bytes(prompt)) + max_output_tokens + 20) if effective_tiny else 64
    )
    if selected_inventory_rows is not None:
        startup_inventory_rows = selected_inventory_rows
    if delegated:
        startup_inventory_rows = 0
    from pllm.runtime.dashboard import DashboardConfig, create_dashboard_app
    from pllm.runtime.telemetry import local_stage_body_snapshot

    candidate = Path(model).expanduser()
    model_path = None if effective_tiny else candidate.resolve() if candidate.exists() else model
    config = DashboardConfig(
        host="127.0.0.1",
        port=port,
        model_path=model_path,
        model_id=resolved_model_id,
        default_max_output_tokens=max_output_tokens,
        history_path=":memory:",
        startup_inventory_rows=startup_inventory_rows,
        defer_inventory_until_request=inventory_policy == "request-sized",
        bundle_compression=bundle_compression,
        prefill_cache_mib=prefill_cache_mib,
        prefill_cache_mode=prefill_cache_mode,
        prefill_cache_bound_tokens=prefill_cache_bound_tokens,
        experiment=experiment,
        temperature=temperature,
        capture_output_digest=capture_output_digest,
        otel_token=_DASHBOARD_TOKEN,
        docker=docker,
        docker_image=docker_image,
        docker_network=docker_network,
        wan=wan if emulate_wan else None,
        backend=backend,
        memory_budget_bytes=memory_budget_bytes,
        memory_safety_margin_percent=memory_safety_margin_percent,
        memory_input_tokens=(None if experiment is not None else max(
            256, max(len(context_bytes(value)) for value in (
                *(prompt_sequence or (prompt,)), *((warmup_prompt,) if warmup_prompt is not None else ())
            )) + 256)),
        request_timeout_seconds=timeout_seconds,
        _stage_public_model=public_model_ready,
        _local_graceful_stop=_local_graceful_stop,
    )
    origin = f"http://127.0.0.1:{port}"
    dashboard_app = create_dashboard_app(config)
    from .prompt_input import bind_input, check_input_binding, is_token_input, retain_source_preview
    contexts = (prompt, warmup_prompt, *(prompt_sequence or ()))
    bindings = tuple(_input_bindings) if _input_bindings is not None else tuple(
        bind_input(experiment, experiment, value) for value in contexts if is_token_input(value))
    if source_input is not None:
        bindings = tuple(item if item.source_preview is not None else retain_source_preview(item, source_input)
                         for item in bindings)
    for value in contexts:
        if is_token_input(value):
            binding = next((item for item in bindings if item.ids is value["ids"]), None)
            if binding is None:
                raise ValueError("token input lost original Experiment custody")
            check_input_binding(value, experiment, binding)
    dashboard_app.state.dashboard_runtime._input_bindings = bindings
    if source_input is not None:
        def recheck_input():
            selected = dashboard_app.state.dashboard_runtime.config.experiment
            for binding in bindings:
                check_input_binding({"kind": "token_ids", "ids": binding.ids}, selected, binding)
            source_input[2]()
        dashboard_app.state.dashboard_runtime._input_preflight = recheck_input
    from .benchmark_resources import ProcessMemorySampler
    from .shutdown import defer_termination_signals
    memory_sampler = ProcessMemorySampler(dashboard_app.state.dashboard_runtime) if not docker else None
    _cleanup_owner.runtime = dashboard_app.state.dashboard_runtime
    _cleanup_owner.memory_sampler = memory_sampler
    from .benchmark_failure import FailureDiagnostics, capture_failure, observe_failure
    dashboard_app.state.dashboard_runtime._benchmark_failure_diagnostics = FailureDiagnostics(
        dashboard_app.state.dashboard_runtime, memory_sampler)
    if memory_sampler is not None:
        _cleanup_owner.sampler_launch_attempted = True
        memory_sampler.start()

    def stage_snapshot() -> dict[tuple[str, str, str], int]:
        return dashboard_app.state.dashboard_runtime.store.stage_body_snapshot(
            client_local=local_stage_body_snapshot()
        )

    handle = _DashboardHandle(dashboard_app, port)
    _cleanup_owner.handle = handle
    _cleanup_owner.progress = progress
    previous_sigterm: Any = None

    def terminate(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        _cleanup_owner.previous_sigterm = previous_sigterm
        signal.signal(signal.SIGTERM, terminate)
    from .benchmark_history import BenchmarkHistory
    from .dashboard import _lifecycle_carrier
    from .planned_client import _OwnedFatalCapsule, _WorkerOutcome, _capture_worker, _settle_owned
    from .response_execution import _BenchmarkNumericRequest, _NUMERIC_REFUSAL
    operation = _WorkerOutcome()
    _cleanup_owner.operation = operation
    operation_cache = _cleanup_owner._new_transport_cache()
    numeric_refusal = False
    try:
        startup_deadline = time.monotonic() + timeout_seconds
        if _work_deadline is not None:
            startup_deadline = min(startup_deadline, _work_deadline)
            if time.monotonic() >= startup_deadline:
                raise LoopbackBenchmarkError("benchmark work deadline expired")
        if source_input is not None:
            source_input[2]()
        handle.start(startup_deadline)
        _wait_for_dashboard_listener(handle, origin, startup_deadline)
        if show_dashboard:
            webbrowser.open(origin)
        with httpx.Client(base_url=origin, timeout=5.0) as client:
            stage_snapshots: dict[str, Any] | None = (
                {"before_ready": stage_snapshot(), "warmups": [], "runs": []}
                if "preparation" in roles
                else None
            )
            _wait_for_ready(
                client,
                handle,
                startup_deadline,
                progress,
            )
            runtime = dashboard_app.state.dashboard_runtime

            def run_once(**options):
                if _work_deadline is not None:
                    options["_work_deadline"] = _work_deadline
                history = getattr(runtime, "history", None)
                if type(history) is not BenchmarkHistory or history.path != ":memory:":
                    return _run_once(client, handle, **options)
                request = _BenchmarkNumericRequest(f"bench-{secrets.token_hex(16)}", history)
                with runtime._lock:
                    runtime._benchmark_numeric_request = request
                try:
                    result = _run_once(client, handle, _numeric_request=request, **options)
                    if result is _NUMERIC_REFUSAL and request.code is not _NUMERIC_REFUSAL:
                        raise LoopbackBenchmarkError("benchmark failure witness unavailable")
                    return result
                finally:
                    with runtime._lock:
                        runtime._benchmark_numeric_request = None

            if source_input is not None:
                source_input[2]()
            if runtime.memory_preflight is not None:
                docker = runtime.memory_preflight["selected_backend"] == "docker"
            inventory_audit = (runtime._client.privacy_audit if runtime._client is not None else None)
            def resources():
                topology = runtime._topology
                sampler = getattr(topology, "resource_samples", None)
                return sampler() if sampler is not None else None
            docker_samples = {"startup": resources(), "warmups": [], "runs": []} if docker or emulate_wan else None
            if stage_snapshots is not None:
                stage_snapshots["after_ready"] = stage_snapshot()
            initial_preparation_audit = (
                dashboard_app.state.dashboard_runtime.initial_preparation_audit()
                if "preparation" in roles or {"worker_a", "worker_b"} <= set(roles)
                else None
            )
            client_model_ownership = (
                dashboard_app.state.dashboard_runtime.client_model_ownership()
                if roles == ("client",)
                else None
            )
            warmup_runs = []
            for index in range(warmups):
                if progress is not None:
                    progress(f"Running warmup {index + 1}/{warmups}")
                before = stage_snapshot() if stage_snapshots is not None else None
                docker_before = resources() if docker or emulate_wan else None
                run = run_once(
                    prompt=warmup_prompt if warmup_prompt is not None else prompt,
                    max_output_tokens=max_output_tokens,
                    timeout_seconds=timeout_seconds,
                    progress=progress,
                    progress_label=f"Warmup {index + 1}/{warmups} running",
                    temperature=temperature,
                    capture_output_digest=capture_output_digest,
                    local_runtime=runtime if local_dispatch else None,
                )
                if docker_samples is not None:
                    docker_samples["warmups"].append({"before": docker_before, "after": resources()})
                if stage_snapshots is not None and before is not None:
                    after = stage_snapshot()
                    stage_snapshots["warmups"].append((before, after))
                if run is _NUMERIC_REFUSAL:
                    numeric_refusal = True
                    break
                warmup_runs.append(run)
            runs = []
            measured_prompts = (prompt,) if prompt_sequence is None else prompt_sequence
            for index in range(0 if numeric_refusal else repetitions * len(measured_prompts)):
                current_prompt = measured_prompts[index % len(measured_prompts)]
                if progress is not None:
                    progress(
                        f"Running measurement {index + 1}/{repetitions * len(measured_prompts)}"
                    )
                before = stage_snapshot() if stage_snapshots is not None else None
                docker_before = resources() if docker or emulate_wan else None
                run = run_once(
                    prompt=current_prompt,
                    max_output_tokens=max_output_tokens,
                    timeout_seconds=timeout_seconds,
                    progress=progress,
                    progress_label=f"Measurement {index + 1}/{repetitions * len(measured_prompts)} running",
                    temperature=temperature,
                    capture_output_digest=capture_output_digest,
                    local_runtime=runtime if local_dispatch else None,
                )
                if docker_samples is not None:
                    docker_samples["runs"].append({"before": docker_before, "after": resources()})
                if stage_snapshots is not None and before is not None:
                    after = stage_snapshot()
                    stage_snapshots["runs"].append((before, after))
                if run is _NUMERIC_REFUSAL:
                    numeric_refusal = True
                    break
                if prompt_sequence is not None:
                    run["context_index"] = index % len(measured_prompts)
                    run["sequence_repetition"] = index // len(measured_prompts)
                runs.append(run)
            cold_process_cpu = dashboard_app.state.dashboard_runtime.cold_process_cpu()
            client_body_placement = dashboard_app.state.dashboard_runtime.client_body_placement()
            if memory_sampler is not None:
                memory_sampler.finish_measurement()
    except BaseException as exc:
        # Register the semantic operation carrier before fallible normalization;
        # physical custody alone is never permission to import that failure.
        _cleanup_owner.operation = _WorkerOutcome(error=exc)
        operation = _lifecycle_carrier(_cleanup_owner.operation, cache=operation_cache)
        _cleanup_owner.operation = operation
    # Leave original handlers before any formatting/framework transport. Every
    # independent teardown attempt contributes its FULL carrier to this owner.
    settled = _cleanup_owner._resume_cleanup()
    pre_teardown_diagnostics = _cleanup_owner.observation.value
    native_memory = _cleanup_owner.sampled.value
    if settled.error is not None:
        from .response_execution import _raise_owned_presentation
        _raise_owned_presentation(_OwnedFatalCapsule(settled))
    if numeric_refusal:
        guard = dashboard_app.state.dashboard_runtime._memory_guard
        if not _cleanup_owner.cleanup_complete or (guard is not None and guard.error is not None):
            raise LoopbackBenchmarkError("benchmark runtime checks failed")
        # This is not a report or a successful sample. The scalar traverses
        # the normal boundary as a value only if all lifecycle settlement wins.
        _cleanup_owner.numeric_refusal_verified = True
        return _NUMERIC_REFUSAL

    report = build_loopback_report(
        model_id=resolved_model_id,
        tiny=effective_tiny,
        max_output_tokens=max_output_tokens,
        warmup_runs=warmup_runs,
        runs=runs,
        roles=roles,
        initial_preparation_audit=initial_preparation_audit,
        inventory_policy=inventory_policy,
        bundle_compression=bundle_compression,
        prefill_cache_mib=prefill_cache_mib,
        prefill_cache_mode=prefill_cache_mode,
        prefill_cache_bound_tokens=prefill_cache_bound_tokens,
        warmup_prompt_digest=hashlib.sha256(
            b"pllm.benchmark.prompt.v1\0" + _cohort_salt + context_bytes(warmup_prompt or prompt)
        ).hexdigest(),
        prompt_digest=hashlib.sha256(
            b"pllm.benchmark.prompt.v1\0" + _cohort_salt + context_bytes(prompt)
        ).hexdigest(),
        prompt_sequence_digest=(
            hashlib.sha256(
                b"pllm.benchmark.context-sequence.v1\0"
                + _cohort_salt
                + json.dumps(prompt_sequence, ensure_ascii=False, separators=(",", ":")).encode()
            ).hexdigest()
            if prompt_sequence is not None
            else None
        ),
        source_lock_digest=dashboard_app.state.dashboard_runtime.source_lock_digest,
        client_model_ownership=client_model_ownership,
        cold_process_cpu=cold_process_cpu,
        stage_snapshots=stage_snapshots,
        wan=wan,
        temperature=temperature,
        capture_output_digest=capture_output_digest,
        runtime_contract=dashboard_app.state.dashboard_runtime._runtime_contract if delegated else None,
    )
    if prompt_sequence is not None:
        report["configuration"].update(
            sequence_length=len(prompt_sequence), sequence_repetitions=repetitions
        )
    report["client_body_placement"] = client_body_placement
    report["native_process_memory"] = native_memory
    from ._retirement_observation import UNAVAILABLE, report as retirement_report
    try:
        report["owned_provider_retirement"] = dashboard_app.state.dashboard_runtime.owned_provider_retirement
    except BaseException:
        report["owned_provider_retirement"] = retirement_report(UNAVAILABLE)
    # handle.close() has run the ordinary supervisor retirement/reap path. Read
    # only its cached wait4 results; never relabel the pre-teardown RSS sample as
    # final OS HWM or compete with the isolated client's multiprocessing owner.
    from .process_usage import provider_lifetime_usage
    cpu_kernel = (experiment is None or
                  experiment.pipeline.components["kernels"].component == "pllm/cpu")
    report["provider_lifetime_usage"] = provider_lifetime_usage(
        dashboard_app.state.dashboard_runtime._topology, roles,
        local_cpu_loopback=not docker and not emulate_wan and cpu_kernel,
        source_present=dashboard_app.state.dashboard_runtime.source_lock_digest is not None)
    report["client_process_memory"] = {
        "scope": "client and in-process dashboard; excludes provider processes and OS file cache",
        "peak_scope": "process lifetime; multiple candidates require fresh processes for comparison",
        "before": memory_before,
        "after": process_memory(),
    }
    from .client_memory_scope import client_memory_report
    report["client_owned_memory"] = client_memory_report(
        memory_sampler, report["client_process_memory"]["after"])
    from .client_memory_scope import client_lifetime_manifest
    report["client_owned_memory"]["lifetime_owner"] = client_lifetime_manifest(
        memory_sampler, dashboard_app.state.dashboard_runtime._topology, roles,
        # Native WAN's exact owner uses a local relay thread; the manifest still
        # rejects remote/container/custom owners and requires relay retirement.
        local_cpu_loopback=not docker and cpu_kernel)
    report["memory_preflight"] = dashboard_app.state.dashboard_runtime.memory_preflight
    guard = dashboard_app.state.dashboard_runtime._memory_guard
    if guard is not None:
        report["checks"]["memory_guard_passed"] = guard.error is None
        report["checks"]["passed"] = report["checks"]["passed"] and guard.error is None
        report["memory_guard"] = {
            "minimum_host_available_bytes": guard.minimum_available_bytes,
            "maximum_host_swap_growth_bytes": guard.maximum_swap_growth_bytes,
            "tripped": guard.error is not None,
            "scope": "0.25-second host pressure samples; not a peak client-memory measurement",
        }
    report["configuration"]["provider_backend"] = "docker" if docker else "native"
    if public_model_ready:
        report["configuration"]["public_model_ready"] = True
        report["public_model_setup"] = dashboard_app.state.dashboard_runtime._public_model_setup
        checks = report["checks"]
        def staged_request(run):
            inventory, privacy = run["inventory"], run["privacy"]
            required = inventory.get("required")
            fresh_material = (
                type(required) is int and required > 0 and inventory.get("generated") == required
                if prepared else required == 0 and privacy.get("online_steps", 0) > 0
            )
            return privacy.get("bundle_network_bytes") == 0 and inventory.get("reused") == 0 and fresh_material

        checks["public_model_ready"] = (
            report["public_model_setup"] is not None and len(runs) == repetitions
            and all(staged_request(run) for run in runs)
        )
        checks["passed"] = checks["passed"] and checks["public_model_ready"]
    if "preparation" in roles and inventory_audit is not None:
        from .prepared_accounting import material_accounting
        report["prepared_material_accounting"] = material_accounting(inventory_audit.to_dict())
    if docker:
        report["configuration"]["provider_backend"] = "docker"
        report["configuration"]["link_conditions_digest"] = docker_network.digest if docker_network is not None else None
        report["docker_accounting"] = {
            "schema": "pllm.docker_benchmark_accounting.v1",
            "scope": "co-located Linux provider containers; host client",
            "cpu_scope": "cgroup lifetime CPU includes resource sampler",
            "network_scope": "directed non-overlapping service IPv4/TCP counters plus separately scoped interface totals",
            "full_wire_bytes": None,
            "samples": docker_samples,
        }
    if emulate_wan:
        from pllm.metrics import wan_readiness
        report["configuration"]["link_conditions_digest"] = docker_network.digest if docker_network is not None else None
        report["configuration"]["wan_emulation"] = True
        report["configuration"]["wan_emulation_digest"] = wan.digest
        if not docker:
            report["native_network_accounting"] = {
                "schema": "pllm.native_network_accounting.v1", "samples": docker_samples,
                "scope": "native shared TCP-stream caps; kernel headers/retransmissions and telemetry excluded",
            }
        report["wan_readiness"] = wan_readiness(report, wan)
    if experiment is not None:
        report["experiment"] = {
            "name": experiment.name,
            "configuration_digest": experiment.configuration_digest(),
            "pipeline_digest": experiment.pipeline.digest(),
        }
    if not report["checks"]["passed"]:
        raise LoopbackBenchmarkError("benchmark runtime or privacy checks failed",
            failure_diagnostics=capture_failure(dashboard_app.state.dashboard_runtime,
                                                observation=pre_teardown_diagnostics))
    if not _cleanup_owner.cleanup_complete:
        raise RuntimeError("benchmark cleanup remains pending")
    return _BenchmarkReport(report, _cleanup_owner._transport_custody)


def run_loopback_benchmark(
    *,
    model: str,
    model_id: str | None,
    tiny: bool,
    prompt: str | list[dict[str, str]],
    max_output_tokens: int,
    warmups: int,
    repetitions: int,
    timeout_seconds: float,
    show_dashboard: bool = False,
    progress: ProgressCallback | None = None,
    experiment: Experiment | None = None,
    inventory_policy: str | None = None,
    bundle_compression: str | None = None,
    prefill_cache_mib: int = 0,
    prefill_cache_mode: str = "exact",
    prefill_cache_bound_tokens: int | None = None,
    warmup_prompt: str | list[dict[str, str]] | None = None,
    prompt_sequence: tuple[Any, ...] | list[Any] | None = None,
    _cohort_salt: bytes | None = None,
    temperature: float | None = None,
    capture_output_digest: bool = False,
    docker: bool = False,
    docker_image: str | None = None,
    docker_network=None,
    wan=None,
    emulate_wan: bool = False,
    backend: str | None = None,
    memory_budget_bytes: int | None = None,
    memory_safety_margin_percent: int = 25,
    local_dispatch: bool = False,
    public_model_ready: bool = False,
    _input_bindings=None,
    _refusal_attempt=None,
    _local_graceful_stop: bool = False,
    _work_deadline: float | None = None,
) -> dict[str, Any]:
    """Run ordinary loopback roles; None preserves SDK sampling, 0 requests greedy."""
    from .prompt_input import admit_benchmark_prompts
    from .response_execution import _LoopbackRefusalAttempt, _NUMERIC_REFUSAL, _raise_owned_presentation
    if type(_refusal_attempt) is _LoopbackRefusalAttempt:
        _refusal_attempt.marker = None
    prompt, prompt_sequence, warmup_prompt = admit_benchmark_prompts(
        prompt, prompt_sequence, warmup_prompt, experiment=experiment, local_dispatch=local_dispatch,
        outputs=max_output_tokens, warmups=warmups, repetitions=repetitions)
    if experiment is not None:
        from pllm._decoder_admission import require_decoder_experiment
        require_decoder_experiment(experiment)
    validate_benchmark_timeout(timeout_seconds, experiment=experiment)
    if _work_deadline is not None and (not local_dispatch or not math.isfinite(_work_deadline)
                                       or _work_deadline <= time.monotonic()):
        raise LoopbackBenchmarkError("benchmark work deadline expired or invalid")
    with _DASHBOARD_LOCK:
        from .dashboard import _launch_primary, _lifecycle_carrier, _raise_dashboard_boundary
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned
        # Retired dashboards can retain native arrays through Python cycles.
        # Release them before pricing another candidate's live host headroom.
        gc.collect()
        cleanup_owner = _BenchmarkCleanupOwner()
        escaped_cache = cleanup_owner._new_transport_cache()
        terminal_cache = cleanup_owner._new_transport_cache()
        cleanup_owner.captured_outcome = _capture_worker(_run_loopback_benchmark,
            _cleanup_owner=cleanup_owner,
            model=model,
            model_id=model_id,
            tiny=tiny,
            prompt=prompt,
            max_output_tokens=max_output_tokens,
            warmups=warmups,
            repetitions=repetitions,
            timeout_seconds=timeout_seconds,
            show_dashboard=show_dashboard,
            progress=progress,
            experiment=experiment,
            docker=docker,
            docker_image=docker_image,
            docker_network=docker_network,
            wan=wan,
            emulate_wan=emulate_wan,
            backend=backend,
            memory_budget_bytes=memory_budget_bytes,
            memory_safety_margin_percent=memory_safety_margin_percent,
            inventory_policy=inventory_policy,
            bundle_compression=bundle_compression,
            prefill_cache_mib=prefill_cache_mib,
            prefill_cache_mode=prefill_cache_mode,
            prefill_cache_bound_tokens=prefill_cache_bound_tokens,
            warmup_prompt=warmup_prompt,
            prompt_sequence=prompt_sequence,
            _cohort_salt=_cohort_salt,
            temperature=temperature,
            capture_output_digest=capture_output_digest,
            local_dispatch=local_dispatch,
            public_model_ready=public_model_ready,
            _input_bindings=_input_bindings,
            _local_graceful_stop=_local_graceful_stop,
            _work_deadline=_work_deadline,
        )
        cleanup_owner.escaped_outcome = _lifecycle_carrier(
            cleanup_owner.captured_outcome, cache=escaped_cache)
        # Keep the admission lock and the ACTUAL handle/sampler until this same
        # coordinator finishes. Escaped bookkeeping does not end recovery.
        while True:
            recovery = cleanup_owner._new_recovery_pass()
            recovery.resumed = _capture_worker(cleanup_owner._resume_cleanup)
            if recovery.resumed.error is not None:
                recovery.paused = _capture_worker(time.sleep, 0.01)
            recovery.ready = True
            if cleanup_owner.cleanup_complete and recovery.resumed.error is None:
                break
        prior = cleanup_owner.outcome
        # Only explicit semantic carriers participate. Never infer/import
        # originals from transport custody. Preserve the prior full snapshot
        # and its selected primary; escaped bookkeeping is secondary.
        cleanup_owner.presentation_outcome = _settle_owned(
            _WorkerOutcome(value=cleanup_owner.escaped_outcome.value),
            primary=_launch_primary(prior),
            secondary=(prior, cleanup_owner.escaped_outcome,
                *cleanup_owner.recovery_history[cleanup_owner.recovery_snapshot_count:]))
    result = _raise_dashboard_boundary(cleanup_owner.presentation_outcome, cache=terminal_cache,
                                      ordinary_error=LoopbackBenchmarkError)
    if result is _NUMERIC_REFUSAL:
        if not cleanup_owner.numeric_refusal_verified:
            _raise_owned_presentation(LoopbackBenchmarkError("benchmark failure witness unavailable"))
        # Outside owner lock and boundary handlers. No original or transport
        # cache is attached to this fixed presentation.
        del cleanup_owner, escaped_cache, terminal_cache, prior, recovery
        marker = _LoopbackNumericRefusal("benchmark numeric domain rejected")
        if type(_refusal_attempt) is _LoopbackRefusalAttempt:
            _refusal_attempt.marker = marker
        _raise_owned_presentation(marker)
    return result
