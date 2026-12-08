"""Observe client allocation phases through one ordinary native SDK benchmark.

Instrumentation adds overhead. Nested process samples/timings are non-additive,
and optional Python allocation tracing excludes unregistered native allocations.
Only code locations and aggregate sizes are retained; no arguments or results.
Use a fresh process/output for each diagnostic. Uninstrumented matched cohorts
remain the authority for performance and memory comparisons.
"""
from __future__ import annotations

import argparse
from contextvars import ContextVar
from functools import wraps
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import signal
import threading
import time
import tracemalloc
import weakref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--experiment", help="trusted Python module:factory")
    selection.add_argument("--fixed-placement", choices=("4+2", "8+8", "150+8"),
                           help="profile the staged WAN comparison's fixed-placement arm")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allocations", action="store_true")
    parser.add_argument("--array-owners", action="store_true",
                        help="observe weakly held decoder array roots; excludes temporary native scratch")
    parser.add_argument("--request-cpu", action="store_true",
                        help="time SDK request phases with the request thread's CPU clock")
    parser.add_argument("--fusefss", action="store_true",
                        help="profile the corresponding Paper 1 FuseFSS arm, up to 8+8")
    parser.add_argument("--max-output-tokens", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    if (args.experiment is None) != (args.prompt_file is None):
        parser.error("--prompt-file is required with --experiment only")
    if not 1 <= args.max_output_tokens <= 32:
        parser.error("output bound must be 1..32")
    if args.fusefss and args.fixed_placement not in ("4+2", "8+8"):
        parser.error("--fusefss requires --fixed-placement 4+2 or 8+8")

    from pllm.runtime.benchmark_memory import process_memory
    phases, events, originals, timings = {}, [], [], {}
    execution_phase = ContextVar("profile_execution_phase", default="setup")
    allocation_points = {}
    array_roots, array_points = {}, {}
    lock = threading.Lock()
    started = time.perf_counter()

    def sample():
        result = process_memory()
        result["elapsed_seconds"] = time.perf_counter() - started
        if args.allocations:
            result["traced_current_bytes"], result["traced_peak_bytes"] = tracemalloc.get_traced_memory()
            result["tracer_bytes"] = tracemalloc.get_tracemalloc_memory()
        return result

    initial = sample()
    if args.allocations:
        tracemalloc.start(1)
    from pllm.runtime import (
        bundle_artifacts, client, http_response, model_binding, paged, semantic_executor,
        semantic_stages, transformer_client,
    )
    from pllm.runtime.benchmark_cli import run_loopback_benchmark
    from pllm.deployment import LinkConditions, WanConditions

    root = Path(__file__).resolve().parents[1]
    modules = [bundle_artifacts, client, http_response, model_binding, paged,
               semantic_executor, semantic_stages, transformer_client]
    if args.request_cpu:
        from pllm import modeling
        from pllm.runtime import response_execution
        modules.extend((modeling, response_execution))
    sources = [Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in modules)]

    def source_label(path):
        return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)

    source_hashes = {source_label(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}

    def allocation_sample():
        return [{"file": row.traceback[0].filename, "line": row.traceback[0].lineno,
                 "bytes": row.size, "count": row.count}
                for row in tracemalloc.take_snapshot().statistics("lineno")[:40]]

    def timed(label, function, *values, exchange=False, server=False, **kwargs):
        key = execution_phase.get() + "." + label
        wall, cpu, thread_cpu = time.perf_counter(), time.process_time(), time.thread_time()
        received, server_seconds, succeeded = 0, 0., False
        sent = sum(map(len, values[1])) if exchange else 0
        try:
            result = function(*values, **kwargs)
            if exchange:
                received = sum(map(len, result))
            if server:
                server_seconds = result[1] / 1e9
            succeeded = True
            return result
        finally:
            elapsed, compute, thread_compute = (
                time.perf_counter() - wall, time.process_time() - cpu, time.thread_time() - thread_cpu,
            )
            with lock:
                row = timings.setdefault(key, {"calls": 0, "failures": 0,
                    "wall_seconds": 0., "cpu_seconds": 0., "thread_cpu_seconds": 0., "upload_payload_bytes": 0,
                    "download_payload_bytes": 0, "reported_server_seconds": 0.})
                row["calls"] += 1
                row["failures"] += int(not succeeded)
                row["wall_seconds"] += elapsed
                row["cpu_seconds"] += compute
                row["thread_cpu_seconds"] += thread_compute
                row["upload_payload_bytes"] += sent
                row["download_payload_bytes"] += received
                row["reported_server_seconds"] += server_seconds

    def time_watch(owner, name, label, *, server=False):
        descriptor = inspect.getattr_static(owner, name)
        special = isinstance(descriptor, (classmethod, staticmethod))
        original = descriptor.__func__ if special else descriptor
        @wraps(original)
        def measured(*values, **kwargs):
            return timed(label, original, *values, server=server, **kwargs)
        originals.append((owner, name, descriptor))
        setattr(owner, name, type(descriptor)(measured) if special else measured)

    def array_watch(owner, name):
        original = getattr(owner, name)

        def capture(label, result=None):
            import numpy as np
            outputs = result if isinstance(result, tuple) else (result,)
            for output in outputs:
                if not isinstance(output, np.ndarray):
                    continue
                while isinstance(output.base, np.ndarray):
                    output = output.base
                array_roots[id(output)] = (weakref.ref(output), output.nbytes)
            for key, (reference, _) in list(array_roots.items()):
                if reference() is None:
                    del array_roots[key]
            key = execution_phase.get() + "." + label
            total = sum(size for _, size in array_roots.values())
            row = array_points.setdefault(key, {"samples": 0, "peak_observed_root_bytes": 0,
                                                "last_observed_root_bytes": 0})
            row["samples"] += 1
            row["peak_observed_root_bytes"] = max(row["peak_observed_root_bytes"], total)
            row["last_observed_root_bytes"] = total

        @wraps(original)
        def measured(*values, **kwargs):
            label = ("local." + values[1]["operator"] if name == "_local" else owner.__name__ + "." + name)
            capture("before." + label)
            result = original(*values, **kwargs)
            capture("after." + label, result)
            return result
        originals.append((owner, name, original))
        setattr(owner, name, measured)

    def watch(owner, name, *, trace_phase=False):
        descriptor = inspect.getattr_static(owner, name)
        special = isinstance(descriptor, (classmethod, staticmethod))
        original = descriptor.__func__ if special else descriptor
        label = f"{owner.__name__}.{name}"

        @wraps(original)
        def measured(*values, **kwargs):
            before = sample()
            wall, cpu = time.perf_counter(), time.process_time()
            try:
                return original(*values, **kwargs)
            finally:
                elapsed, compute = time.perf_counter() - wall, time.process_time() - cpu
                after = sample()
                with lock:
                    row = phases.setdefault(label, {"calls": 0, "wall_seconds": 0., "cpu_seconds": 0.,
                        "first_before": before, "rss_after_max": 0, "peak_after_max": 0,
                        "new_highwater_max": 0})
                    row["calls"] += 1
                    row["wall_seconds"] += elapsed
                    row["cpu_seconds"] += compute
                    row["last_after"] = after
                    row["rss_after_max"] = max(row["rss_after_max"], after["rss_bytes"] or 0)
                    row["peak_after_max"] = max(row["peak_after_max"], after["lifetime_peak_rss_bytes"] or 0)
                    row["new_highwater_max"] = max(row["new_highwater_max"],
                        (after["lifetime_peak_rss_bytes"] or 0) - (before["lifetime_peak_rss_bytes"] or 0))
                    if row["calls"] <= 2 and len(events) < 64:
                        events.append({"phase": label, "before": before, "after": after})
                    if args.allocations and trace_phase and label not in allocation_points:
                        allocation_points[label] = allocation_sample()

        originals.append((owner, name, descriptor))
        setattr(owner, name, type(descriptor)(measured) if special else measured)

    for name in ("_load_artifact_bundle", "_transformer_state", "_prepare_inventory", "_make_tokenizer"):
        watch(client.RuntimeClient, name, trace_phase=True)
    for name in ("parse_manifest", "reconstruct_document"):
        watch(client, name, trace_phase=True)
    watch(model_binding, "compile_runtime_model", trace_phase=True)
    watch(model_binding.CompiledRuntimeModel, "runtime")
    for name in ("_from_document", "local_linear", "local_token_lookup"):
        watch(transformer_client.ClientBundle, name)
    watch(transformer_client.PreparedRemoteLinear, "__call__")
    for name in ("__init__", "prepare_ids", "forward_ids", "snapshot"):
        watch(semantic_executor.SemanticDecoderRuntime, name, trace_phase=True)

    # Fine timers omit RSS sampling. These nested, process-wide CPU intervals
    # include relay/telemetry threads and are diagnostic, not additive costs.
    original_phase = semantic_executor.SemanticDecoderRuntime._forward_phase
    @wraps(original_phase)
    def phase(runtime, *values, **kwargs):
        token = execution_phase.set("prefill" if runtime.position == 0
                                    or kwargs.get("continuation") else "decode")
        try:
            return timed("decoder", original_phase, runtime, *values, **kwargs)
        finally:
            execution_phase.reset(token)
    originals.append((semantic_executor.SemanticDecoderRuntime, "_forward_phase", original_phase))
    semantic_executor.SemanticDecoderRuntime._forward_phase = phase

    original_remote = transformer_client.PreparedRemoteLinear.__init__
    @wraps(original_remote)
    def remote(runtime, *values, **kwargs):
        original_remote(runtime, *values, **kwargs)
        exchange = runtime.inference
        def measured_exchange(*args, **options):
            return timed("remote_exchange", exchange, *args, exchange=True, **options)
        runtime.inference = measured_exchange
    originals.append((transformer_client.PreparedRemoteLinear, "__init__", original_remote))
    transformer_client.PreparedRemoteLinear.__init__ = remote
    time_watch(transformer_client.PreparedRemoteLinear, "__call__", "remote_linear")
    time_watch(transformer_client.PreparedRemoteLinear, "_decode_reply", "reply_decode", server=True)
    for name in ("quantize_activation_per_row", "mask_prepared_input", "dequantize_matmul"):
        time_watch(transformer_client, name, name)
    for name in ("_from_raw_executor", "clear", "wrap32", "gather_rows", "gather_columns"):
        time_watch(paged.PagedGEMM, name, "paged_" + name.strip("_"))
    if args.fixed_placement:
        time_watch(semantic_stages, "_graph_consumers", "stage_consumer_index")
        if hasattr(model_binding, "_graph_consumers"):
            time_watch(model_binding, "_graph_consumers", "stage_consumer_index")
        original_local = transformer_client.ClientBundle.local_linear

        @wraps(original_local)
        def local_linear(bundle, stage_id, *values, **kwargs):
            kind = "body_linear" if bundle.stages[stage_id].layer_index is not None else "boundary_linear"
            token = execution_phase.set(f"{execution_phase.get()}.{kind}")
            try:
                return timed("total", original_local, bundle, stage_id, *values, **kwargs)
            finally:
                execution_phase.reset(token)

        originals.append((transformer_client.ClientBundle, "local_linear", original_local))
        transformer_client.ClientBundle.local_linear = local_linear
        time_watch(semantic_executor.SemanticDecoderRuntime, "_local", "local_operator")
    if args.array_owners:
        for owner, name in ((semantic_executor.SemanticDecoderRuntime, "_local"),
                            (transformer_client.PreparedRemoteLinear, "__call__"),
                            (transformer_client.ClientBundle, "local_token_lookup"),
                            (transformer_client.ClientBundle, "local_linear")):
            array_watch(owner, name)

    if args.request_cpu:
        original_request = response_execution._execute_bound_run

        @wraps(original_request)
        def measure_request(*values, **kwargs):
            token = execution_phase.set("request")
            try:
                return timed("total", original_request, *values, **kwargs)
            finally:
                execution_phase.reset(token)

        originals.append((response_execution, "_execute_bound_run", original_request))
        response_execution._execute_bound_run = measure_request
        for name in ("_count_response_input_tokens", "_compiled_public_decoder",
                     "_prepared_rows_for_response", "_prepare_inventory", "_make_tokenizer",
                     "_decoder_continuation"):
            time_watch(client.RuntimeClient, name, name.strip("_"))
        for name in ("_compile_runtime_model", "_finite_f32_digest", "_tokenizer_digest"):
            time_watch(model_binding, name, name.strip("_"))
        for name in ("coverage", "runtime_schedule", "continuation_schedule"):
            time_watch(modeling.ModelPlan, name, name)

    def interrupted(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    report = None
    try:
        options = {}
        wan = WanConditions()
        output_tokens = args.max_output_tokens
        if args.fixed_placement:
            from examples.benchmarks.fusefss_placement import (
                PROMPTS, WAN, WORKLOADS, fixed_experiment, fusefss_experiment,
            )

            experiment = fixed_experiment(args.fixed_placement)
            if args.fusefss:
                experiment = fusefss_experiment(experiment)
            experiment = experiment.with_params(deployment__root=str(args.output.with_suffix(".roles")))
            prompt = PROMPTS[args.fixed_placement]
            output_tokens = WORKLOADS[args.fixed_placement][1]
            wan = WAN
            options = dict(local_dispatch=True, public_model_ready=True,
                           docker_network=LinkConditions(latency_ms=15),
                           memory_budget_bytes=8 << 30)
        else:
            module, factory = args.experiment.split(":", 1)
            experiment = getattr(importlib.import_module(module), factory)()
            prompt = args.prompt_file.read_text().strip()
        report = run_loopback_benchmark(model="unused", model_id=None, tiny=False,
            experiment=experiment, prompt=prompt, max_output_tokens=output_tokens, warmups=0, repetitions=1,
            timeout_seconds=1800, temperature=0, capture_output_digest=True,
            backend="native", wan=wan, emulate_wan=True, **options)
    finally:
        for owner, name, descriptor in reversed(originals):
            setattr(owner, name, descriptor)
        final = sample()
        allocations = None
        if args.allocations:
            allocations = allocation_sample()
            tracemalloc.stop()
        document = {"schema": "pllm.client_frontier_profile.v2", "scope": __doc__,
            "initial": initial, "final": final, "phases": phases, "events": events,
            "phase_timings": timings,
            "timing_scope": "nested wall, whole client-process CPU, and calling-thread CPU; server-reported stage elapsed; "
                "exchange payloads exclude outer HTTP/WebSocket envelopes; pacing and network wait "
                "are not isolated from provider/serialization time",
            "python_allocations": allocations, "phase_python_allocations": allocation_points,
            "observed_array_roots": array_points if args.array_owners else None,
            "array_scope": "weak references to returned NumPy allocation roots; observed root payload only, "
                "not process RSS, unreturned scratch, or a complete owner inventory",
            "report": report,
            "source_sha256": source_hashes,
             "sources_unchanged": all(hashlib.sha256(path.read_bytes()).hexdigest()
                 == source_hashes[source_label(path)] for path in sources)}
        with args.output.open("x") as stream:
            json.dump(document, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"output": str(args.output), "memory": final,
                          "checks": None if report is None else report["checks"]}))


if __name__ == "__main__":
    main()
