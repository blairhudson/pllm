"""Adapters over the existing role and operator benchmark executors."""
from __future__ import annotations

from contextlib import nullcontext
import math
import os
import statistics
import time

from pllm._benchmark_contract import Scenario, TargetUnavailable, digest


SERVING_METRICS = {
    "client.peak_rss": "min", "client.cold_cpu": "min",
    "preparation.cold_cpu": "min", "preparation.peak_rss": "min",
    "response.ttft": "min", "response.decode_tps": "max", "network.all_link_stream_bytes": "min",
}


AUDIT_COUNTERS = (
    "decode_epochs_started", "decode_epoch_pauses", "decode_epoch_pause_ns", "preparation_attempts",
    "preparation_rows", "preparation_failures", "prepared_stage_rows_issued",
    "prepared_stage_rows_reserved", "prepared_stage_rows_claimed",
    "prepared_stage_rows_burned", "prepared_stage_rows_discarded",
    "prefill_cache_hits", "prefill_cache_misses", "prefill_prefix_tokens_reused",
    "correction_push_bytes", "preparation_upload_bytes", "preparation_download_bytes",
    "session_authorization_upload_bytes", "session_authorization_download_bytes",
    "inference_control_upload_bytes", "inference_control_download_bytes",
    "preparation_control_upload_bytes", "preparation_control_download_bytes", "bundle_network_bytes",
    "generation_completed_responses", "generation_output_tokens",
    "inflight_producer_registrations", "inflight_publications", "inflight_joins",
    "inflight_failures", "inflight_cancellations", "inflight_cancelled_producers",
    "inflight_retired", "inflight_copy_bytes", "inflight_bound_rejections", "inflight_cache_bypasses",
)

# Owner gauges/high-water marks are not additive counters. Dashboard deltas
# cannot recover their absolute values; retain unknown rather than sum peaks.
INFLIGHT_NONADDITIVE = {
    "inflight_reserved_bytes", "inflight_peak_reserved_bytes", "inflight_requests",
    "inflight_nodes", "inflight_pending_nodes", "inflight_active_producers",
}


def audit_metrics(windows, m, *, window="request_windows"):
    """Only disjoint runtime audit deltas; never substitute lifetime counters."""
    names = set(AUDIT_COUNTERS)
    names.update(key for row in windows for key in row if key.startswith("inflight_"))
    names.update(key for row in windows for key in row if key.startswith((
        "role_link.", "peer_link.", "fss_storage.", "generation_prefill_", "generation_decode_", "inference_")))
    totals = {}
    for name in sorted(names):
        values = [row.get(name) for row in windows]
        total = sum(values) if (name not in INFLIGHT_NONADDITIVE and values
            and all(type(v) is int and v >= 0 for v in values)) else None
        totals[name] = total
    m.details["runtime_audit"] = {"window": window, "scope": "disjoint_runtime_audit_deltas",
                                  "totals": totals, "windows": windows}
    reserved, claimed, burned = (totals[key] for key in (
        "prepared_stage_rows_reserved", "prepared_stage_rows_claimed", "prepared_stage_rows_burned"))
    m.details["runtime_audit"]["reserved_equals_claimed_plus_burned"] = (
        reserved == claimed + burned if all(v is not None for v in (reserved, claimed, burned)) else None)
    pauses = [row.get("decode_epoch_pause_ns") for row in windows]
    m.metric("response.epoch_pause", sum(pauses) / 1e9 if pauses and all(
        type(v) is int and v >= 0 for v in pauses) else None,
        statistic="sum", window=window, scope="runtime_idle_epoch_pause")


def response_metrics(report, m):
    from .client_memory_scope import client_memory_metrics
    from .process_usage import provider_lifetime_metrics
    from .topology_accounting import ACCOUNTING_SCHEMA, accounting_coverage_identity
    provider_lifetime_metrics(report, m)
    client_memory_metrics(report, m)
    native_memory = report.get("native_process_memory")
    if isinstance(native_memory, dict) and "sampled_provider_peak_rss_bytes" in native_memory:
        peak = native_memory["sampled_provider_peak_rss_bytes"]
        m.metric("providers.sampled_peak_rss", peak,
                 kind="memory", role="providers", window="startup_through_responses",
                 scope="same_sample_sum_of_live_provider_process_rss",
                 reason="complete_provider_rss_unavailable" if peak is None else None)
    coverage = accounting_coverage_identity(report.get("topology_accounting"))
    body_scope = "covered_application_bodies"
    if coverage not in {ACCOUNTING_SCHEMA, "historical_coverage_not_recorded"}:
        body_scope += f":{coverage or 'mixed_or_unknown'}"
    runs = report["runs"]
    contract = report.get("runtime_contract", {})
    if contract.get("runtime_kind") == "replicated":
        from .benchmark_replicated_diagnostics import _sanitize_barrier_window
        windows = [_sanitize_barrier_window(run.get("barrier_diagnostics")) for run in runs]
        if any(window is not None for window in windows):
            # Match measured run order; None means unavailable, not zero.
            m.details["barrier_diagnostics"] = windows
    fss = contract.get("runtime_kind") == "fss"
    delegated = contract.get("runtime_kind") in {"gkm", "replicated", "fss"}
    from .benchmark_delegated import TPS_UNAVAILABLE
    reason = contract.get("decode_tps_unavailable_reason", TPS_UNAVAILABLE)
    worker_roles = (tuple(role for role in report["configuration"]["roles"] if role != "client")
                    if delegated else ())

    first_window = ("sdk_call_to_final_disclosure_including_preprocessing" if fss
                    else "online_to_final_token_disclosure" if contract.get("runtime_kind") == "replicated"
                    else "online_to_first_accepted_text" if delegated else "online_to_first_token")
    audit_metrics([run.get("privacy", {}) for run in runs], m)
    cpu = report.get("process_cpu_accounting", {}).get("cold_first_response_cpu_seconds_by_role", {}) or {}
    m.metric("client.peak_rss", report.get("client_process_memory", {}).get("after", {}).get("lifetime_peak_rss_bytes"),
             kind="memory", window="process_birth_through_scenario", scope="process_lifetime_high_water")
    for role in (("client", *worker_roles) if delegated else ("client", "preparation")):
        m.metric(f"{role}.cold_cpu", cpu.get(role), kind="cpu", role=role,
                 window="benchmark_start_through_first_response" if role == "client" else "role_birth_through_first_response",
                 scope="process_cpu")
    peaks = [run.get("processes", {}).get("preparation", {}).get("rss_peak_bytes") for run in runs]
    if not fss:
        m.metric("preparation.peak_rss", max(peaks) if peaks and all(v is not None for v in peaks) else None,
                  kind="memory", role="preparation", window="request_windows", scope="sampled_process_rss")
    if delegated:
        for role in worker_roles:
            peaks = [run.get("processes", {}).get(role, {}).get("rss_peak_bytes") for run in runs]
            m.metric(f"{role}.peak_rss", max(peaks) if peaks and all(v is not None for v in peaks) else None,
                kind="memory", role=role, window="role_birth_through_scenario",
                scope="process_lifetime_high_water")
    for index, run in enumerate(runs):
        duration, tokens = run["durations"], run["tokens"]
        m.metric(f"request.{index}.full", duration.get("full_seconds"),
                 window="request_setup_through_completion", scope="ordinary_response_lifecycle")
        m.metric(f"request.{index}.preparation", duration.get("preparation_seconds"), phase="offline",
                 window="request_initial_preparation", scope="ordinary_response_initial_setup")
        pause = run.get("privacy", {}).get("decode_epoch_pause_ns")
        m.metric(f"request.{index}.epoch_pause", pause / 1e9 if type(pause) is int and pause >= 0 else None,
                 window="request_epoch_pauses", scope="runtime_idle_epoch_pause", statistic="sum")
        denominator = max(0, tokens["output_tokens"] - 1)
        m.metric(f"request.{index}.ttft", None if fss else duration.get("ttft_seconds"), window=first_window, phase="online")
        if fss:
            m.metric(f"request.{index}.final_disclosure", duration.get("final_disclosure_seconds", duration.get("ttft_seconds")),
                     window=first_window, phase="online", scope="buffered_fixed_count_final_ids")
        m.metric(f"request.{index}.decode_tps", duration.get("tokens_per_second") if denominator and not delegated else None,
                 kind="throughput", window="after_first_output", phase="online",
                 denominator={"value": denominator, "unit": "generated_tokens"},
                  **({"reason": reason} if delegated else {}))
    ttfts = [r["durations"].get("ttft_seconds") for r in runs]
    m.metric("response.ttft", statistics.median(ttfts) if not fss and ttfts and all(v is not None for v in ttfts) else None,
              window=first_window, phase="online", count=len(runs))
    if fss:
        from .benchmark_delegated import fss_body_accounting
        disclosures = [r["durations"].get("final_disclosure_seconds", r["durations"].get("ttft_seconds")) for r in runs]
        m.metric("response.final_disclosure", statistics.median(disclosures) if disclosures and all(v is not None for v in disclosures) else None,
                 window=first_window, phase="online", count=len(runs), scope="buffered_fixed_count_final_ids")
        m.details["fss_accounting"] = [fss_body_accounting({"privacy": r.get("privacy"), "processes": r.get("processes")}) for r in runs]
        m.details["fss_measurement_scope"] = {"decode_body_partition": None, "streaming_ttft": False,
            "source_checkpoint_delivery_measured": False, "cross_numeric_rankings_supported": False,
            "preparation_roles": ["dealer"], "preparation_inventory": False}
        totals = [ledger["all_link_serialized_body_bytes"] for ledger in m.details["fss_accounting"]]
        m.metric("network.fss_request_bodies", sum(totals) if totals and all(v is not None for v in totals) else None,
                 kind="bytes", role="all-links", statistic="sum", window="request_windows",
                 scope="fss_client_controls_dealer_packets_acks_direct_peer_v1")
        for role in ("worker_a", "worker_b"):
            for operation in ("read", "write"):
                key = f"fss_storage.{role}.{operation}_bytes"
                values = [r.get("privacy", {}).get(key) for r in runs]
                m.metric(key, sum(values) if values and all(type(v) is int and v >= 0 for v in values) else None,
                         kind="bytes", role=role, statistic="sum", window="request_windows", scope="encrypted_tape_disk_io_not_network")
    decode = [r["durations"].get("tokens_per_second") if r["tokens"]["output_tokens"] > 1 else None for r in runs]
    m.metric("response.decode_tps", statistics.median(decode) if not delegated and decode and all(v is not None for v in decode) else None,
              kind="throughput", window="after_first_output", phase="online", count=len(runs),
              denominator={"value": sum(max(0, r["tokens"]["output_tokens"] - 1) for r in runs), "unit": "generated_tokens"},
               **({"reason": reason} if delegated else {}))
    snapshots = report.get("native_network_accounting", {}).get("samples", {}).get("runs", [])
    emulation = report.get("wan_readiness", {}).get("emulation", {})
    total = (snapshots[-1].get("after", {}).get("wan_emulation", {}).get("total_stream_bytes")
             if snapshots and emulation.get("native_stream_rate_snapshots_checked") is True else None)
    m.metric("network.all_link_stream_bytes", total, kind="bytes", role="all-links", statistic="sum",
              window="relay_start_through_scenario", scope="tcp_stream_payload")
    if report["configuration"].get("public_model_ready"):
        setup = report["public_model_setup"]
        m.metric("public_model.client_staging", setup["client_staging_seconds"],
                 window="public_model_client_staging", scope="authenticated_bundle_and_provider_commitments")
        m.metric("public_model.bundle_bytes", setup["bundle_network_bytes"], kind="bytes",
                 statistic="sum", window="public_model_client_staging", scope="covered_bundle_bodies")
        request_totals = []
        if emulation.get("native_stream_rate_snapshots_checked") is True:
            for sample in snapshots:
                before, after = (sample.get(edge, {}).get("wan_emulation", {}).get("total_stream_bytes")
                                 for edge in ("before", "after"))
                if type(before) is int and type(after) is int and 0 <= before <= after:
                    request_totals.append(after - before)
        m.metric("network.request_all_link_stream_bytes",
                 sum(request_totals) if request_totals and len(request_totals) == len(runs) else None,
                 kind="bytes", role="all-links", statistic="sum",
                 window="measured_request_windows", scope="tcp_stream_payload")
    body = report.get("communication_per_token", {}).get("summary", {})
    rate, count = body.get("setup_inclusive_mb_per_output_token"), body.get("generated_output_tokens")
    summary = report.get("summary", {})
    exact = summary.get("total_accounted_benchmark_body_bytes")
    covered = (exact if type(exact) is int else None) if "total_accounted_benchmark_body_bytes" in summary else (
        None if rate is None or count is None else rate * count * 1e6)
    if coverage is None:
        covered = None
    if fss:
        accounting = report.get("topology_accounting") or {}
        ledgers = [accounting.get("startup"), *accounting.get("warmups", []), *accounting.get("runs", [])]
        if not all(isinstance(row, dict) and row.get("tracked_body_counter_set_present") is True
                   and row.get("body_counter_coverage") == "fss_client_controls_dealer_packets_acks_direct_peer_v1"
                   for row in ledgers):
            covered = None  # Never relabel an old two-worker ledger as all-link FSS.
    m.metric("network.covered_body_bytes", covered,
              kind="bytes", role="all-links", statistic="sum", window="setup_through_scenario", scope=body_scope)
    startup = (report.get("topology_accounting") or {}).get("startup") or {}
    m.metric("network.startup_body_bytes", startup.get("all_link_serialized_body_bytes"),
              kind="bytes", role="all-links", statistic="sum", window="ordinary_startup",
              scope=body_scope)
    from .benchmark_communication import benchmark_traffic_decomposition
    attribution = benchmark_traffic_decomposition(report)
    m.details["traffic_decomposition"] = attribution
    split = attribution["summary"]
    for name, field, unit in (
        ("network.base_body_bytes_per_request", "base_all_link_mb_per_request", "requests"),
        ("network.output_dependent_body_bytes_per_generated_token", "incremental_all_link_mb_per_generated_output", "generated_tokens"),
    ):
        m.metric(name, split[field] * 1e6 if split[field] is not None else None,
            kind="bytes", role="all-links", statistic="measurement", detail=f"bytes_per_{unit}",
            window="measured_request_windows", scope=f"covered_application_bodies:{attribution['schema']}",
            denominator={"value": split["measured_requests"] if unit == "requests" else split["generated_output_tokens"], "unit": unit})
    m.metric("network.unattributed_body_bytes", attribution["covered_lifecycle"]["unattributed_all_link_body_bytes"], kind="bytes",
        role="all-links", statistic="sum", window="setup_through_scenario",
        scope=f"covered_application_bodies:{attribution['schema']}")
    cold = attribution.get("cold_first_request") or {}
    for name, field in (("base_body_bytes_per_request", "base_all_link_mb_per_request"),
                        ("output_dependent_body_bytes_per_generated_token", "incremental_all_link_mb_per_generated_output")):
        value = cold.get(field)
        m.metric(f"network.cold_first_request.{name}", value * 1e6 if value is not None else None,
            kind="bytes", role="all-links", statistic="measurement", window="startup_through_first_response",
            scope=f"covered_application_bodies:{attribution['schema']}",
            detail="bytes_per_request" if name == "base_body_bytes_per_request" else "bytes_per_generated_token",
            denominator={"value": 1 if name == "base_body_bytes_per_request" else cold.get("generated_output_tokens"),
                         "unit": "requests" if name == "base_body_bytes_per_request" else "generated_tokens"})


def _expected_token_count_checks(parameters, report):
    """Opt-in ordinary report checks; never coerce absent/estimated usage to zero.

    Called only after the existing execution, report and state-audit gates. The
    unrequested path is a no-op, preserving old reports and canonical identities.
    Counts and commitments are observations: do not truncate or rewrite them.
    """
    expected = {key: parameters[key] for key in (
        "expected_input_tokens", "expected_output_tokens") if key in parameters}
    if not expected:
        return True
    runs = report.get("runs")
    checks = report["checks"]
    for key, count in expected.items():
        field = key.removeprefix("expected_")
        checks[key] = isinstance(runs, list) and bool(runs) and all(
            isinstance(row, dict) and row.get("status") == "completed"
            and isinstance(row.get("tokens"), dict)
            and row["tokens"].get("authoritative") is True
            and type(row["tokens"].get(field)) is int
            and row["tokens"][field] >= 0 and row["tokens"][field] == count
            for row in runs)
    checks["passed"] = checks.get("passed") is True and all(checks[key] for key in expected)
    return checks["passed"]


def execute_response(p, m):
    from .response_execution import preflight_response_inputs as preflight_response
    try:
        inputs = preflight_response(p, m.inputs)
    except ValueError:
        raise TargetUnavailable("response_input_contract") from None
    from pllm.configuration import Experiment
    from pllm.deployment import LinkConditions, WanConditions
    from pllm.metrics import benchmark_memory
    from pllm.model_loader import expected_model_id
    from .benchmark_cli import run_loopback_benchmark
    from .benchmark_context import validate_context
    scenario = Scenario(**p["scenario"])
    if m.sampling.repetitions != 1 or m.sampling.warmups:
        raise TargetUnavailable("response_requires_one_scenario_per_process")
    field = "prompts" if scenario.kind == "sequence" else "prompt"
    exact = None
    exact_options = {}
    priced_continuation = False
    if "fss_expected_ids" in inputs:
        from .fss_benchmark_audit import (
            CHECKED_ENERGY, ExactContinuation, active_exact_check, admits_continuation_resource_policy,
            continuation_quote_fits, estimated_continuation_resource_policy, trained_resource_policy,
        )

        if not admits_continuation_resource_policy(m.sampling):
            raise TargetUnavailable("fss_trained_resource_policy_required", status="blocked")
        priced_continuation = m.sampling.resource_policy == estimated_continuation_resource_policy()
        deadline = float(os.environ.pop("_PLLM_BENCHMARK_WORK_DEADLINE", "nan"))
        now = time.monotonic()
        if not math.isfinite(deadline) or deadline > now + m.sampling.timeout_seconds:
            raise TargetUnavailable("fss_supervised_deadline_required", status="blocked")
        if deadline <= now:
            raise TargetUnavailable("timeout", status="timeout")
        exact_options = {"_work_deadline": deadline, "_local_graceful_stop": True}
    prompt = inputs[field]
    budget = p["model"]["experiment"].get("budget")
    try:
        if scenario.kind == "sequence":
            if not isinstance(prompt, list) or len(prompt) != scenario.count:
                raise ValueError("sequence length differs from scenario")
            prompt = [validate_context(context, budget=budget, output_tokens=scenario.max_output_tokens,
                                      requests=scenario.count) for context in prompt]
        else:
            prompt = validate_context(prompt, budget=budget, output_tokens=scenario.max_output_tokens,
                                      requests=scenario.count)
    except ValueError:
        raise TargetUnavailable("response_input_contract") from None
    declared = p["model"]
    from .prompt_input import _ResponseInputs, bind_input, retain_source_preview
    original = inputs.experiment if type(inputs) is _ResponseInputs else None
    experiment = (original if original is not None else
        Experiment.from_spec(declared["experiment"]).with_params(pipeline__profile=declared["profile"]))
    if exact_options:
        from .client import ProtocolError

        numeric_profile = experiment.pipeline.components["linear"].params["numeric_profile"]
        if numeric_profile == CHECKED_ENERGY:
            if m.sampling.resource_policy != trained_resource_policy():
                raise TargetUnavailable("fss_trained_resource_policy_required", status="blocked")
            priced_continuation = True
        try:
            exact = ExactContinuation(inputs["fss_expected_ids"], work_deadline=deadline,
                                      numeric_profile=numeric_profile)
        except ProtocolError:
            raise TargetUnavailable("fss_continuation_program_tape_price_unqualified", status="blocked") from None
    from .prompt_input import is_token_input
    if any(is_token_input(value) for value in (prompt if scenario.kind == "sequence" else (prompt,))):
        # Bind the complete declaration, not merely matching token ceilings.
        if (experiment.canonical_bytes() != inputs.canonical
                or experiment.pipeline.profile != inputs.label):
            raise TargetUnavailable("token_input_experiment_identity_changed", status="blocked")
    from .benchmark_delegated import admit_options, is_buffered, is_replicated, is_fss

    delegated = is_buffered(experiment)
    runtime_kind = "fss" if is_fss(experiment) else "replicated" if is_replicated(experiment) else "gkm"
    if scenario.count > 64 and (delegated or p["backend"] != "native"):
        raise TargetUnavailable("extended_repeat_requires_native_streaming", status="blocked")
    if m.sampling.resource_policy is not None and p["backend"] == "native":
        from pllm.profiles import resolve_runtime_composition
        composition = resolve_runtime_composition(experiment.pipeline)
        if (composition is not None and composition.client_runtime == "masked_transformer_v1"
                and experiment.pipeline.model.kind in {"huggingface", "safetensors", "vllm"}):
            # Temporary refusal for controlled native prepared execution: source
            # metadata parsing and native lowering precede the existing metadata
            # size/topology checks. Static admission is not allocator enforcement.
            raise TargetUnavailable("source_pre_admission_unavailable", status="blocked")
    # Exact-token declarations and their owned IDs are bound before any source
    # preview. This is only the existing root transformation, not source authority.
    bindings = ()
    if original is not None:
        experiment = experiment.with_params(deployment__root=str(m.directory / "roles"))
        bindings = tuple(bind_input(original, experiment, value)
            for value in (prompt if scenario.kind == "sequence" else (prompt,)) if is_token_input(value))
    from .response_execution import _LoopbackRefusalAttempt, preflight_token_source
    contexts = prompt if scenario.kind == "sequence" else (prompt,)
    source_input = (preflight_token_source(experiment, contexts, fss_exact=True) if exact is not None
                    else preflight_token_source(experiment, contexts))
    if delegated:
        if (p.get("concurrent_requests", 1) != 1 or any(p.get(key) for key in (
                "client_stage", "client_mlp", "client_metadata", "client_attention"))
                or p.get("state_audit") and runtime_kind != "gkm"):
            raise TargetUnavailable(f"{runtime_kind}_response_options_unsupported")
        try:
            admit_options(experiment, backend=p["backend"], output_tokens=scenario.max_output_tokens,
                          requests=scenario.count)
        except ValueError:
            raise TargetUnavailable(f"{runtime_kind}_response_contract", status="blocked") from None
    if p.get("concurrent_requests", 1) > 1:
        if any(is_token_input(value) for value in (prompt if scenario.kind == "sequence" else (prompt,))):
            raise TargetUnavailable("token_input_concurrent_group_unsupported")
        from .benchmark_response_group import execute_group
        return execute_group(p, m, prompt)
    if experiment.budget.requests < scenario.count or experiment.budget.max_new_tokens < scenario.max_output_tokens:
        raise TargetUnavailable("scenario_exceeds_experiment_budget", status="blocked")
    # Only owned caches are reset; the shared checkpoint/compiled cache is explicit.
    if original is None:
        experiment = experiment.with_params(deployment__root=str(m.directory / "roles"))
    bindings = tuple(retain_source_preview(binding, source_input) for binding in bindings)
    wan = None if p["wan"] is None else WanConditions.from_spec(p["wan"])
    link_options = {}
    if "link_conditions" in p:
        link_options["docker_network"] = LinkConditions.from_spec(p["link_conditions"])
    if runtime_kind == "fss":
        from .benchmark_memory import execution_memory_admission as benchmark_memory
    if source_input is not None:
        source_input[2]()
    admission = benchmark_memory(experiment, backend=p["backend"], enforced_wan=wan is not None,
                                  memory_budget_bytes=m.sampling.memory_bytes)
    if source_input is not None:
        source_input[2]()
    if p.get("client_attention") is not None:
        from .benchmark_client_attention import attention_memory_admission
        admission = attention_memory_admission(admission, m.sampling.memory_bytes, enforced_wan=wan is not None)
    if p.get("state_audit"):
        from .benchmark_response_audit import state_audit_admission
        admission = state_audit_admission(admission, m.sampling.memory_bytes, enforced_wan=wan is not None)
    m.details["topology_admission"] = admission
    if not admission["admitted"]:
        raise TargetUnavailable("topology_memory_limit", status="blocked")
    if priced_continuation and not continuation_quote_fits(m.sampling.resource_policy, admission):
        raise TargetUnavailable("fss_continuation_quote_exceeds_policy", status="blocked")
    m.admit(128 << 20)
    refusal = None

    def run_response():
        nonlocal refusal
        refusal = None  # No authority survives into a later sample attempt.
        if source_input is not None:
            source_input[2]()
        model_id = expected_model_id(experiment.pipeline.model)
        attempt = _LoopbackRefusalAttempt()
        exact_scope = None if exact is None else active_exact_check.set(exact)
        try:
            return run_loopback_benchmark(model=experiment.pipeline.model.source,
                model_id=model_id, tiny=False,
                experiment=experiment, prompt=prompt[0] if scenario.kind == "sequence" else prompt,
                prompt_sequence=prompt if scenario.kind == "sequence" else None,
                repetitions=1 if scenario.kind == "sequence" else scenario.count, warmups=0,
                max_output_tokens=scenario.max_output_tokens, timeout_seconds=m.sampling.timeout_seconds,
                temperature=0, capture_output_digest=True, _cohort_salt=m.salt,
                backend=p["backend"], wan=wan, emulate_wan=wan is not None,
                memory_budget_bytes=m.sampling.memory_bytes,
                 local_dispatch=p.get("local_dispatch", False), _input_bindings=bindings,
                 public_model_ready=p.get("public_model_ready", False),
                _refusal_attempt=attempt, **link_options, **exact_options)
        except Exception as error:
            if error is attempt.marker:
                refusal = error
            raise
        finally:
            attempt.marker = None
            if exact_scope is not None:
                active_exact_check.reset(exact_scope)
    selected = p.get("client_stage")
    stage_scope = nullcontext([])
    if selected is not None:
        from .benchmark_client_stage import client_stage_execution
        stage_scope = client_stage_execution(selected)
    mlp = p.get("client_mlp")
    if mlp is not None:
        from .benchmark_client_mlp import client_mlp_execution
        stage_scope = client_mlp_execution(mlp)
    metadata = p.get("client_metadata", False)
    if metadata:
        from .benchmark_client_metadata import client_metadata_attribution
        stage_scope = client_metadata_attribution()
    attention = p.get("client_attention")
    if attention is not None:
        from .benchmark_client_attention import client_attention_execution
        stage_scope = client_attention_execution(attention, m.salt)
    if p.get("state_audit"):
        from .benchmark_response_audit import response_state_audit
        stage_scope = (response_state_audit(m.salt, runtime_kind="gkm")
                       if delegated else response_state_audit(m.salt))

    def execute(_):
        cold_audit = getattr(stage_records, "_run_cold_response", None)
        if cold_audit is not None:
            return cold_audit(m.salt, scenario.max_output_tokens, run_response)
        return run_response()

    numeric_refusal = False
    with stage_scope as stage_records:
        try:
            reports = m.run(execute)
        except Exception as error:
            # Only the same clean marker ending the current sample can
            # unwind measurement without appending a completed sample.
            if error is not refusal or error.__cause__ is not None or error.__context__ is not None:
                raise
            numeric_refusal = True
        else:
            if refusal is not None:
                raise RuntimeError("benchmark measurement swallowed a numeric refusal")
            report, = reports
    # Scope exit must succeed independently; its exceptions cannot qualify.
    if numeric_refusal:
        from .response_execution import _NUMERIC_REFUSAL, _raise_owned_presentation
        _raise_owned_presentation(TargetUnavailable(_NUMERIC_REFUSAL, status="failed"))
    if runtime_kind == "fss" and report.get("memory_preflight") is not None:
        m.details["topology_admission"] = report["memory_preflight"]
    if exact is not None:
        m.details["fss_exact_continuation"] = exact.require_retirement(report)
    if selected is not None:
        if not stage_records or sum(record["calls"] for record in stage_records) == 0:
            raise TargetUnavailable("research_client_stage_not_executed", status="failed")
        m.details["client_stage_research"] = {"selection": selected, "bindings": stage_records,
            "scope": "one_selected_stage_in_complete_sdk_responses", "pipeline_component": False}
    if mlp is not None:
        if not stage_records or not any(row["prefill_calls"] for row in stage_records):
            raise TargetUnavailable("research_mlp_not_executed", status="failed")
        m.details["client_mlp_research"] = {"selection": mlp, "bindings": stage_records,
            "scope": "compiler_bound_mlp_tiling_in_complete_sdk", "pipeline_component": False}
    if metadata:
        if not stage_records or not any(row["phase"] == "runtime_binding" for row in stage_records):
            raise TargetUnavailable("client_metadata_attribution_missing", status="failed")
        m.details["client_metadata"] = {"phases": stage_records,
            "scope": "python_traced_construction_and_unique_public_metadata", "pipeline_component": False}
    if attention is not None:
        if (not stage_records or not any(row["prefill_calls"] for row in stage_records)
                or any(row["failed"] or not row["phases"] for row in stage_records)
                or attention["enabled"] and not any(row["tiles"] for row in stage_records)):
            raise TargetUnavailable("research_attention_not_executed", status="failed")
        m.details["client_attention_research"] = {"selection": attention, "bindings": stage_records,
            "scope": "compiler_bound_initial_attention_in_complete_sdk", "pipeline_component": False}
    if (report.get("checks", {}).get("passed") is not True or len(report["runs"]) != scenario.count
            or any(r["status"] != "completed" or r["tokens"].get("authoritative") is not True for r in report["runs"])):
        raise TargetUnavailable("response_checks_failed", status="failed")
    response_metrics(report, m)
    from pllm._search_benchmark import _boundary
    boundary = _boundary(experiment)
    if delegated:
        boundary["numeric"] = report["runtime_contract"]["numeric"]
        m.details["runtime_contract"] = report["runtime_contract"]
    config, runs = report["configuration"], report["runs"]
    network_identity = {}
    if "link_conditions" in p:
        delay_digest = link_options["docker_network"].digest
        emulation = report.get("wan_readiness", {}).get("emulation", {})
        if (emulation.get("native_delay_snapshots_checked") is not True
                or emulation.get("link_conditions_digest") != delay_digest):
            raise TargetUnavailable("response_link_conditions_unverified", status="failed")
        network_identity["link_conditions"] = delay_digest
    m.comparison.update(source_digest=config["source_lock_digest"],
        numeric_digest=digest({"bodies": [r["model_fingerprint"] for r in runs], "contract": boundary["numeric"]}),
        privacy_digest=digest(boundary["privacy"]), state_digest=digest({"lifecycle": scenario.to_spec()}),
        workload_digest=digest({"tokens": [r["tokens"] for r in runs], "scenario": scenario.to_spec(),
            "backend": config["provider_backend"], "wan": config.get("wan_emulation_digest"),
            "sampling": config["sampling"], **network_identity}),
        output_digest=digest([r["generation"]["output_text_digest"] for r in runs]),
        measurement_digest=digest({"schema": report["schema_version"], "scenario": scenario.to_spec(), "cached_checkpoint": True}))
    if delegated:
        m.comparison["measurement_digest"] = digest({"response": m.comparison["measurement_digest"],
            "output_delivery": report["runtime_contract"]["output_delivery"],
            "generation_policy": "fixed_length_greedy", "kv_reuse": False})
        m.limitations.append("Final-only buffered output: TTFT measures final token disclosure; emission TPS is unsupported."
            if runtime_kind in {"replicated", "fss"} else
             "Request-end verified buffered output: TTFT is first accepted text; emission TPS is unsupported.")
    if config.get("public_model_ready"):
        m.comparison["measurement_digest"] = digest({"response": m.comparison["measurement_digest"],
            "public_model_ready": True})
        m.limitations.append("Request timing starts after public model staging; disk paging and fresh private preparation remain in scope.")
    from .topology_accounting import ACCOUNTING_SCHEMA, accounting_coverage_identity
    coverage = accounting_coverage_identity(report.get("topology_accounting"))
    if coverage not in {ACCOUNTING_SCHEMA, "historical_coverage_not_recorded"}:
        m.comparison["measurement_digest"] = digest({"response": m.comparison["measurement_digest"],
                                                    "body_counter_coverage": coverage})
    if selected is not None:
        m.comparison["measurement_digest"] = digest({"response": m.comparison["measurement_digest"],
            "research_client_stage": {key: selected[key] for key in ("role", "layer")}})
        m.limitations += ["Explicit research stage-ownership adapter; not a selectable Pipeline component or native decoder.",
                          "Python, tokenizer, transport, model binding and response state remain in the measured client."]
    if mlp is not None:
        m.comparison["measurement_digest"] = digest({"response": m.comparison["measurement_digest"],
            "research": "client_mlp_working_set_v1"})
        m.limitations += ["Internal compiler-bound MLP tiling experiment; no selectable Pipeline component.",
                         "Ordinary conservative memory and residue-codec admission remain in force."]
    if metadata:
        m.comparison["measurement_digest"] = digest({"response": m.comparison["measurement_digest"],
            "research": "client_metadata_attribution_v1"})
        m.limitations += ["Allocation tracing changes CPU, latency and RSS; compare only identically traced responses.",
                         "Traced construction bytes include function temporaries; they are not removable metadata or native peaks."]
    m.fixture = {"kind": "generated_checkpoint" if experiment.pipeline.model.kind == "tiny" else "checkpoint",
        "digest": config["source_lock_digest"], "metadata": {"cached_checkpoint": True,
            "owned_client_cache": "public_model_ready" if config.get("public_model_ready") else "fresh"}}
    m.oracle = {"kind": "ordinary_role_runtime_checks", "outcome": "passed", "checked_values": sum(r["tokens"]["output_tokens"] for r in runs)}
    if exact is not None:
        m.oracle = {"kind": "fss_exact_selection", "outcome": "passed", "checked_values": 2}
        m.comparison["measurement_digest"] = digest({
            "response": m.comparison["measurement_digest"], "audit": m.oracle["kind"]})
    if p.get("state_audit"):
        stage_records = list(stage_records)
        if (len(stage_records) != 1 or stage_records[0]["failed"]
                or len(stage_records[0]["selections"]) not in {
                    runs[0]["tokens"]["output_tokens"], runs[0]["tokens"]["output_tokens"] + 1}
                or not 1 <= len(stage_records[0]["selections"]) <= scenario.max_output_tokens):
            raise TargetUnavailable("response_state_audit_incomplete", status="failed")
        # Public delivery identity differs across exact numeric alternatives.
        # Keep it outside the full-state binding and output comparison digest.
        head_accounting = stage_records[0].pop("private_boundary_head", None)
        if head_accounting is not None:
            m.details["private_boundary_head"] = head_accounting
        from .benchmark_response_audit import GKM_AUDIT_SCHEMA
        gkm_audit = delegated and runtime_kind == "gkm"
        audit_schema = GKM_AUDIT_SCHEMA if gkm_audit else "pllm.response_state_audit.v1"
        m.details["response_state_audit"] = {"schema": audit_schema, "bindings": stage_records,
            "scope": "every sampled full logit vector, active full KV, position, selection and greedy RNG",
            "terminal_eos_selection_may_exceed_emitted_count": True,
            "client_memory_owners": ["sdk", "dashboard", "native_wan_relay", "audit", "role_supervision"],
            "client_process_isolation": "one fresh process owns all client work; idle suite launcher excluded"}
        m.comparison["measurement_digest"] = digest({"response": m.comparison["measurement_digest"],
            "state_audit": audit_schema})
        m.comparison["output_digest"] = digest({"output": m.comparison["output_digest"], "state": stage_records})
        m.oracle = {"kind": "salted_full_logit_kv_history_commitments" if gkm_audit else "salted_full_logit_kv_sampler_commitments", "outcome": "passed",
            "checked_values": sum(row["checked_values"] for row in stage_records[0]["selections"])}
        if gkm_audit:
            m.details["response_state_audit"].update(
                scope="every selection's full logits, active full KV, executed history, position and pending greedy token; final native acceptance gated",
                terminal_eos_selection_may_exceed_emitted_count=False,
                sampler_kind="deterministic_argmax_no_rng", generation_policy="fixed_length_greedy",
                publication="commitments_only_after_verified_request_and_successful_benchmark",
            )
        m.limitations += ["Every arm pays full-state hashing; exact equality requires matched cohort commitments.",
             ("Fixed-count greedy argmax has no sampler RNG; cryptographic random sources remain fresh."
              if gkm_audit else "Public greedy sampler seed is a benchmark fixture; cryptographic random sources remain fresh.")]
        if not gkm_audit:
            m.limitations.append("Semantic audit validates greedy selection, feedback and pending state; it does not recompute full prefixes.")
    if attention is not None:
        phases = [row["phases"] for row in stage_records]
        m.comparison["measurement_digest"] = digest({"response": m.comparison["measurement_digest"],
            "research": "client_attention_tiling_v1", "state_audit": "all_executed_logits_and_active_kv_v1"})
        m.comparison["output_digest"] = digest({"output": m.comparison["output_digest"], "phases": phases})
        m.oracle = {"kind": "salted_full_logit_kv_commitments", "outcome": "passed",
            "checked_values": sum(phase["checked_values"] for group in phases for phase in group)}
        m.limitations += ["Internal initial-prefill attention region, not a selectable Pipeline component.",
            "Both arms pay for bounded full-logit/active-KV hashing; equality requires a matched control.",
            "Full-stage topology admission remains conservative; decode and cache continuation use their original schedules."]
    m.details.update(model={"id": expected_model_id(experiment.pipeline.model),
                           "checkpoint_digest": report["runtime_contract"]["checkpoint_digest"] if delegated else None,
                            "source_lock_digest": config["source_lock_digest"]},
        component_ids=sorted(c.component for c in experiment.pipeline.components.values()), report=report)
    m.limitations += ["Runtime checks and matched output commitments are not full-logit/KV or generation-quality oracles.",
        "Cached checkpoint; source resolution, public artifact publication and physical wire retain the ordinary report's exclusions."]
    # COUNT VALIDATION: after successful execution and state/identity capture, so
    # mismatches retain actual usage, output digests, samples and audit witnesses.
    # Exceptions/failed attempts above retain their original failure code.
    expected = {key: p[key] for key in ("expected_input_tokens", "expected_output_tokens") if key in p}
    if expected:
        m.comparison["workload_digest"] = digest({
            "workload": m.comparison["workload_digest"], "expected_token_counts": expected})
        if not _expected_token_count_checks(p, report):
            m.oracle["outcome"] = "failed"
            raise TargetUnavailable("response_expected_token_counts_failed", status="failed")


def execute_operator(p, m):
    from pllm.components import create_component
    from pllm.metrics import benchmark_operator
    component = create_component(p["component"]["component"], p["component"]["params"])
    if "encrypted-softmax" in component.component:
        required = (2 << 30) + (128 << 20)
    else:
        required = 512 << 20
    m.admit(required)
    reports = m.run(lambda _: benchmark_operator(component, lanes=p["lanes"], samples=1,
                            inputs=m.inputs or None, geometry=p["geometry"]))
    if any(r.quality.exact_integer_outputs != r.quality.checked_outputs
           and r.quality.outputs_within_tolerance != r.quality.checked_outputs for r in reports):
        raise TargetUnavailable("operator_oracle_failed", status="failed")
    report = reports[-1]
    m.fixture = {"kind": "caller_owned" if m.inputs else "synthetic", "digest": None,
                 "metadata": {"input_source": report.input_source}}
    m.oracle = {"kind": "independent_operator_oracle", "outcome": "passed",
                "checked_values": sum(r.quality.checked_outputs for r in reports)}
    m.comparison.update(source_digest=digest({"operator": report.method}), numeric_digest=report.numeric_contract_digest,
        privacy_digest=digest({"scope": "local_operator_reference"}), state_digest=digest({"state": "one_use"}),
        workload_digest=digest({"lanes": p["lanes"], "geometry": p["geometry"]}),
        output_digest=m.commitment({"numeric": report.numeric_contract_digest, "oracle": "passed"}),
        measurement_digest=digest({"scope": "bounded_operator"}))
    m.details.update(component_ids=[component.component], operator_reports=[r.to_dict() for r in reports])
    m.metric("operator.online", statistics.median(r.median_online_seconds for r in reports), phase="online")
    m.metric("operator.issuance", statistics.median(r.median_issuance_seconds for r in reports), phase="offline")
    m.metric("operator.material_bytes", report.resources.combined_raw_key_payload_bytes,
             kind="bytes", origin="deterministic", scope="both_party_raw_material")
    m.limitations.extend(report.limitations)
