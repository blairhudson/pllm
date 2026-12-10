"""Generated checked Decoder 1+2, using ordinary native benchmark owners.

Run from the repository root, in fresh processes, with the native slot:
    uv run --no-sync python -m examples.papers.fusefss_phase_resources success
    uv run --no-sync python -m examples.papers.fusefss_phase_resources late-reject

The success arm writes the ordinary loopback report to target/ after validation.
Both arms print collected phase observations to stdout on a retirement refusal.
The late rejection is the real checked-domain
failure at final disclosure after both holders consumed their complete tapes.

Disk planning estimate (both arms run serially): 2 GiB free-space reserve,
3,840 bytes of matrix payload/statistics by source geometry across three roles,
plus tapes and replay guards. Prior generated tensor control had about 11 MiB
of actual tapes and 3,851 records/holder (about 0.52 MiB of indexed guards at
that count). This suggests about 2.03 GiB on the native temporary volume;
budget 4 GiB for scheduling. Neither number is an admission quote: the
ordinary imported-program bound is printed before role launch.
The preparation remainder includes encoding, planning, and issuance; ordinary
worker clocks do not isolate tape encoding time.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import monotonic
from unittest.mock import patch

from examples.papers.fusefss_smoke import checked_experiment


def _report_and_check_retirement(sampler, roles, *, timings, phases, rss, receipts):
    retirement = sampler.runtime.owned_provider_retirement
    print("Ordinary provider retirement:", json.dumps(retirement, sort_keys=True))

    def elapsed(start, end):
        return phases[end] - phases[start]

    print("Ordinary native timings:", json.dumps(timings, sort_keys=True))
    timing_complete = (timings is not None and timings["preparation_seconds"] is not None
                       and timings["online_seconds"] is not None)
    if timing_complete:
        envelope = elapsed("holder_online_envelope", "final_disclosure")
        holder_times = timings["online_seconds_by_holder"].values()
        print(f"Holder online envelope: {envelope:.6f}s; holder overlap bounded by "
              f"[{max(0, sum(holder_times) - envelope):.6f}, {min(holder_times):.6f}]s")
    for start, end in zip(phases, list(phases)[1:]):
        samples, peak = rss.get(start, (0, None))
        print(f"{start}: {elapsed(start, end):.6f}s, RSS samples={samples}, peak_bytes={peak}")
    if "late_rejection" in phases:
        print(f"Late rejection to ordinary benchmark settlement: "
              f"{elapsed('late_rejection', 'benchmark_settled'):.6f}s")
    print("Holder tape counts:", json.dumps(receipts, sort_keys=True))
    sampled = sampler._report()
    print(f"Ordinary RSS through settlement: samples={sampled['samples']}, "
          f"complete={sampled['complete']}, peak_bytes={sampled['sampled_total_peak_rss_bytes']}",
          flush=True)

    owners = retirement.get("owners", ())
    if (retirement["observation_complete"] is not True
            or retirement["topology_close_outcome"] != "completed"
            or retirement["dashboard_topology_close_outcome"] != "completed"
            or len(owners) != len(roles)
            or {role for owner in owners
                if owner["state"] == "retired" and owner["returncode"] == 0
                and owner.get("graceful") is True and len(owner["roles"]) == 1
                for role in owner["roles"]} != set(roles)):
        raise RuntimeError("missing clean ordinary provider retirement observation")
    if not timing_complete:
        raise RuntimeError("missing completed native timing counters")


def run(arm, target):
    from pllm.runtime import fss_transport
    from pllm.runtime.benchmark_cli import _LoopbackNumericRefusal, run_loopback_benchmark
    from pllm.runtime.benchmark_delegated import fss_phase_timing
    from pllm.runtime.benchmark_resources import ProcessMemorySampler
    from pllm.runtime.fss_client import FssClient, _FssControlDiagnostics
    from pllm.runtime.host_swap import host_snapshot, validate_counter_identity
    from pllm.runtime.process_usage import provider_lifetime_usage
    from pllm.runtime.servers import LocalTopology

    success = arm == "success"
    token = 0 if success else 1
    prompt = {"kind": "token_ids", "ids": [token]}
    phases, rss, receipts = {"startup": monotonic()}, {}, {}
    phase = "startup"
    sampler_owner = None
    timings = None
    expected_rejection = False

    def enter(label):
        nonlocal phase
        phases[label] = monotonic()
        phase = label

    sample = ProcessMemorySampler._sample
    record_boundary = _FssControlDiagnostics.record_boundary
    fail_boundary = _FssControlDiagnostics.fail_boundary
    execute = FssClient._execute
    receive = fss_transport._receipt
    qualify = LocalTopology._qualify_fss_decoder
    boundaries = {
        ("worker_a", "admit", "entered"): "worker_a_source_staging",
        ("worker_b", "admit", "entered"): "worker_b_source_staging",
        ("dealer", "admit", "entered"): "dealer_source_staging",
        ("dealer", "admit", "validated"): "bind",
        ("dealer", "prepare", "entered"): "tape_preparation",
        ("dealer", "prepare", "validated"): "dealer_request_retirement",
        ("dealer", "finish", "validated"): "input_release",
        ("worker_a", "start", "entered"): "holder_online_envelope",
        ("client", "reconstruct", "entered"): "final_disclosure",
        ("client", "retire", "entered"): "client_request_retirement",
        ("client", "retire", "validated"): "request_retired",
    }

    def observe_sample(sampler):
        nonlocal sampler_owner
        sampler_owner = sampler
        label, count = phase, sampler.samples
        sample(sampler)
        # Drop samples that straddle phase boundaries. Never reset the normal
        # sampler's peaks, and never turn an absent phase sample into zero RSS.
        if phase == label and sampler.samples > count:
            latest = sampler.failure_snapshot()
            if latest is not None:
                row = rss.setdefault(label, [0, 0])
                row[0] += 1
                row[1] = max(row[1], latest["latest_total_bytes"])

    def observe_boundary(attempt, role, action, status):
        record_boundary(attempt, role, action, status)
        label = boundaries.get((role, action, status))
        if label is not None:
            enter(label)

    def observe_failure(cls, attempt):
        if phase == "final_disclosure":
            enter("late_rejection")
        fail_boundary(attempt)

    def execute_exact(client, source, ids, count, attempt):
        if tuple(ids) != (token,) or count != 2:
            raise AssertionError("generated fixture did not enter exact 1+2 path")
        result = execute(client, source, ids, count, attempt)
        if not success or result.selected != (0, 0):
            raise AssertionError("generated fixture differs from independent selection oracle")
        return result

    def observe_receipt(raw, role, **kwargs):
        result = receive(raw, role, **kwargs)
        if role in fss_transport.HOLDERS:
            storage = result[2]
            receipts[role] = {key: storage[key] for key in
                              ("records_written", "records_read", "encrypted_file_bytes_written")}
        return result

    def observe_qualification(topology):
        enter("source_qualification")
        try:
            return qualify(topology)
        finally:
            memory = topology.memory_admission or {}
            candidate = memory.get("candidates", {}).get("native", {})
            estimate = memory.get("estimate", {}).get("components", {})
            print(f"Native temporary device: {gettempdir()}")
            print("Ordinary disk admission:", json.dumps({
                "scope": memory.get("admission_scope"),
                "required_disk_bytes": candidate.get("required_disk_bytes"),
                "available_disk_bytes": (memory.get("host") or {}).get("disk_free"),
                **{key: estimate[key] for key in ("fss_source_disk_bytes",
                    "fss_encrypted_tape_disk_bytes", "fss_guard_disk_bytes") if key in estimate},
            }, sort_keys=True), flush=True)
            enter("role_startup")

    def progress(message):
        print(message, flush=True)
        if message == "Stopping benchmark roles":
            # Sample the existing worker clocks while they are still available.
            # Keep this observation outside the process-retirement timer.
            nonlocal timings
            if set(receipts) == set(fss_transport.HOLDERS):
                enter("post_request_metrics")
                processes = sampler_owner.runtime._topology.worker_process_metrics()
                timings = fss_phase_timing({"processes": processes})
            enter("provider_retirement_and_settlement")

    host_before = host_snapshot()
    report = None
    with TemporaryDirectory(prefix=f"fusefss-phase-{arm}-", dir=target) as root:
        experiment = checked_experiment(Path(root).resolve(), requests=1, input_rows=1).with_params(
            pipeline__linear__material_delivery="batch-v1", pipeline__linear__online_schedule="tensor-v1")
        with (
            patch.object(ProcessMemorySampler, "_sample", observe_sample),
            patch.object(_FssControlDiagnostics, "record_boundary", staticmethod(observe_boundary)),
            patch.object(_FssControlDiagnostics, "fail_boundary", classmethod(observe_failure)),
            patch.object(FssClient, "_execute", execute_exact),
            patch.object(fss_transport, "_receipt", observe_receipt),
            patch.object(LocalTopology, "_qualify_fss_decoder", observe_qualification),
        ):
            try:
                report = run_loopback_benchmark(model=experiment.pipeline.model.source, model_id=None,
                    tiny=False, prompt=prompt, max_output_tokens=2, warmups=0, repetitions=1,
                    timeout_seconds=60, experiment=experiment, backend="native", progress=progress,
                    local_dispatch=True, temperature=0, capture_output_digest=True,
                    _local_graceful_stop=True)
            except _LoopbackNumericRefusal:
                if success:
                    raise
                expected_rejection = True
        enter("benchmark_settled")

    if expected_rejection != (not success) or (not success and "late_rejection" not in phases):
        raise RuntimeError("expected outcome was not observed at the required boundary")
    if set(receipts) != set(fss_transport.HOLDERS) or any(
        not (0 < row["records_read"] == row["records_written"]) for row in receipts.values()
    ):
        raise RuntimeError("both holders must have consumed their complete tapes")
    _report_and_check_retirement(sampler_owner, fss_transport.ROLES, timings=timings,
                                 phases=phases, rss=rss, receipts=receipts)
    runtime = sampler_owner.runtime
    print("Ordinary provider lifetime usage:", json.dumps(provider_lifetime_usage(
        runtime._topology, fss_transport.ROLES, local_cpu_loopback=True,
        source_present=True), sort_keys=True))
    host_after = host_snapshot()
    validate_counter_identity(host_after, host_before)
    guard = runtime._memory_guard
    print(f"Ordinary watchdog: minimum_available_bytes={guard.minimum_available_bytes}, "
          f"maximum_swap_used_growth_bytes={guard.maximum_swap_growth_bytes}")
    print(f"Host endpoint availability: before={host_before['available_estimate_bytes']}, "
          f"after={host_after['available_estimate_bytes']}")
    print(f"Host endpoint swapout delta: {host_after['swapout_bytes'] - host_before['swapout_bytes']} bytes")
    if report is not None:
        (target / "fusefss-checked-decoder-phase-resources.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arm", choices=("success", "late-reject"))
    options = parser.parse_args()
    target = Path("target")
    target.mkdir(exist_ok=True)
    run(options.arm, target)


if __name__ == "__main__":
    main()
