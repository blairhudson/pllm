"""Compare one and two private selections under matched SDK WAN pacing."""
import argparse
import json
from pathlib import Path

from examples.papers.fusefss_smoke import checked_experiment
from pllm._benchmark_contract import digest
from pllm.deployment import LinkConditions, WanConditions
from pllm.runtime.benchmark_cli import run_loopback_benchmark
from pllm.runtime.fss_protocol import HOLDERS
from pllm.runtime.fss_source import describe_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for fixture and benchmark reports")
    parser.add_argument("--compare-rms", action="store_true", help="Also run parallel RMS indexing on the same source")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True)
    experiment = checked_experiment(root, requests=1, input_rows=1, feedback_discriminator=True)
    wan = WanConditions(download_mbps=100, upload_mbps=40)
    arms = [("", experiment)]
    if args.compare_rms:
        arms.append(("parallel-", experiment.with_params(pipeline__linear__online_schedule="tensor-rms-v1")))
    fingerprint = None
    for prefix, arm in arms:
        fingerprint = measure(arm, root, wan, fingerprint=fingerprint, prefix=prefix)


def measure(experiment, root, wan, *, fingerprint=None, prefix=""):
    schedule = experiment.pipeline.components["linear"].params["online_schedule"]
    # Independent Q12 oracle in test_fss_sdk: 1 -> 2 -> 0. Reusing the
    # initial prefix or feeding back either other ID changes selection two.
    for count, expected in ((1, "<unk>"), (2, "<unk> user: safe")):
        # Startup prices the whole envelope. Quote the actual request, using
        # the executable joined floor rather than the comparison-only split.
        quote = describe_source(experiment, input_rows=1, outputs=count, floor_policy="compare-linear")
        joined = quote["arms"]["joined_ars"]
        census = joined["floor_transport"]
        groups = census["peer_frames_per_holder_by_operator"]
        frames = census["peer_frames_per_holder"]
        if joined["extent"] != "complete" or not frames or sum(groups.values()) != frames:
            raise ValueError(f"Incomplete frame census for {count} selections")
        print(f"{schedule}, {count} selections: {frames} quoted frames per holder", groups, flush=True)
        for rtt in (5, 30):
            link = LinkConditions(latency_ms=rtt / 2)
            report = run_loopback_benchmark(
                model=experiment.pipeline.model.source, model_id=None, tiny=False,
                experiment=experiment, backend="native", local_dispatch=True,
                prompt={"kind": "token_ids", "ids": [1]}, max_output_tokens=count,
                temperature=0, capture_output_digest=True, warmups=0, repetitions=1,
                timeout_seconds=300, emulate_wan=True, wan=wan, docker_network=link,
            )
            path = root / f"{prefix}feedback-{count}-rtt{rtt}.json"
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            run, = report["runs"]
            ledger, = report["topology_accounting"]["runs"]
            measured = report["wan_readiness"]["emulation"]
            program = report["memory_preflight"]["estimate"]["fss_admission"]["complete_program_resources"]
            fingerprint = fingerprint or run["model_fingerprint"]
            if not (report["checks"]["passed"] and fingerprint and fingerprint == run["model_fingerprint"]
                    and program["online_schedule"] == schedule
                    and run["tokens"]["input_tokens"] == 1 and run["tokens"]["output_tokens"] == count
                    and run["generation"]["output_text_digest"] == digest(expected)
                    and measured["native_stream_rate_snapshots_checked"]
                    and measured["native_delay_snapshots_checked"]
                    and measured["conditions_digest"] == wan.digest
                    and measured["link_conditions_digest"] == link.digest):
                raise ValueError(f"Feedback, model, schedule or WAN check failed: {path}")
            timing = run["phase_timing"]
            if timing["peer_sends_by_holder"] != dict.fromkeys(HOLDERS, frames):
                raise ValueError(f"Holder sends differ from request quote: {path}")
            exchange = timing["exchange_callback_seconds_by_holder"]
            if not all(0 < exchange[h] <= timing["online_seconds_by_holder"][h] for h in HOLDERS):
                raise ValueError(f"Missing or invalid holder exchange clocks: {path}")
            print(path.name, f"response={run['durations']['full_seconds']:.3f}s",
                  f"dealer={timing['preparation_seconds']:.3f}s",
                  f"holders={timing['online_seconds']:.3f}s",
                  f"sends/holder={frames}", f"exchange={max(exchange.values()):.3f}s",
                  f"online client bodies={ledger['online_client_serialized_body_bytes']} B",
                  f"client TCP={measured['request_client_stream_bytes']} B",
                  f"all TCP={measured['request_all_link_stream_bytes']} B", flush=True)
    return fingerprint


if __name__ == "__main__":
    main()
