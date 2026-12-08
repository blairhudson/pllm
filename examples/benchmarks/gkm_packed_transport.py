"""Compare exact packed and ring64 seeded GKM on the same cached public Qwen."""

import argparse
from pathlib import Path

from pllm import ExecutionBudget, Model
from pllm.deployment import LinkConditions
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.metrics import BenchmarkCase, BenchmarkSuite, BenchmarkTarget, Sampling, Scenario, benchmark_suite
from pllm.runtime.delegated_protocol import BATCH_EXECUTION, PACKED_BATCH_EXECUTION
from pllm.runtime.hf_hub import resolve_huggingface_source

from examples.papers.common import MODEL
from examples.papers.gkm import seeded


WORKLOADS = {"4+2": (4, 2), "150+8": (150, 8)}
EXECUTIONS = {
    "ring64": BATCH_EXECUTION,
    "packed": PACKED_BATCH_EXECUTION,
}
# Paper 1's raw four IDs; the longer fixture is Qwen's pinned chat rendering of 121 "hello"s.
LONG_PROMPT_IDS = [
    151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817, 13,
    1446, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 14990,
    *([23811] * 120), 151645, 198, 151644, 77091, 198,
]
PROMPTS = {
    "4+2": {"kind": "token_ids", "ids": [785, 3974, 13876, 38835]},
    "150+8": {"kind": "token_ids", "ids": LONG_PROMPT_IDS},
}


def comparison(input_tokens, output_tokens, *, processes=1):
    source = resolve_huggingface_source(MODEL.source, revision=MODEL.revision, local_files_only=True)
    model = Model.path(str(source.path), model_id=MODEL.source)
    experiment = seeded(model=model, budget=ExecutionBudget(
        requests=1, max_input_tokens=input_tokens, max_new_tokens=output_tokens,
    ))
    cases = tuple(BenchmarkCase(name, BenchmarkTarget.response(
        experiment.with_params(pipeline__components__linear__execution=execution),
        scenario=Scenario.cold(max_output_tokens=output_tokens), backend="native",
        wan=BENCHMARK_WAN, link_conditions=LinkConditions(latency_ms=15),
        public_model_ready=True, state_audit=True, local_dispatch=True,
        expected_input_tokens=input_tokens, expected_output_tokens=output_tokens,
    )) for name, execution in EXECUTIONS.items())
    return BenchmarkSuite(cases, Sampling(
        processes=processes, order="balanced", memory_bytes=10 << 30, timeout_seconds=900,
    ), name="gkm-packed-transport")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--processes", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    input_tokens, output_tokens = WORKLOADS[args.workload]
    suite = comparison(input_tokens, output_tokens, processes=args.processes)
    report = benchmark_suite(suite, output=args.output, inputs={
        case.name: {"prompt": PROMPTS[args.workload]} for case in suite.cases
    })
    rows = [item.to_dict() for item in report.results]
    for row in rows:
        print(f"{row['execution']['case']['name']}: {row['status']} ({row['execution']['failure_code']})")
    print(f"Report: {args.output}")
    if any(row["status"] != "completed" for row in rows):
        return 1
    traffic = report.compare("ring64", "packed", "network.request_all_link_stream_bytes")
    elapsed = report.compare("ring64", "packed", "request.0.full")
    if traffic["status"] != "comparable" or elapsed["status"] != "comparable":
        print(f"Unranked: traffic={traffic.get('reason')}, elapsed={elapsed.get('reason')}")
        return 1
    print(f"{traffic['process_pairs']} matched pair(s) with identical output and full-state commitments")
    for label, result, unit in (("Request traffic", traffic, "bytes"), ("Full request", elapsed, "s")):
        print(f"{label}: {result['control_median']:.2f} → {result['candidate_median']:.2f} {unit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
