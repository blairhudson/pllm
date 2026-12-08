"""Compare the Paper 1 FuseFSS adaptation with fixed placement on staged Qwen."""

import argparse
import json
from pathlib import Path

from pllm import ExecutionBudget, Experiment, Model
from pllm.deployment import LinkConditions
from pllm.metrics import (
    BenchmarkCase, BenchmarkSuite, BenchmarkTarget, BuildRef, Sampling, Scenario, benchmark_suite,
)
from pllm.preparation import PreparedInventory
from pllm.profiles import MaskedLinearCpu
from pllm.runtime.hf_hub import resolve_huggingface_source

from benchmarks.research.sota_combinations import MODEL, REVISION, placement_pairs
from examples.benchmarks.wan_placement import PROMPT, WAN, placed_variant
from examples.papers.runnable import fusefss
from examples.prepared_sdk import build_experiment


FUSEFSS_WORKLOADS = ("4+2", "8+8")
WORKLOADS = {"4+2": (4, 2), "8+8": (8, 8), "150+8": (150, 8)}
PROMPTS = {
    "4+2": {"kind": "token_ids", "ids": list(PROMPT)},
    "8+8": {"kind": "token_ids", "ids": list(PROMPT) * 2},
    # Pinned Qwen's chat template brings the 121 repeated words to 150 tokens.
    "150+8": "hello" + " hello" * 120,
}


def fixed_experiment(workload):
    input_tokens, output_tokens = WORKLOADS[workload]
    source = resolve_huggingface_source(MODEL, revision=REVISION, local_files_only=True)
    model = Model.path(str(source.path), model_id=MODEL)
    budget = ExecutionBudget(1, input_tokens, output_tokens)
    baseline = build_experiment(model).with_params(
        budget=budget, pipeline__cache__fixed_input_tokens=input_tokens,
    )
    config = json.loads((source.path / "config.json").read_bytes())
    fixed, _ = placement_pairs()
    return placed_variant(baseline, "fixed", fixed, config, rows=input_tokens)


def fusefss_experiment(placement):
    original = fusefss.configuration().cases[0].target.to_spec()["parameters"]["model"]["experiment"]
    paper = Experiment.from_spec(original)
    components = dict(paper.pipeline.components)
    components["inventory"] = PreparedInventory("request-sized", refill="on-demand")
    return paper.with_params(
        pipeline=MaskedLinearCpu(placement.pipeline.model, **components), budget=placement.budget,
    )


def comparison(workload, *, processes, fixed_only=False, state_audit=False, optimized_python=None):
    if not fixed_only and workload not in FUSEFSS_WORKLOADS:
        raise ValueError("the Paper 1 FuseFSS adaptation supports at most eight prefill rows")
    input_tokens, output_tokens = WORKLOADS[workload]
    placement = fixed_experiment(workload)
    stock = BuildRef()
    optimized = BuildRef(str(optimized_python)) if optimized_python is not None else stock
    arms = []
    if not fixed_only:
        arms.append(("fusefss", fusefss_experiment(placement), optimized))
    arms.append(("fixed", placement, stock))
    if optimized_python is not None:
        arms.append(("optimized-fixed", placement, optimized))
    cases = tuple(BenchmarkCase(name, BenchmarkTarget.response(
        experiment, backend="native", wan=WAN, link_conditions=LinkConditions(latency_ms=15),
        scenario=Scenario.cold(max_output_tokens=output_tokens), local_dispatch=True,
        public_model_ready=True, expected_input_tokens=input_tokens,
        expected_output_tokens=output_tokens, state_audit=state_audit,
    ), build=build) for name, experiment, build in arms)
    return BenchmarkSuite(cases, Sampling(
        processes=processes, order="balanced", memory_bytes=8 << 30, timeout_seconds=300,
    ), name=f"fusefss-placement-{workload}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--fixed-only", action="store_true",
                        help="run fixed placement alone; required for 150+8")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--processes", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--state-audit", action="store_true")
    parser.add_argument("--optimized-python", type=Path,
                        help="Python with the optimized wheel; this interpreter also runs FuseFSS")
    args = parser.parse_args()
    if not args.fixed_only and args.workload not in FUSEFSS_WORKLOADS:
        parser.error("FuseFSS admits at most eight prefill rows; use --fixed-only")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    optimized_python = args.optimized_python.absolute() if args.optimized_python else None
    suite = comparison(args.workload, processes=args.processes, fixed_only=args.fixed_only,
                       state_audit=args.state_audit, optimized_python=optimized_python)
    report = benchmark_suite(suite, output=args.output, inputs={
        case.name: {"prompt": PROMPTS[args.workload]} for case in suite.cases
    })
    rows = [item.to_dict() for item in report.results]
    for row in rows:
        execution = row["execution"]
        print(f"{execution['case']['name']} {execution['replicate']}: {row['status']} ({execution['failure_code']})")
    print(f"Report: {args.output}")
    return int(any(row["status"] != "completed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
