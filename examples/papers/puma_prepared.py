"""Compare PUMA-inspired clipped attention with ordinary prepared W8A8."""

import argparse
from pathlib import Path

from pllm import ExecutionBudget, Experiment, Model
from pllm.metrics import BenchmarkCase, BenchmarkSuite, BenchmarkTarget, Sampling, Scenario, benchmark_suite
from pllm.quantization import SymmetricPerRow

from examples.papers.common import MODEL as QWEN
from examples.papers.prepared import experiment as prepared_experiment


MODEL = Model.hf(
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
    local_files_only=True,
)
BUDGET = ExecutionBudget(requests=1, max_input_tokens=32, max_new_tokens=2)
# The models' chat templates render different token counts for the same text.
WORKLOADS = {"smollm2": (MODEL, "hello"), "qwen": (QWEN, "hello world!")}


def suite(model=MODEL, *, processes=1, name="smollm2"):
    """Use the same source, prepared protocol, and greedy workload in both arms."""
    control = prepared_experiment(model, BUDGET)
    candidate = Experiment(
        "puma-clipped-softmax",
        control.pipeline.with_params(quantization=SymmetricPerRow(attention_softmax="clipped_exp5_f32")),
        control.deployment,
        control.budget,
    )
    cases = tuple(
        BenchmarkCase(name, BenchmarkTarget.response(
            experiment, scenario=Scenario.cold(max_output_tokens=2), backend="native",
            expected_input_tokens=32, expected_output_tokens=2,
        ))
        for name, experiment in (("prepared", control), ("clipped", candidate))
    )
    return BenchmarkSuite(cases, Sampling(
        processes=processes, repetitions=1, warmups=0, memory_bytes=4 << 30, timeout_seconds=180,
    ), name=f"puma-prepared-{name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=WORKLOADS, default="smollm2")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    model, prompt = WORKLOADS[args.model]
    experiment_suite = suite(model, processes=args.processes, name=args.model)
    run = benchmark_suite(experiment_suite, inputs={
        case.name: {"prompt": prompt} for case in experiment_suite.cases
    }, output=args.output)
    for result in run.results:
        row = result.to_dict()
        print(f"{row['execution']['case']['name']}: {row['status']}")
    return 0 if all(result.to_dict()["status"] == "completed" for result in run.results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
