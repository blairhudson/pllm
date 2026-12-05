"""PUMA: compare clipped softmax with the prepared public-weight W8A8 control."""

import argparse
from pathlib import Path

from pllm import Deployment, ExecutionBudget, Experiment, Model
from pllm.kernels import Cpu
from pllm.metrics import BenchmarkCase, BenchmarkSuite, BenchmarkTarget, Sampling, Scenario, benchmark_suite
from pllm.profiles import MaskedLinearCpu
from pllm.quantization import SymmetricPerRow


def configuration():
    model = Model.hf(
        "Qwen/Qwen2.5-0.5B-Instruct",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        local_files_only=True,
    )
    prepared = MaskedLinearCpu(
        model, kernels=Cpu(threads=1),
        quantization=SymmetricPerRow(weight_bits=8, activation_bits=8),
    )
    clipped = prepared.with_params(quantization=SymmetricPerRow(attention_softmax="clipped_exp5_f32"))
    deployment = Deployment.local(root=".pllm/papers/prepared")
    budget = ExecutionBudget(requests=1, max_input_tokens=32, max_new_tokens=2)
    cases = tuple(
        BenchmarkCase(arm, BenchmarkTarget.response(
            Experiment(name, pipeline, deployment, budget),
            scenario=Scenario.cold(max_output_tokens=2), backend="native",
            expected_input_tokens=32, expected_output_tokens=2,
        ))
        for arm, name, pipeline in (
            ("prepared", "prepared-w8a8", prepared),
            ("clipped", "puma-clipped-softmax", clipped),
        )
    )
    return BenchmarkSuite(cases, Sampling(
        processes=1, repetitions=1, warmups=0, memory_bytes=4 << 30, timeout_seconds=180,
    ), name="puma-prepared-qwen")


def experiment(output):
    # Both arms use the same preparation policy and fresh one-use masks.
    comparison = configuration()
    return benchmark_suite(comparison, output=output, inputs={
        case.name: {"prompt": "hello world!"} for case in comparison.cases
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="write JSON to a new file")
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    results = [result.to_dict() for result in experiment(args.output).results]
    for row in results:
        print(f"{row['execution']['case']['name']}: {row['status']}")
    print(f"Report: {args.output}")
    return int(any(row["status"] != "completed" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
