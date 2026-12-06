"""Run matched Qwen SDK requests for GKM, SIGMA, PUMA, and PLLM's vocabulary boundary.

The other seven paper examples already use these exact prompt IDs and output
length in examples/papers/runnable. This experiment reuses their workload for
the three examples whose standalone commands default to chat-formatted input.
"""

import argparse
from pathlib import Path

from pllm import ExecutionBudget, Experiment, Model
from pllm.metrics import (
    BenchmarkCase,
    BenchmarkSuite,
    BenchmarkTarget,
    Sampling,
    Scenario,
    benchmark_suite,
)
from pllm.profiles import MaskedLinearCpu
from pllm.roles import PreparedBoundaryRoles, PrivateLookupAndFullHead
from pllm.runtime.hf_hub import resolve_huggingface_source

from examples.papers.runnable import gkm, puma, sigma


def experiment(arm, output):
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    source = resolve_huggingface_source(
        model_id,
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        local_files_only=True,
    )
    model = Model.path(str(source.path), model_id=model_id)
    budget = ExecutionBudget(1, 4, 2)
    if arm == "gkm":
        experiments = {"gkm": gkm.configuration()}
        memory_bytes, timeout_seconds = 10 << 30, 300
    elif arm == "sigma":
        experiments = {"sigma": sigma.configuration()}
        memory_bytes, timeout_seconds = 6 << 30, 3600
    elif arm in {"puma", "boundary"}:
        original = puma.configuration()
        experiments = {
            case.name: Experiment.from_spec(
                case.target.to_spec()["parameters"]["model"]["experiment"]
            )
            for case in original.cases
        }
        memory_bytes, timeout_seconds = (
            original.sampling.memory_bytes,
            original.sampling.timeout_seconds,
        )
        if arm == "boundary":
            memory_bytes = 8 << 30
            prepared = experiments["prepared"]
            experiments = {
                "prepared": prepared,
                "coupled-boundary": prepared.with_params(
                    name="coupled-boundary",
                    pipeline=MaskedLinearCpu(
                        prepared.pipeline.model,
                        **prepared.pipeline.components,
                        boundary=PrivateLookupAndFullHead(),
                        topology=PreparedBoundaryRoles(),
                    ),
                ),
            }
    else:
        raise ValueError(f"unknown paper adaptation: {arm}")

    cases = tuple(
        BenchmarkCase(
            name,
            BenchmarkTarget.response(
                config.with_params(pipeline__model=model, budget=budget),
                backend="native",
                scenario=Scenario.cold(max_output_tokens=2),
                local_dispatch=True,
                expected_input_tokens=4,
                expected_output_tokens=2,
            ),
        )
        for name, config in experiments.items()
    )
    suite = BenchmarkSuite(
        cases,
        Sampling(
            processes=1,
            repetitions=1,
            warmups=0,
            memory_bytes=memory_bytes,
            timeout_seconds=timeout_seconds,
        ),
        name=f"qwen-paper-sdk-{arm}",
    )
    prompt = {"kind": "token_ids", "ids": [785, 3974, 13876, 38835]}
    return benchmark_suite(
        suite, inputs={case.name: {"prompt": prompt} for case in cases}, output=output
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("gkm", "sigma", "puma", "boundary"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    results = [result.to_dict() for result in experiment(args.arm, args.output).results]
    for row in results:
        print(
            f"{row['execution']['case']['name']}: {row['status']} ({row['execution']['failure_code']})"
        )
    print(f"Report: {args.output}")
    return int(any(row["status"] != "completed" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
