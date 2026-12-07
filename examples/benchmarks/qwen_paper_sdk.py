"""Run Qwen SDK experiments for GKM, SIGMA, PUMA, and PLLM's vocabulary boundary.

The other seven paper examples in examples/papers/runnable already use these
prompt IDs and the default two-token output. This experiment reuses that
workload for three examples whose standalone commands use chat-formatted input.
"""

import argparse
from pathlib import Path

from pllm import ExecutionBudget, Experiment, Model
from pllm.deployment.wan import BENCHMARK_WAN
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


def experiment(arm, output, *, requests=1, output_tokens=2, processes=1, wan=False):
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    source = resolve_huggingface_source(
        model_id,
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        local_files_only=True,
    )
    model = Model.path(str(source.path), model_id=model_id)
    budget = ExecutionBudget(requests, 4, output_tokens)
    scenario = (Scenario.cold(max_output_tokens=output_tokens) if requests == 1
                else Scenario.repeat(count=requests, max_output_tokens=output_tokens))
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
            # The deadline covers the complete session, including all decode steps.
            timeout_seconds = max(timeout_seconds, 60 + requests * (30 + 6 * output_tokens))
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

    network = BENCHMARK_WAN if wan else None
    cases = tuple(
        BenchmarkCase(
            name,
            BenchmarkTarget.response(
                config.with_params(pipeline__model=model, budget=budget),
                backend="native",
                wan=network,
                scenario=scenario,
                local_dispatch=True,
                expected_input_tokens=4,
                expected_output_tokens=output_tokens,
            ),
        )
        for name, config in experiments.items()
    )
    suite = BenchmarkSuite(
        cases,
        Sampling(
            processes=processes,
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
    parser.add_argument("--requests", type=int, default=1, help="requests in the same SDK session")
    parser.add_argument("--output-tokens", type=int, default=2)
    parser.add_argument("--processes", type=int, default=1, help="fresh benchmark processes per case")
    parser.add_argument("--wan", action="store_true",
                        help="simulate shared 40 Mbps upload and download per party; default: unshaped local")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    report = experiment(args.arm, args.output, requests=args.requests,
                         output_tokens=args.output_tokens, processes=args.processes, wan=args.wan)
    results = [result.to_dict() for result in report.results]
    for row in results:
        print(
            f"{row['execution']['case']['name']}: {row['status']} ({row['execution']['failure_code']})"
        )
    print(f"Report: {args.output}")
    return int(any(row["status"] != "completed" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
