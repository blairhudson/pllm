"""Run matched Qwen SDK experiments for the paper adaptations and vocabulary boundary."""

import argparse
from pathlib import Path

from pllm import ExecutionBudget, Experiment, Model
from pllm.deployment import LinkConditions
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.metrics import (
    BenchmarkCase,
    BenchmarkSuite,
    BenchmarkTarget,
    Sampling,
    Scenario,
    benchmark_suite,
)
from pllm.preparation import PreparedInventory
from pllm.profiles import MaskedLinearCpu
from pllm.protocols import ClientBundleTransport
from pllm.roles import PreparedBoundaryRoles, PrivateLookupAndFullHead
from pllm.runtime.hf_hub import resolve_huggingface_source

from examples.papers.runnable import (
    bumblebee, cachemir, fusefss, gkm, maverick, nexus, puma, rosetta, sigma, thor,
)


PREPARED_ADAPTATIONS = {
    module.__name__.rsplit(".", 1)[-1]: module.configuration
    for module in (bumblebee, cachemir, fusefss, maverick, nexus, rosetta, thor)
}


def experiment(arm, output, *, requests=1, output_tokens=2, processes=1, wan=False,
               compact_head=False, paged_bundles=False, rtt_ms=None, public_model_ready=False):
    if (compact_head or paged_bundles) and arm != "boundary":
        raise ValueError("compact head and paged bundles are only available for the boundary comparison")
    if rtt_ms is not None and not wan:
        raise ValueError("simulated RTT requires WAN")
    if public_model_ready and requests != 1 and arm in {"gkm", "sigma", "sigma-radix"}:
        raise ValueError("public model staging for GKM or SIGMA requires one request per SDK process")
    delay = None if rtt_ms is None else LinkConditions(latency_ms=rtt_ms / 2)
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
    elif arm in {"sigma", "sigma-radix"}:
        baseline = sigma.configuration()
        experiments = {"sigma": baseline}
        if arm == "sigma-radix":
            experiments["sigma-radix"] = baseline.with_params(
                name="sigma-radix", pipeline__nonlinear__layout="radix",
            )
        memory_bytes, timeout_seconds = 6 << 30, 3600
    elif arm in {"puma", "boundary"} or arm in PREPARED_ADAPTATIONS:
        original = PREPARED_ADAPTATIONS.get(arm, puma.configuration)()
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
            setup_seconds = 300 if wan else 60
            request_seconds = 60 if wan else 30
            timeout_seconds = max(timeout_seconds, setup_seconds + requests * (request_seconds + 6 * output_tokens))
            prepared = experiments["prepared"]
            components = dict(prepared.pipeline.components)
            if paged_bundles:
                components["delivery"] = ClientBundleTransport(
                    "artifacts", compression="zlib", batch_objects=64, storage="paged",
                )
                prepared = prepared.with_params(pipeline=MaskedLinearCpu(prepared.pipeline.model, **components))
            boundary = (PrivateLookupAndFullHead("parallel", "uniform_residues")
                        if compact_head else PrivateLookupAndFullHead())
            experiments = {
                "prepared": prepared,
                "coupled-boundary": prepared.with_params(
                    name="coupled-boundary",
                    pipeline=MaskedLinearCpu(
                        prepared.pipeline.model,
                        **components,
                        boundary=boundary,
                        topology=PreparedBoundaryRoles(),
                    ),
                ),
            }
    else:
        raise ValueError(f"unknown paper adaptation: {arm}")

    if public_model_ready and arm not in {"gkm", "sigma", "sigma-radix"}:
        for name, config in experiments.items():
            components = dict(config.pipeline.components)
            components["inventory"] = PreparedInventory("request-sized", refill="on-demand")
            experiments[name] = config.with_params(pipeline=MaskedLinearCpu(config.pipeline.model, **components))
    network = BENCHMARK_WAN if wan else None
    cases = tuple(
        BenchmarkCase(
            name,
            BenchmarkTarget.response(
                config.with_params(pipeline__model=model, budget=budget),
                backend="native",
                wan=network,
                link_conditions=delay,
                scenario=scenario,
                local_dispatch=True,
                public_model_ready=public_model_ready,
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
    parser.add_argument("arm", choices=("gkm", "sigma", "sigma-radix", "puma", "boundary", *PREPARED_ADAPTATIONS))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--requests", type=int, default=1, help="requests in the same SDK session")
    parser.add_argument("--output-tokens", type=int, default=2)
    parser.add_argument("--processes", type=int, default=1, help="fresh benchmark processes per case")
    parser.add_argument("--wan", action="store_true",
                        help="simulate shared 100 Mbps down / 40 Mbps up per party; default: unshaped local")
    parser.add_argument("--compact-head", action="store_true",
                        help="for the boundary comparison, use parallel uniformly packed score replies")
    parser.add_argument("--paged-bundles", action="store_true",
                        help="for the boundary comparison, use the same paged artifacts in both arms")
    parser.add_argument("--rtt-ms", type=float,
                         help="simulated round-trip delay per inter-party hop; requires --wan")
    parser.add_argument("--public-model-ready", action="store_true",
                        help="stage authenticated public artifacts before timed requests")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    if args.compact_head and args.arm != "boundary":
        parser.error("--compact-head requires the boundary arm")
    if args.paged_bundles and args.arm != "boundary":
        parser.error("--paged-bundles requires the boundary arm")
    if args.rtt_ms is not None and not args.wan:
        parser.error("--rtt-ms requires --wan")
    if args.public_model_ready and args.requests != 1 and args.arm in {"gkm", "sigma", "sigma-radix"}:
        parser.error("--public-model-ready with GKM or SIGMA requires one request per SDK process")
    report = experiment(args.arm, args.output, requests=args.requests,
                         output_tokens=args.output_tokens, processes=args.processes, wan=args.wan,
                         compact_head=args.compact_head, paged_bundles=args.paged_bundles,
                          rtt_ms=args.rtt_ms, public_model_ready=args.public_model_ready)
    results = [result.to_dict() for result in report.results]
    for row in results:
        print(
            f"{row['execution']['case']['name']}: {row['status']} ({row['execution']['failure_code']})"
        )
    print(f"Report: {args.output}")
    return int(any(row["status"] != "completed" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
