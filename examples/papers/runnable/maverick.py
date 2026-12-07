"""Maverick: run bounded RAA coded projection in a prepared PLLM request."""

import argparse
from pathlib import Path

from pllm import Deployment, ExecutionBudget, Experiment, Model
from pllm.kernels import Cpu
from pllm.metrics import BenchmarkCase, BenchmarkSuite, BenchmarkTarget, Sampling, Scenario, benchmark_suite
from pllm.profiles import MaskedLinearCpu
from pllm.protocols import MaverickDelegatedLinear
from pllm.roles import ClientLinearRoles
from pllm.runtime.hf_hub import resolve_huggingface_source


def configuration():
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    source = resolve_huggingface_source(
        model_id, revision="7ae557604adf67be50417f59c2c2f167def9a775", local_files_only=True,
    )
    model = Model.path(str(source.path), model_id=model_id)
    # Run the uncertified coded evaluator in a separate process on the trusted host.
    placement = ClientLinearRoles(
        layer_roles=((0, "qkv_projection"),),
        coded_reference_seed=MaverickDelegatedLinear().get_params()["public_code_seed"],
    )
    pipeline = MaskedLinearCpu(model, kernels=Cpu(threads=1), placement=placement)
    request = Experiment(
        "maverick", pipeline, Deployment.local(root=".pllm/papers/maverick"), ExecutionBudget(1, 4, 2),
    )
    target = BenchmarkTarget.response(
        request, backend="native", scenario=Scenario.cold(max_output_tokens=2), local_dispatch=True,
        expected_input_tokens=4, expected_output_tokens=2,
    )
    return BenchmarkSuite((BenchmarkCase("maverick", target),), Sampling(
        processes=1, repetitions=1, warmups=0, memory_bytes=6 << 30, timeout_seconds=180,
    ))


def experiment(output):
    # Literal "The quick brown fox" in the pinned tokenizer; no chat template.
    prompt = {"kind": "token_ids", "ids": [785, 3974, 13876, 38835]}
    return benchmark_suite(configuration(), output=output, inputs={"maverick": {"prompt": prompt}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="write JSON to a new file")
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    result = experiment(args.output).results[0].to_dict()
    print(f"Maverick: {result['status']}; report: {args.output}")
    return int(result["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
