"""GKM: generate against public weights with two workers and verify before output."""

import argparse
from pathlib import Path

from pllm import Deployment, ExecutionBudget, Experiment, Model, Pipeline, benchmark
from pllm.kernels import Cpu
from pllm.metrics import BenchmarkTarget, Sampling, Scenario
from pllm.nonlinear import F32Activation
from pllm.numeric import Q11I16Ring64Boundary
from pllm.operators import (
    F32Add,
    F32AddBias,
    F32CausalAttention,
    F32Multiply,
    F32RmsNorm,
    F32Rotary,
    FullVocabularyHead,
    GreedySelection,
)
from pllm.protocols import (
    OpenWeightVerifiableOutsourcing,
    TwoShareInput,
    VerifiedPublicF32Lookup,
)
from pllm.roles import TwoOnlineDelegationRoles
from pllm.state import ClientLocalKv
from pllm.verification import PublishedLinearVerify


def configuration(output_tokens=2):
    model = Model.hf(
        "Qwen/Qwen2.5-0.5B-Instruct",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        local_files_only=True,
    )
    return Experiment(
        "gkm-benchmark",
        Pipeline(model, components={
            "linear": OpenWeightVerifiableOutsourcing(
                capacity="decoder", sharing="full", generation="fixed_length_greedy",
            ),
            "input": TwoShareInput(),
            "lookup": VerifiedPublicF32Lookup(),
            "numeric": Q11I16Ring64Boundary(),
            "rmsnorm": F32RmsNorm(epsilon="source"),
            "rotary": F32Rotary(configuration="source"),
            "attention": F32CausalAttention(heads="source", kv="state"),
            "activation": F32Activation(function="source"),
            "multiply": F32Multiply(),
            "bias": F32AddBias(placement="after-reconstruction"),
            "add": F32Add(),
            "head": FullVocabularyHead(linear="linear", rows="last-prefill-and-each-decode"),
            "selection": GreedySelection(eos="continue", logits="complete"),
            "verification": PublishedLinearVerify(acceptance="request"),
            "topology": TwoOnlineDelegationRoles(),
            "state": ClientLocalKv(),
            "kernels": Cpu(threads=1),
        }),
        Deployment.local(root="target/paper-benchmarks/gkm-deployment"),
        ExecutionBudget(requests=1, max_input_tokens=32, max_new_tokens=output_tokens),
    )


def experiment(output, *, output_tokens=2):
    target = BenchmarkTarget.response(
        configuration(output_tokens),
        scenario=Scenario.cold(max_output_tokens=output_tokens),
        expected_input_tokens=30,
        expected_output_tokens=output_tokens,
    )
    return benchmark(target, inputs={"prompt": "hi"}, output=output,
                     sampling=Sampling(processes=1, memory_bytes=10 << 30))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="write JSON to a new file")
    parser.add_argument("--output-tokens", type=int, default=2, choices=range(1, 66),
                        metavar="1..65", help="fixed greedy generation window (default: 2)")
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    result, = experiment(args.output, output_tokens=args.output_tokens).results
    status = result.to_dict()["status"]
    print(f"GKM: {status}; report: {args.output}")
    return int(status != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
