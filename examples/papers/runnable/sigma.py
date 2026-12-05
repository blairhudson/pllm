"""SIGMA: run masked-wire Q12 gated SiLU in the two-worker PLLM decoder."""

import argparse
from pathlib import Path

from pllm import Deployment, ExecutionBudget, Experiment, Model, benchmark
from pllm.metrics import BenchmarkTarget, Sampling, Scenario
from pllm.nonlinear import MaskedWireGatedMultiplyQ12
from pllm.profiles import TwoOnlineOffsetCpu
from pllm.protocols import ClientBundleTransport, TwoOnlineOffsetLinear
from pllm.quantization import SymmetricPerRow


def configuration():
    model = Model.hf(
        "Qwen/Qwen2.5-0.5B-Instruct",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        local_files_only=True,
    )
    return Experiment(
        "sigma-masked-wire",
        TwoOnlineOffsetCpu(
            model,
            quantization=SymmetricPerRow(weight_bits=8, activation_bits=8),
            nonlinear=MaskedWireGatedMultiplyQ12(
                layout="unfused", dispatch="overlap", material_encoding="seeded",
            ),
            linear=TwoOnlineOffsetLinear(),
            delivery=ClientBundleTransport("artifacts", compression="zlib", storage="paged", batch_objects=64),
        ),
        Deployment.local(root="."),
        ExecutionBudget(max_input_tokens=64, max_new_tokens=2, requests=1),
    )


def experiment(output):
    # Public weights, protected linear and gated MLP regions, trusted client decoder state.
    target = BenchmarkTarget.response(
        configuration(), scenario=Scenario.cold(max_output_tokens=2),
        expected_input_tokens=30, expected_output_tokens=2,
    )
    return benchmark(target, inputs={"prompt": "Hi"}, output=output,
                     sampling=Sampling(processes=1, memory_bytes=6 << 30, timeout_seconds=3600))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="write JSON to a new file")
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    result, = experiment(args.output).results
    status = result.to_dict()["status"]
    print(f"SIGMA: {status}; report: {args.output}")
    return int(status != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
