"""SIGMA: run masked-wire Q12 gated SiLU in the two-worker PLLM decoder."""

from pllm import benchmark
from pllm.metrics import BenchmarkTarget, Sampling, Scenario

from benchmarks.research.nonlinear_decoders import configuration
from examples.papers.common import MODEL, report_arguments


def experiment(output):
    # Public weights, protected linear and gated MLP regions, trusted client decoder state.
    masked_wire = configuration("unfused", model=MODEL).with_params(
        name="sigma-masked-wire",
        pipeline__nonlinear__dispatch="overlap",
        pipeline__nonlinear__material_encoding="seeded",
    )
    target = BenchmarkTarget.response(
        masked_wire, scenario=Scenario.cold(max_output_tokens=2),
        expected_input_tokens=30, expected_output_tokens=2,
    )
    return benchmark(target, inputs={"prompt": "Hi"}, output=output,
                     sampling=Sampling(processes=1, memory_bytes=6 << 30, timeout_seconds=3600))


def main(argv=None):
    args = report_arguments(__doc__, argv)
    result, = experiment(args.output).results
    status = result.to_dict()["status"]
    print(f"SIGMA: {status}; report: {args.output}")
    return int(status != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
