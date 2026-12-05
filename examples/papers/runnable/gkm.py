"""GKM: generate against public weights with two workers and verify before output."""

from pllm import benchmark
from pllm.metrics import BenchmarkTarget, Sampling, Scenario

from examples.papers.common import report_arguments
from examples.papers.gkm import benchmark_experiment


def experiment(output):
    target = BenchmarkTarget.response(
        benchmark_experiment(),  # Two shares, Q11/ring64, client-local KV, final verification.
        scenario=Scenario.cold(max_output_tokens=2),
        expected_input_tokens=30,
        expected_output_tokens=2,
    )
    return benchmark(target, inputs={"prompt": "hi"}, output=output,
                     sampling=Sampling(processes=1, memory_bytes=10 << 30))


def main(argv=None):
    args = report_arguments(__doc__, argv)
    result, = experiment(args.output).results
    status = result.to_dict()["status"]
    print(f"GKM: {status}; report: {args.output}")
    return int(status != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
