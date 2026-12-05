"""PUMA: compare clipped softmax with the prepared public-weight W8A8 control."""

from pllm.metrics import benchmark_suite

from examples.papers.common import report_arguments
from examples.papers.puma_prepared import WORKLOADS, suite


def experiment(output):
    model, prompt = WORKLOADS["qwen"]
    # Same one-use stage masks in both arms; only the attention softmax changes.
    comparison = suite(model, name="qwen")
    return benchmark_suite(comparison, output=output, inputs={
        case.name: {"prompt": prompt} for case in comparison.cases
    })


def main(argv=None):
    args = report_arguments(__doc__, argv)
    results = [result.to_dict() for result in experiment(args.output).results]
    for row in results:
        print(f"{row['execution']['case']['name']}: {row['status']}")
    print(f"Report: {args.output}")
    return int(any(row["status"] != "completed" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
