"""Explicit raw-ring subset; requires later native/dispatcher integration."""
from pllm.metrics import benchmark_operator
from pllm.protocols import ReplicatedSecretMultiply


def main() -> None:
    report = benchmark_operator(
        ReplicatedSecretMultiply(), lanes=4, samples=1,
        geometry={"primitive": "ring_product"},
    )
    print(report.to_json(), end="")


if __name__ == "__main__":
    main()
