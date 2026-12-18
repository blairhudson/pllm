"""Measure exact batched public projections following a shared normalization tail."""

import argparse
import asyncio
import json

from pllm.metrics.shared_norm_projection import run_projection_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=896)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_projection_benchmark(
        width=args.width, repetitions=args.repetitions,
    )), indent=2))


if __name__ == "__main__":
    main()
