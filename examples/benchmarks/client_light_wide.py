"""Compare exact 16-bit floor protocols on an unshaped local transport."""

import argparse
import asyncio
import json

from pllm.metrics.shared_wide_probe import run_shared_wide_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, default=64)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--native-threads", type=int, default=0)
    args = parser.parse_args()
    report = asyncio.run(run_shared_wide_probe(
        elements=args.elements, repetitions=args.repetitions, native_threads=args.native_threads,
    ))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
