"""Compare direct arithmetic and Boolean FSS exact floors over local peer queues."""

import argparse
import asyncio
import json

from pllm.metrics.shared_arithmetic_fss_probe import run_shared_arithmetic_fss_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_shared_arithmetic_fss_probe(repeats=args.repeats)), indent=2))


if __name__ == "__main__":
    main()
