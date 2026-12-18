"""Measure party-local private greedy selection and resident embedding feedback."""

import argparse
import asyncio
import json

from pllm.metrics.shared_vocabulary_probe import run_shared_vocabulary_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=0, help="Native expansion workers (0 uses Python).")
    parser.add_argument("--compare-fast", action="store_true", help="Add matched radix FSS selection and feedback.")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_shared_vocabulary_probe(**vars(args))), indent=2))


if __name__ == "__main__":
    main()
