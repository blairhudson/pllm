"""Compare serial and one-ahead preparation across independent feedback pairs."""

import argparse
import asyncio
import json

from pllm.metrics.shared_overlap_probe import run_shared_overlap_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=4, help="Native expansion workers (0 uses Python).")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_shared_overlap_probe(**vars(args))), indent=2))


if __name__ == "__main__":
    main()
