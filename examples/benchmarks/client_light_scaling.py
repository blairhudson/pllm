"""Measure width and depth sensitivity of generated private feedback."""

import argparse
import asyncio
import json

from pllm.metrics.shared_scaling_probe import run_shared_scaling_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=4)
    parser.add_argument("--quotes-only", action="store_true")
    print(json.dumps(asyncio.run(run_shared_scaling_probe(**vars(parser.parse_args()))), indent=2))


if __name__ == "__main__":
    main()
