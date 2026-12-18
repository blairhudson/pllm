"""Measure compact arbitration of exact floors on a sustained shared decoder."""

import argparse
import asyncio
import json

from pllm.metrics.shared_compact_fss_probe import run_shared_compact_fss_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, default=16)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=4)
    print(json.dumps(asyncio.run(run_shared_compact_fss_probe(**vars(parser.parse_args()))), indent=2))


if __name__ == "__main__":
    main()
