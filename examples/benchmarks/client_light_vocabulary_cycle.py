"""Measure replenished 256-candidate radix vocabulary feedback."""

import argparse
import asyncio
import json

from pllm.metrics.shared_vocabulary_cycle_probe import run_shared_vocabulary_cycle_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--decisions", type=int, default=3)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=0)
    print(json.dumps(asyncio.run(run_shared_vocabulary_cycle_probe(**vars(parser.parse_args()))), indent=2))


if __name__ == "__main__":
    main()
