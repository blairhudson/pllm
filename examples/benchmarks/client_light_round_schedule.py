"""Run the SDK's independent opening batch experiment."""

import argparse
import asyncio
import json

from pllm.metrics.shared_round_probe import run_shared_round_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_shared_round_probe(repetitions=args.repetitions)), indent=2))


if __name__ == "__main__":
    main()
