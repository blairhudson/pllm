"""Measure the shared-decoder exchange lower bound with the protected SDK."""

import argparse
import asyncio
import json

from pllm.metrics.shared_batch_probe import run_shared_batch_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, default=16)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--native-threads", type=int, default=4)
    parser.add_argument("--native-arithmetic", action="store_true")
    print(json.dumps(asyncio.run(run_shared_batch_probe(**vars(parser.parse_args()))), indent=2))


if __name__ == "__main__":
    main()
