"""Compare exact per-lane floors with indexed-vector attention probabilities."""

import argparse
import asyncio
import json

from pllm.metrics.shared_probability_fusion_probe import run_shared_probability_fusion_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=2, choices=range(1, 17))
    parser.add_argument("--native-threads", type=int, default=4, choices=range(0, 9))
    parser.add_argument("--quote-only", action="store_true")
    result = asyncio.run(run_shared_probability_fusion_probe(**vars(parser.parse_args())))
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
