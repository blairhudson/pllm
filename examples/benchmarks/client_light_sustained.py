"""Measure consecutive private greedy decisions over two resident shared layers."""

import argparse
import asyncio
import json

from pllm.metrics.shared_sustained_probe import run_shared_sustained_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=0, help="Native expansion workers (0 uses Python).")
    parser.add_argument("--reciprocal-method", choices=("lookup", "newton"), default="lookup")
    parser.add_argument("--score-method", default="standard", help="Shared attention score method.")
    parser.add_argument("--lookahead-only", action="store_true")
    parser.add_argument("--decisions", type=int, default=16)
    parser.add_argument("--compare-truncation", action="store_true",
                        help="Compare tree, split-byte and budgeted arithmetic floors.")
    print(json.dumps(asyncio.run(run_shared_sustained_probe(**vars(parser.parse_args()))), indent=2))


if __name__ == "__main__":
    main()
