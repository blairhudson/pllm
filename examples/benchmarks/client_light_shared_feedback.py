"""Compare serial feedback and exhaustive binary lookahead over two resident shared layers."""

import argparse
import asyncio
import json

from pllm.metrics.shared_feedback_probe import run_shared_feedback_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtt-ms", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_shared_feedback_probe(rtt_ms=args.rtt_ms)), indent=2))


if __name__ == "__main__":
    main()
