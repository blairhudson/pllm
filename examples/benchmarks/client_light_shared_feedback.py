"""Compare serial feedback and exhaustive binary lookahead over two resident shared layers."""

import argparse
import asyncio
import json

from pllm.metrics.shared_feedback_probe import run_shared_feedback_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=0, help="Native expansion workers (0 uses Python).")
    parser.add_argument("--compare-lookup", action="store_true",
                        help="Compare Newton, exact lookup, tighter public bounds and shared prompt rows.")
    parser.add_argument("--compare-rounds", action="store_true",
                        help="Repeat both schedules with reduced attention, tree carries and staircase norms.")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_shared_feedback_probe(**vars(args))), indent=2))


if __name__ == "__main__":
    main()
