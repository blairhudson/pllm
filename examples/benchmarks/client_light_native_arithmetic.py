"""Measure opt-in native compact arithmetic FSS against the Python control."""

import argparse
import asyncio
import json

from pllm.metrics.shared_native_arithmetic_probe import (
    run_shared_native_arithmetic_local,
    run_shared_native_arithmetic_wan,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--wan", action="store_true", help="Measure sustained shaped peer TCP.")
    parser.add_argument("--decisions", type=int, default=16, help="For --wan.")
    parser.add_argument("--rtt-ms", type=int, default=30, help="For --wan.")
    args = parser.parse_args()
    if args.wan:
        result = asyncio.run(run_shared_native_arithmetic_wan(
            decisions=args.decisions, rtt_ms=args.rtt_ms, threads=args.threads,
        ))
    else:
        result = run_shared_native_arithmetic_local(repeats=args.repeats, threads=args.threads)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
