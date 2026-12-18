"""Compare greedy and global allocation on fused client-light SDK schedules."""

import argparse
import asyncio
import json

from pllm.metrics.shared_global_probe import run_shared_global_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, choices=(16, 32, 48), required=True)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    report = asyncio.run(run_shared_global_probe(
        decisions=args.decisions, rtt_ms=args.rtt_ms, native_threads=args.threads,
    ))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
