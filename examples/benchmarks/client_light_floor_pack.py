"""Measure lossless short-floor key packing against matched cycle controls."""

import argparse
import asyncio
import json

from pllm.metrics.shared_floor_pack_probe import run_shared_floor_pack_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, choices=(2, 16, 32, 48), default=32)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    report = asyncio.run(run_shared_floor_pack_probe(
        decisions=args.decisions, cycles=args.cycles, native_threads=args.threads,
    ))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
