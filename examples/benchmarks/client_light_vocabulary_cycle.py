"""Measure replenished private radix vocabulary feedback."""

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
    parser.add_argument("--candidates", type=int, default=256)
    parser.add_argument("--single-opening", action="store_true")
    parser.add_argument("--fused-decoder", action="store_true", help="requires --single-opening")
    parser.add_argument("--compact-head", action="store_true", help="requires --single-opening")
    args = parser.parse_args()
    if (args.fused_decoder or args.compact_head) and not args.single_opening:
        parser.error("--fused-decoder and --compact-head require --single-opening")
    print(json.dumps(asyncio.run(run_shared_vocabulary_cycle_probe(**vars(args))), indent=2))


if __name__ == "__main__":
    main()
