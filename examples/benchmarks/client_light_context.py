"""Measure whole-response context scaling over resident shared KV."""

import argparse
import asyncio
import json

from pllm.metrics.shared_context_probe import (
    DEFAULT_CONTEXT_ARMS, ContextArm, reuse_prefix_attention, run_shared_context_sweep,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, nargs="+", default=(16, 32, 64))
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=4, help="Use 0 for Python expansion.")
    parser.add_argument("--truncation", action="append", help="Run only this method; repeat to compare.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--serial", action="store_true", help="Run selected methods without lookahead.")
    mode_group.add_argument("--compare-attention-reuse", action="store_true",
                            help="Pair each selected method with common-row attention reuse.")
    args = parser.parse_args()
    arms = DEFAULT_CONTEXT_ARMS
    if args.truncation or args.serial or args.compare_attention_reuse:
        mode = "serial" if args.serial else "lookahead"
        arms = tuple(
            ContextArm(f"{method}-{mode}", truncation=method, lookahead=not args.serial)
            for method in args.truncation or ("budgeted",)
        )
    if args.compare_attention_reuse:
        arms += tuple(ContextArm(f"{arm.truncation}-reuse", arm.truncation, transform=reuse_prefix_attention)
                      for arm in arms)
    report = asyncio.run(run_shared_context_sweep(
        decisions=args.decisions, arms=arms, rtt_ms=args.rtt_ms, native_threads=args.native_threads,
    ))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
