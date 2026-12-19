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
    parser.add_argument("--width", type=int, choices=(4, 16), default=4,
                        help="width 16 requires --single-opening and a full head")
    parser.add_argument("--single-opening", action="store_true")
    parser.add_argument("--fused-decoder", action="store_true", help="requires --single-opening")
    parser.add_argument("--fold-gates", action="store_true",
                        help="fold certified quadratic gates into their projection; requires --fused-decoder")
    parser.add_argument("--batch-folded-gates", action="store_true",
                        help="batch folded gates with equal-scale up projections; requires --fold-gates")
    parser.add_argument("--compact-head", action="store_true", help="requires --single-opening")
    parser.add_argument("--compressed-moves", action="store_true", help="requires --single-opening")
    parser.add_argument("--split-selector-levels", type=int, default=0,
                        help="use packed split-byte comparisons on first N levels; requires --single-opening")
    parser.add_argument("--transformed-only", action="store_true",
                        help="skip original WAN arm; still verify against its integer oracle")
    args = parser.parse_args()
    if args.width == 16 and not args.single_opening:
        parser.error("--width 16 requires --single-opening")
    if args.width == 16 and args.compact_head:
        parser.error("--width 16 requires a full head")
    if args.fold_gates and not args.fused_decoder:
        parser.error("--fold-gates requires --fused-decoder")
    if args.batch_folded_gates and not args.fold_gates:
        parser.error("--batch-folded-gates requires --fold-gates")
    if args.split_selector_levels and not args.single_opening:
        parser.error("--split-selector-levels requires --single-opening")
    if (args.fused_decoder or args.compact_head or args.compressed_moves) and not args.single_opening:
        parser.error("--fused-decoder, --compact-head, and --compressed-moves require --single-opening")
    print(json.dumps(asyncio.run(run_shared_vocabulary_cycle_probe(**vars(args))), indent=2))


if __name__ == "__main__":
    main()
