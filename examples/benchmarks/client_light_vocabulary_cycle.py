"""Measure replenished private radix vocabulary feedback."""

import argparse
import asyncio
import json

from pllm.metrics.shared_vocabulary_cycle_probe import run_shared_vocabulary_cycle_probe
from pllm.runtime.shared_vocabulary_arity_schedule import VocabularyArityLayout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--decisions", type=int, default=3)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=0)
    parser.add_argument("--native-score", action="store_true",
                        help="use native interval issuance and evaluation; requires --native-threads > 0")
    parser.add_argument("--candidates", type=int, default=256)
    parser.add_argument("--width", type=int, choices=(4, 16), default=4,
                        help="width 16 requires --single-opening and a full head")
    parser.add_argument("--single-opening", action="store_true")
    parser.add_argument("--fused-decoder", action="store_true", help="requires --single-opening")
    parser.add_argument("--interval-decoder", action="store_true",
                        help="fuse score floors and use interval reciprocals; requires --fused-decoder")
    parser.add_argument("--fold-gates", action="store_true",
                        help="fold certified quadratic gates into their projection; requires --fused-decoder")
    parser.add_argument("--batch-folded-gates", action="store_true",
                        help="batch folded gates with equal-scale up projections; requires --fold-gates")
    parser.add_argument("--compact-head", action="store_true", help="requires --single-opening")
    parser.add_argument("--compressed-moves", action="store_true", help="requires --single-opening")
    parser.add_argument("--parallel-winner-moves", action="store_true",
                        help="use parallel tournament groups for final five levels; requires --single-opening")
    parser.add_argument("--selector-arities", type=int, nargs="+", choices=(2, 4, 8, 16, 32),
                        help="ordered tournament group sizes covering all candidates; requires --single-opening")
    parser.add_argument("--split-level-indices", type=int, nargs="+",
                        help="zero-based split levels instead of a prefix; requires --selector-arities")
    parser.add_argument("--selector-layout", action="append", nargs=3, metavar=("COUNT", "ARITIES", "SPLITS"),
                        help="override successive decisions, e.g. 4 4,4,16 0,1,2; repeat for additional runs")
    parser.add_argument("--indexed-ranks", action="store_true",
                        help="look up exact group winners by loss count; requires --selector-arities")
    parser.add_argument("--affine-moves", action="store_true",
                        help="recover omitted winner weights from group totals; requires --selector-arities")
    parser.add_argument("--split-selector-levels", type=int, default=0,
                        help="use packed split-byte comparisons on first N levels; requires --single-opening")
    parser.add_argument("--boolean-selector-levels", type=int, default=0,
                        help="replace first N binary split levels with Boolean carry comparisons")
    parser.add_argument("--packed-split-two-exchange", action="store_true",
                        help="use two exchanges per split comparison; requires --split-selector-levels > 0")
    parser.add_argument("--dense-split-tables", action="store_true",
                        help="use three-limb Boolean tables; requires --packed-split-two-exchange")
    parser.add_argument("--dense-short-tables", action="store_true",
                        help="use dense Boolean shares for eligible short floors; requires --single-opening")
    parser.add_argument("--compact-splits", action="store_true",
                        help="certify 14-bit differences for the packed selector prefix")
    parser.add_argument("--packed-values", action="store_true",
                        help="use packed 16-bit attention value floors; requires --interval-decoder")
    parser.add_argument("--indexed-probability", action="store_true",
                        help="index exact serial probability vectors; requires --interval-decoder")
    parser.add_argument("--boolean-layers", type=int, nargs="+", default=(),
                        help="zero-based layers using Boolean score selectors; requires --indexed-probability")
    parser.add_argument("--paired-scores", action="store_true",
                        help="use paired score selectors in --boolean-layers")
    parser.add_argument("--carry-scores", action="store_true",
                        help="use carry score selectors in --boolean-layers instead of paired scores")
    parser.add_argument("--seeded-carry-scores", action="store_true",
                        help="use seeded carry material for --boolean-layers")
    parser.add_argument("--contracted-products", action="store_true",
                        help="use matrix triples for attention products")
    parser.add_argument("--packed-indexed-keys", action="store_true",
                        help="compress eligible decoder lookup tables")
    parser.add_argument("--boolean-short-floors", action="store_true",
                        help="use exact Boolean carries for short decoder shifts")
    parser.add_argument("--boolean-norm-weight-site", action="append", nargs=2, metavar=("LAYER", "SITE"),
                        help="include pre or post RMSNorm weights in --boolean-short-floors; repeat for more sites")
    parser.add_argument("--norm-tail-sites", nargs="+", choices=("pre", "post", "both", "none"),
                        help="joint RMSNorm tail sites per layer; requires --fused-decoder")
    parser.add_argument("--ranked-norm-tails", action="store_true",
                        help="rank exact RMSNorm corrections at every norm; requires --fused-decoder")
    parser.add_argument("--staircase-norm-tails", action="store_true",
                        help="use two-exchange RMSNorm at every norm; requires --fused-decoder")
    parser.add_argument("--norm-layers", type=int, nargs="+",
                        help="limit ranked or staircase RMSNorm tails to these zero-based decoder layers")
    parser.add_argument("--folded-product", action="store_true",
                        help="use a joint product lookup for eligible folded gates with ranked or staircase tails")
    parser.add_argument("--carry-mlp", action="store_true",
                        help="use exact carry circuits for eligible batched folded gates")
    parser.add_argument("--step-exchange-target", type=int,
                        help="minimize transformed keys under an exchange limit for every decision")
    parser.add_argument("--stream-refill", action="store_true",
                        help="pipeline offline delivery in the transformed arm; requires --single-opening")
    parser.add_argument("--seeded-refill", action="store_true",
                        help="use seeded shares in streamed dealer frames; requires --stream-refill")
    parser.add_argument("--transformed-only", action="store_true",
                        help="skip original WAN arm; still verify against its integer oracle")
    args = parser.parse_args()
    sites = vars(args).pop("boolean_norm_weight_site")
    if sites:
        try:
            args.boolean_norm_weight_sites = tuple((int(layer), site) for layer, site in sites)
        except ValueError:
            parser.error("--boolean-norm-weight-site requires an integer layer and pre or post")
    runs = vars(args).pop("selector_layout")
    if runs:
        layouts = []
        for count, arities, splits in runs:
            try:
                count = int(count)
                layout = VocabularyArityLayout(tuple(map(int, arities.split(","))), tuple(map(int, splits.split(","))))
            except ValueError:
                parser.error("--selector-layout requires a count and two comma-separated integer lists")
            if not 1 <= count <= min(64, args.decisions) - len(layouts):
                parser.error("--selector-layout counts must be positive and fit the response")
            layouts.extend([layout] * count)
        if args.decisions > 64:
            parser.error("--selector-layout supports at most 64 decisions")
        args.selector_layouts = tuple(layouts) + (None,) * (args.decisions - len(layouts))
    if args.native_score and args.native_threads <= 0:
        parser.error("--native-score requires --native-threads > 0")
    if args.width == 16 and not args.single_opening:
        parser.error("--width 16 requires --single-opening")
    if args.width == 16 and args.compact_head:
        parser.error("--width 16 requires a full head")
    if args.fold_gates and not args.fused_decoder:
        parser.error("--fold-gates requires --fused-decoder")
    if args.interval_decoder and not args.fused_decoder:
        parser.error("--interval-decoder requires --fused-decoder")
    if args.selector_arities and (not args.single_opening or args.compressed_moves or args.parallel_winner_moves):
        parser.error("--selector-arities requires --single-opening and ordinary record moves")
    if args.batch_folded_gates and not args.fold_gates:
        parser.error("--batch-folded-gates requires --fold-gates")
    if args.split_selector_levels and not args.single_opening:
        parser.error("--split-selector-levels requires --single-opening")
    if args.packed_split_two_exchange and args.split_selector_levels <= 0:
        parser.error("--packed-split-two-exchange requires --split-selector-levels > 0")
    if args.stream_refill and not args.single_opening:
        parser.error("--stream-refill requires --single-opening")
    if args.parallel_winner_moves and (not args.single_opening or args.compressed_moves):
        parser.error("--parallel-winner-moves requires --single-opening and excludes --compressed-moves")
    if (args.fused_decoder or args.compact_head or args.compressed_moves) and not args.single_opening:
        parser.error("--fused-decoder, --compact-head, and --compressed-moves require --single-opening")
    print(json.dumps(asyncio.run(run_shared_vocabulary_cycle_probe(**vars(args))), indent=2))


if __name__ == "__main__":
    main()
