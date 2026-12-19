"""Compare dense and streamed full-head preparation on the same shaped links."""

import argparse
import asyncio
import json
from dataclasses import replace

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import run_shared_vocabulary_refill_probe
from pllm.runtime.shared_vocabulary_arity import mixed_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_capacity import capacity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--split-levels", type=int, choices=(2, 3), default=3)
    schedule.add_argument("--mixed-interval", action="store_true",
                          help="use five two-exchange splits, mixed arities and native interval execution")
    schedule.add_argument("--fast50-seeded", action="store_true",
                          help="compare dense and seeded frames with streaming on both fast50 arms")
    args = parser.parse_args()
    plan, prompt = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=256, single_opening=True)
    plan = width_vocabulary_plan(replace(fused_vocabulary_plan(plan), precompute_embeddings=True),
                                 batch_folded_gates=True)
    if args.fast50_seeded:
        plan = mixed_arity_vocabulary_plan(
            interval_vocabulary_plan(plan), (2, 2, 4, 16),
            split_selector_levels=4, packed_split_two_exchange=True,
        )
        plan = capacity_vocabulary_plan(
            plan, compact_splits=True, indexed_probability=True, norm_tail_sites=("both", "none"),
        )
    elif args.mixed_interval:
        plan = mixed_arity_vocabulary_plan(
            interval_vocabulary_plan(plan), (2, 2, 2, 4, 8),
            split_selector_levels=5, packed_split_two_exchange=True,
        )
    else:
        plan = replace(plan, vocabulary=replace(plan.vocabulary, split_selector_levels=args.split_levels))
    report = asyncio.run(run_shared_vocabulary_refill_probe(
        plan, prompt, repeats=args.repeats, native_score=args.mixed_interval or args.fast50_seeded,
        compare_seeded=args.fast50_seeded,
    ))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
