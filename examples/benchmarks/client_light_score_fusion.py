"""Measure exact score fusion locally and check the generated response budgets."""

import argparse
import asyncio
import json

from pllm.metrics.shared_score_fusion_probe import run_score_fusion_probe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, choices=(16, 32), default=32)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_score_fusion_probe(decisions=args.decisions)), indent=2))
