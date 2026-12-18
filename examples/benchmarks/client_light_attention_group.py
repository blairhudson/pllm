"""Measure exact grouped attention on matched sustained binary-feedback geometry."""

import argparse
import asyncio
import json

from pllm.metrics.shared_attention_group_probe import run_shared_attention_group_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4, choices=range(9))
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_shared_attention_group_probe(threads=args.threads)), indent=2))


if __name__ == "__main__":
    main()
