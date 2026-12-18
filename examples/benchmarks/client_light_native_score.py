"""Measure native exact score interval issuance and evaluation locally."""

import argparse
import json

from pllm.metrics.shared_native_score_probe import run_shared_native_score_local


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, choices=(16, 32), default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    print(json.dumps(run_shared_native_score_local(
        decisions=args.decisions, threads=args.threads, repeats=args.repeats,
    ), indent=2))


if __name__ == "__main__":
    main()
