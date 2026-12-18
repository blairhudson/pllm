"""Measure compact offline preparation on generated shared layer and feedback schedules."""

import argparse
import json

from pllm.metrics.shared_compact_prep_probe import run_shared_compact_prep_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run_shared_compact_prep_probe(repeats=args.repeats), indent=2))


if __name__ == "__main__":
    main()
