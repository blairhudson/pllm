"""Measure local FSS point-key expansion at generated-layer decode widths."""

import argparse
import json

from pllm.metrics.shared_dpf_expansion import run_shared_dpf_expansion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    # One generated decode row, grouped by FSS comparison width.
    workloads = ((2, 4), (4, 20), (5, 4), (8, 96), (9, 2), (10, 8))
    print(json.dumps(run_shared_dpf_expansion(workloads, repeats=args.repeats), indent=2))


if __name__ == "__main__":
    main()
