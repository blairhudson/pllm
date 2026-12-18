"""Measure local native Boolean point-key prep at generated decode widths."""

import argparse
import json

from pllm.metrics.shared_native_prep_probe import run_shared_native_prep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    # One generated decode row, grouped by its FSS comparison widths.
    layout = ((2, 4), (4, 20), (5, 4), (8, 96), (9, 2), (10, 8))
    print(json.dumps(run_shared_native_prep(layout, repeats=args.repeats, threads=args.threads),
                     indent=2))


if __name__ == "__main__":
    main()
