"""Quote shared graph sizes and run selected shaped WAN profiles."""

import argparse
import asyncio
import json

from pllm.metrics.shared_graph_scale_probe import run_shared_graph_scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", dest="binary_profiles", type=int, nargs=2, action="append",
                        default=[], metavar=("WIDTH", "DECISIONS"))
    parser.add_argument("--vocabulary", dest="vocabulary_profiles", type=int, nargs=2, action="append",
                        default=[], metavar=("WIDTH", "DECISIONS"))
    parser.add_argument("--native-threads", type=int, default=4)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--integrated", dest="include_integrated", action="store_true")
    parser.add_argument("--no-sweep", dest="include_sweep", action="store_false")
    parser.add_argument("--no-public-precompute", dest="include_public_precompute", action="store_false")
    args = vars(parser.parse_args())
    print(json.dumps(asyncio.run(run_shared_graph_scale(**args)), separators=(",", ":")))


if __name__ == "__main__":
    main()
