"""Measure replenished shared binary feedback with shaped dealer and peer delivery."""

import argparse
import asyncio
import json

from pllm.metrics.shared_cycle_probe import CYCLE_METHODS, SCORE_FUSION_ENCODINGS, run_shared_cycle_probe
from pllm.runtime.shared_mlp import PROJECTION_FUSIONS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--decisions", type=int, default=2)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=4)
    parser.add_argument("--native-arithmetic", action="store_true")
    parser.add_argument("--native-score", action="store_true")
    parser.add_argument("--compact-lookups", action="store_true")
    parser.add_argument("--fuse-norm-tail", action="store_true")
    parser.add_argument("--precompute-embeddings", action="store_true")
    parser.add_argument("--aggregate-equal-scores", action="store_true")
    parser.add_argument("--prune-certified-qk", action="store_true")
    parser.add_argument("--compact-qkv", action="store_true")
    parser.add_argument("--precompute-layer", action="store_true")
    parser.add_argument("--indexed-probability", action="store_true")
    parser.add_argument("--score-encoding", choices=SCORE_FUSION_ENCODINGS, default="interval")
    parser.add_argument("--norm-lookup", choices=(
        "inverse_dense", "inverse_interval", "inverse_mean_interval", "square_inverse_interval",
    ))
    parser.add_argument("--gate-fusion", choices=("dense", "interval", *PROJECTION_FUSIONS))
    parser.add_argument("--method", action="append", choices=CYCLE_METHODS)
    parser.add_argument("--reuse-attention", action="store_true")
    options = vars(parser.parse_args())
    methods = options.pop("method")
    if methods:
        options["methods"] = tuple(methods)
    print(json.dumps(asyncio.run(run_shared_cycle_probe(**options)), indent=2))


if __name__ == "__main__":
    main()
