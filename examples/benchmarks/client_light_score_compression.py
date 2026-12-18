"""Measure second-layer score key compression and exhaustively verify score parity."""

import argparse
import asyncio
import json

from pllm.metrics.shared_score_compression_probe import run_score_compression_probe
from pllm.runtime.shared_native_score import NativeScoreExecutor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, choices=(32, 48, 64), default=48)
    parser.add_argument("--native-score-threads", type=int, choices=range(9), default=0)
    args = parser.parse_args()
    if args.native_score_threads:
        with NativeScoreExecutor(threads=args.native_score_threads).activate():
            result = asyncio.run(run_score_compression_probe(decisions=args.decisions))
    else:
        result = asyncio.run(run_score_compression_probe(decisions=args.decisions))
    result["native_interval_threads"] = args.native_score_threads
    print(json.dumps(result, indent=2))
