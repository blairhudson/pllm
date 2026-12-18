"""Quote or measure matched generated width profiles through the shared SDK cycle."""

import argparse
import asyncio
import json

from pllm.metrics.shared_width_probe import run_shared_width_probe


def _profile(value):
    try:
        width, decisions = value.split("x")
        return int(width), int(decisions)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected WIDTHxDECISIONS") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=_profile, action="append", default=[])
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--native-arithmetic", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_shared_width_probe(
        profiles=tuple(args.profile), cycles=args.cycles, rtt_ms=args.rtt_ms,
        native_threads=args.threads, native_arithmetic=args.native_arithmetic,
    )), indent=2))
