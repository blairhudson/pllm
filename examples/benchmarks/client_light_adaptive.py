"""Compare adaptive exact-floor budgets on the sustained shared decoder."""

import argparse
import asyncio
import json

from pllm.metrics.shared_adaptive_probe import calibrate_adaptive_cpu, run_shared_adaptive_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, default=16)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=4)
    parser.add_argument("--key-target-kib", type=int, action="append")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    if args.calibrate:
        report = calibrate_adaptive_cpu()
    else:
        targets = {} if args.key_target_kib is None else {"key_targets": tuple(x << 10 for x in args.key_target_kib)}
        report = asyncio.run(run_shared_adaptive_probe(
            decisions=args.decisions, rtt_ms=args.rtt_ms, native_threads=args.native_threads, **targets,
        ))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
