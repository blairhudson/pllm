"""Measure private radix vocabulary feedback with precomputed public embeddings."""

import argparse
import asyncio
import json

from pllm.metrics.shared_vocabulary_radix_probe import (
    run_shared_vocabulary_radix_probe, vocabulary_radix_admission_refusals,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-threads", type=int, default=0)
    parser.add_argument("--admission-only", action="store_true", help="Probe larger schedules without issuing material.")
    args = parser.parse_args()
    if args.admission_only:
        report = dict(scope="local full-session admission; no issue or execution",
                      refusals=vocabulary_radix_admission_refusals())
    else:
        report = asyncio.run(run_shared_vocabulary_radix_probe(native_threads=args.native_threads))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
