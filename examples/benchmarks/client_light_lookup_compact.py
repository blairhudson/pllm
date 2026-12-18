"""Compare local baseline and compact fused-score/indexed-reciprocal preparation."""

import argparse
import json

from pllm.metrics.shared_lookup_compact_probe import run_shared_lookup_compact_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4, choices=range(9))
    args = parser.parse_args()
    print(json.dumps(run_shared_lookup_compact_probe(threads=args.threads), indent=2))


if __name__ == "__main__":
    main()
