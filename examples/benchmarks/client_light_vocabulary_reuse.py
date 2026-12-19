"""Audit history-independent reuse for private vocabulary feedback."""

import argparse
import json

from pllm.metrics.shared_vocabulary_reuse_probe import run_shared_vocabulary_reuse_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, choices=(256, 512, 1024), default=(256, 512, 1024))
    args = parser.parse_args()
    print(json.dumps(run_shared_vocabulary_reuse_probe(counts=tuple(args.counts)), indent=2))


if __name__ == "__main__":
    main()
