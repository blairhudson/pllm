"""Run a live paper-inspired operator during local Qwen prefill and decode."""

import argparse
from importlib import import_module
import json
from pathlib import Path


METHODS = ("maverick", "rosetta", "nexus", "thor", "cachemir", "bumblebee", "fusefss")


def benchmark(method):
    if method not in METHODS:
        raise ValueError(f"unknown local generation method: {method}")
    return import_module(f"examples.papers.runnable.{method}").experiment()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--output", type=Path, required=True, help="write JSON to a new file")
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    document = json.dumps(benchmark(args.method), indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(document)


if __name__ == "__main__":
    main()
