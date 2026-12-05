"""Run a paper-inspired Qwen generation experiment."""

import argparse
from importlib import import_module
from pathlib import Path


METHODS = ("maverick", "rosetta", "nexus", "thor", "cachemir", "bumblebee", "fusefss")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--output", type=Path, required=True, help="write JSON to a new file")
    args = parser.parse_args(argv)
    return import_module(f"examples.papers.runnable.{args.method}").main(
        ["--output", str(args.output)],
    )


if __name__ == "__main__":
    raise SystemExit(main())
