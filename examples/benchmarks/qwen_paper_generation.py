"""Run a live paper-inspired operator during local Qwen prefill and decode."""

import argparse
from importlib import import_module

from examples.papers.common import parse_report_arguments
from examples.papers.qwen_generation import write_report


METHODS = ("maverick", "rosetta", "nexus", "thor", "cachemir", "bumblebee", "fusefss")


def benchmark(method):
    if method not in METHODS:
        raise ValueError(f"unknown local generation method: {method}")
    return import_module(f"examples.papers.runnable.{method}").experiment()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    args = parse_report_arguments(parser, argv)
    write_report(benchmark(args.method), args.output)


if __name__ == "__main__":
    main()
