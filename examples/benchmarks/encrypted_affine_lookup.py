"""ROSETTA-inspired four-segment reciprocal using an encrypted BFV accumulator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pllm.runtime.bfv_lookup import affine_reciprocals


def benchmark(*, denominators=None):
    """Check the default cell fixture or quantize caller-owned denominators."""
    _, report = evaluate_reciprocals(denominators)
    return report


def evaluate_reciprocals(denominators):
    """Return decrypted BFV results and oracle measurements for the local reference."""
    import _sealapi_cpp as seal

    return affine_reciprocals(seal, denominators)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(benchmark(), indent=2) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(report)
    print(report, end="")


if __name__ == "__main__":
    main()
