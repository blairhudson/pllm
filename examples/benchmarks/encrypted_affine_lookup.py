"""ROSETTA-inspired four-segment reciprocal using an encrypted BFV accumulator."""
from __future__ import annotations

import argparse
from fractions import Fraction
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


def benchmark_encrypted_denominator():
    """Check strict tie-breaking across cell and segment boundaries."""
    import _sealapi_cpp as seal

    # Include the first cell boundary and the midpoints bracketing each dyadic
    # segment transition. Three observations per midpoint test the exact tie.
    midpoints = [Fraction(33, 32)]
    for segment in (2, 4, 8):
        midpoints.extend((Fraction(63 * segment, 64), Fraction(33 * segment, 32)))
    delta = Fraction(1, 4096)
    denominators = [Fraction(1), Fraction(16) - delta]
    denominators.extend(x + step for x in midpoints for step in (-delta, 0, delta))
    _, report = affine_reciprocals(seal, denominators, encrypted_selection=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--encrypted-denominator", action="store_true")
    args = parser.parse_args()
    result = benchmark_encrypted_denominator() if args.encrypted_denominator else benchmark()
    report = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(report)
    print(report, end="")


if __name__ == "__main__":
    main()
