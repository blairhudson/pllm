"""Local seeded offline Beaver product preprocessing benchmark."""

import argparse
import json

from pllm.metrics.seeded_product import benchmark_seeded_products


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 16, 256, 4096])
    parser.add_argument("--ring-bits", type=int, nargs="+", default=[50, 64])
    parser.add_argument("--samples", type=int, default=11)
    args = parser.parse_args()
    results = [
        benchmark_seeded_products(lanes, ring_bits=bits, samples=args.samples)
        for bits in args.ring_bits
        for lanes in args.batch_sizes
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
