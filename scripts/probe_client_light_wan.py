"""Price and replay hypothetical provider barriers. Public payloads only."""
import argparse
import json
from pathlib import Path

from pllm.metrics import WanExchangeProbe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3, help="0 for estimates only")
    parser.add_argument("--rtt-ms", type=int, default=30)
    args = parser.parse_args()
    # 896 eight-byte words per row/direction: illustrative dense-state boundary.
    # Last case tests the roadmap's 200 KB per direction in ten exchanges.
    cases = [
        ("dense-single", 24, 1, 896 * 8, 1, "shard"),
        ("dense-four-rows", 24, 4, 896 * 8, 1, "shard"),
        ("dense-islands", 6, 4, 896 * 8, 1, "shard"),
        ("dense-islands-sharded", 6, 4, 896 * 8, 4, "shard"),
        ("dense-islands-replicated", 6, 4, 896 * 8, 4, "replicate"),
        ("stretch", 10, 5, 4000, 1, "shard"),
    ]
    results = {}
    for name, barriers, rows, size, workers, distribution in cases:
        for mode in ("dependent", "duplex"):
            probe = WanExchangeProbe(barriers, rows, size, workers=workers,
                                     distribution=distribution, mode=mode, rtt_ms=args.rtt_ms)
            results[f"{name}/{mode}"] = probe.run(commits=rows, repetitions=args.repetitions)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
