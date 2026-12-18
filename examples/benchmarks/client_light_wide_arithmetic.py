"""Compare exact split-byte and arithmetic 16-bit floors on a shaped link."""

import argparse
import asyncio
import json

from pllm.metrics.shared_wide_arithmetic_probe import run_shared_wide_arithmetic_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--native-threads", type=int, default=0)
    parser.add_argument("--native-arithmetic", action="store_true")
    parser.add_argument("--native-score", action="store_true")
    report = asyncio.run(run_shared_wide_arithmetic_probe(**vars(parser.parse_args())))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
