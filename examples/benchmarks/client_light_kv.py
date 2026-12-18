"""Measure generated private resident KV against private prefix replay locally."""

import argparse
import asyncio
import json
from pathlib import Path

from pllm.metrics.shared_kv_probe import run_shared_kv_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", type=int, default=4)
    parser.add_argument("--decode", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = asyncio.run(run_shared_kv_probe(prefill=args.prefill, decode=args.decode))
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
