"""Compare threshold and indexed private reciprocal over paced WAN links."""

import argparse
import asyncio
import json

from pllm.metrics.shared_indexed_probe import quote_indexed_32, run_shared_indexed_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, choices=(2, 16, 32), default=16)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=4)
    args = parser.parse_args()
    result = quote_indexed_32() if args.decisions == 32 else asyncio.run(run_shared_indexed_probe(**vars(args)))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
