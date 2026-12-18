"""Measure compact exact RMSNorm on the generated private-feedback width sweep."""

import argparse
import asyncio
import json

from pllm.metrics.shared_norm_scale_probe import run_shared_norm_scale_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtt-ms", type=int, default=30)
    parser.add_argument("--native-threads", type=int, default=4)
    parser.add_argument("--quotes-only", action="store_true")
    print(json.dumps(asyncio.run(run_shared_norm_scale_probe(**vars(parser.parse_args()))), indent=2))


if __name__ == "__main__":
    main()
