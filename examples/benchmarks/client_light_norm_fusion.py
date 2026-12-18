"""Compare exact RMSNorm lookups at sustained client-light fixture positions."""

import argparse
import asyncio
import json

from pllm.metrics.shared_norm_fusion_probe import run_shared_norm_fusion_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, choices=(16, 32), default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fuse-tail", action="store_true")
    print(json.dumps(asyncio.run(run_shared_norm_fusion_probe(**vars(parser.parse_args()))), indent=2))


if __name__ == "__main__":
    main()
