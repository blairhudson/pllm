"""Compare sustained exact feedback with and without public embedding precomputation."""

import argparse
import asyncio
import json

from pllm.metrics.shared_embedding_precompute_probe import run_shared_embedding_precompute_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--decisions", type=int, default=6)
    parser.add_argument("--native-threads", type=int, default=4)
    print(json.dumps(asyncio.run(run_shared_embedding_precompute_probe(**vars(parser.parse_args()))), indent=2))


if __name__ == "__main__":
    main()
