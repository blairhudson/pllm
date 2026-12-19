"""Compare baseline and compressed exact vocabulary moves."""

import asyncio
import json

from pllm.metrics.shared_vocabulary_move_probe import run_shared_vocabulary_move_probe


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_shared_vocabulary_move_probe()), indent=2))
