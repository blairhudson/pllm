"""Measure isolated 512- and 1024-candidate exact private selection."""

import asyncio
import json

from pllm.metrics.shared_vocabulary_scale_probe import run_shared_vocabulary_scale_probe


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_shared_vocabulary_scale_probe()), indent=2))
