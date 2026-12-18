"""Compare separate and rewritten exact shared multiplication/rescale locally."""

import asyncio
import json

from pllm.metrics.shared_fusion_probe import run_shared_fusion_probe


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_shared_fusion_probe()), indent=2, allow_nan=False))
