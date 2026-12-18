"""Measure exact projection-product fusion on generated shared MLPs locally."""

import asyncio
import json

from pllm.metrics.shared_projection_product_probe import run_shared_projection_product_probe


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_shared_projection_product_probe()), indent=2))
