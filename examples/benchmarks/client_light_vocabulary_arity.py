"""Quote mixed-arity full-response admission and measure local selector parity."""

import asyncio
import json

from pllm.metrics.shared_vocabulary_arity_probe import run_vocabulary_arity_probe


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_vocabulary_arity_probe()), indent=2))
