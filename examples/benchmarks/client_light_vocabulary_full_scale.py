"""Quote full-head fused vocabulary feedback at widths four and sixteen."""

import json

from pllm.metrics.shared_vocabulary_full_scale_probe import run_shared_vocabulary_full_scale


if __name__ == "__main__":
    print(json.dumps(run_shared_vocabulary_full_scale(), indent=2))
