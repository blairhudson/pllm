"""Offline certificate and round projections for causal integer reciprocal convergence."""

import json

from pllm.metrics.shared_convergence_probe import run_shared_convergence_probe


if __name__ == "__main__":
    print(json.dumps(run_shared_convergence_probe(), indent=2))
