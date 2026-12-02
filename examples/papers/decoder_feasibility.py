"""Screen GKM and public-weight PUMA geometry on one local HF config, without loading weights."""

import argparse
import json
from pathlib import Path

from pllm import ExecutionBudget, Model
from pllm.runtime.benchmark_memory import BenchmarkMemoryError, estimate_memory

from examples.papers import gkm, puma_trained


def screen(snapshot: Path, model_id: str, revision: str) -> dict:
    model = Model.hf(
        str(snapshot.resolve()), model_id=model_id, revision=revision, local_files_only=True
    )
    config = json.loads((snapshot / "config.json").read_bytes())
    rows = []
    methods = (("gkm", gkm.benchmark_experiment), ("puma-public", puma_trained.experiment))
    for inputs in (4, 32):
        budget = ExecutionBudget(requests=1, max_input_tokens=inputs, max_new_tokens=2)
        for method, factory in methods:
            experiment = factory(model=model, budget=budget)
            row = dict(method=method, input_capacity=inputs, output_capacity=2)
            try:
                estimate = estimate_memory(
                    config, experiment.pipeline, max_input_tokens=inputs, max_output_tokens=2
                )
            except BenchmarkMemoryError as error:
                row.update(status="refused", reason=str(error.__cause__ or error))
            else:
                row.update(
                    status="estimated",
                    host_estimate_bytes=estimate["native_total_peak_bytes"],
                    limitations=estimate["limitations"],
                )
            rows.append(row)
    return {
        "model_id": model_id,
        "declared_revision": revision,
        "rows": rows,
        "scope": (
            "Config-only; excludes checkpoint identity, numeric and whole-program admission, "
            "independent oracle, actual host headroom and execution."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print(json.dumps(screen(args.snapshot, args.model_id, args.revision), indent=2))
