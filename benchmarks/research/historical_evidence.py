"""Load recorded benchmark cases without changing their build or artifact paths."""

import json
from copy import deepcopy
from pathlib import Path

SOURCES = {
    "research-mlp-tiling-qwen25-screen",
    "research-mlp-tiling-qwen25-confirmation",
    "research-mlp-tiling-qwen25-confirmation-b",
    "research-mlp-tiling-qwen25-confirmation-c",
    "research-prepared-study-qwen25",
    "research-prepared-study-qwen25-confirm",
    "research-all-link-placement-sdk-confirmation",
    "epoch-prefix-sdk-qwen25-2026-10-06",
    "research-sota-combinations-qwen25",
}


def source_document(source):
    """Read a known benchmark report."""
    if source not in SOURCES:
        raise KeyError(source)
    root = Path(__file__).resolve().parents[2]
    return json.loads((root / "docs" / "evidence" / f"{source}.json").read_bytes())


def recorded_contract(source, name):
    """Frozen recipe/build/lifecycle metadata; never an assertion of replay success."""
    document = source_document(source)
    if document["schema"] == "pllm.epoch_prefix_sdk_benchmark.v1":
        workload, variant = name.split("/", 1)
        records = [record for record in document["results"]
                   if (record["workload"], record["variant"]) == (workload, variant)]
        if not records or name not in document["experiments"]:
            raise ValueError("unknown historical cell")
        return deepcopy({
            "experiment": document["experiments"][name], "build": document["build"],
            "source_lock_digest": document["source_lock_digest"],
            "measurement_sources": document["frozen_sources"], "scope": document["scope"],
            "workload_commitment": document["workload_commitment"],
            "lifecycle": {"workload": workload, "variant": variant,
                          "concurrent_requests": len(records[0]["client"]["responses"]),
                          "fresh_client_and_providers": True,
                          "response_statuses": [response["status"] for response in records[0]["client"]["responses"]]},
            "requires_original_measurement_driver": True,
        })
    records = [record for record in document["results"]
               if record["execution"]["case"]["name"] == name]
    if not records:
        raise ValueError("unknown historical case")
    spec = records[0]["execution"]["case"]
    if any(record["execution"]["case"] != spec for record in records):
        raise ValueError("historical case changed between replicates")
    return deepcopy({"case": spec, "sampling": document["suite"]["sampling"],
                     "cohort": document["cohort"],
                     "source_lock_digest": records[0]["model"]["source_lock_digest"],
                     "lifecycle": spec["target"]["parameters"]["scenario"],
                     "isolation": records[0]["execution"]["isolation"]})


def case(source, name):
    """Exact BenchmarkCase including historical BuildRef, target and budgets."""
    from pllm.metrics import BenchmarkCase

    return BenchmarkCase.from_spec(recorded_contract(source, name)["case"])


def target(source, name):
    """Target only; use case() to retain the required original BuildRef."""
    return case(source, name).target


def experiment(source, name):
    """Recipe only; recorded_contract() binds original build and driver lifecycle."""
    from pllm import Experiment

    return Experiment.from_spec(recorded_contract(source, name)["experiment"])
