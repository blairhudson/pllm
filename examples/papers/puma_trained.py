"""Bounded trained-response CANDIDATE, not accepted execution or 64+8 capacity.

Proposed first functionality cohort: one ``hello`` request through the genuine
source ChatML renderer, admitted only if its actual input is <=32 tokens, plus
two output tokens. No measured token count, source-template override, or legacy
four-token assumption is implied. Full head, actual norm, and attention stay
unchanged; ordinary source, geometry, numeric, and resource admission still apply.

Construction loads no checkpoint. Actual execution needs user confirmation and
the existing norm2048, backing/original-root, and fresh exact native-slot rules.
Model/budget overrides are unqualified configurations, not trained candidates.
"""

from dataclasses import replace
from math import prod
from pathlib import Path

from pllm import ConfigurationError, Deployment, ExecutionBudget, Experiment, Model, Pipeline
from pllm.kernels import Cpu
from pllm.metrics import (
    BenchmarkCase,
    BenchmarkResourcePolicy,
    BenchmarkSuite,
    BenchmarkTarget,
    Sampling,
    Scenario,
)
from pllm.protocols import PumaThreePartyDecoder
from pllm.roles import ThreePartyReplicatedRoles
from pllm.sources import ModelSource
from pllm.state import ReplicatedPrivatePrefix

from examples.papers.common import MODEL


BUDGET = ExecutionBudget(requests=1, max_input_tokens=32, max_new_tokens=2)


def experiment(model=MODEL, budget=BUDGET):
    """Compose existing policy; generic component overrides are unqualified.

    Use the component map and generic parameter paths, not typed properties.
    Overrides retain admission requirements, not qualification.
    """
    if not isinstance(model, ModelSource):
        raise ConfigurationError("model must satisfy the ModelSource contract")
    normalized_model = model if isinstance(model, Model) else Model.from_spec(model.to_spec())
    return Experiment(
        "puma-trained-candidate" if model == MODEL and budget == BUDGET else "puma-override",
        Pipeline(
            model=normalized_model,
            profile="research.puma_three_party_cpu",
            components={
                "linear": PumaThreePartyDecoder(
                    weights="public", range_policy="checked", storage="compact"
                ),
                "topology": ThreePartyReplicatedRoles(),
                "state": ReplicatedPrivatePrefix(),
                "kernels": Cpu(),
            },
        ),
        Deployment.local(root=".pllm/papers/puma-trained"),
        budget,
    )


def benchmark():
    """Declare one bounded native response trial without resolving its source."""
    return BenchmarkSuite(
        cases=(
            BenchmarkCase(
                "puma-trained",
                BenchmarkTarget.response(
                    experiment(), scenario=Scenario.cold(max_output_tokens=2), backend="native"
                ),
            ),
        ),
        sampling=Sampling(
            processes=1,
            repetitions=1,
            warmups=0,
            timeout_seconds=300,
            # Topology reservation is separate from sampled aggregate RSS.
            memory_bytes=8 << 30,
            resource_policy=BenchmarkResourcePolicy(
                # Provisional floors exercised by the synthetic 4+2 probe;
                # not a measured memory requirement for trained Qwen.
                launch_available_bytes=12 << 30,
                ongoing_available_bytes=8 << 30,
                aggregate_rss_bytes=8 << 30,
                allowed_swap_growth_bytes=0,
                interval_seconds=0.1,
                # Darwin-only observation identity; unsupported platforms fail closed.
                availability_identity=(
                    "pllm.darwin.HOST_VM_INFO64.rev1.free_count+inactive_count.v1"
                ),
            ),
        ),
        name="puma-trained",
    )


def _price_smollm2(snapshot_path):
    from pllm.runtime.benchmark_memory import benchmark_memory

    model = Model.hf(
        str(Path(snapshot_path).resolve()), model_id="HuggingFaceTB/SmolLM2-135M-Instruct",
        revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
        expected_checkpoint_digest="f6d35d210e8bfdd899ca0c6ad2bd75aedfab96cd41a3c79d4800833d863779cf",
        local_files_only=True,
    )
    candidate = experiment(model=model)
    sampling = benchmark().sampling
    topology = benchmark_memory(candidate, backend="native", memory_budget_bytes=sampling.memory_bytes)
    policy = replace(sampling.resource_policy,
                     launch_available_bytes=topology["candidates"]["native"]["required_host_bytes"],
                     ongoing_available_bytes=topology["runtime_floor_bytes"])
    recipe = {
        "target": BenchmarkTarget.response(
            candidate, backend="native", scenario=Scenario.cold(max_output_tokens=2),
            local_dispatch=True, expected_input_tokens=32, expected_output_tokens=2,
        ),
        "sampling": replace(sampling, resource_policy=policy),
        "inputs": {"prompt": "hello"},
    }
    return recipe, topology


def smollm2_recipe(snapshot_path):
    """Price the pinned 32+2 request and bind its launch floor to the benchmark."""
    from pllm.runtime.benchmark_memory import require_admission

    recipe, topology = _price_smollm2(snapshot_path)
    require_admission(topology)
    return recipe


def smollm2_resource_screen(snapshot_path):
    """Price the pinned request and check one launch observation; start no workers."""
    from pllm.runtime.benchmark_memory import BenchmarkMemoryError, ResourcePolicyReadings
    from pllm.runtime.host_swap import host_snapshot

    recipe, topology = _price_smollm2(snapshot_path)
    parameters = recipe["target"].to_spec()["parameters"]
    candidate = Experiment.from_spec(parameters["model"]["experiment"])
    sampling = recipe["sampling"]
    estimate = topology["estimate"]
    components = estimate["components"]
    native = topology["candidates"]["native"]
    policy = sampling.resource_policy
    sample = host_snapshot()
    blockers = list(native["reasons"])
    try:
        ResourcePolicyReadings(policy).observe(sample, launch=True)
    except BenchmarkMemoryError as error:
        blockers.append(str(error))
    return {
        "model_id": candidate.pipeline.model.model_id,
        "revision": candidate.pipeline.model.revision,
        "checkpoint_digest": candidate.pipeline.model.expected_checkpoint_digest,
        "input_capacity": estimate["max_input_tokens"],
        "output_capacity": estimate["max_output_tokens"],
        "checkpoint_file_bytes": components["checkpoint_bytes"],
        "publisher_snapshot_disk_bytes": components["client_publisher_snapshot_disk_bytes"],
        "snapshot_disk_bytes_per_worker": components["per_engine_compiled_disk_bytes"],
        "required_home_volume_bytes": native["required_disk_bytes"],
        "free_home_volume_bytes": topology["host"]["disk_free"],
        "client_estimate_bytes": estimate["client_peak_bytes"],
        "worker_estimate_bytes": estimate["provider_peak_bytes"],
        "total_before_margin_bytes": native["expected_peak_bytes"],
        "margin_percent": estimate["allocation_slack_percent"],
        "total_with_margin_bytes": native["required_host_bytes"],
        "topology_admission_budget_bytes": topology["host"]["admission_budget_bytes"],
        "topology_admitted": native["admitted"],
        "policy": policy.to_spec(),
        "launch_available_bytes": sample["available_estimate_bytes"],
        "launch_shortfall_bytes": max(0, policy.launch_available_bytes
                                     - sample["available_estimate_bytes"]),
        "launch_pressure": sample["pressure"],
        "blockers": blockers,
        "scope": "Source-bound estimate with fixed execution allowances. Disk includes "
                 "file-backed snapshots and reserve. One host sample cannot qualify "
                 "ongoing headroom, swap growth, peak RSS or decoder execution.",
    }


def exact_token_recipe(snapshot_path):
    """Declare an opt-in four-token + two-output candidate; never execute it.

    After explicit user confirmation, invoke the ordinary installed SDK with::

        from pllm.metrics import benchmark_target
        benchmark_target(**exact_token_recipe("/absolute/local/snapshot"))

    Returns target/sampling/inputs keyword arguments, not a global benchmark.
    Budget and scenario limits are ceilings; the target separately requires
    authoritative observed completed counts of exactly four input and two output
    tokens.
    The locator is checked only for absolute local syntax: no files are opened,
    no live snapshot identity is endorsed, and no runtime is resolved here. The
    independent seven-file checkpoint pin for MODEL.revision is checked against
    live inventory by replicated source admission before source acquisition.
    This is pre-import identity, not authenticated later-frame custody. Runtime
    source-lock validation and existing norm2048, backing/original-root, fresh
    exact native-slot, numeric and resource admission remain authoritative.
    Full head, actual norm and attention are unchanged; this is not acceptance
    evidence or 64+8 capacity. The original 32+2 ChatML recipe stays the default.
    """
    if not isinstance(snapshot_path, (str, Path)):
        raise ConfigurationError("snapshot_path must be an absolute local snapshot locator")
    locator = str(snapshot_path)
    if not Path(locator).is_absolute() or locator.startswith("//"):
        raise ConfigurationError("snapshot_path must be an absolute local snapshot locator")
    model = Model.hf(
        locator,
        model_id=MODEL.model_id or MODEL.source,
        revision=MODEL.revision,
        expected_checkpoint_digest="f69322057253c4fb853c10e73da5d84111262e0fb1edba33933b9e5b8caf59fd",
        local_files_only=MODEL.local_files_only,
    )
    candidate = experiment(
        model=model,
        budget=ExecutionBudget(requests=1, max_input_tokens=4, max_new_tokens=2),
    ).with_params(name="puma-trained-exact-token-candidate")
    return {
        "target": BenchmarkTarget.response(
            candidate,
            scenario=Scenario.cold(max_output_tokens=2),
            backend="native",
            local_dispatch=True,
            expected_input_tokens=4,
            expected_output_tokens=2,
        ),
        "sampling": benchmark().sampling,
        "inputs": {"prompt": {"kind": "token_ids", "ids": [1, 2, 3, 4]}},
    }


def exact_token_benchmark(snapshot_path):
    r"""Declare the exact-token case for the CLI without including client inputs.

    In a trusted local Python file, e.g. ``/absolute/private/puma_factory.py``,
    define a zero-argument factory pointing to the pinned absolute snapshot::

        from examples.papers.puma_trained import exact_token_benchmark

        def benchmark():
            return exact_token_benchmark("/absolute/local/snapshot")

    Put exactly ``{"kind":"token_ids","ids":[1,2,3,4]}`` in a separate private
    JSON file. Neither a bare array nor the SDK's enclosing ``inputs`` mapping
    is accepted. The wheel packages ``pllm``, not ``examples``; put the trusted
    checkout root on ``PYTHONPATH`` so the factory can import ``examples``::

        PYTHONPATH=/absolute/path/to/pllm-checkout pllm benchmark run \
            --experiment /absolute/private/puma_factory.py:benchmark \
            --factory --trust-python --prompt-ids-file /absolute/private/prompt-ids.json \
            --dry-run

    ``--trust-python`` permits loading trusted local code, not trained execution.
    A dry run is not trained-response proof or authorization to run. Actual
    execution still requires explicit user confirmation and all existing guards.
    The 32+2 ChatML ``benchmark()`` remains the default.
    """
    recipe = exact_token_recipe(snapshot_path)
    name = "puma-trained-exact-token"
    return BenchmarkSuite(
        cases=(BenchmarkCase(name, recipe["target"]),),
        sampling=recipe["sampling"],
        name=name,
    )


def qwen_source_cost_screen():
    """Price the pinned 4+2 source stages from the checked-in public config."""
    import json

    from pllm import _native
    from pllm.runtime.replicated_source import _encode_config

    fixture = Path(__file__).resolve().parents[2] / "tests/fixtures/qwen25_0_5b_config.json"
    config = json.loads(fixture.read_bytes())
    recipe = exact_token_recipe("/synthetic/offline/qwen-4plus2/snapshot")
    candidate = Experiment.from_spec(recipe["target"].to_spec()["parameters"]["model"]["experiment"])
    contract = json.loads(_native.replicated_source_contract(
        candidate.canonical_bytes(), _encode_config(config), 4, 2, "1" * 64, "2" * 64,
    ))
    shapes = contract["source_shapes"]
    lanes = [prod(shape) for shape in shapes.values()]
    words = sum(lanes)
    frames = sum((n + 4095) // 4096 for n in lanes)
    raw_bytes = contract["source_float32_bytes"]
    if raw_bytes != words * 4 or (len(shapes), words, frames) != (290, 494_032_768, 120_717):
        raise ValueError("pinned Qwen source geometry changed")

    # The native pinned_qwen_metadata_inventory_and_legacy_negative_screen
    # regression independently checks this operation census against the 4+2 plan.
    operations = 28 * config["num_hidden_layers"] + 6
    count_work = 256 * (operations + 1) ** 2
    width_work = 256 * (contract["vocabulary"] + 1) ** 2
    visits = count_work + width_work
    encoded_bytes = words * 8
    # Shape-derived bytes, assuming all checkpoint tensors are BF16; this does
    # not inspect shard headers, index, digest, or physical I/O.
    bf16_bytes = words * 2
    return {
        "model_id": candidate.pipeline.model.model_id,
        "revision": candidate.pipeline.model.revision,
        "input_capacity": 4,
        "output_capacity": 2,
        "tensor_count": len(shapes),
        "source_words": words,
        "source_frames": frames,
        "sdk_source_io": {
            "shard_index_header_passes_through_publisher": 2,
            "checkpoint_hash_passes_at_admission": 2,
            "additional_hash_passes_per_completed_import": 2,
            "bf16_tensor_bytes_per_pass": bf16_bytes,
            "bf16_tensor_bytes_read_by_four_hash_passes": 4 * bf16_bytes,
            "bf16_tensor_bytes_read_by_publisher_frames": bf16_bytes,
        },
        "legacy_native_work": {
            "constructor_count_term": count_work,
            "constructor_width_term": width_work,
            "constructor_before_reverse_work": visits,
            "first_full_frame_debit_operand": visits * (4096 * 4 + 1),
            "seal_replay_debit_operand_before_u64_check": visits * (words + 4 + 1),
        },
        "native_snapshot_payload_bytes": {
            "publisher_raw_f32": raw_bytes,
            "publisher_encoded_q18": encoded_bytes,
            "reserved_importer_q18": encoded_bytes,
            "total_disk_reservation": raw_bytes + 2 * encoded_bytes,
        },
        "scope": (
            "Metadata only; synthetic commitment placeholders, no source resolution, "
            "checkpoint reads, admission, execution, measured I/O, or RSS. Native "
            "debit operands are conditional on reaching the corresponding phases."
        ),
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Screen compact PUMA source costs.")
    screens = parser.add_mutually_exclusive_group(required=True)
    screens.add_argument("--estimate-smollm2", type=Path, metavar="SNAPSHOT")
    screens.add_argument("--qwen-source-cost", action="store_true")
    args = parser.parse_args()
    screen = (qwen_source_cost_screen() if args.qwen_source_cost
              else smollm2_resource_screen(args.estimate_smollm2))
    print(json.dumps(screen, indent=2))
