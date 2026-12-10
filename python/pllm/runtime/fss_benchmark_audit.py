"""Private exact-selection checks for the controlled FuseFSS continuation."""
from contextvars import ContextVar
from pathlib import Path

from .client import ProtocolError


active_exact_check = ContextVar("fss_exact_benchmark_check", default=None)
ORACLE_RSS_BYTES = 256 << 20
TAPE_RECORDS = (10_986_674, 10_986_674)
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SNAPSHOT_PINS = {
    "checkpoint": "f69322057253c4fb853c10e73da5d84111262e0fb1edba33933b9e5b8caf59fd",
    "source_lock": "383f5ed6947ba56ceed6083a9503d6302f09559e1e57ee614409900b36084c29",
    "config": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "tokenizer": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
}


def pinned_snapshot():
    from huggingface_hub.constants import HF_HUB_CACHE

    path = Path(HF_HUB_CACHE) / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / REVISION
    if Path(MODEL).exists() or not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise ValueError("pinned FuseFSS cached snapshot unavailable")
    return path


def is_pinned_continuation(experiment):
    from .benchmark_delegated import is_fss

    model, budget = experiment.pipeline.model, experiment.budget
    return (model.kind == "huggingface" and model.source == MODEL and model.revision == REVISION
            and model.local_files_only is True and experiment.deployment.kind == "local"
            and is_fss(experiment)
            and (budget.requests, budget.max_input_tokens, budget.max_new_tokens) == (1, 1, 2)
            and dict(experiment.pipeline.components["linear"].params) == {
                "numeric_profile": "fusefss.dense-rope-checked-ranges-ring50-q12.v1",
                "capacity": "decoder", "material_delivery": "batch-v1", "online_schedule": "tensor-v1",
            })


def trained_resource_policy():
    from pllm.metrics import BenchmarkResourcePolicy

    return BenchmarkResourcePolicy(
        launch_available_bytes=24 << 30, ongoing_available_bytes=16 << 30,
        aggregate_rss_bytes=8 << 30, allowed_swap_growth_bytes=0,
        interval_seconds=0.1,
        availability_identity="pllm.darwin.HOST_VM_INFO64.rev1.free_count+inactive_count.v1",
    )


def estimated_continuation_resource_policy():
    """Workload-priced floors for the pinned literal 1+2 benchmark."""
    from dataclasses import replace

    # The native 25%-margined topology estimate is 4,107,871,120 bytes.
    # Fund the 256 MiB oracle and round up to 5 GiB (~0.92 GiB extra).
    # The oracle retires before the topology starts. A 1 GiB ongoing floor
    # independently covers the native 821,574,224-byte margin (~0.24 GiB extra).
    return replace(trained_resource_policy(),
                   launch_available_bytes=5 << 30, ongoing_available_bytes=1 << 30)


def admits_continuation_resource_policy(sampling, *, cases=1):
    if sampling.resource_policy == trained_resource_policy():
        return True
    return (sampling.resource_policy == estimated_continuation_resource_policy()
            and (cases, sampling.processes, sampling.repetitions, sampling.warmups) == (1, 1, 1, 0)
            and sampling.memory_bytes == 8 << 30)


def continuation_quote_fits(policy, admission):
    """Fail closed if fresh native metadata no longer supports the priced floors."""
    estimate = admission["estimate"]
    native = admission["candidates"]["native"]
    return (estimate["fss_admission"]["source_pins"] == SNAPSHOT_PINS
            and estimate["allocation_slack_percent"] == 25
            and native["required_host_bytes"] + ORACLE_RSS_BYTES <= policy.launch_available_bytes
            and native["safety_margin_bytes"] <= policy.ongoing_available_bytes)


def admit_exact_ids(parameters, experiment, prompt, expected):
    if (experiment is None or type(prompt) is not dict or not is_pinned_continuation(experiment)
            or tuple(prompt["ids"]) != (9707,)
            or parameters["backend"] != "native" or parameters.get("local_dispatch") is not True
            or parameters["scenario"]["kind"] != "cold"
            or parameters["scenario"]["count"] != 1
            or parameters["scenario"]["max_output_tokens"] != 2
            or parameters.get("concurrent_requests", 1) != 1
            or parameters.get("wan") is not None or parameters.get("link_conditions") is not None
            or any(parameters.get(key) for key in ("client_stage", "client_mlp", "client_metadata",
                                                   "client_attention", "state_audit", "public_model_ready"))
            or type(expected) not in (tuple, list) or len(expected) != 2):
        raise ValueError("exact FuseFSS benchmark requires the local literal 1+2 route")
    owned = tuple(expected)
    if len(owned) != 2 or any(type(token) is not int or not 0 <= token < 151936 for token in owned):
        raise ValueError("invalid exact FuseFSS benchmark IDs")
    return owned


class ExactContinuation:
    def __init__(self, expected, *, work_deadline=None):
        self.expected = expected
        self.work_deadline = work_deadline
        self.passed = False

    def require_source(self, source, ids, count):
        if self.passed or tuple(ids) != (9707,) or count != 2 or source.snapshot_pins != SNAPSHOT_PINS:
            raise ProtocolError("FuseFSS exact benchmark source differs")

    def check(self, result, source, ids, count):
        self.require_source(source, ids, count)
        if result.selected != self.expected or result.tape_records != TAPE_RECORDS:
            raise ProtocolError("FuseFSS exact benchmark acceptance failed")
        self.passed = True

    def require_retirement(self, report):
        retirement = report["owned_provider_retirement"]
        owners = retirement["owners"]
        roles = sorted(role for owner in owners for role in owner["roles"])
        runtime = report["runtime_contract"]
        if (not self.passed or roles != ["dealer", "worker_a", "worker_b"]
                or retirement["observation_complete"] is not True
                or retirement["topology_close_outcome"] != "completed"
                or runtime["completed_program_geometry"] != {"input_tokens": 1, "output_tokens": 2}
                or runtime["kv_reuse"] is not False
                or any(owner["state"] != "retired" for owner in owners)):
            raise ProtocolError("FuseFSS exact benchmark retirement failed")
        return {
            "tape_records_consumed": dict(zip(("worker_a", "worker_b"), TAPE_RECORDS)),
            "selection_prefix_rows": [1, 2],
            "retired_roles": roles,
        }
