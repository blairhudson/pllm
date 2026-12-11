"""Private exact-selection checks for the controlled FuseFSS continuation."""
from contextvars import ContextVar
from dataclasses import dataclass
import json
from pathlib import Path

from pllm.protocols import FuseFssSourceDecoder

from .client import ProtocolError
from ._fss_resource_policy import estimated_continuation_resource_policy, trained_resource_policy


active_exact_check = ContextVar("fss_exact_benchmark_check", default=None)
ORACLE_RSS_BYTES = 256 << 20
TAPE_RECORDS = (10_986_674, 10_986_674)
CHECKED_RANGES = FuseFssSourceDecoder.DENSE_ROPE_CHECKED_NUMERIC_PROFILE
CHECKED_ENERGY = FuseFssSourceDecoder.DENSE_ROPE_CHECKED_ENERGY_NUMERIC_PROFILE
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SNAPSHOT_PINS = {
    "checkpoint": "f69322057253c4fb853c10e73da5d84111262e0fb1edba33933b9e5b8caf59fd",
    "source_lock": "383f5ed6947ba56ceed6083a9503d6302f09559e1e57ee614409900b36084c29",
    "config": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "tokenizer": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
}


@dataclass(frozen=True, slots=True)
class _ProgramPins:
    source: str
    program: str
    tape_records: tuple[int, int]


# Installed only after independent source/program/tape and price qualification.
# Never fill this from admitted manifests or receipts of the request under test.
_CHECKED_ENERGY_PINS: _ProgramPins | None = None


def continuation_program_pins(numeric_profile):
    if numeric_profile == CHECKED_RANGES:
        return None
    if numeric_profile == CHECKED_ENERGY and _CHECKED_ENERGY_PINS is not None:
        return _CHECKED_ENERGY_PINS
    raise ProtocolError("FuseFSS continuation lacks independent program, tape and price qualification")


def pinned_snapshot():
    from huggingface_hub.constants import HF_HUB_CACHE

    path = Path(HF_HUB_CACHE) / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / REVISION
    if Path(MODEL).exists() or not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise ValueError("pinned FuseFSS cached snapshot unavailable")
    return path


def is_pinned_continuation(experiment):
    from .benchmark_delegated import is_fss

    model, budget = experiment.pipeline.model, experiment.budget
    linear = experiment.pipeline.components.get("linear")
    params = {} if linear is None else dict(linear.params)
    return (model.kind == "huggingface" and model.source == MODEL and model.revision == REVISION
            and model.local_files_only is True and experiment.deployment.kind == "local"
            and is_fss(experiment)
            and (budget.requests, budget.max_input_tokens, budget.max_new_tokens) == (1, 1, 2)
            and params.pop("numeric_profile", None) in (CHECKED_RANGES, CHECKED_ENERGY)
            and params == {
                "capacity": "decoder", "material_delivery": "batch-v1", "online_schedule": "tensor-v1",
            })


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
    def __init__(self, expected, *, work_deadline=None, numeric_profile=CHECKED_RANGES):
        self.expected = expected
        self.work_deadline = work_deadline
        self.numeric_profile = numeric_profile
        self.program_pins = continuation_program_pins(numeric_profile)
        self.tape_records = TAPE_RECORDS if self.program_pins is None else self.program_pins.tape_records
        self._manifests_match = self.program_pins is None
        self.passed = False

    def require_source(self, source, ids, count):
        if (self.passed or tuple(ids) != (9707,) or count != 2 or source.snapshot_pins != SNAPSHOT_PINS
                or (self.program_pins is not None and source.contract["numeric_profile"] != self.numeric_profile)):
            raise ProtocolError("FuseFSS exact benchmark source differs")

    def require_manifests(self, manifests):
        pins = self.program_pins
        if pins is None:
            return
        self._manifests_match = False
        if len(manifests) != 3:
            raise ProtocolError("FuseFSS exact benchmark requires all three manifests")
        for payload in manifests:
            try:
                manifest = json.loads(payload)
            except (ValueError, UnicodeError, RecursionError):
                raise ProtocolError("FuseFSS exact benchmark program manifest differs") from None
            if (type(manifest) is not dict
                    or manifest.get("profile") != self.numeric_profile
                    or manifest.get("program") != pins.program
                    or manifest.get("source") != pins.source):
                raise ProtocolError("FuseFSS exact benchmark program differs")
        self._manifests_match = True

    def check(self, result, source, ids, count):
        self.require_source(source, ids, count)
        if (not self._manifests_match or result.selected != self.expected
                or result.tape_records != self.tape_records):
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
            "tape_records_consumed": dict(zip(("worker_a", "worker_b"), self.tape_records)),
            "selection_prefix_rows": [1, 2],
            "retired_roles": roles,
        }
