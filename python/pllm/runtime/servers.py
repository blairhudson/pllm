from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from pllm.configuration import Experiment, Model, Pipeline
from pllm.runtime.process_usage import UsagePopen, provider_popen_factory
from pllm.runtime.shutdown import defer_termination_signals
from pllm.runtime._retirement_observation import Observation, UNAVAILABLE
from pllm.runtime._operator_source_work import _OperatorController, _SourceWorkSeatSlot, _Uncopyable


class TopologyError(RuntimeError):
    pass


class _FundedSourceLifetime:
    """Fixed, admission-rooted custody; retirement never owns its own refund.

    No exception/traceback is saved here. A failed constructor or close remains
    unknown even if a future empty close would return successfully.
    """
    __slots__ = ("source", "pins", "memory", "memory_stack", "disk_stack", "disk", "disk_manager",
                 "owners", "active", "producing", "unknown", "lock", "retired", "failed_owners")

    def __init__(self, source, pins):
        self.source, self.pins = source, pins
        self.memory = self.disk = self.disk_manager = None
        self.memory_stack, self.disk_stack = ExitStack(), ExitStack()
        # store, builder, program, imported wrapper, watchdog; fixed cardinality.
        self.owners = [None] * 5
        self.active = self.producing = self.unknown = self.retired = False
        self.lock = threading.Lock()
        self.failed_owners = (self,)

    def start(self):
        with self.lock:
            if self.active or self.producing or self.unknown or self.retired:
                raise TopologyError("source qualification producer unavailable")
            self.producing = True

    def finish(self):
        with self.lock:
            # Unwind ends Python's producer phase, NEVER a native in-flight ACK.
            self.producing = False

    def begin(self):
        with self.lock:
            if self.active or self.unknown or self.retired:
                raise TopologyError("source qualification producer unavailable")
            self.active = True

    def acquired(self, index, owner, *, replaces=None):
        with self.lock:
            if not self.active or self.owners[index] is not None:
                raise TopologyError("source qualification owner changed")
            if replaces is not None and (replaces == index or self.owners[replaces] is None):
                raise TopologyError("source qualification owner transfer changed")
            self.owners[index] = owner
            if replaces is not None:
                self.owners[replaces] = None
            self.active = False

    def returned(self):
        with self.lock:
            if not self.active:
                raise TopologyError("source qualification producer changed")
            self.active = False

    def close(self):
        """Owner/backing ACK then disk exit; MemoryReservation drains separately."""
        if not self.lock.acquire(blocking=False):
            raise TopologyError("source qualification retirement busy")
        try:
            if self.active or self.producing or self.unknown:
                raise TopologyError("source qualification retirement unknown")
            if self.retired:
                return
            self.unknown = True  # Any interrupted/raising close is sticky.
            if self.disk is not None:
                self.disk.clear_backing()
            for index in (4, 3, 2, 1, 0):
                owner = self.owners[index]
                if owner is not None:
                    if index == 0:
                        ack = owner.clear_cache()
                    else:
                        ack = owner.close()
                    if ack is not None:
                        raise TopologyError("source qualification retirement did not acknowledge")
                    self.owners[index] = None
            self.disk_stack.close()
            self.retired, self.unknown = True, False
        finally:
            self.lock.release()


def _funded_source_qualification(topology, *, resolve, price, produce, consume,
                                 memory_budget_bytes, memory_safety_margin_percent):
    """Method-neutral funded lifetime; consumer result is private until retirement.

    resolve/price/produce/consume retain their source-specific binding contracts.
    No graph admission, child launch or executable authority is granted here.
    """
    import shutil
    from pllm.deployment.resources import (
        reserve_cleanup_slot, reserve_incremental_memory, reserve_incremental_disk,
    )
    from .benchmark_memory import (
        BenchmarkMemoryError, MemoryWatchdog, _memory_margin,
        admit_memory, host_memory, require_admission,
    )

    def running():
        if topology._stopping.is_set():
            raise TopologyError("local topology stopped during source qualification")

    def failure():
        try:
            topology._observe_failure()
        except BaseException:
            pass  # Never replace the active primary, including BaseException.

    directory = Path(tempfile.gettempdir())
    policy = dict(backend="native", enforced_wan=topology._memory_enforced_wan,
                  memory_budget_bytes=memory_budget_bytes)

    def observe():
        return replace(host_memory(), disk_free=int(shutil.disk_usage(directory).free))

    margin = _memory_margin(memory_safety_margin_percent)
    if memory_budget_bytes is not None and (
            type(memory_budget_bytes) is not int
            or not 0 <= memory_budget_bytes <= (1 << 64) - 1):
        raise ValueError("qualification budget requires a bounded nonnegative byte count")
    running()
    with topology._source_import_scope("client") as lifecycle:
        source = resolve(lifecycle)
    pins = dict(source.snapshot_pins)
    estimate, raw, other, owner_bound, source_disk = price(source, pins, 0)
    maximum = None
    if memory_budget_bytes is not None:
        maximum = ((memory_budget_bytes - other) * 100) // (100 + margin) - raw
        if maximum < 0:
            phase = admit_memory(estimate, observe(), **policy)
            phase.update(admission_scope="source_qualification_only", full_topology_admitted=False)
            topology._memory_admission = phase
            raise BenchmarkMemoryError("source qualification budget cannot fund base owners")
    slot = reserve_cleanup_slot(max_control_bytes=maximum)
    payload = None
    try:
        control = slot.control_bytes  # Historical actual issued C, never a tariff.
        if type(control) is not int or not 0 <= control <= (1 << 64) - 1:
            raise ValueError("qualification controls require a bounded nonnegative byte count")
        estimate, _, _, owner_bound, source_disk = price(source, pins, control)
        phase = admit_memory(estimate, observe(), **policy)
        phase.update(admission_scope="source_qualification_only", full_topology_admitted=False)
        phase["qualification_control_bytes"] = control
        topology._memory_admission = phase
        require_admission(phase)
        payload = _FundedSourceLifetime(source, pins)

        def retire():
            payload.close()
            payload.memory_stack.close()

        slot.retain(payload, retire)
        if not slot.owns(payload, retire=retire):
            raise TopologyError("source qualification cleanup binding changed")
        payload.start()
        # P is the original role envelope, NOT repriced client_peak + C.
        payload.memory = reserve_incremental_memory(owner_bound)
        payload.begin()
        payload.memory_stack.enter_context(payload.memory)
        payload.returned()
        if source_disk:
            payload.disk_manager = reserve_incremental_disk(
                source_disk, directory=directory, minimum_free_bytes=2 << 30)
            payload.begin()
            payload.disk = payload.disk_stack.enter_context(payload.disk_manager)
            payload.returned()
        guard = MemoryWatchdog(phase, lambda reason: topology.request_stop())
        payload.owners[4] = guard
        guard.start()
        running()
        topology._startup_step("qualification_import", "client")
        with topology._source_import_scope("client") as lifecycle:
            result = produce(source, pins, payload, lifecycle)
        running()
        value = consume(result, source, pins)
        running()
        payload.finish()
    except BaseException:
        if payload is not None:
            try:
                payload.finish()
            except BaseException:
                pass  # A custody failure cannot replace the active primary.
        failure()  # Observation precedes any owner or funding retirement.
        try:
            slot.drain()
            if payload is not None:
                topology._qualification_flags(retired=True)
        except BaseException:
            if payload is not None and payload.memory is not None:
                try:
                    payload.memory.retain_failed(payload.failed_owners)
                except BaseException:
                    pass  # Slot binding already roots BOTH unexited stacks.
        raise
    try:
        topology._startup_step("qualification_retirement", "client")
        slot.drain()
        topology._qualification_flags(retired=True)
    except BaseException:
        failure()
        if payload.memory is not None:
            try:
                payload.memory.retain_failed(payload.failed_owners)
            except BaseException:
                pass
        raise
    running()
    return value, source, pins


def _fss_qualification_price(experiment, source, pins, control, margin):
    """Adapter: authenticate the saved full envelope, including description subsets."""
    from .benchmark_memory import _fss_memory, _fss_raw_client, _fss_source_qualification_estimate
    from .fss_source import FrozenFssSource, FssSourceError, _check_pins

    if type(source) is not FrozenFssSource or source.experiment_bytes != experiment.canonical_bytes():
        raise FssSourceError("FuseFSS funded source requires exact admitted Experiment")
    _check_pins(source, pins)
    contract = source.contract
    estimate = _fss_memory(json.loads(source.config_bytes), experiment.pipeline,
        experiment.budget.max_input_tokens, experiment.budget.max_new_tokens,
        0, None, contract["source_float32_bytes"], margin, contract=contract,
        source_pins=pins, _qualification_control_bytes=control, experiment=experiment)
    work = max(sum(estimate["allocation_owners"]["client"].values()),
               estimate["incremental_owner_bounds"]["source_metadata_preflight"])
    return (_fss_source_qualification_estimate(estimate), _fss_raw_client(work),
            sum(estimate["provider_peak_bytes"].values()),
            estimate["incremental_owner_bounds"]["per_role"], contract["source_disk_bytes"])


async def load_role_adapter(
    experiment: Experiment, role_id: str, api_key: str, *,
    preloaded_engine=None, push_key: str | None = None, inference_url: str | None = None,
):
    """Shared installed role factory for local children and authenticated parties.

    Admission never installs a method described by an offer. Exact composition
    determines the existing engine, numeric settings and session protocol.
    """
    from pllm._decoder_admission import require_decoder_experiment

    require_decoder_experiment(experiment)
    from pllm.model_loader import resolve_model
    from pllm.profiles import resolve_runtime_composition
    from pllm.runtime.offset_worker import create_offset_worker_app
    from pllm.runtime.transformer_engine import MaskedTransformerEngine

    profile = experiment.resolve()
    options = resolve_runtime_composition(experiment.pipeline)
    if profile.client_runtime in {"compiled_gkm_v1", "compiled_fss_v1"}:
        raise TopologyError("UNSUPPORTED_NETWORK_GRAPH: selected method requires its bounded local role launcher")
    roles = {role.id for role in profile.role_graph.roles} - {"client"}
    if options is None or role_id not in roles or roles not in (
        {"worker_a", "worker_b"}, {"inference", "preparation"},
    ):
        raise TopologyError("UNSUPPORTED_NETWORK_GRAPH: installed network adapter is unavailable")
    kernels = experiment.pipeline.components["kernels"]
    engine = preloaded_engine or MaskedTransformerEngine(
        threads=kernels.params.get("threads", 1),
        weight_bits=options.weight_bits, activation_bits=options.activation_bits,
        metal_min_rows=kernels.params.get("min_rows")
        if kernels.component == "pllm/apple-metal-int8/v1" else None,
        verification_component=options.verification_component or "none",
        verification_target_failure_bits=options.verification_target_failure_bits,
        public_equalization_digest=options.public_equalization_digest,
        remote_output_head=options.remote_output_head,
        **({"private_boundary": True} if getattr(options, "private_boundary", False) else {}),
        client_prefix_layers=options.client_prefix_layers,
        client_linear_roles=options.client_linear_roles,
        client_linear_layer_roles=options.client_linear_layer_roles,
        prepared_output_encoding=options.prepared_output_encoding,
        weight_residency="provider" if role_id == "preparation" else "provider_and_bundle",
        weight_storage=options.preparation_storage if role_id == "preparation" else "resident",
        preparation_kernel=options.preparation_kernel if role_id == "preparation" else "native",
        preparation_min_rows=options.preparation_min_rows,
    )
    if preloaded_engine is None:
        source = resolve_model(experiment.pipeline.model)
        await engine.load(source.manifest)
    if role_id in {"worker_a", "worker_b"}:
        return create_offset_worker_app(engine, model_id=profile.model, role_id=role_id,
                                       api_key=api_key, composition=experiment.pipeline), engine
    from pllm.runtime.config import GatewayConfig
    from pllm.runtime.preparation_server import create_preparation_app
    from pllm.runtime.server import create_app

    push_key = push_key or secrets.token_urlsafe(32)
    if role_id == "inference":
        manifest = engine._model(profile.model).manifest
        return create_app(GatewayConfig(api_keys=(api_key,), provider_push_api_key=push_key,
                                       public_artifact_cache_bytes=options.provider_artifact_cache_bytes),
                          private_models={}, engines={"masked-transformer": engine},
                          preloaded_models=(("masked-transformer", manifest),),
                          owns_engines=False), engine
    return create_preparation_app(GatewayConfig(
        api_keys=(api_key,), preparation_push_api_key=push_key,
        preparation_inference_url=inference_url or "http://127.0.0.1",
    ), engine, owns_engine=False), engine


def role_client(experiment, connections):
    """Common topology-to-SDK routing; uses the existing inference executor."""
    from pllm.runtime.client import OpenAI

    roles = set(connections)
    if {"boundary_a", "boundary_b"} & roles:
        raise TopologyError("UNSUPPORTED_NETWORK_GRAPH: private boundary supports local children only")
    if roles in ({"worker_a", "worker_b"}, {"worker_a", "worker_b", "worker_c"},
                 {"worker_a", "worker_b", "dealer"}):
        return OpenAI(default_model=experiment.resolve().model, experiment=experiment,
                       role_connections=connections, _automatic=False)
    if roles == {"inference", "preparation"}:
        return OpenAI(default_model=experiment.resolve().model, experiment=experiment,
                      base_url=connections["inference"][0], api_key=connections["inference"][1],
                      preparation_base_url=connections["preparation"][0],
                      preparation_api_key=connections["preparation"][1],
                      background_inventory_refill=False, _automatic=False)
    raise TopologyError("UNSUPPORTED_NETWORK_GRAPH: no admitted role client")


def _supervised_role_group() -> bool:
    value = os.environ.get("PLLM_SUPERVISED_ROLE_GROUP", "0")
    if value not in ("0", "1"):
        raise ValueError("PLLM_SUPERVISED_ROLE_GROUP must be exactly 0 or 1")
    return value == "1"


def _supervised_role_factory():
    factory = provider_popen_factory(subprocess.Popen)
    if factory is not UsagePopen or UsagePopen.__new__ is not object.__new__:
        raise TopologyError("supervised roles require the existing exact UsagePopen owner")
    return factory


@dataclass(slots=True)
class _RoleStopOwner:
    channel: Any
    graceful: bool | None = None


@dataclass(frozen=True, slots=True)
class _RoleProcessOwner:
    role: str
    supervised: bool
    process: subprocess.Popen[Any]
    stop: _RoleStopOwner | None = None


def _spawn_role_process(
    command: list[str],
    *,
    environment: dict[str, str],
    stdout: Any = None,
    stderr: Any = None,
    discard_output: bool = False,
    pass_fds: tuple[int, ...] = (),
    _owner: _RoleProcessOwner | None = None,
    _supervised: bool | None = None,
    _factory: Any = None,
) -> subprocess.Popen[Any]:
    """Common local-role launch boundary; supervised groups belong to the parent."""
    supervised = _supervised_role_group() if _supervised is None else _supervised
    if supervised or _owner is not None:
        factory = _factory if _factory is not None else _supervised_role_factory()
        if (_owner is None or _owner.supervised != supervised
                or (not supervised and _owner.stop is None)
                or type(_owner.process) is not UsagePopen or factory is not UsagePopen
                or UsagePopen.__new__ is not object.__new__):
            raise TopologyError("owned launch requires a prepublished topology owner")
    else:
        factory = provider_popen_factory(subprocess.Popen)
    if discard_output:
        stdout = subprocess.DEVNULL
        stderr = subprocess.DEVNULL
    # This synchronous Popen is the sole owner of provider reaping (including
    # health polls). Never apply the usage hook to multiprocessing/asyncio owners.
    options = dict(
        cwd=Path.cwd(),
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=stderr,
        start_new_session=not supervised,
        **({"pass_fds": pass_fds} if pass_fds else {}),
    )
    if _owner is not None:
        # The actual topology already retains this exact raw object. Do not wrap
        # or subclass it: lifetime metrics and the sole reaper require its type.
        UsagePopen.__init__(_owner.process, command, **options)
        return _owner.process
    return factory(command, **options)


def _stop_role_processes(processes: Iterable[subprocess.Popen[Any]], *,
                         _owners: Iterable[_RoleProcessOwner] = (), _observe=None) -> None:
    """Signal every role before waiting, with one grace/kill budget for the graph."""
    processes = tuple(processes)
    owners = tuple(_owners)
    supervised = {id(owner.process) for owner in owners if owner.supervised}
    term_deadline = time.monotonic() + 5.0
    error: BaseException | None = None
    if any(owner.stop is not None for owner in owners):
        try:
            _stop_role_channels(owners, processes, term_deadline - 2.5, _observe)
        except BaseException as exc:
            error = exc  # Still run the ordinary signal and reap passes.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        deadline = term_deadline if sig == signal.SIGTERM else time.monotonic() + 2.0
        for process in processes:
            try:
                returncode = process.poll()
                if _observe is not None:
                    _observe(process, returncode, "poll")
                if returncode is not None:
                    continue
            except BaseException as exc:
                if error is None:
                    error = exc
                # An unavailable poll is not evidence of exit. Still attempt
                # the existing signal and wait passes for this initialized owner.
            try:
                if os.name == "posix" and id(process) not in supervised:
                    os.killpg(process.pid, sig)
                elif sig == signal.SIGTERM:
                    process.terminate()
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            except BaseException as exc:
                if error is None:
                    error = exc
        for process in processes:
            try:
                returncode = process.wait(timeout=max(0.0, deadline - time.monotonic()))
                if _observe is not None:
                    _observe(process, returncode, "wait")
            except subprocess.TimeoutExpired:
                if sig == signal.SIGKILL and error is None:
                    error = TopologyError("local role process did not stop")
            except BaseException as exc:
                if error is None:
                    error = exc
    if error is not None:
        raise error


def _stop_role_channels(owners, processes, deadline, observe):
    """One graph deadline; unresolved owners remain eligible for signal cleanup."""
    eligible = {id(process) for process in processes}
    pending = []
    try:
        for owner in owners:
            stop = owner.stop
            if stop is None or stop.graceful is not None:
                continue
            stop.graceful = False  # Sticky unless this same exchange is proven.
            if id(owner.process) not in eligible:
                continue
            try:
                if owner.process.poll() is None:
                    stop.channel.request_stop(deadline, nonblocking=True)
                    pending.append(owner)
            except (OSError, RuntimeError):
                pass  # The existing fallback still owns cleanup.
        for owner in pending:
            try:
                owner.stop.channel.receive_ack(deadline)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    continue
                code = owner.process.wait(timeout=remaining)
                if observe is not None:
                    observe(owner.process, code, "wait")
                # Popen can synthesize returncode 0 on ECHILD. Require the
                # wait4 witness cached by this exact owner, not that sentinel.
                usage = owner.process.final_usage()
                owner.stop.graceful = (type(code) is int and code == 0
                                  and usage["coverage"] == "os_process_exit"
                                  and usage["normal_exit"] is True
                                  and time.monotonic() <= deadline)
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
                pass
    finally:
        primary = sys.exception()
        close_error = None
        for owner in owners:
            if owner.stop is not None:
                try:
                    owner.stop.channel.close()
                except OSError as error:
                    owner.stop.graceful = False
                    if close_error is None:
                        close_error = error
        if primary is None and close_error is not None:
            raise close_error


@dataclass(frozen=True, slots=True)
class RoleStatus:
    role: str
    url: str
    pid: int | None
    running: bool


# Preallocated opt-in tombstone: preparation can fail before any binding exists.
# Non-None blocks ordinary startup; exact-binding guards reject these markers.
_SOURCE_WORK_PREPARING = object()
_SOURCE_WORK_ABORTED = object()


@dataclass(frozen=True, slots=True)
class _TopologySourceWork(_Uncopyable):
    """Same-process debit custody, never executable or source-read authority."""

    topology: LocalTopology
    pid: int
    controller: _OperatorController
    parent: object
    allowed_lengths: tuple[int, ...]
    launch: object | None = None
    seat_slot: _SourceWorkSeatSlot | None = None
    phase: str = "preparing"
    chosen_work: int | None = None
    consumed_work: int | None = None
    experiment: Experiment | None = None
    experiment_bytes: bytes | None = None
    numeric_profile: str | None = None
    declared_profile: str | None = None


def _source_work_declaration(topology, lengths):
    """Pure, deliberately narrow declaration cut; never runtime/source admission.

    Lengths mean permitted input sequence lengths, not output counts or work.
    Every length must fit the exact declared input ceiling. No native profile
    resolution, checkpoint authentication, or executable grant happens here.
    """
    from pllm.configuration import Deployment, ExecutionBudget
    from pllm.profiles import PumaThreePartyCpu, resolve_runtime_composition
    from pllm.protocols import PumaThreePartyDecoder
    from pllm.sources import BundleModel
    from ._operator_source_work import _lengths

    experiment = topology._experiment
    if (type(experiment) is not Experiment or type(experiment.pipeline) is not Pipeline
            or type(experiment.pipeline.model) not in (Model, BundleModel)
            or type(experiment.deployment) is not Deployment
            or experiment.deployment.kind != "local"
            or type(experiment.budget) is not ExecutionBudget):
        raise TopologyError("source work requires exact immutable local PUMA declaration")
    pipeline = experiment.pipeline
    # Model.path()/ordinary local canonical roundtrips use exact BundleModel.
    # The pinned Model.hf() exact-token recipe instead retains exact Model.
    # Neither permits arbitrary subclasses, tiny materialization or foreign
    # bundle formats to enter this HF/Safetensors-only private cut.
    if (pipeline.model.kind not in {"huggingface", "safetensors"}
            or pipeline.model.local_files_only is not True or pipeline.model.endpoint is not None):
        raise TopologyError("source work requires supported immutable local HF/Safetensors model")
    options = resolve_runtime_composition(pipeline)  # Pure composition recognizer.
    linear = pipeline.components.get("linear")
    selected = (PumaThreePartyDecoder.from_params(linear.params)
                if linear is not None and linear.component == PumaThreePartyDecoder.descriptor.component
                else None)
    if (pipeline.profile not in (None, PumaThreePartyCpu.PROFILE)
            or options is None or options.client_runtime != "compiled_replicated_v1"
            or options.numeric_profile != PumaThreePartyDecoder.CHECKED_NUMERIC_PROFILE
            or selected is None or selected.get_params() != {
                "weights": "public", "range_policy": "checked", "max_abs_activation": 256,
                "lookup": "per_token", "selection": "expanded", "peer_transport": "http",
                "storage": "compact"}):
        raise TopologyError("source work requires locked compact public checked PUMA profile")
    if (topology._privacy_mode != "replicated_public"
            or topology._role_ids != ("worker_a", "worker_b", "worker_c")
            or topology._model != pipeline.model):
        raise TopologyError("source work topology differs from exact PUMA declaration")
    lengths = _lengths(lengths)
    for value in (experiment.budget.requests, experiment.budget.max_input_tokens,
                  experiment.budget.max_new_tokens):
        if type(value) is not int or not 0 < value <= (1 << 63) - 1:
            raise TopologyError("source work requires finite declared decoder budget")
    if any(length > experiment.budget.max_input_tokens for length in lengths):
        raise TopologyError("source work lengths exceed declared input ceiling")
    canonical = experiment.canonical_bytes()
    # Reconstruct through standard constructors: reject structural/serialized
    # impostors, while keeping all validation entirely source-free.
    if Experiment.from_spec(json.loads(canonical)).canonical_bytes() != canonical:
        raise TopologyError("source work requires canonical PUMA declaration")
    return experiment, canonical, options.numeric_profile, pipeline.profile


class LocalTopology:
    __slots__ = (
        "_activation_bits",
        "_closed",
        "_close_lock",
        "_retirement_generation",
        "_retirement_snapshot",
        "_retirement_close_error",
        "_correlation_mode",
        "_credential_prefix",
        "_engine_threads",
        "_experiment",
        "_guard_max_requests_per_minute",
        "_guard_max_rows_per_owner_stage",
        "_guard_max_rows_per_request",
        "_guard_output_dither",
        "_hf_cache_dir",
        "_inference_key",
        "_inference_url",
        "_log_dir",
        "_logs",
        "_local_engine",
        "_model",
        "_model_id",
        "_memory_admission",
        "_memory_budget_bytes",
        "_memory_safety_margin_percent",
        "_memory_enforced_wan",
        "_capacity_reservations",
        "_preparation_key",
        "_preparation_url",
        "_process_lock",
        "_privacy_mode",
        "_processes",
        "_role_process_owners",
        "_ready_role_owners",
        "_supervised_role_group",
        "_role_popen_factory",
        "_local_graceful_stop",
        "_progress",
        "_proprietary_protocol",
        "_requires_preparation",
        "_push_key",
        "_rendezvous_capacity",
        "_rendezvous_max_bytes",
        "_reserved_ports",
        "_role_credentials",
        "_replicated_metric_children",
        "_peer_credentials",
        "_role_ids",
        "_role_urls",
        "_source_pins",
        "_source_qualification",
        "_operator_source_work",
        "_operator_source_work_pid",
        "_operator_source_work_lock",
        "_started",
        "_starting",
        "_startup_timeout",
        "_startup_breadcrumbs",
        "_failure_observer",
        "_child_source_status",
        "_stopping",
        "_telemetry_endpoint",
        "_telemetry_token",
        "_tenseal_path",
        "_verification_component",
        "_verification_target_failure_bits",
        "_public_equalization_digest",
        "_remote_output_head",
        "_private_boundary",
        "_client_prefix_layers",
        "_client_linear_roles",
        "_client_linear_layer_roles",
        "_weight_bits",
    )

    def __init__(
        self,
        model: Model,
        *,
        model_id: str,
        experiment: Experiment | None,
        engine_threads: int | None,
        weight_bits: int,
        activation_bits: int,
        correlation_mode: str,
        privacy_mode: str,
        proprietary_protocol: str,
        role_ids: tuple[str, ...],
        requires_preparation: bool,
        guard_max_rows_per_request: int,
        guard_max_rows_per_owner_stage: int,
        guard_max_requests_per_minute: int,
        guard_output_dither: int,
        verification_component: str | None,
        verification_target_failure_bits: int,
        public_equalization_digest: str | None,
        remote_output_head: bool,
        client_prefix_layers: int,
        client_linear_roles: tuple[str, ...],
        client_linear_layer_roles: tuple[tuple[int, str], ...],
        tenseal_path: str | None,
        hf_cache_dir: str | None,
        reserved_ports: tuple[int, ...],
        rendezvous_capacity: int,
        rendezvous_max_bytes: int,
        log_dir: Path | None,
        telemetry_endpoint: str | None,
        telemetry_token: str | None,
        credential_prefix: str,
        startup_timeout: float,
        progress: Callable[[str], None] | None,
        private_boundary: bool = False,
        memory_budget_bytes: int | None = None,
        memory_safety_margin_percent: int = 25,
        memory_enforced_wan: bool = False,
        _local_graceful_stop: bool = False,
    ) -> None:
        # Launch configuration only; no permission, slot or group-ownership proof.
        # Capture before any startup acquisition, including source qualification.
        self._supervised_role_group = _supervised_role_group()
        if (type(_local_graceful_stop) is not bool or _local_graceful_stop
                and (os.name != "posix" or privacy_mode != "fss_public" or memory_enforced_wan
                     or len(role_ids) != 3 or set(role_ids) != {"dealer", "worker_a", "worker_b"})):
            raise ValueError("local graceful stop requires native local FuseFSS")
        self._local_graceful_stop = _local_graceful_stop
        # Resolve once from the CURRENT launcher, not a second factory after
        # allocation. Foreign launchers keep their ordinary constructor path.
        self._role_popen_factory = (_supervised_role_factory()
                                    if self._supervised_role_group or _local_graceful_stop else None)
        from .benchmark_memory import _memory_budget, _memory_margin

        memory_budget_bytes = _memory_budget(memory_budget_bytes)
        memory_safety_margin_percent = _memory_margin(memory_safety_margin_percent)
        self._model = model
        self._model_id = model_id
        self._experiment = experiment
        self._engine_threads = engine_threads
        self._weight_bits = weight_bits
        self._activation_bits = activation_bits
        self._correlation_mode = correlation_mode
        self._privacy_mode = privacy_mode
        self._proprietary_protocol = proprietary_protocol
        self._role_ids = role_ids
        self._role_credentials: dict[str, str] = {}
        self._replicated_metric_children = {}
        self._peer_credentials: dict[tuple[str, str], str] = {}
        self._role_urls: dict[str, str] = {}
        self._source_pins: dict[str, str] | None = None
        self._memory_admission = None
        self._source_qualification = None
        self._operator_source_work = None
        self._operator_source_work_pid = os.getpid()
        self._operator_source_work_lock = threading.Lock()
        self._failure_observer = None
        self._child_source_status = {}
        self._startup_breadcrumbs = {"phase": "memory_preflight", "role": None,
                                    "spawned_roles": [], "ready_roles": []}
        self._capacity_reservations = None
        self._memory_budget_bytes = memory_budget_bytes
        self._memory_safety_margin_percent = memory_safety_margin_percent
        self._memory_enforced_wan = memory_enforced_wan
        self._local_engine: Any | None = None
        self._requires_preparation = requires_preparation
        self._guard_max_rows_per_request = guard_max_rows_per_request
        self._guard_max_rows_per_owner_stage = guard_max_rows_per_owner_stage
        self._guard_max_requests_per_minute = guard_max_requests_per_minute
        self._guard_output_dither = guard_output_dither
        self._verification_component = verification_component or "none"
        self._verification_target_failure_bits = verification_target_failure_bits
        self._public_equalization_digest = public_equalization_digest
        self._remote_output_head = remote_output_head
        self._private_boundary = private_boundary
        self._client_prefix_layers = client_prefix_layers
        self._client_linear_roles = client_linear_roles
        self._client_linear_layer_roles = client_linear_layer_roles
        self._tenseal_path = tenseal_path
        self._hf_cache_dir = hf_cache_dir
        self._reserved_ports = reserved_ports
        self._rendezvous_capacity = rendezvous_capacity
        self._rendezvous_max_bytes = rendezvous_max_bytes
        self._log_dir = log_dir
        self._telemetry_endpoint = telemetry_endpoint
        self._telemetry_token = telemetry_token
        self._credential_prefix = credential_prefix
        self._startup_timeout = startup_timeout
        self._progress = progress
        self._processes: dict[str, subprocess.Popen[Any]] = {}
        self._role_process_owners: dict[str, _RoleProcessOwner] = {}
        self._ready_role_owners: set[str] = set()
        self._process_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._retirement_generation = 0
        self._retirement_snapshot = UNAVAILABLE
        self._retirement_close_error = False
        self._logs: dict[str, Any] = {}
        self._inference_url = ""
        self._preparation_url = ""
        self._inference_key = ""
        self._preparation_key = ""
        self._push_key = ""
        self._started = False
        self._starting = False
        self._closed = False
        self._stopping = threading.Event()

    @property
    def startup_breadcrumbs(self) -> dict[str, Any]:
        """Public lifecycle observations; unknown on contention, never wait for spawn/IO."""
        if not self._process_lock.acquire(blocking=False):
            return {"phase": "unknown"}
        try:
            value = deepcopy(self._startup_breadcrumbs)
            # Memory-only snapshots of inherited diagnostic channels. Never read
            # sockets, query children or sample RSS while observing a failure.
            records = [record for reader in getattr(self, "_child_source_status", {}).values()
                       if (record := reader.snapshot()) is not None and record["active"]]
            failures = [record for record in records if record.get("failed") is True]
            records = failures or records
            if len(records) == 1:
                value["source_import"] = records[0]
            elif len(records) > 1:
                value.pop("source_import", None)  # Ambiguous attribution stays unknown.
            progress = {role: record for role, reader in getattr(self, "_child_source_status", {}).items()
                        if role in ("worker_a", "worker_b")
                        and (record := getattr(reader, "progress_snapshot", lambda: None)()) is not None}
            if progress:
                value["fss_execution_progress"] = progress
            return value
        finally:
            self._process_lock.release()

    def request_stop(self) -> None:
        """Publish cancellation without waiting for SQL/spawn/teardown locks."""
        lock = getattr(self, "_operator_source_work_lock", None)
        if lock is None:
            self._stopping.set()
        else:
            # Only a short claim lock, NEVER held during SQL, spawn or teardown.
            with lock:
                self._stopping.set()

    def _startup_step(self, phase: str, role: str | None = None) -> None:
        from .benchmark_failure import PHASES, ROLES
        with self._process_lock:
            self._startup_breadcrumbs.update(
                phase=phase if phase in PHASES else "unknown",
                role=role if role in ROLES else None)

    def _qualification_flags(self, **flags) -> None:
        with self._process_lock:
            record = self._startup_breadcrumbs.setdefault("qualification", {})
            record.update({key: value for key, value in flags.items()
                           if key in ("priced", "completed", "retired") and type(value) is bool})

    def _observe_failure(self) -> None:
        self.request_stop()  # Publish cancellation before nonblocking observation.
        observer = getattr(self, "_failure_observer", None)
        if observer is not None:
            try:
                observer()
            except BaseException:
                pass  # Diagnostics never alter cleanup or admission behavior.

    @contextmanager
    def _source_import_scope(self, role: str):
        """Only live same-process setup may override an active request's phase.

        This is not child IPC. Delayed callbacks from a finished/replaced scope
        cannot revive it. The bounded latest record never enters output schema.
        """
        from .benchmark_failure import SOURCE_IMPORT_PHASES

        role = role if type(role) is str and role in ("client", "worker_a", "worker_b", "dealer") else None
        record = {"active": True, "phase": "qualification_metadata", "role": role}
        with self._process_lock:
            self._startup_breadcrumbs["source_import"] = record

        def lifecycle(phase):
            with self._process_lock:
                if (record["active"]
                        and self._startup_breadcrumbs.get("source_import") is record):
                    record["phase"] = phase if type(phase) is str and phase in SOURCE_IMPORT_PHASES else "unknown"
                    self._startup_breadcrumbs.update(phase=record["phase"], role=role)

        try:
            yield lifecycle
        except BaseException:
            self._observe_failure()
            raise
        finally:
            with self._process_lock:
                record["active"] = False

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def memory_admission(self) -> dict[str, Any] | None:
        """Locally recomputed admission, including failures; not caller authority."""
        return deepcopy(self._memory_admission)

    @property
    def source_qualification(self) -> dict[str, Any] | None:
        """Setup/publication work already included in the coordinator cold CPU window."""
        return deepcopy(self._source_qualification)

    @property
    def inference_url(self) -> str:
        if "inference" not in self._role_ids:
            raise TopologyError("local topology has no inference provider")
        if not self._started:
            raise TopologyError("local topology has not started")
        return self._inference_url

    @property
    def preparation_url(self) -> str:
        if not self._requires_preparation:
            raise TopologyError("local topology has no preparation role")
        if not self._started:
            raise TopologyError("local topology has not started")
        return self._preparation_url

    def worker_connections(self) -> dict[str, tuple[str, str]]:
        if (set(self._role_ids) not in ({"worker_a", "worker_b"}, {"worker_a", "worker_b", "worker_c"},
                                       {"worker_a", "worker_b", "dealer"})
                or not self.is_healthy()):
            raise TopologyError("selected worker topology is not running")
        return {
            role: (self._role_urls[role], self._role_credentials[role]) for role in self._role_ids
        }

    def boundary_connections(self) -> dict[str, tuple[str, str]]:
        """Local co-located children; separate credentials do not prove independence."""
        if not self._private_boundary or not self.is_healthy():
            raise TopologyError("private boundary topology is not running")
        return {
            role: (self._role_urls[role], self._role_credentials[role])
            for role in ("boundary_a", "boundary_b")
        }

    def _boundary_options(self) -> dict[str, Any]:
        if not self._private_boundary:
            return {}
        return {
            "boundary_urls": tuple(self._role_urls[role] for role in ("boundary_a", "boundary_b")),
            "boundary_api_keys": tuple(
                self._role_credentials[role] for role in ("boundary_a", "boundary_b")
            ),
        }

    def worker_process_metrics(self) -> dict[str, dict[str, Any]]:
        """Read authenticated in-process clocks; missing samples are never zero-filled."""
        connections = self.worker_connections()
        result: dict[str, dict[str, Any]] = {}
        delegation = self._privacy_mode == "gkm_public"
        replicated = self._privacy_mode == "replicated_public"
        fss = self._privacy_mode == "fss_public"
        namespace = "fss" if fss else "replicated" if replicated else "delegation" if delegation else "offset-reference"
        for role, (url, key) in connections.items():
            response = httpx.get(
                f"{url}/v1/{namespace}/metrics",
                headers={"authorization": f"Bearer {key}"},
                timeout=2.0,
                trust_env=False,
            )
            response.raise_for_status()
            value = response.json()
            if (
                type(value) is not dict
                or value.get("schema") != (
                    "pllm.fss.worker.metrics.v1" if fss
                    else "pllm.replicated_worker_process_metrics.v1" if replicated
                    else "pllm.delegation_worker_process_metrics.v1" if delegation
                    else "pllm.offset_worker_process_metrics.v1")
                or type(value.get("cpu_ns")) is not int
                or value["cpu_ns"] < 0
                or (
                    value.get("peak_rss_bytes") is not None
                    and (type(value["peak_rss_bytes"]) is not int or value["peak_rss_bytes"] < 0)
                )
            ):
                raise TopologyError("offset worker process metrics are malformed")
            result[role] = {
                "cpu_ns": value["cpu_ns"],
                "peak_rss_bytes": value["peak_rss_bytes"],
            }
            if fss:
                from .benchmark_delegated import FSS_PHASE_COUNTERS, fss_phase_timing_delta

                timing = fss_phase_timing_delta(
                    dict.fromkeys(FSS_PHASE_COUNTERS, 0), value.get("phase_timing"))
                if timing is not None:
                    result[role]["phase_timing"] = timing
        return result

    def client_model_ownership(self) -> dict[str, int | None]:
        """Snapshot checkpoint storage and distinct loaded weight/local arrays."""
        if self._role_ids or not self.is_healthy() or self._local_engine is None:
            raise TopologyError("client-owned model is not loaded")
        loaded = self._local_engine._model(self._model_id)
        try:
            artifact_bytes = sum(
                item.stat().st_size for item in loaded.store.root.iterdir() if item.is_file()
            )
        except OSError:
            artifact_bytes = None
        seen: set[tuple[int, int]] = set()
        loaded_bytes = 0
        arrays = [
            array
            for stage in loaded.stages.values()
            for array in (stage.weight.values, stage.weight.scales, stage.bias)
            if array is not None
        ]
        arrays.extend(loaded.local_tensors.values())
        for array in arrays:
            key = (int(array.__array_interface__["data"][0]), int(array.nbytes))
            if key not in seen:
                seen.add(key)
                loaded_bytes += key[1]
        return {
            "checkpoint_artifact_bytes": artifact_bytes,
            "loaded_weight_and_local_tensor_bytes": loaded_bytes,
            "cold_checkpoint_transfer_bytes": None,
            "client_peak_memory_bytes": None,
        }

    @property
    def started(self) -> bool:
        return self._started

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def requires_preparation(self) -> bool:
        return self._requires_preparation

    @property
    def statuses(self) -> tuple[RoleStatus, ...]:
        with self._process_lock:
            processes = dict(self._processes)
        roles = tuple(
            role for role in ("inference", "preparation", *self._role_ids) if role in self._role_ids
        )
        roles = tuple(dict.fromkeys(roles))
        return tuple(
            RoleStatus(
                role=role,
                url=self._role_urls.get(role, ""),
                pid=None if process is None else process.pid,
                running=process is not None and process.poll() is None,
            )
            for role in roles
            for process in (processes.get(role),)
        )

    @staticmethod
    def _free_port(excluded: set[int]) -> int:
        for _ in range(64):
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = int(listener.getsockname()[1])
            if port not in excluded:
                return port
        raise TopologyError("could not allocate a distinct loopback port")

    def _credential(self, used: set[str]) -> str:
        while True:
            value = f"{self._credential_prefix}_{secrets.token_urlsafe(24)}"
            if value not in used:
                used.add(value)
                return value

    def _model_options(self) -> list[str]:
        options = [
            "--model",
            self._model.source,
            "--model-id",
            self._model_id,
            "--model-kind",
            self._model.kind,
            "--weight-bits",
            str(self._weight_bits),
            "--activation-bits",
            str(self._activation_bits),
        ]
        if self._model.revision is not None:
            options.extend(("--revision", self._model.revision))
        if self._model.local_files_only:
            options.append("--local-files-only")
        if self._engine_threads is not None:
            options.extend(("--engine-threads", str(self._engine_threads)))
        if self._experiment is not None:
            kernels = self._experiment.pipeline.components.get("kernels")
            if kernels is not None and kernels.component == "pllm/apple-metal-int8/v1":
                options.extend(("--metal-min-rows", str(kernels.params["min_rows"])))
        if self._tenseal_path is not None:
            options.extend(("--tenseal-path", self._tenseal_path))
        if self._hf_cache_dir is not None:
            options.extend(("--hf-cache-dir", self._hf_cache_dir))
        if self._public_equalization_digest is not None:
            options.extend(("--public-equalization-digest", self._public_equalization_digest))
        if self._remote_output_head:
            options.append("--remote-output-head")
        if self._private_boundary:
            options.append("--private-boundary")
        if self._client_prefix_layers:
            options.extend(("--client-prefix-layers", str(self._client_prefix_layers)))
        if self._client_linear_roles:
            options.extend(("--client-linear-roles", ",".join(self._client_linear_roles)))
        if self._client_linear_layer_roles:
            options.extend(("--client-linear-layer-roles", json.dumps(self._client_linear_layer_roles)))
        if self._experiment is not None:
            from pllm.profiles import resolve_runtime_composition
            selected = resolve_runtime_composition(self._experiment.pipeline)
            if selected is not None and selected.prepared_output_encoding != "raw":
                options.extend(("--prepared-output-encoding", selected.prepared_output_encoding))
        return options

    def _commands(self, ports: dict[str, int]) -> dict[str, list[str]]:
        if self._privacy_mode == "fss_public":
            return {role: [sys.executable, "-I", "-m", "pllm.runtime.fss_worker",
                           "--role", role, "--port", str(ports[role])]
                    for role in self._role_ids}
        if self._privacy_mode == "replicated_public":
            return {role: [sys.executable, "-I", "-m", "pllm.runtime.replicated_worker",
                           "--role", role, "--port", str(ports[role])]
                    for role in self._role_ids}
        if self._privacy_mode == "gkm_public":
            return {role: [sys.executable, "-I", "-m", "pllm.runtime.delegated_worker",
                           "--role", role, "--port", str(ports[role])]
                    for role in self._role_ids}
        if set(self._role_ids) == {"worker_a", "worker_b"}:
            if self._model.kind != "huggingface" or not Path(self._model.source).is_dir():
                raise TopologyError("offset workers require a locally resolved checkpoint")
            return {
                role: [
                    sys.executable,
                    "-m",
                    "pllm.runtime.party",
                    self._model.source,
                    "--model-id",
                    self._model_id,
                    "--role",
                    role,
                    "--port",
                    str(ports[role]),
                    "--weight-bits",
                    str(self._weight_bits),
                    "--activation-bits",
                    str(self._activation_bits),
                ]
                for role in self._role_ids
            }
        inference_port = ports["inference"]
        preparation_port = ports.get("preparation", 0)
        common = [sys.executable, "-m", "pllm", "serve"]
        model = self._model_options()
        verification = [
            "--verification-component",
            self._verification_component,
            "--verification-target-failure-bits",
            str(self._verification_target_failure_bits),
        ]
        inference = [
            *common,
            "inference",
            "--privacy-mode",
            self._privacy_mode,
            "--protocol",
            self._proprietary_protocol,
            "--host",
            "127.0.0.1",
            "--port",
            str(inference_port),
            "--rendezvous-capacity",
            str(self._rendezvous_capacity),
            "--rendezvous-max-bytes",
            str(self._rendezvous_max_bytes),
            *verification,
            *model,
        ]
        if self._privacy_mode == "proprietary" and self._proprietary_protocol == "guarded":
            inference.extend(
                (
                    "--guard-max-rows-per-request",
                    str(self._guard_max_rows_per_request),
                    "--guard-max-rows-per-stage",
                    str(self._guard_max_rows_per_owner_stage),
                    "--guard-max-requests-per-minute",
                    str(self._guard_max_requests_per_minute),
                    "--guard-output-dither",
                    str(self._guard_output_dither),
                )
            )
        if self._privacy_mode == "public" and self._correlation_mode == "local-test":
            inference.append("--allow-insecure-local-correlations")
        if not self._requires_preparation:
            return {"inference": inference}
        preparation = [
            *common,
            "preparation",
            "--privacy-mode",
            "public",
            "--protocol",
            "guarded",
            "--host",
            "127.0.0.1",
            "--port",
            str(preparation_port),
            *verification,
            *model,
        ]
        commands = {"inference": inference, "preparation": preparation}
        if self._private_boundary:
            for role in ("boundary_a", "boundary_b"):
                commands[role] = [
                    sys.executable, "-m", "pllm.runtime.private_boundary_role",
                    "--role", role, "--host", "127.0.0.1", "--port", str(ports[role]),
                ]
        return commands

    def _environment(self, role: str) -> dict[str, str]:
        if role in {"worker_a", "worker_b", "worker_c", "dealer"}:
            environment = {
                name: value
                for name, value in os.environ.items()
                if name
                in {
                    "HOME",
                    "PATH",
                    "VIRTUAL_ENV",
                    "PYTHONPATH",
                    "TMPDIR",
                    "LANG",
                    "SSL_CERT_FILE",
                    "SSL_CERT_DIR",
                    "DYLD_LIBRARY_PATH",
                }
            }
            assert self._experiment is not None
            if self._privacy_mode == "fss_public":
                if self._source_pins is None:
                    raise TopologyError("FuseFSS source must be pinned before role launch")
                environment.pop("PYTHONPATH", None)
                environment.pop("DYLD_LIBRARY_PATH", None)
                environment["PLLM_FSS_API_KEY"] = self._role_credentials[role]
                environment["PLLM_ROLE_EXPERIMENT_JSON"] = self._experiment.canonical_bytes().decode()
                environment["PLLM_FSS_SOURCE_PINS_JSON"] = json.dumps(self._source_pins)
                environment["PLLM_FSS_PEERS_JSON"] = json.dumps({
                    peer: [self._role_urls[peer], self._peer_credentials[(role, peer)]]
                    for peer in self._role_ids if peer != role and peer != "dealer"})
                environment["PLLM_FSS_PEER_CREDENTIALS_JSON"] = json.dumps({
                    peer: self._peer_credentials[(peer, role)]
                    for peer in self._role_ids if peer != role and role != "dealer"})
                if self._hf_cache_dir is not None:
                    environment["HF_HUB_CACHE"] = self._hf_cache_dir
            elif self._privacy_mode == "replicated_public":
                environment.pop("PYTHONPATH", None)
                environment.pop("DYLD_LIBRARY_PATH", None)
                # Execution choices (including peer streams) travel only in the
                # authenticated Experiment, never a role-local transport override.
                from .replicated_protocol import execution_policy
                environment["PLLM_REPLICATED_PEER_TRANSPORT"] = execution_policy(self._experiment)["peer_transport"]
                environment["PLLM_REPLICATED_API_KEY"] = self._role_credentials[role]
                environment["PLLM_ROLE_EXPERIMENT_JSON"] = self._experiment.canonical_bytes().decode()
                environment["PLLM_REPLICATED_PEERS_JSON"] = json.dumps({
                    peer: [self._role_urls[peer], self._peer_credentials[(role, peer)],
                           self._peer_credentials[(peer, role)]]
                    for peer in self._role_ids if peer != role})
                if self._hf_cache_dir is not None:
                    environment["HF_HUB_CACHE"] = self._hf_cache_dir
            elif self._privacy_mode == "gkm_public":
                environment.pop("PYTHONPATH", None)
                environment.pop("DYLD_LIBRARY_PATH", None)
                environment["PLLM_GKM_API_KEY"] = self._role_credentials[role]
                environment["PLLM_ROLE_EXPERIMENT_JSON"] = self._experiment.canonical_bytes().decode()
                if self._hf_cache_dir is not None:
                    environment["HF_HUB_CACHE"] = self._hf_cache_dir
            else:
                environment["PLLM_OFFSET_WORKER_API_KEY"] = self._role_credentials[role]
                environment["PLLM_OFFSET_EXPERIMENT_JSON"] = self._experiment.canonical_bytes().decode()
            return environment
        # Never inherit another role's credentials, including operator overrides.
        environment = {
            name: value for name, value in os.environ.items()
            if not (name.startswith("PLLM_") and (
                name.endswith(("_KEY", "_TOKEN", "_KEYS", "_KEYS_JSON"))
                or name in {"PLLM_ROLE_EXPERIMENT_JSON", "PLLM_OFFSET_EXPERIMENT_JSON"}
            ))
        }
        if role in {"boundary_a", "boundary_b"}:
            environment = {name: value for name, value in environment.items()
                           if name in {
                               "HOME", "PATH", "VIRTUAL_ENV", "PYTHONPATH", "TMPDIR", "LANG",
                               "SSL_CERT_FILE", "SSL_CERT_DIR", "DYLD_LIBRARY_PATH",
                               "HF_HOME", "HF_HUB_CACHE", "XDG_CACHE_HOME", "PYTHONUNBUFFERED",
                           }}
            if self._experiment is None:
                raise TopologyError("private boundary requires a bound Experiment")
            environment["PLLM_BOUNDARY_API_KEY"] = self._role_credentials[role]
            peer = "boundary_b" if role == "boundary_a" else "boundary_a"
            environment["PLLM_BOUNDARY_PEER_CREDENTIAL_DIGEST"] = hashlib.sha256(
                self._role_credentials[peer].encode()
            ).hexdigest()
            environment["PLLM_ROLE_EXPERIMENT_JSON"] = self._experiment.canonical_bytes().decode()
            if self._hf_cache_dir is not None:
                environment["HF_HUB_CACHE"] = self._hf_cache_dir
            return environment
        if self._experiment is not None:
            environment["PLLM_ROLE_EXPERIMENT_JSON"] = self._experiment.canonical_bytes().decode()
        if role == "inference":
            environment["PLLM_API_KEY"] = self._inference_key
            if self._push_key:
                environment["PLLM_PROVIDER_PUSH_API_KEY"] = self._push_key
            else:
                environment.pop("PLLM_PROVIDER_PUSH_API_KEY", None)
        else:
            environment.update(
                {
                    "PLLM_API_KEY": self._preparation_key,
                    "PLLM_INFERENCE_URL": self._inference_url,
                    "PLLM_PUSH_API_KEY": self._push_key,
                }
            )
        if self._telemetry_endpoint is not None:
            environment.update(
                {
                    "OTEL_EXPORTER_OTLP_ENDPOINT": self._telemetry_endpoint,
                    "OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_REQUEST": "",
                    "OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_SERVER_REQUEST": "",
                    "OTEL_METRIC_EXPORT_INTERVAL": "500",
                    "OTEL_EXPORTER_OTLP_HEADERS": f"x-pllm-otel-token={self._telemetry_token}",
                    "OTEL_SERVICE_NAME": f"pllm-{role}",
                    "PYTHONUNBUFFERED": "1",
                }
            )
        return environment

    def _spawn(self, role: str, command: list[str]) -> subprocess.Popen[Any]:
        with self._process_lock:
            # A new owner cannot inherit an earlier completed observation.
            self._retirement_snapshot = UNAVAILABLE
            try:
                previous = getattr(self, "_retirement_generation", 0)
                if previous is not None:
                    self._retirement_generation = previous + 1
            except BaseException:
                self._retirement_generation = None  # Sticky unavailable, never reuse an older generation.
            if self._stopping.is_set():
                raise TopologyError("local topology stopped during startup")
            supervised = getattr(self, "_supervised_role_group", False)
            graceful = getattr(self, "_local_graceful_stop", False)
            if (supervised or graceful) and role not in self._role_ids:
                raise TopologyError("local role is not admitted")
            if (supervised or graceful) and role in self._role_process_owners:
                raise TopologyError("local role process already owned")
            if (supervised or graceful) and (self._role_popen_factory is not UsagePopen
                               or UsagePopen.__new__ is not object.__new__):
                raise TopologyError("supervised roles require the existing exact UsagePopen owner")
            stdout: Any = None
            stderr: Any = None
            if self._log_dir is not None:
                self._log_dir.mkdir(parents=True, exist_ok=True)
                log = (self._log_dir / f"{role}.log").open("wb")
                self._logs[role] = log
                stdout = log
                stderr = subprocess.STDOUT
            environment = self._environment(role)
            metric_launch = None
            try:
                if getattr(self, "_privacy_mode", None) == "replicated_public":
                    self._replicated_metric_children.pop(role, None)
                    metric_launch = (self._role_urls.get(role), environment.get("PLLM_REPLICATED_API_KEY"),
                                     environment.get("PLLM_REPLICATED_PEER_TRANSPORT"))
            except Exception:
                pass  # Optional observation cannot interfere with child launch.
            reader = None
            options = {}
            if os.name == "posix" and getattr(self, "_privacy_mode", None) == "fss_public":
                from .fss_child_status import ENV, ROLES as FSS_ROLES, StatusReader

                if role in FSS_ROLES:
                    try:
                        reader = StatusReader(role, self.request_stop, self._observe_failure)
                        environment[ENV] = str(reader.child.fileno())
                        options["pass_fds"] = (reader.child.fileno(),)
                        self._child_source_status[role] = reader
                        reader.start()
                    except (OSError, RuntimeError):
                        if reader is not None:
                            reader.close()
                            self._child_source_status.pop(role, None)
                        reader = None
                        environment.pop(ENV, None)
                        options.clear()  # Diagnostics unavailable, never weaker guards.
            try:
                if supervised or graceful:
                    stop = None
                    if graceful:
                        from ._local_role_stop import ENV, LocalRoleStop

                        stop = _RoleStopOwner(LocalRoleStop())
                    raw = object.__new__(UsagePopen)
                    owner = _RoleProcessOwner(role, supervised, raw, stop)
                    self._role_process_owners[role] = owner
                    options["_owner"] = owner
                    options["_factory"] = self._role_popen_factory
                    if stop is not None:
                        fd, binding = stop.channel.child_launch()
                        environment[ENV] = f"{fd}:{binding.hex()}"
                        options["pass_fds"] = (*options.get("pass_fds", ()), fd)
                options["_supervised"] = supervised
                process = _spawn_role_process(command, environment=environment,
                                              stdout=stdout, stderr=stderr, **options)
                # Only a returned initializer establishes a usable Popen owner.
                # Interrupted/failed construction remains sticky UNKNOWN, even if
                # some of its fields later look like a dead process.
                if supervised or graceful:
                    self._ready_role_owners.add(role)
            except BaseException:
                if reader is not None:
                    try:
                        reader.close()
                    except BaseException:
                        pass  # Keep the reader owner and the initializer primary.
                    else:
                        self._child_source_status.pop(role, None)
                raise
            if graceful:
                owner.stop.channel.spawned()
            if reader is not None:
                reader.spawned()
            self._processes[role] = process
            try:
                if (metric_launch is not None and type(process) is UsagePopen
                        and all(type(value) is str and value for value in metric_launch)):
                    from .benchmark_replicated_diagnostics import _ChildBinding
                    self._replicated_metric_children[role] = _ChildBinding(process, *metric_launch)
            except Exception:
                # Popen is tracked independently. Discard any partial write.
                bindings = getattr(self, "_replicated_metric_children", None)
                if isinstance(bindings, dict):
                    dict.pop(bindings, role, None)
            from .benchmark_failure import ROLES
            if role in ROLES and role not in self._startup_breadcrumbs["spawned_roles"]:
                self._startup_breadcrumbs["spawned_roles"].append(role)
            return process

    def _redacted_tail(self, role: str) -> str:
        if self._log_dir is None:
            return ""
        path = self._log_dir / f"{role}.log"
        try:
            text = path.read_text(errors="replace")[-4000:]
        except OSError:
            return ""
        for secret in (
            self._inference_key,
            self._preparation_key,
            self._push_key,
            *self._role_credentials.values(),
            *self._peer_credentials.values(),
        ):
            if secret:
                text = text.replace(secret, "<redacted>")
        return re.sub(
            rf"{re.escape(self._credential_prefix)}_[A-Za-z0-9_-]+",
            "<redacted>",
            text,
        ).strip()

    def _wait(self, role: str, expected_role: str, url: str) -> None:
        process = self._processes[role]
        deadline = time.monotonic() + self._startup_timeout
        while time.monotonic() < deadline:
            if self._stopping.is_set():
                raise TopologyError("local topology stopped during startup")
            returncode = process.poll()
            if returncode is not None:
                detail = self._redacted_tail(role)
                suffix = f": {detail}" if detail else ""
                raise TopologyError(
                    f"local {role} service exited during startup ({returncode}){suffix}"
                )
            try:
                path = "/health" if role in {"boundary_a", "boundary_b"} else "/healthz"
                response = httpx.get(f"{url}{path}", timeout=0.5)
                if response.status_code == 200 and response.json().get("role") == expected_role:
                    return
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(0.1)
        raise TopologyError(f"local {role} service did not become ready before timeout")

    def _qualify_fss_decoder(self) -> None:
        """One bounded source owner before the independently importing role graph."""
        import shutil
        from pllm.deployment.resources import reserve_incremental_memory, reserve_incremental_disk
        from .benchmark_memory import admit_memory, benchmark_memory, host_memory, require_admission
        from .fss_source import resolve_client_source, load_role_source

        wall, cpu = time.perf_counter(), time.process_time()
        priced = retired = completed = False
        self._qualification_flags(priced=False, retired=False, completed=False)
        self._startup_step("qualification_metadata", "client")
        directory = Path(tempfile.gettempdir())  # Same device as native sources, guards and holder tapes.
        policy = {"backend": "native", "enforced_wan": self._memory_enforced_wan,
                  "memory_budget_bytes": self._memory_budget_bytes}

        def observe():
            return replace(host_memory(), disk_free=int(shutil.disk_usage(directory).free))

        def running():
            if self._stopping.is_set():
                raise TopologyError("local topology stopped during source qualification")

        try:
            running()
            def resolve(lifecycle):
                return resolve_client_source(self._experiment, lifecycle=lifecycle,
                                             on_failure=self._observe_failure)

            def price(source, pins, control):
                return _fss_qualification_price(self._experiment, source, pins, control,
                                               self._memory_safety_margin_percent)

            def produce(source, pins, custody, lifecycle):
                return load_role_source(self._experiment, expected_pins=pins, source=source,
                    cancelled=self._stopping.is_set, lifecycle=lifecycle,
                    on_failure=self._observe_failure, _custody=custody)

            def consume(loaded, source, pins):
                nonlocal priced
                if loaded.source is not source:
                    raise TopologyError("qualified FuseFSS source identity differs")
                self._startup_step("qualification_pricing", "client")
                report = benchmark_memory(self._experiment, fss_imported=loaded,
                    memory_safety_margin_percent=self._memory_safety_margin_percent, **policy)
                if report["estimate"]["fss_admission"]["source_pins"] != pins:
                    raise TopologyError("qualified FuseFSS source pins differ")
                priced = True
                self._qualification_flags(priced=True)
                return report["estimate"]

            estimate, source, pins = _funded_source_qualification(self, resolve=resolve, price=price,
                produce=produce, consume=consume, memory_budget_bytes=self._memory_budget_bytes,
                memory_safety_margin_percent=self._memory_safety_margin_percent)
            retired = True
            self._qualification_flags(retired=True)
            running()
            self._startup_step("graph_admission")
            report = admit_memory(estimate, observe(), **policy)
            report.update(admission_scope="complete_topology_before_children",
                full_topology_admitted=report["admitted"],
                reservation_scope="process_local_logical_memory_and_disk; not_filesystem_or_cross_process_quota")
            self._memory_admission = report
            require_admission(report)
            # Reserve the complete, internally priced graph after the temporary
            # qualification owner and its leases are gone. Runtime processes also
            # reserve their own owners; no speculative resident/cache credit.
            with ExitStack() as graph:
                required = report["candidates"]["native"]
                graph.enter_context(reserve_incremental_memory(required["required_host_bytes"]))
                disk = required["required_disk_bytes"] - (2 << 30)
                if disk:
                    graph.enter_context(reserve_incremental_disk(disk, directory=directory,
                                                               minimum_free_bytes=2 << 30))
                with self._process_lock:
                    running()
                    self._source_pins = pins
                    self._capacity_reservations = graph.pop_all()
                completed = True
                self._qualification_flags(completed=True)
        except BaseException:
            self._observe_failure()
            raise
        finally:
            with self._process_lock:
                retired = retired or self._startup_breadcrumbs.get("qualification", {}).get("retired", False)
            self._source_qualification = {
                "wall_seconds": time.perf_counter() - wall,
                "process_cpu_seconds": time.process_time() - cpu,
                "scope": "coordinator_source_import_native_pricing_and_admission_before_children",
                "included_in_cold_cpu": True, "native_program_priced": priced,
                "owner_retired": retired, "completed": completed,
            }
            if self._memory_admission is not None:
                self._memory_admission["source_qualification"] = dict(self._source_qualification)
                self._memory_admission["full_topology_admitted"] = completed

    def _prepare_source_work(self, controller: _OperatorController, *,
                             allowed_lengths: tuple[int, ...]) -> tuple[object, object]:
        """Bind a fresh topology before the trusted caller explicitly approves.

        Caller retains its already provisioned controller and calls approve with
        the returned (launch, parent), exact lengths and its chosen finite work.
        No issuer is opened or provisioned here. Even preparation failure leaves
        this topology opted in and unavailable to ordinary startup.
        """
        if type(self) is not LocalTopology or type(controller) is not _OperatorController:
            raise TopologyError("source work requires exact local topology and operator controller")
        if self._operator_source_work_pid != os.getpid():
            raise TopologyError("source work requires same-process topology")
        controller._process()  # Refuse fork inheritance before any topology lock.
        with self._process_lock:
            if (self._operator_source_work is not None or self._started or self._starting
                    or self._closed or self._stopping.is_set() or self._retirement_generation):
                raise TopologyError("source work requires a fresh unstarted topology")
            # Validated fresh-entry linearization, before parent/binding allocation.
            # No launch exists yet, so failure here needs no controller cleanup.
            self._operator_source_work = _SOURCE_WORK_PREPARING
            binding = _TopologySourceWork(self, os.getpid(), controller, object(), allowed_lengths)
            self._operator_source_work = binding
            experiment, canonical, numeric, profile = _source_work_declaration(self, allowed_lengths)
            binding = replace(binding, experiment=experiment, experiment_bytes=canonical,
                              numeric_profile=numeric, declared_profile=profile)
            self._operator_source_work = binding
            launch = None
            try:
                launch = controller.launch(binding.parent, binding.allowed_lengths)
                # Reserve custody before exposing the launch for approval.
                slot = _SourceWorkSeatSlot(controller)
                self._operator_source_work = replace(binding, launch=launch, seat_slot=slot, phase="pending")
                return launch, binding.parent
            except BaseException:
                # Keep opt-in sticky. Fall back to the fresh parent only if the
                # launch was never delivered; neither cleanup path allocates.
                self._operator_source_work = binding
                if launch is None:
                    controller._abandon_preparation(binding.parent)
                else:
                    controller._abandon_launch(launch, binding.parent)
                raise

    def _abandon_source_work_locked(self, binding: _TopologySourceWork) -> None:
        # Publish terminal opt-in before allocating the diagnostic binding.
        self._operator_source_work = _SOURCE_WORK_ABORTED
        try:
            self._operator_source_work = replace(binding, phase="aborted")
        finally:
            if binding.launch is not None:
                binding.controller._abandon_launch(binding.launch, binding.parent)

    def _abort_source_work(self) -> bool:
        """Abandon pending approval, not an already claimed/committed withdrawal.

        Returns false once issue has claimed its attempt. Stop remains observable
        but cannot interrupt SQLite or retroactively refund it. Opt-in is sticky.
        """
        binding = self._operator_source_work
        if (type(self) is not LocalTopology or type(binding) is not _TopologySourceWork
                or binding.topology is not self or binding.pid != os.getpid()):
            raise TopologyError("source work requires exact same-process topology binding")
        binding.controller._process()
        with self._process_lock:
            binding = self._operator_source_work
            if type(binding) is not _TopologySourceWork or binding.phase not in ("preparing", "pending"):
                return False
            self._abandon_source_work_locked(binding)
            return True

    @contextmanager
    def _source_work_approval(self, controller: _OperatorController, *,
                              allowed_lengths: tuple[int, ...]):
        """Structured private approval lifetime; exceptions/escape abandon pending.

        Accept must occur inside this scope. An exception after accept cannot undo
        its debit. Trusted code must not leak approval to concurrent consumers.
        """
        prepared = None
        try:
            prepared = self._prepare_source_work(controller, allowed_lengths=allowed_lengths)
            yield prepared
        finally:
            binding = self._operator_source_work
            if (prepared is not None and type(binding) is _TopologySourceWork
                    and binding.topology is self and binding.pid == os.getpid()
                    and binding.launch is prepared[0] and binding.parent is prepared[1]):
                self._abort_source_work()

    def _accept_source_work(self, approval: object, *, chosen_work: int) -> None:
        """Issue and retire one exact approved debit in private topology custody.

        Any attempt is terminal, including ambiguous COMMIT or seat delivery.
        Work count alone is never authority; the controller checks its approval
        registry and retires its genuine one-use seat. No refund path exists.
        """
        if type(self) is not LocalTopology:
            raise TopologyError("source work requires exact local topology")
        binding = self._operator_source_work
        if (type(binding) is not _TopologySourceWork or binding.topology is not self
                or binding.pid != os.getpid()):
            raise TopologyError("source work requires exact same-process topology binding")
        binding.controller._process()
        with self._process_lock:
            if (self._operator_source_work is not binding or binding.phase != "pending"
                    or self._started or self._starting or self._closed
                    or self._retirement_generation):
                raise TopologyError("source work handoff unavailable")
            try:
                experiment, canonical, numeric, profile = _source_work_declaration(self, binding.allowed_lengths)
                if (experiment is not binding.experiment or canonical != binding.experiment_bytes
                        or numeric != binding.numeric_profile or profile != binding.declared_profile):
                    raise TopologyError("source work declaration changed after approval binding")
                with self._operator_source_work_lock:
                    if self._stopping.is_set():
                        raise TopologyError("source work stopped before issue claim")
                    attempted = replace(binding, phase="attempted", chosen_work=chosen_work)
                    slot = attempted.seat_slot
                    slot._owner = attempted
                    self._operator_source_work = attempted  # Issue linearization, before SQL.
            except BaseException:
                self._abandon_source_work_locked(binding)
                raise
        binding = attempted
        # No topology/stop lock spans SQLite. Stop after claim cannot undo SQL.
        try:
            binding.controller._issue_into(slot, binding, approval)
        finally:
            try:
                retired = binding.controller._retire_slot(slot, binding)
            finally:
                binding.controller._abandon_launch(binding.launch, binding.parent)
        if not retired:
            raise TopologyError("source work seat unavailable for retirement")
        # The validated choice is diagnostic only; retirement delivers no work.
        with self._process_lock:
            self._operator_source_work = replace(binding, phase="consumed", consumed_work=chosen_work,
                                                 seat_slot=None)

    def start(self) -> LocalTopology:
        with self._process_lock:
            if self._started or self._starting or self._closed:
                raise TopologyError("local topology cannot be started again")
            self._starting = True
        try:
            if getattr(self, "_operator_source_work", None) is not None:
                # No funded source ingress exists yet. Pending, failed and
                # consumed handoffs all fail before any source observation.
                # Existing rollback closes topology owners, never this debit.
                raise TopologyError("operator source work funded ingress is unavailable")
            self._startup_step("source_inspection")
            from pllm.profiles import _fss_policy

            if (self._privacy_mode == "fss_public"
                    and _fss_policy(self._experiment.pipeline).capacity == "decoder"):
                self._qualify_fss_decoder()
            elif self._privacy_mode in {"gkm_public", "replicated_public", "fss_public"}:
                # Source/numerical admission must precede ordinary model lowering,
                # tensor import and process creation, including bare SDK launch.
                if self._privacy_mode == "fss_public":
                    from .fss_source import admit_source
                elif self._privacy_mode == "replicated_public":
                    from .replicated_source import admit_source
                else:
                    from .delegated_source import admit_source
                from .benchmark_memory import estimate_memory, admit_memory, host_memory

                source = admit_source(self._experiment)
                budget = self._experiment.budget
                if self._privacy_mode == "replicated_public":
                    from .benchmark_memory import _admitted_replicated_memory

                    estimate = _admitted_replicated_memory(self._experiment, source,
                        max_input_tokens=budget.max_input_tokens,
                        max_output_tokens=budget.max_new_tokens,
                        memory_safety_margin_percent=self._memory_safety_margin_percent)
                    admission = admit_memory(estimate, host_memory(), backend="native",
                        enforced_wan=self._memory_enforced_wan,
                        memory_budget_bytes=self._memory_budget_bytes)
                else:
                    config = json.loads(source.config_bytes) if self._privacy_mode == "fss_public" else source.config
                    estimate = estimate_memory(config, self._experiment.pipeline,
                        max_input_tokens=budget.max_input_tokens,
                        max_output_tokens=budget.max_new_tokens,
                        **({"experiment": self._experiment} if self._privacy_mode == "fss_public" else {}))
                    admission = admit_memory(estimate, host_memory(), backend="native")
                self._memory_admission = admission
                if not admission["admitted"]:
                    error = TopologyError("complete topology exceeds safe memory admission")
                    # Only bounded scalar fields from this admission's observation;
                    # never resample the host or serialize reasons/source metadata.
                    scalars = {
                        "native.required_host_bytes": admission["candidates"]["native"]["required_host_bytes"],
                        "host.admission_budget_bytes": admission["host"]["admission_budget_bytes"],
                        "native.required_disk_bytes": admission["candidates"]["native"]["required_disk_bytes"],
                        "host.disk_free": admission["host"]["disk_free"],
                        "host.available": admission["host"]["available"],
                        "host.reserve_bytes": admission["host"]["reserve_bytes"],
                    }
                    note = {key: value if type(value) is int and 0 <= value < (1 << 64) else None
                            for key, value in scalars.items()}
                    pressure = admission["host"]["pressure"]
                    note["pressure"] = pressure if pressure in {"normal", "warning", "critical"} else None
                    error.add_note(json.dumps(note, ensure_ascii=True, separators=(",", ":")))
                    raise error
                if self._privacy_mode == "fss_public":
                    self._source_pins = dict(source.snapshot_pins)
                del source
            elif self._role_ids and self._model.kind == "huggingface" and Path(self._model.source).is_absolute():
                # Ordinary roles load their own checkpoints. Reject vanished local
                # sources before spawning, without importing weights in the parent.
                from pllm.model_loader import _require_local_hf_config

                _require_local_hf_config(Path(self._model.source))
            if self._model.kind == "tiny":
                from pllm.model_loader import resolve_model

                resolved = resolve_model(self._model, cache_dir=self._hf_cache_dir)
                if resolved.path is None:
                    raise TopologyError("tiny model did not produce a local source")
                if not self._private_boundary:
                    self._model = Model.path(
                        str(resolved.path),
                        model_id=self._model_id,
                    )
                # Coupled boundary workers independently resolve the Experiment's
                # original source. Preserve its kind at both prepared roles too:
                # rewriting tiny -> path would change the verified source lock.
            if not self._role_ids:
                if self._experiment is None:
                    raise TopologyError("client-only execution requires a bound Experiment")
                from pllm.model_loader import resolve_model
                from .transformer_engine import MaskedTransformerEngine

                engine = MaskedTransformerEngine(
                    threads=self._engine_threads,
                    weight_bits=self._weight_bits,
                    activation_bits=self._activation_bits,
                    public_equalization_digest=self._public_equalization_digest,
                    remote_output_head=self._remote_output_head,
                    client_prefix_layers=self._client_prefix_layers,
                )

                def load() -> None:
                    source = resolve_model(self._model, cache_dir=self._hf_cache_dir)
                    asyncio.run(engine.load(source.manifest))

                # Model import includes async native stage loading. Keep the
                # supervisor usable from both sync CLI and async app factories.
                with ThreadPoolExecutor(max_workers=1) as loader:
                    loader.submit(load).result()
                if self._model_id not in engine.models:
                    raise TopologyError("client-owned model identity differs from Experiment")
                self._local_engine = engine
                with self._process_lock:
                    if self._closed or self._stopping.is_set():
                        raise TopologyError("local topology stopped during startup")
                    self._started = True
                    self._starting = False
                    self._startup_breadcrumbs.update(phase="ready", role=None)
                return self
            if self._privacy_mode != "gkm_public" and set(self._role_ids) == {"worker_a", "worker_b"} and (
                self._model.kind != "huggingface" or not Path(self._model.source).is_dir()
            ):
                from pllm.model_loader import resolve_model

                source = resolve_model(self._model, cache_dir=self._hf_cache_dir)
                if source.path is None:
                    raise TopologyError(
                        "offset worker source did not resolve to a local checkpoint"
                    )
                self._model = Model.path(str(source.path), model_id=self._model_id)
            excluded = set(self._reserved_ports)
            ports: dict[str, int] = {}
            for role in self._role_ids:
                port = self._free_port(excluded)
                excluded.add(port)
                ports[role] = port
            self._role_urls = {role: f"http://127.0.0.1:{port}" for role, port in ports.items()}
            self._inference_url = self._role_urls.get("inference", "")
            self._preparation_url = self._role_urls.get("preparation", "")
            used: set[str] = set()
            self._role_credentials = {role: self._credential(used) for role in self._role_ids}
            if self._privacy_mode in {"replicated_public", "fss_public"}:
                self._peer_credentials = {(sender, receiver): self._credential(used)
                    for sender in self._role_ids for receiver in self._role_ids if sender != receiver}
            self._inference_key = self._role_credentials.get("inference", "")
            self._preparation_key = self._role_credentials.get("preparation", "")
            self._push_key = self._credential(used) if "preparation" in self._role_ids else ""
            commands = self._commands(ports)
            for role in self._role_ids:
                self._startup_step("role_startup", role)
                if self._progress is not None:
                    self._progress(role)
                self._spawn(role, commands[role])
                expected = (
                    "trusted-preparation"
                    if role == "preparation"
                    else (role if self._privacy_mode == "fss_public"
                          else "replicated-worker" if self._privacy_mode == "replicated_public"
                          else "delegation-worker" if self._privacy_mode == "gkm_public"
                          else role if role in {"boundary_a", "boundary_b"}
                          else "offset-worker" if role in {"worker_a", "worker_b"} else "inference")
                )
                self._wait(role, expected, self._role_urls[role])
                from .benchmark_failure import ROLES
                with self._process_lock:
                    if role in ROLES and role not in self._startup_breadcrumbs["ready_roles"]:
                        self._startup_breadcrumbs["ready_roles"].append(role)
            with self._process_lock:
                if self._closed or self._stopping.is_set():
                    raise TopologyError("local topology stopped during startup")
                self._started = True
                self._starting = False
                self._startup_breadcrumbs.update(phase="ready", role=None)
            return self
        except BaseException:
            try:
                self._observe_failure()
            except BaseException:
                pass  # Diagnostics cannot replace the startup primary or rollback.
            try:
                self.close()
            except BaseException:
                pass  # Failed cleanup retains its existing owners and charges.
            raise
        finally:
            with self._process_lock:
                self._starting = False

    def is_healthy(self) -> bool:
        if not self._started or self._closed:
            return False
        if not self._role_ids:
            return self._local_engine is not None and self._model_id in self._local_engine.models
        expected_roles = {
            "inference": "inference",
            "preparation": "trusted-preparation",
            "worker_a": "offset-worker",
            "worker_b": "offset-worker",
            "boundary_a": "boundary_a",
            "boundary_b": "boundary_b",
        }
        if self._privacy_mode == "gkm_public":
            expected_roles.update(worker_a="delegation-worker", worker_b="delegation-worker")
        if self._privacy_mode == "replicated_public":
            expected_roles.update({role: "replicated-worker" for role in self._role_ids})
        if self._privacy_mode == "fss_public":
            expected_roles.update({role: role for role in self._role_ids})
        for status in self.statuses:
            if not status.running:
                return False
            try:
                path = "/health" if status.role in {"boundary_a", "boundary_b"} else "/healthz"
                response = httpx.get(f"{status.url}{path}", timeout=0.5)
                if (
                    response.status_code != 200
                    or response.json().get("role") != expected_roles[status.role]
                ):
                    return False
            except (httpx.HTTPError, ValueError):
                return False
        return True

    @staticmethod
    def _reject_overrides(overrides: dict[str, Any], forbidden: set[str]) -> None:
        conflict = sorted(set(overrides) & forbidden)
        if conflict:
            raise TopologyError(f"local topology routing cannot be overridden: {conflict}")

    def client(self, **overrides: Any) -> Any:
        if not self.is_healthy():
            raise TopologyError("local topology is not healthy")
        self._reject_overrides(
            overrides,
            {
                "base_url",
                "api_key",
                "model",
                "default_model",
                "preparation_base_url",
                "preparation_api_key",
                "correlation_mode",
                "experiment",
                "http_client",
                "preparation_http_client",
                "role_connections",
                "boundary_urls",
                "boundary_api_keys",
            },
        )
        from pllm.runtime.client import OpenAI

        if not self._role_ids:
            return OpenAI(
                default_model=self._model_id,
                experiment=self._experiment,
                local_engine=self._local_engine,
                _automatic=False,
                **overrides,
            )
        if set(self._role_ids) in ({"worker_a", "worker_b"}, {"worker_a", "worker_b", "worker_c"},
                                  {"worker_a", "worker_b", "dealer"}):
            if not overrides:
                return role_client(self._experiment, self.worker_connections())
            return OpenAI(
                default_model=self._model_id,
                experiment=self._experiment,
                role_connections=self.worker_connections(),
                _automatic=False,
                **overrides,
            )
        options: dict[str, Any] = {
            "base_url": self._inference_url,
            "api_key": self._inference_key,
            "default_model": self._model_id,
            "correlation_mode": self._correlation_mode,
            "experiment": self._experiment,
            "_automatic": False,
        }
        if self._requires_preparation:
            options.update(
                {
                    "preparation_base_url": self._preparation_url,
                    "preparation_api_key": self._preparation_key,
                }
            )
        return OpenAI(**options, **self._boundary_options(), **overrides)

    def gateway_app(self, *, local_api_key: str, **overrides: Any) -> Any:
        if not self.is_healthy():
            raise TopologyError("local topology is not healthy")
        if type(local_api_key) is not str or not local_api_key:
            raise TopologyError("local gateway API key must be a nonempty string")
        self._reject_overrides(
            overrides,
            {
                "remote_base_url",
                "remote_api_key",
                "preparation_base_url",
                "preparation_api_key",
                "default_model",
                "correlation_mode",
                "experiment",
                "client",
                "http_client",
                "preparation_http_client",
                "role_connections",
                "boundary_urls",
                "boundary_api_keys",
                "local_api_key",
            },
        )
        from pllm.runtime.sidecar import create_sidecar_app

        if not self._role_ids:
            return create_sidecar_app(
                local_api_key=local_api_key,
                default_model=self._model_id,
                experiment=self._experiment,
                local_engine=self._local_engine,
                **overrides,
            )
        if set(self._role_ids) in ({"worker_a", "worker_b"}, {"worker_a", "worker_b", "worker_c"},
                                  {"worker_a", "worker_b", "dealer"}):
            return create_sidecar_app(
                local_api_key=local_api_key,
                default_model=self._model_id,
                experiment=self._experiment,
                role_connections=self.worker_connections(),
                **overrides,
            )
        options: dict[str, Any] = {
            "remote_base_url": self._inference_url,
            "remote_api_key": self._inference_key,
            "default_model": self._model_id,
            "correlation_mode": self._correlation_mode,
            "experiment": self._experiment,
            "local_api_key": local_api_key,
        }
        if self._requires_preparation:
            options.update(
                {
                    "preparation_base_url": self._preparation_url,
                    "preparation_api_key": self._preparation_key,
                }
            )
        return create_sidecar_app(**options, **self._boundary_options(), **overrides)

    @staticmethod
    def _stop_all(processes: Iterable[subprocess.Popen[Any]], *,
                  _owners: Iterable[_RoleProcessOwner] = (), _observe=None) -> None:
        _stop_role_processes(processes, _owners=_owners, _observe=_observe)

    def close(self) -> None:
        self.request_stop()
        # The pressure guard, startup rollback and foreground caller can all
        # arrive here. One owner signals/reaps; other callers wait for retirement.
        error: BaseException | None = None
        observation = None
        generation = None

        def observe(process, returncode, kind):
            if observation is not None:
                try:
                    observation.record(id(process), returncode, kind)
                except BaseException:
                    observation.failed = True

        def terminal(process):
            returncode = process.poll()
            observe(process, returncode, "poll")
            return returncode is not None

        try:
            with defer_termination_signals():
                try:
                    with self._close_lock:
                        self._retirement_snapshot = UNAVAILABLE
                        try:
                            with self._process_lock:
                                try:
                                    previous = getattr(self, "_retirement_generation", 0)
                                    if previous is not None:
                                        self._retirement_generation = previous + 1
                                        generation = self._retirement_generation
                                except BaseException:
                                    self._retirement_generation = None
                                try:
                                    observation = Observation(self._role_ids, self._processes,
                                        self._role_process_owners, self._ready_role_owners)
                                except BaseException:
                                    observation = None
                                processes = dict(self._processes)
                                owners = tuple(getattr(self, "_role_process_owners", {}).values())
                                unresolved = tuple(owner for owner in owners
                                                   if owner.role not in self._ready_role_owners)
                                # Pending publication and published dictionaries retain the SAME
                                # raw objects. Deduplicate by object identity, never by PID.
                                ordered = []
                                seen = set()
                                for role in reversed(self._role_ids):
                                    owner = getattr(self, "_role_process_owners", {}).get(role)
                                    candidates = (processes.get(role),
                                                  owner.process if owner is not None
                                                  and owner.role in self._ready_role_owners else None)
                                    for process in candidates:
                                        if process is not None and id(process) not in seen:
                                            ordered.append(process)
                                            seen.add(id(process))
                            if (self._closed and not unresolved
                                    and all(terminal(process) for process in ordered)):
                                if self._capacity_reservations is not None:
                                    self._capacity_reservations.close()
                                    self._capacity_reservations = None
                                return
                            self._closed = True
                            if self._stop_all is LocalTopology._stop_all:
                                self._stop_all(ordered, _owners=owners, _observe=observe)
                            elif any(owner.supervised for owner in owners):
                                self._stop_all(ordered, _owners=owners)
                            else:
                                self._stop_all(ordered)
                            if unresolved:
                                # Never poll/wait a partially initialized object, or infer
                                # no physical child from missing pid/locks/_child_created.
                                raise TopologyError("local role construction unresolved; custody retained")
                        except BaseException as exc:
                            if error is None:
                                error = exc
                        try:
                            with self._process_lock:
                                readers = tuple(getattr(self, "_child_source_status", {}).items())
                        except BaseException as exc:
                            if error is None:
                                error = exc
                        else:
                            for role, reader in readers:
                                try:
                                    reader.close()
                                    with self._process_lock:
                                        if self._child_source_status.get(role) is reader:
                                            del self._child_source_status[role]
                                except BaseException as exc:
                                    if error is None:
                                        error = exc
                        try:
                            for log in self._logs.values():
                                try:
                                    if not log.closed:
                                        log.close()
                                except BaseException as exc:
                                    if error is None:
                                        error = exc
                                    # Logs already remain owned by the existing map.
                        except BaseException as exc:
                            if error is None:
                                error = exc
                            # Collection/iteration failed. Do not resume an unknown
                            # iterator; independent engine cleanup still follows.
                        if self._local_engine is not None:
                            try:
                                self._local_engine.models.clear()
                            except BaseException as exc:
                                if error is None:
                                    error = exc
                            else:
                                self._local_engine = None
                        self._inference_key = ""
                        self._preparation_key = ""
                        self._push_key = ""
                        self._role_credentials.clear()
                        getattr(self, "_replicated_metric_children", {}).clear()
                        self._peer_credentials.clear()
                        self._source_pins = None
                        # Secondary finalizer failures are not permission to refund.
                        if error is None and self._capacity_reservations is not None:
                            self._capacity_reservations.close()
                            self._capacity_reservations = None
                except BaseException as exc:
                    # Record body failures (including reservation/fast-path
                    # failures) before deferred signal forwarding can raise.
                    if error is None:
                        error = exc
        except BaseException as exc:
            # Includes deferred signal forwarding on scope exit. Raise only after
            # leaving this handler, without linking a secondary into the primary.
            if error is None:
                error = exc
        finally:
            # Deferred signal forwarding is part of the actual close outcome.
            # A delayed finalizer must not overwrite a newer close/spawn snapshot.
            try:
                with self._close_lock:
                    if error is not None:
                        self._retirement_close_error = True
                    with self._process_lock:
                        if generation is not None and generation == self._retirement_generation:
                            if observation is not None and getattr(self, "_local_graceful_stop", False):
                                for owner in self._role_process_owners.values():
                                    observation.record_graceful(
                                        id(owner.process), owner.stop is not None and owner.stop.graceful is True)
                            self._retirement_snapshot = (UNAVAILABLE if observation is None else
                                observation.finish("error" if getattr(self, "_retirement_close_error", False)
                                                   else "completed"))
            except BaseException:
                # The initial unavailable snapshot stands on diagnostic failure.
                # Never write outside the lock over a newer generation's result.
                pass
        if error is not None:
            raise error

    def __enter__(self) -> LocalTopology:
        if self._started and not self._closed:
            return self
        return self.start()

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        if _value is None:
            self.close()
        else:
            try:
                self.close()
            except BaseException:
                pass  # Returning None preserves the body primary unchanged.


def build_roles(
    model: Model | Pipeline | Experiment | str,
    *,
    model_id: str | None = None,
    engine_threads: int | None = None,
    weight_bits: int | None = None,
    activation_bits: int | None = None,
    correlation_mode: str = "bfv",
    tenseal_path: str | None = None,
    hf_cache_dir: str | None = None,
    reserved_ports: Iterable[int] = (),
    rendezvous_capacity: int = 262_144,
    rendezvous_max_bytes: int = 2_147_483_648,
    log_dir: str | Path | None = None,
    telemetry_endpoint: str | None = None,
    telemetry_token: str | None = None,
    credential_prefix: str = "local",
    startup_timeout: float = 300.0,
    progress: Callable[[str], None] | None = None,
    docker: bool = False,
    docker_image: str | None = None,
    docker_network=None,
    wan=None,
    memory_limits: dict[str, int] | None = None,
    memory_budget_bytes: int | None = None,
    memory_safety_margin_percent: int = 25,
    _local_graceful_stop: bool = False,
) -> LocalTopology:
    from pllm._decoder_admission import require_decoder_experiment, require_decoder_pipeline

    if isinstance(model, Experiment):
        require_decoder_experiment(model)
    elif isinstance(model, Pipeline):
        require_decoder_pipeline(model)
    if type(docker) is not bool:
        raise TypeError("docker must be a boolean")
    if (type(_local_graceful_stop) is not bool or _local_graceful_stop
            and (docker or wan is not None or os.name != "posix")):
        raise ValueError("local graceful stop requires native local FuseFSS")
    if wan is not None:
        from pllm.deployment import WanConditions
        if type(wan) is not WanConditions:
            raise TypeError("wan must be WanConditions")
    if docker_image is not None and not docker:
        raise ValueError("docker_image requires docker=True")
    if docker_network is not None and not docker:
        if wan is None:
            raise ValueError("link conditions require Docker or enforced native WAN")
        from .native_wan import validate_native_link
        validate_native_link(docker_network)
    experiment = model if isinstance(model, Experiment) else None
    pipeline: Pipeline | None = None
    if experiment is not None:
        if experiment.deployment.kind == "network":
            raise TopologyError("network deployment requires open_execution live admission")
        experiment.resolve()
        pipeline = experiment.pipeline
    elif isinstance(model, Pipeline):
        pipeline = model
    from pllm.profiles import RuntimeComposition, resolve_runtime_composition

    runtime_options = RuntimeComposition(
        "public", "guarded", True, "bfv", "masked_transformer_v1", None
    )
    if pipeline is not None:
        resolved_options = resolve_runtime_composition(pipeline)
        if resolved_options is None:
            raise ValueError("local topology does not support this component composition")
        runtime_options = resolved_options
        for name, explicit, selected in (
            ("weight_bits", weight_bits, runtime_options.weight_bits),
            ("activation_bits", activation_bits, runtime_options.activation_bits),
        ):
            if explicit is not None and explicit != selected:
                raise ValueError(f"{name} conflicts with the pipeline quantization")
        kernels = pipeline.components.get("kernels")
        if kernels is not None and kernels.component == "pllm/cpu":
            configured_threads = kernels.params.get("threads")
            if engine_threads is None:
                engine_threads = configured_threads
            elif configured_threads is not None and engine_threads != configured_threads:
                raise ValueError("engine_threads conflicts with the pipeline kernel component")
        model = pipeline.model
    from pllm.roles.topology import graph_for_runtime

    role_ids = tuple(
        role.id for role in graph_for_runtime(runtime_options).roles if role.id != "client"
    )
    if getattr(runtime_options, "private_boundary", False) and set(role_ids) == {
        "inference", "preparation", "boundary_a", "boundary_b",
    }:
        role_ids = ("inference", "preparation", "boundary_a", "boundary_b")
    if memory_limits is not None and (
        type(memory_limits) is not dict or set(memory_limits) != set(role_ids)
        or any(type(value) is not int or value < 64 << 20 for value in memory_limits.values())
    ):
        raise ValueError("memory limits must cover each provider role with at least 64 MiB")
    if set(role_ids) not in (
        set(),
        {"inference"},
        {"inference", "preparation"},
        {"worker_a", "worker_b"},
        {"worker_a", "worker_b", "worker_c"},
        {"worker_a", "worker_b", "dealer"},
        {"inference", "preparation", "boundary_a", "boundary_b"},
    ):
        raise ValueError("role graph requires an unavailable local role implementation")
    if getattr(runtime_options, "private_boundary", False):
        if experiment is None:
            raise TopologyError("private boundary requires a bound Experiment")
        if set(role_ids) != {"inference", "preparation", "boundary_a", "boundary_b"}:
            raise TopologyError("private boundary requires its exact five-role graph")
        if docker:
            raise TopologyError("UNSUPPORTED_NETWORK_GRAPH: private boundary requires native children")
    elif {"boundary_a", "boundary_b"} & set(role_ids):
        raise TopologyError("private boundary roles require explicit coupled-boundary selection")
    if type(model) is str:
        model = Model(model)
    if not isinstance(model, Model):
        raise TypeError("model must be a Model, Pipeline, Experiment, or source string")
    if model.kind not in {"huggingface", "safetensors", "vllm", "mlx", "mlx-lm", "tiny"}:
        raise ValueError(f"local topology does not support model kind {model.kind!r}")
    from pllm.model_loader import expected_model_id

    resolved_id = model_id if model_id is not None else expected_model_id(model)
    if experiment is not None and resolved_id != experiment.resolve().model:
        raise ValueError("model_id conflicts with the Experiment model")
    if (
        type(resolved_id) is not str
        or not resolved_id
        or len(resolved_id) > 512
        or any(ord(character) < 32 for character in resolved_id)
    ):
        raise ValueError("model_id must be a nonempty printable string of at most 512 characters")
    if engine_threads is not None and (type(engine_threads) is not int or engine_threads <= 0):
        raise ValueError("engine_threads must be a positive integer")
    if weight_bits is None:
        weight_bits = runtime_options.weight_bits
    if activation_bits is None:
        activation_bits = runtime_options.activation_bits
    if runtime_options.client_runtime == "compiled_fss_v1":
        if (experiment is None or docker or tenseal_path is not None
                or weight_bits != 50 or activation_bits != 50 or engine_threads != 1):
            raise TopologyError("FuseFSS requires its bounded native CPU Experiment and separate dealer")
    elif runtime_options.client_runtime == "compiled_replicated_v1":
        if (experiment is None or docker or tenseal_path is not None
                or weight_bits != 64 or activation_bits != 64 or engine_threads != 1):
            raise TopologyError("replicated execution requires its bounded native CPU Experiment")
    elif runtime_options.client_runtime == "compiled_gkm_v1":
        if (experiment is None or docker or tenseal_path is not None
                or weight_bits != 16 or activation_bits != 64 or engine_threads != 1):
            raise TopologyError("GKM requires its bounded Experiment and native CPU role owners")
    elif weight_bits not in {4, 8} or activation_bits not in {4, 8}:
        raise ValueError("weight_bits and activation_bits must be 4 or 8")
    if correlation_mode not in {"bfv", "local-test"}:
        raise ValueError("correlation_mode must be bfv or local-test")
    reserved = tuple(reserved_ports)
    if any(type(port) is not int or not 1 <= port <= 65535 for port in reserved):
        raise ValueError("reserved_ports must contain valid TCP ports")
    if len(set(reserved)) != len(reserved):
        raise ValueError("reserved_ports must be unique")
    if type(rendezvous_capacity) is not int or rendezvous_capacity <= 0:
        raise ValueError("rendezvous_capacity must be a positive integer")
    if type(rendezvous_max_bytes) is not int or rendezvous_max_bytes <= 0:
        raise ValueError("rendezvous_max_bytes must be a positive integer")
    if (
        not isinstance(startup_timeout, (int, float))
        or isinstance(startup_timeout, bool)
        or not math.isfinite(startup_timeout)
        or startup_timeout <= 0
    ):
        raise ValueError("startup_timeout must be finite and positive")
    if re.fullmatch(r"[A-Za-z0-9_-]{1,24}", credential_prefix) is None:
        raise ValueError("credential_prefix is invalid")
    if (telemetry_endpoint is None) != (telemetry_token is None):
        raise ValueError("telemetry endpoint and token must be supplied together")
    for name, value in (("tenseal_path", tenseal_path), ("hf_cache_dir", hf_cache_dir)):
        if value is not None and (type(value) is not str or not value):
            raise ValueError(f"{name} must be a nonempty string")
    if telemetry_endpoint is not None:
        if (
            type(telemetry_endpoint) is not str
            or type(telemetry_token) is not str
            or not telemetry_token
        ):
            raise ValueError("telemetry endpoint and token must be nonempty strings")
        endpoint = urlsplit(telemetry_endpoint)
        try:
            endpoint_port = endpoint.port
        except ValueError as exc:
            raise ValueError("telemetry endpoint has an invalid port") from exc
        if (
            endpoint.scheme not in {"http", "https"}
            or endpoint.hostname is None
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.path not in {"", "/"}
            or endpoint.query
            or endpoint.fragment
            or endpoint_port is not None
            and not 1 <= endpoint_port <= 65535
        ):
            raise ValueError("telemetry endpoint must be an HTTP(S) URL without credentials")
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable")
    topology_type = LocalTopology
    extra = {}
    if _local_graceful_stop:
        extra["_local_graceful_stop"] = True
    if docker:
        from .docker_roles import DockerTopology
        topology_type = DockerTopology
        extra["docker_image"] = docker_image
        extra["docker_network"] = docker_network
        extra["wan"] = wan
        extra["memory_limits"] = memory_limits
    elif wan is not None:
        from .native_wan import NativeWanTopology
        topology_type = NativeWanTopology
        extra["wan"] = wan
        extra["link_conditions"] = docker_network
    return topology_type(
        model,
        memory_budget_bytes=memory_budget_bytes,
        memory_safety_margin_percent=memory_safety_margin_percent,
        memory_enforced_wan=wan is not None,
        model_id=resolved_id,
        experiment=experiment,
        engine_threads=engine_threads,
        weight_bits=weight_bits,
        activation_bits=activation_bits,
        correlation_mode=correlation_mode,
        privacy_mode=runtime_options.privacy_mode,
        proprietary_protocol=runtime_options.proprietary_protocol,
        role_ids=role_ids,
        requires_preparation=runtime_options.requires_preparation,
        guard_max_rows_per_request=runtime_options.guard_max_rows_per_request,
        guard_max_rows_per_owner_stage=runtime_options.guard_max_rows_per_owner_stage,
        guard_max_requests_per_minute=runtime_options.guard_max_requests_per_minute,
        guard_output_dither=runtime_options.output_dither_bound,
        verification_component=runtime_options.verification_component,
        verification_target_failure_bits=runtime_options.verification_target_failure_bits,
        public_equalization_digest=runtime_options.public_equalization_digest,
        remote_output_head=runtime_options.remote_output_head,
        private_boundary=getattr(runtime_options, "private_boundary", False),
        client_prefix_layers=runtime_options.client_prefix_layers,
        client_linear_roles=runtime_options.client_linear_roles,
        client_linear_layer_roles=runtime_options.client_linear_layer_roles,
        tenseal_path=tenseal_path,
        hf_cache_dir=hf_cache_dir,
        reserved_ports=reserved,
        rendezvous_capacity=rendezvous_capacity,
        rendezvous_max_bytes=rendezvous_max_bytes,
        log_dir=None if log_dir is None else Path(log_dir),
        telemetry_endpoint=telemetry_endpoint,
        telemetry_token=telemetry_token,
        credential_prefix=credential_prefix,
        startup_timeout=float(startup_timeout),
        progress=progress,
        **extra,
    )


def serve_local(
    model: Model | Pipeline | Experiment | str,
    *,
    model_id: str | None = None,
    engine_threads: int | None = None,
    weight_bits: int | None = None,
    activation_bits: int | None = None,
    correlation_mode: str = "bfv",
    tenseal_path: str | None = None,
    hf_cache_dir: str | None = None,
    reserved_ports: Iterable[int] = (),
    rendezvous_capacity: int = 262_144,
    rendezvous_max_bytes: int = 2_147_483_648,
    log_dir: str | Path | None = None,
    telemetry_endpoint: str | None = None,
    telemetry_token: str | None = None,
    credential_prefix: str = "local",
    startup_timeout: float = 300.0,
    progress: Callable[[str], None] | None = None,
) -> LocalTopology:
    return build_roles(
        model,
        model_id=model_id,
        engine_threads=engine_threads,
        weight_bits=weight_bits,
        activation_bits=activation_bits,
        correlation_mode=correlation_mode,
        tenseal_path=tenseal_path,
        hf_cache_dir=hf_cache_dir,
        reserved_ports=reserved_ports,
        rendezvous_capacity=rendezvous_capacity,
        rendezvous_max_bytes=rendezvous_max_bytes,
        log_dir=log_dir,
        telemetry_endpoint=telemetry_endpoint,
        telemetry_token=telemetry_token,
        credential_prefix=credential_prefix,
        startup_timeout=startup_timeout,
        progress=progress,
    ).start()


__all__ = [
    "LocalTopology",
    "RoleStatus",
    "TopologyError",
    "build_roles",
    "serve_local",
]
