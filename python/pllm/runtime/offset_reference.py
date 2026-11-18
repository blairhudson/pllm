"""Bounded two-worker offset comparator for compiled public decoders.

Each worker evaluates one fresh modular input share with the existing native
stage kernel. References may run in-process or over co-located loopback HTTP;
their body counts and stage times are not full wire or independent-operator
measurements.
"""

from __future__ import annotations

import json
import secrets
import threading
import contextvars
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import prod
from typing import Callable
from urllib.parse import quote

import httpx
import numpy as np

from pllm.configuration import Pipeline
from pllm.modeling import DecoderContinuationSchedule
from pllm.roles import two_online_reference_graph
from pllm.runtime.model_binding import CompiledRuntimeModel
from pllm.runtime.stage_protocol import MaskedStageRequest, MaskedStageResponse
from pllm.runtime.transformer_client import dequantize_matmul, quantize_activation_per_row
from pllm.runtime.transformer_engine import MaskedTransformerEngine

_MAX_TENSOR_ELEMENTS = 4_000_000


class OffsetReferenceError(ValueError):
    """A comparator role, stage, or response differs from its compiled contract."""


@dataclass(frozen=True, slots=True)
class OffsetReferenceCosts:
    stages: int
    rows: int
    client_to_worker_a_bytes: int
    worker_a_to_client_bytes: int
    client_to_worker_b_bytes: int
    worker_b_to_client_bytes: int
    worker_a_stage_ns: int
    worker_b_stage_ns: int
    worker_a_integer_macs: int
    worker_b_integer_macs: int

    @property
    def total_stage_body_bytes(self) -> int:
        return (
            self.client_to_worker_a_bytes
            + self.worker_a_to_client_bytes
            + self.client_to_worker_b_bytes
            + self.worker_b_to_client_bytes
        )

    @property
    def total_integer_macs(self) -> int:
        return self.worker_a_integer_macs + self.worker_b_integer_macs


class _TwoOnlineShareEvaluator:
    """Client-side additive split, independent of how the two bound workers run."""

    def __init__(
        self, compiled: CompiledRuntimeModel, *, model_id: str,
        exchange_a: Callable[[str, list[bytes]], list[bytes]],
        exchange_b: Callable[[str, list[bytes]], list[bytes]],
        session_a: str | None = None,
        session_b: str | None = None,
    ) -> None:
        if (
            type(compiled) is not CompiledRuntimeModel
            or exchange_a is exchange_b
            or not callable(exchange_a)
            or not callable(exchange_b)
        ):
            raise OffsetReferenceError("two distinct offset worker exchanges are required")
        sessions = (
            session_a if session_a is not None else secrets.token_hex(16),
            session_b if session_b is not None else secrets.token_hex(16),
        )
        if any(
            type(session) is not str or len(session) != 32
            or any(char not in "0123456789abcdef" for char in session)
            for session in sessions
        ) or sessions[0] == sessions[1]:
            raise OffsetReferenceError("offset worker sessions must be distinct opaque IDs")
        compiled.validate()
        manifest = compiled._bundle.manifest
        fingerprint = manifest["metadata"]["body_fingerprint"]
        bindings = {stage.stage_id: stage for stage in compiled._stages}
        self._compiled = compiled
        self._model_id = model_id
        self._fingerprint = fingerprint
        self._bindings = bindings
        self._exchange_a = exchange_a
        self._exchange_b = exchange_b
        self._session_a, self._session_b = sessions
        self._costs = OffsetReferenceCosts(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        self._maximum_rows = int(compiled._plan.to_dict()["prefill"]["query_sequence"])
        composition = Pipeline.from_spec(json.loads(compiled._canonical_composition))
        self._composition_digest = composition.digest()
        self._input_encoding = composition.components["linear"].params.get("input_encoding", "raw")
        self._output_encoding = composition.components["linear"].params.get("output_encoding", "raw")
        if self._output_encoding == "row_residues":
            from .offset_codec import compiled_row_layout
            compiled_row_layout(compiled)

    @property
    def costs(self) -> OffsetReferenceCosts:
        return self._costs

    def _begin_seed(self, stage_id: str, payload: bytes) -> Future[list[bytes]] | None:
        return None

    def __call__(self, stage_id: str, activation: np.ndarray) -> np.ndarray:
        from .planned_client import _resolve_owned

        return _resolve_owned(self._call_owned(stage_id, activation))

    def _call_owned(self, stage_id, activation):
        from .planned_client import _WorkerOutcome, _capture_worker

        captured = _capture_worker(self._evaluate, stage_id, activation)
        return (captured.value if captured.error is None
                and type(captured.value) is _WorkerOutcome else captured)

    def _evaluate(self, stage_id: str, activation: np.ndarray) -> np.ndarray:
        stage = self._compiled._bundle.stages.get(stage_id)
        binding = self._bindings.get(stage_id)
        if (
            stage is None
            or binding is None
            or binding.client_weight_layout is not None
            or stage.seeded_profile is None
        ):
            raise OffsetReferenceError("stage is not a compiled remote offset stage")
        value = np.asarray(activation)
        if (
            value.dtype != np.float32
            or value.ndim not in (2, 3)
            or value.shape[-1] != stage.in_features
        ):
            raise OffsetReferenceError("offset stage input is malformed")
        rows = prod(value.shape[:-1])
        if (
            rows < 1
            or rows > self._maximum_rows
            or rows * max(stage.in_features, stage.out_features) > _MAX_TENSOR_ELEMENTS
        ):
            raise OffsetReferenceError("offset stage exceeds the bounded tensor policy")
        if not np.all(np.isfinite(value)):
            raise OffsetReferenceError("offset stage input is not finite")
        quantized = quantize_activation_per_row(value, bits=stage.activation_bits)
        profile = stage.seeded_profile
        if profile.ring not in {"u16", "u24", "u32"}:
            raise OffsetReferenceError("offset stages require an exact wrapping ring")
        modulus = profile.modulus
        mask = None
        right_packet = None
        pending_seed = None
        if self._input_encoding == "seeded":
            from pllm import _native
            from .offset_codec import context, pack_seed, seed_header

            seed = secrets.token_bytes(32)
            right_ticket = secrets.token_hex(16)
            header = seed_header(model=self._model_id, stage=stage_id,
                body=self._fingerprint, weight=stage.weight_digest, plan=self._compiled._plan.digest,
                composition=self._composition_digest, session=self._session_b, ticket=right_ticket,
                rows=rows, columns=stage.in_features, bits=profile.wire_bits)
            right_packet = (right_ticket, pack_seed(header, seed))
            # Public schedule and both sessions are already admitted. The seed
            # goes only to worker B; A's fresh complement is still built natively.
            pending_seed = self._begin_seed(stage_id, right_packet[1])
            left = np.frombuffer(bytearray(_native.offset_seeded_share(seed, context(header),
                rows * stage.in_features, profile.wire_bits, quantized.values.tobytes())), dtype="<u4").reshape(rows, stage.in_features)
        else:
            clear = quantized.values.reshape(rows, stage.in_features).astype(np.int64) % modulus
            raw_mask = bytearray(secrets.token_bytes(rows * stage.in_features * 4))
            mask = np.frombuffer(raw_mask, dtype="<u4").reshape(rows, stage.in_features)
            left = np.asarray((clear - mask.astype(np.int64)) % modulus, dtype=np.uint32)
        try:
            # Every uint32 value is already a valid residue modulo 2**32;
            # NumPy cannot cast that modulus itself to a uint32 scalar.
            if mask is not None and modulus != 1 << 32:
                mask %= modulus
            def request(share: np.ndarray, session_id: str) -> tuple[str, bytes]:
                ticket = secrets.token_hex(16)
                return ticket, MaskedStageRequest(
                    model=self._model_id,
                    stage_id=stage_id,
                    correlation_id=ticket,
                    masked_input=share,
                    activation_scales=np.ones(1, dtype=np.float32),
                    modulus=modulus,
                    wire_bits=profile.wire_bits,
                    ring=profile.ring,
                    body_fingerprint=self._fingerprint,
                    weight_digest=stage.weight_digest,
                    weight_bits=stage.weight_bits,
                    activation_bits=stage.activation_bits,
                    session_id=session_id,
                    out_features=stage.out_features,
                    signed_output_bound=profile.signed_output_bound,
                ).pack()

            left_ticket, left_request = request(left, self._session_a)
            if mask is not None:
                right_packet = request(mask, self._session_b)
            if right_packet is None:
                raise OffsetReferenceError("offset share encoding did not produce a request")
            right_ticket, right_request = right_packet
            left_result = self._exchange_a(stage_id, [left_request])
            if pending_seed is not None:
                seeded = self._take_seed_owned(pending_seed)
                if seeded.error is not None:
                    return seeded
                right_result = seeded.value
            else:
                right_result = self._exchange_b(stage_id, [right_request])
            if (
                type(left_result) is not list
                or type(right_result) is not list
                or len(left_result) != 1
                or len(right_result) != 1
                or type(left_result[0]) is not bytes
                or type(right_result[0]) is not bytes
            ):
                raise OffsetReferenceError("offset worker returned an invalid response batch")
            if self._output_encoding == "row_residues":
                from pllm import _native
                from .offset_codec import unpack_row_response

                widths = stage.output_residue_bits
                a, first_ns = unpack_row_response(left_result[0], ticket=left_ticket,
                    stage=stage_id, widths=widths, rows=rows, bits=profile.wire_bits)
                b, second_ns = unpack_row_response(right_result[0], ticket=right_ticket,
                    stage=stage_id, widths=widths, rows=rows, bits=profile.wire_bits)
                centered = np.frombuffer(_native.offset_reconstruct_rows(a, b, widths, rows), dtype="<i8").reshape(rows, stage.out_features)
            else:
                first = MaskedStageResponse.unpack(left_result[0])
                second = MaskedStageResponse.unpack(right_result[0])
                for result, ticket in ((first, left_ticket), (second, right_ticket)):
                    if (
                        result.correlation_id != ticket
                        or result.stage_id != stage_id
                        or result.modulus != modulus
                        or result.wire_bits != profile.wire_bits
                        or result.ring != profile.ring
                        or result.masked_output.shape != (rows, stage.out_features)
                        or result.server_ns < 0
                    ):
                        raise OffsetReferenceError("offset worker result differs from its stage contract")
                combined = (
                    first.masked_output.astype(np.int64)
                    + second.masked_output.astype(np.int64)
                ) % modulus
                centered = np.where(combined >= modulus // 2, combined - modulus, combined)
                first_ns, second_ns = first.server_ns, second.server_ns
            if np.any(np.abs(centered) > profile.signed_output_bound):
                raise OffsetReferenceError("offset result exceeds the declared signed stage bound")
            output = dequantize_matmul(
                centered, quantized.scales, stage.weight_scales,
                output_shape=quantized.original_shape[:-1] + (stage.out_features,),
            )
            if stage.bias is not None:
                output = output + stage.bias
            previous = self._costs
            self._costs = OffsetReferenceCosts(
                previous.stages + 1,
                previous.rows + rows,
                previous.client_to_worker_a_bytes + len(left_request),
                previous.worker_a_to_client_bytes + len(left_result[0]),
                previous.client_to_worker_b_bytes + len(right_request),
                previous.worker_b_to_client_bytes + len(right_result[0]),
                previous.worker_a_stage_ns + first_ns,
                previous.worker_b_stage_ns + second_ns,
                previous.worker_a_integer_macs + rows * stage.in_features * stage.out_features,
                previous.worker_b_integer_macs + rows * stage.in_features * stage.out_features,
            )
            return np.ascontiguousarray(output, dtype=np.float32)
        finally:
            left.fill(0)
            if mask is not None:
                mask.fill(0)


class TwoOnlineOffsetReference(_TwoOnlineShareEvaluator):
    """A non-deployable reference with two separately loaded provider engines."""

    def __init__(
        self, compiled: CompiledRuntimeModel, worker_a: MaskedTransformerEngine,
        worker_b: MaskedTransformerEngine,
        *, model_id: str,
        exchange_a: Callable[[str, list[bytes]], list[bytes]],
        exchange_b: Callable[[str, list[bytes]], list[bytes]],
    ) -> None:
        params = Pipeline.from_spec(json.loads(compiled._canonical_composition)).components["linear"].params
        if params.get("input_encoding", "raw") != "raw" or params.get("output_encoding", "raw") != "raw":
            raise OffsetReferenceError("encoded offset execution requires authenticated worker transport")
        if (
            type(worker_a) is not MaskedTransformerEngine
            or type(worker_b) is not MaskedTransformerEngine
            or worker_a is worker_b
        ):
            raise OffsetReferenceError("two distinct loaded offset workers are required")
        super().__init__(
            compiled, model_id=model_id, exchange_a=exchange_a, exchange_b=exchange_b,
        )
        for worker in (worker_a, worker_b):
            model = worker._model(model_id)
            if model.manifest.metadata.get("body_fingerprint") != self._fingerprint:
                raise OffsetReferenceError("offset worker body differs from the compiled decoder")
            for stage_id, binding in self._bindings.items():
                if binding.client_weight_layout is not None:
                    continue
                stage = compiled._bundle.stages[stage_id]
                runtime = model.stages.get(stage_id)
                if runtime is None:
                    raise OffsetReferenceError("offset worker stage is absent")
                if (
                    runtime.spec.in_features != binding.in_features
                    or runtime.spec.out_features != binding.out_features
                    or runtime.spec.weight_bits != binding.weight_bits
                    or runtime.spec.activation_bits != binding.activation_bits
                ):
                    raise OffsetReferenceError("offset worker stage geometry differs")
                if runtime.weight_digest != binding.weight_digest:
                    raise OffsetReferenceError("offset worker stage weight differs")
                if runtime.seeded_profile != stage.seeded_profile:
                    raise OffsetReferenceError("offset worker stage ring differs")
                if not np.array_equal(runtime.weight.scales, stage.weight_scales):
                    raise OffsetReferenceError("offset worker stage scales differ")
                if not np.array_equal(runtime.bias, stage.bias):
                    raise OffsetReferenceError("offset worker stage bias differs")


class TwoOnlineOffsetTransport(_TwoOnlineShareEvaluator):
    """Bounded research session with two authenticated HTTP worker exchanges.

    Its caller owns both HTTP clients. Compiled Experiments can select this
    transport, while local co-located workers do not meet the independent-
    operator privacy condition; whole-response resource gates remain open.
    """

    def __init__(self, *args, **kwargs) -> None:
        if args or kwargs:
            raise OffsetReferenceError(
                "offset transport construction requires _allocate_owner then _construct_owned; caller must root owner first")
        self._init_inert()

    @classmethod
    def _allocate_owner(cls):
        owner = cls.__new__(cls)
        owner._init_inert()
        return owner

    def _init_inert(self):
        self._construction_started = False
        self._construction_ready = False
        self.continuation = None
        self._sessions = []
        self._clients = None
        self._keys = None
        self._closed = False
        self._close_requested = False
        self._disposition = None
        self._active_thread = None
        self._cleanup_active = False
        self._cleanup_thread = None
        self._active_retirement_pass = None
        self._seed_future = None
        self._seed_result = None
        self._seed_thread = None
        self._worker_finished = [False, False]
        self._terminal_action = [None, None]
        self._terminal_inflight = [False, False]
        self._admission_state = ["not_submitted"] * 2
        self._admission_id = [None] * 2
        self._admission_outcomes = [None] * 2
        self._seed_shutdown_done = True
        self._finish_outcomes = []
        self._seed_executor = None
        self._nonlinear = None
        self._post = None
        self._call_lock = threading.Lock()
        self._finish_lock = threading.RLock()
        self._retire_lock = threading.Lock()
        self._http_bodies = {
            role: {f"{phase}_{direction}_bytes": 0
                   for phase in ("setup", "online", "teardown")
                   for direction in ("upload", "download")}
            for role in ("worker_a", "worker_b")
        }

    def _construct_owned(
        self, compiled: CompiledRuntimeModel, *, model_id: str,
        worker_a: httpx.Client, worker_b: httpx.Client,
        api_key_a: str, api_key_b: str,
        continuation: DecoderContinuationSchedule | None = None,
    ):
        from .masked_wire import _RetirementPass
        from .planned_client import _WorkerOutcome, _capture_worker

        with self._finish_lock:
            if self._construction_started:
                outcome = _WorkerOutcome(error=OffsetReferenceError("offset transport construction is single-use"))
                outcome.value = self
                return outcome
            if self._close_requested or self._retired_locked():
                outcome = _WorkerOutcome(error=OffsetReferenceError(
                    "offset transport construction requires an open owner"))
                outcome.value = self
                return outcome
            self._construction_started = True
            self._active_thread = threading.get_ident()
        retirement_pass = _RetirementPass()
        self._active_retirement_pass = retirement_pass
        captured = _capture_worker(self._initialize_transport, compiled, model_id=model_id,
            worker_a=worker_a, worker_b=worker_b, api_key_a=api_key_a, api_key_b=api_key_b,
            continuation=continuation, retirement_pass=retirement_pass)
        outcome = captured if captured.error is not None else captured.value
        retirement_pass.observe(outcome)
        with self._finish_lock:
            if outcome.error is None and self._close_requested:
                outcome = retirement_pass.observe(_capture_worker(self._cancelled_call))
            self._construction_ready = outcome.error is None
            self._active_thread = None
        if outcome.error is not None:
            self._finish_outcomes.append(outcome)
            cleanup = _capture_worker(self._finish_owned, "cancel", retirement_pass=retirement_pass)
            retirement_pass.observe(cleanup if cleanup.error is not None else cleanup.value)
        with self._finish_lock:
            if self._active_retirement_pass is retirement_pass and not self._cleanup_active:
                self._active_retirement_pass = None
        outcome = retirement_pass.settle(outcome)
        outcome.value = self
        return outcome

    def _initialize_transport(self, compiled, *, model_id, worker_a, worker_b,
                              api_key_a, api_key_b, continuation, retirement_pass):
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned

        if (
            type(worker_a) is not httpx.Client or type(worker_b) is not httpx.Client
            or worker_a is worker_b or type(api_key_a) is not str
            or type(api_key_b) is not str or len(api_key_a) < 16
            or len(api_key_b) < 16 or api_key_a == api_key_b
        ):
            raise OffsetReferenceError("offset transport requires distinct authenticated workers")
        compiled.validate()
        self.continuation = None
        if continuation is not None:
            if type(continuation) is not DecoderContinuationSchedule:
                raise OffsetReferenceError("offset continuation requires a native contract")
            expected_contract = compiled._plan.continuation_schedule(
                Pipeline.from_spec(json.loads(compiled._canonical_composition)))
            if continuation.digest != expected_contract.digest:
                raise OffsetReferenceError("offset continuation differs from compiled decoder")
            self.continuation = continuation.handshake_spec()
        metadata = compiled._bundle.manifest["metadata"]
        plan = compiled._plan.to_dict()
        max_input = plan["prefill"]["query_sequence"]
        max_new = plan["decode"]["maximum_key_sequence"] - max_input + 1
        graph_digest = two_online_reference_graph().digest()
        clients = (worker_a, worker_b)
        keys = (api_key_a, api_key_b)
        self._clients = clients
        self._keys = keys
        session_ids: list[str] = []
        self._sessions = session_ids

        def post(
            index: int, path: str, *, phase: str, limit: int = 4_096, **kwargs,
        ) -> tuple[int, bytes]:
            chunks: list[bytes] = []
            size = 0
            with clients[index].stream(
                "POST", path, headers={"authorization": f"Bearer {keys[index]}"}, **kwargs,
            ) as response:
                request_size = len(response.request.content)
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > limit:
                        raise OffsetReferenceError("offset worker response exceeds its body limit")
                    chunks.append(chunk)
                values = self._http_bodies[("worker_a", "worker_b")[index]]
                values[f"{phase}_upload_bytes"] += request_size
                values[f"{phase}_download_bytes"] += size
                return response.status_code, b"".join(chunks)

        self._post = post

        def admit(index, request, expected):
            # Nothing after this boundary can prove that no server ID exists.
            with self._finish_lock:
                if self._close_requested:
                    return retirement_pass.observe(_capture_worker(self._cancelled_call))
                self._admission_state[index] = "potential"
            context = None
            def enter():
                nonlocal context
                context = clients[index].stream("POST", "/v1/offset-reference/sessions",
                    headers={"authorization": f"Bearer {keys[index]}"}, json=request)
                return context.__enter__()
            entered = _capture_worker(enter)
            if entered.error is not None:
                self._admission_outcomes[index] = entered
                return retirement_pass.observe(entered)
            response = entered.value
            def body():
                chunks, size = [], 0
                request_size = len(response.request.content)
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > 4_096:
                        raise OffsetReferenceError("offset worker response exceeds its body limit")
                    chunks.append(chunk)
                costs = self._http_bodies[("worker_a", "worker_b")[index]]
                costs["setup_upload_bytes"] += request_size
                costs["setup_download_bytes"] += size
                if response.status_code != 200:
                    raise OffsetReferenceError("offset worker declined the bound decoder session")
                def distinct_fields(pairs):
                    value = {}
                    for field, item in pairs:
                        if field in value:
                            raise OffsetReferenceError("offset worker admission has duplicate fields")
                        value[field] = item
                    return value
                value = json.loads(b"".join(chunks), object_pairs_hook=distinct_fields)
                valid_id = (type(value) is dict and type(value.get("id")) is str
                    and len(value["id"]) == 32
                    and all(char in "0123456789abcdef" for char in value["id"]))
                if valid_id:
                    # Adopt inside response extent, including later exit failure.
                    self._admission_id[index] = value["id"]
                    self._admission_state[index] = "known"
                if (type(value) is not dict or set(value) != set(expected) | {"id"}
                    or any(value.get(field) != item for field, item in expected.items())
                    or not valid_id):
                    raise OffsetReferenceError("offset worker admission response differs")
            delivered = retirement_pass.observe(_capture_worker(body))
            error = delivered.error
            def exit_response():
                return context.__exit__(type(error) if error is not None else None, error,
                    error.__traceback__ if error is not None else None)
            exited = retirement_pass.observe(_capture_worker(exit_response))
            outcome = _settle_owned(delivered, secondary=(exited,))
            self._admission_outcomes[index] = outcome if outcome.error is not None else _WorkerOutcome()
            return outcome

        try:
            composition = Pipeline.from_spec(json.loads(compiled._canonical_composition))
            row_layout = None
            if composition.components["linear"].params.get("output_encoding", "raw") == "row_residues":
                from .offset_codec import compiled_row_layout
                row_layout = compiled_row_layout(compiled)
            for index, role_id in enumerate(("worker_a", "worker_b")):
                request = {
                    "schema": "pllm.offset_worker_session.v1", "model": model_id,
                    "role": role_id, "topology_digest": graph_digest,
                    "decoder_plan": compiled._plan.digest,
                    "max_input_tokens": max_input, "max_new_tokens": max_new,
                    "body_fingerprint": metadata["body_fingerprint"],
                    "stage_commitment": metadata["seeded_stage_commitment"],
                    "runtime_config_digest": metadata["runtime_config_digest"],
                    "composition_digest": Pipeline.from_spec(
                        json.loads(compiled._canonical_composition)
                    ).digest(),
                }
                if row_layout is not None:
                    request["residue_layout_digest"] = row_layout
                if self.continuation is not None:
                    request["decoder_continuation"] = {
                        "composition": composition.to_spec(), "contract": self.continuation,
                    }
                expected = {
                    "schema": request["schema"], "role": role_id,
                    "topology_digest": graph_digest, "decoder_plan": compiled._plan.digest,
                    "body_fingerprint": metadata["body_fingerprint"],
                    "stage_commitment": metadata["seeded_stage_commitment"],
                }
                if row_layout is not None:
                    expected["residue_layout_digest"] = row_layout
                if self.continuation is not None:
                    expected["decoder_continuation"] = self.continuation
                admitted = admit(index, request, expected)
                if admitted.error is not None:
                    return admitted
                session_ids.append(self._admission_id[index])
            if session_ids[0] == session_ids[1]:
                raise OffsetReferenceError("offset workers issued an identical session ID")

            def exchange(index: int) -> Callable[[str, list[bytes]], list[bytes]]:
                def invoke(stage_id: str, payloads: list[bytes]) -> list[bytes]:
                    if type(payloads) is not list or len(payloads) != 1 or type(payloads[0]) is not bytes:
                        raise OffsetReferenceError("offset stage requires one packed share")
                    stage_path = quote(stage_id, safe="")
                    path = f"/v1/offset-reference/sessions/{session_ids[index]}/stages/{stage_path}"
                    status, response_body = post(
                        index, path, phase="online", content=payloads[0],
                        limit=16 * 1024 * 1024 + 8_192,
                    )
                    if status != 200:
                        raise OffsetReferenceError("offset worker refused its committed stage")
                    return [response_body]
                return invoke

            super().__init__(
                compiled, model_id=model_id, exchange_a=exchange(0), exchange_b=exchange(1),
                session_a=session_ids[0], session_b=session_ids[1],
            )
            self._clients = clients
            self._keys = keys
            self._sessions = (session_ids[0], session_ids[1])
            schedule = compiled._plan.runtime_schedule(composition).to_dict()
            if schedule.get("nonlinear") is not None:
                from .masked_wire import ClientRegions

                # Publish ownership before arm requests, including partial failure.
                self._nonlinear = ClientRegions.__new__(ClientRegions)
                self._nonlinear.__init__(schedule, compiled.runtime_schedule_digest,
                                         self._sessions, post)
            if composition.components["linear"].params.get("dispatch") == "seed_first":
                self._seed_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pllm-offset-seed")
                self._seed_shutdown_done = False
        except BaseException as error:
            return _WorkerOutcome(error=error)
        return _WorkerOutcome()

    @property
    def http_body_costs(self) -> dict[str, dict[str, int]]:
        """Actual HTTP application bodies by role/phase; excludes headers/TLS."""
        return {role: dict(values) for role, values in self._http_bodies.items()}

    def __call__(self, stage_id: str, activation: np.ndarray) -> np.ndarray:
        from .planned_client import _resolve_owned

        return _resolve_owned(self._invoke_owned("stage", lambda retirement_pass:
            super(TwoOnlineOffsetTransport, self)._call_owned(stage_id, activation)))

    def _invoke_owned(self, kind, invoke):
        from .masked_wire import _RetirementPass
        from .planned_client import _capture_worker

        retirement_pass = _RetirementPass()
        admitted = _capture_worker(self._admit_call, kind)
        if admitted.error is not None:
            return admitted
        self._active_retirement_pass = retirement_pass
        outcome = None
        cleanup_needed = False
        try:
            captured = _capture_worker(invoke, retirement_pass)
            outcome = retirement_pass.observe(captured if captured.error is not None else captured.value)
            if outcome.error is not None:
                retirement_pass.observe(_capture_worker(self._request_close, "cancel"))
        finally:
            # Publication and close are serialized at this fence. Once released,
            # a successful result is committed even if close starts immediately.
            with self._finish_lock:
                if outcome is not None and outcome.error is None and self._close_requested:
                    outcome = retirement_pass.observe(_capture_worker(self._cancelled_call))
                cleanup_needed = self._close_requested
                self._seed_result = None
                self._active_thread = None
                self._call_lock.release()
        if cleanup_needed:
            cleanup = _capture_worker(self._finish_owned, self._disposition, retirement_pass=retirement_pass)
            retirement_pass.observe(cleanup if cleanup.error is not None else cleanup.value)
        with self._finish_lock:
            if self._active_retirement_pass is retirement_pass and not self._cleanup_active:
                self._active_retirement_pass = None
        return retirement_pass.settle(outcome)

    @staticmethod
    def _cancelled_call():
        raise OffsetReferenceError("offset session cancelled during its call")

    def _admit_call(self, kind):
        with self._finish_lock:
            if (not self._construction_ready or self._close_requested
                or self._closed or self._cleanup_active):
                raise OffsetReferenceError("offset worker session is already terminal")
            if not self._call_lock.acquire(blocking=False):
                raise OffsetReferenceError(f"offset session already has an active {kind}")
            self._active_thread = threading.get_ident()

    def _begin_seed(self, stage_id: str, payload: bytes) -> "_FutureSlot | None":
        from .masked_wire import _FutureSlot, _SlotDestination, _submit_future_owned

        with self._finish_lock:
            if self._close_requested:
                raise OffsetReferenceError("offset session closed before seed dispatch")
            if self._seed_executor is None:
                return None
            if self._seed_future is not None:
                raise OffsetReferenceError("offset seed ownership is still pending")
            slot = _FutureSlot(_SlotDestination())
            self._seed_future = slot
            executor = self._seed_executor
        def exchange_seed():
            with self._finish_lock:
                self._seed_thread = threading.get_ident()
            try:
                return self._exchange_b(stage_id, [payload])
            finally:
                with self._finish_lock:
                    self._seed_thread = None
        # Bootstrap startup is awaited without the owner lock. Publication alone
        # rechecks close permission under it; neutral launch never sees payload.
        submitted = _submit_future_owned(slot, executor, exchange_seed, (),
            dispatch_lock=self._finish_lock, permitted=lambda: not self._close_requested,
            retirement_pass=self._active_retirement_pass)
        self._active_retirement_pass.observe(submitted)
        return slot

    def _adopt_seed_slot_owned(self, slot):
        from .masked_wire import _adopt_future_owned

        outcome, released = _adopt_future_owned(slot)
        if released:
            self._seed_result = slot.destination.value
            slot.destination.value = None
            self._seed_future = None
        return outcome

    def _take_seed_owned(self, slot):
        from .planned_client import _WorkerOutcome

        retirement_pass = self._active_retirement_pass
        outcome = retirement_pass.attempt(slot, "adopt", lambda: self._adopt_seed_slot_owned(slot))
        if outcome.error is not None:
            return outcome
        if self._seed_future is not None:
            return retirement_pass.observe(_WorkerOutcome(error=OffsetReferenceError(
                "offset seed adoption is pending")))
        return _WorkerOutcome(value=self._seed_result)

    def gated_block(self, phase: str, step: dict, gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        from .planned_client import _resolve_owned

        if self._nonlinear is None:
            raise OffsetReferenceError("offset session has no admitted nonlinear region")
        return _resolve_owned(self._invoke_owned("region", lambda retirement_pass:
            self._nonlinear._run_owned(phase, step, gate, up, retirement_pass=retirement_pass)))

    @property
    def nonlinear_costs(self) -> dict[str, int]:
        return {} if self._nonlinear is None else dict(self._nonlinear.stats)

    @property
    def retired(self) -> bool:
        with self._finish_lock:
            return self._retired_locked()

    def _retired_locked(self):
        return (self._close_requested and self._active_thread is None
                and not self._cleanup_active and self._seed_thread is None
                and self._seed_future is None and self._seed_result is None
                and (self._nonlinear is None or self._nonlinear.retired)
                and all(state in {"not_submitted", "auth_rejected", "retired"}
                        for state in self._admission_state)
                and not any(self._terminal_inflight) and self._seed_shutdown_done)

    def _request_close(self, action: str) -> None:
        with self._finish_lock:
            self._close_requested = True
            if self._disposition is None or action == "cancel":
                self._disposition = action
        if self._nonlinear is not None:
            self._nonlinear.cancel()

    def _finish(self, action: str) -> None:
        from .masked_wire import _RetirementPass
        from .planned_client import _resolve_owned

        with self._finish_lock:
            thread = threading.get_ident()
            own = thread in (self._active_thread, self._seed_thread, self._cleanup_thread)
            if self._nonlinear is not None:
                own = own or self._nonlinear.owns_current_thread
            retirement_pass = self._active_retirement_pass if own else None
        _resolve_owned(self._finish_owned(action,
            retirement_pass=retirement_pass or _RetirementPass()))

    def _finish_owned(self, action, *, retirement_pass):
        from .masked_wire import _abort_slot_owned, _shutdown_slots_owned, _slot_shutdown_eligible
        from .planned_client import _WorkerOutcome, _capture_worker

        retirement_pass.observe(_capture_worker(self._request_close, action))
        with self._finish_lock:
            if (self._active_thread is not None or self._cleanup_active
                or self._seed_thread == threading.get_ident()):
                return retirement_pass.settle(_WorkerOutcome(error=OffsetReferenceError(
                    "offset worker retirement is pending")))
            if not self._retire_lock.acquire(blocking=False):
                return retirement_pass.settle(_WorkerOutcome(error=OffsetReferenceError(
                    "offset worker retirement is pending")))
            self._cleanup_active = True
            self._cleanup_thread = threading.get_ident()
            self._active_retirement_pass = retirement_pass
        try:
            if self._seed_future is not None:
                slot = self._seed_future
                with slot.ticket._condition:
                    published = slot.ticket._published
                if not published:
                    _abort_slot_owned(slot, retirement_pass=retirement_pass)
                if published or slot.bootstrap_exited:
                    retirement_pass.attempt(slot, "adopt", lambda: self._adopt_seed_slot_owned(slot))
            if self._seed_future is None:
                self._seed_result = None
            if self._nonlinear is not None and not self._nonlinear.retired:
                retirement_pass.attempt(self._nonlinear, "retire", lambda:
                    self._nonlinear._retire_owned(retirement_pass=retirement_pass))
            for index in range(2):
                if self._admission_state[index] != "known" or self._worker_finished[index]:
                    continue
                def terminal(index=index):
                    from .planned_client import _settle_owned

                    # Dispatch commit fixes this attempt's action. A failed
                    # attempt may choose cancel on a later explicit invocation.
                    with self._finish_lock:
                        self._terminal_action[index] = self._disposition
                        self._terminal_inflight[index] = True
                        disposition = self._terminal_action[index]
                    context = None
                    def enter():
                        nonlocal context
                        context = self._clients[index].stream("POST",
                            f"/v1/offset-reference/sessions/{self._admission_id[index]}/{disposition}",
                            headers={"authorization": f"Bearer {self._keys[index]}"})
                        return context.__enter__()
                    try:
                        entered = retirement_pass.observe(_capture_worker(enter))
                        if entered.error is not None:
                            return entered
                        response = entered.value
                        def body():
                            size = 0
                            request_size = len(response.request.content)
                            for chunk in response.iter_bytes():
                                size += len(chunk)
                                if size > 4_096:
                                    raise OffsetReferenceError("offset worker response exceeds its body limit")
                            costs = self._http_bodies[("worker_a", "worker_b")[index]]
                            costs["teardown_upload_bytes"] += request_size
                            costs["teardown_download_bytes"] += size
                            if response.status_code != 200:
                                raise OffsetReferenceError("offset worker terminal request failed")
                            # Existing bounded-body/200 witness commits before
                            # response exit. Exit failure cannot undo this ack.
                            with self._finish_lock:
                                self._worker_finished[index] = True
                                self._admission_state[index] = "retired"
                        delivered = retirement_pass.observe(_capture_worker(body))
                        error = delivered.error
                        def exit_response():
                            return context.__exit__(type(error) if error is not None else None, error,
                                error.__traceback__ if error is not None else None)
                        exited = retirement_pass.observe(_capture_worker(exit_response))
                        return _settle_owned(delivered, secondary=(exited,))
                    finally:
                        with self._finish_lock:
                            self._terminal_inflight[index] = False
                            if not self._worker_finished[index]:
                                self._terminal_action[index] = None
                retirement_pass.attempt(self, ("terminal", index), terminal)
            if (not self._seed_shutdown_done and (self._seed_future is None
                or _slot_shutdown_eligible(self._seed_future))):
                executor = self._seed_executor
                slots = [self._seed_future] if self._seed_future is not None else []
                def shutdown():
                    outcome = _shutdown_slots_owned(executor, slots)
                    if outcome.error is None:
                        self._seed_shutdown_done = True
                        self._seed_executor = None
                    return outcome
                retirement_pass.attempt(executor, "shutdown", shutdown)
            if self._seed_future is not None and self._seed_future.bootstrap_exited:
                slot = self._seed_future
                retirement_pass.attempt(slot, "adopt", lambda: self._adopt_seed_slot_owned(slot))
            if self._seed_future is None:
                self._seed_result = None
        finally:
            with self._finish_lock:
                self._retire_lock.release()
                self._cleanup_active = False
                self._cleanup_thread = None
                self._active_retirement_pass = None
                self._closed = self._retired_locked()
        outcome = retirement_pass.settle(_WorkerOutcome() if self.retired else
            _WorkerOutcome(error=OffsetReferenceError("offset worker retirement is pending")))
        if outcome.error is not None:
            self._finish_outcomes.append(outcome)
        return outcome

    def complete(self) -> None:
        """Finish after the compiled decoder completes successfully."""
        self._finish("complete")

    def abort(self) -> None:
        """Burn both sessions on cancellation, transport error, or validation failure."""
        self._finish("cancel")

    def __enter__(self) -> TwoOnlineOffsetTransport:
        return self

    def __exit__(self, *_exc: object) -> None:
        from .masked_wire import _RetirementPass
        from .planned_client import _WorkerOutcome, _resolve_owned

        original = _exc[1] if len(_exc) > 1 else None
        retirement_pass = _RetirementPass()
        retirement_pass.observe(_WorkerOutcome(error=original))
        cleanup = self._finish_owned("cancel", retirement_pass=retirement_pass)
        _resolve_owned(retirement_pass.settle(cleanup))
