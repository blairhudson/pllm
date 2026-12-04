"""Shared prompt preparation and final Responses delivery for protected adapters."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import sys
from types import MappingProxyType

from pllm.configuration import Experiment

from .client import (
    PrivacyAudit, ProtocolError, _ScopedTokenizer,
    _normalized_inference_endpoint, _response_contract_fields,
)
from .http_gateway import GatewayError, validate_response_body
from .responses import ResponsesError, normalize_input, _owned_prompt_source, _prepare_prompt
from .types import Response, response_events
from .request_lifecycle import BoundedRequestClient, _Attempt


_BODY_BYTES = 64 << 10
_OUTPUT_BYTES = 1 << 20
_RECORD_BYTES = 4 << 20
_RECORD_COUNT = 64
_TRANSPORT_FIELDS = frozenset({
    "inference_upload_bytes", "inference_download_bytes",
    "inference_control_upload_bytes", "inference_control_download_bytes",
    "inference_server_ns", "inference_stage_calls", "online_steps",
    "generation_prefill_online_body_bytes", "generation_decode_online_body_bytes",
})


def _counter_fields(roles):
    return _TRANSPORT_FIELDS | frozenset(
        f"role_link.{role}.{phase}_{direction}_bytes" for role in roles
        for phase in ("setup", "online", "teardown") for direction in ("upload", "download")
    )


def _unsupported(param, message):
    return GatewayError(message, param=param, code="unsupported_feature")


def _body_snapshot(body, label):
    """Bound work before shared validators serialize or walk caller-owned input."""
    remaining, nodes = _BODY_BYTES, 1024

    def charge(size):
        nonlocal remaining
        remaining -= size
        if remaining < 0:
            raise GatewayError(f"{label} request exceeds its 64 KiB body limit", status_code=413)

    def visit(value, depth=0):
        nonlocal nodes
        nodes -= 1
        if nodes < 0 or depth > 16:
            raise GatewayError(f"{label} request exceeds its structure limit", status_code=413)
        if type(value) is str:
            if len(value) > remaining:
                charge(len(value))
            charge(len(json.dumps(value, ensure_ascii=True)))
            return value
        if value is None or type(value) in (bool, int, float):
            if type(value) is int and value.bit_length() > 64:
                raise GatewayError(f"{label} request integer exceeds its limit")
            if type(value) is float and not math.isfinite(value):
                raise GatewayError(f"{label} request numbers must be finite")
            charge(len(json.dumps(value)))
            return value
        if type(value) in (list, dict):
            if len(value) > nodes:
                raise GatewayError(f"{label} request exceeds its structure limit", status_code=413)
            charge(2 + 2 * len(value))
            if type(value) is list:
                return [visit(item, depth + 1) for item in value]
            if any(type(key) is not str for key in value):
                raise GatewayError(f"{label} request object keys must be strings")
            return {visit(key, depth + 1): visit(item, depth + 1)
                    for key, item in value.items()}
        raise GatewayError(f"{label} request must contain only JSON values")

    if type(body) is not dict:
        raise GatewayError("Request body must be a JSON object")
    try:
        return visit(body)
    except RuntimeError as error:
        raise GatewayError(f"{label} request changed during admission") from error


def _text_input(value, label):
    """Reject input features that normalize_input would ignore or stringify."""
    if isinstance(value, str):
        return
    for item in value:
        kind = item.get("type", "message")
        if kind in ("input_text", "text"):
            if set(item) - {"type", "text"} or not isinstance(item.get("text"), str):
                raise GatewayError(f"{label} text items require only type and string text", param="input")
            continue
        if kind != "message" or set(item) - {"type", "role", "content"}:
            raise _unsupported("input", f"{label} requires fresh text messages; input references and tools are unsupported")
        if item.get("role", "user") not in ("system", "developer", "user", "assistant"):
            raise _unsupported("input", f"{label} input role is unsupported")
        content = item.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list) or not content:
            raise GatewayError(f"{label} message content must be text", param="input")
        for part in content:
            if (not isinstance(part, dict) or set(part) - {"type", "text"}
                    or part.get("type") not in ("input_text", "output_text", "text")
                    or not isinstance(part.get("text"), str)):
                raise _unsupported("input", f"{label} supports only string text content")


class _ProtectedAudit(PrivacyAudit):
    """Ordinary audit attributes, omitting transport measurements when unknown."""

    _extra_transport_fields = frozenset()

    def __init__(self, lock, fields):
        super().__init__()
        self._lock = lock
        self._totals = dict.fromkeys(fields, 0)

    def begin_transport(self):
        for name in _TRANSPORT_FIELDS | (self._extra_transport_fields & self._totals.keys()):
            setattr(self, name, None)
        self.role_link_bodies.clear()

    def finish_transport(self, snapshot):
        snapshot = snapshot or {}
        for name, prior in self._totals.items():
            value = snapshot.get(name)
            total = None if value is None or prior is None else prior + value
            self._totals[name] = total
            if name in _TRANSPORT_FIELDS or name in self._extra_transport_fields:
                setattr(self, name, total)
            elif total is not None and name.startswith("role_link."):
                _, role, metric = name.split(".", 2)
                self.role_link_bodies.setdefault(role, {})[metric] = total

    def to_dict(self):
        with self._lock:
            values = {name: value for name in self.__dataclass_fields__
                      if not name.startswith("_") and name != "role_link_bodies"
                      and (value := getattr(self, name)) is not None}
            for role, counters in self.role_link_bodies.items():
                values.update({f"role_link.{role}.{name}": value for name, value in counters.items()})
            values.update({name: value for name, value in self._totals.items()
                             if (name.startswith("peer_link.") or name in self._extra_transport_fields)
                            and value is not None})
            return values


class _NoProviderHTTP:
    def __init__(self, label):
        self._label = label

    def __getattr__(self, name):
        raise ProtocolError(f"{self._label} runtime has no ordinary provider control endpoint", 400)


class _CountPreparation:
    """One count-only owner; no request seat or source admission authority."""

    __slots__ = ("state", "owner", "reservation")

    def __init__(self, owner):
        self.state = "preparing"
        self.owner = owner
        self.reservation = None


class ProtectedClient(BoundedRequestClient):
    """Runtime adapter base for one fixed-length request with final-only disclosure."""

    request_body_limit_bytes = _BODY_BYTES
    _execution_failure_code = None
    _audit_type = _ProtectedAudit

    def __init__(self, experiment: Experiment, role_connections, timeout=60.0, source=None):
        label = self._request_label
        if not isinstance(experiment, Experiment):
            raise TypeError(f"{label} runtime requires an Experiment")
        profile = experiment.resolve()  # Native capability admission is mandatory.
        if profile.client_runtime != self.runtime_id:
            raise ValueError(f"{label} runtime requires the {self.runtime_id} profile")
        budget = experiment.budget
        self._capacity = self._request_capacity(experiment)
        self._configure_counter_fields(experiment)
        expanded = self._capacity == "decoder"
        if not (1 <= budget.max_input_tokens <= (512 if expanded else 32)
                and 1 <= budget.max_new_tokens <= (65 if expanded else 9)
                and 1 <= budget.requests <= 64):
            raise ValueError(f"{label} Experiment exceeds its bounded workload")
        if (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError(f"{label} timeout must be positive and finite")
        if role_connections is None or set(role_connections) != set(self.role_names):
            raise ValueError(f"{label} runtime requires both worker connections")
        connections = {}
        for role, value in role_connections.items():
            if (type(value) is not tuple or len(value) != 2
                    or any(type(item) is not str or not item or len(item) > 4096 for item in value)):
                raise ValueError(f"{label} worker connections require URL and API key strings")
            connections[role] = (_normalized_inference_endpoint(value[0]).rstrip("/"), value[1])
        if len({value[0] for value in connections.values()}) != len(self.role_names):
            raise ValueError(f"{label} workers require distinct endpoints")
        self.experiment = profile
        self._declaration = experiment
        self._experiment_budget = budget
        self.default_model = profile.model
        self.role_connections = MappingProxyType(connections)
        self.timeout = float(timeout)
        self._source = source
        self._source_checked = False
        self._initialize_requests()
        self._tokenizer_owner = ContextVar("pllm_protected_tokenizer_owner", default=None)
        self._tokenizer_scopes = set()
        self._result_hook = None
        self.audit = self._audit_type(self._lock, self.counter_fields)
        self.prepared_inventory_rows = 0
        self.prefill_cache_mode = "off"
        self.prefill_cache_bytes = 0
        self.decode_cache = None
        self.http, self.headers = _NoProviderHTTP(label), {}
        # The dashboard's ordinary bundle sampler must see no retained body/KV.
        self._transformer_state_lock = self._lock
        self._transformer_states = MappingProxyType({})

    def _configure_counter_fields(self, experiment):
        """Allow adapters to add mode-specific fields before audit construction."""

    def _attribute_generation(self, snapshot):
        """Allow adapters to attribute measured traffic after result acceptance."""

    @staticmethod
    def _response_record_limits():
        return _RECORD_COUNT, _RECORD_BYTES

    def _model(self, model):
        self._check_open()
        if model != self.default_model:
            raise GatewayError("request model conflicts with Experiment model", param="model")

    def _admit(self, body):
        from .prompt_input import admit_body
        from .http_gateway import validate_local_response_body
        label = self._request_label
        body, admitted_input = admit_body(body, self._experiment_budget, experiment=self._declaration)
        if admitted_input is None:
            body = _body_snapshot(body, label)
        else:
            # Snapshot metadata separately; never recursively copy the raw tag.
            metadata_body = {key: value for key, value in body.items() if key != "input"}
            body = {**_body_snapshot(metadata_body, label), "input": admitted_input}
        body.setdefault("model", self.default_model)
        try:
            body = (validate_response_body(body) if admitted_input is None else
                    validate_local_response_body(body, admitted_input=admitted_input))
        except GatewayError:
            raise
        except (TypeError, ValueError) as error:
            raise GatewayError(f"Malformed {label} response body") from error
        self._model(body["model"])
        if body.get("previous_response_id") is not None:
            raise _unsupported("previous_response_id", f"{label} does not retain continuation state")
        for name in ("tools", "include", "reasoning"):
            if body.get(name):
                raise _unsupported(name, f"{label} does not support {name}")
        for name in ("max_tool_calls", "prompt_cache_key"):
            if body.get(name) is not None:
                raise _unsupported(name, f"{label} does not support {name}")
        if body.get("tool_choice", "auto") not in ("auto", "none"):
            raise _unsupported("tool_choice", f"{label} does not support tool selection")
        if body.get("truncation", "disabled") != "disabled":
            raise _unsupported("truncation", f"{label} requires the complete untruncated input")
        for name, expected in (("temperature", 0), ("top_p", 1)):
            if body.get(name) is not None and body[name] != expected:
                raise _unsupported(name, f"{label} requires fixed-length greedy generation")
            body[name] = expected
        count = body.setdefault("max_output_tokens", self._experiment_budget.max_new_tokens)
        if count > self._experiment_budget.max_new_tokens:
            raise GatewayError("max_output_tokens exceeds Experiment budget", param="max_output_tokens")
        metadata = body.get("metadata")
        if metadata is not None and (len(metadata) > 16 or any(
                type(value) is not str or len(key) > 64 or len(value) > 512
                for key, value in metadata.items())):
            raise GatewayError("metadata requires at most 16 bounded string pairs", param="metadata")
        if admitted_input is None:
            _text_input(body["input"], label)
            normalize_input(body["input"], instructions=body.get("instructions"))
        return body

    def _prompt_metadata_owner(self):
        """Borrow ONLY an already checked owner. Never lazily resolve here."""
        with self._lock:
            self._check_open()
            return self._source if self._source_checked else None

    def _prepare_count_prompt(self, body, slot):
        from . import tokenizer_admission
        from .responses import ResponsesError, _prepare_prompt, _owned_prompt_source

        owner = slot.owner
        from .prompt_input import admit_body, check_vocabulary
        body, admitted_input = admit_body(body, self._experiment_budget, experiment=self._declaration)
        if owner._closed or owner._failure is not None or owner._payload is not None:
            raise ResponsesError("prompt preparation owner is unavailable")
        # The count slot already owns its actual reservation. Borrow only an
        # already checked source; this path never resolves or admits a source.
        with self._lock:
            source = self._source if self._source_checked else None
        snapshot = None
        if source is not None:
            descriptor = source.tokenizer_descriptor
            if admitted_input is not None:
                check_vocabulary(admitted_input, descriptor.get("vocab_size"))
            tokenizer = source.tokenizer()
            owner._adopt_tokenizer(tokenizer)
            association = _owned_prompt_source(source)
        else:
            from pllm.deployment.execution import _TokenizerView

            snapshot = tokenizer_admission._capture_prompt_metadata(
                self._declaration.pipeline.model, policy=self._prompt_descriptor_policy,
                capacity=self._capacity, input_rows=self._experiment_budget.max_input_tokens,
                outputs=self._experiment_budget.max_new_tokens,
                manifest_template=None, expected_source_lock=None)
            view = _TokenizerView._from_prompt_snapshot(snapshot)
            descriptor = view.tokenizer_descriptor
            if admitted_input is not None:
                check_vocabulary(admitted_input, descriptor.get("vocab_size"))
            tokenizer = view.tokenizer()
            owner._adopt_tokenizer(tokenizer)
            association = snapshot.association()
        prepared = _prepare_prompt(body, descriptor=descriptor, tokenizer=tokenizer,
            source=association, _pending_source=snapshot, _preparation_owner=owner,
            admitted_input=admitted_input)
        ids = prepared._payload.ids
        if (not 1 <= len(ids) <= self._experiment_budget.max_input_tokens
                or any(i >= descriptor["vocab_size"] for i in ids)):
            raise GatewayError("request input exceeds selected budget", param="input")
        return prepared

    def _prepare_request_prompt(self, body, *, attempt=None, messages=None, tools=None,
                                metadata_view=None, source=None, _count_slot=None,
                                _preparation_owner=None, admitted_input=None):
        from .prompt_input import admit_body, check_vocabulary
        body, admitted_input = admit_body(body, self._experiment_budget, experiment=self._declaration)
        if _count_slot is not None:
            return self._prepare_count_prompt(body, _count_slot)
        from . import tokenizer_admission
        from .responses import ResponsesError, _PreparedPromptUse, _prepare_prompt, _owned_prompt_source

        if attempt is not None and attempt._prepared_prompt is not None:
            owner = attempt._prepared_prompt
            if (owner._payload is None or owner._failure is not None or owner._closed
                    or owner._used or (_preparation_owner is not None and _preparation_owner is not owner)):
                raise ResponsesError("attempt already owns incomplete or retired prompt preparation")
            return owner
        if attempt is not None:
            owner = _PreparedPromptUse._empty() if _preparation_owner is None else _preparation_owner
            attempt._prepared_prompt = owner  # Real attempt roots BEFORE acquisition/construction.
        else:
            if _preparation_owner is None:
                raise ResponsesError("prompt preparation requires a caller-rooted owner")
            owner = _preparation_owner
        if owner._closed or owner._failure is not None or owner._payload is not None:
            raise ResponsesError("prompt preparation owner is unavailable")
        tokenizer = snapshot = view = prepared = None
        try:
            source = self._prompt_metadata_owner() if source is None else source
            if source is not None:
                if metadata_view is not None:
                    metadata_view._check_owned_prompt_metadata(source, self._declaration.pipeline.model)
                descriptor = source.tokenizer_descriptor
                if admitted_input is not None:
                    check_vocabulary(admitted_input, descriptor.get("vocab_size"))
                tokenizer = source.tokenizer()
                owner._adopt_tokenizer(tokenizer)
                association = _owned_prompt_source(source)
            else:
                # Existing metadata allowances, held until the prepared owner
                # retires. No source inventory/contract/payload admission yet.
                from pllm.deployment.execution import _TokenizerView

                owner._reserve_metadata(
                    tokenizer_admission.DECODER_METADATA_MEMORY_BYTES
                    if self._capacity == "decoder" else 1 << 20)
                snapshot = tokenizer_admission._capture_prompt_metadata(
                    self._declaration.pipeline.model, policy=self._prompt_descriptor_policy,
                    capacity=self._capacity, input_rows=self._experiment_budget.max_input_tokens,
                    outputs=self._experiment_budget.max_new_tokens,
                    manifest_template=None if metadata_view is None else metadata_view.manifest.get("chat_template"),
                    expected_source_lock=None if metadata_view is None else metadata_view.source_lock_digest)
                if metadata_view is not None:
                    metadata_view._check_prompt_snapshot(snapshot, self._declaration.pipeline.model)
                view = _TokenizerView._from_prompt_snapshot(snapshot)
                descriptor = view.tokenizer_descriptor
                if admitted_input is not None:
                    check_vocabulary(admitted_input, descriptor.get("vocab_size"))
                tokenizer = view.tokenizer()
                owner._adopt_tokenizer(tokenizer)
                association = snapshot.association()
            prepared = _prepare_prompt(body, descriptor=descriptor, tokenizer=tokenizer,
                source=association, messages=messages, tools=tools,
                _pending_source=snapshot, _preparation_owner=owner,
                admitted_input=admitted_input)
            ids = prepared._payload.ids
            if (not 1 <= len(ids) <= self._experiment_budget.max_input_tokens
                    or any(i >= descriptor["vocab_size"] for i in ids)):
                raise GatewayError("request input exceeds selected budget", param="input")
            if attempt is not None:
                prepared.claim()
            return prepared
        except BaseException as error:
            # Preserve failure on the already rooted owner. Actual attempt/count/
            # lease retirement runs AFTER these constructor/render frames unwind.
            owner._failure = error
            raise

    @contextmanager
    def tokenizer_scope(self):
        existing = self._tokenizer_owner.get()
        if existing is not None:
            self._check_open()
            yield
            return
        owner = _ScopedTokenizer()
        with self._lock:
            self._check_open()
            if self._tokenizer_scopes:
                raise ProtocolError(f"{self._request_label} client already owns a tokenizer scope", 409)
            self._tokenizer_scopes.add(owner)
        token = self._tokenizer_owner.set(owner)
        try:
            yield
        finally:
            try:
                owner.close()
            finally:
                self._tokenizer_owner.reset(token)
                with self._lock:
                    self._tokenizer_scopes.discard(owner)

    def _encode(self, body, source, *, attempt=None):
        from .responses import _prepared_admission
        prepared = None if attempt is None else attempt._prepared_prompt
        with _prepared_admission(prepared):
            return self._encode_admitted(body, source, attempt=attempt)

    def _encode_admitted(self, body, source, *, attempt=None):
        from .prompt_input import admit_body, check_vocabulary
        body, admitted_input = admit_body(body, self._experiment_budget, experiment=self._declaration)
        if admitted_input is not None:
            check_vocabulary(admitted_input, source.contract["vocabulary"])
        prepared = None if attempt is None else attempt._prepared_prompt
        if prepared is not None:
            try:
                prepared._bind_owned_source(body, source)
                tokenizer, ids = prepared.consume(body, _owned_prompt_source(source))
            except ResponsesError as error:
                raise GatewayError(str(error), param="input") from error
            if not 1 <= len(ids) <= self._experiment_budget.max_input_tokens or any(
                    token >= source.contract["vocabulary"] for token in ids):
                raise GatewayError("prepared input exceeds source/input budget", param="input")
            return tokenizer, ids
        tokenizer = self._tokenizer_owner.get().get(source)
        descriptor = source.tokenizer_descriptor
        try:
            prepared = _prepare_prompt(body, descriptor=descriptor, tokenizer=tokenizer,
                                       source=_owned_prompt_source(source), admitted_input=admitted_input)
        except ResponsesError as error:
            raise GatewayError(str(error), param="input") from error
        # Direct callers already have an owned tokenizer scope. The immutable
        # payload is used here too, without transferring/closing its borrowed tokenizer.
        if attempt is not None:
            prepared.claim()
        _, ids = prepared.consume(body, _owned_prompt_source(source))
        from .prompt_input import _OwnedIds
        if (type(ids) not in (list, tuple, _OwnedIds) or not 1 <= len(ids) <= self._experiment_budget.max_input_tokens
                or any(type(token) is not int or not 0 <= token < source.contract["vocabulary"]
                       for token in ids)):
            raise GatewayError(f"{self._request_label} tokenized input exceeds its complete-table/input budget", param="input")
        if attempt is not None:
            # The generator's lexical tokenizer scope ends before event delivery.
            # Transfer actual custody to the attempt until acceptance/cancellation retires it.
            self._tokenizer_owner.get()._detach(source)
            attempt._prepared_prompt = prepared
        return tokenizer, ids if admitted_input is not None else tuple(ids)

    def _response_input_tokens(self, model, input):
        from contextlib import ExitStack
        from pllm.deployment.resources import reserve_incremental_memory
        from . import tokenizer_admission
        from .responses import _PreparedPromptUse

        with self._lock:
            body = self._admit({"model": model, "input": input})
            cleanup = getattr(self, "_compact_cleanup", None)
            if (self._active is not None or self._tokenizer_scopes
                    or (cleanup is not None and not cleanup.closed)):
                error = ProtocolError("client already owns request/tokenizer cleanup", 409)
                error.annotate_request_failure({"stage": "input_count", "role": "client",
                                              "code": "count_owner_busy", "http_status": None})
                raise error
            slot = _CountPreparation(_PreparedPromptUse._empty())
            self._count_preparation = slot
        try:
            slot.owner._metadata_owner = ExitStack()
            slot.reservation = reserve_incremental_memory(
                tokenizer_admission.DECODER_METADATA_MEMORY_BYTES
                if self._capacity == "decoder" else 1 << 20)
            slot.owner._metadata_owner.enter_context(slot.reservation)
            prepared = self._prepare_request_prompt(body, _count_slot=slot)
            count = len(prepared._payload.ids)
        except BaseException as error:
            # Constructor failures may own native/metadata temporaries only in
            # inactive traceback frames. Retire those under the SAME allowance.
            slot.owner._failure = error
            self._retire_count_preparation(slot, primary=error)
            if isinstance(error, ResponsesError):
                raise GatewayError(str(error), param="input") from error
            raise
        self._retire_count_preparation(slot)
        return count

    def _produce(self, attempt):
        from .responses import _prepared_admission
        from .prompt_input import input_binding_scope
        from .telemetry import private_input_telemetry
        with private_input_telemetry(getattr(attempt, "_private_input", False)), _prepared_admission(attempt._prepared_prompt), input_binding_scope(getattr(attempt, "_input_binding", None)):
            binding = getattr(attempt, "_input_binding", None)
            if binding is not None and binding.source_preview is not None:
                binding.source_preview[2]()
            return self._produce_admitted(attempt)

    def _produce_admitted(self, attempt):
        result = tokenizer = source = None
        ids = ()
        body = attempt.body
        failure_stage = None
        failure_error = None
        try:
            attempt.check_cancelled()
            with self.tokenizer_scope():
                try:
                    failure_stage = "prepare_prompt"
                    self._prepare_request_prompt(body, attempt=attempt)
                    failure_stage = None
                    attempt.check_cancelled()
                    failure_stage = "validate_source"
                    binding = getattr(attempt, "_input_binding", None)
                    preview = None if binding is None else binding.source_preview
                    if preview is not None:
                        preview[2]()
                    source = self._ensure_source()
                    failure_stage = "bind_encode"
                    tokenizer, ids = self._encode(body, source, attempt=attempt)
                    failure_stage = None
                    count = body["max_output_tokens"]
                    attempt.check_cancelled()
                    with self._lock:
                        self.audit.generation_requested_output_tokens += count
                        self.audit.generation_requested_prefill_tokens += len(ids)
                        self.audit.generation_requested_decode_steps += count - 1
                        self.audit.begin_transport()
                    try:
                        failure_stage = "transport"
                        result = self._execute(source, ids, count, attempt)
                    finally:
                        # Never label an audit-cleanup failure as transport.
                        transport_stage = failure_stage
                        failure_stage = None
                        with self._lock:
                            self.audit.finish_transport(attempt.transport_audit)
                        failure_stage = transport_stage
                    failure_stage = None
                    attempt.check_cancelled()
                    failure_stage = "accept_result"
                    self._validate_result(result, source, ids, count)
                    failure_stage = None
                except ProtocolError as error:
                    # Scope retirement can replace this error. Only label the
                    # same exception that actually escaped an instrumented call.
                    failure_error = error
                    raise
                if self._result_hook is not None:
                    self._result_hook(result)
                attempt.check_cancelled()
                text = tokenizer.decode(list(result.selected))
                if type(text) is not str or len(text) > _OUTPUT_BYTES or len(text.encode()) > _OUTPUT_BYTES:
                    raise ProtocolError(f"{self._request_label} decoded output exceeds its text limit")
                response = Response.text_response(model=self.default_model, text=text,
                                                   input_tokens=len(ids), output_tokens=count)
                for name, value in _response_contract_fields(body, max_output_tokens=count).items():
                    setattr(response, name, value)
                # EOS is a selected token, never an early stop in this contract.
                response.status = "incomplete"
                response.incomplete_details = {"reason": "max_output_tokens"}
                events = tuple(response_events(response, [text] if text else []))
                with self._lock:
                    self._check_open()
                    attempt.check_cancelled()
                    if response.store:
                        record_count, record_bytes = self._response_record_limits()
                        payload = response.model_dump_json().encode()
                        self.records[response.id] = payload
                        while len(self.records) > record_count or sum(map(len, self.records.values())) > record_bytes:
                            self.records.popitem(last=False)
                    attempt.response_id = response.id
                    self.audit.generation_completed_responses += 1
                    self.audit.generation_output_tokens += count
                    self.audit.generation_decode_output_tokens += count - 1
                    self.audit.generation_executed_decode_steps += count - 1
                    self.audit.generation_remote_prefill_tokens += len(ids)
                    self.audit.generation_remote_decode_steps += count - 1
                    self._attribute_generation(attempt.transport_audit or {})
                return events
        except BaseException as error:
            if (self._execution_failure_code is not None
                    and isinstance(error, ProtocolError) and error is failure_error
                    and failure_stage is not None):
                error.annotate_request_failure({"stage": failure_stage, "role": "client",
                                                "code": self._execution_failure_code, "http_status": None})
            self._clear_request_failure_frames(error)
            raise
        finally:
            # No accepted logits/KV in the iterator, client cache, or error frame.
            result = tokenizer = source = body = None
            failure_error = None
            ids = ()
            attempt.body = None

    def _delivery_body(self, body):
        from .prompt_input import admit_body
        body, _ = admit_body(body, self._experiment_budget,
            requests=getattr(self, "_token_input_requests", 0) + 1, experiment=self._declaration)
        return body

    def _events_for_attempt(self, body, attempt):
        from .responses import _prepared_admission, _prepared_prompt_request
        with _prepared_admission(_prepared_prompt_request.get()):
            from .prompt_input import (admit_body, bind_input, input_binding_scope, _input_binding,
                                       retain_source_preview)
            with self._lock:
                owned, admitted = admit_body(body, self._experiment_budget,
                    requests=getattr(self, "_token_input_requests", 0) + 1, experiment=self._declaration)
            if admitted is None:
                return self._admitted_events(owned, attempt=attempt)
            binding = _input_binding.get()
            if binding is None:
                binding = bind_input(self._declaration, self._declaration, admitted)
            with input_binding_scope(binding):
                from .response_execution import preflight_token_source
                preview = binding.source_preview
                if preview is None:
                    preview = preflight_token_source(self._declaration, (admitted,))
                if preview is not None:
                    preview[2]()
            with input_binding_scope(retain_source_preview(binding, preview)):
                return self._admitted_events(owned, attempt=attempt)

    def _admitted_events(self, body, *, attempt=None):
        if attempt is None:
            attempt = self._reserve_attempt(body)
        with self._lock:
            if (type(attempt) is not _Attempt or attempt.owner is not self
                    or self._active is not attempt or attempt._admission_committed
                    or attempt.closed or attempt._retired):
                raise ProtocolError("request requires its original exclusive seat", 409)
            from .prompt_input import admit_body
            used = getattr(self, "_token_input_requests", 0)
            body, admitted_input = admit_body(body, self._experiment_budget, requests=used + 1,
                                              experiment=self._declaration)
            attempt.body = self._admit(body)
            attempt.streaming = attempt.body.get("stream", False)
            from .prompt_input import _input_binding
            attempt._input_binding = _input_binding.get()
            attempt._claim_prepared()
            if admitted_input is not None:
                self._token_input_requests = used + 1
            attempt._admission_committed = True
            attempt.cancellation.register(attempt)
        return attempt

    def continuation_response(self, response_id):
        raise _unsupported("previous_response_id", f"{self._request_label} does not retain continuation state")

    def prepared_inventory_status(self, model):
        self._model(model)
        return {"status": "not-applicable", "capacity": 0, "available": 0,
                "reserved": 0, "burned": 0}

    def preprocess(self, model, count=0, *, stages=None):
        self._model(model)
        raise _unsupported("preprocess", f"{self._request_label} has no preparation inventory")

    def prepare_response(self, model, input, max_output_tokens, *, instructions=None, store=True):
        self._model(model)
        raise _unsupported("prepare_response", f"{self._request_label} admits material within each exclusive request; no preparation inventory")

    def prepared_rows_for_response(self, model, input, max_output_tokens, *, instructions=None, store=True):
        self._model(model)
        raise _unsupported("prepared_rows_for_response", f"{self._request_label} has no preparation inventory")

    def _clear_owned_state(self):
        from .planned_client import _WorkerOutcome, _capture_worker, _resolve_owned, _settle_owned
        with self._lock:
            if getattr(self, "_count_preparation", None) is not None:
                return
            cleanup = getattr(self, "_compact_cleanup", None)
            if cleanup is not None and not cleanup.closed:
                return  # _Attempt retirement cannot erase failed cleanup custody.
            failed = getattr(self, "_failed_request_cleanup", None)
            if failed is not None and failed.pending_retirement:
                return
            self._compact_cleanup = None
            self._failed_request_cleanup = None
            scopes = tuple(self._tokenizer_scopes)
        outcome = _WorkerOutcome()
        for owner in scopes:
            stage = _capture_worker(owner.close)
            if stage.error is None:
                with self._lock:
                    self._tokenizer_scopes.discard(owner)
            outcome = _settle_owned(outcome, secondary=(stage,))
        if outcome.error is not None:
            return _resolve_owned(outcome, primary=sys.exception())
        with self._lock:
            self.records.clear()
            self._source = self._result_hook = None
            self._source_checked = False


__all__ = ["ProtectedClient"]
