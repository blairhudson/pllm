"""Responses adapter for native request-verified GKM execution."""

from __future__ import annotations

import math

from .client import ProtocolError
from .delegated_decoder import GkmDecoderResult, result_payload_limit
from .delegated_protocol import BATCH_EXECUTIONS, clear_failure_frames
from .protected_client import ProtectedClient, _ProtectedAudit, _counter_fields, _RECORD_COUNT, _RECORD_BYTES
from .tokenizer_admission import _DescriptorPolicy


_ROLES = ("worker_a", "worker_b")
_COUNTER_FIELDS = _counter_fields(_ROLES)
_ROLE_FIELDS = frozenset(name for name in _COUNTER_FIELDS if name.startswith("role_link."))
_BATCH_TRANSPORT_FIELDS = frozenset({"batch_exchanges", "native_scalar_claims"})


def _admit_source(experiment):
    from .delegated_source import admit_source

    return admit_source(experiment)


def _execute_request(experiment, source, token_ids, output_tokens, connections, timeout, cancelled):
    from .delegated_transport import execute_request

    return execute_request(experiment, source, token_ids, output_tokens,
                           connections, timeout, cancelled)


class _DelegatedAudit(_ProtectedAudit):
    _extra_transport_fields = _BATCH_TRANSPORT_FIELDS

    def __init__(self, lock, fields=_COUNTER_FIELDS):
        super().__init__(lock, fields)


class DelegatedClient(ProtectedClient):
    runtime_id = "compiled_gkm_v1"
    _request_label = "GKM"
    _execution_failure_code = "gkm_stage_failed"
    _clear_request_failure_frames = staticmethod(clear_failure_frames)
    _prompt_descriptor_policy = _DescriptorPolicy.DELEGATED
    _audit_type = _DelegatedAudit
    role_names = _ROLES
    counter_fields = _COUNTER_FIELDS

    def __init__(self, experiment, role_connections, timeout=60.0, source=None, *, approved=None):
        if approved is not None:
            from .delegated_publication import _ApprovedPublication, _check_candidate, _require_scalar_full

            if type(approved) is not _ApprovedPublication:
                raise TypeError("GKM client requires an immutable publication input")
            _require_scalar_full(experiment)
            _check_candidate(approved.candidate, self._request_capacity(experiment))
        super().__init__(experiment, role_connections, timeout=timeout, source=source)
        self._approved_publication = approved

    @staticmethod
    def _request_capacity(experiment):
        return experiment.pipeline.components["linear"].params.get("capacity", "capsule")

    @staticmethod
    def _response_record_limits():
        return _RECORD_COUNT, _RECORD_BYTES

    def _configure_counter_fields(self, experiment):
        if experiment.pipeline.components["linear"].params.get("execution") in BATCH_EXECUTIONS:
            self.counter_fields = self.counter_fields | _BATCH_TRANSPORT_FIELDS

    def _validate_transport_audit(self, counters):
        if (_BATCH_TRANSPORT_FIELDS <= self.counter_fields
                and "online_steps" in counters and "native_scalar_claims" in counters
                and counters["online_steps"] != counters["native_scalar_claims"]):
            raise ValueError("GKM transport audit scalar-step counters differ")

    def _attribute_generation(self, snapshot):
        phase_fields = ("generation_prefill_online_body_bytes", "generation_decode_online_body_bytes")
        online_fields = tuple(name for name in _ROLE_FIELDS if ".online_" in name)
        if (all(name in snapshot for name in (*phase_fields, *online_fields))
                and sum(snapshot[name] for name in phase_fields)
                == sum(snapshot[name] for name in online_fields)):
            self.audit.generation_attribution_supported_responses += 1

    @classmethod
    def _resolve_prompt_source(cls, declaration):
        return _admit_source(declaration)

    def _ensure_source(self):
        with self._lock:
            self._check_open()
            if not self._source_checked:
                source = self._source if self._source is not None else self._resolve_prompt_source(self._declaration)
                contract = source.contract
                expanded = self._capacity == "decoder"
                if (source.model != self._declaration.pipeline.model
                        or getattr(source, "capacity", "capsule") != self._capacity
                        or contract["input_rows"] != self._experiment_budget.max_input_tokens
                        or contract["decode_steps"] != self._experiment_budget.max_new_tokens - 1
                        or not 1 <= contract["vocabulary"] <= (262144 if expanded else 256)
                        or not 0 < source.source_float32_bytes <= (4 << 30 if expanded else 8 << 20)):
                    raise ValueError("GKM source differs from the admitted Experiment")
                result_payload_limit(contract, capacity=self._capacity)
                self._source, self._source_checked = source, True
            return self._source

    def _validate_result(self, result, source, ids, count):
        """Check bounded transport shape; native finish is the verification authority."""
        if not isinstance(result, GkmDecoderResult):
            raise ProtocolError("GKM transport did not return an accepted decoder result")
        position = len(ids) + count - 1
        cfg = source.config
        cfg = cfg.get("text_config", cfg)
        heads = cfg.get("num_key_value_heads", cfg["num_attention_heads"])
        width = (cfg["head_dim"] if cfg["model_type"] == "qwen3"
                  else cfg["hidden_size"] // cfg["num_attention_heads"])
        shape = (position, heads, width)
        if (type(result.acceptance) is not bytes or not 0 < len(result.acceptance) <= 16 << 10
                or type(result.selected) is not tuple or len(result.selected) != count
                or any(type(t) is not int or not 0 <= t < source.contract["vocabulary"] for t in result.selected)
                or type(result.executed) is not tuple or result.executed != ids + result.selected[:-1]
                or type(result.position) is not int or result.position != position
                or type(result.logits) is not tuple or len(result.logits) != count
                or any(type(row) is not bytes or len(row) != 4 * source.contract["vocabulary"]
                       for row in result.logits)
                or type(result.kv) is not tuple or len(result.kv) != cfg["num_hidden_layers"]):
            raise ProtocolError("GKM accepted result differs from the fixed-length full-state contract")
        size = sum(map(len, result.logits)) + len(result.acceptance)
        for row in result.kv:
            if (type(row) is not tuple or len(row) != 3 or row[0] != shape
                    or any(type(data) is not bytes or len(data) != math.prod(shape) * 4 for data in row[1:])):
                raise ProtocolError("GKM accepted full-KV shape differs from the request")
            size += len(row[1]) + len(row[2])
        if size > result_payload_limit(source.contract, capacity=self._capacity):
            raise ProtocolError("GKM accepted result exceeds its bounded owner")

    def _execute(self, source, ids, count, attempt):
        if self._approved_publication is not None:
            from .delegated_transport import execute_request

            return execute_request(self._declaration, source, ids, count,
                                   self.role_connections, self.timeout, attempt,
                                   approved=self._approved_publication)
        return _execute_request(self._declaration, source, ids, count,
                                self.role_connections, self.timeout, attempt)

    def list_models(self):
        from pllm.protocols import OpenWeightVerifiableOutsourcing

        source = self._ensure_source()
        runtime = {
            "client_runtime": "compiled_gkm_v1", "privacy_mode": "gkm_public",
            "protocol": "gkm_i16_q11_ring64", "generation_policy": "fixed_length_greedy",
            "verification_window": "request_end", "streaming": "buffered_until_verified",
            "sharing": self._declaration.pipeline.components["linear"].params["sharing"],
            "kv_reuse": False, "kv": "full", "output_head": "full",
            "lookup_dtype": "original_float32", "eos_policy": "fixed_count",
            "numeric_profile": OpenWeightVerifiableOutsourcing.NUMERIC_PROFILE,
            "local_numeric_profile": OpenWeightVerifiableOutsourcing.LOCAL_NUMERIC_PROFILE,
            "checkpoint_digest": source.checkpoint_digest,
            "source_lock_digest": source.source_lock_digest,
            "tokenizer_digest": source.tokenizer_digest,
        }
        return {"object": "list", "data": [{"id": self.default_model, "object": "model",
                "owned_by": "client", "runtime": runtime,
                "context_length": source.source.manifest.context_length}]}


__all__ = ["DelegatedClient"]
