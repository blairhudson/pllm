"""Bounded Responses lifecycle with final-only two-holder FSS disclosure."""
import math
import time

from .client import ProtocolError
from .fss_protocol import HOLDERS, PEER_COUNTERS, ROLES, clear_failure_frames
from .protected_client import ProtectedClient, _counter_fields, _ProtectedAudit
from .request_lifecycle import _Attempt


_STORAGE = frozenset(f"fss_storage.{role}.{direction}_bytes"
                     for role in HOLDERS for direction in ("read", "write"))


class _FssAudit(_ProtectedAudit):
    def to_dict(self):
        with self._lock:
            result = super().to_dict()
            result.update({key: value for key, value in self._totals.items()
                           if key in _STORAGE and value is not None})
            return result


class _FssControlDiagnostics:
    @staticmethod
    def record_boundary(attempt, role, action, status):
        """Keep one sanitized marker, relative to the first control boundary."""
        try:
            if attempt.closed or attempt.owner._active is not attempt or attempt._diagnostic_failed:
                return
            from .benchmark_failure import sanitize_fss_control_boundary
            if sanitize_fss_control_boundary((role, action, status, 0.0)) is None:
                attempt._diagnostic_boundary = None
                return
            now = time.monotonic()
            if type(now) not in (int, float) or not math.isfinite(now):
                attempt._diagnostic_boundary = None
                return
            origin = now if attempt._diagnostic_origin is None else attempt._diagnostic_origin
            marker = (role, action, status, now - origin)
            if sanitize_fss_control_boundary(marker) is not None:
                attempt._diagnostic_origin = origin
                attempt._diagnostic_boundary = marker
            else:
                attempt._diagnostic_boundary = None
        except BaseException:
            attempt._diagnostic_boundary = None

    @classmethod
    def fail_boundary(cls, attempt):
        """Report only immutable data before native/HTTP cleanup."""
        try:
            state = (attempt._diagnostic_boundary, attempt._diagnostic_failed,
                     attempt.closed, attempt.owner._active is attempt)
            cls.observe_failure(attempt, state, getattr(attempt.owner, "_request_failure_observer", None))
        except BaseException:
            pass  # Preserve the original source/transport exception.

    @staticmethod
    def observe_failure(attempt, state, observer):
        marker, failed, closed, active = state
        if failed or closed or not active:
            return
        # A failure between calls must not relabel a validated operation.
        if marker is not None and marker[2] == "entered":
            marker = (marker[0], marker[1], "failed", marker[3])
        attempt._diagnostic_boundary = marker
        attempt._diagnostic_failed = True
        if observer is not None:
            observer(marker)


class FssClient(ProtectedClient):
    runtime_id = "compiled_fss_v1"
    _request_label = "GKM"  # Preserve existing request error text.
    _request_diagnostics = _FssControlDiagnostics
    _clear_request_failure_frames = staticmethod(clear_failure_frames)
    _audit_type = _FssAudit
    role_names = ROLES
    from .tokenizer_admission import _DescriptorPolicy
    _prompt_descriptor_policy = _DescriptorPolicy.FSS
    counter_fields = _counter_fields(role_names) | PEER_COUNTERS | _STORAGE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from .fss_transport import timeout_limit
        maximum = timeout_limit(self._capacity)
        if self.timeout > maximum:
            raise ValueError(f"FuseFSS request lifetime exceeds {maximum} seconds")
        self._completed_program = None

    @staticmethod
    def _request_capacity(experiment):
        from pllm.profiles import _fss_policy

        policy = _fss_policy(experiment.pipeline)
        if policy is None:
            raise ValueError("FuseFSS runtime requires its complete component policy")
        return policy.capacity

    @property
    def _fss_failure_observer(self):
        return self._request_failure_observer

    @_fss_failure_observer.setter
    def _fss_failure_observer(self, observer):
        self._request_failure_observer = observer

    def _fss_control_snapshot(self):
        if not self._lock.acquire(blocking=False):
            return None
        try:
            attempt = self._active
            return (attempt._diagnostic_boundary
                    if type(attempt) is _Attempt and not attempt.closed else None)
        finally:
            self._lock.release()

    @classmethod
    def _resolve_prompt_source(cls, declaration):
        from .fss_source import resolve_client_source
        return resolve_client_source(declaration)

    def _ensure_source(self):
        from .fss_source import FrozenFssSource
        from .fss_transport import transport_capacity
        with self._lock:
            self._check_open()
            if not self._source_checked:
                source = self._source or self._resolve_prompt_source(self._declaration)
                if not isinstance(source, FrozenFssSource):
                    raise TypeError("FuseFSS requires its admitted source metadata")
                if transport_capacity(source.contract) != self._capacity:
                    raise ValueError("FuseFSS native source capacity differs from Experiment")
                source.runtime_contract(self._declaration, self._experiment_budget.max_input_tokens,
                                        self._experiment_budget.max_new_tokens)
                self._source, self._source_checked = source, True
            return self._source

    def _execute(self, source, ids, count, attempt):
        from .fss_benchmark_audit import active_exact_check

        exact = active_exact_check.get()
        options = {}
        if exact is not None:
            exact.require_source(source, ids, count)
            options["work_deadline"] = exact.work_deadline
            if exact.program_pins is not None:
                options["admitted_manifests"] = exact.require_manifests
        from .fss_transport import execute_request
        self._completed_program = None
        def completed(manifest):
            self._completed_program = manifest
        return execute_request(self._declaration, source, ids, count,
                               self.role_connections, self.timeout, attempt,
                               completed_program=completed, **options)

    def _validate_result(self, result, source, ids, count):
        from .fss_transport import FssResult
        if (type(result) is not FssResult or len(result.selected) != count
                or any(type(token) is not int or not 0 <= token < source.contract["vocabulary"]
                       for token in result.selected)):
            raise ProtocolError("FuseFSS final output differs from the admitted request")
        from .fss_benchmark_audit import active_exact_check

        exact = active_exact_check.get()
        if exact is not None:
            exact.check(result, source, ids, count)

    def list_models(self):
        source = self._ensure_source()
        return {"object": "list", "data": [{"id": self.default_model, "object": "model",
            "owned_by": "client", "context_length": source.contract["maximum_sequence"], "runtime": {
                "client_runtime": self.runtime_id, "privacy_mode": "fss_public",
                "numeric_profile": source.contract["numeric_profile"],
                "generation_policy": "fixed_length_greedy", "streaming": "buffered_final_ids",
                "state": "additive_private_full_prefix", "kv_reuse": False, "verification": None,
                "checkpoint_digest": source.checkpoint_digest, "source_lock_digest": source.source_lock_digest,
                "tokenizer_digest": source.tokenizer_digest,
            }}]}
