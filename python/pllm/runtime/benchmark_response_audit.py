"""Bounded exact full-KV/logit/sampler audit for ordinary cold response targets.

Only salted commitments escape. The measured client owns hashing and the fixed
public greedy sampler fixture; cryptographic random generators are untouched.
"""
from contextlib import contextmanager
import hashlib
import hmac
from itertools import islice
import json
import struct
import threading
import weakref

import numpy as np

from pllm._benchmark_contract import TargetUnavailable

_LOCK = threading.Lock()
MAX_SELECTIONS = 64
SAMPLER_SEED = 42
GKM_AUDIT_SCHEMA = "pllm.response_state_audit.gkm.v1"
_GKM_OWNER = None


def state_audit_admission(report, memory_bytes, *, enforced_wan):
    """Price bounded audit records and hash/conversion scratch before execution."""
    import copy
    from .benchmark_memory import admit_memory, host_memory

    estimate = copy.deepcopy(report["estimate"])
    extra = 32 << 20
    estimate["client_peak_bytes"] += extra
    estimate["native_total_peak_bytes"] += extra
    estimate["components"]["response_state_audit_bytes"] = extra
    return admit_memory(estimate, host_memory(), backend="native", enforced_wan=enforced_wan,
                        memory_budget_bytes=memory_bytes)


def _commit(salt, value):
    return hmac.new(salt, json.dumps(value, sort_keys=True, separators=(",", ":")).encode(),
                    hashlib.sha256).hexdigest()


def _array_chunks(array):
    return np.nditer(array, flags=["external_loop", "buffered", "zerosize_ok"],
                     op_flags=["readonly"], order="C", buffersize=16384)


def _array(digest, array, *, reject_nonfinite=None):
    digest.update(json.dumps([array.shape, array.dtype.str], separators=(",", ":")).encode())
    for chunk in _array_chunks(array):
        if reject_nonfinite is not None and not np.isfinite(chunk).all():
            reject_nonfinite()
        digest.update(chunk.tobytes())


def _full_state_seed(salt, logits):
    digest = hmac.new(salt, b"pllm.response-full-state.v1\0", hashlib.sha256)
    _array(digest, logits)
    return digest


def _extend_kv_commitment(digest, caches, *, prefix=None, reject_nonfinite=None):
    checked = 0
    for cache in caches:
        length = cache.length if prefix is None else prefix
        for array in (cache.key[:length], cache.value[:length]):
            _array(digest, array, reject_nonfinite=reject_nonfinite)
            checked += array.size
    return checked


def _full_state_commitment(salt, logits, caches):
    digest = _full_state_seed(salt, logits)
    checked = _extend_kv_commitment(digest, caches)
    return digest.hexdigest(), logits.size + checked


class _GkmRequestAudit:
    """Trusted, consuming request instrumentation; retains commitments only."""

    def __init__(self, owner, contract, tokens):
        self.owner = owner
        self.initial_count = len(tokens)
        self.initial_commit = _commit(owner.salt, tokens)
        self.count = contract["decode_steps"] + 1
        self.vocabulary = contract["vocabulary"]
        numeric = {key: contract[key] for key in ("numeric_profile", "local_numeric_profile")}
        numeric["config_digest"] = contract["plan"]["config_digest"]
        self.record = {
            "numeric_body_fingerprint": hashlib.sha256(json.dumps(
                numeric, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "temperature": 0, "sampler_kind": "deterministic_argmax_no_rng",
            "generation_policy": "fixed_length_greedy", "eos_policy": "fixed_count",
            "cryptographic_randomness_frozen": False, "selections": [], "failed": False,
        }

    def selection(self, request, vector, token, executed):
        # This method is called only by the trusted decoder, never a user callback.
        with self.owner.lock:
            if self.owner.closed or self.record is None:
                raise TargetUnavailable("response_state_audit_retired")
            rows = self.record["selections"]
            position = self.initial_count + len(rows)
            if (len(rows) >= self.count or request.position != position
                    or len(executed) != position
                    or _commit(self.owner.salt, executed[:self.initial_count]) != self.initial_commit
                    or not request.caches or type(vector) is not bytes
                    or len(vector) != self.vocabulary * 4 or type(token) is not int):
                raise TargetUnavailable("response_state_audit_incomplete", status="failed")
            logits = np.frombuffer(vector, dtype="<f4")
            if not np.isfinite(logits).all() or token != int(np.argmax(logits)):
                raise TargetUnavailable("state_audit_requires_bounded_greedy_full_kv")
            digest = hmac.new(self.owner.salt, b"pllm.response-gkm-full-state.v1\0", hashlib.sha256)
            _array(digest, logits)
            checked, lengths = logits.size, []
            for cache in request.caches:
                if cache.length != position:
                    raise TargetUnavailable("response_state_audit_incomplete", status="failed")
                lengths.append(cache.length)
                for array in (cache.key[:cache.length], cache.value[:cache.length]):
                    if array.dtype != np.dtype("<f4") or array.shape[0] != position:
                        raise TargetUnavailable("state_audit_requires_bounded_greedy_full_kv")
                    _array(digest, array)
                    checked += array.size
            selected = _commit(self.owner.salt, token)
            rows.append({"position": position, "cache_lengths": lengths,
                "checked_values": checked, "logits_and_active_kv": digest.hexdigest(),
                "executed_history": _commit(self.owner.salt, executed),
                "executed_token_count": position, "selected_token": selected,
                "pending_selected_token": selected})

    def accept(self, result):
        with self.owner.lock:
            if self.owner.closed or self.record is None:
                raise TargetUnavailable("response_state_audit_retired")
            rows = self.record["selections"]
            if (len(rows) != self.count or type(result.acceptance) is not bytes
                    or not 0 < len(result.acceptance) <= 16 << 10
                    or len(result.selected) != self.count
                    or result.position != self.initial_count + self.count - 1
                    or len(result.executed) != result.position
                    or _commit(self.owner.salt, result.executed[:self.initial_count]) != self.initial_commit
                    or result.executed[self.initial_count:] != result.selected[:-1]
                    or any(row["selected_token"] != _commit(self.owner.salt, token)
                           for row, token in zip(rows, result.selected, strict=True))):
                raise TargetUnavailable("response_state_audit_incomplete", status="failed")
            self.owner.accepted = self.record
            self.record = None

    def close(self):
        with self.owner.lock:
            if self.record is not None:
                self.record["selections"].clear()
                self.record = None


class _GkmAuditOwner:
    def __init__(self, salt):
        self.salt, self.lock = salt, threading.Lock()
        self.closed = self.claimed = False
        self.accepted = None

    def begin(self, contract, tokens, decode_tokens):
        with self.lock:
            if self.closed or self.claimed:
                self.accepted = None
                raise TargetUnavailable("state_audit_requires_one_response_runtime")
            self.claimed = True
            if (decode_tokens is not None or not 1 <= contract["decode_steps"] + 1 <= MAX_SELECTIONS
                    or type(tokens) is not tuple or not 1 <= len(tokens) <= 512
                    or any(type(token) is not int or not 0 <= token < contract["vocabulary"] for token in tokens)):
                raise TargetUnavailable("state_audit_requires_bounded_greedy_full_kv")
            return _GkmRequestAudit(self, contract, tokens)


def _begin_gkm_request_audit(contract, tokens, decode_tokens):
    """Internal decoder seam. Disabled execution allocates no audit owner/state."""
    owner = _GKM_OWNER
    return None if owner is None else owner.begin(contract, tokens, decode_tokens)


@contextmanager
def _gkm_response_state_audit(salt):
    # Process-wide like the prepared instrumentation: dashboard executes on a
    # different thread. The shared lock excludes overlapping audit scopes.
    global _GKM_OWNER
    if type(salt) is not bytes or len(salt) != 32:
        raise ValueError("state audit requires a private cohort salt")
    if not _LOCK.acquire(blocking=False):
        raise TargetUnavailable("concurrent_response_state_audit")
    owner, records = _GkmAuditOwner(salt), []
    _GKM_OWNER = owner
    try:
        yield records
        with owner.lock:
            if owner.accepted is not None:
                records.append(owner.accepted)
    finally:
        with owner.lock:
            owner.closed = True
            owner.accepted = None
        _GKM_OWNER = None
        _LOCK.release()


@contextmanager
def response_state_audit(salt, *, runtime_kind=None):
    if runtime_kind == "gkm":
        with _gkm_response_state_audit(salt) as records:
            yield records
        return
    from .client import RuntimeClient
    from .semantic_executor import SemanticDecoderRuntime
    from .transformer_client import LayerCache, MaskedTransformerClientRuntime

    if type(salt) is not bytes or len(salt) != 32:
        raise ValueError("state audit requires a private cohort salt")
    if not _LOCK.acquire(blocking=False):
        raise TargetUnavailable("concurrent_response_state_audit")
    original = MaskedTransformerClientRuntime.sample
    original_forward = SemanticDecoderRuntime._forward
    original_evict = RuntimeClient.evict_response
    owners = weakref.WeakKeyDictionary()
    records = _SemanticAuditRecords()

    def forward(runtime, ids, **kwargs):
        trajectory = records.trajectory
        if trajectory is None:
            return original_forward(runtime, ids, **kwargs)
        trajectory.before_forward(runtime, ids, **kwargs)
        try:
            result = original_forward(runtime, ids, **kwargs)
        except BaseException:
            trajectory.failed = True
            raise
        trajectory.after_forward(runtime, int(ids.size), result,
                                 final_logits_only=kwargs.get("final_logits_only", False))
        return result

    def evict(client, response_id):
        trajectory = records.trajectory
        if trajectory is None:
            return original_evict(client, response_id)
        state = client._transformer_conversations.get(response_id)
        original_evict(client, response_id)
        if state is not None:
            trajectory.retire(state, records, evicted=response_id not in client._transformer_conversations)

    def sample(runtime, logits, **kwargs):
        trajectory = records.trajectory
        if (not isinstance(runtime, SemanticDecoderRuntime)
                or (trajectory is None and (
                    not runtime.caches or len(runtime.caches) != runtime.layers
                    or any(type(cache) is not LayerCache for cache in runtime.caches)))
                or kwargs.get("temperature", 0) != 0):
            raise TargetUnavailable("state_audit_requires_bounded_greedy_full_kv")
        if runtime not in owners:
            if records:
                raise TargetUnavailable("state_audit_requires_one_response_runtime")
            record = {"sampler_seed": SAMPLER_SEED, "temperature": 0,
                      "numeric_body_fingerprint": runtime.bundle.privacy.get("body_fingerprint"),
                      "cryptographic_randomness_frozen": False, "selections": [], "failed": False}
            records.append(record)
            owners[runtime] = (runtime.rng, record)
            runtime.rng = np.random.default_rng(SAMPLER_SEED)
        _, record = owners[runtime]
        try:
            rows = record["selections"]
            if len(rows) >= MAX_SELECTIONS:
                raise TargetUnavailable("state_audit_requires_bounded_greedy_full_kv")
            # The inherited semantic sampler uses first-index argmax over all
            # logits. BOS is eligible; EOS is eligible but ends SDK emission.
            if trajectory is not None:
                digest, checked = trajectory.before_sample(runtime, logits)
            else:
                if logits.shape != (int(runtime.cfg["vocab_size"]),) or not np.isfinite(logits).all():
                    raise TargetUnavailable("state_audit_requires_bounded_greedy_full_kv")
                digest, checked = _full_state_commitment(salt, logits, runtime.caches)
            expected = int(np.argmax(logits))
            lengths = [cache.length for cache in runtime.caches]
            before = _commit(salt, runtime.rng.bit_generator.state)
            token = original(runtime, logits, **kwargs)
            after = _commit(salt, runtime.rng.bit_generator.state)
            if type(token) is not int or token != expected or before != after:
                _semantic_audit_failed()
            rows.append({"position": runtime.position, "cache_lengths": lengths,
                 "checked_values": checked, "logits_and_active_kv": digest,
                "selected_token": _commit(salt, token), "rng_before": before, "rng_after": after})
            if trajectory is not None:
                trajectory.after_sample(rows, token == int(runtime.cfg["eos_token_id"]))
            if runtime._boundary is not None:
                # One bounded latest public snapshot, not per-token payloads or
                # an unbounded trace. Existing audit scratch prices this owner.
                record["private_boundary_head"] = runtime._boundary.head_output_accounting
            return token
        except BaseException:
            record["failed"] = True
            raise

    try:
        MaskedTransformerClientRuntime.sample = sample
        SemanticDecoderRuntime._forward = forward
        RuntimeClient.evict_response = evict
        yield records
    except BaseException:
        for record in records:
            record["failed"] = True
        raise
    finally:
        MaskedTransformerClientRuntime.sample = original
        SemanticDecoderRuntime._forward = original_forward
        RuntimeClient.evict_response = original_evict
        records.trajectory = None
        for runtime, (rng, _) in tuple(owners.items()):
            runtime.rng = rng
        owners.clear()
        _LOCK.release()


def _semantic_audit_failed():
    raise TargetUnavailable("response_state_audit_incomplete", status="failed")


class _SemanticAuditRecords(list):
    """Live witness within the existing audit scope; only its rows are published."""
    trajectory = None

    def _run_cold_response(self, salt, limit, run):
        self.trajectory = _ColdSemanticTrajectory(salt, limit)
        try:
            report = run()
            self.trajectory.require_report(self, report)
            return report
        finally:
            self.trajectory = None


class _ColdSemanticTrajectory:
    """Bind phase transitions with scalar geometry and keyed state commitments."""

    def __init__(self, salt, limit):
        if type(limit) is not int or not 1 <= limit <= MAX_SELECTIONS:
            _semantic_audit_failed()
        self.salt = salt
        self.limit = limit
        self.runtime = None
        self.vocabulary = 0
        self.position = 0
        self.awaiting_sample = False
        self.state_seed = None
        self.state_commitment = None
        self.prompt_count = 0
        self.prompt_commitment = None
        self.kv_geometry = {}
        self.feedback = None
        self.pending = ()
        self.terminal = False
        self.eos = False
        self.retired = False
        self.failed = False

    def reject(self):
        self.failed = True
        _semantic_audit_failed()

    def _commit_prompt(self, ids):
        digest = hmac.new(self.salt, b"pllm.response-prompt-ids.v1\0", hashlib.sha256)
        try:
            for token in islice(ids, self.prompt_count):
                digest.update(struct.pack(">q", token))
        except struct.error:
            self.reject()
        return digest.digest()

    def _bind_kv_geometry(self, runtime):
        # Use the same bound state declarations as semantic snapshot restore.
        # IR [batch, heads, sequence, feature] becomes [capacity, heads, feature].
        for state in runtime._graphs["decode"]["state_inputs"]:
            layer, kind, shape = state["layer"], state["kind"], state["shape"]
            owner = (layer, kind)
            if (type(layer) is not int or not 0 <= layer < runtime.layers
                    or kind not in ("key", "value") or owner in self.kv_geometry
                    or len(shape) != 4 or shape[0] != 1):
                self.reject()
            self.kv_geometry[owner] = (shape[1], shape[3])
        if not self.kv_geometry or len(self.kv_geometry) != 2 * runtime.layers:
            self.reject()

    def _require_full_kv(self, caches, shared_kv):
        from .transformer_client import LayerCache

        if (shared_kv or len(caches) * 2 != len(self.kv_geometry)
                or len({id(cache) for cache in caches}) != len(caches)
                or any(type(cache) is not LayerCache or cache.length != self.position
                       for cache in caches)):
            self.reject()
        arrays = []
        for (layer, kind), shape in self.kv_geometry.items():
            array = getattr(caches[layer], kind)
            if (not isinstance(array, np.ndarray) or array.dtype != np.float32
                    or array.ndim != 3 or array.shape[0] < self.position or array.shape[1:] != shape):
                self.reject()
            # Check storage overlap even in writable spare rows, without
            # inspecting their contents or rejecting disjoint strided views.
            try:
                if any(np.shares_memory(array, prior, max_work=1024) for prior in arrays):
                    self.reject()
            except np.exceptions.TooHardError:
                self.reject()
            arrays.append(array)

    def _require_logits(self, logits, shape):
        if (not isinstance(logits, np.ndarray) or logits.dtype != np.float32
                or logits.shape != shape):
            self.reject()

    def before_forward(self, runtime, ids, *, continuation=False, **_):
        if (self.failed or self.terminal or self.awaiting_sample
                or continuation or runtime.position != self.position):
            self.reject()
        if self.runtime is None:
            self.runtime = weakref.ref(runtime)
            self.vocabulary = int(runtime.cfg["vocab_size"])
            if (self.vocabulary < 1 or ids.ndim != 1
                    or not 1 <= ids.size <= runtime._graphs["prefill"]["query_sequence"]):
                self.reject()
            self.prompt_count = int(ids.size)
            self.prompt_commitment = self._commit_prompt(ids)
            self._bind_kv_geometry(runtime)
        else:
            if (self.runtime() is not runtime or ids.shape != (1,)
                    or _commit(self.salt, int(ids[0])) != self.feedback):
                self.reject()
            self._require_full_kv(runtime.caches, runtime.shared_kv)
            self._require_preserved_prefix(runtime.caches, self.position)
        self.feedback = None

    def _require_preserved_prefix(self, caches, position):
        # Start from the previous logits hash state, so the same commitment can
        # check the prior active rows without retaining logits or cache arrays.
        digest = self.state_seed.copy()
        _extend_kv_commitment(digest, caches, prefix=position)
        if not hmac.compare_digest(digest.hexdigest(), self.state_commitment):
            self.reject()

    def after_forward(self, runtime, count, logits, *, final_logits_only):
        previous_position = self.position
        self.position += count
        rows = 1 if final_logits_only else count
        if runtime.position != self.position:
            self.reject()
        self._require_logits(logits, (rows, self.vocabulary))
        if not all(np.isfinite(chunk).all() for chunk in _array_chunks(logits)):
            self.reject()
        self._require_full_kv(runtime.caches, runtime.shared_kv)
        if previous_position:
            self._require_preserved_prefix(runtime.caches, previous_position)
        self.state_seed = _full_state_seed(self.salt, logits[-1])
        digest = self.state_seed.copy()
        _extend_kv_commitment(digest, runtime.caches, reject_nonfinite=self.reject)
        self.state_commitment = digest.hexdigest()
        self.awaiting_sample = True

    def _selected_state_commitment(self, logits, caches, shared_kv):
        self._require_logits(logits, (self.vocabulary,))
        self._require_full_kv(caches, shared_kv)
        # Equality with the forward commitment proves the selected/retired
        # bytes are still finite without a separate numeric traversal.
        digest, checked = _full_state_commitment(self.salt, logits, caches)
        if not hmac.compare_digest(digest, self.state_commitment):
            self.reject()
        return digest, checked

    def before_sample(self, runtime, logits):
        if (self.failed or not self.awaiting_sample or self.runtime() is not runtime
                or runtime.position != self.position):
            self.reject()
        digest, checked = self._selected_state_commitment(logits, runtime.caches, runtime.shared_kv)
        self.awaiting_sample = False
        return digest, checked

    def after_sample(self, rows, eos):
        self.eos = eos
        self.terminal = eos or len(rows) == self.limit
        self.feedback = None if self.terminal else rows[-1]["selected_token"]
        self.pending = () if eos else (rows[-1]["selected_token"],)

    def retire(self, state, records, *, evicted):
        if self.failed or not self.terminal or self.retired or not evicted or len(records) != 1:
            self.reject()
        rows = records[0]["selections"]
        last = rows[-1]
        emitted = rows[:-1] if self.eos else rows
        snapshot = state.snapshot
        if (snapshot.position != self.position
                or len(state.token_ids) != self.prompt_count + len(emitted)
                or not hmac.compare_digest(self._commit_prompt(state.token_ids), self.prompt_commitment)
                or any(_commit(self.salt, state.token_ids[self.prompt_count + offset]) != row["selected_token"]
                       for offset, row in enumerate(emitted))
                or len(state.pending_token_ids) != len(self.pending)
                or any(_commit(self.salt, token) != expected
                       for token, expected in zip(state.pending_token_ids, self.pending))):
            self.reject()
        digest, checked = self._selected_state_commitment(state.next_logits, snapshot.caches, snapshot.shared_kv)
        if digest != last["logits_and_active_kv"] or checked != last["checked_values"]:
            self.reject()
        self.retired = True

    def require_report(self, records, report):
        runs = report.get("runs", ())
        if (report.get("checks", {}).get("passed") is not True or len(runs) != 1
                or runs[0]["status"] != "completed" or runs[0]["tokens"].get("authoritative") is not True):
            raise TargetUnavailable("response_checks_failed", status="failed")
        if self.failed or not self.retired or len(records) != 1 or records[0]["failed"]:
            self.reject()
        run = runs[0]
        rows = records[0]["selections"]
        generation = run["generation"]
        output = run["tokens"]["output_tokens"]
        if self.eos:
            terminal_ok = generation["response_status"] == "completed" and len(rows) == output + 1
        else:
            terminal_ok = (generation["response_status"] == "incomplete" and output == self.limit == len(rows)
                           and generation["incomplete_details"] == {"reason": "max_output_tokens"})
        if not terminal_ok or run["tokens"]["input_tokens"] != rows[0]["position"]:
            self.reject()
