"""Bounded source ownership shared with the existing Safetensors admission path."""
from __future__ import annotations

import hashlib
import json
import math
import threading
from pathlib import Path

from pllm import _native, model_loader
from pllm.configuration import Experiment
from pllm.deployment.resources import (
    _CleanupSlot, _MemoryReservation, _admit_raw_disk_lease, _clear_raw_disk_backing,
    reserve_incremental_disk, reserve_incremental_memory,
)
from . import checkpoint_shards, delegated_source, source_io
from .delegated_decoder import _encode_config
from .replicated_protocol import execution_binding, storage_policy, validate_execution_binding, STREAM_MEMORY, REQUEST_MEMORY


class _CompactPublisherOwner:
    """Retain caller/disk charges until native compact payload retirement.

    Construct BEFORE the native factory. Adopt its original result, then admit
    its aggregate disk quote BEFORE appending source bytes. The directory must
    be the actual native snapshot filesystem, not the checkpoint filesystem.
    No backing credit is claimed. The existing coarse REQUEST_MEMORY allowance
    is charged independently, including for direct publisher callers; it is not
    free credit against the transport's separate reservation.

    Snapshot directory/quantity come from the native pending descriptor; start
    runs only after adoption and admission. No destructor certifies retirement.
    This owner itself grants no native storage/source/execution authority.
    """
    __slots__ = ("_owner", "_leases", "_disk_admitted", "_closed", "_cleanup_scope",
                 "_cleanup_failure", "_gate", "_busy")

    def __init__(self, cleanup_scope):
        if not isinstance(cleanup_scope, _CleanupSlot) or cleanup_scope.closed:
            raise ValueError("compact publisher requires an admitted cleanup scope")
        self._owner = None
        self._leases = []
        self._cleanup_failure = None
        self._gate = threading.Lock()
        self._busy = True
        self._disk_admitted = False
        self._closed = False
        self._cleanup_scope = cleanup_scope
        cleanup_scope.retain(self, self._retire)
        try:
            self._enter_lease(reserve_incremental_memory(REQUEST_MEMORY))
        except BaseException as error:
            self._busy = False
            self._close_preserving(error)
            raise
        self._busy = False

    def _enter_lease(self, manager):
        # Retain the original CM even when entry/exit is ambiguous. Never let an
        # ExitStack continue refunding earlier reservations after one exit fails.
        record = [manager, False]
        self._leases.append(record)
        try:
            manager.__enter__()
            record[1] = True
        except BaseException:
            # The ordinary memory reservation has an explicit retirement proof.
            # An opaque CM offers none; do not manufacture a refund or retry.
            if type(manager) is not _MemoryReservation:
                self._cleanup_failure = "compact lease acquisition uncertain"
            raise

    def _acquire(self, factory, *args):
        with self._gate:
            if self._busy or self._closed or self._owner is not None or self._cleanup_failure:
                raise ValueError("compact acquisition unavailable")
            self._busy = True
        try:
            self._retain(factory(*args))  # private factory MUST be resource-free
            self._admit_disk(self._owner.collection_disk_bytes,
                             directory=_compact_snapshot_directory(self._owner))
            self._owner._compact_start()
        finally:
            with self._gate:
                self._busy = False

    def _retain(self, owner):
        if self._owner is not None or self._closed:
            raise ValueError("compact publisher already retained")
        self._owner = owner

    def _admit_disk(self, amount, *, directory):
        if self._owner is None or self._closed or self._disk_admitted or type(amount) is not int or amount <= 0:
            raise ValueError("invalid compact publisher disk admission")
        self._enter_lease(reserve_incremental_disk(amount, directory=directory))
        self._disk_admitted = True

    def __getattr__(self, name):
        if self._cleanup_failure:
            raise ValueError(self._cleanup_failure)
        if self._owner is None:
            raise ValueError("compact publisher retired")
        if not self._disk_admitted:
            raise ValueError("compact publisher disk not admitted")
        return getattr(self._owner, name)

    def close(self):
        self._cleanup_scope.drain()

    def _retire(self):
        # If native close fails, retain both owner and leases; never pretend the
        # disk/caller backing retired. Caller preserves original error identity.
        with self._gate:
            if self._busy:
                raise ValueError("compact acquisition in flight")
            if self._cleanup_failure:
                raise ValueError(self._cleanup_failure)
            self._busy = True
        try:
            if self._owner is not None:
                self._owner.close()
            for manager, entered in reversed(self._leases):
                if entered:
                    manager.__exit__(None, None, None)
                elif type(manager) is _MemoryReservation:
                    manager.close()
            self._owner = None
            self._leases.clear()
            self._closed = True
        except BaseException as error:
            # Sticky text, not an exception/traceback as the custody root.
            self._cleanup_failure = f"compact retirement failed: {type(error).__name__}"
            raise
        finally:
            with self._gate:
                self._busy = False

    def _close_preserving(self, error):
        try:
            self.close()
        except BaseException as cleanup:
            error.add_note(f"compact publisher cleanup failed: {type(cleanup).__name__}")


class _RawPublisherOwner:
    """Private synchronous raw-host custody, not source authentication/activation.

    Register empty FIRST; adopt native pending owner BEFORE reservation. Keep the
    actual disk CM (not just its yielded observation) through explicit retirement.
    No finalizer, consuming native calls, backing credit, or automatic cleanup
    retry. A failed slot stays rooted by the process admission ledger. One local
    gate covers preparation/ingestion/retirement; busy drain defers WITHOUT a
    sticky cleanup failure. No gate mutex spans a CM/native callback.
    """
    __slots__ = ("_owner", "_cleanup_scope", "_disk_cm", "_lease", "_entered",
                 "_closed", "_stopped", "_cleanup_failure", "_gate", "_busy", "__weakref__")

    def __init__(self, cleanup_scope):
        if type(cleanup_scope) is not _CleanupSlot or cleanup_scope.closed:
            raise ValueError("raw host requires an admitted cleanup scope")
        self._owner = self._disk_cm = self._lease = self._cleanup_failure = None
        self._entered = self._closed = self._stopped = False
        self._gate = threading.Lock()
        # Armed BEFORE publishing the empty holder. Keep armed across the native
        # factory, pending adoption, quote, CM entry and native start: no gap in
        # which drain could discard a not-yet-returned producer result/lease.
        self._busy = True
        self._cleanup_scope = cleanup_scope
        cleanup_scope.retain(self, self._retire)

    def _retain(self, owner):
        with self._gate:
            if (not self._busy or self._owner is not None or self._closed or self._stopped
                    or type(owner) is not _native.ReplicatedPublisher):
                raise ValueError("invalid pending native raw host")
            self._owner = owner

    def _begin_operation(self):
        with self._gate:
            if self._busy:
                raise ValueError("raw host operation in flight")
            if self._closed or self._stopped:
                raise ValueError("raw host ingestion stopped")
            self._busy = True

    def _end_operation(self):
        with self._gate:
            self._busy = False

    def _admit_disk(self):
        self._begin_operation()
        try:
            self._admit_disk_inflight()
        finally:
            self._end_operation()

    def _admit_disk_inflight(self):
        # Caller owns the preparation/admission gate, NOT its mutex.
        if (self._owner is None or self._disk_cm is not None or self._stopped
                or not _CleanupSlot.owns(self._cleanup_scope, self)):
            raise ValueError("invalid raw host disk admission")
        amount, directory = self._owner._raw_disk_bytes, self._owner._raw_disk_directory
        if type(amount) is not int or amount <= 0 or type(directory) is not str or not directory:
            raise ValueError("invalid native raw disk quote")
        # Durable reference BEFORE __enter__, including ambiguous entry failure.
        self._disk_cm = reserve_incremental_disk(amount, directory=directory)
        try:
            self._lease = self._disk_cm.__enter__()
            self._entered = True
        except BaseException as error:
            self._stopped = True
            self._cleanup_failure = error  # cannot prove whether entry completed
            raise
        try:
            with _admit_raw_disk_lease(self._lease, self, amount, directory) as device:
                self._owner._raw_start(device)
        except BaseException:
            self._stopped = True
            raise

    def append(self, file, offset, data):
        self._begin_operation()
        try:
            if not self._entered:
                raise ValueError("raw host ingestion stopped")
            self._owner._raw_append(file, offset, data)
        except BaseException:
            self._stopped = True
            raise
        finally:
            self._end_operation()

    def finish(self):
        self._begin_operation()
        try:
            if not self._entered:
                raise ValueError("raw host ingestion stopped")
            self._owner._raw_finish()
        finally:
            self._stopped = True
            self._end_operation()

    def close(self):
        self._cleanup_scope.drain()

    def _retire(self):
        with self._gate:
            # Refusal MUST precede all cleanup and the sticky-failure try block.
            # CleanupSlot keeps its payload/callback on error and resets draining;
            # a legitimate drain after producer join may therefore proceed.
            if self._busy:
                raise ValueError("raw host operation in flight")
            if self._cleanup_failure is not None:
                raise self._cleanup_failure
            if self._closed:
                return
            self._busy = True
        try:
            try:
                # Native reserves retirement atomically against reader claims
                # and ingestion. This is an ownership transition, not authority
                # supplied by Python. No gate mutex spans this callback.
                ready = True if self._owner is None else self._owner._raw_begin_retire()
                if type(ready) is not bool:
                    raise TypeError("invalid raw host retirement readiness")
                if ready:
                    self._stopped = True
                    if self._lease is not None:
                        _clear_raw_disk_backing(self._lease, self)
                    if self._owner is not None:
                        self._owner._raw_retire()  # consume reservation, then fallible remove_dir
                    if self._entered:
                        # A thrown exit is ambiguous. The sticky failure below forbids
                        # ANY retry, final-charge release, or reference discard.
                        self._disk_cm.__exit__(None, None, None)
                        self._entered = False
                    if self._owner is not None:
                        self._owner._raw_release_final_charges()
                    self._owner = self._lease = self._disk_cm = None
                    self._closed = True
            except BaseException as error:
                # Begin/Ready may already have reserved retirement. Protect the
                # branch and stopped assignment too, not just cleanup callbacks.
                self._stopped = True
                self._cleanup_failure = error
                raise
            if not ready:
                # Exact native Busy is mutation-free. Outside sticky catch:
                # preserve stopped/backing/charges and permit explicit retry.
                raise ValueError("raw host readers in flight")
        finally:
            self._end_operation()

    def _close_preserving(self, error):
        try:
            self.close()
        except BaseException as cleanup:
            error.add_note(f"raw host cleanup failed: {type(cleanup).__name__}")


def _prepare_raw_owner(cleanup_scope, *args):
    """Private ownership bridge for startup-provisioned host expectations.

    Native preparation selects independent expectations from the existing provider.
    Absent expectations refuse before any raw header/FS factory.
    No production reader-facing operation is exposed.
    Never feed SDK source locks, reread metadata, or caller pins as expectations.
    Not called by publisher(), workers, or public SDK dispatch.
    """
    owner = _RawPublisherOwner(cleanup_scope)
    try:
        try:
            owner._retain(_native.ReplicatedPublisher._raw_prepare(*args))
            owner._admit_disk_inflight()
        finally:
            owner._end_operation()
        return owner
    except BaseException as error:
        owner._close_preserving(error)
        raise


def _compact_snapshot_directory(owner):
    # I frozen source03 readonly property, not a method or ambient tempdir.
    # Native owns this location for publisher AND importer snapshots. It is
    # location metadata, never permission/backing credit/source authority.
    # Pending owner returns its fixed parent, NOT evidence of a live directory.
    directory = owner.collection_disk_directory
    if type(directory) is not str or not directory:
        raise ValueError("compact publisher snapshot directory must be a native string")
    return directory


def _independently_rooted_compact_publisher(owner):
    # Actual owner+live admission-token membership, NEVER requested storage or
    # a duck-typed/config echo flag. Observer proxies conservatively return false.
    return (isinstance(owner, _CompactPublisherOwner)
            and type(owner._cleanup_scope) is _CleanupSlot
            and _CleanupSlot.owns(owner._cleanup_scope, owner))


def validate_execution(experiment, contract):
    from pllm.profiles import resolve_runtime_composition

    expected = execution_binding(experiment)
    workspace = STREAM_MEMORY if expected and expected["peer_transport"] == "streams" else 0
    actual_workspace = contract.get("peer_stream_workspace_bytes_per_worker", 0)
    validate_execution_binding(experiment, contract)
    if (contract.get("numeric_profile") != resolve_runtime_composition(experiment.pipeline).numeric_profile
            or type(actual_workspace) is not int or actual_workspace != workspace):
        raise ValueError("replicated source execution contract differs from Experiment")


class ReplicatedSource(delegated_source.AdmittedSource):
    __slots__ = ()

    def runtime_contract(self, experiment, rows, outputs):
        if experiment.canonical_bytes() != self.experiment_bytes:
            raise ValueError("replicated source requires its exact Experiment")
        contract = _native.replicated_source_contract(
            self.experiment_bytes, self.config_bytes, rows, outputs,
            self.source_lock_digest, self.tokenizer_digest,
        )
        validate_execution(experiment, json.loads(contract))
        return contract

    @property
    def runtime_contract_digest(self):
        return hashlib.sha256(b"pllm.replicated.sdk-contract.v1\0" + self.runtime_contract_bytes).hexdigest()

    def _append_source(self, shapes, append, cancelled):
        expected = (self.checkpoint_digest, self.source_lock_digest, self.source_lock)
        if source_io._lock_checkpoint(self.path, self.model, self.source_float32_bytes, self._identities, self.capacity) != expected:
            raise ValueError("replicated source changed after admission")
        store, specs = delegated_source._store(self.path, self._identities, self.contract)
        try:
            if specs != self._tensor_specs:
                raise ValueError("replicated source metadata changed")
            identities, specs = dict(self._identities), dict(specs)
            for key, shape in shapes:
                filename, actual_shape, dtype, offset, size = specs[store.resolve(key)]
                if tuple(shape) != actual_shape:
                    raise ValueError("replicated source shape changed")
                itemsize = checkpoint_shards.FLOAT_DTYPES[dtype].itemsize
                for begin in range(0, math.prod(shape), 4096):
                    if cancelled():
                        raise ValueError("replicated source import cancelled")
                    count = min(4096, math.prod(shape) - begin)
                    frame = checkpoint_shards._source_float_frame(
                        self.path / filename, identities[filename], offset + begin * itemsize, count, dtype,
                    )
                    append(key, begin, frame)
                    del frame
            if source_io._lock_checkpoint(self.path, self.model, self.source_float32_bytes, self._identities, self.capacity) != expected:
                raise ValueError("replicated source changed during import")
        finally:
            store.clear_cache()

    def populate_public_worker(self, owner, cancelled):
        try:
            if self.contract.get("weights") != "public":
                raise ValueError("public worker requires public weights")
            self._append_source(sorted(self.contract["source_shapes"].items()), owner.append_public_source, cancelled)
            if cancelled():
                raise ValueError("replicated source import cancelled")
            owner.seal_public_source()
        except BaseException as error:
            try:
                owner.close()
            except BaseException as cleanup:
                error.add_note(f"replicated public import cleanup failed: {type(cleanup).__name__}")
            raise

    def publisher(self, experiment, ids, outputs, cancelled, *, cleanup_scope=None):
        if storage_policy(experiment) == "compact":
            if outputs != 2 or type(outputs) is not int:
                raise ValueError("compact PUMA publisher requires exactly two outputs")
            if experiment.canonical_bytes() != self.experiment_bytes:
                raise ValueError("replicated source requires its exact Experiment")
            try:
                factory = _native.ReplicatedPublisher._from_compact_source_request
            except AttributeError as error:
                raise RuntimeError("compact PUMA native publisher capability unavailable") from error
            if cleanup_scope is None:
                client = getattr(cancelled, "owner", None)
                register = getattr(client, "_new_compact_cleanup_scope", None)
                if register is None:
                    raise ValueError("direct compact publisher requires an explicit cleanup scope")
                cleanup_scope = register(cancelled)
            if not isinstance(cleanup_scope, _CleanupSlot) or cleanup_scope.closed:
                raise ValueError("compact publisher requires an admitted cleanup scope")
            owner = None
            try:
                owner = _CompactPublisherOwner(cleanup_scope)  # registered BEFORE factory
                owner._acquire(factory, self.experiment_bytes, self.config_bytes, len(ids), outputs,
                    bytes.fromhex(self.source_lock_digest), bytes.fromhex(experiment.pipeline.digest()))
                self.runtime_contract(experiment, len(ids), outputs)
                self._append_source(owner.shapes, owner.append, cancelled)
                if cancelled():
                    raise ValueError("replicated source import cancelled")
                manifest = owner.seal(b"".join(token.to_bytes(4, "little") for token in ids))
                validate_execution_binding(experiment, json.loads(manifest))
                return owner, manifest
            except BaseException as error:
                if owner is not None:
                    owner._close_preserving(error)
                raise
        self.runtime_contract(experiment, len(ids), outputs)
        owner = _expanded_publisher(self, experiment, len(ids), outputs)
        try:
            self._append_source(owner.shapes, owner.append, cancelled)
            if cancelled():
                raise ValueError("replicated source import cancelled")
            manifest = owner.seal(b"".join(token.to_bytes(4, "little") for token in ids))
            value = json.loads(manifest)
            validate_execution_binding(experiment, value)
            return owner, manifest
        except BaseException:
            if owner is not None:
                owner.close()
            raise


def _expanded_publisher(source, experiment, rows, outputs):
    """One native factory shared by ordinary selection and dormant local toys."""
    return _native.ReplicatedPublisher(
        source.config_bytes, rows, outputs, bytes.fromhex(source.source_lock_digest),
        bytes.fromhex(experiment.pipeline.digest()), source.contract.get("weights", "private"),
        **(execution_binding(experiment) or {}),
    )


def _local_toy_generation(experiment, ids, outputs, cancelled, *, cleanup_scope):
    """Dormant local-only proof. Return sealed manifest, never a source/publisher.

    No dispatch calls this function. The explicit cleanup scope retains partial
    and ambiguous retirements; this grants no payer, checkpoint or fit approval.
    """
    from ._authenticated_source_generation import _run_local_toy

    return _run_local_toy(experiment, ids, outputs, cancelled, cleanup_scope=cleanup_scope)


def admit_source(experiment: Experiment) -> ReplicatedSource:
    if not isinstance(experiment, Experiment) or experiment.resolve().client_runtime != "compiled_replicated_v1":
        raise ValueError("replicated source requires its bounded Experiment")
    encoded = experiment.canonical_bytes()
    model = experiment.pipeline.model
    root = Path(model.source).expanduser()
    if model.kind == "huggingface" and not root.exists() and not root.is_absolute():
        from .hf_hub import resolve_huggingface_source
        root = resolve_huggingface_source(model.source, model_id=model.model_id, revision=model.revision,
                                         local_files_only=model.local_files_only).path
    if not root.is_dir():
        raise ValueError("replicated source requires an admitted HF/Safetensors directory")
    root = root.resolve()
    original_identity = source_io._checkpoint_identity(root / "config.json")
    original = source_io._read_bounded(root / "config.json", source_io._CHECKPOINT_CONFIG_BYTES)
    raw = source_io._checkpoint_json(original, "config.json")
    config = _encode_config(raw)
    for value in (raw, raw.get("text_config", {})):
        if isinstance(value, dict) and any(value.get(key) is not None for key in ("quantization", "quantization_config")):
            raise ValueError("replicated source requires original floating-point tensors")
    rows, outputs = experiment.budget.max_input_tokens, experiment.budget.max_new_tokens
    contract = _native.replicated_source_contract(encoded, config, rows, outputs, "0" * 64, "0" * 64)
    metadata = json.loads(contract)
    validate_execution(experiment, metadata)
    capacity = delegated_source._capacity(metadata)
    size = metadata["source_float32_bytes"]
    identities = source_io._checkpoint_files(root, size, capacity)
    if dict(identities)["config.json"] != original_identity:
        raise ValueError("replicated configuration changed during admission")
    specs = delegated_source._checked_path_specs(root, identities, metadata)
    checkpoint, lock_digest, lock = source_io._lock_checkpoint(root, model, size, identities, capacity)
    # Independent caller expectation binds live inventory before any native
    # publisher/worker acquisition. Not authenticated later-frame custody,
    # funding, activation, or permission to substitute a different source.
    if model.expected_checkpoint_digest is not None and checkpoint != model.expected_checkpoint_digest:
        raise ValueError("replicated source checkpoint differs from expected_checkpoint_digest")
    hashes = {row["path"]: row["sha256"] for row in lock["files"]}
    tokenizer_limit = source_io._DECODER_TOKENIZER_BYTES if capacity == "decoder" else source_io._MAX_TOKENIZER_BYTES
    tokenizer = source_io._read_bounded(root / "tokenizer.json", tokenizer_limit)
    tokenizer_digest = hashlib.sha256(tokenizer).hexdigest()
    if hashes["config.json"] != hashlib.sha256(original).hexdigest() or hashes["tokenizer.json"] != tokenizer_digest:
        raise ValueError("replicated source bytes differ from lock")
    contract = _native.replicated_source_contract(encoded, config, rows, outputs, lock_digest, tokenizer_digest)
    validate_execution(experiment, json.loads(contract))
    manifest = delegated_source._manifest(root, model, raw, identities)
    descriptor = delegated_source._tokenizer(root, manifest, manifest.metadata["text_config"], metadata)
    if descriptor.pop("model") != tokenizer or source_io._lock_checkpoint(root, model, size, identities, capacity) != (checkpoint, lock_digest, lock):
        raise ValueError("replicated source changed during admission")
    manifest.metadata.update(model_spec=model.to_spec(), checkpoint_digest=checkpoint,
                             source_lock_digest=lock_digest, source_lock=lock, config_only=False)
    manifest.chat_template = descriptor["chat_template"]
    return ReplicatedSource(model, root, config, original, contract, checkpoint, lock_digest, tokenizer,
        tokenizer_digest, model_loader._canonical(lock), model_loader._canonical(manifest.to_dict(include_fingerprint=False)),
        model_loader._canonical(descriptor), identities, specs, encoded, contract)
