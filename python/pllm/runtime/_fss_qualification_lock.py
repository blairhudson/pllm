"""Inactive exact-lock selection for the offline FuseFSS quote terminal.

Caller funds and monitors the scope before entering. Trusted local HF cache
ancestors are required, as for the retained-descriptor reader. This module
neither grants a resource budget nor reads any weight payload.
"""
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from pllm import model_loader

from . import fss_benchmark_audit, source_io
from ._authenticated_source_file import _SelectedFile, _check_cancel


@dataclass(frozen=True, slots=True)
class _QualificationLock:
    config: bytes
    config_digest: str
    tokenizer_digest: str
    checkpoint_digest: str
    source_lock_digest: str
    shard_name: str
    blob: _SelectedFile
    root: Path
    inventory: tuple
    source_limit: int

    @property
    def snapshot_pins(self):
        return {"config": self.config_digest, "tokenizer": self.tokenizer_digest,
                "checkpoint": self.checkpoint_digest, "source_lock": self.source_lock_digest}

    def recheck(self):
        source_io._checkpoint_unchanged(
            self.root, self.source_limit, self.inventory, "decoder",
            required_member=model_loader._source_lock_name,
        )
        blob, etag = model_loader._lock_hub_blob(
            self.root / self.shard_name, self.shard_name, self.root)
        if (str(blob) != self.blob.path or etag != self.blob.sha256.hex()
                or source_io._checkpoint_identity(blob) != self.blob.identity * 2):
            raise ValueError("FuseFSS qualification blob binding changed")


def _select_pinned_lock(model, *, cancelled):
    """Pinned-only entry. Scope, watchdog, and phase funding belong to caller."""
    audit = fss_benchmark_audit
    if (model.kind != "huggingface" or model.source != audit.MODEL
            or model.revision != audit.REVISION or model.local_files_only is not True):
        raise ValueError("FuseFSS qualification requires the offline pinned model")
    _check_cancel(cancelled)
    return _select_lock(audit.pinned_snapshot().resolve(strict=True), model, audit.SNAPSHOT_PINS,
                        source_limit=source_io._DECODER_SOURCE_BYTES, cancelled=cancelled)


def _select_lock(root, model, pins, *, source_limit, cancelled):
    """Join bounded lock observations with independently committed digests.

    A SHA-256 ETag is a *declaration* here. The existing canonical lock must
    match both parent pins before this row is usable. Only the downstream
    descriptor's full hash verifies weight content; a legacy SHA-1 ETag
    cannot supply a row for that single-descriptor pass.
    """
    _check_cancel(cancelled)
    if (not root.is_absolute() or root.name != model.revision
            or re.fullmatch(r"[0-9a-f]{40}", root.name) is None
            or root.parent.name != "snapshots"
            or root.parent.parent.name != "models--" + model.source.replace("/", "--")
            or model.kind != "huggingface" or model.local_files_only is not True
            or type(source_limit) is not int
            or not 0 < source_limit <= source_io._DECODER_SOURCE_BYTES
            or not callable(cancelled)):
        raise ValueError("invalid offline FuseFSS qualification lock")

    inventory = source_io._checkpoint_files(
        root, source_limit, "decoder", required_member=model_loader._source_lock_name,
    )
    identities = dict(inventory)
    names = tuple(name for name in identities if model_loader._source_lock_name(name))
    shards = tuple(name for name in names if name.endswith(".safetensors"))
    if len(shards) != 1 or any(name.endswith(".safetensors.index.json") for name in names):
        raise ValueError("FuseFSS qualification requires one unindexed Safetensors shard")
    shard_name, = shards
    metadata_bytes = sum(identity[9] for name, identity in inventory if name != shard_name)
    if metadata_bytes > source_io._DECODER_METADATA_BYTES:
        raise ValueError("FuseFSS qualification metadata exceeds envelope")
    for name in names:
        if name != shard_name:
            # Reuse cache containment for metadata links too. The committed
            # parent lock, not auxiliary Git SHA-1 ETags, authenticates bytes.
            model_loader._lock_hub_blob(root / name, name, root)
    resolver_identity = identities.get(".pllm-model.json")
    if resolver_identity is not None and resolver_identity[:6] != resolver_identity[6:]:
        raise ValueError("FuseFSS qualification resolver must be a direct file")

    blob_path, etag = model_loader._lock_hub_blob(root / shard_name, shard_name, root)
    if etag is None or len(etag) != 64:
        raise ValueError("FuseFSS qualification requires a SHA-256 blob declaration")
    identity = identities[shard_name][6:]
    if not 8 < identity[3] <= source_io._DECODER_SOURCE_BYTES:
        raise ValueError("FuseFSS qualification blob exceeds reader envelope")
    if source_io._checkpoint_identity(blob_path) != identity * 2:
        raise ValueError("FuseFSS qualification blob identity differs")
    blob = _SelectedFile(str(blob_path), blob_path.name, identity[3], identity, bytes.fromhex(etag))

    _check_cancel(cancelled)
    resolver = model_loader._resolver_metadata(source_io._LockPath(root, identities))
    if any(resolver.get(key) not in (None, expected) for key, expected in (
            ("repo_id", model.source), ("revision", model.revision), ("commit", model.revision))):
        raise ValueError("FuseFSS qualification resolver differs from pinned revision")

    _check_cancel(cancelled)
    config_identity = identities["config.json"]
    config = source_io._read_range(root / "config.json", config_identity, 0, config_identity[9],
                                   limit=source_io._CHECKPOINT_CONFIG_BYTES)
    config_digest = hashlib.sha256(config).hexdigest()
    if config_digest != pins["config"]:
        raise ValueError("FuseFSS qualification configuration pin differs")

    def observe(name, _relative):
        _check_cancel(cancelled)
        size = identities[name][9]
        if name == shard_name:
            return size, etag
        if name == "config.json":
            return size, config_digest
        digest = hashlib.sha256()
        with source_io._FixedReader(root / name, identities[name]) as reader:
            while True:
                _check_cancel(cancelled)
                block = reader.read(64 << 10)
                if not block:
                    break
                digest.update(block)
                del block
        return size, digest.hexdigest()

    checkpoint, lock_digest, lock = model_loader._lock_rows(
        root, model, resolver, model_loader._recorded_lock_files(resolver), model.revision,
        names, lambda name: name, observe, None, None)
    tokenizer_digest = next(row["sha256"] for row in lock["files"] if row["path"] == "tokenizer.json")
    if (checkpoint, lock_digest, tokenizer_digest) != (
            pins["checkpoint"], pins["source_lock"], pins["tokenizer"]):
        raise ValueError("FuseFSS qualification lock or tokenizer pin differs")
    selection = _QualificationLock(config, config_digest, tokenizer_digest, checkpoint,
                                   lock_digest, shard_name, blob, root, inventory, source_limit)
    selection.recheck()
    _check_cancel(cancelled)
    return selection
