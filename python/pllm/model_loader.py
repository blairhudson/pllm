from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from filelock import FileLock

from pllm.configuration import ConfigurationError, Model
from pllm.runtime.hf_hub import ResolvedModelSource, resolve_huggingface_source
from pllm.runtime.loaders import (
    ModelLoadError,
    load_gguf,
    load_hf_directory,
    load_mlx_directory,
    load_ollama_model,
)
from pllm.runtime.models import ModelManifest

_SOURCE_LOCK_SCHEMA = "pllm.model_source_lock.v1"
_SOURCE_LOCK_DOMAIN = b"pllm.model_source_lock.v1\0"
_CHECKPOINT_DOMAIN = b"pllm.checkpoint.v1\0"
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_DIRECTORY_PATTERNS = (
    "*.json",
    "*.safetensors",
    "*.model",
    "*.txt",
    "*.tiktoken",
    "vocab.*",
)


def expected_model_id(model: Model) -> str:
    """Resolve the public source's model identity without loading its weights."""
    if model.model_id is not None:
        return model.model_id
    if model.kind == "tiny":
        return "pllm-tiny-qwen2"
    if model.kind in {"huggingface", "safetensors", "vllm"}:
        local = Path(model.source).expanduser()
        if local.is_dir() and (local / "config.json").is_file():
            return local.resolve().name
    return model.source


@dataclass(frozen=True, slots=True)
class ResolvedModel:
    model: Model
    manifest: ModelManifest
    path: Path | None
    checkpoint_digest: str | None
    source_lock_digest: str | None


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _digest(domain: bytes, value: Any) -> str:
    return hashlib.sha256(domain + _canonical(value)).hexdigest()


def _sha256_file(path: Path, *, read_policy=None) -> str:
    if read_policy is not None:
        return read_policy.hash_file(path)
    return _file_digest(path)


def _file_digest(path: Path, *, expected_sha1: str | None = None, read_policy=None) -> str:
    if read_policy is not None:
        result = _sha256_file(path, read_policy=read_policy)
        if expected_sha1 is not None:
            # Git's blob ID is SHA-1, unlike the policy's SHA-256 identity.
            # Stream this optional compatibility check with the same bound;
            # never materialize a checkpoint file to compute its Git identity.
            with path.open("rb") as stream:
                before = os.fstat(stream.fileno())
                if before.st_size > read_policy.max_file_bytes:
                    raise ModelLoadError(f"source file exceeds byte envelope: {path.name}")
                digest = hashlib.sha1()
                content_digest = hashlib.sha256()
                digest.update(f"blob {before.st_size}\0".encode("ascii"))
                actual = 0
                while block := stream.read(min(1024 * 1024, read_policy.max_file_bytes - actual + 1)):
                    actual += len(block)
                    if actual > read_policy.max_file_bytes:
                        raise ModelLoadError(f"source file exceeds byte envelope: {path.name}")
                    digest.update(block)
                    content_digest.update(block)
                after = os.fstat(stream.fileno())
                if actual != before.st_size or (
                    before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns
                ) != (
                    after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
                ):
                    raise ModelLoadError(f"model source changed while hashing {path.name}")
                if digest.hexdigest() != expected_sha1:
                    raise ModelLoadError(f"shared HF blob digest mismatch for {path.name}")
                if content_digest.hexdigest() != result:
                    raise ModelLoadError(f"model source changed while hashing {path.name}")
        return result
    digest = hashlib.sha256()
    etag_digest = hashlib.sha1() if expected_sha1 is not None else None
    if etag_digest is not None:
        # Non-LFS Hugging Face blob names use the Git blob object ID.
        etag_digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            if etag_digest is not None:
                etag_digest.update(block)
    if etag_digest is not None and etag_digest.hexdigest() != expected_sha1:
        raise ModelLoadError(f"shared HF blob digest mismatch for {path.name}")
    return digest.hexdigest()


def _resolver_metadata(root: Path, *, read_policy=None) -> dict[str, Any]:
    path = root / ".pllm-model.json"
    if not path.is_file():
        return {}
    try:
        # Strict policy owns the single bounded read and strict JSON parse;
        # never reread metadata independently after that admission.
        value = (json.loads(path.read_text(encoding="utf-8"))) if read_policy is None else (
            read_policy.read_json(path, limit=read_policy.max_metadata_bytes)
        )
    except (OSError, TypeError, ValueError) as exc:
        raise ModelLoadError("invalid .pllm-model.json") from exc
    if (
        not isinstance(value, dict)
        or set(value) != {"schema", "repo_id", "revision", "commit", "files"}
        or value.get("schema") != 1
        or not isinstance(value.get("files"), list)
        or any(
            item is not None and not isinstance(item, str)
            for item in (value.get("repo_id"), value.get("revision"), value.get("commit"))
        )
    ):
        raise ModelLoadError("invalid .pllm-model.json")
    if read_policy is not None and len(value["files"]) > read_policy.max_files:
        raise ModelLoadError("source inventory exceeds file envelope")
    paths = []
    storage = 0
    for row in value["files"]:
        if (
            not isinstance(row, dict)
            or set(row) != {"path", "size", "sha256"}
            or not isinstance(row.get("path"), str)
            or type(row.get("size")) is not int
            or row["size"] < 0
            or row.get("sha256") is not None
            and (
                not isinstance(row["sha256"], str)
                or _DIGEST.fullmatch(row["sha256"]) is None
            )
        ):
            raise ModelLoadError("invalid .pllm-model.json")
        if read_policy is not None:
            storage = _source_inventory_budget(row["path"], len(paths) + 1, storage, read_policy)
        paths.append(row["path"])
    if len(paths) != len(set(paths)):
        raise ModelLoadError("invalid .pllm-model.json")
    return value


def _source_inventory_budget(name: str, count: int, storage: int, read_policy) -> int:
    name_bytes = len(name.encode("utf-8"))
    # Account for names, hashes, sizes and retained row/container bookkeeping.
    storage += name_bytes + 256
    if (count > read_policy.max_files or name_bytes > read_policy.max_name_bytes
            or storage > read_policy.max_metadata_bytes):
        raise ModelLoadError("source inventory exceeds metadata envelope")
    return storage


def _source_files(path: Path, *, read_policy=None) -> tuple[Path, ...]:
    if read_policy is not None:
        if path.is_file():
            _source_inventory_budget(path.name, 1, 0, read_policy)
            return (path,)
        files = []
        storage = 0
        # scandir streams entries; glob/set/sort must not first retain an
        # unbounded inventory. Sort only after every retained name is admitted.
        with os.scandir(path) as entries:
            for entry in entries:
                if (entry.name == ".pllm-model.json"
                        or not any(fnmatch.fnmatchcase(entry.name, pattern) for pattern in _DIRECTORY_PATTERNS)
                        or not entry.is_file()):
                    continue
                storage = _source_inventory_budget(entry.name, len(files) + 1, storage, read_policy)
                files.append(path / entry.name)
        return tuple(sorted(files, key=lambda candidate: candidate.name))
    if path.is_file():
        return (path,)
    files: set[Path] = set()
    for pattern in _DIRECTORY_PATTERNS:
        files.update(
            candidate
            for candidate in path.glob(pattern)
            if candidate.is_file() and candidate.name != ".pllm-model.json"
        )
    return tuple(sorted(files, key=lambda candidate: candidate.name))


def _source_lock(path: Path, model: Model, *, read_policy=None) -> tuple[str, str, dict[str, Any]]:
    """Preserve source identity; optionally bound reads and retained inventory.

    Policy methods: read_json(path, *, limit=None), hash_file(path).
    Policy limits: max_files, max_name_bytes, max_metadata_bytes, max_file_bytes.
    No-policy callers retain the legacy hashing and JSON behavior.
    """
    root = path if path.is_dir() else path.parent
    resolver = _resolver_metadata(root) if read_policy is None else _resolver_metadata(root, read_policy=read_policy)
    hub_commit = None
    source_is_local = Path(model.source).expanduser().exists()
    if not source_is_local and model.kind == "huggingface":
        expected_repo = "models--" + model.source.replace("/", "--")
        if (
            root.parent.name == "snapshots"
            and root.parent.parent.name == expected_repo
            and re.fullmatch(r"[0-9a-f]{40}", root.name)
        ):
            hub_commit = root.name
            if (
                model.revision is not None
                and re.fullmatch(r"[0-9a-f]{40}", model.revision)
                and hub_commit != model.revision
            ):
                raise ModelLoadError("shared HF snapshot differs from the pinned revision")
    recorded = {
        str(row.get("path")): row
        for row in resolver.get("files", [])
        if isinstance(row, dict) and isinstance(row.get("path"), str)
    }
    sources = _source_files(path) if read_policy is None else _source_files(path, read_policy=read_policy)
    actual_paths = {
        source.name if path.is_file() else source.relative_to(path).as_posix()
        for source in sources
    }
    missing = set(recorded) - actual_paths
    if missing:
        raise ModelLoadError(f"model source is missing recorded files: {sorted(missing)}")
    rows = []
    for source in sources:
        relative = source.name if path.is_file() else source.relative_to(path).as_posix()
        before = source.stat()
        size = before.st_size
        record = recorded.get(relative, {})
        candidate = record.get("sha256")
        etag = None
        if hub_commit is not None and source.is_symlink():
            # Keep the repository's ETag identity when its blob is deduplicated
            # into the Hub-wide store (whose storage name need not be SHA-256).
            repository_blobs = root.parent.parent / "blobs"
            anchor = Path(os.path.abspath(source.parent / source.readlink()))
            if anchor.parent.resolve() != repository_blobs.resolve():
                raise ModelLoadError(f"shared HF snapshot escapes its blob cache: {relative}")
            blob = source.resolve(strict=True)
            shared_blobs = (root.parent.parent.parent / "blobs").resolve()
            shared_object = (
                blob.parent.parent == shared_blobs
                and re.fullmatch(r"[0-9a-f]{64}", blob.name) is not None
                and blob.parent.name == blob.name[:2]
            )
            if blob.parent != repository_blobs.resolve() and not shared_object:
                raise ModelLoadError(f"shared HF snapshot escapes its blob cache: {relative}")
            etag = anchor.name
            if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", etag) is None:
                raise ModelLoadError(f"shared HF blob has no content identity: {relative}")
        expected_sha1 = etag if etag is not None and len(etag) == 40 else None
        sha256 = (
            _file_digest(source, expected_sha1=expected_sha1) if read_policy is None else
            _file_digest(source, expected_sha1=expected_sha1, read_policy=read_policy)
        )
        if etag is not None and len(etag) == 64 and sha256 != etag:
            raise ModelLoadError(f"shared HF blob digest mismatch for {relative}")
        after = source.stat()
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ModelLoadError(f"model source changed while hashing {relative}")
        if read_policy is not None and before.st_ctime_ns != after.st_ctime_ns:
            raise ModelLoadError(f"model source changed while hashing {relative}")
        if candidate is not None and (
            not isinstance(candidate, str)
            or _DIGEST.fullmatch(candidate) is None
            or record.get("size") != size
            or candidate != sha256
        ):
            raise ModelLoadError(f"model source digest mismatch for {relative}")
        rows.append({"path": relative, "size": size, "sha256": sha256})
    if not rows:
        raise ModelLoadError(f"model source has no lockable files: {path}")
    checkpoint = _digest(_CHECKPOINT_DOMAIN, {"files": rows})
    lock = {
        "schema": _SOURCE_LOCK_SCHEMA,
        "kind": model.kind,
        "repo_id": resolver.get("repo_id") or (model.source if hub_commit else None),
        "revision": resolver.get("revision") or model.revision,
        "commit": resolver.get("commit") or hub_commit,
        "files": rows,
        "checkpoint_digest": checkpoint,
    }
    return checkpoint, _digest(_SOURCE_LOCK_DOMAIN, lock), lock


def coerce_model(value: Model | str | Mapping[str, Any]) -> Model:
    if isinstance(value, Model):
        return value
    if type(value) is str:
        return Model(value)
    if isinstance(value, Mapping):
        return Model.from_spec(value)
    raise TypeError("model must be a Model, source string, or model specification")


def model_from_runtime_spec(value: Mapping[str, Any]) -> Model:
    if not isinstance(value, Mapping):
        raise ConfigurationError("runtime model request must be a mapping")
    from pllm._decoder_admission import require_decoder_source_record

    require_decoder_source_record(value)
    nested = value.get("model")
    if nested is not None:
        if not isinstance(nested, Mapping):
            raise ConfigurationError("runtime model field must be a mapping")
        duplicates = set(value) & {
            "source",
            "kind",
            "model_id",
            "revision",
            "expected_checkpoint_digest",
            "local_files_only",
            "endpoint",
            "repo_id",
            "path",
            "name",
            "base_url",
        }
        if duplicates:
            raise ConfigurationError(
                f"runtime model request mixes nested and flat fields: {sorted(duplicates)}"
            )
        model = dict(nested)
    else:
        model = {
            key: value[key]
            for key in (
                "source",
                "kind",
                "model_id",
                "revision",
                "expected_checkpoint_digest",
                "local_files_only",
                "endpoint",
            )
            if key in value
        }
    aliases = [
        ("repo_id", value.get("repo_id")),
        ("path", value.get("path")),
        ("name", value.get("name")),
    ]
    supplied = [(name, source) for name, source in aliases if source not in (None, "")]
    if "source" not in model:
        if len(supplied) != 1:
            raise ConfigurationError("runtime model request requires exactly one source")
        alias, source = supplied[0]
        model["source"] = source
        if "kind" not in model and alias == "name":
            model["kind"] = "ollama"
    elif supplied and any(source != model["source"] for _, source in supplied):
        raise ConfigurationError("runtime model request has conflicting sources")
    base_url = value.get("base_url")
    if "endpoint" not in model and base_url is not None:
        model["endpoint"] = base_url
    elif base_url is not None and base_url != model.get("endpoint"):
        raise ConfigurationError("runtime model request has conflicting endpoints")
    return Model.from_spec(model)


def _reject_unenforced_checkpoint_pin(model: Model) -> None:
    """Refuse pins outside shared replicated admission, before source I/O.

    Do not call from shared hashing/locking: replicated admission uses those
    primitives to compare actual inventory against its independent expectation.
    """
    if model.expected_checkpoint_digest is not None:
        raise ConfigurationError("expected_checkpoint_digest requires replicated PUMA source admission")


def _resolve_model(
    value: Model | str | Mapping[str, Any],
    *,
    token: str | bool | None = None,
    cache_dir: str | Path | None = None,
    api_key: str | None = None,
    allow_config_only: bool = False,
) -> ResolvedModel:
    model = coerce_model(value)
    _reject_unenforced_checkpoint_pin(model)
    path: Path | None
    if model.kind in {"huggingface", "safetensors", "vllm"}:
        local = Path(model.source).expanduser()
        absolute_hf = model.kind == "huggingface" and Path(model.source).is_absolute()
        if absolute_hf or allow_config_only and local.is_dir() and (local / "config.json").is_file():
            # An absolute HF locator is local even if it vanishes between callers.
            # Keep the original Model for manifest/lock association; never retry Hub.
            if not local.is_dir() or not (local / "config.json").is_file():
                raise ModelLoadError("absolute local Hugging Face source requires a directory and config.json")
            path = local.resolve()
            if absolute_hf and not allow_config_only:
                from .runtime.hf_hub import _is_complete_snapshot
                if not _is_complete_snapshot(path):
                    raise ModelLoadError("absolute local Hugging Face source is incomplete or has no Safetensors weights")
            model_id = expected_model_id(model)
            manifest = load_hf_directory(
                path,
                model_id=model_id,
                source_format=model.kind,
            )
        else:
            resolved: ResolvedModelSource = resolve_huggingface_source(
                model.source,
                model_id=model.model_id,
                revision=model.revision,
                token=token,
                cache_dir=cache_dir,
                local_files_only=model.local_files_only,
            )
            path = resolved.path
            manifest = load_hf_directory(
                path,
                model_id=resolved.model_id,
                source_format=model.kind,
            )
    elif model.kind in {"mlx", "mlx-lm"}:
        path = Path(model.source).expanduser().resolve()
        manifest = load_mlx_directory(path, model_id=model.model_id)
    elif model.kind in {"gguf", "llama.cpp"}:
        path = Path(model.source).expanduser().resolve()
        manifest = load_gguf(path, model_id=model.model_id)
    elif model.kind == "tiny":
        if model.source != "qwen2":
            raise ModelLoadError(f"unsupported tiny model family {model.source!r}")
        cache_root = (
            Path(cache_dir).expanduser()
            if cache_dir is not None
            else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pllm"
        )
        path = (cache_root / "pllm-tiny-qwen2-v1").resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{path}.lock"):
            if not (path / "config.json").is_file() or not (path / "model.safetensors").is_file():
                from pllm.sources import _materialize_tiny_model

                _materialize_tiny_model(path)
        manifest = load_hf_directory(
            path,
            model_id=expected_model_id(model),
            source_format="tiny",
        )
    elif model.kind == "ollama":
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            manifest = asyncio.run(
                load_ollama_model(
                    model.endpoint or "http://127.0.0.1:11434",
                    model.source,
                    api_key=api_key,
                )
            )
            if model.model_id is not None:
                manifest.id = model.model_id
            manifest.metadata["model_spec"] = model.to_spec()
            return ResolvedModel(model, manifest, None, None, None)
        raise ModelLoadError("load_model cannot query Ollama inside a running event loop")
    else:
        raise ModelLoadError(f"model kind {model.kind!r} has no public loader")
    checkpoint, source_lock_digest, source_lock = _source_lock(path, model)
    manifest.metadata.update({
        "model_spec": model.to_spec(),
        "checkpoint_digest": checkpoint,
        "source_lock_digest": source_lock_digest,
        "source_lock": source_lock,
        "config_only": not any(row["path"].endswith((".safetensors", ".gguf")) for row in source_lock["files"]),
    })
    return ResolvedModel(model, manifest, path, checkpoint, source_lock_digest)


def resolve_model(
    value: Model | str | Mapping[str, Any],
    *,
    token: str | bool | None = None,
    cache_dir: str | Path | None = None,
    api_key: str | None = None,
    allow_config_only: bool = False,
) -> ResolvedModel:
    try:
        return _resolve_model(
            value,
            token=token,
            cache_dir=cache_dir,
            api_key=api_key,
            allow_config_only=allow_config_only,
        )
    except (ConfigurationError, ModelLoadError):
        raise
    except Exception as exc:
        model = coerce_model(value)
        raise ModelLoadError(f"failed to load model {model.source!r}: {exc}") from exc


def load_model(
    value: Model | str | Mapping[str, Any],
    *,
    token: str | bool | None = None,
    cache_dir: str | Path | None = None,
    api_key: str | None = None,
) -> ModelManifest:
    return resolve_model(
        value,
        token=token,
        cache_dir=cache_dir,
        api_key=api_key,
    ).manifest


__all__ = ["ModelLoadError", "ModelManifest", "load_model"]
