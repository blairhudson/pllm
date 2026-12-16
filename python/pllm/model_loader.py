from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import os
import re
import stat
import sys
from dataclasses import dataclass, replace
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
            with path.open("rb", buffering=0 if getattr(read_policy, "_unbuffered", False) else -1) as stream:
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
    return _validate_resolver_metadata(value, read_policy=read_policy)


def _validate_resolver_metadata(value, *, read_policy=None) -> dict[str, Any]:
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


def _source_lock_name(name: str) -> bool:
    return name != ".pllm-model.json" and any(
        fnmatch.fnmatchcase(name, pattern) for pattern in _DIRECTORY_PATTERNS
    )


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
                if not _source_lock_name(entry.name) or not entry.is_file():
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


def _source_lock(path: Path | str, model: Model, *, read_policy=None,
                 resolved_source=None, _canonical_digest=None,
                 _local_backend=None) -> tuple[str, str, dict[str, Any]]:
    """Preserve source identity; optionally bound reads and retained inventory.

    Policy methods: read_json(path, *, limit=None), hash_file(path).
    Policy limits: max_files, max_name_bytes, max_metadata_bytes, max_file_bytes.
    No-policy callers retain the legacy hashing and JSON behavior unless the
    private exact-local backend owns all observation. In that branch `path` is
    the original locator string, used only for diagnostics.
    """
    if resolved_source is not None or getattr(read_policy, "_unbuffered", False):
        # Refuse before root/model text work, including later Hub blob resolve.
        raise ModelLoadError("strict source root/parser qualification unavailable")
    if _local_backend is not None:
        if read_policy is not None:
            raise ModelLoadError("local lock backend cannot be combined with a read policy")
        resolver = _local_backend.resolver_metadata()
        recorded = _recorded_lock_files(resolver)
        names = tuple(sorted(name for name in _local_backend.names if _source_lock_name(name)))
        return _lock_rows(path, model, resolver, recorded, None, names, lambda name: name,
                          _local_backend.observe, resolved_source, _canonical_digest)
    root = path if path.is_dir() else path.parent
    resolver = _resolver_metadata(root) if read_policy is None else _resolver_metadata(root, read_policy=read_policy)
    hub_commit = None
    source_is_local = Path(model.source).expanduser().exists() if resolved_source is None else False
    if resolved_source is not None:
        if (type(resolved_source) is not ResolvedModelSource
                or resolved_source.path != root or not root.is_absolute()
                or resolved_source.revision != model.revision):
            raise ModelLoadError("resolved source provenance differs from original model/root")
        source_is_local = resolved_source.repo_id is None
        if not source_is_local and (resolved_source.repo_id != model.source
                or model.kind != "huggingface"
                or re.fullmatch(r"[0-9a-f]{40}", model.revision or "") is None):
            raise ModelLoadError("resolved repository provenance requires original pinned model")
        if not source_is_local and any(value is not None and value != expected for value, expected in (
                (resolver.get("repo_id"), model.source), (resolver.get("revision"), model.revision),
                (resolver.get("commit"), model.revision))):
            raise ModelLoadError("resolver metadata differs from original pinned repository")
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
        elif resolved_source is not None:
            raise ModelLoadError("resolved repository root has invalid pinned snapshot layout")
    recorded = _recorded_lock_files(resolver)
    sources = _source_files(path) if read_policy is None else _source_files(path, read_policy=read_policy)

    def relative_name(source):
        return source.name if path.is_file() else source.relative_to(path).as_posix()

    def observe(source, relative):
        return _observe_lock_file(source, relative, root, hub_commit, read_policy)

    return _lock_rows(path, model, resolver, recorded, hub_commit, sources, relative_name, observe,
                      resolved_source, _canonical_digest)


def _recorded_lock_files(resolver):
    return {
        str(row.get("path")): row
        for row in resolver.get("files", [])
        if isinstance(row, dict) and isinstance(row.get("path"), str)
    }


def _lock_rows(path, model, resolver, recorded, hub_commit, sources, relative_name, observe,
               resolved_source, _canonical_digest):
    actual_paths = {relative_name(source) for source in sources}
    missing = set(recorded) - actual_paths
    if missing:
        if resolved_source is not None:
            raise ModelLoadError("model source is missing recorded files")
        raise ModelLoadError(f"model source is missing recorded files: {sorted(missing)}")
    rows = []
    for source in sources:
        relative = relative_name(source)
        record = recorded.get(relative, {})
        candidate = record.get("sha256")
        size, sha256 = observe(source, relative)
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
    digest_value = _digest if _canonical_digest is None else _canonical_digest
    checkpoint = digest_value(_CHECKPOINT_DOMAIN, {"files": rows})
    lock = {
        "schema": _SOURCE_LOCK_SCHEMA,
        "kind": model.kind,
        "repo_id": resolver.get("repo_id") or (model.source if hub_commit else None),
        "revision": resolver.get("revision") or model.revision,
        "commit": resolver.get("commit") or hub_commit,
        "files": rows,
        "checkpoint_digest": checkpoint,
    }
    return checkpoint, digest_value(_SOURCE_LOCK_DOMAIN, lock), lock


def _lock_hub_blob(source, relative, root):
    """Resolve a snapshot link and its repository ETag without reading payload."""
    if source.is_symlink():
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
        return blob, etag
    return source, None


def _observe_lock_file(source, relative, root, hub_commit, read_policy):
    before = source.stat()
    etag = None if hub_commit is None else _lock_hub_blob(source, relative, root)[1]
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
    return before.st_size, sha256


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


def _require_local_hf_config(local: Path) -> None:
    if not local.is_dir() or not (local / "config.json").is_file():
        raise ModelLoadError("absolute local Hugging Face source requires a directory and config.json")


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
            _require_local_hf_config(local)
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


_OWNED_SOURCE_SCHEMA = "pllm.owned_model_source.v1"


def _source_canonical_chunks(value, depth=0):
    """Exact _canonical bytes for the fixed source schemas, without JSON writer.

    One bounded scalar UTF-8 backing, then byte/escape views: no fragment list,
    Unicode writer, joined text or input-selected Unicode character cache. The
    only recursion is schema nesting; quote prices the scalar backing separately.
    """
    if depth > 17:
        raise ModelLoadError("source canonical schema exceeds bounded depth")
    if value is None:
        yield b"null"
    elif type(value) is bool:
        yield b"true" if value else b"false"
    elif type(value) is int:
        if not 0 <= value <= sys.maxsize:
            raise ModelLoadError("source canonical integer exceeds addressable bounds")
        yield str(value).encode("ascii")
    elif type(value) is str:
        yield b'"'
        escapes = {8: b"\\b", 9: b"\\t", 10: b"\\n", 12: b"\\f", 13: b"\\r",
                   34: b'\\"', 92: b"\\\\"}
        raw = value.encode("utf-8")
        view = memoryview(raw)
        for index, byte in enumerate(raw):
            if byte in escapes:
                yield escapes[byte]
            elif byte < 32:
                yield ("\\u%04x" % byte).encode("ascii")
            else:
                yield view[index:index + 1]
        yield b'"'
    elif type(value) is list:
        yield b"["
        for index, item in enumerate(value):
            if index:
                yield b","
            yield from _source_canonical_chunks(item, depth + 1)
        yield b"]"
    elif type(value) is dict:
        if len(value) > 32 or any(type(key) is not str for key in value):
            raise ModelLoadError("source canonical object is not fixed-schema")
        yield b"{"
        for index, key in enumerate(sorted(value)):
            if index:
                yield b","
            yield from _source_canonical_chunks(key, depth + 1)
            yield b":"
            yield from _source_canonical_chunks(value[key], depth + 1)
        yield b"}"
    else:
        raise ModelLoadError("unsupported source canonical value")


def _source_canonical_digest(domain, value):
    digest = hashlib.sha256(domain)
    for block in _source_canonical_chunks(value):
        digest.update(block)
    return digest.hexdigest()


def _source_descriptor_bytes(value, limit):
    """At most M backing + M returned bytes; caller reserves BEFORE entry."""
    storage = bytearray(limit)
    view, used = memoryview(storage), 0
    for block in _source_canonical_chunks(value):
        end = used + len(block)
        if end > limit:
            raise ModelLoadError("owned source descriptor exceeds metadata envelope")
        view[used:end] = block
        used = end
    return bytes(view[:used])


def _source_declared_fields(model, policy):
    from pllm.sources import BundleModel
    if type(model) not in (Model, BundleModel):
        raise ModelLoadError("source storage requires a concrete declared Model")
    _reject_unenforced_checkpoint_pin(model)
    result = {}
    for name in ("source", "kind", "model_id", "revision", "local_files_only", "endpoint"):
        value = getattr(model, name)
        if name == "local_files_only":
            valid = type(value) is bool
        elif name in {"source", "kind"}:
            valid = type(value) is str
        else:
            valid = value is None or type(value) is str
        if not valid or type(value) is str and len(value) > policy.metadata_bytes:
            raise ModelLoadError("declared model field exceeds source envelope")
        result[name] = value
    if model.kind not in {"huggingface", "safetensors"}:
        raise ModelLoadError("owned source storage supports HF/Safetensors directories only")
    return result


def _source_policy(policy, funding):
    from pllm.runtime.source_io import SourceReadPolicy, _MetadataAdmission
    if (type(policy) is not SourceReadPolicy or not policy.bounded_json
            or type(funding) is not _MetadataAdmission or funding._legacy_lock
            or not callable(funding._admit_peak)
            or not 0 < policy.metadata_bytes <= sys.maxsize
            or not 0 < policy.inventory_nodes <= sys.maxsize):
        raise ModelLoadError("source storage requires bounded policy and live shared funding owner")
    # Do not let an ABI/backend shape predicate stand in for the missing native
    # float/CPython parser contract, or allocate replacement policy before entry.
    raise ModelLoadError("strict source policy requires unavailable entry/parser bindings")


def _source_schema_frame_bytes():
    from pllm.runtime.source_io import _code_slot_inventory, _json_frames_supported
    from pllm.runtime.hf_hub import _is_complete_snapshot
    functions = (_source_canonical_chunks, _source_canonical_digest, _source_descriptor_bytes,
        _source_declared_fields, _source_policy, _source_storage_quote, _source_asset_name,
        _source_validate_rows, _source_descriptor_validate, _snapshot_model_source,
        _attach_model_source, _source_close_handles, _source_close_root_slots,
        _OwnedModelSource.__init__, _OwnedModelSource.close,
        _OwnedModelSource._publish_payload, _SourceStorageCustody.__init__,
        _SourceStorageCustody._enter, _SourceStorageCustody._fail,
        _source_lock, _source_files, _source_inventory_budget, _resolver_metadata, _file_digest, _sha256_file,
        _source_schema_frame_bytes, resolve_huggingface_source, _is_complete_snapshot)
    if not _json_frames_supported(functions):
        raise ModelLoadError("owned source storage frame layout unsupported")
    # Actual fixed call graph plus canonical generator recursion (at most two
    # frames per level, depth <=17). Parser's recursive frames are priced by its
    # separate _JSONCensus and never borrowed from Forward's phase allowance.
    return 32768 * (len(_code_slot_inventory(functions)) + 2 * 17)


def _source_storage_quote(policy, *, model, root, destination):
    # A dataclass quote is not derivation/provenance. The unavailable strict
    # seam cannot qualify parser/root representations or price its own entry.
    raise ModelLoadError("strict source quote requires unavailable entry/root/parser bindings")


def _source_close_handles(handles):
    error = None
    # Keep the original map attached. Unknown actions are never replayed; all
    # other independently actionable handles still get their cleanup attempt.
    for name in tuple(handles):
        handle = handles[name]
        if handle._source_state in ("close_active", "close_unknown"):
            continue
        try:
            handle.close()
        except BaseException as exc:
            if error is None:
                error = exc
        if handle._source_state == "retired_ack":
            del handles[name]
    if error is not None:
        raise error
    if handles:
        raise ModelLoadError("source handle cleanup unresolved; unknown actions not retried")


def _source_close_root_slots(owner):
    """Independent fixed NativeFD slots; cached raw errors are evidence only."""
    first = None
    unresolved = False
    for slot, error_slot in (("_root_fd_a", "_root_fd_a_close_error"),
                             ("_root_fd_b", "_root_fd_b_close_error")):
        handle = getattr(owner, slot)
        if handle is None:
            if owner._root_walk_state is not None:
                unresolved = True
            continue
        try:
            native = type(handle)
            state = handle.state
            if state in (native.OPEN, native.OPEN_FAILED):
                if getattr(owner, error_slot) is not None:
                    unresolved = True
                    continue
                # Native stages CLOSE_ACTIVE/UNKNOWN itself. No replay after
                # ambiguous close, even if an older raw error remains rooted.
                try:
                    handle.close()
                except BaseException as exc:
                    setattr(owner, error_slot, exc)
                    if owner.cleanup_failure is None:
                        owner.cleanup_failure = exc
                    raise
                state = handle.state
            if state != native.CLOSED:
                # INERT/OPEN_ERROR has no acquired FD, but is NOT a close ACK.
                # CLOSE_ACTIVE/UNKNOWN is never retried or reconstructed.
                unresolved = True
        except BaseException as exc:
            # A status read failure is a fresh boundary failure, not a new
            # native-close original. Never overwrite earlier raw close evidence.
            if first is None:
                first = exc
            unresolved = True
    if first is not None:
        raise first
    if unresolved:
        raise ModelLoadError("source root cleanup unresolved; unknown actions not retried")
    if owner._root_walk_state is not None:
        owner._root_walk_state = "retired"
        owner._root_active_slot = None


class _SourceStorageCustody:
    """Private caller-owned durable slot, allocated under caller entry funding.

    Caller must retain this slot in an already-funded durable owner BEFORE
    entry, not a local/traceback-only owner. No registry, budget, qualification
    marker, or A-local frame-settlement API is provided. The concrete Core entry
    lease/settlement binding is absent, so entry remains unavailable.
    """
    __slots__ = ("owner", "entry_lease", "state")

    def __init__(self):
        self.entry_lease = None
        self.state = "vacant"
        # Preallocate inert control owners under the caller's existing contract,
        # never by deriving a quote inside an unfunded source entry.
        self.owner = _OwnedModelSource()

    def _enter(self):
        if (self.state != "vacant" or self.owner.state != "initializing" or self.entry_lease is not None
                or self.owner.handles or self.owner.descriptor is not None
                or self.owner.descriptor_bytes is not None or self.owner._charge
                or self.owner._funding is not None or self.owner._entry_active
                or self.owner._entry_failed or self.owner.primary is not None
                or self.owner._release_state != "inert"
                or self.owner._root_walk_state is not None
                or self.owner._root_fd_a is not None or self.owner._root_fd_b is not None):
            raise ModelLoadError("source custody slot occupied or unresolved")
        self.state = "occupied"
        self.owner._custody = self
        self.owner._entry_active = True

    def _fail(self, primary):
        self.owner.primary = primary
        self.owner._entry_active = False
        self.owner._entry_failed = True
        self.owner.state = self.state = "unresolved"


class _OwnedModelSource:
    """Reusable source descriptor/FD owner; external root owns ALL deletions.

    Trusted process/private immutable directory premise only. Not OS sealing,
    hostile-same-user Python protection, a manifest, or decoder readiness.
    Root retirement after every reader/worker stops belongs to future caller B.
    """
    __slots__ = ("descriptor_bytes", "descriptor", "handles", "model_id", "_funding", "_charge",
                 "state", "primary", "cleanup_failure", "_custody", "_entry_active",
                 "_entry_failed", "_release_state", "_release_error", "associations",
                 "rows", "source_lock", "revalidation", "_name_bytes",
                 "_root_fd_a", "_root_fd_b", "_root_walk_state", "_root_active_slot",
                 "_root_fd_a_close_error", "_root_fd_b_close_error")

    def __init__(self):
        self.descriptor_bytes = self.descriptor = self.model_id = None
        self.handles = {}
        self.associations = self.rows = self.source_lock = self.revalidation = None
        self._funding = self._custody = None
        self._charge = 0
        self._name_bytes = 0
        self.state = "initializing"
        self.primary = self.cleanup_failure = self._release_error = None
        self._entry_active = self._entry_failed = False
        self._release_state = "inert"
        self._root_fd_a = self._root_fd_b = None
        self._root_walk_state = self._root_active_slot = None
        self._root_fd_a_close_error = self._root_fd_b_close_error = None

    def _publish_payload(self, name, policy):
        """Funded local table operation, not a source-entry qualification.

        Initializers operate on the returned owner only AFTER this insertion.
        No handle is acquired by a temporary constructor or traceback-only owner.
        """
        from pllm.runtime.bundle_storage import FilePayload
        if self.state != "initializing" or not self._entry_active or self._entry_failed:
            raise ModelLoadError("source owner is not initializing")
        _source_asset_name(name, policy)
        if name in self.handles:
            raise ModelLoadError("source payload slot occupied or unresolved")
        name_bytes = len(name.encode("utf-8"))
        if len(self.handles) >= policy.max_files or self._name_bytes + name_bytes > policy.max_name_bytes:
            raise ModelLoadError("source payload table exceeds funded inventory envelope")
        payload = FilePayload._inert_source()
        self.handles[name] = payload
        self._name_bytes += name_bytes
        return payload

    def close(self):
        if self.state == "retired":
            return
        if self._entry_active or self.state == "cleanup-active":
            raise ModelLoadError("source entry or cleanup still active")
        if self._release_state in ("close_active", "close_unknown"):
            raise ModelLoadError("source charge release unresolved; action not retried")
        previous_state = self.state
        self.state = "cleanup-active"
        error = None
        try:
            _source_close_root_slots(self)
        except BaseException as exc:
            error = exc
        try:
            _source_close_handles(self.handles)
        except BaseException as exc:
            if self.cleanup_failure is None and any(
                    exc is handle._source_close_error or exc is handle._source_unlink_error
                    for handle in self.handles.values()):
                self.cleanup_failure = exc
            if error is None:
                error = exc
        if error is not None:
            self.state = "unresolved"
            raise error
        if self._entry_failed:
            # Even all FD ACKs cannot prove failed-entry frame retirement.
            # Keep metadata, entry lease, custody, and the full charge attached.
            self.state = "unresolved"
            raise ModelLoadError("failed source entry requires unavailable Core settlement binding")
        if previous_state != "ready" or self._custody is None or self._custody.state != "returned":
            self.state = "unresolved"
            raise ModelLoadError("source owner has no completed entry transfer")
        try:
            self.descriptor_bytes = self.descriptor = None
            self.model_id = self.associations = self.rows = self.source_lock = self.revalidation = None
            self._name_bytes = 0
        except BaseException as exc:
            if self.cleanup_failure is None:
                self.cleanup_failure = exc
            self.state = "unresolved"
            raise
        # Stage action before callback. An ambiguous failure keeps the original
        # charge and durable root; successful release is never replayed.
        self._release_state = "close_active"
        try:
            self._funding.release(self._charge)
        except BaseException as exc:
            self._release_error = exc
            self._release_state = "close_unknown"
            self.state = "unresolved"
            raise
        self._release_state = "retired_ack"
        self._charge = 0
        self.state = "retired"
        self._custody.state = "retired"


class _AttachedModelSource(_OwnedModelSource):
    """Readonly reader owner; never file or directory deletion authority."""
    __slots__ = ()


def _source_asset_name(name, policy):
    from pllm.runtime.bundle_storage import _private_basename
    _private_basename(name)
    if len(name) > policy.max_name_bytes or len(name.encode("utf-8")) > policy.max_name_bytes:
        raise ModelLoadError("owned source asset name exceeds envelope")


def _source_validate_rows(rows, policy):
    if type(rows) is not list or not rows or len(rows) > policy.max_files:
        raise ModelLoadError("owned source inventory must be bounded nonempty rows")
    seen, storage = set(), 0
    for row in rows:
        if type(row) is not dict or set(row) != {"path", "size", "sha256"}:
            raise ModelLoadError("invalid owned source inventory row")
        _source_asset_name(row["path"], policy)
        storage = _source_inventory_budget(row["path"], len(seen) + 1, storage, policy)
        if (row["path"] in seen or type(row["size"]) is not int
                or not 0 < row["size"] <= policy.file_bytes
                or type(row["sha256"]) is not str or _DIGEST.fullmatch(row["sha256"]) is None):
            raise ModelLoadError("duplicate, zero-length, oversized or invalid owned source asset")
        seen.add(row["path"])
    if rows != sorted(rows, key=lambda row: row["path"]):
        raise ModelLoadError("owned source inventory is not canonical")


def _source_descriptor_validate(value, *, expected_model, checkpoint, source_lock, policy):
    """Validate without cache/origin reads, model inspection or semantic lowering."""
    from pllm.runtime.source_io import _source_absolute_text, _source_lock_storage
    declared = _source_declared_fields(expected_model, policy)
    if (type(value) is not dict or set(value) != {"schema", "model", "original_root", "owned_root",
            "source_digest", "checkpoint_digest", "source_lock_digest", "source_lock", "files", "extra_files", "associations"}
            or value["schema"] != _OWNED_SOURCE_SCHEMA
            or type(value["model"]) is not dict
            or set(value["model"]) != set(declared)
            or any(type(value["model"][key]) is not type(expected) or value["model"][key] != expected
                   for key, expected in declared.items())
            or type(checkpoint) is not str or _DIGEST.fullmatch(checkpoint) is None
            or type(source_lock) is not str or _DIGEST.fullmatch(source_lock) is None
            or value["source_digest"] != checkpoint or value["checkpoint_digest"] != checkpoint
            or value["source_lock_digest"] != source_lock):
        raise ModelLoadError("owned source descriptor/model/checkpoint association mismatch")
    for key in ("original_root", "owned_root"):
        raw = value[key]
        _source_absolute_text(raw, policy.metadata_bytes)
    lock = value["source_lock"]
    _source_lock_storage(lock)
    if (lock["schema"] != _SOURCE_LOCK_SCHEMA or lock["kind"] != expected_model.kind
            or lock["checkpoint_digest"] != checkpoint
            or any(item is not None and type(item) is not str
                   for item in (lock["repo_id"], lock["revision"], lock["commit"]))):
        raise ModelLoadError("invalid original SourceLock association")
    from pllm.sources import BundleModel
    raw_source = expected_model.source
    repository = (type(expected_model) is not BundleModel and expected_model.kind == "huggingface"
                  and not raw_source.startswith("/")
                  and not raw_source.startswith(("./", "../", "~")))
    if repository:
        original_root = Path(value["original_root"])
        if (re.fullmatch(r"[0-9a-f]{40}", expected_model.revision or "") is None
                or lock["repo_id"] != raw_source or lock["revision"] != expected_model.revision
                or lock["commit"] != expected_model.revision
                or original_root.name != expected_model.revision
                or original_root.parent.name != "snapshots"
                or original_root.parent.parent.name != "models--" + raw_source.replace("/", "--")):
            raise ModelLoadError("original pinned repository/model/SourceLock association mismatch")
    _source_validate_rows(lock["files"], policy)
    _source_validate_rows(value["files"], policy)
    if type(value["extra_files"]) is not list:
        raise ModelLoadError("invalid extra authenticated inventory")
    if value["extra_files"]:
        _source_validate_rows(value["extra_files"], policy)
    original = {row["path"]: row for row in lock["files"]}
    extra = {row["path"]: row for row in value["extra_files"]}
    owned = {row["path"]: row for row in value["files"]}
    if (set(original) & set(extra) or owned != {**original, **extra}
            or any(name == ".pllm-model.json" or not any(fnmatch.fnmatchcase(name, pattern)
                       for pattern in _DIRECTORY_PATTERNS) for name in original)
            or any(not name.startswith("tokenizer") or any(fnmatch.fnmatchcase(name, pattern)
                       for pattern in _DIRECTORY_PATTERNS) for name in extra)):
        raise ModelLoadError("owned inventory differs from original lock plus explicit extras")
    if (_source_canonical_digest(_CHECKPOINT_DOMAIN, {"files": lock["files"]}) != checkpoint
            or _source_canonical_digest(_SOURCE_LOCK_DOMAIN, lock) != source_lock):
        raise ModelLoadError("original SourceLock canonical digest mismatch")
    associations = value["associations"]
    tokenizer = sorted(name for name in owned if name.startswith(("tokenizer", "vocab", "merges", "special_tokens", "added_tokens"))
                       or name.endswith((".model", ".tiktoken")))
    if ("config.json" not in owned or not any(name.endswith(".safetensors") for name in owned)
            or associations != {"config": "config.json", "tokenizer": tokenizer}):
        raise ModelLoadError("owned config/tokenizer association mismatch")
    return value


def _snapshot_model_source(model, destination, policy, funding, *, custody):
    """Private source-only snapshot; destination authority is external premise.

    No directory creation/deletion, semantic inspection, lowering, tokenizer
    library, normal route activation, or inference-derived public identity.
    """
    if type(custody) is not _SourceStorageCustody:
        raise ModelLoadError("source entry requires caller-owned durable custody")
    custody._enter()
    try:
        # No concrete existing entry-lease binding supplies a trusted startup
        # layout/control quote. Do not inventory frames, replace policy, inspect
        # model-dependent text, resolve roots, or invent a bootstrap allowance.
        # Future entry must hold that immutable entry quote with THIS funding
        # authority first. Root and native/CPython parser bindings also remain
        # absent. Caller-owned custody keeps the failed entry durably visible.
        raise ModelLoadError("strict source entry funding/root/parser bindings unavailable")
    except BaseException as exc:
        custody._fail(exc)
        raise


def _attach_model_source(descriptor_bytes, *, expected_model, checkpoint, source_lock, policy, funding, custody):
    """Reusable private attachment; caller B must reserve transport bytes BEFORE read.

    This entry reserves a second descriptor backing and parser before construction;
    it cannot retroactively fund caller-owned input bytes or grant public trust.
    """
    if type(custody) is not _SourceStorageCustody:
        raise ModelLoadError("source entry requires caller-owned durable custody")
    custody._enter()
    try:
        # Refuse before parsing, Path construction, destination resolve, and
        # descriptor-dependent allocations. No A-local catch can settle frames.
        raise ModelLoadError("strict source entry funding/root/parser bindings unavailable")
    except BaseException as exc:
        custody._fail(exc)
        raise


__all__ = ["ModelLoadError", "ModelManifest", "load_model"]
