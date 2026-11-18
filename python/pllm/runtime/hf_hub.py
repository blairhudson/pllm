from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .source_io import SourceReadPolicy

class HuggingFaceSourceError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ResolvedModelSource:
    path: Path
    model_id: str
    repo_id: str | None
    revision: str | None


_HF_ALLOW_PATTERNS = (
    "*.json",
    "*.safetensors",
    "*.model",
    "*.txt",
    "*.tiktoken",
    "tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "merges.txt",
    "vocab.*",
)

_HF_IGNORE_PATTERNS = (
    "*.bin",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.onnx",
    "*.h5",
    "*.msgpack",
    "*.gguf",
)


def _validate_cached_pin_request(cache_root, repo_id, revision, policy):
    """Pure supported grammar, not an activated root or admission contract."""
    from .source_io import SourceReadPolicy
    if type(policy) is not SourceReadPolicy:
        raise HuggingFaceSourceError("invalid cached-pin policy")
    # Recheck exact limits before touching input, including forged dataclasses.
    for value, ceiling in ((policy.metadata_bytes, 16 << 20),
                           (policy.file_bytes, 4 << 30),
                           (policy.inventory_nodes, 65536)):
        if type(value) is not int or not 0 < value <= ceiling:
            raise HuggingFaceSourceError("invalid cached-pin policy limits")
    if (type(policy.bounded_json) is not bool or type(policy._unbuffered) is not bool
            or not policy.bounded_json or not policy._unbuffered):
        raise HuggingFaceSourceError("cached-pin requires bounded unbuffered policy")
    if (type(cache_root) is not str or type(repo_id) is not str or type(revision) is not str
            or not 0 < len(cache_root) <= policy.metadata_bytes
            or not 3 <= len(repo_id) <= min(193, policy.metadata_bytes)
            or len(revision) != 40 or len(revision) > policy.metadata_bytes):
        raise HuggingFaceSourceError("invalid cached-pin input bounds")
    if (not cache_root.startswith("/") or "//" in cache_root
            or len(cache_root) > 1 and cache_root.endswith("/")):
        raise HuggingFaceSourceError("invalid cached-pin cache root")
    start = 1
    for index in range(1, len(cache_root) + 1):
        if index == len(cache_root) or cache_root[index] == "/":
            width = index - start
            if ((width == 1 and cache_root.startswith(".", start))
                    or (width == 2 and cache_root.startswith("..", start))):
                raise HuggingFaceSourceError("invalid cached-pin cache component")
            start = index + 1
    for char in cache_root:
        point = ord(char)
        if point <= 31 or 127 <= point <= 159 or 0xD800 <= point <= 0xDFFF:
            raise HuggingFaceSourceError("invalid cached-pin cache character")
    slash = repo_id.find("/")
    if not 1 <= slash <= 96 or not 1 <= len(repo_id) - slash - 1 <= 96:
        raise HuggingFaceSourceError("invalid cached-pin repository")
    for start, end in ((0, slash), (slash + 1, len(repo_id))):
        for index in range(start, end):
            char = repo_id[index]
            alnum = "a" <= char <= "z" or "A" <= char <= "Z" or "0" <= char <= "9"
            if not alnum and (index in (start, end - 1) or char not in "_-."):
                raise HuggingFaceSourceError("invalid cached-pin repository component")
        if (repo_id.find("..", start, end) != -1 or repo_id.find("--", start, end) != -1
                or repo_id.endswith(".git", start, end)):
            raise HuggingFaceSourceError("unsupported cached-pin repository component")
    if any(not ("0" <= char <= "9" or "a" <= char <= "f") for char in revision):
        raise HuggingFaceSourceError("invalid cached-pin revision")


def _open_cached_pin_root(cache_root, repo_id, revision, policy, *, custody, admission):
    # No validation, inventory, import, factory, callback or FS before refusal.
    # Populating a lease/quote cannot create the absent implementation binding.
    raise HuggingFaceSourceError("strict bounded source root producer unavailable")


def _walk_cached_pin_root(cache_root, repo_id, revision, policy, *, custody, admission):
    """Unwired mechanical inventory body; C_entry must precede this frame.

    Result borrows custody.owner's final slot. No immutable directory guarantee,
    pathname identity, SourceLock identity, or standalone FD transfer. Future
    identity binding needs a funded same-FD fstat API that does not exist here.
    """
    from .source_io import _cached_pin_root_peak, _MetadataAdmission
    from pllm.model_loader import _SourceStorageCustody
    _validate_cached_pin_request(cache_root, repo_id, revision, policy)
    if type(custody) is not _SourceStorageCustody or type(admission) is not _MetadataAdmission:
        raise HuggingFaceSourceError("cached-pin root custody/admission unavailable")
    owner = custody.owner
    if (owner._root_walk_state is not None or owner._root_fd_a is not None
            or owner._root_fd_b is not None):
        raise HuggingFaceSourceError("cached-pin root slots occupied or unresolved")
    # This refuses today: trusted startup/base/native control pricing absent.
    # It is not a C_entry calculation or a source V+W storage grant.
    peak = _cached_pin_root_peak(policy, cache_root, repo_id, revision)
    admission.admit(peak)
    from pllm import _native
    native = _native._ReadonlyFD
    owner._root_walk_state = "walking"
    try:
        owner._root_fd_a = native()
        owner._root_fd_b = native()
        current = owner._root_fd_a
        if current.state != native.INERT or owner._root_fd_b.state != native.INERT:
            raise HuggingFaceSourceError("cached-pin root owner not inert")
        owner._root_active_slot = "a"
        current.open_absolute(b"/", native.DIRECTORY)
        if current.state != native.OPEN or current.kind != native.DIRECTORY:
            raise HuggingFaceSourceError("cached-pin root acquisition unresolved")
        cursor, phase = 1, 0
        while True:
            # One cursor, one bounded component, no parts/split inventory.
            admission.admit(peak)
            if cursor < len(cache_root):
                end = cache_root.find("/", cursor)
                if end == -1:
                    end = len(cache_root)
                component = cache_root[cursor:end]
                cursor = end + 1
            elif phase == 0:
                slash = repo_id.find("/")
                component = "models--" + repo_id[:slash] + "--" + repo_id[slash + 1:]
                phase = 1
            elif phase == 1:
                component = "snapshots"
                phase = 2
            elif phase == 2:
                component = revision
                phase = 3
            else:
                break
            encoded = component.encode("utf-8")
            target_slot = "b" if owner._root_active_slot == "a" else "a"
            target = owner._root_fd_b if target_slot == "b" else owner._root_fd_a
            if target.state == native.CLOSED:
                # Old + new wrappers overlap, priced before constructor. Publish
                # inert replacement before ANY acquisition; never reuse a wrapper.
                admission.admit(peak)
                replacement = native()
                if target_slot == "b":
                    owner._root_fd_b = replacement
                else:
                    owner._root_fd_a = replacement
                target = replacement
            if target.state != native.INERT:
                raise HuggingFaceSourceError("cached-pin child slot unresolved")
            target.open_at(current, encoded, native.DIRECTORY)
            if target.state != native.OPEN or target.kind != native.DIRECTORY:
                raise HuggingFaceSourceError("cached-pin child acquisition unresolved")
            # Acquisition ACK first, then one predecessor close. Raw original is
            # rooted immediately; status or result failure cannot discard slots.
            try:
                current.close()
            except BaseException as exc:
                if owner._root_active_slot == "a":
                    owner._root_fd_a_close_error = exc
                else:
                    owner._root_fd_b_close_error = exc
                if owner.cleanup_failure is None:
                    owner.cleanup_failure = exc
                raise
            if current.state != native.CLOSED:
                raise HuggingFaceSourceError("cached-pin predecessor close unresolved")
            owner._root_active_slot = target_slot
            current = target
        if current.state != native.OPEN or current.kind != native.DIRECTORY:
            raise HuggingFaceSourceError("cached-pin result unresolved")
        # Tuple allocation failure remains inside retained failure boundary.
        result = (owner, owner._root_active_slot, cache_root, repo_id, revision)
        owner._root_walk_state = "ready"
        return result
    except BaseException as exc:
        if owner.primary is None:
            owner.primary = exc
        owner._root_walk_state = "unresolved"
        raise


def _configure_hf_transfer() -> None:
    # HTTP leaves resumable partial files in the Hub cache. Xet can be restored
    # explicitly for installations where its all-or-nothing transfers are useful.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _is_complete_snapshot(path: Path, *, read_policy: SourceReadPolicy | None = None) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    if read_policy is not None:
        files = read_policy.directory_files(path, patterns=("*.safetensors.index.json", "*.safetensors"))
        indexes = tuple(item for item in files if item.name.endswith(".safetensors.index.json"))
        if len(indexes) > 1:
            raise HuggingFaceSourceError("ambiguous Safetensors source indexes")
    else:
        indexes = tuple(path.glob("*.safetensors.index.json"))
    if not indexes:
        return any(item.name.endswith(".safetensors") for item in files) if read_policy is not None else any(path.glob("*.safetensors"))
    try:
        for index_path in indexes:
            payload = (read_policy.read_json(index_path) if read_policy is not None
                       else json.loads(index_path.read_text(encoding="utf-8")))
            weight_map = payload.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                return False
            if read_policy is not None and (len(weight_map) > read_policy.inventory_nodes
                    or any(type(filename) is not str or Path(filename).name != filename
                           for filename in weight_map.values())):
                return False
            if any(not (path / str(filename)).is_file() for filename in set(weight_map.values())):
                return False
    except (OSError, TypeError, ValueError):
        return False
    return True


def resolve_huggingface_source(
    source: str | os.PathLike[str],
    *,
    model_id: str | None = None,
    revision: str | None = None,
    token: str | bool | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
    read_policy: SourceReadPolicy | None = None,
    require_cached_pin: bool = False,
    _root_only: bool = False,
    _root_retain=None,
) -> ResolvedModelSource:
    """Resolve a local HF directory or download a Hub snapshot.

    The resolver intentionally downloads only Safetensors and tokenizer/config
    assets. Pickle-based ``pytorch_model.bin`` files are rejected by the strict
    compiler.

    Private strict/root-only lookup is unavailable: no qualified bounded root
    producer exists. Legacy/default resolution keeps its ordinary behavior.
    """

    if type(require_cached_pin) is not bool or type(_root_only) is not bool:
        raise HuggingFaceSourceError("invalid cached-pin/root-only mode")
    if _root_only or require_cached_pin:
        # Cache-only snapshot_download, expanduser, and unrestricted resolve
        # are not bounded root producers. Refuse before source coercion or any
        # caller callback; no Python marker can supply the missing binding.
        raise HuggingFaceSourceError("strict bounded source root producer unavailable")
    raw = str(source)
    repo_id: str | None = None
    path = Path(raw).expanduser()
    if path.exists():
        path = path.resolve()
        resolved_id = model_id or path.name
    else:
        repo_id = raw
        _configure_hf_transfer()
        try:
            from huggingface_hub import snapshot_download

            offline = local_files_only or os.environ.get("HF_HUB_OFFLINE", "").lower() in {
                "1",
                "on",
                "true",
                "yes",
            }
            downloaded = snapshot_download(
                repo_id=repo_id,
                revision=revision,
                token=token,
                cache_dir=None if cache_dir is None else str(cache_dir),
                local_files_only=offline,
                allow_patterns=list(_HF_ALLOW_PATTERNS),
                ignore_patterns=list(_HF_IGNORE_PATTERNS),
            )
            downloaded_path = Path(downloaded)
            path = downloaded_path.resolve()
        except Exception as exc:
            raise HuggingFaceSourceError(f"failed to resolve Hugging Face model {repo_id!r}: {exc}") from exc
        resolved_id = model_id or repo_id

    if not _is_complete_snapshot(path, read_policy=read_policy):
        raise HuggingFaceSourceError(f"model source is incomplete or has no Safetensors weights: {path}")
    return ResolvedModelSource(path=path, model_id=str(resolved_id), repo_id=repo_id, revision=revision)
