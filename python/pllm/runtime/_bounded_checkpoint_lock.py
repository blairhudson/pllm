"""Dormant exact-local directory lock pass; no admission, funding, or cache.

The caller supplies an already checked Model and admitted source byte envelope,
root identity and full `_files` inventory (admitted entry + target identities,
not just lock rows). A lock pass does not enforce the Model's checkpoint pin.
Revisions, when present, must be strict UTF-8 and at most 256 bytes.
Only direct regular admitted leaves are accepted; link targets are never read. Each pass
pins the root, scans it twice, and independently walks one leaf scope per content
observation. A second call with the same binding does all work again.

For n locator components, the pinned root holds n+1 custody fds and a direct
leaf walk adds n+2. CPython fd-scandir uses one internal duplicate while scanning
(not concurrent with leaf walks), rewinds on exit, and does not report closedir
errors. The close gate covers custody-owned fds; this is not a retirement proof
for libc's enumeration handle. The inherited custody/build limitations apply.
Checks are observational, not an atomic filesystem snapshot. The separate pure
quote below counts explicit operations; it does not fund or run this pass.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
import stat

from pllm import model_loader
from pllm.configuration import Model

from ._bounded_config_source import _directory_custody, _validate_locator
from .delegated_source import (
    DelegatedSourceError, _bounded_inventory, _DECODER_SOURCE_BYTES,
    _DECODER_METADATA_BYTES, _MAX_FILES, _MAX_HEADER_BYTES, _MAX_METADATA_BYTES,
    _MAX_SOURCE_BYTES, _stat_identity,
)
from .source_io import SourceReadError, SourceReadPolicy

_RESOLVER = ".pllm-model.json"
_CHUNK_BYTES = 64 << 10
_MAX_REVISION_BYTES = 256


@dataclass(frozen=True, slots=True)
class _LockQuote:
    """Upper bounds, not a reservation, authorization, or observed inventory."""

    components: int
    leaf_scopes: int
    open_attempts: int
    close_attempts: int
    stat_attempts: int
    fstat_attempts: int
    scandir_attempts: int
    yielded_entries: int
    readlink_attempts: int
    pread_attempts: int
    requested_bytes: int
    peak_custody_fds: int
    custody_fd_slots: int


def _quote_exact_local(locator: str, *, source_bytes: int,
                       capacity="decoder") -> _LockQuote:
    """Pure pre-observation envelope for one `_lock_exact_local` invocation.

    Validate using the shared bounded locator grammar and capacity limits; do
    not inspect a directory, an admitted inventory, or a Model. This quote does
    not qualify those inputs or the runtime/parser, nor enforce a checkpoint pin.

    Counts are explicit Python os-operation attempts, including cleanup attempts,
    not native syscall counts (CPython/libc/kernel may retry or do other work).
    Requested bytes are the sum of logical pread count arguments, not bytes
    returned, allocated memory, RSS, allocator overhead, or kernel work. Hashing,
    parsing, canonicalization, anchor/admission and pre-quote work are excluded.
    This supplies no time, native allocation, or filesystem-work bound.

    The pinned walk contributes open n+1, stat 2n+2, fstat 2n+3.
    Two inventory scans add at most 128 stat and four root fstat calls.
    Each direct leaf scope adds open n+2, stat 2n+8 and fstat 2n+7.
    There are at most 64 leaf scopes, INCLUDING the optional resolver: it is
    read once and excluded from the hashed names. The first scan must finish
    within 64 entries to reach the second, which may refuse on entry 65.

    Let B = source_bytes + shared metadata limit. Inventory bounds total payload
    by B. Chunked leaves cost at most ceil(B/65536) plus 64 payload attempts
    (including a possible zero-length resolver read); at most 64 EOF probes
    add 64 requested bytes. No retry/completion loop is included.

    Peak custody is pinned n+1 plus leaf n+2, with two n+4 fd-slot arrays.
    fd-scandir's internal duplicate is NOT custody-owned and never overlaps a
    leaf scope; it therefore does not raise that peak. Its native lifecycle
    is not covered by explicit open/close counts. Close attempts do not prove
    actual retirement: any close failure invalidates successful lock return,
    and the quote does not bound descriptors leaked across failed invocations.
    """
    parts = _validate_locator(locator).components
    if (type(capacity) is not str or capacity not in ("capsule", "decoder")
            or type(source_bytes) is not int
            or not 0 < source_bytes <= (_DECODER_SOURCE_BYTES if capacity == "decoder"
                                        else _MAX_SOURCE_BYTES)):
        raise DelegatedSourceError("invalid exact-local quote capacity or source bytes")
    n, leaves = len(parts), _MAX_FILES
    payload = source_bytes + (_DECODER_METADATA_BYTES if capacity == "decoder"
                              else _MAX_METADATA_BYTES)
    opens = n + 1 + leaves * (n + 2)
    return _LockQuote(
        components=n,
        leaf_scopes=leaves,
        open_attempts=opens,
        close_attempts=opens,
        stat_attempts=2 * n + 2 + 2 * _MAX_FILES + leaves * (2 * n + 8),
        fstat_attempts=2 * n + 7 + leaves * (2 * n + 7),
        scandir_attempts=2,
        yielded_entries=2 * _MAX_FILES + 1,
        readlink_attempts=0,
        pread_attempts=(payload + _CHUNK_BYTES - 1) // _CHUNK_BYTES + 2 * leaves,
        requested_bytes=payload + leaves,
        peak_custody_fds=2 * n + 3,
        custody_fd_slots=2 * (n + 4),
    )


def _identity_shape(identity, size):
    return (type(identity) is tuple and len(identity) == size
            and all(type(part) is int for part in identity))


def _quote_exact_local_inventory(locator: str, *, source_bytes: int,
                                 capacity="decoder") -> _LockQuote:
    """Pure explicit-attempt envelope for dormant one-scan discovery.

    Reuse locator/source-budget validation, not lock-pass operation counts.
    Walk + final ancestor recheck cost n+1 opens/closes, 2n+2 stats and
    2n+3 fstats. Two additional root fstats bracket the single scan. At most
    max_files classified entries are statted; ignored entries still count
    toward max_files+1 yields, with refusal before stat on the excess entry.

    No payload reads, leaf opens or readlinks. Peak custody is n+1 FDs in n+4
    custody slots. CPython's internal scandir FD duplicate is outside custody
    counts and may coexist with them. No native/syscall/CPython cost bound or
    closedir-error/retirement proof is supplied. Output backing, earlier
    root/config observations and all provisioning are outside this quote.
    """
    n = _quote_exact_local(locator, source_bytes=source_bytes,
                           capacity=capacity).components
    return _LockQuote(
        components=n, leaf_scopes=0, open_attempts=n + 1, close_attempts=n + 1,
        stat_attempts=2 * n + 2 + _MAX_FILES, fstat_attempts=2 * n + 5,
        scandir_attempts=1, yielded_entries=_MAX_FILES + 1,
        readlink_attempts=0, pread_attempts=0, requested_bytes=0,
        peak_custody_fds=n + 1, custody_fd_slots=n + 4,
    )


def _discover_exact_local_inventory(locator: str, *, root_identity, config_identity,
                                    source_bytes, capacity="decoder"):
    """Discover direct regular inventory; return only after custody retires.

    Caller supplies earlier six-field root and twelve-field config observations,
    and a checked source budget. This seam does not acquire/parse config, admit
    a checkpoint, hash payloads, or invoke the dormant lock consumer.
    Identity checks remain observational, not an atomic filesystem snapshot.
    """
    _quote_exact_local_inventory(locator, source_bytes=source_bytes, capacity=capacity)
    if (not _identity_shape(root_identity, 6) or not stat.S_ISDIR(root_identity[2])
            or not _identity_shape(config_identity, 12)
            or not stat.S_ISREG(config_identity[2])
            or config_identity[:6] != config_identity[6:] or config_identity[9] < 0):
        raise DelegatedSourceError("invalid exact-local inventory discovery binding")
    if os.scandir not in os.supports_fd:
        raise DelegatedSourceError("descriptor-relative checkpoint inventory unavailable")
    with _directory_custody(locator) as pinned:
        root_fd, observed_root = pinned.root
        if observed_root != root_identity:
            raise DelegatedSourceError("exact-local root differs from config observation")

        def check_root():
            if _stat_identity(os.fstat(root_fd)) != root_identity:
                raise DelegatedSourceError("exact-local inventory root changed")

        classified = set()

        def identity_for(name):
            if not _leaf_name(name):
                raise DelegatedSourceError("invalid exact-local inventory leaf name")
            if name in classified:
                raise DelegatedSourceError("duplicate exact-local inventory leaf name")
            classified.add(name)
            entry = _stat_identity(os.stat(name, dir_fd=root_fd, follow_symlinks=False))
            if not stat.S_ISREG(entry[2]) or entry[3] < 0:
                raise DelegatedSourceError("exact-local inventory requires direct regular leaves")
            identity = entry + entry
            if name == "config.json" and identity != config_identity:
                raise DelegatedSourceError("exact-local config differs from earlier observation")
            return identity

        check_root()
        with os.scandir(root_fd) as entries:
            result = _bounded_inventory((entry.name for entry in entries),
                                        source_bytes, capacity, identity_for)
        check_root()
        pinned.recheck_directories()
    return result


def _leaf_name(name):
    if (type(name) is not str or not 0 < len(name) <= 255 or name in (".", "..")
            or any(char in name for char in ("/", "\\", "\0"))):
        return False
    try:
        return len(name.encode("utf-8")) <= 255
    except UnicodeError:
        return False


def _check_revision(revision):
    if revision is None:
        return
    if len(revision) <= _MAX_REVISION_BYTES:
        try:
            if len(revision.encode("utf-8")) <= _MAX_REVISION_BYTES:
                return
        except UnicodeError:
            pass
    raise DelegatedSourceError("exact-local revision must be strict UTF-8 within 256 bytes")


def _lock_exact_local(model: Model, *, root_identity, inventory, source_bytes,
                      capacity="decoder"):
    """Return shared checkpoint/lock identity only after custody-owned FDs retire."""
    if type(model) is not Model or model.kind not in {"huggingface", "safetensors"}:
        raise DelegatedSourceError("exact-local lock requires an HF/Safetensors Model")
    locator = model.source
    _validate_locator(locator)
    _check_revision(model.revision)
    if (not _identity_shape(root_identity, 6) or not stat.S_ISDIR(root_identity[2])
            or type(capacity) is not str or capacity not in ("capsule", "decoder")
            or type(source_bytes) is not int
            or not 0 < source_bytes <= (_DECODER_SOURCE_BYTES if capacity == "decoder"
                                        else _MAX_SOURCE_BYTES)
            or type(inventory) is not tuple or len(inventory) > _MAX_FILES):
        raise DelegatedSourceError("invalid exact-local lock binding")
    admitted = {}
    for row in inventory:
        if type(row) is not tuple or len(row) != 2:
            raise DelegatedSourceError("invalid exact-local inventory row")
        name, identity = row
        if (not _leaf_name(name) or name in admitted or not _identity_shape(identity, 12)
                or not stat.S_ISREG(identity[2]) or identity[:6] != identity[6:]
                or identity[9] < 0):
            raise DelegatedSourceError("invalid exact-local inventory row")
        admitted[name] = identity
    if os.scandir not in os.supports_fd:
        raise DelegatedSourceError("descriptor-relative checkpoint inventory unavailable")
    with _directory_custody(locator) as pinned:
        backend = _LocalLock(locator, pinned, root_identity, admitted)
        backend.check_inventory(source_bytes, capacity)
        result = model_loader._source_lock(locator, model, _local_backend=backend)
        backend.check_inventory(source_bytes, capacity)
        pinned.recheck_directories()
    return result


class _LocalLock:
    def __init__(self, locator, pinned, expected_root, admitted):
        self._locator = locator
        if pinned.root[1] != expected_root:
            raise DelegatedSourceError("exact-local root differs from admission")
        self._pinned = pinned
        self._root_identity = expected_root
        self._admitted = admitted

    @property
    def names(self):
        return self._admitted

    def _check_root(self):
        fd, _ = self._pinned.root
        if _stat_identity(os.fstat(fd)) != self._root_identity:
            raise DelegatedSourceError("exact-local pinned root changed")

    @staticmethod
    def _entry(root_fd, name):
        return _stat_identity(os.stat(name, dir_fd=root_fd, follow_symlinks=False))

    def check_inventory(self, source_bytes, capacity):
        self._check_root()
        root_fd, _ = self._pinned.root

        def identity_for(name):
            entry = self._entry(root_fd, name)
            # Direct regular files have identical entry and target identities.
            identity = entry + entry
            if self._admitted.get(name) != identity:
                raise DelegatedSourceError("exact-local inventory differs from admission")
            return identity

        with os.scandir(root_fd) as entries:
            current = _bounded_inventory((entry.name for entry in entries),
                                         source_bytes, capacity, identity_for)
        if len(current) != len(self._admitted) or dict(current) != self._admitted:
            raise DelegatedSourceError("exact-local inventory differs from admission")
        self._check_root()

    @contextmanager
    def _leaf(self, name):
        expected = self._admitted[name]
        with _directory_custody(self._locator) as leaf:
            root_fd, root_identity = leaf.root
            self._check_root()
            if root_identity != self._root_identity:
                raise DelegatedSourceError("exact-local leaf root differs from pinned root")
            if self._entry(root_fd, name) != expected[:6]:
                raise DelegatedSourceError("exact-local entry changed before open")
            size = expected[9]
            fd, target = leaf.open_leaf(name, max_size=size, allow_hf_link=False)
            if target != expected[6:] or self._entry(root_fd, name) != expected[:6]:
                raise DelegatedSourceError("exact-local leaf changed before reading")
            self._check_root()
            yield fd, size
            if leaf.recheck_leaf() != expected:
                raise DelegatedSourceError("exact-local leaf changed while reading")
            leaf.recheck_directories()

    def resolver_metadata(self):
        if _RESOLVER not in self._admitted:
            return {}
        policy = SourceReadPolicy(metadata_bytes=_MAX_HEADER_BYTES, bounded_json=True)
        with self._leaf(_RESOLVER) as (fd, size):
            try:
                policy._require_bounded_backend()
            except SourceReadError as exc:
                raise model_loader.ModelLoadError(
                    "exact-local resolver metadata requires the bounded JSON backend"
                ) from exc
            raw = _read_exact(fd, size, 0)
            try:
                _check_eof(fd, size)
                try:
                    value = policy.parse_json(raw)
                except SourceReadError as exc:
                    raise model_loader.ModelLoadError("invalid .pllm-model.json") from exc
                return model_loader._validate_resolver_metadata(value, read_policy=policy)
            finally:
                raw = None

    def observe(self, name, _relative):
        digest = hashlib.sha256()
        with self._leaf(name) as (fd, size):
            for offset in range(0, size, _CHUNK_BYTES):
                digest.update(_read_exact(fd, min(size - offset, _CHUNK_BYTES), offset))
            _check_eof(fd, size)
        return size, digest.hexdigest()


def _read_exact(fd, count, offset):
    block = os.pread(fd, count, offset)
    if type(block) is not bytes or len(block) != count:
        raise DelegatedSourceError("short exact-local checkpoint read")
    return block


def _check_eof(fd, size):
    if os.pread(fd, 1, size) != b"":
        raise DelegatedSourceError("exact-local checkpoint exceeds observed EOF")
