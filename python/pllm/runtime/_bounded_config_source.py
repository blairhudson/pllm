"""Dormant bounded POSIX config acquisition and private directory custody.

Callers must provision the work/descriptor/payload owners before calling. There
is no installed call site. Validation does no I/O and accepts only exact strings,
not path-like objects, expansion, normalization, or HF model aliases.

Accepted locator: at most 4096 UTF-8 bytes and 64 components. The initial
4096-character check permits up to 16384 transient UTF-8 encoding bytes before
the byte check rejects it; this is not a 4096-byte allocation ceiling.

For n directory components, successful plain/HF acquisitions respectively call:
open/close n+2/n+3 each, stat 2n+6/2n+8, fstat 2n+5/2n+7, readlink 0/2,
pread 2/2. Thus global maxima are 67 simultaneously live fds, 68 preallocated fd
slots, 136 stat, 135 fstat, 2 readlink and 2 pread calls. The latter request at
most 16385 bytes total. Failures may stop earlier; cleanup attempts each owned
fd once. There is one forward plus one checking directory pass.

READLINK BUILD PRECONDITION: CPython 3.11--3.13, standard Darwin/Linux POSIX
posixmodule.c os_readlink_impl using a fixed char buffer[MAXPATHLEN], with the
exact deployed build verified to have MAXPATHLEN <= 4096 and no growing-buffer
replacement. 4096 is a conservative raw readlink buffer allowance on those
standard builds, NOT the accepted HF link length (52 or 76 ASCII bytes).
Decoded observed strings can have up to 4096 characters (conservatively 16384
Unicode data bytes, excluding object overhead). The implementation/platform
guard below does NOT establish MAXPATHLEN or approve a build. Any future funded
quote requires its owner to know and approve the exact runtime build first.
Neither a prior lstat size nor a post-read length check limits preallocation
after a link replacement. Other builds/interpreters are outside this contract.

No Python retry, reopen, or short-read completion loop exists. CPython/kernel
EINTR retries, filesystem latency/work, mounts, RSS, asynchronous exceptions and
hostile in-place writers are not bounded or authenticated by this primitive.
Metadata equality is observational, not an atomic namespace snapshot or a digest
proof. Trusted callers must not inject asynchronous exceptions or replace os.
Full six-field ancestor identities intentionally refuse even unrelated directory
entry mutations observed during acquisition. The returned entry+target identity
matches the checked checkpoint path; tokenizer_admission's projection omits mode, and its
root check uses only (dev, ino). Neither projection replaces these stricter
checks, nor does this acquisition replace either module's admission semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import stat
import sys

from .source_io import _stat_identity as _identity

_MAX_BYTES = 16 << 10
_MAX_PATH_BYTES = 4096
_MAX_COMPONENTS = 64
_HEX = frozenset("0123456789abcdef")


class _ConfigSourceError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class _ConfigLocator:
    components: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ConfigBytes:
    raw: bytes
    # Same entry + target six-field identity as the checked checkpoint path.
    identity: tuple[int, ...]
    root_identity: tuple[int, ...]


def _validate_locator(root: str) -> _ConfigLocator:
    """Pure byte/component bounded validation, before any filesystem access."""
    if (type(root) is not str or not 1 < len(root) <= _MAX_PATH_BYTES
            or not root.startswith("/") or "\0" in root or "\\" in root):
        raise _ConfigSourceError("expected bounded absolute directory locator")
    try:
        encoded = root.encode("utf-8", "strict")
    except UnicodeError:
        raise _ConfigSourceError("locator must be strict UTF-8") from None
    if len(encoded) > _MAX_PATH_BYTES:
        raise _ConfigSourceError("locator exceeds byte limit")
    parts = tuple(root[1:].split("/"))
    if (len(parts) > _MAX_COMPONENTS
            or any(p in ("", ".", "..") or len(p.encode("utf-8")) > 255 for p in parts)):
        raise _ConfigSourceError("invalid locator components")
    return _ConfigLocator(parts)


def _hex_name(value: str) -> bool:
    return len(value) in (40, 64) and all(c in _HEX for c in value)


def _require_descriptor_access() -> None:
    if (sys.implementation.name != "cpython" or not (3, 11) <= sys.version_info[:2] < (3, 14)
            or os.name != "posix" or sys.platform not in ("linux", "darwin")
            or not all(hasattr(os, key) for key in
                       ("O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC", "O_NONBLOCK", "pread"))
            or not {os.open, os.stat, os.readlink} <= os.supports_dir_fd
            or os.stat not in os.supports_follow_symlinks):
        raise _ConfigSourceError("unsupported descriptor-relative config access")


@dataclass(frozen=True, slots=True)
class _OpenedLeaf:
    """Internal recheck record, never returned to a borrower."""

    name: str
    fd: int
    entry: tuple[int, ...]
    target_parent: int
    target_name: str
    target: tuple[int, ...]
    link: str | None


class _DirectoryCustody:
    """Single-scope directory walk and at most one leaf open attempt.

    Use through _directory_custody only. Borrowed fd numbers are usable only
    inside that scope; do not close, duplicate, transfer, or retain them.
    Before accepting work done through a borrow, recheck the leaf (if opened)
    and then the directories, and wait for confirmed retirement on scope exit.
    No enumeration, payload work, or allowance for either is supplied here.
    """

    __slots__ = ("_parts", "_fds", "_directories", "_used", "_directory_count",
                 "_flags", "_root", "_leaf", "_entered", "_leaf_attempted",
                 "_directories_checked")

    def __init__(self, locator: _ConfigLocator):
        self._parts = locator.components
        # Allocate custody slots before opening anything. Assignment cannot grow them.
        self._fds = [None] * (len(self._parts) + 4)
        self._directories = [None] * (len(self._parts) + 2)
        self._used = self._directory_count = 0
        self._flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
        self._root = None
        self._leaf = None
        self._entered = self._leaf_attempted = self._directories_checked = False

    def __reduce__(self):
        raise TypeError("directory custody cannot be copied or serialized")

    def __reduce_ex__(self, protocol):
        # Standard copy, deepcopy and pickle fall back to this reduction hook.
        return self.__reduce__()

    def __enter__(self) -> _DirectoryCustody:
        if self._entered:
            raise _ConfigSourceError("directory custody cannot be reused")
        self._entered = True
        try:
            self._walk_root()
        except BaseException:
            self._retire()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._retire()

    def _walk_root(self) -> None:
        before = _identity(os.stat("/", follow_symlinks=False))
        self._fds[0] = os.open("/", self._flags | os.O_DIRECTORY)
        self._used = 1
        if _identity(os.fstat(self._fds[0])) != before:
            raise _ConfigSourceError("changed filesystem root")
        self._directories[0] = (None, "/", self._fds[0], before)
        self._directory_count = 1
        for name in self._parts:
            parent = self._fds[self._used - 1]
            before = _identity(os.stat(name, dir_fd=parent, follow_symlinks=False))
            if not stat.S_ISDIR(before[2]):
                raise _ConfigSourceError("non-directory or symlink ancestor")
            self._fds[self._used] = os.open(
                name, self._flags | os.O_DIRECTORY, dir_fd=parent)
            child = self._fds[self._used]
            self._used += 1
            if _identity(os.fstat(child)) != before:
                raise _ConfigSourceError("changed directory")
            self._directories[self._directory_count] = (parent, name, child, before)
            self._directory_count += 1
        root_fd = self._fds[self._used - 1]
        self._root = root_fd, _identity(os.fstat(root_fd))

    @property
    def root(self) -> tuple[int, tuple[int, ...]]:
        """Borrow the root fd and its observed six-field identity."""
        if self._root is None:
            raise _ConfigSourceError("directory custody is not active")
        return self._root

    def open_leaf(self, name: str, *, max_size: int,
                  allow_hf_link: bool = True) -> tuple[int, tuple[int, ...]]:
        """Borrow a verified leaf fd and target identity, without reading.

        Accept a direct regular entry, or the existing same-repo HF blob link
        shape when permitted. The caller bounds the leaf size and read work.
        """
        root_fd, _ = self.root
        if self._leaf_attempted or self._directories_checked:
            raise _ConfigSourceError("leaf custody already attempted or checked")
        if (type(name) is not str or not 0 < len(name) <= 255
                or name in (".", "..") or any(c in name for c in ("/", "\\", "\0"))):
            raise _ConfigSourceError("expected one bounded leaf name")
        try:
            encoded = name.encode("utf-8", "strict")
        except UnicodeError:
            raise _ConfigSourceError("leaf name must be strict UTF-8") from None
        if len(encoded) > 255:
            raise _ConfigSourceError("leaf name exceeds byte limit")
        if type(max_size) is not int or max_size < 0:
            raise _ConfigSourceError("expected nonnegative leaf size bound")
        self._leaf_attempted = True
        entry = _identity(os.stat(name, dir_fd=root_fd, follow_symlinks=False))
        target_parent, target_name = root_fd, name
        subject = "config" if name == "config.json" else "leaf"
        parts = self._parts
        link = None
        try:
            if stat.S_ISLNK(entry[2]):
                if not allow_hf_link:
                    raise _ConfigSourceError(f"{subject} is not a direct regular entry")
                if (len(parts) < 3 or parts[-2] != "snapshots"
                        or not _hex_name(parts[-1])):
                    raise _ConfigSourceError(f"{subject} symlink requires strict HF snapshot")
                # Shape check only, NOT a preallocation ceiling for readlink:
                # a replacement may be observed by the following call.
                if entry[3] not in (len("../../blobs/") + 40, len("../../blobs/") + 64):
                    raise _ConfigSourceError(f"invalid HF {subject} link size")
                link = os.readlink(name, dir_fd=root_fd)
                # Reject observed length before allocating any suffix. Raw buffer
                # provision instead depends on the exact-build precondition above.
                if (type(link) is not str or len(link) not in (52, 76)
                        or len(link) != entry[3] or not link.startswith("../../blobs/")
                        or not _hex_name(link[12:])):
                    raise _ConfigSourceError(f"invalid HF {subject} link")
                repo_fd = self._fds[len(parts) - 2]
                before = _identity(os.stat("blobs", dir_fd=repo_fd, follow_symlinks=False))
                if not stat.S_ISDIR(before[2]):
                    raise _ConfigSourceError("non-directory or symlink blobs")
                self._fds[self._used] = os.open(
                    "blobs", self._flags | os.O_DIRECTORY, dir_fd=repo_fd)
                target_parent = self._fds[self._used]
                self._used += 1
                if _identity(os.fstat(target_parent)) != before:
                    raise _ConfigSourceError("changed blobs directory")
                self._directories[self._directory_count] = (
                    repo_fd, "blobs", target_parent, before)
                self._directory_count += 1
                target_name = link[12:]
            elif not stat.S_ISREG(entry[2]):
                raise _ConfigSourceError(f"{subject} is not regular")
            target = _identity(os.stat(target_name, dir_fd=target_parent, follow_symlinks=False))
            if not stat.S_ISREG(target[2]) or not 0 <= target[3] <= max_size:
                raise _ConfigSourceError(f"nonregular or oversize {subject} target")
            if link is None and target != entry:
                raise _ConfigSourceError(f"changed {subject} entry")
            self._fds[self._used] = os.open(target_name, self._flags, dir_fd=target_parent)
            file_fd = self._fds[self._used]
            self._used += 1
            if _identity(os.fstat(file_fd)) != target:
                raise _ConfigSourceError(f"changed opened {subject}")
            self._leaf = _OpenedLeaf(name, file_fd, entry, target_parent, target_name, target, link)
            return file_fd, target
        finally:
            link = None

    def recheck_leaf(self) -> tuple[int, ...]:
        """Recheck the opened leaf once, returning entry + target identity."""
        root_fd, _ = self.root
        leaf, self._leaf = self._leaf, None
        if leaf is None or self._directories_checked:
            raise _ConfigSourceError("leaf custody is not available for recheck")
        subject = "config" if leaf.name == "config.json" else "leaf"
        observed = None
        try:
            if (_identity(os.fstat(leaf.fd)) != leaf.target
                    or _identity(os.stat(leaf.target_name, dir_fd=leaf.target_parent,
                                         follow_symlinks=False)) != leaf.target
                    or _identity(os.stat(leaf.name, dir_fd=root_fd,
                                         follow_symlinks=False)) != leaf.entry):
                raise _ConfigSourceError(f"changed {subject} identity")
            if leaf.link is not None:
                observed = os.readlink(leaf.name, dir_fd=root_fd)
                if (type(observed) is not str or len(observed) != len(leaf.link)
                        or observed != leaf.link):
                    raise _ConfigSourceError(f"changed {subject} link")
            return leaf.entry + leaf.target
        finally:
            leaf = observed = None

    def recheck_directories(self) -> None:
        """Recheck the root walk and any opened blobs directory once."""
        if self._root is None or self._directories_checked or self._leaf is not None:
            raise _ConfigSourceError("directory custody is not available for recheck")
        self._directories_checked = True
        for index in range(self._directory_count):
            parent, name, fd, before = self._directories[index]
            if (_identity(os.fstat(fd)) != before
                    or _identity(os.stat(name, dir_fd=parent, follow_symlinks=False)) != before):
                raise _ConfigSourceError("changed directory identity")

    def _retire(self) -> None:
        self._root = self._leaf = None
        self._directories = None
        close_error = None
        for index in range(self._used - 1, -1, -1):
            fd, self._fds[index] = self._fds[index], None
            try:
                os.close(fd)
            except BaseException as exc:
                if close_error is None:
                    close_error = exc
        self._used = 0
        if close_error is not None:
            raise _ConfigSourceError("descriptor retirement unconfirmed; do not retry") from close_error


def _directory_custody(root: str) -> _DirectoryCustody:
    """Keep the root and optional leaf pinned until reverse-order retirement.

    Leave the scope on any operation failure. Retirement attempts every owned
    fd once. A close failure overrides body failure/cancellation and chains the
    first close error; otherwise the original body exception propagates.
    """
    locator = _validate_locator(root)
    _require_descriptor_access()
    return _DirectoryCustody(locator)


def _acquire_config(root: str) -> _ConfigBytes:
    """Return closed bytes/identities, never descriptors or a deferred reader.

    A short payload read fails immediately (even if recoverable); a second,
    one-byte EOF probe must be empty. Empty regular files are preserved for the
    existing parser to reject. A close failure prevents success.
    """
    with _directory_custody(root) as owner:
        raw = None
        try:
            _, root_identity = owner.root
            file_fd, target = owner.open_leaf("config.json", max_size=_MAX_BYTES)
            raw = os.pread(file_fd, target[3], 0)
            if type(raw) is not bytes or len(raw) != target[3]:
                raise _ConfigSourceError("short config read")
            if os.pread(file_fd, 1, target[3]) != b"":
                raise _ConfigSourceError("config exceeds observed EOF")
            identity = owner.recheck_leaf()
            owner.recheck_directories()
            return _ConfigBytes(raw, identity, root_identity)
        finally:
            raw = None
