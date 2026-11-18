"""Bounded, private temporary storage for authenticated public binary fields.

These files hold complete public objects, never private token-selected downloads.
Native-backed weight payloads share their immutable snapshot with paged kernels.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
import threading
import math
import sys
from pathlib import Path

import numpy as np

CHUNK_BYTES = 1 << 20
MAX_TOKENIZER_BYTES = 64 << 20


def _disk_admit(directory, expected_identity, required, *, error_type=ValueError,
                disk_reserve=64 * CHUNK_BYTES):
    """Observed destination/device/free check, NOT concurrent disk reservation."""
    sample = directory.stat()
    if directory.resolve() != directory or (sample.st_dev, sample.st_ino) != expected_identity:
        raise error_type("snapshot destination changed")
    if required + disk_reserve > shutil.disk_usage(directory).free:
        raise error_type("insufficient disk for authenticated checkpoint snapshots")


def _authenticated_copy(root, name, row, *, policy, directory, directory_identity,
                        remaining, error_type=ValueError, disk_reserve=64 * CHUNK_BYTES,
                        private_name=None, unbuffered=False, payload=None):
    """Exhaust/authenticate one stream; named success transfers deletion authority.

    Failure of a POST-copy destination check closes descriptors only: a verified
    named file already belongs to the external root owner, including on failure.
    """
    if private_name is not None:
        if type(payload) is not FilePayload or payload._source_state != "inert":
            raise error_type("named source copy requires an already-published inert payload")
        # No bounded root/destination producer is established. In particular,
        # _disk_admit's unrestricted resolve is not a strict qualification.
        raise error_type("strict source root/destination binding unavailable")
    _disk_admit(directory, directory_identity, remaining,
                error_type=error_type, disk_reserve=disk_reserve)
    chunks = (policy.chunks(root / name, _unbuffered=True) if unbuffered
              else policy.chunks(root / name))
    snapshot = FilePayload(chunks, size=row["size"],
                           digest=row["sha256"], temp_directory=directory,
                           private_name=private_name, _unbuffered=unbuffered)
    try:
        if Path(snapshot.path).parent.resolve() != directory:
            raise error_type("snapshot escaped admitted destination")
        _disk_admit(directory, directory_identity, 0,
                    error_type=error_type, disk_reserve=disk_reserve)
        return snapshot
    except BaseException:
        snapshot.close()
        raise


def _private_basename(name):
    if (type(name) is not str or not name or name in {".", ".."}
            or "/" in name or "\\" in name or "\0" in name or Path(name).is_absolute()
            or Path(name).name != name):
        raise ValueError("private payload name must be a single logical basename")
    return name


def f32_array_nbytes(shape):
    """Check public geometry before NumPy construction; not a memory budget."""
    if (type(shape) not in (list, tuple) or not shape
            or any(type(width) is not int or width <= 0 for width in shape)):
        raise ValueError("client tensor shape requires positive integer dimensions")
    elements = math.prod(shape)
    if elements > sys.maxsize // 4 or len(shape) > getattr(np, "MAXDIMS", 64):
        raise ValueError("client tensor geometry exceeds NumPy addressable bounds")
    return elements * 4


def immutable_f32_array(data, shape):
    """Borrow exact immutable MessagePack bytes, never a mutable snapshot copy."""
    size = f32_array_nbytes(shape)
    if type(data) is not bytes or len(data) != size:
        raise ValueError("client tensor requires exact immutable bytes and byte length")
    return np.frombuffer(data, dtype="<f4").reshape(tuple(shape))


def immutable_f32_backing(array):
    """Reject readonly views of mutable owners, including buffer wrappers."""
    if (type(array) is not np.ndarray or array.dtype != np.dtype("<f4")
            or not array.flags.c_contiguous or array.flags.writeable):
        raise ValueError("client tensor requires contiguous immutable float32 storage")
    f32_array_nbytes(array.shape)
    owner = array
    while type(owner) is np.ndarray:
        if owner.flags.writeable:
            raise ValueError("client tensor has a mutable ndarray owner")
        owner = owner.base
    if type(owner) is not bytes:
        raise ValueError("client tensor backing must be exact immutable bytes")
    return owner


def immutable_f32_retained_bytes(arrays):
    """Price complete retained bytes owners once, even for alias/slice views."""
    owners = {id(root): root for root in map(immutable_f32_backing, arrays)}
    return sum(len(root) for root in owners.values())


def f32_chunks(array):
    """Zero-copy contiguous chunks; finite masks need at most CHUNK_BYTES/4."""
    flat = array.reshape(-1)
    for start in range(0, flat.size, CHUNK_BYTES // 4):
        yield flat[start:start + CHUNK_BYTES // 4]


def binary_digest(value):
    """Hash actual binary contents, including owned file snapshots."""
    digest = hashlib.sha256()
    if type(value) is FilePayload:
        for chunk in value.chunks():
            digest.update(chunk)
    else:
        view = memoryview(value)
        digest.update(view if view.c_contiguous else bytes(view))
    return digest.hexdigest()


class FilePayload:
    """Verified owned file; no complete in-memory byte representation."""

    __slots__ = ("_file", "_snapshot", "_size", "_digest", "_lock", "_named_path", "_named_fd",
                 "_source_state", "_source_primary", "_source_close_error",
                 "_source_created", "_source_transferred", "_source_unlink_state",
                 "_source_unlink_error")

    def __init__(self, chunks, *, size: int, digest: str, native: bool = False,
                 temp_directory: str | Path | None = None, private_name: str | None = None,
                 _unbuffered=False):
        if (type(size) is not int or not 0 < size <= 4 << 30
                or type(digest) is not str or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or type(native) is not bool):
            raise ValueError("file payload has invalid size or digest")
        if private_name is not None:
            _private_basename(private_name)
            raise ValueError("named source payload requires published inert owner and two-phase initialization")
        self._file = self._snapshot = None
        self._source_state = None
        self._named_path = None
        self._named_fd = None
        self._lock = threading.Lock()
        self._size, self._digest = size, digest
        if native:
            from ._native_support import extension

            backend = extension()
            if backend is None:
                raise RuntimeError("native public snapshots require the Rust extension")
            writer = backend.PublicFileWriter(size, digest)
            try:
                for chunk in chunks:
                    if not 0 < len(chunk) <= CHUNK_BYTES:
                        raise ValueError("file payload chunk exceeds its bounds")
                    writer.write(bytes(chunk))
                self._snapshot = writer.finish()
            finally:
                writer.close()
            return
        actual, count = hashlib.sha256(), 0
        try:
            self._file = tempfile.NamedTemporaryFile(prefix="pllm-public-object-", mode="w+b",
                                                     dir=temp_directory,
                                                     buffering=0 if _unbuffered else -1)
            for chunk in chunks:
                if not 0 < len(chunk) <= CHUNK_BYTES or count + len(chunk) > size:
                    raise ValueError("file payload chunk exceeds its bounds")
                if _unbuffered:
                    view = memoryview(chunk)
                    while view:
                        written = self._file.write(view)
                        if written is None or written <= 0:
                            raise ValueError("file payload write made no progress")
                        view = view[written:]
                else:
                    self._file.write(chunk)
                actual.update(chunk)
                count += len(chunk)
            if count != size or actual.hexdigest() != digest:
                raise ValueError("file payload digest or size mismatch")
            self._file.flush()
        except BaseException:
            if self._file is not None:
                self._file.close()
            raise

    def __len__(self):
        return self._size

    @classmethod
    def _inert_source(cls):
        """Caller publishes this owner in its funded table BEFORE initialization.

        No descriptor, pathname, or deletion authority is acquired here. This
        local primitive does not qualify roots, parsers, or entry funding.
        """
        self = object.__new__(cls)
        self._file = self._snapshot = self._named_path = self._named_fd = None
        self._size, self._digest = 0, None
        self._source_state = "inert"
        self._source_primary = self._source_close_error = self._source_unlink_error = None
        self._source_created = self._source_transferred = False
        self._source_unlink_state = "inert"
        self._lock = threading.Lock()
        return self

    def _source_parameters(self, path, size, digest):
        from .source_io import _source_absolute_text
        if self._source_state != "inert":
            raise ValueError("source payload slot is occupied or unresolved")
        if (type(size) is not int or not 0 < size <= 4 << 30
                or type(digest) is not str or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or type(path) is not type(Path()) or not path.is_absolute()):
            raise ValueError("invalid source payload parameters")
        if sum(len(part) + 1 for part in path.parts) > 16 * CHUNK_BYTES:
            raise ValueError("source payload path exceeds metadata envelope")
        _source_absolute_text(str(path), 16 * CHUNK_BYTES)
        self._named_path, self._size, self._digest = path, size, digest

    def _initialize_named_source(self, chunks, *, path, size, digest):
        """Raw-FD local primitive, not entry funding or root qualification.

        Authentication transfers deletion authority to the external root. On
        failure the published payload keeps the primary and both cleanup records.
        """
        if self._source_state != "inert":
            raise ValueError("source payload slot is occupied or unresolved")
        try:
            self._source_parameters(path, size, digest)
            self._named_fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            self._source_created = True
            self._source_unlink_state = "open"
            self._source_state = "open"
            actual, count = hashlib.sha256(), 0
            for chunk in chunks:
                if not 0 < len(chunk) <= CHUNK_BYTES or count + len(chunk) > size:
                    raise ValueError("file payload chunk exceeds its bounds")
                self._source_write(chunk)
                actual.update(chunk)
                count += len(chunk)
            if (count != size or actual.hexdigest() != digest
                    or os.fstat(self._named_fd).st_size != size):
                raise ValueError("file payload digest or size mismatch")
            self._source_transferred = True
        except BaseException as exc:
            self._source_primary = exc
            self._source_cleanup_failure()
            raise
        return self

    def _source_write(self, chunk):
        view = memoryview(chunk)
        while view:
            written = os.write(self._named_fd, view)
            if type(written) is not int or not 0 < written <= len(view):
                raise ValueError("file payload write made no progress")
            view = view[written:]

    def _initialize_readonly_source(self, path, *, size, digest):
        if self._source_state != "inert":
            raise ValueError("source payload slot is occupied or unresolved")
        try:
            self._source_parameters(path, size, digest)
            if path.is_symlink():
                raise ValueError("owned source asset must not be a symlink")
            self._named_fd = os.open(path, os.O_RDONLY)
            self._source_state = "open"
            before = os.fstat(self._named_fd)
            if not stat.S_ISREG(before.st_mode) or before.st_size != size:
                raise ValueError("readonly source asset size/type mismatch")
            if binary_digest(self) != digest:
                raise ValueError("readonly source asset digest mismatch")
            after, current = os.fstat(self._named_fd), path.stat()
            if (self._source_identity(before) != self._source_identity(after)
                    or self._source_identity(before) != self._source_identity(current)):
                raise ValueError("readonly source asset changed during authentication")
        except BaseException as exc:
            self._source_primary = exc
            self._source_cleanup_failure()
            raise
        return self

    @staticmethod
    def _source_identity(sample):
        return (sample.st_dev, sample.st_ino, sample.st_size, sample.st_mtime_ns,
                sample.st_ctime_ns, sample.st_mode)

    def _source_cleanup_failure(self):
        try:
            self.close()
        except BaseException:
            # close records cleanup separately. Never replace the operation S.
            pass

    def _source_read(self, offset, size):
        if self._source_state != "open":
            raise ValueError("source payload is not open")
        return os.pread(self._named_fd, size, offset)

    def _source_close(self):
        with self._lock:
            if self._source_state == "retired_ack":
                return
            if self._source_state in ("close_active", "close_unknown"):
                # Fresh refusal: do not replay an ambiguous close on a recycled
                # descriptor, re-raise its stored exception, or retain this call.
                raise ValueError("source payload cleanup unresolved; close not retried")
            self._source_state = "close_active"
            failure = None
            if self._named_fd is not None:
                try:
                    os.close(self._named_fd)
                except BaseException as exc:
                    self._source_close_error = failure = exc
                else:
                    # Only successful raw close return acknowledges retirement.
                    self._named_fd = None
            if self._source_created and not self._source_transferred:
                if self._source_unlink_state != "retired_ack":
                    self._source_unlink_state = "close_active"
                    try:
                        os.unlink(self._named_path)
                    except BaseException as exc:
                        self._source_unlink_error = exc
                        self._source_unlink_state = "close_unknown"
                        if failure is None:
                            failure = exc
                    else:
                        self._source_unlink_state = "retired_ack"
            self._source_state = "close_unknown" if failure is not None else "retired_ack"
            if failure is not None:
                raise failure

    @classmethod
    def _attach_readonly(cls, path, *, size, digest, payload=None):
        """Authenticate the retained descriptor; never acquire deletion rights.

        Caller owns a trusted private immutable root, not an OS sealing proof.
        No source/cache fallback and no mutable writer attachment are supplied.
        """
        if type(payload) is not cls or payload._source_state != "inert":
            raise ValueError("readonly source attachment requires already-published inert payload")
        # This former convenience entry cannot qualify an attachment root by
        # constructing/resolving a Path. Low-level initialization stays separate.
        raise ValueError("strict source attachment root binding unavailable")

    def __bytes__(self):
        # Explicit compatibility boundary for ordinary tokenizer libraries.
        # Indexed tokenization and binding only need a streaming digest.
        return b"".join(self.chunks())

    @property
    def digest(self):
        return self._digest

    @property
    def path(self):
        if self._named_path is not None:
            return self._named_path
        if self._file is None:
            raise ValueError("native public snapshot has no mutable filesystem path")
        return self._file.name

    def chunks(self):
        with self._lock:
            if self._source_state is not None:
                count = 0
                while count < self._size:
                    block = self._source_read(count, min(CHUNK_BYTES, self._size - count))
                    if not block:
                        raise ValueError("private file payload was truncated")
                    count += len(block)
                    yield block
                if self._source_read(count, 1):
                    raise ValueError("private file payload has trailing bytes")
                return
            if self._snapshot is not None:
                for offset in range(0, self._size, CHUNK_BYTES):
                    yield self._snapshot.read(offset, min(CHUNK_BYTES, self._size - offset))
                return
            self._file.seek(0)
            count = 0
            while count < self._size:
                block = self._file.read(min(CHUNK_BYTES, self._size - count))
                if not block:
                    raise ValueError("private file payload was truncated")
                count += len(block)
                yield block
            if self._file.read(1):
                raise ValueError("private file payload has trailing bytes")

    def read_at(self, offset: int, size: int) -> bytes:
        """Read the owned descriptor/snapshot, never reopen a mutable pathname."""
        if (type(offset) is not int or type(size) is not int
                or not 0 <= offset <= self._size or not 0 <= size <= self._size - offset):
            raise ValueError("private file read exceeds snapshot bounds")
        with self._lock:
            if self._source_state is not None:
                data = self._source_read(offset, size)
            elif self._snapshot is not None:
                data = self._snapshot.read(offset, size)
            else:
                self._file.seek(offset)
                data = self._file.read(size)
            if len(data) != size:
                raise ValueError("private file payload was truncated")
            return data

    def close(self):
        if self._source_state is not None:
            return self._source_close()
        with self._lock:
            snapshot, stream = self._snapshot, self._file
            descriptor, self._named_fd = self._named_fd, None
        # Native callbacks, file cleanup and final reference drops outside lock.
        try:
            if snapshot is not None:
                snapshot.close()
            if stream is not None:
                stream.close()
        finally:
            if descriptor is not None:
                os.close(descriptor)
