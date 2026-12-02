"""Generated local files only; no checkpoint, native admission, or funding."""

import copy
import errno
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pllm.runtime import _bounded_config_source as source

pytestmark = pytest.mark.skipif(
    sys.platform not in ("linux", "darwin") or sys.implementation.name != "cpython"
    or not (3, 11) <= sys.version_info[:2] < (3, 14),
    reason="standard CPython 3.11--3.13 Darwin/Linux POSIX fixtures",
)
Error = source._ConfigSourceError
RAW = b'{"model_type":"qwen2","hidden_size":8}\n'


@pytest.fixture
def plain(tmp_path):
    # macOS /var can itself be a symlink; fixtures use its genuine absolute path.
    root = tmp_path.resolve() / "model"
    root.mkdir()
    (root / "config.json").write_bytes(RAW)
    return root


def _hf(tmp_path, width=40):
    repo = tmp_path.resolve() / "models--fixture"
    root = repo / "snapshots" / ("a" * width)
    root.mkdir(parents=True)
    blobs = repo / "blobs"
    blobs.mkdir()
    blob = blobs / ("b" * width)
    blob.write_bytes(RAW)
    (root / "config.json").symlink_to("../../blobs/" + blob.name)
    return root, blob


def _identity(info):
    # Independent expected shape, matching the existing admitted entry+target.
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _instrument(monkeypatch, **overrides):
    calls = SimpleNamespace(open=[], close=[], pread=[], stat=[], fstat=[], readlink=[])

    def opened(path, flags, **kwargs):
        fd = overrides.get("open", os.open)(path, flags, **kwargs)
        calls.open.append((fd, path, flags, kwargs))
        return fd

    def closed(fd):
        calls.close.append(fd)
        return overrides.get("close", os.close)(fd)

    def read(fd, count, offset):
        calls.pread.append((count, offset))
        return overrides.get("pread", os.pread)(fd, count, offset)

    def named_stat(name, **kwargs):
        calls.stat.append((name, kwargs))
        return overrides.get("stat", os.stat)(name, **kwargs)

    def fd_stat(fd):
        calls.fstat.append(fd)
        return overrides.get("fstat", os.fstat)(fd)

    def read_link(name, **kwargs):
        calls.readlink.append((name, kwargs))
        return overrides.get("readlink", os.readlink)(name, **kwargs)

    class OS:
        def __getattr__(self, key):
            return getattr(os, key)

    proxy = OS()
    proxy.open, proxy.close, proxy.pread = opened, closed, read
    proxy.stat, proxy.fstat, proxy.readlink = named_stat, fd_stat, read_link
    proxy.supports_dir_fd = {proxy.open, proxy.stat, proxy.readlink}
    proxy.supports_follow_symlinks = {proxy.stat}
    monkeypatch.setattr(source, "os", proxy)
    return calls


def _closed(calls):
    opened = [item[0] for item in calls.open]
    assert calls.close == list(reversed(opened))
    for fd in opened:
        with pytest.raises(OSError) as caught:
            os.fstat(fd)
        assert caught.value.errno == errno.EBADF


@pytest.mark.parametrize("kind", ["plain", "hf40", "hf64"])
def test_real_unproxied_generated_success(tmp_path, plain, kind):
    """Exercise the host's real supports_dir_fd sets and all actual os calls.

    Functional host coverage, not approval of its build for a future work quote.
    """
    root = plain if kind == "plain" else _hf(tmp_path, int(kind[2:]))[0]
    path = root / "config.json"
    assert source.os is os
    result = source._acquire_config(str(root))
    assert result.raw == RAW
    assert result.identity == _identity(path.lstat()) + _identity(path.stat())
    assert result.root_identity == _identity(root.stat())


@pytest.mark.parametrize("kind", ["plain", "hf40", "hf64"])
def test_generated_shapes_return_closed_bytes_and_admission_identity(
        tmp_path, plain, monkeypatch, kind):
    root = plain if kind == "plain" else _hf(tmp_path, int(kind[2:]))[0]
    path = root / "config.json"
    expected = _identity(path.lstat()) + _identity(path.stat())
    root_id = _identity(root.stat())
    calls = _instrument(monkeypatch)
    result = source._acquire_config(str(root))
    assert result == source._ConfigBytes(RAW, expected, root_id)
    assert calls.pread == [(len(RAW), 0), (1, len(RAW))]
    n = len(root.parts) - 1
    assert len(calls.open) == n + (2 if kind == "plain" else 3)
    assert len(calls.stat) == 2 * n + (6 if kind == "plain" else 8)
    assert len(calls.fstat) == 2 * n + (5 if kind == "plain" else 7)
    assert len(calls.readlink) == (0 if kind == "plain" else 2)
    assert calls.open[0][1] == "/"
    for _, name, flags, kwargs in calls.open[1:]:
        assert "/" not in name  # No absolute reopen or symlink-following open.
        assert "dir_fd" in kwargs
        assert flags & os.O_NOFOLLOW and flags & os.O_CLOEXEC and flags & os.O_NONBLOCK
    _closed(calls)


def test_successful_hf_exact_logical_call_maxima(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    depth = 64 - (len(base.parts) - 1) - 3
    assert depth >= 0
    root, _ = _hf(base.joinpath(*["d"] * depth))
    assert len(source._validate_locator(str(root)).components) == 64
    calls = _instrument(monkeypatch)
    assert source._acquire_config(str(root)).raw == RAW
    assert len(calls.open) == 67  # All held until the final cleanup pass.
    assert len(calls.stat) == 136
    assert len(calls.fstat) == 135
    assert len(calls.readlink) == len(calls.pread) == 2
    _closed(calls)


def test_directory_custody_reuses_hf_checks_for_another_leaf(tmp_path, monkeypatch):
    root, blob = _hf(tmp_path)
    leaf = root / "tokenizer.json"
    (root / "config.json").rename(leaf)
    entry, target = _identity(leaf.lstat()), _identity(blob.stat())
    root_identity = _identity(root.stat())
    calls = _instrument(monkeypatch)
    with source._directory_custody(str(root)) as owner:
        root_fd, observed_root = owner.root
        assert observed_root == _identity(os.fstat(root_fd)) == root_identity
        file_fd, observed_target = owner.open_leaf(leaf.name, max_size=len(RAW))
        assert observed_target == _identity(os.fstat(file_fd)) == target
        assert owner.recheck_leaf() == entry + target
        owner.recheck_directories()
    assert calls.pread == []
    assert [name for name, _ in calls.readlink] == [leaf.name, leaf.name]
    _closed(calls)
    with pytest.raises(Error, match="not active"):
        owner.open_leaf(leaf.name, max_size=len(RAW))


def test_active_directory_custody_cannot_be_copied_or_serialized(plain, monkeypatch):
    calls = _instrument(monkeypatch)
    with source._directory_custody(str(plain)) as owner:
        owner.open_leaf("config.json", max_size=len(RAW))
        for operation in (copy.copy, copy.deepcopy, pickle.dumps):
            with pytest.raises(TypeError, match="cannot be copied or serialized"):
                operation(owner)
        with pytest.raises(TypeError, match="cannot be copied or serialized"):
            owner.__reduce__()
        assert calls.close == []
        owner.recheck_leaf()
        owner.recheck_directories()
    _closed(calls)


@pytest.mark.parametrize("raw", [b"", b"not JSON", b"x" * (16 << 10)])
def test_preserves_bytes_without_general_parser(plain, monkeypatch, raw):
    (plain / "config.json").write_bytes(raw)
    calls = _instrument(monkeypatch)
    assert source._acquire_config(str(plain)).raw == raw
    assert calls.pread == [(len(raw), 0), (1, len(raw))]
    _closed(calls)


@pytest.mark.parametrize("bad", [
    None, Path("/model"), b"/model", "", "/", "relative", "~/model", "//model",
    "/model/", "/model//child", "/model/./child", "/model/../child", "/bad\0",
    "/bad\\name", "/\udcff", "/" + "x" * 256, "/" + "é" * 128,
    "/" + "/".join(["x"] * 65),
    "/" + "/".join(["é" * 100] * 21),
])
def test_pure_locator_refusals_before_any_os_access(monkeypatch, bad):
    class NoOS:
        def __getattr__(self, key):
            pytest.fail(f"invalid locator touched os.{key}")

    monkeypatch.setattr(source, "os", NoOS())
    with pytest.raises(Error):
        source._acquire_config(bad)


def test_pure_locator_exact_component_and_byte_edges():
    root = "/" + "/".join(["x" * 255] * 15 + ["x" * 255])
    assert len(root.encode()) == 4096
    assert len(source._validate_locator(root).components) == 16
    assert len(source._validate_locator("/" + "/".join(["x"] * 64)).components) == 64
    with pytest.raises(Error):
        source._validate_locator(root + "x")


@pytest.mark.parametrize("fault", ["ancestor_link", "directory", "fifo", "oversize", "missing"])
def test_plain_refusals_close_every_owned_fd(plain, monkeypatch, fault):
    path = plain / "config.json"
    root = plain
    if fault == "ancestor_link":
        root = plain.parent / "alias"
        root.symlink_to(plain, target_is_directory=True)
    else:
        path.unlink()
        if fault == "directory":
            path.mkdir()
        elif fault == "fifo":
            os.mkfifo(path)
        elif fault == "oversize":
            path.write_bytes(b"x" * ((16 << 10) + 1))
    calls = _instrument(monkeypatch)
    with pytest.raises((Error, OSError)):
        source._acquire_config(str(root))
    assert calls.pread == []
    _closed(calls)


@pytest.mark.parametrize("link", [
    "/outside/config.json", "../config.json", "../../blobs/" + "g" * 40,
    "../../blobs/" + "B" * 40, "../../blobs/" + "b" * 41,
    "../../blobs/../" + "b" * 40, "../../../blobs/" + "b" * 40,
])
def test_strict_hf_link_refusals(tmp_path, monkeypatch, link):
    root, _ = _hf(tmp_path)
    path = root / "config.json"
    path.unlink()
    path.symlink_to(link)
    calls = _instrument(monkeypatch)
    with pytest.raises(Error):
        source._acquire_config(str(root))
    assert calls.pread == []
    _closed(calls)


def test_plain_config_link_is_not_an_hf_shape(plain, monkeypatch):
    path = plain / "config.json"
    path.unlink()
    path.symlink_to("../../blobs/" + "b" * 40)
    calls = _instrument(monkeypatch)
    with pytest.raises(Error, match="strict HF snapshot"):
        source._acquire_config(str(plain))
    _closed(calls)


@pytest.mark.parametrize("fault", ["blobs_link", "target_link", "target_fifo", "revision_alias"])
def test_hf_unsupported_ancestors_and_targets(tmp_path, monkeypatch, fault):
    root, blob = _hf(tmp_path)
    if fault == "blobs_link":
        moved = blob.parent.rename(blob.parent.with_name("elsewhere"))
        blob.parent.symlink_to(moved, target_is_directory=True)
    elif fault == "revision_alias":
        root = root.rename(root.with_name("main"))
    else:
        blob.unlink()
        if fault == "target_link":
            blob.symlink_to(root / "config.json")  # Never follow a second link.
        else:
            os.mkfifo(blob)
    calls = _instrument(monkeypatch)
    with pytest.raises(Error):
        source._acquire_config(str(root))
    assert calls.pread == []
    _closed(calls)


@pytest.mark.parametrize("fault", ["short", "growth", "read_error", "entry_swap", "root_swap"])
def test_no_completion_retry_and_no_disclosure_after_observed_changes(
        plain, monkeypatch, fault):
    path = plain / "config.json"

    def read(fd, count, offset):
        if fault == "read_error":
            raise InterruptedError(errno.EINTR, "fixture interrupted")
        raw = os.pread(fd, count, offset)
        if offset == 0:
            if fault == "short":
                return raw[:-1]
            if fault == "growth":
                with path.open("ab") as writer:
                    writer.write(b"!")
            elif fault == "entry_swap":
                replacement = plain / "replacement"
                replacement.write_bytes(RAW)
                replacement.replace(path)
            elif fault == "root_swap":
                plain.rename(plain.with_name("moved"))
                plain.mkdir()
        return raw

    calls = _instrument(monkeypatch, pread=read)
    with pytest.raises((Error, OSError)):
        source._acquire_config(str(plain))
    assert len(calls.pread) == (1 if fault in ("short", "read_error") else 2)
    _closed(calls)


def test_hf_entry_replacement_after_read_rejected(tmp_path, monkeypatch):
    root, _ = _hf(tmp_path)

    def read(fd, count, offset):
        raw = os.pread(fd, count, offset)
        if offset == 0:
            path = root / "config.json"
            path.unlink()
            path.symlink_to("../../blobs/" + "c" * 40)
        return raw

    calls = _instrument(monkeypatch, pread=read)
    with pytest.raises(Error, match="changed config identity"):
        source._acquire_config(str(root))
    _closed(calls)


@pytest.mark.parametrize("replace_on", [1, 2])
def test_real_oversized_link_replacement_before_readlink_rejected_before_suffix_or_open(
        tmp_path, monkeypatch, replace_on):
    root, _ = _hf(tmp_path)
    path = root / "config.json"
    observed = []
    hex_inputs = []
    original_hex = source._hex_name

    def hex_name(value):
        hex_inputs.append(value)
        return original_hex(value)

    def readlink(name, **kwargs):
        if len(observed) + 1 == replace_on:
            path.unlink()
            path.symlink_to("../../blobs/" + "c" * 200)
        raw = os.readlink(name, **kwargs)
        observed.append(raw)
        return raw

    monkeypatch.setattr(source, "_hex_name", hex_name)
    calls = _instrument(monkeypatch, readlink=readlink)
    with pytest.raises(Error, match="invalid HF config link|changed config link"):
        source._acquire_config(str(root))
    assert len(observed) == replace_on and len(observed[-1]) == 212
    # The observed oversized value never reaches suffix validation.
    assert hex_inputs == (["a" * 40] if replace_on == 1 else ["a" * 40, "b" * 40])
    if replace_on == 1:
        assert all(item[1] not in ("blobs", "b" * 40, "c" * 200) for item in calls.open)
        assert calls.pread == []
    _closed(calls)


def test_full_ancestor_identity_refuses_unrelated_directory_mutation(plain, monkeypatch):
    def read(fd, count, offset):
        raw = os.pread(fd, count, offset)
        if offset == 0:
            (plain.parent / "unrelated").write_bytes(b"")
        return raw

    calls = _instrument(monkeypatch, pread=read)
    with pytest.raises(Error, match="changed directory identity"):
        source._acquire_config(str(plain))
    _closed(calls)


def test_post_open_stat_failure_still_closes_new_descriptor(plain, monkeypatch):
    def fstat(fd):
        raise OSError(errno.EIO, "fixture fstat")

    calls = _instrument(monkeypatch, fstat=fstat)
    with pytest.raises(OSError, match="fixture fstat"):
        source._acquire_config(str(plain))
    assert len(calls.open) == 1
    _closed(calls)


def test_ambiguous_close_attempts_remaining_fds_once_and_returns_no_bytes(plain, monkeypatch):
    first = True

    def close(fd):
        nonlocal first
        os.close(fd)
        if first:
            first = False
            raise InterruptedError(errno.EINTR, "fixture consumed then raised")

    calls = _instrument(monkeypatch, close=close)
    with pytest.raises(Error, match="retirement unconfirmed; do not retry"):
        source._acquire_config(str(plain))
    _closed(calls)


@pytest.mark.parametrize("close_fails", [False, True])
def test_body_cancellation_propagates_unless_retirement_is_unconfirmed(
        plain, monkeypatch, close_fails):
    class Cancelled(BaseException):
        pass

    body = Cancelled("fixture body cancellation")
    close_error = InterruptedError(errno.EINTR, "fixture close ambiguity")
    first = True

    def read(fd, count, offset):
        raise body

    def close(fd):
        nonlocal first
        os.close(fd)
        if first and close_fails:
            first = False
            raise close_error

    calls = _instrument(monkeypatch, pread=read, close=close)
    with pytest.raises(Error if close_fails else Cancelled) as caught:
        source._acquire_config(str(plain))
    if close_fails:
        assert caught.value.__cause__ is close_error
        assert "retirement unconfirmed" in str(caught.value)
    else:
        assert caught.value is body
    _closed(calls)


def test_unsupported_access_never_opens(plain, monkeypatch):
    calls = _instrument(monkeypatch)
    monkeypatch.setattr(source.os, "supports_dir_fd", set())
    with pytest.raises(Error, match="unsupported descriptor-relative"):
        source._acquire_config(str(plain))
    assert calls.open == []


@pytest.mark.parametrize("implementation,version", [
    ("pypy", (3, 13)), ("cpython", (3, 10)), ("cpython", (3, 14)),
])
def test_unsupported_implementation_scope_never_opens(
        plain, monkeypatch, implementation, version):
    calls = _instrument(monkeypatch)
    monkeypatch.setattr(source, "sys", SimpleNamespace(
        implementation=SimpleNamespace(name=implementation),
        version_info=version, platform=sys.platform,
    ))
    with pytest.raises(Error, match="unsupported descriptor-relative"):
        source._acquire_config(str(plain))
    assert calls.open == []
