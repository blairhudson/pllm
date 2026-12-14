"""Synthetic Darwin metadata only; no process enumeration or child launch."""

from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest

from benchmarks.native.openfhe_refresh.slot_inventory import Identity, Row, TERMINAL, inspect, live_identity


def check(*, args=("-zsh",), exe="/bin/zsh", login=True, extra=None):
    rows = {22: Row(501, 21, "ttys008", "-zsh")}
    if login:
        rows[21] = Row(0, 1, "ttys008", "/usr/bin/login")
    rows.update(extra or {})

    def executable(pid):
        if exe is None:
            raise psutil.AccessDenied(pid)
        return exe

    inspect(rows, set(), 501, lambda _: list(args), executable,
            lambda _: "login … orca-tcc-login /bin/zsh /bin/zsh -l",
            snapshot_start=10, identity=None)


@pytest.mark.parametrize("args", [("-zsh",), ("-/bin/zsh", "-l")])
def test_verified_standalone(args):
    check(args=args)


@pytest.mark.parametrize("args", [("-zsh", "-c", "work"), ("zsh",)])
def test_unrecognized_argv(args):
    with pytest.raises(ValueError, match="unclassified launcher"):
        check(args=args)


def test_child_native_contender():
    with pytest.raises(ValueError, match="native contender"):
        check(extra={23: Row(501, 22, "ttys008", "/usr/bin/make")})


def test_unknown_grandchild_checked_independently():
    with pytest.raises(ValueError, match="login descendant 24"):
        check(extra={24: Row(501, 23, "ttys008", "unknown"),
                     23: Row(501, 22, "ttys008", "wrapper")})


@pytest.mark.parametrize("kwargs", [{"login": False}, {"exe": "/other/zsh"},
                                    {"extra": {21: Row(0, 1, "??", "/usr/bin/login")}}])
def test_missing_or_crossed_identity(kwargs):
    with pytest.raises(ValueError, match="unclassified launcher"):
        check(**kwargs)


def test_inaccessible_identity():
    with pytest.raises(psutil.AccessDenied):
        check(exe=None)


def terminal_check(*, replace=None, changed=None, extra=None, inaccessible=None, own=()):
    rows = {33: Row(501, 32, "ttys000", "-zsh"), 32: Row(0, 31, "ttys000", "login"),
            31: Row(501, 1, "??", "/System/Applicat")}
    rows.update(extra or {})
    identities = {33: Identity(9, 501, 501, 32, "ttys000", "/bin/zsh", ("-zsh",)),
                  32: Identity(8, 501, 0, 31, "ttys000", "/usr/bin/login", ()),
                  31: Identity(7, 501, 501, 1, "??", TERMINAL, ()),
                  34: Identity(9.5, 501, 501, 33, "ttys000", "/usr/bin/caffeinate", ("caffeinate", "-d"))}
    seen = set()

    def read(pid, *, need_args):
        if pid == inaccessible or (pid == 32 and need_args):
            raise psutil.AccessDenied(pid)
        assert need_args == (pid in (33, 34))
        fields = (changed if pid in seen else replace) or {}
        seen.add(pid)
        return identities[pid]._replace(**fields.get(pid, {}))

    def login_args(pid):
        raise AssertionError("Terminal admission must not read flattened root argv")

    inspect(rows, set(own), 501, lambda _: ["-zsh"], lambda p: identities[p].exe,
            login_args, identity=read, snapshot_start=10)


@pytest.mark.parametrize("comm", ["login", "/usr/bin/login"])
def test_terminal_app_inaccessible_root_argv(comm):
    terminal_check(extra={32: Row(0, 31, "ttys000", comm)})


def test_live_login_identity_reads_both_uids_together(monkeypatch):
    process = Mock()
    process.uids.return_value = SimpleNamespace(real=501, effective=0)
    process.terminal.return_value = "/dev/ttys000"
    process.create_time.return_value = 8
    process.ppid.return_value = 31
    process.exe.return_value = "/usr/bin/login"
    process.is_running.return_value = True
    monkeypatch.setattr(psutil, "Process", lambda _: process)
    assert live_identity(32, need_args=False) == Identity(8, 501, 0, 31, "ttys000", "/usr/bin/login", ())
    process.uids.assert_called_once_with()
    process.cmdline.assert_not_called()


@pytest.mark.parametrize("replace", [
    {33: {"exe": "/other/zsh"}}, {33: {"args": ("-zsh", "-c", "work")}},
    {32: {"exe": "/other/login"}}, {32: {"tty": "ttys001"}},
    {32: {"parent": 99}}, {31: {"exe": "/other/Terminal"}},
    {33: {"birth": 11}},
])
def test_terminal_app_wrong_identity(replace):
    with pytest.raises(ValueError, match="Terminal .* mismatch"):
        terminal_check(replace=replace)


@pytest.mark.parametrize("changed", [{31: {"birth": 7.5}}, {32: {"parent": 99}}])
def test_terminal_app_torn_ancestry(changed):
    with pytest.raises(ValueError, match="Terminal .* reverse .* mismatch"):
        terminal_check(changed=changed)


@pytest.mark.parametrize("field,wrong", [("real_uid", 0), ("real_uid", 502), ("effective_uid", 501)])
def test_terminal_login_credential_refusal(field, wrong):
    with pytest.raises(ValueError, match=rf"Terminal login (snapshot )?{field} mismatch"):
        terminal_check(replace={32: {field: wrong}})
    with pytest.raises(ValueError, match=f"Terminal login reverse {field} mismatch"):
        terminal_check(changed={32: {field: wrong}})


def test_terminal_app_inaccessible_login():
    with pytest.raises(psutil.AccessDenied):
        terminal_check(inaccessible=32)


@pytest.mark.parametrize("parent", [32, 33])
@pytest.mark.parametrize("own", [(), (34, 35)])
def test_terminal_app_sibling_or_nested_contender(parent, own):
    with pytest.raises(ValueError, match="unexpected Terminal login or shell child"):
        terminal_check(extra={34: Row(501, parent, "ttys000", "unknown"),
                              35: Row(501, 34, "ttys000", "/usr/bin/make")}, own=own)


LEAF = {34: Row(501, 33, "ttys000", "caffeinate")}


def test_exact_display_assertion_leaf():
    terminal_check(extra=LEAF)


@pytest.mark.parametrize("fields", [
    {"args": ("caffeinate", "-d", "make")}, {"args": ("caffeinate", "-i")},
    {"exe": "/other/caffeinate"}, {"birth": 8}, {"birth": 11},
    {"real_uid": 502}, {"effective_uid": 502}, {"tty": "ttys001"}, {"parent": 31},
])
def test_unverified_display_assertion_refused(fields):
    with pytest.raises(ValueError, match="Terminal leaf .* mismatch"):
        terminal_check(extra=LEAF, replace={34: fields})


def test_display_assertion_required_metadata():
    with pytest.raises(psutil.AccessDenied):
        terminal_check(extra=LEAF, inaccessible=34)
    with pytest.raises(ValueError, match="Terminal leaf reverse birth mismatch"):
        terminal_check(extra=LEAF, changed={34: {"birth": 9.6}})


@pytest.mark.parametrize("parent", [32, 33, 34])
def test_display_assertion_extra_branch_refused(parent):
    with pytest.raises(ValueError, match="unexpected Terminal login or shell child"):
        terminal_check(extra={**LEAF, 35: Row(501, parent, "ttys000", "unknown")}, own=(35,))
