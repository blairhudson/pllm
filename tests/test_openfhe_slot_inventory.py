"""Synthetic Darwin metadata only; no process enumeration or child launch."""

import psutil
import pytest

from benchmarks.native.openfhe_refresh.slot_inventory import Identity, Row, TERMINAL, inspect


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


def terminal_check(*, replace=None, changed=None, extra=None, inaccessible=False, own=()):
    rows = {33: Row(501, 32, "ttys000", "-zsh"), 32: Row(0, 31, "ttys000", "login"),
            31: Row(501, 1, "??", "/System/Applicat")}
    rows.update(extra or {})
    identities = {33: Identity(9, 501, 32, "ttys000", "/bin/zsh", ("-zsh",)),
                  32: Identity(8, 0, 31, "ttys000", "/usr/bin/login", ()),
                  31: Identity(7, 501, 1, "??", TERMINAL, ())}
    seen = set()

    def read(pid, *, need_args):
        if pid == 32 and (need_args or inaccessible):
            raise psutil.AccessDenied(pid)
        assert need_args == (pid == 33)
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


@pytest.mark.parametrize("replace", [
    {33: {"exe": "/other/zsh"}}, {33: {"args": ("-zsh", "-c", "work")}},
    {32: {"exe": "/other/login"}}, {32: {"tty": "ttys001"}},
    {32: {"parent": 99}}, {31: {"exe": "/other/Terminal"}},
    {33: {"birth": 11}},
])
def test_terminal_app_wrong_identity(replace):
    with pytest.raises(ValueError, match="unclassified launcher"):
        terminal_check(replace=replace)


@pytest.mark.parametrize("changed", [{31: {"birth": 7.5}}, {32: {"parent": 99}}])
def test_terminal_app_torn_ancestry(changed):
    with pytest.raises(ValueError, match="unclassified launcher"):
        terminal_check(changed=changed)


def test_terminal_app_inaccessible_login():
    with pytest.raises(psutil.AccessDenied):
        terminal_check(inaccessible=True)


@pytest.mark.parametrize("parent", [32, 33])
@pytest.mark.parametrize("own", [(), (34, 35)])
def test_terminal_app_sibling_or_nested_contender(parent, own):
    with pytest.raises(ValueError, match="unexpected Terminal login or shell child"):
        terminal_check(extra={34: Row(501, parent, "ttys000", "unknown"),
                              35: Row(501, 34, "ttys000", "/usr/bin/make")}, own=own)
