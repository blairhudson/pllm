"""Synthetic Darwin metadata only; no process enumeration or child launch."""

import psutil
import pytest

from benchmarks.native.openfhe_refresh.slot_inventory import Row, inspect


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
            lambda _: "login … orca-tcc-login /bin/zsh /bin/zsh -l")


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
