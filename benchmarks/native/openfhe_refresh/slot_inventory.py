"""Darwin serial handoff: classify one process snapshot, then check fresh resources."""

import argparse
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

import psutil


class Row(NamedTuple):
    uid: int  # Darwin ps uid= is the effective UID.
    parent: int
    tty: str
    comm: str


TERMINAL = "/System/Applications/Utilities/Terminal.app/Contents/MacOS/Terminal"


class Identity(NamedTuple):
    birth: float
    real_uid: int
    effective_uid: int
    parent: int
    tty: str
    exe: str
    args: tuple


def live_identity(pid, *, need_args):
    proc = psutil.Process(pid)
    tty = proc.terminal()
    credentials = proc.uids()
    result = Identity(proc.create_time(), credentials.real, credentials.effective, proc.ppid(),
                      Path(tty).name if tty else "??", proc.exe(),
                      tuple(proc.cmdline()) if need_args else ())
    if not proc.is_running():
        raise ValueError(f"changed process identity {pid}")
    return result


def terminal_chain(rows, pid, uid, snapshot_start, identity):
    shell = rows[pid]
    login = rows[shell.parent]
    terminal = rows.get(login.parent)
    if not terminal or terminal.uid != uid or terminal.parent != 1:
        return False
    # Any descendant requires a first child. Use all snapshot rows, including
    # own/otherwise exempt launchers, before accepting this shell.
    children = [child for child, row in rows.items() if row.parent == pid]
    if (any(row.parent == shell.parent and child != pid for child, row in rows.items())
            or len(children) > 1 or any(row.parent in children for row in rows.values())):
        raise ValueError(f"unexpected Terminal login or shell child at shell {pid}")
    roles = {pid: "shell", shell.parent: "login", login.parent: "app"}
    roles.update((child, "leaf") for child in children)
    argv_required = {pid, *children}
    chain = tuple(identity(p, need_args=p in argv_required) for p in roles)
    for p, observed in zip(roles, chain):
        row = rows[p]
        role = roles[p]
        if observed.effective_uid != row.uid:
            raise ValueError(f"Terminal {role} snapshot effective_uid mismatch")
        if observed.real_uid != uid:
            raise ValueError(f"Terminal {role} real_uid mismatch")
        if observed.effective_uid != (0 if role == "login" else uid):
            raise ValueError(f"Terminal {role} effective_uid mismatch")
        if observed.parent != row.parent:
            raise ValueError(f"Terminal {role} parent mismatch")
        if observed.tty != row.tty:
            raise ValueError(f"Terminal {role} tty mismatch")
    zsh, auth, app, *leaves = chain
    if not 0 < app.birth <= auth.birth <= zsh.birth <= snapshot_start:
        raise ValueError("Terminal app/login/shell birth order mismatch")
    if (zsh.exe, zsh.args) != ("/bin/zsh", ("-zsh",)):
        raise ValueError("Terminal shell invocation mismatch")
    if auth.exe != "/usr/bin/login":
        raise ValueError("Terminal login executable mismatch")
    if app.exe != TERMINAL or app.tty != "??":
        raise ValueError("Terminal app executable or tty mismatch")
    if leaves:
        leaf = leaves[0]
        if not zsh.birth <= leaf.birth <= snapshot_start:
            raise ValueError("Terminal leaf birth order mismatch")
        if leaf.tty != shell.tty:
            raise ValueError("Terminal leaf shell tty mismatch")
        if (leaf.exe, leaf.args) != ("/usr/bin/caffeinate", ("caffeinate", "-d")):
            raise ValueError("Terminal leaf invocation mismatch")
    # Re-read in reverse order; PID reuse, exec or reparenting during
    # the chain read cannot be accepted as corroborating evidence.
    for p, old in reversed(list(zip(roles, chain))):
        new = identity(p, need_args=p in argv_required)
        for field in Identity._fields:
            if getattr(new, field) != getattr(old, field):
                raise ValueError(f"Terminal {roles[p]} reverse {field} mismatch")
    return True


def inspect(rows, own, uid, argv, executable, login_args, *, snapshot_start, identity):
    """Review every PID; accepting a login never exempts its descendants."""
    shells = set()
    for pid, row in rows.items():
        if pid in own:
            continue
        name = Path(row.comm).name.lstrip("-").lower()
        if name in {"cargo", "rustc", "cmake", "make", "ninja", "cc", "c++", "clang",
                    "clang++", "maturin"} or name.startswith("pllm-"):
            raise ValueError(f"native contender {pid}: {row.comm}")
        if not re.fullmatch(r"python[\d.]*|pytest|uv|bash|zsh|sh|timeout|time", name):
            continue
        args = argv(pid)
        if name == "zsh" and args in (["-zsh"], ["-/bin/zsh", "-l"]):
            parent = rows.get(row.parent)
            if (row.uid == uid and row.tty not in {"?", "??", "-"} and parent
                    and parent.tty == row.tty and parent.uid == 0
                    and parent.comm in {"login", "/usr/bin/login"}):
                app = rows.get(parent.parent)
                if app and app.uid == uid and app.parent == 1 and executable(parent.parent) == TERMINAL:
                    if args == ["-zsh"] and terminal_chain(rows, pid, uid, snapshot_start, identity):
                        continue  # terminal_chain checked every branch of this subtree.
                elif (parent.comm == "/usr/bin/login" and executable(pid) == "/bin/zsh"
                      and login_args(row.parent).endswith(" orca-tcc-login /bin/zsh /bin/zsh -l")):
                    shells.add(pid)
                    continue
        if row.uid == uid and (
            args == ["python3", "-u", "-m", "http.server", "8346", "--bind", "127.0.0.1"]
            or args == ["/bin/bash", "/Users/blairhudson/Library/Application Support/AWDL-JIT/geforcenow/watcher.sh"]
        ):
            continue
        raise ValueError(f"unclassified launcher {pid}: {row.comm} {args!r}")

    # Even an unfamiliar binary under a verified shell is a possible workload.
    # Own command ancestry is exempt only by PID, never as a subtree.
    for pid, row in rows.items():
        if pid in own:
            continue
        parent = row.parent
        seen = set()
        while parent in rows and parent not in seen:
            if parent in shells:
                raise ValueError(f"unclassified login descendant {pid}: {row.comm}")
            seen.add(parent)
            parent = rows[parent].parent


def main():
    from pllm.runtime.host_swap import host_snapshot

    parser = argparse.ArgumentParser()
    parser.add_argument("swapout_pages", type=int)
    parser.add_argument("swap_used_bytes", type=int)
    baseline = parser.parse_args()
    own = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    rows = {}
    # The snapshot's own ps child exits after writing the table.
    snapshot_start = time.time()
    with subprocess.Popen(["/bin/ps", "-axo", "pid=,uid=,ppid=,tty=,comm="],
                          stdout=subprocess.PIPE, text=True) as ps:
        output, _ = ps.communicate()
        if ps.returncode:
            raise SystemExit("process inventory unavailable")
        own.add(ps.pid)
    for line in output.splitlines():
        pid, uid, parent, tty, comm = line.split(None, 4)
        rows[int(pid)] = Row(int(uid), int(parent), tty, comm)
    inspect(rows, own, os.getuid(), lambda pid: psutil.Process(pid).cmdline(),
            lambda pid: psutil.Process(pid).exe(),
            lambda pid: subprocess.check_output(
                ["/bin/ps", "-ww", "-p", str(pid), "-o", "args="], text=True).strip(),
            snapshot_start=snapshot_start,
            identity=live_identity)
    sample = host_snapshot()
    disk = shutil.disk_usage(".").free
    print({k: sample[k] for k in ("available_estimate_bytes", "pressure",
                                   "swap_used_bytes", "swapout_pages")}, "disk_free", disk)
    if (disk < 3 << 30 or sample["pressure"] != "normal"
            or sample["available_estimate_bytes"] < 9219061234
            or sample["swap_used_bytes"] > baseline.swap_used_bytes
            or sample["swapout_pages"] != baseline.swapout_pages):
        raise SystemExit("resource refusal")


if __name__ == "__main__":
    main()
