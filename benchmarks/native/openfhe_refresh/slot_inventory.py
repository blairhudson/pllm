"""Darwin serial handoff: classify one process snapshot, then check fresh resources."""

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

import psutil


class Row(NamedTuple):
    uid: int
    parent: int
    tty: str
    comm: str


def inspect(rows, own, uid, argv, executable, login_args):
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
                    and parent.comm == "/usr/bin/login" and executable(pid) == "/bin/zsh"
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
                ["/bin/ps", "-ww", "-p", str(pid), "-o", "args="], text=True).strip())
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
