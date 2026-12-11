"""Bind the reviewed single-distractor screen and installed observer in one process."""

import argparse
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


COMMIT = "58d1cab7969ae541a012159eee88f9482c60a7cd"
TREE = "3503b5ac1375f7f0bfcfd6cc708eeaaddb8d9dea"
PYTHON = "7710b0490e6af648676d7ad163fa1d54bffb75d8505162609a1c3c9b76e1929d"
VENV_CFG = "7679d7a918c6bd2fa0996c5356807a39aab3a41f81fdb8c91b91f549130c7545"
OBSERVER = "3c85c3f22afbc3dc6734fc771b0a0fc781d38eb5e61badeefb3295d59a00659f"
NATIVE_PATH = "python/pllm/_native.abi3.so"
MODULES = {
    "examples.benchmarks.openfhe_post_rms_ideal_screen":
        "bd00a69a682184069e075f876a35801ed64870f172d1633fdf56bfc0f40f22ad",
    "examples.benchmarks.openfhe_post_rms_batch":
        "71e15d5cceff9fd588746ab125667ea908c83f1db144952f6e32e4ff4d4fc73f",
    "examples.benchmarks.openfhe_post_rms_single_distractor":
        "7a492900afcbee4050c0ded197341eca30a60726c6979eb82d22f0aef001c6db",
    "examples.benchmarks.openfhe_ckks_continuation":
        "305ff79904543889f7bdb3eab33f22eb8a35451ea158efd655ae628e9d8a618c",
    "pllm.runtime.benchmark_resources":
        "e3b598a406d81430273b3a7e0793671379e824874c193faa338e1f067a07b82e",
    "pllm.runtime.host_swap":
        "9126fa048ebace61bf1816eae57a9da083c9dcf7e0b1fce74eb28d4ca38804ce",
    "pllm.runtime.planned_client":
        "797d62d488c61ae43c2dfce83c2bda4cbe0760513a4805b2989cea25a81a3609",
    "pllm.runtime.source_io":
        "8c5ad76055f222ec60b0f5aca5dc716842662e82f7ac19c3a5007f1e7a663395",
    "pllm.runtime.checkpoint_shards":
        "34bcdfd61c16c91f72eff1a353899f48d53f686ff1e386dcd5360b85a72643af",
}


def _digest(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def bind(root, interpreter):
    if not all((sys.flags.isolated, sys.flags.no_site, sys.dont_write_bytecode)):
        raise ValueError("use the reviewed Python with -I -S -B")
    if Path(sys.executable) != interpreter or sys.version_info[:3] != (3, 13, 15):
        raise ValueError("interpreter differs from the reviewed executable")
    _digest(interpreter, PYTHON)
    venv = interpreter.parent.parent
    _digest(venv / "pyvenv.cfg", VENV_CFG)
    site = (venv / "lib/python3.13/site-packages").resolve(strict=True)

    git_env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}

    def git(*args):
        return subprocess.check_output(
            ["/usr/bin/git", "-c", "core.fsmonitor=false", "-C", root, *args], env=git_env,
        )

    if (Path(os.fsdecode(git("rev-parse", "--show-toplevel").rstrip())) != root
            or git("rev-parse", "HEAD", "HEAD^{tree}").decode().splitlines() != [COMMIT, TREE]
            or git("status", "--porcelain", "--untracked-files=no")
            or git("ls-files", "--others", "-z") != os.fsencode(NATIVE_PATH) + b"\0"):
        raise ValueError("expected clean frozen worktree with only the observer link untracked")

    native = root / NATIVE_PATH
    installed = site / "pllm/_native.abi3.so"
    if not native.is_symlink() or native.resolve(strict=True) != installed:
        raise ValueError("native observer link has unexpected real origin")
    _digest(installed, OBSERVER)
    source_paths = {}
    for name, digest in MODULES.items():
        prefix = root / "python" if name.startswith("pllm.") else root
        path = prefix.joinpath(*name.split(".")).with_suffix(".py")
        _digest(path, digest)
        source_paths[name] = path

    # -I -S omits cwd, PYTHONPATH, and .pth startup hooks. Only these
    # explicitly bound locations are added to the standard library path.
    sys.path[:0] = [str(root / "python"), str(root)]
    sys.path.append(str(site))

    def checked_import(name, path, real):
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin != str(path) or Path(spec.origin).resolve() != real:
            raise ValueError(f"unexpected import origin: {name}")
        module = importlib.import_module(name)
        if module.__file__ != str(path) or Path(module.__file__).resolve() != real:
            raise ValueError(f"unexpected loaded origin: {name}")
        return module

    checked_import("pllm._native", native, installed)
    modules = {name: checked_import(name, path, path) for name, path in source_paths.items()}
    _digest(installed, OBSERVER)
    for name, path in source_paths.items():
        _digest(path, MODULES[name])
    print(f"bound {COMMIT} {TREE}; native {installed} {OBSERVER}", file=sys.stderr)
    return modules["examples.benchmarks.openfhe_post_rms_ideal_screen"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--interpreter", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--binding-only", action="store_true")
    mode.add_argument("--generated", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    try:
        screen = bind(args.root.resolve(strict=True), args.interpreter)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"binding refused: {exc}\n")
    if args.generated:
        from examples.benchmarks.openfhe_post_rms_single_distractor import generated_full_count_control
        result = generated_full_count_control()
        if result["candidate_count"] != 60480 or result["status"] != "refused-ideal":
            raise ValueError("generated single-distractor control differs from reviewed outcome")
        print("generated control: 60480 candidates; refused-ideal")
    elif args.checkpoint is not None:
        if not args.checkpoint.is_absolute():
            parser.error("checkpoint must be the absolute pinned local snapshot path")
        sys.argv[1:] = ["--single-distractor", "--checkpoint", str(args.checkpoint)]
        screen.main()


if __name__ == "__main__":
    main()
