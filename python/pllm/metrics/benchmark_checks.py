"""Serial, resource-supervised checks for trusted local benchmark fixtures."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from pllm._benchmark_contract import BenchmarkResourcePolicy, bounded_int, canonical, identity
from pllm.runtime.benchmark_resources import ExecutionResourceScope, supervise_benchmark

_MAX_MEASUREMENT_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class BenchmarkCheck:
    """Invoke ``executable name [input ...]``; require exact PASS and EOF.

    For checks that also emit measurements, ``measurements`` validates the
    bytes preceding the PASS line (up to 256 KiB) and returns public metrics
    or raises.
    """

    name: str
    executable: str
    inputs: tuple[str, ...] = ()
    measurements: Callable[[bytes], dict] | None = None

    def __post_init__(self):
        identity(self.name, "check name")
        if type(self.inputs) is not tuple:
            raise ValueError("check inputs must be a tuple")
        for name in (self.executable, *self.inputs):
            if "/" in identity(name, "fixture filename"):
                raise ValueError("expected a filename, not a path")
        if self.measurements is not None and not callable(self.measurements):
            raise ValueError("measurements must be callable")

    def to_spec(self):
        return {"name": self.name, "executable": self.executable, "inputs": list(self.inputs)}


@dataclass(frozen=True, slots=True)
class PythonModuleCheck:
    """Run a trusted ``python -m module`` emitting one public JSON object."""

    name: str
    module: str

    def __post_init__(self):
        identity(self.name, "check name")
        if not all(part.isidentifier() for part in identity(self.module, "module").split(".")):
            raise ValueError("expected a dotted module name")

    def to_spec(self):
        return {"name": self.name, "module": self.module}


@dataclass(frozen=True, slots=True)
class SupervisedCheck:
    """One trusted in-process measurement with a cooperative work deadline.

    The callback must check the supplied deadline throughout blocking work
    and return only public JSON metrics. The quote is visible on dry runs.
    """

    name: str
    measure: Callable[[ExecutionResourceScope, float], dict]
    quote: dict

    def __post_init__(self):
        identity(self.name, "check name")
        if not callable(self.measure) or type(self.quote) is not dict:
            raise ValueError("expected a supervised measurement and public quote")
        canonical(self.quote)

    def to_spec(self):
        return {"name": self.name, "quote": json.loads(canonical(self.quote), object_pairs_hook=_unique_fields)}


@dataclass(frozen=True, slots=True)
class BenchmarkChecks:
    """Trusted Python declaration. Prepare only the requested inputs, once."""

    checks: tuple[BenchmarkCheck | PythonModuleCheck | SupervisedCheck, ...]
    resource_policy: BenchmarkResourcePolicy
    minimum_scratch_disk_bytes: int
    prepare: Callable[[frozenset[str]], Iterable[tuple[str, bytes]]] | None = None
    timeout_seconds: int = 600

    def __post_init__(self):
        if (type(self.checks) is not tuple or not self.checks
                or any(type(c) not in (BenchmarkCheck, PythonModuleCheck, SupervisedCheck) for c in self.checks)
                or len({c.name for c in self.checks}) != len(self.checks)):
            raise ValueError("expected nonempty, uniquely named benchmark checks")
        if any(isinstance(c, SupervisedCheck) for c in self.checks) and len(self.checks) != 1:
            raise ValueError("a supervised measurement requires its own command deadline")
        if type(self.resource_policy) is not BenchmarkResourcePolicy:
            raise ValueError("expected a benchmark resource policy")
        if self.inputs and not callable(self.prepare):
            raise ValueError("checks with inputs require a fixture producer")
        bounded_int(self.minimum_scratch_disk_bytes, 0, (1 << 63) - 1, "scratch floor")
        bounded_int(self.timeout_seconds, 1, 86400, "timeout_seconds")

    @property
    def inputs(self):
        return frozenset(name for c in self.checks if isinstance(c, BenchmarkCheck) for name in c.inputs)

    def select(self, names: Sequence[str]) -> BenchmarkChecks:
        """Keep declaration order; reject unknown and repeated checks."""
        selected = set(names)
        checks = tuple(c for c in self.checks if c.name in selected)
        if len(checks) != len(names):
            raise ValueError("unknown or duplicate benchmark check")
        return replace(self, checks=checks)

    def to_spec(self):
        return {
            "checks": [c.to_spec() for c in self.checks],
            "resource_policy": self.resource_policy.to_spec(),
            "minimum_scratch_disk_bytes": self.minimum_scratch_disk_bytes,
            "timeout_seconds": self.timeout_seconds,
        }


def _prepare(suite, directory):
    needed = suite.inputs
    if not needed:
        return
    pending = set(needed)
    for name, payload in suite.prepare(needed):
        if name not in pending or type(payload) is not bytes:
            raise ValueError("unexpected or duplicate fixture input")
        pending.remove(name)
        path = directory / name
        with path.open("xb") as stream:
            stream.write(payload)
        path.chmod(0o400)
    if pending:
        raise ValueError("missing fixture input")


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate measurement field")
    return result


def _measurements(check, data):
    if isinstance(check, PythonModuleCheck):
        return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields)
    expected = f"PASS {check.name}\n".encode()
    if not data.endswith(expected):
        raise ValueError("missing exact PASS line")
    prefix = data[:-len(expected)]
    if check.measurements is None:
        return {}
    if prefix and not prefix.endswith(b"\n"):
        raise ValueError("unterminated measurement")
    return check.measurements(prefix)


def _run_check(scope, check, binaries, directory, scratch, timeout):
    if isinstance(check, SupervisedCheck):
        deadline = scope.work_deadline(scope.command_deadline)
        try:
            metrics = check.measure(scope, deadline)
            if type(metrics) is not dict:
                raise ValueError("expected public measurement dictionary")
            data = canonical(metrics)
            if len(data) > _MAX_MEASUREMENT_BYTES:
                raise ValueError("excessive check output")
            result = json.loads(data, object_pairs_hook=_unique_fields)
        except Exception:
            # Leave the exception handler before raising: even __context__
            # can carry paths or operands from a failed local measurement.
            pass
        else:
            scope.remaining(deadline)
            scope.check(deadline=deadline)
            return result
        raise ValueError("invalid supervised measurement")
    deadline = scope.operation_deadline(timeout + 10)
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "TMPDIR": str(scratch)}
    if isinstance(check, PythonModuleCheck):
        # Keep the caller's import roots when moving into private scratch.
        env.update(PYTHONPATH=os.pathsep.join(os.path.abspath(p) for p in sys.path),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        command = [sys.executable, "-B", "-P", "-m", check.module]
        limit = _MAX_MEASUREMENT_BYTES
    else:
        command = [str(binaries / check.executable), check.name,
                   *(str(directory / name) for name in check.inputs)]
        limit = len(f"PASS {check.name}\n") + (_MAX_MEASUREMENT_BYTES if check.measurements else 0)
    with tempfile.TemporaryFile(dir=directory) as output:
        child = scope.launch(
            subprocess.Popen,
            ["/usr/bin/timeout", "-k", "10", str(timeout), *command], env=env,
            cwd=scratch, stdin=subprocess.DEVNULL, stdout=output.fileno(), isolated_group=True,
        )
        scope.communicate(child, timeout=scope.remaining(deadline))
        scope.retire()
        scope.remaining(deadline)
        output.seek(0)
        data = output.read(limit + 1)
    if len(data) > limit:
        raise ValueError("excessive check output")
    metrics = _measurements(check, data)
    if type(metrics) is not dict:
        raise ValueError("expected public measurement dictionary")
    canonical(metrics)
    return metrics


def benchmark_check(suite: BenchmarkChecks, *, scratch_dir: Path, bin_dir: Path = Path("target")) -> dict:
    """Run local checks. Return only after terminal acceptance."""
    if type(suite) is not BenchmarkChecks:
        raise TypeError("expected BenchmarkChecks")
    binaries = Path(bin_dir).resolve()
    root = Path(scratch_dir).resolve(strict=True)
    supervised = isinstance(suite.checks[0], SupervisedCheck)
    tools = [] if supervised else ["/usr/bin/timeout"]
    tools.extend(c.executable for c in suite.checks if isinstance(c, BenchmarkCheck))
    for name in tools:
        tool = binaries / name
        if not tool.is_file() or not os.access(tool, os.X_OK):
            raise ValueError(f"missing executable: {name}")

    def preflight():
        if any(scratch.iterdir()):
            raise RuntimeError("benchmark scratch not empty")
        if shutil.disk_usage(scratch).free < suite.minimum_scratch_disk_bytes:
            raise RuntimeError("benchmark scratch below disk floor")

    def measure(scope):
        results = []
        preflight()
        _prepare(suite, directory)
        for check in suite.checks:
            preflight()
            try:
                metrics = _run_check(scope, check, binaries, directory,
                                     scratch, suite.timeout_seconds)
            except Exception as exc:
                raise RuntimeError(f"{check.name} failed ({type(exc).__name__})") from exc
            preflight()
            results.append({"name": check.name, "measurements": metrics})
        return {"checks": results}

    # Keep the workspace alive through the supervisor's abort/reap path.
    with tempfile.TemporaryDirectory(dir=root, prefix="pllm-check-") as work:
        directory = Path(work)
        scratch = directory / "scratch"
        scratch.mkdir(mode=0o700)
        deadline = time.monotonic() + suite.timeout_seconds if supervised else None
        return supervise_benchmark(measure, suite.resource_policy, quote=suite.to_spec(), deadline=deadline)
