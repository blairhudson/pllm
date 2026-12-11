"""Identical isolated entry point for publisher-header verifier, parent and reader."""

import base64
import csv
import hashlib
import io
import json
import os
import stat
import sys
import sysconfig
import zipfile
from importlib.machinery import PathFinder
from importlib.metadata import distribution
from pathlib import Path


MAX_WHEEL = 128 << 20
MAX_RECORD = 1 << 20


class ExactWheelImports:
    def __init__(self, environment, archive, digest, *, no_site=False):
        # Python 3.13 sets the venv prefix in site.py. In the no-site scalar
        # entry, add exactly the verified venv's package directory ourselves.
        prefix = sys.prefix if not no_site else environment
        if (not sys.flags.isolated or not sys.dont_write_bytecode
                or Path(prefix).resolve() != environment
                or (no_site and (not sys.flags.no_site or "site" in sys.modules
                                 or sys.pycache_prefix != "/dev/null"))
                or Path(sys.executable) != environment / "bin/python"):
            raise ValueError("expected isolated frozen runtime")
        self.site = Path(sysconfig.get_path("platlib", vars={"platbase": str(environment)})
                         if no_site else sysconfig.get_path("platlib")).resolve(strict=True)
        if not self.site.is_relative_to(environment):
            raise ValueError("unexpected runtime package directory")
        if not no_site:
            cache = environment / ".publisher-header-no-bytecode"
            if os.path.lexists(cache):
                raise ValueError("publisher-header bytecode cache must be absent")
            sys.pycache_prefix = str(cache)
        if any(name == "pllm" or name.startswith("pllm.") for name in sys.modules):
            raise ValueError("publisher-header modules loaded before verification")

        fd = os.open(archive, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_WHEEL:
                raise ValueError("publisher-header wheel extent differs")
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("publisher-header wheel SHA-256 differs")
            with zipfile.ZipFile(stream) as wheel:
                record, = [entry for entry in wheel.infolist()
                           if entry.filename.endswith(".dist-info/RECORD")]
                if record.file_size > MAX_RECORD:
                    raise ValueError("publisher-header wheel record exceeds bound")
                self.records = {}
                for name, checksum, size in csv.reader(io.StringIO(wheel.read(record).decode())):
                    if name in self.records:
                        raise ValueError("duplicate publisher-header wheel member")
                    self.records[name] = (checksum, size)
        if no_site:
            sys.path.append(str(self.site))
        installed = distribution("pllm.run")
        if json.loads(installed.read_text("direct_url.json"))["url"] != archive.as_uri():
            raise ValueError("publisher-header wheel install origin differs")
        self.installed = {installed.locate_file(entry).resolve() for entry in installed.files}

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "pllm" and not fullname.startswith("pllm."):
            return None
        spec = PathFinder.find_spec(fullname, [str(self.site)] if path is None else path, target)
        if spec is None or spec.origin is None:
            raise ImportError(f"missing frozen module {fullname}")
        origin = Path(spec.origin)
        if origin != origin.resolve() or origin not in self.installed:
            raise ImportError(f"wrong installed origin for {fullname}")
        checksum, size = self.records[origin.relative_to(self.site).as_posix()]
        with origin.open("rb") as stream:
            if str(os.fstat(stream.fileno()).st_size) != size:
                raise ImportError(f"wrong installed size for {fullname}")
            digest = hashlib.file_digest(stream, "sha256").digest()
        if checksum != "sha256=" + base64.urlsafe_b64encode(digest).decode().rstrip("="):
            raise ImportError(f"wrong installed digest for {fullname}")
        return spec


def _write_status(message):
    line = message + "\n"
    if sys.stderr.write(line) != len(line):
        raise OSError("short publisher header status write")
    sys.stderr.flush()


def _exit_committed(status, diagnostic):
    try:
        _write_status(diagnostic)
    except (Exception, KeyboardInterrupt):
        pass
    # Reader, leases and scope have retired. Python's shutdown flush can
    # replace the authoritative status with 120 on the same broken stream.
    os._exit(status)


def _publish_pinned(attestation, scratch, destination, reader):
    try:
        receipt = attestation._run_pinned(scratch, destination, reader=reader)
    except attestation.PublishedOutputCleanupError as error:
        _exit_committed(74, str(error))
    try:
        _write_status(receipt)
    except (Exception, KeyboardInterrupt):
        _exit_committed(75, "publisher header output committed; success log failed")
    os._exit(0)


def _main(args):
    mode, environment_arg, wheel_arg, digest, *operands = args
    environment = Path(environment_arg).resolve(strict=True)
    wheel = Path(wheel_arg).resolve(strict=True)
    sys.meta_path.insert(0, ExactWheelImports(environment, wheel, digest))
    fixture = Path(__file__).resolve().parent
    sys.path.insert(0, str(fixture))
    import attest_publisher_header as attestation
    import metadata_quote
    import supervised_quote

    for module in (attestation, metadata_quote, supervised_quote):
        if Path(module.__file__).resolve().parent != fixture:
            raise ValueError("publisher-header fixture origin differs")
    # Import these even in reader mode: all three roles bind the installed
    # selector, the exact parent pins, and the native telemetry module.
    from pllm import _native  # noqa: F401
    from pllm.runtime import fss_benchmark_audit  # noqa: F401

    match mode, operands:
        case "--verify", []:
            from pllm.runtime.benchmark_memory import host_memory

            policy = attestation.estimated_continuation_resource_policy()
            if (policy.launch_available_bytes, policy.ongoing_available_bytes,
                    policy.aggregate_rss_bytes, policy.allowed_swap_growth_bytes) != (
                        5 << 30, 1 << 30, 8 << 30, 0):
                raise ValueError("publisher-header resource policy differs")
            sample = host_memory()
            if sample.availability_source != "macos_mach_dispatch_v2" or sample.pressure != "normal":
                raise ValueError("live Darwin memory preflight failed")
            print(f"Verified publisher-header wheel and Darwin telemetry: {digest}")
        case "--pinned", [scratch, destination]:
            reader = (sys.executable, "-IB", str(Path(__file__).resolve()), "--reader",
                      str(environment), str(wheel), digest)
            _publish_pinned(attestation, Path(scratch), Path(destination), reader)
        case "--reader", [control, end]:
            attestation._read_child(Path(control), float(end), expected_pins=attestation.PINNED_HEADER)
        case _:
            raise ValueError("invalid publisher-header invocation")


if __name__ == "__main__":
    try:
        raise SystemExit(_main(sys.argv[1:]))
    except Exception:
        raise SystemExit("publisher header attestation refused") from None
