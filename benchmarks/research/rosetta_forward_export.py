"""Generated OpenFHE forward-only probe over local role pipes."""

import argparse
import hashlib
import secrets
import selectors
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from time import monotonic

SCHEMA = b"pllm/openfhe-1.6.1/rosetta-forward-q25/v1"
Q = 1 << 25
PAYLOAD_BYTES = 1306 * 8
BUNDLE_FILES = ("context", "binfhe", "source", "rotations")
BUNDLE_BYTES = 1 << 30
FIXTURE_MAX_ERROR = 256


def boundary_error(slot, phase):
    # Independent exact rational oracle: additive denominator of maximum-
    # shifted weights, public threshold, then Q25 * (32 / 131072).
    weights = (1, Fraction(1, 2), Fraction(1, 2), Fraction(1, 4))
    thresholds = (Fraction(3, 2), 2, 3, 0)
    expected = (sum(weights) - thresholds[slot]) * (Q // 4096)
    return int((phase - expected + Q // 2) % Q - Q // 2)


def response_header(slot, binding, source, fault=None):
    if fault == "slot":
        slot = (slot + 1) % 4
    elif fault in ("epoch", "key"):
        index = 0 if fault == "epoch" else 32
        replacement = b"1" if binding[index:index + 1] == b"0" else b"0"
        binding = binding[:index] + replacement + binding[index + 1:]
    return b" ".join((SCHEMA, str(slot).encode(), binding, source)) + b"\n"


def bundle_size_and_source(directory):
    size = 0
    for name in BUNDLE_FILES:
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"missing or invalid forward bundle file: {name}")
        size += path.stat().st_size
        path.chmod(0o400)
    if size > BUNDLE_BYTES:
        raise RuntimeError(f"forward bundle exceeds {BUNDLE_BYTES} bytes: {size}")
    with (directory / "source").open("rb") as source:
        return size, hashlib.file_digest(source, "sha256").hexdigest()


def run(binary, directory, slot, fault):
    binding = secrets.token_hex(16) + secrets.token_hex(16)
    deadline = monotonic() + 180
    client_cmd = [binary, "--forward-client", directory, str(slot), binding]
    with subprocess.Popen(client_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as client:
        try:
            with selectors.DefaultSelector() as ready:
                ready.register(client.stdout, selectors.EVENT_READ)
                if not ready.select(max(0, deadline - monotonic())):
                    raise TimeoutError("forward client did not stage bundle")
                if client.stdout.read1(6) != b"ready\n":
                    raise RuntimeError("forward client did not publish readiness")
            size, source = bundle_size_and_source(directory)
            evaluator = subprocess.run(
                [binary, "--forward-evaluator", directory, str(slot), binding, source],
                check=True, capture_output=True, timeout=max(0, deadline - monotonic()),
            )
            tag = binding.encode()
            source_bytes = source.encode()
            header = response_header(slot, tag, source_bytes)
            if len(evaluator.stdout) != len(header) + PAYLOAD_BYTES or not evaluator.stdout.startswith(header):
                raise RuntimeError("forward evaluator returned wrong descriptor or size")
            payload = evaluator.stdout[len(header):]
            frame = response_header(slot, tag, source_bytes, fault) + payload
            terminal, errors = client.communicate(source_bytes + b"\n" + frame, timeout=max(0, deadline - monotonic()))
            if fault:
                if client.returncode != 1 or terminal or errors.strip() != b"forward descriptor mismatch":
                    raise RuntimeError(f"unexpected forward {fault} refusal: {client.returncode}, {errors!r}")
                return f"verified forward {fault} refusal: exit 1, no terminal output", size
            if client.returncode or not terminal.strip().isdigit():
                raise RuntimeError(f"forward client failed: {client.returncode}, {errors!r}")
            phase = int(terminal)
            if not 0 <= phase < Q:
                raise RuntimeError("noncanonical terminal phase")
            error = boundary_error(slot, phase)
            if abs(error) > FIXTURE_MAX_ERROR:
                raise RuntimeError(f"slot {slot} forward error {error:+d} Q25 units exceeds fixture budget")
            return f"slot {slot}: {PAYLOAD_BYTES} Q25 bytes, boundary error {error:+d} units", size
        finally:
            if client.poll() is None:
                client.kill()
                client.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--slot", type=int, choices=range(4), required=True)
    parser.add_argument("--fault", choices=("slot", "epoch", "key"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rosetta-forward.", dir=Path("target").resolve()) as tmp:
        result, size = run(args.native.resolve(), Path(tmp), args.slot, args.fault)
    message = f"{result}; forward bundle {size} B"
    if args.fault:
        raise SystemExit(message)
    print(message)


if __name__ == "__main__":
    main()
