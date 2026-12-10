"""Generated Q25 ingress and one noisy positive CGGI branch at coordinate zero."""

import argparse
import hashlib
import os
import secrets
import selectors
import struct
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from time import monotonic

from benchmarks.research import cggi_external_product_fixture as ring
from benchmarks.research import rosetta_forward_export as forward
from benchmarks.research import rosetta_selected_rows as selected
from benchmarks.research.cggi_rotation_fixture import rotated

DOMAIN = b"pllm/cggi-opaque-positive-branch/v1\0"
PAIR = 2 * ring.N * 8
ROWS = 4
EXTRACTION = struct.Struct(f"<{ring.N + 1}Q")
GRID = 2 * ring.N


def read_exact(stream, size, deadline):
    data = bytearray()
    with selectors.DefaultSelector() as ready:
        ready.register(stream, selectors.EVENT_READ)
        while len(data) != size:
            if not ready.select(max(0, deadline - monotonic())):
                raise TimeoutError("opaque client handoff timed out")
            chunk = os.read(stream.fileno(), size - len(data))
            if not chunk:
                raise RuntimeError("short opaque client handoff")
            data.extend(chunk)
    return bytes(data)


def rotation_request(frame, shift, accumulator, backing):
    if not 0 < shift < GRID or len(accumulator) != PAIR or len(backing) != ROWS * PAIR:
        raise RuntimeError("invalid opaque rotation geometry")
    # Trusted launcher seals the client pipe bytes before the backing is published.
    # The forward frame identifies the epoch/key and includes the source hash.
    shift_word = struct.pack("<Q", shift)
    descriptor = hashlib.sha256(DOMAIN + frame).digest()
    binding = hashlib.sha256(DOMAIN + descriptor + shift_word + accumulator).digest()
    tags = b"".join(
        hashlib.sha256(DOMAIN + binding + struct.pack("<Q", i) + backing[i * PAIR:(i + 1) * PAIR]).digest()
        for i in range(ROWS)
    )
    return shift_word + descriptor + accumulator + tags


def reference(accumulator, backing, shift):
    def polys(data):
        for poly in struct.iter_unpack(f"<{ring.N}Q", data):
            if max(poly) >= ring.Q:
                raise RuntimeError("noncanonical opaque ring word")
            yield poly

    acc = tuple(polys(accumulator))
    digits = ring.paired_digits(acc, ring.euclidean_digits)
    delta = ring.schoolbook(digits, tuple(polys(backing)))
    a, b = (
        tuple(
            (old + plus - minus) % ring.Q
            for old, plus, minus in zip(poly, rotated(product, shift), product, strict=True)
        )
        for poly, product in zip(acc, delta, strict=True)
    )
    extracted = (a[0], *((-x) % ring.Q for x in reversed(a[1:])), b[0])
    return struct.pack(f"<{2 * ring.N}Q", *a, *b), EXTRACTION.pack(*extracted)


def selected_pilot(client, directory, extraction, request, fault, deadline):
    if fault == "replay":
        done, errors = client.communicate(extraction * 2, timeout=max(0, deadline - monotonic()))
        if client.returncode != 1 or done or b"invalid opaque terminal length" not in errors:
            raise RuntimeError("selected client did not refuse duplicate issuance before sampling")
        raise SystemExit("verified selected pilot duplicate extraction refusal; zero row bytes")

    client.stdin.write(extraction)
    client.stdin.close()
    client.stdin = None
    binding = hashlib.sha256(selected.DOMAIN + request + extraction).digest()
    path = directory / "selected-packed"
    records = (read_exact(client.stdout, selected.RECORD.size, deadline) for _ in range(selected.COUNT))
    manifest = selected.stage(path, binding, extraction, records, corrupt=fault == "late")
    with selectors.DefaultSelector() as ready:
        ready.register(client.stdout, selectors.EVENT_READ)
        if not ready.select(max(0, deadline - monotonic())):
            raise TimeoutError("selected row client did not close its row stream")
        if os.read(client.stdout.fileno(), 1):
            raise RuntimeError("extra selected row stream bytes")
    done, errors = client.communicate(timeout=max(0, deadline - monotonic()))
    if client.returncode or done or errors:
        raise RuntimeError("selected row client did not retire after exact issuance")

    if fault == "set":
        manifest = replace(manifest, ordinals=(manifest.ordinals[1], *manifest.ordinals[1:]))
        try:
            selected.verify(path, binding, extraction, manifest)
        except ValueError as error:
            if str(error) == "selected row manifest mismatch" and path.exists():
                raise SystemExit("verified selected pilot duplicate ordinal refusal before backing access") from None
            raise
        raise RuntimeError("selected row manifest unexpectedly accepted")

    try:
        count = selected.verify(path, binding, extraction, manifest)
    except selected.RowMismatch as error:
        if fault == "late" and error.verified == selected.COUNT - 1 and error.ordinal == manifest.ordinals[-1]:
            raise SystemExit(f"verified {error}; no ciphertext return") from None
        raise
    if fault:
        raise RuntimeError("selected row fault unexpectedly accepted")
    return count


def selected_return(client, directory, extraction, request, fault, deadline):
    issue = b"I" + extraction
    if fault == "replay":
        done, errors = client.communicate(issue * 2 + b"\n", timeout=max(0, deadline - monotonic()))
        if client.returncode != 1 or done or b"invalid opaque terminal length" not in errors:
            raise RuntimeError("selected return client did not refuse replay before issuance")
        raise SystemExit("verified selected return replay refusal; zero row bytes")

    client.stdin.write(issue + b"\n")
    client.stdin.flush()
    binding = hashlib.sha256(selected.RETURN_DOMAIN + request + extraction).digest()
    path = directory / "selected-packed"
    oracle = selected.ReturnOracle(extraction)
    count = len(oracle.ordinals)
    records = (read_exact(client.stdout, selected.RECORD.size, deadline) for _ in range(count))
    manifest = selected.stage(path, binding, extraction, records, corrupt=fault == "late", oracle=oracle)
    if read_exact(client.stdout, 7, deadline) != b"issued\n":
        raise RuntimeError("invalid selected return issuance boundary")
    if fault == "set":
        manifest = replace(manifest, ordinals=(manifest.ordinals[1], *manifest.ordinals[1:]))

    refusal = None
    try:
        words = selected.verify(path, binding, extraction, manifest, oracle)
    except selected.RowMismatch as error:
        last = tuple(selected.consumption_order(extraction))[-1]
        if fault != "late" or error.verified != count - 1 or error.ordinal != last:
            raise
        refusal = f"verified selected return {error}"
    except ValueError as error:
        if fault != "set" or str(error) != "selected row manifest mismatch" or not path.exists():
            raise
        refusal = "verified selected return duplicate ordinal refusal before backing access"
    if fault and refusal is None:
        raise RuntimeError("selected return fault unexpectedly accepted")
    if refusal:
        done, errors = client.communicate(timeout=max(0, deadline - monotonic()))
        if client.returncode or done or errors:
            raise RuntimeError("selected return client did not retire without opening")
        raise SystemExit(f"{refusal}; no terminal output")

    terminal = struct.pack(f"<{selected.LAYOUT.width}Q", *words)
    done, errors = client.communicate(b"T" + terminal, timeout=max(0, deadline - monotonic()))
    if client.returncode or done != b"checked\n" or errors:
        raise RuntimeError(f"selected return private terminal check failed: {errors.decode(errors='replace')}")
    return count


def run(native, rotation, directory, late, pilot=False, fault=None, full=False):
    slot = 1
    binding = secrets.token_hex(32)
    deadline = monotonic() + 180
    client_mode = "--opaque-branch-client"
    if pilot:
        client_mode = "--selected-row-client"
    if full:
        client_mode = "--selected-return-client"
    command = [native, client_mode, directory, str(slot), binding]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as client:
        try:
            if read_exact(client.stdout, 6, deadline) != b"ready\n":
                raise RuntimeError("invalid opaque client readiness")
            bundle, source = forward.bundle_size_and_source(directory)
            export = subprocess.run(
                [native, "--forward-evaluator", directory, str(slot), binding, source],
                check=True, capture_output=True, timeout=max(0, deadline - monotonic()),
            ).stdout
            header = forward.response_header(slot, binding.encode(), source.encode())
            if len(export) != len(header) + forward.PAYLOAD_BYTES or not export.startswith(header):
                raise RuntimeError("invalid opaque forward export")
            mask = struct.unpack_from("<Q", export, len(header))[0]
            shift = -mask % GRID
            if not shift:
                raise RuntimeError("zero opaque branch shift")
            client.stdin.write(source.encode() + b"\n" + export)
            client.stdin.flush()
            acc = read_exact(client.stdout, PAIR, deadline)
            backing = read_exact(client.stdout, ROWS * PAIR, deadline)
            request = rotation_request(export, shift, acc, backing)

            path = directory / "opaque-rotation"
            with path.open("xb") as output:
                if late:
                    output.write(backing[:-1] + bytes([backing[-1] ^ 1]))
                else:
                    output.write(backing)
            path.chmod(0o400)
            result = subprocess.run(
                [rotation, "--opaque-branch-test", path], input=request,
                capture_output=True, timeout=max(0, deadline - monotonic()),
            )
            if late:
                if result.returncode != 1 or result.stdout or b"rotation row 3 digest mismatch" not in result.stderr:
                    raise RuntimeError("opaque rotation did not refuse at row 3 with empty stdout")
                done, errors = client.communicate(timeout=max(0, deadline - monotonic()))
                if client.returncode or done or errors:
                    raise RuntimeError("opaque client did not retire without opening")
                raise SystemExit("verified opaque late-row refusal: ordinal 3 after 3 verified reads; no terminal output")

            if result.returncode:
                raise RuntimeError(f"opaque rotation failed: {result.stderr.decode(errors='replace')}")
            accumulator, extracted = reference(acc, backing, shift)
            if result.stdout != struct.pack("<2Q", ROWS, len(backing)) + accumulator + extracted:
                raise RuntimeError("opaque rotation word or read-count mismatch")
            if pilot:
                path.unlink()
                return bundle, selected_pilot(client, directory, extracted, request, fault, deadline)
            if full:
                path.unlink()
                return bundle, selected_return(client, directory, extracted, request, fault, deadline)
            # Client sees only the terminal extraction, after exact oracle acceptance.
            done, errors = client.communicate(extracted, timeout=max(0, deadline - monotonic()))
            if client.returncode or done != b"checked\n" or errors:
                raise RuntimeError(f"opaque client terminal check failed: {errors.decode(errors='replace')}")
            return bundle
        finally:
            if client.poll() is None:
                client.kill()
                client.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--rotation", type=Path, required=True)
    parser.add_argument("--late-row", action="store_true")
    parser.add_argument("--selected-pilot", action="store_true")
    parser.add_argument("--pilot-fault", choices=("late", "set", "replay"))
    parser.add_argument("--selected-return", action="store_true")
    parser.add_argument("--return-fault", choices=("late", "set", "replay"))
    args = parser.parse_args()
    if (args.pilot_fault and not args.selected_pilot) or (args.selected_pilot and args.late_row):
        parser.error("use --pilot-fault only with --selected-pilot, separately from --late-row")
    if (args.return_fault and not args.selected_return) or (
        args.selected_return and (args.selected_pilot or args.late_row)
    ):
        parser.error("use --return-fault only with --selected-return, separately from other modes")
    with tempfile.TemporaryDirectory(prefix="rosetta-opaque-branch.", dir=Path("target").resolve()) as tmp:
        bundle = run(args.native.resolve(), args.rotation.resolve(), Path(tmp), args.late_row,
                     args.selected_pilot, args.pilot_fault or args.return_fault, args.selected_return)
    if args.selected_return:
        bundle, count = bundle
        print(f"selected return passed: {count} rows / {count * selected.LAYOUT.row_bytes} B; "
              f"1306 exact Q25 words, private terminal bound; forward bundle {bundle} B")
        return
    if args.selected_pilot:
        bundle, count = bundle
        print(f"selected row pilot passed: {count} rows / {count * selected.LAYOUT.row_bytes} B; "
              f"forward bundle {bundle} B; no ciphertext return")
        return
    print(f"opaque branch passed: 4 rows / {ROWS * PAIR} B, 4096 accumulator words, "
          f"2049 extraction words, private noise bound; forward bundle {bundle} B")


if __name__ == "__main__":
    main()
