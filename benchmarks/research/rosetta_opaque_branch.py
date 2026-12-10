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
TWO_SIGN_DOMAIN = b"pllm/cggi-opaque-two-sign-branch/v1\0"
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


def rotation_request(frame, shift, accumulator, backing, two_sign=False):
    count = 2 * ROWS if two_sign else ROWS
    domain = TWO_SIGN_DOMAIN if two_sign else DOMAIN
    if not 0 < shift < GRID or len(accumulator) != PAIR or len(backing) != count * PAIR:
        raise RuntimeError("invalid opaque rotation geometry")
    # Trusted launcher seals the client pipe bytes before the backing is published.
    # The forward frame identifies the epoch/key and includes the source hash.
    shift_word = struct.pack("<Q", shift)
    descriptor = hashlib.sha256(domain + frame).digest()
    binding = hashlib.sha256(domain + descriptor + shift_word + accumulator).digest()
    tags = b"".join(
        hashlib.sha256(domain + binding + struct.pack("<Q", i) + backing[i * PAIR:(i + 1) * PAIR]).digest()
        for i in range(count)
    )
    return shift_word + descriptor + accumulator + tags


def reference(accumulator, backing, shift, two_sign=False):
    def polys(data):
        for poly in struct.iter_unpack(f"<{ring.N}Q", data):
            if max(poly) >= ring.Q:
                raise RuntimeError("noncanonical opaque ring word")
            yield poly

    acc = tuple(polys(accumulator))
    digits = ring.paired_digits(acc, ring.euclidean_digits)
    branches = (shift, -shift) if two_sign else (shift,)
    for index, signed_shift in enumerate(branches):
        start = index * ROWS * PAIR
        delta = ring.schoolbook(digits, tuple(polys(backing[start:start + ROWS * PAIR])))
        acc = tuple(
            tuple(
                (old + moved - product) % ring.Q
                for old, moved, product in zip(poly, rotated(delta_poly, signed_shift), delta_poly, strict=True)
            )
            for poly, delta_poly in zip(acc, delta, strict=True)
        )
    a, b = acc
    extracted = (a[0], *((-x) % ring.Q for x in reversed(a[1:])), b[0])
    return struct.pack(f"<{2 * ring.N}Q", *a, *b), EXTRACTION.pack(*extracted)


def public_signed_effects(rotation=None):
    """Public exact gadget diagonals, with impulses crossing the negacyclic seam."""
    pack = struct.Struct(f"<{ring.N}Q").pack
    polys = tuple(tuple(values.get(i, 0) for i in range(ring.N)) for values in (
        {0: ring.G, ring.N - 1: 3 * ring.G},
        {1: 5 * ring.G, ring.N - 2: ring.G**2},
    ))
    accumulator = b"".join(pack(*poly) for poly in polys)
    zero = pack(*([0] * ring.N))
    identity = b"".join(
        pack(power, *([0] * (ring.N - 1))) if row % 2 == lane else zero
        for row, power in enumerate((ring.G, ring.G, ring.G**2, ring.G**2))
        for lane in range(2)
    )
    shift = ring.N + 3
    for positive, negative in ((True, False), (False, True), (False, False), (True, True)):
        backing = b"".join(identity if active else bytes(ROWS * PAIR) for active in (positive, negative))
        actual, extracted = reference(accumulator, backing, shift, True)
        expected = tuple(tuple(
            (word + positive * (plus - word) + negative * (minus - word)) % ring.Q
            for word, plus, minus in zip(poly, rotated(poly, shift), rotated(poly, -shift), strict=True)
        ) for poly in polys)
        a, b = expected
        words = (a[0], *((-a[ring.N - i]) % ring.Q for i in range(1, ring.N)), b[0])
        if (actual, extracted) != (pack(*a) + pack(*b), EXTRACTION.pack(*words)):
            raise AssertionError("public two-sign effect mismatch")
        if positive and not negative and reference(accumulator, backing[:ROWS * PAIR], shift) != (actual, extracted):
            raise AssertionError("one-sign reference parity mismatch")
        if rotation is not None:
            with tempfile.TemporaryDirectory(prefix="rosetta-signed-public.", dir=Path("target").resolve()) as tmp:
                modes = (True, False) if positive and not negative else (True,)
                for two_sign in modes:
                    count = 2 * ROWS if two_sign else ROWS
                    rows = backing[:count * PAIR]
                    path = Path(tmp) / f"rotation-{count}.rows"
                    path.write_bytes(rows)
                    path.chmod(0o400)
                    mode = "--opaque-two-sign-test" if two_sign else "--opaque-branch-test"
                    request = rotation_request(b"public signed effect", shift, accumulator, rows, two_sign)
                    result = subprocess.run([rotation, mode, path], input=request,
                                            capture_output=True, check=True, timeout=180)
                    if result.stderr or result.stdout != struct.pack("<2Q", count, len(rows)) + actual + extracted:
                        raise AssertionError("native public signed effect mismatch")
    print("public signed effects passed: positive, negative, zero, and artificial simultaneous indicators")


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


def run(native, rotation, directory, late, pilot=False, fault=None, full=False, two_sign=False):
    slot = 1
    binding = secrets.token_hex(32)
    deadline = monotonic() + 180
    client_mode = "--opaque-branch-client"
    if pilot:
        client_mode = "--selected-row-client"
    if full:
        client_mode = "--two-sign-return-client" if two_sign else "--selected-return-client"
    rotation_mode = "--opaque-two-sign-test" if two_sign else "--opaque-branch-test"
    row_count = 2 * ROWS if two_sign else ROWS
    brk_fault = late or fault == "brk"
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
            backing = read_exact(client.stdout, row_count * PAIR, deadline)
            request = rotation_request(export, shift, acc, backing, two_sign)

            path = directory / "opaque-rotation"
            with path.open("xb") as output:
                if brk_fault:
                    output.write(backing[:-1] + bytes([backing[-1] ^ 1]))
                else:
                    output.write(backing)
            path.chmod(0o400)
            result = subprocess.run(
                [rotation, rotation_mode, path], input=request,
                capture_output=True, timeout=max(0, deadline - monotonic()),
            )
            if brk_fault:
                final = row_count - 1
                expected = f"rotation row {final} digest mismatch".encode()
                if result.returncode != 1 or result.stdout or expected not in result.stderr:
                    raise RuntimeError(f"opaque rotation did not refuse at row {final} with empty stdout")
                done, errors = client.communicate(timeout=max(0, deadline - monotonic()))
                if client.returncode or done or errors:
                    raise RuntimeError("opaque client did not retire without opening")
                raise SystemExit(f"verified opaque late-row refusal: ordinal {final} after {final} verified reads; "
                                 "no terminal output")

            if result.returncode:
                raise RuntimeError(f"opaque rotation failed: {result.stderr.decode(errors='replace')}")
            accumulator, extracted = reference(acc, backing, shift, two_sign)
            if result.stdout != struct.pack("<2Q", row_count, len(backing)) + accumulator + extracted:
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
    parser.add_argument("--native", type=Path)
    parser.add_argument("--rotation", type=Path)
    parser.add_argument("--public-signed-effects", action="store_true")
    parser.add_argument("--late-row", action="store_true")
    parser.add_argument("--selected-pilot", action="store_true")
    parser.add_argument("--pilot-fault", choices=("late", "set", "replay"))
    parser.add_argument("--selected-return", action="store_true")
    parser.add_argument("--two-sign", action="store_true")
    parser.add_argument("--return-fault", choices=("late", "set", "replay", "brk"))
    args = parser.parse_args()
    if args.public_signed_effects:
        if any((args.native, args.late_row, args.selected_pilot, args.pilot_fault,
                args.selected_return, args.two_sign, args.return_fault)):
            parser.error("--public-signed-effects only accepts optional --rotation")
        public_signed_effects(args.rotation.resolve() if args.rotation else None)
        return
    if not args.native or not args.rotation:
        parser.error("--native and --rotation are required outside the public signed-effect control")
    if (args.pilot_fault and not args.selected_pilot) or (args.selected_pilot and args.late_row):
        parser.error("use --pilot-fault only with --selected-pilot, separately from --late-row")
    if (args.return_fault and not args.selected_return) or (
        args.selected_return and (args.selected_pilot or args.late_row)
    ):
        parser.error("use --return-fault only with --selected-return, separately from other modes")
    if (args.two_sign and not args.selected_return) or (args.return_fault == "brk" and not args.two_sign):
        parser.error("--two-sign requires --selected-return; --return-fault brk requires --two-sign")
    with tempfile.TemporaryDirectory(prefix="rosetta-opaque-branch.", dir=Path("target").resolve()) as tmp:
        bundle = run(args.native.resolve(), args.rotation.resolve(), Path(tmp), args.late_row,
                     args.selected_pilot, args.pilot_fault or args.return_fault, args.selected_return, args.two_sign)
    if args.selected_return:
        bundle, count = bundle
        scope = "two-sign selected return" if args.two_sign else "selected return"
        print(f"{scope} passed: {count} rows / {count * selected.LAYOUT.row_bytes} B; "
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
