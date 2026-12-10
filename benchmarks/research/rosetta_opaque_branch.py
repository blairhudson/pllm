"""Generated Q25 ingress and bounded opaque CGGI rotation controls."""

import argparse
import hashlib
import os
import secrets
import selectors
import struct
import subprocess
import sys
import tempfile
import zlib
from dataclasses import replace
from pathlib import Path
from time import monotonic

from benchmarks.research import cggi_external_product_fixture as ring
from benchmarks.research import rosetta_forward_export as forward
from benchmarks.research import rosetta_selected_rows as selected
from benchmarks.research.cggi_rotation_fixture import rotated

DOMAIN = b"pllm/cggi-opaque-positive-branch/v1\0"
TWO_SIGN_DOMAIN = b"pllm/cggi-opaque-two-sign-branch/v1\0"
BATCH_DOMAIN = b"pllm/cggi-opaque-two-sign-32/v1\0"
FULL_BATCH_DOMAIN = b"pllm/cggi-opaque-two-sign-1305/v1\0"
BATCH_COORDINATES = 32
FULL_BATCH_COORDINATES = forward.PAYLOAD_BYTES // 8 - 1
BATCH_TIMEOUT = 180
COMPOSED_RETURN_DOMAIN = b"pllm/cggi-full-rotation-selected-return/v1\0"
PAIR = 2 * ring.N * 8
ROWS = 4
EXTRACTION = struct.Struct(f"<{ring.N + 1}Q")
GRID = 2 * ring.N


def read_exact(stream, size, deadline):
    data = bytearray()
    with selectors.DefaultSelector() as ready:
        ready.register(stream, selectors.EVENT_READ)
        while len(data) != size:
            remaining = deadline - monotonic()
            if remaining <= 0 or not ready.select(remaining):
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


def polys(data):
    for poly in struct.iter_unpack(f"<{ring.N}Q", data):
        if max(poly) >= ring.Q:
            raise RuntimeError("noncanonical opaque ring word")
        yield poly


def reference_step(acc, matrices, branches, product):
    digits = ring.paired_digits(acc, ring.euclidean_digits)
    deltas = (product(digits, matrix) for matrix in matrices)
    return apply_rotation_deltas(acc, deltas, branches)


def transformed_step(acc, matrices, branches):
    digits = ring.paired_digits(acc, ring.euclidean_digits)
    spectra = tuple(map(ring.transform, digits))
    deltas = (ring.ntt_product_from_spectra(spectra, matrix) for matrix in matrices)
    return apply_rotation_deltas(acc, deltas, branches)


def apply_rotation_deltas(acc, deltas, branches):
    for delta, signed_shift in zip(deltas, branches, strict=True):
        acc = tuple(
            tuple(
                (old + moved - product) % ring.Q
                for old, moved, product in zip(poly, rotated(delta_poly, signed_shift), delta_poly, strict=True)
            )
            for poly, delta_poly in zip(acc, delta, strict=True)
        )
    return acc


def encode_extraction(acc):
    a, b = acc
    extracted = (a[0], *((-x) % ring.Q for x in reversed(a[1:])), b[0])
    return struct.pack(f"<{2 * ring.N}Q", *a, *b), EXTRACTION.pack(*extracted)


def reference(accumulator, backing, shift, two_sign=False):
    branches = (shift, -shift) if two_sign else (shift,)
    matrices = (tuple(polys(backing[i:i + ROWS * PAIR])) for i in range(0, len(backing), ROWS * PAIR))
    return encode_extraction(reference_step(tuple(polys(accumulator)), matrices, branches, ring.schoolbook))


def batch_reference(accumulator, shifts, path, deadline):
    acc = tuple(polys(accumulator))
    with path.open("rb") as backing:
        for index, shift in enumerate(shifts):
            if monotonic() >= deadline:
                raise TimeoutError("rotation batch oracle timed out")
            matrices = (tuple(polys(backing.read(ROWS * PAIR))) for _ in range(2))
            branches = (shift, -shift)
            if index in (0, len(shifts) - 1):
                pair = tuple(matrices)
                actual = transformed_step(acc, pair, branches)
                if actual != reference_step(acc, pair, branches, ring.schoolbook):
                    raise AssertionError(f"rotation batch schoolbook mismatch at coordinate {index}")
                acc = actual
            else:
                acc = transformed_step(acc, matrices, branches)
        if backing.read(1):
            raise RuntimeError("overlong rotation batch backing")
    return encode_extraction(acc)


def verifier_crc(ordinal_bytes, row):
    return zlib.crc32(row, zlib.crc32(ordinal_bytes))


def check_crt_checkpoints(initial, shifts, transcript, read_coordinate, deadline):
    if len(transcript) != 3 * PAIR + EXTRACTION.size:
        raise RuntimeError("wrong CRT transcript size")
    first, last_input, last = (transcript[i:i + PAIR] for i in range(0, 3 * PAIR, PAIR))
    endpoints = ((0, initial, first), (len(shifts) - 1, tuple(polys(last_input)), last))
    for index, before, after in endpoints:
        if monotonic() >= deadline:
            raise TimeoutError("CRT checkpoint deadline exceeded")
        shift = shifts[index]
        expected, extraction = encode_extraction(
            reference_step(before, read_coordinate(index), (shift, -shift), ring.schoolbook)
        )
        if expected != after:
            raise RuntimeError(f"CRT schoolbook state {index} mismatch")
    if extraction != transcript[3 * PAIR:]:
        raise RuntimeError("CRT schoolbook extraction mismatch")
    return last, extraction


def crt_batch_reference(verifier, path, accumulator, shifts, tags, fault, deadline):
    coordinates = len(shifts)
    if coordinates != FULL_BATCH_COORDINATES or len(tags) != 8 * coordinates * 4:
        raise RuntimeError("wrong CRT backing geometry")
    start = monotonic()
    header_count = coordinates + int(fault == "malformed")
    header = struct.pack("<8sQQQ", b"RCRTBK\x01\0", ring.N, ring.Q, header_count)
    if fault == "late-crc":
        tags = tags[:-1] + bytes([tags[-1] ^ 1])
    ingress = header + struct.pack(f"<{coordinates}Q", *shifts) + accumulator + tags
    result = subprocess.run(
        [verifier, "--backing", path], input=ingress, capture_output=True,
        timeout=max(0, deadline - monotonic()),
    )
    verifier_time = monotonic() - start
    print(f"CRT handoff {len(ingress)} B; comparator incl I/O {verifier_time:.3f} s; "
          f"CRT transcript {len(result.stdout)} B", file=sys.stderr)
    if fault:
        expected = b"wrong geometry\n" if fault == "malformed" else b"CRC mismatch at row 10439\n"
        if (result.returncode, result.stdout, result.stderr) != (1, b"", expected):
            raise RuntimeError("CRT verifier fault did not refuse with the expected diagnostic and empty stdout")
        raise SystemExit(f"verified CRT {fault} refusal: {expected.decode().strip()}; no KSK issuance, output or opening")
    if result.returncode or result.stderr:
        raise RuntimeError(f"CRT verifier failed: {result.stderr.decode(errors='replace')}")
    start = monotonic()
    with path.open("rb") as backing:
        def read_coordinate(index):
            backing.seek(index * 2 * ROWS * PAIR)
            matrices = []
            for ordinal in range(index * 2 * ROWS, (index + 1) * 2 * ROWS):
                row = backing.read(PAIR)
                tag, = struct.unpack_from("<I", tags, ordinal * 4)
                if len(row) != PAIR or verifier_crc(struct.pack("<Q", ordinal), row) != tag:
                    raise RuntimeError(f"CRT endpoint row {ordinal} CRC mismatch")
                if ordinal % ROWS == 0:
                    matrices.append([])
                matrices[-1].extend(polys(row))
            return matrices

        expected = check_crt_checkpoints(tuple(polys(accumulator)), shifts, result.stdout, read_coordinate, deadline)
    print(f"endpoint schoolbook incl reads {monotonic() - start:.3f} s; "
          f"shared backing CRT {coordinates * 2 * ROWS * PAIR} B + endpoints {4 * ROWS * PAIR} B",
          file=sys.stderr)
    return expected


def stage_batch(client, path, export, shift_words, accumulator, corrupt, deadline, coordinates=BATCH_COORDINATES,
                *, verifier_tags=None):
    domain = FULL_BATCH_DOMAIN if coordinates == FULL_BATCH_COORDINATES else BATCH_DOMAIN
    descriptor = hashlib.sha256(domain + export).digest()
    binding = hashlib.sha256(domain + descriptor + shift_words + accumulator).digest()
    count = coordinates * 2 * ROWS
    tags = bytearray()
    backing_time = 0.0
    with path.open("xb", buffering=0) as output:
        for ordinal in range(count):
            row = read_exact(client.stdout, PAIR, deadline)
            start = monotonic()
            ordinal_bytes = struct.pack("<Q", ordinal)
            tags.extend(hashlib.sha256(domain + binding + ordinal_bytes + row).digest())
            if verifier_tags is not None:
                verifier_tags.extend(struct.pack("<I", verifier_crc(ordinal_bytes, row)))
            if corrupt and ordinal == count - 1:
                row = row[:-1] + bytes([row[-1] ^ 1])
            if output.write(row) != PAIR:
                raise OSError("short batch backing write")
            backing_time += monotonic() - start
    path.chmod(0o400)
    return shift_words + descriptor + accumulator + tags, backing_time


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


def selected_return(client, directory, extraction, request, fault, deadline, *, opaque=False, epoch_header=None):
    issue = b"I" + (epoch_header or b"") + extraction
    if fault == "replay":
        done, errors = client.communicate(issue * 2 + b"\n", timeout=max(0, deadline - monotonic()))
        if client.returncode != 1 or done or b"invalid opaque terminal length" not in errors:
            raise RuntimeError("selected return client did not refuse replay before issuance")
        raise SystemExit("verified selected return replay refusal; zero row bytes")

    start = monotonic()
    if epoch_header is None:
        client.stdin.write(issue + b"\n")
        client.stdin.flush()
    else:
        write_guarded(client.stdin, issue + b"\n", deadline)
    binding = hashlib.sha256(selected.RETURN_DOMAIN + request + extraction).digest()
    path = directory / "selected-packed"
    oracle = selected.ReturnOracle(extraction)
    count = len(oracle.ordinals)
    records = (read_exact(client.stdout, selected.RECORD.size, deadline) for _ in range(count))
    manifest = selected.stage(path, binding, extraction, records, corrupt=fault == "late", oracle=oracle)
    if read_exact(client.stdout, 7, deadline) != b"issued\n":
        raise RuntimeError("invalid selected return issuance boundary")
    if opaque:
        info = path.stat()
        staging = monotonic() - start
        start = monotonic()
        if epoch_header is None:
            retire_client(client, deadline)
        elif read_exact(client.stdout, 13, deadline) != b"ring retired\n":
            raise RuntimeError("guarded ring owner did not retire after issuance")
        retirement = monotonic() - start
        start = monotonic()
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
    if epoch_header is not None:
        if path.exists():
            raise RuntimeError("guarded KSK backing did not retire")
        return count, refusal, None if refusal else words, info.st_blocks * 512
    if opaque:
        verification = monotonic() - start
        authenticated = count - int(refusal is not None)
        sizes = (f"{count} issued KSK rows; {count * selected.RECORD.size + 7} B client pipe including marker; "
                 f"{info.st_size} B logical/{info.st_blocks * 512} B allocated KSK backing; "
                 f"{count * 36} B ordinal/tag payload; positioned KSK reads {authenticated} authenticated, "
                 f"{info.st_size} B fetched")
        timings = (f"KSK issuance/staging {staging:.3f} s; owner retirement {retirement:.3f} s; "
                   f"KSK verification {verification:.3f} s")
        return count, refusal, timings, sizes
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


def write_guarded(stream, data, deadline):
    """Bound writes as well as reads on the persistent owner pipe."""
    with selectors.DefaultSelector() as ready:
        fd = stream.fileno()
        os.set_blocking(fd, False)
        ready.register(fd, selectors.EVENT_WRITE)
        pending = memoryview(data)
        while pending:
            remaining = deadline - monotonic()
            if remaining <= 0 or not ready.select(remaining):
                raise TimeoutError("guarded owner write timed out")
            try:
                pending = pending[os.write(fd, pending):]
            except BlockingIOError:
                continue


def send_export(client, native, directory, slot, binding, deadline):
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
    return bundle, source, export, len(header)


def handoff(client, source, export):
    client.stdin.write(source.encode() + b"\n" + export)
    client.stdin.flush()


def retire_client(client, deadline):
    done, errors = client.communicate(timeout=max(0, deadline - monotonic()))
    if client.returncode or done or errors:
        raise RuntimeError("opaque client did not retire without opening")


def full_batch_wall_quote():
    # Use the 32-coordinate native timing and the dense Python calibration
    # in the probe README. Keep fixed schoolbook work out of the lane slope.
    scale = FULL_BATCH_COORDINATES / BATCH_COORDINATES
    fixed_setup_and_cleanup = 4.0
    schoolbook = 11.0
    transform_per_batch = 2.5
    staging_and_evaluator_per_batch = 1.5 * (0.043 + 0.426)
    return fixed_setup_and_cleanup + schoolbook + scale * (
        transform_per_batch + staging_and_evaluator_per_batch
    )


def full_return_wall_quote(use_crt=False):
    if use_crt:
        # Measured non-oracle time from the opaque return plus standalone
        # CRT handoff/oracle and a separate integration allowance.
        return 1.25 * (112.97 - 82.635 + 15.822 + 5)
    # bd6297e5 full rotation + c52f8785 two-sign same-key return, with
    # duplicate setup left charged and 25% margin.
    return 1.25 * (96.16 + 26.28)


def run_batch(native, rotation, directory, corrupt, deadline, coordinates=BATCH_COORDINATES, *,
              same_key=False, verifier=None, verifier_fault=None):
    slot = 1
    binding = secrets.token_hex(32)
    full = coordinates == FULL_BATCH_COORDINATES
    client_mode = "--full-rotation-batch-client" if full else "--rotation-batch-client"
    if same_key:
        client_mode = "--full-rotation-return-client"
    rotation_mode = "--opaque-full-rotation-batch-test" if full else "--opaque-rotation-batch-test"
    command = [native, client_mode, directory, str(slot), binding]
    path = directory / "opaque-rotation"
    setup_start = monotonic()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as client:
        try:
            bundle, source, export, offset = send_export(client, native, directory, slot, binding, deadline)
            shifts = tuple(-mask % GRID for mask in struct.unpack_from(f"<{coordinates}Q", export, offset))
            shift_words = struct.pack(f"<{coordinates}Q", *shifts)
            start = monotonic()
            setup_time = start - setup_start
            handoff(client, source, export)
            accumulator = read_exact(client.stdout, PAIR, deadline)
            verifier_tags = bytearray() if verifier is not None else None
            request, backing_time = stage_batch(client, path, export, shift_words, accumulator,
                                                corrupt and not same_key,
                                                deadline, coordinates, verifier_tags=verifier_tags)
            sampling_ns, = struct.unpack("<Q", read_exact(client.stdout, 8, deadline))
            stage_time = monotonic() - start
            retire_time = None
            if not same_key:
                start = monotonic()
                retire_client(client, deadline)
                retire_time = monotonic() - start
            count = coordinates * 2 * ROWS
            info = path.stat()
            bundle_allocated = sum(entry.stat().st_blocks * 512 for entry in directory.iterdir() if entry != path)
            evaluator_time, oracle_time, extraction = evaluate_batch(
                rotation, rotation_mode, path, count, info.st_size, request, accumulator, shifts,
                corrupt and not same_key, deadline, verifier=verifier, verifier_tags=verifier_tags,
                verifier_fault=verifier_fault,
            )
            if same_key:
                start = monotonic()
                path.unlink()
                backing_retirement = monotonic() - start
                returned = selected_return(
                    client, directory, extraction, COMPOSED_RETURN_DOMAIN + request,
                    "late" if corrupt else None, deadline, opaque=True,
                )
        finally:
            if client.poll() is None:
                client.kill()
                client.wait()

    timings = (
        f"setup {setup_time:.3f} s; sampler {sampling_ns / 1e9:.3f} s; "
        f"backing hash/write {backing_time:.3f} s; overlapped staging {stage_time:.3f} s; "
        f"client retirement {'after issuance' if retire_time is None else f'{retire_time:.3f} s'}; "
        f"evaluator {evaluator_time:.3f} s; oracle {'skipped' if oracle_time is None else f'{oracle_time:.3f} s'}"
    )
    sizes = (
        f"export {len(export)} B; client ring and timing pipe {PAIR + info.st_size + 8} B; "
        f"bundle {bundle} B logical/{bundle_allocated} B allocated; "
        f"rotation backing {info.st_size} B logical/{info.st_blocks * 512} B allocated; "
        f"row tags {count * 32} B; positioned reads {count - int(corrupt and not same_key)} authenticated, "
        f"{count * PAIR} B fetched"
    )
    if same_key:
        return timings, sizes, backing_retirement, returned
    return timings, sizes


def evaluate_batch(rotation, rotation_mode, path, count, size, request, accumulator, shifts, corrupt, deadline, *,
                   verifier=None, verifier_tags=None, verifier_fault=None):
    if size != count * PAIR:
        raise RuntimeError("wrong staged rotation batch size")
    start = monotonic()
    result = subprocess.run(
        [rotation, rotation_mode, path], input=request,
        capture_output=True, timeout=max(0, deadline - monotonic()),
    )
    evaluator_time = monotonic() - start
    oracle_time = None
    extraction = None
    if corrupt:
        last = count - 1
        if result.returncode != 1 or result.stdout or f"rotation row {last} digest mismatch".encode() not in result.stderr:
            raise RuntimeError(f"rotation batch did not refuse at row {last} with empty stdout")
    else:
        if result.returncode or result.stderr:
            raise RuntimeError(f"rotation batch evaluator failed: {result.stderr.decode(errors='replace')}")
        start = monotonic()
        if verifier is None:
            expected, extraction = batch_reference(accumulator, shifts, path, deadline)
        else:
            expected, extraction = crt_batch_reference(
                verifier, path, accumulator, shifts, verifier_tags, verifier_fault, deadline
            )
        if monotonic() >= deadline:
            raise TimeoutError("rotation batch deadline exceeded")
        oracle_time = monotonic() - start
        if result.stdout != struct.pack("<2Q", count, size) + expected + extraction:
            raise RuntimeError("rotation batch word or read-count mismatch")
    return evaluator_time, oracle_time, extraction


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
            bundle, source, export, offset = send_export(client, native, directory, slot, binding, deadline)
            mask = struct.unpack_from("<Q", export, offset)[0]
            shift = -mask % GRID
            if not shift:
                raise RuntimeError("zero opaque branch shift")
            handoff(client, source, export)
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
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument("--rotation-batch", action="store_true")
    batch.add_argument("--full-rotation-batch", action="store_true")
    batch.add_argument("--full-rotation-return", action="store_true")
    parser.add_argument("--late-ksk", action="store_true")
    parser.add_argument("--crt-verifier", type=Path, help="independent CRT executable for the full opaque return")
    parser.add_argument("--crt-fault", choices=("malformed", "late-crc"))
    parser.add_argument("--return-fault", choices=("late", "set", "replay", "brk"))
    args = parser.parse_args()
    if args.late_ksk and not args.full_rotation_return:
        parser.error("--late-ksk requires --full-rotation-return")
    if args.crt_verifier and not args.full_rotation_return:
        parser.error("--crt-verifier requires --full-rotation-return")
    if args.crt_fault and (not args.crt_verifier or args.late_ksk):
        parser.error("--crt-fault requires --crt-verifier and cannot be combined with --late-ksk")
    if args.public_signed_effects:
        if any((args.native, args.late_row, args.selected_pilot, args.pilot_fault,
                args.selected_return, args.two_sign, args.return_fault, args.rotation_batch, args.full_rotation_batch,
                args.full_rotation_return)):
            parser.error("--public-signed-effects only accepts optional --rotation")
        public_signed_effects(args.rotation.resolve() if args.rotation else None)
        return
    if not args.native or not args.rotation:
        parser.error("--native and --rotation are required outside the public signed-effect control")
    if args.rotation_batch or args.full_rotation_batch or args.full_rotation_return:
        if any((args.selected_pilot, args.pilot_fault, args.selected_return, args.two_sign, args.return_fault)):
            parser.error("rotation batch and composed return modes cannot be combined with partial selected modes")
        if args.full_rotation_return and args.late_row:
            parser.error("--full-rotation-return uses --late-ksk, not --late-row")
        if not args.rotation_batch:
            quote = full_return_wall_quote(bool(args.crt_verifier)) if args.full_rotation_return else full_batch_wall_quote()
            if quote >= BATCH_TIMEOUT:
                mode = "full rotation return" if args.full_rotation_return else "full rotation batch"
                raise SystemExit(f"{mode} preflight refused: positive-arm estimate {quote:.2f} s "
                                 f"exceeds {BATCH_TIMEOUT} s cap")
        coordinates = BATCH_COORDINATES if args.rotation_batch else FULL_BATCH_COORDINATES
        count = coordinates * 2 * ROWS
        deadline = monotonic() + BATCH_TIMEOUT
        with tempfile.TemporaryDirectory(prefix="rosetta-opaque-branch.", dir=Path("target").resolve()) as tmp:
            report = run_batch(args.native.resolve(), args.rotation.resolve(), Path(tmp),
                               args.late_row or args.late_ksk, deadline, coordinates,
                                same_key=args.full_rotation_return,
                                verifier=args.crt_verifier.resolve() if args.crt_verifier else None,
                                verifier_fault=args.crt_fault)
            cleanup_start = monotonic()
        if monotonic() >= deadline:
            raise TimeoutError("rotation batch cleanup exceeded deadline")
        print(report[0], file=sys.stderr)
        print(report[1], file=sys.stderr)
        print(f"fixture cleanup {monotonic() - cleanup_start:.3f} s", file=sys.stderr)
        if args.full_rotation_return:
            _, _, backing_retirement, (ksk_count, refusal, ksk_timings, ksk_sizes) = report
            print(f"rotation backing retirement {backing_retirement:.3f} s; {ksk_timings}", file=sys.stderr)
            print(ksk_sizes, file=sys.stderr)
            if refusal:
                raise SystemExit(f"{refusal}; no terminal output or opening")
            print(f"opaque full rotation return passed: {count} rotation rows, 4096 exact accumulator and "
                  f"2049 extraction words, {ksk_count} selected rows, 1306 exact Q25 words; no opening or output ciphertext")
            return
        if args.late_row:
            last = count - 1
            raise SystemExit(f"verified rotation batch late-row refusal: ordinal {last} after {last} verified reads; "
                             "no output or opening")
        print(f"rotation batch passed: {coordinates} coordinates, {count} rows, 4096 exact accumulator and "
              "2049 extraction words; no return or opening")
        return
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
