"""Generated opaque two-PBS gate with an opt-in private final diagnostic."""

import argparse
from contextlib import redirect_stderr
import hashlib
import os
from pathlib import Path
import re
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
from time import monotonic

from benchmarks.research import rosetta_guarded_q25 as guard
from benchmarks.research import rosetta_opaque_branch as opaque

DOMAIN = b"pllm/rosetta/generated-guarded-two-pbs/v1\0"
FRAME = struct.Struct(f"<{guard.FORWARD_WIDTH + 1}Q")
ROWS = 2 * opaque.ROWS * guard.FORWARD_WIDTH
ROTATION_BYTES = ROWS * opaque.PAIR
SWITCH_ROWS = 7 * guard.N
SWITCH_BYTES = SWITCH_ROWS * opaque.selected.LAYOUT.row_bytes
RSS_CAP = 3 << 30
# Charge both epochs even after unlink, rounding up from measured allocation
# amplification in the existing CRT packet. No cache reclamation credit.
CACHE_BYTES = 864 << 20
WALL_QUOTE = 1.25 * (2 * 42.806 + 12)
ACCURACY_PASS = "guarded generated terminal diagnostic passed (centered threshold: 833)"
ACCURACY_FAIL = "guarded generated terminal diagnostic refused"
ACCURACY_FAULTS = {
    name: f"guarded generated terminal diagnostic verified {name} refusal; no opening"
    for name in ("predecessor", "replay", "late-ksk", "terminal-frame", "terminal-replay")
}


def epoch_header(binding, epoch, predecessor, words):
    return (binding + (b"1f1" if epoch == 1 else b"2f2")
            + predecessor + FRAME.pack(*guard.canonical(words, FRAME.size // 8)))


def substitute_predecessor(header):
    offset = 64 + 3  # nonce and epoch/LUT identifier
    return header[:offset] + bytes([header[offset] ^ 1]) + header[offset + 1:]


def finish_owner(client, deadline):
    client.stdin.close()
    client.stdin = None
    return client.communicate(timeout=max(0, deadline - monotonic()))


def refuse_owner(client, deadline, expected):
    done, errors = finish_owner(client, deadline)
    if client.returncode != 1 or done or errors != expected + b"\n":
        raise RuntimeError(f"unexpected guarded owner refusal: {errors!r}")


def run_epoch(client, args, directory, deadline, header, words, previous, *, late, terminal=False):
    start = monotonic()
    shifts = tuple(-x % guard.GRID for x in guard.low12(words)[:-1])
    shift_words = struct.pack(f"<{guard.FORWARD_WIDTH}Q", *shifts)
    opaque.write_guarded(client.stdin, b"B" + header, deadline)
    accumulator = opaque.read_exact(client.stdout, opaque.PAIR, deadline)
    path = directory / "opaque-rotation"
    tags = bytearray()
    request, _ = opaque.stage_batch(
        client, path, DOMAIN + previous + header, shift_words, accumulator, False,
        deadline, guard.FORWARD_WIDTH, verifier_tags=tags,
    )
    sampling_ns, = struct.unpack("<Q", opaque.read_exact(client.stdout, 8, deadline))
    info = path.stat()
    if info.st_size != ROTATION_BYTES or info.st_blocks * 512 > CACHE_BYTES // 2:
        raise RuntimeError("guarded rotation backing exceeded its quote")
    evaluator_time, oracle_time, extraction = opaque.evaluate_batch(
        args.rotation, "--opaque-full-rotation-batch-test", path, ROWS, info.st_size, request,
        accumulator, shifts, False, deadline, verifier=args.crt_verifier, verifier_tags=tags,
    )
    # Both child processes have exited and all checkpoint readers have closed.
    path.unlink()
    request_id = hashlib.sha256(DOMAIN + request).digest() if terminal else b""
    count, refusal, returned, allocated = opaque.selected_return(
        client, directory, extraction, DOMAIN + request, "late" if late else None,
        deadline, opaque=True, epoch_header=header + request_id,
    )
    allocation = info.st_blocks * 512 + allocated
    if allocation > CACHE_BYTES // 2:
        raise RuntimeError("guarded epoch backing allocation exceeded cache charge")
    if monotonic() >= deadline:
        raise TimeoutError("guarded epoch deadline exceeded")
    print(f"rotation {ROWS} rows, {info.st_blocks * 512} B allocated; sampled in "
          f"{sampling_ns / 1e9:.3f} s; evaluator {evaluator_time:.3f} s; CRT {oracle_time:.3f} s; "
          f"KSK {count} rows, {allocated} B allocated; epoch {monotonic() - start:.3f} s; "
          f"rotation/extraction exact 4096+2049 words; "
          f"{'KSK refused' if refusal else 'return exact 1306 words'}",
          file=sys.stderr)
    if refusal:
        return refusal, None, None, None
    packed = FRAME.pack(*guard.canonical(returned, FRAME.size // 8))
    receipt = hashlib.sha256(DOMAIN + request + extraction + packed).digest()
    opaque.write_guarded(client.stdin, b"R" + header + request_id + packed, deadline)
    return None, packed, receipt, request_id


def finish_diagnostic(client, deadline, fault, first, second, request_id, expected):
    if fault == "terminal-frame":
        changed = bytes([expected[0] ^ 1]) + expected[1:]
        frame = b"D" + second + request_id + changed
        refusal = b"unverified guarded final ciphertext"
    elif fault == "terminal-replay":
        frame = b"D" + first + request_id + expected
        refusal = b"guarded epoch binding mismatch"
    else:
        frame = b"D" + second + request_id + expected
        refusal = None
    opaque.write_guarded(client.stdin, frame, deadline)
    if refusal:
        refuse_owner(client, deadline, refusal)
        return ACCURACY_FAULTS[fault]
    done, errors = finish_owner(client, deadline)
    if (client.returncode, done, errors) == (1, b"", b"guarded private accuracy refused\n"):
        return "guarded generated terminal diagnostic failed private threshold check"
    if client.returncode or done != b"checked\n" or errors:
        raise RuntimeError("guarded private diagnostic or owner retirement mismatch")
    return None


def compose(args, directory, deadline):
    binding = secrets.token_hex(32).encode()
    mode = "--guarded-accuracy-owner" if args.terminal_accuracy else "--guarded-owner"
    command = [args.native, mode, binding.decode()]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as client:
        try:
            if opaque.read_exact(client.stdout, 6, deadline) != b"ready\n":
                raise RuntimeError("missing private guarded ingress admission")
            words = guard.add_beta(guard.canonical(
                FRAME.unpack(opaque.read_exact(client.stdout, FRAME.size, deadline)), FRAME.size // 8,
            ))
            predecessor = bytes(FRAME.size)
            previous = bytes(32)
            first = epoch_header(binding, 1, predecessor, words)
            _, predecessor, previous, _ = run_epoch(
                client, args, directory, deadline, first, words, previous, late=False,
            )
            words = guard.subtract(words, FRAME.unpack(predecessor))
            second = epoch_header(binding, 2, predecessor, words)
            if args.fault in ("predecessor", "replay"):
                changed = substitute_predecessor(second) if args.fault == "predecessor" else first
                opaque.write_guarded(client.stdin, b"B" + changed, deadline)
                refuse_owner(client, deadline, b"guarded epoch binding mismatch")
                if args.terminal_accuracy:
                    return ACCURACY_FAULTS[args.fault]
                return f"verified epoch-2 {args.fault} refusal before sampling; no opening or publication"
            refusal, final_return, _, request_id = run_epoch(
                client, args, directory, deadline, second, words, previous,
                late=args.fault == "late-ksk", terminal=args.terminal_accuracy,
            )
            if refusal:
                refuse_owner(client, deadline, b"invalid guarded return opcode")
                if args.terminal_accuracy:
                    return ACCURACY_FAULTS["late-ksk"]
                return f"epoch-2 {refusal}; no opening or publication"
            expected = FRAME.pack(*guard.subtract(words, FRAME.unpack(final_return)))
            if args.terminal_accuracy:
                return finish_diagnostic(client, deadline, args.fault, first, second, request_id, expected)
            done, errors = finish_owner(client, deadline)
            if client.returncode or errors or done != expected:
                raise RuntimeError("guarded final words or owner retirement mismatch")
        finally:
            if client.poll() is None:
                client.kill()
                client.wait()
    return None


def preflight():
    vm = subprocess.check_output(["vm_stat"], text=True)
    pages = sum(int(re.search(rf"^{name}:\s+(\d+)\.", vm, re.M)[1])
                for name in ("Pages free", "Pages inactive"))
    page_size = int(re.search(r"page size of (\d+)", vm)[1])
    pressure = subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True).strip()
    if (WALL_QUOTE >= opaque.BATCH_TIMEOUT or pressure != "1" or pages * page_size < RSS_CAP + CACHE_BYTES
            or shutil.disk_usage("target").free < CACHE_BYTES
            or 2 * (ROTATION_BYTES + SWITCH_BYTES) > CACHE_BYTES):
        raise SystemExit("guarded two-PBS preflight refused: deadline, pressure, cache headroom or disk")
    return int(re.search(r"^Swapouts:\s+(\d+)\.", vm, re.M)[1])


def execute(args):
    swapouts = preflight()
    deadline = monotonic() + opaque.BATCH_TIMEOUT
    try:
        with tempfile.TemporaryDirectory(prefix="rosetta-guarded.", dir="target") as tmp:
            refusal = compose(args, Path(tmp), deadline)
    finally:
        if preflight() != swapouts or monotonic() >= deadline:
            raise RuntimeError("guarded teardown exceeded resource admission")
    return refusal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("native", "rotation", "crt-verifier"):
        parser.add_argument("--" + option, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--terminal-accuracy", action="store_true")
    parser.add_argument("--fault", choices=("predecessor", "replay", "late-ksk", "terminal-frame", "terminal-replay"))
    args = parser.parse_args()
    if not args.terminal_accuracy:
        if args.fault in ("terminal-frame", "terminal-replay"):
            parser.error("terminal faults require --terminal-accuracy")
        refusal = execute(args)
        if refusal:
            raise SystemExit(refusal)
        print("guarded opaque two-PBS exact-word gate passed; no opening or ciphertext publication")
        return
    # Diagnostic mode exposes only fixed status, including on exceptional
    # paths; keep row telemetry and child details off public streams.
    try:
        with open(os.devnull, "w") as quiet, redirect_stderr(quiet):
            refusal = execute(args)
    except (Exception, SystemExit):
        refusal = ACCURACY_FAIL
    if refusal:
        raise SystemExit(refusal)
    print(ACCURACY_PASS)


if __name__ == "__main__":
    main()
