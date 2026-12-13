"""Compare f3094461 with bounded, tensor-local batching of raw receipt reads."""

import hashlib
import json
import os
import stat
import struct
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

from puma_i64le_row_span_quote import Debit, ledger as row_span_ledger, scan
from puma_scanner_geometry import FRAME_BYTES, SLAB_BYTES, qwen_4_plus_2_plain_matrices
from puma_verified_frame_lender import (
    BackingGuard, BackingSponsor, Fixture, Receipt, Refused, fixture, sha, write_fixtures,
)

RAW_FRAME = FRAME_BYTES // 2
SLOT = 4096
CAP = 10**12
RING = 1 << 64
RAW_WINDOWS = (RAW_FRAME, 2 * RAW_FRAME, 4 * RAW_FRAME, SLAB_BYTES)
FIXTURE_SPONSOR = BackingSponsor()


def fixture_work(length, window):
    """Carry forward the existing receipt fixture's 64B + 4096(N+1) + 4F."""
    windows = (length + window - 1) // window
    return 64 * length + SLOT * (windows + 1) + 4 * window


def raw_window(length):
    return min(RAW_WINDOWS, key=lambda window: fixture_work(length, window))


@dataclass(frozen=True)
class Scope:
    root: object
    directory: object
    request: object
    role: int
    epoch: int

    def matches(self, other):
        return (self.root is other.root and self.directory is other.directory
                and self.request is other.request and (self.role, self.epoch) == (other.role, other.epoch))


@dataclass(frozen=True)
class Tensor:
    key: str
    shape: tuple[int, int]
    reference: Fixture
    commitments: tuple[bytes, tuple[bytes, ...]]


class Traversal:
    """Single-use generated receipt, EOF and tied-use owner.

    The consuming guard models backing retirement before sponsor release. Python
    immutable read results model lexical loans, not native allocation or wipe.
    """

    def __init__(self, backing, files, tensors, *, batched,
                 cancel=lambda: False, authorize=lambda *_: None):
        keys = [tensor.key for tensor in tensors]
        if (not keys or keys[0] != "tied" or any(not isinstance(key, str) or not key for key in keys)
                or len(set(keys)) != len(keys)):
            raise Refused("manifest keys")
        self._backing = backing
        self._scope = backing.scope
        self._files = files
        self._manifest = []
        self._receipts = []
        self._identities = []
        for i, (pair, tensor) in enumerate(zip(files, tensors, strict=True)):
            rows, columns = tensor.shape
            length = 4 * rows * columns
            reference = tensor.reference
            assert length == len(reference.raw) and 2 * length == len(reference.encoded)
            binding = (self._scope, tensor.key, tensor.shape)
            self._manifest.append((binding, length, sha(reference.raw), sha(reference.encoded)))
            self._receipts.append(Receipt(binding, i, *pair, reference, SLAB_BYTES,
                                          scanner=tensor.commitments))
            self._identities.append((self._identity(pair[0], length), self._identity(pair[1], 2 * length)))
        self.debit = backing.debit
        self._batched = batched
        self._cancel = cancel
        self._authorize = authorize
        self._adopted = []
        self._edge = "adopt"
        self._busy = False
        self._lookup = None

    def close(self):
        if self._edge is not None:
            self._edge = None
            self._files = ()
            self._adopted.clear()
            self._receipts.clear()
            self._lookup = None
            self._backing.retire()

    @contextmanager
    def _step(self, scope, edge):
        if self._edge is None:
            raise Refused("retired traversal")
        try:
            if self._busy or not self._scope.matches(scope) or edge != self._edge:
                raise Refused("authority or order")
            self._busy = True
            self._checkpoint()
            yield
            self._checkpoint()
        except BaseException:
            self.close()
            raise
        finally:
            self._busy = False

    def _check_cancelled(self):
        if self._cancel():
            raise Refused("cancelled")

    def _checkpoint(self):
        self._check_cancelled()
        if self._edge is None:
            raise Refused("retired traversal")

    def _pay(self, work):
        self.debit.prepay(work, work)

    def _gate(self, phase, offset, length):
        self._checkpoint()
        self._authorize(phase, offset, length)
        self._checkpoint()

    @staticmethod
    def _identity(file, length):
        observed = os.fstat(file.fileno())
        if not stat.S_ISREG(observed.st_mode) or observed.st_size != length:
            raise Refused("extent")
        return observed.st_dev, observed.st_ino

    def _observe(self, phase, file, length, identity):
        self._gate(phase, None, length)
        if self._identity(file, length) != identity:
            raise Refused("backing identity")
        self._checkpoint()

    def _read(self, phase, file, offset, length):
        self._gate(phase, offset, length)
        self._pay(SLOT + 64 * length)
        data = os.pread(file.fileno(), length, offset)
        if type(data) is not bytes:
            raise Refused("invalid read buffer")
        if len(data) != length:
            raise Refused("short read")
        self._checkpoint()
        return data

    def adopt(self, scope, ordinal):
        with self._step(scope, "adopt"):
            if ordinal != len(self._adopted) or not 0 <= ordinal < len(self._receipts):
                raise Refused("receipt order")
            receipt = self._receipts[ordinal]
            raw, encoded = receipt.take_files()
            binding, length, raw_sha, full_sha = self._manifest[ordinal]
            if (receipt.root != binding or receipt.index != ordinal or receipt.window != SLAB_BYTES
                    or (raw, encoded) != self._files[ordinal]
                    or receipt.raw != (length, raw_sha)
                    or receipt.encoded[:2] != (2 * length, full_sha)):
                raise Refused("receipt binding")
            window = raw_window(length) if self._batched else RAW_FRAME
            self._pay(SLOT + 4 * window)
            identity = self._identities[ordinal][0]
            digest = hashlib.sha256()
            for offset in range(0, length, window):
                self._observe("raw", raw, length, identity)
                digest.update(self._read("raw", raw, offset, min(window, length - offset)))
                self._observe("raw", raw, length, identity)
            if digest.digest() != raw_sha:
                raise Refused("raw digest")
            self._backing.release_one(raw)
            self._checkpoint()
            self._adopted.append((encoded, *receipt.encoded))

    def _encoded(self, ordinal, phase):
        file, length, full_sha, slab_sha = self._adopted[ordinal]
        eof = phase == "eof"
        if len(slab_sha) != (length + SLAB_BYTES - 1) // SLAB_BYTES:
            raise Refused("slab census")
        self._pay(SLOT + 4 * SLAB_BYTES)
        identity = self._identities[ordinal][1]
        self._observe(phase, file, length, identity)
        full = hashlib.sha256()
        ring = 0
        for index, offset in enumerate(range(0, length, SLAB_BYTES)):
            if not eof and index:
                self._observe(phase, file, length, identity)
            data = self._read(phase, file, offset, min(SLAB_BYTES, length - offset))
            if sha(data) != slab_sha[index]:
                raise Refused("slab digest")
            if eof:
                full.update(data)
            else:
                self._observe(phase, file, length, identity)
                # Private reduction from the exact checked bytes; no cached
                # authorization from EOF or the earlier tied edge.
                with memoryview(data) as view:
                    for position, (value,) in enumerate(struct.iter_unpack("<q", view), offset // 8 + 1):
                        ring = (ring + position * value) % RING
            del data
        if eof:
            self._observe(phase, file, length, identity)
            if full.digest() != full_sha:
                raise Refused("tensor digest")
        return ring

    def finish(self, scope):
        with self._step(scope, "adopt"):
            if len(self._adopted) != len(self._manifest):
                raise Refused("incomplete EOF")
            for ordinal in range(len(self._manifest)):
                self._encoded(ordinal, "eof")
            self._edge = "lookup"

    def use(self, scope, edge):
        # The generated plan binds the tied key/shape to ordinal zero.
        with self._step(scope, edge):
            if edge not in ("lookup", "readout"):
                raise Refused("tied edge")
            value = self._encoded(0, edge)
        if edge == "lookup":
            self._lookup, self._edge = value, "readout"
            return None
        result = self._lookup, value
        self.close()
        self._check_cancelled()
        return result


def generated_source(rows, columns, key="tied"):
    reference = fixture(rows * columns)  # independent bit-level Q18 oracle
    result, committed, digest, _, error = scan(reference.raw, rows, columns, Debit(CAP))
    assert result[0] == reference and (committed, digest, error) == (
        rows * columns, sha(reference.encoded), None
    )
    return Tensor(key, (rows, columns), *result)


@contextmanager
def traversal(tensors, *, credit=CAP, sponsor=FIXTURE_SPONSOR, **options):
    if not 0 <= credit <= CAP:
        raise Refused("credit cap")
    scope = Scope(object(), object(), object(), 1, 4)
    backing = BackingGuard(sponsor, scope, Debit(credit))
    try:
        references = tuple(tensor.reference for tensor in tensors)
        files = write_fixtures(backing.own, references)
        source = Traversal(backing, files, tensors, **options)
    except BaseException:
        backing.retire()
        raise
    try:
        yield source, scope, files
    finally:
        source.close()


def compare(result):
    reference = result.reference
    oracle = sum(i * v for i, (v,) in enumerate(struct.iter_unpack("<q", reference.encoded), 1)) % RING
    arms = {}
    for name, batched in (("f3094461", False), ("batched", True)):
        with traversal([result], batched=batched) as (source, scope, files):
            raw_fd, encoded_fd = (file.fileno() for file in files[0])
            raw_length, encoded_length = len(reference.raw), len(reference.encoded)
            window = raw_window(raw_length) if batched else RAW_FRAME
            read_once = os.pread
            expected_bytes = {raw_fd: memoryview(reference.raw), encoded_fd: memoryview(reference.encoded)}
            reads = {raw_fd: [], encoded_fd: []}

            def observed_read(fd, length, offset):
                data = read_once(fd, length, offset)
                assert data == expected_bytes[fd][offset:offset + length]
                reads[fd].append((offset, length))
                return data

            # Trace real positional calls independently of the owner's loop.
            with patch.object(os, "pread", observed_read):
                source.adopt(scope, 0)
                source.finish(scope)
                assert source.use(scope, "lookup") is None
                assert source.use(scope, "readout") == (oracle, oracle)
            raw_reads, encoded_reads = reads[raw_fd], reads[encoded_fd]
            for observed, length, size, passes in ((raw_reads, raw_length, window, 1),
                                                   (encoded_reads, encoded_length, SLAB_BYTES, 3)):
                full, tail = divmod(length, size)
                sizes = [size] * full + ([tail] if tail else [])
                assert observed == [(i * size, n) for i, n in enumerate(sizes)] * passes
            observed_debit = 4096 * (4 + len(raw_reads) + len(encoded_reads)) + 4 * (window + 3 * SLAB_BYTES)
            observed_debit += 64 * sum(length for _, length in raw_reads + encoded_reads)
            assert source.debit.spent == observed_debit and source.debit.remaining == CAP - observed_debit
            assert source.debit.retired and all(file.closed for file in files[0])
            arms[name] = {"raw_window": window, "raw_attempts": len(raw_reads),
                          "raw_tail": raw_reads[-1][1], "encoded_attempts": len(encoded_reads),
                          "encoded_tail": encoded_reads[-1][1],
                          "physical_bytes": raw_length + 3 * encoded_length, "work": observed_debit}
    return {"shape": result.shape, "ring64": oracle, "arms": arms}


def pinned_ledger():
    # Same public tensor census used by qwen_4_plus_2_ledger; no runtime data.
    matrices = qwen_4_plus_2_plain_matrices() + 24 * [(896, 896), (128, 896)]
    lengths = [4 * r * c for r, c in matrices] + 24 * [4 * 896, 4 * 128, 4 * 128] + 49 * [4 * 896]
    prior = row_span_ledger()
    raw = prior["unqualified_slot_sensitivity"]["read"]["raw_read_destinations"]
    assert len(lengths) == 290 and sum(lengths) == raw
    windows = [raw_window(length) for length in lengths]
    old_attempts = sum((n + RAW_FRAME - 1) // RAW_FRAME for n in lengths)
    new_attempts = sum((n + w - 1) // w for n, w in zip(lengths, windows, strict=True))
    assert old_attempts == 120_717
    fixture_saved = sum(fixture_work(n, RAW_FRAME) - fixture_work(n, w)
                        for n, w in zip(lengths, windows, strict=True))
    # Same f3094461 four per-window slots: read, two observations and hash
    # update. Same scratch payload and typed-shell rate, with larger windows.
    scratch_growth = sum(windows) - len(lengths) * RAW_FRAME
    slot_saved = 4 * SLOT * (old_attempts - new_attempts) - 14 * scratch_growth
    fixture_floor = prior["unchanged_64_per_byte_comparison"]
    partial = prior["unmodified"]["free_read_room"] - prior["row_span"]["new_work_over_previously_charged_lane_partial"]
    return {
        "old_raw_attempts": old_attempts, "batched_raw_attempts": new_attempts,
        "window_census_bytes": dict(sorted(Counter(windows).items())),
        "fixture_work_saved": fixture_saved, "unqualified_slot_work_saved": slot_saved,
        "unqualified_slot_deficit": -prior["unqualified_slot_sensitivity"]["remaining"] - slot_saved,
        "fixed_64_byte_only_over_full_cap": fixture_floor["over_full_cap"],
        "fixed_64_byte_only_deficit_after_carried_scanner_partial": fixture_floor["read_byte_work_alone"] - partial,
        "physical_bytes_unchanged": fixture_floor["physical_bytes"],
        "raw_peak_window_bytes": max(windows), "encoded_peak_window_bytes": SLAB_BYTES,
    }


if __name__ == "__main__":
    print(json.dumps({"generated": compare(generated_source(1081, 263)), "pinned": pinned_ledger()}, indent=2))
