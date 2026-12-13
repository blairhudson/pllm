"""Generated physical EOF and same-buffer lending over 32 KiB and 128 KiB windows."""

import hashlib
import json
import os
import struct
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

from puma_scanner_geometry import FRAME_BYTES as FRAME
from puma_scanner_geometry import LOOKUP_TILE_ROWS, SLAB_BYTES, framed_q18, oracle_q18


class Refused(Exception):
    pass


# Independent strong root: a transient sponsor and its guard can otherwise
# become an unreachable cycle while a backing is still open.
_BACKING_OWNERS = {}


def confirm_backing_release(file):
    """Reap custody for an externally closed backing without retrying close."""
    owner = _BACKING_OWNERS.get(file)
    if owner is not None:
        owner.confirm_release(file)


class BackingSponsor:
    """Keep fixture owners reachable until their backing release is confirmed."""

    def __init__(self):
        self._owners = set()

    def confirm_releases(self):
        for owner in tuple(self._owners):
            owner.confirm_release()

    def holds(self, owner):
        return owner in self._owners

    @property
    def owners(self):
        return tuple(self._owners)


class BackingGuard:
    """Consuming file custody. Closing authority is spent before the callback."""

    def __init__(self, sponsor, scope, debit):
        self._sponsor = sponsor
        self.scope = scope
        self.debit = debit
        self._files = {}  # file -> close attempted
        self._burned = False
        self._retiring = False
        self._closing = set()
        sponsor._owners.add(self)

    def own(self, file):
        if self._burned or file in _BACKING_OWNERS:
            raise Refused("backing custody")
        self._files[file] = False
        _BACKING_OWNERS[file] = self
        return file

    def _forget(self, file):
        del self._files[file]
        del _BACKING_OWNERS[file]

    @property
    def pending(self):
        return len(self._files)

    @property
    def sponsored(self):
        return self._sponsor.holds(self)

    def _release(self, file):
        if file in self._closing:
            return
        if file.closed:
            self._forget(file)
            return
        if self._files[file]:
            return  # No second close through consumed authority.
        self._files[file] = True
        self._closing.add(file)
        try:
            file.close()
        except OSError as error:
            raise Refused("backing retirement") from error
        finally:
            if file.closed:
                self._forget(file)
            self._closing.remove(file)
            self.confirm_release()
        if not file.closed:
            raise Refused("backing retirement")

    def release_one(self, file):
        if self._burned or file not in self._files or self._files[file]:
            raise Refused("backing custody")
        self._release(file)

    def retire(self):
        if self._burned:
            return
        self._burned = True
        self.debit.retired = True
        self._retiring = True
        failure = None
        try:
            for file in tuple(self._files):
                try:
                    self._release(file)
                except BaseException as error:
                    if failure is None:
                        failure = error
        finally:
            self._retiring = False
            self.confirm_release()
        if failure is not None:
            raise failure
        if self._files:
            raise Refused("backing retirement")

    def confirm_release(self, file=None):
        # A supervisor can reap confirmed closes without renewing close or
        # traversal authority. Never detach during a retirement callback.
        if self._burned and not self._retiring and not self._closing:
            candidates = tuple(self._files) if file is None else (file,)
            for candidate in candidates:
                if candidate in self._files and candidate.closed:
                    self._forget(candidate)
            if not self._files:
                self._sponsor._owners.discard(self)


def sha(data):
    return hashlib.sha256(data).digest()


@dataclass(frozen=True)
class Fixture:
    raw: bytes
    encoded: bytes


def fixture(words):
    # Fractional Q18 values of both signs, including a final negative zero.
    values = [(i % 47 - 23) / 37 for i in range(words)]
    values[-1] = -0.0
    raw = struct.pack(f"<{words}f", *values)
    integers = [framed_q18(raw[i : i + 4]) for i in range(0, len(raw), 4)]
    assert integers == [oracle_q18(bits) for (bits,) in struct.iter_unpack("<I", raw)]
    encoded = struct.pack(f"<{words}q", *integers)
    return Fixture(raw, encoded)


def issue_windows(encoded, window):
    """Hash ordered scanner frames into tensor-local commitments; no slab copy."""
    assert window in (FRAME, SLAB_BYTES)
    digests = []
    current = hashlib.sha256()
    source = memoryview(encoded)
    for offset in range(0, len(encoded), FRAME):
        end = min(offset + FRAME, len(encoded))
        current.update(source[offset:end])
        if end % window == 0 or end == len(encoded):
            digests.append(current.digest())
            if end < len(encoded):
                current = hashlib.sha256()
    return tuple(digests)


class Receipt:
    def __init__(
        self, root, index, raw_file, encoded_file, reference, window=FRAME, *, scanner=None
    ):
        self.root = root
        self.index = index
        self.files = (raw_file, encoded_file)
        self.raw = (len(reference.raw), sha(reference.raw))
        full, slabs = scanner if scanner is not None else (
            sha(reference.encoded), issue_windows(reference.encoded, window)
        )
        self.encoded = (len(reference.encoded), full, slabs)
        self.window = window

    def take_files(self):
        files, self.files = self.files, None
        if files is None:
            raise Refused("spent receipt")
        return files


def physical_size(file, length):
    if os.fstat(file.fileno()).st_size != length:
        raise Refused("physical extent")


def exact_read(file, offset, length):
    data = os.pread(file.fileno(), length, offset)
    if len(data) != length:
        raise Refused("short read")
    return data


def check_raw(file, length, digest):
    physical_size(file, length)
    raw_hash = hashlib.sha256()
    for offset in range(0, length, FRAME // 2):
        raw_hash.update(exact_read(file, offset, min(FRAME // 2, length - offset)))
    physical_size(file, length)
    if raw_hash.digest() != digest:
        raise Refused("raw digest")


def checked_window(file, length, digests, index, window):
    if not 0 <= index < len(digests):
        raise Refused("authentication window ordinal")
    offset = index * window
    data = exact_read(file, offset, min(window, length - offset))
    if sha(data) != digests[index]:
        raise Refused("encoded window digest")
    return data


class Import:
    def __init__(self, root, expected, window=FRAME):
        self.root = root
        self.expected = expected
        self.window = window
        self.pending = []
        self.live = True

    def accept(self, receipt):
        if not self.live:
            raise Refused("retired importer")
        try:
            raw, encoded = receipt.take_files()
            index = len(self.pending)
            if (
                receipt.root is not self.root
                or receipt.index != index
                or index >= len(self.expected)
                or receipt.window != self.window
            ):
                raise Refused("source or ordinal")
            if self.expected[index] != (raw, encoded):
                raise Refused("backing binding")
            check_raw(raw, *receipt.raw)
            self.pending.append((encoded, *receipt.encoded))
        except BaseException:
            self.pending.clear()
            self.live = False
            raise

    def finish(self, *, fold_at_eof=False):
        if not self.live:
            raise Refused("retired importer")
        self.live = False
        pending, self.pending = self.pending, []
        if len(pending) != len(self.expected):
            raise Refused("incomplete importer EOF")
        coverage = []
        folded = []
        for file, length, digest, digests in pending:
            physical_size(file, length)
            if len(digests) != (length + self.window - 1) // self.window:
                raise Refused("authentication window count")
            full = hashlib.sha256()
            ring = 0
            for index in range(len(digests)):
                data = checked_window(file, length, digests, index, self.window)
                full.update(data)
                if fold_at_eof:
                    # Ordered private use of exactly the bytes that passed
                    # the read and window digest check. Publish only at EOF.
                    start = index * (self.window // 8) + 1
                    for position, (value,) in enumerate(struct.iter_unpack("<q", data), start):
                        ring = (ring + position * value) % (1 << 64)
                del data
            physical_size(file, length)
            if full.digest() != digest:
                raise Refused("tensor digest")
            coverage.append((len(digests), length))
            if fold_at_eof:
                folded.append(ring)
        return Lender(pending, self.window), coverage, tuple(folded)


class Lender:
    def __init__(self, files, window):
        self.files = files
        self.window = window

    def consume(self, tensor, begin, end, consumer):
        if self.files is None:
            raise Refused("retired lender")
        try:
            if not 0 <= tensor < len(self.files):
                raise Refused("tensor ordinal")
            file, length, _, digests = self.files[tensor]
            if not 0 <= begin < end <= length:
                raise Refused("range")
            physical_size(file, length)
            for index in range(begin // self.window, (end - 1) // self.window + 1):
                data = checked_window(file, length, digests, index, self.window)
                base = index * self.window
                # Borrow the immutable object that passed the digest check.
                with memoryview(data)[max(begin - base, 0) : min(end - base, len(data))] as view:
                    consumer(view)
                del data
            physical_size(file, length)
        except BaseException:
            self.files = None
            raise

    def cancel(self):
        self.files = None


def rejects(operation, reason):
    try:
        operation()
    except Refused as error:
        assert str(error) == reason
    else:
        raise AssertionError(f"expected refusal: {reason}")


def write_fixtures(own, references):
    files = []
    for reference in references:
        pair = tuple(own(tempfile.TemporaryFile(buffering=0)) for _ in range(2))
        for file, data in zip(pair, (reference.raw, reference.encoded), strict=True):
            if file.write(data) != len(data):
                raise Refused("short fixture write")
        files.append(pair)
    return files


def run(case):
    references = (fixture(66 * 66), fixture(7))
    root = object()
    with ExitStack() as stack:
        files = write_fixtures(stack.enter_context, references)
        receipts = [Receipt(root, i, *pair, references[i]) for i, pair in enumerate(files)]
        importer = Import(root, files)
        if case == "incomplete":
            importer.accept(receipts[0])
            rejects(importer.finish, "incomplete importer EOF")
        elif case == "foreign":
            importer.accept(receipts[0])
            receipts[1].root = object()
            rejects(lambda: importer.accept(receipts[1]), "source or ordinal")
        elif case == "replay":
            importer.accept(receipts[0])
            rejects(lambda: importer.accept(receipts[0]), "spent receipt")
        elif case == "order":
            rejects(lambda: importer.accept(receipts[1]), "source or ordinal")
        elif case == "alias":
            importer.accept(receipts[0])
            raw, encoded = files[1]
            alias = stack.enter_context(tempfile.TemporaryFile(buffering=0))
            assert alias.write(references[1].encoded) == len(references[1].encoded)
            receipts[1].files = raw, alias
            rejects(lambda: importer.accept(receipts[1]), "backing binding")
        elif case == "raw-zero":
            importer.accept(receipts[0])
            raw, _ = files[1]
            os.pwrite(raw.fileno(), bytes(4), len(references[1].raw) - 4)
            rejects(lambda: importer.accept(receipts[1]), "raw digest")
        else:
            for receipt in receipts:
                importer.accept(receipt)
            _, encoded = files[0]
            tail = len(references[0].encoded) - 1
            if case == "pre-eof":
                last_file = files[1][1]
                os.pwrite(last_file.fileno(), b"\xff", len(references[1].encoded) - 1)
                rejects(lambda: importer.finish(fold_at_eof=True), "encoded window digest")
            elif case == "trailing":
                os.pwrite(encoded.fileno(), b"\0", tail + 1)
                rejects(importer.finish, "physical extent")
            elif case == "truncate":
                encoded.truncate(tail)
                rejects(importer.finish, "physical extent")
            else:
                if case == "fused":
                    with patch.object(os, "pread", wraps=os.pread) as pread:
                        lender, coverage, folded = importer.finish(fold_at_eof=True)
                        assert coverage == [(2, 34_848), (1, 56)]
                        eof_reads = [call.args[1] for call in pread.call_args_list]
                        assert eof_reads == [32_768, 2_080, 56]
                        for index, reference in enumerate(references):
                            words = [
                                oracle_q18(bits) for (bits,) in struct.iter_unpack("<I", reference.raw)
                            ]
                            expected = sum(i * v for i, v in enumerate(words, 1)) % (1 << 64)
                            assert folded[index] == expected
                            lender.consume(index, 0, len(reference.encoded), lambda _: None)
                        assert [call.args[1] for call in pread.call_args_list] == eof_reads * 2
                    print(f"fused ordered fold: {len(eof_reads)} EOF reads / {sum(eof_reads):,} bytes; "
                          "later full use repeats those reads")
                    return
                lender, coverage, folded = importer.finish()
                assert not folded
                assert coverage == [(2, 34_848), (1, 56)]
                if case == "cancel":
                    lender.cancel()
                    rejects(lambda: lender.consume(0, 0, 8, bytes), "retired lender")
                    return
                # Nonmonotonic and unaligned reads, repeated range, tail, and
                # exact ring64 contraction over the two physical frames.
                for begin, end in (
                    (FRAME + 2, FRAME + 17),
                    (FRAME - 3, FRAME + 17),
                    (0, 8),
                    (0, 8),
                ):
                    output = bytearray()
                    lender.consume(0, begin, end, output.extend)
                    assert output == references[0].encoded[begin:end]
                matrix = []
                product = [0] * 66

                def contract(view):
                    for (value,) in struct.iter_unpack("<q", view):
                        row, column = divmod(len(matrix), 66)
                        matrix.append(value)
                        product[row] = (product[row] + value * (column + 1)) % (1 << 64)

                lender.consume(0, 0, tail + 1, contract)
                independent = [
                    int(v * (1 << 18)) for (v,) in struct.iter_unpack("<f", references[0].raw)
                ]
                assert matrix == independent
                for row in range(66):
                    begin = row * 66
                    assert product[row] == sum(
                        independent[begin + i] * (i + 1) for i in range(66)
                    ) % (1 << 64)

                # Alter backing during a loan. Consumer sees the original
                # checked bytes; next use rejects before delivering any bytes.
                def mutate_during_loan(view):
                    os.pwrite(encoded.fileno(), b"\xff", tail)
                    assert view.readonly and view[-1] == references[0].encoded[-1]

                lender.consume(0, tail, tail + 1, mutate_during_loan)
                staged = bytearray()
                rejects(
                    lambda: lender.consume(0, 0, tail + 1, staged.extend), "encoded window digest"
                )
                assert staged == references[0].encoded[:FRAME]
                staged.clear()  # Consumers must retire private prefix on failure.
                rejects(lambda: lender.consume(1, 0, 8, staged.extend), "retired lender")
                assert not staged
                return
        assert importer.pending == []
        rejects(importer.finish, "retired importer")


def slab_discriminator(window):
    width = 896
    rows = LOOKUP_TILE_ROWS + 1
    references = (fixture(rows * width), fixture(7))
    table, small = references
    tile_bytes = LOOKUP_TILE_ROWS * width * 8
    table_bytes = len(table.encoded)
    assert tile_bytes == 7 * SLAB_BYTES and table_bytes - tile_bytes == 7168
    assert table.raw[-4:] == b"\0\0\0\x80" and table.encoded[-8:] == bytes(8)
    words = [oracle_q18(bits) for (bits,) in struct.iter_unpack("<I", table.raw)]
    ring_mask = (1 << 64) - 1
    selectors = [[row % 7 - 3 for row in range(LOOKUP_TILE_ROWS)],
                 [row % 11 - 5 for row in range(LOOKUP_TILE_ROWS)]]

    with ExitStack() as stack:
        root = object()
        files = write_fixtures(stack.enter_context, references)
        importer = Import(root, files, window)
        for i, (pair, reference) in enumerate(zip(files, references, strict=True)):
            receipt = Receipt(root, i, *pair, reference, window)
            assert receipt.encoded[-1] == tuple(
                sha(reference.encoded[at:at + window])
                for at in range(0, len(reference.encoded), window)
            )
            importer.accept(receipt)
        table_file = files[0][1]
        pread = os.pread
        reads = []
        last_read_id = None

        def observe(fd, length, offset):
            nonlocal last_read_id
            data = pread(fd, length, offset)
            last_read_id = id(data)
            reads.append((fd, offset, len(data)))
            return data

        with patch.object(os, "pread", side_effect=observe):
            lender, coverage, folded = importer.finish(fold_at_eof=True)
            tile_reads = [(table_file.fileno(), i, window) for i in range(0, tile_bytes, window)]
            full_table_reads = [*tile_reads, (table_file.fileno(), tile_bytes, 7168)]
            assert reads == [*full_table_reads, (files[1][1].fileno(), 0, len(small.encoded))]
            assert coverage == [(len(full_table_reads), table_bytes), (1, len(small.encoded))]
            assert folded[0] == sum(i * word for i, word in enumerate(words, 1)) & ring_mask
            eof_reads = len(reads)
            reads.clear()
            lookup = [[0] * width for _ in selectors]
            position = 0

            def select(view):
                nonlocal position
                assert view.readonly and id(view.obj) == last_read_id
                for (word,) in struct.iter_unpack("<q", view):
                    row, column = divmod(position, width)
                    for component, weights in zip(lookup, selectors, strict=True):
                        component[column] = (component[column] + weights[row] * word) & ring_mask
                    position += 1

            lender.consume(0, 0, tile_bytes, select)
            assert reads == tile_reads
            assert position == LOOKUP_TILE_ROWS * width
            assert lookup == [
                [sum(words[row * width + col] * weight for row, weight in enumerate(weights))
                 & ring_mask for col in range(width)]
                for weights in selectors
            ]
            reads.clear()
            # Readout over the same owner is a new complete physical traversal.
            readout = [0] * rows
            position = 0

            def contract(view):
                nonlocal position
                assert view.readonly and id(view.obj) == last_read_id
                for (word,) in struct.iter_unpack("<q", view):
                    row, column = divmod(position, width)
                    readout[row] = (readout[row] + (column + 1) * word) & ring_mask
                    position += 1

            lender.consume(0, 0, table_bytes, contract)
            assert reads == full_table_reads and position == len(words)
            assert readout == [
                sum((col + 1) * words[row * width + col] for col in range(width)) & ring_mask
                for row in range(rows)
            ]
            reads.clear()
            # Unaligned range, boundary crossing into a short final window, and
            # two repeated scalars; none inherit the earlier verification.
            for begin, end in ((tile_bytes + 2, tile_bytes + 17), (tile_bytes - 3, tile_bytes + 17),
                               (8, 16), (8, 16)):
                output = bytearray()
                lender.consume(0, begin, end, output.extend)
                assert output == table.encoded[begin:end]
            assert reads == [full_table_reads[-1], *full_table_reads[-2:], tile_reads[0], tile_reads[0]]
            irregular_bytes = sum(n for _, _, n in reads)
            reads.clear()

            def mutate(view):
                assert view.readonly and id(view.obj) == last_read_id
                assert os.pwrite(table_file.fileno(), b"\xff", table_bytes - 1) == 1
                assert view[-1] == table.encoded[-1]

            lender.consume(0, table_bytes - 1, table_bytes, mutate)
            assert reads == full_table_reads[-1:]
            reads.clear()
            published = []

            def publish_if_complete():
                private_digest = hashlib.sha256()
                lender.consume(0, 0, table_bytes, private_digest.update)
                published.append(private_digest.digest())

            rejects(publish_if_complete, "encoded window digest")
            assert reads == full_table_reads and not published
            rejects(publish_if_complete, "retired lender")
            assert reads == full_table_reads

    for fault in ("mutation", "short", "interrupted", "signed-zero"):
        slab_refusal(window, references, fault)
    return {
        "case": "generated_authenticated_windows",
        "window_bytes": window,
        "issue_scanner_frames": tile_bytes // FRAME + 2,
        "issue_digests": sum(count for count, _ in coverage),
        "physical_eof_attempts": eof_reads,
        "physical_eof_bytes": table_bytes + len(small.encoded),
        "lookup_tile": [LOOKUP_TILE_ROWS, width],
        "lookup_attempts": len(tile_reads),
        "lookup_physical_bytes": tile_bytes,
        "tied_readout_attempts": len(full_table_reads),
        "tied_readout_physical_bytes": table_bytes,
        "irregular_attempts": 5,
        "irregular_physical_bytes": irregular_bytes,
        "signed_zero_and_q18": "exact",
        "retirement_controls": "late EOF mutation/short/EINTR, signed-zero raw, and mutation on reuse",
    }


def slab_refusal(window, references, fault):
    root = object()
    with ExitStack() as stack:
        files = write_fixtures(stack.enter_context, references)
        importer = Import(root, files, window)
        receipts = [Receipt(root, i, *pair, references[i], window) for i, pair in enumerate(files)]
        importer.accept(receipts[0])
        raw, encoded = files[1]
        length = len(references[1].encoded)
        if fault == "signed-zero":
            assert os.pwrite(raw.fileno(), bytes(4), len(references[1].raw) - 4) == 4
            rejects(lambda: importer.accept(receipts[1]), "raw digest")
        else:
            importer.accept(receipts[1])
            pread = os.pread
            attempts = []
            published = []

            def fault_at_last_read(fd, size, offset):
                attempts.append((fd, size, offset))
                if fd == encoded.fileno():
                    if fault == "short":
                        # After the initial fstat, make the real pread short.
                        encoded.truncate(length - 1)
                    if fault == "interrupted":
                        raise InterruptedError("injected EINTR")
                return pread(fd, size, offset)

            def finish_and_publish():
                published.append(importer.finish(fold_at_eof=True))

            if fault == "mutation":
                assert os.pwrite(encoded.fileno(), b"\xff", length - 1) == 1
            with patch.object(os, "pread", side_effect=fault_at_last_read):
                if fault == "interrupted":
                    try:
                        finish_and_publish()
                    except InterruptedError as error:
                        assert str(error) == "injected EINTR"
                    else:
                        raise AssertionError("expected refusal: injected EINTR")
                else:
                    rejects(finish_and_publish, "short read" if fault == "short" else "encoded window digest")
                assert not published
                assert attempts[-1] == (encoded.fileno(), length, 0)
                assert sum(fd == encoded.fileno() for fd, _, _ in attempts) == 1
        assert not importer.pending
        rejects(importer.finish, "retired importer")


if __name__ == "__main__":
    cases = (
        "incomplete",
        "foreign",
        "replay",
        "order",
        "alias",
        "raw-zero",
        "pre-eof",
        "trailing",
        "truncate",
        "fused",
        "reuse",
        "cancel",
    )
    for case in cases:
        run(case)
    print(f"{len(cases)} generated controls passed; EOF covered 3 frames / 34,904 encoded bytes")
    for window in (FRAME, SLAB_BYTES):
        print(json.dumps(slab_discriminator(window)))
