"""Generated-only PUMA physical EOF and same-buffer lending control."""

import hashlib
import os
import struct
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

from puma_scanner_geometry import framed_q18, oracle_q18


FRAME = 32_768


class Refused(Exception):
    pass


def sha(data):
    return hashlib.sha256(data).digest()


@dataclass(frozen=True)
class Fixture:
    raw: bytes
    encoded: bytes
    frames: tuple[bytes, ...]


def fixture(words):
    # Fractional Q18 values of both signs, including a final negative zero.
    values = [(i % 47 - 23) / 37 for i in range(words)]
    values[-1] = -0.0
    raw = struct.pack(f"<{words}f", *values)
    integers = [framed_q18(raw[i : i + 4]) for i in range(0, len(raw), 4)]
    assert integers == [oracle_q18(bits) for (bits,) in struct.iter_unpack("<I", raw)]
    encoded = struct.pack(f"<{words}q", *integers)
    return Fixture(
        raw, encoded, tuple(sha(encoded[i : i + FRAME]) for i in range(0, len(encoded), FRAME))
    )


class Receipt:
    def __init__(self, root, index, raw_file, encoded_file, reference):
        self.root = root
        self.index = index
        self.files = (raw_file, encoded_file)
        self.raw = (len(reference.raw), sha(reference.raw))
        self.encoded = (len(reference.encoded), sha(reference.encoded), reference.frames)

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


def checked_frame(file, length, frames, index):
    if not 0 <= index < len(frames):
        raise Refused("frame ordinal")
    offset = index * FRAME
    data = exact_read(file, offset, min(FRAME, length - offset))
    if sha(data) != frames[index]:
        raise Refused("encoded frame digest")
    return data


class Import:
    def __init__(self, root, expected):
        self.root = root
        self.expected = expected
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
        for file, length, digest, frames in pending:
            physical_size(file, length)
            if len(frames) != (length + FRAME - 1) // FRAME:
                raise Refused("frame count")
            full = hashlib.sha256()
            ring = 0
            for index in range(len(frames)):
                data = checked_frame(file, length, frames, index)
                full.update(data)
                if fold_at_eof:
                    # Ordered private use of exactly the bytes that passed
                    # the read and frame digest check. Publish only at EOF.
                    start = index * (FRAME // 8) + 1
                    for position, (value,) in enumerate(struct.iter_unpack("<q", data), start):
                        ring = (ring + position * value) % (1 << 64)
                del data
            physical_size(file, length)
            if full.digest() != digest:
                raise Refused("tensor digest")
            coverage.append((len(frames), length))
            if fold_at_eof:
                folded.append(ring)
        return Lender(pending), coverage, tuple(folded)


class Lender:
    def __init__(self, files):
        self.files = files

    def consume(self, tensor, begin, end, consumer):
        if self.files is None:
            raise Refused("retired lender")
        try:
            if not 0 <= tensor < len(self.files):
                raise Refused("tensor ordinal")
            file, length, _, frames = self.files[tensor]
            if not 0 <= begin < end <= length:
                raise Refused("range")
            physical_size(file, length)
            for index in range(begin // FRAME, (end - 1) // FRAME + 1):
                data = checked_frame(file, length, frames, index)
                base = index * FRAME
                # Borrow the immutable object that passed the digest check.
                consumer(memoryview(data)[max(begin - base, 0) : min(end - base, len(data))])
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


def run(case):
    references = (fixture(66 * 66), fixture(7))
    root = object()
    with ExitStack() as stack:
        files = []
        for reference in references:
            pair = tuple(stack.enter_context(tempfile.TemporaryFile(buffering=0)) for _ in range(2))
            for file, data in zip(pair, (reference.raw, reference.encoded), strict=True):
                assert file.write(data) == len(data)
            files.append(pair)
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
                rejects(lambda: importer.finish(fold_at_eof=True), "encoded frame digest")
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
                    lambda: lender.consume(0, 0, tail + 1, staged.extend), "encoded frame digest"
                )
                assert staged == references[0].encoded[:FRAME]
                staged.clear()  # Consumers must retire private prefix on failure.
                rejects(lambda: lender.consume(1, 0, 8, staged.extend), "retired lender")
                assert not staged
                return
        assert importer.pending == []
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
