"""Checkpoint-free BF16 row scanner and virtual Q18 contraction discriminator.

Run directly with Python. Logical work models specific proposed 64-bit Rust
loops, not Python cost, a native quote, a throughput result or admission.
"""

import json
import math
import random
import struct

from puma_scanner_geometry import FRAME_WORDS, oracle_q18, qwen_4_plus_2_ledger

MASK = (1 << 64) - 1
INVALID = -(1 << 63)


def table_entry(code):
    value = struct.unpack("<f", struct.pack("<I", code << 16))[0] * (1 << 18)
    if not math.isfinite(value) or abs(value) > 1 << 40:
        return INVALID, 0, 0
    word = int(value)
    return word, abs(word), word * word


def spans(count, width):
    for start in range(0, count, FRAME_WORDS):
        end = min(count, start + FRAME_WORDS)
        while start < end:
            stop = min(end, start + width - start % width)
            yield start, stop
            start = stop


def scan(codes, width, table):
    rows = []
    low, high = 1 << 40, -(1 << 40)
    signed = l1 = squared = 0
    for start, stop in spans(len(codes), width):
        for code in codes[start:stop]:
            word, magnitude, square = table[code]
            if word == INVALID:
                raise ValueError("invalid BF16")
            low, high = min(low, word), max(high, word)
            signed += word  # Additional diagnostic, outside production quote.
            l1 += magnitude
            squared += square
        if stop % width == 0:
            rows.append((signed, l1, squared))
            signed = l1 = squared = 0
    if not rows or len(codes) % width:
        raise ValueError("incomplete matrix")
    return low, high, rows, sum(a * a for _, a, _ in rows)


def product(codes, width, lookup, inputs, transpose):
    rows = len(codes) // width
    outputs = [[0] * (width if transpose else rows) for _ in inputs]
    # Input must be the same authenticated bytes accepted by scan.
    for start in range(0, len(codes), FRAME_WORDS):
        for index, code in enumerate(codes[start:start + FRAME_WORDS], start):
            weight = lookup[code]
            row, col = divmod(index, width)
            dst, src = (col, row) if transpose else (row, col)
            for x, y in zip(inputs, outputs):
                y[dst] = (y[dst] + weight * x[src]) & MASK
    return outputs


def check():
    rng = random.Random(734)
    table = [table_entry(i) for i in range(65536)]
    lookup = [v for v, _, _ in table]
    valid = []
    for code, value in enumerate(lookup):
        try:
            expected = oracle_q18(code << 16)
        except ValueError:
            expected = INVALID
        assert value == expected
        if value != INVALID:
            valid.append(code)
    for rows, width in [(1, 1), (65, 127), (32, 896), (3, 4864), (2, 4096)]:
        codes = rng.choices(valid, k=rows * width)
        words = [oracle_q18(c << 16) for c in codes]
        matrix = [words[i:i + width] for i in range(0, len(words), width)]
        norms = [(sum(r), sum(map(abs, r)), sum(w**2 for w in r)) for r in matrix]
        assert scan(codes, width, table) == (
            min(words), max(words), norms, sum(a**2 for _, a, _ in norms)
        )
        for transpose in (False, True):
            inputs = [[rng.getrandbits(64) for _ in range(rows if transpose else width)]
                      for _ in range(2)]
            weights = list(zip(*matrix)) if transpose else matrix
            expected = [[sum(a * b for a, b in zip(r, x, strict=True)) & MASK
                         for r in weights] for x in inputs]
            assert product(codes, width, lookup, inputs, transpose) == expected
        codes[-1] = 0x7F80
        try:
            scan(codes, width, table)
        except ValueError:
            continue
        raise AssertionError("late invalid code accepted")
    return len(valid)


def check_lookup():
    # Two public ranges, both components, selector rows sharing each read.
    rng = random.Random(418)
    width = 33
    codes = [rng.randrange(0x3C00, 0x4100) for _ in range(131 * width)]
    raw = struct.pack(f"<{len(codes)}H", *codes)
    selectors = [[rng.getrandbits(64) for _ in range(131)] for _ in range(2 * 5)]
    lookup = [table_entry(i)[0] for i in range(65536)]
    totals = [[0] * width for _ in selectors]
    for start, stop in [(0, 128), (128, 131)]:
        tile = memoryview(raw)[2 * start * width:2 * stop * width]
        decoded = [code for code, in struct.iter_unpack("<H", tile)]
        partial = product(decoded, width, lookup, [s[start:stop] for s in selectors], True)
        for acc, row in zip(totals, partial, strict=True):
            for j, word in enumerate(row):
                acc[j] = (acc[j] + word) & MASK
    reference = [oracle_q18(c << 16) for c in codes]
    for acc, selector in zip(totals, selectors, strict=True):
        assert acc == [sum(a * b for a, b in zip(selector, reference[j::width], strict=True))
                       & MASK for j in range(width)]


def schedule():
    # lib.rs::lower_graph, program.rs::public_lookup_work_floor_with_policy,
    # trie.rs::Step::Stream, body_machine.rs::Op::Bias and PublicProduct.
    width, vocab, kv, hidden = 896, 151936, 128, 4864
    for prefix in (4, 5):
        for start in range(0, vocab, 128):
            yield prefix, "lookup", 128 * width
        for _ in range(24):
            yield prefix, "inline_norm", prefix * width
            for name, size in (("q", width), ("k", kv), ("v", kv)):
                yield prefix, name, size * width
                yield prefix, "bias", size
            yield prefix, "o", width**2
            yield prefix, "inline_norm", prefix * width
            for name in ("gate", "up", "down"):
                yield prefix, name, hidden * width
        yield prefix, "inline_norm", prefix * width
        yield prefix, "head", vocab * width


def ctl(extent, events=1):
    return events + 2 * extent * (events + 1)


def call(extent):
    return 1 + 2 * extent


def ledger():
    # compact_publisher_scan_quote.rs::Rows, append_state_potential and
    # proven_full_frame_lane_quote. Iterator lifetime-only constants omitted.
    # for raw in &[ [u8;2] ]: Iter, Option<&lane>, &lane; two visits/lane.
    # Consumer uses enumerate: Enumerate<Iter>, Option<(usize,&lane)>, pair.
    # Both: from_le_bytes, usize::from, array index to reference, byte read.
    decode = call(6) + call(18) + ctl(8 + 8) + 2
    # Scan borrows (i64,u64,u128); sentinel comparison and branch, min/max,
    # two adds, four field updates and read/replace referents. SHA internals open.
    scan = 2 * (1 + 2 * 32) + decode + 32 + ctl(8 + 8 + 1 + 1, 2)
    scan += 2 * call(32) + ctl(24) + ctl(48) + 4 + 2 * (4 * 8 + 2 * 8 + 2 * 16)
    use = 2 * (1 + 2 * 56) + decode + 8
    # Streaming contraction itself excluded. No second decode per component.
    census = qwen_4_plus_2_ledger()
    live = census["live_units"]
    trace = list(schedule())
    reads = [n for _, kind, n in trace if kind != "inline_norm"]
    matrix = sum(n for _, kind, n in trace if kind not in ("bias", "inline_norm"))
    assert matrix == 1_260_191_744
    plain = (151936 * 896 + 24 * (896**2 + 128 * 896 + 3 * 4864 * 896))
    closes = 151936 + 24 * (896 + 128 + 2 * 4864 + 896)
    assert plain * 1411 + closes * 762 == census["partial_units"]["geometry_scan"]
    source_bytes = census["byte_counts"]["checkpoint_bf16_tensor_extent"]
    frames = census["geometry"]["frames"]
    visits = sum((n + FRAME_WORDS - 1) // FRAME_WORDS for n in reads)
    blocks = census["block_span_reconciliation"]
    # Unix lifecycle K+V only (public_file_lifecycle_tests::independent_remaining).
    # Failure substitutes pending discard (4+33), never a second release.
    partial = {
        "plain_scan": plain * scan + closes * 762,
        "checked_scan_carried": census["partial_units"]["checked_scan"],
        "block_norm_including_pending_span_slots": blocks["norm_partial_work"],
        "inline_gamma": census["partial_units"]["inline_gamma_verification"],
        "single_byte_writer_min": 2 * source_bytes + frames * (27 + 46 * 384),
        "file_lifecycle_calls_visits": 290 * (56 + 320 + 15 + 102 + 2 + 14 + 4 + 26),
        "canonical_f32_q18_hash_views": 12 * census["geometry"]["source_words"],
        "physical_eof": 64 * source_bytes + 4096 * (290 + frames) + 4 * 8192 * 290,
        "authenticated_reads": 64 * 2 * sum(reads) + 4096 * visits,
        "virtual_decode": use * sum(reads),
    }
    # Payload union, not peak RSS. Pending block slots counted within final
    # exact capacities; add one live Q/K MatrixScan column vector.
    payload = {
        "commitments": frames * 32, "table": 65536 * 32,
        "gamma": 49 * 896 * 8, "norm_records": blocks["block_finishes"] * 48,
        "pending_columns": 896 * 16, "windows": FRAME_WORDS * (2 + 4 + 8),
    }
    resident = sum(payload.values())
    room = live["remaining_after_conditional_reprice"]
    runtime = partial["authenticated_reads"] + partial["virtual_decode"]
    # Even discarding all checked lanes, vector reads, writer, canonical hashes,
    # lifecycle, fixed authentication controls and norm work cannot save this loop.
    excess = plain * scan + matrix * (use + 128) + 64 * source_bytes - room
    assert excess > 0
    return {
        "rates": {"scan": scan, "use": use},
        "matrix_words": matrix, "bias_words": sum(reads) - matrix,
        "gamma_inline_words": sum(n for _, k, n in trace if k == "inline_norm"),
        "use_frames": visits, "use_bytes": 2 * sum(reads),
        "physical_bytes_write_then_eof_each": source_bytes,
        "lock_tensor_bytes": 4 * source_bytes,
        "partial_payload": payload, "partial_resident_one_three": [resident, 3 * resident],
        "disk_backing_one_three": [source_bytes, 3 * source_bytes],
        "existing_control_screen": live,
        "block_scan_entries_spans": [blocks["source_append_entries"], blocks["core_append_spans"]],
        "import_partial": sum(partial.values()) - runtime, "runtime_partial": runtime,
        "conditional_room": room, "partial_units": partial,
        "excess": sum(partial.values()) - room,
        "plain_and_matrix_only_excess": excess,
    }


if __name__ == "__main__":
    check_lookup()
    print(json.dumps({"accepted_codes": check(), **ledger()}, indent=2))
