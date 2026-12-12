"""Generated PUMA scanner control; run with `python examples/benchmarks/puma_scanner_geometry.py`.

Counts describe operations reached in this control, not Rust throughput or
source-work units. Pass --qwen-4-plus-2-ledger to reproduce the separate
metadata-only source-work reconciliation. Neither mode reads a checkpoint.
"""

import argparse
import hashlib
import json
import math
import struct
from dataclasses import asdict, dataclass

FRAME_WORDS = 4096
FRAME_BYTES = FRAME_WORDS * 8
SLAB_BYTES = 4 * FRAME_BYTES
LOOKUP_TILE_ROWS = 128
Q18_SHIFT = 18
MAX_WORD = 1 << 40


@dataclass
class Counts:
    geometry_proofs: int = 0
    accumulator_checks: int = 0
    q18_checks: int = 0
    sha_updates: int = 0


def oracle_q18(bits):
    """Compute truncation and the pre-truncation range test from F32 bits."""
    exponent = (bits >> 23) & 255
    if exponent == 255:
        raise ValueError("nonfinite F32")
    mantissa = bits & 0x7F_FFFF
    if exponent:
        mantissa |= 1 << 23
    shift = max(exponent, 1) - 127 - 23 + Q18_SHIFT
    if shift >= 0:
        magnitude = mantissa << shift
        if magnitude > MAX_WORD:
            raise ValueError("Q18 range")
    else:
        if mantissa > MAX_WORD << -shift:
            raise ValueError("Q18 range")
        magnitude = mantissa >> -shift
    return -magnitude if bits >> 31 else magnitude


def framed_q18(raw):
    # Power-of-two scaling is exact for in-range F32 values. Any F32
    # multiplication overflow would already exceed MAX_WORD in this control.
    scaled = struct.unpack("<f", raw)[0] * (1 << Q18_SHIFT)
    if not math.isfinite(scaled) or abs(scaled) > MAX_WORD:
        raise ValueError("Q18 range")
    return int(scaled)


def prove_geometry(rows, columns, counts):
    counts.geometry_proofs += 1
    row_l1 = columns * MAX_WORD
    return (
        rows > 0 and columns > 0
        and row_l1 < 1 << 64
        and columns * MAX_WORD**2 < 1 << 128
        and rows * row_l1**2 < 1 << 128
    )


def checked(value, bits, counts):
    counts.accumulator_checks += 1
    if not 0 <= value < 1 << bits:
        raise OverflowError("accumulator")
    return value


def hash_update(sha, payload, counts):
    counts.sha_updates += 1
    sha.update(payload)


def scalar(raw_words, columns):
    counts = Counts()
    accepted = []
    sha = hashlib.sha256()
    row_l1 = row_l2 = max_l1 = max_l2 = energy = 0
    invalid = None
    for index, raw in enumerate(raw_words):
        counts.q18_checks += 1
        try:
            word = oracle_q18(int.from_bytes(raw, "little"))
        except ValueError:
            invalid = index
            break
        accepted.append(word)
        hash_update(sha, struct.pack("<q", word), counts)
        row_l1 = checked(row_l1 + abs(word), 64, counts)
        row_l2 = checked(row_l2 + word**2, 128, counts)
        if (index + 1) % columns == 0:
            max_l1, max_l2 = max(max_l1, row_l1), max(max_l2, row_l2)
            energy = checked(energy + row_l1**2, 128, counts)
            row_l1 = row_l2 = 0
    committed = len(accepted) if invalid is None else invalid // FRAME_WORDS * FRAME_WORDS
    return (
        b"".join(struct.pack("<q", word) for word in accepted),
        (min(accepted), max(accepted), max_l1, max_l2, energy, row_l1, row_l2),
        sha.digest(), invalid, committed, counts,
    )


def framed(raw_words, rows, columns):
    counts = Counts()
    if rows * columns != len(raw_words) or not prove_geometry(rows, columns, counts):
        raise ValueError("geometry")
    sha = hashlib.sha256()
    accepted = bytearray()
    row_l1 = row_l2 = max_l1 = max_l2 = energy = 0
    lower, upper = MAX_WORD, -MAX_WORD
    invalid = None
    committed = 0
    for offset in range(0, len(raw_words), FRAME_WORDS):
        frame = bytearray()
        for index, raw in enumerate(raw_words[offset:offset + FRAME_WORDS], offset):
            counts.q18_checks += 1
            try:
                word = framed_q18(raw)
            except ValueError:
                invalid = index
                break
            frame.extend(struct.pack("<q", word))
            lower, upper = min(lower, word), max(upper, word)
            row_l1 += abs(word)
            row_l2 += word * word
            if (index + 1) % columns == 0:
                max_l1, max_l2 = max(max_l1, row_l1), max(max_l2, row_l2)
                energy += row_l1 * row_l1
                row_l1 = row_l2 = 0
        if frame:
            hash_update(sha, frame, counts)
            accepted.extend(frame)
        if invalid is not None:
            break
        committed += len(frame) // 8
    return (
        accepted, (lower, upper, max_l1, max_l2, energy, row_l1, row_l2),
        sha.digest(), invalid, committed, counts,
    )


def norm_spans(offset, count, block_words):
    """Split one ordered frame at the same boundaries as BlockScan::append."""
    end = offset + count
    while offset < end:
        next_offset = min(end, (offset // block_words + 1) * block_words)
        yield offset, next_offset
        offset = next_offset


def oracle_blocks(words, rows, columns, block_rows):
    matrix = [words[i:i + columns] for i in range(0, rows * columns, columns)]
    certificates = []
    for i in range(0, rows, block_rows):
        block = matrix[i:i + block_rows]
        certificates.append((
            max(sum(map(abs, row)) for row in block),
            max(sum(map(abs, column)) for column in zip(*block, strict=True)),
            sum(word**2 for row in block for word in row),
        ))
    return certificates


def span_control(raw, rows, columns, block_rows, norm_fault=False):
    """Generated transaction model; one norm-owner entry per accepted frame."""
    count = rows * columns
    assert len(raw) == count * 4
    block_words = block_rows * columns
    staged = bytearray()
    accepted_sha = hashlib.sha256()
    records = []
    column_l1 = [0] * columns
    row_l1 = max_row_l1 = energy = frames = spans = 0
    for offset in range(0, count, FRAME_WORDS):
        end = min(count, offset + FRAME_WORDS)
        frame_words = []
        for index in range(offset, end):
            try:
                frame_words.append(framed_q18(raw[4 * index:4 * (index + 1)]))
            except ValueError:
                break
        frame = struct.pack(f"<{len(frame_words)}q", *frame_words)
        accepted_sha.update(frame)
        if len(frame_words) != end - offset:
            return None, accepted_sha.digest(), len(staged) // 8, frames, spans
        frames += 1
        for left, right in norm_spans(offset, end - offset, block_words):
            spans += 1
            for index in range(left, right):
                if norm_fault and index == count - 1:
                    return None, accepted_sha.digest(), len(staged) // 8, frames, spans
                word = frame_words[index - offset]
                column = index % columns
                column_l1[column] += abs(word)
                row_l1 += abs(word)
                energy += word * word
                if column + 1 == columns:
                    max_row_l1 = max(max_row_l1, row_l1)
                    row_l1 = 0
            if right % block_words == 0 or right == count:
                records.append((max_row_l1, max(column_l1), energy))
                column_l1 = [0] * columns
                max_row_l1 = energy = 0
        staged.extend(frame)
    return (bytes(staged), records), accepted_sha.digest(), count, frames, spans


def check_norm_spans():
    rows, columns, block_rows = 134, 67, 17
    count = rows * columns
    raw = b"".join(
        struct.pack("<f", 0.0 if index == count - 1 else (index % 47 - 23) / 37)
        for index in range(count)
    )
    words = [oracle_q18(bits) for (bits,) in struct.iter_unpack("<I", raw)]
    encoded = struct.pack(f"<{count}q", *words)
    expected = oracle_blocks(words, rows, columns, block_rows)
    publication, digest, committed, frames, spans = span_control(raw, rows, columns, block_rows)
    assert publication == (encoded, expected)
    assert digest == hashlib.sha256(encoded).digest()
    assert (committed, frames, spans, len(expected)) == (count, 3, 10, 8)
    # Refused final frame has an accepted-prefix diagnostic, no staged write,
    # and no finalized certificates. A norm refusal also aborts after encoding.
    for invalid in (math.nan, float(1 << 23)):
        bad_raw = raw[:-4] + struct.pack("<f", invalid)
        refused, prefix_sha, committed, _, _ = span_control(bad_raw, rows, columns, block_rows)
        assert refused is None and committed == 2 * FRAME_WORDS
        assert prefix_sha == hashlib.sha256(encoded[:-8]).digest()
    refused, prefix_sha, committed, _, _ = span_control(raw, rows, columns, block_rows, norm_fault=True)
    assert refused is None and committed == 2 * FRAME_WORDS and prefix_sha == digest

    def accept_eof(raw_backing, encoded_backing, complete):
        return (
            complete and len(raw_backing) == len(raw) and len(encoded_backing) == len(encoded)
            and hashlib.sha256(raw_backing).digest() == hashlib.sha256(raw).digest()
            and hashlib.sha256(encoded_backing).digest() == digest
        )

    assert accept_eof(raw, encoded, True)
    signed_zero = raw[:-4] + struct.pack("<f", -0.0)
    assert framed_q18(signed_zero[-4:]) == words[-1]
    assert not accept_eof(signed_zero, encoded, True)
    assert not accept_eof(raw, encoded[:-1] + b"\x01", True)
    assert not accept_eof(raw, encoded[:-1], True)
    assert not accept_eof(raw, encoded, False)
    return {"words": count, "frames": frames, "spans": spans, "blocks": len(expected),
            "sha256": digest.hex(), "controls": "exact, late encoder/norm faults, raw/encoded/EOF refusal"}


def i64le_remaining_work_floor(norm_words, fast_words, frames, room):
    """Independently count omitted work for the unchanged scanner composition."""
    assert fast_words % FRAME_WORDS == 0
    # integer_bounds.rs: minimum payload extent on the pinned 64-bit target.
    # Pending: Vec header + 3 usize + 5 u128. Each enum slot below must
    # accommodate its largest payload; discriminants, padding and small
    # endpoints can only increase the original quote.
    core_pending = 24 + 3 * 8 + 5 * 16
    core_entry = 7 * core_pending + 24 * 8 + (8 + 8 + 2 * 4 + 12 + 4 + 4 + 8)
    core_value = 4 * 8 + (32 + 5 + 6 + 5) * 16 + 24 * 8 + (8 + 8 + 12 + 4 * 8 + 4 + 12 + 8)
    # source_norms.rs: KN + 48, and the adapter V. Source Pending adds
    # four usize and a Vec header around the optional matrix scan.
    source_pending = 4 * 8 + core_pending + 24
    source_append = 5 * source_pending + 32 * 8 + 16 + 3 * 16 + 48
    adapter_append = 2 * 8 + 2 * 8 + 2 * 16 + 8
    norm_singletons = norm_words * (source_append + adapter_append + core_entry + core_value)

    # Fixed-lane successful quote excludes referent traffic and all scratch.
    # Count only the fast matrix branch: original F32 read, Q18 store, scanner
    # SHA read, and full-frame zero-init/wipe. Writer write/SHA already in floor.
    scanner_views = fast_words * (4 + 8 + 8)
    scratch = (fast_words // FRAME_WORDS) * 2 * FRAME_WORDS * 8
    # public_byte_write_logical_quote_v1: both writers still own H+V=27
    # per frame and 46*F control work. Leave the private typed slot size F open.
    writer_calls_and_visits = 2 * frames * 27
    additional = norm_singletons + scanner_views + scratch + writer_calls_and_visits
    return {
        "norm_singletons": norm_words,
        "norm_partial_units_per_singleton": source_append + adapter_append + core_entry + core_value,
        "norm_partial_core_value_units": core_value,
        "norm_singleton_work_lower_bound": norm_singletons,
        "fast_scanner_f32_q18_and_sha_views": scanner_views,
        "fast_scanner_frame_zero_init_and_wipe": scratch,
        "byte_writer_calls_and_visits_only": writer_calls_and_visits,
        "signed_i8_maximum_work_for_i64le": 0,
        "additional_work_lower_bound": additional,
        "over_remaining_before_other_controls": additional - room,
    }


def span_reconciliation(geometries, tensor_count, frames, encoded_bytes, room, prior):
    norm_frames = spans = blocks = rows_seen = columns_seen = 0
    internal_cuts = continuing_frames = short_tensor_frames = short_blocks = 0
    for rows, columns, block_rows in geometries:
        words = rows * columns
        block_words = block_rows * columns
        for left in range(0, words, FRAME_WORDS):
            count = min(words - left, FRAME_WORDS)
            frame_spans = list(norm_spans(left, count, block_words))
            norm_frames += 1
            continuing_frames += left % block_words != 0
            short_tensor_frames += count != FRAME_WORDS
            spans += len(frame_spans)
            internal_cuts += len(frame_spans) - 1
        block_count = (rows + block_rows - 1) // block_rows
        blocks += block_count
        rows_seen += rows
        columns_seen += block_count * columns
        short_blocks += rows % block_rows != 0

    # Same conservative core minima as c558b50a. Source K_N was a union
    # for a singleton call (outer entry plus one inner iteration): keep it
    # per span as a reservation while a split source-span quote is absent.
    rate = prior["norm_partial_units_per_singleton"]
    core_value = prior["norm_partial_core_value_units"]
    norm_base = prior["norm_singletons"] * core_value + spans * (rate - core_value)
    core_row_close = rows_seen * (12 * 16 + 2 * 4 + 2 * 2)
    fast_payload = prior["fast_scanner_f32_q18_and_sha_views"]
    fast_payload += prior["fast_scanner_frame_zero_init_and_wipe"]
    # Six writer storage/Pending containers in BYTE_WRITE_FIXED_BYTES.
    # Each must fit directory (fat Arc), size/written, expected digest. Ignore
    # SHA state, file, tags, padding, and non-container slots for this floor.
    writer_f_min = 6 * (16 + 2 * 8 + 32)
    writer_fixed = 2 * frames * (27 + 46 * writer_f_min)
    # Same authorized SHA read schedule as the fixture (64 * actual bytes),
    # with one exact attempt per 32 KiB encoded frame and separate scratch.
    # This is one concrete carry-forward tariff, not a cryptographic lower bound.
    verify_fixed = 4096 * (tensor_count + frames) + 4 * FRAME_WORDS * 8 * tensor_count
    verify_tariff = verify_fixed + 64 * encoded_bytes
    before_verify = norm_base + core_row_close + fast_payload + writer_fixed
    assert (norm_frames, spans, blocks, rows_seen, columns_seen) == (5424, 5760, 768, 49152, 344448)
    return {
        "source_append_entries": norm_frames,
        "core_append_spans": spans,
        "in_frame_block_cuts": internal_cuts,
        "frames_continuing_a_partial_block": continuing_frames,
        "short_tensor_frames": short_tensor_frames,
        "short_final_blocks": short_blocks,
        "row_closes": rows_seen,
        "block_finishes": blocks,
        "block_successors": blocks - len(geometries),
        "core_column_initializes_and_reads_each": columns_seen,
        "source_constructors_and_final_validations_each": len(geometries),
        "final_validation_block_visits": blocks,
        "norm_partial_work": norm_base + core_row_close,
        "fast_scanner_views_and_scratch": fast_payload,
        "byte_writer_fixed_partial_work": writer_fixed,
        "encoded_verification_attempts": frames,
        "encoded_verification_bytes": encoded_bytes,
        "encoded_verification_same_fixture_tariff": verify_tariff,
        "remaining_before_encoded_verify_and_open_terms": room - before_verify,
        "max_encoded_units_per_byte_before_open_terms": (room - before_verify - verify_fixed) // encoded_bytes,
        "over_remaining_at_same_verify_tariff_before_open_terms": before_verify + verify_tariff - room,
    }


def verified_window_screen(tensor_sizes, gamma_words, blocks, frames, room):
    """Best case for same-buffer EOF/use; controls and native storage stay open."""
    cap = 64 * 1024 * 1024
    frame = FRAME_WORDS * 8
    encoded = 8 * sum(tensor_sizes)
    tied_table = 8 * tensor_sizes[0]
    owner_payload = 32 * frames + 8 * gamma_words + 3 * 16 * blocks
    # Give the disk route all possible reuse credit: no later reads, no extra
    # staging copy and no verification control or scratch work. EOF still
    # needs one physical byte visit, at the existing receipt fixture rate.
    eof_byte_work = 64 * encoded
    return {
        "allocation_cap_bytes": cap,
        "raw_and_encoded_backing_extent_bytes": encoded // 2 + encoded,
        "frame_digest_payload_bytes": 32 * frames,
        "inline_gamma_and_norm_record_payload_bytes": owner_payload - 32 * frames,
        "owner_payload_bytes_before_maps_and_handles": owner_payload,
        "scratch_raw_f32_window_bytes": frame // 2,
        "scratch_encoded_q18_window_bytes": frame,
        "scratch_raw_plus_q18_if_overlapping_bytes": frame // 2 + frame,
        "scratch_with_additional_i64_to_le_frame_copy_bytes": frame // 2 + 2 * frame,
        "additional_consumer_staging_copy_bytes_per_full_frame": 0,
        "resident_encoded_payload_over_cap_bytes": encoded - cap,
        # Even if the whole cap were available for verified encoded payload
        # alone, a later full tied readout could not keep every verified byte.
        "tied_readout_bytes_outside_max_possible_retention": tied_table - cap,
        "encoded_eof_64_units_per_byte_only": eof_byte_work,
        "over_room_even_with_zero_later_reads_and_copy_work": eof_byte_work - room,
    }


@dataclass
class ReadTrace:
    ranges: int = 0
    requested_bytes: int = 0
    attempts: int = 0
    physical_bytes: int = 0
    tail_windows: int = 0

    def visit(self, extent, start, end, window):
        assert 0 <= start < end <= extent
        self.ranges += 1
        self.requested_bytes += end - start
        for offset in range(start - start % window, end, window):
            length = min(window, extent - offset)
            self.attempts += 1
            self.physical_bytes += length
            self.tail_windows += length < window


def authentication_screen(table, body, biases, gamma, width, blocks, remaining, room):
    """Replay public consumer ranges for one owner, assuming successful 4+2.

    Trace uses proposed lexical loans at the consumer range boundary, not
    inside each existing 64 KiB read in Core streamed_matrix::accumulate.
    Neither native custody nor any read quote is established by this replay.
    """
    tensor_bytes = [table, *body, *biases, *gamma]
    encoded = sum(tensor_bytes)
    tile = LOOKUP_TILE_ROWS * width * 8
    assert tile == 7 * SLAB_BYTES and table % tile == 0
    parties = 3
    files = 2 * len(tensor_bytes)
    scanner_frames = sum((extent + FRAME_BYTES - 1) // FRAME_BYTES for extent in tensor_bytes)
    lifecycle = {
        "scope": "one owner, successful two-file route; carried-forward raw checks",
        "create_computed_in": files,
        "finish_file": files,
        "write_typed_scanner_frames": 2 * scanner_frames,
        "receipt_moves": len(tensor_bytes),
        "import_eof_publications": 1,
        "release_snapshot_handle_base": files,
        "release_last_file_backing": files,
        "directory_path_calls_upper_bound": 3 * files,
        "directory_check_calls_upper_bound": files,
        "core_lifecycle_quote_formula": (
            f"{files} * sum(total_work(create_computed_in, finish_file, "
            "release_snapshot_handle, release_last_file_backing)) for File,()"
        ),
        "refusal": (
            "Reserve longest reached prefix plus remaining owners; discard_pending_file "
            "only for still-pending writers, not failed write/finish leaves. Include "
            "extra handle releases and last backing/directory/controller retirement."
        ),
    }
    arms = {}
    for window in (FRAME_BYTES, SLAB_BYTES):
        eof = ReadTrace()
        for extent in tensor_bytes:
            eof.visit(extent, 0, extent, window)
        stages = {}
        legacy_matrix_reads = ReadTrace()
        for prefix in (4, 5):
            lookup, matrices, offsets, readout = (ReadTrace() for _ in range(4))
            for start in range(0, table, tile):
                end = min(table, start + tile)
                lookup.visit(table, start, end, window)
                for chunk in range(start, end, 64 << 10):
                    legacy_matrix_reads.visit(table, chunk, min(end, chunk + (64 << 10)), window)
            for extent in body:
                matrices.visit(extent, 0, extent, window)
            for extent in biases:
                offsets.visit(extent, 0, extent, window)
            readout.visit(table, 0, table, window)
            for extent in [*body, table]:
                for chunk in range(0, extent, 64 << 10):
                    legacy_matrix_reads.visit(extent, chunk, min(extent, chunk + (64 << 10)), window)
            stages[prefix] = {"lookup": lookup, "body": matrices, "bias": offsets, "readout": readout}
        use = ReadTrace(**{
            field: sum(getattr(trace, field) for stage in stages.values() for trace in stage.values())
            for field in asdict(eof)
        })
        # Independent stage totals: all tensors but inline gamma, plus tied
        # head again. This equality holds only for the aligned lexical replay.
        assert use.physical_bytes == use.requested_bytes == 2 * (encoded - sum(gamma) + table)
        assert eof.attempts == sum((extent + window - 1) // window for extent in tensor_bytes)
        tail_lengths = [extent % window for extent in tensor_bytes if extent % window]
        assert eof.tail_windows == len(tail_lengths)
        assert use.attempts == 2 * (eof.attempts - len(gamma) + table // window)
        assert eof.physical_bytes == eof.requested_bytes == encoded
        legacy_amplification = legacy_matrix_reads.physical_bytes - (
            use.requested_bytes - 2 * sum(biases)
        )

        # Keep Astra's sensitivity comparable: issue SHA costs one view per
        # byte, EOF and use share rate, borrow scratch policy from prior EOF
        # fixture. Fixed covers attempt+per-tensor EOF only, not whole lifecycle.
        byte_basis = eof.physical_bytes + use.physical_bytes
        fixed = 4096 * (eof.attempts + use.attempts + len(tensor_bytes))
        fixed += 4 * window * len(tensor_bytes)
        rate_room = room - encoded - fixed
        deficit = 64 * byte_basis - rate_room
        owner_payload = 32 * eof.attempts + sum(gamma) + 3 * 16 * blocks
        norm_columns = 16 * width
        scanner_overlap = FRAME_BYTES // 2 + 2 * FRAME_BYTES
        payload_union = owner_payload + norm_columns + scanner_overlap + window
        arms[window] = {
            "issue": {
                "scanner_frame_updates": scanner_frames,
                "authentication_digests": eof.attempts,
                "extra_sha_input_bytes": encoded,
                "digest_table_bytes": 32 * eof.attempts,
            },
            "physical_eof": asdict(eof),
            "physical_eof_tail_bytes": sum(tail_lengths),
            "prefixes": {n: {edge: asdict(trace) for edge, trace in stage.items()}
                         for n, stage in stages.items()},
            "use": asdict(use),
            "extent_observations_at_two_per_range_eof_and_use": 2 * (eof.ranges + use.ranges),
            "scalar_8_byte_full_window_amplification": window // 8,
            "if_wrapping_each_legacy_64KiB_matrix_or_lookup_read": {
                **asdict(legacy_matrix_reads),
                "extra_physical_bytes_excludes_bias": legacy_amplification,
            },
            "owner_overlap": {
                "persistent_digest_gamma_norm_payload": owner_payload,
                "one_norm_column_accumulator": norm_columns,
                "scanner_windows_if_overlapped": scanner_overlap,
                "one_reader_window": window,
                "one_owner_payload_union": payload_union,
                "one_owner_room_against_64MiB_before_other_owners": (64 << 20) - payload_union,
                "three_party_payload_union": parties * payload_union,
                "extra_bytes_per_concurrent_reader_window": window,
                "extra_persistent_bytes_per_retiring_owner": owner_payload,
                "one_owner_disk_extent": encoded // 2 + encoded,
                "three_owner_disk_extent": parties * (encoded // 2 + encoded),
            },
            "conditional_tariff": {
                "combined_physical_eof_and_use_bytes": byte_basis,
                "issue_sha_byte_views_at_one_unqualified_unit": encoded,
                "additional_eof_digest_sha_byte_views_in_generated_control": encoded,
                "fixture_fixed_allowance": fixed,
                "room_for_eof_and_use_byte_tariff_before_open_costs": rate_room,
                "break_even_work_per_byte_before_open_costs": rate_room / byte_basis,
                "break_even_if_extra_eof_digest_visit_costs_one_unit": (rate_room - encoded) / byte_basis,
                "whole_units_per_byte_ceiling_before_open_costs": rate_room // byte_basis,
                "deficit_at_fixture_64_units_per_byte": deficit,
                "partial_work_at_64_units_per_byte": remaining + deficit,
                "room_at_unqualified_2_units_per_byte": rate_room - 2 * byte_basis,
                "current_tariff_fits": deficit <= 0,
            },
        }
    return {
        "scope": (
            "metadata trace per source owner/party for successful hypothetical 4+2, "
            "not observed syscalls, disk traffic, timing, complete quote, or admission"
        ),
        "schedule": (
            "prefixes 4 and 5 each stream every 128-row lookup tile, seven body matrices "
            "and three bias tensors per layer, and the tied readout once. Each operation "
            "shares its scan across rows and both replicated components. Inline gamma "
            "does not read backing during use; no coefficient gather in this trace."
        ),
        "core_read_boundary": (
            "public_file.rs read_authorized bounds dst to 1 MiB and authorizes each "
            "remaining suffix before descriptor/read; positive short can propose "
            "another attempt, zero/oversize/backend error refuses. One exact attempt "
            "per window needs a caller gate. One-shot native leaf is macOS-only. "
            "No digest, loan or qualified read pricing."
        ),
        "lifecycle": lifecycle,
        "arms_by_window_bytes": arms,
        "open_costs": [
            "target K/V/P for authorization/read, SHA update/finalize/compare, same-buffer "
            "loan/release, extent observations and scratch init/wipe/retirement",
            "EOF above grants full tensor SHA alone; checking the per-window digest "
            "too as in the generated control adds another full encoded SHA input visit",
            "table binding, digest writes, receipt/EOF, filesystem and directory interior "
            "and lifecycle, caller authorization and worst-prefix failure",
            "map/handle/controller/graph and retiring-owner overlap, extra concurrent "
            "reader windows, allocator/physical storage and write exclusion through commit",
            "scalar or irregular consumer reads outside this trace and actual per-role "
            "custody/execution; no cross-prefix/tied verification credit",
        ],
    }


def qwen_4_plus_2_plain_matrices():
    """Public matrix geometry eligible for the no-gamma/no-norm fixed loop."""
    layers, width, intermediate, kv, vocab = 24, 896, 4864, 128, 151_936
    # The embedding and LM head share one source tensor.
    return [(vocab, width)] + layers * [
        (width, width), (kv, width), (intermediate, width),
        (width, intermediate), (intermediate, width),
    ]


def qwen_4_plus_2_ledger():
    """Reconcile disjoint, partial quotes; do not use these for admission."""
    layers, width, kv, vocab = 24, 896, 128, 151_936
    matrices = qwen_4_plus_2_plain_matrices()
    qk = layers * [(width, width), (kv, width)]
    biases = layers * [width, kv, kv]
    gamma = [width] * (2 * layers + 1)
    matrix_words = sum(rows * columns for rows, columns in matrices)
    qk_words = sum(rows * columns for rows, columns in qk)
    vector_words = sum(biases) + sum(gamma)
    words = matrix_words + qk_words + vector_words
    tensor_sizes = [rows * columns for rows, columns in matrices + qk] + biases + gamma
    frames = sum((size + FRAME_WORDS - 1) // FRAME_WORDS for size in tensor_sizes)
    assert (len(tensor_sizes), words, frames) == (290, 494_032_768, 120_717)
    assert all(rows * columns % FRAME_WORDS == 0 for rows, columns in matrices + qk)
    raw_bytes, q18_bytes = words * 4, words * 8

    # Recorded native witness from 9a54e00e; removing the unused width-square
    # operand here is counterfactual. The live debit is still the full number.
    cap = 1_000_000_000_000
    entry_remaining = 982_325_138_312
    live_constructor = 5_910_809_640_521
    width_square = 256 * (vocab + 1)**2
    remaining = entry_remaining - (live_constructor - width_square)

    # The 64-bit successful-lane rates in compact_publisher_scan_quote.rs,
    # plus the checked word envelopes from the pinned census for other tensors.
    geometry_scan = 1411 * matrix_words + 762 * sum(rows for rows, _ in matrices)
    checked_scan = 3942 * qk_words + 2323 * vector_words
    # ScannerReceipt::verify_raw plus inline gamma verification at adoption.
    # This fixture allows one exact positional reread per frame.
    raw_verification = 4096 * (len(tensor_sizes) + frames) + 4 * 16384 * len(tensor_sizes)
    raw_verification += 64 * raw_bytes
    gamma_verification = 4096 * (len(gamma) + sum(gamma))
    common = geometry_scan + checked_scan + raw_verification + gamma_verification

    # 64-bit coefficient write_typed leaf: 32 + 54*1403 fixed, plus two
    # write/hash views and 134 statistic callback units per byte.
    # The byte-only write_typed leaf substitutes 27 + 46*F + 2*n, where F
    # is target layout size. Keep F explicit; the prior partial omitted it.
    coefficient_fixed = 32 + 54 * 1403
    coefficient_rate = 2 + 134
    coefficient_write = coefficient_fixed * frames + coefficient_rate * q18_bytes
    replay_write = coefficient_fixed * (frames - len(gamma))
    replay_write += coefficient_rate * (q18_bytes - 8 * sum(gamma))
    receipt_partial = common + 2 * raw_bytes + coefficient_write
    typed_i64le_floor = common + 2 * (raw_bytes + q18_bytes)
    assert (receipt_partial - remaining, replay_write) == (449_746_154_283, 546_605_794_424)
    # The 96 block-certificate requests cover Q/K matrices and Q/K biases;
    # the V bias and inline gamma tensors don't run BlockScan.
    norm_words = qk_words + layers * (width + kv)
    i64le = i64le_remaining_work_floor(norm_words, matrix_words, frames, remaining - typed_i64le_floor)
    assert (norm_words, i64le["over_remaining_before_other_controls"]) == (22_044_672, 6_821_548_799)
    block_geometries = [(rows, cols, 64) for rows, cols in qk + layers * [(width, 1), (kv, 1)]]
    spans = span_reconciliation(block_geometries, len(tensor_sizes), frames, q18_bytes,
                                remaining - typed_i64le_floor, i64le)
    authentication = authentication_screen(
        vocab * width * 8,
        [rows * columns * 8 for rows, columns in matrices[1:] + qk],
        [size * 8 for size in biases],
        [size * 8 for size in gamma],
        width,
        spans["block_finishes"],
        remaining,
        spans["remaining_before_encoded_verify_and_open_terms"],
    )
    return {
        "scope": "pinned Qwen 4+2, 64-bit logical work, incomplete; never admission",
        "geometry": {"tensors": len(tensor_sizes), "source_words": words, "frames": frames},
        "byte_counts": {
            "canonical_f32_raw_snapshot": raw_bytes,
            "q18_encoded": q18_bytes,
            "checkpoint_bf16_tensor_extent": words * 2,
            # Two lock passes at admission, two around population. Tensor
            # bytes only: headers and other locked files add more I/O.
            "checkpoint_bf16_tensor_bytes_across_source_lock_passes": 4 * words * 2,
        },
        "live_units": {
            "cap": cap,
            "constructor_remaining_before_debit": entry_remaining,
            "constructor_requested": live_constructor,
            "constructor_deficit": live_constructor - entry_remaining,
            "constructor_unused_width_square": width_square,
            "remaining_after_conditional_reprice": remaining,
            "conditional_full_append_without_width_square": 256 * (678 + 1)**2 * (16384 + 1),
            "conditional_seal_without_width_square": 256 * (678 + 1)**2 * (words + 4 + 1),
        },
        "partial_units": {
            "geometry_scan": geometry_scan,
            "checked_scan": checked_scan,
            "independent_raw_read_and_hash": raw_verification,
            "inline_gamma_verification": gamma_verification,
            "raw_write_byte_views": 2 * raw_bytes,
            "encoded_coefficient_write": coefficient_write,
            "encoded_coefficient_statistic_callback_within_write": 134 * q18_bytes,
            "legacy_replay_encoded_writes_avoided_by_receipt": replay_write,
            "geometry_plus_receipt": receipt_partial,
            "geometry_plus_receipt_over_remaining": receipt_partial - remaining,
            "over_remaining_even_if_raw_verification_were_free": receipt_partial - remaining - raw_verification,
            "typed_i64le_floor": typed_i64le_floor,
            "typed_i64le_room_before_unpriced_work": remaining - typed_i64le_floor,
        },
        "typed_i64le_fixed_writer_controls_owed": f"{2 * frames} * (27 + 46 * F)",
        "typed_i64le_excluded_work_reconciliation": i64le,
        "block_span_reconciliation": spans,
        "verified_window_screen": verified_window_screen(
            tensor_sizes, sum(gamma), spans["block_finishes"], frames,
            spans["remaining_before_encoded_verify_and_open_terms"],
        ),
        "authenticated_window_discriminator": authentication,
        "joint_physical_read_sensitivity": joint_physical_read_sensitivity(
            authentication["arms_by_window_bytes"][SLAB_BYTES],
            raw_bytes, q18_bytes, frames, raw_verification,
            spans["remaining_before_encoded_verify_and_open_terms"],
        ),
        "other_work_owed": ["remaining scanner and digest controls", "remaining norm and scratch work",
                            "writer typed slots and lifecycle", "adoption and EOF", "retirement"],
    }


def joint_physical_read_sensitivity(slab, raw_bytes, encoded_bytes, raw_frames, old_raw_debit, room):
    """Replace only the old raw verification fixture; retain all unaffected work."""
    issue_view = eof_view = encoded_bytes
    allowance = room + old_raw_debit - issue_view - eof_view
    physical_bytes = raw_bytes + slab["physical_eof"]["physical_bytes"] + slab["use"]["physical_bytes"]
    target = 8
    target_remainder = allowance - target * physical_bytes
    attempts = raw_frames + slab["physical_eof"]["attempts"] + slab["use"]["attempts"]
    observations = 2 * raw_frames + slab["extent_observations_at_two_per_range_eof_and_use"]
    loans = slab["use"]["attempts"]
    digest_checks = 2 * slab["physical_eof"]["ranges"] + slab["physical_eof"]["attempts"] + loans
    # Sensitivity inside the target envelope, with illustrative logical rates
    # only. Count a full scratch initialization and wipe per attempt even on
    # short tails, with the raw visit schedule inherited from the fixture.
    illustrative_units = {
        "read_destination_byte_view_at_one_unit": physical_bytes,
        "physical_sha_input_view_at_one_unit": physical_bytes,
        "attempt_and_extent_controls_at_4096_units_each": 4096 * (attempts + observations),
        "digest_finalize_controls_at_4096_and_comparison_at_32": (4096 + 32) * digest_checks,
        "loan_and_release_controls_at_4096_units_each": 4096 * 2 * loans,
        "scratch_initialization_and_wipe_at_one_unit_per_byte_each": 2 * attempts * SLAB_BYTES,
    }
    assert (allowance, physical_bytes, target_remainder) == (163_083_528_449, 16_010_369_536, 35_000_572_161)
    overlap = slab["owner_overlap"]
    digest_bytes = slab["issue"]["digest_table_bytes"]
    assert (digest_bytes, overlap["one_owner_payload_union"]) == (968_640, 1_584_064)
    return {
        "scope": "conditional 4+2 logical sensitivity; no native tariff, timing, or admission",
        "prior_room": room,
        "displaced_raw_fixture_debit": old_raw_debit,
        "issue_sha_views_at_one_unit": issue_view,
        "extra_eof_sha_views_at_one_unit": eof_view,
        "allowance_after_issue_and_eof_views": allowance,
        "raw_physical_bytes": raw_bytes,
        "encoded_eof_physical_bytes": slab["physical_eof"]["physical_bytes"],
        "encoded_use_physical_bytes_including_tied_head": slab["use"]["physical_bytes"],
        "total_physical_read_bytes": physical_bytes,
        "whole_charged_units_per_byte_ceiling_before_open_costs": allowance // physical_bytes,
        "all_in_amortized_target_units_per_byte": target,
        "room_at_target_before_unaffected_open_terms": target_remainder,
        "all_in_target_must_cover": {
            "one_attempt_read_slots_including_raw_frames": attempts,
            "extent_observation_slots": observations,
            "physical_read_write_to_scratch_and_sha_input_views_each": physical_bytes,
            "sha_finalizations_and_digest_comparisons": digest_checks,
            "max_use_loans_if_one_per_window": loans,
            "scratch_init_and_wipe_bytes_each_if_one_full_slab_per_attempt": attempts * SLAB_BYTES,
            "still_owed": "target control slots, loan/release, failure prefixes and retirement rates",
        },
        "illustrative_unqualified_units_inside_all_in_target": {
            **illustrative_units,
            "remaining_inside_target": target * physical_bytes - sum(illustrative_units.values()),
        },
        "64MiB_owner_payload": {
            "digest_table_bytes_in_union": digest_bytes,
            **overlap,
            "still_owed": "maps, handles, controller, graph, allocation and retiring-owner overhead",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-4-plus-2-ledger", action="store_true")
    if parser.parse_args().qwen_4_plus_2_ledger:
        print(json.dumps(qwen_4_plus_2_ledger(), indent=2))
        return
    print(json.dumps({"case": "norm_spans", **check_norm_spans()}))

    # At one column, the last admissible row count has energy below 2^128;
    # the next lands exactly on overflow. Check without allocating a tensor.
    energy_limit = 1 << (128 - 80)
    assert prove_geometry(energy_limit - 1, 1, Counts())
    assert not prove_geometry(energy_limit, 1, Counts())
    assert not prove_geometry(1, 1 << (64 - 40), Counts())

    rows, columns = 4097, 3
    # Signed zeros, smallest subnormal, nonintegral Q18, and exact endpoints.
    pattern = (0, 0x80000000, 1, 0x3EAAAAAB, 0xBEAAAAAB, 0x4A800000, 0xCA800000)
    source = [struct.pack("<I", pattern[i % len(pattern)]) for i in range(rows * columns)]
    assert FRAME_WORDS % columns != 0 and len(source) % FRAME_WORDS != 0
    for case, invalid, bad_bits in (
        ("complete", None, None),
        ("late_nonfinite", 2 * FRAME_WORDS - 1, 0x7FC00000),
        ("late_out_of_range", 2 * FRAME_WORDS - 1, 0x4A800001),
    ):
        words = source.copy()
        if invalid is not None:
            words[invalid] = struct.pack("<I", bad_bits)
        reference = scalar(words, columns)
        candidate = framed(words, rows, columns)
        assert reference[:-1] == candidate[:-1], case
        q18, _, digest, rejected, committed, counts = candidate
        accepted = len(q18) // 8
        assert rejected == invalid
        assert committed == (len(words) if invalid is None else FRAME_WORDS)
        assert hashlib.sha256(q18).digest() == digest
        assert counts.q18_checks == reference[-1].q18_checks == accepted + (invalid is not None)
        assert reference[-1].accumulator_checks == 2 * accepted + accepted // columns
        assert reference[-1].sha_updates == accepted
        assert counts.geometry_proofs == 1 and counts.accumulator_checks == 0
        assert counts.sha_updates == (accepted + FRAME_WORDS - 1) // FRAME_WORDS
        print(json.dumps({
            "case": case, "rows": rows, "columns": columns, "frame_words": FRAME_WORDS,
            "rejected_word": rejected, "committed_words": committed, "sha256": digest.hex(),
            "scalar": asdict(reference[-1]), "framed": asdict(counts),
        }))

    # Later Rust taps: count reached proof/dispatch and range checks in Scan;
    # count checked_add at its call sites, and scanner SHA updates at both the
    # successful-frame and valid-prefix sites. Count writer commits separately
    # from SHA updates; check importer EOF and retirement with the receipt test.


if __name__ == "__main__":
    main()
