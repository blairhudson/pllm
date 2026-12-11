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
        "norm_singleton_work_lower_bound": norm_singletons,
        "fast_scanner_f32_q18_and_sha_views": scanner_views,
        "fast_scanner_frame_zero_init_and_wipe": scratch,
        "byte_writer_calls_and_visits_only": writer_calls_and_visits,
        "signed_i8_maximum_work_for_i64le": 0,
        "additional_work_lower_bound": additional,
        "over_remaining_before_other_controls": additional - room,
    }


def qwen_4_plus_2_ledger():
    """Reconcile disjoint, partial quotes; do not use these for admission."""
    layers, width, intermediate, kv, vocab = 24, 896, 4864, 128, 151_936
    # Match pinned_qwen_metadata_inventory_and_legacy_negative_screen.
    # The embedding and LM head share one source tensor.
    matrices = [(vocab, width)] + layers * [
        (width, width), (kv, width), (intermediate, width),
        (width, intermediate), (intermediate, width),
    ]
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
        "other_work_owed": ["remaining scanner and digest controls", "remaining norm and scratch work",
                            "writer typed slots and lifecycle", "adoption and EOF", "retirement"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-4-plus-2-ledger", action="store_true")
    if parser.parse_args().qwen_4_plus_2_ledger:
        print(json.dumps(qwen_4_plus_2_ledger(), indent=2))
        return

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
