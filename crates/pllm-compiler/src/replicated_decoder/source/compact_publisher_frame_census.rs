//! Source-backed success census for one canonical frame. Independent of the
//! quote's per-lane rates and bounded by CHUNK, even for very large tensors.
//! Counts exposed events, not timings, syscalls, hash rounds, or failure work.
//! No source values or owner are needed and no append or replay is performed.
use super::*;

#[derive(Debug, Default, PartialEq, Eq)]
struct ScanEvents {
    raw_f32_bytes_read: usize,
    q18_conversions: usize,
    encoded_bytes_stored: usize,
    matrix_row_closures: usize,
    norm_append_calls: usize,
}

#[derive(Debug)]
pub struct FrameCensus {
    scan_per_pass: ScanEvents,
    gamma_bytes: usize,
    replay_encoded: Option<WriteEvents>,
}

/// `PublicFileWriter` success (`public_file.rs`): `write_all`, `complete_append`
/// SHA update, and `append_i8_stat`'s literal callback over every byte. `None`
/// represents a skipped writer, not a zero-length write.
#[derive(Debug, PartialEq, Eq)]
struct WriteEvents {
    write_all_calls: usize,
    write_input_bytes: usize,
    sha_updates: usize,
    sha_input_bytes: usize,
    signed_i8_stat_callbacks: usize,
}

impl WriteEvents {
    fn coefficient_writer(n: usize) -> Self {
        Self {
            write_all_calls: 1,
            write_input_bytes: n,
            sha_updates: 1,
            sha_input_bytes: n,
            signed_i8_stat_callbacks: n,
        }
    }

    fn check_typed_quote(&self, quote: Work) -> Q<()> {
        // Per callback: invocation + unsigned_abs (K), nine visits (V).
        // Fixed work also reserves error paths; payload views alone cost 2n.
        let callbacks = num(self.signed_i8_stat_callbacks)?;
        assert_eq!(quote.k, 6 + 2 * callbacks);
        assert_eq!(quote.v, 26 + 9 * callbacks);
        assert!(quote.p >= num(self.write_input_bytes + self.sha_input_bytes)? + callbacks);
        Ok(())
    }
}

/// Compare successful collection events to the typed payload-only quote.
/// Replay enumerates the ordinary F32 route separately; its String writer
/// shares success events with the typed writer but is not priced here.
pub fn report_frame(
    label: &str,
    shape: &[usize],
    gamma: bool,
    norm: Option<(usize, usize, usize)>,
    offset: usize,
) -> Q<FrameCensus> {
    let matrix = match shape {
        [_] => None,
        [rows, columns] => Some((*rows, *columns)),
        _ => return Err(QuoteError::Bounds),
    };
    let elements = shape.iter().copied().try_fold(1, times)?;
    if offset >= elements || offset % CHUNK != 0 {
        return Err(QuoteError::Bounds);
    }
    let geometry = ScanGeometry {
        elements,
        matrix,
        gamma,
        norm: norm.map(|(rows, columns, block_rows)| NormGeometry {
            rows,
            columns,
            block_rows,
        }),
    };
    validate(&geometry)?;
    let lanes = CHUNK.min(elements - offset);
    let mut scan = ScanEvents::default();
    // Scanner emit_scan! and replay append_frame_word_loop! consume one F32
    // lane and store one encoded word each. Replay checks the range and, for
    // inline gamma, equality; collection instead updates bounds and stores gamma.
    for index in offset..offset + lanes {
        scan.raw_f32_bytes_read += size_of::<f32>();
        scan.q18_conversions += 1;
        scan.encoded_bytes_stored += size_of::<i64>();
        scan.matrix_row_closures +=
            usize::from(matrix.is_some_and(|(_, columns)| (index + 1) % columns == 0));
        scan.norm_append_calls += usize::from(norm.is_some());
    }
    let raw_len = lanes * size_of::<f32>();
    let encoded_len = lanes * size_of::<i64>();
    let gamma_bytes = if gamma { scan.encoded_bytes_stored } else { 0 };
    let collection_encoded = WriteEvents::coefficient_writer(scan.encoded_bytes_stored);
    let collection_raw = WriteEvents::coefficient_writer(scan.raw_f32_bytes_read);
    let replay_encoded =
        (!gamma).then(|| WriteEvents::coefficient_writer(scan.encoded_bytes_stored));

    let frame = FrameFacts {
        offset,
        byte_len: raw_len,
    };
    let typed = quote_payload_step_typed(&geometry, frame)?;
    collection_encoded.check_typed_quote(typed.scanner.writer)?;
    collection_raw.check_typed_quote(typed.raw)?;
    assert_eq!(scan.raw_f32_bytes_read, raw_len);
    assert_eq!(scan.encoded_bytes_stored, encoded_len);
    // Scanner quote alone: encoder + per-word SHA, raw input read, word copy
    // read and store, SHA input, gamma stores. No writer/delegated norm credit.
    assert!(typed.scanner.local.k >= num(2 * scan.q18_conversions)?);
    let payload_byte_floor = scan.raw_f32_bytes_read + 3 * scan.encoded_bytes_stored + gamma_bytes;
    assert!(typed.scanner.local.p >= num(payload_byte_floor)?);
    if let Some((_, columns)) = matrix {
        assert_eq!(
            scan.matrix_row_closures,
            (offset + lanes) / columns - offset / columns
        );
    }

    eprintln!(
        "{label} shape={shape:?} offset_words={offset} \
         scan_per_pass={scan:?} collection_gamma_store_bytes={gamma_bytes} \
         typed_scanner_sha_updates={} legacy_scanner_sha_updates=1 scanner_sha_input_bytes={encoded_len} \
         collection_encoded={collection_encoded:?} collection_raw={collection_raw:?}",
        scan.q18_conversions,
    );
    eprintln!(
        "{label} replay_raw_read_calls=1 replay_raw_read_bytes={raw_len} \
         replay_inline_q18_compare_bytes={gamma_bytes} replay_importer_sha_updates=1 \
         replay_importer_sha_input_bytes={encoded_len} replay_encoded={replay_encoded:?}",
    );
    eprintln!(
        "{label} typed_collection_payload_quote (k=helper calls, v=visits, p=potential bytes): \
         scan={:?} encoded_write={:?} raw_write={:?} caller={:?} norm_work={} total_work={}",
        typed.scanner.local,
        typed.scanner.writer,
        typed.raw,
        typed.caller,
        typed.scanner.delegated_work(),
        typed.total_work(),
    );
    Ok(FrameCensus {
        scan_per_pass: scan,
        gamma_bytes,
        replay_encoded,
    })
}

#[test]
fn frame_census_tiny_and_bounds() {
    // Tail exercises vector gamma (in-memory replay, no third writer) and a
    // matrix with norm updates. The outliers must refuse before enumeration.
    let inline = report_frame("tiny inline", &[3], true, None, 0).unwrap();
    assert_eq!(inline.scan_per_pass.q18_conversions, 3);
    assert_eq!(inline.gamma_bytes, 24);
    assert_eq!(inline.replay_encoded, None);

    let matrix = report_frame("tiny matrix", &[2, 3], false, Some((2, 3, 1)), 0).unwrap();
    assert_eq!(matrix.scan_per_pass.matrix_row_closures, 2);
    assert_eq!(matrix.scan_per_pass.norm_append_calls, 6);
    assert_eq!(matrix.replay_encoded.unwrap().write_input_bytes, 48);

    // Frame boundary bisects a row; only the tail closes the second row.
    let tail = report_frame("cross-row tail", &[2, 2049], false, None, CHUNK).unwrap();
    assert_eq!(tail.scan_per_pass.q18_conversions, 2);
    assert_eq!(tail.scan_per_pass.matrix_row_closures, 1);
    assert_eq!(
        report_frame("overflow", &[usize::MAX, 2], false, None, 0).unwrap_err(),
        QuoteError::Bounds,
    );
    assert_eq!(
        report_frame("past end", &[3], false, None, CHUNK).unwrap_err(),
        QuoteError::Bounds,
    );
    assert_eq!(
        report_frame("misaligned", &[2, 3], false, None, 1).unwrap_err(),
        QuoteError::Bounds,
    );
}
