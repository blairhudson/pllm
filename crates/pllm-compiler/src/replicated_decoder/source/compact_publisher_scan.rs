//! Private collection component, NOT an authenticated source/Manifest issuer.
//! The original E begin owner must preadmit these inline capacities and all
//! external gamma/norm/file owners BEFORE invoking this component. It owns
//! source-order/plan association, cumulative work and disk guards throughout.
//! No factory, alternate budget, source JSON parse or expanded graph lives here.
//! Encoding reuses F32 multiplication then checked i64 cast TOWARD ZERO, not
//! nearest-even. Snapshot completion/digest alone never authenticates its source.
use super::*;
use pllm_core::public_file::{PublicFileWriter, PublicWriteError};
use std::mem::size_of;

#[path = "compact_publisher_scan_quote.rs"]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) mod quote;

// Narrow sibling bridge: keep the reviewed leaf's layouts and row ownership in
// its defining module. No payload write is added by construction/completion.
pub(super) fn append_transaction_leaf(
    elements: usize, columns: Option<usize>, gamma: bool,
    norm: Option<(usize, usize, usize)>, offset: usize, byte_len: usize,
    first: bool, payload_reached: bool, last: bool,
) -> Result<(u64, usize, usize), ()> {
    append_transaction_leaf_specialized(elements, columns, gamma, norm, offset, byte_len,
        first, payload_reached, last, false)
}

pub(super) fn append_transaction_leaf_typed(
    elements: usize, columns: Option<usize>, gamma: bool,
    norm: Option<(usize, usize, usize)>, offset: usize, byte_len: usize,
    first: bool, payload_reached: bool, last: bool,
) -> Result<(u64, usize, usize), ()> {
    append_transaction_leaf_specialized(elements, columns, gamma, norm, offset, byte_len,
        first, payload_reached, last, true)
}

fn append_transaction_leaf_specialized(
    elements: usize, columns: Option<usize>, gamma: bool,
    norm: Option<(usize, usize, usize)>, offset: usize, byte_len: usize,
    first: bool, payload_reached: bool, last: bool, typed: bool,
) -> Result<(u64, usize, usize), ()> {
    if columns == Some(0) { return Err(()); }
    let geometry = quote::ScanGeometry {
        elements, matrix: columns.map(|c| (elements / c, c)), gamma,
        norm: norm.map(|(rows, columns, block_rows)| quote::NormGeometry {
            rows, columns, block_rows,
        }),
    };
    let mut work = 0u64;
    let mut inline = 0usize;
    let mut transient = 0usize;
    if payload_reached {
        let frame = quote::FrameFacts { offset, byte_len };
        let payload = if typed { quote::quote_payload_step_typed(&geometry, frame) }
            else { quote::quote_payload_step(&geometry, frame, quote::PAYLOAD_STEP_LAYOUTS) }
            .map_err(|_| ())?;
        work = payload.total_work();
        inline = payload.inline_peak_bytes();
        transient = payload.transient_scanner_string_bytes();
    }
    for selected in [first.then(|| if typed { quote::quote_new_typed(&geometry) }
            else { quote::quote_new(&geometry) }),
        last.then(|| if typed { quote::quote_finish_typed(&geometry) }
            else { quote::quote_finish(&geometry) })].into_iter().flatten()
    {
        let local = selected.map_err(|_| ())?;
        work = work.checked_add(local.local_work().map_err(|_| ())?).ok_or(())?;
        inline = inline.checked_add(local.inline_peak_bytes()).ok_or(())?;
    }
    Ok((work, inline, transient))
}

pub(super) fn append_transaction_missing_payload(
    elements: usize, columns: Option<usize>, gamma: bool,
    norm: Option<(usize, usize, usize)>, offset: usize, byte_len: usize, missing: u8,
) -> Result<(u64, usize, usize), ()> {
    append_transaction_missing_payload_specialized(elements, columns, gamma, norm, offset, byte_len, missing, false)
}

pub(super) fn append_transaction_missing_payload_typed(
    elements: usize, columns: Option<usize>, gamma: bool,
    norm: Option<(usize, usize, usize)>, offset: usize, byte_len: usize, missing: u8,
) -> Result<(u64, usize, usize), ()> {
    append_transaction_missing_payload_specialized(elements, columns, gamma, norm, offset, byte_len, missing, true)
}

fn append_transaction_missing_payload_specialized(
    elements: usize, columns: Option<usize>, gamma: bool,
    norm: Option<(usize, usize, usize)>, offset: usize, byte_len: usize, missing: u8, typed: bool,
) -> Result<(u64, usize, usize), ()> {
    if columns == Some(0) { return Err(()); }
    let geometry = quote::ScanGeometry {
        elements, matrix: columns.map(|c| (elements / c, c)), gamma,
        norm: norm.map(|(rows, columns, block_rows)| quote::NormGeometry { rows, columns, block_rows }),
    };
    quote::transaction_missing_payload_prefix_specialized(&geometry,
        quote::FrameFacts { offset, byte_len }, missing, typed).map_err(|_| ())
}

// Fixed literal copies, not Display/Debug or native-error formatting. Content
// lengths are logical payload bounds, not allocator capacity/RSS promises.
fn compact_write_error(error: PublicWriteError) -> String {
    let message = match error {
        PublicWriteError::Closed => "public snapshot writer is closed",
        PublicWriteError::Bounds => "public snapshot chunk exceeds bounds",
        PublicWriteError::Io => "public snapshot write failed",
    };
    String::from(message)
}

pub(super) fn compact_norm_error(error: pllm_core::puma::Error) -> String {
    use pllm_core::puma::Error;
    let message = match error {
        Error::Bounds => "PUMA truncation rejected: Bounds",
        Error::Allocation => "PUMA truncation rejected: Allocation",
        Error::Binding => "PUMA truncation rejected: Binding",
        Error::Role => "PUMA truncation rejected: Role",
        Error::Phase => "PUMA truncation rejected: Phase",
        Error::Shape => "PUMA truncation rejected: Shape",
        Error::Entropy => "PUMA truncation rejected: Entropy",
        Error::Retired => "PUMA truncation rejected: Retired",
    };
    String::from(message)
}

fn compact_write_error_typed(_: PublicWriteError) -> Error { Error::Bounds }
fn compact_norm_error_typed(_: Error) -> Error { Error::Bounds }

#[cfg_attr(not(test), allow(dead_code))] // Inactive until original Header join.
const ENCODED_BYTES: usize = CHUNK * size_of::<i64>();

#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct Scan {
    elements: usize,
    columns: Option<usize>,
    offset: usize,
    hash: Sha256,
    lower: i64,
    upper: i64,
    row_sum: u64,
    row_l1: u64,
    row_square_sum: u128,
    row_squared_norm: u128,
    row_l1_squared_sum: u128,
    retired: bool,
}

/// Computed statistics only. This does not authenticate a source or grant a
/// SourceRecord/SourceRegistry/Program; E checks the original plan association.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct Summary {
    pub(super) lower: i64,
    pub(super) upper: i64,
    pub(super) digest: [u8; 32],
    pub(super) row_l1: Option<u64>,
    pub(super) row_squared_norm: Option<u128>,
    pub(super) row_l1_squared_sum: Option<u128>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl Scan {
    /// Layout only, not reservation authority or a complete publisher quote.
    /// Includes old/new scanner transition and return slots. Caller FFI bytes,
    /// gamma backing, BlockScan, snapshot writer/files/tables/guards are separate.
    pub(super) const fn inline_peak_bytes() -> usize {
        2 * size_of::<Self>()
            + 2 * size_of::<Zeroizing<[u8; ENCODED_BYTES]>>()
            + size_of::<Result<Summary, String>>()
            + 16 * size_of::<usize>()
    }

}

// Empty arm preserves the original stack owner. The other arm is instantiated
// only by the cfg(test) byte-sink leaf below, after the same scanner validation.
macro_rules! scan_encoded {
    () => { Zeroizing::new([0u8; ENCODED_BYTES]) };
    ($scratch:ident) => { $scratch.borrow_frame() };
}

// One literal operational body; callable/error sites and dormant digest placement vary. No helper frame
// between the caller and either specialization's numeric/ownership statements.
macro_rules! emit_scan {
    ($new:ident, $append:ident, $finish:ident, $error:ty, $encode:ident,
     $norm_error:ident, $write_error:ident, $norm_append:ident,
     $shape:expr, $retired:expr, $frame:expr,
     $row:expr, $square:expr, $energy:expr, $incomplete:expr
      $(, frame_digest = $frame_digest:literal)?
      $(, scratch = $scratch:ident)?) => {
#[cfg_attr(not(test), allow(dead_code))]
impl Scan {
    pub(super) fn $new(elements: usize, columns: Option<usize>) -> Result<Self, $error> {
        if elements == 0 || columns.is_some_and(|c| c == 0 || elements % c != 0) {
            return Err($shape);
        }
        Ok(Self {
            elements,
            columns,
            offset: 0,
            hash: Sha256::new(),
            lower: i64::MAX,
            upper: i64::MIN,
            row_sum: 0,
            row_l1: 0,
            row_square_sum: 0,
            row_squared_norm: 0,
            row_l1_squared_sum: 0,
            retired: false,
        })
    }

    /// All coefficients, INCLUDING gamma, go to the same snapshot byte stream.
    /// Gamma is an already admitted exact destination, never grown by this scan.
    /// Caller must destroy collection on any error/unwind: earlier writes are
    /// provisional and cannot be retried or exposed as a completed source.
    /// This scan does NOT own or close writer/gamma/norms: conversion/norm
    /// failure can leave a live writer and partially mutated borrowed payloads.
    /// The enclosing collector must destroy them BEFORE external guard refunds,
    /// with stable original tensor associations and prepaid per-frame work.
    pub(super) fn $append(
        &mut self,
        offset: usize,
        bytes: &[u8],
        writer: &mut PublicFileWriter,
        mut gamma: Option<&mut [i64]>,
        mut norms: Option<&mut source_norms::BlockScan>,
        $($scratch: &mut ScratchSlot<'_>,)?
    ) -> Result<(), $error> {
        if self.retired {
            return Err($retired);
        }
        // Burn before touching any external owner; success alone reopens scan.
        self.retired = true;
        if offset != self.offset
            || bytes.is_empty()
            || bytes.len() > CHUNK * 4
            || bytes.len() % 4 != 0
            || offset
                .checked_add(bytes.len() / 4)
                .is_none_or(|end| end > self.elements)
            || gamma.as_ref().is_some_and(|g| g.len() != self.elements)
        {
            return Err($frame);
        }
        let mut encoded = scan_encoded!($($scratch)?);
        for (i, raw) in bytes.chunks_exact(4).enumerate() {
            encode_and_append_norm!(value, raw, $encode, scan, norms.as_mut(),
                offset, i, $norm_append, $norm_error);
            if let Some(g) = gamma.as_mut() {
                g[offset + i] = value;
            }
            let word = value.to_le_bytes();
            encoded[i * 8..i * 8 + 8].copy_from_slice(&word);
            if !(false $(|| $frame_digest)?) {
                self.hash.update(word);
            }
            self.lower = self.lower.min(value);
            self.upper = self.upper.max(value);
            if let Some(columns) = self.columns {
                self.row_sum = self
                    .row_sum
                    .checked_add(value.unsigned_abs())
                    .ok_or($row)?;
                self.row_square_sum = self
                    .row_square_sum
                    .checked_add(u128::from(value.unsigned_abs()).pow(2))
                    .ok_or($square)?;
                if (offset + i + 1) % columns == 0 {
                    self.row_l1 = self.row_l1.max(self.row_sum);
                    self.row_l1_squared_sum = self
                        .row_l1_squared_sum
                        .checked_add(u128::from(self.row_sum).pow(2))
                        .ok_or($energy)?;
                    self.row_squared_norm = self.row_squared_norm.max(self.row_square_sum);
                    self.row_sum = 0;
                    self.row_square_sum = 0;
                }
            }
        }
        if false $(|| $frame_digest)? {
            self.hash.update(&encoded[..bytes.len() * 2]);
        }
        writer.write_typed(&encoded[..bytes.len() * 2])
            .map_err($write_error)?;
        self.offset += bytes.len() / 4;
        self.retired = false;
        Ok(())
    }

    pub(super) fn $finish(mut self) -> Result<Summary, $error> {
        if self.retired
            || self.offset != self.elements
            || self.row_sum != 0
            || self.row_square_sum != 0
        {
            return Err($incomplete);
        }
        self.retired = true;
        Ok(Summary {
            lower: self.lower,
            upper: self.upper,
            digest: self.hash.finalize().into(),
            row_l1: self.columns.map(|_| self.row_l1),
            row_squared_norm: self.columns.map(|_| self.row_squared_norm),
            row_l1_squared_sum: self.columns.map(|_| self.row_l1_squared_sum),
        })
    }
}
    };
}

emit_scan!(new, append, finish, String, encode_q18, compact_norm_error, compact_write_error, append,
    "invalid compact source scan shape".into(), "retired compact source scan".into(),
    "invalid ordered replicated source frame".into(), "public row bound overflow",
    "public row square bound overflow", "public row energy overflow",
    "incomplete compact source scan".into());
emit_scan!(new_typed, append_typed, finish_typed, Error, encode_q18_typed,
    compact_norm_error_typed, compact_write_error_typed, append,
    Error::Bounds, Error::Bounds, Error::Bounds, Error::Bounds,
    Error::Bounds, Error::Bounds, Error::Bounds);

#[cfg(test)]
impl Scan {
    pub(super) fn successful_prefix_for_tests(&self) -> (usize, bool, [u8; 32]) {
        (self.offset, self.retired, self.hash.clone().finalize().into())
    }
}

// Same literal arithmetic and borrowed owners; only the real norm call selects
// exact replacement. No mode field, copied body or replacement callback value.
emit_scan!(new_bounded_typed, append_bounded_typed, finish_bounded_typed, Error, encode_q18_typed,
    compact_norm_error_typed, compact_write_error_typed, append_exact,
    Error::Bounds, Error::Bounds, Error::Bounds, Error::Bounds,
    Error::Bounds, Error::Bounds, Error::Bounds);

// Scanner-only experiment. Existing calls retain per-word hashing and quotes.
// No mode field or copied encoder/statistics body: literal specialization only.
// A failed mid-frame scan has a different PRIVATE hash prefix, but is burned:
// finish cannot expose a digest. Borrowed gamma/norm/writer failure ownership
// remains unchanged; the collector must still destroy provisional owners.
// This leaf grants no publication authority or accounting/fit claim.
#[cfg(test)]
emit_scan!(new_frame_digest_typed, append_frame_digest_typed, finish_frame_digest_typed,
    Error, encode_q18_typed, compact_norm_error_typed, compact_write_error_typed, append,
    Error::Bounds, Error::Bounds, Error::Bounds, Error::Bounds,
    Error::Bounds, Error::Bounds, Error::Bounds, frame_digest = true);

#[cfg(test)]
#[path = "compact_publisher_scan_frame_digest_tests.rs"]
mod frame_digest_tests;

#[cfg(test)]
mod bounded_scan_tests {
    use super::*;

    #[test]
    fn bounded_scanner_real_exact_replacement_and_fixed_norm_mapping() {
        let owner = super::super::compact_publisher::bounded_test_collector();
        let location: Arc<dyn pllm_core::public_file::SnapshotDirectory> = Arc::clone(owner.directory())
            as Arc<dyn pllm_core::public_file::SnapshotDirectory>;
        let mut writer = PublicFileWriter::new_computed_in_typed(64, location).unwrap();
        let mut scan = Scan::new_typed(8, Some(2)).unwrap();
        let mut norms = source_norms::BlockScan::new(4, 2, 2).unwrap();
        let mut gamma = [0i64; 8];
        for offset in 0..8 {
            scan.append_bounded_typed(offset, &1f32.to_le_bytes(), &mut writer,
                Some(&mut gamma), Some(&mut norms)).unwrap();
            if offset == 3 {
                assert_eq!(norms.pending_backing().unwrap().unwrap().inner.unwrap().unwrap().capacity, 2);
            }
        }
        assert_eq!(scan.finish_typed().unwrap().lower, ONE);
        assert_eq!(gamma, [ONE; 8]);
        norms.finish().unwrap();
        for error in [Error::Shape, Error::Allocation, Error::Binding, Error::Bounds] {
            assert_eq!(compact_norm_error_typed(error), Error::Bounds);
        }
        let source = include_str!("compact_publisher_scan.rs");
        let body = source.split("macro_rules! emit_scan {").nth(1).unwrap()
            .split("\n    };\n}").next().unwrap();
        let live = body.lines().map(|line| line.split_once("//").map_or(line, |(code, _)| code))
            .collect::<String>().split_whitespace().collect::<String>();
        assert_eq!(live.matches("encode_and_append_norm!(").count(), 1);
        assert_eq!(live.matches(stringify! {
            for (i, raw) in bytes.chunks_exact(4).enumerate() {
                encode_and_append_norm!(value, raw, $encode, scan, norms.as_mut(),
                    offset, i, $norm_append, $norm_error);
                if let Some(g) = gamma.as_mut() { g[offset + i] = value; }
                let word = value.to_le_bytes();
            }
        }.split_whitespace().collect::<String>().trim_end_matches('}')).count(), 1);
        assert!(!live.contains("scan.$norm_append("));
        assert!(body.contains(".checked_add(u128::from(self.row_sum).pow(2))"));
        assert!(!live.contains("$encode(raw)?"));
        assert_eq!(body.matches("writer.write_typed(").count(), 1);
        // Exclude the expectations themselves from the searched source region.
        let production = source.split("\n#[cfg(test)]\nmod bounded_scan_tests").next().unwrap();
        let compact = production.split_whitespace().collect::<String>();
        assert!(compact.contains(&stringify! {
            emit_scan!(new_bounded_typed, append_bounded_typed, finish_bounded_typed,
                Error, encode_q18_typed, compact_norm_error_typed, compact_write_error_typed,
                append_exact, Error::Bounds, Error::Bounds, Error::Bounds, Error::Bounds,
                Error::Bounds, Error::Bounds, Error::Bounds);
        }.split_whitespace().collect::<String>()));
    }

    #[test]
    fn bounded_shared_scanner_full_mixed_signed_differential_and_row_energy_oracle() {
        // >CHUNK, three components, partial final block and many replacements.
        let rows = CHUNK / 3 + 4;
        let elements = rows * 3;
        let values: Vec<i64> = (0..elements).map(|i| [3, -5, 0, -2, 7, 1, 4][i % 7]).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| (*v as f32 / ONE as f32).to_le_bytes()).collect();
        let expected_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let expected_l1: Vec<u64> = values.chunks(3).map(|r| r.iter().map(|v| v.unsigned_abs()).sum()).collect();
        let expected_square = values.chunks(3).map(|r| r.iter().map(|v| u128::from(v.unsigned_abs()).pow(2)).sum::<u128>()).max().unwrap();
        let expected_energy: u128 = expected_l1.iter().map(|n| u128::from(*n).pow(2)).sum();
        assert!(expected_energy > 0); // checked_add(0) cannot pass even in both specializations
        let mut ordinary = Scan::new_typed(elements, Some(3)).unwrap();
        let mut exact = Scan::new_bounded_typed(elements, Some(3)).unwrap();
        let mut ow = PublicFileWriter::new_computed((elements * 8) as u64).unwrap();
        let mut ew = PublicFileWriter::new_computed((elements * 8) as u64).unwrap();
        let mut on = source_norms::BlockScan::new(rows, 3, 2).unwrap();
        let mut en = source_norms::BlockScan::new_exact(rows, 3, 2).unwrap();
        let mut og = vec![0; elements]; let mut eg = vec![0; elements];
        let mut offset = 0;
        for count in [1, CHUNK, elements - CHUNK - 1] {
            let frame = &bytes[offset * 4..(offset + count) * 4];
            ordinary.append_typed(offset, frame, &mut ow, Some(&mut og), Some(&mut on)).unwrap();
            exact.append_bounded_typed(offset, frame, &mut ew, Some(&mut eg), Some(&mut en)).unwrap();
            offset += count;
        }
        let o = ordinary.finish_typed().unwrap(); let e = exact.finish_bounded_typed().unwrap();
        assert_eq!((o.lower, o.upper, o.digest, o.row_l1, o.row_squared_norm, o.row_l1_squared_sum),
            (e.lower, e.upper, e.digest, e.row_l1, e.row_squared_norm, e.row_l1_squared_sum));
        assert_eq!((e.lower, e.upper), (-5, 7));
        assert_eq!(e.row_l1, expected_l1.into_iter().max());
        assert_eq!(e.row_squared_norm, Some(expected_square));
        assert_eq!(e.row_l1_squared_sum, Some(expected_energy));
        assert_eq!(og, values); assert_eq!(eg, values);
        let ordinary_norms = on.finish().unwrap(); let exact_norms = en.finish().unwrap();
        assert_eq!(ordinary_norms, exact_norms); // all geometry and retained block fields
        let of = ow.finish().unwrap(); let ef = ew.finish().unwrap();
        assert_eq!(of.digest(), ef.digest()); assert_eq!(e.digest, ef.digest());
        let mut ob = vec![0; expected_bytes.len()]; let mut eb = ob.clone();
        of.read(0, &mut ob).unwrap(); ef.read(0, &mut eb).unwrap();
        assert_eq!(ob, expected_bytes); assert_eq!(eb, expected_bytes);
        fn actual<F>(f: F) where F: for<'s, 'b, 'w, 'g, 'n> FnOnce(&'s mut Scan, usize,
            &'b [u8], &'w mut PublicFileWriter, Option<&'g mut [i64]>,
            Option<&'n mut source_norms::BlockScan>) -> Result<(), Error>
        { assert_eq!(std::mem::size_of_val(&f), 0); }
        actual(Scan::append_bounded_typed);
    }
}

#[cfg(test)]
#[path = "compact_publisher_scan_tests.rs"]
mod tests;

// Deliberately test-only: existing quotes describe the checked literal emitter,
// not proof construction, wrapper ownership, dispatch or this replacement loop.
// Do not route any publisher entry here without a complete, funded tariff.
#[cfg(test)]
struct GeometryRowProof { rows: usize, columns: usize }

#[cfg(test)]
impl GeometryRowProof {
    fn derive(elements: usize, columns: Option<usize>) -> Option<Self> {
        let columns = columns?;
        if elements == 0 || columns == 0 || elements % columns != 0 { return None; }
        let rows = elements / columns;
        // Both actual encoders reject |Q18| > 2^40. Every term is nonnegative:
        // a partial row is bounded by c*M and c*M^2; any completed-row prefix
        // by r*(c*M)^2. Thus all intermediate additions and products fit too.
        let magnitude = 1u128 << 40;
        let l1 = (columns as u128).checked_mul(magnitude)?;
        u64::try_from(l1).ok()?;
        (columns as u128).checked_mul(magnitude.checked_mul(magnitude)?)?;
        (rows as u128).checked_mul(l1.checked_mul(l1)?)?;
        Some(Self { rows, columns })
    }
}

#[cfg(test)]
macro_rules! proven_word_effects {
    ($scan:ident, $value:ident, $offset:ident, $i:ident, $columns:ident) => {{
        $scan.lower = $scan.lower.min($value);
        $scan.upper = $scan.upper.max($value);
        let magnitude = $value.unsigned_abs();
        $scan.row_sum += magnitude;
        let magnitude = u128::from(magnitude);
        $scan.row_square_sum += magnitude * magnitude;
        if ($offset + $i + 1) % $columns == 0 {
            $scan.row_l1 = $scan.row_l1.max($scan.row_sum);
            let l1 = u128::from($scan.row_sum);
            $scan.row_l1_squared_sum += l1 * l1;
            $scan.row_squared_norm = $scan.row_squared_norm.max($scan.row_square_sum);
            $scan.row_sum = 0;
            $scan.row_square_sum = 0;
        }
    }};
}

#[cfg(test)]
pub(super) struct GeometryCandidate {
    scan: Scan,
    // Bound once to this private scanner's validated, immutable geometry.
    proof: Option<GeometryRowProof>,
    // Test-local observations: [checked fallback, proven dispatch, fixed loop].
    // Never inferred from proof presence; diagnostic work is not quoted.
    dispatches: [usize; 3],
    unwind_before_write: bool,
}

#[cfg(test)]
impl GeometryCandidate {
    pub(super) fn new(elements: usize, columns: Option<usize>) -> Result<Self, Error> {
        let scan = Scan::new_typed(elements, columns)?;
        let proof = GeometryRowProof::derive(scan.elements, scan.columns);
        Ok(Self { scan, proof, dispatches: [0; 3], unwind_before_write: false })
    }

    fn append(&mut self, offset: usize, bytes: &[u8], writer: &mut PublicFileWriter,
        gamma: Option<&mut [i64]>, norms: Option<&mut source_norms::BlockScan>,
    ) -> Result<(), Error> {
        // Dispatch once per frame, outside either word loop. Proof refusal is
        // not tensor refusal: the original checked implementation remains valid.
        let Some(proof) = &self.proof else {
            self.dispatches[0] += 1;
            return self.scan.append_typed(offset, bytes, writer, gamma, norms);
        };
        self.dispatches[1] += 1;
        let columns = proof.columns;
        self.append_proven(columns, offset, bytes, gamma, norms, |frame| writer.write_typed(frame))
    }

    fn append_proven(&mut self, columns: usize, offset: usize, bytes: &[u8],
        mut gamma: Option<&mut [i64]>, mut norms: Option<&mut source_norms::BlockScan>,
        write: impl FnOnce(&[u8]) -> Result<(), PublicWriteError>,
    ) -> Result<(), Error> {
        let scan = &mut self.scan;
        if scan.retired { return Err(Error::Bounds); }
        scan.retired = true;
        if offset != scan.offset || bytes.is_empty() || bytes.len() > CHUNK * 4
            || bytes.len() % 4 != 0
            || offset.checked_add(bytes.len() / 4).is_none_or(|end| end > scan.elements)
            || gamma.as_ref().is_some_and(|g| g.len() != scan.elements)
        { return Err(Error::Bounds); }
        let mut encoded = Zeroizing::new([[0u8; 8]; CHUNK]);
        let frame = if bytes.len() == CHUNK * 4 && gamma.is_none() && norms.is_none() {
            // SAFETY: [u8; 4] has alignment 1, no padding, and accepts every
            // bit pattern. This borrows the original F32 bytes without copying.
            let split = unsafe { bytes.align_to::<[u8; 4]>() };
            let ([], lanes, []) = split else {
                return Err(Error::Bounds);
            };
            if lanes.len() != CHUNK { return Err(Error::Bounds); }
            self.dispatches[2] += 1;
            let fill = (|| -> Result<(), usize> {
                for (i, (raw, out)) in lanes.iter().zip(encoded.iter_mut()).enumerate() {
                    let value = super::encode_q18_fixed_word!(*raw, i);
                    let word = value.to_le_bytes();
                    *out = word;
                    proven_word_effects!(scan, value, offset, i, columns);
                }
                Ok(())
            })();
            let frame = encoded.as_flattened();
            // Recover the valid prefix for an encoder refusal, not for an unwind
            // during fill or hashing. Neither failure can commit a frame.
            match fill {
                Ok(()) => scan.hash.update(frame),
                Err(i) => {
                    if i != 0 { scan.hash.update(&frame[..8 * i]); }
                    return Err(Error::Bounds);
                }
            }
            frame
        } else {
            let encoded = encoded.as_flattened_mut();
            for (i, raw) in bytes.chunks_exact(4).enumerate() {
                let value = encode_q18_typed(raw)?;
                if let Some(norm) = norms.as_mut() {
                    norm.append(offset + i, std::slice::from_ref(&value))
                        .map_err(compact_norm_error_typed)?;
                }
                if let Some(g) = gamma.as_mut() { g[offset + i] = value; }
                let word = value.to_le_bytes();
                encoded[i * 8..i * 8 + 8].copy_from_slice(&word);
                scan.hash.update(word);
                proven_word_effects!(scan, value, offset, i, columns);
            }
            &encoded[..bytes.len() * 2]
        };
        // Test-only fault at the shared commit boundary, outside both loops.
        if self.unwind_before_write { panic!("geometry candidate pre-write unwind"); }
        write(frame).map_err(compact_write_error_typed)?;
        scan.offset += bytes.len() / 4;
        scan.retired = false;
        Ok(())
    }

    pub(super) fn finish(self) -> Result<Summary, Error> { self.scan.finish_typed() }

    #[cfg(all(test, unix))]
    pub(super) fn observation(&self) -> ([usize; 3], usize, u64, u128, u64, u128) {
        (self.dispatches, self.scan.offset, self.scan.row_sum, self.scan.row_square_sum,
            self.scan.row_l1, self.scan.row_l1_squared_sum)
    }

    // Encoded file or commitment only: no gamma, norms, or checked byte fallback.
    #[cfg(all(test, unix))]
    pub(super) fn append_proven_bytes(&mut self, offset: usize, bytes: &[u8],
        writer: Option<&mut pllm_core::public_file::PublicByteFileWriter>,
    ) -> Result<(), Error> {
        let columns = self.proof.as_ref().ok_or(Error::Bounds)?.columns;
        self.dispatches[1] += 1;
        self.append_proven(columns, offset, bytes, None, None, |frame| match writer {
            Some(writer) => writer.write_typed(frame),
            None => Ok(()),
        })
    }
}

#[cfg(test)]
#[path = "compact_publisher_scan_geometry_candidate_tests.rs"]
mod geometry_candidate_tests;

// Bind only the sink type at the invocation site. This leaves the frozen
// legacy signature/body and frame-digest source oracles unchanged.
#[cfg(all(test, unix))]
mod byte_backing_scan {
    use super::*;
    use pllm_core::public_file::PublicByteFileWriter as PublicFileWriter;

    emit_scan!(new_byte_backing_typed, append_byte_backing_typed, finish_byte_backing_typed,
        Error, encode_q18_typed, compact_norm_error_typed, compact_write_error_typed, append_exact,
        Error::Bounds, Error::Bounds, Error::Bounds, Error::Bounds,
        Error::Bounds, Error::Bounds, Error::Bounds);

    // No production route, layout, quote, work grant or admission change.
    emit_scan!(new_scratch_typed, append_scratch_typed, finish_scratch_typed,
        Error, encode_q18_typed, compact_norm_error_typed, compact_write_error_typed, append_exact,
        Error::Bounds, Error::Bounds, Error::Bounds, Error::Bounds,
        Error::Bounds, Error::Bounds, Error::Bounds, scratch = scratch);
}

// Borrow the ENTIRE lexical slot, including unused tail. Diagnostic counters
// live outside it; neither observation nor a new callback enters the word loop.
#[cfg(all(test, unix))]
struct ScratchSlot<'a> {
    bytes: &'a mut [u8; ENCODED_BYTES],
    frame_wipes: &'a std::cell::Cell<usize>,
    final_wipes: &'a std::cell::Cell<usize>,
}

#[cfg(all(test, unix))]
impl ScratchSlot<'_> {
    fn borrow_frame(&mut self) -> ScratchFrame<'_> {
        ScratchFrame { bytes: &mut *self.bytes, wipes: self.frame_wipes }
    }
}

#[cfg(all(test, unix))]
impl Drop for ScratchSlot<'_> {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.bytes.zeroize();
        self.final_wipes.set(self.final_wipes.get() + 1);
    }
}

#[cfg(all(test, unix))]
struct ScratchFrame<'a> {
    bytes: &'a mut [u8; ENCODED_BYTES],
    wipes: &'a std::cell::Cell<usize>,
}

#[cfg(all(test, unix))]
impl std::ops::Deref for ScratchFrame<'_> {
    type Target = [u8; ENCODED_BYTES];
    fn deref(&self) -> &Self::Target { self.bytes }
}

#[cfg(all(test, unix))]
impl std::ops::DerefMut for ScratchFrame<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target { self.bytes }
}

#[cfg(all(test, unix))]
impl Drop for ScratchFrame<'_> {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.bytes.zeroize();
        self.wipes.set(self.wipes.get() + 1);
    }
}

#[cfg(all(test, unix))]
#[path = "compact_publisher_scan_byte_backing_tests.rs"]
mod byte_backing_tests;
