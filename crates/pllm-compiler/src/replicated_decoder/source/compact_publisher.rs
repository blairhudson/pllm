//! Private compact client route; the ordinary Publisher remains the default.
use super::compact_publisher_scan::{compact_norm_error, Scan};
#[cfg(all(test, unix))]
use super::ordered_raw_file::{self, OrderedRawFileWriter};
use super::*;
use crate::replicated_decoder::program::source_entry::ingress::{
    CompiledSource, HostRawExpectations, RawHost, SourceCollector, SourceHeaderEntry, SourceRecords,
};
use crate::replicated_decoder::source_registry;
use pllm_core::public_file::{PublicFile, PublicFileWriter};
#[cfg(all(test, unix))]
use pllm_core::public_file::{PublicByteFile, PublicByteFileWriter};
use pllm_garble::shared_allocation::OwnedBudget;
use std::mem::size_of;
#[cfg(test)]
use crate::replicated_decoder::program::source_entry::ingress::append_retirement_support as retirement;

#[path = "compact_publisher_append_quote.rs"]
#[allow(dead_code)] // Inactive: no quote is an admission or prepaid caller scope.
mod append_quote;

#[path = "compact_publisher_constructor_retained.rs"]
#[allow(dead_code)] // Only the borrowed-ID map is charged through this module.
mod constructor_retained;

#[path = "compact_publisher_gamma_constructor.rs"]
#[allow(dead_code)] // Isolated prepaid owner; no public compact route selects it yet.
mod gamma_constructor;

#[cfg(test)]
#[path = "compact_publisher_constructor_work_quote.rs"]
#[allow(dead_code)] // Test-only audit leaf, not runtime work or admission wiring.
mod constructor_work_quote;

#[cfg(test)]
#[path = "compact_publisher_constructor_error_owner_tests.rs"]
mod constructor_error_owner_tests;

#[path = "compact_publisher_ordered.rs"]
#[allow(dead_code)] // Private selection/advance leaf; no funded append caller.
mod ordered;

#[cfg(all(test, target_os = "macos"))]
#[path = "compact_publisher_bounded_read.rs"]
mod bounded_read;

#[cfg(all(test, target_os = "macos"))]
#[path = "compact_publisher_authenticated_read.rs"]
mod authenticated_read;

const fn readiness_callback() -> impl FnOnce(&CompactDirectoryCustody) -> bool + Copy {
    |c: &CompactDirectoryCustody| matches!(c.state, CompactDirectoryState::Started)
}

const fn shape_product_callback()
    -> impl FnMut(usize, &usize) -> Result<usize, Error> + Copy
{
    |n: usize, d: &usize| n.checked_mul(*d).ok_or(Error::Bounds)
}

fn checked_end_callback(elements: &usize) -> impl FnOnce(usize) -> bool + '_ {
    move |end: usize| end > *elements
}

const fn norm_constructor_callback()
    -> impl FnOnce(&(usize, usize, usize)) -> Result<source_norms::BlockScan, Error> + Copy
{
    |&(r, c, b): &(usize, usize, usize)| source_norms::BlockScan::new(r, c, b)
}

const fn gamma_extraction_callback()
    -> impl FnOnce(Zeroizing<Vec<i64>>) -> Vec<i64> + Copy
{
    |mut v: Zeroizing<Vec<i64>>| {
        #[cfg(test)]
        tests::structural_puma_seam::write_multiplicity::projected(true);
        std::mem::take(&mut *v)
    }
}

fn add(a: usize, b: usize) -> Result<usize, String> {
    a.checked_add(b)
        .ok_or_else(|| "compact publisher capacity overflow".into())
}
fn mul(a: usize, b: usize) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| "compact publisher capacity overflow".into())
}
fn native(e: Error) -> String {
    e.to_string()
}
fn allocation(_: impl std::fmt::Display) -> Error {
    Error::Bounds
}

fn seal_vocabulary_predicate(vocabulary: &usize) -> impl FnMut(&u32) -> bool + '_ {
    move |id| *id as usize >= *vocabulary
}

// Keep traversal source-owned: its quote observes ordinary next interfaces,
// not the private implementation selected by std's Iterator::any override.
fn seal_vocabulary_any<'a, P>(iter: &mut std::slice::Iter<'a, u32>, mut predicate: P) -> bool
where P: FnMut(&'a u32) -> bool,
{
    while let Some(id) = iter.next() {
        if predicate(id) {
            return true;
        }
    }
    false
}

// The former inline non-move closure borrowed the ids binding and the
// expected binding, in that order. Move those two loans, not their referents.
fn seal_feed_callback<'a>(ids: &'a &'a [u32], expected: &'a usize)
    -> impl for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>,
        &'o crate::original_source::OriginalSourcePlan) -> Result<(), Error> + 'a
{
    move |state: &mut Collection, records: SourceRecords<'_>, _: &crate::original_source::OriginalSourcePlan| {
        if ids.len() != *expected
            || state.cursor != state.shapes.len()
            || state.offset != 0
            || seal_vocabulary_any(&mut ids.iter(), seal_vocabulary_predicate(&state.vocabulary))
        {
            return Err(Error::Binding);
        }
        if state.snapshots.len() != state.shapes.len() {
            return Err(Error::Binding);
        }
        for ((key, shape), snapshot) in state.shapes.iter().zip(&state.snapshots) {
            let words = shape
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d).ok_or(Error::Bounds))?;
            let tensor = records.tensors.get(key).ok_or(Error::Binding)?;
            if tensor.shape != *shape
                || tensor.digest != snapshot.encoded.digest()
                || snapshot.encoded.size() != words as u64 * 8
                || snapshot.raw.size() != words as u64 * 4
            {
                return Err(Error::Binding);
            }
        }
        state
            .tokens
            .try_reserve_exact(ids.len())
            .map_err(allocation)?;
        if state.tokens.capacity() != ids.len() {
            return Err(Error::Bounds);
        }
        for &id in *ids {
            state.tokens.push(i64::from(id));
        }
        Ok(())
    }
}

fn typed_create_error(_: pllm_core::public_file::PublicFileCreateError) -> Error { Error::Bounds }
fn typed_finish_error(_: pllm_core::public_file::PublicFileFinishError) -> Error { Error::Bounds }

const fn payload_gamma_callback()
    -> impl for<'a> FnOnce(&'a mut Zeroizing<Vec<i64>>) -> &'a mut [i64] + Copy
{
    |v: &mut Zeroizing<Vec<i64>>| {
        #[cfg(test)]
        tests::structural_puma_seam::write_multiplicity::projected(false);
        v.as_mut_slice()
    }
}

const fn payload_raw_callback()
    -> impl FnOnce(pllm_core::public_file::PublicWriteError) -> Error + Copy
{
    |_: pllm_core::public_file::PublicWriteError| Error::Bounds
}

pub(super) const fn payload_step_callbacks() -> (
    impl for<'a> FnOnce(&'a mut Zeroizing<Vec<i64>>) -> &'a mut [i64] + Copy,
    impl FnOnce(String) -> Error + Copy,
    impl FnOnce(pllm_core::public_file::PublicWriteError) -> Error + Copy,
) {
    (payload_gamma_callback(), allocation, payload_raw_callback())
}

struct Snapshot {
    raw: RawSnapshot,
    #[cfg(not(all(test, unix)))]
    encoded: PublicFile,
    #[cfg(all(test, unix))]
    encoded: EncodedSnapshot,
}

#[cfg(all(test, not(unix)))]
type EncodedSnapshot = PublicFile;

#[cfg(all(test, unix))]
enum EncodedSnapshot {
    Legacy(PublicFile),
    Bytes(PublicByteFile),
    Commitment { size: u64, digest: [u8; 32] },
}

#[cfg(all(test, unix))]
impl EncodedSnapshot {
    fn size(&self) -> u64 {
        match self {
            Self::Legacy(file) => file.size(),
            Self::Bytes(file) => file.size(),
            Self::Commitment { size, .. } => *size,
        }
    }
    fn digest(&self) -> [u8; 32] {
        match self {
            Self::Legacy(file) => file.digest(),
            Self::Bytes(file) => file.digest(),
            Self::Commitment { digest, .. } => *digest,
        }
    }
    fn backing(&self) -> Result<Option<pllm_core::public_file::FileBacking>, String> {
        match self {
            Self::Legacy(file) => file.backing(),
            Self::Bytes(file) => file.backing(),
            Self::Commitment { .. } => Ok(None),
        }
    }
}

// Explicit legacy-fixture assertion, not an implicit byte-to-coefficient coercion.
#[cfg(test)]
fn legacy_encoded(encoded: &EncodedSnapshot) -> &PublicFile {
    #[cfg(unix)]
    let EncodedSnapshot::Legacy(encoded) = encoded else {
        panic!("ordinary fixture must retain legacy encoded file");
    };
    encoded
}

#[cfg(not(all(test, unix)))]
type RawSnapshot = PublicFile;

#[cfg(all(test, unix))]
enum RawSnapshot {
    Legacy(PublicFile),
    Bytes(PublicByteFile),
}

#[cfg(all(test, unix))]
impl RawSnapshot {
    fn size(&self) -> u64 {
        match self { Self::Legacy(file) => file.size(), Self::Bytes(file) => file.size() }
    }
    fn digest(&self) -> [u8; 32] {
        match self { Self::Legacy(file) => file.digest(), Self::Bytes(file) => file.digest() }
    }
    fn backing(&self) -> Result<Option<pllm_core::public_file::FileBacking>, String> {
        match self { Self::Legacy(file) => file.backing(), Self::Bytes(file) => file.backing() }
    }
    fn read_words(&self, offset: usize, bytes: &mut [u8]) -> Result<(), Error> {
        match self {
            Self::Legacy(file) => file.read((offset * 4) as u64, bytes).map_err(allocation),
            Self::Bytes(file) => ordered_raw_file::read_words(file, offset, bytes).map_err(|_| Error::Bounds),
        }
    }
}

#[cfg(not(all(test, unix)))]
macro_rules! legacy_raw_pair {
    ($raw:ident, $encoded:ident) => { Snapshot { $raw, $encoded } };
}
#[cfg(all(test, unix))]
macro_rules! legacy_raw_pair {
    ($raw:ident, $encoded:ident) => {
        Snapshot { raw: RawSnapshot::Legacy($raw), encoded: EncodedSnapshot::Legacy($encoded) }
    };
}

// Share traversal statements. Each expansion chooses its reader and borrows
// the same retained raw frames, with hooks after the real operations.
macro_rules! replay_raw_frames {
    (@read [$($ordinary:tt)*], $key:ident, $offset:ident, $snapshot:ident, $scratch:expr, $len:expr) => {
        $($ordinary)*
    };
    (@read [$($ordinary:tt)*], $key:ident, $offset:ident, $snapshot:ident, $scratch:expr, $len:expr,
        $reader:path, $replay:ident, $mode:ident) => {
        $reader(&$replay, $mode, $key, $offset, &$snapshot.raw, $scratch, $len)?;
    };
    ($state:ident, ($key:ident, $offset:ident, $bytes:ident, $snapshot:ident),
     [$($after_read:tt)*], [$($append:tt)*], [$($after_append:tt)*],
     [$($rebind:ident =)?], [$($handoff:tt)+], [$($handoff_args:tt)*]
     $(, [$reader:path, $replay:ident, $mode:ident])?) => {
        let mut frame = Zeroizing::new([0u8; CHUNK * 4]);
        for (($key, shape), $snapshot) in $state.shapes.iter().zip(&$state.snapshots) {
            let count = shape
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d).ok_or(Error::Bounds))?;
            for $offset in (0..count).step_by(CHUNK) {
                let n = CHUNK.min(count - $offset);
                replay_raw_frames!(@read [
                    #[cfg(not(all(test, unix)))]
                    $snapshot.raw.read(($offset * 4) as u64, &mut frame[..n * 4])
                        .map_err(allocation)?;
                    #[cfg(all(test, unix))]
                    $snapshot.raw.read_words($offset, &mut frame[..n * 4])?;
                ], $key, $offset, $snapshot, &mut frame, n * 4 $(, $reader, $replay, $mode)?);
                let $bytes = &frame[..n * 4];
                #[cfg(test)]
                tests::structural_puma_seam::after_raw_read($state, $key, $offset, $bytes, &$snapshot.raw);
                $($after_read)*
                $($append)*
                #[cfg(test)]
                tests::structural_puma_seam::after_append($state, $key, $offset, $bytes);
                $($after_append)*
                #[cfg(test)]
                {
                    use crate::replicated_decoder::program::source_entry::ingress::handoff_tests;
                    if handoff_tests::real_fixture_matches($state.root.budget()) {
                        // Only a successful genuine raw read + importer append
                        // may reach the existing injected failure.
                        $($rebind =)? $($handoff)+(
                            $($handoff_args)*
                            $snapshot.raw.backing().unwrap().unwrap(),
                            ($state.snapshots.as_ptr() as usize, $state.snapshots.len(), $state.snapshots.capacity()),
                        )?;
                    }
                }
            }
        }
    };
}

#[cfg(all(test, target_os = "macos"))]
#[path = "compact_publisher_receipt.rs"]
mod receipt;
#[cfg(all(test, target_os = "macos"))]
pub(in crate::replicated_decoder) use receipt::ScannerReceipt;

pub(in crate::replicated_decoder) struct Collection {
    // Same genuine Header directory, not an ambient/client-selected path.
    directory: Arc<dyn pllm_core::public_file::SnapshotDirectory>,
    shapes: Vec<(String, Vec<usize>)>,
    requests: BTreeMap<String, (usize, usize, usize)>,
    gamma_keys: std::collections::BTreeSet<String>,
    snapshots: Vec<Snapshot>,
    #[cfg(test)]
    retirement_snapshots: retirement::Sentinel,
    writer: Option<PublicFileWriter>,
    #[cfg(test)]
    retirement_writer: retirement::Sentinel,
    raw_writer: Option<PublicFileWriter>,
    #[cfg(test)]
    retirement_raw_writer: retirement::Sentinel,
    #[cfg(all(test, unix))]
    byte_raw_writer: Option<OrderedRawFileWriter>,
    #[cfg(all(test, unix))]
    geometry_active: Option<GeometryActive>,
    scan: Option<Scan>,
    gamma: Option<Zeroizing<Vec<i64>>>,
    norms: Option<source_norms::BlockScan>,
    tokens: Zeroizing<Vec<i64>>,
    cursor: usize,
    offset: usize,
    issued: usize,
    issue_offset: usize,
    vocabulary: usize,
    root: OwnedBudget,
    #[cfg(test)]
    retirement_all_fields: retirement::Sentinel,
}

macro_rules! legacy_append_raw {
    (create, $state:ident, $elements:ident, $create:ident, $error:ident) => {
        $state.raw_writer = Some(PublicFileWriter::$create(
            ($elements as u64).checked_mul(4).ok_or(Error::Bounds)?,
            Arc::clone(&$state.directory),
        ).map_err($error)?);
    };
    (write, $state:ident, $offset:ident, $bytes:ident) => {
        $state.raw_writer.as_mut().ok_or(Error::Binding)?
            .write_typed($bytes).map_err(const { payload_raw_callback() })?;
    };
    (finish, $state:ident, $finish:ident, $error:ident) => {
        $state.raw_writer.take().ok_or(Error::Binding)?.$finish().map_err($error)?
    };
    (norm_constructor) => { const { norm_constructor_callback() } };
    (retain, $raw:ident, $encoded:ident) => { legacy_raw_pair!($raw, $encoded) };
}

#[cfg(all(test, unix))]
macro_rules! byte_append_raw {
    (create, $state:ident, $elements:ident, $create:ident, $error:ident, $probe:ident) => {
        $state.byte_raw_writer = Some(OrderedRawFileWriter::new($elements, Arc::clone(&$state.directory))
            .map_err($error)?);
    };
    (write, $state:ident, $offset:ident, $bytes:ident, $probe:ident) => {
        // Runs only after the real encoded append succeeds and before publication.
        let raw_offset = $probe($state, $offset);
        $state.byte_raw_writer.as_mut().ok_or(Error::Binding)?
            .write(raw_offset, $bytes).map_err(const { payload_raw_callback() })?;
    };
    (finish, $state:ident, $finish:ident, $error:ident, $probe:ident) => {
        $state.byte_raw_writer.take().ok_or(Error::Binding)?.finish().map_err($error)?
    };
    (norm_constructor) => {
        |&(r, c, b): &(usize, usize, usize)| source_norms::BlockScan::new_exact(r, c, b)
    };
    (retain, $raw:ident, $encoded:ident) => {
        Snapshot { raw: RawSnapshot::Bytes($raw), encoded: EncodedSnapshot::Legacy($encoded) }
    };
}

// One lexical apply definition, used by phase and the inactive ABI witness.
// Captures retain the incoming key/frame loans; offset is the same scalar value.
macro_rules! emit_append_apply {
    ($name:ident, $scan_new:ident, $scan_append:ident, $scan_finish:ident,
     [$($scan_map:tt)*], $create:ident, $create_error:ident,
     $finish:ident, $finish_error:ident, [$($checkpoint:ident)?],
     $raw:ident $(, $($arg:ident : $arg_ty:ty),+)?) => {
fn $name<'a>(key: &'a str, offset: usize, bytes: &'a [u8] $(, $($arg: $arg_ty),+)?)
    -> impl for<'s, 'r, 'o> FnOnce(
        &'s mut Collection,
        crate::replicated_decoder::program::source_entry::ingress::SourceRecords<'r>,
        &'o crate::original_source::OriginalSourcePlan,
    ) -> Result<(), Error> + 'a
{
    move |state: &mut Collection,
        records: crate::replicated_decoder::program::source_entry::ingress::SourceRecords<'_>,
        original: &crate::original_source::OriginalSourcePlan| {
        if !std::ptr::eq(state.root.budget(), original.budget()) {
            return Err(Error::Binding);
        }
        let (name, shape) = state.shapes.get(state.cursor).ok_or(Error::Binding)?;
        if name != key || offset != state.offset {
            return Err(Error::Binding);
        }
        let elements = shape.iter().try_fold(1usize, const { shape_product_callback() })?;
        if bytes.is_empty() || bytes.len() > CHUNK * 4 || bytes.len() % 4 != 0
            || offset.checked_add(bytes.len() / 4).is_none_or(checked_end_callback(&elements))
        {
            return Err(Error::Binding);
        }
        if offset == 0 {
            state.scan = Some(Scan::$scan_new(elements,
                if shape.len() == 2 { Some(shape[1]) } else { None })
                $($scan_map)*?);
            state.writer = Some(PublicFileWriter::$create(
                (elements as u64).checked_mul(8).ok_or(Error::Bounds)?,
                Arc::clone(&state.directory),
            ).map_err($create_error)?);
            $raw!(create, state, elements, $create, $create_error $(, $($arg),+)?);
            state.gamma = if state.gamma_keys.contains(key) {
                let values = vec_zero(elements)?;
                if values.capacity() != elements { return Err(Error::Bounds); }
                Some(Zeroizing::new(values))
            } else { None };
            state.norms = state.requests.get(key)
                .map($raw!(norm_constructor)).transpose()?;
        }
        state.scan.as_mut().ok_or(Error::Binding)?.$scan_append(
            offset, bytes, state.writer.as_mut().ok_or(Error::Binding)?,
            state.gamma.as_mut().map(const { payload_gamma_callback() }),
            state.norms.as_mut(),
        )$($scan_map)*?;
        $raw!(write, state, offset, bytes $(, $($arg),+)?);
        $(#[cfg(test)] $checkpoint(state);)?
        state.offset = state.offset.checked_add(bytes.len() / 4).ok_or(Error::Bounds)?;
        if state.offset == elements {
            let summary = state.scan.take().ok_or(Error::Binding)?.$scan_finish()$($scan_map)*?;
            let encoded = state.writer.take().ok_or(Error::Binding)?.$finish().map_err($finish_error)?;
            let raw = $raw!(finish, state, $finish, $finish_error $(, $($arg),+)?);
            if encoded.digest() != summary.digest { return Err(Error::Binding); }
            let gamma = state.gamma.take().map(const { gamma_extraction_callback() });
            records.tensors.insert(key.to_owned(), SourceTensor {
                shape: shape.clone(), lower: summary.lower, upper: summary.upper,
                digest: summary.digest, public_q18: gamma, row_l1: summary.row_l1,
                row_squared_norm: summary.row_squared_norm,
                row_l1_squared_sum: summary.row_l1_squared_sum,
            });
            if let Some(norms) = state.norms.take() {
                records.norms.insert(key.to_owned(), norms.finish()?);
            }
            state.snapshots.push($raw!(retain, raw, encoded));
            state.cursor += 1;
            state.offset = 0;
        }
        Ok(())
    }
}
    };
}
emit_append_apply!(append_apply, new, append, finish, [.map_err(allocation)],
    new_computed_in, allocation, finish, allocation, [], legacy_append_raw);
emit_append_apply!(append_apply_typed, new_typed, append_typed, finish_typed, [],
    new_computed_in_typed, typed_create_error, finish_typed, typed_finish_error,
    [typed_append_retirement_checkpoint], legacy_append_raw);

#[cfg(all(test, unix))]
emit_append_apply!(append_apply_byte_raw, new_bounded_typed, append_bounded_typed,
    finish_bounded_typed, [], new_computed_in_typed, typed_create_error, finish_typed,
    typed_finish_error, [], byte_append_raw, probe: impl FnOnce(&Collection, usize) -> usize + 'a);

// Unix-test replacement custody, never an additional encoded backing. Existing
// quotes do not cover this token, proof construction, dispatch or byte lifecycle.
#[cfg(all(test, unix))]
struct GeometryActive {
    candidate: super::compact_publisher_scan::GeometryCandidate,
    encoded: Option<PublicByteFileWriter>,
    raw: OrderedRawFileWriter,
}

#[cfg(all(test, unix))]
impl GeometryActive {
    fn new(elements: usize, columns: usize,
        directory: &Arc<dyn pllm_core::public_file::SnapshotDirectory>,
        keep_encoded_file: bool,
    ) -> Result<Self, Error>
    {
        Ok(Self {
            candidate: super::compact_publisher_scan::GeometryCandidate::new(elements, Some(columns))?,
            encoded: if keep_encoded_file {
                Some(PublicByteFileWriter::new_computed_in_typed(
                    u64::try_from(elements).map_err(bounded_integer_error)?
                        .checked_mul(8).ok_or(Error::Bounds)?, Arc::clone(directory))
                    .map_err(typed_create_error)?)
            } else { None },
            raw: OrderedRawFileWriter::new(elements, Arc::clone(directory)).map_err(typed_create_error)?,
        })
    }
}

#[cfg(all(test, unix))]
fn append_apply_geometry_bytes<'a>(key: &'a str, offset: usize, bytes: &'a [u8],
    keep_encoded_file: bool,
    probe: impl FnOnce(&Collection, usize) -> usize + 'a,
) -> impl for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>,
    &'o crate::original_source::OriginalSourcePlan) -> Result<(), Error> + 'a
{
    move |state, records, original| {
        if !std::ptr::eq(state.root.budget(), original.budget()) { return Err(Error::Binding); }
        let selected = select_append(state, key, offset, bytes)?;
        if selected.gamma || selected.norm.is_some() || selected.rank != 2
            || state.scan.is_some() || state.writer.is_some() || state.raw_writer.is_some()
            || state.byte_raw_writer.is_some() || state.gamma.is_some() || state.norms.is_some()
        { return Err(Error::Binding); }
        if selected.first {
            if state.geometry_active.is_some() { return Err(Error::Binding); }
            state.geometry_active = Some(GeometryActive::new(selected.elements,
                selected.columns.ok_or(Error::Shape)?, &state.directory, keep_encoded_file)?);
        }
        let active = state.geometry_active.as_mut().ok_or(Error::Binding)?;
        if active.encoded.is_some() != keep_encoded_file { return Err(Error::Binding); }
        active.candidate.append_proven_bytes(offset, bytes, active.encoded.as_mut())?;
        let raw_offset = probe(state, offset);
        state.geometry_active.as_mut().ok_or(Error::Binding)?.raw.write(raw_offset, bytes)
            .map_err(const { payload_raw_callback() })?;
        state.offset = state.offset.checked_add(bytes.len() / 4).ok_or(Error::Bounds)?;
        if selected.last {
            let active = state.geometry_active.take().ok_or(Error::Binding)?;
            let summary = active.candidate.finish()?;
            let encoded = match active.encoded {
                Some(writer) => EncodedSnapshot::Bytes(writer.finish_typed().map_err(typed_finish_error)?),
                // No encoded backing was acquired. Seal still requires independent
                // F32 replay into an importer bound to the collected digest.
                None => EncodedSnapshot::Commitment {
                    size: u64::try_from(selected.elements).map_err(bounded_integer_error)?
                        .checked_mul(8).ok_or(Error::Bounds)?,
                    digest: summary.digest,
                },
            };
            let raw = active.raw.finish().map_err(typed_finish_error)?;
            if encoded.digest() != summary.digest { return Err(Error::Binding); }
            let (_, shape) = state.shapes.get(state.cursor).ok_or(Error::Binding)?;
            records.tensors.insert(key.to_owned(), SourceTensor {
                shape: shape.clone(), lower: summary.lower, upper: summary.upper,
                digest: summary.digest, public_q18: None, row_l1: summary.row_l1,
                row_squared_norm: summary.row_squared_norm,
                row_l1_squared_sum: summary.row_l1_squared_sum,
            });
            state.snapshots.push(Snapshot {
                raw: RawSnapshot::Bytes(raw), encoded,
            });
            state.cursor += 1;
            state.offset = 0;
        }
        Ok(())
    }
}

// Exact acquisitions are deliberately additive. The ordinary lexical emitter
// above is frozen, including its diagnostic hook and independent token oracle.
// No field records construction provenance: every bounded attempt re-observes
// actual owners, including owners mutated by intervening ordinary appends.
pub(in crate::replicated_decoder) use append_quote::BoundedContracts;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct QueryDimensions {
    pub shapes: usize,
    pub shape_capacity: usize,
    pub requests: usize,
    pub gamma_keys: usize,
    pub snapshots: usize,
    pub snapshot_capacity: usize,
    pub gamma_capacity: usize,
    pub token_capacity: usize,
    pub tensors: usize,
    pub norms: usize,
    pub schema_capacity: usize,
    pub config_capacity: usize,
    pub cursor: usize,
    pub offset: usize,
    pub key_bytes: usize,
    pub frame_bytes: usize,
    pub owned_key_bytes: usize,
    pub owned_rank: usize,
    pub writer_present: bool,
    pub raw_writer_present: bool,
    pub scanner_present: bool,
    pub gamma_present: bool,
    pub norm_present: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct AppendAdmission {
    pub manifest_peak: usize,
    pub collection_peak: usize,
    pub apply_work: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PayloadBaselines { manifest: usize, collection: usize, pending_block_bytes: usize }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SelectedAppend {
    elements: usize,
    columns: Option<usize>,
    rank: usize,
    key_bytes: usize,
    first: bool,
    last: bool,
    gamma: bool,
    norm: Option<(usize, usize, usize)>,
}

fn bounded_add(a: usize, b: usize) -> Result<usize, Error> {
    source_registry::add_bytes(a, b)
}
fn bounded_tree<T>(count: usize) -> Result<usize, Error> {
    count.max(1).checked_mul(source_registry::tree_entry_bytes::<T>()?).ok_or(Error::Bounds)
}
fn bounded_exact_error(error: pllm_core::exact_buffer::Error) -> Error {
    match error {
        pllm_core::exact_buffer::Error::Allocation => Error::Allocation,
        _ => Error::Bounds,
    }
}
fn bounded_quote_error(_: append_quote::AppendQuoteError) -> Error { Error::Bounds }
fn exact_i64_push_error(_: i64) -> Error { Error::Bounds }
fn exact_u8_push_error(_: u8) -> Error { Error::Bounds }
fn exact_usize_push_error(_: usize) -> Error { Error::Bounds }
fn bounded_integer_error(_: std::num::TryFromIntError) -> Error { Error::Bounds }
fn exact_utf8_error(error: std::string::FromUtf8Error) -> Error {
    drop(error);
    Error::Binding
}
fn exact_zeros(elements: usize) -> Result<Vec<i64>, Error> {
    let mut values = pllm_core::exact_buffer::ExactBuffer::new(elements)
        .map_err(bounded_exact_error)?;
    for _ in 0..elements { values.push(0i64).map_err(exact_i64_push_error)?; }
    Ok(values.finish().map_err(bounded_exact_error)?.into_vec())
}
fn exact_key(key: &str) -> Result<String, Error> {
    let mut bytes = pllm_core::exact_buffer::ExactBuffer::new(key.len())
        .map_err(bounded_exact_error)?;
    for &byte in key.as_bytes() { bytes.push(byte).map_err(exact_u8_push_error)?; }
    let bytes = bytes.finish().map_err(bounded_exact_error)?.into_vec();
    String::from_utf8(bytes).map_err(exact_utf8_error)
}
fn exact_shape(shape: &[usize]) -> Result<Vec<usize>, Error> {
    let mut dimensions = pllm_core::exact_buffer::ExactBuffer::new(shape.len())
        .map_err(bounded_exact_error)?;
    for &dimension in shape { dimensions.push(dimension).map_err(exact_usize_push_error)?; }
    Ok(dimensions.finish().map_err(bounded_exact_error)?.into_vec())
}
fn exact_snapshot_push(snapshots: &mut Vec<Snapshot>, target: usize, snapshot: Snapshot)
    -> Result<(), Error>
{
    if snapshots.len() >= target { return Err(Error::Bounds); }
    if snapshots.len() == snapshots.capacity() {
        let mut replacement = pllm_core::exact_buffer::ExactBuffer::<Snapshot>::new(target)
            .map_err(bounded_exact_error)?.into_initialized_vec();
        // Acquire BEFORE drain. On unwind, drain owns the old suffix and the
        // replacement owns the moved prefix. End drain's borrow before replace.
        for old in snapshots.drain(..) {
            if replacement.len() >= replacement.capacity() { return Err(Error::Bounds); }
            replacement.push(old);
        }
        *snapshots = replacement;
    }
    if snapshots.len() >= snapshots.capacity() { return Err(Error::Bounds); }
    snapshots.push(snapshot);
    Ok(())
}

fn capture_append_dimensions(state: &Collection, manifest: &Manifest, key: &str, bytes: &[u8])
    -> Result<QueryDimensions, Error>
{
    // One indexed borrow under the capture debit, after existing preflight.
    // Only lengths cross into the same attempt's query; no content is read.
    let mut dimensions = QueryDimensions {
        shapes: state.shapes.len(), shape_capacity: state.shapes.capacity(),
        requests: state.requests.len(), gamma_keys: state.gamma_keys.len(),
        snapshots: state.snapshots.len(), snapshot_capacity: state.snapshots.capacity(),
        gamma_capacity: match &state.gamma { Some(values) => values.capacity(), None => 0 },
        token_capacity: state.tokens.capacity(), tensors: manifest.tensors.len(),
        norms: manifest.norms.len(), schema_capacity: manifest.schema.capacity(),
        config_capacity: manifest.config.capacity(), cursor: state.cursor, offset: state.offset,
        key_bytes: key.len(), frame_bytes: bytes.len(),
        owned_key_bytes: 0, owned_rank: 0,
        writer_present: state.writer.is_some(), raw_writer_present: state.raw_writer.is_some(),
        scanner_present: state.scan.is_some(), gamma_present: state.gamma.is_some(),
        norm_present: state.norms.is_some(),
    };
    preflight_append_dimensions(dimensions)?;
    let (name, shape) = state.shapes.get(dimensions.cursor).ok_or(Error::Binding)?;
    dimensions.owned_key_bytes = name.len();
    dimensions.owned_rank = shape.len();
    Ok(dimensions)
}

fn preflight_append_dimensions(d: QueryDimensions) -> Result<(), Error> {
    if d.frame_bytes == 0 || d.frame_bytes > CHUNK * 4 || d.frame_bytes % 4 != 0
        || d.cursor >= d.shapes || d.snapshots > d.shapes || d.key_bytes > MAX_PROGRAM_BYTES
    { return Err(Error::Binding); }
    let mut collection = size_of::<Collection>();
    collection = bounded_add(collection, source_registry::array_bytes::<(String, Vec<usize>)>(d.shape_capacity)?)?;
    collection = bounded_add(collection, bounded_tree::<(String, (usize, usize, usize))>(d.requests)?)?;
    collection = bounded_add(collection, bounded_tree::<String>(d.gamma_keys)?)?;
    collection = bounded_add(collection, source_registry::array_bytes::<Snapshot>(d.snapshot_capacity)?)?;
    collection = bounded_add(collection, source_registry::array_bytes::<i64>(d.gamma_capacity)?)?;
    collection = bounded_add(collection, source_registry::array_bytes::<i64>(d.token_capacity)?)?;
    let mut manifest = bounded_add(size_of::<Manifest>(), d.schema_capacity)?;
    manifest = bounded_add(manifest, d.config_capacity)?;
    manifest = bounded_add(manifest, bounded_tree::<(String, SourceTensor)>(d.tensors)?)?;
    manifest = bounded_add(manifest, bounded_tree::<(String, source_norms::BlockNorms)>(d.norms)?)?;
    if bounded_add(manifest, collection)? > MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
    Ok(())
}

macro_rules! emit_select_append {
    ($name:ident, $error:ty, [$($convert:ident)?], [$($before_lookup:tt)*]) => {
fn $name(state: &Collection, key: &str, offset: usize, bytes: &[u8])
    -> Result<SelectedAppend, $error>
{
    let (name, shape) = state.shapes.get(state.cursor).ok_or(Error::Binding)?;
    let name_len = name.len();
    let key_len = key.len();
    // Retain absolute extent guards and their precedence before content work.
    if name_len > MAX_PROGRAM_BYTES || key_len > MAX_PROGRAM_BYTES
        || source_registry::array_bytes::<usize>(shape.len())? > MAX_PROGRAM_BYTES
    { return Err(Error::Bounds$(.$convert())?); }
    if name_len != key_len || name != key || offset != state.offset
    { return Err(Error::Binding$(.$convert())?); }
    let elements = shape.iter().try_fold(1usize, const { shape_product_callback() })?;
    let end = offset.checked_add(bytes.len() / 4).ok_or(Error::Bounds)?;
    if elements == 0 || bytes.is_empty() || bytes.len() > CHUNK * 4
        || bytes.len() % 4 != 0 || end > elements
    { return Err(Error::Binding$(.$convert())?); }
    $($before_lookup)*
    let norm = state.requests.get(key).copied();
    if let Some((rows, columns, block_rows)) = norm {
        // Real owner preflight rejects zero block_rows BEFORE any division.
        source_norms::BlockScan::exact_layout(rows, columns, block_rows)?;
        if rows.checked_mul(columns).ok_or(Error::Bounds)? != elements {
            return Err(Error::Shape$(.$convert())?);
        }
    }
    Ok(SelectedAppend { elements, columns: if shape.len() == 2 { Some(shape[1]) } else { None },
        rank: shape.len(), key_bytes: key.len(),
        first: offset == 0, last: end == elements,
        gamma: state.gamma_keys.contains(key), norm })
}
    };
}
emit_select_append!(select_append, Error, [], []);
emit_select_append!(select_seeded_append, AppendFailure, [into], [
    append_external(AppendGate::QueryLookup, AppendImport::RegistryLookupInsertClear,
        AppendFacet::RegistryComparisonClear)?;
]);

macro_rules! emit_append_payload_baselines {
    ($name:ident, $error:ty, [$($convert:ident)?], [$($before_observation:tt)*]) => {
fn $name(state: &Collection, manifest: &Manifest)
    -> Result<PayloadBaselines, $error>
{
    let mut collection = bounded_add(size_of::<Collection>(),
        source_registry::array_bytes::<(String, Vec<usize>)>(state.shapes.capacity())?)?;
    // Three literal ordered passes. No block/column/coefficient value traversal.
    for (key, shape) in &state.shapes {
        collection = bounded_add(collection, key.capacity())?;
        collection = bounded_add(collection, source_registry::array_bytes::<usize>(shape.capacity())?)?;
    }
    collection = bounded_add(collection,
        bounded_tree::<(String, (usize, usize, usize))>(state.requests.len())?)?;
    for key in state.requests.keys() { collection = bounded_add(collection, key.capacity())?; }
    collection = bounded_add(collection, bounded_tree::<String>(state.gamma_keys.len())?)?;
    for key in &state.gamma_keys { collection = bounded_add(collection, key.capacity())?; }
    collection = bounded_add(collection, source_registry::array_bytes::<Snapshot>(state.snapshots.capacity())?)?;
    if let Some(gamma) = &state.gamma {
        collection = bounded_add(collection, source_registry::array_bytes::<i64>(gamma.capacity())?)?;
    }
    collection = bounded_add(collection, source_registry::array_bytes::<i64>(state.tokens.capacity())?)?;
    let mut retired = false;
    let mut pending_block_bytes = 0;
    $($before_observation)*
    if let Some(norms) = &state.norms {
        match norms.pending_backing()? {
            None => retired = true,
            Some(backing) => {
                collection = bounded_add(collection, backing.dynamic_bytes)?;
                pending_block_bytes = backing.block_bytes;
                retired = backing.inner == Some(None);
            }
        }
    }
    // The shared helper performs ONE tensor and TWO norm passes. It includes
    // map headers and BlockNorms inline, already in Manifest/tree slots: remove
    // those, retaining actual completed Vec capacity. Normalize empty trees.
    let mut metadata = source_registry::source_metadata_bytes(&manifest.tensors, &manifest.norms)?;
    metadata = metadata.checked_sub(size_of::<BTreeMap<String, SourceTensor>>()
        + size_of::<crate::replicated_decoder::SourceNorms>()).ok_or(Error::Bounds)?;
    metadata = metadata.checked_sub(source_registry::array_bytes::<source_norms::BlockNorms>(manifest.norms.len())?)
        .ok_or(Error::Bounds)?;
    if manifest.tensors.is_empty() {
        metadata = bounded_add(metadata, bounded_tree::<(String, SourceTensor)>(0)?)?;
    }
    if manifest.norms.is_empty() {
        metadata = bounded_add(metadata, bounded_tree::<(String, source_norms::BlockNorms)>(0)?)?;
    }
    let manifest_bytes = bounded_add(bounded_add(bounded_add(size_of::<Manifest>(),
        manifest.schema.capacity())?, manifest.config.capacity())?, metadata)?;
    if bounded_add(manifest_bytes, collection)? > MAX_PROGRAM_BYTES { return Err(Error::Bounds$(.$convert())?); }
    // Inventory precedes continuation refusal. None is never retirement credit.
    if retired { return Err(Error::Binding$(.$convert())?); }
    Ok(PayloadBaselines { manifest: manifest_bytes, collection, pending_block_bytes })
}
    };
}
emit_append_payload_baselines!(append_payload_baselines, Error, [], []);
emit_append_payload_baselines!(seeded_append_payload_baselines, AppendFailure, [into], [
    // Even absent pending state does not waive its qualification. Registry
    // access above is reached only after the seeded selector's registry gate.
    append_external(AppendGate::QueryObservation, AppendImport::PendingRemainingRetirement,
        AppendFacet::PendingObservationRetirement)?;
]);

fn append_acquisition_peaks(state: &Collection, manifest: &Manifest,
    baseline: PayloadBaselines, selected: SelectedAppend, inline: usize)
    -> Result<(usize, usize), Error>
{
    let mut collection = baseline.collection;
    let mut manifest_peak = baseline.manifest;
    if selected.first && selected.gamma {
        collection = bounded_add(collection,
            pllm_core::exact_buffer::layout_bytes::<i64>(selected.elements).map_err(bounded_exact_error)?)?;
    }
    if let Some((rows, columns, block_rows)) = selected.norm {
        let layout = source_norms::BlockScan::exact_layout(rows, columns, block_rows)?;
        if selected.first { collection = bounded_add(collection, layout.block_bytes)?; }
        // Old actual columns remain in baseline. Two prospective column arrays
        // conservatively cover construction/replacement locals without refund.
        collection = bounded_add(collection, layout.column_bytes.checked_mul(2).ok_or(Error::Bounds)?)?;
        if selected.last {
            manifest_peak = bounded_add(manifest_peak, layout.block_bytes.max(baseline.pending_block_bytes))?;
        }
    }
    if selected.last {
        // Add the prospective policy to the ALREADY counted old policy. This is
        // old+prospective, not baseline+old+prospective. Nested payload separate.
        manifest_peak = bounded_add(manifest_peak, bounded_tree::<(String, SourceTensor)>(
            manifest.tensors.len().checked_add(1).ok_or(Error::Bounds)?)?)?;
        manifest_peak = bounded_add(manifest_peak,
            pllm_core::exact_buffer::layout_bytes::<u8>(selected.key_bytes).map_err(bounded_exact_error)?)?;
        manifest_peak = bounded_add(manifest_peak,
            pllm_core::exact_buffer::layout_bytes::<usize>(selected.rank).map_err(bounded_exact_error)?)?;
        if selected.gamma {
            let capacity = if selected.first { selected.elements }
                else { state.gamma.as_ref().ok_or(Error::Binding)?.capacity() };
            manifest_peak = bounded_add(manifest_peak, source_registry::array_bytes::<i64>(capacity)?)?;
        }
        if selected.norm.is_some() {
            manifest_peak = bounded_add(manifest_peak, bounded_tree::<(String, source_norms::BlockNorms)>(
                manifest.norms.len().checked_add(1).ok_or(Error::Bounds)?)?)?;
            manifest_peak = bounded_add(manifest_peak, selected.key_bytes)?;
        }
        if state.snapshots.len() >= state.shapes.len() { return Err(Error::Bounds); }
        if state.snapshots.len() == state.snapshots.capacity() {
            collection = bounded_add(collection, pllm_core::exact_buffer::layout_bytes::<Snapshot>(state.shapes.len())
                .map_err(bounded_exact_error)?)?;
        }
    }
    // Query/controller controls are NOT included here; ingress retains those
    // once in its actual header controller. This is apply's separate working
    // union, including encoded scratch and temporary taken/replacement owners.
    collection = bounded_add(collection, inline)?;
    Ok((manifest_peak, collection))
}

macro_rules! emit_query_admission {
    ($name:ident, $result:ty, $mapper:path, $binding:expr,
     ($state:ident,$manifest:ident,$dimensions:ident,$key:ident,$offset:ident,$bytes:ident,
      $selected:ident,$baseline:ident,$local:ident,$manifest_peak:ident,$collection_peak:ident),
     [$($params:tt)*], $select:path, $baselines:path, [$($tail:tt)*]) => {
fn $name($state: &Collection, $manifest: &Manifest, $dimensions: QueryDimensions,
    $key: &str, $offset: usize, $bytes: &[u8], $($params)*) -> $result {
    // Dimensions cannot be cached across a mutation; same literal phase invokes
    // this once, directly before admit_collection and bounded apply.
    let $selected = $select($state, $key, $offset, $bytes)?;
    let $baseline = $baselines($state, $manifest)?;
    if !$selected.first && (!$dimensions.writer_present || !$dimensions.raw_writer_present
        || !$dimensions.scanner_present || $dimensions.gamma_present != $selected.gamma
        || $dimensions.norm_present != $selected.norm.is_some())
    { return Err($binding); }
    let $local = append_quote::bounded_apply_local($dimensions, $selected).map_err($mapper)?;
    let ($manifest_peak, $collection_peak) = append_acquisition_peaks($state, $manifest, $baseline,
        $selected, $local.inline_bytes)?;
    $($tail)*
}
    };
}
emit_query_admission!(query_append_admission, Result<AppendAdmission, Error>, bounded_quote_error, Error::Binding,
    (state,manifest,dimensions,key,offset,bytes,selected,baseline,local,manifest_peak,collection_peak),
    [contracts: &BoundedContracts], select_append, append_payload_baselines, [
    // No successful partial/local quote: preserve exact missing requirement in
    // the owner-local reducer; fixed outward Error follows existing typed API.
    // Prefix costs were already separately covered/debited, not added to the
    // two payload peaks again. Still require their contracts in this result.
    let _prefix = contracts.prefix_requirements().map_err(bounded_quote_error)?;
    let imported = contracts.apply_requirements().map_err(bounded_quote_error)?;
    Ok(AppendAdmission {
        manifest_peak: bounded_add(manifest_peak, imported.manifest_bytes)?,
        collection_peak: bounded_add(collection_peak, imported.collection_bytes)?,
        apply_work: local.work.checked_add(imported.work).ok_or(Error::Bounds)?,
    })
]);

pub(in crate::replicated_decoder) use append_quote::{AppendFailure, AppendGate, AppendFacet,
    Import as AppendImport, SeededAdmission, append_boundary_error, append_external,
    APPEND_ENTRY_WORK, APPEND_FACTORY_GROUPS, APPEND_ENTRY_GROUPS,
    APPEND_BUILD_GROUPS, AppendFixedGroup, append_group_work,
    seeded_capture_envelope, seeded_query_envelope};

emit_query_admission!(query_seeded_append, Result<SeededAdmission, AppendFailure>,
    append_quote::append_quote_failure, Error::Binding.into(),
    (state,manifest,dimensions,key,offset,bytes,selected,baseline,local,manifest_peak,collection_peak),
     [], select_seeded_append, seeded_append_payload_baselines, [
        qualify_seeded_apply(selected)?;
        let apply_control_bytes = append_quote::seeded_apply_control_bytes()?;
        Ok(SeededAdmission { measured: AppendAdmission { manifest_peak, collection_peak,
            apply_work: local.work }, apply_control_bytes })
    ]);

fn qualify_seeded_apply(selected: SelectedAppend) -> Result<(), AppendFailure> {
    append_external(AppendGate::Apply, AppendImport::ScannerPremises, AppendFacet::ScannerBacking)?;
    if selected.first {
        append_external(AppendGate::Apply, AppendImport::TypedWriterCreationBody, AppendFacet::WriterCreateBacking)?;
        append_external(AppendGate::Apply, AppendImport::ActualDirectoryBody, AppendFacet::PathFactoryPartialDrop)?;
        append_external(AppendGate::Apply, AppendImport::LastDirectoryArc, AppendFacet::LastHandle)?;
        if selected.gamma {
            append_external(AppendGate::Apply, AppendImport::VecZeroAllocator, AppendFacet::ExactZeroBacking)?;
        }
    }
    if selected.norm.is_some() {
        append_external(AppendGate::Apply, AppendImport::NormConstructFinishRetire, AppendFacet::NormRetirement)?;
    }
    if selected.last {
        append_external(AppendGate::Apply, AppendImport::TypedWriterFinishBody, AppendFacet::WriterFinishBacking)?;
        append_external(AppendGate::Apply, AppendImport::CloneStringAllocator, AppendFacet::KeyShapeBacking)?;
        append_external(AppendGate::Apply, AppendImport::RegistryLookupInsertClear, AppendFacet::RegistryComparisonClear)?;
        append_external(AppendGate::Apply, AppendImport::SnapshotVecGrowthDrop, AppendFacet::SnapshotRetirement)?;
    }
    append_external(AppendGate::Apply, AppendImport::CollectionAndManifestDrop, AppendFacet::CollectionPartialDrop)?;
    append_external(AppendGate::Apply, AppendImport::ResidentCapacity, AppendFacet::ResidentBacking)
}

pub(in crate::replicated_decoder) fn seeded_callbacks<'a>(key: &'a str, offset: usize, bytes: &'a [u8]) -> (
    impl for<'s,'m> FnOnce(&'s Collection,&'m Manifest) -> Result<QueryDimensions,Error> + 'a,
    impl for<'s,'m> FnOnce(&'s Collection,&'m Manifest,QueryDimensions) -> Result<SeededAdmission,AppendFailure> + 'a,
    impl for<'s,'r,'o> FnOnce(&'s mut Collection,
        crate::replicated_decoder::program::source_entry::ingress::SourceRecords<'r>,
        &'o crate::original_source::OriginalSourcePlan) -> Result<(),Error> + 'a,
) {
    (move |state,manifest| capture_append_dimensions(state,manifest,key,bytes),
     move |state,manifest,dimensions| query_seeded_append(state,manifest,dimensions,key,offset,bytes),
     append_apply_bounded_typed(key,offset,bytes))
}

fn append_apply_bounded_typed<'a>(key: &'a str, offset: usize, bytes: &'a [u8])
    -> impl for<'s, 'r, 'o> FnOnce(&'s mut Collection,
        crate::replicated_decoder::program::source_entry::ingress::SourceRecords<'r>,
        &'o crate::original_source::OriginalSourcePlan) -> Result<(), Error> + 'a
{
    move |state: &mut Collection, records: crate::replicated_decoder::program::source_entry::ingress::SourceRecords<'_>,
        original: &crate::original_source::OriginalSourcePlan| {
        if !std::ptr::eq(state.root.budget(), original.budget()) { return Err(Error::Binding); }
        let selected = select_append(state, key, offset, bytes)?;
        let (_, shape) = state.shapes.get(state.cursor).ok_or(Error::Binding)?;
        if selected.first {
            state.scan = Some(Scan::new_typed(selected.elements,
                if shape.len() == 2 { Some(shape[1]) } else { None })?);
            state.writer = Some(PublicFileWriter::new_computed_in_typed(
                u64::try_from(selected.elements).map_err(bounded_integer_error)?
                    .checked_mul(8).ok_or(Error::Bounds)?, Arc::clone(&state.directory))
                    .map_err(typed_create_error)?);
            state.raw_writer = Some(PublicFileWriter::new_computed_in_typed(
                u64::try_from(selected.elements).map_err(bounded_integer_error)?
                    .checked_mul(4).ok_or(Error::Bounds)?, Arc::clone(&state.directory))
                    .map_err(typed_create_error)?);
            state.gamma = if selected.gamma { Some(Zeroizing::new(exact_zeros(selected.elements)?)) }
                else { None };
            state.norms = match selected.norm {
                Some((r, c, b)) => Some(source_norms::BlockScan::new_exact(r, c, b)?),
                None => None,
            };
        }
        state.scan.as_mut().ok_or(Error::Binding)?.append_bounded_typed(offset, bytes,
            state.writer.as_mut().ok_or(Error::Binding)?,
            state.gamma.as_mut().map(const { payload_gamma_callback() }), state.norms.as_mut())?;
        state.raw_writer.as_mut().ok_or(Error::Binding)?.write_typed(bytes)
            .map_err(const { payload_raw_callback() })?;
        #[cfg(test)] typed_append_retirement_checkpoint(state);
        state.offset = state.offset.checked_add(bytes.len() / 4).ok_or(Error::Bounds)?;
        if state.offset == selected.elements {
            let summary = state.scan.take().ok_or(Error::Binding)?.finish_typed()?;
            let encoded = state.writer.take().ok_or(Error::Binding)?.finish_typed().map_err(typed_finish_error)?;
            let raw = state.raw_writer.take().ok_or(Error::Binding)?.finish_typed().map_err(typed_finish_error)?;
            if encoded.digest() != summary.digest { return Err(Error::Binding); }
            let gamma = state.gamma.take().map(const { gamma_extraction_callback() });
            let key_copy = exact_key(key)?;
            let shape_copy = exact_shape(shape)?;
            records.tensors.insert(key_copy, SourceTensor {
                shape: shape_copy, lower: summary.lower, upper: summary.upper,
                digest: summary.digest, public_q18: gamma, row_l1: summary.row_l1,
                row_squared_norm: summary.row_squared_norm, row_l1_squared_sum: summary.row_l1_squared_sum,
            });
            if let Some(norms) = state.norms.take() {
                records.norms.insert(exact_key(key)?, norms.finish()?);
            }
            exact_snapshot_push(&mut state.snapshots, state.shapes.len(), legacy_raw_pair!(raw, encoded))?;
            state.cursor += 1;
            state.offset = 0;
        }
        Ok(())
    }
}

pub(in crate::replicated_decoder) fn bounded_callbacks<'a>(key: &'a str, offset: usize,
    bytes: &'a [u8], contracts: &'a BoundedContracts) -> (
    impl for<'s, 'm> FnOnce(&'s Collection, &'m Manifest) -> Result<QueryDimensions, Error> + 'a,
    impl for<'s, 'm> FnOnce(&'s Collection, &'m Manifest, QueryDimensions) -> Result<AppendAdmission, Error> + 'a,
    impl for<'s, 'r, 'o> FnOnce(&'s mut Collection,
        crate::replicated_decoder::program::source_entry::ingress::SourceRecords<'r>,
        &'o crate::original_source::OriginalSourcePlan) -> Result<(), Error> + 'a,
) {
    (move |state, manifest| capture_append_dimensions(state, manifest, key, bytes),
     move |state, manifest, dimensions| query_append_admission(state, manifest, dimensions,
        key, offset, bytes, contracts),
     append_apply_bounded_typed(key, offset, bytes))
}

pub(in crate::replicated_decoder) fn bounded_root_matches(state: &Collection,
    original: &crate::original_source::OriginalSourcePlan) -> bool
{
    std::ptr::eq(state.root.budget(), original.budget())
}

pub(in crate::replicated_decoder) use append_quote::{bounded_capture_envelope,
    bounded_query_envelope, BoundedEnvelope};

#[cfg(test)]
pub(in crate::replicated_decoder) fn bounded_test_collector() -> SourceCollector<Collection> {
    let experiment = serde_json::to_vec(&serde_json::json!({"schema":"pllm.experiment.v1",
        "name":"bounded-query-source", "pipeline":{"model":{"source":"original-tiny-source"},
        "components":{"linear":{"component":crate::replicated_decoder::sdk::PROTOCOL,
        "params":{"weights":"public","range_policy":"checked","max_abs_activation":1,"storage":"compact"}}}},
        "deployment":{"kind":"local","root":"."},
        "budget":{"requests":1,"max_input_tokens":4,"max_new_tokens":2}})).unwrap();
    let (config, _, _) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    let mut publisher = CompactPublisher::new(&experiment, &config, 4, 2, [2; 32], [3; 32]).unwrap();
    let Stage::Collecting(owner) = std::mem::replace(&mut publisher.stage, Stage::Retired) else {
        unreachable!()
    };
    owner
}

#[cfg(test)]
pub(in crate::replicated_decoder) fn bounded_test_frame(state: &Collection) -> (String, [u8; 4]) {
    (state.shapes[state.cursor].0.clone(), 0f32.to_le_bytes())
}

#[cfg(test)]
pub(in crate::replicated_decoder) fn bounded_test_replace_root(state: &mut Collection, root: OwnedBudget) {
    state.root = root;
}

#[cfg(test)]
mod bounded_query_tests {
    use super::*;

    // Independent logical-policy oracle. Do not call production array/tree,
    // metadata, pending-total or peak helpers from this oracle.
    fn array<T>(n: usize) -> u128 { n as u128 * size_of::<T>() as u128 }
    fn nodes<T>(n: usize) -> u128 {
        n.max(1) as u128 * (16 * (size_of::<T>() + size_of::<usize>()) + 128) as u128
    }
    fn baseline_oracle(s: &Collection, m: &Manifest) -> (u128, u128) {
        let mut collection = size_of::<Collection>() as u128
            + array::<(String, Vec<usize>)>(s.shapes.capacity())
            + nodes::<(String, (usize, usize, usize))>(s.requests.len())
            + nodes::<String>(s.gamma_keys.len())
            + array::<Snapshot>(s.snapshots.capacity())
            + array::<i64>(s.tokens.capacity());
        for (key, shape) in &s.shapes {
            collection += key.capacity() as u128 + array::<usize>(shape.capacity());
        }
        for key in s.requests.keys() { collection += key.capacity() as u128; }
        for key in &s.gamma_keys { collection += key.capacity() as u128; }
        if let Some(gamma) = &s.gamma { collection += array::<i64>(gamma.capacity()); }
        // The owner export is needed only to name the genuinely private block
        // element layout. Independently sum its two capacities, not its total.
        if let Some(norms) = &s.norms {
            let p = norms.pending_backing().unwrap().unwrap();
            collection += p.block_bytes as u128;
            if let Some(Some(inner)) = p.inner { collection += array::<u128>(inner.capacity); }
        }
        let mut manifest = size_of::<Manifest>() as u128 + m.schema.capacity() as u128
            + m.config.capacity() as u128
            + nodes::<(String, SourceTensor)>(m.tensors.len())
            + nodes::<(String, source_norms::BlockNorms)>(m.norms.len());
        for (key, tensor) in &m.tensors {
            manifest += key.capacity() as u128 + array::<usize>(tensor.shape.capacity());
            if let Some(gamma) = &tensor.public_q18 { manifest += array::<i64>(gamma.capacity()); }
        }
        for (key, norms) in &m.norms {
            // Existing owner export includes its inline record; tree value
            // slots already contain that record, so remove it exactly once.
            manifest += key.capacity() as u128
                + (norms.metadata_bytes().unwrap() - size_of::<source_norms::BlockNorms>()) as u128;
        }
        (manifest, collection)
    }

    #[test]
    fn bounded_baseline_real_capacities_empty_roots_and_pending_payload_partition() {
        let mut owner = bounded_test_collector();
        owner.phase(0, 0, 1, |state, records, _| {
            // Genuine Vec/String owners, deliberately spare. No allocator
            // over-allocation assumption or fabricated pointers.
            state.shapes[0].0.reserve_exact(19);
            state.shapes[0].1.reserve_exact(13);
            state.snapshots = Vec::with_capacity(state.shapes.len() + 7);
            state.tokens.reserve_exact(17);
            let mut gamma = Vec::with_capacity(23);
            gamma.push(0);
            state.gamma = Some(Zeroizing::new(gamma));
            state.norms = Some(source_norms::BlockScan::new(2, 3, 1)?);
            state.norms.as_mut().unwrap().append(0, &[1, 2, 3])?;
            let mut key = String::with_capacity(31); key.push_str("prior");
            let mut shape = Vec::with_capacity(9); shape.push(1);
            let mut public = Vec::with_capacity(11); public.push(0);
            records.tensors.insert(key, SourceTensor { shape, lower: 0, upper: 0,
                digest: [0; 32], public_q18: Some(public),
                row_l1: None, row_squared_norm: None, row_l1_squared_sum: None });
            let mut completed = source_norms::BlockScan::new(1, 2, 1)?;
            completed.append(0, &[1, 2])?;
            records.norms.insert("completed".into(), completed.finish()?);
            Ok(())
        }).unwrap();
        let s = owner.payload().unwrap();
        let before = (s.shapes.as_ptr(), s.snapshots.as_ptr(), s.tokens.as_ptr(),
            s.gamma.as_ref().unwrap().as_ptr(), s.norms.as_ref().unwrap().pending_backing().unwrap());
        let b = append_payload_baselines(s, owner.manifest()).unwrap();
        let expected = baseline_oracle(s, owner.manifest());
        assert_eq!((b.manifest as u128, b.collection as u128), expected);
        assert_ne!(b.collection as u128,
            expected.1 - array::<Snapshot>(s.snapshots.capacity()));
        assert_eq!(before, (s.shapes.as_ptr(), s.snapshots.as_ptr(), s.tokens.as_ptr(),
            s.gamma.as_ref().unwrap().as_ptr(), s.norms.as_ref().unwrap().pending_backing().unwrap()));
        assert!(b.pending_block_bytes > 0);
        let empty = bounded_test_collector();
        let b = append_payload_baselines(empty.payload().unwrap(), empty.manifest()).unwrap();
        assert_eq!((b.manifest as u128, b.collection as u128),
            baseline_oracle(empty.payload().unwrap(), empty.manifest()));
    }

    #[test]
    fn bounded_real_factories_query_local_success_is_not_production_contract_closure() {
        let owner = bounded_test_collector();
        let (key, bytes) = bounded_test_frame(owner.payload().unwrap());
        let contracts = BoundedContracts::synthetic_arithmetic_only();
        let (capture, query, apply) = bounded_callbacks(&key, 0, &bytes, &contracts);
        let prefix = bounded_capture_envelope(&capture, &query, &apply, &contracts).unwrap();
        let d = capture(owner.payload().unwrap(), owner.manifest()).unwrap();
        let q = bounded_query_envelope(&query, &apply, d, &contracts).unwrap();
        let admission = query(owner.payload().unwrap(), owner.manifest(), d).unwrap();
        let baseline = append_payload_baselines(owner.payload().unwrap(), owner.manifest()).unwrap();
        assert!(admission.manifest_peak >= baseline.manifest);
        assert!(admission.collection_peak >= baseline.collection);
        assert!(admission.apply_work > 0 && prefix.work > 0 && q.work > 0);
        drop(apply);
        let unresolved = BoundedContracts::unresolved();
        let (capture, query, apply) = bounded_callbacks(&key, 0, &bytes, &unresolved);
        assert!(matches!(bounded_capture_envelope(&capture, &query, &apply, &unresolved),
            Err(append_quote::AppendQuoteError::Unresolved(append_quote::Import::PredecessorQueryAndDebit))));
        let d = capture(owner.payload().unwrap(), owner.manifest()).unwrap();
        assert!(matches!(query(owner.payload().unwrap(), owner.manifest(), d), Err(Error::Bounds)));
        drop(apply);
    }

    #[test]
    fn bounded_query_refuses_retired_pending_and_checked_shape_without_mutation() {
        let mut owner = bounded_test_collector();
        owner.phase(0, 0, 1, |state, _, _| {
            let mut norm = source_norms::BlockScan::new_exact(1, 2, 1)?;
            assert_eq!(norm.append_exact(1, &[0]), Err(Error::Shape));
            state.norms = Some(norm);
            Ok(())
        }).unwrap();
        assert!(matches!(append_payload_baselines(owner.payload().unwrap(), owner.manifest()), Err(Error::Binding)));
        owner.phase(0, 0, 1, |state, _, _| {
            state.norms = None;
            state.shapes[0].1 = vec![usize::MAX, 2];
            Ok(())
        }).unwrap();
        let (key, bytes) = bounded_test_frame(owner.payload().unwrap());
        assert!(matches!(select_append(owner.payload().unwrap(), &key, 0, &bytes), Err(Error::Bounds)));
        assert_eq!(owner.payload().unwrap().offset, 0);
        assert!(matches!(source_registry::array_bytes::<i64>(usize::MAX), Err(Error::Bounds)));
    }

    #[test]
    fn bounded_capture_current_record_lengths_and_selection_refusals() {
        let mut owner = bounded_test_collector();
        let (key, bytes) = bounded_test_frame(owner.payload().unwrap());
        let state = owner.payload().unwrap();
        let d = capture_append_dimensions(state, owner.manifest(), &key, &bytes).unwrap();
        assert_eq!((d.owned_key_bytes, d.owned_rank),
            (state.shapes[state.cursor].0.len(), state.shapes[state.cursor].1.len()));
        let shorter = "";
        let d = capture_append_dimensions(state, owner.manifest(), shorter, &bytes).unwrap();
        assert_eq!((d.key_bytes, d.owned_key_bytes), (0, key.len()));
        assert!(matches!(select_seeded_append(state, shorter, 0, &bytes),
            Err(AppendFailure::Native(Error::Binding))));

        // Isolated negative geometry tests, not phase admission or authority.
        owner.phase(0, 0, 1, |state, _, _| {
            state.shapes[state.cursor].1 = vec![usize::MAX, 2];
            assert!(matches!(select_seeded_append(state, shorter, 0, &bytes),
                Err(AppendFailure::Native(Error::Binding)))); // Before the product.
            assert!(matches!(select_seeded_append(state, &key, 0, &bytes),
                Err(AppendFailure::Native(Error::Bounds)))); // Product overflow.
            state.cursor = state.shapes.len();
            Ok(())
        }).unwrap();
        let state = owner.payload().unwrap();
        assert!(matches!(capture_append_dimensions(state, owner.manifest(), &key, &bytes),
            Err(Error::Binding)));
        assert!(matches!(select_append(state, &key, 0, &bytes), Err(Error::Binding)));
    }

    #[test]
    fn bounded_exact_key_shape_gamma_and_snapshot_transfer_capacities() {
        for key in ["", "norm.γ.重み"] {
            let copied = exact_key(key).unwrap();
            assert_eq!(copied, key);
            assert_eq!(copied.capacity(), key.len());
        }
        assert_eq!(exact_shape(&[]).unwrap().capacity(), 0);
        assert_eq!(exact_shape(&[2, 3]).unwrap().capacity(), 2);
        assert_eq!(exact_zeros(7).unwrap().capacity(), 7);
        assert_eq!(exact_zeros(7).unwrap(), [0; 7]);
        assert!(matches!(exact_zeros(usize::MAX), Err(Error::Bounds)));
        let owner = bounded_test_collector();
        fn snapshot(owner: &SourceCollector<Collection>, value: u8) -> Snapshot {
            fn file(owner: &SourceCollector<Collection>, value: u8) -> PublicFile {
                let location = Arc::clone(&owner.payload().unwrap().directory);
                let mut writer = PublicFileWriter::new_computed_in_typed(1, location).unwrap();
                writer.write_typed(&[value]).unwrap();
                writer.finish_typed().unwrap()
            }
            let (raw, encoded) = (file(owner, value), file(owner, value));
            legacy_raw_pair!(raw, encoded)
        }
        let mut snapshots = Vec::with_capacity(1);
        snapshots.push(snapshot(&owner, 1));
        let old = snapshots.as_ptr();
        let digest = snapshots[0].raw.digest();
        exact_snapshot_push(&mut snapshots, 3, snapshot(&owner, 2)).unwrap();
        assert_eq!((snapshots.len(), snapshots.capacity()), (2, 3));
        assert_ne!(snapshots.as_ptr(), old); // New allocated while old still live.
        assert_eq!(snapshots[0].raw.digest(), digest);
        let stable = snapshots.as_ptr();
        exact_snapshot_push(&mut snapshots, 3, snapshot(&owner, 3)).unwrap();
        assert_eq!(snapshots.as_ptr(), stable);
        assert!(matches!(exact_snapshot_push(&mut snapshots, 3, snapshot(&owner, 4)), Err(Error::Bounds)));
        assert_eq!(snapshots.len(), 3);
    }

    #[test]
    fn bounded_actual_query_peaks_feed_real_admission_and_apply_matches_ordinary_typed() {
        // The test driver separately sponsors the read-only query. It exercises
        // its exact returned peaks at REAL header admission, not evidence that
        // the production recurring predecessor/query tariff has been paid.
        let mut ordinary = bounded_test_collector();
        let mut bounded = bounded_test_collector();
        let contracts = BoundedContracts::synthetic_arithmetic_only();
        for _ in 0..3 {
            let (key, shape) = {
                let s = bounded.payload().unwrap();
                s.shapes[s.cursor].clone()
            };
            let elements: usize = shape.iter().product();
            for offset in 0..elements {
                let bytes = (if offset % 2 == 0 { 0.25f32 } else { -0.5f32 }).to_le_bytes();
                ordinary.phase(0, 0, 1, append_apply_typed(&key, offset, &bytes)).unwrap();
                let (capture, query, apply) = bounded_callbacks(&key, offset, &bytes, &contracts);
                let d = capture(bounded.payload().unwrap(), bounded.manifest()).unwrap();
                let admission = query(bounded.payload().unwrap(), bounded.manifest(), d).unwrap();
                bounded.phase(admission.manifest_peak, admission.collection_peak,
                    admission.apply_work, apply).unwrap();
                let a = ordinary.payload().unwrap();
                let b = bounded.payload().unwrap();
                assert_eq!((a.cursor, a.offset), (b.cursor, b.offset));
                assert_eq!(a.gamma.as_ref().map(|v| v.as_slice()), b.gamma.as_ref().map(|v| v.as_slice()));
                if let Some(gamma) = &b.gamma { assert_eq!(gamma.len(), gamma.capacity()); }
                if let Some(norms) = &b.norms {
                    let p = norms.pending_backing().unwrap().unwrap();
                    assert!(p.blocks_len <= p.blocks_capacity);
                    if let Some(Some(inner)) = p.inner { assert_eq!(inner.initialized_columns, inner.capacity); }
                }
            }
            let a = ordinary.manifest();
            let b = bounded.manifest();
            assert_eq!(a.norms, b.norms);
            for (key, tensor) in &a.tensors {
                let other = &b.tensors[key];
                assert_eq!(tensor.shape, other.shape);
                assert_eq!(tensor.public_q18, other.public_q18);
                assert_eq!((tensor.lower, tensor.upper, tensor.digest, tensor.row_l1,
                    tensor.row_squared_norm, tensor.row_l1_squared_sum),
                    (other.lower, other.upper, other.digest, other.row_l1,
                    other.row_squared_norm, other.row_l1_squared_sum));
                assert_eq!(other.shape.len(), other.shape.capacity());
            }
            assert_eq!(bounded.payload().unwrap().snapshots.capacity(), bounded.payload().unwrap().shapes.len());
        }
    }

    #[test]
    fn bounded_duplicate_map_peak_retains_old_and_new_policy_without_extra_old_copy() {
        let mut owner = bounded_test_collector();
        let (key, bytes) = bounded_test_frame(owner.payload().unwrap());
        owner.phase(0, 0, 1, |_, records, _| {
            records.tensors.insert(key.clone(), SourceTensor {
                shape: vec![1], lower: 0, upper: 0, digest: [0; 32], public_q18: None,
                row_l1: None, row_squared_norm: None, row_l1_squared_sum: None,
            });
            Ok(())
        }).unwrap();
        let state = owner.payload().unwrap();
        let target = state.shapes.len();
        assert_eq!(state.snapshots.len(), 0);
        assert_eq!(state.snapshots.capacity(), target);
        assert!(target > 0);
        let expected = baseline_oracle(state, owner.manifest());
        let baseline = append_payload_baselines(state, owner.manifest()).unwrap();
        let snapshot_bytes = array::<Snapshot>(state.snapshots.capacity());
        assert!(snapshot_bytes > 0);
        // The current census already includes the entire reserved array,
        // even though no Snapshot has been initialized in it yet.
        assert_eq!(baseline.collection as u128 - (expected.1 - snapshot_bytes), snapshot_bytes);
        let mut selected = select_append(state, &key, 0, &bytes).unwrap();
        // Arithmetic mutation only: isolate duplicate-key final-frame policy.
        selected.last = true; selected.gamma = false; selected.norm = None;
        let (manifest, collection) = append_acquisition_peaks(state, owner.manifest(), baseline, selected, 0).unwrap();
        assert_eq!(owner.manifest().tensors.len(), 1);
        assert!(owner.manifest().tensors.contains_key(&key));
        let expected_manifest = expected.0
            + nodes::<(String, SourceTensor)>(owner.manifest().tensors.len() + 1)
            + key.len() as u128 + array::<usize>(state.shapes[state.cursor].1.len());
        assert_eq!(manifest as u128, expected_manifest);
        assert_eq!(collection as u128, expected.1);

        let mut owner = bounded_test_collector();
        let (key, bytes) = bounded_test_frame(owner.payload().unwrap());
        let file = |value| {
            let location = Arc::clone(&owner.payload().unwrap().directory);
            let mut writer = PublicFileWriter::new_computed_in_typed(1, location).unwrap();
            writer.write_typed(&[value]).unwrap();
            writer.finish_typed().unwrap()
        };
        let (raw, encoded) = (file(1), file(2));
        let snapshot = legacy_raw_pair!(raw, encoded);
        let mut snapshots = pllm_core::exact_buffer::ExactBuffer::<Snapshot>::new(1)
            .unwrap().into_initialized_vec();
        snapshots.push(snapshot);
        owner.phase(0, 0, 1, |state, records, _| {
            // Construct a real full backing before either baseline census.
            // This isolated arithmetic fixture is not an authenticated append.
            state.snapshots = snapshots;
            records.tensors.insert(key.clone(), SourceTensor {
                shape: vec![1], lower: 0, upper: 0, digest: [0; 32], public_q18: None,
                row_l1: None, row_squared_norm: None, row_l1_squared_sum: None,
            });
            Ok(())
        }).unwrap();
        let state = owner.payload().unwrap();
        let target = state.shapes.len();
        assert_eq!((state.snapshots.len(), state.snapshots.capacity()), (1, 1));
        assert!(state.snapshots.capacity() < target);
        let expected = baseline_oracle(state, owner.manifest());
        let baseline = append_payload_baselines(state, owner.manifest()).unwrap();
        assert_eq!((baseline.manifest as u128, baseline.collection as u128), expected);
        let mut selected = select_append(state, &key, 0, &bytes).unwrap();
        selected.last = true; selected.gamma = false; selected.norm = None;
        let (manifest, collection) = append_acquisition_peaks(state, owner.manifest(), baseline, selected, 0).unwrap();
        assert_eq!(owner.manifest().tensors.len(), 1);
        assert!(owner.manifest().tensors.contains_key(&key));
        let expected_manifest = expected.0
            + nodes::<(String, SourceTensor)>(owner.manifest().tensors.len() + 1)
            + key.len() as u128 + array::<usize>(state.shapes[state.cursor].1.len());
        assert_eq!(manifest as u128, expected_manifest);
        // Old capacity remains in the census; acquire only the new target
        // array on top, without charging another copy of the old array.
        assert_eq!(collection as u128, expected.1 + array::<Snapshot>(target));
    }

    #[test]
    fn bounded_real_apply_preserves_finish_insert_snapshot_order_and_uses_exact_sites() {
        let source = include_str!("compact_publisher.rs");
        let body = source.split("fn append_apply_bounded_typed<'a>").nth(1).unwrap()
            .split("pub(in crate::replicated_decoder) fn bounded_callbacks").next().unwrap();
        let mut cursor = 0;
        for selected_site in ["select_append(state", "Scan::new_typed(",
            "PublicFileWriter::new_computed_in_typed(", "PublicFileWriter::new_computed_in_typed(",
            "exact_zeros(", "BlockScan::new_exact(", ".append_bounded_typed(",
            ".write_typed(bytes)", "typed_append_retirement_checkpoint(state)",
            ".finish_typed()?", ".finish_typed().map_err(typed_finish_error)?",
            ".finish_typed().map_err(typed_finish_error)?", "exact_key(key)?", "exact_shape(shape)?",
            "records.tensors.insert(", "records.norms.insert(exact_key(key)?, norms.finish()?)",
            "exact_snapshot_push(", "state.cursor += 1"]
        {
            cursor += body[cursor..].find(selected_site).unwrap() + selected_site.len();
        }
        assert!(!body.contains("vec_zero"));
        assert!(!body.contains("shape.clone()"));
        assert!(!body.contains("key.into()"));
        assert!(!body.contains("snapshots.push("));
        assert_eq!(body.matches("BlockScan::new_exact(").count(), 1);
        assert_eq!(body.matches(".append_bounded_typed(").count(), 1);
        // Dedicated independent pre-extraction legacy/default/ordinary typed
        // literal expectations remain in typed_append_tests, not regenerated
        // from this source. This new test does not replace their assertions.
    }
}
#[cfg(test)]
fn retirement_payload_facts(state: &Collection) -> retirement::PayloadFacts {
    retirement::PayloadFacts {
        snapshots: state.snapshots.len(), capacity: state.snapshots.capacity(),
        writer: state.writer.is_some(), raw_writer: state.raw_writer.is_some(),
        scan: state.scan.is_some(), gamma: state.gamma.is_some(), norms: state.norms.is_some(),
        cursor: state.cursor, offset: state.offset,
        counter: state.root.budget() as *const _ as usize,
        directory: Arc::as_ptr(&state.directory) as *const () as usize,
    }
}
#[cfg(test)]
fn typed_append_retirement_checkpoint(state: &Collection) {
    tests::structural_puma_seam::write_multiplicity::collector_written(state);
    retirement::checkpoint(state.retirement_all_fields.id(), retirement_payload_facts(state));
}
#[cfg(test)]
impl Drop for Collection {
    fn drop(&mut self) {
        retirement::payload(self.retirement_all_fields.id(), retirement::Point::PayloadDropEnter,
            retirement_payload_facts(self));
        use crate::replicated_decoder::program::source_entry::ingress::handoff_tests;
        if handoff_tests::real_payload_probe_armed(self.root.budget()) {
            // Observe the actual retained file and heap, without retaining either.
            let backing = self.snapshots.first().and_then(|snapshot| snapshot.raw.backing().ok().flatten());
            handoff_tests::observe_real_payload_drop(
                self.root.budget(),
                backing,
                (self.snapshots.as_ptr() as usize, self.snapshots.len(), self.snapshots.capacity()),
            );
        }
    }
}
enum Stage {
    Collecting(SourceCollector<Collection>),
    Sealed(CompiledSource<Collection>),
    Retired,
}

// Borrow the actual schedule; the caller retains its existing phase/debit scope.
fn issue_chunk(
    access: program::schedule_access::PrivateScheduleRef<'_>,
    count: usize,
    state: &mut Collection,
) -> Result<Option<SourceChunk>, Error> {
    while state.issued < count {
        let node = access.node(state.issued)?;
        match node.kind() {
            program::schedule_access::Kind::PublicInput => {
                state.issued += 1;
            }
            program::schedule_access::Kind::Input => {
                if node.lanes() != state.tokens.len() {
                    return Err(Error::Binding);
                }
                let offset = state.issue_offset;
                let n = CHUNK.min(
                    state.tokens.len().checked_sub(offset).ok_or(Error::Binding)?,
                );
                if n == 0 {
                    return Err(Error::Binding);
                }
                let result = source_chunk(
                    node.input_name()?.to_owned(),
                    offset,
                    &state.tokens[offset..offset + n],
                )
                .map_err(allocation)?;
                state.issue_offset += n;
                if state.issue_offset == state.tokens.len() {
                    state.tokens.zeroize();
                    state.issue_offset = 0;
                    state.issued += 1;
                }
                return Ok(Some(result));
            }
            _ => return Err(Error::Binding),
        }
    }
    Ok(None)
}

pub(super) struct CompactPublisher {
    // Explicit custody uses the SAME ingress directory and original ledger.
    // The enum distinguishes a resource-free prepared owner from a started one.
    custody: Option<CompactDirectoryCustody>,
    stage: Stage,
    manifest_bytes: usize,
    collection_bytes: usize,
    visits: u64,
    disk_bytes: usize,
}
struct CompactDirectoryCustody {
    directory: Arc<program::source_entry::snapshot_directory::OwnedSnapshotDirectory>,
    state: CompactDirectoryState,
}
enum CompactDirectoryState { Pending, Started, Failed, RetireFailed, Retired }

macro_rules! emit_compact_append {
    ($name:ident, $error:ty, $ready:expr, $work:expr, $stage:expr,
     $apply:ident, [$($phase_map:tt)*]) => {
    pub(super) fn $name(&mut self, key: &str, offset: usize, bytes: &[u8]) -> Result<(), $error> {
        if !self.ready() { return Err($ready); }
        let result = match &mut self.stage {
            Stage::Collecting(c) => c
                .phase(
                    self.manifest_bytes,
                    self.collection_bytes,
                    self.visits
                        .checked_mul(bytes.len() as u64 + 1)
                        .ok_or($work)?,
                    $apply(key, offset, bytes),
                )
                $($phase_map)*,
            _ => Err($stage),
        };
        if result.is_err() {
            if let Some(custody) = &mut self.custody { custody.state = CompactDirectoryState::Failed; }
            else { self.stage = Stage::Retired; }
        }
        result
    }
    };
}

// Insert directly: no FromIterator Vec/sort scratch. Refuse at first malformed
// RMS weight; non-RMS attributes are not inspected.
// Statement expansion preserves the production iterator's enclosing scope and
// synchronous per-key insert. All semantic bindings cross hygiene explicitly.
macro_rules! gamma_scan {
    ($source:ident, $operations:ident, $op:ident, $key:ident, $emit:block) => {
        let mut $operations = $source.iter();
        while let Some($op) = $operations.next() {
            if $op.operator != pllm_models::ModelOperator::RmsNorm {
                continue;
            }
            let $key = $op.attributes["weight"].as_str().ok_or(Error::Binding)?;
            $emit
        }
    };
}

fn gamma_keys_from_operations(operations: &[pllm_models::ModelOperation])
    -> Result<std::collections::BTreeSet<String>, Error>
{
    let mut keys = std::collections::BTreeSet::new();
    gamma_scan!(operations, operations, op, key, {
        keys.insert(key.to_owned());
    });
    Ok(keys)
}

// Shared lexical collection constructor. Ordinary constructor still expands its
// original closure at collect; the seeded route uses the named factory below.
macro_rules! compact_build_body {
    ($original:ident,$directory:ident,$root:ident,$norm_scan:ident,$norm_bytes:ident,$names:ident) => {{
        let (shapes, vocabulary) =
            program::source_shapes_from_plan($original.plan(), WeightMode::Public)
                .map_err(allocation)?;
        let requests = source_norms::requests_funded(&$original.plan().prefill)?;
        let envelope = source_norms::requests_envelope(&requests)?;
        if envelope.total_bytes
            > mul(4, add($norm_scan, add($norm_bytes, $names).map_err(allocation)?)
                .map_err(allocation)?,).map_err(allocation)?
        { return Err(Error::Bounds); }
        let gamma_keys = gamma_keys_from_operations(&$original.plan().prefill.operations)?;
        let mut ordered = Vec::new();
        ordered.try_reserve_exact(shapes.len()).map_err(allocation)?;
        ordered.extend(shapes);
        let mut snapshots = Vec::new();
        snapshots.try_reserve_exact(ordered.len()).map_err(allocation)?;
        if snapshots.capacity() != ordered.len() || ordered.capacity() != ordered.len() {
            return Err(Error::Bounds);
        }
        Ok(Collection {
            $directory, shapes: ordered, requests, gamma_keys, snapshots,
            #[cfg(test)] retirement_snapshots: retirement::Sentinel::dormant(),
            writer: None,
            #[cfg(test)] retirement_writer: retirement::Sentinel::dormant(),
            raw_writer: None,
            #[cfg(test)] retirement_raw_writer: retirement::Sentinel::dormant(),
            #[cfg(all(test, unix))]
            byte_raw_writer: None,
            #[cfg(all(test, unix))]
            geometry_active: None,
            scan: None, gamma: None, norms: None, tokens: Zeroizing::new(Vec::new()),
            cursor: 0, offset: 0, issued: 0, issue_offset: 0, vocabulary, $root,
            #[cfg(test)] retirement_all_fields: retirement::Sentinel::dormant(),
        })
    }};
}

fn seeded_build_factory(directory: Arc<dyn pllm_core::public_file::SnapshotDirectory>,
    root: OwnedBudget, norm_scan: usize, norm_bytes: usize, names: usize)
    -> impl for<'o,'r> FnOnce(&'o crate::original_source::OriginalSourcePlan,
        crate::replicated_decoder::program::source_entry::ingress::SourceRecords<'r>) -> Result<Collection,Error>
{
    move |original, _| compact_build_body!(original,directory,root,norm_scan,norm_bytes,names)
}

// No maps before admission. Count occurrences (aliases may overcount).
#[derive(Default)]
struct SourceStorageShape {
    gamma_count: usize,
    rank_one_width: usize,
    projection_rows: usize,
    rotary_width: Option<usize>,
}

impl SourceStorageShape {
    fn record(&mut self, operator: pllm_models::ModelOperator, attribute: &str, width: usize)
        -> Result<(), Error>
    {
        use pllm_models::ModelOperator;
        let gamma = operator == ModelOperator::RmsNorm && attribute == "weight";
        if gamma {
            self.gamma_count = bounded_add(self.gamma_count, 1)?;
        }
        // source_shapes_from_plan allows a later bias to replace a gamma shape.
        if gamma || attribute == "bias" {
            self.rank_one_width = self.rank_one_width.max(width);
        }
        // Each norm request refers to a Linear weight or its optional bias.
        if operator == ModelOperator::Linear {
            self.projection_rows = bounded_add(self.projection_rows, width)?;
        }
        Ok(())
    }

    fn gamma_bytes(&self) -> Result<usize, Error> {
        source_registry::array_bytes::<i64>(
            self.gamma_count.checked_mul(self.rank_one_width).ok_or(Error::Bounds)?)
    }

    fn norm_block_bytes(&self) -> Result<usize, Error> {
        // Every accepted request has rows divisible by its rotary width.
        // requests_envelope independently rejects metadata above its set limit.
        let blocks = self.rotary_width.map_or(0, |width| self.projection_rows / width);
        blocks.checked_mul(source_norms::retained_block_size()).ok_or(Error::Bounds)
            .map(|bytes| bytes.min(source_norms::MAX_METADATA_BYTES))
    }
}

// One lexical census for the String constructor and supplied-header sibling.
// Empty ordinary splices preserve old acquisition order and mapper identities.
macro_rules! compact_constructor_census {
    ($header:ident,$rows:ident,$outputs:ident,$publisher:ty,$add:ident,$mul:ident,$map:ident,
     ($count:ident,$names:ident,$width:ident,$records:ident,$max_id_bytes:ident,
      $norm_scan:ident,$norm_bytes:ident,$manifest_bytes:ident,$collection_bytes:ident,
      $visits:ident,$initial_collection_bytes:ident,$initial_visits:ident),
     ($census_error:expr,$shape_error:expr,$width_error:expr,$visits_error:expr,$initial_error:expr),
     [$($pre_walk:tt)*],[$($pre_core:tt)*],$backing_bytes:expr,$writer_creation_bytes:expr) => {
        let $count = $header.original().plan().prefill.operations.len();
        let census_work = $mul($mul($add($count, 1)?, $add($count, 1)?)?, 256)?;
        let census_with_id_bound = $add(census_work, $mul(2, $count)?)?;
        $header.admit_collection(0,0,
            u64::try_from(census_with_id_bound).map_err(|_| $census_error)?,)
            .map_err($map)?;
        $($pre_walk)*
        let plan = $header.original().plan();
        let mut $names = 0usize;
        let mut $width = 1usize;
        let mut $records = 0usize;
        let mut $max_id_bytes = 0usize;
        let mut storage = SourceStorageShape::default();
        for op in &plan.prefill.operations {
            $names = $add($names, op.id.len())?;
            $max_id_bytes = $max_id_bytes.max(op.id.len());
            let lanes = usize::try_from(*op.output_shape.last().ok_or($shape_error)?)
                .map_err(|_| $width_error)?;
            $width = $width.max(lanes);
            if op.operator == pllm_models::ModelOperator::RotaryEmbedding {
                let width = lanes.max(1);
                storage.rotary_width = Some(storage.rotary_width.map_or(width, |old| old.min(width)));
            }
            for attribute in ["weight", "bias"] {
                if let Some(key) = op.attributes.get(attribute).and_then(|v| v.as_str()) {
                    $names = $add($names, key.len())?;
                    $records = $add($records, 1)?;
                    storage.record(op.operator, attribute, lanes).map_err($map)?;
                }
            }
        }
        let tree = source_registry::tree_entry_bytes::<(String, SourceTensor)>().map_err($map)?;
        let norm_tree = source_registry::tree_entry_bytes::<(String, source_norms::BlockNorms)>().map_err($map)?;
        let shape_bytes = $mul($records, $add(tree, 2 * size_of::<usize>())?)?;
        let gamma_bytes = storage.gamma_bytes().map_err($map)?;
        let $norm_bytes = $add($mul($records, norm_tree)?, storage.norm_block_bytes().map_err($map)?)?;
        let $manifest_bytes = $add($add(size_of::<Manifest>(),
            $add($header.manifest().schema.capacity(), $header.manifest().config.capacity(),)?,)?,
            $mul(4, $add($add(shape_bytes, gamma_bytes)?, $add($norm_bytes, $names)?)?,)?,)?;
        let $norm_scan = source_norms::BlockScan::storage_hull_bytes($width).map_err($map)?;
        $($pre_core)*
        let files = $mul($records, $add($add(size_of::<Snapshot>(),
            $mul(2, $backing_bytes)?,)?,
            $add(2 * size_of::<PublicFileWriter>() + 4 * size_of::<Sha256>(),
                $mul(2, $writer_creation_bytes)?,)?,)?,)?;
        let scratch = $add($add(compact_publisher_scan_bytes(),
            $mul(4, size_of::<Arc<dyn pllm_core::public_file::SnapshotDirectory>>(),)?,)?,
            $add(8 * CHUNK * size_of::<u64>(), $mul($rows + $outputs + 1, 32)?)?,)?;
        let $collection_bytes = $add($mul(4, $names)?, $add(
            $mul(3, size_of::<Publisher>() + size_of::<$publisher>() + size_of::<Collection>(),)?,
            $add(scratch, $mul(4, $add($add(shape_bytes, $names)?,
                $add(gamma_bytes, $add($add(files, $norm_scan)?, $norm_bytes)?)?,)?,)?,)?,)?,)?;
        let $visits = u64::try_from($add(census_work,
            $mul($mul($add($width, 1)?, $add($width, 1)?)?, 256)?,)?)
            .map_err(|_| $visits_error)?;
        let reverse = source_norms::funded_reverse_quote($count, $max_id_bytes).map_err($map)?;
        let known = constructor_retained::known_retained_bytes($count, $names).map_err($map)?;
        let $initial_collection_bytes = $add($collection_bytes, $add(reverse.peak_bytes, known)?)?;
        let $initial_visits = $visits.checked_add(reverse.work).ok_or($initial_error)?;
    };
}

macro_rules! compact_disk_tail {
    ($owner:ident,$disk_bytes:ident,$map:ident,$overflow:expr) => {
        let $disk_bytes = checked_disk_demand(&$owner.payload().map_err($map)?.shapes)
            .ok_or_else(|| $overflow)?;
    };
}

// Borrow only shapes; caller retains payload/error precedence and disk custody.
// Explicit next loops expose the successful and first-failure helper prefixes.
fn checked_disk_demand(shapes: &[(String, Vec<usize>)]) -> Option<usize> {
    let mut words = 0usize;
    let mut outer = shapes.iter();
    while let Some((_, shape)) = outer.next() {
        let mut n = 1usize;
        let mut inner = shape.iter();
        while let Some(d) = inner.next() {
            n = match n.checked_mul(*d) {
                Some(value) => value,
                None => return None,
            };
        }
        words = match words.checked_add(n) {
            Some(value) => value,
            None => return None,
        };
    }
    words.checked_mul(20)
}

fn seeded_native(error: Error) -> AppendFailure { AppendFailure::Native(error) }
fn seeded_mul(a: usize,b: usize) -> Result<usize,Error> {
    a.checked_mul(b).ok_or(Error::Bounds)
}

pub(in crate::replicated_decoder) fn build_collecting(mut header: SourceHeaderEntry)
    -> Result<SourceCollector<Collection>,AppendFailure>
{
    let rows=header.manifest().rows;
    let outputs=header.manifest().outputs;
    compact_constructor_census!(header,rows,outputs,CompactPublisher,bounded_add,seeded_mul,seeded_native,
        (count,names,width,records,max_id_bytes,norm_scan,norm_bytes,manifest_bytes,
         collection_bytes,visits,initial_collection_bytes,initial_visits),
        (Error::Bounds,Error::Binding,Error::Bounds,Error::Bounds,Error::Bounds), [
            let extra=append_quote::seeded_census_envelope(count)?;
            header.admit_collection(0,0,extra.work)?;
            append_external(AppendGate::Census,AppendImport::RegistryLookupInsertClear,
                AppendFacet::AttributeComparison)?;
        ], [
            // Typed substitution does not qualify evaluation, parent arithmetic,
            // or lifecycle, or authorize crossing the existing refusal.
            append_external(AppendGate::Build,AppendImport::TypedWriterCreationBody,
                AppendFacet::CoreBackingStringError)?;
        ], match pllm_core::public_file::BACKING_BYTES {
            Ok(bytes) => bytes,
            Err(_) => return Err(AppendFailure::Native(Error::Bounds)),
        }, match pllm_core::public_file::WRITER_CREATION_BYTES {
            Ok(bytes) => bytes,
            Err(_) => return Err(AppendFailure::Native(Error::Bounds)),
        });
    let body=append_quote::seeded_build_envelope(count,records,max_id_bytes,names,width)?;
    // Backing includes temporary source_shapes_from_plan::known map and owned
    // String errors, not just final shapes. Cleanup precedes closure captures.
    append_external(AppendGate::Build,AppendImport::CloneStringAllocator,
        AppendFacet::ShapesKnownMapStringError)?;
    append_external(AppendGate::Build,AppendImport::RegistryLookupInsertClear,
        AppendFacet::ActivationJsonLookup)?;
    append_external(AppendGate::Build,AppendImport::NormConstructFinishRetire,
        AppendFacet::NormRetirement)?;
    append_external(AppendGate::Build,AppendImport::SnapshotVecGrowthDrop,
        AppendFacet::SnapshotRetirement)?;
    append_external(AppendGate::Build,AppendImport::CloneStringAllocator,
        AppendFacet::KeyShapeBacking)?;
    append_external(AppendGate::Build,AppendImport::CollectionAndManifestDrop,
        AppendFacet::CollectionPartialDrop)?;
    append_external(AppendGate::Build,AppendImport::ResidentCapacity,
        AppendFacet::ResidentBacking)?;
    // Buy argument evaluation, closure creation and cleanup BEFORE root/directory
    // clones or factory construction; collect's own debit still remains distinct.
    header.admit_collection(0,0,body.work)?;
    let root=header.clone_collection_budget()?;
    let directory=Arc::clone(header.directory()) as Arc<dyn pllm_core::public_file::SnapshotDirectory>;
    let build=seeded_build_factory(directory,root,norm_scan,norm_bytes,names);
    let initial_collection_bytes=bounded_add(initial_collection_bytes,body.inline_bytes)?;
    let mut owner=header.collect(manifest_bytes,initial_collection_bytes,initial_visits,build)?;
    #[cfg(test)]
    crate::replicated_decoder::program::source_entry::ingress::handoff_tests::observe_real_collector(&mut owner);
    compact_disk_tail!(owner,disk_bytes,seeded_native,Error::Bounds);
    append_quote::append_disk_backing(disk_bytes)?;
    // Exact computed demand is retained in this branch's logical endpoint. No
    // resident lease pretends to supply SDK disk/input sponsorship.
    let _disk_demand=disk_bytes;
    Ok(owner)
}

impl CompactPublisher {
    /// Dormant only. There is no activated caller and no predecessor funding
    /// claim. All new fallible arithmetic/factory work is inside the attempt.
    #[allow(dead_code)]
    pub(super) fn append_bounded_typed(&mut self, key: &str, offset: usize, bytes: &[u8])
        -> Result<(), Error>
    {
        if !self.ready() { return Err(Error::Binding); }
        let result = match &mut self.stage {
            Stage::Collecting(owner) => owner.phase_compact_bounded(key, offset, bytes),
            _ => Err(Error::Binding),
        };
        if result.is_err() {
            if let Some(custody) = &mut self.custody { custody.state = CompactDirectoryState::Failed; }
            else { self.stage = Stage::Retired; }
        }
        result
    }
    /// Host-only provisioned expectations, NOT a worker/payload/SDK entrypoint.
    /// Session is supplied by the admitted host; no new randomness or activation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_raw_host(
        experiment: &[u8],
        config: &[u8],
        rows: usize,
        outputs: usize,
        session: [u8; 32],
        source: [u8; 32],
        composition: [u8; 32],
        expected: Option<HostRawExpectations<'_>>,
    ) -> Result<RawHost, String> {
        let header = SourceHeaderEntry::begin_raw_host(
            experiment, config, rows, outputs, session, source, composition, expected,
        )
        .map_err(native)?;
        RawHost::prepare(header).map_err(native)
    }

    pub(super) fn new(
        experiment: &[u8],
        config: &[u8],
        rows: usize,
        outputs: usize,
        source: [u8; 32],
        composition: [u8; 32],
    ) -> Result<Self, String> {
        Self::construct(experiment, config, rows, outputs, source, composition, false)
    }
    pub(super) fn prepare(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
        source: [u8; 32], composition: [u8; 32],
    ) -> Result<Self, String> {
        Self::construct(experiment, config, rows, outputs, source, composition, true)
    }
    fn construct(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
        source: [u8; 32], composition: [u8; 32], pending: bool,
    ) -> Result<Self, String> {
        if outputs != 2 {
            return Err("compact publisher requires exactly two output epochs".into());
        }
        let mut session = [0; 32];
        getrandom::fill(&mut session).map_err(|_| "replicated OS randomness failed")?;
        let begin = if pending { SourceHeaderEntry::prepare_compact } else { SourceHeaderEntry::begin };
        let mut header = begin(
            experiment,
            config,
            rows,
            outputs,
            session,
            source,
            composition,
        )
        .map_err(compact_norm_error)?;
        compact_constructor_census!(header,rows,outputs,Self,add,mul,compact_norm_error,
            (count,names,width,records,max_id_bytes,norm_scan,norm_bytes,manifest_bytes,
             collection_bytes,visits,initial_collection_bytes,initial_visits),
            ("compact census work overflow","empty compact source shape","compact width overflow",
             "compact visits overflow","compact initial visits overflow"), [],[],
            pllm_core::public_file::backing_bytes()?,
            pllm_core::public_file::writer_creation_bytes()?);
        let root = header.clone_collection_budget().map_err(compact_norm_error)?;
        let custody = pending.then(|| CompactDirectoryCustody {
            directory: Arc::clone(header.directory()), state: CompactDirectoryState::Pending,
        });
        let directory =
            Arc::clone(header.directory()) as Arc<dyn pllm_core::public_file::SnapshotDirectory>;
        #[cfg(test)]
        tests::structural_puma_seam::before_manifest_reservation_collect(&header, manifest_bytes);
        #[cfg(test)]
        let (constructor_manifest_bytes, constructor_initial_collection_bytes) =
            dense_constructor_operand_tests::operands(
                &header, records, width, norm_bytes, manifest_bytes, collection_bytes,
                initial_collection_bytes, visits, initial_visits, (count, max_id_bytes))?;
        let owner = header
            .collect({
                #[cfg(test)]
                { tests::structural_puma_seam::manifest_reservation_operand(constructor_manifest_bytes) }
                #[cfg(not(test))]
                { manifest_bytes }
            }, {
                #[cfg(test)]
                { constructor_initial_collection_bytes }
                #[cfg(not(test))]
                { initial_collection_bytes }
            }, initial_visits, |original, _| {
                #[cfg(test)]
                dense_constructor_operand_tests::before_body();
                compact_build_body!(original,directory,root,norm_scan,norm_bytes,names)
            })
            .map_err(compact_norm_error)?;
        #[cfg(test)]
        let mut owner = owner;
        #[cfg(test)]
        crate::replicated_decoder::program::source_entry::ingress::handoff_tests::observe_real_collector(&mut owner);
        compact_disk_tail!(owner,disk_bytes,compact_norm_error,String::from("compact publisher capacity overflow"));
        // Client raw F32 + Q18, plus E's Q18 importer snapshot. Outer SDK disk
        // reservation MUST cover this for the whole handle lifetime; no native
        // resident-byte lease is misrepresented as a filesystem reservation.
        #[cfg(test)]
        tests::observe_constructor_names(names);
        Ok(Self {
            custody,
            stage: Stage::Collecting(owner),
            manifest_bytes,
            collection_bytes,
            visits,
            disk_bytes,
        })
    }
    pub(super) fn retained(&self) -> bool { self.custody.is_some() }
    pub(super) fn start(&mut self) -> Result<(), String> {
        let custody = self.custody.as_mut().ok_or("compact owner is not pending")?;
        if !matches!(custody.state, CompactDirectoryState::Pending) {
            return Err("compact acquisition already attempted".into());
        }
        custody.state = CompactDirectoryState::Failed;
        custody.directory.start().map_err(native)?;
        custody.state = CompactDirectoryState::Started;
        Ok(())
    }
    pub(super) fn retire(&mut self) -> Result<(), String> {
        let custody = self.custody.as_mut().ok_or("compact owner has no explicit custody")?;
        if matches!(custody.state, CompactDirectoryState::Retired) { return Ok(()); }
        if matches!(custody.state, CompactDirectoryState::RetireFailed) {
            return Err("compact directory retirement previously failed".into());
        }
        custody.state = CompactDirectoryState::RetireFailed;
        // Keep the original stage, its directory handles, payload and covering
        // leases intact on failure. Anonymous snapshot handles need no unlink.
        custody.directory.retire().map_err(native)?;
        self.stage = Stage::Retired;
        custody.state = CompactDirectoryState::Retired;
        Ok(())
    }
    fn ready(&self) -> bool {
        self.custody.as_ref().is_none_or(const { readiness_callback() })
    }
    pub(super) fn shapes(&self) -> &[(String, Vec<usize>)] {
        match &self.stage {
            Stage::Collecting(c) => c.payload().map(|v| v.shapes.as_slice()).unwrap_or(&[]),
            Stage::Sealed(c) => c.payload().map(|v| v.shapes.as_slice()).unwrap_or(&[]),
            Stage::Retired => &[],
        }
    }
    pub(super) fn disk_bytes(&self) -> usize {
        self.disk_bytes
    }
    pub(super) fn storage_kind(&self) -> Option<&'static str> {
        match &self.stage {
            Stage::Sealed(c) => c.program().ok().map(|p| p.program().storage_kind()),
            _ => None,
        }
    }
    pub(super) fn directory(&self) -> Result<&std::path::Path, String> {
        if let Some(custody) = &self.custody {
            return match custody.state {
                CompactDirectoryState::Pending => program::source_entry::snapshot_directory::parent().map_err(native),
                CompactDirectoryState::Started => Ok(custody.directory.path()),
                _ => Err("compact directory unavailable after failed operation".into()),
            };
        }
        match &self.stage {
            Stage::Collecting(c) => Ok(c.directory().path()),
            Stage::Sealed(c) => c.directory().map(|d| d.path()).map_err(native),
            Stage::Retired => Err("compact publisher is retired".into()),
        }
    }
    emit_compact_append!(append, String, "compact acquisition not ready".into(),
        "compact frame work overflow", "compact publisher is not collecting".into(),
        append_apply, [.map_err(native)]);
    emit_compact_append!(append_typed, Error, Error::Binding, Error::Bounds,
        Error::Binding, append_apply_typed, []);
    pub(super) fn seal(&mut self, ids: &[u32]) -> Result<(), String> {
        if !self.ready() { return Err("compact acquisition not ready".into()); }
        // Reject wrong-stage and failed collectors without extracting or
        // dropping their existing owner. Fallible collecting transitions below
        // still require the separate retained-ownership repair.
        if !matches!(&self.stage, Stage::Collecting(owner) if owner.payload().is_ok()) {
            return Err("compact publisher is not collecting".into());
        }
        let stage = std::mem::replace(&mut self.stage, Stage::Retired);
        let Stage::Collecting(mut owner) = stage else {
            return Err("compact publisher is not collecting".into());
        };
        let expected = owner.manifest().rows;
        let feed_visits = self
            .visits
            .checked_mul(
                (self.disk_bytes / 20)
                    .checked_add(ids.len())
                    .and_then(|n| n.checked_add(1))
                    .ok_or("compact feed work overflow")? as u64,
            )
            .ok_or("compact feed work overflow")?;
        owner
            .phase(
                self.manifest_bytes,
                self.collection_bytes,
                feed_visits,
                seal_feed_callback(&ids, &expected),
            )
            .map_err(native)?;
        // Feed original retained F32 bytes, never lossy reconstruction from Q18.
        let compiled = owner
            .finish(|state, import| {
                #[cfg(all(test, target_os = "macos"))]
                if let Some(mode) = receipt::selected() {
                    return receipt::feed(mode, state, import);
                }
                #[cfg(test)]
                if let Some(mode) = tests::structural_puma_seam::i64le::select() {
                    use tests::structural_puma_seam::i64le as witness;
                    import.replay_collected_for_tests(state.root.budget(), state.directory.as_ref(), |mut replay| {
                        replay_raw_frames!(state, (key, offset, bytes, snapshot), [
                            witness::after_read(&replay, mode, key, offset)?;
                            // Corruption fixture changes one sign only, preserving all
                            // absolute row/block certificates. No collector mutation.
                            let corrupted = witness::corrupt_frame(mode, key, offset, bytes);
                            let bytes = corrupted.as_deref().unwrap_or(bytes);
                        ], [
                            replay = replay.append(key, offset, bytes, witness::rows(mode),
                                |path| witness::word_path(key, offset, path))?;
                        ], [
                            witness::after_append(&replay, key, offset, &snapshot.raw, &snapshot.encoded)?;
                        ], [replay =], [replay.after_real_import_append], []);
                        if witness::reaches_eof(mode) {
                            witness::at_eof(mode, state, &replay)?;
                            Ok(replay)
                        } else {
                            // Preserve the original early-stop modes.
                            Err(Error::Retired)
                        }
                    })?;
                    // EOF reaches the real consuming finish, whose digest-only
                    // refusal still prevents graph/share handoff.
                    if witness::reaches_eof(mode) { return Ok(()); }
                    return Err(Error::Retired);
                }
                #[cfg(all(test, unix))]
                if let Some(mode) = tests::structural_puma_seam::raw_read_debit::select() {
                    use tests::structural_puma_seam::raw_read_debit as witness;
                    use program::source_entry::CollectedReplayRows;
                    import.replay_collected_for_tests(state.root.budget(), state.directory.as_ref(), |mut replay| {
                        replay_raw_frames!(state, (key, offset, bytes, snapshot), [
                            witness::after_read(key, offset, bytes, &snapshot.raw);
                        ], [
                            replay = replay.append(key, offset, bytes, CollectedReplayRows::FixedTryProofTypedWriter,
                                |path| witness::word_path(key, offset, path))?;
                        ], [
                            witness::after_append(&replay, key, offset)?;
                        ], [replay =], [replay.after_real_import_append], [], [witness::read_frame, replay, mode]);
                        panic!("raw read debit witness traversed beyond its target");
                    })?;
                    unreachable!("raw read debit witness cannot complete traversal");
                }
                #[cfg(test)]
                if let Some(rows) = tests::structural_puma_seam::select_contained_replay() {
                    import.replay_collected_for_tests(state.root.budget(), state.directory.as_ref(), |mut replay| {
                        replay_raw_frames!(state, (key, offset, bytes, snapshot), [
                            tests::structural_puma_seam::installed_after_raw_read(&replay, key, offset)?;
                        ], [
                            replay = replay.append(key, offset, bytes, rows, |path| {
                                tests::structural_puma_seam::installed_word_path(key, offset, path);
                            })?;
                        ], [
                            tests::structural_puma_seam::installed_after_append(&replay, key, offset, &snapshot.encoded)?;
                        ], [replay =], [replay.after_real_import_append], []);
                        Ok(replay)
                    })?;
                    tests::structural_puma_seam::installed_traversal_complete();
                    return Ok(());
                }
                #[cfg(test)]
                tests::structural_puma_seam::before_replay(state, import);
                replay_raw_frames!(state, (key, offset, bytes, snapshot), [], [
                    import.append(key, offset, bytes)?;
                ], [], [], [crate::replicated_decoder::program::source_entry::ingress::handoff_tests::after_real_import_append], [import,]);
                Ok(())
            })
            .map_err(compact_norm_error)?;
        if compiled.program().map_err(native)?.program().storage_kind() != "compact" {
            return Err("compact publisher storage differs".into());
        }
        self.stage = Stage::Sealed(compiled);
        Ok(())
    }
    pub(super) fn cancel(&mut self) {
        if let Some(custody) = &mut self.custody {
            if matches!(custody.state, CompactDirectoryState::Pending | CompactDirectoryState::Started) { custody.state = CompactDirectoryState::Failed; }
            return;
        }
        self.stage = Stage::Retired;
    }

    pub(super) fn manifest(&mut self) -> Result<Vec<u8>, String> {
        if !self.ready() { return Err("compact acquisition not ready".into()); }
        let Stage::Sealed(owner) = &mut self.stage else {
            return Err("replicated publisher not sealed".into());
        };
        // Clone ONLY the actual wrapper's retained Arc, never construct/adopt a
        // SourceRequestProgram from it. Clone allocates no new graph or backing.
        let program = Arc::clone(owner.program().map_err(native)?.program());
        let bytes = add(self.collection_bytes, mul(self.manifest_bytes, 16)?)?;
        owner
            .phase(bytes, self.visits, |_| {
                let manifest = program
                    .compact_storage()
                    .ok_or(Error::Binding)?
                    .source_manifest()?;
                let wire = Wire {
                    manifest,
                    program: program.digest(),
                };
                let result = serde_json::to_vec(&wire).map_err(allocation)?;
                if result.capacity() > bytes {
                    return Err(Error::Bounds);
                }
                Ok(result)
            })
            .map_err(native)
    }
    pub(super) fn next_chunk(&mut self) -> Result<Option<SourceChunk>, String> {
        if !self.ready() { return Err("compact acquisition not ready".into()); }
        let Stage::Sealed(owner) = &mut self.stage else {
            return Err("replicated publisher not sealed".into());
        };
        let wrapper = owner.program().map_err(native)?;
        let count = wrapper.input_count();
        let program = Arc::clone(wrapper.program());
        owner
            .phase(self.collection_bytes, self.visits, |state| {
                let access = program.schedule_access();
                issue_chunk(access, count, state)
            })
            .map_err(native)
    }
    pub(super) fn finish_outcome(&mut self, frames: [&[u8]; 3]) -> Result<FinalOutcome, String> {
        if !self.ready() { return Err("compact acquisition not ready".into()); }
        let Stage::Sealed(owner) = &mut self.stage else {
            return Err("replicated publisher not sealed".into());
        };
        let program = Arc::clone(owner.program().map_err(native)?.program());
        let count = owner.program().map_err(native)?.input_count();
        owner
            .phase(self.collection_bytes, self.visits, |state| {
                // Any trailing public inputs are metadata, not extra secret shares.
                let access = program.schedule_access();
                while state.issued < count {
                    if access.node(state.issued)?.kind()
                        != program::schedule_access::Kind::PublicInput
                    {
                        return Err(Error::Binding);
                    }
                    state.issued += 1;
                }
                let manifest = program
                    .compact_storage()
                    .ok_or(Error::Binding)?
                    .source_manifest()?;
                finish_manifest_outcome(manifest, program.digest(), frames, Some(state.vocabulary))
                    .map_err(allocation)
            })
            .map_err(native)
    }
}

#[cfg(test)]
impl Publisher {
    // Expose only the ordinary collect inputs for the genuine-header pressure
    // witness. Keep the census debit and all backing terms unchanged.
    pub(in crate::replicated_decoder) fn ordinary_collection_for_test(
        header: &mut SourceHeaderEntry,
    ) -> Result<(
        usize,
        usize,
        u64,
        impl for<'o, 'r> FnOnce(
            &'o crate::original_source::OriginalSourcePlan,
            program::source_entry::ingress::SourceRecords<'r>,
        ) -> Result<Collection, Error>,
    ), String> {
        let rows = header.manifest().rows;
        let outputs = header.manifest().outputs;
        compact_constructor_census!(header,rows,outputs,CompactPublisher,add,mul,native,
            (count,names,width,records,max_id_bytes,norm_scan,norm_bytes,manifest_bytes,
             collection_bytes,visits,initial_collection_bytes,initial_visits),
            ("compact census work overflow","empty compact source shape","compact width overflow",
             "compact visits overflow","compact initial visits overflow"), [],[],
            pllm_core::public_file::backing_bytes()?,
            pllm_core::public_file::writer_creation_bytes()?);
        let root = header.clone_collection_budget().map_err(native)?;
        let directory =
            Arc::clone(header.directory()) as Arc<dyn pllm_core::public_file::SnapshotDirectory>;
        let directory_id = Arc::as_ptr(&directory) as *const () as usize;
        let factory = seeded_build_factory(directory, root, norm_scan, norm_bytes, names);
        Ok((manifest_bytes, initial_collection_bytes, initial_visits,
            move |original: &crate::original_source::OriginalSourcePlan,
                  records: program::source_entry::ingress::SourceRecords<'_>| {
                let state = factory(original, records)?;
                let facts = retirement_payload_facts(&state);
                assert_eq!(facts.counter, original.budget() as *const _ as usize);
                assert_eq!(facts.directory, directory_id);
                assert!(!state.shapes.is_empty());
                assert_eq!((facts.snapshots, facts.capacity), (0, state.shapes.len()));
                assert!(!facts.writer && !facts.raw_writer && !facts.scan && !facts.gamma && !facts.norms);
                #[cfg(unix)]
                assert!(state.byte_raw_writer.is_none());
                Ok(state)
            }))
    }
}

// Same wire Manifest fields/order; only program is the FINAL actual digest.
struct Wire<'a> {
    manifest: &'a Manifest,
    program: [u8; 32],
}

#[cfg(test)]
#[path = "compact_publisher_wire_quote.rs"]
mod wire_quote;

impl Serialize for Wire<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let m = self.manifest;
        let mut map = s.serialize_struct("Manifest", 11 + usize::from(!m.norms.is_empty()))?;
        map.serialize_field("schema", &m.schema)?;
        map.serialize_field("weights", &m.weights)?;
        map.serialize_field("execution", &m.execution)?;
        map.serialize_field("config", &m.config)?;
        map.serialize_field("rows", &m.rows)?;
        map.serialize_field("outputs", &m.outputs)?;
        map.serialize_field("source", &m.source)?;
        map.serialize_field("composition", &m.composition)?;
        map.serialize_field("session", &m.session)?;
        map.serialize_field("tensors", &m.tensors)?;
        if !m.norms.is_empty() {
            map.serialize_field("norms", &m.norms)?;
        }
        map.serialize_field("program", &self.program)?;
        map.end()
    }
}

#[cfg(test)]
#[path = "compact_publisher_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "compact_publisher_dense_constructor_operand_tests.rs"]
mod dense_constructor_operand_tests;

#[cfg(test)]
#[path = "compact_publisher_chunk_tests.rs"]
mod chunk_tests;

#[cfg(test)]
#[path = "compact_publisher_seal_census_tests.rs"]
mod seal_census_tests;

#[cfg(test)]
#[path = "compact_publisher_retained_norm_ceiling_tests.rs"]
mod retained_norm_ceiling_tests;

#[cfg(test)]
#[path = "compact_publisher_gamma_backing_tests.rs"]
mod gamma_backing_tests;

#[cfg(test)]
#[path = "compact_publisher_gamma_flat_tests.rs"]
mod gamma_flat_tests;

#[cfg(test)]
#[path = "compact_publisher_typed_append_tests.rs"]
mod typed_append_tests;

#[cfg(test)]
#[path = "compact_publisher_exact_retirement_tests.rs"]
mod exact_retirement_tests;

#[cfg(test)]
mod payload_callback_tests {
    use super::*;

    #[test]
    fn payload_step_actual_callbacks_fnonce_abi() {
        fn check<G, A, R>(gamma: G, allocation: A, raw: R)
        where
            G: for<'a> FnOnce(&'a mut Zeroizing<Vec<i64>>) -> &'a mut [i64] + Copy,
            A: FnOnce(String) -> Error + Copy,
            R: FnOnce(pllm_core::public_file::PublicWriteError) -> Error + Copy,
        {
            assert_eq!((size_of::<G>(), size_of::<A>(), size_of::<R>()), (0, 0, 0));
            assert_eq!((std::mem::align_of::<G>(), std::mem::align_of::<A>(),
                std::mem::align_of::<R>()), (1, 1, 1));
            assert!(!std::mem::needs_drop::<G>());
            assert!(!std::mem::needs_drop::<A>());
            assert!(!std::mem::needs_drop::<R>());
            assert_eq!((std::mem::size_of_val(&gamma), std::mem::size_of_val(&allocation),
                std::mem::size_of_val(&raw)), (0, 0, 0));
        }
        let (gamma, allocation, raw) = payload_step_callbacks();
        check(gamma, allocation, raw);
    }

    #[test]
    fn payload_step_actual_gamma_short_borrows_preserve_backing() {
        let (gamma, _, _) = payload_step_callbacks();
        for values in [vec![3, 5, 8], Vec::new(), vec![13]] {
            // Each owner dies in this scope; the Copy callback can outlive it.
            let mut owner = Zeroizing::new(values);
            let pointer = owner.as_ptr();
            let length = owner.len();
            let capacity = owner.capacity();
            {
                let slice = gamma(&mut owner);
                assert_eq!(slice.as_ptr(), pointer);
                assert_eq!(slice.len(), length);
                if let Some(first) = slice.first_mut() { *first = 21; }
            }
            assert_eq!(owner.as_ptr(), pointer);
            assert_eq!(owner.capacity(), capacity);
            if length != 0 { assert_eq!(owner[0], 21); }
        }
    }

    #[test]
    fn payload_step_actual_error_callbacks_ignore_without_formatting() {
        use pllm_core::public_file::PublicWriteError;
        let (_, allocation_callback, raw) = payload_step_callbacks();
        for error in [PublicWriteError::Closed, PublicWriteError::Bounds, PublicWriteError::Io] {
            assert_eq!(raw(error), Error::Bounds);
        }
        let mut message = String::with_capacity(128);
        message.push_str("retired compact source scan");
        assert_eq!(allocation_callback(message), Error::Bounds);
        // Separate generic-item control: Display must never run. The actual
        // String-instantiated item above consumes its backing exactly once.
        struct NoFormat;
        impl std::fmt::Display for NoFormat {
            fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                panic!("allocation must not format its ignored input")
            }
        }
        assert_eq!(allocation(NoFormat), Error::Bounds);
    }
}

#[path = "compact_publisher_seal_headers.rs"]
#[allow(dead_code)] // Inactive: no production seal routing or admission.
mod seal_headers;
