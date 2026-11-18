//! Source-certified public Q18 snapshots. Checkpoint bytes arrive in bounded
//! frames; neither publication nor execution retains a resident weight matrix.
use super::source_registry::{
    add_bytes, array_bytes, binding_workspace_bytes, tree_entry_bytes, SourceConstructionQuote,
    SourceRegistry,
};
use super::*;
use pllm_core::public_file::{PublicFile, PublicFileWriter, SnapshotDirectory};
use pllm_core::streamed_matrix::{self, MatrixGeometry, MatrixLayout, SelectionGeometry};
use std::collections::BTreeMap;
use std::mem::size_of;

#[cfg(test)]
#[path = "source_registry_tests.rs"]
mod registry_tests;

#[cfg(test)]
#[path = "source_construction_tests.rs"]
mod construction_tests;

// One lexical arithmetic leaf. The ordinary specialization expands to the
// historical checked expression, including its original diagnostic and `?`.
macro_rules! row_add {
    (checked, $left:expr, $right:expr, $error:literal) => {
        $left.checked_add($right).ok_or($error)?
    };
    (proven, $proof:expr, $left:expr, $right:expr, $error:literal) => {
        if $proof.is_some() { $left + $right }
        else { $left.checked_add($right).ok_or($error)? }
    };
}

#[cfg(test)]
#[path = "public_source_row_witness_tests.rs"]
mod row_witness_tests;

#[cfg(test)]
#[path = "public_source_segment_join_tests.rs"]
mod segment_join_tests;

#[cfg(test)]
thread_local! {
    static CHECKED_IMPORT_FACTORIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static KEY_TERMINALS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    static KEY_FILE_PUBLICATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static KEY_COPY_REFUSAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static KEY_APPEND_UNWIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static KEY_PREPARATION_REFUSAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static KEY_RETIRE_DIRECTORY: std::cell::RefCell<Option<std::sync::Weak<dyn SnapshotDirectory>>> = const { std::cell::RefCell::new(None) };
    static KEY_RETIRE_LIVE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static KEY_PREPARATION_HOLDS: std::cell::Cell<Option<[TestPreparationHold; 2]>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(super) struct TestPreparationHold {
    pub guard_address: usize,
    pub budget_address: usize,
    pub payload: usize,
    pub charged: usize,
    pub used: usize,
    pub same_budget: bool,
    pub terminals: (usize, usize),
    pub sequence: usize,
}
#[cfg(test)]
impl TestPreparationHold {
    fn borrow_charge(charge: &pllm_garble::shared_allocation::OwnedExternalCharge, sequence: usize) -> Self {
        Self {
            guard_address: charge as *const _ as usize,
            budget_address: charge.budget() as *const _ as usize,
            payload: charge.payload_bytes(), charged: charge.charged_bytes(),
            used: charge.budget().used_bytes(), same_budget: charge.is_for(charge.budget()),
            terminals: KEY_TERMINALS.with(|n| n.get()), sequence,
        }
    }
}

pub struct PublicSource {
    files: BTreeMap<String, PublicFile>,
    // Keep the location after every file, including the zero-file case. File
    // backings/readers independently retain this same location when aliased.
    directory: Option<Arc<dyn SnapshotDirectory>>,
    binding: [u8; 32],
}

struct Pending {
    tensors: Vec<(String, SourceTensor)>,
    cursor: usize,
    offset: usize,
    writer: Option<PublicFileWriter>,
    hash: Sha256,
    files: BTreeMap<String, PublicFile>,
    row_sum: u64,
    row_l1: u64,
    row_square_sum: u128,
    row_squared_norm: u128,
    row_l1_squared_sum: u128,
    binding: [u8; 32],
    norm_scan: Option<source_norms::BlockScan>,
    directory: Option<Arc<dyn SnapshotDirectory>>, // after all dependent files
    norm_state: NormImportState, // norms retire before their scalar sponsor
    // Last: candidate ENTRY cover survives every importer payload/refusal.
    norm_entry: Option<pllm_garble::shared_allocation::OwnedExternalCharge>,
}

// Completion cannot detach from the measured destination or be cloned into a
// different importer. This certifies norm containment ONLY, not finalization.
pub(super) struct ContainedNorms {
    norms: SourceNorms,
    completion: NormCloneComplete,
}
struct NormCloneComplete;
enum ImportNorms {
    Legacy(SourceNorms),
    Contained(ContainedNorms),
}
impl ImportNorms {
    fn map(&self) -> &SourceNorms {
        match self { Self::Legacy(norms) => norms, Self::Contained(owner) => &owner.norms }
    }
}

// Private, affine work authority. No byte reservation, source/root alias,
// callback or refund. Even T=0 retains independent terminal X and R rights.
// Authenticated T is the immutable registry's tensor count. A completed tensor
// advances the sole cursor, inline tensors included; every failed attempt takes
// the importer permanently. Thus attempted key capacities inject into original
// quoted key capacities (sum <= B <= M), rather than T copies of M. Retained
// tensors, checked norms and file metadata inject into that same admitted
// inventory; at most M logical retirement visits and its bounded byte traffic.
// Scan/writer/files/directory payloads precede sponsor; outer concrete directory
// survives R, so its backing is NOT in this retirement claim. Success moves file
// and directory owners out, leaving R only remaining importer metadata.
struct KeyCopySponsor {
    remaining: usize,
    terminal_entry_available: bool,
    terminal_retirement_available: bool,
}
impl KeyCopySponsor {
    fn enter(&mut self) -> Result<(), Error> {
        if self.remaining == 0 {
            if std::mem::replace(&mut self.terminal_entry_available, false) {
                // Only exhaustion uses X. Successful entries use their T*K
                // slice, leaving X available for a later exhausted entry.
                #[cfg(test)]
                KEY_TERMINALS.with(|n| { let (x, r) = n.get(); n.set((x + 1, r)); });
            }
            return Err(Error::Bounds);
        }
        self.remaining -= 1;
        Ok(())
    }
    fn retire(&mut self) {
        if std::mem::replace(&mut self.terminal_retirement_available, false) {
            self.remaining = 0;
            #[cfg(test)]
            KEY_TERMINALS.with(|n| { let (x, r) = n.get(); n.set((x, r + 1)); });
            #[cfg(test)]
            KEY_RETIRE_DIRECTORY.with(|directory| {
                KEY_RETIRE_LIVE.with(|live| live.set(directory.borrow().as_ref().map(|weak| weak.strong_count())));
            });
        }
    }
}
impl Drop for KeyCopySponsor {
    fn drop(&mut self) {
        if std::mem::replace(&mut self.terminal_entry_available, false) {
            #[cfg(test)]
            KEY_TERMINALS.with(|n| { let (x, r) = n.get(); n.set((x + 1, r)); });
        }
        self.retire();
    }
}
struct NormImportState {
    norms: ImportNorms,
    sponsor: Option<KeyCopySponsor>,
}

fn prepay_key_sponsor(
    original: &crate::original_source::OriginalSourcePlan,
    controller: &pllm_garble::shared_allocation::OwnedExternalCharge,
    key_calls: usize,
) -> Result<KeyCopySponsor, Error> {
    let work = pllm_models::source_work::source_key_grant_quote(
        pllm_models::source_work::SourceKeyGrantBounds {
            key_calls, key_slot_bytes: KEY_SLOT_LAYOUT.0,
            refusal_slot_bytes: KEY_REFUSAL_WORK_LAYOUT.0,
            import_ceiling_bytes: MAX_PROGRAM_BYTES,
        },
    ).and_then(|quote| quote.total_work()).map_err(|_| Error::Bounds)?;
    original.prepay_compiler_metadata(controller, work).map_err(|_| Error::Bounds)?;
    Ok(KeyCopySponsor { remaining: key_calls, terminal_entry_available: true,
        terminal_retirement_available: true })
}

fn prepare_completed_key(
    state: &mut NormImportState,
    writer: &mut Option<PublicFileWriter>,
    name: &String,
) -> Result<Option<(PublicFileWriter, String)>, String> {
    match &state.norms {
        ImportNorms::Legacy(_) => Ok(writer.take().map(|writer| (writer, name.clone()))),
        ImportNorms::Contained(_) => {
            // Missing authority never selects Legacy. Both newly introduced
            // refusals have zero diagnostic body; old errors remain untouched.
            state.sponsor.as_mut().ok_or_else(String::new)?
                .enter().map_err(|_| String::new())?;
            if writer.is_none() { return Ok(None); }
            let key = checked_copy_string(name).map_err(|_| String::new())?;
            Ok(writer.take().map(|writer| (writer, key)))
        }
    }
}

fn checked_copy_string(name: &String) -> Result<String, Error> {
    #[cfg(test)]
    if KEY_COPY_REFUSAL.with(|flag| flag.replace(false)) { return Err(Error::Allocation); }
    let key = copy_string(name)?;
    if key.capacity() > name.capacity() { return Err(Error::Allocation); }
    Ok(key)
}

fn compare_norm_envelopes(original: Result<usize, Error>, cloned: Result<usize, Error>, admitted: usize) -> Result<(), Error> {
    let original = original?;
    if original > admitted { return Err(Error::Allocation); }
    if cloned? > original { return Err(Error::Allocation); }
    Ok(())
}

// Opaque SourceFinalize norm-check boundary. Rejected local clone remains a
// private temporary, NOT a certified retained importer/native peak bound.
pub(super) fn checked_norm_clone(original_norms: &SourceNorms, authenticated_b: usize) -> Result<ContainedNorms, Error> {
    let original = source_norms::import_envelope(original_norms)?;
    if original.total_bytes > authenticated_b { return Err(Error::Allocation); }
    let norms = original_norms.clone();
    let cloned = source_norms::import_envelope(&norms);
    compare_norm_envelopes(Ok(original.total_bytes), cloned.map(|envelope| envelope.total_bytes), authenticated_b)?;
    Ok(ContainedNorms { norms, completion: NormCloneComplete })
}

struct NormCheckArgs<'a> { norms: &'a SourceNorms, admitted: usize }
struct NormEntry<'a> {
    original: &'a crate::original_source::OriginalSourcePlan,
    controller: &'a pllm_garble::shared_allocation::OwnedExternalCharge,
    admitted: usize,
    storage: pllm_garble::shared_allocation::OwnedExternalCharge,
}
struct ImportPreparation<'a> {
    tensors: Vec<(String, SourceTensor)>,
    norms: Option<ImportNorms>,
    directory: Option<Arc<dyn SnapshotDirectory>>,
    sponsor: Option<KeyCopySponsor>, // all payloads before sponsor, ENTRY last
    entry: Option<NormEntry<'a>>, // payloads before storage on every refusal
}
// Checked, aligned logical slots, NOT assumptions about compiler/native stack
// ABI. Const overflow is an authoring error, never wrapping runtime credit.
pub(super) const fn norm_slot<T>() -> (usize, usize) { (size_of::<T>(), std::mem::align_of::<T>()) }
const fn norm_repeat<T>(count: usize) -> (usize, usize) {
    (match size_of::<T>().checked_mul(count) {
        Some(n) => n, None => panic!("norm repeated slot overflow"),
    }, std::mem::align_of::<T>())
}
pub(super) const fn norm_frame<const N: usize>(slots: [(usize, usize); N]) -> (usize, usize) {
    let (mut size, mut alignment, mut index) = (0usize, 1usize, 0usize);
    while index < N {
        let (width, align) = slots[index];
        if align > alignment { alignment = align; }
        size = match size.checked_add(align - 1) {
            Some(n) => n & !(align - 1), None => panic!("norm frame alignment overflow"),
        };
        size = match size.checked_add(width) { Some(n) => n, None => panic!("norm frame overflow") };
        index += 1;
    }
    match size.checked_add(alignment - 1) {
        Some(n) => (n & !(alignment - 1), alignment), None => panic!("norm frame tail overflow"),
    }
}

// Parent's already-admitted import quote owns this storage prefix BEFORE the
// first ENTRY call/reservation. That byte guard is NOT source-work payment.
// Initial payer-call arguments and its admission boundary (including refusal
// and return) are explicitly OUTSIDE the new ENTRY scope, never self-funded.
// Successful first debit starts ENTRY; its full fixed inventory also covers
// subsequent uses of these argument/result/guard representations.
const NORM_ENTRY_PREFIX_LAYOUT: (usize, usize) = norm_frame([
    norm_slot::<&'static SourceRegistry<'static>>(),
    norm_slot::<&'static crate::original_source::OriginalSourcePlan>(),
    norm_slot::<&'static pllm_garble::shared_allocation::OwnedExternalCharge>(),
    norm_slot::<&'static pllm_garble::shared_allocation::OwnedExternalCharge>(),
    norm_slot::<&'static pllm_garble::shared_allocation::OwnedBudget>(),
    norm_slot::<Option<&'static Arc<super::program::source_entry::snapshot_directory::OwnedSnapshotDirectory>>>(),
    norm_slot::<usize>(), // admitted B argument
    norm_slot::<(&'static crate::original_source::OriginalSourcePlan,
        &'static pllm_garble::shared_allocation::OwnedExternalCharge, u64)>(), // initial debit arguments
    norm_slot::<&'static pllm_garble::shared_allocation::OwnedBudget>(), // reservation receiver
    norm_slot::<Result<(), crate::original_source::Error>>(),
    norm_slot::<crate::original_source::Error>(),
    norm_slot::<Result<(), Error>>(),
    norm_slot::<Result<pllm_garble::shared_allocation::OwnedExternalCharge, pllm_garble::shared_allocation::Error>>(),
    norm_slot::<Result<pllm_garble::shared_allocation::OwnedExternalCharge, Error>>(),
    norm_slot::<pllm_garble::shared_allocation::OwnedExternalCharge>(),
    norm_slot::<pllm_garble::shared_allocation::Error>(),
    norm_slot::<Error>(),
    norm_slot::<Result<PublicSourceImport, Error>>(),
    norm_slot::<usize>(), // entry admission used-byte read
    norm_slot::<usize>(), // storage plus guard metadata
    norm_slot::<Result<usize, Error>>(), // checked admission sum/refusal
    norm_slot::<bool>(),
]);

const NORM_ENTRY_PREFIX_BYTES: usize = NORM_ENTRY_PREFIX_LAYOUT.0;
const NORM_CHECK_SLOT_LAYOUT: (usize, usize) = norm_frame([
    norm_slot::<NormCheckArgs<'static>>(), // prepared local check arguments
    norm_slot::<NormCheckArgs<'static>>(), // helper's independent borrowed arguments
    norm_slot::<Result<ContainedNorms, Error>>(),
    norm_slot::<ContainedNorms>(),
    norm_slot::<SourceNorms>(), // clone header
    norm_slot::<SourceNorms>(), // move into completion owner
    norm_slot::<source_norms::ImportEnvelope>(),
    norm_slot::<source_norms::ImportEnvelope>(),
    norm_slot::<Result<source_norms::ImportEnvelope, Error>>(),
    norm_slot::<Result<(), Error>>(),
    norm_slot::<Result<usize, Error>>(), // original total / clone total result
    norm_slot::<Result<usize, Error>>(),
    norm_slot::<usize>(), // comparison's admitted argument
    norm_slot::<usize>(), // unwrapped original comparison total
    norm_slot::<usize>(), // unwrapped cloned comparison total
    norm_slot::<pllm_models::source_work::SourceNormCheckBounds>(),
    norm_slot::<pllm_models::source_work::SourceControlQuote>(),
    norm_slot::<Result<pllm_models::source_work::SourceControlQuote, pllm_models::source_work::SourceWorkError>>(),
    norm_slot::<Result<u64, pllm_models::source_work::SourceWorkError>>(),
    norm_slot::<pllm_models::source_work::SourceWorkError>(),
    norm_slot::<u64>(),
    norm_slot::<(&'static crate::original_source::OriginalSourcePlan,
        &'static pllm_garble::shared_allocation::OwnedExternalCharge, u64)>(), // check debit arguments
]);
const KEY_TERMINAL_LAYOUT: (usize, usize) = norm_frame([
    norm_repeat::<&'static mut KeyCopySponsor>(2), norm_repeat::<bool>(3),
    norm_repeat::<usize>(2), norm_repeat::<()>(2),
]);
const KEY_SLOT_LAYOUT: (usize, usize) = norm_frame([
    norm_repeat::<&'static mut NormImportState>(2),
    norm_repeat::<&'static mut Option<PublicFileWriter>>(2), norm_repeat::<&'static String>(2),
    norm_repeat::<Result<Option<(PublicFileWriter, String)>, String>>(3),
    norm_repeat::<Option<(PublicFileWriter, String)>>(2),
    norm_repeat::<(PublicFileWriter, String)>(2), norm_repeat::<Option<PublicFileWriter>>(2),
    norm_repeat::<PublicFileWriter>(2), norm_repeat::<Result<String, Error>>(2),
    norm_repeat::<Error>(2), norm_repeat::<String>(3), norm_repeat::<usize>(2),
    norm_repeat::<bool>(2), norm_slot::<Result<(), Error>>(),
]);
const KEY_REFUSAL_INTERNAL_LAYOUT: (usize, usize) = norm_frame([
    norm_repeat::<&'static mut NormImportState>(2),
    norm_repeat::<&'static mut Option<PublicFileWriter>>(2), norm_repeat::<&'static String>(2),
    norm_repeat::<usize>(2), norm_repeat::<bool>(2), norm_slot::<Result<(), Error>>(),
    norm_repeat::<Result<Option<(PublicFileWriter, String)>, String>>(3),
    norm_repeat::<Option<(PublicFileWriter, String)>>(2), norm_repeat::<String>(2),
    KEY_TERMINAL_LAYOUT,
]);
const KEY_REFUSAL_WORK_LAYOUT: (usize, usize) = norm_frame([
    KEY_REFUSAL_INTERNAL_LAYOUT,
    super::program::source_entry::KEY_OUTER_LAYOUT,
]);
// Move/result replicas are exposed logical slots, not additional retained
// sponsors or backing owners. Pending retains exactly one scalar sponsor.
const KEY_PRODUCER_LAYOUT: (usize, usize) = norm_frame([
    norm_repeat::<&'static crate::original_source::OriginalSourcePlan>(2),
    norm_repeat::<&'static pllm_garble::shared_allocation::OwnedExternalCharge>(2),
    norm_repeat::<usize>(2), norm_repeat::<&'static SourceRegistry<'static>>(2),
    norm_repeat::<usize>(2),
    norm_repeat::<pllm_models::source_work::SourceKeyGrantBounds>(3),
    // Two arithmetic frames: t, sk, sr, m, helpers, visits, twice_sk,
    // key_traffic, directory_independent_traffic, refusal_traffic,
    // potential_partial, potential, total_partial, total. No Dir backing.
    norm_repeat::<u64>(14), norm_repeat::<u64>(14),
    norm_repeat::<Result<u64, std::num::TryFromIntError>>(4), norm_repeat::<Option<u64>>(4),
    norm_repeat::<Result<u64, pllm_models::source_work::SourceWorkError>>(3),
    norm_repeat::<pllm_models::source_work::SourceControlQuote>(3),
    norm_repeat::<Result<pllm_models::source_work::SourceControlQuote, pllm_models::source_work::SourceWorkError>>(3),
    norm_repeat::<pllm_models::source_work::SourceWorkError>(2), norm_repeat::<std::num::TryFromIntError>(2),
    norm_repeat::<(&'static crate::original_source::OriginalSourcePlan,
        &'static pllm_garble::shared_allocation::OwnedExternalCharge, u64)>(2),
    norm_repeat::<Result<(), crate::original_source::Error>>(2),
    norm_repeat::<crate::original_source::Error>(2), norm_repeat::<Result<KeyCopySponsor, Error>>(3),
    norm_repeat::<KeyCopySponsor>(3), norm_repeat::<Option<KeyCopySponsor>>(2),
    norm_repeat::<Error>(2), norm_repeat::<bool>(2), KEY_TERMINAL_LAYOUT,
]);
const NORM_CONSTRUCTION_LAYOUT: (usize, usize) = norm_frame([
    NORM_ENTRY_PREFIX_LAYOUT,
    NORM_CHECK_SLOT_LAYOUT,
    norm_slot::<ImportPreparation<'static>>(),
    norm_slot::<Option<NormEntry<'static>>>(), // moved body argument
    norm_slot::<NormEntry<'static>>(), // ENTRY context before stage move
    norm_slot::<Option<pllm_garble::shared_allocation::OwnedExternalCharge>>(), // guard into Pending
    norm_slot::<Pending>(),
    norm_slot::<PublicSourceImport>(),
    norm_slot::<Result<PublicSourceImport, Error>>(),
    norm_slot::<ImportNorms>(), // completed helper -> Pending move
    norm_slot::<NormImportState>(), // completed norms/sponsor -> Pending move
    norm_slot::<Option<Arc<dyn SnapshotDirectory>>>(), // location argument
    norm_slot::<Arc<dyn SnapshotDirectory>>(), // unsizing/clone overlap
    norm_slot::<Vec<(String, SourceTensor)>>(), // tensor destination move
    norm_slot::<(String, SourceTensor)>(),
    norm_slot::<Result<(), std::collections::TryReserveError>>(),
    norm_slot::<Result<String, Error>>(),
    norm_slot::<Result<Vec<usize>, Error>>(),
    norm_slot::<Result<Vec<i64>, Error>>(),
    norm_slot::<Option<Result<Vec<i64>, Error>>>(),
    norm_slot::<Result<Option<Vec<i64>>, Error>>(),
    norm_slot::<Result<(), crate::original_source::Error>>(),
    norm_slot::<Result<(), pllm_garble::shared_allocation::Error>>(),
    norm_slot::<usize>(), // admission phase sum
    norm_slot::<usize>(), // guard metadata addition
    norm_slot::<usize>(), // used-byte read
    norm_slot::<bool>(), // binding/containment refusal branch
]);
// Child storage owns INNER only. Parent imports reservation owns O and survives
// a failed append's child destruction. Work deliberately uses combined Sref.
const NORM_ENTRY_STORAGE_LAYOUT: (usize, usize) = norm_frame([
    NORM_CONSTRUCTION_LAYOUT, KEY_PRODUCER_LAYOUT, KEY_SLOT_LAYOUT, KEY_REFUSAL_INTERNAL_LAYOUT,
]);
const NORM_ENTRY_STORAGE_BYTES: usize = NORM_ENTRY_STORAGE_LAYOUT.0;
// S includes the complete exposed ENTRY/check/move slot inventory, not just
// the smallest norm helper subframe. These are logical slots, not stack/RSS.
const NORM_CHECK_SLOT_BYTES: usize = NORM_ENTRY_STORAGE_BYTES;
const NORM_ENTRY_EXPOSED_SLOT_BYTES: usize = NORM_ENTRY_STORAGE_BYTES;
const fn norm_entry_work(slot_bytes: usize) -> u64 {
    let currency_bytes = slot_bytes as u64;
    if currency_bytes as usize != slot_bytes { panic!("norm ENTRY currency conversion overflow"); }
    let potential = match currency_bytes.checked_mul(2) {
        Some(n) => n, None => panic!("norm ENTRY potential overflow"),
    };
    match potential.checked_add(1) {
        Some(n) => n, None => panic!("norm ENTRY work overflow"),
    }
}
// Conservative full aligned inventory: pre-check-debit success/error, storage
// admission, binding/preparation, quote/arguments, moves/results and retirement.
// Conversion and arithmetic fail at compile time; no runtime self-quotation.
pub(super) const NORM_ENTRY_WORK: u64 = norm_entry_work(NORM_ENTRY_EXPOSED_SLOT_BYTES);

/// Any invalid append consumes the incomplete source and closes its files.
/// Public affine coefficients are checked against the checkpoint too.
pub struct PublicSourceImport(Option<Pending>);

impl PublicSourceImport {
    /// Allocation-free quote of exposed checked-import owner overlap, not a
    /// peak certificate for a rejected private clone. Source/norm maps remain
    /// borrowed baseline, separately inventoried
    /// by their ACTUAL capacities, not file lengths. Rust Clone alone does NOT
    /// certify destination capacity containment. Only the private candidate's
    /// paid clone check proves destination <= original <= admitted import bound;
    /// Legacy retains its historical behavior without claiming that proof.
    /// Legacy quote formulas are retained, not frozen numeric totals: changed
    /// shared private header sizes can change totals and boundary admissions.
    /// Keep the original envelope in full; no sharing/retired-record refunds.
    /// Private candidate separately pays checked key completion and remaining
    /// importer retirement; old append prefix/finalizer controls stay unqualified.
    ///
    /// Includes retained file handles/tree keys, maximum scan/output overlap,
    /// 32 KiB encoded frame, binding SHA states and returned importer/source slots.
    /// Incoming frame backing, existing plans/authenticated files and Manifest
    /// inline/config/schema belong in retained_baseline_bytes. Kernel file cache,
    /// tempfile/OS internals and allocator bookkeeping are not native payload.
    // Retained for staged request admission; not used by expanded dispatch yet.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn construction_quote(
        registry: &SourceRegistry<'_>,
        retained_baseline_bytes: usize,
    ) -> Result<SourceConstructionQuote, Error> {
        let sources = registry.source_records();
        let norms = registry.source_norms();
        let envelope = source_norms::import_envelope(norms)?;
        let mut owned = array_bytes::<(String, SourceTensor)>(sources.len())?;
        for (key, tensor) in sources {
            owned = add_bytes(owned, key.capacity())?;
            owned = add_bytes(owned, array_bytes::<usize>(tensor.shape.capacity())?)?;
            if let Some(values) = &tensor.public_q18 {
                owned = add_bytes(owned, array_bytes::<i64>(values.capacity())?)?;
            } else {
                let lanes = tensor
                    .shape
                    .iter()
                    .try_fold(1usize, |n, d| n.checked_mul(*d).ok_or(Error::Bounds))?;
                let file_bytes = u64::try_from(lanes)
                    .map_err(|_| Error::Bounds)?
                    .checked_mul(8)
                    .ok_or(Error::Bounds)?;
                if file_bytes == 0 || file_bytes > pllm_core::public_file::MAX_BYTES {
                    return Err(Error::Bounds);
                }
                // Disk bytes are authenticated/reserved by PublicFileWriter,
                // never charged as a resident source tensor here.
                owned = add_bytes(owned, tree_entry_bytes::<(String, PublicFile)>()?)?;
                owned = add_bytes(owned, key.capacity())?;
                owned = add_bytes(owned, public_file_arc_bytes()?)?;
            }
        }
        owned = add_bytes(owned, envelope.total_bytes)?;
        owned = add_bytes(owned, binding_workspace_bytes()?)?;
        owned = add_bytes(
            owned,
            pllm_core::public_file::writer_creation_bytes().map_err(|_| Error::Bounds)?,
        )?;
        for bytes in [
            2 * 16384, // existing maximum encoded frame, NOT source length
            size_of::<Pending>(),
            size_of::<Self>(),
            size_of::<Result<Self, Error>>(),
            size_of::<PublicSource>(),
            size_of::<Result<PublicSource, String>>(),
            size_of::<Result<PublicFile, String>>(),
            size_of::<Result<PublicFileWriter, String>>(),
            size_of::<Result<source_norms::BlockScan, Error>>(),
            size_of::<Result<source_norms::BlockNorms, Error>>(),
            size_of::<SourceConstructionQuote>(),
            size_of::<Result<SourceConstructionQuote, Error>>(),
            size_of::<source_norms::ImportEnvelope>(),
            // One cloned record/key may coexist with its destination slot.
            size_of::<(String, SourceTensor)>(),
            4 * size_of::<Arc<dyn SnapshotDirectory>>(),
        ] {
            owned = add_bytes(owned, bytes)?;
        }
        SourceConstructionQuote::new(sources, norms, retained_baseline_bytes, owned)
    }

    // Same existing allocation-free native precursor, exactly one census. Only
    // candidate admission adds initial-call/reservation-return prefix and O;
    // no second norm walk or DTO/import work credit is invented here.
    pub(super) fn construction_quote_candidate(
        registry: &SourceRegistry<'_>, retained_baseline_bytes: usize,
    ) -> Result<SourceConstructionQuote, Error> {
        let mut quote = Self::construction_quote(registry, retained_baseline_bytes)?;
        let prefix = add_bytes(NORM_ENTRY_PREFIX_BYTES, super::program::source_entry::KEY_OUTER_LAYOUT.0)?;
        quote.new_owned_peak_bytes = add_bytes(quote.new_owned_peak_bytes, prefix)?;
        quote.peak_bytes = add_bytes(quote.peak_bytes, prefix)?;
        Ok(quote)
    }

    /// Compiler-private opt-in: validate/quote BEFORE copying any owned metadata.
    /// Parent first obtains SourceRegistry from compiler-minted descriptors under
    /// its separately preadmitted validation/Manifest-construction allowance.
    /// This entry reuses that authority instead of rerunning allocating semantic
    /// lowering/shape maps. It does not validate a manifest execution digest.
    /// Legacy `new(&Manifest)` and its default routing remain unchanged.
    #[cfg(test)] // Anonymous-location convenience for existing compiler tests.
    pub(super) fn new_checked(
        registry: &SourceRegistry<'_>,
        retained_baseline_bytes: usize,
        cap: usize,
    ) -> Result<Self, Error> {
        Self::new_checked_location(registry, retained_baseline_bytes, cap, None)
    }
    pub(super) fn new_checked_location(
        registry: &SourceRegistry<'_>,
        retained_baseline_bytes: usize,
        cap: usize,
        directory: Option<Arc<dyn SnapshotDirectory>>,
    ) -> Result<Self, Error> {
        Self::construction_quote(registry, retained_baseline_bytes)?.admit(cap)?;
        Self::copy_checked_location(registry, directory, None, None)
    }

    // Named private norm ENTRY helper: fixed helper unit PLUS 2*all exposed
    // aligned slots pays reservation/admission, preparation, model quotation,
    // scalar/debit/refusal controls and fixed-slot retirement on every exit.
    // Its first genuine ledger call defines the new scope; evaluation of that
    // call's arguments and the earlier native import precursor are outside it.
    // No runtime slot array, quote, check arguments or clone precede that call.
    pub(super) fn new_checked_location_candidate(
        registry: &SourceRegistry<'_>,
        original: &crate::original_source::OriginalSourcePlan,
        controller: &pllm_garble::shared_allocation::OwnedExternalCharge,
        imports: &pllm_garble::shared_allocation::OwnedExternalCharge,
        root: &pllm_garble::shared_allocation::OwnedBudget,
        directory: Option<&Arc<super::program::source_entry::snapshot_directory::OwnedSnapshotDirectory>>,
        admitted: usize,
    ) -> Result<Self, Error> {
        original.prepay_compiler_metadata(controller, NORM_ENTRY_WORK).map_err(|_| Error::Bounds)?;
        // Native reservation call/return/move prefix is already covered by the
        // admitted parent import guard, including reservation refusal itself.
        if add_bytes(root.budget().used_bytes(), add_bytes(NORM_ENTRY_STORAGE_BYTES,
            size_of::<pllm_garble::shared_allocation::OwnedExternalCharge>())?)? > MAX_PROGRAM_BYTES {
            return Err(Error::Bounds);
        }
        let storage = root.charge_external(NORM_ENTRY_STORAGE_BYTES).map_err(|_| Error::Bounds)?;
        let entry = NormEntry { original, controller, admitted, storage };
        if !std::ptr::eq(original.budget(), root.budget()) || !controller.is_for(root.budget())
            || !imports.is_for(root.budget()) || imports.payload_bytes() != admitted {
            return Err(Error::Binding);
        }
        if let Some(directory) = directory { directory.check_budget(root.budget())?; }
        let sponsor = prepay_key_sponsor(original, controller, registry.source_records().len())?;
        // No second unpaid norm census/quote: B is exactly the earlier admitted
        // construction quote, retained inseparably in its genuine byte guard.
        Self::copy_checked_location(registry, directory.map(|owner| {
            Arc::clone(owner) as Arc<dyn SnapshotDirectory>
        }), Some(entry), Some(sponsor))
    }

    fn copy_checked_location(
        registry: &SourceRegistry<'_>, directory: Option<Arc<dyn SnapshotDirectory>>,
        entry: Option<NormEntry<'_>>,
        sponsor: Option<KeyCopySponsor>,
    ) -> Result<Self, Error> {
        #[cfg(test)]
        CHECKED_IMPORT_FACTORIES.with(|n| n.set(n.get() + 1));
        let mut stage = ImportPreparation { tensors: Vec::new(), norms: None, directory, sponsor, entry };
        #[cfg(test)]
        if KEY_PREPARATION_REFUSAL.with(|flag| flag.replace(false)) {
            // Injected branch only: observe the actual child ENTRY reservation,
            // destroy sponsor, then reborrow that SAME resident reservation.
            let before = TestPreparationHold::borrow_charge(&stage.entry.as_ref().unwrap().storage, 1);
            drop(stage.sponsor.take());
            let after = TestPreparationHold::borrow_charge(&stage.entry.as_ref().unwrap().storage, 2);
            KEY_PREPARATION_HOLDS.with(|record| record.set(Some([before, after])));
            return Err(Error::Allocation);
        }
        stage.tensors
            .try_reserve_exact(registry.source_records().len())
            .map_err(|_| Error::Allocation)?;
        if stage.tensors.capacity() != registry.source_records().len() {
            return Err(Error::Allocation);
        }
        for (key, tensor) in registry.source_records() {
            stage.tensors.push((
                copy_string(key)?,
                SourceTensor {
                    shape: copy_slice(&tensor.shape)?,
                    lower: tensor.lower,
                    upper: tensor.upper,
                    digest: tensor.digest,
                    public_q18: tensor.public_q18.as_deref().map(copy_slice).transpose()?,
                    row_l1: tensor.row_l1,
                    row_squared_norm: tensor.row_squared_norm,
                    row_l1_squared_sum: tensor.row_l1_squared_sum,
                },
            ));
        }
        // Preserve earlier tensor-copy errors and their priority. The new norm
        // operation begins only after those copies have succeeded.
        stage.norms = Some(match stage.entry.as_ref() {
            None => ImportNorms::Legacy(registry.source_norms().clone()),
            Some(entry) => {
                let args = NormCheckArgs { norms: registry.source_norms(), admitted: entry.admitted };
                // Later 2*S is intentional conservative overlap with ENTRY's
                // fixed inventory. This is a separate fresh debit, not shared
                // or reused credit for work already paid at ENTRY. It adds the
                // norm operation/B term; variable importer retirement is not
                // thereby qualified.
                let work = pllm_models::source_work::source_norm_check_quote(
                    pllm_models::source_work::SourceNormCheckBounds {
                        logical_slot_bytes: NORM_CHECK_SLOT_BYTES,
                        admitted_import_bytes: args.admitted,
                    },
                ).and_then(|quote| quote.total_work()).map_err(|_| Error::Bounds)?;
                entry.original.prepay_compiler_metadata(entry.controller, work).map_err(|_| Error::Bounds)?;
                ImportNorms::Contained(checked_norm_clone(args.norms, args.admitted)?)
            }
        });
        let norms = stage.norms.take().ok_or(Error::Retired)?;
        Ok(Self(Some(Pending {
            tensors: stage.tensors,
            cursor: 0,
            offset: 0,
            writer: None,
            hash: Sha256::new(),
            files: BTreeMap::new(),
            row_sum: 0,
            row_l1: 0,
            row_square_sum: 0,
            row_squared_norm: 0,
            row_l1_squared_sum: 0,
            binding: registry.binding(),
            norm_scan: None,
            directory: stage.directory,
            norm_state: NormImportState { norms, sponsor: stage.sponsor },
            norm_entry: stage.entry.map(|entry| entry.storage),
        })))
    }

    pub(super) fn require_contained_norms(&self, budget: &pllm_garble::shared_allocation::Budget) -> Result<(), Error> {
        let pending = self.0.as_ref().ok_or(Error::Retired)?;
        match (&pending.norm_state.norms, &pending.norm_state.sponsor, &pending.norm_entry) {
            (ImportNorms::Contained(owner), Some(_), Some(guard))
                if guard.is_for(budget) && guard.payload_bytes() == NORM_ENTRY_STORAGE_BYTES => {
                let _completion = &owner.completion;
                Ok(())
            }
            _ => Err(Error::Binding),
        }
    }

    // Caller keeps concrete outer directory and original imports reservation
    // resident throughout this operation. Legacy/empty importers are untouched.
    pub(super) fn retire_candidate_in_place(&mut self) {
        if self.0.as_ref().is_some_and(|pending| {
            matches!(pending.norm_state.norms, ImportNorms::Contained(_))
                && pending.norm_state.sponsor.is_some()
        }) {
            drop(self.0.take());
        }
    }

    #[cfg(test)]
    pub(super) fn key_sponsor_remaining_for_tests(&self) -> Option<usize> {
        self.0.as_ref()?.norm_state.sponsor.as_ref().map(|s| s.remaining)
    }

    #[cfg(test)]
    pub(super) fn entry_charge_for_tests(&self) -> Option<&pllm_garble::shared_allocation::OwnedExternalCharge> {
        self.0.as_ref()?.norm_entry.as_ref()
    }

    #[cfg(test)]
    pub(super) fn norm_entry_storage_bytes_for_tests() -> usize { NORM_ENTRY_STORAGE_BYTES }

    #[cfg(test)]
    pub(super) fn is_empty_for_tests(&self) -> bool { self.0.is_none() }

    #[cfg(test)]
    pub(super) fn key_terminal_entry_available_for_tests(&self) -> Option<bool> {
        Some(self.0.as_ref()?.norm_state.sponsor.as_ref()?.terminal_entry_available)
    }

    #[cfg(test)]
    pub(super) fn completed_file_count_for_tests(&self) -> Option<usize> { Some(self.0.as_ref()?.files.len()) }

    #[cfg(test)]
    pub(super) fn exhaust_key_sponsor_for_tests(&mut self) {
        self.0.as_mut().unwrap().norm_state.sponsor.as_mut().unwrap().remaining = 0;
    }

    #[cfg(test)]
    pub(super) fn reset_key_terminals_for_tests() {
        KEY_TERMINALS.with(|n| n.set((0, 0)));
        KEY_FILE_PUBLICATIONS.with(|n| n.set(0));
        KEY_RETIRE_LIVE.with(|n| n.set(None));
        KEY_RETIRE_DIRECTORY.with(|n| *n.borrow_mut() = None);
        KEY_PREPARATION_HOLDS.with(|n| n.set(None));
    }

    #[cfg(test)]
    pub(super) fn key_terminals_for_tests() -> (usize, usize) { KEY_TERMINALS.with(|n| n.get()) }

    #[cfg(test)]
    pub(super) fn key_file_publications_for_tests() -> usize { KEY_FILE_PUBLICATIONS.with(|n| n.get()) }

    #[cfg(test)]
    pub(super) fn preparation_holds_for_tests() -> Option<[TestPreparationHold; 2]> {
        KEY_PREPARATION_HOLDS.with(|n| n.get())
    }

    #[cfg(test)]
    pub(super) fn unwind_next_append_for_tests() { KEY_APPEND_UNWIND.with(|flag| flag.set(true)); }

    #[cfg(test)]
    pub(super) fn refuse_next_key_copy_for_tests() { KEY_COPY_REFUSAL.with(|flag| flag.set(true)); }

    #[cfg(test)]
    pub(super) fn refuse_next_preparation_for_tests() { KEY_PREPARATION_REFUSAL.with(|flag| flag.set(true)); }

    #[cfg(test)]
    pub(super) fn replace_incomplete_writer_for_tests(&mut self) {
        let pending = self.0.as_mut().unwrap();
        assert!(pending.offset > 0);
        let tensor = &pending.tensors[pending.cursor].1;
        let bytes = tensor.shape.iter().product::<usize>() as u64 * 8;
        // Test arrangement: replacement lacks already-written prefix, so normal
        // writer.finish fails AFTER the key helper, not during digest/norm check.
        drop(pending.writer.take().unwrap());
        pending.writer = Some(match &pending.directory {
            Some(directory) => PublicFileWriter::new_in(bytes, tensor.digest, Arc::clone(directory)).unwrap(),
            None => PublicFileWriter::new(bytes, tensor.digest).unwrap(),
        });
    }

    #[cfg(test)]
    pub(super) fn observe_key_retirement_directory_for_tests(
        directory: &Arc<super::program::source_entry::snapshot_directory::OwnedSnapshotDirectory>,
    ) {
        let weak = Arc::downgrade(directory);
        let weak: std::sync::Weak<dyn SnapshotDirectory> = weak;
        KEY_RETIRE_DIRECTORY.with(|slot| *slot.borrow_mut() = Some(weak));
    }

    #[cfg(test)]
    pub(super) fn key_retirement_directory_live_for_tests() -> Option<usize> {
        KEY_RETIRE_LIVE.with(|n| n.get())
    }

    #[cfg(test)]
    pub(super) fn key_grant_work_for_tests(key_calls: usize) -> Result<u64, Error> {
        pllm_models::source_work::source_key_grant_quote(pllm_models::source_work::SourceKeyGrantBounds {
            key_calls, key_slot_bytes: KEY_SLOT_LAYOUT.0,
            refusal_slot_bytes: KEY_REFUSAL_WORK_LAYOUT.0, import_ceiling_bytes: MAX_PROGRAM_BYTES,
        }).and_then(|quote| quote.total_work()).map_err(|_| Error::Bounds)
    }

    #[cfg(test)]
    pub(super) fn prepay_key_sponsor_for_tests(
        original: &crate::original_source::OriginalSourcePlan,
        controller: &pllm_garble::shared_allocation::OwnedExternalCharge,
        key_calls: usize,
    ) -> Result<(), Error> {
        prepay_key_sponsor(original, controller, key_calls).map(drop)
    }

    pub fn new(manifest: &Manifest) -> Result<Self, String> {
        if manifest.weights != WeightMode::Public {
            return Err("public source requires the public-weight contract".into());
        }
        let shapes = Program::source_shapes_with_policy(
            &manifest.config,
            manifest.rows,
            manifest.outputs,
            manifest.weights,
            manifest.execution,
        )?;
        if shapes.len() != manifest.tensors.len()
            || manifest.tensors.values().any(|t| {
                (t.row_l1.is_some()
                    || t.row_squared_norm.is_some()
                    || t.row_l1_squared_sum.is_some())
                    && t.shape.len() != 2
            })
            || shapes
                .iter()
                .any(|(key, shape)| manifest.tensors.get(key).is_none_or(|t| &t.shape != shape))
        {
            return Err("public source shape commitments differ".into());
        }
        if !manifest.norms.is_empty() && manifest.execution.range_policy != RangePolicy::Checked {
            return Err("public source norms require checked execution".into());
        }
        let plan = program::lower_with_weights(
            &manifest.config,
            manifest.rows,
            manifest.outputs,
            manifest.weights,
        )?;
        source_norms::validate_set(&plan.prefill, &shapes, &manifest.norms)
            .map_err(|e| e.to_string())?;
        source_norms::import_envelope(&manifest.norms).map_err(|e| e.to_string())?;
        Ok(Self(Some(Pending {
            tensors: manifest
                .tensors
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            cursor: 0,
            offset: 0,
            writer: None,
            hash: Sha256::new(),
            files: BTreeMap::new(),
            row_sum: 0,
            row_l1: 0,
            row_square_sum: 0,
            row_squared_norm: 0,
            row_l1_squared_sum: 0,
            binding: program::source_binding_with_norms(&manifest.tensors, &manifest.norms),
            norm_scan: None,
            directory: None,
            norm_state: NormImportState { norms: ImportNorms::Legacy(manifest.norms.clone()), sponsor: None },
            norm_entry: None,
        })))
    }

    pub fn append(&mut self, key: &str, offset: usize, bytes: &[u8]) -> Result<(), String> {
        let mut pending = self.0.take().ok_or("public source importer is retired")?;
        #[cfg(test)]
        KEY_APPEND_UNWIND.with(|flag| {
            if flag.replace(false) { panic!("candidate append retirement unwind"); }
        });
        let (name, tensor) = pending
            .tensors
            .get(pending.cursor)
            .ok_or("public source import is complete")?;
        let count = tensor.shape.iter().product::<usize>();
        if key != name
            || offset != pending.offset
            || bytes.is_empty()
            || bytes.len() > 16384
            || bytes.len() % 4 != 0
            || offset
                .checked_add(bytes.len() / 4)
                .is_none_or(|end| end > count)
        {
            return Err("invalid ordered public source frame".into());
        }
        if offset == 0 && tensor.public_q18.is_none() {
            pending.writer = Some(match &pending.directory {
                Some(directory) => PublicFileWriter::new_in(
                    count as u64 * 8,
                    tensor.digest,
                    Arc::clone(directory),
                )?,
                None => PublicFileWriter::new(count as u64 * 8, tensor.digest)?,
            });
        }
        if offset == 0 {
            pending.norm_scan = pending
                .norm_state.norms.map()
                .get(key)
                .map(|norms| {
                    let (rows, columns, block_rows) = norms.geometry();
                    source_norms::BlockScan::new(rows, columns, block_rows)
                })
                .transpose()
                .map_err(|e| e.to_string())?;
        }
        let mut encoded = vec_zero::<u8>(bytes.len() * 2).map_err(|e| e.to_string())?;
        for (i, (raw, out)) in bytes
            .chunks_exact(4)
            .zip(encoded.chunks_exact_mut(8))
            .enumerate()
        {
            super::source::encode_and_append_norm!(value, raw, super::source::encode_q18,
                scan, &mut pending.norm_scan, offset, i, append, |e| e.to_string());
            if value < tensor.lower
                || value > tensor.upper
                || tensor
                    .public_q18
                    .as_ref()
                    .is_some_and(|values| values.get(offset + i) != Some(&value))
            {
                return Err("public source coefficient/range differs".into());
            }
            out.copy_from_slice(&value.to_le_bytes());
            if tensor.row_l1.is_some()
                || tensor.row_squared_norm.is_some()
                || tensor.row_l1_squared_sum.is_some()
            {
                pending.row_sum = row_add!(checked, pending.row_sum,
                    value.unsigned_abs(), "public row bound overflow");
                pending.row_square_sum = row_add!(checked, pending.row_square_sum,
                    u128::from(value.unsigned_abs()).pow(2), "public row square bound overflow");
                if (offset + i + 1) % tensor.shape[1] == 0 {
                    pending.row_l1 = pending.row_l1.max(pending.row_sum);
                    pending.row_l1_squared_sum = row_add!(checked, pending.row_l1_squared_sum,
                        u128::from(pending.row_sum).pow(2), "public row energy overflow");
                    pending.row_sum = 0;
                    pending.row_squared_norm = pending.row_squared_norm.max(pending.row_square_sum);
                    pending.row_square_sum = 0;
                }
            }
        }
        pending.hash.update(&encoded);
        if let Some(writer) = &mut pending.writer {
            writer.write(&encoded)?;
        }
        pending.offset += bytes.len() / 4;
        if pending.offset == count {
            if let Some(scan) = pending.norm_scan.take() {
                let actual = scan.finish().map_err(|e| e.to_string())?;
                if pending.norm_state.norms.map().get(key) != Some(&actual) {
                    return Err("public source block norm certificate differs".into());
                }
            }
            if tensor.row_l1.is_some_and(|sum| sum != pending.row_l1)
                || tensor
                    .row_squared_norm
                    .is_some_and(|sum| sum != pending.row_squared_norm)
                || tensor
                    .row_l1_squared_sum
                    .is_some_and(|sum| sum != pending.row_l1_squared_sum)
                || pending.row_sum != 0
                || pending.row_square_sum != 0
            {
                return Err("public source row bound differs".into());
            }
            if <[u8; 32]>::from(std::mem::take(&mut pending.hash).finalize()) != tensor.digest {
                return Err("public source digest differs".into());
            }
            if let Some((writer, completed_key)) = prepare_completed_key(
                &mut pending.norm_state, &mut pending.writer, name,
            )? {
                pending.files.insert(completed_key, writer.finish()?);
                #[cfg(test)]
                KEY_FILE_PUBLICATIONS.with(|n| n.set(n.get() + 1));
            }
            pending.cursor += 1;
            pending.offset = 0;
            pending.row_l1 = 0;
            pending.row_squared_norm = 0;
            pending.row_l1_squared_sum = 0;
        }
        self.0 = Some(pending);
        Ok(())
    }

    pub fn finish(mut self) -> Result<PublicSource, String> {
        let pending = self.0.take().ok_or("public source importer is retired")?;
        if pending.cursor != pending.tensors.len()
            || pending.offset != 0
            || pending.writer.is_some()
        {
            return Err("incomplete public source import".into());
        }
        Ok(PublicSource {
            files: pending.files,
            directory: pending.directory,
            binding: pending.binding,
        })
    }
}

impl PublicSource {
    #[cfg(test)]
    pub(super) fn take_files_for_tests(&mut self) -> BTreeMap<String, PublicFile> {
        std::mem::take(&mut self.files)
    }
    pub(super) fn retains_directory(&self, directory: &super::program::source_entry::snapshot_directory::OwnedSnapshotDirectory) -> bool {
        self.directory.as_deref().is_some_and(|retained| {
            // Trait-object vtables can differ across ordinary coercion sites.
            // Identity is this concrete allocation's data address, not metadata.
            std::ptr::addr_eq(retained, directory as &dyn SnapshotDirectory)
        })
    }
    /// Existing immutable handle/key backing only. Retain this owner while using
    /// the census; do not infer aliasing from paths/digests or charge file length
    /// as resident bytes. Parent adds this inventory to its outside baseline.
    // The staged source-owner census consumes this; ordinary dispatch does not.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn resident_metadata_bytes(&self) -> Result<usize, Error> {
        let mut bytes = size_of::<Self>();
        for key in self.files.keys() {
            bytes = add_bytes(bytes, tree_entry_bytes::<(String, PublicFile)>()?)?;
            bytes = add_bytes(bytes, key.capacity())?;
            bytes = add_bytes(bytes, public_file_arc_bytes()?)?;
        }
        Ok(bytes)
    }

    #[cfg(test)]
    pub(super) fn test_values(
        program: &Program,
        values: &BTreeMap<String, Vec<i64>>,
    ) -> Option<Self> {
        let mut files = BTreeMap::new();
        for position in 0..program.input_count() {
            let (_, node) = program.input_at(position);
            if let Code::PublicInput { key, digest, .. } = &node.code {
                let bytes: Vec<u8> = values[key].iter().flat_map(|n| n.to_le_bytes()).collect();
                let mut writer = PublicFileWriter::new(bytes.len() as u64, *digest).unwrap();
                for chunk in bytes.chunks(65536) {
                    writer.write(chunk).unwrap();
                }
                files.insert(key.clone(), writer.finish().unwrap());
            }
        }
        (!files.is_empty()).then_some(Self {
            files,
            directory: None,
            binding: program.source_binding,
        })
    }

    pub(super) fn check(&self, program: &Program) -> Result<(), Error> {
        // Preserve binding-first failure ordering before touching input nodes.
        if self.binding != program.source_binding {
            return Err(Error::Binding);
        }
        self.check_files(
            program.source_binding,
            (0..program.input_count()).filter_map(|position| {
                let node = program.read_recipe(position);
                if let Ok((key, digest)) = node.public_input() {
                    Some(super::source_registry::FileDescriptor {
                        key,
                        digest: *digest,
                        lanes: node.lanes(),
                    })
                } else {
                    None
                }
            }),
        )
    }

    pub(super) fn check_registry(
        &self,
        registry: &super::source_registry::SourceRegistry<'_>,
    ) -> Result<(), Error> {
        self.check_files(registry.binding(), registry.files())
    }

    fn check_files<'a>(
        &self,
        binding: [u8; 32],
        descriptors: impl Iterator<Item = super::source_registry::FileDescriptor<'a>>,
    ) -> Result<(), Error> {
        if self.binding != binding {
            return Err(Error::Binding);
        }
        let mut count = 0;
        for descriptor in descriptors {
            let file = self.files.get(descriptor.key).ok_or(Error::Binding)?;
            if file.digest() != descriptor.digest || file.size() != descriptor.lanes as u64 * 8 {
                return Err(Error::Binding);
            }
            count += 1;
        }
        if count != self.files.len() || count == 0 {
            return Err(Error::Binding);
        }
        Ok(())
    }

    pub(super) fn file(&self, key: &str) -> Result<&PublicFile, Error> {
        self.files.get(key).ok_or(Error::Binding)
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn public_file_arc_bytes() -> Result<usize, Error> {
    pllm_core::public_file::backing_bytes().map_err(|_| Error::Bounds)
}

fn copy_slice<T: Copy>(source: &[T]) -> Result<Vec<T>, Error> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(source.len())
        .map_err(|_| Error::Allocation)?;
    if copy.capacity() != source.len() {
        return Err(Error::Allocation);
    }
    copy.extend_from_slice(source);
    Ok(copy)
}

fn copy_string(source: &str) -> Result<String, Error> {
    let mut copy = String::new();
    copy.try_reserve_exact(source.len())
        .map_err(|_| Error::Allocation)?;
    if copy.capacity() != source.len() {
        return Err(Error::Allocation);
    }
    copy.push_str(source);
    Ok(copy)
}

/// Complete ring64 products, with a fixed 64 KiB public read buffer. Both
/// replicated components traverse every weight in the same public order.
/// One later tensor rescale acts on the complete sum, never on disk chunks.
pub(super) fn multiply(
    file: &PublicFile,
    input: &Secret,
    rows: usize,
    inner: usize,
    columns: usize,
    transposed: bool,
) -> Result<Secret, Error> {
    multiply_components(
        file,
        [input.first.as_slice(), input.second.as_slice()],
        rows,
        inner,
        columns,
        transposed,
    )
}

/// Borrow the existing private physical slices, including nonzero offsets.
/// Same checked chunk scan; no coefficient or input collection is constructed.
pub(super) fn multiply_components(
    file: &PublicFile,
    inputs: [&[u64]; 2],
    rows: usize,
    inner: usize,
    columns: usize,
    transposed: bool,
) -> Result<Secret, Error> {
    let layout = if transposed {
        MatrixLayout::InputOutput
    } else {
        MatrixLayout::OutputInput
    };
    let geometry = MatrixGeometry::new(rows, inner, columns, layout).map_err(stream_error)?;
    geometry
        .validate_inputs(file, &inputs)
        .map_err(stream_error)?;
    let mut out = Secret::new(geometry.output_elements())?;
    streamed_matrix::multiply(
        file,
        &inputs,
        &mut [out.first.as_mut_slice(), out.second.as_mut_slice()],
        geometry,
    )
    .map_err(stream_error)?;
    Ok(out)
}

/// Add a public contiguous vocabulary range to complete ring64 accumulators.
/// Selectors are row-major [rows, count]; the file remains [vocabulary, width].
/// Every public coefficient is read once and reused across both components of
/// every row. No rescale, secret-dependent seek, or resident weight copy occurs.
#[allow(clippy::too_many_arguments)]
pub(super) fn accumulate_rows(
    file: &PublicFile,
    selectors: &Secret,
    output: &mut Secret,
    rows: usize,
    vocabulary: usize,
    width: usize,
    start: usize,
    count: usize,
) -> Result<(), Error> {
    let geometry =
        SelectionGeometry::new(rows, vocabulary, width, start, count).map_err(stream_error)?;
    streamed_matrix::accumulate_rows(
        file,
        &[selectors.first.as_slice(), selectors.second.as_slice()],
        &mut [output.first.as_mut_slice(), output.second.as_mut_slice()],
        geometry,
    )
    .map_err(stream_error)
}

fn stream_error(error: streamed_matrix::Error) -> Error {
    match error {
        streamed_matrix::Error::Bounds => Error::Bounds,
        streamed_matrix::Error::Read => Error::Binding,
    }
}
