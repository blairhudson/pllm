//! Compiler-owned location/lease, never source or Program authority.
use super::*;
use pllm_core::public_file::{SnapshotDirectory, SnapshotDirectoryError};
use std::{
    alloc::Layout,
    fs::File,
    path::{Path, PathBuf},
    sync::atomic::AtomicUsize,
};

// A fixed native parent avoids an environment change between admission and file
// creation. There is deliberately no client/server path selector or fallback.
pub(in crate::replicated_decoder) fn parent() -> Result<&'static Path, Error> {
    #[cfg(target_os = "macos")]
    {
        Ok(Path::new("/private/tmp"))
    }
    #[cfg(any(
        target_os = "linux",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    {
        Ok(Path::new("/tmp"))
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "linux",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    )))]
    {
        Err(Error::Binding)
    }
}
const PREFIX: &str = "pllm-source-";
const RANDOM_BYTES: usize = 12;

// Named opaque boundaries. Each includes its existing IO-error mapping and
// destruction: no owned std::io::Error crosses the exposed Result boundary.
// Constructors, randomness, permissions and cleanup semantics stay unchanged.
fn directory_factory(parent: &Path) -> Result<tempfile::TempDir, Error> {
    tempfile::Builder::new().prefix(PREFIX).rand_bytes(RANDOM_BYTES)
        .tempdir_in(parent).map_err(|_| Error::Binding)
}
fn anchor_factory(directory: &Path) -> Result<File, Error> {
    tempfile::tempfile_in(directory).map_err(|_| Error::Binding)
}
fn path_metadata(path: &Path) -> Result<std::fs::Metadata, Error> {
    path.metadata().map_err(|_| Error::Binding)
}
fn anchor_metadata(anchor: &File) -> Result<std::fs::Metadata, Error> {
    anchor.metadata().map_err(|_| Error::Binding)
}
fn remove_directory(path: &Path) -> Result<(), Error> {
    std::fs::remove_dir(path).map_err(|_| Error::Binding)
}
#[cfg(test)]
thread_local! {static FACTORIES:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};}
#[cfg(test)]
thread_local! {static DIRECTORY_TAIL_DROPS:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};}
#[cfg(test)]
thread_local! {
    // Copied observations only: attempts, requested work, root used bytes,
    // caller charged bytes, caller/root identity; ENTRY / tail / legacy debit.
    static DIRECTORY_DEBITS: std::cell::Cell<[(usize, u64, usize, usize, bool); 3]> =
        const { std::cell::Cell::new([(0, 0, 0, 0, false); 3]) };
}
#[cfg(test)]
fn observe_directory_debit(
    phase: usize, work: u64, controller: &OwnedExternalCharge, root: &OwnedBudget,
) {
    DIRECTORY_DEBITS.with(|slot| {
        let mut observations = slot.get();
        observations[phase] = (observations[phase].0 + 1, work,
            root.budget().used_bytes(), controller.charged_bytes(), controller.is_for(root.budget()));
        slot.set(observations);
    });
}
#[cfg(test)]
thread_local! {
    // Test witnesses only, never token fields or production retention edges.
    static DIRECTORY_TAIL_OBSERVER: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
    static DIRECTORY_FACTORY_PATH: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}
// Fixed-parent + fixed-prefix/random-name path construction. Eight simultaneous
// boxed/path/name/copy slots, not an assumption that PathBuf capacity == length.
const PATH_SLOT_BYTES: usize = pllm_core::public_file::MAX_DIRECTORY_PATH_BYTES;
struct DirectoryPayload {
    anchor: File, // close handle before TempDir cleanup
    directory: tempfile::TempDir,
    // Candidate-only source-once obligation. Handles precede this token, and
    // OwnedCharged's reservation follows its entire payload.
    directory_tail: Option<DirectoryTail>,
}
// Move-safe, no Drop implementation: legal partial moves use Option::take.
// try_build owns the following covering lease throughout this carrier's life.
struct DirectoryPreparation {
    anchor: Option<File>,
    directory: Option<tempfile::TempDir>,
    tail: Option<DirectoryTail>,
}
/// Scalar source-once custody. No issuer, ledger, callback or retention edge.
struct DirectoryTail {
    prepaid_work: u64,
}
#[cfg(test)]
impl Drop for DirectoryTail {
    fn drop(&mut self) {
        DIRECTORY_TAIL_DROPS.with(|n| n.set(n.get() + 1));
        let observer = DIRECTORY_TAIL_OBSERVER.with(|slot| slot.borrow_mut().take());
        if let Some(observer) = observer { observer(); }
    }
}

/// Compiler-derived numbers only; this value is not an admission capability.
/// Path proof is pinned to the fixed parent above and tempfile 3.27 / Rust
/// 1.85.1 Unix path construction, not an allocator/private-peak certificate.
struct DirectoryBackingBounds {
    name: usize,
    parent: usize,
    first_join_capacity: usize,
    second_join_capacity: usize,
    path: usize,
    path_overlap: usize,
}
impl DirectoryBackingBounds {
    fn derive() -> Result<Self, Error> {
        let parent = parent()?.as_os_str().len();
        let name = add(PREFIX.len(), RANDOM_BYTES)?;
        let path = add(add(parent, 1)?, name)?;
        // OsString's pinned Vec growth: max(2*old, required, 8).
        let first_join_capacity = parent.checked_mul(2).ok_or(Error::Bounds)?
            .max(add(parent, 1)?).max(8);
        let second_join_capacity = first_join_capacity.checked_mul(2).ok_or(Error::Bounds)?
            .max(path).max(8);
        let path_overlap = [name, parent, first_join_capacity, second_join_capacity,
            path, path].into_iter().try_fold(0, add)?;
        Ok(Self { name, parent, first_join_capacity, second_join_capacity, path, path_overlap })
    }
}

// ENTRY is reserved by the existing controller, never by the child it creates.
// These aligned slots include both preparation representations and explicit
// argument/return/staging transport slots. Reserve the entire inventory together,
// even where branches/phases are disjoint; do not reuse a byte-traffic allowance
// for another initialization/move. This is logical storage, not stack/RSS.
#[allow(dead_code)]
struct DirectoryEntrySlots {
    issuer_arguments: (&'static [u8], Option<(&'static [u8], &'static [u8])>, Option<bool>),
    fallback_admission_arguments: (&'static OriginalSourcePlan, &'static mut OwnedExternalCharge, &'static OwnedBudget),
    issuer_returns: [Result<SourceRequestImport, Error>; 2],
    header_return: Result<ingress::SourceHeaderEntry, Error>,
    arguments: [(&'static OriginalSourcePlan, &'static OwnedExternalCharge, &'static OwnedBudget); 3],
    factory_arguments: [&'static Path; 2],
    path_metadata_arguments: [&'static Path; 3],
    anchor_metadata_argument: &'static File,
    remove_argument: &'static Path,
    raw_start_arguments: (&'static Arc<RawSnapshotDirectory>, u64, bool),
    proof_arguments: [(&'static OwnedSnapshotDirectory, &'static pllm_garble::shared_allocation::Budget); 3],
    retire_argument: &'static RawSnapshotDirectory,
    payload_reference: &'static DirectoryPayload,
    directory_reference: &'static tempfile::TempDir,
    anchor_reference: &'static File,
    bounds: [DirectoryBackingBounds; 2],
    bounds_result: Result<DirectoryBackingBounds, Error>,
    // derive's literal and into_iter's by-value array argument; then the
    // returned IntoIter and try_fold's by-value receiver. All four occurrences
    // are reserved, not attributed to padding or reused scalar slots.
    overlap_arrays: [[usize; 6]; 2],
    overlap_iterators: [std::array::IntoIter<usize, 6>; 2],
    overlap_accumulator: usize,
    overlap_add_results: [Result<usize, Error>; 6],
    overlap_fold_result: Result<usize, Error>,
    quote: [pllm_models::source_work::SourceControlQuote; 2],
    backing_bounds: pllm_models::source_work::SourceBackingBounds,
    quote_result: Result<pllm_models::source_work::SourceControlQuote, pllm_models::source_work::SourceWorkError>,
    work_result: Result<u64, pllm_models::source_work::SourceWorkError>,
    // ENTRY debit, directory-tail debit, existing legacy 64-work debit.
    // Each original result has a return occurrence and a by-value map_err
    // receiver, before its compiler result. Mapping arguments are separate.
    raw_debits: [Result<(), original_source::Error>; 6],
    debit_errors: [original_source::Error; 3],
    debit: [Result<(), Error>; 3],
    // resize_payload (earlier issuer admission) and admit_peak (fallback):
    // one native return plus one map_err receiver per operation. The earlier
    // resize stays an issuer boundary, not work retroactively funded by ENTRY.
    raw_admission_results: [Result<(), pllm_garble::shared_allocation::Error>; 4],
    admission_errors: [pllm_garble::shared_allocation::Error; 2],
    admission_results: [Result<(), Error>; 2],
    token: [Option<DirectoryTail>; 3],
    token_result: Result<(DirectoryTail, usize), Error>,
    preparation: Option<(DirectoryTail, usize)>,
    owner: [OwnedSnapshotDirectory; 2],
    raw: [RawSnapshotDirectory; 2],
    state: [RawDirectoryState; 2],
    arc_controls: [[AtomicUsize; 2]; 2],
    charge: Option<OwnedExternalCharge>,
    charge_result: Result<OwnedExternalCharge, pllm_garble::shared_allocation::Error>,
    destination: [Result<Arc<OwnedSnapshotDirectory>, Error>; 2],
    raw_destination: [Result<Arc<RawSnapshotDirectory>, Error>; 2],
    payload: [Option<DirectoryPayload>; 2],
    preparation_stage: [DirectoryPreparation; 2],
    // Closure return and try_build's consumed callback result precede the
    // OUTER OwnedCharged result below. Neither is a payload Option.
    closure_results: [Result<DirectoryPayload, pllm_garble::shared_allocation::Error>; 2],
    payload_result: Result<OwnedCharged<DirectoryPayload>, pllm_garble::shared_allocation::Error>,
    builder: tempfile::Builder<'static, 'static>,
    directory_result: Result<tempfile::TempDir, Error>,
    anchor_result: Result<File, Error>,
    // Wrapper parent, raw parent, anchor and directory (fallback burns two).
    metadata_result: [Result<std::fs::Metadata, Error>; 4],
    metadata: [std::fs::Metadata; 4],
    path: [PathBuf; 2],
    parent: Result<&'static Path, Error>,
    device_result: Result<u64, Error>,
    device: u64,
    // Start, retire, adoption proof, transition proof, finalizer proof.
    lock_results: [Result<std::sync::MutexGuard<'static, RawDirectoryState>,
        std::sync::PoisonError<std::sync::MutexGuard<'static, RawDirectoryState>>>; 5],
    mapped_locks: [Result<std::sync::MutexGuard<'static, RawDirectoryState>, Error>; 5],
    locks: [std::sync::MutexGuard<'static, RawDirectoryState>; 5],
    set_path: Result<(), PathBuf>,
    terminal: [Result<(), Error>; 2],
    arithmetic: [Result<usize, Error>; 2],
    layout: Layout,
    layout_result: Result<(Layout, usize), std::alloc::LayoutError>,
    legacy_quote_items: &'static [usize],
    legacy_quote_item: usize,
    legacy_quote_accumulator: usize,
    helper_names: &'static [&'static str],
    helper_count: Result<u64, std::num::TryFromIntError>,
    work_conversion: Result<u64, std::num::TryFromIntError>,
    retained_path_bytes: usize,
    backing_bytes: usize,
    child_quote_bytes: usize,
    inline_bytes: usize,
    peak_bytes: usize,
    used_bytes: usize,
    work: u64,
    raw_mode: bool,
    compact_mode: bool,
}

pub(super) const DIRECTORY_ENTRY_BYTES: usize = size_of::<DirectoryEntrySlots>();

// Fixed ENTRY admission itself belongs to the earlier issuer/preparation
// boundary. Once an OriginalSourcePlan exists, this additive debit MUST precede
// construction of bounds, runtime quote/results, factories or child leases.
// The visit inventory is intentionally explicit rather than a spare-credit
// assertion about GeometryOwner's old controller floor.
const DIRECTORY_ENTRY_EVENTS: &[&str] = &[
    "original/root identity", "controller identity", "controller capacity",
    "parent result", "parent length", "prefix length", "random length",
    "name addition", "separator addition", "path addition", "first growth multiply",
    "first required addition", "first required maximum", "first minimum maximum",
    "second growth multiply", "second required maximum", "second minimum maximum",
    "name overlap", "parent overlap", "first overlap", "second overlap",
    "boxed path overlap", "copied path overlap", "bounds transport",
    "overlap array construction", "overlap array receiver move",
    "overlap iterator return", "overlap iterator receiver move",
    "overlap accumulator construction", "overlap fold result transport",
    "path overlap transport", "retained path transport", "typed quote transport",
    "helper count transport", "visit count transport", "byte count conversion",
    "byte traffic multiply", "quote total", "quote error mapping", "work debit",
    "ENTRY raw ledger result", "ENTRY ledger result mapping receiver", "ENTRY ledger error mapping",
    "tail raw ledger result", "tail ledger result mapping receiver", "tail ledger error mapping",
    "debit error mapping", "token construction", "token return",
    "raw mode branch", "raw retained path multiplication", "overlap/retained addition",
    "backing/slots addition", "source tail quote result", "helper branch",
    "helper count checked addition", "phase visits branch", "legacy quote loop length",
    "legacy loop visits multiplication", "phase visits addition", "phase visits conversion",
];
pub(super) const DIRECTORY_ENTRY_WORK: u64 = {
    // Rust 1.85 const-compatible, lossless conversions followed by checked
    // arithmetic. An impossible target/layout is a compile-time failure, never
    // a new runtime quote frame before its own ENTRY debit.
    assert!(DIRECTORY_ENTRY_BYTES as u128 <= u64::MAX as u128);
    assert!(DIRECTORY_ENTRY_EVENTS.len() as u128 <= u64::MAX as u128);
    let traffic = match (DIRECTORY_ENTRY_BYTES as u64).checked_mul(2) {
        Some(value) => value,
        None => panic!("directory ENTRY byte traffic overflow"),
    };
    match traffic.checked_add(DIRECTORY_ENTRY_EVENTS.len() as u64) {
        Some(value) => value,
        None => panic!("directory ENTRY work overflow"),
    }
};

// Exposed acquisition/terminal transitions, distinct from ENTRY quotation.
// Branch alternatives are prepaid together; unused obligations burn.
const RAW_DIRECTORY_EVENTS: &[&str] = &[
    "wrapped branch", "Arc layout", "layout padding", "raw byte selection",
    "owner quote", "raw quote addition", "candidate quote addition", "charge metadata addition",
    "used bytes read", "phase addition", "phase comparison", "metadata debit result",
    "legacy raw ledger result", "legacy ledger mapping receiver", "legacy ledger error mapping",
    "charge result", "path OnceLock initialization", "state Mutex initialization",
    "anchor None", "directory None", "retained None", "attempted false",
    "retire_attempted false", "retired false", "unknown false", "public sponsor None",
    "preparation Option match", "tail move", "charge move", "raw Arc publication",
    "wrapper payload None", "wrapper pending Some", "wrapper public sponsor initialization",
    "wrapper Arc publication", "start pending check", "parent device result",
    "state lock result", "attempted read", "retired read", "start refusal branch",
    "attempted write", "self Arc clone", "retained write", "second parent device result",
    "device comparison", "unknown write", "parent result", "directory factory result",
    "directory Some write", "unknown clear", "directory Option read", "directory path borrow",
    "path clone", "path OnceLock set", "path set result mapping", "stored path borrow",
    "anchor factory result", "anchor Some write", "anchor Option read", "anchor metadata result",
    "anchor device read", "device comparison", "anchor length read", "empty length comparison",
    "compact branch", "path metadata result", "directory kind read", "directory kind branch",
    "directory device read", "anchor device read", "device comparison", "start result",
    "candidate adoption budget check", "candidate adoption lock result", "candidate adoption tail read",
    "pending transition budget check", "pending transition lock result", "pending transition tail read",
    "finalizer budget check", "finalizer lock result", "finalizer tail read",
    "retire lock result", "retired read", "already retired branch", "retire_attempted read",
    "already attempted branch", "retire_attempted write", "unknown read", "unknown branch",
    "directory Option read", "remove path borrow", "remove result", "directory take",
    "keep result PathBuf retirement", "anchor take", "retired write", "retained take",
    "state unlock", "anchor retirement", "retained Arc retirement", "retire result",
    "final path retirement", "final state retirement", "final tail retirement", "final charge retirement",
];
const FALLBACK_DIRECTORY_EVENTS: &[&str] = &[
    "root identity", "controller identity", "identity branch", "parent result",
    "absolute path check", "parent length", "prefix length", "random length",
    "parent/prefix addition", "random name addition", "separator addition",
    "path bound subtraction", "path bound comparison",
    "owner quote", "preparation Option read", "candidate quote addition",
    "inline wrapper size", "charge size subtraction", "inline charge addition",
    "quote inline addition", "used bytes read", "phase addition", "phase comparison",
    "child charge result", "preparation Option match", "tail move", "legacy metadata debit result",
    "legacy raw ledger result", "legacy ledger mapping receiver", "legacy ledger error mapping",
    "used bytes read for peak", "peak native result", "peak result mapping receiver",
    "peak error mapping", "peak admission result", "try_build result",
    "stage anchor None", "stage directory None", "stage tail move",
    "directory factory result", "stage directory Some", "directory Option read",
    "directory path borrow", "anchor factory result", "stage anchor Some",
    "anchor Option read", "directory path borrow", "directory metadata result",
    "anchor metadata result", "directory kind read", "directory kind branch",
    "anchor length read", "empty length comparison", "directory device read",
    "anchor device read", "device comparison", "anchor take", "directory take", "tail take",
    "payload construction", "closure result construction", "closure result move to try_build",
    "try_build result mapping", "payload budget read",
    "original budget read", "identity comparison", "payload Some", "pending None",
    "public sponsor initialization", "owner Arc publication", "owner result",
    "candidate adoption budget check", "candidate adoption tail read",
    "pending transition budget check", "pending transition tail read",
    "finalizer budget check", "finalizer tail read",
    "partial or final anchor retirement", "partial or final TempDir retirement",
    "partial or final tail retirement", "partial or final charge retirement",
];

/// Actual admission for already-owned ingress. This guard is the caller's
/// controller: it survives the child helper, error propagation and child release.
pub(super) fn admit_candidate_entry(
    original: &OriginalSourcePlan, controller: &mut OwnedExternalCharge, root: &OwnedBudget,
) -> Result<(), Error> {
    if !std::ptr::eq(original.budget(), root.budget()) || !controller.is_for(root.budget()) {
        return Err(Error::Binding);
    }
    let target = add(controller.payload_bytes(), DIRECTORY_ENTRY_BYTES)?;
    let total = add(root.budget().used_bytes(), DIRECTORY_ENTRY_BYTES)?;
    if total > MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
    // Earlier issuer events: native resize result construction, by-value
    // mapping receiver/error and compiler result. Their exact types reside in
    // raw_admission_results/admission_errors/admission_results, not padding.
    controller.resize_payload(target).map_err(|_| Error::Bounds)?;
    Ok(())
}

impl DirectoryTail {
    fn prepay(
        original: &OriginalSourcePlan, controller: &OwnedExternalCharge, root: &OwnedBudget,
        raw: bool,
    ) -> Result<(Self, usize), Error> {
        if !std::ptr::eq(original.budget(), root.budget()) || !controller.is_for(root.budget()) {
            return Err(Error::Binding);
        }
        if controller.payload_bytes() < DIRECTORY_ENTRY_BYTES { return Err(Error::Bounds); }
        let bounds = DirectoryBackingBounds::derive()?;
        let retained = if raw { bounds.path.checked_mul(2).ok_or(Error::Bounds)? } else { bounds.path };
        let bytes = add(add(bounds.path_overlap, retained)?, DIRECTORY_ENTRY_BYTES)?;
        let mut quote = pllm_models::source_work::source_backing_tail_quote(
            pllm_models::source_work::SourceBackingBounds { q_pub: 0, q_dir: bytes },
        ).map_err(|_| Error::Bounds)?;
        // Named opaque operations, not private tempfile retry/RNG/syscall loops.
        // The tail quote supplies terminal covering-lease retirement. Additional
        // calls are actual preparation/acquisition/handle-cleanup operations.
        let helpers: &[&str] = if raw { &[
            "wrapper start parent metadata", "state lock at start", "raw start parent metadata",
            "TempDir factory including IO-error mapping/destruction", "anchor factory including IO-error mapping/destruction",
            "anchor metadata including IO-error mapping/destruction", "directory metadata including IO-error mapping/destruction",
            "state lock at retire", "nonrecursive remove including IO-error mapping/destruction",
            "TempDir keep", "anchor close",
            "candidate adoption directory proof lock", "pending transition directory proof lock",
            "PUBLIC finalizer directory proof lock",
            "raw Arc factory", "wrapper Arc factory", "root child-reservation factory",
        ] } else { &[
            "TempDir factory including IO-error mapping/destruction", "anchor factory including IO-error mapping/destruction",
            "directory metadata including IO-error mapping/destruction", "anchor metadata including IO-error mapping/destruction",
            "anchor close", "TempDir cleanup", "owner Arc factory", "root child-reservation factory",
        ] };
        quote.helper_calls = quote.helper_calls.checked_add(u64::try_from(helpers.len()).map_err(|_| Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        // The compatibility quote's actual item read and checked accumulation
        // are exposed controls too; derive their multiplicity from its body.
        let visits = add(if raw { RAW_DIRECTORY_EVENTS.len() } else { FALLBACK_DIRECTORY_EVENTS.len() },
            LEGACY_DIRECTORY_SLOTS.len().checked_mul(2).ok_or(Error::Bounds)?)?;
        quote.visits = u64::try_from(visits)
            .map_err(|_| Error::Bounds)?;
        let prepaid_work = quote.total_work().map_err(|_| Error::Bounds)?;
        #[cfg(test)]
        observe_directory_debit(1, prepaid_work, controller, root);
        original.prepay_compiler_metadata(controller, prepaid_work).map_err(|_| Error::Bounds)?;
        Ok((Self { prepaid_work }, bytes))
    }
}
// Logical source backing cover dies before its original reservation. Neither
// member retains a source plan, controller, root owner or directory handle.
pub(super) struct SourceBackingSponsor {
    pub(super) tail: super::SourceBackingTail,
    pub(super) charge: OwnedExternalCharge,
}
pub(in crate::replicated_decoder) struct OwnedSnapshotDirectory {
    payload: Option<OwnedCharged<DirectoryPayload>>, // payload dies before original lease
    pending: Option<Arc<RawSnapshotDirectory>>,
    // Existing fallback owner only; no extra Arc/root/mutex or trait authority.
    source_sponsor: std::sync::OnceLock<SourceBackingSponsor>,
}
// Existing Legacy quotation terms, unchanged. Share the actual body inventory
// with Candidate's exposed quote-loop read/add count, not a copied loop bound.
const LEGACY_DIRECTORY_SLOTS: &[usize] = &[
    8 * PATH_SLOT_BYTES,
    2 * size_of::<PathBuf>(),
    size_of::<tempfile::Builder<'static, 'static>>(),
    size_of::<Result<tempfile::TempDir, std::io::Error>>(),
    size_of::<Result<File, std::io::Error>>(),
    size_of::<Result<Arc<OwnedSnapshotDirectory>, Error>>(),
    size_of::<OriginalSourcePlan>(),
    // Installer argument/return and intact failed-set candidate overlap the
    // embedded OnceLock slot already included in OwnedSnapshotDirectory.
    size_of::<SourceBackingSponsor>(),
    size_of::<Result<(), (Error, SourceBackingSponsor)>>(),
    size_of::<Result<(), SourceBackingSponsor>>(),
];
impl OwnedSnapshotDirectory {
    #[cfg(test)]
    pub(super) fn debit_observations_for_tests() -> [(usize, u64, usize, usize, bool); 3] {
        DIRECTORY_DEBITS.with(|slot| slot.get())
    }
    #[cfg(test)]
    pub(super) fn factories_for_tests() -> usize {
        FACTORIES.with(|n| n.get())
    }
    #[cfg(test)]
    pub(super) fn directory_tail_for_tests(&self) -> Option<u64> {
        if let Some(pending) = &self.pending {
            return pending.state.lock().unwrap().directory_tail.as_ref().map(|tail| tail.prepaid_work);
        }
        self.payload.as_ref().and_then(|payload| payload.payload().directory_tail.as_ref())
            .map(|tail| tail.prepaid_work)
    }
    #[cfg(test)]
    pub(super) fn candidate_path_bounds_for_tests() -> Result<(usize, usize, usize, usize, usize, usize), Error> {
        let b = DirectoryBackingBounds::derive()?;
        Ok((b.name, b.parent, b.first_join_capacity, b.second_join_capacity, b.path, b.path_overlap))
    }
    #[cfg(test)]
    pub(super) fn directory_tail_drops_for_tests() -> usize {
        DIRECTORY_TAIL_DROPS.with(|n| n.get())
    }
    #[cfg(test)]
    pub(super) fn observe_directory_tail_for_tests(observer: impl FnOnce() + 'static) {
        DIRECTORY_TAIL_OBSERVER.with(|slot| {
            assert!(slot.borrow().is_none());
            *slot.borrow_mut() = Some(Box::new(observer));
        });
    }
    #[cfg(test)]
    pub(super) fn factory_path_retired_for_tests() -> bool {
        DIRECTORY_FACTORY_PATH.with(|slot| slot.borrow().as_ref().is_none_or(|path| !path.exists()))
    }
    #[cfg(test)]
    pub(super) fn candidate_additional_bytes_for_tests(raw: bool) -> Result<usize, Error> {
        let bounds = DirectoryBackingBounds::derive()?;
        let retained = if raw { bounds.path.checked_mul(2).ok_or(Error::Bounds)? } else { bounds.path };
        let candidate = add(add(bounds.path_overlap, retained)?, DIRECTORY_ENTRY_BYTES)?;
        if raw {
            let (layout, _) = Layout::new::<[AtomicUsize; 2]>()
                .extend(Layout::new::<RawSnapshotDirectory>()).map_err(|_| Error::Bounds)?;
            add(add(add(Self::quote()?, layout.pad_to_align().size())?, candidate)?, size_of::<OwnedExternalCharge>())
        } else { add(Self::additional_bytes_for_tests()?, candidate) }
    }
    pub(in crate::replicated_decoder) fn path(&self) -> &Path {
        if let Some(pending) = &self.pending { return pending.path(); }
        self.payload.as_ref().expect("legacy directory").payload().directory.path()
    }
    /// Same location contract, but adopted before any filesystem acquisition.
    pub(in crate::replicated_decoder) fn prepare(
        original: &OriginalSourcePlan, controller: &OwnedExternalCharge, root: &OwnedBudget,
    ) -> Result<Arc<Self>, Error> {
        let pending = RawSnapshotDirectory::prepare_mode(original, controller, root, true)?;
        Ok(Arc::new(Self { payload: None, pending: Some(pending),
            source_sponsor: std::sync::OnceLock::new() }))
    }
    pub(super) fn prepare_candidate(
        original: &OriginalSourcePlan, controller: &OwnedExternalCharge, root: &OwnedBudget,
    ) -> Result<Arc<Self>, Error> {
        // Earlier issuer boundary: caller has already admitted this wrapper's
        // arguments/results in its surviving controller. Preserve Binding
        // priority, then debit BEFORE entering new quote/helper frames.
        if !std::ptr::eq(original.budget(), root.budget()) || !controller.is_for(root.budget()) {
            return Err(Error::Binding);
        }
        #[cfg(test)]
        observe_directory_debit(0, DIRECTORY_ENTRY_WORK, controller, root);
        original.prepay_compiler_metadata(controller, DIRECTORY_ENTRY_WORK).map_err(|_| Error::Bounds)?;
        let preparation = DirectoryTail::prepay(original, controller, root, true)?;
        let pending = RawSnapshotDirectory::prepare_with_tail(original, controller, root, true, Some(preparation))?;
        Ok(Arc::new(Self { payload: None, pending: Some(pending),
            source_sponsor: std::sync::OnceLock::new() }))
    }
    pub(super) fn check_directory_sponsor(&self, budget: &pllm_garble::shared_allocation::Budget) -> Result<(), Error> {
        self.check_budget(budget)?;
        if let Some(pending) = &self.pending {
            let state = pending.state.lock().map_err(|_| Error::Binding)?;
            if state.directory_tail.as_ref().is_some_and(|tail| tail.prepaid_work != 0) { return Ok(()); }
        } else if self.payload.as_ref().and_then(|payload| payload.payload().directory_tail.as_ref())
            .is_some_and(|tail| tail.prepaid_work != 0) {
            return Ok(());
        }
        Err(Error::Binding)
    }
    pub(in crate::replicated_decoder) fn start(&self) -> Result<(), Error> {
        let pending = self.pending.as_ref().ok_or(Error::Binding)?;
        pending.start_mode(RawSnapshotDirectory::parent_device()?, true)
    }
    pub(in crate::replicated_decoder) fn retire(&self) -> Result<(), Error> {
        self.pending.as_ref().ok_or(Error::Binding)?.retire()
    }
    #[cfg(test)]
    pub(in crate::replicated_decoder) fn pending_state_for_tests(&self) -> (bool, bool, bool, bool) {
        let pending = self.pending.as_ref().expect("pending compact directory");
        let (anchor, directory, attempted) = pending.retention_for_tests();
        (anchor, directory, attempted, pending.acquisition_unknown_for_tests())
    }
    fn quote() -> Result<usize, Error> {
        let (layout, _) = Layout::new::<[AtomicUsize; 2]>()
            .extend(Layout::new::<Self>())
            .map_err(|_| Error::Bounds)?;
        let mut n = layout.pad_to_align().size();
        for &bytes in LEGACY_DIRECTORY_SLOTS {
            n = add(n, bytes)?;
        }
        Ok(n)
    }
    pub(super) fn source_backing_bytes(&self) -> Result<usize, Error> {
        // Fixed logical path slots, NOT a PathBuf/TempDir capacity census.
        // Self already embeds its OnceLock/token slot; do not add it twice.
        let mut n = Self::quote()?;
        if self.pending.is_some() {
            let (layout, _) = Layout::new::<[AtomicUsize; 2]>()
                .extend(Layout::new::<RawSnapshotDirectory>()).map_err(|_| Error::Bounds)?;
            n = add(n, layout.pad_to_align().size())?;
        }
        Ok(n)
    }
    #[cfg(test)]
    pub(super) fn additional_bytes_for_tests() -> Result<usize, Error> {
        let inline = size_of::<OwnedCharged<DirectoryPayload>>()
            .checked_sub(size_of::<OwnedExternalCharge>())
            .ok_or(Error::Bounds)?;
        add(
            Self::quote()?,
            add(inline, size_of::<OwnedExternalCharge>())?,
        )
    }
    pub(in crate::replicated_decoder) fn create(
        original: &OriginalSourcePlan,
        controller: &OwnedExternalCharge,
        root: &OwnedBudget,
    ) -> Result<Arc<Self>, Error> {
        Self::create_with_tail(original, controller, root, None)
    }
    pub(super) fn create_candidate(
        original: &OriginalSourcePlan, controller: &OwnedExternalCharge, root: &OwnedBudget,
    ) -> Result<Arc<Self>, Error> {
        // Same issuer boundary as prepare_candidate. Child reservation does not
        // exist yet and cannot supply this wrapper's admission or ENTRY debit.
        if !std::ptr::eq(original.budget(), root.budget()) || !controller.is_for(root.budget()) {
            return Err(Error::Binding);
        }
        #[cfg(test)]
        observe_directory_debit(0, DIRECTORY_ENTRY_WORK, controller, root);
        original.prepay_compiler_metadata(controller, DIRECTORY_ENTRY_WORK).map_err(|_| Error::Bounds)?;
        let preparation = DirectoryTail::prepay(original, controller, root, false)?;
        Self::create_with_tail(original, controller, root, Some(preparation))
    }
    fn create_with_tail(
        original: &OriginalSourcePlan, controller: &OwnedExternalCharge, root: &OwnedBudget,
        directory_tail: Option<(DirectoryTail, usize)>,
    ) -> Result<Arc<Self>, Error> {
        if !std::ptr::eq(root.budget(), original.budget()) || !controller.is_for(root.budget()) {
            return Err(Error::Binding);
        }
        let parent = parent()?;
        if !parent.is_absolute()
            || parent.as_os_str().len() + PREFIX.len() + RANDOM_BYTES + 1 > PATH_SLOT_BYTES - 32
        {
            return Err(Error::Binding);
        }
        let bytes = add(Self::quote()?, directory_tail.as_ref().map_or(0, |(_, bytes)| *bytes))?;
        let inline = size_of::<OwnedCharged<DirectoryPayload>>()
            .checked_sub(size_of::<OwnedExternalCharge>())
            .ok_or(Error::Bounds)?;
        if add(
            root.budget().used_bytes(),
            add(bytes, add(inline, size_of::<OwnedExternalCharge>())?)?,
        )? > MAX_PROGRAM_BYTES
        {
            return Err(Error::Bounds);
        }
        let guard = root.charge_external(bytes).map_err(|_| Error::Bounds)?;
        // A same-name local moves the token out of its parameter immediately;
        // all subsequent refusal paths retire it before this new child lease.
        let directory_tail = directory_tail.map(|(tail, _)| tail);
        #[cfg(test)]
        if directory_tail.is_some() { observe_directory_debit(2, 64, controller, root); }
        original
            .prepay_compiler_metadata(controller, 64)
            .map_err(|_| Error::Bounds)?;
        root.budget()
            .admit_peak(root.budget().used_bytes())
            .map_err(|_| Error::Bounds)?;
        let payload = guard
            .try_build(|_| {
                // On every factory/metadata failure and unwind, partial handles
                // die before the token, then try_build's still-live lease.
                let mut stage = DirectoryPreparation { anchor: None, directory: None, tail: directory_tail };
                #[cfg(test)]
                if stage.tail.is_some() { DIRECTORY_FACTORY_PATH.with(|slot| *slot.borrow_mut() = None); }
                #[cfg(test)]
                if stage.tail.is_some() && compact_fault(CompactFault::DirectoryFactory).is_err() {
                    return Err(pllm_garble::shared_allocation::Error::Resource);
                }
                #[cfg(test)]
                FACTORIES.with(|n| n.set(n.get() + 1));
                stage.directory = Some(directory_factory(parent)
                    .map_err(|_| pllm_garble::shared_allocation::Error::Resource)?);
                let directory = stage.directory.as_ref().ok_or(pllm_garble::shared_allocation::Error::Resource)?;
                #[cfg(test)]
                if stage.tail.is_some() {
                    DIRECTORY_FACTORY_PATH.with(|slot| *slot.borrow_mut() = Some(directory.path().to_path_buf()));
                    if COMPACT_FAULT.with(|slot| slot.get()) == Some(CompactFault::PartialUnwind) {
                        panic!("directory partial factory test unwind");
                    }
                }
                #[cfg(test)]
                if stage.tail.is_some() && compact_fault(CompactFault::AnchorFactory).is_err() {
                    return Err(pllm_garble::shared_allocation::Error::Resource);
                }
                stage.anchor = Some(anchor_factory(directory.path())
                    .map_err(|_| pllm_garble::shared_allocation::Error::Resource)?);
                let anchor = stage.anchor.as_ref().ok_or(pllm_garble::shared_allocation::Error::Resource)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    let d = path_metadata(directory.path())
                        .map_err(|_| pllm_garble::shared_allocation::Error::Resource)?;
                    let a = anchor_metadata(anchor)
                        .map_err(|_| pllm_garble::shared_allocation::Error::Resource)?;
                    if !d.is_dir() || a.len() != 0 || d.dev() != a.dev() {
                        return Err(pllm_garble::shared_allocation::Error::Resource);
                    }
                    #[cfg(test)]
                    if stage.tail.is_some() && compact_fault(CompactFault::MetadataRefusal).is_err() {
                        return Err(pllm_garble::shared_allocation::Error::Resource);
                    }
                }
                #[cfg(not(unix))]
                {
                    return Err(pllm_garble::shared_allocation::Error::Resource);
                }
                Ok(DirectoryPayload {
                    anchor: stage.anchor.take().ok_or(pllm_garble::shared_allocation::Error::Resource)?,
                    directory: stage.directory.take().ok_or(pllm_garble::shared_allocation::Error::Resource)?,
                    directory_tail: stage.tail.take(),
                })
            })
            .map_err(|_| Error::Binding)?;
        if !std::ptr::eq(payload.budget(), original.budget()) {
            return Err(Error::Binding);
        }
        Ok(Arc::new(Self { payload: Some(payload), pending: None,
            source_sponsor: std::sync::OnceLock::new() }))
    }
    // Compiler-private and inactive. The caller prepays all checks, locking,
    // failed-install transport and cleanup before constructing this candidate.
    // Failure returns ownership intact; no charge/payload drops under a lock.
    pub(super) fn install_source_sponsor(
        &self, sponsor: SourceBackingSponsor,
    ) -> Result<(), (Error, SourceBackingSponsor)> {
        if let Some(pending) = &self.pending {
            return pending.install_source_sponsor(sponsor);
        }
        let Some(payload) = &self.payload else { return Err((Error::Binding, sponsor)); };
        if !sponsor.tail.is_prepaid() || !sponsor.charge.is_for(payload.budget()) {
            return Err((Error::Binding, sponsor));
        }
        self.source_sponsor.set(sponsor).map_err(|sponsor| (Error::Binding, sponsor))
    }
    pub(super) fn check_source_sponsor(&self, budget: &pllm_garble::shared_allocation::Budget) -> Result<(), Error> {
        self.check_budget(budget)?;
        if let Some(pending) = &self.pending { return pending.check_source_sponsor(budget); }
        let sponsor = self.source_sponsor.get().ok_or(Error::Binding)?;
        if !sponsor.tail.is_prepaid() || !sponsor.charge.is_for(budget) { return Err(Error::Binding); }
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn source_sponsor_for_tests(&self) -> Option<(u64, usize)> {
        if let Some(pending) = &self.pending {
            let state = pending.state.lock().unwrap();
            return state.source_sponsor.as_ref().map(|sponsor| (
                sponsor.tail.prepaid_work_for_tests(), sponsor.charge.charged_bytes(),
            ));
        }
        self.source_sponsor.get().map(|sponsor| (
            sponsor.tail.prepaid_work_for_tests(), sponsor.charge.charged_bytes(),
        ))
    }
    pub(in crate::replicated_decoder) fn check_budget(
        &self,
        budget: &pllm_garble::shared_allocation::Budget,
    ) -> Result<(), Error> {
        if let Some(pending) = &self.pending { return pending.check_budget(budget); }
        if !std::ptr::eq(self.payload.as_ref().ok_or(Error::Binding)?.budget(), budget) {
            return Err(Error::Binding);
        }
        Ok(())
    }
}
// Named items/adapter values are evaluated once at every reached map, including
// Ok. Only Err invokes FnOnce: incoming tuple/formal, one drop item/actual/formal,
// opaque destructor/unlock, unit return/receipt, enum construction/return/receipt.
// PoisonError owns the actual borrowed Raw guard; no state field is destroyed.
// Native-destructor unwind has caller cleanup instead of a normal enum return.
fn directory_io_error(error: std::io::Error) -> SnapshotDirectoryError {
    std::mem::drop(error);
    SnapshotDirectoryError::Io
}
fn raw_directory_poison_error<'a>(
    error: std::sync::PoisonError<std::sync::MutexGuard<'a, RawDirectoryState>>,
) -> SnapshotDirectoryError {
    std::mem::drop(error);
    SnapshotDirectoryError::Poisoned
}

/// Conditional arithmetic case, NEVER provenance for a trait object. Actual
/// construction/custody and last-directory ownership remain unresolved imports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) enum DirectoryLogicalCase {
    OwnedFallback,
    OwnedPendingRaw,
    DirectRaw,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct DirectoryInteriorLogicalQuote {
    pub(in crate::replicated_decoder) path: pllm_core::public_file::PublicFileLogicalWork,
    pub(in crate::replicated_decoder) check: pllm_core::public_file::PublicFileLogicalWork,
}

// This census partitions BEFORE summation: core owns the outer dynamic fat
// receiver/formal and returned/received trait result. A thin concrete receiver
// conversion is interior. Internal delegations retain both argument and result
// endpoints; no subtraction of separately computed nonlinear potentials.
#[derive(Default)]
struct DirectoryCensus { n: u64, b: usize, k: u64 }
impl DirectoryCensus {
    fn row<T>(&mut self, count: usize) -> Option<()> {
        self.n = self.n.checked_add(u64::try_from(count).ok()?)?;
        self.b = self.b.checked_add(count.checked_mul(size_of::<T>())?)?;
        Some(())
    }
    fn calls(&mut self, count: u64) -> Option<()> {
        self.k = self.k.checked_add(count)?;
        Some(())
    }
    fn quote(self) -> Option<pllm_core::public_file::PublicFileLogicalWork> {
        pllm_core::public_file::PublicFileLogicalWork::checked_source_union(self.n, self.k, self.b, 0)
    }
}
fn directory_drop_item<T>(c: &mut DirectoryCensus) -> Option<()> {
    fn item<F>(c: &mut DirectoryCensus, _: F) -> Option<()> { c.row::<F>(1) }
    item(c, std::mem::drop::<T>)?;
    c.row::<(T,)>(2)?;
    c.row::<()>(2)?;
    c.calls(1)?; // invocation, not destructor internals
    Some(())
}
fn directory_io_slots<F: FnOnce(std::io::Error) -> SnapshotDirectoryError>(
    c: &mut DirectoryCensus, _: F,
) -> Option<()> {
    c.row::<F>(1)?;
    c.row::<(Result<std::fs::Metadata,std::io::Error>,F)>(1)?;
    c.row::<(F,(std::io::Error,))>(1)?;
    c.row::<std::io::Error>(1)?;
    c.row::<SnapshotDirectoryError>(3)?;
    directory_drop_item::<std::io::Error>(c)?;
    c.row::<&mut std::io::Error>(1)?;
    c.calls(3)?; // map adapter, Err mapper dispatch, opaque native destructor
    Some(())
}
fn directory_poison_slots<F>(c: &mut DirectoryCensus, _: F) -> Option<()>
where F: for<'a> FnOnce(std::sync::PoisonError<std::sync::MutexGuard<'a,RawDirectoryState>>)
    -> SnapshotDirectoryError,
{
    // No guard or lock is constructed. The actual higher-ranked item retains
    // its borrowed guard type; 'static spells layout only, never runtime custody.
    type G<'a> = std::sync::MutexGuard<'a,RawDirectoryState>;
    c.row::<F>(1)?;
    c.row::<(std::sync::LockResult<G<'_>>,F)>(1)?;
    c.row::<(F,(std::sync::PoisonError<G<'_>>,))>(1)?;
    c.row::<std::sync::PoisonError<G<'_>>>(1)?;
    directory_drop_item::<std::sync::PoisonError<G<'_>>>(c)?;
    c.row::<&mut G<'_>>(1)?; // unlock contained guard, NOT state fields
    c.row::<SnapshotDirectoryError>(3)?;
    c.calls(3)?; // map adapter, Err dispatch, opaque unlock/destructor boundary
    Some(())
}

fn directory_raw_path(c: &mut DirectoryCensus) -> Option<()> {
    macro_rules! r { ($n:expr,$t:ty) => { c.row::<$t>($n)? }; }
    r!(2, (&RawSnapshotDirectory,));
    r!(1, &std::sync::OnceLock<PathBuf>);
    r!(2, (&std::sync::OnceLock<PathBuf>,)); r!(2, Option<&PathBuf>);
    r!(2, (Option<&PathBuf>,&str)); r!(1, &str); r!(2, &PathBuf);
    r!(2, (&PathBuf,)); r!(2, &Path); r!(2, &Path);
    r!(1, (&RawSnapshotDirectory,)); // unset lock: borrowed formal end only
    c.calls(3)?; // get, expect, as_path
    Some(())
}
fn directory_path(case: DirectoryLogicalCase) -> Option<pllm_core::public_file::PublicFileLogicalWork> {
    let mut c = DirectoryCensus::default();
    macro_rules! r { ($n:expr,$t:ty) => { c.row::<$t>($n)? }; }
    match case {
        DirectoryLogicalCase::DirectRaw => {
            r!(1, (&RawSnapshotDirectory,)); // concrete conversion, not fat boundary
            r!(1, (&RawSnapshotDirectory,)); // trait panic loan end
            c.calls(1)?; // trait -> inherent
            directory_raw_path(&mut c)?;
        }
        DirectoryLogicalCase::OwnedFallback | DirectoryLogicalCase::OwnedPendingRaw => {
            r!(1, (&OwnedSnapshotDirectory,)); // concrete conversion
            r!(2, (&OwnedSnapshotDirectory,)); // internal actual/formal
            r!(1, &Option<Arc<RawSnapshotDirectory>>);
            r!(1, bool); // pending pattern branch
            r!(2, (&OwnedSnapshotDirectory,)); // panic prefix borrowed ends
            r!(2, &Path); // inherent return/trait receipt, NOT outer result
            c.calls(1)?;
            if case == DirectoryLogicalCase::OwnedFallback {
                r!(2, (&Option<OwnedCharged<DirectoryPayload>>,));
                r!(2, Option<&OwnedCharged<DirectoryPayload>>);
                r!(2, (Option<&OwnedCharged<DirectoryPayload>>,&str)); r!(1, &str);
                r!(2, &OwnedCharged<DirectoryPayload>);
                r!(2, (&OwnedCharged<DirectoryPayload>,));
                r!(1, &DirectoryPayload); r!(2, &DirectoryPayload);
                r!(1, &tempfile::TempDir); r!(2, (&tempfile::TempDir,)); r!(2, &Path);
                r!(1, Option<&OwnedCharged<DirectoryPayload>>);
                c.calls(4)?; // as_ref, expect, payload body, TempDir path
            } else {
                r!(1, &Arc<RawSnapshotDirectory>);
                r!(2, (&Arc<RawSnapshotDirectory>,)); r!(2, &RawSnapshotDirectory);
                r!(1, &Arc<RawSnapshotDirectory>); // panic loan end
                c.calls(2)?; // Arc deref, Raw INHERENT call (no Raw trait wrapper)
                directory_raw_path(&mut c)?;
            }
        }
    }
    c.quote()
}

fn directory_raw_check(c: &mut DirectoryCensus) -> Option<()> {
    use std::{convert::Infallible, fs::Metadata, ops::ControlFlow};
    type E = SnapshotDirectoryError;
    type G<'a> = std::sync::MutexGuard<'a,RawDirectoryState>;
    macro_rules! r { ($n:expr,$t:ty) => { c.row::<$t>($n)? }; }
    r!(2, (&std::sync::Mutex<RawDirectoryState>,));
    r!(2, std::sync::LockResult<G<'_>>); r!(1, Result<G<'_>,E>);
    r!(1, ControlFlow<Result<Infallible,E>,G<'_>>); r!(1, Result<Infallible,E>);
    r!(1, G<'_>); r!(4, (&G<'_>,)); r!(4, &RawDirectoryState);
    r!(3, bool); r!(1, E); r!(1, Result<(),E>); // local Retired construction
    r!(1, Result<(),E>); // local Poisoned construction, outer transfer core-owned
    directory_poison_slots(c, raw_directory_poison_error)?;
    c.calls(5)?; // lock, Try branch/residual, two guard derefs
    #[cfg(unix)] {
        r!(2, (&G<'_>,)); r!(2, &RawDirectoryState);
        r!(2, (&Option<File>,)); r!(2, Option<&File>); r!(1, E);
        r!(1, Result<&File,E>); r!(1, ControlFlow<Result<Infallible,E>,&File>);
        r!(1, Result<Infallible,E>);
        r!(2, (&File,)); r!(2, Result<Metadata,std::io::Error>);
        r!(1, Result<Metadata,E>); r!(1, ControlFlow<Result<Infallible,E>,Metadata>);
        r!(1, Result<Infallible,E>);
        r!(1, Result<(),E>); r!(1, Result<(),E>); // Unavailable / Io constructions
        r!(1, Metadata); r!(3, u64); r!(2, (&Metadata,)); r!(1, bool); r!(1, E);
        r!(1, Result<(),E>); r!(1, Result<(),E>); // mismatch / Ok constructions
        r!(1, &mut Metadata);
        directory_io_slots(c, directory_io_error)?;
        c.calls(10)?; // guard deref/as_ref/ok_or/Try x2/metadata/Try x2/dev/metadata drop
    }
    #[cfg(not(unix))] {
        r!(1, pllm_core::public_file::FileBacking); r!(1, E); r!(1, Result<(),E>);
    }
    // Conservative exit union, not six observed unlocks. Guard stays live through
    // metadata mapper and retires AFTER initialized metadata on error/unwind.
    r!(6, &mut G<'_>); r!(12, ()); c.calls(6)?;
    Some(())
}
fn directory_check(case: DirectoryLogicalCase) -> Option<pllm_core::public_file::PublicFileLogicalWork> {
    use std::{convert::Infallible, fs::Metadata, ops::ControlFlow};
    type E = SnapshotDirectoryError;
    type B = pllm_core::public_file::FileBacking;
    let mut c = DirectoryCensus::default();
    macro_rules! r { ($n:expr,$t:ty) => { c.row::<$t>($n)? }; }
    if case == DirectoryLogicalCase::DirectRaw {
        r!(1, (&RawSnapshotDirectory,B)); // concrete conversion only
        directory_raw_check(&mut c)?;
    } else {
        r!(1, (&OwnedSnapshotDirectory,B)); // concrete conversion only
        r!(1, &Option<Arc<RawSnapshotDirectory>>); r!(1, bool);
        if case == DirectoryLogicalCase::OwnedPendingRaw {
            r!(1, &Arc<RawSnapshotDirectory>);
            r!(2, (&Arc<RawSnapshotDirectory>,)); r!(2, &RawSnapshotDirectory);
            r!(2, (&RawSnapshotDirectory,B)); // internal actual AND formal
            r!(2, Result<(),E>); // internal Raw return AND Owned receipt
            c.calls(2)?; // Arc deref, internal Raw check dispatch
            directory_raw_check(&mut c)?;
        } else {
            #[cfg(unix)] {
                r!(2, (&Option<OwnedCharged<DirectoryPayload>>,));
                r!(2, Option<&OwnedCharged<DirectoryPayload>>); r!(1, E);
                r!(1, Result<&OwnedCharged<DirectoryPayload>,E>);
                r!(1, ControlFlow<Result<Infallible,E>,&OwnedCharged<DirectoryPayload>>);
                r!(1, Result<Infallible,E>);
                r!(2, (&OwnedCharged<DirectoryPayload>,)); r!(2, &DirectoryPayload);
                r!(1, &DirectoryPayload); // actual local payload() field borrow
                r!(2, (&File,)); r!(2, Result<Metadata,std::io::Error>);
                r!(1, Result<Metadata,E>); r!(1, ControlFlow<Result<Infallible,E>,Metadata>);
                r!(1, Result<Infallible,E>); r!(1, Metadata);
                r!(3, u64); r!(2, (&Metadata,)); r!(1, bool); r!(1, E);
                r!(4, Result<(),E>); // local absent/Io/mismatch/Ok, NOT outer transfers
                r!(1, &mut Metadata);
                directory_io_slots(&mut c, directory_io_error)?;
                c.calls(10)?; // as_ref/ok_or/Try x2/payload/metadata/Try x2/dev/drop
            }
            #[cfg(not(unix))] { r!(1, B); r!(1, E); r!(1, Result<(),E>); }
        }
    }
    c.quote()
}

/// Query has no owner receiver, path inspection, lock or filesystem side effect.
/// Caller sponsors query/witness/composition. Selection alone cannot discharge
/// ActualDirectoryBody, LastDirectoryArc or predecessor custody/debit imports.
pub(in crate::replicated_decoder) fn directory_interior_logical_quote_v1(
    case: DirectoryLogicalCase,
) -> Option<DirectoryInteriorLogicalQuote> {
    Some(DirectoryInteriorLogicalQuote { path: directory_path(case)?, check: directory_check(case)? })
}

// Owned local census: (&Self,FileBacking) actual/formal; pending Option borrow,
// Some binding/delegation actual/result/return OR payload as_ref/ok_or/Result/
// ControlFlow/residual/borrow; payload()/anchor borrow; metadata native return/
// map receiver/item/adapter/error tuple/drop/mapped Result/?/binding; dev scalar,
// comparison/Err OR Ok; non-Unix borrowed file/Unsupported. Metadata/error
// retirement and arbitrary retained-owner drop are opaque native boundaries.
macro_rules! emit_owned_check {
    ($name:ident, $self:ident, $file:ident, $pending:ident, $anchor:ident,
     $error:ty, $delegate:ident, $unavailable:expr, $mapper:expr,
     $mismatch:expr, $unsupported:expr) => {
    fn $name(&$self, $file: pllm_core::public_file::FileBacking) -> Result<(), $error> {
        if let Some($pending) = &$self.pending { return $pending.$delegate($file); }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let $anchor = $self
                .payload
                .as_ref().ok_or($unavailable)?
                .payload()
                .anchor
                .metadata()
                .map_err($mapper)?;
            if $file.device != $anchor.dev() {
                return Err($mismatch);
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = $file;
            Err($unsupported)
        }
    }
    };
}
impl SnapshotDirectory for OwnedSnapshotDirectory {
    fn path(&self) -> &Path {
        Self::path(self)
    }
    emit_owned_check!(check_file, self, file, pending, anchor, String, check_file,
        "directory unavailable", |e| e.to_string(),
        "snapshot filesystem differs from retained anchor".into(),
        "snapshot filesystem identity unsupported".into());
    emit_owned_check!(check_file_typed, self, file, pending, anchor, SnapshotDirectoryError,
        check_file_typed, SnapshotDirectoryError::Unavailable, directory_io_error,
        SnapshotDirectoryError::DeviceMismatch, SnapshotDirectoryError::Unsupported);
}

/// Shared two-phase location. This object is adopted before its first factory;
/// every partial factory result stays here until explicit fallible retirement.
/// Legacy OwnedSnapshotDirectory/drop behavior above is deliberately unchanged.
pub(in crate::replicated_decoder) struct RawSnapshotDirectory {
    path: std::sync::OnceLock<PathBuf>,
    state: std::sync::Mutex<RawDirectoryState>,
    charge: OwnedExternalCharge,
}
struct RawDirectoryState {
    anchor: Option<File>,
    directory: Option<tempfile::TempDir>,
    // Explicit retention, not TempDir::drop or a fabricated cleanup receipt.
    // Broken only after successful nonrecursive removal. A lost caller handle
    // cannot turn a failed retire into recursive cleanup/refund.
    retained: Option<Arc<RawSnapshotDirectory>>,
    attempted: bool,
    retire_attempted: bool,
    retired: bool,
    // A third-party factory error cannot prove that no directory was created.
    // No returned handle/path means uncertainty, NOT a live-directory claim.
    acquisition_unknown: bool,
    // Anchor/TempDir/intentional retention precede PUBLIC cover retirement;
    // the independent directory-only token follows that existing sponsor slot.
    source_sponsor: Option<SourceBackingSponsor>,
    // Installed before Arc publication/acquisition/self-retention. Failed or
    // unknown acquisition keeps this exact token with its existing state.
    directory_tail: Option<DirectoryTail>,
}
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::replicated_decoder) enum CompactFault {
    Before, Opaque, Directory, Anchor, Metadata, Remove,
    DirectoryFactory, AnchorFactory, MetadataRefusal, PartialUnwind,
}
#[cfg(test)]
thread_local! {
    static COMPACT_FAULT: std::cell::Cell<Option<CompactFault>> = const { std::cell::Cell::new(None) };
}
#[cfg(test)]
pub(in crate::replicated_decoder) fn set_compact_fault(fault: Option<CompactFault>) {
    COMPACT_FAULT.with(|slot| slot.set(fault));
}
#[cfg(test)]
fn compact_fault(point: CompactFault) -> Result<(), Error> {
    if COMPACT_FAULT.with(|slot| slot.get()) == Some(point) { Err(Error::Binding) } else { Ok(()) }
}
impl RawSnapshotDirectory {
    fn install_source_sponsor(&self, sponsor: SourceBackingSponsor) -> Result<(), (Error, SourceBackingSponsor)> {
        if !sponsor.tail.is_prepaid() || !sponsor.charge.is_for(self.charge.budget()) {
            return Err((Error::Binding, sponsor));
        }
        let mut state = match self.state.lock() {
            Ok(state) => state,
            Err(_) => return Err((Error::Binding, sponsor)),
        };
        if !state.attempted || state.retired || state.retire_attempted
            || state.acquisition_unknown || state.anchor.is_none()
            || state.directory.is_none() || state.source_sponsor.is_some() {
            return Err((Error::Binding, sponsor));
        }
        state.source_sponsor = Some(sponsor);
        Ok(())
    }
    fn check_source_sponsor(&self, budget: &pllm_garble::shared_allocation::Budget) -> Result<(), Error> {
        self.check_budget(budget)?;
        let state = self.state.lock().map_err(|_| Error::Binding)?;
        let sponsor = state.source_sponsor.as_ref().ok_or(Error::Binding)?;
        if state.retired || state.retire_attempted || !sponsor.tail.is_prepaid()
            || !sponsor.charge.is_for(budget) { return Err(Error::Binding); }
        Ok(())
    }
    pub(in crate::replicated_decoder) fn prepare(
        original: &OriginalSourcePlan, controller: &OwnedExternalCharge, root: &OwnedBudget,
    ) -> Result<Arc<Self>, Error> {
        Self::prepare_mode(original, controller, root, false)
    }
    fn prepare_mode(
        original: &OriginalSourcePlan, controller: &OwnedExternalCharge, root: &OwnedBudget,
        wrapped: bool,
    ) -> Result<Arc<Self>, Error> {
        Self::prepare_with_tail(original, controller, root, wrapped, None)
    }
    fn prepare_with_tail(
        original: &OriginalSourcePlan, controller: &OwnedExternalCharge, root: &OwnedBudget,
        wrapped: bool, directory_tail: Option<(DirectoryTail, usize)>,
    ) -> Result<Arc<Self>, Error> {
        if !std::ptr::eq(root.budget(), original.budget()) || !controller.is_for(root.budget()) {
            return Err(Error::Binding);
        }
        // quote() already includes the directory wrapper and one Arc control.
        // Compact wraps the shared pending location: pay its second Arc too,
        // on this SAME original ledger, without changing any admission ceiling.
        let (raw_layout, _) = Layout::new::<[AtomicUsize; 2]>()
            .extend(Layout::new::<Self>()).map_err(|_| Error::Bounds)?;
        let raw_bytes = if wrapped { raw_layout.pad_to_align().size() } else { size_of::<Self>() };
        let bytes = add(add(OwnedSnapshotDirectory::quote()?, raw_bytes)?,
            directory_tail.as_ref().map_or(0, |(_, bytes)| *bytes))?;
        let phase_bytes = if directory_tail.is_some() { add(bytes, size_of::<OwnedExternalCharge>())? } else { bytes };
        if add(root.budget().used_bytes(), phase_bytes)? > MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
        #[cfg(test)]
        if directory_tail.is_some() { observe_directory_debit(2, 64, controller, root); }
        original.prepay_compiler_metadata(controller, 64).map_err(|_| Error::Bounds)?;
        let charge = root.charge_external(bytes).map_err(|_| Error::Bounds)?;
        Ok(Arc::new(Self { path: std::sync::OnceLock::new(),
            state: std::sync::Mutex::new(RawDirectoryState {
                anchor: None, directory: None, retained: None, attempted: false,
                retire_attempted: false, retired: false, acquisition_unknown: false,
                source_sponsor: None,
                directory_tail: directory_tail.map(|(tail, _)| tail),
            }), charge }))
    }
    pub(in crate::replicated_decoder) fn parent_device() -> Result<u64, Error> {
        #[cfg(unix)] {
            use std::os::unix::fs::MetadataExt;
            let metadata = path_metadata(parent()?)?;
            if !metadata.is_dir() { return Err(Error::Binding); }
            Ok(metadata.dev())
        }
        #[cfg(not(unix))] { Err(Error::Binding) }
    }
    pub(in crate::replicated_decoder) fn start(self: &Arc<Self>, device: u64) -> Result<(), Error> {
        self.start_mode(device, false)
    }
    fn start_mode(self: &Arc<Self>, device: u64, compact: bool) -> Result<(), Error> {
        let mut state = self.state.lock().map_err(|_| Error::Binding)?;
        if state.attempted || state.retired { return Err(Error::Retired); }
        state.attempted = true;
        state.retained = Some(Arc::clone(self));
        if Self::parent_device()? != device { return Err(Error::Binding); }
        #[cfg(test)]
        if compact { compact_fault(CompactFault::Before)?; }
        #[cfg(test)] FACTORIES.with(|n| n.set(n.get() + 1));
        // Store the directory BEFORE path-copy/anchor/fstat, so errors cannot
        // accidentally turn TempDir::drop into a retirement proof.
        state.acquisition_unknown = compact;
        #[cfg(test)]
        if compact { compact_fault(CompactFault::Opaque)?; }
        #[cfg(test)]
        if compact { compact_fault(CompactFault::DirectoryFactory)?; }
        state.directory = Some(directory_factory(parent()?)?);
        state.acquisition_unknown = false;
        let directory = state.directory.as_ref().ok_or(Error::Binding)?;
        self.path.set(directory.path().to_path_buf()).map_err(|_| Error::Binding)?;
        #[cfg(test)]
        if compact { compact_fault(CompactFault::Directory)?; }
        #[cfg(test)]
        if compact { compact_fault(CompactFault::AnchorFactory)?; }
        state.anchor = Some(anchor_factory(self.path())?);
        #[cfg(test)]
        if compact { compact_fault(CompactFault::Anchor)?; }
        #[cfg(unix)] {
            use std::os::unix::fs::MetadataExt;
            let anchor = anchor_metadata(state.anchor.as_ref().ok_or(Error::Binding)?)?;
            if anchor.dev() != device || anchor.len() != 0 { return Err(Error::Binding); }
            if compact {
                let directory = path_metadata(self.path())?;
                if !directory.is_dir() || directory.dev() != anchor.dev() { return Err(Error::Binding); }
            }
        }
        #[cfg(test)]
        if compact { compact_fault(CompactFault::Metadata)?; }
        #[cfg(test)]
        if compact { compact_fault(CompactFault::MetadataRefusal)?; }
        Ok(())
    }
    pub(in crate::replicated_decoder) fn retire(&self) -> Result<(), Error> {
        let mut state = self.state.lock().map_err(|_| Error::Binding)?;
        if state.retired { return Ok(()); }
        if state.retire_attempted { return Err(Error::Retired); }
        state.retire_attempted = true;
        if state.acquisition_unknown { return Err(Error::Binding); }
        if let Some(directory) = state.directory.as_ref() {
            // A successful explicit syscall is proof; Drop is not. Failed
            // removal leaves the exact directory object and charge retained.
            #[cfg(test)] compact_fault(CompactFault::Remove)?;
            remove_directory(directory.path())?;
        }
        if let Some(directory) = state.directory.take() { let _ = directory.keep(); }
        // Keep anchor on every remove_dir failure. Its disappearance alone is
        // never a filesystem retirement certificate.
        let anchor = state.anchor.take();
        state.retired = true;
        let retained = state.retained.take();
        drop(state);
        drop(anchor);
        drop(retained);
        Ok(())
    }
    fn path(&self) -> &Path { self.path.get().expect("raw snapshot started").as_path() }
    pub(in crate::replicated_decoder) fn check_budget(&self, budget: &pllm_garble::shared_allocation::Budget) -> Result<(), Error> {
        if !self.charge.is_for(budget) { return Err(Error::Binding); }
        Ok(())
    }
    #[cfg(test)]
    pub(in crate::replicated_decoder) fn retention_for_tests(&self) -> (bool, bool, bool) {
        let state = self.state.lock().unwrap();
        (state.anchor.is_some(), state.directory.is_some(), state.retire_attempted)
    }
    #[cfg(test)]
    pub(in crate::replicated_decoder) fn acquisition_unknown_for_tests(&self) -> bool {
        self.state.lock().unwrap().acquisition_unknown
    }
}
// Raw census: (&Self,FileBacking), lock receiver/raw LockResult/map receiver,
// poison item/adapter/FnOnce self/(PoisonError<MutexGuard<RawDirectoryState>>,),
// helper formal/drop actual/formal/unit receipt/Poisoned/return receipt; mapped
// Result/ControlFlow/residual/guard binding; retired OR retire_attempted reads,
// refusal; anchor Option/as_ref/ok_or/Result/ControlFlow/residual/borrow;
// metadata receiver/native Result/map item/adapter/(io::Error,)/drop/enum return,
// mapped Result/ControlFlow/residual/Metadata binding; device/dev/comparison,
// mismatch OR Ok OR non-Unix Unsupported. Guard released on each initialized
// exit/unwind; poison drops guard, never state fields. Lock/unlock, metadata,
// native error destructor and state-owner cleanup remain opaque endpoints.
macro_rules! emit_raw_check {
    ($name:ident, $self:ident, $file:ident, $state:ident, $anchor:ident,
     $error:ty, $poison:expr, $retired:expr, $unavailable:expr,
     $mapper:expr, $mismatch:expr, $unsupported:expr) => {
    fn $name(&$self, $file: pllm_core::public_file::FileBacking) -> Result<(), $error> {
        let $state = $self.state.lock().map_err($poison)?;
        if $state.retired || $state.retire_attempted { return Err($retired); }
        #[cfg(unix)] {
            use std::os::unix::fs::MetadataExt;
            let $anchor = $state.anchor.as_ref().ok_or($unavailable)?
                .metadata().map_err($mapper)?;
            if $file.device != $anchor.dev() { return Err($mismatch); }
            Ok(())
        }
        #[cfg(not(unix))] { let _ = $file; Err($unsupported) }
    }
    };
}
impl SnapshotDirectory for RawSnapshotDirectory {
    fn path(&self) -> &Path { Self::path(self) }
    emit_raw_check!(check_file, self, file, state, anchor, String,
        |_| "raw directory poisoned", "raw directory retired".into(), "raw directory not started",
        |e| e.to_string(), "raw snapshot device differs".into(), "raw filesystem unsupported".into());
    emit_raw_check!(check_file_typed, self, file, state, anchor, SnapshotDirectoryError,
        raw_directory_poison_error, SnapshotDirectoryError::Retired, SnapshotDirectoryError::Unavailable,
        directory_io_error, SnapshotDirectoryError::DeviceMismatch, SnapshotDirectoryError::Unsupported);
}

#[cfg(test)]
#[path = "source_snapshot_directory_typed_tests.rs"]
mod typed_tests;
