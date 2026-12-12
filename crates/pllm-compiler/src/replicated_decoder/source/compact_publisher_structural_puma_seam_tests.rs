//! Observation of the existing consuming transfer only. No new backing adoption,
//! scanner authority, authenticated-entry funding, or successful lowering claim.
use super::*;
use crate::replicated_decoder::program::source_entry::ingress::collected_header_probe::{self, Step};
use crate::replicated_decoder::program::source_entry::{
    CollectedReplay, CollectedReplayCheckpoint, CollectedReplayRows, take_collected_replay_retirement,
};
use crate::replicated_decoder::public_source::{InstalledRowPath, InstalledTypedWriterFrame, PublicSourceImport};
use crate::replicated_decoder::sdk::SourceRequestImport;
use crate::replicated_decoder::source::fixed_lane_visits_for_tests;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::replicated_decoder::program::source_entry::ingress::seal_resize_probe;
use crate::original_source::authenticated_entry_witness::{native_plan_snapshot, Snapshot as ManifestHeaderSnapshot};

// Test-only reservation phase pilot, not a quote or an all-path funding claim.
// All installed collection/work operands and the later stored M stay unchanged.
thread_local! {
    // None is the unchanged ordinary route. Some(false) observes its full-M
    // comparator; only Some(true) substitutes zero at ordinary collect.
    static MANIFEST_RESERVATION: Cell<Option<bool>> = const { Cell::new(None) };
    static MANIFEST_COLLECT: RefCell<Option<(usize, ManifestHeaderSnapshot, seal_resize_probe::Scope)>> = const { RefCell::new(None) };
}

struct ManifestReservationScope;
impl ManifestReservationScope {
    fn arm(deferred: bool) -> Self {
        assert!(collected_header_probe::step().is_none(), "no candidate-header route");
        MANIFEST_RESERVATION.with(|slot| assert!(slot.replace(Some(deferred)).is_none()));
        Self
    }

    fn collect_trace(&self) -> (usize, ManifestHeaderSnapshot, seal_resize_probe::Trace) {
        MANIFEST_COLLECT.with(|slot| {
            let (manifest, original, scope) = slot.borrow_mut().take().expect("ordinary collect observed");
            let trace = scope.trace();
            for event in trace.events[..trace.len].iter().flatten() {
                assert!(event.same_original_as(&original), "same genuine original root and work ledger");
            }
            (manifest, original, trace)
        })
    }
}
impl Drop for ManifestReservationScope {
    fn drop(&mut self) {
        MANIFEST_COLLECT.with(|slot| { slot.borrow_mut().take(); });
        MANIFEST_RESERVATION.with(|slot| slot.set(None));
    }
}

pub(in super::super) fn manifest_reservation_operand(installed: usize) -> usize {
    if MANIFEST_RESERVATION.with(|slot| slot.get()) == Some(true) { 0 } else { installed }
}

pub(in super::super) fn before_manifest_reservation_collect(header: &SourceHeaderEntry, installed: usize) {
    if MANIFEST_RESERVATION.with(|slot| slot.get()).is_none() { return; }
    assert!(header.manifest().tensors.is_empty() && header.manifest().norms.is_empty());
    assert!(collected_header_probe::step().is_none());
    assert!(!crate::replicated_decoder::program::source_entry::ingress::handoff_tests::real_fixture_matches(
        header.original().budget(),
    ), "mutation-capable collector observer must remain disabled");
    let scope = seal_resize_probe::arm(header.original().budget() as *const _ as usize);
    let original = native_plan_snapshot(header.original());
    MANIFEST_COLLECT.with(|slot| assert!(slot.replace(Some((installed, original, scope))).is_none()));
}

fn manifest_reservation_publisher() -> Result<Publisher, String> {
    let (config, _, _) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    Publisher::prepare_compact_source_request(&experiment(), &config, 4, 2, [2; 32], [3; 32])
}

fn manifest_collect_events(trace: &seal_resize_probe::Trace) -> [seal_resize_probe::Event; 7] {
    use seal_resize_probe::Point::*;
    let points = [BeforeDebit, BeforeManifest, AfterManifest, BeforeCollection,
        AfterCollection, BeforePeak, AfterPeak];
    assert!(!trace.overflow);
    assert_eq!(trace.len, points.len());
    std::array::from_fn(|index| {
        let event = trace.events[index].unwrap();
        assert_eq!(event.point, points[index]);
        assert!(event.same_root);
        assert_eq!(event.root, trace.events[0].unwrap().root);
        event
    })
}

#[test]
fn structural_puma_manifest_reservation_constructor_and_ordinary_append() {
    use seal_resize_probe::Point::*;
    let construct = |deferred| {
        let scope = ManifestReservationScope::arm(deferred);
        let publisher = manifest_reservation_publisher()
            .expect("genuine ordinary tiny constructor, no candidate or mutation-capable observer");
        let (installed, original, trace) = scope.collect_trace();
        let events = manifest_collect_events(&trace);
        assert!(owner(&publisher).manifest().tensors.is_empty());
        assert!(owner(&publisher).manifest().norms.is_empty());
        let (actual_original, [_, manifest, collection]) = owner(&publisher).seal_census_parts_for_test();
        assert!(events[6].same_original_as(&native_plan_snapshot(actual_original)));
        assert_eq!(manifest.payload_bytes(), events[6].payload[0]);
        assert_eq!(collection.payload_bytes(), events[6].payload[1]);
        assert!(std::ptr::eq(actual_original.budget(), owner(&publisher).payload().unwrap().root.budget()));
        assert!(!crate::replicated_decoder::program::source_entry::ingress::handoff_tests::real_fixture_matches(
            actual_original.budget(),
        ));
        (publisher, installed, original, events)
    };
    let (full, installed, _, full_events) = construct(false);
    let (pilot, pilot_installed, original, pilot_events) = construct(true);
    assert_eq!(installed, pilot_installed);
    let retained = pilot_events[0].payload[0];
    let delta = installed.checked_sub(retained).unwrap();
    assert!(delta > 0);
    assert_eq!(full_events[0].payload, pilot_events[0].payload);
    assert_eq!(full_events[6].payload[0], installed);
    assert_eq!(pilot_events[6].payload[0], retained);
    assert_eq!(full_events[6].charged[0].checked_sub(pilot_events[6].charged[0]), Some(delta));
    assert_eq!(full_events[6].used.checked_sub(pilot_events[6].used), Some(delta));
    assert_eq!(full_events[0].requested.checked_sub(pilot_events[0].requested), Some(delta));
    for index in 0..7 {
        assert_eq!(full_events[index].payload[1], pilot_events[index].payload[1]);
        assert_eq!(full_events[index].charged[1], pilot_events[index].charged[1]);
        assert_eq!(full_events[index].visits, pilot_events[index].visits);
        assert_eq!(full_events[index].ledger, pilot_events[index].ledger);
    }
    assert_eq!(pilot_events[6].ledger.0.checked_sub(pilot_events[0].ledger.0),
        Some(pilot_events[0].visits));
    let mut full_append = None;
    retire_after(full, |publisher| {
        publisher.compact_start().unwrap();
        let (key, shape) = publisher.shapes()[0].clone();
        let bytes = 0.0f32.to_le_bytes().repeat(shape.iter().product());
        let root = owner(publisher).payload().unwrap().root.budget() as *const _ as usize;
        let probe = seal_resize_probe::arm(root);
        publisher.append_compact_typed(&key, 0, &bytes).unwrap();
        let trace = probe.trace();
        assert!(!trace.overflow);
        assert_eq!(trace.len, 9);
        full_append = Some(trace);
    });
    retire_after(pilot, |publisher| {
        let compact = publisher.compact.as_deref().unwrap();
        assert_eq!(compact.manifest_bytes, installed, "stored M is never changed");
        publisher.compact_start().unwrap();
        let (key, shape) = publisher.shapes()[0].clone();
        let bytes = 0.0f32.to_le_bytes().repeat(shape.iter().product());
        let root = owner(publisher).payload().unwrap().root.budget() as *const _ as usize;
        assert_eq!(root, pilot_events[0].root);
        let probe = seal_resize_probe::arm(root);
        publisher.append_compact_typed(&key, 0, &bytes).unwrap();
        let trace = probe.trace();
        assert!(!trace.overflow);
        assert_eq!(trace.len, 9);
        assert_eq!(trace.events[0].unwrap().payload[0], retained);
        for index in 2..9 {
            let event = trace.events[index].unwrap();
            assert_eq!(event.payload[0], installed, "M restored before apply");
            assert_eq!(event.root, root);
            assert!(event.same_root);
        }
        assert_eq!(trace.events[7].unwrap().point, Callback);
        assert_eq!(trace.events[8].unwrap().point, CallbackReturned);
        let full_append = full_append.unwrap();
        for index in 0..9 {
            let event = trace.events[index].unwrap();
            let comparator = full_append.events[index].unwrap();
            assert!(event.same_original_as(&original));
            assert_eq!(event.visits, comparator.visits);
            assert_eq!(event.ledger, comparator.ledger);
            assert_eq!(event.payload[1], comparator.payload[1]);
            assert_eq!(event.charged[1], comparator.charged[1]);
        }
        assert!(!owner(publisher).manifest().tensors.is_empty());
    });
}

#[test]
fn structural_puma_manifest_reservation_one_short_refuses_before_first_frame_apply() {
    use seal_resize_probe::Point::CapacityRefused;

    let scope = ManifestReservationScope::arm(true);
    let publisher = manifest_reservation_publisher().expect("genuine ordinary tiny constructor");
    let (installed, original, trace) = scope.collect_trace();
    let events = manifest_collect_events(&trace);
    let retained = events[6].payload[0];
    let delta = installed.checked_sub(retained).unwrap();
    assert!(delta > 0);
    retire_after(publisher, |publisher| {
        publisher.compact_start().unwrap();
        let (key, shape) = publisher.shapes()[0].clone();
        let bytes = 0.0f32.to_le_bytes().repeat(shape.iter().product());
        let state = owner(publisher).payload().unwrap();
        assert!(publisher.compact.as_deref().unwrap().collection_bytes <= events[6].payload[1],
            "isolate manifest growth: no collection growth on this first append");
        assert_eq!((state.cursor, state.offset), (0, 0));
        assert!(state.snapshots.is_empty());
        assert!(owner(publisher).manifest().tensors.is_empty());
        assert!(owner(publisher).manifest().norms.is_empty());
        // This is genuine same-budget pressure, not source sponsorship, a
        // replaced charge/root, or a limit change. Its own control is charged.
        let observer = state.root.try_clone().unwrap();
        let budget = observer.budget();
        let root = budget as *const _ as usize;
        assert_eq!(root, events[0].root);
        let mut pressure = observer.charge_external(0).unwrap();
        let target = MAX_PROGRAM_BYTES.checked_add(1).unwrap();
        pressure.resize_payload(target.checked_sub(budget.used_bytes().checked_add(delta).unwrap()).unwrap())
            .unwrap();
        let used = budget.used_bytes();
        let peak = budget.admitted_peak_bytes();
        assert_eq!(used.checked_add(delta), Some(target));
        let (actual_original, _) = owner(publisher).seal_census_parts_for_test();
        let ledger = actual_original.observe_append_ledger_for_test();
        let before = ledger.snapshot().unwrap();
        let probe = seal_resize_probe::arm(root);
        assert_eq!(publisher.append_compact_typed(&key, 0, &bytes), Err(Error::Bounds));
        let trace = probe.trace();
        assert!(!trace.overflow);
        assert_eq!(trace.len, 1, "no debit, resize, first-frame apply or callback");
        let refused = trace.events[0].unwrap();
        assert_eq!(refused.point, CapacityRefused);
        assert!(refused.same_root && refused.root == root);
        assert!(refused.same_original_as(&original));
        assert_eq!(refused.used, used);
        assert_eq!(refused.requested, target);
        assert_eq!(refused.payload, events[6].payload);
        assert_eq!(refused.charged, events[6].charged);
        assert_eq!(refused.ledger, before);
        assert_eq!(ledger.snapshot().unwrap(), before, "no work debit on capacity refusal");
        assert_eq!(budget.admitted_peak_bytes(), peak);
        assert!(owner(publisher).payload().is_err(), "ordinary failed attempt retires payload");
        assert!(owner(publisher).manifest().tensors.is_empty());
        assert!(owner(publisher).manifest().norms.is_empty());
        // Keep genuine pressure alive through the failed attempt observation.
        drop(pressure);
    });
}

#[cfg(unix)]
#[path = "compact_publisher_raw_read_debit_tests.rs"]
pub(in super::super) mod raw_read_debit;

#[path = "compact_publisher_snapshot_retirement_quote_tests.rs"]
mod snapshot_retirement_quote_tests;

#[path = "compact_publisher_i64le_tests.rs"]
pub(in super::super) mod i64le;

#[derive(Debug, PartialEq, Eq)]
struct FileFact {
    #[cfg(unix)]
    backing: (u64, u64),
    digest: [u8; 32],
    bytes: Vec<u8>,
}

impl FileFact {
    fn capture(file: &PublicFile) -> Self {
        assert!(file.size() <= ((CHUNK + 260) * 8) as u64, "bounded tiny snapshot only");
        let mut bytes = vec![0; usize::try_from(file.size()).unwrap()];
        file.read(0, &mut bytes).unwrap();
        #[cfg(unix)]
        let backing = file.backing().unwrap().expect("Unix fixture requires physical file identity");
        Self {
            #[cfg(unix)]
            backing: (backing.device, backing.file),
            digest: file.digest(),
            bytes,
        }
    }

    fn check(&self, file: &PublicFile) {
        let actual = Self::capture(file);
        // Identifiers are compared only while original snapshots remain live,
        // never after close when the filesystem may reuse them. No Arc claim.
        #[cfg(unix)]
        assert_eq!(self.backing, actual.backing);
        assert_eq!(self.digest, actual.digest);
        assert_eq!(self.bytes, actual.bytes);
    }
}

fn legacy_raw(raw: &RawSnapshot) -> &PublicFile {
    #[cfg(all(test, unix))]
    let RawSnapshot::Legacy(raw) = raw else { panic!("expected ordinary raw snapshot"); };
    raw
}

#[derive(Debug, PartialEq, Eq)]
struct PairFact {
    key: String,
    key_heap: usize,
    shape_heap: usize,
    raw: FileFact,
    encoded: FileFact,
}

#[derive(Debug, PartialEq, Eq)]
struct Witness {
    root: usize,
    directory: usize,
    shapes: usize,
    snapshots: (usize, usize, usize),
    pairs: Vec<PairFact>,
    next: usize,
}

impl Witness {
    fn capture(owner: &SourceCollector<Collection>) -> Self {
        let state = owner.payload().unwrap();
        assert!((1..=32).contains(&state.shapes.len()), "bounded tiny fixture only");
        let directory: Arc<dyn pllm_core::public_file::SnapshotDirectory> = owner.directory().clone();
        assert!(Arc::ptr_eq(&directory, &state.directory));
        assert_eq!((state.cursor, state.offset), (state.shapes.len(), 0));
        assert_eq!(state.snapshots.len(), state.shapes.len());
        let pairs = state.shapes.iter().zip(&state.snapshots).map(|((key, shape), snapshot)| {
            let tensor = &owner.manifest().tensors[key];
            assert_eq!(tensor.shape, *shape);
            assert_eq!(tensor.digest, snapshot.encoded.digest());
            if !state.gamma_keys.contains(key) { assert!(tensor.public_q18.is_none()); }
            PairFact {
                key: key.clone(), key_heap: key.as_ptr() as usize, shape_heap: shape.as_ptr() as usize,
                raw: FileFact::capture(legacy_raw(&snapshot.raw)),
                encoded: FileFact::capture(legacy_encoded(&snapshot.encoded)),
            }
        }).collect();
        Self {
            root: state.root.budget() as *const _ as usize,
            directory: Arc::as_ptr(&state.directory) as *const () as usize,
            shapes: state.shapes.as_ptr() as usize,
            snapshots: (state.snapshots.as_ptr() as usize, state.snapshots.len(), state.snapshots.capacity()),
            pairs, next: 0,
        }
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Rc<RefCell<Witness>>>> = const { RefCell::new(None) };
    static TWO_OFFSET_REPLAY: Cell<Option<TwoOffsetReplay>> = const { Cell::new(None) };
    static CONTAINED_SELECTOR: Cell<Option<CollectedReplayRows>> = const { Cell::new(None) };
    static INSTALLED: RefCell<Option<InstalledWitness>> = const { RefCell::new(None) };
}

struct Scope;
impl Scope {
    fn arm(witness: &Rc<RefCell<Witness>>) -> Self {
        ACTIVE.with(|slot| {
            let mut slot = slot.borrow_mut();
            assert!(slot.is_none());
            *slot = Some(Rc::clone(witness));
        });
        Self
    }
}
impl Drop for Scope {
    fn drop(&mut self) { ACTIVE.with(|slot| { slot.borrow_mut().take(); }); }
}

pub(in crate::replicated_decoder::source::compact_publisher) const Q_WEIGHT: &str =
    "model.layers.0.self_attn.q_proj.weight";
const Q_BIAS: &str = "model.layers.0.self_attn.q_proj.bias";

#[derive(Clone, Copy)]
pub(in crate::replicated_decoder::source::compact_publisher) enum QFixture { SignedZero, AlternatingZero(bool), NonzeroCarry }

impl QFixture {
    fn raw(self, index: usize) -> f32 {
        match (self, index) {
            (Self::SignedZero, 0..=4095) => 0.0,
            (Self::SignedZero, _) => -0.0,
            (Self::AlternatingZero(invert), i) => {
                f32::from_bits(u32::from(((i % 2) != 0) ^ invert) << 31)
            }
            (Self::NonzeroCarry, 1) => -1.0 / ONE as f32,
            (Self::NonzeroCarry, 0..=4095) => 1.0 / ONE as f32,
            (Self::NonzeroCarry, CHUNK) => -128.0 / ONE as f32,
            (Self::NonzeroCarry, _) => -2.0 / ONE as f32,
        }
    }

    fn carry(self) -> (u64, u64, u128, u128, u128) {
        match self {
            Self::SignedZero | Self::AlternatingZero(_) => (0, 0, 0, 0, 0),
            // 4096 = 62 complete rows of 66 plus four Q18 coefficients of 1.
            // The sign change in the first row leaves absolute bounds intact.
            Self::NonzeroCarry => (4, 66, 4, 66, 62 * 66 * 66),
        }
    }

    // Independent oracle: integer Q18 literals, no collector/import encoder.
    fn word(self, index: usize) -> [u8; 8] {
        let q18: i64 = match (self, index) {
            (Self::SignedZero | Self::AlternatingZero(_), _) => 0,
            (Self::NonzeroCarry, 1) => -1,
            (Self::NonzeroCarry, 0..=4095) => 1,
            (Self::NonzeroCarry, CHUNK) => -128,
            (Self::NonzeroCarry, _) => -2,
        };
        q18.to_le_bytes()
    }

    fn file(self) -> ([u8; 32], u64) {
        let mut digest = Sha256::new();
        for index in 0..4356 {
            digest.update(self.word(index));
        }
        (digest.finalize().into(), 4356 * 8)
    }
}

#[derive(Clone, Copy, Debug)]
enum ReplayFault { KeyCopyRefusal, AppendUnwind, TypedFinishRefusal }

const INSTALLED_REPLAY_ARMS: &[CollectedReplayRows] = &[
    CollectedReplayRows::Checked,
    CollectedReplayRows::TryProof,
    CollectedReplayRows::FixedTryProof,
    CollectedReplayRows::FixedTryProofTypedWriter,
    #[cfg(unix)]
    CollectedReplayRows::FixedTryProofTypedBlockStatWriter,
];

// Replacement-only source inventory for m = frame bytes / 4, not a funded
// quote. Fixed replay substitutes one remainder slice for the input
// ChunksExact/Zip setup. Both arms retain the output iterator and enumerate.
// Each of at most m words replaces the input iterator pull and encoder's
// fallible slice-to-array conversion with a checked split:
// Option<(&[u8; 4], &[u8])> -> Result<_, &str> -> lane and rest, one remainder
// assignment, and one four-byte array copy. Count the split guard, refusal
// propagation, and result plumbing; no width conversion inside the encoder.
// Test-only visit instrumentation is separate from this inventory. Successful replay
// also has the terminating output pull. One RowProof decision and one path
// observation per reached frame remain, including rank-one checked fallback.
// No allowance or savings claim. The typed sibling changes only the writer
// endpoints in the shared frame; directory body and native tails remain opaque.

struct InstalledWitness {
    root: usize,
    directory: usize,
    ordinal: usize,
    before: Option<CollectedReplayCheckpoint>,
    next: ReplayStep,
    completed: bool,
    fault: Option<ReplayFault>,
    at_fault: Option<CollectedReplayCheckpoint>,
    rows: CollectedReplayRows,
    fixture: QFixture,
    q_paths: [Option<InstalledRowPath>; 2],
    bias_path: Option<InstalledRowPath>,
    fixed_before: Option<usize>,
}

impl InstalledWitness {
    fn typed_writer(&self) -> bool {
        self.typed_append().is_some()
    }

    fn typed_append(&self) -> Option<&'static str> {
        match self.rows {
            CollectedReplayRows::FixedTryProofTypedWriter => Some("write_typed"),
            #[cfg(unix)]
            CollectedReplayRows::FixedTryProofTypedBlockStatWriter => Some("write_typed_block_stat_for_tests"),
            _ => None,
        }
    }

    fn check_lane_visits(&mut self, words: usize) {
        let before = self.fixed_before.take().expect("fixed lane visit baseline");
        let expected = match self.rows {
            CollectedReplayRows::FixedTryProof | CollectedReplayRows::FixedTryProofTypedWriter => words,
            #[cfg(unix)]
            CollectedReplayRows::FixedTryProofTypedBlockStatWriter => words,
            _ => 0,
        };
        assert_eq!(fixed_lane_visits_for_tests().checked_sub(before), Some(expected));
    }

    fn check_writer(
        &self, file: ([u8; 32], u64), create: bool, written: Option<usize>,
        finished: Option<Result<(), pllm_core::public_file::PublicFileFinishError>>,
        replace_prefix: bool,
    ) {
        let (digest, size) = file;
        // Successful authenticated creation with this installed Arc necessarily
        // passed its typed directory check: new_in_typed has no legacy fallback.
        let expected = if let Some(method) = self.typed_append() {
            InstalledTypedWriterFrame {
                replace_prefix,
                created: create.then_some((self.directory, size, digest)),
                written: written.map(|bytes| (method, bytes)),
                finished,
            }
        } else {
            InstalledTypedWriterFrame::default()
        };
        assert_eq!(PublicSourceImport::take_installed_typed_writer_for_tests(), Some(expected));
    }
}

struct InstalledScope;
impl InstalledScope {
    fn arm(state: &Collection, rows: CollectedReplayRows, fixture: QFixture, fault: Option<ReplayFault>) -> Self {
        INSTALLED.with(|slot| {
            let mut slot = slot.borrow_mut();
            assert!(slot.is_none());
            assert!(CONTAINED_SELECTOR.with(|flag| flag.replace(Some(rows))).is_none());
            *slot = Some(InstalledWitness {
                root: state.root.budget() as *const _ as usize,
                directory: Arc::as_ptr(&state.directory) as *const () as usize,
                ordinal: state.shapes.iter().position(|(key, _)| key == Q_WEIGHT).unwrap(),
                before: None,
                next: ReplayStep::RawRead(0),
                completed: false,
                fault,
                at_fault: None,
                rows,
                fixture,
                q_paths: [None; 2],
                bias_path: None,
                fixed_before: None,
            });
        });
        Self
    }
}
impl Drop for InstalledScope {
    fn drop(&mut self) {
        CONTAINED_SELECTOR.with(|flag| flag.set(None));
        INSTALLED.with(|slot| { slot.borrow_mut().take(); });
        let _ = PublicSourceImport::take_installed_typed_writer_for_tests();
    }
}

pub(in super::super) fn select_contained_replay() -> Option<CollectedReplayRows> {
    #[cfg(unix)]
    if let Some(one_short) = SCALAR_DEBIT_SELECTOR.with(|flag| flag.take()) {
        return Some(CollectedReplayRows::FixedTryProofScalarWriteDebit { target: Q_WEIGHT, one_short });
    }
    CONTAINED_SELECTOR.with(|flag| flag.take())
}

fn q_path(rows: CollectedReplayRows) -> InstalledRowPath {
    match rows {
        CollectedReplayRows::Checked => InstalledRowPath::Checked,
        CollectedReplayRows::TryProof => InstalledRowPath::Proven,
        CollectedReplayRows::FixedTryProof | CollectedReplayRows::FixedTryProofTypedWriter
        | CollectedReplayRows::FixedTryProofI64Le => InstalledRowPath::FixedProven,
        #[cfg(unix)]
        CollectedReplayRows::FixedTryProofTypedBlockStatWriter => InstalledRowPath::FixedProven,
        #[cfg(unix)]
        CollectedReplayRows::FixedTryProofScalarWriteDebit { .. } => unreachable!("separate scalar witness"),
        #[cfg(target_os = "macos")]
        CollectedReplayRows::FixedTryProofI64LeExactPieceDebit { .. } => unreachable!("separate exact-piece witness"),
    }
}

pub(in super::super) fn installed_word_path(key: &str, offset: usize, path: InstalledRowPath) {
    #[cfg(unix)]
    if geometry_installed_path(key, offset, path) { return; }
    #[cfg(unix)]
    if scalar_debit_active() {
        if key == Q_WEIGHT {
            SCALAR_DEBIT_WITNESS.with(|slot| {
                let mut slot = slot.borrow_mut();
                let w = slot.as_mut().unwrap();
                assert_eq!(w.next, ReplayStep::Append(offset));
                assert_eq!(path, InstalledRowPath::FixedProven);
                w.word_paths += 1;
            });
        }
        return;
    }
    if key != Q_WEIGHT && key != Q_BIAS { return; }
    INSTALLED.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        if key == Q_WEIGHT {
            assert_eq!(w.next, ReplayStep::Append(offset));
            let frame = match offset { 0 => 0, 4096 => 1, _ => panic!("unexpected Q offset {offset}") };
            assert!(w.q_paths[frame].replace(path).is_none());
        } else {
            assert_eq!(offset, 0);
            assert!(w.bias_path.replace(path).is_none());
        }
    });
}

fn assert_same_installed(before: &CollectedReplayCheckpoint, actual: &CollectedReplayCheckpoint) {
    assert_eq!(before.outer, actual.outer);
    assert_eq!(before.root, actual.root);
    assert_eq!(before.imports, actual.imports);
    assert_eq!(before.directory, actual.directory);
    assert_eq!(before.child.pending, actual.child.pending);
    assert_eq!(before.child.entry, actual.child.entry);
    assert_eq!(before.child.sponsor, actual.child.sponsor);
}

pub(in super::super) fn installed_after_raw_read(replay: &CollectedReplay<'_>, key: &str, offset: usize) -> Result<(), Error> {
    #[cfg(unix)]
    if geometry_active() { return geometry_installed_read(replay, key, offset); }
    #[cfg(unix)]
    if scalar_debit_active() {
        return scalar_debit_after_read(replay, key, offset);
    }
    if key != Q_WEIGHT && key != Q_BIAS { return Ok(()); }
    INSTALLED.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert!(w.fixed_before.replace(fixed_lane_visits_for_tests()).is_none());
        PublicSourceImport::observe_installed_typed_writer_for_tests(
            key == Q_WEIGHT && offset == CHUNK && matches!(w.fault, Some(ReplayFault::TypedFinishRefusal)),
        );
        if key == Q_BIAS { return Ok(()); }
        assert_eq!(w.next, ReplayStep::RawRead(offset));
        let actual = replay.checkpoint(key)?;
        assert_eq!((actual.root, actual.directory), (w.root, w.directory));
        assert_eq!((actual.child.cursor, actual.child.offset), (w.ordinal, offset));
        assert!(actual.child.published.is_none());
        if offset == 0 {
            assert!(!actual.child.writer && !actual.child.norm_scan);
            assert!(actual.imports.1 > 0 && actual.imports.2 >= actual.imports.1);
            w.before = Some(actual);
        } else {
            let before = w.before.as_ref().unwrap();
            assert_same_installed(before, &actual);
            assert!(actual.child.writer && actual.child.norm_scan);
            assert_eq!(actual.child.files, before.child.files);
            assert_eq!(actual.child.remaining, before.child.remaining);
            assert_eq!(actual.child.rows, w.fixture.carry());
            if let Some(fault) = w.fault {
                replay.arm_retirement_observation()?;
                w.at_fault = Some(actual);
                match fault {
                    ReplayFault::KeyCopyRefusal => PublicSourceImport::refuse_next_key_copy_for_tests(),
                    ReplayFault::AppendUnwind => PublicSourceImport::unwind_next_append_for_tests(),
                    ReplayFault::TypedFinishRefusal => assert!(w.typed_writer()),
                }
            }
        }
        w.next = ReplayStep::Append(offset);
        Ok(())
    })
}

pub(in super::super) fn installed_after_append(
    replay: &CollectedReplay<'_>, key: &str, offset: usize, encoded: &EncodedSnapshot,
) -> Result<(), Error> {
    #[cfg(unix)]
    if geometry_active() { return geometry_installed_append(replay, key, offset, encoded); }
    #[cfg(unix)]
    if scalar_debit_active() {
        return scalar_debit_after_append(replay, key, offset);
    }
    if key == Q_BIAS {
        // All replay arms must publish the same rank-one file.
        INSTALLED.with(|slot| slot.borrow_mut().as_mut().unwrap().check_lane_visits(66));
        let expected: ([u8; 32], u64) = (Sha256::digest([0u8; 66 * 8]).into(), 66 * 8);
        INSTALLED.with(|slot| {
            slot.borrow().as_ref().unwrap().check_writer(expected, true, Some(66 * 8), Some(Ok(())), false);
        });
        assert_eq!((encoded.digest(), encoded.size()), expected);
        assert_eq!(replay.checkpoint(key)?.child.published, Some(expected));
        return Ok(());
    }
    if key != Q_WEIGHT { return Ok(()); }
    INSTALLED.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.next, ReplayStep::Append(offset));
        w.check_lane_visits(if offset == 0 { 4096 } else { 260 });
        let expected = w.fixture.file();
        let actual = replay.checkpoint(key)?;
        let before = w.before.as_ref().unwrap();
        assert_same_installed(before, &actual);
        if offset == 0 {
            w.check_writer(expected, true, Some(CHUNK * 8), None, false);
            assert_eq!((actual.child.cursor, actual.child.offset), (w.ordinal, 4096));
            assert!(actual.child.writer && actual.child.norm_scan);
            assert_eq!(actual.child.files, before.child.files);
            assert_eq!(actual.child.remaining, before.child.remaining);
            assert!(actual.child.published.is_none());
            assert_eq!(actual.child.rows, w.fixture.carry());
            w.next = ReplayStep::RawRead(4096);
        } else {
            w.check_writer(expected, false, Some(260 * 8), Some(Ok(())), false);
            assert_eq!((actual.child.cursor, actual.child.offset), (w.ordinal + 1, 0));
            assert!(!actual.child.writer && !actual.child.norm_scan);
            assert_eq!(actual.child.rows, (0, 0, 0, 0, 0));
            assert_eq!(actual.child.files, before.child.files + 1);
            assert_eq!(actual.child.remaining + 1, before.child.remaining);
            assert_eq!((encoded.digest(), encoded.size()), expected);
            assert_eq!(actual.child.published, Some(expected));
            #[cfg(unix)]
            {
                // Observe the importer's actual publication, not collector's
                // encoded file. The sealed statistic is PagedMatrix's proof input.
                let file = replay.installed_published_file(key).expect("published Q file");
                let max = match w.fixture {
                    QFixture::NonzeroCarry => 128,
                    QFixture::SignedZero | QFixture::AlternatingZero(_) => 0,
                };
                assert_eq!((file.digest(), file.size()), expected);
                assert_eq!(file.max_i8_for_tests(), max);
                let backing = file.backing().unwrap().unwrap();
                let collector = encoded.backing().unwrap().unwrap();
                assert_ne!((backing.device, backing.file), (collector.device, collector.file));
                for (start, words) in [(0, CHUNK), (CHUNK, 260)] {
                    let mut bytes = vec![0; words * 8];
                    file.read((start * 8) as u64, &mut bytes).unwrap();
                    for (index, word) in bytes.chunks_exact(8).enumerate() {
                        assert_eq!(word, w.fixture.word(start + index).as_slice());
                    }
                }
            }
            w.next = ReplayStep::Reached;
        }
        Ok(())
    })
}

pub(in super::super) fn installed_traversal_complete() {
    #[cfg(unix)]
    if geometry_active() {
        GEOMETRY.with(|slot| {
            let mut slot = slot.borrow_mut();
            let w = slot.as_mut().unwrap();
            assert_eq!(w.next, ReplayStep::Reached);
            assert_eq!(w.paths, 2);
            assert!(!w.completed);
            w.completed = true;
        });
        return;
    }
    INSTALLED.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.next, ReplayStep::Reached);
        assert!(w.fixed_before.is_none());
        assert_eq!(w.q_paths, [Some(q_path(w.rows)); 2]);
        assert_eq!(w.bias_path, Some(match w.rows {
            CollectedReplayRows::Checked => InstalledRowPath::Checked,
            CollectedReplayRows::TryProof => InstalledRowPath::Fallback,
            CollectedReplayRows::FixedTryProof | CollectedReplayRows::FixedTryProofTypedWriter
            | CollectedReplayRows::FixedTryProofI64Le => InstalledRowPath::FixedFallback,
            #[cfg(unix)]
            CollectedReplayRows::FixedTryProofTypedBlockStatWriter => InstalledRowPath::FixedFallback,
            #[cfg(unix)]
            CollectedReplayRows::FixedTryProofScalarWriteDebit { .. } => unreachable!("separate scalar witness"),
            #[cfg(target_os = "macos")]
            CollectedReplayRows::FixedTryProofI64LeExactPieceDebit { .. } => unreachable!("separate exact-piece witness"),
        }));
        assert!(!w.completed);
        w.completed = true;
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReplayStep {
    RawRead(usize),
    Append(usize),
    Reached,
}

#[cfg(unix)]
thread_local! {
    static SCALAR_DEBIT_SELECTOR: Cell<Option<bool>> = const { Cell::new(None) };
    static SCALAR_DEBIT_WITNESS: RefCell<Option<ScalarDebitWitness>> = const { RefCell::new(None) };
}

#[cfg(unix)]
struct ScalarDebitWitness {
    next: ReplayStep,
    word_paths: usize,
    before: Option<CollectedReplayCheckpoint>,
    after: Option<CollectedReplayCheckpoint>,
}

#[cfg(unix)]
struct ScalarDebitScope;

#[cfg(unix)]
impl ScalarDebitScope {
    fn arm(one_short: bool) -> Self {
        assert!(SCALAR_DEBIT_SELECTOR.with(|flag| flag.replace(Some(one_short))).is_none());
        assert!(SCALAR_DEBIT_WITNESS.with(|slot| slot.replace(Some(ScalarDebitWitness {
            next: ReplayStep::RawRead(0), word_paths: 0, before: None, after: None,
        }))).is_none());
        Self
    }
}

#[cfg(unix)]
impl Drop for ScalarDebitScope {
    fn drop(&mut self) {
        use crate::replicated_decoder::program::source_entry::take_scalar_write_debit;
        SCALAR_DEBIT_SELECTOR.with(|flag| flag.set(None));
        SCALAR_DEBIT_WITNESS.with(|slot| { slot.take(); });
        let _ = take_scalar_write_debit();
        let _ = take_collected_replay_retirement();
        let _ = PublicSourceImport::take_installed_typed_writer_for_tests();
    }
}

#[cfg(unix)]
fn scalar_debit_active() -> bool {
    SCALAR_DEBIT_WITNESS.with(|slot| slot.borrow().is_some())
}

#[cfg(unix)]
fn scalar_debit_after_read(replay: &CollectedReplay<'_>, key: &str, offset: usize) -> Result<(), Error> {
    SCALAR_DEBIT_WITNESS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        if key != Q_WEIGHT && w.next == ReplayStep::RawRead(0) { return Ok(()); }
        assert_eq!(key, Q_WEIGHT);
        assert_eq!(w.next, ReplayStep::RawRead(offset), "read past scalar debit witness");
        PublicSourceImport::observe_installed_typed_writer_for_tests(false);
        if offset == CHUNK {
            let before = replay.checkpoint(key)?;
            assert_eq!(before.child.offset, CHUNK);
            assert!(before.child.writer && before.child.norm_scan);
            assert!(before.child.files > 0 && before.child.published.is_none());
            replay.arm_retirement_observation()?;
            w.before = Some(before);
        } else {
            assert_eq!(offset, 0);
        }
        w.next = ReplayStep::Append(offset);
        Ok(())
    })
}

#[cfg(unix)]
fn scalar_debit_after_append(replay: &CollectedReplay<'_>, key: &str, offset: usize) -> Result<(), Error> {
    if key != Q_WEIGHT { return Ok(()); }
    SCALAR_DEBIT_WITNESS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.next, ReplayStep::Append(offset));
        if offset == 0 {
            let frame = PublicSourceImport::take_installed_typed_writer_for_tests().unwrap();
            assert!(frame.created.is_some());
            assert_eq!(frame.written, Some(("write_typed", CHUNK * 8)));
            assert_eq!(frame.finished, None);
            w.next = ReplayStep::RawRead(CHUNK);
            return Ok(());
        }
        assert_eq!(offset, CHUNK);
        w.after = Some(replay.checkpoint(key)?);
        w.next = ReplayStep::Reached;
        // Deliberate test stop. Returning a replay cursor would require a
        // complete traversal; return through the still-armed guard instead.
        Err(Error::Retired)
    })
}

#[derive(Clone, Copy)]
struct TwoOffsetReplay {
    root: usize,
    next: ReplayStep,
    fixture: QFixture,
    #[cfg(unix)]
    byte_backing: Option<pllm_core::public_file::FileBacking>,
}

struct TwoOffsetScope;
impl TwoOffsetScope {
    fn arm(state: &Collection, fixture: QFixture) -> Self {
        TWO_OFFSET_REPLAY.with(|slot| {
            assert!(slot.get().is_none());
            slot.set(Some(TwoOffsetReplay {
                root: state.root.budget() as *const _ as usize,
                next: ReplayStep::RawRead(0),
                fixture,
                #[cfg(unix)]
                byte_backing: None,
            }));
        });
        Self
    }
}
impl Drop for TwoOffsetScope {
    fn drop(&mut self) {
        TWO_OFFSET_REPLAY.with(|slot| slot.set(None));
    }
}

fn observe_two_offset(state: &Collection, key: &str, event: ReplayStep, bytes: &[u8]) {
    use ReplayStep::{Append, RawRead, Reached};
    TWO_OFFSET_REPLAY.with(|slot| {
        let Some(mut replay) = slot.get() else { return };
        if key != Q_WEIGHT && matches!(replay.next, RawRead(0) | Reached) {
            return;
        }
        assert_eq!(key, Q_WEIGHT, "other key interleaved before {:?}", replay.next);
        assert_eq!(event, replay.next, "unexpected Q replay event");
        assert_eq!(state.root.budget() as *const _ as usize, replay.root);
        let (len, offset, next) = match event {
            RawRead(0) => (16_384, 0, Append(0)),
            Append(0) => (16_384, 0, RawRead(4096)),
            RawRead(4096) => (1040, 4096, Append(4096)),
            Append(4096) => (1040, 4096, Reached),
            _ => panic!("unexpected Q replay event {event:?}"),
        };
        assert_eq!(bytes.len(), len, "Q replay {event:?}");
        for (i, bytes) in bytes.chunks_exact(4).enumerate() {
            let lane = replay.fixture.raw(offset + i).to_le_bytes();
            assert_eq!(bytes, lane.as_slice(), "Q replay {event:?}, lane {i}");
        }
        replay.next = next;
        slot.set(Some(replay));
    });
}

pub(in super::super) fn before_replay(state: &Collection, import: &SourceRequestImport) {
    write_multiplicity::before_replay(state, import);
    if collected_header_probe::step() != Some(Step::ConstructCandidateImporter) {
        return;
    }
    collected_header_probe::advance(Step::ConstructCandidateImporter, Step::CheckContainedNorms);
    import.check_collected_contained_norms_for_tests(state.root.budget())
        .expect("contained-entry probe: require_contained_norms on the retained collection root");
    collected_header_probe::advance(Step::CheckContainedNorms, Step::FirstRawRead);
}

pub(in super::super) fn after_raw_read(
    state: &Collection, key: &str, offset: usize, bytes: &[u8], raw: &RawSnapshot,
) {
    write_multiplicity::raw_read(state, key, offset, bytes);
    observe_two_offset(state, key, ReplayStep::RawRead(offset), bytes);
    #[cfg(unix)]
    geometry_retained(state, key, offset, bytes, true);
    #[cfg(unix)]
    if key == Q_WEIGHT {
        if let Some(expected) = TWO_OFFSET_REPLAY.with(|slot| slot.get().and_then(|w| w.byte_backing)) {
            assert!(matches!(raw, RawSnapshot::Bytes(_)));
            assert_eq!(raw.backing().unwrap(), Some(expected));
        }
    }
    #[cfg(not(unix))]
    let _ = raw;
    if collected_header_probe::step() != Some(Step::FirstRawRead) {
        return;
    }
    let (first, shape) = &state.shapes[0];
    assert_eq!(
        (key, offset, bytes.len()),
        (first.as_str(), 0, 4 * shape.iter().product::<usize>()),
    );
    let signed_zero = (-0.0f32).to_le_bytes();
    assert!(bytes.chunks_exact(4).all(|lane| lane == signed_zero.as_slice()));
    collected_header_probe::advance(Step::FirstRawRead, Step::FirstAppend);
}

// Called only after the real retained raw read AND real importer append return.
// Observer cannot return a grant/error, replace owners, or bypass any boundary.
pub(in super::super) fn after_append(state: &Collection, key: &str, offset: usize, bytes: &[u8]) {
    write_multiplicity::appended(state, key, offset, bytes);
    observe_two_offset(state, key, ReplayStep::Append(offset), bytes);
    #[cfg(unix)]
    geometry_retained(state, key, offset, bytes, false);
    collected_header_probe::advance(Step::FirstAppend, Step::Reached);
    ACTIVE.with(|slot| {
        let slot = slot.borrow();
        let Some(witness) = slot.as_ref() else { return };
        let mut w = witness.borrow_mut();
        // Fixtures use one bounded frame per tensor. Exact ordered identity is
        // checked throughout consuming finish, not addresses of moved headers.
        assert_eq!(state.root.budget() as *const _ as usize, w.root);
        assert_eq!(Arc::as_ptr(&state.directory) as *const () as usize, w.directory);
        assert_eq!(state.shapes.as_ptr() as usize, w.shapes);
        assert_eq!((state.snapshots.as_ptr() as usize, state.snapshots.len(), state.snapshots.capacity()), w.snapshots);
        let ordinal = w.next;
        let pair = &w.pairs[ordinal];
        assert_eq!(key, pair.key);
        assert_eq!(offset, 0);
        assert_eq!(bytes, pair.raw.bytes);
        for (((key, shape), snapshot), expected) in state.shapes.iter().zip(&state.snapshots).zip(&w.pairs) {
            assert_eq!(key, &expected.key);
            assert_eq!(key.as_ptr() as usize, expected.key_heap);
            assert_eq!(shape.as_ptr() as usize, expected.shape_heap);
            expected.raw.check(legacy_raw(&snapshot.raw));
            expected.encoded.check(legacy_encoded(&snapshot.encoded));
        }
        w.next += 1;
    });
}

#[path = "compact_publisher_write_multiplicity_tests.rs"]
pub(in super::super::super) mod write_multiplicity;

pub(in crate::replicated_decoder::source::compact_publisher) fn owner(p: &Publisher) -> &SourceCollector<Collection> {
    let Stage::Collecting(owner) = &p.compact.as_deref().unwrap().stage else { panic!("not collecting") };
    owner
}

fn with_retirement(body: impl FnOnce(&mut Publisher)) {
    retire_after(pending_fixture(), body);
}

fn retire_after(mut publisher: Publisher, body: impl FnOnce(&mut Publisher)) {
    let primary = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(&mut publisher)));
    let retirement = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| publisher.compact_retire()));
    match (primary, retirement) {
        (Ok(()), Ok(retired)) => retired.unwrap(),
        (Ok(()), Err(panic)) => std::panic::resume_unwind(panic),
        (Err(primary), retirement) => {
            if !matches!(retirement, Ok(Ok(()))) {
                use std::io::Write;
                let _ = writeln!(std::io::stderr(), "structural PUMA fixture: explicit retirement also failed");
            }
            std::panic::resume_unwind(primary);
        }
    }
    let compact = publisher.compact.as_deref().unwrap();
    assert!(matches!(compact.stage, Stage::Retired));
    assert!(matches!(compact.custody.as_ref().unwrap().state, CompactDirectoryState::Retired));
}

fn transfer(zero: f32) -> ([u8; 32], Vec<u8>, [u8; 32], Vec<u8>) {
    let mut result = None;
    with_retirement(|p| {
        p.compact_start().unwrap();
        let (_, _, values) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
        let shapes = p.shapes().to_vec();
        let first = &shapes[0].0;
        assert!(!owner(p).payload().unwrap().gamma_keys.contains(first));
        for (key, shape) in &shapes {
            let count: usize = shape.iter().product();
            assert!((1..=CHUNK).contains(&count));
            let bytes = if key == first { zero.to_le_bytes().repeat(count) } else {
                values[key].iter().flat_map(|v| (*v as f32 / ONE as f32).to_le_bytes()).collect()
            };
            // Real public typed append, no synthetic records or cursor advance.
            p.append_compact_typed(key, 0, &bytes).unwrap();
        }
        let witness = Rc::new(RefCell::new(Witness::capture(owner(p))));
        let directory = Arc::as_ptr(&p.compact.as_deref().unwrap().custody.as_ref().unwrap().directory);
        let _scope = Scope::arm(&witness);
        assert_eq!(p.seal(&[0, 1, 1, 2]), Err("PUMA truncation rejected: Binding".into()));
        let w = witness.borrow();
        assert_eq!(w.next, w.pairs.len(), "all real feed appends must precede existing lowering refusal");
        let pair = &w.pairs[0];
        assert_eq!(pair.raw.bytes, zero.to_le_bytes().repeat(shapes[0].1.iter().product()));
        assert_eq!(pair.encoded.bytes, 0i64.to_le_bytes().repeat(shapes[0].1.iter().product()));
        #[cfg(unix)]
        assert_ne!(pair.raw.backing, pair.encoded.backing);
        result = Some((pair.raw.digest, pair.raw.bytes.clone(), pair.encoded.digest, pair.encoded.bytes.clone()));
        // Observations retain no file handles. Only failed stage and explicit
        // directory retirement are checked; no physical close acknowledgement.
        let compact = p.compact.as_deref().unwrap();
        assert_eq!(Arc::as_ptr(&compact.custody.as_ref().unwrap().directory), directory);
        assert!(matches!(compact.stage, Stage::Retired));
        assert!(matches!(compact.custody.as_ref().unwrap().state, CompactDirectoryState::Failed));
        assert!(p.manifest().is_err());
        assert_eq!(p.append_compact_typed(first, 0, &zero.to_le_bytes()), Err(Error::Binding));
    });
    result.unwrap()
}

#[test]
fn structural_puma_consuming_finish_preserves_snapshot_pair_and_signed_zero_raw_distinction() {
    let positive = transfer(0.0);
    let negative = transfer(-0.0);
    // Actual append/scan/file/read/import statements above, not a float model.
    assert_ne!(positive.0, negative.0);
    assert_ne!(positive.1, negative.1);
    assert_eq!(positive.2, negative.2);
    assert_eq!(positive.3, negative.3);
}

#[test]
fn structural_puma_collected_header_contained_entry_reaches_first_raw_append() {
    let _probe = collected_header_probe::Scope::arm();
    let (config, _, values) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    let publisher = Publisher::prepare_compact_source_request(
        &experiment(), &config, 4, 2, [2; 32], [3; 32],
    ).unwrap_or_else(|error| {
        panic!("contained-entry probe at {:?}: {error}", collected_header_probe::step())
    });
    retire_after(publisher, |publisher| {
        assert_eq!(collected_header_probe::step(), Some(Step::ConstructPublisher));
        publisher.compact_start().expect("contained-entry probe: ordinary start");
        let shapes = publisher.shapes().to_vec();
        assert!(!owner(publisher).payload().unwrap().gamma_keys.contains(&shapes[0].0));
        for (index, (key, shape)) in shapes.iter().enumerate() {
            let count = shape.iter().product::<usize>();
            assert!((1..=CHUNK).contains(&count));
            let bytes = if index == 0 {
                (-0.0f32).to_le_bytes().repeat(count)
            } else {
                values[key].iter().flat_map(|v| (*v as f32 / ONE as f32).to_le_bytes()).collect()
            };
            publisher.append_compact_typed(key, 0, &bytes).unwrap_or_else(|error| {
                panic!("contained-entry probe: ordinary typed append {key}: {error}")
            });
        }
        collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
        let seal = publisher.seal(&[0, 1, 1, 2]);
        let step = collected_header_probe::step();
        assert_eq!(step, Some(Step::Reached), "contained-entry probe stopped at {step:?}: {seal:?}");
        // The later seal result is not a criterion for this reachability probe.
        eprintln!("contained-entry probe reached first raw read and append; seal: {seal:?}");
    });
}

#[test]
fn structural_puma_collected_header_replays_two_q_offsets() {
    replay_two_q_offsets(None, QFixture::SignedZero, None);
}

#[test]
fn structural_puma_collected_header_replays_two_q_offsets_in_installed_owner() {
    for &rows in INSTALLED_REPLAY_ARMS {
        replay_two_q_offsets(Some(rows), QFixture::SignedZero, None);
        for invert in [false, true] {
            let fixture = QFixture::AlternatingZero(invert);
            let start = if invert { 0x8000_0000 } else { 0 };
            for offset in [0, CHUNK] {
                assert_eq!(fixture.raw(offset).to_bits(), start);
                assert_eq!(fixture.raw(offset + 1).to_bits(), start ^ 0x8000_0000);
            }
            replay_two_q_offsets(Some(rows), fixture, None);
        }
    }
}

#[test]
fn structural_puma_collected_header_installed_row_proof_carries_nonzero_q() {
    for &rows in INSTALLED_REPLAY_ARMS {
        replay_two_q_offsets(Some(rows), QFixture::NonzeroCarry, None);
    }
}

#[test]
fn structural_puma_collected_header_second_q_key_copy_refusal_retires_installed_owners() {
    for &rows in INSTALLED_REPLAY_ARMS {
        replay_two_q_offsets(Some(rows), QFixture::SignedZero, Some(ReplayFault::KeyCopyRefusal));
    }
}

#[test]
fn structural_puma_collected_header_second_q_append_unwind_retires_installed_owners() {
    for &rows in INSTALLED_REPLAY_ARMS {
        replay_two_q_offsets(Some(rows), QFixture::SignedZero, Some(ReplayFault::AppendUnwind));
    }
}

#[test]
fn structural_puma_collected_header_second_q_typed_finish_refusal_retires_installed_owners() {
    for &rows in &[
        CollectedReplayRows::FixedTryProofTypedWriter,
        #[cfg(unix)]
        CollectedReplayRows::FixedTryProofTypedBlockStatWriter,
    ] {
        replay_two_q_offsets(Some(rows), QFixture::NonzeroCarry, Some(ReplayFault::TypedFinishRefusal));
    }
}

fn check_second_q_retirement(fault: ReplayFault) {
    INSTALLED.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.next, ReplayStep::Append(4096));
        assert!(!w.completed);
        w.check_lane_visits(match fault {
            ReplayFault::KeyCopyRefusal | ReplayFault::TypedFinishRefusal => 260,
            ReplayFault::AppendUnwind => 0,
        });
        assert_eq!(w.q_paths, [Some(q_path(w.rows)), match fault {
            ReplayFault::KeyCopyRefusal | ReplayFault::TypedFinishRefusal => Some(q_path(w.rows)),
            ReplayFault::AppendUnwind => None,
        }]);
        let (create, written, finished) = match fault {
            ReplayFault::KeyCopyRefusal => (false, Some(260 * 8), None),
            ReplayFault::AppendUnwind => (false, None, None),
            // Reaching finish proves the independent child digest and norm/row
            // checks passed. Real writer lacks the prefix despite correct commitment.
            ReplayFault::TypedFinishRefusal => (true, Some(260 * 8),
                Some(Err(pllm_core::public_file::PublicFileFinishError::ContentMismatch))),
        };
        w.check_writer(w.fixture.file(), create, written, finished, create);
        let actual = w.at_fault.as_ref().unwrap();
        let trace = take_collected_replay_retirement().expect("retirement of guarded Q replay");
        assert_eq!(trace.retirements, 1);
        let before = trace.before_child.unwrap();
        let after = trace.after_child.unwrap();
        let at_fault = trace.at_fault;
        for hold in [at_fault, before, after] {
            assert_eq!((hold.outer, hold.root, hold.directory), (actual.outer, actual.root, Some(actual.directory)));
            assert_eq!(hold.imports, (actual.imports.0, actual.imports.1, actual.imports.2, true));
            assert_eq!(hold.publications, at_fault.publications, "no Q file published");
        }
        let entry = before.entry.expect("child ENTRY live entering retirement");
        assert_eq!(entry, at_fault.entry.unwrap());
        assert_eq!(entry.0, actual.child.entry);
        assert_eq!(entry.1, PublicSourceImport::norm_entry_storage_bytes_for_tests());
        assert!(entry.2 > 0 && entry.3);
        assert!(!at_fault.child_empty && !before.child_empty && after.child_empty);
        assert_eq!(after.entry, None);
        assert_eq!(at_fault.used, before.used);
        assert_eq!(before.used.checked_sub(after.used), Some(entry.2));

        // Copy and finish refusal spent the genuine key-entry slice before failing;
        // append unwind occurred before expansion and spent no such slice.
        let consumed = match fault {
            ReplayFault::KeyCopyRefusal | ReplayFault::TypedFinishRefusal => 1,
            ReplayFault::AppendUnwind => 0,
        };
        assert_eq!(at_fault.remaining, Some(actual.child.remaining));
        assert_eq!(before.remaining, actual.child.remaining.checked_sub(consumed));
        assert_eq!(after.remaining, None);
        assert_eq!(before.terminals, at_fault.terminals);
        // All faults leave X available; sponsor drop records X then R.
        assert_eq!(after.terminals, (before.terminals.0 + 1, before.terminals.1 + 1));

        let (outer_empty, used, terminals) = trace.after_outer.unwrap();
        assert!(outer_empty);
        assert_eq!(terminals, after.terminals, "no second terminal retirement");
        assert!(after.used.checked_sub(used).is_some_and(|released| released >= after.imports.2));
    });
}

fn replay_publisher(hidden_size: usize) -> Publisher {
    replay_publisher_from_config(serde_json::json!({
        "model_type": "qwen2", "hidden_size": hidden_size, "intermediate_size": 2,
        "num_hidden_layers": 1, "num_attention_heads": hidden_size / 2, "num_key_value_heads": 1,
        "head_dim": 2, "vocab_size": 3, "tie_word_embeddings": false,
        "hidden_act": "silu", "attention_bias": true,
        "max_position_embeddings": 64, "rope_theta": 10000,
        "rms_norm_eps": 0.000001, "attention_dropout": 0.0,
        "use_sliding_window": false, "use_cache": true, "max_window_layers": 1
    }))
}

fn replay_publisher_from_config(config: serde_json::Value) -> Publisher {
    let config = serde_json::to_vec(&config).unwrap();
    Publisher::prepare_compact_source_request(
        &experiment(), &config, 4, 2, [2; 32], [3; 32],
    ).unwrap_or_else(|error| {
        panic!("replay probe at {:?}: {error}", collected_header_probe::step())
    })
}

fn with_two_offset_publisher(body: impl FnOnce(&mut Publisher)) {
    let _probe = collected_header_probe::Scope::arm();
    retire_after(replay_publisher(66), |publisher| {
        assert_eq!(collected_header_probe::step(), Some(Step::ConstructPublisher));
        publisher.compact_start().expect("two-offset probe: ordinary start");
        let shapes = publisher.shapes().to_vec();
        let (_, q_shape) = shapes.iter().find(|(key, _)| key.as_str() == Q_WEIGHT)
            .expect("two-offset probe: Q weight in ordinary collection");
        assert_eq!(q_shape.as_slice(), &[66, 66]);
        assert_eq!(q_shape.iter().product::<usize>(), 4356);
        assert_eq!(CHUNK, 4096);
        let state = owner(publisher).payload().unwrap();
        assert_eq!(state.requests.get(Q_WEIGHT), Some(&(66, 66, 2)));
        assert!(!state.gamma_keys.contains(Q_WEIGHT));
        assert!(!state.gamma_keys.contains(&shapes[0].0));
        body(publisher);
    });
}

fn feed_replay_fixture(
    publisher: &mut Publisher, fixture: QFixture,
    append: impl FnMut(&mut Publisher, &str, usize, &[u8]) -> Result<(), Error>,
) -> Result<(), Error> {
    feed_replay_fixture_with_q(publisher, |i| fixture.raw(i), append)
}

fn feed_replay_fixture_with_q(
    publisher: &mut Publisher, mut raw_q: impl FnMut(usize) -> f32,
    mut append: impl FnMut(&mut Publisher, &str, usize, &[u8]) -> Result<(), Error>,
) -> Result<(), Error> {
    for (index, (key, shape)) in publisher.shapes().to_vec().iter().enumerate() {
        let count = shape.iter().product::<usize>();
        let gamma = owner(publisher).payload().unwrap().gamma_keys.contains(key);
        for offset in (0..count).step_by(CHUNK) {
            let words = CHUNK.min(count - offset);
            let bytes = if key.as_str() == Q_WEIGHT {
                (offset..offset + words).flat_map(|i| raw_q(i).to_le_bytes()).collect()
            } else if index == 0 {
                // Keep the existing first-frame probe on this route, too.
                (-0.0f32).to_le_bytes().repeat(words)
            } else if gamma {
                1.0f32.to_le_bytes().repeat(words)
            } else {
                0.0f32.to_le_bytes().repeat(words)
            };
            append(publisher, key, offset, &bytes)?;
        }
    }
    Ok(())
}

pub(in crate::replicated_decoder::source::compact_publisher) fn with_two_offset_fixture(
    fixture: QFixture, body: impl FnOnce(&mut Publisher),
) {
    with_two_offset_publisher(|publisher| {
        feed_replay_fixture(publisher, fixture, Publisher::append_compact_typed).unwrap();
        body(publisher);
    });
}

#[cfg(target_os = "macos")]
pub(in crate::replicated_decoder::source::compact_publisher) fn with_two_offset_byte_raw_fixture(
    fixture: QFixture,
    body: impl FnOnce(&mut Publisher),
) {
    with_two_offset_publisher(|publisher| {
        feed_replay_fixture(publisher, fixture, |p, key, offset, bytes| {
            append_byte_raw_q(p, key, offset, bytes, |_, offset| offset)
        }).unwrap();
        body(publisher);
    });
}

#[cfg(unix)]
#[test]
fn installed_second_full_q_frame_debits_scalar_write_before_leaf() {
    use crate::original_source;
    use crate::replicated_decoder::program::source_entry::take_scalar_write_debit;
    use pllm_core::public_file::{PUBLIC_WRITE_LOGICAL_VERSION, public_write_logical_quote_v1};

    assert_eq!(CHUNK, 4096);
    assert_eq!(PUBLIC_WRITE_LOGICAL_VERSION, 1);
    let quote = public_write_logical_quote_v1(32_768).unwrap();
    let work = quote.helper_calls.checked_add(quote.visits)
        .and_then(|sum| sum.checked_add(quote.potential_bytes)).unwrap();
    // Only scalar leaf ordering and observed custody. Setup, test prefill,
    // admission/refusal controls, opaque native work and retirement aren't funded here.
    for one_short in [false, true] {
        let _probe = collected_header_probe::Scope::arm();
        retire_after(replay_publisher(96), |p| {
            assert_eq!(collected_header_probe::step(), Some(Step::ConstructPublisher));
            p.compact_start().unwrap();
            let (_, shape) = p.shapes().iter().find(|(key, _)| key == Q_WEIGHT).unwrap();
            assert_eq!(shape.as_slice(), &[96, 96]); // Third frame exists but isn't replayed.
            feed_replay_fixture(p, QFixture::SignedZero, Publisher::append_compact_typed).unwrap();

            let state = owner(p).payload().unwrap();
            let ordinal = state.shapes.iter().position(|(key, _)| key == Q_WEIGHT).unwrap();
            let root = state.root.budget() as *const _ as usize;
            let directory = Arc::as_ptr(&state.directory) as *const () as usize;
            let _scalar = ScalarDebitScope::arm(one_short);
            collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
            let seal = p.seal(&[0, 1, 1, 2]);
            assert_eq!(collected_header_probe::step(), Some(Step::Reached));
            let expected_stop = if one_short { Error::Binding } else { Error::Retired };
            assert_eq!(seal, Err(expected_stop.to_string()));

            let debit = take_scalar_write_debit().expect("target reached native debit");
            let frame = PublicSourceImport::take_installed_typed_writer_for_tests().unwrap();
            assert_eq!(debit.work, work);
            let (used, limit, burned) = debit.before;
            assert!(!burned);
            assert_eq!(limit.checked_sub(used), work.checked_sub(u64::from(one_short)));

            SCALAR_DEBIT_WITNESS.with(|slot| {
                let slot = slot.borrow();
                let w = slot.as_ref().unwrap();
                assert_eq!(w.word_paths, 2);
                let before = w.before.as_ref().unwrap();
                assert_eq!((before.root, before.directory, before.child.cursor), (root, directory, ordinal));
                let retired_offset = if one_short {
                    assert_eq!(debit.debit, Err(original_source::Error::Work));
                    assert_eq!(debit.after, (used, limit, true));
                    assert_eq!(debit.write, None, "not a Core write error: no call returned");
                    assert_eq!(frame, InstalledTypedWriterFrame::default());
                    assert_eq!(w.next, ReplayStep::Append(CHUNK));
                    assert!(w.after.is_none(), "refused append returned no replay cursor");
                    CHUNK
                } else {
                    assert_eq!(debit.debit, Ok(()));
                    assert_eq!(debit.after, (limit, limit, false));
                    assert_eq!(debit.write, Some((CHUNK * 8, Ok(()))));
                    assert_eq!(frame, InstalledTypedWriterFrame {
                        written: Some(("write_typed", CHUNK * 8)), ..InstalledTypedWriterFrame::default()
                    });
                    assert_eq!(w.next, ReplayStep::Reached);
                    let after = w.after.as_ref().expect("explicit stop after successful leaf");
                    assert_same_installed(before, after);
                    assert_eq!((after.child.cursor, after.child.offset), (ordinal, 8192));
                    assert!(after.child.writer && after.child.norm_scan);
                    assert_eq!(after.child.files, before.child.files);
                    assert_eq!(after.child.remaining, before.child.remaining);
                    assert!(after.child.published.is_none());
                    8192
                };

                check_full_q_replay_retirement(before, retired_offset);
            });
        });
    }
}

#[cfg(unix)]
fn check_full_q_replay_retirement(before: &CollectedReplayCheckpoint, retired_offset: usize) {
    let trace = take_collected_replay_retirement().expect("guard stayed armed through stop/refusal");
    assert_eq!(trace.retirements, 1);
    let entering = trace.before_child.unwrap();
    let exited = trace.after_child.unwrap();
    for hold in [trace.at_fault, entering, exited] {
        assert_eq!((hold.outer, hold.root, hold.directory), (before.outer, before.root, Some(before.directory)));
        assert_eq!(hold.imports, (before.imports.0, before.imports.1, before.imports.2, true));
        assert_eq!(hold.publications, trace.at_fault.publications);
    }
    let custody = |offset| Some((before.child.cursor, offset, true, before.child.files));
    assert_eq!(trace.at_fault.child_custody, custody(CHUNK));
    // Older published files and the current unsealed writer reach retirement together.
    assert_eq!(entering.child_custody, custody(retired_offset));
    assert_eq!(entering.remaining, Some(before.child.remaining));
    let entry = entering.entry.unwrap();
    assert_eq!(entry, trace.at_fault.entry.unwrap());
    assert_eq!(entry.0, before.child.entry);
    assert!(entry.3 && !entering.child_empty);
    assert_eq!(exited.child_custody, None);
    assert!(exited.child_empty && exited.entry.is_none() && exited.remaining.is_none());
    assert_eq!(entering.used.checked_sub(exited.used), Some(entry.2));
    assert_eq!(exited.terminals, (entering.terminals.0 + 1, entering.terminals.1 + 1));
    let (outer_empty, outer_used, terminals) = trace.after_outer.unwrap();
    assert!(outer_empty);
    assert_eq!(terminals, exited.terminals, "no second child retirement");
    assert!(exited.used.checked_sub(outer_used).is_some_and(|released| released >= exited.imports.2));
}

#[cfg(unix)]
fn append_byte_raw_q(
    p: &mut Publisher, key: &str, offset: usize,
    bytes: &[u8], after_encoded: impl FnOnce(&Collection, usize) -> usize,
) -> Result<(), Error> {
    let compact = p.compact.as_deref_mut().unwrap();
    if !compact.ready() { return Err(Error::Binding); }
    let Stage::Collecting(owner) = &mut compact.stage else { panic!("not collecting"); };
    // Same phase, resident allowances and per-frame debit as ordinary typed
    // append. This fixture is not an admission/quote for the byte adapter.
    let visits = compact.visits.checked_mul(bytes.len() as u64 + 1).ok_or(Error::Bounds)?;
    let result = owner.phase(compact.manifest_bytes, compact.collection_bytes, visits,
        append_apply_byte_raw(key, offset, bytes, after_encoded));
    if result.is_err() {
        compact.custody.as_mut().unwrap().state = CompactDirectoryState::Failed;
    }
    result
}

#[cfg(unix)]
#[test]
fn byte_raw_collector_replays_signed_zero_into_independent_installed_importer() {
    with_two_offset_publisher(|p| {
        let directory: Arc<dyn pllm_core::public_file::SnapshotDirectory> = owner(p).directory().clone();
        assert!(Arc::ptr_eq(&directory, &owner(p).payload().unwrap().directory));
        let fixture = QFixture::SignedZero;
        assert_eq!(fixture.raw(0).to_bits(), 0);
        assert_eq!(fixture.raw(CHUNK).to_bits(), 0x8000_0000);
        feed_replay_fixture(p, fixture, |p, key, offset, bytes| {
            if key != Q_WEIGHT { return p.append_compact_typed(key, offset, bytes); }
            append_byte_raw_q(p, key, offset, bytes, |_, offset| offset)?;
            let state = owner(p).payload().unwrap();
            assert_eq!(state.byte_raw_writer.is_some(), offset == 0);
            assert!(state.raw_writer.is_none());
            Ok(())
        }).unwrap();

        let collector = owner(p);
        let state = collector.payload().unwrap();
        let index = state.shapes.iter().position(|(key, _)| key == Q_WEIGHT).unwrap();
        let snapshot = &state.snapshots[index];
        let RawSnapshot::Bytes(raw) = &snapshot.raw else { panic!("byte snapshot not retained"); };
        let words = state.shapes[index].1.iter().product::<usize>();
        let mut expected = Sha256::new();
        for offset in [0, CHUNK] {
            for _ in 0..CHUNK.min(words - offset) {
                expected.update(fixture.raw(offset).to_bits().to_le_bytes());
            }
        }
        let expected: [u8; 32] = expected.finalize().into();
        assert_eq!((raw.size(), raw.digest()), ((words * 4) as u64, expected));
        assert_eq!((snapshot.encoded.digest(), snapshot.encoded.size()), fixture.file());
        let raw_backing = raw.backing().unwrap().unwrap();
        let encoded_backing = snapshot.encoded.backing().unwrap().unwrap();
        assert_ne!((raw_backing.device, raw_backing.file), (encoded_backing.device, encoded_backing.file));
        let tensor = &collector.manifest().tensors[Q_WEIGHT];
        assert_eq!((tensor.lower, tensor.upper, tensor.digest), (0, 0, fixture.file().0));
        assert_eq!((tensor.row_l1, tensor.row_squared_norm, tensor.row_l1_squared_sum),
            (Some(0), Some(0), Some(0)));
        assert!(tensor.public_q18.is_none());
        assert!(collector.manifest().norms.contains_key(Q_WEIGHT));

        let _raw = TwoOffsetScope::arm(state, fixture);
        TWO_OFFSET_REPLAY.with(|slot| {
            let mut w = slot.get().unwrap();
            w.byte_backing = Some(raw_backing);
            slot.set(Some(w));
        });
        let _import = InstalledScope::arm(state, CollectedReplayRows::Checked, fixture, None);
        collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
        let seal = p.seal(&[0, 1, 1, 2]);
        assert_eq!(collected_header_probe::step(), Some(Step::Reached), "{seal:?}");
        TWO_OFFSET_REPLAY.with(|slot| assert_eq!(slot.get().unwrap().next, ReplayStep::Reached));
        INSTALLED.with(|slot| assert!(slot.borrow().as_ref().unwrap().completed, "{seal:?}"));
        // The installed importer publication is the asserted boundary. Leave
        // the subsequent authenticated finish/lowering gates unchanged.
        assert!(seal.is_err(), "no authenticated lowering admission expected");
    });
}

#[cfg(unix)]
#[test]
fn byte_raw_collector_wrong_offset_after_encoded_append_retires_without_publication() {
    let mut retired = None;
    with_two_offset_publisher(|p| {
        let budget = owner(p).payload().unwrap().root.try_clone().unwrap();
        let directory = Arc::downgrade(owner(p).directory());
        let path = owner(p).directory().path().to_owned();
        let mut reached = false;
        let result = feed_replay_fixture(p, QFixture::SignedZero, |p, key, offset, bytes| {
            if key != Q_WEIGHT { return p.append_compact_typed(key, offset, bytes); }
            if offset == CHUNK {
                let collector = owner(p);
                let state = collector.payload().unwrap();
                assert_eq!(state.offset, CHUNK);
                assert!(!collector.manifest().tensors.contains_key(Q_WEIGHT));
                assert!(!collector.manifest().norms.contains_key(Q_WEIGHT));
                assert!(state.byte_raw_writer.is_some());
            }
            append_byte_raw_q(p, key, offset, bytes, |state, offset| {
                if offset == CHUNK {
                    assert_eq!(state.offset, CHUNK, "collector progress has not committed");
                    assert_eq!(state.snapshots.len(), state.cursor, "no Q snapshot published");
                    assert!(state.writer.is_some() && state.byte_raw_writer.is_some()
                        && state.raw_writer.is_none());
                    let norms = state.norms.as_ref().unwrap().pending_backing().unwrap().unwrap();
                    let (rows, _, block_rows) = state.requests[Q_WEIGHT];
                    assert_eq!(norms.blocks_len, rows.div_ceil(block_rows),
                        "real encoded scan consumed final frame");
                    assert!(norms.inner.is_none());
                    reached = true;
                    return offset - 1; // Actual ordered raw writer refuses and closes.
                }
                offset
            })
        });
        assert!(reached, "refusal must follow successful encoded append");
        assert_eq!(result, Err(Error::Bounds));
        let collector = owner(p);
        assert!(matches!(collector.payload(), Err(Error::Retired)));
        assert!(collector.manifest().tensors.is_empty() && collector.manifest().norms.is_empty());
        assert_eq!(append_byte_raw_q(p, Q_WEIGHT, CHUNK,
            &(-0.0f32).to_le_bytes(), |_, _| panic!("retired collector retried")), Err(Error::Binding));
        let compact = p.compact.as_deref_mut().unwrap();
        let Stage::Collecting(collector) = &mut compact.stage else { panic!("not collecting"); };
        assert_eq!(collector.phase(compact.manifest_bytes, compact.collection_bytes,
            compact.visits * 5, |_, _, _| -> Result<(), Error> {
                panic!("retired payload reentered the collecting phase")
            }), Err(Error::Retired));
        assert!(p.seal(&[0, 1, 1, 2]).is_err());
        retired = Some((budget, directory, path));
    });
    let (budget, directory, path) = retired.unwrap();
    assert!(directory.upgrade().is_none());
    assert!(!path.exists());
    assert_eq!(budget.budget().used_bytes(), observer_only_bytes());
}

#[test]
fn installed_seal_header_census_debits_exact_work_before_walk() {
    for one_short in [false, true] {
        with_two_offset_fixture(QFixture::NonzeroCarry, |publisher| {
            let facts = |publisher: &Publisher| {
                let installed = owner(publisher);
                let state = installed.payload().unwrap();
                let manifest = installed.manifest();
                let (original, guards) = installed.seal_census_parts_for_test();
                let budget = original.budget();
                assert!(std::ptr::eq(state.root.budget(), budget));
                let covers = guards.map(|guard| {
                    assert!(guard.is_for(budget));
                    assert!(guard.payload_bytes() > 0);
                    (guard as *const _, guard.payload_bytes(), guard.charged_bytes())
                });
                let custody = publisher.compact.as_deref().unwrap().custody.as_ref().unwrap();
                assert!(matches!(custody.state, CompactDirectoryState::Started));
                assert!(Arc::ptr_eq(installed.directory(), &custody.directory));
                assert_eq!(manifest.tensors.len(), state.shapes.len());
                assert!(!manifest.norms.is_empty());
                assert_eq!((state.cursor, state.offset), (state.shapes.len(), 0));
                assert_eq!(state.snapshots.len(), state.shapes.len());
                // Inspect cached metadata and live owner addresses only. The
                // tiny replay witness reads entire files; this probe must not.
                let snapshots = state.snapshots.iter().map(|snapshot| (
                    &snapshot.raw as *const _, snapshot.raw.size(), snapshot.raw.digest(),
                    &snapshot.encoded as *const _, snapshot.encoded.size(), snapshot.encoded.digest(),
                )).collect::<Vec<_>>();
                (
                    installed as *const _, state as *const _, budget as *const _, budget.used_bytes(),
                    covers, Arc::as_ptr(&custody.directory), snapshots,
                    (state.shapes.as_ptr(), state.shapes.clone()), state.requests.clone(),
                    state.gamma_keys.clone(), serde_json::to_vec(&(&manifest.tensors, &manifest.norms)).unwrap(),
                )
            };
            // Out-of-band checks of the live collection, not census work.
            let before = facts(publisher);
            super::super::seal_census_tests::check_installed_header_debit(owner(publisher), one_short);
            assert_eq!(facts(publisher), before);
            assert_eq!(collected_header_probe::step(), Some(Step::ConstructPublisher));
            // Fixture retires through Publisher::compact_retire after this callback.
        });
    }
}

fn replay_two_q_offsets(rows: Option<CollectedReplayRows>, fixture: QFixture, fault: Option<ReplayFault>) {
    with_two_offset_fixture(fixture, |publisher| {
        let _replay = TwoOffsetScope::arm(owner(publisher).payload().unwrap(), fixture);
        let _installed = rows.map(|rows| InstalledScope::arm(owner(publisher).payload().unwrap(), rows, fixture, fault));
        collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
        if let Some(fault) = fault {
            let seal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| publisher.seal(&[0, 1, 1, 2])));
            match fault {
                ReplayFault::KeyCopyRefusal => {
                    assert!(!PublicSourceImport::take_unconsumed_key_copy_refusal_for_tests());
                    assert_eq!(seal.expect("copy refusal returned without unwind"), Err(Error::Binding.to_string()));
                }
                ReplayFault::AppendUnwind => {
                    let panic = seal.expect_err("second Q append did not unwind");
                    let message = panic.downcast_ref::<&str>().copied()
                        .or_else(|| panic.downcast_ref::<String>().map(String::as_str));
                    assert_eq!(message, Some("candidate append retirement unwind"));
                }
                ReplayFault::TypedFinishRefusal => {
                    assert_eq!(seal.expect("typed finish returned without unwind"), Err(Error::Binding.to_string()));
                }
            }
            assert_eq!(collected_header_probe::step(), Some(Step::Reached));
            // The checked common hook rejects any interleaved/later raw read
            // while it awaits Q's second append, and the exact error/panic
            // above rules out mistaking such a hook assertion for the fault.
            TWO_OFFSET_REPLAY.with(|slot| assert_eq!(slot.get().unwrap().next, ReplayStep::Append(4096)));
            check_second_q_retirement(fault);
            return;
        }
        let seal = publisher.seal(&[0, 1, 1, 2]);
        let header_step = collected_header_probe::step();
        let replay_step = TWO_OFFSET_REPLAY.with(|slot| slot.get().unwrap().next);
        assert_eq!(
            (header_step, replay_step),
            (Some(Step::Reached), ReplayStep::Reached),
            "two-offset probe stopped at header {header_step:?}, Q replay {replay_step:?}: {seal:?}",
        );
        if rows.is_some() {
            INSTALLED.with(|slot| {
                let slot = slot.borrow();
                let w = slot.as_ref().unwrap();
                assert!(w.completed, "installed traversal did not complete: {seal:?}");
            });
            assert!(seal.is_err(), "installed replay must not admit authenticated lowering");
        }
        // Later seal result is outside this reachability probe.
    });
}

// Integrated replacement custody only. Test prefill, phase allowance, native
// endpoints, dispatch and retirement are not a funded publisher tariff.
const O_WEIGHT: &str = "model.layers.0.self_attn.o_proj.weight";

#[cfg(unix)]
fn o_raw(index: usize) -> f32 {
    match index {
        1 => -1.0 / 262144.0,
        0..=4095 => 1.0 / 262144.0,
        4096 => -128.0 / 262144.0,
        _ => -2.0 / 262144.0,
    }
}

// Independent integer oracle; no production encoder or float conversion.
#[cfg(unix)]
fn o_word(index: usize) -> [u8; 8] {
    let value: i64 = match index { 1 => -1, 0..=4095 => 1, 4096 => -128, _ => -2 };
    value.to_le_bytes()
}

#[cfg(unix)]
fn o_encoded() -> Vec<u8> { (0..4356).flat_map(o_word).collect() }

#[cfg(unix)]
struct GeometryWitness {
    root: usize,
    directory: usize,
    snapshots: usize,
    ordinal: usize,
    raw: FileFact,
    encoded: Option<FileFact>,
    next: ReplayStep,
    before: Option<CollectedReplayCheckpoint>,
    paths: usize,
    retained_reads: usize,
    retained_appends: usize,
    completed: bool,
}

#[cfg(unix)]
thread_local! {
    static GEOMETRY: RefCell<Option<GeometryWitness>> = const { RefCell::new(None) };
}

#[cfg(unix)]
struct GeometryScope;
#[cfg(unix)]
impl Drop for GeometryScope {
    fn drop(&mut self) {
        GEOMETRY.with(|slot| { slot.take(); });
        CONTAINED_SELECTOR.with(|slot| slot.set(None));
    }
}

#[cfg(unix)]
fn geometry_active() -> bool { GEOMETRY.with(|slot| slot.borrow().is_some()) }

#[cfg(unix)]
fn byte_fact(file: &PublicByteFile) -> FileFact {
    assert!(file.size() <= 34848);
    let mut bytes = vec![0; file.size() as usize];
    file.read(0, &mut bytes).unwrap();
    let backing = file.backing().unwrap().unwrap();
    FileFact { backing: (backing.device, backing.file), digest: file.digest(), bytes }
}

#[cfg(unix)]
fn geometry_retained(state: &Collection, key: &str, offset: usize, bytes: &[u8], read: bool) {
    GEOMETRY.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(w) = slot.as_mut() else { return };
        if key != O_WEIGHT { return; }
        assert_eq!(state.root.budget() as *const _ as usize, w.root);
        assert_eq!(Arc::as_ptr(&state.directory) as *const () as usize, w.directory);
        assert_eq!(state.snapshots.as_ptr() as usize, w.snapshots);
        assert!(state.geometry_active.is_none());
        let snapshot = &state.snapshots[w.ordinal];
        let RawSnapshot::Bytes(raw) = &snapshot.raw else { panic!("lost actual raw byte snapshot"); };
        assert_eq!(byte_fact(raw), w.raw);
        match (&snapshot.encoded, &w.encoded) {
            (EncodedSnapshot::Bytes(encoded), Some(expected)) => assert_eq!(byte_fact(encoded), *expected),
            (EncodedSnapshot::Commitment { .. }, None) => assert!(snapshot.encoded.backing().unwrap().is_none()),
            _ => panic!("unexpected collector encoded snapshot"),
        }
        assert_eq!(bytes, &w.raw.bytes[offset * 4..offset * 4 + bytes.len()]);
        if read { w.retained_reads += 1; } else { w.retained_appends += 1; }
    });
}

#[cfg(unix)]
fn geometry_installed_path(key: &str, offset: usize, path: InstalledRowPath) -> bool {
    GEOMETRY.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(w) = slot.as_mut() else { return false };
        if key == O_WEIGHT {
            assert_eq!(w.next, ReplayStep::Append(offset));
            assert_eq!(path, InstalledRowPath::Checked);
            w.paths += 1;
        }
        true
    })
}

#[cfg(unix)]
fn geometry_installed_read(replay: &CollectedReplay<'_>, key: &str, offset: usize) -> Result<(), Error> {
    if key != O_WEIGHT { return Ok(()); }
    GEOMETRY.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.next, ReplayStep::RawRead(offset));
        let actual = replay.checkpoint(key)?;
        assert_eq!((actual.root, actual.directory), (w.root, w.directory));
        assert_eq!((actual.child.cursor, actual.child.offset), (w.ordinal, offset));
        assert!(actual.child.published.is_none());
        if offset == 0 {
            assert!(!actual.child.writer && !actual.child.norm_scan);
            w.before = Some(actual);
        } else {
            assert_eq!(offset, CHUNK);
            assert_same_installed(w.before.as_ref().unwrap(), &actual);
            // O carries row statistics, but has no block-norm certificate.
            assert!(actual.child.writer && !actual.child.norm_scan);
            assert_eq!(actual.child.rows, (4, 66, 4, 66, 62 * 66 * 66));
        }
        w.next = ReplayStep::Append(offset);
        Ok(())
    })
}

#[cfg(unix)]
fn geometry_installed_append(replay: &CollectedReplay<'_>, key: &str, offset: usize,
    encoded: &EncodedSnapshot) -> Result<(), Error>
{
    if key != O_WEIGHT { return Ok(()); }
    GEOMETRY.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.next, ReplayStep::Append(offset));
        let actual = replay.checkpoint(key)?;
        let before = w.before.as_ref().unwrap();
        assert_same_installed(before, &actual);
        if offset == 0 {
            assert_eq!((actual.child.cursor, actual.child.offset), (w.ordinal, 4096));
            assert!(actual.child.writer && !actual.child.norm_scan);
            assert!(actual.child.published.is_none());
            assert_eq!(actual.child.files, before.child.files);
            assert_eq!(actual.child.remaining, before.child.remaining);
            assert_eq!(actual.child.rows, (4, 66, 4, 66, 62 * 66 * 66));
            w.next = ReplayStep::RawRead(CHUNK);
        } else {
            assert_eq!(offset, CHUNK);
            let expected = (<[u8; 32]>::from(Sha256::digest(o_encoded())), 34848);
            assert_eq!((encoded.digest(), encoded.size()), expected);
            assert_eq!(actual.child.published, Some(expected));
            assert_eq!((actual.child.cursor, actual.child.offset), (w.ordinal + 1, 0));
            assert!(!actual.child.writer && !actual.child.norm_scan);
            assert_eq!(actual.child.rows, (0, 0, 0, 0, 0));
            assert_eq!(actual.child.files, before.child.files + 1);
            assert_eq!(actual.child.remaining + 1, before.child.remaining);
            let published = replay.installed_published_file(key).expect("independent installed O file");
            assert_eq!((published.digest(), published.size()), expected);
            assert_eq!(published.max_i8_for_tests(), 128);
            let fact = FileFact::capture(&published);
            assert_eq!(fact.bytes, o_encoded());
            assert_eq!(fact.digest, expected.0);
            if let Some(collector) = &w.encoded {
                assert_ne!(fact.backing, collector.backing);
            }
            assert_ne!(fact.backing, w.raw.backing);
            w.next = ReplayStep::Reached;
        }
        Ok(())
    })
}

#[cfg(unix)]
fn append_geometry_o(p: &mut Publisher, offset: usize, bytes: &[u8], keep_encoded_file: bool,
    probe: impl FnOnce(&Collection, usize) -> usize) -> Result<(), Error>
{
    append_geometry_pair(p, O_WEIGHT, offset, bytes, keep_encoded_file, probe)
}

#[cfg(unix)]
fn append_geometry_pair(p: &mut Publisher, key: &str, offset: usize, bytes: &[u8], keep_encoded_file: bool,
    probe: impl FnOnce(&Collection, usize) -> usize) -> Result<(), Error>
{
    let compact = p.compact.as_deref_mut().unwrap();
    if !compact.ready() { return Err(Error::Binding); }
    let Stage::Collecting(owner) = &mut compact.stage else { return Err(Error::Binding); };
    let visits = compact.visits.checked_mul(bytes.len() as u64 + 1).ok_or(Error::Bounds)?;
    let result = owner.phase(compact.manifest_bytes, compact.collection_bytes, visits,
        append_apply_geometry_bytes(key, offset, bytes, keep_encoded_file, probe));
    if result.is_err() { compact.custody.as_mut().unwrap().state = CompactDirectoryState::Failed; }
    result
}

#[cfg(unix)]
fn feed_geometry_o(p: &mut Publisher, refuse: bool, keep_encoded_file: bool) -> Result<(), Error> {
    let shape = &p.shapes().iter().find(|(key, _)| key == O_WEIGHT).unwrap().1;
    assert_eq!(shape.as_slice(), &[66, 66]);
    let state = owner(p).payload().unwrap();
    assert!(!state.gamma_keys.contains(O_WEIGHT));
    assert!(!state.requests.contains_key(O_WEIGHT));
    feed_replay_fixture(p, QFixture::SignedZero, |p, key, offset, bytes| {
        if key != O_WEIGHT { return p.append_compact_typed(key, offset, bytes); }
        let bytes: Vec<_> = (offset..offset + bytes.len() / 4).flat_map(|i| o_raw(i).to_le_bytes()).collect();
        append_geometry_o(p, offset, &bytes, keep_encoded_file, |state, offset| {
            let active = state.geometry_active.as_ref().unwrap();
            assert_eq!(active.encoded.is_some(), keep_encoded_file);
            let (dispatch, end, row_sum, square, l1, energy) = active.candidate.observation();
            assert_eq!(dispatch, if offset == 0 { [0, 1, 1] } else { [0, 2, 2] });
            assert_eq!(end, if offset == 0 { 4096 } else { 4356 });
            if offset == 0 {
                assert_eq!((row_sum, square, l1, energy), (4, 4, 66, 62 * 66 * 66));
            } else {
                assert_eq!((row_sum, square), (0, 0));
            }
            assert_eq!(state.offset, offset, "collector commits only after raw append");
            assert_eq!(state.snapshots.len(), state.cursor);
            assert!(state.scan.is_none() && state.writer.is_none() && state.raw_writer.is_none());
            if refuse && offset == CHUNK { offset - 1 } else { offset }
        })?;
        let collector = owner(p);
        let state = collector.payload().unwrap();
        assert_eq!(state.geometry_active.is_some(), offset == 0);
        if offset == 0 {
            assert!(!collector.manifest().tensors.contains_key(O_WEIGHT));
            assert!(!collector.manifest().norms.contains_key(O_WEIGHT));
        }
        Ok(())
    })
}

#[cfg(target_os = "macos")]
pub(in crate::replicated_decoder::source::compact_publisher) fn with_geometry_byte_pair(
    body: impl FnOnce(&mut Publisher, &str),
) {
    let _probe = collected_header_probe::Scope::arm();
    retire_after(replay_publisher(66), |p| {
        p.compact_start().unwrap();
        feed_replay_fixture(p, QFixture::SignedZero, |p, key, offset, bytes| {
            if key != O_WEIGHT {
                return p.append_compact_typed(key, offset, bytes);
            }
            let bytes: Vec<_> = (offset..offset + bytes.len() / 4)
                .flat_map(|i| (if i == 0 { -0.0f32 } else { o_raw(i) }).to_le_bytes())
                .collect();
            append_geometry_o(p, offset, &bytes, true, |_, offset| offset)
        }).unwrap();
        body(p, O_WEIGHT);
    });
}

#[cfg(target_os = "macos")]
pub(in crate::replicated_decoder::source::compact_publisher) fn with_tied_geometry_pair(
    body: impl FnOnce(&mut Publisher, &str),
) {
    const EMBEDDING: &str = "model.embed_tokens.weight";
    let _probe = collected_header_probe::Scope::arm();
    // Explicit head width keeps attention projections small while the tied
    // embedding still crosses a slab boundary under the original append tariff.
    let publisher = replay_publisher_from_config(serde_json::json!({
        "model_type": "qwen3", "hidden_size": 130, "intermediate_size": 2,
        "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
        "head_dim": 2, "vocab_size": 131, "tie_word_embeddings": true,
        "hidden_act": "silu", "attention_bias": false,
        "max_position_embeddings": 64, "rope_theta": 10000,
        "rms_norm_eps": 0.000001, "attention_dropout": 0.0,
        "use_sliding_window": false, "use_cache": true, "max_window_layers": 1
    }));
    retire_after(publisher, |p| {
        p.compact_start().unwrap();
        let shape = |key: &str| p.shapes().iter().find(|(name, _)| name == key)
            .expect("tied fixture source shape").1.as_slice();
        assert_eq!(shape(EMBEDDING), &[131, 130]);
        assert_eq!(shape(Q_WEIGHT), &[2, 130]);
        // The shared feed gives this short Q projection zero words and gives
        // both Q/K RMSNorm gamma tensors unit words.
        let gamma_keys = &owner(p).payload().unwrap().gamma_keys;
        for key in ["model.layers.0.self_attn.q_norm.weight", "model.layers.0.self_attn.k_norm.weight"] {
            assert_eq!(shape(key), &[2]);
            assert!(gamma_keys.contains(key));
        }
        assert!(p.shapes().iter().all(|(key, _)| key != "lm_head.weight"));
        feed_replay_fixture(p, QFixture::SignedZero, |p, key, offset, bytes| {
            // Arm per frame so earlier successful appends cannot fill the
            // trace. The last point distinguishes admission from a refusal
            // inside the checked append, before the failed owner is retired.
            let root = owner(p).payload().unwrap().root.budget() as *const _ as usize;
            let admission = seal_resize_probe::arm(root);
            let (operation, result) = if key == EMBEDDING {
                let bytes: Vec<_> = (offset..offset + bytes.len() / 4)
                    .flat_map(|i| (if i == 0 { -0.0f32 } else { 0.25f32 }).to_le_bytes())
                    .collect();
                ("append_geometry_pair", append_geometry_pair(p, key, offset, &bytes, true, |_, offset| offset))
            } else {
                ("append_compact_typed", p.append_compact_typed(key, offset, bytes))
            };
            if let Err(error) = result {
                let trace = admission.trace();
                let last = trace.events[..trace.len].last().copied().flatten();
                let debit = trace.events[..trace.len].iter().flatten()
                    .find(|event| event.point == seal_resize_probe::Point::BeforeDebit);
                panic!(
                    "tied fixture {operation}: {error:?}; key={key}, word_offset={offset}, frame_bytes={}, \
                     last_phase_point={:?}, requested_work={:?}, ledger_before_debit(used,limit,burned)={:?}, \
                     ledger_at_last_point(used,limit,burned)={:?}",
                    bytes.len(), last.map(|event| event.point), debit.map(|event| event.visits),
                    debit.map(|event| event.ledger), last.map(|event| event.ledger),
                );
            }
            Ok(())
        }).unwrap();
        body(p, EMBEDDING);
    });
}

#[cfg(unix)]
#[test]
fn geometry_byte_o_actual_collection_custody_replays_into_independent_installed_file() {
    check_geometry_o_collection_replay(true);
}

#[cfg(unix)]
#[test]
fn geometry_byte_o_commitment_only_replays_into_independent_installed_file() {
    check_geometry_o_collection_replay(false);
}

#[cfg(unix)]
fn check_geometry_o_collection_replay(keep_encoded_file: bool) {
    let _probe = collected_header_probe::Scope::arm();
    retire_after(replay_publisher(66), |p| {
        p.compact_start().unwrap();
        feed_geometry_o(p, false, keep_encoded_file).unwrap();
        let collector = owner(p);
        let state = collector.payload().unwrap();
        let directory: Arc<dyn pllm_core::public_file::SnapshotDirectory> = collector.directory().clone();
        assert!(Arc::ptr_eq(&directory, &state.directory));
        let ordinal = state.shapes.iter().position(|(key, _)| key == O_WEIGHT).unwrap();
        let snapshot = &state.snapshots[ordinal];
        let RawSnapshot::Bytes(raw) = &snapshot.raw else { panic!("not retained raw bytes"); };
        let raw = byte_fact(raw);
        let expected = o_encoded();
        assert_eq!(expected.len(), 34848);
        let expected_digest: [u8; 32] = Sha256::digest(&expected).into();
        assert_eq!((snapshot.encoded.size(), snapshot.encoded.digest()), (34848, expected_digest));
        let encoded = match (&snapshot.encoded, keep_encoded_file) {
            (EncodedSnapshot::Bytes(file), true) => {
                let fact = byte_fact(file);
                assert_eq!(fact.bytes, expected);
                assert_ne!(raw.backing, fact.backing);
                Some(fact)
            }
            (EncodedSnapshot::Commitment { .. }, false) => {
                assert!(snapshot.encoded.backing().unwrap().is_none());
                None
            }
            _ => panic!("unexpected collector encoded snapshot"),
        };
        let expected_raw: Vec<_> = (0..4356).flat_map(|i| o_raw(i).to_le_bytes()).collect();
        assert_eq!(raw.bytes.len(), 17424);
        assert_eq!(raw.bytes, expected_raw);
        assert_eq!(raw.digest, <[u8; 32]>::from(Sha256::digest(&expected_raw)));
        assert_ne!(o_word(0), o_word(1));
        assert_ne!(o_word(4096), o_word(4097));
        let tensor = &collector.manifest().tensors[O_WEIGHT];
        assert_eq!(tensor.shape.as_slice(), &[66, 66]);
        assert_eq!((tensor.lower, tensor.upper, tensor.digest), (-128, 1, expected_digest));
        assert!(tensor.public_q18.is_none());
        assert!(!collector.manifest().norms.contains_key(O_WEIGHT));
        assert!(GEOMETRY.with(|slot| slot.replace(Some(GeometryWitness {
            root: state.root.budget() as *const _ as usize,
            directory: Arc::as_ptr(&state.directory) as *const () as usize,
            snapshots: state.snapshots.as_ptr() as usize, ordinal, raw, encoded,
            next: ReplayStep::RawRead(0), before: None, paths: 0,
            retained_reads: 0, retained_appends: 0, completed: false,
        }))).is_none());
        let _scope = GeometryScope;
        assert!(CONTAINED_SELECTOR.with(|slot| slot.replace(Some(CollectedReplayRows::Checked))).is_none());
        collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
        assert_eq!(p.seal(&[0, 1, 1, 2]), Err("PUMA truncation rejected: Binding".into()));
        assert_eq!(collected_header_probe::step(), Some(Step::Reached));
        GEOMETRY.with(|slot| {
            let slot = slot.borrow();
            let w = slot.as_ref().unwrap();
            assert!(w.completed);
            assert_eq!((w.retained_reads, w.retained_appends), (2, 2));
        });
        assert!(matches!(p.compact.as_deref().unwrap().stage, Stage::Retired));
        assert!(p.manifest().is_err());
    });
}

#[cfg(unix)]
#[test]
fn geometry_byte_o_commitment_only_rejects_changed_retained_f32_before_publication() {
    use crate::replicated_decoder::public_source::ordinary_encoded_writes_for_tests as observe_writes;

    struct ClearWrites;
    impl Drop for ClearWrites {
        fn drop(&mut self) { observe_writes(None); }
    }

    let _probe = collected_header_probe::Scope::arm();
    let mut retired = None;
    retire_after(replay_publisher(66), |p| {
        p.compact_start().unwrap();
        feed_geometry_o(p, false, false).unwrap();
        let compact = p.compact.as_deref_mut().unwrap();
        let Stage::Collecting(collector) = &mut compact.stage else { panic!("not collecting"); };
        let state = collector.payload().unwrap();
        let ordinal = state.shapes.iter().position(|(key, _)| key == O_WEIGHT).unwrap();
        let expected_publications = state.shapes[..ordinal].iter()
            .filter(|(key, _)| !state.gamma_keys.contains(key)).count();
        retired = Some((Arc::downgrade(collector.directory()), collector.directory().path().to_owned()));
        collector.phase(compact.manifest_bytes, compact.collection_bytes, compact.visits, |state, _, _| {
            let snapshot = &mut state.snapshots[ordinal];
            assert!(matches!(snapshot.encoded, EncodedSnapshot::Commitment { .. }));
            let raw = &snapshot.raw;
            let mut replacement = OrderedRawFileWriter::new(4356, Arc::clone(&state.directory))
                .map_err(typed_create_error)?;
            for (offset, words) in [(0, CHUNK), (CHUNK, 260)] {
                let mut bytes = vec![0; words * 4];
                raw.read_words(offset, &mut bytes)?;
                if offset == 0 {
                    // +1 → -1 Q18: in range; every absolute row statistic stays fixed.
                    assert_eq!(bytes[..4], o_raw(0).to_le_bytes());
                    bytes[3] ^= 0x80;
                }
                replacement.write(offset, &bytes).map_err(payload_raw_callback())?;
            }
            let replacement = replacement.finish().map_err(typed_finish_error)?;
            assert_ne!(raw.digest(), replacement.digest());
            snapshot.raw = RawSnapshot::Bytes(replacement);
            Ok(())
        }).unwrap();
        let before = PublicSourceImport::key_file_publications_for_tests();
        assert!(observe_writes(Some(Vec::new())).is_none());
        let _writes = ClearWrites;
        collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
        assert_eq!(p.seal(&[0, 1, 1, 2]), Err(Error::Binding.to_string()));
        let writes = observe_writes(None).unwrap();
        let tail = &writes[writes.len() - 2..];
        let mut expected = o_encoded();
        expected[..8].copy_from_slice(&(-1i64).to_le_bytes());
        for (event, offset, bytes) in [
            (&tail[0], 0, &expected[..CHUNK * 8]),
            (&tail[1], CHUNK, &expected[CHUNK * 8..]),
        ] {
            assert_eq!((event.1.as_str(), event.2, event.3, event.4),
                (O_WEIGHT, offset, bytes.len(), Sha256::digest(bytes).into()));
        }
        assert_eq!(PublicSourceImport::key_file_publications_for_tests() - before,
            expected_publications, "changed O never publishes");
        assert!(matches!(p.compact.as_deref().unwrap().stage, Stage::Retired));
    });
    let (directory, path) = retired.unwrap();
    assert!(directory.upgrade().is_none());
    assert!(!path.exists());
}

#[cfg(unix)]
#[test]
fn geometry_byte_o_raw_refusal_retires_actual_active_token_and_older_snapshots() {
    check_geometry_o_raw_refusal(true);
    check_geometry_o_raw_refusal(false);
}

#[cfg(unix)]
#[test]
fn geometry_byte_o_late_encoder_refusal_retires_without_publication() {
    for bad in [0x7fc0_0000u32, 0x4a80_0001] {
        let _probe = collected_header_probe::Scope::arm();
        let mut retired = None;
        let publications = PublicSourceImport::key_file_publications_for_tests();
        retire_after(replay_publisher(66), |p| {
            p.compact_start().unwrap();
            let budget = owner(p).payload().unwrap().root.try_clone().unwrap();
            let directory = Arc::downgrade(owner(p).directory());
            let path = owner(p).directory().path().to_owned();
            let mut first_frame = false;
            let mut tail = false;
            let result = feed_replay_fixture(p, QFixture::SignedZero, |p, key, offset, bytes| {
                if key != O_WEIGHT { return p.append_compact_typed(key, offset, bytes); }
                let mut frame: Vec<_> = (offset..offset + bytes.len() / 4)
                    .flat_map(|i| o_raw(i).to_le_bytes()).collect();
                if offset == 0 {
                    append_geometry_o(p, offset, &frame, true, |_, offset| offset)?;
                    first_frame = true;
                    return Ok(());
                }
                assert!(first_frame);
                assert_eq!((offset, frame.len()), (CHUNK, 260 * 4));
                let last = frame.len() - 4;
                frame[last..].copy_from_slice(&bad.to_le_bytes());
                tail = true;
                append_geometry_o(p, offset, &frame, true, |_, _| panic!("reached raw append"))
            });
            assert!(tail);
            assert_eq!(result, Err(Error::Bounds));
            let collector = owner(p);
            assert!(matches!(collector.payload(), Err(Error::Retired)));
            assert!(collector.manifest().tensors.is_empty() && collector.manifest().norms.is_empty());
            assert_eq!(append_geometry_o(p, CHUNK, &o_raw(CHUNK).to_le_bytes(), true,
                |_, _| panic!("retired scanner reentered")), Err(Error::Binding));
            assert!(p.seal(&[0, 1, 1, 2]).is_err());
            assert!(p.manifest().is_err());
            retired = Some((budget, directory, path));
        });
        let (budget, directory, path) = retired.unwrap();
        assert!(directory.upgrade().is_none());
        assert!(!path.exists());
        assert_eq!(budget.budget().used_bytes(), observer_only_bytes());
        assert_eq!(PublicSourceImport::key_file_publications_for_tests(), publications);
    }
}

#[cfg(unix)]
fn check_geometry_o_raw_refusal(keep_encoded_file: bool) {
    let _probe = collected_header_probe::Scope::arm();
    let mut retired = None;
    retire_after(replay_publisher(66), |p| {
        p.compact_start().unwrap();
        let budget = owner(p).payload().unwrap().root.try_clone().unwrap();
        let directory = Arc::downgrade(owner(p).directory());
        let path = owner(p).directory().path().to_owned();
        assert_eq!(feed_geometry_o(p, true, keep_encoded_file), Err(Error::Bounds));
        let collector = owner(p);
        assert!(matches!(collector.payload(), Err(Error::Retired)));
        assert!(collector.manifest().tensors.is_empty() && collector.manifest().norms.is_empty());
        assert_eq!(append_geometry_o(p, CHUNK, &o_raw(CHUNK).to_le_bytes(), keep_encoded_file,
            |_, _| panic!("retired token reentered")), Err(Error::Binding));
        assert!(p.seal(&[0, 1, 1, 2]).is_err());
        retired = Some((budget, directory, path));
    });
    let (budget, directory, path) = retired.unwrap();
    assert!(directory.upgrade().is_none());
    assert!(!path.exists());
    assert_eq!(budget.budget().used_bytes(), observer_only_bytes());
}
