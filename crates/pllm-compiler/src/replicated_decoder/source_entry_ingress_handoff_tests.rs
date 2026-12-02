//! Source-only custody tests. These do not claim checkpoint scanner provenance
//! or exercise a projection/numeric backend.
use super::*;
use std::cell::Cell;
use std::rc::Rc;
use std::sync::Mutex;

#[cfg(test)]
#[path = "source_entry_ingress_retirement_tests.rs"]
mod retirement_tests;

fn begin() -> SourceHeaderEntry {
    let config = br#"{"model_type":"qwen2","hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":3,"max_position_embeddings":16,"rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"rope_theta":10000.0}"#;
    let experiment = serde_json::to_vec(&serde_json::json!({
        "schema": "pllm.experiment.v1", "name": "private-collector-handoff",
        "pipeline": {"model": {"source": "original-tiny-source"}, "components": {
            "linear": {"component": crate::replicated_decoder::sdk::PROTOCOL,
                "params": {"weights": "public", "range_policy": "checked",
                    "max_abs_activation": 1, "storage": "compact"}}}},
        "deployment": {"kind": "local", "root": "."},
        "budget": {"requests": 1, "max_input_tokens": 4, "max_new_tokens": 2}
    })).unwrap();
    SourceHeaderEntry::begin(&experiment, config, 4, 2, [1; 32], [2; 32], [3; 32]).unwrap()
}

#[test]
fn norm_candidate_handoff_preserves_genuine_origin_and_concrete_directory() {
    for wrapped in [false, true] {
        let super::super::Pending { directory, importer, original, manifest, raw, limits,
            storage, registry, imports, controller, root } =
            super::super::tests::backing_candidate_pending(wrapped, false);
        // Fresh candidate construction from intact real ingress owners, not a
        // Legacy Pending relabel, fake grant or empty-source authentication.
        drop(importer);
        drop((registry, imports));
        let original_plan = original.plan() as *const _;
        let original_budget = original.budget() as *const _;
        let concrete = Arc::clone(directory.as_ref().unwrap());
        let directory_prepaid = concrete.directory_tail_for_tests().unwrap();
        let directory_address = Arc::as_ptr(&concrete);
        let config_address = manifest.payload().config.as_ptr();
        let before = cumulative_used(&original, limits).unwrap();
        let mut entry = OwnedSourceIngress { directory, original, raw, limits,
            storage, controller, root }.into_pending_candidate(manifest).unwrap();
        let pending = entry.0.as_ref().unwrap();
        assert_eq!(pending.original.plan() as *const _, original_plan);
        assert_eq!(pending.original.budget() as *const _, original_budget);
        assert_eq!(pending.manifest.payload().config.as_ptr(), config_address);
        assert_eq!(Arc::as_ptr(pending.directory.as_ref().unwrap()), directory_address);
        pending.importer.require_contained_norms(pending.root.budget()).unwrap();
        assert!(cumulative_used(&pending.original, limits).unwrap() > before);
        assert!(concrete.source_sponsor_for_tests().is_none(),
            "norm completion does not install a PUBLIC tail or fund finalization");
        assert_eq!(concrete.directory_tail_for_tests(), Some(directory_prepaid));
        // Actual payload retires while its original controller/root/import
        // owners still exist. No cleanup-failure/opaque allocator claim.
        let super::super::Pending { directory, importer, original, manifest, raw, limits: _,
            storage: _, registry, imports, controller, root } = entry.0.take().unwrap();
        drop(importer);
        assert!(imports.is_for(root.budget()));
        if wrapped { concrete.retire().unwrap(); }
        drop((directory, concrete, original, manifest, raw, registry, imports, controller, root));
    }
}

#[test]
fn handoff_moves_original_plan_header_payload_and_covering_lease() {
    let header = begin();
    let counter = header.root.try_clone().unwrap();
    let plan = header.original.plan() as *const _;
    let directory = Arc::as_ptr(header.directory());
    let source = header.manifest.source;
    let configuration = header.manifest.config.as_ptr();
    // This is a heap-allocation identity check, not the address of a moved Vec
    // header and not a checkpoint provenance or runtime authority assertion.
    struct HeapPayload {
        bytes: Vec<u8>,
        owner: Rc<()>,
    }
    let mut bytes = Vec::with_capacity(29);
    bytes.extend_from_slice(&[7u8; 13]);
    let backing = (bytes.as_ptr(), bytes.len(), bytes.capacity());
    let owner = Rc::new(());
    let unique_owner = Rc::downgrade(&owner);
    let payload = HeapPayload { bytes, owner };
    let collector = header.collect(1024, 4096, 1, |_, _| Ok(payload)).unwrap();
    let old_payload_bytes = collector.header.collection_charge.payload_bytes();
    let retained = collector.into_retained().unwrap();
    assert_eq!(retained.header.original.plan() as *const _, plan);
    assert_eq!(Arc::as_ptr(retained.header.directory()), directory);
    assert_eq!(retained.header.manifest.source, source);
    assert_eq!(retained.header.manifest.config.as_ptr(), configuration);
    let moved = &retained.retained.payload;
    assert_eq!((moved.bytes.as_ptr(), moved.bytes.len(), moved.bytes.capacity()), backing);
    assert_eq!(moved.bytes.as_slice(), &[7; 13]);
    assert_eq!(Rc::as_ptr(&moved.owner), unique_owner.as_ptr());
    assert_eq!(Rc::strong_count(&moved.owner), 1);
    assert!(retained.retained.charge.is_for(counter.budget()));
    assert!(retained.retained.charge.payload_bytes() >= old_payload_bytes);
    assert_eq!(retained.header.collection_charge.payload_bytes(), 0);
    drop(retained);
    assert!(unique_owner.upgrade().is_none());
}

#[test]
fn foreign_collection_lease_is_not_adopted_even_with_equal_source_bytes() {
    let header = begin();
    let foreign = begin();
    assert_eq!(header.manifest.source, foreign.manifest.source);
    assert_eq!(header.manifest.config, foreign.manifest.config);
    let mut collector = header.collect(1024, 4096, 1, |_, _| Ok(())).unwrap();
    collector.header.collection_charge = foreign.root.charge_external(4096).unwrap();
    assert!(matches!(collector.into_retained(), Err(Error::Binding)));
}

#[test]
fn foreign_original_source_is_not_adopted_even_with_equal_header() {
    let header = begin();
    let foreign = begin();
    let mut collector = header.collect(1024, 4096, 1, |_, _| Ok(())).unwrap();
    collector.header.original = foreign.original;
    assert!(matches!(collector.into_retained(), Err(Error::Binding)));
}

pub(in crate::replicated_decoder) use crate::original_import::test_support::DropProbe;
use crate::original_import::test_support::{DropTrace, DropTraceState, PayloadDrop, ProbeKind};

struct Observe {
    directory: std::sync::Weak<snapshot_directory::OwnedSnapshotDirectory>,
    trace: Arc<DropTrace>,
}
impl Drop for Observe {
    fn drop(&mut self) {
        let directory_live = self.directory.upgrade().is_some();
        let mut trace = self.trace.lock();
        assert!(trace.payload.is_none());
        trace.payload = Some(PayloadDrop {
            at: trace.tick(),
            covering_lease_live: trace.covering_lease_live,
            header_live: trace.header_live,
            directory_live,
        });
    }
}

fn observed() -> (SourceCollector<Observe>, OwnedBudget, Arc<DropTrace>) {
    let mut header = begin();
    let counter = header.root.try_clone().unwrap();
    let directory = Arc::downgrade(header.directory());
    let trace = Arc::new(DropTrace {
        counter: counter.try_clone().unwrap(),
        state: Mutex::new(DropTraceState {
            next: 0,
            covering_lease_live: true,
            header_live: true,
            payload: None,
            lease_retiring_at: None,
            header_retiring_at: None,
            before_guard_used: None,
            at_header_used: None,
            after_guard_used: None,
            lease_retired_at: None,
        }),
    });
    header.header_drop_probe = Some(DropProbe { trace: Arc::clone(&trace), kind: ProbeKind::Header });
    header.collection_drop_probe = Some(DropProbe { trace: Arc::clone(&trace), kind: ProbeKind::CoveringLease });
    let observed = Arc::clone(&trace);
    let collector = header.collect(1024, 4096, 1, |_, _| Ok(Observe {
        directory, trace: observed,
    })).unwrap();
    assert!(collector.header.collection_charge.is_for(counter.budget()));
    (collector, counter, trace)
}

fn assert_payload_preceded_covering_guard(trace: &DropTrace) -> PayloadDrop {
    let trace = trace.snapshot();
    let payload = trace.payload.expect("payload destructor was observed");
    assert!(payload.covering_lease_live, "exact covering guard must still be LIVE");
    assert!(payload.at < trace.lease_retiring_at.unwrap());
    assert!(!trace.covering_lease_live);
    payload
}

#[test]
fn handoff_refusal_drops_payload_before_header_and_original_lease() {
    let (collector, counter, trace) = observed();
    let outside = counter.charge_external(
        MAX_PROGRAM_BYTES - counter.budget().used_bytes() - size_of::<OwnedExternalCharge>(),
    ).unwrap();
    assert!(matches!(collector.into_retained(), Err(Error::Bounds)));
    let payload = assert_payload_preceded_covering_guard(&trace);
    assert!(payload.directory_live);
    assert!(payload.header_live);
    // Header's first-field witness has not retired when payload runs; its
    // controller/charges are later fields and therefore have not retired either.
    assert!(payload.at < trace.snapshot().header_retiring_at.unwrap());
    drop(outside);
}

#[test]
fn capsule_only_unwind_drops_payload_before_header_and_original_lease() {
    let (collector, counter, trace) = observed();
    let retained = collector.into_retained().unwrap();
    assert!(retained.retained.charge.is_for(counter.budget()));
    assert!(retained.retained.charge_drop_probe.is_some());
    assert!(Arc::ptr_eq(&retained.retained.charge_drop_probe.as_ref().unwrap().trace, &trace));
    assert!(retained.header.collection_drop_probe.is_none());
    assert_eq!(retained.header.collection_charge.payload_bytes(), 0);
    let exact_covering_charge = retained.retained.charge.charged_bytes();
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _retained = retained;
        panic!("capsule-only cancellation, not downstream feed unwind");
    }));
    assert!(unwind.is_err());
    let payload = assert_payload_preceded_covering_guard(&trace);
    assert!(payload.directory_live);
    assert!(payload.header_live);
    let trace = trace.snapshot();
    assert!(payload.at < trace.header_retiring_at.unwrap());
    assert!(trace.lease_retiring_at.unwrap() < trace.header_retiring_at.unwrap());
    // These probes are adjacent to the one actual guard: PayloadLease's last
    // field drops, then the header's first-field probe runs. No header fields,
    // controller or other reservations retire between these two observations.
    assert_eq!(
        trace.before_guard_used.unwrap().checked_sub(trace.at_header_used.unwrap()),
        Some(exact_covering_charge),
    );
}

#[test]
fn real_finish_pre_feed_failure_retains_lease_not_header_until_payload_drop() {
    let (collector, _counter, trace) = observed();
    let fed = Cell::new(false);
    // Real consuming finish with empty records: observe PRE-FEED failure only.
    // No independent site/factory probe here: funding can also refuse before
    // registry validation. Neither validation nor importer creation is proved.
    let result = collector.finish(|_, _| {
        fed.set(true);
        panic!("pre-feed fixture unexpectedly reached feed");
    });
    assert!(result.is_err());
    assert!(!fed.get());
    let payload = assert_payload_preceded_covering_guard(&trace);
    assert!(!payload.header_live, "ordinary finish does not retain the header capsule on error");
    assert!(!payload.directory_live, "this test payload owns no directory reference");
    assert!(trace.snapshot().header_retiring_at.unwrap() < payload.at);
    // Actual Collection retains its own directory. That separate ownership is
    // not a guarantee that future projection outputs retain header/controller.
}

// The independent real-publisher cases below require successful importer append;
// the pre-feed case above does not stand in for those later stages.

#[derive(Clone, Copy)]
enum FeedFault {
    Error,
    Unwind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PendingAllocations {
    raw_heap: (usize, usize, usize),
    original_config: (usize, usize),
    manifest_config_heap: (usize, usize, usize),
    controller_bytes: usize,
    budget: usize,
}

struct RealFeedState {
    fault: FeedFault,
    trace: std::cell::RefCell<Option<Arc<DropTrace>>>,
    norm_names: std::cell::RefCell<std::collections::BTreeSet<String>>,
    reached: Cell<bool>,
    allocations: Cell<Option<PendingAllocations>>,
    retirement_allocations: Cell<Option<PendingAllocations>>,
    first_raw_backing: Cell<Option<(u64, u64)>>,
    dropped_raw_backing: Cell<Option<(u64, u64)>>,
    snapshot_heap: Cell<Option<(usize, usize, usize)>>,
    dropped_snapshot_heap: Cell<Option<(usize, usize, usize)>>,
    directory: std::cell::RefCell<Option<std::sync::Weak<snapshot_directory::OwnedSnapshotDirectory>>>,
    exact_covering_charge: Cell<Option<usize>>,
    used_before_debit: Cell<Option<u64>>,
    used_after_debit: Cell<Option<u64>>,
    used_at_pending_retirement: Cell<Option<u64>>,
    pending_retired_at: Cell<Option<usize>>,
}

thread_local! {
    // At most one explicitly armed fixture on this test thread; no cross-test
    // failure switch, owner registry, source factory or retained Pending handle.
    static REAL_FEED: std::cell::RefCell<Option<Rc<RealFeedState>>> = const { std::cell::RefCell::new(None) };
}

struct RealFeedScope(Rc<RealFeedState>);
impl RealFeedScope {
    fn arm(fault: FeedFault) -> Self {
        let state = Rc::new(RealFeedState {
            fault,
            trace: std::cell::RefCell::new(None),
            norm_names: std::cell::RefCell::new(std::collections::BTreeSet::new()),
            reached: Cell::new(false),
            allocations: Cell::new(None),
            retirement_allocations: Cell::new(None),
            first_raw_backing: Cell::new(None),
            dropped_raw_backing: Cell::new(None),
            snapshot_heap: Cell::new(None),
            dropped_snapshot_heap: Cell::new(None),
            directory: std::cell::RefCell::new(None),
            exact_covering_charge: Cell::new(None),
            used_before_debit: Cell::new(None),
            used_after_debit: Cell::new(None),
            used_at_pending_retirement: Cell::new(None),
            pending_retired_at: Cell::new(None),
        });
        REAL_FEED.with(|slot| {
            let mut slot = slot.borrow_mut();
            assert!(slot.is_none(), "nested real feed fixture is forbidden");
            *slot = Some(Rc::clone(&state));
        });
        Self(state)
    }
}
impl Drop for RealFeedScope {
    fn drop(&mut self) {
        REAL_FEED.with(|slot| {
            let armed = slot.borrow_mut().take().unwrap();
            assert!(Rc::ptr_eq(&armed, &self.0));
        });
    }
}

fn real_state(budget: &pllm_garble::shared_allocation::Budget) -> Option<Rc<RealFeedState>> {
    REAL_FEED.with(|slot| {
        let state = slot.borrow().as_ref().map(Rc::clone)?;
        let matches = state.trace.borrow().as_ref()
            .is_some_and(|trace| std::ptr::eq(trace.counter.budget(), budget));
        matches.then_some(state)
    })
}

pub(in crate::replicated_decoder) fn real_fixture_matches(budget: &pllm_garble::shared_allocation::Budget) -> bool {
    real_state(budget).is_some()
}

pub(in crate::replicated_decoder) fn real_payload_probe_armed(budget: &pllm_garble::shared_allocation::Budget) -> bool {
    real_state(budget).is_some_and(|state| state.reached.get())
}

pub(in crate::replicated_decoder) fn observe_real_collector<T>(owner: &mut SourceCollector<T>) {
    REAL_FEED.with(|slot| {
        let state = slot.borrow().as_ref().map(Rc::clone);
        let Some(state) = state else { return };
        assert!(state.trace.borrow().is_none(), "one real collector per fixture");
        let trace = Arc::new(DropTrace {
            // This real same-counter handle's control charge stays in both sides
            // of every measured baseline; it is not free capacity or a new root.
            counter: owner.header.clone_collection_budget().unwrap(),
            state: Mutex::new(DropTraceState {
                next: 0,
                covering_lease_live: true,
                header_live: true,
                payload: None,
                lease_retiring_at: None,
                header_retiring_at: None,
                before_guard_used: None,
                at_header_used: None,
                after_guard_used: None,
                lease_retired_at: None,
            }),
        });
        let names = owner.header.original.plan().prefill.operations.iter()
            .filter(|op| op.operator == pllm_models::ModelOperator::RmsNorm)
            .map(|op| op.attributes["weight"].as_str().unwrap().to_owned())
            .collect();
        *state.norm_names.borrow_mut() = names;
        *state.directory.borrow_mut() = Some(Arc::downgrade(owner.header.directory()));
        owner.header.header_drop_probe = Some(DropProbe { trace: Arc::clone(&trace), kind: ProbeKind::Header });
        owner.header.collection_drop_probe = Some(DropProbe { trace: Arc::clone(&trace), kind: ProbeKind::CoveringLease });
        owner.header.collection_after_drop_probe = Some(DropProbe { trace: Arc::clone(&trace), kind: ProbeKind::AfterCoveringLease });
        *state.trace.borrow_mut() = Some(trace);
    });
}

pub(super) fn note_real_covering_charge(charge: &OwnedExternalCharge) {
    if let Some(state) = real_state(charge.budget()) {
        assert!(state.exact_covering_charge.replace(Some(charge.charged_bytes())).is_none());
    }
}

fn pending_allocations(pending: &super::super::Pending) -> Option<PendingAllocations> {
    let raw = match &pending.raw {
        SourceIngressRaw::CollectedHeader(raw) => raw,
        SourceIngressRaw::Wire(_) => return None,
    };
    if !std::ptr::eq(raw.budget(), pending.root.budget())
        || !std::ptr::eq(pending.original.budget(), pending.root.budget())
        || !pending.controller.is_for(pending.root.budget())
    {
        return None;
    }
    let raw_heap = raw.payload().raw_owner().payload();
    let config = pending.original.raw_configuration();
    let manifest_config = &pending.manifest.payload().config;
    if raw_heap.is_empty() || config.is_empty() || manifest_config.is_empty() { return None }
    Some(PendingAllocations {
        raw_heap: (raw_heap.as_ptr() as usize, raw_heap.len(), raw_heap.capacity()),
        original_config: (config.as_ptr() as usize, config.len()),
        manifest_config_heap: (manifest_config.as_ptr() as usize, manifest_config.len(), manifest_config.capacity()),
        controller_bytes: pending.controller.charged_bytes(),
        budget: pending.root.budget() as *const _ as usize,
    })
}

/// Exact allocation-free readback through the existing SAME-source bootstrap
/// query. Only reduce the query's work ceiling; never raise limits or construct
/// anything. Work means ceiling <= used; Ok/Quote mean ceiling > used. Quote
/// is mapped only after the remaining-ledger check, not itself a debit or proof
/// of a particular bootstrap quote failure reason.
fn cumulative_used(original: &OriginalSourcePlan, limits: original_source::Limits) -> Result<u64, original_source::Error> {
    fn above_used(original: &OriginalSourcePlan, mut limits: original_source::Limits, ceiling: u64) -> Result<bool, original_source::Error> {
        limits.max_work = ceiling;
        match original.lower_bootstrap_bytes(limits) {
            Err(original_source::Error::Work) => Ok(false),
            Ok(_) | Err(original_source::Error::Quote) => Ok(true),
            Err(other) => Err(other),
        }
    }
    if !above_used(original, limits, limits.max_work)? { return Err(original_source::Error::Work) }
    let (mut low, mut high) = (0, limits.max_work);
    while low < high {
        let mid = low + (high - low) / 2;
        if above_used(original, limits, mid)? { high = mid } else { low = mid + 1 }
    }
    low.checked_sub(1).ok_or(original_source::Error::Work)
}

const FEED_DEBIT: u64 = 7;
const FEED_PANIC: &str = "real first successful F32 read and importer append";

pub(in crate::replicated_decoder) fn after_real_import_append(
    import: &mut SourceRequestImport,
    backing: pllm_core::public_file::FileBacking,
    snapshot_heap: (usize, usize, usize),
) -> Result<(), Error> {
    let pending = import.0.as_ref().expect("successful append retains real Pending");
    let Some(state) = real_state(pending.root.budget()) else { return Ok(()) };
    assert!(!state.reached.replace(true), "inject only after the FIRST successful append");
    assert!(snapshot_heap.0 != 0 && snapshot_heap.1 > 0 && snapshot_heap.2 >= snapshot_heap.1);
    state.allocations.set(Some(pending_allocations(pending).expect("genuine same-root Pending allocations")));
    state.first_raw_backing.set(Some((backing.device, backing.file)));
    state.snapshot_heap.set(Some(snapshot_heap));
    let used = cumulative_used(&pending.original, pending.limits).unwrap();
    state.used_before_debit.set(Some(used));
    // Positive genuine debit on the original ledger, using its original
    // controller. This test-only observation does not claim late-error burn.
    pending.original.prepay_primitive_work(&pending.controller, FEED_DEBIT).unwrap();
    state.used_after_debit.set(Some(cumulative_used(&pending.original, pending.limits).unwrap()));
    match state.fault {
        FeedFault::Error => Err(Error::Binding),
        FeedFault::Unwind => panic!("{FEED_PANIC}"),
    }
}

pub(in crate::replicated_decoder) fn observe_real_payload_drop(
    budget: &pllm_garble::shared_allocation::Budget,
    backing: Option<pllm_core::public_file::FileBacking>,
    heap: (usize, usize, usize),
) {
    let state = real_state(budget).unwrap();
    state.dropped_raw_backing.set(backing.map(|backing| (backing.device, backing.file)));
    state.dropped_snapshot_heap.set(Some(heap));
    let trace = state.trace.borrow();
    let trace = trace.as_ref().unwrap();
    // Release the temporary directory owner before taking the observation lock.
    let directory_live = state.directory.borrow().as_ref().and_then(std::sync::Weak::upgrade).is_some();
    let mut trace = trace.lock();
    assert!(trace.payload.is_none());
    trace.payload = Some(PayloadDrop {
        at: trace.tick(),
        covering_lease_live: trace.covering_lease_live,
        header_live: trace.header_live,
        // Actual Collection and its snapshots retain their directory, unlike
        // the generic pre-feed fixture. No header-custody inference follows.
        directory_live,
    });
}

struct PendingRetiredProbe(Rc<RealFeedState>);
impl Drop for PendingRetiredProbe {
    fn drop(&mut self) {
        let trace = self.0.trace.borrow();
        self.0.pending_retired_at.set(Some(trace.as_ref().unwrap().tick()));
    }
}

// For these two injected cases only: move a NONOWNING witness beside the actual
// whole Pending. The tuple drops Pending first using its existing field order
// (including original config, raw and controller), then records its retirement.
// Normal unarmed test drops remain ordinary Option field drops. This does not
// observe an append error that has already dropped Pending internally.
// Canonical Drop calls this after candidate inner retirement. Candidate captures
// therefore describe surviving outer metadata; Legacy retirement is a no-op.
pub(in crate::replicated_decoder) fn observe_source_request_import_drop(import: &mut SourceRequestImport) {
    let state = import.0.as_ref().and_then(|pending| real_state(pending.root.budget()))
        .filter(|state| state.reached.get());
    if let Some(state) = state {
        let pending = import.0.as_ref().unwrap();
        // Record, do not assert/panic during the injected unwind.
        state.retirement_allocations.set(pending_allocations(pending));
        state.used_at_pending_retirement.set(cumulative_used(&pending.original, pending.limits).ok());
        let owners_and_witness = (import.0.take().unwrap(), PendingRetiredProbe(state));
        drop(owners_and_witness);
    }
}

fn real_compact_fixture() -> (Vec<u8>, &'static [u8]) {
    let config = br#"{"model_type":"qwen2","hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":3,"max_position_embeddings":16,"rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"rope_theta":10000.0}"#;
    let experiment = serde_json::to_vec(&serde_json::json!({
        "schema": "pllm.experiment.v1", "name": "real-compact-feed-custody",
        "pipeline": {"model": {"source": "original-tiny-source"}, "components": {
            "linear": {"component": crate::replicated_decoder::sdk::PROTOCOL,
                "params": {"weights": "public", "range_policy": "checked",
                    "max_abs_activation": 1, "storage": "compact"}}}},
        "deployment": {"kind": "local", "root": "."},
        "budget": {"requests": 1, "max_input_tokens": 1, "max_new_tokens": 2}
    })).unwrap();
    (experiment, config)
}

fn real_compact_header() -> SourceHeaderEntry {
    let (experiment, config) = real_compact_fixture();
    SourceHeaderEntry::begin(
        &experiment, config, 1, 2, [1; 32], [2; 32], [3; 32],
    ).unwrap()
}

fn real_publisher(fault: FeedFault) -> (crate::replicated_decoder::source::Publisher, RealFeedScope) {
    let scope = RealFeedScope::arm(fault);
    let (experiment, config) = real_compact_fixture();
    let mut publisher = crate::replicated_decoder::source::Publisher::from_compact_source_request(
        &experiment, config, 1, 2, [2; 32], [3; 32],
    ).expect("tiny REAL compact fixture must fit existing quotes; do not raise caps");
    for index in 0..publisher.shapes().len() {
        let (name, shape) = &publisher.shapes()[index];
        let name = name.clone();
        let count = shape.iter().product::<usize>();
        assert!((1..=4096).contains(&count), "bounded tiny fixture only");
        let value = if scope.0.norm_names.borrow().contains(&name) { 1f32 } else { 0f32 };
        let mut frame = Vec::with_capacity(count * 4);
        for _ in 0..count { frame.extend_from_slice(&value.to_le_bytes()); }
        publisher.append(&name, 0, &frame).expect("genuine original-F32 collection must fit existing quote");
    }
    (publisher, scope)
}

#[test]
fn genuine_compact_collection_storage_exact_and_one_short() {
    use crate::replicated_decoder::source::{BoundedCollection, Publisher};
    use seal_resize_probe::Point::*;

    let slots = 3 * size_of::<SourceCollector<BoundedCollection>>();
    for one_short in [false, true] {
        let mut header = real_compact_header();
        let (m, c, visits, factory) = Publisher::ordinary_collection_for_test(&mut header).unwrap();
        assert!(visits > 0);
        let observer = header.clone_collection_budget().unwrap();
        let budget = observer.budget();
        assert!(std::ptr::eq(budget, header.original().budget()));
        let ledger = header.original().observe_append_ledger_for_test();
        let before = ledger.snapshot().unwrap();
        let debited = (before.0.checked_add(visits).unwrap(), before.1, false);
        assert!(!before.2 && debited.0 <= before.1);
        let directory = Arc::downgrade(header.directory());

        // Same-root test pressure, not an allocation or a new constructor quote.
        let mut outside = observer.charge_external(0).unwrap();
        let old = [header.manifest_charge.payload_bytes(), header.collection_charge.payload_bytes()];
        let next = [old[0].max(m), old[1].max(c.checked_add(slots).unwrap())];
        let total = |used: usize| used - old[0] - old[1] + next[0] + next[1];
        let target = MAX_PROGRAM_BYTES + usize::from(one_short);
        outside.resize_payload(target.checked_sub(total(budget.used_bytes())).unwrap()).unwrap();
        let used = budget.used_bytes();
        let peak = budget.admitted_peak_bytes();
        assert_eq!(total(used), target);

        let root = budget as *const _ as usize;
        let scope = seal_resize_probe::arm(root);
        let entered = Cell::new(false);
        let result = header.collect(m, c, visits, |original, records| {
            assert!(!entered.replace(true));
            assert_eq!(scope.trace().events[6].unwrap().point, AfterPeak);
            assert_eq!(ledger.snapshot().unwrap(), debited);
            assert!(records.tensors.is_empty() && records.norms.is_empty());
            assert_eq!(budget.used_bytes(), target);
            let payload = factory(original, records)?;
            // Local scratch may retire; it does not shrink the installed charge.
            assert_eq!(budget.used_bytes(), target);
            Ok(payload)
        });

        let trace = scope.trace();
        assert!(!trace.overflow);
        if one_short {
            assert!(matches!(result, Err(Error::Bounds)));
            assert!(!entered.get());
            assert_eq!(trace.len, 1, "storage must refuse before the debit checkpoint");
            let refusal = trace.events[0].unwrap();
            assert_eq!(refusal.point, CapacityRefused);
            assert!(refusal.same_root && refusal.root == root);
            assert_eq!((refusal.used, refusal.payload, refusal.requested), (used, old, target));
            assert_eq!((refusal.visits, refusal.ledger), (visits, before));
            assert_eq!(ledger.snapshot().unwrap(), before);
            assert_eq!(budget.admitted_peak_bytes(), peak);
        } else {
            let owner = result.unwrap();
            assert!(entered.get());
            let points = [BeforeDebit, BeforeManifest, AfterManifest, BeforeCollection,
                AfterCollection, BeforePeak, AfterPeak];
            assert_eq!(trace.len, points.len());
            for (event, point) in trace.events.iter().zip(points) {
                let event = event.unwrap();
                assert_eq!(event.point, point);
                assert!(event.same_root && event.root == root);
                assert_eq!(event.visits, visits);
                assert_eq!(event.ledger, if point == BeforeDebit { before } else { debited });
            }
            let first = trace.events[0].unwrap();
            let last = trace.events[6].unwrap();
            assert_eq!((first.used, first.payload, first.requested), (used, old, target));
            assert_eq!((last.used, last.payload, last.requested), (target, next, target));
            assert_eq!(budget.admitted_peak_bytes(), target);
            assert!(owner.payload().is_ok());
            assert_eq!([
                owner.header.manifest_charge.charged_bytes(),
                owner.header.collection_charge.charged_bytes(),
            ], last.charged);
            assert!(directory.upgrade().is_some());
            assert_eq!(budget.used_bytes(), target);
            drop(owner);
        }

        assert!(directory.upgrade().is_none());
        drop((directory, ledger));
        let observer_only = OwnedBudget::resources().unwrap().initial_reserved_bytes;
        assert_eq!(budget.used_bytes(), observer_only + outside.charged_bytes());
        drop(outside);
        assert_eq!(budget.used_bytes(), observer_only);
    }
}

#[test]
fn genuine_compact_collection_supplied_header_terminal_custody() {
    use crate::replicated_decoder::source::{BoundedCollection, Publisher};

    struct Capture {
        _directory: Arc<snapshot_directory::OwnedSnapshotDirectory>,
        dropped: Rc<Cell<bool>>,
    }
    impl Drop for Capture {
        fn drop(&mut self) {
            assert!(!self.dropped.replace(true));
        }
    }
    #[derive(Clone, Copy)]
    enum Terminal { Refuse, Error, Unwind, Success }

    // Typed inline byte coverage only: not a new collection quote, backing
    // provenance, controller grant, or coverage of permanent work debits.
    let payload = size_of::<Capture>()
        .checked_add(size_of::<SourceCollector<BoundedCollection>>()).unwrap();
    let child_bytes = payload.checked_add(size_of::<OwnedExternalCharge>()).unwrap();
    let baseline = OwnedBudget::resources().unwrap().initial_reserved_bytes;
    for terminal in [Terminal::Refuse, Terminal::Error, Terminal::Unwind, Terminal::Success] {
        for one_short in [true, false] {
            let mut header = real_compact_header();
            let observer = header.clone_collection_budget().unwrap();
            let budget = observer.budget();
            let directory = Arc::downgrade(header.directory());
            let ledger = header.original().observe_append_ledger_for_test();
            let before_split = ledger.snapshot().unwrap();
            // Separate, already-admitted same-root test sponsor. Never resized,
            // never used to fund/replace the genuine header's controller.
            let mut sponsor = observer.charge_external(
                child_bytes.checked_sub(usize::from(one_short)).unwrap(),
            ).unwrap();
            let mut child = None; // Caller custody, outside collect AND catch_unwind.
            let used = budget.used_bytes();
            let peak = budget.admitted_peak_bytes();
            let split = sponsor.split_owned_into(payload, &mut child);
            assert_eq!(budget.used_bytes(), used);
            assert_eq!(budget.admitted_peak_bytes(), peak);
            assert_eq!(ledger.snapshot().unwrap(), before_split);
            if one_short {
                assert!(split.is_err());
                assert!(child.is_none());
                assert_eq!(sponsor.payload_bytes(), child_bytes - 1);
                // No factory/directory clone or callback capture before split.
                drop(header);
            } else {
                split.unwrap();
                assert_eq!(sponsor.payload_bytes(), 0);
                assert!(child.as_ref().unwrap().is_for(budget));
                assert_eq!(child.as_ref().unwrap().charged_bytes(), child_bytes);
                let dropped = Rc::new(Cell::new(false));
                let capture = Capture {
                    _directory: Arc::clone(header.directory()),
                    dropped: Rc::clone(&dropped),
                };
                let (m, c, visits, factory) =
                    Publisher::ordinary_collection_for_test(&mut header).unwrap();
                assert!(visits > 0);
                let before = ledger.snapshot().unwrap();
                let debited = (before.0.checked_add(visits).unwrap(), before.1, false);
                assert!(!before.2 && debited.0 <= before.1);
                let pressure = if matches!(terminal, Terminal::Refuse) {
                    let old = [header.manifest_charge.payload_bytes(),
                        header.collection_charge.payload_bytes()];
                    let slots = size_of::<SourceCollector<BoundedCollection>>()
                        .checked_mul(3).unwrap();
                    let next = [old[0].max(m), old[1].max(c.checked_add(slots).unwrap())];
                    let projected = budget.used_bytes().checked_sub(old[0]).unwrap()
                        .checked_sub(old[1]).unwrap().checked_add(next[0]).unwrap()
                        .checked_add(next[1]).unwrap();
                    Some(observer.charge_external(
                        MAX_PROGRAM_BYTES.checked_add(1).unwrap()
                            .checked_sub(projected).unwrap()
                            .checked_sub(size_of::<OwnedExternalCharge>()).unwrap(),
                    ).unwrap())
                } else { None };
                let entered = Cell::new(false);
                let reached = &entered;
                let callback_ledger = &ledger;
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    header.collect(m, c, visits, move |original, records| {
                        let _capture = capture;
                        assert!(!reached.replace(true));
                        assert_eq!(callback_ledger.snapshot().unwrap(), debited);
                        match terminal {
                            Terminal::Refuse => panic!("byte refusal reached callback"),
                            Terminal::Error => Err(Error::Binding),
                            Terminal::Unwind => panic!("supplied-header collection unwind"),
                            Terminal::Success => factory(original, records),
                        }
                    })
                }));
                assert!(dropped.get(), "callback capture retires on every terminal path");
                match terminal {
                    Terminal::Refuse => {
                        assert!(matches!(result, Ok(Err(Error::Bounds))));
                        assert!(!entered.get());
                    }
                    Terminal::Error => {
                        assert!(matches!(result, Ok(Err(Error::Binding))));
                        assert!(entered.get());
                    }
                    Terminal::Unwind => {
                        let panic = result.err().expect("callback must unwind");
                        assert_eq!(panic.downcast_ref::<&str>().copied(),
                            Some("supplied-header collection unwind"));
                        assert!(entered.get());
                    }
                    Terminal::Success => {
                        let owner = result.unwrap().unwrap();
                        assert!(entered.get());
                        assert!(owner.payload().is_ok());
                        assert!(directory.upgrade().is_some());
                        assert_eq!(child.as_ref().unwrap().charged_bytes(), child_bytes);
                        // Stop at actual collector; no manufactured Pending/start.
                        drop(owner);
                    }
                }
                assert_eq!(ledger.snapshot().unwrap(),
                    if matches!(terminal, Terminal::Refuse) { before } else { debited });
                drop(pressure);
            }
            assert!(directory.upgrade().is_none());
            drop((directory, ledger));
            assert_eq!(budget.used_bytes(), baseline + sponsor.charged_bytes()
                + child.as_ref().map_or(0, OwnedExternalCharge::charged_bytes));
            drop(sponsor);
            assert_eq!(budget.used_bytes(), baseline
                + child.as_ref().map_or(0, OwnedExternalCharge::charged_bytes));
            drop(child.take()); // Only caller releases terminal coverage.
            assert_eq!(budget.used_bytes(), baseline);
        }
    }
}

fn assert_real_feed_failure(scope: &RealFeedScope) {
    let state = &scope.0;
    assert!(state.reached.get(), "unresolved real quote/factory/append failure: injection was NOT reached");
    assert!(state.allocations.get().is_some());
    assert!(state.allocations.get().unwrap().controller_bytes > 0);
    assert_eq!(state.retirement_allocations.get(), state.allocations.get());
    assert!(state.first_raw_backing.get().is_some());
    assert_eq!(state.dropped_raw_backing.get(), state.first_raw_backing.get());
    assert_eq!(state.dropped_snapshot_heap.get(), state.snapshot_heap.get());
    let trace = state.trace.borrow();
    let trace = trace.as_ref().unwrap();
    let payload = assert_payload_preceded_covering_guard(trace);
    let trace = trace.snapshot();
    assert!(!payload.header_live);
    assert!(payload.directory_live, "Collection independently retains its own directory");
    assert!(trace.header_retiring_at.unwrap() < payload.at);
    assert!(state.pending_retired_at.get().unwrap() < payload.at,
        "real Pending/config/raw/controller retire before payload: custody limitation");
    assert!(trace.header_retiring_at.unwrap() < state.pending_retired_at.get().unwrap());
    assert!(payload.at < trace.lease_retired_at.unwrap());
    assert!(trace.lease_retiring_at.unwrap() < trace.lease_retired_at.unwrap());
    assert_eq!(trace.before_guard_used.unwrap().checked_sub(trace.after_guard_used.unwrap()),
        state.exact_covering_charge.get());
    assert!(state.exact_covering_charge.get().unwrap() > 0);
    let before = state.used_before_debit.get().unwrap();
    let after = state.used_after_debit.get().unwrap();
    assert_eq!(after.checked_sub(before), Some(FEED_DEBIT));
    assert_eq!(state.used_at_pending_retirement.get(), Some(after), "positive debit was not refunded");
    // No assertion of shared-ledger burn on late error, nor of config/controller
    // survival through payload/escaped output. Those stronger contracts are not
    // established by this existing ordinary finish path.
}

#[test]
fn real_finish_feed_error_keeps_covering_lease() {
    let (mut publisher, scope) = real_publisher(FeedFault::Error);
    let result = publisher.seal(&[0]);
    assert_real_feed_failure(&scope);
    assert_eq!(result, Err(Error::Binding.to_string()));
}

#[test]
fn real_finish_feed_unwind_keeps_covering_lease() {
    let (mut publisher, scope) = real_publisher(FeedFault::Unwind);
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| publisher.seal(&[0])));
    assert_real_feed_failure(&scope);
    let panic = unwind.expect_err("injected feed must unwind");
    let message = panic.downcast_ref::<String>().map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied());
    assert_eq!(message, Some(FEED_PANIC));
}
