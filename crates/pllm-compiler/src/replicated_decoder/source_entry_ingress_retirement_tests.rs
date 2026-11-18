//! Inactive logical-leaf observations at real ingress custody boundaries.
//! These tests do not establish factory/query sponsorship or prepayment of W.
use super::*;
use pllm_models::owned_backing::retirement::{
    string_usize_sequence_retirement_bound_v1,
    string_usize_sequence_retirement_v1,
};

// Declaration order matters: the sentinel runs after ordinary destruction of
// the real shapes field. No child Drop replacement or allocator interception.
struct ShapeLeaf {
    shapes: Vec<(String, Vec<usize>)>,
    after_shapes: Observe,
}

fn observed_shapes() -> (SourceCollector<ShapeLeaf>, OwnedBudget, Arc<DropTrace>) {
    let mut header = begin();
    let counter = header.root.try_clone().unwrap();
    let original_plan = header.original.plan() as *const _;
    let original_budget = header.original.budget() as *const _;
    assert!(std::ptr::eq(header.original.budget(), counter.budget()));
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
    header.collection_after_drop_probe = Some(DropProbe { trace: Arc::clone(&trace), kind: ProbeKind::AfterCoveringLease });
    let observed = Arc::clone(&trace);
    let collector = header.collect(1024, 4096, 1, |original, _| {
        assert_eq!(original.plan() as *const _, original_plan);
        assert_eq!(original.budget() as *const _, original_budget);
        let mut shapes = Vec::with_capacity(7);
        shapes.push((String::from("rank-one"), vec![7]));
        shapes.push((String::with_capacity(23), vec![3, 4, 5]));
        assert!(shapes.capacity() > shapes.len());
        assert!(shapes[1].0.is_empty() && shapes[1].0.capacity() > 0);
        // Ordinary inactive test observation, NOT a paid retirement grant.
        // Neither this quote nor the old coarse collection charge sponsors it.
        let quote = string_usize_sequence_retirement_v1(&shapes).unwrap();
        assert_eq!(quote.initialized_pairs, 2);
        assert_eq!(quote.allocation_releases, 5);
        assert!(quote.work.checked_total().unwrap()
            <= string_usize_sequence_retirement_bound_v1(2).unwrap().checked_total().unwrap());
        Ok(ShapeLeaf { shapes, after_shapes: Observe { directory, trace: observed } })
    }).unwrap();
    assert_eq!(collector.header.original.plan() as *const _, original_plan);
    assert_eq!(collector.header.original.budget() as *const _, original_budget);
    assert!(collector.header.collection_charge.is_for(counter.budget()));
    assert!(collector.header.collection_charge.charged_bytes() > 0);
    let payload = collector.payload().unwrap();
    assert_eq!(payload.shapes.len(), 2);
    assert!(Arc::ptr_eq(&payload.after_shapes.trace, &trace));
    (collector, counter, trace)
}

fn assert_shapes_gone_cover_still_live(collector: &SourceCollector<ShapeLeaf>, trace: &DropTrace) {
    assert!(collector.header.failed);
    assert!(collector.payload.is_none());
    let state = trace.snapshot();
    let after_shapes = state.payload.expect("sentinel follows ordinary shapes destruction");
    assert!(after_shapes.covering_lease_live);
    assert!(after_shapes.header_live);
    assert!(after_shapes.directory_live);
    assert!(state.covering_lease_live);
    assert!(state.header_live);
    assert!(state.lease_retiring_at.is_none());
    assert!(state.header_retiring_at.is_none());
    // This ordering observation does not count allocator frees or assert
    // successful physical release, private destructor CPU, or RSS reduction.
}

#[test]
fn real_shapes_overflow_refusal_precedes_new_debit_and_apply() {
    let (mut collector, counter, trace) = observed_shapes();
    let before_work = cumulative_used(&collector.header.original, collector.header.limits).unwrap();
    let before_bytes = counter.budget().used_bytes();
    let before_charge = collector.header.collection_charge.charged_bytes();
    let before_manifest = collector.header.manifest_charge.charged_bytes();
    let applied = Cell::new(false);
    let result = collector.phase::<()>(usize::MAX, usize::MAX, 1, |_, _, _| {
        applied.set(true);
        Ok(())
    });
    assert!(matches!(result, Err(Error::Bounds)));
    assert!(!applied.get());
    assert_eq!(cumulative_used(&collector.header.original, collector.header.limits).unwrap(), before_work);
    assert_eq!(counter.budget().used_bytes(), before_bytes);
    assert_eq!(collector.header.collection_charge.charged_bytes(), before_charge);
    assert_eq!(collector.header.manifest_charge.charged_bytes(), before_manifest);
    assert!(collector.header.collection_charge.is_for(counter.budget()));
    assert_shapes_gone_cover_still_live(&collector, &trace);
    drop(collector);
    let payload = assert_payload_preceded_covering_guard(&trace);
    assert!(payload.at < trace.snapshot().header_retiring_at.unwrap());
}

#[test]
fn real_shapes_external_phase_unwind_keeps_original_cover() {
    let (mut collector, counter, trace) = observed_shapes();
    let before_work = cumulative_used(&collector.header.original, collector.header.limits).unwrap();
    let applied = Cell::new(false);
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = collector.phase::<()>(0, 0, 1, |payload, _, _| {
            applied.set(true);
            assert_eq!(payload.shapes.len(), 2);
            panic!("external phase unwind, not a child Drop callback");
        });
    }));
    assert!(unwind.is_err());
    assert!(applied.get(), "real phase admission must succeed before external panic");
    assert!(cumulative_used(&collector.header.original, collector.header.limits).unwrap() > before_work);
    assert!(collector.header.collection_charge.is_for(counter.budget()));
    assert_shapes_gone_cover_still_live(&collector, &trace);
    drop(collector);
    let payload = assert_payload_preceded_covering_guard(&trace);
    assert!(payload.at < trace.snapshot().header_retiring_at.unwrap());
}

#[test]
fn real_shapes_untouched_collector_drop_keeps_original_cover() {
    let (collector, counter, trace) = observed_shapes();
    assert!(!collector.header.failed);
    assert!(collector.header.collection_charge.is_for(counter.budget()));
    assert!(trace.snapshot().payload.is_none());
    drop(collector);
    let payload = assert_payload_preceded_covering_guard(&trace);
    assert!(payload.header_live && payload.directory_live);
    assert!(payload.at < trace.snapshot().header_retiring_at.unwrap());
}
