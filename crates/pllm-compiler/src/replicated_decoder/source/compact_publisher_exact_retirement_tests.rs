//! Same-Collection operational observations, not native/allocator/OS-free claims.
//! Diagnostic observer sponsorship is not authenticated source funding.
use super::*;
use retirement::{HeaderFacts, PayloadFacts, Point, Trace};
use std::panic::{catch_unwind, AssertUnwindSafe};

#[test]
fn exact_retirement_actual_owners_send_sync() {
    fn required<T: Send + Sync>() {}
    required::<retirement::Sentinel>();
    required::<SourceHeaderEntry>();
    required::<Publisher>();
}

const K_BIAS: &str = "model.layers.0.self_attn.k_proj.bias";
const K_WEIGHT: &str = "model.layers.0.self_attn.k_proj.weight";
const SHAPES: [(&str, &[usize]); 15] = [
    ("lm_head.weight", &[3, 2]),
    ("model.embed_tokens.weight", &[3, 2]),
    ("model.layers.0.input_layernorm.weight", &[2]),
    ("model.layers.0.mlp.down_proj.weight", &[2, 2]),
    ("model.layers.0.mlp.gate_proj.weight", &[2, 2]),
    ("model.layers.0.mlp.up_proj.weight", &[2, 2]),
    ("model.layers.0.post_attention_layernorm.weight", &[2]),
    (K_BIAS, &[2]),
    (K_WEIGHT, &[2, 2]),
    ("model.layers.0.self_attn.o_proj.weight", &[2, 2]),
    ("model.layers.0.self_attn.q_proj.bias", &[2]),
    ("model.layers.0.self_attn.q_proj.weight", &[2, 2]),
    ("model.layers.0.self_attn.v_proj.bias", &[2]),
    ("model.layers.0.self_attn.v_proj.weight", &[2, 2]),
    ("model.norm.weight", &[2]),
];

fn compact(p: &Publisher) -> &CompactPublisher { p.compact.as_deref().unwrap() }
fn collector(p: &Publisher) -> &SourceCollector<Collection> {
    let Stage::Collecting(c) = &compact(p).stage else { panic!("expected genuine collector") };
    c
}

fn started_fixture() -> Publisher {
    // Qwen2's actual lowerer uses attention_bias=true despite this JSON false.
    // The full shape/request assertions below are mandatory prerequisites.
    let config = br#"{"model_type":"qwen2","hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":3,"max_position_embeddings":16,"rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"rope_theta":10000.0}"#;
    let experiment = serde_json::to_vec(&serde_json::json!({
        "schema": "pllm.experiment.v1", "name": "exact-typed-append-retirement",
        "pipeline": {"model": {"source": "original-tiny-source"}, "components": {
            "linear": {"component": crate::replicated_decoder::sdk::PROTOCOL,
                "params": {"weights": "public", "range_policy": "checked",
                    "max_abs_activation": 1, "storage": "compact"}}}},
        "deployment": {"kind": "local", "root": "."},
        "budget": {"requests": 1, "max_input_tokens": 4, "max_new_tokens": 2}
    })).unwrap();
    let mut p = Publisher::prepare_compact_source_request(
        &experiment, config, 4, 2, [2; 32], [3; 32],
    ).expect("genuine prepare/admission prerequisite; no fee/cap substitution");
    p.compact_start().expect("genuine directory start prerequisite");
    {
        let c = collector(&p).payload().unwrap();
        assert_eq!(c.shapes.len(), 15);
        for ((key, shape), (expected_key, expected_shape)) in c.shapes.iter().zip(SHAPES) {
            assert_eq!(key, expected_key);
            assert_eq!(shape.as_slice(), expected_shape);
        }
        assert_eq!(c.requests.iter().map(|(k, v)| (k.as_str(), *v)).collect::<Vec<_>>(), vec![
            (K_BIAS, (2, 1, 2)), (K_WEIGHT, (2, 2, 2)),
            ("model.layers.0.self_attn.q_proj.bias", (2, 1, 2)),
            ("model.layers.0.self_attn.q_proj.weight", (2, 2, 2)),
        ]);
        assert_eq!(c.gamma_keys.iter().map(String::as_str).collect::<Vec<_>>(), vec![
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight", "model.norm.weight",
        ]);
    }
    p
}

fn fixture() -> Publisher {
    let mut p = started_fixture();
    for (key, shape) in &SHAPES[..8] {
        let gamma = collector(&p).payload().unwrap().gamma_keys.contains(*key);
        let n: usize = shape.iter().product();
        assert!(n <= CHUNK);
        let bytes = (if gamma { 1.0f32 } else { 0.0f32 }).to_le_bytes().repeat(n);
        assert_eq!(p.append_compact_typed(key, 0, &bytes), Ok(()));
    }
    {
        let owner = collector(&p);
        let c = owner.payload().unwrap();
        assert_eq!((c.cursor, c.offset, c.snapshots.len()), (8, 0, 8));
        assert_eq!((owner.manifest().tensors.len(), owner.manifest().norms.len()), (8, 1));
        assert_eq!(owner.manifest().norms.keys().map(String::as_str).collect::<Vec<_>>(), vec![K_BIAS]);
        let norm = serde_json::to_value(&owner.manifest().norms[K_BIAS]).unwrap();
        assert_eq!((norm["rows"].as_u64(), norm["columns"].as_u64(), norm["block_rows"].as_u64()),
            (Some(2), Some(1), Some(2)));
        assert_eq!(c.requests[K_WEIGHT], (2, 2, 2));
        assert_eq!(c.shapes[8].1, vec![2, 2]);
        assert!(!c.gamma_keys.contains(K_WEIGHT));
    }
    // Initialize both real writers/scanners before any observation is armed.
    assert_eq!(p.append_compact_typed(K_WEIGHT, 0, &0.0f32.to_le_bytes()), Ok(()));
    let c = collector(&p).payload().unwrap();
    assert_payload(retirement_payload_facts(c));
    assert_eq!((collector(&p).manifest().tensors.len(), collector(&p).manifest().norms.len()), (8, 1));
    p
}

fn assert_payload(f: PayloadFacts) {
    assert_eq!((f.snapshots, f.capacity, f.cursor, f.offset), (8, 15, 8, 1));
    assert!(f.writer && f.raw_writer && f.scan && f.norms && !f.gamma);
}

// Independently specified oracle: never derived from checkpoint implementation.
const ERROR_POINTS: [Point; 16] = [
    Point::AttemptBeforePayloadDrop, Point::PayloadDropEnter,
    Point::SnapshotsFieldDropReturned, Point::EncodedWriterFieldDropReturned,
    Point::RawWriterFieldDropReturned, Point::AllCollectionFieldsDropReturned,
    Point::AttemptAfterPayloadDrop, Point::BeforeTensorClear,
    Point::AfterTensorClear, Point::BeforeNormClear, Point::AfterNormClear,
    Point::AttemptCleanupReturned, Point::BeforeManifestCharge,
    Point::AfterManifestCharge, Point::BeforeCollectionCharge, Point::AfterCollectionCharge,
];

fn payload_valid(f: PayloadFacts, initial: HeaderFacts) -> bool {
    (f.snapshots, f.capacity, f.cursor, f.offset) == (8, 15, 8, 1)
        && f.writer && f.raw_writer && f.scan && f.norms && !f.gamma
        && f.counter == initial.counter && f.directory == initial.directory
}

fn validate(t: &Trace, unwind: bool, retired: bool) -> bool {
    let shift = usize::from(unwind);
    let count = if retired { 16 } else { 12 };
    if t.invalid || t.fault_pending || t.len != count + shift
        || t.clone_bytes != size_of::<OwnedBudget>() || t.baseline == 0
        || t.initial.failed || !t.initial.payload || !t.initial.guards_same_counter
        || (t.initial.tensors, t.initial.norms) != (8, 1)
        || t.initial.counter == 0 || t.initial.original == 0 || t.initial.directory == 0
    { return false; }
    if unwind && (t.events[0].point != Point::TypedPrefixReached
        || !payload_valid(t.events[0].payload, t.initial)) { return false; }
    for (i, point) in ERROR_POINTS[..count].iter().enumerate() {
        if t.events[i + shift].point != *point { return false; }
    }
    if !payload_valid(t.events[shift + 1].payload, t.initial) { return false; }
    // Actual post-admission amounts, not pre-arm estimates.
    // Admission refusal sets Header.failed before Attempt drops. Requiring false
    // here rejects that substitute for the genuine NaN scanner Bounds path.
    let live = t.events[shift].header;
    if live.failed || !live.payload || (live.tensors, live.norms) != (8, 1)
        || !live.guards_same_counter || live.manifest_bytes == 0 || live.collection_bytes == 0
    { return false; }
    for (index, payload, failed, tensors, norms) in [
        (0, true, false, 8, 1), (6, false, false, 8, 1),
        (7, false, true, 8, 1), (8, false, true, 0, 1),
        (9, false, true, 0, 1), (10, false, true, 0, 0), (11, false, true, 0, 0),
    ] {
        let h = t.events[shift + index].header;
        if (h.payload, h.failed, h.tensors, h.norms) != (payload, failed, tensors, norms)
            || !h.guards_same_counter || h.counter != t.initial.counter
            || h.original != t.initial.original || h.directory != t.initial.directory
            || h.manifest_bytes != live.manifest_bytes || h.collection_bytes != live.collection_bytes
        { return false; }
    }
    if retired {
        if t.events[shift + 12].used.checked_sub(t.events[shift + 13].used) != Some(live.manifest_bytes)
            || t.events[shift + 14].used.checked_sub(t.events[shift + 15].used) != Some(live.collection_bytes)
        { return false; }
    }
    true
}

fn run_case(unwind: bool) -> Trace {
    let mut p = fixture(); // Fresh real owners/counter; no concurrent counter user.
    let facts = retirement_payload_facts(collector(&p).payload().unwrap());
    let Stage::Collecting(owner) = &mut p.compact.as_deref_mut().unwrap().stage else { unreachable!() };
    let scope = retirement::arm(owner, facts.counter, facts.directory, unwind, |c, id| {
        // Only test sentinel IDs; no production field, map or policy mutation.
        c.retirement_snapshots = retirement::Sentinel::armed(id, Point::SnapshotsFieldDropReturned);
        c.retirement_writer = retirement::Sentinel::armed(id, Point::EncodedWriterFieldDropReturned);
        c.retirement_raw_writer = retirement::Sentinel::armed(id, Point::RawWriterFieldDropReturned);
        c.retirement_all_fields = retirement::Sentinel::armed(id, Point::AllCollectionFieldsDropReturned);
    }).unwrap();
    let bytes = (if unwind { 0.0f32 } else { f32::NAN }).to_le_bytes();
    // Catch ONLY the actual entry. No wrapper callback or substituted phase.
    let primary = catch_unwind(AssertUnwindSafe(|| p.append_compact_typed(K_WEIGHT, 1, &bytes)));
    let post = retirement::snapshot(collector(&p));
    let custody_matches = matches!((&compact(&p).custody.as_ref().unwrap().state, unwind),
        (CompactDirectoryState::Started, true) | (CompactDirectoryState::Failed, false));
    let before_retire = scope.trace();
    // Preserve primary result/panic payload while actual retirement runs. Assertions
    // follow cleanup so failed expectations cannot disarm observer ahead of owners.
    let retirement_result = p.compact_retire();
    let retired = matches!(&compact(&p).stage, Stage::Retired);
    drop(p); // If retirement refused, release real owners with observer still live.
    let final_trace = scope.trace();
    assert!(custody_matches);
    if unwind {
        let panic = primary.expect_err("fault must unwind inside typed apply");
        assert_eq!(panic.downcast_ref::<&str>().copied(), Some("typed append exact retirement checkpoint"));
    } else {
        assert_eq!(primary.expect("scanner Bounds is ordinary return"), Err(Error::Bounds));
    }
    assert!(post.failed && !post.payload && post.guards_same_counter);
    assert_eq!((post.tensors, post.norms), (0, 0));
    let before_retire = before_retire.unwrap();
    assert!(validate(&before_retire, unwind, false), "{before_retire:?}");
    assert_eq!(post, before_retire.events[before_retire.len - 1].header);
    retirement_result.expect("actual compact_retire must succeed; no fake brackets");
    assert!(retired);
    let final_trace = final_trace.unwrap();
    assert!(validate(&final_trace, unwind, true), "{final_trace:?}");
    final_trace
}

#[test]
fn exact_retirement_scanner_bounds_same_collection() {
    let trace = run_case(false);
    validator_negatives(trace);
}

#[test]
fn exact_retirement_actual_typed_entry_unwind_same_collection() {
    let trace = run_case(true);
    // Unwind-only hook is exactly once; no fault/registration leaks after scope.
    assert_eq!(trace.events[0].point, Point::TypedPrefixReached);
}

fn validator_negatives(good: Trace) {
    assert!(validate(&good, false, true));
    // Payload/map order, map/map order, missing, duplicate, early guard,
    // wrong map counts, wrong delta, and checked-subtraction underflow.
    let mut bad = good;
    bad.events.swap(1, 7);
    assert!(!validate(&bad, false, true));
    bad = good;
    bad.events.swap(8, 10);
    assert!(!validate(&bad, false, true));
    bad = good;
    bad.events[2..good.len].rotate_left(1);
    bad.len -= 1;
    assert!(!validate(&bad, false, true));
    bad = good;
    bad.events.copy_within(1..good.len, 2);
    bad.events[1] = good.events[1];
    bad.len += 1;
    assert!(!validate(&bad, false, true));
    bad = good;
    bad.events.swap(0, 12);
    assert!(!validate(&bad, false, true));
    bad = good;
    bad.events[8].header.norms = 0;
    assert!(!validate(&bad, false, true));
    bad = good;
    bad.events[13].used = good.events[12].used;
    assert!(!validate(&bad, false, true));
    bad = good;
    bad.events[15].used = usize::MAX;
    assert!(!validate(&bad, false, true));
}

// Partial early-state inventory only: these are inspected capacities/entry
// counts, not a complete allocation census or an authenticated cleanup quote.
fn assert_unappended(p: &Publisher) -> PayloadFacts {
    let owner = collector(p);
    let c = owner.payload().unwrap();
    assert_eq!(owner.manifest().rows, 4);
    assert_eq!((owner.manifest().tensors.len(), owner.manifest().norms.len()), (0, 0));
    assert_eq!((c.shapes.len(), c.shapes.capacity()), (15, 15));
    assert_eq!((c.requests.len(), c.gamma_keys.len()), (4, 3));
    assert_eq!((c.snapshots.len(), c.snapshots.capacity()), (0, 15));
    assert_eq!((c.tokens.len(), c.tokens.capacity()), (0, 0));
    for (key, shape) in &c.shapes {
        assert!(key.capacity() >= key.len());
        assert!(shape.capacity() >= shape.len());
    }
    let facts = retirement_payload_facts(c);
    assert_eq!((facts.cursor, facts.offset, facts.snapshots, facts.capacity), (0, 0, 0, 15));
    assert!(!facts.writer && !facts.raw_writer && !facts.scan && !facts.gamma && !facts.norms);
    facts
}

fn validate_empty_seal(t: &Trace, admission_refused: bool, payload: PayloadFacts) -> bool {
    if t.invalid || t.fault_pending || t.len != ERROR_POINTS.len()
        || t.clone_bytes != size_of::<OwnedBudget>() || t.baseline == 0
        || t.initial.failed || !t.initial.payload || !t.initial.guards_same_counter
        || (t.initial.tensors, t.initial.norms) != (0, 0)
        || t.initial.counter == 0 || t.initial.original == 0 || t.initial.directory == 0
    { return false; }
    for (event, point) in t.events[..t.len].iter().zip(ERROR_POINTS) {
        if event.point != point { return false; }
    }
    if t.events[1].payload != payload { return false; }
    let live = t.events[0].header;
    if live.manifest_bytes == 0 || live.collection_bytes == 0 { return false; }
    for index in [0, 6, 7, 8, 9, 10, 11] {
        let h = t.events[index].header;
        let failed = admission_refused || index >= 7;
        if h.failed != failed || h.payload != (index == 0)
            || (h.tensors, h.norms) != (0, 0) || !h.guards_same_counter
            || h.counter != t.initial.counter || h.original != t.initial.original
            || h.directory != t.initial.directory
            || h.manifest_bytes != live.manifest_bytes || h.collection_bytes != live.collection_bytes
        { return false; }
    }
    t.events[12].used.checked_sub(t.events[13].used) == Some(live.manifest_bytes)
        && t.events[14].used.checked_sub(t.events[15].used) == Some(live.collection_bytes)
}

fn assert_seal_resize_witness(
    trace: crate::replicated_decoder::program::source_entry::ingress::seal_resize_probe::Trace,
    refused: bool, root: usize, work: u64, before: u64, limit: u64,
) {
    use crate::replicated_decoder::program::source_entry::ingress::seal_resize_probe::Point as P;
    let success = [P::BeforeDebit, P::BeforeManifest, P::AfterManifest,
        P::BeforeCollection, P::AfterCollection, P::BeforePeak, P::AfterPeak,
        P::Callback, P::CallbackReturned];
    let refusal = [P::BeforeDebit, P::DebitRefused];
    let points: &[P] = if refused { &refusal } else { &success };
    assert!(!trace.overflow);
    assert_eq!(trace.len, points.len());
    let initial = trace.events[0].unwrap();
    assert!(initial.payload.iter().all(|bytes| *bytes > 0));
    assert!(initial.charged.iter().zip(initial.payload).all(|(charged, payload)| *charged >= payload));
    for (i, point) in points.iter().enumerate() {
        let event = trace.events[i].unwrap();
        assert_eq!(event.point, *point);
        assert_eq!(event.root, root);
        assert!(event.same_root);
        // Zero incremental bytes still traverses both actual resize calls.
        assert_eq!(event.payload, initial.payload);
        assert_eq!(event.charged, initial.charged);
        assert_eq!(event.used, initial.used);
        assert_eq!(event.visits, work);
        let debited = i > 0 && !refused;
        assert_eq!(event.ledger,
            (if debited { before.checked_add(work).unwrap() } else { before },
                limit, refused && i > 0));
        let requested = match point {
            P::BeforeManifest | P::AfterManifest => initial.payload[0],
            P::BeforeCollection | P::AfterCollection => initial.payload[1],
            P::Callback | P::CallbackReturned => 0,
            _ => initial.used,
        };
        assert_eq!(event.requested, requested);
        assert_eq!(event.binding, (*point == P::CallbackReturned).then_some(true));
    }
    assert!(trace.events[trace.len..].iter().all(Option::is_none));
}

fn run_empty_seal_work_boundary(admission_refused: bool, observe_ledger: bool) {
    let mut p = started_fixture(); // Genuine prepare -> start, rows=4, no append.
    let payload = assert_unappended(&p);
    let ids: &[u32] = &[];
    let cp = compact(&p);
    // Current feed fee, NOT cleanup funding; no extra retirement work is prepaid.
    let feed_work = cp.visits.checked_mul(u64::try_from(
        (cp.disk_bytes / 20).checked_add(ids.len()).unwrap().checked_add(1).unwrap(),
    ).unwrap()).unwrap();
    assert!(feed_work > 1);
    let remaining = feed_work - u64::from(admission_refused);
    let ledger = {
        let (original, guards) = collector(&p).seal_census_parts_for_test();
        let (used, limit, burned) = original.append_ledger_for_test().unwrap();
        assert!(!burned);
        assert_eq!(original.budget() as *const _ as usize, payload.counter);
        assert!(guards.iter().all(|g| g.is_for(original.budget())));
        // Check actual old/new overlap, including the diagnostic root clone in
        // the byte-observation run (ledger-only observation allocates no clone).
        let old = guards[1].payload_bytes().checked_add(guards[2].payload_bytes()).unwrap();
        let next = guards[1].payload_bytes().max(cp.manifest_bytes)
            .checked_add(guards[2].payload_bytes().max(cp.collection_bytes)).unwrap();
        assert_eq!(next, old, "same candidate requests equal-size resizes");
        let diagnostic_bytes = if observe_ledger { 0 } else { size_of::<OwnedBudget>() };
        let total = original.budget().used_bytes().checked_sub(old).unwrap()
            .checked_add(next).unwrap().checked_add(diagnostic_bytes).unwrap();
        assert!(total <= MAX_PROGRAM_BYTES);
        // Arithmetic viability only. Seal evidence comes from actual postdebit
        // admit_peak checkpoints, never a preparatory admission call.
        let target = limit.checked_sub(remaining).unwrap();
        let debit = target.checked_sub(used).expect("genuine fixture leaves enough work");
        original.prepay_compiler_metadata(guards[0], debit).unwrap();
        assert_eq!(original.append_ledger_for_test().unwrap(), (target, limit, false));
        (observe_ledger.then(|| original.observe_append_ledger_for_test()), target, limit)
    };
    let Stage::Collecting(owner) = &mut p.compact.as_deref_mut().unwrap().stage else { unreachable!() };
    // Separate fresh runs: a strong original-ledger observer would retain its
    // charged Context during destruction. Never use that run for byte evidence.
    let scope = (!observe_ledger).then(|| retirement::arm(owner, payload.counter, payload.directory, false, |c, id| {
        c.retirement_snapshots = retirement::Sentinel::armed(id, Point::SnapshotsFieldDropReturned);
        c.retirement_writer = retirement::Sentinel::armed(id, Point::EncodedWriterFieldDropReturned);
        c.retirement_raw_writer = retirement::Sentinel::armed(id, Point::RawWriterFieldDropReturned);
        c.retirement_all_fields = retirement::Sentinel::armed(id, Point::AllCollectionFieldsDropReturned);
    }).unwrap());
    // Arm only after genuine prepare/start and all diagnostic sponsorship.
    // Observer retains no owner, allocates nothing, and cannot fund admission.
    let resize_scope = crate::replicated_decoder::program::source_entry::ingress::seal_resize_probe::arm(payload.counter);
    let result = p.seal(ids); // Only actual public entry; no replacement callback.
    let resize_trace = resize_scope.trace();
    drop(resize_scope);
    let after_ledger = ledger.0.as_ref().map(|observer| observer.snapshot().unwrap());
    let expected_used = if admission_refused { ledger.1 } else { ledger.1.checked_add(feed_work).unwrap() };
    let expected_ledger = (expected_used, ledger.2, admission_refused);
    let (ledger_before, ledger_limit) = (ledger.1, ledger.2);
    drop(ledger);
    let before_retire = scope.as_ref().map(|scope| scope.trace().unwrap());
    let custody = compact(&p).custody.as_ref().unwrap();
    let directory = Arc::as_ptr(&custody.directory) as usize;
    let path = custody.directory.path().to_owned();
    let failed = matches!(custody.state, CompactDirectoryState::Failed);
    let stage_retired = matches!(&compact(&p).stage, Stage::Retired);
    let retirement_result = p.compact_retire();
    let custody = compact(&p).custody.as_ref().unwrap();
    let retired_directory = Arc::as_ptr(&custody.directory) as usize;
    let retired_path = custody.directory.path().to_owned();
    let retired = matches!(custody.state, CompactDirectoryState::Retired);
    let after_retire = scope.as_ref().map(|scope| scope.trace().unwrap());
    let repeated_retirement = p.compact_retire();
    drop(p); // Still armed: detect duplicate guard destruction, including final drop.
    let final_trace = scope.as_ref().map(|scope| scope.trace().unwrap());
    let expected_error = if admission_refused { Error::Bounds } else { Error::Binding };
    assert_eq!(result, Err(expected_error.to_string()));
    assert_seal_resize_witness(resize_trace, admission_refused, payload.counter,
        feed_work, ledger_before, ledger_limit);
    assert_eq!(after_ledger, observe_ledger.then_some(expected_ledger));
    assert!(failed && stage_retired);
    assert_eq!(directory, payload.directory);
    assert_eq!(retired_directory, directory);
    assert_eq!(retired_path, path);
    retirement_result.unwrap();
    repeated_retirement.unwrap();
    assert!(retired);
    let Some(before_retire) = before_retire else { return; };
    let after_retire = after_retire.unwrap();
    let final_trace = final_trace.unwrap();
    // All payload, empty-map clear, and individual guard events precede seal return.
    assert!(validate_empty_seal(&before_retire, admission_refused, payload), "{before_retire:?}");
    let mut wrong_path = before_retire;
    wrong_path.events[0].header.failed = !admission_refused;
    assert!(!validate_empty_seal(&wrong_path, admission_refused, payload));
    let mut wrong_order = before_retire;
    wrong_order.events.swap(2, 12);
    assert!(!validate_empty_seal(&wrong_order, admission_refused, payload));
    let mut wrong_delta = before_retire;
    wrong_delta.events[13].used = wrong_delta.events[12].used;
    assert!(!validate_empty_seal(&wrong_delta, admission_refused, payload));
    assert_eq!(after_retire.len, before_retire.len);
    assert_eq!(final_trace.len, before_retire.len);
    assert_eq!(&after_retire.events[..after_retire.len], &before_retire.events[..before_retire.len]);
    assert_eq!(&final_trace.events[..final_trace.len], &before_retire.events[..before_retire.len]);
    assert!(!after_retire.invalid && !final_trace.invalid);
}

#[test]
fn exact_retirement_empty_seal_exact_feed_work_reaches_binding() {
    run_empty_seal_work_boundary(false, true);
    run_empty_seal_work_boundary(false, false);
}

#[test]
fn exact_retirement_empty_seal_one_short_feed_work_refuses_bounds() {
    run_empty_seal_work_boundary(true, true);
    run_empty_seal_work_boundary(true, false);
}
