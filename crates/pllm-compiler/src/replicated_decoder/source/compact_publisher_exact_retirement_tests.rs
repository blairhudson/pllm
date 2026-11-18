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

fn fixture() -> Publisher {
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
