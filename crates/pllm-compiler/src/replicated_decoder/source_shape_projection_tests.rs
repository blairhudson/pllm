use super::*;
use pllm_models::{DecoderGraph, DecoderMode};
use serde_json::{Value, json};

fn operation(id: &str, operator: Op, width: u64, attributes: Value) -> ModelOperation {
    ModelOperation {
        id: id.into(), operator, layer: None, state_kind: None,
        inputs: vec!["input".into()], output_shape: vec![1, width], attributes,
    }
}

fn plan(mut operations: Vec<ModelOperation>) -> DecoderPlan {
    if !operations.iter().any(|op| op.operator == Op::OutputHead) {
        operations.push(operation("head", Op::OutputHead, 3, Value::Null));
    }
    let graph = DecoderGraph {
        mode: DecoderMode::Prefill, batch: 1, query_sequence: 1,
        maximum_key_sequence: 1, operations, state_inputs: vec![],
        state_outputs: vec![], output: "head".into(),
    };
    DecoderPlan {
        schema_version: "test".into(), model_family: "test".into(), adapter: "test".into(),
        config_digest: pllm_types::Digest::from_sha256([0; 32]), transformations: vec![],
        prefill: graph.clone(), decode: graph, token_feedback: false,
    }
}

// Test sponsor independently checks its own finite domain. Not production grant.
fn certificate(plan: &DecoderPlan) -> Certificate {
    let mut name_bytes = 0;
    let mut id_bytes = 0;
    let mut attributes = 0;
    for op in &plan.prefill.operations {
        id_bytes = id_bytes.max(op.id.len());
        for input in &op.inputs { id_bytes = id_bytes.max(input.len()); }
        if let Some(object) = op.attributes.as_object() {
            attributes = attributes.max(object.len());
            for (key, value) in object {
                if key == "weight" || key == "bias" {
                    if let Some(name) = value.as_str() { name_bytes = name_bytes.max(name.len()); }
                }
            }
        }
    }
    assert!(plan.prefill.operations.len() <= 10);
    assert!(name_bytes <= 1024 && id_bytes <= 1024 && attributes <= 16);
    Certificate { operations: plan.prefill.operations.len(), name_bytes, id_bytes, attributes }
}

fn cover(trace: &Rc<RefCell<Observations>>) -> TestCover {
    let root = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let baseline_bytes = root.budget().used_bytes();
    let root_id = std::ptr::from_ref(root.budget()) as usize;
    let charge = root.charge_external(TEST_SPONSOR_PAYLOAD_BYTES).unwrap();
    let sponsor_bytes = charge.charged_bytes();
    {
        let mut observed = trace.borrow_mut();
        assert!(observed.budget.is_none(), "one sponsor per fixture");
        observed.budget = Some(root);
        observed.baseline_bytes = baseline_bytes;
        observed.sponsor_bytes = sponsor_bytes;
        observed.root_id = root_id;
    }
    let cover = TestCover { observations: trace.clone(), first_outer_charge: None, charge };
    cover.observe("sponsor-before-factories");
    cover
}

fn assert_sponsor_released(trace: &Rc<RefCell<Observations>>) {
    let trace = trace.borrow();
    let root = trace.budget.as_ref().unwrap();
    assert_eq!(std::ptr::from_ref(root.budget()) as usize, trace.root_id);
    assert_eq!(root.budget().used_bytes(), trace.baseline_bytes);
    assert_eq!(trace.cover_drops, 1);
    assert!(trace.budget_samples.iter().all(|(site, id, used)|
        *id == trace.root_id && *used == trace.baseline_bytes + trace.sponsor_bytes
            + if *site == "sponsor-before-factories" { 0 } else { trace.first_outer_bytes }));
    assert_eq!(trace.budget_samples.last().unwrap().0, "cover-after-children");
}

fn assert_rows(plan: &DecoderPlan, weights: WeightMode, rows: &[(&str, &[usize])], vocabulary: usize) {
    let expected: BTreeMap<String, Vec<usize>> = rows.iter().map(|(name, dims)| (name.to_string(), dims.to_vec())).collect();
    // Independent literals are primary oracle. Untouched production is additional.
    assert_eq!(super::super::program::source_shapes_from_plan(plan, weights), Ok((expected.clone(), vocabulary)));
    assert_eq!(legacy_projection(plan, weights), Ok((expected.clone(), vocabulary)));
    assert_eq!(frozen_legacy(plan, weights), Ok((expected.clone(), vocabulary)));
    assert_eq!(hygiene_fixture(plan, weights), Ok((expected, vocabulary)));
    let trace = Rc::new(RefCell::new(Observations::default()));
    let (owners, got_vocabulary) = sequence_projection(plan, weights, certificate(plan), cover(&trace)).ok().expect("sequence success");
    let actual: Vec<_> = owners.shapes().iter().map(|(name, dims)| (name.as_str(), dims.as_slice())).collect();
    assert_eq!(actual, rows);
    assert_eq!(got_vocabulary, vocabulary);
    assert_eq!(owners.work.capacity(), owners.work.len());
    for (name, dims) in owners.shapes() {
        assert_eq!(name.capacity(), name.len());
        assert_eq!(dims.capacity(), dims.len());
    }
    assert_eq!(trace.borrow().cover_drops, 0);
    drop(owners);
    assert_eq!(trace.borrow().cover_drops, 1);
    assert_sponsor_released(&trace);
    let trace = Rc::new(RefCell::new(Observations::default()));
    let (owners, got_vocabulary) = sequence_hygiene_fixture(plan, weights, certificate(plan), cover(&trace))
        .and_then(PendingProjection::finish).ok().expect("renamed sequence item");
    let actual: Vec<_> = owners.shapes().iter().map(|(name, dims)| (name.as_str(), dims.as_slice())).collect();
    assert_eq!(actual, rows);
    assert_eq!(got_vocabulary, vocabulary);
    drop(owners);
    assert_sponsor_released(&trace);
}

fn assert_error(plan: &DecoderPlan, weights: WeightMode, message: &'static str) {
    assert_eq!(super::super::program::source_shapes_from_plan(plan, weights), Err(message.into()));
    assert_eq!(legacy_projection(plan, weights), Err(message.into()));
    assert_eq!(frozen_legacy(plan, weights), Err(message.into()));
    let trace = Rc::new(RefCell::new(Observations::default()));
    let result = sequence_projection(plan, weights, certificate(plan), cover(&trace));
    assert!(matches!(result, Err(ProjectionError::Semantic(s)) if s == message));
    assert_eq!(trace.borrow().cover_drops, 1);
    assert_sponsor_released(&trace);
}

// Whole-item hygiene fixture: all driver identifiers differ from its normal
// invocation. Compiles and executes, not merely stringify/token inspection.
shape_driver!(emit_item, legacy, hygiene_fixture, (p, w),
    Result<(BTreeMap<String, Vec<usize>>, usize), String>,
    (voc, rows, preceding, operation, key, dimensions, tally, accumulated, product, dim, stored),
    never_bound, never_bound);
shape_driver!(emit_item, sequence, sequence_hygiene_fixture, (p, w, c: Certificate, k: TestCover),
    Result<PendingProjection, ProjectionError>,
    (voc, rows, preceding, operation, key, dimensions, tally, accumulated, product, dim, stored), c, k);

// Independent literal ENTIRE legacy body. Never generated by shape_driver.
fn frozen_legacy(plan: &DecoderPlan, weights: WeightMode) -> Result<(BTreeMap<String, Vec<usize>>, usize), String> {
    let vocabulary = plan
        .prefill
        .operations
        .iter()
        .find(|op| op.operator == Op::OutputHead)
        .ok_or("missing complete head")?
        .output_shape[1] as usize;
    let mut shapes = BTreeMap::new();
    let mut known = BTreeMap::new();
    for op in &plan.prefill.operations {
        if let Some(name) = op.attributes.get("weight").and_then(|v| v.as_str()) {
            let shape = match op.operator {
                Op::GeluErf | Op::Tanh | Op::AttentionMask => return Err("source-FP32 operators have no replicated decoder source contract".into()),
                Op::TokenLookup => vec![vocabulary, *op.output_shape.last().unwrap() as usize],
                Op::RmsNorm => vec![*op.output_shape.last().unwrap() as usize],
                Op::Linear | Op::OutputHead => vec![
                    *op.output_shape.last().unwrap() as usize,
                    *known.get(&op.inputs[0]).ok_or("missing linear input")?,
                ],
                _ => return Err("unsupported replicated source operator".into()),
            };
            if shapes.get(name).is_some_and(|s| s != &shape) {
                return Err("conflicting replicated source shape".into());
            }
            shapes.insert(name.into(), shape);
        }
        if let Some(name) = op.attributes.get("bias").and_then(|v| v.as_str()) {
            shapes.insert(name.into(), vec![*op.output_shape.last().unwrap() as usize]);
        }
        known.insert(op.id.clone(), *op.output_shape.last().unwrap() as usize);
    }
    let count = shapes.values().try_fold(0usize, |total, shape| {
        let n = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))?;
        total.checked_add(n)
    });
    if count.is_none_or(|n| {
        n > if weights == WeightMode::Public {
            MAX_PUBLIC_SOURCE_VALUES
        } else {
            MAX_VALUES
        }
    }) {
        return Err("replicated source payload limit".into());
    }
    Ok((shapes, vocabulary))
}

#[test]
fn literal_rows_all_weight_branches_and_first_head() {
    let mut linear = operation("linear", Op::Linear, 5, json!({"weight":"linear"}));
    linear.inputs = vec!["input".into()];
    let p = plan(vec![
        operation("input", Op::TokenLookup, 2, json!({"weight":"embed"})),
        operation("norm", Op::RmsNorm, 2, json!({"weight":"norm"})),
        linear,
        operation("head", Op::OutputHead, 3, json!({"weight":"head"})),
        operation("head2", Op::OutputHead, 7, Value::Null),
    ]);
    assert_rows(&p, WeightMode::Private,
        &[("embed", &[3,2]), ("head", &[3,2]), ("linear", &[5,2]), ("norm", &[2])], 3);
}

#[test]
fn literal_six_errors_and_winner_precedence() {
    let mut no_head = plan(vec![operation("bad", Op::GeluErf, 2, json!({"weight":"x"}))]);
    no_head.prefill.operations.pop();
    assert_error(&no_head, WeightMode::Private, "missing complete head");
    for operator in [Op::GeluErf, Op::Tanh, Op::AttentionMask] {
        assert_error(&plan(vec![operation("bad", operator, 2, json!({"weight":"x", "bias":"b"}))]),
            WeightMode::Private, "source-FP32 operators have no replicated decoder source contract");
    }
    assert_error(&plan(vec![operation("bad", Op::Reshape, 2, json!({"weight":"x"}))]),
        WeightMode::Private, "unsupported replicated source operator");
    assert_error(&plan(vec![operation("linear", Op::Linear, 2, json!({"weight":"x"}))]),
        WeightMode::Private, "missing linear input");
    assert_error(&plan(vec![
        operation("a", Op::RmsNorm, 2, json!({"weight":"x"})),
        operation("b", Op::RmsNorm, 3, json!({"weight":"x"})),
        operation("c", Op::Tanh, 2, json!({"weight":"later"})),
    ]), WeightMode::Private, "conflicting replicated source shape");
    // Payload checked last: unsupported error beats earlier oversized candidate.
    assert_error(&plan(vec![
        operation("large", Op::RmsNorm, (MAX_VALUES + 1) as u64, json!({"weight":"large"})),
        operation("bad", Op::Reshape, 2, json!({"weight":"bad"})),
    ]), WeightMode::Private, "unsupported replicated source operator");
    assert_error(&plan(vec![operation("large", Op::RmsNorm, (MAX_VALUES + 1) as u64, json!({"weight":"large"}))]),
        WeightMode::Private, "replicated source payload limit");
}

#[test]
fn attributes_real_value_variants_borrowed_iterator_and_literal_keys() {
    let non_strings = [Value::Null, json!(true), json!(7), json!([]), json!({})];
    for value in non_strings.iter().chain([json!("text")].iter()) {
        assert_rows(&plan(vec![operation("unweighted", Op::Reshape, 2, value.clone())]), WeightMode::Private, &[], 3);
    }
    for value in non_strings {
        assert_rows(&plan(vec![operation("unweighted", Op::Reshape, 2, json!({"weight": value, "bias": value}))]),
            WeightMode::Private, &[], 3);
    }
    let attrs = json!({"aaaaaa":"wrong", "weighx":"wrong", "biax":"wrong", "bias":"β", "weight":"", "zzzz":"late"});
    assert_eq!(attribute(&attrs, "weight"), Some(""));
    assert_eq!(attribute(&attrs, "bias"), Some("β"));
    assert_eq!(attribute(&json!({"weight": false, "zzzzzz":"other"}), "weight"), None);
    assert_rows(&plan(vec![operation("a", Op::RmsNorm, 2, attrs)]), WeightMode::Private, &[("", &[2]), ("β", &[2])], 3);
}

#[test]
fn unicode_lexical_order_empty_keys_and_unweighted_unsupported() {
    assert_rows(&plan(vec![
        operation("a", Op::RmsNorm, 1, json!({"weight":"é"})),
        operation("b", Op::RmsNorm, 2, json!({"weight":"é"})),
        operation("c", Op::Reshape, 3, json!({"bias":""})),
        operation("d", Op::Tanh, 4, json!({"bias":"z"})),
    ]), WeightMode::Private, &[("", &[3]), ("é", &[2]), ("z", &[4]), ("é", &[1])], 3);
}

#[test]
fn known_ids_latest_preceding_duplicates_forward_self_and_missing() {
    let mut linear = operation("use", Op::Linear, 5, json!({"weight":"w"}));
    linear.inputs = vec!["duplicate".into()];
    let p = plan(vec![
        operation("duplicate", Op::Reshape, 2, Value::Null),
        operation("duplicate", Op::Reshape, 4, Value::Null),
        linear.clone(),
        operation("duplicate", Op::Reshape, 7, Value::Null),
    ]);
    assert_rows(&p, WeightMode::Private, &[("w", &[5,4])], 3);
    let mut usage = Usage::default();
    assert_eq!(preceding_width(&p.prefill.operations[..2], "duplicate", &mut usage), Some(4));
    assert_eq!(usage.comparisons, 1);
    assert_eq!(usage.work, 10);
    for input in ["duplicate", "use", "missing"] {
        linear.inputs = vec![input.into()];
        assert_error(&plan(vec![linear.clone(), operation("duplicate", Op::Reshape, 9, Value::Null)]),
            WeightMode::Private, "missing linear input");
    }
    // Current duplicate can still read an earlier operation with same ID.
    linear.id = "duplicate".into();
    linear.inputs = vec!["duplicate".into()];
    assert_rows(&plan(vec![operation("duplicate", Op::Reshape, 8, Value::Null), linear]),
        WeightMode::Private, &[("w", &[5,8])], 3);
}

#[test]
fn replacements_bias_unconditional_and_later_weight_contract() {
    assert_rows(&plan(vec![
        operation("a", Op::RmsNorm, 2, json!({"weight":"x"})),
        operation("b", Op::RmsNorm, 2, json!({"weight":"x"})),
        operation("c", Op::Reshape, 7, json!({"bias":"x"})),
        operation("d", Op::RmsNorm, 7, json!({"weight":"x", "bias":"x"})),
    ]), WeightMode::Private, &[("x", &[7])], 3);
    assert_rows(&plan(vec![operation("a", Op::TokenLookup, 2, json!({"weight":"same", "bias":"same"}))]),
        WeightMode::Private, &[("same", &[2])], 3);
    assert_error(&plan(vec![
        operation("a", Op::Reshape, 7, json!({"bias":"x"})),
        operation("b", Op::RmsNorm, 2, json!({"weight":"x"})),
    ]), WeightMode::Private, "conflicting replicated source shape");
}

#[test]
fn surviving_only_zero_product_overflow_sum_overflow_and_exact_limits() {
    assert_rows(&plan(vec![
        operation("a", Op::RmsNorm, u64::MAX, json!({"weight":"x"})),
        operation("b", Op::Reshape, 0, json!({"bias":"x"})),
    ]), WeightMode::Private, &[("x", &[0])], 3);
    for (mode, limit) in [(WeightMode::Private, MAX_VALUES), (WeightMode::Public, MAX_PUBLIC_SOURCE_VALUES)] {
        assert_rows(&plan(vec![operation("a", Op::RmsNorm, limit as u64, json!({"weight":"x"}))]), mode, &[("x", &[limit])], 3);
        assert_error(&plan(vec![operation("a", Op::RmsNorm, (limit + 1) as u64, json!({"weight":"x"}))]), mode, "replicated source payload limit");
    }
    let mut head = operation("head", Op::OutputHead, u64::MAX, Value::Null);
    let overflow = plan(vec![operation("a", Op::TokenLookup, 2, json!({"weight":"x"})), head.clone()]);
    assert_error(&overflow, WeightMode::Public, "replicated source payload limit");
    head.output_shape[1] = 0;
    assert_rows(&plan(vec![operation("a", Op::TokenLookup, u64::MAX, json!({"weight":"x"})), head]),
        WeightMode::Private, &[("x", &[0, u64::MAX as usize])], 0);
    assert_error(&plan(vec![
        operation("a", Op::RmsNorm, u64::MAX, json!({"weight":"a"})),
        operation("b", Op::RmsNorm, 1, json!({"weight":"b"})),
    ]), WeightMode::Public, "replicated source payload limit");
    // A formerly overflowing product is overwritten before surviving-only count.
    assert_rows(&plan(vec![operation("a", Op::TokenLookup, u64::MAX, json!({"weight":"x", "bias":"x"})),
        operation("b", Op::Reshape, 1, json!({"bias":"x"}))]), WeightMode::Private, &[("x", &[1])], 3);
}

#[test]
fn finished_registry_inventory_literal_and_publisher_disk_parity() {
    use std::mem::size_of;

    // The unrelated operation contributes neither a source row nor a used input width.
    for unrelated_width in [11, 8192] {
        let p = plan(vec![
            operation("embed", Op::TokenLookup, 2, json!({"weight":"tied"})),
            operation("embed_again", Op::TokenLookup, 2, json!({"weight":"tied"})),
            operation("old_bias", Op::RmsNorm, 4, json!({"bias":"偏"})),
            operation("unrelated", Op::Tanh, unrelated_width, Value::Null),
            operation("last_bias", Op::RmsNorm, 7, json!({"bias":"偏"})),
        ]);
        let trace = Rc::new(RefCell::new(Observations::default()));
        let (o, vocabulary) = sequence_projection(&p, WeightMode::Public, certificate(&p), cover(&trace)).unwrap_or_else(|err| panic!("projection failed: {err:?}"));
        assert_eq!(vocabulary, 3);
        let rows: Vec<_> = o.shapes().iter().map(|(key, dims)| (key.as_str(), dims.as_slice())).collect();
        assert_eq!(rows, [("tied", &[3, 2][..]), ("偏", &[7][..])]);
        let inventory = o.registry_inventory().unwrap();
        assert_eq!(inventory, RegistryInventory {
            unique_rows: 2,
            outer_capacity_bytes: 2 * size_of::<Pair>(),
            child_capacity_bytes: 7 * size_of::<u8>() + 3 * size_of::<usize>(),
            source_words: 13,
        });

        let (legacy_rows, _) = super::super::program::source_shapes_from_plan(&p, WeightMode::Public).unwrap();
        let legacy_words = legacy_rows.values().try_fold(0usize, |sum, shape| {
            sum.checked_add(shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?)
        }).unwrap();
        let disk_bytes = inventory.source_words.checked_mul(20).unwrap();
        assert_eq!(disk_bytes, 260);
        assert_eq!(Some(disk_bytes), legacy_words.checked_mul(20));
        drop(o);
        assert_sponsor_released(&trace);
    }
}

#[test]
fn finished_registry_inventory_requires_success_even_for_empty_owner() {
    let trace = Rc::new(RefCell::new(Observations::default()));
    let mut o = owners(0, &trace);
    assert_eq!(o.registry_inventory(), Err(ProjectionError::Phase));
    o.order().unwrap();
    assert_eq!(o.registry_inventory(), Err(ProjectionError::Phase));
    o.finish(0).unwrap();
    assert_eq!(o.registry_inventory(), Ok(RegistryInventory {
        unique_rows: 0, outer_capacity_bytes: 0, child_capacity_bytes: 0, source_words: 0,
    }));
    assert_eq!(o.bias("late", || panic!("finished owner must not evaluate width")), Err(ProjectionError::Phase));
    drop(o);
    assert_sponsor_released(&trace);
}

fn pending_duplicate_plan() -> DecoderPlan {
    plan(vec![
        operation("z", Op::TokenLookup, 2, json!({"weight":"z", "bias":"z"})),
        operation("a", Op::Reshape, 3, json!({"bias":"a"})),
    ])
}

fn assert_pending_boundary(trace: &Rc<RefCell<Observations>>) {
    let observed = trace.borrow();
    // The z weight's [3, 2] is replaced by bias [2]. Six candidate slots,
    // two surviving rows: a real duplicate, not an already-exact outer owner.
    assert_eq!(observed.searches, 3);
    assert_eq!(observed.events.last(), Some(&("before-sort", 2, 0)));
    assert_eq!(observed.events.iter().filter(|e| e.0 == "outer-before-new").count(), 1);
    assert_eq!(observed.events.iter().filter(|e| e.0 == "outer-vec").count(), 1);
    assert!(!observed.events.iter().any(|e| matches!(e.0, "outer-overlap" | "finished")));
    assert_eq!(observed.cover_drops, 0);
    let root = observed.budget.as_ref().unwrap();
    assert_eq!(std::ptr::from_ref(root.budget()) as usize, observed.root_id);
    assert_eq!(root.budget().used_bytes(),
        observed.baseline_bytes + observed.sponsor_bytes + observed.first_outer_bytes);
}

#[test]
fn pending_duplicate_defers_final_allocation_then_consumes_exact_ordered_transfer() {
    let p = pending_duplicate_plan();
    let trace = Rc::new(RefCell::new(Observations::default()));
    let pending = sequence_pending_projection(&p, WeightMode::Public, certificate(&p), cover(&trace))
        .ok().expect("pending projection");
    assert_pending_boundary(&trace);
    let old_outer = trace.borrow().last_outer_vec_ptr.unwrap();
    let event_count = trace.borrow().events.len();
    let (o, vocabulary) = pending.finish().ok().expect("consuming finish");
    assert_eq!(vocabulary, 3);
    assert!(o.shapes().iter().map(|(name, dims)| (name.as_str(), dims.as_slice()))
        .eq([("a", &[3][..]), ("z", &[2][..])]));
    assert_eq!(o.work.capacity(), 2);
    assert_ne!(o.work.as_ptr(), old_outer);
    assert_eq!(trace.borrow().last_outer_vec_ptr, Some(o.work.as_ptr()));
    assert_eq!(trace.borrow().events[event_count..], [
        ("outer-before-new", 2, 0), ("outer-vec", 2, 0),
        ("outer-overlap", 2, 2), ("finished", 2, 0),
    ]);
    assert_eq!(o.registry_inventory().unwrap().source_words, 5);
    assert_eq!(trace.borrow().cover_drops, 0);
    drop(o);
    assert_sponsor_released(&trace);
}

#[test]
fn pending_intervening_refusal_and_unwind_retire_under_same_root() {
    let p = pending_duplicate_plan();
    for unwind in [false, true] {
        let trace = Rc::new(RefCell::new(Observations::default()));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _pending = sequence_pending_projection(&p, WeightMode::Private, certificate(&p), cover(&trace))
                .ok().expect("pending projection before intervening action");
            assert_pending_boundary(&trace);
            assert!(!unwind, "simulated intervening unwind");
            Err::<(), _>("simulated intervening refusal")
        }));
        if unwind {
            assert!(result.is_err());
        } else {
            assert_eq!(result.unwrap(), Err("simulated intervening refusal"));
        }
        // Neither path consumed pending into the final factory.
        assert_eq!(trace.borrow().events.last(), Some(&("before-sort", 2, 0)));
        assert_sponsor_released(&trace);
    }
}

#[test]
fn pending_consuming_finish_injected_refusal_retires_under_same_root() {
    let p = pending_duplicate_plan();
    for seam in ["outer-before-new", "outer-vec", "outer-overlap", "finished"] {
        let trace = Rc::new(RefCell::new(Observations::default()));
        let pending = sequence_pending_projection(&p, WeightMode::Private, certificate(&p), cover(&trace))
            .ok().expect("pending projection before finish refusal");
        assert_pending_boundary(&trace);
        trace.borrow_mut().fail = Some(seam);
        assert!(matches!(pending.finish(), Err(ProjectionError::Injected)));
        assert_eq!(trace.borrow().events.last().unwrap().0, seam);
        assert_sponsor_released(&trace);
    }
}

fn owners(n: usize, trace: &Rc<RefCell<Observations>>) -> ProjectionOwners {
    assert!(n <= 10, "independent sponsor fixture census");
    ProjectionOwners::new(Certificate { operations: n, name_bytes: 1024, id_bytes: 1024, attributes: 16 }, cover(trace)).ok().unwrap()
}

#[test]
fn initialized_pairs_byte_compare_exact_events_and_tight_span_bound() {
    use std::cmp::Ordering::{Equal, Greater, Less};

    // Literal event counts: entry + byte pairs actually inspected, not a
    // full-span charge hiding a native string comparison.
    for (a, b, expected, events) in [
        ("", "", Equal, 1), ("", "é", Less, 1), ("é", "", Greater, 1),
        ("abc", "abc", Equal, 4), ("abc", "abcd", Less, 4),
        ("abcd", "abc", Greater, 4), ("axxxxx", "bxxxxx", Less, 2),
        ("é", "ê", Less, 3), ("é", "éx", Less, 3),
        ("é", "e\u{301}", Greater, 2), ("偏", "偏", Equal, 4),
    ] {
        let mut usage = Usage { work: 17, comparisons: 9 };
        assert_eq!(initialized_pairs::compare(a, b, &mut usage), expected, "{a:?}/{b:?}");
        assert_eq!(usage.work - 17, events, "{a:?}/{b:?}");
        assert_eq!(usage.comparisons, 9); // Scanner/heapsort owns this counter.
        let bound = a.len().min(b.len()) as u128 + 1;
        assert!(events <= bound);
        if expected.is_eq() || a.starts_with(b) || b.starts_with(a) {
            assert_eq!(events, bound);
        }
    }
}

#[test]
fn initialized_pairs_scan_first_equal_ordinals_complete_miss_and_exact_events() {
    // Deliberate duplicate proves first hit wins even for an arbitrary initialized
    // prefix. Lookup must not assume sorted/unique rows or inspect later values.
    let rows: Vec<_> = ["", "éclair", "é", "é", "z"].into_iter()
        .enumerate().map(|(i, key)| (key.to_string(), Box::new(i))).collect();
    for (query, ordinal, comparisons, events) in [
        ("", Some(0), 1, 1),
        ("éclair", Some(1), 2, 9),
        ("é", Some(2), 3, 7),
        ("z", Some(4), 5, 9),
        ("ê", None, 5, 12),
        ("écl", None, 5, 14),
    ] {
        let mut usage = Usage::default();
        assert_eq!(initialized_pairs::first_equal(&rows, query, &mut usage), ordinal);
        assert_eq!(usage, Usage { work: events, comparisons });
        assert!(comparisons <= rows.len() as u128);
        assert!(events <= comparisons * (query.len() as u128 + 1));
    }
    let mut usage = Usage::default();
    assert_eq!(initialized_pairs::first_equal::<Box<usize>>(&[], "偏", &mut usage), None);
    assert_eq!(usage, Usage::default());
    // Both per-row and scan bounds attained: all complete equal byte spans are
    // needed to distinguish this strict-prefix miss.
    let prefix = [("éx".to_string(), ()), ("éy".to_string(), ())];
    assert_eq!(initialized_pairs::first_equal(&prefix, "é", &mut usage), None);
    assert_eq!(usage, Usage { work: 6, comparisons: 2 });
}

#[test]
fn initialized_pairs_move_only_update_order_and_exact_transfer_preserve_backing() {
    let mut rows = ExactBuffer::new(3).unwrap().into_initialized_vec();
    for (key, value) in [("z", 1usize), ("a", 2), ("é", 3)] {
        let mut incoming = Some((key.to_string(), Box::new(value)));
        initialized_pairs::push_from(&mut rows, &mut incoming);
        assert!(incoming.is_none());
    }
    let outer = rows.as_ptr();
    let key = rows[0].0.as_ptr();
    let old_value = std::ptr::from_ref(rows[0].1.as_ref());
    let replacement = Box::new(7);
    let replacement_ptr = std::ptr::from_ref(replacement.as_ref());
    let mut lookup = Usage::default();
    let ordinal = initialized_pairs::first_equal(&rows, "z", &mut lookup).unwrap();
    let retired = initialized_pairs::replace_value(&mut rows, ordinal, replacement);
    assert_eq!(lookup.comparisons, 1);
    assert_eq!(rows[0].0.as_ptr(), key);
    assert_eq!(std::ptr::from_ref(retired.as_ref()), old_value);
    assert_eq!(*retired, 1); // Caller still owns old value; leaf did not retire it.
    assert_eq!(std::ptr::from_ref(rows[0].1.as_ref()), replacement_ptr);
    assert_eq!(rows.as_ptr(), outer);
    let children: Vec<_> = rows.iter()
        .map(|(key, value)| (key.as_ptr(), std::ptr::from_ref(value.as_ref()))).collect();
    let mut sort = Usage::default();
    bounded_index::heapsort(&mut rows, &mut sort,
        |a, b, usage| initialized_pairs::compare(&a.0, &b.0, usage));
    assert!(sort.comparisons <= bounded_index::sort_comparison_bound(3).unwrap());
    let mut exact = ExactBuffer::new(rows.len()).unwrap().into_initialized_vec();
    let destination = exact.as_ptr();
    initialized_pairs::ordered_transfer(&mut rows, &mut exact);
    assert!(rows.is_empty());
    assert_eq!(rows.as_ptr(), outer); // Old empty outer still caller-owned.
    assert_eq!(exact.as_ptr(), destination);
    assert_eq!(exact.capacity(), exact.len());
    assert!(exact.iter().map(|(key, value)| (key.as_str(), **value))
        .eq([("a", 2), ("z", 7), ("é", 3)]));
    for (key, value) in &exact {
        assert!(children.contains(&(key.as_ptr(), std::ptr::from_ref(value.as_ref()))));
    }
}

#[test]
fn initialized_pairs_capacity_guards_preserve_incoming_and_transfer_sources() {
    let mut rows = ExactBuffer::new(1).unwrap().into_initialized_vec();
    let mut incoming = Some(Box::new(1usize));
    initialized_pairs::push_from(&mut rows, &mut incoming);
    incoming = Some(Box::new(2));
    let outer = rows.as_ptr();
    let incoming_ptr = std::ptr::from_ref(incoming.as_ref().unwrap().as_ref());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        initialized_pairs::push_from(&mut rows, &mut incoming);
    })).is_err());
    assert_eq!(rows.as_ptr(), outer);
    assert_eq!(rows.len(), 1);
    assert_eq!(std::ptr::from_ref(incoming.as_ref().unwrap().as_ref()), incoming_ptr);
    let mut wrong = ExactBuffer::new(2).unwrap().into_initialized_vec();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        initialized_pairs::ordered_transfer(&mut rows, &mut wrong);
    })).is_err());
    assert_eq!(rows.len(), 1);
    assert!(wrong.is_empty());
    let mut empty = ExactBuffer::<Box<usize>>::new(0).unwrap().into_initialized_vec();
    let mut exact = ExactBuffer::new(0).unwrap().into_initialized_vec();
    initialized_pairs::ordered_transfer(&mut empty, &mut exact);
    assert_eq!((empty.len(), exact.len(), exact.capacity()), (0, 0, 0));
}

#[test]
fn cached_lookup_one_per_candidate_and_real_key_backing_retention() {
    let trace = Rc::new(RefCell::new(Observations::default()));
    let mut o = owners(4, &trace);
    o.weight("same-key", ShapeSpec { dims: [2,0], rank: 1 }).unwrap();
    let key = o.work[0].0.as_ptr();
    let dims = o.work[0].1.as_ptr();
    o.weight("same-key", ShapeSpec { dims: [2,0], rank: 1 }).unwrap();
    assert_eq!(o.work[0].0.as_ptr(), key);
    // New dims exist while old dims still live, so equality is not an elision.
    assert_ne!(o.work[0].1.as_ptr(), dims);
    o.bias("same-key", || 9).unwrap();
    assert_eq!(o.work[0].0.as_ptr(), key);
    assert_eq!(o.work[0].1, [9]);
    assert_eq!(trace.borrow().searches, 3);
    assert_eq!(o.lookup_usage.comparisons, 2);
    assert_eq!(o.weight("same-key", ShapeSpec { dims: [8,0], rank: 1 }),
        Err(ProjectionError::Semantic("conflicting replicated source shape")));
    assert_eq!(trace.borrow().searches, 4);
    assert!(matches!(o.stage, ChildStage::WeightDims(_)));
    assert_eq!(trace.borrow().events.iter().filter(|e| e.0 == "weight-before-name").count(), 2);
    drop(o);
    assert_sponsor_released(&trace);
}

#[test]
fn weight_and_bias_allocation_order_failure_and_replacement_custody() {
    let trace = Rc::new(RefCell::new(Observations::default()));
    let mut o = owners(4, &trace);
    o.weight("x", ShapeSpec { dims: [2,0], rank: 1 }).unwrap();
    trace.borrow_mut().fail = Some("replacement-old");
    assert_eq!(o.bias("x", || 7), Err(ProjectionError::Injected));
    assert_eq!(o.work[0].1, [7]);
    assert_eq!(o.replacement_old_vec.as_deref(), Some([2].as_slice()));
    assert_eq!(o.incoming_name.as_deref(), Some("x"));
    let events: Vec<_> = trace.borrow().events.iter().map(|e| e.0).collect();
    assert!(events.iter().position(|e| *e == "weight-dims-box") < events.iter().position(|e| *e == "weight-before-name"));
    assert!(events.iter().position(|e| *e == "bias-name-bytes") < events.iter().position(|e| *e == "bias-before-dims"));
    assert_eq!(trace.borrow().cover_drops, 0);
    drop(o);
    assert_eq!(trace.borrow().cover_drops, 1);
    assert_sponsor_released(&trace);
}

#[test]
fn staged_failures_keep_real_children_and_no_premature_lookup() {
    for seam in ["weight-before-dims", "weight-dims-box", "weight-before-name", "weight-name-box", "weight-name-bytes", "ready", "incoming-pair"] {
        let trace = Rc::new(RefCell::new(Observations::default()));
        let mut o = owners(1, &trace);
        trace.borrow_mut().fail = Some(seam);
        assert_eq!(o.weight("hello", ShapeSpec { dims: [2,3], rank: 2 }), Err(ProjectionError::Injected));
        assert_eq!(trace.borrow().searches, usize::from(!matches!(seam, "weight-before-dims" | "weight-dims-box")));
        match seam {
            "weight-dims-box" => assert!(matches!(&o.stage, ChildStage::WeightDimsBox(d) if d.as_ref() == [2,3])),
            "weight-before-name" => assert!(matches!(&o.stage, ChildStage::WeightDims(d) if d == &[2,3])),
            "weight-name-box" => assert!(matches!(&o.stage, ChildStage::WeightNameBox { dims, bytes } if dims == &[2,3] && bytes.as_ref() == b"hello")),
            "weight-name-bytes" => assert!(matches!(&o.stage, ChildStage::WeightNameBytes { dims, bytes } if dims == &[2,3] && bytes == b"hello")),
            "incoming-pair" => assert!(matches!(&o.incoming_pair, Some((name,d)) if name == "hello" && d == &[2,3])),
            _ => {},
        }
        assert_eq!(trace.borrow().cover_drops, 0);
        drop(o);
        assert_eq!(trace.borrow().cover_drops, 1);
        assert_sponsor_released(&trace);
    }
    for seam in ["bias-before-name", "bias-name-box", "bias-name-bytes", "bias-before-dims", "bias-dims-box", "ready", "incoming-pair"] {
        let trace = Rc::new(RefCell::new(Observations::default()));
        let mut o = owners(1, &trace);
        trace.borrow_mut().fail = Some(seam);
        assert_eq!(o.bias("hello", || 4), Err(ProjectionError::Injected));
        assert_eq!(trace.borrow().searches, usize::from(matches!(seam, "ready" | "incoming-pair")));
        if seam == "bias-before-dims" {
            assert!(matches!(&o.stage, ChildStage::BiasName(name) if name == "hello"));
        }
        drop(o);
        assert_eq!(trace.borrow().cover_drops, 1);
        assert_sponsor_released(&trace);
    }
}

#[test]
fn exact_outer_vec_empty_small_maximum_and_transfer_overlap() {
    for n in [0, 1, 10] {
        let trace = Rc::new(RefCell::new(Observations::default()));
        let mut o = owners(n, &trace);
        assert!(o.work.is_empty());
        assert_eq!(o.work.capacity(), 2*n);
        let outer = o.work.as_ptr();
        assert_eq!(trace.borrow().last_outer_vec_ptr, Some(outer));
        for i in (0..2*n).rev() { o.bias(&format!("key-{i:02}"), || i).unwrap(); }
        let children: Vec<_> = o.work.iter().map(|p| (p.0.as_ptr(), p.1.as_ptr())).collect();
        o.order().unwrap();
        o.finish((0..2*n).sum()).unwrap();
        assert_eq!(o.work.len(), 2*n);
        assert_eq!(o.work.capacity(), 2*n);
        assert_eq!(o.work.as_ptr(), outer);
        assert!(o.work.windows(2).all(|p| p[0].0 < p[1].0));
        for p in &o.work { assert!(children.contains(&(p.0.as_ptr(), p.1.as_ptr()))); }
        drop(o);
        assert_sponsor_released(&trace);
    }
    let trace = Rc::new(RefCell::new(Observations::default()));
    let mut o = owners(4, &trace);
    o.bias("z", || 3).unwrap(); o.bias("a", || 2).unwrap();
    o.order().unwrap();
    let old_outer = o.work.as_ptr();
    let children: Vec<_> = o.work.iter().map(|p| (p.0.as_ptr(), p.1.as_ptr())).collect();
    trace.borrow_mut().fail = Some("outer-vec");
    assert_eq!(o.finish(5), Err(ProjectionError::Injected));
    let ChildStage::OuterVec(staged) = &o.stage else { panic!("lost destination owner") };
    assert!(staged.is_empty());
    assert_eq!(staged.capacity(), 2);
    assert_eq!(trace.borrow().last_outer_vec_ptr, Some(staged.as_ptr()));
    assert_ne!(staged.as_ptr(), old_outer);
    assert_eq!(o.work.as_ptr(), old_outer);
    assert!(o.work.iter().map(|p| (p.0.as_ptr(), p.1.as_ptr())).eq(children));
    assert_eq!(o.final_seq.capacity(), 0);
    assert_eq!(trace.borrow().cover_drops, 0);
    drop(o);
    assert_sponsor_released(&trace);

    let trace = Rc::new(RefCell::new(Observations::default()));
    let mut o = owners(4, &trace);
    o.bias("z", || 3).unwrap(); o.bias("a", || 2).unwrap();
    o.order().unwrap();
    let old_outer = o.work.as_ptr();
    let children: Vec<_> = o.work.iter().map(|p| (p.0.as_ptr(), p.1.as_ptr())).collect();
    trace.borrow_mut().fail = Some("outer-overlap");
    assert_eq!(o.finish(5), Err(ProjectionError::Injected));
    assert_eq!(o.work.len(), 2);
    assert_eq!(o.work.capacity(), 8);
    assert_eq!(o.final_seq.len(), 0);
    assert_eq!(o.final_seq.capacity(), 2);
    assert_eq!(o.work.as_ptr(), old_outer);
    assert_ne!(o.final_seq.as_ptr(), old_outer);
    assert_eq!(trace.borrow().last_outer_vec_ptr, Some(o.final_seq.as_ptr()));
    assert_eq!(trace.borrow().cover_drops, 0);
    // Retire failed destination before retry; this is test-only owner inspection.
    drop(std::mem::take(&mut o.final_seq));
    trace.borrow_mut().fail = Some("finished");
    assert_eq!(o.finish(5), Err(ProjectionError::Injected));
    assert_eq!(o.registry_inventory(), Err(ProjectionError::Phase));
    // Refusal after the old outer owner drops leaves the moved children covered.
    assert_eq!(trace.borrow().events.last(), Some(&("finished", 2, 0)));
    assert_eq!(trace.borrow().cover_drops, 0);
    assert_eq!(o.work.capacity(), 2);
    assert_eq!(trace.borrow().last_outer_vec_ptr, Some(o.work.as_ptr()));
    assert_ne!(o.work.as_ptr(), old_outer);
    assert_eq!(o.work[0].0, "a");
    assert_eq!(o.work[1].0, "z");
    assert_eq!(o.final_seq.capacity(), 0);
    assert!(o.work.iter().map(|p| (p.0.as_ptr(), p.1.as_ptr())).eq(children));
    drop(o);
    assert_sponsor_released(&trace);
}

#[test]
fn outer_vec_constructor_layout_overflow_under_cover() {
    let trace = Rc::new(RefCell::new(Observations::default()));
    let mut o = owners(2, &trace);
    o.bias("x", || 2).unwrap();
    let outer = o.work.as_ptr();
    let event_count = trace.borrow().events.len();
    assert_eq!(o.empty_pair_vec(usize::MAX), Err(ProjectionError::Storage(bounded_index::Error::Overflow)));
    assert_eq!(trace.borrow().events[event_count..], [("outer-before-new", 1, 0)]);
    assert_eq!(trace.borrow().last_outer_vec_ptr, Some(outer));
    assert!(matches!(o.stage, ChildStage::Empty));
    assert_eq!(o.work.as_ptr(), outer);
    assert_eq!(o.work[0].0, "x");
    assert_eq!(o.work[0].1, [2]);
    o.cover.observe("outer-after-layout-overflow");
    drop(o);
    assert_sponsor_released(&trace);
}

#[test]
fn real_nested_exact_prefix_error_and_external_unwind_under_test_cover() {
    let trace = Rc::new(RefCell::new(Observations::default()));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut o = owners(1, &trace);
        o.stage = ChildStage::BiasName("retained-name".into());
        o.cover.observe("nested-before-factory");
        let _ = bounded_index::exact_box::<usize>(4, |index| {
            o.cover.observe("nested-initialized-prefix");
            assert_eq!(trace.borrow().cover_drops, 0);
            assert!(matches!(&o.stage, ChildStage::BiasName(name) if name == "retained-name"));
            assert_ne!(index, 2, "nested initialized-prefix unwind");
            index
        });
    }));
    assert!(result.is_err());
    assert_eq!(trace.borrow().cover_drops, 1);
    assert_sponsor_released(&trace);
    let trace = Rc::new(RefCell::new(Observations::default()));
    let mut o = owners(1, &trace);
    o.stage = ChildStage::WeightDims(vec![2,3]);
    o.cover.observe("nested-before-overflow");
    assert!(matches!(bounded_index::exact_box::<u8>(usize::MAX, |_| unreachable!()), Err(bounded_index::Error::Overflow)));
    o.cover.observe("nested-after-overflow");
    assert!(matches!(&o.stage, ChildStage::WeightDims(dims) if dims == &[2,3]));
    // Actual consuming incomplete finish; real String/Vec prefix, no fake Drop.
    let mut prefix: ExactBuffer<(String, Vec<usize>)> = ExactBuffer::new(2).unwrap();
    prefix.push(("real-prefix".into(), vec![2usize])).unwrap();
    o.cover.observe("incomplete-before-consuming-finish");
    assert!(matches!(prefix.finish(), Err(bounded_index::Error::Incomplete)));
    o.cover.observe("incomplete-after-consuming-finish");
    let mut full: ExactBuffer<(String, Vec<usize>)> = ExactBuffer::new(0).unwrap();
    o.cover.observe("rejected-before-consuming-push");
    assert_eq!(full.push(("rejected-owned-key".into(), vec![3usize])), Err(bounded_index::Error::Capacity));
    o.cover.observe("rejected-after-consuming-push");
    drop(full); // Retire even this empty prefix owner before releasing cover.
    assert_eq!(trace.borrow().cover_drops, 0);
    drop(o);
    assert_eq!(trace.borrow().cover_drops, 1);
    assert_sponsor_released(&trace);
}

#[test]
fn outer_vec_failure_and_external_unwind() {
    for seam in ["outer-before-new", "outer-vec"] {
        let trace = Rc::new(RefCell::new(Observations { fail: Some(seam), ..Observations::default() }));
        let result = ProjectionOwners::new(Certificate { operations: 2, name_bytes: 10, id_bytes: 10, attributes: 2 }, cover(&trace));
        assert!(matches!(result, Err(ProjectionError::Injected)));
        assert_eq!(trace.borrow().cover_drops, 1);
        assert_sponsor_released(&trace);
        let trace = trace.borrow();
        assert_eq!(trace.events.last().unwrap().0, seam);
        assert_eq!(trace.last_outer_vec_ptr.is_some(), seam == "outer-vec");
    }
    for seam in ["outer-before-new", "outer-vec"] {
        let trace = Rc::new(RefCell::new(Observations { panic: Some(seam), ..Observations::default() }));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = owners(2, &trace);
        }));
        assert!(result.is_err());
        assert_sponsor_released(&trace);
        let trace = trace.borrow();
        assert_eq!(trace.events.last().unwrap().0, seam);
        assert_eq!(trace.last_outer_vec_ptr.is_some(), seam == "outer-vec");
        assert!(trace.first_outer_bytes > 0);
    }
    for seam in ["outer-vec", "outer-overlap", "finished"] {
        let trace = Rc::new(RefCell::new(Observations::default()));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut o = owners(2, &trace);
            o.bias("x", || 2).unwrap();
            trace.borrow_mut().panic = Some(seam);
            let _ = o.finish(2);
        }));
        assert!(result.is_err());
        assert_eq!(trace.borrow().events.last().unwrap().0, seam);
        assert_sponsor_released(&trace);
    }
    let trace = Rc::new(RefCell::new(Observations::default()));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut o = owners(2, &trace);
        o.bias("x", || 2).unwrap();
        trace.borrow_mut().panic = Some("replacement-old");
        let _ = o.bias("x", || 7);
    }));
    assert!(result.is_err());
    assert_eq!(trace.borrow().cover_drops, 1);
    assert_sponsor_released(&trace);
}

#[test]
fn impossible_utf8_error_keeps_actual_byte_owner_and_previous_dims() {
    let trace = Rc::new(RefCell::new(Observations::default()));
    let mut o = owners(1, &trace);
    o.cover.observe("utf8-before-byte-factory");
    let bytes = bounded_index::exact_box(2, |_| 255u8).unwrap().into_vec();
    o.cover.observe("utf8-before-error-transport");
    let error = String::from_utf8(bytes).unwrap_err();
    o.stage = ChildStage::Utf8Failure { error, dims: Some(vec![2,3]) };
    o.cover.observe("utf8-error-owned");
    assert_eq!(o.commit(None), Err(ProjectionError::Storage(bounded_index::Error::Capacity)));
    let ChildStage::Utf8Failure { error, dims } = &o.stage else { panic!("lost owner") };
    assert_eq!(error.as_bytes(), [255,255]);
    assert_eq!(dims.as_deref(), Some([2,3].as_slice()));
    assert_eq!(trace.borrow().searches, 0);
    drop(o);
    assert_sponsor_released(&trace);
}

#[test]
fn real_test_sponsor_capacity_boundary_and_independent_fixture_census() {
    use std::mem::size_of;
    use pllm_garble::shared_allocation::Error;
    // Independent FIXTURE census, not Certificate::finite or a production quote.
    // At most twenty candidates, 1024 name bytes each, rank <= 2, two outer
    // buffers. Add explicit extra nested/prefix/UTF8 fixtures and retained names.
    // Borrowed input plans/names and external test telemetry remain harness-owned.
    let fixture_backing = 2*20*size_of::<Pair>() + 20*1024 + 40*size_of::<usize>()
        + 4*size_of::<usize>() + 2*size_of::<Pair>() + 64 + 4*size_of::<usize>();
    // Finite independent test control pool includes owners, nested helper prefix
    // headers, transports, errors and caller result/residual endpoints. This is
    // deliberately NOT a literal complete source-site/control-union tariff.
    let typed_controls = [
        size_of::<ProjectionOwners>(), // Includes the inline finish/count witness.
        size_of::<PendingProjection>(),
        size_of::<Result<PendingProjection, ProjectionError>>(),
        size_of::<TestCover>(),
        size_of::<ExactBuffer<Pair>>(), size_of::<ExactBuffer<u8>>(), size_of::<ExactBuffer<usize>>(),
        size_of::<Box<[u8]>>(), size_of::<Box<[usize]>>(),
        size_of::<Vec<Pair>>(), size_of::<Vec<u8>>(), size_of::<Vec<usize>>(), size_of::<String>(),
        size_of::<std::string::FromUtf8Error>(), size_of::<Option<Pair>>(), size_of::<Option<Vec<usize>>>(),
        size_of::<Result<ProjectionOwners, ProjectionError>>(),
        size_of::<Result<Box<[usize]>, bounded_index::Error>>(),
        size_of::<Result<String, std::string::FromUtf8Error>>(),
        size_of::<Result<std::convert::Infallible, ProjectionError>>(),
        size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, ProjectionError>, ()>>(),
    ].into_iter().try_fold(0usize, usize::checked_add).unwrap();
    let fixture_control_pool = 64*1024;
    assert!(typed_controls <= fixture_control_pool);
    assert!(fixture_backing + fixture_control_pool <= TEST_SPONSOR_PAYLOAD_BYTES);

    let initial = OwnedBudget::resources().unwrap().initial_reserved_bytes;
    let charged = TEST_SPONSOR_PAYLOAD_BYTES + size_of::<OwnedExternalCharge>();
    let exact_limit = initial.checked_add(charged).unwrap();
    let short = OwnedBudget::new(exact_limit - 1).unwrap();
    let before = short.budget().used_bytes();
    let mut factory_entered = false;
    let refused = (|| -> Result<(), Error> {
        let _charge = short.charge_external(TEST_SPONSOR_PAYLOAD_BYTES)?;
        factory_entered = true;
        let _ = ExactBuffer::<Pair>::new(2).unwrap();
        Ok(())
    })();
    assert!(refused.is_err());
    assert!(!factory_entered);
    assert_eq!(short.budget().used_bytes(), before);

    // Keep the original sponsor boundary independent. The first outer now also
    // needs its distinct payload allowance and guard on this same root.
    let first_outer_charged = 4*size_of::<Pair>() + size_of::<OwnedExternalCharge>();
    let root = OwnedBudget::new(exact_limit.checked_add(first_outer_charged).unwrap()).unwrap();
    let baseline = root.budget().used_bytes();
    let root_id = std::ptr::from_ref(root.budget()) as usize;
    let charge = root.charge_external(TEST_SPONSOR_PAYLOAD_BYTES).unwrap();
    assert_eq!(root.budget().used_bytes(), exact_limit);
    let trace = Rc::new(RefCell::new(Observations {
        budget: Some(root), baseline_bytes: baseline, sponsor_bytes: charged, root_id,
        ..Observations::default()
    }));
    let cover = TestCover { observations: trace.clone(), first_outer_charge: None, charge };
    cover.observe("sponsor-before-factories");
    let mut o = ProjectionOwners::new(Certificate { operations: 2, name_bytes: 10, id_bytes: 10, attributes: 2 }, cover).ok().unwrap();
    o.bias("x", || 2).unwrap();
    o.bias("x", || 3).unwrap(); // Real old dimensions/key retirement under charge.
    o.order().unwrap();
    o.finish(3).unwrap(); // Real old/new outer coexistence under same charge.
    {
        let observed = trace.borrow();
        assert!(observed.budget_samples.iter().any(|s| s.0 == "replacement-old"));
        assert!(observed.budget_samples.iter().any(|s| s.0 == "outer-overlap"));
    }
    drop(o);
    assert_sponsor_released(&trace);
}

#[test]
fn first_outer_payload_exact_and_one_short_before_factory() {
    use std::mem::size_of;

    // Limits come from certificate candidates, ABI sizes and the root's public
    // bootstrap contract. Neither factory success nor observed capacity mints
    // this allowance. The broad fixture sponsor remains independently reserved.
    let initial = OwnedBudget::resources().unwrap().initial_reserved_bytes;
    let sponsor_bytes = TEST_SPONSOR_PAYLOAD_BYTES.checked_add(size_of::<OwnedExternalCharge>()).unwrap();
    for n in [0usize, 1, 10] {
        let candidates = n.checked_mul(2).unwrap();
        let payload = candidates.checked_mul(size_of::<Pair>()).unwrap();
        let first_outer_bytes = payload.checked_add(size_of::<OwnedExternalCharge>()).unwrap();
        let exact_limit = initial.checked_add(sponsor_bytes).unwrap().checked_add(first_outer_bytes).unwrap();
        for short in [true, false] {
            let limit = exact_limit - usize::from(short);
            let root = OwnedBudget::new(limit).unwrap();
            assert_eq!(root.budget().used_bytes(), initial);
            let root_id = std::ptr::from_ref(root.budget()) as usize;
            let charge = root.charge_external(TEST_SPONSOR_PAYLOAD_BYTES).unwrap();
            assert_eq!(charge.charged_bytes(), sponsor_bytes);
            let trace = Rc::new(RefCell::new(Observations {
                budget: Some(root), baseline_bytes: initial, sponsor_bytes, root_id,
                ..Observations::default()
            }));
            let cover = TestCover { observations: trace.clone(), first_outer_charge: None, charge };
            cover.observe("sponsor-before-factories");
            let c = Certificate { operations: n, name_bytes: 1024, id_bytes: 1024, attributes: 16 };
            assert_eq!(c.first_outer_payload_bytes().unwrap(), payload);
            let result = ProjectionOwners::new(c, cover);
            if short {
                assert!(matches!(result, Err(ProjectionError::FirstOuterReservation)));
                let observed = trace.borrow();
                // No first outer checkpoint or allocation/transfer was entered.
                assert!(observed.events.is_empty());
                assert!(observed.last_outer_vec_ptr.is_none());
                assert_eq!(observed.first_outer_bytes, 0);
            } else {
                let o = result.ok().expect("exact first-outer allowance");
                assert!(o.work.is_empty());
                assert_eq!(o.work.capacity(), candidates);
                let charge = o.cover.first_outer_charge.as_ref().unwrap();
                assert_eq!(charge.payload_bytes(), payload);
                assert_eq!(charge.charged_bytes(), first_outer_bytes);
                let observed = trace.borrow();
                let root = observed.budget.as_ref().unwrap();
                assert!(charge.is_for(root.budget()));
                assert_eq!(root.budget().used_bytes(), limit);
                assert_eq!(observed.cover_drops, 0);
                assert_eq!(observed.events, [("outer-before-new", 0, 0), ("outer-vec", 0, 0)]);
                assert_eq!(observed.last_outer_vec_ptr, Some(o.work.as_ptr()));
                assert_eq!(observed.budget_samples.as_slice(), [
                    ("sponsor-before-factories", root_id, initial + sponsor_bytes),
                    ("outer-before-new", root_id, limit),
                    ("outer-vec", root_id, limit),
                ]);
                drop(observed);
                drop(o);
            }
            assert_sponsor_released(&trace);
        }
    }
}

#[test]
fn first_outer_payload_checked_overflow_before_factory() {
    // Candidate count still fits usize; its Pair payload byte product does not.
    let operations = usize::MAX / (2*std::mem::size_of::<Pair>()) + 1;
    assert!(operations.checked_mul(2).is_some());
    assert!(operations.checked_mul(2).unwrap().checked_mul(std::mem::size_of::<Pair>()).is_none());
    let c = Certificate { operations, name_bytes: 0, id_bytes: 0, attributes: 0 };
    assert!(matches!(c.first_outer_payload_bytes(), Err(ProjectionError::BoundOverflow)));
    let trace = Rc::new(RefCell::new(Observations::default()));
    assert!(matches!(ProjectionOwners::new(c, cover(&trace)), Err(ProjectionError::BoundOverflow)));
    assert!(trace.borrow().events.is_empty());
    assert!(trace.borrow().last_outer_vec_ptr.is_none());
    assert_eq!(trace.borrow().first_outer_bytes, 0);
    assert_sponsor_released(&trace);
}

#[test]
fn finite_checked_bounds_not_price_and_domain_before_factories() {
    let c = Certificate { operations: 5, name_bytes: 17, id_bytes: 11, attributes: 4 };
    let b = c.finite().unwrap();
    assert_eq!(b.candidates, 10);
    assert_eq!(c.first_outer_payload_bytes().unwrap(), 10*std::mem::size_of::<Pair>());
    assert_eq!(b.known_comparisons, 10);
    assert_eq!(b.attribute_successors, 50);
    assert_eq!(b.comparisons, 2*(5+9)*4);
    assert_eq!(b.backing, 20*std::mem::size_of::<Pair>() as u128 + 170 + 20*std::mem::size_of::<usize>() as u128);
    assert!(matches!(Certificate { operations: usize::MAX, ..c }.finite(), Err(ProjectionError::BoundOverflow)));
    let p = plan(vec![operation("long-id", Op::RmsNorm, u64::MAX, json!({"weight":"long-name"}))]);
    for bad in [Certificate { operations: 1, ..certificate(&p) },
        Certificate { name_bytes: 1, ..certificate(&p) }, Certificate { id_bytes: 1, ..certificate(&p) },
        Certificate { attributes: 0, ..certificate(&p) }] {
        let trace = Rc::new(RefCell::new(Observations::default()));
        assert!(matches!(sequence_projection(&p, WeightMode::Private, bad, cover(&trace)), Err(ProjectionError::BoundOverflow)));
        assert!(trace.borrow().events.is_empty());
        assert_sponsor_released(&trace);
    }
}

#[test]
fn long_prefix_lookup_and_sort_span_bounds_independent_counts() {
    let trace = Rc::new(RefCell::new(Observations::default()));
    let mut o = owners(10, &trace); // Twenty total candidates, not ten births.
    for i in (0..10).rev() { o.bias(&format!("{}-{i:02}", "a".repeat(100)), || i).unwrap(); }
    assert_eq!(trace.borrow().searches, 10);
    assert_eq!(o.lookup_usage.comparisons, 45);
    assert_eq!(o.lookup_usage.work, 45*104);
    o.order().unwrap();
    assert!(o.sort_usage.comparisons <= 2*(5+9)*4);
    assert!(o.sort_usage.work >= o.sort_usage.comparisons*104);
    for _ in 0..10 { o.bias(&format!("{}-00", "a".repeat(100)), || 0).unwrap(); }
    assert_eq!(trace.borrow().searches, 20);
    drop(o);
    assert_sponsor_released(&trace);
}

// Small independent lexical expansion checker for this CLOSED storage syntax.
// Reads actual rule bodies, expands nested storage calls, and compares the WHOLE
// legacy body against both literal fixture and untouched production. This is not
// a general Rust parser. Executable hygiene/semantic fixtures above are separate.
fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_whitespace() { continue; }
        if c == '/' && chars.peek() == Some(&'/') {
            for c in chars.by_ref() { if c == '\n' { break; } }
            continue;
        }
        let mut token = c.to_string();
        if c == '"' {
            let mut escaped = false;
            for c in chars.by_ref() {
                token.push(c);
                if c == '"' && !escaped { break; }
                escaped = c == '\\' && !escaped;
            }
        } else if c.is_alphanumeric() || c == '_' {
            while chars.peek().is_some_and(|c| c.is_alphanumeric() || *c == '_') { token.push(chars.next().unwrap()); }
        }
        out.push(token);
    }
    out
}

fn close(t: &[String], start: usize) -> usize {
    let end = match t[start].as_str() { "(" => ")", "[" => "]", "{" => "}", _ => panic!("not a group") };
    let mut i = start + 1;
    while i < t.len() {
        if t[i] == end { return i; }
        if matches!(t[i].as_str(), "(" | "[" | "{") { i = close(t, i); }
        i += 1;
    }
    panic!("unclosed group")
}

fn body(text: &str, marker: &str) -> Vec<String> {
    let text = &text[text.find(marker).expect("fixture marker") + marker.len()..];
    let t = tokens(text);
    let begin = t.iter().position(|s| s == "{").unwrap();
    t[begin+1..close(&t, begin)].to_vec()
}

fn split_args(t: &[String]) -> Vec<Vec<String>> {
    let mut args = vec![];
    let mut begin = 0;
    let mut i = 0;
    while i < t.len() {
        if matches!(t[i].as_str(), "(" | "[" | "{") { i = close(t, i); }
        else if t[i] == "," { args.push(t[begin..i].to_vec()); begin = i+1; }
        i += 1;
    }
    if begin < t.len() { args.push(t[begin..].to_vec()); }
    args
}

fn substitute(t: &[String], bindings: &BTreeMap<String, Vec<String>>) -> Vec<String> {
    let mut out = vec![];
    let mut i = 0;
    while i < t.len() {
        if t[i] == "$" {
            if let Some(value) = t.get(i+1).and_then(|s| bindings.get(s)) {
                out.extend_from_slice(value); i += 2; continue;
            }
        }
        out.push(t[i].clone()); i += 1;
    }
    out
}

fn expand_storage(t: &[String], rules: &[(Vec<String>, Vec<String>)]) -> Vec<String> {
    let mut out = vec![];
    let mut i = 0;
    while i < t.len() {
        if t[i] == "storage" && t.get(i+1).is_some_and(|s| s == "!") {
            let end = close(t, i+2);
            let args = split_args(&t[i+3..end]);
            assert_eq!(args[0], ["legacy"]);
            let (pattern, template) = rules.iter().find(|(p, _)| p[2] == args[1][0]).expect("closed legacy rule");
            let expanded = if args[1] == ["dims"] {
                // The sole variadic rule: verify its literal template too.
                assert_eq!(*template, tokens("vec![$($d),+]"));
                let mut e = tokens("vec![");
                for (j, arg) in args[2..].iter().enumerate() { if j != 0 { e.push(",".into()); } e.extend_from_slice(arg); }
                e.push("]".into()); e
            } else {
                let mut bindings = BTreeMap::new();
                let mut cursor = 4;
                let mut argument = 2;
                while cursor < pattern.len() {
                    if pattern[cursor] == "$" {
                        bindings.insert(pattern[cursor+1].clone(), args[argument].clone());
                        argument += 1;
                        cursor += 2;
                    }
                    cursor += 1;
                }
                substitute(template, &bindings)
            };
            out.extend(expand_storage(&expanded, rules));
            i = end + 1;
        } else { out.push(t[i].clone()); i += 1; }
    }
    out
}

#[test]
fn entire_legacy_body_literal_expansion_fixture_and_untouched_owner() {
    let source = include_str!("source_shape_projection.rs");
    let storage = body(source, "macro_rules! storage");
    let mut rules = vec![];
    let mut i = 0;
    while i < storage.len() {
        if storage[i] == "(" {
            let end = close(&storage, i);
            let start = end + 3; // => is two punctuation tokens.
            assert_eq!(storage[start], "{");
            let stop = close(&storage, start);
            if storage[i+1] == "legacy" { rules.push((storage[i+1..end].to_vec(), storage[start+1..stop].to_vec())); }
            i = stop + 1;
        } else { i += 1; }
    }
    let driver = &source[source.find("macro_rules! shape_driver").unwrap()..];
    let mut skeleton = body(driver, "$emit!");
    let start = skeleton.iter().position(|s| s == "{").unwrap();
    skeleton = skeleton[start+1..close(&skeleton, start)].to_vec();
    let mut bindings = BTreeMap::new();
    for name in ["plan", "weights", "vocabulary", "shapes", "known", "op", "name", "shape", "count", "total", "n", "d", "s"] {
        bindings.insert(name.to_string(), vec![name.to_string()]);
    }
    bindings.insert("strategy".into(), vec!["legacy".into()]);
    let actual = expand_storage(&substitute(&skeleton, &bindings), &rules);
    let fixture = body(include_str!("source_shape_projection_tests.rs"), "fn frozen_legacy(");
    let production = body(include_str!("program.rs"), "fn source_shapes_from_plan(");
    assert_eq!(actual, fixture, "full macro expansion differs from independent legacy fixture");
    let legacy_head = tokens(r#"
        let vocabulary = plan.prefill.operations.iter().find(|op| op.operator == Op::OutputHead)
            .ok_or("missing complete head")?.output_shape[1] as usize;
    "#);
    let explicit_head = tokens(r#"
        let vocabulary = first_output_head(&plan.prefill.operations)
            .ok_or("missing complete head")?.output_shape[1] as usize;
    "#);
    assert!(fixture.starts_with(&legacy_head));
    assert!(production.starts_with(&explicit_head));
    // Frozen macro still models the old owned temporary. Permit ONLY these
    // Exact borrowed-known and explicit slice-entry substitutions only;
    // returned shape storage and insertion/advance order stay pinned.
    let mut borrowed_fixture = fixture[legacy_head.len()..].to_vec();
    for (old, new) in [
        ("let mut shapes = BTreeMap::new();", "let mut shapes = const { BTreeMap::new() };"),
        ("let mut known = BTreeMap::new();", "let mut known = const { BTreeMap::<&str, usize>::new() };"),
        ("for op in &plan.prefill.operations {",
         "let mut cursor = plan.prefill.operations.as_slice(); while let [op, tail @ ..] = cursor {"),
        ("known.get(&op.inputs[0])", "known.get(op.inputs[0].as_str())"),
        ("known.insert(op.id.clone(), *op.output_shape.last().unwrap() as usize);",
         "known.insert(op.id.as_str(), *op.output_shape.last().unwrap() as usize); cursor = tail;"),
    ] {
        let old = tokens(old);
        let sites: Vec<_> = borrowed_fixture.windows(old.len()).enumerate()
            .filter_map(|(i, window)| (window == old.as_slice()).then_some(i)).collect();
        assert_eq!(sites.len(), 1, "borrowed-known substitution must be unique");
        borrowed_fixture.splice(sites[0]..sites[0] + old.len(), tokens(new));
    }
    assert_eq!(production[explicit_head.len()..], borrowed_fixture,
        "production shape storage and precedence must remain unchanged");
}
