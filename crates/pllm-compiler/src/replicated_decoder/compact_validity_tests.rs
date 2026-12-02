//! Local custody qualification; no whole-request/producer-export issuer.
use super::*;
use crate::replicated_decoder::program::original_import::OriginalImportedView;
use crate::replicated_decoder::{
    program::schedule_finalization as shared, source_registry::SourceRegistry,
};
use compact_admission::{RequestOwners, RequestWork};
use shared::BorrowedOrderedNodes;

#[path = "compact_validity_compound_witness_tests.rs"]
mod compound_witness;

struct Fixture {
    plan: pllm_models::DecoderPlan,
    sources: BTreeMap<String, SourceTensor>,
    norms: SourceNorms,
    rows: usize,
    width: usize,
}

impl Fixture {
    fn new(rows: usize, width: usize) -> Self {
        let config = serde_json::to_vec(&serde_json::json!({
            "model_type":"qwen2", "hidden_size":width, "intermediate_size":width,
            "num_hidden_layers":1, "num_attention_heads":1, "num_key_value_heads":1,
            "head_dim":width, "vocab_size":3, "tie_word_embeddings":false,
            "hidden_act":"silu", "attention_bias":false, "max_position_embeddings":64,
            "rope_theta":10000, "rms_norm_eps":0.000001, "attention_dropout":0.0,
            "use_sliding_window":false, "use_cache":true, "max_window_layers":1
        }))
        .unwrap();
        let mut plan = lower_with_weights(&config, rows, 1, WeightMode::Public).unwrap();
        let mut prefix: Vec<_> = plan
            .prefill
            .operations
            .iter()
            .filter(|op| op.operator == Op::RmsNorm)
            .cloned()
            .collect();
        assert_eq!(prefix.len(), 3);
        // Original operator IDs/gamma sources, on a declared immutable local
        // state input. Declaration, not a retrospectively blessed numeric View.
        prefix[0].inputs = vec!["state.local".into()];
        prefix[1].inputs = vec!["state.local".into()];
        prefix[2].inputs = vec![prefix[0].id.clone()];
        for op in &mut prefix {
            op.output_shape = vec![1, rows as u64, width as u64];
        }
        prefix.extend(
            plan.prefill
                .operations
                .iter()
                .filter(|op| op.operator != Op::RmsNorm)
                .cloned(),
        );
        plan.prefill.operations = prefix;
        plan.prefill.output = plan.prefill.operations[2].id.clone();
        plan.prefill.state_inputs.push(pllm_models::StateTensor {
            id: "state.local".into(),
            layer: None,
            kind: pllm_models::StateKind::Recurrent,
            shape: vec![1, rows as u64, width as u64],
            maximum_sequence: rows as u64,
        });
        let sources = Program::source_shapes_with_weights(&config, rows, 1, WeightMode::Public)
            .unwrap()
            .into_iter()
            .map(|(key, shape)| {
                let public = key.contains("norm");
                let data = vec![if public { ONE / 2 } else { 0 }; shape.iter().product()];
                let mut hash = Sha256::new();
                for value in &data {
                    hash.update(value.to_le_bytes());
                }
                let source = SourceTensor {
                    shape,
                    lower: data[0],
                    upper: data[0],
                    digest: hash.finalize().into(),
                    public_q18: public.then_some(data),
                    row_l1: None,
                    row_squared_norm: None,
                    row_l1_squared_sum: None,
                };
                (key, source)
            })
            .collect();
        Self {
            plan,
            sources,
            norms: SourceNorms::new(),
            rows,
            width,
        }
    }

    fn policy(&self) -> ExecutionPolicy {
        ExecutionPolicy {
            range_policy: RangePolicy::Checked,
            max_abs_activation: 1,
            ..ExecutionPolicy::default()
        }
    }

    fn validated(&self) -> ValidatedSourceDescriptors<'_> {
        let shapes = self
            .sources
            .iter()
            .map(|(key, source)| (key.clone(), source.shape.clone()))
            .collect();
        validate_source_records(
            &self.plan.prefill,
            &shapes,
            &self.sources,
            WeightMode::Public,
            self.policy(),
            &self.norms,
        )
        .unwrap()
    }

    fn imports(&self) -> Builder {
        let mut b = Builder {
            public_weights: true,
            checked_bound: self.policy().checked_bound(),
            ..Builder::default()
        };
        for (key, source) in self
            .sources
            .iter()
            .filter(|(_, source)| source.public_q18.is_none())
        {
            b.push(
                Code::PublicInput {
                    key: key.clone(),
                    digest: source.digest,
                    row_l1: None,
                    row_squared_norm: None,
                    row_l1_squared_sum: None,
                },
                source.shape.iter().product(),
                Interval::new(source.lower, source.upper).unwrap(),
            )
            .unwrap();
        }
        b
    }

    fn declare<'a>(
        &'a self,
        b: &mut Builder,
        registry: &'a SourceRegistry<'a>,
        prior: &RequestWork,
        owners: &RequestOwners<'_>,
    ) -> OriginalImportedView<'a> {
        b.declare_original_input(
            registry,
            &self.plan,
            &self.plan.prefill,
            "state.local",
            Interval::new(i64::MIN, i64::MAX).unwrap(),
            prior,
            owners,
            MAX_PROGRAM_BYTES,
        )
        .unwrap()
    }

    fn original_input(&self, b: &mut Builder) -> View {
        let owner = b
            .push(
                Code::Input("state.local".into()),
                self.rows * self.width,
                Interval::new(i64::MIN, i64::MAX).unwrap(),
            )
            .unwrap();
        b.view(owner, vec![1, self.rows, self.width])
    }
}

fn owners(values: &Vec<Option<Secret>>) -> RequestOwners<'_> {
    crate::replicated_decoder::program::original_import::tests::owners(values)
}

// Literal original composition, deliberately not the compact/shared RMS sink.
fn original_row_call(
    b: &mut Builder,
    fixture: &Fixture,
    op: &pllm_models::ModelOperation,
    input: &View,
) -> View {
    let width = fixture.width;
    let safe = b.checked_rows(&input.words, width).unwrap();
    let gamma = &fixture.sources[op.attributes["weight"].as_str().unwrap()];
    let mut words = Words::new();
    for row in safe.chunks_exact(width) {
        let owner = b.rms_norm_row(&row, width, gamma).unwrap();
        words.extend((0..width).map(|lane| (owner, lane)));
    }
    View {
        words,
        shape: input.shape.clone(),
    }
}

fn original_hash(nodes: &[Node]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for node in nodes {
        hash_node_header(&mut hash, node.lanes, node.bounds);
        match &node.code {
            Code::Gather(words) => hash_gather(&mut hash, words.iter()),
            Code::Tensor { input, program } => hash_tensor(&mut hash, *input, program),
            Code::CheckedRange { input, program } => {
                hash.update([9]);
                hash.update((*input as u64).to_le_bytes());
                hash.update(program.digest());
            }
            Code::Product {
                left,
                right,
                shape,
                rescale,
                norm,
            } => hash_product(&mut hash, *left, *right, *shape, *rescale, norm.as_deref()),
            _ => panic!("unexpected original RMS record"),
        }
    }
    hash.finalize().into()
}

fn attempts() -> (usize, usize, usize) {
    (
        FACTORIES.with(|n| n.get()),
        STORAGE.with(|n| n.get()),
        RMS_NATIVE_ATTEMPTS.with(|n| n.get()),
    )
}

#[test]
fn original_multitile_tail_guard_all_rows_and_crosscall_sticky_match_ids_hash_work() {
    for (rows, width) in [(1, 2), (3, 2), (1, 130), (3, 130)] {
        let fixture = Fixture::new(rows, width);
        let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
        let values = Vec::new();
        let outside = owners(&values);
        let prior = RequestWork::default();
        let mut imported = fixture.imports();
        let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
        let mut compact = CompactGraph::with_bound_inputs(
            &imported,
            fixture.validated(),
            &registry,
            &fixture.plan,
            &fixture.plan.prefill,
            0,
            &bindings,
            &prior,
            &outside,
            MAX_PROGRAM_BYTES,
        )
        .unwrap();
        let mut reference = fixture.imports();
        let original = fixture.original_input(&mut reference);
        let first = reference.nodes.len();
        let mut frontier = BTreeMap::from([("state.local".into(), original)]);
        let mut previous = None;
        for op in &fixture.plan.prefill.operations[..3] {
            let input = frontier[&op.inputs[0]].clone();
            let expected = original_row_call(&mut reference, &fixture, op, &input);
            let actual = compact.lower_next().unwrap();
            assert!(actual.words().eq(expected.words.iter()));
            assert_eq!(compact.next, reference.nodes.len());
            assert_eq!(compact.validity.current(), reference.validity);
            assert_eq!(
                compact.work_budget(),
                schedule_work(&reference.nodes[first..]).unwrap()
            );
            let mut hash = Sha256::new();
            compact.hash_expanded_nodes(&mut hash).unwrap();
            assert_eq!(
                <[u8; 32]>::from(hash.finalize()),
                original_hash(&reference.nodes[first..])
            );
            let PublishedKind::RmsNorm {
                checked: Some(checked),
                program,
                ..
            } = &compact.ops.last().unwrap().kind
            else {
                panic!("local custody")
            };
            assert_eq!(checked.incoming, previous);
            assert_eq!(checked.outgoing, reference.validity);
            let mut last_guard = None;
            checked
                .visit(&mut |event| {
                    last_guard = Some(event.owner);
                    Ok(())
                })
                .unwrap();
            if let Some(last) = last_guard {
                assert!(last < checked.rows_first());
            }
            for row in 0..rows {
                let owner = checked.rows_first() + 2 * row + 1;
                let Code::Tensor {
                    program: original, ..
                } = &reference.nodes[owner].code
                else {
                    panic!("original RMS")
                };
                assert_eq!(program.digest(), original.digest());
                let proof = checked
                    .row(
                        &imported,
                        &compact.ops.last().unwrap().input,
                        row * width,
                        width,
                    )
                    .unwrap();
                assert_eq!(
                    proof.word(width - 1).unwrap(),
                    checked.word((row + 1) * width - 1).unwrap()
                );
            }
            previous = checked.outgoing;
            frontier.insert(op.id.clone(), expected);
        }
    }
}

#[test]
fn local_guard_full_tail_arcs_reused_without_reset_and_frozen_owner_lives() {
    let fixture = Fixture::new(3, 130);
    let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
    let values = Vec::new();
    let outside = owners(&values);
    let prior = RequestWork::default();
    let mut imported = fixture.imports();
    let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
    let mut compact = CompactGraph::with_bound_inputs(
        &imported,
        fixture.validated(),
        &registry,
        &fixture.plan,
        &fixture.plan.prefill,
        0,
        &bindings,
        &prior,
        &outside,
        MAX_PROGRAM_BYTES,
    )
    .unwrap();
    compact.lower_next().unwrap();
    let before = FACTORIES.with(|n| n.get());
    let first_sticky = compact.validity.current();
    let output = compact.lower_next().unwrap();
    assert_eq!(FACTORIES.with(|n| n.get()), before);
    let (
        PublishedKind::RmsNorm {
            checked: Some(first),
            ..
        },
        PublishedKind::RmsNorm {
            checked: Some(second),
            ..
        },
    ) = (&compact.ops[0].kind, &compact.ops[1].kind)
    else {
        panic!("local transitions")
    };
    assert_eq!(first.runs.len(), 2); // 128 * 3 + six-lane tail, not 390 entries
    assert_eq!(first.runs.capacity(), 4); // allocated tile extent != coalesced count
    assert_eq!(first.metadata_bytes().unwrap(), 4 * std::mem::size_of::<Option<GuardRun>>()
        + std::mem::size_of::<RunStorage>() + 2 * std::mem::size_of::<usize>());
    assert_eq!(first.runs[0].groups, 3);
    assert_eq!(first.runs[1].shape, GuardShape::Single(6));
    assert_eq!(second.incoming, first_sticky);
    assert_ne!(second.outgoing, first_sticky);
    let mut reset = RequestValidity::original(&imported, compact.origin.clone());
    assert!(matches!(reset.commit(second), Err(Error::Binding)));
    let mut other_request = RequestValidity::original(&imported, Arc::new(()));
    assert!(matches!(other_request.commit(first), Err(Error::Binding)));
    for (a, b) in first.runs.iter().zip(&second.runs) {
        assert!(Arc::ptr_eq(&a.checked, &b.checked));
        assert!(Arc::ptr_eq(&a.all_valid, &b.all_valid));
    }
    let weak: Vec<_> = compact
        .owned_native_programs()
        .map(Arc::downgrade)
        .collect();
    let sticky = compact.validity.current();
    let exports = vec![output];
    let quote = compact.freeze_quote(&exports).unwrap();
    let frozen = compact.freeze(exports, quote.peak_bytes).unwrap();
    assert_eq!(frozen.local_validity_owner(), sticky);
    assert!(weak.iter().all(|program| program.upgrade().is_some()));
    let recipe_quote = frozen.schedule_recipe_quote().unwrap();
    let schedule = frozen.borrow_schedule(recipe_quote.peak_bytes).unwrap();
    let n = schedule.node(sticky.unwrap()).unwrap();
    assert!(matches!(
        n.recipe,
        shared::BorrowedRecipe::Product { rescale: false, .. }
    ));
    drop(schedule);
    drop(frozen);
    assert!(weak.iter().all(|program| program.upgrade().is_none()));
}

#[test]
fn exact_cap_and_one_short_reject_before_guard_storage_or_any_native_factory() {
    let fixture = Fixture::new(3, 130);
    let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
    let values = Vec::new();
    let outside = owners(&values);
    let prior = RequestWork::default();
    let mut imported = fixture.imports();
    let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
    let make = || {
        CompactGraph::with_bound_inputs(
            &imported,
            fixture.validated(),
            &registry,
            &fixture.plan,
            &fixture.plan.prefill,
            0,
            &bindings,
            &prior,
            &outside,
            MAX_PROGRAM_BYTES,
        )
        .unwrap()
    };
    let mut measured = make();
    measured.lower_next().unwrap();
    let exact = measured.construction_peak_bytes();
    let mut accepted = make();
    accepted.limit = exact;
    accepted.lower_next().unwrap();
    assert_eq!(accepted.construction_peak_bytes(), exact);
    let mut short = make();
    short.limit = exact - 1;
    let before = attempts();
    let next = short.next;
    assert!(matches!(short.lower_next(), Err(Error::Bounds)));
    assert_eq!(attempts(), before);
    assert_eq!(short.next, next);
    assert!(short.ops.is_empty());
    assert!(short.validity.current().is_none());
    assert!(short.failed);
    assert_eq!(short.contraction_control_bytes.get(), 0);
    assert!(matches!(short.lower_next(), Err(Error::Retired)));
}

#[test]
fn aggregate_work_overflow_rejects_before_guard_storage_and_factories() {
    let fixture = Fixture::new(1, 130);
    let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
    let values = Vec::new();
    let outside = owners(&values);
    let prior = RequestWork::default();
    let mut imported = fixture.imports();
    let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
    let mut compact = CompactGraph::with_bound_inputs(
        &imported,
        fixture.validated(),
        &registry,
        &fixture.plan,
        &fixture.plan.prefill,
        0,
        &bindings,
        &prior,
        &outside,
        MAX_PROGRAM_BYTES,
    )
    .unwrap();
    // Existing ledger is intentionally saturated with repeated ACTUAL native
    // recipe work. This fixture does not turn work numbers into source authority.
    let mut workspace = tensor::RmsWorkWorkspace::empty();
    let work = tensor::Program::checked_range_work(
        128,
        Interval::new(i64::MIN, i64::MAX).unwrap(),
        Interval::new(-ONE, ONE).unwrap(),
        0,
        &mut workspace,
    )
    .unwrap();
    let mut low = 0u64;
    let mut high = u64::MAX / work.operations().max(1);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if work
            .checked_mul(mid)
            .is_ok_and(|work| work.limits().is_ok())
        {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    compact.work = work.checked_mul(low).unwrap();
    compact.work.limits().unwrap();
    let before = attempts();
    let original = compact.work;
    assert!(matches!(compact.lower_next(), Err(Error::Bounds)));
    assert_eq!(attempts(), before);
    assert_eq!(compact.work, original);
    assert!(compact.validity.current().is_none());
    assert!(compact.ops.is_empty());
}

#[test]
fn foreign_identical_source_owner_and_prefix_cannot_mint_local_safe_rows() {
    let fixture = Fixture::new(1, 130);
    let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
    let values = Vec::new();
    let outside = owners(&values);
    let prior = RequestWork::default();
    let mut imported = fixture.imports();
    let mut foreign = fixture.imports();
    let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
    let other = vec![fixture.declare(&mut foreign, &registry, &prior, &outside)];
    let mut compact = CompactGraph::with_bound_inputs(
        &imported,
        fixture.validated(),
        &registry,
        &fixture.plan,
        &fixture.plan.prefill,
        0,
        &bindings,
        &prior,
        &outside,
        MAX_PROGRAM_BYTES,
    )
    .unwrap();
    compact.lower_next().unwrap();
    let PublishedKind::RmsNorm {
        checked: Some(rows),
        ..
    } = &compact.ops[0].kind
    else {
        panic!("safe rows")
    };
    let input = &compact.ops[0].input;
    assert!(matches!(
        rows.row(&foreign, input, 0, 130),
        Err(Error::Binding)
    ));
    let mut reordered = input.clone();
    reordered.start = 1;
    assert!(matches!(
        rows.row(&imported, &reordered, 0, 130),
        Err(Error::Binding)
    ));
    assert!(matches!(
        rows.row(&imported, input, 0, 65),
        Err(Error::Binding)
    ));
    let before = attempts();
    assert!(matches!(
        CompactGraph::with_bound_inputs(
            &imported,
            fixture.validated(),
            &registry,
            &fixture.plan,
            &fixture.plan.prefill,
            0,
            &other,
            &prior,
            &outside,
            MAX_PROGRAM_BYTES
        ),
        Err(Error::Binding)
    ));
    // Source-only prefix skipped, even with identical original input bytes/IDs.
    let prefix = CompactGraph::with_bound_inputs(
        &imported,
        fixture.validated(),
        &registry,
        &fixture.plan,
        &fixture.plan.prefill,
        1,
        &bindings,
        &prior,
        &outside,
        MAX_PROGRAM_BYTES,
    );
    match prefix {
        Err(Error::Binding) => (),
        Ok(mut prefix) => assert!(matches!(prefix.lower_next(), Err(Error::Binding))),
        Err(_) => panic!("wrong cross-prefix rejection"),
    }
    assert_eq!(attempts(), before);
}

#[test]
fn shared_driver_gamma_error_wins_before_guard_and_no_sticky_reset() {
    let mut fixture = Fixture::new(1, 130);
    fixture.plan.prefill.operations[0].attributes["weight_offset"] = serde_json::json!(1);
    let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
    let values = Vec::new();
    let outside = owners(&values);
    let prior = RequestWork::default();
    let mut imported = fixture.imports();
    let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
    let mut compact = CompactGraph::with_bound_inputs(
        &imported,
        fixture.validated(),
        &registry,
        &fixture.plan,
        &fixture.plan.prefill,
        0,
        &bindings,
        &prior,
        &outside,
        MAX_PROGRAM_BYTES,
    )
    .unwrap();
    let before = attempts();
    assert!(matches!(compact.lower_next(), Err(Error::Binding)));
    assert_eq!(attempts(), before);
    assert!(compact.validity.current().is_none());
}

#[test]
fn frozen_schedule_canonical_liveness_and_work_match_independent_original_builder() {
    let fixture = Fixture::new(3, 130);
    let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
    let values = Vec::new();
    let outside = owners(&values);
    let prior = RequestWork::default();
    let mut imported = fixture.imports();
    let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
    let mut compact = CompactGraph::with_bound_inputs(
        &imported,
        fixture.validated(),
        &registry,
        &fixture.plan,
        &fixture.plan.prefill,
        0,
        &bindings,
        &prior,
        &outside,
        MAX_PROGRAM_BYTES,
    )
    .unwrap();
    let mut original = fixture.imports();
    let input = fixture.original_input(&mut original);
    let mut frontier = BTreeMap::from([("state.local".into(), input)]);
    let mut output = None;
    for op in &fixture.plan.prefill.operations[..3] {
        let input = frontier[&op.inputs[0]].clone();
        let expected = original_row_call(&mut original, &fixture, op, &input);
        output = Some(compact.lower_next().unwrap());
        frontier.insert(op.id.clone(), expected);
    }
    let output = output.unwrap();
    let mut selected: Vec<_> = output.words().collect();
    selected.push((original.validity.unwrap(), 0));
    let exports = vec![output];
    let quote = compact.freeze_quote(&exports).unwrap();
    let frozen = compact.freeze(exports, quote.peak_bytes).unwrap();
    let quote = frozen.schedule_recipe_quote().unwrap();
    let schedule = frozen.borrow_schedule(quote.peak_bytes).unwrap();
    let baseline = schedule.resources().finalization_baseline_bytes().unwrap();
    let actual = shared::quote(&schedule, &selected, baseline).unwrap();
    let expected = shared::quote(original.nodes.as_slice(), &selected, 0).unwrap();
    let actual = shared::finalize(
        &schedule,
        &selected,
        &Sha256::new(),
        baseline,
        actual.peak_bytes,
    )
    .unwrap();
    let expected = shared::finalize(
        original.nodes.as_slice(),
        &selected,
        &Sha256::new(),
        0,
        expected.peak_bytes,
    )
    .unwrap();
    assert_eq!(actual.digest, expected.digest);
    assert_eq!(actual.retire, expected.retire);
    assert_eq!(actual.work, expected.work);
    assert_eq!(actual.work, frozen.work_budget());
}

#[test]
fn native_rejected_lanes_are_zero_safe_and_later_success_cannot_clear_sticky() {
    runtime_guard_fixture(1, 130, false);
}

#[test]
fn grouped_geometry_is_site_flat_and_splits_at_bound_changes_or_partial_tail() {
    let layout = GuardLayout::Grouped;
    let wide = Interval::new(i64::MIN, i64::MAX).unwrap();
    let narrow = Interval::new(-ONE, ONE).unwrap();
    let groups = layout.groups(896 * 5, |_, _| Ok(wide))
        .collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(groups.len(), 9);
    for (index, group) in groups.iter().enumerate() {
        assert_eq!(group.start, index * 512);
        assert_eq!(group.shape, GuardShape::Rows(if index == 8 { 3 } else { 4 }));
    }
    assert!(groups[1].start < 896 && groups[1].start + groups[1].shape.lanes() > 896);
    let groups = layout.groups(896 + 3, |start, _| Ok(if start < 256 { wide } else { narrow }))
        .collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(groups, [
        GuardGroup { start: 0, shape: GuardShape::Rows(2), incoming: wide },
        GuardGroup { start: 256, shape: GuardShape::Rows(4), incoming: narrow },
        GuardGroup { start: 768, shape: GuardShape::Rows(1), incoming: narrow },
        GuardGroup { start: 896, shape: GuardShape::Single(3), incoming: narrow },
    ]);
}

fn with_grouped_guards(test: impl FnOnce()) {
    struct Restore(GuardLayout);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_GUARD_LAYOUT.with(|mode| mode.set(self.0));
        }
    }
    let _restore = Restore(TEST_GUARD_LAYOUT.with(|mode| mode.replace(GuardLayout::Grouped)));
    test();
}

#[test]
fn logical_guard_cursor_resumes_grouped_cross_row_tail_and_preserves_expanded_arcs() {
    with_grouped_guards(|| {
        let fixture = Fixture::new(3, 350);
        let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
        let values = Vec::new();
        let outside = owners(&values);
        let prior = RequestWork::default();
        let mut imported = fixture.imports();
        let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
        let mut compact = CompactGraph::with_bound_inputs(
            &imported, fixture.validated(), &registry, &fixture.plan,
            &fixture.plan.prefill, 0, &bindings, &prior, &outside, MAX_PROGRAM_BYTES,
        ).unwrap();
        compact.lower_next().unwrap();
        compact.lower_next().unwrap();
        for (call, op) in compact.ops.iter().enumerate() {
            let PublishedKind::RmsNorm { checked: Some(rows), .. } = &op.kind else {
                panic!("guarded local RMS transition")
            };
            assert_eq!(rows.runs.len(), 2);
            assert_eq!(rows.runs[0].groups, 2);
            assert_eq!(rows.runs[1].shape, GuardShape::Single(26));
            assert_eq!(rows.incoming.is_some(), call != 0);
            let before = attempts();
            let checked_refs = Arc::strong_count(&rows.runs[0].checked);
            let valid_refs = Arc::strong_count(&rows.runs[0].all_valid);
            let mut cursor = rows.runs.cursor(rows.incoming.is_some());
            let first = cursor.next().unwrap();
            assert_eq!((first.group, first.start, first.len), (0, 0, 512));
            assert!(first.start < fixture.width && first.start + first.len > fixture.width);
            assert_eq!(first.sticky_product, call != 0);
            // Pause after one item, resume inside the same coalesced run, then
            // resume across the run boundary into the shorter partial tail.
            assert_eq!(cursor.by_ref().take(0).count(), 0);
            let second = cursor.next().unwrap();
            assert_eq!((second.group, second.start, second.len), (1, 512, 512));
            assert!(second.sticky_product);
            assert!(Arc::ptr_eq(first.checked, second.checked));
            assert!(Arc::ptr_eq(first.all_valid, second.all_valid));
            let tail = cursor.next().unwrap();
            assert_eq!((tail.group, tail.start, tail.len), (2, 1024, 26));
            assert!(tail.sticky_product);
            assert!(cursor.next().is_none());
            assert!(cursor.next().is_none());
            assert_eq!(Arc::strong_count(&rows.runs[0].checked), checked_refs);
            assert_eq!(Arc::strong_count(&rows.runs[0].all_valid), valid_refs);

            let mut expanded = Vec::new();
            rows.visit(&mut |event| { expanded.push(event); Ok(()) }).unwrap();
            let mut events = expanded.into_iter();
            let mut owner = rows.first;
            let mut previous = rows.incoming;
            // Expanded visitor remains the existing owner-ID oracle; logical
            // items borrow exactly those Arcs, never clones or new templates.
            for guard in [first, second, tail] {
                let bits = Interval::new(0, 1).unwrap();
                let owner_bounds = Interval::new(
                    rows.accepted.lower(), rows.accepted.upper().max(1),
                ).unwrap();
                for (offset, lanes, bounds) in [
                    (0, guard.len, guard.incoming),
                    (1, 2 * guard.len, owner_bounds),
                    (2, guard.len, rows.accepted),
                    (3, guard.len, bits),
                    (4, 1, bits),
                ] {
                    let event = events.next().unwrap();
                    assert_eq!((event.owner, event.lanes, event.bounds),
                        (owner + offset, lanes, bounds));
                    match (offset, event.code) {
                        (0, GuardCode::Gather(GuardGather::Original { start })) =>
                            assert_eq!(start, guard.start),
                        (1, GuardCode::Checked { input, program }) => {
                            assert_eq!(input, owner);
                            assert!(Arc::ptr_eq(program, guard.checked));
                        }
                        (2 | 3, GuardCode::Gather(GuardGather::Native { owner: input, start })) => {
                            assert_eq!(input, owner + 1);
                            assert_eq!(start, if offset == 2 { 0 } else { guard.len });
                        }
                        (4, GuardCode::AllValid { input, program }) => {
                            assert_eq!(input, owner + 3);
                            assert!(Arc::ptr_eq(program, guard.all_valid));
                        }
                        _ => panic!("expanded guard order"),
                    }
                }
                assert_eq!(guard.sticky_product, previous.is_some());
                previous = Some(if let Some(left) = previous {
                    let event = events.next().unwrap();
                    assert_eq!((event.owner, event.lanes, event.bounds), (owner + 5, 1, bits));
                    assert!(matches!(event.code, GuardCode::Product { left: old, right }
                        if old == left && right == owner + 4));
                    owner += 6;
                    owner - 1
                } else {
                    owner += 5;
                    owner - 1
                });
            }
            assert!(events.next().is_none());
            assert_eq!(previous, rows.outgoing);
            assert_eq!(owner, rows.rows_first());
            assert_eq!(attempts(), before);
        }
    });
}

#[test]
fn guard_position_reborrows_without_pending_advance_and_matches_independent_expansion() {
    with_grouped_guards(|| {
        for (count, width, lengths) in [
            (2, 448, vec![512, 384]),
            (3, 350, vec![512, 512, 26]),
        ] {
            let fixture = Fixture::new(count, width);
            let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
            let values = Vec::new();
            let outside = owners(&values);
            let prior = RequestWork::default();
            let mut imported = fixture.imports();
            let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
            let mut compact = CompactGraph::with_bound_inputs(
                &imported, fixture.validated(), &registry, &fixture.plan,
                &fixture.plan.prefill, 0, &bindings, &prior, &outside, MAX_PROGRAM_BYTES,
            ).unwrap();
            compact.lower_next().unwrap();
            compact.lower_next().unwrap();
            for (call, op) in compact.ops.iter().enumerate() {
                let PublishedKind::RmsNorm { checked: Some(rows), .. } = &op.kind else {
                    panic!("guarded local RMS transition")
                };
                let before = attempts();
                let refs: Vec<_> = rows.runs.iter().map(|run|
                    (Arc::strong_count(&run.checked), Arc::strong_count(&run.all_valid))
                ).collect();
                let mut position = rows.runs.position();
                let mut cursor = rows.runs.cursor(rows.incoming.is_some());
                let mut ordinal = 0;
                let mut covered = 0;
                let mut expanded = Vec::new();
                rows.visit(&mut |event| { expanded.push(event); Ok(()) }).unwrap();
                let mut events = expanded.into_iter();
                let mut owner = rows.first;
                let mut previous = rows.incoming;
                // Independent pre-factor traversal: stored run and repetition,
                // not the cursor or the new advance implementation.
                for run in rows.runs.iter() {
                    for repetition in 0..run.groups {
                        let saved = position;
                        // Simulated pending dispatches: drop each borrowed item
                        // before re-entry; no continuation stores a self-borrow.
                        for _ in 0..3 {
                            let guard = rows.runs.current(&position, rows.incoming.is_some())
                                .unwrap().unwrap();
                            assert_eq!((guard.group, guard.start(), guard.len(), guard.incoming()),
                                (run.first_group + repetition,
                                 run.start + repetition * run.shape.lanes(),
                                 lengths[ordinal], run.incoming));
                            assert_eq!(guard.start(), covered);
                            assert_eq!(guard.sticky_product(), call != 0 || ordinal != 0);
                            assert!(Arc::ptr_eq(guard.checked(), &run.checked));
                            assert!(Arc::ptr_eq(guard.all_valid(), &run.all_valid));
                        }
                        assert_eq!(position, saved);
                        {
                            let guard = rows.runs.current(&position, rows.incoming.is_some())
                                .unwrap().unwrap();
                            let old = cursor.next().unwrap();
                            assert_eq!((guard.group, guard.start(), guard.len(), guard.incoming(),
                                guard.sticky_product()),
                                (old.group, old.start, old.len, old.incoming, old.sticky_product));
                            assert!(Arc::ptr_eq(guard.checked(), old.checked));
                            assert!(Arc::ptr_eq(guard.all_valid(), old.all_valid));
                            // Expanded event order, owner cardinality, factory
                            // identity and sticky links checked independently.
                            for offset in 0..5 {
                                let event = events.next().unwrap();
                                assert_eq!(event.owner, owner + offset);
                                match (offset, event.code) {
                                    (0, GuardCode::Gather(GuardGather::Original { start })) => {
                                        assert_eq!((start, event.lanes, event.bounds),
                                            (covered, lengths[ordinal], run.incoming));
                                    }
                                    (1, GuardCode::Checked { input, program }) => {
                                        assert_eq!(input, owner);
                                        assert!(Arc::ptr_eq(program, &run.checked));
                                    }
                                    (2 | 3, GuardCode::Gather(GuardGather::Native { owner: input, start })) => {
                                        assert_eq!(input, owner + 1);
                                        assert_eq!(start, if offset == 2 { 0 } else { lengths[ordinal] });
                                    }
                                    (4, GuardCode::AllValid { input, program }) => {
                                        assert_eq!(input, owner + 3);
                                        assert!(Arc::ptr_eq(program, &run.all_valid));
                                    }
                                    _ => panic!("expanded guard order"),
                                }
                            }
                            previous = Some(if let Some(left) = previous {
                                let event = events.next().unwrap();
                                assert_eq!(event.owner, owner + 5);
                                assert!(matches!(event.code, GuardCode::Product { left: old, right }
                                    if old == left && right == owner + 4));
                                owner += 6;
                                owner - 1
                            } else {
                                owner += 5;
                                owner - 1
                            });
                        }
                        rows.runs.advance(&mut position).unwrap();
                        ordinal += 1;
                        covered += lengths[ordinal - 1];
                    }
                }
                assert_eq!(ordinal, lengths.len());
                assert_eq!(covered, count * width);
                assert_eq!(previous, rows.outgoing);
                assert_eq!(owner, rows.rows_first());
                assert!(events.next().is_none());
                assert!(cursor.next().is_none());
                let finished = position;
                for _ in 0..2 {
                    assert!(rows.runs.current(&position, false).unwrap().is_none());
                    rows.runs.advance(&mut position).unwrap();
                    assert_eq!(position, finished);
                }
                for mut invalid in [
                    GuardPosition { run: 0, repetition: rows.runs[0].groups },
                    GuardPosition { run: rows.runs.len(), repetition: 1 },
                    GuardPosition { run: rows.runs.len() + 1, repetition: 0 },
                ] {
                    let saved = invalid;
                    assert!(matches!(rows.runs.current(&invalid, false), Err(Error::Binding)));
                    assert!(matches!(rows.runs.advance(&mut invalid), Err(Error::Binding)));
                    assert_eq!(invalid, saved);
                }
                assert_eq!(rows.runs.iter().map(|run|
                    (Arc::strong_count(&run.checked), Arc::strong_count(&run.all_valid))
                ).collect::<Vec<_>>(), refs);
                assert_eq!(attempts(), before);
            }
        }
    });
}

#[test]
fn logical_guard_cursor_keeps_visit_callback_failure_before_outgoing_validation() {
    let fixture = Fixture::new(1, 2);
    let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
    let values = Vec::new();
    let outside = owners(&values);
    let prior = RequestWork::default();
    let mut imported = fixture.imports();
    let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
    let mut compact = CompactGraph::with_bound_inputs(
        &imported, fixture.validated(), &registry, &fixture.plan,
        &fixture.plan.prefill, 0, &bindings, &prior, &outside, MAX_PROGRAM_BYTES,
    ).unwrap();
    compact.lower_next().unwrap();
    let PublishedKind::RmsNorm { checked: Some(checked), .. } = &compact.ops[0].kind else {
        panic!("guarded local RMS transition")
    };
    let mut rows = checked.data.clone();
    rows.outgoing = None;
    for stop in 0..rows.nodes() {
        let mut seen = 0;
        let result = rows.visit(&mut |_| {
            let reject = seen == stop;
            seen += 1;
            if reject { Err(Error::Shape) } else { Ok(()) }
        });
        assert!(matches!(result, Err(Error::Shape)));
        assert_eq!(seen, stop + 1);
    }
    assert!(matches!(rows.visit(&mut |_| Ok(())), Err(Error::Binding)));
}

#[test]
fn grouped_early_work_quote_accepts_exact_and_rejects_one_short() {
    use tensor::Construction::*;

    let fixture = Fixture::new(2, 448);
    let mut imported = fixture.imports();
    fixture.original_input(&mut imported);
    let width = fixture.width;
    let gamma_len = width;
    let rms_frames = [
        RmsNormCertified { rows: 1, width, gamma_len },
        RmsNormWithInputNorm { rows: 1, width, gamma_len },
    ].into_iter().map(|c| native_construction_quote(c).unwrap().new_peak_bytes).max().unwrap();
    let mut guard_frames = 0;
    for rows in 1..=4 {
        for construction in [CheckedRangeRows { rows, width: 128 }, AllValid { lanes: rows * 128 }] {
            guard_frames = guard_frames.max(native_construction_quote(construction).unwrap().new_peak_bytes);
        }
    }
    // RMS can dominate the overall quote. Check the grouped component
    // independently so its regression cannot hide behind that maximum.
    let lanes = fixture.rows * width;
    assert_eq!(guard_work_frames(GuardLayout::Grouped, lanes).unwrap(), guard_frames);
    let legacy_frames = [CheckedRange { lanes: 128 }, AllValid { lanes: 128 }]
        .into_iter().map(|c| native_construction_quote(c).unwrap().new_peak_bytes)
        .max().unwrap();
    assert_eq!(guard_work_frames(GuardLayout::Legacy, lanes).unwrap(), legacy_frames);
    let baseline = 17;
    let exact = baseline
        + compact_norm::driver_slots_for::<OwnedExternalCharge>().unwrap()
        + GuardLayout::Grouped.work_control_bytes().unwrap()
        + tensor::RmsWorkWorkspace::workspace_bytes()
        + rms_frames.max(guard_frames);
    with_grouped_guards(|| {
        let quote = |cap| pending_input_work_for::<OwnedExternalCharge>(
            &imported, &fixture.plan.prefill, 0, &fixture.sources, baseline, cap,
        );
        assert!(matches!(quote(exact - 1), Err(Error::Bounds)));
        let (work, peak) = quote(exact).unwrap();
        assert_eq!(peak, exact);
        assert!(work.operations() > 0);
    });
}

#[test]
fn grouped_guard_uses_original_rms_rows_and_exact_safe_lanes_sticky_and_work() {
    with_grouped_guards(|| runtime_guard_fixture(2, 448, true));
}

#[test]
fn grouped_guard_compound_sites_match_expanded_tape_and_immediate_rms_components() {
    std::thread::Builder::new().stack_size(16 << 20).spawn(|| {
        with_grouped_guards(|| runtime_guard_fixture_inner(2, 448, true, true));
    }).unwrap().join().unwrap();
}

fn runtime_guard_fixture(rows: usize, width: usize, grouped: bool) {
    runtime_guard_fixture_inner(rows, width, grouped, false);
}

fn runtime_guard_fixture_inner(rows: usize, width: usize, grouped: bool, witness: bool) {
    use crate::replicated_decoder::tests::{execute, workers};
    let mut fixture = Fixture::new(rows, width);
    let later_key = "state.later";
    if grouped {
        let mut later = fixture.plan.prefill.state_inputs.iter()
            .find(|state| state.id == "state.local").unwrap().clone();
        later.id = later_key.into();
        fixture.plan.prefill.state_inputs.push(later);
        fixture.plan.prefill.operations[1].inputs[0] = later_key.into();
    }
    let lanes = rows * width;
    let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
    let values = Vec::new();
    let outside = owners(&values);
    let prior = RequestWork::default();
    let mut imported = fixture.imports();
    let mut bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
    if grouped {
        bindings.push(imported.declare_original_input(
            &registry, &fixture.plan, &fixture.plan.prefill, later_key,
            Interval::new(i64::MIN, i64::MAX).unwrap(), &prior, &outside, MAX_PROGRAM_BYTES,
        ).unwrap());
    }
    let mut compact = CompactGraph::with_bound_inputs(
        &imported,
        fixture.validated(),
        &registry,
        &fixture.plan,
        &fixture.plan.prefill,
        0,
        &bindings,
        &prior,
        &outside,
        MAX_PROGRAM_BYTES,
    )
    .unwrap();
    compact.lower_next().unwrap();
    let second = compact.lower_next().unwrap();
    let output = if grouped { second } else { compact.lower_next().unwrap() };
    let first = match &compact.ops[0].kind {
        PublishedKind::RmsNorm {
            checked: Some(rows),
            ..
        } => rows,
        _ => unreachable!(),
    };
    let safe: Vec<_> = (0..lanes).map(|i| first.word(i).unwrap()).collect();
    let first_rms = first.rows_first();
    let mut later_valid = Vec::new();
    if grouped {
        assert_eq!(first.runs.capacity(), 2);
        assert_eq!(first.runs[0].shape, GuardShape::Rows(4));
        assert_eq!(first.runs[1].shape, GuardShape::Rows(3));
        assert_eq!(first.nodes(), 11);
        assert_eq!(safe[447], (first.first + 2, 447));
        assert_eq!(safe[448], (first.first + 2, 448));
        assert_eq!(safe[511], (first.first + 2, 511));
        assert_eq!(safe[512], (first.first + 7, 0));
        let input = &compact.ops[0].input;
        assert!(first.row(&imported, input, 0, 512).is_err());
        assert!(first.row(&imported, input, 512, width).is_err());
        let row = first.row(&imported, input, width, width).unwrap();
        assert_eq!(row.word(0).unwrap(), safe[width]);
        assert_eq!(row.word(width - 1).unwrap(), safe[lanes - 1]);
        let mut products = Vec::new();
        first.visit(&mut |event| {
            if let GuardCode::Product { left, right } = event.code {
                products.push((event.owner, left, right));
            }
            Ok(())
        }).unwrap();
        assert_eq!(products, [(first.first + 10, first.first + 4, first.first + 9)]);
        let PublishedKind::RmsNorm { checked: Some(second), .. } = &compact.ops[1].kind else {
            panic!("second guarded RMS transition")
        };
        assert_eq!(second.incoming, first.outgoing);
        second.visit(&mut |event| {
            if matches!(&event.code, GuardCode::AllValid { .. }) {
                later_valid.push((event.owner, 0));
            }
            if event.owner == second.first + 5 {
                assert!(matches!(event.code, GuardCode::Product { left, right }
                    if Some(left) == first.outgoing && right == second.first + 4));
            }
            Ok(())
        }).unwrap();
        assert_eq!(later_valid.len(), 2);
        assert_eq!(compact.validity.current(), second.outgoing);
    }
    let modeled = compact.work_budget();
    let witness_sites = witness.then(|| compact.ops.iter().map(|op| {
        let PublishedKind::RmsNorm { checked: Some(rows), program, .. } = &op.kind else {
            panic!("witness requires the two original guarded sites")
        };
        (rows.data.clone(), program.clone())
    }).collect::<Vec<_>>());
    let mut selected = safe;
    selected.extend(output.words());
    selected.extend(later_valid);
    selected.push((compact.validity.current().unwrap(), 0));
    if let Some(sites) = &witness_sites {
        // Retain both sites' actual safe, sticky and RMS components for the
        // expanded oracle; these extra exports add no native invocations.
        for (rows, _) in sites {
            selected.extend((0..lanes).map(|lane| rows.word(lane).unwrap()));
            selected.push((rows.outgoing.unwrap(), 0));
            for row in 0..2 {
                selected.extend((0..width).map(|lane| (rows.rows_first() + 2 * row + 1, lane)));
            }
        }
    }
    let exports = vec![output];
    let quote = compact.freeze_quote(&exports).unwrap();
    let frozen = compact.freeze(exports, quote.peak_bytes).unwrap();
    let quote = frozen.schedule_recipe_quote().unwrap();
    let schedule = frozen.borrow_schedule(quote.peak_bytes).unwrap();
    if grouped {
        for row in 0..rows {
            let gather = schedule.node(first_rms + 2 * row).unwrap();
            assert_eq!(gather.lanes, width);
            let shared::BorrowedRecipe::Gather(words) = gather.recipe else {
                panic!("original RMS row gather")
            };
            for lane in 0..width {
                assert_eq!(words.lane_ref(lane).unwrap(), selected[row * width + lane]);
            }
            let native = schedule.node(first_rms + 2 * row + 1).unwrap();
            assert!(matches!(native.recipe, shared::BorrowedRecipe::Tensor { program, .. }
                if program.lanes() == width));
        }
    }
    // Test-only executable oracle. Clone captured Arc handles, never rebuild a
    // native factory or require ExpandedCompiled in the production constructor.
    let nodes: Vec<_> = (0..schedule.node_count())
        .map(|id| {
            let node = schedule.node(id).unwrap();
            let code = match node.recipe {
                shared::BorrowedRecipe::Input(key) => Code::Input(key.into()),
                shared::BorrowedRecipe::PublicInput { key, digest } => Code::PublicInput {
                    key: key.into(),
                    digest: *digest,
                    row_l1: None,
                    row_squared_norm: None,
                    row_l1_squared_sum: None,
                },
                shared::BorrowedRecipe::Gather(words) => Code::Gather(
                    (0..words.len())
                        .map(|i| words.lane_ref(i).unwrap())
                        .collect(),
                ),
                shared::BorrowedRecipe::CheckedRange { input, program } => Code::CheckedRange {
                    input,
                    program: program.clone(),
                },
                shared::BorrowedRecipe::Tensor { input, program } => Code::Tensor {
                    input,
                    program: program.clone(),
                },
                shared::BorrowedRecipe::Product {
                    left,
                    right,
                    shape,
                    rescale,
                    norm: None,
                } => Code::Product {
                    left,
                    right,
                    shape,
                    rescale,
                    norm: None,
                },
                _ => panic!("fixture recipe outside original local RMS vocabulary"),
            };
            Node {
                code,
                lanes: node.lanes,
                bounds: node.bounds,
            }
        })
        .collect();
    let quote = shared::quote(&schedule, &selected, 0).unwrap();
    let finalized =
        shared::finalize(&schedule, &selected, &Sha256::new(), 0, quote.peak_bytes).unwrap();
    // All five fields: ordinals and public/pair/private/AES work. Different
    // guard schedules need not have the same tape or RMS stochastic samples.
    let emitted = schedule_work(&nodes).unwrap();
    assert_eq!(modeled.operations(), emitted.operations());
    assert_eq!(modeled.cursors(), emitted.cursors());
    assert_eq!(finalized.work, emitted);
    let program = Arc::new(Program {
        nodes,
        retire: finalized.retire,
        // Public source declarations precede the genuine state input. Preserve
        // the full original import prefix, not a count of secret inputs alone.
        inputs: imported.nodes.len(),
        outputs: selected,
        digest: finalized.digest,
        source_binding: frozen.source_binding(),
        request_custody: None,
        payload_bytes: quote.peak_bytes,
        work: finalized.work,
    });
    if let Some(sites) = witness_sites {
        compound_witness::compare(program, &sites);
        return;
    }
    assert_eq!(
        program.inputs().collect::<Vec<_>>(),
        if grouped { vec![("state.local", lanes), (later_key, lanes)] } else { vec![("state.local", lanes)] }
    );
    for case in 0..=if grouped { 2 } else { 1 } {
        let mut input = vec![0; lanes];
        if grouped {
            // Exact inclusive signed range and distinctive lane values on
            // both sides of the RMS row and group boundaries.
            for (i, lane) in input.iter_mut().enumerate() {
                *lane = i as i64 - 448;
            }
            input[447] = -ONE;
            input[448] = ONE;
            if case == 1 { input[511] = i64::MIN; } // later group succeeds
            if case == 2 { input[512] = i64::MAX; }
        } else if case != 0 {
            input[0] = i64::MIN;
            input[lanes - 1] = i64::MAX;
        }
        let expected_safe: Vec<_> = input.iter()
            .map(|&word| if (-ONE..=ONE).contains(&word) { word as u64 } else { 0 })
            .collect();
        let mut clear: BTreeMap<_, _> = fixture
            .sources
            .iter()
            .filter(|(_, source)| source.public_q18.is_none())
            .map(|(key, source)| (key.clone(), vec![0; source.shape.iter().product()]))
            .collect();
        clear.insert("state.local".into(), input);
        if grouped {
            clear.insert(later_key.into(), vec![ONE / 2; lanes]);
        }
        let result = execute(workers(program.clone(), &clear));
        assert_eq!(&result[..lanes], expected_safe.as_slice());
        if !grouped {
            assert!(result[lanes..2 * lanes].iter().all(|value| *value == 0));
        } else {
            assert_eq!(&result[2 * lanes..2 * lanes + 2], &[1, 1]);
        }
        assert_eq!(*result.last().unwrap(), u64::from(case == 0));
    }
}

#[test]
fn row_proof_rejects_head_width_change_and_restores_exact_inverse_alias() {
    let mut fixture = Fixture::new(3, 130);
    let mut heads = fixture.plan.prefill.operations[0].clone();
    heads.id = "local.heads".into();
    heads.operator = Op::Reshape;
    heads.inputs = vec![fixture.plan.prefill.operations[0].id.clone()];
    heads.output_shape = vec![1, 2, 3, 65];
    heads.attributes = serde_json::json!({"layout":"batch_heads_sequence_feature"});
    let mut inverse = heads.clone();
    inverse.id = "local.inverse".into();
    inverse.inputs = vec![heads.id.clone()];
    inverse.output_shape = vec![1, 3, 130];
    inverse.attributes = serde_json::json!({"layout":"batch_sequence_hidden"});
    fixture.plan.prefill.operations.insert(1, heads);
    fixture.plan.prefill.operations.insert(2, inverse);
    let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
    let values = Vec::new();
    let outside = owners(&values);
    let prior = RequestWork::default();
    let mut imported = fixture.imports();
    let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
    let mut compact = CompactGraph::with_bound_inputs(
        &imported,
        fixture.validated(),
        &registry,
        &fixture.plan,
        &fixture.plan.prefill,
        0,
        &bindings,
        &prior,
        &outside,
        MAX_PROGRAM_BYTES,
    )
    .unwrap();
    let original = compact.lower_next().unwrap();
    let energy = row_energy(&compact, &original, 0).unwrap().unwrap();
    let node_count = compact.next;
    let work = compact.work_budget();
    let sticky = compact.validity.current();
    let heads = compact.lower_next().unwrap();
    for row in 0..6 {
        assert!(row_energy(&compact, &heads, row).unwrap().is_none());
    }
    let inverse = compact.lower_next().unwrap();
    for row in 0..3 {
        assert_eq!(row_energy(&compact, &inverse, row).unwrap(), Some(energy));
    }
    assert!(inverse.words().eq(original.words()));
    assert_eq!(compact.next, node_count);
    assert_eq!(compact.work_budget(), work);
    assert_eq!(compact.validity.current(), sticky);
    assert!(
        compact
            .attention_energy(&inverse, 0, 130)
            .unwrap()
            .is_none()
    );
}

#[test]
fn known_input_norm_aggregate_work_rejects_before_compact_container_factory() {
    let fixture = Fixture::new(1, 130);
    let registry = SourceRegistry::from_validated(fixture.validated()).unwrap();
    let values = Vec::new();
    let mut outside = owners(&values);
    let prior = RequestWork::default();
    let mut imported = fixture.imports();
    let bindings = vec![fixture.declare(&mut imported, &registry, &prior, &outside)];
    let pending =
        pending_contraction_work(&imported, &fixture.plan.prefill, 0, &fixture.sources).unwrap();
    let mut workspace = tensor::RmsWorkWorkspace::empty();
    let unit = tensor::Program::checked_range_work(
        128,
        Interval::new(i64::MIN, i64::MAX).unwrap(),
        Interval::new(-ONE, ONE).unwrap(),
        0,
        &mut workspace,
    )
    .unwrap();
    let mut low = 0u64;
    let mut high = u64::MAX / unit.operations().max(1);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if unit
            .checked_mul(mid)
            .and_then(|work| work.checked_add(pending))
            .is_ok_and(|work| work.limits().is_ok())
        {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    outside.other_work = unit.checked_mul(low).unwrap();
    outside
        .other_work
        .checked_add(pending)
        .unwrap()
        .limits()
        .unwrap();
    let before = attempts();
    let containers = input_owner::CONTAINER_FACTORIES.with(|n| n.get());
    assert!(matches!(
        CompactGraph::with_bound_inputs(
            &imported,
            fixture.validated(),
            &registry,
            &fixture.plan,
            &fixture.plan.prefill,
            0,
            &bindings,
            &prior,
            &outside,
            MAX_PROGRAM_BYTES
        ),
        Err(Error::Bounds)
    ));
    assert_eq!(attempts(), before);
    assert_eq!(
        input_owner::CONTAINER_FACTORIES.with(|n| n.get()),
        containers
    );
}
