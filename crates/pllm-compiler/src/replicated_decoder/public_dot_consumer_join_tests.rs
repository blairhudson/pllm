use super::super::produced::RecipeRef;
use super::*;
use crate::replicated_decoder::{PublicSourceImport, SourceNorms, WeightMode};
use pllm_models::DecoderPlan;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

// Local generated fixture: ordinary descriptors, actual chunked FP32 import,
// original token declaration and genuine lookup/RMS producers. No checkpoint,
// fabricated identity, runtime buffer certificate or production query sponsor.
struct Fixture {
    plan: DecoderPlan,
    sources: BTreeMap<String, SourceTensor>,
    words: BTreeMap<String, Vec<i64>>,
    norms: SourceNorms,
}

impl Fixture {
    fn new() -> Self {
        let config = serde_json::to_vec(&serde_json::json!({
            "model_type":"llama", "hidden_size":10, "intermediate_size":2,
            "num_hidden_layers":1, "num_attention_heads":1, "num_key_value_heads":1,
            "head_dim":10, "vocab_size":3, "tie_word_embeddings":false,
            "hidden_act":"silu", "attention_bias":false, "max_position_embeddings":1024,
            "rope_theta":10000, "rms_norm_eps":0.000001, "attention_dropout":0.0,
            "use_sliding_window":false, "use_cache":true, "max_window_layers":1
        })).unwrap();
        let plan = lower_with_weights(&config, 3, 2, WeightMode::Public).unwrap();
        let shapes = Program::source_shapes_with_weights(&config, 3, 2, WeightMode::Public).unwrap();
        let mut sources = BTreeMap::new();
        let mut words = BTreeMap::new();
        for (key, shape) in shapes {
            let gamma = plan.prefill.operations.iter().any(|op| {
                op.operator == Op::RmsNorm
                    && op.attributes.get("weight").and_then(|v| v.as_str()) == Some(key.as_str())
            });
            let values = vec![if gamma { ONE / 2 } else { ONE / 4 }; shape.iter().product()];
            let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            sources.insert(key.clone(), SourceTensor {
                shape, lower: values[0], upper: values[0],
                public_q18: gamma.then(|| values.clone()),
                digest: Sha256::digest(bytes).into(),
                row_l1: None, row_squared_norm: None, row_l1_squared_sum: None,
            });
            words.insert(key, values);
        }
        let mut result = Self { plan, sources, words, norms: SourceNorms::new() };
        let key = result.key().to_owned();
        let n = result.words[&key].len();
        result.set_projection((0..n).map(|i| [8, -3, -2, 1, 4, -9][i % 6]).collect());
        result
    }

    fn lookup(&self) -> &ModelOperation {
        self.plan.prefill.operations.iter().find(|op| op.operator == Op::TokenLookup).unwrap()
    }
    fn norm(&self) -> &ModelOperation {
        self.plan.prefill.operations.iter().find(|op| {
            op.operator == Op::RmsNorm && op.inputs.first() == Some(&self.lookup().id)
        }).unwrap()
    }
    fn projection(&self) -> &ModelOperation {
        self.plan.prefill.operations.iter().find(|op| {
            op.operator == Op::Linear && op.inputs.first() == Some(&self.norm().id)
        }).unwrap()
    }
    fn key(&self) -> &str { self.projection().attributes["weight"].as_str().unwrap() }

    fn set_projection(&mut self, values: Vec<i64>) {
        let key = self.key().to_owned();
        let record = self.sources.get_mut(&key).unwrap();
        assert_eq!(values.len(), record.shape.iter().product::<usize>());
        // Independent integer claims over explicit raw Q18 values. The actual
        // importer must check these against bytes, including split physical rows.
        let l1: Vec<u128> = values.chunks_exact(record.shape[1]).map(|row| {
            row.iter().map(|&v| i128::from(v).unsigned_abs()).sum()
        }).collect();
        record.row_l1 = Some(u64::try_from(*l1.iter().max().unwrap()).unwrap());
        record.row_squared_norm = Some(values.chunks_exact(record.shape[1]).map(|row| {
            row.iter().map(|&v| i128::from(v).unsigned_abs().pow(2)).sum::<u128>()
        }).max().unwrap());
        record.row_l1_squared_sum = Some(l1.iter().map(|v| v * v).sum());
        record.lower = *values.iter().min().unwrap();
        record.upper = *values.iter().max().unwrap();
        let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        record.digest = Sha256::digest(bytes).into();
        self.words.insert(key, values);
    }

    fn registry(&self) -> SourceRegistry<'_> {
        let shapes = self.sources.iter().map(|(key, record)| (key.clone(), record.shape.clone())).collect();
        SourceRegistry::from_validated(validate_source_records(
            &self.plan.prefill, &shapes, &self.sources, WeightMode::Public,
            ExecutionPolicy::default(), &self.norms,
        ).unwrap()).unwrap()
    }

    fn feed(&self, import: &mut PublicSourceImport) -> Result<(), String> {
        for (key, values) in &self.words {
            // Three-word frames split width-ten rows. All words used here are
            // exactly representable as FP32 after division by 2^18.
            for (frame, chunk) in values.chunks(3).enumerate() {
                let bytes: Vec<_> = chunk.iter().flat_map(|&v| {
                    ((v as f32) / 262144.0).to_le_bytes()
                }).collect();
                import.append(key, frame * 3, &bytes)?;
            }
        }
        Ok(())
    }
    fn source(&self, registry: &SourceRegistry<'_>) -> Arc<PublicSource> {
        let mut import = PublicSourceImport::new_checked(registry, 0, MAX_PROGRAM_BYTES).unwrap();
        self.feed(&mut import).unwrap();
        Arc::new(import.finish().unwrap())
    }
    fn builder(&self) -> Builder {
        let mut builder = Builder {
            public_weights: true, lookup: policy::LookupPolicy::PerToken, ..Builder::default()
        };
        for (key, record) in &self.sources {
            if record.public_q18.is_none() {
                builder.push(Code::PublicInput {
                    key: key.clone(), digest: record.digest, row_l1: record.row_l1,
                    row_squared_norm: record.row_squared_norm,
                    row_l1_squared_sum: record.row_l1_squared_sum,
                }, record.shape.iter().product(), Interval::new(record.lower, record.upper).unwrap()).unwrap();
            }
        }
        builder
    }
    fn input<'s>(&'s self, registry: &'s SourceRegistry<'s>, builder: &mut Builder,
        outside: &compact_admission::RequestOwners<'_>) -> OriginalImportedView<'s> {
        builder.declare_original_input(
            registry, &self.plan, &self.plan.prefill, "input.tokens", Interval::new(0, 2).unwrap(),
            &compact_admission::RequestWork::default(), outside, MAX_PROGRAM_BYTES,
        ).unwrap()
    }
}

fn owners(values: &Vec<Option<Secret>>) -> compact_admission::RequestOwners<'_> {
    compact_admission::RequestOwners {
        borrowed_external_bytes: 0, owned_source_bytes: 0, other_owned_metadata_bytes: 0,
        other_stored_descriptors: 0, other_work: WorkBudget::default(), retained_values: values,
        external_frame_bytes: 0, caller_control_bytes: size_of::<Fixture>(), prior_request_peak_bytes: 0,
    }
}

// Expand only test setup; each producer uses its existing genuine constructor
// and ordinary preparation contract. This is not query sponsorship evidence.
macro_rules! chain {
    ($f:ident, $registry:ident, $source:ident, $builder:ident, $input:ident, $lookup:ident, $norm:ident) => {
        let $registry = $f.registry();
        let $source = $f.source(&$registry);
        let values = Vec::new();
        let outside = owners(&values);
        let prior = compact_admission::RequestWork::default();
        let mut $builder = $f.builder();
        let $input = $f.input(&$registry, &mut $builder, &outside);
        let $lookup = OriginalProducedView::lookup(
            &$builder, &$input, &$source, $f.lookup(), &prior, &outside, MAX_PROGRAM_BYTES,
        ).unwrap();
        let $norm = OriginalProducedView::rms_norm(
            &$builder, &$lookup, &$source, $f.norm(), &prior, &outside, MAX_PROGRAM_BYTES,
        ).unwrap();
    };
}

#[test]
fn populated_norm_metadata_retains_exact_chain_without_legacy_eligibility() {
    let fixture = Fixture::new();
    chain!(fixture, registry, source, builder, input, lookup, norm);
    let before = (builder.nodes.len(), builder.nodes.capacity(), builder.allocated);
    let operation = fixture.projection();
    assert!(matches!(ProjectionBinding::check(&builder, &norm, &source, operation), Err(Error::Binding)));
    let record = registry.source_records().get(fixture.key()).unwrap();
    assert!(record.row_squared_norm.unwrap() > 0);
    const MEASURED_REQUEST_CAP: i64 = 100;
    for requested in [0, MEASURED_REQUEST_CAP, i64::MAX] {
        let metadata = ProjectionDotMetadata::query(&builder, &norm, &source, operation, requested)
            .unwrap().unwrap();
        assert!(std::ptr::eq(metadata.builder, &builder));
        assert!(std::ptr::eq(metadata.operation, operation));
        let BindingRef::Produced(actual) = &metadata.input else { panic!("produced binding") };
        assert!(std::ptr::eq(*actual, &norm));
        assert!(metadata.input.root().same_declaration(&input));
        assert!(std::ptr::eq(metadata.input.root().registry(), &registry));
        assert!(std::ptr::eq(metadata.input.root().plan(), &fixture.plan));
        assert!(std::ptr::eq(metadata.input.root().graph(), &fixture.plan.prefill));
        assert!(std::ptr::eq(norm.operation(), fixture.norm()));
        assert!(Arc::ptr_eq(norm.source(), &source));
        assert!(Arc::ptr_eq(lookup.source(), &source));
        assert!(std::ptr::eq(metadata.cap.source, source.as_ref()));
        assert!(std::ptr::eq(metadata.cap.registry, &registry));
        assert!(std::ptr::eq(metadata.cap.record, record));
        assert_eq!((metadata.inner, metadata.columns), (record.shape[1], record.shape[0]));
        assert_eq!(metadata.shape.dimensions(), &[1, 3, record.shape[0]]);
        // Independent arithmetic; do not call scalar cap helper for expectation.
        let domain = 1_i128 << 62;
        let l1 = i128::from(record.row_l1.unwrap());
        let expected = i128::from(requested).min((domain - 1) / l1) as i64;
        let candidate_cap = metadata.cap.candidate_cap();
        assert_eq!(candidate_cap, expected);
        if requested == MEASURED_REQUEST_CAP {
            let RecipeRef::Rms { program, .. } = actual.recipe() else {
                panic!("retained RMS recipe");
            };
            let bounds = program.output_bounds();
            let max_abs = bounds.lower().unsigned_abs().max(bounds.upper().unsigned_abs());
            // Denominator [16_384, 16_385] stays in one bucket. The normalized
            // upper bound 262_196, scaled by gamma = 1/2, gives 131_098.
            assert_eq!(max_abs, 131_098);
            assert!(max_abs > u64::try_from(candidate_cap).unwrap());
        }
        for row in fixture.words[fixture.key()].chunks_exact(metadata.inner) {
            for mask in 0..(1usize << metadata.inner) {
                let mut prefix = 0_i128;
                for (index, &weight) in row.iter().enumerate() {
                    let operand = if mask & (1 << index) == 0 { expected } else { -expected };
                    let product = i128::from(operand) * i128::from(weight);
                    prefix += product;
                    assert!(product > -domain && product < domain);
                    assert!(prefix > -domain && prefix < domain);
                }
            }
        }
    }
    assert_eq!(before, (builder.nodes.len(), builder.nodes.capacity(), builder.allocated));
    assert!(builder.row_norms.is_empty() && builder.row_energies.is_empty());
    assert!(builder.validity.is_none());
}

#[test]
fn foreign_identities_aliases_and_nonprojection_sites_refuse_without_fallback() {
    let fixture = Fixture::new();
    chain!(fixture, registry, source, builder, input, lookup, norm);
    let foreign_source = fixture.source(&registry);
    let cloned_operation = fixture.projection().clone();
    let other = fixture.builder();
    assert!(matches!(ProjectionDotMetadata::query(&builder, &norm, &foreign_source, fixture.projection(), 1), Err(Error::Binding)));
    assert!(matches!(ProjectionDotMetadata::query(&builder, &norm, &source, &cloned_operation, 1), Err(Error::Binding)));
    assert!(matches!(ProjectionDotMetadata::query(&other, &norm, &source, fixture.projection(), 1), Err(Error::Binding)));
    assert!(matches!(ProjectionDotMetadata::query(&builder, &input, &source, fixture.lookup(), 1), Err(Error::Binding)));
    assert!(matches!(ProjectionDotMetadata::query(&builder, &lookup, &source, fixture.norm(), 1), Err(Error::Binding)));
    assert!(matches!(ProjectionDotMetadata::query(&builder, &lookup, &source, fixture.projection(), 1), Err(Error::Binding)));
    let transposed = norm.permute(&[0, 2, 1], MAX_PROGRAM_BYTES).unwrap();
    assert!(matches!(ProjectionDotMetadata::query(&builder, &transposed, &source, fixture.projection(), 1), Err(Error::Shape)));
    // Identity's noncanonical-geometry refusal must precede legacy norm refusal.
    assert!(matches!(ProjectionBinding::check(&builder, &transposed, &source, fixture.projection()), Err(Error::Shape)));
    assert!(matches!(ProjectionDotMetadata::query(&other, &transposed, &foreign_source, &cloned_operation, -1), Err(Error::Bounds)));
    let flat = norm.reshape(&[30], MAX_PROGRAM_BYTES).unwrap();
    assert!(matches!(ProjectionDotMetadata::query(&builder, &flat, &source, fixture.projection(), 1), Err(Error::Shape)));
}

#[test]
fn legacy_norm_refusal_stays_before_projection_geometry_and_query_checks_geometry() {
    let mut fixture = Fixture::new();
    let id = fixture.projection().id.clone();
    let operation = fixture.plan.prefill.operations.iter_mut().find(|op| op.id == id).unwrap();
    *operation.output_shape.last_mut().unwrap() += 1;
    chain!(fixture, registry, source, builder, input, lookup, norm);
    assert!(matches!(ProjectionBinding::check(&builder, &norm, &source, fixture.projection()), Err(Error::Binding)));
    assert!(matches!(ProjectionDotMetadata::query(&builder, &norm, &source, fixture.projection(), 1), Err(Error::Shape)));
    assert!(matches!(ProjectionDotMetadata::query(&builder, &norm, &source, fixture.projection(), -1), Err(Error::Bounds)));
}

#[test]
fn missing_l1_is_not_zero_and_never_infers_l1_from_populated_norm() {
    for missing in [false, true] {
        let mut fixture = Fixture::new();
        let key = fixture.key().to_owned();
        fixture.set_projection(vec![0; fixture.words[&key].len()]);
        if missing {
            let record = fixture.sources.get_mut(&key).unwrap();
            record.row_l1 = None;
            record.row_l1_squared_sum = None;
        }
        chain!(fixture, registry, source, builder, input, lookup, norm);
        assert_eq!(registry.source_records()[&key].row_squared_norm, Some(0));
        let result = ProjectionDotMetadata::query(&builder, &norm, &source, fixture.projection(), i64::MAX).unwrap();
        if missing { assert!(result.is_none()); }
        else { assert_eq!(result.unwrap().cap.candidate_cap(), i64::MAX); }
        assert!(matches!(ProjectionBinding::check(&builder, &norm, &source, fixture.projection()), Err(Error::Binding)));
    }
}

#[test]
fn eligible_legacy_declaration_keeps_original_dimensions_and_record() {
    let mut fixture = Fixture::new();
    let key = fixture.key().to_owned();
    fixture.sources.get_mut(&key).unwrap().row_squared_norm = None;
    chain!(fixture, registry, source, builder, input, lookup, norm);
    let legacy = ProjectionBinding::check(&builder, &norm, &source, fixture.projection()).unwrap();
    assert!(std::ptr::eq(legacy.weight, &registry.source_records()[&key]));
    assert_eq!((legacy.inner, legacy.columns), (10, 10));
    assert_eq!(legacy.shape.dimensions(), &[1, 3, 10]);
    let BindingRef::Produced(actual) = legacy.input else { panic!("produced binding") };
    assert!(std::ptr::eq(actual, &norm));
    assert!(ProjectionDotMetadata::query(&builder, &norm, &source, fixture.projection(), 100).unwrap().is_some());
}

#[test]
fn exact_truncation_endpoint_is_excluded_using_authenticated_physical_rows() {
    let mut fixture = Fixture::new();
    let key = fixture.key().to_owned();
    let mut words = vec![0; fixture.words[&key].len()];
    words[0] = 1_i64 << 36;
    fixture.set_projection(words);
    chain!(fixture, registry, source, builder, input, lookup, norm);
    let requested = 1_i64 << 26;
    let metadata = ProjectionDotMetadata::query(&builder, &norm, &source, fixture.projection(), requested)
        .unwrap().unwrap();
    let candidate_cap = metadata.cap.candidate_cap();
    assert_eq!(metadata.cap.record.row_l1, Some(1_u64 << 36));
    assert_eq!(i128::from(requested) * (1_i128 << 36), 1_i128 << 62);
    assert_eq!(candidate_cap, requested - 1);
    assert!(i128::from(candidate_cap) * (1_i128 << 36) < (1_i128 << 62));

    // Static containment of the generated RMS output bound only. This is not
    // evidence of a policy-derived production request, checked guard, runtime
    // trace, or trained-model qualification.
    let BindingRef::Produced(actual) = &metadata.input else { panic!("produced binding") };
    assert!(std::ptr::eq(*actual, &norm));
    let RecipeRef::Rms { program, .. } = actual.recipe() else {
        panic!("retained RMS recipe");
    };
    let bounds = program.output_bounds();
    let max_abs = bounds.lower().unsigned_abs().max(bounds.upper().unsigned_abs());
    assert_eq!(max_abs, 131_098);
    assert!(max_abs <= u64::try_from(candidate_cap).unwrap());
}

#[test]
fn missing_l1_does_not_skip_geometry_and_bias_is_not_dot_authority() {
    for bias in [false, true] {
        let mut fixture = Fixture::new();
        let key = fixture.key().to_owned();
        let record = fixture.sources.get_mut(&key).unwrap();
        record.row_l1 = None;
        record.row_l1_squared_sum = None;
        let id = fixture.projection().id.clone();
        let operation = fixture.plan.prefill.operations.iter_mut().find(|op| op.id == id).unwrap();
        *operation.output_shape.last_mut().unwrap() += 1;
        if bias { operation.attributes["bias"] = serde_json::json!("unsupported.bias"); }
        chain!(fixture, registry, source, builder, input, lookup, norm);
        let result = ProjectionDotMetadata::query(&builder, &norm, &source, fixture.projection(), 1);
        if bias { assert!(matches!(result, Err(Error::Binding))); }
        else { assert!(matches!(result, Err(Error::Shape))); }
    }
}

#[test]
fn real_import_rejects_statistic_and_ordered_byte_contradictions() {
    let mut statistic = Fixture::new();
    let key = statistic.key().to_owned();
    // Lowering a positive claim remains descriptor-valid, but contradicts bytes.
    *statistic.sources.get_mut(&key).unwrap().row_l1.as_mut().unwrap() -= 1;
    statistic.sources.get_mut(&key).unwrap().row_l1_squared_sum = None;
    let registry = statistic.registry();
    let mut import = PublicSourceImport::new_checked(&registry, 0, MAX_PROGRAM_BYTES).unwrap();
    assert_eq!(statistic.feed(&mut import).unwrap_err(), "public source row bound differs");
    assert!(import.finish().is_err());

    let mut bytes = Fixture::new();
    let key = bytes.key().to_owned();
    // Sign change preserves all row statistics, but not ordered-byte digest.
    bytes.words.get_mut(&key).unwrap()[1] *= -1;
    let registry = bytes.registry();
    let mut import = PublicSourceImport::new_checked(&registry, 0, MAX_PROGRAM_BYTES).unwrap();
    assert_eq!(bytes.feed(&mut import).unwrap_err(), "public source digest differs");
    assert!(import.finish().is_err());
}
