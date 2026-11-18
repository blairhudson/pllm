//! Test-only consumed-config experiment. For successful materialization, new
//! retained string backing is S = m + h + e: model_type, hidden_act and epsilon
//! UTF-8 payload lengths. Each backing is exact; transfer adds no second copy.
//! This is not a cap on total memory: allocator rounding/metadata, existing input,
//! stack/work state, formatting internals, errors/unwind, validation, digest,
//! builder/plan, Python and other runtime storage are excluded. No dispatch
//! credit, admission authority, complete bound or production routing change.

use super::*;
use crate::config_census::CensusError;
use crate::{decimal_string, integral_u64};
use pllm_types::{canonical_bytes, canonical_digest};
use serde::{Deserialize, Serialize};
use serde_json::json;
use pllm_core::exact_buffer::{layout_bytes, ExactBuffer};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MaterializeError {
    Length,
    Backing,
    Format,
    Utf8,
}

fn checked_materialization_total(lengths: &[usize]) -> Result<usize, MaterializeError> {
    let mut total = 0_usize;
    for &length in lengths {
        layout_bytes::<u8>(length).map_err(|_| MaterializeError::Length)?;
        total = total.checked_add(length).ok_or(MaterializeError::Length)?;
    }
    Ok(total)
}

struct ExactWriter(ExactBuffer<u8>);

impl std::fmt::Write for ExactWriter {
    fn write_str(&mut self, fragment: &str) -> std::fmt::Result {
        for byte in fragment.bytes() {
            self.0.push(byte).map_err(|_| std::fmt::Error)?;
        }
        Ok(())
    }
}

fn exact_string(length: usize, write: impl FnOnce(&mut ExactWriter) -> std::fmt::Result)
    -> Result<String, MaterializeError> {
    let mut output = ExactWriter(ExactBuffer::new(length).map_err(|_| MaterializeError::Backing)?);
    // On failure, output retires its initialized prefix before returning a
    // fixed error. No error formatting or owning diagnostic escapes this cut.
    write(&mut output).map_err(|_| MaterializeError::Format)?;
    let bytes = output.0.finish().map_err(|_| MaterializeError::Length)?.into_vec();
    String::from_utf8(bytes).map_err(|error| {
        // FromUtf8Error owns the backing: absorb it before mapping the error.
        drop(error);
        MaterializeError::Utf8
    })
}

fn exact_text(text: &str, length: usize) -> Result<String, MaterializeError> {
    exact_string(length, |output| std::fmt::Write::write_str(output, text))
}

#[derive(Debug)]
enum Decimal<'a> {
    Text(&'a str),
    Number(&'a serde_json::Number),
}

impl<'a> Decimal<'a> {
    fn payload_len(&self) -> Result<usize, MaterializeError> {
        match self {
            Self::Text(text) => Ok(text.len()),
            Self::Number(number) => crate::config_census::decimal_number_lengths(number)
                .map(|(payload, _)| payload).map_err(|_| MaterializeError::Length),
        }
    }

    fn materialize(&self, length: usize) -> Result<String, MaterializeError> {
        match self {
            Self::Text(text) => exact_text(text, length),
            // Count and write the same immutable Number's official Display.
            // No owned intermediate or numeric scratch capacity assumption.
            Self::Number(number) => exact_string(length, |output|
                std::fmt::write(output, format_args!("{number}"))),
        }
    }

    fn borrow(value: &'a Value) -> Result<Self, CensusError> {
        match value {
            Value::String(text) => Ok(Self::Text(text)),
            Value::Number(number) => Ok(Self::Number(number)),
            _ => Err(CensusError::InvalidField),
        }
    }
}

impl std::fmt::Display for Decimal<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Text(text) => formatter.write_str(text),
            Self::Number(number) => std::fmt::Display::fmt(number, formatter),
        }
    }
}

impl Serialize for Decimal<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Official Number Display, same spelling used by materialize(). JSON
        // string serialization is intentional, including for numeric input.
        serializer.collect_str(self)
    }
}

EMIT_QWEN2_CONFIG!(consumed Qwen2View);

// Neither Clone nor Copy: issued only by the nominal real registration sidecar.
pub(super) struct Qwen2Registration {
    mapping: &'static SourceMapping,
}

impl Qwen2Registration {
    // No generic constructor: even another real mapping cannot mint a marker.
    pub(super) const REAL: Self = Self { mapping: &SOURCE_MAPPINGS[1] };

    fn bind<'a>(
        &'a self,
        document: &'a Value,
        workload: DecoderWorkload,
        budget: DecoderExpansionBudget,
        mappings: &'static [SourceMapping],
    ) -> Result<BoundInput<'a>, ModelError> {
        let (selected, _, preflight) = eligible_mapping_from(document, mappings)
            .map_err(SelectionFailure::into_model_error)?;
        // First eligible match must be the nominal registration itself, not a
        // same-label entry or a structurally identical copy of its callbacks.
        if !std::ptr::eq(selected, self.mapping) {
            return Err(ModelError::Unsupported("no consumed registration".into()));
        }
        preflight.check(document, workload, budget)?;
        let view = Qwen2View::borrow(document)
            .map_err(|_| ModelError::InvalidConfig("invalid consumed field".into()))?;
        Ok(BoundInput { registration: self, document, workload, view })
    }
}

struct BoundInput<'a> {
    registration: &'a Qwen2Registration,
    document: &'a Value,
    workload: DecoderWorkload,
    view: Qwen2View<'a>,
}

impl BoundInput<'_> {
    fn lower(self) -> Result<DecoderPlan, ModelError> {
        // No second deserialization: fieldwise ownership bridge into existing
        // QwenConfig, then the actual builder on the immutable bound workload.
        let config = self.view.materialize()
            .map_err(|_| ModelError::InvalidConfig("consumed materialization failed".into()))?;
        let plan = lower_qwen_decoder(&config, self.workload)?;
        // Only after semantic success: descriptive parity. Existing builder's
        // legacy digest is sole authority. Never mutate the returned plan.
        assert_eq!(canonical_bytes(&self.view), canonical_bytes(&config));
        assert_eq!(canonical_digest("pllm.qwen_config.v1", &self.view), plan.config_digest);
        let _ = (self.registration, self.document);
        Ok(plan)
    }
}

fn document() -> Value {
    json!({"model_type":"qwen2", "hidden_size":8, "intermediate_size":16,
        "num_hidden_layers":2, "num_attention_heads":2, "num_key_value_heads":1,
        "vocab_size":32, "max_position_embeddings":64, "hidden_act":"silu",
        "rms_norm_eps":0.000001, "rope_theta":10000, "tie_word_embeddings":true})
}

fn workload() -> DecoderWorkload {
    DecoderWorkload { batch: 1, max_input_tokens: 3, max_new_tokens: 2 }
}

fn budget() -> DecoderExpansionBudget {
    DecoderExpansionBudget { max_layers: 4, max_feature_width: 64,
        max_attention_heads: 4, max_vocabulary: 64, max_tensor_elements: 4096 }
}

fn bind(document: &Value, work: DecoderWorkload) -> Result<BoundInput<'_>, ModelError> {
    QWEN2_CONSUMED_REGISTRATION.bind(document, work, budget(), SOURCE_MAPPINGS)
}

// Independent legacy oracle deliberately uses existing deserialization and
// ordinary builder, outside the consumed path.
fn oracle(document: &Value, work: DecoderWorkload) -> DecoderPlan {
    let config = QwenConfig::deserialize(document).unwrap();
    lower_qwen_decoder(&config, work).unwrap()
}

#[test]
fn consumed_full_bytes_digest_and_plans_match_independent_legacy() {
    for epsilon in [json!(0.000001), json!("1e-6"), json!("0.00000100")] {
        for tied in [false, true] {
            for hidden in [8, 16] {
                let mut source = document();
                source["rms_norm_eps"] = epsilon.clone();
                source["hidden_size"] = json!(hidden);
                source["tie_word_embeddings"] = json!(tied);
                let bound = bind(&source, workload()).unwrap();
                let legacy = QwenConfig::deserialize(&source).unwrap();
                assert_eq!(canonical_bytes(&bound.view), canonical_bytes(&legacy));
                assert_eq!(canonical_digest("pllm.qwen_config.v1", &bound.view),
                    canonical_digest("pllm.qwen_config.v1", &legacy));
                let plan = bound.lower().unwrap();
                assert_eq!(plan, oracle(&source, workload()));
                for graph in [&plan.prefill, &plan.decode] {
                    let norms: Vec<_> = graph.operations.iter()
                        .filter(|op| op.operator == crate::ModelOperator::RmsNorm).collect();
                    assert_eq!(norms.len(), 5);
                    for norm in norms {
                        assert_eq!(norm.attributes["epsilon"], json!(legacy.rms_norm_eps));
                    }
                    let token = graph.operations.iter().find(|op|
                        op.operator == crate::ModelOperator::TokenLookup).unwrap();
                    assert_eq!(token.output_shape.last(), Some(&(hidden as u64)));
                    let head = graph.operations.iter().find(|op|
                        op.operator == crate::ModelOperator::OutputHead).unwrap();
                    assert_eq!(head.attributes["tied"], json!(tied));
                    assert_eq!(head.attributes["weight"], json!(if tied {
                        "model.embed_tokens.weight"
                    } else { "lm_head.weight" }));
                }
            }
        }
    }
}

#[test]
fn consumed_official_numeric_text_parity_and_full_canonical_bytes() {
    let numeric = document();
    let mut quoted = numeric.clone();
    let official = numeric["rms_norm_eps"].as_number().unwrap().to_string();
    quoted["rms_norm_eps"] = json!(official);
    let numeric_view = Qwen2View::borrow(&numeric).unwrap();
    let quoted_view = Qwen2View::borrow(&quoted).unwrap();
    assert_eq!(canonical_bytes(&numeric_view), canonical_bytes(&quoted_view));
    assert_eq!(bind(&numeric, workload()).unwrap().lower().unwrap(),
        bind(&quoted, workload()).unwrap().lower().unwrap());
    quoted["rms_norm_eps"] = json!("1e-6");
    assert_eq!(canonical_bytes(&Qwen2View::borrow(&quoted).unwrap()),
        br#"{"hidden_act":"silu","hidden_size":8,"intermediate_size":16,"max_position_embeddings":64,"model_type":"qwen2","num_attention_heads":2,"num_hidden_layers":2,"num_key_value_heads":1,"rms_norm_eps":"1e-6","rope_theta":10000,"tie_word_embeddings":true,"vocab_size":32}"#);
    quoted["rms_norm_eps"] = json!("0.00000100");
    assert_ne!(canonical_bytes(&numeric_view), canonical_bytes(&Qwen2View::borrow(&quoted).unwrap()));
}

#[test]
fn consumed_optional_null_missing_false_and_ignored_metadata() {
    let source = document();
    let bytes = canonical_bytes(&Qwen2View::borrow(&source).unwrap());
    let plan = bind(&source, workload()).unwrap().lower().unwrap();
    let mut changed = source.clone();
    changed["sliding_window"] = Value::Null;
    changed["use_sliding_window"] = Value::Null;
    changed["metadata"] = json!({"arbitrary":[true, {"nested":"ignored"}]});
    assert_eq!(canonical_bytes(&Qwen2View::borrow(&changed).unwrap()), bytes);
    assert_eq!(bind(&changed, workload()).unwrap().lower().unwrap(), plan);
    changed["use_sliding_window"] = json!(false);
    let view = Qwen2View::borrow(&changed).unwrap();
    assert_eq!(view.use_sliding_window, Some(false));
    assert_ne!(canonical_bytes(&view), bytes);
    assert_eq!(bind(&changed, workload()).unwrap().lower().unwrap(), oracle(&changed, workload()));
    changed["sliding_window"] = json!(16);
    assert_eq!(Qwen2View::borrow(&changed).unwrap().sliding_window, Some(16));
    assert_eq!(bind(&changed, workload()).unwrap().lower().unwrap(), oracle(&changed, workload()));
}

fn fixture_label() -> String { "default".into() }
fn fixture_epsilon() -> String { "1e-6".into() }
fn fixture_theta() -> u64 { 10 }

config_schema! { $;
    emit EMIT_CONSUMED_FIXTURE; derives eq_config; struct ConsumedFixture;
    field_ids ConsumedFixtureField;
    defaults {
        fixture_label => "fixture_label": Text = existing(concat!("de", "fault"));
        fixture_epsilon => "fixture_epsilon": Decimal = existing("1e-6");
        fixture_theta => "fixture_theta": Integral = existing(5 + 5);
    }
    fields {
        label: named(fixture_label);
        epsilon: named(fixture_epsilon);
        theta: named(fixture_theta);
        retained: optional(U32, implicit, keep);
    }
}
EMIT_CONSUMED_FIXTURE!();
EMIT_CONSUMED_FIXTURE!(consumed FixtureView);

#[test]
fn consumed_named_default_expressions_and_keep_fixture() {
    for source in [json!({}), json!({"retained":null}), json!({"retained":7}),
        json!({"label":"explicit", "epsilon":0.000002, "theta":20.0})] {
        let view = FixtureView::borrow(&source).unwrap();
        let legacy = ConsumedFixture::deserialize(&source).unwrap();
        assert_eq!(view.materialize().unwrap(), legacy);
        assert_eq!(canonical_bytes(&view), canonical_bytes(&legacy));
    }
    let source = json!({});
    let view = FixtureView::borrow(&source).unwrap();
    assert_eq!(view.label, "default");
    assert_eq!(view.theta, 10);
    assert_eq!(canonical_bytes(&view),
        br#"{"epsilon":"1e-6","label":"default","retained":null,"theta":10}"#);
    for key in ["label", "epsilon", "theta"] {
        let mut source = json!({}); source[key] = Value::Null;
        assert!(FixtureView::borrow(&source).is_err());
        assert!(ConsumedFixture::deserialize(&source).is_err());
    }
}

#[test]
fn consumed_shape_errors_reject_before_builder() {
    for source in [Value::Null, json!([]), json!({})] {
        assert!(Qwen2View::borrow(&source).is_err());
    }
    for key in ["rms_norm_eps", "rope_theta"] {
        for value in [json!({"nested":1}), json!([1]), Value::Null, json!(true)] {
            let mut source = document(); source[key] = value;
            assert!(Qwen2View::borrow(&source).is_err(), "{key}");
            assert!(bind(&source, workload()).is_err(), "{key}");
        }
    }
    for key in ["hidden_size", "num_hidden_layers", "sliding_window"] {
        let mut source = document(); source[key] = json!(2.0);
        assert!(Qwen2View::borrow(&source).is_err(), "{key}");
        assert!(QwenConfig::deserialize(&source).is_err(), "{key}");
    }
}

#[test]
fn consumed_integral_boundaries_match_existing_normalizer() {
    for (literal, expected) in [("-0", Some(0)), ("-0.0", Some(0)), ("1.5", None),
        ("18446744073709551615", Some(u64::MAX)), ("18446744073709551616", None)] {
        let mut source = document(); source["rope_theta"] = serde_json::from_str(literal).unwrap();
        match expected {
            Some(expected) => {
                let view = Qwen2View::borrow(&source).unwrap();
                assert_eq!(view.rope_theta, expected);
                assert_eq!(view.materialize().unwrap(), QwenConfig::deserialize(&source).unwrap());
                assert_eq!(canonical_bytes(&view), canonical_bytes(&view.materialize().unwrap()));
            }
            None => {
                assert!(Qwen2View::borrow(&source).is_err());
                assert!(QwenConfig::deserialize(&source).is_err());
            }
        }
    }
}

#[test]
fn consumed_typed_valid_semantic_invalid_stays_builder_error() {
    for (key, value) in [("rms_norm_eps", json!("not decimal")),
        ("rms_norm_eps", json!("0")), ("rms_norm_eps", json!("-1e-6")),
        ("rms_norm_eps", json!(0.0)), ("rms_norm_eps", json!(-0.000001)),
        ("rms_norm_eps", json!("NaN")), ("hidden_act", json!("relu")),
        ("hidden_size", json!(9)), ("sliding_window", json!(0)),
        ("use_sliding_window", json!(true))] {
        let mut source = document(); source[key] = value;
        assert!(Qwen2View::borrow(&source).is_ok());
        let bound = bind(&source, workload()).unwrap();
        let legacy = QwenConfig::deserialize(&source).unwrap();
        assert_eq!(bound.lower().unwrap_err().to_string(),
            lower_qwen_decoder(&legacy, workload()).unwrap_err().to_string());
    }
}

#[test]
fn consumed_nominal_registration_rejects_other_real_and_same_label_shadow() {
    let mut alternate = document(); alternate["model_type"] = json!("qwen3");
    assert!(bind(&alternate, workload()).is_err());
    // Identical labels, recipes and factory pointers still cannot issue marker.
    static SHADOW: &[SourceMapping] = &[SourceMapping {
        model_type: "qwen2", semantic_family: "qwen2", lower: lower_dense_qwen2,
        lower_admitted: SOURCE_MAPPINGS[1].lower_admitted,
        preflight: SOURCE_MAPPINGS[1].preflight,
    }];
    let source = document();
    assert!(QWEN2_CONSUMED_REGISTRATION.bind(&source, workload(), budget(), SHADOW).is_err());
    assert!(std::ptr::eq(QWEN2_CONSUMED_REGISTRATION.mapping, &SOURCE_MAPPINGS[1]));
    assert_eq!(QWEN2_CONSUMED_REGISTRATION.mapping.model_type, "qwen2");
}

#[test]
fn consumed_workload_is_bound_by_value_and_cannot_be_replaced_on_lower() {
    let source = document();
    let mut work = workload();
    let first = bind(&source, work).unwrap();
    work.max_input_tokens = 5;
    let second = bind(&source, work).unwrap();
    let first_plan = first.lower().unwrap();
    let second_plan = second.lower().unwrap();
    assert_eq!(first_plan, oracle(&source, workload()));
    assert_eq!(second_plan, oracle(&source, work));
    assert_ne!(first_plan, second_plan);
    for invalid in [DecoderWorkload { batch: 0, ..work },
        DecoderWorkload { max_input_tokens: 0, ..work },
        DecoderWorkload { max_new_tokens: 0, ..work },
        DecoderWorkload { max_input_tokens: u64::MAX, ..work }] {
        assert!(bind(&source, invalid).is_err());
    }
    // Preflight passes this finite geometry, existing semantic builder rejects
    // context overflow. No replacement workload argument exists on lower().
    let context = DecoderWorkload { max_input_tokens: 3, max_new_tokens: 62, ..work };
    let bound = bind(&source, context).unwrap();
    assert!(bound.lower().is_err());
}

#[test]
fn consumed_exact_retained_text_backing_and_canonical_parity() {
    for text in [String::new(), "\"\\\n🦀é".into(), "🦀x".repeat(16385)] {
        let mut source = document();
        source["model_type"] = json!(text);
        source["hidden_act"] = json!(text);
        source["rms_norm_eps"] = json!(text);
        let view = Qwen2View::borrow(&source).unwrap();
        let owned = view.materialize().unwrap();
        for retained in [&owned.model_type, &owned.hidden_act, &owned.rms_norm_eps] {
            assert_eq!(retained, &text);
            assert_eq!(retained.len(), text.len());
            assert_eq!(retained.capacity(), text.len());
        }
        let legacy = QwenConfig::deserialize(&source).unwrap();
        assert_eq!(owned, legacy);
        assert_eq!(canonical_bytes(&owned), canonical_bytes(&view));
        assert_eq!(canonical_bytes(&owned), canonical_bytes(&legacy));
    }
}

#[test]
fn consumed_exact_numeric_official_spelling_and_quoted_alternatives() {
    for raw in ["0", "-0", "-0.0", "1.0", "1e-6", "1e300", "1e-300",
        "18446744073709551615", "-9223372036854775808"] {
        let mut source = document();
        source["rms_norm_eps"] = serde_json::from_str(raw).unwrap();
        let number = source["rms_norm_eps"].as_number().unwrap();
        let official = number.to_string(); // Independent owned test oracle only.
        let (payload, _) = crate::config_census::decimal_number_lengths(number).unwrap();
        assert_eq!(payload, official.len());
        let owned = Qwen2View::borrow(&source).unwrap().materialize().unwrap();
        assert_eq!(owned.rms_norm_eps, official);
        assert_eq!(owned.rms_norm_eps.len(), payload);
        assert_eq!(owned.rms_norm_eps.capacity(), payload);
        assert_eq!(canonical_bytes(&owned),
            canonical_bytes(&QwenConfig::deserialize(&source).unwrap()));
        source["rms_norm_eps"] = json!(official);
        let quoted = Qwen2View::borrow(&source).unwrap().materialize().unwrap();
        assert_eq!(quoted.rms_norm_eps.capacity(), payload);
        assert_eq!(canonical_bytes(&quoted), canonical_bytes(&owned));
    }
    for quoted in ["1e-6", "0.00000100", "+0.000001", "not decimal", ""] {
        let mut source = document(); source["rms_norm_eps"] = json!(quoted);
        let owned = Qwen2View::borrow(&source).unwrap().materialize().unwrap();
        assert_eq!(owned.rms_norm_eps, quoted);
        assert_eq!(owned.rms_norm_eps.capacity(), quoted.len());
        assert_eq!(canonical_bytes(&owned),
            canonical_bytes(&QwenConfig::deserialize(&source).unwrap()));
    }
}

#[test]
fn consumed_materialization_length_checks_without_acquisition() {
    // This shared planner has no allocator or backing constructor. The emitter
    // calls it over the complete stack plan before the first exact_text call.
    assert_eq!(checked_materialization_total(&[]), Ok(0));
    assert_eq!(checked_materialization_total(&[0, 4, 9]), Ok(13));
    assert_eq!(checked_materialization_total(&[usize::MAX]), Err(MaterializeError::Length));
    let valid_layout = isize::MAX as usize;
    assert!(layout_bytes::<u8>(valid_layout).is_ok());
    assert_eq!(checked_materialization_total(&[valid_layout; 3]),
        Err(MaterializeError::Length));
}

#[test]
fn consumed_exact_writer_partial_failure_and_owned_utf8_error_are_fixed() {
    use std::fmt::Write;
    assert_eq!(exact_string(8, |output| {
        output.write_str("prefix")?;
        Err(std::fmt::Error)
    }), Err(MaterializeError::Format));
    assert_eq!(exact_text("overflow", 3), Err(MaterializeError::Format));
    assert_eq!(exact_text("short", 8), Err(MaterializeError::Length));
    assert_eq!(exact_string(1, |output| {
        output.0.push(0xff).map_err(|_| std::fmt::Error)
    }), Err(MaterializeError::Utf8));
    // Error payloads are fixed discriminants, never a String, Vec, prefix or
    // FromUtf8Error owner. No runtime fault hook is installed.
    assert!(!std::mem::needs_drop::<MaterializeError>());
}

#[test]
fn consumed_bad_activation_precedes_verbatim_malformed_epsilon() {
    let mut source = document();
    source["hidden_act"] = json!("relu");
    source["rms_norm_eps"] = json!("not decimal");
    let bound = bind(&source, workload()).unwrap();
    let config = bound.view.materialize().unwrap();
    assert_eq!(config.rms_norm_eps, "not decimal");
    let first = bound.lower().unwrap_err().to_string();
    let legacy = QwenConfig::deserialize(&source).unwrap();
    assert_eq!(first, lower_qwen_decoder(&legacy, workload()).unwrap_err().to_string());
    source["rms_norm_eps"] = json!("1e-6");
    assert_eq!(first, bind(&source, workload()).unwrap().lower().unwrap_err().to_string());
    source["hidden_act"] = json!("silu");
    source["rms_norm_eps"] = json!("not decimal");
    assert_ne!(first, bind(&source, workload()).unwrap().lower().unwrap_err().to_string());
}
