//! Source-format discovery. The registry selects a validated architectural
//! capability set; lowering modules never dispatch on a model family name.

use super::source_budget::{
    preflight_dense_readout_source, preflight_dense_readout_bounded, HeadWidth, ReadoutContract,
    SelectionFailure, SourceQuoteRefusal,
};
use super::{
    absolute_position_decoder, dense_gated_source, fused_dense_decoder, hybrid_text_decoder,
    lower_qwen3_decoder, lower_qwen_decoder, shared_kv_decoder, DecoderExpansionBudget,
    DecoderPlan, DecoderWorkload, ModelError, Qwen3Config, QwenConfig,
};
use serde::Deserialize;
use serde_json::Value;

/// Forward-only source registry. Source spellings and checkpoint paths remain
/// here; the encoder builder consumes validated geometry and semantic roles.
pub(super) struct EncoderSource {
    model_type: &'static str,
    pub(super) family: &'static str,
    pub(super) adapter: &'static str,
    pub(super) digest_domain: &'static str,
    architectures: &'static [&'static str],
    // Architecture-owned head width, never inferred from checkpoint tensors or
    // label metadata. None keeps the existing explicit classifier resolution.
    fixed_labels: Option<u64>,
    prefixes: [&'static str; 2],
    globals: &'static [(&'static str, &'static str)],
    layer_prefix: &'static str,
    layers: &'static [(&'static str, &'static str)],
}

const ENCODER_SOURCES: &[EncoderSource] = &[EncoderSource {
    model_type: "bert", family: "bert", adapter: "pllm.bert.encoder.v1",
    digest_domain: "pllm.bert.forward_source_config.v1",
    architectures: &["BertModel", "BertForSequenceClassification"],
    fixed_labels: None,
    prefixes: ["", "bert."],
    globals: &[
        ("tokens", "embeddings.word_embeddings"),
        ("positions", "embeddings.position_embeddings"),
        ("segments", "embeddings.token_type_embeddings"),
        ("embedding_norm", "embeddings.LayerNorm"),
        ("pooler", "pooler.dense"), ("classifier", "classifier"),
    ],
    layer_prefix: "encoder.layer",
    layers: ENCODER_LAYERS,
}, EncoderSource {
    model_type: "bert", family: "bert", adapter: "pllm.bert.encoder.v1",
    digest_domain: "pllm.bert.forward_source_config.v1",
    architectures: &["BertForNextSentencePrediction"],
    fixed_labels: Some(2),
    prefixes: ["bert.", "bert."],
    globals: &[
        ("tokens", "embeddings.word_embeddings"),
        ("positions", "embeddings.position_embeddings"),
        ("segments", "embeddings.token_type_embeddings"),
        ("embedding_norm", "embeddings.LayerNorm"),
        ("pooler", "pooler.dense"), ("classifier", "cls.seq_relationship"),
    ],
    layer_prefix: "encoder.layer",
    layers: ENCODER_LAYERS,
}];

const ENCODER_LAYERS: &[(&str, &str)] = &[
    ("query", "attention.self.query"), ("key", "attention.self.key"),
    ("value", "attention.self.value"), ("attention_output", "attention.output.dense"),
    ("attention_norm", "attention.output.LayerNorm"),
    ("intermediate", "intermediate.dense"), ("output", "output.dense"),
    ("output_norm", "output.LayerNorm"),
];

impl EncoderSource {
    pub(super) fn maximum_artifact_bytes(&self, classifier: bool, layer_digits: usize) -> Result<usize, ModelError> {
        let prefix = self.prefixes[usize::from(classifier)].len();
        let suffix = "weight".len().max("bias".len());
        let length = |parts: &[usize]| parts.iter().try_fold(0usize, |n, part|
            n.checked_add(*part).ok_or_else(|| crate::forward_plan::invalid("artifact name length overflow")));
        let globals = self.globals.iter().try_fold(0usize, |maximum, (role,path)| {
            length(&[if *role == "classifier" { 0 } else { prefix }, path.len(), ".".len(), suffix])
                .map(|n| maximum.max(n))
        })?;
        self.layers.iter().try_fold(globals, |maximum, (_,path)| {
            length(&[prefix, self.layer_prefix.len(), ".".len(), layer_digits,
                ".".len(), path.len(), ".".len(), suffix]).map(|n| maximum.max(n))
        })
    }
    pub(super) fn artifact(&self, classifier: bool, layer: Option<u64>, role: &str, bias: bool)
        -> Result<String, ModelError> {
        let prefix = self.prefixes[usize::from(classifier)];
        let suffix = if bias { "bias" } else { "weight" };
        if let Some(layer) = layer {
            let path = self.layers.iter().find(|(r, _)| *r == role)
                .ok_or_else(|| ModelError::Unsupported("unknown encoder artifact role".into()))?.1;
            Ok(format!("{prefix}{}.{layer}.{path}.{suffix}", self.layer_prefix))
        } else {
            let path = self.globals.iter().find(|(r, _)| *r == role)
                .ok_or_else(|| ModelError::Unsupported("unknown encoder global role".into()))?.1;
            Ok(format!("{}{}.{suffix}", if role == "classifier" { "" } else { prefix }, path))
        }
    }
}

pub(super) const FORWARD_EXACT_DECIMALS: &[&str] = &["layer_norm_eps"];

pub(super) fn forward_geometry(document: &Value, max_sequence: u64)
    -> Result<(&'static EncoderSource, crate::encoder_blocks::Geometry<'_>), ModelError> {
    let architecture = document.get("architectures").and_then(Value::as_array)
        .filter(|a| a.len() == 1).and_then(|a| a[0].as_str())
        .ok_or_else(|| crate::forward_plan::invalid("one explicit encoder architecture required"))?;
    let source = ENCODER_SOURCES.iter().find(|s|
        document.get("model_type").and_then(Value::as_str) == Some(s.model_type)
            && s.architectures.contains(&architecture))
        .ok_or_else(|| ModelError::Unsupported("source has no registered forward factory".into()))?;
    let geometry = parse_encoder_source(document, max_sequence, source)?;
    Ok((source,geometry))
}

fn parse_encoder_source<'a>(document: &'a Value, max_sequence: u64, source: &EncoderSource)
    -> Result<crate::encoder_blocks::Geometry<'a>, ModelError> {
    use crate::forward_plan::invalid;
    let o = document.as_object().ok_or_else(|| invalid("encoder source must be object"))?;
    let positive = |key: &str| o.get(key).and_then(Value::as_u64).filter(|n| *n > 0)
        .ok_or_else(|| invalid(&format!("{key} must be explicit positive JSON integer")));
    let architecture = document.get("architectures").and_then(Value::as_array)
        .filter(|a| a.len() == 1).and_then(|a| a[0].as_str())
        .ok_or_else(|| invalid("one explicit encoder architecture required"))?;
    if !source.architectures.contains(&architecture) {
        return Err(ModelError::Unsupported("unsupported encoder architecture".into()));
    }
    let classifier = source.fixed_labels.is_some() || architecture != source.architectures[0];
    let mut g = crate::encoder_blocks::Geometry {
        hidden: positive("hidden_size")?, intermediate: positive("intermediate_size")?,
        layers: positive("num_hidden_layers")?, heads: positive("num_attention_heads")?,
        vocabulary: positive("vocab_size")?, positions: positive("max_position_embeddings")?,
        segments: positive("type_vocab_size")?, epsilon: crate::encoder_blocks::Decimal::Text(""), labels: None,
    };
    let eps = o.get("layer_norm_eps").ok_or_else(|| invalid("explicit layer_norm_eps required"))?;
    g.epsilon = match eps {
        Value::String(s) => crate::encoder_blocks::Decimal::Text(s),
        Value::Number(n) => crate::encoder_blocks::Decimal::Number(n),
        _ => return Err(invalid("invalid layer_norm_eps")),
    };
    g.epsilon.positive_f32()?;
    if o.get("hidden_act").and_then(Value::as_str) != Some("gelu")
        || o.get("position_embedding_type").and_then(Value::as_str) != Some("absolute") {
        return Err(ModelError::Unsupported("encoder needs exact GELU and absolute positions".into()));
    }
    const KEYS: &[&str] = &[
        "model_type", "architectures", "vocab_size", "hidden_size", "num_hidden_layers",
        "num_attention_heads", "intermediate_size", "max_position_embeddings", "type_vocab_size",
        "hidden_act", "layer_norm_eps", "position_embedding_type", "is_decoder", "is_encoder_decoder",
        "add_cross_attention", "pruned_heads", "chunk_size_feed_forward", "use_cache",
        "hidden_dropout_prob", "attention_probs_dropout_prob", "classifier_dropout", "_attn_implementation",
        "torch_dtype", "dtype", "output_attentions", "output_hidden_states", "return_dict", "pad_token_id",
        "initializer_range", "_name_or_path", "transformers_version", "finetuning_task", "problem_type",
        "num_labels", "id2label", "label2id",
    ];
    for key in o.keys() {
        if !KEYS.contains(&key.as_str()) {
            return Err(ModelError::Unsupported(format!("unsupported encoder source field {key}")));
        }
    }
    for key in ["is_decoder", "is_encoder_decoder", "add_cross_attention", "output_attentions", "output_hidden_states"] {
        if o.get(key).is_some_and(|v| v.as_bool() != Some(false)) { return Err(invalid(&format!("{key} must be false"))); }
    }
    for key in ["use_cache", "return_dict"] {
        if o.get(key).is_some_and(|v| !v.is_boolean()) { return Err(invalid(&format!("{key} must be boolean"))); }
    }
    if o.get("pruned_heads").is_some_and(|v| !v.as_object().is_some_and(|o| o.is_empty()))
        || o.get("chunk_size_feed_forward").is_some_and(|v| v.as_u64() != Some(0)) {
        return Err(invalid("pruning and feed-forward chunking unsupported"));
    }
    for key in ["hidden_dropout_prob", "attention_probs_dropout_prob", "classifier_dropout"] {
        if let Some(v) = o.get(key) {
            if key == "classifier_dropout" && v.is_null() { continue; }
            if !v.as_f64().is_some_and(|n| n.is_finite() && (0.0..=1.0).contains(&n)) {
                return Err(invalid("dropout must be finite in [0,1]"));
            }
        }
    }
    if o.get("_attn_implementation").is_some_and(|v| !v.is_null() && v.as_str() != Some("eager")) {
        return Err(invalid("only eager attention supported"));
    }
    for key in ["torch_dtype", "dtype"] {
        if o.get(key).is_some_and(|v| !v.is_null() && v.as_str() != Some("float32")) {
            return Err(invalid("source dtype must be float32"));
        }
    }
    if o.get("pad_token_id").is_some_and(|v| !v.is_null() && !v.as_u64().is_some_and(|n| n < g.vocabulary)) {
        return Err(invalid("pad_token_id outside vocabulary"));
    }
    if o.get("initializer_range").is_some_and(|v| !v.as_f64().is_some_and(|n| n.is_finite() && n >= 0.0)) {
        return Err(invalid("initializer_range must be finite nonnegative"));
    }
    for key in ["_name_or_path", "transformers_version"] {
        if o.get(key).is_some_and(|v| !v.is_string()) { return Err(invalid("source metadata must be string")); }
    }
    if o.get("finetuning_task").is_some_and(|v| !v.is_null() && !v.is_string()) {
        return Err(invalid("finetuning_task must be null or string"));
    }
    if o.get("problem_type").is_some_and(|v| !v.is_null() && !matches!(v.as_str(),
        Some("regression" | "single_label_classification" | "multi_label_classification"))) {
        return Err(invalid("unsupported loss metadata problem_type"));
    }
    let explicit_labels = if o.contains_key("num_labels") { Some(positive("num_labels")?) } else { None };
    // Null maps mean absent metadata, not an implicit class count. A present
    // num_labels must still be a positive integer; only an explicitly selected
    // fixed-width architecture can supply C without label metadata.
    let id2label = o.get("id2label").filter(|v| !v.is_null()).map(|v| v.as_object().ok_or_else(|| invalid("id2label must be object or null"))).transpose()?;
    let label2id = o.get("label2id").filter(|v| !v.is_null()).map(|v| v.as_object().ok_or_else(|| invalid("label2id must be object or null"))).transpose()?;
    if source.fixed_labels.is_some_and(|fixed| explicit_labels.is_some_and(|count| count != fixed)) {
        return Err(invalid("architecture label count mismatch"));
    }
    let resolved = source.fixed_labels.or(explicit_labels).or_else(|| id2label.map(|m| m.len() as u64));
    if let Some(labels) = id2label {
        let count = labels.len() as u64;
        if count == 0 || resolved != Some(count) { return Err(invalid("label count mismatch")); }
        for (key,value) in labels {
            let index = key.parse::<u64>().ok().filter(|n| *n < count)
                .filter(|_| key == "0" || !key.starts_with('0'))
                .filter(|_| key.bytes().all(|b| b.is_ascii_digit()))
                .ok_or_else(|| invalid("id2label must use canonical contiguous integer keys"))?;
            let label = value.as_str()
                .ok_or_else(|| invalid("id2label must have canonical contiguous integer keys and string labels"))?;
            // Borrowed comparisons, prepaid by generic source-comparison work.
            // No BTreeSet, formatted index, epsilon clone or graph precedes quote.
            if labels.iter().any(|(other,v)| other < key && v.as_str() == Some(label)) {
                return Err(invalid("id2label labels must be unique"));
            }
            if label2id.is_some_and(|inverse| inverse.get(label).and_then(Value::as_u64) != Some(index)) {
                return Err(invalid("label2id must be exact inverse"));
            }
        }
    }
    if let Some(inverse) = label2id {
        if id2label.is_none_or(|labels| labels.len() != inverse.len()) { return Err(invalid("label2id requires exact id2label inverse")); }
    }
    if classifier { g.labels = Some(resolved.ok_or_else(|| invalid("classifier requires explicit label cardinality"))?); }
    // Geometry/expansion admission precedes any graph allocation and any source
    // canonicalization. Metadata values above never choose execution operators.
    g.validate(max_sequence)?;
    Ok(g)
}

pub(super) const SOURCE_CONTEXT_ALIASES: &[&str] = &[
    "max_position_embeddings",
    "max_sequence_length",
    "seq_length",
    "n_positions",
];

/// Resolve source scalar aliases without supplying an execution default. Every
/// present spelling must be a positive JSON integer and agree with the others.
pub(super) fn resolve_positive_integer_aliases(
    object: &serde_json::Map<String, Value>,
    ordered_aliases: &[&str],
) -> Result<Option<u64>, ModelError> {
    let mut resolved = None;
    for &alias in ordered_aliases {
        if let Some(value) = object.get(alias) {
            let value = value.as_u64().filter(|value| *value > 0).ok_or_else(|| {
                ModelError::InvalidConfig(format!("{alias} must be a positive JSON integer"))
            })?;
            if resolved.is_some_and(|previous| previous != value) {
                return Err(ModelError::InvalidConfig(format!(
                    "contradictory source integer alias {alias}"
                )));
            }
            resolved = Some(value);
        }
    }
    Ok(resolved)
}

/// Maps semantic artifact roles to exact checkpoint names. The decoder graphs
/// depend on roles; only inspected source mappings contain checkpoint paths.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct ArtifactLayout<'a> {
    pub(super) token_embedding: &'static str,
    pub(super) output_head: &'static str,
    pub(super) final_norm: &'static str,
    pub(super) layer_prefix: &'static str,
    pub(super) layer_artifacts: &'a [(&'a str, &'a str)],
    pub(super) global_artifacts: &'a [(&'a str, &'a str)],
}

impl ArtifactLayout<'_> {
    pub(super) fn layer(&self, layer: u64, role: &str) -> Result<String, ModelError> {
        let (_, path) = self
            .layer_artifacts
            .iter()
            .find(|(name, _)| *name == role)
            .ok_or_else(|| {
                ModelError::Unsupported(format!("source has no artifact for semantic role {role}"))
            })?;
        Ok(format!("{}.{layer}.{path}", self.layer_prefix))
    }

    pub(super) fn global(&self, role: &str) -> Result<&str, ModelError> {
        self.global_artifacts
            .iter()
            .find(|(name, _)| *name == role)
            .map(|(_, path)| *path)
            .ok_or_else(|| {
                ModelError::Unsupported(format!(
                    "source has no global artifact for semantic role {role}"
                ))
            })
    }
}

const HYBRID_ARTIFACTS: ArtifactLayout<'static> = ArtifactLayout {
    token_embedding: "model.language_model.embed_tokens.weight",
    output_head: "model.language_model.embed_tokens.weight",
    final_norm: "model.language_model.norm.weight",
    layer_prefix: "model.language_model.layers",
    layer_artifacts: &[
        ("input_norm", "input_layernorm.weight"),
        ("post_attention_norm", "post_attention_layernorm.weight"),
        ("mlp_gate", "mlp.gate_proj.weight"),
        ("mlp_up", "mlp.up_proj.weight"),
        ("mlp_down", "mlp.down_proj.weight"),
        ("recurrent_qkv", "linear_attn.in_proj_qkv.weight"),
        ("recurrent_gate", "linear_attn.in_proj_z.weight"),
        ("recurrent_beta", "linear_attn.in_proj_b.weight"),
        ("recurrent_decay", "linear_attn.in_proj_a.weight"),
        ("recurrent_conv", "linear_attn.conv1d.weight"),
        ("recurrent_a_log", "linear_attn.A_log"),
        ("recurrent_dt_bias", "linear_attn.dt_bias"),
        ("recurrent_norm", "linear_attn.norm.weight"),
        ("recurrent_output", "linear_attn.out_proj.weight"),
        ("attention_query", "self_attn.q_proj.weight"),
        ("attention_key", "self_attn.k_proj.weight"),
        ("attention_value", "self_attn.v_proj.weight"),
        ("attention_query_norm", "self_attn.q_norm.weight"),
        ("attention_key_norm", "self_attn.k_norm.weight"),
        ("attention_output", "self_attn.o_proj.weight"),
    ],
    global_artifacts: &[],
};

type SourceLowering = fn(&[u8], Value, DecoderWorkload) -> Result<DecoderPlan, ModelError>;
type AdmittedLowering = fn(&Value, DecoderWorkload) -> Result<DecoderPlan, ModelError>;

pub(super) fn admitted_lowerer(
    document: &Value,
    workload: DecoderWorkload,
    budget: DecoderExpansionBudget,
) -> Result<AdmittedLowering, ModelError> {
    let (_, lower, preflight) =
        eligible_mapping(document).map_err(SelectionFailure::into_model_error)?;
    preflight.check(document, workload, budget)?;
    Ok(lower)
}

/// Retain representation data from the very entry that selected the factory.
macro_rules! define_admitted_representation_lowerer {
    ($name:ident, $error:ident, $convert:ident, $check:ident) => {
pub(super) fn $name(
    document: &Value,
    workload: DecoderWorkload,
    budget: DecoderExpansionBudget,
) -> Result<(AdmittedLowering, Option<(RepresentationRecipe, HeadWidth, ReadoutContract)>,
    Option<crate::config_census::CensusCallback>), $error> {
    let (mapping, lower, preflight) =
        eligible_mapping(document).map_err(SelectionFailure::$convert)?;
    preflight.$check(document, workload, budget)?;
    let representation = match (mapping.preflight.and_then(SourcePreflight::metadata), preflight) {
        (Some(recipe), SourcePreflight::Dense(width, readout)) =>
            recipe.representation.map(|facts| (facts, width, readout)),
        _ => None,
    };
    let serialized_census = mapping.preflight.and_then(SourcePreflight::metadata)
        .and_then(|recipe| recipe.serialized_census);
    Ok((lower, representation, serialized_census))
}
    };
}
define_admitted_representation_lowerer!(admitted_representation_lowerer, ModelError,
    into_model_error, check);
define_admitted_representation_lowerer!(admitted_representation_lowerer_bounded, SourceQuoteRefusal,
    into_bounded_refusal, check_bounded);

fn eligible_mapping(
    document: &Value,
) -> Result<(&'static SourceMapping, AdmittedLowering, SourcePreflight), SelectionFailure> {
    eligible_mapping_from(document, SOURCE_MAPPINGS)
}

// Keep the first registry entry itself alongside its resolved callbacks. This
// selection core neither checks preflight nor invokes either source factory.
fn eligible_mapping_from(
    document: &Value,
    mappings: &'static [SourceMapping],
) -> Result<(&'static SourceMapping, AdmittedLowering, SourcePreflight), SelectionFailure> {
    let source = document.get("model_type").and_then(Value::as_str);
    let mapping = mappings
        .iter()
        .find(|mapping| Some(mapping.model_type) == source)
        .ok_or(SelectionFailure::NoAdmittedFactory)?;
    let lower = mapping
        .lower_admitted
        .ok_or(SelectionFailure::NoAdmittedFactory)?;
    let preflight = mapping.preflight.ok_or(SelectionFailure::NoExpansionContract)?.base();
    Ok((mapping, lower, preflight))
}
#[derive(Clone, Copy)]
enum SourcePreflight {
    Dense(HeadWidth, ReadoutContract),
    Other(fn(&Value, DecoderWorkload, DecoderExpansionBudget) -> Result<(), ModelError>),
    // Registry data travels with the existing preflight/constructor entry.
    Metadata(&'static SourcePreflight, MetadataRecipe),
}
macro_rules! define_source_preflight_check {
    ($name:ident, $error:ident, $dense:ident, $document:ident, $workload:ident,
        $budget:ident, $callback:ident => $other:expr) => {
    fn $name(
        self,
        $document: &Value,
        $workload: DecoderWorkload,
        $budget: DecoderExpansionBudget,
    ) -> Result<(), $error> {
        match self {
            Self::Dense(width, readout) => {
                $dense($document, $workload, $budget, width, readout)
            }
            Self::Other($callback) => $other,
            Self::Metadata(base, _) => base.$name($document, $workload, $budget),
        }
    }
    };
}

impl SourcePreflight {
    fn base(self) -> Self {
        match self {
            Self::Metadata(base, _) => base.base(),
            other => other,
        }
    }

    fn metadata(self) -> Option<MetadataRecipe> {
        match self {
            Self::Metadata(_, recipe) => Some(recipe),
            _ => None,
        }
    }

    define_source_preflight_check!(check, ModelError, preflight_dense_readout_source,
        document, workload, budget, preflight => preflight(document, workload, budget));
    define_source_preflight_check!(check_bounded, SourceQuoteRefusal, preflight_dense_readout_bounded,
        document, workload, budget, _preflight => Err(SourceQuoteRefusal::NoExpansionContract));
}

pub(super) fn dense_scalar_summary(
    document: &Value,
    workload: DecoderWorkload,
) -> Result<super::source_budget::SourceScalarSummary, super::source_budget::SourceScalarSummaryError>
{
    use super::source_budget::SourceScalarSummaryError;
    let source = document.get("model_type").and_then(Value::as_str);
    let mapping = SOURCE_MAPPINGS
        .iter()
        .find(|m| Some(m.model_type) == source)
        .ok_or(SourceScalarSummaryError::Unsupported)?;
    // Only EXISTING allocation-free admitted dense contracts qualify. GPT's
    // eager adapter and unsupported source formats remain untouched.
    match (mapping.lower_admitted, mapping.preflight.map(SourcePreflight::base)) {
        (Some(_), Some(SourcePreflight::Dense(width, readout))) => {
            super::source_budget::dense_scalar_summary(document, workload, width, readout)
        }
        _ => Err(SourceScalarSummaryError::Unsupported),
    }
}

/// Declarative expansion contracts for the builders that opt in to bounded
/// metadata admission. No graph construction or family-specific execution here.
#[derive(Clone, Copy)]
pub(super) struct MetadataRecipe {
    pub layer_key: &'static str,
    pub operations_per_layer: u64,
    pub attribute_nodes_per_layer: u64,
    pub fixed_operations: u64,
    // None preserves GPT's old metadata quotation without asserting an admitted
    // request contract for its eager (non-admitted) factory.
    pub max_operation_inputs: Option<usize>,
    pub state_collections_per_graph: Option<usize>,
    pub max_identifier_bytes: Option<usize>,
    pub representation: Option<RepresentationRecipe>,
    // Descriptive only, retained from the same entry as the actual constructor.
    // Never invoked by selection, preflight, quotation, or factory dispatch.
    pub serialized_census: Option<crate::config_census::CensusCallback>,
}

#[derive(Clone, Copy)]
pub(super) enum RepresentationRecipe {
    SharedDenseUnscaled {
        qk_norm: bool,
        attention_bias: bool,
        epsilon_default: Option<&'static str>,
        family: &'static str,
        adapter: &'static str,
    },
}

macro_rules! define_metadata_expansion {
    ($name:ident, $error:ident, $missing:expr) => {
pub(super) fn $name(
    document: &Value,
) -> Result<MetadataRecipe, $error> {
    metadata_expansion_entry(document).ok_or_else(|| {
        $missing
    })
}
    };
}
define_metadata_expansion!(metadata_expansion, ModelError,
    ModelError::Unsupported("source has no bounded metadata expansion contract".into()));
define_metadata_expansion!(metadata_expansion_bounded, SourceQuoteRefusal,
    SourceQuoteRefusal::NoMetadataExpansionContract);

pub(super) fn metadata_expansion_entry(document: &Value) -> Option<MetadataRecipe> {
    let source = document.get("model_type").and_then(Value::as_str);
    SOURCE_MAPPINGS
        .iter()
        .find(|mapping| Some(mapping.model_type) == source)
        .and_then(|mapping| mapping.preflight)
        .and_then(SourcePreflight::metadata)
}

pub(super) struct HybridSource<'a> {
    pub(super) outer_type: &'static str,
    pub(super) outer_architecture: &'static str,
    pub(super) text_type: &'static str,
    pub(super) family: &'static str,
    pub(super) adapter: &'static str,
    pub(super) digest_domain: &'static str,
    pub(super) artifacts: &'a ArtifactLayout<'a>,
}

pub(super) const HYBRID_TEXT: HybridSource<'static> = HybridSource {
    outer_type: "qwen3_5",
    outer_architecture: "Qwen3_5ForConditionalGeneration",
    text_type: "qwen3_5_text",
    family: "qwen3_5_text",
    adapter: "pllm.qwen3_5_text.v1",
    digest_domain: "pllm.qwen3_5_outer_config.v1",
    artifacts: &HYBRID_ARTIFACTS,
};

pub(super) struct FusedDenseSource<'a> {
    pub(super) model_type: &'static str,
    pub(super) family: &'static str,
    pub(super) adapter: &'static str,
    pub(super) digest_domain: &'static str,
    pub(super) artifacts: &'a ArtifactLayout<'a>,
}

const FUSED_DENSE_ARTIFACTS: ArtifactLayout<'static> = ArtifactLayout {
    token_embedding: "model.embed_tokens.weight",
    output_head: "model.embed_tokens.weight",
    final_norm: "model.norm.weight",
    layer_prefix: "model.layers",
    layer_artifacts: &[
        ("input_norm", "input_layernorm.weight"),
        ("attention_qkv", "self_attn.qkv_proj.weight"),
        ("attention_output", "self_attn.o_proj.weight"),
        ("post_attention_norm", "post_attention_layernorm.weight"),
        ("mlp_gate_up", "mlp.gate_up_proj.weight"),
        ("mlp_down", "mlp.down_proj.weight"),
    ],
    global_artifacts: &[],
};

pub(super) const FUSED_DENSE: FusedDenseSource<'static> = FusedDenseSource {
    model_type: "phi3",
    family: "phi4_mini",
    adapter: "pllm.phi4_mini.v1",
    digest_domain: "pllm.phi4_mini_config.v1",
    artifacts: &FUSED_DENSE_ARTIFACTS,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct SharedKvVariant<'a> {
    pub(super) outer_model_type: &'static str,
    pub(super) outer_architecture: &'static str,
    pub(super) text_model_type: &'static str,
    pub(super) family: &'static str,
    pub(super) adapter: &'static str,
    pub(super) digest_domain: &'static str,
    pub(super) source_revision: &'static str,
    pub(super) hidden_size: u64,
    pub(super) vocab_size: u64,
    pub(super) attention_heads: u32,
    pub(super) local_head_dim: u64,
    pub(super) global_head_dim: u64,
    pub(super) sliding_window: u64,
    pub(super) max_positions: u64,
    pub(super) per_layer_input_dim: u64,
    pub(super) sliding_rope_type: &'static str,
    pub(super) sliding_rope_theta: u64,
    pub(super) full_rope_type: &'static str,
    pub(super) full_rope_theta: u64,
    pub(super) full_rotary_fraction: (u64, u64),
    pub(super) intermediate_size: u64,
    pub(super) num_layers: u32,
    pub(super) num_kv_heads: u32,
    pub(super) shared_kv_layers: u32,
    pub(super) full_attention_period: u32,
    pub(super) double_wide_mlp: bool,
    pub(super) artifacts: &'a ArtifactLayout<'a>,
}

const SHARED_KV_ARTIFACTS: ArtifactLayout<'static> = ArtifactLayout {
    token_embedding: "model.language_model.embed_tokens.weight",
    output_head: "model.language_model.embed_tokens.weight",
    final_norm: "model.language_model.norm.weight",
    layer_prefix: "model.language_model.layers",
    layer_artifacts: &[
        ("input_norm", "input_layernorm.weight"),
        ("attention_query", "self_attn.q_proj.weight"),
        ("attention_key", "self_attn.k_proj.weight"),
        ("attention_value", "self_attn.v_proj.weight"),
        ("attention_query_norm", "self_attn.q_norm.weight"),
        ("attention_key_norm", "self_attn.k_norm.weight"),
        ("attention_output", "self_attn.o_proj.weight"),
        ("post_attention_norm", "post_attention_layernorm.weight"),
        ("pre_feedforward_norm", "pre_feedforward_layernorm.weight"),
        ("mlp_gate", "mlp.gate_proj.weight"),
        ("mlp_up", "mlp.up_proj.weight"),
        ("mlp_down", "mlp.down_proj.weight"),
        ("post_feedforward_norm", "post_feedforward_layernorm.weight"),
        ("ple_gate", "per_layer_input_gate.weight"),
        ("ple_projection", "per_layer_projection.weight"),
        ("ple_norm", "post_per_layer_input_norm.weight"),
        ("layer_scalar", "layer_scalar"),
    ],
    global_artifacts: &[
        (
            "ple_token_embedding",
            "model.language_model.embed_tokens_per_layer.weight",
        ),
        (
            "ple_context_projection",
            "model.language_model.per_layer_model_projection.weight",
        ),
        (
            "ple_context_norm",
            "model.language_model.per_layer_projection_norm.weight",
        ),
    ],
};

pub(super) const SHARED_KV_E4B: SharedKvVariant<'static> = SharedKvVariant {
    outer_model_type: "gemma4",
    outer_architecture: "Gemma4ForConditionalGeneration",
    text_model_type: "gemma4_text",
    family: "gemma4_text",
    adapter: "pllm.gemma4_e4b_text.v1",
    digest_domain: "pllm.gemma4_e4b_text_config.v1",
    source_revision: "ee0ef6023621cff504d758262d4e04895a5af4a2",
    hidden_size: 2_560,
    vocab_size: 262_144,
    attention_heads: 8,
    local_head_dim: 256,
    global_head_dim: 512,
    sliding_window: 512,
    max_positions: 131_072,
    per_layer_input_dim: 256,
    sliding_rope_type: "default",
    sliding_rope_theta: 10_000,
    full_rope_type: "proportional",
    full_rope_theta: 1_000_000,
    full_rotary_fraction: (1, 4),
    intermediate_size: 10_240,
    num_layers: 42,
    num_kv_heads: 2,
    shared_kv_layers: 18,
    full_attention_period: 6,
    double_wide_mlp: false,
    artifacts: &SHARED_KV_ARTIFACTS,
};

pub(super) const SHARED_KV_E2B: SharedKvVariant<'static> = SharedKvVariant {
    outer_model_type: "gemma4",
    outer_architecture: "Gemma4ForConditionalGeneration",
    text_model_type: "gemma4_text",
    family: "gemma4_text",
    adapter: "pllm.gemma4_e2b_text.v1",
    digest_domain: "pllm.gemma4_e2b_text_config.v1",
    source_revision: "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
    hidden_size: 1_536,
    vocab_size: 262_144,
    attention_heads: 8,
    local_head_dim: 256,
    global_head_dim: 512,
    sliding_window: 512,
    max_positions: 131_072,
    per_layer_input_dim: 256,
    sliding_rope_type: "default",
    sliding_rope_theta: 10_000,
    full_rope_type: "proportional",
    full_rope_theta: 1_000_000,
    full_rotary_fraction: (1, 4),
    intermediate_size: 6_144,
    num_layers: 35,
    num_kv_heads: 1,
    shared_kv_layers: 20,
    full_attention_period: 5,
    double_wide_mlp: true,
    artifacts: &SHARED_KV_ARTIFACTS,
};

pub(super) const SHARED_KV_VARIANTS: &[SharedKvVariant<'static>] = &[SHARED_KV_E2B, SHARED_KV_E4B];

struct SourceMapping {
    model_type: &'static str,
    semantic_family: &'static str,
    lower: SourceLowering,
    // Same semantic factory; the immutable Value belongs to an already admitted
    // frontend. This is not a parser, source authenticator, or admission permit.
    lower_admitted: Option<AdmittedLowering>,
    preflight: Option<SourcePreflight>,
}

const SOURCE_MAPPING_ENTRIES: &[SourceMapping] = &[
    SourceMapping {
        model_type: "gpt2",
        semantic_family: "gpt2",
        lower: |_, document, workload| {
            absolute_position_decoder::lower_source_json(&document, workload, &ABSOLUTE_POSITION)
        },
        // Its existing preflight eagerly parses/clones the configuration and
        // builds a JSON adapter. Do not enter that factory before reservation.
        lower_admitted: None,
        preflight: Some(SourcePreflight::Metadata(
            &SourcePreflight::Other(absolute_position_decoder::preflight),
            MetadataRecipe { layer_key: "n_layer", operations_per_layer: 25,
                attribute_nodes_per_layer: 480, fixed_operations: 8,
                max_operation_inputs: None, state_collections_per_graph: None,
                max_identifier_bytes: None, representation: None, serialized_census: None },
        )),
    },
    SourceMapping {
        model_type: "qwen2",
        semantic_family: "qwen2",
        lower: lower_dense_qwen2,
        lower_admitted: Some(|document, workload| {
            let config = QwenConfig::deserialize(document)
                .map_err(|error| ModelError::InvalidJson(error.to_string()))?;
            lower_qwen_decoder(&config, workload)
        }),
        // lower_qwen_decoder -> shared lower_graph: final_norm -> LastToken -> OutputHead.
        preflight: Some(SourcePreflight::Metadata(&SourcePreflight::Dense(
            HeadWidth::HiddenPerHead,
            ReadoutContract::LastToken,
        ), MetadataRecipe { layer_key: "num_hidden_layers", operations_per_layer: 28,
            attribute_nodes_per_layer: 352, fixed_operations: 6,
            max_operation_inputs: Some(5), state_collections_per_graph: Some(2),
             max_identifier_bytes: Some(64),
             serialized_census: Some(QwenConfig::serialized_source_census),
             representation: Some(RepresentationRecipe::SharedDenseUnscaled {
                qk_norm: false, attention_bias: true, epsilon_default: None,
                 family: "qwen2", adapter: "pllm.qwen2.v1" }) })),
    },
    SourceMapping {
        model_type: "qwen3",
        semantic_family: "qwen3",
        lower: lower_dense_qwen3,
        lower_admitted: Some(|document, workload| {
            let config = Qwen3Config::deserialize(document)
                .map_err(|error| ModelError::InvalidJson(error.to_string()))?;
            lower_qwen3_decoder(&config, workload)
        }),
        // lower_qwen3_decoder uses the same last-token graph, with Q/K normalization.
        preflight: Some(SourcePreflight::Metadata(&SourcePreflight::Dense(
            HeadWidth::SourceField,
            ReadoutContract::LastToken,
        ), MetadataRecipe { layer_key: "num_hidden_layers", operations_per_layer: 30,
            attribute_nodes_per_layer: 384, fixed_operations: 6,
            max_operation_inputs: Some(5), state_collections_per_graph: Some(2),
             max_identifier_bytes: Some(64),
             serialized_census: Some(Qwen3Config::serialized_source_census),
             representation: Some(RepresentationRecipe::SharedDenseUnscaled {
                qk_norm: true, attention_bias: false, epsilon_default: None,
                family: "qwen3", adapter: "pllm.qwen3.v1" }) })),
    },
    SourceMapping {
        model_type: "llama",
        semantic_family: "llama",
        lower: lower_dense_gated,
        lower_admitted: Some(dense_gated_source::lower_admitted_value),
        // dense_gated_source -> lower_dense_decoder -> the same last-token graph.
        preflight: Some(SourcePreflight::Metadata(&SourcePreflight::Dense(
            HeadWidth::HiddenPerHead,
            ReadoutContract::LastToken,
        ), MetadataRecipe { layer_key: "num_hidden_layers", operations_per_layer: 28,
            attribute_nodes_per_layer: 352, fixed_operations: 6,
            max_operation_inputs: Some(5), state_collections_per_graph: Some(2),
             max_identifier_bytes: Some(64),
             serialized_census: Some(dense_gated_source::serialized_source_census),
             representation: Some(RepresentationRecipe::SharedDenseUnscaled {
                 qk_norm: false, attention_bias: false,
                 epsilon_default: Some(dense_gated_source::DEFAULT_RMS_NORM_EPS),
                family: "llama", adapter: "pllm.dense_gated_decoder.v1" }) })),
    },
    SourceMapping {
        model_type: "gemma4",
        semantic_family: "gemma4_text",
        lower: lower_shared_kv,
        lower_admitted: None,
        preflight: None,
    },
    SourceMapping {
        model_type: "phi3",
        semantic_family: "phi4_mini",
        lower: lower_fused_dense,
        lower_admitted: None,
        preflight: None,
    },
    SourceMapping {
        model_type: "qwen3_5",
        semantic_family: "qwen3_5_text",
        lower: lower_hybrid,
        lower_admitted: None,
        preflight: None,
    },
];

// Production retains the ordinary const registry. Only the private test mount
// needs stable nominal identity, without changing registry/preflight layouts.
#[cfg(not(test))]
const SOURCE_MAPPINGS: &[SourceMapping] = SOURCE_MAPPING_ENTRIES;
#[cfg(test)]
static SOURCE_MAPPINGS: &[SourceMapping] = SOURCE_MAPPING_ENTRIES;

// Deliberately test-only: not a new dispatch, quote, allocation qualification,
// admission permit, or replacement for the existing builder/digest authority.
// Nominal sidecar belongs to the actual Qwen2 registration (second entry), not
// to its label, recipe, or either callback. A copied/shadow entry has no marker.
#[cfg(test)]
static QWEN2_CONSUMED_REGISTRATION: consumed_input::Qwen2Registration =
    consumed_input::Qwen2Registration::REAL;

#[cfg(test)]
#[path = "config_consumed_input_tests.rs"]
mod consumed_input;

pub(super) const ABSOLUTE_POSITION: FusedDenseSource<'static> = FusedDenseSource {
    model_type: "gpt2",
    family: "gpt2",
    adapter: "pllm.absolute_position_decoder.v1",
    digest_domain: "pllm.absolute_position_source_config.v1",
    artifacts: &ArtifactLayout {
        token_embedding: "transformer.wte.weight",
        output_head: "lm_head.weight",
        final_norm: "transformer.ln_f.weight",
        layer_prefix: "transformer.h",
        layer_artifacts: &[
            ("input_norm", "ln_1.weight"),
            ("input_norm_bias", "ln_1.bias"),
            ("post_attention_norm", "ln_2.weight"),
            ("post_attention_norm_bias", "ln_2.bias"),
            ("attention_qkv", "attn.c_attn.weight"),
            ("attention_qkv_bias", "attn.c_attn.bias"),
            ("attention_output", "attn.c_proj.weight"),
            ("attention_output_bias", "attn.c_proj.bias"),
            ("mlp_up", "mlp.c_fc.weight"),
            ("mlp_up_bias", "mlp.c_fc.bias"),
            ("mlp_down", "mlp.c_proj.weight"),
            ("mlp_down_bias", "mlp.c_proj.bias"),
        ],
        global_artifacts: &[
            ("position_embedding", "transformer.wpe.weight"),
            ("final_norm_bias", "transformer.ln_f.bias"),
        ],
    },
};

pub(super) const ABSOLUTE_POSITION_ARCHITECTURE: &str = "GPT2LMHeadModel";

pub(super) fn lower_json(
    bytes: &[u8],
    workload: DecoderWorkload,
    budget: Option<DecoderExpansionBudget>,
) -> Result<DecoderPlan, ModelError> {
    let document: Value = serde_json::from_slice(bytes)
        .map_err(|error| ModelError::InvalidJson(error.to_string()))?;
    let model_type = document
        .get("model_type")
        .and_then(Value::as_str)
        .ok_or_else(|| ModelError::InvalidConfig("model_type must be a string".into()))?;
    let mapping = SOURCE_MAPPINGS
        .iter()
        .find(|mapping| mapping.model_type == model_type)
        .ok_or_else(|| {
            ModelError::Unsupported(format!("model_type {model_type} has no decoder adapter"))
        })?;
    lower_mapped(mapping, bytes, document, workload, budget)
}

fn lower_mapped(
    mapping: &SourceMapping,
    bytes: &[u8],
    document: Value,
    workload: DecoderWorkload,
    budget: Option<DecoderExpansionBudget>,
) -> Result<DecoderPlan, ModelError> {
    if let Some(budget) = budget {
        let preflight = mapping.preflight.ok_or_else(|| {
            ModelError::Unsupported("source has no bounded expansion contract".into())
        })?;
        preflight.check(&document, workload, budget)?;
    }
    let plan = (mapping.lower)(bytes, document, workload)?;
    if plan.model_family != mapping.semantic_family {
        return Err(ModelError::Unsupported(
            "source mapping changed semantic family".into(),
        ));
    }
    Ok(plan)
}

fn lower_dense_qwen2(
    bytes: &[u8],
    _: Value,
    workload: DecoderWorkload,
) -> Result<DecoderPlan, ModelError> {
    lower_qwen_decoder(&QwenConfig::from_json(bytes)?, workload)
}

fn lower_dense_qwen3(
    bytes: &[u8],
    _: Value,
    workload: DecoderWorkload,
) -> Result<DecoderPlan, ModelError> {
    lower_qwen3_decoder(&Qwen3Config::from_json(bytes)?, workload)
}

fn lower_dense_gated(
    bytes: &[u8],
    _: Value,
    workload: DecoderWorkload,
) -> Result<DecoderPlan, ModelError> {
    dense_gated_source::lower_json(bytes, workload)
}

fn lower_shared_kv(
    _: &[u8],
    document: Value,
    workload: DecoderWorkload,
) -> Result<DecoderPlan, ModelError> {
    shared_kv_decoder::lower_source_json(document, workload, SHARED_KV_VARIANTS)
}

fn lower_fused_dense(
    _: &[u8],
    document: Value,
    workload: DecoderWorkload,
) -> Result<DecoderPlan, ModelError> {
    fused_dense_decoder::lower_source_json(&document, workload, &FUSED_DENSE)
}

fn lower_hybrid(
    _: &[u8],
    document: Value,
    workload: DecoderWorkload,
) -> Result<DecoderPlan, ModelError> {
    hybrid_text_decoder::lower_source_json(&document, workload, &HYBRID_TEXT)
}

mod bounded_quote_profile {
    use super::*;
    use crate::source_budget::{quote_layout::*, SourceScalarSummary, SourceScalarSummaryError};
    type J = &'static Value;
    type S = &'static str;
    type M = &'static SourceMapping;
    type MI = std::slice::Iter<'static, SourceMapping>;
    type F = SelectionFailure;
    type R = SourceQuoteRefusal;
    type X = SourceScalarSummaryError;
    type SS = SourceScalarSummary;
    type Eligible = (M, AdmittedLowering, SourcePreflight);
    type Representation = (RepresentationRecipe, HeadWidth, ReadoutContract);

    // Three distinct lexical searches. Static registry backing is NOT an owner.
    const SEARCH: Profile = union([
        b::<(J, S), Option<J>>(), b::<(J,), Option<S>>(),
        b::<(Option<J>,), Option<S>>(),
        b::<(&'static [SourceMapping],), MI>(), v::<MI>(),
        b::<(&'static mut MI,), Option<M>>(),
        closure::<(&'static Option<S>,), (&'static M,), bool>(),
        v::<Option<S>>(), b::<(Option<S>, Option<S>), bool>(), v::<Option<S>>(),
    ]);
    const BASE: Profile = union([
        b::<(SourcePreflight,), SourcePreflight>(),
        v::<&'static SourcePreflight>(), v::<SourcePreflight>(),
    ]);
    const SELECT: Profile = union([
        c::<(J,), Eligible, F>(), map::<F, Eligible, R>(), v::<R>(),
        c::<(SourcePreflight, J, DecoderWorkload, DecoderExpansionBudget), (), R>(),
        b::<(SourcePreflight,), Option<MetadataRecipe>>().times(2),
        b::<(Option<SourcePreflight>,), Option<MetadataRecipe>>().times(2),
        v::<(Option<MetadataRecipe>, SourcePreflight)>(), v::<MetadataRecipe>(),
        v::<HeadWidth>(), v::<ReadoutContract>(),
        b::<(Option<RepresentationRecipe>,), Option<Representation>>(),
        closure::<(&'static HeadWidth, &'static ReadoutContract), (RepresentationRecipe,), Representation>(),
        b::<(Option<MetadataRecipe>,), Option<crate::config_census::CensusCallback>>(),
        closure::<(), (MetadataRecipe,), Option<crate::config_census::CensusCallback>>(),
        v::<M>(), v::<AdmittedLowering>(), v::<SourcePreflight>(),
        v::<Option<Representation>>(), v::<Option<crate::config_census::CensusCallback>>(),
        // eligible_mapping -> eligible_mapping_from, then three fallible fields.
        c::<(J, &'static [SourceMapping]), Eligible, F>(),
        e::<M, F>(), e::<AdmittedLowering, F>(), e::<SourcePreflight, F>(), v::<F>().times(3),
        b::<(SourcePreflight,), SourcePreflight>(),
        v::<M>(), v::<AdmittedLowering>(), v::<SourcePreflight>(),
        // check_bounded: admitted Dense only; no reachable Other callback.
        c::<(J, DecoderWorkload, DecoderExpansionBudget, HeadWidth, ReadoutContract), (), R>(),
        v::<HeadWidth>(), v::<ReadoutContract>(),
        // metadata accessor match/Some construction, body shared by all callers.
        v::<MetadataRecipe>(), v::<Option<MetadataRecipe>>(),
    ]);
    const SCALAR: Profile = union([
        e::<M, X>(), v::<X>(), v::<M>(), v::<(Option<AdmittedLowering>, Option<SourcePreflight>)>(),
        b::<(Option<SourcePreflight>,), Option<SourcePreflight>>(),
        b::<(SourcePreflight,), SourcePreflight>(),
        v::<HeadWidth>(), v::<ReadoutContract>(),
        c::<(J, DecoderWorkload, HeadWidth, ReadoutContract), SS, X>(),
    ]);
    const METADATA: Profile = union([
        // Fixed fourth refusal is inline in the existing closure, no mapper.
        b::<(J,), Option<MetadataRecipe>>(), e::<MetadataRecipe, R>(),
        closure::<(), (), R>(),
        // metadata_expansion_entry's two and_then packets and metadata call.
        b::<(Option<M>,), Option<SourcePreflight>>(),
        closure::<(), (M,), Option<SourcePreflight>>(),
        b::<(Option<SourcePreflight>,), Option<MetadataRecipe>>(),
        b::<(SourcePreflight,), Option<MetadataRecipe>>(),
    ]);
    pub(super) const PROFILE: Profile = union([SEARCH.times(3), SELECT, SCALAR, METADATA, BASE.times(2)]);

    #[cfg(test)]
    #[test]
    fn bounded_mapping_private_owners_base_recursion_and_fixed_mapper_are_nominal() {
        use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
        // One recursive B packet plus the two distinct branch bindings; the
        // actual registry test freezes exactly two activations, not a guessed
        // sizeof(SourceMapping) multiplier or a runtime depth measurement.
        let base = 2 * size_of::<(SourcePreflight,)>() + 4 * size_of::<SourcePreflight>()
            + 4 * size_of::<&SourcePreflight>() + 4 * size_of::<SourcePreflight>();
        assert_eq!(BASE.bytes, base);
        assert_eq!(PROFILE.bytes, 3 * SEARCH.bytes + SELECT.bytes + SCALAR.bytes + METADATA.bytes + 2 * base);
        for size in [size_of::<SourcePreflight>(), size_of::<MetadataRecipe>(),
            size_of::<RepresentationRecipe>(), size_of::<Option<crate::config_census::CensusCallback>>(),
            size_of::<Result<Eligible, R>>(), size_of::<ControlFlow<Result<Infallible, R>, Eligible>>(),
            size_of::<MI>(), size_of::<(&Option<S>,)>()] { assert!(PROFILE.max >= size); }
        let source = serde_json::json!({});
        let failure = eligible_mapping(&source).err().unwrap();
        assert_eq!(failure.into_bounded_refusal(), R::NoAdmittedFactory);
    }
}

pub const SOURCE_MAPPING_QUOTE_CONTROL_BYTES: usize = bounded_quote_profile::PROFILE.bytes;
pub const SOURCE_MAPPING_QUOTE_LAYOUT_MAX: usize = bounded_quote_profile::PROFILE.max;

#[cfg(test)]
pub(crate) fn independent_quote_capacity() -> (usize, usize) {
    independent_capacity::reconstruct()
}

#[cfg(test)]
mod independent_capacity {
    use super::*;
    use crate::{quote_capacity_test_math::Inventory, source_budget::{SourceScalarSummary, SourceScalarSummaryError}};
    type Dom = &'static Value;
    type Text = &'static str;
    type Entry = &'static SourceMapping;
    type SearchIter = std::slice::Iter<'static, SourceMapping>;
    type Eligible = (Entry, AdmittedLowering, SourcePreflight);
    type Representation = (RepresentationRecipe, HeadWidth, ReadoutContract);

    pub(super) fn reconstruct() -> (usize, usize) {
        let mut out = Inventory::default();
        // eligible_mapping_from, dense_scalar_summary, metadata_expansion_entry
        // each own get/as_str, iter/find, predicate capture and source Option.
        // No runtime registry clone or owned SourceMapping is materialized.
        for _ in 0..3 {
            out.plain::<(Dom, Text), Option<Dom>>(1); out.plain::<(Dom,), Option<Text>>(1);
            out.plain::<(Option<Dom>,), Option<Text>>(1);
            out.plain::<(&'static [SourceMapping],), SearchIter>(1); out.value::<SearchIter>(1);
            out.plain::<(&'static mut SearchIter,), Option<Entry>>(1);
            out.closure::<(&'static Option<Text>,), (&'static Entry,), bool>(1);
            out.value::<Option<Text>>(2); // source resident and constructed Some(model_type)
            out.plain::<(Option<Text>, Option<Text>), bool>(1);
        }
        // Selection's fixed failure mapper and reached Dense check.
        out.call::<(Dom,), Eligible, SelectionFailure>(1);
        out.mapped::<SelectionFailure, Eligible, SourceQuoteRefusal>(1); out.value::<SourceQuoteRefusal>(1);
        out.call::<(SourcePreflight, Dom, DecoderWorkload, DecoderExpansionBudget), (), SourceQuoteRefusal>(1);
        // Two metadata extractions; representation map's actual member captures;
        // serialized-census and_then carries a function pointer, never calls it.
        out.plain::<(SourcePreflight,), Option<MetadataRecipe>>(2);
        out.plain::<(Option<SourcePreflight>,), Option<MetadataRecipe>>(2);
        out.value::<(Option<MetadataRecipe>, SourcePreflight)>(1); out.value::<MetadataRecipe>(1);
        out.value::<HeadWidth>(1); out.value::<ReadoutContract>(1);
        out.plain::<(Option<RepresentationRecipe>,), Option<Representation>>(1);
        out.closure::<(&'static HeadWidth, &'static ReadoutContract), (RepresentationRecipe,), Representation>(1);
        out.plain::<(Option<MetadataRecipe>,), Option<crate::config_census::CensusCallback>>(1);
        out.closure::<(), (MetadataRecipe,), Option<crate::config_census::CensusCallback>>(1);
        out.value::<Entry>(1); out.value::<AdmittedLowering>(1); out.value::<SourcePreflight>(1);
        out.value::<Option<Representation>>(1); out.value::<Option<crate::config_census::CensusCallback>>(1);
        // eligible_mapping forwards once; search result, lowerer and preflight
        // have three separate fixed error endpoints and three resident bindings.
        out.call::<(Dom, &'static [SourceMapping]), Eligible, SelectionFailure>(1);
        out.returned::<Entry, SelectionFailure>(1); out.returned::<AdmittedLowering, SelectionFailure>(1);
        out.returned::<SourcePreflight, SelectionFailure>(1); out.value::<SelectionFailure>(3);
        out.plain::<(SourcePreflight,), SourcePreflight>(1);
        out.value::<Entry>(1); out.value::<AdmittedLowering>(1); out.value::<SourcePreflight>(1);
        // check_bounded reaches only Dense; metadata accessor's pattern/Some.
        out.call::<(Dom, DecoderWorkload, DecoderExpansionBudget, HeadWidth, ReadoutContract), (), SourceQuoteRefusal>(1);
        out.value::<HeadWidth>(1); out.value::<ReadoutContract>(1);
        out.value::<MetadataRecipe>(1); out.value::<Option<MetadataRecipe>>(1);
        // Scalar selection has its own search-result endpoint, copied match
        // tuple, Option map/base call and dense scalar query.
        out.returned::<Entry, SourceScalarSummaryError>(1); out.value::<SourceScalarSummaryError>(1);
        out.value::<Entry>(1); out.value::<(Option<AdmittedLowering>, Option<SourcePreflight>)>(1);
        out.plain::<(Option<SourcePreflight>,), Option<SourcePreflight>>(1);
        out.plain::<(SourcePreflight,), SourcePreflight>(1);
        out.value::<HeadWidth>(1); out.value::<ReadoutContract>(1);
        out.call::<(Dom, DecoderWorkload, HeadWidth, ReadoutContract), SourceScalarSummary, SourceScalarSummaryError>(1);
        // metadata_expansion_bounded's fourth refusal is inline, not a mapper.
        // Entry lookup's two and_then stages retain their distinct real types.
        out.plain::<(Dom,), Option<MetadataRecipe>>(1); out.returned::<MetadataRecipe, SourceQuoteRefusal>(1);
        out.closure::<(), (), SourceQuoteRefusal>(1);
        out.plain::<(Option<Entry>,), Option<SourcePreflight>>(1);
        out.closure::<(), (Entry,), Option<SourcePreflight>>(1);
        out.plain::<(Option<SourcePreflight>,), Option<MetadataRecipe>>(1);
        out.plain::<(SourcePreflight,), Option<MetadataRecipe>>(1);
        // Two simultaneous base frames: recursive edge plus the two alternative
        // branch bindings, not two copies of static metadata/registry backing.
        for _ in 0..2 {
            out.plain::<(SourcePreflight,), SourcePreflight>(1);
            out.value::<&'static SourcePreflight>(1); out.value::<SourcePreflight>(1);
        }
        out.totals()
    }

    #[test]
    fn bounded_mapping_every_site_bytes_and_private_nominal_max_independent() {
        assert_eq!(reconstruct(), (SOURCE_MAPPING_QUOTE_CONTROL_BYTES, SOURCE_MAPPING_QUOTE_LAYOUT_MAX));
    }
}

#[cfg(test)]
#[path = "source_fixed_preflight_tests.rs"]
mod source_fixed_preflight_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::path::Path;

    #[test]
    fn admitted_dense_request_recipe_bounds_both_modes_bias_qk_norm_and_multidigit_layers() {
        let budget = DecoderExpansionBudget { max_layers: 16, max_feature_width: 128,
            max_attention_heads: 8, max_vocabulary: 128, max_tensor_elements: 32768 };
        let workload = DecoderWorkload { batch: 1, max_input_tokens: 2, max_new_tokens: 2 };
        for family in ["qwen2", "qwen3", "llama"] {
            for layers in [1, 12] {
                for tied in [false, true] {
                    for bias in [false, true] {
                        let source = json!({"model_type":family,"num_hidden_layers":layers,
                            "hidden_size":4,"intermediate_size":8,"num_attention_heads":2,
                            "num_key_value_heads":1,"head_dim":2,"vocab_size":7,
                            "max_position_embeddings":16,"hidden_act":"silu","rms_norm_eps":0.000001,
                            "rope_theta":10000,"tie_word_embeddings":tied,"attention_bias":bias,
                            "attention_dropout":0.0,"use_sliding_window":false,"use_cache":true,
                            "max_window_layers":layers});
                        let bytes = serde_json::to_vec(&source).unwrap();
                        let quote = crate::ConfigLowererQuote::new(&source, workload, budget,
                            crate::ConfigLowererLimits { max_operations_per_phase: 1024,
                                max_string_bytes: 1024, max_attribute_nodes: 32768,
                                max_retained_strings: 1 << 20, max_factory_bytes: 64 << 20 }).unwrap();
                        if bias && matches!(family, "qwen3" | "llama") {
                            assert!(matches!(quote.construct(), Err(ModelError::Unsupported(_))));
                            assert!(matches!(lower_json(&bytes, workload, None),
                                Err(ModelError::Unsupported(_))));
                            continue;
                        }
                        let bounds = quote.metadata();
                        let plan = quote.construct().unwrap();
                        let ordinary = lower_json(&bytes, workload, None).unwrap();
                        assert_eq!(plan, ordinary);
                        assert_eq!(plan.digest(), ordinary.digest());
                        assert_eq!(bounds.max_identifier_bytes, 64);
                        assert_eq!(bounds.input_references_per_phase,
                            Some(5 * bounds.operations_per_phase));
                        assert_eq!(bounds.state_records_per_phase, Some(4 * layers as usize));
                        for graph in [&plan.prefill, &plan.decode] {
                            assert!(graph.operations.len() <= bounds.operations_per_phase);
                            assert!(graph.state_inputs.len() + graph.state_outputs.len()
                                <= bounds.state_records_per_phase.unwrap());
                            let refs: usize = graph.operations.iter().map(|op| op.inputs.len()).sum();
                            assert!(refs <= bounds.input_references_per_phase.unwrap());
                            for op in &graph.operations {
                                assert!(op.id.len() <= 64 && op.inputs.len() <= 5);
                                assert!(op.inputs.iter().all(|id| id.len() <= 64));
                            }
                            assert!(graph.state_inputs.iter().chain(&graph.state_outputs).all(|s| s.id.len() <= 64));
                            for layer in 0..layers {
                                for projection in ["q", "k", "v"] {
                                    let id = format!("layer.{layer}.{projection}_linear");
                                    let op = graph.operations.iter().find(|op| op.id == id).unwrap();
                                    assert_eq!(op.operator, crate::ModelOperator::Linear);
                                    if family == "qwen2" {
                                        let expected = format!("model.layers.{layer}.self_attn.{projection}_proj.bias");
                                        assert_eq!(op.attributes.get("bias").and_then(Value::as_str),
                                            Some(expected.as_str()));
                                    } else {
                                        assert!(op.attributes.get("bias").is_some_and(Value::is_null));
                                    }
                                }
                            }
                            let norms: Vec<_> = graph.operations.iter().filter(|op|
                                op.id.ends_with(".q_norm") || op.id.ends_with(".k_norm")).collect();
                            assert_eq!(norms.len(), if family == "qwen3" { 2 * layers as usize } else { 0 });
                            assert!(norms.iter().all(|op| op.operator == crate::ModelOperator::RmsNorm));
                        }
                        assert!(plan.decode.operations.iter().any(|op| op.inputs.len() == 5));
                    }
                }
            }
        }
    }

    #[test]
    fn eager_gpt_recipe_has_no_request_scalar_proof_or_admitted_factory() {
        let source = json!({"model_type":"gpt2","n_layer":1,"n_embd":4,"n_head":2,
            "n_inner":8,"n_positions":8,"vocab_size":7});
        let recipe = metadata_expansion_entry(&source).unwrap();
        assert!(recipe.max_operation_inputs.is_none());
        assert!(recipe.state_collections_per_graph.is_none());
        assert!(recipe.max_identifier_bytes.is_none());
        assert!(recipe.representation.is_none());
        let budget = DecoderExpansionBudget { max_layers: 8, max_feature_width: 128,
            max_attention_heads: 8, max_vocabulary: 128, max_tensor_elements: 32768 };
        assert!(admitted_lowerer(&source,
            DecoderWorkload { batch: 1, max_input_tokens: 2, max_new_tokens: 2 }, budget).is_err());
    }

    #[test]
    fn metadata_recipe_counts_cover_valid_registered_views_without_changing_identity() {
        let budget = DecoderExpansionBudget {
            max_layers: 1024,
            max_feature_width: 32768,
            max_attention_heads: 32768,
            max_vocabulary: 32768,
            max_tensor_elements: 32768,
        };
        let workload = DecoderWorkload {
            batch: 1,
            max_input_tokens: 2,
            max_new_tokens: 2,
        };
        for family in ["gpt2", "qwen2", "qwen3", "llama"] {
            for layers in [1, 2, 3] {
                let source = if family == "gpt2" {
                    json!({"model_type":family,"n_layer":layers,"n_embd":4,"n_head":2,
                        "n_inner":8,"n_positions":8,"vocab_size":7})
                } else {
                    json!({"model_type":family,"num_hidden_layers":layers,"hidden_size":4,
                        "intermediate_size":8,"num_attention_heads":2,"num_key_value_heads":1,
                        "head_dim":2,"vocab_size":7,"max_position_embeddings":8,
                        "hidden_act":"silu","rms_norm_eps":0.000001,"rope_theta":10000,
                        "tie_word_embeddings":true,"attention_bias":false,"attention_dropout":0.0,
                        "use_sliding_window":false,"use_cache":true,"max_window_layers":layers})
                };
                let estimate = budget
                    .preflight_metadata(&source, workload, 1024, 1024, 32768, 1 << 20)
                    .unwrap();
                let bytes = serde_json::to_vec(&source).unwrap();
                let plain = lower_json(&bytes, workload, None).unwrap();
                let bounded = lower_json(&bytes, workload, Some(budget)).unwrap();
                assert_eq!(plain, bounded);
                assert_eq!(plain.digest(), bounded.digest());
                // Independent byte frontend still invokes the original source
                // factories. The opt-in frontend must not serialize a plan, use
                // its digest as provenance, or replace any numeric recipe.
                let mapping = SOURCE_MAPPINGS
                    .iter()
                    .find(|m| m.model_type == family)
                    .unwrap();
                if mapping.lower_admitted.is_some() {
                    let lower = admitted_lowerer(&source, workload, budget).unwrap();
                    let from_value = lower(&source, workload).unwrap();
                    assert_eq!(plain, from_value);
                    assert_eq!(plain.digest(), from_value.digest());
                } else {
                    assert!(admitted_lowerer(&source, workload, budget).is_err());
                }
                assert_eq!(
                    plain.prefill.operations.len(),
                    estimate.operations_per_phase,
                    "{family}"
                );
                assert_eq!(
                    plain.decode.operations.len(),
                    estimate.operations_per_phase,
                    "{family}"
                );
                assert_eq!(plain.prefill.state_outputs.len(), estimate.states_per_phase);
                fn nodes(v: &Value) -> usize {
                    1 + match v {
                        Value::Array(a) => a.iter().map(nodes).sum::<usize>(),
                        Value::Object(m) => m.values().map(nodes).sum::<usize>(),
                        _ => 0,
                    }
                }
                let actual: usize = [&plain.prefill, &plain.decode]
                    .into_iter()
                    .flat_map(|g| &g.operations)
                    .map(|op| nodes(&op.attributes))
                    .sum();
                assert!(
                    actual <= estimate.attribute_nodes,
                    "{family}: {actual} > {}",
                    estimate.attribute_nodes
                );
            }
        }
    }

    fn lowering_sentinel(
        _: &[u8],
        _: Value,
        _: DecoderWorkload,
    ) -> Result<DecoderPlan, ModelError> {
        Err(ModelError::Unsupported("graph lowering reached".into()))
    }

    #[test]
    fn expansion_admission_precedes_the_graph_lowering_callback() {
        let mapping = SourceMapping {
            model_type: "sentinel",
            semantic_family: "sentinel",
            lower: lowering_sentinel,
            lower_admitted: None,
            preflight: Some(SourcePreflight::Dense(
                HeadWidth::SourceField,
                ReadoutContract::FullPrefix,
            )),
        };
        let budget = DecoderExpansionBudget {
            max_layers: 16,
            max_feature_width: 256,
            max_attention_heads: 256,
            max_vocabulary: 256,
            max_tensor_elements: 1 << 18,
        };
        let workload = DecoderWorkload {
            batch: 1,
            max_input_tokens: 3,
            max_new_tokens: 2,
        };
        let source = json!({
            "num_hidden_layers": 2, "hidden_size": 8, "intermediate_size": 16,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 32,
            "head_dim": 4
        });
        for (field, value) in [
            ("num_hidden_layers", u32::MAX as u64),
            ("hidden_size", u64::MAX),
            ("intermediate_size", u64::MAX),
            ("num_attention_heads", u32::MAX as u64),
            ("num_key_value_heads", u32::MAX as u64),
            ("head_dim", u64::MAX),
            ("head_dim", 256), // Each dimension fits; the projection does not.
            ("vocab_size", u64::MAX),
            ("num_hidden_layers", 0),
        ] {
            let mut changed = source.clone();
            changed[field] = json!(value);
            let error = lower_mapped(&mapping, b"", changed, workload, Some(budget)).unwrap_err();
            assert!(
                error.to_string().contains("source expansion budget"),
                "{field}: {error}"
            );
        }
        for workload in [
            DecoderWorkload {
                max_input_tokens: u64::MAX,
                ..workload
            },
            DecoderWorkload {
                batch: 1 << 18,
                ..workload
            },
            DecoderWorkload {
                batch: 0,
                ..workload
            },
        ] {
            let error =
                lower_mapped(&mapping, b"", source.clone(), workload, Some(budget)).unwrap_err();
            assert!(error.to_string().contains("source expansion budget"));
        }
        let error =
            lower_mapped(&mapping, b"", source.clone(), workload, Some(budget)).unwrap_err();
        assert!(error.to_string().contains("graph lowering reached"));
        let missing = SourceMapping {
            preflight: None,
            ..mapping
        };
        let error = lower_mapped(&missing, b"", source, workload, Some(budget)).unwrap_err();
        assert!(error.to_string().contains("no bounded expansion contract"));
    }

    #[test]
    fn expansion_prices_resolved_heads_and_complete_projection_shapes() {
        for (family, head_dim, input, outputs) in [
            ("qwen2", 1, 1, 128), // Ignored source field cannot underprice native-width KV.
            ("qwen3", 128, 2, 1), // Query projection is wider than hidden/KV activations.
        ] {
            let source = json!({
                "model_type": family, "num_hidden_layers": 1, "hidden_size": 8,
                "intermediate_size": 16, "num_attention_heads": 2,
                "num_key_value_heads": 1, "vocab_size": 32, "head_dim": head_dim,
                "max_position_embeddings": 256, "hidden_act": "silu",
                "rms_norm_eps": 0.000001, "rope_theta": 10000,
                "tie_word_embeddings": true, "attention_bias": false,
                "attention_dropout": 0.0, "rope_scaling": null, "sliding_window": null,
                "use_sliding_window": false, "use_cache": true, "max_window_layers": 1
            });
            let workload = DecoderWorkload {
                batch: 1,
                max_input_tokens: input,
                max_new_tokens: outputs,
            };
            let budget = DecoderExpansionBudget {
                max_layers: 16,
                max_feature_width: 256,
                max_attention_heads: 256,
                max_vocabulary: 256,
                max_tensor_elements: 256,
            };
            let registered = SOURCE_MAPPINGS
                .iter()
                .find(|mapping| mapping.model_type == family)
                .unwrap();
            let sentinel = SourceMapping {
                lower: lowering_sentinel,
                ..*registered
            };
            let error =
                lower_mapped(&sentinel, b"", source.clone(), workload, Some(budget)).unwrap_err();
            assert!(error.to_string().contains("source expansion budget"));
            let admitted = DecoderExpansionBudget {
                max_tensor_elements: 512,
                ..budget
            };
            let error =
                lower_mapped(&sentinel, b"", source.clone(), workload, Some(admitted)).unwrap_err();
            assert!(error.to_string().contains("graph lowering reached"));
            let bytes = serde_json::to_vec(&source).unwrap();
            let plan = lower_json(&bytes, workload, Some(admitted)).unwrap();
            assert_eq!(plan, lower_json(&bytes, workload, None).unwrap());
            let mut largest = 0;
            for graph in [&plan.prefill, &plan.decode] {
                for shape in graph
                    .operations
                    .iter()
                    .map(|op| &op.output_shape)
                    .chain(graph.state_inputs.iter().map(|state| &state.shape))
                    .chain(graph.state_outputs.iter().map(|state| &state.shape))
                {
                    largest = largest.max(shape.iter().product::<u64>());
                }
            }
            assert_eq!(largest, 512, "{family}");
        }
    }

    #[test]
    fn executable_decoder_modules_are_named_and_bound_by_architecture() {
        let source_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for module in [
            "absolute_position_decoder.rs",
            "hybrid_text_decoder.rs",
            "fused_dense_decoder.rs",
            "shared_kv_decoder.rs",
        ] {
            let contents = fs::read_to_string(source_dir.join(module)).unwrap();
            let implementation = contents.split("#[cfg(test)]").next().unwrap();
            for source_label in ["qwen", "gemma", "phi4", "gpt2", "GPT2"] {
                assert!(
                    !implementation.contains(source_label),
                    "{module} places source identity {source_label:?} in executable graph code"
                );
            }
            for raw_path in ["model.layers.", "model.language_model.layers."] {
                assert!(
                    !implementation.contains(raw_path),
                    "{module} embeds source-specific checkpoint path {raw_path:?}"
                );
            }
        }
        for former_module in ["qwen35.rs", "phi4.rs", "gemma4.rs"] {
            assert!(
                !source_dir.join(former_module).exists(),
                "new source formats must use declarative mappings, not family-named graph files"
            );
        }
    }
}
