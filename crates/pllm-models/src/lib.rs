//! Model configuration validation and model-aware semantic lowering.

pub mod bounded_canonical;
pub mod checkpoint_requirements;
pub mod cache;
pub mod source_work;
pub mod forward_plan;
pub mod forward_resources;
pub use forward_resources::{ForwardLimits, ForwardResourceQuote, ForwardNumericalSummary,
    ForwardPreflight, preflight_forward_value, default_forward_limits, forward_limits_for_memory,
    lower_forward_model_with_limits, lower_forward_model_value_with_limits, parse_forward_source_json};
pub use forward_plan::parse_bounded_source_json;
mod encoder_blocks;
pub use forward_plan::{
    lower_forward_model, lower_forward_model_value, forward_checkpoint_requirements,
    forward_checkpoint_requirements_with_limits,
    ForwardPlan, ForwardDimension, ForwardDType, ForwardTensorSpec, ForwardOperation,
    ForwardOutput, ForwardRequirement, FORWARD_PLAN_SCHEMA_VERSION,
};

#[cfg(test)]
mod checkpoint_requirements_tests;

use pllm_types::{canonical_digest, Digest};
use serde::{de, Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

#[macro_use]
mod config_schema;
mod config_census;

// One closed schema set, in source-role order. Defaults name existing functions
// at the eventual struct invocation site; no default values live in this data.
config_schema! {
    $;
    emit EMIT_QWEN2_CONFIG; derives eq_config; struct pub QwenConfig;
    field_ids QwenConfigField;
    defaults {}
    fields {
        pub model_type: required(Text);
        pub hidden_size: required(U64);
        pub intermediate_size: required(U64);
        pub num_hidden_layers: required(U32);
        pub num_attention_heads: required(U32);
        pub num_key_value_heads: required(U32);
        pub vocab_size: required(U64);
        pub max_position_embeddings: required(U64);
        pub hidden_act: required(Text);
        pub rms_norm_eps: required(Decimal);
        pub rope_theta: required(Integral);
        pub tie_word_embeddings: required(Bool);
        pub sliding_window: optional(U64, explicit, skip_none);
        pub use_sliding_window: optional(Bool, explicit, skip_none);
    }
    emit EMIT_QWEN3_CONFIG; derives eq_config; struct Qwen3Config;
    field_ids Qwen3ConfigField;
    defaults {}
    fields {
        model_type: required(Text);
        hidden_size: required(U64);
        intermediate_size: required(U64);
        num_hidden_layers: required(U32);
        num_attention_heads: required(U32);
        num_key_value_heads: required(U32);
        vocab_size: required(U64);
        max_position_embeddings: required(U64);
        head_dim: required(U64);
        hidden_act: required(Text);
        rms_norm_eps: required(Decimal);
        rope_theta: required(Integral);
        tie_word_embeddings: required(Bool);
        attention_bias: required(Bool);
        attention_dropout: required(Decimal);
        rope_scaling: optional(Json, implicit, keep);
        sliding_window: optional(U64, implicit, keep);
        use_sliding_window: required(Bool);
        use_cache: required(Bool);
        max_window_layers: required(U32);
        // Earlier dense Qwen3 releases omit this field and declare full attention
        // through the sliding-window knobs above instead.
        layer_types: optional(StringList, implicit, keep);
    }
    emit EMIT_LLAMA_CONFIG; derives config; struct SourceConfig;
    field_ids SourceConfigField;
    defaults {
        default_hidden_act => "default_hidden_act": Text = existing(crate::dense_gated_source::DEFAULT_HIDDEN_ACT);
        default_rms_norm_eps => "default_rms_norm_eps": Decimal = existing(crate::dense_gated_source::DEFAULT_RMS_NORM_EPS);
        default_rope_theta => "default_rope_theta": Integral = existing(crate::dense_gated_source::default_rope_theta());
    }
    fields {
        model_type: required(Text);
        hidden_size: required(U64);
        intermediate_size: required(U64);
        num_hidden_layers: required(U32);
        num_attention_heads: required(U32);
        num_key_value_heads: optional(U32, explicit, keep);
        vocab_size: required(U64);
        max_position_embeddings: required(U64);
        hidden_act: named(default_hidden_act);
        rms_norm_eps: named(default_rms_norm_eps);
        rope_theta: named(default_rope_theta);
        tie_word_embeddings: default(Bool);
        head_dim: optional(U64, explicit, keep);
        attention_bias: default(Bool);
        mlp_bias: default(Bool);
        attention_dropout: default(F64);
        rope_scaling: optional(Json, explicit, keep);
        sliding_window: optional(U64, explicit, keep);
        use_cache: optional(Bool, explicit, keep);
        pretraining_tp: optional(U32, explicit, keep);
    }
}

mod absolute_position_decoder;
mod transformer_blocks;
// Shared descriptive contracts only: no graph/source/placement authority.
pub use transformer_blocks::{
    embedding as describe_embedding, centered_affine_layer_norm as is_centered_affine_layer_norm,
    parse_positive_f32, Embedding, EmbeddingDomain, EmbeddingError,
    key_padding_attention_mask as is_key_padding_attention_mask,
    exact_fp32_gelu as is_exact_fp32_gelu, fp32_tanh as is_fp32_tanh,
};
mod dense_gated_source;
mod fused_dense_decoder;
mod hybrid_text_decoder;
mod rotary_scale;
pub use rotary_scale::is_float32_wavelength_rotary;
mod shared_kv_decoder;
mod source_budget;
mod source_mappings;

pub use source_budget::{
    source_scalar_summary, ConfigLowererLimits, ConfigLowererQuote, DecoderExpansionBudget,
    SourcePhaseRepresentationCounts, SourceQuoteRefusal, SourceScalarSummary, SourceScalarSummaryError,
    SOURCE_SCALAR_SUMMARY_WORK,
};
pub use source_work::{bootstrap_bounded, quote_bounded, quote_request_bounded, BoundedSourceWorkError};
pub use source_budget::{SOURCE_BUDGET_QUOTE_CONTROL_BYTES, SOURCE_BUDGET_QUOTE_LAYOUT_MAX};
pub use source_mappings::{SOURCE_MAPPING_QUOTE_CONTROL_BYTES, SOURCE_MAPPING_QUOTE_LAYOUT_MAX};
pub use source_work::{SOURCE_WORK_QUOTE_CONTROL_BYTES, SOURCE_WORK_QUOTE_LAYOUT_MAX};

/// Inactive, additive exposed-control union. Universal 18-frame refusal bounds
/// are enforced by the existing visitors. No runtime layout query, payer,
/// constructor funding, selected-fit proof, or whole-Geometry certificate.
pub const MODELS_QUOTE_CONTROL_BYTES: usize = source_budget::quote_layout::add(
    source_budget::quote_layout::add(SOURCE_BUDGET_QUOTE_CONTROL_BYTES, SOURCE_MAPPING_QUOTE_CONTROL_BYTES),
    source_budget::quote_layout::add(SOURCE_WORK_QUOTE_CONTROL_BYTES, owned_backing::SOURCE_BACKING_QUOTE_CONTROL_BYTES),
);
pub const MODELS_QUOTE_LAYOUT_MAX: usize = source_budget::quote_layout::maximum(
    source_budget::quote_layout::maximum(SOURCE_BUDGET_QUOTE_LAYOUT_MAX, SOURCE_MAPPING_QUOTE_LAYOUT_MAX),
    source_budget::quote_layout::maximum(SOURCE_WORK_QUOTE_LAYOUT_MAX, owned_backing::SOURCE_BACKING_QUOTE_LAYOUT_MAX),
);

// Independent test arithmetic only. No production profile, row, subtotal, or
// pricing helper is read here. Owners supply their own source-site census.
#[cfg(test)]
pub(crate) mod quote_capacity_test_math {
    use std::{convert::Infallible, mem::size_of, ops::ControlFlow};

    #[derive(Default)]
    pub(crate) struct Inventory { bytes: usize, largest: usize }
    impl Inventory {
        fn charge(&mut self, copies: usize, sizes: &[usize]) {
            for &size in sizes {
                self.bytes = self.bytes.checked_add(copies.checked_mul(size).unwrap()).unwrap();
                self.largest = self.largest.max(size);
            }
        }
        pub(crate) fn nominal<T>(&mut self) { self.largest = self.largest.max(size_of::<T>()); }
        pub(crate) fn arguments<T>(&mut self, sites: usize) { self.charge(2 * sites, &[size_of::<T>()]); }
        pub(crate) fn value<T>(&mut self, sites: usize) { self.charge(4 * sites, &[size_of::<T>()]); }
        pub(crate) fn returned<T, Error>(&mut self, sites: usize) {
            self.charge(4 * sites, &[
                size_of::<T>(), size_of::<Option<T>>(), size_of::<Result<T, Error>>(),
                size_of::<ControlFlow<Result<Infallible, Error>, T>>(),
                size_of::<Result<Infallible, Error>>(),
            ]);
        }
        pub(crate) fn plain<Args, Out>(&mut self, sites: usize) {
            self.arguments::<Args>(sites); self.value::<Out>(sites);
        }
        pub(crate) fn call<Args, Out, Error>(&mut self, sites: usize) {
            self.arguments::<Args>(sites); self.returned::<Out, Error>(sites);
        }
        pub(crate) fn mapped<Input, Out, Error>(&mut self, sites: usize) {
            self.arguments::<(Input,)>(sites); self.returned::<Out, Error>(sites);
        }
        pub(crate) fn closure<Capture, Args, Out>(&mut self, sites: usize) {
            self.value::<Capture>(sites); self.arguments::<Args>(sites); self.value::<Out>(sites);
        }
        pub(crate) fn result_closure<Capture, Args, Out, Error>(&mut self, sites: usize) {
            self.value::<Capture>(sites); self.arguments::<Args>(sites); self.returned::<Out, Error>(sites);
        }
        pub(crate) fn option_residual<T>(&mut self, sites: usize) {
            self.value::<ControlFlow<Option<Infallible>, T>>(sites);
            self.value::<Option<Infallible>>(sites);
        }
        pub(crate) fn repeated(&mut self, other: Self, frames: usize) {
            self.bytes = self.bytes.checked_add(other.bytes.checked_mul(frames).unwrap()).unwrap();
            self.largest = self.largest.max(other.largest);
        }
        pub(crate) fn totals(&self) -> (usize, usize) { (self.bytes, self.largest) }
    }
}

pub const DECODER_PLAN_SCHEMA_VERSION: &str = "pllm.decoder_plan.v1";

EMIT_QWEN2_CONFIG!();

impl QwenConfig {
    pub fn from_json(bytes: &[u8]) -> Result<Self, ModelError> {
        serde_json::from_slice(bytes).map_err(|error| ModelError::InvalidJson(error.to_string()))
    }

    pub fn validate(&self) -> Result<(), ModelError> {
        if self.model_type != "qwen2" {
            return Err(ModelError::Unsupported(format!(
                "model_type {} is not qwen2",
                self.model_type
            )));
        }
        if self.hidden_act != "silu" {
            return Err(ModelError::Unsupported(format!(
                "hidden_act {} is not silu",
                self.hidden_act
            )));
        }
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.vocab_size == 0
            || self.max_position_embeddings == 0
        {
            return Err(ModelError::InvalidConfig(
                "Qwen dimensions must be nonzero".into(),
            ));
        }
        if self.hidden_size % u64::from(self.num_attention_heads) != 0 {
            return Err(ModelError::InvalidConfig(
                "hidden_size must be divisible by num_attention_heads".into(),
            ));
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(ModelError::InvalidConfig(
                "num_attention_heads must be divisible by num_key_value_heads".into(),
            ));
        }
        let epsilon = self.rms_norm_eps.parse::<f64>().map_err(|_| {
            ModelError::InvalidConfig("rms_norm_eps must be a positive finite decimal".into())
        })?;
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(ModelError::InvalidConfig(
                "rms_norm_eps must be a positive finite decimal".into(),
            ));
        }
        if self.sliding_window == Some(0) {
            return Err(ModelError::InvalidConfig(
                "sliding_window must be positive when declared".into(),
            ));
        }
        if self.use_sliding_window == Some(true) {
            return Err(ModelError::Unsupported(
                "sliding-window attention requires a semantic window operator".into(),
            ));
        }
        Ok(())
    }

    pub fn head_dim(&self) -> u64 {
        self.hidden_size / u64::from(self.num_attention_heads)
    }
}

EMIT_QWEN3_CONFIG!();

impl Qwen3Config {
    fn from_json(bytes: &[u8]) -> Result<Self, ModelError> {
        serde_json::from_slice(bytes).map_err(|error| ModelError::InvalidJson(error.to_string()))
    }

    fn validate(&self) -> Result<(), ModelError> {
        if self.model_type != "qwen3" {
            return Err(ModelError::Unsupported(format!(
                "model_type {} is not qwen3",
                self.model_type
            )));
        }
        if self.hidden_act != "silu" {
            return Err(ModelError::Unsupported(format!(
                "hidden_act {} is not silu",
                self.hidden_act
            )));
        }
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.vocab_size == 0
            || self.max_position_embeddings == 0
            || self.head_dim == 0
        {
            return Err(ModelError::InvalidConfig(
                "Qwen3 dimensions must be nonzero".into(),
            ));
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(ModelError::InvalidConfig(
                "num_attention_heads must be divisible by num_key_value_heads".into(),
            ));
        }
        positive_decimal(&self.rms_norm_eps, "rms_norm_eps")?;
        zero_decimal(&self.attention_dropout, "attention_dropout")?;
        if self.attention_bias {
            return Err(ModelError::Unsupported(
                "Qwen3 attention_bias must be false".into(),
            ));
        }
        if self.rope_scaling.is_some() {
            return Err(ModelError::Unsupported(
                "Qwen3 rope_scaling must be null".into(),
            ));
        }
        if self.sliding_window.is_some() || self.use_sliding_window {
            return Err(ModelError::Unsupported(
                "Qwen3 sliding attention is not supported by this adapter".into(),
            ));
        }
        if !self.use_cache {
            return Err(ModelError::Unsupported(
                "Qwen3 use_cache must be true".into(),
            ));
        }
        if self.max_window_layers != self.num_hidden_layers
            || self.layer_types.as_ref().is_some_and(|layers| {
                layers.len() != self.num_hidden_layers as usize
                    || layers
                        .iter()
                        .any(|layer_type| layer_type != "full_attention")
            })
        {
            return Err(ModelError::Unsupported(
                "Qwen3 adapter requires one full_attention entry per layer".into(),
            ));
        }
        Ok(())
    }
}

struct DenseDecoderConfig<'a> {
    model_family: &'a str,
    adapter: &'a str,
    hidden_size: u64,
    intermediate_size: u64,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    vocab_size: u64,
    max_position_embeddings: u64,
    head_dim: u64,
    rms_norm_eps: &'a str,
    rope_theta: u64,
    rope_frequency_scaling: Option<Value>,
    tie_word_embeddings: bool,
    attention_bias: bool,
    qk_norm: bool,
    config_digest: Digest,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DecoderMode {
    Prefill,
    Decode,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelOperator {
    TokenLookup,
    Reshape,
    RmsNorm,
    Linear,
    RotaryEmbedding,
    KvCacheAppend,
    AttentionScores,
    AttentionScale,
    CausalMask,
    Softmax,
    AttentionValues,
    ResidualAdd,
    Silu,
    Multiply,
    OutputHead,
    LastToken,
    GreedyTokenSelection,
    TokenFeedback,
    AttentionImportance,
    SecureTopK,
    SecureGather,
    ClusterBounds,
    ClusterSimilarity,
    SharedIndices,
    CacheActiveIndices,
    Scale,
    Slice,
    GeluTanh,
    Softcap,
    CacheSuffix,
    StateInitialize,
    Permute,
    Sigmoid,
    GatedDeltaDecay,
    CausalConvolution,
    ConvolutionStateUpdate,
    GatedDeltaRule,
    GatedDeltaStateUpdate,
    RmsNormGated,
    LayerNorm,
    GeluErf,
    Tanh,
    AttentionMask,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelOperation {
    pub id: String,
    pub operator: ModelOperator,
    pub layer: Option<u64>,
    pub state_kind: Option<StateKind>,
    pub inputs: Vec<String>,
    pub output_shape: Vec<u64>,
    pub attributes: Value,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StateKind {
    Key,
    Value,
    CacheIndices,
    Recurrent,
    Convolution,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StateTensor {
    pub id: String,
    pub layer: Option<u64>,
    pub kind: StateKind,
    pub shape: Vec<u64>,
    pub maximum_sequence: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DecoderGraph {
    pub mode: DecoderMode,
    pub batch: u64,
    pub query_sequence: u64,
    pub maximum_key_sequence: u64,
    pub operations: Vec<ModelOperation>,
    pub state_inputs: Vec<StateTensor>,
    pub state_outputs: Vec<StateTensor>,
    pub output: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DecoderPlan {
    pub schema_version: String,
    pub model_family: String,
    pub adapter: String,
    pub config_digest: Digest,
    pub transformations: Vec<AppliedMethod>,
    pub prefill: DecoderGraph,
    pub decode: DecoderGraph,
    pub token_feedback: bool,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AppliedMethod {
    pub component: String,
    pub implementation: String,
    pub method_id: String,
    pub input_digest: Digest,
    pub configuration_digest: Digest,
}

/// Allocation-free logical heap-owner census, not RSS or request admission.
///
/// Exposed Vec/String capacities are charged in full. JSON objects use a shared
/// conservative B-tree policy because serde_json exposes no node capacities.
/// Inline owner slots, allocator overhead, external configuration/input buffers,
/// tensor contents and borrowed aliases are excluded. No serialization, cloning,
/// semantic validation, or source-owner inference occurs here.
pub mod owned_backing {
    pub mod retirement;

    use super::{AppliedMethod, DecoderGraph, DecoderPlan, ModelOperation, StateTensor};
    use serde_json::Value;
    use std::{fmt, mem::size_of};

    /// Root JSON value has depth zero; values at depth 16 are accepted, 17 reject.
    pub const MAX_JSON_DEPTH: usize = 16;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum Error {
        Overflow,
        ByteLimit,
        JsonDepth,
    }

    impl fmt::Display for Error {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(match self {
                Self::Overflow => "owned backing byte arithmetic overflow",
                Self::ByteLimit => "owned backing byte limit exceeded",
                Self::JsonDepth => "owned backing JSON depth limit exceeded",
            })
        }
    }

    impl std::error::Error for Error {}

    pub fn checked_array_bytes<T>(capacity: usize) -> Result<usize, Error> {
        capacity.checked_mul(size_of::<T>()).ok_or(Error::Overflow)
    }

    /// Full node allowance PER entry: 16 key/value slots, child edges and 128
    /// bookkeeping bytes. Current native std B-trees use at most 11 slots/12
    /// edges. This deliberately overcounts, not an allocator layout observation.
    /// Callers must charge at least one node for an existing empty object, whose
    /// root may remain allocated after removal of its final entry.
    pub fn checked_tree_node_bytes<T>() -> Result<usize, Error> {
        size_of::<T>()
            .checked_add(size_of::<usize>())
            .and_then(|n| n.checked_mul(16))
            .and_then(|n| n.checked_add(128))
            .ok_or(Error::Overflow)
    }

    struct Census {
        bytes: usize,
        max_bytes: usize,
    }

    impl Census {
        fn new(max_bytes: usize) -> Self {
            Self {
                bytes: 0,
                max_bytes,
            }
        }

        fn add(&mut self, bytes: usize) -> Result<(), Error> {
            let total = self.bytes.checked_add(bytes).ok_or(Error::Overflow)?;
            if total > self.max_bytes {
                return Err(Error::ByteLimit);
            }
            self.bytes = total;
            Ok(())
        }

        fn array<T>(&mut self, capacity: usize) -> Result<(), Error> {
            self.add(checked_array_bytes::<T>(capacity)?)
        }

        fn json(&mut self, value: &Value, depth: usize) -> Result<(), Error> {
            if depth > MAX_JSON_DEPTH {
                return Err(Error::JsonDepth);
            }
            match value {
                Value::String(text) => self.add(text.capacity())?,
                Value::Array(values) => {
                    self.array::<Value>(values.capacity())?;
                    for value in values {
                        self.json(value, depth + 1)?;
                    }
                }
                Value::Object(values) => {
                    let nodes = values
                        .len()
                        .max(1)
                        .checked_mul(checked_tree_node_bytes::<(String, Value)>()?)
                        .ok_or(Error::Overflow)?;
                    self.add(nodes)?;
                    for (key, value) in values {
                        self.add(key.capacity())?;
                        self.json(value, depth + 1)?;
                    }
                }
                // Workspace serde_json uses its default scalar Number and
                // BTreeMap object representation (no arbitrary_precision or
                // preserve_order features).
                Value::Null | Value::Bool(_) | Value::Number(_) => {}
            }
            Ok(())
        }

        fn graph(&mut self, graph: &DecoderGraph) -> Result<(), Error> {
            let DecoderGraph {
                mode: _,
                batch: _,
                query_sequence: _,
                maximum_key_sequence: _,
                operations,
                state_inputs,
                state_outputs,
                output,
            } = graph;
            self.add(output.capacity())?;
            self.array::<ModelOperation>(operations.capacity())?;
            for operation in operations {
                let ModelOperation {
                    id,
                    operator: _,
                    layer: _,
                    state_kind: _,
                    inputs,
                    output_shape,
                    attributes,
                } = operation;
                self.add(id.capacity())?;
                self.array::<String>(inputs.capacity())?;
                for input in inputs {
                    self.add(input.capacity())?;
                }
                self.array::<u64>(output_shape.capacity())?;
                self.json(attributes, 0)?;
            }
            for states in [state_inputs, state_outputs] {
                self.array::<StateTensor>(states.capacity())?;
                for state in states {
                    let StateTensor {
                        id,
                        layer: _,
                        kind: _,
                        shape,
                        maximum_sequence: _,
                    } = state;
                    self.add(id.capacity())?;
                    self.array::<u64>(shape.capacity())?;
                }
            }
            Ok(())
        }
    }

    /// Heap backing only; excludes the root Value's inline slot. Checks the cap
    /// before descending into each container. Empty objects carry one node even
    /// when freshly constructed; arrays/strings retain their actual capacities.
    pub fn checked_json_backing_bytes(value: &Value, max_bytes: usize) -> Result<usize, Error> {
        let mut census = Census::new(max_bytes);
        census.json(value, 0)?;
        Ok(census.bytes)
    }

    // The actual private Census owner, not a guessed pair in a consumer. These
    // const-only rows cover the JSON boundary; graph/plan census is not reached.
    mod quote_profile {
        use super::*;
        use crate::source_budget::quote_layout::*;
        type J = &'static Value;
        type C = &'static mut Census;
        type AI = std::slice::Iter<'static, Value>;
        type OI = serde_json::map::Iter<'static>;
        type Item = (&'static String, J);
        const TREE: Profile = union([
            b::<(usize, usize), Option<usize>>().times(3), e::<usize, Error>(),
            v::<Error>(),
            b::<(Option<usize>,), Option<usize>>().times(2),
            closure::<(), (usize,), Option<usize>>().times(2),
        ]);
        const FIXED: Profile = union([
            b::<(usize,), Census>(), v::<Census>(), c::<(C, J, usize), (), Error>(),
            // add body, array<Value> body, checked_array_bytes<Value> body.
            b::<(usize, usize), Option<usize>>(), e::<usize, Error>(), v::<Error>(), v::<usize>(),
            b::<(usize, usize), bool>(),
            c::<(usize,), usize, Error>(), c::<(C, usize), (), Error>(),
            b::<(usize, usize), Option<usize>>(), e::<usize, Error>(), v::<Error>(),
            // Two distinct concrete tree-node helper bodies, not node backing.
            TREE.times(2),
        ]);
        const JSON: Profile = union([
            b::<(usize, usize), bool>(),
            b::<(&'static String,), usize>().times(2),
            b::<(&'static Vec<Value>,), usize>(), c::<(C, usize), (), Error>().times(3),
            c::<(C, usize), (), Error>(), // array<Value> is a distinct callee
            b::<(&'static serde_json::Map<String, Value>,), usize>(), b::<(usize, usize), usize>(),
            c::<(), usize, Error>(), b::<(usize, usize), Option<usize>>(), e::<usize, Error>(), v::<Error>(),
            v::<usize>(), v::<&'static String>(), v::<&'static Vec<Value>>(),
            v::<&'static serde_json::Map<String, Value>>(),
            b::<(&'static Vec<Value>,), AI>(), b::<(&'static serde_json::Map<String, Value>,), OI>(),
            v::<AI>(), v::<OI>(), b::<(&'static mut AI,), Option<J>>(),
            b::<(&'static mut OI,), Option<Item>>(), v::<J>(), v::<Item>(),
            b::<(usize, usize), usize>().times(2), c::<(C, J, usize), (), Error>().times(2),
        ]);
        pub(super) const PROFILE: Profile = union([FIXED, JSON.times(18)]);

        #[cfg(test)]
        #[test]
        fn quote_profile_uses_actual_private_census_and_refusal_depth() {
            use std::{convert::Infallible, ops::ControlFlow};
            assert_eq!(size_of::<Census>(), 2 * size_of::<usize>());
            let endpoint = 4 * (size_of::<()>() + size_of::<Option<()>>()
                + size_of::<Result<(), Error>>()
                + size_of::<ControlFlow<Result<Infallible, Error>, ()>>()
                + size_of::<Result<Infallible, Error>>());
            assert_eq!(c::<(C, J, usize), (), Error>().bytes,
                2 * size_of::<(C, J, usize)>() + endpoint);
            assert_eq!(PROFILE.bytes, FIXED.bytes + 18 * JSON.bytes);
            assert!(PROFILE.max >= size_of::<Census>());
            assert!(PROFILE.max >= size_of::<serde_json::map::Iter<'static>>());
        }
    }
    pub const SOURCE_BACKING_QUOTE_CONTROL_BYTES: usize = quote_profile::PROFILE.bytes;
    pub const SOURCE_BACKING_QUOTE_LAYOUT_MAX: usize = quote_profile::PROFILE.max;

    #[cfg(test)]
    pub(crate) fn independent_quote_capacity() -> (usize, usize) {
        independent_capacity::reconstruct()
    }

    #[cfg(test)]
    mod independent_capacity {
        use super::*;
        use crate::quote_capacity_test_math::Inventory;
        type Dom = &'static Value;
        type Receiver = &'static mut Census;
        type ArrayWalk = std::slice::Iter<'static, Value>;
        type ObjectWalk = serde_json::map::Iter<'static>;
        type ObjectPair = (&'static String, Dom);

        pub(super) fn reconstruct() -> (usize, usize) {
            let mut out = Inventory::default();
            // checked_json_backing_bytes -> Census::new, actual private Census
            // resident, then root json call. The external BI boundary is Budget's.
            out.plain::<(usize,), Census>(1); out.value::<Census>(1);
            out.call::<(Receiver, Dom, usize), (), Error>(1);
            // Census::add: checked sum/error producer, total local, cap guard.
            out.plain::<(usize, usize), Option<usize>>(1); out.returned::<usize, Error>(1);
            out.value::<Error>(1); out.value::<usize>(1); out.plain::<(usize, usize), bool>(1);
            // array<Value> calls checked_array_bytes<Value> then add; concrete
            // checked_array_bytes body owns one multiply/terminal/error producer.
            out.call::<(usize,), usize, Error>(1); out.call::<(Receiver, usize), (), Error>(1);
            out.plain::<(usize, usize), Option<usize>>(1); out.returned::<usize, Error>(1);
            out.value::<Error>(1);
            // Two concrete tree-node bodies: (String,Value), (String,Vec<u64>).
            // Their sizeof inputs are NUMBERS, not materialized tuple owners.
            for _ in 0..2 {
                out.plain::<(usize, usize), Option<usize>>(3);
                out.returned::<usize, Error>(1); out.value::<Error>(1);
                out.plain::<(Option<usize>,), Option<usize>>(2);
                out.closure::<(), (usize,), Option<usize>>(2);
            }
            // One Census::json lexical frame. Both recursive edges coexist in
            // the additive union, but only one child frame nests at a time.
            let mut json = Inventory::default();
            json.plain::<(usize, usize), bool>(1); // depth > 16, including refusal entry
            json.plain::<(&'static String,), usize>(2); // text/key capacities
            json.plain::<(&'static Vec<Value>,), usize>(1);
            json.call::<(Receiver, usize), (), Error>(3); // String, object nodes, key -> add
            json.call::<(Receiver, usize), (), Error>(1); // Array -> array<Value>
            json.plain::<(&'static serde_json::Map<String, Value>,), usize>(1);
            json.plain::<(usize, usize), usize>(1); // len.max(1)
            json.call::<(), usize, Error>(1); // concrete tree-node query
            json.plain::<(usize, usize), Option<usize>>(1); json.returned::<usize, Error>(1);
            json.value::<Error>(1); json.value::<usize>(1); // producer and nodes local
            json.value::<&'static String>(1); json.value::<&'static Vec<Value>>(1);
            json.value::<&'static serde_json::Map<String, Value>>(1);
            json.plain::<(&'static Vec<Value>,), ArrayWalk>(1);
            json.plain::<(&'static serde_json::Map<String, Value>,), ObjectWalk>(1);
            json.value::<ArrayWalk>(1); json.value::<ObjectWalk>(1);
            json.plain::<(&'static mut ArrayWalk,), Option<Dom>>(1);
            json.plain::<(&'static mut ObjectWalk,), Option<ObjectPair>>(1);
            json.value::<Dom>(1); json.value::<ObjectPair>(1);
            json.plain::<(usize, usize), usize>(2); json.call::<(Receiver, Dom, usize), (), Error>(2);
            out.repeated(json, 18); // root through depth-17 rejection entry
            out.totals()
        }

        #[test]
        fn bounded_backing_every_site_bytes_and_actual_private_nominal_max_independent() {
            assert_eq!(reconstruct(), (SOURCE_BACKING_QUOTE_CONTROL_BYTES, SOURCE_BACKING_QUOTE_LAYOUT_MAX));
        }
    }

    impl DecoderGraph {
        /// Existing owned backing only; add size_of::<DecoderGraph>() separately
        /// when this graph is a standalone owner, not a field of another owner.
        pub fn checked_owned_backing_bytes(&self, max_bytes: usize) -> Result<usize, Error> {
            let mut census = Census::new(max_bytes);
            census.graph(self)?;
            Ok(census.bytes)
        }
    }

    impl DecoderPlan {
        /// All plan-owned heap backing, both graphs included exactly once.
        /// Add size_of::<DecoderPlan>() once for its inline owner; graph slots
        /// already reside there. External tokens/config/source owners stay with
        /// their callers, regardless of aliases into this plan. No new owner is
        /// created by borrowing this plan or either graph for the census.
        pub fn checked_owned_backing_bytes(&self, max_bytes: usize) -> Result<usize, Error> {
            let Self {
                schema_version,
                model_family,
                adapter,
                config_digest,
                transformations,
                prefill,
                decode,
                token_feedback: _,
            } = self;
            let mut census = Census::new(max_bytes);
            for text in [schema_version, model_family, adapter] {
                census.add(text.capacity())?;
            }
            census.add(config_digest.backing_capacity_bytes())?;
            census.array::<AppliedMethod>(transformations.capacity())?;
            for method in transformations {
                let AppliedMethod {
                    component,
                    implementation,
                    method_id,
                    input_digest,
                    configuration_digest,
                } = method;
                for text in [component, implementation, method_id] {
                    census.add(text.capacity())?;
                }
                census.add(input_digest.backing_capacity_bytes())?;
                census.add(configuration_digest.backing_capacity_bytes())?;
            }
            census.graph(prefill)?;
            census.graph(decode)?;
            Ok(census.bytes)
        }
    }

    /// Opt-in bounded census of original owners. Legacy entry points above retain
    /// their signatures, acceptance limits, traversal and error precedence.
    ///
    /// This is a logical resource seam, not Budget authority, registration,
    /// physical-memory admission or a constructor-allocation proof. It requires
    /// the same pinned default serde_json feature closure as the legacy policy.
    pub mod bounded {
        use super::{
            AppliedMethod, Census as Backing, DecoderGraph, DecoderPlan, ModelOperation,
            StateTensor, MAX_JSON_DEPTH,
        };
        use pllm_types::bounded_canonical::borrowed::{
            self as json, Event, NativeFrame, Traversal,
        };
        use serde_json::Value;
        use std::{fmt, mem::size_of, slice};

        #[derive(Clone, Copy, Debug)]
        pub struct Limits {
            /// Per complete pass; root inline slots remain excluded.
            pub max_backing_bytes: usize,
            /// Session-wide, including repeated preflight/replay passes.
            pub max_work: usize,
            pub max_workspace_bytes: usize,
            /// Session-wide across all attribute roots and repeated passes.
            pub max_json_nodes: usize,
            pub max_json_payload_bytes: usize,
            pub max_json_string_bytes: usize,
            pub max_json_key_bytes: usize,
            /// Zero-based, like the legacy census. Values above MAX_JSON_DEPTH
            /// do not relax that policy: effective cap is min(requested, 16).
            pub max_json_depth: usize,
        }

        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum Error {
            Overflow,
            Backing(super::Error),
            Json(json::Error),
            WorkLimit,
            WorkspaceLimit,
            Poisoned,
        }

        impl fmt::Display for Error {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(match self {
                    Self::Overflow => "bounded owner census arithmetic overflow",
                    Self::Backing(_) => "bounded owner census backing policy failed",
                    Self::Json(_) => "bounded owner census JSON traversal failed",
                    Self::WorkLimit => "bounded owner census work limit exceeded",
                    Self::WorkspaceLimit => "bounded owner census workspace limit exceeded",
                    Self::Poisoned => "bounded owner census is poisoned",
                })
            }
        }
        impl std::error::Error for Error {}

        fn backing_error(error: super::Error) -> Error {
            Error::Backing(error)
        }

        macro_rules! census_json_error {
            ([$($qualifier:tt)*] $name:ident) => {
        $($qualifier)* fn $name(error: json::Error) -> Error {
            match error {
                json::Error::Overflow => Error::Overflow,
                json::Error::WorkLimit => Error::WorkLimit,
                json::Error::WorkspaceLimit => Error::WorkspaceLimit,
                json::Error::DepthLimit => Error::Backing(super::Error::JsonDepth),
                other => Error::Json(other),
            }
        }
            };
        }
        census_json_error!([] json_error);
        census_json_error!([const] const_json_error);

        fn add(a: usize, b: usize) -> Result<usize, Error> {
            a.checked_add(b).ok_or(Error::Overflow)
        }
        fn twice(n: usize) -> Result<usize, Error> {
            n.checked_mul(2).ok_or(Error::Overflow)
        }

        /// These are original immutable owners, never reconstructed JSON or DTOs.
        #[derive(Clone, Copy, Debug)]
        pub enum Input<'a> {
            Value(&'a Value),
            Graph(&'a DecoderGraph),
            Plan(&'a DecoderPlan),
        }

        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
        pub struct Usage {
            pub work: usize,
            pub dto_steps: usize,
            /// Includes every JSON traversal, including repeated passes. Depth
            /// is the maximum ONE-based depth; other counters accumulate.
            pub json: json::Usage,
            pub completed_passes: usize,
        }

        /// Actual structural totals, not admission or source authority. Only a
        /// successful Census pass constructs this data; callers cannot adopt it
        /// into an original source owner. No Copy, Clone or Default is provided.
        ///
        /// The public type supports moves and borrowed queries:
        ///
        /// ```no_run
        /// use pllm_models::owned_backing::bounded::Header;
        /// fn assert_copy<T: Copy>() {}
        /// fn assert_clone<T: Clone>() {}
        /// assert_copy::<usize>();
        /// assert_clone::<usize>();
        /// fn move_header(h: Header) -> Header { h }
        /// fn borrow_header(h: &Header) -> usize { h.json_values() }
        /// let _ = std::mem::size_of::<Header>();
        /// ```
        ///
        /// Header is not Copy:
        ///
        /// ```compile_fail
        /// use pllm_models::owned_backing::bounded::Header;
        /// fn assert_copy<T: Copy>() {}
        /// assert_copy::<Header>();
        /// ```
        ///
        /// Header is not Clone:
        ///
        /// ```compile_fail
        /// use pllm_models::owned_backing::bounded::Header;
        /// fn assert_clone<T: Clone>() {}
        /// assert_clone::<Header>();
        /// ```
        ///
        /// All fields remain private, including in a complete external literal:
        ///
        /// ```compile_fail
        /// use pllm_models::owned_backing::bounded::Header;
        /// let _ = Header {
        ///     graphs: 0,
        ///     methods: 0,
        ///     states: 0,
        ///     operations: 0,
        ///     input_refs: 0,
        ///     dimensions: 0,
        ///     containers: 0,
        ///     entries: 0,
        ///     text_bytes: 0,
        ///     key_bytes: 0,
        ///     json_values: 0,
        /// };
        /// ```
        #[derive(Debug)]
        pub struct Header {
            graphs: usize,
            methods: usize,
            states: usize,
            operations: usize,
            input_refs: usize,
            dimensions: usize,
            containers: usize,
            entries: usize,
            text_bytes: usize,
            key_bytes: usize,
            json_values: usize,
        }

        impl Header {
            pub fn graphs(&self) -> usize { self.graphs }
            pub fn methods(&self) -> usize { self.methods }
            pub fn states(&self) -> usize { self.states }
            pub fn operations(&self) -> usize { self.operations }
            pub fn input_refs(&self) -> usize { self.input_refs }
            pub fn dimensions(&self) -> usize { self.dimensions }
            /// Charged DTO collection headers and JSON arrays/objects. Shape
            /// vectors contribute dimensions, not another collection event.
            pub fn containers(&self) -> usize { self.containers }
            /// JSON array elements/object members; excludes DTO vector elements.
            pub fn entries(&self) -> usize { self.entries }
            /// DTO strings/digests and JSON string values, excluding keys.
            pub fn text_bytes(&self) -> usize { self.text_bytes }
            pub fn key_bytes(&self) -> usize { self.key_bytes }
            /// Every Value event, including null/scalars, but never Key events.
            pub fn json_values(&self) -> usize { self.json_values }
        }

        /// Successful full pass, bound to its original owner. `backing_bytes`
        /// resets per pass; usage/work do NOT. No partial success on errors.
        #[derive(Debug)]
        pub struct Report<'a> {
            input: Input<'a>,
            backing_bytes: usize,
            usage: Usage,
            header: Header,
        }

        impl<'a> Report<'a> {
            pub fn input(&self) -> Input<'a> {
                self.input
            }
            pub fn backing_bytes(&self) -> usize {
                self.backing_bytes
            }
            pub fn usage(&self) -> Usage {
                self.usage
            }
            pub fn header(&self) -> &Header {
                &self.header
            }
            pub fn into_header(self) -> Header {
                self.header
            }
        }

        /// Full supplied frame pool plus explicit logical caller state/slots.
        /// All named terms are summed, including mutually exclusive DTO phases;
        /// no opaque padding is used as a substitute for known slots. Ordinary
        /// scalar evaluation locals are excluded, as in the JSON utility.
        /// Borrowed owner backing, allocator overhead, private numeric formatter
        /// buffers, compiled callframes and RSS are NOT part of this envelope.
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub struct Resources {
            pub json: json::Resources,
            pub control_bytes: usize,
            pub backing_counter_bytes: usize,
            pub dto_iterators_bytes: usize,
            pub dto_entry_slots_bytes: usize,
            pub argument_bytes: usize,
            pub json_limits_bytes: usize,
            pub event_slots_bytes: usize,
            pub usage_transition_bytes: usize,
            pub result_slots_bytes: usize,
            pub quotation_bytes: usize,
            pub completion_bytes: usize,
            pub logical_workspace_bytes: usize,
            pub dependency_buffer_bytes: Option<usize>,
            pub compiled_callframe_bytes: Option<usize>,
            pub rss_bytes: Option<usize>,
        }

        impl Resources {
            /// Numeric check only; no reservation, authority or input identity.
            pub fn check(&self, limits: Limits) -> Result<(), Error> {
                if self.logical_workspace_bytes > limits.max_workspace_bytes {
                    Err(Error::WorkspaceLimit)
                } else {
                    Ok(())
                }
            }
        }

        // These adapters expand to the legacy runtime expression syntax, or to
        // const-safe spelling. They introduce no runtime dispatch/callback layer.
        macro_rules! census_try {
            ($value:expr) => { $value? };
        }
        macro_rules! census_const_try {
            ($value:expr) => {
                match $value {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                }
            };
        }
        macro_rules! census_map {
            ($value:expr) => { $value.map_err(json_error)? };
        }
        macro_rules! census_const_map {
            ($value:expr) => {
                match $value {
                    Ok(value) => value,
                    Err(error) => return Err(const_json_error(error)),
                }
            };
        }
        macro_rules! census_mul {
            ($value:expr, $count:expr) => {
                $value.checked_mul($count).ok_or(Error::Overflow)
            };
        }
        macro_rules! census_const_mul {
            ($value:expr, $count:expr) => {
                match $value.checked_mul($count) {
                    Some(value) => Ok(value),
                    None => Err(Error::Overflow),
                }
            };
        }
        const fn const_add(a: usize, b: usize) -> Result<usize, Error> {
            match a.checked_add(b) {
                Some(value) => Ok(value),
                None => Err(Error::Overflow),
            }
        }
        const fn const_twice(n: usize) -> Result<usize, Error> {
            census_const_mul!(n, 2)
        }

        macro_rules! census_layout {
            ([$($qualifier:tt)*] $name:ident; $try:ident, $map:ident,
                $mul:ident, $add:ident, $twice:ident, $native:ident, $header:ident) => {
        /// Call BEFORE constructing caller frame storage or the census session.
        /// Actual construction re-quotes the actual typed pool, including unused
        /// slots. This quote does not price a Vec allocator or user factory.
        pub $($qualifier)* fn $name(slots: usize) -> Result<Resources, Error> {
            let json = $map!(Traversal::$native(slots));
            let mut quote = Resources {
                json,
                control_bytes: size_of::<Census<'_, '_>>(),
                backing_counter_bytes: size_of::<Backing>(),
                // IntoIterator producer and retained loop iterator for every
                // concrete DTO loop; sum all loop kinds conservatively.
                dto_iterators_bytes: $try!($twice($try!($add(
                    $try!($add(
                        size_of::<slice::Iter<'_, AppliedMethod>>(),
                        size_of::<slice::Iter<'_, ModelOperation>>(),
                    )),
                    $try!($add(
                        size_of::<slice::Iter<'_, String>>(),
                        $try!($add(
                            size_of::<std::array::IntoIter<&Vec<StateTensor>, 2>>(),
                            size_of::<slice::Iter<'_, StateTensor>>(),
                        )),
                    )),
                )))),
                // For-loop next producer/match results and element bindings, plus the actual
                // two-state-collection array consumed by IntoIter.
                dto_entry_slots_bytes: $try!($add(
                    $try!($add(
                        $try!($twice(size_of::<Option<&AppliedMethod>>())) + size_of::<&AppliedMethod>(),
                        $try!($twice(size_of::<Option<&ModelOperation>>())) + size_of::<&ModelOperation>(),
                    )),
                    $try!($add(
                        $try!($twice(size_of::<Option<&String>>())) + size_of::<&String>(),
                        $try!($add(
                            size_of::<[&Vec<StateTensor>; 2]>()
                                + $try!($twice(size_of::<Option<&Vec<StateTensor>>>() ))
                                + size_of::<&Vec<StateTensor>>(),
                            $try!($twice(size_of::<Option<&StateTensor>>())) + size_of::<&StateTensor>(),
                        )),
                    )),
                )),
                // run/plan/graph/json headers and the event handler; source-level
                // argument copies, not machine ABI or callback-stack estimates.
                argument_bytes: $try!($add(
                    $try!($add(
                        $try!($add(
                            size_of::<(&mut Census<'_, '_>, Input<'_>)>(),
                            size_of::<(&mut Census<'_, '_>, &DecoderPlan, &mut Backing)>(),
                        )),
                        $try!($add(
                            size_of::<(&mut Census<'_, '_>, &DecoderGraph, &mut Backing)>(),
                            $try!($add(
                                size_of::<(&mut Census<'_, '_>, &Value, &mut Backing)>(),
                                size_of::<(&mut Backing, &mut Option<Header>, Event<'_>)>(),
                            )),
                        )),
                    )),
                    $try!($add(
                        size_of::<(&mut Census<'_, '_>, &DecoderPlan)>(),
                        $try!($add(
                            size_of::<(&mut Census<'_, '_>, &DecoderGraph)>(),
                            size_of::<(&mut Census<'_, '_>, &Value)>(),
                        )),
                    )),
                )),
                json_limits_bytes: $try!($twice(size_of::<json::Limits>())),
                event_slots_bytes: $try!($add(
                    $try!($twice(size_of::<Result<Option<Event<'_>>, json::Error>>())),
                    $try!($mul!(size_of::<Event<'_>>(), 3)),
                )),
                usage_transition_bytes: $try!($add(
                    $try!($twice(size_of::<json::Usage>())),
                    $try!($twice(size_of::<Usage>())),
                )),
                // JSON constructor result/forwarding, backing and outer unit
                // return/propagation, checked arithmetic and public run result.
                result_slots_bytes: $try!($add(
                    $try!($add(
                        $try!($twice(size_of::<Result<Traversal<'_, '_>, json::Error>>())),
                        $try!($twice(size_of::<Result<(), super::Error>>())),
                    )),
                    $try!($add(
                        // Event charge/propagation, loop outcome, JSON body,
                        // graph body and plan body unit-result slots.
                        $try!($mul!(size_of::<Result<(), Error>>(), 6)),
                        $try!($add(
                            $try!($twice(size_of::<Result<usize, Error>>())),
                            $try!($add(
                                $try!($twice(size_of::<Result<Report<'_>, Error>>())),
                                $try!($twice(size_of::<Result<usize, super::Error>>())),
                            )),
                        )),
                    )),
                )),
                // Own local/return/caller quote slots and constructor results;
                // child JSON quotation phase already resides in json's envelope.
                quotation_bytes: $try!($add(
                    $try!($twice($try!($add(
                        size_of::<Resources>(),
                        size_of::<Result<Resources, Error>>(),
                    )))),
                    $try!($add(
                        $try!($twice(size_of::<Result<Census<'_, '_>, Error>>())),
                        $try!($add(
                            $try!($twice(size_of::<Limits>())),
                            size_of::<Result<json::Resources, json::Error>>(),
                        )),
                    )),
                )),
                completion_bytes: $try!($add(
                    $try!($add(size_of::<Report<'_>>(), $try!($twice(size_of::<Input<'_>>())))),
                    $try!($header()),
                )),
                logical_workspace_bytes: 0,
                dependency_buffer_bytes: None,
                compiled_callframe_bytes: None,
                rss_bytes: None,
            };
            let mut total = quote.json.logical_workspace_bytes;
            // Explicit field additions: no temporary accounting array/buffer.
            total = $try!($add(total, quote.control_bytes));
            total = $try!($add(total, quote.backing_counter_bytes));
            total = $try!($add(total, quote.dto_iterators_bytes));
            total = $try!($add(total, quote.dto_entry_slots_bytes));
            total = $try!($add(total, quote.argument_bytes));
            total = $try!($add(total, quote.json_limits_bytes));
            total = $try!($add(total, quote.event_slots_bytes));
            total = $try!($add(total, quote.usage_transition_bytes));
            total = $try!($add(total, quote.result_slots_bytes));
            total = $try!($add(total, quote.quotation_bytes));
            total = $try!($add(total, quote.completion_bytes));
            quote.logical_workspace_bytes = total;
            Ok(quote)
        }
            };
        }
        census_layout!([] resources_for_slots; census_try, census_map, census_mul,
            add, twice, resources_for_native_slots, header_slots_bytes);
        census_layout!([const] const_resources_for_slots; census_const_try,
            census_const_map, census_const_mul, const_add, const_twice,
            const_resources_for_native_slots, const_header_slots_bytes);

        macro_rules! census_header_layout {
            ([$($qualifier:tt)*] $name:ident; $try:ident, $mul:ident, $add:ident) => {
        $($qualifier)* fn $name() -> Result<usize, Error> {
            // Initializer Header; new's None and run's Some temporaries; take's
            // replacement None operand and complete Option result. Also price
            // consuming Report argument/moved Header return, run's extracted
            // Some pattern/local Header bindings, and Report field operand.
            let mut bytes = size_of::<Header>();
            bytes = $try!($add(bytes, $try!($mul!(size_of::<Option<Header>>(), 4))));
            bytes = $try!($add(bytes, size_of::<Report<'_>>()));
            bytes = $try!($add(bytes, size_of::<Header>()));
            bytes = $try!($add(bytes, size_of::<Header>()));
            bytes = $try!($add(bytes, size_of::<Header>()));
            bytes = $try!($add(bytes, size_of::<Header>()));
            // Ten DTO match scrutinee references (plan, methods collection,
            // method, graph, operations collection, operation, inputs collection,
            // input, states collection, state), JSON caller reference, take's
            // &mut Option argument, and charge_event's direct match scrutinee.
            bytes = $try!($add(bytes, $try!($mul!(size_of::<&mut Option<Header>>(), 13))));
            // Ten DTO Some bindings plus JSON Some binding. These are distinct
            // source slots, summed without a register/compiled-frame claim.
            bytes = $try!($add(bytes, $try!($mul!(size_of::<&mut Header>(), 11))));
            Ok(bytes)
        }
            };
        }
        census_header_layout!([] header_slots_bytes; census_try, census_mul, add);
        census_header_layout!([const] const_header_slots_bytes; census_const_try,
            census_const_mul, const_add);

        #[cfg(test)]
        mod const_layout_tests {
            use super::*;

            const FIXED: Result<Resources, Error> = const_resources_for_slots(17);
            const HUGE: Result<Resources, Error> = const_resources_for_slots(usize::MAX);

            fn oracle(slots: usize) -> Result<Resources, Error> {
                // Child's complete typed inventory is independently tested in
                // Types. Check its real Layout here, then independently rebuild
                // every census-owned component without production helpers.
                let layout = std::alloc::Layout::array::<NativeFrame<'_>>(slots)
                    .map_err(|_| Error::Overflow)?;
                let json = Traversal::resources_for_native_slots(slots).map_err(json_error)?;
                assert_eq!(json.frame_bytes, layout.size());
                assert_eq!(json.frame_alignment, layout.align());
                let control_bytes = size_of::<Census<'_, '_>>();
                let backing_counter_bytes = size_of::<Backing>();
                let dto_iterators_bytes = 2 * (size_of::<slice::Iter<'_, AppliedMethod>>()
                    + size_of::<slice::Iter<'_, ModelOperation>>()
                    + size_of::<slice::Iter<'_, String>>()
                    + size_of::<std::array::IntoIter<&Vec<StateTensor>, 2>>()
                    + size_of::<slice::Iter<'_, StateTensor>>());
                let dto_entry_slots_bytes = 2 * size_of::<Option<&AppliedMethod>>()
                    + size_of::<&AppliedMethod>() + 2 * size_of::<Option<&ModelOperation>>()
                    + size_of::<&ModelOperation>() + 2 * size_of::<Option<&String>>()
                    + size_of::<&String>() + size_of::<[&Vec<StateTensor>; 2]>()
                    + 2 * size_of::<Option<&Vec<StateTensor>>>() + size_of::<&Vec<StateTensor>>()
                    + 2 * size_of::<Option<&StateTensor>>() + size_of::<&StateTensor>();
                let argument_bytes = size_of::<(&mut Census<'_, '_>, Input<'_>)>()
                    + size_of::<(&mut Census<'_, '_>, &DecoderPlan, &mut Backing)>()
                    + size_of::<(&mut Census<'_, '_>, &DecoderGraph, &mut Backing)>()
                    + size_of::<(&mut Census<'_, '_>, &Value, &mut Backing)>()
                    + size_of::<(&mut Backing, &mut Option<Header>, Event<'_>)>()
                    + size_of::<(&mut Census<'_, '_>, &DecoderPlan)>()
                    + size_of::<(&mut Census<'_, '_>, &DecoderGraph)>()
                    + size_of::<(&mut Census<'_, '_>, &Value)>();
                let json_limits_bytes = 2 * size_of::<json::Limits>();
                let event_slots_bytes = 2 * size_of::<Result<Option<Event<'_>>, json::Error>>()
                    + 3 * size_of::<Event<'_>>();
                let usage_transition_bytes = 2 * size_of::<json::Usage>() + 2 * size_of::<Usage>();
                let result_slots_bytes = 2 * size_of::<Result<Traversal<'_, '_>, json::Error>>()
                    + 2 * size_of::<Result<(), super::super::Error>>()
                    + 6 * size_of::<Result<(), Error>>() + 2 * size_of::<Result<usize, Error>>()
                    + 2 * size_of::<Result<Report<'_>, Error>>()
                    + 2 * size_of::<Result<usize, super::super::Error>>();
                let quotation_bytes = 2 * size_of::<Resources>()
                    + 2 * size_of::<Result<Resources, Error>>()
                    + 2 * size_of::<Result<Census<'_, '_>, Error>>()
                    + 2 * size_of::<Limits>() + size_of::<Result<json::Resources, json::Error>>();
                let header = 5 * size_of::<Header>() + 4 * size_of::<Option<Header>>()
                    + size_of::<Report<'_>>() + 13 * size_of::<&mut Option<Header>>()
                    + 11 * size_of::<&mut Header>();
                let completion_bytes = size_of::<Report<'_>>() + 2 * size_of::<Input<'_>>() + header;
                let logical_workspace_bytes = [json.logical_workspace_bytes, control_bytes,
                    backing_counter_bytes, dto_iterators_bytes, dto_entry_slots_bytes,
                    argument_bytes, json_limits_bytes, event_slots_bytes, usage_transition_bytes,
                    result_slots_bytes, quotation_bytes, completion_bytes].into_iter()
                    .try_fold(0usize, |sum, term| sum.checked_add(term).ok_or(Error::Overflow))?;
                assert_eq!(header_slots_bytes(), Ok(header));
                assert_eq!(const_header_slots_bytes(), Ok(header));
                Ok(Resources { json, control_bytes, backing_counter_bytes, dto_iterators_bytes,
                    dto_entry_slots_bytes, argument_bytes, json_limits_bytes, event_slots_bytes,
                    usage_transition_bytes, result_slots_bytes, quotation_bytes, completion_bytes,
                    logical_workspace_bytes, dependency_buffer_bytes: None,
                    compiled_callframe_bytes: None, rss_bytes: None })
            }

            #[test]
            fn stage_a_complete_census_typed_layout_oracle_and_const() {
                assert_eq!(FIXED, oracle(17));
                assert_eq!(HUGE, Err(Error::Overflow));
                let last = isize::MAX as usize / size_of::<NativeFrame<'_>>();
                for slots in [0, 1, 17, last, last + 1, usize::MAX] {
                    assert_eq!(resources_for_slots(slots), oracle(slots));
                    assert_eq!(const_resources_for_slots(slots), oracle(slots));
                }
            }

            #[test]
            fn stage_a_census_checked_error_mapping_and_first_propagation() {
                const fn first(value: Result<json::Resources, json::Error>) -> Result<usize, Error> {
                    let _ = census_const_map!(value);
                    const_add(usize::MAX, 1)
                }
                fn runtime_first(value: Result<json::Resources, json::Error>) -> Result<usize, Error> {
                    let _ = census_map!(value);
                    add(usize::MAX, 1)
                }
                const FIRST: Result<usize, Error> = first(Err(json::Error::DepthLimit));
                assert_eq!(FIRST, Err(Error::Backing(super::super::Error::JsonDepth)));
                assert_eq!(runtime_first(Err(json::Error::DepthLimit)), FIRST);
                assert_eq!(const_add(usize::MAX, 1), Err(Error::Overflow));
                assert_eq!(const_twice(usize::MAX), twice(usize::MAX));
                for error in [json::Error::Overflow, json::Error::WorkLimit,
                    json::Error::WorkspaceLimit, json::Error::DepthLimit, json::Error::Poisoned] {
                    assert_eq!(const_json_error(error), json_error(error));
                }
            }
        }

        /// Caller retains the original plan/graphs/values until the workspace
        /// ends: inactive frames can retain borrowed references until overwritten
        /// or dropped. No full-reference-clearing promise is made.
        ///
        /// One work unit per pass dispatch, graph/JSON/DTO-collection header and
        /// visited DTO element, PLUS all shared traversal work. Fixed-capacity
        /// event charging is covered by its traversal transition, not a CPU bound.
        /// Per-pass backing is reset; all work/JSON counters remain global across
        /// calls, including preflight/replay. Failure poisons the whole session.
        /// DTO vector backing is charged before element bodies; JSON container
        /// backing is charged before child events. The shared native walker
        /// creates an object's iterator BEFORE its container event. This is not
        /// pre-iterator-initialization admission or a bound on std/native CPU.
        ///
        /// ```compile_fail
        /// use pllm_models::owned_backing::bounded::{resources_for_slots, Census, Limits};
        /// use pllm_types::bounded_canonical::borrowed::NativeFrame;
        /// let mut value = serde_json::json!(null);
        /// let limits = Limits { max_backing_bytes: 1000, max_work: 1000,
        ///     max_workspace_bytes: usize::MAX, max_json_nodes: 1000,
        ///     max_json_payload_bytes: 1000, max_json_string_bytes: 1000,
        ///     max_json_key_bytes: 1000, max_json_depth: 16 };
        /// resources_for_slots(1).unwrap().check(limits).unwrap();
        /// let mut frames = [const { NativeFrame::empty() }; 1];
        /// let mut census = Census::new(&mut frames, limits).unwrap();
        /// let report = census.json(&value).unwrap();
        /// value = serde_json::json!(true);
        /// assert_eq!(report.backing_bytes(), 0);
        /// ```
        ///
        /// Dropping reports and the first session does not clear inactive frame
        /// references. Even after a shallow pass, earlier owners must remain live
        /// while that pool is reused:
        ///
        /// ```compile_fail
        /// use pllm_models::owned_backing::bounded::{resources_for_slots, Census, Limits};
        /// use pllm_types::bounded_canonical::borrowed::NativeFrame;
        /// let original = serde_json::json!({"outer": [{"inner": [true]}]});
        /// let shallow = serde_json::json!(null);
        /// let limits = Limits { max_backing_bytes: 100_000, max_work: 100_000,
        ///     max_workspace_bytes: usize::MAX, max_json_nodes: 100_000,
        ///     max_json_payload_bytes: 100_000, max_json_string_bytes: 100_000,
        ///     max_json_key_bytes: 100_000, max_json_depth: 16 };
        /// resources_for_slots(17).unwrap().check(limits).unwrap();
        /// let mut frames = [const { NativeFrame::empty() }; 17];
        /// {
        ///     let mut first = Census::new(&mut frames, limits).unwrap();
        ///     {
        ///         let report = first.json(&original).unwrap();
        ///         assert!(report.usage().json.depth > 1);
        ///     } // original report dropped
        ///     {
        ///         let report = first.json(&shallow).unwrap();
        ///         assert_eq!(report.backing_bytes(), 0);
        ///     } // shallow report dropped; deeper slots still borrow original
        /// } // first Census dropped, not the caller's frame pool
        /// drop(original); // cannot free an earlier owner before pool reuse
        /// let mut second = Census::new(&mut frames, limits).unwrap();
        /// assert_eq!(second.json(&shallow).unwrap().backing_bytes(), 0);
        /// ```
        pub struct Census<'a, 'w> {
            frames: &'w mut [NativeFrame<'a>],
            limits: Limits,
            usage: Usage,
            input: Option<Input<'a>>,
            header: Option<Header>,
            json_workspace_bytes: usize,
            failed: bool,
        }

        impl<'a, 'w> Census<'a, 'w> {
            pub fn new(frames: &'w mut [NativeFrame<'a>], limits: Limits) -> Result<Self, Error> {
                let quote = resources_for_slots(frames.len())?;
                quote.check(limits)?;
                if frames.is_empty() {
                    return Err(Error::Json(json::Error::WorkspaceTooSmall));
                }
                Ok(Self {
                    frames,
                    limits,
                    usage: Usage::default(),
                    input: None,
                    header: None,
                    json_workspace_bytes: quote.json.logical_workspace_bytes,
                    failed: false,
                })
            }

            /// Diagnostic counters only. After an error these describe partial
            /// progress, not a successful owner census or usable report.
            pub fn usage(&self) -> Usage {
                self.usage
            }

            /// Latest immutable binding, not completion evidence. On failure,
            /// only a successful Report (never this accessor) certifies a pass.
            pub fn input(&self) -> Option<Input<'a>> {
                self.input
            }

            pub fn json(&mut self, value: &'a Value) -> Result<Report<'a>, Error> {
                self.run(Input::Value(value))
            }
            pub fn graph(&mut self, graph: &'a DecoderGraph) -> Result<Report<'a>, Error> {
                self.run(Input::Graph(graph))
            }
            pub fn plan(&mut self, plan: &'a DecoderPlan) -> Result<Report<'a>, Error> {
                self.run(Input::Plan(plan))
            }

            fn step(&mut self) -> Result<(), Error> {
                let work = add(self.usage.work, 1)?;
                if work > self.limits.max_work {
                    return Err(Error::WorkLimit);
                }
                self.usage.dto_steps = add(self.usage.dto_steps, 1)?;
                self.usage.work = work;
                Ok(())
            }

            fn run(&mut self, input: Input<'a>) -> Result<Report<'a>, Error> {
                if self.failed {
                    return Err(Error::Poisoned);
                }
                self.failed = true;
                self.input = Some(input);
                let mut backing = Backing::new(self.limits.max_backing_bytes);
                self.step()?;
                // Exactly one initialization per admitted pass, including reuse.
                self.header = Some(Header {
                    graphs: 0, methods: 0, states: 0, operations: 0,
                    input_refs: 0, dimensions: 0, containers: 0, entries: 0,
                    text_bytes: 0, key_bytes: 0, json_values: 0,
                });
                match input {
                    Input::Value(value) => self.json_body(value, &mut backing)?,
                    Input::Graph(graph) => self.graph_body(graph, &mut backing)?,
                    Input::Plan(plan) => self.plan_body(plan, &mut backing)?,
                }
                self.usage.completed_passes = add(self.usage.completed_passes, 1)?;
                // Complete every fallible counter transition before take. No
                // replacement zero header and no extra Option adapter/tag read.
                let header = match self.header.take() {
                    Some(header) => header,
                    None => return Err(Error::Poisoned),
                };
                self.failed = false;
                Ok(Report {
                    input,
                    backing_bytes: backing.bytes,
                    usage: self.usage,
                    header,
                })
            }

            fn plan_body(
                &mut self,
                plan: &'a DecoderPlan,
                backing: &mut Backing,
            ) -> Result<(), Error> {
                let DecoderPlan {
                    schema_version,
                    model_family,
                    adapter,
                    config_digest,
                    transformations,
                    prefill,
                    decode,
                    token_feedback: _,
                } = plan;
                // Dispatch's existing charged step: tag + four lengths + R/W.
                match &mut self.header {
                    Some(header) => {
                        header.text_bytes = add(header.text_bytes,
                            add(add(schema_version.len(), model_family.len())?,
                                add(adapter.len(), config_digest.as_str().len())?)?)?;
                    }
                    None => return Err(Error::Poisoned),
                }
                backing
                    .add(schema_version.capacity())
                    .map_err(backing_error)?;
                backing
                    .add(model_family.capacity())
                    .map_err(backing_error)?;
                backing.add(adapter.capacity()).map_err(backing_error)?;
                backing
                    .add(config_digest.backing_capacity_bytes())
                    .map_err(backing_error)?;
                backing
                    .array::<AppliedMethod>(transformations.capacity())
                    .map_err(backing_error)?;
                self.step()?;
                match &mut self.header {
                    Some(header) => header.containers = add(header.containers, 1)?,
                    None => return Err(Error::Poisoned),
                }
                for method in transformations {
                    self.step()?;
                    let AppliedMethod {
                        component,
                        implementation,
                        method_id,
                        input_digest,
                        configuration_digest,
                    } = method;
                    // tag + five lengths + two counter reads/two writes = 10.
                    match &mut self.header {
                        Some(header) => {
                            header.methods = add(header.methods, 1)?;
                            header.text_bytes = add(header.text_bytes,
                                add(add(component.len(), implementation.len())?,
                                    add(method_id.len(), add(input_digest.as_str().len(),
                                        configuration_digest.as_str().len())?)?)?)?;
                        }
                        None => return Err(Error::Poisoned),
                    }
                    backing.add(component.capacity()).map_err(backing_error)?;
                    backing
                        .add(implementation.capacity())
                        .map_err(backing_error)?;
                    backing.add(method_id.capacity()).map_err(backing_error)?;
                    backing
                        .add(input_digest.backing_capacity_bytes())
                        .map_err(backing_error)?;
                    backing
                        .add(configuration_digest.backing_capacity_bytes())
                        .map_err(backing_error)?;
                }
                self.graph_body(prefill, backing)?;
                self.graph_body(decode, backing)
            }

            fn graph_body(
                &mut self,
                graph: &'a DecoderGraph,
                backing: &mut Backing,
            ) -> Result<(), Error> {
                let DecoderGraph {
                    mode: _,
                    batch: _,
                    query_sequence: _,
                    maximum_key_sequence: _,
                    operations,
                    state_inputs,
                    state_outputs,
                    output,
                } = graph;
                self.step()?;
                match &mut self.header {
                    Some(header) => {
                        header.graphs = add(header.graphs, 1)?;
                        header.text_bytes = add(header.text_bytes, output.len())?;
                    }
                    None => return Err(Error::Poisoned),
                }
                backing.add(output.capacity()).map_err(backing_error)?;
                backing
                    .array::<ModelOperation>(operations.capacity())
                    .map_err(backing_error)?;
                self.step()?;
                match &mut self.header {
                    Some(header) => header.containers = add(header.containers, 1)?,
                    None => return Err(Error::Poisoned),
                }
                for operation in operations {
                    self.step()?;
                    let ModelOperation {
                        id,
                        operator: _,
                        layer: _,
                        state_kind: _,
                        inputs,
                        output_shape,
                        attributes,
                    } = operation;
                    match &mut self.header {
                        Some(header) => {
                            header.operations = add(header.operations, 1)?;
                            header.text_bytes = add(header.text_bytes, id.len())?;
                            header.dimensions = add(header.dimensions, output_shape.len())?;
                        }
                        None => return Err(Error::Poisoned),
                    }
                    backing.add(id.capacity()).map_err(backing_error)?;
                    backing
                        .array::<String>(inputs.capacity())
                        .map_err(backing_error)?;
                    self.step()?;
                    match &mut self.header {
                        Some(header) => header.containers = add(header.containers, 1)?,
                        None => return Err(Error::Poisoned),
                    }
                    for input in inputs {
                        self.step()?;
                        match &mut self.header {
                            Some(header) => {
                                header.input_refs = add(header.input_refs, 1)?;
                                header.text_bytes = add(header.text_bytes, input.len())?;
                            }
                            None => return Err(Error::Poisoned),
                        }
                        backing.add(input.capacity()).map_err(backing_error)?;
                    }
                    backing
                        .array::<u64>(output_shape.capacity())
                        .map_err(backing_error)?;
                    self.json_body(attributes, backing)?;
                }
                for states in [state_inputs, state_outputs] {
                    self.step()?;
                    match &mut self.header {
                        Some(header) => header.containers = add(header.containers, 1)?,
                        None => return Err(Error::Poisoned),
                    }
                    backing
                        .array::<StateTensor>(states.capacity())
                        .map_err(backing_error)?;
                    for state in states {
                        self.step()?;
                        let StateTensor {
                            id,
                            layer: _,
                            kind: _,
                            shape,
                            maximum_sequence: _,
                        } = state;
                        match &mut self.header {
                            Some(header) => {
                                header.states = add(header.states, 1)?;
                                header.text_bytes = add(header.text_bytes, id.len())?;
                                header.dimensions = add(header.dimensions, shape.len())?;
                            }
                            None => return Err(Error::Poisoned),
                        }
                        backing.add(id.capacity()).map_err(backing_error)?;
                        backing
                            .array::<u64>(shape.capacity())
                            .map_err(backing_error)?;
                    }
                }
                Ok(())
            }

            fn json_body(&mut self, value: &'a Value, backing: &mut Backing) -> Result<(), Error> {
                self.step()?;
                let limits = json::Limits {
                    max_nodes: self
                        .limits
                        .max_json_nodes
                        .checked_sub(self.usage.json.nodes)
                        .ok_or(Error::Overflow)?,
                    max_depth: add(self.limits.max_json_depth.min(MAX_JSON_DEPTH), 1)?,
                    max_bytes: self
                        .limits
                        .max_json_payload_bytes
                        .checked_sub(self.usage.json.bytes)
                        .ok_or(Error::Overflow)?,
                    max_string_bytes: self.limits.max_json_string_bytes,
                    max_key_bytes: self.limits.max_json_key_bytes,
                    max_work: self
                        .limits
                        .max_work
                        .checked_sub(self.usage.work)
                        .ok_or(Error::Overflow)?,
                    max_workspace_bytes: self.json_workspace_bytes,
                };
                let mut walk =
                    Traversal::new_native(value, &mut *self.frames, limits).map_err(json_error)?;
                let header = &mut self.header;
                let outcome = loop {
                    match walk.next_event() {
                        Ok(Some(event)) => {
                            if let Err(error) = charge_event(backing, header, event) {
                                break Err(error);
                            }
                        }
                        Ok(None) => break Ok(()),
                        Err(error) => break Err(json_error(error)),
                    }
                };
                let usage = walk.usage();
                // No other DTO work runs while walk holds the remaining global
                // allowance; merging once cannot lend that allowance twice.
                self.usage.work = add(self.usage.work, usage.work)?;
                self.usage.json.work = add(self.usage.json.work, usage.work)?;
                self.usage.json.nodes = add(self.usage.json.nodes, usage.nodes)?;
                self.usage.json.bytes = add(self.usage.json.bytes, usage.bytes)?;
                self.usage.json.depth = self.usage.json.depth.max(usage.depth);
                self.usage.json.object_candidates =
                    add(self.usage.json.object_candidates, usage.object_candidates)?;
                outcome
            }
        }

        fn charge_event(
            backing: &mut Backing,
            header: &mut Option<Header>,
            event: Event<'_>,
        ) -> Result<(), Error> {
            // One direct Option tag read per event, no accessor/adaptor scan.
            match header {
                Some(header) => match event {
                    Event::Key { key, .. } => {
                        header.key_bytes = add(header.key_bytes, key.len())?;
                        backing.add(key.capacity()).map_err(backing_error)
                    }
                    Event::Value { value, .. } => {
                        header.json_values = add(header.json_values, 1)?;
                        match value {
                            Value::String(text) => {
                                header.text_bytes = add(header.text_bytes, text.len())?;
                                backing.add(text.capacity()).map_err(backing_error)
                            }
                            Value::Array(values) => {
                                header.containers = add(header.containers, 1)?;
                                header.entries = add(header.entries, values.len())?;
                                backing.array::<Value>(values.capacity()).map_err(backing_error)
                            }
                            Value::Object(values) => {
                                header.containers = add(header.containers, 1)?;
                                header.entries = add(header.entries, values.len())?;
                                let bytes = values
                                    .len()
                                    .max(1)
                                    .checked_mul(
                                        super::checked_tree_node_bytes::<(String, Value)>()
                                            .map_err(backing_error)?,
                                    )
                                    .ok_or(Error::Backing(super::Error::Overflow))?;
                                backing.add(bytes).map_err(backing_error)
                            }
                            Value::Null | Value::Bool(_) | Value::Number(_) => Ok(()),
                        }
                    }
                },
                None => Err(Error::Poisoned),
            }
        }

        #[cfg(test)]
        #[path = "constructor_header_tests.rs"]
        mod constructor_header_tests;
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn accumulation_overflow_and_limit_fail_without_updating_total() {
            let mut census = Census::new(usize::MAX);
            census.add(usize::MAX).unwrap();
            assert_eq!(census.add(1), Err(Error::Overflow));
            assert_eq!(census.bytes, usize::MAX);
            let mut census = Census::new(10);
            census.add(9).unwrap();
            assert_eq!(census.add(2), Err(Error::ByteLimit));
            assert_eq!(census.bytes, 9);
            census.add(1).unwrap();
        }
    }
}

/// Validated public phase metadata, not native capability or resource admission.
/// The retained/padded extent is constant; only causal activity grows per phase.
/// No serialized plan field, graph construction, or allocation is involved.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecoderPhaseGeometry {
    input_tokens: usize,
    outputs: usize,
    padded_rows: usize,
}

impl DecoderPhaseGeometry {
    pub fn input_tokens(self) -> usize {
        self.input_tokens
    }
    pub fn outputs(self) -> usize {
        self.outputs
    }
    pub fn padded_rows(self) -> usize {
        self.padded_rows
    }

    /// Logical causal prefix, also the next feedback position when another
    /// phase remains. This is not the number of rows to allocate or price.
    pub fn active_rows(self, phase: usize) -> Option<usize> {
        if phase >= self.outputs {
            return None;
        }
        self.input_tokens.checked_add(phase)
    }
}

#[cfg(test)]
#[path = "decoder_phase_geometry_tests.rs"]
mod decoder_phase_geometry_tests;

impl DecoderPlan {
    /// Validate request geometry independently of method-specific limits. Even
    /// valid metadata must still pass native capability and cost admission.
    pub fn validated_phase_geometry(
        input_tokens: usize,
        outputs: usize,
    ) -> Option<DecoderPhaseGeometry> {
        if input_tokens == 0 || outputs == 0 {
            return None;
        }
        let padded_rows = input_tokens.checked_add(outputs - 1)?;
        Some(DecoderPhaseGeometry {
            input_tokens,
            outputs,
            padded_rows,
        })
    }

    pub fn digest(&self) -> Digest {
        canonical_digest("pllm.decoder_plan.v1", self)
    }

    pub fn validate(&self) -> Result<(), ModelError> {
        if self.schema_version != DECODER_PLAN_SCHEMA_VERSION {
            return Err(ModelError::Incomplete(format!(
                "unsupported decoder plan schema_version {}",
                self.schema_version
            )));
        }
        if self.prefill.mode != DecoderMode::Prefill || self.decode.mode != DecoderMode::Decode {
            return Err(ModelError::Incomplete(
                "decoder plan prefill/decode modes are misplaced".into(),
            ));
        }
        validate_graph(&self.prefill)?;
        validate_graph(&self.decode)?;
        if !self.token_feedback {
            return Err(ModelError::Incomplete(
                "decoder plan omits token feedback".into(),
            ));
        }
        for graph in [&self.prefill, &self.decode] {
            if graph.operations.last().map(|operation| operation.operator)
                != Some(ModelOperator::TokenFeedback)
            {
                return Err(ModelError::Incomplete(
                    "decoder graph final operation is not token feedback".into(),
                ));
            }
        }
        let dense_qwen = matches!(self.model_family.as_str(), "qwen2" | "qwen3" | "llama");
        if self.model_family == "gemma4_text" || dense_qwen {
            validate_state_transition(self)?;
        }
        if dense_qwen {
            validate_dense_qwen_semantics(self)?;
        }
        cache::validate_transformation(self)?;
        absolute_position_decoder::validate_plan(self)?;
        Ok(())
    }
}

pub fn lower_model_json(
    bytes: &[u8],
    workload: DecoderWorkload,
) -> Result<DecoderPlan, ModelError> {
    source_mappings::lower_json(bytes, workload, None)
}

/// Apply a source-mapped expansion budget before constructing either graph.
/// Configuration byte admission remains the caller's responsibility.
pub fn lower_model_json_with_budget(
    bytes: &[u8],
    workload: DecoderWorkload,
    budget: DecoderExpansionBudget,
) -> Result<DecoderPlan, ModelError> {
    source_mappings::lower_json(bytes, workload, Some(budget))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecoderWorkload {
    pub batch: u64,
    pub max_input_tokens: u64,
    pub max_new_tokens: u64,
}

pub fn lower_qwen_decoder(
    config: &QwenConfig,
    workload: DecoderWorkload,
) -> Result<DecoderPlan, ModelError> {
    config.validate()?;
    let digest = canonical_digest("pllm.qwen_config.v1", config);
    lower_dense_decoder(
        &DenseDecoderConfig {
            model_family: &config.model_type,
            adapter: "pllm.qwen2.v1",
            hidden_size: config.hidden_size,
            intermediate_size: config.intermediate_size,
            num_hidden_layers: config.num_hidden_layers,
            num_attention_heads: config.num_attention_heads,
            num_key_value_heads: config.num_key_value_heads,
            vocab_size: config.vocab_size,
            max_position_embeddings: config.max_position_embeddings,
            head_dim: config.head_dim(),
            rms_norm_eps: &config.rms_norm_eps,
            rope_theta: config.rope_theta,
            rope_frequency_scaling: None,
            tie_word_embeddings: config.tie_word_embeddings,
            attention_bias: true,
            qk_norm: false,
            config_digest: digest,
        },
        workload,
    )
}

fn lower_qwen3_decoder(
    config: &Qwen3Config,
    workload: DecoderWorkload,
) -> Result<DecoderPlan, ModelError> {
    config.validate()?;
    let digest = canonical_digest("pllm.qwen3_config.v1", config);
    lower_dense_decoder(
        &DenseDecoderConfig {
            model_family: &config.model_type,
            adapter: "pllm.qwen3.v1",
            hidden_size: config.hidden_size,
            intermediate_size: config.intermediate_size,
            num_hidden_layers: config.num_hidden_layers,
            num_attention_heads: config.num_attention_heads,
            num_key_value_heads: config.num_key_value_heads,
            vocab_size: config.vocab_size,
            max_position_embeddings: config.max_position_embeddings,
            head_dim: config.head_dim,
            rms_norm_eps: &config.rms_norm_eps,
            rope_theta: config.rope_theta,
            rope_frequency_scaling: None,
            tie_word_embeddings: config.tie_word_embeddings,
            attention_bias: false,
            qk_norm: true,
            config_digest: digest,
        },
        workload,
    )
}

fn lower_dense_decoder(
    config: &DenseDecoderConfig<'_>,
    workload: DecoderWorkload,
) -> Result<DecoderPlan, ModelError> {
    if workload.batch == 0 || workload.max_input_tokens == 0 || workload.max_new_tokens == 0 {
        return Err(ModelError::InvalidConfig(
            "decoder workload bounds must be nonzero".into(),
        ));
    }
    let total = workload
        .max_input_tokens
        .checked_add(workload.max_new_tokens)
        .ok_or_else(|| ModelError::InvalidConfig("decoder token bound overflowed".into()))?;
    if total > config.max_position_embeddings {
        return Err(ModelError::InvalidConfig(format!(
            "decoder requires {total} positions but model permits {}",
            config.max_position_embeddings
        )));
    }
    let state_capacity = total - 1;
    let plan = DecoderPlan {
        schema_version: DECODER_PLAN_SCHEMA_VERSION.into(),
        model_family: config.model_family.into(),
        adapter: config.adapter.into(),
        config_digest: config.config_digest.clone(),
        transformations: Vec::new(),
        prefill: lower_graph(
            config,
            DecoderMode::Prefill,
            workload.batch,
            workload.max_input_tokens,
            workload.max_input_tokens,
            state_capacity,
        ),
        decode: lower_graph(
            config,
            DecoderMode::Decode,
            workload.batch,
            1,
            state_capacity,
            state_capacity,
        ),
        token_feedback: true,
    };
    plan.validate()?;
    Ok(plan)
}

fn lower_graph(
    config: &DenseDecoderConfig<'_>,
    mode: DecoderMode,
    batch: u64,
    query_sequence: u64,
    maximum_key_sequence: u64,
    state_capacity: u64,
) -> DecoderGraph {
    let hidden = config.hidden_size;
    let heads = u64::from(config.num_attention_heads);
    let kv_heads = u64::from(config.num_key_value_heads);
    let head_dim = config.head_dim;
    let attention_width = heads * head_dim;
    let hidden_shape = vec![batch, query_sequence, hidden];
    let attention_hidden_shape = vec![batch, query_sequence, attention_width];
    let q_shape = vec![batch, heads, query_sequence, head_dim];
    let kv_query_shape = vec![batch, kv_heads, query_sequence, head_dim];
    let kv_state_shape = vec![batch, kv_heads, state_capacity, head_dim];
    let kv_view_shape = vec![batch, kv_heads, maximum_key_sequence, head_dim];
    let score_shape = vec![batch, heads, query_sequence, maximum_key_sequence];
    let mut operations = Vec::new();
    push(
        &mut operations,
        "token_lookup",
        ModelOperator::TokenLookup,
        &["input.tokens"],
        hidden_shape.clone(),
        json!({"weight": "model.embed_tokens.weight"}),
    );
    let mut hidden_input = "token_lookup".to_owned();
    let mut state_inputs = Vec::new();
    let mut state_outputs = Vec::new();
    for layer in 0..config.num_hidden_layers {
        let prefix = format!("layer.{layer}");
        let residual = hidden_input.clone();
        let input_norm = format!("{prefix}.input_norm");
        push(
            &mut operations,
            &input_norm,
            ModelOperator::RmsNorm,
            &[&hidden_input],
            hidden_shape.clone(),
            json!({"epsilon": config.rms_norm_eps, "weight": format!("model.layers.{layer}.input_layernorm.weight"), "weight_offset": 0}),
        );
        let q_linear = format!("{prefix}.q_linear");
        let k_linear = format!("{prefix}.k_linear");
        let v_linear = format!("{prefix}.v_linear");
        let q = format!("{prefix}.q_heads");
        let k = format!("{prefix}.k_heads");
        let v = format!("{prefix}.v_heads");
        linear(
            &mut operations,
            &q_linear,
            &input_norm,
            attention_hidden_shape.clone(),
            layer,
            "q_proj",
            config.attention_bias,
        );
        linear(
            &mut operations,
            &k_linear,
            &input_norm,
            vec![batch, query_sequence, kv_heads * head_dim],
            layer,
            "k_proj",
            config.attention_bias,
        );
        linear(
            &mut operations,
            &v_linear,
            &input_norm,
            vec![batch, query_sequence, kv_heads * head_dim],
            layer,
            "v_proj",
            config.attention_bias,
        );
        push(
            &mut operations,
            &q,
            ModelOperator::Reshape,
            &[&q_linear],
            q_shape.clone(),
            json!({"layout": "batch_heads_sequence_feature"}),
        );
        push(
            &mut operations,
            &k,
            ModelOperator::Reshape,
            &[&k_linear],
            kv_query_shape.clone(),
            json!({"layout": "batch_heads_sequence_feature"}),
        );
        push(
            &mut operations,
            &v,
            ModelOperator::Reshape,
            &[&v_linear],
            kv_query_shape.clone(),
            json!({"layout": "batch_heads_sequence_feature"}),
        );
        let q_rope_input = if config.qk_norm {
            let q_norm = format!("{prefix}.q_norm");
            push(
                &mut operations,
                &q_norm,
                ModelOperator::RmsNorm,
                &[&q],
                q_shape.clone(),
                json!({"epsilon": config.rms_norm_eps, "weight": format!("model.layers.{layer}.self_attn.q_norm.weight"), "weight_offset": 0}),
            );
            q_norm
        } else {
            q.clone()
        };
        let k_rope_input = if config.qk_norm {
            let k_norm = format!("{prefix}.k_norm");
            push(
                &mut operations,
                &k_norm,
                ModelOperator::RmsNorm,
                &[&k],
                kv_query_shape.clone(),
                json!({"epsilon": config.rms_norm_eps, "weight": format!("model.layers.{layer}.self_attn.k_norm.weight"), "weight_offset": 0}),
            );
            k_norm
        } else {
            k.clone()
        };
        let rope_q = format!("{prefix}.rope_q");
        let rope_k = format!("{prefix}.rope_k");
        push(
            &mut operations,
            &rope_q,
            ModelOperator::RotaryEmbedding,
            &[&q_rope_input, "input.positions"],
            q_shape.clone(),
            dense_rope_attributes(
                config.rope_theta,
                head_dim,
                config.rope_frequency_scaling.as_ref(),
            ),
        );
        push(
            &mut operations,
            &rope_k,
            ModelOperator::RotaryEmbedding,
            &[&k_rope_input, "input.positions"],
            kv_query_shape.clone(),
            dense_rope_attributes(
                config.rope_theta,
                head_dim,
                config.rope_frequency_scaling.as_ref(),
            ),
        );
        let key_state = format!("state.layer.{layer}.key");
        let value_state = format!("state.layer.{layer}.value");
        if mode == DecoderMode::Decode {
            state_inputs.push(StateTensor {
                id: key_state.clone(),
                layer: Some(u64::from(layer)),
                kind: StateKind::Key,
                shape: kv_state_shape.clone(),
                maximum_sequence: state_capacity,
            });
            state_inputs.push(StateTensor {
                id: value_state.clone(),
                layer: Some(u64::from(layer)),
                kind: StateKind::Value,
                shape: kv_state_shape.clone(),
                maximum_sequence: state_capacity,
            });
        }
        let key_append = format!("{prefix}.key_append");
        let value_append = format!("{prefix}.value_append");
        full_kv_cache_update(
            &mut operations,
            &key_append,
            &key_state,
            &rope_k,
            kv_state_shape.clone(),
            state_capacity,
            maximum_key_sequence,
            mode,
            StateKind::Key,
        );
        full_kv_cache_update(
            &mut operations,
            &value_append,
            &value_state,
            &v,
            kv_state_shape.clone(),
            state_capacity,
            maximum_key_sequence,
            mode,
            StateKind::Value,
        );
        state_outputs.push(StateTensor {
            id: key_append.clone(),
            layer: Some(u64::from(layer)),
            kind: StateKind::Key,
            shape: kv_state_shape.clone(),
            maximum_sequence: state_capacity,
        });
        state_outputs.push(StateTensor {
            id: value_append.clone(),
            layer: Some(u64::from(layer)),
            kind: StateKind::Value,
            shape: kv_state_shape.clone(),
            maximum_sequence: state_capacity,
        });
        let key_view = format!("{prefix}.key_view");
        let value_view = format!("{prefix}.value_view");
        full_kv_cache_view(
            &mut operations,
            &key_view,
            &key_append,
            kv_view_shape.clone(),
            maximum_key_sequence,
            StateKind::Key,
        );
        full_kv_cache_view(
            &mut operations,
            &value_view,
            &value_append,
            kv_view_shape.clone(),
            maximum_key_sequence,
            StateKind::Value,
        );
        let scores = format!("{prefix}.attention_scores");
        let scaled = format!("{prefix}.attention_scale");
        let masked = format!("{prefix}.causal_mask");
        let probabilities = format!("{prefix}.softmax");
        let values = format!("{prefix}.attention_values");
        let attention_hidden = format!("{prefix}.attention_hidden");
        push(
            &mut operations,
            &scores,
            ModelOperator::AttentionScores,
            &[&rope_q, &key_view],
            score_shape.clone(),
            json!({"group_size": heads / kv_heads}),
        );
        push(
            &mut operations,
            &scaled,
            ModelOperator::AttentionScale,
            &[&scores],
            score_shape.clone(),
            json!({"head_dim": head_dim}),
        );
        push(
            &mut operations,
            &masked,
            ModelOperator::CausalMask,
            &[&scaled, "input.positions"],
            score_shape.clone(),
            json!({}),
        );
        push(
            &mut operations,
            &probabilities,
            ModelOperator::Softmax,
            &[&masked],
            score_shape.clone(),
            json!({"axis": -1}),
        );
        push(
            &mut operations,
            &values,
            ModelOperator::AttentionValues,
            &[&probabilities, &value_view],
            q_shape.clone(),
            json!({"group_size": heads / kv_heads}),
        );
        push(
            &mut operations,
            &attention_hidden,
            ModelOperator::Reshape,
            &[&values],
            attention_hidden_shape.clone(),
            json!({"layout": "batch_sequence_hidden"}),
        );
        let o = format!("{prefix}.o_proj");
        linear(
            &mut operations,
            &o,
            &attention_hidden,
            hidden_shape.clone(),
            layer,
            "o_proj",
            false,
        );
        let attention_residual = format!("{prefix}.attention_residual");
        push(
            &mut operations,
            &attention_residual,
            ModelOperator::ResidualAdd,
            &[&residual, &o],
            hidden_shape.clone(),
            json!({}),
        );
        let post_norm = format!("{prefix}.post_norm");
        push(
            &mut operations,
            &post_norm,
            ModelOperator::RmsNorm,
            &[&attention_residual],
            hidden_shape.clone(),
            json!({"epsilon": config.rms_norm_eps, "weight": format!("model.layers.{layer}.post_attention_layernorm.weight"), "weight_offset": 0}),
        );
        let gate = format!("{prefix}.gate_proj");
        let up = format!("{prefix}.up_proj");
        let silu = format!("{prefix}.silu");
        let multiplied = format!("{prefix}.gated_multiply");
        let down = format!("{prefix}.down_proj");
        let intermediate_shape = vec![batch, query_sequence, config.intermediate_size];
        linear(
            &mut operations,
            &gate,
            &post_norm,
            intermediate_shape.clone(),
            layer,
            "gate_proj",
            false,
        );
        linear(
            &mut operations,
            &up,
            &post_norm,
            intermediate_shape.clone(),
            layer,
            "up_proj",
            false,
        );
        push(
            &mut operations,
            &silu,
            ModelOperator::Silu,
            &[&gate],
            intermediate_shape.clone(),
            json!({}),
        );
        push(
            &mut operations,
            &multiplied,
            ModelOperator::Multiply,
            &[&silu, &up],
            intermediate_shape,
            json!({}),
        );
        linear(
            &mut operations,
            &down,
            &multiplied,
            hidden_shape.clone(),
            layer,
            "down_proj",
            false,
        );
        let mlp_residual = format!("{prefix}.mlp_residual");
        push(
            &mut operations,
            &mlp_residual,
            ModelOperator::ResidualAdd,
            &[&attention_residual, &down],
            hidden_shape.clone(),
            json!({}),
        );
        hidden_input = mlp_residual;
    }
    push(
        &mut operations,
        "final_norm",
        ModelOperator::RmsNorm,
        &[&hidden_input],
        hidden_shape,
        json!({"epsilon": config.rms_norm_eps, "weight": "model.norm.weight", "weight_offset": 0}),
    );
    if mode == DecoderMode::Prefill {
        push(
            &mut operations,
            "last_hidden",
            ModelOperator::LastToken,
            &["final_norm", "input.sequence_lengths"],
            vec![batch, config.hidden_size],
            json!({
                "axis": 1,
                "selection": "last_valid",
                "valid_lengths_input": "input.sequence_lengths"
            }),
        );
    } else {
        push(
            &mut operations,
            "last_hidden",
            ModelOperator::LastToken,
            &["final_norm"],
            vec![batch, config.hidden_size],
            json!({"axis": 1}),
        );
    }
    push(
        &mut operations,
        "output_head",
        ModelOperator::OutputHead,
        &["last_hidden"],
        vec![batch, config.vocab_size],
        json!({
            "weight": if config.tie_word_embeddings { "model.embed_tokens.weight" } else { "lm_head.weight" },
            "tied": config.tie_word_embeddings,
            "input_layout": "batch_hidden",
            "output_layout": "batch_vocabulary",
            "compute_dtype": "model_native",
            "output_dtype": "model_native"
        }),
    );
    push(
        &mut operations,
        "token_selection",
        ModelOperator::GreedyTokenSelection,
        &["output_head"],
        vec![batch],
        json!({"policy": "pllm.greedy.v1", "source": "execution_policy"}),
    );
    push(
        &mut operations,
        "token_feedback",
        ModelOperator::TokenFeedback,
        &["token_selection"],
        vec![batch, 1],
        json!({"policy": "pllm.greedy.v1", "source": "execution_policy"}),
    );
    DecoderGraph {
        mode,
        batch,
        query_sequence,
        maximum_key_sequence,
        operations,
        state_inputs,
        state_outputs,
        output: "token_feedback".into(),
    }
}

fn dense_rope_attributes(theta: u64, head_dim: u64, frequency_scaling: Option<&Value>) -> Value {
    let mut attributes = json!({
        "theta": theta,
        "rotary_dimensions": head_dim,
        "pairing": "split_half",
        "position_policy": "sequential_absolute",
        "coefficient_profile": "pllm.numeric.rope.q30.libm.v1",
        "input_layout": "batch_heads_sequence_feature",
        "output_layout": "batch_heads_sequence_feature",
        "tail_policy": "unchanged"
    });
    if let Some(scaling) = frequency_scaling {
        attributes["coefficient_profile"] = json!(rotary_scale::WAVELENGTH_COEFFICIENT_PROFILE);
        attributes["frequency_scaling"] = scaling.clone();
    }
    attributes
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn full_kv_cache_update(
    operations: &mut Vec<ModelOperation>,
    id: &str,
    state: &str,
    current: &str,
    shape: Vec<u64>,
    state_capacity: u64,
    maximum_sequence: u64,
    mode: DecoderMode,
    kind: StateKind,
) {
    let attributes = json!({
        "state": state,
        "mode": if mode == DecoderMode::Prefill { "initialize" } else { "append" },
        "state_capacity": state_capacity,
        "state_layout": "batch_kv_heads_sequence_feature",
        "absolute_write_positions_input": "input.positions",
        "padding_mask_input": "input.attention_mask",
        "valid_lengths_input": "input.sequence_lengths",
        "attention_domain": {
            "layout": "batch_kv_heads_sequence_feature",
            "maximum_sequence": maximum_sequence,
            "includes_current": true
        }
    });
    if mode == DecoderMode::Prefill {
        push(
            operations,
            id,
            ModelOperator::KvCacheAppend,
            &[
                current,
                "input.positions",
                "input.attention_mask",
                "input.sequence_lengths",
            ],
            shape,
            attributes,
        );
    } else {
        push(
            operations,
            id,
            ModelOperator::KvCacheAppend,
            &[
                state,
                current,
                "input.positions",
                "input.attention_mask",
                "input.sequence_lengths",
            ],
            shape,
            attributes,
        );
    }
    operations
        .last_mut()
        .expect("cache update was pushed")
        .state_kind = Some(kind);
}

pub(crate) fn full_kv_cache_view(
    operations: &mut Vec<ModelOperation>,
    id: &str,
    input: &str,
    shape: Vec<u64>,
    maximum_sequence: u64,
    kind: StateKind,
) {
    push(
        operations,
        id,
        ModelOperator::CacheSuffix,
        &[
            input,
            "input.positions",
            "input.attention_mask",
            "input.sequence_lengths",
        ],
        shape,
        json!({
            "axis": 2,
            "maximum_sequence": maximum_sequence,
            "semantics": "visible_valid_prefix",
            "absolute_write_positions_input": "input.positions",
            "padding_mask_input": "input.attention_mask",
            "valid_lengths_input": "input.sequence_lengths"
        }),
    );
    operations
        .last_mut()
        .expect("cache view was pushed")
        .state_kind = Some(kind);
}

fn linear(
    operations: &mut Vec<ModelOperation>,
    id: &str,
    input: &str,
    shape: Vec<u64>,
    layer: u32,
    name: &str,
    has_bias: bool,
) {
    let section = if matches!(name, "gate_proj" | "up_proj" | "down_proj") {
        "mlp"
    } else {
        "self_attn"
    };
    let stem = format!("model.layers.{layer}.{section}.{name}");
    let bias = has_bias.then(|| format!("{stem}.bias"));
    push(
        operations,
        id,
        ModelOperator::Linear,
        &[input],
        shape,
        json!({"weight": format!("{stem}.weight"), "bias": bias}),
    );
}

fn push(
    operations: &mut Vec<ModelOperation>,
    id: &str,
    operator: ModelOperator,
    inputs: &[&str],
    output_shape: Vec<u64>,
    attributes: Value,
) {
    operations.push(ModelOperation {
        id: id.into(),
        operator,
        layer: id
            .strip_prefix("layer.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|value| value.parse().ok()),
        state_kind: None,
        inputs: inputs.iter().map(|value| (*value).into()).collect(),
        output_shape,
        attributes,
    });
}

fn validate_graph(graph: &DecoderGraph) -> Result<(), ModelError> {
    if graph.batch == 0 || graph.query_sequence == 0 || graph.maximum_key_sequence == 0 {
        return Err(ModelError::Incomplete(
            "graph bounds must be nonzero".into(),
        ));
    }
    if graph.maximum_key_sequence < graph.query_sequence {
        return Err(ModelError::Incomplete(
            "maximum key sequence is shorter than query sequence".into(),
        ));
    }
    if graph.mode == DecoderMode::Decode && graph.query_sequence != 1 {
        return Err(ModelError::Incomplete(
            "decode graph query sequence must equal one".into(),
        ));
    }
    let mut available: BTreeSet<String> = [
        "input.tokens".into(),
        "input.positions".into(),
        "input.attention_mask".into(),
        "input.sequence_lengths".into(),
    ]
    .into_iter()
    .collect();
    let mut shapes = BTreeMap::<String, Vec<u64>>::new();
    let mut state_input_ids = BTreeSet::new();
    let mut state_input_slots = BTreeSet::new();
    for state in &graph.state_inputs {
        validate_state(state)?;
        validate_state_bounds(graph, state)?;
        if !state_input_ids.insert(state.id.clone())
            || !state_input_slots.insert((state.layer, state.kind))
            || available.contains(&state.id)
        {
            return Err(ModelError::Incomplete(format!(
                "duplicate state input id {}",
                state.id
            )));
        }
        available.insert(state.id.clone());
        shapes.insert(state.id.clone(), state.shape.clone());
    }
    for operation in &graph.operations {
        if operation.id.is_empty() || available.contains(&operation.id) {
            return Err(ModelError::Incomplete(format!(
                "duplicate or empty operation id {}",
                operation.id
            )));
        }
        if operation.output_shape.is_empty() || operation.output_shape.contains(&0) {
            return Err(ModelError::Incomplete(format!(
                "operation {} has an empty output dimension",
                operation.id
            )));
        }
        for input in &operation.inputs {
            if !available.contains(input) {
                return Err(ModelError::Incomplete(format!(
                    "operation {} references unavailable input {input}",
                    operation.id
                )));
            }
        }
        validate_operation(graph.mode, operation, &shapes)?;
        available.insert(operation.id.clone());
        shapes.insert(operation.id.clone(), operation.output_shape.clone());
    }
    let mut state_output_ids = BTreeSet::new();
    let mut state_output_slots = BTreeSet::new();
    for state in &graph.state_outputs {
        validate_state(state)?;
        validate_state_bounds(graph, state)?;
        if state_input_ids.contains(&state.id)
            || !state_output_ids.insert(state.id.clone())
            || !state_output_slots.insert((state.layer, state.kind))
        {
            return Err(ModelError::Incomplete(format!(
                "duplicate state output id {}",
                state.id
            )));
        }
        if !available.contains(&state.id) {
            return Err(ModelError::Incomplete(format!(
                "state output {} is unavailable",
                state.id
            )));
        }
    }
    if !available.contains(&graph.output)
        || graph.operations.last().map(|operation| &operation.id) != Some(&graph.output)
    {
        return Err(ModelError::Incomplete(
            "graph output is not its final operation".into(),
        ));
    }
    Ok(())
}

fn validate_state(state: &StateTensor) -> Result<(), ModelError> {
    if state.id.is_empty() || state.shape.is_empty() || state.shape.contains(&0) {
        return Err(ModelError::Incomplete(format!(
            "state {} has invalid shape or id",
            state.id
        )));
    }
    if matches!(state.kind, StateKind::Key | StateKind::Value) {
        if state.shape.len() != 4 {
            return Err(ModelError::Incomplete(format!(
                "KV state {} must have rank four",
                state.id
            )));
        }
        if state.maximum_sequence != state.shape[2] {
            return Err(ModelError::Incomplete(format!(
                "state {} maximum_sequence differs from its sequence dimension",
                state.id
            )));
        }
    }
    if state.kind == StateKind::CacheIndices
        && (state.shape.len() != 2 || state.maximum_sequence != state.shape[1])
    {
        return Err(ModelError::Incomplete(format!(
            "cache-index state {} must have rank two with a matching keep bound",
            state.id
        )));
    }
    Ok(())
}

fn validate_state_bounds(graph: &DecoderGraph, state: &StateTensor) -> Result<(), ModelError> {
    if state.shape.first().copied() != Some(graph.batch) {
        return Err(ModelError::Incomplete(format!(
            "state {} exceeds graph bounds",
            state.id
        )));
    }
    Ok(())
}

fn validate_operation(
    graph_mode: DecoderMode,
    operation: &ModelOperation,
    shapes: &BTreeMap<String, Vec<u64>>,
) -> Result<(), ModelError> {
    if !operation.attributes.is_object() {
        return Err(ModelError::Incomplete(format!(
            "operation {} attributes must be an object",
            operation.id
        )));
    }
    let expected_arity = match operation.operator {
        ModelOperator::GeluErf | ModelOperator::Tanh | ModelOperator::AttentionMask => {
            return Err(ModelError::Unsupported("encoder-only operator in decoder graph".into()));
        }
        ModelOperator::TokenLookup => Some(1),
        ModelOperator::Reshape
        | ModelOperator::LayerNorm
        | ModelOperator::RmsNorm
        | ModelOperator::Linear
        | ModelOperator::AttentionScale
        | ModelOperator::Softmax
        | ModelOperator::Silu
        | ModelOperator::GeluTanh
        | ModelOperator::OutputHead
        | ModelOperator::GreedyTokenSelection
        | ModelOperator::TokenFeedback
        | ModelOperator::Scale
        | ModelOperator::Slice
        | ModelOperator::Softcap
        | ModelOperator::Permute
        | ModelOperator::Sigmoid
        | ModelOperator::GatedDeltaDecay
        | ModelOperator::SecureTopK
        | ModelOperator::ClusterBounds
        | ModelOperator::SharedIndices => Some(1),
        ModelOperator::StateInitialize => Some(0),
        ModelOperator::RotaryEmbedding
        | ModelOperator::AttentionScores
        | ModelOperator::AttentionValues
        | ModelOperator::ResidualAdd
        | ModelOperator::Multiply
        | ModelOperator::CausalConvolution
        | ModelOperator::ConvolutionStateUpdate
        | ModelOperator::RmsNormGated
        | ModelOperator::AttentionImportance
        | ModelOperator::ClusterSimilarity
        | ModelOperator::SecureGather => Some(2),
        ModelOperator::CacheActiveIndices => Some(3),
        ModelOperator::GatedDeltaRule | ModelOperator::GatedDeltaStateUpdate => Some(6),
        ModelOperator::LastToken => None,
        ModelOperator::KvCacheAppend | ModelOperator::CausalMask | ModelOperator::CacheSuffix => {
            None
        }
    };
    if expected_arity.is_some_and(|arity| operation.inputs.len() != arity) {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid input arity",
            operation.id
        )));
    }
    let attributes = operation.attributes.as_object().expect("checked above");
    let required = match operation.operator {
        ModelOperator::LayerNorm => &[
            "epsilon",
            "weight",
            "bias",
            "axis",
            "variance",
            "compute_dtype",
        ][..],
        ModelOperator::RmsNorm => &["epsilon", "weight", "weight_offset"][..],
        ModelOperator::Linear | ModelOperator::TokenLookup | ModelOperator::OutputHead => {
            &["weight"][..]
        }
        ModelOperator::RotaryEmbedding => &["theta"][..],
        ModelOperator::KvCacheAppend => &["state"][..],
        ModelOperator::AttentionScores | ModelOperator::AttentionValues => &["group_size"][..],
        ModelOperator::AttentionScale => {
            if attributes.contains_key("factor") {
                &["factor"][..]
            } else {
                &["head_dim"][..]
            }
        }
        ModelOperator::Softmax | ModelOperator::LastToken => &["axis"][..],
        ModelOperator::Slice => &["axis", "start", "end", "squeeze"][..],
        ModelOperator::Scale => &["factor"][..],
        ModelOperator::Softcap => &["cap"][..],
        ModelOperator::CacheSuffix => &["axis", "maximum_sequence"][..],
        ModelOperator::Permute => &["permutation"][..],
        ModelOperator::GatedDeltaDecay => &["a_log", "dt_bias", "formula"][..],
        ModelOperator::CausalConvolution | ModelOperator::ConvolutionStateUpdate => {
            &["weight", "kernel_size"][..]
        }
        ModelOperator::GatedDeltaRule | ModelOperator::GatedDeltaStateUpdate => {
            &["qk_l2_normalize", "query_scale"][..]
        }
        ModelOperator::RmsNormGated => &["epsilon", "weight", "activation"][..],
        ModelOperator::StateInitialize => &["initial_value", "dtype"][..],
        ModelOperator::CacheActiveIndices => &[
            "static_keep",
            "prefill_maximum_sequence",
            "candidate_bound",
            "semantics",
        ][..],
        _ => &[][..],
    };
    if required.iter().any(|key| !attributes.contains_key(*key)) {
        return Err(ModelError::Incomplete(format!(
            "operation {} omits required attributes",
            operation.id
        )));
    }
    if matches!(
        operation.operator,
        ModelOperator::Softmax | ModelOperator::Slice
    ) {
        let axis = attributes
            .get("axis")
            .and_then(Value::as_i64)
            .ok_or_else(|| {
                ModelError::Incomplete(format!("operation {} has invalid axis", operation.id))
            })?;
        let rank = if operation.operator == ModelOperator::Slice {
            operation
                .inputs
                .first()
                .and_then(|id| shapes.get(id))
                .map(Vec::len)
        } else {
            Some(operation.output_shape.len())
        };
        let rank = i64::try_from(rank.unwrap_or(0)).map_err(|_| {
            ModelError::Incomplete(format!("operation {} rank overflowed", operation.id))
        })?;
        if axis < -rank || axis >= rank {
            return Err(ModelError::Incomplete(format!(
                "operation {} axis is out of range",
                operation.id
            )));
        }
    }
    match operation.operator {
        ModelOperator::LayerNorm => {
            transformer_blocks::validate_layer_norm(operation, shapes)?
        }
        ModelOperator::TokenLookup => {
            transformer_blocks::embedding(operation).map_err(|_| {
                ModelError::Incomplete("invalid or ambiguous embedding domain contract".into())
            })?;
        }
        ModelOperator::Linear | ModelOperator::OutputHead => {
            let input = operation.inputs.first().and_then(|id| shapes.get(id))
                .and_then(|shape| shape.last()).copied().unwrap_or(0);
            let output = operation.output_shape.last().copied().unwrap_or(0);
            if input == 0 || output == 0 ||
                transformer_blocks::projection_dimensions(operation, input, output).is_none() {
                return Err(ModelError::Incomplete("invalid projection checkpoint layout contract".into()));
            }
        }
        ModelOperator::Reshape => validate_reshape(operation, shapes)?,
        ModelOperator::Permute => validate_permute(operation, shapes)?,
        ModelOperator::RotaryEmbedding => validate_rotary_embedding(operation, shapes)?,
        ModelOperator::KvCacheAppend => validate_cache_update(graph_mode, operation, shapes)?,
        ModelOperator::CacheSuffix => validate_cache_suffix(operation, shapes)?,
        ModelOperator::CacheActiveIndices => validate_cache_active_indices(operation)?,
        ModelOperator::CausalMask => validate_causal_mask(operation)?,
        ModelOperator::AttentionScores | ModelOperator::AttentionValues => {
            validate_attention_operation(operation, shapes)?;
        }
        ModelOperator::LastToken => validate_last_token(operation, shapes)?,
        _ => {}
    }
    if operation.operator == ModelOperator::CacheSuffix {
        let maximum = attributes
            .get("maximum_sequence")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if maximum == 0 || operation.output_shape.len() != 4 || operation.output_shape[2] != maximum
        {
            return Err(ModelError::Incomplete(format!(
                "operation {} has invalid cache suffix bound",
                operation.id
            )));
        }
    }
    if matches!(
        operation.operator,
        ModelOperator::Scale | ModelOperator::AttentionScale
    ) && !attributes.get("factor").is_some_and(Value::is_object)
        && attributes.contains_key("factor")
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid exact scale factor",
            operation.id
        )));
    }
    if operation.operator == ModelOperator::Slice {
        let start = attributes.get("start").and_then(Value::as_u64);
        let end = attributes.get("end").and_then(Value::as_u64);
        if !attributes.get("squeeze").is_some_and(Value::is_boolean)
            || start.zip(end).is_none_or(|(start, end)| start >= end)
        {
            return Err(ModelError::Incomplete(format!(
                "operation {} has invalid slice bounds",
                operation.id
            )));
        }
        let input = operation
            .inputs
            .first()
            .and_then(|id| shapes.get(id))
            .ok_or_else(|| {
                ModelError::Incomplete(format!("operation {} has no slice source", operation.id))
            })?;
        let axis = attributes["axis"].as_i64().expect("validated axis");
        let rank = i64::try_from(input.len())
            .map_err(|_| ModelError::Incomplete("slice rank overflowed".into()))?;
        let index = usize::try_from(if axis < 0 { rank + axis } else { axis }).map_err(|_| {
            ModelError::Incomplete(format!(
                "operation {} slice axis exceeds its source",
                operation.id
            ))
        })?;
        let (start, end) = start.zip(end).expect("validated bounds");
        let squeezed = attributes["squeeze"].as_bool().expect("validated squeeze");
        if index >= input.len() || end > input[index] || (squeezed && end - start != 1) {
            return Err(ModelError::Incomplete(format!(
                "operation {} slice exceeds its source",
                operation.id
            )));
        }
        let mut expected = input.clone();
        if squeezed {
            expected.remove(index);
        } else {
            expected[index] = end - start;
        }
        if operation.output_shape != expected {
            return Err(ModelError::Incomplete(format!(
                "operation {} slice output differs from its source",
                operation.id
            )));
        }
    }
    if operation.operator == ModelOperator::Softcap
        && attributes
            .get("cap")
            .and_then(Value::as_f64)
            .is_none_or(|cap| cap <= 0.0)
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid softcap",
            operation.id
        )));
    }
    Ok(())
}

fn validate_rotary_embedding(
    operation: &ModelOperation,
    shapes: &BTreeMap<String, Vec<u64>>,
) -> Result<(), ModelError> {
    let attributes = operation.attributes.as_object().expect("validated object");
    let input_shape = operation
        .inputs
        .first()
        .and_then(|input| shapes.get(input))
        .ok_or_else(|| {
            ModelError::Incomplete(format!(
                "operation {} rotary input shape is unavailable",
                operation.id
            ))
        })?;
    if operation.inputs.get(1).map(String::as_str) != Some("input.positions")
        || input_shape.len() != 4
        || operation.output_shape != *input_shape
        || attributes
            .get("theta")
            .and_then(Value::as_u64)
            .is_none_or(|theta| theta == 0)
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid rotary shape or dependencies",
            operation.id
        )));
    }
    if let Some(rotary_dimensions) = attributes.get("rotary_dimensions") {
        let rotary_dimensions = rotary_dimensions.as_u64().ok_or_else(|| {
            ModelError::Incomplete(format!(
                "operation {} has invalid rotary dimensions",
                operation.id
            ))
        })?;
        if rotary_dimensions == 0
            || rotary_dimensions % 2 != 0
            || rotary_dimensions > input_shape[3]
        {
            return Err(ModelError::Incomplete(format!(
                "operation {} has invalid rotary dimensions",
                operation.id
            )));
        }
    }
    let descriptor_keys = [
        "pairing",
        "position_policy",
        "coefficient_profile",
        "input_layout",
        "output_layout",
        "tail_policy",
    ];
    let common_descriptor = attributes.get("pairing").and_then(Value::as_str) == Some("split_half")
        && attributes.get("position_policy").and_then(Value::as_str) == Some("sequential_absolute");
    let q30_descriptor = common_descriptor
        && !attributes.contains_key("frequency_scaling")
        && attributes
            .get("coefficient_profile")
            .and_then(Value::as_str)
            == Some("pllm.numeric.rope.q30.libm.v1")
        && attributes.get("input_layout").and_then(Value::as_str)
            == Some("batch_heads_sequence_feature")
        && attributes.get("output_layout").and_then(Value::as_str)
            == Some("batch_heads_sequence_feature")
        && attributes.get("tail_policy").and_then(Value::as_str) == Some("unchanged");
    let wavelength_descriptor =
        rotary_scale::valid_wavelength_attributes(&operation.attributes, input_shape);
    let per_frequency_descriptor = common_descriptor
        && attributes.keys().all(|key| {
            [
                "theta",
                "rotary_dimensions",
                "rope_type",
                "pairing",
                "position_policy",
                "coefficient_profile",
                "input_layout",
                "output_layout",
                "tail_policy",
                "frequency_scaling",
            ]
            .contains(&key.as_str())
        })
        && attributes
            .get("coefficient_profile")
            .and_then(Value::as_str)
            == Some(rotary_scale::PER_FREQUENCY_COEFFICIENT_PROFILE)
        && attributes.get("input_layout").and_then(Value::as_str)
            == Some("batch_heads_sequence_feature")
        && attributes.get("output_layout").and_then(Value::as_str)
            == Some("batch_heads_sequence_feature")
        && attributes.get("tail_policy").and_then(Value::as_str) == Some("unchanged")
        && attributes.get("rope_type").and_then(Value::as_str) == Some("longrope")
        && attributes.get("partial_rotary_factor").is_none()
        && attributes.get("output_dtype").is_none()
        && attributes.get("frequency_scaling").is_some_and(|scale| {
            attributes
                .get("rotary_dimensions")
                .and_then(Value::as_u64)
                .is_some_and(|width| rotary_scale::valid_per_frequency_descriptor(scale, width))
        });
    let bfloat16_descriptor = common_descriptor
        && !attributes.contains_key("frequency_scaling")
        && attributes
            .get("coefficient_profile")
            .and_then(Value::as_str)
            == Some("pllm.numeric.rope.bfloat16_stepwise.v1")
        && attributes.get("input_layout").and_then(Value::as_str)
            == Some("batch_sequence_heads_feature")
        && attributes.get("output_layout").and_then(Value::as_str)
            == Some("batch_sequence_heads_feature")
        && attributes.get("tail_policy").and_then(Value::as_str)
            == Some("zero_frequency_pass_through")
        && attributes.get("numeric_semantics").and_then(Value::as_str) == Some("bfloat16_stepwise")
        && attributes
            .get("frequency_compute_dtype")
            .and_then(Value::as_str)
            == Some("float32")
        && attributes.get("output_dtype").and_then(Value::as_str) == Some("bfloat16")
        && attributes.get("attention_scaling")
            == Some(&serde_json::json!({"numerator": 1, "denominator": 1}));
    let bounded_fraction = || {
        let fraction = attributes.get("partial_rotary_factor")?;
        let numerator = fraction.get("numerator")?.as_u64()?;
        let denominator = fraction.get("denominator")?.as_u64()?;
        (numerator > 0 && denominator >= numerator).then_some((numerator, denominator))
    };
    let bounded_bfloat16_descriptor = bfloat16_descriptor
        && bounded_fraction().is_some_and(|(numerator, denominator)| {
            let head = input_shape[3];
            match attributes.get("rope_type").and_then(Value::as_str) {
                Some("default") => numerator == denominator,
                Some("proportional") => {
                    numerator < denominator
                        && head
                            .checked_mul(numerator)
                            .is_some_and(|value| value / denominator / 2 > 0)
                }
                _ => false,
            }
        });
    let text_mrope_descriptor = attributes.len() == 7
        && attributes.get("rope_type").and_then(Value::as_str) == Some("default")
        && attributes.get("position_policy").and_then(Value::as_str)
            == Some("text_replicated_axes")
        && attributes.get("mrope_interleaved") == Some(&Value::Bool(true))
        && attributes
            .get("theta")
            .and_then(Value::as_f64)
            .is_some_and(|value| value.is_finite() && (1.0..=1e12).contains(&value))
        && operation
            .inputs
            .get(1)
            .is_some_and(|id| id == "input.positions")
        && attributes
            .get("rotary_dimensions")
            .and_then(Value::as_u64)
            .is_some_and(|width| {
                let expected = match attributes
                    .get("partial_rotary_factor")
                    .and_then(Value::as_str)
                {
                    Some("0.25") if input_shape[3] % 4 == 0 => input_shape[3] / 4,
                    Some("1") => input_shape[3],
                    _ => return false,
                };
                width == expected
                    && attributes
                        .get("mrope_section")
                        .and_then(Value::as_array)
                        .is_some_and(|sections| {
                            sections.len() == 3
                                && sections
                                    .iter()
                                    .try_fold(0_u64, |sum, part| sum.checked_add(part.as_u64()?))
                                    == Some(width / 2)
                        })
            });
    if (descriptor_keys
        .iter()
        .any(|key| attributes.contains_key(*key))
        || attributes.get("output_dtype").and_then(Value::as_str) == Some("bfloat16")
        || attributes.get("numeric_semantics").and_then(Value::as_str) == Some("bfloat16_stepwise"))
        && !(q30_descriptor
            || wavelength_descriptor
            || per_frequency_descriptor
            || bounded_bfloat16_descriptor
            || text_mrope_descriptor)
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid rotary descriptors",
            operation.id
        )));
    }
    Ok(())
}

fn validate_last_token(
    operation: &ModelOperation,
    shapes: &BTreeMap<String, Vec<u64>>,
) -> Result<(), ModelError> {
    if !matches!(operation.inputs.len(), 1 | 2) {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid input arity",
            operation.id
        )));
    }
    let input_shape = shapes.get(&operation.inputs[0]).ok_or_else(|| {
        ModelError::Incomplete(format!(
            "operation {} has no declared input shape",
            operation.id
        ))
    })?;
    let axis = operation.attributes["axis"].as_i64().ok_or_else(|| {
        ModelError::Incomplete(format!("operation {} has invalid axis", operation.id))
    })?;
    let rank = i64::try_from(input_shape.len()).map_err(|_| {
        ModelError::Incomplete(format!("operation {} rank overflowed", operation.id))
    })?;
    if rank < 2 || axis < -rank || axis >= rank {
        return Err(ModelError::Incomplete(format!(
            "operation {} axis is out of range",
            operation.id
        )));
    }
    let normalized_axis =
        usize::try_from(if axis < 0 { rank + axis } else { axis }).map_err(|_| {
            ModelError::Incomplete(format!("operation {} has invalid axis", operation.id))
        })?;
    let mut expected_shape = input_shape.clone();
    expected_shape.remove(normalized_axis);
    if operation.output_shape != expected_shape {
        return Err(ModelError::Incomplete(format!(
            "operation {} output shape does not remove its selected axis",
            operation.id
        )));
    }
    let attributes = operation.attributes.as_object().expect("validated above");
    if operation.inputs.len() == 1 {
        if attributes.contains_key("selection") || attributes.contains_key("valid_lengths_input") {
            return Err(ModelError::Incomplete(format!(
                "operation {} has contradictory fixed-last metadata",
                operation.id
            )));
        }
    } else if operation.inputs[1] != "input.sequence_lengths"
        || attributes.get("selection").and_then(Value::as_str) != Some("last_valid")
        || attributes
            .get("valid_lengths_input")
            .and_then(Value::as_str)
            != Some("input.sequence_lengths")
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid length-aware selection",
            operation.id
        )));
    }
    Ok(())
}

fn validate_reshape(
    operation: &ModelOperation,
    shapes: &BTreeMap<String, Vec<u64>>,
) -> Result<(), ModelError> {
    let Some(input_shape) = operation.inputs.first().and_then(|input| shapes.get(input)) else {
        return Ok(());
    };
    let input_elements = input_shape.iter().try_fold(1_u128, |size, dimension| {
        size.checked_mul(u128::from(*dimension))
    });
    let output_elements = operation
        .output_shape
        .iter()
        .try_fold(1_u128, |size, dimension| {
            size.checked_mul(u128::from(*dimension))
        });
    if input_elements.is_none() || input_elements != output_elements {
        return Err(ModelError::Incomplete(format!(
            "operation {} reshape element counts differ or overflow",
            operation.id
        )));
    }
    Ok(())
}

fn validate_permute(
    operation: &ModelOperation,
    shapes: &BTreeMap<String, Vec<u64>>,
) -> Result<(), ModelError> {
    let permutation = operation
        .attributes
        .get("permutation")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ModelError::Incomplete(format!(
                "operation {} has invalid permutation",
                operation.id
            ))
        })?;
    let rank = operation.output_shape.len();
    if permutation.len() != rank {
        return Err(ModelError::Incomplete(format!(
            "operation {} permutation rank differs",
            operation.id
        )));
    }
    let mut axes = BTreeSet::new();
    let parsed = permutation
        .iter()
        .map(|axis| axis.as_u64().and_then(|axis| usize::try_from(axis).ok()))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            ModelError::Incomplete(format!(
                "operation {} has invalid permutation",
                operation.id
            ))
        })?;
    if parsed
        .iter()
        .any(|axis| *axis >= rank || !axes.insert(*axis))
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} permutation is not a rank bijection",
            operation.id
        )));
    }
    if let Some(input_shape) = operation.inputs.first().and_then(|input| shapes.get(input)) {
        if input_shape.len() != rank
            || parsed.iter().enumerate().any(|(output_axis, input_axis)| {
                operation.output_shape[output_axis] != input_shape[*input_axis]
            })
        {
            return Err(ModelError::Incomplete(format!(
                "operation {} permutation shape is inconsistent",
                operation.id
            )));
        }
    }
    Ok(())
}

fn validate_attention_operation(
    operation: &ModelOperation,
    shapes: &BTreeMap<String, Vec<u64>>,
) -> Result<(), ModelError> {
    if operation.output_shape.len() != 4 {
        return Err(ModelError::Incomplete(format!(
            "operation {} attention output must have rank four",
            operation.id
        )));
    }
    let group_size = operation
        .attributes
        .get("group_size")
        .and_then(Value::as_u64)
        .filter(|size| *size != 0)
        .ok_or_else(|| {
            ModelError::Incomplete(format!(
                "operation {} attention group_size must be a nonzero u64",
                operation.id
            ))
        })?;
    let Some(left) = operation.inputs.first().and_then(|input| shapes.get(input)) else {
        return Ok(());
    };
    let Some(right) = operation.inputs.get(1).and_then(|input| shapes.get(input)) else {
        return Ok(());
    };
    if left.len() != 4 || !matches!(right.len(), 4 | 5) {
        return Err(ModelError::Incomplete(format!(
            "operation {} attention input ranks are invalid",
            operation.id
        )));
    }
    let key_sequence = right[right.len() - 2];
    let feature = right[right.len() - 1];
    let valid = left[0] == right[0]
        && (right.len() == 4 || left[2] == right[2])
        && left[1] > 0
        && right[1] > 0
        && left[1].checked_rem(right[1]) == Some(0)
        && left[1].checked_div(right[1]) == Some(group_size)
        && match operation.operator {
            ModelOperator::AttentionScores => {
                left[3] == feature
                    && operation.output_shape == [left[0], left[1], left[2], key_sequence]
            }
            ModelOperator::AttentionValues => {
                left[3] == key_sequence
                    && operation.output_shape == [left[0], left[1], left[2], feature]
            }
            _ => true,
        };
    if !valid {
        return Err(ModelError::Incomplete(format!(
            "operation {} attention shapes are inconsistent",
            operation.id
        )));
    }
    Ok(())
}

#[cfg(test)]
mod attention_contract_tests;

fn validate_cache_update(
    graph_mode: DecoderMode,
    operation: &ModelOperation,
    shapes: &BTreeMap<String, Vec<u64>>,
) -> Result<(), ModelError> {
    let attributes = operation.attributes.as_object().expect("validated object");
    let Some(mode) = attributes.get("mode").and_then(Value::as_str) else {
        return if operation.inputs.len() == 2 {
            Ok(())
        } else {
            Err(ModelError::Incomplete(format!(
                "operation {} legacy cache append has invalid arity",
                operation.id
            )))
        };
    };
    let (expected_mode, expected_arity, current_index) = match graph_mode {
        DecoderMode::Prefill => ("initialize", 4, 0),
        DecoderMode::Decode => ("append", 5, 1),
    };
    if mode != expected_mode
        || operation.inputs.len() != expected_arity
        || operation.inputs[current_index + 1] != "input.positions"
        || operation.inputs[current_index + 2] != "input.attention_mask"
        || operation.inputs[current_index + 3] != "input.sequence_lengths"
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} cache mode or dependencies are invalid",
            operation.id
        )));
    }
    let state = attributes
        .get("state")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ModelError::Incomplete(format!("operation {} omits state slot", operation.id))
        })?;
    if graph_mode == DecoderMode::Decode && operation.inputs[0] != state {
        return Err(ModelError::Incomplete(format!(
            "operation {} does not consume its declared state slot",
            operation.id
        )));
    }
    let current_shape = shapes
        .get(&operation.inputs[current_index])
        .ok_or_else(|| {
            ModelError::Incomplete(format!(
                "operation {} current KV shape is unavailable",
                operation.id
            ))
        })?;
    if current_shape.len() != 4 || !matches!(operation.output_shape.len(), 4 | 5) {
        return Err(ModelError::Incomplete(format!(
            "operation {} cache ranks are invalid",
            operation.id
        )));
    }
    let state_capacity = attributes
        .get("state_capacity")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if state_capacity == 0 {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid state capacity",
            operation.id
        )));
    }
    let attention_domain = attributes
        .get("attention_domain")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            ModelError::Incomplete(format!(
                "operation {} has invalid attention domain",
                operation.id
            ))
        })?;
    let attention_maximum = attention_domain
        .get("maximum_sequence")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if attributes.get("state_layout").and_then(Value::as_str)
        != Some("batch_kv_heads_sequence_feature")
        || attributes
            .get("absolute_write_positions_input")
            .and_then(Value::as_str)
            != Some("input.positions")
        || attributes.get("padding_mask_input").and_then(Value::as_str)
            != Some("input.attention_mask")
        || attributes
            .get("valid_lengths_input")
            .and_then(Value::as_str)
            != Some("input.sequence_lengths")
        || attention_maximum == 0
        || attention_domain
            .get("includes_current")
            .and_then(Value::as_bool)
            != Some(true)
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid cache descriptors",
            operation.id
        )));
    }
    if operation.output_shape.len() == 4 {
        if attention_domain.get("layout").and_then(Value::as_str)
            != Some("batch_kv_heads_sequence_feature")
            || attention_maximum > state_capacity
            || operation.output_shape
                != [
                    current_shape[0],
                    current_shape[1],
                    state_capacity,
                    current_shape[3],
                ]
        {
            return Err(ModelError::Incomplete(format!(
                "operation {} has invalid sequence cache shape",
                operation.id
            )));
        }
    } else if attention_domain.get("layout").and_then(Value::as_str)
        != Some("batch_kv_heads_query_window_feature")
        || operation.output_shape[0] != current_shape[0]
        || operation.output_shape[1] != current_shape[1]
        || operation.output_shape[2] != current_shape[2]
        || operation.output_shape[3] != attention_maximum
        || operation.output_shape[4] != current_shape[3]
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid window cache shape",
            operation.id
        )));
    }
    if graph_mode == DecoderMode::Decode {
        let state_shape = shapes.get(state).ok_or_else(|| {
            ModelError::Incomplete(format!(
                "operation {} state shape is unavailable",
                operation.id
            ))
        })?;
        if state_shape.len() != 4
            || state_shape
                != &[
                    current_shape[0],
                    current_shape[1],
                    state_capacity,
                    current_shape[3],
                ]
        {
            return Err(ModelError::Incomplete(format!(
                "operation {} state shape differs from its capacity",
                operation.id
            )));
        }
    }
    Ok(())
}

fn validate_cache_suffix(
    operation: &ModelOperation,
    shapes: &BTreeMap<String, Vec<u64>>,
) -> Result<(), ModelError> {
    let attributes = operation.attributes.as_object().expect("validated object");
    if operation.inputs.len() != 4
        || operation.inputs[1] != "input.positions"
        || operation.inputs[2] != "input.attention_mask"
        || operation.inputs[3] != "input.sequence_lengths"
        || operation.output_shape.len() != 4
        || attributes
            .get("absolute_write_positions_input")
            .and_then(Value::as_str)
            != Some("input.positions")
        || attributes.get("padding_mask_input").and_then(Value::as_str)
            != Some("input.attention_mask")
        || attributes
            .get("valid_lengths_input")
            .and_then(Value::as_str)
            != Some("input.sequence_lengths")
        || operation
            .inputs
            .first()
            .and_then(|input| shapes.get(input))
            .is_none()
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid cache suffix contract",
            operation.id
        )));
    }
    let input_shape = shapes.get(&operation.inputs[0]).expect("validated above");
    let maximum_sequence = attributes
        .get("maximum_sequence")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let valid_shape = if input_shape.len() == 4 {
        attributes.get("axis").and_then(Value::as_u64) == Some(2)
            && attributes.get("semantics").and_then(Value::as_str) == Some("visible_valid_prefix")
            && operation.output_shape
                == [
                    input_shape[0],
                    input_shape[1],
                    maximum_sequence,
                    input_shape[3],
                ]
            && maximum_sequence <= input_shape[2]
    } else if input_shape.len() == 5 {
        attributes.get("axis").and_then(Value::as_u64) == Some(3)
            && attributes.get("output_axis").and_then(Value::as_u64) == Some(2)
            && attributes.get("semantics").and_then(Value::as_str)
                == Some("persist_last_valid_past_tokens")
            && operation.output_shape
                == [
                    input_shape[0],
                    input_shape[1],
                    maximum_sequence,
                    input_shape[4],
                ]
            && maximum_sequence <= input_shape[3]
    } else {
        false
    };
    if maximum_sequence == 0 || !valid_shape {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid cache suffix shape",
            operation.id
        )));
    }
    Ok(())
}

fn validate_cache_active_indices(operation: &ModelOperation) -> Result<(), ModelError> {
    let attributes = operation.attributes.as_object().expect("validated object");
    if operation.inputs[1] != "input.positions"
        || operation.inputs[2] != "input.sequence_lengths"
        || operation.output_shape.len() != 2
        || attributes.get("semantics").and_then(Value::as_str)
            != Some("static_plus_generated_global_positions")
        || attributes.get("candidate_bound").and_then(Value::as_u64)
            != operation.output_shape.get(1).copied()
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid active cache indices contract",
            operation.id
        )));
    }
    Ok(())
}

fn validate_causal_mask(operation: &ModelOperation) -> Result<(), ModelError> {
    if operation.inputs.len() == 2 {
        return Ok(());
    }
    let attributes = operation.attributes.as_object().expect("validated object");
    if operation.inputs.len() == 3 {
        if operation.inputs[1] != "input.positions"
            || attributes
                .get("cache_positions_input")
                .and_then(Value::as_str)
                != operation.inputs.get(2).map(String::as_str)
            || attributes
                .get("selection_semantics")
                .and_then(Value::as_str)
                != Some("global_token_positions")
        {
            return Err(ModelError::Incomplete(format!(
                "operation {} has invalid selected-position causal mask",
                operation.id
            )));
        }
        return Ok(());
    }
    if operation.inputs.len() != 4
        || operation.inputs[1] != "input.positions"
        || operation.inputs[2] != "input.attention_mask"
        || operation.inputs[3] != "input.sequence_lengths"
        || attributes.get("padding_mask_input").and_then(Value::as_str)
            != Some("input.attention_mask")
        || attributes
            .get("valid_lengths_input")
            .and_then(Value::as_str)
            != Some("input.sequence_lengths")
        || !attributes.contains_key("cache_validity")
    {
        return Err(ModelError::Incomplete(format!(
            "operation {} has invalid causal mask dependencies",
            operation.id
        )));
    }
    Ok(())
}

fn validate_state_transition(plan: &DecoderPlan) -> Result<(), ModelError> {
    let prefill = state_slots(&plan.prefill.state_outputs)?;
    let decode = state_slots(&plan.decode.state_inputs)?;
    if prefill.len() != decode.len()
        || prefill
            .keys()
            .any(|slot| prefill.get(slot) != decode.get(slot))
    {
        return Err(ModelError::Incomplete(
            "prefill outputs and decode inputs have incompatible state slots".into(),
        ));
    }
    if !plan.prefill.state_inputs.is_empty() {
        return Err(ModelError::Incomplete(
            "prefill must initialize caches without state inputs".into(),
        ));
    }
    for (graph, producer_mode) in [(&plan.prefill, "initialize"), (&plan.decode, "append")] {
        for state in &graph.state_outputs {
            let producer = graph
                .operations
                .iter()
                .find(|operation| operation.id == state.id)
                .ok_or_else(|| {
                    ModelError::Incomplete(format!("state output {} has no producer", state.id))
                })?;
            if producer.layer != state.layer
                || producer.state_kind != Some(state.kind)
                || producer.output_shape != state.shape
            {
                return Err(ModelError::Incomplete(format!(
                    "state output {} producer descriptor differs",
                    state.id
                )));
            }
            if state.kind == StateKind::CacheIndices {
                let valid_producer = match graph.mode {
                    DecoderMode::Prefill => producer.operator == ModelOperator::SecureTopK,
                    DecoderMode::Decode => {
                        producer.operator == ModelOperator::SharedIndices
                            && producer.attributes.get("mode").and_then(Value::as_str)
                                == Some("carry")
                    }
                };
                if !valid_producer {
                    return Err(ModelError::Incomplete(format!(
                        "state output {} has invalid cache-index producer",
                        state.id
                    )));
                }
                continue;
            }
            let update = if producer.operator == ModelOperator::CacheSuffix {
                graph
                    .operations
                    .iter()
                    .find(|operation| operation.id == producer.inputs[0])
            } else {
                Some(producer)
            }
            .ok_or_else(|| {
                ModelError::Incomplete(format!("state output {} cache update is missing", state.id))
            })?;
            if update.operator != ModelOperator::KvCacheAppend
                || update.attributes.get("mode").and_then(Value::as_str) != Some(producer_mode)
                || update
                    .attributes
                    .get("state_capacity")
                    .and_then(Value::as_u64)
                    != Some(state.maximum_sequence)
            {
                return Err(ModelError::Incomplete(format!(
                    "state output {} has invalid cache producer mode",
                    state.id
                )));
            }
        }
    }
    for state in &plan.decode.state_inputs {
        if state.kind == StateKind::CacheIndices {
            if !plan.decode.operations.iter().any(|operation| {
                operation.operator == ModelOperator::SharedIndices
                    && operation.state_kind == Some(StateKind::CacheIndices)
                    && operation.attributes.get("mode").and_then(Value::as_str) == Some("carry")
                    && operation.inputs.first() == Some(&state.id)
            }) {
                return Err(ModelError::Incomplete(format!(
                    "decode state input {} is not consumed by its carry",
                    state.id
                )));
            }
            continue;
        }
        if !plan.decode.operations.iter().any(|operation| {
            operation.operator == ModelOperator::KvCacheAppend
                && operation.attributes.get("mode").and_then(Value::as_str) == Some("append")
                && operation.attributes.get("state").and_then(Value::as_str) == Some(&state.id)
                && operation.inputs.first() == Some(&state.id)
        }) {
            return Err(ModelError::Incomplete(format!(
                "decode state input {} is not consumed by its append",
                state.id
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Eq, PartialEq)]
struct DenseQwenOutputContract {
    head_attributes: Value,
    input_shape: Vec<u64>,
    output_shape: Vec<u64>,
    selection_attributes: Value,
    selection_shape: Vec<u64>,
    feedback_attributes: Value,
    feedback_shape: Vec<u64>,
}

fn validate_dense_qwen_semantics(plan: &DecoderPlan) -> Result<(), ModelError> {
    let qwen3 = plan.model_family == "qwen3";
    let projection = if qwen3 {
        DenseAttentionProjection::Normalized
    } else if plan.model_family == "qwen2" {
        DenseAttentionProjection::Biased
    } else {
        DenseAttentionProjection::BiasFree
    };
    let epsilon = validate_dense_qwen_epsilon(plan)?;
    let theta = validate_dense_qwen_theta(plan)?;
    let mut output_contract = None;
    for graph in [&plan.prefill, &plan.decode] {
        let layers = graph
            .operations
            .iter()
            .filter_map(|operation| operation.layer)
            .collect::<BTreeSet<_>>();
        if layers.iter().copied().ne(0..layers.len() as u64) {
            return Err(ModelError::Incomplete(
                "dense Qwen layers must be contiguous from zero".into(),
            ));
        }
        let expected_norms = if qwen3 {
            layers.len() * 4 + 1
        } else {
            layers.len() * 2 + 1
        };
        if graph
            .operations
            .iter()
            .filter(|operation| operation.operator == ModelOperator::AttentionScores)
            .count()
            != layers.len()
            || graph
                .operations
                .iter()
                .filter(|operation| operation.operator == ModelOperator::AttentionValues)
                .count()
                != layers.len()
            || graph
                .operations
                .iter()
                .filter(|operation| operation.operator == ModelOperator::RotaryEmbedding)
                .count()
                != layers.len() * 2
            || graph
                .operations
                .iter()
                .filter(|operation| operation.operator == ModelOperator::RmsNorm)
                .count()
                != expected_norms
        {
            return Err(ModelError::Incomplete(
                "dense Qwen graph has incomplete attention or RMSNorm topology".into(),
            ));
        }
        let mut previous_residual = None;
        for layer in &layers {
            let scores = dense_qwen_layer_operation(graph, *layer, ModelOperator::AttentionScores)?;
            let values = dense_qwen_layer_operation(graph, *layer, ModelOperator::AttentionValues)?;
            let (input_norm, mlp_residual) = validate_dense_qwen_attention_layer(
                graph, *layer, scores, values, projection, &epsilon, theta,
            )?;
            let source = dense_qwen_input(graph, input_norm, 0)?;
            if let Some(previous) = previous_residual {
                if source.id != previous {
                    return Err(ModelError::Incomplete(format!(
                        "dense Qwen layer {layer} bypasses previous MLP residual"
                    )));
                }
            } else if source.operator != ModelOperator::TokenLookup
                || source.inputs.as_slice() != ["input.tokens"]
                || source.attributes.get("weight").and_then(Value::as_str)
                    != Some("model.embed_tokens.weight")
            {
                return Err(ModelError::Incomplete(
                    "dense Qwen first layer does not consume token lookup".into(),
                ));
            }
            previous_residual = Some(mlp_residual.id.as_str());
        }
        let final_residual = previous_residual.ok_or_else(|| {
            ModelError::Incomplete("dense Qwen graph has no decoder layers".into())
        })?;
        let graph_output_contract =
            validate_dense_qwen_graph_tail(graph, final_residual, &epsilon)?;
        if output_contract
            .as_ref()
            .is_some_and(|expected| expected != &graph_output_contract)
        {
            return Err(ModelError::Incomplete(
                "dense Qwen prefill and decode output-head contracts differ".into(),
            ));
        }
        output_contract = Some(graph_output_contract);
        if !qwen3
            && graph.operations.iter().any(|operation| {
                operation.id.ends_with(".q_norm") || operation.id.ends_with(".k_norm")
            })
        {
            return Err(ModelError::Incomplete(
                "Qwen2 must not contain per-head q_norm or k_norm operations".into(),
            ));
        }
        for operation in &graph.operations {
            match operation.operator {
                ModelOperator::RotaryEmbedding => {
                    let attributes = operation.attributes.as_object().expect("validated object");
                    let numeric_profile = attributes
                        .get("coefficient_profile")
                        .and_then(Value::as_str);
                    let scaling_valid = match attributes.get("frequency_scaling") {
                        Some(scaling) if plan.model_family == "llama" => {
                            rotary_scale::valid_wavelength_descriptor(scaling)
                                && numeric_profile
                                    == Some(rotary_scale::WAVELENGTH_COEFFICIENT_PROFILE)
                        }
                        None => numeric_profile == Some("pllm.numeric.rope.q30.libm.v1"),
                        _ => false,
                    };
                    if attributes.get("rotary_dimensions").and_then(Value::as_u64)
                        != operation.output_shape.last().copied()
                        || attributes.get("pairing").and_then(Value::as_str) != Some("split_half")
                        || attributes.get("position_policy").and_then(Value::as_str)
                            != Some("sequential_absolute")
                        || !scaling_valid
                        || attributes.get("input_layout").and_then(Value::as_str)
                            != Some("batch_heads_sequence_feature")
                        || attributes.get("output_layout").and_then(Value::as_str)
                            != Some("batch_heads_sequence_feature")
                        || attributes.get("tail_policy").and_then(Value::as_str)
                            != Some("unchanged")
                    {
                        return Err(ModelError::Incomplete(format!(
                            "dense Qwen operation {} omits exact rotary semantics",
                            operation.id
                        )));
                    }
                }
                ModelOperator::KvCacheAppend => {
                    if operation
                        .attributes
                        .get("attention_domain")
                        .and_then(|domain| domain.get("maximum_sequence"))
                        .and_then(Value::as_u64)
                        != Some(graph.maximum_key_sequence)
                    {
                        return Err(ModelError::Incomplete(format!(
                            "dense Qwen operation {} has wrong visible cache bound",
                            operation.id
                        )));
                    }
                }
                ModelOperator::CacheSuffix => {
                    if operation
                        .attributes
                        .get("maximum_sequence")
                        .and_then(Value::as_u64)
                        != Some(graph.maximum_key_sequence)
                        || operation
                            .attributes
                            .get("semantics")
                            .and_then(Value::as_str)
                            != Some("visible_valid_prefix")
                    {
                        return Err(ModelError::Incomplete(format!(
                            "dense Qwen operation {} has wrong cache view semantics",
                            operation.id
                        )));
                    }
                    let update = graph
                        .operations
                        .iter()
                        .find(|candidate| operation.inputs.first() == Some(&candidate.id));
                    if update.is_none_or(|update| {
                        update.operator != ModelOperator::KvCacheAppend
                            || update.state_kind != operation.state_kind
                    }) {
                        return Err(ModelError::Incomplete(format!(
                            "dense Qwen operation {} does not view its cache update",
                            operation.id
                        )));
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn validate_dense_qwen_epsilon(plan: &DecoderPlan) -> Result<String, ModelError> {
    let mut norms = plan
        .prefill
        .operations
        .iter()
        .chain(&plan.decode.operations)
        .filter(|operation| operation.operator == ModelOperator::RmsNorm);
    let epsilon = norms
        .next()
        .and_then(|operation| operation.attributes.get("epsilon"))
        .and_then(Value::as_str)
        .ok_or_else(|| ModelError::Incomplete("dense Qwen RMSNorm epsilon is missing".into()))?
        .to_owned();
    let parsed = epsilon.parse::<f64>().map_err(|_| {
        ModelError::Incomplete("dense Qwen RMSNorm epsilon is not a positive decimal".into())
    })?;
    if !parsed.is_finite()
        || parsed <= 0.0
        || norms.any(|operation| {
            operation.attributes.get("epsilon").and_then(Value::as_str) != Some(epsilon.as_str())
        })
    {
        return Err(ModelError::Incomplete(
            "dense Qwen RMSNorm epsilon differs across layers or phases".into(),
        ));
    }
    Ok(epsilon)
}

fn validate_dense_qwen_theta(plan: &DecoderPlan) -> Result<u64, ModelError> {
    let mut rotary = plan
        .prefill
        .operations
        .iter()
        .chain(&plan.decode.operations)
        .filter(|operation| operation.operator == ModelOperator::RotaryEmbedding);
    let theta = rotary
        .next()
        .and_then(|operation| operation.attributes.get("theta"))
        .and_then(Value::as_u64)
        .filter(|theta| *theta > 0)
        .ok_or_else(|| ModelError::Incomplete("dense Qwen RoPE theta is invalid".into()))?;
    if rotary
        .any(|operation| operation.attributes.get("theta").and_then(Value::as_u64) != Some(theta))
    {
        return Err(ModelError::Incomplete(
            "dense Qwen RoPE theta differs across q/k, layers, or phases".into(),
        ));
    }
    Ok(theta)
}

fn dense_qwen_layer_operation(
    graph: &DecoderGraph,
    layer: u64,
    operator: ModelOperator,
) -> Result<&ModelOperation, ModelError> {
    let mut matching = graph
        .operations
        .iter()
        .filter(|operation| operation.layer == Some(layer) && operation.operator == operator);
    let operation = matching.next().ok_or_else(|| {
        ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has no {operator:?} operation"
        ))
    })?;
    if matching.next().is_some() {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has multiple {operator:?} operations"
        )));
    }
    Ok(operation)
}

fn dense_qwen_input<'a>(
    graph: &'a DecoderGraph,
    operation: &ModelOperation,
    index: usize,
) -> Result<&'a ModelOperation, ModelError> {
    operation
        .inputs
        .get(index)
        .and_then(|input| {
            graph
                .operations
                .iter()
                .find(|candidate| &candidate.id == input)
        })
        .ok_or_else(|| {
            ModelError::Incomplete(format!(
                "dense Qwen operation {} has missing producer at input {index}",
                operation.id
            ))
        })
}

fn dense_qwen_consumer<'a>(
    graph: &'a DecoderGraph,
    layer: u64,
    input: &str,
    operator: ModelOperator,
) -> Result<&'a ModelOperation, ModelError> {
    let mut matching = graph.operations.iter().filter(|operation| {
        operation.layer == Some(layer)
            && operation.operator == operator
            && operation.inputs.iter().any(|candidate| candidate == input)
    });
    let operation = matching.next().ok_or_else(|| {
        ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has no {operator:?} consumer for {input}"
        ))
    })?;
    if matching.next().is_some() {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has multiple {operator:?} consumers for {input}"
        )));
    }
    Ok(operation)
}

struct DenseQwenCachePath<'a> {
    attention_input: &'a ModelOperation,
    view: &'a ModelOperation,
    append: &'a ModelOperation,
    selected_positions: Option<&'a str>,
}

fn validate_dense_qwen_cache_path<'a>(
    graph: &'a DecoderGraph,
    attention: &ModelOperation,
    kind: StateKind,
) -> Result<DenseQwenCachePath<'a>, ModelError> {
    let layer = attention.layer.ok_or_else(|| {
        ModelError::Incomplete(format!(
            "dense Qwen attention {} has no layer",
            attention.id
        ))
    })?;
    let attention_input = attention
        .inputs
        .get(1)
        .and_then(|input| {
            graph
                .operations
                .iter()
                .find(|operation| &operation.id == input)
        })
        .ok_or_else(|| {
            ModelError::Incomplete(format!(
                "dense Qwen attention {} has no cache view",
                attention.id
            ))
        })?;
    let (view, selected_positions) = if attention_input.operator == ModelOperator::SecureGather {
        let view = attention_input
            .inputs
            .first()
            .and_then(|input| {
                graph
                    .operations
                    .iter()
                    .find(|operation| &operation.id == input)
            })
            .ok_or_else(|| {
                ModelError::Incomplete(format!(
                    "dense Qwen attention {} gather has no cache view",
                    attention.id
                ))
            })?;
        (view, attention_input.inputs.get(1).map(String::as_str))
    } else {
        (attention_input, None)
    };
    let append = view
        .inputs
        .first()
        .and_then(|input| {
            graph
                .operations
                .iter()
                .find(|operation| &operation.id == input)
        })
        .ok_or_else(|| {
            ModelError::Incomplete(format!(
                "dense Qwen attention {} has no cache append",
                attention.id
            ))
        })?;
    let expected_mode = if graph.mode == DecoderMode::Prefill {
        "initialize"
    } else {
        "append"
    };
    let expected_state = format!(
        "state.layer.{layer}.{}",
        if kind == StateKind::Key {
            "key"
        } else {
            "value"
        }
    );
    let common_shape = view.output_shape.len() == 4
        && append.output_shape.len() == 4
        && view.output_shape[0] == append.output_shape[0]
        && view.output_shape[1] == append.output_shape[1]
        && view.output_shape[3] == append.output_shape[3];
    let gather = selected_positions.is_some();
    let window = if gather {
        attention_input.output_shape.get(3).copied().unwrap_or(0)
    } else {
        view.output_shape.get(2).copied().unwrap_or(0)
    };
    let gather_shape = !gather
        || (attention_input.output_shape.len() == 5
            && attention_input.layer == Some(layer)
            && attention_input.state_kind == Some(kind)
            && attention_input.inputs.len() == 2
            && attention_input.output_shape[0] == view.output_shape[0]
            && attention_input.output_shape[4] == view.output_shape[3]);
    let attention_shape = if kind == StateKind::Key {
        let query = attention.inputs.first().and_then(|input| {
            graph
                .operations
                .iter()
                .find(|operation| &operation.id == input)
        });
        query.is_some_and(|query| {
            query.output_shape.len() == 4
                && attention.output_shape
                    == [
                        query.output_shape[0],
                        query.output_shape[1],
                        query.output_shape[2],
                        window,
                    ]
                && view.output_shape[0] == query.output_shape[0]
                && view.output_shape[3] == query.output_shape[3]
                && (!gather
                    || (attention_input.output_shape[1] == query.output_shape[1]
                        && attention_input.output_shape[2] == query.output_shape[2]))
        })
    } else {
        let probabilities = attention.inputs.first().and_then(|input| {
            graph
                .operations
                .iter()
                .find(|operation| &operation.id == input)
        });
        probabilities.is_some_and(|probabilities| {
            probabilities.output_shape.len() == 4
                && probabilities.output_shape[3] == window
                && view.output_shape[0] == probabilities.output_shape[0]
                && attention.output_shape
                    == [
                        probabilities.output_shape[0],
                        probabilities.output_shape[1],
                        probabilities.output_shape[2],
                        view.output_shape[3],
                    ]
                && (!gather
                    || (attention_input.output_shape[1] == probabilities.output_shape[1]
                        && attention_input.output_shape[2] == probabilities.output_shape[2]))
        })
    };
    if view.operator != ModelOperator::CacheSuffix
        || view.layer != Some(layer)
        || view.state_kind != Some(kind)
        || append.operator != ModelOperator::KvCacheAppend
        || append.layer != Some(layer)
        || append.state_kind != Some(kind)
        || append.attributes.get("mode").and_then(Value::as_str) != Some(expected_mode)
        || append.attributes.get("state").and_then(Value::as_str) != Some(expected_state.as_str())
        || !common_shape
        || !gather_shape
        || !attention_shape
    {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen attention {} has invalid {:?} cache path",
            attention.id, kind
        )));
    }
    Ok(DenseQwenCachePath {
        attention_input,
        view,
        append,
        selected_positions,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DenseAttentionProjection {
    Biased,
    BiasFree,
    Normalized,
}

fn validate_dense_qwen_attention_layer<'a>(
    graph: &'a DecoderGraph,
    layer: u64,
    scores: &ModelOperation,
    values: &ModelOperation,
    projection: DenseAttentionProjection,
    epsilon: &str,
    theta: u64,
) -> Result<(&'a ModelOperation, &'a ModelOperation), ModelError> {
    let key_path = validate_dense_qwen_cache_path(graph, scores, StateKind::Key)?;
    let value_path = validate_dense_qwen_cache_path(graph, values, StateKind::Value)?;
    if key_path.selected_positions != value_path.selected_positions {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} Key and Value gathers select different positions"
        )));
    }
    let (key_view, key_append) = (key_path.view, key_path.append);
    let (value_view, value_append) = (value_path.view, value_path.append);
    let rope_q = dense_qwen_input(graph, scores, 0)?;
    let current_index = usize::from(graph.mode == DecoderMode::Decode);
    let rope_k = dense_qwen_input(graph, key_append, current_index)?;
    let v_heads = dense_qwen_input(graph, value_append, current_index)?;
    if rope_q.operator != ModelOperator::RotaryEmbedding
        || rope_k.operator != ModelOperator::RotaryEmbedding
        || rope_q.layer != Some(layer)
        || rope_k.layer != Some(layer)
        || rope_q.attributes.get("theta").and_then(Value::as_u64) != Some(theta)
        || rope_k.attributes.get("theta").and_then(Value::as_u64) != Some(theta)
        || rope_q.attributes != rope_k.attributes
    {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has invalid rotary producers"
        )));
    }

    let q_source = dense_qwen_input(graph, rope_q, 0)?;
    let k_source = dense_qwen_input(graph, rope_k, 0)?;
    let (q_heads, k_heads) = if projection == DenseAttentionProjection::Normalized {
        let q_heads = dense_qwen_input(graph, q_source, 0)?;
        let k_heads = dense_qwen_input(graph, k_source, 0)?;
        validate_qwen3_qk_norm(q_source, q_heads, rope_q, layer, "q", epsilon)?;
        validate_qwen3_qk_norm(k_source, k_heads, rope_k, layer, "k", epsilon)?;
        (q_heads, k_heads)
    } else {
        (q_source, k_source)
    };
    for heads in [q_heads, k_heads, v_heads] {
        if heads.operator != ModelOperator::Reshape
            || heads.layer != Some(layer)
            || heads.attributes.get("layout").and_then(Value::as_str)
                != Some("batch_heads_sequence_feature")
        {
            return Err(ModelError::Incomplete(format!(
                "dense Qwen layer {layer} has invalid attention reshape"
            )));
        }
    }
    if rope_q.output_shape != q_heads.output_shape
        || rope_k.output_shape != k_heads.output_shape
        || key_view.inputs.first() != Some(&key_append.id)
        || value_view.inputs.first() != Some(&value_append.id)
    {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has invalid rotary or cache-view dependencies"
        )));
    }

    let q_linear = dense_qwen_input(graph, q_heads, 0)?;
    let k_linear = dense_qwen_input(graph, k_heads, 0)?;
    let v_linear = dense_qwen_input(graph, v_heads, 0)?;
    let norm_id = q_linear.inputs.first().ok_or_else(|| {
        ModelError::Incomplete(format!(
            "dense Qwen layer {layer} q projection has no input"
        ))
    })?;
    if k_linear.inputs.as_slice() != [norm_id.as_str()]
        || v_linear.inputs.as_slice() != [norm_id.as_str()]
    {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} projections do not share input norm"
        )));
    }
    let input_norm = dense_qwen_input(graph, q_linear, 0)?;
    validate_dense_qwen_projection(
        q_linear,
        q_heads,
        input_norm,
        layer,
        "q_proj",
        projection == DenseAttentionProjection::Biased,
    )?;
    validate_dense_qwen_projection(
        k_linear,
        k_heads,
        input_norm,
        layer,
        "k_proj",
        projection == DenseAttentionProjection::Biased,
    )?;
    validate_dense_qwen_projection(
        v_linear,
        v_heads,
        input_norm,
        layer,
        "v_proj",
        projection == DenseAttentionProjection::Biased,
    )?;
    let expected_input_norm_weight = format!("model.layers.{layer}.input_layernorm.weight");
    if input_norm.operator != ModelOperator::RmsNorm
        || input_norm.layer != Some(layer)
        || input_norm.output_shape.len() != 3
        || input_norm.attributes.get("epsilon").and_then(Value::as_str) != Some(epsilon)
        || input_norm
            .attributes
            .get("weight_offset")
            .and_then(Value::as_u64)
            != Some(0)
        || input_norm.attributes.get("weight").and_then(Value::as_str)
            != Some(expected_input_norm_weight.as_str())
    {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has invalid attention input norm"
        )));
    }

    let scale = dense_qwen_consumer(graph, layer, &scores.id, ModelOperator::AttentionScale)?;
    let mask = dense_qwen_consumer(graph, layer, &scale.id, ModelOperator::CausalMask)?;
    let softmax = dense_qwen_consumer(graph, layer, &mask.id, ModelOperator::Softmax)?;
    let mask_inputs: &[&str] = match key_path.selected_positions {
        Some(selected) => &[scale.id.as_str(), "input.positions", selected],
        None => &[scale.id.as_str(), "input.positions"],
    };
    if scale.inputs.as_slice() != [scores.id.as_str()]
        || scale.output_shape != scores.output_shape
        || mask.inputs.as_slice() != mask_inputs
        || mask.output_shape != scale.output_shape
        || softmax.inputs.as_slice() != [mask.id.as_str()]
        || softmax.output_shape != mask.output_shape
        || values.inputs.as_slice() != [softmax.id.as_str(), value_path.attention_input.id.as_str()]
    {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has invalid score-to-value dependency chain"
        )));
    }

    let attention_hidden = dense_qwen_consumer(graph, layer, &values.id, ModelOperator::Reshape)?;
    let o_proj = dense_qwen_consumer(graph, layer, &attention_hidden.id, ModelOperator::Linear)?;
    let residual = dense_qwen_consumer(graph, layer, &o_proj.id, ModelOperator::ResidualAdd)?;
    let residual_source = dense_qwen_input(graph, input_norm, 0)?;
    let attention_width = values.output_shape[1]
        .checked_mul(values.output_shape[3])
        .ok_or_else(|| {
            ModelError::Incomplete(format!(
                "dense Qwen layer {layer} attention width overflowed"
            ))
        })?;
    let expected_hidden = [
        values.output_shape[0],
        values.output_shape[2],
        attention_width,
    ];
    let expected_o_weight = format!("model.layers.{layer}.self_attn.o_proj.weight");
    if attention_hidden.inputs.as_slice() != [values.id.as_str()]
        || attention_hidden.output_shape != expected_hidden
        || attention_hidden
            .attributes
            .get("layout")
            .and_then(Value::as_str)
            != Some("batch_sequence_hidden")
        || o_proj.inputs.as_slice() != [attention_hidden.id.as_str()]
        || o_proj.output_shape != residual_source.output_shape
        || o_proj.attributes.get("weight").and_then(Value::as_str)
            != Some(expected_o_weight.as_str())
        || !o_proj.attributes.get("bias").is_some_and(Value::is_null)
        || residual.inputs.as_slice() != [residual_source.id.as_str(), o_proj.id.as_str()]
        || residual.output_shape != residual_source.output_shape
        || input_norm.output_shape != residual_source.output_shape
    {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has invalid attention output or residual chain"
        )));
    }
    let post_norm = dense_qwen_consumer(graph, layer, &residual.id, ModelOperator::RmsNorm)?;
    let linears = graph
        .operations
        .iter()
        .filter(|operation| {
            operation.layer == Some(layer)
                && operation.operator == ModelOperator::Linear
                && operation.inputs.as_slice() == [post_norm.id.as_str()]
        })
        .collect::<Vec<_>>();
    if linears.len() != 2 {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} must have gate and up projections"
        )));
    }
    let expected_gate_weight = format!("model.layers.{layer}.mlp.gate_proj.weight");
    let expected_up_weight = format!("model.layers.{layer}.mlp.up_proj.weight");
    let gate = linears
        .iter()
        .find(|operation| {
            operation.attributes.get("weight").and_then(Value::as_str)
                == Some(expected_gate_weight.as_str())
        })
        .copied()
        .ok_or_else(|| {
            ModelError::Incomplete(format!(
                "dense Qwen layer {layer} has invalid gate projection"
            ))
        })?;
    let up = linears.iter().find(|operation| {
        operation.attributes.get("weight").and_then(Value::as_str)
            == Some(expected_up_weight.as_str())
    });
    let up = up.copied().ok_or_else(|| {
        ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has invalid up projection"
        ))
    })?;
    let silu = dense_qwen_consumer(graph, layer, &gate.id, ModelOperator::Silu)?;
    let multiplied = dense_qwen_consumer(graph, layer, &silu.id, ModelOperator::Multiply)?;
    let down = dense_qwen_consumer(graph, layer, &multiplied.id, ModelOperator::Linear)?;
    let mlp_residual = dense_qwen_consumer(graph, layer, &down.id, ModelOperator::ResidualAdd)?;
    let expected_post_weight = format!("model.layers.{layer}.post_attention_layernorm.weight");
    let expected_down_weight = format!("model.layers.{layer}.mlp.down_proj.weight");
    if post_norm.inputs.as_slice() != [residual.id.as_str()]
        || post_norm.output_shape != residual.output_shape
        || post_norm.attributes.get("epsilon").and_then(Value::as_str) != Some(epsilon)
        || post_norm.attributes.get("weight").and_then(Value::as_str)
            != Some(expected_post_weight.as_str())
        || post_norm
            .attributes
            .get("weight_offset")
            .and_then(Value::as_u64)
            != Some(0)
        || gate.inputs.as_slice() != [post_norm.id.as_str()]
        || gate.output_shape != up.output_shape
        || gate.attributes.get("weight").and_then(Value::as_str)
            != Some(expected_gate_weight.as_str())
        || !gate.attributes.get("bias").is_some_and(Value::is_null)
        || up.inputs.as_slice() != [post_norm.id.as_str()]
        || !up.attributes.get("bias").is_some_and(Value::is_null)
        || silu.inputs.as_slice() != [gate.id.as_str()]
        || silu.output_shape != gate.output_shape
        || multiplied.inputs.as_slice() != [silu.id.as_str(), up.id.as_str()]
        || multiplied.output_shape != gate.output_shape
        || down.inputs.as_slice() != [multiplied.id.as_str()]
        || down.output_shape != residual.output_shape
        || down.attributes.get("weight").and_then(Value::as_str)
            != Some(expected_down_weight.as_str())
        || !down.attributes.get("bias").is_some_and(Value::is_null)
        || mlp_residual.inputs.as_slice() != [residual.id.as_str(), down.id.as_str()]
        || mlp_residual.output_shape != residual.output_shape
    {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has invalid MLP weight, bias, or residual topology"
        )));
    }
    Ok((input_norm, mlp_residual))
}

fn validate_qwen3_qk_norm(
    norm: &ModelOperation,
    heads: &ModelOperation,
    rope: &ModelOperation,
    layer: u64,
    projection: &str,
    epsilon: &str,
) -> Result<(), ModelError> {
    let expected_weight = format!("model.layers.{layer}.self_attn.{projection}_norm.weight");
    if norm.operator != ModelOperator::RmsNorm
        || norm.layer != Some(layer)
        || norm.inputs.as_slice() != [heads.id.as_str()]
        || norm.output_shape != heads.output_shape
        || norm.attributes.get("weight").and_then(Value::as_str) != Some(expected_weight.as_str())
        || norm.attributes.get("weight_offset").and_then(Value::as_u64) != Some(0)
        || norm.attributes.get("epsilon").and_then(Value::as_str) != Some(epsilon)
        || rope.inputs.first() != Some(&norm.id)
        || rope.output_shape != norm.output_shape
    {
        return Err(ModelError::Incomplete(format!(
            "Qwen3 layer {layer} has invalid {projection}_norm semantics"
        )));
    }
    Ok(())
}

fn validate_dense_qwen_projection(
    linear: &ModelOperation,
    heads: &ModelOperation,
    input_norm: &ModelOperation,
    layer: u64,
    projection: &str,
    attention_bias: bool,
) -> Result<(), ModelError> {
    let expected_weight = format!("model.layers.{layer}.self_attn.{projection}.weight");
    let expected_bias = format!("model.layers.{layer}.self_attn.{projection}.bias");
    let valid_bias = if attention_bias {
        linear.attributes.get("bias").and_then(Value::as_str) == Some(expected_bias.as_str())
    } else {
        linear.attributes.get("bias").is_some_and(Value::is_null)
    };
    let shape_matches = linear.output_shape.len() == 3
        && heads.output_shape.len() == 4
        && heads.output_shape[0] == linear.output_shape[0]
        && heads.output_shape[2] == linear.output_shape[1]
        && u128::from(heads.output_shape[1]) * u128::from(heads.output_shape[3])
            == u128::from(linear.output_shape[2]);
    if linear.operator != ModelOperator::Linear
        || linear.layer != Some(layer)
        || linear.inputs.as_slice() != [input_norm.id.as_str()]
        || linear.attributes.get("weight").and_then(Value::as_str) != Some(expected_weight.as_str())
        || !valid_bias
        || heads.inputs.as_slice() != [linear.id.as_str()]
        || !shape_matches
    {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen layer {layer} has invalid {projection} linear-to-reshape weight or bias semantics"
        )));
    }
    Ok(())
}

fn dense_qwen_unlayered_consumer<'a>(
    graph: &'a DecoderGraph,
    input: &str,
    operator: ModelOperator,
) -> Result<&'a ModelOperation, ModelError> {
    let mut matching = graph.operations.iter().filter(|operation| {
        operation.layer.is_none()
            && operation.operator == operator
            && operation.inputs.iter().any(|candidate| candidate == input)
    });
    let operation = matching.next().ok_or_else(|| {
        ModelError::Incomplete(format!(
            "dense Qwen graph has no unlayered {operator:?} consumer for {input}"
        ))
    })?;
    if matching.next().is_some() {
        return Err(ModelError::Incomplete(format!(
            "dense Qwen graph has multiple unlayered {operator:?} consumers for {input}"
        )));
    }
    Ok(operation)
}

fn validate_dense_qwen_graph_tail(
    graph: &DecoderGraph,
    final_residual_id: &str,
    epsilon: &str,
) -> Result<DenseQwenOutputContract, ModelError> {
    let final_residual = graph
        .operations
        .iter()
        .find(|operation| operation.id == final_residual_id)
        .expect("validated final residual");
    let final_norm =
        dense_qwen_unlayered_consumer(graph, final_residual_id, ModelOperator::RmsNorm)?;
    let last_token =
        dense_qwen_unlayered_consumer(graph, &final_norm.id, ModelOperator::LastToken)?;
    let output_head =
        dense_qwen_unlayered_consumer(graph, &last_token.id, ModelOperator::OutputHead)?;
    let selection =
        dense_qwen_unlayered_consumer(graph, &output_head.id, ModelOperator::GreedyTokenSelection)?;
    let feedback =
        dense_qwen_unlayered_consumer(graph, &selection.id, ModelOperator::TokenFeedback)?;
    let length_aware = last_token.inputs.as_slice()
        == [final_norm.id.as_str(), "input.sequence_lengths"]
        && last_token
            .attributes
            .get("selection")
            .and_then(Value::as_str)
            == Some("last_valid")
        && last_token
            .attributes
            .get("valid_lengths_input")
            .and_then(Value::as_str)
            == Some("input.sequence_lengths");
    let physical_decode = graph.mode == DecoderMode::Decode
        && graph.query_sequence == 1
        && final_norm.output_shape.get(1) == Some(&1)
        && last_token.inputs.as_slice() == [final_norm.id.as_str()]
        && last_token.attributes.get("selection").is_none()
        && last_token.attributes.get("valid_lengths_input").is_none();
    let output_weight = output_head.attributes.get("weight").and_then(Value::as_str);
    let tied = output_head.attributes.get("tied").and_then(Value::as_bool);
    let valid_weight_policy = matches!(
        (output_weight, tied),
        (Some("model.embed_tokens.weight"), Some(true)) | (Some("lm_head.weight"), Some(false))
    );
    let expected_head_attributes = output_weight.zip(tied).map(|(weight, tied)| {
        json!({
            "weight": weight,
            "tied": tied,
            "input_layout": "batch_hidden",
            "output_layout": "batch_vocabulary",
            "compute_dtype": "model_native",
            "output_dtype": "model_native"
        })
    });
    if final_norm.inputs.as_slice() != [final_residual.id.as_str()]
        || final_norm.output_shape != final_residual.output_shape
        || final_norm.attributes.get("epsilon").and_then(Value::as_str) != Some(epsilon)
        || final_norm.attributes.get("weight").and_then(Value::as_str) != Some("model.norm.weight")
        || final_norm
            .attributes
            .get("weight_offset")
            .and_then(Value::as_u64)
            != Some(0)
        || last_token.attributes.get("axis").and_then(Value::as_i64) != Some(1)
        || (graph.mode == DecoderMode::Prefill && !length_aware)
        || (graph.mode == DecoderMode::Decode && !length_aware && !physical_decode)
        || last_token.output_shape != [final_norm.output_shape[0], final_norm.output_shape[2]]
        || output_head.inputs.as_slice() != [last_token.id.as_str()]
        || output_head.output_shape.len() != 2
        || output_head.output_shape[0] != last_token.output_shape[0]
        || output_head.output_shape[1] == 0
        || !valid_weight_policy
        || expected_head_attributes.as_ref() != Some(&output_head.attributes)
        || selection.inputs.as_slice() != [output_head.id.as_str()]
        || selection.output_shape != [graph.batch]
        || selection.attributes != json!({"policy": "pllm.greedy.v1", "source": "execution_policy"})
        || feedback.inputs.as_slice() != [selection.id.as_str()]
        || feedback.output_shape != [graph.batch, 1]
        || feedback.attributes != json!({"policy": "pllm.greedy.v1", "source": "execution_policy"})
        || graph.output != feedback.id
    {
        return Err(ModelError::Incomplete(
            "dense Qwen graph tail has invalid norm, token selection, or feedback topology".into(),
        ));
    }
    Ok(DenseQwenOutputContract {
        head_attributes: output_head.attributes.clone(),
        input_shape: last_token.output_shape.clone(),
        output_shape: output_head.output_shape.clone(),
        selection_attributes: selection.attributes.clone(),
        selection_shape: selection.output_shape.clone(),
        feedback_attributes: feedback.attributes.clone(),
        feedback_shape: feedback.output_shape.clone(),
    })
}

type StateSlotMap = BTreeMap<(Option<u64>, StateKind), (Vec<u64>, u64)>;

fn state_slots(states: &[StateTensor]) -> Result<StateSlotMap, ModelError> {
    let mut slots = BTreeMap::new();
    for state in states {
        if slots
            .insert(
                (state.layer, state.kind),
                (state.shape.clone(), state.maximum_sequence),
            )
            .is_some()
        {
            return Err(ModelError::Incomplete(format!(
                "duplicate state slot at layer {:?} for {:?}",
                state.layer, state.kind
            )));
        }
    }
    Ok(slots)
}

fn positive_decimal(value: &str, field: &str) -> Result<(), ModelError> {
    let parsed = value.parse::<f64>().map_err(|_| {
        ModelError::InvalidConfig(format!("{field} must be a positive finite decimal"))
    })?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err(ModelError::InvalidConfig(format!(
            "{field} must be a positive finite decimal"
        )));
    }
    Ok(())
}

fn zero_decimal(value: &str, field: &str) -> Result<(), ModelError> {
    let parsed = value
        .parse::<f64>()
        .map_err(|_| ModelError::InvalidConfig(format!("{field} must be a finite zero")))?;
    if !parsed.is_finite() || parsed != 0.0 {
        return Err(ModelError::Unsupported(format!("{field} must be zero")));
    }
    Ok(())
}

fn decimal_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::String(value) => Ok(value),
        Value::Number(value) => Ok(value.to_string()),
        _ => Err(de::Error::custom("expected a decimal number or string")),
    }
}

fn integral_u64<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::Number(value) => borrowed_integral_number(&value)
            .ok_or_else(|| de::Error::custom("expected a nonnegative integral number")),
        _ => Err(de::Error::custom("expected a nonnegative integral number")),
    }
}

// Literal extraction of the legacy Number conversion. Preserve as_u64 first,
// floating-point rounding, strict upper bound, and negative-zero behavior.
fn borrowed_integral_number(value: &serde_json::Number) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| {
            value.as_f64().and_then(|item| {
                (item.is_finite()
                    && item >= 0.0
                    && item < u64::MAX as f64
                    && item.fract() == 0.0)
                    .then_some(item as u64)
            })
        })
}

#[derive(Debug, Eq, PartialEq)]
pub enum ModelError {
    Incomplete(String),
    InvalidConfig(String),
    InvalidJson(String),
    Unsupported(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Incomplete(message) => write!(formatter, "incomplete decoder graph: {message}"),
            Self::InvalidConfig(message) => {
                write!(formatter, "invalid model configuration: {message}")
            }
            Self::InvalidJson(message) => write!(formatter, "invalid model JSON: {message}"),
            Self::Unsupported(message) => write!(formatter, "unsupported model: {message}"),
        }
    }
}

impl Error for ModelError {}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest as _, Sha256};

    const MINI_CODER_4B_CONFIG: &[u8] =
        include_bytes!("../tests/fixtures/mini-coder-4b-c87892d-config.json");
    const MINI_CODER_4B_CONFIG_SHA256: &str =
        "fdbc9e0615fcb88b2cc37aa2b23fa332b3863068d50092aa6bd1e628fd187c92";
    const QWEN3_06B_CONFIG: &[u8] =
        include_bytes!("../tests/fixtures/Qwen3-0.6B-c1899de-config.json");
    const QWEN3_06B_UPSTREAM_SHA256: &str =
        "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd";
    const QWEN3_06B_FIXTURE_SHA256: &str =
        "cfbd7059ee9d6c98b5c742823bd9d375f5b516f7948a09b95e741cfcc81b645b";

    fn config() -> QwenConfig {
        QwenConfig {
            model_type: "qwen2".into(),
            hidden_size: 896,
            intermediate_size: 4864,
            num_hidden_layers: 24,
            num_attention_heads: 14,
            num_key_value_heads: 2,
            vocab_size: 151_936,
            max_position_embeddings: 32_768,
            hidden_act: "silu".into(),
            rms_norm_eps: "0.000001".into(),
            rope_theta: 1_000_000,
            tie_word_embeddings: true,
            sliding_window: None,
            use_sliding_window: None,
        }
    }

    fn qwen2_plan(max_input_tokens: u64, max_new_tokens: u64) -> DecoderPlan {
        lower_qwen_decoder(
            &config(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens,
                max_new_tokens,
            },
        )
        .unwrap()
    }

    fn qwen3_plan(max_input_tokens: u64, max_new_tokens: u64) -> DecoderPlan {
        lower_model_json(
            MINI_CODER_4B_CONFIG,
            DecoderWorkload {
                batch: 1,
                max_input_tokens,
                max_new_tokens,
            },
        )
        .unwrap()
    }

    fn operation<'a>(graph: &'a DecoderGraph, id: &str) -> &'a ModelOperation {
        graph
            .operations
            .iter()
            .find(|operation| operation.id == id)
            .unwrap()
    }

    fn operation_mut<'a>(graph: &'a mut DecoderGraph, id: &str) -> &'a mut ModelOperation {
        graph
            .operations
            .iter_mut()
            .find(|operation| operation.id == id)
            .unwrap()
    }

    #[test]
    fn lowers_complete_bounded_prefill_and_decode_graphs() {
        let plan = lower_qwen_decoder(
            &config(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 128,
                max_new_tokens: 32,
            },
        )
        .unwrap();
        plan.validate().unwrap();
        assert_eq!(plan.prefill.operations.len(), 28 * 24 + 6);
        assert_eq!(plan.decode.operations.len(), plan.prefill.operations.len());
        assert_eq!(plan.prefill.state_outputs.len(), 48);
        assert_eq!(plan.decode.output, "token_feedback");
        assert!(plan
            .prefill
            .operations
            .iter()
            .any(|operation| operation.operator == ModelOperator::Softmax));
        assert!(plan
            .prefill
            .operations
            .iter()
            .any(|operation| operation.operator == ModelOperator::Silu));
        assert!(plan
            .prefill
            .operations
            .iter()
            .any(|operation| operation.operator == ModelOperator::OutputHead));
    }

    #[test]
    fn dense_qwen_rope_and_cache_contracts_are_explicit() {
        let plan = qwen2_plan(128, 32);
        let rope = operation(&plan.prefill, "layer.0.rope_k");
        assert_eq!(rope.inputs, ["layer.0.k_heads", "input.positions"]);
        assert_eq!(
            rope.attributes,
            json!({
                "theta": 1_000_000,
                "rotary_dimensions": 64,
                "pairing": "split_half",
                "position_policy": "sequential_absolute",
                "coefficient_profile": "pllm.numeric.rope.q30.libm.v1",
                "input_layout": "batch_heads_sequence_feature",
                "output_layout": "batch_heads_sequence_feature",
                "tail_policy": "unchanged"
            })
        );

        assert!(plan.prefill.state_inputs.is_empty());
        assert_eq!(plan.decode.state_inputs.len(), 48);
        for output in &plan.prefill.state_outputs {
            let input = plan
                .decode
                .state_inputs
                .iter()
                .find(|input| input.layer == output.layer && input.kind == output.kind)
                .unwrap();
            assert_eq!(output.shape, input.shape);
            assert_eq!(output.maximum_sequence, 159);
            assert_eq!(input.maximum_sequence, 159);
        }

        let prefill_append = operation(&plan.prefill, "layer.0.key_append");
        assert_eq!(
            prefill_append.inputs,
            [
                "layer.0.rope_k",
                "input.positions",
                "input.attention_mask",
                "input.sequence_lengths"
            ]
        );
        assert_eq!(prefill_append.output_shape, [1, 2, 159, 64]);
        assert_eq!(prefill_append.attributes["mode"], "initialize");
        assert_eq!(prefill_append.attributes["state_capacity"], 159);
        assert_eq!(
            prefill_append.attributes["state_layout"],
            "batch_kv_heads_sequence_feature"
        );
        assert_eq!(
            prefill_append.attributes["attention_domain"],
            json!({
                "layout": "batch_kv_heads_sequence_feature",
                "maximum_sequence": 128,
                "includes_current": true
            })
        );
        let decode_append = operation(&plan.decode, "layer.0.key_append");
        assert_eq!(decode_append.inputs[0], "state.layer.0.key");
        assert_eq!(decode_append.inputs[1], "layer.0.rope_k");
        assert_eq!(decode_append.attributes["mode"], "append");
        assert_eq!(decode_append.attributes["state_capacity"], 159);

        let key_view = operation(&plan.prefill, "layer.0.key_view");
        assert_eq!(key_view.output_shape, [1, 2, 128, 64]);
        assert_eq!(key_view.attributes["axis"], 2);
        assert_eq!(key_view.attributes["maximum_sequence"], 128);
        assert_eq!(key_view.attributes["semantics"], "visible_valid_prefix");
        assert_eq!(
            operation(&plan.prefill, "layer.0.attention_scores").inputs[1],
            "layer.0.key_view"
        );
        assert_eq!(
            operation(&plan.prefill, "layer.0.attention_values").inputs[1],
            "layer.0.value_view"
        );
        assert_eq!(plan.prefill.state_outputs[0].id, "layer.0.key_append");
        assert_eq!(
            operation(&plan.prefill, "last_hidden").inputs,
            ["final_norm", "input.sequence_lengths"]
        );
        assert_eq!(
            operation(&plan.prefill, "last_hidden").attributes,
            json!({
                "axis": 1,
                "selection": "last_valid",
                "valid_lengths_input": "input.sequence_lengths"
            })
        );
        assert_eq!(
            operation(&plan.decode, "last_hidden").inputs,
            ["final_norm"]
        );
        assert_eq!(
            operation(&plan.decode, "last_hidden").attributes,
            json!({"axis": 1})
        );
        let policy = json!({"policy": "pllm.greedy.v1", "source": "execution_policy"});
        for graph in [&plan.prefill, &plan.decode] {
            assert_eq!(operation(graph, "token_selection").attributes, policy);
            assert_eq!(operation(graph, "token_feedback").attributes, policy);
        }
    }

    #[test]
    fn digest_changes_with_workload_bounds() {
        let first = lower_qwen_decoder(
            &config(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 128,
                max_new_tokens: 32,
            },
        )
        .unwrap();
        let second = lower_qwen_decoder(
            &config(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 129,
                max_new_tokens: 32,
            },
        )
        .unwrap();
        assert_ne!(first.digest(), second.digest());
    }

    #[test]
    fn rejects_wrong_architecture_and_position_overflow() {
        let mut wrong = config();
        wrong.model_type = "qwen3".into();
        assert!(matches!(wrong.validate(), Err(ModelError::Unsupported(_))));
        assert!(matches!(
            lower_qwen_decoder(
                &config(),
                DecoderWorkload {
                    batch: 1,
                    max_input_tokens: 32_768,
                    max_new_tokens: 1
                }
            ),
            Err(ModelError::InvalidConfig(_))
        ));
    }

    #[test]
    fn parses_realistic_hugging_face_numeric_fields() {
        let document = br#"{
            "model_type":"qwen2","hidden_size":896,"intermediate_size":4864,
            "num_hidden_layers":24,"num_attention_heads":14,"num_key_value_heads":2,
            "vocab_size":151936,"max_position_embeddings":32768,"hidden_act":"silu",
            "rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true,
            "ignored_upstream_field":"allowed"
        }"#;
        let parsed = QwenConfig::from_json(document).unwrap();
        parsed.validate().unwrap();
        assert_eq!(parsed.rms_norm_eps, "1e-6");
        assert_eq!(parsed.rope_theta, 1_000_000);
    }

    #[test]
    fn lowers_pinned_mini_coder_qwen3_configuration() {
        assert_eq!(
            format!("{:x}", Sha256::digest(MINI_CODER_4B_CONFIG)),
            MINI_CODER_4B_CONFIG_SHA256
        );
        let plan = lower_model_json(
            MINI_CODER_4B_CONFIG,
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 128,
                max_new_tokens: 32,
            },
        )
        .unwrap();
        plan.validate().unwrap();
        assert_eq!(plan.adapter, "pllm.qwen3.v1");
        assert_eq!(plan.model_family, "qwen3");
        assert_eq!(plan.prefill.state_outputs.len(), 72);
        assert_eq!(plan.prefill.operations.len(), 30 * 36 + 6);
        let operation = |id: &str| {
            plan.prefill
                .operations
                .iter()
                .find(|operation| operation.id == id)
                .unwrap()
        };
        assert_eq!(operation("layer.0.q_linear").output_shape, [1, 128, 4096]);
        assert_eq!(
            operation("layer.0.attention_hidden").output_shape,
            [1, 128, 4096]
        );
        assert_eq!(operation("layer.0.q_norm").operator, ModelOperator::RmsNorm);
        assert_eq!(operation("layer.0.q_norm").inputs, ["layer.0.q_heads"]);
        assert_eq!(operation("layer.0.q_norm").output_shape, [1, 32, 128, 128]);
        assert_eq!(
            operation("layer.0.q_norm").attributes,
            json!({
                "epsilon": "1e-6",
                "weight": "model.layers.0.self_attn.q_norm.weight",
                "weight_offset": 0
            })
        );
        assert_eq!(operation("layer.0.k_norm").inputs, ["layer.0.k_heads"]);
        assert_eq!(operation("layer.0.k_norm").output_shape, [1, 8, 128, 128]);
        assert_eq!(
            operation("layer.0.rope_k").inputs,
            ["layer.0.k_norm", "input.positions"]
        );
        assert_eq!(
            operation("layer.0.rope_k").attributes,
            json!({
                "theta": 5_000_000,
                "rotary_dimensions": 128,
                "pairing": "split_half",
                "position_policy": "sequential_absolute",
                "coefficient_profile": "pllm.numeric.rope.q30.libm.v1",
                "input_layout": "batch_heads_sequence_feature",
                "output_layout": "batch_heads_sequence_feature",
                "tail_policy": "unchanged"
            })
        );
        assert_eq!(
            operation("layer.0.q_linear").attributes["bias"],
            Value::Null
        );
    }

    #[test]
    fn lowers_pinned_dense_qwen3_without_layer_types_and_rejects_hybrid_claims() {
        assert_eq!(
            format!("{:x}", Sha256::digest(QWEN3_06B_CONFIG)),
            QWEN3_06B_FIXTURE_SHA256
        );
        assert_eq!(
            format!(
                "{:x}",
                Sha256::digest(&QWEN3_06B_CONFIG[..QWEN3_06B_CONFIG.len() - 1])
            ),
            QWEN3_06B_UPSTREAM_SHA256
        );
        let workload = DecoderWorkload {
            batch: 1,
            max_input_tokens: 16,
            max_new_tokens: 2,
        };
        let plan = lower_model_json(QWEN3_06B_CONFIG, workload).unwrap();
        plan.validate().unwrap();
        assert_eq!(plan.adapter, "pllm.qwen3.v1");
        assert_eq!(plan.prefill.state_outputs.len(), 28 * 2);
        assert_eq!(plan.prefill.operations.len(), 28 * 30 + 6);
        let q_norm = plan
            .prefill
            .operations
            .iter()
            .find(|operation| operation.id == "layer.0.q_norm")
            .unwrap();
        assert_eq!(q_norm.operator, ModelOperator::RmsNorm);
        assert_eq!(q_norm.output_shape, [1, 16, 16, 128]);
        let mut source: Value = serde_json::from_slice(QWEN3_06B_CONFIG).unwrap();
        for (field, replacement) in [
            ("use_sliding_window", json!(true)),
            ("max_window_layers", json!(27)),
            ("sliding_window", json!(2048)),
            ("layer_types", json!([])),
            (
                "layer_types",
                Value::Array((0..28).map(|_| json!("sliding_attention")).collect()),
            ),
        ] {
            let prior = source[field].clone();
            source[field] = replacement;
            assert!(lower_model_json(&serde_json::to_vec(&source).unwrap(), workload).is_err());
            source[field] = prior;
        }
    }

    #[test]
    fn binds_dormant_window_metadata_without_admitting_sliding_attention() {
        let workload = DecoderWorkload {
            batch: 1,
            max_input_tokens: 4,
            max_new_tokens: 2,
        };
        let mut source = serde_json::to_value(config()).unwrap();
        let old_plan = lower_model_json(&serde_json::to_vec(&source).unwrap(), workload).unwrap();
        source["sliding_window"] = json!(32768);
        source["use_sliding_window"] = json!(false);
        let dense = lower_model_json(&serde_json::to_vec(&source).unwrap(), workload).unwrap();
        dense.validate().unwrap();
        assert_ne!(dense.config_digest, old_plan.config_digest);
        source["use_sliding_window"] = json!(true);
        assert!(matches!(
            lower_model_json(&serde_json::to_vec(&source).unwrap(), workload),
            Err(ModelError::Unsupported(_))
        ));
        source["use_sliding_window"] = json!(false);
        source["sliding_window"] = json!(0);
        assert!(matches!(
            lower_model_json(&serde_json::to_vec(&source).unwrap(), workload),
            Err(ModelError::InvalidConfig(_))
        ));
    }

    #[test]
    fn qwen3_rejects_unrepresented_attention_semantics() {
        let mut document: Value = serde_json::from_slice(MINI_CODER_4B_CONFIG).unwrap();
        document["rope_scaling"] = json!({"rope_type": "yarn"});
        assert!(matches!(
            lower_model_json(
                serde_json::to_vec(&document).unwrap().as_slice(),
                DecoderWorkload {
                    batch: 1,
                    max_input_tokens: 8,
                    max_new_tokens: 2,
                },
            ),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn graph_validation_rejects_bad_schema_modes_states_and_axes() {
        let mut plan = lower_qwen_decoder(
            &config(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 8,
                max_new_tokens: 2,
            },
        )
        .unwrap();
        plan.schema_version = "pllm.decoder_plan.v2".into();
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = lower_qwen_decoder(
            &config(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 8,
                max_new_tokens: 2,
            },
        )
        .unwrap();
        plan.prefill.mode = DecoderMode::Decode;
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = lower_qwen_decoder(
            &config(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 8,
                max_new_tokens: 2,
            },
        )
        .unwrap();
        plan.decode.state_inputs[1].id = plan.decode.state_inputs[0].id.clone();
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = lower_qwen_decoder(
            &config(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 8,
                max_new_tokens: 2,
            },
        )
        .unwrap();
        plan.prefill.state_outputs[0].id = "missing.state.output".into();
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = lower_qwen_decoder(
            &config(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 8,
                max_new_tokens: 2,
            },
        )
        .unwrap();
        plan.prefill
            .operations
            .iter_mut()
            .find(|operation| operation.operator == ModelOperator::Softmax)
            .unwrap()
            .attributes["axis"] = json!(8);
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = lower_qwen_decoder(
            &config(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 8,
                max_new_tokens: 2,
            },
        )
        .unwrap();
        plan.prefill
            .operations
            .iter_mut()
            .find(|operation| operation.operator == ModelOperator::LastToken)
            .unwrap()
            .attributes["axis"] = json!(3);
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = lower_qwen_decoder(
            &config(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 8,
                max_new_tokens: 2,
            },
        )
        .unwrap();
        plan.prefill
            .operations
            .iter_mut()
            .find(|operation| operation.operator == ModelOperator::LastToken)
            .unwrap()
            .output_shape = vec![1, 8];
        assert!(plan.validate().is_err());
    }

    #[test]
    fn dense_qwen_validation_rejects_tampered_semantics_and_shapes() {
        let mut plan = qwen2_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.rope_q").attributes["rotary_dimensions"] =
            json!(63);
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.rope_q").attributes["rotary_dimensions"] =
            json!(62);
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.rope_q").attributes["pairing"] =
            json!("interleaved");
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.rope_q").inputs[1] = "input.tokens".into();
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.key_append").attributes["state_capacity"] =
            json!(8);
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.key_view").output_shape[2] = 7;
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        operation_mut(&mut plan.decode, "layer.0.attention_scores").inputs[1] =
            "layer.0.key_append".into();
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        plan.decode.state_inputs[0].shape[2] = 8;
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.attention_scores").inputs[1] =
            "layer.0.value_view".into();
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.attention_values").inputs[1] =
            "layer.0.key_view".into();
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        let digest = plan.config_digest.clone();
        plan.transformations.push(AppliedMethod {
            component: "unknown/component".into(),
            implementation: "unknown/implementation".into(),
            method_id: "unknown".into(),
            input_digest: digest.clone(),
            configuration_digest: digest,
        });
        operation_mut(&mut plan.prefill, "layer.0.rope_q").attributes["pairing"] =
            json!("interleaved");
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));
    }

    #[test]
    fn dense_qwen_validation_enforces_family_specific_qk_norms() {
        let mut plan = qwen3_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.q_norm").attributes["weight"] =
            json!("wrong.weight");
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen3_plan(8, 2);
        operation_mut(&mut plan.decode, "layer.0.k_norm").attributes["weight_offset"] = json!(1);
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen3_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.q_norm").attributes["epsilon"] =
            json!("0.000002");
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen3_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.k_norm").inputs[0] = "layer.0.q_heads".into();
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        let rope_index = plan
            .prefill
            .operations
            .iter()
            .position(|operation| operation.id == "layer.0.rope_q")
            .unwrap();
        let shape = operation(&plan.prefill, "layer.0.q_heads")
            .output_shape
            .clone();
        plan.prefill.operations.insert(
            rope_index,
            ModelOperation {
                id: "layer.0.q_norm".into(),
                operator: ModelOperator::RmsNorm,
                layer: Some(0),
                state_kind: None,
                inputs: vec!["layer.0.q_heads".into()],
                output_shape: shape,
                attributes: json!({
                    "epsilon": "0.000001",
                    "weight": "model.layers.0.self_attn.q_norm.weight",
                    "weight_offset": 0
                }),
            },
        );
        operation_mut(&mut plan.prefill, "layer.0.rope_q").inputs[0] = "layer.0.q_norm".into();
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));
    }

    #[test]
    fn dense_qwen_validation_rejects_same_shape_attention_rewires() {
        for (operation_id, input_index, replacement) in [
            ("layer.0.k_heads", 0, "layer.0.v_linear"),
            ("layer.0.key_append", 0, "layer.0.v_heads"),
            ("layer.0.value_append", 0, "layer.0.rope_k"),
            ("layer.0.causal_mask", 0, "layer.0.attention_scores"),
            ("layer.0.softmax", 0, "layer.0.attention_scale"),
            ("layer.0.attention_values", 0, "layer.0.causal_mask"),
            ("layer.0.attention_hidden", 0, "layer.0.rope_q"),
            ("layer.0.o_proj", 0, "layer.0.q_linear"),
            ("layer.0.attention_residual", 1, "layer.0.input_norm"),
        ] {
            let mut plan = qwen2_plan(8, 2);
            operation_mut(&mut plan.prefill, operation_id).inputs[input_index] = replacement.into();
            assert!(
                matches!(plan.validate(), Err(ModelError::Incomplete(_))),
                "accepted rewire {operation_id}[{input_index}] -> {replacement}"
            );
        }

        let mut equal_heads = config();
        equal_heads.num_key_value_heads = equal_heads.num_attention_heads;
        let mut plan = lower_qwen_decoder(
            &equal_heads,
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 8,
                max_new_tokens: 2,
            },
        )
        .unwrap();
        operation_mut(&mut plan.prefill, "layer.0.attention_scores").inputs[0] =
            "layer.0.rope_k".into();
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));
    }

    #[test]
    fn qwen3_qk_norm_epsilon_tracks_configured_direct_norm_epsilon() {
        let mut document: Value = serde_json::from_slice(MINI_CODER_4B_CONFIG).unwrap();
        document["rms_norm_eps"] = json!("0.000002");
        let mut plan = lower_model_json(
            &serde_json::to_vec(&document).unwrap(),
            DecoderWorkload {
                batch: 1,
                max_input_tokens: 8,
                max_new_tokens: 2,
            },
        )
        .unwrap();
        assert_eq!(
            operation(&plan.prefill, "layer.0.input_norm").attributes["epsilon"],
            "0.000002"
        );
        assert_eq!(
            operation(&plan.prefill, "layer.0.q_norm").attributes["epsilon"],
            "0.000002"
        );
        plan.validate().unwrap();

        operation_mut(&mut plan.prefill, "layer.0.q_norm").attributes["epsilon"] = json!("2e-6");
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));
    }

    #[test]
    fn dense_qwen_validation_rejects_mlp_interlayer_and_tail_bypasses() {
        for (operation_id, input_index, replacement) in [
            ("layer.0.post_norm", 0, "layer.0.input_norm"),
            ("layer.0.gate_proj", 0, "layer.0.attention_residual"),
            ("layer.0.silu", 0, "layer.0.up_proj"),
            ("layer.0.gated_multiply", 0, "layer.0.up_proj"),
            ("layer.0.down_proj", 0, "layer.0.up_proj"),
            ("layer.0.mlp_residual", 0, "layer.0.input_norm"),
            ("layer.1.input_norm", 0, "layer.0.attention_residual"),
            ("final_norm", 0, "layer.23.attention_residual"),
            ("last_hidden", 0, "layer.23.mlp_residual"),
            ("token_feedback", 0, "output_head"),
        ] {
            let mut plan = qwen2_plan(8, 2);
            operation_mut(&mut plan.prefill, operation_id).inputs[input_index] = replacement.into();
            assert!(
                matches!(plan.validate(), Err(ModelError::Incomplete(_))),
                "accepted rewire {operation_id}[{input_index}] -> {replacement}"
            );
        }

        let mut plan = qwen2_plan(8, 2);
        let last = operation_mut(&mut plan.prefill, "last_hidden");
        last.inputs = vec!["final_norm".into()];
        last.attributes = json!({"axis": 1});
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        let last = operation_mut(&mut plan.decode, "last_hidden");
        last.inputs = vec!["final_norm".into()];
        last.attributes = json!({"axis": 1});
        plan.validate().unwrap();
    }

    #[test]
    fn dense_qwen_validation_rejects_cross_phase_epsilon_and_theta_drift() {
        let mut plan = qwen2_plan(8, 2);
        for operation in &mut plan.decode.operations {
            if operation.operator == ModelOperator::RmsNorm {
                operation.attributes["epsilon"] = json!("0.000002");
            }
        }
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        operation_mut(&mut plan.prefill, "layer.0.rope_k").attributes["theta"] = json!(1_000_001);
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));

        let mut plan = qwen2_plan(8, 2);
        for operation in &mut plan.decode.operations {
            if operation.operator == ModelOperator::RotaryEmbedding {
                operation.attributes["theta"] = json!(1_000_001);
            }
        }
        assert!(matches!(plan.validate(), Err(ModelError::Incomplete(_))));
    }

    #[test]
    fn dense_qwen_validation_rejects_cross_phase_output_head_drift() {
        let plan = qwen2_plan(8, 2);
        assert_eq!(
            operation(&plan.prefill, "output_head").attributes,
            json!({
                "weight": "model.embed_tokens.weight",
                "tied": true,
                "input_layout": "batch_hidden",
                "output_layout": "batch_vocabulary",
                "compute_dtype": "model_native",
                "output_dtype": "model_native"
            })
        );

        let mut tampered = plan.clone();
        let output = operation_mut(&mut tampered.prefill, "output_head");
        output.attributes["weight"] = json!("lm_head.weight");
        output.attributes["tied"] = json!(false);
        assert!(matches!(
            tampered.validate(),
            Err(ModelError::Incomplete(_))
        ));

        let mut tampered = plan.clone();
        operation_mut(&mut tampered.prefill, "output_head").output_shape[1] -= 1;
        assert!(matches!(
            tampered.validate(),
            Err(ModelError::Incomplete(_))
        ));

        let mut tampered = plan;
        operation_mut(&mut tampered.decode, "output_head").attributes["output_layout"] =
            json!("batch_hidden");
        assert!(matches!(
            tampered.validate(),
            Err(ModelError::Incomplete(_))
        ));
    }
}
