//! Bounded, model-neutral rotary frequency scaling descriptors.

use super::{DecoderGraph, ModelError, ModelOperation, ModelOperator};
use serde_json::{json, Value};

pub(crate) const WAVELENGTH_COEFFICIENT_PROFILE: &str = "pllm.numeric.rope.float32.wavelength.v1";
pub(crate) const PER_FREQUENCY_COEFFICIENT_PROFILE: &str =
    "pllm.numeric.rope.float32.per_frequency.v1";
const MAX_POSITION: u64 = 1 << 24;

/// Exact existing float32 wavelength executor semantics, without family or
/// method admission. Runtime values and absolute positions remain caller-checked.
/// Dense consumers retain full-width rotary and matching graph/input geometry.
pub fn is_float32_wavelength_rotary(graph: &DecoderGraph, operation: &ModelOperation) -> bool {
    operation.operator == ModelOperator::RotaryEmbedding
        && operation.inputs.len() == 2
        && operation.inputs[1] == "input.positions"
        && graph.maximum_key_sequence > 0
        && graph.maximum_key_sequence <= MAX_POSITION
        && graph.operations.iter().find(|input| Some(&input.id) == operation.inputs.first())
            .is_some_and(|input| input.output_shape == operation.output_shape)
        && operation.output_shape.first() == Some(&graph.batch)
        && operation.output_shape.get(2) == Some(&graph.query_sequence)
        && operation.attributes["rotary_dimensions"].as_u64()
            == operation.output_shape.last().copied()
        && valid_wavelength_attributes(&operation.attributes, &operation.output_shape)
}

pub(crate) fn valid_wavelength_attributes(value: &Value, shape: &[u64]) -> bool {
    let Some(attributes) = value.as_object() else {
        return false;
    };
    let keys = ["theta", "rotary_dimensions", "pairing", "position_policy",
        "coefficient_profile", "input_layout", "output_layout", "tail_policy", "frequency_scaling"];
    attributes.len() == keys.len()
        && attributes.keys().all(|key| keys.contains(&key.as_str()))
        && shape.len() == 4
        && shape.iter().all(|dimension| *dimension > 0)
        && attributes.get("theta").and_then(Value::as_u64).is_some_and(|theta| theta > 0)
        && attributes.get("rotary_dimensions").and_then(Value::as_u64)
            .is_some_and(|width| width >= 2 && width % 2 == 0 && width <= shape[3])
        && attributes.get("pairing").and_then(Value::as_str) == Some("split_half")
        && attributes.get("position_policy").and_then(Value::as_str) == Some("sequential_absolute")
        && attributes.get("coefficient_profile").and_then(Value::as_str)
            == Some(WAVELENGTH_COEFFICIENT_PROFILE)
        && attributes.get("input_layout").and_then(Value::as_str) == Some("batch_heads_sequence_feature")
        && attributes.get("output_layout").and_then(Value::as_str) == Some("batch_heads_sequence_feature")
        && attributes.get("tail_policy").and_then(Value::as_str) == Some("unchanged")
        && attributes.get("frequency_scaling").is_some_and(valid_wavelength_descriptor)
}

pub(crate) fn source_descriptor(
    source: Option<&Value>,
    max_position_embeddings: u64,
) -> Result<Option<Value>, ModelError> {
    let Some(source) = source else {
        return Ok(None);
    };
    let fields = source.as_object().ok_or_else(|| {
        ModelError::Unsupported("rotary frequency scaling must be an object".into())
    })?;
    if fields.len() != 5 || fields.get("rope_type").and_then(Value::as_str) != Some("llama3") {
        return Err(ModelError::Unsupported(
            "only bounded llama3 wavelength-transition RoPE is supported".into(),
        ));
    }
    let descriptor = json!({
        "kind": "wavelength_transition",
        "factor": fields.get("factor"),
        "low_freq_factor": fields.get("low_freq_factor"),
        "high_freq_factor": fields.get("high_freq_factor"),
        "original_max_position_embeddings": fields.get("original_max_position_embeddings"),
    });
    if !valid_wavelength_descriptor(&descriptor)
        || max_position_embeddings > MAX_POSITION
        || descriptor["original_max_position_embeddings"]
            .as_u64()
            .is_none_or(|original| original >= max_position_embeddings)
    {
        return Err(ModelError::Unsupported(
            "rotary wavelength transition exceeds its numeric or context bounds".into(),
        ));
    }
    Ok(Some(descriptor))
}

pub(crate) fn valid_wavelength_descriptor(value: &Value) -> bool {
    let Some(fields) = value.as_object() else {
        return false;
    };
    if fields.len() != 5
        || fields.get("kind").and_then(Value::as_str) != Some("wavelength_transition")
    {
        return false;
    }
    let (Some(factor), Some(low), Some(high), Some(original)) = (
        fields.get("factor").and_then(Value::as_f64),
        fields.get("low_freq_factor").and_then(Value::as_f64),
        fields.get("high_freq_factor").and_then(Value::as_f64),
        fields
            .get("original_max_position_embeddings")
            .and_then(Value::as_u64),
    ) else {
        return false;
    };
    factor.is_finite()
        && (1.0..=256.0).contains(&factor)
        && (factor as f32) > 1.0
        && low.is_finite()
        && (1.0 / 256.0..=256.0).contains(&low)
        && high.is_finite()
        && (high as f32) - (low as f32) >= 1.0 / 256.0
        && high <= 256.0
        && (1..=MAX_POSITION).contains(&original)
}

pub(crate) fn valid_per_frequency_descriptor(value: &Value, rotary_dimensions: u64) -> bool {
    let Some(fields) = value.as_object() else {
        return false;
    };
    if fields.len() != 5
        || fields.get("kind").and_then(Value::as_str) != Some("per_frequency_context")
        || rotary_dimensions == 0
        || rotary_dimensions % 2 != 0
    {
        return false;
    }
    let (Some(original), Some(factor), Some(short), Some(long)) = (
        fields
            .get("original_max_position_embeddings")
            .and_then(Value::as_u64),
        fields.get("factor").and_then(Value::as_f64),
        fields.get("short_factor").and_then(Value::as_array),
        fields.get("long_factor").and_then(Value::as_array),
    ) else {
        return false;
    };
    let width = usize::try_from(rotary_dimensions / 2).ok();
    (2..=MAX_POSITION).contains(&original)
        && factor.is_finite()
        && (1.0..=256.0).contains(&factor)
        && width.is_some_and(|width| short.len() == width && long.len() == width)
        && short.iter().chain(long).all(|value| {
            value
                .as_f64()
                .is_some_and(|factor| factor.is_finite() && (1.0 / 256.0..=256.0).contains(&factor))
        })
}
