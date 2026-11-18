use super::*;
use crate::{Qwen3Config, Qwen3ConfigField, QwenConfig, QwenConfigField};
use serde_json::json;

fn qwen2() -> Value {
    json!({
        "model_type": "qwen2", "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "vocab_size": 258, "max_position_embeddings": 256, "hidden_act": "silu",
        "rms_norm_eps": "0.000001", "rope_theta": 10000, "tie_word_embeddings": false
    })
}

fn qwen3() -> Value {
    let mut value = qwen2();
    value["model_type"] = json!("qwen3");
    for (key, field) in [
        ("head_dim", json!(8)), ("attention_bias", json!(false)),
        ("attention_dropout", json!("0")), ("use_sliding_window", json!(false)),
        ("use_cache", json!(true)), ("max_window_layers", json!(2)),
    ] {
        value[key] = field;
    }
    value
}

fn llama() -> Value {
    json!({
        "model_type": "llama", "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4,
        "vocab_size": 258, "max_position_embeddings": 256
    })
}

#[test]
fn emitted_types_keep_original_traits_and_field_types() {
    fn config<T: Clone + std::fmt::Debug + Serialize + for<'de> Deserialize<'de>>() {}
    fn eq_config<T: Clone + std::fmt::Debug + Serialize + for<'de> Deserialize<'de> + Eq + PartialEq>() {}
    eq_config::<QwenConfig>();
    eq_config::<Qwen3Config>();
    config::<SourceConfig>(); // No extra Eq/PartialEq contract on the f64 role.
    let q: QwenConfig = serde_json::from_value(qwen2()).unwrap();
    let _: (&String, &u64, &u32, &bool, &Option<u64>, &Option<bool>) = (
        &q.model_type, &q.hidden_size, &q.num_hidden_layers,
        &q.tie_word_embeddings, &q.sliding_window, &q.use_sliding_window,
    );
    let q: Qwen3Config = serde_json::from_value(qwen3()).unwrap();
    let _: (&String, &u64, &Option<Value>, &Option<Vec<String>>) = (
        &q.attention_dropout, &q.head_dim, &q.rope_scaling, &q.layer_types,
    );
    let l: SourceConfig = serde_json::from_value(llama()).unwrap();
    let _: (&f64, &Option<u32>, &Option<u64>, &Option<bool>) = (
        &l.attention_dropout, &l.num_key_value_heads, &l.head_dim, &l.use_cache,
    );
}

#[test]
fn qwen2_generated_private_field_ids_keep_source_order_and_names() {
    use QwenConfigField as F;
    let ids = [F::model_type, F::hidden_size, F::intermediate_size,
        F::num_hidden_layers, F::num_attention_heads, F::num_key_value_heads,
        F::vocab_size, F::max_position_embeddings, F::hidden_act, F::rms_norm_eps,
        F::rope_theta, F::tie_word_embeddings, F::sliding_window, F::use_sliding_window];
    let names = ["model_type", "hidden_size", "intermediate_size",
        "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "vocab_size", "max_position_embeddings", "hidden_act", "rms_norm_eps",
        "rope_theta", "tie_word_embeddings", "sliding_window", "use_sliding_window"];
    for (index, id) in ids.into_iter().enumerate() {
        assert_eq!(id as usize, index);
        assert_eq!(id.as_str(), names[index]);
    }
}

#[test]
fn qwen3_generated_private_field_ids_keep_source_order_and_names() {
    use Qwen3ConfigField as F;
    let ids = [F::model_type, F::hidden_size, F::intermediate_size,
        F::num_hidden_layers, F::num_attention_heads, F::num_key_value_heads,
        F::vocab_size, F::max_position_embeddings, F::head_dim, F::hidden_act,
        F::rms_norm_eps, F::rope_theta, F::tie_word_embeddings, F::attention_bias,
        F::attention_dropout, F::rope_scaling, F::sliding_window,
        F::use_sliding_window, F::use_cache, F::max_window_layers, F::layer_types];
    let names = ["model_type", "hidden_size", "intermediate_size",
        "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "vocab_size", "max_position_embeddings", "head_dim", "hidden_act",
        "rms_norm_eps", "rope_theta", "tie_word_embeddings", "attention_bias",
        "attention_dropout", "rope_scaling", "sliding_window",
        "use_sliding_window", "use_cache", "max_window_layers", "layer_types"];
    for (index, id) in ids.into_iter().enumerate() {
        assert_eq!(id as usize, index);
        assert_eq!(id.as_str(), names[index]);
    }
}

#[test]
fn llama_generated_private_field_ids_keep_source_order_and_names() {
    use SourceConfigField as F;
    let ids = [F::model_type, F::hidden_size, F::intermediate_size,
        F::num_hidden_layers, F::num_attention_heads, F::num_key_value_heads,
        F::vocab_size, F::max_position_embeddings, F::hidden_act, F::rms_norm_eps,
        F::rope_theta, F::tie_word_embeddings, F::head_dim, F::attention_bias,
        F::mlp_bias, F::attention_dropout, F::rope_scaling, F::sliding_window,
        F::use_cache, F::pretraining_tp];
    let names = ["model_type", "hidden_size", "intermediate_size",
        "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "vocab_size", "max_position_embeddings", "hidden_act", "rms_norm_eps",
        "rope_theta", "tie_word_embeddings", "head_dim", "attention_bias",
        "mlp_bias", "attention_dropout", "rope_scaling", "sliding_window",
        "use_cache", "pretraining_tp"];
    for (index, id) in ids.into_iter().enumerate() {
        assert_eq!(id as usize, index);
        assert_eq!(id.as_str(), names[index]);
    }
}

#[test]
fn qwen2_explicit_optional_none_still_omits_serialized_keys() {
    for explicit_null in [false, true] {
        let mut document = qwen2();
        if explicit_null {
            document["sliding_window"] = Value::Null;
            document["use_sliding_window"] = Value::Null;
        }
        let q: QwenConfig = serde_json::from_value(document).unwrap();
        assert_eq!(q.sliding_window, None);
        assert_eq!(q.use_sliding_window, None);
        assert_eq!(serde_json::to_value(q).unwrap(), qwen2());
    }
}

#[test]
fn qwen3_implicit_optional_none_still_serializes_null() {
    for explicit_null in [false, true] {
        let mut document = qwen3();
        let mut expected = qwen3();
        for name in ["rope_scaling", "sliding_window", "layer_types"] {
            expected[name] = Value::Null;
            if explicit_null { document[name] = Value::Null; }
        }
        let q: Qwen3Config = serde_json::from_value(document).unwrap();
        assert!(q.rope_scaling.is_none() && q.sliding_window.is_none() && q.layer_types.is_none());
        assert_eq!(serde_json::to_value(q).unwrap(), expected);
    }
}

#[test]
fn llama_existing_named_and_bool_float_defaults_still_keep_optional_nulls() {
    let l: SourceConfig = serde_json::from_value(llama()).unwrap();
    // Independent original-value oracles, not calls to the default functions.
    assert_eq!(l.hidden_act, "silu");
    assert_eq!(l.rms_norm_eps, "0.000001");
    assert_eq!(l.rope_theta, 10_000);
    assert!(!l.tie_word_embeddings && !l.attention_bias && !l.mlp_bias);
    assert_eq!(l.attention_dropout.to_bits(), 0.0_f64.to_bits());
    let mut expected = llama();
    for (key, value) in [
        ("hidden_act", json!("silu")), ("rms_norm_eps", json!("0.000001")),
        ("rope_theta", json!(10_000)), ("tie_word_embeddings", json!(false)),
        ("attention_bias", json!(false)), ("mlp_bias", json!(false)),
        ("attention_dropout", json!(0.0)),
    ] { expected[key] = value; }
    for key in ["num_key_value_heads", "head_dim", "rope_scaling", "sliding_window", "use_cache", "pretraining_tp"] {
        expected[key] = Value::Null;
    }
    assert_eq!(serde_json::to_value(l).unwrap(), expected);
    let mut explicit_nulls = llama();
    for key in ["num_key_value_heads", "head_dim", "rope_scaling", "sliding_window", "use_cache", "pretraining_tp"] {
        explicit_nulls[key] = Value::Null;
    }
    let l: SourceConfig = serde_json::from_value(explicit_nulls).unwrap();
    assert_eq!(serde_json::to_value(l).unwrap(), expected);
}

#[test]
fn populated_optionals_keep_original_keys_and_values() {
    let mut q = qwen2();
    q["sliding_window"] = json!(16);
    q["use_sliding_window"] = json!(false);
    assert_eq!(serde_json::to_value(serde_json::from_value::<QwenConfig>(q.clone()).unwrap()).unwrap(), q);
    let mut q = qwen3();
    q["rope_scaling"] = json!({"rope_type": "default"});
    q["sliding_window"] = json!(16);
    q["layer_types"] = json!(["full_attention", "full_attention"]);
    assert_eq!(serde_json::to_value(serde_json::from_value::<Qwen3Config>(q.clone()).unwrap()).unwrap(), q);
    let mut l = llama();
    for (key, value) in [("num_key_value_heads", json!(2)), ("head_dim", json!(8)),
        ("rope_scaling", json!({"rope_type": "default"})), ("sliding_window", json!(16)),
        ("use_cache", json!(true)), ("pretraining_tp", json!(1))] {
        l[key] = value;
    }
    let source: SourceConfig = serde_json::from_value(l.clone()).unwrap();
    let serialized = serde_json::to_value(source).unwrap();
    for (key, value) in l.as_object().unwrap() { assert_eq!(&serialized[key], value); }
}

fn rejects(role: usize, document: Value) -> bool {
    match role {
        0 => serde_json::from_value::<QwenConfig>(document).is_err(),
        1 => serde_json::from_value::<Qwen3Config>(document).is_err(),
        2 => serde_json::from_value::<SourceConfig>(document).is_err(),
        _ => panic!("unknown test role"),
    }
}

#[test]
fn every_required_field_still_rejects_missing_and_null() {
    // These three minimal documents contain only the independently listed
    // required fields; no generated field-ID traversal derives this oracle.
    for (role, base) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        assert!(!rejects(role, base.clone()));
        for key in base.as_object().unwrap().keys() {
            let mut missing = base.clone();
            missing.as_object_mut().unwrap().remove(key);
            assert!(rejects(role, missing), "role {role}, missing {key}");
            let mut null = base.clone();
            null[key] = Value::Null;
            assert!(rejects(role, null), "role {role}, null {key}");
        }
    }
}

#[test]
fn ordinary_u64_dimensions_do_not_gain_the_integral_float_codec() {
    for (role, base) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        for key in ["hidden_size", "intermediate_size", "vocab_size", "max_position_embeddings"] {
            let mut document = base.clone();
            document[key] = serde_json::from_str("1.0").unwrap();
            assert!(rejects(role, document), "role {role}, {key}");
        }
        let mut document = base;
        document["head_dim"] = serde_json::from_str("1.0").unwrap();
        if role != 0 { assert!(rejects(role, document)); }
    }
}

fn decoded_rope(role: usize, document: Value) -> u64 {
    match role {
        0 => serde_json::from_value::<QwenConfig>(document).unwrap().rope_theta,
        1 => serde_json::from_value::<Qwen3Config>(document).unwrap().rope_theta,
        2 => serde_json::from_value::<SourceConfig>(document).unwrap().rope_theta,
        _ => panic!("unknown test role"),
    }
}

#[test]
fn integral_codec_keeps_float_integer_negative_zero_and_integer_max_acceptance() {
    // Deserialization contract ONLY: subsequent semantic validation may reject
    // zero, unrelated to the unchanged custom integral codec.
    for (role, base) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        for (raw, expected) in [("1.0", 1), ("-0.0", 0), ("18446744073709551615", u64::MAX)] {
            let mut document = base.clone();
            document["rope_theta"] = serde_json::from_str(raw).unwrap();
            assert_eq!(decoded_rope(role, document), expected);
        }
    }
}

#[test]
fn integral_codec_keeps_float_two_to_64_fractional_negative_and_nonnumber_rejections() {
    for (role, base) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        for raw in ["18446744073709551616.0", "1.5", "-1", "null", "true", "\"10000\""] {
            let mut document = base.clone();
            document["rope_theta"] = serde_json::from_str(raw).unwrap();
            assert!(rejects(role, document), "role {role}, {raw}");
        }
    }
}

#[test]
fn decimal_fields_keep_verbatim_string_and_number_stringification() {
    for (role, base) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        for (value, expected) in [(json!("1e-6"), "1e-6"), (json!(0.125), "0.125")] {
            let mut document = base.clone();
            document["rms_norm_eps"] = value.clone();
            if role == 1 { document["attention_dropout"] = value; }
            let serialized = match role {
                0 => serde_json::to_value(serde_json::from_value::<QwenConfig>(document).unwrap()).unwrap(),
                1 => serde_json::to_value(serde_json::from_value::<Qwen3Config>(document).unwrap()).unwrap(),
                2 => serde_json::to_value(serde_json::from_value::<SourceConfig>(document).unwrap()).unwrap(),
                _ => unreachable!(),
            };
            assert_eq!(serialized["rms_norm_eps"], json!(expected));
            if role == 1 { assert_eq!(serialized["attention_dropout"], json!(expected)); }
        }
    }
}

#[test]
fn decimal_fields_reject_null_bool_list_and_object_without_default_fallback() {
    for (role, base) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        for bad in [Value::Null, json!(false), json!([]), json!({})] {
            let mut document = base.clone();
            document["rms_norm_eps"] = bad.clone();
            assert!(rejects(role, document));
            if role == 1 {
                let mut document = base.clone();
                document["attention_dropout"] = bad;
                assert!(rejects(role, document));
            }
        }
    }
}

#[test]
fn llama_defaulted_scalar_null_is_not_missing_and_f64_is_not_decimal_text() {
    for key in ["hidden_act", "rope_theta", "tie_word_embeddings", "attention_bias", "mlp_bias", "attention_dropout"] {
        let mut document = llama();
        document[key] = Value::Null;
        assert!(serde_json::from_value::<SourceConfig>(document).is_err(), "{key}");
    }
    let mut document = llama();
    document["attention_dropout"] = json!(0.125);
    document["hidden_act"] = json!("caller-supplied-act");
    document["tie_word_embeddings"] = json!(true);
    document["attention_bias"] = json!(true);
    document["mlp_bias"] = json!(true);
    // Deserialization only, not a claim these values pass model validation.
    let l: SourceConfig = serde_json::from_value(document.clone()).unwrap();
    assert_eq!(l.attention_dropout, 0.125);
    assert_eq!(l.hidden_act, "caller-supplied-act");
    assert!(l.tie_word_embeddings && l.attention_bias && l.mlp_bias);
    document["attention_dropout"] = json!("0.125");
    assert!(serde_json::from_value::<SourceConfig>(document).is_err());
}

fn source_census(role: usize, document: &Value)
    -> Result<Option<crate::config_census::TypedSerializedCensus>, crate::config_census::CensusError> {
    match role {
        0 => QwenConfig::serialized_source_census(document),
        1 => Qwen3Config::serialized_source_census(document),
        2 => SourceConfig::serialized_source_census(document),
        _ => panic!("unknown test role"),
    }
}

fn actual_typed_serialized(role: usize, document: &Value) -> Result<Value, serde_json::Error> {
    fn serialized<T: Serialize>(typed: T) -> Result<Value, serde_json::Error> {
        let value = serde_json::to_value(&typed)?;
        // Exercise the actual canonical digest route as well as Serde's Value
        // route. Key ordering cannot change the census's complete encoded length.
        assert_eq!(pllm_types::canonical_digest("census.parity", &typed),
            pllm_types::canonical_digest("census.parity", &value));
        Ok(value)
    }
    match role {
        0 => serialized(QwenConfig::deserialize(document)?),
        1 => serialized(Qwen3Config::deserialize(document)?),
        2 => serialized(SourceConfig::deserialize(document)?),
        _ => panic!("unknown test role"),
    }
}

fn assert_serialized_census_parity(role: usize, document: &Value)
    -> crate::config_census::TypedSerializedCensus {
    let typed = actual_typed_serialized(role, document).unwrap();
    let mut expected = crate::config_census::TypedSerializedCensus {
        root_fields: typed.as_object().unwrap().len(), objects: 1, values: 1,
        encoded_len: serde_json::to_vec(&typed).unwrap().len(), ..Default::default()
    };
    // Independent actual-serialization oracle: no schema field IDs, policies,
    // accumulator, source normalizers, or caller-provided layout in this walk.
    for (key, value) in typed.as_object().unwrap() {
        let encoded_key = serde_json::to_vec(key).unwrap().len();
        expected.key_utf8_bytes += key.len();
        expected.escaped_key_encoded_bytes += encoded_key;
        expected.max_token_bytes = expected.max_token_bytes.max(encoded_key);
        expected.values += 1;
        match value {
            Value::String(text) => {
                let encoded = serde_json::to_vec(text).unwrap().len();
                expected.scalar_string_values += 1;
                expected.scalar_string_payload_bytes += text.len();
                expected.string_values += 1;
                expected.escaped_string_encoded_bytes += encoded;
                expected.max_token_bytes = expected.max_token_bytes.max(encoded);
            }
            Value::Array(elements) => {
                expected.arrays += 1;
                expected.present_string_lists += 1;
                for element in elements {
                    let text = element.as_str().unwrap();
                    let encoded = serde_json::to_vec(text).unwrap().len();
                    expected.values += 1;
                    expected.list_elements += 1;
                    expected.list_string_payload_bytes += text.len();
                    expected.string_values += 1;
                    expected.escaped_string_encoded_bytes += encoded;
                    expected.max_token_bytes = expected.max_token_bytes.max(encoded);
                }
            }
            Value::Null => {
                expected.null_values += 1;
                expected.max_token_bytes = expected.max_token_bytes.max(4);
            }
            Value::Bool(boolean) => {
                expected.bool_values += 1;
                expected.max_token_bytes = expected.max_token_bytes.max(if *boolean { 4 } else { 5 });
            }
            Value::Number(_) => {
                let encoded = serde_json::to_vec(value).unwrap().len();
                expected.number_values += 1;
                expected.max_numeric_rendered_bytes = expected.max_numeric_rendered_bytes.max(encoded);
                expected.max_token_bytes = expected.max_token_bytes.max(encoded);
            }
            Value::Object(_) => panic!("opaque JSON outside supported census"),
        }
    }
    // Decimal Number Display is a numeric rendering, but its normalized TYPE is
    // String. Independently include that source rendering in this one maximum.
    for key in ["rms_norm_eps", "attention_dropout"] {
        if key == "attention_dropout" && role != 1 { continue; }
        if let Some(Value::Number(number)) = document.get(key) {
            expected.max_numeric_rendered_bytes = expected.max_numeric_rendered_bytes.max(number.to_string().len());
        }
    }
    let actual = source_census(role, document).unwrap().unwrap();
    assert_eq!(actual, expected, "role {role}");
    assert_eq!(actual.values, actual.objects + actual.arrays + actual.null_values
        + actual.bool_values + actual.number_values + actual.string_values);
    assert_eq!(actual.string_values, actual.scalar_string_values + actual.list_elements);
    actual
}

#[test]
fn serialized_census_matches_typed_defaults_and_optional_policies() {
    for (role, base) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        let omitted = assert_serialized_census_parity(role, &base);
        let optional: &[&str] = match role {
            0 => &["sliding_window", "use_sliding_window"],
            1 => &["rope_scaling", "sliding_window", "layer_types"],
            _ => &["num_key_value_heads", "head_dim", "rope_scaling", "sliding_window", "use_cache", "pretraining_tp"],
        };
        let mut nulls = base.clone();
        for key in optional { nulls[*key] = Value::Null; }
        assert_eq!(assert_serialized_census_parity(role, &nulls), omitted);
        let mut populated = base;
        populated["sliding_window"] = json!(16);
        if role == 0 { populated["use_sliding_window"] = json!(false); }
        if role == 1 { populated["layer_types"] = json!([]); }
        if role == 2 {
            for (key, value) in [("num_key_value_heads", json!(2)), ("head_dim", json!(8)),
                ("use_cache", json!(true)), ("pretraining_tp", json!(1))] {
                populated[key] = value;
            }
        }
        assert_serialized_census_parity(role, &populated);
    }
}

#[test]
fn serialized_census_matches_escaped_strings_and_qwen3_lists() {
    let text = "\"\\\n\r\t\u{0000}é🦀".repeat(128);
    for (role, mut document) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        document["hidden_act"] = json!(&text);
        document["rms_norm_eps"] = json!(&text);
        if role == 1 { document["layer_types"] = json!(["", &text, "full_attention"]); }
        let census = assert_serialized_census_parity(role, &document);
        assert!(census.max_token_bytes > text.len());
        assert!(census.escaped_string_encoded_bytes > census.scalar_string_payload_bytes
            + census.list_string_payload_bytes);
        assert_eq!(census.present_string_lists, usize::from(role == 1));
        assert_eq!(census.list_elements, if role == 1 { 3 } else { 0 });
    }
    // Escaped field keys also use the real Serializer, not a handwritten codec.
    let document = json!({});
    let mut census = crate::config_census::Accumulator::new(&document).unwrap();
    census.text("a\"\\\n🦀", &text).unwrap();
    let facts = census.finish().unwrap().unwrap();
    let actual = json!({"a\"\\\n🦀": text});
    assert_eq!(facts.encoded_len, serde_json::to_vec(&actual).unwrap().len());
    assert_eq!(facts.escaped_key_encoded_bytes, serde_json::to_vec("a\"\\\n🦀").unwrap().len());
}

#[test]
fn serialized_census_required_null_and_malformed_fields_match_serde() {
    for (role, base) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        for key in base.as_object().unwrap().keys() {
            for absent in [false, true] {
                let mut document = base.clone();
                if absent { document.as_object_mut().unwrap().remove(key); }
                else { document[key] = Value::Null; }
                assert!(actual_typed_serialized(role, &document).is_err());
                assert_eq!(source_census(role, &document), Err(crate::config_census::CensusError::InvalidField));
            }
        }
        for (key, value) in [("hidden_size", json!(true)), ("num_hidden_layers", json!(1.5)),
            ("hidden_act", json!([])), ("rms_norm_eps", json!({})), ("sliding_window", json!("1"))] {
            let mut document = base.clone();
            document[key] = value;
            assert!(actual_typed_serialized(role, &document).is_err());
            assert_eq!(source_census(role, &document), Err(crate::config_census::CensusError::InvalidField));
        }
    }
    for key in ["hidden_act", "rms_norm_eps", "rope_theta", "tie_word_embeddings",
        "attention_bias", "mlp_bias", "attention_dropout"] {
        let mut document = llama();
        document[key] = Value::Null;
        assert!(actual_typed_serialized(2, &document).is_err());
        assert_eq!(source_census(2, &document), Err(crate::config_census::CensusError::InvalidField));
    }
    for value in [json!(false), json!(["valid", 7]), json!([null])] {
        let mut document = qwen3();
        document["layer_types"] = value;
        assert!(actual_typed_serialized(1, &document).is_err());
        assert_eq!(source_census(1, &document), Err(crate::config_census::CensusError::InvalidField));
    }
    for document in [Value::Null, json!([]), json!(1)] {
        assert_eq!(source_census(0, &document), Err(crate::config_census::CensusError::InvalidField));
    }
}

#[test]
fn serialized_census_preserves_integral_and_ordinary_numeric_domains() {
    for (role, base) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        for raw in ["0", "-0.0", "1.0", "10000.0", "18446744073709551615", "18446744073709549568.0"] {
            let mut document = base.clone();
            document["rope_theta"] = serde_json::from_str(raw).unwrap();
            assert_serialized_census_parity(role, &document);
        }
        for raw in ["18446744073709551616.0", "18446744073709551615.0", "1.5", "-1", "true", "\"10000\"", "null"] {
            let mut document = base.clone();
            document["rope_theta"] = serde_json::from_str(raw).unwrap();
            assert!(actual_typed_serialized(role, &document).is_err(), "role {role}, {raw}");
            assert_eq!(source_census(role, &document), Err(crate::config_census::CensusError::InvalidField));
        }
        for key in ["hidden_size", "num_hidden_layers"] {
            for raw in ["1.0", "-0.0", "-1"] {
                let mut document = base.clone();
                document[key] = serde_json::from_str(raw).unwrap();
                assert!(actual_typed_serialized(role, &document).is_err());
                assert_eq!(source_census(role, &document), Err(crate::config_census::CensusError::InvalidField));
            }
        }
        let mut document = base;
        document["hidden_size"] = json!(u64::MAX);
        document["num_hidden_layers"] = json!(u32::MAX);
        assert_serialized_census_parity(role, &document);
        document["num_hidden_layers"] = json!(u64::from(u32::MAX) + 1);
        assert!(actual_typed_serialized(role, &document).is_err());
        assert_eq!(source_census(role, &document), Err(crate::config_census::CensusError::InvalidField));
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(serde_json::Number::from_f64(value).is_none());
        let mut document = qwen2();
        document["rope_theta"] = json!(value); // Value route represents nonfinite as null.
        assert!(actual_typed_serialized(0, &document).is_err());
        assert_eq!(source_census(0, &document), Err(crate::config_census::CensusError::InvalidField));
    }
    assert!(serde_json::from_str::<Value>("1e400").is_err());
}

#[test]
fn serialized_census_preserves_decimal_and_f64_renderings() {
    for (role, base) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        for value in [json!("1e-6"), json!("arbitrary\"\\\n"), json!(0.0), json!(-0.0),
            json!(u64::MAX), json!(1e200), json!(1e-200)] {
            let mut document = base.clone();
            document["rms_norm_eps"] = value.clone();
            if role == 1 { document["attention_dropout"] = value; }
            assert_serialized_census_parity(role, &document);
            let serialized = actual_typed_serialized(role, &document).unwrap();
            assert!(serialized["rms_norm_eps"].is_string());
            if role == 1 { assert!(serialized["attention_dropout"].is_string()); }
        }
    }
    for raw in ["0.0", "-0.0", "0", "1", "0.125", "1e-200", "1e200"] {
        let mut document = llama();
        document["attention_dropout"] = serde_json::from_str(raw).unwrap();
        assert_serialized_census_parity(2, &document);
        let typed = SourceConfig::deserialize(&document).unwrap();
        if raw == "-0.0" { assert_eq!(typed.attention_dropout.to_bits(), (-0.0f64).to_bits()); }
        if raw == "0.0" { assert_eq!(typed.attention_dropout.to_bits(), 0.0f64.to_bits()); }
    }
    for value in [json!("0.0"), json!(false), Value::Null] {
        let mut document = llama();
        document["attention_dropout"] = value;
        assert!(actual_typed_serialized(2, &document).is_err());
        assert_eq!(source_census(2, &document), Err(crate::config_census::CensusError::InvalidField));
    }
}

#[test]
fn serialized_census_ignores_metadata_and_declines_opaque_json() {
    for (role, base) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        let baseline = assert_serialized_census_parity(role, &base);
        let mut document = base.clone();
        document["ignored_metadata"] = json!({"hidden_size": null, "unused": "x".repeat(16384)});
        assert_eq!(assert_serialized_census_parity(role, &document), baseline);
        for value in [json!({"rope_type":"default"}), json!([null, {}]), json!(false), json!(17), json!("unused")] {
            document["rope_scaling"] = value;
            assert!(actual_typed_serialized(role, &document).is_ok());
            if role == 0 { assert_eq!(source_census(role, &document).unwrap(), Some(baseline)); }
            else { assert_eq!(source_census(role, &document).unwrap(), None); }
        }
        // Unsupported JSON is not an early exit that hides malformed known fields.
        document["hidden_size"] = json!(false);
        assert_eq!(source_census(role, &document), Err(crate::config_census::CensusError::InvalidField));
    }
}

#[test]
fn serialized_census_quote_callback_is_inactive_and_factory_separate() {
    let workload = crate::DecoderWorkload { batch: 1, max_input_tokens: 2, max_new_tokens: 2 };
    let expansion = crate::DecoderExpansionBudget {
        max_layers: 8, max_feature_width: 512, max_attention_heads: 64,
        max_vocabulary: 1024, max_tensor_elements: 1 << 20,
    };
    let limits = crate::ConfigLowererLimits {
        max_operations_per_phase: 512, max_string_bytes: 1 << 16,
        max_attribute_nodes: 1 << 20, max_retained_strings: 1 << 24, max_factory_bytes: 1 << 30,
    };
    for (role, document) in [qwen2(), qwen3(), llama()].into_iter().enumerate() {
        let attempts = crate::source_budget::factory_attempts();
        let quote = crate::ConfigLowererQuote::new(&document, workload, expansion, limits).unwrap();
        assert_eq!(crate::source_budget::factory_attempts(), attempts);
        let (_, _, callback) = crate::source_mappings::admitted_representation_lowerer(&document, workload, expansion).unwrap();
        assert_eq!(callback.unwrap()(&document), source_census(role, &document));
        assert_eq!(quote.serialized_source_census(), source_census(role, &document));
        assert_eq!(crate::source_budget::factory_attempts(), attempts);
        quote.construct().unwrap();
        assert_eq!(crate::source_budget::factory_attempts(), attempts + 1);
        // This malformed typed field passes scalar preflight/legacy quotation.
        // New census would fail: successful construction of the quote proves it
        // is not automatically invoked by the ordinary public path.
        let mut malformed = document;
        malformed["hidden_act"] = json!(false);
        let attempts = crate::source_budget::factory_attempts();
        let quote = crate::ConfigLowererQuote::new(&malformed, workload, expansion, limits).unwrap();
        let _ = (quote.metadata(), quote.factory_bytes());
        quote.representation_counts().unwrap();
        quote.representation_retained_bytes().unwrap();
        quote.representation_builder_backing_bytes().unwrap();
        quote.representation_validation_workspace_bytes().unwrap();
        assert_eq!(quote.serialized_source_census(), Err(crate::config_census::CensusError::InvalidField));
        assert_eq!(crate::source_budget::factory_attempts(), attempts);
        assert!(quote.construct().is_err());
        assert_eq!(crate::source_budget::factory_attempts(), attempts + 1);
    }
    let other = json!({"model_type":"gpt2"});
    assert!(crate::source_mappings::metadata_expansion_entry(&other).unwrap().serialized_census.is_none());
}

#[test]
fn serialized_census_checked_overflow_without_large_allocation() {
    assert_eq!(crate::config_census::checked_add(usize::MAX, 0).unwrap(), usize::MAX);
    assert_eq!(crate::config_census::checked_add(usize::MAX, 1), Err(crate::config_census::CensusError::Overflow));
    let document = json!({});
    let mut census = crate::config_census::Accumulator::new(&document).unwrap();
    census.stats.root_fields = usize::MAX;
    assert_eq!(census.text("a", "b"), Err(crate::config_census::CensusError::Overflow));
    let mut census = crate::config_census::Accumulator::new(&document).unwrap();
    census.stats.encoded_len = usize::MAX;
    assert_eq!(census.u64("a", 0), Err(crate::config_census::CensusError::Overflow));
    let mut census = crate::config_census::Accumulator::new(&document).unwrap();
    census.stats.escaped_key_encoded_bytes = usize::MAX;
    assert_eq!(census.null("a"), Err(crate::config_census::CensusError::Overflow));
    let mut census = crate::config_census::Accumulator::new(&document).unwrap();
    census.stats.scalar_string_payload_bytes = usize::MAX;
    assert_eq!(census.text("a", "b"), Err(crate::config_census::CensusError::Overflow));
    let mut census = crate::config_census::Accumulator::new(&document).unwrap();
    census.stats.bool_values = usize::MAX;
    assert_eq!(census.boolean("a", false), Err(crate::config_census::CensusError::Overflow));
    let mut census = crate::config_census::Accumulator::new(&document).unwrap();
    census.stats.list_elements = usize::MAX;
    assert_eq!(census.string_list("a", &json!(["b"])), Err(crate::config_census::CensusError::Overflow));
    let mut census = crate::config_census::Accumulator::new(&document).unwrap();
    census.stats.arrays = usize::MAX;
    assert_eq!(census.string_list("a", &json!([])), Err(crate::config_census::CensusError::Overflow));
}
