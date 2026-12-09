//! Worker-private borrowed-Value adapter; the Manifest derive owns schema
//! decisions. Decode uses only fixed errors and does not own diagnostics.
//!
//! Audit: serde_json 1.0.151 value/de.rs (borrowed Value/Map, SeqRef,
//! MapRef, EnumRef and VariantRef), with ordinary non-arbitrary-precision
//! Number dispatch. Preserve native map iteration, key-before-value, exact
//! remaining size hints and post-visitor trailing checks, positional structs,
//! null options, and string/single-key-object unit enums.
//!
//! Scope is Manifest-reachable dispatch, not general serde_json replacement.
//! Keys are String/derive identifiers only: numeric/bool/enum map-key coercion,
//! non-unit enum payloads, raw_value/arbitrary_precision extensions unsupported.
//! No parser, Number deserializer, Value deserializer, or JSON error is used by
//! adapter. In particular retained f64 never recovers an original u128 token.

use crate::plan_input::Error;
use serde::de::{
    DeserializeSeed, EnumAccess, MapAccess, SeqAccess, VariantAccess, Visitor,
    value::{BorrowedStrDeserializer, StrDeserializer},
};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};

#[cfg(test)]
use {super::Manifest, serde::de, serde_json::json};

#[derive(Clone, Copy)]
struct Borrowed<'de>(&'de Value);

pub(in crate::replicated_decoder) fn borrowed_manifest_value<'de>(
    value: &'de Value,
) -> impl Deserializer<'de, Error = Error> {
    Borrowed(value)
}

#[cfg(test)]
fn decode(value: &Value) -> Result<Manifest, Error> {
    Manifest::deserialize(borrowed_manifest_value(value))
}

// Observation is test-only, opt-in, thread-local and
// bounded; addresses identify fixture nodes without walking or copying input.
// No allocator, insertion, admission, issuer or production route is hooked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
enum ConstructionEvent {
    TensorKeyRequest,
    TensorKeyHanded(usize),
    TensorValueAccepted(usize),
    TensorValueRefused(usize),
    PublicQ18DeserializeSeq,
    PublicQ18SizeHint(usize),
    PublicQ18FirstRequest,
    PublicQ18FirstRefused,
}

#[cfg(test)]
struct ConstructionTrace {
    tensor_map: usize,
    tensors: [usize; 3],
    public_q18: usize,
    first: usize,
    events: [Option<ConstructionEvent>; 16],
    len: usize,
}

#[cfg(test)]
impl ConstructionTrace {
    fn push(&mut self, event: ConstructionEvent) {
        assert!(self.len < self.events.len(), "construction trace overflow");
        self.events[self.len] = Some(event);
        self.len += 1;
    }
}

#[cfg(test)]
thread_local! {
    static CONSTRUCTION_TRACE: std::cell::RefCell<Option<ConstructionTrace>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn observe(f: impl FnOnce(&mut ConstructionTrace)) {
    CONSTRUCTION_TRACE.with(|slot| {
        if let Some(trace) = slot.borrow_mut().as_mut() {
            f(trace);
        }
    });
}

#[cfg(test)]
fn address<T>(value: &T) -> usize {
    value as *const T as usize
}

// Clear even if a regression panics; parallel tests use separate thread locals.
#[cfg(test)]
struct ConstructionTraceGuard;

#[cfg(test)]
impl Drop for ConstructionTraceGuard {
    fn drop(&mut self) {
        CONSTRUCTION_TRACE.with(|slot| *slot.borrow_mut() = None);
    }
}

struct Sequence<'de>(std::slice::Iter<'de, Value>);

impl<'de> SeqAccess<'de> for Sequence<'de> {
    type Error = Error;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self, seed: T,
    ) -> Result<Option<T::Value>, Error> {
        self.0.next().map(|value| {
            #[cfg(test)]
            let mut tracked = false;
            #[cfg(test)]
            observe(|trace| {
                tracked = address(value) == trace.first;
                if tracked {
                    trace.push(ConstructionEvent::PublicQ18FirstRequest);
                }
            });
            let result = seed.deserialize(Borrowed(value));
            #[cfg(test)]
            observe(|trace| {
                if tracked && result.is_err() {
                    trace.push(ConstructionEvent::PublicQ18FirstRefused);
                }
            });
            result
        }).transpose()
    }

    fn size_hint(&self) -> Option<usize> {
        #[cfg(test)]
        observe(|trace| {
            if self.0.as_slice().first().map(address) == Some(trace.first) {
                trace.push(ConstructionEvent::PublicQ18SizeHint(self.0.len()));
            }
        });
        Some(self.0.len())
    }
}

struct Fields<'de> {
    #[cfg(test)]
    owner: usize,
    iter: <&'de Map<String, Value> as IntoIterator>::IntoIter,
    pending: Option<&'de Value>,
}

impl<'de> MapAccess<'de> for Fields<'de> {
    type Error = Error;

    fn next_key_seed<T: DeserializeSeed<'de>>(
        &mut self, seed: T,
    ) -> Result<Option<T::Value>, Error> {
        #[cfg(test)]
        observe(|trace| {
            if self.owner == trace.tensor_map {
                trace.push(ConstructionEvent::TensorKeyRequest);
            }
        });
        match self.iter.next() {
            Some((key, value)) => {
                self.pending = Some(value);
                let result = seed.deserialize(BorrowedStrDeserializer::<Error>::new(key));
                #[cfg(test)]
                observe(|trace| {
                    if self.owner == trace.tensor_map && result.is_ok() {
                        let index = trace.tensors.iter().position(|node| *node == address(value))
                            .expect("registered tensor value");
                        trace.push(ConstructionEvent::TensorKeyHanded(index));
                    }
                });
                result.map(Some)
            }
            None => Ok(None),
        }
    }

    fn next_value_seed<T: DeserializeSeed<'de>>(&mut self, seed: T) -> Result<T::Value, Error> {
        let value = self.pending.take().ok_or(Error::Schema)?;
        #[cfg(test)]
        let mut tracked = None;
        #[cfg(test)]
        observe(|trace| {
            if self.owner == trace.tensor_map {
                tracked = Some(trace.tensors.iter().position(|node| *node == address(value))
                    .expect("registered tensor value"));
            }
        });
        let result = seed.deserialize(Borrowed(value));
        #[cfg(test)]
        observe(|trace| {
            if let Some(index) = tracked {
                trace.push(if result.is_ok() {
                    ConstructionEvent::TensorValueAccepted(index)
                } else {
                    ConstructionEvent::TensorValueRefused(index)
                });
            }
        });
        result
    }

    fn size_hint(&self) -> Option<usize> {
        let (lower, upper) = self.iter.size_hint();
        (upper == Some(lower)).then_some(lower)
    }
}

fn sequence<'de, V: Visitor<'de>>(values: &'de [Value], visitor: V) -> Result<V::Value, Error> {
    let mut access = Sequence(values.iter());
    let result = visitor.visit_seq(&mut access)?;
    if access.0.len() != 0 {
        return Err(Error::Schema);
    }
    Ok(result)
}

fn fields<'de, V: Visitor<'de>>(
    values: &'de Map<String, Value>, visitor: V,
) -> Result<V::Value, Error> {
    let mut access = Fields {
        #[cfg(test)]
        owner: address(values),
        iter: values.into_iter(),
        pending: None,
    };
    let result = visitor.visit_map(&mut access)?;
    // Match pinned MapRef: remaining iterator, not pending value, is checked.
    if access.iter.next().is_some() {
        return Err(Error::Schema);
    }
    Ok(result)
}

struct UnitEnum<'de> {
    name: &'de str,
    payload: Option<&'de Value>,
}

// Logical slots per nested adapter dispatch. Includes the pending result,
// iterator state and closed error argument, rather than pricing heap diagnostics.
// This is not a native stack or allocator-overhead estimate.
pub(super) const fn control_bytes_per_level() -> usize {
    std::mem::size_of::<(
        Borrowed<'static>,
        Fields<'static>,
        Sequence<'static>,
        UnitEnum<'static>,
        Option<&'static Value>,
        Error,
        std::fmt::Arguments<'static>,
    )>()
}

impl<'de> EnumAccess<'de> for UnitEnum<'de> {
    type Error = Error;
    type Variant = Self;

    fn variant_seed<T: DeserializeSeed<'de>>(
        self, seed: T,
    ) -> Result<(T::Value, Self), Error> {
        // Pinned EnumRef uses str's IntoDeserializer, not JSON map-key coercion.
        let name = seed.deserialize(StrDeserializer::<Error>::new(self.name))?;
        Ok((name, self))
    }
}

impl<'de> VariantAccess<'de> for UnitEnum<'de> {
    type Error = Error;

    fn unit_variant(self) -> Result<(), Error> {
        match self.payload {
            None => Ok(()),
            Some(value) => <()>::deserialize(Borrowed(value)),
        }
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, _: T) -> Result<T::Value, Error> {
        Err(Error::Schema) // Unreachable from Manifest's unit-only enums.
    }

    fn tuple_variant<V: Visitor<'de>>(self, _: usize, _: V) -> Result<V::Value, Error> {
        Err(Error::Schema)
    }

    fn struct_variant<V: Visitor<'de>>(
        self, _: &'static [&'static str], _: V,
    ) -> Result<V::Value, Error> {
        Err(Error::Schema)
    }
}

macro_rules! number {
    ($($method:ident)*) => {$(
        fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            match self.0 {
                Value::Number(_) => self.deserialize_any(visitor),
                _ => Err(Error::Schema),
            }
        }
    )*};
}

impl<'de> Deserializer<'de> for Borrowed<'de> {
    type Error = Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::Null => visitor.visit_unit(),
            Value::Bool(value) => visitor.visit_bool(*value),
            Value::Number(value) => {
                // Positive integers <= i64::MAX are stored as positive/u64 too.
                // Test u64 first: as_i64 also succeeds for that overlapping range.
                if let Some(value) = value.as_u64() {
                    visitor.visit_u64(value)
                } else if let Some(value) = value.as_i64() {
                    visitor.visit_i64(value)
                } else {
                    visitor.visit_f64(value.as_f64().ok_or(Error::Schema)?)
                }
            }
            Value::String(value) => visitor.visit_borrowed_str(value),
            Value::Array(value) => sequence(value, visitor),
            Value::Object(value) => fields(value, visitor),
        }
    }

    number! {
        deserialize_i8 deserialize_i16 deserialize_i32 deserialize_i64 deserialize_i128
        deserialize_u8 deserialize_u16 deserialize_u32 deserialize_u64 deserialize_u128
        deserialize_f32 deserialize_f64
    }

    fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::Bool(value) => visitor.visit_bool(*value),
            _ => Err(Error::Schema),
        }
    }

    fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::String(value) => visitor.visit_borrowed_str(value),
            _ => Err(Error::Schema),
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::Null => visitor.visit_none(),
            _ => visitor.visit_some(self),
        }
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::Null => visitor.visit_unit(),
            _ => Err(Error::Schema),
        }
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        #[cfg(test)]
        observe(|trace| {
            if address(self.0) == trace.public_q18 {
                trace.push(ConstructionEvent::PublicQ18DeserializeSeq);
            }
        });
        match self.0 {
            Value::Array(value) => sequence(value, visitor),
            _ => Err(Error::Schema),
        }
    }

    fn deserialize_tuple<V: Visitor<'de>>(self, _: usize, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::Object(value) => fields(value, visitor),
            _ => Err(Error::Schema),
        }
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self, _: &'static str, _: &'static [&'static str], visitor: V,
    ) -> Result<V::Value, Error> {
        match self.0 {
            Value::Array(value) => sequence(value, visitor),
            Value::Object(value) => fields(value, visitor),
            _ => Err(Error::Schema),
        }
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self, _: &'static str, _: &'static [&'static str], visitor: V,
    ) -> Result<V::Value, Error> {
        match self.0 {
            Value::String(name) => visitor.visit_enum(UnitEnum { name, payload: None }),
            Value::Object(values) if values.len() == 1 => {
                let (name, payload) = values.iter().next().ok_or(Error::Schema)?;
                visitor.visit_enum(UnitEnum { name, payload: Some(payload) })
            }
            _ => Err(Error::Schema),
        }
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        visitor.visit_unit()
    }

    // These forwards are outside the actual Manifest derive's dispatch, except
    // string/identifier. Forwarding preserves their string-only type check.
    fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_str(visitor)
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_str(visitor)
    }

    fn deserialize_char<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_str(visitor)
    }

    fn deserialize_bytes<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::String(_) => self.deserialize_str(visitor),
            Value::Array(value) => sequence(value, visitor),
            _ => Err(Error::Schema),
        }
    }

    fn deserialize_byte_buf<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_bytes(visitor)
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self, _: &'static str, visitor: V,
    ) -> Result<V::Value, Error> {
        self.deserialize_unit(visitor)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self, _: &'static str, visitor: V,
    ) -> Result<V::Value, Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self, _: &'static str, len: usize, visitor: V,
    ) -> Result<V::Value, Error> {
        self.deserialize_tuple(len, visitor)
    }
}

#[cfg(test)]
fn fixture() -> Value {
    let digest = serde_json::to_value([7u8; 32]).unwrap();
    json!({
        "schema": "pllm.replicated-decoder.manifest.v1",
        "weights": "public",
        "execution": {
            "range_policy": "checked", "max_abs_activation": 128,
            "lookup": "trie", "selection": "tiled", "peer_transport": "streams"
        },
        "config": [123, 125], "rows": 2, "outputs": 1,
        "source": digest, "composition": digest, "session": digest,
        "tensors": {
            "γ.norm": {
                "shape": [1, 3], "lower": -8, "upper": 8,
                "public_q18": [1, -2, 3], "digest": digest,
                "row_l1": 6, "row_squared_norm": 14, "row_l1_squared_sum": 36
            },
            "weight": { "shape": [], "lower": 0, "upper": 0, "digest": digest }
        },
        "norms": { "weight": {
            "rows": 2, "columns": 3, "block_rows": 1,
            "blocks": [
                {"maximum_row_l1": 3, "maximum_column_l1": 1, "frobenius_squared": 3},
                [6, 2, 12]
            ]
        }},
        "program": digest
    })
}

#[cfg(test)]
fn parity(value: &Value, accepted: bool) {
    let oracle = Manifest::deserialize(value);
    let actual = decode(value);
    assert_eq!(oracle.is_ok(), accepted, "ordinary borrowed oracle: {value:?}");
    assert_eq!(actual.is_ok(), accepted, "fixed-error adapter: {value:?}");
    if let (Ok(oracle), Ok(actual)) = (oracle, actual) {
        assert_eq!(serde_json::to_vec(&actual).unwrap(), serde_json::to_vec(&oracle).unwrap());
    }
}

// Field order is used only to construct positional test inputs, never to decode.
#[cfg(test)]
fn positional(value: &Value, names: &[&str]) -> Value {
    Value::Array(names.iter().map(|name| value[*name].clone()).collect())
}

#[test]
fn borrowed_manifest_success_bytes_defaults_positions_and_enum_forms() {
    parity(&fixture(), true);
    for (pointer, variants) in [
        ("/weights", &["private", "public"][..]),
        ("/execution/range_policy", &["static", "checked"][..]),
        ("/execution/lookup", &["per_token", "tiled", "trie"][..]),
        ("/execution/selection", &["expanded", "tiled"][..]),
        ("/execution/peer_transport", &["http", "streams"][..]),
    ] {
        for variant in variants {
            for form in [json!(variant), json!({(*variant): null})] {
                let mut value = fixture();
                *value.pointer_mut(pointer).unwrap() = form;
                parity(&value, true);
            }
        }
    }
    let mut value = fixture();
    for name in ["weights", "execution", "norms"] {
        value.as_object_mut().unwrap().remove(name);
    }
    parity(&value, true);

    let mut value = fixture();
    value["tensors"]["γ.norm"]["public_q18"] = Value::Null;
    for name in ["row_l1", "row_squared_norm", "row_l1_squared_sum"] {
        value["tensors"]["γ.norm"][name] = Value::Null;
    }
    value["execution"].as_object_mut().unwrap().remove("selection");
    parity(&value, true);

    let mut value = fixture();
    value["weights"] = json!({"public": null});
    for (field, variant) in [
        ("range_policy", "static"), ("lookup", "per_token"),
        ("selection", "expanded"), ("peer_transport", "http"),
    ] {
        value["execution"][field] = json!({(variant): null});
    }
    parity(&value, true);
    value["execution"] = positional(&value["execution"], &[
        "range_policy", "max_abs_activation", "lookup", "selection", "peer_transport",
    ]);
    value["tensors"]["γ.norm"] = positional(&value["tensors"]["γ.norm"], &[
        "shape", "lower", "upper", "public_q18", "digest",
        "row_l1", "row_squared_norm", "row_l1_squared_sum",
    ]);
    value["norms"]["weight"] = positional(&value["norms"]["weight"], &[
        "rows", "columns", "block_rows", "blocks",
    ]);
    parity(&value, true);
    for pointer in ["/execution", "/tensors/γ.norm", "/norms/weight"] {
        let mut trailing = value.clone();
        trailing.pointer_mut(pointer).unwrap().as_array_mut().unwrap().push(Value::Null);
        parity(&trailing, false);
        let mut empty = value.clone();
        *empty.pointer_mut(pointer).unwrap() = json!([]);
        parity(&empty, false);
    }
    let root = positional(&value, &[
        "schema", "weights", "execution", "config", "rows", "outputs",
        "source", "composition", "session", "tensors", "norms", "program",
    ]);
    parity(&root, true);
    let mut trailing = root.clone();
    trailing.as_array_mut().unwrap().push(Value::Null);
    parity(&trailing, false);
    let mut short = root;
    short.as_array_mut().unwrap().pop();
    parity(&short, false);
}

#[test]
fn borrowed_manifest_refusal_parity_untrusted_text_and_recursive_shapes() {
    let long = "untrusted".repeat(8192);
    let mut value = fixture();
    value.as_object_mut().unwrap().insert(long.clone(), json!({"ignored": [null]}));
    parity(&value, false);
    for (pointer, wrong) in [
        ("/schema", json!(false)),
        ("/config", json!(long.clone())),
        ("/rows", json!(long.clone())),
        ("/weights", json!(long.clone())),
        ("/weights", json!({(long.clone()): null})),
        ("/weights", json!({})),
        ("/weights", json!({"public": null, "private": null})),
        ("/weights", json!({"public": 0})),
        ("/execution", Value::Null),
        ("/execution/lookup", json!(long.clone())),
        ("/execution/selection", json!({"tiled": []})),
        ("/norms", Value::Null),
        ("/tensors/γ.norm/public_q18", json!([1, long.clone()])),
        ("/tensors/γ.norm/shape", json!([-1])),
        ("/tensors/γ.norm", json!([])),
        ("/norms/weight/blocks/0", json!([1, 2])),
        ("/norms/weight/blocks/0", json!([1, 2, 3, 4])),
        ("/norms/weight/blocks/0/maximum_row_l1", json!(long)),
    ] {
        let mut value = fixture();
        *value.pointer_mut(pointer).unwrap() = wrong;
        parity(&value, false);
    }
    for len in [0, 31, 33] {
        let mut value = fixture();
        value["source"] = json!(vec![0; len]);
        parity(&value, false);
    }
    for pointer in ["/execution", "/tensors/γ.norm", "/norms/weight", "/norms/weight/blocks/0"] {
        let mut value = fixture();
        value.pointer_mut(pointer).unwrap().as_object_mut().unwrap()
            .insert("unknown".repeat(8192), Value::Null);
        parity(&value, false);
    }
}

#[test]
fn borrowed_manifest_number_storage_limits_no_u128_wire_recovery() {
    for (pointer, number, accepted) in [
        ("/config/0", json!(255), true),
        ("/config/0", json!(256), false),
        ("/config/0", json!(-1), false),
        ("/rows", json!(u64::MAX), usize::BITS == 64),
        ("/rows", json!(-1), false),
        ("/rows", json!(1.0), false),
        ("/execution/max_abs_activation", json!(u32::MAX), true),
        ("/execution/max_abs_activation", json!(u64::from(u32::MAX) + 1), false),
        ("/tensors/γ.norm/lower", json!(i64::MIN), true),
        ("/tensors/γ.norm/upper", json!(i64::MAX), true),
        ("/tensors/γ.norm/upper", json!(u64::MAX), false),
        ("/tensors/γ.norm/row_l1", json!(u64::MAX), true),
        ("/tensors/γ.norm/row_squared_norm", json!(u64::MAX), true),
        ("/norms/weight/blocks/0/maximum_row_l1", json!(u64::MAX), true),
        ("/tensors/γ.norm/row_squared_norm", json!(-1), false),
        ("/tensors/γ.norm/row_squared_norm", json!(1.0), false),
    ] {
        let mut value = fixture();
        *value.pointer_mut(pointer).unwrap() = number;
        parity(&value, accepted);
    }
    for token in [
        "18446744073709551616", "340282366920938463463374607431768211455",
        "340282366920938463463374607431768211456",
    ] {
        // Parsing is fixture setup/oracle only, never part of adapter.
        let number: Value = serde_json::from_str(token).unwrap();
        assert!(number.as_u64().is_none());
        assert!(number.as_i64().is_none());
        assert!(number.as_f64().is_some());
        for pointer in [
            "/tensors/γ.norm/row_squared_norm", "/tensors/γ.norm/row_l1_squared_sum",
            "/norms/weight/blocks/0/maximum_row_l1",
        ] {
            let mut value = fixture();
            *value.pointer_mut(pointer).unwrap() = number.clone();
            parity(&value, false);
        }
    }
}

#[cfg(test)]
struct PanicDisplay;

#[cfg(test)]
impl std::fmt::Display for PanicDisplay {
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        panic!("untrusted Display must not run");
    }
}

#[cfg(test)]
struct CustomProbe;

#[cfg(test)]
impl<'de> Visitor<'de> for CustomProbe {
    type Value = ();
    fn expecting(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        panic!("expectation formatting must not run");
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<(), E> {
        Err(E::custom(PanicDisplay))
    }
}

#[cfg(test)]
impl<'de> DeserializeSeed<'de> for CustomProbe {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_str(self)
    }
}

#[test]
fn fixed_error_custom_never_formats_first_or_recursive_visitors() {
    fn copy<T: Copy>() {}
    copy::<Error>();
    let text = json!("untrusted".repeat(8192));
    assert_eq!(CustomProbe.deserialize(Borrowed(&text)), Err(Error::Schema));
    // Default Visitor::visit_unit -> invalid_type -> fixed custom, without
    // formatting either unexpected value or hostile expectation.
    assert_eq!(Borrowed(&Value::Null).deserialize_any(CustomProbe), Err(Error::Schema));

    let values = [text.clone()];
    let mut seq = Sequence(values.iter());
    assert_eq!(seq.next_element_seed(CustomProbe), Err(Error::Schema));
    let object = json!({"untrusted": text});
    let object = object.as_object().unwrap();
    let mut map = Fields { owner: address(object), iter: object.into_iter(), pending: None };
    assert_eq!(map.next_key_seed(CustomProbe), Err(Error::Schema));
    // Key was pulled before failure; recursive value uses same fixed error.
    assert_eq!(map.next_value_seed(CustomProbe), Err(Error::Schema));
    let enum_access = UnitEnum { name: "untrusted", payload: None };
    assert!(matches!(enum_access.variant_seed(CustomProbe), Err(Error::Schema)));
}

#[cfg(test)]
struct StopEarly;

#[cfg(test)]
impl<'de> Visitor<'de> for StopEarly {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("collection")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, access: A) -> Result<(), A::Error> {
        assert!(access.size_hint().is_some());
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, access: A) -> Result<(), A::Error> {
        assert!(access.size_hint().is_some());
        Ok(())
    }
}

#[test]
fn collection_access_exact_hints_native_key_order_and_trailing_checks() {
    for (value, accepted) in [
        (json!([]), true), (json!({}), true),
        (json!([1]), false), (json!({"first": 1}), false),
    ] {
        assert_eq!((&value).deserialize_any(StopEarly).is_ok(), accepted);
        assert_eq!(Borrowed(&value).deserialize_any(StopEarly).is_ok(), accepted);
    }

    let value = json!({"z": 3, "a": 1, "middle": 2});
    let object = value.as_object().unwrap();
    let mut access = Fields { owner: address(object), iter: object.into_iter(), pending: None };
    assert_eq!(access.size_hint(), Some(3));
    assert_eq!(access.next_value::<u8>(), Err(Error::Schema));
    for (index, (key, value)) in object.iter().enumerate() {
        assert_eq!(access.next_key::<String>().unwrap().as_deref(), Some(key.as_str()));
        assert_eq!(access.size_hint(), Some(2 - index));
        assert_eq!(access.next_value::<u8>().unwrap(), value.as_u64().unwrap() as u8);
        assert_eq!(access.next_value::<u8>(), Err(Error::Schema));
    }
    assert_eq!(access.next_key::<String>().unwrap(), None);

    let values = [json!(1), json!(2)];
    let mut access = Sequence(values.iter());
    assert_eq!(access.size_hint(), Some(2));
    assert_eq!(access.next_element::<u8>().unwrap(), Some(1));
    assert_eq!(access.size_hint(), Some(1));
    assert_eq!(access.next_element::<u8>().unwrap(), Some(2));
    assert_eq!(access.size_hint(), Some(0));
    assert_eq!(access.next_element::<u8>().unwrap(), None);
}

#[test]
fn manifest_typed_construction_stops_inside_second_tensor_public_q18() {
    use ConstructionEvent::*;

    // Audit: pinned serde_core 1.0.229 de/impls.rs:1135-1175 requests
    // Vec<T>'s initial size_hint, then calls with_capacity, then next_element.
    // Its BTreeMap visitor at :1501-1563 inserts only after next_entry succeeds;
    // de/mod.rs:1873-1888 returns an entry only after next_value succeeds.
    //
    // We directly observe access/dispatch boundaries, NOT Vec allocation or
    // BTreeMap insertion. Accepted a followed by the next key request implies
    // a's insertion completed in that pinned visitor. Refused b cannot reach
    // insertion; the exact trace also excludes any request/hand-off for z.
    // Earlier typed fields may already own backing, including b's earlier
    // fields in positional form. This is not an allocation-free refusal claim.
    for positional_root in [false, true] {
        for positional_tensors in [false, true] {
            let mut value = fixture();
            let tensor = value["tensors"]["γ.norm"].clone();
            value["tensors"] = json!({
                "a": tensor.clone(), "b": tensor.clone(), "z": tensor,
            });
            value["tensors"]["b"]["public_q18"] = json!(["not an i64", 2, 3]);
            if positional_tensors {
                for name in ["a", "b", "z"] {
                    value["tensors"][name] = positional(&value["tensors"][name], &[
                        "shape", "lower", "upper", "public_q18", "digest",
                        "row_l1", "row_squared_norm", "row_l1_squared_sum",
                    ]);
                }
            }
            if positional_root {
                value = positional(&value, &[
                    "schema", "weights", "execution", "config", "rows", "outputs",
                    "source", "composition", "session", "tensors", "norms", "program",
                ]);
            }

            // Register only known fixture nodes before decoding. No recursive
            // prewalk, prevalidation, oracle decode or post-refusal comparison
            // of input/typed output. z is valid by construction, never decoded.
            let tensors = if positional_root { &value[9] } else { &value["tensors"] };
            let tensors = tensors.as_object().unwrap();
            assert!(tensors.keys().map(String::as_str).eq(["a", "b", "z"]));
            let public_q18 = if positional_tensors {
                &tensors["b"][3]
            } else {
                &tensors["b"]["public_q18"]
            };
            let trace = ConstructionTrace {
                tensor_map: address(tensors),
                tensors: [
                    address(&tensors["a"]), address(&tensors["b"]), address(&tensors["z"]),
                ],
                public_q18: address(public_q18),
                first: address(&public_q18[0]),
                events: [None; 16],
                len: 0,
            };
            CONSTRUCTION_TRACE.with(|slot| {
                let mut slot = slot.borrow_mut();
                assert!(slot.is_none(), "nested construction observation");
                *slot = Some(trace);
            });
            let _guard = ConstructionTraceGuard;
            // Use the real Manifest derive with the existing fixed-error adapter.
            let result = Manifest::deserialize(Borrowed(&value));
            let trace = CONSTRUCTION_TRACE.with(|slot| slot.borrow_mut().take().unwrap());
            assert!(matches!(result, Err(Error::Schema)));
            let expected = [
                TensorKeyRequest,
                TensorKeyHanded(0),
                TensorValueAccepted(0),
                TensorKeyRequest,
                TensorKeyHanded(1),
                PublicQ18DeserializeSeq,
                PublicQ18SizeHint(3),
                PublicQ18FirstRequest,
                PublicQ18FirstRefused,
                TensorValueRefused(1),
            ];
            assert_eq!(trace.len, expected.len());
            for (actual, expected) in trace.events[..trace.len].iter().zip(expected) {
                assert_eq!(*actual, Some(expected));
            }
            assert!(trace.events[trace.len..].iter().all(Option::is_none));
        }
    }
}
