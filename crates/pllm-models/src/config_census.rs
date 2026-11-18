// Private descriptive census of the typed config's SERIALIZED form.
// Supported SUCCESS avoids owned typed config, serialized DOM, key lists and
// output buffers. The U32/U64/Bool/F64 recognizers return fixed errors without
// allocation; the whole census (including formatting) has no all-outcome
// ERROR/UNWIND allocation qualification.
// Not all-outcome allocation-free, pre-admission or funding authority. Failure
// funding remains a blocker to future active entry; C_entry/control/A/R/D guards
// remain unclosed. Unsupported None is not admission permission.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CensusError {
    InvalidField,
    Overflow,
}

/// Flat scalar facts only. String totals INCLUDE list elements; scalar-string
/// counters EXCLUDE them, and list counters are a separate subset. Encoded key
/// and string totals INCLUDE quotes and escapes. `values` includes the root,
/// arrays and their elements, but not keys. Numeric rendering length includes
/// Number Display used to normalize Decimal into a JSON STRING (without quotes).
/// Canonical key sorting changes order, not encoded length. No capacity, owner,
/// A/R/D, C_entry, admission, guard, or unqualified H64 claim follows from this.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct TypedSerializedCensus {
    pub(crate) root_fields: usize,
    pub(crate) key_utf8_bytes: usize,
    pub(crate) scalar_string_values: usize,
    pub(crate) scalar_string_payload_bytes: usize,
    pub(crate) present_string_lists: usize,
    pub(crate) list_elements: usize,
    pub(crate) list_string_payload_bytes: usize,
    pub(crate) objects: usize,
    pub(crate) arrays: usize,
    pub(crate) values: usize,
    pub(crate) null_values: usize,
    pub(crate) bool_values: usize,
    pub(crate) number_values: usize,
    pub(crate) string_values: usize,
    pub(crate) encoded_len: usize,
    pub(crate) escaped_key_encoded_bytes: usize,
    pub(crate) escaped_string_encoded_bytes: usize,
    pub(crate) max_token_bytes: usize,
    pub(crate) max_numeric_rendered_bytes: usize,
}

pub(crate) type CensusCallback = fn(&serde_json::Value)
    -> Result<Option<TypedSerializedCensus>, CensusError>;

pub(crate) fn checked_add(a: usize, b: usize) -> Result<usize, CensusError> {
    a.checked_add(b).ok_or(CensusError::Overflow)
}

#[derive(Default)]
struct CountingWriter(usize);

impl std::io::Write for CountingWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.checked_add(bytes.len())
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::Other))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}

fn serialized_len<T: serde::Serialize + ?Sized>(value: &T) -> Result<usize, CensusError> {
    let mut writer = CountingWriter::default();
    let mut serializer = serde_json::Serializer::new(&mut writer);
    serde::Serialize::serialize(value, &mut serializer).map_err(|_| CensusError::Overflow)?;
    Ok(writer.0)
}

// Number's scalar Display writes only numeric ASCII, needing no JSON escaping.
// Still use the actual JSON Formatter for string boundaries/fragments. No
// collect_str, to_string, owned scratch string, or parallel JSON encoder.
struct NumericStringWriter {
    writer: CountingWriter,
    formatter: serde_json::ser::CompactFormatter,
    payload: usize,
}

impl std::fmt::Write for NumericStringWriter {
    fn write_str(&mut self, fragment: &str) -> std::fmt::Result {
        if !fragment.bytes().all(|byte| matches!(byte,
            b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')) {
            return Err(std::fmt::Error);
        }
        self.payload = self.payload.checked_add(fragment.len()).ok_or(std::fmt::Error)?;
        serde_json::ser::Formatter::write_string_fragment(
            &mut self.formatter, &mut self.writer, fragment,
        ).map_err(|_| std::fmt::Error)
    }
}

pub(crate) fn decimal_number_lengths(number: &serde_json::Number) -> Result<(usize, usize), CensusError> {
    let mut output = NumericStringWriter {
        writer: CountingWriter::default(),
        formatter: serde_json::ser::CompactFormatter,
        payload: 0,
    };
    serde_json::ser::Formatter::begin_string(&mut output.formatter, &mut output.writer)
        .map_err(|_| CensusError::Overflow)?;
    std::fmt::write(&mut output, format_args!("{number}")).map_err(|_| CensusError::Overflow)?;
    serde_json::ser::Formatter::end_string(&mut output.formatter, &mut output.writer)
        .map_err(|_| CensusError::Overflow)?;
    Ok((output.payload, output.writer.0))
}

pub(crate) fn required<'a>(document: &'a serde_json::Value, key: &str)
    -> Result<&'a serde_json::Value, CensusError> {
    document.get(key).ok_or(CensusError::InvalidField)
}

// Audited against serde_json 1.0.151 (default/std, no arbitrary_precision) and
// serde 1.0.229's borrowed Value deserializer and primitive visitors. Integer
// storage is required for dimensions: no Integral floating-point normalization.
// F64 uses the same integer casts and preserves stored floating-point bits.
// These recognizers borrow, never format errors, and allocate on neither outcome.
pub(crate) fn scalar_u32(value: &serde_json::Value) -> Result<u32, CensusError> {
    value.as_u64().and_then(|value| u32::try_from(value).ok())
        .ok_or(CensusError::InvalidField)
}

pub(crate) fn scalar_u64(value: &serde_json::Value) -> Result<u64, CensusError> {
    value.as_u64().ok_or(CensusError::InvalidField)
}

pub(crate) fn scalar_bool(value: &serde_json::Value) -> Result<bool, CensusError> {
    value.as_bool().ok_or(CensusError::InvalidField)
}

pub(crate) fn scalar_f64(value: &serde_json::Value) -> Result<f64, CensusError> {
    value.as_f64().ok_or(CensusError::InvalidField)
}

pub(crate) struct Accumulator {
    pub(crate) stats: TypedSerializedCensus,
    supported: bool,
}

impl Accumulator {
    pub(crate) fn new(document: &serde_json::Value) -> Result<Self, CensusError> {
        if !document.is_object() { return Err(CensusError::InvalidField); }
        Ok(Self {
            stats: TypedSerializedCensus { objects: 1, values: 1, encoded_len: 2, ..Default::default() },
            supported: true,
        })
    }

    pub(crate) fn finish(self) -> Result<Option<TypedSerializedCensus>, CensusError> {
        Ok(if self.supported { Some(self.stats) } else { None })
    }

    fn field(&mut self, key: &str, value_len: usize) -> Result<(), CensusError> {
        let encoded = serialized_len(key)?;
        let comma = usize::from(self.stats.root_fields != 0);
        self.stats.root_fields = checked_add(self.stats.root_fields, 1)?;
        self.stats.key_utf8_bytes = checked_add(self.stats.key_utf8_bytes, key.len())?;
        self.stats.escaped_key_encoded_bytes = checked_add(self.stats.escaped_key_encoded_bytes, encoded)?;
        self.stats.encoded_len = checked_add(self.stats.encoded_len,
            checked_add(checked_add(comma, encoded)?, checked_add(1, value_len)?)?)?;
        self.stats.max_token_bytes = self.stats.max_token_bytes.max(encoded);
        self.stats.values = checked_add(self.stats.values, 1)?;
        Ok(())
    }

    fn string(&mut self, payload: usize, encoded: usize, list: bool) -> Result<(), CensusError> {
        self.stats.string_values = checked_add(self.stats.string_values, 1)?;
        self.stats.escaped_string_encoded_bytes = checked_add(self.stats.escaped_string_encoded_bytes, encoded)?;
        self.stats.max_token_bytes = self.stats.max_token_bytes.max(encoded);
        if list {
            self.stats.list_elements = checked_add(self.stats.list_elements, 1)?;
            self.stats.list_string_payload_bytes = checked_add(self.stats.list_string_payload_bytes, payload)?;
        } else {
            self.stats.scalar_string_values = checked_add(self.stats.scalar_string_values, 1)?;
            self.stats.scalar_string_payload_bytes = checked_add(self.stats.scalar_string_payload_bytes, payload)?;
        }
        Ok(())
    }

    pub(crate) fn text(&mut self, key: &str, value: &str) -> Result<(), CensusError> {
        let encoded = serialized_len(value)?;
        self.field(key, encoded)?;
        self.string(value.len(), encoded, false)
    }

    pub(crate) fn decimal(&mut self, key: &str, value: &serde_json::Value) -> Result<(), CensusError> {
        match value {
            serde_json::Value::String(value) => self.text(key, value),
            serde_json::Value::Number(number) => {
                let (payload, encoded) = decimal_number_lengths(number)?;
                self.field(key, encoded)?;
                self.stats.max_numeric_rendered_bytes = self.stats.max_numeric_rendered_bytes.max(payload);
                self.string(payload, encoded, false)
            }
            _ => Err(CensusError::InvalidField),
        }
    }

    fn number<T: serde::Serialize>(&mut self, key: &str, value: T) -> Result<(), CensusError> {
        let encoded = serialized_len(&value)?;
        self.field(key, encoded)?;
        self.stats.number_values = checked_add(self.stats.number_values, 1)?;
        self.stats.max_numeric_rendered_bytes = self.stats.max_numeric_rendered_bytes.max(encoded);
        self.stats.max_token_bytes = self.stats.max_token_bytes.max(encoded);
        Ok(())
    }

    pub(crate) fn u64(&mut self, key: &str, value: u64) -> Result<(), CensusError> { self.number(key, value) }
    pub(crate) fn u32(&mut self, key: &str, value: u32) -> Result<(), CensusError> { self.number(key, value) }
    pub(crate) fn f64(&mut self, key: &str, value: f64) -> Result<(), CensusError> { self.number(key, value) }

    pub(crate) fn boolean(&mut self, key: &str, value: bool) -> Result<(), CensusError> {
        let encoded = serialized_len(&value)?;
        self.field(key, encoded)?;
        self.stats.bool_values = checked_add(self.stats.bool_values, 1)?;
        self.stats.max_token_bytes = self.stats.max_token_bytes.max(encoded);
        Ok(())
    }

    pub(crate) fn null(&mut self, key: &str) -> Result<(), CensusError> {
        let encoded = serialized_len(&())?;
        self.field(key, encoded)?;
        self.stats.null_values = checked_add(self.stats.null_values, 1)?;
        self.stats.max_token_bytes = self.stats.max_token_bytes.max(encoded);
        Ok(())
    }

    pub(crate) fn json(&mut self, _key: &str, _value: &serde_json::Value) -> Result<(), CensusError> {
        // Non-null opaque JSON is deliberately unsupported, not malformed and
        // not a change to the ordinary typed reader's acceptance or factory.
        self.supported = false;
        Ok(())
    }

    pub(crate) fn string_list(&mut self, key: &str, value: &serde_json::Value) -> Result<(), CensusError> {
        let elements = value.as_array().ok_or(CensusError::InvalidField)?;
        let mut encoded = checked_add(2, elements.len().checked_sub(1).unwrap_or(0))?;
        for value in elements {
            let text = value.as_str().ok_or(CensusError::InvalidField)?;
            let length = serialized_len(text)?;
            encoded = checked_add(encoded, length)?;
            self.string(text.len(), length, true)?;
            self.stats.values = checked_add(self.stats.values, 1)?;
        }
        self.field(key, encoded)?;
        self.stats.present_string_lists = checked_add(self.stats.present_string_lists, 1)?;
        self.stats.arrays = checked_add(self.stats.arrays, 1)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{scalar_bool, scalar_f64, scalar_u32, scalar_u64, CensusError};
    use serde_json::{json, Number, Value};

    // Previous scalar implementation, retained only as the differential oracle.
    fn previous_scalar<'a, T: serde::Deserialize<'a>>(value: &'a Value)
        -> Result<T, CensusError> {
        serde::Deserialize::deserialize(value).map_err(|_| CensusError::InvalidField)
    }

    fn scalar_cases() -> Vec<Value> {
        let mut cases = vec![
            Value::Null, json!(false), json!(true), json!(""), json!("0"),
            json!("1.0"), json!("true"), json!("\"\\\n🦀"),
            json!([]), json!([0]), json!([true]), json!([[[0]]]),
            json!({}), json!({"n": 0}), json!({"n": {"a": [1.0, null]}}),
            json!([{"n": [false, {"n": 1}]}]),
        ];
        for value in [
            0, 1, u64::from(u32::MAX) - 1, u64::from(u32::MAX),
            u64::from(u32::MAX) + 1, (1_u64 << 53) - 1, 1_u64 << 53,
            (1_u64 << 53) + 1, i64::MAX as u64, (i64::MAX as u64) + 1,
            u64::MAX - 1, u64::MAX,
        ] {
            cases.push(Value::Number(Number::from(value)));
        }
        for value in [i64::MIN, i64::MIN + 1, -(1_i64 << 53) - 1, -1, 0, 1, i64::MAX] {
            cases.push(Value::Number(Number::from(value)));
        }
        for value in [
            -0.0, 0.0, -1.0, 1.0, -1.5, 1.5, u32::MAX as f64,
            (u64::from(u32::MAX) + 1) as f64, i64::MIN as f64,
            i64::MAX as f64, u64::MAX as f64,
            f64::from_bits((u64::MAX as f64).to_bits() - 1),
            f64::from_bits(1), -f64::from_bits(1), f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE, f64::MIN, f64::MAX,
        ] {
            cases.push(Value::Number(Number::from_f64(value).unwrap()));
        }
        // Exercise parser-created representations too: overflowed integers are
        // floats, and lexical -0 differs from Number::from(0_i64).
        for raw in [
            "0", "-0", "0.0", "-0.0", "1", "1.0", "1e0", "-1", "-1.0",
            "4294967295", "4294967296", "4294967295.0",
            "9007199254740991", "9007199254740992", "9007199254740993",
            "-9007199254740993", "9223372036854775807", "9223372036854775808",
            "-9223372036854775808", "-9223372036854775809",
            "18446744073709551615", "18446744073709551616",
            "18446744073709549568.0", "18446744073709551615.0",
            "1e-300", "-1e-300", "1e300", "-1e300",
        ] {
            cases.push(serde_json::from_str(raw).unwrap());
        }
        cases
    }

    #[test]
    fn scalar_u32_matches_previous_borrowed_serde() {
        for value in scalar_cases() {
            assert_eq!(scalar_u32(&value), previous_scalar::<u32>(&value), "{value:?}");
        }
    }

    #[test]
    fn scalar_u64_matches_previous_borrowed_serde() {
        for value in scalar_cases() {
            assert_eq!(scalar_u64(&value), previous_scalar::<u64>(&value), "{value:?}");
        }
    }

    #[test]
    fn scalar_bool_matches_previous_borrowed_serde() {
        for value in scalar_cases() {
            assert_eq!(scalar_bool(&value), previous_scalar::<bool>(&value), "{value:?}");
        }
    }

    #[test]
    fn scalar_f64_matches_previous_borrowed_serde_by_bits() {
        for value in scalar_cases() {
            assert_eq!(scalar_f64(&value).map(f64::to_bits),
                previous_scalar::<f64>(&value).map(f64::to_bits), "{value:?}");
        }
    }

    #[test]
    fn scalar_literal_discriminators_and_limits() {
        for raw in ["0", "1", "4294967295", "18446744073709551615"] {
            let value: Value = serde_json::from_str(raw).unwrap();
            assert!(value.is_u64(), "{raw}");
            assert_eq!(scalar_u64(&value), Ok(raw.parse::<u64>().unwrap()));
        }
        assert_eq!(scalar_u32(&json!(u32::MAX)), Ok(u32::MAX));
        assert_eq!(scalar_u32(&json!(u64::from(u32::MAX) + 1)), Err(CensusError::InvalidField));
        assert_eq!(scalar_u64(&json!(u64::MAX)), Ok(u64::MAX));
        for raw in ["-0", "0.0", "-0.0", "1.0", "1e0", "18446744073709551616"] {
            let value: Value = serde_json::from_str(raw).unwrap();
            assert!(value.is_f64(), "{raw}");
            assert_eq!(scalar_u32(&value), Err(CensusError::InvalidField), "{raw}");
            assert_eq!(scalar_u64(&value), Err(CensusError::InvalidField), "{raw}");
        }
        for raw in ["-0", "-0.0"] {
            let value: Value = serde_json::from_str(raw).unwrap();
            assert_eq!(scalar_f64(&value).unwrap().to_bits(), (-0.0_f64).to_bits());
        }
        assert_eq!(scalar_f64(&json!(0)).unwrap().to_bits(), 0.0_f64.to_bits());
        assert_eq!(scalar_f64(&json!(0.0)).unwrap().to_bits(), 0.0_f64.to_bits());
        for value in [json!(i64::MIN), json!(-1)] {
            assert!(value.is_i64());
            assert!(!value.is_u64());
            assert_eq!(scalar_u32(&value), Err(CensusError::InvalidField));
            assert_eq!(scalar_u64(&value), Err(CensusError::InvalidField));
            assert_eq!(scalar_f64(&value).unwrap().to_bits(),
                (value.as_i64().unwrap() as f64).to_bits());
        }
        for value in [(1_u64 << 53) + 1, u64::MAX] {
            assert_eq!(scalar_f64(&json!(value)).unwrap().to_bits(), (value as f64).to_bits());
        }
        assert_eq!(scalar_bool(&json!(true)), Ok(true));
        assert_eq!(scalar_bool(&json!(false)), Ok(false));
        for value in [Value::Null, json!(0), json!(1), json!("true"), json!([]), json!({})] {
            assert_eq!(scalar_bool(&value), Err(CensusError::InvalidField));
        }
        for value in [Value::Null, json!("1"), json!([]), json!([[[1]]]),
            json!({}), json!({"a": [{"b": 1}]})] {
            assert_eq!(scalar_u32(&value), Err(CensusError::InvalidField));
            assert_eq!(scalar_u64(&value), Err(CensusError::InvalidField));
            assert_eq!(scalar_bool(&value), Err(CensusError::InvalidField));
            assert_eq!(scalar_f64(&value), Err(CensusError::InvalidField));
        }
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(Number::from_f64(value).is_none());
        }
        assert!(serde_json::from_str::<Value>("1e400").is_err());
    }
}
