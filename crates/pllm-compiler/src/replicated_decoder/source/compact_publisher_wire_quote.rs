//! Disconnected compact-JSON emitted-byte ceiling for the actual private Wire.
//! Test-only, unfunded arithmetic/observation; not an allocation, capacity,
//! formatting-work, admission, or retirement contract. Compact serde_json only.
use super::*;

type Q = Result<usize, Error>;
const U8: usize = 3;
const U32: usize = 10;
const U64: usize = 20;
const U128: usize = 39;
const I64: usize = 20; // Includes i64::MIN's minus sign.
const USIZE: usize = usize::MAX.ilog10() as usize + 1;

fn plus(a: usize, b: usize) -> Q { source_registry::add_bytes(a, b) }
fn times(a: usize, b: usize) -> Q { a.checked_mul(b).ok_or(Error::Bounds) }

// UTF-8 bytes, not Unicode scalar count. Every byte costs at most six JSON
// bytes (\u00XX); quotes/backslashes cost two, unescaped UTF-8 costs one.
fn string(bytes: usize) -> Q { plus(times(6, bytes)?, 2) }

// Brackets/braces and n-1 commas. Empty sequences/maps still cost two bytes.
fn container(count: usize, payload: usize) -> Q {
    plus(plus(2, count.checked_sub(1).unwrap_or(0))?, payload)
}
fn sequence(count: usize, element: usize) -> Q {
    container(count, times(count, element)?)
}
// All schema names below are fixed ASCII without escapes: quotes + colon.
fn field(name: &str, value: usize) -> Q { plus(plus(name.len(), 3)?, value) }

#[derive(Clone, Copy, Default)]
struct TensorDimensions {
    rank: usize,
    public_q18: Option<usize>,
    row_l1: bool,
    row_squared_norm: bool,
    row_l1_squared_sum: bool,
}

fn tensor(d: TensorDimensions) -> Q {
    let mut bytes = field("shape", sequence(d.rank, USIZE)?)?;
    bytes = plus(bytes, field("lower", I64)?)?;
    bytes = plus(bytes, field("upper", I64)?)?;
    bytes = plus(bytes, field("public_q18", match d.public_q18 {
        None => 4, // Not skipped: literal null.
        Some(n) => sequence(n, I64)?,
    })?)?;
    bytes = plus(bytes, field("digest", sequence(32, U8)?)?)?;
    let mut fields = 5;
    for (present, name, width) in [
        (d.row_l1, "row_l1", U64),
        (d.row_squared_norm, "row_squared_norm", U128),
        (d.row_l1_squared_sum, "row_l1_squared_sum", U128),
    ] {
        if present {
            fields += 1;
            bytes = plus(bytes, field(name, width)?)?;
        }
    }
    container(fields, bytes)
}

fn norm(blocks: usize) -> Q {
    let block = container(3, plus(plus(field("maximum_row_l1", U128)?,
        field("maximum_column_l1", U128)?)?, field("frobenius_squared", U128)?)?)?;
    container(4, plus(plus(plus(field("rows", USIZE)?, field("columns", USIZE)?)?,
        field("block_rows", USIZE)?)?, field("blocks", sequence(blocks, block)?)?)?)
}

fn execution() -> Q {
    // Longest actual enum spelling in each policy; fixed names are not charged
    // as arbitrary strings. No enum/content observation is needed for this bound.
    container(5, plus(plus(plus(plus(
        field("range_policy", "\"checked\"".len())?,
        field("max_abs_activation", U32)?)?,
        field("lookup", "\"per_token\"".len())?)?,
        field("selection", "\"expanded\"".len())?)?,
        field("peer_transport", "\"streams\"".len())?)?)
}

#[derive(Clone, Copy, Default)]
struct WireDimensions {
    schema_bytes: usize,
    config_len: usize,
    tensors: usize,
    tensor_entries: usize, // Sum of quoted key:record bytes, excluding commas.
    norms: usize,
    norm_entries: usize,
}

fn wire(d: WireDimensions) -> Q {
    let mut bytes = field("schema", string(d.schema_bytes)?)?;
    // Unlike derived Manifest serialization, these two fields are ALWAYS here.
    bytes = plus(bytes, field("weights", "\"private\"".len())?)?;
    bytes = plus(bytes, field("execution", execution()?)?)?;
    bytes = plus(bytes, field("config", sequence(d.config_len, U8)?)?)?;
    bytes = plus(bytes, field("rows", USIZE)?)?;
    bytes = plus(bytes, field("outputs", USIZE)?)?;
    for name in ["source", "composition", "session"] {
        bytes = plus(bytes, field(name, sequence(32, U8)?)?)?;
    }
    bytes = plus(bytes, field("tensors", container(d.tensors, d.tensor_entries)?)?)?;
    if d.norms != 0 {
        bytes = plus(bytes, field("norms", container(d.norms, d.norm_entries)?)?)?;
    }
    // Wire's FINAL program digest, never manifest.program's contents.
    bytes = plus(bytes, field("program", sequence(32, U8)?)?)?;
    container(11 + usize::from(d.norms != 0), bytes)
}

fn entry(key_bytes: usize, record: usize) -> Q {
    plus(plus(string(key_bytes)?, 1)?, record)
}

// Explicitly unfunded test-only inventory walk. Borrow headers/option tags;
// never clone owners, inspect coefficient/digest bytes, traverse shape values,
// or read block statistics. Pure quote functions above accept scalars only.
fn unfunded_borrowed_inventory(w: &Wire<'_>) -> Result<WireDimensions, Error> {
    let m = w.manifest;
    let mut d = WireDimensions { schema_bytes: m.schema.len(), config_len: m.config.len(),
        tensors: m.tensors.len(), norms: m.norms.len(), ..WireDimensions::default() };
    for (key, t) in &m.tensors {
        let record = tensor(TensorDimensions { rank: t.shape.len(),
            public_q18: t.public_q18.as_ref().map(Vec::len), row_l1: t.row_l1.is_some(),
            row_squared_norm: t.row_squared_norm.is_some(),
            row_l1_squared_sum: t.row_l1_squared_sum.is_some() })?;
        d.tensor_entries = plus(d.tensor_entries, entry(key.len(), record)?)?;
    }
    for (key, n) in &m.norms {
        d.norm_entries = plus(d.norm_entries, entry(key.len(), norm(n.serialized_block_count())?)?)?;
    }
    Ok(d)
}

fn fixture() -> Manifest {
    Manifest { schema: String::new(), weights: WeightMode::Private,
        execution: ExecutionPolicy::default(), config: vec![], rows: usize::MAX,
        outputs: usize::MAX, source: [255; 32], composition: [255; 32],
        session: [255; 32], tensors: BTreeMap::new(), norms: BTreeMap::new(), program: [0; 32] }
}

fn emitted(w: &Wire<'_>) -> Vec<u8> {
    let bytes = serde_json::to_vec(w).unwrap(); // Actual Wire, not Manifest/Value.
    assert!(bytes.len() <= wire(unfunded_borrowed_inventory(w).unwrap()).unwrap());
    bytes
}

#[test]
fn wire_quote_empty_maps_actual_schema_and_final_digest() {
    let m = fixture();
    let bytes = emitted(&Wire { manifest: &m, program: [255; 32] });
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.starts_with("{\"schema\":\"\",\"weights\":\"private\",\"execution\":{"));
    assert!(text.contains("\"config\":[],"));
    assert!(text.contains("\"tensors\":{},\"program\":[255,255,"));
    assert!(!text.contains("\"norms\""));
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v.as_object().unwrap().len(), 11);
    for name in ["schema", "weights", "execution", "config", "rows", "outputs",
        "source", "composition", "session", "tensors", "program"] {
        assert!(v.get(name).is_some());
    }
    assert_eq!(v["program"], serde_json::json!(([255u8; 32])));
    assert_ne!(v["program"], serde_json::json!(m.program));
}

#[test]
fn wire_quote_maxima_escaped_unicode_nullable_and_omitted_fields() {
    let mut m = fixture();
    m.schema = "\u{0}\n\"\\γ重み".into();
    m.config = vec![0, 255, 128]; // Numeric sequence, never a JSON string.
    m.weights = WeightMode::Public;
    m.execution = serde_json::from_str(r#"{"range_policy":"checked","max_abs_activation":4294967295,"lookup":"per_token","selection":"expanded","peer_transport":"streams"}"#).unwrap();
    assert_eq!(serde_json::to_vec(&m.execution).unwrap(),
        br#"{"range_policy":"checked","max_abs_activation":4294967295,"lookup":"per_token","selection":"expanded","peer_transport":"streams"}"#);
    assert_eq!(serde_json::to_vec(&m.execution).unwrap().len(), execution().unwrap());
    for (i, public) in [None, Some(vec![]), Some(vec![i64::MIN, i64::MAX])].into_iter().enumerate() {
        m.tensors.insert(format!("\u{0}\n\"\\γ重み{i}"), SourceTensor {
            shape: vec![usize::MAX, 0], lower: i64::MIN, upper: i64::MAX,
            public_q18: public, digest: [255; 32], row_l1: None,
            row_squared_norm: None, row_l1_squared_sum: None });
    }
    let mut scan = source_norms::BlockScan::new(2, 1, 1).unwrap();
    scan.append(0, &[1, -2]).unwrap();
    m.norms.insert("scanned".into(), scan.finish().unwrap());
    // Actual BlockNorms serde with full unsigned maxima, not surrogate records.
    m.norms.insert("\"\\γ".into(), serde_json::from_str(&format!(
        r#"{{"rows":{},"columns":{},"block_rows":{},"blocks":[{{"maximum_row_l1":{},"maximum_column_l1":{},"frobenius_squared":{}}}]}}"#,
        usize::MAX, usize::MAX, usize::MAX, u128::MAX, u128::MAX, u128::MAX)).unwrap());
    assert_eq!(serde_json::to_vec(&m.norms["\"\\γ"]).unwrap().len(), norm(1).unwrap());
    for full in [false, true] {
        if full {
            for t in m.tensors.values_mut() {
                t.row_l1 = Some(u64::MAX);
                t.row_squared_norm = Some(u128::MAX);
                t.row_l1_squared_sum = Some(u128::MAX);
            }
        }
        let bytes = emitted(&Wire { manifest: &m, program: [255; 32] });
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(text.contains("\"config\":[0,255,128]"));
        assert!(text.contains("\\u0000") && text.contains("γ重み"));
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v.as_object().unwrap().len(), 12);
        assert_eq!(v["norms"]["scanned"]["blocks"].as_array().unwrap().len(), 2);
        for (i, t) in v["tensors"].as_object().unwrap().values().enumerate() {
            assert_eq!(t.as_object().unwrap().len(), if full { 8 } else { 5 });
            assert_eq!(t.get("row_l1").is_some(), full);
            match i {
                0 => assert!(t["public_q18"].is_null()),
                1 => assert_eq!(t["public_q18"], serde_json::json!([])),
                _ => assert_eq!(t["public_q18"], serde_json::json!([i64::MIN, i64::MAX])),
            }
        }
    }
}

#[test]
fn wire_quote_tensor_exact_maximum_profile() {
    let t = SourceTensor { shape: vec![usize::MAX; 2], lower: i64::MIN,
        upper: i64::MIN, public_q18: Some(vec![i64::MIN; 2]), digest: [255; 32],
        row_l1: Some(u64::MAX), row_squared_norm: Some(u128::MAX),
        row_l1_squared_sum: Some(u128::MAX) };
    let expected = format!(concat!(
        "{{\"shape\":[{0},{0}],\"lower\":{1},\"upper\":{1},",
        "\"public_q18\":[{1},{1}],\"digest\":[{2}],\"row_l1\":{3},",
        "\"row_squared_norm\":{4},\"row_l1_squared_sum\":{4}}}"),
        usize::MAX, i64::MIN, vec!["255"; 32].join(","), u64::MAX, u128::MAX);
    let bytes = serde_json::to_vec(&t).unwrap();
    assert_eq!(bytes, expected.as_bytes());
    assert_eq!(bytes.len(), tensor(TensorDimensions { rank: 2, public_q18: Some(2),
        row_l1: true, row_squared_norm: true, row_l1_squared_sum: true }).unwrap());
}

#[test]
fn wire_quote_independent_shape_array_control_bytes_and_overflow() {
    assert_eq!((U8, U32, U64, U128, I64, USIZE),
        (u8::MAX.to_string().len(), u32::MAX.to_string().len(), u64::MAX.to_string().len(),
         u128::MAX.to_string().len(), i64::MIN.to_string().len(), usize::MAX.to_string().len()));
    assert_eq!(sequence(0, U8).unwrap(), 2);
    assert_eq!(sequence(32, U8).unwrap(), 129); // 32*3 digits +31 commas +2 brackets.
    assert_eq!(sequence(2, USIZE).unwrap(), 2 * USIZE + 3);
    assert_eq!(field("shape", sequence(2, USIZE).unwrap()).unwrap(), 2 * USIZE + 11);
    assert_eq!(container(0, 0).unwrap(), 2);
    assert_eq!(container(3, 7).unwrap(), 11);
    assert_eq!(string(0).unwrap(), 2);
    assert_eq!(string(1).unwrap(), 8);
    assert_eq!(serde_json::to_vec("\u{0}").unwrap().len(), 8);
    assert_eq!(serde_json::to_vec(&vec![255u8, 255]).unwrap().len(), 9);
    assert_eq!(serde_json::to_vec(&vec![usize::MAX; 2]).unwrap().len(), 2 * USIZE + 3);
    assert!(string(usize::MAX).is_err());
    assert!(sequence(usize::MAX, U8).is_err());
    assert!(container(usize::MAX, 0).is_err());
    assert!(entry(0, usize::MAX).is_err());
    assert!(tensor(TensorDimensions { rank: usize::MAX, ..TensorDimensions::default() }).is_err());
    assert!(tensor(TensorDimensions { public_q18: Some(usize::MAX), ..TensorDimensions::default() }).is_err());
    assert!(norm(usize::MAX).is_err());
    assert!(wire(WireDimensions { config_len: usize::MAX, ..WireDimensions::default() }).is_err());
    assert!(wire(WireDimensions { tensor_entries: usize::MAX, ..WireDimensions::default() }).is_err());
    assert!(wire(WireDimensions { norms: 1, norm_entries: usize::MAX, ..WireDimensions::default() }).is_err());
}
