//! Disconnected compact-JSON emitted-byte ceiling for the actual private Wire.
//! Test-only arithmetic/observation plus a disconnected native output-custody
//! witness. Inventory, formatting/error work remain unfunded; no production
//! admission, tariff or authority follows. Compact serde_json only.
use super::*;
use pllm_garble::shared_allocation::{
    Error as OutputBackingError, OwnedCharged, OwnedExternalCharge,
};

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

// One allocation, no growth. Each write either appends its entire input or
// leaves the buffer unchanged. This bounds native backing, not formatting work
// or serializer/error temporaries; those are explicitly outside this witness.
struct FixedOutputWriter {
    bytes: Vec<u8>,
    limit: usize,
}

impl FixedOutputWriter {
    fn new(limit: usize) -> Result<Self, OutputBackingError> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(limit).map_err(|_| OutputBackingError::Resource)?;
        // Do not silently admit allocator-visible Vec capacity above the quote.
        if bytes.capacity() != limit {
            return Err(OutputBackingError::Resource);
        }
        Ok(Self { bytes, limit })
    }
}

impl std::io::Write for FixedOutputWriter {
    fn write(&mut self, input: &[u8]) -> std::io::Result<usize> {
        let end = self.bytes.len().checked_add(input.len())
            .filter(|end| *end <= self.limit)
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::WriteZero))?;
        debug_assert_eq!(self.bytes.capacity(), self.limit);
        self.bytes.extend_from_slice(input); // Checked spare capacity: cannot grow.
        debug_assert_eq!(self.bytes.len(), end);
        Ok(input.len())
    }

    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}

// Borrow-only custody: no Vec extraction, replacement or detached charge.
struct FixedWireOutput {
    owner: OwnedCharged<Vec<u8>>,
}

impl FixedWireOutput {
    fn bytes(&self) -> &[u8] { self.owner.payload() }
}

fn build_fixed_output(
    root: &OwnedBudget,
    limit: usize,
    entered: impl FnOnce(),
    format: impl FnOnce(&mut dyn std::io::Write) -> Result<(), OutputBackingError>,
) -> Result<FixedWireOutput, OutputBackingError> {
    let charge = root.charge_external(limit)?;
    let owner = charge.try_build(|_| {
        // try_build admits the inline Vec before entering here. Every failing
        // path/unwind destroys writer backing before the enclosing charge.
        entered();
        let mut writer = FixedOutputWriter::new(limit)?;
        // Erase the concrete owner: formatter can write, never extract/replace
        // backing (including on an error path).
        format(&mut writer)?;
        Ok(writer.bytes)
    })?;
    Ok(FixedWireOutput { owner })
}

fn serialize_fixed_wire(
    writer: &mut dyn std::io::Write,
    actual: &Wire<'_>,
) -> Result<(), OutputBackingError> {
    // Real Wire + default compact serde serializer; no replacement schema.
    serde_json::to_writer(writer, actual).map_err(|_| OutputBackingError::Resource)
}

fn fixed_wire_output(
    root: &OwnedBudget,
    actual: &Wire<'_>,
    entered: impl FnOnce(),
) -> Result<FixedWireOutput, OutputBackingError> {
    // The existing checked ceiling and borrowed inventory remain deliberately
    // unfunded. Only the ensuing Vec backing/owned custody uses native budget.
    let limit = wire(unfunded_borrowed_inventory(actual)
        .map_err(|_| OutputBackingError::Resource)?)
        .map_err(|_| OutputBackingError::Resource)?;
    build_fixed_output(root, limit, entered, |writer| serialize_fixed_wire(writer, actual))
}

fn assert_fixed_wire_custody(actual: &Wire<'_>) {
    let expected = serde_json::to_vec(actual).unwrap();
    let limit = wire(unfunded_borrowed_inventory(actual).unwrap()).unwrap();
    let baseline = OwnedBudget::resources().unwrap().initial_reserved_bytes;
    let charged = plus(limit, size_of::<OwnedCharged<Vec<u8>>>()).unwrap();
    let root = OwnedBudget::new(plus(baseline, charged).unwrap()).unwrap();
    assert_eq!(root.budget().used_bytes(), baseline);
    let entered = std::cell::Cell::new(false);
    let sink = fixed_wire_output(&root, actual, || entered.set(true)).unwrap();
    assert!(entered.get());
    assert_eq!(sink.bytes(), expected.as_slice());
    assert_eq!(sink.owner.payload().capacity(), limit);
    assert_eq!(sink.owner.charged_bytes(), charged);
    assert!(std::ptr::eq(sink.owner.budget(), root.budget()));
    assert_eq!(root.budget().used_bytes(), baseline + charged);
    assert!(root.charge_external(0).is_err());
    drop(sink);
    assert_eq!(root.budget().used_bytes(), baseline);

    // Same-root pressure refuses before writer allocation/serializer entry;
    // freeing that pressure permits the exact same construction.
    entered.set(false);
    let pressure = root.charge_external(0).unwrap();
    let pressure_used = root.budget().used_bytes();
    assert!(fixed_wire_output(&root, actual, || entered.set(true)).is_err());
    assert!(!entered.get());
    assert_eq!(root.budget().used_bytes(), pressure_used);
    drop(pressure);
    let sink = fixed_wire_output(&root, actual, || entered.set(true)).unwrap();
    assert!(entered.get());
    assert_eq!(sink.bytes(), expected.as_slice());
    drop(sink);
    assert_eq!(root.budget().used_bytes(), baseline);

    let short = OwnedBudget::new(baseline + charged - 1).unwrap();
    entered.set(false);
    assert!(fixed_wire_output(&short, actual, || entered.set(true)).is_err());
    assert!(!entered.get());
    assert_eq!(short.budget().used_bytes(), baseline);
    // The failed reservation did not strand any free same-root capacity.
    let available = charged - 1 - size_of::<OwnedExternalCharge>();
    let recovered = short.charge_external(available).unwrap();
    assert_eq!(short.budget().used_bytes(), baseline + charged - 1);
    drop(recovered);
    assert_eq!(short.budget().used_bytes(), baseline);
}

#[test]
fn actual_wire_fixed_output_custody_and_refusal() {
    let mut m = fixture();
    m.schema = "\u{0}\n\"\\γ重み".into();
    m.config = vec![0, 255, 128];
    m.tensors.insert("\"\\weight".into(), SourceTensor {
        shape: vec![1, 2], lower: i64::MIN, upper: i64::MAX,
        public_q18: Some(vec![i64::MIN, i64::MAX]), digest: [255; 32],
        row_l1: Some(u64::MAX), row_squared_norm: Some(u128::MAX),
        row_l1_squared_sum: Some(u128::MAX),
    });
    let mut scan = source_norms::BlockScan::new(2, 1, 1).unwrap();
    scan.append(0, &[1, -2]).unwrap();
    m.norms.insert("weight".into(), scan.finish().unwrap());
    assert_fixed_wire_custody(&Wire { manifest: &m, program: [255; 32] });
    assert_fixed_wire_custody(&Wire { manifest: &fixture(), program: [255; 32] });
}

#[test]
fn fixed_output_exact_capacity_atomic_crossing_and_partial_failure_release() {
    let m = fixture();
    let actual = Wire { manifest: &m, program: [255; 32] };
    let expected = serde_json::to_vec(&actual).unwrap();
    let limit = expected.len();
    let baseline = OwnedBudget::resources().unwrap().initial_reserved_bytes;
    let root = OwnedBudget::new(baseline + limit + size_of::<OwnedCharged<Vec<u8>>>()).unwrap();
    let sink = build_fixed_output(&root, limit, || {}, |writer| {
        serialize_fixed_wire(writer, &actual)
    }).unwrap();
    assert_eq!(sink.bytes(), expected.as_slice());
    assert_eq!(sink.owner.payload().capacity(), limit);
    drop(sink);
    assert_eq!(root.budget().used_bytes(), baseline);

    let entered = std::cell::Cell::new(false);
    let result = build_fixed_output(&root, limit - 1, || {}, |writer| {
        entered.set(true);
        assert_eq!(root.budget().used_bytes(),
            baseline + limit - 1 + size_of::<OwnedCharged<Vec<u8>>>());
        // Same adapter as the quoted Wire seam, including its real error map.
        serialize_fixed_wire(writer, &actual)
    });
    assert_eq!(result.map(|_| ()), Err(OutputBackingError::Resource));
    assert!(entered.get());
    assert_eq!(root.budget().used_bytes(), baseline);
    let retry = build_fixed_output(&root, limit, || {}, |writer| {
        serialize_fixed_wire(writer, &actual)
    }).unwrap();
    assert_eq!(retry.bytes(), expected.as_slice());
    drop(retry);
    assert_eq!(root.budget().used_bytes(), baseline);
}

#[test]
fn fixed_writer_zero_exact_and_one_short_atomic_writes() {
    use std::io::Write;

    // Direct writer inspection is intentionally outside the custody callback;
    // no charged backing is ever exposed to an extracting formatter.
    let mut zero = FixedOutputWriter::new(0).unwrap();
    assert_eq!(zero.write(b"").unwrap(), 0);
    zero.flush().unwrap();
    assert_eq!(zero.write(b"!").unwrap_err().kind(), std::io::ErrorKind::WriteZero);
    assert!(zero.bytes.is_empty());
    assert_eq!(zero.bytes.capacity(), 0);

    let m = fixture();
    let actual = Wire { manifest: &m, program: [255; 32] };
    let expected = serde_json::to_vec(&actual).unwrap();
    let mut exact = FixedOutputWriter::new(expected.len()).unwrap();
    let ptr = exact.bytes.as_ptr();
    serialize_fixed_wire(&mut exact, &actual).unwrap();
    assert_eq!(exact.bytes, expected);
    assert_eq!(exact.bytes.capacity(), expected.len());
    assert_eq!(exact.bytes.as_ptr(), ptr);
    assert_eq!(exact.write(b"!").unwrap_err().kind(), std::io::ErrorKind::WriteZero);
    assert_eq!(exact.bytes, expected);
    assert_eq!(exact.bytes.as_ptr(), ptr);
    assert_eq!(exact.write(b"").unwrap(), 0);

    let mut short = FixedOutputWriter::new(expected.len() - 1).unwrap();
    let ptr = short.bytes.as_ptr();
    assert_eq!(serialize_fixed_wire(&mut short, &actual), Err(OutputBackingError::Resource));
    assert!(!short.bytes.is_empty());
    assert!(short.bytes.len() < expected.len());
    assert_eq!(short.bytes.as_slice(), &expected[..short.bytes.len()]);
    assert_eq!(short.bytes.capacity(), expected.len() - 1);
    assert_eq!(short.bytes.as_ptr(), ptr);
    let len = short.bytes.len();
    assert_eq!(short.write(&expected).unwrap_err().kind(), std::io::ErrorKind::WriteZero);
    assert_eq!(short.bytes.len(), len);
    assert_eq!(short.bytes.as_slice(), &expected[..len]);
    assert_eq!(short.bytes.as_ptr(), ptr);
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
fn wide_manifest_statistic_distinguishes_wire_from_borrowed_c9() {
    use crate::plan_input::json;

    // Scope: number representation only. Metadata need not authenticate a model.
    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let root = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    for delta in [0, 1] {
        let statistic = u128::from(u64::MAX) + delta;
        let mut m = fixture();
        m.tensors.insert("weight".into(), SourceTensor {
            shape: vec![1, 1], lower: 0, upper: 0, public_q18: None, digest: [0; 32],
            row_l1: None, row_squared_norm: None, row_l1_squared_sum: Some(statistic),
        });
        let raw = emitted(&Wire { manifest: &m, program: m.program });
        let direct: Manifest = serde_json::from_slice(&raw).unwrap();
        assert_eq!(direct.tensors["weight"].row_l1_squared_sum, Some(statistic));

        let original = root.charge_external(raw.capacity()).unwrap().try_build(|_| Ok(raw)).unwrap();
        let working = root.charge_external(json::bootstrap_bytes().unwrap()).unwrap();
        let imported = json::quote(original, working, limits).unwrap().construct().unwrap();
        let value = imported.payload().value();
        let borrowed = <Manifest as serde::Deserialize>::deserialize(value);
        let leaf = &value["tensors"]["weight"]["row_l1_squared_sum"];
        if delta == 0 {
            assert_eq!(leaf.as_u64(), Some(u64::MAX));
            assert_eq!(borrowed.unwrap().tensors["weight"].row_l1_squared_sum, Some(statistic));
        } else {
            assert!(leaf.as_number().unwrap().is_f64());
            assert!(borrowed.is_err());
        }
    }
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

#[test]
fn actual_wire_all_five_wide_fields_have_borrow_bound_exact_survivors() {
    use crate::plan_input::json::{self, exact_wide_tests::{Step::{Index as I, Member as M}, Witness}};

    fn replace_once(source: &str, from: &str, to: &str) -> String {
        assert_eq!(source.matches(from).count(), 1, "duplicate rewrite source: {from}");
        source.replacen(from, to, 1)
    }

    // Synthetic unauthenticated statistics, not checkpoint values, production
    // fit, or a funded Manifest constructor. Ordinary C9 and census unchanged.
    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let root = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let wide = u128::from(u64::MAX) + 1;
    // Keep each original edge value at every field, one field per row. Space
    // the other inexact wide values far enough apart to stay distinct as f64.
    let rows = [wide, wide + 1, u128::MAX].into_iter().flat_map(|edge| {
        (0..5).map(move |edge_field| {
            std::array::from_fn::<_, 5, _>(|field| {
                if field == edge_field { edge } else { wide + (((field as u128) + 1) << 20) + 1 }
            })
        })
    });
    for statistics in rows {
        let [row_squared_norm, row_l1_squared_sum, maximum_row_l1,
            maximum_column_l1, frobenius_squared] = statistics;
        let mut m = fixture();
        m.tensors.insert("weight".into(), SourceTensor {
            shape: vec![1, 1], lower: 0, upper: 0, public_q18: None, digest: [0; 32],
            row_l1: None, row_squared_norm: Some(row_squared_norm), row_l1_squared_sum: Some(row_l1_squared_sum),
        });
        m.norms.insert("weight".into(), serde_json::from_str(&format!(
            r#"{{"rows":1,"columns":1,"block_rows":1,"blocks":[{{"maximum_row_l1":{maximum_row_l1},"maximum_column_l1":{maximum_column_l1},"frobenius_squared":{frobenius_squared}}}]}}"#
        )).unwrap());
        let raw = emitted(&Wire { manifest: &m, program: m.program });
        // Unique-key oracle: real Manifest and real BlockNorms typed serde.
        let direct: Manifest = serde_json::from_slice(&raw).unwrap();
        let tensor = &direct.tensors["weight"];
        let block = direct.norms["weight"].block(0, 1).unwrap();
        let expected = [tensor.row_squared_norm.unwrap(), tensor.row_l1_squared_sum.unwrap(),
            block.maximum_row_l1, block.maximum_column_l1, block.frobenius_squared];
        assert_eq!(expected, statistics);

        let mut duplicate = String::from_utf8(raw.clone()).unwrap();
        for (name, statistic) in ["row_squared_norm", "row_l1_squared_sum", "maximum_row_l1",
            "maximum_column_l1", "frobenius_squared"].into_iter().zip(statistics)
        {
            let escaped = format!("\\u{:04x}{}", name.as_bytes()[0], &name[1..]);
            duplicate = replace_once(&duplicate, &format!("\"{name}\":{statistic}"),
                &format!("\"{name}\":0,\"{escaped}\":{statistic}"));
        }
        // Whole earlier parent subtrees must retire, including fields absent
        // from the surviving parent. A global last-leaf search would be wrong.
        duplicate = replace_once(&duplicate, r#""tensors":{"weight":"#,
            r#""tensors":{"gone":{"row_squared_norm":19}},"\u0074ensors":{"weight":{"row_squared_norm":23,"gone":29},"\u0077eight":"#);
        duplicate = replace_once(&duplicate, r#""norms":{"weight":"#,
            r#""norms":{"gone":{"blocks":[]}},"\u006eorms":{"weight":{"blocks":[{"maximum_row_l1":31}]},"\u0077eight":"#);
        assert_ne!(duplicate.as_bytes(), raw.as_slice());

        for raw in [raw, duplicate.into_bytes()] {
            let original = root.charge_external(raw.capacity()).unwrap().try_build(|_| Ok(raw)).unwrap();
            let working = root.charge_external(json::bootstrap_bytes().unwrap()).unwrap();
            let imported = json::quote(original, working, limits).unwrap().construct().unwrap();
            let owner = imported.payload();
            let before = owner.resources();
            let witness = Witness::new(owner, limits).unwrap();
            let paths = [
                vec![M("tensors"), M("weight"), M("row_squared_norm")],
                vec![M("tensors"), M("weight"), M("row_l1_squared_sum")],
                vec![M("norms"), M("weight"), M("blocks"), I(0), M("maximum_row_l1")],
                vec![M("norms"), M("weight"), M("blocks"), I(0), M("maximum_column_l1")],
                vec![M("norms"), M("weight"), M("blocks"), I(0), M("frobenius_squared")],
            ];
            let mut rounded = [0.0; 5];
            for (field, (path, expected)) in paths.iter().zip(expected).enumerate() {
                let leaf = witness.select(path).unwrap().unwrap();
                assert_eq!(leaf.u128(), Ok(expected));
                let number = leaf.value().as_number().unwrap();
                assert!(number.is_f64());
                let approximation = number.as_f64().unwrap();
                assert!(!rounded[..field].contains(&approximation), "f64 collision at field {field}");
                rounded[field] = approximation;
                let value = path.iter().fold(owner.value(), |value, step| match step {
                    M(name) => &value[*name], I(index) => &value[*index],
                });
                assert!(std::ptr::eq(leaf.value(), value));
            }
            assert!(witness.select(&[M("tensors"), M("gone")]).unwrap().is_none());
            assert!(witness.select(&[M("tensors"), M("weight"), M("gone")]).unwrap().is_none());
            assert!(witness.select(&[M("norms"), M("gone")]).unwrap().is_none());
            assert_eq!(owner.resources(), before);
        }
    }
}

#[test]
fn wire_quote_pinned_qwen_4_plus_2_worker_intake_caps() {
    use crate::plan_input::{
        json::{self, exact_wide_tests::{retained_index_payload_bytes, ChargedWitness}},
        SourceCounts,
    };
    use crate::replicated_decoder::{
        program::source_entry::{
            worker_intake_observation::{self, ManifestQuoteMode},
            PolicyFactoryTrap, SourceRequestImport,
        },
        sdk,
        source::manifest_backing_tests,
    };
    use pllm_garble::shared_allocation::{ExternalCharge, OwnedCharged, OwnedExternalCharge};
    use pllm_models::ModelOperator as Op;
    use serde_json::Value;
    use std::collections::BTreeSet;

    // Metadata geometry only: no checkpoint, publisher, authentication, source
    // admission or compilation of these deliberately unauthenticated descriptors.
    let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
    let plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
    let (shapes, vocabulary) = program::source_shapes_from_plan(&plan, WeightMode::Public).unwrap();
    let gamma: BTreeSet<&str> = plan.prefill.operations.iter()
        .filter(|op| op.operator == Op::RmsNorm)
        .map(|op| op.attributes["weight"].as_str().unwrap()).collect();
    assert_eq!((shapes.len(), gamma.len(), vocabulary), (290, 49, 151_936));
    let gamma_lanes: usize = gamma.iter().map(|key| {
        assert_eq!(shapes[*key], [896]);
        shapes[*key][0]
    }).sum();
    let leaves = gamma_lanes.checked_add(shapes.len().checked_mul(32).unwrap()).unwrap();
    assert_eq!(leaves, 53_184);
    // Same qualified numeric-helper floor as plan_input::number_work: at least
    // one byte (six events), full IEEE scaling allowance and four dispatches.
    let per_leaf = 6 + (f64::MAX_EXP - f64::MIN_EXP) as u128
        + u128::from(f64::MANTISSA_DIGITS) + 4;
    assert_eq!(per_leaf, 2_108);
    assert_eq!(leaves as u128 * per_leaf, 112_111_872);

    let mut m = fixture();
    m.schema = "pllm.replicated-decoder.manifest.v1".into();
    m.weights = WeightMode::Public;
    m.execution = serde_json::from_str(r#"{"range_policy":"checked","max_abs_activation":256,"lookup":"per_token","selection":"expanded","peer_transport":"http"}"#).unwrap();
    m.config = config.to_vec();
    m.rows = 4;
    m.outputs = 2;
    m.source = [0; 32];
    m.composition = [0; 32];
    m.session = [0; 32];
    for (key, shape) in shapes {
        let public_q18 = gamma.contains(key.as_str()).then(|| vec![0; shape[0]]);
        let matrix = shape.len() == 2;
        m.tensors.insert(key, SourceTensor { shape, lower: 0, upper: 0,
            public_q18, digest: [0; 32], row_l1: matrix.then_some(0),
            row_squared_norm: matrix.then_some(0), row_l1_squared_sum: matrix.then_some(0) });
    }
    let requests = source_norms::requests(&plan.prefill).unwrap();
    assert_eq!(requests.len(), 96);
    let mut blocks = 0_usize;
    for (key, (rows, columns, block_rows)) in requests {
        let count = rows.div_ceil(block_rows);
        blocks = blocks.checked_add(count).unwrap();
        // Real BlockNorms serde schema, synthetic public statistics. Do not scan
        // the enormous matrices or pretend these zero commitments authenticate.
        m.norms.insert(key, serde_json::from_value(serde_json::json!({
            "rows": rows, "columns": columns, "block_rows": block_rows,
            "blocks": vec![serde_json::json!({"maximum_row_l1": 0,
                "maximum_column_l1": 0, "frobenius_squared": 0}); count],
        })).unwrap());
    }
    assert_eq!(blocks, 768);
    // Generated pinned geometry only, never trained checkpoint values.
    assert_fixed_wire_custody(&Wire { manifest: &m, program: m.program });
    let raw = emitted(&Wire { manifest: &m, program: m.program });
    // Public/nondefault policy means Manifest omits neither weights nor
    // execution. Establish exact byte parity, not just equal decoded objects.
    let serde_raw = serde_json::to_vec(&m).unwrap();
    assert_eq!(raw, serde_raw);

    // All three modes enter the actual worker constructor independently with these
    // wire bytes and a valid Experiment. Expanded mode omits the storage selector.
    let experiment: crate::ExperimentDocument = serde_json::from_value(serde_json::json!({
        "schema": "pllm.experiment.v2",
        "name": "qwen-4-plus-2-worker-intake",
        "pipeline": {
            "model": {
                "source": "Qwen/Qwen2.5-0.5B-Instruct",
                "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
            },
            "components": {
                "linear": {"component": sdk::PROTOCOL, "params": m.execution.component_params(m.weights)},
                "topology": {"component": sdk::TOPOLOGY, "params": {}},
                "state": {"component": sdk::STATE, "params": {}},
                "kernels": {"component": "pllm/cpu", "params": {"threads": 1}},
            },
        },
        "deployment": {"kind": "local", "root": "."},
        "budget": {"requests": 1, "max_input_tokens": m.rows, "max_new_tokens": m.outputs},
    })).unwrap();
    crate::validate_experiment(&experiment).unwrap();
    crate::validate_experiment_model(&experiment.pipeline.model).unwrap();
    sdk::validate(&experiment).unwrap();
    let experiment = serde_json::to_vec(&experiment).unwrap();
    let run_worker = |mode, manifest: &[u8], server_config: &[u8]| {
        let (result, intake) = worker_intake_observation::observe(mode, || {
            let _no_source_factory = PolicyFactoryTrap::arm();
            SourceRequestImport::new_checked_public(manifest, &experiment, server_config)
        });
        let error = result.err();
        assert!(matches!(error, Some(Error::Binding)),
            "unexpected worker result: {error:?}; {intake:?}");
        assert_eq!(intake.json_imports, 2, "Experiment and Manifest only: {intake:?}");
        intake.manifest.expect("real worker Manifest import was not reached")
    };
    let call = run_worker(ManifestQuoteMode::Ordinary, &raw, config);
    assert_eq!(call.quote_error, Some(json::Error::Capacity));
    assert!(call.server_owners_match);
    assert!(call.bootstrap_bytes > 0);
    assert!(call.controller_bytes > size_of::<OwnedExternalCharge>());
    assert!(call.server_controller_bytes > size_of::<OwnedExternalCharge>());
    assert!(call.server_document_bytes > experiment.len());
    let standing = OwnedBudget::resources().unwrap().initial_reserved_bytes
        + call.bootstrap_bytes + call.controller_bytes
        + call.server_controller_bytes + call.server_document_bytes;
    assert_eq!(call.used_before, standing);
    assert_eq!(call.used_after, Some(standing), "refusal stranded a manifest charge: {call:?}");
    eprintln!("Qwen 4+2 worker Manifest refusal: {call:?}");

    // Select the refined backing quote before consuming the Manifest owner.
    // Its larger bootstrap covers the local scan controls, not numeric work.
    let next = run_worker(ManifestQuoteMode::FreshSmallMapOrdinaryNumeric, &raw, config);
    assert_eq!(next.quote_error, Some(json::Error::NumberWorkLimit));
    assert!(next.server_owners_match);
    assert_eq!(next.used_before, standing);
    assert_eq!(next.used_after, Some(standing), "refusal stranded a manifest charge: {next:?}");
    eprintln!("Qwen 4+2 worker Manifest next refusal: {next:?}");

    // Change only JSON whitespace in server config. Intentional exact-byte
    // refusal stops the genuine route before a third import or any factory.
    let mut different_config = config.to_vec();
    assert_eq!(&different_config[..2], b"{\n");
    different_config[1] = b' ';
    assert_eq!(different_config.len(), config.len());
    assert_ne!(different_config.as_slice(), config.as_slice());
    assert_eq!(serde_json::from_slice::<Value>(&different_config).unwrap(),
        serde_json::from_slice::<Value>(config).unwrap());
    // Observe the unmodified worker path. Its next gate checks source identity
    // and must still reject the synthetic fixture's zero commitments.
    let (result, production) = worker_intake_observation::observe(ManifestQuoteMode::Production, ||
        SourceRequestImport::new_checked_public(&raw, &experiment, config));
    assert!(matches!(result, Err(Error::Binding)), "{production:?}");
    assert_eq!(production.pending_source_check, Some(false), "{production:?}");
    assert_eq!(production.json_imports, 3);
    let (payload, before_dto, reserved) = production.dto_reservation.expect("DTO reservation");
    assert_eq!(reserved, Ok(()));
    let (owned, live_after_dto, tensors, norms) = production.dto_built.expect("typed DTO build");
    assert_eq!((tensors, norms), (m.tensors.len(), m.norms.len()));
    assert_eq!(owned, payload + size_of::<OwnedCharged<Manifest>>());
    assert!(before_dto + owned <= pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES);
    // Semantically equal JSON is still refused as a different source.
    {
        let _no_source_factory = PolicyFactoryTrap::arm();
        assert!(matches!(
            SourceRequestImport::new_checked_public(&raw, &experiment, &different_config),
            Err(Error::Binding)
        ));
        assert!(matches!(
            SourceRequestImport::new_checked_public(&raw[..raw.len() - 1], &experiment, config),
            Err(Error::Binding)
        ));
        // Escaped duplicate names retain C9 last-value-wins semantics.
        // The effective config still has to match trusted server bytes.
        let mut duplicate = raw[..raw.len() - 1].to_vec();
        duplicate.extend_from_slice(br#","confi\u0067":[0]}"#);
        assert!(matches!(
            SourceRequestImport::new_checked_public(&duplicate, &experiment, config),
            Err(Error::Binding)
        ));
    }
    let metered = run_worker(ManifestQuoteMode::LocallyMetered, &raw, &different_config);
    assert!(metered.server_owners_match);
    assert_eq!(metered.used_before, standing);
    assert_eq!(metered.quote_error, None);
    assert_eq!(metered.local_error, None,
        "worker refused local C9 before the server-config byte check: {metered:?}");
    let live = metered.local.expect("worker did not construct the locally metered Manifest");
    assert!(live.lineage_matches);
    let success_floor = standing + live.raw_bytes + live.working_bytes;
    assert_eq!(metered.used_after, Some(success_floor));
    assert_eq!(metered.used_at_config_byte_mismatch, Some(success_floor),
        "Binding did not come from the same-length server-config byte mismatch: {metered:?}");
    assert_eq!(metered.used_after_config_byte_mismatch, Some(standing),
        "Manifest did not retire back to the standing owners: {metered:?}");
    eprintln!("Qwen 4+2 worker locally metered Manifest and byte mismatch: {metered:?}");

    // Matching bytes continue through the ordinary third C9 import and real
    // policy/source quote. No factory/DTO phase is forced after a refusal.
    let (result, intake) = worker_intake_observation::observe(ManifestQuoteMode::LocallyMetered, || {
        let _no_source_factory = PolicyFactoryTrap::arm();
        SourceRequestImport::new_checked_public(&raw, &experiment, config)
    });
    let error = result.err();
    assert!(matches!(error, Some(Error::Binding)),
        "unexpected matching-config worker result: {error:?}; {intake:?}");
    assert_eq!(intake.json_imports, 3, "Experiment, Manifest, actual config only: {intake:?}");
    let matching = intake.manifest.expect("matching worker did not reach Manifest import");
    assert!(matching.server_owners_match);
    assert_eq!(matching.used_before, standing);
    assert_eq!(matching.quote_error, None);
    assert_eq!(matching.local_error, None);
    assert_eq!(matching.used_after, Some(success_floor));
    assert_eq!(matching.used_at_config_byte_mismatch, None);
    assert_eq!(matching.used_after_config_byte_mismatch, None);
    let matching_live = matching.local.expect("matching worker did not construct local Manifest");
    assert!(matching_live.lineage_matches);
    assert_eq!(matching_live.raw_bytes, live.raw_bytes);
    assert_eq!(matching_live.working_bytes, live.working_bytes);
    let imported_config = matching.config.expect("actual server config import was not reached");
    assert!(imported_config.owners_match);
    assert!(imported_config.manifest_raw_matches);
    assert!(imported_config.server_bytes_match);
    assert!(imported_config.raw_bytes >= config.len());
    assert!(imported_config.working_bytes > 0);
    assert_eq!(imported_config.used_bytes,
        success_floor + imported_config.raw_bytes + imported_config.working_bytes);
    assert_eq!(matching.policy_admitted, Some(true),
        "real policy refused before source quote: {matching:?}");
    assert_eq!(matching.source_quote_error, None,
        "matching-config source quote refused: {matching:?}");
    assert_eq!(matching.source_quote_admitted, Some(true),
        "matching-config worker did not admit the source quote: {matching:?}");
    assert!(matching.stopped_before_factory,
        "successful source quote must stop before construct: {matching:?}");
    assert!(matching.working_resize.is_none(), "original quote-only stop advanced: {matching:?}");
    eprintln!("Qwen 4+2 worker matching config, policy and source quote: {matching:?}");

    // Separate opt-in sibling: same acquired bytes, accepted policy and Expanded
    // quote, then ONLY the constructor's shared check/working-resize prefix.
    // Factory trap stays armed; neither try_build nor Manifest DTO is admitted.
    let (result, intake) = worker_intake_observation::observe(
        ManifestQuoteMode::LocallyMeteredWorkingResize, || {
            let _no_source_factory = PolicyFactoryTrap::arm();
            SourceRequestImport::new_checked_public(&raw, &experiment, config)
        },
    );
    assert!(matches!(result.err(), Some(Error::Binding)),
        "unexpected working-resize worker result: {intake:?}");
    assert_eq!(intake.json_imports, 3, "Experiment, Manifest, actual config only: {intake:?}");
    let resized = intake.manifest.expect("resize worker did not reach Manifest import");
    assert!(resized.server_owners_match);
    assert_eq!(resized.quote_error, None);
    assert_eq!(resized.local_error, None);
    assert_eq!(resized.used_before, standing);
    assert_eq!(resized.used_after, Some(success_floor));
    assert_eq!(resized.used_at_config_byte_mismatch, None);
    assert_eq!(resized.used_after_config_byte_mismatch, None);
    let resize_config = resized.config.expect("resize worker did not import actual config");
    assert!(resize_config.owners_match && resize_config.manifest_raw_matches && resize_config.server_bytes_match);
    assert_eq!(resize_config.used_bytes, imported_config.used_bytes);
    assert_eq!(resize_config.raw_bytes, imported_config.raw_bytes);
    assert_eq!(resize_config.working_bytes, imported_config.working_bytes);
    assert_eq!(resized.policy_admitted, Some(true));
    assert_eq!(resized.source_quote_admitted, Some(true));
    assert_eq!(resized.source_quote_error, None);
    assert!(resized.stopped_before_factory);
    let resize = resized.working_resize.expect("accepted Expanded quote never ran shared prefix");
    assert!(resize.config_matches && resize.working_matches
        && resize.attempt_matches && resize.controller_matches, "{resize:?}");
    assert!(resize.used_before >= resize_config.used_bytes);
    let target = resize.payload_before.max(resize.required_payload);
    let growth = target.checked_sub(resize.payload_before).unwrap();
    let target_used = resize.used_before.checked_add(growth);
    let fits = target_used.is_some_and(|used| used <= pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES);
    // Exact typed boundary, not outer Binding and not a DTO/factory fit claim.
    assert_eq!(resize.error, if fits { None } else {
        Some(crate::original_source::Error::Native(
            pllm_garble::shared_allocation::Error::Resource))
    }, "{resize:?}");
    let admitted_growth = if fits { growth } else { 0 };
    assert_eq!(resize.payload_after, resize.payload_before + admitted_growth);
    assert_eq!(resize.charged_after, resize.charged_before + admitted_growth);
    assert_eq!(resize.used_after, resize.used_before + admitted_growth);
    assert_eq!(resize.charged_before - resize.payload_before, size_of::<OwnedExternalCharge>());
    assert_eq!(resize.charged_after - resize.payload_after, size_of::<OwnedExternalCharge>());
    assert_eq!(resize.used_after - resize.used_before, resize.charged_after - resize.charged_before);
    eprintln!("Qwen 4+2 worker shared working-resize prefix only (no try_build/factory/DTO): {resized:?}");

    // Production-disconnected DTO reservation witness: only these pinned bytes.
    // No factory trap is armed here: the real bounded source constructor is
    // allowed, followed by the ordinary DTO quote and native reservation. No
    // DTO work debit or builder can follow a refused reservation.
    assert_eq!((m.rows, m.outputs), (4, 2));
    assert_eq!((m.source, m.composition, m.session), ([0; 32], [0; 32], [0; 32]));
    assert_eq!(m.config.as_slice(), config.as_slice());
    let (result, intake) = worker_intake_observation::observe(
        ManifestQuoteMode::LocallyMeteredSourceConstruct {
            raw_ptr: raw.as_ptr() as usize, raw_len: raw.len(),
        }, || SourceRequestImport::new_checked_public(&raw, &experiment, config),
    );
    let worker_error = result.err();
    assert!(matches!(worker_error, Some(Error::Bounds)),
        "expected mapped DTO reservation refusal, got {worker_error:?}: {intake:?}");
    assert_eq!(intake.json_imports, 3);
    let constructed = intake.manifest.expect("construct worker never imported Manifest");
    assert!(constructed.server_owners_match);
    assert_eq!(constructed.quote_error, None);
    assert_eq!(constructed.local_error, None);
    assert_eq!(constructed.used_before, standing);
    assert_eq!(constructed.used_after, Some(success_floor));
    assert_eq!(constructed.policy_admitted, Some(true));
    assert_eq!(constructed.source_quote_admitted, Some(true));
    assert_eq!(constructed.source_quote_error, None);
    assert!(!constructed.stopped_before_factory);
    assert!(constructed.working_resize.is_none());
    let constructed_config = constructed.config.expect("construct worker never imported config");
    assert!(constructed_config.owners_match && constructed_config.manifest_raw_matches
        && constructed_config.server_bytes_match);
    assert_eq!(constructed_config.used_bytes, imported_config.used_bytes);
    let source = constructed.source_construct.expect("real source constructor was not observed");
    assert_eq!(source.used_before, resize.used_before, "same accepted quote/cap required");
    assert_eq!(source.source_result, Ok(()), "source constructor must succeed: {source:?}");
    assert!(source.backing_reservation.is_none());
    assert!(source.combined_reservation.is_none());
    let dto = source.dto_reservation_refusal.expect("ordinary Manifest DTO reservation was not refused");
    assert!(dto.live_owners_match, "live SourcePlan/Manifest/controller root mismatch: {dto:?}");
    assert_eq!(dto.native_error, OutputBackingError::Resource);
    assert_eq!(dto.used_before_reserve, source.used_after_construct);
    assert_eq!(dto.used_after_refusal, dto.used_before_reserve,
        "failed DTO reservation changed live root standing: {dto:?}");
    assert!(dto.used_before_reserve + dto.payload_bytes + size_of::<OwnedExternalCharge>()
        > pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES);
    assert_eq!(dto.ledger_after, dto.ledger_before, "DTO reservation refusal changed work ledger");
    assert!(payload < dto.payload_bytes);
    assert_eq!(live_after_dto, source.used_after_construct + owned);
    assert!(before_dto > source.used_after_construct, "quote/decode controls must be charged");
    assert!(dto.used_after_refusal > source.used_after_source_retired);
    assert_eq!(source.used_after_source_retired, success_floor,
        "source retirement must leave only Manifest and standing worker owners");
    assert_eq!(source.used_after_manifest_retired, standing,
        "Manifest retirement must leave only standing worker owners");
    assert_eq!(source.used_after_worker_owners_retired,
        OwnedBudget::resources().unwrap().initial_reserved_bytes + constructed.bootstrap_bytes);
    assert!(matching.source_construct.is_none() && resized.source_construct.is_none(),
        "quote-only/resize-only arms must not construct");
    eprintln!("Qwen 4+2 same-root Manifest DTO: legacy payload {} refused; bounded owner {owned} built; quote/decode controls {}; live after DTO {live_after_dto}",
        dto.payload_bytes, before_dto - source.used_after_construct);
    eprintln!("Qwen 4+2 next gate: pending source binding refused the fixture's zero identity commitments");

    // Independent runs at the same post-source/pre-DTO stop and original cap.
    let run_post_source_stop = |mode| {
        let (result, intake) = worker_intake_observation::observe(mode, ||
            SourceRequestImport::new_checked_public(&raw, &experiment, config));
        assert!(matches!(result.err(), Some(Error::Binding)), "unexpected post-source stop: {intake:?}");
        assert_eq!(intake.json_imports, 3);
        let call = intake.manifest.expect("post-source worker never imported Manifest");
        assert!(call.server_owners_match);
        assert_eq!(call.used_before, standing);
        assert_eq!(call.used_after, Some(success_floor));
        let stopped = call.source_construct.expect("worker never constructed source");
        assert_eq!(stopped.source_result, Ok(()));
        assert_eq!(stopped.used_before, source.used_before);
        assert_eq!(stopped.used_after_construct, source.used_after_construct);
        assert!(stopped.dto_reservation_refusal.is_none());
        assert_eq!(stopped.used_after_source_retired, source.used_after_source_retired);
        assert_eq!(stopped.used_after_manifest_retired, source.used_after_manifest_retired);
        assert_eq!(stopped.used_after_worker_owners_retired, source.used_after_worker_owners_retired);
        stopped
    };
    let raw_ptr = raw.as_ptr() as usize;
    let raw_len = raw.len();
    // Reservation-only arms never start replay or enter a downstream factory.
    let backing_source = run_post_source_stop(ManifestQuoteMode::LocallyMeteredBackingReservation {
        raw_ptr, raw_len,
    });
    assert!(backing_source.replay.is_none());
    assert!(backing_source.combined_reservation.is_none());
    let backing = backing_source.backing_reservation.expect("same-root backing probe did not run");
    assert_eq!(backing.used_before, source.used_after_construct);
    assert_eq!(backing.used_after, backing.used_before);
    assert_eq!(backing.work_before, dto.ledger_before);
    assert!(backing.peak_before_pressure >= backing.used_before);
    assert!(backing.peak_before_pressure < backing.peak_after_pressure);
    assert_eq!(backing.peak_after_pressure, pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES);
    assert_eq!(backing.quote.external_guard_bytes, size_of::<OwnedExternalCharge>());
    assert_eq!(backing.quote.owner_inline_bytes + backing.quote.external_guard_bytes, size_of::<OwnedCharged<Manifest>>());
    assert_eq!(backing.exact_charged_bytes, backing.quote.backing_bytes + size_of::<OwnedCharged<Manifest>>());
    eprintln!("Qwen 4+2 worker backing reservation only (synthetic pressure): {backing:?}");

    let combined_source = run_post_source_stop(ManifestQuoteMode::LocallyMeteredCombinedReservation {
        raw_ptr, raw_len,
    });
    assert!(combined_source.replay.is_none());
    assert!(combined_source.backing_reservation.is_none());
    let combined = combined_source.combined_reservation.expect("same-root combined probe did not run");
    assert_eq!(combined.quote, backing.quote);
    assert_eq!(combined.work_before, dto.ledger_before);
    assert_eq!(combined.used_before, dto.used_before_reserve);
    assert_eq!(combined.used_after, combined.used_before);
    assert_eq!(combined.borrowed_guard_bytes, size_of::<ExternalCharge<'_>>());
    assert_eq!(combined.escaped_payload, backing.quote.counts.largest_string);
    let indices = [combined.quote.tensors, combined.quote.norms]
        .map(|len| retained_index_payload_bytes(len).unwrap());
    assert_eq!(combined.index_payload, indices[0].max(indices[1]));
    assert_eq!(combined.combined_charged_bytes,
        backing.exact_charged_bytes + combined.replay_payload + combined.index_payload
            + combined.escaped_payload + 3 * combined.borrowed_guard_bytes);
    assert_eq!(combined.used_at_combined, combined.used_before + combined.combined_charged_bytes);
    assert_eq!(combined.peak_before_reservation, backing.peak_before_pressure);
    assert_eq!(combined.peak_before_pressure,
        combined.peak_before_reservation.max(combined.used_at_combined));
    assert!(combined.peak_before_pressure < combined.peak_after_pressure);
    assert_eq!(combined.peak_after_pressure, pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES);
    eprintln!("Qwen 4+2 worker combined reservation only (unpressured standing and synthetic peak): {combined:?}");

    // Separate Expanded invocations: success retires replay before commit;
    // storage refusal abandons the attempt and burns only its own source.
    // Both use the real worker cap and stop before DTO, selection or decode.
    let replays = [false, true].map(|storage_short| {
        let replay_source = run_post_source_stop(ManifestQuoteMode::LocallyMeteredReplay {
            raw_ptr, raw_len, storage_short,
        });
        assert!(replay_source.backing_reservation.is_none());
        assert!(replay_source.combined_reservation.is_none());
        let replay = replay_source.replay.expect("same-root replay did not run");
        assert_eq!(replay.result, if storage_short {
            Err(json::Error::Native(OutputBackingError::Resource))
        } else {
            Ok(())
        });
        assert_eq!(replay.payload_bytes, combined.replay_payload);
        assert_eq!(replay.ledger_before, dto.ledger_before);
        let (prior, limit, burned) = replay.ledger_before;
        assert!(!burned);
        let used = prior.checked_add(1 + replay.replay_work).unwrap();
        assert!(used <= limit);
        assert_eq!(replay.ledger_live, (used, limit, false));
        assert_eq!(replay.ledger_final, (used, limit, storage_short));
        eprintln!("Qwen 4+2 worker replay through retirement (storage_short={storage_short}): {replay:?}");
        replay
    });

    // Keep the disconnected quote and candidate comparisons under worker caps.
    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    assert_eq!((limits.max_nodes, limits.max_number_work, limits.max_payload_bytes),
        (65_536, 100_000_000, 8 << 20));
    assert!(leaves as u128 * per_leaf > limits.max_number_work);
    fn refusal(original: OwnedCharged<Vec<u8>>,
        working: OwnedExternalCharge, limits: json::Limits) -> json::Error {
        match json::quote(original, working, limits) {
            Err(error) => error,
            Ok(_) => panic!("worker JSON quote unexpectedly accepted synthetic geometry"),
        }
    }
    // Independent inventory of production-serde bytes, NOT another parser.
    // Include object-key spans, which also consume the scanner's node limit.
    // Return grammar peeks for this compact, nonnegative-integer fixture.
    fn inventory(value: &Value, c: &mut SourceCounts, small_members: &mut usize) -> u128 {
        fn container_peeks(len: usize) -> u128 {
            // Two peeks per item, comma and closing delimiter.
            2 * (len as u128 + len.saturating_sub(1) as u128 + 1)
        }
        c.spans += 1;
        let mut peeks = 2; // Value whitespace probe and dispatch.
        match value {
            Value::Object(map) => {
                c.objects += 1;
                c.map_entries += map.len();
                c.spans += map.len();
                peeks += container_peeks(map.len()) + map.len() as u128; // colon probes
                if map.len() <= 11 { *small_members += map.len(); }
                for value in map.values() { peeks += inventory(value, c, small_members); }
            }
            Value::Array(array) => {
                c.array_children += array.len();
                peeks += container_peeks(array.len());
                for value in array { peeks += inventory(value, c, small_members); }
            }
            Value::Number(number) => {
                // This fixture emits only nonnegative integer leaves. The
                // independent decimal writer supplies the byte count, not
                // the candidate scanner or its classification routine.
                let integer = number.as_u64().expect("generated integer leaf");
                assert!(integer < 1_000_000_000_000_000_000);
                c.numbers += 1;
                let digits = integer.to_string().len();
                c.number_bytes += digits;
                peeks += 3 + digits as u128; // sign, fraction, exponent, digit loop
            }
            _ => {}
        }
        peeks
    }
    let mut counts = SourceCounts::default();
    let mut small_members = 0;
    let value = serde_json::from_slice::<Value>(&raw).unwrap();
    let peeks = inventory(&value, &mut counts, &mut small_members) + 1; // EOF probe
    // Read every byte once, emit one event per span, and add the local C9
    // object/numeric observation tariffs. Replay retains that measured scan
    // allowance even though it does not run those observations.
    let scan_work = raw.len() as u128 + peeks + counts.spans as u128
        + 2 * counts.objects as u128 + 8 * counts.numbers as u128
        + 2 * counts.number_bytes as u128;
    let expected_replay_work = scan_work + 6 * counts.spans as u128 + 64 + 38;
    for replay in replays {
        assert_eq!(u128::from(replay.replay_work), expected_replay_work);
    }
    assert!(raw.len() < limits.max_source_bytes);
    assert!(counts.spans <= limits.max_nodes);
    assert!(counts.numbers > leaves); // Other fields only increase numeric work.
    let tree = pllm_models::owned_backing::checked_tree_node_bytes::<(String, Value)>().unwrap();
    let backing_floor = (counts.objects + counts.map_entries) * tree
        + counts.array_children * size_of::<Value>();
    assert!(backing_floor > limits.max_payload_bytes);

    // Price typed DTO backing on the same decoded fixture, independently of
    // C9's Value and scan backing. This is not a paid worker constructor.
    let typed = manifest_backing_tests::census(&value).unwrap();
    let tensor_nodes = source_registry::tree_entry_bytes::<(String, SourceTensor)>().unwrap();
    let norm_nodes = source_registry::tree_entry_bytes::<(String, BlockNorms)>().unwrap();
    let shape_slots: usize = m.tensors.values().map(|record| record.shape.len()).sum();
    let name_bytes: usize = m.tensors.keys().chain(m.norms.keys()).map(String::len).sum();
    let block_bytes = source_norms::block_element_bytes();
    let fields = m.schema.len() + config.len() + name_bytes + shape_slots * size_of::<usize>()
        + gamma_lanes * size_of::<i64>() + blocks * block_bytes;
    assert_eq!((typed.tensor_entries, typed.norm_entries), (290, 96));
    assert_eq!(typed.field_bytes, fields);
    assert_eq!(typed.total_bytes().unwrap(),
        size_of::<Manifest>() + fields + 290 * tensor_nodes + 96 * norm_nodes);
    assert!(typed.total_bytes().unwrap() < (2 << 20), "{typed:?}");
    assert_eq!((backing.quote.tensors, backing.quote.norms), (typed.tensor_entries, typed.norm_entries));
    let element_bytes = [size_of::<u8>(), size_of::<usize>(), size_of::<i64>(), block_bytes]
        .into_iter().max().unwrap();
    assert_eq!(backing.quote.backing_bytes, backing.quote.tensors * tensor_nodes + backing.quote.norms * norm_nodes
        + backing.quote.counts.decoded_string_bytes + counts.spans * element_bytes);
    assert!(backing.quote.backing_bytes >= typed.total_bytes().unwrap() - size_of::<Manifest>());
    // The actual source-entry DTO quote multiplies the largest typed node by
    // EVERY JSON span. Even before decoded text and the inline DTO, it exceeds
    // an empty worker allocation root. The worker witness above hits this gate
    // with the actual SourcePlan and Manifest owners live.
    assert!(counts.spans * tensor_nodes.max(norm_nodes)
        > pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES);

    // Capacity is FIRST for the complete recipe, before numeric_work and before
    // the worker's Binding adapter. Do not label it NumberWorkLimit instead.
    let root = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let root_baseline = root.budget().used_bytes();
    let original = root.charge_external(raw.capacity()).unwrap().try_build(|_| Ok(raw)).unwrap();
    let legacy_bootstrap = json::bootstrap_bytes().unwrap();
    let working = root.charge_external(legacy_bootstrap).unwrap();
    let fresh = json::compare_fresh_small_map_quote_for_test(&original, &working, limits).unwrap();
    assert_eq!(fresh.counts.spans, counts.spans);
    assert_eq!(fresh.counts.map_entries, counts.map_entries);
    assert_eq!(fresh.counts.numbers, counts.numbers);
    assert_eq!(fresh.counts.number_bytes, counts.number_bytes);
    assert_eq!(fresh.saved_tree_nodes, small_members);
    assert_eq!(fresh.legacy_payload - fresh.fresh_payload, small_members * tree);
    assert!(fresh.legacy_payload > limits.max_payload_bytes);
    assert!(fresh.fresh_payload <= limits.max_payload_bytes, "{fresh:?}");
    assert_eq!(fresh.fresh_capacity_then_numeric, Err(json::Error::NumberWorkLimit));
    // This quote-only comparison does not run the retained-Value census,
    // prepay aggregate work, or admit the worker's typed Manifest.
    let bounded_integer_work = 6 * counts.number_bytes as u128 + 4 * counts.numbers as u128;
    assert!(bounded_integer_work <= limits.max_number_work);
    assert_eq!(fresh.bounded_integer_numbers, counts.numbers);
    assert_eq!(fresh.fresh_capacity_then_bounded_integer_numeric, Ok(bounded_integer_work));
    assert_eq!(refusal(original, working, limits), json::Error::Capacity);
    assert_eq!(root.budget().used_bytes(), root_baseline);

    // Keep the older paired witness as a sequential parity baseline. Its
    // observer work is not included in its retained quote.
    let raw = emitted(&Wire { manifest: &m, program: m.program });
    let ptr = raw.as_ptr();
    let original = root.charge_external(raw.capacity()).unwrap().try_build(|_| Ok(raw)).unwrap();
    let working = root.charge_external(legacy_bootstrap).unwrap();
    let imported = json::construct_paired_candidates_for_test(original, working, limits).unwrap();
    assert_eq!(imported.payload().raw().as_ptr(), ptr);
    assert_eq!(imported.payload().raw(), serde_raw.as_slice());
    assert_eq!(imported.payload().value(), &value);
    let witness_counts = imported.payload().counts();
    assert_eq!(witness_counts, fresh.counts);
    let witness_bound = imported.payload().traversal_payload_bound().unwrap();
    let witness_quote = imported.payload().resources();
    assert_eq!(witness_quote.required_working_payload, fresh.fresh_payload);
    let live_dto_node_floor = counts.spans * tensor_nodes.max(norm_nodes);
    assert!(root.charge_external(live_dto_node_floor).is_err());
    drop(imported);
    assert_eq!(root.budget().used_bytes(), root_baseline);

    // Select the locally metered construction explicitly with its own bootstrap
    // on the same root. No fallback, relaxed caps, or typed Manifest admission.
    let original = crate::original_source::acquire_raw(&root, &serde_raw).unwrap();
    let ptr = original.payload().as_ptr();
    let incoming_bytes = original.charged_bytes();
    let local_bootstrap = json::local_bootstrap_bytes().unwrap();
    assert!(local_bootstrap > legacy_bootstrap);
    let working = root.charge_external(local_bootstrap).unwrap();
    assert!(working.is_for(original.budget()));
    let local = match json::construct_locally_metered_candidates_for_test(original, working, limits) {
        Ok(local) => local,
        Err(error) => {
            assert_eq!(root.budget().used_bytes(), root_baseline);
            panic!("locally metered Qwen 4+2 candidate refused original worker limits: {error:?}");
        }
    };
    let payload = local.payload();
    assert!(std::ptr::eq(local.budget(), root.budget()));
    assert!(std::ptr::eq(payload.budget(), root.budget()));
    assert_eq!(payload.raw().as_ptr(), ptr);
    assert_eq!(payload.raw(), serde_raw.as_slice());
    assert_eq!(payload.value(), &value);
    let actual = payload.counts();
    assert_eq!(backing.quote.counts, actual, "worker quote must use admitted C9 counts for these bytes");
    assert_eq!(combined.replay_payload, ChargedWitness::payload_bytes(payload).unwrap());
    assert_eq!(actual.spans, witness_counts.spans);
    assert_eq!(actual.objects, witness_counts.objects);
    assert_eq!(actual.array_children, witness_counts.array_children);
    assert_eq!(actual.map_entries, witness_counts.map_entries);
    assert_eq!(actual.decoded_string_bytes, witness_counts.decoded_string_bytes);
    assert_eq!(actual.largest_string, witness_counts.largest_string);
    assert_eq!(actual.depth, witness_counts.depth);
    assert_eq!(actual.numbers, witness_counts.numbers);
    assert_eq!(actual.number_bytes, witness_counts.number_bytes);

    // Both constructions passed the same retained-Value census. Its traversal
    // bound and work allowance are invariant; the fresh-map saving is only in
    // the construction quote, not a repricing of retained Value backing.
    let quote = payload.resources();
    assert_eq!(payload.traversal_payload_bound().unwrap(), witness_bound);
    assert_eq!(quote.work.census, witness_quote.work.census);
    assert_eq!(quote.work.numeric, bounded_integer_work);
    assert_eq!(quote.work.numeric, witness_quote.work.numeric);
    let scan_extra = 2 * actual.objects as u128 + 8 * actual.numbers as u128
        + 2 * actual.number_bytes as u128;
    assert_eq!(quote.work.quotation, witness_quote.work.quotation + scan_extra + 8);
    assert_eq!(quote.work.construction,
        witness_quote.work.construction + scan_extra + 24 + 4 * actual.numbers as u128);
    assert_eq!(quote.work.total,
        quote.work.quotation + quote.work.construction + quote.work.numeric + quote.work.census);
    assert!(quote.work.total <= limits.max_work);
    assert_eq!(quote.required_working_payload,
        witness_quote.required_working_payload + (local_bootstrap - legacy_bootstrap));
    assert!(quote.required_working_payload <= limits.max_payload_bytes);
    assert_eq!(quote.incoming_owner_bytes, incoming_bytes);
    assert_eq!(quote.working_charge_bytes, local.charged_bytes());
    assert_eq!(quote.original_owners_peak_bytes, incoming_bytes + local.charged_bytes());
    assert_eq!(live.bootstrap_payload, local_bootstrap);
    assert_eq!(live.raw_bytes, incoming_bytes);
    assert_eq!(live.working_bytes, local.charged_bytes());
    assert_eq!(live.resources, quote);
    assert_eq!(root.budget().used_bytes(), root_baseline + quote.original_owners_peak_bytes);
    assert!(root.charge_external(live_dto_node_floor).is_err());
    source_norms::wire_tests::assert_indexed_qwen_4_plus_2_records(payload, limits, &m);
    // Independent semantic check of the actual owned Manifest. Its allocation
    // is not covered by the temporary index charges or the C9 reservation.
    let decoded = source_norms::wire_tests::decode_indexed_manifest(payload, limits).unwrap();
    assert_eq!(serde_json::to_vec(&decoded).unwrap(), serde_raw);
    assert_eq!(root.budget().used_bytes(), root_baseline + quote.original_owners_peak_bytes);
    drop(decoded);
    assert_eq!(payload.resources(), quote);
    assert_eq!(root.budget().used_bytes(), root_baseline + quote.original_owners_peak_bytes);
    eprintln!("Qwen 4+2 locally metered C9: raw_bytes={}, bootstrap_bytes={local_bootstrap}, \
        retained_traversal_bound={witness_bound}, root_baseline={root_baseline}, {quote:?}",
        serde_raw.len());

    // Price the worker's borrowed-input entry with admitted server/config
    // siblings. Compare policy remaining work without constructing a source.
    let import_sibling = |raw: &[u8]| {
        let original = crate::original_source::acquire_raw(&root, raw).unwrap();
        let working = root.charge_external(legacy_bootstrap).unwrap();
        json::quote(original, working, limits).unwrap().construct().unwrap()
    };
    let server = import_sibling(&experiment);
    let configuration = import_sibling(config.as_slice());
    let policy = |manifest: &OwnedCharged<json::ImportedValue>| crate::replicated_decoder::source_policy::admitted_choice(
        &server, &configuration, Some(manifest),
        pllm_models::DecoderWorkload { batch: 1, max_input_tokens: 4, max_new_tokens: 2 },
    ).unwrap();
    let (prior_limits, prior_storage) = policy(&local);
    drop(local);
    let sibling_floor = root_baseline + server.charged_bytes()
        + server.payload().raw_owner().charged_bytes() + configuration.charged_bytes()
        + configuration.payload().raw_owner().charged_bytes();
    assert_eq!(root.budget().used_bytes(), sibling_floor);

    let added = 292 + 2 * serde_raw.len() as u128;
    let mut expected = quote;
    expected.work.quotation += added;
    expected.work.total += added;
    assert!(expected.work.total <= limits.max_work);
    let factories = crate::plan_input::allocation_factories_for_test();
    let copies = crate::original_source::raw_copy_snapshot_for_test().0;
    let short = json::Limits { max_work: expected.work.total - 1, ..limits };
    assert_eq!(json::construct_locally_metered_borrowed(&root, &serde_raw, short).err(),
        Some(json::MeteredBorrowedError::C9(json::Error::WorkLimit)));
    assert_eq!(crate::original_source::raw_copy_snapshot_for_test().0, copies + 1);
    assert_eq!(crate::plan_input::allocation_factories_for_test(), factories);
    assert_eq!(root.budget().used_bytes(), sibling_floor);

    let exact = json::Limits { max_work: expected.work.total, ..limits };
    let prepaid = json::construct_locally_metered_borrowed(&root, &serde_raw, exact).unwrap();
    let payload = prepaid.payload();
    assert!(std::ptr::eq(prepaid.budget(), root.budget()));
    assert!(std::ptr::eq(payload.budget(), root.budget()));
    assert_eq!(crate::original_source::raw_copy_snapshot_for_test(),
        (copies + 2, payload.raw().as_ptr() as usize));
    assert_eq!(payload.raw(), serde_raw.as_slice());
    assert_eq!(payload.value(), &value);
    assert_eq!(payload.counts(), actual);
    assert_eq!(payload.traversal_payload_bound().unwrap(), witness_bound);
    assert_eq!(payload.resources(), expected);
    assert_eq!(root.budget().used_bytes(), sibling_floor + expected.original_owners_peak_bytes);
    let (next_limits, next_storage) = policy(&prepaid);
    assert_eq!(next_storage, prior_storage);
    assert_eq!(prior_limits.max_work - next_limits.max_work, u64::try_from(added).unwrap());
    eprintln!("Qwen 4+2 worker borrowed C9: added={added}, total={}, sibling_floor={sibling_floor}",
        expected.work.total);
    drop(prepaid);
    assert_eq!(root.budget().used_bytes(), sibling_floor);
    drop(configuration);
    drop(server);
    assert_eq!(root.budget().used_bytes(), root_baseline);

    // Isolate only the unavoidable leaves under IDENTICAL limits. This smaller
    // ordinary JSON array fits earlier gates, but the REAL parser still refuses
    // numeric work. No relaxed caps, fabricated counts or alternate parser.
    let raw = serde_json::to_vec(&vec![0u8; leaves]).unwrap();
    let original = root.charge_external(raw.capacity()).unwrap().try_build(|_| Ok(raw)).unwrap();
    let working = root.charge_external(legacy_bootstrap).unwrap();
    assert_eq!(refusal(original, working, limits), json::Error::NumberWorkLimit);
    assert_eq!(root.budget().used_bytes(), root_baseline);
}
