//! Test-only typed-record pilot. Quotes logical retained output, not witness
//! replay/key work, scratch, or input custody. Not a Manifest decoder.

use super::{Block, BlockNorms};
use crate::plan_input::json::{self, exact_wide_tests::{Selected, SelectedArray, Witness}, ImportedValue};
use crate::replicated_decoder::program::SourceTensor as ProductionSourceTensor;
use pllm_core::exact_buffer::ExactBuffer;
use pllm_garble::shared_allocation::{Error as NativeError, OwnedCharged, OwnedExternalCharge};
use serde::de::{DeserializeSeed, Error as _, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};
use std::{cell::Cell, fmt, marker::PhantomData, mem::size_of};

#[path = "source_norms_manifest_wire_tests.rs"]
mod manifest_wire;
pub(in crate::replicated_decoder) use manifest_wire::decode_indexed_manifest;

// Mirror only the outer wire fields, leaving the production declaration and
// derive intact. Remote derive constructs BlockNorms directly and uses the
// original private Block's Deserialize for each element.
#[derive(Deserialize)]
#[serde(remote = "BlockNorms", rename = "BlockNorms", deny_unknown_fields)]
struct BlockNormsWire {
    rows: usize,
    columns: usize,
    block_rows: usize,
    #[serde(deserialize_with = "deserialize_exact_vec")]
    blocks: Vec<Block>,
}

fn decode_record(value: &Value) -> serde_json::Result<BlockNorms> {
    BlockNormsWire::deserialize(value)
}

// The qualified input is a borrowed serde_json::Value array: its SeqAccess
// reports the remaining slice length. Do not treat arbitrary deserializers'
// hints as allocation authority.
fn deserialize_exact_vec<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    deserializer.deserialize_seq(ExactVecVisitor(PhantomData))
}

struct ExactVecVisitor<T>(PhantomData<T>);

thread_local! {
    // ManifestWire.config is the only u8 lane of this test-only visitor.
    static EXACT_BYTE_VEC_FACTORY_CALLS: Cell<usize> = const { Cell::new(0) };
}

fn exact_byte_vec_factory_calls() -> usize {
    EXACT_BYTE_VEC_FACTORY_CALLS.with(Cell::get)
}

impl<'de, T: Deserialize<'de>> Visitor<'de> for ExactVecVisitor<T> {
    type Value = Vec<T>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a sequence")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
        let len = seq
            .size_hint()
            .ok_or_else(|| A::Error::custom("missing exact sequence length"))?;
        let backing = ExactBuffer::new(len);
        // Observe factory calls, including the empty case, before any element
        // seed runs. This is not an allocation count.
        if std::any::type_name::<T>() == std::any::type_name::<u8>() {
            EXACT_BYTE_VEC_FACTORY_CALLS.with(|calls| calls.set(calls.get() + 1));
        }
        let mut owner = backing
            .map_err(|err| A::Error::custom(format_args!("exact sequence backing: {err:?}")))?;
        for index in 0..len {
            let element = seq
                .next_element::<T>()?
                .ok_or_else(|| A::Error::invalid_length(index, &self))?;
            owner
                .push(element)
                .map_err(|_| A::Error::custom("exact sequence backing is full"))?;
        }
        // Probe for excess without decoding another T. Errors drop the prefix;
        // success transfers the same backing into Vec, with no growth or copy.
        if seq.next_element::<IgnoredAny>()?.is_some() {
            return Err(A::Error::custom("sequence exceeds exact length"));
        }
        Ok(owner.into_initialized_vec())
    }
}

struct Gamma(Vec<i64>);

impl<'de> Deserialize<'de> for Gamma {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        deserialize_exact_vec(de).map(Self)
    }
}

// Keep Option's native missing-map and positional behavior. Using a
// deserialize_with + default on public_q18 would also default a missing
// positional slot that the production derive treats as required.
// Serde uses the Rust type name, not `rename`, in positional length errors.
#[derive(Deserialize)]
#[serde(rename = "SourceTensor", deny_unknown_fields)]
struct SourceTensor {
    #[serde(deserialize_with = "deserialize_exact_vec")]
    shape: Vec<usize>,
    lower: i64,
    upper: i64,
    public_q18: Option<Gamma>,
    digest: [u8; 32],
    #[serde(default)]
    row_l1: Option<u64>,
    #[serde(default)]
    row_squared_norm: Option<u128>,
    #[serde(default)]
    row_l1_squared_sum: Option<u128>,
}

impl From<SourceTensor> for ProductionSourceTensor {
    fn from(wire: SourceTensor) -> Self {
        Self {
            shape: wire.shape,
            lower: wire.lower,
            upper: wire.upper,
            public_q18: wire.public_q18.map(|gamma| gamma.0),
            digest: wire.digest,
            row_l1: wire.row_l1,
            row_squared_norm: wire.row_squared_norm,
            row_l1_squared_sum: wire.row_l1_squared_sum,
        }
    }
}

fn field<'a>(record: &'a Value, name: &str, index: usize) -> Option<&'a Value> {
    if record.is_array() { record.get(index) } else { record.get(name) }
}

#[derive(Clone, Copy)]
enum Lane {
    Tensor,
    Norms,
    Blocks,
    Block,
    Wide,
}

const TENSOR_SLOTS: [&str; 2] = ["row_squared_norm", "row_l1_squared_sum"];
const NORMS_SLOTS: [&str; 1] = ["blocks"];
const BLOCK_SLOTS: [&str; 3] = ["maximum_row_l1", "maximum_column_l1", "frobenius_squared"];

impl Lane {
    fn index(self, index: usize) -> Option<Self> {
        match (self, index) {
            (Self::Tensor, 6 | 7) | (Self::Block, 0..=2) => Some(Self::Wide),
            (Self::Norms, 3) => Some(Self::Blocks),
            (Self::Blocks, _) => Some(Self::Block),
            _ => None,
        }
    }

    fn member(self, name: &str) -> Option<(Self, usize)> {
        let (lane, names): (_, &[_]) = match self {
            Self::Tensor => (Self::Wide, &TENSOR_SLOTS),
            Self::Norms => (Self::Blocks, &NORMS_SLOTS),
            Self::Block => (Self::Wide, &BLOCK_SLOTS),
            _ => return None,
        };
        names.iter().position(|slot| *slot == name).map(|index| (lane, index))
    }

    fn members<'de>(self, record: Selected<'de>) -> Result<[Option<Selected<'de>>; 3], json::Error> {
        Ok(match self {
            Self::Tensor => {
                let ([a, b], _) = record.members(TENSOR_SLOTS)?;
                [a, b, None]
            }
            Self::Norms => {
                let ([blocks], _) = record.members(NORMS_SLOTS)?;
                [blocks, None, None]
            }
            Self::Block => record.members(BLOCK_SLOTS)?.0,
            _ => return Err(json::Error::Schema),
        })
    }
}

// Only marked paths receive this shim. The underlying borrowed access drives
// keys, seeds, hints, and end checks. Shadow reads supply independent retained
// addresses for the identity check, never values to decode instead of Serde.
#[derive(Clone, Copy)]
struct Focus<'a, 'de> {
    selected: Selected<'de>,
    value: &'de Value,
    lane: Lane,
    block_advances: &'a Cell<usize>,
}

impl<'a, 'de> Focus<'a, 'de> {
    fn child(self, lane: Lane, selected: Selected<'de>, value: &'de Value) -> Self {
        Self { lane, selected, value, ..self }
    }
}

struct Routed<'a, 'de, D>(Focus<'a, 'de>, D);

impl<'de, D: Deserializer<'de>> Deserializer<'de> for Routed<'_, 'de, D> {
    type Error = D::Error;

    fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Result<V::Value, D::Error> {
        Err(D::Error::custom("unexpected typed-record pilot dispatch"))
    }

    fn deserialize_struct<V: Visitor<'de>>(self, name: &'static str, fields: &'static [&'static str], visitor: V) -> Result<V::Value, D::Error> {
        self.1.deserialize_struct(name, fields, RouteVisitor(self.0, visitor))
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.1.deserialize_seq(RouteVisitor(self.0, visitor))
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.1.deserialize_option(RouteVisitor(self.0, visitor))
    }

    fn deserialize_u128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        let Focus { selected, value, lane, .. } = self.0;
        if !matches!(lane, Lane::Wide) {
            return Err(D::Error::custom("unexpected typed-record wide lane"));
        }
        let leaf = selected.leaf().map_err(|_| D::Error::custom("wide witness path mismatch"))?;
        if !std::ptr::eq(leaf.value(), value) {
            return Err(D::Error::custom("wide witness leaf identity mismatch"));
        }
        match leaf.u128() {
            Ok(integer) => visitor.visit_u128(integer),
            Err(json::Error::Overflow) => Err(D::Error::custom("wide witness u128 overflow")),
            Err(_) => match u128::deserialize(self.1) {
                // Preserve borrowed serde's type error, but never accept a
                // value that has no exact unsigned token in the original.
                Err(err) => Err(err),
                Ok(_) => Err(D::Error::custom("expected exact unsigned integer token")),
            },
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
        unit unit_struct newtype_struct tuple tuple_struct map enum identifier ignored_any
    }
}

struct RouteVisitor<'a, 'de, V>(Focus<'a, 'de>, V);

impl<'de, V: Visitor<'de>> Visitor<'de> for RouteVisitor<'_, 'de, V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { self.1.expecting(f) }

    fn visit_map<A: MapAccess<'de>>(self, access: A) -> Result<Self::Value, A::Error> {
        let keys = self.0.value.as_object().ok_or_else(|| A::Error::custom("pilot map mismatch"))?.iter();
        self.1.visit_map(RouteMap { focus: self.0, access, keys, next: None, slots: None })
    }

    fn visit_seq<A: SeqAccess<'de>>(self, access: A) -> Result<Self::Value, A::Error> {
        let values = self.0.value.as_array().ok_or_else(|| A::Error::custom("pilot sequence mismatch"))?;
        let selected = self.0.selected.array().map_err(|_| A::Error::custom("wide witness path mismatch"))?;
        self.1.visit_seq(RouteSeq { focus: self.0, access, selected, values: values.iter().enumerate() })
    }

    fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> { self.1.visit_none() }

    fn visit_some<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        self.1.visit_some(Routed(self.0, de))
    }
}

struct RouteSeed<'a, 'de, S>(Focus<'a, 'de>, S);

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for RouteSeed<'_, 'de, S> {
    type Value = S::Value;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        self.1.deserialize(Routed(self.0, de))
    }
}

struct RouteMap<'a, 'de, A> {
    focus: Focus<'a, 'de>,
    access: A,
    keys: serde_json::map::Iter<'de>,
    next: Option<(Lane, usize, &'de Value)>,
    slots: Option<[Option<Selected<'de>>; 3]>,
}

impl<'de, A: MapAccess<'de>> MapAccess<'de> for RouteMap<'_, 'de, A> {
    type Error = A::Error;

    fn next_key_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<Option<S::Value>, A::Error> {
        let key = self.access.next_key_seed(seed)?;
        self.next = if key.is_some() {
            let (name, value) = self.keys.next().ok_or_else(|| A::Error::custom("pilot map cursor mismatch"))?;
            self.focus.lane.member(name).map(|(lane, slot)| (lane, slot, value))
        } else { None };
        Ok(key)
    }

    fn next_value_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<S::Value, A::Error> {
        match self.next.take() {
            Some((lane, slot, value)) => {
                // Resolve raw direct slots only when Serde requests a routed
                // value. Do not parse/validate any of those tokens here.
                let slots = match self.slots {
                    Some(slots) => slots,
                    None => {
                        let slots = self.focus.lane.members(self.focus.selected)
                            .map_err(|_| A::Error::custom("wide witness path mismatch"))?;
                        self.slots = Some(slots);
                        slots
                    }
                };
                let selected = slots[slot].ok_or_else(|| A::Error::custom("wide witness leaf missing"))?;
                self.access.next_value_seed(RouteSeed(self.focus.child(lane, selected, value), seed))
            }
            None => self.access.next_value_seed(seed),
        }
    }

    fn size_hint(&self) -> Option<usize> { self.access.size_hint() }
}

struct RouteSeq<'a, 'de, A> {
    focus: Focus<'a, 'de>,
    access: A,
    selected: SelectedArray<'de>,
    values: std::iter::Enumerate<std::slice::Iter<'de, Value>>,
}

impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for RouteSeq<'_, 'de, A> {
    type Error = A::Error;

    fn next_element_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<Option<S::Value>, A::Error> {
        self.access.next_element_seed(RouteElement {
            focus: self.focus, selected: &mut self.selected, values: &mut self.values, seed,
        })
    }

    fn size_hint(&self) -> Option<usize> { self.access.size_hint() }
}

struct RouteElement<'s, 'a, 'de, S> {
    focus: Focus<'a, 'de>,
    selected: &'s mut SelectedArray<'de>,
    values: &'s mut std::iter::Enumerate<std::slice::Iter<'de, Value>>,
    seed: S,
}

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for RouteElement<'_, '_, 'de, S> {
    type Value = S::Value;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        // Serde actually requested an element, so advance exactly once. The
        // end probe never calls this seed on the qualified borrowed Value.
        let (index, value) = self.values.next().ok_or_else(|| D::Error::custom("pilot sequence cursor mismatch"))?;
        let selected = self.selected.advance().map_err(|_| D::Error::custom("wide witness path mismatch"))?
            .ok_or_else(|| D::Error::custom("wide witness leaf missing"))?;
        if matches!(self.focus.lane, Lane::Blocks) {
            let advances = self.focus.block_advances;
            advances.set(advances.get().checked_add(1)
                .ok_or_else(|| D::Error::custom("pilot block advance count overflow"))?);
        }
        match self.focus.lane.index(index) {
            Some(lane) => RouteSeed(self.focus.child(lane, selected, value), self.seed).deserialize(de),
            None => self.seed.deserialize(de),
        }
    }
}

fn record_maps<'w>(root: Selected<'w>) -> Result<[Option<Selected<'w>>; 2], json::Error> {
    if !root.value().is_array() {
        return Ok(root.members(["tensors", "norms"])?.0);
    }
    let mut cursor = root.array()?;
    for _ in 0..9 {
        if cursor.advance()?.is_none() {
            return Ok([None, None]);
        }
    }
    Ok([cursor.advance()?, cursor.advance()?])
}

fn select_record<'w>(map: Option<Selected<'w>>, name: &str) -> serde_json::Result<Selected<'w>> {
    let map = map.ok_or_else(|| serde_json::Error::custom("wide witness leaf missing"))?;
    let ([record], _) = map.members([name])
        .map_err(|_| serde_json::Error::custom("wide witness path mismatch"))?;
    record.ok_or_else(|| serde_json::Error::custom("wide witness leaf missing"))
}

fn route_record<'a, 'de>(
    selected: Selected<'de>, value: &'de Value, lane: Lane, block_advances: &'a Cell<usize>,
) -> serde_json::Result<Routed<'a, 'de, &'de Value>> {
    record_focus::<serde_json::Error>(selected, value, lane, block_advances)
        .map(|focus| Routed(focus, value))
}

fn record_focus<'a, 'de, E: serde::de::Error>(
    selected: Selected<'de>, value: &'de Value, lane: Lane, block_advances: &'a Cell<usize>,
) -> Result<Focus<'a, 'de>, E> {
    // Optional wide fields and empty blocks may never reach the leaf hook.
    if !std::ptr::eq(selected.value(), value) {
        return Err(E::custom("wide witness record identity mismatch"));
    }
    Ok(Focus { selected, value, lane, block_advances })
}

fn decode_tensor<'de>(selected: Selected<'de>, value: &'de Value, block_advances: &Cell<usize>)
    -> serde_json::Result<ProductionSourceTensor>
{
    SourceTensor::deserialize(route_record(selected, value, Lane::Tensor, block_advances)?).map(Into::into)
}

fn decode_norms<'de>(selected: Selected<'de>, value: &'de Value, block_advances: &Cell<usize>)
    -> serde_json::Result<BlockNorms>
{
    BlockNormsWire::deserialize(route_record(selected, value, Lane::Norms, block_advances)?)
}

struct RecordPair {
    tensor: ProductionSourceTensor,
    norms: BlockNorms,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Extents {
    shape: usize,
    gamma: usize,
    blocks: usize,
}

impl Extents {
    fn bytes(self) -> Option<usize> {
        size_of::<RecordPair>()
            .checked_add(self.shape.checked_mul(size_of::<usize>())?)?
            .checked_add(self.gamma.checked_mul(size_of::<i64>())?)?
            .checked_add(self.blocks.checked_mul(size_of::<Block>())?)
    }
}

impl RecordPair {
    fn capacities(&self) -> Extents {
        Extents {
            shape: self.tensor.shape.capacity(),
            gamma: self.tensor.public_q18.as_ref().map_or(0, Vec::capacity),
            blocks: self.norms.blocks.capacity(),
        }
    }
}

#[derive(Debug)]
enum PilotError {
    Selection,
    Overflow,
    ForeignCharge,
    ShortCharge,
    Witness(json::Error),
    Native(NativeError),
    Wire(serde_json::Error),
}

struct PairQuote<'a> {
    owner: &'a OwnedCharged<ImportedValue>,
    name: &'a str,
    tensor: &'a Value,
    norms: &'a Value,
    extents: Extents,
    bytes: usize,
}

impl<'a> PairQuote<'a> {
    fn select(owner: &'a OwnedCharged<ImportedValue>, name: &'a str) -> Result<Self, PilotError> {
        let root = owner.payload().value();
        let select = |member, index| {
            field(root, member, index).and_then(|map| map.get(name)).ok_or(PilotError::Selection)
        };
        let tensor = select("tensors", 9)?;
        let norms = select("norms", 10)?;
        // Missing/wrong-type vector slots cannot allocate on borrowed serde's
        // path. Quote zero for them, leaving refusal/default to the derive at
        // the normal point in traversal rather than rejecting here.
        let len = |value: Option<&Value>| value.and_then(Value::as_array).map_or(0, Vec::len);
        let extents = Extents {
            shape: len(field(tensor, "shape", 0)),
            gamma: len(field(tensor, "public_q18", 3)),
            blocks: len(field(norms, "blocks", 3)),
        };
        Ok(Self {
            owner, name, tensor, norms, extents,
            bytes: extents.bytes().ok_or(PilotError::Overflow)?,
        })
    }

    fn decode(&self, witness: &Witness<'_>) -> serde_json::Result<RecordPair> {
        let maps = record_maps(witness.root())
            .map_err(|_| serde_json::Error::custom("wide witness path mismatch"))?;
        let block_advances = Cell::new(0);
        Ok(RecordPair {
            tensor: decode_tensor(select_record(maps[0], self.name)?, self.tensor, &block_advances)?,
            norms: decode_norms(select_record(maps[1], self.name)?, self.norms, &block_advances)?,
        })
    }

    fn build(
        self,
        charge: OwnedExternalCharge,
        limits: json::Limits,
        factory_live: &Cell<Option<usize>>,
    ) -> Result<OwnedCharged<RecordPair>, PilotError> {
        if !charge.is_for(self.owner.budget()) {
            return Err(PilotError::ForeignCharge);
        }
        if charge.payload_bytes() < self.bytes {
            return Err(PilotError::ShortCharge);
        }
        let witness = Witness::new(self.owner.payload(), limits).map_err(PilotError::Witness)?;
        let mut wire_error = None;
        let result = charge.try_build(|budget| {
            factory_live.set(Some(budget.used_bytes()));
            self.decode(&witness).map_err(|error| {
                wire_error = Some(error);
                NativeError::Resource
            })
        });
        result.map_err(|native| wire_error.map_or(PilotError::Native(native), PilotError::Wire))
    }
}

use crate::replicated_decoder::Manifest;
use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

const NAME: &str = "weight";
const WIDE: u128 = u64::MAX as u128 + 1;
const OVERFLOW: &str = "340282366920938463463374607431768211456";

fn limits() -> json::Limits {
    crate::original_source::byte_ingress_json_limits(1 << 20)
}

fn import(root: &OwnedBudget, raw: &str) -> OwnedCharged<ImportedValue> {
    let incoming = root.charge_external(raw.len()).unwrap()
        .try_build(|_| Ok(raw.as_bytes().to_vec())).unwrap();
    let working = root.charge_external(json::bootstrap_bytes().unwrap()).unwrap();
    json::quote(incoming, working, limits()).unwrap().construct().unwrap()
}

fn wire(tensor: &str, norms: &str, positional: bool) -> String {
    let digest = serde_json::to_string(&[0_u8; 32]).unwrap();
    let schema = "pllm.replicated-decoder.manifest.v1";
    let tensors = format!(r#"{{"{NAME}":{tensor}}}"#);
    let norms = format!(r#"{{"{NAME}":{norms}}}"#);
    if positional {
        // Only selection is positional at this level; other slots deliberately
        // invalid. Success here grants no authority over whole-Manifest serde.
        format!(r#"[null,null,null,null,null,null,null,null,null,{tensors},{norms}]"#)
    } else {
        format!(r#"{{"schema":"{schema}","config":[],"rows":6,"outputs":1,"source":{digest},"composition":{digest},"session":{digest},"tensors":{tensors},"norms":{norms},"program":{digest}}}"#)
    }
}

fn good_records(positional: bool) -> (String, String) {
    let adjacent = WIDE + 1;
    let max = u128::MAX;
    let digest = serde_json::to_string(&[0_u8; 32]).unwrap();
    if positional {
        (
            format!("[[6,1],-3,3,[-3,2,1],{digest},3,{WIDE},{adjacent}]"),
            format!("[6,1,2,[[{adjacent},{max},{WIDE}],[3,5,13],[4,5,17],[6,7,37]]]"),
        )
    } else {
        (
            format!(r#"{{"shape":[6,1],"lower":-3,"upper":3,"public_q18":[-3,2,1],"digest":{digest},"row_l1":3,"row_squared_norm":{WIDE},"row_l1_squared_sum":{adjacent}}}"#),
            format!(r#"{{"rows":6,"columns":1,"block_rows":2,"blocks":[{{"maximum_row_l1":{adjacent},"maximum_column_l1":{max},"frobenius_squared":{WIDE}}},{{"maximum_row_l1":3,"maximum_column_l1":5,"frobenius_squared":13}},{{"maximum_row_l1":4,"maximum_column_l1":5,"frobenius_squared":17}},{{"maximum_row_l1":6,"maximum_column_l1":7,"frobenius_squared":37}}]}}"#),
        )
    }
}

fn escaped_duplicates(raw: &str) -> String {
    let mut raw = raw.replace(
        r#""tensors":{"weight":"#,
        r#""tensors":{"gone":{},"weight":null},"\u0074ensors":{"weight":{"gone":7},"\u0077eight":"#,
    ).replace(
        r#""norms":{"weight":"#,
        r#""norms":{"gone":{},"weight":null},"\u006eorms":{"weight":{"gone":9},"\u0077eight":"#,
    );
    for name in ["row_squared_norm", "row_l1_squared_sum", "maximum_row_l1", "maximum_column_l1", "frobenius_squared"] {
        let escaped = format!("\\u{:04x}{}", name.as_bytes()[0], &name[1..]);
        raw = raw.replacen(&format!(r#""{name}":"#), &format!(r#""{name}":0,"{escaped}":"#), 1);
    }
    raw
}

/// Exercise only typed record routing on the already imported Qwen 4+2 Wire.
/// The index backing is charged; harness replay, key decoding and typed output
/// temporaries are not. Nothing here funds or admits a typed worker Manifest.
pub(in crate::replicated_decoder) fn assert_indexed_qwen_4_plus_2_records(
    imported: &ImportedValue, limits: json::Limits, original: &Manifest,
) {
    let budget = imported.budget();
    let baseline = budget.used_bytes();
    let witness = Witness::new(imported, limits).unwrap();
    let [tensors, norms] = record_maps(witness.root()).unwrap().map(Option::unwrap);
    assert_eq!(budget.used_bytes(), baseline);
    let advances = Cell::new(0);

    let mut tensor_count = 0_usize;
    {
        let scratch = budget.charge_external(tensors.index_payload_bytes().unwrap()).unwrap();
        let live = baseline.checked_add(scratch.charged_bytes()).unwrap();
        assert!(live > baseline);
        let index = tensors.index(scratch).unwrap();
        assert_eq!(budget.used_bytes(), live);
        assert_eq!(index.iter().len(), original.tensors.len());
        assert_eq!(index.scan().visits, 290);
        for ((key, record), (expected_key, expected)) in index.iter().zip(&original.tensors) {
            assert_eq!(key, expected_key.as_str());
            let actual = decode_tensor(record, record.value(), &advances).unwrap();
            assert_eq!(actual.shape, expected.shape, "{key}");
            assert_eq!(actual.lower, expected.lower, "{key}");
            assert_eq!(actual.upper, expected.upper, "{key}");
            assert_eq!(actual.public_q18, expected.public_q18, "{key}");
            assert_eq!(actual.digest, expected.digest, "{key}");
            assert_eq!(actual.row_l1, expected.row_l1, "{key}");
            assert_eq!(actual.row_squared_norm, expected.row_squared_norm, "{key}");
            assert_eq!(actual.row_l1_squared_sum, expected.row_l1_squared_sum, "{key}");
            tensor_count = tensor_count.checked_add(1).unwrap();
        }
        assert_eq!(budget.used_bytes(), live);
    }
    assert_eq!(budget.used_bytes(), baseline);
    assert_eq!(advances.get(), 0);

    let mut norms_count = 0_usize;
    let mut block_count = 0_usize;
    {
        let scratch = budget.charge_external(norms.index_payload_bytes().unwrap()).unwrap();
        let live = baseline.checked_add(scratch.charged_bytes()).unwrap();
        assert!(live > baseline);
        let index = norms.index(scratch).unwrap();
        assert_eq!(budget.used_bytes(), live);
        assert_eq!(index.iter().len(), original.norms.len());
        assert_eq!(index.scan().visits, 96);
        for ((key, record), (expected_key, expected)) in index.iter().zip(&original.norms) {
            assert_eq!(key, expected_key.as_str());
            let before = advances.get();
            let actual = decode_norms(record, record.value(), &advances).unwrap();
            assert_eq!(&actual, expected, "{key}");
            assert_eq!(advances.get().checked_sub(before), Some(expected.blocks.len()), "{key}");
            norms_count = norms_count.checked_add(1).unwrap();
            block_count = block_count.checked_add(expected.blocks.len()).unwrap();
        }
        assert_eq!(budget.used_bytes(), live);
    }
    assert_eq!(budget.used_bytes(), baseline);
    assert_eq!((tensor_count, norms_count, block_count, advances.get()), (290, 96, 768, 768));
}

#[test]
fn indexed_batch_routes_distinct_maps_in_retained_order_and_advances_blocks_once() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let outside = root.budget().used_bytes();
    let (tensor_object, norms_object) = good_records(false);
    let (tensor_array, _) = good_records(true);
    let a_norms = format!("[2,1,1,[[{},{},3],[7,8,9]]]", WIDE + 1, WIDE);
    let tensors = format!(r#"{{"z_tensor":{tensor_array},"a_tensor":{{"obsolete":0}},"\u0061_tensor":{tensor_object}}}"#);
    let norms = format!(r#"{{"z_norm":{norms_object},"a_norm":[0,0,0,[[0,0,{OVERFLOW}]]],"\u0061_norm":{a_norms}}}"#);
    for raw in [
        format!(r#"{{"norms":{{"gone":null}},"\u006eorms":{norms},"tensors":{tensors}}}"#),
        format!(r#"[[[null]],null,null,null,null,null,null,null,null,{tensors},{norms}]"#),
    ] {
        let owner = import(&root, &raw);
        let before = owner.payload().resources();
        let baseline = owner.budget().used_bytes();
        let witness = Witness::new(owner.payload(), limits()).unwrap();
        let [tensors, norms] = record_maps(witness.root()).unwrap().map(Option::unwrap);
        let advances = Cell::new(0);

        // This fixture charges each index only. Typed temporaries use the
        // same decoders as the separately charged pair, not its reservation.
        {
            let scratch = owner.budget().charge_external(tensors.index_payload_bytes().unwrap()).unwrap();
            let held = scratch.charged_bytes();
            let index = tensors.index(scratch).unwrap();
            assert_eq!(owner.budget().used_bytes(), baseline + held);
            assert_eq!(index.scan().visits, 3);
            assert_eq!(index.iter().len(), 2);
            for (expected, (key, record)) in ["a_tensor", "z_tensor"].into_iter().zip(index.iter()) {
                assert_eq!(key, expected);
                let value = record.value();
                assert_eq!(field(value, "row_squared_norm", 6), field(value, "row_l1_squared_sum", 7));
                let tensor = decode_tensor(record, value, &advances).unwrap();
                assert_eq!(tensor.row_squared_norm, Some(WIDE));
                assert_eq!(tensor.row_l1_squared_sum, Some(WIDE + 1));
            }
            assert_eq!(advances.get(), 0);
        }
        assert_eq!(owner.budget().used_bytes(), baseline);
        {
            let scratch = owner.budget().charge_external(norms.index_payload_bytes().unwrap()).unwrap();
            let held = scratch.charged_bytes();
            let index = norms.index(scratch).unwrap();
            assert_eq!(owner.budget().used_bytes(), baseline + held);
            assert_eq!(index.scan().visits, 3);
            assert_eq!(index.iter().len(), 2);
            for ((expected, blocks, column), (key, record)) in
                [("a_norm", 2, WIDE), ("z_norm", 4, u128::MAX)].into_iter().zip(index.iter())
            {
                assert_eq!(key, expected);
                let start = advances.get();
                let norms = decode_norms(record, record.value(), &advances).unwrap();
                assert_eq!(norms.blocks.len(), blocks);
                assert_eq!(norms.blocks.capacity(), blocks);
                assert_eq!(advances.get() - start, blocks);
                assert_eq!(norms.blocks[0].maximum_row_l1, WIDE + 1);
                assert_eq!(norms.blocks[0].maximum_column_l1, column);
            }
            assert_eq!(advances.get(), 6);
        }
        assert_eq!(owner.budget().used_bytes(), baseline);
        assert_eq!(owner.payload().resources(), before);
        drop(witness);
        drop(owner);
        assert_eq!(root.budget().used_bytes(), outside);
    }
}

#[test]
fn record_identity_rejects_equal_imports_even_without_wide_hooks() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let outside = root.budget().used_bytes();
    let digest = serde_json::to_string(&[0_u8; 32]).unwrap();
    // One optional integer is absent and the other is null; neither invokes u128.
    let tensor = format!(r#"{{"lower":0,"upper":1,"shape":[],"digest":{digest},"row_l1_squared_sum":null}}"#);
    let raw = wire(&tensor, "[1,1,1,[]]", false);
    let owner = import(&root, &raw);
    let other = import(&root, &raw);
    let baseline = root.budget().used_bytes();
    assert!(std::ptr::eq(owner.budget(), other.budget()));
    assert_eq!(owner.payload().value(), other.payload().value());
    let quote = PairQuote::select(&owner, NAME).unwrap();
    let witness = Witness::new(owner.payload(), limits()).unwrap();
    let other_witness = Witness::new(other.payload(), limits()).unwrap();
    let [tensors, norms] = record_maps(witness.root()).unwrap();
    let [other_tensors, other_norms] = record_maps(other_witness.root()).unwrap();
    let advances = Cell::new(0);

    let decoded = decode_tensor(select_record(tensors, NAME).unwrap(), quote.tensor, &advances).unwrap();
    assert_eq!(decoded.row_squared_norm, None);
    assert_eq!(decoded.row_l1_squared_sum, None);
    assert!(decode_norms(select_record(norms, NAME).unwrap(), quote.norms, &advances).unwrap().blocks.is_empty());
    let error = decode_tensor(select_record(other_tensors, NAME).unwrap(), quote.tensor, &advances)
        .err().expect("accepted another import's tensor selection");
    assert_eq!(error.to_string(), "wide witness record identity mismatch");
    let error = decode_norms(select_record(other_norms, NAME).unwrap(), quote.norms, &advances)
        .err().expect("accepted another import's norms selection");
    assert_eq!(error.to_string(), "wide witness record identity mismatch");
    assert_eq!(advances.get(), 0);
    drop(decoded);
    assert_eq!(root.budget().used_bytes(), baseline);
    drop((witness, other_witness));
    drop((owner, other));
    assert_eq!(root.budget().used_bytes(), outside);
}

#[test]
fn indexed_late_norms_refusal_stops_cursor_and_retires_scratch() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let outside = root.budget().used_bytes();
    let norms = format!(r#"[4,1,1,[[1,2,3],[4,5,6],[7,8,"late"],[9,10,{OVERFLOW}]]]"#);
    let raw = wire("null", &norms, false);
    let owner = import(&root, &raw);
    let baseline = root.budget().used_bytes();
    let witness = Witness::new(owner.payload(), limits()).unwrap();
    let [_, norms] = record_maps(witness.root()).unwrap();
    let norms = norms.unwrap();
    {
        let scratch = owner.budget().charge_external(norms.index_payload_bytes().unwrap()).unwrap();
        let held = scratch.charged_bytes();
        let index = norms.index(scratch).unwrap();
        let record = index.get(NAME).unwrap();
        let expected = BlockNorms::deserialize(record.value()).unwrap_err();
        let advances = Cell::new(0);
        let error = decode_norms(record, record.value(), &advances).unwrap_err();
        assert_eq!(error.to_string(), expected.to_string());
        assert_eq!(advances.get(), 3); // Two valid blocks and the failing block, not the overflow.
        assert_eq!(root.budget().used_bytes(), baseline + held);
    }
    assert_eq!(root.budget().used_bytes(), baseline);
    drop(witness);
    drop(owner);
    assert_eq!(root.budget().used_bytes(), outside);
}

#[test]
fn charged_pair_matches_canonical_wire_survivors_and_exact_backing() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let outside = root.budget().used_bytes();
    let (tensor, norms) = good_records(false);
    let fixture: Manifest = serde_json::from_str(&wire(&tensor, &norms, false)).unwrap();
    let canonical = serde_json::to_string(&fixture).unwrap(); // Typed actual Manifest wire.
    let oracle: Manifest = serde_json::from_str(&canonical).unwrap();
    let ordinary: Value = serde_json::from_str(&canonical).unwrap();
    let tensor_value = &ordinary["tensors"][NAME];
    assert_eq!(tensor_value["row_squared_norm"], tensor_value["row_l1_squared_sum"]);
    assert_eq!(oracle.tensors[NAME].row_squared_norm, Some(WIDE));
    assert_eq!(oracle.tensors[NAME].row_l1_squared_sum, Some(WIDE + 1));
    assert_eq!(oracle.norms[NAME].blocks[0].maximum_column_l1, u128::MAX);

    let duplicates = escaped_duplicates(&canonical);
    assert_ne!(duplicates, canonical);
    let (tensor_seq, norms_seq) = good_records(true);
    for (raw, object_root) in [
        (canonical, true),
        (duplicates, true),
        (wire(&tensor_seq, &norms_seq, true), false),
        (wire(&tensor, &norms_seq, false), true),
        (wire(&tensor_seq, &norms, true), false),
    ] {
        let owner = import(&root, &raw);
        let before = owner.payload().resources();
        let baseline = root.budget().used_bytes();
        let quote = PairQuote::select(&owner, NAME).unwrap();
        // Independent backing oracle: two native shape lanes, three signed
        // coefficient lanes, four triples. Check individual capacities too.
        let bytes = size_of::<RecordPair>() + size_of::<[usize; 2]>()
            + size_of::<[i64; 3]>() + size_of::<[[u128; 3]; 4]>();
        assert_eq!(quote.bytes, bytes);
        let extents = quote.extents;
        let live = Cell::new(None);
        let output = quote.build(root.charge_external(bytes).unwrap(), limits(), &live).unwrap();
        assert!(std::ptr::eq(output.budget(), owner.budget()));
        // try_build adds its native inline wrapper increment independently.
        assert_eq!(output.charged_bytes(), bytes + size_of::<OwnedCharged<RecordPair>>());
        assert_eq!(live.get(), Some(baseline + output.charged_bytes()));
        assert_eq!(root.budget().used_bytes(), live.get().unwrap());
        let output_payload = output.payload();
        let expected = Extents { shape: 2, gamma: 3, blocks: 4 };
        assert_eq!(extents, expected);
        assert_eq!(output_payload.capacities(), expected);
        assert_eq!(output_payload.tensor.shape.len(), 2);
        assert_eq!(output_payload.tensor.public_q18.as_ref().unwrap().len(), 3);
        assert_eq!(output_payload.norms.blocks.len(), 4);
        assert_eq!(serde_json::to_vec(&output_payload.tensor).unwrap(), serde_json::to_vec(&oracle.tensors[NAME]).unwrap());
        assert_eq!(output_payload.norms, oracle.norms[NAME]);
        assert_eq!(owner.payload().resources(), before);
        assert_eq!(owner.payload().raw(), raw.as_bytes());
        if object_root && owner.payload().value()["tensors"][NAME].is_object()
            && owner.payload().value()["norms"][NAME].is_object()
        {
            assert_eq!(owner.payload().value(), &ordinary);
        }
        drop(output);
        assert_eq!(root.budget().used_bytes(), baseline);
        drop(owner);
        assert_eq!(root.budget().used_bytes(), outside);
    }
}

#[test]
fn pair_guard_and_leaf_identity_refuse_independently() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let outside = root.budget().used_bytes();
    let foreign_baseline = foreign.budget().used_bytes();
    let (tensor, norms) = good_records(false);
    let raw = wire(&tensor, &norms, false);
    let owner = import(&root, &raw);
    let other = import(&root, &raw);
    let baseline = root.budget().used_bytes();
    assert!(std::ptr::eq(owner.budget(), other.budget()));
    assert_eq!(owner.payload().value(), other.payload().value());
    // Same root, same wire and equal ordinary Value do not authorize a typed leaf.
    let quote = PairQuote::select(&owner, NAME).unwrap();
    {
        let witness = Witness::new(other.payload(), limits()).unwrap();
        let [tensor_map, _] = record_maps(witness.root()).unwrap();
        let ([tensor], _) = tensor_map.unwrap().members([NAME]).unwrap();
        let ([selected], _) = tensor.unwrap().members(["row_squared_norm"]).unwrap();
        let value = &quote.tensor["row_squared_norm"];
        let block_advances = Cell::new(0);
        let wrong_leaf = Routed(Focus {
            selected: selected.unwrap(), value, lane: Lane::Wide, block_advances: &block_advances,
        }, value);
        assert_eq!(u128::deserialize(wrong_leaf).unwrap_err().to_string(), "wide witness leaf identity mismatch");
    }

    let live = Cell::new(None);
    let short = root.charge_external(quote.bytes - 1).unwrap();
    assert!(matches!(quote.build(short, limits(), &live), Err(PilotError::ShortCharge)));
    assert_eq!(live.get(), None);
    assert_eq!(root.budget().used_bytes(), baseline);
    let quote = PairQuote::select(&owner, NAME).unwrap();
    let wrong = foreign.charge_external(quote.bytes).unwrap();
    assert!(matches!(quote.build(wrong, limits(), &live), Err(PilotError::ForeignCharge)));
    assert_eq!(live.get(), None);
    assert_eq!(root.budget().used_bytes(), baseline);
    assert_eq!(foreign.budget().used_bytes(), foreign_baseline);
    assert!(matches!(PairQuote::select(&owner, "absent"), Err(PilotError::Selection)));
    assert_eq!(Extents { shape: 0, gamma: 0, blocks: usize::MAX }.bytes(), None);
    drop((owner, other));
    assert_eq!(root.budget().used_bytes(), outside);
}

#[test]
fn pair_replay_and_native_wrapper_refuse_before_factory() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let outside = root.budget().used_bytes();
    let (tensor, norms) = good_records(false);
    let raw = wire(&tensor, &norms, false);
    let owner = import(&root, &raw);
    let baseline = root.budget().used_bytes();

    let quote = PairQuote::select(&owner, NAME).unwrap();
    let charge = root.charge_external(quote.bytes).unwrap();
    let live = Cell::new(None);
    let replay_limits = json::Limits { max_depth: 0, ..limits() };
    match quote.build(charge, replay_limits, &live) {
        Err(PilotError::Witness(cause)) => assert_eq!(cause, json::Error::DepthLimit),
        Err(other) => panic!("expected witness replay refusal: {other:?}"),
        Ok(_) => panic!("witness replay accepted a container at depth limit zero"),
    }
    assert_eq!(live.get(), None);
    assert_eq!(root.budget().used_bytes(), baseline);

    let quote = PairQuote::select(&owner, NAME).unwrap();
    let guard_bytes = size_of::<OwnedExternalCharge>();
    let inline_increment = size_of::<OwnedCharged<RecordPair>>() - guard_bytes;
    // Put the pressure in the consumed guard, not a sibling reservation.
    // Its logical payload passes preflight, but native wrapper growth is one
    // byte short, and dropping the guard must restore the input-only baseline.
    let headroom = inline_increment - 1;
    let payload = MAX_ALLOCATION_BYTES - baseline - guard_bytes - headroom;
    assert!(payload >= quote.bytes);
    let charge = root.charge_external(payload).unwrap();
    assert_eq!(root.budget().used_bytes(), MAX_ALLOCATION_BYTES - headroom);
    let live = Cell::new(None);
    match quote.build(charge, limits(), &live) {
        Err(PilotError::Native(cause)) => assert_eq!(cause, NativeError::Resource),
        Err(other) => panic!("expected native wrapper admission refusal: {other:?}"),
        Ok(_) => panic!("native wrapper admitted with one byte short"),
    }
    assert_eq!(live.get(), None);
    assert_eq!(root.budget().used_bytes(), baseline);
    drop(owner);
    assert_eq!(root.budget().used_bytes(), outside);
}

#[test]
fn charged_pair_keeps_optional_defaults_and_required_wide_refusals() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let outside = root.budget().used_bytes();
    let digest = serde_json::to_string(&[0_u8; 32]).unwrap();
    let no_optionals = format!(r#"{{"lower":0,"upper":1,"shape":[],"digest":{digest}}}"#);
    let some_null = format!(r#"{{"lower":0,"upper":1,"shape":[],"digest":{digest},"public_q18":null,"row_squared_norm":null,"row_l1_squared_sum":null}}"#);
    let trailing_missing = format!("[[],0,1,null,{digest}]");
    let norms = r#"[1,1,1,[[3,5,13]]]"#;

    for tensor in [&no_optionals, &some_null, &trailing_missing] {
        let raw = wire(tensor, norms, false);
        let oracle: Manifest = serde_json::from_str(&raw).unwrap();
        let owner = import(&root, &raw);
        let baseline = root.budget().used_bytes();
        let quote = PairQuote::select(&owner, NAME).unwrap();
        let charge = root.charge_external(quote.bytes).unwrap();
        let output = quote.build(charge, limits(), &Cell::new(None)).unwrap();
        let pair = output.payload();
        assert_eq!(pair.capacities(), Extents { shape: 0, gamma: 0, blocks: 1 });
        assert!(pair.tensor.public_q18.is_none());
        assert_eq!(pair.tensor.row_l1, None);
        assert_eq!(pair.tensor.row_squared_norm, None);
        assert_eq!(pair.tensor.row_l1_squared_sum, None);
        assert_eq!(pair.norms, oracle.norms[NAME]);
        drop(output);
        assert_eq!(root.budget().used_bytes(), baseline);
        drop(owner);
        assert_eq!(root.budget().used_bytes(), outside);
    }

    // Missing public_q18 is accepted in a map, not in positional slot 3.
    // Supplying null there makes digest the first missing field (slot 4).
    for (tensor, missing_slot) in [("[[],0,1]", 3), ("[[],0,1,null]", 4)] {
        let value: Value = serde_json::from_str(tensor).unwrap();
        let expected = ProductionSourceTensor::deserialize(&value).err().unwrap().to_string();
        assert!(expected.starts_with(&format!("invalid length {missing_slot},")), "{expected}");
        charged_wire_error(&root, &wire(tensor, norms, false), &expected);
    }

    for malformed in [
        r#"[1,1,1,[[3,5,null]]]"#,
        r#"[1,1,1,[[3,5]]]"#,
        r#"[1,1,1,[{"maximum_row_l1":3,"maximum_column_l1":5}]]"#,
        r#"[1,1,1,[{"maximum_row_l1":3,"maximum_column_l1":5,"frobenius_squared":null}]]"#,
    ] {
        let raw = wire(&no_optionals, malformed, false);
        let norms: Value = serde_json::from_str(malformed).unwrap();
        let expected = BlockNorms::deserialize(&norms).unwrap_err();
        charged_wire_error(&root, &raw, &expected.to_string());
        assert_eq!(root.budget().used_bytes(), outside);
    }
}

fn charged_wire_error(root: &OwnedBudget, raw: &str, expected: &str) {
    let outside = root.budget().used_bytes();
    let owner = import(root, raw);
    let resources = owner.payload().resources();
    let before: Value = serde_json::from_str(raw).unwrap();
    let baseline = root.budget().used_bytes();
    let quote = PairQuote::select(&owner, NAME).unwrap();
    let charge = root.charge_external(quote.bytes).unwrap();
    let live = Cell::new(None);
    let held = baseline + quote.bytes + size_of::<OwnedCharged<RecordPair>>();
    match quote.build(charge, limits(), &live) {
        Err(PilotError::Wire(error)) => assert_eq!(error.to_string(), expected),
        Err(other) => panic!("expected wire error: {other:?}"),
        Ok(_) => panic!("accepted malformed wire"),
    }
    assert_eq!(live.get(), Some(held));
    assert_eq!(root.budget().used_bytes(), baseline);
    assert_eq!(owner.payload().raw(), raw.as_bytes());
    assert_eq!(owner.payload().value(), &before);
    assert_eq!(owner.payload().resources(), resources);
    drop(owner);
    assert_eq!(root.budget().used_bytes(), outside);
}

#[test]
fn charged_pair_preserves_borrowed_error_order_and_late_retirement() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let (tensor, norms) = good_records(true);
    // Tensor and a prefix of the exact block backing finish before late refusal.
    let late = norms.replace("[6,7,37]", r#"[6,7,"late"]"#);
    let raw = wire(&tensor, &late, true);
    // Borrowed production Value cannot get past the first inexact wide block.
    // Give only the refusal oracle an ordinary prefix so it reaches `late`.
    let wide_prefix = format!("[{},{},{}]", WIDE + 1, u128::MAX, WIDE);
    let ordinary_prefix = late.replacen(&wide_prefix, "[3,5,13]", 1);
    assert_ne!(ordinary_prefix, late);
    let value: Value = serde_json::from_str(&ordinary_prefix).unwrap();
    let expected = BlockNorms::deserialize(&value).unwrap_err().to_string();
    charged_wire_error(&root, &raw, &expected);

    let overflow = norms.replace("[6,7,37]", &format!("[6,7,{OVERFLOW}]"));
    charged_wire_error(&root, &wire(&tensor, &overflow, true), "wide witness u128 overflow");
    // Production normally sees an inexact first block; for the ordering oracle
    // keep the bad ordinary field before any such wide value in both paths.
    let earlier = overflow.replacen("[6,", r#"["early rows", "#, 1);
    let value: Value = serde_json::from_str(&earlier).unwrap();
    let expected = BlockNorms::deserialize(&value).unwrap_err().to_string();
    charged_wire_error(&root, &wire(&tensor, &earlier, true), &expected);

    let ordinary_bad = tensor.replacen(",-3,", r#",false,"#, 1);
    let value: Value = serde_json::from_str(&ordinary_bad).unwrap();
    let expected = ProductionSourceTensor::deserialize(&value).err().unwrap().to_string();
    charged_wire_error(&root, &wire(&ordinary_bad, &overflow, true), &expected);

    // Serde's borrowed sequence still owns the trailing-element check.
    let digest = serde_json::to_string(&[0_u8; 32]).unwrap();
    let trailing = format!("[[],0,1,null,{digest},null,null,null,0]");
    let value: Value = serde_json::from_str(&trailing).unwrap();
    let expected = ProductionSourceTensor::deserialize(&value).err().unwrap().to_string();
    charged_wire_error(&root, &wire(&trailing, &overflow, true), &expected);

    // Borrowed map order still controls unknown-field refusal. The narrow
    // interceptor must not prefetch malformed unsigned values from the record.
    let (object, _) = good_records(false);
    let unknown = object.replacen('{', r#"{"aardvark":0,"#, 1)
        .replace(&WIDE.to_string(), OVERFLOW);
    let value: Value = serde_json::from_str(&unknown).unwrap();
    let expected = ProductionSourceTensor::deserialize(&value).err().unwrap().to_string();
    charged_wire_error(&root, &wire(&unknown, &overflow, false), &expected);
}

fn record_forms(blocks: &Value) -> [Value; 2] {
    [
        json!({"rows": 6, "columns": 1, "block_rows": 2, "blocks": blocks}),
        json!([6, 1, 2, blocks]),
    ]
}

fn block_forms() -> [Value; 2] {
    [
        json!([
            {"maximum_row_l1": 3, "maximum_column_l1": 5, "frobenius_squared": 13},
            {"maximum_row_l1": 4, "maximum_column_l1": 5, "frobenius_squared": 17},
            {"maximum_row_l1": 6, "maximum_column_l1": 7, "frobenius_squared": 37},
        ]),
        json!([[3, 5, 13], [4, 5, 17], [6, 7, 37]]),
    ]
}

#[test]
fn borrowed_value_record_forms_keep_block_order_and_exact_backing() {
    let wire_bytes = concat!(
        r#"{"rows":6,"columns":1,"block_rows":2,"blocks":["#,
        r#"{"maximum_row_l1":3,"maximum_column_l1":5,"frobenius_squared":13},"#,
        r#"{"maximum_row_l1":4,"maximum_column_l1":5,"frobenius_squared":17},"#,
        r#"{"maximum_row_l1":6,"maximum_column_l1":7,"frobenius_squared":37}]}"#,
    );
    // Independent retained backing oracle: three records of three u128s.
    let backing_bytes = size_of::<[[u128; 3]; 3]>();
    for blocks in block_forms() {
        for input in record_forms(&blocks) {
            let decoded = decode_record(&input).unwrap();
            assert_eq!(decoded, BlockNorms::deserialize(&input).unwrap());
            assert_eq!((decoded.blocks.len(), decoded.blocks.capacity()), (3, 3));
            assert_eq!(decoded.blocks.capacity() * size_of::<Block>(), backing_bytes);
            assert_eq!(
                decoded.metadata_bytes().unwrap(),
                size_of::<BlockNorms>() + backing_bytes
            );
            assert_eq!(
                serde_json::to_vec(&decoded).unwrap().as_slice(),
                wire_bytes.as_bytes()
            );
            decoded.validate(6, 1).unwrap();
        }
    }
}

#[test]
fn late_block_wire_errors_match_production_and_empty_stays_semantic() {
    let [mut objects, mut positional] = block_forms();
    objects[2]["frobenius_squared"] = json!("not an integer");
    positional[2] = json!([6, 7]);
    for blocks in [objects, positional] {
        for input in record_forms(&blocks) {
            let expected = BlockNorms::deserialize(&input).unwrap_err();
            assert_eq!(
                decode_record(&input).unwrap_err().to_string(),
                expected.to_string()
            );
        }
    }

    for input in record_forms(&json!([])) {
        let decoded = decode_record(&input).unwrap();
        assert_eq!((decoded.blocks.len(), decoded.blocks.capacity()), (0, 0));
        assert_eq!(decoded.metadata_bytes().unwrap(), size_of::<BlockNorms>());
        assert!(decoded.validate(6, 1).is_err());
    }
}

// Real borrowed Value arrays never give these hints. Exercise the generic
// visitor's refusal paths in isolation, still decoding elements by reference.
struct ReportedLength<'de> {
    values: std::slice::Iter<'de, Value>,
    hint: Option<usize>,
}

impl<'de> SeqAccess<'de> for ReportedLength<'de> {
    type Error = serde_json::Error;

    fn next_element_seed<S: DeserializeSeed<'de>>(
        &mut self,
        seed: S,
    ) -> Result<Option<S::Value>, Self::Error> {
        self.values
            .next()
            .map(|value| seed.deserialize(value))
            .transpose()
    }

    fn size_hint(&self) -> Option<usize> {
        self.hint
    }
}

#[test]
fn exact_vec_refuses_missing_short_excess_and_overflowing_hints() {
    let values = [json!(1), json!(2)];
    for (hint, expected) in [
        (None, "missing exact sequence length"),
        (Some(3), "invalid length 2"),
        (Some(1), "sequence exceeds exact length"),
        (Some(usize::MAX), "exact sequence backing: Overflow"),
    ] {
        let error = ExactVecVisitor::<u16>(PhantomData)
            .visit_seq(ReportedLength {
                values: values.iter(),
                hint,
            })
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}
