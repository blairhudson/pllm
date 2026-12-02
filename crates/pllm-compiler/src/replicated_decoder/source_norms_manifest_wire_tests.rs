//! Dormant semantic tests: live index storage and a separate replay storage
//! witness are charged. Legacy semantic paths do not admit the returned Manifest;
//! the separate scoped DTO-custody test below covers retained backing and inline.
//! Decoder work is not admitted here.
//! Retained destination census is not an error-overlap bound; see the late
//! unknown-field regression below. It cannot justify owning diagnostic backing.
//! A future bound also needs error custody: try_build releases its guard on
//! refusal, whereas the diagnostic path returns an owning serde_json::Error.
//! The result-custody witness below keeps that logical error inside a successful
//! builder result; it does not price error backing, decoder work, or DTO storage.
//! The separate closed-error path uses the same replay with fixed errors from
//! the first dispatch through nested visitors; it is not admission.
//! The scoped DTO-custody test separately joins that closed decoder to an owning
//! retained-backing reservation. It does not admit decoder scratch or work.

use super::*;
use crate::plan_input::Error as ClosedError;
use crate::plan_input::json::exact_wide_tests::{ChargedWitness, KeyScan};
use crate::replicated_decoder::source::borrowed_manifest_value;
use crate::replicated_decoder::source_registry::tree_entry_bytes;
use crate::replicated_decoder::{ExecutionPolicy, WeightMode};
use pllm_garble::shared_allocation::Budget;
use std::collections::BTreeMap;

// Keep production field order/defaults. Adapt the two record maps and config;
// other fields use their ordinary derives.
#[derive(Deserialize)]
#[serde(remote = "Manifest", rename = "Manifest", deny_unknown_fields)]
struct ManifestWire {
    schema: String,
    #[serde(default)]
    weights: WeightMode,
    #[serde(default)]
    execution: ExecutionPolicy,
    // Both borrowed adapters report an exact array length. This establishes the
    // config destination layout only, not parser work, backing admission, or
    // owning diagnostic parity outside the tested forms (e.g. backing failure).
    #[serde(deserialize_with = "deserialize_exact_vec")]
    config: Vec<u8>,
    rows: usize,
    outputs: usize,
    source: [u8; 32],
    composition: [u8; 32],
    session: [u8; 32],
    #[serde(deserialize_with = "tensor_map")]
    tensors: BTreeMap<String, ProductionSourceTensor>,
    #[serde(default, deserialize_with = "norm_map")]
    norms: BTreeMap<String, BlockNorms>,
    program: [u8; 32],
}

// The ordinary BTreeMap entry loop, using the same per-record derives and
// exact sequence visitors as the checked RecordPair. No second tree or walk.
struct Records<W, T>(PhantomData<(W, T)>);

impl<'de, W: Deserialize<'de> + Into<T>, T> Visitor<'de> for Records<W, T> {
    type Value = BTreeMap<String, T>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("a map") }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
        let mut map = BTreeMap::new();
        while let Some((key, record)) = access.next_entry::<String, W>()? {
            map.insert(key, record.into());
        }
        Ok(map)
    }
}

fn tensor_map<'de, D: Deserializer<'de>>(de: D) -> Result<BTreeMap<String, ProductionSourceTensor>, D::Error> {
    de.deserialize_map(Records::<SourceTensor, ProductionSourceTensor>(PhantomData))
}

struct NormWire(BlockNorms);

impl<'de> Deserialize<'de> for NormWire {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        BlockNormsWire::deserialize(de).map(Self)
    }
}

impl From<NormWire> for BlockNorms {
    fn from(wire: NormWire) -> Self { wire.0 }
}

fn norm_map<'de, D: Deserializer<'de>>(de: D) -> Result<BTreeMap<String, BlockNorms>, D::Error> {
    de.deserialize_map(Records::<NormWire, BlockNorms>(PhantomData))
}

/// Observation of the lazy fixed-slot scan, not a work or allocation quote.
/// Selected lengths include both surviving object lanes, even if a later lane
/// is never opened; absent and non-object lanes have no map length.
#[derive(Clone, Copy)]
struct RootSelectionCensus {
    scan: KeyScan,
    retained: [Option<usize>; 2], // tensors, norms
}

impl RootSelectionCensus {
    fn assert_scan_bounds(self) {
        let scan = self.scan;
        let p = scan.visits as u128;
        let d = scan.decoded_bytes as u128;
        assert_eq!(scan.comparisons, 2 * p);
        // Each pair consumes a byte on both sides, even at the first mismatch.
        // Two slots per key, with 7 + 5 fixed bytes across both names.
        assert!(scan.compared_byte_pairs <= (2 * d).min(12 * p));
        // E and D count content only, once per visited physical key. L bounds
        // simultaneous escaped backing only, not controls, allocator overhead,
        // retained-map lookups, other decode work, or any payment.
        assert!(scan.max_escaped_decoded_bytes <= scan.decoded_bytes);
        assert!(scan.decoded_bytes <= scan.encoded_bytes);
        if scan.escaped_keys == 0 {
            assert_eq!(scan.max_escaped_decoded_bytes, 0);
        }
    }

    fn typed_node_upper(self) -> Result<usize, crate::replicated_decoder::Error> {
        use crate::replicated_decoder::Error::Bounds;

        // Same source policy: one full typed node per retained entry.
        // T*tensor_node + N*norm_node; no DTO headers, out-of-line fields,
        // owning errors, or peak/overlap claim.
        let [t, n] = self.retained.map(|len| len.unwrap_or(0));
        let tensors = t.checked_mul(tree_entry_bytes::<(String, ProductionSourceTensor)>()?)
            .ok_or(Bounds)?;
        let norms = n.checked_mul(tree_entry_bytes::<(String, BlockNorms)>()?)
            .ok_or(Bounds)?;
        tensors.checked_add(norms).ok_or(Bounds)
    }
}

#[derive(Default)]
struct Observed {
    root_scans: Cell<usize>,
    root_selection: Cell<Option<RootSelectionCensus>>,
    opened: Cell<usize>,
    index_key_visits: Cell<usize>,
    cursors: Cell<usize>,
    advances: Cell<usize>,
    completed_records: Cell<usize>,
    record_error_bytes: Cell<Option<usize>>,
    root_key_error_bytes: Cell<Option<usize>>,
}

#[derive(Clone, Copy)]
struct Outer<'a, 'de> {
    root: Selected<'de>,
    budget: &'de Budget,
    observed: &'a Observed,
}

impl<'a, 'de> Outer<'a, 'de> {
    fn new(witness: &'de Witness<'_>, observed: &'a Observed) -> Self {
        Self { root: witness.root(), budget: witness.imported().budget(), observed }
    }

    fn decode<D: Deserializer<'de>>(self, de: D) -> Result<Manifest, D::Error> {
        let baseline = self.budget.used_bytes();
        let result = ManifestWire::deserialize(OuterDeserializer(self, de));
        assert_eq!(self.budget.used_bytes(), baseline);
        result
    }
}

struct OuterDeserializer<'a, 'de, D>(Outer<'a, 'de>, D);

impl<'de, D: Deserializer<'de>> Deserializer<'de> for OuterDeserializer<'_, 'de, D> {
    type Error = D::Error;

    fn deserialize_struct<V: Visitor<'de>>(self, name: &'static str, fields: &'static [&'static str], visitor: V) -> Result<V::Value, Self::Error> {
        self.1.deserialize_struct(name, fields, OuterVisitor(self.0, visitor))
    }

    fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Result<V::Value, Self::Error> {
        Err(Self::Error::custom("unexpected Manifest pilot dispatch"))
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map enum identifier ignored_any
    }
}

struct OuterVisitor<'a, 'de, V>(Outer<'a, 'de>, V);

impl<'de, V: Visitor<'de>> Visitor<'de> for OuterVisitor<'_, 'de, V> {
    type Value = V::Value;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { self.1.expecting(f) }

    fn visit_map<A: MapAccess<'de>>(self, access: A) -> Result<Self::Value, A::Error> {
        let keys = self.0.root.value().as_object().unwrap().iter();
        self.1.visit_map(OuterMap { outer: self.0, access, keys, next: None, lanes: None })
    }

    fn visit_seq<A: SeqAccess<'de>>(self, access: A) -> Result<Self::Value, A::Error> {
        let values = self.0.root.value().as_array().unwrap().iter().enumerate();
        let cursor = self.0.root.array().map_err(A::Error::custom)?;
        self.1.visit_seq(OuterSeq { outer: self.0, access, values, cursor })
    }
}

struct OuterMap<'a, 'de, A> {
    outer: Outer<'a, 'de>,
    access: A,
    keys: serde_json::map::Iter<'de>,
    next: Option<(&'de str, &'de Value)>,
    lanes: Option<[Option<Selected<'de>>; 2]>,
}

impl<'de, A: MapAccess<'de>> MapAccess<'de> for OuterMap<'_, 'de, A> {
    type Error = A::Error;

    fn next_key_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<Option<S::Value>, A::Error> {
        let key = self.access.next_key_seed(seed).inspect_err(|_| {
            self.outer.observed.root_key_error_bytes.set(Some(self.outer.budget.used_bytes()));
        })?;
        self.next = if key.is_some() {
            let (name, value) = self.keys.next().ok_or_else(|| A::Error::custom("Manifest map cursor mismatch"))?;
            Some((name.as_str(), value))
        } else { None };
        Ok(key)
    }

    fn next_value_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<S::Value, A::Error> {
        if let Some((name @ ("tensors" | "norms"), value)) = self.next.take() {
            if value.is_object() {
                if self.lanes.is_none() {
                    let (lanes, scan) = self.outer.root.members(["tensors", "norms"]).map_err(A::Error::custom)?;
                    self.outer.observed.root_scans.set(self.outer.observed.root_scans.get() + 1);
                    self.outer.observed.root_selection.set(Some(RootSelectionCensus {
                        scan,
                        retained: lanes.map(|lane| lane.and_then(|selected|
                            selected.value().as_object().map(|map| map.len()))),
                    }));
                    self.lanes = Some(lanes);
                }
                let selected = self.lanes.unwrap()[usize::from(name == "norms")];
                let selected = selected.ok_or_else(|| A::Error::custom("Manifest map selection missing"))?;
                let lane = if name == "tensors" { Lane::Tensor } else { Lane::Norms };
                return self.access.next_value_seed(IndexSeed { outer: self.outer, selected, value, lane, seed });
            }
        }
        self.access.next_value_seed(seed)
    }

    fn size_hint(&self) -> Option<usize> { self.access.size_hint() }
}

struct OuterSeq<'a, 'de, A> {
    outer: Outer<'a, 'de>,
    access: A,
    values: std::iter::Enumerate<std::slice::Iter<'de, Value>>,
    cursor: SelectedArray<'de>,
}

impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for OuterSeq<'_, 'de, A> {
    type Error = A::Error;

    fn next_element_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<Option<S::Value>, A::Error> {
        self.access.next_element_seed(OuterElement {
            outer: self.outer, values: &mut self.values, cursor: &mut self.cursor, seed,
        })
    }

    fn size_hint(&self) -> Option<usize> { self.access.size_hint() }
}

struct OuterElement<'s, 'a, 'de, S> {
    outer: Outer<'a, 'de>,
    values: &'s mut std::iter::Enumerate<std::slice::Iter<'de, Value>>,
    cursor: &'s mut SelectedArray<'de>,
    seed: S,
}

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for OuterElement<'_, '_, 'de, S> {
    type Value = S::Value;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        let (slot, value) = self.values.next().ok_or_else(|| D::Error::custom("Manifest sequence cursor mismatch"))?;
        let selected = self.cursor.advance().map_err(D::Error::custom)?
            .ok_or_else(|| D::Error::custom("Manifest sequence selection missing"))?;
        let lane = match slot {
            9 if value.is_object() => Lane::Tensor,
            10 if value.is_object() => Lane::Norms,
            _ => return self.seed.deserialize(de),
        };
        IndexSeed { outer: self.outer, selected, value, lane, seed: self.seed }.deserialize(de)
    }
}

struct IndexSeed<'a, 'de, S> {
    outer: Outer<'a, 'de>,
    selected: Selected<'de>,
    value: &'de Value,
    lane: Lane,
    seed: S,
}

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for IndexSeed<'_, 'de, S> {
    type Value = S::Value;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        self.seed.deserialize(Indexed { outer: self.outer, selected: self.selected, value: self.value, lane: self.lane, de })
    }
}

struct Indexed<'a, 'de, D> {
    outer: Outer<'a, 'de>,
    selected: Selected<'de>,
    value: &'de Value,
    lane: Lane,
    de: D,
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for Indexed<'_, 'de, D> {
    type Error = D::Error;

    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        let Self { outer, selected, value, lane, de } = self;
        de.deserialize_map(IndexVisitor { outer, selected, value, lane, visitor })
    }

    fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Result<V::Value, D::Error> {
        Err(D::Error::custom("unexpected Manifest record map dispatch"))
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct struct enum identifier ignored_any
    }
}

struct IndexVisitor<'a, 'de, V> {
    outer: Outer<'a, 'de>,
    selected: Selected<'de>,
    value: &'de Value,
    lane: Lane,
    visitor: V,
}

impl<'de, V: Visitor<'de>> Visitor<'de> for IndexVisitor<'_, 'de, V> {
    type Value = V::Value;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { self.visitor.expecting(f) }

    fn visit_map<A: MapAccess<'de>>(self, access: A) -> Result<Self::Value, A::Error> {
        if !std::ptr::eq(self.selected.value(), self.value) {
            return Err(A::Error::custom("Manifest map identity mismatch"));
        }
        let budget = self.outer.budget;
        let baseline = budget.used_bytes();
        let bytes = self.selected.index_payload_bytes().map_err(A::Error::custom)?;
        let scratch = budget.charge_external(bytes).map_err(|_| A::Error::custom("Manifest index charge refused"))?;
        let live = baseline.checked_add(scratch.charged_bytes()).unwrap();
        let index = self.selected.index(scratch).map_err(A::Error::custom)?;
        let observed = self.outer.observed;
        observed.opened.set(observed.opened.get().checked_add(1).unwrap());
        observed.index_key_visits.set(observed.index_key_visits.get().checked_add(index.scan().visits).unwrap());
        assert_eq!(budget.used_bytes(), live);
        let result = self.visitor.visit_map(IndexedEntries {
            access, entries: index.iter(), keys: self.value.as_object().unwrap().iter(), next: None,
            lane: self.lane, observed, budget,
        });
        assert_eq!(budget.used_bytes(), live);
        drop(index);
        assert_eq!(budget.used_bytes(), baseline);
        result
    }
}

// Both cursors borrow existing storage. Their traversal and the replay above
// remain additional work, not part of the live-index storage admission.
struct IndexedEntries<'a, 'de, A, I> {
    access: A,
    entries: I,
    keys: serde_json::map::Iter<'de>,
    next: Option<(Selected<'de>, &'de Value)>,
    lane: Lane,
    observed: &'a Observed,
    budget: &'de Budget,
}

impl<'de, A, I> MapAccess<'de> for IndexedEntries<'_, 'de, A, I>
where
    A: MapAccess<'de>,
    I: Iterator<Item = (&'de str, Selected<'de>)>,
{
    type Error = A::Error;

    fn next_key_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<Option<S::Value>, A::Error> {
        let key = self.access.next_key_seed(seed)?;
        self.next = if key.is_some() {
            let (name, value) = self.keys.next().ok_or_else(|| A::Error::custom("Manifest record cursor mismatch"))?;
            let (indexed_key, selected) = self.entries.next().ok_or_else(|| A::Error::custom("Manifest record selection missing"))?;
            if indexed_key.as_ptr() != name.as_ptr() || indexed_key.len() != name.len()
                || !std::ptr::eq(selected.value(), value)
            {
                return Err(A::Error::custom("Manifest record identity mismatch"));
            }
            self.observed.cursors.set(self.observed.cursors.get().checked_add(1).unwrap());
            Some((selected, value))
        } else { None };
        Ok(key)
    }

    fn next_value_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<S::Value, A::Error> {
        let (selected, value) = self.next.take().ok_or_else(|| A::Error::custom("Manifest record cursor missing"))?;
        let focus = record_focus::<A::Error>(selected, value, self.lane, &self.observed.advances)?;
        self.access.next_value_seed(ObservedRecordSeed {
            seed: RouteSeed(focus, seed), observed: self.observed, budget: self.budget,
        })
    }

    fn size_hint(&self) -> Option<usize> { self.access.size_hint() }
}

struct ObservedRecordSeed<'a, 'de, S> {
    seed: RouteSeed<'a, 'de, S>,
    observed: &'a Observed,
    budget: &'de Budget,
}

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for ObservedRecordSeed<'_, 'de, S> {
    type Value = S::Value;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        let result = self.seed.deserialize(de);
        if result.is_err() {
            self.observed.record_error_bytes.set(Some(self.budget.used_bytes()));
        } else {
            let completed = &self.observed.completed_records;
            completed.set(completed.get().checked_add(1).unwrap());
        }
        result
    }
}

fn decode(imported: &ImportedValue, limits: json::Limits, observed: &Observed) -> serde_json::Result<Manifest> {
    let witness = Witness::new(imported, limits).map_err(serde_json::Error::custom)?;
    decode_with_witness(&witness, observed)
}

fn decode_with_witness(witness: &Witness<'_>, observed: &Observed) -> serde_json::Result<Manifest> {
    let outer = Outer::new(witness, observed);
    outer.decode(outer.root.value())
}

fn decode_closed(charged: &ChargedWitness<'_>, observed: &Observed) -> Result<Manifest, ClosedError> {
    let outer = Outer::new(charged.witness(), observed);
    outer.decode(borrowed_manifest_value(outer.root.value()))
}

pub(in crate::replicated_decoder) fn decode_indexed_manifest(
    imported: &ImportedValue, limits: json::Limits,
) -> serde_json::Result<Manifest> {
    use crate::plan_input::allocation_factories_for_test;
    use pllm_garble::shared_allocation::ExternalCharge;

    // Called by the generated Qwen 4+2 wire fixture with its original import
    // still live. Keep pressure through replay; do not lend these bytes to it.
    let budget = imported.budget();
    let baseline = budget.used_bytes();
    let guard_bytes = size_of::<ExternalCharge<'_>>();
    let replay_bytes = ChargedWitness::payload_bytes(imported).unwrap() + guard_bytes;
    let pressure_payload = MAX_ALLOCATION_BYTES - baseline - replay_bytes - guard_bytes;
    let factories = allocation_factories_for_test();

    let short = budget.charge_external(pressure_payload + 1).unwrap();
    let pressured = budget.used_bytes();
    assert_eq!(MAX_ALLOCATION_BYTES - pressured, replay_bytes - 1);
    assert!(matches!(
        ChargedWitness::new(imported, limits),
        Err(json::Error::Native(NativeError::Resource))
    ));
    assert_eq!(allocation_factories_for_test(), factories);
    assert_eq!(budget.used_bytes(), pressured);
    drop(short);
    assert_eq!(budget.used_bytes(), baseline);

    let pressure = budget.charge_external(pressure_payload).unwrap();
    assert_eq!(MAX_ALLOCATION_BYTES - budget.used_bytes(), replay_bytes);
    let charged = ChargedWitness::new(imported, limits).unwrap();
    assert_eq!(allocation_factories_for_test(), factories + 1);
    assert_eq!(budget.used_bytes(), MAX_ALLOCATION_BYTES);
    assert!(std::ptr::eq(charged.witness().imported().raw_owner(), imported.raw_owner()));
    assert!(std::ptr::eq(charged.witness().root().value(), imported.value()));

    // Free only the test pressure. Index storage still takes separate charges;
    // this semantic decode does not admit its work, scratch or owning result.
    drop(pressure);
    assert_eq!(budget.used_bytes(), baseline + replay_bytes);
    let observed = Observed::default();
    let result = decode_with_witness(charged.witness(), &observed);
    // Generated keys have no escapes. After replay only the two index
    // factories should use plan_input's factory counter.
    assert_eq!(observed.root_scans.get(), 1);
    let census = observed.root_selection.get().unwrap();
    census.assert_scan_bounds();
    assert_eq!(census.scan.visits, imported.value().as_object().unwrap().len());
    assert_eq!(census.scan.encoded_bytes, census.scan.decoded_bytes);
    assert_eq!((census.scan.escaped_keys, census.scan.max_escaped_decoded_bytes), (0, 0));
    assert_eq!(census.retained, [Some(290), Some(96)]);
    assert_eq!(census.typed_node_upper().unwrap(),
        290 * tree_entry_bytes::<(String, ProductionSourceTensor)>().unwrap()
        + 96 * tree_entry_bytes::<(String, BlockNorms)>().unwrap());
    assert_eq!(observed.opened.get(), 2);
    assert_eq!(allocation_factories_for_test(), factories + 1 + 2);
    assert_eq!(budget.used_bytes(), baseline + replay_bytes);
    drop(charged);
    assert_eq!(budget.used_bytes(), baseline);
    result
}

fn ordinary_object() -> Value {
    let tensor = format!(r#"{{"shape":[],"lower":0,"upper":1,"digest":{}}}"#,
        serde_json::to_string(&[0_u8; 32]).unwrap());
    serde_json::from_str(&wire(&tensor, "[1,1,1,[[2,3,4]]]", false)).unwrap()
}

fn compare_borrowed(value: &Value, opened: usize, advances: usize) {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let outside = root.budget().used_bytes();
    let owner = import(&root, &value.to_string());
    let baseline = root.budget().used_bytes();
    let observed = Observed::default();
    let charged = ChargedWitness::new(owner.payload(), limits()).unwrap();
    let retained = owner.payload().value();
    match (Manifest::deserialize(retained), decode_with_witness(charged.witness(), &observed)) {
        (Ok(expected), Ok(actual)) => {
            assert_eq!(serde_json::to_vec(&actual).unwrap(), serde_json::to_vec(&expected).unwrap());
        }
        (Err(expected), Err(actual)) => assert_eq!(actual.to_string(), expected.to_string()),
        (Ok(_), Err(actual)) => panic!("indexed Manifest refused ordinary input: {actual}"),
        (Err(expected), Ok(_)) => panic!("indexed Manifest accepted ordinary refusal: {expected}"),
    }
    assert_eq!((observed.opened.get(), observed.advances.get()), (opened, advances));
    let root_scans = usize::from(value.is_object() && opened != 0);
    assert_eq!(observed.root_scans.get(), root_scans);
    if root_scans == 0 {
        assert!(observed.root_selection.get().is_none());
    } else {
        observed.root_selection.get().unwrap().assert_scan_bounds();
    }
    if opened == 0 {
        assert_eq!(observed.index_key_visits.get(), 0);
        assert_eq!(observed.cursors.get(), 0);
    }
    drop(charged);
    assert_eq!(root.budget().used_bytes(), baseline);
    drop(owner);
    assert_eq!(root.budget().used_bytes(), outside);
}

#[test]
fn indexed_manifest_root_gets_have_separate_local_work_witness() {
    use crate::plan_input::json::exact_wide_tests::check_manifest_root_get_work;
    use crate::replicated_decoder::experiment_observation_lookup_quote::quote_literal_gets_only;

    check_manifest_root_get_work(quote_literal_gets_only);
}

#[test]
fn indexed_manifest_scalar_root_matches_borrowed_refusal_without_opening_index() {
    compare_borrowed(&json!(7), 0, 0);
    compare_borrowed(&json!(null), 0, 0);
    compare_borrowed(&json!({}), 0, 0);
    compare_borrowed(&json!({"aardvark": null, "tensors": {"bad": null}}), 0, 0);
    compare_borrowed(&json!({"norms": false, "tensors": {"bad": null}}), 0, 0);
    compare_borrowed(&json!({"norms": []}), 0, 0);
}

#[test]
fn indexed_manifest_cached_later_lane_stays_unopened_after_first_lane_refusal() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let outside = root.budget().used_bytes();
    // Wire presents tensors first; native retained order reaches norms first.
    let owner = import(&root, r#"{"tensors":{"unvisited":null},"norms":{"bad":null}}"#);
    let baseline = root.budget().used_bytes();
    let observed = Observed::default();
    let expected = Manifest::deserialize(owner.payload().value()).err().unwrap();
    let actual = decode(owner.payload(), limits(), &observed).err().unwrap();
    assert_eq!(actual.classify(), expected.classify());
    assert_eq!(actual.to_string(), expected.to_string());
    assert_eq!(observed.root_scans.get(), 1);
    let census = observed.root_selection.get().unwrap();
    census.assert_scan_bounds();
    assert_eq!(census.scan.visits, 2);
    assert_eq!(census.retained, [Some(1), Some(1)]); // Both selected; only norms opened.
    assert_eq!(observed.opened.get(), 1);
    assert_eq!(observed.index_key_visits.get(), 1);
    assert_eq!(observed.cursors.get(), 1);
    assert_eq!(observed.advances.get(), 0);
    assert_eq!(root.budget().used_bytes(), baseline);
    drop(owner);
    assert_eq!(root.budget().used_bytes(), outside);
}

#[test]
fn indexed_manifest_orders_scratch_exhaustion_between_outer_and_record_errors() {
    use pllm_garble::shared_allocation::ExternalCharge;

    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let budget = root.budget();
    let outside = budget.used_bytes();
    for (raw, earlier_outer_error) in [
        (r#"{"aardvark":null,"norms":{"bad":null}}"#, true),
        (r#"{"norms":{"bad":null}}"#, false),
    ] {
        let owner = import(&root, raw);
        let imported = owner.payload();
        let baseline = budget.used_bytes();
        let borrowed = Manifest::deserialize(imported.value()).err().unwrap();
        let observed = Observed::default();
        let pressure = budget.charge_external(
            MAX_ALLOCATION_BYTES - baseline - size_of::<ExternalCharge<'_>>(),
        ).unwrap();
        assert_eq!(budget.used_bytes(), MAX_ALLOCATION_BYTES);
        let error = decode(imported, limits(), &observed).err().unwrap();
        if earlier_outer_error {
            assert_eq!(error.classify(), borrowed.classify());
            assert_eq!(error.to_string(), borrowed.to_string());
        } else {
            assert!(error.is_data());
            assert_eq!(error.to_string(), "Manifest index charge refused");
        }
        assert_eq!((observed.opened.get(), observed.advances.get()), (0, 0));
        assert_eq!(observed.root_scans.get(), usize::from(!earlier_outer_error));
        if earlier_outer_error {
            assert!(observed.root_selection.get().is_none());
        } else {
            let census = observed.root_selection.get().unwrap();
            census.assert_scan_bounds();
            assert_eq!(census.retained, [None, Some(1)]);
        }
        assert_eq!(observed.index_key_visits.get(), 0);
        assert_eq!(observed.cursors.get(), 0);
        assert_eq!(budget.used_bytes(), MAX_ALLOCATION_BYTES);
        drop(pressure);
        assert_eq!(budget.used_bytes(), baseline);

        if !earlier_outer_error {
            let error = decode(imported, limits(), &observed).err().unwrap();
            assert_eq!(error.classify(), borrowed.classify());
            assert_eq!(error.to_string(), borrowed.to_string());
            assert_eq!((observed.opened.get(), observed.advances.get()), (1, 0));
            assert_eq!(budget.used_bytes(), baseline);
        }
        drop(owner);
        assert_eq!(budget.used_bytes(), outside);
    }
}

#[test]
fn indexed_manifest_closed_one_short_index_refuses_before_record() {
    use crate::plan_input::allocation_factories_for_test;
    use pllm_garble::shared_allocation::ExternalCharge;

    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let budget = root.budget();
    let outside = budget.used_bytes();
    let owner = import(&root, r#"{"norms":{"bad":null}}"#);
    let baseline = budget.used_bytes();
    let charged = ChargedWitness::new(owner.payload(), limits()).unwrap();
    let floor = budget.used_bytes();
    let [_, norms] = record_maps(charged.witness().root()).unwrap();
    let guard = size_of::<ExternalCharge<'_>>();
    let bytes = norms.unwrap().index_payload_bytes().unwrap() + guard;

    for short in [1, 0] {
        let pressure = budget.charge_external(MAX_ALLOCATION_BYTES - floor - (bytes - short) - guard).unwrap();
        let pressured = budget.used_bytes();
        assert_eq!(MAX_ALLOCATION_BYTES - pressured, bytes - short);
        let factories = allocation_factories_for_test();
        let observed = Observed::default();
        assert!(matches!(decode_closed(&charged, &observed), Err(ClosedError::Schema)));
        let opened = usize::from(short == 0);
        assert_eq!(observed.root_scans.get(), 1);
        assert_eq!(observed.opened.get(), opened);
        assert_eq!(observed.index_key_visits.get(), opened);
        assert_eq!(observed.cursors.get(), opened);
        assert_eq!(observed.record_error_bytes.get(), (short == 0).then_some(MAX_ALLOCATION_BYTES));
        assert_eq!(allocation_factories_for_test(), factories + opened);
        assert_eq!(budget.used_bytes(), pressured);
        drop(pressure);
        assert_eq!(budget.used_bytes(), floor);
    }
    drop(charged);
    assert_eq!(budget.used_bytes(), baseline);
    drop(owner);
    assert_eq!(budget.used_bytes(), outside);
}

#[test]
fn indexed_manifest_preserves_outer_errors_defaults_and_scratch_lifetime() {
    let original = ordinary_object();
    let mut omitted = original.clone();
    omitted.as_object_mut().unwrap().remove("norms");
    compare_borrowed(&omitted, 1, 0); // weights, execution and norms all default.
    for (field, opened, advances) in [("weights", 2, 1), ("execution", 0, 0), ("norms", 0, 0)] {
        let mut explicit = original.clone();
        explicit[field] = Value::Null;
        compare_borrowed(&explicit, opened, advances);
    }

    let mut policy = original.clone();
    policy["execution"] = json!({"range_policy":"checked", "max_abs_activation":256,
        "lookup":"per_token", "peer_transport":"http"});
    compare_borrowed(&policy, 2, 1); // Nested selection defaults, not the whole policy.
    policy["execution"]["selection"] = Value::Null;
    compare_borrowed(&policy, 0, 0);

    let mut first = original.clone();
    first["aardvark"] = Value::Null;
    first["norms"] = json!([]);
    compare_borrowed(&first, 0, 0); // Unknown before malformed map, in retained order.
    first.as_object_mut().unwrap().remove("aardvark");
    first["zzz"] = Value::Null;
    compare_borrowed(&first, 0, 0); // Malformed map now wins; no index opened.
    first["norms"] = original["norms"].clone();
    compare_borrowed(&first, 2, 1); // Late unknown: both maps visited and retired.
    first["tensors"]["zzz"] = Value::Null;
    compare_borrowed(&first, 2, 1); // Late record fails inside live tensor index.
}

#[test]
fn indexed_manifest_retained_census_does_not_bound_late_error_overlap() {
    use crate::replicated_decoder::source::manifest_backing_tests::census;

    let original = ordinary_object();
    let retained = census(&original).unwrap();
    let retained_bytes = retained.total_bytes().unwrap();
    // Even the existing per-entry full-node allowance cannot fund this error.
    // Shrinking it to sorted insertion geometry (48/17 nodes for 290/96
    // records) cannot solve the missing error backing contract either.
    let unknown = format!("zzz{}", "x".repeat(retained_bytes.checked_add(1).unwrap()));
    for inside_live_index in [false, true] {
        let mut value = original.clone();
        let fields = if inside_live_index {
            value["tensors"]["weight"].as_object_mut().unwrap()
        } else {
            value.as_object_mut().unwrap()
        };
        fields.insert(unknown.clone(), Value::Null);
        assert_eq!(census(&value).unwrap(), retained);

        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let outside = root.budget().used_bytes();
        let owner = import(&root, &value.to_string());
        let baseline = root.budget().used_bytes();
        let expected = Manifest::deserialize(owner.payload().value()).err().unwrap();
        let observed = Observed::default();
        let actual = decode(owner.payload(), limits(), &observed).err().unwrap();
        assert_eq!(actual.classify(), expected.classify());
        assert_eq!(actual.to_string(), expected.to_string());
        assert!(actual.to_string().len() > retained_bytes);
        // Both lanes reached. For the nested case, IndexVisitor's existing
        // live-charge assertions enclose construction of the returned error;
        // completed outer fields and the norm map also have not yet unwound.
        assert_eq!(observed.opened.get(), 2);
        assert_eq!(root.budget().used_bytes(), baseline);
        drop(owner);
        assert_eq!(root.budget().used_bytes(), outside);
    }
}

#[test]
fn indexed_manifest_bad_upper_wins_with_tensor_index_live() {
    use crate::replicated_decoder::Error;
    use pllm_garble::shared_allocation::ExternalCharge;

    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let budget = root.budget();
    let outside = budget.used_bytes();
    let key = format!("zzz{}", "k".repeat(1024));
    let bad_upper = "\u{1}".repeat(1024);
    let mut value = ordinary_object();
    let mut second = value["tensors"]["weight"].clone();
    second["shape"] = json!([6, 1]);
    value["zzz_terminal"] = Value::Null;

    for bad in [true, false] {
        second["upper"] = if bad { json!(&bad_upper) } else { json!(1) };
        value["tensors"][key.as_str()] = second.clone();
        let owner = import(&root, &value.to_string());
        let imported = owner.payload();
        let baseline = budget.used_bytes();
        let charged = ChargedWitness::new(imported, limits()).unwrap();
        let floor = budget.used_bytes();
        let [tensor, _] = record_maps(charged.witness().root()).unwrap();
        let tensor_index_bytes =
            tensor.unwrap().index_payload_bytes().unwrap() + size_of::<ExternalCharge<'_>>();
        // Bad arm completed the norm and first tensor seeds. The probe sees
        // the error in the second record's value seed, not inside its i64
        // visitor. The owned key and shape follow from the entry loop and
        // retained field order; this does not measure their backing.
        let assert_path = |observed: &Observed| {
            assert_eq!(observed.opened.get(), 2);
            assert_eq!(observed.cursors.get(), 3);
            assert_eq!(observed.completed_records.get(), if bad { 2 } else { 3 });
            assert_eq!(observed.record_error_bytes.get(), bad.then_some(floor + tensor_index_bytes));
            assert_eq!(observed.root_key_error_bytes.get(), (!bad).then_some(floor));
            assert_eq!(budget.used_bytes(), floor);
        };
        let observed = Observed::default();
        let actual = decode_with_witness(charged.witness(), &observed);
        assert_path(&observed);
        let closed_observed = Observed::default();
        let closed = decode_closed(&charged, &closed_observed);
        assert_path(&closed_observed);
        drop(charged);
        assert_eq!(budget.used_bytes(), baseline);

        let expected = Manifest::deserialize(imported.value()).err().unwrap();
        drop(owner);
        assert_eq!(budget.used_bytes(), outside);
        assert!(matches!(closed, Err(ClosedError::Schema)));
        // Both serde_json errors retain their diagnostics after import/replay
        // retirement. Display copies below are not that retained storage;
        // neither error construction scratch nor its backing is priced here.
        let error = actual.as_ref().err().unwrap();
        assert_eq!(error.classify(), expected.classify());
        let message = error.to_string();
        assert_eq!(message, expected.to_string());
        if bad {
            assert_eq!(message, format!("invalid type: string {bad_upper:?}, expected i64"));
        } else {
            assert!(message.starts_with("unknown field `zzz_terminal`"));
        }
        // Mirror source_entry's live error mapping, without a DTO payer.
        let collapsed = actual.map_err(|_| NativeError::Resource).map_err(|_| Error::Binding);
        assert!(matches!(collapsed, Err(Error::Binding)));
        assert_eq!(budget.used_bytes(), outside);
    }
}

#[test]
fn indexed_manifest_inner_error_keeps_result_custody_after_import_retirement() {
    use pllm_garble::shared_allocation::ExternalCharge;

    type Decoded = Result<Manifest, serde_json::Error>;
    // Zero external payload is intentional: this admits only the inline result
    // wrapper and its guard, NOT serde_json's error Box/message, formatter String
    // growth/shrink, partially constructed DTOs, or decoder/error work. This is a
    // result-custody witness, not an allocation bound or production admission.
    let custody_bytes = size_of::<OwnedCharged<Decoded>>();
    let inline_bytes = custody_bytes.checked_sub(size_of::<OwnedExternalCharge>()).unwrap();
    assert!(inline_bytes > 0);

    for inside_live_index in [false, true] {
        let mut value = ordinary_object();
        let fields = if inside_live_index {
            value["tensors"]["weight"].as_object_mut().unwrap()
        } else {
            value.as_object_mut().unwrap()
        };
        fields.insert("zzz_terminal_custody".into(), Value::Null);

        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let budget = root.budget();
        let outside = budget.used_bytes();
        let owner = import(&root, &value.to_string());
        let imported = owner.payload();
        assert!(std::ptr::eq(imported.budget(), budget));
        let baseline = budget.used_bytes();
        let expected = Manifest::deserialize(imported.value()).err().unwrap().to_string();

        // Leave exactly one byte less than try_build's inline-result increment.
        // Initial guard fits; try_build must refuse before invoking decode.
        let charge = root.charge_external(0).unwrap();
        let guard_live = budget.used_bytes();
        let pressure = budget.charge_external(
            MAX_ALLOCATION_BYTES - guard_live - (inline_bytes - 1)
                - size_of::<ExternalCharge<'_>>(),
        ).unwrap();
        let pressured = budget.used_bytes();
        assert_eq!(MAX_ALLOCATION_BYTES - pressured, inline_bytes - 1);
        let called = Cell::new(false);
        let refused: Result<OwnedCharged<Decoded>, NativeError> = charge.try_build(|same_root| {
            called.set(true);
            assert!(std::ptr::eq(same_root, imported.budget()));
            let result = decode(imported, limits(), &Observed::default());
            assert!(result.is_err(), "custody fixture unexpectedly decoded successfully");
            Ok(result)
        });
        assert!(matches!(refused, Err(NativeError::Resource)));
        assert!(!called.get());
        assert_eq!(budget.used_bytes(), pressured - size_of::<OwnedExternalCharge>());
        drop(pressure);
        assert_eq!(budget.used_bytes(), baseline);

        let observed = Observed::default();
        let charge = root.charge_external(0).unwrap();
        let pressure = budget.charge_external(
            MAX_ALLOCATION_BYTES - budget.used_bytes() - inline_bytes
                - size_of::<ExternalCharge<'_>>(),
        ).unwrap();
        assert_eq!(MAX_ALLOCATION_BYTES - budget.used_bytes(), inline_bytes);
        let charged: OwnedCharged<Decoded> = charge.try_build(|same_root| {
            assert!(std::ptr::eq(same_root, imported.budget()));
            assert_eq!(same_root.used_bytes(), MAX_ALLOCATION_BYTES);
            // Exercise the exact wrapper boundary before freeing pressure
            // for the separately scoped index guards used by decode.
            drop(pressure);
            assert_eq!(same_root.used_bytes(), baseline + custody_bytes);
            let result = decode(imported, limits(), &observed);
            // Never let an unexpected successful Manifest escape through
            // this diagnostic-only witness without a DTO backing quote.
            assert!(result.is_err(), "custody fixture unexpectedly decoded successfully");
            Ok(result)
        }).unwrap();
        assert_eq!(observed.opened.get(), 2);
        assert!(std::ptr::eq(charged.budget(), imported.budget()));
        assert_eq!(charged.charged_bytes(), custody_bytes);
        assert_eq!(charged.payload().as_ref().err().unwrap().to_string(), expected);
        assert_eq!(budget.used_bytes(), baseline + custody_bytes);

        drop(owner);
        assert_eq!(budget.used_bytes(), outside + custody_bytes);
        // The already-produced inner error remains accessible after its import
        // retires, while OwnedCharged still holds the same-root reservation.
        let error = charged.payload().as_ref().err().unwrap();
        assert!(error.is_data());
        assert_eq!(error.to_string(), expected);
        assert_eq!(charged.budget().used_bytes(), outside + custody_bytes);
        drop(charged); // Private field order drops the result before its guard.
        assert_eq!(budget.used_bytes(), outside);
    }
}

fn ordinary_slots(object: &Value) -> Vec<Value> {
    vec![object["schema"].clone(), json!("private"),
        json!(["static", 256, "per_token", "expanded", "http"]), object["config"].clone(),
        object["rows"].clone(), object["outputs"].clone(), object["source"].clone(),
        object["composition"].clone(), object["session"].clone(), object["tensors"].clone(),
        object["norms"].clone(), object["program"].clone()]
}

#[test]
fn indexed_manifest_exact_config_matches_borrowed_value_order() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for positional in [false, true] {
        let good = json!([0, 255, 1]);
        let bad = json!([0, 255, 256]);
        let early_error = if positional {
            "expected a string"
        } else {
            "unknown field `aardvark`"
        };
        for (config, early, late, refusal) in [
            (good.clone(), false, false, None),
            (json!([]), false, false, None),
            (json!("not an array"), false, false, Some("expected a sequence")),
            (json!({"0": 1}), false, false, Some("expected a sequence")),
            (bad.clone(), false, false, Some("expected u8")),
            (bad.clone(), true, true, Some(early_error)),
            (bad, false, true, Some("expected u8")),
            (good, false, true, Some("late tensor")),
            (json!([]), false, true, Some("late tensor")),
        ] {
            let expected_calls = usize::from(!early && config.is_array());
            let mut object = ordinary_object();
            object["config"] = config;
            if late {
                object["tensors"]["weight"]["upper"] = json!("late tensor");
            }
            let value = if positional {
                let mut slots = ordinary_slots(&object);
                if early {
                    slots[0] = json!(false);
                }
                Value::Array(slots)
            } else {
                if early {
                    object["aardvark"] = Value::Null;
                }
                object
            };
            let owner = import(&root, &value.to_string());
            let expected = Manifest::deserialize(owner.payload().value());
            let charged = ChargedWitness::new(owner.payload(), limits()).unwrap();
            let floor = root.budget().used_bytes();
            let diagnostic = Observed::default();
            let closed = Observed::default();
            let before_wire = exact_byte_vec_factory_calls();
            let wire = decode_with_witness(charged.witness(), &diagnostic);
            let before_closed = exact_byte_vec_factory_calls();
            let fixed = decode_closed(&charged, &closed);
            // Capacity can match with ordinary Vec's size hint too. Each
            // decoder must actually call the exact config factory.
            assert_eq!(before_closed - before_wire, expected_calls, "diagnostic config factory");
            assert_eq!(exact_byte_vec_factory_calls() - before_closed, expected_calls, "closed config factory");
            let opened = match refusal {
                None => {
                    let expected = expected.unwrap();
                    for actual in [wire.unwrap(), fixed.unwrap()] {
                        assert_eq!(actual.config, expected.config);
                        assert_eq!(actual.config.capacity(), expected.config.len());
                    }
                    2
                }
                Some(winner) => {
                    let expected = expected.err().unwrap();
                    let wire = wire.err().unwrap();
                    let message = expected.to_string();
                    assert!(message.contains(winner), "expected {winner:?} to win: {message}");
                    assert_eq!(wire.classify(), expected.classify());
                    assert_eq!(wire.to_string(), message);
                    assert!(matches!(fixed, Err(ClosedError::Schema)));
                    // Positional traversal reaches tensors first; retained
                    // object order has already visited norms.
                    if winner == "late tensor" { 1 + usize::from(!positional) } else { 0 }
                }
            };
            for observed in [&diagnostic, &closed] {
                assert_eq!(observed.opened.get(), opened);
                assert_eq!(observed.root_key_error_bytes.get(), (!positional && early).then_some(floor));
                if opened == 0 {
                    assert_eq!(observed.root_scans.get(), 0);
                    assert_eq!(observed.cursors.get(), 0);
                }
            }
        }
    }
}

#[test]
fn indexed_manifest_closed_accepts_complete_object_and_positional() {
    let mut object = ordinary_object();
    object["config"] = json!([123, 125]);
    object["tensors"]["weight"]["shape"] = json!([6, 1]);
    object["tensors"]["weight"]["public_q18"] = json!([1, -2, 3]);
    let slots = ordinary_slots(&object);
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let budget = root.budget();
    let outside = budget.used_bytes();
    for value in [object, Value::Array(slots)] {
        let owner = import(&root, &value.to_string());
        let baseline = budget.used_bytes();
        let expected = Manifest::deserialize(owner.payload().value()).unwrap();
        let charged = ChargedWitness::new(owner.payload(), limits()).unwrap();
        let floor = budget.used_bytes();
        let observed = Observed::default();
        let actual = decode_closed(&charged, &observed).unwrap();
        assert_eq!(serde_json::to_vec(&actual).unwrap(), serde_json::to_vec(&expected).unwrap());
        let tensor = &actual.tensors["weight"];
        let gamma = tensor.public_q18.as_ref().unwrap();
        let blocks = &actual.norms["weight"].blocks;
        assert_eq!((tensor.shape.capacity(), gamma.capacity(), blocks.capacity()), (2, 3, 1));
        assert_eq!(observed.root_scans.get(), usize::from(value.is_object()));
        assert_eq!((observed.opened.get(), observed.cursors.get(), observed.advances.get()), (2, 2, 1));
        assert_eq!(budget.used_bytes(), floor);
        drop(charged);
        assert_eq!(budget.used_bytes(), baseline);
        drop(owner);
        assert_eq!(budget.used_bytes(), outside);
    }
}

#[test]
fn indexed_manifest_closed_dto_custody_joins_retained_quote_and_real_decode() {
    use crate::plan_input::allocation_factories_for_test;
    use crate::replicated_decoder::source::manifest_backing_tests::census;
    use pllm_garble::shared_allocation::ExternalCharge;

    // This fixture's object domain has small vectors, below the shared census's
    // ordinary-serde reservation clamp. ManifestWire's exact config/record
    // factories therefore have the same retained capacities. Check those real
    // capacities below; do not extrapolate this quote to arbitrary vectors.
    // Full typed node per entry is the shared conservative map policy, NOT an
    // exact B-tree allocation measurement. Only the reservation boundary is exact.
    let mut object = ordinary_object();
    object["config"] = json!([123, 125]);
    object["tensors"]["weight"]["shape"] = json!([6, 1]);
    object["tensors"]["weight"]["public_q18"] = json!([1, -2, 3]);
    object["tensors"]["zzz_second"] = object["tensors"]["weight"].clone();
    let good_census = census(&object).unwrap();
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let budget = root.budget();
    let outside = budget.used_bytes();
    let guard_bytes = size_of::<ExternalCharge<'_>>();
    let inline_bytes = size_of::<OwnedCharged<Manifest>>()
        .checked_sub(size_of::<OwnedExternalCharge>()).unwrap();
    assert!(inline_bytes > 0);

    // Retained object order completes norms, then weight, then zzz_second.
    // Bad upper must win inside the tensor index; otherwise the late root key
    // refuses after both indexes retire. Census is not acceptance validation.
    for refusal in [None, Some("bad_upper"), Some("root_key")] {
        let mut value = object.clone();
        if refusal.is_some() {
            value["zzz_terminal"] = Value::Null;
        }
        if refusal == Some("bad_upper") {
            value["tensors"]["zzz_second"]["upper"] = json!("bad_upper");
        }
        let owner = import(&root, &value.to_string());
        let imported = owner.payload();
        assert!(std::ptr::eq(imported.budget(), budget));
        let baseline = budget.used_bytes();
        // Quote from the very same retained import used by the closed decoder.
        let retained = census(imported.value()).unwrap();
        assert_eq!(retained, good_census);
        let backing_bytes = retained.total_bytes().unwrap()
            .checked_sub(size_of::<Manifest>()).unwrap();
        let dto_bytes = backing_bytes.checked_add(size_of::<OwnedCharged<Manifest>>()).unwrap();
        let charged = ChargedWitness::new(imported, limits()).unwrap();
        let replay_floor = budget.used_bytes();
        let [tensor, norms] = record_maps(charged.witness().root()).unwrap();
        let tensor_index_bytes = tensor.unwrap().index_payload_bytes().unwrap() + guard_bytes;
        let norm_index_bytes = norms.unwrap().index_payload_bytes().unwrap() + guard_bytes;

        // Nearest honest boundary: backing + owning guard already reserved,
        // then one byte short of try_build's actual inline/padding increment.
        // No DTO factory, config factory, root scan, or index seed may run.
        let charge = root.charge_external(backing_bytes).unwrap();
        let pressure = budget.charge_external(
            MAX_ALLOCATION_BYTES - budget.used_bytes() - (inline_bytes - 1) - guard_bytes,
        ).unwrap();
        let pressured = budget.used_bytes();
        assert_eq!(MAX_ALLOCATION_BYTES - pressured, inline_bytes - 1);
        let factories = allocation_factories_for_test();
        let config_factories = exact_byte_vec_factory_calls();
        let called = Cell::new(false);
        let untouched = Observed::default();
        let short: Result<OwnedCharged<Manifest>, NativeError> = charge.try_build(|same_root| {
            called.set(true);
            assert!(std::ptr::eq(same_root, imported.budget()));
            decode_closed(&charged, &untouched).map_err(|_| NativeError::Resource)
        });
        assert!(matches!(short, Err(NativeError::Resource)));
        assert!(!called.get());
        assert_eq!(allocation_factories_for_test(), factories);
        assert_eq!(exact_byte_vec_factory_calls(), config_factories);
        assert_eq!((untouched.root_scans.get(), untouched.opened.get(),
            untouched.index_key_visits.get(), untouched.cursors.get()), (0, 0, 0, 0));
        assert_eq!(budget.used_bytes(), pressured - backing_bytes - size_of::<OwnedExternalCharge>());
        drop(pressure);
        assert_eq!(budget.used_bytes(), replay_floor);

        let charge = root.charge_external(backing_bytes).unwrap();
        let pressure = budget.charge_external(
            MAX_ALLOCATION_BYTES - budget.used_bytes() - inline_bytes - guard_bytes,
        ).unwrap();
        assert_eq!(MAX_ALLOCATION_BYTES - budget.used_bytes(), inline_bytes);
        let observed = Observed::default();
        let factories = allocation_factories_for_test();
        let config_factories = exact_byte_vec_factory_calls();
        let decoded: Result<OwnedCharged<Manifest>, NativeError> = charge.try_build(|same_root| {
            assert!(std::ptr::eq(same_root, imported.budget()));
            assert_eq!(same_root.used_bytes(), MAX_ALLOCATION_BYTES);
            // Exact DTO reservation boundary reached BEFORE the factory.
            // Release artificial pressure for the next scheduled phase, not
            // DTO bytes. Actual IndexVisitor reservations occur once per lane.
            // This headroom is NOT an exact decoder peak quote: replay already
            // has its own guard; root scans, stack controls, census work,
            // temporary DTO growth/cleanup, allocator overhead and decoder
            // work are excluded. Closed errors avoid owning diagnostic backing.
            drop(pressure);
            assert_eq!(same_root.used_bytes(), replay_floor + dto_bytes);
            assert!(MAX_ALLOCATION_BYTES - same_root.used_bytes()
                >= tensor_index_bytes.max(norm_index_bytes));
            match decode_closed(&charged, &observed) {
                Ok(manifest) => Ok(manifest),
                Err(error) => {
                    assert!(matches!(error, ClosedError::Schema));
                    Err(NativeError::Resource)
                }
            }
        });
        assert_eq!(allocation_factories_for_test() - factories, 2);
        assert_eq!(exact_byte_vec_factory_calls() - config_factories, 1);
        assert_eq!(observed.root_scans.get(), 1);
        let selection = observed.root_selection.get().unwrap();
        selection.assert_scan_bounds();
        assert_eq!(selection.retained, [Some(2), Some(1)]);
        assert_eq!(selection.scan.visits, imported.value().as_object().unwrap().len());
        assert_eq!((observed.opened.get(), observed.index_key_visits.get(),
            observed.cursors.get(), observed.advances.get()), (2, 3, 3, 1));
        assert_eq!(observed.completed_records.get(), if refusal == Some("bad_upper") { 2 } else { 3 });
        assert_eq!(observed.record_error_bytes.get(),
            (refusal == Some("bad_upper")).then_some(replay_floor + dto_bytes + tensor_index_bytes));
        assert_eq!(observed.root_key_error_bytes.get(),
            (refusal == Some("root_key")).then_some(replay_floor + dto_bytes));

        if refusal.is_some() {
            assert!(matches!(decoded, Err(NativeError::Resource)));
            assert_eq!(budget.used_bytes(), replay_floor);
            drop(charged);
            assert_eq!(budget.used_bytes(), baseline);
            drop(owner);
            assert_eq!(budget.used_bytes(), outside);
            continue;
        }
        let dto = decoded.unwrap();
        assert!(std::ptr::eq(dto.budget(), imported.budget()));
        assert_eq!(dto.charged_bytes(), dto_bytes);
        assert_eq!(budget.used_bytes(), replay_floor + dto_bytes);
        // Independent capacity inventory of the actual returned Manifest.
        let manifest = dto.payload();
        let mut fields = manifest.schema.capacity() + manifest.config.capacity();
        assert_eq!(manifest.config.capacity(), 2);
        for (key, tensor) in &manifest.tensors {
            let gamma = tensor.public_q18.as_ref().unwrap();
            assert_eq!((tensor.shape.capacity(), gamma.capacity()), (2, 3));
            fields += key.capacity() + tensor.shape.capacity() * size_of::<usize>()
                + gamma.capacity() * size_of::<i64>();
        }
        for (key, norms) in &manifest.norms {
            assert_eq!(norms.blocks.capacity(), 1);
            fields += key.capacity() + norms.metadata_bytes().unwrap() - size_of::<BlockNorms>();
        }
        assert_eq!(fields, retained.field_bytes);
        drop(charged);
        assert_eq!(budget.used_bytes(), baseline + dto_bytes);
        drop(owner);
        assert_eq!(budget.used_bytes(), outside + dto_bytes);
        // Real owned DTO remains readable after replay AND import retirement.
        assert_eq!(dto.payload().config, [123, 125]);
        assert_eq!(dto.payload().tensors["zzz_second"].public_q18.as_deref(), Some(&[1, -2, 3][..]));
        assert_eq!(dto.payload().norms["weight"].blocks.len(), 1);
        assert_eq!(dto.budget().used_bytes(), outside + dto_bytes);
        drop(dto);
        assert_eq!(budget.used_bytes(), outside);
    }
}

#[test]
fn indexed_manifest_preserves_positional_order_and_trailing_refusal() {
    let mut slots = ordinary_slots(&ordinary_object());
    compare_borrowed(&Value::Array(slots.clone()), 2, 1);
    compare_borrowed(&Value::Array(slots[..10].to_vec()), 1, 0); // Missing norms defaults; program fails.
    slots.push(Value::Null);
    compare_borrowed(&Value::Array(slots.clone()), 2, 1);
    slots[10] = Value::Null;
    compare_borrowed(&Value::Array(slots.clone()), 1, 0);
    slots[9] = json!(false);
    compare_borrowed(&Value::Array(slots.clone()), 0, 0);
    slots[2] = Value::Null;
    compare_borrowed(&Value::Array(slots), 0, 0);
}

#[test]
fn indexed_manifest_recovers_wide_records_after_whole_alias_replacement() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let (tensor, norms) = good_records(false);
    let raw = wire(&tensor, &norms, false);
    let expected: Manifest = serde_json::from_str(&raw).unwrap();
    let owner = import(&root, &escaped_duplicates(&raw));
    let baseline = root.budget().used_bytes();
    assert!(Manifest::deserialize(owner.payload().value()).is_err());
    let observed = Observed::default();
    let decoded = decode(owner.payload(), limits(), &observed).unwrap();
    assert_eq!(serde_json::to_vec(&decoded).unwrap(), serde_json::to_vec(&expected).unwrap());
    assert_eq!((observed.opened.get(), observed.advances.get()), (2, 4));
    assert_eq!(root.budget().used_bytes(), baseline);
    let charged = ChargedWitness::new(owner.payload(), limits()).unwrap();
    let observed = Observed::default();
    let closed = decode_closed(&charged, &observed).unwrap();
    assert_eq!(serde_json::to_vec(&closed).unwrap(), serde_json::to_vec(&expected).unwrap());
    assert_eq!((observed.opened.get(), observed.advances.get()), (2, 4));
    drop(charged);
    assert_eq!(root.budget().used_bytes(), baseline);
}

#[test]
fn indexed_manifest_caches_root_slots_across_reversed_long_prefix_aliases() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let outside = root.budget().used_bytes();
    let (tensor, norms) = good_records(false);
    let prefix = "prefix".repeat(32);
    let a = format!("{prefix}a");
    let b = format!("{prefix}b");
    let c = format!("{prefix}c");
    let alias = format!(r#"\u0070{}a"#, &prefix[1..]);
    // Keep exact decimal literals in both documents, never round-trip through
    // Value. Distinct wide payloads make a swapped cursor selection observable.
    let tensors = [tensor.clone(),
        tensor.replace("18446744073709551616", "18446744073709551618"),
        tensor.replace("18446744073709551616", "18446744073709551620")];
    let norms_records = [norms.clone(),
        norms.replace("18446744073709551616", "18446744073709551618"),
        norms.replace("18446744073709551616", "18446744073709551620")];
    let clean_records = |records: &[String; 3]| format!(
        r#"{{"{a}":{},"{b}":{},"{c}":{}}}"#, records[0], records[1], records[2],
    );
    // Independent duplicate-free raw oracle: typed serde must not visit the
    // deliberately invalid subtrees that the importer discards below.
    let expected_raw = wire(&tensor, &norms, false)
        .replace(&format!(r#""tensors":{{"weight":{tensor}}}"#),
            &format!(r#""tensors":{}"#, clean_records(&tensors)))
        .replace(&format!(r#""norms":{{"weight":{norms}}}"#),
            &format!(r#""norms":{}"#, clean_records(&norms_records)));
    let expected: Manifest = serde_json::from_str(&expected_raw).unwrap();
    let records = |records: &[String; 3]| format!(
        r#"{{"{c}":{},"{b}":{},"{a}":{{"gone":null}},"{alias}":{}}}"#,
        records[2], records[1], records[0],
    );
    let raw = wire(&tensor, &norms, false)
        .replace(&format!(r#""tensors":{{"weight":{tensor}}}"#),
            &format!(r#""tensors":{{"gone":null}},"\u0074ensors":{}"#, records(&tensors)))
        .replace(&format!(r#""norms":{{"weight":{norms}}}"#),
            &format!(r#""norms":{{"gone":null}},"\u006eorms":{}"#, records(&norms_records)));
    let owner = import(&root, &raw);
    let baseline = root.budget().used_bytes();
    let charged = ChargedWitness::new(owner.payload(), limits()).unwrap();
    let floor = root.budget().used_bytes();
    for closed in [false, true] {
        let observed = Observed::default();
        let actual = if closed {
            decode_closed(&charged, &observed).unwrap()
        } else {
            decode_with_witness(charged.witness(), &observed).unwrap()
        };
        assert_eq!(serde_json::to_vec(&actual).unwrap(), serde_json::to_vec(&expected).unwrap());
        assert_eq!(actual.tensors.len(), 3);
        assert_eq!(actual.norms.len(), 3);
        assert_eq!(observed.root_scans.get(), 1);
        let census = observed.root_selection.get().unwrap();
        census.assert_scan_bounds();
        let scan = census.scan;
        assert_eq!((scan.visits, scan.escaped_keys, scan.comparisons), (12, 2, 24));
        assert_eq!((scan.encoded_bytes, scan.decoded_bytes, scan.max_escaped_decoded_bytes),
            (88, 78, 7));
        assert_eq!(census.retained, [Some(3), Some(3)]);
        assert_eq!(census.typed_node_upper().unwrap(),
            3 * tree_entry_bytes::<(String, ProductionSourceTensor)>().unwrap()
            + 3 * tree_entry_bytes::<(String, BlockNorms)>().unwrap());
        assert_eq!(observed.index_key_visits.get(), 8); // Four physical records per lane.
        assert_eq!(observed.cursors.get(), 6); // Three retained records per lane.
        assert_eq!((observed.opened.get(), observed.advances.get()), (2, 12));
        assert_eq!(root.budget().used_bytes(), floor);
    }
    drop(charged);
    assert_eq!(root.budget().used_bytes(), baseline);
    drop(owner);
    assert_eq!(root.budget().used_bytes(), outside);
}

#[test]
fn indexed_manifest_cursor_stops_at_native_key_or_first_record_refusal_and_releases() {
    struct RefuseKey;
    impl<'de> DeserializeSeed<'de> for RefuseKey {
        type Value = ();
        fn deserialize<D: Deserializer<'de>>(self, _: D) -> Result<(), D::Error> {
            Err(D::Error::custom("native key refused"))
        }
    }
    struct PrefixVisitor(bool);
    impl<'de> Visitor<'de> for PrefixVisitor {
        type Value = ();
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("a map") }
        fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<(), A::Error> {
            if self.0 {
                access.next_key_seed(RefuseKey).map(|_| ())
            } else {
                access.next_entry::<String, NormWire>().map(|_| ())
            }
        }
    }

    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let outside = root.budget().used_bytes();
    // Reversed wire, overwritten first record, and a valid unvisited suffix.
    let owner = import(&root, r#"{"prefix_z":[1,1,1,[[2,3,4]]],"prefix_a":{"gone":7},"\u0070refix_a":null}"#);
    let baseline = root.budget().used_bytes();
    let witness = Witness::new(owner.payload(), limits()).unwrap();
    for refuse_key in [true, false] {
        let observed = Observed::default();
        let selected = witness.root();
        let value = selected.value();
        let error = value.deserialize_map(IndexVisitor {
            outer: Outer { root: selected, budget: root.budget(), observed: &observed },
            selected, value, lane: Lane::Norms, visitor: PrefixVisitor(refuse_key),
        }).unwrap_err();
        if refuse_key {
            assert_eq!(error.to_string(), "native key refused");
        } else {
            let expected = BTreeMap::<String, NormWire>::deserialize(value).err().unwrap();
            assert_eq!(error.classify(), expected.classify());
            assert_eq!(error.to_string(), expected.to_string());
        }
        assert_eq!(observed.root_scans.get(), 0);
        assert_eq!(observed.opened.get(), 1);
        assert_eq!(observed.index_key_visits.get(), 3);
        assert_eq!(observed.cursors.get(), usize::from(!refuse_key));
        assert_eq!(observed.advances.get(), 0);
        assert_eq!(root.budget().used_bytes(), baseline);
    }
    drop(witness);
    drop(owner);
    assert_eq!(root.budget().used_bytes(), outside);
}
