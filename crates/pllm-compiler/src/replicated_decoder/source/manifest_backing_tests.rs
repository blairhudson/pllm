//! Dormant backing witness for the worker's `Manifest::deserialize(&Value)`.
//! Not a quote for the input tree, serde work/scratch, growth overlap, allocator
//! overhead, or failure cleanup. No admission or allocation claim runs here.

use super::super::source_norms::block_element_bytes;
use super::super::source_registry::{add_bytes, tree_entry_bytes};
use super::{BlockNorms, Error, Manifest, SourceTensor};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::mem::{size_of, size_of_val};

#[derive(Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct ManifestBacking {
    /// Owned string and vector backing only. No map slots or inline DTO bytes.
    pub field_bytes: usize,
    pub tensor_entries: usize,
    pub norm_entries: usize,
}

impl ManifestBacking {
    pub(in crate::replicated_decoder) fn total_bytes(&self) -> Result<usize, Error> {
        // Serde inserts into fresh BTreeMaps; no retained empty root or bulk
        // staging bank. Node allowance includes inline record/key headers.
        let tensor_nodes = self.tensor_entries
            .checked_mul(tree_entry_bytes::<(String, SourceTensor)>()?)
            .ok_or(Error::Bounds)?;
        let norm_nodes = self.norm_entries
            .checked_mul(tree_entry_bytes::<(String, BlockNorms)>()?)
            .ok_or(Error::Bounds)?;
        add_bytes(
            add_bytes(size_of::<Manifest>(), self.field_bytes)?,
            add_bytes(tensor_nodes, norm_nodes)?,
        )
    }
}

// Borrowed Value supplies the exact array length to serde's Vec visitor. The
// locked serde_core (1.0.229) clamps its initial reservation to 1 MiB; beyond
// that, model native std RawVec doubling on each single push to a full Vec.
// This is a retained-capacity observation for this path, not a portable Vec
// growth guarantee. The serde/capacity oracle below checks both sides of the
// clamp. No estimate from a geometry, node count, or wire byte count.
fn vector_bytes(len: usize, width: usize) -> Result<usize, Error> {
    let mut capacity = len.min((1024usize * 1024).checked_div(width).ok_or(Error::Bounds)?);
    if capacity < len && capacity < 8 {
        // No model for zero or tiny initial reservations (not our DTO types).
        return Err(Error::Bounds);
    }
    while capacity < len {
        capacity = capacity.checked_mul(2).ok_or(Error::Bounds)?;
    }
    capacity.checked_mul(width).filter(|&n| n <= isize::MAX as usize).ok_or(Error::Bounds)
}

// Only project the owning fields. Positions come from the real derives; don't
// mirror DTO definitions or their scalar, enum, unknown-field or arity rules.
// The actual serde pass still decides acceptance, including failures after a
// successful census. If an owning field has no usable extent, return no bound.
fn field<'a>(value: &'a Value, name: &str, position: usize) -> Result<Option<&'a Value>, Error> {
    match value {
        Value::Object(fields) => Ok(fields.get(name)),
        Value::Array(fields) => Ok(fields.get(position)),
        _ => Err(Error::Bounds),
    }
}

fn array_len(value: Option<&Value>) -> Result<usize, Error> {
    Ok(value.and_then(Value::as_array).ok_or(Error::Bounds)?.len())
}

fn map(value: Option<&Value>) -> Result<&Map<String, Value>, Error> {
    value.and_then(Value::as_object).ok_or(Error::Bounds)
}

/// Pass the exact same borrow used by `Manifest::deserialize`. No reparse,
/// clone, traversal of vector elements, or typed owner construction.
pub(in crate::replicated_decoder) fn census(value: &Value) -> Result<ManifestBacking, Error> {
    let schema = field(value, "schema", 0)?.and_then(Value::as_str).ok_or(Error::Bounds)?;
    let config = array_len(field(value, "config", 3)?)?;
    let mut field_bytes = add_bytes(schema.len(), vector_bytes(config, size_of::<u8>())?)?;

    let tensors = map(field(value, "tensors", 9)?)?;
    for (key, tensor) in tensors {
        let shape = array_len(field(tensor, "shape", 0)?)?;
        let gamma = match field(tensor, "public_q18", 3)? {
            None | Some(Value::Null) => 0,
            some => array_len(some)?,
        };
        field_bytes = add_bytes(field_bytes, key.len())?;
        field_bytes = add_bytes(field_bytes, vector_bytes(shape, size_of::<usize>())?)?;
        field_bytes = add_bytes(field_bytes, vector_bytes(gamma, size_of::<i64>())?)?;
    }

    // Omitted norms default to a fresh empty map; explicit null does not.
    let mut norm_entries = 0;
    if let Some(norms) = field(value, "norms", 10)? {
        let norms = map(Some(norms))?;
        norm_entries = norms.len();
        for (key, record) in norms {
            let blocks = array_len(field(record, "blocks", 3)?)?;
            field_bytes = add_bytes(field_bytes, key.len())?;
            field_bytes = add_bytes(field_bytes, vector_bytes(blocks, block_element_bytes())?)?;
        }
    }

    Ok(ManifestBacking { field_bytes, tensor_entries: tensors.len(), norm_entries })
}

fn digest() -> Value {
    serde_json::to_value([7u8; 32]).unwrap()
}

fn tensor(gamma: Value) -> Value {
    json!({
        "shape": [1, 3], "lower": -8, "upper": 8,
        "public_q18": gamma, "digest": digest(),
        "row_l1": 6, "row_squared_norm": 14, "row_l1_squared_sum": 36
    })
}

fn record() -> Value {
    json!({
        "rows": 2, "columns": 3, "block_rows": 1,
        "blocks": [
            { "maximum_row_l1": 3, "maximum_column_l1": 1, "frobenius_squared": 3 },
            [6, 2, 12]
        ]
    })
}

fn fixture() -> Value {
    json!({
        "schema": "pllm.replicated-decoder.manifest.v1",
        "weights": "public",
        "execution": {
            "range_policy": "static", "max_abs_activation": 256,
            "lookup": "per_token", "selection": "expanded", "peer_transport": "http"
        },
        "config": [123, 125], "rows": 2, "outputs": 1,
        "source": digest(), "composition": digest(), "session": digest(),
        "tensors": { "γ.norm": tensor(json!([1, 2, 3])), "weight": tensor(Value::Null) },
        "norms": { "weight": record() }, "program": digest()
    })
}

// Independent of the JSON projection and Vec reservation model: inventory
// observed capacities on the real, complete DTO. Norm metadata alone includes
// the inline record, already priced inside a map node, so subtract it here.
// Use the shared map allowance as policy; this is not a B-tree allocator probe.
fn check_against_serde(value: &Value) -> ManifestBacking {
    let expected = census(value).unwrap();
    let manifest = Manifest::deserialize(value).unwrap();
    let mut fields = manifest.schema.capacity() + manifest.config.capacity();
    let mut nodes = 0;
    for (key, tensor) in &manifest.tensors {
        nodes += tree_entry_bytes::<(String, SourceTensor)>().unwrap();
        fields += key.capacity() + tensor.shape.capacity() * size_of::<usize>();
        if let Some(gamma) = &tensor.public_q18 {
            fields += gamma.capacity() * size_of::<i64>();
        }
    }
    for (key, record) in &manifest.norms {
        nodes += tree_entry_bytes::<(String, BlockNorms)>().unwrap();
        fields += key.capacity() + (record.metadata_bytes().unwrap() - size_of::<BlockNorms>());
    }
    assert_eq!(expected.field_bytes, fields);
    assert_eq!(expected.tensor_entries, manifest.tensors.len());
    assert_eq!(expected.norm_entries, manifest.norms.len());
    assert_eq!(expected.total_bytes().unwrap(), size_of_val(&manifest) + fields + nodes);
    expected
}

#[test]
fn common_prefix_deltas_distinguish_fields_from_nodes() {
    let mut value = fixture();
    let mut previous = check_against_serde(&value);
    for suffix in [vec![32u8], vec![32; 19]] {
        value["config"].as_array_mut().unwrap().extend(suffix.iter().map(|&b| Value::from(b)));
        let next = check_against_serde(&value);
        assert_eq!(next.total_bytes().unwrap() - previous.total_bytes().unwrap(), suffix.len());
        previous = next;
    }
    for suffix in [vec![1i64], vec![1; 19]] {
        value["tensors"]["γ.norm"]["public_q18"].as_array_mut().unwrap()
            .extend(suffix.iter().map(|&n| Value::from(n)));
        let next = check_against_serde(&value);
        assert_eq!(next.total_bytes().unwrap() - previous.total_bytes().unwrap(), suffix.len() * size_of::<i64>());
        assert_eq!((next.tensor_entries, next.norm_entries), (2, 1));
        previous = next;
    }
    value["tensors"]["weight"]["shape"].as_array_mut().unwrap().push(json!(1));
    let next = check_against_serde(&value);
    assert_eq!(next.field_bytes - previous.field_bytes, size_of::<usize>());
    value["norms"]["weight"]["blocks"].as_array_mut().unwrap().push(json!([6, 2, 12]));
    previous = check_against_serde(&value);
    assert_eq!(previous.field_bytes - next.field_bytes, block_element_bytes());

    // Suffix entries extend the same maps; empty vectors isolate key + node.
    value["tensors"]["weight.suffix"] = json!({"shape": [], "lower": 0, "upper": 0, "digest": digest()});
    let next = check_against_serde(&value);
    assert_eq!(next.field_bytes - previous.field_bytes, "weight.suffix".len());
    assert_eq!(next.total_bytes().unwrap() - previous.total_bytes().unwrap(),
        "weight.suffix".len() + tree_entry_bytes::<(String, SourceTensor)>().unwrap());
    value["norms"]["weight.suffix"] = json!([0, 0, 0, []]);
    let last = check_against_serde(&value);
    assert_eq!(last.field_bytes - next.field_bytes, "weight.suffix".len());
    assert_eq!(last.total_bytes().unwrap() - next.total_bytes().unwrap(),
        "weight.suffix".len() + tree_entry_bytes::<(String, BlockNorms)>().unwrap());
}

#[test]
fn positional_structs_null_and_defaults_use_real_serde() {
    let object = fixture();
    let expected = check_against_serde(&object);
    let positional = json!([
        object["schema"], "public", ["static", 256, "per_token", "expanded", "http"],
        object["config"], 2, 1, digest(), digest(), digest(),
        {
            "γ.norm": [[1, 3], -8, 8, [1, 2, 3], digest()],
            "weight": [[1, 3], -8, 8, null, digest()]
        },
        {"weight": [2, 3, 1, object["norms"]["weight"]["blocks"]]},
        digest()
    ]);
    assert_eq!(check_against_serde(&positional), expected);

    let mut defaults = object;
    let fields = defaults.as_object_mut().unwrap();
    for key in ["weights", "execution", "norms"] {
        fields.remove(key);
    }
    let implicit = check_against_serde(&defaults);
    defaults["tensors"]["weight"].as_object_mut().unwrap().remove("public_q18");
    assert_eq!(check_against_serde(&defaults), implicit);
    defaults["norms"] = json!({});
    assert_eq!(check_against_serde(&defaults), implicit);
}

#[test]
fn early_census_is_not_scalar_or_unknown_field_validation() {
    let original = fixture();
    let baseline = census(&original).unwrap();
    for (key, other) in [("rows", json!({"not": "a number"})), ("unknown", json!([1, 2, 3]))] {
        let mut value = original.clone();
        value[key] = other;
        assert_eq!(census(&value).unwrap(), baseline);
        assert!(Manifest::deserialize(&value).is_err());
    }
    let mut value = original.clone();
    value["norms"]["weight"]["blocks"][0]["unknown"] = json!(true);
    assert_eq!(census(&value).unwrap(), baseline);
    assert!(Manifest::deserialize(&value).is_err());

    for (key, other) in [("schema", Value::Null), ("config", json!("{}")), ("norms", Value::Null)] {
        let mut value = original.clone();
        value[key] = other;
        assert!(census(&value).is_err());
        assert!(Manifest::deserialize(&value).is_err());
    }
    let mut value = original;
    value["tensors"]["γ.norm"]["public_q18"] = json!({});
    assert!(census(&value).is_err());
    assert!(Manifest::deserialize(&value).is_err());
    assert!(vector_bytes(usize::MAX, size_of::<i64>()).is_err());
}

#[test]
fn gamma_uses_capacity_when_serde_clamps_initial_reservation() {
    // Synthetic Value isolates borrowed serde; makes no claim this size passes
    // the real wire parser or compiler limits.
    let mut value = fixture();
    let gamma = &mut value["tensors"]["γ.norm"]["public_q18"];
    let at = (1024 * 1024) / size_of::<i64>();
    gamma.as_array_mut().unwrap().resize(at, Value::from(1));
    let before = check_against_serde(&value);
    value["tensors"]["γ.norm"]["public_q18"].as_array_mut().unwrap().push(Value::from(1));
    let after = check_against_serde(&value);
    assert_eq!(after.field_bytes - before.field_bytes, at * size_of::<i64>());
    let closed = Manifest::deserialize(super::borrowed_manifest_value(&value)).unwrap();
    let gamma = closed.tensors["γ.norm"].public_q18.as_ref().unwrap();
    assert_eq!((gamma.len(), gamma.capacity()), (at + 1, 2 * at));
    assert!(at + gamma.capacity() < 3 * gamma.len());
}
