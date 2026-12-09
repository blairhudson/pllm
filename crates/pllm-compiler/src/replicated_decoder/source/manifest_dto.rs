//! Native logical storage for the authenticated public Manifest DTO.
use super::super::{Error, source_norms, source_registry};
use super::{BlockNorms, Manifest, SourceTensor, manifest_borrowed_decode};
use crate::plan_input::{Error as DecodeError, json::ImportedValue};
use pllm_garble::shared_allocation::{OwnedCharged, OwnedExternalCharge};
use serde_json::Value;
use std::mem::size_of;

pub(in crate::replicated_decoder) const INLINE_BYTES: usize =
    size_of::<OwnedCharged<Manifest>>() - size_of::<OwnedExternalCharge>();

pub(in crate::replicated_decoder) fn controls(imported: &ImportedValue) -> Result<usize, Error> {
    // Fixed quote/result slots and active typed staging: partial outer struct,
    // current map entry, next element, and closed error. Map-node staging and
    // vector backing are priced separately. These are logical controls, not
    // a claim about compiler stack layout or allocator overhead.
    let fixed = size_of::<(
        Option<&Value>,
        Option<&Value>,
        [usize; 6],
        Result<usize, Error>,
        Result<Manifest, DecodeError>,
        (String, SourceTensor),
        (String, BlockNorms),
    )>() + source_norms::block_element_bytes();
    imported.counts().depth
        .checked_add(1)
        .and_then(|levels| levels.checked_mul(manifest_borrowed_decode::control_bytes_per_level()))
        .and_then(|bytes| bytes.checked_add(fixed))
        .ok_or(Error::Bounds)
}

pub(in crate::replicated_decoder) fn backing(imported: &ImportedValue) -> Result<usize, Error> {
    let value = imported.value();
    // Match Manifest's named and positional dispatch. The two maps can only
    // allocate when their field is an object. Invalid fields remain the
    // derive's responsibility; this quote also bounds a partial decode.
    let entries = |key: &str, position: usize| {
        match value {
            Value::Object(map) => map.get(key),
            Value::Array(values) => values.get(position),
            _ => None,
        }
        .and_then(Value::as_object)
        .map_or(0, serde_json::Map::len)
    };
    // Serde 1.0.229 inserts into fresh BTreeMaps one completed entry at a
    // time. Full node per input entry covers split/staging nodes as well as
    // retention; a fresh empty destination never allocates a root.
    let tensors = entries("tensors", 9)
        .checked_mul(source_registry::tree_entry_bytes::<(String, SourceTensor)>()?)
        .ok_or(Error::Bounds)?;
    let norms = entries("norms", 10)
        .checked_mul(source_registry::tree_entry_bytes::<(String, BlockNorms)>()?)
        .ok_or(Error::Bounds)?;
    // The only destination Vec element types are config bytes, dimensions,
    // public i64 coefficients and scalar norm blocks. Borrowed sequence hints
    // are exact. Serde 1.0.229 starts at min(len, 1 MiB / elem_size) then
    // pushes singly. Under Rust 1.85.1 RawVec, a nonempty clamped reservation
    // already exceeds the minimum growth capacity. Each growth doubles old
    // capacity; old + new < 3 * len even if realloc moves. Each input array
    // contributes its children at most once, including a failed decode prefix.
    let element = size_of::<usize>()
        .max(size_of::<i64>())
        .max(source_norms::block_element_bytes());
    // Refuse a wider destination layout if the pinned Serde clamp can put
    // its initial allocation below RawVec's largest minimum (eight slots).
    if element > (1024 * 1024) / 8 {
        return Err(Error::Bounds);
    }
    let counts = imported.counts();
    let vectors = counts.array_children
        .checked_mul(3)
        .and_then(|n| n.checked_mul(element))
        .ok_or(Error::Bounds)?;
    // StringVisitor copies borrowed str once. Only schema and map keys own
    // strings; the complete decoded-text census also covers their temporaries.
    tensors.checked_add(norms)
        .and_then(|bytes| bytes.checked_add(vectors))
        .and_then(|bytes| bytes.checked_add(counts.decoded_string_bytes))
        .ok_or(Error::Bounds)
}
