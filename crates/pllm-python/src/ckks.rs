//! Public CKKS layout preparation; ciphertext ownership stays in the HE backend.
use crate::invalid;
use pllm_core::ckks_layout;
use pllm_core::interleaved_kv_layout::{AppendPlacement, Geometry, PlacementDestination};
use pyo3::prelude::*;
use serde_json::json;
use std::sync::OnceLock;

fn digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let mut bytes = Vec::new();
        for source in [
            include_bytes!("ckks.rs").as_slice(),
            include_bytes!("../../pllm-core/src/ckks_layout.rs").as_slice(),
            include_bytes!("../../../Cargo.lock").as_slice(),
        ] {
            bytes.extend((source.len() as u64).to_le_bytes());
            bytes.extend(source);
        }
        pllm_types::digest_bytes("pllm.ckks_layout.implementation.v1", &bytes).to_string()
    })
}

#[pyfunction]
fn ckks_parameters(
    depth: usize,
    rotation_keys: usize,
    relinearization: bool,
    live_ciphertexts: usize,
) -> PyResult<String> {
    let parameters =
        ckks_layout::parameters(depth, rotation_keys, relinearization, live_ciphertexts)
            .map_err(invalid)?;
    Ok(
        json!({"parameters": parameters, "native_implementation_digest": digest(),
        "native_version": env!("CARGO_PKG_VERSION")})
        .to_string(),
    )
}

#[pyfunction]
fn ckks_softmax_parameters(width: usize) -> PyResult<String> {
    let parameters = ckks_layout::softmax_parameters(width).map_err(invalid)?;
    Ok(
        json!({"parameters": parameters, "native_implementation_digest": digest(),
        "native_version": env!("CARGO_PKG_VERSION")})
        .to_string(),
    )
}

#[pyfunction]
fn ckks_attention_parameters() -> PyResult<String> {
    Ok(
        json!({"parameters": ckks_layout::attention_parameters().map_err(invalid)?,
        "native_implementation_digest": digest(),
        "native_version": env!("CARGO_PKG_VERSION")})
        .to_string(),
    )
}

#[pyfunction]
fn ckks_diagonals(
    py: Python<'_>,
    weights: &[u8],
    rows: usize,
    columns: usize,
) -> PyResult<Vec<Vec<f64>>> {
    ckks_layout::padded_width(rows, columns).map_err(invalid)?;
    if weights.len() != rows * columns * 8 {
        return Err(invalid(
            "CKKS weights require exact little-endian f64 shape".into(),
        ));
    }
    let weights = weights
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    py.detach(|| ckks_layout::diagonals(&weights, rows, columns))
        .map_err(invalid)
}

/// Public placement and read addresses for small, periodic CKKS cache layouts.
#[pyfunction]
fn ckks_interleaved_cache_layout(
    slots: usize,
    heads: usize,
    head_dim: usize,
    capacity: usize,
) -> PyResult<String> {
    if slots > ckks_layout::MAX_WIDTH || capacity > ckks_layout::MAX_WIDTH {
        return Err(invalid(
            "CKKS cache reference exceeds its geometry bound".into(),
        ));
    }
    let geometry = Geometry::new(slots, heads, head_dim, capacity)
        .map_err(|err| invalid(format!("{err:?}")))?;
    let mut output_slots = Vec::with_capacity(heads);
    for head in 0..heads {
        output_slots.push(
            (0..head_dim)
                .map(|feature| geometry.output_slot(head, feature).unwrap())
                .collect::<Vec<_>>(),
        );
    }
    let mut tokens = Vec::with_capacity(capacity);
    for token in 0..capacity {
        let placement =
            AppendPlacement::new(geometry, geometry.append_descriptor(token).unwrap()).unwrap();
        let placements = placement
            .map(|operation| {
                let (family, ciphertext) = match operation.destination {
                    PlacementDestination::Key { tile } => ("key", tile),
                    PlacementDestination::Value { ciphertext, .. } => ("value", ciphertext),
                };
                json!({
                    "family": family, "ciphertext": ciphertext,
                    "source_mask": operation.source_mask.bits().collect::<Vec<_>>(),
                    "rotation": operation.rotation, "retain_parent": operation.retain_parent,
                })
            })
            .collect::<Vec<_>>();
        let mut keys = Vec::with_capacity(heads);
        let mut values = Vec::with_capacity(heads);
        for head in 0..heads {
            let mut key = Vec::with_capacity(head_dim);
            let mut value = Vec::with_capacity(head_dim);
            for feature in 0..head_dim {
                let k = geometry.key_layout().address(token, head, feature).unwrap();
                let v = geometry
                    .value_layout()
                    .address(token, head, feature)
                    .unwrap();
                key.push((k.ciphertext, k.slot));
                value.push((v.ciphertext, v.slot));
            }
            keys.push(key);
            values.push(value);
        }
        tokens.push(json!({"append": placements, "key": keys, "value": values}));
    }
    Ok(json!({"slots": slots, "output_slots": output_slots, "tokens": tokens}).to_string())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ckks_parameters, module)?)?;
    module.add_function(wrap_pyfunction!(ckks_softmax_parameters, module)?)?;
    module.add_function(wrap_pyfunction!(ckks_attention_parameters, module)?)?;
    module.add_function(wrap_pyfunction!(ckks_diagonals, module)?)?;
    module.add_function(wrap_pyfunction!(ckks_interleaved_cache_layout, module)?)?;
    Ok(())
}
