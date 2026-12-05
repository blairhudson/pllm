//! Bounded RAA delegation reference; no certified privacy or verifier.
use crate::invalid;
use pllm_core::{
    coded_delegation_reference::{
        RaaDelegationReference, RaaDelegationResources, RAA_MAX_LIVE_QUERIES,
    },
    coded_linear::CODED_LINEAR_FIELD,
    Executor, Matrix,
};
use pyo3::{prelude::*, types::PyBytes};
use serde_json::{json, Value};
use std::{sync::OnceLock, time::Instant};
use zeroize::Zeroizing;

fn implementation_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let mut bytes = Vec::new();
        for source in [
            include_bytes!("coded_delegation.rs").as_slice(),
            include_bytes!("../../pllm-core/src/coded_delegation_reference.rs").as_slice(),
            include_bytes!("../../pllm-core/src/coded_linear.rs").as_slice(),
            include_bytes!("../../pllm-core/src/kernels.rs").as_slice(),
            include_bytes!("../../../Cargo.lock").as_slice(),
        ] {
            bytes.extend((source.len() as u64).to_le_bytes());
            bytes.extend(source);
        }
        pllm_types::digest_bytes("pllm.coded_delegation.benchmark.v1", &bytes).to_string()
    })
}

fn projection(rows: usize, columns: usize, queries: usize) -> Result<Value, String> {
    let r = RaaDelegationResources::for_shape(rows, columns)?;
    let (allocation, admitted) = RaaDelegationResources::evaluation_quote(rows, columns, queries)?;
    Ok(json!({
        "rows": rows, "columns": columns, "queries": queries,
        "field": CODED_LINEAR_FIELD,
        "max_batch": RAA_MAX_LIVE_QUERIES,
        "privacy_matrix_bytes": r.privacy_matrix_bytes,
        "verification_matrix_bytes": r.verification_matrix_bytes,
        "code_payload_bytes": r.code_payload_bytes,
        "persistent_client_payload_bytes": r.persistent_payload_bytes,
        "evaluator_weight_bytes": rows * columns,
        "privacy_sparsity": r.privacy_sparsity,
        "serial_query_payload_bytes": 4 * (rows + columns),
        "total_query_payload_bytes": queries * 4 * (rows + columns),
        "field_boundary_payload_estimate_bytes": queries * 4 * (rows + columns),
        "protocol_allocation_estimate_bytes": allocation,
        "admitted": admitted,
        "distance_certified": false, "privacy_certified": false,
        "native_implementation_digest": implementation_digest(),
        "native_version": env!("CARGO_PKG_VERSION"),
    }))
}

#[pyfunction]
fn coded_delegation_projection(rows: usize, columns: usize, queries: usize) -> PyResult<String> {
    projection(rows, columns, queries)
        .map(|r| r.to_string())
        .map_err(invalid)
}

#[pyfunction]
fn coded_delegation_benchmark<'py>(
    py: Python<'py>,
    rows: usize,
    columns: usize,
    queries: usize,
    public_seed: &[u8],
    weights: &[u8],
    inputs: &[u8],
) -> PyResult<(Bound<'py, PyBytes>, String)> {
    let mut metadata = projection(rows, columns, queries).map_err(invalid)?;
    let (output, timings) = coded_evaluation(
        py,
        rows,
        columns,
        queries,
        public_seed,
        weights,
        inputs,
        true,
    )?;
    metadata
        .as_object_mut()
        .expect("projection object")
        .extend(timings);
    Ok((PyBytes::new(py, &output), metadata.to_string()))
}

#[pyfunction]
fn coded_delegation_local<'py>(
    py: Python<'py>,
    rows: usize,
    columns: usize,
    queries: usize,
    public_seed: &[u8],
    weights: &[u8],
    inputs: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let (output, _) = coded_evaluation(
        py,
        rows,
        columns,
        queries,
        public_seed,
        weights,
        inputs,
        false,
    )?;
    Ok(PyBytes::new(py, &output))
}

/// Send only masked field elements to the evaluator. Every claim in the batch
/// is fixed before drawing fresh independent coded-check challenges.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn coded_delegation_batched<'py>(
    py: Python<'py>,
    rows: usize,
    columns: usize,
    queries: usize,
    public_seed: &[u8],
    weights: &[u8],
    inputs: &[u8],
    evaluate: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let seed = validate_inputs(rows, columns, queries, public_seed, weights, inputs)?;
    let reference = py.detach(|| {
        let matrix = Matrix::new(weights, rows, columns).map_err(invalid)?;
        RaaDelegationReference::preprocess(matrix.as_signed_slice(), rows, columns, seed)
            .map_err(invalid)
    })?;
    let mut output = Zeroizing::new(Vec::with_capacity(queries * rows * 4));
    for batch in inputs.chunks(RAA_MAX_LIVE_QUERIES as usize * columns) {
        let (pending, masked) = py.detach(|| {
            let pending = batch
                .chunks_exact(columns)
                .map(|raw| {
                    let input = Zeroizing::new(raw.iter().map(|v| *v as i8).collect::<Vec<_>>());
                    reference.issue(&input).map_err(invalid)
                })
                .collect::<PyResult<Vec<_>>>()?;
            let masked: Vec<_> = pending
                .iter()
                .flat_map(|query| query.masked_input().iter().flat_map(|v| v.to_le_bytes()))
                .collect();
            Ok::<_, PyErr>((pending, masked))
        })?;
        let reply = evaluate.call1((PyBytes::new(py, &masked),))?;
        let claimed = reply.cast::<PyBytes>()?.as_bytes();
        if claimed.len() != pending.len() * rows * 4 {
            return Err(invalid(
                "coded evaluator returned the wrong batch size".into(),
            ));
        }
        py.detach(|| {
            for (query, row) in pending.into_iter().zip(claimed.chunks_exact(rows * 4)) {
                let residues = row
                    .chunks_exact(4)
                    .map(|raw| u32::from_le_bytes(raw.try_into().unwrap()))
                    .collect::<Vec<_>>();
                let decoded = Zeroizing::new(reference.finish(query, &residues).map_err(invalid)?);
                output.extend(decoded.iter().flat_map(|v| v.to_le_bytes()));
            }
            Ok::<_, PyErr>(())
        })?;
        py.check_signals()?;
    }
    Ok(PyBytes::new(py, &output))
}

fn validate_inputs(
    rows: usize,
    columns: usize,
    queries: usize,
    public_seed: &[u8],
    weights: &[u8],
    inputs: &[u8],
) -> PyResult<[u8; 32]> {
    let (_, admitted) =
        RaaDelegationResources::evaluation_quote(rows, columns, queries).map_err(invalid)?;
    if !admitted {
        return Err(invalid(
            "coded reference exceeds 256 MiB allocation or 64M product bound".into(),
        ));
    }
    let seed = public_seed
        .try_into()
        .map_err(|_| invalid("public code seed must contain 32 bytes".into()))?;
    if weights.len() != rows * columns || inputs.len() != queries * columns {
        return Err(invalid(
            "Maverick signed-i8 input/weight shape mismatch".into(),
        ));
    }
    Ok(seed)
}

#[allow(clippy::too_many_arguments)]
fn coded_evaluation(
    py: Python<'_>,
    rows: usize,
    columns: usize,
    queries: usize,
    public_seed: &[u8],
    weights: &[u8],
    inputs: &[u8],
    check_clear: bool,
) -> PyResult<(Zeroizing<Vec<u8>>, serde_json::Map<String, Value>)> {
    let seed = validate_inputs(rows, columns, queries, public_seed, weights, inputs)?;
    let result = py.detach(|| -> PyResult<_> {
        let start = Instant::now();
        let matrix = Matrix::new(weights, rows, columns).map_err(invalid)?;
        let executor = Executor::new(1, true).map_err(invalid)?;
        let reference =
            RaaDelegationReference::preprocess(matrix.as_signed_slice(), rows, columns, seed)
                .map_err(invalid)?;
        let setup = start.elapsed().as_secs_f64();
        let mut output = Zeroizing::new(Vec::with_capacity(queries * rows * 4));
        let (mut issuance, mut evaluation, mut verification, mut clear_time) = (0.0, 0.0, 0.0, 0.0);
        for raw in inputs.chunks_exact(columns) {
            let input = Zeroizing::new(raw.iter().map(|v| *v as i8).collect::<Vec<_>>());
            let start = Instant::now();
            let query = reference.issue(&input).map_err(invalid)?;
            issuance += start.elapsed().as_secs_f64();
            let start = Instant::now();
            let claimed = Zeroizing::new(
                matrix
                    .modular(&executor, query.masked_input(), 1, CODED_LINEAR_FIELD)
                    .map_err(invalid)?,
            );
            evaluation += start.elapsed().as_secs_f64();
            let start = Instant::now();
            let decoded = Zeroizing::new(reference.finish(query, &claimed).map_err(invalid)?);
            verification += start.elapsed().as_secs_f64();
            if check_clear {
                let start = Instant::now();
                let clear = Zeroizing::new(matrix.clear(&executor, &input, 1).map_err(invalid)?);
                clear_time += start.elapsed().as_secs_f64();
                if decoded != clear {
                    return Err(invalid(
                        "Maverick result differs from clear integer kernel".into(),
                    ));
                }
            }
            output.extend(decoded.iter().flat_map(|v| v.to_le_bytes()));
            // query has been consumed before issuing the next vector.
        }
        Ok((
            output,
            serde_json::Map::from_iter([
                ("public_setup_seconds".into(), json!(setup)),
                ("issuance_seconds".into(), json!(issuance)),
                ("evaluation_seconds".into(), json!(evaluation)),
                ("verification_seconds".into(), json!(verification)),
                ("online_seconds".into(), json!(evaluation + verification)),
                ("clear_seconds".into(), json!(clear_time)),
            ]),
        ))
    })?;
    py.check_signals()?;
    Ok(result)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(coded_delegation_projection, module)?)?;
    module.add_function(wrap_pyfunction!(coded_delegation_local, module)?)?;
    module.add_function(wrap_pyfunction!(coded_delegation_batched, module)?)?;
    module.add_function(wrap_pyfunction!(coded_delegation_benchmark, module)?)
}
