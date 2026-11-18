//! Fixed public Q11 linear-core fixture. No decoder, transport or lookup timing.
use pllm_core::gkm::{self, Client, FloatTable, I16Matrix, Publication, PublicationResources, Stage, Step, Worker};
use pyo3::{prelude::*, types::{PyAny, PyBool, PyBytes, PyInt}};
use std::{sync::{Arc, OnceLock}, time::Instant};

const ID: [u8; 32] = [71; 32];
const CONTEXT: [u8; 32] = [80; 32];
const METADATA_BOUND: usize = 16_384;
// Conservative standalone wrapper workspace, not an allocator/RSS measurement.
// Includes fixed fixture stack (1024), digest text/handles, JSON construction,
// and metadata Rust + Python Unicode overlap (at most 4 bytes/code point).
const WRAPPER_WORKSPACE: usize = 262_144;

fn implementation_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let sources = [
            include_bytes!("gkm_primitive.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/mod.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/numeric.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/lookup.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/payload.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/capacity.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/publication.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/publication_wire.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/window.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/seeded.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/seeded_window.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/wire.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/batch.rs").as_slice(),
            include_bytes!("../../pllm-core/src/gkm/batch_wire.rs").as_slice(),
        ];
        // Hash each static source independently; no copied source-tree workspace.
        let mut identities = String::new();
        for source in sources {
            identities.push_str(&pllm_types::digest_bytes("pllm.gkm.primitive.source.v1", source).to_string());
            identities.push('\n');
        }
        pllm_types::digest_bytes("pllm.gkm.primitive.implementation.v1", identities.as_bytes()).to_string()
    })
}

struct Fixture {
    matrix: I16Matrix,
    _table: FloatTable,
    input: [i64; 8],
    publication: Arc<Publication>,
    client: Client,
    quote: PublicationResources,
    allocation_quote: usize,
}

fn fixture(n: usize) -> Result<Fixture, gkm::Error> {
    if !matches!(n, 2 | 8) { return Err(gkm::Error::Shape); }
    // Geometry quote only. Standalone matrix/table allocations occur BEFORE
    // publish reserves its process envelope; no OriginalSource prepayment claim.
    let quote = PublicationResources::for_shapes(&[(n, n)], 1, 1)?;
    // Validate wrapper geometry/workspace before any growing fixture buffers.
    if WRAPPER_WORKSPACE < 1024 + 5 * METADATA_BOUND + 4096 {
        return Err(gkm::Error::Limit);
    }
    let allocation_quote = quote.admitted_payload_bytes.checked_add(WRAPPER_WORKSPACE)
        .and_then(|bytes| bytes.checked_add(24 * n)).ok_or(gkm::Error::Limit)?;
    let mut weights = [0i16; 64];
    let mut input = [0i64; 8];
    let bounds = [1u64 << 31; 8];
    let xbits = if n == 2 {
        [0x46000000, 0x3a400000, 0, 0, 0, 0, 0, 0]
    } else {
        [0x46000000, 0x3a400000, 0xba400000, 0x3a400000,
         0xba400000, 0x3a400000, 0xba400000, 0x3a400000]
    };
    for j in 0..n { input[j] = gkm::encode_input(f64::from(f32::from_bits(xbits[j])))?; }
    for i in 0..n {
        let row = if n == 2 {
            [0x3a400000, 0x3a000000, 0, 0, 0, 0, 0, 0]
        } else {
            [0x3a400000, 0x3a000000, 0xba000000, 0x3a000000,
             0xba000000, 0x3a000000, 0xba000000,
             [0x3a000000, 0x3a800000, 0x3ac00000, 0x3b000000][i / 2]]
        };
        for j in 0..n {
            let bits = row[j] ^ if i % 2 == 1 { 0x80000000 } else { 0 };
            weights[i * n + j] = gkm::encode_weight(f64::from(f32::from_bits(bits)))?;
        }
    }
    let matrix = I16Matrix::from_encoded(n, n, &weights[..n * n], &bounds[..n])?;
    let table = FloatTable::from_le_bytes(1, 1, &0u32.to_le_bytes())?;
    let publication = Arc::new(Publication::publish(CONTEXT, &[Stage { id: ID, matrix: &matrix }], &table)?);
    // Retained local trusted publisher pin, NOT remote publisher authentication.
    let owner_digest = publication.digest();
    let client = Client::new(Arc::clone(&publication), owner_digest)?;
    Ok(Fixture { matrix, _table: table, input, publication, client, quote, allocation_quote })
}

fn native_error(error: gkm::Error) -> PyErr { crate::invalid(error.to_string()) }

#[pyfunction]
fn gkm_primitive_benchmark<'py>(
    py: Python<'py>, size: &Bound<'_, PyAny>, seeded: &Bound<'_, PyAny>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, pyo3::types::PyString>)> {
    // Exact Python scalar checks precede extraction, fixture allocation or entropy.
    if !size.is_exact_instance_of::<PyInt>() || !seeded.is_exact_instance_of::<PyBool>() {
        return Err(crate::invalid("GKM primitive requires exact int size and exact bool seeded".into()));
    }
    let n = size.extract::<usize>()?;
    if !matches!(n, 2 | 8) { return Err(crate::invalid("GKM primitive size must be 2 or 8".into())); }
    let seeded = seeded.extract::<bool>()?;
    let setup = Instant::now();
    let fixture = fixture(n).map_err(native_error)?;
    let setup_ns = setup.elapsed().as_nanos();
    let implementation = implementation_digest();
    if implementation.len() > 256 || gkm::NUMERIC_PROFILE.len() > 256 {
        return Err(native_error(gkm::Error::Limit));
    }
    let issuance = Instant::now();
    let (window, mut worker) = if seeded {
        let (window, worker) = fixture.client.begin_seeded(CONTEXT, &[Step::Linear(ID)]).map_err(native_error)?;
        (window, Some(worker))
    } else {
        (fixture.client.begin(CONTEXT, &[Step::Linear(ID)]).map_err(native_error)?, None)
    };
    let issuance_ns = issuance.elapsed().as_nanos();
    let online = Instant::now();
    let sharing = Instant::now();
    let pending = window.linear(&fixture.input[..n]).map_err(native_error)?;
    let sharing_ns = sharing.elapsed().as_nanos();
    let evaluation = Instant::now();
    let first = fixture.matrix.evaluate(&pending.share(Worker::Zero));
    let mut evaluation_ns = evaluation.elapsed().as_nanos();
    let verification = Instant::now();
    let half = pending.freeze_first(first).map_err(native_error)?;
    let mut verification_ns = verification.elapsed().as_nanos();
    let evaluation = Instant::now();
    let second = match worker.as_mut() {
        Some(worker) => worker.evaluate_linear(&fixture.matrix, &half.remaining_share()),
        None => fixture.matrix.evaluate(&half.remaining_share()),
    };
    evaluation_ns += evaluation.elapsed().as_nanos();
    let verification = Instant::now();
    let accepted = half.freeze_second(second).and_then(|window| window.finish()).map_err(native_error)?;
    verification_ns += verification.elapsed().as_nanos();
    let mut signed = Vec::new();
    let mut floats = Vec::new();
    signed.try_reserve_exact(8 * n).map_err(|_| native_error(gkm::Error::Allocation))?;
    floats.try_reserve_exact(4 * n).map_err(|_| native_error(gkm::Error::Allocation))?;
    for value in accepted.signed_linear_output() { signed.extend_from_slice(&value.to_le_bytes()); }
    for value in accepted.values() { floats.extend_from_slice(&value.to_bits().to_le_bytes()); }
    let signed_python = PyBytes::new(py, &signed);
    let floats_python = PyBytes::new(py, &floats);
    // Online includes accepted output serialization + both Python byte copies.
    // Metadata serialization is separate; putting its own final elapsed time in
    // itself would be recursive. Outer Python call CPU includes all metadata.
    let online_ns = online.elapsed().as_nanos();
    let source_backing = fixture.quote.source_weight_bytes + fixture.quote.source_bound_bytes + fixture.quote.source_table_bytes;
    // Source backing counted ONCE inside core quote, not added a second time.
    let estimate = fixture.allocation_quote;
    let metadata = serde_json::json!({
        "size": n, "seeded": seeded, "numeric_profile": gkm::NUMERIC_PROFILE,
        "native_implementation_digest": implementation, "native_version": env!("CARGO_PKG_VERSION"),
        "public_setup_ns": setup_ns, "issuance_ns": issuance_ns,
        "input_sharing_ns": sharing_ns, "evaluation_ns": evaluation_ns,
        "verification_ns": verification_ns, "online_ns": online_ns,
        "core_publication_quote_bytes": fixture.quote.admitted_payload_bytes,
        "source_backing_bytes_in_core_quote": source_backing,
        "wrapper_workspace_quote_bytes": WRAPPER_WORKSPACE,
        "fixture_stack_bound_bytes_in_wrapper": 1024,
        "native_output_buffer_bytes": 12 * n, "python_output_copy_bytes": 12 * n,
        "metadata_bound_bytes": METADATA_BOUND,
        "metadata_rust_and_python_overlap_bound_bytes_in_wrapper": 5 * METADATA_BOUND,
        "protocol_allocation_estimate_bytes": estimate,
        "logical_input_share_payload_estimate_bytes": if seeded { 8 * n } else { 16 * n },
        "logical_worker_reply_payload_estimate_bytes": 16 * n,
        "actual_transport_frames": 0
    }).to_string();
    if metadata.len() > METADATA_BOUND { return Err(native_error(gkm::Error::Limit)); }
    // Force Unicode conversion while accepted lease/publication remain alive.
    // Returning String would otherwise convert only after local owners drop.
    let metadata_python = pyo3::types::PyString::new(py, &metadata);
    assert_eq!(fixture.publication.live_windows(), 1);
    // Return owned Python metadata below; owner remains alive through conversion.
    let result = (signed_python, floats_python, metadata_python);
    drop(accepted);
    Ok(result)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(gkm_primitive_benchmark, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_burns_request_identity_without_refund() {
        let f = fixture(2).unwrap();
        let first = f.client.begin(CONTEXT, &[Step::Linear(ID)]).unwrap();
        let first_id = first.request_id();
        drop(first);
        let next = f.client.begin(CONTEXT, &[Step::Linear(ID)]).unwrap();
        assert_ne!(first_id, next.request_id());
        assert_eq!(f.publication.live_windows(), 1);
        drop(next);
        assert_eq!(f.publication.live_windows(), 0);
    }

    #[test]
    fn duplicate_response_slot_poison_consumes_pending() {
        let f = fixture(2).unwrap();
        let pending = f.client.begin(CONTEXT, &[Step::Linear(ID)]).unwrap().linear(&f.input[..2]).unwrap();
        let first = f.matrix.evaluate(&pending.share(Worker::Zero));
        assert!(f.matrix.evaluate(&pending.share(Worker::Zero)).is_err());
        assert!(pending.freeze_first(first).is_err());
        assert_eq!(f.publication.live_windows(), 0);
    }

    #[test]
    fn first_failure_consumes_pending_and_releases_live_lease() {
        let f = fixture(2).unwrap();
        let pending = f.client.begin(CONTEXT, &[Step::Linear(ID)]).unwrap().linear(&f.input[..2]).unwrap();
        assert!(pending.freeze_first(Err(gkm::Error::Shape)).is_err());
        assert_eq!(f.publication.live_windows(), 0);
    }

    #[test]
    fn second_failure_consumes_half_and_releases_live_lease() {
        let f = fixture(2).unwrap();
        let pending = f.client.begin(CONTEXT, &[Step::Linear(ID)]).unwrap().linear(&f.input[..2]).unwrap();
        let reply = f.matrix.evaluate(&pending.share(Worker::Zero));
        let half = pending.freeze_first(reply).unwrap();
        assert!(half.freeze_second(Err(gkm::Error::Shape)).is_err());
        assert_eq!(f.publication.live_windows(), 0);
    }

    #[test]
    fn cancelled_response_keeps_reservation_until_drop() {
        let f = fixture(2).unwrap();
        let pending = f.client.begin(CONTEXT, &[Step::Linear(ID)]).unwrap().linear(&f.input[..2]).unwrap();
        let reply = f.matrix.evaluate(&pending.share(Worker::Zero)).unwrap();
        drop(pending);
        assert_eq!(f.publication.live_windows(), 1);
        drop(reply);
        assert_eq!(f.publication.live_windows(), 0);
    }

    #[test]
    fn seeded_worker_drop_cancels_pending_and_retains_custody() {
        let f = fixture(2).unwrap();
        let (window, worker) = f.client.begin_seeded(CONTEXT, &[Step::Linear(ID)]).unwrap();
        let pending = window.linear(&f.input[..2]).unwrap();
        drop(worker);
        let reply = f.matrix.evaluate(&pending.share(Worker::Zero));
        assert!(pending.freeze_first(reply).is_err());
        assert_eq!(f.publication.live_windows(), 0);
    }

    #[test]
    fn accepted_owner_holds_reservation_through_copy() {
        let f = fixture(2).unwrap();
        let pending = f.client.begin(CONTEXT, &[Step::Linear(ID)]).unwrap().linear(&f.input[..2]).unwrap();
        let reply = f.matrix.evaluate(&pending.share(Worker::Zero));
        let half = pending.freeze_first(reply).unwrap();
        let reply = f.matrix.evaluate(&half.remaining_share());
        let accepted = half.freeze_second(reply).unwrap().finish().unwrap();
        let copied = accepted.signed_linear_output().to_vec();
        assert_eq!(copied, [33554434, -33554434]);
        assert_eq!(f.publication.live_windows(), 1);
        drop(accepted);
        assert_eq!(f.publication.live_windows(), 0);
    }
}
