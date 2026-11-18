//! Unmounted public numeric fixture, not a decoder/security/source profile.
use pllm_core::field_float::{Block128Geometry, Error};
use pllm_core::field_float::window_linear::{BandScratch, LinearSession, QuantizedInput, SourceWindow};
use pyo3::{prelude::*, types::{PyAny, PyBytes, PyString}};
use std::{mem::size_of, sync::OnceLock, time::Instant};
use zeroize::Zeroize;

const N: usize = 128;
const FIXTURE_FORMULA_VERSION: u32 = 1;
const INPUT_WORK: usize = 384;
const SESSION_WORK: usize = 263_680;
const METADATA_BOUND: usize = 4096;
const NOMINAL_NUMERIC_BYTES: usize = 3850;
const NUMERIC: &str = "field-float-linear.fixture-v1.e4m3fn-positive-bf16-scale-or-direct-bf16.q8-rne.babybear.centered-div65536-direct-bf16";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode { Fp8, Bf16 }
impl Mode {
    fn parse(value: &str) -> Result<Self, Error> {
        match value { "fp8" => Ok(Self::Fp8), "bf16" => Ok(Self::Bf16), _ => Err(Error::Geometry) }
    }
    fn name(self) -> &'static str { match self { Self::Fp8 => "fp8", Self::Bf16 => "bf16" } }
}

// Formula v1, independently reproduced by the Python oracle:
// x[c]: half iff c%3==0; negative iff (c+c/7)%2==1.
// w[r,c]: half iff (r+2*c)%3==0; negative iff (r+c/3+r*c)%2==1.
// FP8 uses E4M3FN +/-{0.5,1}, then the single ORIGINAL block scale 0.5.
// BF16 uses DIRECT +/-{0.5,1}, with no scale and no FP8 encoding.
fn input_word(column: usize) -> u16 {
    (if column % 3 == 0 { 0x3f00 } else { 0x3f80 }) |
        (if (column + column / 7) % 2 == 1 { 0x8000 } else { 0 })
}
fn coefficient(row: usize, column: usize) -> (bool, bool) {
    ((row + 2 * column) % 3 == 0, (row + column / 3 + row * column) % 2 == 1)
}

enum SourceStage { Fp8([u8; 128]), Bf16([u16; 128]) }
impl SourceStage {
    fn clear(&mut self) {
        match self { Self::Fp8(v) => v.zeroize(), Self::Bf16(v) => v.zeroize() }
    }
    fn fill(&mut self, row_start: usize, column_start: usize) {
        for index in 0..128 {
            let (half, negative) = coefficient(row_start + index / 64, column_start + index % 64);
            match self {
                Self::Fp8(v) => v[index] = (if half { 0x30 } else { 0x38 }) | if negative { 0x80 } else { 0 },
                Self::Bf16(v) => v[index] = (if half { 0x3f00 } else { 0x3f80 }) | if negative { 0x8000 } else { 0 },
            }
        }
    }
}

// All private numeric AND serialization backing is wrapper-owned. The source
// enum's tag/alignment are counted by size_of, not hidden in the nominal sum.
struct Workspace {
    input: [u16; N], prepared: [u32; N], band_input: [u32; N], sums: [u32; 2],
    coefficients: [i64; 128], source: SourceStage, scale: [u16; 1],
    fields: [u32; N], field_output: [u32; N], bf16_output: [u16; N],
    field_bytes: [u8; 512], bf16_bytes: [u8; 256],
}
impl Workspace {
    fn new(mode: Mode) -> Self {
        Self {
            input: [0; N], prepared: [0; N], band_input: [0; N], sums: [0; 2],
            coefficients: [0; 128], source: match mode {
                Mode::Fp8 => SourceStage::Fp8([0; 128]), Mode::Bf16 => SourceStage::Bf16([0; 128]),
            }, scale: [0; 1], fields: [0; N], field_output: [0; N], bf16_output: [0; N],
            field_bytes: [0; 512], bf16_bytes: [0; 256],
        }
    }
    fn clear(&mut self) {
        self.input.zeroize(); self.prepared.zeroize(); self.band_input.zeroize();
        self.sums.zeroize(); self.coefficients.zeroize(); self.source.clear(); self.scale.zeroize();
        self.fields.zeroize(); self.field_output.zeroize(); self.bf16_output.zeroize();
        self.field_bytes.zeroize(); self.bf16_bytes.zeroize();
    }
}
struct Wipe<'a>(&'a mut Workspace);
impl Drop for Wipe<'_> { fn drop(&mut self) { self.0.clear(); } }
fn with_workspace<T, E>(backing: &mut Workspace, action: impl FnOnce(&mut Workspace) -> Result<T, E>) -> Result<T, E> {
    let guard = Wipe(backing);
    action(&mut *guard.0)
}

fn preflight(session_budget: usize, input_budget: usize) -> Result<Block128Geometry, Error> {
    let geometry = Block128Geometry::new(N, N)?;
    // Quote/check only, BEFORE wrapper buffer growth. Actual core deductions and
    // guards remain unchanged. No OriginalSource funding/reservation is claimed.
    if LinearSession::required_work(geometry)? > session_budget || INPUT_WORK > input_budget {
        return Err(Error::WorkLimit);
    }
    Ok(geometry)
}

// row_end is an internal coverage boundary, used by unit tests to exercise the
// real incomplete-session failure; never exposed through the Python API.
fn contract(b: &mut Workspace, geometry: Block128Geometry, row_end: usize) -> Result<(f64, f64, f64), Error> {
    let setup = Instant::now();
    for (column, word) in b.input.iter_mut().enumerate() { *word = input_word(column); }
    // Scale exists only for FP8 import, never for the direct BF16 path.
    b.scale[0] = if matches!(&b.source, SourceStage::Fp8(_)) { 0x3f00 } else { 0 };
    let prepared = QuantizedInput::new(geometry, &b.input, &mut b.prepared, INPUT_WORK)?;
    let setup_seconds = setup.elapsed().as_secs_f64();
    let evaluation = Instant::now();
    let mut session = LinearSession::new(&prepared, &mut b.fields, &mut b.field_output, &mut b.bf16_output, SESSION_WORK)?;
    for row_start in (0..row_end).step_by(2) {
        let mut band = session.band(geometry, &prepared, row_start, 2, BandScratch {
            input: &mut b.band_input, sums: &mut b.sums, coefficients: &mut b.coefficients,
        })?;
        for column_start in [0, 64] {
            b.source.fill(row_start, column_start);
            let window = SourceWindow { row_start, rows: 2, column_start, columns: 64 };
            band = match &b.source {
                SourceStage::Fp8(weights) => band.append_fp8(window, weights, &b.scale)?,
                SourceStage::Bf16(words) => band.append_bf16(window, words)?,
            };
        }
        session = band.finish()?;
    }
    let evaluation_seconds = evaluation.elapsed().as_secs_f64();
    let finish = Instant::now();
    let completed = session.finish()?; // mandatory before ANY serialization
    for (chunk, word) in b.field_bytes.chunks_exact_mut(4).zip(completed.field) { chunk.copy_from_slice(&word.to_le_bytes()); }
    for (chunk, word) in b.bf16_bytes.chunks_exact_mut(2).zip(completed.bf16) { chunk.copy_from_slice(&word.to_le_bytes()); }
    let finish_seconds = finish.elapsed().as_secs_f64();
    // Session/band owners have gone; prepared drops before its backing guard.
    drop(prepared);
    Ok((setup_seconds, evaluation_seconds, finish_seconds))
}

fn implementation_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let sources = [
            include_bytes!("field_float_linear.rs").as_slice(),
            include_bytes!("../../pllm-core/src/field_float.rs").as_slice(),
            include_bytes!("../../pllm-core/src/field_float/window_linear.rs").as_slice(),
            include_bytes!("../../pllm-core/src/fixed_point.rs").as_slice(),
            include_bytes!("../../pllm-core/src/coded_linear.rs").as_slice(),
        ];
        let mut identities = String::new();
        for source in sources {
            identities.push_str(&pllm_types::digest_bytes("pllm.field-float-linear.source.v1", source).to_string());
            identities.push('\n');
        }
        pllm_types::digest_bytes("pllm.field-float-linear.implementation.v1", identities.as_bytes()).to_string()
    })
}
fn native_error(error: Error) -> PyErr { crate::invalid(error.to_string()) }

#[pyfunction]
fn field_float_linear_benchmark<'py>(py: Python<'py>, mode: &Bound<'_, PyAny>)
    -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyString>)>
{
    // Exact type and bounded character count BEFORE requesting UTF-8/extraction.
    // Rejected huge strings never enter an error message or UTF-8 cache growth.
    if !mode.is_exact_instance_of::<PyString>() || !matches!(mode.len()?, 3 | 4) {
        return Err(crate::invalid("mode must be exact literal fp8 or bf16".into()));
    }
    let mode = Mode::parse(mode.extract::<&str>()?)
        .map_err(|_| crate::invalid("mode must be exact literal fp8 or bf16".into()))?;
    let geometry = preflight(SESSION_WORK, INPUT_WORK).map_err(native_error)?;
    let mut backing = Workspace::new(mode);
    with_workspace(&mut backing, |b| {
        let (setup, evaluation, finish) = contract(b, geometry, N).map_err(native_error)?;
        // Estimate includes numeric backing, enum alignment, serialization,
        // accepted Python copies and explicit metadata construction/overlap.
        // Not a physical allocation cap, full-wrapper 64MiB proof or RSS bound.
        let estimate = size_of::<Workspace>() + 768 + 6 * METADATA_BOUND;
        let metadata = serde_json::json!({
            "mode": mode.name(), "rows": N, "columns": N, "outputs": N,
            "fixture_formula_version": FIXTURE_FORMULA_VERSION, "numeric_profile": NUMERIC,
            "input_preparation_work": INPUT_WORK, "session_required_work": SESSION_WORK,
            "bands": 64, "windows": 128, "maximum_staged_coefficients": 128,
            "fixture_absolute_dot_bound": 8388608,
            "nominal_numeric_buffer_bytes": NOMINAL_NUMERIC_BYTES,
            "workspace_including_serialization_bytes": size_of::<Workspace>(),
            "native_serialization_bytes_in_workspace": 768, "python_output_copy_bytes": 768,
            "metadata_bound_bytes": METADATA_BOUND, "metadata_overlap_estimate_bytes": 5 * METADATA_BOUND,
            "metadata_construction_estimate_bytes": METADATA_BOUND,
            "protocol_allocation_estimate_bytes": estimate,
            "public_setup_seconds": setup, "evaluation_seconds": evaluation,
            "finish_seconds": finish, "actual_transport_frames": 0,
            "native_implementation_digest": implementation_digest(),
            "native_version": env!("CARGO_PKG_VERSION")
        }).to_string();
        if metadata.len() > METADATA_BOUND { return Err(native_error(Error::Capacity)); }
        let metadata_python = PyString::new(py, &metadata);
        // Public accepted bytes intentionally survive private backing cleanup.
        Ok((PyBytes::new(py, &b.field_bytes), PyBytes::new(py, &b.bf16_bytes), metadata_python))
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(field_float_linear_benchmark, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn assert_cleared(b: &Workspace) {
        assert!(b.input.iter().all(|&v| v == 0)); assert!(b.prepared.iter().all(|&v| v == 0));
        assert!(b.band_input.iter().all(|&v| v == 0)); assert_eq!(b.sums, [0; 2]);
        assert!(b.coefficients.iter().all(|&v| v == 0)); assert_eq!(b.scale, [0]);
        match &b.source {
            SourceStage::Fp8(v) => assert!(v.iter().all(|&v| v == 0)),
            SourceStage::Bf16(v) => assert!(v.iter().all(|&v| v == 0)),
        }
        assert!(b.fields.iter().all(|&v| v == 0)); assert!(b.field_output.iter().all(|&v| v == 0));
        assert!(b.bf16_output.iter().all(|&v| v == 0)); assert!(b.field_bytes.iter().all(|&v| v == 0));
        assert!(b.bf16_bytes.iter().all(|&v| v == 0));
    }
    fn poison(b: &mut Workspace) {
        b.input.fill(7); b.prepared.fill(7); b.band_input.fill(7); b.sums.fill(7);
        b.coefficients.fill(7); b.scale.fill(7); b.fields.fill(7); b.field_output.fill(7);
        b.bf16_output.fill(7); b.field_bytes.fill(7); b.bf16_bytes.fill(7);
        match &mut b.source { SourceStage::Fp8(v) => v.fill(7), SourceStage::Bf16(v) => v.fill(7) }
    }
    #[test]
    fn modes_preflight_and_nominal_sizes() {
        assert_eq!(Mode::parse("fp8"), Ok(Mode::Fp8)); assert_eq!(Mode::parse("bf16"), Ok(Mode::Bf16));
        for invalid in ["", "FP8", "bf16 ", "fp8\0"] { assert!(Mode::parse(invalid).is_err()); }
        let g = preflight(SESSION_WORK, INPUT_WORK).unwrap();
        assert_eq!(LinearSession::required_work(g), Ok(SESSION_WORK));
        assert_eq!(preflight(SESSION_WORK - 1, INPUT_WORK), Err(Error::WorkLimit));
        assert_eq!(preflight(SESSION_WORK, INPUT_WORK - 1), Err(Error::WorkLimit));
        assert_eq!(256 + 512 + 512 + 8 + 1024 + 256 + 2 + 512 + 512 + 256, NOMINAL_NUMERIC_BYTES);
    }
    #[test]
    fn complete_outputs_and_whole_backing_cleanup() {
        for mode in [Mode::Fp8, Mode::Bf16] {
            let mut b = Workspace::new(mode);
            poison(&mut b);
            let accepted = with_workspace(&mut b, |b| {
                contract(b, preflight(SESSION_WORK, INPUT_WORK)?, N)?;
                assert!(b.field_output.iter().any(|&v| v != 0));
                assert_eq!(b.field_bytes.len(), 512); assert_eq!(b.bf16_bytes.len(), 256);
                Ok::<_, Error>((b.field_bytes, b.bf16_bytes))
            }).unwrap();
            assert_cleared(&b);
            assert!(accepted.0.iter().any(|&v| v != 0));
        }
    }
    #[test]
    fn incomplete_session_never_serializes_and_error_wipes_full_capacity() {
        for mode in [Mode::Fp8, Mode::Bf16] {
            let mut b = Workspace::new(mode); poison(&mut b);
            let result = with_workspace(&mut b, |b| {
                let result = contract(b, preflight(SESSION_WORK, INPUT_WORK)?, 2);
                assert_eq!(b.field_output, [7; N]); assert_eq!(b.bf16_output, [7; N]);
                assert_eq!(b.field_bytes, [7; 512]); assert_eq!(b.bf16_bytes, [7; 256]);
                result
            });
            assert_eq!(result, Err(Error::Incomplete)); assert_cleared(&b);
        }
    }
    #[test]
    fn preflight_failure_drop_and_unwind_wipe_borrowed_arrays() {
        for mode in [Mode::Fp8, Mode::Bf16] {
            let mut b = Workspace::new(mode); poison(&mut b);
            let result = with_workspace(&mut b, |_| preflight(0, 0));
            assert_eq!(result, Err(Error::WorkLimit)); assert_cleared(&b);
            poison(&mut b); { let _guard = Wipe(&mut b); } assert_cleared(&b);
            poison(&mut b);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _: Result<(), Error> = with_workspace(&mut b, |b| {
                    contract(b, preflight(SESSION_WORK, INPUT_WORK)?, N)?;
                    panic!("private helper unwind after completed session");
                });
            }));
            assert!(result.is_err()); assert_cleared(&b);
        }
    }
}
