//! Fixed CLEAR fixture adapter, not THOR HE, a profile, or runtime activation.
use pllm_core::polynomial_softmax_reference::{evaluate, Method};
use pyo3::prelude::*;

const CORE: &str = include_str!("../../pllm-core/src/polynomial_softmax_reference.rs");
// Independent transcription: checked against ACTUAL embedded core declaration,
// not used for evaluation. THOR_EXP deliberately remains private in the core.
const COEFFICIENTS: [f64; 16] = [
    9.9999e-1, 9.9999e-1, 5.0002e-1, 1.6667e-1, 4.1653e-2, 8.3316e-3, 1.3920e-3, 1.9871e-4,
    2.4471e-5, 2.7286e-6, 2.9466e-7, 2.6438e-8, 1.4896e-9, 1.2104e-10, 2.0777e-11, 1.3376e-12,
];
const NATIVE_WORKSPACE: usize = 64 * 1024;

fn check_coefficients(source: &str) -> Result<(), &'static str> {
    let marker = "const THOR_EXP: [f64; 16] = [";
    let mut declarations = source.split(marker);
    declarations.next().ok_or("missing coefficient declaration")?;
    let rest = declarations.next().ok_or("missing coefficient declaration")?;
    if declarations.next().is_some() { return Err("ambiguous coefficient declaration"); }
    let (body, _) = rest.split_once("];")
        .ok_or("unterminated coefficient declaration")?;
    let mut count = 0;
    for literal in body.split(',').map(str::trim).filter(|value| !value.is_empty()) {
        if count >= COEFFICIENTS.len() || literal.len() > 32 {
            return Err("invalid coefficient count or literal");
        }
        let value = literal.parse::<f64>().map_err(|_| "invalid coefficient literal")?;
        if value.to_bits() != COEFFICIENTS[count].to_bits() {
            return Err("core coefficient bits changed");
        }
        count += 1;
    }
    if count != 16 { return Err("invalid coefficient count"); }
    Ok(())
}

fn preflight() -> Result<String, &'static str> {
    // Embedded sources are borrowed static bytes. SHA-256 streams over them;
    // never concatenate/copy a source tree into the workspace estimate.
    let sources = [
        CORE.as_bytes(), include_bytes!("polynomial_reference.rs").as_slice(),
        include_bytes!("../../pllm-types/src/lib.rs").as_slice(),
    ];
    if sources.iter().any(|source| source.len() > 1024 * 1024) {
        return Err("embedded numeric dependency exceeds fingerprint bound");
    }
    check_coefficients(CORE)?;
    let mut identities = String::with_capacity(3 * 65);
    for source in sources {
        identities.push_str(&pllm_types::digest_bytes("pllm.polynomial-reference.source.v1", source).to_string());
        identities.push('\n');
    }
    Ok(pllm_types::digest_bytes("pllm.polynomial-reference.implementation.v1", identities.as_bytes()).to_string())
}

#[pyfunction]
fn polynomial_softmax_reference_preflight() -> PyResult<(String, usize)> {
    Ok((preflight().map_err(|e| crate::invalid(e.into()))?, NATIVE_WORKSPACE))
}

#[pyfunction]
fn polynomial_softmax_reference_benchmark() -> PyResult<(Vec<f32>, String)> {
    // Repeat the same bounded check even when called without the Python runner.
    let digest = preflight().map_err(|e| crate::invalid(e.into()))?;
    let output = evaluate(&[-16.0, -2.0, 0.0, 16.0], Method::NormalizedSquaring)
        .map_err(|e| crate::invalid(e.into()))?;
    Ok((output, digest))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(polynomial_softmax_reference_preflight, module)?)?;
    module.add_function(wrap_pyfunction!(polynomial_softmax_reference_benchmark, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_coefficients_fail_closed() {
        assert!(check_coefficients(CORE).is_ok());
        assert!(check_coefficients(&CORE.replacen("9.9999e-1", "9.9998e-1", 1)).is_err());
        assert!(check_coefficients("const THOR_EXP: [f64; 16] = [1.0];").is_err());
        assert!(check_coefficients("").is_err());
    }

    #[test]
    fn fixture_and_core_errors_are_not_reimplemented_or_clipped() {
        let actual = evaluate(&[-16.0, -2.0, 0.0, 16.0], Method::NormalizedSquaring).unwrap();
        assert_eq!(actual.len(), 4);
        assert!(actual.iter().all(|x| x.is_finite() && *x >= 0.0));
        for row in [vec![], vec![f32::NAN], vec![16.01], vec![-16.01]] {
            assert!(evaluate(&row, Method::NormalizedSquaring).is_err());
        }
        assert_eq!(preflight().unwrap(), preflight().unwrap());
    }
}
