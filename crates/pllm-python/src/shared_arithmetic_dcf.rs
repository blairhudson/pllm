//! Private kernels used by the trusted dealer and Python's one-use DCF owner.

use pllm_core::shared_arithmetic_dcf::{ArithmeticExecutor, MAX_BATCH_KEYS};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

#[pyclass(name = "_ArithmeticDcfExecutor", frozen, module = "pllm._native")]
struct ArithmeticDcfExecutor(ArithmeticExecutor);

#[pymethods]
impl ArithmeticDcfExecutor {
    #[new]
    fn new(py: Python<'_>, threads: usize) -> PyResult<Self> {
        py.detach(|| ArithmeticExecutor::new(threads))
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    fn issue<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyBytes>,
        bits: usize,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let points = points.as_bytes();
        let [left, right] = py
            .detach(|| self.0.issue(points, bits))
            .map_err(PyValueError::new_err)?;
        Ok((PyBytes::new(py, &left), PyBytes::new(py, &right)))
    }

    fn issue_wide<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyBytes>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let points = points.as_bytes();
        let [left, right] = py
            .detach(|| self.0.issue_wide(points))
            .map_err(PyValueError::new_err)?;
        Ok((PyBytes::new(py, &left), PyBytes::new(py, &right)))
    }

    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        body: &Bound<'py, PyBytes>,
        party: u8,
        bits: usize,
        queries: &Bound<'py, PyBytes>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        // Immutable Python bytes stay pinned by the arguments while detached.
        let (body, queries) = (body.as_bytes(), queries.as_bytes());
        let output = py
            .detach(|| self.0.evaluate(body, party, bits, queries))
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &output))
    }

    fn evaluate_wide<'py>(
        &self,
        py: Python<'py>,
        body: &Bound<'py, PyBytes>,
        party: u8,
        queries: &Bound<'py, PyBytes>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let (body, queries) = (body.as_bytes(), queries.as_bytes());
        let output = py
            .detach(|| self.0.evaluate_wide(body, party, queries))
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &output))
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ArithmeticDcfExecutor>()?;
    module.add("_ARITHMETIC_DCF_MAX_BATCH_KEYS", MAX_BATCH_KEYS)?;
    Ok(())
}
