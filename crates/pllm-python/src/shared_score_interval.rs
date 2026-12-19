//! Private bindings for score interval issuance and party-local evaluation.

use pllm_core::shared_score_interval::{
    ScoreIntervalExecutor, MAX_SCORE_BATCH_KEYS, MAX_SCORE_COLUMNS, MAX_SCORE_EVALUATE_HMACS,
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyTuple},
};

#[pyclass(name = "_ScoreIntervalExecutor", frozen, module = "pllm._native")]
struct NativeScoreInterval(ScoreIntervalExecutor);

#[pymethods]
impl NativeScoreInterval {
    #[new]
    fn new(py: Python<'_>, threads: usize) -> PyResult<Self> {
        py.detach(|| ScoreIntervalExecutor::new(threads))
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

    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        body: &Bound<'py, PyBytes>,
        party: u8,
        bits: usize,
        opened: &Bound<'py, PyBytes>,
        changes: &Bound<'py, PyBytes>,
        last: u64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let (body, opened, changes) = (body.as_bytes(), opened.as_bytes(), changes.as_bytes());
        let output = py
            .detach(|| self.0.evaluate(body, party, bits, opened, changes, last))
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &output))
    }

    fn evaluate_columns<'py>(
        &self,
        py: Python<'py>,
        body: &Bound<'py, PyBytes>,
        party: u8,
        bits: usize,
        opened: &Bound<'py, PyBytes>,
        columns: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if !(1..=MAX_SCORE_COLUMNS).contains(&columns.len()) {
            return Err(PyValueError::new_err("invalid score interval column count"));
        }
        let columns = columns
            .iter()
            .map(|column| column.extract::<(Bound<'py, PyBytes>, u64)>())
            .collect::<PyResult<Vec<_>>>()?;
        let columns: Vec<_> = columns
            .iter()
            .map(|(changes, last)| (changes.as_bytes(), *last))
            .collect();
        let (body, opened) = (body.as_bytes(), opened.as_bytes());
        let output = py
            .detach(|| self.0.evaluate_columns(body, party, bits, opened, &columns))
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &output))
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeScoreInterval>()?;
    module.add("_SCORE_INTERVAL_MAX_BATCH_KEYS", MAX_SCORE_BATCH_KEYS)?;
    module.add(
        "_SCORE_INTERVAL_MAX_EVALUATE_HMACS",
        MAX_SCORE_EVALUATE_HMACS,
    )?;
    Ok(())
}
