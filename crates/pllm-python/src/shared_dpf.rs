//! Private batch primitive used by Python's one-use PointKeyShare owner.
use pllm_core::shared_dpf::{PrefixExecutor, PrefixKey, MAX_BATCH_KEYS};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyByteArray, PyBytes, PyTuple},
};

#[pyclass(name = "_PointPrefixExecutor", frozen, module = "pllm._native")]
struct PointPrefixExecutor(PrefixExecutor);

#[pymethods]
impl PointPrefixExecutor {
    #[new]
    fn new(py: Python<'_>, threads: usize) -> PyResult<Self> {
        py.detach(|| PrefixExecutor::new(threads))
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    fn expand<'py>(
        &self,
        py: Python<'py>,
        records: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        if !(1..=MAX_BATCH_KEYS).contains(&records.len()) {
            return Err(PyValueError::new_err(
                "Boolean point-key batch requires 1..=256 keys",
            ));
        }
        let keys: Vec<_> = records
            .iter()
            .map(|record| {
                let bytes = record.cast::<PyBytes>()?;
                PrefixKey::parse(bytes.as_bytes()).map_err(PyValueError::new_err)
            })
            .collect::<PyResult<_>>()?;
        let prefixes = py
            .detach(|| self.0.expand(&keys))
            .map_err(PyValueError::new_err)?;
        PyTuple::new(
            py,
            prefixes.iter().map(|prefix| PyByteArray::new(py, prefix)),
        )
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PointPrefixExecutor>()?;
    module.add("_POINT_PREFIX_MAX_BATCH_KEYS", MAX_BATCH_KEYS)?;
    Ok(())
}
