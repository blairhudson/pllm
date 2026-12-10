//! Generated-control bindings for dealer-issued centered-lift endpoints.
use pllm_garble::{
    shared_centered_lift::{issue_centered_lift, CenteredLiftParty},
    shared_circuit::Progress,
    shared_rescale_reference::Context,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

fn digest(raw: &[u8]) -> PyResult<[u8; 32]> {
    raw.try_into()
        .map_err(|_| PyValueError::new_err("centered lift requires 32-byte digests"))
}

fn protocol_error(error: impl std::fmt::Debug) -> PyErr {
    PyValueError::new_err(format!("centered lift: {error:?}"))
}

#[pyclass]
struct GeneratedCenteredLiftEndpoint {
    inner: Option<CenteredLiftParty>,
    role: u8,
    context: Context,
    modulus: u32,
    factor: u32,
    shift: usize,
}

#[pymethods]
impl GeneratedCenteredLiftEndpoint {
    fn cancel(&mut self) {
        if let Some(mut party) = self.inner.take() {
            party.cancel();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn start<'py>(
        &mut self,
        py: Python<'py>,
        role: u8,
        residue: u32,
        modulus: u32,
        factor: u32,
        shift: usize,
        plan: &[u8],
        session: &[u8],
        operation: &[u8],
        lane: u64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let mut party = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("centered lift endpoint retired"))?;
        if (role, modulus, factor, shift, lane)
            != (
                self.role,
                self.modulus,
                self.factor,
                self.shift,
                self.context.first_tensor_index,
            )
            || plan != self.context.plan
            || session != self.context.session
            || operation != self.context.operation
        {
            party.cancel();
            return Err(PyValueError::new_err("centered lift endpoint binding differs"));
        }
        let frame = py.detach(|| party.start(residue)).map_err(protocol_error)?;
        self.inner = Some(party);
        Ok(PyBytes::new(py, &frame))
    }

    fn advance<'py>(
        &mut self,
        py: Python<'py>,
        frame: &Bound<'_, PyBytes>,
    ) -> PyResult<(Option<Bound<'py, PyBytes>>, Option<u64>)> {
        let mut party = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("centered lift endpoint retired"))?;
        let frame = frame.as_bytes();
        match py.detach(|| party.advance(frame)).map_err(protocol_error)? {
            Progress::Open(frame) => {
                self.inner = Some(party);
                Ok((Some(PyBytes::new(py, &frame)), None))
            }
            Progress::Complete(words) => match words.as_slice() {
                [word] => Ok((None, Some(*word))),
                _ => Err(PyValueError::new_err("unexpected centered lift output width")),
            },
        }
    }
}

#[pyfunction]
fn generated_centered_lift_issue(
    py: Python<'_>,
    modulus: u32,
    factor: u32,
    shift: usize,
    plan: &[u8],
    session: &[u8],
    operation: &[u8],
    lane: u64,
) -> PyResult<(GeneratedCenteredLiftEndpoint, GeneratedCenteredLiftEndpoint)> {
    let context = Context {
        plan: digest(plan)?,
        session: digest(session)?,
        operation: digest(operation)?,
        first_tensor_index: lane,
    };
    let ([a, b], _) = py
        .detach(|| issue_centered_lift(modulus, factor, shift, context))
        .map_err(protocol_error)?;
    let endpoint = |role, party| GeneratedCenteredLiftEndpoint {
        inner: Some(party),
        role,
        context,
        modulus,
        factor,
        shift,
    };
    Ok((endpoint(0, a), endpoint(1, b)))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(generated_centered_lift_issue, module)?)?;
    Ok(())
}
