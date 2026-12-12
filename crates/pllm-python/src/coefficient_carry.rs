//! In-process generated carry fixture. Material and pending shares stay in
//! this owner until the enclosing fixture authorizes a joint release.
use pllm_garble::{
    shared_circuit::Progress,
    shared_coefficient_carry::{
        issue_generated_coefficient_carry, CoefficientCarryMaterial, CoefficientCarryParty,
        CoefficientCarryRole,
    },
    shared_rescale_reference::Context,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use zeroize::Zeroizing;

const LANES: usize = 256;
const ROLES: [CoefficientCarryRole; 2] =
    [CoefficientCarryRole::Client, CoefficientCarryRole::Provider];

fn refused() -> PyErr {
    PyValueError::new_err("generated carry block refused")
}

struct Lane {
    context: Context,
    material: [Option<CoefficientCarryMaterial>; 2],
    parties: [Option<CoefficientCarryParty>; 2],
}

#[derive(Default)]
struct Block {
    lane: Option<Lane>,
    pending: [Zeroizing<Vec<u64>>; 2],
}

#[pyclass]
struct GeneratedCoefficientCarry {
    block: Option<Block>,
}

impl GeneratedCoefficientCarry {
    fn transition<T>(&mut self, f: impl FnOnce(&mut Block) -> PyResult<T>) -> PyResult<T> {
        let mut block = self.block.take().ok_or_else(refused)?;
        let result = f(&mut block)?;
        self.block = Some(block);
        Ok(result)
    }
}

#[pymethods]
impl GeneratedCoefficientCarry {
    fn issue(
        &mut self,
        py: Python<'_>,
        plan: &[u8],
        channel: &[u8],
        operation: &[u8],
    ) -> PyResult<()> {
        self.transition(|block| {
            let ordinal = block.pending[0].len();
            if block.lane.is_some() || ordinal != block.pending[1].len() || ordinal >= LANES {
                return Err(refused());
            }
            let context = Context {
                plan: plan.try_into().map_err(|_| refused())?,
                session: channel.try_into().map_err(|_| refused())?,
                operation: operation.try_into().map_err(|_| refused())?,
                first_tensor_index: ordinal as u64,
            };
            let (material, _) = py
                .detach(move || issue_generated_coefficient_carry(context))
                .map_err(|_| refused())?;
            block.lane = Some(Lane {
                context,
                material: material.map(Some),
                parties: [None, None],
            });
            Ok(())
        })
    }

    fn claim(&mut self, role: usize, operation: &[u8]) -> PyResult<()> {
        self.transition(|block| {
            let lane = block.lane.as_mut().ok_or_else(refused)?;
            if operation != lane.context.operation {
                return Err(refused());
            }
            let material = lane
                .material
                .get_mut(role)
                .and_then(Option::take)
                .ok_or_else(refused)?;
            lane.parties[role] = Some(
                material
                    .import(ROLES[role], lane.context)
                    .map_err(|_| refused())?,
            );
            Ok(())
        })
    }

    fn start<'py>(
        &mut self,
        py: Python<'py>,
        role: usize,
        words: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.transition(|block| {
            let lane = block.lane.as_mut().ok_or_else(refused)?;
            let party = lane
                .parties
                .get_mut(role)
                .and_then(Option::as_mut)
                .ok_or_else(refused)?;
            let words = words.extract::<[u64; 3]>().map_err(|_| refused())?;
            let frame = party.start(&words).map_err(|_| refused())?;
            Ok(PyBytes::new(py, &frame))
        })
    }

    fn advance<'py>(
        &mut self,
        py: Python<'py>,
        role: usize,
        frame: &[u8],
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        self.transition(|block| {
            let lane = block.lane.as_mut().ok_or_else(refused)?;
            let mut party = lane
                .parties
                .get_mut(role)
                .and_then(Option::take)
                .ok_or_else(refused)?;
            match party.advance(frame).map_err(|_| refused())? {
                Progress::Open(frame) => {
                    lane.parties[role] = Some(party);
                    Ok(Some(PyBytes::new(py, &frame)))
                }
                Progress::Complete(words) => {
                    let [word] = words.as_slice() else {
                        return Err(refused());
                    };
                    block.pending[role].push(*word);
                    if block.pending[0].len() == block.pending[1].len() {
                        block.lane = None;
                    }
                    Ok(None)
                }
            }
        })
    }

    fn release(&mut self) -> PyResult<(Vec<u64>, Vec<u64>)> {
        let block = self.block.take().ok_or_else(refused)?;
        if block.lane.is_some() || block.pending.iter().any(|words| words.len() != LANES) {
            return Err(refused());
        }
        Ok((block.pending[0].to_vec(), block.pending[1].to_vec()))
    }

    fn cancel(&mut self) {
        self.block = None;
    }
}

#[pyfunction]
fn generated_coefficient_carry() -> GeneratedCoefficientCarry {
    GeneratedCoefficientCarry {
        block: Some(Block::default()),
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(generated_coefficient_carry, module)?)?;
    Ok(())
}
