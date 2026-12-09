//! In-process reference consumer. Role-local owners exchange their existing
//! frames by borrowing bytes; no arithmetic keys or masked Q24 sums go on a socket.
use super::{admit, native, Result, Rows, GATE_BOUND, LAYOUT, MATERIAL, UP_BOUND};
use pllm_garble::masked_wire_reference::{
    self as mw,
    arithmetic::{self, StepFor},
    public_projection::{residual_floor, ProjectionRow},
    transport,
};
use pllm_types::resource_limits::MAX_ALLOCATION_BYTES;
use serde_json::{json, Value};
use std::time::Instant;

fn arithmetic_result<T>(result: std::result::Result<T, arithmetic::Error>) -> Result<T> {
    result.map_err(|error| format!("residual floor arithmetic: {error:?}").into())
}

fn gated_tile(mut parties: [mw::Party; 2], input: &[u8]) -> Result<[mw::MaskedOutput; 2]> {
    let [left, right] = &mut parties;
    let mut a = native(transport::start(left, input))?;
    let mut b = native(transport::start(right, input))?;
    for _ in 1..LAYOUT.rounds() {
        let (mw::Step::Send(next_a), mw::Step::Send(next_b)) =
            (native(left.advance(&b))?, native(right.advance(&a))?)
        else {
            return Err("unexpected gated tile phase".into());
        };
        (a, b) = (next_a, next_b);
    }
    let (mw::Step::Done(a), mw::Step::Done(b)) =
        (native(left.advance(&b))?, native(right.advance(&a))?)
    else {
        return Err("gated tile did not finish".into());
    };
    Ok([a, b])
}

fn release_row(
    material: residual_floor::Material<'_>,
    [left, right]: [ProjectionRow<'_, '_>; 2],
) -> Result<Vec<i64>> {
    let residual_floor::Material {
        output_masks,
        evaluators: [role_zero, role_one],
        addend,
    } = material;
    let left = native(role_zero.start(left, &addend))?;
    let right = native(role_one.start(right, &addend))?;
    if left.len() != output_masks.len() || right.len() != output_masks.len() {
        return Err("residual floor tile count differs".into());
    }
    let sign = 1 << (residual_floor::OUTPUT_BITS - 1);
    let ring_mask = 2 * sign - 1;
    let mut values = Vec::new();
    for ((mut left, mut right), masks) in left.into_iter().zip(right).zip(output_masks) {
        let (StepFor::Frame(a), StepFor::Frame(b)) = (
            arithmetic_result(left.party.advance(right.frame.as_bytes()))?,
            arithmetic_result(right.party.advance(left.frame.as_bytes()))?,
        ) else {
            return Err("expected residual floor output-share frames".into());
        };
        let (StepFor::Output(a), StepFor::Output(b)) = (
            arithmetic_result(left.party.advance(b.as_bytes()))?,
            arithmetic_result(right.party.advance(a.as_bytes()))?,
        ) else {
            return Err("expected masked residual floor outputs".into());
        };
        if a.values() != b.values() || a.values().len() != masks.values().len() {
            return Err("residual floor evaluator outputs differ".into());
        }
        // Dealer/client release only: subtract the fresh full-width mask
        // before interpreting the signed result. Input ring words stay opaque.
        values.extend(a.values().iter().zip(masks.values()).map(|(&word, &mask)| {
            (((word.wrapping_sub(mask) & ring_mask) ^ sign) as i64) - sign as i64
        }));
    }
    Ok(values)
}

pub(super) fn run(
    gate: &Rows,
    up: &Rows,
    weights: &[u64],
    outputs: usize,
    residual: &Rows,
) -> Result<Value> {
    let projection = admit(gate, up, weights, outputs, Some(residual))?;
    let budget = arithmetic_result(arithmetic::Budget::new(MAX_ALLOCATION_BYTES))?;
    let mut session = [0; 32];
    getrandom::fill(&mut session).map_err(|error| error.to_string())?;
    let started = Instant::now();
    let lanes = gate[0].len();
    let mut released = Vec::with_capacity(gate.len());
    for (index, ((gate, up), residual)) in gate.iter().zip(up).zip(residual).enumerate() {
        let row = || native(projection.row(session, (index * lanes) as u64, LAYOUT, MATERIAL));
        let mut issuer = row()?;
        let mut evaluators = [row()?, row()?];
        let mut first = 0;
        while let Some((context, width)) = issuer.next_tile() {
            let (mut client, parties) = native(mw::issue_reference_with_material(
                context, width, LAYOUT, MATERIAL,
            ))?;
            let end = first + width;
            let (input, correction) =
                native(issuer.prepare_next(&mut client, &gate[first..end], &up[first..end]))?;
            for (evaluator, output) in evaluators.iter_mut().zip(gated_tile(parties, &input)?) {
                native(evaluator.evaluate_next(output, &correction))?;
            }
            first = end;
        }
        let material = native(issuer.prepare_residual_floor(residual, &budget))?;
        released.push(release_row(material, evaluators)?);
        if budget.used_bytes() != 0 {
            return Err("residual floor owners did not retire".into());
        }
    }
    Ok(json!({
        "outputs_q12": released,
        "output_ring_bits": residual_floor::OUTPUT_BITS,
        "evaluator_roles": 2,
        "evaluator_processes": 0,
        "execution": "in_process_reference",
        "max_tile_lanes": mw::MAX_LANES,
        "gate_bound": GATE_BOUND,
        "up_bound": UP_BOUND,
        "seconds": {"total": started.elapsed().as_secs_f64()},
        "debug_assertions": cfg!(debug_assertions),
    }))
}
