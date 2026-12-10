//! Generated one-row public O projection and protected skip addition.
//! Ring50/Q24 output; no floor, cast to another ring, or intermediate opening.
use super::*;
use crate::masked_wire_reference::public_projection::residual_floor::row_energy::retained::checked_dot_range;
use crate::masked_wire_reference::{mask, signed};
use pllm_core::streamed_matrix::{accumulate_resident, MatrixGeometry, MatrixLayout};
use std::sync::{Arc, Mutex};

const BITS: u8 = 50;
const SHIFT: u8 = 12;
const SCALE: i128 = 1 << SHIFT;
const MAX_CHANNELS: usize = 2;
const MAX_HIDDEN: usize = 3;

/// Public expectations from the generated request owner. A descriptor or
/// commitment alone cannot supply mask custody or producer range authority.
#[derive(Clone, Copy)]
pub struct GeneratedProjectionResidualPin {
    /// The generated dealer session identifies exactly one request.
    pub session: [u8; 32],
    pub context: EdgeDescriptor,
    pub skip: EdgeDescriptor,
    pub output: EdgeDescriptor,
    pub projection_operation: [u8; 32],
    /// Semantic ResidualAdd input producer IDs, in [skip, O] order.
    pub operands: [[u8; 32]; 2],
    pub recipient: [u8; 32],
    pub coefficients: [u8; 32],
}

/// Ordered, canonical signed-ring50 Q12 codes in [hidden, context] layout.
pub fn generated_o_digest(
    inner: usize,
    hidden: usize,
    layout: MatrixLayout,
    words: &[u64],
) -> Result<[u8; 32], Error> {
    if !(1..=MAX_CHANNELS).contains(&inner)
        || !(1..=MAX_HIDDEN).contains(&hidden)
        || layout != MatrixLayout::OutputInput
        || words.len() != inner * hidden
        || words.iter().any(|&word| word > mask(BITS))
    {
        return Err(Error::Domain);
    }
    let mut h = Sha256::new();
    h.update(b"pllm.sigma.generated-o.output-input.q12.v1\0");
    h.update([inner as u8, hidden as u8]);
    for word in words {
        h.update(word.to_le_bytes());
    }
    Ok(h.finalize().into())
}

#[derive(Clone, Copy)]
struct Schedule<'w> {
    geometry: MatrixGeometry,
    coefficients: &'w [u64],
    context: Binding,
    skip: Binding,
    output: Binding,
}

impl Schedule<'_> {
    fn multiply(&self, context: &[u64], output: &mut [u64]) -> Result<(), Error> {
        // Reduce the resulting low words into ring50 after the ring64 kernel.
        accumulate_resident(
            self.coefficients,
            &[context],
            &mut [output],
            self.geometry,
            &mut || false,
        )
        .map_err(|_| Error::Domain)
    }
}

fn output_interval(
    coefficients: &[u64],
    inner: usize,
    context: Interval,
    skip: Interval,
) -> Result<Interval, Error> {
    // The shared dot helper uses inclusive endpoints; typed owners use
    // half-open intervals. Prove the lifted skip, dot, and sum independently.
    let inclusive = |i: Interval| [i.lower, i.upper - 1];
    let inputs = [inclusive(context); MAX_CHANNELS];
    let dot_range = |weights: &[i128], operands: &[[i128; 2]]| {
        checked_dot_range(weights, operands).map_err(|_| Error::Domain)
    };
    let lift = dot_range(&[SCALE], &[inclusive(skip)])?;
    let quarter = 1i128 << (BITS - 2);
    let fits = |[lower, upper]: [i128; 2]| lower >= -quarter && upper < quarter;
    if !fits(lift) {
        return Err(Error::Domain);
    }
    let mut envelope = Interval {
        lower: i128::MAX,
        upper: i128::MIN,
    };
    for row in coefficients.chunks_exact(inner) {
        let mut weights = [0i128; MAX_CHANNELS];
        for (weight, &coefficient) in weights.iter_mut().zip(row) {
            *weight = i128::from(signed(coefficient, BITS));
        }
        let dot = dot_range(&weights[..inner], &inputs[..inner])?;
        let sum = dot_range(&[1, 1], &[dot, lift])?;
        if !fits(dot) || !fits(sum) {
            return Err(Error::Domain);
        }
        envelope.lower = envelope.lower.min(sum[0]);
        envelope.upper = envelope.upper.max(sum[1] + 1);
    }
    Ok(envelope)
}

enum Pending {
    Correction(Zeroizing<Vec<u64>>),
    Output(Zeroizing<Vec<u64>>),
}

struct RoleState<C: AllocationContext> {
    pending: Option<Pending>,
    output_lease: Option<LeaseFor<C>>,
    dealer_mask: Option<DealerMaskFor<C, Ring>>,
}

impl<C: AllocationContext> role_coordination::Retire for RoleState<C> {
    fn retire(&mut self) {
        self.pending = None;
        self.output_lease = None;
        self.dealer_mask = None;
    }
}

type Slot<C> = role_coordination::RoleSlotFor<C, RoleState<C>>;
type Shared<C> = role_coordination::CoordinationFor<C, RoleState<C>>;

pub struct ProjectionResidualDealer<C: AllocationContext> {
    shared: Arc<Shared<C>>,
    released: bool,
}

pub struct ProjectionResidualRole<'w, C: AllocationContext> {
    schedule: Schedule<'w>,
    shared: Arc<Shared<C>>,
    role: u8,
    released: bool,
}

/// Move the original masks into one generated request. Correct each evaluator
/// with the same independently blinded W*r-s; dealer keeps only s+4096*r_skip.
pub fn generated_projection_residual<'w, C: AllocationContext>(
    dealer: &mut LocalDealerFor<C>,
    pin: GeneratedProjectionResidualPin,
    layout: MatrixLayout,
    coefficients: &'w [u64],
    context: DealerMaskFor<C, Ring>,
    skip: DealerMaskFor<C, Ring>,
) -> Result<
    (
        ProjectionResidualDealer<C>,
        [ProjectionResidualRole<'w, C>; 2],
    ),
    Error,
> {
    let operation = pin.output.identity().producer();
    let context_source = pin.context.identity().producer();
    let skip_source = pin.skip.identity().producer();
    if pin.session != dealer.session
        || [
            pin.session,
            operation,
            context_source,
            pin.projection_operation,
            skip_source,
            pin.recipient,
        ]
        .contains(&[0; 32])
        || pin.operands != [skip_source, pin.projection_operation]
        || skip_source == pin.projection_operation
        || [operation, pin.projection_operation].contains(&context_source)
        || pin.operands.contains(&operation)
        || pin.recipient == operation
        || pin.context != context.binding.descriptor
        || pin.skip != skip.binding.descriptor
        || context.binding.mask_id == skip.binding.mask_id
        || [
            (pin.context, pin.skip),
            (pin.context, pin.output),
            (pin.skip, pin.output),
        ]
        .iter()
        .any(|(a, b)| a.identity().wire() == b.identity().wire())
        || ![&context, &skip]
            .iter()
            .all(|owner| std::ptr::eq(owner._lease.budget.budget(), dealer.budget.budget()))
    {
        return Err(Error::Context);
    }
    dealer.input(context.binding, operation)?;
    dealer.input(skip.binding, operation)?;
    dealer.validate(pin.output, false)?;
    let input_numeric =
        Numeric::new(BITS, SHIFT, Interpretation::Signed).map_err(|_| Error::Domain)?;
    let output_numeric =
        Numeric::new(BITS, 2 * SHIFT, Interpretation::Signed).map_err(|_| Error::Domain)?;
    let context_shape = pin.context.shape();
    let skip_shape = pin.skip.shape();
    let ([inner], [hidden]) = (context_shape.dimensions(), skip_shape.dimensions()) else {
        return Err(Error::Domain);
    };
    let (inner, hidden) = (*inner, *hidden);
    if pin.context.numeric() != input_numeric
        || pin.skip.numeric() != input_numeric
        || pin.output.numeric() != output_numeric
        || pin.output.shape() != skip_shape
        || pin.output.identity().first_tensor_index() != pin.skip.identity().first_tensor_index()
        || [pin.context, pin.skip, pin.output]
            .iter()
            .any(|edge| edge.weight_visibility().is_some())
        || generated_o_digest(inner, hidden, layout, coefficients)? != pin.coefficients
    {
        return Err(Error::Domain);
    }
    for (edge, lanes) in [(pin.context, inner), (pin.output, hidden)] {
        edge.identity()
            .first_tensor_index()
            .checked_add(lanes as u64)
            .ok_or(Error::Resource)?;
    }
    let range = output_interval(
        coefficients,
        inner,
        context.binding.interval.ok_or(Error::Domain)?,
        skip.binding.interval.ok_or(Error::Domain)?,
    )?;
    let geometry = MatrixGeometry::new(1, inner, hidden, layout).map_err(|_| Error::Domain)?;
    let row_bytes = hidden * size_of::<u64>() + ALLOCATOR;
    let slot_bytes = role_coordination::arc_bytes::<Slot<C>>()?;
    let controls = role_coordination::arc_bytes::<Shared<C>>()?
        + size_of::<ProjectionResidualDealer<C>>()
        + 2 * size_of::<ProjectionResidualRole<'_, C>>()
        + size_of::<[u64; MAX_HIDDEN]>();
    let role_row_bytes = row_bytes + common_charge_for::<C>();
    let mask_bytes = row_bytes + mask_charge_for::<C>();
    let mut lease = LeaseFor::reserve(
        &dealer.budget,
        controls + mask_bytes + 2 * (role_row_bytes + slot_bytes),
    )?;
    let mut output = dealer.binding(pin.output, pin.recipient, Some(range))?;
    output.mask_id = digest(&[
        b"pllm.sigma.generated-public-o-residual.v1\0",
        &output.mask_id,
        &context.binding.digest(),
        &skip.binding.digest(),
        &pin.operands[0],
        &pin.operands[1],
        &pin.coefficients,
        &output.digest(),
    ]);
    let schedule = Schedule {
        geometry,
        coefficients,
        context: context.binding,
        skip: skip.binding,
        output,
    };
    let budget = dealer.budget.budget();
    let mut fresh = zeros(hidden, budget)?;
    fill_masks_with(&mut fresh, BITS, &mut |bytes: &mut [u8]| {
        getrandom::fill(bytes).map_err(|_| Error::Randomness)
    })?;
    let mut correction = Zeroizing::new([0; MAX_HIDDEN]);
    let correction = &mut correction[..hidden];
    schedule.multiply(context.backing.values(), correction)?;
    for ((word, fresh), &skip) in correction
        .iter_mut()
        .zip(fresh.iter_mut())
        .zip(skip.backing.values())
    {
        *word = word.wrapping_sub(*fresh) & mask(BITS);
        *fresh = fresh.wrapping_add(skip << SHIFT) & mask(BITS);
    }
    let mask = DealerMaskFor {
        backing: MaskBackingFor::Fresh(fresh),
        binding: output,
        _kind: PhantomData,
        _lease: lease.split(mask_bytes)?,
    };
    let mut slot = |dealer_mask| {
        let mut words = zeros(hidden, budget)?;
        words.copy_from_slice(correction);
        budget.allocation()?;
        Ok::<_, Error>(Arc::new(Slot {
            state: Mutex::new(RoleState {
                pending: Some(Pending::Correction(words)),
                output_lease: Some(lease.split(role_row_bytes)?),
                dealer_mask,
            }),
            _lease: lease.split(slot_bytes)?,
        }))
    };
    let slots = [slot(Some(mask))?, slot(None)?];
    budget.allocation()?;
    let shared = Arc::new(Shared {
        control: Mutex::default(),
        slots,
        _original_run: None,
        _additional: lease,
    });
    let roles = [0, 1].map(|role| ProjectionResidualRole {
        schedule,
        shared: Arc::clone(&shared),
        role,
        released: false,
    });
    Ok((
        ProjectionResidualDealer {
            shared,
            released: false,
        },
        roles,
    ))
}

impl<C: AllocationContext> ProjectionResidualDealer<C> {
    pub fn finish(mut self) -> Result<DealerMaskFor<C, Ring>, Error> {
        let result = self.shared.operation(|control| {
            control.require_both_ready()?;
            let mut state = self.shared.slots[0]
                .state
                .lock()
                .map_err(|_| Error::Consumed)?;
            state.dealer_mask.take().ok_or(Error::Consumed)
        });
        self.released = result.is_ok();
        result
    }
}

impl<C: AllocationContext> Drop for ProjectionResidualDealer<C> {
    fn drop(&mut self) {
        if !self.released {
            self.shared.abort();
        }
    }
}

impl<C: AllocationContext> ProjectionResidualRole<'_, C> {
    /// A successful local evaluation records this role's receipt. No masked O
    /// or residual words can be exported while either receipt is absent.
    pub fn evaluate(
        &mut self,
        context: CommonMaskedFor<C, Ring>,
        skip: CommonMaskedFor<C, Ring>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), Error> {
        self.shared.poll_cancelled(cancelled)?;
        self.shared.operation(|control| {
            if context.binding != self.schedule.context
                || skip.binding != self.schedule.skip
                || context.role != self.role
                || skip.role != self.role
            {
                return Err(Error::Context);
            }
            let mut state = self.shared.slots[usize::from(self.role)]
                .state
                .lock()
                .map_err(|_| Error::Consumed)?;
            let Some(Pending::Correction(mut words)) = state.pending.take() else {
                return Err(Error::Consumed);
            };
            let mut projected = Zeroizing::new([0; MAX_HIDDEN]);
            self.schedule
                .multiply(context.backing.values(), &mut projected[..words.len()])?;
            for ((word, &projected), &skip) in words
                .iter_mut()
                .zip(projected.iter())
                .zip(skip.backing.values())
            {
                *word = projected.wrapping_sub(*word).wrapping_add(skip << SHIFT) & mask(BITS);
            }
            state.pending = Some(Pending::Output(words));
            control.mark_ready(self.role);
            Ok(())
        })
    }

    pub fn finish(mut self) -> Result<CommonMaskedFor<C, Ring>, Error> {
        let result = self.shared.operation(|control| {
            control.require_both_ready()?;
            let mut state = self.shared.slots[usize::from(self.role)]
                .state
                .lock()
                .map_err(|_| Error::Consumed)?;
            let Some(Pending::Output(words)) = state.pending.take() else {
                return Err(Error::Consumed);
            };
            Ok(CommonMaskedFor {
                backing: CommonBackingFor::Root(words),
                binding: self.schedule.output,
                role: self.role,
                _kind: PhantomData,
                _lease: state.output_lease.take().ok_or(Error::Consumed)?,
            })
        });
        self.released = result.is_ok();
        result
    }
}

impl<C: AllocationContext> Drop for ProjectionResidualRole<'_, C> {
    fn drop(&mut self) {
        if !self.released {
            self.shared.abort();
        }
    }
}

#[cfg(test)]
#[path = "public_projection_residual_tests.rs"]
mod tests;
