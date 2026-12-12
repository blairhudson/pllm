//! Generated one-row public O projection and protected skip addition.
//! Ring50/Q24 output; no floor, cast to another ring, or intermediate opening.
use super::*;
use crate::masked_wire_reference::public_projection::residual_floor::row_energy::retained::checked_dot_range;
use crate::masked_wire_reference::{mask, signed, N};
use pllm_core::streamed_matrix::{accumulate_resident, MatrixGeometry, MatrixLayout};
use std::sync::{Arc, Mutex};

const BITS: u8 = 50;
const SHIFT: u8 = 12;
const SCALE: i128 = 1 << SHIFT;
const MAX_CHANNELS: usize = 2;
const MAX_HIDDEN: usize = 3;
const TILED_LANES: [usize; 4] = [256, 256, 256, 128];
const TILED_WIDTH: usize = 896;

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

/// The opt-in generated row uses fixed, ordered hidden-axis spans.
#[derive(Clone, Copy)]
pub struct GeneratedTiledProjectionResidualPin<const T: usize = 4> {
    pub session: [u8; 32],
    pub context: EdgeDescriptor,
    pub skip_tiles: [EdgeDescriptor; T],
    pub output_tiles: [EdgeDescriptor; T],
    pub projection_operation: [u8; 32],
    /// Semantic ResidualAdd inputs, in [skip, O] order.
    pub operands: [[u8; 32]; 2],
    pub recipient: [u8; 32],
    pub coefficients: [u8; 32],
}

impl<const T: usize> GeneratedTiledProjectionResidualPin<T> {
    pub(in crate::masked_wire_reference) fn digest(&self) -> [u8; 32] {
        let mut hash = Sha256::new()
            .chain_update(b"pllm.sigma.generated-o-residual.pin.v1\0")
            .chain_update(self.session)
            .chain_update(self.context.digest())
            .chain_update(self.projection_operation)
            .chain_update(self.operands[0])
            .chain_update(self.operands[1])
            .chain_update(self.recipient)
            .chain_update(self.coefficients)
            .chain_update((T as u64).to_le_bytes());
        for (skip, output) in self.skip_tiles.iter().zip(self.output_tiles) {
            hash.update(skip.digest());
            hash.update(output.digest());
        }
        hash.finalize().into()
    }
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
    Ok(o_digest(
        b"pllm.sigma.generated-o.output-input.q12.v1\0",
        &[inner as u8, hidden as u8],
        words,
    ))
}

pub fn generated_tiled_o_digest(layout: MatrixLayout, words: &[u64]) -> Result<[u8; 32], Error> {
    if layout != MatrixLayout::OutputInput
        || words.len() != TILED_WIDTH
        || words.iter().any(|&word| word > mask(BITS))
    {
        return Err(Error::Domain);
    }
    Ok(o_digest(
        b"pllm.sigma.generated-o.tiled.output-input.q12.v1\0",
        &(TILED_WIDTH as u64).to_le_bytes(),
        words,
    ))
}

fn o_digest(domain: &[u8], geometry: &[u8], words: &[u64]) -> [u8; 32] {
    let mut h = Sha256::new().chain_update(domain).chain_update(geometry);
    for word in words {
        h.update(word.to_le_bytes());
    }
    h.finalize().into()
}

#[derive(Clone, Copy)]
struct TileSchedule<'w> {
    geometry: MatrixGeometry,
    coefficients: &'w [u64],
    skip: Binding,
    output: Binding,
}

// Evidence stays attached to the original backing. A matching descriptor or
// binding digest does not make a partial backing a complete producer output.
fn check_input_backing(binding: Binding, words: &[u64]) -> Result<(), Error> {
    if words.len() != binding.descriptor.shape().elements() {
        return Err(Error::Context);
    }
    Ok(())
}

impl TileSchedule<'_> {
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

type RowWords<const T: usize> = [Zeroizing<Vec<u64>>; T];
type Masks<C, const T: usize> = [DealerMaskFor<C, Ring>; T];
type Values<C, const T: usize> = [CommonMaskedFor<C, Ring>; T];

enum Pending<const T: usize> {
    Correction(RowWords<T>),
    Output(RowWords<T>),
}

struct RoleState<C: AllocationContext, const T: usize> {
    pending: Option<Pending<T>>,
    output_lease: Option<[LeaseFor<C>; T]>,
    dealer_mask: Option<Masks<C, T>>,
}

impl<C: AllocationContext, const T: usize> role_coordination::Retire for RoleState<C, T> {
    fn retire(&mut self) {
        self.pending = None;
        self.output_lease = None;
        self.dealer_mask = None;
    }
}

type Slot<C, const T: usize> = role_coordination::RoleSlotFor<C, RoleState<C, T>>;
type Shared<C, const T: usize> = role_coordination::CoordinationFor<C, RoleState<C, T>>;

pub struct ProjectionResidualDealer<C: AllocationContext, const T: usize = 1> {
    shared: Arc<Shared<C, T>>,
    pin_digest: [u8; 32],
    released: bool,
}

pub struct ProjectionResidualRole<'w, C: AllocationContext, const T: usize = 1> {
    context: Binding,
    tiles: [TileSchedule<'w>; T],
    shared: Arc<Shared<C, T>>,
    role: u8,
    released: bool,
}

fn build_tiles<T, const N: usize>(
    mut build: impl FnMut(usize) -> Result<T, Error>,
) -> Result<[T; N], Error> {
    let mut tiles = [const { None }; N];
    for (index, tile) in tiles.iter_mut().enumerate() {
        *tile = Some(build(index)?);
    }
    Ok(tiles.map(|tile| tile.expect("all tiles built")))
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
    let hidden = pin.skip.shape().elements();
    if generated_o_digest(pin.context.shape().elements(), hidden, layout, coefficients)?
        != pin.coefficients
    {
        return Err(Error::Domain);
    }
    issue_row(
        dealer,
        GeneratedTiledProjectionResidualPin {
            session: pin.session,
            context: pin.context,
            skip_tiles: [pin.skip],
            output_tiles: [pin.output],
            projection_operation: pin.projection_operation,
            operands: pin.operands,
            recipient: pin.recipient,
            coefficients: pin.coefficients,
        },
        coefficients,
        context,
        [skip],
        [hidden],
    )
}

/// Consume one context and all ordered skip spans as a single generated row.
pub fn generated_tiled_projection_residual<'w, C: AllocationContext>(
    dealer: &mut LocalDealerFor<C>,
    pin: GeneratedTiledProjectionResidualPin,
    layout: MatrixLayout,
    coefficients: &'w [u64],
    context: DealerMaskFor<C, Ring>,
    skip: Masks<C, 4>,
) -> Result<
    (
        ProjectionResidualDealer<C, 4>,
        [ProjectionResidualRole<'w, C, 4>; 2],
    ),
    Error,
> {
    if pin.context.shape().dimensions() != [1]
        || generated_tiled_o_digest(layout, coefficients)? != pin.coefficients
    {
        return Err(Error::Domain);
    }
    issue_row(dealer, pin, coefficients, context, skip, TILED_LANES)
}

fn issue_row<'w, C: AllocationContext, const T: usize>(
    dealer: &mut LocalDealerFor<C>,
    pin: GeneratedTiledProjectionResidualPin<T>,
    coefficients: &'w [u64],
    context: DealerMaskFor<C, Ring>,
    skip: Masks<C, T>,
    lanes: [usize; T],
) -> Result<
    (
        ProjectionResidualDealer<C, T>,
        [ProjectionResidualRole<'w, C, T>; 2],
    ),
    Error,
> {
    let operation = pin.output_tiles[0].identity().producer();
    let context_source = pin.context.identity().producer();
    let skip_source = pin.skip_tiles[0].identity().producer();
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
        || !std::iter::once(&context)
            .chain(&skip)
            .all(|owner| std::ptr::eq(owner._lease.budget.budget(), dealer.budget.budget()))
    {
        return Err(Error::Context);
    }
    dealer.input(context.binding, operation)?;
    check_input_backing(context.binding, context.backing.values())?;
    let masks = || std::iter::once(context.binding).chain(skip.iter().map(|owner| owner.binding));
    for (index, binding) in masks().enumerate() {
        if masks()
            .take(index)
            .any(|prior| prior.mask_id == binding.mask_id)
        {
            return Err(Error::Context);
        }
    }
    let edges = || {
        std::iter::once(pin.context)
            .chain(pin.skip_tiles)
            .chain(pin.output_tiles)
    };
    for (index, edge) in edges().enumerate() {
        let wire = edge.identity().wire();
        if edges()
            .take(index)
            .any(|prior| prior.identity().wire() == wire)
            || edge.weight_visibility().is_some()
        {
            return Err(Error::Context);
        }
    }
    let input_numeric =
        Numeric::new(BITS, SHIFT, Interpretation::Signed).map_err(|_| Error::Domain)?;
    let output_numeric =
        Numeric::new(BITS, 2 * SHIFT, Interpretation::Signed).map_err(|_| Error::Domain)?;
    let context_shape = pin.context.shape();
    let [inner] = context_shape.dimensions() else {
        return Err(Error::Domain);
    };
    let inner = *inner;
    if pin.context.numeric() != input_numeric {
        return Err(Error::Domain);
    }
    let mut first = pin.output_tiles[0].identity().first_tensor_index();
    let mut offset = 0;
    let context_range = context.binding.interval.ok_or(Error::Domain)?;
    let preflight: [_; T] = build_tiles(|index| {
        let hidden = lanes[index];
        let input = pin.skip_tiles[index];
        let output = pin.output_tiles[index];
        let owner = &skip[index];
        dealer.input(owner.binding, operation)?;
        check_input_backing(owner.binding, owner.backing.values())?;
        dealer.validate(output, false)?;
        if owner.binding.descriptor != input
            || input.identity().producer() != skip_source
            || output.identity().producer() != operation
            || input.identity().first_tensor_index() != first
            || output.identity().first_tensor_index() != first
        {
            return Err(Error::Context);
        }
        if input.numeric() != input_numeric
            || output.numeric() != output_numeric
            || input.shape().dimensions() != [hidden]
            || output.shape() != input.shape()
        {
            return Err(Error::Domain);
        }
        first = first.checked_add(hidden as u64).ok_or(Error::Resource)?;
        let end = offset + inner * hidden;
        let weights = &coefficients[offset..end];
        offset = end;
        let range = output_interval(
            weights,
            inner,
            context_range,
            owner.binding.interval.ok_or(Error::Domain)?,
        )?;
        if T > 1 && !fits_norm_q24(range) {
            return Err(Error::Domain);
        }
        let geometry = MatrixGeometry::new(1, inner, hidden, MatrixLayout::OutputInput)
            .map_err(|_| Error::Domain)?;
        Ok((weights, range, geometry))
    })?;
    let row_bytes = lanes.map(|hidden| hidden * size_of::<u64>() + ALLOCATOR);
    let slot_bytes = role_coordination::arc_bytes::<Slot<C, T>>()?;
    let controls = role_coordination::arc_bytes::<Shared<C, T>>()?
        + size_of::<ProjectionResidualDealer<C, T>>()
        + 2 * size_of::<ProjectionResidualRole<'_, C, T>>();
    let role_row_bytes = row_bytes.map(|bytes| bytes + common_charge_for::<C>());
    let mask_bytes = row_bytes.map(|bytes| bytes + mask_charge_for::<C>());
    dealer
        .counter
        .checked_add(T as u64)
        .ok_or(Error::Resource)?;
    let mut lease = LeaseFor::reserve(
        &dealer.budget,
        controls
            + mask_bytes.iter().sum::<usize>()
            + 2 * (role_row_bytes.iter().sum::<usize>() + slot_bytes),
    )?;
    let mut row_hash = Sha256::new()
        .chain_update(b"pllm.sigma.generated-public-o-residual.tiled.v1\0")
        .chain_update(context.binding.digest())
        .chain_update(pin.operands[0])
        .chain_update(pin.operands[1])
        .chain_update(pin.coefficients)
        .chain_update(pin.recipient);
    for (owner, output) in skip.iter().zip(pin.output_tiles) {
        row_hash.update(owner.binding.digest());
        row_hash.update(output.digest());
    }
    let row_binding: [u8; 32] = row_hash.finalize().into();
    let tiles: [_; T] = build_tiles(|index| {
        let (coefficients, range, geometry) = preflight[index];
        let skip = skip[index].binding;
        let mut output = dealer.binding(pin.output_tiles[index], pin.recipient, Some(range))?;
        output.mask_id = if T == 1 {
            digest(&[
                b"pllm.sigma.generated-public-o-residual.v1\0",
                &output.mask_id,
                &context.binding.digest(),
                &skip.digest(),
                &pin.operands[0],
                &pin.operands[1],
                &pin.coefficients,
                &output.digest(),
            ])
        } else {
            digest(&[&row_binding, &output.digest()])
        };
        Ok(TileSchedule {
            geometry,
            coefficients,
            skip,
            output,
        })
    })?;
    let budget = dealer.budget.budget();
    let mut left: RowWords<T> = build_tiles(|index| zeros(lanes[index], budget))?;
    let masks: Masks<C, T> = build_tiles(|index| {
        let mut fresh = zeros(lanes[index], budget)?;
        fill_masks_with(&mut fresh, BITS, &mut |bytes: &mut [u8]| {
            getrandom::fill(bytes).map_err(|_| Error::Randomness)
        })?;
        let correction = &mut left[index];
        tiles[index].multiply(context.backing.values(), correction)?;
        for ((word, fresh), &skip) in correction
            .iter_mut()
            .zip(fresh.iter_mut())
            .zip(skip[index].backing.values())
        {
            *word = word.wrapping_sub(*fresh) & mask(BITS);
            *fresh = fresh.wrapping_add(skip << SHIFT) & mask(BITS);
        }
        Ok(DealerMaskFor {
            backing: MaskBackingFor::Fresh(fresh),
            binding: tiles[index].output,
            _kind: PhantomData,
            _lease: lease.split(mask_bytes[index])?,
        })
    })?;
    let right = build_tiles(|index| {
        let mut words = zeros(lanes[index], budget)?;
        words.copy_from_slice(&left[index]);
        Ok(words)
    })?;
    let mut slot = |words, dealer_mask| {
        let output_lease = build_tiles(|index| lease.split(role_row_bytes[index]))?;
        budget.allocation()?;
        Ok::<_, Error>(Arc::new(Slot {
            state: Mutex::new(RoleState {
                pending: Some(Pending::Correction(words)),
                output_lease: Some(output_lease),
                dealer_mask,
            }),
            _lease: lease.split(slot_bytes)?,
        }))
    };
    let slots = [slot(left, Some(masks))?, slot(right, None)?];
    budget.allocation()?;
    let shared = Arc::new(Shared {
        control: Mutex::default(),
        slots,
        _original_run: None,
        _additional: lease,
    });
    let roles = [0, 1].map(|role| ProjectionResidualRole {
        context: context.binding,
        tiles,
        shared: Arc::clone(&shared),
        role,
        released: false,
    });
    Ok((
        ProjectionResidualDealer {
            shared,
            pin_digest: pin.digest(),
            released: false,
        },
        roles,
    ))
}

fn fits_norm_q24(interval: Interval) -> bool {
    const Q12_BOUND: i128 = 1 << 19;
    interval.lower >= -Q12_BOUND * SCALE && interval.upper <= (Q12_BOUND + 1) * SCALE
}

impl<C: AllocationContext> ProjectionResidualDealer<C> {
    pub fn finish(mut self) -> Result<DealerMaskFor<C, Ring>, Error> {
        let result = self.shared.operation(|control| {
            control.require_both_ready()?;
            let [mask] = self.take_masks()?;
            Ok(mask)
        });
        self.released = result.is_ok();
        result
    }
}

impl<C: AllocationContext> ProjectionResidualDealer<C, 4> {
    pub(in crate::masked_wire_reference) fn matches_pin(
        &self,
        expected: &GeneratedTiledProjectionResidualPin,
    ) -> bool {
        self.pin_digest == expected.digest()
    }

    /// Consume the exact generated producer and narrow three separately held
    /// rows into preallocated retained storage. Reducing each masked word and
    /// mask modulo 2^40 preserves their difference in that ring; the checked
    /// Q24 envelope preserves the signed interpretation. No floor here.
    pub(in crate::masked_wire_reference) fn into_retained_q24(
        self,
        roles: [ProjectionResidualRole<'_, C, 4>; 2],
        [dealer, left, right]: &mut [Zeroizing<Vec<u64>>; 3],
    ) -> Result<[u8; 32], Error> {
        if [dealer.len(), left.len(), right.len()] != [TILED_WIDTH; 3] {
            return Err(Error::Context);
        }
        let pin_digest = self.pin_digest;
        let (masks, [left_tiles, right_tiles]) = self.finish_pair(roles)?;
        let mut hash = Sha256::new()
            .chain_update(b"pllm.sigma.generated-o-residual.retained-q24.v1\0")
            .chain_update(pin_digest);
        let mut first = 0;
        for (((mask_owner, left_owner), right_owner), lanes) in masks
            .into_iter()
            .zip(left_tiles)
            .zip(right_tiles)
            .zip(TILED_LANES)
        {
            let binding = mask_owner.binding;
            if binding != left_owner.binding
                || binding != right_owner.binding
                || [left_owner.role, right_owner.role] != [0, 1]
            {
                return Err(Error::Context);
            }
            let range = binding.interval.ok_or(Error::Domain)?;
            if !range.fits(N) || !fits_norm_q24(range) {
                return Err(Error::Domain);
            }
            let end = first + lanes;
            for (source, target) in [
                (mask_owner.backing.values(), &mut dealer[first..end]),
                (left_owner.backing.values(), &mut left[first..end]),
                (right_owner.backing.values(), &mut right[first..end]),
            ] {
                if source.len() != lanes {
                    return Err(Error::Context);
                }
                for (word, output) in source.iter().zip(target) {
                    *output = word & mask(N);
                }
            }
            hash.update(binding.digest());
            first = end;
        }
        Ok(hash.finalize().into())
    }

    /// Release all three principals together; no individual tile or role has
    /// a finish route. Failure after taking any owner drops it locally.
    pub fn finish_pair(
        mut self,
        mut roles: [ProjectionResidualRole<'_, C, 4>; 2],
    ) -> Result<(Masks<C, 4>, [Values<C, 4>; 2]), Error> {
        let result = self.shared.operation(|control| {
            for (expected, role) in roles.iter().enumerate() {
                if !Arc::ptr_eq(&self.shared, &role.shared) || usize::from(role.role) != expected {
                    return Err(Error::Context);
                }
            }
            control.require_both_ready()?;
            Ok((
                self.take_masks()?,
                [roles[0].take_values()?, roles[1].take_values()?],
            ))
        });
        if result.is_ok() {
            self.released = true;
            for role in &mut roles {
                role.released = true;
            }
        }
        result
    }
}

impl<C: AllocationContext, const T: usize> ProjectionResidualDealer<C, T> {
    fn take_masks(&self) -> Result<Masks<C, T>, Error> {
        let mut state = self.shared.slots[0]
            .state
            .lock()
            .map_err(|_| Error::Consumed)?;
        state.dealer_mask.take().ok_or(Error::Consumed)
    }
}

impl<C: AllocationContext, const T: usize> Drop for ProjectionResidualDealer<C, T> {
    fn drop(&mut self) {
        if !self.released {
            self.shared.abort();
        }
    }
}

impl<C: AllocationContext> ProjectionResidualRole<'_, C> {
    pub fn evaluate(
        &mut self,
        context: CommonMaskedFor<C, Ring>,
        skip: CommonMaskedFor<C, Ring>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), Error> {
        self.evaluate_row(context, [skip], cancelled)
    }

    pub fn finish(mut self) -> Result<CommonMaskedFor<C, Ring>, Error> {
        let result = self.shared.operation(|control| {
            control.require_both_ready()?;
            let [value] = self.take_values()?;
            Ok(value)
        });
        self.released = result.is_ok();
        result
    }
}

impl<C: AllocationContext> ProjectionResidualRole<'_, C, 4> {
    pub fn evaluate_tiles(
        &mut self,
        context: CommonMaskedFor<C, Ring>,
        skip: Values<C, 4>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), Error> {
        self.evaluate_row(context, skip, cancelled)
    }
}

impl<C: AllocationContext, const T: usize> ProjectionResidualRole<'_, C, T> {
    fn evaluate_row(
        &mut self,
        context: CommonMaskedFor<C, Ring>,
        skip: Values<C, T>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), Error> {
        self.shared.poll_cancelled(cancelled)?;
        self.shared.operation(|control| {
            if context.binding != self.context
                || context.role != self.role
                || !self
                    .tiles
                    .iter()
                    .zip(&skip)
                    .all(|(tile, value)| value.binding == tile.skip && value.role == self.role)
            {
                return Err(Error::Context);
            }
            check_input_backing(context.binding, context.backing.values())?;
            for owner in &skip {
                check_input_backing(owner.binding, owner.backing.values())?;
            }
            let mut state = self.shared.slots[usize::from(self.role)]
                .state
                .lock()
                .map_err(|_| Error::Consumed)?;
            let Some(Pending::Correction(mut words)) = state.pending.take() else {
                return Err(Error::Consumed);
            };
            for ((tile, skip), words) in self.tiles.iter().zip(skip).zip(&mut words) {
                // Seed the accumulators with skip minus correction, then add
                // the complete dot. Low 50 bits are the original Q24 sum.
                for (word, &skip) in words.iter_mut().zip(skip.backing.values()) {
                    *word = (skip << SHIFT).wrapping_sub(*word);
                }
                tile.multiply(context.backing.values(), words)?;
                for word in words.iter_mut() {
                    *word &= mask(BITS);
                }
            }
            state.pending = Some(Pending::Output(words));
            if T == 1 {
                control.mark_ready(self.role);
            }
            Ok(())
        })?;
        if T == 1 {
            return Ok(());
        }
        self.shared.poll_cancelled(cancelled)?;
        self.shared.operation(|control| {
            control.mark_ready(self.role);
            Ok(())
        })
    }

    fn take_values(&self) -> Result<Values<C, T>, Error> {
        let mut state = self.shared.slots[usize::from(self.role)]
            .state
            .lock()
            .map_err(|_| Error::Consumed)?;
        let Some(Pending::Output(words)) = state.pending.take() else {
            return Err(Error::Consumed);
        };
        let leases = state.output_lease.take().ok_or(Error::Consumed)?;
        let mut backing = words.into_iter().zip(leases);
        Ok(self.tiles.map(|tile| {
            let (words, lease) = backing.next().expect("output backing for each tile");
            CommonMaskedFor {
                backing: CommonBackingFor::Root(words),
                binding: tile.output,
                role: self.role,
                _kind: PhantomData,
                _lease: lease,
            }
        }))
    }
}

impl<C: AllocationContext, const T: usize> Drop for ProjectionResidualRole<'_, C, T> {
    fn drop(&mut self) {
        if !self.released {
            self.shared.abort();
        }
    }
}

#[cfg(test)]
#[path = "public_projection_residual_tests.rs"]
mod tests;
