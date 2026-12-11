//! Generated, process-local AttentionValues over original common-masked owners.
use super::*;
use crate::masked_wire_reference::mask;

const SHIFT: u8 = 12;
const BITS: u8 = 50;
const MAX_CHANNELS: usize = 2;
const MAX_TERMS: usize = 3 * MAX_CHANNELS;

type Registry<C> = custody::CoordinationFor<C, ValuesState<C>>;

struct ValuesState<C: AllocationContext> {
    multiply: Option<product::PartyFor<C>>,
    floor: Option<arithmetic::PartyFor<C>>,
    result: Option<arithmetic::MaskedOutputFor<C>>,
    output_lease: Option<LeaseFor<C>>,
}

impl<C: AllocationContext> custody::Retire for ValuesState<C> {
    fn retire(&mut self) {
        self.multiply = None;
        self.floor = None;
        self.result = None;
        self.output_lease = None;
    }
}

#[derive(Clone, Copy)]
struct Schedule {
    softmax: CausalSoftmaxSpec,
    probability: Binding,
    value: Binding,
    output: Binding,
    channels: usize,
}

impl Schedule {
    fn gather(&self, probability: &[u64], value: &[u64]) -> [Zeroizing<[u64; MAX_TERMS]>; 2] {
        let mut left = Zeroizing::new([0; MAX_TERMS]);
        let mut right = Zeroizing::new([0; MAX_TERMS]);
        for (lane, &key) in self.softmax.active_positions().iter().enumerate() {
            for channel in 0..self.channels {
                let term = lane * self.channels + channel;
                left[term] = probability[lane];
                right[term] = value[usize::from(key) * self.channels + channel];
            }
        }
        [left, right]
    }

    fn reduce(&self, products: &[u64]) -> Zeroizing<[u64; MAX_CHANNELS]> {
        let mut dot = Zeroizing::new([0u64; MAX_CHANNELS]);
        for terms in products.chunks_exact(self.channels) {
            for (sum, &term) in dot.iter_mut().zip(terms) {
                *sum = sum.wrapping_add(term) & mask(BITS);
            }
        }
        dot
    }
}

pub struct ValuesDealer<C: AllocationContext> {
    _parent: Mask<C>,
    _parent_control: Coordinator<C>,
    mask: Option<DealerMaskFor<C, Ring>>,
    shared: Arc<Registry<C>>,
    released: bool,
}

pub struct ValuesRole<C: AllocationContext> {
    schedule: Schedule,
    parent: Arc<Shared<C>>,
    shared: Arc<Registry<C>>,
    role: u8,
    released: bool,
}

enum NativeFrame<C: AllocationContext> {
    Product(product::FrameFor<C>),
    Floor(arithmetic::FrameFor<C>),
}

pub struct ValuesFrame<C: AllocationContext> {
    body: NativeFrame<C>,
    shared: Arc<Registry<C>>,
}

impl<C: AllocationContext> ValuesFrame<C> {
    pub fn bytes(&self) -> Result<&[u8], Error> {
        self.shared.operation(|_| {
            Ok(match &self.body {
                NativeFrame::Product(frame) => frame.as_bytes(),
                NativeFrame::Floor(frame) => frame.as_bytes(),
            })
        })
    }
}

fn dot_interval(keys: usize, probability: Interval, value: Interval) -> Result<Interval, Error> {
    if probability.lower != 0 || probability.upper != 4097 || value.lower >= value.upper {
        return Err(Error::Domain);
    }
    let scale = (keys as i128).checked_mul(4096).ok_or(Error::Domain)?;
    let lower = value.lower.min(0).checked_mul(scale).ok_or(Error::Domain)?;
    let upper = (value.upper - 1)
        .max(0)
        .checked_mul(scale)
        .ok_or(Error::Domain)?;
    let quarter = 1i128 << (BITS - 2);
    if lower < -quarter || upper >= quarter {
        return Err(Error::Domain);
    }
    Ok(Interval {
        lower,
        upper: upper + 1,
    }
    .shift(SHIFT))
}

/// Expected predecessor owners for one generated AttentionValues handoff.
/// Capture at scheduling from the original owners, before accepting execution
/// inputs. Reissuing either mask for the same descriptor changes its binding.
pub struct ValuesInputPin {
    probability: Binding,
    value: Binding,
    output: EdgeDescriptor,
    next: [u8; 32],
}

/// Only the checked input-pin path can create this dealer owner.
pub struct PinnedValuesDealer<C: AllocationContext>(ValuesDealer<C>);

/// Bilaterally completed context from the exact pinned predecessor owners.
pub struct PinnedValuesMask<C: AllocationContext>(DealerMaskFor<C, Ring>);

impl<C: AllocationContext> PinnedValuesDealer<C> {
    pub fn finish(self) -> Result<PinnedValuesMask<C>, Error> {
        self.0.finish().map(PinnedValuesMask)
    }
}

impl<C: AllocationContext> PinnedValuesMask<C> {
    pub(in crate::masked_wire_reference) fn as_mask(&self) -> &DealerMaskFor<C, Ring> {
        &self.0
    }

    pub(in crate::masked_wire_reference) fn into_mask(self) -> DealerMaskFor<C, Ring> {
        self.0
    }
}

impl ValuesInputPin {
    pub fn from_owners<C: AllocationContext>(
        probability: &Mask<C>,
        value: &DealerMaskFor<C, Ring>,
        output: EdgeDescriptor,
        next: [u8; 32],
    ) -> Self {
        Self {
            probability: probability.binding,
            value: value.binding,
            output,
            next,
        }
    }

    pub fn issue<C: AllocationContext>(
        self,
        dealer: &mut LocalDealerFor<C>,
        parent: Mask<C>,
        parent_control: Coordinator<C>,
        value: DealerMaskFor<C, Ring>,
    ) -> Result<(PinnedValuesDealer<C>, [ValuesRole<C>; 2]), Error> {
        if parent.binding != self.probability || value.binding != self.value {
            return Err(Error::Context);
        }
        let (pending, roles) = attention_values(
            dealer,
            parent,
            parent_control,
            value,
            self.output,
            self.next,
        )?;
        Ok((PinnedValuesDealer(pending), roles))
    }
}

/// Layout: full logical V[key, channel] with public active keys selected in the
/// original softmax order. This local reference accepts owned common masks only.
pub fn attention_values<C: AllocationContext>(
    dealer: &mut LocalDealerFor<C>,
    parent: Mask<C>,
    parent_control: Coordinator<C>,
    value: DealerMaskFor<C, Ring>,
    output: EdgeDescriptor,
    next: [u8; 32],
) -> Result<(ValuesDealer<C>, [ValuesRole<C>; 2]), Error> {
    let probability = parent.binding;
    if !Arc::ptr_eq(&parent.shared, &parent_control.shared) {
        return Err(Error::Context);
    }
    let operation = probability.consumer;
    let softmax = parent.shared.operation(|control| {
        control.require_both_ready()?;
        let state = parent.shared.slots[0]
            .state
            .lock()
            .map_err(|_| Error::Consumed)?;
        Ok(state.keepalive.source.declaration)
    })?;
    let probability_masks = parent.native.as_ref().ok_or(Error::Unsupported)?;
    dealer.input(probability, operation)?;
    dealer.input(value.binding, operation)?;
    dealer.validate(output, false)?;
    let values = value.binding.descriptor;
    let shape = values.shape();
    let [keys, channels] = shape.dimensions() else {
        return Err(Error::Domain);
    };
    let channels = *channels;
    if !(2..=3).contains(&softmax.count)
        || *keys != softmax.input.shape().elements()
        || !(1..=MAX_CHANNELS).contains(&channels)
        || output.shape().dimensions() != [channels]
        || values.numeric() != probability.descriptor.numeric()
        || output.numeric() != values.numeric()
        || output.identity().producer() != operation
        || next == [0; 32]
        || next == operation
        || values.weight_visibility().is_some()
        || output.weight_visibility().is_some()
        || probability.mask_id == value.binding.mask_id
        || !std::ptr::eq(value._lease.budget.budget(), dealer.budget.budget())
        || !std::ptr::eq(parent._lease.budget.budget(), dealer.budget.budget())
    {
        return Err(Error::Context);
    }
    let wires = [probability.descriptor, values, output].map(|edge| edge.identity().wire());
    if wires[0] == wires[1] || wires[..2].contains(&wires[2]) {
        return Err(Error::Context);
    }
    let lanes = usize::from(softmax.count) * channels;
    let first = output.identity().first_tensor_index();
    first.checked_add(lanes as u64).ok_or(Error::Resource)?;
    values
        .identity()
        .first_tensor_index()
        .checked_add(shape.elements() as u64)
        .ok_or(Error::Resource)?;
    let interval = dot_interval(
        usize::from(softmax.count),
        probability.interval.ok_or(Error::Domain)?,
        value.binding.interval.ok_or(Error::Domain)?,
    )?;
    let floor_spec = arithmetic::Spec {
        bits: BITS,
        lanes: channels,
        gate: arithmetic::Gate::GapArs { shift: SHIFT },
    };
    let product_bytes = product::resources_for::<C>(lanes)?.combined_bytes;
    let floor_bytes =
        arithmetic::resources_for_context::<C>(floor_spec)?.combined_reservation_bytes;
    let slot_bytes = custody::arc_bytes::<custody::RoleSlotFor<C, ValuesState<C>>>()?;
    let controls = sum(&[
        custody::arc_bytes::<Registry<C>>()?,
        size_of::<ValuesDealer<C>>(),
        2 * size_of::<ValuesRole<C>>(),
        // Up to all three rounds retained by each role.
        6 * size_of::<ValuesFrame<C>>(),
        size_of::<[u64; 2 * MAX_TERMS + MAX_CHANNELS]>(),
        mask_charge_for::<C>(),
    ])?;
    let total = sum(&[
        product_bytes,
        floor_bytes,
        2 * slot_bytes,
        controls,
        2 * common_charge_for::<C>(),
    ])?;
    let mut lease = LeaseFor::reserve(&dealer.budget, total)?;
    let output = dealer.binding(output, next, Some(interval))?;
    let schedule = Schedule {
        softmax,
        probability,
        value: value.binding,
        output,
        channels,
    };
    let region = digest(&[
        b"pllm.sigma.generated-attention-values.v1\0",
        &operation,
        &probability.digest(),
        &value.binding.digest(),
        &output.digest(),
        softmax.active_positions(),
    ]);
    let product_wire = digest(&[&region, b"products-q24"]);
    let [left, right] = schedule.gather(probability_masks.values(), value.backing.values());
    let fill = |bytes: &mut [u8]| getrandom::fill(bytes).map_err(|_| Error::Randomness);
    let (product_masks, [multiply0, multiply1]) = product::issue_reserved(
        product::Context {
            region,
            stage: digest(&[&region, b"multiply"]),
            inputs: [probability.digest(), value.binding.digest()],
            output: product_wire,
            first,
        },
        &left[..lanes],
        &right[..lanes],
        lease.split(product_bytes)?,
        fill,
    )?;
    let dot_mask = schedule.reduce(product_masks.values());
    let (output_mask, [floor0, floor1]) = arithmetic::issue_reserved_with(
        floor_spec,
        arithmetic::Context {
            plan: dealer.plan,
            session: dealer.session,
            operation: digest(&[&region, b"aggregate-floor"]),
            input_wire: product_wire,
            output_wire: output.digest(),
            first_tensor_index: first,
        },
        &dot_mask[..channels],
        lease.split(floor_bytes)?,
        fill,
    )?;
    let mut slot = |multiply, floor| {
        dealer.budget.budget().allocation()?;
        Ok::<_, Error>(Arc::new(custody::RoleSlotFor {
            state: Mutex::new(ValuesState {
                multiply: Some(multiply),
                floor: Some(floor),
                result: None,
                output_lease: Some(lease.split(common_charge_for::<C>())?),
            }),
            _lease: lease.split(slot_bytes)?,
        }))
    };
    let slots = [slot(multiply0, floor0)?, slot(multiply1, floor1)?];
    dealer.budget.budget().allocation()?;
    let mask = DealerMaskFor {
        backing: MaskBackingFor::Arithmetic(output_mask),
        binding: output,
        _kind: PhantomData,
        _lease: lease.split(mask_charge_for::<C>())?,
    };
    let shared = Arc::new(Registry {
        control: Mutex::default(),
        slots,
        _original_run: None,
        _additional: lease,
    });
    let roles = [0, 1].map(|role| ValuesRole {
        schedule,
        parent: Arc::clone(&parent.shared),
        shared: Arc::clone(&shared),
        role,
        released: false,
    });
    Ok((
        ValuesDealer {
            _parent: parent,
            _parent_control: parent_control,
            mask: Some(mask),
            shared,
            released: false,
        },
        roles,
    ))
}

impl<C: AllocationContext> ValuesDealer<C> {
    pub fn finish(mut self) -> Result<DealerMaskFor<C, Ring>, Error> {
        let result = self.shared.operation(|control| {
            control.require_both_ready()?;
            self.mask.take().ok_or(Error::Consumed)
        });
        self.released = result.is_ok();
        result
    }
}

impl<C: AllocationContext> Drop for ValuesDealer<C> {
    fn drop(&mut self) {
        if !self.released {
            self.shared.abort();
        }
    }
}

impl<C: AllocationContext> ValuesRole<C> {
    pub fn begin(
        &mut self,
        mut probability: Output<C>,
        value: CommonMaskedFor<C, Ring>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ValuesFrame<C>, Error> {
        self.shared.poll_cancelled(cancelled)?;
        let body = self.shared.operation(|_| {
            if probability.role != self.role
                || value.role != self.role
                || !Arc::ptr_eq(&self.parent, &probability.shared)
                || value.binding != self.schedule.value
            {
                return Err(Error::Context);
            }
            let native = self.parent.operation(|control| {
                control.require_both_ready()?;
                let mut state = probability.slot.state.lock().map_err(|_| Error::Consumed)?;
                if state.bindings.output != self.schedule.probability {
                    return Err(Error::Context);
                }
                state.output.take().ok_or(Error::Consumed)
            })?;
            probability.consumed = true;
            let [left, right] = self
                .schedule
                .gather(native.values(), value.backing.values());
            let lanes = usize::from(self.schedule.softmax.count) * self.schedule.channels;
            let mut state = self.shared.slots[usize::from(self.role)]
                .state
                .lock()
                .map_err(|_| Error::Consumed)?;
            state
                .multiply
                .as_mut()
                .ok_or(Error::Consumed)?
                .begin(&left[..lanes], &right[..lanes])
                .map(NativeFrame::Product)
        })?;
        Ok(ValuesFrame {
            body,
            shared: Arc::clone(&self.shared),
        })
    }

    pub fn advance(
        &mut self,
        peer: &[u8],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Option<ValuesFrame<C>>, Error> {
        self.shared.poll_cancelled(cancelled)?;
        self.shared.operation(|control| {
            let mut state = self.shared.slots[usize::from(self.role)]
                .state
                .lock()
                .map_err(|_| Error::Consumed)?;
            let body = if let Some(mut multiply) = state.multiply.take() {
                let products = multiply.finish(peer)?;
                let dot = self.schedule.reduce(products.values());
                NativeFrame::Floor(
                    state
                        .floor
                        .as_mut()
                        .ok_or(Error::Consumed)?
                        .begin(&dot[..self.schedule.channels])?,
                )
            } else {
                match state.floor.as_mut().ok_or(Error::Consumed)?.advance(peer)? {
                    arithmetic::StepFor::Frame(frame) => NativeFrame::Floor(frame),
                    arithmetic::StepFor::Output(output) => {
                        state.result = Some(output);
                        state.floor = None;
                        control.mark_ready(self.role);
                        return Ok(None);
                    }
                }
            };
            Ok(Some(ValuesFrame {
                body,
                shared: Arc::clone(&self.shared),
            }))
        })
    }

    pub fn finish(mut self) -> Result<CommonMaskedFor<C, Ring>, Error> {
        let result = self.shared.operation(|control| {
            control.require_both_ready()?;
            let mut state = self.shared.slots[usize::from(self.role)]
                .state
                .lock()
                .map_err(|_| Error::Consumed)?;
            Ok(CommonMaskedFor {
                backing: CommonBackingFor::Arithmetic(state.result.take().ok_or(Error::Consumed)?),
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

impl<C: AllocationContext> Drop for ValuesRole<C> {
    fn drop(&mut self) {
        if !self.released {
            self.shared.abort();
        }
    }
}
