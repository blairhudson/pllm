//! One-role consuming execution and explicit trusted-dealer material feed.
use super::*;
use crate::fusefss_backend::{Frame, Output};
use std::{ops::Deref, sync::Arc};
use zeroize::Zeroizing;

#[path = "wire.rs"]
pub mod wire;

pub(super) enum Primitive<'a> {
    Conversion(conversions::Party<'a>),
    Predicate(predicates::Party<'a>),
    ReferenceComparison(reference_comparison::Adapter<'a>),
    Lookup(lookup::Party<'a>),
    Gelu(super::super::Party<'a>, bool),
    // Keep the historical scalar runtime layout. Native resources already price
    // this boxed Party's entire owner; the adapter checks its allocation too.
    OneHot(Box<one_hot::Party<'a>>),
    BoundedLookup(Box<BoundedLookup<'a>>),
}

pub(super) enum BoundedTable<'a> {
    Shared(Arc<cache::SharedTable<'a>>),
    Retained(Arc<RetainedTable<'a>>),
}
impl<'a> BoundedTable<'a> {
    pub(super) fn retain(owner: &TableOwner<'a>) -> Result<Self, Error> {
        match owner {
            TableOwner::Shared(table) => Ok(Self::Shared(Arc::clone(table))),
            TableOwner::Retained(table) => Ok(Self::Retained(Arc::clone(table))),
            TableOwner::Local(_) => Err(Error::Domain),
        }
    }
    fn values(&self) -> &[u64] {
        match self {
            Self::Shared(table) => table.table.values(),
            Self::Retained(table) => table.table.values(),
        }
    }
}
pub(super) struct BoundedLookup<'a> {
    pub(super) party: one_hot::Party<'a>,
    table: BoundedTable<'a>,
    // Native reservation already covers Party (now inside this Box), key,
    // state, output and frames. Extra lease covers actual adapter owner delta
    // plus its one zeroizing contraction accumulator; no second output Vec.
    _lease: Lease<'a>,
}
pub(super) fn bounded_lookup_extra_bytes() -> usize {
    size_of::<BoundedLookup<'_>>() - size_of::<one_hot::Party<'_>>()
        + size_of::<Zeroizing<u64>>()
}
impl<'a> BoundedLookup<'a> {
    pub(super) fn new(party: one_hot::Party<'a>, table: BoundedTable<'a>, lease: Lease<'a>) -> Self {
        Self { party, table, _lease: lease }
    }
    fn finish(&mut self, peer: &[u8]) -> Result<Zeroizing<u64>, Error> {
        let output = self.party.finish(peer)?;
        let table = self.table.values();
        if table.len() != 1024 || output.shares().len() != 1024 {
            return Err(Error::Context);
        }
        let mut sum = Zeroizing::new(0u64);
        for (&coefficient, &share) in table.iter().zip(output.shares()) {
            *sum = sum.wrapping_add(coefficient.wrapping_mul(share)) & mask(50);
        }
        // Output retains its native lease through the FULL contraction; it
        // zeroizes here, before caller retires the native/adapter owners.
        drop(output);
        Ok(sum)
    }
}

/// Role-separated envelope. No public constructor, cloning, or key access.
pub struct Material<'a> {
    pub(super) plan: [u8; 32],
    pub(super) operation: [u8; 32],
    pub(super) pc: usize,
    pub(super) role: u8,
    pub(super) primitive: Primitive<'a>,
}

pub(super) enum PrimitiveEvent<'a> {
    Frame(Frame<'a>),
    Output(Output<'a>),
    Scalar(Zeroizing<u64>),
}

impl<'a> Primitive<'a> {
    pub(super) fn start(
        &mut self,
        instruction: Instruction,
        operands: &[u64; 3],
    ) -> Result<Frame<'a>, Error> {
        match (self, instruction) {
            (Self::Conversion(p), Instruction::Convert(..)) => p.start(&operands[..1]),
            (Self::Conversion(p), Instruction::Multiply(..)) => {
                p.start_product(&operands[..1], &operands[1..2])
            }
            (Self::Conversion(p), Instruction::Select(..)) => {
                p.start_phi(&operands[..1], &operands[1..2], &operands[2..])
            }
            (Self::Predicate(p), Instruction::Predicate(..)) => p.start(operands[0]),
            (Self::ReferenceComparison(adapter), Instruction::ReferenceComparison(..)) =>
                reference_comparison::start_reference(adapter, operands[0]),
            (Self::Lookup(p), Instruction::Lookup(..)) => p.start(&operands[..1]),
            (Self::Gelu(p, _), Instruction::Gelu(_)) => p.start(&operands[..1]),
            (Self::OneHot(p), Instruction::CompactTokenOneHot(_)) => p.start(operands[0]),
            (Self::BoundedLookup(p), Instruction::BoundedTableLookup(..)) => p.party.start(operands[0]),
            _ => Err(Error::Context),
        }
    }

    pub(super) fn advance(&mut self, peer: &[u8]) -> Result<PrimitiveEvent<'a>, Error> {
        Ok(match self {
            Self::ReferenceComparison(adapter) =>
                return reference_comparison::finish_reference(adapter, peer),
            Self::Conversion(p) => PrimitiveEvent::Output(p.finish(peer)?),
            Self::Lookup(p) => PrimitiveEvent::Output(p.finish(peer)?),
            Self::OneHot(p) => PrimitiveEvent::Output(p.finish(peer)?),
            Self::BoundedLookup(p) => PrimitiveEvent::Scalar(p.finish(peer)?),
            Self::Predicate(p) => match p.advance(peer)? {
                predicates::Step::Frame(frame) => PrimitiveEvent::Frame(frame),
                predicates::Step::Output(output) => PrimitiveEvent::Scalar(Zeroizing::new(
                    *output.shares().first().ok_or(Error::Domain)?,
                )),
            },
            Self::Gelu(p, advanced) if !*advanced => {
                let frame = p.advance(peer)?;
                *advanced = true;
                PrimitiveEvent::Frame(frame)
            }
            Self::Gelu(p, _) => PrimitiveEvent::Output(p.finish(peer)?),
        })
    }
}

pub(super) fn local_value(instruction: Instruction, role: u8, values: &[u64]) -> Option<u64> {
    Some(match instruction {
        Instruction::Constant(value) => {
            if role == 0 {
                value
            } else {
                0
            }
        }
        Instruction::Add(a, b) => values[a].wrapping_add(values[b]),
        Instruction::Sub(a, b) => values[a].wrapping_sub(values[b]),
        Instruction::PublicMultiply(a, coefficient) => values[a].wrapping_mul(coefficient),
        Instruction::Narrow(a) => values[a],
        _ => return None,
    })
}

pub(super) fn operands(
    instruction: Instruction,
    values: &[u64],
) -> Result<Zeroizing<[u64; 3]>, Error> {
    Ok(Zeroizing::new(match instruction {
        Instruction::Convert(a, _)
        | Instruction::Predicate(a, _, _)
        | Instruction::ReferenceComparison(a, _, _)
        | Instruction::Lookup(a, _)
        | Instruction::BoundedTableLookup(a, _)
        | Instruction::Gelu(a) => [values[a], 0, 0],
        Instruction::Multiply(a, b) => [values[a], values[b], 0],
        Instruction::Select(bit, yes, no) => [values[bit], values[yes], values[no]],
        Instruction::CompactTokenOneHot(_) => [values[0], 0, 0],
        _ => return Err(Error::Context),
    }))
}

/// Frame ownership and its native budget lease pass directly to caller. Drop
/// each exchanged frame after use to preserve the admitted streaming overlap.
pub enum Event<'a> {
    NeedMaterial { pc: usize },
    Frame(Frame<'a>),
    Output(Output<'a>),
}

struct Execution<'a> {
    values: Zeroizing<Vec<u64>>,
    pc: usize,
    active: Option<Primitive<'a>>,
}

/// Exactly one party's additive/XOR registers. No dealer, sibling evaluator,
/// reconstruction API, checkpoint load, or implicit preprocessing cache.
/// Bounded logical source-slot qualification covers ordinary constructors with
/// &Plan and standard Arc<Plan> only. Implicit imported Deref place projections
/// are real Rust calls; their unnamed alias cells are outside that inventory,
/// uniformly on legacy and reference paths. Explicit semantic API calls remain
/// counted. This is not a full stdlib, physical-storage, or CPU-cost certificate.
pub struct Engine<'a, P: Deref<Target = Plan<'a>>> {
    plan: P,
    context: Context,
    role: u8,
    state: Option<Execution<'a>>,
    lease: Lease<'a>,
}

pub type Runtime<'p, 'a> = Engine<'a, &'p Plan<'a>>;
pub type OwnedRuntime<'a> = Engine<'a, Arc<Plan<'a>>>;

pub(super) fn owner_bytes(registers: usize, outputs: usize) -> usize {
    size_of::<Runtime<'_, '_>>() + size_of::<Execution<'_>>() + 4096 + 8 * (registers + outputs)
}

impl<'a> Plan<'a> {
    pub(super) fn issue_bounded_lookup(
        &self,
        pc: usize,
        context: Context,
        issue: impl FnOnce(one_hot::Spec, Context, &'a Budget) -> Result<[one_hot::Party<'a>; 2], Error>,
    ) -> Result<[Primitive<'a>; 2], Error> {
        let Instruction::BoundedTableLookup(_, table) = self.instruction(pc)? else {
            return Err(Error::Domain);
        };
        let spec = self.bounded_lookup_spec(pc)?;
        let extra = bounded_lookup_extra_bytes();
        let budget = self.lease.budget;
        // Full adapter reservation and both fallible allocation admissions come
        // before the native issuer (which admits its own complete native peak).
        let mut reservation = budget.reserve(2 * extra)?;
        budget.allocation()?;
        budget.allocation()?;
        let left_table = BoundedTable::retain(&self.tables[table])?;
        let right_table = BoundedTable::retain(&self.tables[table])?;
        let [left, right] = issue(spec, context, budget)?;
        Ok([
            Primitive::BoundedLookup(Box::new(BoundedLookup::new(
                left, left_table, reservation.split(extra)?,
            ))),
            Primitive::BoundedLookup(Box::new(BoundedLookup::new(
                right, right_table, reservation.split(extra)?,
            ))),
        ])
    }

    /// Immutable public issuance order. Local instructions consume no dealer
    /// material; callers must not infer that distinction from execution errors.
    pub fn material_steps(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.resources.instructions).filter_map(|pc| {
            matches!(
                self.instruction(pc).ok()?,
                Instruction::Convert(..)
                    | Instruction::Multiply(..)
                    | Instruction::Select(..)
                    | Instruction::Predicate(..)
                    | Instruction::ReferenceComparison(..)
                    | Instruction::Lookup(..)
                    | Instruction::BoundedTableLookup(..)
                    | Instruction::Gelu(..)
                    | Instruction::CompactTokenOneHot(..)
            )
            .then_some(pc)
        })
    }

    /// Move the immutable plan into a shared owner. The Plan reservation already
    /// includes its inline metadata and 4096 bytes of owner/alignment slack,
    /// covering Arc's two counters without changing legacy resource identities.
    /// Use this constructor rather than an unmetered external Arc allocation.
    pub fn into_shared(self) -> Result<Arc<Self>, Error> {
        self.lease.budget.allocation()?;
        Ok(Arc::new(self))
    }

    /// Own a shared immutable plan; no self-reference or borrowed outer owner.
    pub fn runtime_owned(
        self: &Arc<Self>,
        role: u8,
        context: Context,
        inputs: &[u64],
    ) -> Result<OwnedRuntime<'a>, Error> {
        Engine::new(Arc::clone(self), role, context, inputs)
    }
    /// Trusted dealer ONLY. Call externally, separately for each requested public
    /// step. Both returned owners use fresh native primitive issuance. Runtime
    /// has no path to this helper. No automatic transport or persistence implied.
    pub fn issue_step(&self, pc: usize, context: Context) -> Result<[Material<'a>; 2], Error> {
        let instruction = self.instruction(pc)?;
        let context = self.step_context(context, pc);
        let budget = self.lease.budget;
        let pair = match instruction {
            Instruction::Convert(..) | Instruction::Multiply(..) | Instruction::Select(..) => {
                conversions::issue(self.conversion_spec(pc)?, context, budget)?
                    .map(Primitive::Conversion)
            }
            Instruction::Predicate(value, signed, threshold) => {
                budget.allocation()?;
                let descriptor =
                    Descriptor::simple_comparison(self.register(value)?.bits, signed, threshold)
                        .map_err(descriptor_error)?;
                predicates::issue(&descriptor, self.source, context, budget)?
                    .map(Primitive::Predicate)
            }
            Instruction::Lookup(_, table) => {
                self.tables[table].issue(1, context)?.map(Primitive::Lookup)
            }
            Instruction::Gelu(_) => {
                let gate = super::super::CompiledGelu::with_backend(
                    budget,
                    super::super::LookupBackend::PublicBoundary,
                )?;
                gate.issue(1, context)?
                    .map(|party| Primitive::Gelu(party, false))
            }
            Instruction::CompactTokenOneHot(_) => {
                let spec = self.one_hot_spec(pc)?;
                // Both adapter allocations are admitted before native entropy.
                budget.allocation()?;
                budget.allocation()?;
                one_hot::issue(spec, context, budget)?
                    .map(|party| Primitive::OneHot(Box::new(party)))
            }
            Instruction::BoundedTableLookup(..) => self.issue_bounded_lookup(pc, context, one_hot::issue)?,
            _ => return Err(Error::Domain),
        };
        let [a, b] = pair;
        let make = |role, primitive| Material {
            plan: self.digest,
            operation: context.operation,
            pc,
            role,
            primitive,
        };
        Ok([make(0, a), make(1, b)])
    }

    /// Construct only one role. Inputs are caller's canonical native ring shares;
    /// semantic range assertions remain fixed public lowering contracts.
    pub fn runtime<'p>(
        &'p self,
        role: u8,
        context: Context,
        inputs: &[u64],
    ) -> Result<Runtime<'p, 'a>, Error> {
        Engine::new(self, role, context, inputs)
    }
}

impl<'a, P: Deref<Target = Plan<'a>>> Engine<'a, P> {
    fn new(plan: P, role: u8, context: Context, inputs: &[u64]) -> Result<Self, Error> {
        if role > 1
            || inputs.len() != plan.inputs.len()
            || inputs
                .iter()
                .zip(&plan.inputs)
                .any(|(&v, &bits)| v > mask(bits))
        {
            return Err(Error::Domain);
        }
        context
            .first_tensor_index
            .checked_add(1)
            .ok_or(Error::Domain)?;
        let lease = plan
            .lease
            .budget
            .reserve(plan.resources.register_owner_bytes_per_party)?;
        let mut values = Zeroizing::new(allocate(plan.resources.registers, plan.lease.budget)?);
        values.extend_from_slice(inputs);
        values.resize(plan.resources.registers, 0);
        Ok(Self {
            plan,
            context,
            role,
            state: Some(Execution {
                values,
                pc: 0,
                active: None,
            }),
            lease,
        })
    }
}

impl<'a, P: Deref<Target = Plan<'a>>> Engine<'a, P> {
    pub fn cancel(&mut self) {
        self.state = None;
    }
    pub fn is_consumed(&self) -> bool {
        self.state.is_none()
    }

    /// Run public local instructions until next preprocessing request or export.
    /// Calling while waiting on peer burns active primitive and all registers.
    pub fn poll(&mut self) -> Result<Event<'a>, Error> {
        let execution = self.state.take().ok_or(Error::Consumed)?;
        if execution.active.is_some() {
            return Err(Error::Context);
        }
        self.local(execution)
    }

    fn local(&mut self, mut execution: Execution<'a>) -> Result<Event<'a>, Error> {
        if self.plan.compact_vocabulary().is_some() {
            if execution.pc != 0 {
                return Err(Error::Context);
            }
            self.state = Some(execution);
            return Ok(Event::NeedMaterial { pc: 0 });
        }
        while execution.pc < self.plan.resources.instructions {
            let pc = execution.pc;
            let dest = self.plan.inputs.len() + pc;
            let m = mask(self.plan.register(dest)?.bits);
            let result = Zeroizing::new(
                match local_value(self.plan.instruction(pc)?, self.role, &execution.values) {
                    Some(value) => value,
                    None => {
                        self.state = Some(execution);
                        return Ok(Event::NeedMaterial { pc });
                    }
                },
            );
            execution.values[dest] = *result & m;
            execution.pc += 1;
        }
        let mut values = Zeroizing::new(allocate(self.plan.output_count(), self.lease.budget)?);
        for index in 0..self.plan.output_count() {
            values.push(execution.values[self.plan.output_index(index)?]);
        }
        if self.plan.lookup_chunks >= REFERENCE_MODE_TAG
            && self.plan.lookup_chunks - REFERENCE_MODE_TAG < MAX_WORK {
            let qr = reference_comparison::layout_quote();
            let quote = match qr { Ok(value) => value, Err(error) => return Err(error) };
            let pm = self.plan.output_count().checked_mul(8);
            let payload = match pm { Some(value) => value, None => return Err(Error::Resource) };
            let ta = payload.checked_add(quote.output);
            let total = match ta { Some(value) => value, None => return Err(Error::Resource) };
            let sr = self.lease.split(total);
            let output_lease = match sr { Ok(value) => value, Err(error) => return Err(error) };
            let output = Output { values, _lease: output_lease };
            let event = Event::Output(output);
            let result = Ok(event);
            return result;
        }
        // Native Output declaration erases values before its split lease refunds.
        Ok(Event::Output(Output {
            values,
            _lease: self.lease.split(8 * self.plan.output_count())?,
        }))
    }

    /// Consume exactly expected role/context/plan/pc material. Wrong feed, wrong
    /// order, malformed inputs and allocation failures burn all active state.
    pub fn feed(&mut self, material: Material<'a>) -> Result<Event<'a>, Error> {
        let mut execution = self.state.take().ok_or(Error::Consumed)?;
        if execution.active.is_some()
            || material.role != self.role
            || material.plan != self.plan.digest
            || material.pc != execution.pc
            || material.operation != self.plan.step_context(self.context, execution.pc).operation
        {
            return Err(Error::Context);
        }
        let instruction = self.plan.instruction(execution.pc)?;
        let mut primitive = material.primitive;
        let operands = operands(instruction, &execution.values)?;
        let frame = primitive.start(instruction, &operands)?;
        if self.plan.lookup_chunks >= REFERENCE_MODE_TAG
            && self.plan.lookup_chunks - REFERENCE_MODE_TAG < MAX_WORK {
            let qr = reference_comparison::layout_quote();
            let quote = match qr { Ok(value) => value, Err(error) => return Err(error) };
            let mut frame = frame;
            let attachment = reference_comparison::retain_frame(&mut frame, &mut self.lease, quote.frame);
            match attachment { Ok(()) => {}, Err(error) => return Err(error) }
            execution.active = Some(primitive);
            self.state = Some(execution);
            let event = Event::Frame(frame);
            let result = Ok(event);
            return result;
        }
        execution.active = Some(primitive);
        self.state = Some(execution);
        Ok(Event::Frame(frame))
    }

    /// Feed transport/dealer exhaustion or failure explicitly. An error burns
    /// registers and any active primitive; remote dealer queues remain external.
    pub fn feed_result(
        &mut self,
        material: Result<Material<'a>, Error>,
    ) -> Result<Event<'a>, Error> {
        match material {
            Ok(material) => self.feed(material),
            Err(error) => {
                let _execution = self.state.take().ok_or(Error::Consumed)?;
                Err(error)
            }
        }
    }

    /// Consume one peer primitive frame. All inner frames bind the derived
    /// plan/context/pc and native primitive role/nonce/round. No outer plaintext
    /// openings are introduced. Replayed or wrong-step frames burn this owner.
    pub fn advance(&mut self, peer: &[u8]) -> Result<Event<'a>, Error> {
        let mut execution = self.state.take().ok_or(Error::Consumed)?;
        let mut primitive = execution.active.take().ok_or(Error::Context)?;
        if let Primitive::OneHot(p) = &primitive {
            if p.resources().vocabulary != self.plan.one_hot_spec(execution.pc)?.vocabulary {
                return Err(Error::Context);
            }
        }
        let value = Zeroizing::new(match primitive.advance(peer)? {
            PrimitiveEvent::Frame(frame) => {
                if self.plan.lookup_chunks >= REFERENCE_MODE_TAG
                    && self.plan.lookup_chunks - REFERENCE_MODE_TAG < MAX_WORK {
                    let qr = reference_comparison::layout_quote();
                    let quote = match qr { Ok(value) => value, Err(error) => return Err(error) };
                    let mut frame = frame;
                    let attachment = reference_comparison::retain_frame(&mut frame, &mut self.lease, quote.frame);
                    match attachment { Ok(()) => {}, Err(error) => return Err(error) }
                    execution.active = Some(primitive);
                    self.state = Some(execution);
                    let event = Event::Frame(frame);
                    let result = Ok(event);
                    return result;
                }
                execution.active = Some(primitive);
                self.state = Some(execution);
                return Ok(Event::Frame(frame));
            }
            PrimitiveEvent::Output(output) if self.plan.compact_vocabulary().is_some() => {
                return Ok(Event::Output(output))
            }
            PrimitiveEvent::Output(output) => *output.shares().first().ok_or(Error::Domain)?,
            PrimitiveEvent::Scalar(value) => *value,
        });
        drop(primitive);
        let dest = self.plan.inputs.len() + execution.pc;
        execution.values[dest] = *value;
        execution.pc += 1;
        self.local(execution)
    }
}

#[cfg(test)]
#[path = "runtime_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "reference_runtime_tests.rs"]
mod reference_tests;
