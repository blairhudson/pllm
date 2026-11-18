//! Inactive, private kind-6 composition seam. Logical source-slot inventory only;
//! not SourceWork, physical storage, erasure, authentication, or activation proof.
use super::*;
use super::runtime::{Primitive, PrimitiveEvent};
use crate::fusefss_backend::{Frame, Output};
use crate::fusefss_backend::wire::{ImportGuard, MaterialPacket};
use predicates::typed_comparison as tc;

type H<'a> = tc::HeapSafeParty<'a>;
type Res<T> = Result<T, Error>;

// The provider already owns this immutable public request. Construction outside
// this borrowed boundary requires its own admission; no packet enters preparation.
pub(super) struct PreparationRequest {
    pub(super) base: Context,
    pub(super) provenance: tc::Provenance,
    pub(super) pc: usize,
    pub(super) role: u8,
    pub(super) nonce: [u8; 32],
}

#[derive(Clone, Copy)]
struct Binding {
    spec: tc::Spec,
    provenance: tc::Provenance,
    context: Context,
    role: u8,
    nonce: [u8; 32],
    plan: [u8; 32],
    operation: [u8; 32],
    pc: usize,
}
struct PreparationStage<'a> { cover: Lease<'a> }
pub(super) struct PreparedImporter<'a> { binding: Binding, cover: Lease<'a> }
pub(super) struct Adapter<'a> { party: H<'a>, cover: Lease<'a> }
// Field order is essential even when export_material consumes native STATE:
// the heap owner must retire before its retained adapter cover on every exit.
struct ExportStage<'a> { party: H<'a>, cover: Lease<'a> }

#[derive(Clone, Copy)]
pub(super) struct LayoutQuote {
    pub(super) retained: usize,
    pub(super) dealer: usize,
    pub(super) runtime: usize,
    pub(super) frame: usize,
    pub(super) output: usize,
}

pub(super) fn prepare_import<'a>(plan: &Plan<'a>, request: &PreparationRequest,
    runtime_budget: &'a Budget) -> Res<PreparedImporter<'a>> {
    let q = layout_quote()?;
    let admission = runtime_budget.reserve(q.retained);
    let cover = match admission {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let stage = PreparationStage { cover };
    let selection = select_binding(plan, request, runtime_budget);
    let binding = match selection {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let prepared = PreparedImporter { binding, cover: stage.cover };
    Ok(prepared)
}

fn select_binding(plan: &Plan<'_>, request: &PreparationRequest,
    runtime_budget: &Budget) -> Res<Binding> {
    let same = std::ptr::eq(plan.lease.budget, runtime_budget);
    if !same || request.role > 1 { return Err(Error::Context); }
    // Also excludes valid legacy tensors, including repeat_tensor(1), before
    // either accessor can enter projection/closure bodies outside the S census.
    if plan.lanes != 0 { return Err(Error::Unsupported); }
    let ir = plan.instruction(request.pc);
    let instruction = match ir {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let spec = match instruction {
        Instruction::ReferenceComparison(value, signed, threshold) => {
            let rr = plan.register(value);
            let register = match rr {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            tc::Spec { input_bits: register.bits, signed, threshold }
        }
        _ => return Err(Error::Domain),
    };
    let nr = tc::native_heap_safe_resources(spec);
    let _native = match nr {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let context = plan.step_context(request.base, request.pc);
    let end = context.first_tensor_index.checked_add(1);
    if end.is_none() { return Err(Error::Domain); }
    let binding = Binding {
        spec, provenance: request.provenance, context,
        role: request.role, nonce: request.nonce,
        plan: plan.digest, operation: context.operation, pc: request.pc,
    };
    Ok(binding)
}

impl<'a> PreparedImporter<'a> {
    pub(super) fn import_packet(self, packet: MaterialPacket<'_>,
        guard: &mut ImportGuard<'_>) -> Res<Material<'a>> {
        let nr = H::import_packet(self.binding.spec, self.binding.provenance,
            self.binding.context, self.binding.role, self.binding.nonce,
            packet, guard, self.cover.budget);
        let party = match nr {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let adapter = Adapter { party, cover: self.cover };
        let primitive = Primitive::ReferenceComparison(adapter);
        let material = Material { plan: self.binding.plan, operation: self.binding.operation,
            pc: self.binding.pc, role: self.binding.role, primitive };
        Ok(material)
    }
    pub(super) fn import_bytes(self, bytes: &[u8],
        guard: &mut ImportGuard<'_>) -> Res<Material<'a>> {
        let nr = H::import_bytes(self.binding.spec, self.binding.provenance,
            self.binding.context, self.binding.role, self.binding.nonce,
            bytes, guard, self.cover.budget);
        let party = match nr {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let adapter = Adapter { party, cover: self.cover };
        let primitive = Primitive::ReferenceComparison(adapter);
        let material = Material { plan: self.binding.plan, operation: self.binding.operation,
            pc: self.binding.pc, role: self.binding.role, primitive };
        Ok(material)
    }
}

pub(super) fn issue_reference<'a>(plan: &Plan<'a>, request: &PreparationRequest,
    runtime_budget: &'a Budget) -> Res<[Material<'a>; 2]> {
    let q = layout_quote()?;
    let total = dealer_admission_bytes(q)?;
    let admission = runtime_budget.reserve(total);
    let cover = match admission {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut stage = PreparationStage { cover };
    let selection = select_binding(plan, request, runtime_budget);
    let binding = match selection {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let ls = stage.cover.split(q.retained);
    let left_cover = match ls {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let rs = stage.cover.split(q.retained);
    let right_cover = match rs {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let nr = tc::issue_heap_safe(binding.spec, binding.provenance,
        binding.context, runtime_budget);
    let pair = match nr {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let [left_party, right_party] = pair;
    let left_adapter = Adapter { party: left_party, cover: left_cover };
    let right_adapter = Adapter { party: right_party, cover: right_cover };
    let left_primitive = Primitive::ReferenceComparison(left_adapter);
    let right_primitive = Primitive::ReferenceComparison(right_adapter);
    let left = Material { plan: binding.plan, operation: binding.operation,
        pc: binding.pc, role: 0, primitive: left_primitive };
    let right = Material { plan: binding.plan, operation: binding.operation,
        pc: binding.pc, role: 1, primitive: right_primitive };
    let result = Ok([left, right]);
    drop(stage);
    result
}

pub(super) fn export_reference<'a>(adapter: Adapter<'a>) -> Res<MaterialPacket<'a>> {
    let mut stage = ExportStage { party: adapter.party, cover: adapter.cover };
    let nr = stage.party.export_material();
    let material = match nr {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let pr = material.into_packet();
    let packet = match pr {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let result = Ok(packet);
    drop(stage);
    result
}

pub(super) fn start_reference<'a>(adapter: &mut Adapter<'a>, share: u64) -> Res<Frame<'a>> {
    let result = adapter.party.start(share);
    result
}
pub(super) fn finish_reference<'a>(adapter: &mut Adapter<'a>, peer: &[u8])
    -> Res<PrimitiveEvent<'a>> {
    let nr = adapter.party.finish(peer);
    let output = match nr {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let event = PrimitiveEvent::Output(output);
    Ok(event)
}

pub(super) fn retain_frame<'a>(frame: &mut Frame<'a>, donor: &mut Lease<'a>, bytes: usize)
    -> Res<()> {
    let destination = &mut frame._lease;
    let result = destination.transfer_from(donor, bytes);
    result
}

fn row(count: usize, bytes: usize) -> Res<usize> {
    count.checked_mul(bytes).ok_or(Error::Resource)
}
fn add(a: usize, b: usize) -> Res<usize> {
    a.checked_add(b).ok_or(Error::Resource)
}
fn rows(entries: &[(usize, usize)]) -> Res<usize> {
    let mut total = 0usize;
    for &(count, bytes) in entries { total = add(total, row(count, bytes)?)?; }
    if total > MAX_ALLOCATION_BYTES { return Err(Error::Resource); }
    Ok(total)
}
fn dealer_admission_bytes(q: LayoutQuote) -> Res<usize> {
    add(row(2, q.retained)?, q.dealer)
}

// Literal source-site rows. Embedded fields are not counted again. Ok(value)
// patterns and destination bindings are distinct. Query/test locals excluded.
// r! only pairs a literal multiplicity with the ACTUAL Rust type's size.
macro_rules! r { ($n:expr, $t:ty) => { ($n, size_of::<$t>()) }; }

fn transfer_rows() -> Res<usize> {
    rows(&[r!(2, &mut Lease<'_>), r!(1, usize), r!(2, &Budget), r!(1, bool),
        r!(2, Option<usize>), r!(2, Res<usize>), r!(2, usize), r!(2, Error), r!(1, Res<()>)])
}

pub(super) fn layout_quote() -> Res<LayoutQuote> {
    // P, including its actual boundary Rx and pure-query propagation error.
    let p = rows(&[r!(1, &Plan<'_>), r!(1, &PreparationRequest), r!(1, &Budget),
        r!(1, LayoutQuote), r!(1, Res<LayoutQuote>), r!(2, Res<Lease<'_>>),
        r!(1, Lease<'_>), r!(1, PreparationStage<'_>), r!(1, Binding),
        r!(1, PreparedImporter<'_>), r!(2, Error), r!(2, Res<PreparedImporter<'_>>),
        r!(1, Lease<'_>), r!(1, Binding), r!(1, Error)])?;
    // S includes the reviewed accessor delta ONCE. Tensor guard above is mandatory.
    let s = rows(&[r!(1, &Plan<'_>), r!(1, &PreparationRequest), r!(1, &Budget),
        r!(2, &Budget), r!(1, bool), r!(2, Res<Instruction>), r!(1, Instruction),
        r!(1, Value), r!(1, bool), r!(1, i64), r!(2, Res<Register>), r!(1, Register),
        r!(1, tc::Spec), r!(1, Res<tc::NativeHeapSafeResources>),
        r!(1, tc::NativeHeapSafeResources), r!(1, Option<u64>), r!(1, Binding),
        r!(3, Error), r!(2, Res<Binding>), r!(1, Instruction), r!(1, Register),
        r!(1, tc::NativeHeapSafeResources),
        r!(2, &Plan<'_>), r!(2, &Plan<'_>), r!(2, usize),
        r!(1, Option<&Instruction>), r!(1, Option<Instruction>),
        r!(1, Option<&Register>), r!(1, Option<Register>)])?;
    let hctx = rows(&[r!(2, &Plan<'_>), r!(1, Context), r!(1, usize), r!(2, Context),
        r!(8, Sha256), r!(1, sha2::digest::Output<Sha256>), r!(1, [u8; 32]),
        r!(2, [u8; 8]), r!(1, u64)])?;
    let m = rows(&[r!(1, PreparedImporter<'_>), r!(1, &mut ImportGuard<'_>),
        r!(1, Res<H<'_>>), r!(1, H<'_>), r!(1, Error), r!(1, Adapter<'_>),
        r!(1, Primitive<'_>), r!(1, Material<'_>), r!(2, Res<Material<'_>>), r!(1, H<'_>)])?;
    let input = size_of::<MaterialPacket<'_>>().max(size_of::<&[u8]>());
    let integration = rows(&[r!(1, &mut Runtime<'_, '_>), r!(1, Res<Event<'_>>),
        r!(1, PreparedImporter<'_>), r!(1, Error)])?;
    let x = rows(&[r!(2, Adapter<'_>), r!(1, ExportStage<'_>), r!(1, &mut H<'_>),
        r!(1, Res<tc::Material<'_>>), r!(1, tc::Material<'_>),
        r!(1, Res<MaterialPacket<'_>>), r!(1, MaterialPacket<'_>),
        r!(1, Res<MaterialPacket<'_>>), r!(2, Res<MaterialPacket<'_>>), r!(2, Error),
        r!(1, tc::Material<'_>), r!(1, MaterialPacket<'_>)])?;
    let o = rows(&[r!(4, &mut Adapter<'_>), r!(2, &mut H<'_>), r!(1, u64),
        r!(1, &[u8]), r!(1, Res<Frame<'_>>), r!(2, Res<Frame<'_>>),
        r!(1, Res<Output<'_>>), r!(1, Output<'_>), r!(1, Error),
        r!(1, PrimitiveEvent<'_>), r!(2, Res<PrimitiveEvent<'_>>), r!(1, Output<'_>)])?;
    let retained = rows(&[(1, p), (1, s), (1, hctx), (1, m), (1, input),
        (1, integration), (1, x), (1, o)])?;
    let i = rows(&[r!(1, &Plan<'_>), r!(1, &PreparationRequest), r!(1, &Budget),
        r!(1, LayoutQuote), r!(1, Res<LayoutQuote>), r!(1, usize), r!(1, Res<usize>),
        r!(2, Res<Lease<'_>>), r!(1, Lease<'_>), r!(1, PreparationStage<'_>),
        r!(1, Binding), r!(4, Res<Lease<'_>>), r!(2, &mut Lease<'_>), r!(2, Lease<'_>),
        r!(1, Res<[H<'_>; 2]>), r!(1, [H<'_>; 2]), r!(2, H<'_>),
        r!(2, Adapter<'_>), r!(2, Primitive<'_>), r!(2, Material<'_>),
        r!(1, Res<[Material<'_>; 2]>), r!(2, Res<[Material<'_>; 2]>), r!(7, Error),
        r!(3, Lease<'_>), r!(1, Binding), r!(1, [H<'_>; 2])])?;
    let dealer = rows(&[(1, i), (1, s), (1, hctx)])?;
    let qf_site = rows(&[r!(1, Res<LayoutQuote>), r!(1, LayoutQuote), r!(2, Error),
        r!(1, Frame<'_>), r!(1, &mut Frame<'_>), r!(1, &mut Lease<'_>),
        r!(1, Event<'_>), r!(1, Res<Event<'_>>), r!(1, LayoutQuote)])?;
    let qf_helper = rows(&[r!(1, &mut Frame<'_>), r!(2, &mut Lease<'_>),
        r!(1, usize), r!(1, Res<()>), r!(2, Res<()>)])?;
    let qf = rows(&[(2, qf_site), (1, qf_helper), (1, transfer_rows()?)])?;
    let qo = rows(&[r!(1, Res<LayoutQuote>), r!(1, LayoutQuote), r!(2, Option<usize>),
        r!(2, usize), r!(2, Res<Lease<'_>>), r!(1, &mut Lease<'_>), r!(1, Lease<'_>),
        r!(1, Output<'_>), r!(1, Event<'_>), r!(1, Res<Event<'_>>), r!(2, Error),
        r!(1, LayoutQuote), r!(2, usize), r!(1, Lease<'_>)])?;
    let frame = add(size_of::<Frame<'_>>(), qf)?;
    let output = add(size_of::<Output<'_>>(), qo)?;
    Ok(LayoutQuote { retained, dealer, runtime: 0, frame, output })
}

pub(super) fn builder_supplement_bytes() -> Res<usize> {
    let method = rows(&[r!(1, &mut Builder<'_>), r!(1, Value), r!(1, bool), r!(1, i64),
        r!(2, usize), r!(1, Res<usize>), r!(2, Res<Lease<'_>>), r!(1, Lease<'_>),
        r!(1, Option<usize>), r!(1, Res<usize>), r!(2, &mut Lease<'_>), r!(1, Res<()>),
        r!(1, &Builder<'_>), r!(1, Res<()>), r!(1, &Builder<'_>), r!(1, Res<Register>),
        r!(1, Register), r!(1, tc::Spec), r!(1, Res<NativeCost>), r!(1, NativeCost),
        r!(1, &mut Builder<'_>), r!(1, Res<()>), r!(1, &mut Builder<'_>),
        r!(1, Instruction), r!(1, Register), r!(1, Res<Value>), r!(1, Value),
        r!(2, Res<XorValue>), r!(9, Error)])?;
    let finish = rows(&[r!(1, Res<LayoutQuote>), r!(1, LayoutQuote), r!(4, usize),
        r!(4, Option<usize>), r!(4, Res<usize>), r!(5, Error)])?;
    let room = rows(&[r!(1, &Builder<'_>), r!(1, usize), r!(1, Res<()>)])?;
    let reg = rows(&[r!(1, &Builder<'_>), r!(1, Value), r!(1, Option<&Register>),
        r!(1, Option<Register>), r!(1, Res<Register>)])?;
    let arithmetic = rows(&[r!(1, &Builder<'_>), r!(1, Value), r!(1, &Builder<'_>),
        r!(1, Res<Register>), r!(1, Register), r!(1, Error), r!(1, Res<Register>)])?;
    let push = rows(&[r!(1, &mut Builder<'_>), r!(1, Instruction), r!(1, Register),
        r!(1, &Builder<'_>), r!(1, Res<()>), r!(1, Error), r!(1, usize),
        r!(2, &mut Sha256), r!(1, &Instruction), r!(1, &Register), r!(1, Res<Value>)])?;
    let charge = rows(&[r!(1, &mut Builder<'_>), r!(1, NativeCost), r!(1, Option<usize>),
        r!(1, Res<usize>), r!(1, usize), r!(1, Resources), r!(1, usize),
        r!(19, Error), r!(18, Res<usize>), r!(1, Res<()>)])?;
    let charge_add = rows(&[r!(2, usize), r!(1, Option<usize>), r!(1, Res<usize>)])?;
    let hash_instruction = rows(&[r!(1, &mut Sha256), r!(1, &Instruction),
        r!(1, HashWriter<'_>), r!(1, std::fmt::Arguments<'_>), r!(1, std::fmt::Result)])?;
    let hash_register = rows(&[r!(1, &mut Sha256), r!(1, &Register),
        r!(1, HashWriter<'_>), r!(1, std::fmt::Arguments<'_>), r!(1, std::fmt::Result)])?;
    let write_str = rows(&[r!(1, &mut HashWriter<'_>), r!(1, &str), r!(1, &[u8]),
        r!(1, std::fmt::Result)])?;
    rows(&[(1, method), (1, finish), (1, transfer_rows()?), (2, room),
        (1, reg), (1, arithmetic), (1, push), (1, charge), (18, charge_add),
        (1, hash_instruction), (1, hash_register), (2, write_str)])
}

mod issued;

#[cfg(test)]
#[path = "reference_comparison_tests.rs"]
mod tests;
