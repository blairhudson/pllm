//! Separate seed-helper and dormant envelope/local-drop source evidence.
//! Dormant local issuer rows; candidates are not payment, backing or fit.
//! Each callable witness borrows the operational definition; nothing is called.
//! All layouts belong to this compilation unit; 'static is layout substitution.
use super::super::{
    add, new_context_stage_t, stage_t_context_builder, stage_t_seed_layout_error,
    stage_t_seed_sum_exceeds, Budget, Context, Error, Ledger, NativeError,
    OwnedCharged, OwnedExternalCharge, SourceAdmission, DecoderWorkload, Configured,
};
use std::{
    alloc::{Layout, LayoutError}, array::IntoIter, convert::Infallible,
    mem::{align_of, size_of}, ops::{ControlFlow, RangeInclusive, Deref, DerefMut},
    sync::{Arc, Mutex, OnceLock, MutexGuard, PoisonError, LockResult},
};

pub(super) type Abi = [usize; 2];
type Q = OwnedExternalCharge;
type OC = OwnedCharged<Context>;
type Root = Arc<OC>;
type Res<T> = Result<T, Error>;

const fn abi<T>() -> Abi { [size_of::<T>(), align_of::<T>()] }

/// Actual/formal tuple cells and their separate retirement reference operands.
/// Identical types do not imply a shared occurrence, residence or payer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct BoundaryLayouts {
    pub(super) actual: Abi,
    pub(super) formal: Abi,
    pub(super) actual_shared: Abi,
    pub(super) actual_retirement: Abi,
    pub(super) formal_retirement: Abi,
    pub(super) output: Abi,
    pub(super) returned: Abi,
    pub(super) output_shared: Abi,
    pub(super) output_retirement: Abi,
    pub(super) returned_retirement: Abi,
}
const fn boundary<A, R>() -> BoundaryLayouts {
    BoundaryLayouts {
        actual: abi::<A>(), formal: abi::<A>(), actual_shared: abi::<&A>(),
        actual_retirement: abi::<&mut A>(), formal_retirement: abi::<&mut A>(),
        output: abi::<R>(), returned: abi::<R>(), output_shared: abi::<&R>(),
        output_retirement: abi::<&mut R>(), returned_retirement: abi::<&mut R>(),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ItemLayouts {
    pub(super) item: Abi,
    pub(super) shared: Abi,
    pub(super) retirement: Abi,
}
const fn item<F>(_: &F) -> ItemLayouts {
    ItemLayouts { item: abi::<F>(), shared: abi::<&F>(), retirement: abi::<&mut F>() }
}

/// Exact adapter/callback tuple padding, not capture-field approximations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct UnaryLayouts {
    pub(super) item: ItemLayouts,
    pub(super) receiver: Abi,
    pub(super) receiver_retirement: Abi,
    pub(super) adapter: BoundaryLayouts,
    pub(super) call: BoundaryLayouts,
    pub(super) callback: BoundaryLayouts,
    pub(super) mapped: Abi,
    pub(super) mapped_retirement: Abi,
    pub(super) nominal_captures: Abi,
    pub(super) captures_retirement: Abi,
}
const fn unary<R, A, B, M, F>(f: &F) -> UnaryLayouts
where F: FnOnce(A) -> B,
{
    UnaryLayouts {
        item: item(f), receiver: abi::<R>(), receiver_retirement: abi::<&mut R>(),
        adapter: boundary::<(R, F), M>(), call: boundary::<(F, (A,)), B>(),
        callback: boundary::<(A,), B>(), mapped: abi::<M>(),
        mapped_retirement: abi::<&mut M>(), nominal_captures: abi::<()>(),
        captures_retirement: abi::<&mut ()>(),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct TryLayouts {
    pub(super) result: Abi,
    pub(super) result_retirement: Abi,
    pub(super) flow: Abi,
    pub(super) flow_retirement: Abi,
    pub(super) residual: Abi,
    pub(super) residual_retirement: Abi,
    pub(super) success: Abi,
    pub(super) success_retirement: Abi,
    pub(super) error: Abi,
    pub(super) error_retirement: Abi,
}
const fn try_layouts<T, E>() -> TryLayouts {
    TryLayouts {
        result: abi::<Result<T, E>>(), result_retirement: abi::<&mut Result<T, E>>(),
        flow: abi::<ControlFlow<Result<Infallible, E>, T>>(),
        flow_retirement: abi::<&mut ControlFlow<Result<Infallible, E>, T>>(),
        residual: abi::<Result<Infallible, E>>(),
        residual_retirement: abi::<&mut Result<Infallible, E>>(),
        success: abi::<T>(), success_retirement: abi::<&mut T>(),
        error: abi::<E>(), error_retirement: abi::<&mut E>(),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ContextBuilderLayouts {
    pub(super) factory: ItemLayouts,
    pub(super) factory_boundary: BoundaryLayouts,
    pub(super) factory_call: BoundaryLayouts,
    pub(super) builder: ItemLayouts,
    pub(super) native_item: ItemLayouts,
    pub(super) native_boundary: BoundaryLayouts,
    pub(super) native_call: BoundaryLayouts,
    pub(super) callback_call: BoundaryLayouts,
    pub(super) callback_boundary: BoundaryLayouts,
    pub(super) budget_loan: Abi,
    pub(super) budget_loan_retirement: Abi,
    pub(super) capture_operand: Abi,
    pub(super) capture_retirement: Abi,
    pub(super) ledger: Abi,
    pub(super) ledger_retirement: Abi,
    pub(super) context_fields: [Abi; 2],
    pub(super) context_field_retirements: [Abi; 2],
    pub(super) charged: Abi,
    pub(super) charged_retirement: Abi,
    pub(super) charged_fields: [Abi; 2],
    pub(super) charged_field_retirements: [Abi; 2],
    pub(super) root: Abi,
    pub(super) root_retirement: Abi,
    pub(super) native_try: TryLayouts,
    pub(super) callback_try: TryLayouts,
    pub(super) mapped_try: TryLayouts,
    pub(super) helper_try: TryLayouts,
    pub(super) helper_item: ItemLayouts,
    pub(super) helper_boundary: BoundaryLayouts,
    pub(super) helper_call: BoundaryLayouts,
    // In this helper view containing layouts remain operands only. The separate
    // envelope view below borrows the actual four-argument associated item.
    pub(super) admission: Abi,
    pub(super) admission_retirement: Abi,
}

const fn context_builder_layouts<Factory, F, Native, Helper>(
    factory: &Factory, native: &Native, helper: &Helper,
) -> ContextBuilderLayouts
where
    Factory: FnOnce(Option<Ledger>) -> F,
    F: for<'a> FnOnce(&'a Budget) -> Result<Context, NativeError>,
    Native: FnOnce(Q, F) -> Result<OC, NativeError>,
    Helper: FnOnce(Q, Option<Ledger>) -> Res<Root>,
{
    ContextBuilderLayouts {
        factory: item(factory),
        factory_boundary: boundary::<(Option<Ledger>,), F>(),
        factory_call: boundary::<(Factory, (Option<Ledger>,)), F>(),
        builder: ItemLayouts { item: abi::<F>(), shared: abi::<&F>(), retirement: abi::<&mut F>() },
        native_item: item(native),
        native_boundary: boundary::<(Q, F), Result<OC, NativeError>>(),
        native_call: boundary::<(Native, (Q, F)), Result<OC, NativeError>>(),
        callback_call: boundary::<(F, (&'static Budget,)), Result<Context, NativeError>>(),
        callback_boundary: boundary::<(&'static Budget,), Result<Context, NativeError>>(),
        budget_loan: abi::<&Budget>(), budget_loan_retirement: abi::<&mut &Budget>(),
        capture_operand: abi::<Option<Ledger>>(), capture_retirement: abi::<&mut Option<Ledger>>(),
        ledger: abi::<Ledger>(), ledger_retirement: abi::<&mut Ledger>(),
        context_fields: [abi::<OnceLock<OwnedCharged<super::super::Configured>>>(), abi::<Option<Mutex<Ledger>>>()],
        context_field_retirements: [abi::<&mut OnceLock<OwnedCharged<super::super::Configured>>>(),
            abi::<&mut Option<Mutex<Ledger>>>()],
        charged: abi::<OC>(), charged_retirement: abi::<&mut OC>(),
        charged_fields: [abi::<Context>(), abi::<Q>()],
        charged_field_retirements: [abi::<&mut Context>(), abi::<&mut Q>()],
        root: abi::<Root>(), root_retirement: abi::<&mut Root>(),
        native_try: try_layouts::<OC, NativeError>(),
        callback_try: try_layouts::<Context, NativeError>(),
        mapped_try: try_layouts::<OC, Error>(), helper_try: try_layouts::<Root, Error>(),
        helper_item: item(helper), helper_boundary: boundary::<(Q, Option<Ledger>), Res<Root>>(),
        helper_call: boundary::<(Helper, (Q, Option<Ledger>)), Res<Root>>(),
        admission: abi::<SourceAdmission>(), admission_retirement: abi::<&mut SourceAdmission>(),
    }
}

pub(super) const CONTEXT_BUILDER: ContextBuilderLayouts = context_builder_layouts(
    &stage_t_context_builder, &Q::try_build::<Context>, &new_context_stage_t,
);

/// Public native seam types at the selected try_build body. These are layout
/// operands, not the resize/reservation/failure/drop source rows (still owed).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct TryBuildControlLayouts {
    pub(super) checked_inline_sub: BoundaryLayouts,
    pub(super) payload_bytes: BoundaryLayouts,
    pub(super) checked_payload_add: BoundaryLayouts,
    pub(super) resource_ok_or: BoundaryLayouts,
    pub(super) resize: BoundaryLayouts,
    pub(super) budget: BoundaryLayouts,
    pub(super) inline_try: TryLayouts,
    pub(super) resize_try: TryLayouts,
}
pub(super) const TRY_BUILD_CONTROL: TryBuildControlLayouts = TryBuildControlLayouts {
    checked_inline_sub: boundary::<(usize, usize), Option<usize>>(),
    payload_bytes: boundary::<(&Q,), usize>(),
    checked_payload_add: boundary::<(usize, usize), Option<usize>>(),
    resource_ok_or: boundary::<(Option<usize>, NativeError), Result<usize, NativeError>>(),
    resize: boundary::<(&mut Q, usize), Result<(), NativeError>>(),
    budget: boundary::<(&'static Q,), &'static Budget>(),
    inline_try: try_layouts::<usize, NativeError>(), resize_try: try_layouts::<(), NativeError>(),
};

pub(super) const MUTEX_MAP: UnaryLayouts =
    unary::<Option<Ledger>, Ledger, Mutex<Ledger>, Option<Mutex<Ledger>>, _>(&Mutex::<Ledger>::new);
pub(super) const SUM_PREDICATE: UnaryLayouts =
    unary::<Option<u64>, u64, bool, bool, _>(&stage_t_seed_sum_exceeds);

/// Actual method items, including nested callable tuples. Lifetimes below are
/// layout substitutions only: no borrow is created, extended or dereferenced.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct MethodLayouts {
    pub(super) item: ItemLayouts,
    pub(super) boundary: BoundaryLayouts,
    pub(super) call: BoundaryLayouts,
}
const fn method1<A, R, F>(f: &F) -> MethodLayouts where F: FnOnce(A) -> R {
    MethodLayouts { item: item(f), boundary: boundary::<(A,), R>(),
        call: boundary::<(F, (A,)), R>() }
}
const fn method2<A, B, R, F>(f: &F) -> MethodLayouts where F: FnOnce(A, B) -> R {
    MethodLayouts { item: item(f), boundary: boundary::<(A, B), R>(),
        call: boundary::<(F, (A, B)), R>() }
}
const fn method3<A, B, C0, R, F>(f: &F) -> MethodLayouts where F: FnOnce(A, B, C0) -> R {
    MethodLayouts { item: item(f), boundary: boundary::<(A, B, C0), R>(),
        call: boundary::<(F, (A, B, C0)), R>() }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct AdmissionLayouts {
    pub(super) envelope: MethodLayouts,
    pub(super) contains: MethodLayouts,
    pub(super) checked_add: MethodLayouts,
    pub(super) admission_try: TryLayouts,
    pub(super) root_try: TryLayouts,
}
const fn admission_layouts<F>(f: &F) -> AdmissionLayouts
where F: FnOnce(Q, DecoderWorkload, u64, u64) -> Res<SourceAdmission>,
{
    AdmissionLayouts {
        envelope: MethodLayouts { item: item(f),
            boundary: boundary::<(Q, DecoderWorkload, u64, u64), Res<SourceAdmission>>(),
            call: boundary::<(F, (Q, DecoderWorkload, u64, u64)), Res<SourceAdmission>>() },
        contains: method2::<&'static RangeInclusive<u64>, &'static u64, bool, _>(
            &RangeInclusive::<u64>::contains::<u64>),
        checked_add: method2::<u64, u64, Option<u64>, _>(&u64::checked_add),
        admission_try: try_layouts::<SourceAdmission, Error>(),
        root_try: try_layouts::<Root, Error>(),
    }
}
pub(super) const ADMISSION_ABI: AdmissionLayouts =
    admission_layouts(&SourceAdmission::seed_admission_envelope_stage_t);
type Guard = MutexGuard<'static, Ledger>;
type Poison = PoisonError<Guard>;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct AdmissionDropLayouts {
    // Source-owned receiver/formal/result/return cells only. Not a function
    // item, nested FnOnce tuple, vtable or compiled drop-glue ABI witness.
    pub(super) destructor_entry: BoundaryLayouts,
    pub(super) root_deref: MethodLayouts,
    pub(super) payload: MethodLayouts,
    pub(super) configured_get: MethodLayouts,
    pub(super) configured_none: MethodLayouts,
    pub(super) ledger_ref: MethodLayouts,
    pub(super) lock: MethodLayouts,
    pub(super) poison: MethodLayouts,
    pub(super) guard_mut: MethodLayouts,
    pub(super) guard_drop_entry: BoundaryLayouts,
}
pub(super) const ADMISSION_DROP_ABI: AdmissionDropLayouts = AdmissionDropLayouts {
    destructor_entry: boundary::<(&'static mut SourceAdmission,), ()>(),
    root_deref: method1::<&'static Root, &'static OC, _>(&<Root as Deref>::deref),
    payload: method1::<&'static OC, &'static Context, _>(&OC::payload),
    configured_get: method1::<&'static OnceLock<OwnedCharged<Configured>>, Option<&'static OwnedCharged<Configured>>, _>(
        &OnceLock::<OwnedCharged<Configured>>::get),
    configured_none: method1::<&'static Option<&'static OwnedCharged<Configured>>, bool, _>(
        &Option::<&OwnedCharged<Configured>>::is_none),
    ledger_ref: method1::<&'static Option<Mutex<Ledger>>, Option<&'static Mutex<Ledger>>, _>(
        &Option::<Mutex<Ledger>>::as_ref),
    lock: method1::<&'static Mutex<Ledger>, LockResult<Guard>, _>(&Mutex::<Ledger>::lock),
    poison: method1::<Poison, Guard, _>(&PoisonError::<Guard>::into_inner),
    guard_mut: method1::<&'static mut Guard, &'static mut Ledger, _>(&<Guard as DerefMut>::deref_mut),
    guard_drop_entry: boundary::<(&'static mut Guard,), ()>(),
};
pub(super) const LAYOUT_ERROR: UnaryLayouts = unary::<
    Result<(Layout, usize), LayoutError>, LayoutError, Error, Res<(Layout, usize)>, _,
>(&stage_t_seed_layout_error);
pub(super) const NATIVE_ERROR: UnaryLayouts =
    unary::<Result<OC, NativeError>, NativeError, Error, Res<OC>, _>(&Error::Native);

/// try_fold has a binary callback. It is NOT a unary adapter over a pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct FoldLayouts {
    pub(super) item: ItemLayouts,
    pub(super) array: Abi,
    pub(super) array_retirement: Abi,
    pub(super) iterator: Abi,
    pub(super) iterator_retirement: Abi,
    pub(super) iterator_loan: Abi,
    pub(super) iterator_loan_retirement: Abi,
    pub(super) initial: Abi,
    pub(super) initial_retirement: Abi,
    pub(super) adapter: BoundaryLayouts,
    pub(super) owned_call: BoundaryLayouts,
    pub(super) mutable_call: BoundaryLayouts,
    pub(super) callback: BoundaryLayouts,
    pub(super) next: Abi,
    pub(super) next_retirement: Abi,
    pub(super) result_try: TryLayouts,
    pub(super) fold_flow: Abi,
    pub(super) fold_flow_retirement: Abi,
}
const fn fold_layouts<F>(f: &F) -> FoldLayouts
where F: FnMut(usize, usize) -> Res<usize>,
{
    FoldLayouts {
        item: item(f), array: abi::<[usize; 22]>(), array_retirement: abi::<&mut [usize; 22]>(),
        iterator: abi::<IntoIter<usize, 22>>(), iterator_retirement: abi::<&mut IntoIter<usize, 22>>(),
        iterator_loan: abi::<&mut IntoIter<usize, 22>>(),
        iterator_loan_retirement: abi::<&mut &mut IntoIter<usize, 22>>(),
        initial: abi::<usize>(), initial_retirement: abi::<&mut usize>(),
        adapter: boundary::<(&mut IntoIter<usize, 22>, usize, F), Res<usize>>(),
        owned_call: boundary::<(F, (usize, usize)), Res<usize>>(),
        mutable_call: boundary::<(&mut F, (usize, usize)), Res<usize>>(),
        callback: boundary::<(usize, usize), Res<usize>>(),
        next: abi::<Option<usize>>(), next_retirement: abi::<&mut Option<usize>>(),
        result_try: try_layouts::<usize, Error>(),
        fold_flow: abi::<ControlFlow<Result<Infallible, Error>, usize>>(),
        fold_flow_retirement: abi::<&mut ControlFlow<Result<Infallible, Error>, usize>>(),
    }
}
pub(super) const FLOOR_FOLD: FoldLayouts = fold_layouts(&add);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct FloorLayouts {
    pub(super) context_item: ItemLayouts,
    pub(super) root_item: ItemLayouts,
    pub(super) arc_item: ItemLayouts,
    pub(super) context: BoundaryLayouts,
    pub(super) root: BoundaryLayouts,
    pub(super) arc: BoundaryLayouts,
    pub(super) arc_new: BoundaryLayouts,
    pub(super) payload_new: BoundaryLayouts,
    pub(super) extend: BoundaryLayouts,
    pub(super) pad: BoundaryLayouts,
    pub(super) size: BoundaryLayouts,
    pub(super) checked_sub: BoundaryLayouts,
    pub(super) option_ok_or: BoundaryLayouts,
    pub(super) layout_try: TryLayouts,
    pub(super) scalar_try: TryLayouts,
}
pub(super) const FLOORS: FloorLayouts = FloorLayouts {
    context_item: item(&super::super::stage_t_seed_context_control_bytes),
    root_item: item(&SourceAdmission::root_control_bytes_stage_t),
    arc_item: item(&super::super::stage_t_seed_arc_header_bytes::<OC>),
    context: boundary::<(), Res<usize>>(), root: boundary::<(), Res<usize>>(),
    arc: boundary::<(), Res<usize>>(),
    arc_new: boundary::<(), Layout>(), payload_new: boundary::<(), Layout>(),
    extend: boundary::<(&Layout, Layout), Result<(Layout, usize), LayoutError>>(),
    pad: boundary::<(&Layout,), Layout>(), size: boundary::<(&Layout,), usize>(),
    checked_sub: boundary::<(usize, usize), Option<usize>>(),
    option_ok_or: boundary::<(Option<usize>, Error), Res<usize>>(),
    layout_try: try_layouts::<(Layout, usize), Error>(), scalar_try: try_layouts::<usize, Error>(),
};

// Source accounting follows the compiler C/B/H/Q/traffic/Z convention. It is a
// conservative sum of source alternatives, not native stack, CPU, RSS, a paid
// invocation, or a bound on atomic retries. Rows below stop at explicit imports.
// The helper-only view keeps its two entries independent. The separate actual
// dormant envelope below connects them with explicit forwarding/alias edges.
// Path masks describe local source/frontier alternatives, not a runtime trace:
// a floor returning Success can precede a caller's later Capacity refusal. Std
// unwind masks are conservative boundary alternatives, not a claimed concrete
// panic site. The existing nongrow resize definition is inventoried even though
// this selected positive-inline construction takes its grow branch. No negative
// credit, old-S subtraction or disjointness/payment assertion follows.
use super::super::{fixed_add, fixed_mul, fixed_u64, FixedControl};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) enum HelperInstance {
    Root, RootFloor, RootArc, Context, ContextFloor, ContextArc,
    Factory, NativeBuild, NativeResize, Callback, NativeMap, PredicateDefinition,
    AdmissionEnvelope, AdmissionDrop, SelectedPredicate,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) enum HelperRole {
    InitialSponsorRequired, UnselectedDefinition,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) enum Path {
    Overflow, Capacity, NativeRefusal, FloorUnwind, NativeUnwind, CallbackUnwind,
    Success, AllocatorAbort,
}
const fn path(p: Path) -> u16 { 1 << p as u16 }
const O: u16 = path(Path::Overflow);
const C: u16 = path(Path::Capacity);
const N: u16 = path(Path::NativeRefusal);
const FU: u16 = path(Path::FloorUnwind);
const NU: u16 = path(Path::NativeUnwind);
const CU: u16 = path(Path::CallbackUnwind);
const S: u16 = path(Path::Success);
const A: u16 = path(Path::AllocatorAbort);
const FLOOR_PATHS: u16 = O | FU | S;
const LIVE: u16 = O | C | N | FU | NU | CU | S | A;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) struct Cell {
    pub(in crate::original_source) layout: Abi,
    pub(in crate::original_source) retirement: Abi,
    pub(in crate::original_source) enumeration: bool,
}
const EMPTY: Cell = Cell { layout: [0, 1], retirement: [0, 1], enumeration: false };
const fn cell<T>(enumeration: bool) -> Cell {
    Cell { layout: abi::<T>(), retirement: abi::<&mut T>(), enumeration }
}
const fn raw_cell(layout: Abi, retirement: Abi, enumeration: bool) -> Cell {
    Cell { layout, retirement, enumeration }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) struct HelperSite {
    pub(in crate::original_source) id: &'static str,
    pub(in crate::original_source) kind: &'static str,
    pub(in crate::original_source) paths: u16,
    pub(in crate::original_source) count: usize,
    pub(in crate::original_source) control: (u64, u64, u64, usize),
    pub(in crate::original_source) cells: [Cell; 4],
    pub(in crate::original_source) cells_used: usize,
}
const fn control(k: usize, v: usize, p: usize, s: usize) -> (u64, u64, u64, usize) {
    let row = FixedControl { k: fixed_u64(k), v: fixed_u64(v), p: fixed_u64(p), s };
    (row.k, row.v, row.p, row.s)
}
const fn site(id: &'static str, kind: &'static str, paths: u16, count: usize,
    row: (u64, u64, u64, usize), cells: [Cell; 4], cells_used: usize) -> HelperSite
{ HelperSite { id, kind, paths, count, control: row, cells, cells_used } }
const fn call(id: &'static str, b: BoundaryLayouts, paths: u16, count: usize, enumeration: bool) -> HelperSite {
    let bytes = fixed_mul(2, fixed_add(b.actual[0], b.output[0]));
    site(id, "C", paths, count, control(1, 1, bytes, bytes), [
        raw_cell(b.actual, b.actual_retirement, false),
        raw_cell(b.formal, b.formal_retirement, false),
        raw_cell(b.output, b.output_retirement, enumeration),
        raw_cell(b.returned, b.returned_retirement, enumeration),
    ], 4)
}
const fn c<A0, R>(id: &'static str, paths: u16, count: usize, enumeration: bool) -> HelperSite {
    call(id, boundary::<A0, R>(), paths, count, enumeration)
}
const fn binding(id: &'static str, ty: Abi, z: Abi, paths: u16, count: usize, enumeration: bool) -> HelperSite {
    site(id, "B", paths, count, control(0, 1, fixed_mul(2, ty[0]), fixed_mul(2, ty[0])),
        [raw_cell(ty, z, enumeration), raw_cell(ty, z, enumeration), EMPTY, EMPTY], 2)
}
const fn b<T>(id: &'static str, paths: u16, count: usize, enumeration: bool) -> HelperSite {
    binding(id, abi::<T>(), abi::<&mut T>(), paths, count, enumeration)
}
const fn h<T>(id: &'static str, paths: u16, count: usize, enumeration: bool) -> HelperSite {
    site(id, "H", paths, count, control(0, 1,
        fixed_add(size_of::<T>(), fixed_mul(2, size_of::<bool>())),
        fixed_add(size_of::<T>(), size_of::<bool>())),
        [cell::<T>(enumeration), cell::<bool>(false), EMPTY, EMPTY], 2)
}
const fn question(id: &'static str, t: TryLayouts, paths: u16, count: usize) -> HelperSite {
    let p = fixed_add(t.result[0], fixed_add(fixed_mul(2, t.flow[0]),
        fixed_add(t.success[0], fixed_add(fixed_mul(2, t.residual[0]), t.error[0]))));
    let s = fixed_add(t.flow[0], fixed_add(t.residual[0], fixed_add(t.success[0], t.error[0])));
    site(id, "Q", paths, count, control(0, 2, p, s), [
        raw_cell(t.flow, t.flow_retirement, true), raw_cell(t.residual, t.residual_retirement, true),
        raw_cell(t.success, t.success_retirement, false), raw_cell(t.error, t.error_retirement, true),
    ], 4)
}
const fn q<T, E>(id: &'static str, paths: u16, count: usize) -> HelperSite {
    question(id, try_layouts::<T, E>(), paths, count)
}
const fn traffic(id: &'static str, ty: Abi, transfers: usize, events: usize, paths: u16, count: usize) -> HelperSite {
    site(id, "traffic", paths, count, control(0, events, fixed_mul(transfers, ty[0]), 0), [EMPTY; 4], 0)
}
const fn t<T>(id: &'static str, transfers: usize, events: usize, paths: u16, count: usize) -> HelperSite {
    traffic(id, abi::<T>(), transfers, events, paths, count)
}

// A call row owns its actual/formal/result/return cells. A binding row owns its
// producer/binding cells. Z retires those logical cells by mutable reference;
// it does NOT recursively drop backing. Escaped/deep owners are separate edges.
const fn retirement(s: HelperSite) -> (u64, u64, u64, usize) {
    let mut enums = 0;
    let mut bytes = 0;
    let mut i = 0;
    while i < s.cells_used {
        if s.cells[i].enumeration { enums = fixed_add(enums, 1); }
        bytes = fixed_add(bytes, s.cells[i].retirement[0]); i = fixed_add(i, 1);
    }
    control(s.cells_used, enums, fixed_mul(2, bytes), bytes)
}

const ROOT_SOURCE: &[HelperSite] = &[
    call("entry", FLOORS.root, FLOOR_PATHS, 1, true),
    call("context.floor", FLOORS.context, FLOOR_PATHS, 1, true),
    question("context.floor.?", FLOORS.scalar_try, FLOOR_PATHS, 1),
    b::<usize>("early.query.constant", FLOOR_PATHS, 1, false),
    c::<(usize, usize), Res<usize>>("add.query", FLOOR_PATHS, 1, true),
    q::<usize, Error>("add.query.?", FLOOR_PATHS, 1),
    b::<usize>("bytes", FLOOR_PATHS, 1, false),
    b::<usize>("early.reserve.constant", FLOOR_PATHS, 1, false),
    c::<(usize, usize), Res<usize>>("add.reserve", FLOOR_PATHS, 1, true),
    t::<Res<usize>>("return", 2, 0, FLOOR_PATHS, 1),
];
const FLOOR_SOURCE: &[HelperSite] = &[
    // The 22 literal size_of operands and products are separately typed below.
    b::<[usize; 22]>("slots", FLOOR_PATHS, 1, false),
    c::<([usize; 22],), IntoIter<usize, 22>>("into_iter", FLOOR_PATHS, 1, false),
    binding("iter", FLOOR_FOLD.iterator, FLOOR_FOLD.iterator_retirement, FLOOR_PATHS, 1, false),
    b::<&[usize; 22]>("slots.loan", FLOOR_PATHS, 1, false),
    c::<(&[usize; 22],), usize>("size_of_val.slots", FLOOR_PATHS, 1, false),
    b::<&IntoIter<usize, 22>>("iter.loan", FLOOR_PATHS, 1, false),
    c::<(&IntoIter<usize, 22>,), usize>("size_of_val.iter", FLOOR_PATHS, 1, false),
    c::<(usize, usize), Res<usize>>("add.containers", FLOOR_PATHS, 1, true),
    q::<usize, Error>("add.containers.?", FLOOR_PATHS, 1),
    b::<usize>("bytes", FLOOR_PATHS, 1, false),
    b::<&mut IntoIter<usize, 22>>("iter.mutable.loan", FLOOR_PATHS, 1, false),
    call("arc.floor", FLOORS.arc, FLOOR_PATHS, 1, true),
    q::<usize, Error>("arc.floor.?", FLOOR_PATHS, 1),
    c::<(usize, usize), Res<usize>>("add.arc", FLOOR_PATHS, 1, true),
    q::<usize, Error>("add.arc.?", FLOOR_PATHS, 1),
    binding("fold.item", FLOOR_FOLD.item.item, FLOOR_FOLD.item.retirement, FLOOR_PATHS, 1, false),
    call("try_fold", FLOOR_FOLD.adapter, FLOOR_PATHS, 1, true),
    // Logical 22-element callback bound, not recursive std instruction counts.
    call("fold.mutable.call", FLOOR_FOLD.mutable_call, FLOOR_PATHS, 22, true),
    call("fold.callback", FLOOR_FOLD.callback, FLOOR_PATHS, 22, true),
    t::<Res<usize>>("fold.callback.return", 2, 0, FLOOR_PATHS, 22),
    t::<Res<usize>>("return", 2, 0, FLOOR_PATHS, 1),
];
const ARC_SOURCE: &[HelperSite] = &[
    call("layout.controls", FLOORS.arc_new, FLOOR_PATHS, 1, false),
    call("layout.payload", FLOORS.payload_new, FLOOR_PATHS, 1, false),
    b::<&Layout>("extend.loan", FLOOR_PATHS, 1, false),
    call("extend", FLOORS.extend, FLOOR_PATHS, 1, true),
    binding("mapper.item", LAYOUT_ERROR.item.item, LAYOUT_ERROR.item.retirement, FLOOR_PATHS, 1, false),
    call("map_err", LAYOUT_ERROR.adapter, FLOOR_PATHS, 1, true),
    h::<Result<(Layout, usize), LayoutError>>("map_err.match", FLOOR_PATHS, 1, true),
    call("mapper.call", LAYOUT_ERROR.call, O | FU, 1, true),
    call("mapper.formal", LAYOUT_ERROR.callback, O | FU, 1, true),
    b::<Error>("mapper.Overflow", O | FU, 1, true),
    t::<Error>("mapper.return", 2, 0, O | FU, 1),
    b::<Res<(Layout, usize)>>("map_err.Ok", FLOOR_PATHS, 1, true),
    t::<(Layout, usize)>("map_err.success.field", 1, 0, FLOOR_PATHS, 1),
    b::<Res<(Layout, usize)>>("map_err.Err", O | FU, 1, true),
    t::<Error>("map_err.error.field", 1, 0, O | FU, 1),
    question("layout.?", FLOORS.layout_try, FLOOR_PATHS, 1),
    b::<Layout>("layout", FLOOR_PATHS, 1, false),
    b::<usize>("offset", FLOOR_PATHS, 1, false),
    b::<&Layout>("pad.loan", FLOOR_PATHS, 1, false),
    call("pad_to_align", FLOORS.pad, FLOOR_PATHS, 1, false),
    b::<&Layout>("size.loan", FLOOR_PATHS, 1, false),
    call("size", FLOORS.size, FLOOR_PATHS, 1, false),
    c::<(), usize>("size_of.payload", FLOOR_PATHS, 1, false),
    c::<(usize, usize), Res<usize>>("add.offset.payload", FLOOR_PATHS, 1, true),
    q::<usize, Error>("add.offset.payload.?", FLOOR_PATHS, 1),
    call("checked_sub", FLOORS.checked_sub, FLOOR_PATHS, 1, true),
    b::<Error>("eager.Overflow", FLOOR_PATHS, 1, true),
    call("ok_or", FLOORS.option_ok_or, FLOOR_PATHS, 1, true),
    h::<Option<usize>>("ok_or.match", FLOOR_PATHS, 1, true),
    b::<Res<usize>>("ok_or.Ok", FLOOR_PATHS, 1, true),
    b::<Res<usize>>("ok_or.Err", O | FU, 1, true),
    q::<usize, Error>("sub.?", FLOOR_PATHS, 1),
    c::<(usize, usize), Res<usize>>("add.padding", FLOOR_PATHS, 1, true),
    t::<Res<usize>>("return", 2, 0, FLOOR_PATHS, 1),
];
const ADD_SOURCE: &[HelperSite] = &[
    c::<(usize, usize), Option<usize>>("checked_add", FLOOR_PATHS, 1, true),
    b::<Error>("eager.Overflow", FLOOR_PATHS, 1, true),
    c::<(Option<usize>, Error), Res<usize>>("ok_or", FLOOR_PATHS, 1, true),
    h::<Option<usize>>("ok_or.match", FLOOR_PATHS, 1, true),
    b::<Res<usize>>("ok_or.Ok", FLOOR_PATHS, 1, true),
    b::<Res<usize>>("ok_or.Err", O | FU, 1, true),
    t::<usize>("success.forward", 1, 0, FLOOR_PATHS, 1),
    t::<Error>("error.forward", 1, 0, O | FU, 1),
    t::<Res<usize>>("return", 2, 0, FLOOR_PATHS, 1),
];

const CONTEXT_SOURCE: &[HelperSite] = &[
    call("entry", CONTEXT_BUILDER.helper_boundary, LIVE, 1, true),
    b::<&Q>("controller.loan", LIVE, 1, false),
    call("payload_bytes", TRY_BUILD_CONTROL.payload_bytes, LIVE, 1, false),
    call("context.floor", FLOORS.context, LIVE, 1, true),
    q::<usize, Error>("context.floor.?", LIVE, 1),
    t::<usize>("floor.compare", 2, 1, LIVE, 1),
    b::<bool>("floor.less", LIVE, 1, false), h::<bool>("floor.if", LIVE, 1, false),
    b::<Error>("Capacity", C, 1, true), b::<Res<Root>>("Capacity.Err", C, 1, true),
    t::<Error>("Capacity.field", 1, 0, C, 1),
    t::<Res<Root>>("Capacity.return", 2, 0, C, 1),
    binding("factory.item", CONTEXT_BUILDER.factory.item, CONTEXT_BUILDER.factory.retirement, N | NU | CU | S | A, 1, false),
    call("factory", CONTEXT_BUILDER.factory_boundary, N | NU | CU | S | A, 1, false),
    call("try_build", CONTEXT_BUILDER.native_boundary, N | NU | CU | S | A, 1, true),
    // Eager function-item operand exists even when native returned Ok.
    binding("native.mapper.item", NATIVE_ERROR.item.item, NATIVE_ERROR.item.retirement, N | S | A, 1, false),
    call("native.map_err", NATIVE_ERROR.adapter, N | S | A, 1, true),
    h::<Result<OC, NativeError>>("native.map_err.match", N | S | A, 1, true),
    b::<Res<OC>>("native.map_err.Ok", S | A, 1, true),
    t::<OC>("native.map_err.success.field", 1, 0, S | A, 1),
    b::<Res<OC>>("native.map_err.Err", N, 1, true),
    t::<Error>("native.map_err.error.field", 1, 0, N, 1),
    question("native.?", CONTEXT_BUILDER.mapped_try, N | S | A, 1),
    binding("charged", CONTEXT_BUILDER.charged, CONTEXT_BUILDER.charged_retirement, S | A, 1, false),
    c::<(OC,), Root>("Arc.new", S | A, 1, false),
    t::<Root>("Ok.root.field", 1, 0, S, 1),
    b::<Res<Root>>("Ok.root", S, 1, true), t::<Res<Root>>("return", 2, 0, S, 1),
];
const FACTORY_SOURCE: &[HelperSite] = &[
    // Formal Option<Ledger> remains distinct from the helper's Copy parameter
    // cell. F is measured from the real factory output, not this capture type.
    b::<Option<Ledger>>("capture.operand", N | NU | CU | S | A, 1, true),
    binding("closure", CONTEXT_BUILDER.builder.item, CONTEXT_BUILDER.builder.retirement, N | NU | CU | S | A, 1, false),
    traffic("return", CONTEXT_BUILDER.factory_boundary.output, 2, 0, N | NU | CU | S | A, 1),
];
const NATIVE_BUILD_SOURCE: &[HelperSite] = &[
    c::<(), usize>("size_of.owned", N | NU | CU | S | A, 1, false),
    c::<(), usize>("size_of.self", N | NU | CU | S | A, 1, false),
    call("inline.checked_sub", TRY_BUILD_CONTROL.checked_inline_sub, N | NU | CU | S | A, 1, true),
    b::<NativeError>("inline.Resource", N | NU | CU | S | A, 1, true),
    call("inline.ok_or", TRY_BUILD_CONTROL.resource_ok_or, N | NU | CU | S | A, 1, true),
    h::<Option<usize>>("inline.match", N | NU | CU | S | A, 1, true),
    b::<Result<usize, NativeError>>("inline.Ok", N | NU | CU | S | A, 1, true),
    b::<Result<usize, NativeError>>("inline.Err", N, 1, true),
    question("inline.?", TRY_BUILD_CONTROL.inline_try, N | NU | CU | S | A, 1),
    b::<usize>("inline_bytes", N | NU | CU | S | A, 1, false),
    b::<&Q>("payload.loan", N | NU | CU | S | A, 1, false),
    call("payload_bytes", TRY_BUILD_CONTROL.payload_bytes, N | NU | CU | S | A, 1, false),
    call("payload.checked_add", TRY_BUILD_CONTROL.checked_payload_add, N | NU | CU | S | A, 1, true),
    b::<NativeError>("payload.Resource", N | NU | CU | S | A, 1, true),
    call("payload.ok_or", TRY_BUILD_CONTROL.resource_ok_or, N | NU | CU | S | A, 1, true),
    h::<Option<usize>>("payload.match", N | NU | CU | S | A, 1, true),
    b::<Result<usize, NativeError>>("payload.Ok", N | NU | CU | S | A, 1, true),
    b::<Result<usize, NativeError>>("payload.Err", N, 1, true),
    question("payload.?", TRY_BUILD_CONTROL.inline_try, N | NU | CU | S | A, 1),
    b::<usize>("payload_bytes.binding", N | NU | CU | S | A, 1, false),
    b::<&mut Q>("resize.loan", N | NU | CU | S | A, 1, false),
    call("resize", TRY_BUILD_CONTROL.resize, N | NU | CU | S | A, 1, true),
    question("resize.?", TRY_BUILD_CONTROL.resize_try, N | NU | CU | S | A, 1),
    b::<&Q>("budget.loan", CU | S | A, 1, false),
    call("budget", TRY_BUILD_CONTROL.budget, CU | S | A, 1, false),
    // No selected callback Err exists: it constructs Ok(Context) unconditionally.
    call("builder.call", CONTEXT_BUILDER.callback_call, CU | S | A, 1, true),
    call("builder.formal", CONTEXT_BUILDER.callback_boundary, CU | S | A, 1, true),
    question("builder.?", CONTEXT_BUILDER.callback_try, CU | S | A, 1),
    b::<Context>("payload", S | A, 1, false),
    t::<Context>("owned.payload.field", 1, 0, S | A, 1),
    t::<Q>("owned.charge.field", 1, 0, S | A, 1),
    binding("OwnedCharged", CONTEXT_BUILDER.charged, CONTEXT_BUILDER.charged_retirement, S | A, 1, false),
    b::<Result<OC, NativeError>>("Ok.owned", S | A, 1, true),
    t::<OC>("Ok.owned.field", 1, 0, S | A, 1),
    t::<Result<OC, NativeError>>("return", 2, 0, N | S | A, 1),
];
const RESIZE_SOURCE: &[HelperSite] = &[
    c::<(), usize>("size_of.self", N | NU | S, 1, false),
    c::<(usize, usize), Option<usize>>("checked_add", N | NU | S, 1, true),
    b::<NativeError>("Resource", N | NU | S, 1, true),
    c::<(Option<usize>, NativeError), Result<usize, NativeError>>("ok_or", N | NU | S, 1, true),
    h::<Option<usize>>("ok_or.match", N | NU | S, 1, true),
    b::<Result<usize, NativeError>>("ok_or.Ok", N | NU | S, 1, true),
    b::<Result<usize, NativeError>>("ok_or.Err", N, 1, true),
    q::<usize, NativeError>("bytes.?", N | NU | S, 1), b::<usize>("bytes", N | NU | S, 1, false),
    t::<usize>("compare", 2, 1, N | NU | S, 1), b::<bool>("greater", N | NU | S, 1, false),
    h::<bool>("if", N | NU | S, 1, false),
    t::<usize>("growth.subtract", 2, 1, N | NU | S, 1), b::<usize>("growth.increment", N | NU | S, 1, false),
    b::<&Arc<Budget>>("growth.arc.loan", N | NU | S, 1, false),
    c::<(&Arc<Budget>,), &Budget>("growth.arc.deref", N | NU | S, 1, false),
    c::<(&Budget, usize), Result<(), NativeError>>("reserve_bytes.import", N | NU | S, 1, true),
    q::<(), NativeError>("reserve.?", N | NU | S, 1),
    // Inline Context is nonzero, so selected try_build always grows; the public
    // resize definition's else arm remains separately inventoried, not executed
    // as a second reservation or a refund in this selected occurrence.
    t::<usize>("shrink.subtract", 2, 1, S, 1), b::<usize>("shrink.released", S, 1, false),
    b::<&Arc<Budget>>("shrink.arc.loan", S, 1, false),
    c::<(&Arc<Budget>,), &Budget>("shrink.arc.deref", S, 1, false),
    c::<(&Budget, usize), ()>("release_bytes.import", S, 1, false),
    t::<usize>("bytes.write", 1, 1, S, 1), b::<Result<(), NativeError>>("Ok.unit", S, 1, true),
    t::<Result<(), NativeError>>("return", 2, 0, N | S, 1),
];
const CALLBACK_SOURCE: &[HelperSite] = &[
    c::<(), OnceLock<OwnedCharged<super::super::Configured>>>("OnceLock.new", CU | S | A, 1, false),
    traffic("configured.field", CONTEXT_BUILDER.context_fields[0], 1, 0, CU | S | A, 1),
    binding("Mutex.item", MUTEX_MAP.item.item, MUTEX_MAP.item.retirement, CU | S | A, 1, false),
    call("Option.map", MUTEX_MAP.adapter, CU | S | A, 1, true),
    h::<Option<Ledger>>("Option.match", CU | S | A, 1, true),
    b::<Ledger>("Some.ledger", CU | S | A, 1, false),
    call("Mutex.call", MUTEX_MAP.call, CU | S | A, 1, false),
    call("Mutex.formal", MUTEX_MAP.callback, CU | S | A, 1, false),
    b::<Option<Mutex<Ledger>>>("map.Some", CU | S | A, 1, true),
    t::<Mutex<Ledger>>("map.Some.field", 1, 0, CU | S | A, 1),
    b::<Option<Mutex<Ledger>>>("map.None", CU | S | A, 1, true),
    traffic("ledger.field", CONTEXT_BUILDER.context_fields[1], 1, 0, S | A, 1),
    b::<Context>("Context", S | A, 1, false), b::<Result<Context, NativeError>>("Ok.context", S | A, 1, true),
    t::<Context>("Ok.context.field", 1, 0, S | A, 1),
    t::<Result<Context, NativeError>>("return", 2, 0, S | A, 1),
];
const NATIVE_MAP_SOURCE: &[HelperSite] = &[
    call("mapper.call", NATIVE_ERROR.call, N, 1, true),
    call("mapper.formal", NATIVE_ERROR.callback, N, 1, true),
    b::<Error>("Native", N, 1, true), t::<NativeError>("Native.field", 1, 0, N, 1), t::<Error>("return", 2, 0, N, 1),
];
const PREDICATE_SOURCE: &[HelperSite] = &[
    // Standalone helper-view witness only; selected envelope occurrence below
    // replaces (never adds) this view in combined execution accounting.
    call("definition.boundary", SUM_PREDICATE.callback, S, 1, false),
    b::<u64>("forty", S, 1, false), t::<u64>("compare", 2, 1, S, 1),
    b::<bool>("greater", S, 1, false), t::<bool>("return", 2, 0, S, 1),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) struct FloorOperand {
    pub(in crate::original_source) name: &'static str,
    pub(in crate::original_source) ty: Abi,
}
const fn operand<T>(name: &'static str) -> FloorOperand { FloorOperand { name, ty: abi::<T>() } }
pub(in crate::original_source) const FLOOR_OPERANDS: [FloorOperand; 22] = [
    operand::<Context>("Context"), operand::<OnceLock<OwnedCharged<super::super::Configured>>>("Configured.cell"),
    operand::<OC>("OwnedCharged.Context"), operand::<Root>("Arc.root"),
    operand::<SourceAdmission>("SourceAdmission"), operand::<super::super::ReserveBootstrapPhase>("ReserveBootstrapPhase"),
    operand::<super::super::PrivatePreparedConfiguration>("PrivatePreparedConfiguration"),
    operand::<Res<SourceAdmission>>("Result.SourceAdmission"),
    operand::<Res<super::super::ReserveBootstrapPhase>>("Result.ReserveBootstrapPhase"),
    operand::<Res<super::super::PrivatePreparedConfiguration>>("Result.PrivatePreparedConfiguration"),
    operand::<Result<OwnedCharged<super::super::Configured>, OwnedCharged<super::super::Configured>>>("Configured.set.result"),
    operand::<super::super::json::Limits>("json.Limits"),
    operand::<Result<super::super::json::ValueQuote, super::super::json::Error>>("json.ValueQuote.result"),
    operand::<super::super::json::ValueQuote>("json.ValueQuote"),
    operand::<Result<OwnedCharged<super::super::ImportedValue>, super::super::json::Error>>("json.ImportedValue.result"),
    operand::<OwnedCharged<Vec<u8>>>("OwnedCharged.raw"), operand::<Result<OC, NativeError>>("native.Context.result"),
    operand::<Res<Root>>("root.result"), operand::<Option<Ledger>>("Option.Ledger"),
    operand::<Mutex<Ledger>>("Mutex.Ledger"), operand::<Result<u64, std::num::TryFromIntError>>("u64.conversion.result"),
    operand::<super::super::JsonPayment>("JsonPayment"),
];
const SLOT_SOURCE: &[HelperSite] = &[
    c::<(), usize>("size_of", FLOOR_PATHS, 1, false), b::<usize>("three", FLOOR_PATHS, 1, false),
    t::<usize>("multiply.read", 2, 1, FLOOR_PATHS, 1), b::<usize>("multiply.result", FLOOR_PATHS, 1, false),
];
const PAYLOAD_ACCESSOR_SOURCE: &[HelperSite] = &[
    c::<(), usize>("size_of.self", S, 1, false),
    t::<usize>("subtract.read", 2, 1, S, 1),
    b::<usize>("difference", S, 1, false), t::<usize>("return", 2, 0, S, 1),
];
const BUDGET_ACCESSOR_SOURCE: &[HelperSite] = &[
    b::<&Arc<Budget>>("arc.loan", CU | S | A, 1, false),
    c::<(&Arc<Budget>,), &Budget>("arc.deref", CU | S | A, 1, false),
    t::<&Budget>("return", 2, 0, CU | S | A, 1),
];

#[derive(Clone, Copy, Debug)]
pub(in crate::original_source) struct Occurrence {
    pub(in crate::original_source) instance: HelperInstance,
    pub(in crate::original_source) edge: &'static str,
    pub(in crate::original_source) definition: &'static str,
    pub(in crate::original_source) role: HelperRole,
    pub(in crate::original_source) repeats: usize,
    pub(in crate::original_source) sites: &'static [HelperSite],
}
const fn occurrence(instance: HelperInstance, edge: &'static str, definition: &'static str,
    repeats: usize, sites: &'static [HelperSite]) -> Occurrence
{ Occurrence { instance, edge, definition, role: HelperRole::InitialSponsorRequired, repeats, sites } }
use HelperInstance as I;
pub(in crate::original_source) const HELPER_OCCURRENCES: &[Occurrence] = &[
    occurrence(I::Root, "root.entry", "SourceAdmission::root_control_bytes_stage_t", 1, ROOT_SOURCE),
    occurrence(I::RootFloor, "root.context.floor", "stage_t_seed_context_control_bytes", 1, FLOOR_SOURCE),
    occurrence(I::RootFloor, "root.floor.literal", "context.floor.slot", 22, SLOT_SOURCE),
    occurrence(I::RootArc, "root.floor.arc", "stage_t_seed_arc_header_bytes::<OC>", 1, ARC_SOURCE),
    occurrence(I::Root, "root.add.query", "add", 1, ADD_SOURCE),
    occurrence(I::Root, "root.add.reserve", "add", 1, ADD_SOURCE),
    occurrence(I::RootFloor, "root.floor.add.containers", "add", 1, ADD_SOURCE),
    occurrence(I::RootFloor, "root.floor.add.arc", "add", 1, ADD_SOURCE),
    occurrence(I::RootFloor, "root.floor.fold.add", "add", 22, ADD_SOURCE),
    occurrence(I::RootArc, "root.arc.add.offset", "add", 1, ADD_SOURCE),
    occurrence(I::RootArc, "root.arc.add.padding", "add", 1, ADD_SOURCE),
    occurrence(I::Context, "context.entry", "new_context_stage_t", 1, CONTEXT_SOURCE),
    occurrence(I::ContextFloor, "context.context.floor", "stage_t_seed_context_control_bytes", 1, FLOOR_SOURCE),
    occurrence(I::ContextFloor, "context.floor.literal", "context.floor.slot", 22, SLOT_SOURCE),
    occurrence(I::ContextArc, "context.floor.arc", "stage_t_seed_arc_header_bytes::<OC>", 1, ARC_SOURCE),
    occurrence(I::ContextFloor, "context.floor.add.containers", "add", 1, ADD_SOURCE),
    occurrence(I::ContextFloor, "context.floor.add.arc", "add", 1, ADD_SOURCE),
    occurrence(I::ContextFloor, "context.floor.fold.add", "add", 22, ADD_SOURCE),
    occurrence(I::ContextArc, "context.arc.add.offset", "add", 1, ADD_SOURCE),
    occurrence(I::ContextArc, "context.arc.add.padding", "add", 1, ADD_SOURCE),
    occurrence(I::Factory, "context.factory", "stage_t_context_builder", 1, FACTORY_SOURCE),
    occurrence(I::NativeBuild, "context.try_build", "OwnedExternalCharge::try_build::<Context,F>", 1, NATIVE_BUILD_SOURCE),
    occurrence(I::NativeResize, "native.resize", "OwnedExternalCharge::resize_payload", 1, RESIZE_SOURCE),
    occurrence(I::Callback, "native.builder", "stage_t_context_builder::opaque_F", 1, CALLBACK_SOURCE),
    occurrence(I::NativeMap, "context.map_err", "Error::Native", 1, NATIVE_MAP_SOURCE),
    occurrence(I::Context, "context.payload_bytes", "OwnedExternalCharge::payload_bytes", 1, PAYLOAD_ACCESSOR_SOURCE),
    occurrence(I::NativeBuild, "native.payload_bytes", "OwnedExternalCharge::payload_bytes", 1, PAYLOAD_ACCESSOR_SOURCE),
    occurrence(I::NativeBuild, "native.budget", "OwnedExternalCharge::budget", 1, BUDGET_ACCESSOR_SOURCE),
];
pub(in crate::original_source) const PREDICATE_DEFINITION: Occurrence = Occurrence {
    instance: I::PredicateDefinition, edge: "unselected.admission.predicate", definition: "stage_t_seed_sum_exceeds",
    role: HelperRole::UnselectedDefinition, repeats: 1, sites: PREDICATE_SOURCE,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) enum EndpointAction { RetireCell, Transfer, ImportDeepDrop, EscapedOwner }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) struct OwnerEndpoint {
    pub(in crate::original_source) id: &'static str,
    pub(in crate::original_source) owner: &'static str,
    pub(in crate::original_source) paths: u16,
    pub(in crate::original_source) order: usize,
    pub(in crate::original_source) action: EndpointAction,
    pub(in crate::original_source) layout: Abi,
    pub(in crate::original_source) retirement: Abi,
    pub(in crate::original_source) enumeration: bool,
    pub(in crate::original_source) import: Option<&'static str>,
}
const fn endpoint(id: &'static str, owner: &'static str, paths: u16, order: usize,
    action: EndpointAction, layout: Abi, z: Abi, enumeration: bool, import: Option<&'static str>) -> OwnerEndpoint
{ OwnerEndpoint { id, owner, paths, order, action, layout, retirement: z, enumeration, import } }
use EndpointAction as E;
pub(in crate::original_source) const OWNER_ENDPOINTS: &[OwnerEndpoint] = &[
    endpoint("helper.ledger.early", "helper.ledger.copy.cell", O | C | FU, 0, E::RetireCell,
        abi::<Option<Ledger>>(), abi::<&mut Option<Ledger>>(), true, None),
    endpoint("helper.controller.early", "controller", O | C | FU, 1, E::ImportDeepDrop,
        abi::<Q>(), abi::<&mut Q>(), false, Some("NATIVE_CHARGE_DROP")),
    endpoint("factory.capture.once", "factory.F", N | NU | CU | S | A, 0, E::Transfer,
        CONTEXT_BUILDER.builder.item, CONTEXT_BUILDER.builder.retirement, false, None),
    endpoint("native.builder.before.self", "native.F", N | NU, 0, E::RetireCell,
        CONTEXT_BUILDER.builder.item, CONTEXT_BUILDER.builder.retirement, false, None),
    endpoint("native.capture.before.self", "native.F.capture", N | NU, 1, E::RetireCell,
        CONTEXT_BUILDER.capture_operand, CONTEXT_BUILDER.capture_retirement, true, None),
    endpoint("native.self.after.builder", "controller", N | NU, 2, E::ImportDeepDrop,
        abi::<Q>(), abi::<&mut Q>(), false, Some("NATIVE_CHARGE_DROP")),
    endpoint("callback.capture.consume", "native.F.capture", CU | S | A, 0, E::Transfer,
        CONTEXT_BUILDER.capture_operand, CONTEXT_BUILDER.capture_retirement, true, None),
    endpoint("callback.configured.partial", "callback.configured.field", CU, 1, E::ImportDeepDrop,
        CONTEXT_BUILDER.context_fields[0], CONTEXT_BUILDER.context_field_retirements[0], false, Some("EMPTY_ONCELOCK_RETIREMENT")),
    endpoint("callback.ledger.partial", "callback.ledger.field", CU, 0, E::ImportDeepDrop,
        CONTEXT_BUILDER.context_fields[1], CONTEXT_BUILDER.context_field_retirements[1], true, Some("MUTEX_OPTION_RETIREMENT")),
    endpoint("callback.self.unwind", "controller", CU, 2, E::ImportDeepDrop,
        abi::<Q>(), abi::<&mut Q>(), false, Some("NATIVE_CHARGE_DROP")),
    endpoint("context.to.charged", "Context", S | A, 0, E::Transfer, abi::<Context>(), abi::<&mut Context>(), false, None),
    endpoint("charge.to.charged", "controller", S | A, 1, E::Transfer, abi::<Q>(), abi::<&mut Q>(), false, None),
    endpoint("charged.to.arc", "OwnedCharged.Context", S | A, 0, E::Transfer, abi::<OC>(), abi::<&mut OC>(), false, None),
    // Arc::new may abort, not return a recoverable allocator error. No refund or
    // final owner Drop is manufactured on that terminal abort branch.
    endpoint("root.escape", "Arc.root", S, 0, E::EscapedOwner, abi::<Root>(), abi::<&mut Root>(), false, Some("FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP")),
    endpoint("helper.ledger.success", "helper.ledger.copy.cell", N | NU | CU | S, 3, E::RetireCell,
        abi::<Option<Ledger>>(), abi::<&mut Option<Ledger>>(), true, None),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) enum ImportStatus { Unresolved, QualifiedInherited }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) struct HelperImport {
    pub(in crate::original_source) id: &'static str,
    pub(in crate::original_source) contract: &'static str,
    pub(in crate::original_source) occurrences: usize,
    pub(in crate::original_source) deep_owner: bool,
    pub(in crate::original_source) status: ImportStatus,
}
pub(in crate::original_source) const HELPER_IMPORTS: &[HelperImport] = &[
    HelperImport { id: "ADMISSION_ENVELOPE", contract: "UNRESOLVED: aggregate prior payment/final custody; real new_stage_t and dormant prepare_stage_t now connect clamp/Work guard, accepted envelope, take/map/install/error/unwind in STAGE_T_ISSUER_SOURCE and producer_census. Local source connection is not actual caller sponsorship, final escaped-root cleanup or whole seed closure", occurrences: 1, deep_owner: false, status: ImportStatus::Unresolved },
    HelperImport { id: "NATIVE_RESERVATION", contract: "Budget::reserve_bytes/release_bytes inherited normal dependency contract; one terminal proposal logical slice, no atomic retry/CPU bound; private native body and opaque reservation F NOT recursively specialized here", occurrences: 1, deep_owner: false, status: ImportStatus::QualifiedInherited },
    HelperImport { id: "NATIVE_CHARGE_DROP", contract: "OwnedExternalCharge drop releases on original Budget; alternatives are not repeated final drops; native Arc/Budget release internals remain inherited. Qualified implicit destruction uses typed source entry/return and retirement cells, with no runtime F operand or measured compiled-glue ABI. Local admission body and field dispatch remain accounted locally, not imported twice; this contract neither adds another deep-root drop nor closes final-root custody. Native implementation, unwind-runtime and physical CPU internals remain outside the logical inventory", occurrences: 1, deep_owner: true, status: ImportStatus::QualifiedInherited },
    HelperImport { id: "EMPTY_ONCELOCK_RETIREMENT", contract: "selected callback creates empty OnceLock; partial unwind only, not configured owner cleanup", occurrences: 1, deep_owner: true, status: ImportStatus::QualifiedInherited },
    HelperImport { id: "MUTEX_OPTION_RETIREMENT", contract: "std Option<Mutex<Ledger>> new/map/drop logical boundary; synchronization/native internals not CPU claims", occurrences: 1, deep_owner: true, status: ImportStatus::QualifiedInherited },
    HelperImport { id: "FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP", contract: "OPEN escaped-root obligation: Arc release, nonfinal release is NOT Context destruction; final cleanup imported ONCE, only on final strong release (possibly another retained root): Context::drop configured.take then configured/model/native charge destruction under qualified inherited audit; excludes newly owned SourceAdmission burn/lock and admission field dispatch; std strong-count/unwind internals not recursively censused", occurrences: 1, deep_owner: true, status: ImportStatus::Unresolved },
    HelperImport { id: "STD_LOGICAL_BOUNDARIES", contract: "Layout, Arc::new/deref, OnceLock::new, Mutex::new, Option/Result adapters, IntoIter::try_fold: source-facing logical calls and bounded callbacks only; allocator abort/native/std frames excluded", occurrences: 1, deep_owner: false, status: ImportStatus::QualifiedInherited },
    HelperImport { id: "FIRST_SPONSOR_BACKING_FIT", contract: "OPEN: no payer supplied, storage backed, capacity fit, work debit, invocation authority or seed tariff established", occurrences: 1, deep_owner: false, status: ImportStatus::Unresolved },
];
pub(in crate::original_source) const NATIVE_RESERVATION_WITNESS:
    pllm_garble::shared_allocation::ReservationCallableLayouts =
    pllm_garble::shared_allocation::OwnedBudgetResources::RESERVATION_CALLABLE_LAYOUTS;

const fn add_u64(a: u64, b: u64) -> u64 {
    match a.checked_add(b) { Some(n) => n, None => panic!("seed helper control overflow") }
}
const fn mul_u64(a: u64, b: usize) -> u64 {
    match a.checked_mul(fixed_u64(b)) { Some(n) => n, None => panic!("seed helper control overflow") }
}
const fn sum_control(a: (u64,u64,u64,usize), b: (u64,u64,u64,usize)) -> (u64,u64,u64,usize) {
    (add_u64(a.0,b.0), add_u64(a.1,b.1), add_u64(a.2,b.2), fixed_add(a.3,b.3))
}
const fn scale(a: (u64,u64,u64,usize), n: usize) -> (u64,u64,u64,usize) {
    (mul_u64(a.0,n), mul_u64(a.1,n), mul_u64(a.2,n), fixed_mul(a.3,n))
}
pub(in crate::original_source) const fn occurrence_control(o: Occurrence) -> (u64,u64,u64,usize) {
    let mut total = (0,0,0,0); let mut i = 0;
    while i < o.sites.len() {
        let s = o.sites[i];
        total = sum_control(total, scale(sum_control(s.control, retirement(s)), fixed_mul(o.repeats, s.count)));
        i = fixed_add(i, 1);
    }
    total
}
pub(in crate::original_source) const fn endpoint_control(e: OwnerEndpoint) -> (u64,u64,u64,usize) {
    match e.action {
        // Already present as source traffic/call-result handoff above. Ownership
        // metadata must NOT bill that same transfer a second time.
        E::Transfer | E::EscapedOwner => (0,0,0,0),
        // Deep frontier, distinct from primitive top-level tuple-cell Z. Its
        // imported callee body is NOT silently assigned zero cost or closed.
        E::RetireCell | E::ImportDeepDrop => control(1,if e.enumeration { 1 } else { 0 },fixed_mul(2,e.retirement[0]),e.retirement[0]),
    }
}
const fn same_text(a: &str, b: &str) -> bool {
    let a = a.as_bytes(); let b = b.as_bytes();
    if a.len() != b.len() { return false; }
    let mut i = 0;
    while i < a.len() { if a[i] != b[i] { return false; } i = fixed_add(i, 1); }
    true
}
const fn check_structure() {
    let mut i = 0;
    while i < HELPER_OCCURRENCES.len() {
        let o = HELPER_OCCURRENCES[i];
        assert!(o.repeats > 0, "missing helper occurrence");
        assert!(!o.sites.is_empty(), "missing helper source table");
        let mut j = 0;
        while j < i {
            assert!(!same_text(o.edge, HELPER_OCCURRENCES[j].edge), "duplicate helper call instance");
            j = fixed_add(j, 1);
        }
        j = 0;
        while j < o.sites.len() {
            let s = o.sites[j];
            assert!(s.count > 0 && s.paths != 0 && s.cells_used <= 4, "invalid helper source row");
            let mut k = 0;
            while k < j {
                assert!(!same_text(s.id, o.sites[k].id), "duplicate helper source identity");
                k = fixed_add(k, 1);
            }
            j = fixed_add(j, 1);
        }
        i = fixed_add(i, 1);
    }
    i = 0;
    while i < HELPER_IMPORTS.len() {
        assert!(HELPER_IMPORTS[i].occurrences == 1, "helper import must be named once");
        let mut j = 0;
        while j < i {
            assert!(!same_text(HELPER_IMPORTS[i].id, HELPER_IMPORTS[j].id), "duplicate helper import");
            j = fixed_add(j, 1);
        }
        i = fixed_add(i, 1);
    }
    i = 0;
    while i < OWNER_ENDPOINTS.len() {
        let e = OWNER_ENDPOINTS[i];
        assert!(e.paths != 0, "missing helper endpoint path");
        if let Some(import) = e.import {
            let mut j = 0; let mut found = false;
            while j < HELPER_IMPORTS.len() {
                if same_text(import, HELPER_IMPORTS[j].id) { found = true; }
                j = fixed_add(j, 1);
            }
            assert!(found, "missing helper endpoint import");
        }
        let mut j = 0;
        while j < i {
            assert!(!same_text(e.id, OWNER_ENDPOINTS[j].id), "duplicate helper endpoint");
            j = fixed_add(j, 1);
        }
        i = fixed_add(i, 1);
    }
}
#[derive(Clone, Copy, Debug)]
pub(in crate::original_source) struct SeedHelperComponent {
    pub(in crate::original_source) scope: &'static str,
    pub(in crate::original_source) root_definition: (u64,u64,u64,usize),
    pub(in crate::original_source) context_definition: (u64,u64,u64,usize),
    pub(in crate::original_source) unselected_predicate: (u64,u64,u64,usize),
    pub(in crate::original_source) endpoint_frontiers: (u64,u64,u64,usize),
    pub(in crate::original_source) occurrences: &'static [Occurrence],
    pub(in crate::original_source) endpoints: &'static [OwnerEndpoint],
    pub(in crate::original_source) imports: &'static [HelperImport],
    pub(in crate::original_source) admission_envelope_resolved: bool,
    pub(in crate::original_source) whole_seed_closed: bool,
    /// No imported body is silently priced as zero by either local subtotal.
    pub(in crate::original_source) local_totals_exclude_import_bodies: bool,
    pub(in crate::original_source) unresolved_prerequisites: usize,
    pub(in crate::original_source) unselected_predicate_callable: [Abi; 3],
    pub(in crate::original_source) native_reservation_abi: pllm_garble::shared_allocation::ReservationCallableLayouts,
    pub(in crate::original_source) floor_operands: &'static [FloorOperand; 22],
    pub(in crate::original_source) envelope_body_and_local_admission_drop: EnvelopeBodyAndLocalAdmissionDrop,
}
const fn component() -> SeedHelperComponent {
    check_structure();
    let mut root = (0,0,0,0); let mut context = (0,0,0,0); let mut i = 0;
    while i < HELPER_OCCURRENCES.len() {
        let o = HELPER_OCCURRENCES[i];
        match o.instance {
            I::Root | I::RootFloor | I::RootArc => root = sum_control(root, occurrence_control(o)),
            _ => context = sum_control(context, occurrence_control(o)),
        }
        i = fixed_add(i, 1);
    }
    let mut endpoints = (0,0,0,0); i = 0;
    while i < OWNER_ENDPOINTS.len() {
        endpoints = sum_control(endpoints, endpoint_control(OWNER_ENDPOINTS[i])); i = fixed_add(i, 1);
    }
    let mut unresolved = 0; i = 0;
    while i < HELPER_IMPORTS.len() {
        if let ImportStatus::Unresolved = HELPER_IMPORTS[i].status { unresolved = fixed_add(unresolved, 1); }
        i = fixed_add(i, 1);
    }
    assert!(unresolved > 0, "partial helper component cannot claim seed closure");
    SeedHelperComponent { scope: "PARTIAL_COMPONENT: existing helper definitions only; not admission/whole seed/paid proof",
        root_definition: root, context_definition: context,
        unselected_predicate: occurrence_control(PREDICATE_DEFINITION), endpoint_frontiers: endpoints, occurrences: HELPER_OCCURRENCES,
        endpoints: OWNER_ENDPOINTS, imports: HELPER_IMPORTS, admission_envelope_resolved: false,
        whole_seed_closed: false, local_totals_exclude_import_bodies: true, unresolved_prerequisites: unresolved,
        unselected_predicate_callable: [SUM_PREDICATE.item.item, SUM_PREDICATE.item.shared, SUM_PREDICATE.item.retirement],
        native_reservation_abi: NATIVE_RESERVATION_WITNESS, floor_operands: &FLOOR_OPERANDS,
        envelope_body_and_local_admission_drop: SEED_ADMISSION_COMPONENT }
}
pub(in crate::original_source) const SEED_HELPER_COMPONENT: SeedHelperComponent = component();

// Dormant envelope source alternatives, not a path-feasible sum. Early request
// short circuits skip all later operands. Overflow invokes Option adapter but
// never predicate. Floor and context errors have their real Error/Try cells.
const EB: u16 = 1; // invalid batch
const EI: u16 = 2; // zero input
const ER: u16 = 4; // output outside inclusive range
const EO: u16 = 8; // checked-add None
const EH: u16 = 16; // Some(sum > 40)
const EF: u16 = 32; // root-floor Error
const EC: u16 = 64; // root Capacity
const EN: u16 = 128; // context-helper Error
const EU: u16 = 256; // pre-context imported floor unwind frontier
const ES: u16 = 512; // returned admission
const EA: u16 = 1024; // allocator abort inside imported helper: NO cleanup
const ETU: u16 = 2048; // after context transfer: helper owns controller
const EALL: u16 = 4095;
const EINPUT: u16 = EALL & !EB;
const ERANGE: u16 = EINPUT & !EI;
const ESUM: u16 = ERANGE & !ER;
const ESOME: u16 = ESUM & !EO;
const EROOT: u16 = EF | EC | EN | EU | ES | EA | ETU;
const ECTX: u16 = EN | ETU | ES | EA;
const EREFUSE: u16 = EB | EI | ER | EO | EH;
// Root-floor and helper entry C rows already own actual/formal/result/return
// cells in HELPER_OCCURRENCES. Here only caller forwarding is charged, not a
// second C. Tuple identity does not alias the two distinct floor traversals.
const ADMISSION_SOURCE: &[HelperSite] = &[
    call("envelope.entry", ADMISSION_ABI.envelope.boundary, EALL, 1, true),
    b::<u64>("batch.member", EALL, 1, false), b::<u64>("batch.one", EALL, 1, false),
    t::<u64>("batch.compare", 2, 1, EALL, 1), b::<bool>("batch.invalid", EALL, 1, false),
    h::<bool>("batch.or", EALL, 1, false),
    b::<u64>("input.member", EINPUT, 1, false), b::<u64>("input.zero", EINPUT, 1, false),
    t::<u64>("input.compare", 2, 1, EINPUT, 1), b::<bool>("input.invalid", EINPUT, 1, false),
    h::<bool>("input.or", EINPUT, 1, false),
    b::<u64>("range.start", ERANGE, 1, false), b::<u64>("range.end", ERANGE, 1, false),
    b::<RangeInclusive<u64>>("range.aggregate", ERANGE, 1, false),
    b::<&RangeInclusive<u64>>("range.loan", ERANGE, 1, false),
    b::<&u64>("output.loan", ERANGE, 1, false),
    call("range.contains", ADMISSION_ABI.contains.boundary, ERANGE, 1, false),
    t::<bool>("range.not", 1, 1, ERANGE, 1), b::<bool>("range.invalid", ERANGE, 1, false),
    h::<bool>("range.or", ERANGE, 1, false),
    b::<u64>("sum.input.member", ESUM, 1, false), b::<u64>("sum.output.member", ESUM, 1, false),
    call("sum.checked_add", ADMISSION_ABI.checked_add.boundary, ESUM, 1, true),
    binding("predicate.item", SUM_PREDICATE.item.item, SUM_PREDICATE.item.retirement, ESUM, 1, false),
    call("sum.is_none_or", SUM_PREDICATE.adapter, ESUM, 1, false),
    h::<Option<u64>>("sum.match", ESUM, 1, true),
    b::<bool>("sum.None.true", EO, 1, false), b::<u64>("sum.Some.field", ESOME, 1, false),
    call("predicate.call", SUM_PREDICATE.call, ESOME, 1, false),
    h::<bool>("request.if", EALL, 1, false),
    b::<Error>("request.Capacity", EREFUSE, 1, true),
    t::<Error>("request.Err.field", 1, 0, EREFUSE, 1),
    b::<Res<SourceAdmission>>("request.Err", EREFUSE, 1, true),
    t::<Res<SourceAdmission>>("request.return", 2, 0, EREFUSE, 1),
    b::<&Q>("controller.loan", EROOT, 1, false),
    call("controller.payload_bytes", TRY_BUILD_CONTROL.payload_bytes, EROOT, 1, false),
    t::<Res<usize>>("root.floor.forward", 2, 0, EROOT, 1),
    q::<usize, Error>("root.floor.?", EROOT, 1),
    t::<usize>("root.compare", 2, 1, EC | EN | ETU | ES | EA, 1),
    b::<bool>("root.less", EC | EN | ETU | ES | EA, 1, false),
    h::<bool>("root.if", EC | EN | ETU | ES | EA, 1, false),
    b::<Error>("root.Capacity", EC, 1, true), t::<Error>("root.Err.field", 1, 0, EC, 1),
    b::<Res<SourceAdmission>>("root.Err", EC, 1, true),
    t::<Res<SourceAdmission>>("root.return", 2, 0, EC, 1),
    b::<u64>("ledger.used", ECTX, 1, false), b::<u64>("ledger.limit", ECTX, 1, false),
    b::<bool>("ledger.burned.false", ECTX, 1, false), b::<Ledger>("ledger.aggregate", ECTX, 1, false),
    t::<Ledger>("ledger.Some.field", 1, 0, ECTX, 1), b::<Option<Ledger>>("ledger.Some", ECTX, 1, true),
    t::<(Q, Option<Ledger>)>("context.arguments.forward", 1, 0, ECTX, 1),
    t::<Res<Root>>("context.result.forward", 2, 0, EN | ES, 1),
    q::<Root, Error>("context.?", EN | ES, 1),
    // ? residual conversion is into the envelope result, not a second helper.
    c::<(Result<Infallible, Error>,), Res<SourceAdmission>>("root.residual.convert", EF, 1, true),
    c::<(Result<Infallible, Error>,), Res<SourceAdmission>>("context.residual.convert", EN, 1, true),
    t::<Res<SourceAdmission>>("residual.return", 2, 0, EF | EN, 1),
    t::<Root>("Self.root.field", 1, 0, ES, 1),
    t::<DecoderWorkload>("Self.workload.field", 1, 0, ES, 1),
    b::<bool>("Self.reserved.false", ES, 1, false),
    b::<SourceAdmission>("Self.aggregate", ES, 1, false),
    t::<SourceAdmission>("Ok.field", 1, 0, ES, 1),
    b::<Res<SourceAdmission>>("Ok.aggregate", ES, 1, true),
    t::<Res<SourceAdmission>>("envelope.return", 2, 0, ES, 1),
];
const SELECTED_PREDICATE_SOURCE: &[HelperSite] = &[
    call("predicate.formal", SUM_PREDICATE.callback, ESOME, 1, false),
    b::<u64>("predicate.forty", ESOME, 1, false), t::<u64>("predicate.compare", 2, 1, ESOME, 1),
    b::<bool>("predicate.greater", ESOME, 1, false), t::<bool>("predicate.return", 2, 0, ESOME, 1),
];
// Destructor path namespace: configured / no ledger / unpoisoned / poisoned /
// imported lock unwind. There is no Try-to-Error on poison. Infallible field
// writes do not invent panic branches; standard lock/unlock/unwind internals
// remain excluded, with no bounded-contention or allocation-abort Drop claim.
const DC: u16 = 1; const DN: u16 = 2; const DK: u16 = 4; const DP: u16 = 8; const DU: u16 = 16;
const DALL: u16 = 31; const DUNCONFIGURED: u16 = 30; const DLOCK: u16 = 28; const DGUARD: u16 = 12;
const ADMISSION_DROP_SOURCE: &[HelperSite] = &[
    call("drop.entry", ADMISSION_DROP_ABI.destructor_entry, DALL, 1, false),
    b::<&Root>("configured.root.loan", DALL, 1, false),
    call("configured.root.deref", ADMISSION_DROP_ABI.root_deref.boundary, DALL, 1, false),
    call("configured.payload", ADMISSION_DROP_ABI.payload.boundary, DALL, 1, false),
    b::<&OnceLock<OwnedCharged<Configured>>>("configured.cell.loan", DALL, 1, false),
    call("configured.get", ADMISSION_DROP_ABI.configured_get.boundary, DALL, 1, true),
    b::<&Option<&OwnedCharged<Configured>>>("configured.option.loan", DALL, 1, false),
    call("configured.is_none", ADMISSION_DROP_ABI.configured_none.boundary, DALL, 1, false),
    h::<bool>("configured.if", DALL, 1, false),
    b::<&Root>("ledger.root.loan", DUNCONFIGURED, 1, false),
    call("ledger.root.deref", ADMISSION_DROP_ABI.root_deref.boundary, DUNCONFIGURED, 1, false),
    call("ledger.payload", ADMISSION_DROP_ABI.payload.boundary, DUNCONFIGURED, 1, false),
    b::<&Option<Mutex<Ledger>>>("ledger.cell.loan", DUNCONFIGURED, 1, false),
    call("ledger.as_ref", ADMISSION_DROP_ABI.ledger_ref.boundary, DUNCONFIGURED, 1, true),
    h::<Option<&Mutex<Ledger>>>("ledger.if.Some", DUNCONFIGURED, 1, true),
    b::<&Mutex<Ledger>>("ledger.Some.loan", DLOCK, 1, false),
    call("ledger.lock", ADMISSION_DROP_ABI.lock.boundary, DLOCK, 1, true),
    h::<LockResult<Guard>>("lock.match", DGUARD, 1, true),
    b::<Guard>("lock.Ok.guard", DK, 1, false), b::<Poison>("lock.Err.poison", DP, 1, false),
    call("poison.into_inner", ADMISSION_DROP_ABI.poison.boundary, DP, 1, false),
    b::<Guard>("ledger.guard.binding", DGUARD, 1, false),
    b::<&mut Guard>("ledger.guard.loan", DGUARD, 1, false),
    call("ledger.guard.deref_mut", ADMISSION_DROP_ABI.guard_mut.boundary, DGUARD, 1, false),
    b::<bool>("burn.true", DGUARD, 1, false), t::<bool>("burn.write", 1, 1, DGUARD, 1),
    call("guard.drop.unlock", ADMISSION_DROP_ABI.guard_drop_entry, DGUARD, 1, false),
    b::<()>("drop.unit", DC | DN | DK | DP, 1, false),
    t::<()>("drop.return", 2, 0, DC | DN | DK | DP, 1),
    // Actual compiler field dispatch, not a second Arc final destruction body.
    c::<(&mut Root,), ()>("field.root.dispatch", DC | DN | DK | DP | DU, 1, false),
    c::<(&mut DecoderWorkload,), ()>("field.workload.dispatch", DALL, 1, false),
    c::<(&mut bool,), ()>("field.reserved.dispatch", DALL, 1, false),
];

pub(in crate::original_source) const ADMISSION_OCCURRENCES: &[Occurrence] = &[
    occurrence(I::AdmissionEnvelope, "admission.envelope", "SourceAdmission::seed_admission_envelope_stage_t", 1, ADMISSION_SOURCE),
    occurrence(I::SelectedPredicate, "admission.sum.Some", "stage_t_seed_sum_exceeds", 1, SELECTED_PREDICATE_SOURCE),
    occurrence(I::AdmissionDrop, "admission.local.drop", "<SourceAdmission as Drop>::drop", 1, ADMISSION_DROP_SOURCE),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) struct AdmissionBranch {
    pub(in crate::original_source) id: &'static str,
    pub(in crate::original_source) paths: u16,
    pub(in crate::original_source) last: &'static str,
    pub(in crate::original_source) predicate: bool,
    pub(in crate::original_source) controller_owner: &'static str,
}
pub(in crate::original_source) const ADMISSION_BRANCHES: &[AdmissionBranch] = &[
    AdmissionBranch { id: "invalid.batch", paths: EB, last: "batch.or", predicate: false, controller_owner: "envelope.controller.early" },
    AdmissionBranch { id: "zero.input", paths: EI, last: "input.or", predicate: false, controller_owner: "envelope.controller.early" },
    AdmissionBranch { id: "outside.range", paths: ER, last: "range.or", predicate: false, controller_owner: "envelope.controller.early" },
    AdmissionBranch { id: "sum.overflow.None", paths: EO, last: "sum.None.true", predicate: false, controller_owner: "envelope.controller.early" },
    AdmissionBranch { id: "sum.above.Some", paths: EH, last: "predicate.return", predicate: true, controller_owner: "envelope.controller.early" },
    AdmissionBranch { id: "accepted.sum", paths: EROOT, last: "request.if", predicate: true, controller_owner: "envelope.controller.transfer" },
    AdmissionBranch { id: "root.floor.Error", paths: EF, last: "root.residual.convert", predicate: true, controller_owner: "envelope.controller.early" },
    AdmissionBranch { id: "root.Capacity", paths: EC, last: "root.return", predicate: true, controller_owner: "envelope.controller.early" },
    AdmissionBranch { id: "context.floor.Error", paths: EN, last: "context.residual.convert", predicate: true, controller_owner: "helper.controller.early" },
    AdmissionBranch { id: "context.native.Error", paths: EN, last: "context.residual.convert", predicate: true, controller_owner: "native.self.after.builder" },
    AdmissionBranch { id: "envelope.pretransfer.unwind", paths: EU, last: "root.floor.forward", predicate: true, controller_owner: "envelope.controller.early" },
    AdmissionBranch { id: "helper.floor.unwind", paths: ETU, last: "context.arguments.forward", predicate: true, controller_owner: "helper.controller.early" },
    AdmissionBranch { id: "helper.native.unwind", paths: ETU, last: "context.arguments.forward", predicate: true, controller_owner: "native.self.after.builder" },
    AdmissionBranch { id: "helper.callback.unwind", paths: ETU, last: "context.arguments.forward", predicate: true, controller_owner: "callback.self.unwind" },
    AdmissionBranch { id: "success", paths: ES, last: "envelope.return", predicate: true, controller_owner: "envelope.admission.escape" },
    AdmissionBranch { id: "configured.skip.burn", paths: DC, last: "drop.return", predicate: false, controller_owner: "admission.field.root.dispatch" },
    AdmissionBranch { id: "unconfigured.ledger.None", paths: DN, last: "ledger.if.Some", predicate: false, controller_owner: "admission.field.root.dispatch" },
    AdmissionBranch { id: "unconfigured.lock.Ok", paths: DK, last: "guard.drop.unlock", predicate: false, controller_owner: "admission.field.root.dispatch" },
    AdmissionBranch { id: "unconfigured.lock.poison", paths: DP, last: "guard.drop.unlock", predicate: false, controller_owner: "admission.field.root.dispatch" },
];

pub(in crate::original_source) const ADMISSION_ENDPOINTS: &[OwnerEndpoint] = &[
    endpoint("envelope.scalars.early", "workload.used.limit", EREFUSE | EF | EC | EU, 0, E::RetireCell,
        abi::<(DecoderWorkload, u64, u64)>(), abi::<&mut (DecoderWorkload, u64, u64)>(), false, None),
    // Pre-context unwind distinct from post-transfer helper unwind ETU.
    endpoint("envelope.controller.early", "envelope.controller.before.context", EREFUSE | EF | EC | EU, 1, E::ImportDeepDrop,
        abi::<Q>(), abi::<&mut Q>(), false, Some("NATIVE_CHARGE_DROP")),
    endpoint("envelope.controller.transfer", "controller.to.helper", ECTX, 0, E::Transfer,
        abi::<Q>(), abi::<&mut Q>(), false, None),
    endpoint("envelope.ledger.transfer", "Copy.ledger.to.helper", ECTX, 1, E::Transfer,
        abi::<Option<Ledger>>(), abi::<&mut Option<Ledger>>(), true, None),
    endpoint("envelope.scalars.after.context", "workload.used.limit", EN | ETU | ES, 2, E::RetireCell,
        abi::<(DecoderWorkload, u64, u64)>(), abi::<&mut (DecoderWorkload, u64, u64)>(), false, None),
    endpoint("envelope.root.to.admission", "helper.root.to.admission.root", ES, 0, E::Transfer,
        abi::<Root>(), abi::<&mut Root>(), false, None),
    endpoint("envelope.admission.escape", "SourceAdmission", ES, 0, E::EscapedOwner,
        abi::<SourceAdmission>(), abi::<&mut SourceAdmission>(), false, None),
    endpoint("admission.guard.unlock", "MutexGuard.Ledger", DGUARD, 0, E::Transfer,
        abi::<Guard>(), abi::<&mut Guard>(), false, Some("STD_ADMISSION_LOCK_UNLOCK")),
    endpoint("admission.field.root.dispatch", "admission.root.Arc.release", DALL, 0, E::Transfer,
        abi::<Root>(), abi::<&mut Root>(), false, Some("FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP")),
    endpoint("admission.field.workload.dispatch", "admission.workload", DALL, 1, E::Transfer,
        abi::<DecoderWorkload>(), abi::<&mut DecoderWorkload>(), false, None),
    endpoint("admission.field.reserved.dispatch", "admission.reserved", DALL, 2, E::Transfer,
        abi::<bool>(), abi::<&mut bool>(), false, None),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::original_source) struct AdmissionAlias {
    pub(in crate::original_source) caller: &'static str,
    pub(in crate::original_source) owner: &'static str,
    pub(in crate::original_source) convention: &'static str,
}
pub(in crate::original_source) const ADMISSION_ALIASES: &[AdmissionAlias] = &[
    AdmissionAlias { caller: "root.floor.forward", owner: "root.entry/entry", convention: "callee C owns tuple cells; caller traffic only; root floor instance" },
    AdmissionAlias { caller: "context.arguments.forward", owner: "context.entry/entry", convention: "callee C owns actual/formal; consumes controller and Copy ledger" },
    AdmissionAlias { caller: "context.result.forward", owner: "context.entry/return", convention: "callee C owns result/return; caller forwarding and Try remain local" },
    AdmissionAlias { caller: "envelope.root.to.admission", owner: "root.escape", convention: "same returned root transfer; metadata not second backing drop" },
    AdmissionAlias { caller: "admission.sum.Some", owner: "unselected.admission.predicate", convention: "standalone witness excluded; selected body billed once here" },
    AdmissionAlias { caller: "admission.field.root.dispatch", owner: "FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP", convention: "local dispatch only; nonfinal Arc release is not final Context destruction" },
];
pub(in crate::original_source) const ADMISSION_IMPORTS: &[HelperImport] = &[
    HelperImport { id: "ACCEPTED_SEED_HELPERS", contract: "HELPER_OCCURRENCES imported once: distinct root/context 22-slot floors; no standalone unselected predicate bill", occurrences: 1, deep_owner: false, status: ImportStatus::QualifiedInherited },
    HelperImport { id: "CandidateConstructorAndCaller", contract: "OPEN prior caller/payment/final custody; actual new_stage_t clamp/seed Work guard and three-argument item, dormant prepare_stage_t take/map/install/error/unwind now have connected local source rows in STAGE_T_ISSUER_SOURCE/producer_census; envelope remains extra priced boundary, not inline identity. No actual externally sponsored invocation supplied", occurrences: 1, deep_owner: false, status: ImportStatus::Unresolved },
    HelperImport { id: "STD_ADMISSION_LOCK_UNLOCK", contract: "OnceLock::get, Option::as_ref, Mutex::lock, PoisonError::into_inner, guard deref/drop/unlock qualified logical source-facing boundaries. Implicit drop.entry and guard.drop.unlock retain typed mutable receiver/formal/result/retirement cells; no runtime F operand exists and no compiled-glue ABI is measured. Local entry, burn/poison body, guard retirement/unlock and admission field dispatch remain accounted once; native guard-unlock implementation is inherited at this boundary, not free work or a second backing destruction. Std synchronization contention/retries, unwind runtime and physical CPU internals excluded; no bounded lock execution claim or final-root custody closure", occurrences: 1, deep_owner: false, status: ImportStatus::QualifiedInherited },
    HelperImport { id: "NATIVE_PUBLIC_PAYLOAD_ACCESSORS", contract: "OwnedExternalCharge::payload_bytes and OwnedCharged::<Context>::payload source-facing loan/result boundaries; native method bodies excluded from this local component, not aliased to either existing helper accessor occurrence; no recursive inherited native census", occurrences: 1, deep_owner: false, status: ImportStatus::QualifiedInherited },
];
#[derive(Clone, Copy, Debug)]
pub(in crate::original_source) struct EnvelopeBodyAndLocalAdmissionDrop {
    pub(in crate::original_source) occurrences: &'static [Occurrence],
    pub(in crate::original_source) branches: &'static [AdmissionBranch],
    pub(in crate::original_source) endpoints: &'static [OwnerEndpoint],
    pub(in crate::original_source) aliases: &'static [AdmissionAlias],
    pub(in crate::original_source) imports: &'static [HelperImport],
    pub(in crate::original_source) local_source: (u64,u64,u64,usize),
    pub(in crate::original_source) endpoint_frontiers: (u64,u64,u64,usize),
    /// Body/typed-boundary inventory only; excludes callable ABI/import closure.
    /// Implicit destruction has no runtime F operand; existing qualified logical
    /// contracts cover native boundaries without measuring compiled-glue ABI.
    pub(in crate::original_source) envelope_body_source_resolved: bool,
    pub(in crate::original_source) admission_envelope_resolved: bool,
    pub(in crate::original_source) whole_seed_closed: bool,
    pub(in crate::original_source) local_totals_exclude_import_bodies: bool,
}
const fn admission_component() -> EnvelopeBodyAndLocalAdmissionDrop {
    let mut total = (0,0,0,0); let mut i = 0;
    while i < ADMISSION_OCCURRENCES.len() {
        assert!(matches!(ADMISSION_OCCURRENCES[i].role, HelperRole::InitialSponsorRequired));
        let sites = ADMISSION_OCCURRENCES[i].sites; let mut j = 0;
        while j < sites.len() {
            assert!(sites[j].paths != 0 && sites[j].count > 0 && sites[j].cells_used <= 4);
            let mut k = 0;
            while k < j { assert!(!same_text(sites[j].id, sites[k].id)); k = fixed_add(k, 1); }
            j = fixed_add(j, 1);
        }
        total = sum_control(total, occurrence_control(ADMISSION_OCCURRENCES[i])); i = fixed_add(i, 1);
    }
    let mut endpoints = (0,0,0,0); i = 0;
    while i < ADMISSION_ENDPOINTS.len() {
        endpoints = sum_control(endpoints, endpoint_control(ADMISSION_ENDPOINTS[i])); i = fixed_add(i, 1);
    }
    EnvelopeBodyAndLocalAdmissionDrop { occurrences: ADMISSION_OCCURRENCES, branches: ADMISSION_BRANCHES,
        endpoints: ADMISSION_ENDPOINTS, aliases: ADMISSION_ALIASES, imports: ADMISSION_IMPORTS,
        local_source: total, endpoint_frontiers: endpoints, envelope_body_source_resolved: true,
        admission_envelope_resolved: false, whole_seed_closed: false, local_totals_exclude_import_bodies: true }
}
pub(in crate::original_source) const SEED_ADMISSION_COMPONENT: EnvelopeBodyAndLocalAdmissionDrop = admission_component();

// Added source definitions are separate from the accepted 101-site envelope and
// 28 helper occurrences. Their numeric operands never read candidate values.
use super::super::{PrivatePreparedConfiguration as Prepared, PrimitiveAttempt as Attempt,
    EarlyRequestCover as Cover, FundedRequestSource as Source, PrepaidSuccessor as Token,
    RequestContinuationGrant as Grant, Limits, source_work,
    t09_poison, stage_t_debit_unit};
type Request = source_work::RequestSourceLimits;
type Quote = super::super::EarlyRequestQuote<'static>;
type ConsumeArgs = (&'static SourceAdmission, Prepared, Q, Limits, Request,
    &'static mut Cover, &'static mut Option<Source>, &'static mut Option<Token>);

pub(super) const CONSTRUCTOR_ABI: MethodLayouts =
    method3::<Q, DecoderWorkload, u64, Res<SourceAdmission>, _>(&SourceAdmission::new_stage_t);
// Typed entry cells only. The actual selected generic item is borrowed at its
// cap-owning producer_census scope; no substitute cap or extra callable fee.
pub(super) const CONSUME_ABI: BoundaryLayouts = boundary::<ConsumeArgs,Res<()>>();
pub(super) const DEBIT_ABI: MethodLayouts =
    method2::<&'static Attempt, u64, Res<u64>, _>(&Attempt::debit_stage_t);
pub(super) const POLICY_ABI: MethodLayouts =
    method2::<&'static Prepared, u64, Res<()>, _>(&Prepared::prepay_policy_stage_t);
pub(super) const SPLIT_ABI: MethodLayouts = method3::<&'static mut Q,usize,
    &'static mut Option<Q>,Result<(),NativeError>,_>(&Q::split_owned_into);
pub(super) const DEBIT_POISON: UnaryLayouts =
    unary::<LockResult<Guard>, Poison, Error, Res<Guard>, _>(&t09_poison::<Poison>);
pub(super) const DEBIT_UNIT: UnaryLayouts =
    unary::<Res<u64>, u64, (), Res<()>, _>(&stage_t_debit_unit);

const CONSTRUCTOR_SOURCE: &[HelperSite] = &[
    call("entry", CONSTRUCTOR_ABI.boundary, LIVE, 1, true),
    b::<u64>("source.cap", LIVE, 1, false),
    c::<(u64,u64),u64>("min", LIVE, 1, false),
    b::<u64>("limit", LIVE, 1, false), b::<u64>("candidate.operand", LIVE, 1, false),
    t::<u64>("compare.reads", 2, 1, LIVE, 1), b::<bool>("compare", LIVE, 1, false),
    h::<bool>("insufficient", LIVE, 1, false), b::<Error>("Work", LIVE, 1, true),
    c::<(Error,),Res<SourceAdmission>>("Err", LIVE, 1, true),
    t::<Res<SourceAdmission>>("refusal.return", 2, 0, LIVE, 1),
    // Envelope entry already owns its C, not a second copy of that boundary.
    t::<(Q,DecoderWorkload,u64,u64)>("envelope.forward", 1, 0, LIVE, 1),
    t::<Res<SourceAdmission>>("envelope.return", 2, 0, LIVE, 1),
];
const CONSUME_INITIAL: &[HelperSite] = &[
    call("entry", CONSUME_ABI, LIVE, 1, true),
    c::<(&Option<Source>,),bool>("destination.occupied", LIVE, 1, false),
    c::<(&Option<Token>,),bool>("successor.occupied", LIVE, 1, false),
    h::<bool>("occupied.or", LIVE, 2, false),
    b::<Error>("Counter", LIVE, 2, true), c::<(Error,),Res<()>>("Err", LIVE, 2, true),
    t::<Res<()>>("refusal.return", 2, 0, LIVE, 2),
    c::<(&SourceAdmission,&Prepared),Res<()>>("check.prepared", LIVE, 1, true),
    c::<(&Root,&Root),bool>("check.prepared.ptr_eq",LIVE,1,false),
    h::<bool>("check.prepared.foreign",LIVE,1,false),
    b::<Error>("check.prepared.Counter",LIVE,1,true),
    c::<(Error,),Res<()>>("check.prepared.Err",LIVE,1,true),
    t::<Res<()>>("check.prepared.refusal.return",2,0,LIVE,1),
    c::<((),),Res<()>>("check.prepared.Ok",LIVE,1,true),
    t::<Res<()>>("check.prepared.success.return",2,0,LIVE,1),
    q::<(),Error>("check.prepared.?", LIVE, 1),
    c::<(&OC,),&Budget>("root.budget", LIVE, 1, false),
    c::<(&Q,&Budget),bool>("working.is_for", LIVE, 1, false),
    h::<bool>("foreign.working", LIVE, 1, false),
    t::<(&Prepared,u64)>("policy.forward", 1, 0, LIVE, 1),
    q::<(),Error>("policy.?", LIVE, 1),
];
const DEBIT_SOURCE: &[HelperSite] = &[
    call("policy.entry", POLICY_ABI.boundary, LIVE, 1, true),
    call("debit.entry", DEBIT_ABI.boundary, LIVE, 1, true),
    c::<(&Root,),&OC>("root.deref", LIVE, 1, false),
    c::<(&OC,),&Context>("root.payload", LIVE, 1, false),
    c::<(&Option<Mutex<Ledger>>,),Option<&Mutex<Ledger>>>("ledger.as_ref", LIVE, 1, true),
    b::<Error>("ledger.Burned.operand",LIVE,1,true),
    c::<(Option<&Mutex<Ledger>>,Error),Res<&Mutex<Ledger>>>("ledger.ok_or", LIVE, 1, true),
    q::<&Mutex<Ledger>,Error>("ledger.?", LIVE, 1),
    c::<(&Mutex<Ledger>,),LockResult<Guard>>("lock", LIVE, 1, true),
    call("poison.adapter", DEBIT_POISON.adapter, LIVE, 1, true),
    call("poison.item.call", DEBIT_POISON.call, LIVE, 1, true),
    c::<(Poison,),Error>("poison.body", LIVE, 1, true),
    b::<Error>("poison.Burned",LIVE,1,true),t::<Error>("poison.return",2,0,LIVE,1),
    q::<Guard,Error>("lock.?", LIVE, 1), b::<Guard>("guard", LIVE, 1, false),
    c::<(&Guard,),&Ledger>("guard.deref.burned", LIVE, 1, false),
    h::<bool>("burned", LIVE, 1, false),
    b::<Error>("Burned", LIVE, 1, true), c::<(Error,),Res<u64>>("burned.Err", LIVE, 1, true),
    t::<Res<u64>>("burned.return", 2, 0, LIVE, 1),
    c::<(&mut Guard,),&mut Ledger>("burn.deref_mut", LIVE, 1, false),
    t::<bool>("burn.true", 1, 1, LIVE, 1),
    c::<(&Guard,),&Ledger>("guard.deref.used", LIVE, 1, false),
    c::<(u64,u64),Option<u64>>("checked_add", LIVE, 1, true),
    h::<Option<u64>>("sum.match", LIVE, 1, true), b::<u64>("next", LIVE, 1, false),
    c::<(&Guard,),&Ledger>("guard.deref.limit", LIVE, 1, false),
    t::<u64>("limit.compare", 2, 1, LIVE, 1), h::<bool>("over.limit", LIVE, 1, false),
    b::<Error>("Work", LIVE, 2, true), c::<(Error,),Res<u64>>("Work.Err", LIVE, 2, true),
    t::<Res<u64>>("Work.return", 2, 0, LIVE, 2),
    b::<u64>("used", LIVE, 1, false),
    c::<(&mut Guard,),&mut Ledger>("store.deref_mut", LIVE, 2, false),
    t::<u64>("used.store", 1, 1, LIVE, 1), t::<bool>("burn.false", 1, 1, LIVE, 1),
    c::<(u64,),Res<u64>>("Ok.used", LIVE, 1, true), t::<Res<u64>>("debit.return", 2, 0, LIVE, 1),
    call("unit.adapter", DEBIT_UNIT.adapter, LIVE, 1, true),
    call("unit.item.call", DEBIT_UNIT.call, LIVE, 1, false),
    c::<(u64,),()>("unit.body", LIVE, 1, false),
    t::<Res<()>>("policy.return", 2, 0, LIVE, 1),
    c::<(&mut Guard,),()>("guard.logical.unlock", LIVE, 1, false),
];
const SPLIT_SOURCE: &[HelperSite] = &[
    b::<Option<Q>>("token.None", LIVE, 1, true),
    call("split.entry",SPLIT_ABI.boundary,LIVE,1,true),
    c::<(&Option<Q>,),bool>("split.occupied", LIVE, 1, false),
    h::<bool>("split.occupied.branch", LIVE, 1, false),
    c::<(),usize>("split.size_of.Q", LIVE, 1, false),
    c::<(usize,usize),Option<usize>>("split.checked_add", LIVE, 1, true),
    c::<(Option<usize>,NativeError),Result<usize,NativeError>>("split.ok_or", LIVE, 1, true),
    q::<usize,NativeError>("split.bytes.?", LIVE, 1), b::<usize>("split.bytes", LIVE, 1, false),
    c::<(&Q,),usize>("split.payload", LIVE, 1, false),
    t::<usize>("split.compare", 2, 1, LIVE, 1), h::<bool>("split.capacity", LIVE, 1, false),
    b::<NativeError>("split.Resource", LIVE, 3, true),
    c::<(NativeError,),Result<(),NativeError>>("split.Err", LIVE, 2, true),
    t::<Result<(),NativeError>>("split.refusal.return", 2, 0, LIVE, 2),
    c::<(&Arc<Budget>,),Arc<Budget>>("split.arc.clone", LIVE, 1, false),
    b::<Arc<Budget>>("split.budget.field",LIVE,1,false),b::<usize>("split.bytes.field",LIVE,1,false),
    t::<(Arc<Budget>,usize)>("split.child.fields",1,1,LIVE,1),
    b::<Q>("split.child", LIVE, 1, false), t::<usize>("split.subtract", 3, 1, LIVE, 1),
    b::<Option<Q>>("split.Some", LIVE, 1, true), t::<Option<Q>>("split.install", 1, 1, LIVE, 1),
    c::<((),),Result<(),NativeError>>("split.Ok", LIVE, 1, true),
    t::<Result<(),NativeError>>("split.return", 2, 0, LIVE, 1),
    call("split.native.map", unary::<Result<(),NativeError>,NativeError,Error,Res<()>,_>(&Error::Native).adapter, LIVE, 1, true),
    call("split.native.call", unary::<Result<(),NativeError>,NativeError,Error,Res<()>,_>(&Error::Native).call, LIVE, 1, true),
    c::<(NativeError,),Error>("split.native.body", LIVE, 1, true), q::<(),Error>("split.?", LIVE, 1),
];
const MODEL_CALLER_SOURCE: &[HelperSite] = &[
    c::<(&Q,),usize>("residual.charged_bytes", LIVE, 1, false), b::<usize>("bootstrap", LIVE, 1, false),
    c::<(&SourceAdmission,Prepared,Q,Limits,Request,&mut Cover),Res<Quote>>("quote.bounded", LIVE, 1, true),
    q::<Quote,Error>("quote.?", LIVE, 1), b::<Quote>("quote", LIVE, 1, false),
    c::<(&mut Quote,),Res<super::super::EarlyRequestResources>>("resources.bounded", LIVE, 1, true),
    q::<super::super::EarlyRequestResources,Error>("resources.?", LIVE, 1),
    b::<super::super::EarlyRequestResources>("resources", LIVE, 1, false),
    c::<(&OC,),&Budget>("budget", LIVE, 1, false), b::<&Budget>("budget.loan", LIVE, 1, false),
    c::<(&Budget,),usize>("used_bytes", LIVE, 1, false), b::<usize>("used", LIVE, 1, false),
    b::<usize>("replacement", LIVE, 1, false),
    c::<(usize,usize),Option<usize>>("checked_sub", LIVE, 1, true),
    b::<Error>("sub.Overflow.operand", LIVE, 1, true), // shared consume checked_sub.ok_or
    c::<(Option<usize>,Error),Res<usize>>("sub.ok_or", LIVE, 1, true), q::<usize,Error>("sub.?", LIVE, 1),
    b::<usize>("without.bootstrap", LIVE, 1, false),
    c::<(usize,usize),Option<usize>>("checked_add", LIVE, 1, true),
    b::<Error>("add.Overflow.operand", LIVE, 1, true), // shared consume checked_add.ok_or
    c::<(Option<usize>,Error),Res<usize>>("add.ok_or", LIVE, 1, true), q::<usize,Error>("add.?", LIVE, 1),
    b::<usize>("phase", LIVE, 1, false), h::<usize>("program.cap", LIVE, 1, false),
    b::<Error>("Capacity", LIVE, 1, true), c::<(Error,),Res<()>>("capacity.Err", LIVE, 1, true),
    t::<Res<()>>("capacity.return", 2, 0, LIVE, 1),
    c::<(&Budget,usize),Result<(),NativeError>>("admit_peak", LIVE, 1, true),
    call("peak.native.map", unary::<Result<(),NativeError>,NativeError,Error,Res<()>,_>(&Error::Native).adapter, LIVE, 1, true),
    call("peak.native.call", unary::<Result<(),NativeError>,NativeError,Error,Res<()>,_>(&Error::Native).call, LIVE, 1, true),
    c::<(NativeError,),Error>("peak.native.body", LIVE, 1, true), q::<(),Error>("peak.?", LIVE, 1),
    c::<(Quote,),Res<Source>>("construct.bounded", LIVE, 1, true), q::<Source,Error>("construct.?", LIVE, 1),
    b::<Source>("source", LIVE, 1, false), b::<Option<Source>>("source.Some", LIVE, 1, true),
    t::<Option<Source>>("destination.install", 1, 1, LIVE, 1),
];
const COPY_PEAK_SOURCE: &[HelperSite] = &[
    b::<usize>("COPY_WINDOW.operand", LIVE, 1, false),
    c::<(usize,usize),Option<usize>>("checked_add", LIVE, 1, true),
    b::<Error>("copy.Overflow.operand", LIVE, 1, true), // issuer copy extension's eager ok_or
    c::<(Option<usize>,Error),Res<usize>>("ok_or", LIVE, 1, true),
    q::<usize,Error>("?", LIVE, 1), b::<usize>("phase", LIVE, 1, false),
];
const MINT_SOURCE: &[HelperSite] = &[
    c::<(&mut Option<Q>,),Option<Q>>("token.take", LIVE, 1, true), h::<Option<Q>>("token.match", LIVE, 1, true),
    b::<Q>("token.pattern", LIVE, 1, false), // Some(charge) binding
    b::<Q>("token.charge", LIVE, 1, false), // outer let token_charge
    c::<(&Option<Source>,),Option<&Source>>("source.as_ref", LIVE, 1, true), h::<Option<&Source>>("source.match", LIVE, 1, true),
    b::<&Source>("source.pattern", LIVE, 1, false), // Some(source) binding
    b::<&Source>("source.loan", LIVE, 1, false), // outer source loan
    c::<(&Option<Grant>,),Option<&Grant>>("grant.as_ref", LIVE, 1, true), h::<Option<&Grant>>("grant.match", LIVE, 1, true),
    b::<&Grant>("grant.pattern", LIVE, 1, false), // Some(grant) binding
    b::<&Grant>("grant.loan", LIVE, 1, false), // outer grant loan
    c::<(&Root,&Root),bool>("root.ptr_eq", LIVE, 3, false), h::<bool>("roots.or", LIVE, 3, false),
    c::<(&OC,),&Budget>("source.budget", LIVE, 1, false), c::<(&Q,&Budget),bool>("token.is_for", LIVE, 1, false),
    h::<bool>("token.foreign", LIVE, 1, false), h::<u64>("epoch.zero", LIVE, 1, false),
    b::<Error>("Counter", LIVE, 6, true), c::<(Error,),Res<()>>("Err", LIVE, 6, true),
    t::<Res<()>>("refusal.return", 2, 0, LIVE, 6),
    c::<(&Root,),Root>("mint.arc.clone", LIVE, 1, false), b::<bool>("spent.false", LIVE, 1, false),
    t::<(Root,bool,Q)>("mint.fields", 1, 1, LIVE, 1), b::<Token>("token", LIVE, 1, false),
    b::<Option<Token>>("token.Some", LIVE, 1, true), t::<Option<Token>>("successor.install", 1, 1, LIVE, 1),
    c::<((),),Res<()>>("Ok", LIVE, 1, true), t::<Res<()>>("return", 2, 0, LIVE, 1),
];

// Narrow numeric/source bridge: private owner types and the accounting builders
// remain here. Consumers borrow these source identities, never mirror Context.
pub(crate) type IssuerRow = (u64,u64,u64,usize);
#[derive(Clone,Copy,Debug)]
pub(crate) struct IssuerSource {
    pub(crate) groups: [(&'static str,bool,IssuerRow);8],
    pub(crate) connected_local_source: bool,
    pub(crate) whole_seed_closed: bool,
    pub(crate) open: &'static [&'static str],
    pub(crate) owners: &'static [(&'static str,&'static str,&'static str,&'static str)],
    pub(crate) branches: &'static [(&'static str,&'static str,&'static str)],
    pub(crate) imports: &'static [(&'static str,&'static str,&'static str,&'static str)],
    pub(crate) token_root_dispatch: IssuerRow,
}
#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub(crate) struct IssuerSite {
    pub(crate) id: &'static str, pub(crate) kind: &'static str,
    pub(crate) count: usize, pub(crate) paths: u16,
    pub(crate) control: IssuerRow, pub(crate) retirement: IssuerRow,
    pub(crate) cells: [([usize;2],[usize;2],bool);4], pub(crate) cells_used: usize,
}
pub(super) const ISSUER_TABLES: &[(&str,bool,&[HelperSite])] = &[
    ("constructor",false,CONSTRUCTOR_SOURCE),("consume.initial",false,CONSUME_INITIAL),
    ("debit",false,DEBIT_SOURCE),("copy.peak",false,COPY_PEAK_SOURCE),
    ("split",true,SPLIT_SOURCE),("model.caller",true,MODEL_CALLER_SOURCE),("mint",true,MINT_SOURCE),
];
const fn table_total(sites: &[HelperSite]) -> IssuerRow {
    let mut out=(0,0,0,0);let mut i=0;
    while i<sites.len() {let s=sites[i];assert!(s.paths!=0 && s.count>0);
        let mut j=0;while j<i {assert!(!same_text(s.id,sites[j].id));j+=1;}
        out=sum_control(out,scale(sum_control(s.control,retirement(s)),s.count));i+=1;}
    out
}
impl IssuerSource {
    pub(crate) const fn site(&self,group:usize,index:usize)->Option<IssuerSite> {
        if group>=ISSUER_TABLES.len() || index>=ISSUER_TABLES[group].2.len(){return None;}
        Some(IssuerSite::project(ISSUER_TABLES[group].2[index]))
    }
    const fn accepted(index:usize)->Option<Occurrence>{
        if index<HELPER_OCCURRENCES.len(){Some(HELPER_OCCURRENCES[index])}
        else {let index=index-HELPER_OCCURRENCES.len();
            if index<ADMISSION_OCCURRENCES.len(){Some(ADMISSION_OCCURRENCES[index])}else{None}}
    }
    // Borrow canonical occurrence identities/layout rows, not a copied seed
    // framework. Endpoint imports remain separately visible in the source owner.
    pub(crate) const fn accepted_occurrence(&self,index:usize)
        ->Option<(&'static str,&'static str,usize,usize,IssuerRow)>{
        match Self::accepted(index){Some(o)=>Some((o.edge,o.definition,o.repeats,o.sites.len(),occurrence_control(o))),None=>None}
    }
    pub(crate) const fn accepted_site(&self,occurrence:usize,index:usize)->Option<IssuerSite>{
        match Self::accepted(occurrence){Some(o)=>{if index<o.sites.len(){Some(IssuerSite::project(o.sites[index]))}else{None}},None=>None}
    }
    pub(crate) const fn accepted_import(&self,index:usize)
        ->Option<(&'static str,&'static str,usize,bool,bool)>{
        let import=if index<HELPER_IMPORTS.len(){HELPER_IMPORTS[index]}else{
            let index=index-HELPER_IMPORTS.len();if index>=ADMISSION_IMPORTS.len(){return None;}ADMISSION_IMPORTS[index]};
        Some((import.id,import.contract,import.occurrences,import.deep_owner,matches!(import.status,ImportStatus::QualifiedInherited)))
    }
}
impl IssuerSite {
    const fn project(s:HelperSite)->Self{
        let mut cells=[([0,1],[0,1],false);4];let mut i=0;
        while i<s.cells_used{let c=s.cells[i];cells[i]=(c.layout,c.retirement,c.enumeration);i+=1;}
        Self{id:s.id,kind:s.kind,count:s.count,paths:s.paths,control:s.control,
            retirement:retirement(s),cells,cells_used:s.cells_used}
    }
    // Same accepted model-neutral controls/cell Z, numeric data only. No second
    // census implementation and no private Context/Ledger type escapes.
    pub(crate) const fn call<A,R>(id:&'static str,n:usize,en:bool)->Self{
        Self::project(c::<A,R>(id,LIVE,n,en))}
    pub(crate) const fn binding<T>(id:&'static str,n:usize,en:bool)->Self{
        Self::project(b::<T>(id,LIVE,n,en))}
    pub(crate) const fn branch<T>(id:&'static str,n:usize,en:bool)->Self{
        Self::project(h::<T>(id,LIVE,n,en))}
    pub(crate) const fn traffic<T>(id:&'static str,moves:usize,events:usize,n:usize)->Self{
        Self::project(t::<T>(id,moves,events,LIVE,n))}
    pub(crate) const fn propagate<T,E>(id:&'static str,n:usize)->Self{
        Self::project(q::<T,E>(id,LIVE,n))}
}
const fn issuer_source()->IssuerSource {
    let mut groups=[("",false,(0,0,0,0));8];let mut i=0;
    while i<ISSUER_TABLES.len(){let (name,complete,sites)=ISSUER_TABLES[i];
        groups[i]=(name,complete,table_total(sites));i+=1;}
    let h=SEED_HELPER_COMPONENT;let a=SEED_ADMISSION_COMPONENT;
    groups[7]=("accepted.seed",false,sum_control(sum_control(h.root_definition,h.context_definition),
        sum_control(h.endpoint_frontiers,sum_control(a.local_source,a.endpoint_frontiers))));
    IssuerSource {groups,connected_local_source:true,whole_seed_closed:false,
        owners:ISSUER_OWNER_ATTACHMENTS,branches:ISSUER_BRANCHES,imports:ISSUER_IMPORTS,
        token_root_dispatch:table_total(&[c::<(&mut Root,),()>("token.root.dispatch",LIVE,1,false)]),
        open:&["FIRST_SPONSOR_BACKING_FIT","FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP",
            "ACTUAL_PREPAYMENT","AGGREGATE_FIT","CLAIM_QUERY_TRANSPORT"]}
}
pub(crate) const STAGE_T_ISSUER_SOURCE: IssuerSource=issuer_source();
const ISSUER_OWNER_ATTACHMENTS: &[(&str,&str,&str,&str)] = &[
    ("constructor.controller","entry","envelope consumes on success; local refusal/unwind before envelope","INITIAL/external-prefix; NATIVE_CHARGE_DROP"),
    ("consume.prepared","entry","quote consumes; occupied/root/debit refusal/unwind retires actual prepared","INITIAL; inherited ImportCleanup"),
    ("consume.working","entry","split residual then quote; entry/debit/split refusal/unwind releases original Q","INITIAL predebit, COMPLETE split; NATIVE_CHARGE_DROP"),
    ("consume.cover.loan","entry","quote/construct returned error and unwind then outer caller","INITIAL loan only; inherited Cover backing"),
    ("split.local.Some.Q","split.install","quote/resources/peak/construct refusal or unwind before take","COMPLETE; native Q release; no work refund"),
    ("split.local.None","token.take","empty post-take local cell at consume return/unwind","COMPLETE cell only; no second Q drop"),
    ("token.local.Q","token.take","mint transfer; missing grant/root/budget/epoch refusal/unwind","COMPLETE; NATIVE_CHARGE_DROP"),
    ("quote.owned","quote.bounded","resources/peak refusal/unwind or construct consumes","COMPLETE local cells; inherited Quote/Resources/Construct"),
    ("installed.F","destination.install","postinstall premint refusal leaves F in actual outer S owner","COMPLETE local placement; inherited source backing; final root OPEN"),
    ("mint.Y.root","mint.arc.clone","Y.root declared first: nonfinal Arc release; final Context only at actual last owner","COMPLETE cell; FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP OPEN"),
    ("mint.Y.charge","successor.install","Y.root then spent then charge; resident Y survives header/finish failure","COMPLETE; native Q release; producer T13 no second root drop"),
];
const ISSUER_BRANCHES: &[(&str,&str,&str)] = &[
    ("constructor","clamped limit < INITIAL","Work before envelope; original controller retained until return/unwind"),
    ("consume.entry","destination or successor occupied","Counter before any complete debit"),
    ("consume.root","check_prepared / working.is_for","Counter/Try before complete debit"),
    ("debit","absent ledger / poisoned lock / burned","Burned; no split"),
    ("debit.accumulate","checked_add None / next > limit","Work; sticky burned true"),
    ("debit.success","used assignment then burned=false","COMPLETE paid exactly once; no refund"),
    ("split","occupied / metadata overflow / insufficient payload","native refusal no transfer; completed work not refunded"),
    ("model","quote/resources/sub/add/copy/cap/peak/construct","local Some(Q) and actual prepared/quote/refused configured cleanup"),
    ("premint","missing token/source/grant / three roots / token budget / epoch","installed F remains owned outside; local Q retires"),
    ("mint","one Arc clone / one literal / successor placement","unit success; no fallible tail; allocator abort not recoverable drop"),
];
const ISSUER_IMPORTS:&[(&str,&str,&str,&str)]=&[
    ("NATIVE_SPLIT_SELECTED_LEAF","pllm-garble/src/shared_allocation.rs::OwnedExternalCharge::split_owned_into; exact selected public item/leaf source, no private F",
        "occupied -> checked payload+sizeof(Q) -> parent payload -> clone same budget -> subtract -> install; no reserve/release; no change on refusal",
        "after genuine COMPLETE; real local Some(Q) survives quote/resources/peak/construct errors; empty after take, actual Q remains through mint/outer custody"),
    ("STD_ARC_LOGICAL","Arc::clone/ptr_eq and typed logical field destruction; qualified standard/native release, physical strong-count/retry/glue excluded, not free",
        "three literal comparisons before mint; clone only after same-root, budget and epoch validation; strong overflow abort is not recoverable allocator failure",
        "mint Y.root before spent before Q; nonfinal release is not final Context; final escaped-root/backing OPEN"),
    ("STD_ADMISSION_LOCK_UNLOCK","existing qualified lock/poison/guard-unlock logical contract, actual Guard/Poison cells; no explicit Drop callable operand",
        "debit lock before burned test; poison maps Burned, not recovery; burn=true remains on overflow/overlimit; used+burn=false only success",
        "guard retires on every return and unwind while original attempt/root remain retained; opaque compiled ABI/physical std unmeasured"),
    ("NATIVE_CHARGE_DROP","existing qualified logical entry/body/field destruction and charge release; no compiler-glue ABI claim",
        "working identity before debit; token child metadata-inclusive split before residual snapshot; no work refund or drop credit",
        "prepared/quote/source actual backing before their charges; local Some(Q), moved Q and resident Y.charge are distinct alternatives, not duplicate final owners"),
];
