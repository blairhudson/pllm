//! Inactive T09 original-private occurrence descriptors. Not funding, INITIAL,
//! a tariff, or permission to call the bridge. Cell identities are
//! (import instance, local site, role index); T13 names aliases, not new cells.
use super::super::{fixed_add, fixed_mul, fixed_sum, fixed_u64,
    Budget, Configuration, Configured, Context, Error as O, FundedRequestSource,
    Ledger, OriginalSourcePlan, SourceAdmission};
use crate::{plan_input::json, replicated_decoder::RawHeaderStage};
use pllm_core::puma::Error as D;
use pllm_garble::shared_allocation::{OwnedBudget, OwnedCharged, OwnedExternalCharge};
use std::{convert::Infallible, mem::{align_of, size_of}, ops::ControlFlow,
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError}};

type Q = OwnedExternalCharge;
type Root = Arc<OwnedCharged<Context>>;
type E = OwnedCharged<json::ImportedValue>;
type V = OwnedCharged<Configured>;
type G = MutexGuard<'static, Ledger>;
type M = Mutex<Ledger>;
type Id = [u8; 32];
type Args = (&'static SourceAdmission, &'static FundedRequestSource, &'static E,
    &'static OwnedBudget, usize, usize, Id, Id, Id, Q, Q);
type HeaderArgs = (&'static OriginalSourcePlan, &'static E, &'static OwnedBudget,
    usize, usize, Id, Id, Id, Q, Q);
type Cell = (usize, usize, usize, usize, bool);
// id, primitive, K/V/P, S, actual layouts/retirement layouts, live cell count.
// Primitive C owns both argument tuples and both return slots. Traffic owns none.
type Site = (&'static str, &'static str, [u64; 3], usize, [Cell; 4], usize);
const EMPTY: Cell = (0, 1, 0, 1, false);
const fn abi<T>() -> [usize; 2] { [size_of::<T>(), align_of::<T>()] }
const fn cell<T>(en: bool) -> Cell {
    (size_of::<T>(), align_of::<T>(), size_of::<&mut T>(), align_of::<&mut T>(), en)
}
const fn site(id: &'static str, kind: &'static str, k: usize, v: usize,
    p: usize, s: usize, cells: [Cell; 4], n: usize) -> Site {
    (id, kind, [fixed_u64(k), fixed_u64(v), fixed_u64(p)], s, cells, n)
}
const fn c<A,T>(id: &'static str, en: bool) -> Site {
    let bytes = fixed_mul(2, fixed_add(size_of::<A>(), size_of::<T>()));
    site(id,"C",1,1,bytes,bytes,[cell::<A>(false),cell::<A>(false),cell::<T>(en),cell::<T>(en)],4)
}
const fn b<T>(id: &'static str, en: bool) -> Site {
    let bytes = fixed_mul(2,size_of::<T>());
    site(id,"B",0,1,bytes,bytes,[cell::<T>(en),cell::<T>(en),EMPTY,EMPTY],2)
}
const fn h<T>(id: &'static str, en: bool) -> Site {
    site(id,"H",0,1,fixed_add(size_of::<T>(),fixed_mul(2,size_of::<bool>())),
        fixed_add(size_of::<T>(),size_of::<bool>()),[cell::<T>(en),cell::<bool>(false),EMPTY,EMPTY],2)
}
const fn q<T,X>(id: &'static str) -> Site {
    type R<X> = Result<Infallible,X>;
    type F<T,X> = ControlFlow<R<X>,T>;
    site(id,"Q",0,2,fixed_sum(&[size_of::<Result<T,X>>(),fixed_mul(2,size_of::<F<T,X>>()),
        size_of::<T>(),fixed_mul(2,size_of::<R<X>>()),size_of::<X>()]),
        fixed_sum(&[size_of::<F<T,X>>(),size_of::<R<X>>(),size_of::<T>(),size_of::<X>()]),
        [cell::<F<T,X>>(true),cell::<R<X>>(true),cell::<T>(false),cell::<X>(true)],4)
}
const fn t<T>(id: &'static str, n: usize, events: usize) -> Site {
    site(id,"traffic",0,events,fixed_mul(n,size_of::<T>()),0,[EMPTY;4],0)
}
const fn panic_site(id: &'static str) -> Site {
    // Diverging endpoint: no fabricated return value or never-type stand-in.
    site(id,"panic",1,1,fixed_mul(2,size_of::<(&str,)>()),
        fixed_mul(2,size_of::<(&str,)>()),[cell::<(&str,)>(false),cell::<(&str,)>(false),EMPTY,EMPTY],2)
}

const BRIDGE: &[Site] = &[
    c::<Args,Result<RawHeaderStage,D>>("HB00.call",true),
    t::<Args>("HB00.parameter.bindings",1,11),
    b::<&Root>("HB01.admission.root",false), b::<&Root>("HB01.source.inner",false),
    c::<(&Root,&Root),bool>("HB01.Arc.ptr_eq",false),
    // HB02/HB03 pointer coercions are distinct from their comparison call.
    b::<*const Budget>("HB02.left.coerce",false), b::<*const Budget>("HB02.right.coerce",false),
    c::<(*const Budget,*const Budget),bool>("HB02.ptr_eq",false),
    b::<*const Budget>("HB03.left.coerce",false), b::<*const Budget>("HB03.right.coerce",false),
    c::<(*const Budget,*const Budget),bool>("HB03.ptr_eq",false),
    b::<&Q>("HB04.manifest.loan",false), b::<&Q>("HB05.collection.loan",false),
    b::<&OriginalSourcePlan>("HB06.original.loan",false),
    t::<(&E,&OwnedBudget,usize,usize,Id,Id,Id)>("HB06.forward.borrow.scalar",1,0),
    t::<(Q,Q)>("HB06.move.guards",1,0),
    c::<HeaderArgs,Result<RawHeaderStage,D>>("HC00.call.owned.by.HB06",true),
    t::<Result<RawHeaderStage,D>>("HB06.tail.forward",2,0),
];
// Instantiated independently five times, including each alternative refusal.
const BRIDGE_GUARD: &[Site] = &[
    t::<bool>("not.read",1,1), b::<bool>("not",false), h::<bool>("branch",false),
    b::<D>("Binding",true), b::<Result<RawHeaderStage,D>>("Err",true),
    t::<Result<RawHeaderStage,D>>("early.return",2,0),
];
const ROOT_BUDGET: &[Site] = &[
    b::<&Root>("root.loan",false), c::<(&Root,),&OwnedCharged<Context>>("Arc.deref",false),
    c::<(&OwnedCharged<Context>,),&Budget>("OwnedCharged.budget",false),
    b::<&Q>("charge.loan",false), c::<(&Q,),&Budget>("Q.budget",false),
    b::<&Arc<Budget>>("budget.arc.loan",false), c::<(&Arc<Budget>,),&Budget>("budget.arc.deref",false),
    t::<&Budget>("return.Q",2,0), t::<&Budget>("return.OC",2,0),
];
const EXPERIMENT_BUDGET: &[Site] = &[
    c::<(&E,),&Budget>("OwnedCharged.budget",false), b::<&Q>("charge.loan",false),
    c::<(&Q,),&Budget>("Q.budget",false), b::<&Arc<Budget>>("budget.arc.loan",false),
    c::<(&Arc<Budget>,),&Budget>("budget.arc.deref",false),
    t::<&Budget>("Q.return",2,0), t::<&Budget>("OC.return",2,0),
];
const OWNED_BUDGET: &[Site] = &[
    c::<(&OwnedBudget,),&Budget>("OwnedBudget.budget",false),
    b::<&Arc<Budget>>("arc.loan",false), c::<(&Arc<Budget>,),&Budget>("Arc.deref",false),
    t::<&Budget>("return",2,0),
];
const IS_FOR: &[Site] = &[
    c::<(&Q,&Budget),bool>("Q.is_for",false), c::<(&Q,),&Budget>("Q.budget",false),
    b::<&Arc<Budget>>("arc.loan",false), c::<(&Arc<Budget>,),&Budget>("Arc.deref",false),
    t::<&Budget>("budget.return",2,0), b::<*const Budget>("left.coerce",false),
    b::<*const Budget>("right.coerce",false),
    c::<(*const Budget,*const Budget),bool>("ptr.eq",false), t::<bool>("return",2,0),
];
const PLAN_BUDGET: &[Site] = &[
    c::<(&OriginalSourcePlan,),&Budget>("plan.budget",false), b::<&Root>("inner.loan",false),
    c::<(&Root,),&OwnedCharged<Context>>("Arc.deref",false),
    c::<(&OwnedCharged<Context>,),&Budget>("OC.budget",false),
    b::<&Q>("charge.loan",false), c::<(&Q,),&Budget>("Q.budget",false),
    b::<&Arc<Budget>>("budget.arc.loan",false), c::<(&Arc<Budget>,),&Budget>("budget.arc.deref",false),
    t::<&Budget>("Q.return",2,0), t::<&Budget>("OC.return",2,0), t::<&Budget>("plan.return",2,0),
];
// Context::deref is deliberately NOT part of any budget tree.
const CONFIGURED: &[Site] = &[
    c::<(&Context,),&Configured>("Context.deref",false),
    b::<&OnceLock<V>>("configured.loan",false),
    c::<(&OnceLock<V>,),Option<&V>>("OnceLock.get",true),
    b::<&str>("expect.message",false), c::<(Option<&V>,&str),&V>("Option.expect",false),
    h::<Option<&V>>("expect.match",true), b::<&V>("expect.Some",false),
    panic_site("expect.panic"),
    c::<(&V,),&Configured>("OC.payload",false), b::<&Configured>("payload.loan",false),
    t::<&Configured>("payload.return",2,0), t::<&Configured>("deref.return",2,0),
];
const ROOT: &[Site] = &[
    c::<(&OriginalSourcePlan,),&Root>("root.call",false), b::<&Root>("inner.loan",false),
    c::<(&Root,),&OwnedCharged<Context>>("Arc.deref",false),
    c::<(&OwnedCharged<Context>,),&Context>("OC.payload",false),
    b::<&Context>("payload.loan",false), t::<&Context>("payload.return",2,0),
    b::<&Configuration>("configuration.loan",false), h::<&Configuration>("match",false),
    b::<&Root>("Original.inner.loan",false), b::<&Root>("OriginalContext.pattern.loan",false),
    t::<&Root>("return",2,0),
];
const RAW: &[Site] = &[
    c::<(&OriginalSourcePlan,),&[u8]>("raw_configuration.call",false),
    c::<(&OriginalSourcePlan,),&OwnedCharged<json::ImportedValue>>("configuration.call",false),
    c::<(&Root,),&OwnedCharged<Context>>("configuration.root.Arc.deref",false),
    c::<(&OwnedCharged<Context>,),&Context>("configuration.OC.payload",false),
    b::<&Context>("configuration.payload.loan",false),t::<&Context>("configuration.payload.return",2,0),
    b::<&Configuration>("configuration.loan",false),h::<&Configuration>("configuration.match",false),
    b::<&OwnedCharged<json::ImportedValue>>("configuration.Original.loan",false),
    panic_site("configuration.invariant.panic"),
    b::<&str>("configuration.invariant.message",false),
    t::<&OwnedCharged<json::ImportedValue>>("configuration.return",2,0),
    c::<(&OwnedCharged<json::ImportedValue>,),&json::ImportedValue>("OC.payload",false),
    b::<&json::ImportedValue>("payload.loan",false),t::<&json::ImportedValue>("payload.return",2,0),
    c::<(&json::ImportedValue,),&[u8]>("ImportedValue.raw",false),
    b::<&OwnedCharged<Vec<u8>>>("raw.original.loan",false),
    c::<(&OwnedCharged<Vec<u8>>,),&Vec<u8>>("raw.original.OC.payload",false),
    b::<&Vec<u8>>("raw.field.loan",false),b::<&[u8]>("raw.coerce",false),
    c::<(&Vec<u8>,),&[u8]>("raw.Vec.deref",false),
    t::<&Vec<u8>>("raw.original.payload.return",2,0),
    t::<&[u8]>("raw.return",2,0),t::<&[u8]>("raw_configuration.return",2,0),
];
const FLOOR: &[Site] = &[
    c::<(),Result<usize,O>>("compiler_metadata_control_bytes",true),
    c::<(),Result<usize,O>>("metadata_control_bytes",true),
    c::<(),usize>("size_of.Guard",false),b::<usize>("bytes.initial",false),
    c::<(),usize>("size_of.LockResult",false),c::<(),usize>("size_of.Q.loan",false),
    c::<(),usize>("size_of.Root.loan",false),c::<(),usize>("size_of.Result.u64.O",false),
    c::<(),usize>("size_of.Option.u64",false),c::<(),usize>("size_of.u64",false),
    b::<usize>("three",false),t::<usize>("multiply.read",2,1),b::<usize>("multiply.result",false),
    b::<[usize;6]>("array",false),
    c::<([usize;6],),std::array::IntoIter<usize,6>>("IntoIterator.into_iter",false),
    b::<std::array::IntoIter<usize,6>>("iterator.binding",false),
    b::<&mut std::array::IntoIter<usize,6>>("final.iterator.loan",false),
    c::<(&mut std::array::IntoIter<usize,6>,),Option<usize>>("final.next",true),
    b::<Option<usize>>("final.None",true),h::<Option<usize>>("final.match",true),
    b::<Result<usize,O>>("Ok.bytes",true),t::<Result<usize,O>>("body.return",2,0),
    t::<Result<usize,O>>("wrapper.return",2,0),
];
const FLOOR_ITERATION: &[Site] = &[
    b::<&mut std::array::IntoIter<usize,6>>("iterator.loan",false),
    c::<(&mut std::array::IntoIter<usize,6>,),Option<usize>>("next",true),
    b::<Option<usize>>("Some",true),h::<Option<usize>>("match",true),b::<usize>("n",false),
    c::<(usize,usize),Result<usize,O>>("add",true),
    c::<(usize,usize),Option<usize>>("checked_add",true),b::<O>("eager.Overflow",true),
    c::<(Option<usize>,O),Result<usize,O>>("ok_or",true),
    h::<Option<usize>>("ok_or.match",true),b::<Result<usize,O>>("ok_or.Ok",true),
    b::<Result<usize,O>>("ok_or.Err",true),t::<O>("ok_or.error.forward",1,0),
    t::<usize>("ok_or.success.forward",1,0),q::<usize,O>("question"),
    t::<usize>("bytes.assignment",1,1),t::<Result<usize,O>>("add.return",2,0),
];
const PREPAY: &[Site] = &[
    c::<(&OriginalSourcePlan,&Q,u64),Result<(),O>>("t09_prepay_compiler_metadata",true),
    c::<(&OriginalSourcePlan,&Q,u64),Result<(),O>>("t09_prepay_primitive_work",true),
    t::<(&OriginalSourcePlan,&Q,u64)>("forward.arguments",1,0),
    t::<bool>("identity.not.read",1,1),b::<bool>("identity.not",false),h::<bool>("identity.if",false),
    b::<O>("Counter",true),b::<Result<(),O>>("Counter.Err",true),t::<Result<(),O>>("Counter.return",2,0),
    q::<usize,O>("floor.question"),t::<usize>("floor.compare",2,1),b::<bool>("floor.less",false),
    h::<bool>("floor.if",false),b::<O>("Capacity",true),b::<Result<(),O>>("Capacity.Err",true),
    t::<Result<(),O>>("Capacity.return",2,0),
    c::<(&Root,),&OwnedCharged<Context>>("root.Arc.deref",false),
    c::<(&OwnedCharged<Context>,),&Context>("root.OC.payload",false),
    b::<&Context>("root.payload.loan",false),t::<&Context>("root.payload.return",2,0),
    b::<&Option<M>>("ledger.loan",false),c::<(&Option<M>,),Option<&M>>("Option.as_ref",true),
    h::<&Option<M>>("as_ref.match",false),b::<&M>("as_ref.project",false),
    b::<Option<&M>>("as_ref.Some",true),b::<Option<&M>>("as_ref.None",true),
    t::<Option<&M>>("as_ref.return",2,0),b::<O>("eager.Burned",true),
    c::<(Option<&M>,O),Result<&M,O>>("ledger.ok_or",true),
    h::<Option<&M>>("ledger.ok_or.match",true),b::<Result<&M,O>>("ledger.ok_or.Ok",true),
    b::<Result<&M,O>>("ledger.ok_or.Err",true),q::<&M,O>("ledger.question"),
    c::<(&M,),Result<G,PoisonError<G>>>("Mutex.lock",true),
    // Exact named poison item/adapter cells imported separately.
    q::<G,O>("lock.question"),b::<G>("ledger.binding",false),
    b::<&G>("burned.guard.loan",false),c::<(&G,),&Ledger>("burned.Deref",false),
    t::<bool>("burned.read",1,0),h::<bool>("burned.if",false),b::<O>("Burned",true),
    b::<Result<(),O>>("Burned.Err",true),t::<Result<(),O>>("Burned.return",2,0),
    b::<&mut G>("burn.guard.loan",false),c::<(&mut G,),&mut Ledger>("burn.DerefMut",false),
    b::<bool>("burn.true",false),t::<bool>("burn.write",1,1),
    b::<&G>("used.guard.loan",false),c::<(&G,),&Ledger>("used.Deref",false),
    t::<u64>("used.read",1,0),c::<(u64,u64),Option<u64>>("used.checked_add",true),
    h::<Option<u64>>("accumulate.match",true),
    t::<u64>("accumulate.Some.transfer",1,0),b::<u64>("accumulate.next",false),
    b::<&G>("accumulate.limit.guard.loan",false),c::<(&G,),&Ledger>("accumulate.limit.Deref",false),
    t::<u64>("accumulate.limit.read",1,0),t::<u64>("accumulate.greater.operands",2,1),
    b::<bool>("accumulate.greater",false),h::<bool>("accumulate.limit.if",false),
    b::<O>("accumulate.limit.Work",true),b::<Result<(),O>>("accumulate.limit.Err",true),
    t::<Result<(),O>>("accumulate.limit.return",2,0),
    t::<u64>("accumulate.Some.tail",2,0),
    // None carries no scalar payload; match discriminant is owned above.
    t::<()>("accumulate.None.transfer",0,0),
    b::<O>("accumulate.overflow.Work",true),b::<Result<(),O>>("accumulate.overflow.Err",true),
    t::<Result<(),O>>("accumulate.overflow.return",2,0),b::<u64>("used.binding",false),
    b::<&mut G>("commit.guard.loan",false),c::<(&mut G,),&mut Ledger>("commit.DerefMut",false),
    t::<u64>("used.write",1,1),
    b::<&mut G>("reset.guard.loan",false),c::<(&mut G,),&mut Ledger>("reset.DerefMut",false),
    b::<bool>("reset.false",false),t::<bool>("reset.write",1,1),
    b::<()>("unit",false),b::<Result<(),O>>("Ok",true),
    t::<Result<(),O>>("body.return",2,0),t::<Result<(),O>>("wrapper.return",2,0),
    c::<(&mut G,),()>("guard.drop.unlock",false),
];
const POISON_ENDPOINT: &[Site] = &[
    // Poison mapping discards the PoisonError<Guard>; its guard unlocks once.
    // Alternative to successful lock's local G, not an additional live guard.
    c::<(&mut PoisonError<G>,),()>("PoisonError.drop.guard.unlock",false),
];

// No imported spend/finish totals. Each table owns its C rows; callers import
// once per listed instance. Counts are descriptor repetition, not debit amounts.
pub(crate) const HEADER_ORIGINAL_TABLES: &[&[Site]] = &[
    BRIDGE,BRIDGE_GUARD,ROOT_BUDGET,EXPERIMENT_BUDGET,OWNED_BUDGET,IS_FOR,
    PLAN_BUDGET,CONFIGURED,ROOT,RAW,FLOOR,FLOOR_ITERATION,PREPAY,POISON_ENDPOINT,
];
// instance, table, repetition. Repeated loop identities also include iteration.
pub(crate) const HEADER_ORIGINAL_IMPORTS: &[(&str,usize,usize)] = &[
    ("HB",0,1),
    ("HB01.guard",1,1),("HB02.guard",1,1),("HB03.guard",1,1),("HB04.guard",1,1),("HB05.guard",1,1),
    ("HB02.admission.budget",2,1),("HB03.admission.budget",2,1),
    ("HB04.admission.budget",2,1),("HB05.admission.budget",2,1),
    ("HB02.experiment.budget",3,1),("HB03.owned.budget",4,1),
    ("HB04.is_for",5,1),("HB05.is_for",5,1),
    ("HC03.owned.budget.used",4,1),("HC03.owned.budget.peak",4,1),
    ("R1.raw",9,1),("R1.root",8,1),("R1.root.configured",7,1),("R1.configuration.configured",7,1),
    ("R2.raw",9,1),("R2.root",8,1),("R2.root.configured",7,1),("R2.configuration.configured",7,1),
    ("R3.raw",9,1),("R3.root",8,1),("R3.root.configured",7,1),("R3.configuration.configured",7,1),
    ("R4.raw",9,1),("R4.root",8,1),("R4.root.configured",7,1),("R4.configuration.configured",7,1),
    ("R5.raw",9,1),("R5.root",8,1),("R5.root.configured",7,1),("R5.configuration.configured",7,1),
    ("RS.identity.original.budget",6,1),("RS.total.original.budget",6,1),("RS.peak.original.budget",6,1),
    ("RS.identity.is_for",5,1),
    ("RS.floor",10,1),("RS.floor.add",11,6),
    ("RS.prepay",12,1),("RS.prepay.identity.budget",6,1),("RS.prepay.identity.is_for",5,1),
    ("RS.prepay.floor",10,1),("RS.prepay.floor.add",11,6),
    ("RS.prepay.root",8,1),("RS.prepay.root.configured",7,1),
    ("RS.prepay.poison.endpoint",13,1),
];

pub(crate) const HEADER_ORIGINAL_CAPACITY: usize = fixed_sum(&[
    size_of::<G>(),size_of::<Result<G,PoisonError<G>>>(),size_of::<&Q>(),size_of::<&Root>(),
    size_of::<Result<u64,O>>(),size_of::<Option<u64>>(),fixed_mul(3,size_of::<u64>()),
]);
// Actual whole ABI, including private types. Only numeric layouts escape.
pub(crate) const HEADER_ORIGINAL_ABI: &[[usize;2]] = &[
    abi::<Args>(),abi::<HeaderArgs>(),abi::<Root>(),abi::<Context>(),abi::<Configured>(),
    abi::<Configuration>(),abi::<Ledger>(),abi::<G>(),abi::<PoisonError<G>>(),
    abi::<Result<G,PoisonError<G>>>(),abi::<OnceLock<V>>(),abi::<Option<&V>>(),
    abi::<std::array::IntoIter<usize,6>>(),abi::<[usize;6]>(),abi::<(&G,)>(),
    abi::<Option<u64>>(),abi::<Result<u64,O>>(),abi::<ControlFlow<Result<Infallible,O>,u64>>(),
    abi::<Result<Infallible,O>>(),abi::<O>(),abi::<(&M,)>(),abi::<Result<(),O>>(),
    abi::<(&u64,)>(),abi::<bool>(),abi::<&G>(),abi::<(&G,&u64)>(),
    abi::<(PoisonError<G>,)>(),abi::<Result<G,O>>(),abi::<&Ledger>(),
];

// Same named generic item used by emitted T09 lock mapper. The 'static guard is
// a layout-only lifetime substitution; no guard, poison value or callback runs.
const fn poison_layouts<R,A,B,Mapped,F>(_: &F) -> [[usize;2];17]
where F: FnOnce(A)->B {
    [abi::<F>(),abi::<&F>(),abi::<&mut F>(),abi::<(R,F)>(),abi::<(F,(A,))>(),
        abi::<(A,)>(),abi::<B>(),abi::<R>(),abi::<Mapped>(),abi::<()>(),abi::<()>(),
        abi::<&mut (R,F)>(),abi::<&mut (F,(A,))>(),abi::<&mut (A,)>(),abi::<&mut B>(),
        abi::<()>(),abi::<()>()]
}
pub(crate) const HEADER_ORIGINAL_POISON: [[usize;2];17] =
    poison_layouts::<Result<G,PoisonError<G>>,PoisonError<G>,O,Result<G,O>,_>(
        &super::super::t09_poison::<PoisonError<G>>);

// Test-only source recorder. No implementation primitive constructor, table,
// import list, arithmetic helper or row generator supplies expected inventory.
// Each typed registration below names observed source occurrences. Repetition
// is explicit at each import; endpoint roles are separately named and checked.
// No operational value, guard, callback invocation or authority is constructed.
#[cfg(test)]
pub(crate) mod independent {
    use super::*;
    use std::collections::BTreeMap;
    pub type Layout = [usize;2];
    pub fn layout<T>() -> Layout {[size_of::<T>(),align_of::<T>()]}
    pub fn endpoint<T>(en:bool) -> Cell {
        (size_of::<T>(),align_of::<T>(),size_of::<&mut T>(),align_of::<&mut T>(),en)
    }
    pub fn opaque_endpoint(a:Layout,en:bool) -> Cell {
        // Sized-reference contract, NOT a guessed layout of an opaque tuple.
        (a[0],a[1],size_of::<&mut ()>(),align_of::<&mut ()>(),en)
    }
    #[derive(Clone,Debug,PartialEq,Eq)]
    pub struct Entry {
        pub kind:&'static str,
        pub cost:[u128;4],
        pub endpoints:Vec<(&'static str,Cell)>,
    }
    impl Entry {
        pub fn total(&self)->[u128;4] {
            let mut n=self.cost;
            for (_,c) in &self.endpoints {n[0]+=1;n[1]+=u128::from(c.4);n[2]+=2*c.2 as u128;n[3]+=c.2 as u128;}n
        }
    }
    #[derive(Default)]
    pub struct Record {
        pub groups:BTreeMap<&'static str,BTreeMap<&'static str,Entry>>,
        pub imports:Vec<(&'static str,&'static str,usize)>,
    }
    impl Record {
        pub fn put(&mut self,group:&'static str,ids:&'static str,entry:Entry) {
            for id in ids.split_whitespace() {assert!(self.groups.entry(group).or_default().insert(id,entry.clone()).is_none(),"duplicate {group}/{id}");}
        }
        pub fn raw(&mut self,g:&'static str,ids:&'static str,kind:&'static str,cost:[u128;4],endpoints:Vec<(&'static str,Cell)>) {
            self.put(g,ids,Entry {kind,cost,endpoints});
        }
        pub fn call<A,T>(&mut self,g:&'static str,ids:&'static str,en:bool) {
            self.call_layout(g,ids,layout::<A>(),layout::<T>(),en);
        }
        pub fn call_layout(&mut self,g:&'static str,ids:&'static str,a:Layout,r:Layout,en:bool) {
            let bytes=2*(a[0] as u128+r[0] as u128);
            self.raw(g,ids,"C",[1,1,bytes,bytes],vec![
                ("caller.arguments",opaque_endpoint(a,false)),("callee.parameters",opaque_endpoint(a,false)),
                ("callee.return",opaque_endpoint(r,en)),("caller.result",opaque_endpoint(r,en))]);
        }
        pub fn bind<T>(&mut self,g:&'static str,ids:&'static str,en:bool) {self.bind_layout(g,ids,layout::<T>(),en);}
        pub fn bind_layout(&mut self,g:&'static str,ids:&'static str,a:Layout,en:bool) {
            let bytes=2*a[0] as u128;
            self.raw(g,ids,"B",[0,1,bytes,bytes],vec![("expression",opaque_endpoint(a,en)),("binding",opaque_endpoint(a,en))]);
        }
        pub fn branch<T>(&mut self,g:&'static str,ids:&'static str,en:bool) {self.branch_layout(g,ids,layout::<T>(),en);}
        pub fn branch_layout(&mut self,g:&'static str,ids:&'static str,a:Layout,en:bool) {
            let v=size_of::<bool>() as u128;
            self.raw(g,ids,"H",[0,1,a[0] as u128+2*v,a[0] as u128+v],vec![
                ("scrutinee",opaque_endpoint(a,en)),("discriminant",endpoint::<bool>(false))]);
        }
        pub fn question<T,X>(&mut self,g:&'static str,ids:&'static str) {
            let flow=size_of::<ControlFlow<Result<Infallible,X>,T>>() as u128;
            let residual=size_of::<Result<Infallible,X>>() as u128;
            let value=size_of::<T>() as u128;let error=size_of::<X>() as u128;
            self.raw(g,ids,"Q",[0,2,size_of::<Result<T,X>>() as u128+2*flow+value+2*residual+error,flow+residual+value+error],vec![
                ("branch.flow",endpoint::<ControlFlow<Result<Infallible,X>,T>>(true)),
                ("branch.residual",endpoint::<Result<Infallible,X>>(true)),
                ("success.payload",endpoint::<T>(false)),("error.payload",endpoint::<X>(true))]);
        }
        pub fn traffic<T>(&mut self,g:&'static str,ids:&'static str,n:usize,events:usize) {
            self.traffic_layout(g,ids,layout::<T>(),n,events);
        }
        pub fn traffic_layout(&mut self,g:&'static str,ids:&'static str,a:Layout,n:usize,events:usize) {
            self.raw(g,ids,"traffic",[0,events as u128,n as u128*a[0] as u128,0],vec![]);
        }
        pub fn diverge(&mut self,g:&'static str,ids:&'static str) {
            let bytes=2*size_of::<(&str,)>() as u128;
            self.raw(g,ids,"panic",[1,1,bytes,bytes],vec![
                ("caller.arguments",endpoint::<(&str,)>(false)),("callee.parameters",endpoint::<(&str,)>(false))]);
        }
        pub fn import(&mut self,g:&'static str,instances:&'static str,n:usize) {
            for instance in instances.split_whitespace() {self.imports.push((instance,g,n));}
        }
        pub fn assert_group(&self,name:&str,actual:&[Site]) {
            let mut got=BTreeMap::new();
            for s in actual {
                let roles:&[&str]=match s.1 {
                    "C"=>&["caller.arguments","callee.parameters","callee.return","caller.result"],
                    "B"=>&["expression","binding"],"H"=>&["scrutinee","discriminant"],
                    "Q"=>&["branch.flow","branch.residual","success.payload","error.payload"],
                    "panic"=>&["caller.arguments","callee.parameters"],"traffic"=>&[],
                    "native"=>match s.0 {"BTree.logical.node"=>&["node.index","node.predicate"],
                        "byte.pair"=>&["stored.byte","key.byte","byte.order"],_=>&[]},
                    _=>panic!("unknown primitive"),
                };
                assert_eq!(s.5,roles.len(),"{name}/{} endpoint count",s.0);
                assert!(s.4[s.5..].iter().all(|c|*c==(0,1,0,1,false)));
                let entry=Entry {kind:s.1,cost:[s.2[0] as u128,s.2[1] as u128,s.2[2] as u128,s.3 as u128],
                    endpoints:roles.iter().copied().zip(s.4[..s.5].iter().copied()).collect()};
                assert!(got.insert(s.0,entry).is_none(),"duplicate actual {name}/{}",s.0);
            }
            assert_eq!(got,self.groups[name],"whole source/type/endpoint inventory: {name}");
        }
        pub fn assert_tables(&self,names:&[&str],tables:&[&[Site]],imports:&[(&str,usize,usize)]) {
            assert_eq!(names.len(),tables.len());assert_eq!(self.groups.len(),names.len());
            for (name,table) in names.iter().zip(tables) {self.assert_group(name,table);}
            let mut got=imports.iter().map(|&(i,t,n)|(i,names[t],n)).collect::<Vec<_>>();
            let mut expected=self.imports.clone();got.sort();expected.sort();assert_eq!(got,expected,"whole import identity/multiplicity inventory");
            let mut identities=std::collections::BTreeSet::new();
            for &(instance,g,n) in &self.imports {for iteration in 0..n {for (id,entry) in &self.groups[g] {
                assert!(identities.insert((instance,iteration,*id,None)));
                for role in 0..entry.endpoints.len() {assert!(identities.insert((instance,iteration,*id,Some(role))));}
            }}}
        }
        pub fn total(&self)->[u128;4] {
            let mut out=[0;4];for &(_,g,n) in &self.imports {for e in self.groups[g].values() {
                let row=e.total();for j in 0..4 {out[j]+=n as u128*row[j];}
            }}out
        }
    }
    // Exact same-definition type inference only; no F or callback is invoked.
    pub fn mapper<R,A,B,M,F:FnOnce(A)->B>(r:&mut Record,g:&'static str,_:&F) {
        r.bind::<F>(g,"callable.operand",false);
        r.call::<(R,F),M>(g,"map_err.adapter",true);
        r.branch::<R>(g,"map_err.match",true);
        r.bind::<M>(g,"map_err.ok.Result map_err.error.Result",true);
        r.traffic::<A>(g,"map_err.error.forward",2,0);
        r.call::<(F,(A,)),B>(g,"map_err.invoke",true);
        r.traffic::<(A,)>(g,"map_err.item.ignored.input",1,0);
        r.bind::<B>(g,"map_err.body.error",true);
        r.traffic::<B>(g,"map_err.item.return",2,0);
        r.traffic::<M>(g,"map_err.return",2,0);
        // The successful receiver's T is supplied separately, not inferred from
        // a Result/Option layout or a production site's expected_output helper.
    }
    pub fn poison_mapper()->Record {
        let mut r=Record::default();
        mapper::<Result<G,PoisonError<G>>,PoisonError<G>,O,Result<G,O>,_>(
            &mut r,"poison",&super::super::super::t09_poison::<PoisonError<G>>);
        r.traffic::<G>("poison","map_err.ok.forward",2,0);r.import("poison","poison",1);r
    }
    pub fn original()->Record {
        let mut r=Record::default();
        // build_stage_t_header: five ordered guards, constructor tail C owned
        // here once. Each pointer coercion and whole formal/return slot is named.
        // Spell both tuples from their function signatures independently of the
        // implementation's Args/HeaderArgs aliases (including all ten/eleven
        // operands). A wrong alias must not contaminate the expected side.
        type BridgeFormals=(&'static SourceAdmission,&'static FundedRequestSource,
            &'static OwnedCharged<json::ImportedValue>,&'static OwnedBudget,usize,usize,
            [u8;32],[u8;32],[u8;32],OwnedExternalCharge,OwnedExternalCharge);
        type ConstructorFormals=(&'static OriginalSourcePlan,&'static OwnedCharged<json::ImportedValue>,
            &'static OwnedBudget,usize,usize,[u8;32],[u8;32],[u8;32],OwnedExternalCharge,OwnedExternalCharge);
        let g="bridge";
        r.call::<BridgeFormals,Result<RawHeaderStage,D>>(g,"HB00.call",true);
        r.traffic::<BridgeFormals>(g,"HB00.parameter.bindings",1,11);
        r.bind::<&Root>(g,"HB01.admission.root HB01.source.inner",false);
        r.call::<(&Root,&Root),bool>(g,"HB01.Arc.ptr_eq",false);
        r.bind::<*const Budget>(g,"HB02.left.coerce HB02.right.coerce HB03.left.coerce HB03.right.coerce",false);
        r.call::<(*const Budget,*const Budget),bool>(g,"HB02.ptr_eq HB03.ptr_eq",false);
        r.bind::<&Q>(g,"HB04.manifest.loan HB05.collection.loan",false);
        r.bind::<&OriginalSourcePlan>(g,"HB06.original.loan",false);
        r.traffic::<(&E,&OwnedBudget,usize,usize,Id,Id,Id)>(g,"HB06.forward.borrow.scalar",1,0);
        r.traffic::<(Q,Q)>(g,"HB06.move.guards",1,0);
        r.call::<ConstructorFormals,Result<RawHeaderStage,D>>(g,"HC00.call.owned.by.HB06",true);
        r.traffic::<Result<RawHeaderStage,D>>(g,"HB06.tail.forward",2,0);
        let g="bridge.guard";
        r.traffic::<bool>(g,"not.read",1,1);r.bind::<bool>(g,"not",false);r.branch::<bool>(g,"branch",false);
        r.bind::<D>(g,"Binding",true);r.bind::<Result<RawHeaderStage,D>>(g,"Err",true);
        r.traffic::<Result<RawHeaderStage,D>>(g,"early.return",2,0);
        let g="root.budget";
        r.bind::<&Root>(g,"root.loan",false);r.call::<(&Root,),&OwnedCharged<Context>>(g,"Arc.deref",false);
        r.call::<(&OwnedCharged<Context>,),&Budget>(g,"OwnedCharged.budget",false);
        r.bind::<&Q>(g,"charge.loan",false);r.call::<(&Q,),&Budget>(g,"Q.budget",false);
        r.bind::<&Arc<Budget>>(g,"budget.arc.loan",false);r.call::<(&Arc<Budget>,),&Budget>(g,"budget.arc.deref",false);
        r.traffic::<&Budget>(g,"return.Q return.OC",2,0);
        let g="experiment.budget";
        r.call::<(&E,),&Budget>(g,"OwnedCharged.budget",false);r.bind::<&Q>(g,"charge.loan",false);
        r.call::<(&Q,),&Budget>(g,"Q.budget",false);r.bind::<&Arc<Budget>>(g,"budget.arc.loan",false);
        r.call::<(&Arc<Budget>,),&Budget>(g,"budget.arc.deref",false);r.traffic::<&Budget>(g,"Q.return OC.return",2,0);
        let g="owned.budget";
        r.call::<(&OwnedBudget,),&Budget>(g,"OwnedBudget.budget",false);r.bind::<&Arc<Budget>>(g,"arc.loan",false);
        r.call::<(&Arc<Budget>,),&Budget>(g,"Arc.deref",false);r.traffic::<&Budget>(g,"return",2,0);
        let g="is_for";
        r.call::<(&Q,&Budget),bool>(g,"Q.is_for",false);r.call::<(&Q,),&Budget>(g,"Q.budget",false);
        r.bind::<&Arc<Budget>>(g,"arc.loan",false);r.call::<(&Arc<Budget>,),&Budget>(g,"Arc.deref",false);
        r.traffic::<&Budget>(g,"budget.return",2,0);r.bind::<*const Budget>(g,"left.coerce right.coerce",false);
        r.call::<(*const Budget,*const Budget),bool>(g,"ptr.eq",false);r.traffic::<bool>(g,"return",2,0);
        let g="plan.budget";
        r.call::<(&OriginalSourcePlan,),&Budget>(g,"plan.budget",false);r.bind::<&Root>(g,"inner.loan",false);
        r.call::<(&Root,),&OwnedCharged<Context>>(g,"Arc.deref",false);
        r.call::<(&OwnedCharged<Context>,),&Budget>(g,"OC.budget",false);r.bind::<&Q>(g,"charge.loan",false);
        r.call::<(&Q,),&Budget>(g,"Q.budget",false);r.bind::<&Arc<Budget>>(g,"budget.arc.loan",false);
        r.call::<(&Arc<Budget>,),&Budget>(g,"budget.arc.deref",false);r.traffic::<&Budget>(g,"Q.return OC.return plan.return",2,0);
        let g="configured";
        r.call::<(&Context,),&Configured>(g,"Context.deref",false);r.bind::<&OnceLock<V>>(g,"configured.loan",false);
        r.call::<(&OnceLock<V>,),Option<&V>>(g,"OnceLock.get",true);r.bind::<&str>(g,"expect.message",false);
        r.call::<(Option<&V>,&str),&V>(g,"Option.expect",false);r.branch::<Option<&V>>(g,"expect.match",true);
        r.bind::<&V>(g,"expect.Some",false);r.diverge(g,"expect.panic");r.call::<(&V,),&Configured>(g,"OC.payload",false);
        r.bind::<&Configured>(g,"payload.loan",false);r.traffic::<&Configured>(g,"payload.return deref.return",2,0);
        let g="root";
        r.call::<(&OriginalSourcePlan,),&Root>(g,"root.call",false);r.bind::<&Root>(g,"inner.loan Original.inner.loan OriginalContext.pattern.loan",false);
        r.call::<(&Root,),&OwnedCharged<Context>>(g,"Arc.deref",false);r.call::<(&OwnedCharged<Context>,),&Context>(g,"OC.payload",false);
        r.bind::<&Context>(g,"payload.loan",false);r.traffic::<&Context>(g,"payload.return",2,0);
        r.bind::<&Configuration>(g,"configuration.loan",false);r.branch::<&Configuration>(g,"match",false);r.traffic::<&Root>(g,"return",2,0);
        let g="raw";
        r.call::<(&OriginalSourcePlan,),&[u8]>(g,"raw_configuration.call",false);
        r.call::<(&OriginalSourcePlan,),&OwnedCharged<json::ImportedValue>>(g,"configuration.call",false);
        r.call::<(&Root,),&OwnedCharged<Context>>(g,"configuration.root.Arc.deref",false);
        r.call::<(&OwnedCharged<Context>,),&Context>(g,"configuration.OC.payload",false);
        r.bind::<&Context>(g,"configuration.payload.loan",false);r.traffic::<&Context>(g,"configuration.payload.return",2,0);
        r.bind::<&Configuration>(g,"configuration.loan",false);r.branch::<&Configuration>(g,"configuration.match",false);
        r.bind::<&OwnedCharged<json::ImportedValue>>(g,"configuration.Original.loan",false);r.diverge(g,"configuration.invariant.panic");
        r.bind::<&str>(g,"configuration.invariant.message",false);r.traffic::<&OwnedCharged<json::ImportedValue>>(g,"configuration.return",2,0);
        r.call::<(&OwnedCharged<json::ImportedValue>,),&json::ImportedValue>(g,"OC.payload",false);
        r.bind::<&json::ImportedValue>(g,"payload.loan",false);r.traffic::<&json::ImportedValue>(g,"payload.return",2,0);
        r.call::<(&json::ImportedValue,),&[u8]>(g,"ImportedValue.raw",false);
        r.bind::<&OwnedCharged<Vec<u8>>>(g,"raw.original.loan",false);r.call::<(&OwnedCharged<Vec<u8>>,),&Vec<u8>>(g,"raw.original.OC.payload",false);
        r.bind::<&Vec<u8>>(g,"raw.field.loan",false);r.bind::<&[u8]>(g,"raw.coerce",false);r.call::<(&Vec<u8>,),&[u8]>(g,"raw.Vec.deref",false);
        r.traffic::<&Vec<u8>>(g,"raw.original.payload.return",2,0);r.traffic::<&[u8]>(g,"raw.return raw_configuration.return",2,0);
        let g="floor";
        r.call::<(),Result<usize,O>>(g,"compiler_metadata_control_bytes metadata_control_bytes",true);
        r.call::<(),usize>(g,"size_of.Guard size_of.LockResult size_of.Q.loan size_of.Root.loan size_of.Result.u64.O size_of.Option.u64 size_of.u64",false);
        r.bind::<usize>(g,"bytes.initial three multiply.result",false);r.traffic::<usize>(g,"multiply.read",2,1);
        r.bind::<[usize;6]>(g,"array",false);r.call::<([usize;6],),std::array::IntoIter<usize,6>>(g,"IntoIterator.into_iter",false);
        r.bind::<std::array::IntoIter<usize,6>>(g,"iterator.binding",false);r.bind::<&mut std::array::IntoIter<usize,6>>(g,"final.iterator.loan",false);
        r.call::<(&mut std::array::IntoIter<usize,6>,),Option<usize>>(g,"final.next",true);
        r.bind::<Option<usize>>(g,"final.None",true);r.branch::<Option<usize>>(g,"final.match",true);
        r.bind::<Result<usize,O>>(g,"Ok.bytes",true);r.traffic::<Result<usize,O>>(g,"body.return wrapper.return",2,0);
        let g="floor.iteration";
        r.bind::<&mut std::array::IntoIter<usize,6>>(g,"iterator.loan",false);
        r.call::<(&mut std::array::IntoIter<usize,6>,),Option<usize>>(g,"next",true);
        r.bind::<Option<usize>>(g,"Some",true);r.branch::<Option<usize>>(g,"match ok_or.match",true);r.bind::<usize>(g,"n",false);
        r.call::<(usize,usize),Result<usize,O>>(g,"add",true);r.call::<(usize,usize),Option<usize>>(g,"checked_add",true);
        r.bind::<O>(g,"eager.Overflow",true);r.call::<(Option<usize>,O),Result<usize,O>>(g,"ok_or",true);
        r.bind::<Result<usize,O>>(g,"ok_or.Ok ok_or.Err",true);r.traffic::<O>(g,"ok_or.error.forward",1,0);
        r.traffic::<usize>(g,"ok_or.success.forward",1,0);r.question::<usize,O>(g,"question");
        r.traffic::<usize>(g,"bytes.assignment",1,1);r.traffic::<Result<usize,O>>(g,"add.return",2,0);
        let g="prepay";
        r.call::<(&OriginalSourcePlan,&Q,u64),Result<(),O>>(g,"t09_prepay_compiler_metadata t09_prepay_primitive_work",true);
        r.traffic::<(&OriginalSourcePlan,&Q,u64)>(g,"forward.arguments",1,0);
        r.traffic::<bool>(g,"identity.not.read",1,1);r.bind::<bool>(g,"identity.not floor.less burn.true accumulate.greater reset.false",false);
        r.branch::<bool>(g,"identity.if floor.if burned.if accumulate.limit.if",false);
        r.bind::<O>(g,"Counter Capacity eager.Burned Burned accumulate.limit.Work accumulate.overflow.Work",true);
        r.bind::<Result<(),O>>(g,"Counter.Err Capacity.Err Burned.Err accumulate.limit.Err accumulate.overflow.Err Ok",true);
        r.traffic::<Result<(),O>>(g,"Counter.return Capacity.return Burned.return accumulate.limit.return accumulate.overflow.return body.return wrapper.return",2,0);
        r.question::<usize,O>(g,"floor.question");r.traffic::<usize>(g,"floor.compare",2,1);
        r.call::<(&Root,),&OwnedCharged<Context>>(g,"root.Arc.deref",false);r.call::<(&OwnedCharged<Context>,),&Context>(g,"root.OC.payload",false);
        r.bind::<&Context>(g,"root.payload.loan",false);r.traffic::<&Context>(g,"root.payload.return",2,0);
        r.bind::<&Option<M>>(g,"ledger.loan",false);r.call::<(&Option<M>,),Option<&M>>(g,"Option.as_ref",true);
        r.branch::<&Option<M>>(g,"as_ref.match",false);r.bind::<&M>(g,"as_ref.project",false);
        r.bind::<Option<&M>>(g,"as_ref.Some as_ref.None",true);r.traffic::<Option<&M>>(g,"as_ref.return",2,0);
        r.call::<(Option<&M>,O),Result<&M,O>>(g,"ledger.ok_or",true);r.branch::<Option<&M>>(g,"ledger.ok_or.match",true);
        r.bind::<Result<&M,O>>(g,"ledger.ok_or.Ok ledger.ok_or.Err",true);r.question::<&M,O>(g,"ledger.question");
        r.call::<(&M,),Result<G,PoisonError<G>>>(g,"Mutex.lock",true);r.question::<G,O>(g,"lock.question");r.bind::<G>(g,"ledger.binding",false);
        r.bind::<&G>(g,"burned.guard.loan used.guard.loan accumulate.limit.guard.loan",false);
        r.call::<(&G,),&Ledger>(g,"burned.Deref used.Deref accumulate.limit.Deref",false);
        r.traffic::<bool>(g,"burned.read",1,0);r.bind::<&mut G>(g,"burn.guard.loan commit.guard.loan reset.guard.loan",false);
        r.call::<(&mut G,),&mut Ledger>(g,"burn.DerefMut commit.DerefMut reset.DerefMut",false);
        r.traffic::<bool>(g,"burn.write reset.write",1,1);r.traffic::<u64>(g,"used.read accumulate.limit.read accumulate.Some.transfer",1,0);
        r.call::<(u64,u64),Option<u64>>(g,"used.checked_add",true);r.branch::<Option<u64>>(g,"accumulate.match",true);
        r.bind::<u64>(g,"accumulate.next used.binding",false);r.traffic::<u64>(g,"accumulate.greater.operands",2,1);
        r.traffic::<u64>(g,"accumulate.Some.tail",2,0);r.traffic::<()>(g,"accumulate.None.transfer",0,0);
        r.traffic::<u64>(g,"used.write",1,1);r.bind::<()>(g,"unit",false);r.call::<(&mut G,),()>(g,"guard.drop.unlock",false);
        r.call::<(&mut PoisonError<G>,),()>("poison.endpoint","PoisonError.drop.guard.unlock",false);
        // Independently enumerated source calls, not counts recovered from the
        // descriptor. R1–R5 are distinct raw loans, not a single total*five.
        r.import("bridge","HB",1);r.import("bridge.guard","HB01.guard HB02.guard HB03.guard HB04.guard HB05.guard",1);
        r.import("root.budget","HB02.admission.budget HB03.admission.budget HB04.admission.budget HB05.admission.budget",1);
        r.import("experiment.budget","HB02.experiment.budget",1);
        r.import("owned.budget","HB03.owned.budget HC03.owned.budget.used HC03.owned.budget.peak",1);
        r.import("is_for","HB04.is_for HB05.is_for RS.identity.is_for RS.prepay.identity.is_for",1);
        r.import("raw","R1.raw R2.raw R3.raw R4.raw R5.raw",1);
        r.import("root","R1.root R2.root R3.root R4.root R5.root RS.prepay.root",1);
        r.import("configured","R1.root.configured R1.configuration.configured R2.root.configured R2.configuration.configured R3.root.configured R3.configuration.configured R4.root.configured R4.configuration.configured R5.root.configured R5.configuration.configured RS.prepay.root.configured",1);
        r.import("plan.budget","RS.identity.original.budget RS.total.original.budget RS.peak.original.budget RS.prepay.identity.budget",1);
        r.import("floor","RS.floor RS.prepay.floor",1);r.import("floor.iteration","RS.floor.add RS.prepay.floor.add",6);
        r.import("prepay","RS.prepay",1);r.import("poison.endpoint","RS.prepay.poison.endpoint",1);r
    }
    pub fn checked_original()->[u128;4] {
        let r=original();
        r.assert_tables(&["bridge","bridge.guard","root.budget","experiment.budget","owned.budget","is_for",
            "plan.budget","configured","root","raw","floor","floor.iteration","prepay","poison.endpoint"],
            HEADER_ORIGINAL_TABLES,HEADER_ORIGINAL_IMPORTS);
        r.total()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t09_original_independent_whole_inventory_endpoint_oracle() {
        let expected=independent::checked_original();
        let mut actual=[0u128;4];
        for &(_,table,n) in HEADER_ORIGINAL_IMPORTS {for s in HEADER_ORIGINAL_TABLES[table] {
            let mut v=[s.2[0] as u128,s.2[1] as u128,s.2[2] as u128,s.3 as u128];
            for c in &s.4[..s.5] {v[0]+=1;v[1]+=u128::from(c.4);v[2]+=2*c.2 as u128;v[3]+=c.2 as u128;}
            for j in 0..4 {actual[j]+=n as u128*v[j];}
        }}
        assert_eq!(actual,expected);
    }
    #[test]
    fn t09_original_literal_occurrence_oracle() {
        // Independent source recorder, not expected data derived from table iteration.
        let bridge = include_str!("../stage_t_header.rs");
        let body = bridge.split("pub(crate) fn build_stage_t_header").nth(1).unwrap();
        let ordered = ["!Arc::ptr_eq", "!std::ptr::eq(admission.root.budget(), experiment.budget())",
            "!std::ptr::eq(admission.root.budget(), budget.budget())", "!manifest_charge.is_for",
            "!collection_charge.is_for", "stage_t_header("];
        let mut tail = body;
        for needle in ordered { tail = &tail[tail.find(needle).unwrap()+needle.len()..]; }
        assert_eq!(body.matches("return Err(Error::Binding)").count(),5);
        assert!(!body.contains('?'));
        let source = include_str!("../../original_source.rs");
        let raw = source.split("pub fn raw_configuration").nth(1).unwrap().split("pub fn same_origin").next().unwrap();
        assert!(raw.contains("self.configuration().payload().raw()"));
        let root = source.split("fn root(&self)").nth(1).unwrap().split("pub fn raw_configuration").next().unwrap();
        assert_eq!(root.matches(".configuration").count(),2);
        assert!(source.contains("self.configured.get().expect(\"private configured plan invariant\").payload()"));
        assert!(source.contains("max_nodes: 65536,"));
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().filter(|x|x.1==9).count(),5);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.len(),50);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().map(|x|x.2).sum::<usize>(),60);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().filter(|x|x.1==2).count(),4);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().filter(|x|x.1==3).count(),1);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().filter(|x|x.1==4).count(),3);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().filter(|x|x.1==5).count(),4);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().filter(|x|x.1==6).count(),4);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().filter(|x|x.1==8).count(),6);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().filter(|x|x.1==7).count(),11);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().filter(|x|x.1==10).count(),2);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().filter(|x|x.1==11).map(|x|x.2).sum::<usize>(),12);
    }
    #[test]
    fn t09_original_abi_capacity_oracle() {
        assert_eq!(HEADER_ORIGINAL_ABI[0],[size_of::<Args>(),align_of::<Args>()]);
        let nominal = size_of::<G>() as u128 + size_of::<Result<G,PoisonError<G>>>() as u128
            + size_of::<&Q>() as u128 + size_of::<&Root>() as u128
            + size_of::<Result<u64,O>>() as u128 + size_of::<Option<u64>>() as u128
            + 3 * size_of::<u64>() as u128;
        assert_eq!(HEADER_ORIGINAL_CAPACITY as u128,nominal);
        let args = size_of::<&SourceAdmission>() + size_of::<&FundedRequestSource>() + size_of::<&E>() + size_of::<&OwnedBudget>()
            + 2*size_of::<usize>() + 3*size_of::<Id>() + 2*size_of::<Q>();
        assert!(size_of::<Args>() >= args);
        assert_eq!(HEADER_ORIGINAL_ABI[9],abi::<Result<G,PoisonError<G>>>());
    }
    #[test]
    fn t09_original_identity_oracle() {
        let mut identities = std::collections::BTreeSet::new();
        for &(instance,table,n) in HEADER_ORIGINAL_IMPORTS {
            for iteration in 0..n { for site in HEADER_ORIGINAL_TABLES[table] {
                assert!(identities.insert((instance,iteration,site.0)));
                for c in &site.4[..site.5] { assert!(c.1.is_power_of_two()); assert!(c.3.is_power_of_two()); }
            }}
        }
        // These dependencies are backing allowances, never descriptor imports.
        assert!(!HEADER_ORIGINAL_IMPORTS.iter().any(|x|x.0.contains("PrimitiveAttempt")));
    }
    #[test]
    fn t09_original_frozen_bridge_oracle() {
        fn tokens(s:&str)->String {s.chars().filter(|c|!c.is_whitespace()).collect()}
        let source=include_str!("../stage_t_header.rs");
        let body=source.split("pub(crate) fn build_stage_t_header").nth(1).unwrap().split_once('{').unwrap().1;
        let expected=r#"
            if !Arc::ptr_eq(&admission.root, &source.original.inner) { return Err(Error::Binding); }
            if !std::ptr::eq(admission.root.budget(), experiment.budget()) { return Err(Error::Binding); }
            if !std::ptr::eq(admission.root.budget(), budget.budget()) { return Err(Error::Binding); }
            if !manifest_charge.is_for(admission.root.budget()) { return Err(Error::Binding); }
            if !collection_charge.is_for(admission.root.budget()) { return Err(Error::Binding); }
            stage_t_header(&source.original, experiment, budget, rows, outputs,
                session, identity, composition, manifest_charge, collection_charge,)
        }"#;
        assert_eq!(tokens(body),tokens(expected));
        let owner=include_str!("../../original_source.rs");
        // Literal transcribed from this writer's PRE-cut read of
        // original_source.rs:1165–1179 (before the first specialization patch).
        // This is observed working-tree provenance, NOT a claimed Git revision.
        let floor=owner.split("fn metadata_control_bytes()").nth(1).unwrap()
            .split("\n}\n").next().unwrap();
        assert_eq!(tokens(&format!("fn metadata_control_bytes(){floor}\n}}")),tokens(r#"
            fn metadata_control_bytes() -> Result<usize, Error> {
                type Guard<'a> = std::sync::MutexGuard<'a, Ledger>;
                let mut bytes = size_of::<Guard<'_>>();
                for n in [
                    size_of::<Result<Guard<'_>, std::sync::PoisonError<Guard<'_>>>>(),
                    size_of::<&OwnedExternalCharge>(),
                    size_of::<&Arc<OwnedCharged<Context>>>(),
                    size_of::<Result<u64, Error>>(),
                    size_of::<Option<u64>>(),
                    3 * size_of::<u64>(),
                ] { bytes = add(bytes, n)?; }
                Ok(bytes)
            }
        "#));
        let prepay=owner.split("macro_rules! prepay_primitive_item {").nth(1).unwrap().split("impl OriginalSourcePlan").next().unwrap();
        assert_eq!(prepay.matches(".root()").count(),1);
        assert!(prepay.contains("let $used = $accumulate!($ledger, $visits)"));
        assert_eq!(prepay.matches("$ledger.burned = false").count(),1);
        assert!(!prepay.contains("PrimitiveAttempt"));
    }

    fn tokens(s:&str)->String {s.chars().filter(|c|!c.is_whitespace()).collect()}
    fn primitive_expansion(exact:bool)->String {
        let owner=include_str!("../../original_source.rs");
        let item=owner.split("macro_rules! prepay_primitive_item {").nth(1).unwrap()
            .split_once("=> {").unwrap().1.split("\n    };\n").next().unwrap();
        let accumulation=if exact {"prepay_accumulate_t09"}else{"prepay_accumulate_legacy"};
        let selector=owner.split(&format!("macro_rules! {accumulation} {{")).nth(1).unwrap()
            .split_once("=> {").unwrap().1.split("\n    };\n").next().unwrap();
        item.replace("$(#[$attr])*", "")
            .replace("$accumulate!($ledger, $visits)",selector)
            .replace("$poison!()",if exact {"t09_poison"}else{"|_| Error::Burned"})
            .replace("$name",if exact {"t09_prepay_primitive_work"}else{"prepay_primitive_work"})
            .replace("$this","self").replace("$controller","controller").replace("$visits","visits")
            .replace("$ledger","ledger").replace("$used","used")
    }
    #[test]
    fn t09_original_legacy_whole_item_expansion_oracle() {
        let expected=r#"
            pub(crate) fn prepay_primitive_work(&self, controller: &OwnedExternalCharge, visits: u64,) -> Result<(), Error> {
                if !controller.is_for(self.budget()) { return Err(Error::Counter); }
                if controller.payload_bytes() < Self::compiler_metadata_control_bytes()? { return Err(Error::Capacity); }
                let mut ledger = self.root().payload().ledger.as_ref().ok_or(Error::Burned)?.lock().map_err(|_| Error::Burned)?;
                if ledger.burned { return Err(Error::Burned); }
                ledger.burned = true;
                let used = ledger.used.checked_add(visits).filter(|used| *used <= ledger.limit).ok_or(Error::Work)?;
                ledger.used = used; ledger.burned = false; Ok(())
            }
        "#;
        assert_eq!(tokens(&primitive_expansion(false)),tokens(expected));
        // Type-check receiver/local hygiene without calling either method.
        fn method<F>(_:&F) where F:Fn(&OriginalSourcePlan,&Q,u64)->Result<(),O> {}
        method(&OriginalSourcePlan::prepay_primitive_work);
        method(&OriginalSourcePlan::t09_prepay_primitive_work);
        method(&OriginalSourcePlan::prepay_compiler_metadata);
        method(&OriginalSourcePlan::t09_prepay_compiler_metadata);
        let owner=include_str!("../../original_source.rs");
        let wrapper=owner.split("macro_rules! prepay_metadata_item {").nth(1).unwrap()
            .split_once("=> {").unwrap().1.split("\n    };\n").next().unwrap();
        let expanded=wrapper.replace("$(#[$attr])*", "").replace("$name","prepay_compiler_metadata")
            .replace("$target","prepay_primitive_work").replace("$this","self")
            .replace("$controller","controller").replace("$visits","visits");
        assert_eq!(tokens(&expanded),tokens("pub(crate) fn prepay_compiler_metadata(&self, controller: &OwnedExternalCharge, visits: u64,) -> Result<(), Error> { self.prepay_primitive_work(controller, visits) }"));
    }
    #[test]
    fn t09_original_explicit_accumulation_source_and_arithmetic_oracle() {
        let expanded=primitive_expansion(true);
        let expected=r#"
            pub(crate) fn t09_prepay_primitive_work(&self, controller: &OwnedExternalCharge, visits: u64,) -> Result<(), Error> {
                if !controller.is_for(self.budget()) { return Err(Error::Counter); }
                if controller.payload_bytes() < Self::compiler_metadata_control_bytes()? { return Err(Error::Capacity); }
                let mut ledger = self.root().payload().ledger.as_ref().ok_or(Error::Burned)?.lock().map_err(t09_poison)?;
                if ledger.burned { return Err(Error::Burned); }
                ledger.burned = true;
                let used = match ledger.used.checked_add(visits) {
                    Some(next) => { if next > ledger.limit { return Err(Error::Work); } next }
                    None => return Err(Error::Work),
                };
                ledger.used = used; ledger.burned = false; Ok(())
            }
        "#;
        assert_eq!(tokens(&expanded),tokens(expected));
        assert!(!expanded.contains(".filter("));
        assert_eq!(expanded.matches("ledger.limit").count(),1);
        // Independent arithmetic model only. Neither operational method runs.
        for (used,visits,limit,accepted) in [(0,0,0,true),(4,2,7,true),(4,3,7,true),
            (4,4,7,false),(u64::MAX,0,u64::MAX,true),(u64::MAX,1,u64::MAX,false),
            (0,u64::MAX,u64::MAX,true),(1,u64::MAX,u64::MAX,false)] {
            let wide=used as u128+visits as u128;
            let mathematical=wide<=u64::MAX as u128 && wide<=limit as u128;
            assert_eq!(mathematical,accepted);
            let model=match used.checked_add(visits) {Some(next)=>if next>limit {None}else{Some(next)},None=>None};
            assert_eq!(model.is_some(),accepted);
            let (final_used,burned)=match model {Some(next)=>(next,false),None=>(used,true)};
            assert_eq!(burned,!accepted);
            if !accepted {assert_eq!(final_used,used);}
        }
        let changed=PREPAY.iter().filter(|s|s.0.starts_with("accumulate.")).map(|s|(s.0,s.1)).collect::<Vec<_>>();
        assert_eq!(changed,vec![
            ("accumulate.match","H"),("accumulate.Some.transfer","traffic"),("accumulate.next","B"),
            ("accumulate.limit.guard.loan","B"),("accumulate.limit.Deref","C"),("accumulate.limit.read","traffic"),
            ("accumulate.greater.operands","traffic"),("accumulate.greater","B"),("accumulate.limit.if","H"),
            ("accumulate.limit.Work","B"),("accumulate.limit.Err","B"),("accumulate.limit.return","traffic"),
            ("accumulate.Some.tail","traffic"),("accumulate.None.transfer","traffic"),("accumulate.overflow.Work","B"),
            ("accumulate.overflow.Err","B"),("accumulate.overflow.return","traffic")]);
        assert!(!PREPAY.iter().any(|s|s.0.contains("filter")||s.0=="used.question"||s.0=="used.ok_or"));
        assert_eq!(PREPAY.iter().filter(|s|s.0=="guard.drop.unlock").count(),1);
        assert_eq!(PREPAY[0].0,"t09_prepay_compiler_metadata");
        assert_eq!(PREPAY[1].0,"t09_prepay_primitive_work");
    }
    #[test]
    fn t09_original_exact_poison_layout_noninvoking_oracle() {
        // Separately written whole-type recorder; same item, no mapper call.
        const fn record<F:FnOnce(PoisonError<G>)->O>(_:&F)->[[usize;2];17] {
            [abi::<F>(),abi::<&F>(),abi::<&mut F>(),abi::<(Result<G,PoisonError<G>>,F)>(),
                abi::<(F,(PoisonError<G>,))>(),abi::<(PoisonError<G>,)>(),abi::<O>(),
                abi::<Result<G,PoisonError<G>>>(),abi::<Result<G,O>>(),abi::<()>(),abi::<()>(),
                abi::<&mut (Result<G,PoisonError<G>>,F)>(),abi::<&mut (F,(PoisonError<G>,))>(),
                abi::<&mut (PoisonError<G>,)>(),abi::<&mut O>(),abi::<()>(),abi::<()>()]
        }
        const EXPECTED:[[usize;2];17]=record(&super::super::super::t09_poison::<PoisonError<G>>);
        assert_eq!(HEADER_ORIGINAL_POISON,EXPECTED);
        assert_eq!(HEADER_ORIGINAL_IMPORTS.iter().filter(|x|x.0=="RS.prepay.poison.endpoint").count(),1);
    }
}
