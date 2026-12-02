//! Independent literal target-layout oracle. No production row/math reuse.
//! ABI decimals intentionally unpinned until the parent's ordinary native run.
use super::bounded_model_capacity as candidate;
use crate::{original_source as original, plan_input::json};
use crate::replicated_decoder::{sdk, source_policy, Error as D, ExecutionPolicy as Execution,
    RangePolicy, WeightMode as Weight};
use pllm_garble::shared_allocation::{Budget, OwnedBudget, OwnedCharged, OwnedExternalCharge, Error as N};
use pllm_models::{DecoderWorkload as Work, SourceScalarSummary as Sum,
    SourceScalarSummaryError as SumErr, DecoderExpansionBudget as Expansion, ConfigLowererLimits as Factory};
use std::{array::IntoIter, convert::Infallible, mem::size_of, ops::{ControlFlow, Range, RangeInclusive}};

type O = original::Error;
type PV = OwnedCharged<json::ImportedValue>;
type P = &'static PV;
type IP = &'static json::ImportedValue;
type J = &'static serde_json::Value;
type JM = &'static serde_json::Map<String, serde_json::Value>;
type S = &'static str;
type Bytes = &'static [u8];
type OP = Option<P>;
type OJ = Option<J>;
type OS = Option<S>;
type OU = Option<u64>;
type OU32 = Option<u32>;
type OU128 = Option<u128>;
type OJM = Option<JM>;
type Pol = source_policy::ServerSourcePolicy<'static>;
type PolRef = &'static Pol;
type Prepared = original::PrivatePreparedConfiguration;
type PreparedRef = &'static Prepared;
type Lim = original::Limits;
type Storage = sdk::SourceStorage;
type StorageErr = sdk::SourceStorageError;
type Conv = std::num::TryFromIntError;
type SumRef = &'static Sum;
type RA = RangeInclusive<u32>;
type RO = RangeInclusive<u64>;
type RI = Range<u64>;
type Hc = original::EarlyRequestCover;
type EarlyQ = original::EarlyRequestQuote<'static>;
type EarlyR = original::EarlyRequestResources;
type Fq = original::FundedRequestSource;
type B = original::ByteIngressPhase;
type Admission = original::SourceAdmission;
type Req = pllm_models::source_work::RequestSourceLimits;
type Parts = (original::OriginalSourcePlan, PV, Lim);

pub(super) use append_cut::record_append_retain;

fn sum(values: &[usize]) -> usize {
    values.iter().try_fold(0usize, |n, value| n.checked_add(*value)).unwrap()
}
fn product(n: usize, m: usize) -> usize { n.checked_mul(m).unwrap() }
fn a<T>() -> usize { product(2, size_of::<T>()) }
fn v<T>() -> usize { product(4, size_of::<T>()) }
fn e<T, X>() -> usize {
    product(4, sum(&[size_of::<T>(), size_of::<Option<T>>(), size_of::<Result<T, X>>(),
        size_of::<ControlFlow<Result<Infallible, X>, T>>(), size_of::<Result<Infallible, X>>()] ))
}
#[derive(Default, Debug)]
struct Inventory { bytes: usize, largest: usize, positive_rows: Vec<usize> }
impl Inventory {
    fn nominal<T>(&mut self) { self.largest = self.largest.max(size_of::<T>()); }
    fn add(&mut self, bytes: usize) {
        self.bytes = self.bytes.checked_add(bytes).unwrap();
        if bytes > 0 { self.positive_rows.push(bytes); }
    }
    fn args<T>(&mut self, n: usize) { self.add(product(n, a::<T>())); self.nominal::<T>(); }
    fn value<T>(&mut self, n: usize) { self.add(product(n, v::<T>())); self.nominal::<T>(); }
    fn call<A, T>(&mut self, n: usize) { self.args::<A>(n); self.value::<T>(n); }
    fn endpoint<T, X>(&mut self, n: usize) {
        self.add(product(n, e::<T, X>()));
        self.nominal::<T>(); self.nominal::<Option<T>>(); self.nominal::<Result<T, X>>();
        self.nominal::<ControlFlow<Result<Infallible, X>, T>>();
        self.nominal::<Result<Infallible, X>>(); self.nominal::<X>();
    }
    fn assert_no_row_omission(&self, production_bytes: usize) {
        for &row in &self.positive_rows {
            assert_ne!(self.bytes.checked_sub(row).unwrap(), production_bytes,
                "omitting independently enumerated positive row must fail owner equality");
        }
    }
}
macro_rules! args {
    ($i:ident; $($n:expr => $t:ty),* $(,)?) => { $( $i.args::<$t>($n); )* };
}
macro_rules! values {
    ($i:ident; $($n:expr => $t:ty),* $(,)?) => { $( $i.value::<$t>($n); )* };
}
macro_rules! endpoints {
    ($i:ident; $($n:expr => ($t:ty, $x:ty)),* $(,)?) => { $( $i.endpoint::<$t, $x>($n); )* };
}

// Independent Appendix A.8 source-site matrices, not production subtotal tables.
const BORROWED: [[usize; 10]; 7] = [
    [0,0,0,0,0,0,0,0,0,0], [4,3,1,1,0,0,0,0,0,0], [0,0,0,0,0,0,0,0,0,0],
    [0,2,0,0,0,2,1,0,0,0], [2,2,1,1,0,1,20,3,7,4],
    [0,3,2,1,1,1,0,0,0,0], [0,0,0,0,0,0,0,0,0,0],
];
const GUARDS: [[usize; 7]; 7] = [
    [0,0,0,0,0,0,0], [1,0,2,1,1,0,0], [0,0,1,0,0,0,0], [0,0,0,0,1,0,0],
    [6,2,1,1,1,7,1], [13,0,1,9,3,0,0], [3,0,1,3,0,0,0],
];

fn policy_oracle() -> (Inventory, Inventory) {
    let mut c = Inventory::default();
    for row in BORROWED {
        c.call::<(P,), &'static Budget>(row[0]); c.call::<(P,), IP>(row[1]);
        c.call::<(IP,), Bytes>(row[2]); c.call::<(Bytes,), usize>(row[3]);
        c.call::<(Bytes,), bool>(row[4]); c.call::<(IP,), J>(row[5]);
        c.call::<(J, S), J>(row[6]); c.call::<(J, S), OJ>(row[7]);
        c.call::<(J,), OS>(row[8]); c.call::<(J,), OU>(row[9]);
    }
    c.call::<(IP,), json::Resources>(2);
    values!(c; 2 => json::Work, 2 => u128);
    c.call::<(usize,), u128>(1); c.args::<(J,)>(1); c.call::<(JM,), usize>(1);
    c.call::<(PreparedRef,), P>(1);
    for row in GUARDS {
        c.call::<(bool,bool), bool>(row[0]); // OR
        c.call::<(bool,bool), bool>(row[1]); // AND
        c.call::<(bool,), bool>(row[2]);
        c.call::<(u64,u64), bool>(row[3]); c.call::<(usize,usize), bool>(row[4]);
        c.call::<(&'static OS,&'static OS), bool>(row[5]);
        c.call::<(&'static OU,&'static OU), bool>(row[6]);
    }
    c.call::<(&'static Storage,&'static Storage), bool>(2);
    c.call::<(&'static Weight,&'static Weight), bool>(1);
    c.call::<(&'static RangePolicy,&'static RangePolicy), bool>(1);
    c.call::<(*const Budget,*const Budget), bool>(3); c.call::<(*const PV,*const PV), bool>(1);
    c.call::<(SumRef,), u64>(4); c.call::<(SumRef,), u64>(1);
    c.call::<(u64,u64), u64>(2); c.call::<(u32,), u64>(2);
    c.call::<(), Execution>(2); c.call::<(u64,), u128>(1);

    // Range construction, separate IntoIterator result, next, Option matches.
    values!(c; 1 => (u32,u32), 1 => RA, 2 => (u64,u64), 1 => RO, 2 => RI);
    c.call::<(&'static RA,&'static u32), bool>(1);
    c.call::<(&'static RO,&'static u64), bool>(1);
    args!(c; 1 => (RI,), 1 => (OU,), 2 => (OP,), 1 => (OJ,));
    c.call::<(&'static mut RI,), OU>(1);
    values!(c; 2 => P, 1 => J);

    // Eight independent receiver/capture/call rows. These locally reconstructed
    // tuples deliberately do not import production capture aliases.
    args!(c; 1 => (OU128, (&'static u128,)), 1 => (u128,&'static u128));
    values!(c; 1 => (&'static u128,), 2 => OU128);
    args!(c; 1 => (OU128, (&'static P,)), 1 => (u128,&'static P));
    values!(c; 1 => (&'static P,), 1 => OU128);
    args!(c; 1 => (OU128,()), 1 => (u128,)); values!(c; 1 => (), 1 => OU);
    args!(c; 1 => (OJ,OU,()), 1 => (J,)); values!(c; 1 => (), 2 => OU);
    args!(c; 1 => (OU,()), 1 => (u64,)); values!(c; 1 => (), 1 => OU32);
    args!(c; 1 => (OU,())); values!(c; 1 => (), 1 => bool); c.call::<(u64,),bool>(1);
    args!(c; 1 => (OP,())); values!(c; 1 => (), 1 => OJ); c.call::<(P,),J>(1);
    args!(c; 1 => (OJ,())); values!(c; 1 => (), 1 => bool); c.call::<(J,),bool>(1);
    c.call::<(&'static OJ,),bool>(1);
    args!(c; 1 => (Result<u64,Conv>,), 1 => (Result<u32,Conv>,));
    values!(c; 2 => OU, 7 => OS, 1 => Weight, 1 => RangePolicy, 2 => Storage);

    // Checked arithmetic + intermediate Options + all eleven ok_or receivers.
    args!(c; 6 => (u64,u64), 4 => (u128,u128), 1 => (u128,), 1 => (u64,));
    values!(c; 1 => OU, 3 => OU128, 1 => OU128);
    args!(c; 8 => (OU,D), 1 => (OU128,D), 1 => (OU32,D), 1 => (OJM,D));

    args!(c;
        1 => (P,P,OP,Work), 1 => (PreparedRef,u64), 1 => (P,P,OP,Work,u64),
        1 => (u128,u64), 1 => (P,P,OJ,Work), 1 => (PolRef,P,Work),
        1 => (u64,u64,P,Work,Weight,Execution), 2 => (J,Work), 2 => (SumErr,),
        2 => (Result<Sum,SumErr>,()), 1 => (Result<Storage,StorageErr>,()),
        1 => (Result<(),O>,())
    );
    values!(c; 4 => (), 1 => (P,u64), 1 => (u128,u64), 1 => (u64,u64),
        1 => (Lim,u64,OJ), 1 => (J,J,Storage,u32,Pol,Execution,OJ),
        1 => (J,u64,u64,Work,Sum,OU,Lim,Expansion,Factory));
    for n in [1,5,4,2,10,7,1] { c.value::<D>(n); }

    let mut p = Inventory::default();
    endpoints!(p; 2 => (Pol,D), 1 => ((Lim,Storage),D), 2 => (Sum,D),
        10 => (u64,D), 1 => (u128,D), 1 => (u32,D),
        1 => (u64,Conv), 1 => (u32,Conv), 1 => (JM,D));
    // Nominal closure of inherited outer policy/selector boundaries; bytes zero.
    args!(c; 0 => (P,PreparedRef,OP,Work), 0 => (J,), 0 => (StorageErr,), 0 => (O,));
    endpoints!(c; 0 => ((Lim,Storage),D), 0 => (Lim,D), 0 => (Sum,SumErr),
        0 => ((),O), 0 => ((),D), 0 => (Storage,StorageErr), 0 => (Storage,D));
    c.largest = c.largest.max(p.largest).max(sdk_oracle().largest);
    (p,c)
}

fn sdk_oracle() -> Inventory {
    let mut i = Inventory::default();
    args!(i; 4 => (J,S), 3 => (J,S), 3 => (J,), 1 => (J,),
        3 => (&'static OJ,), 1 => (OU,()), 3 => (&'static OS,&'static OS),
        5 => (bool,bool), 1 => (bool,), 1 => (OJ,), 1 => (u64,),
        1 => (&'static RO,&'static u64));
    values!(i; 4 => OJ, 4 => J, 6 => OS, 1 => OU, 15 => bool, 1 => (u64,u64), 1 => RO);
    i.nominal::<S>(); i.nominal::<u64>(); i.nominal::<()>();
    i
}

fn caller_arguments_oracle() -> Inventory {
    let mut i = Inventory::default();
    args!(i;
        1 => (Bytes,Bytes,&'static OwnedBudget,&'static Admission,B,&'static OwnedExternalCharge,&'static mut Option<Hc>),
        2 => (&'static B,&'static Admission,&'static OwnedExternalCharge),
        2 => (&'static OwnedBudget,usize),
        1 => (&'static mut B,&'static Admission,&'static OwnedBudget,&'static OwnedExternalCharge,Bytes,OwnedExternalCharge),
        1 => (B,&'static Admission,&'static OwnedBudget,&'static OwnedExternalCharge,Bytes,OwnedExternalCharge),
        1 => (PreparedRef,), 1 => (P,PreparedRef,OP,Work),
        1 => (J,), 1 => (StorageErr,), 1 => (u64,),
        1 => (&'static Admission,PreparedRef,Lim,Req),
        1 => (&'static Admission,PreparedRef,&'static mut OwnedExternalCharge),
        1 => (&'static mut Option<Hc>,),
        1 => (&'static Admission,Prepared,OwnedExternalCharge,Lim,Req,&'static mut Hc),
        1 => (&'static mut EarlyQ,), 1 => (usize,usize,usize), 1 => (&'static Budget,usize),
        1 => (EarlyQ,), 1 => (Fq,),
        1 => (&'static mut Admission,OwnedExternalCharge,&'static OwnedExternalCharge),
        1 => (Parts,OwnedExternalCharge,OwnedBudget),
        2 => (O,), 13 => (O,), 9 => (N,), 4 => (Conv,)
    );
    i
}
fn caller_endpoints_oracle() -> Inventory {
    let mut i = Inventory::default();
    endpoints!(i;
        3 => (usize,O), 3 => (usize,D), 2 => (OwnedExternalCharge,N),
        4 => (OwnedExternalCharge,D), // two extra + two JSON working maps
        1 => (PV,O), 1 => (PV,D), 1 => (Prepared,O), 1 => (Prepared,D),
        1 => (Work,D), 1 => ((Lim,Storage),D), 1 => (Storage,StorageErr), 1 => (Storage,D),
        1 => (Req,D), 1 => (Hc,O), 1 => (Hc,D), 1 => (&'static mut Hc,D),
        1 => (EarlyQ,O), 1 => (EarlyQ,D), 1 => (EarlyR,O), 1 => (EarlyR,D),
        1 => ((),N), 1 => ((),D), 1 => (Fq,O), 1 => (Fq,D),
        1 => (original::OriginalSourcePlan,D), 1 => (B,O), 1 => (B,D),
        1 => (Parts,D), 1 => (super::GeometryOwner,D),
        2 => (u64,Conv), 2 => (u64,D), // caller row/output
        2 => (u64,Conv), 2 => (u64,D), // per-record / total request
        2 => (Sum,SumErr), 1 => (Lim,D), 1 => (usize,O), 1 => ((),O), 1 => ((),D)
    );
    i
}
fn prefix_oracle() -> Inventory {
    let mut i = Inventory::default();
    endpoints!(i; 1 => (OwnedBudget,N), 1 => (OwnedBudget,D),
        3 => (OwnedExternalCharge,N), 3 => (OwnedExternalCharge,D),
        1 => (Admission,O), 1 => (Admission,D), 2 => (usize,O), 2 => (usize,D));
    i
}
fn folds_oracle() -> Inventory {
    let mut i = Inventory::default();
    values!(i; 1 => [Option<usize>;9], 1 => IntoIter<Option<usize>,9>,
        1 => [usize;26], 1 => IntoIter<usize,26>, 2 => [usize;5], 2 => IntoIter<usize,5>);
    args!(i; 1 => (usize,Option<usize>), 1 => (usize,usize), 2 => (usize,usize));
    // Initial and loop-carried ORIGINAL arithmetic, distinct from function
    // return in caller endpoints and the mapped D boundary here.
    endpoints!(i; 10 => (usize,D), 2 => (usize,O), 1 => (usize,D));
    i
}
fn locals_oracle() -> Inventory {
    let mut i = Inventory::default();
    values!(i; 1 => Option<Hc>, 1 => Work, 1 => Lim, 1 => Req,
        1 => original::Resources, 1 => Storage, 1 => D, 1 => O, 1 => N, 1 => StorageErr);
    // Spell actual local counts instead of the production A/V grouping.
    i.add(product(8,size_of::<usize>())); i.nominal::<usize>();
    i.add(product(4,size_of::<u64>())); i.nominal::<u64>();
    i.add(product(4,size_of::<bool>())); i.nominal::<bool>();
    i.add(product(2,size_of::<&Admission>())); i.nominal::<&Admission>();
    i.add(product(2,size_of::<&OwnedExternalCharge>())); i.nominal::<&OwnedExternalCharge>();
    i
}

type ModelQ = pllm_models::ConfigLowererQuote<'static>;
type ModelW = pllm_models::source_work::SourceWorkQuote;
type Boot = pllm_models::source_work::SourceWorkBootstrap;
type ReqWork = pllm_models::source_work::RequestSourceWork;
type Input = pllm_models::source_work::SourceInputLimits;
type BW = pllm_models::BoundedSourceWorkError;
type BR = pllm_models::SourceQuoteRefusal;
type Frames = &'static mut [pllm_types::bounded_canonical::borrowed::NativeFrame<'static>];

fn interface_oracle() -> Inventory {
    let mut i = Inventory::default();
    // Four bootstrap, two plain quote, two request quote lexical maps. Models'
    // raw ENTRY bytes are never charged here; zero-site raw endpoints close U.
    i.args::<(BW,)>(4); i.endpoint::<Boot,O>(4);
    i.args::<(BW,)>(2); i.endpoint::<(ModelQ,ModelW),O>(2);
    i.args::<(BW,)>(2); i.endpoint::<(ModelQ,ModelW,ReqWork),O>(2);
    i.args::<(Result<Boot,BW>,())>(4);
    i.args::<(Result<(ModelQ,ModelW),BW>,())>(2);
    i.args::<(Result<(ModelQ,ModelW,ReqWork),BW>,())>(2);
    values!(i; 8 => O, 8 => ());
    endpoints!(i; 0 => (Boot,BW), 0 => ((ModelQ,ModelW),BW),
        0 => ((ModelQ,ModelW,ReqWork),BW), 0 => (ModelQ,BR), 0 => (ModelQ,BW));
    args!(i; 0 => (Input,Factory), 0 => (J,Work,Expansion,Factory,Input,Frames),
        0 => (J,Work,Expansion,Factory,Input,Frames,Req),
        0 => (J,Work,Expansion,Factory), 0 => (BR,));
    i
}

fn model_dependency_contract() -> (usize,usize) {
    let bytes = sum(&[
        pllm_models::SOURCE_BUDGET_QUOTE_CONTROL_BYTES,
        pllm_models::SOURCE_MAPPING_QUOTE_CONTROL_BYTES,
        pllm_models::SOURCE_WORK_QUOTE_CONTROL_BYTES,
        pllm_models::owned_backing::SOURCE_BACKING_QUOTE_CONTROL_BYTES,
    ]);
    let largest = [
        pllm_models::SOURCE_BUDGET_QUOTE_LAYOUT_MAX,
        pllm_models::SOURCE_MAPPING_QUOTE_LAYOUT_MAX,
        pllm_models::SOURCE_WORK_QUOTE_LAYOUT_MAX,
        pllm_models::owned_backing::SOURCE_BACKING_QUOTE_LAYOUT_MAX,
    ].into_iter().max().unwrap();
    assert_eq!(bytes,pllm_models::MODELS_QUOTE_CONTROL_BYTES);
    assert_eq!(largest,pllm_models::MODELS_QUOTE_LAYOUT_MAX);
    (bytes,largest)
}

fn early_nominals(interface: usize, model_max: usize) -> [usize;4] {
    let old_query = original::INHERITED_QUERY_NOMINAL_FOR_BOUNDED_TEST;
    let old_body = original::INHERITED_BODY_NOMINAL_FOR_BOUNDED_TEST;
    let old_reserve = original::INHERITED_RESERVE_NOMINAL_FOR_BOUNDED_TEST;
    let query = old_query.max(interface).max(model_max);
    let body = old_body.max(query).max(interface).max(model_max);
    let reserve = old_reserve.max(query);
    let mut expose = Inventory::default(); expose.endpoint::<EarlyR,O>(0);
    [query,body,reserve,body.max(expose.largest)]
}
fn early_lines() -> [usize;4] {
    let query = sum(&[10,25,19,89,58,61,46,29,24,4,30,8,1,1]);
    [sum(&[query,10,4,3,11,4]),
        sum(&[product(2,query),21,5,5,4,4,4,4,3,11,10,8,6,65,23,12,61,46,29,24,4,30,
            30,29,12,5,52,17,16,13,4]),
        sum(&[9,4,3,11,12,4,4,5,5]), sum(&[9,11,4])]
}
fn early_fee(lines: usize, nominal: usize) -> u64 {
    let lanes = u64::try_from(lines).unwrap().checked_mul(272).unwrap();
    // Independently expand K + V + P, never production FixedControl/cover.
    let k = lanes.checked_mul(16).unwrap();
    let v = lanes.checked_mul(384).unwrap();
    let p = lanes.checked_mul(192).unwrap().checked_mul(u64::try_from(nominal).unwrap()).unwrap();
    k.checked_add(v).unwrap().checked_add(p).unwrap()
}

#[derive(Debug)]
struct AbiRecord { u: usize, control_bytes: usize, g_work: u64 }

#[test]
fn bounded_model_capacity_independent_abi_union() {
    let args = caller_arguments_oracle(); let endpoints = caller_endpoints_oracle();
    let prefix = prefix_oracle(); let folds = folds_oracle(); let locals = locals_oracle();
    let sdk_expected = sdk_oracle(); let (policy_endpoints,policy) = policy_oracle();
    let interface = interface_oracle(); let (model_bytes,model_max) = model_dependency_contract();
    assert_eq!(args.bytes,candidate::CALLER_ARGUMENT_BYTES);
    assert_eq!(endpoints.bytes,candidate::CALLER_ENDPOINT_BYTES);
    assert_eq!(prefix.bytes,candidate::CALLER_PREFIX_BYTES);
    assert_eq!(folds.bytes,candidate::CALLER_FOLD_BYTES);
    assert_eq!(locals.bytes,candidate::CALLER_LOCAL_BYTES);
    let caller_max = [args.largest,endpoints.largest,prefix.largest,folds.largest,locals.largest].into_iter().max().unwrap();
    assert_eq!(caller_max,candidate::CALLER_NOMINAL_MAX);
    assert_eq!(sdk_expected.bytes,sdk::SDK_SELECTOR_BYTES);
    assert_eq!(sdk_expected.largest,sdk::SDK_SELECTOR_NOMINAL_MAX);
    assert_eq!(policy_endpoints.bytes,source_policy::POLICY_ENDPOINT_BYTES);
    assert_eq!(policy.bytes,source_policy::POLICY_CONTROL_BYTES);
    assert_eq!(policy.largest,source_policy::POLICY_NOMINAL_MAX);
    assert_eq!(interface.bytes,original::BOUNDED_MODEL_INTERFACE_BYTES);
    assert_eq!(interface.largest,original::BOUNDED_MODEL_INTERFACE_NOMINAL_MAX);
    for (oracle,actual) in [
        (&args,candidate::CALLER_ARGUMENT_BYTES), (&endpoints,candidate::CALLER_ENDPOINT_BYTES),
        (&prefix,candidate::CALLER_PREFIX_BYTES), (&folds,candidate::CALLER_FOLD_BYTES),
        (&locals,candidate::CALLER_LOCAL_BYTES), (&sdk_expected,sdk::SDK_SELECTOR_BYTES),
        (&policy_endpoints,source_policy::POLICY_ENDPOINT_BYTES),
        (&policy,source_policy::POLICY_CONTROL_BYTES), (&interface,original::BOUNDED_MODEL_INTERFACE_BYTES),
    ] { oracle.assert_no_row_omission(actual); }
    let early = early_nominals(interface.largest,model_max);
    assert_eq!(early,[original::BOUNDED_QUERY_NOMINAL,original::BOUNDED_BODY_NOMINAL,
        original::BOUNDED_RESERVE_NOMINAL,original::BOUNDED_EXPOSE_NOMINAL]);

    let control_bytes = sum(&[args.bytes,endpoints.bytes,prefix.bytes,folds.bytes,locals.bytes,
        sdk_expected.bytes,policy_endpoints.bytes,policy.bytes,interface.bytes,model_bytes]);
    let u = [caller_max,policy.largest,sdk_expected.largest,
        crate::original_source::BYTE_INGRESS_NOMINAL_MAX,
        early[0],early[1],early[2],early[3],model_max].into_iter().max().unwrap();
    let g_work = 372_640_000u64.checked_add(
        178_867_200u64.checked_mul(u64::try_from(u).unwrap()).unwrap()).unwrap();
    let abi = AbiRecord {u,control_bytes,g_work};
    assert_eq!(3425,candidate::GEOMETRY_BOUNDED_SOURCE_UNITS);
    assert_eq!(abi.u,candidate::GEOMETRY_BOUNDED_NOMINAL_MAX);
    assert_eq!(abi.control_bytes,candidate::GEOMETRY_BOUNDED_CONTROL_BYTES);
    assert_eq!(abi.g_work,candidate::GEOMETRY_BOUNDED_WORK);
    // No separate S charge: combine inherited payload and controls before ch().
    let terminal_payload = sum(&[Admission::byte_ingress_terminal_bytes(),control_bytes]);
    assert_eq!(terminal_payload,candidate::GEOMETRY_BOUNDED_TERMINAL_PAYLOAD);
    println!("bounded Models ABI pointer_width={} U={} ControlBytes={} Gwork={}",
        usize::BITS,abi.u,abi.control_bytes,abi.g_work);
    // A necessary-only work gate; never assert a selected request fits.
    if g_work > original::BOOTSTRAP_SOURCE_WORK {
        println!("bounded Models candidate refuses: Gwork exceeds unchanged work cap");
    }
    if terminal_payload > crate::replicated_decoder::MAX_PROGRAM_BYTES {
        println!("bounded Models candidate refuses: terminal payload exceeds unchanged program cap");
    }
}

#[test]
fn bounded_model_capacity_early_fees_and_unchanged_caps() {
    let (_,mmax) = model_dependency_contract();
    let early = early_nominals(interface_oracle().largest,mmax);
    let lines = early_lines();
    let expected = std::array::from_fn::<_,4,_>(|n| early_fee(lines[n],early[n]));
    assert_eq!(expected,[original::BOUNDED_QUERY_WORK,original::BOUNDED_BODY_WORK,
        original::BOUNDED_RESERVE_WORK,original::BOUNDED_EXPOSE_WORK]);
    for fee in expected {
        assert!(fee > 0);
        if fee > 1_000_000_000_000 { println!("bounded early-fee refusal: {fee} exceeds unchanged work cap"); }
    }
    let old_nominal = [original::INHERITED_QUERY_NOMINAL_FOR_BOUNDED_TEST,
        original::INHERITED_BODY_NOMINAL_FOR_BOUNDED_TEST,
        original::INHERITED_RESERVE_NOMINAL_FOR_BOUNDED_TEST,
        original::INHERITED_BODY_NOMINAL_FOR_BOUNDED_TEST];
    let legacy_expected = std::array::from_fn::<_,4,_>(|n| early_fee(lines[n],old_nominal[n]));
    assert_eq!(legacy_expected,[original::LEGACY_QUERY_WORK_FOR_BOUNDED_TEST,
        original::LEGACY_BODY_WORK_FOR_BOUNDED_TEST,original::LEGACY_RESERVE_WORK_FOR_BOUNDED_TEST,
        original::LEGACY_EXPOSE_WORK_FOR_BOUNDED_TEST]);
    assert_eq!(original::BOOTSTRAP_SOURCE_WORK,1_000_000_000_000);
    assert_eq!(original::BOOTSTRAP_CONFIG_BYTES,16 << 10);
    assert_eq!(crate::replicated_decoder::MAX_PROGRAM_BYTES,64 << 20);
    assert_eq!(source_policy::SOURCE_WORK,1_000_000_000_000);
}

#[test]
fn bounded_model_capacity_literal_site_and_endpoint_contracts() {
    // Distinct stable source counts represented by actual typed rows in oracles.
    let simple = product(13,a::<(O,)>());
    let native = product(9,a::<(N,)>());
    let conversion = product(4,a::<(Conv,)>());
    let maps = sum(&[simple,native,conversion]);
    let other_args = caller_arguments_oracle().bytes.checked_sub(maps).unwrap();
    assert_eq!(candidate::CALLER_ARGUMENT_BYTES.checked_sub(other_args).unwrap(),maps);
    let decoder_charges = product(7,e::<OwnedExternalCharge,D>());
    let other_endpoints = sum(&[caller_endpoints_oracle().bytes,prefix_oracle().bytes])
        .checked_sub(decoder_charges).unwrap();
    assert_eq!(sum(&[candidate::CALLER_ENDPOINT_BYTES,candidate::CALLER_PREFIX_BYTES])
        .checked_sub(other_endpoints).unwrap(),decoder_charges);
    // Initial and next-prefix raw and mapped endpoints each remain TWO families.
    assert_ne!(candidate::CALLER_ENDPOINT_BYTES,
        caller_endpoints_oracle().bytes.checked_sub(e::<Sum,SumErr>()).unwrap());
    assert_ne!(source_policy::POLICY_ENDPOINT_BYTES,
        policy_oracle().0.bytes.checked_sub(e::<Sum,D>()).unwrap());
    assert!(e::<Boot,BW>() > v::<BW>());
    assert!(e::<ModelQ,BR>() > v::<BR>());
    assert!(size_of::<ControlFlow<Result<Infallible,BW>,(ModelQ,ModelW,ReqWork)>>() > 0);
    assert!(size_of::<Result<Infallible,BR>>() > 0);
    assert_eq!(size_of::<()>(),0); // closure capture, not fn pointer
    let selector = sdk_oracle();
    let old_partial = product(2,sum(&[size_of::<OJ>(),size_of::<OS>(),size_of::<OU>(),
        size_of::<(u64,)>(),size_of::<RO>(),size_of::<(&RO,&u64)>()]));
    assert_ne!(sdk::SDK_SELECTOR_BYTES,old_partial);
    for missing in [product(4,v::<bool>()),v::<bool>(),v::<J>(),v::<OS>()] {
        assert_ne!(sdk::SDK_SELECTOR_BYTES,selector.bytes.checked_sub(missing).unwrap());
    }
}

#[test]
fn bounded_model_capacity_literal_policy_closure() {
    // Outer eleven OR and six direct u64 comparisons do not swallow the
    // closure predicate or the later two guards.
    assert_eq!(sum(&[11,1,1]),GUARDS[5][0]);
    assert_eq!(sum(&[6,1,1,1]),GUARDS[5][3]);
    assert_eq!(BORROWED[4][6],20); assert_eq!(BORROWED[4][9],4);
    let option_receivers = [a::<(OU128,(&'static u128,))>(),a::<(OU128,(&'static P,))>(),
        a::<(OU128,())>(),a::<(OJ,OU,())>(),a::<(OU,())>(),a::<(OU,())>(),
        a::<(OP,())>(),a::<(OJ,())>()];
    assert_eq!(option_receivers.len(),8);
    let (ep,controls) = policy_oracle();
    // Each finite positive receiver contributes capacity, even with zero capture.
    for receiver in option_receivers {
        assert!(receiver > 0);
        assert_ne!(source_policy::POLICY_CONTROL_BYTES,controls.bytes.checked_sub(receiver).unwrap());
    }
    assert!(a::<(&'static OS,&'static OS)>() > 0);
    assert!(a::<(&'static Weight,&'static Weight)>() > 0);
    // Reject the former two-Option recipe instead of six policy_work OU128
    // families, any missing fixed-error producer, and one lost mapped summary.
    assert_ne!(source_policy::POLICY_CONTROL_BYTES,controls.bytes.checked_sub(product(4,v::<OU128>())).unwrap());
    assert_ne!(source_policy::POLICY_CONTROL_BYTES,controls.bytes.checked_sub(v::<D>()).unwrap());
    assert_ne!(source_policy::POLICY_ENDPOINT_BYTES,ep.bytes.checked_sub(e::<Sum,D>()).unwrap());
}

#[test]
fn bounded_model_capacity_checked_overflow_refuses() {
    assert_eq!(usize::MAX.checked_add(1),None);
    assert_eq!(usize::MAX.checked_mul(2),None);
    assert_eq!(u64::MAX.checked_add(372_640_000),None);
    assert_eq!(u64::MAX.checked_mul(178_867_200),None);
    assert!(u64::try_from(u128::from(u64::MAX).checked_add(1).unwrap()).is_err());
    // These are test-only checked helpers, not production primitive tests.
    assert!(std::panic::catch_unwind(|| sum(&[usize::MAX,1])).is_err());
    assert!(std::panic::catch_unwind(|| product(usize::MAX,2)).is_err());
}

fn stage_s_caller_oracle() -> Inventory {
    type C = super::StageSOwner;
    type Phase = super::StageSPhase;
    type Q = OwnedExternalCharge;
    let mut i = Inventory::default();
    args!(i; 1 => (), 1 => (&'static OwnedBudget,Work,u64,Bytes,Bytes,&'static mut C),
        1 => (&'static mut C,), 1 => (&'static Phase,),
        1 => (&'static Option<Admission>,), 1 => (&'static Option<Fq>,),
        1 => (&'static Option<Hc>,), 3 => (&'static Option<Q>,), 6 => (bool,bool),
        3 => (Q,), 1 => (Admission,), 1 => (Hc,), 2 => (&'static mut Option<Q>,),
        1 => (&'static mut Option<Admission>,), 1 => (&'static Option<Q>,),
        1 => (&'static Option<Admission>,), 1 => (&'static mut Option<Hc>,),
        1 => (&'static Admission,Prepared,Q,Lim,Req,&'static mut Hc,&'static mut Option<Fq>),
        2 => (O,), 1 => (Result<(),O>,()), 1 => (Result<Admission,O>,()),
        3 => (N,), 3 => (Result<Q,N>,()), 1 => (Q,Work,u64),
        1 => (Result<B,O>,()), 3 => (Result<usize,O>,()),
        1 => (Result<PV,O>,()), 1 => (Result<Prepared,O>,()),
        1 => (Result<Hc,O>,()), 3 => (Result<Q,N>,()));
    values!(i; 4 => C, 2 => Phase, 2 => Option<Admission>, 1 => Option<Fq>, 2 => Option<Hc>,
        8 => Option<Q>, 1 => &'static mut C, 7 => bool, 12 => D,
        5 => Q, 1 => Admission, 1 => Hc,
        1 => Option<&'static mut Admission>, 1 => &'static mut Admission,
        1 => Option<&'static Q>, 1 => &'static Q,
        1 => Option<&'static Admission>, 1 => &'static Admission,
        1 => Option<&'static mut Hc>, 1 => &'static mut Hc,
        1 => &'static mut Option<Fq>, 15 => ());
    endpoints!(i; 9 => ((),D), 1 => ((),O), 1 => (Admission,O), 1 => (Admission,D),
        3 => (Q,N), 3 => (Q,D));
    // Final glue and old-slot glue are independent occurrences, not T drops.
    for _ in 0..2 {
        args!(i; 1 => (&'static mut Option<Admission>,), 1 => (&'static mut Admission,),
            1 => (&'static mut Option<Fq>,), 1 => (&'static mut Fq,),
            1 => (&'static mut Option<Hc>,), 1 => (&'static mut Hc,),
            3 => (&'static mut Option<Q>,), 3 => (&'static mut Q,));
        values!(i; 1 => Option<Admission>, 1 => Option<Fq>, 1 => Option<Hc>, 3 => Option<Q>,
            6 => bool, 6 => ());
    }
    i
}

mod append_cut {
    use super::*;
    type A=super::super::AppendResident;
    type H=super::super::SourceHeaderEntry;
    type C=super::super::SourceCollector<crate::replicated_decoder::source::BoundedCollection>;
    type Q=OwnedExternalCharge;
    type Plan=original::OriginalSourcePlan;
    type F=crate::replicated_decoder::source::AppendFailure;
    type Frames=&'static [(&'static str,usize,&'static [u8])];
    use crate::replicated_decoder::source::{AppendGate,AppendImport,AppendFacet};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum RawRetain {
        Refused(AppendGate, AppendImport, AppendFacet),
        UnexpectedNative,
    }
    type Retain = (Option<(u64, u64, bool)>, RawRetain);
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct RetainTrace {
        calls: usize,
        last: Option<Retain>,
    }
    std::thread_local! {
        static RETAIN: std::cell::Cell<Option<RetainTrace>> = const { std::cell::Cell::new(None) };
    }
    fn observe_retain<T>(run: impl FnOnce() -> T) -> (T, RetainTrace) {
        struct Restore(Option<RetainTrace>);
        impl Drop for Restore {
            fn drop(&mut self) { let _ = RETAIN.try_with(|slot| slot.set(self.0)); }
        }
        let _restore = Restore(RETAIN.with(|slot| slot.replace(Some(RetainTrace::default()))));
        let result = run();
        (result, RETAIN.with(|slot| slot.get().unwrap()))
    }
    pub(in super::super) fn record_append_retain(admission: &Admission, failure: &F) {
        let _ = RETAIN.try_with(|slot| {
            // Unarmed callers never touch the ledger. No borrowed TLS state
            // survives the snapshot; neither poison nor a bad variant panics.
            let Some(mut trace) = slot.get() else { return };
            let raw = match failure {
                F::Refused { gate, import, facet } => RawRetain::Refused(*gate, *import, *facet),
                F::Native(_) => RawRetain::UnexpectedNative,
            };
            trace.calls = trace.calls.saturating_add(1);
            trace.last = Some((admission.append_ledger_for_test().ok(), raw));
            slot.set(Some(trace));
        });
    }

    fn budget()->OwnedBudget {
        OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap()
    }

    fn workload() -> Work { Work { batch: 1, max_input_tokens: 4, max_new_tokens: 2 } }

    const RETAIN_REFUSAL: RawRetain = RawRetain::Refused(AppendGate::ExperimentRetain,
        AppendImport::ResidentCapacity, AppendFacet::ImportedJsonOwnerRetirement);

    #[test]
    fn seeded_append_retain_observer_is_scoped_counted_and_unwind_safe() {
        let budget = budget();
        let root = budget.charge_external(original::STAGE_S_ROOT_PAYLOAD).unwrap();
        let admission = Admission::new_append_s(root, workload(), u64::MAX).unwrap();
        let refused = F::Refused { gate: AppendGate::ExperimentRetain,
            import: AppendImport::ResidentCapacity, facet: AppendFacet::ImportedJsonOwnerRetirement };
        let unexpected = F::Native(D::Binding);
        let snapshot = Some(admission.append_ledger_for_test().unwrap());
        record_append_retain(&admission, &unexpected);
        record_append_retain(&admission, &refused);
        assert_eq!(RETAIN.with(|slot| slot.get()), None);

        let (_, outer) = observe_retain(|| {
            record_append_retain(&admission, &refused);
            let first = RetainTrace { calls: 1, last: Some((snapshot, RETAIN_REFUSAL)) };
            let (_, inner) = observe_retain(|| {
                assert_eq!(RETAIN.with(|slot| slot.get()), Some(RetainTrace::default()));
                record_append_retain(&admission, &unexpected);
            });
            assert_eq!(inner, RetainTrace { calls: 1, last: Some((snapshot, RawRetain::UnexpectedNative)) });
            assert_eq!(RETAIN.with(|slot| slot.get()), Some(first));
            let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observe_retain(|| {
                record_append_retain(&admission, &unexpected);
                panic!("nested retain observer unwind");
            })));
            assert!(unwind.is_err());
            assert_eq!(RETAIN.with(|slot| slot.get()), Some(first));
            record_append_retain(&admission, &refused);
        });
        assert_eq!(outer, RetainTrace { calls: 2, last: Some((snapshot, RETAIN_REFUSAL)) });
        assert_eq!(RETAIN.with(|slot| slot.get()), None);
    }

    // Real lease, including its own metadata, remains live during the call.
    fn pad_to(root:&OwnedBudget,used:usize)->Q {
        let payload=used.checked_sub(sum(&[root.budget().used_bytes(),size_of::<Q>()])).unwrap();
        let pad=root.charge_external(payload).unwrap();
        assert_eq!(root.budget().used_bytes(),used);
        pad
    }

    #[test]
    fn seeded_append_exact_header_role_acquisitions() {
        use super::super::{APPEND_NATIVE_ACQUISITIONS,append_clone_for_header,append_manifest_zero,
            append_collection_zero,plus};
        let cap=crate::replicated_decoder::MAX_PROGRAM_BYTES;
        let h=size_of::<OwnedBudget>();
        let q=size_of::<Q>();
        assert_eq!(plus(usize::MAX,1),Err(D::Bounds));
        for short in [0,1] {
            let root=budget();
            let baseline=root.budget().used_bytes();
            APPEND_NATIVE_ACQUISITIONS.with(|counts| counts.set([0;3]));
            let start=cap.checked_sub(sum(&[h,q,q])).unwrap()+short;
            let pad=pad_to(&root,start);
            let peak=root.budget().admitted_peak_bytes();
            match (short,append_clone_for_header(&root)) {
                (0,Ok(clone)) => {
                    assert_eq!(root.budget().used_bytes(),start+h);
                    assert_eq!(root.budget().admitted_peak_bytes(),cap);
                    drop(clone);
                }
                (1,Err(D::Bounds)) => assert_eq!(root.budget().admitted_peak_bytes(),peak),
                _ => panic!("wrong clone guard outcome"),
            }
            assert_eq!(root.budget().used_bytes(),start);
            assert_eq!(APPEND_NATIVE_ACQUISITIONS.with(|counts|counts.get()),[1-short,0,0]);
            drop(pad);

            let clone=append_clone_for_header(&root).unwrap();
            APPEND_NATIVE_ACQUISITIONS.with(|counts| counts.set([0;3]));
            let start=cap.checked_sub(sum(&[q,q])).unwrap()+short;
            let pad=pad_to(&root,start);
            match (short,append_manifest_zero(&clone)) {
                (0,Ok(manifest)) => {
                    assert_eq!(manifest.payload_bytes(),0);
                    assert_eq!(root.budget().used_bytes(),start+q);
                    drop(manifest);
                }
                (1,Err(D::Bounds)) => {},
                _ => panic!("wrong manifest guard outcome"),
            }
            assert_eq!(root.budget().used_bytes(),start);
            assert_eq!(APPEND_NATIVE_ACQUISITIONS.with(|counts|counts.get()),[0,1-short,0]);
            drop(pad);

            let mut manifest=append_manifest_zero(&clone).unwrap();
            manifest.resize_payload(4096).unwrap();
            APPEND_NATIVE_ACQUISITIONS.with(|counts| counts.set([0;3]));
            let start=cap.checked_sub(q).unwrap()+short;
            let pad=pad_to(&root,start);
            match (short,append_collection_zero(&clone)) {
                (0,Ok(collection)) => {
                    assert_eq!(collection.payload_bytes(),0);
                    assert_eq!(root.budget().used_bytes(),start+q);
                    drop(collection);
                }
                (1,Err(D::Bounds)) => {},
                _ => panic!("wrong collection guard outcome"),
            }
            assert_eq!(root.budget().used_bytes(),start);
            assert_eq!(manifest.payload_bytes(),4096);
            assert_eq!(APPEND_NATIVE_ACQUISITIONS.with(|counts|counts.get()),[0,0,1-short]);
            drop(pad);
            drop(manifest);
            drop(clone);
            assert_eq!(root.budget().used_bytes(),baseline);
        }
    }

    #[test]
    fn seeded_append_native_peak_refuses_before_each_header_acquisition() {
        use super::super::{APPEND_NATIVE_ACQUISITIONS,append_clone_for_header,append_manifest_zero,
            append_collection_zero};
        let baseline=budget().budget().used_bytes();
        let h=size_of::<OwnedBudget>();
        let q=size_of::<Q>();
        // All prospective totals are below program cap; only native cap fails.
        APPEND_NATIVE_ACQUISITIONS.with(|counts| counts.set([0;3]));
        let root=OwnedBudget::new(baseline+h+2*q-1).unwrap();
        assert!(matches!(append_clone_for_header(&root),Err(D::Bounds)));
        let root=OwnedBudget::new(baseline+2*q-1).unwrap();
        assert!(matches!(append_manifest_zero(&root),Err(D::Bounds)));
        let root=OwnedBudget::new(baseline+4096+2*q-1).unwrap();
        let mut manifest=append_manifest_zero(&root).unwrap();
        manifest.resize_payload(4096).unwrap();
        assert!(matches!(append_collection_zero(&root),Err(D::Bounds)));
        assert_eq!(APPEND_NATIVE_ACQUISITIONS.with(|counts|counts.get()),[0,1,0]);
    }

    #[test]
    fn seeded_append_standing_controller_and_manifest_have_distinct_floors() {
        use super::super::{append_standing_controller, resize, Pending, SourceRequestImport, snapshot_directory};
        use crate::replicated_decoder::source::APPEND_ENTRY_BYTES;
        use std::{iter::Zip,slice::Iter};
        let pending=sum(&[3*size_of::<Pending>(),size_of::<SourceRequestImport>(),
            size_of::<Result<SourceRequestImport,D>>(),size_of::<Result<sdk::SourceRequestProgram,D>>()]);
        let server=sum(&[size_of::<Option<(Bytes,Bytes)>>(),size_of::<Option<PV>>(),size_of::<Pol>(),
            size_of::<Result<Lim,D>>(),size_of::<Result<original::SourceQuote,O>>(),
            size_of::<original::Resources>(),size_of::<Sum>(),size_of::<Result<Sum,SumErr>>(),
            size_of::<Zip<Iter<'static,serde_json::Value>,Iter<'static,u8>>>(),size_of::<u128>(),size_of::<Option<u64>>(),
            3*size_of::<Admission>(),3*size_of::<Prepared>(),3*size_of::<Plan>(),
            3*size_of::<Result<(Plan,Lim,Storage),D>>(),size_of::<Result<(Lim,Storage),D>>()]);
        let floor=sum(&[pending,server,3*size_of::<H>(),APPEND_ENTRY_BYTES,snapshot_directory::DIRECTORY_ENTRY_BYTES]);
        // Frozen original-owner floor dependency. The standing-controller
        // destination is tested independently of M; this is not an independent
        // reconstruction of original_source's private guard/poison layouts.
        let metadata=Plan::compiler_metadata_control_bytes().unwrap();
        assert!(metadata>0);
        let q=size_of::<Q>();
        let cap=crate::replicated_decoder::MAX_PROGRAM_BYTES;
        let root=budget();
        let old=stage_s_returning_owner(&root);
        let original=Admission::append_plan_for_test(old.source.as_ref().unwrap());
        let mut manifest=root.charge_external(metadata).unwrap();
        let mut controller=None;
        let pad=pad_to(&root,cap-floor-q);
        assert_eq!(append_standing_controller(&root,&mut controller),Err(D::Bounds));
        assert!(controller.is_none());
        assert_eq!(manifest.payload_bytes(),metadata);
        drop(pad);
        manifest.resize_payload(0).unwrap();
        let pad=pad_to(&root,cap-floor-metadata-q);
        append_standing_controller(&root,&mut controller).unwrap();
        assert_eq!(root.budget().used_bytes(),cap);
        assert_eq!(controller.as_ref().unwrap().payload_bytes(),floor+metadata);
        let before=old.admission.as_ref().unwrap().append_ledger_for_test().unwrap();
        assert_eq!(resize(original,&mut manifest,0,1),Err(D::Bounds));
        assert_eq!(old.admission.as_ref().unwrap().append_ledger_for_test().unwrap(),before);
        assert_eq!(manifest.payload_bytes(),0);
        assert_eq!(controller.as_ref().unwrap().payload_bytes(),floor+metadata);
        drop(pad);
    }

    fn without_space(text:&str)->String { text.chars().filter(|c|!c.is_whitespace()).collect() }

    #[test]
    fn seeded_append_splice_precedes_retention_and_all_takes_follow_qualification() {
        let geometry=without_space(include_str!("source_geometry.rs"));
        let (emitter,driver)=geometry.split_once("define_stage_prepare!(drive_append,").unwrap();
        let driver=driver.split_once("define_stage_prepare!(prepare_stage_s,").unwrap().0;
        assert!(emitter.contains("let$experiment=$phase.import_experiment($admission,$budget,$terminal,$experiment,$working).map_err($binding!())?;$($retain)*let$bytes=$phase.byte_ingress_working_bytes"));
        assert!(driver.contains(&without_space(r#"
            let retain=append_external(AppendGate::ExperimentRetain,AppendImport::ResidentCapacity,
                AppendFacet::ImportedJsonOwnerRetirement);
            #[cfg(test)]
            let retain=retain.inspect_err(|failure| bounded_model_capacity_tests::record_append_retain(admission,failure));
            retain.map_err(crate::replicated_decoder::source::append_boundary_error)?;
            owner.experiment=Some(experiment);
        "#)));
        let tail=driver.split_once("original_source::consume_stage_s::<MAX_PROGRAM_BYTES>").unwrap().1;
        let before=driver.split_once("original_source::consume_stage_s::<MAX_PROGRAM_BYTES>").unwrap().0;
        assert!(!before.contains(".take()"));
        assert_eq!(tail.matches(".take()").count(),4);
        assert!(tail.starts_with(&without_space(r#"
            (admission,prepared,working,limits,request,cover,&mut owner.source).map_err(append_binding)?;
            // Borrowed original-owned identity check precedes the once-only grant
            // move. Same budget or same root alone cannot substitute a derived plan.
            admission.check_append_install(owner.source.as_ref().ok_or(Error::Binding)?)
                .map_err(append_binding)?;
            qualify_append_header().map_err(crate::replicated_decoder::source::append_boundary_error)?;
            let root=append_clone_for_header(budget)?;
            let original=owner.source.take().ok_or(Error::Binding)?.into_transport();
            let experiment=owner.experiment.take().ok_or(Error::Binding)?;
            let controller=owner.controller.take().ok_or(Error::Binding)?;
            owner.header=Some(append_header(original,experiment,limits,controller,root,
                rows,outputs,session,source,composition)
                .map_err(crate::replicated_decoder::source::append_boundary_error)?);
            let header=owner.header.take().ok_or(Error::Binding)?;
            owner.collecting=Some(crate::replicated_decoder::source::build_collecting(header)
                .map_err(crate::replicated_decoder::source::append_boundary_error)?);
            // Seed includes first Wentry even for zero frames. Only committed Ok
            // buys the next one; end/error/unwind abandons successor, no refund.
            let mut frames=frames.iter();
            loop {
                let Some(&(key,offset,bytes))=frames.next() else { return Ok(()); };
                owner.collecting.as_mut().ok_or(Error::Binding)?
                    .phase_seeded_append(key,offset,bytes)
                    .map_err(crate::replicated_decoder::source::append_boundary_error)?;
            }
        "#)));
        let original=without_space(include_str!("../original_source.rs"));
        let checker=original.split_once("pub(crate)fncheck_append_install(").unwrap().1
            .split_once("pub(crate)fncheck_append_plan_for_test(").unwrap().0;
        assert!(checker.contains("{self.check_append_plan(&funded.original)}"));
        assert!(checker.contains("if!Arc::ptr_eq(&self.root,plan.root())||!Arc::ptr_eq(&self.root,&plan.inner)||plan.inner.payload().configured.get().is_none(){returnErr(Error::Counter);}Ok(())"));
        let ingress=without_space(include_str!("source_entry_ingress.rs"));
        let header=ingress.split_once("fnappend_header(").unwrap().1.split_once("implSourceHeaderEntry{").unwrap().0;
        assert!(header.contains("manifest_reservation{letmutmanifest_charge=append_manifest_zero(&root)?;}pre_copy{}collection_reservation{letcollection_charge=append_collection_zero(&root)?;}after{"));
    }
    fn groups()->[Inventory;8] {
        let mut g: [Inventory;8]=std::array::from_fn(|_|Inventory::default());
        let i=&mut g[0];
        i.value::<A>(2);i.value::<super::super::StageSPhase>(2);
        i.value::<Option<C>>(3);i.value::<Option<H>>(3);i.value::<Option<PV>>(3);
        i.value::<Option<Q>>(4);i.args::<(&'static mut A,)>(1);i.args::<bool>(11);i.value::<D>(4);
        let i=&mut g[1];
        i.args::<(&'static OwnedBudget,Work,u64,Bytes,Bytes,[u8;32],[u8;32],[u8;32],Frames,&'static mut A)>(1);
        i.endpoint::<Q,N>(1);i.endpoint::<Q,D>(1);i.endpoint::<(),D>(3);
        i.args::<(usize,usize)>(6);i.value::<usize>(4);i.endpoint::<usize,D>(6);
        let i=&mut g[2];
        i.args::<(&'static Admission,&'static Fq)>(1);i.endpoint::<(),O>(1);i.endpoint::<(),D>(1);
        i.args::<(Fq,)>(1);i.value::<Fq>(2);i.value::<Plan>(2);i.endpoint::<Fq,D>(1);
        i.args::<(&'static mut Option<Fq>,)>(1);i.value::<Option<Fq>>(1);
        let i=&mut g[3];
        i.value::<PV>(3);i.value::<Option<PV>>(3);i.args::<(&'static mut Option<PV>,)>(1);
        i.endpoint::<&'static PV,D>(1);i.args::<(&'static PV,&'static Prepared,Option<&'static PV>,Work)>(1);
        i.endpoint::<(Lim,Storage),D>(1);i.value::<Lim>(2);i.value::<Req>(1);
        let i=&mut g[4];
        i.args::<(&'static OwnedBudget,usize)>(1);i.endpoint::<Q,N>(1);i.endpoint::<Q,D>(1);
        i.args::<(&'static OwnedBudget,)>(1);i.endpoint::<OwnedBudget,N>(1);i.endpoint::<OwnedBudget,D>(1);
        i.endpoint::<usize,D>(7);i.value::<Q>(3);i.args::<(N,)>(2);
        let i=&mut g[5];
        i.args::<(Plan,PV,Lim,Q,OwnedBudget,usize,usize,[u8;32],[u8;32],[u8;32])>(1);
        i.endpoint::<H,F>(1);i.endpoint::<H,D>(1);i.value::<H>(2);
        i.args::<(crate::replicated_decoder::source::AppendGate,crate::replicated_decoder::source::AppendImport,
            crate::replicated_decoder::source::AppendFacet)>(6);
        i.endpoint::<(),F>(7);i.args::<(&'static Plan,)>(1);i.endpoint::<usize,D>(2);
        i.endpoint::<u32,D>(1);i.endpoint::<usize,Conv>(2);i.endpoint::<usize,D>(2);
        let i=&mut g[6];
        i.args::<(H,)>(1);i.endpoint::<C,F>(1);i.endpoint::<C,D>(1);i.value::<C>(3);i.value::<Option<C>>(2);
        i.args::<(&'static mut C,&'static str,usize,Bytes)>(1);i.endpoint::<(),F>(2);i.endpoint::<(),D>(2);
        i.value::<std::slice::Iter<'static,(&'static str,usize,Bytes)>>(1);
        i.value::<Option<&'static (&'static str,usize,Bytes)>>(1);i.args::<(F,)>(3);
        let i=&mut g[7];
        i.value::<F>(4);i.value::<String>(2);i.endpoint::<usize,String>(2);i.endpoint::<usize,D>(2);
        i.value::<std::collections::BTreeMap<String,usize>>(1);
        i.endpoint::<(std::collections::BTreeMap<String,Vec<usize>>,usize),String>(1);
        i.endpoint::<(std::collections::BTreeMap<String,Vec<usize>>,usize),D>(1);
        g
    }
    fn append_seed_oracle() -> (u64, usize) {
        let g=groups();
        let events=[(19usize,22usize),(16,14),(9,8),(8,7),(19,13),(27,19),(17,14),(8,8)];
        let mut delta=0u64;
        for (index,(row,(calls,controls))) in g.iter().zip(events).enumerate() {
            assert_eq!((row.bytes,row.largest),candidate::APPEND_GROUPS[index]);
            row.assert_no_row_omission(candidate::APPEND_GROUPS[index].0);
            let expected=(calls+controls+2*row.bytes*(calls+controls+1)) as u64;
            delta=delta.checked_add(expected).unwrap();
            assert_ne!(expected,0);
        }
        for row in &g {assert_ne!(delta.checked_sub(row.bytes as u64),Some(delta));}
        use candidate::RootedEntrySite::*;
        use std::alloc::Layout;
        type Triple=(AppendGate,AppendImport,AppendFacet);
        type Raw=Result<(),F>;
        type Mapped=Result<(),D>;
        type Residual=Result<Infallible,D>;
        type Branch=ControlFlow<Residual,()>;
        fn map_receiver<M:FnOnce(F)->D>(_:&M)->usize { Layout::new::<(Raw,M)>().size() }
        let receiver=map_receiver(&crate::replicated_decoder::source::append_boundary_error);
        let raw_entry=sum(&[size_of::<Triple>(),size_of::<F>(),size_of::<Raw>()]);
        let map_entry=sum(&[receiver,size_of::<(F,)>(),size_of::<D>()]);
        let branch=sum(&[2*size_of::<Mapped>(),size_of::<Branch>(),size_of::<Residual>()]);
        let identity_args=size_of::<(&Admission,&Plan)>();
        let identity_return=size_of::<Result<(),O>>();
        let oracle=[
            (ExperimentRetain,3,7,2*sum(&[size_of::<Triple>(),receiver,size_of::<(F,)>()])
                +4*sum(&[size_of::<F>(),size_of::<Raw>(),size_of::<D>(),branch]),0,
             raw_entry.max(map_entry).max(branch)),
            (BorrowConfiguredPlan,1,1,2*identity_args+4*identity_return,0,identity_args+identity_return),
        ];
        let mut peak=0usize;
        for (index,(site,k,v,traffic,retained,live)) in oracle.into_iter().enumerate() {
            let row=candidate::ROOTED_ENTRY_ROWS[index];
            let expected=(site,k,v,traffic,retained,live);
            assert_eq!((row.site,row.k,row.v,row.traffic,row.retained,row.peak),expected);
            if k!=v { assert_ne!((row.site,row.v,row.k,row.traffic,row.retained,row.peak),expected); }
            let events=(k as u128).checked_add(v as u128).unwrap();
            let work=(traffic as u128).checked_mul(2).unwrap().checked_mul(events.checked_add(1).unwrap()).unwrap()
                .checked_add(events).unwrap();
            let before=delta;
            delta=delta.checked_add(u64::try_from(work).unwrap()).unwrap();
            assert_ne!(before,delta,"deleting a distinct site must change predecessor work");
            peak=peak.max(live);
        }
        (delta, sum(&[g.iter().map(|row| row.bytes).sum(), peak]))
    }

    fn append_terminal_oracle(seed_bytes: usize) -> usize {
        use crate::replicated_decoder::source;
        // Stage S and the two compact ABI inventories have their own census
        // tests. Only the independently counted mixed groups and rooted
        // peak above are added here; never read APPEND_TERMINAL_PAYLOAD.
        sum(&[candidate::STAGE_S_TERMINAL_PAYLOAD, seed_bytes, source::APPEND_ENTRY_BYTES,
            source::APPEND_BUILD_GROUPS.iter().map(|g|g.peak).sum()])
    }

    #[test]
    fn seeded_append_independent_source_type_control_residual_census() {
        let (delta, seed_bytes) = append_seed_oracle();
        assert_eq!(delta,candidate::APPEND_SEED_DELTA);
        assert_eq!(delta,crate::replicated_decoder::APPEND_SEED_DELTA);
        let first=crate::replicated_decoder::source::APPEND_ENTRY_WORK;
        assert_eq!(original::APPEND_INITIAL_USED,original::STAGE_S_INITIAL_SEED+delta+first);
        assert_ne!(original::APPEND_INITIAL_USED,original::STAGE_S_INITIAL_SEED+delta);
        assert_eq!(candidate::APPEND_TERMINAL_PAYLOAD, append_terminal_oracle(seed_bytes));
    }
    #[test]
    fn seeded_append_real_initial_used_clamped_seed_and_first_query_snapshot() {
        let workload=Work {batch:1,max_input_tokens:4,max_new_tokens:2};
        for cap in [original::APPEND_INITIAL_USED-1,original::APPEND_INITIAL_USED,u64::MAX] {
            let budget=OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
            let root=budget.charge_external(original::STAGE_S_ROOT_PAYLOAD).unwrap();
            let result=Admission::new_append_s(root,workload,cap);
            if cap<original::APPEND_INITIAL_USED {
                assert!(matches!(result,Err(O::Work)));continue;
            }
            let mut admission=result.unwrap();
            let expected=(original::APPEND_INITIAL_USED,cap.min(original::BOOTSTRAP_SOURCE_WORK),false);
            assert_eq!(admission.append_ledger_for_test().unwrap(),expected);
            let terminal=budget.charge_external(Admission::byte_ingress_terminal_bytes()).unwrap();
            let attempt=budget.charge_external(original::STAGE_S_ATTEMPT_PAYLOAD).unwrap();
            // Exact immutable snapshot immediately before protected reserve.
            assert_eq!(admission.append_ledger_for_test().unwrap(),expected);
            let reserved=admission.reserve_byte_ingress_stage_s(attempt,&terminal);
            if cap==original::APPEND_INITIAL_USED {
                assert!(reserved.is_err()); // no free reserve/debit at exact seed
            } else {
                let phase=reserved.unwrap();
                let before=admission.append_ledger_for_test().unwrap();
                let bytes=phase.byte_ingress_working_bytes(&admission,&terminal).unwrap();
                assert!(bytes>0);
                let after=admission.append_ledger_for_test().unwrap();
                assert!(after.0>before.0 && after.1==before.1 && !after.2);
            }
        }
    }
    #[test]
    fn seeded_append_terminal_first_pre_root_refusal_and_sticky_nonreentry() {
        let probe=OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
        let floor=probe.budget().used_bytes()+candidate::APPEND_TERMINAL_PAYLOAD+size_of::<Q>();
        drop(probe);
        for limit in [floor-1,floor] {
            super::super::APPEND_NATIVE_ACQUISITIONS.with(|counts|counts.set([0;3]));
            let budget=OwnedBudget::new(limit).unwrap();
            let mut owner=A::vacant();
            let (result, trace)=observe_retain(|| super::super::drive_append(&budget,workload(),
                u64::MAX,STAGE_S_GENUINE_EXPERIMENT,STAGE_S_GENUINE_CONFIG,
                [1;32],[2;32],[3;32],&[],&mut owner));
            assert_eq!(result,Err(D::Bounds));
            assert!(owner.admission.is_none() && owner.source.is_none() && owner.collecting.is_none());
            assert!(owner.root_charge.is_none() && owner.attempt_charge.is_none());
            assert!(owner.experiment.is_none() && owner.controller.is_none() && owner.header.is_none());
            if limit<floor {
                assert!(owner.terminal.is_none());
                assert!(matches!(owner.phase,super::super::StageSPhase::Fresh));
            } else {
                assert!(owner.terminal.is_some());
                assert!(matches!(owner.phase,super::super::StageSPhase::Entered));
                let before=budget.budget().used_bytes();
                // Terminal acquisition comes first even on retry; use enough
                // separate native budget for that transient, not a cap change.
                let retry=OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
                let (result, retry_trace)=observe_retain(|| super::super::drive_append(&retry,workload(),
                    u64::MAX,b"{}",b"{}",[1;32],[2;32],[3;32],&[],&mut owner));
                assert_eq!(result,Err(D::Binding));
                assert_eq!(retry_trace,RetainTrace::default());
                assert_eq!(budget.budget().used_bytes(),before);
            }
            assert_eq!(trace,RetainTrace::default());
            assert_eq!(super::super::APPEND_NATIVE_ACQUISITIONS.with(|counts|counts.get()),[0;3]);
        }
    }

    // Existing ingress BYTE cover for one source byte; independent of target layout.
    const BYTE_WORK: u64 = 161_024;

    #[test]
    fn seeded_append_experiment_quote_original_ledger_remaining() {
        use crate::plan_input::allocation_factories_for_test;

        let raw = STAGE_S_GENUINE_EXPERIMENT;
        let mut padded = raw.to_vec();
        padded.resize(32 << 10, b' ');
        let added = u64::try_from(padded.len().checked_sub(raw.len()).unwrap()).unwrap();
        assert!(added > 0);

        let at_quote = |raw: &[u8]| {
            let budget = budget();
            let terminal = budget.charge_external(candidate::APPEND_TERMINAL_PAYLOAD).unwrap();
            let root = budget.charge_external(original::STAGE_S_ROOT_PAYLOAD).unwrap();
            let attempt = budget.charge_external(original::STAGE_S_ATTEMPT_PAYLOAD).unwrap();
            let mut admission = Admission::new_append_s(root, workload(), u64::MAX).unwrap();
            let mut phase = admission.reserve_byte_ingress_stage_s(attempt, &terminal).unwrap();
            let bytes = phase.byte_ingress_working_bytes(&admission, &terminal).unwrap();
            let working = budget.charge_external(bytes).unwrap();
            let before = admission.append_ledger_for_test().unwrap();
            assert_eq!((before.1, before.2), (original::BOOTSTRAP_SOURCE_WORK, false));
            let factories = allocation_factories_for_test();

            // Ingress checks the attempt's root against this admission before
            // debiting. Read that same ledger at J, without constructing a value.
            let remaining = phase.with_experiment_quote_for_test(
                &admission, &budget, &terminal, raw, working, |quote, _| {
                    let (used, limit, burned) = admission.append_ledger_for_test().unwrap();
                    assert_eq!((limit, burned), (before.1, false));
                    assert!(used > before.0);
                    assert_eq!(quote.resources().incoming_owner_bytes,
                        raw.len() + size_of::<OwnedCharged<Vec<u8>>>());
                    assert_eq!(allocation_factories_for_test(), factories);
                    assert!(!admission.byte_ingress_configured_for_test());
                    Ok(limit.checked_sub(used).unwrap())
                },
            ).unwrap();
            (before, remaining)
        };

        let (normal_prefix, normal) = at_quote(raw);
        let (padded_prefix, maximum) = at_quote(&padded);
        assert_eq!(normal_prefix, padded_prefix);
        assert_eq!(normal.checked_sub(maximum).unwrap(), added.checked_mul(BYTE_WORK).unwrap());
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        assert_eq!(normal, frozen_prefix::experiment_quote_remaining());
    }

    // macOS arm64 prefix oracle. Stage S rates and suffix distances are fixed;
    // the mixed seed follows the independently counted typed owner layouts.
    // The separate local-E run is not a driver trace.
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    mod frozen_prefix {
        use super::*;
        use super::super::super::{APPEND_NATIVE_ACQUISITIONS, StageSPhase, drive_append};

        const CAP: u64 = 1_000_000_000_000;
        const NATIVE_CAP: usize = 64 << 20;
        const ALLOWANCE: u64 = 1_000_000_000;
        // Two usize fields: capture result (Result twice + ControlFlow) in
        // factory and entry, query argument tuple (actual + formal) in factory.
        const CAPTURE_RESULT_GROWTH: usize = 3 * 2 * 8;
        const QUERY_ARGUMENT_GROWTH: usize = 2 * 2 * 8;
        // Two more descriptors, each a key plus four words, in actual/formal.
        const ROW_ARRAY_GROWTH: usize = 2 * 2 * (5 * 8);
        const ROOT: usize = 22_947;
        const ATTEMPT: usize = 1_139;
        const WORKING: usize = 16_155;
        const JSON_PAYLOAD_CEILING: usize = 8 << 20;
        const RAW: Bytes = STAGE_S_GENUINE_EXPERIMENT;

        #[derive(Clone, Copy)]
        struct WorkTotals { s: u64, r: u64, q: u64, i: u64, j: u64, t: u64, query: u64, body: u64 }

        fn entry_work_delta() -> u128 {
            // Old recipe endpoint: eight five-word descriptors, one envelope,
            // two Result slots, the Try flow and the error residual.
            type E = crate::replicated_decoder::source::BoundedEnvelope;
            type Flow = ControlFlow<Result<Infallible,F>, E>;
            let old_recipe_bytes = 2 * (8 * (5 * 8) + size_of::<E>())
                + 2 * size_of::<Result<E,F>>() + size_of::<Flow>() + size_of::<Result<Infallible,F>>();
            let work = |calls: usize, controls: usize, bytes: usize| {
                calls + controls + 2 * bytes * (calls + controls + 1)
            };
            // Capture invocation and entry result each grow; query invocation
            // grows only its argument. Recipe adds six calls and six controls.
            (work(1, 1, CAPTURE_RESULT_GROWTH) - work(1, 1, 0)
                + work(21, 10, CAPTURE_RESULT_GROWTH) - work(21, 10, 0)
                + work(1, 1, QUERY_ARGUMENT_GROWTH) - work(1, 1, 0)
                + work(23, 24, old_recipe_bytes + ROW_ARRAY_GROWTH) - work(17, 18, old_recipe_bytes)) as u128
        }

        fn work_totals() -> WorkTotals {
            fn add(a: u128, b: u128) -> u128 { a.checked_add(b).unwrap() }
            fn mul(a: u128, b: u128) -> u128 { a.checked_mul(b).unwrap() }
            fn narrow(n: u128) -> u64 { u64::try_from(n).unwrap() }
            let s_base = 218_933_705_216;
            let s_visits = 481_594_926_848;
            let mixed = u128::from(append_seed_oracle().0);
            let delta = entry_work_delta();
            let first_entry = add(98_581, delta);
            let nominal = u128::try_from(original::BYTE_INGRESS_NOMINAL_MAX).unwrap();
            assert_eq!(nominal, 960);
            let cover = |lines| mul(mul(272, lines), add(400, mul(192, nominal)));
            let query = cover(108);
            let body = add(cover(401), mul(189, u128::from(BYTE_WORK)));
            let s = add(add(s_base, mixed), first_entry);
            let r = add(s, add(s_visits, 1));
            let q = add(r, query);
            let i = add(q, body);
            let j = add(i, u128::from(ALLOWANCE));
            let t = add(j, query);
            assert_eq!([r, q, i, j, t].map(|used| used.checked_sub(s).unwrap()),
                [481_594_926_849, 487_021_261_569, 507_199_474_945, 508_199_474_945, 513_625_809_665]);
            assert_eq!(narrow(s_base), original::STAGE_S_INITIAL_SEED);
            assert_eq!(narrow(s_visits), original::STAGE_S_FIRST_VISITS);
            assert_eq!(narrow(mixed), candidate::APPEND_SEED_DELTA);
            assert_eq!(narrow(first_entry), crate::replicated_decoder::source::APPEND_ENTRY_WORK);
            assert_eq!(narrow(s), original::APPEND_INITIAL_USED);
            assert_eq!(CAP, original::BOOTSTRAP_SOURCE_WORK);
            assert!(narrow(t) < CAP);
            WorkTotals { s: narrow(s), r: narrow(r), q: narrow(q), i: narrow(i), j: narrow(j),
                t: narrow(t), query: narrow(query), body: narrow(body) }
        }

        pub(super) fn experiment_quote_remaining() -> u64 {
            CAP.checked_sub(work_totals().j).unwrap()
        }

        struct Native {
            terminal_payload: usize, terminal: usize, pre_root: usize, root_unbuilt: usize, resident: usize,
            reserved: usize, working: usize, raw: usize, copy_peak: usize, envelope: usize,
        }
        impl Native {
            fn new() -> Self {
                let q = size_of::<Q>();
                assert_eq!((q, size_of::<PV>(), size_of::<OwnedCharged<Vec<u8>>>()), (16, 320, 40));
                assert_eq!(RAW.len(), 189);
                let terminal_payload = append_terminal_oracle(append_seed_oracle().1);
                assert_eq!(terminal_payload, candidate::APPEND_TERMINAL_PAYLOAD);
                assert_eq!(ROOT, original::STAGE_S_ROOT_PAYLOAD);
                assert_eq!(ATTEMPT, original::STAGE_S_ATTEMPT_PAYLOAD);
                let terminal = sum(&[terminal_payload, q]);
                let root_unbuilt = sum(&[terminal, ROOT, q]);
                let pre_root = sum(&[root_unbuilt, ATTEMPT, q]);
                let resident = sum(&[root_unbuilt, 960]); // Context try_build growth
                let reserved = sum(&[pre_root, 960]);
                let working = sum(&[reserved, WORKING, q]);
                let raw = sum(&[RAW.len(), size_of::<OwnedCharged<Vec<u8>>>()]);
                let copy_peak = sum(&[working, raw, RAW.len()]);
                let envelope = sum(&[reserved, raw, JSON_PAYLOAD_CEILING.max(WORKING), size_of::<PV>()]);
                assert_eq!(raw, 229);
                assert_eq!([terminal, pre_root, resident, reserved, working, copy_peak, envelope]
                    .map(|bytes| bytes.checked_sub(terminal_payload).unwrap()),
                    [16, 24_134, 23_939, 25_094, 41_265, 41_683, 8_414_251]);
                Self { terminal_payload, terminal, pre_root, root_unbuilt, resident, reserved, working,
                    raw, copy_peak, envelope }
            }

            fn fresh(&self) -> (OwnedBudget, usize) {
                let b = OwnedBudget::resources().unwrap().initial_reserved_bytes;
                assert!(b < 512);
                assert_eq!(NATIVE_CAP, crate::replicated_decoder::MAX_PROGRAM_BYTES);
                assert_eq!(NATIVE_CAP, pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES);
                assert!(sum(&[b, self.envelope]) < NATIVE_CAP);
                let budget = budget();
                native(&budget, b, b);
                (budget, b)
            }
        }

        fn native(budget: &OwnedBudget, used: usize, peak: usize) {
            assert_eq!((budget.budget().used_bytes(), budget.budget().admitted_peak_bytes()), (used, peak));
        }

        fn ledger(admission: &Admission, used: u64, limit: u64, burned: bool) {
            assert_eq!(admission.append_ledger_for_test().unwrap(), (used, limit, burned));
        }

        fn observe_debits() -> StageSDebitObservation {
            original::stage_s_test_observe_debits(true);
            StageSDebitObservation
        }

        fn latest_debit(expected: Option<u64>) {
            assert_eq!(original::stage_s_test_take_latest_debit(), expected);
        }

        fn drive(budget: &OwnedBudget, owner: &mut A, cap: u64, raw: Bytes) -> (Result<(), D>, RetainTrace) {
            drive_with_config(budget, owner, cap, raw, STAGE_S_GENUINE_CONFIG)
        }

        fn drive_with_config(budget: &OwnedBudget, owner: &mut A, cap: u64, raw: Bytes, config: Bytes)
            -> (Result<(), D>, RetainTrace) {
            observe_retain(|| drive_append(budget, workload(), cap, raw, config,
                [1; 32], [2; 32], [3; 32], &[], owner))
        }

        fn no_suffix(owner: &A, n: &Native) {
            assert!(matches!(owner.phase, StageSPhase::Entered));
            assert!(owner.root_charge.is_none() && owner.source.is_none() && owner.cover.is_none());
            assert!(owner.experiment.is_none() && owner.controller.is_none()
                && owner.header.is_none() && owner.collecting.is_none());
            assert_eq!(owner.terminal.as_ref().unwrap().payload_bytes(), n.terminal_payload);
            assert_eq!(APPEND_NATIVE_ACQUISITIONS.with(|counts| counts.get()), [0; 3]);
        }

        // Local discriminator after the genuine paid append Experiment prefix.
        // Neither exit enters the driver, retain gate or configuration. The
        // existing allowance covers C9 quotation, construction, numeric work
        // and census, not the observer, projected handoff or any new work claim.
        #[test]
        fn seeded_append_local_projection_capacity_exact_and_one_short() {
            use crate::plan_input::allocation_factories_for_test;

            let w = work_totals();
            let n = Native::new();
            for short in [0, 1] {
                let (budget, b) = n.fresh();
                let terminal = budget.charge_external(n.terminal_payload).unwrap();
                let root = budget.charge_external(ROOT).unwrap();
                let attempt = budget.charge_external(ATTEMPT).unwrap();
                let mut admission = Admission::new_append_s(root, workload(), u64::MAX).unwrap();
                ledger(&admission, w.s, CAP, false);
                let mut phase = admission.reserve_byte_ingress_stage_s(attempt, &terminal).unwrap();
                ledger(&admission, w.r, CAP, false);
                let bytes = phase.byte_ingress_working_bytes(&admission, &terminal).unwrap();
                ledger(&admission, w.q, CAP, false);
                assert_eq!(bytes, WORKING);
                let working = budget.charge_external(bytes).unwrap();
                let old_charge = sum(&[bytes, size_of::<Q>()]);
                assert_eq!(working.charged_bytes(), old_charge);
                native(&budget, b + n.working, b + n.working);
                assert!(!admission.byte_ingress_configured_for_test());

                // Keep the same-counter pressure live across construction,
                // error adaptation and the Failure guard's drop.
                let mut pressure = None;
                let mut pressured_floor = None;
                let mut peak = b + n.copy_peak;
                let result = phase.with_experiment_quote_for_test(&admission, &budget,
                    &terminal, RAW, working, |quote, raw_pointer| {
                        ledger(&admission, w.j, CAP, false);
                        let quoted_live = sum(&[b, n.reserved, n.raw, old_charge]);
                        native(&budget, quoted_live, peak);
                        let resources = quote.resources();
                        assert_eq!(resources.incoming_owner_bytes, n.raw);
                        let base = resources.required_working_payload.max(bytes);
                        assert_eq!(resources.working_charge_bytes, base + size_of::<PV>());
                        let work = resources.work;
                        assert_eq!(work.total, work.quotation + work.construction + work.numeric + work.census);
                        assert!(work.total <= u128::from(ALLOWANCE));

                        let (payload, output_size) = quote.experiment_projection_layout_for_test().unwrap();
                        assert!(payload > base && payload <= JSON_PAYLOAD_CEILING);
                        let growth = payload.checked_sub(bytes).unwrap();
                        let inline = output_size.checked_sub(size_of::<Q>()).unwrap();
                        assert!(inline > 1);
                        let delta = sum(&[growth, inline]);
                        let charged = sum(&[payload, output_size]);
                        assert_eq!(charged.checked_sub(old_charge).unwrap(), delta);
                        let start = NATIVE_CAP.checked_sub(delta).unwrap() + short;
                        assert!(start > peak);
                        let floor = start.checked_sub(n.raw + old_charge).unwrap();
                        pressured_floor = Some(floor);
                        let factories = allocation_factories_for_test();
                        pressure = Some(pad_to(&budget, start));
                        let projected = quote.construct_experiment_observed_for_test(
                            (short == 0).then_some(NATIVE_CAP));
                        if short == 1 {
                            // Payload growth succeeded; inline admission alone
                            // refused before Run's first (span) factory.
                            assert!(matches!(projected, Err(json::Error::Native(N::Resource))));
                            assert_eq!(allocation_factories_for_test(), factories);
                            peak = start + growth;
                            assert_eq!(peak, NATIVE_CAP - inline + 1);
                            native(&budget, floor, peak);
                            return projected;
                        }

                        let out = projected.unwrap();
                        assert!(allocation_factories_for_test() > factories);
                        assert_eq!(std::mem::size_of_val(&out), output_size);
                        assert_eq!(out.charged_bytes(), charged);
                        assert_eq!(out.charged_bytes() - old_charge, delta);
                        assert_eq!(out.payload().raw(), RAW);
                        assert_eq!(out.payload().raw().as_ptr(), raw_pointer);
                        assert_eq!(out.payload().raw_capacity(), RAW.len());
                        assert!(std::ptr::eq(out.budget(), budget.budget()));
                        assert_eq!(out.payload().c9_work(), work.total);
                        peak = NATIVE_CAP;
                        native(&budget, NATIVE_CAP, peak);
                        Ok(out)
                    });

                ledger(&admission, w.j, CAP, short == 1);
                assert!(!admission.byte_ingress_configured_for_test());
                if short == 1 {
                    assert!(matches!(result, Err(O::Factory)));
                } else {
                    let out = result.unwrap(); // Value retired; projected owner made it through the guard.
                    native(&budget, NATIVE_CAP, peak);
                    drop(out);
                }
                let pressure = pressure.unwrap();
                native(&budget, pressured_floor.unwrap(), peak);
                drop(pressure);
                native(&budget, b + n.reserved, peak);
                drop(phase);
                native(&budget, b + n.resident, peak);
                drop(admission);
                drop(terminal);
                native(&budget, b, peak);
            }
        }

        fn assert_driver_retain_refusal(w: WorkTotals, n: &Native, cap: u64, config: Bytes) {
            let (budget, b) = n.fresh();
            let mut owner = A::vacant();
            APPEND_NATIVE_ACQUISITIONS.with(|counts| counts.set([0; 3]));
            let _debits = observe_debits();
            let limit = cap.min(CAP);

            let (result, trace) = drive_with_config(&budget, &mut owner, cap, RAW, config);
            assert_eq!(trace, RetainTrace { calls: 1, last: Some((Some((w.j, limit, false)), RETAIN_REFUSAL)) });
            assert_eq!(result, Err(D::Bounds));
            latest_debit(Some(ALLOWANCE));
            no_suffix(&owner, n);
            assert!(owner.attempt_charge.is_none());
            let admission = owner.admission.as_ref().unwrap();
            ledger(admission, w.j, limit, true);
            assert!(!admission.byte_ingress_configured_for_test());
            // Raw refusal is sampled directly before mapping; the returned
            // owner and source-order test establish the cut, not BI entry counts.
            let peak = budget.budget().admitted_peak_bytes();
            let minimum = sum(&[b, n.reserved, n.raw, WORKING, size_of::<PV>()]);
            assert!((minimum.max(b + n.copy_peak)..=b + n.envelope).contains(&peak));
            native(&budget, b + n.resident, peak);

            // Retry on the SAME budget: terminal is charged transiently before
            // sticky Entered rejects. No new source debit or resident lease.
            let retry_peak = peak.max(sum(&[b, n.resident, n.terminal]));
            assert!(retry_peak < NATIVE_CAP);
            assert_eq!(drive_with_config(&budget, &mut owner, cap, RAW, config),
                (Err(D::Binding), RetainTrace::default()));
            latest_debit(None);
            no_suffix(&owner, n);
            assert!(owner.attempt_charge.is_none());
            let admission = owner.admission.as_ref().unwrap();
            ledger(admission, w.j, limit, true);
            assert!(!admission.byte_ingress_configured_for_test());
            native(&budget, b + n.resident, retry_peak);
            drop(owner);
            native(&budget, b, retry_peak);
        }

        #[test]
        fn seeded_append_frozen_driver_first_raw_retain_refusal() {
            assert_driver_retain_refusal(work_totals(), &Native::new(), u64::MAX, STAGE_S_GENUINE_CONFIG);
        }

        #[test]
        fn seeded_append_frozen_driver_retain_refuses_on_both_sides_of_local_query_cut() {
            let w = work_totals();
            let n = Native::new();
            // Even enough work for the second local query cannot pass the
            // driver's earlier retain gate. Malformed config stays unreached.
            for cap in [w.t - 1, w.t] {
                assert_driver_retain_refusal(w, &n, cap, b"{");
            }
        }

        #[test]
        fn seeded_append_frozen_driver_seed_short_and_malformed_stop_before_retain() {
            let w = work_totals();
            let n = Native::new();
            let _debits = observe_debits();
            for (cap, raw) in [(w.s - 1, RAW), (u64::MAX, &b"{"[..])] {
                let (budget, b) = n.fresh();
                let mut owner = A::vacant();
                APPEND_NATIVE_ACQUISITIONS.with(|counts| counts.set([0; 3]));
                assert_eq!(drive(&budget, &mut owner, cap, raw), (Err(D::Binding), RetainTrace::default()));
                no_suffix(&owner, &n);
                let peak = if cap < w.s {
                    latest_debit(None);
                    assert!(owner.admission.is_none());
                    assert_eq!(owner.attempt_charge.as_ref().unwrap().payload_bytes(), ATTEMPT);
                    native(&budget, sum(&[b, n.terminal, ATTEMPT, size_of::<Q>()]), b + n.pre_root);
                    b + n.pre_root
                } else {
                    latest_debit(Some(ALLOWANCE));
                    let malformed_used = w.j.checked_sub(188u64.checked_mul(161_024).unwrap()).unwrap();
                    ledger(owner.admission.as_ref().unwrap(), malformed_used, CAP, true);
                    assert!(owner.attempt_charge.is_none());
                    let copy_peak = sum(&[b, n.working, size_of::<OwnedCharged<Vec<u8>>>(), 2]);
                    native(&budget, b + n.resident, copy_peak);
                    copy_peak
                };
                drop(owner);
                native(&budget, b, peak);
            }
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Stop { Seed, Reserve, Query1, Body, Allowance, Query2, Success }

        // Raw calls to the same source APIs, but deliberately NO AppendResident,
        // retain gate, configuration acquisition, or second working lease.
        fn local_two_queries(budget: &OwnedBudget, b: usize, n: &Native, w: WorkTotals,
            cap: u64, stop: Stop) {
            let limit = cap.min(CAP);
            let terminal = budget.charge_external(n.terminal_payload).unwrap();
            native(budget, b + n.terminal, b + n.terminal);
            let root = budget.charge_external(ROOT).unwrap();
            native(budget, b + n.root_unbuilt, b + n.root_unbuilt);
            let attempt = budget.charge_external(ATTEMPT).unwrap();
            native(budget, b + n.pre_root, b + n.pre_root);
            let seed = Admission::new_append_s(root, workload(), cap);
            latest_debit(None);
            if stop == Stop::Seed {
                assert!(matches!(seed, Err(O::Work))); // no admission, thus no ledger to sample
                native(budget, sum(&[b, n.terminal, ATTEMPT, size_of::<Q>()]), b + n.pre_root);
                return;
            }
            let mut admission = seed.unwrap();
            ledger(&admission, w.s, limit, false);
            native(budget, b + n.reserved, b + n.reserved);
            let reserve = admission.reserve_byte_ingress_stage_s(attempt, &terminal);
            latest_debit(None); // enter_attempt is not PrimitiveAttempt::debit
            if stop == Stop::Reserve {
                assert!(matches!(reserve, Err(O::Work)));
                ledger(&admission, w.s, limit, true);
                native(budget, b + n.resident, b + n.reserved);
                return;
            }
            let mut phase = reserve.unwrap();
            ledger(&admission, w.r, limit, false);
            native(budget, b + n.reserved, b + n.reserved);
            let first = phase.byte_ingress_working_bytes(&admission, &terminal);
            latest_debit(Some(w.query));
            native(budget, b + n.reserved, b + n.reserved);
            if stop == Stop::Query1 {
                assert_eq!(first, Err(O::Work));
                ledger(&admission, w.r, limit, true);
                return;
            }
            let first = first.unwrap();
            assert_eq!(first, WORKING);
            ledger(&admission, w.q, limit, false);
            let working = budget.charge_external(first).unwrap();
            assert_eq!(working.charged_bytes(), sum(&[WORKING, size_of::<Q>()]));
            ledger(&admission, w.q, limit, false);
            native(budget, b + n.working, b + n.working);

            let imported = phase.import_experiment(&admission, budget, &terminal, RAW, working);
            // The last attempted debit plus usage and peak distinguish the two
            // internal failure sites: body (no copy) vs allowance (copy retired).
            latest_debit(Some(if stop == Stop::Body { w.body } else { ALLOWANCE }));
            if matches!(stop, Stop::Body | Stop::Allowance) {
                assert!(matches!(imported, Err(O::Work)));
                let (used, peak) = if stop == Stop::Body { (w.q, n.working) } else { (w.i, n.copy_peak) };
                ledger(&admission, used, limit, true);
                native(budget, b + n.reserved, b + peak);
                return;
            }
            let e = imported.unwrap();
            ledger(&admission, w.j, limit, false);
            let raw_owner = e.payload().raw_owner();
            assert_eq!(raw_owner.charged_bytes(), n.raw);
            assert!(std::ptr::eq(raw_owner.budget(), budget.budget()));
            assert!(std::ptr::eq(e.budget(), budget.budget()));
            // The checked quote's required payload is a measurement used in
            // the charge formula, not the observed charge used as its own oracle.
            let required = e.payload().resources().required_working_payload;
            assert!(required > 0 && required <= JSON_PAYLOAD_CEILING);
            let e_charge = sum(&[required.max(WORKING), size_of::<PV>()]);
            assert_eq!(e.charged_bytes(), e_charge);
            let live = sum(&[b, n.reserved, n.raw, e_charge]);
            let peak = live.max(b + n.copy_peak);
            native(budget, live, peak);

            let second = phase.byte_ingress_working_bytes(&admission, &terminal);
            latest_debit(Some(w.query));
            if stop == Stop::Query2 {
                assert_eq!(second, Err(O::Work));
                ledger(&admission, w.j, limit, true);
            } else {
                assert_eq!(stop, Stop::Success);
                assert_eq!(second, Ok(WORKING));
                ledger(&admission, w.t, limit, false);
            }
            native(budget, live, peak); // query returns a scalar, never a lease
            assert_eq!(e.payload().raw(), RAW); // E still local on BOTH query outcomes
            drop(e);
            native(budget, b + n.reserved, peak);
            let (used, burned) = if stop == Stop::Query2 { (w.j, true) } else { (w.t, false) };
            ledger(&admission, used, limit, burned);
            drop(phase);
            ledger(&admission, used, limit, true); // successful query did not commit the attempt
            native(budget, b + n.resident, peak);
            drop(admission);
            native(budget, b + n.terminal, peak);
            drop(terminal);
            native(budget, b, peak);
        }

        #[test]
        fn seeded_append_frozen_local_e_two_query_thresholds() {
            let w = work_totals();
            let n = Native::new();
            let _debits = observe_debits();
            for (cap, stop) in [
                (w.s - 1, Stop::Seed), (w.s, Stop::Reserve), (w.r - 1, Stop::Reserve),
                (w.r, Stop::Query1), (w.q - 1, Stop::Query1), (w.q, Stop::Body),
                (w.i - 1, Stop::Body), (w.i, Stop::Allowance), (w.j - 1, Stop::Allowance),
                (w.t - 1, Stop::Query2), (w.t, Stop::Success), (u64::MAX, Stop::Success),
            ] {
                let (budget, b) = n.fresh();
                local_two_queries(&budget, b, &n, w, cap, stop);
                assert_eq!(budget.budget().used_bytes(), b, "baseline after {stop:?} at cap {cap}");
            }
        }
    }

    #[test]
    fn seeded_append_sponsored_source_custody_and_foreign_root_refusal() {
        let budget=OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
        let old=stage_s_returning_owner(&budget);
        let foreign=stage_s_returning_owner(&budget);
        let admission=old.admission.as_ref().unwrap();
        let funded=old.source.as_ref().unwrap();
        let foreign_funded=foreign.source.as_ref().unwrap();
        let first=Admission::append_plan_for_test(funded);
        let second=Admission::append_plan_for_test(foreign_funded);
        assert!(std::ptr::eq(first.budget(),second.budget()));
        assert!(!first.same_origin(second) && !first.same_plan(second));
        assert!(Admission::append_configured_for_test(first) && Admission::append_configured_for_test(second));
        let before=admission.append_ledger_for_test().unwrap();
        assert_eq!(admission.check_append_install(funded),Ok(()));
        assert_eq!(admission.check_append_install(foreign_funded),Err(O::Counter));
        assert_eq!(admission.append_ledger_for_test().unwrap(),before);
        drop(foreign);

        let limits=stage_s_test_limits();
        let working=budget.charge_external(first.lower_bootstrap_bytes(limits).unwrap()).unwrap();
        let derived=first.lower(working,Work {batch:1,max_input_tokens:1,max_new_tokens:2},limits).unwrap();
        assert!(first.same_origin(&derived) && !first.same_plan(&derived));
        assert!(Admission::append_configured_for_test(&derived));
        let before=admission.append_ledger_for_test().unwrap();
        assert_eq!(admission.check_append_plan_for_test(first),Ok(()));
        assert_eq!(admission.check_append_plan_for_test(&derived),Err(O::Counter));
        assert_eq!(admission.append_ledger_for_test().unwrap(),before);
        drop(derived);

        // Old-source/cover/Stage-S-terminal observation, not append progress.
        let terminal=old.terminal.as_ref().unwrap().charged_bytes();
        original::stage_s_test_watch(&budget);
        drop(old);
        let events=original::stage_s_test_events();
        let p=events.iter().position(|e|e.0==1).unwrap();
        let c=events.iter().position(|e|e.0==0).unwrap();
        let grant=events.iter().position(|e|e.0==2).unwrap();
        assert!(p<c && c<grant);
        for i in [p,c,grant] {assert!(events[i].1>terminal);}
        original::stage_s_test_stop_watch();
    }
}

#[test]
fn stage_s_actual_owner_nominal_and_abi_record() {
    let caller = stage_s_caller_oracle();
    assert_eq!(caller.bytes, candidate::STAGE_S_CALLER_BYTES);
    assert_eq!(caller.largest, candidate::STAGE_S_CALLER_NOMINAL);
    caller.assert_no_row_omission(candidate::STAGE_S_CALLER_BYTES);
    let expected = caller.largest.max(candidate::GEOMETRY_BOUNDED_NOMINAL_MAX).max(original::STAGE_S_SOURCE_NOMINAL);
    assert_eq!(expected, super::STAGE_S_NOMINAL_MAX);
    assert_eq!(expected, crate::replicated_decoder::STAGE_S_NOMINAL_MAX);
    let bytes = sum(&[Admission::byte_ingress_terminal_bytes(), candidate::GEOMETRY_BOUNDED_CONTROL_BYTES,
        caller.bytes, original::STAGE_S_SOURCE_BYTES]);
    assert_eq!(bytes, candidate::STAGE_S_TERMINAL_PAYLOAD);
    println!("Stage S ABI pointer_width={} Ue={} TerminalPayload={} RootPayload={} AttemptPayload={} Seed={} G={} Visits={} FirstDebit={}",
        usize::BITS, expected, bytes, original::STAGE_S_ROOT_PAYLOAD, original::STAGE_S_ATTEMPT_PAYLOAD,
        original::STAGE_S_INITIAL_SEED, original::STAGE_S_REPRICED_G, original::STAGE_S_FIRST_VISITS,
        original::STAGE_S_FIRST_VISITS.checked_add(1).unwrap());
    // Actual catch/capture/outer-return cells belong to these tests, never G.
    let test_boundary = sum(&[
        size_of::<Box<dyn std::any::Any + Send>>(),
        size_of::<Result<(),Box<dyn std::any::Any + Send>>>(),
        size_of::<(&mut super::StageSOwner, &OwnedBudget, Work, u64, Bytes, Bytes)>(),
        size_of::<std::panic::AssertUnwindSafe<(&mut super::StageSOwner,)>>(),
        size_of::<super::StageSOwner>(), size_of::<Result<super::StageSOwner,O>>(),
    ]);
    assert!(test_boundary > 0);
}

fn stage_s_test_limits() -> Lim {
    Lim { expansion: Expansion { max_layers: 8, max_feature_width: 128, max_attention_heads: 8,
        max_vocabulary: 128, max_tensor_elements: 32768 },
        factory: Factory { max_operations_per_phase: 256, max_string_bytes: 1024,
            max_attribute_nodes: 32768, max_retained_strings: 1 << 20, max_factory_bytes: 64 << 20 },
        max_work: original::BOOTSTRAP_SOURCE_WORK,
        max_working_payload: pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES }
}

// Test sponsor only: normal existing native preparation, not a claim that the
// Stage S initial entry fits. No ledger rewrite, larger cap, replacement Context,
// extracted source, fabricated grant or extra owning observer Arc is used.
fn stage_s_returning_owner(budget: &OwnedBudget) -> super::StageSOwner {
    let mut owner = const { super::StageSOwner::vacant() };
    owner.terminal = Some(budget.charge_external(candidate::STAGE_S_TERMINAL_PAYLOAD).unwrap());
    owner.phase = super::StageSPhase::Entered;
    let (admission, prepared, mut working, cover) = original::stage_s_fixture(budget);
    let request = super::request_source_limits(2).unwrap();
    let additional = request.control_bytes.checked_sub(original::request_source_control_bytes().unwrap()).unwrap();
    working.resize_payload(working.payload_bytes().checked_add(additional).unwrap()).unwrap();
    owner.admission = Some(admission); owner.cover = Some(cover);
    original::consume_stage_s::<{64 << 20}>(owner.admission.as_ref().unwrap(), prepared, working,
        stage_s_test_limits(), request, owner.cover.as_mut().unwrap(), &mut owner.source).unwrap();
    owner
}

#[test]
fn stage_s_real_payload_survives_success_return_and_whole_owner_move() {
    let budget = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let owner = stage_s_returning_owner(&budget);
    assert!(original::stage_s_test_same_root(owner.admission.as_ref().unwrap(), owner.source.as_ref().unwrap()));
    let terminal = owner.terminal.as_ref().unwrap().charged_bytes();
    let before = budget.budget().used_bytes();
    original::stage_s_test_watch(&budget);
    let escaped = { let moved = owner; moved };
    assert!(original::stage_s_test_events().is_empty());
    assert!(escaped.source.is_some());
    drop(escaped);
    let events = original::stage_s_test_events();
    let payload = events.iter().position(|event| event.0 == 1).unwrap();
    let context = events.iter().position(|event| event.0 == 0).unwrap();
    let grant = events.iter().position(|event| event.0 == 2).unwrap();
    assert!(payload < context && context < grant, "{events:?}");
    assert!(events[grant].1 > terminal, "cover, terminal and grant charge still resident");
    assert!(budget.budget().used_bytes() < before);
    original::stage_s_test_stop_watch();
}

#[test]
fn stage_s_occupied_owner_foreign_external_budget_cannot_overwrite_or_retry() {
    let budget = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let foreign = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let mut owner = stage_s_returning_owner(&budget);
    let used = budget.budget().used_bytes();
    let foreign_used = foreign.budget().used_bytes();
    assert_eq!(super::prepare_stage_s(&foreign, Work { batch: 1, max_input_tokens: 4, max_new_tokens: 2 },
        u64::MAX, b"{}", b"{}", &mut owner), Err(D::Binding));
    assert_eq!(used, budget.budget().used_bytes()); assert_eq!(foreign_used, foreign.budget().used_bytes());
    assert!(original::stage_s_test_same_root(owner.admission.as_ref().unwrap(), owner.source.as_ref().unwrap()));
    assert!(owner.cover.is_some() && owner.terminal.is_some());
}

#[test]
fn stage_s_external_exact_terminal_floor_one_short_and_seed_refusal_resident() {
    let probe = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let initial = probe.budget().used_bytes();
    drop(probe);
    let floor = sum(&[initial, candidate::STAGE_S_TERMINAL_PAYLOAD, size_of::<OwnedExternalCharge>()]);
    for limit in [floor - 1, floor] {
        let budget = OwnedBudget::new(limit).unwrap();
        let mut owner = const { super::StageSOwner::vacant() };
        assert!(super::prepare_stage_s(&budget, Work { batch: 1, max_input_tokens: 4, max_new_tokens: 2 },
            original::STAGE_S_INITIAL_SEED - 1, b"{}", b"{}", &mut owner).is_err());
        assert!(owner.admission.is_none() && owner.source.is_none() && owner.cover.is_none());
        if limit < floor {
            assert!(owner.terminal.is_none()); assert!(matches!(owner.phase, super::StageSPhase::Fresh));
        } else {
            assert!(owner.terminal.is_some()); assert!(matches!(owner.phase, super::StageSPhase::Entered));
            assert!(owner.root_charge.is_none());
        }
    }
    let budget = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let mut owner = const { super::StageSOwner::vacant() };
    assert_eq!(super::prepare_stage_s(&budget, Work { batch: 1, max_input_tokens: 4, max_new_tokens: 2 },
        original::STAGE_S_INITIAL_SEED - 1, b"{}", b"{}", &mut owner), Err(D::Binding));
    assert!(owner.admission.is_none() && owner.terminal.is_some() && owner.attempt_charge.is_some());
    assert!(owner.root_charge.is_none());
    let used = budget.budget().used_bytes();
    assert_eq!(super::prepare_stage_s(&budget, Work { batch: 1, max_input_tokens: 4, max_new_tokens: 2 },
        u64::MAX, b"{}", b"{}", &mut owner), Err(D::Binding));
    assert_eq!(budget.budget().used_bytes(), used);
}

// Shared immutable genuine-entry fixture; diagnostic and regression use exactly
// the same bytes, without source-text inspection or a separate verifier.
const STAGE_S_GENUINE_CONFIG: &[u8] = br#"{"model_type":"qwen2","hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":7,"max_position_embeddings":8,"hidden_act":"silu","rms_norm_eps":0.000001,"rope_theta":10000,"tie_word_embeddings":true,"use_sliding_window":false}"#;
const STAGE_S_GENUINE_EXPERIMENT: &[u8] = br#"{"budget":{"max_input_tokens":4,"max_new_tokens":2},"pipeline":{"components":{"linear":{"params":{"weights":"public","range_policy":"checked","storage":"compact","max_abs_activation":1}}}}}"#;

#[test]
fn stage_s_external_borrowed_bytes_entry_never_replaces_or_resets_owner() {
    const CONFIG: &[u8] = STAGE_S_GENUINE_CONFIG;
    const EXPERIMENT: &[u8] = STAGE_S_GENUINE_EXPERIMENT;
    let budget = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let mut owner = const { super::StageSOwner::vacant() };
    let result = super::prepare_stage_s(&budget, Work { batch: 1, max_input_tokens: 4, max_new_tokens: 2 },
        u64::MAX, EXPERIMENT, CONFIG, &mut owner);
    assert_eq!(result, Ok(()));
    assert!(matches!(owner.phase, super::StageSPhase::Entered));
    assert!(owner.source.is_some() && owner.admission.is_some() && owner.cover.is_some()
        && owner.terminal.is_some());
    assert!(owner.root_charge.is_none() && owner.attempt_charge.is_none());
    assert!(original::stage_s_test_same_root(owner.admission.as_ref().unwrap(), owner.source.as_ref().unwrap()));
    let ledger = original::stage_s_test_ledger(owner.admission.as_ref().unwrap());
    assert_eq!(ledger.2, original::BOOTSTRAP_SOURCE_WORK);
    assert_eq!(ledger.2, 1_000_000_000_000);
    assert!(ledger.1 > 0 && ledger.1 <= ledger.2 && !ledger.3);
    let source = owner.source.as_ref().unwrap() as *const _;
    let before = budget.budget().used_bytes();
    assert_eq!(super::prepare_stage_s(&budget, Work { batch: 1, max_input_tokens: 4, max_new_tokens: 2 },
        u64::MAX, EXPERIMENT, CONFIG, &mut owner), Err(D::Binding));
    assert_eq!(budget.budget().used_bytes(), before);
    assert_eq!(original::stage_s_test_ledger(owner.admission.as_ref().unwrap()), ledger);
    assert_eq!(owner.source.as_ref().unwrap() as *const _, source);
    assert!(original::stage_s_test_same_root(owner.admission.as_ref().unwrap(), owner.source.as_ref().unwrap()));
    assert!(owner.cover.is_some() && owner.terminal.is_some()
        && owner.root_charge.is_none() && owner.attempt_charge.is_none());
}

#[test]
fn stage_s_genuine_success_return_and_whole_owner_move_preserve_drop_order() {
    // Tiny one-layer fixture only: this asserts genuine entry/custody, not
    // trained-model fit. No sponsored returning-owner fixture or ledger repair.
    let budget = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let owner = {
        let mut owner = const { super::StageSOwner::vacant() };
        assert_eq!(super::prepare_stage_s(&budget,
            Work { batch: 1, max_input_tokens: 4, max_new_tokens: 2 }, u64::MAX,
            STAGE_S_GENUINE_EXPERIMENT, STAGE_S_GENUINE_CONFIG, &mut owner), Ok(()));
        owner
    };
    assert!(owner.source.is_some() && owner.admission.is_some() && owner.cover.is_some()
        && owner.terminal.is_some());
    assert!(owner.root_charge.is_none() && owner.attempt_charge.is_none());
    assert!(original::stage_s_test_same_root(owner.admission.as_ref().unwrap(), owner.source.as_ref().unwrap()));
    let ledger = original::stage_s_test_ledger(owner.admission.as_ref().unwrap());
    assert_eq!(ledger.2, original::BOOTSTRAP_SOURCE_WORK);
    assert!(ledger.1 > 0 && ledger.1 <= ledger.2 && !ledger.3);
    let terminal = owner.terminal.as_ref().unwrap().charged_bytes();
    let resident = budget.budget().used_bytes();
    original::stage_s_test_watch(&budget);
    // Watch adds a native Budget handle, never an owning Context Arc. Account
    // for its own charge separately when checking all owner payload retires.
    let observer = budget.budget().used_bytes().checked_sub(resident).unwrap();
    let escaped = { let moved = owner; moved };
    assert!(original::stage_s_test_events().is_empty());
    assert_eq!(original::stage_s_test_ledger(escaped.admission.as_ref().unwrap()), ledger);
    assert!(original::stage_s_test_same_root(escaped.admission.as_ref().unwrap(), escaped.source.as_ref().unwrap()));
    assert_eq!(budget.budget().used_bytes(), resident.checked_add(observer).unwrap());
    drop(escaped);
    let events = original::stage_s_test_events();
    let payload = events.iter().position(|event| event.0 == 1).unwrap();
    let context = events.iter().position(|event| event.0 == 0).unwrap();
    let grant = events.iter().position(|event| event.0 == 2).unwrap();
    assert!(payload < context && context < grant, "{events:?}");
    // Cover, terminal and the grant's own charge remain during grant retirement.
    // Use only a strict resident lower bound, not an invented cover tariff.
    let guards = sum(&[baseline, observer, terminal, size_of::<original::EarlyRequestCover>()]);
    for event in [payload, context, grant] {
        assert!(events[event].1 > guards, "resident charge coverage: {events:?}");
    }
    assert_eq!(budget.budget().used_bytes(), baseline.checked_add(observer).unwrap());
    original::stage_s_test_stop_watch();
    assert_eq!(budget.budget().used_bytes(), baseline, "no owner payload remains after watcher retires");
}

#[test]
fn stage_s_outer_resident_owner_spans_real_error_and_factory_unwind_after_cover() {
    const GOOD: &[u8] = br#"{"model_type":"qwen2","hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":7,"max_position_embeddings":8,"hidden_act":"silu","rms_norm_eps":0.000001,"rope_theta":10000,"tie_word_embeddings":true,"use_sliding_window":false}"#;
    const BAD: &[u8] = br#"{"model_type":"qwen2","hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":7,"max_position_embeddings":8,"hidden_act":"silu","rms_norm_eps":-1,"rope_theta":10000,"tie_word_embeddings":true,"use_sliding_window":false}"#;
    for unwind in [false,true] {
        let budget = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
        let mut owner = const { super::StageSOwner::vacant() };
        owner.terminal = Some(budget.charge_external(candidate::STAGE_S_TERMINAL_PAYLOAD).unwrap());
        owner.phase = super::StageSPhase::Entered;
        let (admission,prepared,mut working,cover) = original::stage_s_fixture_raw(&budget,if unwind { GOOD } else { BAD });
        let request = super::request_source_limits(2).unwrap();
        let additional = request.control_bytes.checked_sub(original::request_source_control_bytes().unwrap()).unwrap();
        working.resize_payload(working.payload_bytes().checked_add(additional).unwrap()).unwrap();
        owner.admission = Some(admission); owner.cover = Some(cover);
        original::stage_s_test_watch(&budget);
        if unwind { original::stage_s_test_arm_factory_unwind(); }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            original::consume_stage_s::<{64 << 20}>(owner.admission.as_ref().unwrap(),prepared,working,
                stage_s_test_limits(),request,owner.cover.as_mut().unwrap(),&mut owner.source)
                .map_err(|_| D::Binding)
        }));
        if unwind { assert!(result.is_err()); }
        else { assert!(matches!(&result,Ok(Err(D::Binding)))); }
        assert!(owner.source.is_none());
        assert!(owner.admission.is_some() && owner.cover.is_some() && owner.terminal.is_some());
        assert!(original::stage_s_test_events().iter().all(|event| event.0 != 0), "resident admission keeps actual Context alive through catch result");
        let terminal = owner.terminal.as_ref().unwrap().charged_bytes();
        assert!(budget.budget().used_bytes() > terminal);
        drop(result); // panic payload retires while all resident guards remain
        assert!(owner.cover.is_some() && owner.terminal.is_some());
        drop(owner);
        let events = original::stage_s_test_events();
        assert!(events.iter().any(|event| event.0 == 0 && event.1 > terminal));
        original::stage_s_test_stop_watch();
    }
}

#[test]
fn stage_s_outer_residence_before_cover_on_initial_error_and_unwind() {
    for unwind in [false,true] {
        let budget = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
        let mut owner = const { super::StageSOwner::vacant() };
        owner.terminal = Some(budget.charge_external(candidate::STAGE_S_TERMINAL_PAYLOAD).unwrap());
        owner.phase = super::StageSPhase::Entered;
        // Genuine native preparation is an explicit test sponsor. Refuse/unwind
        // before installing its cover into the outer owner, retaining admission.
        let (admission,prepared) = original::stage_s_pre_cover_fixture(&budget);
        owner.admission = Some(admission);
        original::stage_s_test_watch(&budget);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(),D> {
            let _prepared = prepared;
            if unwind { panic!("test-sponsored pre-cover boundary"); }
            Err(D::Binding)
        }));
        if unwind { assert!(result.is_err()); } else { assert!(matches!(&result,Ok(Err(D::Binding)))); }
        assert!(owner.admission.is_some() && owner.terminal.is_some() && owner.cover.is_none());
        assert!(original::stage_s_test_events().iter().all(|event| event.0 != 0));
        drop(result);
        let terminal = owner.terminal.as_ref().unwrap().charged_bytes();
        drop(owner);
        assert!(original::stage_s_test_events().iter().any(|event| event.0 == 0 && event.1 > terminal));
        original::stage_s_test_stop_watch();
    }
}

// Diagnostic scaffolding, prints, scalar observations and assertions are
// explicitly unpriced. This is neither funding nor an end-to-end custody proof.
struct StageSDebitObservation;
impl Drop for StageSDebitObservation {
    fn drop(&mut self) { original::stage_s_test_observe_debits(false); }
}

fn stage_s_raw_checkpoint<T, E: std::fmt::Debug>(
    step_id: u8, domain: &str, result: &Result<T, E>, admission: Option<&Admission>,
    previous: &mut Option<(usize, u64, u64, bool)>,
) {
    let attempted = original::stage_s_test_take_latest_debit();
    let current = admission.map(original::stage_s_test_ledger);
    println!("Stage S raw step_id={step_id} domain={domain} raw_error={:?} raw_discriminant={:?} ledger.used={:?} ledger.limit={:?} ledger.burned={:?} attempted_debit={attempted:?}",
        result.as_ref().err(), result.as_ref().err().map(std::mem::discriminant),
        current.map(|(_, used, _, _)| used), current.map(|(_, _, limit, _)| limit),
        current.map(|(_, _, _, burned)| burned));
    if let Some((root, used, limit, burned)) = current {
        assert_eq!(limit, original::BOOTSTRAP_SOURCE_WORK, "unchanged clamped cap");
        assert!(used <= limit);
        if let Some((old_root, old_used, old_limit, old_burned)) = *previous {
            assert_eq!(root, old_root, "one original root; no replacement");
            assert_eq!(limit, old_limit, "no cap increase or reset");
            assert!(used >= old_used, "no credit/refund/reset");
            assert!(!old_burned || burned, "burn is sticky");
        } else {
            assert_eq!(used, original::STAGE_S_INITIAL_SEED);
            assert!(!burned);
        }
        *previous = current;
    } else {
        assert!(previous.is_none(), "root cannot disappear between checkpoints");
    }
}

#[test]
fn stage_s_genuine_fixture_first_raw_refusal_no_authority_repair() {
    const CONFIG: &[u8] = STAGE_S_GENUINE_CONFIG;
    const EXPERIMENT: &[u8] = STAGE_S_GENUINE_EXPERIMENT;
    assert_eq!(original::STAGE_S_INITIAL_SEED, 218_933_705_216);
    assert_eq!(original::STAGE_S_FIRST_VISITS.checked_add(1), Some(481_594_926_849));
    assert_eq!(1_000_000_000_000u64.checked_sub(218_933_705_216 + 481_594_926_849), Some(299_471_367_935));

    original::stage_s_test_observe_debits(true);
    let _observation = StageSDebitObservation; // reset even on assertion unwind
    let mut previous = None;
    // Every call keeps its native result until printed, BEFORE decoder mapping.
    // First Err returns immediately: no retry, adaptation or repaired authority.
    macro_rules! boundary {
        ($step:expr, $domain:literal, $admission:expr, $call:expr) => {{
            let result = $call;
            stage_s_raw_checkpoint($step, $domain, &result, $admission, &mut previous);
            match result { Ok(value) => value, Err(_) => return }
        }};
    }
    let budget = boundary!(0, "native:OwnedBudget::new", None,
        OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES));
    let workload = Work { batch: 1, max_input_tokens: 4, max_new_tokens: 2 };
    let mut owner = const { super::StageSOwner::vacant() };
    let terminal = boundary!(1, "native:terminal", owner.admission.as_ref(),
        budget.charge_external(candidate::STAGE_S_TERMINAL_PAYLOAD));
    assert!(matches!(owner.phase, super::StageSPhase::Fresh));
    assert!(owner.admission.is_none() && owner.source.is_none() && owner.cover.is_none()
        && owner.root_charge.is_none() && owner.attempt_charge.is_none() && owner.terminal.is_none());
    owner.terminal = Some(terminal);
    owner.phase = super::StageSPhase::Entered;
    owner.root_charge = Some(boundary!(2, "native:root", owner.admission.as_ref(),
        budget.charge_external(original::STAGE_S_ROOT_PAYLOAD)));
    owner.attempt_charge = Some(boundary!(3, "native:attempt", owner.admission.as_ref(),
        budget.charge_external(original::STAGE_S_ATTEMPT_PAYLOAD)));
    let root_charge = owner.root_charge.take().unwrap();
    owner.admission = Some(boundary!(4, "source:new_stage_s", owner.admission.as_ref(),
        Admission::new_stage_s(root_charge, workload, u64::MAX)));
    // Constructor's returned root becomes observable only after installation.
    stage_s_raw_checkpoint(5, "source:seed_resident", &Ok::<(), O>(()),
        owner.admission.as_ref(), &mut previous);
    let attempt_charge = owner.attempt_charge.take().unwrap();
    let admission = owner.admission.as_mut().unwrap();
    let terminal = owner.terminal.as_ref().unwrap();
    let mut phase = boundary!(6, "source:reserve_byte_ingress_stage_s", Some(&*admission),
        admission.reserve_byte_ingress_stage_s(attempt_charge, terminal));
    let bytes = boundary!(7, "source:experiment_working_bytes", Some(&*admission),
        phase.byte_ingress_working_bytes(admission, terminal));
    let working = boundary!(8, "native:experiment_working", Some(&*admission), budget.charge_external(bytes));
    let experiment = boundary!(9, "source:import_experiment", Some(&*admission),
        phase.import_experiment(admission, &budget, terminal, EXPERIMENT, working));
    let bytes = boundary!(10, "source:configuration_working_bytes", Some(&*admission),
        phase.byte_ingress_working_bytes(admission, terminal));
    let working = boundary!(11, "native:configuration_working", Some(&*admission), budget.charge_external(bytes));
    let prepared = boundary!(12, "source:acquire_configuration", Some(&*admission),
        phase.acquire_configuration(admission, &budget, terminal, CONFIG, working));
    let (limits, storage) = boundary!(13, "decoder:bootstrap_choice", Some(&*admission),
        source_policy::bootstrap_choice(&experiment, &prepared, None, workload));
    boundary!(14, "decoder:compact_storage", Some(&*admission),
        if storage == Storage::Compact { Ok(()) } else { Err(D::Binding) });
    let request = boundary!(15, "decoder:request_source_limits", Some(&*admission),
        super::request_source_limits(workload.max_new_tokens));
    let bytes = boundary!(16, "source:request_bootstrap_bytes_bounded", Some(&*admission),
        admission.request_bootstrap_bytes_bounded(&prepared, limits, request));
    let mut working = boundary!(17, "native:request_working", Some(&*admission), budget.charge_external(bytes));
    owner.cover = Some(boundary!(18, "source:reserve_request_cover_bounded", Some(&*admission),
        admission.reserve_request_cover_bounded(&prepared, &mut working)));
    let admission = owner.admission.as_ref().unwrap();
    let cover = owner.cover.as_mut().unwrap();
    boundary!(19, "source:consume_stage_s", Some(admission),
        original::consume_stage_s::<{crate::replicated_decoder::MAX_PROGRAM_BYTES}>(
            admission, prepared, working, limits, request, cover, &mut owner.source));
    assert!(original::stage_s_test_same_root(admission, owner.source.as_ref().unwrap()));
    println!("Stage S raw reached final boundary without refusal; no success was assumed");
}
