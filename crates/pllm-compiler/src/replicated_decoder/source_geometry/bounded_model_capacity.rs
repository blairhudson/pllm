//! Inactive bounded terminal supplement. No payer, routing, or fit authority.
use crate::original_source::{self, fixed_add, fixed_max, fixed_mul, fixed_u64};
use pllm_garble::shared_allocation::{Budget, OwnedBudget, OwnedCharged, OwnedExternalCharge, Error as N};
use pllm_models::{DecoderWorkload as Work, SourceScalarSummary as Sum, SourceScalarSummaryError as SumErr};
use std::{array::IntoIter, convert::Infallible, mem::size_of, ops::ControlFlow};
use crate::replicated_decoder::{Error as D, sdk::{SourceStorage as Storage, SourceStorageError as StorageErr}};
use crate::replicated_decoder::{sdk, source_policy};

type O = original_source::Error;
type V = OwnedCharged<crate::plan_input::json::ImportedValue>;
type P = original_source::PrivatePreparedConfiguration;
type B = original_source::ByteIngressPhase;
type Hc = original_source::EarlyRequestCover;
type Q = original_source::EarlyRequestQuote<'static>;
type R = original_source::EarlyRequestResources;
type Fq = original_source::FundedRequestSource;
type Oplan = original_source::OriginalSourcePlan;
type Lim = original_source::Limits;
type Req = pllm_models::source_work::RequestSourceLimits;
type Admission = original_source::SourceAdmission;
type Parts = (Oplan, V, Lim);
type Conv = std::num::TryFromIntError;
type J = &'static serde_json::Value;
type Row = (usize, usize);

const fn a<T>(n: usize) -> Row { (fixed_mul(fixed_mul(2, n), size_of::<T>()), size_of::<T>()) }
const fn v<T>(n: usize) -> Row { (fixed_mul(fixed_mul(4, n), size_of::<T>()), size_of::<T>()) }
const fn join(rows: &[Row]) -> Row {
    let mut out = (0, 0);
    let mut i = 0;
    while i < rows.len() {
        out.0 = fixed_add(out.0, rows[i].0);
        out.1 = fixed_max(&[out.1, rows[i].1]);
        i = fixed_add(i, 1);
    }
    out
}
const fn e<T, X>(n: usize) -> Row {
    let out = join(&[v::<T>(n), v::<Option<T>>(n), v::<Result<T, X>>(n),
        v::<ControlFlow<Result<Infallible, X>, T>>(n), v::<Result<Infallible, X>>(n)]);
    (out.0, fixed_max(&[out.1, size_of::<X>()]))
}

const ARGS: Row = join(&[
    a::<(&'static [u8], &'static [u8], &'static OwnedBudget, &'static Admission, B,
        &'static OwnedExternalCharge, &'static mut Option<Hc>)>(1),
    a::<(&'static B, &'static Admission, &'static OwnedExternalCharge)>(2),
    a::<(&'static OwnedBudget, usize)>(2),
    a::<(&'static mut B, &'static Admission, &'static OwnedBudget, &'static OwnedExternalCharge,
        &'static [u8], OwnedExternalCharge)>(1),
    a::<(B, &'static Admission, &'static OwnedBudget, &'static OwnedExternalCharge,
        &'static [u8], OwnedExternalCharge)>(1),
    a::<(&'static P,)>(1), a::<(&'static V, &'static P, Option<&'static V>, Work)>(1),
    a::<(J,)>(1), a::<(StorageErr,)>(1), a::<(u64,)>(1),
    a::<(&'static Admission, &'static P, Lim, Req)>(1),
    a::<(&'static Admission, &'static P, &'static mut OwnedExternalCharge)>(1),
    a::<(&'static mut Option<Hc>,)>(1),
    a::<(&'static Admission, P, OwnedExternalCharge, Lim, Req, &'static mut Hc)>(1),
    a::<(&'static mut Q,)>(1), a::<(usize, usize, usize)>(1), a::<(&'static Budget, usize)>(1),
    a::<(Q,)>(1), a::<(Fq,)>(1),
    a::<(&'static mut Admission, OwnedExternalCharge, &'static OwnedExternalCharge)>(1),
    a::<(Parts, OwnedExternalCharge, OwnedBudget)>(1),
    a::<(O,)>(2), // specialized ingress mappers, distinct from simple maps
    a::<(O,)>(13), a::<(N,)>(9), a::<(Conv,)>(4),
]);
const ENDPOINTS: Row = join(&[
    e::<usize, O>(3), e::<usize, D>(3), e::<OwnedExternalCharge, N>(2),
    e::<OwnedExternalCharge, D>(2), e::<OwnedExternalCharge, D>(2),
    e::<V, O>(1), e::<V, D>(1), e::<P, O>(1), e::<P, D>(1),
    e::<Work, D>(1), e::<(Lim, Storage), D>(1), e::<Storage, StorageErr>(1), e::<Storage, D>(1),
    e::<Req, D>(1), e::<Hc, O>(1), e::<Hc, D>(1), e::<&'static mut Hc, D>(1),
    e::<Q, O>(1), e::<Q, D>(1), e::<R, O>(1), e::<R, D>(1),
    e::<(), N>(1), e::<(), D>(1), e::<Fq, O>(1), e::<Fq, D>(1), e::<Oplan, D>(1),
    e::<B, O>(1), e::<B, D>(1), e::<Parts, D>(1), e::<super::GeometryOwner, D>(1),
    e::<u64, Conv>(2), e::<u64, D>(2), // caller row/output
    e::<u64, Conv>(2), e::<u64, D>(2), // request-limit conversions
    e::<Sum, SumErr>(2), // initial + sequential next public summary boundaries
    e::<Lim, D>(1), e::<usize, O>(1), e::<(), O>(1), e::<(), D>(1),
]);
const PREFIX: Row = join(&[
    e::<OwnedBudget, N>(1), e::<OwnedBudget, D>(1),
    e::<OwnedExternalCharge, N>(3), e::<OwnedExternalCharge, D>(3),
    e::<Admission, O>(1), e::<Admission, D>(1), e::<usize, O>(2), e::<usize, D>(2),
]);
const FOLDS: Row = join(&[
    v::<[Option<usize>; 9]>(1), v::<IntoIter<Option<usize>, 9>>(1),
    v::<[usize; 26]>(1), v::<IntoIter<usize, 26>>(1),
    v::<[usize; 5]>(2), v::<IntoIter<usize, 5>>(2),
    a::<(usize, Option<usize>)>(1), a::<(usize, usize)>(1),
    e::<usize, D>(10), e::<usize, O>(2), e::<usize, D>(1),
    a::<(usize, usize)>(2),
]);
const LOCALS: Row = join(&[
    v::<Option<Hc>>(1), v::<Work>(1), v::<Lim>(1), v::<Req>(1),
    v::<original_source::Resources>(1), v::<Storage>(1), v::<D>(1), v::<O>(1), v::<N>(1), v::<StorageErr>(1),
    // Eight, four, four actual scalar cells; these bools are not SDK predicates.
    a::<usize>(4), v::<u64>(1), v::<bool>(1), a::<&'static Admission>(1), a::<&'static OwnedExternalCharge>(1),
]);

// Scalar-only metadata for owner comparisons; no aggregate or runtime getter.
pub(super) const CALLER_ARGUMENT_BYTES: usize = ARGS.0;
pub(super) const CALLER_ENDPOINT_BYTES: usize = ENDPOINTS.0;
pub(super) const CALLER_PREFIX_BYTES: usize = PREFIX.0;
pub(super) const CALLER_FOLD_BYTES: usize = FOLDS.0;
pub(super) const CALLER_LOCAL_BYTES: usize = LOCALS.0;
pub(super) const CALLER_NOMINAL_MAX: usize = fixed_max(&[ARGS.1, ENDPOINTS.1, PREFIX.1, FOLDS.1, LOCALS.1]);

pub(super) const GEOMETRY_BOUNDED_CONTROL_BYTES: usize = join(&[
    ARGS, ENDPOINTS, PREFIX, FOLDS, LOCALS,
    (sdk::SDK_SELECTOR_BYTES, 0), (source_policy::POLICY_ENDPOINT_BYTES, 0),
    (source_policy::POLICY_CONTROL_BYTES, 0), (original_source::BOUNDED_MODEL_INTERFACE_BYTES, 0),
    (pllm_models::MODELS_QUOTE_CONTROL_BYTES, 0), // one shared sequential Models union
]).0;
// Existing inherited const quotation evaluated here, never a new dynamic call.
// T0 and the supplement share ONE payload before native charge metadata.
pub(super) const GEOMETRY_BOUNDED_TERMINAL_PAYLOAD: usize = fixed_add(
    Admission::byte_ingress_terminal_bytes(), GEOMETRY_BOUNDED_CONTROL_BYTES,
);
pub(super) const GEOMETRY_BOUNDED_NOMINAL_MAX: usize = fixed_max(&[
    CALLER_NOMINAL_MAX, source_policy::POLICY_NOMINAL_MAX, sdk::SDK_SELECTOR_NOMINAL_MAX,
    crate::original_source::BYTE_INGRESS_NOMINAL_MAX,
    original_source::BOUNDED_QUERY_NOMINAL, original_source::BOUNDED_BODY_NOMINAL,
    original_source::BOUNDED_RESERVE_NOMINAL, original_source::BOUNDED_EXPOSE_NOMINAL,
    pllm_models::MODELS_QUOTE_LAYOUT_MAX,
]);
pub(super) const GEOMETRY_BOUNDED_SOURCE_UNITS: usize = 3425;
pub(super) const GEOMETRY_BOUNDED_WORK: u64 = {
    let scaled = match 178_867_200u64.checked_mul(fixed_u64(GEOMETRY_BOUNDED_NOMINAL_MAX)) {
        Some(n) => n, None => panic!("bounded Geometry work multiplication overflow"),
    };
    match 372_640_000u64.checked_add(scaled) {
        Some(n) => n, None => panic!("bounded Geometry work addition overflow"),
    }
};

type C = super::StageSOwner;
type S = super::StageSPhase;
type Charge = OwnedExternalCharge;
// Additional caller residence and ordinary Option glue. Nonfallible glue uses
// V/A only: no fabricated Result/Try cells and no duplicate contained lifecycle.
const STAGE_S_CALLER: Row = join(&[
    a::<()>(1), v::<C>(2), v::<S>(2), v::<Option<Admission>>(1), v::<Option<Fq>>(1),
    v::<Option<Hc>>(1), v::<Option<Charge>>(3),
    a::<(&'static OwnedBudget, Work, u64, &'static [u8], &'static [u8], &'static mut C)>(1),
    e::<(), D>(1), v::<&'static mut C>(1), a::<(&'static mut C,)>(1),
    v::<bool>(7), a::<(&'static S,)>(1),
    a::<(&'static Option<Admission>,)>(1), a::<(&'static Option<Fq>,)>(1),
    a::<(&'static Option<Hc>,)>(1), a::<(&'static Option<Charge>,)>(3),
    a::<(bool, bool)>(6), v::<D>(1), e::<(), D>(1),
    a::<(Charge,)>(3), v::<Option<Charge>>(3), v::<Charge>(3),
    a::<(Admission,)>(1), v::<Option<Admission>>(1), v::<Admission>(1),
    a::<(Hc,)>(1), v::<Option<Hc>>(1), v::<Hc>(1),
    a::<(&'static mut Option<Charge>,)>(2), v::<Option<Charge>>(2), v::<Charge>(2),
    v::<D>(2), e::<(), D>(2),
    a::<(&'static mut Option<Admission>,)>(1), v::<Option<&'static mut Admission>>(1), v::<&'static mut Admission>(1),
    a::<(&'static Option<Charge>,)>(1), v::<Option<&'static Charge>>(1), v::<&'static Charge>(1),
    a::<(&'static Option<Admission>,)>(1), v::<Option<&'static Admission>>(1), v::<&'static Admission>(1),
    a::<(&'static mut Option<Hc>,)>(1), v::<Option<&'static mut Hc>>(1), v::<&'static mut Hc>(1),
    v::<D>(4), e::<(), D>(4), v::<&'static mut Option<Fq>>(1),
    a::<(&'static Admission, P, Charge, Lim, Req, &'static mut Hc, &'static mut Option<Fq>)>(1),
    e::<(), O>(1), e::<(), D>(1), a::<(O,)>(1), v::<D>(1),
    a::<(Result<(), O>, ())>(1), v::<()>(1),
    // Constructor and all three actual native maps, including receiver/capture.
    a::<(O,)>(1), v::<D>(1), a::<(Result<Admission, O>, ())>(1), v::<()>(1),
    a::<(N,)>(3), v::<D>(3), a::<(Result<Charge, N>, ())>(3), v::<()>(3),
    a::<(Charge, Work, u64)>(1), e::<Admission, O>(1), e::<Admission, D>(1),
    e::<Charge, N>(3), e::<Charge, D>(3),
    // Remaining fixed maps in the paid import/query path retain actual raw
    // receiver shapes as well as the inherited producer/argument census.
    a::<(Result<B, O>, ())>(1), a::<(Result<usize, O>, ())>(3),
    a::<(Result<V, O>, ())>(1), a::<(Result<P, O>, ())>(1),
    a::<(Result<Hc, O>, ())>(1), a::<(Result<Charge, N>, ())>(3), v::<()>(10),
    // Six final dispatches AND six old-None assignment dispatches. Charge guards
    // occur three times per set; the actual Option/drop receivers stay distinct.
    a::<(&'static mut Option<Admission>,)>(2), v::<Option<Admission>>(2), a::<(&'static mut Admission,)>(2),
    a::<(&'static mut Option<Fq>,)>(2), v::<Option<Fq>>(2), a::<(&'static mut Fq,)>(2),
    a::<(&'static mut Option<Hc>,)>(2), v::<Option<Hc>>(2), a::<(&'static mut Hc,)>(2),
    a::<(&'static mut Option<Charge>,)>(6), v::<Option<Charge>>(6), a::<(&'static mut Charge,)>(6),
    v::<bool>(12), v::<()>(12), v::<C>(2),
]);
pub(super) const STAGE_S_CALLER_BYTES: usize = STAGE_S_CALLER.0;
pub(super) const STAGE_S_CALLER_NOMINAL: usize = STAGE_S_CALLER.1;
pub(super) const STAGE_S_NOMINAL_MAX: usize = fixed_max(&[
    GEOMETRY_BOUNDED_NOMINAL_MAX, STAGE_S_CALLER.1, original_source::STAGE_S_SOURCE_NOMINAL,
]);
pub(super) const STAGE_S_TERMINAL_PAYLOAD: usize = fixed_add(GEOMETRY_BOUNDED_TERMINAL_PAYLOAD,
    fixed_add(STAGE_S_CALLER.0, original_source::STAGE_S_SOURCE_BYTES));

type Append = super::AppendResident;
type Header = super::SourceHeaderEntry;
type Collector = super::SourceCollector<crate::replicated_decoder::source::BoundedCollection>;
type Failure = crate::replicated_decoder::source::AppendFailure;
type Frames = &'static [(&'static str,usize,&'static [u8])];
type RetainArgs = (crate::replicated_decoder::source::AppendGate,
    crate::replicated_decoder::source::AppendImport, crate::replicated_decoder::source::AppendFacet);

// Closed *incremental* occurrences with no matching payer in the existing
// appendix. K counts invocations (including mapper), V counts transfers and
// branches; neither is inferred from the work product. Residence is inline
// logical control only. In particular, E's parsers/allocations/destructors do
// not receive a lifetime contract from this row.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) enum RootedEntrySite { ExperimentRetain, BorrowConfiguredPlan }

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) struct RootedEntryRow {
    pub site:RootedEntrySite,
    pub k:usize,
    pub v:usize,
    pub traffic:usize,
    pub retained:usize,
    pub peak:usize,
}

const fn retain_entry<M:FnOnce(Failure)->D>(_:&M)->RootedEntryRow {
    type Raw=Result<(),Failure>;
    type Mapped=Result<(),D>;
    type Residual=Result<Infallible,D>;
    type Branch=ControlFlow<Residual,()>;
    let traffic=join(&[a::<RetainArgs>(1),v::<Failure>(1),v::<Raw>(1),
        a::<(Raw,M)>(1),a::<(Failure,)>(1),v::<D>(1),v::<Mapped>(2),
        v::<Branch>(1),v::<Residual>(1),v::<()>(1)]).0;
    // E, phase, admission and terminal are already resident under S; pay the
    // extra live splice cells here, not a second standalone E or phase guard.
    let raw=fixed_add(size_of::<RetainArgs>(),fixed_add(size_of::<Failure>(),size_of::<Raw>()));
    let map=fixed_add(size_of::<(Raw,M)>(),fixed_add(size_of::<(Failure,)>(),size_of::<D>()));
    let branch=fixed_add(size_of::<Mapped>(),fixed_add(size_of::<Branch>(),
        fixed_add(size_of::<Residual>(),size_of::<Mapped>())));
    // K: external gate, map_err, mapper. V: refused variant, raw return,
    // mapper return, mapped return, Try split, residual, outward return.
    RootedEntryRow {site:RootedEntrySite::ExperimentRetain,k:3,v:7,traffic,retained:0,
        peak:fixed_max(&[raw,map,branch])}
}

pub(super) const ROOTED_ENTRY_ROWS:[RootedEntryRow;2]=[
    retain_entry(&crate::replicated_decoder::source::append_boundary_error),
    RootedEntryRow {site:RootedEntrySite::BorrowConfiguredPlan,k:1,v:1,
        traffic:join(&[a::<(&'static Admission,&'static Oplan)>(1),v::<Result<(),O>>(1)]).0,
        retained:0,peak:fixed_add(size_of::<(&Admission,&Oplan)>(),size_of::<Result<(),O>>())},
];

// S and first Wentry are joined by original_source. Only new occurrences enter
// this supplement. Remaining old APPEND_GROUPS are inherited, not a certified
// census of the full compiled entry/suffix.
const fn rooted_entry_work(row:RootedEntryRow)->usize {
    let events=fixed_add(row.k,row.v);
    fixed_add(events,fixed_mul(fixed_mul(2,row.traffic),fixed_add(events,1)))
}

// New nominal groups in full, not inherited U times a guessed syntax count.
// Row.0 is retained logical traffic; Row.1 is its largest simultaneous nominal.
// Dynamic walks have separate predecessor envelopes in the compact owner.
pub(super) const APPEND_GROUPS:[Row;8] = [
    join(&[v::<Append>(2),v::<S>(2),v::<Option<Collector>>(3),v::<Option<Header>>(3),
        v::<Option<V>>(3),v::<Option<Charge>>(4),a::<(&'static mut Append,)>(1),
        a::<bool>(11),v::<D>(4)]),
    join(&[a::<(&'static OwnedBudget,Work,u64,&'static [u8],&'static [u8],
        [u8;32],[u8;32],[u8;32],Frames,&'static mut Append)>(1),
        e::<Charge,N>(1),e::<Charge,D>(1),e::<(),D>(3),
        a::<(usize,usize)>(6),v::<usize>(4),e::<usize,D>(6)]),
    join(&[a::<(&'static Admission,&'static Fq)>(1),e::<(),O>(1),e::<(),D>(1),
        a::<(Fq,)>(1),v::<Fq>(2),v::<Oplan>(2),e::<Fq,D>(1),
        a::<(&'static mut Option<Fq>,)>(1),v::<Option<Fq>>(1)]),
    join(&[v::<V>(3),v::<Option<V>>(3),a::<(&'static mut Option<V>,)>(1),
        e::<&'static V,D>(1),a::<(&'static V,&'static P,Option<&'static V>,Work)>(1),
        e::<(Lim,Storage),D>(1),v::<Lim>(2),v::<Req>(1)]),
    join(&[a::<(&'static OwnedBudget,usize)>(1),e::<Charge,N>(1),e::<Charge,D>(1),
        a::<(&'static OwnedBudget,)>(1),e::<OwnedBudget,N>(1),e::<OwnedBudget,D>(1),
        e::<usize,D>(7),v::<Charge>(3),a::<(N,)>(2)]),
    join(&[a::<(Oplan,V,Lim,Charge,OwnedBudget,usize,usize,[u8;32],[u8;32],[u8;32])>(1),
        e::<Header,Failure>(1),e::<Header,D>(1),v::<Header>(2),
        a::<(crate::replicated_decoder::source::AppendGate,crate::replicated_decoder::source::AppendImport,
            crate::replicated_decoder::source::AppendFacet)>(6),
        e::<(),Failure>(7),a::<(&'static Oplan,)>(1),e::<usize,D>(2),
        e::<u32,D>(1),e::<usize,Conv>(2),e::<usize,D>(2)]),
    join(&[a::<(Header,)>(1),e::<Collector,Failure>(1),e::<Collector,D>(1),
        v::<Collector>(3),v::<Option<Collector>>(2),
        a::<(&'static mut Collector,&'static str,usize,&'static [u8])>(1),
        e::<(),Failure>(2),e::<(),D>(2),v::<std::slice::Iter<'static,(&'static str,usize,&'static [u8])>>(1),
        v::<Option<&'static (&'static str,usize,&'static [u8])>>(1),a::<(Failure,)>(3)]),
    join(&[v::<Failure>(4),v::<String>(2),e::<usize,String>(2),e::<usize,D>(2),
        v::<std::collections::BTreeMap<String,usize>>(1),
        e::<(std::collections::BTreeMap<String,Vec<usize>>,usize),String>(1),
        e::<(std::collections::BTreeMap<String,Vec<usize>>,usize),D>(1)]),
];
pub(super) const APPEND_EVENTS:[(usize,usize);8]=[
    (19,22),(16,14),(9,8),(8,7),(19,13),(27,19),(17,14),(8,8),
];
pub(super) const APPEND_SEED_DELTA:u64 = {
    let mut work=0usize;
    let mut i=0;
    while i<APPEND_GROUPS.len() {
        let (k,v)=APPEND_EVENTS[i];
        let p=fixed_mul(fixed_mul(2,APPEND_GROUPS[i].0),fixed_add(fixed_add(k,v),1));
        work=fixed_add(work,fixed_add(fixed_add(k,v),p));
        i+=1;
    }
    i=0;
    while i<ROOTED_ENTRY_ROWS.len() {
        work=fixed_add(work,rooted_entry_work(ROOTED_ENTRY_ROWS[i]));
        i+=1;
    }
    fixed_u64(work)
};
pub(super) const APPEND_TERMINAL_PAYLOAD:usize = {
    let mut bytes=STAGE_S_TERMINAL_PAYLOAD;
    let mut i=0;
    while i<APPEND_GROUPS.len() {bytes=fixed_add(bytes,APPEND_GROUPS[i].0);i+=1;}
    // The retain mapper has returned before configured identity is entered.
    bytes=fixed_add(bytes,fixed_max(&[ROOTED_ENTRY_ROWS[0].peak,ROOTED_ENTRY_ROWS[1].peak]));
    // Extra simultaneous factory/phase/header-move locals exist before a header
    // controller. Include them in terminal, never change Context/attempt roles.
    bytes=fixed_add(bytes,crate::replicated_decoder::source::APPEND_ENTRY_BYTES);
    let build=crate::replicated_decoder::source::APPEND_BUILD_GROUPS;
    i=0;
    while i<build.len() {bytes=fixed_add(bytes,build[i].peak);i+=1;}
    bytes
};
