//! Actual config-factory provenance; not checkpoint authentication or execution.
//!
//! Configured authority is born only after the registered model factory succeeds
//! under its original counter. Neither a DecoderPlan, a digest, nor a parsed plan
//! can be upgraded here. The generic JSON frontend supplies its intact original
//! byte/Value owner; it does not certify a publisher, weights, tokens or feedback.
//! Those existing frontend/import/acceptance gates remain independent.
//! Work covers the qualified default/std logical slices, not complete CPU fuel.
//! Opaque numeric/formatter internals, dependency/compiled callframes, allocator
//! overhead and RSS remain unqualified. This owner does not promote their quote
//! into whole-request, source-authentication, runtime or drain admission.
//!
//! Source-plan metadata and configuration are immutable. The root's sole mutable
//! state after one-shot configuration is its cumulative construction-work ledger: independent reservations
//! are prepaid, never refunded or lent. Failure/unwind burns further lowering.
//! A derived plan retains the original root (including its first actual plan),
//! conservatively retaining all original guard excess rather than taking credit.

use crate::plan_input::json::{self, ImportedValue};
use pllm_garble::shared_allocation::{
    Budget, Error as NativeError, OwnedCharged, OwnedExternalCharge, MAX_ALLOCATION_BYTES,
};
use pllm_models::{
    owned_backing::bounded as census,
    source_work::{self, SourceInputLimits, SourceWorkQuote},
};
use pllm_models::{
    ConfigLowererLimits, ConfigLowererQuote, DecoderExpansionBudget, DecoderPlan, DecoderWorkload,
};
use pllm_types::bounded_canonical::borrowed::NativeFrame;
use std::{
    alloc::Layout,
    mem::size_of,
    sync::{atomic::AtomicUsize, Arc, LockResult, Mutex, MutexGuard, OnceLock},
};

#[path = "original_source/stage_t_header.rs"]
mod stage_t_header;
pub(crate) use stage_t_header::build_stage_t_header;
// Const data only: private Context/Configured/Ledger never cross this boundary.
pub(crate) use stage_t_header::{HEADER_ORIGINAL_ABI, HEADER_ORIGINAL_CAPACITY,
    HEADER_ORIGINAL_IMPORTS, HEADER_ORIGINAL_TABLES, HEADER_ORIGINAL_POISON};
#[cfg(test)]
pub(crate) use stage_t_header::header_census_oracle;
#[cfg(test)]
pub(crate) use stage_t_spend::spend_oracle as stage_t_spend_oracle;

/// Independent expectation interchange only; never a production pricing input.
#[cfg(test)]
pub(crate) mod stage_t_expectation {
    use super::*;
    #[derive(Clone,Debug,Eq,PartialEq)]
    pub(crate) struct Row {pub id:&'static str,pub payer:&'static str,pub multiplicity:u128,pub kvps:[u128;4]}
    #[derive(Clone,Debug,Eq,PartialEq)]
    pub(crate) struct Occurrence {pub owner:&'static str,pub instance:&'static str,pub group:&'static str,
        pub site:&'static str,pub role:&'static str,pub index:usize,pub multiplicity:u128,
        pub row:&'static str,pub kvps:[u128;4],pub paths:Option<u16>}
    #[derive(Clone,Debug,Eq,PartialEq)]
    pub(crate) struct Ledger {pub rows:Vec<Row>,pub occurrences:Vec<Occurrence>}
    pub(crate) fn checked_ledger(ids:&[(&'static str,&'static str)],occurrences:Vec<Occurrence>)->Ledger{
        let mut rows:Vec<_>=ids.iter().map(|&(id,payer)|Row{id,payer,multiplicity:1,kvps:[0;4]}).collect();
        let mut keys=std::collections::BTreeSet::new();for r in &rows{assert!(keys.insert(r.id));}
        let mut seen=std::collections::BTreeSet::new();for o in &occurrences{
            assert!(o.multiplicity>0);assert!(seen.insert((o.owner,o.instance,o.group,o.site,o.role,o.index)));
            let r=rows.iter_mut().find(|r|r.id==o.row).expect("unknown expected row");
            for i in 0..4{r.kvps[i]=r.kvps[i].checked_add(o.kvps[i].checked_mul(o.multiplicity).unwrap()).unwrap();}}
        Ledger{rows,occurrences}
    }
    pub(crate) struct PrivateLayouts {pub whole:[usize;2],pub fields:[(&'static str,&'static str,[usize;2]);3],
        pub field_sum:u128,pub manifest_floor:u128}
    /// Scalar test layout only. In particular, Configured includes its cfg(test)
    /// retirement observer; this is not a production-layout witness.
    pub(crate) struct ConfiguredLayouts {
        pub context_charged:usize,
        pub cover_charged:usize,
        pub configured_charged_test:usize,
        pub control:usize,
        pub context_arc_header:usize,
    }
    pub(crate) fn configured_layouts()->Result<ConfiguredLayouts,Error>{
        Ok(ConfiguredLayouts {
            context_charged:size_of::<OwnedCharged<Context>>(),
            cover_charged:EARLY_COVER_CHARGED_BYTES,
            configured_charged_test:size_of::<OwnedCharged<Configured>>(),
            control:control_bytes()?,
            context_arc_header:arc_header_bytes::<OwnedCharged<Context>>()?,
        })
    }
    pub(crate) fn private_layouts()->PrivateLayouts{
        type Y=PrepaidSuccessor;type Q=OwnedExternalCharge;type Root=Arc<OwnedCharged<Context>>;
        fn root(y:&Y)->&Root{&y.root}fn spent(y:&Y)->&bool{&y.spent}fn charge(y:&Y)->&Q{&y.charge}
        fn field<T>(_:fn(&Y)->&T)->(&'static str,[usize;2]){
            (std::any::type_name::<T>(),[size_of::<T>(),std::mem::align_of::<T>()])}
        let (r,rl)=field(root);let (s,sl)=field(spent);let (q,ql)=field(charge);
        assert_eq!(r,std::any::type_name::<Root>());assert_eq!(s,std::any::type_name::<bool>());assert_eq!(q,std::any::type_name::<Q>());
        let field_sum=[rl[0],sl[0],ql[0]].into_iter().try_fold(0u128,|a,b|a.checked_add(b as u128)).unwrap();
        type G=MutexGuard<'static,super::Ledger>;type PE=std::sync::PoisonError<G>;
        let manifest_floor=[size_of::<G>(),size_of::<Result<G,PE>>(),size_of::<&Q>(),size_of::<&Root>(),
            size_of::<Result<u64,Error>>(),size_of::<Option<u64>>()].into_iter()
            .try_fold(0u128,|a,b|a.checked_add(b as u128)).unwrap()
            .checked_add((size_of::<u64>() as u128).checked_mul(3).unwrap()).unwrap();
        PrivateLayouts{whole:[size_of::<Y>(),std::mem::align_of::<Y>()],fields:[("root",r,rl),("spent",s,sl),("charge",q,ql)],field_sum,manifest_floor}
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    Counter,
    Capacity,
    Overflow,
    Work,
    Quote,
    Census,
    Burned,
    Factory,
    Native(NativeError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("original source construction refused")
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub expansion: DecoderExpansionBudget,
    pub factory: ConfigLowererLimits,
    /// Includes the original JSON owner's complete independently prepaid work.
    /// Later lowering cannot raise the original root's limit.
    pub max_work: u64,
    pub max_working_payload: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Resources {
    /// Actual incoming Value and raw-byte guards, not a caller baseline.
    pub original_owner_bytes: usize,
    pub required_working_payload: usize,
    /// Working charge plus try_build's independently admitted inline/padding.
    pub working_charge_bytes: usize,
    /// Named original owners only; unrelated siblings remain on the same Budget.
    pub original_owners_peak_bytes: usize,
    pub model_factory_bytes: usize,
    pub model_retained_bytes: usize,
    pub prepaid_work: u64,
}

enum Configuration {
    Original(OwnedCharged<ImportedValue>),
    // Always the ORIGINAL context, not an arbitrary prior plan or source hash.
    OriginalContext(Arc<OwnedCharged<Context>>),
}

#[derive(Clone, Copy)]
struct Ledger {
    used: u64,
    limit: u64,
    burned: bool,
}

#[cfg(test)]
pub(crate) mod authenticated_entry_witness;

struct Configured {
    // Actual plan retires before its configuration/source owners and charge.
    plan: DecoderPlan,
    // Moved from the genuine factory's successful bounded Census, never caller
    // claims. Plain structural data; Context/source custody remains authority.
    header: census::Header,
    // Captured at the genuine factory call, never reconstructed from graph data.
    // Context inline/padding and controller quotes use size_of::<Context>(), so
    // this retained field is admitted before both root and derived factories.
    workload: DecoderWorkload,
    configuration: Configuration,
    resources: Resources,
    // Zero-sized test-only observer runs AFTER actual plan/configuration fields,
    // BEFORE OwnedCharged releases their working lease. Never holds a root Arc.
    #[cfg(test)]
    retirement_probe: StageSDropProbe<1>,
}

// The actual root exists before configuration quotation. Original Configured
// owns only the imported value, never a back-reference to this cell/root.
struct Context {
    configured: OnceLock<OwnedCharged<Configured>>,
    ledger: Option<Mutex<Ledger>>,
}

impl std::ops::Deref for Context {
    type Target = Configured;
    fn deref(&self) -> &Configured {
        self.configured.get().expect("private configured plan invariant").payload()
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // Retire configured model/raw owners before the enclosing root's
        // OwnedCharged lease. No callback, parser, lock or publication work.
        drop(self.configured.take());
        #[cfg(test)]
        observe_context_retirement();
    }
}

/// Immutable actual factory result. No public Clone, detach, mutable plan, or
/// constructor accepting a pre-existing plan/identity/digest is provided.
pub struct OriginalSourcePlan {
    inner: Arc<OwnedCharged<Context>>,
    // Unique transport capsule. Never cloned into a derived plan or extracted
    // from a borrowed/Arc plan. Retires AFTER the actual configured plan owner.
    request: Option<RequestContinuationGrant>,
}

// Canonical nominal layouts only. Private Context/Configured never escape their
// owner; header quotation uses these data exclusively in const expressions.
pub(crate) const HEADER_WORKLOAD_LAYOUT: [usize; 12] = [
    size_of::<&OriginalSourcePlan>(),
    size_of::<&Arc<OwnedCharged<Context>>>(),
    size_of::<&OwnedCharged<Context>>(),
    size_of::<&Context>(),
    size_of::<&OnceLock<OwnedCharged<Configured>>>(),
    size_of::<&OwnedCharged<Configured>>(),
    size_of::<&Configured>(),
    size_of::<Option<&OwnedCharged<Configured>>>(),
    size_of::<&'static str>(),
    size_of::<Arc<OwnedCharged<Context>>>(),
    size_of::<OnceLock<OwnedCharged<Configured>>>(),
    size_of::<DecoderWorkload>(),
];

/// Compiler-private consuming quotation, distinct from the generic public API.
/// No Clone, borrowed-plan issuer, root/ledger getter, or tuple decomposition.
pub(crate) struct RequestSourceQuote {
    quote: SourceQuote,
    resources: Resources,
}

pub(crate) struct FundedRequestSource {
    original: OriginalSourcePlan,
}

pub(crate) struct PrepaidSuccessor {
    root: Arc<OwnedCharged<Context>>,
    spent: bool,
    charge: OwnedExternalCharge,
}

// Inactive Stage T ABI only. No payment, body correspondence or physical-stack
// claim. Private original types stay here; only compile-time scalars escape.
pub(crate) mod stage_t_abi {
    use super::*;
    use std::{convert::Infallible, mem::align_of, ops::ControlFlow, sync::PoisonError};

    const fn slot<T>() -> [usize; 2] { [size_of::<T>(), align_of::<T>()] }
    // Value, Option, loans, borrowed Options, Result/Try, error, Option/Try.
    const fn endpoints<T, X>() -> [[usize; 2]; 14] {
        [slot::<T>(), slot::<Option<T>>(), slot::<&T>(), slot::<&mut T>(),
            slot::<Option<&T>>(), slot::<Option<&mut T>>(), slot::<Result<T, X>>(),
            slot::<ControlFlow<Result<Infallible, X>, T>>(),
            slot::<Result<Infallible, X>>(), slot::<X>(), slot::<Option<X>>(),
            slot::<ControlFlow<Option<Infallible>, T>>(), slot::<Option<Infallible>>(),
            slot::<()>()]
    }

    pub(crate) const Y: [usize; 2] = slot::<PrepaidSuccessor>();
    pub(crate) const Y_FIELD_LAYOUTS: [[usize; 2]; 3] = [
        slot::<Arc<OwnedCharged<Context>>>(), slot::<bool>(), slot::<OwnedExternalCharge>(),
    ];
    pub(crate) const Y_FIELDS: usize = fixed_sum(&[
        size_of::<Arc<OwnedCharged<Context>>>(), size_of::<bool>(), size_of::<OwnedExternalCharge>(),
    ]);
    pub(crate) const TOKEN_FIELDS_TUPLE: [usize; 2] = slot::<(Arc<OwnedCharged<Context>>, bool, OwnedExternalCharge)>();

    type ConsumeArgs = (
        &'static SourceAdmission, PrivatePreparedConfiguration, OwnedExternalCharge, Limits,
        source_work::RequestSourceLimits, &'static mut EarlyRequestCover,
        &'static mut Option<FundedRequestSource>, &'static mut Option<PrepaidSuccessor>,
    );
    type SpendArgs = (&'static mut PrepaidSuccessor, &'static SourceAdmission, &'static FundedRequestSource);
    pub(crate) const CONSUME_ARGS: [usize; 2] = slot::<ConsumeArgs>();
    pub(crate) const SPEND_ARGS: [usize; 2] = slot::<SpendArgs>();
    pub(crate) const Y_ENDPOINTS: [[usize; 2]; 14] = endpoints::<PrepaidSuccessor, Error>();
    pub(crate) const UNIT_ENDPOINTS: [[usize; 2]; 14] = endpoints::<(), Error>();
    pub(crate) const USIZE_ENDPOINTS: [[usize; 2]; 14] = endpoints::<usize, Error>();
    pub(crate) const U64_ENDPOINTS: [[usize; 2]; 14] = endpoints::<u64, Error>();
    pub(crate) const CHARGE_ENDPOINTS: [[usize; 2]; 14] = endpoints::<OwnedExternalCharge, Error>();
    pub(crate) const SOURCE_ENDPOINTS: [[usize; 2]; 14] = endpoints::<FundedRequestSource, Error>();
    pub(crate) const PREPARED_ENDPOINTS: [[usize; 2]; 14] = endpoints::<PrivatePreparedConfiguration, Error>();
    pub(crate) const ROOT_ENDPOINTS: [[usize; 2]; 14] = endpoints::<Arc<OwnedCharged<Context>>, Error>();
    pub(crate) const CONFIGURED_ENDPOINTS: [[usize; 2]; 14] = endpoints::<&'static OwnedCharged<Configured>, Error>();
    pub(crate) const GRANT_ENDPOINTS: [[usize; 2]; 14] = endpoints::<&'static RequestContinuationGrant, Error>();
    pub(crate) const LEDGER_ENDPOINTS: [[usize; 2]; 14] = endpoints::<&'static Mutex<Ledger>, Error>();
    pub(crate) const GUARD_ENDPOINTS: [[usize; 2]; 14] = endpoints::<MutexGuard<'static, Ledger>, Error>();
    pub(crate) const LOCK_ENDPOINTS: [[usize; 2]; 14] = endpoints::<MutexGuard<'static, Ledger>, PoisonError<MutexGuard<'static, Ledger>>>();
    pub(crate) const POISON_ENDPOINTS: [[usize; 2]; 14] = endpoints::<PoisonError<MutexGuard<'static, Ledger>>, Error>();
    // No historical layout baseline: cfg(test) uses the actual existing probe
    // fields too. These values do not assert equality across build profiles.
    pub(crate) const PRIVATE_LAYOUTS: [[usize; 2]; 5] = [slot::<Context>(),
        slot::<Configured>(), slot::<Ledger>(), slot::<RequestContinuationGrant>(),
        slot::<OnceLock<OwnedCharged<Configured>>>()];
}

/// Predebit lineage, NOT a second ledger. No dynamic
/// container. Thirty-two by-value custody boundaries plus four fixed phases
/// have 64 declared events each, prepaid once (2304); unused work is not refunded.
struct RequestContinuationGrant {
    root: Arc<OwnedCharged<Context>>,
    epochs: u64,
    next_epoch: u64,
    operations_per_epoch: u64,
    entry_per_operation: u64,
    constructor_per_epoch: u64,
    entry_work: u64,
    dispatch_work: u64,
    census_work: u64,
    constructor_work: u64,
    cursor_zero_work: std::sync::atomic::AtomicU64,
    control_bytes: usize,
    #[cfg(test)]
    retirement_probe: StageSDropProbe<2>,
    charge: OwnedExternalCharge,
}

/// Only consuming canonical source custody creates this attachment. It retains
/// actual plan identity and the unique grant through request/history/context.
/// Final detached covering-charge retirement ordering still requires the owning
/// adapter audit; this type alone is NOT complete entry funding. Generic
/// isolated/Expanded has no grant.
pub(crate) struct AttachedRequestSource {
    plan: Arc<OriginalSourcePlan>,
    grant: Option<RequestContinuationGrant>,
    origin_installed: bool,
}

/// Single semantic dispatch at epoch 0 / cursor 0. Borrows the exact installed
/// attachment so its original control charge cannot retire with the permit live.
/// Does not admit lookup validation, native construction or graph publication.
pub(crate) struct CursorZeroDispatch<'a> {
    source: &'a AttachedRequestSource,
}

impl CursorZeroDispatch<'_> {
    pub(crate) fn consume(
        self, source: &AttachedRequestSource, epoch: usize, cursor: usize,
    ) -> Result<(), Error> {
        if epoch != 0 || cursor != 0 || !std::ptr::eq(self.source, source) {
            return Err(Error::Counter);
        }
        Ok(())
    }
}

/// INERT future entry capability. Its sole issuer is private and consuming; no
/// dispatcher or graph-borrow minting method is exposed in Stage A.
struct RequestEntryTicket {
    source: AttachedRequestSource,
    epoch: u64,
    entry_work: u64,
    dispatch_work: u64,
    census_work: u64,
    constructor_work: u64,
}

// Lexical scalar preflight, not a new runtime helper/authority boundary.
// Tuple evaluation keeps the existing entry/dispatch/census/constructor error
// order; no grant write occurs unless every subtraction succeeds.
macro_rules! request_entry_remainders {
    ($grant:ident, $entry:ident, $dispatch:ident, $census:ident, $constructor:ident) => {
        (
            $grant.entry_work.checked_sub($entry).ok_or(Error::Work)?,
            $grant.dispatch_work.checked_sub($dispatch).ok_or(Error::Work)?,
            $grant.census_work.checked_sub($census).ok_or(Error::Work)?,
            $grant.constructor_work.checked_sub($constructor).ok_or(Error::Work)?,
        )
    };
}

impl AttachedRequestSource {
    pub(crate) fn plan(&self) -> &Arc<OriginalSourcePlan> { &self.plan }

    pub(crate) fn cursor_zero_dispatch(
        &self, plan: &Arc<OriginalSourcePlan>, epoch: usize,
    ) -> Result<CursorZeroDispatch<'_>, Error> {
        use std::sync::atomic::Ordering;
        if !self.origin_installed || epoch != 0 || !Arc::ptr_eq(&self.plan, plan) {
            return Err(Error::Counter);
        }
        let grant = self.grant.as_ref().ok_or(Error::Burned)?;
        if !Arc::ptr_eq(&grant.root, plan.root()) || !grant.charge.is_for(plan.budget()) {
            return Err(Error::Counter);
        }
        if grant.charge.payload_bytes() < grant.control_bytes {
            return Err(Error::Capacity);
        }
        let ledger = grant.root.payload().ledger.as_ref().ok_or(Error::Burned)?
            .lock().map_err(|_| Error::Burned)?;
        if ledger.burned {
            return Err(Error::Burned);
        }
        // Already debited during source quote. No retry, ledger mutation,
        // refund, or borrowing from the operator/epoch budgets.
        let work = grant.cursor_zero_work.swap(0, Ordering::AcqRel);
        if work != source_work::REQUEST_CURSOR_ZERO_DISPATCH_WORK {
            return Err(Error::Work);
        }
        Ok(CursorZeroDispatch { source: self })
    }

    pub(crate) fn install_origin(&mut self, plan: &Arc<OriginalSourcePlan>) -> Result<(), Error> {
        if self.origin_installed || !Arc::ptr_eq(&self.plan, plan) { return Err(Error::Counter); }
        if let Some(grant) = &self.grant {
            if !Arc::ptr_eq(&grant.root, self.plan.root()) { return Err(Error::Counter); }
            let ledger = grant.root.payload().ledger.as_ref().ok_or(Error::Burned)?
                .lock().map_err(|_| Error::Burned)?;
            if ledger.burned { return Err(Error::Burned); }
        }
        self.origin_installed = true;
        #[cfg(test)]
        authenticated_entry_witness::installed(self);
        Ok(())
    }

    // INERT/private: not callable by request/graph code in Stage A. One whole
    // canonical attachment moves in; no borrowed-plan issuance, root debit,
    // directory credit, refund or allowance reset. Boundary inventory: <=18
    // scalar/identity reads, ten checked operations, four semantic guards,
    // five grant writes, six ticket stores, lock/read/return phase <=16 events.
    fn into_entry_ticket(mut self) -> Result<RequestEntryTicket, Error> {
        if !self.origin_installed { return Err(Error::Burned); }
        let grant = self.grant.as_mut().ok_or(Error::Burned)?;
        if grant.next_epoch >= grant.epochs { return Err(Error::Work); }
        {
            let ledger = grant.root.payload().ledger.as_ref().ok_or(Error::Burned)?
                .lock().map_err(|_| Error::Burned)?;
            if ledger.burned { return Err(Error::Burned); }
        }
        let epoch = grant.next_epoch;
        let next = epoch.checked_add(1).ok_or(Error::Work)?;
        let entry_work = grant.operations_per_epoch.checked_mul(grant.entry_per_operation).ok_or(Error::Work)?;
        let dispatch_work = grant.operations_per_epoch.checked_add(1)
            .and_then(|n| n.checked_mul(64))
            .and_then(|n| n.checked_add(if next == grant.epochs { 64 } else { 0 })).ok_or(Error::Work)?;
        let census_work = grant.operations_per_epoch.checked_mul(3456).ok_or(Error::Work)?;
        let constructor_work = grant.constructor_per_epoch;
        let (entry_remaining, dispatch_remaining, census_remaining, constructor_remaining) =
            request_entry_remainders!(grant, entry_work, dispatch_work, census_work, constructor_work);
        // Allocate only the old private epoch balances. This does not price or
        // authorize caller-side entry, moves, terminal handoff or a new scope.
        grant.entry_work = entry_remaining;
        grant.dispatch_work = dispatch_remaining;
        grant.census_work = census_remaining;
        grant.constructor_work = constructor_remaining;
        grant.next_epoch = next;
        Ok(RequestEntryTicket { source: self, epoch, entry_work, dispatch_work, census_work, constructor_work })
    }
}

impl RequestEntryTicket {
    // Future terminal handoff only. Does not undo the issuance's finite debits.
    fn retire(self) -> AttachedRequestSource { self.source }
}

impl Drop for AttachedRequestSource {
    fn drop(&mut self) {
        // Successful unused wrappers never enter this destructor. Once attached,
        // a failed Input/origin construction burns the ORIGINAL ledger. After
        // installation existing HistoryOrigin/EmissionAttempt owns abandonment.
        if !self.origin_installed {
            if let Some(grant) = &self.grant {
                if let Some(ledger) = &grant.root.payload().ledger {
                    let mut ledger = match ledger.lock() {
                        Ok(ledger) => ledger,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    ledger.burned = true;
                }
            }
        }
    }
}

impl RequestSourceQuote {
    pub(crate) fn resources(&self) -> Resources { self.resources }
}

macro_rules! define_request_source_construct {
    ($name:ident, $construct:ident) => {
impl RequestSourceQuote {
    pub(crate) fn $name(self) -> Result<FundedRequestSource, Error> {
        // ALL fallible controls and the grant were reserved before the generic
        // constructor. No fallible tail after its PrimitiveAttempt commits.
        self.quote.$construct().map(|original| FundedRequestSource { original })
    }
}
    };
}
define_request_source_construct!(construct, construct);
define_request_source_construct!(construct_bounded, construct_bounded);

impl FundedRequestSource {
    // No reusable plan/grant pair escapes: the non-Clone plan transports its
    // private capsule intact through geometry/pending/ingress/compact import.
    pub(crate) fn into_transport(self) -> OriginalSourcePlan { self.original }
}

impl OriginalSourcePlan {
    pub(crate) fn attach_request(mut self) -> AttachedRequestSource {
        let grant = self.request.take();
        AttachedRequestSource { plan: Arc::new(self), grant, origin_installed: false }
    }
}

/// Compiler-owned pure layout inventory. Four simultaneous move/result forms;
/// no runtime graph/source query. Compiler caller adds private pending/context
/// controls that models cannot name. No existing pending backing is recounted.
pub(crate) fn request_source_control_bytes() -> Result<usize, Error> {
    let slots = [
        4 * size_of::<RequestContinuationGrant>(),
        4 * size_of::<Option<RequestContinuationGrant>>(),
        4 * size_of::<RequestSourceQuote>(),
        4 * size_of::<Result<RequestSourceQuote, Error>>(),
        4 * size_of::<FundedRequestSource>(),
        4 * size_of::<Result<FundedRequestSource, Error>>(),
        4 * size_of::<AttachedRequestSource>(),
        4 * size_of::<Option<AttachedRequestSource>>(),
        4 * size_of::<RequestEntryTicket>(),
        4 * size_of::<Option<RequestEntryTicket>>(),
        4 * size_of::<Result<RequestEntryTicket, Error>>(),
        4 * size_of::<CursorZeroDispatch<'_>>(),
        4 * size_of::<Result<CursorZeroDispatch<'_>, Error>>(),
        4 * size_of::<RequestPreparation>(),
        4 * size_of::<source_work::RequestSourceLimits>(),
        4 * size_of::<source_work::RequestSourceWork>(),
        4 * size_of::<Result<source_work::RequestSourceWork, source_work::SourceWorkError>>(),
        4 * size_of::<Result<(ConfigLowererQuote<'_>, SourceWorkQuote, source_work::RequestSourceWork), source_work::SourceWorkError>>(),
        size_of::<(&ImportedValue, DecoderWorkload, Limits, SourceInputLimits, Option<source_work::RequestSourceLimits>)>(),
        2 * size_of::<[u64; 32]>(), size_of::<[usize; 32]>(),
        4 * size_of::<Option<u64>>(), 4 * size_of::<Result<u64, Error>>(),
        4 * size_of::<Option<usize>>(), 4 * size_of::<Result<usize, Error>>(),
        4 * size_of::<MutexGuard<'_, Ledger>>(),
        4 * size_of::<LockResult<MutexGuard<'_, Ledger>>>(),
        4 * size_of::<Result<(u64, u64, u64, u64, u64, u64, u64, u64, u64), source_work::SourceWorkError>>(),
    ];
    let mut bytes = add(std::mem::size_of_val(&slots), std::mem::size_of_val(&slots.into_iter()))?;
    for slot in slots { bytes = add(bytes, slot)?; }
    Ok(bytes)
}

/// Separate, opt-in entry quote. No default quote/control layout depends on it.
pub(crate) struct MetadataEntryQuote {
    extended: source_work::ExtendedMetadataQuote,
}

/// Non-Clone, one-use custody; no constructor exists while entry is unpriced.
/// PrimitiveAttempt retains the genuine ORIGINAL Context Arc and controller.
/// Context never retains a permit. No new ledger, sibling issuance or refund.
pub(crate) struct MetadataEntryPermit {
    // Exact configured allocation, including derived-plan identity. Release this
    // reference before attempt's covering controller; no self-reference/cycle.
    selected_source: Arc<OwnedCharged<Context>>,
    attempt: PrimitiveAttempt,
    selected: bool,
}

pub(crate) fn quote_metadata_entry() -> Result<MetadataEntryQuote, Error> {
    source_work::extended_metadata_quote()
        .map(|extended| MetadataEntryQuote { extended })
        .map_err(|_| Error::Quote)
}

impl MetadataEntryPermit {
    pub(crate) fn select(&mut self, original: &OriginalSourcePlan) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.selected_source, &original.inner) {
            return Err(Error::Counter);
        }
        if !Arc::ptr_eq(&self.attempt.root, original.root()) {
            return Err(Error::Counter);
        }
        if self.selected { return Err(Error::Burned); }
        self.attempt.check_usable()?;
        self.selected = true;
        Ok(())
    }
}

impl OriginalSourcePlan {
    pub(crate) fn enter_metadata(
        &self, quote: MetadataEntryQuote,
    ) -> Result<MetadataEntryPermit, Error> {
        // Uninhabited guard, not an unfunded Arc clone/attempt. No controller is
        // borrowed from legacy geometry. Future issuance needs independently
        // prepaid entry/lifecycle on this root BEFORE constructing the permit.
        match quote.extended {}
    }
}

/// Single-use, funded primitive transition. Source custody comes only from the
/// actual original root, never the funding controller. No public construction,
/// cloning, ledger access, reset, or adoption path exists.
pub(crate) struct PrimitiveAttempt {
    root: Arc<OwnedCharged<Context>>,
    #[cfg(test)]
    retirement_probe: StageSDropProbe<3>,
    controller: Option<OwnedExternalCharge>,
    committed: bool,
}

fn t09_poison<E>(_: E) -> Error { Error::Burned }
macro_rules! prepay_poison_legacy { () => { |_| Error::Burned }; }
macro_rules! prepay_poison_t09 { () => { t09_poison }; }
macro_rules! prepay_accumulate_legacy {
    ($ledger:ident, $visits:ident) => {
        $ledger.used.checked_add($visits)
            .filter(|used| *used <= $ledger.limit).ok_or(Error::Work)?
    };
}
macro_rules! prepay_accumulate_t09 {
    ($ledger:ident, $visits:ident) => {
        match $ledger.used.checked_add($visits) {
            Some(next) => {
                if next > $ledger.limit { return Err(Error::Work); }
                next
            }
            None => return Err(Error::Work),
        }
    };
}
macro_rules! attempt_debit_item {
    ($name:ident, $this:ident, $visits:ident, $ledger:ident, $used:ident,
        $slot:ident, $poison:ident, $accumulate:ident) => {
        fn $name(&$this, $visits: u64) -> Result<u64, Error> {
            #[cfg(test)]
            STAGE_S_LATEST_DEBIT.with(|$slot| {
                if $slot.get().0 { $slot.set((true, Some($visits))); }
            });
            let mut $ledger = $this.root.payload().ledger.as_ref().ok_or(Error::Burned)?
                .lock().map_err($poison!())?;
            if $ledger.burned { return Err(Error::Burned); }
            $ledger.burned = true;
            let $used = $accumulate!($ledger, $visits);
            $ledger.used = $used;
            $ledger.burned = false;
            Ok($used)
        }
    };
}
fn stage_t_debit_unit(_: u64) {}
macro_rules! policy_unit_legacy { () => { |_| () }; }
macro_rules! policy_unit_stage_t { () => { stage_t_debit_unit }; }
macro_rules! prepared_policy_item {
    ($name:ident, $target:ident, $this:ident, $visits:ident, $unit:ident) => {
        pub(crate) fn $name(&$this, $visits: u64) -> Result<(), Error> {
            $this.attempt.$target($visits).map($unit!())
        }
    };
}

impl PrimitiveAttempt {
    fn check_usable(&self) -> Result<(), Error> {
        let ledger = self.root.payload().ledger.as_ref().ok_or(Error::Burned)?
            .lock().map_err(|_| Error::Burned)?;
        if ledger.burned { return Err(Error::Burned); }
        Ok(())
    }
    fn restrict_limit(&self, limit: u64) -> Result<(), Error> {
        let mut ledger = self.root.payload().ledger.as_ref().ok_or(Error::Burned)?
            .lock().map_err(|_| Error::Burned)?;
        if ledger.burned { return Err(Error::Burned); }
        ledger.limit = ledger.limit.min(limit);
        if ledger.used > ledger.limit { ledger.burned = true; return Err(Error::Work); }
        Ok(())
    }
    attempt_debit_item!(debit, self, visits, ledger, used, slot,
        prepay_poison_legacy, prepay_accumulate_legacy);
    attempt_debit_item!(debit_stage_t, self, visits, ledger, used, slot,
        prepay_poison_t09, prepay_accumulate_t09);

    // Installation and final sticky check share one critical section. No
    // parser, factory, policy callback or fallible publication prep runs here.
    fn install(mut self, configured: OwnedCharged<Configured>, request: Option<RequestContinuationGrant>) -> Result<OriginalSourcePlan, Error> {
        let ledger = self.root.payload().ledger.as_ref().ok_or(Error::Burned)?
            .lock().map_err(|_| Error::Burned)?;
        if ledger.burned || self.root.payload().configured.get().is_some() {
            drop(ledger);
            #[cfg(test)]
            {
                drop(configured);
                early_request_observe(2, self.root.budget());
            }
            return Err(Error::Burned);
        }
        if let Err(configured) = self.root.payload().configured.set(configured) {
            drop(ledger);
            drop(configured);
            #[cfg(test)]
            early_request_observe(2, self.root.budget());
            return Err(Error::Burned);
        }
        self.committed = true;
        let result = OriginalSourcePlan { inner: Arc::clone(&self.root), request };
        drop(ledger);
        Ok(result)
    }

    // Bounded-only production cleanup: reverse parameter retirement destroys
    // the refused configured payload before its request grant and controller.
    // Deliberately no legacy cfg(test) pre-drop mask on the pre-set refusal.
    fn install_bounded(mut self, request: Option<RequestContinuationGrant>, configured: OwnedCharged<Configured>) -> Result<OriginalSourcePlan, Error> {
        #[cfg(test)]
        stage_s_install_checkpoint(0, &self.root);
        let ledger = self.root.payload().ledger.as_ref().ok_or(Error::Burned)?
            .lock().map_err(|_| Error::Burned)?;
        #[cfg(test)]
        stage_s_install_checkpoint(1, &self.root);
        if ledger.burned || self.root.payload().configured.get().is_some() {
            drop(ledger);
            return Err(Error::Burned);
        }
        #[cfg(test)]
        stage_s_install_checkpoint(2, &self.root);
        if let Err(configured) = self.root.payload().configured.set(configured) {
            drop(ledger);
            drop(configured);
            #[cfg(test)]
            early_request_observe(2, self.root.budget());
            return Err(Error::Burned);
        }
        self.committed = true;
        let result = OriginalSourcePlan { inner: Arc::clone(&self.root), request };
        drop(ledger);
        Ok(result)
    }

    /// Call only AFTER all fallible publication preparation. A sibling failure
    /// cannot be cleared here. Previously committed outputs are not revoked.
    pub(crate) fn commit(mut self) -> Result<OwnedExternalCharge, Error> {
        let ledger = self.root.payload().ledger.as_ref().ok_or(Error::Burned)?
            .lock().map_err(|_| Error::Burned)?;
        if ledger.burned {
            return Err(Error::Burned);
        }
        // Taking the original controller and marking success are one atomic
        // decision with respect to source-wide failures; no external work here.
        let controller = self.controller.take().ok_or(Error::Burned)?;
        self.committed = true;
        // Never change ledger.burned, including on successful commit.
        drop(ledger);
        Ok(controller)
    }
}

impl Drop for PrimitiveAttempt {
    fn drop(&mut self) {
        if !self.committed {
            if let Some(ledger) = self.root.payload().ledger.as_ref() {
                // Poison is itself sticky refusal. Recover only to record burn;
                // never panic in a destructor or clear mutex poison/burn state.
                let mut ledger = match ledger.lock() {
                    Ok(ledger) => ledger,
                    Err(poisoned) => poisoned.into_inner(),
                };
                ledger.burned = true;
            }
        }
        // Lock retires before controller/root fields and their backing owners.
        #[cfg(test)]
        if !self.committed { authenticated_entry_witness::failure_cleanup(&self.root); }
        #[cfg(test)]
        stage_s_record(4);
    }
}

pub(crate) const BOOTSTRAP_SOURCE_WORK: u64 = 1_000_000_000_000;
pub(crate) const BOOTSTRAP_CONFIG_BYTES: usize = 16 << 10;

/// Native-only unconfigured custody. Not source authority, input authentication,
/// or permission to read Python/checkpoint bytes. No Clone or ledger adoption.
/// Its private C9 input unit is NOT compatibility with the ordinary-serde SDK
/// configuration domain (numeric/duplicate semantics are not established).
pub(crate) struct SourceAdmission {
    root: Arc<OwnedCharged<Context>>,
    workload: DecoderWorkload,
    reserved: bool,
}

pub(crate) struct ReserveBootstrapPhase {
    attempt: PrimitiveAttempt,
    workload: DecoderWorkload,
}

/// Payment/custody proof for the private byte codec, not configured authority.
/// Only quote_decoding constructs it, after debiting this exact phase's ledger.
/// No extraction, commit, install, or conversion to prepared C9 input exists.
pub(crate) struct ReservedDecodeFunding {
    phase: ReserveBootstrapPhase,
}

impl ReservedDecodeFunding {
    pub(crate) fn codec_attempt(&self) -> &PrimitiveAttempt { &self.phase.attempt }
    pub(crate) fn check_usable(&self) -> Result<(), Error> { self.phase.attempt.check_usable() }
    // Borrowed private funding facade; never returns the phase/controller/root.
    pub(crate) fn lexical_identity(&self, budget: &Budget) -> Result<(), Error> {
        self.phase.attempt.check_usable()?;
        let controller = self.phase.attempt.controller.as_ref().ok_or(Error::Burned)?;
        if !std::ptr::eq(budget, self.phase.attempt.root.budget()) || !controller.is_for(budget) {
            return Err(Error::Counter);
        }
        if controller.payload_bytes() < OriginalSourcePlan::primitive_attempt_control_bytes()? {
            return Err(Error::Capacity);
        }
        Ok(())
    }
    pub(crate) fn lexical_debit(&self, amount: u128) -> Result<(), Error> {
        self.phase.attempt.debit(u64::try_from(amount).map_err(|_| Error::Overflow)?).map(|_| ())
    }
}

// Consuming point-lexical entry has an explicitly bounded metadata-only refusal
// envelope: identity/coverage/length/checked-layout arithmetic and one debit; no
// point/raw content reads, growth, factory, callback, retry or owner return.
// Failed entry is NOT prepaid. Success pays its named entry/control events before
// scanner creation. This is per invocation, not CPU/lock fuel or a physical stack
// bound, and does NOT exempt successful admission metadata from logical charges.
// Later slices debit this SAME attempt without a fee, escrow or decoder credit.

/// Only the admission-owned C9 path below can construct this type. The root in
/// its existing guard is admission identity, not a counter/byte equivalence.
pub(crate) struct PrivatePreparedConfiguration {
    source: OwnedCharged<ImportedValue>,
    attempt: PrimitiveAttempt,
    workload: DecoderWorkload,
}

// Lexical selection only. Legacy emitted items keep their original tokens and
// callees; dormant T helpers do not select fees or create an admission route.
macro_rules! seed_emit_item {
    (() ; $($item:tt)*) => { $($item)* };
}
macro_rules! define_seed_context_floor {
    ($emit:ident($($out:tt)*), $name:ident, $arc:ident,
        $slots:ident, $iter:ident, $bytes:ident) => {
        $emit! { ($($out)*) ;
fn $name() -> Result<usize, Error> {
    let $slots = [
        3 * size_of::<Context>(),
        3 * size_of::<OnceLock<OwnedCharged<Configured>>>(),
        3 * size_of::<OwnedCharged<Context>>(),
        3 * size_of::<Arc<OwnedCharged<Context>>>(),
        3 * size_of::<SourceAdmission>(),
        3 * size_of::<ReserveBootstrapPhase>(),
        3 * size_of::<PrivatePreparedConfiguration>(),
        3 * size_of::<Result<SourceAdmission, Error>>(),
        3 * size_of::<Result<ReserveBootstrapPhase, Error>>(),
        3 * size_of::<Result<PrivatePreparedConfiguration, Error>>(),
        3 * size_of::<Result<OwnedCharged<Configured>, OwnedCharged<Configured>>>(),
        3 * size_of::<json::Limits>(),
        3 * size_of::<Result<json::ValueQuote, json::Error>>(),
        3 * size_of::<json::ValueQuote>(),
        3 * size_of::<Result<OwnedCharged<ImportedValue>, json::Error>>(),
        3 * size_of::<OwnedCharged<Vec<u8>>>(),
        3 * size_of::<Result<OwnedCharged<Context>, NativeError>>(),
        3 * size_of::<Result<Arc<OwnedCharged<Context>>, Error>>(),
        3 * size_of::<Option<Ledger>>(),
        3 * size_of::<Mutex<Ledger>>(),
        3 * size_of::<Result<u64, std::num::TryFromIntError>>(),
        3 * size_of::<JsonPayment>(),
    ];
    let mut $iter = $slots.into_iter();
    let $bytes = add(std::mem::size_of_val(&$slots), std::mem::size_of_val(&$iter))?;
    $iter.try_fold(add($bytes, $arc::<OwnedCharged<Context>>()?)?, add)
}
        }
    };
}
define_seed_context_floor!(seed_emit_item(), context_control_bytes, arc_header_bytes, slots, iter, bytes);
define_seed_context_floor!(seed_emit_item(), stage_t_seed_context_control_bytes,
    stage_t_seed_arc_header_bytes, slots, iter, bytes);

// Continuation emits the same payload literal into both the legacy closure and
// the single operational T factory definition. No copied witness closure.
macro_rules! seed_context_payload {
    ($next:ident($($args:tt)*), $ledger:ident) => {
        $next! { ($($args)*) ; Context {
            configured: OnceLock::new(),
            ledger: $ledger.map(Mutex::new),
        } }
    };
}
macro_rules! seed_context_helper_payload {
    (($emit:ident($($out:tt)*), legacy, $name:ident, $floor:ident,
        $controller:ident, $ledger:ident, $charged:ident) ; $payload:expr) => {
        seed_context_helper_item!($emit($($out)*), $name, $floor,
            $controller, $ledger, $charged, |_| Ok($payload));
    };
    (($emit:ident($($out:tt)*), stage_t, $name:ident, $floor:ident,
        $controller:ident, $ledger:ident, $charged:ident) ; $payload:expr) => {
        seed_context_helper_item!($emit($($out)*), $name, $floor,
            $controller, $ledger, $charged, stage_t_context_builder($ledger));
    };
}
macro_rules! seed_context_helper_item {
    ($emit:ident($($out:tt)*), $name:ident, $floor:ident,
        $controller:ident, $ledger:ident, $charged:ident, $builder:expr) => {
        seed_context_helper_item!($emit($($out)*), $name, $floor,
            $controller, $ledger: Option<Ledger>, $charged, $builder);
    };
    ($emit:ident($($out:tt)*), $name:ident, $floor:ident,
        $controller:ident, $ledger:ident: $source:ty, $charged:ident, $builder:expr) => {
        $emit! { ($($out)*) ;
fn $name(
    $controller: OwnedExternalCharge,
    $ledger: $source,
) -> Result<Arc<OwnedCharged<Context>>, Error> {
    if $controller.payload_bytes() < $floor()? { return Err(Error::Capacity); }
    let $charged = $controller.try_build($builder).map_err(Error::Native)?;
    Ok(Arc::new($charged))
}
        }
    };
}
macro_rules! define_seed_context_helper {
    ($emit:ident($($out:tt)*), $mode:ident, $name:ident, $floor:ident,
        $controller:ident, $ledger:ident, $charged:ident) => {
        seed_context_payload!(seed_context_helper_payload($emit($($out)*),
            $mode, $name, $floor, $controller, $ledger, $charged), $ledger);
    };
}
macro_rules! seed_context_factory_payload {
    (($emit:ident($($out:tt)*), $ledger:ident) ; $payload:expr) => {
        $emit! { ($($out)*) ;
fn stage_t_context_builder($ledger: Option<Ledger>)
    -> impl FnOnce(&Budget) -> Result<Context, NativeError>
{
    move |_| Ok($payload)
}
        }
    };
}
macro_rules! define_seed_context_factory {
    ($emit:ident($($out:tt)*), $ledger:ident) => {
        seed_context_payload!(seed_context_factory_payload($emit($($out)*), $ledger), $ledger);
    };
}
define_seed_context_factory!(seed_emit_item(), ledger);
define_seed_context_helper!(seed_emit_item(), legacy, new_context, context_control_bytes,
    controller, ledger, charged);
define_seed_context_helper!(seed_emit_item(), stage_t, new_context_stage_t,
    stage_t_seed_context_control_bytes, controller, ledger, charged);

fn stage_t_seed_sum_exceeds(n: u64) -> bool { n > 40 }
fn stage_t_seed_layout_error(_: std::alloc::LayoutError) -> Error { Error::Overflow }

macro_rules! define_seed_root_floor {
    ($emit:ident($($out:tt)*), [$($visibility:tt)*], $name:ident,
        $floor:ident, $bytes:ident) => {
        $emit! { ($($out)*) ;
    $($visibility)* fn $name() -> Result<usize, Error> {
        let $bytes = add($floor()?, EARLY_QUERY_PEAK_BYTES)?;
        add($bytes, EARLY_RESERVE_ENTRY_BYTES)
    }
        }
    };
}

macro_rules! seed_emit_expression {
    (() ; $body:expr) => { $body };
}
// One token source for the four short-circuit rejection predicates. The test
// continuation may count evaluated predicates without changing legacy bodies.
macro_rules! seed_admission_predicates {
    ($next:ident($($args:tt)*), $workload:ident, [$($predicate:tt)*]) => {
        $next! { ($($args)*) ;
            [$workload.batch != 1]
            [$workload.max_input_tokens == 0]
            [!(1..=8).contains(&$workload.max_new_tokens)]
            [$workload.max_input_tokens.checked_add($workload.max_new_tokens).is_none_or($($predicate)*)]
        }
    };
}
macro_rules! define_seed_admission_body {
    ($emit:ident($($out:tt)*), $controller:ident, $workload:ident,
        $used:expr, $limit:expr, $root_floor:ident, $context:ident,
        [$($predicate:tt)*]) => {
        seed_admission_predicates! { seed_admission_body_predicates(
            $emit($($out)*), $controller, $workload,
            [Some(Ledger { used: $used, limit: $limit, burned: false })],
            $root_floor, $context), $workload, [$($predicate)*] }
    };
}
macro_rules! seed_admission_body_predicates {
    (($emit:ident($($out:tt)*), $controller:ident, $workload:ident,
        [$ledger:expr], $root_floor:ident, $context:ident) ;
        [$($batch:tt)*] [$($input:tt)*] [$($new:tt)*] [$($sum:tt)*]) => {
        $emit! { ($($out)*) ; {
        // Closed request envelope, no parsed configuration dimensions needed.
        if $($batch)* || $($input)* || $($new)* || $($sum)*
        { return Err(Error::Capacity); }
        // Query has no working/cover yet; reservation can fail before its child
        // exists. Both small entry inventories stay on this root, never work S.
        if $controller.payload_bytes() < Self::$root_floor()? { return Err(Error::Capacity); }
        Ok(Self {
            root: $context($controller, $ledger)?,
            $workload,
            reserved: false,
        })
        } }
    };
}
macro_rules! admission_new_body {
    ($controller:ident, $workload:ident, $used:expr, $limit:expr) => {
        define_seed_admission_body!(seed_emit_expression(), $controller, $workload,
            $used, $limit, root_control_bytes, new_context, [|n| n > 40])
    };
}

impl SourceAdmission {
    define_seed_root_floor!(seed_emit_item(), [pub(crate)], root_control_bytes,
        context_control_bytes, bytes);
    define_seed_root_floor!(seed_emit_item(), [], root_control_bytes_stage_t,
        stage_t_seed_context_control_bytes, bytes);

    pub(crate) fn new(controller: OwnedExternalCharge, workload: DecoderWorkload) -> Result<Self, Error> {
        admission_new_body!(controller, workload, 0, BOOTSTRAP_SOURCE_WORK)
    }

    pub(crate) fn new_stage_s(controller: OwnedExternalCharge, workload: DecoderWorkload, user_source_cap: u64) -> Result<Self, Error> {
        let limit = user_source_cap.min(BOOTSTRAP_SOURCE_WORK);
        if limit < STAGE_S_INITIAL_SEED { return Err(Error::Work); }
        admission_new_body!(controller, workload, STAGE_S_INITIAL_SEED, limit)
    }

    // Separate initial USED ledger, never a quota increase or a later debit.
    pub(crate) fn new_append_s(controller: OwnedExternalCharge, workload: DecoderWorkload, user_source_cap: u64) -> Result<Self, Error> {
        let limit = user_source_cap.min(BOOTSTRAP_SOURCE_WORK);
        if limit < APPEND_INITIAL_USED { return Err(Error::Work); }
        admission_new_body!(controller, workload, APPEND_INITIAL_USED, limit)
    }

    pub(crate) fn check_append_install(&self, funded: &FundedRequestSource) -> Result<(), Error> {
        self.check_append_plan(&funded.original)
    }

    fn check_append_plan(&self, plan: &OriginalSourcePlan) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.root, plan.root())
            || !Arc::ptr_eq(&self.root, &plan.inner)
            || plan.inner.payload().configured.get().is_none()
        { return Err(Error::Counter); }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn check_append_plan_for_test(&self, plan: &OriginalSourcePlan) -> Result<(), Error> {
        self.check_append_plan(plan)
    }

    #[cfg(test)]
    pub(crate) fn append_plan_for_test(funded: &FundedRequestSource) -> &OriginalSourcePlan {
        &funded.original
    }

    #[cfg(test)]
    pub(crate) fn append_configured_for_test(plan: &OriginalSourcePlan) -> bool {
        plan.inner.payload().configured.get().is_some()
    }

    #[cfg(test)]
    pub(crate) fn append_ledger_for_test(&self) -> Result<(u64,u64,bool),Error> {
        let ledger=self.root.payload().ledger.as_ref().ok_or(Error::Burned)?
            .lock().map_err(|_|Error::Burned)?;
        Ok((ledger.used,ledger.limit,ledger.burned))
    }

    pub(crate) fn new_stage_t(
        controller: OwnedExternalCharge, workload: DecoderWorkload, user_source_cap: u64,
    ) -> Result<Self, Error> {
        let limit = user_source_cap.min(BOOTSTRAP_SOURCE_WORK);
        if limit < crate::replicated_decoder::T_INITIAL_SEED { return Err(Error::Work); }
        Self::seed_admission_envelope_stage_t(
            controller, workload, crate::replicated_decoder::T_INITIAL_SEED, limit,
        )
    }

    // Structural operands only: neither stored value establishes payment or fit.
    // Future candidate constructor must clamp/reject first and price this extra
    // boundary. No producer take/install or admission route exists in this cut.
    fn seed_admission_envelope_stage_t(
        controller: OwnedExternalCharge, workload: DecoderWorkload, used: u64, limit: u64,
    ) -> Result<Self, Error> {
        define_seed_admission_body!(seed_emit_expression(), controller, workload,
            used, limit, root_control_bytes_stage_t, new_context_stage_t, [stage_t_seed_sum_exceeds])
    }

    pub(crate) fn reserve_bootstrap_phase(
        &mut self, controller: OwnedExternalCharge, visits: u64,
    ) -> Result<ReserveBootstrapPhase, Error> {
        if self.reserved || self.root.payload().configured.get().is_some() { return Err(Error::Burned); }
        let attempt = begin_attempt(&self.root, controller, visits)?;
        self.reserved = true;
        Ok(ReserveBootstrapPhase { attempt, workload: self.workload })
    }

    pub(crate) fn check_prepared(&self, prepared: &PrivatePreparedConfiguration) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.root, &prepared.attempt.root) { return Err(Error::Counter); }
        Ok(())
    }

    pub(crate) fn configure(
        self, prepared: PrivatePreparedConfiguration, working: OwnedExternalCharge, limits: Limits,
    ) -> Result<OriginalSourcePlan, Error> {
        self.check_prepared(&prepared)?;
        if limits.max_work > BOOTSTRAP_SOURCE_WORK || limits.max_working_payload > MAX_ALLOCATION_BYTES {
            return Err(Error::Capacity);
        }
        let PrivatePreparedConfiguration { source, attempt, .. } = prepared;
        quote_on_root(source, working, self.workload, limits, attempt, JsonPayment::Prepaid)?.construct()
    }
}

impl Drop for SourceAdmission {
    fn drop(&mut self) {
        if self.root.payload().configured.get().is_none() {
            if let Some(ledger) = self.root.payload().ledger.as_ref() {
                let mut ledger = match ledger.lock() {
                    Ok(ledger) => ledger,
                    Err(poisoned) => poisoned.into_inner(),
                };
                ledger.burned = true;
            }
        }
    }
}

impl ReserveBootstrapPhase {
    /// Inert preconfiguration step. Retains this SAME uncommitted phase; the
    /// already-paid reservation fee is neither repeated nor refunded. Errors,
    /// quote abandonment and pending-output abandonment burn the actual root.
    pub(crate) fn quote_decoding(
        self, raw: OwnedCharged<Vec<u8>>, working: OwnedExternalCharge,
        limits: crate::json_bytes_codec::Limits,
    ) -> Result<crate::json_bytes_codec::ReservedCodecQuote, crate::json_bytes_codec::Error> {
        use crate::json_bytes_codec::{self as codec, Error as CodecError};
        // Aggregate custody is bound before any fallible check. Raw retires
        // before the existing attempt/controller, all before working coverage.
        struct Incoming {
            raw: OwnedCharged<Vec<u8>>,
            phase: ReserveBootstrapPhase,
            working: OwnedExternalCharge,
        }
        let incoming = Incoming { raw, phase: self, working };
        // This new inert step cannot enlarge the closed bootstrap envelope.
        let limits = codec::Limits {
            max_source_bytes: limits.max_source_bytes.min(BOOTSTRAP_CONFIG_BYTES),
            max_work: limits.max_work.min(BOOTSTRAP_SOURCE_WORK),
            max_working_payload: limits.max_working_payload.min(MAX_ALLOCATION_BYTES),
            ..limits
        };
        let controller = incoming.phase.attempt.controller.as_ref()
            .ok_or(CodecError::Source(Error::Burned))?;
        if !controller.is_for(incoming.phase.attempt.root.budget()) {
            return Err(CodecError::Counter);
        }
        if controller.payload_bytes() < OriginalSourcePlan::primitive_attempt_control_bytes()
            .map_err(CodecError::Source)? { return Err(CodecError::Capacity); }
        let admission = codec::reserve_decode_admission(
            &incoming.raw, &incoming.working, incoming.phase.attempt.root.budget(),
            controller.charged_bytes(),
        )?;
        // BEFORE detection/content reads. Existing phase visits/fee remain in
        // Ledger.used; this adds only codec visits and new transition controls.
        incoming.phase.attempt.debit(admission.visits()).map_err(CodecError::Source)?;
        let Incoming { raw, phase, working } = incoming;
        codec::quote_reserved(raw, working, ReservedDecodeFunding { phase }, admission, limits)
    }

    pub(crate) fn prepare_configuration(
        self, raw: OwnedCharged<Vec<u8>>, working: OwnedExternalCharge,
    ) -> Result<PrivatePreparedConfiguration, Error> {
        if !working.is_for(self.attempt.root.budget())
            || !std::ptr::eq(raw.budget(), self.attempt.root.budget()) { return Err(Error::Counter); }
        if raw.payload().is_empty() || raw.payload().len() > BOOTSTRAP_CONFIG_BYTES {
            return Err(Error::Capacity);
        }
        let limits = bootstrap_json_limits();
        // Conservative C9 allowance paid BEFORE quote/parser; reported actual
        // work is deliberately NOT charged a second time after construction.
        self.attempt.debit(u64::try_from(limits.max_work).map_err(|_| Error::Work)?)?;
        let source = json::quote(raw, working, limits).map_err(|_| Error::Quote)?
            .construct().map_err(|_| Error::Factory)?;
        Ok(PrivatePreparedConfiguration { source, attempt: self.attempt, workload: self.workload })
    }
}

const BOOTSTRAP_JSON_MAX_WORK: u128 = 1_000_000_000;

pub(crate) fn bootstrap_json_limits() -> json::Limits {
    json::Limits {
        max_source_bytes: BOOTSTRAP_CONFIG_BYTES,
        max_nodes: 65536,
        max_depth: 16,
        max_string_bytes: 1 << 20,
        max_number_bytes: 64,
        max_number_work: 100_000_000,
        max_work: BOOTSTRAP_JSON_MAX_WORK,
        max_payload_bytes: 8 << 20,
    }
}

impl PrivatePreparedConfiguration {
    pub(crate) fn workload(&self) -> DecoderWorkload { self.workload }
    pub(crate) fn configuration(&self) -> &OwnedCharged<ImportedValue> { &self.source }
    prepared_policy_item!(prepay_policy, debit, self, visits, policy_unit_legacy);
    prepared_policy_item!(prepay_policy_stage_t, debit_stage_t, self, visits, policy_unit_stage_t);
}

macro_rules! define_prepared_bootstrap {
    ($name:ident, $bootstrap:ident) => {
impl PrivatePreparedConfiguration {
    pub(crate) fn $name(&self, limits: Limits) -> Result<usize, Error> {
        let ledger = self.attempt.root.payload().ledger.as_ref().ok_or(Error::Burned)?
            .lock().map_err(|_| Error::Burned)?;
        if ledger.burned { return Err(Error::Burned); }
        let remaining = ledger.limit.min(limits.max_work).checked_sub(ledger.used).ok_or(Error::Work)?;
        drop(ledger);
        let input = input_limits(&self.source, limits, remaining)?;
        let bootstrap = source_work::$bootstrap(input, limits.factory).map_err(|_| Error::Quote)?;
        add(control_bytes()?, bootstrap.bootstrap_bytes)
    }
}
    };
}
define_prepared_bootstrap!(bootstrap_bytes, bootstrap);
define_prepared_bootstrap!(bootstrap_bytes_bounded, bootstrap_bounded);

enum JsonPayment { LegacyReported, Prepaid }

#[derive(Clone, Copy)]
struct Prepared {
    input: SourceInputLimits,
    work: SourceWorkQuote,
    model_factory_bytes: usize,
    model_retained_bytes: usize,
    request: Option<RequestPreparation>,
}

#[derive(Clone, Copy)]
struct RequestPreparation {
    limits: source_work::RequestSourceLimits,
    work: source_work::RequestSourceWork,
}

struct Quoting {
    source: OwnedCharged<ImportedValue>,
    working: OwnedExternalCharge,
    attempt: PrimitiveAttempt,
}

/// Owns the original imported configuration and real working reservation.
/// No borrowed quote/frame survives its preparation or movement into Context.
pub struct SourceQuote {
    source: OwnedCharged<ImportedValue>,
    working: OwnedExternalCharge,
    limits: Limits,
    workload: DecoderWorkload,
    prepared: Prepared,
    resources: Resources,
    attempt: PrimitiveAttempt,
    request: Option<RequestContinuationGrant>,
}

// Production expands to the EXACT existing expression: no helper call, alias
// cell or new legacy endpoint. Tests observe the returned Err after try_build
// dropped its consumed charge, BEFORE the existing outer map_err is applied.
#[cfg(not(test))]
macro_rules! early_request_observe_build_result {
    ($result:expr, $budget:expr) => { $result };
}
#[cfg(test)]
macro_rules! early_request_observe_build_result {
    ($result:expr, $budget:expr) => {{
        let result = $result;
        if result.is_err() { early_request_observe(1, $budget); }
        result
    }};
}

impl SourceQuote {
    #[cfg(test)]
    pub(crate) fn raw_configuration_for_construct_witness(&self) -> &[u8] {
        self.source.payload().raw()
    }

    pub fn resources(&self) -> Resources {
        self.resources
    }
}

macro_rules! source_construct_install {
    (legacy, $attempt:ident, $charged:ident, $request:ident) => { $attempt.install($charged, $request) };
    (bounded, $attempt:ident, $charged:ident, $request:ident) => {{
        #[cfg(test)]
        STAGE_S_INSTALL_EMISSIONS.with(|n| n.set(n.get() + 1));
        $attempt.install_bounded($request, $charged)
    }};
}
// Expand the original first two operations in place: no extra production call,
// allocation, ownership move, or change to failure/drop ordering.
macro_rules! source_construct_working_prefix {
    ($this:ident) => {
        $this.attempt.check_usable()?;
        // Preserve aggregate drop order if growth refuses before the builder
        // owns source: imported/raw payload first, phase/root controls last.
        $this.working.resize_payload($this.working.payload_bytes().max($this.resources.required_working_payload))
            .map_err(Error::Native)?;
    };
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceWorkingResizeWitness {
    pub config_matches: bool,
    pub working_matches: bool,
    pub attempt_matches: bool,
    pub controller_matches: bool,
    pub required_payload: usize,
    pub payload_before: usize,
    pub payload_after: usize,
    pub charged_before: usize,
    pub charged_after: usize,
    pub used_before: usize,
    pub used_after: usize,
    pub error: Option<Error>,
}

#[cfg(test)]
impl SourceQuote {
    /// Consume a real accepted quote, run only the shared constructor prefix,
    /// and observe live owners before retirement. Never enter try_build.
    pub(crate) fn working_resize_witness_for_test(mut self, budget: &Budget) -> SourceWorkingResizeWitness {
        let mut witness = SourceWorkingResizeWitness {
            config_matches: std::ptr::eq(self.source.budget(), budget)
                && std::ptr::eq(self.source.payload().budget(), budget)
                && std::ptr::eq(self.source.payload().raw_owner().budget(), budget),
            working_matches: self.working.is_for(budget),
            attempt_matches: std::ptr::eq(self.attempt.root.budget(), budget),
            controller_matches: self.attempt.controller.as_ref().is_some_and(|guard| guard.is_for(budget)),
            required_payload: self.resources.required_working_payload,
            payload_before: self.working.payload_bytes(),
            payload_after: 0,
            charged_before: self.working.charged_bytes(),
            charged_after: 0,
            used_before: budget.used_bytes(),
            used_after: 0,
            error: None,
        };
        let result: Result<(), Error> = (|| {
            source_construct_working_prefix!(self);
            Ok(())
        })();
        witness.error = result.err();
        witness.payload_after = self.working.payload_bytes();
        witness.charged_after = self.working.charged_bytes();
        witness.used_after = budget.used_bytes();
        witness
    }
}

macro_rules! define_source_construct {
    ($visibility:vis $name:ident, $build:ident, $mode:ident $(, $grant:ident)?) => {
impl SourceQuote {
    $visibility fn $name(mut self) -> Result<OriginalSourcePlan, Error> {
        source_construct_working_prefix!(self);
        let Self {
            source,
            working,
            limits,
            workload,
            prepared,
            resources,
            attempt,
            request,
        } = self;
        let mut failure = None;
        // try_build prices Configured inline/padding BEFORE the second quote or
        // original factory. The SAME charge subsequently lives INSIDE the cell.
        let charged = early_request_observe_build_result!(working
            .try_build(|_| {
                let result = (|| {
                    // Same-counter working/inline reservation includes ALL
                    // source owners and construction scratch before the factory.
                    source
                        .budget()
                        .admit_peak(source.budget().used_bytes())
                        .map_err(Error::Native)?;
                    $(let $grant = request.as_ref().ok_or(Error::Quote)?;)?
                    let (plan, header) = $build(source.payload(), workload, limits, prepared, &attempt $(, $grant)?)?;
                    Ok(Configured {
                        plan,
                        header,
                        workload,
                        configuration: Configuration::Original(source),
                        resources,
                        #[cfg(test)]
                        retirement_probe: StageSDropProbe,
                    })
                })();
                result.map_err(|error| {
                    failure = Some(error);
                    NativeError::Resource
                })
            }), attempt.root.budget())
            .map_err(|native| failure.unwrap_or(Error::Native(native)))?;
        #[cfg(test)]
        {
            // The model factory and census completed successfully. Release the
            // slot borrow before abandoning a genuine same-root sibling.
            let sibling = PREINSTALL_SIBLING_BURN.with(|slot| slot.borrow_mut().take());
            drop(sibling);
        }
        source_construct_install!($mode, attempt, charged, request)
    }
}
    };
}
define_source_construct!(pub construct, build_plan, legacy);
define_source_construct!(pub(crate) construct_bounded, build_plan_bounded, bounded);
#[cfg(test)]
define_source_construct!(construct_append_prefill_for_test, build_plan_append_prefill, bounded, append_grant);

impl OriginalSourcePlan {
    /// Conservative named logical control/Arc/move overlap for begin, commit,
    /// and abandonment. Existing root allocation stays under its original guard;
    /// its Arc header is additionally covered here, not newly allocated/adopted.
    /// Not a physical stack, allocator, parser, factory, or CPU-fuel quotation.
    pub(crate) fn primitive_attempt_control_bytes() -> Result<usize, Error> {
        // This inventory is needed even BEFORE entering a funded attempt. Its
        // walk must therefore be const evaluation, not lazy/runtime quotation.
        // Preserve the former array/iterator/AttemptDebit allowances exactly;
        // removing runtime visits does not reduce any caller's capacity quote.
        const BASE: Result<usize, Error> = {
            let slots = [
                4 * size_of::<PrimitiveAttempt>(),
                3 * size_of::<Result<PrimitiveAttempt, Error>>(),
                4 * size_of::<OwnedExternalCharge>(),
                2 * size_of::<Option<OwnedExternalCharge>>(),
                2 * size_of::<Result<OwnedExternalCharge, Error>>(),
                3 * size_of::<Arc<OwnedCharged<Context>>>(),
                3 * size_of::<&Arc<OwnedCharged<Context>>>(),
                2 * size_of::<&OriginalSourcePlan>(),
                2 * size_of::<&Mutex<Ledger>>(),
                size_of::<Option<&Mutex<Ledger>>>(),
                2 * size_of::<MutexGuard<'_, Ledger>>(),
                size_of::<LockResult<MutexGuard<'_, Ledger>>>(),
                size_of::<std::sync::PoisonError<MutexGuard<'_, Ledger>>>(),
                size_of::<Result<(), Error>>(),
                3 * size_of::<Result<u64, Error>>(),
                2 * size_of::<Option<u64>>(),
                4 * size_of::<u64>(),
                4 * size_of::<usize>(),
                2 * size_of::<Result<usize, Error>>(),
                2 * size_of::<Option<usize>>(),
                2 * size_of::<bool>(),
            ];
            let mut bytes = size_of::<[usize; 21]>()
                .checked_add(size_of::<std::array::IntoIter<usize, 21>>());
            bytes = match bytes {
                Some(n) => n.checked_add(3 * size_of::<AttemptDebit>()),
                None => None,
            };
            let mut i = 0;
            while i < 21 {
                bytes = match bytes {
                    Some(n) => n.checked_add(slots[i]),
                    None => None,
                };
                i += 1;
            }
            match bytes { Some(n) => Ok(n), None => Err(Error::Overflow) }
        };
        add(BASE?, arc_header_bytes::<OwnedCharged<Context>>()?)
    }

    /// Debit visits plus a positive one-unit attempt fee under the original
    /// cumulative work ceiling BEFORE any caller factory/publication work.
    /// Counter/capacity refusals do not enter or burn the source ledger. Once
    /// admitted, overflow/exhaustion and later abandonment/error/unwind burn all
    /// siblings; no work refund, fresh budget, or renewable attempt counter.
    pub(crate) fn begin_primitive_attempt(
        &self,
        controller: OwnedExternalCharge,
        visits: u64,
    ) -> Result<PrimitiveAttempt, Error> {
        if !controller.is_for(self.budget()) {
            return Err(Error::Counter);
        }
        if controller.payload_bytes() < Self::primitive_attempt_control_bytes()? {
            return Err(Error::Capacity);
        }
        begin_attempt(self.root(), controller, visits)
    }

    /// Known logical slots for compiler metadata's shared-ledger transition.
    /// No allocation/factory/CPU-fuel/physical-callframe authority follows.
    pub(crate) fn compiler_metadata_control_bytes() -> Result<usize, Error> {
        metadata_control_bytes()
    }
}

#[cfg(test)]
#[test]
fn primitive_attempt_control_bytes_matches_old_layout_inventory() {
    // Independent literal old inventory and runtime old fold, TEST ONLY.
    // Production BASE is not inspected/reused by this comparison. Tests UNRUN.
    let slots = [
        4 * size_of::<PrimitiveAttempt>(),
        3 * size_of::<Result<PrimitiveAttempt, Error>>(),
        4 * size_of::<OwnedExternalCharge>(),
        2 * size_of::<Option<OwnedExternalCharge>>(),
        2 * size_of::<Result<OwnedExternalCharge, Error>>(),
        3 * size_of::<Arc<OwnedCharged<Context>>>(),
        3 * size_of::<&Arc<OwnedCharged<Context>>>(),
        2 * size_of::<&OriginalSourcePlan>(),
        2 * size_of::<&Mutex<Ledger>>(),
        size_of::<Option<&Mutex<Ledger>>>(),
        2 * size_of::<MutexGuard<'_, Ledger>>(),
        size_of::<LockResult<MutexGuard<'_, Ledger>>>(),
        size_of::<std::sync::PoisonError<MutexGuard<'_, Ledger>>>(),
        size_of::<Result<(), Error>>(),
        3 * size_of::<Result<u64, Error>>(),
        2 * size_of::<Option<u64>>(),
        4 * size_of::<u64>(),
        4 * size_of::<usize>(),
        2 * size_of::<Result<usize, Error>>(),
        2 * size_of::<Option<usize>>(),
        2 * size_of::<bool>(),
    ];
    let mut iter = slots.into_iter();
    let bytes = add(std::mem::size_of_val(&slots), std::mem::size_of_val(&iter)).unwrap();
    let bytes = add(bytes, arc_header_bytes::<OwnedCharged<Context>>().unwrap()).unwrap();
    let bytes = add(bytes, 3 * size_of::<AttemptDebit>()).unwrap();
    let old = iter.try_fold(bytes, add);
    assert_eq!(OriginalSourcePlan::primitive_attempt_control_bytes(), old);
}

fn begin_attempt(
    root: &Arc<OwnedCharged<Context>>,
    controller: OwnedExternalCharge,
    visits: u64,
) -> Result<PrimitiveAttempt, Error> {
    enter_attempt(root, controller, AttemptDebit::Primitive(visits))
}

// Existing native source construction/lowering already pays source_work's quote
// fee. Preserve legacy debit exactly; new primitive/bootstrap adds visits+1.
enum AttemptDebit { Primitive(u64), ExistingSource }

fn enter_attempt(
    root: &Arc<OwnedCharged<Context>>, controller: OwnedExternalCharge, debit: AttemptDebit,
) -> Result<PrimitiveAttempt, Error> {
        if !controller.is_for(root.budget()) { return Err(Error::Counter); }
        if controller.payload_bytes() < OriginalSourcePlan::primitive_attempt_control_bytes()? {
            return Err(Error::Capacity);
        }
        let mut ledger = root.payload().ledger.as_ref().ok_or(Error::Burned)?
            .lock().map_err(|_| Error::Burned)?;
        if ledger.burned {
            return Err(Error::Burned);
        }
        ledger.burned = true;
        let debit = match debit {
            AttemptDebit::Primitive(visits) => visits.checked_add(1).ok_or(Error::Work)?,
            AttemptDebit::ExistingSource => 0,
        };
        let used = ledger.used.checked_add(debit)
            .filter(|used| *used <= ledger.limit).ok_or(Error::Work)?;
        ledger.used = used;
        let attempt = PrimitiveAttempt {
            #[cfg(test)]
            retirement_probe: StageSDropProbe,
            root: Arc::clone(root),
            controller: Some(controller),
            committed: false,
        };
        ledger.burned = false;
        drop(ledger);
        // No ledger mutex crosses into external/parser/read/writer work.
        Ok(attempt)
}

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
        ] {
            bytes = add(bytes, n)?;
        }
        Ok(bytes)
}

macro_rules! prepay_metadata_item {
    ($(#[$attr:meta])* $name:ident, $target:ident, $this:ident, $controller:ident, $visits:ident) => {
    $(#[$attr])* pub(crate) fn $name(
        &$this,
        $controller: &OwnedExternalCharge,
        $visits: u64,
    ) -> Result<(), Error> {
        $this.$target($controller, $visits)
    }
    };
}
macro_rules! prepay_primitive_item {
    ($(#[$attr:meta])* $name:ident, $this:ident, $controller:ident, $visits:ident, $ledger:ident, $used:ident,
        $poison:ident, $accumulate:ident) => {
    $(#[$attr])* pub(crate) fn $name(
        &$this,
        $controller: &OwnedExternalCharge,
        $visits: u64,
    ) -> Result<(), Error> {
        if !$controller.is_for($this.budget()) {
            return Err(Error::Counter);
        }
        if $controller.payload_bytes() < Self::compiler_metadata_control_bytes()? {
            return Err(Error::Capacity);
        }
        let mut $ledger = $this
            .root()
            .payload()
            .ledger
            .as_ref()
            .ok_or(Error::Burned)?
            .lock()
            .map_err($poison!())?;
        if $ledger.burned {
            return Err(Error::Burned);
        }
        $ledger.burned = true;
        let $used = $accumulate!($ledger, $visits);
        $ledger.used = $used;
        $ledger.burned = false;
        Ok(())
    }
    };
}

impl OriginalSourcePlan {
    prepay_metadata_item! {
    /// Compiler-private bounded metadata visits share the original source's
    /// cumulative quota. Not native WorkBudget, an input/proof issuer or CPU fuel.
    /// An admitted transition error burns all lowering siblings; no refund/reset.
    prepay_compiler_metadata, prepay_primitive_work, self, controller, visits
    }
    prepay_metadata_item!(t09_prepay_compiler_metadata, t09_prepay_primitive_work, self, controller, visits);

    prepay_primitive_item! {
    /// Method-neutral logical primitive work shares the SAME original source
    /// ledger as lowering and compiler metadata. No independent quota, numeric
    /// profile, source authority, CPU fuel, retry credit or refund is created.
    /// Caller reserves transition controls and prepays before doing the work.
    /// Failed cumulative admission burns every sibling exactly as lowering does.
    prepay_primitive_work, self, controller, visits, ledger, used,
        prepay_poison_legacy, prepay_accumulate_legacy
    }
    prepay_primitive_item!(t09_prepay_primitive_work, self, controller, visits, ledger, used,
        prepay_poison_t09, prepay_accumulate_t09);

    pub fn workload(&self) -> DecoderWorkload {
        self.inner.payload().workload
    }

    /// Allocation-free bootstrap query for SAME-source lowering. Read the actual
    /// shared remaining ledger, not this handle's historical resource summary.
    /// This returns required reservation bytes, NOT a permit or source/epoch
    /// authority. `lower` must still receive a real same-counter controller and
    /// atomically recheck/debit work before any query pool/factory allocation.
    pub fn lower_bootstrap_bytes(&self, limits: Limits) -> Result<usize, Error> {
        let ledger = self
            .root()
            .payload()
            .ledger
            .as_ref()
            .ok_or(Error::Burned)?
            .lock()
            .map_err(|_| Error::Burned)?;
        if ledger.burned {
            return Err(Error::Burned);
        }
        let remaining = ledger
            .limit
            .min(limits.max_work)
            .checked_sub(ledger.used)
            .filter(|n| *n != 0)
            .ok_or(Error::Work)?;
        drop(ledger);
        let input = input_limits(self.configuration(), limits, remaining)?;
        let bootstrap = source_work::bootstrap(input, limits.factory).map_err(|_| Error::Quote)?;
        let phase = add(control_bytes()?, bootstrap.bootstrap_bytes)?;
        add(phase, add(Self::primitive_attempt_control_bytes()?, size_of::<OwnedExternalCharge>())?)
    }

    pub fn plan(&self) -> &DecoderPlan {
        &self.inner.payload().plan
    }
    pub fn header(&self) -> &census::Header {
        &self.inner.payload().header
    }
    pub fn budget(&self) -> &Budget {
        self.inner.budget()
    }
    pub fn resources(&self) -> Resources {
        self.inner.payload().resources
    }

    fn root(&self) -> &Arc<OwnedCharged<Context>> {
        match &self.inner.payload().configuration {
            Configuration::Original(_) => &self.inner,
            Configuration::OriginalContext(root) => root,
        }
    }

    fn configuration(&self) -> &OwnedCharged<ImportedValue> {
        match &self.root().payload().configuration {
            Configuration::Original(value) => value,
            Configuration::OriginalContext(_) => unreachable!("private original context invariant"),
        }
    }

    pub fn raw_configuration(&self) -> &[u8] {
        self.configuration().payload().raw()
    }

    /// Reference identity of actual factory/source custody, never digest equality.
    pub fn same_origin(&self, other: &Self) -> bool {
        Arc::ptr_eq(self.root(), other.root())
    }
    pub fn same_plan(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Reinvoke the SAME original config factory for a new workload. This links
    /// source provenance only: no request epoch/token lineage or import issuer.
    /// Source-wide construction quota cannot fork, reset, or refund via plans.
    pub fn lower(
        &self,
        mut working: OwnedExternalCharge,
        workload: DecoderWorkload,
        limits: Limits,
    ) -> Result<Self, Error> {
        let source = self.configuration();
        check_counter(source, &working)?;
        // Every concurrent caller supplies its own real controller reservation
        // BEFORE creating lock/result slots. A foreign/unadmitted caller never
        // enters the source transition; no sibling's control allowance is lent.
        if working.payload_bytes() < control_bytes()? {
            return Err(Error::Capacity);
        }
        let root = self.root();
        let attempt = enter_attempt(root,
            working.split_owned(Self::primitive_attempt_control_bytes()?).map_err(Error::Native)?,
            AttemptDebit::ExistingSource)?;
        let ledger = root.payload().ledger.as_ref().ok_or(Error::Burned)?
            .lock().map_err(|_| Error::Burned)?;
        if ledger.burned { return Err(Error::Burned); }
        let limit = ledger.limit.min(limits.max_work);
        let remaining = limit.checked_sub(ledger.used).ok_or(Error::Work)?;
        drop(ledger);
        let input = input_limits(source, limits, remaining)?;
        let bootstrap = source_work::bootstrap(input, limits.factory).map_err(|_| Error::Quote)?;
        check_bootstrap(&working, bootstrap.bootstrap_bytes)?;
        let first = bootstrap.quote_work;
        attempt.debit(first)?;
        let prepared = prepare(source.payload(), workload, limits, input)?;
        let remainder = prepared
            .work
            .total_work()
            .checked_sub(first)
            .ok_or(Error::Work)?;
        let total = attempt.debit(remainder)?;
        if total > limit { return Err(Error::Work); }
        // Pay ALL pending qualified work before growth, original factory or Arc.
        let incoming = add(
            add(add(root.charged_bytes(), root.payload().configured.get().ok_or(Error::Burned)?.charged_bytes())?, source.charged_bytes())?,
            add(source.payload().raw_owner().charged_bytes(), attempt.controller.as_ref().ok_or(Error::Burned)?.charged_bytes())?,
        )?;
        // Both Context and its cell are admitted/constructed before the model
        // factory. Derived Configured retains the actual original root only.
        let context = new_context(
            working.split_owned(context_control_bytes()?).map_err(Error::Native)?, None,
        )?;
        let resources = resources(add(incoming, context.charged_bytes())?, &working, prepared, total, limits)?;
        working.resize_payload(working.payload_bytes().max(resources.required_working_payload))
            .map_err(Error::Native)?;
        let mut failure = None;
        let charged = working
            .try_build(|_| {
                if let Err(error) = self.budget().admit_peak(self.budget().used_bytes()) {
                    failure = Some(Error::Native(error));
                    return Err(NativeError::Resource);
                }
                let result =
                    build_plan(source.payload(), workload, limits, prepared, &attempt).map(|(plan, header)| Configured {
                        #[cfg(test)]
                        retirement_probe: StageSDropProbe,
                        plan,
                        header,
                        workload,
                        configuration: Configuration::OriginalContext(Arc::clone(root)),
                        resources,
                    });
                result.map_err(|error| {
                    failure = Some(error);
                    NativeError::Resource
                })
            })
            .map_err(|native| failure.unwrap_or(Error::Native(native)))?;
        if context.payload().configured.set(charged).is_err() { return Err(Error::Burned); }
        // Derived plans retain provenance but NEVER inherit request custody.
        let result = Self { inner: context, request: None };
        drop(attempt.commit()?);
        Ok(result)
    }
}

fn add(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}

macro_rules! define_seed_arc_floor {
    ($emit:ident($($out:tt)*), [$($visibility:tt)*], $name:ident,
        $type:ident, $layout:ident, $offset:ident, $mapper:expr) => {
        $emit! { ($($out)*) ;
$($visibility)* fn $name<$type>() -> Result<usize, Error> {
    // Same named Arc control/padding policy as OwnedBudget::resources. Not an
    // observation of allocator overhead or a compiled/native stack quotation.
    let ($layout, $offset) = Layout::new::<[AtomicUsize; 2]>()
        .extend(Layout::new::<$type>())
        .map_err($mapper)?;
    add(
        $offset,
        $layout
            .pad_to_align()
            .size()
            .checked_sub(add($offset, size_of::<$type>())?)
            .ok_or(Error::Overflow)?,
    )
}
        }
    };
}
define_seed_arc_floor!(seed_emit_item(), [pub(crate)], arc_header_bytes,
    T, layout, offset, |_| Error::Overflow);
define_seed_arc_floor!(seed_emit_item(), [], stage_t_seed_arc_header_bytes,
    T, layout, offset, stage_t_seed_layout_error);

// Dormant helper/ABI prerequisite only. No admission, consume, mint or fee API.
// Full-item consume emitter precedes its descendant invocation. Token hooks are
// lexical, not callbacks, mode arguments, or additional executable blocks.
macro_rules! define_stage_consume {
    ($name:ident, [$($mutable:tt)*],
     ($admission:ident,$prepared:ident,$working:ident,$limits:ident,$request:ident,$cover:ident,
      $destination:ident,$bootstrap:ident,$quote:ident,$resources:ident,$budget:ident,$used:ident,
      $replacement:ident,$without_bootstrap:ident,$phase:ident,$source:ident),
     [$($extra_params:tt)*], [$($guard:tt)*], [$($prefix:tt)*],
     [$($observe:tt)*], [$($peak:tt)*], [$($mint:tt)*]) => {
    pub(crate) fn $name<const PROGRAM_CAP: usize>(
        $admission: &SourceAdmission,
        $prepared: PrivatePreparedConfiguration,
        $($mutable)* $working: OwnedExternalCharge,
        $limits: Limits,
        $request: source_work::RequestSourceLimits,
        $cover: &mut EarlyRequestCover,
        $destination: &mut Option<FundedRequestSource>,
        $($extra_params)*
    ) -> Result<(), Error> {
        if $destination.is_some() $($guard)* { return Err(Error::Counter); }
        $($prefix)*
        let $bootstrap = $working.charged_bytes();
        let mut $quote = $admission.quote_prepared_request_bounded($prepared, $working, $limits, $request, $cover)?;
        let $resources = $quote.resources_bounded()?;
        let $budget = $admission.root.budget();
        let $used = $budget.used_bytes();
        let $replacement = $resources.source.working_charge_bytes;
        $($observe)*
        let $without_bootstrap = $used.checked_sub($bootstrap).ok_or(Error::Overflow)?;
        let $phase = $without_bootstrap.checked_add($replacement).ok_or(Error::Overflow)?;
        $($peak)*
        if $phase > PROGRAM_CAP { return Err(Error::Capacity); }
        $budget.admit_peak($phase).map_err(Error::Native)?;
        let $source = $quote.construct_bounded()?;
        *$destination = Some($source);
        $($mint)*
        Ok(())
    }
    };
}
#[path = "original_source/stage_t_issuer.rs"]
mod stage_t_issuer;
pub(crate) use stage_t_issuer::{consume_stage_t, STAGE_T_ISSUER_SOURCE, StageTSourceSite};
#[cfg(test)]
pub(crate) use stage_t_issuer::issuer_oracle_rows;

/// Must be present on the genuine same-counter working guard BEFORE quotation.
/// Named logical controls only; dependency/native frames and RSS remain unknown.
fn control_bytes() -> Result<usize, Error> {
    let slots = [
        size_of::<Limits>(),
        size_of::<Resources>(),
        size_of::<Context>(),
        4 * size_of::<Configured>(),
        4 * size_of::<OwnedCharged<Configured>>(),
        4 * size_of::<Result<Configured, Error>>(),
        4 * size_of::<Result<OwnedCharged<Configured>, NativeError>>(),
        4 * size_of::<OnceLock<OwnedCharged<Configured>>>(),
        context_control_bytes()?,
        OriginalSourcePlan::primitive_attempt_control_bytes()?,
        size_of::<OwnedExternalCharge>(),
        size_of::<OriginalSourcePlan>(),
        size_of::<ConfigLowererQuote<'_>>(),
        // build_plan's plan binding/published tuple operand and root/derived
        // Context field operands. Complete containing types, not a naked Header
        // increment to an old plan quote.
        4 * size_of::<DecoderPlan>(),
        size_of::<(DecoderPlan, census::Header)>(),
        // Producer/return plus root and derived call/propagation pairs.
        6 * size_of::<Result<(DecoderPlan, census::Header), Error>>(),
        2 * size_of::<Result<DecoderPlan, pllm_models::ModelError>>(),
        // build_plan's extracted header, tuple field operand, root/derived
        // destructuring bindings and their Context initializer field operands.
        6 * size_of::<census::Header>(),
        // Root/derived tuple-destructure producer slots and DecoderPlan bindings.
        2 * size_of::<(DecoderPlan, census::Header)>(),
        2 * size_of::<DecoderPlan>(),
        size_of::<OwnedExternalCharge>(),
        size_of::<OwnedCharged<ImportedValue>>(),
        size_of::<Result<ConfigLowererQuote<'_>, pllm_models::ModelError>>(),
        size_of::<Result<OriginalSourcePlan, Error>>(),
        size_of::<Ledger>(),
        size_of::<Option<Error>>(),
        size_of::<Prepared>(),
        size_of::<SourceQuote>(),
        3 * size_of::<Quoting>(),
        3 * size_of::<PrimitiveAttempt>(),
        3 * size_of::<Result<SourceQuote, Error>>(),
        3 * size_of::<AttemptDebit>(),
        size_of::<Result<Prepared, Error>>(),
        size_of::<Result<Context, Error>>(),
        size_of::<Result<OwnedCharged<Context>, NativeError>>(),
        size_of::<Arc<OwnedCharged<Context>>>(),
        size_of::<DecoderWorkload>(),
        size_of::<SourceInputLimits>(),
        size_of::<source_work::SourceWorkBootstrap>(),
        size_of::<Result<source_work::SourceWorkBootstrap, source_work::SourceWorkError>>(),
        size_of::<MutexGuard<'_, Ledger>>(),
        size_of::<LockResult<MutexGuard<'_, Ledger>>>(),
        size_of::<Option<&Mutex<Ledger>>>(),
        // Fixed preflight diagnostic text; errors are erased under this charge.
        256,
    ];
    // The expanded literal and its owning IntoIter are known simultaneous
    // quotation slots too; do not hide them behind the typed owner increment.
    let mut iter = slots.into_iter();
    let bytes = add(std::mem::size_of_val(&slots), std::mem::size_of_val(&iter))?;
    iter.try_fold(add(bytes, size_of::<Option<usize>>())?, add)
}

fn working_payload(prepared: Prepared) -> Result<usize, Error> {
    // Query and construction/census scopes are disjoint. During post-census the
    // actual generated plan remains, not the constructor's retired temporaries.
    let phase = prepared.model_factory_bytes.max(add(
        prepared.model_retained_bytes,
        prepared.work.resources().bootstrap_bytes,
    )?);
    add(
        add(control_bytes()?, phase)?,
        arc_header_bytes::<OwnedCharged<Context>>()?,
    )
}

fn working_charge_bytes(payload: usize) -> Result<usize, Error> {
    add(payload, size_of::<OwnedCharged<Configured>>())
}

fn input_limits(
    source: &OwnedCharged<ImportedValue>,
    limits: Limits,
    remaining: u64,
) -> Result<SourceInputLimits, Error> {
    let value = source.payload();
    let counts = value.counts();
    // B's original cursor-work and payload-byte caps have DIFFERENT units. Long
    // string payloads do not imply equally many traversal events. Reuse the
    // original owner's payload formula, never its work count or lexical length.
    // These are CEILINGS; native traversal independently refuses false caps.
    let traversal = usize::try_from(value.resources().work.census).map_err(|_| Error::Overflow)?;
    Ok(SourceInputLimits {
        max_nodes: counts.spans,
        max_payload_bytes: value
            .traversal_payload_bound()
            .map_err(|_| Error::Overflow)?,
        max_string_bytes: counts.largest_string,
        max_key_bytes: counts.largest_string,
        max_depth: add(counts.depth, 1)?,
        max_traversal_work: traversal,
        max_total_work: remaining,
        max_workspace_bytes: limits.max_working_payload,
    })
}

fn check_counter(
    source: &OwnedCharged<ImportedValue>,
    working: &OwnedExternalCharge,
) -> Result<(), Error> {
    if !working.is_for(source.budget()) || !std::ptr::eq(source.budget(), source.payload().budget())
    {
        return Err(Error::Counter);
    }
    Ok(())
}

fn check_bootstrap(working: &OwnedExternalCharge, model_bootstrap: usize) -> Result<(), Error> {
    if working.payload_bytes() < add(control_bytes()?, model_bootstrap)? {
        return Err(Error::Capacity);
    }
    Ok(())
}

/// Pure layout computation before caller reserves bootstrap or creates frames.
pub fn bootstrap_bytes(
    source: &OwnedCharged<ImportedValue>,
    limits: Limits,
) -> Result<usize, Error> {
    let prior = u64::try_from(source.payload().resources().work.total).map_err(|_| Error::Work)?;
    let input = input_limits(
        source,
        limits,
        limits.max_work.checked_sub(prior).ok_or(Error::Work)?,
    )?;
    let model = source_work::bootstrap(input, limits.factory).map_err(|_| Error::Quote)?;
    legacy_bootstrap_bytes(model.bootstrap_bytes)
}

fn legacy_bootstrap_bytes(model: usize) -> Result<usize, Error> {
    let root = add(context_control_bytes()?, size_of::<OwnedExternalCharge>())?;
    let attempt = add(OriginalSourcePlan::primitive_attempt_control_bytes()?, size_of::<OwnedExternalCharge>())?;
    add(add(add(control_bytes()?, model)?, root)?, attempt)
}

fn prepare(
    source: &ImportedValue,
    workload: DecoderWorkload,
    limits: Limits,
    input: SourceInputLimits,
) -> Result<Prepared, Error> {
    prepare_mode(source, workload, limits, input, None)
}

macro_rules! define_prepare_mode {
    ($name:ident, $bootstrap:ident, $quote_request:ident, $quote:ident, $error:ident) => {
fn $name(
    source: &ImportedValue, workload: DecoderWorkload, limits: Limits,
    input: SourceInputLimits, request: Option<source_work::RequestSourceLimits>,
) -> Result<Prepared, Error> {
    let bootstrap = source_work::$bootstrap(input, limits.factory).map_err(|_| Error::Quote)?;
    if bootstrap.frame_slots != 17 {
        return Err(Error::Capacity);
    }
    // Bootstrap and global first-pass fee were checked before this actual pool.
    let mut frames = [const { NativeFrame::empty() }; 17];
    let (model, work, request) = if let Some(request) = request {
        let (model, work, summary) = source_work::$quote_request(
            source.value(), workload, limits.expansion, limits.factory, input, &mut frames, request,
        ).map_err(|error| {
            #[cfg(test)]
            authenticated_entry_witness::request_quote_refused(match &error {
                source_work::$error::WorkLimit => authenticated_entry_witness::RequestQuoteFailure::WorkLimit,
                source_work::$error::Overflow => authenticated_entry_witness::RequestQuoteFailure::Overflow,
                _ => authenticated_entry_witness::RequestQuoteFailure::Other,
            });
            let _ = error;
            Error::Quote
        })?;
        (model, work, Some(RequestPreparation { limits: request, work: summary }))
    } else {
        let (model, work) = source_work::$quote(
            source.value(), workload, limits.expansion, limits.factory, input, &mut frames,
        ).map_err(|_| Error::Quote)?;
        (model, work, None)
    };
    Ok(Prepared {
        input,
        work,
        model_factory_bytes: model.factory_bytes(),
        model_retained_bytes: model.metadata().retained_metadata_bytes,
        request,
    })
    // Both captured model and complete frame pool drop before source can move.
}
    };
}
define_prepare_mode!(prepare_mode, bootstrap, quote_request, quote, SourceWorkError);
define_prepare_mode!(prepare_mode_bounded, bootstrap_bounded, quote_request_bounded, quote_bounded, BoundedSourceWorkError);

fn resources(
    incoming: usize,
    working: &OwnedExternalCharge,
    prepared: Prepared,
    total: u64,
    limits: Limits,
) -> Result<Resources, Error> {
    let required = working_payload(prepared)?;
    let actual_payload = required.max(working.payload_bytes());
    if actual_payload > limits.max_working_payload {
        return Err(Error::Capacity);
    }
    let charge = working_charge_bytes(actual_payload)?;
    Ok(Resources {
        original_owner_bytes: incoming,
        required_working_payload: required,
        working_charge_bytes: charge,
        original_owners_peak_bytes: add(incoming, charge)?,
        model_factory_bytes: prepared.model_factory_bytes,
        model_retained_bytes: prepared.model_retained_bytes,
        prepaid_work: total,
    })
}

/// Consumes genuine original input owners. No unpriced lowerer, parsed-plan
/// conversion, caller capacity baseline or subsequent "approval" callback.
pub fn quote(
    source: OwnedCharged<ImportedValue>,
    mut working: OwnedExternalCharge,
    workload: DecoderWorkload,
    limits: Limits,
) -> Result<SourceQuote, Error> {
    check_counter(&source, &working)?;
    // Legacy already-imported input remains supported, but it uses this SAME
    // root/cell/attempt machinery; no second ledger is created at construct.
    let bootstrap = bootstrap_bytes(&source, limits)?;
    if working.payload_bytes() < bootstrap { return Err(Error::Capacity); }
    let root = new_context(
        working.split_owned(context_control_bytes()?).map_err(Error::Native)?,
        Some(Ledger { used: 0, limit: limits.max_work, burned: false }),
    )?;
    let attempt = enter_attempt(&root,
        working.split_owned(OriginalSourcePlan::primitive_attempt_control_bytes()?).map_err(Error::Native)?, AttemptDebit::ExistingSource)?;
    quote_on_root(source, working, workload, limits, attempt, JsonPayment::LegacyReported)
}

/// Opt-in Legacy COMPACT sponsor only. The existing pure Legacy admission
/// envelope is augmented by typed scalars, never configure_bootstrap/C9 custody.
pub(crate) fn request_bootstrap_bytes(
    source: &OwnedCharged<ImportedValue>, limits: Limits, request: source_work::RequestSourceLimits,
) -> Result<usize, Error> {
    add(bootstrap_bytes(source, limits)?, request.control_bytes)
}

// A source emitter, not another runtime endpoint: preserve the legacy locals,
// evaluation order, checked operations, residuals and cleanup scopes exactly.
// A future early-root caller must independently prepay its own entry and this
// expansion; sharing syntax neither lends the legacy fee nor funds that caller.
macro_rules! request_source_quote_from_source_quote {
    ($quote:ident) => {{
        // Report the complete request working reservation, including its already
        // split persistent floor. No stale bootstrap subtraction may release it.
        let grant = $quote.request.as_ref().ok_or(Error::Quote)?;
        let mut resources = $quote.resources();
        resources.required_working_payload = add(resources.required_working_payload, grant.charge.payload_bytes())?;
        resources.working_charge_bytes = add(resources.working_charge_bytes, grant.charge.charged_bytes())?;
        resources.original_owner_bytes = resources.original_owner_bytes
            .checked_sub(grant.charge.charged_bytes()).ok_or(Error::Overflow)?;
        Ok(RequestSourceQuote { quote: $quote, resources })
    }};
}

// Finite exposed logical control profile, NOT CPU/stack/RSS or capacity. See
// target/plans/puma-active-request-bootstrap.md, finite query + repair H. Only
// compile-time evaluation calls these helpers. W = K + V + P; S is traffic's
// distinct nominal-cell sum, never simultaneous storage or allocation credit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FixedControl { k: u64, v: u64, p: u64, s: usize }

pub(crate) const fn fixed_add(a: usize, b: usize) -> usize {
    match a.checked_add(b) { Some(n) => n, None => panic!("fixed control addition overflow") }
}
pub(crate) const fn fixed_mul(a: usize, b: usize) -> usize {
    match a.checked_mul(b) { Some(n) => n, None => panic!("fixed control multiplication overflow") }
}
pub(crate) const fn fixed_sum(terms: &[usize]) -> usize {
    let mut sum = 0;
    let mut i = 0;
    while i < terms.len() { sum = fixed_add(sum, terms[i]); i = fixed_add(i, 1); }
    sum
}
pub(crate) const fn fixed_max(terms: &[usize]) -> usize {
    let mut maximum = 0;
    let mut i = 0;
    while i < terms.len() {
        if terms[i] > maximum { maximum = terms[i]; }
        i = fixed_add(i, 1);
    }
    maximum
}
pub(crate) const fn fixed_u64(n: usize) -> u64 {
    assert!(n as u128 <= u64::MAX as u128);
    n as u64
}
const fn fixed_cover(lines: usize, nominal: usize) -> FixedControl {
    let lanes = fixed_mul(272, lines);
    FixedControl {
        k: fixed_u64(fixed_mul(16, lanes)),
        v: fixed_u64(fixed_mul(384, lanes)),
        p: fixed_u64(fixed_mul(fixed_mul(192, lanes), nominal)),
        s: fixed_mul(fixed_mul(64, lanes), nominal),
    }
}
impl FixedControl {
    const fn total_work(self) -> u64 {
        let kv = match self.k.checked_add(self.v) {
            Some(n) => n, None => panic!("fixed control K+V overflow"),
        };
        match kv.checked_add(self.p) {
            Some(n) => n, None => panic!("fixed control work overflow"),
        }
    }
}

// Cross-product includes actual enum padding and Try/FromResidual forms. No
// surrogate error, union value, runtime layout scan or authority is introduced.
macro_rules! fixed_error_nominal {
    ($t:ty, $e:ty) => {
        fixed_max(&[
            size_of::<Result<$t, $e>>(),
            size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, $e>, $t>>(),
            size_of::<Result<std::convert::Infallible, $e>>(), size_of::<Option<$e>>(),
        ])
    };
}
macro_rules! fixed_nominal {
    ($t:ty) => {
        fixed_max(&[
            size_of::<$t>(), size_of::<Option<$t>>(), size_of::<&$t>(), size_of::<&mut $t>(),
            fixed_error_nominal!($t, Error),
            fixed_error_nominal!($t, source_work::SourceWorkError),
            fixed_error_nominal!($t, pllm_types::bounded_canonical::borrowed::Error),
            fixed_error_nominal!($t, census::Error), fixed_error_nominal!($t, json::Error),
            fixed_error_nominal!($t, NativeError),
            fixed_error_nominal!($t, std::num::TryFromIntError),
            fixed_error_nominal!($t, std::alloc::LayoutError),
        ])
    };
}
type EarlyQueryArguments = (
    &'static SourceAdmission, &'static PrivatePreparedConfiguration, Limits,
    source_work::RequestSourceLimits,
);
type EarlyBorrowedArguments = (
    &'static SourceAdmission, PrivatePreparedConfiguration, OwnedExternalCharge, Limits,
    source_work::RequestSourceLimits, &'static mut EarlyRequestCover,
);
type EarlyConfigureArguments = (
    SourceAdmission, PrivatePreparedConfiguration, OwnedExternalCharge, Limits,
    source_work::RequestSourceLimits, &'static mut EarlyRequestCover,
);
type EarlyReserveArguments = (
    &'static SourceAdmission, &'static PrivatePreparedConfiguration, &'static mut OwnedExternalCharge,
);
type EarlyConstructorCapture = (
    OwnedCharged<ImportedValue>, DecoderWorkload, Limits, Prepared, Resources,
    &'static PrimitiveAttempt, &'static mut Option<Error>,
);
type RootModeArguments = (
    OwnedCharged<ImportedValue>, OwnedExternalCharge, DecoderWorkload, Limits,
    PrimitiveAttempt, JsonPayment, Option<source_work::RequestSourceLimits>,
);

const QUERY_NOMINAL: usize = fixed_max(&[
    fixed_nominal!(()), fixed_nominal!(bool), fixed_nominal!(usize), fixed_nominal!(u64),
    fixed_nominal!(u128), fixed_nominal!([usize; 44]),
    fixed_nominal!(std::array::IntoIter<usize, 44>), fixed_nominal!([usize; 27]),
    fixed_nominal!(std::array::IntoIter<usize, 27>), fixed_nominal!([usize; 22]),
    fixed_nominal!(std::array::IntoIter<usize, 22>), fixed_nominal!([usize; 2]),
    fixed_nominal!([u64; 7]), fixed_nominal!([u64; 6]),
    fixed_nominal!(&'static [usize]), fixed_nominal!(&'static [u64]),
    fixed_nominal!(std::slice::Iter<'static, usize>), fixed_nominal!(std::slice::Iter<'static, u64>),
    fixed_nominal!((usize, usize)), fixed_nominal!(Layout), fixed_nominal!((Layout, usize)),
    fixed_nominal!(Limits), fixed_nominal!(Resources), fixed_nominal!(PrivatePreparedConfiguration),
    fixed_nominal!(SourceAdmission), fixed_nominal!(PrimitiveAttempt), fixed_nominal!(SourceInputLimits),
    fixed_nominal!(ConfigLowererLimits), fixed_nominal!(source_work::SourceWorkBootstrap),
    fixed_nominal!(ImportedValue), fixed_nominal!(json::Resources), fixed_nominal!(json::SourceCounts),
    fixed_nominal!(Arc<OwnedCharged<Context>>), fixed_nominal!(OwnedCharged<ImportedValue>),
    fixed_nominal!(OwnedExternalCharge), fixed_nominal!(Ledger),
    fixed_nominal!(MutexGuard<'static, Ledger>),
    fixed_nominal!(std::sync::PoisonError<MutexGuard<'static, Ledger>>),
    fixed_nominal!(pllm_types::bounded_canonical::borrowed::Resources),
    fixed_nominal!(pllm_types::bounded_canonical::borrowed::Phases),
    fixed_nominal!(pllm_types::bounded_canonical::borrowed::Order), fixed_nominal!(census::Resources),
    // The actual new wrapper's argument/field cells also participate in M.
    fixed_nominal!(EarlyQueryArguments), fixed_nominal!(source_work::RequestSourceLimits),
]);
const BODY_NOMINAL: usize = fixed_max(&[
    QUERY_NOMINAL, fixed_nominal!(SourceQuote), fixed_nominal!(Quoting), fixed_nominal!(Prepared),
    fixed_nominal!(RequestSourceQuote), fixed_nominal!(FundedRequestSource),
    fixed_nominal!(OriginalSourcePlan), fixed_nominal!(RequestContinuationGrant),
    fixed_nominal!(RequestPreparation), fixed_nominal!(source_work::RequestSourceLimits),
    fixed_nominal!(source_work::RequestSourceWork), fixed_nominal!(JsonPayment),
    fixed_nominal!(DecoderWorkload), fixed_nominal!(Configured), fixed_nominal!(OwnedCharged<Configured>),
    fixed_nominal!((DecoderPlan, census::Header)), fixed_nominal!([u64; 32]),
    fixed_nominal!([usize; 32]), fixed_nominal!(EarlyBorrowedArguments),
    fixed_nominal!(EarlyConfigureArguments), fixed_nominal!(RootModeArguments),
    // Actual request-control array has 26 terms; retain the prescribed 27+2
    // work-fold ceiling (one conservative extra unit), but name real cells.
    fixed_nominal!([usize; 26]), fixed_nominal!(std::array::IntoIter<usize, 26>),
    fixed_nominal!(EarlyRequestCover), fixed_nominal!(EarlyRequestQuote<'static>),
    fixed_nominal!(EarlyRequestResources), fixed_nominal!(Option<Error>), fixed_nominal!(NativeError),
    fixed_nominal!((SourceQuote, &'static mut EarlyRequestCover)),
    fixed_nominal!((RequestSourceQuote, &'static mut EarlyRequestCover)),
    fixed_nominal!((Resources, usize, usize)),
    fixed_nominal!((&'static mut Option<Error>, NativeError)),
    fixed_nominal!((&'static mut Option<Error>, Error)), fixed_nominal!(EarlyConstructorCapture),
    fixed_nominal!(Result<OwnedCharged<Configured>, OwnedCharged<Configured>>),
]);
const RESERVE_NOMINAL: usize = fixed_max(&[
    QUERY_NOMINAL, fixed_nominal!(EarlyRequestCover), fixed_nominal!(OwnedExternalCharge),
    fixed_nominal!(EarlyReserveArguments),
]);
// Fixed Models native/census layouts now materialize whole const Results: one
// replacement row each. Remove only their 607 internal runtime-layout rows;
// retain the full 89 outer adapter rows and all compiler helpers/wrappers.
// Both body queries remain separately paid below, with no runtime getter,
// credit or reuse of a prior query. Dynamic Models quotation stays unchanged.
const QUERY_LINES: usize = fixed_sum(&[
    10, 25, 19, 89, 58, 61, 46, 29, 24, 4, 30, 8,
    1, 1,
]);
const RESERVE_LINES: usize = fixed_sum(&[9, 4, 3, 11, 12, 4, 4, 5, 5]);
const EARLY_QUERY_LINES: usize = fixed_sum(&[QUERY_LINES, 10, 4, 3, 11, 4]);
const EARLY_BODY_LINES: usize = fixed_sum(&[
    fixed_mul(2, QUERY_LINES), 21, 5, 5, 4, 4, 4, 4, 3, 11,
    10, 8, 6, 65, 23, 12, 61, 46, 29, 24, 4, 30,
    30, 29, 12, 5, 52, 17, 16, 13, 4,
]);
const EXPOSE_LINES: usize = fixed_sum(&[9, 11, 4]);
const QUERY_CONTROL: FixedControl = fixed_cover(EARLY_QUERY_LINES, QUERY_NOMINAL);
const BODY_CONTROL: FixedControl = fixed_cover(EARLY_BODY_LINES, BODY_NOMINAL);
const RESERVE_CONTROL: FixedControl = fixed_cover(RESERVE_LINES, RESERVE_NOMINAL);
const EXPOSE_CONTROL: FixedControl = fixed_cover(EXPOSE_LINES, BODY_NOMINAL);
const QUERY_WORK: u64 = QUERY_CONTROL.total_work();
const BODY_WORK: u64 = BODY_CONTROL.total_work();
const COVER_RESERVE_WORK: u64 = RESERVE_CONTROL.total_work();
const EARLY_EXPOSE_WORK: u64 = EXPOSE_CONTROL.total_work();
const _: () = {
    assert!(COVER_RESERVE_WORK > 0 && COVER_RESERVE_WORK < BOOTSTRAP_SOURCE_WORK);
    assert!(QUERY_WORK > 0 && QUERY_WORK < BOOTSTRAP_SOURCE_WORK);
    assert!(BODY_WORK > 0 && BODY_WORK < BOOTSTRAP_SOURCE_WORK);
    assert!(EARLY_EXPOSE_WORK > 0 && EARLY_EXPOSE_WORK < BOOTSTRAP_SOURCE_WORK);
};

// Independent capacity inventory for NEW simultaneous endpoint forms, not S.
// Query: caller/formal pairs; four producer/TX/RX/return and residual forms;
// addition operand/result and reference-reborrow cells. Existing bootstrap's
// concrete inventories are unchanged. This supplement is held on early root.
const EARLY_QUERY_PEAK_BYTES: usize = fixed_sum(&[
    fixed_mul(2, size_of::<EarlyQueryArguments>()),
    fixed_mul(4, size_of::<Result<usize, Error>>()),
    fixed_mul(4, size_of::<Result<(), Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, usize>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, ()>>()),
    fixed_mul(4, size_of::<Result<std::convert::Infallible, Error>>()),
    fixed_mul(4, size_of::<Option<usize>>()), fixed_mul(4, size_of::<usize>()),
    fixed_mul(4, size_of::<Error>()), fixed_mul(4, size_of::<bool>()),
    size_of::<&SourceAdmission>(), size_of::<&PrivatePreparedConfiguration>(),
]);
// Body: two simultaneously nested wrappers' actual/formal pairs, root-mode
// caller boundary, owned destructure/source quote, conversions and result/error
// endpoints. Query locals are covered by the separate retained root supplement;
// existing request/control floors still cover their original grant/model work.
// H5 frozen body inventory. It is reserved OUTSIDE consuming storage. The
// appended H5 terminal forms below survive storage failure and outer forwarding.
const EARLY_COVER_BYTES: usize = fixed_sum(&[
    fixed_mul(2, size_of::<EarlyBorrowedArguments>()),
    fixed_mul(2, size_of::<EarlyConfigureArguments>()),
    fixed_mul(2, size_of::<RootModeArguments>()),
    size_of::<OwnedCharged<ImportedValue>>(), size_of::<PrimitiveAttempt>(), size_of::<SourceQuote>(),
    fixed_mul(4, size_of::<Result<SourceQuote, Error>>()),
    fixed_mul(4, size_of::<Result<RequestSourceQuote, Error>>()),
    fixed_mul(4, size_of::<Result<FundedRequestSource, Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, SourceQuote>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, RequestSourceQuote>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, FundedRequestSource>>()),
    fixed_mul(8, size_of::<Result<usize, Error>>()), fixed_mul(8, size_of::<Option<usize>>()),
    fixed_mul(8, size_of::<usize>()), fixed_mul(4, size_of::<Result<(), Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, usize>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, ()>>()),
    fixed_mul(8, size_of::<Result<std::convert::Infallible, Error>>()),
    fixed_mul(8, size_of::<Error>()), fixed_mul(8, size_of::<bool>()), fixed_mul(4, size_of::<u64>()),
    size_of::<Resources>(), size_of::<Option<&RequestContinuationGrant>>(),
    size_of::<&RequestContinuationGrant>(), size_of::<Option<source_work::RequestSourceLimits>>(),
    size_of::<JsonPayment>(), size_of::<&SourceAdmission>(), size_of::<&PrivatePreparedConfiguration>(),
    // Its floor has not yet been validated when the request-control query runs.
    // Explicitly cover that fixed array/fold, not imagined unused grant space.
    size_of::<[usize; 26]>(), size_of::<std::array::IntoIter<usize, 26>>(),
    size_of::<Option<usize>>(), size_of::<Result<usize, Error>>(),
    fixed_mul(4, size_of::<&OwnedExternalCharge>()),
    fixed_mul(4, size_of::<EarlyRequestQuote<'static>>()),
    fixed_mul(4, size_of::<EarlyRequestResources>()),
    fixed_mul(4, size_of::<Result<EarlyRequestQuote<'static>, Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, EarlyRequestQuote<'static>>>()),
    fixed_mul(4, size_of::<Result<EarlyRequestResources, Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, EarlyRequestResources>>()),
    fixed_mul(4, size_of::<Result<OriginalSourcePlan, Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, OriginalSourcePlan>>()),
    fixed_mul(4, size_of::<Result<OwnedCharged<Configured>, NativeError>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, NativeError>, OwnedCharged<Configured>>>()),
    fixed_mul(4, size_of::<Result<Configured, Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, Configured>>()),
    fixed_mul(2, size_of::<Result<OwnedCharged<Configured>, OwnedCharged<Configured>>>()),
    fixed_mul(4, size_of::<Option<Error>>()), fixed_mul(4, size_of::<Error>()),
    fixed_mul(4, size_of::<NativeError>()),
    fixed_mul(4, size_of::<Result<std::convert::Infallible, Error>>()),
    fixed_mul(4, size_of::<Result<std::convert::Infallible, NativeError>>()),
    fixed_mul(4, size_of::<Result<u64, Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, u64>>()),
    fixed_mul(4, size_of::<u64>()), fixed_mul(2, size_of::<EarlyConstructorCapture>()),
    fixed_mul(2, size_of::<(&mut Option<Error>, NativeError)>()),
    fixed_mul(2, size_of::<(&mut Option<Error>, Error)>()),
    fixed_mul(2, size_of::<(RequestSourceQuote, &mut EarlyRequestCover)>()),
    fixed_mul(2, size_of::<(SourceQuote, &mut EarlyRequestCover)>()),
    fixed_mul(4, size_of::<&mut EarlyRequestCover>()),
    fixed_mul(4, size_of::<&mut EarlyRequestQuote<'static>>()), fixed_mul(2, size_of::<&Budget>()),
]);
const EARLY_COVER_CHARGED_BYTES: usize = fixed_add(EARLY_COVER_BYTES, size_of::<OwnedExternalCharge>());

// Prospective-child endpoints must exist BEFORE a split can succeed. Keep all
// four corrected H5 forms here, not on the child or in logical traffic S.
const ENTRY_SPLIT_ENDPOINT_BYTES: usize = fixed_sum(&[
    fixed_mul(4, size_of::<Result<usize, NativeError>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, NativeError>, usize>>()),
    fixed_mul(4, size_of::<Result<OwnedExternalCharge, Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, OwnedExternalCharge>>()),
]);
const ENTRY_OTHER_BYTES: usize = fixed_sum(&[
    fixed_mul(2, size_of::<EarlyReserveArguments>()),
    fixed_mul(4, size_of::<EarlyRequestCover>()), fixed_mul(4, size_of::<OwnedExternalCharge>()),
    fixed_mul(4, size_of::<Result<EarlyRequestCover, Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, EarlyRequestCover>>()),
    fixed_mul(4, size_of::<Result<OwnedExternalCharge, NativeError>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, NativeError>, OwnedExternalCharge>>()),
    fixed_mul(4, size_of::<Result<(), Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, ()>>()),
    fixed_mul(4, size_of::<Result<u64, Error>>()),
    fixed_mul(4, size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, Error>, u64>>()),
    fixed_mul(4, size_of::<Result<std::convert::Infallible, Error>>()),
    fixed_mul(4, size_of::<Result<std::convert::Infallible, NativeError>>()),
    fixed_mul(4, size_of::<Error>()), fixed_mul(4, size_of::<NativeError>()),
    fixed_mul(4, size_of::<Option<usize>>()), fixed_mul(4, size_of::<usize>()),
    fixed_mul(4, size_of::<bool>()), fixed_mul(4, size_of::<u64>()),
    fixed_mul(2, size_of::<&SourceAdmission>()), fixed_mul(2, size_of::<&PrivatePreparedConfiguration>()),
    fixed_mul(2, size_of::<&mut OwnedExternalCharge>()),
]);
const EARLY_RESERVE_ENTRY_BYTES: usize = fixed_add(ENTRY_OTHER_BYTES, ENTRY_SPLIT_ENDPOINT_BYTES);

/// Capacity only, not source identity, payment authority or a new attempt.
/// PRIVATE CALLER OBLIGATION: own this outside the operation/catch_unwind and
/// retain it until all returned Result/residual/forwarding controls retire.
/// A plain returned Result does NOT enforce this lexical obligation after return.
/// Same-Budget sequential reuse is allowed; every operation pays its own root.
pub(crate) struct EarlyRequestCover { charge: OwnedExternalCharge }
pub(crate) struct EarlyRequestQuote<'c> {
    quote: RequestSourceQuote,
    cover: &'c mut EarlyRequestCover,
}
#[derive(Clone, Copy)]
pub(crate) struct EarlyRequestResources {
    source: Resources,
    retained_control_bytes: usize,
    original_owners_peak_bytes: usize,
}

macro_rules! define_early_request_construct {
    ($name:ident, $construct:ident) => {
impl EarlyRequestQuote<'_> {
    pub(crate) fn $name(self) -> Result<FundedRequestSource, Error> {
        let Self { quote, cover: _cover } = self;
        let result = quote.$construct();
        result
    }
}
    };
}
define_early_request_construct!(construct, construct);
define_early_request_construct!(construct_bounded, construct_bounded);

macro_rules! define_early_request_resources {
    ($name:ident, $work:ident) => {
impl EarlyRequestQuote<'_> {
    pub(crate) fn $name(&mut self) -> Result<EarlyRequestResources, Error> {
        let total = self.quote.quote.attempt.debit($work)?;
        self.quote.quote.resources.prepaid_work = total;
        self.quote.resources.prepaid_work = total;
        let source = self.quote.resources();
        let retained_control_bytes = self.cover.charge.charged_bytes();
        let original_owners_peak_bytes = add(source.original_owners_peak_bytes, retained_control_bytes)?;
        Ok(EarlyRequestResources { source, retained_control_bytes, original_owners_peak_bytes })
    }
}
    };
}
define_early_request_resources!(resources, EARLY_EXPOSE_WORK);
define_early_request_resources!(resources_bounded, BOUNDED_EXPOSE_WORK);

macro_rules! define_request_cover {
    ($name:ident, $work:ident) => {
impl SourceAdmission {
    pub(crate) fn $name(
        &self, prepared: &PrivatePreparedConfiguration, working: &mut OwnedExternalCharge,
    ) -> Result<EarlyRequestCover, Error> {
        self.check_prepared(prepared)?;
        prepared.prepay_policy($work)?;
        #[cfg(test)]
        EARLY_REQUEST_RESERVE_ENTRIES.with(|n| n.set(n.get() + 1));
        let same = working.is_for(prepared.configuration().budget());
        if !same { return Err(Error::Counter); }
        let charge = working.split_owned(EARLY_COVER_BYTES).map_err(Error::Native)?;
        let cover = EarlyRequestCover { charge };
        Ok(cover)
    }
}
    };
}
define_request_cover!(reserve_request_cover, COVER_RESERVE_WORK);
define_request_cover!(reserve_request_cover_bounded, BOUNDED_RESERVE_WORK);

macro_rules! define_request_bootstrap {
    ($name:ident, $bootstrap:ident, $work:ident) => {
impl SourceAdmission {
    pub(crate) fn $name(
        &self, prepared: &PrivatePreparedConfiguration,
        limits: Limits, request: source_work::RequestSourceLimits,
    ) -> Result<usize, Error> {
        self.check_prepared(prepared)?;
        prepared.prepay_policy($work)?;
        #[cfg(test)]
        EARLY_REQUEST_QUERY_ENTRIES.with(|n| n.set(n.get() + 1));
        // split_owned consumes its child's metadata as well as request payload.
        let request_bytes = add(request.control_bytes, size_of::<OwnedExternalCharge>())?;
        let bootstrap = prepared.$bootstrap(limits)?;
        let bytes = add(bootstrap, request_bytes)?;
        let bytes = add(bytes, EARLY_COVER_CHARGED_BYTES)?;
        Ok(bytes)
    }
}
    };
}
define_request_bootstrap!(request_bootstrap_bytes, bootstrap_bytes, QUERY_WORK);
define_request_bootstrap!(request_bootstrap_bytes_bounded, bootstrap_bytes_bounded, BOUNDED_QUERY_WORK);

macro_rules! define_quote_prepared_request {
    ($name:ident, $bootstrap:ident, $quote:ident, $work:ident) => {
impl SourceAdmission {
    pub(crate) fn $name<'c>(
        &self, prepared: PrivatePreparedConfiguration, working: OwnedExternalCharge,
        limits: Limits, request: source_work::RequestSourceLimits, cover: &'c mut EarlyRequestCover,
    ) -> Result<EarlyRequestQuote<'c>, Error> {
        self.check_prepared(&prepared)?;
        prepared.prepay_policy($work)?;
        #[cfg(test)]
        EARLY_REQUEST_BODY_ENTRIES.with(|n| n.set(n.get() + 1));
        if limits.max_work > BOOTSTRAP_SOURCE_WORK { return Err(Error::Capacity); }
        if limits.max_working_payload > MAX_ALLOCATION_BYTES { return Err(Error::Capacity); }
        if request.epochs != self.workload.max_new_tokens { return Err(Error::Capacity); }
        if !(1..=8).contains(&request.epochs) { return Err(Error::Capacity); }
        if !working.is_for(prepared.source.budget()) { return Err(Error::Counter); }
        if !cover.charge.is_for(prepared.source.budget()) { return Err(Error::Counter); }
        if cover.charge.payload_bytes() < EARLY_COVER_BYTES { return Err(Error::Capacity); }
        if request.control_bytes < request_source_control_bytes()? { return Err(Error::Capacity); }
        let request_bytes = add(request.control_bytes, size_of::<OwnedExternalCharge>())?;
        let bootstrap = prepared.$bootstrap(limits)?;
        let needed = add(bootstrap, request_bytes)?;
        if working.payload_bytes() < needed { return Err(Error::Capacity); }
        let PrivatePreparedConfiguration { source, attempt, .. } = prepared;
        let quote = $quote(source, working, self.workload, limits, attempt,
            JsonPayment::Prepaid, Some(request))?;
        let converted: Result<RequestSourceQuote, Error> = request_source_quote_from_source_quote!(quote);
        let quote = converted?;
        Ok(EarlyRequestQuote { quote, cover })
    }
}
    };
}
define_quote_prepared_request!(quote_prepared_request, bootstrap_bytes, quote_on_root_mode, BODY_WORK);
define_quote_prepared_request!(quote_prepared_request_bounded, bootstrap_bytes_bounded, quote_on_root_mode_bounded, BOUNDED_BODY_WORK);

impl SourceAdmission {
    pub(crate) fn configure_request<'c>(
        self, prepared: PrivatePreparedConfiguration, working: OwnedExternalCharge,
        limits: Limits, request: source_work::RequestSourceLimits, cover: &'c mut EarlyRequestCover,
    ) -> Result<FundedRequestSource, Error> {
        let quote = self.quote_prepared_request(prepared, working, limits, request, cover)?;
        let result = quote.construct();
        #[cfg(test)]
        if result.is_err() { early_request_observe(3, self.root.budget()); }
        result
    }
}

/// Closed Stage-S destination: only the caller-resident Geometry owner supplies
/// this slot. No admission, cover or terminal is returned in the unit Result.
define_stage_consume!(consume_stage_s, [],
    (admission,prepared,working,limits,request,cover,destination,bootstrap,quote,resources,budget,
     used,replacement,without_bootstrap,phase,source), [], [], [], [
    #[cfg(test)]
    STAGE_S_AGGREGATE_ACTUAL.with(|slot| slot.set(Some((used, bootstrap, replacement))));
    #[cfg(test)]
    let (used, bootstrap, replacement) = STAGE_S_AGGREGATE_FAULT.with(|slot| slot.take())
        .unwrap_or((used, bootstrap, replacement));
    ], [], []);

#[cfg(test)]
thread_local! {
    static EARLY_REQUEST_QUERY_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static EARLY_REQUEST_BODY_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static EARLY_REQUEST_RESERVE_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static EARLY_REQUEST_OBSERVATIONS: std::cell::RefCell<Vec<(u8, usize, usize, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
    static EARLY_REQUEST_COVER_LIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// Test observation borrows the real Budget at the live error boundary. It does
// not clone a Budget, hold source authority, or alter production control work.
#[cfg(test)]
fn early_request_observe(stage: u8, budget: &Budget) {
    let live = EARLY_REQUEST_COVER_LIVE.with(|flag| flag.get());
    if live {
        EARLY_REQUEST_OBSERVATIONS.with(|out| out.borrow_mut().push((
            stage, std::ptr::from_ref(budget) as usize, budget.used_bytes(), live,
        )));
    }
}

pub(crate) fn quote_request(
    source: OwnedCharged<ImportedValue>, mut working: OwnedExternalCharge,
    workload: DecoderWorkload, limits: Limits, request: source_work::RequestSourceLimits,
) -> Result<RequestSourceQuote, Error> {
    check_counter(&source, &working)?;
    if request.epochs != workload.max_new_tokens || !(1..=8).contains(&request.epochs) {
        return Err(Error::Capacity);
    }
    if request.control_bytes < request_source_control_bytes()?
        || working.payload_bytes() < request_bootstrap_bytes(&source, limits, request)? {
        return Err(Error::Capacity);
    }
    let root = new_context(
        working.split_owned(context_control_bytes()?).map_err(Error::Native)?,
        Some(Ledger { used: 0, limit: limits.max_work, burned: false }),
    )?;
    let attempt = enter_attempt(&root,
        working.split_owned(OriginalSourcePlan::primitive_attempt_control_bytes()?).map_err(Error::Native)?,
        AttemptDebit::ExistingSource)?;
    let quote = quote_on_root_mode(source, working, workload, limits, attempt,
        JsonPayment::LegacyReported, Some(request))?;
    request_source_quote_from_source_quote!(quote)
}

fn quote_on_root(
    source: OwnedCharged<ImportedValue>, working: OwnedExternalCharge,
    workload: DecoderWorkload, limits: Limits, attempt: PrimitiveAttempt, payment: JsonPayment,
) -> Result<SourceQuote, Error> {
    quote_on_root_mode(source, working, workload, limits, attempt, payment, None)
}

macro_rules! define_quote_on_root_mode {
    ($name:ident, $bootstrap:ident, $prepare:ident) => {
fn $name(
    source: OwnedCharged<ImportedValue>, working: OwnedExternalCharge,
    workload: DecoderWorkload, limits: Limits, attempt: PrimitiveAttempt, payment: JsonPayment,
    request: Option<source_work::RequestSourceLimits>,
) -> Result<SourceQuote, Error> {
    let mut pending = Quoting { source, working, attempt };
    check_counter(&pending.source, &pending.working)?;
    if !std::ptr::eq(pending.source.budget(), pending.attempt.root.budget()) { return Err(Error::Counter); }
    pending.attempt.restrict_limit(limits.max_work)?;
    if let JsonPayment::LegacyReported = payment {
        pending.attempt.debit(u64::try_from(pending.source.payload().resources().work.total).map_err(|_| Error::Work)?)?;
    }
    let ledger = pending.attempt.root.payload().ledger.as_ref().ok_or(Error::Burned)?
        .lock().map_err(|_| Error::Burned)?;
    if ledger.burned { return Err(Error::Burned); }
    let remaining = ledger.limit.min(limits.max_work).checked_sub(ledger.used).ok_or(Error::Work)?;
    drop(ledger);
    let input = input_limits(&pending.source, limits, remaining)?;
    let bootstrap = source_work::$bootstrap(input, limits.factory).map_err(|_| Error::Quote)?;
    check_bootstrap(&pending.working, bootstrap.bootstrap_bytes)?;
    // The new scalar preparation is prepaid BEFORE the actual factory quote.
    // Existing config/string visitors remain under the original bootstrap fee.
    let first = bootstrap.quote_work.checked_add(if request.is_some() {
        source_work::REQUEST_PREP_WORK
    } else { 0 }).ok_or(Error::Work)?;
    #[cfg(test)]
    let witness_before_first = authenticated_entry_witness::before_debit(&pending.attempt.root);
    pending.attempt.debit(first)?;
    let prepared = {
        #[cfg(test)]
        let _preparing = authenticated_entry_witness::preparing(
            &pending.attempt.root, witness_before_first, first, input.max_total_work,
        );
        $prepare(pending.source.payload(), workload, limits, input, request)?
    };
    let complete = prepared.work.total_work().checked_add(
        prepared.request.map_or(0, |q| q.work.additional_work),
    );
    #[cfg(test)]
    if complete.is_none() {
        authenticated_entry_witness::final_quote_refused(
            &pending.attempt.root, first, prepared.work.total_work(),
            prepared.request.map_or(0, |q| q.work.additional_work),
            authenticated_entry_witness::FinalQuoteFailure::Addition,
        );
    }
    let complete = complete.ok_or(Error::Work)?;
    #[cfg(test)]
    let witness_before_final = authenticated_entry_witness::before_debit(&pending.attempt.root);
    let amount = complete.checked_sub(first);
    #[cfg(test)]
    if amount.is_none() {
        authenticated_entry_witness::final_quote_refused(
            &pending.attempt.root, first, prepared.work.total_work(),
            prepared.request.map_or(0, |q| q.work.additional_work),
            authenticated_entry_witness::FinalQuoteFailure::Subtraction,
        );
    }
    let amount = amount.ok_or(Error::Work)?;
    let total = pending.attempt.debit(amount);
    #[cfg(test)]
    if let Err(error) = total {
        authenticated_entry_witness::final_debit_refused(
            &pending.attempt.root, witness_before_final, amount, error,
            first, prepared.work.total_work(), prepared.request.map_or(0, |q| q.work.additional_work),
        );
    }
    let total = total?;
    #[cfg(test)]
    authenticated_entry_witness::final_debit(
        &pending.attempt.root, witness_before_first, witness_before_final,
        first, prepared.work.total_work(), prepared.request.map_or(0, |q| q.work.additional_work),
        complete.checked_sub(first).expect("successful final debit amount"), total,
    );
    if total > limits.max_work { return Err(Error::Work); }
    // Full quoted work BEFORE grant construction. Every fallible split/layout/
    // resource check still has the uncommitted genuine PrimitiveAttempt alive.
    let request = if let Some(request) = prepared.request {
        let work = request.work;
        let entry_work = work.operations.checked_mul(work.entry_work_per_operation).ok_or(Error::Work)?;
        let constructor_work = work.epochs.checked_mul(work.constructor_work).ok_or(Error::Work)?;
        #[cfg(test)]
        let witness_payload_before = pending.working.payload_bytes();
        let charge = pending.working.split_owned(work.control_bytes);
        #[cfg(test)]
        if let Err(error) = &charge {
            authenticated_entry_witness::charge_split_refused(
                &pending.attempt.root, witness_payload_before, work.control_bytes, *error,
            );
        }
        let charge = charge.map_err(Error::Native)?;
        Some(RequestContinuationGrant {
            #[cfg(test)]
            retirement_probe: StageSDropProbe,
            root: Arc::clone(&pending.attempt.root), epochs: work.epochs, next_epoch: 0,
            operations_per_epoch: work.operations_per_epoch, entry_work,
            entry_per_operation: work.entry_work_per_operation,
            constructor_per_epoch: work.constructor_work,
            dispatch_work: work.dispatch_work, census_work: work.census_work,
            constructor_work,
            cursor_zero_work: std::sync::atomic::AtomicU64::new(source_work::REQUEST_CURSOR_ZERO_DISPATCH_WORK),
            control_bytes: work.control_bytes,
            charge,
        })
    } else { None };
    #[cfg(test)]
    if let Some(grant) = &request { authenticated_entry_witness::grant(grant); }
    let incoming = add(
        add(add(pending.source.charged_bytes(), pending.attempt.root.charged_bytes())?, pending.attempt.controller.as_ref().ok_or(Error::Burned)?.charged_bytes())?,
        pending.source.payload().raw_owner().charged_bytes(),
    )?;
    let incoming = add(incoming, request.as_ref().map_or(0, |q| q.charge.charged_bytes()))?;
    let resources = resources(incoming, &pending.working, prepared, total, limits)?;
    let Quoting { source, working, attempt } = pending;
    Ok(SourceQuote {
        source,
        working,
        limits,
        workload,
        prepared,
        resources,
        attempt,
        request,
    })
}
    };
}
define_quote_on_root_mode!(quote_on_root_mode, bootstrap, prepare_mode);
define_quote_on_root_mode!(quote_on_root_mode_bounded, bootstrap_bounded, prepare_mode_bounded);

macro_rules! define_build_plan {
    ($name:ident, $bootstrap:ident, $quote_request:ident, $quote:ident $(, $grant:ident)?) => {
fn $name(
    source: &ImportedValue,
    workload: DecoderWorkload,
    limits: Limits,
    prepared: Prepared,
    attempt: &PrimitiveAttempt,
    $($grant: &RequestContinuationGrant,)?
) -> Result<(DecoderPlan, census::Header), Error> {
    let (model, work) = {
        // Fresh, disjoint second pass; its WHOLE allowance was already prepaid.
        let bootstrap =
            source_work::$bootstrap(prepared.input, limits.factory).map_err(|_| Error::Quote)?;
        if bootstrap.frame_slots != 17 {
            return Err(Error::Capacity);
        }
        let mut frames = [const { NativeFrame::empty() }; 17];
        if let Some(request) = prepared.request {
            let (model, work, summary) = source_work::$quote_request(
                source.value(), workload, limits.expansion, limits.factory,
                prepared.input, &mut frames, request.limits,
            ).map_err(|_| Error::Quote)?;
            if summary != request.work { return Err(Error::Quote); }
            (model, work)
        } else {
            source_work::$quote(source.value(), workload, limits.expansion, limits.factory,
                prepared.input, &mut frames).map_err(|_| Error::Quote)?
        }
    }; // Query frames actually retire before the original factory begins.
    if work.total_work() != prepared.work.total_work()
        || model.factory_bytes() != prepared.model_factory_bytes
        || model.metadata().retained_metadata_bytes != prepared.model_retained_bytes
    {
        return Err(Error::Quote);
    }
    attempt.check_usable()?;
    observe_factory();
    let plan = model.construct().map_err(|_| Error::Factory)?;
    let header = {
        let work = prepared.work;
        let resources = work.post_census_resources();
        let limits = work.post_census_limits();
        resources.check(limits).map_err(|_| Error::Census)?;
        let mut frames = [const { NativeFrame::empty() }; 17];
        let mut cursor = census::Census::new(&mut frames, limits).map_err(|_| Error::Census)?;
        let measured = cursor.plan(&plan).map_err(|_| Error::Census)?;
        if measured.backing_bytes() > prepared.model_retained_bytes {
            return Err(Error::Capacity);
        }
        $(
            // Append experiment only: bind the still-owned request grant to
            // the factory output that just passed census and backing checks.
            let actual = u64::try_from(plan.prefill.operations.len()).map_err(|_| Error::Overflow)?;
            if $grant.operations_per_epoch != actual {
                return Err(Error::Quote);
            }
        )?
        measured.into_header()
    }; // Report, Census and native frame borrows end before tuple publication.
    Ok((plan, header))
}
    };
}
define_build_plan!(build_plan, bootstrap, quote_request, quote);
define_build_plan!(build_plan_bounded, bootstrap_bounded, quote_request_bounded, quote_bounded);
#[cfg(test)]
define_build_plan!(build_plan_append_prefill, bootstrap_bounded, quote_request_bounded, quote_bounded, append_grant);

#[cfg(not(test))]
fn observe_factory() {}

#[cfg(test)]
thread_local! { static FACTORIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

#[cfg(test)]
thread_local! { static PANIC_FACTORY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

#[cfg(test)]
thread_local! {
    static PREINSTALL_SIBLING_BURN: std::cell::RefCell<Option<PrimitiveAttempt>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    static RETIREMENT_BUDGET: std::cell::RefCell<Option<pllm_garble::shared_allocation::OwnedBudget>> = const { std::cell::RefCell::new(None) };
    static RETIRED_BYTES: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn observe_context_retirement() {
    stage_s_record(0);
    RETIREMENT_BUDGET.with(|slot| {
        if let Ok(slot) = slot.try_borrow() {
            if let Some(budget) = slot.as_ref() {
                RETIRED_BYTES.with(|value| value.set(Some(budget.budget().used_bytes())));
            }
        }
    });
}

#[cfg(test)]
struct StageSDropProbe<const POINT: u8>;
#[cfg(test)]
impl<const POINT: u8> Drop for StageSDropProbe<POINT> {
    fn drop(&mut self) { stage_s_record(POINT); }
}
#[cfg(test)]
thread_local! {
    static STAGE_S_EVENTS: std::cell::RefCell<Vec<(u8, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    static STAGE_S_WATCH: std::cell::RefCell<Option<pllm_garble::shared_allocation::OwnedBudget>> = const { std::cell::RefCell::new(None) };
    static STAGE_S_INSTALL_FAULT: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    static STAGE_S_SET_COMPETITOR: std::cell::RefCell<Option<OwnedCharged<Configured>>> = const { std::cell::RefCell::new(None) };
    static STAGE_S_INSTALL_EMISSIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static STAGE_S_AGGREGATE_ACTUAL: std::cell::Cell<Option<(usize, usize, usize)>> = const { std::cell::Cell::new(None) };
    static STAGE_S_AGGREGATE_FAULT: std::cell::Cell<Option<(usize, usize, usize)>> = const { std::cell::Cell::new(None) };
    static STAGE_S_LATEST_DEBIT: std::cell::Cell<(bool, Option<u64>)> = const { std::cell::Cell::new((false, None)) };
}
#[cfg(test)]
fn stage_s_record(point: u8) {
    STAGE_S_WATCH.with(|slot| {
        if let Some(budget) = slot.borrow().as_ref() {
            STAGE_S_EVENTS.with(|events| events.borrow_mut().push((point, budget.budget().used_bytes())));
        }
    });
}
#[cfg(test)]
fn stage_s_install_checkpoint(point: u8, root: &Arc<OwnedCharged<Context>>) {
    STAGE_S_INSTALL_FAULT.with(|fault| {
        if fault.get() == Some(point) { fault.set(None); panic!("Stage S bounded install checkpoint {point}"); }
    });
    if point == 2 {
        STAGE_S_SET_COMPETITOR.with(|slot| {
            if let Some(configured) = slot.borrow_mut().take() {
                assert!(root.payload().configured.set(configured).is_ok());
            }
        });
    }
}
#[cfg(test)]
pub(crate) fn stage_s_test_watch(budget: &pllm_garble::shared_allocation::OwnedBudget) {
    // Native Budget handle ONLY; no additional owning Arc to the original Context.
    STAGE_S_WATCH.with(|slot| *slot.borrow_mut() = Some(budget.try_clone().unwrap()));
    STAGE_S_EVENTS.with(|events| events.borrow_mut().clear());
}
// Unpriced test observations only: no root/owner clone or production API.
#[cfg(test)]
pub(crate) fn stage_s_test_ledger(admission: &SourceAdmission) -> (usize, u64, u64, bool) {
    let ledger = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap();
    (Arc::as_ptr(&admission.root) as usize, ledger.used, ledger.limit, ledger.burned)
}
#[cfg(test)]
pub(crate) fn stage_s_test_observe_debits(enabled: bool) {
    STAGE_S_LATEST_DEBIT.with(|slot| slot.set((enabled, None)));
}
#[cfg(test)]
pub(crate) fn stage_s_test_take_latest_debit() -> Option<u64> {
    STAGE_S_LATEST_DEBIT.with(|slot| {
        let (enabled, amount) = slot.get();
        slot.set((enabled, None));
        amount
    })
}
#[cfg(test)]
pub(crate) fn stage_s_test_events() -> Vec<(u8, usize)> {
    STAGE_S_EVENTS.with(|events| events.borrow().clone())
}
#[cfg(test)]
pub(crate) fn stage_s_test_stop_watch() {
    STAGE_S_WATCH.with(|slot| drop(slot.borrow_mut().take()));
}
#[cfg(test)]
pub(crate) fn stage_s_test_same_root(admission: &SourceAdmission, source: &FundedRequestSource) -> bool {
    Arc::ptr_eq(&admission.root, &source.original.inner)
        && source.original.request.as_ref().is_some_and(|grant| Arc::ptr_eq(&admission.root, &grant.root))
}
#[cfg(test)]
pub(crate) fn stage_s_test_arm_factory_unwind() { PANIC_FACTORY.with(|flag| flag.set(true)); }

#[cfg(test)]
fn observe_factory() {
    FACTORIES.with(|n| n.set(n.get() + 1));
    PANIC_FACTORY.with(|p| {
        if p.replace(false) {
            panic!("test original source factory unwind");
        }
    });
}

#[cfg(test)]
#[path = "original_source_tests.rs"]
mod tests;
#[cfg(test)]
pub(crate) use tests::stage_s_tests::{stage_s_fixture, stage_s_fixture_raw, stage_s_pre_cover_fixture};

#[cfg(test)]
#[path = "original_source/append_prefill_tests.rs"]
mod append_prefill_tests;

#[cfg(test)]
#[path = "original_source/pre_root_issuer_tests.rs"]
mod pre_root_issuer_tests;

#[path = "original_source/byte_ingress.rs"]
mod byte_ingress;
#[cfg(all(test, unix))]
#[path = "original_source/first_operation.rs"]
mod first_operation;
pub(crate) const BYTE_INGRESS_NOMINAL_MAX: usize = byte_ingress::NOMINAL;
pub(crate) use byte_ingress::{acquire_raw, ByteIngressPhase};
#[cfg(test)]
pub(crate) use byte_ingress::raw_copy_snapshot_for_test;
pub(crate) use byte_ingress::{ImportedExperimentObjectBound, IMPORTED_EXPERIMENT_OBJECT_BOUND};
pub(crate) use byte_ingress::json_limits as byte_ingress_json_limits;

#[path = "original_source/stage_t_spend.rs"]
mod stage_t_spend;

pub(crate) const STAGE_T_SPEND_DESCRIPTOR_ROWS: [(u64, u64, u64, usize); 12] =
    stage_t_spend::DESCRIPTOR_ROWS;

#[path = "original_source/bounded_model_capacity.rs"]
mod bounded_model_capacity;
pub(crate) use bounded_model_capacity::{
    STAGE_S_SOURCE_BYTES, STAGE_S_SOURCE_NOMINAL, STAGE_S_INITIAL_SEED,
    STAGE_S_FIRST_VISITS, STAGE_S_REPRICED_G, STAGE_S_ROOT_PAYLOAD, STAGE_S_ATTEMPT_PAYLOAD,
    BOUNDED_MODEL_INTERFACE_BYTES, BOUNDED_MODEL_INTERFACE_NOMINAL_MAX,
    BOUNDED_QUERY_NOMINAL, BOUNDED_BODY_NOMINAL, BOUNDED_RESERVE_NOMINAL,
    BOUNDED_EXPOSE_NOMINAL, BOUNDED_QUERY_WORK, BOUNDED_BODY_WORK,
    BOUNDED_RESERVE_WORK, BOUNDED_EXPOSE_WORK,
};
pub(crate) const APPEND_INITIAL_USED:u64 = {
    let seed=match STAGE_S_INITIAL_SEED.checked_add(crate::replicated_decoder::APPEND_SEED_DELTA) {
        Some(n)=>n,None=>panic!("append initial seed overflow"),
    };
    match seed.checked_add(crate::replicated_decoder::APPEND_ENTRY_WORK) {
        Some(n)=>n,None=>panic!("append first entry overflow"),
    }
};
/// Read-only test witness for the exact original ledger after consuming a plan.
/// The Arc retains the existing charge without reserving bytes; drop it before
/// checking full retirement of that charge.
#[cfg(test)]
pub(crate) struct AppendLedgerObserver(Arc<OwnedCharged<Context>>);

#[cfg(test)]
impl AppendLedgerObserver {
    pub(crate) fn snapshot(&self) -> Result<(u64, u64, bool), Error> {
        append_ledger_snapshot(self.0.payload())
    }
}

#[cfg(test)]
fn append_ledger_snapshot(root: &Context) -> Result<(u64, u64, bool), Error> {
    let ledger = root.ledger.as_ref().ok_or(Error::Burned)?
        .lock().map_err(|_| Error::Burned)?;
    Ok((ledger.used, ledger.limit, ledger.burned))
}

#[cfg(test)]
impl OriginalSourcePlan {
    pub(crate) fn append_ledger_for_test(&self) -> Result<(u64,u64,bool),Error> {
        append_ledger_snapshot(self.root().payload())
    }

    pub(crate) fn observe_append_ledger_for_test(&self) -> AppendLedgerObserver {
        AppendLedgerObserver(Arc::clone(self.root()))
    }
}
#[cfg(test)]
pub(crate) use bounded_model_capacity::{
    INHERITED_QUERY_NOMINAL_FOR_BOUNDED_TEST, INHERITED_BODY_NOMINAL_FOR_BOUNDED_TEST,
    INHERITED_RESERVE_NOMINAL_FOR_BOUNDED_TEST, LEGACY_QUERY_WORK_FOR_BOUNDED_TEST,
    LEGACY_BODY_WORK_FOR_BOUNDED_TEST, LEGACY_RESERVE_WORK_FOR_BOUNDED_TEST,
    LEGACY_EXPOSE_WORK_FOR_BOUNDED_TEST,
};
