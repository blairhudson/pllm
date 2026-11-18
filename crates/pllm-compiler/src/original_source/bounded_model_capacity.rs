//! Private bounded Models/Stage S candidate. Const evaluation only; no public
//! routing or dynamic price discovery.
use super::*;
use std::{convert::Infallible, ops::ControlFlow, sync::atomic::Ordering};

type J = &'static serde_json::Value;
type Frames = &'static mut [NativeFrame<'static>];
type Q = ConfigLowererQuote<'static>;
type W = SourceWorkQuote;
type BW = pllm_models::BoundedSourceWorkError;
type BR = pllm_models::SourceQuoteRefusal;
type Boot = source_work::SourceWorkBootstrap;
type Req = source_work::RequestSourceLimits;
type ReqWork = source_work::RequestSourceWork;
type BootArgs = (SourceInputLimits, ConfigLowererLimits);
type QuoteArgs = (J, DecoderWorkload, DecoderExpansionBudget, ConfigLowererLimits, SourceInputLimits, Frames);
type RequestArgs = (J, DecoderWorkload, DecoderExpansionBudget, ConfigLowererLimits, SourceInputLimits, Frames, Req);
type ConstructorArgs = (J, DecoderWorkload, DecoderExpansionBudget, ConfigLowererLimits);

const fn endpoint<T, X>() -> usize {
    fixed_mul(4, fixed_sum(&[
        size_of::<T>(), size_of::<Option<T>>(), size_of::<Result<T, X>>(),
        size_of::<ControlFlow<Result<Infallible, X>, T>>(), size_of::<Result<Infallible, X>>(),
    ]))
}
const fn endpoint_max<T, X>() -> usize {
    fixed_max(&[
        size_of::<T>(), size_of::<Option<T>>(), size_of::<Result<T, X>>(),
        size_of::<ControlFlow<Result<Infallible, X>, T>>(), size_of::<Result<Infallible, X>>(),
        size_of::<X>(),
    ])
}
const fn mapped<T>() -> usize {
    fixed_sum(&[fixed_mul(2, size_of::<(BW,)>()), endpoint::<T, Error>(),
        fixed_mul(2, size_of::<(Result<T, BW>, ())>())])
}

// Raw external ENTRY and constructor calls belong to Models. Only these eight
// mapped Compiler outputs and their fixed noncapturing Quote producers add bytes.
pub(crate) const BOUNDED_MODEL_INTERFACE_BYTES: usize = fixed_sum(&[
    fixed_mul(4, mapped::<Boot>()), fixed_mul(2, mapped::<(Q, W)>()),
    fixed_mul(2, mapped::<(Q, W, ReqWork)>()),
    fixed_mul(8, fixed_mul(4, size_of::<Error>())),
    fixed_mul(8, fixed_mul(4, size_of::<()>())),
]);
pub(crate) const BOUNDED_MODEL_INTERFACE_NOMINAL_MAX: usize = fixed_max(&[
    endpoint_max::<Boot, BW>(), endpoint_max::<Boot, Error>(),
    endpoint_max::<(Q, W), BW>(), endpoint_max::<(Q, W), Error>(),
    endpoint_max::<(Q, W, ReqWork), BW>(), endpoint_max::<(Q, W, ReqWork), Error>(),
    endpoint_max::<Q, BR>(), endpoint_max::<Q, BW>(),
    size_of::<BootArgs>(), size_of::<QuoteArgs>(), size_of::<RequestArgs>(),
    size_of::<ConstructorArgs>(), size_of::<(BW,)>(), size_of::<(BR,)>(),
    size_of::<()>(), size_of::<Error>(), size_of::<BW>(), size_of::<BR>(),
    size_of::<(Result<Boot, BW>, ())>(), size_of::<(Result<(Q, W), BW>, ())>(),
    size_of::<(Result<(Q, W, ReqWork), BW>, ())>(),
]);
pub(crate) const BOUNDED_QUERY_NOMINAL: usize = fixed_max(&[
    QUERY_NOMINAL, BOUNDED_MODEL_INTERFACE_NOMINAL_MAX, pllm_models::MODELS_QUOTE_LAYOUT_MAX,
]);
pub(crate) const BOUNDED_BODY_NOMINAL: usize = fixed_max(&[
    BODY_NOMINAL, BOUNDED_QUERY_NOMINAL, BOUNDED_MODEL_INTERFACE_NOMINAL_MAX,
    pllm_models::MODELS_QUOTE_LAYOUT_MAX,
]);
pub(crate) const BOUNDED_RESERVE_NOMINAL: usize = fixed_max(&[RESERVE_NOMINAL, BOUNDED_QUERY_NOMINAL]);
pub(crate) const BOUNDED_EXPOSE_NOMINAL: usize = fixed_max(&[
    BOUNDED_BODY_NOMINAL, endpoint_max::<EarlyRequestResources, Error>(),
]);
const BOUNDED_QUERY_CONTROL: FixedControl = fixed_cover(EARLY_QUERY_LINES, BOUNDED_QUERY_NOMINAL);
const BOUNDED_BODY_CONTROL: FixedControl = fixed_cover(EARLY_BODY_LINES, BOUNDED_BODY_NOMINAL);
pub(crate) const BOUNDED_QUERY_WORK: u64 = BOUNDED_QUERY_CONTROL.total_work();
pub(crate) const BOUNDED_BODY_WORK: u64 = BOUNDED_BODY_CONTROL.total_work();
pub(crate) const BOUNDED_RESERVE_WORK: u64 = fixed_cover(RESERVE_LINES, BOUNDED_RESERVE_NOMINAL).total_work();
pub(crate) const BOUNDED_EXPOSE_WORK: u64 = fixed_cover(EXPOSE_LINES, BOUNDED_EXPOSE_NOMINAL).total_work();

// Frozen inherited dependencies only, not a copied private-layout census. The
// sibling regression reconstructs the new seam and all work equations itself.
#[cfg(test)]
pub(crate) const INHERITED_QUERY_NOMINAL_FOR_BOUNDED_TEST: usize = QUERY_NOMINAL;
#[cfg(test)]
pub(crate) const INHERITED_BODY_NOMINAL_FOR_BOUNDED_TEST: usize = BODY_NOMINAL;
#[cfg(test)]
pub(crate) const INHERITED_RESERVE_NOMINAL_FOR_BOUNDED_TEST: usize = RESERVE_NOMINAL;
#[cfg(test)]
pub(crate) const LEGACY_QUERY_WORK_FOR_BOUNDED_TEST: u64 = QUERY_WORK;
#[cfg(test)]
pub(crate) const LEGACY_BODY_WORK_FOR_BOUNDED_TEST: u64 = BODY_WORK;
#[cfg(test)]
pub(crate) const LEGACY_RESERVE_WORK_FOR_BOUNDED_TEST: u64 = COVER_RESERVE_WORK;
#[cfg(test)]
pub(crate) const LEGACY_EXPOSE_WORK_FOR_BOUNDED_TEST: u64 = EARLY_EXPOSE_WORK;

// The new SOURCE frames coexist with, rather than replace, the inherited
// bounded Models union. Each A/V/E constituent participates in the max.
type Row = (usize, usize);
const fn a<T>(n: usize) -> Row { (fixed_mul(fixed_mul(2, n), size_of::<T>()), size_of::<T>()) }
const fn v<T>(n: usize) -> Row { (fixed_mul(fixed_mul(4, n), size_of::<T>()), size_of::<T>()) }
const fn e<T, X>(n: usize) -> Row { (fixed_mul(n, endpoint::<T, X>()), endpoint_max::<T, X>()) }
const fn rows(input: &[Row]) -> Row {
    let mut out = (0, 0);
    let mut i = 0;
    while i < input.len() {
        out.0 = fixed_add(out.0, input[i].0);
        out.1 = fixed_max(&[out.1, input[i].1]);
        i += 1;
    }
    out
}
type ConsumeArgs = (&'static SourceAdmission, PrivatePreparedConfiguration, OwnedExternalCharge,
    Limits, Req, &'static mut EarlyRequestCover, &'static mut Option<FundedRequestSource>);
type BuildArgs = (&'static ImportedValue, DecoderWorkload, Limits, Prepared, &'static PrimitiveAttempt);
type InstallArgs = (PrimitiveAttempt, Option<RequestContinuationGrant>, OwnedCharged<Configured>);
type Guard = MutexGuard<'static, Ledger>;
type Poison = std::sync::PoisonError<Guard>;
const SOURCE_FRAMES: Row = rows(&[
    a::<(OwnedExternalCharge, DecoderWorkload, u64)>(1), e::<SourceAdmission, Error>(1), v::<Ledger>(1),
    a::<(&'static mut SourceAdmission, OwnedExternalCharge, u64)>(1), e::<ReserveBootstrapPhase, Error>(1),
    a::<(&'static Arc<OwnedCharged<Context>>, OwnedExternalCharge, u64)>(1), e::<PrimitiveAttempt, Error>(1),
    a::<(&'static Arc<OwnedCharged<Context>>, OwnedExternalCharge, AttemptDebit)>(1),
    a::<(&'static mut SourceAdmission, OwnedExternalCharge, &'static OwnedExternalCharge)>(1),
    e::<ByteIngressPhase, Error>(1),
    a::<(&'static SourceAdmission, &'static OwnedExternalCharge)>(1), e::<(), Error>(1),
    v::<ReserveBootstrapPhase>(1), v::<ByteIngressPhase>(1),
    a::<EarlyQueryArguments>(1), e::<usize, Error>(1),
    a::<(&'static PrivatePreparedConfiguration, Limits)>(1), e::<usize, Error>(1),
    a::<EarlyReserveArguments>(1), e::<EarlyRequestCover, Error>(1),
    e::<OwnedExternalCharge, NativeError>(1), e::<OwnedExternalCharge, Error>(1),
    e::<usize, NativeError>(1), e::<usize, Error>(1),
    a::<ConsumeArgs>(1), e::<(), Error>(1),
    a::<RootModeArguments>(1), e::<SourceQuote, Error>(1),
    a::<(&'static ImportedValue, DecoderWorkload, Limits, SourceInputLimits, Option<Req>)>(1),
    e::<Prepared, Error>(1), a::<(SourceQuote,)>(1), e::<OriginalSourcePlan, Error>(1),
    a::<BuildArgs>(1), e::<(DecoderPlan, census::Header), Error>(1),
    a::<(RequestSourceQuote,)>(1), e::<FundedRequestSource, Error>(1),
    a::<(EarlyRequestQuote<'static>,)>(1), e::<FundedRequestSource, Error>(1),
    a::<(&'static mut EarlyRequestQuote<'static>,)>(1), e::<EarlyRequestResources, Error>(1),
    a::<EarlyBorrowedArguments>(1), e::<EarlyRequestQuote<'static>, Error>(1),
    v::<Option<FundedRequestSource>>(1), v::<(u64, u64, bool)>(1), v::<(bool, bool)>(1),
    a::<InstallArgs>(1), v::<PrimitiveAttempt>(1), v::<Option<RequestContinuationGrant>>(1),
    v::<OwnedCharged<Configured>>(1), v::<OriginalSourcePlan>(1),
    a::<(&'static OwnedCharged<Context>,)>(1), a::<(&'static Option<Mutex<Ledger>>,)>(1),
    v::<Option<&'static Mutex<Ledger>>>(1), a::<(Option<&'static Mutex<Ledger>>, Error)>(1),
    e::<&'static Mutex<Ledger>, Error>(1), a::<(&'static Mutex<Ledger>,)>(1),
    e::<Guard, Poison>(1), e::<Guard, Error>(1), a::<(Poison,)>(1),
    a::<(Result<Guard, Poison>, ())>(1), v::<()>(1), v::<Error>(1), v::<bool>(1),
    a::<(&'static OnceLock<OwnedCharged<Configured>>,)>(1),
    v::<Option<&'static OwnedCharged<Configured>>>(1),
    a::<(&'static Option<&'static OwnedCharged<Configured>>,)>(1),
    a::<(&'static OnceLock<OwnedCharged<Configured>>, OwnedCharged<Configured>)>(1),
    // set is a match, NOT a Try/residual family.
    v::<Result<(), OwnedCharged<Configured>>>(1), v::<OwnedCharged<Configured>>(1),
    a::<(Guard,)>(2), a::<(OwnedCharged<Configured>,)>(1), v::<()>(3),
    a::<(&'static Arc<OwnedCharged<Context>>,)>(1), v::<Arc<OwnedCharged<Context>>>(1),
    v::<[usize; 21]>(1), v::<std::array::IntoIter<usize, 21>>(1),
    v::<[usize; 22]>(1), v::<std::array::IntoIter<usize, 22>>(1),
    v::<[usize; 44]>(1), v::<std::array::IntoIter<usize, 44>>(1),
    v::<[usize; 26]>(1), v::<std::array::IntoIter<usize, 26>>(1),
]);
const AGGREGATE_FRAMES: Row = rows(&[
    a::<(&'static OwnedExternalCharge,)>(1), v::<usize>(1), v::<usize>(1),
    a::<(&'static Arc<OwnedCharged<Context>>,)>(1), v::<&'static OwnedCharged<Context>>(1),
    a::<(&'static OwnedCharged<Context>,)>(1), a::<(&'static OwnedExternalCharge,)>(1),
    a::<(&'static Arc<Budget>,)>(1), v::<&'static Budget>(3),
    a::<(&'static Budget,)>(1), v::<usize>(1), v::<&'static Budget>(1), v::<usize>(1),
    a::<(&'static AtomicUsize, Ordering)>(1), v::<Ordering>(1), v::<usize>(1),
    v::<usize>(1), a::<(usize, usize)>(2), v::<Option<usize>>(2),
    a::<(Option<usize>, Error)>(2), e::<usize, Error>(2), v::<Error>(2), v::<usize>(2),
    a::<(usize, usize)>(1), v::<bool>(1), v::<Error>(1), e::<(), Error>(1),
    a::<(&'static Budget, usize)>(1), e::<(), NativeError>(1), e::<(), Error>(1),
    a::<(&'static AtomicUsize, usize, Ordering)>(1), v::<usize>(1), v::<Ordering>(1),
    v::<bool>(1), v::<NativeError>(1),
    a::<(NativeError,)>(1), v::<Error>(1), a::<(Result<(), NativeError>, ())>(1), v::<()>(1),
]);
pub(crate) const STAGE_S_SOURCE_BYTES: usize = fixed_add(SOURCE_FRAMES.0, AGGREGATE_FRAMES.0);
pub(crate) const STAGE_S_SOURCE_NOMINAL: usize = fixed_max(&[
    SOURCE_FRAMES.1, AGGREGATE_FRAMES.1, BOUNDED_BODY_NOMINAL, BOUNDED_QUERY_NOMINAL,
    BOUNDED_RESERVE_NOMINAL, BOUNDED_EXPOSE_NOMINAL,
]);

// Only new aggregate work, never W74. Retain both arms, complete call boundary
// (lookup/invoke/actual/formal/four returns), producers, stores and Try tails.
// Accessor closure includes both Arc dereferences, OwnedCharged::budget and
// delegated OwnedExternalCharge::budget; atomic operations remain opaque.
pub(crate) const STAGE_S_AGGREGATE_UNITS: usize = fixed_sum(&[
    8, 1, 1, // charged_bytes call, field, retained snapshot
    8, 8, 8, 8, 1, 1, 1, 1, 1, 1, // four boundaries; three fields, two opaque derefs, store
    8, 10, 1, 1, 1, // used_bytes, two-argument opaque load, field/ordering/store
    2, 1, // resource projection/store
    fixed_mul(2, fixed_sum(&[10, 1, 1, 10, 1, 2, 4, 1])),
    // checked arithmetic, Option production, ok_or, Overflow, match/Try/store
    10, 1, 1, 1, 1, 4, // comparison, bool, branch, Capacity, Err, refusal returns
    10, 1, 1, 1, 1, 1, 4, 1, 12, 1, 1, 4,
    // admit_peak, limit/compare/branch, Resource/Err/refusal, field,
    // three-argument opaque fetch_max, ordering, Ok/success returns
    10, 8, 1, 1, 2, 4, // map receiver, Native constructor, mapped O/Err, arms, Try
]);
const U: usize = crate::replicated_decoder::STAGE_S_NOMINAL_MAX;
pub(crate) const STAGE_S_CREATION_UNITS: usize = 212;
pub(crate) const STAGE_S_POST_UNITS: usize = 62;
pub(crate) const STAGE_S_CREATION_WORK: u64 = fixed_cover(fixed_mul(5, STAGE_S_CREATION_UNITS), U).total_work();
pub(crate) const STAGE_S_POST_WORK: u64 = fixed_cover(fixed_mul(5, STAGE_S_POST_UNITS), U).total_work();
pub(crate) const STAGE_S_REPRICED_G: u64 = byte_ingress::sum_work(&[
    fixed_cover(3425, U).total_work(),
    fixed_cover(fixed_mul(5, STAGE_S_AGGREGATE_UNITS), U).total_work(), STAGE_S_POST_WORK,
]);
pub(crate) const STAGE_S_INITIAL_SEED: u64 = byte_ingress::sum_work(&[
    byte_ingress::stage_s_entry_work(U), fixed_cover(11, U).total_work(), STAGE_S_CREATION_WORK,
]);
pub(crate) const STAGE_S_FIRST_VISITS: u64 = byte_ingress::sum_work(&[
    STAGE_S_REPRICED_G, fixed_cover(74, U).total_work(),
]);

// Initial charge operands are compiled, not runtime queries discovering the
// fee for their own first query. The actual inherited 22-slot runtime fold and
// 21-slot const primitive fold are unchanged; independent tests compare them.
const fn arc_control<T>() -> usize {
    let (layout, _) = match Layout::new::<[AtomicUsize; 2]>().extend(Layout::new::<T>()) {
        Ok(pair) => pair, Err(_) => panic!("Stage S Arc layout overflow"),
    };
    match layout.pad_to_align().size().checked_sub(size_of::<T>()) {
        Some(n) => n, None => panic!("Stage S Arc control underflow"),
    }
}
pub(crate) const STAGE_S_ROOT_PAYLOAD: usize = fixed_sum(&[
    fixed_mul(3, fixed_sum(&[
        size_of::<Context>(), size_of::<OnceLock<OwnedCharged<Configured>>>(),
        size_of::<OwnedCharged<Context>>(), size_of::<Arc<OwnedCharged<Context>>>(),
        size_of::<SourceAdmission>(), size_of::<ReserveBootstrapPhase>(), size_of::<PrivatePreparedConfiguration>(),
        size_of::<Result<SourceAdmission, Error>>(), size_of::<Result<ReserveBootstrapPhase, Error>>(),
        size_of::<Result<PrivatePreparedConfiguration, Error>>(),
        size_of::<Result<OwnedCharged<Configured>, OwnedCharged<Configured>>>(),
        size_of::<json::Limits>(), size_of::<Result<json::ValueQuote, json::Error>>(), size_of::<json::ValueQuote>(),
        size_of::<Result<OwnedCharged<ImportedValue>, json::Error>>(), size_of::<OwnedCharged<Vec<u8>>>(),
        size_of::<Result<OwnedCharged<Context>, NativeError>>(), size_of::<Result<Arc<OwnedCharged<Context>>, Error>>(),
        size_of::<Option<Ledger>>(), size_of::<Mutex<Ledger>>(), size_of::<Result<u64, std::num::TryFromIntError>>(),
        size_of::<JsonPayment>(),
    ])), size_of::<[usize; 22]>(), size_of::<std::array::IntoIter<usize, 22>>(),
    arc_control::<OwnedCharged<Context>>(), EARLY_QUERY_PEAK_BYTES, EARLY_RESERVE_ENTRY_BYTES,
]);
pub(crate) const STAGE_S_ATTEMPT_PAYLOAD: usize = fixed_sum(&[
    4 * size_of::<PrimitiveAttempt>(), 3 * size_of::<Result<PrimitiveAttempt, Error>>(),
    4 * size_of::<OwnedExternalCharge>(), 2 * size_of::<Option<OwnedExternalCharge>>(),
    2 * size_of::<Result<OwnedExternalCharge, Error>>(), 3 * size_of::<Arc<OwnedCharged<Context>>>(),
    3 * size_of::<&Arc<OwnedCharged<Context>>>(), 2 * size_of::<&OriginalSourcePlan>(),
    2 * size_of::<&Mutex<Ledger>>(), size_of::<Option<&Mutex<Ledger>>>(), 2 * size_of::<Guard>(),
    size_of::<LockResult<Guard>>(), size_of::<Poison>(), size_of::<Result<(), Error>>(),
    3 * size_of::<Result<u64, Error>>(), 2 * size_of::<Option<u64>>(), 4 * size_of::<u64>(),
    4 * size_of::<usize>(), 2 * size_of::<Result<usize, Error>>(), 2 * size_of::<Option<usize>>(), 2 * size_of::<bool>(),
    size_of::<[usize; 21]>(), size_of::<std::array::IntoIter<usize, 21>>(), 3 * size_of::<AttemptDebit>(),
    arc_control::<OwnedCharged<Context>>(),
]);
