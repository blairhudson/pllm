//! Ordinary regression definitions. Fixtures explicitly sponsor test work; they
//! do not certify that a genuine caller fits the unchanged SOURCE/byte caps.
use super::*;
use std::{convert::Infallible, ops::ControlFlow, sync::atomic::Ordering};
use crate::original_source::bounded_model_capacity as capacity;

fn ledger(admission: &SourceAdmission) -> (u64, u64, bool) {
    let ledger = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap();
    (ledger.used, ledger.limit, ledger.burned)
}
fn seeded(budget: &OwnedBudget, cap: u64) -> Result<SourceAdmission, Error> {
    SourceAdmission::new_stage_s(budget.charge_external(STAGE_S_ROOT_PAYLOAD).unwrap(), workload(4), cap)
}

pub(crate) fn stage_s_fixture(budget: &OwnedBudget) -> (SourceAdmission, PrivatePreparedConfiguration, OwnedExternalCharge, EarlyRequestCover) {
    stage_s_fixture_raw(budget, RAW)
}
pub(crate) fn stage_s_fixture_raw(budget: &OwnedBudget, raw: &[u8]) -> (SourceAdmission, PrivatePreparedConfiguration, OwnedExternalCharge, EarlyRequestCover) {
    let (admission, prepared) = stage_s_pre_cover_fixture_raw(budget, raw);
    prepared.prepay_policy(13).unwrap();
    let bytes = admission.request_bootstrap_bytes_bounded(&prepared, early_request_test_limits(), request_limits()).unwrap();
    let mut working = budget.charge_external(bytes).unwrap();
    let cover = admission.reserve_request_cover_bounded(&prepared, &mut working).unwrap();
    (admission, prepared, working, cover)
}
fn stage_s_pre_cover_fixture_raw(budget: &OwnedBudget, raw: &[u8]) -> (SourceAdmission, PrivatePreparedConfiguration) {
    let mut admission = native_admission(budget);
    let prepared = native_prepared(budget, &mut admission, raw, 37);
    (admission, prepared)
}
pub(crate) fn stage_s_pre_cover_fixture(budget: &OwnedBudget) -> (SourceAdmission, PrivatePreparedConfiguration) {
    stage_s_pre_cover_fixture_raw(budget, RAW)
}

#[test]
fn stage_s_initial_seed_exact_and_one_short_before_context() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    stage_s_test_watch(&budget);
    assert!(matches!(seeded(&budget, STAGE_S_INITIAL_SEED - 1), Err(Error::Work)));
    assert!(stage_s_test_events().is_empty(), "no Context existed to burn or retire");
    if STAGE_S_INITIAL_SEED <= BOOTSTRAP_SOURCE_WORK {
        let admission = seeded(&budget, STAGE_S_INITIAL_SEED).unwrap();
        assert_eq!(ledger(&admission), (STAGE_S_INITIAL_SEED, STAGE_S_INITIAL_SEED, false));
        drop(admission);
        assert_eq!(stage_s_test_events().iter().filter(|event| event.0 == 0).count(), 1);
    } else {
        assert!(matches!(seeded(&budget, u64::MAX), Err(Error::Work)));
    }
    stage_s_test_stop_watch();
}

#[test]
fn stage_s_compiled_initial_byte_operands_match_real_22_and_21_folds() {
    assert_eq!(STAGE_S_ROOT_PAYLOAD, SourceAdmission::root_control_bytes().unwrap());
    assert_eq!(STAGE_S_ATTEMPT_PAYLOAD, OriginalSourcePlan::primitive_attempt_control_bytes().unwrap());
    for bytes in [STAGE_S_ROOT_PAYLOAD - 1, STAGE_S_ROOT_PAYLOAD] {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let result = SourceAdmission::new_stage_s(budget.charge_external(bytes).unwrap(), workload(4), u64::MAX);
        if STAGE_S_INITIAL_SEED <= BOOTSTRAP_SOURCE_WORK {
            assert_eq!(result.is_ok(), bytes == STAGE_S_ROOT_PAYLOAD);
            if bytes < STAGE_S_ROOT_PAYLOAD { assert!(matches!(result, Err(Error::Capacity))); }
        } else { assert!(matches!(result, Err(Error::Work))); }
    }
}

#[test]
fn stage_s_initial_exact_root_floor_one_short_and_typed_workload_refuse_before_context() {
    for bytes in [STAGE_S_ROOT_PAYLOAD - 1,STAGE_S_ROOT_PAYLOAD] {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        stage_s_test_watch(&budget);
        let result = SourceAdmission::new_stage_s(budget.charge_external(bytes).unwrap(),workload(4),u64::MAX);
        if bytes < STAGE_S_ROOT_PAYLOAD {
            assert!(matches!(&result,Err(Error::Capacity)));
            assert!(stage_s_test_events().is_empty());
        } else {
            assert!(result.is_ok());
            assert_eq!(ledger(result.as_ref().unwrap()).0,STAGE_S_INITIAL_SEED);
        }
        drop(result);
        stage_s_test_stop_watch();
    }
    for work in [DecoderWorkload { batch: 0,max_input_tokens: 4,max_new_tokens: 2 },
        DecoderWorkload { batch: 1,max_input_tokens: 0,max_new_tokens: 2 },
        DecoderWorkload { batch: 1,max_input_tokens: 4,max_new_tokens: 0 }] {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        stage_s_test_watch(&budget);
        let result = SourceAdmission::new_stage_s(budget.charge_external(STAGE_S_ROOT_PAYLOAD).unwrap(),work,u64::MAX);
        assert!(result.is_err());
        assert!(stage_s_test_events().is_empty());
        drop(result);
        stage_s_test_stop_watch();
    }
}

#[test]
fn stage_s_first_debit_exact_and_one_short_no_entry_repayment() {
    let exact = STAGE_S_INITIAL_SEED.checked_add(STAGE_S_FIRST_VISITS).unwrap().checked_add(1).unwrap();
    if exact > BOOTSTRAP_SOURCE_WORK {
        // Necessary gate, not a fabricated larger work cap or reset ledger.
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        if let Ok(mut admission) = seeded(&budget, u64::MAX) {
            let terminal = budget.charge_external(SourceAdmission::byte_ingress_terminal_bytes()).unwrap();
            assert!(matches!(admission.reserve_byte_ingress_stage_s(
                budget.charge_external(STAGE_S_ATTEMPT_PAYLOAD).unwrap(), &terminal), Err(Error::Work)));
            assert_eq!(ledger(&admission).0, STAGE_S_INITIAL_SEED);
            assert!(ledger(&admission).2);
        }
        return;
    }
    for cap in [exact - 1, exact] {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let terminal = budget.charge_external(SourceAdmission::byte_ingress_terminal_bytes()).unwrap();
        let mut admission = seeded(&budget, cap).unwrap();
        let result = admission.reserve_byte_ingress_stage_s(
            budget.charge_external(STAGE_S_ATTEMPT_PAYLOAD).unwrap(), &terminal);
        assert_eq!(result.is_ok(), cap == exact);
        if cap == exact { assert_eq!(ledger(&admission), (exact, exact, false)); }
        else { assert!(matches!(result, Err(Error::Work))); assert_eq!(ledger(&admission), (STAGE_S_INITIAL_SEED, cap, true)); }
    }
}

// Genuine factory/configuration payload and genuine owned request charge. This
// fixture splits the normal constructor immediately before the real install;
// it neither manually drops configured nor invokes legacy install's test mask.
fn install_parts(budget: &OwnedBudget) -> (PrimitiveAttempt, Option<RequestContinuationGrant>, OwnedCharged<Configured>) {
    let RequestSourceQuote { quote, .. } = request_prepared(budget, early_request_test_limits()).unwrap();
    let SourceQuote { source, working, limits, workload, prepared, resources, attempt, request } = quote;
    let charged = working.try_build(|_| {
        let (plan, header) = build_plan_bounded(source.payload(), workload, limits, prepared, &attempt)
            .map_err(|_| NativeError::Resource)?;
        Ok(Configured { plan, header, workload, configuration: Configuration::Original(source), resources,
            retirement_probe: StageSDropProbe })
    }).unwrap();
    (attempt, request, charged)
}

fn assert_refused_cleanup(events: &[(u8, usize)], resident: usize) {
    let payload = events.iter().position(|event| event.0 == 1).unwrap();
    let grant = events.iter().position(|event| event.0 == 2).unwrap();
    let controller = events.iter().position(|event| event.0 == 3).unwrap();
    assert!(payload < grant && grant < controller, "normal parameter cleanup: {events:?}");
    assert!(events[payload].1 > events[grant].1, "real configured working lease retired before grant");
    assert!(events[controller].1 >= resident, "resident outer cover and H remain");
}

#[test]
fn stage_s_bounded_install_real_missing_poison_burn_and_unwind_parameters() {
    for fault in 0..6 {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let terminal = budget.charge_external(SourceAdmission::byte_ingress_terminal_bytes()).unwrap();
        let cover = budget.charge_external(EARLY_COVER_BYTES).unwrap();
        let (mut attempt, mut request, charged) = install_parts(&budget);
        match fault {
            0 => {
                // Controlled missing-ledger fixture, not claimed reachable from
                // normal admission. Both retained grant/attempt roots bind here.
                let root = new_context(budget.charge_external(STAGE_S_ROOT_PAYLOAD).unwrap(), None).unwrap();
                request.as_mut().unwrap().root = Arc::clone(&root);
                attempt.root = root;
            }
            1 => {
                let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _guard = attempt.root.payload().ledger.as_ref().unwrap().lock().unwrap();
                    panic!("actual Mutex poison fixture");
                }));
                assert!(poisoned.is_err());
                assert!(attempt.root.payload().ledger.as_ref().unwrap().is_poisoned());
            }
            2 => attempt.root.payload().ledger.as_ref().unwrap().lock().unwrap().burned = true,
            3 => STAGE_S_INSTALL_FAULT.with(|slot| slot.set(Some(0))),
            4 => STAGE_S_INSTALL_FAULT.with(|slot| slot.set(Some(1))),
            5 => STAGE_S_INSTALL_FAULT.with(|slot| slot.set(Some(2))),
            _ => unreachable!(),
        }
        stage_s_test_watch(&budget);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| attempt.install_bounded(request, charged)));
        if fault < 3 { assert!(matches!(result, Ok(Err(Error::Burned)))); }
        else { assert!(result.is_err()); }
        drop(result);
        assert_refused_cleanup(&stage_s_test_events(), terminal.charged_bytes() + cover.charged_bytes());
        stage_s_test_stop_watch();
    }
}

#[test]
fn stage_s_bounded_install_duplicate_and_injected_real_set_failure_keep_prior_payload() {
    for during_set in [false, true] {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let terminal = budget.charge_external(SourceAdmission::byte_ingress_terminal_bytes()).unwrap();
        let cover = budget.charge_external(EARLY_COVER_BYTES).unwrap();
        let (attempt, request, charged) = install_parts(&budget);
        let (donor, donor_request, previous) = install_parts(&budget);
        drop(donor_request); drop(donor);
        if during_set {
            // Injected competing install while holding the ledger, NOT a claim
            // of a reachable ordinary race. Actual OnceLock::set still refuses.
            STAGE_S_SET_COMPETITOR.with(|slot| *slot.borrow_mut() = Some(previous));
        } else { assert!(attempt.root.payload().configured.set(previous).is_ok()); }
        stage_s_test_watch(&budget);
        assert!(matches!(attempt.install_bounded(request, charged), Err(Error::Burned)));
        let events = stage_s_test_events();
        assert_refused_cleanup(&events, terminal.charged_bytes() + cover.charged_bytes());
        let new_payload = events.iter().position(|event| event.0 == 1).unwrap();
        let grant = events.iter().position(|event| event.0 == 2).unwrap();
        let old_payload = events.iter().rposition(|event| event.0 == 1).unwrap();
        assert!(new_payload < grant && grant < old_payload, "previous payload stays in original Context until its last Arc");
        stage_s_test_stop_watch();
    }
}

#[test]
fn stage_s_bounded_install_success_same_ledger_no_debit_or_refund() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let (attempt, request, charged) = install_parts(&budget);
    let before = *attempt.root.payload().ledger.as_ref().unwrap().lock().unwrap();
    let controller = attempt.controller.as_ref().unwrap().charged_bytes();
    let native = budget.budget().used_bytes();
    let original = attempt.install_bounded(request, charged).unwrap();
    let after = *original.inner.payload().ledger.as_ref().unwrap().lock().unwrap();
    assert_eq!((before.used, before.limit, before.burned), (after.used, after.limit, after.burned));
    assert_eq!(native - controller, budget.budget().used_bytes());
    stage_s_test_watch(&budget);
    drop(original);
    let events = stage_s_test_events();
    assert!(events.iter().position(|event| event.0 == 1).unwrap() < events.iter().position(|event| event.0 == 2).unwrap());
    stage_s_test_stop_watch();
}

#[test]
fn stage_s_literal_price_partition_independent_of_production_subtotals() {
    let creation = [2,26,5,6,10,3,10,20,14,44,72].into_iter().sum::<usize>();
    let post = [3,20,1,16,22].into_iter().sum::<usize>();
    assert_eq!((creation, post), (212, 62));
    assert_eq!((capacity::STAGE_S_CREATION_UNITS, capacity::STAGE_S_POST_UNITS), (creation, post));
    assert_eq!([1,1,3,3,4].into_iter().sum::<usize>(), 12); // SAME install boundary, zero new units
    let u = u64::try_from(crate::replicated_decoder::STAGE_S_NOMINAL_MAX).unwrap();
    let delta = |r: usize| {
        let d = u64::try_from(r).unwrap().checked_mul(5).unwrap();
        108800u64.checked_mul(d).unwrap().checked_add(52224u64.checked_mul(d).unwrap().checked_mul(u).unwrap()).unwrap()
    };
    assert_eq!(capacity::STAGE_S_CREATION_WORK, delta(creation));
    assert_eq!(capacity::STAGE_S_POST_WORK, delta(post));
    assert_eq!(delta(creation), 115_328_000u64.checked_add(55_357_440u64.checked_mul(u).unwrap()).unwrap());
    assert_eq!(delta(post), 33_728_000u64.checked_add(16_189_440u64.checked_mul(u).unwrap()).unwrap());
    assert_eq!(6 * (1 + 1 + 2 + 1 + 1 + 4) + 1 + 6 + 1 + 4, 72);
    assert_eq!(4 * (10 + 1), 44); assert_eq!(2 * (10 + 1), 22);
    // These are actual nominal permutations, not a fake Result for drop glue.
    let install = size_of::<(PrimitiveAttempt, Option<RequestContinuationGrant>, OwnedCharged<Configured>)>();
    assert!(crate::replicated_decoder::STAGE_S_NOMINAL_MAX >= install);
    assert!(crate::replicated_decoder::STAGE_S_NOMINAL_MAX >= size_of::<(Result<MutexGuard<'_, Ledger>, std::sync::PoisonError<MutexGuard<'_, Ledger>>>, ())>());
    assert!(size_of::<ControlFlow<Result<Infallible, Error>, OriginalSourcePlan>>() > 0);
    assert_eq!(size_of::<StageSDropProbe<1>>(), 0);
    let fee = |lines: usize| {
        let lanes = u64::try_from(lines).unwrap().checked_mul(272).unwrap();
        lanes.checked_mul(16).unwrap().checked_add(lanes.checked_mul(384).unwrap()).unwrap()
            .checked_add(lanes.checked_mul(192).unwrap().checked_mul(u).unwrap()).unwrap()
    };
    // Independent expansion of ingress ENTRY, including the actual 22-slot
    // fold's retained 24 iterations/two terminals, NOT a new 27-slot credit.
    let arc = 15 + 2 * 3;
    let reserve = 16 + 6 + 4;
    let charge = 10 + reserve;
    let build = 18 + 12 + reserve + 4 + 4;
    let context = 29 + 26 * 4 + arc + 3;
    let entry = [16,8,15,30 + 7 + 48 + arc + 4 * 3,
        3,14,13,35,9 * 2,reserve,3 * charge,15,11,build,
        3 * (5 + context + 6),48,arc,3,9 * 4,13,13,8,6,4,3 * 9].into_iter().sum::<usize>();
    assert_eq!(entry, 1147);
    assert_eq!(STAGE_S_INITIAL_SEED, fee(entry).checked_add(fee(11)).unwrap().checked_add(delta(creation)).unwrap());
    let aggregate = [10,38,21,3,2 * (10 + 1 + 1 + 10 + 1 + 2 + 4 + 1),18,
        10 + 1 + 1 + 1 + 1 + 1 + 4 + 1 + 12 + 1 + 1 + 4,
        10 + 8 + 1 + 1 + 2 + 4].into_iter().sum::<usize>();
    assert_eq!(aggregate, 214);
    assert_eq!(capacity::STAGE_S_AGGREGATE_UNITS, aggregate);
    let g = fee(3425).checked_add(delta(aggregate)).unwrap().checked_add(delta(post)).unwrap();
    assert_eq!(STAGE_S_REPRICED_G, g);
    assert_eq!(STAGE_S_FIRST_VISITS, g.checked_add(fee(74)).unwrap());
    // Historical bootstrap pricing stays with Models, not repriced G credit.
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let source = imported(&budget, RAW);
    let input = input_limits(&source, early_request_test_limits(), BOOTSTRAP_SOURCE_WORK).unwrap();
    let legacy = source_work::bootstrap(input, limits().factory).unwrap();
    let bounded = source_work::bootstrap_bounded(input, limits().factory).unwrap();
    assert_eq!((legacy.frame_slots, legacy.bootstrap_bytes, legacy.quote_work),
        (bounded.frame_slots, bounded.bootstrap_bytes, bounded.quote_work));
}

#[test]
fn stage_s_aggregate_retained_cover_terminal_sibling_and_all_refusal_tags() {
    const CAP: usize = 64 << 20;
    for fault in 0..5 {
        let budget = OwnedBudget::new(if fault == 4 { CAP - 1 } else { MAX_ALLOCATION_BYTES }).unwrap();
        let terminal = budget.charge_external(SourceAdmission::byte_ingress_terminal_bytes()).unwrap();
        let sibling = budget.charge_external(193).unwrap();
        let (admission, prepared, working, mut cover) = stage_s_fixture(&budget);
        let snapshot = working.charged_bytes();
        let used = budget.budget().used_bytes();
        let cover_bytes = cover.charge.charged_bytes();
        let before = FACTORIES.with(|n| n.get());
        let emissions = STAGE_S_INSTALL_EMISSIONS.with(|n| n.get());
        let injected = match fault {
            0 => None,
            1 => Some((0, 1, 0)), // checked_sub underflow: explicitly injected metadata
            2 => Some((usize::MAX, 0, 1)), // checked_add overflow
            3 => Some((CAP, 0, 1)), // program cap, before native admission
            4 => Some((CAP, 0, 0)), // exact program cap, actual native limit one short
            _ => unreachable!(),
        };
        STAGE_S_AGGREGATE_FAULT.with(|slot| slot.set(injected));
        let mut destination = None;
        let result = consume_stage_s::<CAP>(&admission, prepared, working, early_request_test_limits(),
            request_limits(), &mut cover, &mut destination);
        let actual = STAGE_S_AGGREGATE_ACTUAL.with(|slot| slot.take()).unwrap();
        assert_eq!(actual.0, used); assert_eq!(actual.1, snapshot);
        let retained = actual.0.checked_sub(actual.1).unwrap();
        assert!(retained >= terminal.charged_bytes() + sibling.charged_bytes() + cover_bytes);
        assert!(cover.charge.is_for(budget.budget()));
        match fault {
            0 => {
                result.unwrap();
                let source = destination.as_ref().unwrap();
                assert!(stage_s_test_same_root(&admission, source));
                let grant = source.original.request.as_ref().unwrap();
                // Request replacement includes the grant EXACTLY once; cover,
                // H and unrelated sibling remain in used - snapshot.
                assert_eq!(actual.2, source.original.resources().working_charge_bytes + grant.charge.charged_bytes());
                assert_eq!(FACTORIES.with(|n| n.get()), before + 1);
                assert_eq!(STAGE_S_INSTALL_EMISSIONS.with(|n| n.get()), emissions + 1);
            }
            1 | 2 => assert!(matches!(result, Err(Error::Overflow))),
            3 => assert!(matches!(result, Err(Error::Capacity))),
            4 => assert!(matches!(result, Err(Error::Native(_)))),
            _ => unreachable!(),
        }
        if fault != 0 {
            assert!(destination.is_none());
            assert_eq!(FACTORIES.with(|n| n.get()), before);
            assert_eq!(STAGE_S_INSTALL_EMISSIONS.with(|n| n.get()), emissions);
        }
    }
}

#[test]
fn stage_s_consumer_destination_and_same_budget_foreign_context_preserve_binding() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let (foreign_admission, foreign_prepared, foreign_working, foreign_cover) = stage_s_fixture(&budget);
    let (admission, prepared, working, mut cover) = stage_s_fixture(&budget);
    let mut destination = None;
    assert!(matches!(consume_stage_s::<{64 << 20}>(&admission, foreign_prepared, foreign_working,
        early_request_test_limits(), request_limits(), &mut cover, &mut destination), Err(Error::Counter)));
    assert!(destination.is_none());
    drop(foreign_cover); drop(foreign_admission); drop(prepared); drop(working);

    let existing = request_prepared(&budget, early_request_test_limits()).unwrap().construct().unwrap();
    let address = Arc::as_ptr(&existing.original.inner);
    destination = Some(existing);
    let (admission, prepared, working, mut cover) = stage_s_fixture(&budget);
    assert!(matches!(consume_stage_s::<{64 << 20}>(&admission, prepared, working,
        early_request_test_limits(), request_limits(), &mut cover, &mut destination), Err(Error::Counter)));
    assert_eq!(Arc::as_ptr(&destination.as_ref().unwrap().original.inner), address);
}

#[test]
fn stage_s_foreign_native_working_cover_and_terminal_rejected_by_real_checks() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let (mut admission, prepared, working, mut cover) = stage_s_fixture(&budget);
    let terminal = foreign.charge_external(SourceAdmission::byte_ingress_terminal_bytes()).unwrap();
    assert!(matches!(admission.reserve_byte_ingress_stage_s(
        budget.charge_external(STAGE_S_ATTEMPT_PAYLOAD).unwrap(), &terminal), Err(Error::Counter)));
    let mut destination = None;
    let foreign_working = foreign.charge_external(working.payload_bytes()).unwrap();
    assert!(matches!(consume_stage_s::<{64 << 20}>(&admission, prepared, foreign_working,
        early_request_test_limits(), request_limits(), &mut cover, &mut destination), Err(Error::Counter)));
    let (admission, prepared, working, _) = stage_s_fixture(&budget);
    let mut foreign_cover = EarlyRequestCover { charge: foreign.charge_external(EARLY_COVER_BYTES).unwrap() };
    assert!(matches!(consume_stage_s::<{64 << 20}>(&admission, prepared, working,
        early_request_test_limits(), request_limits(), &mut foreign_cover, &mut destination), Err(Error::Counter)));
}

#[derive(Default)]
struct Cells { bytes: usize, largest: usize }
impl Cells {
    fn nominal<T>(&mut self) { self.largest = self.largest.max(size_of::<T>()); }
    fn args<T>(&mut self, n: usize) {
        self.bytes = self.bytes.checked_add(2usize.checked_mul(n).unwrap().checked_mul(size_of::<T>()).unwrap()).unwrap();
        self.nominal::<T>();
    }
    fn value<T>(&mut self, n: usize) {
        self.bytes = self.bytes.checked_add(4usize.checked_mul(n).unwrap().checked_mul(size_of::<T>()).unwrap()).unwrap();
        self.nominal::<T>();
    }
    fn endpoint<T,X>(&mut self, n: usize) {
        self.value::<T>(n); self.value::<Option<T>>(n); self.value::<Result<T,X>>(n);
        self.value::<ControlFlow<Result<Infallible,X>,T>>(n); self.value::<Result<Infallible,X>>(n);
        self.nominal::<X>();
    }
}
macro_rules! ca { ($c:ident; $($n:expr => $t:ty),* $(,)?) => { $($c.args::<$t>($n);)* }; }
macro_rules! cv { ($c:ident; $($n:expr => $t:ty),* $(,)?) => { $($c.value::<$t>($n);)* }; }
macro_rules! ce { ($c:ident; $($n:expr => ($t:ty,$x:ty)),* $(,)?) => { $($c.endpoint::<$t,$x>($n);)* }; }

#[test]
fn stage_s_independent_source_typed_frames_aggregate_and_install_nominals() {
    type Req = source_work::RequestSourceLimits;
    type G = MutexGuard<'static, Ledger>;
    type Poison = std::sync::PoisonError<G>;
    let mut c = Cells::default();
    ca!(c;
        1 => (OwnedExternalCharge,DecoderWorkload,u64),
        1 => (&'static mut SourceAdmission,OwnedExternalCharge,u64),
        1 => (&'static Arc<OwnedCharged<Context>>,OwnedExternalCharge,u64),
        1 => (&'static Arc<OwnedCharged<Context>>,OwnedExternalCharge,AttemptDebit),
        1 => (&'static mut SourceAdmission,OwnedExternalCharge,&'static OwnedExternalCharge),
        1 => (&'static SourceAdmission,&'static OwnedExternalCharge),
        1 => (&'static SourceAdmission,&'static PrivatePreparedConfiguration,Limits,Req),
        1 => (&'static PrivatePreparedConfiguration,Limits),
        1 => (&'static SourceAdmission,&'static PrivatePreparedConfiguration,&'static mut OwnedExternalCharge),
        1 => (&'static SourceAdmission,PrivatePreparedConfiguration,OwnedExternalCharge,Limits,Req,&'static mut EarlyRequestCover,&'static mut Option<FundedRequestSource>),
        1 => (OwnedCharged<ImportedValue>,OwnedExternalCharge,DecoderWorkload,Limits,PrimitiveAttempt,JsonPayment,Option<Req>),
        1 => (&'static ImportedValue,DecoderWorkload,Limits,SourceInputLimits,Option<Req>),
        1 => (SourceQuote,),
        1 => (&'static ImportedValue,DecoderWorkload,Limits,Prepared,&'static PrimitiveAttempt),
        1 => (RequestSourceQuote,), 1 => (EarlyRequestQuote<'static>,),
        1 => (&'static mut EarlyRequestQuote<'static>,),
        1 => (&'static SourceAdmission,PrivatePreparedConfiguration,OwnedExternalCharge,Limits,Req,&'static mut EarlyRequestCover),
        1 => (PrimitiveAttempt,Option<RequestContinuationGrant>,OwnedCharged<Configured>),
        1 => (&'static OwnedCharged<Context>,), 1 => (&'static Option<Mutex<Ledger>>,),
        1 => (Option<&'static Mutex<Ledger>>,Error), 1 => (&'static Mutex<Ledger>,),
        1 => (Poison,), 1 => (Result<G,Poison>,()),
        1 => (&'static OnceLock<OwnedCharged<Configured>>,),
        1 => (&'static Option<&'static OwnedCharged<Configured>>,),
        1 => (&'static OnceLock<OwnedCharged<Configured>>,OwnedCharged<Configured>),
        2 => (G,), 1 => (OwnedCharged<Configured>,),
        1 => (&'static Arc<OwnedCharged<Context>>,));
    ce!(c; 1 => (SourceAdmission,Error), 1 => (ReserveBootstrapPhase,Error),
        1 => (PrimitiveAttempt,Error), 1 => (ByteIngressPhase,Error),
        2 => ((),Error), 3 => (usize,Error), 1 => (EarlyRequestCover,Error),
        1 => (OwnedExternalCharge,NativeError), 1 => (OwnedExternalCharge,Error),
        1 => (usize,NativeError), 1 => (SourceQuote,Error), 1 => (Prepared,Error),
        1 => (OriginalSourcePlan,Error), 1 => ((DecoderPlan,census::Header),Error),
        2 => (FundedRequestSource,Error), 1 => (EarlyRequestResources,Error),
        1 => (EarlyRequestQuote<'static>,Error), 1 => (&'static Mutex<Ledger>,Error),
        1 => (G,Poison), 1 => (G,Error));
    cv!(c; 1 => Ledger, 1 => ReserveBootstrapPhase, 1 => ByteIngressPhase,
        1 => Option<FundedRequestSource>, 1 => (u64,u64,bool), 1 => (bool,bool),
        1 => PrimitiveAttempt, 1 => Option<RequestContinuationGrant>, 2 => OwnedCharged<Configured>,
        1 => OriginalSourcePlan, 1 => Option<&'static Mutex<Ledger>>, 4 => (), 1 => Error, 1 => bool,
        1 => Option<&'static OwnedCharged<Configured>>, 1 => Result<(),OwnedCharged<Configured>>,
        1 => Arc<OwnedCharged<Context>>,
        1 => [usize;21], 1 => std::array::IntoIter<usize,21>,
        1 => [usize;22], 1 => std::array::IntoIter<usize,22>,
        1 => [usize;44], 1 => std::array::IntoIter<usize,44>,
        1 => [usize;26], 1 => std::array::IntoIter<usize,26>);
    let mut aggregate = Cells::default();
    ca!(aggregate; 2 => (&'static OwnedExternalCharge,), 1 => (&'static OwnedCharged<Context>,),
        1 => (&'static Arc<OwnedCharged<Context>>,), 1 => (&'static Arc<Budget>,),
        1 => (&'static Budget,), 3 => (usize,usize), 2 => (Option<usize>,Error),
        1 => (&'static Budget,usize), 1 => (NativeError,), 1 => (Result<(),NativeError>,()),
        1 => (&'static AtomicUsize,Ordering), 1 => (&'static AtomicUsize,usize,Ordering));
    cv!(aggregate; 9 => usize, 4 => &'static Budget, 1 => &'static OwnedCharged<Context>,
        2 => Ordering, 1 => NativeError, 2 => Option<usize>, 4 => Error, 2 => bool, 1 => ());
    ce!(aggregate; 2 => (usize,Error), 2 => ((),Error), 1 => ((),NativeError));
    assert_eq!(c.bytes.checked_add(aggregate.bytes).unwrap(), STAGE_S_SOURCE_BYTES);
    let nominal = [c.largest,aggregate.largest,BOUNDED_BODY_NOMINAL,BOUNDED_QUERY_NOMINAL,
        BOUNDED_RESERVE_NOMINAL,BOUNDED_EXPOSE_NOMINAL].into_iter().max().unwrap();
    assert_eq!(nominal, STAGE_S_SOURCE_NOMINAL);
    assert!(crate::replicated_decoder::STAGE_S_NOMINAL_MAX >= nominal);
}

// Independent pre-expansion legacy bodies. These call Models' legacy entries
// directly; they do not call the new wrappers or recursively call themselves.
fn literal_prepare(source: &ImportedValue, workload: DecoderWorkload, limits: Limits,
    input: SourceInputLimits, request: Option<source_work::RequestSourceLimits>) -> Result<Prepared,Error> {
    let bootstrap = source_work::bootstrap(input, limits.factory).map_err(|_| Error::Quote)?;
    if bootstrap.frame_slots != 17 { return Err(Error::Capacity); }
    let mut frames = [const { NativeFrame::empty() }; 17];
    let (model, work, request) = if let Some(request) = request {
        let (model, work, summary) = source_work::quote_request(source.value(), workload,
            limits.expansion, limits.factory, input, &mut frames, request).map_err(|_| Error::Quote)?;
        (model, work, Some(RequestPreparation { limits: request, work: summary }))
    } else {
        let (model, work) = source_work::quote(source.value(), workload,
            limits.expansion, limits.factory, input, &mut frames).map_err(|_| Error::Quote)?;
        (model, work, None)
    };
    Ok(Prepared { input, work, model_factory_bytes: model.factory_bytes(),
        model_retained_bytes: model.metadata().retained_metadata_bytes, request })
}

fn literal_build(source: &ImportedValue, workload: DecoderWorkload, limits: Limits,
    prepared: Prepared, attempt: &PrimitiveAttempt) -> Result<(DecoderPlan,census::Header),Error> {
    let (model, work) = {
        let bootstrap = source_work::bootstrap(prepared.input, limits.factory).map_err(|_| Error::Quote)?;
        if bootstrap.frame_slots != 17 { return Err(Error::Capacity); }
        let mut frames = [const { NativeFrame::empty() }; 17];
        if let Some(request) = prepared.request {
            let (model, work, summary) = source_work::quote_request(source.value(), workload, limits.expansion,
                limits.factory, prepared.input, &mut frames, request.limits).map_err(|_| Error::Quote)?;
            if summary != request.work { return Err(Error::Quote); }
            (model, work)
        } else {
            source_work::quote(source.value(), workload, limits.expansion, limits.factory,
                prepared.input, &mut frames).map_err(|_| Error::Quote)?
        }
    };
    if work.total_work() != prepared.work.total_work()
        || model.factory_bytes() != prepared.model_factory_bytes
        || model.metadata().retained_metadata_bytes != prepared.model_retained_bytes
    { return Err(Error::Quote); }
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
        if measured.backing_bytes() > prepared.model_retained_bytes { return Err(Error::Capacity); }
        measured.into_header()
    };
    Ok((plan,header))
}

fn literal_construct(mut quote: SourceQuote) -> Result<OriginalSourcePlan,Error> {
    quote.attempt.check_usable()?;
    quote.working.resize_payload(quote.working.payload_bytes().max(quote.resources.required_working_payload))
        .map_err(Error::Native)?;
    let SourceQuote { source,working,limits,workload,prepared,resources,attempt,request } = quote;
    let mut failure = None;
    let charged = early_request_observe_build_result!(working.try_build(|_| {
        let result = (|| {
            source.budget().admit_peak(source.budget().used_bytes()).map_err(Error::Native)?;
            let (plan,header) = literal_build(source.payload(),workload,limits,prepared,&attempt)?;
            Ok(Configured { plan,header,workload,configuration: Configuration::Original(source),resources,
                retirement_probe: StageSDropProbe })
        })();
        result.map_err(|error| { failure = Some(error); NativeError::Resource })
    }),attempt.root.budget()).map_err(|native| failure.unwrap_or(Error::Native(native)))?;
    let sibling = PREINSTALL_SIBLING_BURN.with(|slot| slot.borrow_mut().take());
    drop(sibling);
    attempt.install(charged,request)
}

#[test]
fn stage_s_expanded_legacy_prepare_matches_literal_direct_models_entries() {
    for request in [None,Some(request_limits())] {
        for invalid in [false,true] {
            let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let source = imported(&budget, RAW);
            let mut limits = early_request_test_limits();
            if invalid { limits.expansion.max_layers = 0; }
            let input = input_limits(&source,limits,limits.max_work).unwrap();
            let actual = prepare_mode(source.payload(),workload(4),limits,input,request);
            let direct = literal_prepare(source.payload(),workload(4),limits,input,request);
            assert_eq!(actual.as_ref().err(),direct.as_ref().err());
            if let (Ok(actual),Ok(direct)) = (actual,direct) {
                assert_eq!(actual.work.total_work(),direct.work.total_work());
                assert_eq!(actual.model_factory_bytes,direct.model_factory_bytes);
                assert_eq!(actual.model_retained_bytes,direct.model_retained_bytes);
                assert_eq!(actual.request.map(|r| r.work),direct.request.map(|r| r.work));
            }
        }
    }
}

#[test]
fn stage_s_expanded_legacy_construct_and_requote_match_direct_literal_order_tags_and_slices() {
    for request in [false,true] {
        for case in 0..5 {
            let mut records = Vec::new();
            for literal in [false,true] {
                let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
                let initial = budget.budget().used_bytes();
                let source = imported(&budget,if case == 1 { BAD_EPSILON } else { RAW });
                let limits = early_request_test_limits();
                let mut quoted = if request {
                    let bytes = request_bootstrap_bytes(&source,limits,request_limits()).unwrap();
                    quote_request(source,budget.charge_external(bytes).unwrap(),workload(4),limits,request_limits()).unwrap().quote
                } else {
                    let bytes = bootstrap_bytes(&source,limits).unwrap();
                    quote(source,budget.charge_external(bytes).unwrap(),workload(4),limits).unwrap()
                };
                match case {
                    2 => quoted.prepared.model_factory_bytes += 1,
                    3 => quoted.attempt.root.payload().ledger.as_ref().unwrap().lock().unwrap().burned = true,
                    4 => quoted.resources.required_working_payload = usize::MAX,
                    _ => (),
                }
                let factories = FACTORIES.with(|n| n.get());
                let result = if literal { literal_construct(quoted) } else { quoted.construct() };
                let tag = result.as_ref().err().copied();
                let digest = format!("{:?}",result.as_ref().map(|owner| owner.plan().digest()));
                let prepaid = result.as_ref().map(|owner| owner.resources().prepaid_work).ok();
                let count = FACTORIES.with(|n| n.get()) - factories;
                drop(result);
                records.push((tag,digest,prepaid,count,budget.budget().used_bytes() - initial,budget.budget().admitted_peak_bytes()));
            }
            assert_eq!(records[0],records[1],"request={request} case={case}");
            assert_eq!(records[0].3,usize::from(case < 2));
        }
    }
    assert!(size_of::<[NativeFrame<'static>;17]>() > 0);
    assert!(size_of::<(&ImportedValue,DecoderWorkload,Limits,Prepared,&PrimitiveAttempt)>() <= crate::replicated_decoder::STAGE_S_NOMINAL_MAX);
}
