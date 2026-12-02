use super::*;
use crate::plan_input::json;
use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

#[path = "original_source/stage_s_tests.rs"]
pub(super) mod stage_s_tests;

#[test]
fn stage_t_abi_original_layouts() {
    use std::{convert::Infallible, mem::{align_of, align_of_val, size_of_val},
        ops::ControlFlow, sync::PoisonError};
    use super::stage_t_abi as abi;

    fn layout<T>() -> [usize; 2] { [size_of::<T>(), align_of::<T>()] }
    fn field<T>(_: fn(&PrepaidSuccessor) -> &T) -> [usize; 2] { layout::<T>() }
    // Type-inferred projections inspect actual private declarations without
    // constructing a token or invoking any nonexistent mint/spend body.
    let fields = [field(|v| &v.root), field(|v| &v.spent), field(|v| &v.charge)];
    assert_eq!(abi::Y_FIELD_LAYOUTS, fields);
    assert_eq!(abi::Y_FIELDS, fields.into_iter().try_fold(0usize,
        |sum, [bytes, _]| sum.checked_add(bytes)).unwrap());
    assert_eq!(abi::Y, layout::<PrepaidSuccessor>());
    assert_eq!(abi::TOKEN_FIELDS_TUPLE, layout::<(Arc<OwnedCharged<Context>>, bool, OwnedExternalCharge)>());
    // Padded struct, padded tuple and checked field sum are separate facts;
    // repr(Rust) promises no matching field order/padding between them.
    let none: Option<PrepaidSuccessor> = None;
    assert_eq!(abi::Y_ENDPOINTS[1], [size_of_val(&none), align_of_val(&none)]);
    assert_eq!(abi::CONSUME_ARGS, layout::<(&SourceAdmission, PrivatePreparedConfiguration,
        OwnedExternalCharge, Limits, source_work::RequestSourceLimits, &mut EarlyRequestCover,
        &mut Option<FundedRequestSource>, &mut Option<PrepaidSuccessor>)>());
    assert_eq!(abi::SPEND_ARGS, layout::<(&mut PrepaidSuccessor, &SourceAdmission, &FundedRequestSource)>());

    macro_rules! check {
        ($actual:expr, $t:ty, $x:ty) => { assert_eq!($actual, [
            layout::<$t>(), layout::<Option<$t>>(), layout::<&$t>(), layout::<&mut $t>(),
            layout::<Option<&$t>>(), layout::<Option<&mut $t>>(), layout::<Result<$t, $x>>(),
            layout::<ControlFlow<Result<Infallible, $x>, $t>>(), layout::<Result<Infallible, $x>>(),
            layout::<$x>(), layout::<Option<$x>>(), layout::<ControlFlow<Option<Infallible>, $t>>(),
            layout::<Option<Infallible>>(), layout::<()>()]); };
    }
    check!(abi::Y_ENDPOINTS, PrepaidSuccessor, Error);
    check!(abi::UNIT_ENDPOINTS, (), Error);
    check!(abi::USIZE_ENDPOINTS, usize, Error);
    check!(abi::U64_ENDPOINTS, u64, Error);
    check!(abi::CHARGE_ENDPOINTS, OwnedExternalCharge, Error);
    check!(abi::SOURCE_ENDPOINTS, FundedRequestSource, Error);
    check!(abi::PREPARED_ENDPOINTS, PrivatePreparedConfiguration, Error);
    check!(abi::ROOT_ENDPOINTS, Arc<OwnedCharged<Context>>, Error);
    check!(abi::CONFIGURED_ENDPOINTS, &'static OwnedCharged<Configured>, Error);
    check!(abi::GRANT_ENDPOINTS, &'static RequestContinuationGrant, Error);
    check!(abi::LEDGER_ENDPOINTS, &'static Mutex<Ledger>, Error);
    check!(abi::GUARD_ENDPOINTS, MutexGuard<'static, Ledger>, Error);
    check!(abi::LOCK_ENDPOINTS, MutexGuard<'static, Ledger>, PoisonError<MutexGuard<'static, Ledger>>);
    check!(abi::POISON_ENDPOINTS, PoisonError<MutexGuard<'static, Ledger>>, Error);
    assert_eq!(abi::PRIVATE_LAYOUTS, [layout::<Context>(), layout::<Configured>(), layout::<Ledger>(),
        layout::<RequestContinuationGrant>(), layout::<OnceLock<OwnedCharged<Configured>>>()]);
    // Existing cfg(test) retirement probes are included, not removed or mirrored.
    // No fresh pre-T build exists; this is not a historical layout regression.
    assert_eq!(size_of::<StageSDropProbe<1>>(), 0);
    assert_eq!(size_of::<StageSDropProbe<2>>(), 0);
}

const RAW: &[u8] = br#"{"model_type":"qwen2","hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":7,"max_position_embeddings":8,"hidden_act":"silu","rms_norm_eps":0.000001,"rope_theta":10000,"tie_word_embeddings":true,"use_sliding_window":false}"#;
const BAD_EPSILON: &[u8] = br#"{"model_type":"qwen2","hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":7,"max_position_embeddings":8,"hidden_act":"silu","rms_norm_eps":-1,"rope_theta":10000,"tie_word_embeddings":true,"use_sliding_window":false}"#;

// Stage A definitions, UNRUN. Fixed scalar test arguments; production ingress
// obtains Block quantities and compiler-private layouts from their actual owners.
fn request_limits() -> source_work::RequestSourceLimits {
    source_work::RequestSourceLimits { epochs: 2,
        control_bytes: request_source_control_bytes().unwrap(),
        blocks_per_record: 4096, blocks_total: 21845,
        source_domain_bytes: b"pllm.replicated-decoder.source-descriptors.v1".len() as u64,
        row_energy_domain_bytes: b"public-row-l1-energy/v1".len() as u64,
        norm_domain_bytes: b"pllm.replicated-decoder.public-source-block-norms.v1".len() as u64,
        combined_domain_bytes: b"pllm.replicated-decoder.norm-certified-source.v1".len() as u64 }
}

fn request_prepared(root: &OwnedBudget, limits: Limits) -> Result<RequestSourceQuote, Error> {
    let source = imported(root, RAW);
    let request = request_limits();
    let bytes = request_bootstrap_bytes(&source, limits, request)?;
    quote_request(source, root.charge_external(bytes).unwrap(), workload(4), limits, request)
}

#[test]
fn early_request_legacy_inline_conversion_preserves_resources_and_reported_payment() {
    // Legacy differential only. This does NOT fabricate a prepared C9 owner or
    // claim that the early admission/request seam has a closed entry tariff.
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let source = imported(&budget, RAW);
    let request = request_limits();
    let limits = limits();
    let reported = u64::try_from(source.payload().resources().work.total).unwrap();
    // Independent request-mode query, not the wrapper's resource report. Normal
    // test oracle only: these temporary frames are not production prepayment.
    let input = input_limits(&source, limits, limits.max_work - reported).unwrap();
    let mut frames = [const { NativeFrame::empty() }; 17];
    let (_, work, request_work) = source_work::quote_request(
        source.payload().value(), workload(4), limits.expansion, limits.factory,
        input, &mut frames, request,
    ).unwrap();
    drop(frames);
    let expected_work = reported + work.total_work() + request_work.additional_work;
    let bytes = request_bootstrap_bytes(&source, limits, request).unwrap();
    let sibling = budget.charge_external(73).unwrap();
    let before = attempts();
    let quoted = quote_request(source, budget.charge_external(bytes).unwrap(),
        workload(4), limits, request).unwrap();
    assert_eq!(attempts(), before);
    // SourceQuote retains its original resource record: conversion only changes
    // the RequestSourceQuote record, never the grant, owner, work or peak.
    let raw = quoted.quote.resources();
    let adjusted = quoted.resources();
    let grant = quoted.quote.request.as_ref().unwrap();
    let payload = grant.charge.payload_bytes();
    let charged = grant.charge.charged_bytes();
    assert_eq!(adjusted.required_working_payload,
        raw.required_working_payload.checked_add(payload).unwrap());
    assert_eq!(adjusted.working_charge_bytes,
        raw.working_charge_bytes.checked_add(charged).unwrap());
    assert_eq!(adjusted.original_owner_bytes,
        raw.original_owner_bytes.checked_sub(charged).unwrap());
    assert_eq!(adjusted.original_owners_peak_bytes, raw.original_owners_peak_bytes);
    assert_eq!(adjusted.model_factory_bytes, raw.model_factory_bytes);
    assert_eq!(adjusted.model_retained_bytes, raw.model_retained_bytes);
    assert_eq!(adjusted.prepaid_work, raw.prepaid_work);
    assert_eq!(adjusted.prepaid_work, expected_work);
    assert_eq!(quoted.quote.attempt.root.payload().ledger.as_ref().unwrap()
        .lock().unwrap().used, expected_work);
    assert_eq!(adjusted.original_owner_bytes + adjusted.working_charge_bytes,
        raw.original_owners_peak_bytes);
    assert!(grant.charge.is_for(budget.budget()));
    assert!(Arc::ptr_eq(&grant.root, &quoted.quote.attempt.root));
    drop(quoted);
    assert_eq!(attempts(), before);
    assert_eq!(budget.budget().used_bytes(), baseline + sibling.charged_bytes());
    drop(sibling);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn request_authority_owner_types_have_no_clone_implementation() {
    // Ordinary compile-time regression definition: adding Clone makes selection
    // ambiguous. No new dependency, compile-fail harness or bespoke driver.
    trait NotClone<A> { fn check() {} }
    impl<T: ?Sized> NotClone<()> for T {}
    impl<T: ?Sized + Clone> NotClone<u8> for T {}
    let _ = <OriginalSourcePlan as NotClone<_>>::check;
    let _ = <RequestSourceQuote as NotClone<_>>::check;
    let _ = <FundedRequestSource as NotClone<_>>::check;
    let _ = <RequestContinuationGrant as NotClone<_>>::check;
    let _ = <AttachedRequestSource as NotClone<_>>::check;
    let _ = <RequestEntryTicket as NotClone<_>>::check;
}

#[test]
fn request_quote_exact_work_and_one_unit_short_precede_original_factory() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let quote = request_prepared(&root, limits()).unwrap();
    let exact = quote.resources().prepaid_work;
    drop(quote);
    for (ceiling, accepted) in [(exact, true), (exact - 1, false)] {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut limits = limits();
        limits.max_work = ceiling;
        let before = FACTORIES.with(|n| n.get());
        let quote = request_prepared(&root, limits);
        assert_eq!(quote.is_ok(), accepted);
        assert_eq!(FACTORIES.with(|n| n.get()), before);
        if let Ok(quote) = quote {
            let funded = quote.construct().unwrap();
            assert!(funded.original.request.is_some());
            assert_eq!(FACTORIES.with(|n| n.get()), before + 1);
        }
    }
}

#[test]
fn request_bootstrap_one_byte_short_never_enters_original_factory() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let source = imported(&root, RAW);
    let request = request_limits();
    let bytes = request_bootstrap_bytes(&source, limits(), request).unwrap();
    let before = FACTORIES.with(|n| n.get());
    assert!(matches!(quote_request(source, root.charge_external(bytes - 1).unwrap(),
        workload(4), limits(), request), Err(Error::Capacity)));
    assert_eq!(FACTORIES.with(|n| n.get()), before);
}

#[test]
fn unused_request_quote_preserves_primitive_attempt_abandonment_burn() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let quote = request_prepared(&root, limits()).unwrap();
    let actual_root = Arc::clone(&quote.quote.attempt.root);
    let before = FACTORIES.with(|n| n.get());
    drop(quote);
    assert!(actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    assert_eq!(FACTORIES.with(|n| n.get()), before);
}

#[test]
fn successful_unused_funded_wrapper_drop_neither_burns_nor_refunds_original_work() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let funded = request_prepared(&root, limits()).unwrap().construct().unwrap();
    let actual_root = Arc::clone(funded.original.root());
    let used = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    drop(funded);
    let ledger = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap();
    assert!(!ledger.burned);
    assert_eq!(ledger.used, used);
}

#[test]
fn request_attachment_rejects_same_root_derived_and_foreign_equal_content_plan_identity() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let original = request_prepared(&root, limits()).unwrap().construct().unwrap().into_transport();
    let bytes = original.lower_bootstrap_bytes(limits()).unwrap();
    let derived = original.lower(root.charge_external(bytes).unwrap(), workload(4), limits()).unwrap();
    assert!(original.same_origin(&derived));
    assert_eq!(original.plan().digest(), derived.plan().digest());
    assert!(derived.request.is_none());
    let foreign_root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let foreign = prepared(&foreign_root, RAW, 4, limits()).construct().unwrap();
    assert_eq!(original.plan().digest(), foreign.plan().digest());
    assert!(!original.same_origin(&foreign));
    let mut attached = original.attach_request();
    assert_eq!(attached.install_origin(&Arc::new(derived)), Err(Error::Counter));
    assert_eq!(attached.install_origin(&Arc::new(foreign)), Err(Error::Counter));
}

#[test]
fn generic_and_derived_sources_have_no_ticket_issuer_or_request_grant() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let original = prepared(&root, RAW, 4, limits()).construct().unwrap();
    let bytes = original.lower_bootstrap_bytes(limits()).unwrap();
    let derived = original.lower(root.charge_external(bytes).unwrap(), workload(4), limits()).unwrap();
    for plan in [original, derived] {
        assert!(plan.request.is_none());
        let mut attached = plan.attach_request();
        let same = Arc::clone(attached.plan());
        attached.install_origin(&same).unwrap();
        assert!(matches!(attached.into_entry_ticket(), Err(Error::Burned)));
    }
}

#[test]
fn inert_ticket_moves_unique_epoch_grant_without_root_credit_and_exhausts_once() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let original = request_prepared(&root, limits()).unwrap().construct().unwrap().into_transport();
    let actual_root = Arc::clone(original.root());
    let used = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    let mut attached = original.attach_request();
    let same = Arc::clone(attached.plan());
    attached.install_origin(&same).unwrap();
    for epoch in 0..2 {
        let ticket = attached.into_entry_ticket().unwrap();
        assert_eq!(ticket.epoch, epoch);
        let grant = ticket.source.grant.as_ref().unwrap();
        assert!(Arc::ptr_eq(&grant.root, &actual_root));
        assert!(ticket.entry_work > 0 && ticket.dispatch_work > 0
            && ticket.census_work > 0 && ticket.constructor_work > 0);
        assert!(grant.charge.payload_bytes() >= request_source_control_bytes().unwrap());
        attached = ticket.retire();
    }
    let grant = attached.grant.as_ref().unwrap();
    assert_eq!((grant.entry_work, grant.dispatch_work, grant.census_work, grant.constructor_work), (0, 0, 0, 0));
    assert!(matches!(attached.into_entry_ticket(), Err(Error::Work)));
    assert_eq!(actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used);
}

#[test]
fn authenticated_cursor_zero_dispatch_uses_exact_prepaid_work_and_bytes_once() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut attached = request_prepared(&root, limits()).unwrap().construct().unwrap()
        .into_transport().attach_request();
    let plan = Arc::clone(attached.plan());
    attached.install_origin(&plan).unwrap();
    let grant = attached.grant.as_ref().unwrap();
    let ledger = plan.root().payload().ledger.as_ref().unwrap();
    let used = ledger.lock().unwrap().used;
    assert_eq!(grant.charge.payload_bytes(), grant.control_bytes);
    assert_eq!(*&grant.cursor_zero_work.load(std::sync::atomic::Ordering::Relaxed),
        source_work::REQUEST_CURSOR_ZERO_DISPATCH_WORK);
    assert!(matches!(attached.cursor_zero_dispatch(&plan, 1), Err(Error::Counter)));
    let permit = attached.cursor_zero_dispatch(&plan, 0).unwrap();
    assert_eq!(permit.consume(&attached, 0, 0), Ok(()));
    assert!(matches!(attached.cursor_zero_dispatch(&plan, 0), Err(Error::Work)));
    assert_eq!(ledger.lock().unwrap().used, used);
    assert_eq!(grant.charge.payload_bytes(), grant.control_bytes);
}

#[test]
fn authenticated_cursor_zero_dispatch_rejects_shorts_and_foreign_bindings() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let installed = || {
        let mut attached = request_prepared(&root, limits()).unwrap().construct().unwrap()
            .into_transport().attach_request();
        let plan = Arc::clone(attached.plan());
        attached.install_origin(&plan).unwrap();
        (attached, plan)
    };
    let (first, first_plan) = installed();
    let (second, second_plan) = installed();
    assert!(matches!(first.cursor_zero_dispatch(&second_plan, 0), Err(Error::Counter)));
    let permit = first.cursor_zero_dispatch(&first_plan, 0).unwrap();
    assert_eq!(permit.consume(&second, 0, 0), Err(Error::Counter));
    assert!(matches!(first.cursor_zero_dispatch(&first_plan, 0), Err(Error::Work)));
    let permit = second.cursor_zero_dispatch(&second_plan, 0).unwrap();
    assert_eq!(permit.consume(&second, 0, 1), Err(Error::Counter));

    for short_bytes in [false, true] {
        let (mut attached, plan) = installed();
        let grant = attached.grant.as_mut().unwrap();
        let before = plan.root().payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let expected = if short_bytes {
            grant.charge.resize_payload(grant.control_bytes - 1).unwrap();
            Error::Capacity
        } else {
            *grant.cursor_zero_work.get_mut() -= 1;
            Error::Work
        };
        assert!(matches!(attached.cursor_zero_dispatch(&plan, 0), Err(e) if e == expected));
        assert_eq!(plan.root().payload().ledger.as_ref().unwrap().lock().unwrap().used, before);
    }
}

#[test]
fn inert_ticket_read_only_preflight_preserves_grant_on_each_short_balance() {
    for short in 0..4 {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let original = request_prepared(&root, limits()).unwrap().construct().unwrap().into_transport();
        let mut attached = original.attach_request();
        let same = Arc::clone(attached.plan());
        attached.install_origin(&same).unwrap();
        // A genuine private issuance leaves exactly the final epoch's balances;
        // these are not caller-side prices or graph/move/terminal authority.
        attached = attached.into_entry_ticket().unwrap().retire();
        let grant = attached.grant.as_mut().unwrap();
        assert_eq!(grant.epochs - grant.next_epoch, 1);
        let (entry_work, dispatch_work, census_work, constructor_work) =
            (grant.entry_work, grant.dispatch_work, grant.census_work, grant.constructor_work);
        assert!(entry_work > 0 && dispatch_work > 0 && census_work > 0 && constructor_work > 0);
        match short {
            0 => grant.entry_work = entry_work - 1,
            1 => grant.dispatch_work = dispatch_work - 1,
            2 => grant.census_work = census_work - 1,
            3 => grant.constructor_work = constructor_work - 1,
            _ => unreachable!(),
        }
        let state = |grant: &RequestContinuationGrant| (
            (Arc::as_ptr(&grant.root) as usize, grant.epochs, grant.next_epoch,
                grant.operations_per_epoch, grant.entry_per_operation, grant.constructor_per_epoch),
            (grant.entry_work, grant.dispatch_work, grant.census_work, grant.constructor_work),
            (grant.charge.payload_bytes(), grant.charge.charged_bytes()),
        );
        let before = state(grant);
        let used = grant.root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let result = (|| -> Result<(u64, u64, u64, u64), Error> {
            Ok(request_entry_remainders!(grant, entry_work, dispatch_work, census_work, constructor_work))
        })();
        assert_eq!(result, Err(Error::Work));
        assert_eq!(state(grant), before);
        assert_eq!(grant.root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used);
        // Inspect preflight only, then retire this attachment; no failure retry.
        drop(attached);
    }
}

#[test]
fn attached_pre_origin_refusal_and_unwind_burn_same_root_without_rearm_or_refund() {
    for unwind in [false, true] {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let original = request_prepared(&root, limits()).unwrap().construct().unwrap().into_transport();
        let actual_root = Arc::clone(original.root());
        let used = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let attached = original.attach_request();
            if unwind { panic!("test attached request refusal unwind"); }
            drop(attached);
        }));
        assert_eq!(result.is_err(), unwind);
        let ledger = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert!(ledger.burned);
        assert_eq!(ledger.used, used);
    }
}

#[test]
fn request_constructor_unwind_burns_original_attempt_with_prepaid_grant_in_custody() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let quote = request_prepared(&root, limits()).unwrap();
    let actual_root = Arc::clone(&quote.quote.attempt.root);
    assert!(quote.quote.request.as_ref().unwrap().charge.payload_bytes() >= request_source_control_bytes().unwrap());
    PANIC_FACTORY.with(|armed| armed.set(true));
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| quote.construct())).is_err());
    assert!(actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
}

#[test]
fn request_floor_is_typed_additive_and_covers_original_payload_retirement_before_charge() {
    let floor = request_source_control_bytes().unwrap();
    assert!(floor >= 4 * (size_of::<RequestContinuationGrant>() + size_of::<RequestSourceQuote>()
        + size_of::<FundedRequestSource>() + size_of::<RequestEntryTicket>()
        + size_of::<Result<RequestEntryTicket, Error>>()));
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let funded = request_prepared(&root, limits()).unwrap().construct().unwrap();
    let covering = funded.original.request.as_ref().unwrap().charge.charged_bytes();
    RETIREMENT_BUDGET.with(|slot| *slot.borrow_mut() = Some(root.try_clone().unwrap()));
    RETIRED_BYTES.with(|slot| slot.set(None));
    drop(funded);
    let retired = RETIRED_BYTES.with(|slot| slot.take()).unwrap();
    assert!(retired >= covering);
    RETIREMENT_BUDGET.with(|slot| drop(slot.borrow_mut().take()));
}

#[test]
fn compiler_metadata_uses_actual_shared_quota_and_prequoted_transition_slots() {
    let root = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let first = prepared(&root, RAW, 4, limits()).construct().unwrap();
    let control = OriginalSourcePlan::compiler_metadata_control_bytes().unwrap();
    type G<'a> = std::sync::MutexGuard<'a, Ledger>;
    let literal = size_of::<G<'_>>()
        + size_of::<Result<G<'_>, std::sync::PoisonError<G<'_>>>>()
        + size_of::<&OwnedExternalCharge>()
        + size_of::<&Arc<OwnedCharged<Context>>>()
        + size_of::<Result<u64, Error>>()
        + size_of::<Option<u64>>()
        + 3 * size_of::<u64>();
    assert_eq!(control, literal);
    let before = first
        .root()
        .payload()
        .ledger
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .used;
    assert_eq!(
        first.prepay_compiler_metadata(&root.charge_external(control - 1).unwrap(), 1),
        Err(Error::Capacity)
    );
    let foreign = OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    assert_eq!(
        first.prepay_compiler_metadata(&foreign.charge_external(control).unwrap(), 1),
        Err(Error::Counter)
    );
    let guard = root.charge_external(control).unwrap();
    first.prepay_compiler_metadata(&guard, 7).unwrap();
    assert_eq!(
        first
            .root()
            .payload()
            .ledger
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .used,
        before + 7
    );
    let remaining = limits().max_work - before - 7;
    first.prepay_compiler_metadata(&guard, remaining).unwrap();
    assert_eq!(first.prepay_compiler_metadata(&guard, 1), Err(Error::Work));
    assert_eq!(first.lower_bootstrap_bytes(limits()), Err(Error::Burned));
}

fn limits() -> Limits {
    Limits {
        expansion: DecoderExpansionBudget {
            max_layers: 8,
            max_feature_width: 128,
            max_attention_heads: 8,
            max_vocabulary: 128,
            max_tensor_elements: 32768,
        },
        factory: ConfigLowererLimits {
            max_operations_per_phase: 256,
            max_string_bytes: 1024,
            max_attribute_nodes: 32768,
            max_retained_strings: 1 << 20,
            max_factory_bytes: 64 << 20,
        },
        max_work: 1_000_000_000_000,
        max_working_payload: 128 << 20,
    }
}

fn workload(tokens: u64) -> DecoderWorkload {
    DecoderWorkload {
        batch: 1,
        max_input_tokens: tokens,
        max_new_tokens: 2,
    }
}

fn imported(root: &OwnedBudget, raw: &[u8]) -> OwnedCharged<ImportedValue> {
    // Original byte factory itself runs under the current genuine counter; no
    // detached pre-existing Vec or serialized DecoderPlan is blessed afterward.
    let original = root
        .charge_external(raw.len())
        .unwrap()
        .try_build(|_| Ok(raw.to_vec()))
        .unwrap();
    imported_owned(root, original)
}

fn imported_owned(
    root: &OwnedBudget,
    original: OwnedCharged<Vec<u8>>,
) -> OwnedCharged<ImportedValue> {
    let working = root
        .charge_external(json::bootstrap_bytes().unwrap())
        .unwrap();
    json::quote(
        original,
        working,
        json::Limits {
            max_source_bytes: 32768,
            max_nodes: 512,
            max_depth: 16,
            max_string_bytes: 16384,
            max_number_bytes: 64,
            max_number_work: 1_000_000,
            max_work: 100_000_000,
            max_payload_bytes: 4 << 20,
        },
    )
    .unwrap()
    .construct()
    .unwrap()
}

fn prepared(root: &OwnedBudget, raw: &[u8], tokens: u64, limits: Limits) -> SourceQuote {
    let source = imported(root, raw);
    let bytes = bootstrap_bytes(&source, limits).unwrap();
    quote(
        source,
        root.charge_external(bytes).unwrap(),
        workload(tokens),
        limits,
    )
    .unwrap()
}

// Custody witness only. Budget/root/controller setup and fixture binding are
// test setup, not a quote for cold entry work. This synthetic debit represents
// no real operator work and supplies no production entry authority.
const EXPANDED_FIXTURE_PRIOR_DEBIT: u64 = 37;
const EXPANDED_FIXTURE_PRIOR_USED: u64 = 1 + EXPANDED_FIXTURE_PRIOR_DEBIT;

fn assert_expanded_fixture_ledger(root: &Arc<OwnedCharged<Context>>, used: u64, burned: bool) {
    let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
    assert_eq!(ledger.limit, BOOTSTRAP_SOURCE_WORK);
    assert_eq!(ledger.used, used);
    assert_eq!(ledger.burned, burned);
}

fn begin_expanded_late_workload_fixture(
    budget: &OwnedBudget,
) -> (Arc<OwnedCharged<Context>>, PrimitiveAttempt) {
    assert_eq!(BOOTSTRAP_SOURCE_WORK, 1_000_000_000_000);
    let root = new_context(
        budget.charge_external(context_control_bytes().unwrap()).unwrap(),
        Some(Ledger { used: 0, limit: BOOTSTRAP_SOURCE_WORK, burned: false }),
    ).unwrap();
    assert_expanded_fixture_ledger(&root, 0, false);
    let control = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
    let attempt = begin_attempt(&root, budget.charge_external(control).unwrap(), 0).unwrap();
    assert!(Arc::ptr_eq(&attempt.root, &root));
    assert_expanded_fixture_ledger(&root, 1, false); // ordinary attempt fee
    assert_eq!(attempt.debit(EXPANDED_FIXTURE_PRIOR_DEBIT), Ok(EXPANDED_FIXTURE_PRIOR_USED));
    assert_expanded_fixture_ledger(&root, EXPANDED_FIXTURE_PRIOR_USED, false);
    assert!(!attempt.committed);
    assert!(root.payload().configured.get().is_none());
    (root, attempt)
}

fn quote_expanded_late_workload_fixture(
    budget: &OwnedBudget,
    root: &Arc<OwnedCharged<Context>>,
    attempt: PrimitiveAttempt,
    raw: &[u8],
    tokens: u64,
) -> (SourceQuote, u64) {
    let before = attempts();
    // Bind workload and config only after the fixture's prior debit. Config
    // import is not prepaid on this ledger; the quote debits its reported work.
    let workload = workload(tokens);
    let source = imported(budget, raw);
    let raw_backing = source.payload().raw().as_ptr();
    let limits = limits();
    assert_eq!(limits.max_work, BOOTSTRAP_SOURCE_WORK);
    let reported = u64::try_from(source.payload().resources().work.total).unwrap();
    assert!(reported > 0);
    let remaining = limits.max_work - EXPANDED_FIXTURE_PRIOR_USED - reported;
    let input = input_limits(&source, limits, remaining).unwrap();
    let bootstrap = source_work::bootstrap(input, limits.factory).unwrap();
    let bytes = add(control_bytes().unwrap(), bootstrap.bootstrap_bytes).unwrap();
    let working = budget.charge_external(bytes).unwrap();
    assert_expanded_fixture_ledger(root, EXPANDED_FIXTURE_PRIOR_USED, false);

    let quote = quote_on_root_mode(source, working, workload, limits, attempt,
        JsonPayment::LegacyReported, None).unwrap();
    assert!(Arc::ptr_eq(&quote.attempt.root, root));
    assert!(quote.attempt.controller.as_ref().unwrap().is_for(budget.budget()));
    assert!(!quote.attempt.committed);
    assert!(root.payload().configured.get().is_none());
    assert!(quote.request.is_none());
    assert!(quote.prepared.request.is_none());
    assert_eq!(quote.source.payload().raw().as_ptr(), raw_backing);
    assert_eq!(quote.prepared.input.max_total_work, remaining);
    assert_eq!(attempts(), before);
    let total = EXPANDED_FIXTURE_PRIOR_USED + reported + quote.prepared.work.total_work();
    assert_eq!(quote.resources().prepaid_work, total);
    assert_expanded_fixture_ledger(root, total, false);
    (quote, total)
}

#[test]
fn expanded_late_workload_custody_installs_on_prior_debit_root() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    for tokens in [4, 5] {
        let (root, attempt) = begin_expanded_late_workload_fixture(&budget);
        let (quote, total) = quote_expanded_late_workload_fixture(&budget, &root, attempt, RAW, tokens);
        let before = attempts();
        let raw_backing = quote.source.payload().raw().as_ptr();
        let installed = quote.construct().unwrap();
        assert_eq!(attempts(), before + 1);
        assert!(Arc::ptr_eq(installed.root(), &root));
        assert!(root.payload().configured.get().is_some());
        assert!(installed.request.is_none());
        let bound = installed.workload();
        assert_eq!(bound.batch, 1);
        assert_eq!(bound.max_input_tokens, tokens);
        assert_eq!(bound.max_new_tokens, 2);
        assert_eq!(installed.raw_configuration().as_ptr(), raw_backing);
        assert_eq!(installed.raw_configuration(), RAW);
        assert_eq!(installed.resources().prepaid_work, total);
        assert_expanded_fixture_ledger(&root, total, false); // construction was prepaid
        drop(installed);
        drop(root);
        assert_eq!(budget.budget().used_bytes(), baseline);
    }
}

#[test]
fn expanded_late_workload_custody_factory_failure_burns_without_refund() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let (root, attempt) = begin_expanded_late_workload_fixture(&budget);
    // The quote accepts this fixture; the real factory rejects its epsilon.
    let (quote, total) = quote_expanded_late_workload_fixture(&budget, &root, attempt, BAD_EPSILON, 4);
    let before = attempts();
    assert!(matches!(quote.construct(), Err(Error::Factory)));
    assert_eq!(attempts(), before + 1);
    assert!(root.payload().configured.get().is_none());
    assert_expanded_fixture_ledger(&root, total, true);
    assert_eq!(budget.budget().used_bytes(), baseline + root.charged_bytes());
    drop(root);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn expanded_late_workload_custody_quote_drop_burns_without_refund() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let (root, attempt) = begin_expanded_late_workload_fixture(&budget);
    let (quote, total) = quote_expanded_late_workload_fixture(&budget, &root, attempt, RAW, 4);
    let before = attempts();
    drop(quote);
    assert_eq!(attempts(), before);
    assert!(root.payload().configured.get().is_none());
    assert_expanded_fixture_ledger(&root, total, true);
    assert_eq!(budget.budget().used_bytes(), baseline + root.charged_bytes());
    drop(root);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn original_raw_counter_and_borrows_survive_four_to_five_and_parent_drop() {
    use std::ptr;

    const SPARE: usize = 73;
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let monitor = root.try_clone().unwrap();
    let baseline = root.budget().used_bytes();
    let capacity = RAW.len() + SPARE;
    let before = root.budget().used_bytes();
    let original = root
        .charge_external(capacity)
        .unwrap()
        .try_build(|counter| {
            assert!(ptr::eq(counter, root.budget()));
            // Admit backing and inline wrapper before the allocating factory.
            assert_eq!(
                counter.used_bytes(),
                before + capacity + size_of::<OwnedCharged<Vec<u8>>>()
            );
            let mut bytes_owner = Vec::with_capacity(capacity);
            bytes_owner.extend_from_slice(RAW);
            assert_eq!(bytes_owner.capacity(), capacity);
            Ok(bytes_owner)
        })
        .unwrap();
    let raw_pointer = original.payload().as_ptr();
    let raw_charge = original.charged_bytes();
    let source = imported_owned(&root, original);
    assert!(ptr::eq(source.budget(), source.payload().budget()));
    assert_eq!(source.payload().raw().as_ptr(), raw_pointer);
    assert_eq!(
        source.payload().raw_owner().payload().capacity(),
        RAW.len() + SPARE
    );
    assert_eq!(source.payload().raw_owner().charged_bytes(), raw_charge);
    let control = bootstrap_bytes(&source, limits()).unwrap();
    let quoted = quote(
        source,
        root.charge_external(control).unwrap(),
        workload(4),
        limits(),
    )
    .unwrap();
    // Observe independent held guards, not resource-reported owner totals.
    // Scalars only: no extra owners/references survive construction or drops.
    let source_charge = quoted.source.charged_bytes() + raw_charge;
    let root_charge = quoted.attempt.root.charged_bytes();
    let attempt_charge = quoted.attempt.controller.as_ref().unwrap().charged_bytes();
    let quote_charge = quoted.working.charged_bytes();
    let predicted_working = quoted.resources().working_charge_bytes;
    let predicted_peak = quoted.resources().original_owners_peak_bytes;
    assert_eq!(
        root.budget().used_bytes(),
        baseline + source_charge + root_charge + attempt_charge + quote_charge
    );
    assert_eq!(
        quoted.resources().original_owner_bytes,
        source_charge + root_charge + attempt_charge
    );
    let first = quoted.construct().unwrap();
    let working4 = first.inner.payload().configured.get().unwrap().charged_bytes();
    assert_eq!(predicted_working, working4);
    assert_eq!(predicted_peak, source_charge + root_charge + attempt_charge + working4);
    assert_eq!(
        first.resources().original_owner_bytes,
        source_charge + root_charge + attempt_charge
    );
    assert_eq!(first.resources().working_charge_bytes, working4);
    assert_eq!(first.resources().original_owners_peak_bytes, predicted_peak);
    assert_eq!(
        root.budget().used_bytes(),
        baseline + source_charge + root_charge + working4
    );
    assert_eq!(root.budget().used_bytes(), baseline + predicted_peak - attempt_charge);
    assert_eq!(
        (
            first.plan().prefill.query_sequence,
            first.plan().decode.query_sequence,
            first.plan().decode.maximum_key_sequence
        ),
        (4, 1, 5)
    );
    // Independent normal-model oracle is test-only, outside the named Budget;
    // it consumes original config bytes, never a serialized/reconstructed plan.
    assert_eq!(
        first.plan(),
        &pllm_models::lower_model_json_with_budget(RAW, workload(4), limits().expansion)
            .unwrap()
    );
    let borrowed_plan = first.plan();
    let borrowed_config = first.raw_configuration();
    let resident = root.budget().used_bytes();
    let control = first.lower_bootstrap_bytes(limits()).unwrap();
    assert_eq!(
        root.budget().used_bytes(),
        resident,
        "pure bootstrap must not reserve/drop owner bytes"
    );
    let second = first
        .lower(
            root.charge_external(control).unwrap(),
            workload(5),
            limits(),
        )
        .unwrap();
    assert_eq!(borrowed_plan.prefill.query_sequence, 4);
    assert_eq!(borrowed_config.as_ptr(), raw_pointer);
    assert_eq!(
        second.plan(),
        &pllm_models::lower_model_json_with_budget(RAW, workload(5), limits().expansion)
            .unwrap()
    );
    assert_eq!(
        (
            second.plan().prefill.query_sequence,
            second.plan().decode.query_sequence,
            second.plan().decode.maximum_key_sequence
        ),
        (5, 1, 6)
    );
    assert_eq!(second.workload(), workload(5));
    assert!(first.same_origin(&second));
    assert!(!first.same_plan(&second));
    assert!(ptr::eq(first.budget(), second.budget()));
    let root5 = second.inner.charged_bytes();
    let working5 = second.inner.payload().configured.get().unwrap().charged_bytes();
    // quote and public lower split the same primitive_attempt_control_bytes;
    // neither resizes that controller. Its captured actual charge applies here.
    let incoming5 = source_charge + root_charge + working4 + root5 + attempt_charge;
    assert_eq!(second.resources().original_owner_bytes, incoming5);
    assert_eq!(second.resources().working_charge_bytes, working5);
    assert_eq!(second.resources().original_owners_peak_bytes, incoming5 + working5);
    let resident = baseline + source_charge + root_charge + working4 + root5 + working5;
    assert_eq!(monitor.budget().used_bytes(), resident);
    assert_eq!(
        monitor.budget().used_bytes(),
        baseline + second.resources().original_owners_peak_bytes - attempt_charge
    );
    drop(first); // second retains the ORIGINAL plan/config root, not a copy.
    assert_eq!(monitor.budget().used_bytes(), resident);
    drop(root);
    assert_eq!(
        monitor.budget().used_bytes(),
        resident - size_of::<OwnedBudget>()
    );
    assert!(ptr::eq(second.budget(), monitor.budget()));
    assert_eq!(second.raw_configuration(), RAW);
    assert_eq!(second.raw_configuration().as_ptr(), raw_pointer);
    drop(second);
    assert_eq!(
        monitor.budget().used_bytes(),
        baseline - size_of::<OwnedBudget>()
    );
    // This is source-factory workload growth, NOT accepted token feedback.
}

fn attempts() -> usize {
    FACTORIES.with(|n| n.get())
}

// Regression fixtures for authenticated, untransformed registered output;
// not a universal proof.
#[derive(Default)]
struct AttributeCounts {
    values: usize,
    keys: usize,
    key_bytes: usize,
    string_bytes: usize,
    epsilons: usize,
    depth: usize,
}

fn count_registered_attributes(
    value: &serde_json::Value,
    epsilon: bool,
    depth: usize,
    e: usize,
) -> AttributeCounts {
    use serde_json::Value;
    assert!(depth <= 2);
    let mut count = AttributeCounts {
        values: 1,
        depth,
        ..AttributeCounts::default()
    };
    match value {
        Value::Array(_) => panic!("registered attributes must not contain arrays"),
        Value::Object(fields) => {
            if depth == 0 {
                assert!(fields.len() <= 9);
            }
            for (key, child) in fields {
                assert!(key.len() <= 32);
                count.keys += 1;
                count.key_bytes += key.len();
                let child = count_registered_attributes(child, key == "epsilon", depth + 1, e);
                count.values += child.values;
                count.keys += child.keys;
                count.key_bytes += child.key_bytes;
                count.string_bytes += child.string_bytes;
                count.epsilons += child.epsilons;
                count.depth = count.depth.max(child.depth);
            }
        }
        Value::String(text) => {
            assert!(text.len() <= if epsilon { e } else { 64 });
            count.string_bytes += text.len();
            count.epsilons += usize::from(epsilon);
        }
        _ => {}
    }
    count
}

fn registered_decoder_fixture(family: &str, layers: usize) -> serde_json::Value {
    let mut config: serde_json::Value = serde_json::from_slice(RAW).unwrap();
    config["model_type"] = serde_json::json!(family);
    config["num_hidden_layers"] = serde_json::json!(layers);
    config["tie_word_embeddings"] = serde_json::json!(layers == 1);
    config["attention_bias"] = serde_json::json!(false);
    if family == "qwen3" {
        config["rms_norm_eps"] = serde_json::json!("0.000001");
        config["head_dim"] = serde_json::json!(2);
        config["attention_dropout"] = serde_json::json!("0");
        config["use_cache"] = serde_json::json!(true);
        config["max_window_layers"] = serde_json::json!(layers);
    } else if family == "llama" {
        config.as_object_mut().unwrap().remove("rms_norm_eps");
        if layers == 2 {
            config["rope_scaling"] = serde_json::json!({
                "rope_type": "llama3", "factor": 8.0,
                "original_max_position_embeddings": 4,
                "low_freq_factor": 1.0, "high_freq_factor": 4.0
            });
        }
    }
    config
}

fn assert_registered_attribute_bounds(source: &OriginalSourcePlan, layers: usize) {
    let plan = source.plan();
    assert!(plan.transformations.is_empty());
    assert!(matches!(
        plan.model_family.as_str(),
        "qwen2" | "qwen3" | "llama"
    ));
    assert!((1..=2).contains(&layers)); // Small fixtures keep arithmetic bounded.
    let o_bound = 2 * (30 * layers + 6);
    let e = source.raw_configuration().len().max(1024);
    let mut total = AttributeCounts::default();
    let mut operations = 0;
    for graph in [&plan.prefill, &plan.decode] {
        assert!(!graph.operations.is_empty());
        let per_layer = if plan.model_family == "qwen3" {
            30
        } else {
            28
        };
        assert_eq!(graph.operations.len(), per_layer * layers + 6);
        let mut phase_epsilons = 0;
        let mut empty_attributes = 0;
        for operation in &graph.operations {
            assert!(operation.attributes.is_object());
            let count = count_registered_attributes(&operation.attributes, false, 0, e);
            assert!(count.values <= 15);
            assert!(count.keys <= 14);
            empty_attributes += usize::from(count.keys == 0);
            phase_epsilons += count.epsilons;
            total.values += count.values;
            total.keys += count.keys;
            total.key_bytes += count.key_bytes;
            total.string_bytes += count.string_bytes;
            total.epsilons += count.epsilons;
            operations += 1;
        }
        assert!(empty_attributes > 0);
        let norms_per_layer = if plan.model_family == "qwen3" {
            4
        } else {
            2
        };
        assert_eq!(phase_epsilons, norms_per_layer * layers + 1);
    }
    assert!(operations > 0 && operations <= o_bound);
    assert!(total.values <= 15 * o_bound);
    assert!(total.keys <= 14 * o_bound);
    assert!(total.key_bytes <= 448 * o_bound);
    assert!(total.string_bytes <= 896 * o_bound + (8 * layers + 2) * e);
    assert!(total.epsilons > 0 && total.epsilons <= 8 * layers + 2);
    assert!(total.values + total.keys <= 29 * o_bound);
}

#[test]
fn registered_output_attribute_bounds_and_scaled_rope() {
    for family in ["qwen2", "qwen3", "llama"] {
        for layers in [1, 2] {
            let config = registered_decoder_fixture(family, layers);
            let raw = serde_json::to_vec(&config).unwrap();
            let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let source = prepared(&root, &raw, 4, limits()).construct().unwrap();
            assert_registered_attribute_bounds(&source, layers);
            for graph in [&source.plan().prefill, &source.plan().decode] {
                let attributes = |id: &str| {
                    &graph
                        .operations
                        .iter()
                        .find(|op| op.id == id)
                        .unwrap()
                        .attributes
                };
                let head = attributes("output_head");
                assert_eq!(head["tied"], layers == 1);
                assert_eq!(
                    head["weight"],
                    if layers == 1 {
                        "model.embed_tokens.weight"
                    } else {
                        "lm_head.weight"
                    }
                );
                let bias = &attributes("layer.0.q_linear")["bias"];
                if family == "qwen2" {
                    assert_eq!(bias, "model.layers.0.self_attn.q_proj.bias");
                } else {
                    assert!(bias.is_null());
                }
                assert_eq!(
                    attributes("layer.0.input_norm")["epsilon"].as_str(),
                    Some(if family == "qwen2" {
                        "1e-6"
                    } else {
                        "0.000001"
                    })
                );
                for layer in 0..layers {
                    for suffix in ["rope_q", "rope_k"] {
                        let rope = attributes(&format!("layer.{layer}.{suffix}"));
                        if family == "llama" && layers == 2 {
                            let count = count_registered_attributes(
                                rope,
                                false,
                                0,
                                raw.len().max(1024),
                            );
                            assert_eq!(rope.as_object().unwrap().len(), 9);
                            assert_eq!((count.keys, count.values, count.depth), (14, 15, 2));
                            let scaling = &rope["frequency_scaling"];
                            assert_eq!(
                                scaling,
                                &serde_json::json!({
                                    "kind": "wavelength_transition", "factor": 8.0,
                                    "original_max_position_embeddings": 4,
                                    "low_freq_factor": 1.0, "high_freq_factor": 4.0
                                })
                            );
                            let fields = scaling.as_object().unwrap();
                            assert_eq!(fields.len(), 5);
                            assert!(fields.values().all(|v| !v.is_object() && !v.is_array()));
                        } else {
                            assert!(rope.get("frequency_scaling").is_none());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn long_epsilon_uses_configuration_derived_allowance() {
    // Trailing fractional zeroes preserve positive finite 1e-6, not an underflow
    // literal. Existing parsing/semantic validation remains unchanged.
    let epsilon = format!("0.000001{}", "0".repeat(1100));
    assert!(epsilon.len() > 1024);
    assert_eq!(epsilon.parse::<f64>().unwrap(), 0.000001);
    let mut config = registered_decoder_fixture("qwen3", 2);
    config["rms_norm_eps"] = serde_json::json!(epsilon);
    let raw = serde_json::to_vec(&config).unwrap();
    let mut policy = limits();
    policy.factory.max_string_bytes = epsilon.len(); // Only test-local metadata allowance.
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let source = prepared(&root, &raw, 4, policy).construct().unwrap();
    source.plan().validate().unwrap();
    assert!(raw.len() > epsilon.len());
    assert_registered_attribute_bounds(&source, 2);
    for graph in [&source.plan().prefill, &source.plan().decode] {
        let norms: Vec<_> = graph
            .operations
            .iter()
            .filter_map(|op| op.attributes.get("epsilon"))
            .collect();
        assert_eq!(norms.len(), 9);
        assert!(norms
            .iter()
            .all(|value| value.as_str() == Some(epsilon.as_str())));
    }
}

#[test]
fn nested_rotary_scalar_and_unsupported_mapping_refusals() {
    let mut config = registered_decoder_fixture("llama", 2);
    config["rope_scaling"]["factor"] = serde_json::json!({"nested": 8.0});
    let scaling = config["rope_scaling"].as_object().unwrap();
    assert_eq!(scaling.len(), 5);
    for key in [
        "rope_type",
        "factor",
        "original_max_position_embeddings",
        "low_freq_factor",
        "high_freq_factor",
    ] {
        assert!(scaling.contains_key(key));
    }
    // Five required fields pass source_descriptor's field gate; genuine factory
    // clones nested factor into descriptor before scalar validation refuses it.
    let raw = serde_json::to_vec(&config).unwrap();
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let pending = prepared(&root, &raw, 4, limits());
    let before = attempts();
    assert!(matches!(pending.construct(), Err(Error::Factory)));
    assert_eq!(attempts(), before + 1);

    config["model_type"] = serde_json::json!("not_a_registered_mapping");
    let raw = serde_json::to_vec(&config).unwrap();
    let source = imported(&root, &raw);
    let control = bootstrap_bytes(&source, limits()).unwrap();
    let before = attempts();
    assert!(matches!(
        quote(
            source,
            root.charge_external(control).unwrap(),
            workload(4),
            limits()
        ),
        Err(Error::Quote)
    ));
    assert_eq!(attempts(), before);
}

// Ordinary independent structural oracle. It never constructs a production
// Header or blesses a digest/parsed plan as source custody.
fn assert_actual_header(source: &OriginalSourcePlan) {
    fn json_counts(value: &serde_json::Value, totals: &mut [usize; 5]) {
        totals[4] += 1;
        match value {
            serde_json::Value::Array(values) => {
                totals[0] += 1;
                totals[1] += values.len();
                for value in values { json_counts(value, totals); }
            }
            serde_json::Value::Object(values) => {
                totals[0] += 1;
                totals[1] += values.len();
                for (key, value) in values {
                    totals[3] += key.len();
                    json_counts(value, totals);
                }
            }
            serde_json::Value::String(text) => totals[2] += text.len(),
            _ => {}
        }
    }
    let plan = source.plan();
    let header = source.header();
    let mut operations = 0;
    let mut states = 0;
    let mut inputs = 0;
    let mut dimensions = 0;
    let mut containers = 1;
    let mut text = plan.schema_version.len() + plan.model_family.len()
        + plan.adapter.len() + plan.config_digest.as_str().len();
    for method in &plan.transformations {
        text += method.component.len() + method.implementation.len() + method.method_id.len()
            + method.input_digest.as_str().len() + method.configuration_digest.as_str().len();
    }
    let mut json = [0; 5];
    for graph in [&plan.prefill, &plan.decode] {
        operations += graph.operations.len();
        states += graph.state_inputs.len() + graph.state_outputs.len();
        containers += 3;
        text += graph.output.len();
        for operation in &graph.operations {
            containers += 1;
            inputs += operation.inputs.len();
            dimensions += operation.output_shape.len();
            text += operation.id.len() + operation.inputs.iter().map(String::len).sum::<usize>();
            json_counts(&operation.attributes, &mut json);
        }
        for state in graph.state_inputs.iter().chain(&graph.state_outputs) {
            text += state.id.len();
            dimensions += state.shape.len();
        }
    }
    assert_eq!(header.graphs(), 2);
    assert_eq!(header.methods(), plan.transformations.len());
    assert_eq!(header.operations(), operations);
    assert_eq!(header.states(), states);
    assert_eq!(header.input_refs(), inputs);
    assert_eq!(header.dimensions(), dimensions);
    assert_eq!(header.containers(), containers + json[0]);
    assert_eq!(header.entries(), json[1]);
    assert_eq!(header.text_bytes(), text + json[2]);
    assert_eq!(header.key_bytes(), json[3]);
    assert_eq!(header.json_values(), json[4]);
}

#[test]
fn constructor_headers_retain_original_root_and_one_cumulative_ledger() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let first = prepared(&budget, RAW, 4, limits()).construct().unwrap();
    assert_actual_header(&first);
    let used = first.resources().prepaid_work;
    let second = first.lower(
        budget.charge_external(first.lower_bootstrap_bytes(limits()).unwrap()).unwrap(),
        workload(5), limits()).unwrap();
    assert_actual_header(&second);
    assert!(Arc::ptr_eq(first.root(), second.root()));
    assert!(!Arc::ptr_eq(&first.inner, &second.inner));
    assert!(second.inner.payload().ledger.is_none());
    assert_eq!(first.root().payload().ledger.as_ref().unwrap().lock().unwrap().used,
        second.resources().prepaid_work);
    assert!(second.resources().prepaid_work > used);
    assert!(std::ptr::eq(first.header(), &second.root().payload().header));
    assert!(!std::ptr::eq(first.header(), second.header()));
    let transition = OriginalSourcePlan::compiler_metadata_control_bytes().unwrap();
    let control = budget.charge_external(transition).unwrap();
    second.prepay_compiler_metadata(&control, 7).unwrap();
    first.prepay_compiler_metadata(&control, 5).unwrap();
    assert_eq!(second.root().payload().ledger.as_ref().unwrap().lock().unwrap().used,
        second.resources().prepaid_work + 12);
    // Retiring the public root handle cannot retire its original plan/header,
    // imported configuration, or the root's single genuine WorkLedger.
    drop(first);
    assert_eq!(second.raw_configuration(), RAW);
    let third = second.lower(
        budget.charge_external(second.lower_bootstrap_bytes(limits()).unwrap()).unwrap(),
        workload(6), limits()).unwrap();
    assert!(second.same_origin(&third));
    assert_actual_header(&third);
    assert!(third.resources().prepaid_work > second.resources().prepaid_work + 12);
    assert_eq!(third.root().payload().ledger.as_ref().unwrap().lock().unwrap().used,
        third.resources().prepaid_work);
}

#[test]
fn enlarged_context_wrapper_and_arc_layout_are_admitted_before_factory() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let quoted = prepared(&budget, RAW, 4, limits());
    let attempts = attempts();
    let required = working_payload(quoted.prepared).unwrap();
    assert_eq!(quoted.resources().required_working_payload, required);
    let (layout, offset) = Layout::new::<[AtomicUsize; 2]>()
        .extend(Layout::new::<OwnedCharged<Context>>()).unwrap();
    let arc = layout.pad_to_align().size() - size_of::<OwnedCharged<Context>>();
    assert!(offset >= size_of::<[AtomicUsize; 2]>());
    assert_eq!(arc_header_bytes::<OwnedCharged<Context>>().unwrap(), arc);
    assert_eq!(working_charge_bytes(required).unwrap(),
        required + size_of::<OwnedCharged<Configured>>());
    assert!(control_bytes().unwrap() >= size_of::<Context>()
        + size_of::<Result<Context, Error>>()
        + size_of::<Result<OwnedCharged<Context>, NativeError>>()
        + 3 * size_of::<(DecoderPlan, census::Header)>()
        + 6 * size_of::<Result<(DecoderPlan, census::Header), Error>>());
    assert_eq!(self::attempts(), attempts);
    let source = quoted.construct().unwrap();
    assert_eq!(source.inner.payload().configured.get().unwrap().charged_bytes(), source.resources().working_charge_bytes);
    assert_actual_header(&source);
}

#[test]
fn genuine_original_factory_root_and_growing_plan_match_independent_byte_oracle() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let first = prepared(&root, RAW, 4, limits()).construct().unwrap();
    let before = first.resources().prepaid_work;
    let original4 =
        pllm_models::lower_model_json_with_budget(RAW, workload(4), limits().expansion).unwrap();
    assert_eq!(first.plan(), &original4);
    assert_eq!(first.raw_configuration(), RAW);
    assert_eq!(first.plan().prefill.query_sequence, 4);
    let control = bootstrap_bytes(first.configuration(), limits()).unwrap();
    let second = first
        .lower(
            root.charge_external(control).unwrap(),
            workload(5),
            limits(),
        )
        .unwrap();
    let original5 =
        pllm_models::lower_model_json_with_budget(RAW, workload(5), limits().expansion).unwrap();
    assert_eq!(second.plan(), &original5);
    assert_eq!(second.plan().prefill.query_sequence, 5);
    assert!(first.same_origin(&second));
    assert!(!first.same_plan(&second));
    assert!(std::ptr::eq(first.budget(), second.budget()));
    assert!(second.resources().prepaid_work > before);
    // This is NOT four tokens plus accepted feedback. No request epoch,
    // executable import or TokenFeedback issuer was produced by this operation.
}

#[test]
fn foreign_equal_raw_digest_and_shapes_never_share_origin() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let first = prepared(&root, RAW, 4, limits()).construct().unwrap();
    let foreign = prepared(&root, RAW, 4, limits()).construct().unwrap();
    assert_eq!(first.plan(), foreign.plan());
    assert_eq!(first.plan().digest(), foreign.plan().digest());
    assert_eq!(first.raw_configuration(), foreign.raw_configuration());
    assert!(!first.same_origin(&foreign));
    assert!(!first.same_plan(&foreign));
}

#[test]
fn exact_and_one_short_work_are_checked_before_real_factory() {
    let probe = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let quoted = prepared(&probe, RAW, 4, limits());
    let total = quoted.resources().prepaid_work;
    assert!(total > 0);
    drop(quoted);
    let mut exact = limits();
    exact.max_work = total;
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let plan = prepared(&root, RAW, 4, exact).construct().unwrap();
    assert_eq!(plan.resources().prepaid_work, total);

    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let source = imported(&root, RAW);
    let bytes = bootstrap_bytes(&source, limits()).unwrap();
    let mut short = exact;
    short.max_work -= 1;
    let before = attempts();
    assert!(quote(
        source,
        root.charge_external(bytes).unwrap(),
        workload(4),
        short
    )
    .is_err());
    assert_eq!(attempts(), before);
}

#[test]
fn exact_and_one_short_actual_working_envelope_before_factory() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let quoted = prepared(&root, RAW, 4, limits());
    let required = quoted.resources().required_working_payload;
    drop(quoted);
    let mut exact = limits();
    exact.max_working_payload = required;
    let plan = prepared(&root, RAW, 4, exact).construct().unwrap();
    assert!(plan.resources().working_charge_bytes >= required);
    drop(plan);

    let source = imported(&root, RAW);
    let control = bootstrap_bytes(&source, exact).unwrap();
    let mut short = exact;
    short.max_working_payload -= 1;
    let before = attempts();
    assert!(quote(
        source,
        root.charge_external(control).unwrap(),
        workload(4),
        short
    )
    .is_err());
    assert_eq!(attempts(), before);
}

#[test]
fn current_work_and_source_siblings_cannot_reset_or_replay_construction_quota() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let first = prepared(&root, RAW, 4, limits()).construct().unwrap();
    let control = bootstrap_bytes(first.configuration(), limits()).unwrap();
    let second = first
        .lower(
            root.charge_external(control).unwrap(),
            workload(5),
            limits(),
        )
        .unwrap();
    let before = attempts();
    let mut exhausted = limits();
    exhausted.max_work = second.resources().prepaid_work;
    // Old prefix handle must see the later prefix's actual prepaid work.
    assert!(first
        .lower(
            root.charge_external(control).unwrap(),
            workload(5),
            exhausted
        )
        .is_err());
    assert_eq!(attempts(), before);
    assert!(matches!(
        second.lower(
            root.charge_external(control).unwrap(),
            workload(5),
            limits()
        ),
        Err(Error::Burned)
    ));
    assert_eq!(attempts(), before);
}

#[test]
fn foreign_counter_rejected_before_quotation_or_factory() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let source = imported(&root, RAW);
    let control = bootstrap_bytes(&source, limits()).unwrap();
    let before = attempts();
    assert!(matches!(
        quote(
            source,
            foreign.charge_external(control).unwrap(),
            workload(4),
            limits()
        ),
        Err(Error::Counter)
    ));
    assert_eq!(attempts(), before);
}

#[test]
fn original_factory_failure_issues_no_owner_and_burns_source_derivation() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = root.budget().used_bytes();
    let quoted = prepared(&root, BAD_EPSILON, 4, limits());
    let before = attempts();
    assert!(matches!(quoted.construct(), Err(Error::Factory)));
    assert_eq!(attempts(), before + 1);
    assert_eq!(root.budget().used_bytes(), baseline);

    let first = prepared(&root, RAW, 4, limits()).construct().unwrap();
    let control = bootstrap_bytes(first.configuration(), limits()).unwrap();
    let before = attempts();
    // Genuine original max_position_embeddings=8 rejects total positions 9.
    assert!(matches!(
        first.lower(
            root.charge_external(control).unwrap(),
            workload(7),
            limits()
        ),
        Err(Error::Factory)
    ));
    assert_eq!(attempts(), before + 1);
    assert!(matches!(
        first.lower(
            root.charge_external(control).unwrap(),
            workload(5),
            limits()
        ),
        Err(Error::Burned)
    ));
    assert_eq!(attempts(), before + 1);
}

#[test]
fn actual_owned_source_and_initial_plan_survive_root_handle_and_parent_plan_drop() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let monitor = root.try_clone().unwrap();
    let baseline = monitor.budget().used_bytes();
    let first = prepared(&root, RAW, 4, limits()).construct().unwrap();
    let control = bootstrap_bytes(first.configuration(), limits()).unwrap();
    let second = first
        .lower(
            root.charge_external(control).unwrap(),
            workload(5),
            limits(),
        )
        .unwrap();
    assert_eq!(Arc::strong_count(second.root()), 2);
    drop(first);
    drop(root);
    assert_eq!(Arc::strong_count(second.root()), 1);
    assert_eq!(second.raw_configuration(), RAW);
    assert_eq!(second.plan().prefill.query_sequence, 5);
    assert!(monitor.budget().used_bytes() > baseline);
    drop(second);
    assert_eq!(
        monitor.budget().used_bytes(),
        baseline - size_of::<OwnedBudget>()
    );
}

#[test]
fn cancellation_and_unwind_retire_payload_before_original_guards() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = root.budget().used_bytes();
    let pending = prepared(&root, RAW, 4, limits());
    let before = attempts();
    drop(pending);
    assert_eq!(attempts(), before);
    assert_eq!(root.budget().used_bytes(), baseline);

    let pending = prepared(&root, RAW, 4, limits());
    PANIC_FACTORY.with(|p| p.set(true));
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pending.construct()));
    assert!(failed.is_err());
    assert_eq!(attempts(), before + 1);
    assert_eq!(root.budget().used_bytes(), baseline);

    let first = prepared(&root, RAW, 4, limits()).construct().unwrap();
    let control = bootstrap_bytes(first.configuration(), limits()).unwrap();
    let charged = root.budget().used_bytes();
    let before = attempts();
    let working = root.charge_external(control).unwrap();
    PANIC_FACTORY.with(|p| p.set(true));
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        first.lower(working, workload(5), limits())
    }));
    assert!(failed.is_err());
    assert_eq!(attempts(), before + 1);
    assert_eq!(root.budget().used_bytes(), charged);
    assert!(matches!(
        first.lower(
            root.charge_external(control).unwrap(),
            workload(5),
            limits()
        ),
        Err(Error::Burned)
    ));
    assert_eq!(attempts(), before + 1);
    drop(first);
    assert_eq!(root.budget().used_bytes(), baseline);
}

#[test]
fn original_long_string_payload_is_not_a_cursor_work_allowance() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let suffix = br#", "ignored_training_metadata":""#;
    let bytes = RAW.len() - 1 + suffix.len() + 8192 + 2;
    let original = root
        .charge_external(bytes)
        .unwrap()
        .try_build(|_| {
            let mut raw = Vec::with_capacity(bytes);
            raw.extend_from_slice(&RAW[..RAW.len() - 1]);
            raw.extend_from_slice(suffix);
            raw.resize(raw.len() + 8192, b'x');
            raw.extend_from_slice(b"\"}");
            assert_eq!(raw.len(), bytes);
            assert_eq!(raw.capacity(), bytes);
            Ok(raw)
        })
        .unwrap();
    let source = imported_owned(&root, original);
    let value = source.payload();
    assert!(value.counts().decoded_string_bytes as u128 > value.resources().work.census);
    assert!(value.traversal_payload_bound().unwrap() > value.resources().work.census as usize);
    let mut policy = limits();
    policy.factory.max_string_bytes = 16384;
    let control = bootstrap_bytes(&source, policy).unwrap();
    let quoted = quote(
        source,
        root.charge_external(control).unwrap(),
        workload(4),
        policy,
    )
    .unwrap();
    let plan = quoted.construct().unwrap();
    let original = pllm_models::lower_model_json_with_budget(
        plan.raw_configuration(),
        workload(4),
        policy.expansion,
    )
    .unwrap();
    assert_eq!(plan.plan(), &original);
    assert!(plan.raw_configuration().len() > 8192);
}

#[test]
fn captured_workload_and_bootstrap_query_preserve_actual_factory_origin() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let first = prepared(&root, RAW, 4, limits()).construct().unwrap();
    assert_eq!(first.workload(), workload(4));
    let charged = root.budget().used_bytes();
    let before = attempts();
    let work = first
        .root()
        .payload()
        .ledger
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .used;
    let bytes = first.lower_bootstrap_bytes(limits()).unwrap();
    assert_eq!(root.budget().used_bytes(), charged);
    assert_eq!(attempts(), before);
    assert_eq!(
        first
            .root()
            .payload()
            .ledger
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .used,
        work
    );
    let next = DecoderWorkload {
        batch: 1,
        max_input_tokens: 5,
        max_new_tokens: 1,
    };
    let second = first
        .lower(root.charge_external(bytes).unwrap(), next, limits())
        .unwrap();
    assert_eq!(second.workload(), next);
    assert_eq!(first.workload(), workload(4));
    assert!(first.same_origin(&second));
    assert!(!first.same_plan(&second));
    assert_eq!(second.plan().prefill.query_sequence, 5);
    assert_eq!(attempts(), before + 1);
}

#[test]
fn bootstrap_uses_actual_remaining_shared_work_not_older_handle_summary() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let first = prepared(&root, RAW, 4, limits()).construct().unwrap();
    let bytes = first.lower_bootstrap_bytes(limits()).unwrap();
    let second = first
        .lower(root.charge_external(bytes).unwrap(), workload(5), limits())
        .unwrap();
    assert!(second.resources().prepaid_work > first.resources().prepaid_work);
    let mut exhausted = limits();
    exhausted.max_work = second.resources().prepaid_work;
    let before = attempts();
    assert!(matches!(
        first.lower_bootstrap_bytes(exhausted),
        Err(Error::Work)
    ));
    assert!(matches!(
        second.lower_bootstrap_bytes(exhausted),
        Err(Error::Work)
    ));
    assert_eq!(attempts(), before);
    assert!(
        first.lower_bootstrap_bytes(limits()).is_ok(),
        "pure failed query must not burn source"
    );
}

#[test]
fn returned_bootstrap_one_short_fails_before_original_factory_and_burns_transition() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let first = prepared(&root, RAW, 4, limits()).construct().unwrap();
    let bytes = first.lower_bootstrap_bytes(limits()).unwrap();
    let before = attempts();
    assert!(matches!(
        first.lower(
            root.charge_external(bytes - 1).unwrap(),
            workload(5),
            limits()
        ),
        Err(Error::Capacity)
    ));
    assert_eq!(attempts(), before);
    assert!(matches!(
        first.lower_bootstrap_bytes(limits()),
        Err(Error::Burned)
    ));
}

#[test]
fn primitive_attempt_control_quote_covers_owned_guard_arc_and_transition_moves() {
    type G<'a> = MutexGuard<'a, Ledger>;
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
        2 * size_of::<G<'_>>(),
        size_of::<LockResult<G<'_>>>(),
        size_of::<std::sync::PoisonError<G<'_>>>(),
        size_of::<Result<(), Error>>(),
        3 * size_of::<Result<u64, Error>>(),
        2 * size_of::<Option<u64>>(),
        4 * size_of::<u64>(),
        4 * size_of::<usize>(),
        2 * size_of::<Result<usize, Error>>(),
        2 * size_of::<Option<usize>>(),
        2 * size_of::<bool>(),
    ];
    let (layout, _) = Layout::new::<[AtomicUsize; 2]>()
        .extend(Layout::new::<OwnedCharged<Context>>()).unwrap();
    let header = layout.pad_to_align().size() - size_of::<OwnedCharged<Context>>();
    let expected = slots.iter().sum::<usize>() + std::mem::size_of_val(&slots)
        + std::mem::size_of_val(&slots.into_iter()) + header + 3 * size_of::<AttemptDebit>();
    let before = attempts();
    assert_eq!(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap(), expected);
    assert_eq!(attempts(), before);
}

#[test]
fn primitive_attempt_foreign_or_short_controller_never_enters_or_burns_siblings() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let first = prepared(&budget, RAW, 4, limits()).construct().unwrap();
    let sibling = first.lower(
        budget.charge_external(first.lower_bootstrap_bytes(limits()).unwrap()).unwrap(),
        workload(5), limits()).unwrap();
    let bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let before = attempts();
    let used = first.root().payload().ledger.as_ref().unwrap().lock().unwrap().used;
    let strong = Arc::strong_count(first.root());
    assert!(matches!(first.begin_primitive_attempt(
        foreign.charge_external(bytes).unwrap(), 0), Err(Error::Counter)));
    assert!(matches!(sibling.begin_primitive_attempt(
        budget.charge_external(bytes - 1).unwrap(), 0), Err(Error::Capacity)));
    assert_eq!(Arc::strong_count(first.root()), strong);
    assert_eq!(first.root().payload().ledger.as_ref().unwrap().lock().unwrap().used, used);
    assert_eq!(attempts(), before);
    assert!(first.lower_bootstrap_bytes(limits()).is_ok());
    assert!(sibling.lower_bootstrap_bytes(limits()).is_ok());
    let attempt = sibling.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0).unwrap();
    assert!(Arc::ptr_eq(&attempt.root, first.root()));
    assert!(!Arc::ptr_eq(&attempt.root, &sibling.inner));
    assert!(std::ptr::eq(attempt.controller.as_ref().unwrap().budget(), first.budget()));
    drop(attempt.commit().unwrap());
    let next = first.lower(
        budget.charge_external(first.lower_bootstrap_bytes(limits()).unwrap()).unwrap(),
        workload(6), limits()).unwrap();
    assert!(next.same_origin(&sibling));
    assert_eq!(attempts(), before + 1);
}

#[test]
fn primitive_attempt_debits_exact_visits_plus_one_and_keeps_original_controller() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let source = prepared(&budget, RAW, 4, limits()).construct().unwrap();
    let bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap() + 37;
    let controller = budget.charge_external(bytes).unwrap();
    let charged = controller.charged_bytes();
    let used_bytes = budget.budget().used_bytes();
    let before = attempts();
    let used = source.root().payload().ledger.as_ref().unwrap().lock().unwrap().used;
    let attempt = source.begin_primitive_attempt(controller, 7).unwrap();
    assert!(Arc::ptr_eq(&attempt.root, source.root()));
    // Caller work can acquire the mutex: begin does not retain a lock.
    let ledger = source.root().payload().ledger.as_ref().unwrap().try_lock().unwrap();
    assert_eq!(ledger.used, used + 8);
    assert!(!ledger.burned);
    drop(ledger);
    let controller = attempt.commit().unwrap();
    assert_eq!(controller.payload_bytes(), bytes);
    assert_eq!(controller.charged_bytes(), charged);
    assert!(std::ptr::eq(controller.budget(), source.budget()));
    assert_eq!(budget.budget().used_bytes(), used_bytes);
    drop(controller);
    // No fresh ledger across the publication/control gap; zero work costs one.
    let control = source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0)
        .unwrap().commit().unwrap();
    assert_eq!(source.root().payload().ledger.as_ref().unwrap().lock().unwrap().used, used + 9);
    assert_eq!(attempts(), before);
    drop(control);
    drop(source);
    // Extra source/attempt/control charges retire; live OwnedBudget control stays.
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn primitive_attempt_zero_work_cannot_renew_the_original_work_ceiling() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let source = prepared(&budget, RAW, 4, limits()).construct().unwrap();
    let used = source.root().payload().ledger.as_ref().unwrap().lock().unwrap().used;
    let metadata = budget.charge_external(OriginalSourcePlan::compiler_metadata_control_bytes().unwrap()).unwrap();
    source.prepay_compiler_metadata(&metadata, limits().max_work - used - 2).unwrap();
    let bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
    for _ in 0..2 {
        drop(source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0)
            .unwrap().commit().unwrap());
    }
    assert_eq!(source.root().payload().ledger.as_ref().unwrap().lock().unwrap().used, limits().max_work);
    let before = attempts();
    assert!(matches!(source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0), Err(Error::Work)));
    assert_eq!(source.lower_bootstrap_bytes(limits()), Err(Error::Burned));
    assert_eq!(attempts(), before);
}

#[test]
fn primitive_attempt_fee_overflow_cumulative_overflow_and_exhaustion_burn_before_factory() {
    for case in 0..3 {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let source = prepared(&budget, RAW, 4, limits()).construct().unwrap();
        let used = source.root().payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let visits = match case {
            0 => u64::MAX,
            1 => u64::MAX - 1,
            _ => limits().max_work - used,
        };
        let before = attempts();
        let bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
        assert!(matches!(source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), visits), Err(Error::Work)));
        assert_eq!(source.root().payload().ledger.as_ref().unwrap().lock().unwrap().used, used);
        assert_eq!(source.lower_bootstrap_bytes(limits()), Err(Error::Burned));
        assert!(matches!(source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0), Err(Error::Burned)));
        assert_eq!(attempts(), before);
    }
}

#[test]
fn primitive_attempt_abandonment_error_and_unwind_burn_original_root_through_sibling() {
    for case in 0..3 {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let source = prepared(&budget, RAW, 4, limits()).construct().unwrap();
        let sibling = source.lower(
            budget.charge_external(source.lower_bootstrap_bytes(limits()).unwrap()).unwrap(),
            workload(5), limits()).unwrap();
        let bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
        let before = attempts();
        let used = source.root().payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let controller = budget.charge_external(bytes).unwrap();
        match case {
            0 => drop(sibling.begin_primitive_attempt(controller, 3).unwrap()),
            1 => {
                let result: Result<(), Error> = (|| {
                    let _attempt = sibling.begin_primitive_attempt(controller, 3)?;
                    Err(Error::Factory) // Caller failure, not a numeric factory.
                })();
                assert_eq!(result, Err(Error::Factory));
            }
            _ => {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _attempt = sibling.begin_primitive_attempt(controller, 3).unwrap();
                    panic!("primitive caller unwind");
                }));
                assert!(result.is_err());
            }
        }
        assert_eq!(source.root().payload().ledger.as_ref().unwrap().lock().unwrap().used, used + 4);
        assert_eq!(source.lower_bootstrap_bytes(limits()), Err(Error::Burned));
        assert_eq!(sibling.lower_bootstrap_bytes(limits()), Err(Error::Burned));
        assert!(matches!(source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0), Err(Error::Burned)));
        assert_eq!(sibling.plan().prefill.query_sequence, 5);
        assert_eq!(attempts(), before);
    }
}

#[test]
fn primitive_attempt_commit_cannot_clear_independent_sibling_lowering_failure() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let source = prepared(&budget, RAW, 4, limits()).construct().unwrap();
    let sibling = source.lower(
        budget.charge_external(source.lower_bootstrap_bytes(limits()).unwrap()).unwrap(),
        workload(5), limits()).unwrap();
    let bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
    let pending = source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 2).unwrap();
    let short = sibling.lower_bootstrap_bytes(limits()).unwrap() - 1;
    let before = attempts();
    assert!(matches!(sibling.lower(budget.charge_external(short).unwrap(), workload(6), limits()), Err(Error::Capacity)));
    assert!(matches!(pending.commit(), Err(Error::Burned)));
    assert_eq!(source.lower_bootstrap_bytes(limits()), Err(Error::Burned));
    assert_eq!(sibling.lower_bootstrap_bytes(limits()), Err(Error::Burned));
    assert_eq!(attempts(), before);
}

#[test]
fn primitive_attempt_pending_sibling_failure_cannot_be_cleared_by_commit() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let source = prepared(&budget, RAW, 4, limits()).construct().unwrap();
    let bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
    let first = source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0).unwrap();
    let second = source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0).unwrap();
    drop(second);
    assert!(matches!(first.commit(), Err(Error::Burned)));
    assert_eq!(source.lower_bootstrap_bytes(limits()), Err(Error::Burned));
}

#[test]
fn primitive_attempt_retains_actual_original_backing_without_public_source_handles() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let source = prepared(&budget, RAW, 4, limits()).construct().unwrap();
    let sibling = source.lower(
        budget.charge_external(source.lower_bootstrap_bytes(limits()).unwrap()).unwrap(),
        workload(5), limits()).unwrap();
    let weak = Arc::downgrade(source.root());
    let bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
    let attempt = sibling.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0).unwrap();
    assert!(Arc::ptr_eq(&attempt.root, source.root()));
    drop(sibling);
    drop(source);
    assert_eq!(attempt.root.payload().plan.prefill.query_sequence, 4);
    match &attempt.root.payload().configuration {
        Configuration::Original(value) => {
            assert_eq!(value.payload().raw(), RAW);
            assert!(std::ptr::eq(value.budget(), attempt.controller.as_ref().unwrap().budget()));
        }
        Configuration::OriginalContext(_) => panic!("attempt retained derived context"),
    }
    assert_eq!(weak.strong_count(), 1);
    let controller = attempt.commit().unwrap();
    assert_eq!(weak.strong_count(), 0);
    assert_eq!(budget.budget().used_bytes(), baseline + controller.charged_bytes());
    drop(controller);
    // Extra source/attempt/control charges retire; live OwnedBudget control stays.
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn primitive_attempt_committed_control_and_immutable_plan_survive_later_failure() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let source = prepared(&budget, RAW, 4, limits()).construct().unwrap();
    let bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
    let attempt = source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0).unwrap();
    // Ordinary already-prepared immutable test output; NOT the future bridge or
    // an escaped output owner retaining source backing. No fallible prep follows.
    let output = [b'o', b'k'];
    let committed = attempt.commit().unwrap();
    drop(source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0).unwrap());
    assert_eq!(source.lower_bootstrap_bytes(limits()), Err(Error::Burned));
    assert_eq!(source.raw_configuration(), RAW);
    assert_eq!(source.plan().prefill.query_sequence, 4);
    assert_eq!(output, *b"ok");
    assert!(std::ptr::eq(committed.budget(), source.budget()));
    assert_eq!(committed.payload_bytes(), bytes);
    drop(source);
    assert_eq!(budget.budget().used_bytes(), baseline + committed.charged_bytes());
    assert_eq!(output, *b"ok");
    drop(committed);
    // Extra source/attempt/control charges retire; live OwnedBudget control stays.
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn primitive_attempt_poisoned_ledger_drop_never_panics_or_clears_burn() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let source = prepared(&budget, RAW, 4, limits()).construct().unwrap();
    let bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
    let attempt = source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0).unwrap();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ledger = source.root().payload().ledger.as_ref().unwrap().lock().unwrap();
        panic!("poison actual original ledger");
    })).is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(attempt))).is_ok());
    let poisoned = source.root().payload().ledger.as_ref().unwrap().lock().err().unwrap().into_inner();
    assert!(poisoned.burned);
    drop(poisoned);
    assert_eq!(source.lower_bootstrap_bytes(limits()), Err(Error::Burned));
    assert!(matches!(source.begin_primitive_attempt(budget.charge_external(bytes).unwrap(), 0), Err(Error::Burned)));
}

fn native_admission(budget: &OwnedBudget) -> SourceAdmission {
    SourceAdmission::new(budget.charge_external(SourceAdmission::root_control_bytes().unwrap()).unwrap(), workload(4)).unwrap()
}

fn decode_limits() -> crate::json_bytes_codec::Limits {
    crate::json_bytes_codec::Limits {
        max_source_bytes: BOOTSTRAP_CONFIG_BYTES, max_points: BOOTSTRAP_CONFIG_BYTES,
        max_work: 1_000_000, max_working_payload: 8 << 20,
    }
}

fn decode_raw(budget: &OwnedBudget, bytes: &[u8]) -> OwnedCharged<Vec<u8>> {
    budget.charge_external(bytes.len()).unwrap().try_build(|_| Ok(bytes.to_vec())).unwrap()
}

#[test]
fn native_reserved_decode_same_root_uncommitted_payment_drop_burn_and_committed_survival() {
    use crate::json_bytes_codec::reserved_codec_control_bytes;
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let mut admission = native_admission(&budget);
    let root = Arc::clone(&admission.root);
    let committed = begin_attempt(&root,
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 3)
        .unwrap().commit().unwrap();
    let retained = budget.budget().used_bytes();
    let phase = admission.reserve_bootstrap_phase(
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 7).unwrap();
    let before = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    assert_eq!(before, 4 + 8); // genuine earlier sibling + phase visits/fees
    let raw = decode_raw(&budget, b"a");
    let ptr = raw.payload().as_ptr();
    let q = phase.quote_decoding(raw,
        budget.charge_external(reserved_codec_control_bytes().unwrap()).unwrap(), decode_limits()).unwrap();
    assert_eq!(q.resources().prepaid_work, 131); // literal INCREMENT, no second fee
    assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, before + 131);
    let pending = q.construct().unwrap();
    assert!(root.payload().configured.get().is_none());
    assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, before + 131);
    assert!(!root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    assert_eq!(pending.payload().decoded().original_owner().payload().as_ptr(), ptr);
    assert!(std::ptr::eq(pending.budget(), root.budget()));
    drop(pending);
    assert_eq!(budget.budget().used_bytes(), retained);
    let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
    assert!(ledger.burned);
    assert_eq!(ledger.used, before + 131);
    drop(ledger);
    assert!(matches!(begin_attempt(&root,
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0), Err(Error::Burned)));
    assert!(committed.is_for(budget.budget()));
    assert_eq!(budget.budget().used_bytes(), retained);
    drop(admission);
    drop(committed);
    drop(root);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn native_reserved_decode_literal_cumulative_exact_and_one_short_preserve_paid_baseline() {
    use crate::json_bytes_codec::{self as codec, reserved_codec_control_bytes};
    for (bytes, increment) in [(&b""[..], 124u64), (&b"a"[..], 131), (&b"abc"[..], 145)] {
        for short in [false, true] {
            let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let mut admission = native_admission(&budget);
            let root = Arc::clone(&admission.root);
            let phase = admission.reserve_bootstrap_phase(
                budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 19).unwrap();
            let paid = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
            assert_eq!(paid, 20);
            let remaining = increment - u64::from(short);
            phase.attempt.debit(BOOTSTRAP_SOURCE_WORK - paid - remaining).unwrap();
            let before = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
            assert_eq!(before, BOOTSTRAP_SOURCE_WORK - remaining);
            let q = phase.quote_decoding(decode_raw(&budget, bytes),
                budget.charge_external(reserved_codec_control_bytes().unwrap()).unwrap(), decode_limits());
            if short {
                assert_eq!(q.err(), Some(codec::Error::Source(Error::Work)));
                let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
                assert!(ledger.burned);
                assert_eq!(ledger.used, before); // failed addition did not refund/change baseline
            } else {
                let q = q.unwrap();
                assert_eq!(q.resources().prepaid_work, increment);
                let pending = q.construct().unwrap();
                {
                    let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
                    assert_eq!(ledger.used, BOOTSTRAP_SOURCE_WORK);
                    assert!(!ledger.burned);
                }
                drop(pending);
                assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
            }
            assert!(root.payload().configured.get().is_none());
            assert!(matches!(begin_attempt(&root,
                budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0), Err(Error::Burned)));
        }
    }
}

#[test]
fn native_reserved_decode_quote_abandonment_and_foreign_refusals_burn_only_actual_root() {
    use crate::json_bytes_codec::{self as codec, reserved_codec_control_bytes};
    for mode in 0..4 {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut admission = native_admission(&budget);
        let other = native_admission(&foreign);
        let root = Arc::clone(&admission.root);
        let baseline = budget.budget().used_bytes();
        let phase = admission.reserve_bootstrap_phase(
            budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 5).unwrap();
        let raw = decode_raw(if mode == 1 { &foreign } else { &budget }, b"a");
        let working_budget = if mode == 2 { &foreign } else { &budget };
        let working = working_budget.charge_external(
            reserved_codec_control_bytes().unwrap() - usize::from(mode == 3)).unwrap();
        let result = phase.quote_decoding(raw, working, decode_limits());
        if mode == 0 { drop(result.unwrap()); }
        else { assert_eq!(result.err(), Some(if mode == 3 { codec::Error::Capacity } else { codec::Error::Counter })); }
        let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert!(ledger.burned);
        assert_eq!(ledger.used, if mode == 0 { 6 + 131 } else { 6 });
        drop(ledger);
        assert!(!other.root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
        assert_eq!(other.root.payload().ledger.as_ref().unwrap().lock().unwrap().used, 0);
        assert_eq!(budget.budget().used_bytes(), baseline);
        assert!(root.payload().configured.get().is_none());
    }
}

#[test]
fn native_reserved_decode_late_sibling_burn_cannot_be_cleared_by_construct() {
    use crate::json_bytes_codec::{self as codec, reserved_codec_control_bytes};
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut admission = native_admission(&budget);
    let root = Arc::clone(&admission.root);
    let baseline = budget.budget().used_bytes();
    let phase = admission.reserve_bootstrap_phase(
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap();
    let q = phase.quote_decoding(decode_raw(&budget, b"a"),
        budget.charge_external(reserved_codec_control_bytes().unwrap()).unwrap(), decode_limits()).unwrap();
    let sibling = begin_attempt(&root,
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap();
    drop(sibling);
    assert_eq!(q.construct().err(), Some(codec::Error::Source(Error::Burned)));
    assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    assert!(root.payload().configured.get().is_none());
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn native_reserved_decode_every_late_failure_burns_actual_root_retains_work_and_committed_control() {
    use crate::json_bytes_codec::{self as codec, ReplayRefusal, ReplayRefusalGuard};
    // 0 partial Resource; 1 partial panic; 2 factory panic; 3 malformed count;
    // 4 working growth; 5 pending inline admission; 6 injected Allocation.
    // Literal work: ab => 7*2+124 = 138; FF => 7*1+124 = 131.
    for mode in 0..7 {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let baseline = budget.budget().used_bytes();
        let mut admission = native_admission(&budget);
        let root = Arc::clone(&admission.root);
        let committed = begin_attempt(&root,
            budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 3)
            .unwrap().commit().unwrap();
        let committed_bytes = committed.charged_bytes();
        let retained = budget.budget().used_bytes();
        assert_eq!(retained, baseline + root.charged_bytes() + committed_bytes);
        let phase = admission.reserve_bootstrap_phase(
            budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 7).unwrap();
        let prior = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        assert_eq!(prior, 4 + 8);
        let bytes: &[u8] = if mode == 3 { &[0xff] } else { b"ab" };
        let q = phase.quote_decoding(decode_raw(&budget, bytes),
            budget.charge_external(codec::reserved_codec_control_bytes().unwrap()).unwrap(), decode_limits());
        if mode == 3 {
            assert_eq!(q.err(), Some(codec::Error::Decode(codec::DecodeError {
                kind: codec::DecodeFailure::InvalidStart, start: 0, end: 1, error_input_base: 0,
            })));
        } else {
            let q = q.unwrap();
            assert_eq!(q.resources().prepaid_work, 138);
            let ballast = if mode == 4 || mode == 5 {
                // Quote has control-floor working payload, two points => eight
                // growth bytes. Pending inline is its ACTUAL declared layout.
                let needed = if mode == 4 { 8 } else {
                    8 + size_of::<OwnedCharged<codec::PendingDecodedCustody>>()
                        - size_of::<OwnedExternalCharge>()
                };
                Some(budget.charge_external(MAX_ALLOCATION_BYTES - budget.budget().used_bytes()
                    - size_of::<OwnedExternalCharge>() - (needed - 1)).unwrap())
            } else { None };
            let hook = match mode {
                0 => Some(ReplayRefusalGuard::arm(ReplayRefusal::PartialResource)),
                1 => Some(ReplayRefusalGuard::arm(ReplayRefusal::PartialPanic)),
                2 => Some(ReplayRefusalGuard::arm(ReplayRefusal::FactoryPanic)),
                6 => Some(ReplayRefusalGuard::arm(ReplayRefusal::Allocation)),
                _ => None,
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| q.construct()));
            if mode == 1 || mode == 2 { assert!(result.is_err()); }
            else {
                assert_eq!(result.unwrap().err(), Some(codec::Error::Native(
                    if mode == 6 { NativeError::Allocation } else { NativeError::Resource })));
            }
            drop(hook); // thread-local flags restored after success/error/unwind
            drop(ballast);
        }
        let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert!(ledger.burned); // NOT SourceAdmission.reserved
        assert_eq!(ledger.used, prior + if mode == 3 { 131 } else { 138 });
        assert_eq!(ledger.limit, BOOTSTRAP_SOURCE_WORK);
        drop(ledger);
        assert!(root.payload().configured.get().is_none());
        assert_eq!(budget.budget().used_bytes(), retained);
        assert!(committed.is_for(budget.budget()));
        assert_eq!(committed.charged_bytes(), committed_bytes);
        assert!(matches!(begin_attempt(&root,
            budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0), Err(Error::Burned)));
        assert_eq!(budget.budget().used_bytes(), retained);
        drop(admission);
        drop(committed);
        drop(root);
        assert_eq!(budget.budget().used_bytes(), baseline);
    }
}

#[test]
fn native_reserved_decode_work_precedes_malformed_count_with_literal_paid_baseline() {
    use crate::json_bytes_codec::{self as codec, reserved_codec_control_bytes};
    for cumulative_short in [false, true] {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let baseline = budget.budget().used_bytes();
        let mut admission = native_admission(&budget);
        let root = Arc::clone(&admission.root);
        let committed = begin_attempt(&root,
            budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 3)
            .unwrap().commit().unwrap();
        let retained = budget.budget().used_bytes();
        let phase = admission.reserve_bootstrap_phase(
            budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 7).unwrap();
        assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, 12);
        let mut limits = decode_limits();
        if cumulative_short {
            phase.attempt.debit(BOOTSTRAP_SOURCE_WORK - 12 - 130).unwrap();
        } else {
            limits.max_work = 130; // local cap short of literal FF debit 131
        }
        let prior = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let result = phase.quote_decoding(decode_raw(&budget, &[0xff]),
            budget.charge_external(reserved_codec_control_bytes().unwrap()).unwrap(), limits);
        // InvalidStart would win if malformed count took precedence. This is
        // error-order coverage, not a detector counter or an inference from
        // replay factory counters; detection ordering also rests on source order.
        assert_eq!(result.err(), Some(if cumulative_short {
            codec::Error::Source(Error::Work)
        } else { codec::Error::Work }));
        let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert!(ledger.burned);
        assert_eq!(ledger.used, if cumulative_short { prior } else { prior + 131 });
        assert_eq!(ledger.limit, BOOTSTRAP_SOURCE_WORK);
        drop(ledger);
        assert!(root.payload().configured.get().is_none());
        assert!(committed.is_for(budget.budget()));
        assert_eq!(budget.budget().used_bytes(), retained);
        drop(admission);
        drop(committed);
        drop(root);
        assert_eq!(budget.budget().used_bytes(), baseline);
    }
}

#[test]
fn native_reserved_decode_distinct_backings_and_oversized_working_coverage_are_retained() {
    use crate::json_bytes_codec::{self as codec, reserved_codec_control_bytes};
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let mut admission = native_admission(&budget);
    let root = Arc::clone(&admission.root);
    let committed = begin_attempt(&root,
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 3)
        .unwrap().commit().unwrap();
    let retained = budget.budget().used_bytes();
    let phase = admission.reserve_bootstrap_phase(
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 7).unwrap();
    let bytes = [0xed, 0xa0, 0x80, 0xed, 0xb0, 0x80];
    let raw = budget.charge_external(37).unwrap().try_build(|_| {
        let mut raw = Vec::new();
        raw.try_reserve_exact(37).map_err(|_| NativeError::Allocation)?;
        if raw.capacity() != 37 { return Err(NativeError::Resource); }
        raw.extend_from_slice(&bytes);
        Ok(raw)
    }).unwrap();
    let raw_ptr = raw.payload().as_ptr();
    let raw_charge = raw.charged_bytes();
    let controls = reserved_codec_control_bytes().unwrap();
    let working = budget.charge_external(controls + 4096).unwrap();
    let working_charge = working.charged_bytes();
    let before_quote = budget.budget().used_bytes();
    let q = phase.quote_decoding(raw, working, decode_limits()).unwrap();
    assert_eq!(q.resources().prepaid_work, 166); // literal 7*6+124
    assert_eq!(q.resources().required_working_payload, controls + 8);
    assert_eq!(budget.budget().used_bytes(), before_quote); // no excess refund
    let inline = size_of::<OwnedCharged<codec::PendingDecodedCustody>>() - size_of::<OwnedExternalCharge>();
    assert_eq!(q.resources().working_charge_bytes, working_charge + inline);
    let pending = q.construct().unwrap();
    let decoded = pending.payload().decoded();
    assert_eq!(decoded.codepoints(), [0xd800, 0xdc00]);
    assert_eq!(decoded.original_owner().payload().as_ptr(), raw_ptr);
    assert_eq!(decoded.original_owner().payload().len(), 6);
    assert_eq!(decoded.original_owner().payload().capacity(), 37);
    assert_eq!(decoded.original_owner().payload().as_slice(), bytes);
    assert_eq!(decoded.original_owner().charged_bytes(), raw_charge);
    assert_ne!(decoded.codepoints().as_ptr().cast::<u8>(), raw_ptr);
    assert_eq!(decoded.resources().point_capacity_bytes, 8);
    assert_eq!(pending.charged_bytes(), working_charge + inline);
    assert_eq!(budget.budget().used_bytes(), before_quote + inline);
    assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, 12 + 166);
    assert!(!root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    drop(pending);
    assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, 12 + 166);
    assert_eq!(budget.budget().used_bytes(), retained);
    assert!(committed.is_for(budget.budget()));
    drop(admission);
    drop(committed);
    drop(root);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn native_point_bridge_terminal_entry_refusal_has_no_fictitious_payment() {
    use crate::json_bytes_codec::reserved_codec_control_bytes;
    // Retained policy-review regression: the now-approved bounded terminal
    // refusal has no fictional payment. ANY positive debit fails in these states.
    // Probe/breaker are genuine separately charged sibling attempts, not bridge
    // controllers, replacement authority, new ledgers or a configured shortcut.
    for already_burned in [true, false] {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let baseline = budget.budget().used_bytes();
        let mut admission = native_admission(&budget);
        let root = Arc::clone(&admission.root);
        let probe = begin_attempt(&root,
            budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap();
        let mut breaker = Some(begin_attempt(&root,
            budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap());
        let phase = admission.reserve_bootstrap_phase(
            budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap();
        let pending = phase.quote_decoding(decode_raw(&budget, b"null"),
            budget.charge_external(reserved_codec_control_bytes().unwrap()).unwrap(), decode_limits())
            .unwrap().construct().unwrap();
        assert_eq!(pending.payload().decoded().codepoints(), [110, 117, 108, 108]);
        let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        assert_eq!(used, 1 + 1 + 1 + 152); // codec literal 7*4+124, three real fees
        assert!(Arc::ptr_eq(&probe.root, &root));
        if already_burned {
            drop(breaker.take());
        } else {
            probe.debit(BOOTSTRAP_SOURCE_WORK - used).unwrap();
        }
        let before = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let bytes = budget.budget().used_bytes();
        assert_eq!(probe.debit(1), Err(if already_burned { Error::Burned } else { Error::Work }));
        {
            let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
            assert!(ledger.burned);
            assert_eq!(ledger.used, before); // no entry payment was made
            assert_eq!(ledger.limit, BOOTSTRAP_SOURCE_WORK);
        }
        assert_eq!(probe.debit(1), Err(Error::Burned));
        assert_eq!(budget.budget().used_bytes(), bytes); // actual custody retained
        assert_eq!(pending.payload().decoded().original_owner().payload().as_slice(), b"null");
        assert!(root.payload().configured.get().is_none());
        drop(pending);
        drop(breaker);
        drop(probe);
        assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
        assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, before);
        assert_eq!(budget.budget().used_bytes(), baseline + root.charged_bytes());
        drop(admission);
        drop(root);
        assert_eq!(budget.budget().used_bytes(), baseline);
    }
}

fn point_limits() -> crate::plan_input::json::PointLexicalLimits {
    use crate::plan_input::json::{PointLexicalLimits, PointWork};
    PointLexicalLimits { max_raw_capacity_bytes: 1 << 20, max_points: 1 << 20,
        max_nodes: 4096, max_depth: 64, max_string_points: 1 << 16,
        max_total_string_points: 1 << 18, max_number_points: 4096,
        max_payload_bytes: 8 << 20, max_work: 1_000_000,
        work: PointWork { quotation: 1_000_000, replay: 1_000_000, strings: 1_000_000,
            classify: 1_000_000, deduplicate: 1_000_000, cleanup: 1_000_000,
            transition: 1_000_000, total: 1_000_000 } }
}
fn point_pending(budget: &OwnedBudget, admission: &mut SourceAdmission, bytes: &[u8])
    -> OwnedCharged<crate::json_bytes_codec::PendingDecodedCustody> {
    let phase = admission.reserve_bootstrap_phase(
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap();
    phase.quote_decoding(decode_raw(budget, bytes),
        budget.charge_external(crate::json_bytes_codec::reserved_codec_control_bytes().unwrap()).unwrap(), decode_limits())
        .unwrap().construct().unwrap()
}

#[test]
fn native_point_entry_refusal_is_consuming_metadata_only_actual_root_burn() {
    use crate::plan_input::json::{quote_pending_lexical, point_lexical_control_bytes, point_test_counts, PointError};
    for mode in 0..6 {
        let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let baseline = b.budget().used_bytes();
        let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut admission = native_admission(&b);
        let root = Arc::clone(&admission.root);
        let probe = begin_attempt(&root,
            b.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap();
        let pending = point_pending(&b, &mut admission, b"null");
        let mut limits = point_limits();
        let controls = point_lexical_control_bytes().unwrap();
        let working = if mode == 0 { foreign.charge_external(controls).unwrap() }
            else { b.charge_external(controls - usize::from(mode == 1)).unwrap() };
        // Mode 2 burn is produced by a GENUINE sibling's abandonment.
        if mode == 2 {
            drop(begin_attempt(&root, b.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap());
        }
        if mode == 3 {
            let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
            probe.debit(BOOTSTRAP_SOURCE_WORK - used).unwrap();
        }
        if mode == 4 { limits.work.quotation = 238; } // literal null entry 239
        if mode == 5 { limits.max_raw_capacity_bytes = 0; }
        let paid = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let counts = point_test_counts();
        let result = quote_pending_lexical(pending, working, limits);
        let expected = match mode {
            0 => PointError::Input(crate::plan_input::Error::Counter),
            1 => PointError::Input(crate::plan_input::Error::Bootstrap),
            2 => PointError::Source(Error::Burned), 3 => PointError::Source(Error::Work),
            4 => PointError::Input(crate::plan_input::Error::WorkLimit),
            _ => PointError::Input(crate::plan_input::Error::SourceLimit),
        };
        assert_eq!(result.err(), Some(expected));
        assert_eq!(point_test_counts(), counts); // ZERO scan/factory delta
        let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert!(ledger.burned); assert_eq!(ledger.used, paid); drop(ledger);
        assert_eq!(probe.debit(0), Err(Error::Burned));
        assert!(root.payload().configured.get().is_none());
        drop(probe); drop(admission);
        assert_eq!(b.budget().used_bytes(), baseline + root.charged_bytes());
        drop(root); assert_eq!(b.budget().used_bytes(), baseline);
    }
}

#[test]
fn native_point_literal_entry_and_complete_work_exact_one_short_same_ledger() {
    use crate::plan_input::json::{quote_pending_lexical, point_lexical_control_bytes, point_test_counts, PointError};
    for remaining in [238, 239, 415, 416] {
        let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut admission = native_admission(&b);
        let root = Arc::clone(&admission.root);
        let probe = begin_attempt(&root, b.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap();
        let pending = point_pending(&b, &mut admission, b"null");
        let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        assert_eq!(used, 1 + 1 + 152); // probe fee, phase fee, unchanged decoder
        probe.debit(BOOTSTRAP_SOURCE_WORK - used - remaining).unwrap();
        let before = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let counts = point_test_counts();
        let q = quote_pending_lexical(pending, b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), point_limits());
        if remaining == 238 {
            assert_eq!(q.err(), Some(PointError::Source(Error::Work)));
            assert_eq!(point_test_counts(), counts);
            assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, before);
        } else {
            let q = q.unwrap();
            assert_eq!(q.resources().work.quotation, 239); // Q(4)=219 + E20
            assert_eq!(q.resources().work.replay, 144);
            assert_eq!(q.resources().work.strings, 10);
            assert_eq!(q.resources().work.classify, 1);
            assert_eq!(q.resources().work.deduplicate, 1);
            assert_eq!(q.resources().work.cleanup, 8);
            assert_eq!(q.resources().work.transition, 13);
            assert_eq!(q.resources().work.total, 416);
            assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, before + 239);
            if remaining == 239 { drop(q); }
            else {
                let output = q.construct();
                if remaining == 415 {
                    assert_eq!(output.err(), Some(PointError::Source(Error::Work)));
                    assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, before + 239);
                    assert_eq!(point_test_counts(), (counts.0 + 1, counts.1));
                } else {
                    let output = output.unwrap();
                    assert_eq!(output.payload().node(0).unwrap().point_range(), 0..4);
                    assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, before + 416);
                    assert!(root.payload().configured.get().is_none());
                    drop(output);
                }
            }
        }
        assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    }
    // An unrelated REAL sibling can burn an already funded quote. No second
    // scan/factory or future payment can reset that terminal root.
    let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut admission = native_admission(&b);
    let root = Arc::clone(&admission.root);
    let pending = point_pending(&b, &mut admission, b"null");
    let q = quote_pending_lexical(pending, b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), point_limits()).unwrap();
    drop(begin_attempt(&root, b.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap());
    let paid = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    let counters = point_test_counts();
    assert_eq!(q.construct().err(), Some(PointError::Source(Error::Burned)));
    assert_eq!(point_test_counts(), counters);
    assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, paid);
}

#[test]
fn native_point_custody_distinct_backings_excess_charge_and_fact_retirement() {
    use crate::plan_input::json::{quote_pending_lexical, point_lexical_control_bytes, point_test_retirement};
    let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = b.budget().used_bytes();
    let mut admission = native_admission(&b);
    let root = Arc::clone(&admission.root);
    let pending = point_pending(&b, &mut admission, b"\"\xf0\x9f\xa6\x80\"");
    let point_ptr = pending.payload().decoded().codepoints().as_ptr();
    let point_capacity = pending.payload().point_capacity();
    let raw_ptr = pending.payload().decoded().original_owner().payload().as_ptr();
    let raw_capacity = pending.payload().decoded().original_owner().payload().capacity();
    assert_ne!(point_ptr.cast::<u8>(), raw_ptr);
    let extra = point_lexical_control_bytes().unwrap() + 4096;
    let q = quote_pending_lexical(pending, b.charge_external(extra).unwrap(), point_limits()).unwrap();
    assert_eq!(q.resources().work.quotation, 221); // P3, Q201 + E20
    assert_eq!(q.resources().work.replay, 143); // scan7 + 2 + 134
    assert_eq!(q.resources().work.total, 397);
    assert_eq!(q.resources().working_charge_bytes, extra + size_of::<OwnedCharged<crate::plan_input::json::PointLexicalCustody>>());
    let output = q.construct().unwrap();
    assert_eq!(output.charged_bytes(), extra + size_of::<OwnedCharged<crate::plan_input::json::PointLexicalCustody>>());
    assert_eq!(output.payload().points().as_ptr(), point_ptr);
    assert_eq!(output.payload().decoded_owner().payload().point_capacity(), point_capacity);
    assert_eq!(output.payload().raw_owner().payload().as_ptr(), raw_ptr);
    assert_eq!(output.payload().raw_owner().payload().capacity(), raw_capacity);
    assert_eq!(output.payload().node(0).unwrap().point_range(), 0..3);
    assert_eq!(output.payload().node(0).unwrap().string_points(), Some([0x1f980].as_slice()));
    let live = b.budget().used_bytes();
    drop(output);
    assert_eq!(point_test_retirement(), Some((std::ptr::from_ref(b.budget()) as usize, live)));
    assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    drop(admission); drop(root);
    assert_eq!(b.budget().used_bytes(), baseline);
}

#[test]
fn native_point_refusal_partial_unwind_sibling_survival_and_paid_cleanup() {
    use crate::plan_input::json::{quote_pending_lexical, point_lexical_control_bytes,
        point_test_counts, point_test_retirement, PointRefusal, PointError};
    for mode in 0..9 {
        let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let baseline = b.budget().used_bytes();
        let mut admission = native_admission(&b);
        let root = Arc::clone(&admission.root);
        let committed = begin_attempt(&root, b.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 3).unwrap().commit().unwrap();
        let probe = begin_attempt(&root, b.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap();
        let held = b.budget().used_bytes();
        let pending = point_pending(&b, &mut admission, b"[\"a\",\"b\"]");
        assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, 4 + 1 + 1 + 187);
        let q = quote_pending_lexical(pending, b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), point_limits()).unwrap();
        assert_eq!(q.resources().work.quotation, 335);
        assert_eq!(q.resources().work.total, 564);
        let growth = q.resources().required_working_payload - point_lexical_control_bytes().unwrap();
        let inline = size_of::<OwnedCharged<crate::plan_input::json::PointLexicalCustody>>() - size_of::<OwnedExternalCharge>();
        let ballast = if mode == 4 || mode == 5 {
            let room = if mode == 4 { growth - 1 } else { growth + inline - 1 };
            Some(b.charge_external(MAX_ALLOCATION_BYTES - b.budget().used_bytes() - room - size_of::<OwnedExternalCharge>()).unwrap())
        } else { None };
        let counters = point_test_counts();
        let covered = b.budget().used_bytes() + growth + inline;
        let _hook = PointRefusal::arm(match mode { 0..=3 => mode + 1, 6 => 5, 7 => 6, 8 => 7, _ => 0 });
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| q.construct()));
        if mode == 2 || mode == 3 || mode == 7 { assert!(result.is_err()); }
        else {
            let error = result.unwrap().err().unwrap();
            assert_eq!(error, PointError::Input(if mode == 8 { crate::plan_input::Error::Factory }
                else { crate::plan_input::Error::Native(if mode == 0 { NativeError::Allocation } else { NativeError::Resource }) }));
        }
        if mode == 4 || mode == 5 { assert_eq!(point_test_counts(), counters); }
        if matches!(mode, 0 | 1 | 2 | 6 | 7) {
            assert_eq!(point_test_retirement(), Some((std::ptr::from_ref(b.budget()) as usize, covered)));
        }
        let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert!(ledger.burned); assert_eq!(ledger.used, 193 + 564); drop(ledger);
        assert_eq!(probe.debit(0), Err(Error::Burned));
        assert!(committed.is_for(b.budget()));
        drop(ballast); assert_eq!(b.budget().used_bytes(), held);
        drop(probe); drop(committed); drop(admission); drop(root);
        assert_eq!(b.budget().used_bytes(), baseline);
    }
}

#[test]
fn native_point_literal_strings_surrogates_encodings_numbers_and_duplicates() {
    use crate::plan_input::json::{quote_pending_lexical, point_lexical_control_bytes, PointError, LexicalNumberClass};
    for (raw, expected) in [
        (b"\"\\ud800\"".as_slice(), vec![0xd800]), (b"\"\\udc00\"".as_slice(), vec![0xdc00]),
        (b"\"\\ud800\\udc00\"".as_slice(), vec![0x10000]),
        (b"\"\\ud800\\ud800\\udc00\"".as_slice(), vec![0xd800, 0x10000]),
        (b"\"\\ud800X\"".as_slice(), vec![0xd800, 88]),
        (b"\"\\ud800\\u0041\"".as_slice(), vec![0xd800, 65]),
        (b"\"\\u0000\"".as_slice(), vec![0]),
        (b"\"\xed\xa0\x80\xed\xb0\x80\"".as_slice(), vec![0xd800, 0xdc00]),
        (b"\"\xf0\x9f\xa6\x80\"".as_slice(), vec![0x1f980]),
        (b"\xef\xbb\xbf\"A\"".as_slice(), vec![65]),
        (b"\xff\xfe\x22\x00\x41\x00\x22\x00".as_slice(), vec![65]),
        (b"\x00\x00\xfe\xff\x00\x00\x00\x22\x00\x00\x00\x41\x00\x00\x00\x22".as_slice(), vec![65]),
    ] {
        let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut admission = native_admission(&b);
        let root = Arc::clone(&admission.root);
        let pending = point_pending(&b, &mut admission, raw);
        let output = quote_pending_lexical(pending, b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), point_limits()).unwrap().construct().unwrap();
        assert_eq!(output.payload().node(0).unwrap().string_points(), Some(expected.as_slice()));
        assert!(root.payload().configured.get().is_none());
    }
    for raw in [b"{\"a\":0,\"\\u0061\":1}".as_slice(), b"{\"\\ud800\":0,\"\\uD800\":1}".as_slice()] {
        let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut admission = native_admission(&b);
        let root = Arc::clone(&admission.root);
        let pending = point_pending(&b, &mut admission, raw);
        let result = quote_pending_lexical(pending, b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), point_limits()).unwrap().construct();
        assert_eq!(result.err(), Some(PointError::Input(crate::plan_input::Error::DuplicateField)));
        assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    }
    // Canonically equivalent spellings are DISTINCT decoded point keys.
    {
        let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut admission = native_admission(&b);
        let pending = point_pending(&b, &mut admission, b"{\"\\u00e9\":0,\"e\\u0301\":1}");
        let output = quote_pending_lexical(pending, b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), point_limits()).unwrap().construct().unwrap();
        assert_eq!(output.payload().node(0).unwrap().immediate_child_count(), 2);
    }
    let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut admission = native_admission(&b);
    let pending = point_pending(&b, &mut admission, b"[-0,1E+09,0.0]");
    let output = quote_pending_lexical(pending, b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), point_limits()).unwrap().construct().unwrap();
    assert_eq!(output.payload().node(0).unwrap().point_range(), 0..14);
    assert_eq!(output.payload().node(0).unwrap().subtree_end(), 4);
    assert_eq!(output.payload().node(0).unwrap().immediate_child_count(), 3);
    for (index, range, spelling, class) in [(1, 1..3, vec![45,48], LexicalNumberClass::Integer),
        (2, 4..9, vec![49,69,43,48,57], LexicalNumberClass::Float), (3, 10..13, vec![48,46,48], LexicalNumberClass::Float)] {
        let node = output.payload().node(index).unwrap();
        assert_eq!(node.point_range(), range);
        assert_eq!(node.number_points(), Some((spelling.as_slice(), class)));
    }
}

#[test]
fn native_point_empty_malformed_lookahead_nested_closing_and_depth_boundaries() {
    use crate::plan_input::json::{quote_pending_lexical, point_lexical_control_bytes, PointError};
    for raw in [b"".as_slice(), b"\xef\xbb\xbf".as_slice(), b"\xef\xbb\xbf\xef\xbb\xbfnull".as_slice(),
        b"\"\\ud800".as_slice(), b"\"\\ud800\\u".as_slice(), b"\"\\ud800\\u00".as_slice()] {
        let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut admission = native_admission(&b);
        let root = Arc::clone(&admission.root);
        let pending = point_pending(&b, &mut admission, raw);
        let empty = pending.payload().decoded().codepoints().is_empty();
        let paid = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let q = quote_pending_lexical(pending, b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), point_limits());
        assert_eq!(q.err(), Some(PointError::Input(crate::plan_input::Error::Syntax)));
        if empty { assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, paid + 167); }
        assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    }
    for cap in [155, 154] {
        let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut admission = native_admission(&b);
        let pending = point_pending(&b, &mut admission, b"[[]]");
        let mut limits = point_limits(); limits.work.replay = cap;
        let q = quote_pending_lexical(pending, b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), limits);
        if cap == 154 { assert_eq!(q.err(), Some(PointError::Input(crate::plan_input::Error::WorkLimit))); }
        else {
            let q = q.unwrap(); assert_eq!(q.resources().work.replay, 155);
            assert_eq!(q.resources().work.quotation, 239); assert_eq!(q.resources().work.total, 435);
            let output = q.construct().unwrap();
            assert_eq!(output.payload().node(0).unwrap().point_range(), 0..4);
            assert_eq!(output.payload().node(1).unwrap().point_range(), 1..3);
        }
    }
    for containers in [65, 66] {
        let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut admission = native_admission(&b);
        let mut raw = vec![b'['; containers]; raw.extend(vec![b']'; containers]);
        let pending = point_pending(&b, &mut admission, &raw);
        let q = quote_pending_lexical(pending, b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), point_limits());
        if containers == 65 { assert!(q.unwrap().construct().is_ok()); }
        else { assert_eq!(q.err(), Some(PointError::Input(crate::plan_input::Error::DepthLimit))); }
    }
}

#[test]
fn native_point_isolated_local_string_classify_dedup_exact_and_short_paid_meters() {
    use crate::plan_input::json::{quote_pending_lexical, point_lexical_control_bytes,
        point_test_counts, PointError, PointPass, PointPassLimit};
    // Independent literals, not point_work():
    // "a": P3 S1 D1 => 1 slot + 1 dispatch + 2 partial + 3 reads + 1 write + 2 = 10.
    // [12]: two span dispatches + two integer spelling reads = 4.
    // {"a":0,"b":1}: S5 + 2E=4 + ONE comparison*(L1+3)=4 => actual 13;
    // its separately paid m^2 dedup bound remains 5 + 4*4 + 4 = 25.
    for (pass, raw, exact, prior, quotation, funded, total) in [
        (PointPass::Strings, b"\"a\"".as_slice(), 10u128, 146u64, 221u128, 10u128, 397u64),
        (PointPass::Classify, b"[12]".as_slice(), 4, 153, 239, 4, 440),
        (PointPass::Deduplicate, b"{\"a\":0,\"b\":1}".as_slice(), 13, 216, 413, 25, 710),
    ] {
        for short in [false, true] {
            let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let baseline = b.budget().used_bytes();
            let mut admission = native_admission(&b);
            let root = Arc::clone(&admission.root);
            let pending = point_pending(&b, &mut admission, raw);
            assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, prior);
            let counts = point_test_counts();
            let q = quote_pending_lexical(pending,
                b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), point_limits()).unwrap();
            assert_eq!(q.resources().work.quotation, quotation);
            assert_eq!(q.resources().work.total, u128::from(total));
            assert_eq!(match pass { PointPass::Strings => q.resources().work.strings,
                PointPass::Classify => q.resources().work.classify,
                PointPass::Deduplicate => q.resources().work.deduplicate }, funded);
            assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, prior + quotation as u64);
            let _scope = PointPassLimit::arm(pass, exact - u128::from(short));
            let result = q.construct();
            if short { assert_eq!(result.err(), Some(PointError::Input(crate::plan_input::Error::WorkLimit))); }
            else { drop(result.unwrap()); }
            // These are LATE local paid-meter failures, not preflight refusals:
            // replay and factory legitimately occurred. FULL bound stayed paid,
            // including dedup's unused m^2 comparison allowance; no root override.
            assert_eq!(point_test_counts(), (counts.0 + 2, counts.1 + 1));
            let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
            assert!(ledger.burned); assert_eq!(ledger.used, prior + total); drop(ledger);
            assert!(root.payload().configured.get().is_none());
            drop(admission); drop(root);
            assert_eq!(b.budget().used_bytes(), baseline);
        }
    }
}

#[test]
fn native_point_isolated_cleanup_and_construct_transition_admission_caps() {
    use crate::plan_input::json::{quote_pending_lexical, point_lexical_control_bytes,
        point_test_counts, point_test_retirement, PointError};
    // Cleanup null: 1 string slot + 1 span + six control retirements = 8.
    // Construct: C01..C12 plus explicit C13 size+alignment group = 13.
    // These test REAL admission caps, NOT a fabricated failable Drop meter or
    // a measurement of compiled closure layout/CPU operations.
    for cleanup in [true, false] {
        for short in [false, true] {
            let b = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let baseline = b.budget().used_bytes();
            let mut admission = native_admission(&b);
            let root = Arc::clone(&admission.root);
            let pending = point_pending(&b, &mut admission, b"null");
            assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, 153);
            let mut limits = point_limits();
            if cleanup { limits.work.cleanup = 8 - u128::from(short); }
            else { limits.work.transition = 13 - u128::from(short); }
            let counts = point_test_counts();
            let q = quote_pending_lexical(pending,
                b.charge_external(point_lexical_control_bytes().unwrap()).unwrap(), limits);
            if short {
                assert_eq!(q.err(), Some(PointError::Input(crate::plan_input::Error::WorkLimit)));
                assert_eq!(point_test_counts(), (counts.0 + 1, counts.1));
                assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, 153 + 239);
            } else {
                let q = q.unwrap();
                assert_eq!(q.resources().work.cleanup, 8);
                assert_eq!(q.resources().work.transition, 13);
                assert_eq!(q.resources().work.total, 416);
                let output = q.construct().unwrap();
                let covering = b.budget().used_bytes();
                assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, 153 + 416);
                drop(output);
                assert_eq!(point_test_retirement(), Some((std::ptr::from_ref(b.budget()) as usize, covering)));
                assert_eq!(point_test_counts(), (counts.0 + 2, counts.1 + 1));
            }
            assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
            drop(admission); drop(root);
            assert_eq!(b.budget().used_bytes(), baseline);
        }
    }
}

fn native_prepared(
    budget: &OwnedBudget, admission: &mut SourceAdmission, raw: &[u8], visits: u64,
) -> PrivatePreparedConfiguration {
    let phase = admission.reserve_bootstrap_phase(
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), visits,
    ).unwrap();
    let raw = budget.charge_external(raw.len()).unwrap().try_build(|_| Ok(raw.to_vec())).unwrap();
    phase.prepare_configuration(raw, budget.charge_external(json::bootstrap_bytes().unwrap()).unwrap()).unwrap()
}

fn early_request_test_limits() -> Limits {
    Limits { max_working_payload: MAX_ALLOCATION_BYTES, ..limits() }
}

fn early_request_entries() -> (usize, usize) {
    (EARLY_REQUEST_QUERY_ENTRIES.with(|n| n.get()), EARLY_REQUEST_BODY_ENTRIES.with(|n| n.get()))
}

fn early_request_independent_model_work(prepared: &PrivatePreparedConfiguration, limits: Limits) -> u64 {
    // Independent request query, not resources().prepaid_work or prepare_mode.
    // Test oracle has no production funding/authority role.
    let input = input_limits(&prepared.source, limits, limits.max_work).unwrap();
    let mut frames = [const { NativeFrame::empty() }; 17];
    let (_, work, request) = source_work::quote_request(prepared.source.payload().value(),
        workload(4), limits.expansion, limits.factory, input, &mut frames, request_limits()).unwrap();
    work.total_work().checked_add(request.additional_work).unwrap()
}

fn early_request_native_parts(budget: &OwnedBudget, raw: &[u8]) -> (
    SourceAdmission, PrivatePreparedConfiguration, OwnedExternalCharge, EarlyRequestCover,
) {
    let mut admission = native_admission(budget);
    let prepared = native_prepared(budget, &mut admission, raw, 37);
    prepared.prepay_policy(13).unwrap();
    let limits = early_request_test_limits();
    let request = request_limits();
    let bytes = admission.request_bootstrap_bytes(&prepared, limits, request).unwrap();
    let mut working = budget.charge_external(bytes).unwrap();
    let cover = admission.reserve_request_cover(&prepared, &mut working).unwrap();
    (admission, prepared, working, cover)
}

// Borrow only: observer contributes NO OwnedBudget/Arc handle or byte charge.
struct EarlyRequestObservation<'b> { budget: &'b Budget }
impl<'b> EarlyRequestObservation<'b> {
    fn arm(budget: &'b Budget) -> Self {
        EARLY_REQUEST_OBSERVATIONS.with(|out| out.borrow_mut().clear());
        EARLY_REQUEST_COVER_LIVE.with(|live| assert!(!live.replace(true)));
        Self { budget }
    }
    fn sample(&self, stage: u8) { early_request_observe(stage, self.budget); }
    fn take(&self) -> Vec<(u8, usize, usize, bool)> {
        EARLY_REQUEST_OBSERVATIONS.with(|out| std::mem::take(&mut *out.borrow_mut()))
    }
}
impl Drop for EarlyRequestObservation<'_> {
    fn drop(&mut self) { EARLY_REQUEST_COVER_LIVE.with(|live| live.set(false)); }
}
struct EarlyRequestUnwindObservation<'b>(&'b Budget);
impl Drop for EarlyRequestUnwindObservation<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() { early_request_observe(4, self.0); }
    }
}

#[test]
fn early_request_cover_split_exact_and_one_short_preserves_aggregate_and_parent_metadata() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for short in [false, true] {
        let mut admission = native_admission(&budget);
        let prepared = native_prepared(&budget, &mut admission, RAW, 37);
        let mut working = budget.charge_external(EARLY_COVER_CHARGED_BYTES - usize::from(short)).unwrap();
        let parent = (working.payload_bytes(), working.charged_bytes());
        let aggregate = budget.budget().used_bytes();
        let used = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let before = attempts();
        {
            let result = admission.reserve_request_cover(&prepared, &mut working);
            assert_eq!(admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used + COVER_RESERVE_WORK);
            assert_eq!(budget.budget().used_bytes(), aggregate);
            if short {
                assert!(matches!(result, Err(Error::Native(NativeError::Resource))));
                assert_eq!((working.payload_bytes(), working.charged_bytes()), parent);
            } else {
                let cover = result.unwrap();
                assert!(cover.charge.is_for(budget.budget()));
                assert_eq!(cover.charge.payload_bytes(), EARLY_COVER_BYTES);
                assert_eq!(cover.charge.charged_bytes(), EARLY_COVER_BYTES + size_of::<OwnedExternalCharge>());
                assert_eq!(working.payload_bytes(), 0);
                assert_eq!(working.charged_bytes(), size_of::<OwnedExternalCharge>());
                assert_eq!(parent.0 - working.payload_bytes(), cover.charge.charged_bytes());
                assert_eq!(parent.1 - working.charged_bytes(), cover.charge.charged_bytes());
                drop(cover);
                assert_eq!(budget.budget().used_bytes(), aggregate - EARLY_COVER_CHARGED_BYTES);
            }
        }
        assert_eq!(prepared.configuration().payload().raw(), RAW);
        assert!(!admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
        assert_eq!(attempts(), before);
    }
    // Full query splitting leaves exactly the original bootstrap+request child.
    let mut admission = native_admission(&budget);
    let prepared = native_prepared(&budget, &mut admission, RAW, 37);
    let bytes = admission.request_bootstrap_bytes(&prepared, early_request_test_limits(), request_limits()).unwrap();
    let mut working = budget.charge_external(bytes).unwrap();
    let aggregate = budget.budget().used_bytes();
    let cover = admission.reserve_request_cover(&prepared, &mut working).unwrap();
    assert_eq!(budget.budget().used_bytes(), aggregate);
    assert_eq!(working.payload_bytes(), prepared.bootstrap_bytes(early_request_test_limits()).unwrap()
        + request_limits().control_bytes + size_of::<OwnedExternalCharge>());
    assert_eq!(working.charged_bytes() + cover.charge.charged_bytes(), bytes + size_of::<OwnedExternalCharge>());
}

#[test]
fn early_request_cover_reservation_exact_work_and_one_short_precede_split() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for short in [false, true] {
        let mut admission = native_admission(&budget);
        let prepared = native_prepared(&budget, &mut admission, RAW, 37);
        let mut working = budget.charge_external(EARLY_COVER_CHARGED_BYTES).unwrap();
        let parent = working.charged_bytes();
        let used = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().limit = used + COVER_RESERVE_WORK - u64::from(short);
        let before = EARLY_REQUEST_RESERVE_ENTRIES.with(|n| n.get());
        let result = admission.reserve_request_cover(&prepared, &mut working);
        let ledger = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap();
        if short {
            assert!(matches!(result, Err(Error::Work)));
            assert_eq!(ledger.used, used);
            assert!(ledger.burned);
            assert_eq!(working.charged_bytes(), parent);
        } else {
            let cover = result.unwrap();
            assert_eq!(ledger.used, used + COVER_RESERVE_WORK);
            assert!(!ledger.burned);
            assert_eq!(parent - working.charged_bytes(), cover.charge.charged_bytes());
        }
        assert_eq!(EARLY_REQUEST_RESERVE_ENTRIES.with(|n| n.get()), before + usize::from(!short));
    }
}

#[test]
fn early_request_reserve_wrong_root_and_foreign_counter_do_not_consume_prepared() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut first = native_admission(&budget);
    let second = native_admission(&budget);
    let prepared = native_prepared(&budget, &mut first, RAW, 37);
    let mut working = budget.charge_external(EARLY_COVER_CHARGED_BYTES).unwrap();
    let used = first.root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    assert!(matches!(second.reserve_request_cover(&prepared, &mut working), Err(Error::Counter)));
    assert_eq!(first.root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used);
    let mut wrong = foreign.charge_external(EARLY_COVER_CHARGED_BYTES).unwrap();
    let before = (wrong.charged_bytes(), foreign.budget().used_bytes());
    assert!(matches!(first.reserve_request_cover(&prepared, &mut wrong), Err(Error::Counter)));
    assert_eq!((wrong.charged_bytes(), foreign.budget().used_bytes()), before);
    assert_eq!(first.root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used + COVER_RESERVE_WORK);
    assert_eq!(prepared.configuration().payload().raw(), RAW);
    let cover = first.reserve_request_cover(&prepared, &mut working).unwrap();
    assert_eq!(first.root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used + 2 * COVER_RESERVE_WORK);
    drop(cover);
    assert!(!first.root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
}

#[test]
fn early_request_failure_time_cover_survives_storage_drop_install_refusal_and_outer_forwarding() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    for preinstall in [false, true] {
        let (admission, prepared, working, mut cover) = early_request_native_parts(&budget,
            if preinstall { RAW } else { BAD_EPSILON });
        let root = Arc::clone(&admission.root);
        let model_work = early_request_independent_model_work(&prepared, early_request_test_limits());
        let cover_bytes = cover.charge.charged_bytes();
        let attempt_bytes = prepared.attempt.controller.as_ref().unwrap().charged_bytes();
        let grant_bytes = request_limits().control_bytes + size_of::<OwnedExternalCharge>();
        let hook = if preinstall {
            Some(PreinstallSiblingBurnGuard::arm(begin_attempt(&root, budget.charge_external(
                OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap()))
        } else { None };
        let entry_used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let observer = EarlyRequestObservation::arm(budget.budget());
        {
            let result = admission.configure_request(prepared, working, early_request_test_limits(), request_limits(), &mut cover)
                .map_err(|error| { observer.sample(5); error });
            assert!(if preinstall { matches!(result, Err(Error::Burned)) } else { matches!(result, Err(Error::Factory)) });
            assert!(root.payload().configured.get().is_none());
            assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, entry_used + BODY_WORK + model_work);
            let observations = observer.take();
            assert_eq!(observations.len(), 3);
            assert_eq!(observations[0], (if preinstall { 2 } else { 1 },
                std::ptr::from_ref(budget.budget()) as usize,
                baseline + root.charged_bytes() + cover_bytes + attempt_bytes + grant_bytes, true));
            for (record, stage) in observations[1..].iter().zip([3, 5]) {
                assert_eq!(*record, (stage, std::ptr::from_ref(budget.budget()) as usize,
                    baseline + root.charged_bytes() + cover_bytes, true));
            }
            // The storage has disappeared; outer error Result is STILL live.
            assert_eq!(budget.budget().used_bytes(), baseline + root.charged_bytes() + cover_bytes);
            drop(result);
        }
        assert!(cover.charge.is_for(budget.budget()));
        let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
        if preinstall { PREINSTALL_SIBLING_BURN.with(|slot| assert!(slot.borrow().is_none())); }
        drop(hook);
        drop(observer);
        drop(cover);
        assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used);
        assert_eq!(budget.budget().used_bytes(), baseline + root.charged_bytes());
        drop(root);
        assert_eq!(budget.budget().used_bytes(), baseline);
    }
}

#[test]
fn early_request_unwind_observes_external_cover_before_caught_result_retires() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let (admission, prepared, working, mut cover) = early_request_native_parts(&budget, RAW);
    let root = Arc::clone(&admission.root);
    let model = early_request_independent_model_work(&prepared, early_request_test_limits());
    let entry_used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    let observer = EarlyRequestObservation::arm(budget.budget());
    PANIC_FACTORY.with(|flag| flag.set(true));
    {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _outer_frame = EarlyRequestUnwindObservation(budget.budget());
            admission.configure_request(prepared, working, early_request_test_limits(), request_limits(), &mut cover)
        }));
        assert!(caught.is_err());
        observer.sample(6);
        assert_eq!(observer.take(), vec![
            (4, std::ptr::from_ref(budget.budget()) as usize, baseline + root.charged_bytes() + cover.charge.charged_bytes(), true),
            (6, std::ptr::from_ref(budget.budget()) as usize, baseline + root.charged_bytes() + cover.charge.charged_bytes(), true),
        ]);
        assert!(root.payload().configured.get().is_none());
        assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, entry_used + BODY_WORK + model);
        drop(caught); // cover was NOT moved into catch_unwind or configure.
    }
    drop(observer);
    let resident = budget.budget().used_bytes();
    let charge = cover.charge.charged_bytes();
    drop(cover);
    assert_eq!(budget.budget().used_bytes(), resident - charge);
    drop(root);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn early_request_exposure_repeat_pays_each_time_and_installs_cumulative_total() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let (admission, prepared, working, mut cover) = early_request_native_parts(&budget, RAW);
    let model_work = early_request_independent_model_work(&prepared, early_request_test_limits());
    let root = Arc::clone(&admission.root);
    let mut quote = admission.quote_prepared_request(prepared, working, early_request_test_limits(), request_limits(), &mut cover).unwrap();
    let base = 38 + 1_000_000_000 + 13 + QUERY_WORK + COVER_RESERVE_WORK + BODY_WORK + model_work;
    assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, base);
    for n in 1..=2 {
        let exposed = quote.resources().unwrap();
        let expected = base + n * EARLY_EXPOSE_WORK;
        assert_eq!(exposed.source.prepaid_work, expected);
        assert_eq!(quote.quote.quote.resources.prepaid_work, expected);
        assert_eq!(exposed.retained_control_bytes, EARLY_COVER_CHARGED_BYTES);
        assert_eq!(exposed.original_owners_peak_bytes,
            exposed.source.original_owners_peak_bytes + EARLY_COVER_CHARGED_BYTES);
    }
    let funded = quote.construct().unwrap();
    assert_eq!(funded.original.resources().prepaid_work, base + 2 * EARLY_EXPOSE_WORK);
    let resident = budget.budget().used_bytes();
    drop(cover); // successful construction endpoints are retired, funded survives.
    assert_eq!(budget.budget().used_bytes(), resident - EARLY_COVER_CHARGED_BYTES);
    assert_eq!(funded.original.raw_configuration(), RAW);
}

#[test]
fn early_request_complete_threshold_includes_query_reserve_body_exposure_without_json_repayment() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for short in [false, true] {
        let (admission, prepared, working, mut cover) = early_request_native_parts(&budget, RAW);
        let mut limits = early_request_test_limits();
        let model = early_request_independent_model_work(&prepared, limits);
        let exact = 38 + 1_000_000_000 + 13 + QUERY_WORK + COVER_RESERVE_WORK + BODY_WORK + model + EARLY_EXPOSE_WORK;
        limits.max_work = exact - u64::from(short);
        let root = Arc::clone(&admission.root);
        let mut quote = admission.quote_prepared_request(prepared, working, limits, request_limits(), &mut cover).unwrap();
        let before = attempts();
        {
            let result = quote.resources();
            if short { assert!(matches!(result, Err(Error::Work))); }
            else { assert_eq!(result.unwrap().source.prepaid_work, exact); }
        }
        {
            let result = quote.construct();
            if short {
                assert!(matches!(result, Err(Error::Burned)));
                assert_eq!(attempts(), before);
                assert!(root.payload().configured.get().is_none());
                assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, exact - EARLY_EXPOSE_WORK);
            } else {
                let funded = result.unwrap();
                assert_eq!(funded.original.resources().prepaid_work, exact);
                assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, exact);
                assert_eq!(attempts(), before + 1);
            }
        }
        assert_eq!(cover.charge.charged_bytes(), EARLY_COVER_CHARGED_BYTES);
    }
}

#[test]
fn early_request_exposure_exact_short_and_overflow_retain_cover_through_error_retirement() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    for case in 0..3 {
        let (admission, prepared, working, mut cover) = early_request_native_parts(&budget, RAW);
        let root = Arc::clone(&admission.root);
        let charge = cover.charge.charged_bytes();
        let observer = EarlyRequestObservation::arm(budget.budget());
        let mut quote = admission.quote_prepared_request(prepared, working, early_request_test_limits(), request_limits(), &mut cover).unwrap();
        let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        if case < 2 {
            root.payload().ledger.as_ref().unwrap().lock().unwrap().limit = used + EARLY_EXPOSE_WORK - u64::from(case == 1);
        } else {
            // Numeric report fault only, never source/payment/capacity authority.
            quote.quote.resources.original_owners_peak_bytes = usize::MAX;
        }
        {
            let result = quote.resources();
            if case == 0 { assert!(result.is_ok()); }
            else if case == 1 { assert!(matches!(result, Err(Error::Work))); }
            else { assert!(matches!(result, Err(Error::Overflow))); }
            observer.sample(7);
            assert!(budget.budget().used_bytes() >= baseline + root.charged_bytes() + charge);
            let total = used + if case == 1 { 0 } else { EARLY_EXPOSE_WORK };
            assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, total);
            assert_eq!(quote.quote.quote.resources.prepaid_work, total);
            assert_eq!(quote.quote.resources.prepaid_work, total);
            drop(result);
        }
        let before = attempts();
        if case == 1 {
            let result = quote.construct();
            assert!(matches!(result, Err(Error::Burned)));
            observer.sample(8); // Err still live, cover remains OUTSIDE construct.
            drop(result);
        } else {
            drop(quote); // abandonment after a successful debit/failed exposure
            observer.sample(8);
        }
        assert_eq!(attempts(), before);
        assert!(root.payload().configured.get().is_none());
        let observations = observer.take();
        assert_eq!(observations.len(), 2);
        assert_eq!(observations[0].0, 7);
        assert_eq!(observations[1], (8, std::ptr::from_ref(budget.budget()) as usize,
            baseline + root.charged_bytes() + charge, true));
        drop(observer);
        let retained = budget.budget().used_bytes();
        drop(cover);
        assert_eq!(budget.budget().used_bytes(), retained - charge);
        drop(admission);
        drop(root);
        assert_eq!(budget.budget().used_bytes(), baseline);
    }
}

#[test]
fn early_request_failed_storage_growth_keeps_cover_during_configure_error_forwarding() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let (admission, prepared, working, mut cover) = early_request_native_parts(&budget, RAW);
    let limits = early_request_test_limits();
    let required = {
        let input = input_limits(&prepared.source, limits, limits.max_work).unwrap();
        let mut frames = [const { NativeFrame::empty() }; 17];
        let (model, work, _) = source_work::quote_request(prepared.source.payload().value(), workload(4),
            limits.expansion, limits.factory, input, &mut frames, request_limits()).unwrap();
        control_bytes().unwrap() + model.factory_bytes().max(model.metadata().retained_metadata_bytes
            + work.resources().bootstrap_bytes) + arc_header_bytes::<OwnedCharged<Context>>().unwrap()
    };
    assert!(required > working.payload_bytes() - request_limits().control_bytes - size_of::<OwnedExternalCharge>());
    let root = Arc::clone(&admission.root);
    let filler = budget.charge_external(MAX_ALLOCATION_BYTES - budget.budget().used_bytes()
        - size_of::<OwnedExternalCharge>()).unwrap();
    assert_eq!(budget.budget().used_bytes(), MAX_ALLOCATION_BYTES);
    let observer = EarlyRequestObservation::arm(budget.budget());
    let before = attempts();
    {
        let result = admission.configure_request(prepared, working, limits, request_limits(), &mut cover)
            .map_err(|error| { observer.sample(5); error });
        assert!(matches!(result, Err(Error::Native(NativeError::Resource))));
        assert_eq!(attempts(), before);
        assert!(root.payload().configured.get().is_none());
        let expected = baseline + root.charged_bytes() + cover.charge.charged_bytes() + filler.charged_bytes();
        assert_eq!(observer.take(), vec![
            (3, std::ptr::from_ref(budget.budget()) as usize, expected, true),
            (5, std::ptr::from_ref(budget.budget()) as usize, expected, true),
        ]);
        drop(result);
    }
    drop(observer);
    drop(filler);
    let resident = budget.budget().used_bytes();
    let charge = cover.charge.charged_bytes();
    drop(cover);
    assert_eq!(budget.budget().used_bytes(), resident - charge);
    drop(root);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn early_request_foreign_and_short_cover_are_metadata_refusals_not_source_authority() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for wrong_counter in [false, true] {
        let (admission, prepared, working, genuine) = early_request_native_parts(&budget, RAW);
        let root = Arc::clone(&admission.root);
        // Deliberately invalid capacity only: private source/prepared authority
        // still comes EXCLUSIVELY from the real native admission above.
        let mut invalid = EarlyRequestCover { charge: if wrong_counter {
            foreign.charge_external(EARLY_COVER_BYTES).unwrap()
        } else { budget.charge_external(EARLY_COVER_BYTES - 1).unwrap() } };
        let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let before = attempts();
        {
            let result = admission.configure_request(prepared, working, early_request_test_limits(), request_limits(), &mut invalid);
            assert!(if wrong_counter { matches!(result, Err(Error::Counter)) }
                else { matches!(result, Err(Error::Capacity)) });
            assert_eq!(attempts(), before);
            assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used + BODY_WORK);
            assert!(root.payload().configured.get().is_none());
            drop(result);
        }
        assert!(genuine.charge.is_for(budget.budget()));
        assert_eq!(genuine.charge.payload_bytes(), EARLY_COVER_BYTES);
        // Real cover never supplied authority to the refused source operation.
        assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
        drop(invalid);
        drop(genuine);
    }
}

#[test]
fn early_request_cover_reuses_same_budget_across_roots_without_reviving_burned_attempt() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let (first, first_prepared, first_working, mut cover) = early_request_native_parts(&budget, RAW);
    let first_root = Arc::clone(&first.root);
    drop(begin_attempt(&first_root, budget.charge_external(
        OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap());
    assert!(first_root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    for _ in 0..2 {
        let mut second = native_admission(&budget);
        let prepared = native_prepared(&budget, &mut second, RAW, 37);
        let model = early_request_independent_model_work(&prepared, early_request_test_limits());
        let root = Arc::clone(&second.root);
        assert!(!Arc::ptr_eq(&first_root, &root));
        let bytes = second.request_bootstrap_bytes(&prepared, early_request_test_limits(), request_limits()).unwrap();
        let working = budget.charge_external(bytes - EARLY_COVER_CHARGED_BYTES).unwrap();
        {
            let result = second.configure_request(prepared, working, early_request_test_limits(), request_limits(), &mut cover);
            let funded = result.unwrap();
            assert!(Arc::ptr_eq(funded.original.root(), &root));
            assert_eq!(funded.original.resources().prepaid_work, 38 + 1_000_000_000 + QUERY_WORK + BODY_WORK + model);
            assert!(!root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
        }
    }
    let used = first_root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    let before = attempts();
    {
        let result = first.configure_request(first_prepared, first_working, early_request_test_limits(), request_limits(), &mut cover);
        assert!(matches!(result, Err(Error::Burned)));
        assert_eq!(first_root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used);
        assert_eq!(attempts(), before);
        drop(result);
    }
    assert_eq!(cover.charge.charged_bytes(), EARLY_COVER_CHARGED_BYTES);
    let resident = budget.budget().used_bytes();
    drop(cover);
    assert_eq!(budget.budget().used_bytes(), resident - EARLY_COVER_CHARGED_BYTES);
}

// Independent const oracle: no production fixed_* helper/macro/cover call.
const fn early_request_oracle_max(sizes: &[usize]) -> usize {
    let mut out = 0;
    let mut i = 0;
    while i < sizes.len() {
        if sizes[i] > out { out = sizes[i]; }
        i = match i.checked_add(1) { Some(n) => n, None => panic!("oracle index overflow") };
    }
    out
}
macro_rules! early_request_oracle_error {
    ($t:ty, $e:ty) => { early_request_oracle_max(&[
        size_of::<Result<$t, $e>>(),
        size_of::<std::ops::ControlFlow<Result<std::convert::Infallible, $e>, $t>>(),
        size_of::<Result<std::convert::Infallible, $e>>(), size_of::<Option<$e>>(),
    ]) };
}
const fn early_request_oracle_nominal<T>() -> usize {
    early_request_oracle_max(&[
        size_of::<T>(), size_of::<Option<T>>(), size_of::<&T>(), size_of::<&mut T>(),
        early_request_oracle_error!(T, Error),
        early_request_oracle_error!(T, source_work::SourceWorkError),
        early_request_oracle_error!(T, pllm_types::bounded_canonical::borrowed::Error),
        early_request_oracle_error!(T, census::Error), early_request_oracle_error!(T, json::Error),
        early_request_oracle_error!(T, NativeError), early_request_oracle_error!(T, std::num::TryFromIntError),
        early_request_oracle_error!(T, std::alloc::LayoutError),
    ])
}
macro_rules! early_request_oracle_types {
    ($($t:ty),+ $(,)?) => { early_request_oracle_max(&[$(early_request_oracle_nominal::<$t>()),+]) };
}
const EARLY_REQUEST_ORACLE_QUERY_MAX: usize = early_request_oracle_types!(
    (), bool, usize, u64, u128, [usize; 44], std::array::IntoIter<usize, 44>,
    [usize; 27], std::array::IntoIter<usize, 27>, [usize; 22], std::array::IntoIter<usize, 22>,
    [usize; 2], [u64; 7], [u64; 6], &'static [usize], &'static [u64],
    std::slice::Iter<'static, usize>, std::slice::Iter<'static, u64>,
    (usize, usize), Layout, (Layout, usize), Limits, Resources, PrivatePreparedConfiguration,
    SourceAdmission, PrimitiveAttempt, SourceInputLimits, ConfigLowererLimits,
    source_work::SourceWorkBootstrap, ImportedValue, json::Resources, json::SourceCounts,
    Arc<OwnedCharged<Context>>, OwnedCharged<ImportedValue>, OwnedExternalCharge, Ledger,
    MutexGuard<'static, Ledger>, std::sync::PoisonError<MutexGuard<'static, Ledger>>,
    pllm_types::bounded_canonical::borrowed::Resources,
    pllm_types::bounded_canonical::borrowed::Phases,
    pllm_types::bounded_canonical::borrowed::Order, census::Resources,
    (&'static SourceAdmission, &'static PrivatePreparedConfiguration, Limits, source_work::RequestSourceLimits),
    source_work::RequestSourceLimits,
);
const EARLY_REQUEST_ORACLE_BODY_MAX: usize = early_request_oracle_max(&[
    EARLY_REQUEST_ORACLE_QUERY_MAX,
    early_request_oracle_types!(SourceQuote, Quoting, Prepared, RequestSourceQuote,
        FundedRequestSource, OriginalSourcePlan, RequestContinuationGrant, RequestPreparation,
        source_work::RequestSourceLimits, source_work::RequestSourceWork, JsonPayment,
        DecoderWorkload, Configured, OwnedCharged<Configured>, (DecoderPlan, census::Header),
        [u64; 32], [usize; 32],
        (&'static SourceAdmission, PrivatePreparedConfiguration, OwnedExternalCharge, Limits,
            source_work::RequestSourceLimits, &'static mut EarlyRequestCover),
        (SourceAdmission, PrivatePreparedConfiguration, OwnedExternalCharge, Limits,
            source_work::RequestSourceLimits, &'static mut EarlyRequestCover),
        (OwnedCharged<ImportedValue>, OwnedExternalCharge, DecoderWorkload, Limits, PrimitiveAttempt,
            JsonPayment, Option<source_work::RequestSourceLimits>),
        [usize; 26], std::array::IntoIter<usize, 26>,
        EarlyRequestCover, EarlyRequestQuote<'static>, EarlyRequestResources, Option<Error>, NativeError,
        (SourceQuote, &'static mut EarlyRequestCover), (RequestSourceQuote, &'static mut EarlyRequestCover),
        (Resources, usize, usize), (&'static mut Option<Error>, NativeError),
        (&'static mut Option<Error>, Error),
        (OwnedCharged<ImportedValue>, DecoderWorkload, Limits, Prepared, Resources,
            &'static PrimitiveAttempt, &'static mut Option<Error>),
        Result<OwnedCharged<Configured>, OwnedCharged<Configured>>),
]);
const EARLY_REQUEST_ORACLE_RESERVE_MAX: usize = early_request_oracle_max(&[
    EARLY_REQUEST_ORACLE_QUERY_MAX,
    early_request_oracle_types!(EarlyRequestCover, OwnedExternalCharge,
        (&'static SourceAdmission, &'static PrivatePreparedConfiguration, &'static mut OwnedExternalCharge)),
]);

type EarlyTestF<T> = std::ops::ControlFlow<Result<std::convert::Infallible, Error>, T>;
type EarlyTestFn<T> = std::ops::ControlFlow<Result<std::convert::Infallible, NativeError>, T>;
type EarlyTestRe = Result<std::convert::Infallible, Error>;
type EarlyTestRn = Result<std::convert::Infallible, NativeError>;
macro_rules! early_request_capacity {
    ($($copies:literal => $t:ty),+ $(,)?) => {{
        [$(($copies as usize, size_of::<$t>())),+].into_iter().try_fold(0usize, |sum, (n, z)| {
            sum.checked_add(n.checked_mul(z)?)
        }).unwrap()
    }};
}

fn early_request_entry_capacity_oracle() -> usize {
    // Every H5 row, including the four independent split/map/Try endpoints.
    early_request_capacity!(
        2 => (&SourceAdmission, &PrivatePreparedConfiguration, &mut OwnedExternalCharge),
        4 => EarlyRequestCover, 4 => OwnedExternalCharge,
        4 => Result<EarlyRequestCover, Error>, 4 => EarlyTestF<EarlyRequestCover>,
        4 => Result<OwnedExternalCharge, NativeError>, 4 => EarlyTestFn<OwnedExternalCharge>,
        4 => Result<usize, NativeError>, 4 => EarlyTestFn<usize>,
        4 => Result<OwnedExternalCharge, Error>, 4 => EarlyTestF<OwnedExternalCharge>,
        4 => Result<(), Error>, 4 => EarlyTestF<()>,
        4 => Result<u64, Error>, 4 => EarlyTestF<u64>,
        4 => EarlyTestRe, 4 => EarlyTestRn, 4 => Error, 4 => NativeError,
        4 => Option<usize>, 4 => usize, 4 => bool, 4 => u64,
        2 => &SourceAdmission, 2 => &PrivatePreparedConfiguration, 2 => &mut OwnedExternalCharge,
    )
}

fn early_request_query_capacity_oracle() -> usize {
    early_request_capacity!(
        2 => (&SourceAdmission, &PrivatePreparedConfiguration, Limits, source_work::RequestSourceLimits),
        4 => Result<usize, Error>, 4 => Result<(), Error>,
        4 => EarlyTestF<usize>, 4 => EarlyTestF<()>, 4 => EarlyTestRe,
        4 => Option<usize>, 4 => usize, 4 => Error, 4 => bool,
        1 => &SourceAdmission, 1 => &PrivatePreparedConfiguration,
    )
}

fn early_request_cover_capacity_oracle() -> usize {
    // Frozen H5 body union, six-argument replacements, then literal terminal
    // appendix. No production inventory alias/helper supplies an expected byte.
    early_request_capacity!(
        2 => (&SourceAdmission, PrivatePreparedConfiguration, OwnedExternalCharge, Limits,
            source_work::RequestSourceLimits, &mut EarlyRequestCover),
        2 => (SourceAdmission, PrivatePreparedConfiguration, OwnedExternalCharge, Limits,
            source_work::RequestSourceLimits, &mut EarlyRequestCover),
        2 => (OwnedCharged<ImportedValue>, OwnedExternalCharge, DecoderWorkload, Limits,
            PrimitiveAttempt, JsonPayment, Option<source_work::RequestSourceLimits>),
        1 => OwnedCharged<ImportedValue>, 1 => PrimitiveAttempt, 1 => SourceQuote,
        4 => Result<SourceQuote, Error>, 4 => Result<RequestSourceQuote, Error>,
        4 => Result<FundedRequestSource, Error>,
        4 => EarlyTestF<SourceQuote>, 4 => EarlyTestF<RequestSourceQuote>, 4 => EarlyTestF<FundedRequestSource>,
        8 => Result<usize, Error>, 8 => Option<usize>, 8 => usize,
        4 => Result<(), Error>, 4 => EarlyTestF<usize>, 4 => EarlyTestF<()>,
        8 => EarlyTestRe, 8 => Error, 8 => bool, 4 => u64,
        1 => Resources, 1 => Option<&RequestContinuationGrant>, 1 => &RequestContinuationGrant,
        1 => Option<source_work::RequestSourceLimits>, 1 => JsonPayment,
        1 => &SourceAdmission, 1 => &PrivatePreparedConfiguration,
        1 => [usize; 26], 1 => std::array::IntoIter<usize, 26>,
        1 => Option<usize>, 1 => Result<usize, Error>, 4 => &OwnedExternalCharge,
        4 => EarlyRequestQuote<'static>, 4 => EarlyRequestResources,
        4 => Result<EarlyRequestQuote<'static>, Error>, 4 => EarlyTestF<EarlyRequestQuote<'static>>,
        4 => Result<EarlyRequestResources, Error>, 4 => EarlyTestF<EarlyRequestResources>,
        4 => Result<OriginalSourcePlan, Error>, 4 => EarlyTestF<OriginalSourcePlan>,
        4 => Result<OwnedCharged<Configured>, NativeError>, 4 => EarlyTestFn<OwnedCharged<Configured>>,
        4 => Result<Configured, Error>, 4 => EarlyTestF<Configured>,
        2 => Result<OwnedCharged<Configured>, OwnedCharged<Configured>>,
        4 => Option<Error>, 4 => Error, 4 => NativeError, 4 => EarlyTestRe, 4 => EarlyTestRn,
        4 => Result<u64, Error>, 4 => EarlyTestF<u64>, 4 => u64,
        2 => (OwnedCharged<ImportedValue>, DecoderWorkload, Limits, Prepared, Resources,
            &PrimitiveAttempt, &mut Option<Error>),
        2 => (&mut Option<Error>, NativeError), 2 => (&mut Option<Error>, Error),
        2 => (RequestSourceQuote, &mut EarlyRequestCover), 2 => (SourceQuote, &mut EarlyRequestCover),
        4 => &mut EarlyRequestCover, 4 => &mut EarlyRequestQuote<'static>, 2 => &Budget,
    )
}

#[test]
fn early_request_corrected_entry_and_retained_capacity_match_all_literal_h5_slots() {
    let correction = early_request_capacity!(4 => Result<usize, NativeError>, 4 => EarlyTestFn<usize>,
        4 => Result<OwnedExternalCharge, Error>, 4 => EarlyTestF<OwnedExternalCharge>);
    assert_eq!(ENTRY_SPLIT_ENDPOINT_BYTES, correction);
    assert_eq!(EARLY_RESERVE_ENTRY_BYTES, early_request_entry_capacity_oracle());
    assert_eq!(EARLY_QUERY_PEAK_BYTES, early_request_query_capacity_oracle());
    assert_eq!(EARLY_COVER_BYTES, early_request_cover_capacity_oracle());
    assert_eq!(EARLY_COVER_CHARGED_BYTES,
        early_request_cover_capacity_oracle().checked_add(size_of::<OwnedExternalCharge>()).unwrap());
    let root = context_control_bytes().unwrap().checked_add(early_request_query_capacity_oracle()).unwrap()
        .checked_add(early_request_entry_capacity_oracle()).unwrap();
    assert_eq!(SourceAdmission::root_control_bytes().unwrap(), root);
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    assert!(matches!(SourceAdmission::new(budget.charge_external(root - 1).unwrap(), workload(4)), Err(Error::Capacity)));
    assert_eq!(budget.budget().used_bytes(), baseline);
    drop(SourceAdmission::new(budget.charge_external(root).unwrap(), workload(4)).unwrap());
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn early_request_legacy_quote_layout_has_only_its_original_two_fields() {
    #[allow(dead_code)]
    struct LegacyShape { quote: SourceQuote, resources: Resources }
    assert_eq!(size_of::<RequestSourceQuote>(), size_of::<LegacyShape>());
    assert_eq!(std::mem::align_of::<RequestSourceQuote>(), std::mem::align_of::<LegacyShape>());
}

#[test]
fn early_request_bootstrap_const_adapter_nominal_bounds() {
    use pllm_models::source_work::{BoundedSourceWorkError, SourceWorkError};
    use pllm_types::bounded_canonical::borrowed as native;
    use std::{convert::Infallible, mem::{align_of, align_of_val, size_of_val}, ops::ControlFlow};

    fn check<T, X, Y, F>(constructor: F, query_max: usize, body_max: usize)
    where
        F: FnOnce(X) -> Y,
    {
        // Infer the actual constructor item, not a coerced function pointer.
        assert_eq!(size_of_val(&constructor), 0);
        assert_eq!(align_of_val(&constructor), 1);
        assert_eq!(size_of::<F>(), 0);
        assert_eq!(align_of::<F>(), 1);
        assert!(size_of::<(Result<T, X>, F)>() <= size_of::<Result<T, X>>());
        assert!(align_of::<(Result<T, X>, F)>() <= align_of::<Result<T, X>>());
        assert!(size_of::<X>() <= size_of::<Result<Infallible, X>>());
        assert!(align_of::<X>() <= align_of::<Result<Infallible, X>>());
        // Models tests establish retained capacity. Here every whole endpoint
        // and local must also fit EACH actual compiler consumer's own nominal.
        for (name, size) in [
            ("receiver actual/formal", size_of::<(Result<T, X>, F)>()),
            ("raw Result", size_of::<Result<T, X>>()),
            ("mapped Result", size_of::<Result<T, Y>>()),
            ("raw/mapped Option", size_of::<Option<T>>()),
            ("raw ControlFlow", size_of::<ControlFlow<Result<Infallible, X>, T>>()),
            ("mapped ControlFlow", size_of::<ControlFlow<Result<Infallible, Y>, T>>()),
            ("raw residual", size_of::<Result<Infallible, X>>()),
            ("mapped residual", size_of::<Result<Infallible, Y>>()),
            ("constructor actual/formal", size_of::<(X,)>()),
            ("payload and binding locals", size_of::<T>()),
            ("raw error local", size_of::<X>()),
            ("constructor output local", size_of::<Y>()),
            ("constructor item local", size_of::<F>()),
        ] {
            assert!(size <= query_max, "{name}: {size} exceeds query nominal {query_max}");
            assert!(size <= body_max, "{name}: {size} exceeds body nominal {body_max}");
        }
    }

    check::<native::Resources, native::Error, _, _>(SourceWorkError::Json, QUERY_NOMINAL, BODY_NOMINAL);
    check::<census::Resources, census::Error, _, _>(SourceWorkError::Census, QUERY_NOMINAL, BODY_NOMINAL);
    check::<native::Resources, native::Error, _, _>(BoundedSourceWorkError::Json,
        bounded_model_capacity::BOUNDED_QUERY_NOMINAL, bounded_model_capacity::BOUNDED_BODY_NOMINAL);
    check::<census::Resources, census::Error, _, _>(BoundedSourceWorkError::Census,
        bounded_model_capacity::BOUNDED_QUERY_NOMINAL, bounded_model_capacity::BOUNDED_BODY_NOMINAL);
}

#[test]
fn early_request_const_profile_matches_independent_nominal_and_formula_oracle() {
    let retained = [10u128, 25, 19, 89, 58, 61, 46, 29, 24, 4, 30, 8]
        .into_iter().try_fold(0u128, u128::checked_add).unwrap();
    let removed = [30u128, 388, 20, 135, 25, 9]
        .into_iter().try_fold(0u128, u128::checked_add).unwrap();
    let replacement = [1u128, 1].into_iter().try_fold(0u128, u128::checked_add).unwrap();
    assert_eq!((retained, removed, replacement), (403, 607, 2));
    assert_eq!(retained.checked_add(removed).unwrap(), 1010);
    assert_eq!(1010u128.checked_sub(removed).unwrap().checked_add(replacement).unwrap(), 405);
    let lines = [10usize, 25, 19, 89, 58, 61, 46, 29, 24, 4, 30, 8, 1, 1]
        .into_iter().try_fold(0usize, usize::checked_add).unwrap();
    assert_eq!(lines, 405);
    assert_eq!(u128::try_from(lines).unwrap(), retained.checked_add(replacement).unwrap());
    assert_eq!(QUERY_LINES, lines);
    assert_eq!(QUERY_NOMINAL, EARLY_REQUEST_ORACLE_QUERY_MAX);
    assert_eq!(BODY_NOMINAL, EARLY_REQUEST_ORACLE_BODY_MAX);
    assert_eq!(RESERVE_NOMINAL, EARLY_REQUEST_ORACLE_RESERVE_MAX);
    let body_tail = [21u128, 5, 5, 4, 4, 4, 4, 3, 11,
        10, 8, 6, 65, 23, 12, 61, 46, 29, 24, 4, 30, 30, 29, 12, 5, 52, 17, 16, 13, 4]
        .into_iter().try_fold(0u128, u128::checked_add).unwrap();
    assert_eq!(body_tail, 557);
    let body_lines = usize::try_from(2u128.checked_mul(u128::try_from(lines).unwrap()).unwrap()
        .checked_add(body_tail).unwrap()).unwrap();
    let reserve_lines = [9usize, 4, 3, 11, 12, 4, 4, 5, 5].into_iter().try_fold(0usize, usize::checked_add).unwrap();
    let query_lines = [lines, 10, 4, 3, 11, 4].into_iter().try_fold(0usize, usize::checked_add).unwrap();
    let expose_lines = [9usize, 11, 4].into_iter().try_fold(0usize, usize::checked_add).unwrap();
    assert_eq!((reserve_lines, query_lines, body_lines, expose_lines), (57, 437, 1367, 24));
    assert_eq!((RESERVE_LINES, EARLY_QUERY_LINES, EARLY_BODY_LINES, EXPOSE_LINES),
        (reserve_lines, query_lines, body_lines, expose_lines));
    assert_eq!(body_lines, 1367);
    assert_eq!(2577u128.checked_sub(u128::try_from(body_lines).unwrap()).unwrap(),
        2u128.checked_mul(removed.checked_sub(replacement).unwrap()).unwrap());
    for (lines, nominal, actual, fee) in [
        (query_lines, EARLY_REQUEST_ORACLE_QUERY_MAX, QUERY_CONTROL, QUERY_WORK),
        (body_lines, EARLY_REQUEST_ORACLE_BODY_MAX, BODY_CONTROL, BODY_WORK),
        (reserve_lines, EARLY_REQUEST_ORACLE_RESERVE_MAX, RESERVE_CONTROL, COVER_RESERVE_WORK),
        (expose_lines, EARLY_REQUEST_ORACLE_BODY_MAX, EXPOSE_CONTROL, EARLY_EXPOSE_WORK),
    ] {
        let lanes = u64::try_from(lines).unwrap().checked_mul(16).unwrap().checked_mul(17).unwrap();
        let m = u64::try_from(nominal).unwrap();
        let k = lanes.checked_mul(16).unwrap();
        let v = lanes.checked_mul(64 * 4 + 128).unwrap();
        let p = lanes.checked_mul(64 * 3).unwrap().checked_mul(m).unwrap();
        let s = usize::try_from(lanes).unwrap().checked_mul(64).unwrap().checked_mul(nominal).unwrap();
        assert_eq!((actual.k, actual.v, actual.p, actual.s), (k, v, p, s));
        assert_eq!(fee, k.checked_add(v).unwrap().checked_add(p).unwrap());
        assert!(fee > 0 && fee < BOOTSTRAP_SOURCE_WORK);
    }
    // Storage uses a separate literal typed peak, never logical traffic S.
    assert_eq!(SourceAdmission::root_control_bytes().unwrap(),
        context_control_bytes().unwrap() + EARLY_QUERY_PEAK_BYTES + EARLY_RESERVE_ENTRY_BYTES);
    assert!(EARLY_COVER_BYTES >= 2 * (size_of::<EarlyBorrowedArguments>()
        + size_of::<EarlyConfigureArguments>() + size_of::<RootModeArguments>()));
    assert!(EARLY_QUERY_PEAK_BYTES < QUERY_CONTROL.s);
    assert!(EARLY_COVER_BYTES < BODY_CONTROL.s);
}

#[test]
fn early_request_query_repeat_and_debit_exact_short_precede_query_body() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for edge in [0, 1, 2] {
        let mut admission = native_admission(&budget);
        let prepared = native_prepared(&budget, &mut admission, RAW, 37);
        let root = &admission.root;
        let before = attempts();
        let entries = early_request_entries();
        let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        if edge == 0 {
            let a = admission.request_bootstrap_bytes(&prepared, early_request_test_limits(), request_limits()).unwrap();
            let b = admission.request_bootstrap_bytes(&prepared, early_request_test_limits(), request_limits()).unwrap();
            assert_eq!(a, b);
            assert_eq!(early_request_entries(), (entries.0 + 2, entries.1));
            assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used + 2 * QUERY_WORK);
            assert!(prepared.configuration().payload().raw() == RAW);
        } else {
            root.payload().ledger.as_ref().unwrap().lock().unwrap().limit = used + QUERY_WORK - u64::from(edge == 2);
            let result = admission.request_bootstrap_bytes(&prepared, early_request_test_limits(), request_limits());
            assert!(result.is_err());
            let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
            if edge == 1 {
                // Exact fixed DEBIT, not enough headroom for a model query.
                assert_eq!(ledger.used, used + QUERY_WORK);
                assert!(!ledger.burned);
                assert_eq!(early_request_entries(), (entries.0 + 1, entries.1));
            } else {
                assert!(matches!(result, Err(Error::Work)));
                assert_eq!(ledger.used, used);
                assert!(ledger.burned);
                assert_eq!(early_request_entries(), entries);
            }
        }
        assert_eq!(attempts(), before);
        assert!(root.payload().configured.get().is_none());
    }
}

#[test]
fn early_request_same_root_backing_exact_fees_capacity_and_retained_transport() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let sibling = budget.charge_external(73).unwrap();
    let mut admission = native_admission(&budget);
    let root = Arc::clone(&admission.root);
    let prepared = native_prepared(&budget, &mut admission, RAW, 37);
    let raw = prepared.configuration().payload().raw().as_ptr();
    let limits = early_request_test_limits();
    let model_work = early_request_independent_model_work(&prepared, limits);
    let reported = prepared.configuration().payload().resources().work.total;
    assert!(reported > 0);
    prepared.prepay_policy(13).unwrap();
    let initial = 38 + 1_000_000_000 + 13;
    assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, initial);
    let bytes = admission.request_bootstrap_bytes(&prepared, limits, request_limits()).unwrap();
    assert_eq!(bytes, prepared.bootstrap_bytes(limits).unwrap()
        + request_limits().control_bytes + size_of::<OwnedExternalCharge>() + EARLY_COVER_CHARGED_BYTES);
    let mut working = budget.charge_external(bytes).unwrap();
    assert!(working.is_for(budget.budget()));
    let mut cover = admission.reserve_request_cover(&prepared, &mut working).unwrap();
    let before = attempts();
    let funded = {
        let mut quote = admission.quote_prepared_request(prepared, working, limits, request_limits(), &mut cover).unwrap();
        assert_eq!(attempts(), before);
        let expected = initial + QUERY_WORK + COVER_RESERVE_WORK + BODY_WORK + model_work + EARLY_EXPOSE_WORK;
        let exposed = quote.resources().unwrap();
        assert_eq!(exposed.source.prepaid_work, expected);
        assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, expected);
        assert!(Arc::ptr_eq(&quote.quote.quote.attempt.root, &root));
        let grant = quote.quote.quote.request.as_ref().unwrap();
        assert!(Arc::ptr_eq(&grant.root, &root));
        assert!(grant.charge.is_for(budget.budget()));
        let raw_resources = quote.quote.quote.resources();
        let resources = exposed.source;
        let p = quote.quote.quote.prepared;
        let phase = p.model_factory_bytes.max(p.model_retained_bytes + p.work.resources().bootstrap_bytes);
        let base_required = control_bytes().unwrap() + phase + arc_header_bytes::<OwnedCharged<Context>>().unwrap();
        assert_eq!(raw_resources.required_working_payload, base_required);
        assert_eq!(quote.quote.quote.working.payload_bytes(), control_bytes().unwrap()
            + p.work.resources().bootstrap_bytes);
        assert_eq!(raw_resources.working_charge_bytes,
            raw_resources.required_working_payload.max(quote.quote.quote.working.payload_bytes()) + size_of::<OwnedCharged<Configured>>());
        assert_eq!(resources.required_working_payload, raw_resources.required_working_payload + grant.charge.payload_bytes());
        assert_eq!(resources.working_charge_bytes, raw_resources.working_charge_bytes + grant.charge.charged_bytes());
        assert_eq!(resources.original_owner_bytes, raw_resources.original_owner_bytes - grant.charge.charged_bytes());
        assert_eq!(resources.original_owners_peak_bytes, raw_resources.original_owners_peak_bytes);
        assert_eq!(exposed.retained_control_bytes, EARLY_COVER_CHARGED_BYTES);
        assert_eq!(exposed.original_owners_peak_bytes, resources.original_owners_peak_bytes + EARLY_COVER_CHARGED_BYTES);
        let attempt_charge = quote.quote.quote.attempt.controller.as_ref().unwrap().charged_bytes();
        let funded = quote.construct().unwrap();
        assert_eq!(attempts(), before + 1);
        assert!(Arc::ptr_eq(funded.original.root(), &root));
        assert!(std::ptr::eq(funded.original.budget(), budget.budget()));
        assert_eq!(funded.original.raw_configuration().as_ptr(), raw);
        assert!(root.payload().configured.get().is_some());
        assert_eq!(budget.budget().used_bytes(), baseline + sibling.charged_bytes()
            + exposed.original_owners_peak_bytes - attempt_charge);
        assert_eq!(funded.original.resources().prepaid_work, expected);
        funded
    }; // exposed report, references, Result/residual controls all retire here.
    let resident = budget.budget().used_bytes();
    drop(cover); // Result/early constructor controls have retired; source stays.
    assert_eq!(budget.budget().used_bytes(), resident - EARLY_COVER_CHARGED_BYTES);
    drop(admission); // Installed cell prevents admission's abandonment burn.
    let mut attached = funded.into_transport().attach_request();
    assert!(Arc::ptr_eq(&attached.grant.as_ref().unwrap().root, &root));
    let same = Arc::clone(attached.plan());
    attached.install_origin(&same).unwrap();
    assert_eq!(same.raw_configuration().as_ptr(), raw);
    drop(attached);
    drop(same);
    assert!(!root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    drop(root);
    assert_eq!(budget.budget().used_bytes(), baseline + sibling.charged_bytes());
    drop(sibling);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn early_request_body_fixed_debit_exact_short_is_not_whole_construction_threshold() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for short in [false, true] {
        let mut admission = native_admission(&budget);
        let root = Arc::clone(&admission.root);
        let prepared = native_prepared(&budget, &mut admission, RAW, 37);
        let limits = early_request_test_limits();
        let bytes = admission.request_bootstrap_bytes(&prepared, limits, request_limits()).unwrap();
        let mut working = budget.charge_external(bytes).unwrap();
        let mut cover = admission.reserve_request_cover(&prepared, &mut working).unwrap();
        let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        root.payload().ledger.as_ref().unwrap().lock().unwrap().limit = used + BODY_WORK - u64::from(short);
        let before = attempts();
        let entries = early_request_entries();
        let result = admission.configure_request(prepared, working, limits, request_limits(), &mut cover);
        assert!(result.is_err());
        assert_eq!(attempts(), before);
        let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert!(ledger.burned);
        assert!(root.payload().configured.get().is_none());
        assert_eq!(ledger.used, used + if short { 0 } else { BODY_WORK });
        assert_eq!(early_request_entries(), (entries.0, entries.1 + usize::from(!short)));
        if short { assert!(matches!(result, Err(Error::Work))); }
    }
}

#[test]
fn early_request_complete_work_exact_and_one_short_precede_factory() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for short in [false, true] {
        let mut admission = native_admission(&budget);
        let root = Arc::clone(&admission.root);
        let prepared = native_prepared(&budget, &mut admission, RAW, 37);
        prepared.prepay_policy(13).unwrap();
        let mut limits = early_request_test_limits();
        let model_work = early_request_independent_model_work(&prepared, limits);
        let bytes = admission.request_bootstrap_bytes(&prepared, limits, request_limits()).unwrap();
        let mut working = budget.charge_external(bytes).unwrap();
        let mut cover = admission.reserve_request_cover(&prepared, &mut working).unwrap();
        let exact = 38 + 1_000_000_000 + 13 + QUERY_WORK + COVER_RESERVE_WORK + BODY_WORK + model_work;
        limits.max_work = exact - u64::from(short);
        let before = attempts();
        let result = admission.configure_request(prepared, working, limits, request_limits(), &mut cover);
        if short {
            assert!(result.is_err());
            assert_eq!(attempts(), before);
            assert!(root.payload().configured.get().is_none());
            assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
        } else {
            let funded = result.unwrap();
            assert_eq!(funded.original.resources().prepaid_work, exact);
            assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, exact);
            assert_eq!(attempts(), before + 1);
        }
    }
}

#[test]
fn early_request_wrong_original_root_same_budget_rejects_before_either_debit() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut first = native_admission(&budget);
    let second = native_admission(&budget);
    let a = Arc::clone(&first.root);
    let b = Arc::clone(&second.root);
    let prepared = native_prepared(&budget, &mut first, RAW, 37);
    let used = a.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    let entries = early_request_entries();
    assert_eq!(second.request_bootstrap_bytes(&prepared, early_request_test_limits(), request_limits()), Err(Error::Counter));
    assert_eq!(a.payload().ledger.as_ref().unwrap().lock().unwrap().used, used);
    assert!(!a.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    let bytes = first.request_bootstrap_bytes(&prepared, early_request_test_limits(), request_limits()).unwrap();
    let mut working = budget.charge_external(bytes).unwrap();
    let mut cover = first.reserve_request_cover(&prepared, &mut working).unwrap();
    let before = attempts();
    assert!(matches!(second.configure_request(prepared, working,
        early_request_test_limits(), request_limits(), &mut cover), Err(Error::Counter)));
    assert_eq!(early_request_entries(), (entries.0 + 1, entries.1));
    assert_eq!(attempts(), before);
    assert!(std::ptr::eq(a.budget(), b.budget()));
    assert!(!Arc::ptr_eq(&a, &b));
    assert_eq!(a.payload().ledger.as_ref().unwrap().lock().unwrap().used, used + QUERY_WORK + COVER_RESERVE_WORK);
    assert_eq!(b.payload().ledger.as_ref().unwrap().lock().unwrap().used, 0);
    for root in [&a, &b] {
        assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
        assert!(root.payload().configured.get().is_none());
    }
}

#[test]
fn early_request_capacity_epoch_control_and_foreign_working_refusals_keep_body_debit() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    for case in 0..9 {
        let mut admission = native_admission(&budget);
        let root = Arc::clone(&admission.root);
        let prepared = native_prepared(&budget, &mut admission, RAW, 37);
        let mut limits = early_request_test_limits();
        let mut request = request_limits();
        let bytes = admission.request_bootstrap_bytes(&prepared, limits, request).unwrap();
        let mut working = budget.charge_external(bytes - usize::from(case == 1)).unwrap();
        let mut cover = admission.reserve_request_cover(&prepared, &mut working).unwrap();
        let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        if case == 6 { working = foreign.charge_external(working.payload_bytes()).unwrap(); }
        match case {
            2 => request.control_bytes -= 1,
            3 => request.epochs = 0,
            4 => request.epochs = 9,
            5 => request.epochs = 1,
            7 => limits.max_work = BOOTSTRAP_SOURCE_WORK + 1,
            8 => limits.max_working_payload = MAX_ALLOCATION_BYTES + 1,
            _ => {}
        }
        let before = attempts();
        let observer = EarlyRequestObservation::arm(budget.budget());
        let result = admission.configure_request(prepared, working, limits, request, &mut cover);
        if case == 0 {
            assert!(result.is_ok());
            assert_eq!(attempts(), before + 1);
        } else {
            if case == 6 { assert!(matches!(result, Err(Error::Counter))); }
            else { assert!(matches!(result, Err(Error::Capacity))); }
            assert_eq!(attempts(), before);
            let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
            assert_eq!(ledger.used, used + BODY_WORK);
            assert!(ledger.burned);
            assert!(root.payload().configured.get().is_none());
            observer.sample(9); // invalid body's Err still live, storage gone
            assert_eq!(observer.take(), vec![(9, std::ptr::from_ref(budget.budget()) as usize,
                baseline + root.charged_bytes() + cover.charge.charged_bytes(), true)]);
        }
    }
}

#[test]
fn early_request_query_overflow_is_paid_borrowed_and_not_consuming_authority() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut admission = native_admission(&budget);
    let prepared = native_prepared(&budget, &mut admission, RAW, 37);
    let used = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    let mut request = request_limits();
    request.control_bytes = usize::MAX;
    let before = attempts();
    assert_eq!(admission.request_bootstrap_bytes(&prepared, early_request_test_limits(), request), Err(Error::Overflow));
    let ledger = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap();
    assert_eq!(ledger.used, used + QUERY_WORK);
    assert!(!ledger.burned);
    drop(ledger);
    assert_eq!(attempts(), before);
    assert!(admission.root.payload().configured.get().is_none());
    assert!(prepared.configuration().payload().raw() == RAW);
    // No cached sizing credit: subsequent valid query pays anew.
    assert!(admission.request_bootstrap_bytes(&prepared, early_request_test_limits(), request_limits()).is_ok());
    assert_eq!(admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used + 2 * QUERY_WORK);
}

#[test]
fn early_request_query_metadata_limits_fail_after_debit_without_factory_or_consume() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for work_short in [false, true] {
        let mut admission = native_admission(&budget);
        let prepared = native_prepared(&budget, &mut admission, RAW, 37);
        let used = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let mut limits = early_request_test_limits();
        if work_short { limits.max_work = 0; } else { limits.max_working_payload = 0; }
        let before = attempts();
        let entries = early_request_entries();
        assert!(admission.request_bootstrap_bytes(&prepared, limits, request_limits()).is_err());
        let ledger = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert_eq!(ledger.used, used + QUERY_WORK);
        assert!(!ledger.burned);
        assert!(admission.root.payload().configured.get().is_none());
        assert_eq!(early_request_entries(), (entries.0 + 1, entries.1));
        assert_eq!(attempts(), before);
        assert_eq!(prepared.configuration().payload().raw(), RAW);
    }
}

#[test]
fn early_request_resource_conversion_overflow_burns_consumed_quote_without_factory() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let (admission, prepared, working, mut cover) = early_request_native_parts(&budget, RAW);
    let quote = admission.quote_prepared_request(prepared, working, early_request_test_limits(), request_limits(), &mut cover).unwrap();
    let root = Arc::clone(&admission.root);
    let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    let before = attempts();
    // Fault only a retained numeric report, AFTER genuine request admission;
    // never manufacture prepared authority from an ImportedValue.
    let mut quote = quote.quote.quote;
    quote.resources.required_working_payload = usize::MAX;
    let convert = || -> Result<RequestSourceQuote, Error> {
        request_source_quote_from_source_quote!(quote)
    };
    assert!(matches!(convert(), Err(Error::Overflow)));
    assert_eq!(attempts(), before);
    assert!(root.payload().configured.get().is_none());
    assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used);
    drop(admission);
    assert_eq!(budget.budget().used_bytes(), baseline + root.charged_bytes() + cover.charge.charged_bytes());
    drop(cover);
    drop(root);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn early_request_abandon_quote_or_admission_burns_before_factory() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    for drop_admission in [false, true] {
        let (admission, prepared, working, mut cover) = early_request_native_parts(&budget, RAW);
        let quote = admission.quote_prepared_request(prepared, working, early_request_test_limits(), request_limits(), &mut cover).unwrap();
        let root = Arc::clone(&admission.root);
        let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
        let before = attempts();
        if drop_admission {
            drop(admission);
            assert!(matches!(quote.construct(), Err(Error::Burned)));
        } else {
            drop(quote);
            assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
            drop(admission);
        }
        assert_eq!(attempts(), before);
        assert!(root.payload().configured.get().is_none());
        assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
        assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used);
        drop(root);
        assert_eq!(budget.budget().used_bytes(), baseline + cover.charge.charged_bytes());
        drop(cover);
        assert_eq!(budget.budget().used_bytes(), baseline);
    }
}

#[test]
fn early_request_factory_failure_unwind_and_sibling_burn_never_install() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    for case in 0..4 {
        let (admission, prepared, working, mut cover) = early_request_native_parts(&budget, if case == 0 { BAD_EPSILON } else { RAW });
        let quote = admission.quote_prepared_request(prepared, working, early_request_test_limits(), request_limits(), &mut cover).unwrap();
        let root = Arc::clone(&admission.root);
        let before = attempts();
        let mut hook = None;
        if case >= 2 {
            let sibling = begin_attempt(&root, budget.charge_external(
                OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap();
            if case == 2 { drop(sibling); }
            else { hook = Some(PreinstallSiblingBurnGuard::arm(sibling)); }
        }
        if case == 1 {
            PANIC_FACTORY.with(|flag| flag.set(true));
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| quote.construct())).is_err());
        } else {
            let result = quote.construct();
            if case == 0 { assert!(matches!(result, Err(Error::Factory))); }
            else { assert!(matches!(result, Err(Error::Burned))); }
        }
        assert_eq!(attempts(), before + usize::from(case != 2));
        if case == 3 {
            // Hook consumed only after the real factory AND census succeeded.
            PREINSTALL_SIBLING_BURN.with(|slot| assert!(slot.borrow().is_none()));
        }
        assert!(root.payload().configured.get().is_none());
        assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
        drop(hook);
        drop(admission);
        assert_eq!(budget.budget().used_bytes(), baseline + root.charged_bytes() + cover.charge.charged_bytes());
        drop(root);
        drop(cover);
        assert_eq!(budget.budget().used_bytes(), baseline);
    }
}

#[test]
fn early_request_unused_funded_drop_does_not_burn_or_refund() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let (admission, prepared, working, mut cover) = early_request_native_parts(&budget, RAW);
    let quote = admission.quote_prepared_request(prepared, working, early_request_test_limits(), request_limits(), &mut cover).unwrap();
    let root = Arc::clone(&admission.root);
    let funded = quote.construct().unwrap();
    let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    drop(admission);
    drop(funded);
    let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
    assert_eq!(ledger.used, used);
    assert!(!ledger.burned);
}

#[test]
fn early_request_uninstalled_transport_burns_grant_but_retains_same_plan_backing() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let (admission, prepared, working, mut cover) = early_request_native_parts(&budget, RAW);
    let quote = admission.quote_prepared_request(prepared, working, early_request_test_limits(), request_limits(), &mut cover).unwrap();
    let root = Arc::clone(&admission.root);
    let funded = quote.construct().unwrap();
    let raw = funded.original.raw_configuration().as_ptr();
    drop(admission);
    let attached = funded.into_transport().attach_request();
    let same = Arc::clone(attached.plan());
    let grant = attached.grant.as_ref().unwrap();
    let grant_charge = grant.charge.charged_bytes();
    assert!(Arc::ptr_eq(&grant.root, &root));
    assert!(grant.charge.is_for(same.budget()));
    let resident = budget.budget().used_bytes();
    let used = root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    drop(attached);
    assert!(root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    assert_eq!(root.payload().ledger.as_ref().unwrap().lock().unwrap().used, used);
    assert_eq!(same.raw_configuration().as_ptr(), raw);
    assert!(std::ptr::eq(same.budget(), budget.budget()));
    assert_eq!(budget.budget().used_bytes(), resident - grant_charge);
    drop(root);
    assert_eq!(same.raw_configuration(), RAW);
    drop(same);
    assert_eq!(budget.budget().used_bytes(), baseline + cover.charge.charged_bytes());
    drop(cover);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

struct PreinstallSiblingBurnGuard;

impl PreinstallSiblingBurnGuard {
    fn arm(sibling: PrimitiveAttempt) -> Self {
        PREINSTALL_SIBLING_BURN.with(|slot| {
            let mut slot = slot.borrow_mut();
            assert!(slot.is_none());
            *slot = Some(sibling);
        });
        Self
    }
}

impl Drop for PreinstallSiblingBurnGuard {
    fn drop(&mut self) {
        let sibling = PREINSTALL_SIBLING_BURN.with(|slot| slot.borrow_mut().take());
        drop(sibling);
    }
}

#[test]
fn native_bootstrap_postfactory_sibling_burn_prevents_install() {
    PREINSTALL_SIBLING_BURN.with(|slot| assert!(slot.borrow().is_none()));
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let mut limits = limits();
    limits.max_working_payload = MAX_ALLOCATION_BYTES;
    let mut admission = native_admission(&budget);
    let actual_root = Arc::clone(&admission.root);
    let prepared = native_prepared(&budget, &mut admission, RAW, 7);
    let preconfig = 8 + u64::try_from(bootstrap_json_limits().max_work).unwrap();
    let control_bytes = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();

    // An unconfigured root has no published plan. Commit a genuine primitive
    // control, not a plan, and retain it across the later sibling failure.
    let committed_attempt = begin_attempt(
        &actual_root,
        budget.charge_external(control_bytes).unwrap(),
        3,
    ).unwrap();
    assert!(Arc::ptr_eq(&committed_attempt.root, &actual_root));
    let committed = committed_attempt.commit().unwrap();
    let committed_charge = committed.charged_bytes();
    let sibling = begin_attempt(
        &actual_root,
        budget.charge_external(control_bytes).unwrap(),
        11,
    ).unwrap();
    assert!(Arc::ptr_eq(&sibling.root, &actual_root));
    assert!(sibling.controller.as_ref().unwrap().is_for(budget.budget()));
    let prepaid = preconfig + 4 + 12;
    {
        let ledger = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert_eq!(ledger.used, prepaid);
        assert!(!ledger.burned);
        assert_eq!(ledger.limit, BOOTSTRAP_SOURCE_WORK);
    }
    assert!(actual_root.payload().configured.get().is_none());

    // Quote against the actual remaining ledger after both primitive controls
    // have been charged and debited, before arming the interleave.
    let bytes = prepared.bootstrap_bytes(limits).unwrap();
    let working = budget.charge_external(bytes).unwrap();
    let before = attempts();
    let hook = PreinstallSiblingBurnGuard::arm(sibling);
    assert!(matches!(
        admission.configure(prepared, working, limits),
        Err(Error::Burned)
    ));
    assert_eq!(attempts(), before + 1);
    // Consumption is possible only after the real factory AND census returned
    // success, immediately before installation; the counter alone is not proof.
    PREINSTALL_SIBLING_BURN.with(|slot| assert!(slot.borrow().is_none()));
    assert!(actual_root.payload().configured.get().is_none());
    let used = {
        let ledger = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert!(ledger.burned);
        assert!(ledger.used > prepaid);
        ledger.used
    };
    assert!(matches!(
        begin_attempt(&actual_root, budget.charge_external(control_bytes).unwrap(), 0),
        Err(Error::Burned)
    ));
    {
        let ledger = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert!(ledger.burned);
        assert_eq!(ledger.used, used);
    }
    assert!(committed.is_for(budget.budget()));
    assert_eq!(committed.payload_bytes(), control_bytes);
    assert_eq!(committed.charged_bytes(), committed_charge);
    assert_eq!(
        budget.budget().used_bytes(),
        baseline + actual_root.charged_bytes() + committed_charge
    );
    drop(hook);
    drop(committed);
    assert_eq!(budget.budget().used_bytes(), baseline + actual_root.charged_bytes());
    drop(actual_root);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn native_bootstrap_exact_raw_cap_accepts_and_one_over_burns() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let mut limits = limits();
    limits.max_working_payload = MAX_ALLOCATION_BYTES;
    assert_eq!(limits.max_work, BOOTSTRAP_SOURCE_WORK);
    assert_eq!(BOOTSTRAP_CONFIG_BYTES, 16384);
    assert_eq!(bootstrap_json_limits().max_depth, 16);

    for raw_bytes in [16384, 16385] {
        let mut admission = native_admission(&budget);
        let actual_root = Arc::clone(&admission.root);
        let phase = admission.reserve_bootstrap_phase(
            budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(),
            19,
        ).unwrap();
        let raw = budget.charge_external(raw_bytes).unwrap().try_build(|_| {
            let mut raw = Vec::with_capacity(raw_bytes);
            raw.extend_from_slice(RAW);
            raw.resize(raw_bytes, b' ');
            Ok(raw)
        }).unwrap();
        let raw_backing = raw.payload().as_ptr();
        assert!(std::ptr::eq(raw.budget(), actual_root.budget()));
        let working = budget.charge_external(json::bootstrap_bytes().unwrap()).unwrap();
        assert!(working.is_for(actual_root.budget()));
        let before = attempts();
        let prepared = phase.prepare_configuration(raw, working);
        if raw_bytes == 16385 {
            assert!(matches!(prepared, Err(Error::Capacity)));
            assert_eq!(attempts(), before);
            assert!(actual_root.payload().configured.get().is_none());
            {
                let ledger = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap();
                assert_eq!(ledger.used, 20);
                assert!(ledger.burned);
                assert_eq!(ledger.limit, BOOTSTRAP_SOURCE_WORK);
            }
            assert!(matches!(admission.reserve_bootstrap_phase(
                budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(),
                0,
            ), Err(Error::Burned)));
            {
                let ledger = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap();
                assert!(ledger.burned);
                assert_eq!(ledger.used, 20);
            }
            assert_eq!(attempts(), before);
            drop(admission);
        } else {
            let prepared = prepared.unwrap();
            let preconfig = 20 + u64::try_from(bootstrap_json_limits().max_work).unwrap();
            assert!(Arc::ptr_eq(&prepared.attempt.root, &actual_root));
            assert!(std::ptr::eq(prepared.source.budget(), actual_root.budget()));
            assert_eq!(prepared.source.payload().raw().as_ptr(), raw_backing);
            assert_eq!(actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().used, preconfig);
            let bytes = prepared.bootstrap_bytes(limits).unwrap();
            let source = admission.configure(
                prepared,
                budget.charge_external(bytes).unwrap(),
                limits,
            ).unwrap();
            assert_eq!(attempts(), before + 1);
            assert!(Arc::ptr_eq(source.root(), &actual_root));
            assert!(std::ptr::eq(source.budget(), budget.budget()));
            assert!(actual_root.payload().configured.get().is_some());
            assert_eq!(source.raw_configuration().len(), 16384);
            assert_eq!(source.raw_configuration().as_ptr(), raw_backing);
            assert_eq!(&source.raw_configuration()[..RAW.len()], RAW);
            assert!(source.raw_configuration()[RAW.len()..].iter().all(|byte| *byte == b' '));
            {
                let ledger = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap();
                assert!(!ledger.burned);
                assert!(ledger.used > preconfig);
                assert_eq!(ledger.used, source.resources().prepaid_work);
                assert_eq!(ledger.limit, BOOTSTRAP_SOURCE_WORK);
            }
            drop(source);
        }
        drop(actual_root);
        assert_eq!(budget.budget().used_bytes(), baseline);
    }
}

#[test]
fn native_bootstrap_root_and_phase_exact_short_foreign_preserve_unentered_ledger() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let before = attempts();
    let bytes = SourceAdmission::root_control_bytes().unwrap();
    assert!(matches!(SourceAdmission::new(budget.charge_external(bytes - 1).unwrap(), workload(4)), Err(Error::Capacity)));
    let mut admission = native_admission(&budget);
    assert!(admission.root.payload().configured.get().is_none());
    let control = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
    assert!(matches!(admission.reserve_bootstrap_phase(foreign.charge_external(control).unwrap(), 3), Err(Error::Counter)));
    assert!(matches!(admission.reserve_bootstrap_phase(budget.charge_external(control - 1).unwrap(), 3), Err(Error::Capacity)));
    let ledger = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap();
    assert_eq!(ledger.used, 0);
    assert_eq!(ledger.limit, BOOTSTRAP_SOURCE_WORK);
    assert!(!ledger.burned);
    drop(ledger);
    let phase = admission.reserve_bootstrap_phase(budget.charge_external(control).unwrap(), 3).unwrap();
    assert_eq!(admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().used, 4);
    assert!(matches!(admission.reserve_bootstrap_phase(budget.charge_external(control).unwrap(), 0), Err(Error::Burned)));
    assert!(!admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    assert_eq!(attempts(), before);
    drop(phase);
    assert!(admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
}

#[test]
fn native_bootstrap_carries_exact_preconfig_debits_into_configured_and_lowered_siblings() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let mut limits = limits();
    limits.max_working_payload = MAX_ALLOCATION_BYTES;
    let probe = prepared(&budget, RAW, 4, limits);
    let model_work = probe.prepared.work.total_work();
    drop(probe);
    let probe = prepared(&budget, RAW, 5, limits);
    let lower_work = probe.prepared.work.total_work();
    drop(probe);
    let mut admission = native_admission(&budget);
    let actual_root = Arc::clone(&admission.root);
    let prepared = native_prepared(&budget, &mut admission, RAW, 37);
    let raw_backing = prepared.source.payload().raw().as_ptr();
    prepared.prepay_policy(13).unwrap();
    let preconfig = 38 + u64::try_from(bootstrap_json_limits().max_work).unwrap() + 13;
    assert_eq!(actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().used, preconfig);
    let bytes = prepared.bootstrap_bytes(limits).unwrap();
    let before = attempts();
    let source = admission.configure(prepared, budget.charge_external(bytes).unwrap(), limits).unwrap();
    assert_eq!(attempts(), before + 1);
    assert!(Arc::ptr_eq(source.root(), &actual_root));
    // Observation of the retained allocation, NOT a source-authority predicate.
    assert_eq!(source.raw_configuration().as_ptr(), raw_backing);
    assert_eq!(source.resources().prepaid_work, preconfig + model_work);
    assert_eq!(actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().used, preconfig + model_work);
    let sibling = source.lower(budget.charge_external(source.lower_bootstrap_bytes(limits).unwrap()).unwrap(), workload(5), limits).unwrap();
    assert!(source.same_origin(&sibling));
    assert_eq!(actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().used, sibling.resources().prepaid_work);
    assert_eq!(sibling.resources().prepaid_work, preconfig + model_work + lower_work);
    assert_eq!(attempts(), before + 2);
    assert!(std::ptr::eq(sibling.budget(), budget.budget()));
    drop(source);
    drop(actual_root);
    assert_eq!(sibling.raw_configuration(), RAW);
    assert_eq!(sibling.raw_configuration().as_ptr(), raw_backing);
    drop(sibling);
    // Extra attempt/config/root owners retire; live OwnedBudget control remains.
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn native_bootstrap_same_budget_foreign_admission_cannot_adopt_prepared_configuration() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut first = native_admission(&budget);
    let second = native_admission(&budget);
    let actual_first = Arc::clone(&first.root);
    let actual_second = Arc::clone(&second.root);
    let prepared = native_prepared(&budget, &mut first, RAW, 0);
    assert!(std::ptr::eq(actual_first.budget(), actual_second.budget()));
    assert!(!Arc::ptr_eq(&actual_first, &actual_second));
    let bytes = prepared.bootstrap_bytes(limits()).unwrap();
    let before = attempts();
    assert!(matches!(second.configure(prepared, budget.charge_external(bytes).unwrap(), limits()), Err(Error::Counter)));
    assert_eq!(attempts(), before);
    assert!(actual_first.payload().configured.get().is_none());
    assert!(actual_second.payload().configured.get().is_none());
    assert!(actual_first.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    assert!(actual_second.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
}

#[test]
fn native_bootstrap_work_exhaustion_and_overflow_burn_before_factory() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for visits in [BOOTSTRAP_SOURCE_WORK, u64::MAX] {
        let mut admission = native_admission(&budget);
        let before = attempts();
        assert!(matches!(admission.reserve_bootstrap_phase(
            budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), visits), Err(Error::Work)));
        let ledger = admission.root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert_eq!(ledger.used, 0);
        assert!(ledger.burned);
        assert!(admission.root.payload().configured.get().is_none());
        assert_eq!(attempts(), before);
    }
}

#[test]
fn native_bootstrap_drop_error_and_unwind_never_install_configured_authority() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let mut limits = limits();
    limits.max_working_payload = MAX_ALLOCATION_BYTES;
    for failure in 0..3 {
        let mut admission = native_admission(&budget);
        let actual_root = Arc::clone(&admission.root);
        let prepared = native_prepared(&budget, &mut admission, if failure == 1 { BAD_EPSILON } else { RAW }, 0);
        let before = attempts();
        if failure == 0 {
            drop(prepared);
            drop(admission);
            assert_eq!(attempts(), before);
        } else {
            let bytes = prepared.bootstrap_bytes(limits).unwrap();
            if failure == 1 {
                assert!(matches!(admission.configure(prepared, budget.charge_external(bytes).unwrap(), limits), Err(Error::Factory)));
            } else {
                PANIC_FACTORY.with(|flag| flag.set(true));
                let working = budget.charge_external(bytes).unwrap();
                assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| admission.configure(prepared, working, limits))).is_err());
            }
            assert_eq!(attempts(), before + 1);
        }
        assert!(actual_root.payload().configured.get().is_none());
        let ledger = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert!(ledger.burned);
        assert!(ledger.used >= 1 + u64::try_from(bootstrap_json_limits().max_work).unwrap());
        drop(ledger);
        drop(actual_root);
        assert_eq!(budget.budget().used_bytes(), baseline);
    }
}

#[test]
fn native_bootstrap_short_config_control_refuses_before_factory_without_install() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut admission = native_admission(&budget);
    let prepared = native_prepared(&budget, &mut admission, RAW, 0);
    let actual_root = Arc::clone(&admission.root);
    let used = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().used;
    let bytes = prepared.bootstrap_bytes(limits()).unwrap();
    let before = attempts();
    assert!(matches!(admission.configure(prepared, budget.charge_external(bytes - 1).unwrap(), limits()), Err(Error::Capacity)));
    assert_eq!(attempts(), before);
    let ledger = actual_root.payload().ledger.as_ref().unwrap().lock().unwrap();
    assert_eq!(ledger.used, used);
    assert!(ledger.burned);
    assert!(actual_root.payload().configured.get().is_none());
}

#[test]
fn native_bootstrap_prior_sibling_failure_cannot_be_cleared_by_configure() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut limits = limits();
    limits.max_working_payload = MAX_ALLOCATION_BYTES;
    let mut admission = native_admission(&budget);
    let prepared = native_prepared(&budget, &mut admission, RAW, 0);
    let actual_root = Arc::clone(&admission.root);
    let bytes = prepared.bootstrap_bytes(limits).unwrap();
    let sibling = begin_attempt(&actual_root,
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap();
    drop(sibling);
    let before = attempts();
    assert!(matches!(admission.configure(prepared, budget.charge_external(bytes).unwrap(), limits), Err(Error::Burned)));
    assert_eq!(attempts(), before);
    assert!(actual_root.payload().configured.get().is_none());
    assert!(actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
}

#[test]
fn native_bootstrap_quote_admitted_before_failure_rechecks_before_factory() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut admission = native_admission(&budget);
    let prepared = native_prepared(&budget, &mut admission, RAW, 0);
    let bytes = prepared.bootstrap_bytes(limits()).unwrap();
    let PrivatePreparedConfiguration { source, attempt, workload } = prepared;
    let quoted = quote_on_root(source, budget.charge_external(bytes).unwrap(), workload, limits(), attempt, JsonPayment::Prepaid).unwrap();
    let sibling = begin_attempt(&admission.root,
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0).unwrap();
    drop(sibling);
    let before = attempts();
    assert!(matches!(quoted.construct(), Err(Error::Burned)));
    assert_eq!(attempts(), before);
    assert!(admission.root.payload().configured.get().is_none());
    assert!(admission.root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
}

#[test]
fn native_bootstrap_configured_payload_retires_before_root_lease() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut limits = limits();
    limits.max_working_payload = MAX_ALLOCATION_BYTES;
    RETIREMENT_BUDGET.with(|slot| *slot.borrow_mut() = Some(budget.try_clone().unwrap()));
    let baseline = budget.budget().used_bytes();
    let mut admission = native_admission(&budget);
    let root_charge = admission.root.charged_bytes();
    let prepared = native_prepared(&budget, &mut admission, RAW, 0);
    let bytes = prepared.bootstrap_bytes(limits).unwrap();
    let source = admission.configure(prepared, budget.charge_external(bytes).unwrap(), limits).unwrap();
    RETIRED_BYTES.with(|value| value.set(None));
    drop(source);
    // Production Context::drop retired Configured, imported Value, and raw owner
    // before this observation; enclosing root lease is still charged here.
    assert_eq!(RETIRED_BYTES.with(|value| value.take()), Some(baseline + root_charge));
    assert_eq!(budget.budget().used_bytes(), baseline);
    RETIREMENT_BUDGET.with(|slot| drop(slot.borrow_mut().take()));
    assert_eq!(budget.budget().used_bytes(), baseline - size_of::<OwnedBudget>());
}

#[test]
fn native_bootstrap_c9_raw_cap_is_private_and_legacy_native_domain_unchanged() {
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut admission = native_admission(&budget);
    let actual_root = Arc::clone(&admission.root);
    let phase = admission.reserve_bootstrap_phase(
        budget.charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap()).unwrap(), 0,
    ).unwrap();
    let bytes = BOOTSTRAP_CONFIG_BYTES + 1;
    let raw = budget.charge_external(bytes).unwrap().try_build(|_| Ok(vec![b' '; bytes])).unwrap();
    let before = attempts();
    assert!(matches!(phase.prepare_configuration(raw, budget.charge_external(json::bootstrap_bytes().unwrap()).unwrap()), Err(Error::Capacity)));
    assert_eq!(attempts(), before);
    assert_eq!(actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().used, 1);
    assert!(actual_root.payload().ledger.as_ref().unwrap().lock().unwrap().burned);
    assert!(actual_root.payload().configured.get().is_none());
    drop(admission);
    drop(actual_root);
    // Existing native C9 quote route keeps its caller's original raw-byte cap.
    // This is NOT an oracle for ordinary-serde/Python numeric or duplicate keys.
    let bytes = BOOTSTRAP_CONFIG_BYTES + 1;
    let raw = budget.charge_external(bytes).unwrap().try_build(|_| {
        let mut raw = Vec::with_capacity(bytes);
        raw.extend_from_slice(RAW);
        raw.resize(bytes, b' ');
        Ok(raw)
    }).unwrap();
    let imported = imported_owned(&budget, raw);
    let bytes = bootstrap_bytes(&imported, limits()).unwrap();
    let source = quote(imported, budget.charge_external(bytes).unwrap(), workload(4), limits()).unwrap().construct().unwrap();
    assert_eq!(source.raw_configuration().len(), BOOTSTRAP_CONFIG_BYTES + 1);
    assert_eq!(attempts(), before + 1);
}
