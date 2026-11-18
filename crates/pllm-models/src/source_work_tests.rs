use super::*;
use serde_json::json;

// Independent historical operands: deliberately NOT the specialized error type
// and NOT the production slots list. These are numeric compatibility prices.
fn historical_bootstrap_slots() -> [usize; 27] {
    [
        size_of::<SourceInputLimits>(), size_of::<ConfigLowererLimits>(), size_of::<SourceWorkBootstrap>(),
        2 * size_of::<SourceWorkQuote>(), size_of::<json::Usage>(), size_of::<OpaqueHelpers>(),
        size_of::<SourceWorkSlices>(), 2 * size_of::<ConfigLowererQuote<'_>>(),
        2 * size_of::<crate::source_budget::SourceMetadataEstimate>(),
        2 * size_of::<Result<crate::source_budget::SourceMetadataEstimate, ModelError>>(),
        2 * size_of::<json::Limits>(), 2 * size_of::<json::Resources>(), 2 * size_of::<census::Resources>(),
        2 * size_of::<Result<(ConfigLowererQuote<'_>, SourceWorkQuote), SourceWorkError>>(),
        2 * size_of::<Result<Option<Event<'_>>, json::Error>>(), 2 * size_of::<Event<'_>>(),
        size_of::<(&Value, DecoderWorkload, DecoderExpansionBudget, ConfigLowererLimits,
            SourceInputLimits, &mut [NativeFrame<'_>])>(),
        size_of::<[u64; 8]>(), size_of::<std::slice::Iter<'_, u64>>(),
        size_of::<std::slice::Iter<'_, usize>>(), size_of::<Option<&u64>>(), size_of::<Option<&usize>>(),
        2 * size_of::<Result<u64, SourceWorkError>>(), size_of::<[usize; 2]>(),
        size_of::<&[usize]>(), size_of::<&[u64]>(), 2 * size_of::<Result<usize, SourceWorkError>>(),
    ]
}

fn historical_bootstrap(input: SourceInputLimits, lowerer: ConfigLowererLimits) -> SourceWorkBootstrap {
    let slots = historical_bootstrap_slots();
    let native = Traversal::resources_for_native_slots(17).unwrap();
    let post = census::resources_for_slots(17).unwrap();
    let query = native.logical_workspace_bytes + slots.iter().sum::<usize>() + size_of::<[usize; 27]>();
    let after = post.logical_workspace_bytes + size_of::<SourceWorkQuote>();
    let n = input.max_nodes as u64;
    let p = input.max_payload_bytes as u64;
    let work = input.max_traversal_work as u64 + 13 * (n + 1) * 33 + 2 * n + 2 * p
        + (11 + 9 * 4 + 16 + 3 + 5 + 5) + 10 * p + 32 * (n + 1) + 512
        + lowerer.max_string_bytes.min(input.max_string_bytes) as u64;
    SourceWorkBootstrap { frame_slots: 17, bootstrap_bytes: query.max(after), quote_work: work, requote_work: work }
}

#[test]
fn bootstrap_const_metadata_matches_both_runtime_owners_in_all_fields() {
    assert_eq!(SOURCE_NATIVE_RESOURCES,
        Traversal::resources_for_native_slots(SOURCE_FRAME_SLOTS));
    assert_eq!(SOURCE_CENSUS_RESOURCES,
        census::resources_for_slots(SOURCE_FRAME_SLOTS));
    assert!(SOURCE_NATIVE_RESOURCES.is_ok());
    assert!(SOURCE_CENSUS_RESOURCES.is_ok());
}

// F must be inferred from the constructor item itself, never a fn pointer.
// This is a finite target ABI witness, not a Rust layout guarantee or funding.
fn bootstrap_constructor_item_witness<T, X, Y, F>(constructor: F) -> (usize, usize)
where
    F: FnOnce(X) -> Y,
{
    use crate::{quote_capacity_test_math::Inventory, source_budget::quote_layout};
    use std::{convert::Infallible, mem::{align_of, align_of_val, size_of_val}, ops::ControlFlow};

    assert_eq!(size_of_val(&constructor), 0);
    assert_eq!(align_of_val(&constructor), 1);
    assert_eq!(size_of::<F>(), 0);
    assert_eq!(align_of::<F>(), 1);
    // Whole receiver actual/formal tuples occupy raw Result cells 3 and 4;
    // cells 1 and 2 retain the whole const producer and forwarded operand.
    assert!(size_of::<(Result<T, X>, F)>() <= size_of::<Result<T, X>>());
    assert!(align_of::<(Result<T, X>, F)>() <= align_of::<Result<T, X>>());
    assert!(size_of::<X>() <= size_of::<Result<Infallible, X>>());
    assert!(align_of::<X>() <= align_of::<Result<Infallible, X>>());

    // Enumerate every endpoint independently, including conservative spare
    // Options/raw ControlFlow. No success/error payload replaces a whole cell.
    fn endpoints<T, E>() -> (usize, usize) {
        use crate::source_budget::quote_layout;
        let sizes = [size_of::<T>(), size_of::<Option<T>>(), size_of::<Result<T, E>>(),
            size_of::<ControlFlow<Result<Infallible, E>, T>>(),
            size_of::<Result<Infallible, E>>()];
        let rows = [quote_layout::v::<T>(), quote_layout::v::<Option<T>>(),
            quote_layout::v::<Result<T, E>>(),
            quote_layout::v::<ControlFlow<Result<Infallible, E>, T>>(),
            quote_layout::v::<Result<Infallible, E>>()];
        for (size, row) in sizes.into_iter().zip(rows) {
            assert_eq!(row.bytes, 4usize.checked_mul(size).unwrap());
            assert_eq!(row.max, size);
        }
        let bytes = sizes.into_iter().try_fold(0usize, |sum, size|
            sum.checked_add(4usize.checked_mul(size).unwrap())).unwrap();
        let maximum = sizes.into_iter().max().unwrap();
        let actual = quote_layout::e::<T, E>();
        assert_eq!((actual.bytes, actual.max), (bytes, maximum));
        (bytes, maximum)
    }
    let raw = endpoints::<T, X>();
    let mapped = endpoints::<T, Y>();
    // Actual/formal constructor arguments are full (X,) tuples, not X alone.
    let constructor_arguments = quote_layout::a::<(X,)>();
    assert_eq!(constructor_arguments.bytes, 2 * size_of::<(X,)>());
    assert_eq!(constructor_arguments.max, size_of::<(X,)>());
    assert_eq!(align_of::<(X,)>(), align_of::<X>());
    let call = quote_layout::c::<(usize,), T, X>();
    assert_eq!(call.bytes, 2 * size_of::<(usize,)>() + raw.0);
    assert_eq!(call.max, size_of::<(usize,)>().max(raw.1));
    let map = quote_layout::map::<X, T, Y>();
    assert_eq!(map.bytes, 2 * size_of::<(X,)>() + mapped.0);
    assert_eq!(map.max, size_of::<(X,)>().max(mapped.1));
    // Constructor result and final native/post binding each have their own
    // four cells. Native's binding survives census; sites cannot share them.
    let constructor_local = quote_layout::v::<Y>();
    let binding_local = quote_layout::v::<T>();
    assert_eq!((constructor_local.bytes, constructor_local.max), (4 * size_of::<Y>(), size_of::<Y>()));
    assert_eq!((binding_local.bytes, binding_local.max), (4 * size_of::<T>(), size_of::<T>()));

    // Independent old call/adapter/local census, specialized to THIS Y. For
    // ordinary Y this is the legacy shape, never the bounded profile's payer.
    let mut old = Inventory::default();
    old.call::<(usize,), T, X>(1);
    old.mapped::<X, T, Y>(1);
    old.value::<Y>(1);
    old.value::<T>(1);
    let expected = old.totals();
    let retained = quote_layout::union([call, map, constructor_local, binding_local]);
    assert_eq!((retained.bytes, retained.max), expected);
    // Independent actual nominal witnesses include all endpoints AND the new
    // receiver tuple, constructor item and full formal argument tuple.
    for size in [size_of::<F>(), size_of::<(Result<T, X>, F)>(), size_of::<(X,)>(),
        size_of::<X>(), size_of::<Y>(), size_of::<T>(),
        size_of::<Result<T, X>>(), size_of::<Option<T>>(),
        size_of::<ControlFlow<Result<Infallible, X>, T>>(), size_of::<Result<Infallible, X>>(),
        size_of::<Result<T, Y>>(), size_of::<ControlFlow<Result<Infallible, Y>, T>>(),
        size_of::<Result<Infallible, Y>>()] {
        assert!(size <= expected.1);
    }
    expected
}

#[test]
fn bootstrap_const_bounded_constructor_items_fit_complete_retained_endpoints() {
    let native = bootstrap_constructor_item_witness::<json::Resources, json::Error, _, _>(
        BoundedSourceWorkError::Json);
    let census = bootstrap_constructor_item_witness::<census::Resources, census::Error, _, _>(
        BoundedSourceWorkError::Census);
    let independent = super::independent_quote_capacity();
    assert_eq!((SOURCE_WORK_QUOTE_CONTROL_BYTES, SOURCE_WORK_QUOTE_LAYOUT_MAX), independent);
    assert_eq!((bounded_quote_profile::PROFILE.bytes, bounded_quote_profile::PROFILE.max), independent);
    assert!(native.0.checked_add(census.0).unwrap() <= independent.0);
    for maximum in [native.1, census.1] {
        assert!(maximum <= independent.1);
        assert!(maximum <= crate::MODELS_QUOTE_LAYOUT_MAX);
    }
}

#[test]
fn bootstrap_const_ordinary_constructor_items_fit_complete_legacy_endpoints() {
    // Separate ordinary call/adapter capacity witnesses. No bounded-profile
    // byte total or nominal maximum is used as ordinary payment authority.
    bootstrap_constructor_item_witness::<json::Resources, json::Error, _, _>(SourceWorkError::Json);
    bootstrap_constructor_item_witness::<census::Resources, census::Error, _, _>(SourceWorkError::Census);
}

// Independent pre-cut runtime expression, sharing only the historical numeric
// fixture above, not the production bootstrap macro or const metadata. Keep
// checked operations and refusal order literal, including the twice-work guard.
fn runtime_bootstrap_reference(
    input: SourceInputLimits,
    lowerer: ConfigLowererLimits,
) -> Result<SourceWorkBootstrap, BoundedSourceWorkError> {
    use BoundedSourceWorkError as E;
    if input.max_nodes == 0 || input.max_depth == 0 || input.max_depth > SOURCE_FRAME_SLOTS {
        return Err(E::InputLimit);
    }
    let native = Traversal::resources_for_native_slots(SOURCE_FRAME_SLOTS).map_err(E::Json)?;
    let post = census::resources_for_slots(SOURCE_FRAME_SLOTS).map_err(E::Census)?;
    let slots = historical_bootstrap_slots();
    let bytes = |values: &[usize]| values.iter().try_fold(0usize, |a, &b|
        a.checked_add(b).ok_or(E::Overflow));
    let number = |n| u64::try_from(n).map_err(|_| E::Overflow);
    let add = |a: u64, b| a.checked_add(b).ok_or(E::Overflow);
    let mul = |a: u64, b| a.checked_mul(b).ok_or(E::Overflow);
    let sum = |values: &[u64]| values.iter().try_fold(0u64, |a, &b| add(a, b));
    let control = bytes(&[bytes(&slots)?, std::mem::size_of_val(&slots)])?;
    let query = bytes(&[native.logical_workspace_bytes, control])?;
    let post_phase = bytes(&[post.logical_workspace_bytes, size_of::<SourceWorkQuote>()])?;
    let bootstrap_bytes = query.max(post_phase);
    if bootstrap_bytes > input.max_workspace_bytes { return Err(E::Workspace); }
    let nodes = number(input.max_nodes)?;
    let payload = number(input.max_payload_bytes)?;
    let fields = mul(13, mul(add(nodes, 1)?, 33)?)?;
    let source_passes = add(mul(2, nodes)?, mul(2, payload)?)?;
    let scalar_calls = sum(&[11, 9 * 4, 16, 3, 5, 5])?;
    let diagnostics = add(mul(10, payload)?, mul(32, add(nodes, 1)?)?)?;
    let quote_work = sum(&[
        number(input.max_traversal_work)?, fields, source_passes, scalar_calls,
        diagnostics, 512, number(lowerer.max_string_bytes.min(input.max_string_bytes))?,
    ])?;
    if mul(2, quote_work)? > input.max_total_work { return Err(E::WorkLimit); }
    Ok(SourceWorkBootstrap {
        frame_slots: SOURCE_FRAME_SLOTS, bootstrap_bytes, quote_work, requote_work: quote_work,
    })
}

#[test]
fn both_bootstraps_match_old_runtime_results_and_refusal_chronology() {
    fn normal(input: SourceInputLimits, lowerer: ConfigLowererLimits)
        -> Result<SourceWorkBootstrap, BoundedSourceWorkError>
    {
        bootstrap(input, lowerer).map_err(|error| match error {
            SourceWorkError::Overflow => BoundedSourceWorkError::Overflow,
            SourceWorkError::InputLimit => BoundedSourceWorkError::InputLimit,
            SourceWorkError::Workspace => BoundedSourceWorkError::Workspace,
            SourceWorkError::WorkLimit => BoundedSourceWorkError::WorkLimit,
            SourceWorkError::Json(error) => BoundedSourceWorkError::Json(error),
            SourceWorkError::Census(error) => BoundedSourceWorkError::Census(error),
            SourceWorkError::Source(error) => panic!("bootstrap reached source: {error:?}"),
        })
    }
    let factory = lowerer();
    let price = historical_bootstrap(limits(), factory);
    for depth in [0, 1, SOURCE_FRAME_SLOTS, SOURCE_FRAME_SLOTS + 1, usize::MAX] {
        for workspace in [0, price.bootstrap_bytes - 1, price.bootstrap_bytes, usize::MAX] {
            for work in [0, 2 * price.quote_work - 1, 2 * price.quote_work, u64::MAX] {
                for extreme in 0..5 {
                    let mut input = limits();
                    input.max_depth = depth;
                    input.max_workspace_bytes = workspace;
                    input.max_total_work = work;
                    match extreme {
                        1 => input.max_nodes = 0,
                        2 => input.max_nodes = usize::MAX,
                        3 => input.max_payload_bytes = usize::MAX,
                        4 => input.max_traversal_work = usize::MAX,
                        _ => {}
                    }
                    let expected = runtime_bootstrap_reference(input, factory);
                    assert_eq!(normal(input, factory), expected);
                    assert_eq!(bootstrap_bounded(input, factory), expected);
                }
            }
        }
    }
    // Isolate twice-work overflow after all earlier arithmetic succeeds (64-bit
    // hosts); smaller hosts retain the full width-aware comparison matrix above.
    if let Ok(traversal) = usize::try_from(u64::MAX / 2) {
        let mut input = limits();
        input.max_traversal_work = traversal;
        input.max_total_work = 0;
        let expected = Err(BoundedSourceWorkError::Overflow);
        assert_eq!(runtime_bootstrap_reference(input, factory), expected);
        assert_eq!(normal(input, factory), expected);
        assert_eq!(bootstrap_bounded(input, factory), expected);
    }
}

#[test]
fn bounded_bootstrap_freezes_all_27_numeric_operands_workspace_and_twice_work_checks() {
    for (nodes, payload, string) in [(1, 0, 1), (31, 512, 63), (32768, 1 << 20, 1024)] {
        let mut input = limits();
        input.max_nodes = nodes;
        input.max_payload_bytes = payload;
        let mut lowerer = lowerer();
        lowerer.max_string_bytes = string;
        let expected = historical_bootstrap(input, lowerer);
        for bounded in [false, true] {
            let run = |input| -> Result<SourceWorkBootstrap, &'static str> {
                if bounded {
                    bootstrap_bounded(input, lowerer).map_err(|e| match e {
                        BoundedSourceWorkError::Workspace => "workspace", BoundedSourceWorkError::WorkLimit => "work", _ => "other",
                    })
                } else {
                    bootstrap(input, lowerer).map_err(|e| match e {
                        SourceWorkError::Workspace => "workspace", SourceWorkError::WorkLimit => "work", _ => "other",
                    })
                }
            };
            input.max_workspace_bytes = expected.bootstrap_bytes;
            input.max_total_work = 2 * expected.quote_work;
            assert_eq!(run(input), Ok(expected));
            input.max_total_work -= 1;
            assert_eq!(run(input), Err("work"));
            input.max_workspace_bytes -= 1;
            input.max_total_work = 0;
            assert_eq!(run(input), Err("workspace")); // BEFORE any work arithmetic
        }
    }
}

#[test]
fn bounded_quote_preserves_first_requote_slices_prices_and_exact_work_thresholds() {
    for family in ["qwen2", "qwen3", "llama"] {
        let source = document(family, 2);
        let expected = historical_bootstrap(limits(), lowerer());
        let (_, legacy) = quoted(&source, lowerer(), limits());
        let first = {
            let mut frames = [const { NativeFrame::empty() }; 17];
            quote_bounded(&source, workload(), expansion(), lowerer(), limits(), &mut frames).unwrap().1
        };
        let mut frames = [const { NativeFrame::empty() }; 17];
        let (_, second) = quote_bounded(&source, workload(), expansion(), lowerer(), limits(), &mut frames).unwrap();
        assert_eq!(first.slices(), legacy.slices());
        assert_eq!(second.slices(), legacy.slices());
        assert_eq!(first.resources(), expected);
        assert_eq!(first.slices().quote, expected.quote_work);
        assert_eq!(first.slices().requote, expected.quote_work);
        let s = first.slices();
        let exact = s.quote + s.requote + s.factory + s.cleanup + s.census;
        assert_eq!(first.total_work(), exact);
        for (ceiling, accepted) in [(exact, true), (exact - 1, false)] {
            let mut input = limits(); input.max_total_work = ceiling;
            let mut frames = [const { NativeFrame::empty() }; 17];
            let result = quote_bounded(&source, workload(), expansion(), lowerer(), input, &mut frames);
            if accepted { assert!(result.is_ok()); }
            else { assert!(matches!(result, Err(BoundedSourceWorkError::WorkLimit))); }
        }
    }
}

#[test]
fn bounded_request_checks_epochs_then_ordinary_quote_then_derivation_then_combined_work() {
    let source = document("qwen2", 1);
    let mut frames = [const { NativeFrame::empty() }; 17];
    let (_, base, legacy) = quote_request(&source, workload(), expansion(), lowerer(), limits(),
        &mut frames, request_limits(2)).unwrap();
    let mut frames = [const { NativeFrame::empty() }; 17];
    let (_, bounded_base, bounded) = quote_request_bounded(&source, workload(), expansion(), lowerer(),
        limits(), &mut frames, request_limits(2)).unwrap();
    assert_eq!(legacy, bounded);
    assert_eq!(base.slices(), bounded_base.slices());
    let exact = base.total_work() + legacy.additional_work;
    for (ceiling, accepted) in [(exact, true), (exact - 1, false)] {
        let mut input = limits(); input.max_total_work = ceiling;
        let mut frames = [const { NativeFrame::empty() }; 17];
        let result = quote_request_bounded(&source, workload(), expansion(), lowerer(), input,
            &mut frames, request_limits(2));
        if accepted { assert!(result.is_ok()); }
        else { assert!(matches!(result, Err(BoundedSourceWorkError::WorkLimit))); }
    }
    // Bad epochs beat even an invalid bootstrap/workspace envelope.
    let mut input = limits(); input.max_depth = 0;
    let mut no_frames = [];
    assert!(matches!(quote_request_bounded(&source, workload(), expansion(), lowerer(), input,
        &mut no_frames, request_limits(1)), Err(BoundedSourceWorkError::InputLimit)));
    // Ordinary work refusal precedes overflowing request derivation.
    let mut input = limits(); input.max_total_work = base.total_work() - 1;
    let mut huge = request_limits(2); huge.blocks_per_record = u64::MAX;
    let mut frames = [const { NativeFrame::empty() }; 17];
    assert!(matches!(quote_request_bounded(&source, workload(), expansion(), lowerer(), input,
        &mut frames, huge), Err(BoundedSourceWorkError::WorkLimit)));
    let mut frames = [const { NativeFrame::empty() }; 17];
    assert!(matches!(quote_request_bounded(&source, workload(), expansion(), lowerer(), limits(),
        &mut frames, huge), Err(BoundedSourceWorkError::Overflow)));
}

#[test]
fn bounded_real_metadata_string_and_key_refusals_do_not_allocate_or_reallocate() {
    use crate::checkpoint_requirements_tests::observe_allocations;
    for key in [false, true] {
        let mut source = document("qwen2", 1);
        if key { source.as_object_mut().unwrap().insert("k".repeat(4096), Value::Null); }
        else { source["rms_norm_eps"] = Value::String("9".repeat(4096)); }
        let mut input = limits(); input.max_string_bytes = 8192; input.max_key_bytes = 8192;
        let mut factory = lowerer(); factory.max_string_bytes = 128;
        let mut frames = [const { NativeFrame::empty() }; 17];
        let (error, allocations) = observe_allocations(|| {
            let result: Result<(ConfigLowererQuote<'_>, SourceWorkQuote), BoundedSourceWorkError> =
                quote_bounded(&source, workload(), expansion(), factory, input, &mut frames);
            let error = result.err(); // actual native walk then metadata visitor rejection
            let fixed = crate::source_budget::SelectionFailure::InvalidExpansion.into_bounded_refusal();
            let _ = fixed; // Copy fixed error mapping/drop inside the measured cut
            error
        });
        assert_eq!(allocations, 0);
        assert_eq!(error, Some(BoundedSourceWorkError::Source(SourceQuoteRefusal::InvalidExpansion)));
        let (error, allocations) = observe_allocations(|| {
            ConfigLowererQuote::new_bounded(&source, workload(), expansion(), factory).err()
        });
        assert_eq!(allocations, 0);
        assert_eq!(error, Some(SourceQuoteRefusal::InvalidExpansion));
        // Legacy allocation and exact historical payload are OUTSIDE observation.
        let mut frames = [const { NativeFrame::empty() }; 17];
        match quote(&source, workload(), expansion(), factory, input, &mut frames).err().unwrap() {
            SourceWorkError::Source(ModelError::InvalidConfig(message)) =>
                assert_eq!(message, "decoder source expansion budget exceeded or invalid"),
            other => panic!("unexpected legacy refusal: {other:?}"),
        }
    }
    let source = document("llama", 1);
    let mut frames = [const { NativeFrame::empty() }; 17];
    let (result, allocations) = observe_allocations(|| quote_request_bounded(&source, workload(), expansion(),
        lowerer(), limits(), &mut frames, request_limits(2)));
    assert_eq!(allocations, 0);
    assert!(result.is_ok());
}

#[test]
fn bounded_nominal_results_residuals_and_additive_union_are_not_legacy_reservation_credit() {
    use std::{convert::Infallible, ops::ControlFlow};
    use crate::source_budget::quote_layout;
    fn endpoint<T, X>() -> usize {
        4 * (size_of::<T>() + size_of::<Option<T>>() + size_of::<Result<T, X>>()
            + size_of::<ControlFlow<Result<Infallible, X>, T>>() + size_of::<Result<Infallible, X>>())
    }
    assert_eq!(quote_layout::e::<(ConfigLowererQuote<'static>, SourceWorkQuote), BoundedSourceWorkError>().bytes,
        endpoint::<(ConfigLowererQuote<'static>, SourceWorkQuote), BoundedSourceWorkError>());
    assert_eq!(quote_layout::e::<Option<Event<'static>>, BoundedSourceWorkError>().bytes,
        endpoint::<Option<Event<'static>>, BoundedSourceWorkError>());
    assert_eq!(quote_layout::e::<ConfigLowererQuote<'static>, SourceQuoteRefusal>().bytes,
        endpoint::<ConfigLowererQuote<'static>, SourceQuoteRefusal>());
    let max = crate::MODELS_QUOTE_LAYOUT_MAX;
    for size in [size_of::<SourceQuoteRefusal>(), size_of::<BoundedSourceWorkError>(),
        size_of::<Result<(ConfigLowererQuote<'static>, SourceWorkQuote), BoundedSourceWorkError>>(),
        size_of::<ControlFlow<Result<Infallible, BoundedSourceWorkError>, Option<Event<'static>>>>(),
        size_of::<Result<Infallible, SourceQuoteRefusal>>()] { assert!(max >= size); }
    let total = crate::SOURCE_BUDGET_QUOTE_CONTROL_BYTES + crate::SOURCE_MAPPING_QUOTE_CONTROL_BYTES
        + SOURCE_WORK_QUOTE_CONTROL_BYTES + crate::owned_backing::SOURCE_BACKING_QUOTE_CONTROL_BYTES;
    assert_eq!(crate::MODELS_QUOTE_CONTROL_BYTES, total);
    // Prospective SAME-payer arithmetic only: not permission to query first and
    // fund from the answer, nor a claim about an integrated compiler terminal.
    let prior = 8192usize;
    let retained = 4096usize;
    let peak = retained.checked_add(prior).unwrap().checked_add(total).unwrap();
    assert_eq!(peak - retained - prior, total);
    assert!((peak - 1) - retained - prior < total);
}

#[test]
fn bounded_complete_independent_union_preserves_former_global_max_and_bytes() {
    use std::{convert::Infallible, ops::ControlFlow};
    // Each helper rebuilds its own private-owner/source-site inventory using
    // test-only sizeof arithmetic, not production rows, helpers or subtotals.
    let budget = crate::source_budget::independent_quote_capacity();
    let former_budget = crate::source_budget::independent_quote_capacity_before_nominal();
    let mapping = crate::source_mappings::independent_quote_capacity();
    let work = super::independent_quote_capacity();
    let backing = crate::owned_backing::independent_quote_capacity();
    let bytes = [budget.0, mapping.0, work.0, backing.0].into_iter()
        .try_fold(0usize, usize::checked_add).unwrap();
    let largest = [budget.1, mapping.1, work.1, backing.1].into_iter().max().unwrap();
    assert_eq!(crate::MODELS_QUOTE_CONTROL_BYTES, bytes);
    assert_eq!(crate::MODELS_QUOTE_LAYOUT_MAX, largest);
    assert_eq!((crate::SOURCE_BUDGET_QUOTE_CONTROL_BYTES, crate::SOURCE_BUDGET_QUOTE_LAYOUT_MAX), budget);
    assert_eq!((crate::SOURCE_MAPPING_QUOTE_CONTROL_BYTES, crate::SOURCE_MAPPING_QUOTE_LAYOUT_MAX), mapping);
    assert_eq!((SOURCE_WORK_QUOTE_CONTROL_BYTES, SOURCE_WORK_QUOTE_LAYOUT_MAX), work);
    assert_eq!((crate::owned_backing::SOURCE_BACKING_QUOTE_CONTROL_BYTES,
        crate::owned_backing::SOURCE_BACKING_QUOTE_LAYOUT_MAX), backing);

    // Work's ALREADY present constructor call family independently dominates
    // all five nominal operands, not an arbitrary guessed byte floor. Budget's
    // new witness cannot increase the former actual four-owner maximum.
    type Q = ConfigLowererQuote<'static>;
    type R = SourceQuoteRefusal;
    let constructor_layouts = [size_of::<Q>(), size_of::<Option<Q>>(), size_of::<Result<Q, R>>(),
        size_of::<ControlFlow<Result<Infallible, R>, Q>>(), size_of::<Result<Infallible, R>>()];
    for size in constructor_layouts {
        assert!(work.1 >= size);
        assert!(budget.1 >= size);
    }
    assert_eq!(budget.1, former_budget.1.max(constructor_layouts.into_iter().max().unwrap()));
    let former_largest = [former_budget.1, mapping.1, work.1, backing.1].into_iter().max().unwrap();
    let former_bytes = [former_budget.0, mapping.0, work.0, backing.0].into_iter()
        .try_fold(0usize, usize::checked_add).unwrap();
    assert_eq!(largest, former_largest);
    assert_eq!(bytes, former_bytes); // no duplicated constructor E or Q resident
}

#[test]
fn bounded_independent_capacity_exact_and_one_short_actual_model_leaf_payer_peak() {
    // Concrete retained DOM backing under the existing public backing policy.
    // Unlike the earlier smoke test, no made-up prior/retained byte quantities.
    fn retained_backing(value: &Value) -> usize {
        match value {
            Value::String(text) => text.capacity(),
            Value::Array(values) => values.capacity() * size_of::<Value>()
                + values.iter().map(retained_backing).sum::<usize>(),
            Value::Object(values) => {
                let node = 16 * (size_of::<(String, Value)>() + size_of::<usize>()) + 128;
                values.len().max(1) * node
                    + values.iter().map(|(key, value)| key.capacity() + retained_backing(value)).sum::<usize>()
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => 0,
        }
    }
    let source = document("qwen2", 2);
    let prior = historical_bootstrap(limits(), lowerer()).bootstrap_bytes;
    let mut frames = [const { NativeFrame::empty() }; 17];
    let (model, work) = quote_bounded(&source, workload(), expansion(), lowerer(), limits(), &mut frames).unwrap();
    assert_eq!(work.resources().bootstrap_bytes, prior);
    let backing = retained_backing(&source);
    assert_eq!(backing, crate::owned_backing::checked_json_backing_bytes(&source, usize::MAX).unwrap());
    // Source DOM remains borrowed by model; Q and SWQ headers are retained once.
    // Existing native working reservation is prior, never credit for new pool.
    let retained = std::mem::size_of_val(&source).checked_add(backing).unwrap()
        .checked_add(std::mem::size_of_val(&model)).unwrap()
        .checked_add(std::mem::size_of_val(&work)).unwrap();
    let control = [crate::source_budget::independent_quote_capacity().0,
        crate::source_mappings::independent_quote_capacity().0, super::independent_quote_capacity().0,
        crate::owned_backing::independent_quote_capacity().0].into_iter()
        .try_fold(0usize, usize::checked_add).unwrap();
    let held = retained.checked_add(prior).unwrap();
    let exact = held.checked_add(control).unwrap();
    assert_eq!(exact.checked_sub(held), Some(control));
    assert!(exact.checked_sub(held).unwrap() >= control);
    assert!((exact - 1).checked_sub(held).unwrap() < control);
    // Model-leaf same-payer arithmetic only. This test neither supplies compiler
    // terminal funding nor licenses querying before prospective parent payment.
}

#[test]
fn shared_item_templates_freeze_legacy_edges_controls_and_zero_extra_algorithm_rows() {
    // A source inventory regression, not a claim of compiler-expanded output or
    // target execution. Numeric behavioral oracles above remain independent.
    fn item<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
        source.split_once(start).unwrap().1.split_once(end).unwrap().0
    }
    fn before(body: &str, a: &str, b: &str) {
        assert!(body.find(a).unwrap() < body.find(b).unwrap(), "{a} must precede {b}");
    }
    let source = include_str!("source_work.rs");
    let bootstrap = item(source, "macro_rules! define_bootstrap {", "\ndefine_bootstrap!(");
    assert_eq!(bootstrap.matches("SOURCE_NATIVE_RESOURCES.map_err($error::Json)?").count(), 1);
    assert_eq!(bootstrap.matches("SOURCE_CENSUS_RESOURCES.map_err($error::Census)?").count(), 1);
    assert!(!bootstrap.contains("resources_for_native_slots("));
    assert!(!bootstrap.contains("resources_for_slots("));
    before(bootstrap, "if input.max_nodes == 0", "SOURCE_NATIVE_RESOURCES.map_err");
    before(bootstrap, "SOURCE_NATIVE_RESOURCES.map_err", "SOURCE_CENSUS_RESOURCES.map_err");
    before(bootstrap, "SOURCE_CENSUS_RESOURCES.map_err", "let slots = [");
    assert_eq!(bootstrap.matches("$bytes(").count(), 4);
    assert_eq!(bootstrap.matches("$number(").count(), 4);
    assert_eq!(bootstrap.matches("$mul(").count(), 7);
    assert_eq!(bootstrap.matches("$add(").count(), 4);
    assert_eq!(bootstrap.matches("$sum(").count(), 2);
    before(bootstrap, "if bootstrap_bytes > input.max_workspace_bytes", "let nodes = $number");
    assert!(bootstrap.contains("if $mul(2, quote_work)? > input.max_total_work"));
    assert!(bootstrap.contains("requote_work: quote_work,"));
    let ordinary = item(source, "macro_rules! define_quote {", "\ndefine_quote!(");
    for (name, count) in [("$number(", 11), ("$mul(", 15), ("$add(", 8), ("$sum(", 9),
        ("$bootstrap(", 1), ("ConfigLowererQuote::$new(", 1), ("slices.$total()", 1)] {
        assert_eq!(ordinary.matches(name).count(), count, "{name}");
    }
    before(ordinary, "walk.next_event()", "ConfigLowererQuote::$new(");
    before(ordinary, "let total = slices.$total()?;", "if total > input_limits.max_total_work");
    assert!(ordinary.contains("quote: resources.quote_work,"));
    assert!(ordinary.contains("requote: resources.requote_work,"));
    let request = item(source, "macro_rules! define_quote_request {", "\ndefine_quote_request!(");
    before(request, "if request.epochs != workload.max_new_tokens", "let (model, work) = $quote(");
    before(request, "let (model, work) = $quote(", "let request = $request(");
    before(request, "let request = $request(", "if $add(work.total_work(), request.additional_work)?");
    assert_eq!(request.matches("$quote(").count(), 1);
    assert_eq!(request.matches("$request(").count(), 1);
    for body in [bootstrap, ordinary, request] {
        for forbidden in ["if LEGACY", "if COST", "LA_boot", "LA_quote", "LA_request", "core_quote(",
            "quote_bounded(", "bootstrap_bounded(", "into_model_error", "BoundedSourceWorkError::"] {
            assert!(!body.contains(forbidden), "unexpected runtime mode/wrapper: {forbidden}");
        }
    }
    let budget = include_str!("source_budget.rs");
    let constructor = item(budget, "macro_rules! define_config_lowerer_new {", "\nimpl<'a> ConfigLowererQuote");
    before(constructor, "super::source_mappings::$select(", "expansion.$metadata(");
    before(constructor, "expansion.$metadata(", "checked_json_backing_bytes(");
    assert_eq!(constructor.matches("$select(").count(), 1);
    assert_eq!(constructor.matches(".$metadata(").count(), 1);
    assert!(!constructor.contains("new_bounded("));
    let legacy_error = item(source, "pub enum SourceWorkError {", "\n/// Inactive bounded quotation transport");
    assert!(legacy_error.contains("Source(ModelError)"));
    assert!(legacy_error.contains("Self::Source(_) => \"original source quotation refused\""));
}

// Stage A regression definitions only; not collected or run by this writer.
fn request_limits(epochs: u64) -> RequestSourceLimits {
    RequestSourceLimits { epochs, control_bytes: 4096, blocks_per_record: 4096,
        blocks_total: 21845,
        source_domain_bytes: b"pllm.replicated-decoder.source-descriptors.v1".len() as u64,
        row_energy_domain_bytes: b"public-row-l1-energy/v1".len() as u64,
        norm_domain_bytes: b"pllm.replicated-decoder.public-source-block-norms.v1".len() as u64,
        combined_domain_bytes: b"pllm.replicated-decoder.norm-certified-source.v1".len() as u64 }
}

#[test]
fn request_scalar_bounds_cover_every_admitted_epoch_without_prefill_multiplicity_guess() {
    let source = document("qwen3", 2);
    for epochs in 1..=8 {
        let mut workload = workload();
        workload.max_new_tokens = epochs;
        let model = ConfigLowererQuote::new(&source, workload, expansion(), lowerer()).unwrap();
        let metadata = model.metadata();
        let q = request_source_work(metadata, request_limits(epochs)).unwrap();
        assert_eq!(q.operations, epochs * metadata.operations_per_phase as u64);
        assert_eq!(q.states, epochs * 8);
        assert_eq!(q.references, 5 * q.operations);
        assert_eq!(q.max_identifier_bytes, 64);
        assert_eq!(q.source_key_bytes, metadata.retained_string_bytes as u64);
        assert_eq!(q.norm_key_bytes, q.source_key_bytes);
        assert_eq!(q.tensors, 2 * q.operations_per_epoch);
        assert_eq!(q.dimensions, 2 * q.tensors);
        assert_eq!(q.blocks, (4096 * q.norms).min(21845));
        assert_eq!(q.dispatch_work, 64 * (q.operations + epochs + 1));
        assert_eq!(q.census_work, 3456 * q.operations);
    }
}

#[test]
fn request_quote_exact_and_one_work_short_refuse_before_model_factory() {
    let source = document("qwen2", 1);
    let before = crate::source_budget::factory_attempts();
    let mut frames = [const { NativeFrame::empty() }; 17];
    let (_, base, request) = quote_request(&source, workload(), expansion(), lowerer(), limits(),
        &mut frames, request_limits(2)).unwrap();
    let exact = base.total_work() + request.additional_work;
    for (ceiling, accepted) in [(exact, true), (exact - 1, false)] {
        let mut input = limits();
        input.max_total_work = ceiling;
        let mut frames = [const { NativeFrame::empty() }; 17];
        let result = quote_request(&source, workload(), expansion(), lowerer(), input,
            &mut frames, request_limits(2));
        assert_eq!(result.is_ok(), accepted);
    }
    assert_eq!(crate::source_budget::factory_attempts(), before);
}

#[test]
fn request_scalar_overflow_and_unadmitted_recipe_do_not_fabricate_bounds() {
    let source = document("llama", 1);
    let metadata = ConfigLowererQuote::new(&source, workload(), expansion(), lowerer()).unwrap().metadata();
    for epochs in [0, 9, u64::MAX] {
        assert!(request_source_work(metadata, request_limits(epochs)).is_err());
    }
    let mut huge = metadata;
    huge.operations_per_phase = usize::MAX;
    assert!(request_source_work(huge, request_limits(8)).is_err());
    let mut unadmitted = metadata;
    unadmitted.input_references_per_phase = None;
    assert!(request_source_work(unadmitted, request_limits(2)).is_err());
    let mut no_identifier_proof = metadata;
    no_identifier_proof.max_identifier_bytes = 0;
    assert!(request_source_work(no_identifier_proof, request_limits(2)).is_err());
    let mut huge_blocks = request_limits(2);
    huge_blocks.blocks_per_record = u64::MAX;
    assert!(request_source_work(metadata, huge_blocks).is_err());
}

#[test]
fn request_constructor_hash_quote_includes_optional_energy_value_and_whole_norm_key_search() {
    let source = document("qwen2", 1);
    let metadata = ConfigLowererQuote::new(&source, workload(), expansion(), lowerer()).unwrap().metadata();
    let limits = request_limits(2);
    let q = request_source_work(metadata, limits).unwrap();
    assert_eq!(q.source_hash_bytes, limits.source_domain_bytes + 8 + q.source_key_bytes
        + 8 * q.dimensions + q.tensors * (91 + 16 + limits.row_energy_domain_bytes));
    assert_eq!(q.norm_hash_bytes, limits.norm_domain_bytes + 8 + q.norm_key_bytes
        + 40 * q.norms + 48 * q.blocks);
    assert_eq!(q.combined_hash_bytes, limits.combined_domain_bytes + 64);
    let keys = 2 * q.source_key_bytes + (q.tensors + 1) * q.norm_key_bytes;
    assert_eq!(q.constructor_record_visits, 3 * q.tensors + 3 * q.norms);
    assert_eq!(q.constructor_work, 448 + 64 * q.constructor_control_events + 16 * keys
        + q.source_hash_bytes + q.norm_hash_bytes + q.combined_hash_bytes);
}

#[test]
fn request_opt_in_does_not_change_generic_factory_plan_or_digest() {
    let source = document("llama", 1);
    let (generic, _) = quoted(&source, lowerer(), limits());
    let mut frames = [const { NativeFrame::empty() }; 17];
    let (request, _, _) = quote_request(&source, workload(), expansion(), lowerer(), limits(),
        &mut frames, request_limits(2)).unwrap();
    let generic = generic.construct().unwrap();
    let request = request.construct().unwrap();
    assert_eq!(generic, request);
    assert_eq!(generic.digest(), request.digest());
}

#[test]
fn source_control_quotes_partition_unit1_without_shared_factory_credit() {
    let seed = source_finalize_seed_quote(SourceFinalizeBounds {
        protected_header: SourceControlBounds { visits: 2, logical_slot_bytes: 3 },
        quote: SourceControlBounds { visits: 5, logical_slot_bytes: 7 },
        debit_refusal: SourceControlBounds { visits: 11, logical_slot_bytes: 13 },
    }).unwrap();
    assert_eq!(seed, SourceControlQuote {
        helper: SourceHelperKind::SourceFinalize,
        helper_calls: 1,
        visits: 18,
        potential_bytes: 46,
    });
    assert_eq!(seed.total_work().unwrap(), 65);
    let tail = source_backing_tail_quote(SourceBackingBounds { q_pub: 17, q_dir: 19 })
        .unwrap();
    assert_eq!(tail, SourceControlQuote {
        helper: SourceHelperKind::SourceBackingRetire,
        helper_calls: 1,
        visits: 0,
        potential_bytes: 72,
    });
    assert_eq!(tail.total_work().unwrap(), 73);
}

#[test]
fn source_control_zero_and_minimum_bounds_still_quote_one_helper_each() {
    let seed = source_finalize_seed_quote(SourceFinalizeBounds::default()).unwrap();
    let tail = source_backing_tail_quote(SourceBackingBounds::default()).unwrap();
    for quote in [seed, tail] {
        assert_eq!(quote.helper_calls, 1);
        assert_eq!(quote.visits, 0);
        assert_eq!(quote.potential_bytes, 0);
        assert_eq!(quote.total_work().unwrap(), 1);
    }
    for bounds in [
        SourceBackingBounds { q_pub: 1, q_dir: 0 },
        SourceBackingBounds { q_pub: 0, q_dir: 1 },
    ] {
        assert_eq!(source_backing_tail_quote(bounds).unwrap().total_work().unwrap(), 3);
    }
    for phase in 0..3 {
        let one = SourceControlBounds { visits: 1, logical_slot_bytes: 1 };
        let mut bounds = SourceFinalizeBounds::default();
        match phase {
            0 => bounds.protected_header = one,
            1 => bounds.quote = one,
            _ => bounds.debit_refusal = one,
        }
        assert_eq!(source_finalize_seed_quote(bounds).unwrap().total_work().unwrap(), 4);
    }
}

#[test]
fn source_control_quotes_check_bound_addition_multiplication_and_total() {
    assert!(matches!(source_backing_tail_quote(SourceBackingBounds {
        q_pub: usize::MAX, q_dir: 1,
    }), Err(SourceWorkError::Overflow)));
    for visits in [false, true] {
        let control = |n| SourceControlBounds {
            visits: if visits { n } else { 0 },
            logical_slot_bytes: if visits { 0 } else { n },
        };
        assert!(matches!(source_finalize_seed_quote(SourceFinalizeBounds {
            protected_header: control(usize::MAX),
            quote: control(1),
            debit_refusal: SourceControlBounds::default(),
        }), Err(SourceWorkError::Overflow)));
    }
    // usize->u64 conversion has no failing input on <=64-bit targets. Keep
    // the conversion oracle explicit rather than pretending overflow occurred.
    match u64::try_from(usize::MAX) {
        Ok(expected) => assert_eq!(number(usize::MAX).unwrap(), expected),
        Err(_) => assert!(matches!(number(usize::MAX), Err(SourceWorkError::Overflow))),
    }
    if let Ok(bytes) = usize::try_from(u64::MAX / 2 + 1) {
        assert!(matches!(source_backing_tail_quote(SourceBackingBounds {
            q_pub: bytes, q_dir: 0,
        }), Err(SourceWorkError::Overflow)));
        assert!(matches!(source_finalize_seed_quote(SourceFinalizeBounds {
            quote: SourceControlBounds { visits: 0, logical_slot_bytes: bytes },
            ..SourceFinalizeBounds::default()
        }), Err(SourceWorkError::Overflow)));
    }
    if let Ok(bytes) = usize::try_from(u64::MAX / 2) {
        assert_eq!(source_backing_tail_quote(SourceBackingBounds {
            q_pub: bytes, q_dir: 0,
        }).unwrap().total_work().unwrap(), u64::MAX);
        assert!(matches!(source_finalize_seed_quote(SourceFinalizeBounds {
            protected_header: SourceControlBounds { visits: 1, logical_slot_bytes: bytes },
            ..SourceFinalizeBounds::default()
        }), Err(SourceWorkError::Overflow)));
    }
    let partition = SourceControlQuote {
        helper: SourceHelperKind::SourceFinalize,
        helper_calls: 1,
        visits: u64::MAX,
        potential_bytes: 0,
    };
    assert!(matches!(partition.total_work(), Err(SourceWorkError::Overflow)));
    assert!(matches!(SourceControlQuote { visits: 0, potential_bytes: u64::MAX,
        ..partition }.total_work(), Err(SourceWorkError::Overflow)));
}

#[test]
fn default_source_controls_do_not_change_legacy_factory_quote_or_helpers() {
    let source = document("llama", 1);
    let attempts = crate::source_budget::factory_attempts();
    let (_, before) = quoted(&source, lowerer(), limits());
    let _seed = source_finalize_seed_quote(SourceFinalizeBounds::default()).unwrap();
    let _tail = source_backing_tail_quote(SourceBackingBounds::default()).unwrap();
    let (_, after) = quoted(&source, lowerer(), limits());
    assert_eq!(before.resources(), after.resources());
    assert_eq!(before.slices(), after.slices());
    assert_eq!(before.total_work(), after.total_work());
    assert_eq!(before.opaque_helpers(), after.opaque_helpers());
    assert_eq!(crate::source_budget::factory_attempts(), attempts);
    // New control quotes have no serialization and are not fields of the
    // legacy SourceWorkQuote/OpaqueHelpers or a model's digest representation.
}

#[test]
fn source_norm_check_quote_exact_unit1_partition_and_zero_helper_only() {
    for (bounds, potential_bytes) in [
        (SourceNormCheckBounds::default(), 0),
        (SourceNormCheckBounds { logical_slot_bytes: 3, admitted_import_bytes: 7 }, 20),
        (SourceNormCheckBounds { logical_slot_bytes: 1, admitted_import_bytes: 0 }, 2),
        (SourceNormCheckBounds { logical_slot_bytes: 0, admitted_import_bytes: 1 }, 2),
    ] {
        let quote = source_norm_check_quote(bounds).unwrap();
        assert_eq!(quote, SourceControlQuote {
            helper: SourceHelperKind::SourceFinalize,
            helper_calls: 1,
            visits: 0,
            potential_bytes,
        });
        assert_eq!(quote.total_work().unwrap(), 1 + potential_bytes);
    }
    // Numeric fixtures carry no permit and do not certify a clone/check body.
}

#[test]
fn source_norm_check_quote_near_max_and_checked_multiply_add_overflow() {
    if let Ok(bytes) = usize::try_from(u64::MAX / 2) {
        for bounds in [
            SourceNormCheckBounds { logical_slot_bytes: bytes, admitted_import_bytes: 0 },
            SourceNormCheckBounds { logical_slot_bytes: 0, admitted_import_bytes: bytes },
        ] {
            assert_eq!(source_norm_check_quote(bounds).unwrap().total_work().unwrap(), u64::MAX);
        }
        // Each product fits, but adding the two potential-byte terms does not.
        assert!(matches!(source_norm_check_quote(SourceNormCheckBounds {
            logical_slot_bytes: bytes, admitted_import_bytes: 1,
        }), Err(SourceWorkError::Overflow)));
    }
    if let Ok(bytes) = usize::try_from(u64::MAX / 2 + 1) {
        for bounds in [
            SourceNormCheckBounds { logical_slot_bytes: bytes, admitted_import_bytes: 0 },
            SourceNormCheckBounds { logical_slot_bytes: 0, admitted_import_bytes: bytes },
        ] {
            assert!(matches!(source_norm_check_quote(bounds), Err(SourceWorkError::Overflow)));
        }
    }
}

#[test]
fn source_norm_check_quote_host_width_conversion_and_extremes_match_checked_oracle() {
    for (slots, import) in [(usize::MAX, 0), (0, usize::MAX), (usize::MAX, usize::MAX)] {
        let expected = u64::try_from(slots).ok()
            .and_then(|s| s.checked_mul(2))
            .and_then(|s| u64::try_from(import).ok()
                .and_then(|b| b.checked_mul(2))
                .and_then(|b| s.checked_add(b)))
            .and_then(|potential| potential.checked_add(1));
        let actual = source_norm_check_quote(SourceNormCheckBounds {
            logical_slot_bytes: slots,
            admitted_import_bytes: import,
        });
        match expected {
            Some(total) => assert_eq!(actual.unwrap().total_work().unwrap(), total),
            None => assert!(matches!(actual, Err(SourceWorkError::Overflow))),
        }
    }
}

#[test]
fn source_key_grant_quote_zero_and_each_field_follow_formula() {
    for (bounds, helper_calls, visits, potential_bytes) in [
        (SourceKeyGrantBounds::default(), 2, 0, 0),
        (SourceKeyGrantBounds { key_calls: 3, ..SourceKeyGrantBounds::default() }, 5, 0, 0),
        (SourceKeyGrantBounds { key_slot_bytes: 7, ..SourceKeyGrantBounds::default() }, 2, 0, 0),
        (SourceKeyGrantBounds { refusal_slot_bytes: 11, ..SourceKeyGrantBounds::default() }, 2, 0, 22),
        (SourceKeyGrantBounds { import_ceiling_bytes: 13, ..SourceKeyGrantBounds::default() }, 2, 13, 52),
        (SourceKeyGrantBounds { key_calls: 3, key_slot_bytes: 7,
            ..SourceKeyGrantBounds::default() }, 5, 0, 42),
        (SourceKeyGrantBounds { refusal_slot_bytes: 11, import_ceiling_bytes: 13,
            ..SourceKeyGrantBounds::default() }, 2, 13, 74),
    ] {
        let quote = source_key_grant_quote(bounds).unwrap();
        assert_eq!(quote, SourceControlQuote {
            helper: SourceHelperKind::SourceFinalize,
            helper_calls, visits, potential_bytes,
        });
        assert_eq!(quote.total_work().unwrap(), helper_calls + visits + potential_bytes);
    }
}

#[test]
fn source_key_grant_quote_exact_small_case_and_helper_partition() {
    let quote = source_key_grant_quote(SourceKeyGrantBounds {
        key_calls: 3, key_slot_bytes: 5, refusal_slot_bytes: 7, import_ceiling_bytes: 11,
    }).unwrap();
    assert_eq!(quote, SourceControlQuote {
        helper: SourceHelperKind::SourceFinalize,
        helper_calls: 5,
        visits: 11,
        potential_bytes: 88,
    });
    assert_eq!(quote.total_work().unwrap(), 104);
    // Three key helpers, terminal-entry X, retained-importer-retirement R.
    assert_eq!(quote.helper_calls, 3 + 1 + 1);
    assert_eq!(quote.total_work().unwrap(), 3 * (1 + 2 * 5) + 2 * 11
        + (1 + 3 * 11) + (1 + 2 * 7));
}

#[test]
fn source_key_grant_quote_checks_helper_addition_boundary() {
    if let Ok(calls) = usize::try_from(u64::MAX - 2) {
        assert_eq!(source_key_grant_quote(SourceKeyGrantBounds {
            key_calls: calls, ..SourceKeyGrantBounds::default()
        }).unwrap().total_work().unwrap(), u64::MAX);
    }
    for calls in [u64::MAX - 1, u64::MAX] {
        if let Ok(calls) = usize::try_from(calls) {
            assert!(matches!(source_key_grant_quote(SourceKeyGrantBounds {
                key_calls: calls, ..SourceKeyGrantBounds::default()
            }), Err(SourceWorkError::Overflow)));
        }
    }
}

#[test]
fn source_key_grant_quote_checks_key_product_and_doubling_boundaries() {
    for (calls, slots) in [(u64::MAX / 2 + 1, 2), (1_u64 << 32, 1_u64 << 31)] {
        if let (Ok(calls), Ok(slots)) = (usize::try_from(calls), usize::try_from(slots)) {
            assert!(matches!(source_key_grant_quote(SourceKeyGrantBounds {
                key_calls: calls, key_slot_bytes: slots, ..SourceKeyGrantBounds::default()
            }), Err(SourceWorkError::Overflow)));
        }
    }
    // Also exercises doubled-product overflow on 32-bit hosts.
    assert!(matches!(source_key_grant_quote(SourceKeyGrantBounds {
        key_calls: usize::MAX, key_slot_bytes: usize::MAX,
        ..SourceKeyGrantBounds::default()
    }), Err(SourceWorkError::Overflow)));
}

#[test]
fn source_key_grant_quote_checks_import_product_boundary() {
    if let Ok(import) = usize::try_from(u64::MAX / 4 + 1) {
        assert!(matches!(source_key_grant_quote(SourceKeyGrantBounds {
            import_ceiling_bytes: import, ..SourceKeyGrantBounds::default()
        }), Err(SourceWorkError::Overflow)));
    }
}

#[test]
fn source_key_grant_quote_checks_refusal_product_boundary() {
    if let Ok(slots) = usize::try_from(u64::MAX / 2 + 1) {
        assert!(matches!(source_key_grant_quote(SourceKeyGrantBounds {
            refusal_slot_bytes: slots, ..SourceKeyGrantBounds::default()
        }), Err(SourceWorkError::Overflow)));
    }
}

#[test]
fn source_key_grant_quote_checks_potential_sum_and_total_tally() {
    if let Ok(import) = usize::try_from(u64::MAX / 4) {
        // Individual products fit; their potential-byte sum does not.
        assert!(matches!(source_key_grant_quote(SourceKeyGrantBounds {
            import_ceiling_bytes: import, refusal_slot_bytes: 2,
            ..SourceKeyGrantBounds::default()
        }), Err(SourceWorkError::Overflow)));
    }
    if let Ok(slots) = usize::try_from(u64::MAX / 2) {
        // Potential bytes fit; adding the two mandatory helpers does not.
        assert!(matches!(source_key_grant_quote(SourceKeyGrantBounds {
            refusal_slot_bytes: slots, ..SourceKeyGrantBounds::default()
        }), Err(SourceWorkError::Overflow)));
        assert_eq!(source_key_grant_quote(SourceKeyGrantBounds {
            refusal_slot_bytes: slots - 1, ..SourceKeyGrantBounds::default()
        }).unwrap().total_work().unwrap(), u64::MAX - 1);
    }
}

#[test]
fn source_key_grant_quote_host_width_conversion_and_extremes_match_checked_oracle() {
    for (calls, key, refusal, import) in [
        (usize::MAX, 0, 0, 0), (0, usize::MAX, 0, 0),
        (0, 0, usize::MAX, 0), (0, 0, 0, usize::MAX),
        (usize::MAX, usize::MAX, usize::MAX, usize::MAX),
    ] {
        let expected = u64::try_from(calls).ok().and_then(|t|
            u64::try_from(key).ok().and_then(|s|
                u64::try_from(refusal).ok().and_then(|r|
                    u64::try_from(import).ok().and_then(|m| {
                        let helpers = t.checked_add(2)?;
                        let potential = t.checked_mul(s)?.checked_mul(2)?
                            .checked_add(m.checked_mul(4)?)?
                            .checked_add(r.checked_mul(2)?)?;
                        helpers.checked_add(m)?.checked_add(potential)
                    }))));
        let actual = source_key_grant_quote(SourceKeyGrantBounds {
            key_calls: calls, key_slot_bytes: key, refusal_slot_bytes: refusal,
            import_ceiling_bytes: import,
        });
        match expected {
            Some(total) => assert_eq!(actual.unwrap().total_work().unwrap(), total),
            None => assert!(matches!(actual, Err(SourceWorkError::Overflow))),
        }
    }
}

fn document(family: &str, layers: u64) -> Value {
    json!({"model_type":family,"num_hidden_layers":layers,"hidden_size":4,
        "intermediate_size":8,"num_attention_heads":2,"num_key_value_heads":1,
        "head_dim":2,"vocab_size":7,"max_position_embeddings":16,
        "hidden_act":"silu","rms_norm_eps":0.000001,"rope_theta":10000,
        "tie_word_embeddings":true,"attention_bias":false,"attention_dropout":0.0,
        "use_sliding_window":false,"use_cache":true,"max_window_layers":layers})
}
fn workload() -> DecoderWorkload {
    DecoderWorkload {
        batch: 1,
        max_input_tokens: 4,
        max_new_tokens: 2,
    }
}
fn expansion() -> DecoderExpansionBudget {
    DecoderExpansionBudget {
        max_layers: 8,
        max_feature_width: 128,
        max_attention_heads: 8,
        max_vocabulary: 128,
        max_tensor_elements: 32768,
    }
}
fn lowerer() -> ConfigLowererLimits {
    ConfigLowererLimits {
        max_operations_per_phase: 512,
        max_string_bytes: 1024,
        max_attribute_nodes: 1 << 20,
        max_retained_strings: 1 << 20,
        max_factory_bytes: 64 << 20,
    }
}
fn limits() -> SourceInputLimits {
    SourceInputLimits {
        max_nodes: 32768,
        max_payload_bytes: 1 << 20,
        max_string_bytes: 1024,
        max_key_bytes: 1024,
        max_depth: 17,
        max_traversal_work: 1 << 24,
        max_total_work: u64::MAX,
        max_workspace_bytes: 1 << 20,
    }
}

fn quoted(
    source: &Value,
    factory: ConfigLowererLimits,
    input: SourceInputLimits,
) -> (ConfigLowererQuote<'_>, SourceWorkQuote) {
    bootstrap(input, factory).unwrap();
    let mut frames = [const { NativeFrame::empty() }; 17];
    quote(source, workload(), expansion(), factory, input, &mut frames).unwrap()
} // Actual pool retires before caller constructs the model; no drop_non_drop.

// Independent recursive test oracle; production uses only the shared native
// cursor. Number Display is the explicitly qualified scalar-Number contract.
fn json_oracle(value: &Value) -> (usize, usize, usize) {
    let (mut nodes, mut payload, mut depth) = (1, 0, 1);
    let mut child = |value: &Value| {
        let (n, b, d) = json_oracle(value);
        nodes += n;
        payload += b;
        depth = depth.max(d + 1);
    };
    match value {
        Value::Array(values) => {
            for value in values {
                child(value);
            }
        }
        Value::Object(values) => {
            for value in values.values() {
                child(value);
            }
            payload += values.keys().map(String::len).sum::<usize>();
        }
        Value::String(value) => payload += value.len(),
        Value::Number(value) => payload += value.to_string().len(),
        _ => {}
    }
    (nodes, payload, depth)
}

#[test]
fn registered_factories_match_original_byte_lowerers_and_independent_census() {
    for family in ["llama", "qwen2", "qwen3"] {
        for layers in [1, 2, 3] {
            let source = document(family, layers);
            let expected = crate::lower_model_json_with_budget(
                &serde_json::to_vec(&source).unwrap(),
                workload(),
                expansion(),
            )
            .unwrap();
            let prepaid = bootstrap(limits(), lowerer()).unwrap();
            assert_eq!(prepaid.frame_slots, 17);
            let first = {
                let mut frames = [const { NativeFrame::empty() }; 17];
                let (_captured, work) = quote(
                    &source,
                    workload(),
                    expansion(),
                    lowerer(),
                    limits(),
                    &mut frames,
                )
                .unwrap();
                assert_eq!(work.input_usage().nodes, json_oracle(&source).0);
                assert_eq!(work.input_usage().bytes, json_oracle(&source).1);
                assert_eq!(work.input_usage().depth, json_oracle(&source).2);
                work
            }; // first pool retired BEFORE the second phase
            let (captured, work) = {
                let mut frames = [const { NativeFrame::empty() }; 17];
                quote(
                    &source,
                    workload(),
                    expansion(),
                    lowerer(),
                    limits(),
                    &mut frames,
                )
                .unwrap()
            };
            assert_eq!(first.total_work(), work.total_work());
            assert_eq!(work.slices().quote, prepaid.quote_work);
            assert_eq!(work.slices().requote, prepaid.requote_work);
            assert_eq!(work.slices().total_work().unwrap(), work.total_work());
            let retained = captured.metadata().retained_metadata_bytes;
            let plan = captured.construct().unwrap();
            assert_eq!(plan, expected);
            assert_eq!(plan.digest(), expected.digest());
            let mut frames = [const { NativeFrame::empty() }; 17];
            let mut owner_census =
                census::Census::new(&mut frames, work.post_census_limits()).unwrap();
            let report = owner_census.plan(&plan).unwrap();
            assert!(report.backing_bytes() <= retained);
            assert_eq!(
                report.backing_bytes(),
                plan.checked_owned_backing_bytes(lowerer().max_factory_bytes)
                    .unwrap()
            );
            assert!(report.usage().work as u64 <= work.census_work());
            assert!(report.usage().work <= work.post_census_limits().max_work);
            // Independent DTO/node oracle, not the quote's own phase fields.
            let nodes: usize = [&plan.prefill, &plan.decode]
                .into_iter()
                .flat_map(|graph| &graph.operations)
                .map(|op| json_oracle(&op.attributes).0)
                .sum();
            assert_eq!(report.usage().json.nodes, nodes);
            assert!(nodes <= work.post_census_limits().max_json_nodes);
        }
    }
}

#[test]
fn invalid_epsilon_proves_query_does_not_construct_to_discover_work() {
    let mut source = document("llama", 1);
    source["rms_norm_eps"] = json!("not a decimal");
    let attempts = crate::source_budget::factory_attempts();
    let (captured, work) = quoted(&source, lowerer(), limits());
    assert_eq!(crate::source_budget::factory_attempts(), attempts);
    assert!(work.opaque_helpers().decimal_parse_calls > 0);
    assert!(work.opaque_helpers().decimal_parse_input_bytes > 0);
    let expected = crate::lower_model_json_with_budget(
        &serde_json::to_vec(&source).unwrap(),
        workload(),
        expansion(),
    )
    .unwrap_err();
    assert_eq!(captured.construct().unwrap_err(), expected);
    assert_eq!(crate::source_budget::factory_attempts(), attempts + 1);
}

#[test]
fn exact_and_one_short_total_include_both_queries_without_lending_slack() {
    let source = document("qwen3", 2);
    let work = {
        bootstrap(limits(), lowerer()).unwrap();
        let mut frames = [const { NativeFrame::empty() }; 17];
        quote(
            &source,
            workload(),
            expansion(),
            lowerer(),
            limits(),
            &mut frames,
        )
        .unwrap()
        .1
    };
    let mut exact = limits();
    exact.max_total_work = work.total_work();
    let (captured, accepted) = quoted(&source, lowerer(), exact);
    assert_eq!(accepted.total_work(), exact.max_total_work);
    let mut short = exact;
    short.max_total_work -= 1;
    let attempts = crate::source_budget::factory_attempts();
    {
        bootstrap(short, lowerer()).unwrap();
        let mut frames = [const { NativeFrame::empty() }; 17];
        assert!(matches!(
            quote(
                &source,
                workload(),
                expansion(),
                lowerer(),
                short,
                &mut frames
            ),
            Err(SourceWorkError::WorkLimit)
        ));
    }
    assert_eq!(crate::source_budget::factory_attempts(), attempts);
    assert!(captured.construct().is_ok());
    assert_eq!(accepted.slices().quote, accepted.slices().requote);
    assert!(accepted.slices().factory > 0 && accepted.slices().cleanup > 0);
}

#[test]
fn bootstrap_precedes_array_and_checks_actual_pool_size() {
    let source = document("llama", 1);
    let quoted = bootstrap(limits(), lowerer()).unwrap();
    assert!(quoted.bootstrap_bytes >= 17 * size_of::<NativeFrame<'_>>());
    let mut short = limits();
    short.max_workspace_bytes = quoted.bootstrap_bytes - 1;
    assert!(matches!(
        bootstrap(short, lowerer()),
        Err(SourceWorkError::Workspace)
    ));
    // Only now construct the quoted fixed pool. No unpriced Vec/capacity proxy.
    let mut frames = [const { NativeFrame::empty() }; 17];
    assert!(quote(
        &source,
        workload(),
        expansion(),
        lowerer(),
        limits(),
        &mut frames
    )
    .is_ok());
    assert!(matches!(
        quote(
            &source,
            workload(),
            expansion(),
            lowerer(),
            limits(),
            &mut frames[..16]
        ),
        Err(SourceWorkError::Workspace)
    ));
    let mut larger = [const { NativeFrame::empty() }; 18];
    assert!(matches!(
        quote(
            &source,
            workload(),
            expansion(),
            lowerer(),
            limits(),
            &mut larger
        ),
        Err(SourceWorkError::Workspace)
    ));
}

#[test]
fn input_caps_fail_closed_then_workspace_reuses_for_different_root() {
    let first = document("llama", 1);
    let second = document("qwen2", 2);
    bootstrap(limits(), lowerer()).unwrap();
    let (captured, work) = {
        let mut frames = [const { NativeFrame::empty() }; 17];
        for case in 0..5 {
            let mut cap = limits();
            match case {
                0 => cap.max_nodes = 1,
                1 => cap.max_payload_bytes = 0,
                2 => cap.max_string_bytes = 0,
                3 => cap.max_key_bytes = 0,
                _ => cap.max_traversal_work = 0,
            }
            assert!(matches!(
                quote(&first, workload(), expansion(), lowerer(), cap, &mut frames),
                Err(SourceWorkError::Json(_))
            ));
        }
        quote(
            &second,
            workload(),
            expansion(),
            lowerer(),
            limits(),
            &mut frames,
        )
        .unwrap()
    };
    assert_eq!(work.input_usage().nodes, json_oracle(&second).0);
    assert!(captured.construct().is_ok());
    // Earlier source owners deliberately remain alive through pool reuse.
}

#[test]
fn legacy_depth_zero_sixteen_and_native_one_seventeen_agree() {
    for nesting in [14, 15, 16] {
        let mut source = document("llama", 1);
        let mut extra = Value::Null;
        for _ in 0..nesting {
            extra = Value::Array(vec![extra]);
        }
        source["extra"] = extra;
        let depth = json_oracle(&source).2;
        bootstrap(limits(), lowerer()).unwrap();
        let mut frames = [const { NativeFrame::empty() }; 17];
        let result = quote(
            &source,
            workload(),
            expansion(),
            lowerer(),
            limits(),
            &mut frames,
        );
        if depth <= 17 {
            assert!(result.is_ok());
        } else {
            assert!(matches!(
                result,
                Err(SourceWorkError::Json(json::Error::DepthLimit))
            ));
        }
    }
}

#[test]
fn overflow_and_bootstrap_work_refuse_before_workspace_or_factory() {
    let mut cap = limits();
    cap.max_nodes = usize::MAX;
    assert!(matches!(
        bootstrap(cap, lowerer()),
        Err(SourceWorkError::Overflow)
    ));
    let mut cap = limits();
    cap.max_total_work = 0;
    assert!(matches!(
        bootstrap(cap, lowerer()),
        Err(SourceWorkError::WorkLimit)
    ));
    let mut cap = limits();
    cap.max_depth = 18;
    assert!(matches!(
        bootstrap(cap, lowerer()),
        Err(SourceWorkError::InputLimit)
    ));
    let slices = SourceWorkSlices {
        quote: u64::MAX,
        requote: 1,
        factory: 0,
        cleanup: 0,
        census: 0,
    };
    assert!(matches!(
        slices.total_work(),
        Err(SourceWorkError::Overflow)
    ));
}

#[test]
fn actual_spare_backing_and_utf8_are_not_zero_or_caller_baselines() {
    let mut compact = document("llama", 1);
    compact["unknown"] = Value::String(String::from("λ🦀"));
    let compact_bytes =
        crate::owned_backing::checked_json_backing_bytes(&compact, lowerer().max_factory_bytes)
            .unwrap();
    let compact_factory = {
        bootstrap(limits(), lowerer()).unwrap();
        let mut frames = [const { NativeFrame::empty() }; 17];
        quote(
            &compact,
            workload(),
            expansion(),
            lowerer(),
            limits(),
            &mut frames,
        )
        .unwrap()
        .0
        .factory_bytes()
    };
    let mut source = compact.clone();
    let mut extra = String::from("λ🦀");
    extra.reserve(4096);
    source["unknown"] = Value::String(extra);
    let (captured, work) = quoted(&source, lowerer(), limits());
    let roomy_bytes =
        crate::owned_backing::checked_json_backing_bytes(&source, lowerer().max_factory_bytes)
            .unwrap();
    assert!(roomy_bytes > compact_bytes);
    assert_eq!(
        captured.factory_bytes() - compact_factory,
        4 * (roomy_bytes - compact_bytes)
    );
    assert_eq!(work.input_usage().bytes, json_oracle(&source).1);
    assert!(work.opaque_helpers().hash_input_bytes > 0);
    assert!(work.post_census_limits().max_backing_bytes >= captured.factory_bytes());
    assert_eq!(
        work.post_census_resources().logical_workspace_bytes,
        work.post_census_limits().max_workspace_bytes
    );
    assert!(
        work.resources().bootstrap_bytes >= work.post_census_resources().logical_workspace_bytes
    );
    assert!(captured.construct().is_ok());
}

#[test]
fn structural_header_prepays_delta_without_raising_raw_census_cap() {
    let source = document("llama", 1);
    let attempts = crate::source_budget::factory_attempts();
    let (captured, work) = quoted(&source, lowerer(), limits());
    let metadata = captured.metadata();
    let operations = 2 * metadata.operations_per_phase as u64;
    let states = 3 * metadata.states_per_phase as u64;
    let attributes = metadata.attribute_nodes as u64;
    // Historical raw formula is unchanged; only prepaid external work grows.
    let raw = 10 + 5 * operations + states + 5 * attributes
        + 2 * operations + 32 * attributes;
    assert_eq!(work.post_census_limits().max_work as u64, raw);
    assert_eq!(work.slices().census, raw + 10 * raw + 16);
    let slices = work.slices();
    let prior_formula = slices.quote + slices.requote + slices.factory
        + slices.cleanup + raw;
    assert_eq!(work.total_work(), prior_formula + 10 * raw + 16);
    let mut exact = limits();
    exact.max_total_work = work.total_work();
    let (_, accepted) = quoted(&source, lowerer(), exact);
    assert_eq!(accepted.post_census_limits().max_work as u64, raw);
    let mut short = exact;
    short.max_total_work -= 1;
    let mut frames = [const { NativeFrame::empty() }; 17];
    assert!(matches!(quote(&source, workload(), expansion(), lowerer(), short,
        &mut frames), Err(SourceWorkError::WorkLimit)));
    assert_eq!(crate::source_budget::factory_attempts(), attempts);
    // Each separately admitted pass pays its own fixed prefix, not one/session.
    assert_eq!(2 * work.slices().census, 22 * raw + 32);
}

#[test]
fn header_delta_and_full_augmented_slice_overflow_before_any_factory() {
    let attempts = crate::source_budget::factory_attempts();
    assert!(matches!(header_work(u64::MAX / 10 + 1), Err(SourceWorkError::Overflow)));
    assert!(matches!(header_work(u64::MAX / 10), Err(SourceWorkError::Overflow)));
    let raw = (u64::MAX - 16) / 10;
    assert!(header_work(raw).is_ok());
    assert!(matches!(census_work_with_header(raw), Err(SourceWorkError::Overflow)));
    let slices = SourceWorkSlices {
        quote: u64::MAX - 16,
        requote: 0,
        factory: 0,
        cleanup: 0,
        census: census_work_with_header(0).unwrap(),
    };
    assert_eq!(slices.total_work().unwrap(), u64::MAX);
    assert!(matches!(SourceWorkSlices { requote: 1, ..slices }.total_work(),
        Err(SourceWorkError::Overflow)));
    assert_eq!(crate::source_budget::factory_attempts(), attempts);
}

#[test]
fn cursor_event_work_does_not_dominate_string_payload_bytes() {
    let mut source = document("llama", 1);
    source["unknown"] = Value::String("x".repeat(4096));
    let mut input = limits();
    input.max_string_bytes = 8192;
    let mut factory = lowerer();
    factory.max_string_bytes = 8192;
    bootstrap(input, factory).unwrap();
    let (captured, work) = {
        let mut frames = [const { NativeFrame::empty() }; 17];
        let (captured, work) = quote(
            &source,
            workload(),
            expansion(),
            factory,
            input,
            &mut frames,
        )
        .unwrap();
        let (nodes, bytes, _) = json_oracle(&source);
        let members = source.as_object().unwrap().len();
        // Literal B native-census bound for this flat object: key payload is NOT
        // counted as cursor work. No new production formatter recipe or B API.
        let b_cursor_bound = 3 + nodes * 34 + members * 3;
        assert!(bytes > b_cursor_bound);
        input.max_payload_bytes = b_cursor_bound;
        let attempts = crate::source_budget::factory_attempts();
        assert!(matches!(
            quote(
                &source,
                workload(),
                expansion(),
                factory,
                input,
                &mut frames
            ),
            Err(SourceWorkError::Json(json::Error::ByteLimit))
        ));
        assert_eq!(crate::source_budget::factory_attempts(), attempts);
        assert!(work.input_usage().bytes > work.input_usage().work);
        (captured, work)
    };
    assert!(work.input_usage().bytes > work.input_usage().work);
    assert!(captured.construct().is_ok());
}
