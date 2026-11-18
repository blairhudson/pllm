//! Independent arithmetic, typed endpoints, semantic cases and source fences.
use super::*;
use crate::logical_quote::{event_work, EMPTY};
use super::super::lookup_quote::tests::{body, tokens};
use crate::plan_input::json::{ExperimentProjection, Projection};

#[derive(Debug, PartialEq, Eq)]
struct Endpoint { bytes: usize, align: usize, loan: usize, loan_align: usize, tag: bool }
fn endpoint<T>(tag: bool) -> Endpoint {
    let value = std::alloc::Layout::new::<T>();
    let loan = std::alloc::Layout::new::<&mut T>();
    Endpoint { bytes: value.size(), align: value.align(), loan: loan.size(), loan_align: loan.align(), tag }
}
struct Row { id: &'static str, kind: &'static str, kvp: [u128; 3], endpoints: Vec<Endpoint>, work: u128 }
fn c<A, T>(id: &'static str, tag: bool) -> Row {
    let a = std::alloc::Layout::new::<A>().size() as u128;
    let t = std::alloc::Layout::new::<T>().size() as u128;
    Row { id, kind: "C", kvp: [1, 1, a + t + a + t],
        endpoints: vec![endpoint::<A>(false), endpoint::<A>(false), endpoint::<T>(tag), endpoint::<T>(tag)],
        work: 70 + 2 * (a + t) + 2 * u128::from(tag) }
}
fn b<T>(id: &'static str, tag: bool) -> Row {
    let t = std::alloc::Layout::new::<T>().size() as u128;
    Row { id, kind: "B", kvp: [0, 1, t + t], endpoints: vec![endpoint::<T>(tag), endpoint::<T>(tag)],
        work: 35 + 2 * t + 2 * u128::from(tag) }
}
fn h<T>(id: &'static str, tag: bool) -> Row {
    let t = std::alloc::Layout::new::<T>().size() as u128;
    Row { id, kind: "H", kvp: [0, 1, t + 2], endpoints: vec![endpoint::<T>(tag), endpoint::<bool>(false)],
        work: 37 + t + u128::from(tag) }
}
fn t<T>(id: &'static str, n: u128) -> Row {
    let work = n * std::alloc::Layout::new::<T>().size() as u128;
    Row { id, kind: "transfer", kvp: [0, 0, work], endpoints: vec![], work }
}
fn check(actual: &[Event], expected: Vec<Row>) -> u128 {
    assert_eq!(actual.len(), expected.len());
    let mut total = 0u128;
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!((a.id, a.kind, a.kvp, a.count), (e.id, e.kind, e.kvp, e.endpoints.len()));
        for (a, e) in a.cells[..a.count].iter().zip(e.endpoints) {
            assert_eq!(Endpoint { bytes: a.layout[0], align: a.layout[1], loan: a.loan[0],
                loan_align: a.loan[1], tag: a.tag }, e);
            assert_eq!((e.loan, e.loan_align), (8, 8));
        }
        assert!(a.cells[a.count..].iter().all(|c| *c == EMPTY));
        assert_eq!(event_work(*a), Ok(e.work), "{}", a.id);
        total = total.checked_add(e.work).unwrap();
    }
    assert_eq!(fold(actual), Ok(total));
    total
}

#[test]
fn strings_and_unsigned_independent_typed_rows_and_scalar_checksums() {
    assert!(reviewed_layout(), "refuse or rederive this ABI, never silently reprice");
    assert_eq!(check(STRING, vec![
        c::<&Value, Option<&str>>("Value.as_str", true), h::<&Value>("Value.String.match", false),
        b::<&String>("String.loan", false), c::<&String, &str>("String.deref", false),
        b::<Option<&str>>("as_str.Some", true), b::<Option<&str>>("as_str.None", true),
        b::<&str>("literal", false), b::<Option<&str>>("rhs.Some", true),
        c::<(&Option<&str>, &Option<&str>), bool>("Option.eq", false),
        h::<Option<&str>>("lhs.Option.match", true), h::<Option<&str>>("rhs.Option.match", true),
        c::<(&str, &str), bool>("str.eq", false), c::<&str, usize>("lhs.len", false),
        c::<&str, usize>("rhs.len", false), c::<(usize, usize), bool>("length.eq", false),
        h::<bool>("length.equal", false), b::<bool>("eq.result", false),
        t::<Option<&str>>("as_str.return", 2), t::<bool>("eq.return", 2),
    ]), 1405);
    assert_eq!(check(BYTE_PAIR, vec![c::<(u8, u8), bool>("value.byte.eq", false),
        h::<bool>("value.byte.continue", false)]), 114);
    assert_eq!(check(COMPLEMENT, vec![c::<bool, bool>("Option.ne.complement", false)]), 74);
    assert_eq!(check(UNSIGNED, vec![
        c::<&Value, Option<u64>>("Value.as_u64", true), h::<&Value>("Value.Number.match", false),
        b::<&Number>("Number.loan", false), c::<&Number, Option<u64>>("Number.as_u64", true),
        h::<&Number>("Number.repr.match", false), b::<u64>("PosInt.payload", false),
        b::<Option<u64>>("PosInt.Some", true), b::<Option<u64>>("NegInt.Float.None", true),
        b::<Option<u64>>("nonnumber.None", true), t::<Option<u64>>("nested.outer.return", 4),
    ]), 703);
    // Logical tag on Option, not on a borrowed Value/Number discriminant.
    assert!(!UNSIGNED[1].cells[0].tag && !UNSIGNED[4].cells[0].tag);
}

fn check_range<Z: FnOnce(u64) -> bool>(z: &Z) {
    assert_eq!((size_of::<Z>(), align_of::<Z>()), (0, 1));
    assert_eq!((size_of::<(Option<u64>, Z)>(), align_of::<(Option<u64>, Z)>()), (16, 8));
    assert_eq!((size_of::<(Z, u64)>(), align_of::<(Z, u64)>()), (8, 8));
    let _ = z; // Keep inferred closure type; no fn pointer coercion or invocation.
    assert_eq!(check(&RANGE_ROWS, vec![
        b::<Z>("range.closure", false), c::<(Option<u64>, Z), bool>("Option.is_some_and", false),
        h::<Option<u64>>("is_some_and.match", true), c::<(Z, u64), bool>("range.dispatch", false),
        b::<u64>("range.value", false), b::<u64>("range.start", false), b::<u64>("range.end", false),
        b::<RangeInclusive<u64>>("range.aggregate", false),
        c::<(&RangeInclusive<u64>, &u64), bool>("range.contains", false),
        c::<(&u64, &u64), bool>("range.lower.le", false), c::<(&u64, &u64), bool>("range.upper.le", false),
        h::<bool>("range.and", false), b::<bool>("range.result", false), c::<bool, bool>("range.not", false),
        c::<&RangeInclusive<u64>, Bound<&u64>>("range.start_bound", true),
        h::<Bound<&u64>>("range.start_bound.match", true),
        c::<&RangeInclusive<u64>, Bound<&u64>>("range.end_bound", true),
        h::<Bound<&u64>>("range.end_bound.match", true),
    ]), 1326);
}
fn check_narrow<Z: FnOnce(u64) -> Option<u32>>(z: &Z) {
    assert_eq!((size_of::<Z>(), align_of::<Z>()), (0, 1));
    assert_eq!((size_of::<(Option<u64>, Z)>(), align_of::<(Option<u64>, Z)>()), (16, 8));
    assert_eq!((size_of::<(Z, u64)>(), align_of::<(Z, u64)>()), (8, 8));
    let _ = z;
    assert_eq!(check(&NARROW_ROWS, vec![
        b::<Z>("narrow.closure", false), c::<(Option<u64>, Z), Option<u32>>("Option.and_then", true),
        h::<Option<u64>>("and_then.match", true), c::<(Z, u64), Option<u32>>("narrow.dispatch", true),
        c::<u64, Result<u32, TryFromIntError>>("u32.try_from", true),
        c::<(u64, u64), bool>("u32.upper.compare", false), h::<bool>("u32.upper.match", false),
        b::<u32>("u32.payload", false), b::<Result<u32, TryFromIntError>>("conversion.Ok", true),
        b::<Result<u32, TryFromIntError>>("conversion.Err", true),
        c::<Result<u32, TryFromIntError>, Option<u32>>("Result.ok", true),
        h::<Result<u32, TryFromIntError>>("Result.ok.match", true),
        b::<Option<u32>>("ok.Some", true), b::<Option<u32>>("ok.None", true),
        t::<TryFromIntError>("conversion.error.payload", 1), b::<Option<u32>>("and_then.None", true),
        t::<Option<u32>>("and_then.return", 2), h::<Option<u32>>("activation.final.match", true),
        b::<Activation>("activation.Absent", true), b::<Activation>("activation.Invalid", true),
        b::<Activation>("activation.Explicit", true),
    ]), 1238);
}

#[test]
fn selector_and_facts_assembly_endpoints_and_actual_closure_layouts() {
    check_range(&|v: u64| (1..=1024).contains(&v));
    check_narrow(&|n: u64| u32::try_from(n).ok());
    assert_eq!(check(SELECTOR_ENTRY, vec![
        c::<&Value, Result<SourceStorage, SourceStorageError>>("from_params_bounded", true),
        h::<Option<&Value>>("storage.match", true), b::<&Value>("storage.guard.loan", false),
    ]), 189);
    assert_eq!(check(PRESENCE, vec![c::<&Option<&Value>, bool>("Option.is_some", false),
        h::<Option<&Value>>("presence.match", true)]), 134);
    assert_eq!(check(SELECTOR_GATES, vec![
        h::<bool>("storage.compact.guard", false), h::<bool>("or.weights", false),
        h::<bool>("or.range", false), h::<bool>("or.activation", false),
        h::<bool>("or.lookup", false), h::<bool>("or.selection", false), h::<bool>("compact.if", false),
    ]), 266);
    assert_eq!(check(SELECTOR_EXIT, vec![
        b::<SourceStorage>("Expanded", true), b::<Result<SourceStorage, SourceStorageError>>("Ok.Expanded", true),
        b::<SourceStorage>("Compact", true), b::<Result<SourceStorage, SourceStorageError>>("Ok.Compact", true),
        b::<SourceStorageError>("UnsupportedCompactComposition", true),
        b::<Result<SourceStorage, SourceStorageError>>("Err.Unsupported", true),
        b::<SourceStorageError>("NoncanonicalChoice", true),
        b::<Result<SourceStorage, SourceStorageError>>("Err.Noncanonical", true),
        t::<Result<SourceStorage, SourceStorageError>>("selector.return", 2),
        b::<Result<SourceStorage, SourceStorageError>>("observer.storage.local", true),
    ]), 365);
    assert_eq!(check(FACTS_ENTRY, vec![c::<&Value, ExperimentFacts>("observe", false),
        b::<&Value>("params.local", false), b::<&Value>("budget.local", false)]), 284);
    assert_eq!(check(ACTIVATION_ENTRY, vec![h::<Option<&Value>>("activation.get.match", true),
        b::<&Value>("activation.value.loan", false)]), 97);
    assert_eq!(check(FACTS_EXIT, vec![
        t::<Result<SourceStorage, SourceStorageError>>("field.storage", 1), t::<bool>("field.public_weights", 1),
        t::<bool>("field.checked_range", 1), t::<Activation>("field.activation", 1),
        t::<Option<u64>>("field.max_input_tokens", 1), t::<Option<u64>>("field.max_new_tokens", 1),
        b::<ExperimentFacts>("facts.aggregate", false), t::<ExperimentFacts>("observe.return", 2),
    ]), 271);
}

#[test]
fn frozen_occurrences_independent_arithmetic_and_checked_narrowing() {
    let expected = [
        ("selector.storage", "compact", 7, false), ("selector.weights", "public", 6, true),
        ("selector.range", "checked", 7, true), ("facts.weights", "public", 6, false),
        ("facts.range", "checked", 7, false),
    ];
    let mut pairs = 0;
    for (site, (id, literal, k, complement)) in STRING_SITES.iter().zip(expected) {
        assert_eq!((site.id, site.literal, site.pairs, site.complement), (id, literal, k, complement));
        assert_eq!(literal.len() as u128, k);
        assert_eq!(strings(*site), Ok(1405 + k * 114 + if complement { 74 } else { 0 }));
        pairs += k;
    }
    assert_eq!(pairs, 33);
    assert_eq!(5 * 1405 + 33 * 114, 10_787);
    assert_eq!(UNSIGNED_SITES, ["selector.activation", "facts.activation", "facts.input", "facts.output"]);
    assert_eq!(4 * 703, 2812);
    // Independently grouped occurrence sums, not folding production tables.
    let selector = 189 + (3 * 1405 + 20 * 114 + 2 * 74) + 703 + 1326 + 3 * 134 + 7 * 38 + 365;
    let facts = 284 + (2 * 1405 + 13 * 114) + 97 + 3 * 703 + 1238 + 271;
    assert_eq!((selector, facts, selector + facts), (9894, 8291, 18185));
    assert_eq!(FIXED_OBSERVER_TAIL_ONLY, Ok(ObserverTailOnly { selector, facts, total: selector + facts }));
    assert_eq!(FIXED_OBSERVER_TAIL_ONLY, quote_observer_tail_only());
    assert_eq!(finish(u128::MAX, 1), Err(QuoteError::Overflow));
    assert_eq!(finish(u64::MAX as u128, 1), Err(QuoteError::Overflow));
    assert_eq!(finish(u64::MAX as u128, 0).unwrap().total, u64::MAX);
    let impossible = StringSite { pairs: u128::MAX, ..STRING_SITES[0] };
    assert_eq!(strings(impossible), Err(QuoteError::Overflow));
}

fn observe(params: Value, budget: Value) -> ExperimentFacts {
    ExperimentProjection::observe(&serde_json::json!({
        "pipeline": {"components": {"linear": {"params": params}}}, "budget": budget,
    }))
}
fn compact() -> Value {
    serde_json::json!({"storage": "compact", "weights": "public", "range_policy": "checked", "max_abs_activation": 1})
}

#[test]
fn selector_errors_are_data_all_later_fields_survive_and_presence_includes_null() {
    use SourceStorageError::{NoncanonicalChoice, UnsupportedCompactComposition};
    // Each of the six OR operands can be the first failing operand. All later
    // facts (including full-width budgets) still exist after that selector Err.
    for (field, bad) in [
        ("weights", serde_json::json!("private")), ("range_policy", serde_json::json!("unchecked")),
        ("max_abs_activation", serde_json::json!(1025)), ("lookup", Value::Null),
        ("selection", Value::Null), ("peer_transport", Value::Null),
    ] {
        let mut params = compact();
        params[field] = bad;
        let facts = observe(params.clone(), serde_json::json!({"max_input_tokens": 0, "max_new_tokens": u64::MAX}));
        assert_eq!(facts.storage, Err(UnsupportedCompactComposition), "{field}");
        assert_eq!(facts.public_weights, field != "weights");
        assert_eq!(facts.checked_range, field != "range_policy");
        assert_eq!(facts.activation, Activation::Explicit(if field == "max_abs_activation" { 1025 } else { 1 }));
        assert_eq!((facts.max_input_tokens, facts.max_new_tokens), (Some(0), Some(u64::MAX)));
    }
    for storage in [Value::Null, serde_json::json!("Compact"), serde_json::json!(false), serde_json::json!(0)] {
        let mut params = compact();
        params["storage"] = storage;
        let facts = observe(params, serde_json::json!({"max_input_tokens": 7, "max_new_tokens": 9}));
        assert_eq!(facts.storage, Err(NoncanonicalChoice));
        assert!(facts.public_weights && facts.checked_range);
        assert_eq!(facts.activation, Activation::Explicit(1));
        assert_eq!((facts.max_input_tokens, facts.max_new_tokens), (Some(7), Some(9)));
    }
    let mut params = compact();
    params.as_object_mut().unwrap().remove("storage");
    assert_eq!(observe(params, Value::Null).storage, Ok(SourceStorage::Expanded));
    assert_eq!(observe(compact(), Value::Null).storage, Ok(SourceStorage::Compact));
}

#[test]
fn unsigned_and_narrowing_contract_no_parse_clamp_default_or_policy_bounds() {
    for (value, unsigned, activation) in [
        (Value::Null, None, Activation::Invalid), (serde_json::json!(-1), None, Activation::Invalid),
        (serde_json::json!(1.0), None, Activation::Invalid), (serde_json::json!("1"), None, Activation::Invalid),
        (serde_json::json!(false), None, Activation::Invalid), (serde_json::json!([]), None, Activation::Invalid),
        (serde_json::json!(0), Some(0), Activation::Explicit(0)),
        (serde_json::json!(1025), Some(1025), Activation::Explicit(1025)),
        (serde_json::json!(u32::MAX), Some(u32::MAX as u64), Activation::Explicit(u32::MAX)),
        (serde_json::json!(u32::MAX as u64 + 1), Some(u32::MAX as u64 + 1), Activation::Invalid),
        (serde_json::json!(u64::MAX), Some(u64::MAX), Activation::Invalid),
    ] {
        assert_eq!(value.as_u64(), unsigned);
        let mut compact_params = compact();
        compact_params["max_abs_activation"] = value.clone();
        assert_eq!(SourceStorage::from_params_bounded(&compact_params).is_ok(),
            unsigned.is_some_and(|n| (1..=1024).contains(&n)));
        let facts = observe(serde_json::json!({"max_abs_activation": value}),
            serde_json::json!({"max_input_tokens": value, "max_new_tokens": value}));
        assert_eq!(facts.activation, activation);
        assert_eq!((facts.max_input_tokens, facts.max_new_tokens), (unsigned, unsigned));
    }
    let empty = observe(serde_json::json!({}), serde_json::json!({}));
    assert_eq!((empty.activation, empty.max_input_tokens, empty.max_new_tokens), (Activation::Absent, None, None));
    for (n, ok) in [(0, false), (1, true), (1024, true), (1025, false), (u64::MAX, false)] {
        let mut p = compact(); p["max_abs_activation"] = serde_json::json!(n);
        assert_eq!(SourceStorage::from_params_bounded(&p).is_ok(), ok);
    }
    let mut missing = compact(); missing.as_object_mut().unwrap().remove("max_abs_activation");
    assert_eq!(SourceStorage::from_params_bounded(&missing), Err(SourceStorageError::UnsupportedCompactComposition));
}

#[test]
fn value_comparison_maximum_is_literal_pairs_not_stored_bytes_or_nul_scan() {
    for (literal, k) in [("compact", 7), ("public", 6), ("checked", 7)] {
        // Independent logical equality interpreter with explicit pair counter.
        let compare = |lhs: Option<&str>, rhs: &str| {
            let mut pairs = 0;
            let equal = match lhs {
                Some(lhs) if lhs.len() == rhs.len() => lhs.bytes().zip(rhs.bytes()).all(|(a, b)| { pairs += 1; a == b }),
                _ => false,
            };
            (equal, pairs)
        };
        for stored in [literal.to_owned(), format!("{literal}\0"), "x".repeat(100_000),
            format!("{}x", &literal[..literal.len() - 1]), format!("x{}", &literal[1..])] {
            let (equal, pairs) = compare(Some(&stored), literal);
            assert_eq!(equal, Some(stored.as_str()) == Some(literal));
            assert!(pairs <= k);
            if stored.len() != literal.len() { assert_eq!(pairs, 0); }
        }
        assert_eq!(compare(Some(literal), literal), (true, k));
        assert_eq!(compare(None, literal), (false, 0));
    }
    for nonstring in [Value::Null, serde_json::json!(1), serde_json::json!({}), serde_json::json!([])] {
        assert_eq!(nonstring.as_str(), None);
    }
}

#[test]
fn emitted_source_fence_short_circuit_is_selector_only_and_no_result_propagation() {
    // Whole bodies already freeze all lookups and exact callback expressions in
    // lookup tests. Here freeze their semantic consumers independently as well.
    let observer = body(include_str!("experiment_observation.rs"), "observe");
    assert_eq!(observer, tokens(r#"
        let params = &value["pipeline"]["components"]["linear"]["params"];
        let budget = &value["budget"];
        let storage = SourceStorage::from_params_bounded(params);
        #[cfg(test)] crate::plan_input::json::first_field_for_test();
        ExperimentFacts {
            storage,
            public_weights: params["weights"].as_str() == Some("public"),
            checked_range: params["range_policy"].as_str() == Some("checked"),
            activation: match params.get("max_abs_activation") {
                None => Activation::Absent,
                Some(value) => match value.as_u64().and_then(|n| u32::try_from(n).ok()) {
                    Some(n) => Activation::Explicit(n), None => Activation::Invalid,
                },
            },
            max_input_tokens: budget["max_input_tokens"].as_u64(),
            max_new_tokens: budget["max_new_tokens"].as_u64(),
        }
    "#));
    assert!(!observer.iter().any(|t| t == "?" || t == "return"));
    let selector = body(include_str!("sdk.rs"), "from_params_bounded");
    assert_eq!(selector, tokens(r#"
        match params.get("storage") {
            None => Ok(Self::Expanded),
            Some(value) if value.as_str() == Some("compact") => {
                if params["weights"].as_str() != Some("public")
                    || params["range_policy"].as_str() != Some("checked")
                    || !params["max_abs_activation"].as_u64().is_some_and(|v| (1..=1024).contains(&v))
                    || params.get("lookup").is_some() || params.get("selection").is_some()
                    || params.get("peer_transport").is_some()
                { return Err(SourceStorageError::UnsupportedCompactComposition); }
                Ok(Self::Compact)
            }
            _ => Err(SourceStorageError::NoncanonicalChoice),
        }
    "#));
    assert_eq!(selector.windows(2).filter(|w| w[0] == "|" && w[1] == "|").count(), 5);
    // Source of inert witnesses must keep the same typed closure expressions.
    let quote = tokens(include_str!("experiment_observation_tail_quote.rs"));
    for expression in ["&|v: u64| (1..=1024).contains(&v)", "&|n: u64| u32::try_from(n).ok()"] {
        let expression = tokens(expression);
        assert!(quote.windows(expression.len()).any(|w| w == expression.as_slice()));
    }
}
