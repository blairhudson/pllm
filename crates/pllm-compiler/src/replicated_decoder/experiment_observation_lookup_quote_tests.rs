//! Independent scalar, typed-field and emitted-source oracles. No admission.
use super::*;

// Deliberately not SITES or a table derived from it.
const EXPECTED_SITES: [(&str, &str, usize, Mode); 17] = [
    ("path.1", "pipeline", 8, Mode::Index),
    ("path.2", "components", 10, Mode::Index),
    ("path.3", "linear", 6, Mode::Index),
    ("path.4", "params", 6, Mode::Index),
    ("budget.root", "budget", 6, Mode::Index),
    ("selector.1", "storage", 7, Mode::Get),
    ("selector.2", "weights", 7, Mode::Index),
    ("selector.3", "range_policy", 12, Mode::Index),
    ("selector.4", "max_abs_activation", 18, Mode::Index),
    ("selector.5", "lookup", 6, Mode::Get),
    ("selector.6", "selection", 9, Mode::Get),
    ("selector.7", "peer_transport", 14, Mode::Get),
    ("facts.2", "weights", 7, Mode::Index),
    ("facts.3", "range_policy", 12, Mode::Index),
    ("facts.4", "max_abs_activation", 18, Mode::Get),
    ("facts.5", "max_input_tokens", 16, Mode::Index),
    ("facts.6", "max_new_tokens", 14, Mode::Index),
];

#[derive(Debug, PartialEq, Eq)]
struct OracleCell { bytes: usize, alignment: usize, reference: usize, reference_alignment: usize, tag: bool }
fn endpoint<T>(tag: bool) -> OracleCell {
    let layout = std::alloc::Layout::new::<T>();
    let loan = std::alloc::Layout::new::<&mut T>();
    OracleCell { bytes: layout.size(), alignment: layout.align(), reference: loan.size(),
        reference_alignment: loan.align(), tag }
}
struct OracleEvent { id: &'static str, kind: &'static str, kvp: [u128; 3], cells: Vec<OracleCell> }
fn c<A, R>(id: &'static str, tag: bool) -> OracleEvent {
    let mut traffic = 0u128;
    for n in [size_of::<A>(), size_of::<R>(), size_of::<A>(), size_of::<R>()] {
        traffic = traffic.checked_add(n as u128).unwrap();
    }
    OracleEvent { id, kind: "C", kvp: [1, 1, traffic],
        cells: vec![endpoint::<A>(false), endpoint::<A>(false), endpoint::<R>(tag), endpoint::<R>(tag)] }
}
fn b<T>(id: &'static str, tag: bool) -> OracleEvent {
    OracleEvent { id, kind: "B", kvp: [0, 1, (size_of::<T>() as u128).checked_mul(2).unwrap()],
        cells: vec![endpoint::<T>(tag), endpoint::<T>(tag)] }
}
fn h<T>(id: &'static str, tag: bool) -> OracleEvent {
    OracleEvent { id, kind: "H", kvp: [0, 1,
        (size_of::<T>() as u128).checked_add(size_of::<bool>() as u128).unwrap()
            .checked_add(size_of::<bool>() as u128).unwrap()],
        cells: vec![endpoint::<T>(tag), endpoint::<bool>(false)] }
}
fn t<T>(id: &'static str, count: u128) -> OracleEvent {
    OracleEvent { id, kind: "transfer", kvp: [0, 0, count.checked_mul(size_of::<T>() as u128).unwrap()], cells: vec![] }
}
fn oracle_work(e: &OracleEvent) -> u128 {
    let mut fields = e.kvp;
    for cell in &e.cells {
        fields[0] = fields[0].checked_add(1).unwrap();
        fields[1] = fields[1].checked_add(u128::from(cell.tag)).unwrap();
        fields[2] = fields[2].checked_add((cell.reference as u128).checked_mul(2).unwrap()).unwrap();
    }
    fields.into_iter().try_fold(0u128, |sum, n| sum.checked_add(n)).unwrap()
}
fn check_events(actual: &[Event], expected: &[OracleEvent]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!((a.id, a.kind, a.kvp, a.count), (e.id, e.kind, e.kvp, e.cells.len()));
        for (cell, expected) in a.cells.iter().take(a.count).zip(&e.cells) {
            assert_eq!(OracleCell { bytes: cell.layout[0], alignment: cell.layout[1],
                reference: cell.loan[0], reference_alignment: cell.loan[1], tag: cell.tag }, *expected, "{}", a.id);
        }
        for unused in &a.cells[a.count..] { assert_eq!(*unused, EMPTY); }
        assert_eq!(event_work(*a), Ok(oracle_work(e)), "{}", a.id);
    }
    let independent = expected.iter().map(oracle_work).try_fold(0u128, |sum, n| sum.checked_add(n)).unwrap();
    assert_eq!(fold(actual), Ok(independent));
}

fn index_oracle() -> Vec<OracleEvent> {
    vec![
        b::<&str>("key.literal", false), c::<(&Value, &str), &Value>("Index.outer", false),
        c::<(&&str, &Value), Option<&Value>>("Index.borrowed.key.forward", true),
        b::<&str>("borrowed.key.deref.reborrow", false), t::<&str>("borrowed.key.forward", 1),
        c::<(&str, &Value), Option<&Value>>("str.index_into", true), h::<&Value>("Value.Object.match", false),
        b::<&serde_json::Map<String, Value>>("Object.loan", false),
        c::<(&serde_json::Map<String, Value>, &str), Option<&Value>>("Map.get", true),
        b::<&std::collections::BTreeMap<String, Value>>("BTree.loan", false),
        c::<(&std::collections::BTreeMap<String, Value>, &str), Option<&Value>>("BTreeMap.get", true),
        b::<Option<&Value>>("Some", true), b::<Option<&Value>>("None", true),
        b::<&Value>("static.Null.loan", false),
        c::<(Option<&Value>, &Value), &Value>("Option.unwrap_or", false), h::<Option<&Value>>("unwrap.match", true),
        t::<Option<&Value>>("return.str", 2), t::<Option<&Value>>("return.borrowed.key", 2),
        t::<Option<&Value>>("return.Map", 2), t::<Option<&Value>>("return.BTree", 2),
        t::<&Value>("return.outer", 2), t::<&Value>("borrowed.result.forward", 1),
    ]
}
fn get_oracle() -> Vec<OracleEvent> {
    // Separate list: not Index with its Null rows silently retained/removed.
    vec![
        b::<&str>("key.literal", false), c::<(&Value, &str), Option<&Value>>("Value.get.outer", true),
        c::<(&&str, &Value), Option<&Value>>("Index.borrowed.key.forward", true),
        b::<&str>("borrowed.key.deref.reborrow", false), t::<&str>("borrowed.key.forward", 1),
        c::<(&str, &Value), Option<&Value>>("str.index_into", true), h::<&Value>("Value.Object.match", false),
        b::<&serde_json::Map<String, Value>>("Object.loan", false),
        c::<(&serde_json::Map<String, Value>, &str), Option<&Value>>("Map.get", true),
        b::<&std::collections::BTreeMap<String, Value>>("BTree.loan", false),
        c::<(&std::collections::BTreeMap<String, Value>, &str), Option<&Value>>("BTreeMap.get", true),
        b::<Option<&Value>>("Some", true), b::<Option<&Value>>("None", true),
        t::<Option<&Value>>("return.str", 2), t::<Option<&Value>>("return.borrowed.key", 2),
        t::<Option<&Value>>("return.Map", 2), t::<Option<&Value>>("return.BTree", 2),
        t::<Option<&Value>>("return.outer", 2), t::<Option<&Value>>("optional.result.forward", 1),
    ]
}

#[test]
fn c9_lookup_only_independent_event_fields_and_reviewed_layout() {
    assert!(reviewed_layout(), "rederive the fixed ceiling and layout on this target");
    let entry = vec![
        c::<(&String,), &str>("String.borrow", false), c::<(&str, &str), Ordering>("str.cmp", true),
        h::<Ordering>("Ordering.match", true), c::<(&str,), usize>("stored.len", false),
        c::<(&str,), usize>("key.len", false), c::<(usize, usize), Ordering>("length.compare", true),
    ];
    let node = vec![OracleEvent { id: "BTree.logical.node", kind: "logical",
        kvp: [0, 1, (size_of::<usize>() + size_of::<usize>() + size_of::<bool>()) as u128],
        cells: vec![endpoint::<usize>(false), endpoint::<bool>(false)] }];
    let byte = vec![OracleEvent { id: "byte.pair", kind: "logical",
        kvp: [0, 1, (size_of::<u8>() + size_of::<u8>() + size_of::<Ordering>()) as u128],
        cells: vec![endpoint::<u8>(false), endpoint::<u8>(false), endpoint::<Ordering>(true)] },
        h::<Ordering>("byte.ordering", true)];
    check_events(ENTRY, &entry); check_events(NODE, &node); check_events(BYTE, &byte);
    assert_eq!(entry.iter().map(oracle_work).collect::<Vec<_>>(), [118, 138, 39, 118, 118, 106]);
    assert_eq!(node.iter().map(oracle_work).sum::<u128>(), 52);
    assert_eq!(byte.iter().map(oracle_work).sum::<u128>(), 95);
    assert_eq!(fold(ENTRY), Ok(637));
    check_events(INDEX_FIXED, &index_oracle()); check_events(GET_FIXED, &get_oracle());
    for list in [index_oracle(), get_oracle()] {
        assert!(list.len() <= 24);
        assert!(list.iter().all(|e| oracle_work(e) <= 160));
        assert!(list.iter().map(oracle_work).sum::<u128>() <= 4096);
    }
    assert!(!GET_FIXED.iter().any(|e| e.id.contains("Null") || e.id.contains("unwrap")));
    // Same storage does not mean same variant or same tag endpoints.
    assert_eq!(size_of::<Option<&Value>>(), size_of::<&Value>());
    assert_ne!(std::mem::discriminant(&Some(&Value::Null)), std::mem::discriminant(&None::<&Value>));
    for (a, b) in [(Ordering::Less, Ordering::Equal), (Ordering::Equal, Ordering::Greater)] {
        assert_ne!(std::mem::discriminant(&a), std::mem::discriminant(&b));
    }
    assert_ne!(INDEX_FIXED[1].cells[2].tag, GET_FIXED[1].cells[2].tag);
}

fn scalar_oracle(m: u128) -> u128 {
    // Aggregate checksum independent of the per-row implementation.
    17u128.checked_mul(4096).unwrap()
        .checked_add(17u128.checked_mul(m).unwrap().checked_mul(637).unwrap()).unwrap()
        .checked_add(17u128.checked_mul(m.checked_add(1).unwrap()).unwrap().checked_mul(52).unwrap()).unwrap()
        .checked_add(176u128.checked_mul(m).unwrap().checked_mul(95).unwrap()).unwrap()
}

#[test]
fn c9_lookup_only_seventeen_ordered_sites_and_checksums() {
    assert_eq!(SITES.len(), EXPECTED_SITES.len());
    for (actual, &(owner, key, k, mode)) in SITES.iter().zip(&EXPECTED_SITES) {
        assert_eq!((actual.owner, actual.key, actual.key.len(), actual.mode), (owner, key, k, mode));
    }
    assert_eq!(EXPECTED_SITES.iter().map(|s| s.2).sum::<usize>(), 176);
    assert_eq!(EXPECTED_SITES.iter().filter(|s| s.3 == Mode::Get).count(), 5);
    for m in [0, 1, 11, 6553] {
        let quote = quote_lookup_only(m).unwrap();
        for (i, &(_, _, k, _)) in EXPECTED_SITES.iter().enumerate() {
            let expected = [4096u128, m * 637, (m + 1) * 52, m * k as u128 * 95]
                .into_iter().try_fold(0u128, |sum, n| sum.checked_add(n)).unwrap();
            assert_eq!(quote.key_rows[i], expected, "site {i}");
        }
        assert_eq!(u128::from(quote.total), scalar_oracle(m));
    }
    assert_eq!(quote_lookup_only(11).unwrap().total, 383_279);
    assert_eq!(GRAMMAR_MAX_LOOKUP_ONLY.unwrap().total, 186_391_965);
    assert_eq!(GRAMMAR_MAX_LOOKUP_ONLY, quote_lookup_only(6553));
    assert_eq!(quote_lookup_only(u128::MAX), Err(QuoteError::Overflow));
    // Exact last representable u64 total and its successor: no wrapping narrow.
    let slope = 17u128 * 637 + 17 * 52 + 176 * 95;
    let intercept = 17u128 * 4096 + 17 * 52;
    let last = (u64::MAX as u128 - intercept) / slope;
    assert_eq!(quote_lookup_only(last).unwrap().total as u128, scalar_oracle(last));
    assert_eq!(quote_lookup_only(last + 1), Err(QuoteError::Overflow));
}

#[test]
fn c9_lookup_only_checked_event_and_fold_overflow() {
    let huge = Event { id: "overflow.probe", kind: "logical", kvp: [u128::MAX, 1, 0],
        cells: [EMPTY; 4], count: 0 };
    assert_eq!(event_work(huge), Err(QuoteError::Overflow));
    let exact = Event { kvp: [u128::MAX, 0, 0], ..huge };
    assert_eq!(event_work(exact), Ok(u128::MAX));
    assert_eq!(fold(&[exact, transfer::<u8>("one", 1)]), Err(QuoteError::Overflow));
    let endpoint_overflow = Event { cells: [cell::<u8>(false), EMPTY, EMPTY, EMPTY], count: 1, ..exact };
    assert_eq!(event_work(endpoint_overflow), Err(QuoteError::Overflow));
}

// Test-only caller profile; no production publisher wiring or authority.
fn publisher_attribute_lookup_quote(n: u128, h: u128) -> Result<u64, QuoteError> {
    const KEYS: [&str; 2] = ["weight", "bias"];
    quote_literal_gets_only(n, h, KEYS.len() as u128,
        (KEYS[0].len() + KEYS[1].len()) as u128)
}

fn literal_get_oracle(members: &[u128], keys: &[&str]) -> u128 {
    // Deliberately expand real map sizes and individual literal sites, rather
    // than reproducing the aggregate implementation's occurrence equations.
    let fixed_rows = get_oracle();
    assert!(fixed_rows.len() <= 24);
    assert!(fixed_rows.iter().all(|e| oracle_work(e) <= 160));
    assert!(fixed_rows.iter().map(oracle_work).sum::<u128>() <= 4096);
    let mut total = 0u128;
    for &m in members {
        for key in keys {
            for term in [4096, m * 637, (m + 1) * 52, m * key.len() as u128 * 95] {
                total = total.checked_add(term).unwrap();
            }
        }
    }
    total
}

#[test]
fn c9_literal_gets_only_const_tariff_rates_and_runtime_no_event_iteration() {
    // Independent reviewed rates, not another fold of the production rows.
    assert_eq!(LITERAL_GET_TARIFF, Ok(LiteralGetTariff {
        fixed: 4096, entry: 637, node: 52, byte: 95,
    }));
    assert_eq!(quote_literal_gets_only(1, 0, 1, 0), Ok(4148));
    assert_eq!(quote_literal_gets_only(0, 1, 1, 0), Ok(689));
    assert_eq!(quote_literal_gets_only(0, 1, 0, 1), Ok(95));
    let evaluator = body(include_str!("experiment_observation_lookup_quote.rs"), "quote_literal_gets_only");
    assert!(evaluator.starts_with(&tokens(
        "let tariff = match LITERAL_GET_TARIFF { Ok(t) => t, Err(e) => return Err(e) };")));
    for forbidden in ["fold", "event_work", "reviewed_layout", "reviewed_fixed_surcharge",
        "reviewed_literal_get_tariff", "for", "while", "loop", "iter", "into_iter"] {
        assert!(!evaluator.iter().any(|token| token == forbidden), "{forbidden}");
    }
}

#[test]
fn c9_literal_gets_only_zero_and_independent_oracle_parity() {
    const ZERO: Result<u64, QuoteError> = quote_literal_gets_only(0, 0, 2, 10);
    assert_eq!(ZERO, Ok(0));
    assert_eq!(publisher_attribute_lookup_quote(1, 0), Ok(8_296));
    assert_eq!(quote_literal_gets_only(19, 43, 0, 0), Ok(0));
    // Zero sites must not overflow an unused H+N intermediate.
    assert_eq!(quote_literal_gets_only(1, u128::MAX, 0, 0), Ok(0));
    assert_eq!(quote_literal_gets_only(u128::MAX, u128::MAX, 0, 0), Ok(0));
    for members in [&[][..], &[0][..], &[1, 4, 0, 17][..], &[31, 0, 0][..]] {
        let n = members.len() as u128;
        let h = members.iter().copied().sum::<u128>();
        for keys in [&[][..], &["weight", "bias"][..], &["", "x", "escaped\\key"][..]] {
            let key_bytes = keys.iter().map(|key| key.len() as u128).sum();
            let actual = quote_literal_gets_only(n, h, keys.len() as u128, key_bytes).unwrap();
            assert_eq!(actual as u128, literal_get_oracle(members, keys));
        }
        assert_eq!(publisher_attribute_lookup_quote(n, h).unwrap() as u128,
            8_296 * n + 2_328 * h);
    }
    // Same aggregate H, different map partition: only the N intercept changes.
    assert_eq!(literal_get_oracle(&[22], &["weight", "bias"]) + 3 * 8_296,
        literal_get_oracle(&[1, 4, 0, 17], &["weight", "bias"]));
}

#[test]
fn c9_literal_gets_only_aggregate_members_no_cross_product_or_default() {
    let base = publisher_attribute_lookup_quote(7, 11).unwrap();
    assert_eq!(base, 7 * 8_296 + 11 * 2_328);
    // H is already summed over objects: never charge N*H, a grammar default,
    // or the old 17-site selector. Increasing either input is independent.
    assert_eq!(publisher_attribute_lookup_quote(8, 11).unwrap() - base, 8_296);
    assert_eq!(publisher_attribute_lookup_quote(7, 12).unwrap() - base, 2_328);
    assert_eq!(publisher_attribute_lookup_quote(7, 0), Ok(7 * 8_296));
    assert_eq!(publisher_attribute_lookup_quote(0, 11), Ok(11 * 2_328));
    assert_ne!(base, quote_lookup_only(11).unwrap().total);
    assert_eq!(quote_lookup_only(11).unwrap().total, 383_279);
    assert_eq!(GRAMMAR_MAX_LOOKUP_ONLY.unwrap().total, 186_391_965);
}

#[test]
fn c9_literal_gets_only_seeded_publisher_metadata_bound() {
    use crate::plan_input::json as c9;
    use crate::replicated_decoder::{program, source_policy, WeightMode};
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};
    use pllm_models::DecoderWorkload;

    // Same generated 4+2 plan as the compact publisher inventory test. This
    // prices only the literal gets, not the predecessor controls or width square.
    let config = include_bytes!("../../../../tests/fixtures/qwen25_0_5b_config.json");
    let plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
    let workload = DecoderWorkload { batch: 1, max_input_tokens: 4, max_new_tokens: 2 };
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let import = |bytes: &[u8]| {
        let raw = root.charge_external(bytes.len()).unwrap()
            .try_build(|_| Ok(bytes.to_vec())).unwrap();
        c9::quote(raw, root.charge_external(c9::bootstrap_bytes().unwrap()).unwrap(),
            crate::original_source::byte_ingress_json_limits(32768))
            .unwrap().construct().unwrap()
    };
    let server = import(br#"{"pipeline":{"components":{"linear":{"params":{"storage":"compact","weights":"public","range_policy":"checked","max_abs_activation":1}}}},"budget":{"max_input_tokens":4,"max_new_tokens":2}}"#);
    let limits = source_policy::admitted_limits(&server, &import(config), None, workload).unwrap();
    let ceiling = limits.factory.max_attribute_nodes as u128;
    assert_eq!(ceiling, 32_768);

    // Every prefill attribute root counts once. Its immediate object values
    // are distinct metadata nodes; deeper values and later phases only add nodes.
    let members: Vec<u128> = plan.prefill.operations.iter()
        .map(|op| op.attributes.as_object().map_or(0, |map| map.len() as u128))
        .collect();
    let n = members.len() as u128;
    let h = members.iter().sum::<u128>();
    assert_eq!(n, 678);
    assert!(h > 0 && n + h <= ceiling);
    let actual = u128::from(publisher_attribute_lookup_quote(n, h).unwrap());
    assert_eq!(actual, literal_get_oracle(&members, &["weight", "bias"]));
    assert_eq!(actual, 8_296 * n + 2_328 * h);

    // Each root costs more than each child member, so fixed N+H is maximized
    // at H=0. This is an arithmetic bound, not an admissible plan witness.
    let all_roots = publisher_attribute_lookup_quote(ceiling, 0).unwrap();
    assert_eq!(all_roots, 271_843_328);
    assert!(actual <= u128::from(all_roots));
}

#[test]
fn c9_literal_gets_only_checked_u128_and_u64_boundaries() {
    let max = u64::MAX as u128;
    // Independent boundary along each publisher input, then a nonzero N slice.
    let last_n = max / 8_296;
    assert_eq!(publisher_attribute_lookup_quote(last_n, 0), Ok((last_n * 8_296) as u64));
    assert_eq!(publisher_attribute_lookup_quote(last_n + 1, 0), Err(QuoteError::Overflow));
    for n in [0, 1, 7, last_n] {
        let last_h = (max - n * 8_296) / 2_328;
        assert_eq!(publisher_attribute_lookup_quote(n, last_h),
            Ok((n * 8_296 + last_h * 2_328) as u64));
        assert_eq!(publisher_attribute_lookup_quote(n, last_h + 1), Err(QuoteError::Overflow));
    }
    // Every external dimension, plus individual aggregate/weighted overflow
    // paths. Checked arithmetic must fail, never panic, wrap or narrow first.
    for (n, h, sites, bytes) in [
        (u128::MAX, 0, 2, 10),
        (0, u128::MAX, 2, 10),
        (1, 1, u128::MAX, 10),
        (1, 2, 2, u128::MAX),
        (1, u128::MAX, 1, 0), // calls+entries still overflows for nonzero sites
        (0, u128::MAX / 2, 1, 0), // weighted entries
        (u128::MAX / 2, 0, 1, 0), // weighted calls
        (0, 1, 0, u128::MAX), // weighted byte pairs
        (0, u128::MAX / 680, 1, 0), // individually fitting terms, sum overflow
    ] {
        assert_eq!(quote_literal_gets_only(n, h, sites, bytes), Err(QuoteError::Overflow));
    }
    // Boundary for a different reusable literal profile, not a hardcoded 2/10.
    let last = max / (637 + 52 + 95);
    assert_eq!(quote_literal_gets_only(0, last, 1, 1), Ok((last * 784) as u64));
    assert_eq!(quote_literal_gets_only(0, last + 1, 1, 1), Err(QuoteError::Overflow));
}

// Tiny lexical reader for these Rust bodies: ignore whitespace/comments but
// preserve literal contents and punctuation. Whole-body equality below makes
// unrecognized new lookup syntax fail closed rather than escape the census.
pub(crate) fn tokens(source: &str) -> Vec<String> {
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() { i += 1; continue; }
        if bytes[i..].starts_with(b"//") {
            while i < bytes.len() && bytes[i] != b'\n' { i += 1; }
            continue;
        }
        if bytes[i..].starts_with(b"/*") {
            i += 2;
            let mut depth = 1;
            while depth != 0 {
                assert!(i < bytes.len(), "unterminated comment");
                if bytes[i..].starts_with(b"/*") { depth += 1; i += 2; }
                else if bytes[i..].starts_with(b"*/") { depth -= 1; i += 2; }
                else { i += 1; }
            }
            continue;
        }
        let start = i;
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' { i += 1; }
                i += 1;
            }
            assert!(i < bytes.len(), "unterminated string");
            i += 1;
        } else if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') { i += 1; }
        } else { i += 1; }
        out.push(source[start..i].to_owned());
    }
    out
}
pub(crate) fn body(source: &str, name: &str) -> Vec<String> {
    let source = tokens(source);
    let start = source.windows(2).position(|w| w[0] == "fn" && w[1] == name).unwrap();
    let first = start + source[start..].iter().position(|t| t == "{").unwrap();
    let mut depth = 0;
    for i in first..source.len() {
        match source[i].as_str() { "{" => depth += 1, "}" => depth -= 1, _ => () }
        if depth == 0 { return source[first + 1..i].to_vec(); }
    }
    panic!("unterminated body");
}
fn emitted_sites(body: &[String], selector: Option<&[String]>) -> Vec<(String, Mode)> {
    let mut out = Vec::new();
    for i in 0..body.len() {
        if body[i] == "from_params_bounded" {
            out.extend(emitted_sites(selector.expect("unexpected nested selector"), None));
        } else if i + 2 < body.len() && body[i] == "[" && body[i + 1].starts_with('"') && body[i + 2] == "]" {
            out.push((body[i + 1].trim_matches('"').to_owned(), Mode::Index));
        } else if i + 4 < body.len() && body[i] == "." && body[i + 1] == "get" && body[i + 2] == "("
            && body[i + 3].starts_with('"') && body[i + 4] == ")" {
            out.push((body[i + 3].trim_matches('"').to_owned(), Mode::Get));
        }
    }
    out
}

#[test]
fn c9_lookup_only_actual_observer_and_sdk_selector_alignment() {
    let observation = body(include_str!("experiment_observation.rs"), "observe");
    let selector = body(include_str!("sdk.rs"), "from_params_bounded");
    // Pin evaluation order (budget before selector), repeated reads and consumer
    // distinction, including get(null) presence versus Index's static fallback.
    assert_eq!(observation, tokens(r#"
        let params = &value["pipeline"]["components"]["linear"]["params"];
        let budget = &value["budget"];
        let storage = SourceStorage::from_params_bounded(params);
        #[cfg(test)]
        crate::plan_input::json::first_field_for_test();
        ExperimentFacts {
            storage,
            public_weights: params["weights"].as_str() == Some("public"),
            checked_range: params["range_policy"].as_str() == Some("checked"),
            activation: match params.get("max_abs_activation") {
                None => Activation::Absent,
                Some(value) => match value.as_u64().and_then(|n| u32::try_from(n).ok()) {
                    Some(n) => Activation::Explicit(n),
                    None => Activation::Invalid,
                },
            },
            max_input_tokens: budget["max_input_tokens"].as_u64(),
            max_new_tokens: budget["max_new_tokens"].as_u64(),
        }
    "#));
    assert_eq!(selector, tokens(r#"
        match params.get("storage") {
            None => Ok(Self::Expanded),
            Some(value) if value.as_str() == Some("compact") => {
                if params["weights"].as_str() != Some("public")
                    || params["range_policy"].as_str() != Some("checked")
                    || !params["max_abs_activation"].as_u64().is_some_and(|v| (1..=1024).contains(&v))
                    || params.get("lookup").is_some()
                    || params.get("selection").is_some()
                    || params.get("peer_transport").is_some()
                { return Err(SourceStorageError::UnsupportedCompactComposition); }
                Ok(Self::Compact)
            }
            _ => Err(SourceStorageError::NoncanonicalChoice),
        }
    "#));
    let expected: Vec<_> = EXPECTED_SITES.iter().map(|&(_, key, _, mode)| (key.to_owned(), mode)).collect();
    assert_eq!(emitted_sites(&observation, Some(&selector)), expected);
    // The 11-member fixture count is an independent object census, not key count.
    let fixture = br#"{"pipeline":{"components":{"linear":{"params":{"storage":"compact","weights":"public","range_policy":"checked","max_abs_activation":1}}}},"budget":{"max_input_tokens":1,"max_new_tokens":1}}"#;
    assert_eq!(fixture.len(), 189);
    let value: Value = serde_json::from_slice(fixture).unwrap();
    fn count(v: &Value) -> usize {
        match v { Value::Object(o) => o.len() + o.values().map(count).sum::<usize>(),
            Value::Array(a) => a.iter().map(count).sum(), _ => 0 }
    }
    assert_eq!(count(&value), 2 + 2 + 1 + 1 + 1 + 4);
    assert_eq!((32768usize - 1) / 5, 6553);
    assert_eq!(crate::plan_input::object_members_from_byte_limit(32768), 6553);
    let null = serde_json::json!({"lookup": null});
    assert!(null.get("lookup").is_some());
    assert!(null.get("selection").is_none());
    assert_eq!(null["selection"], Value::Null);
}
