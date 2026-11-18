//! Joined arithmetic and ownership only; existing leaf tests pin typed events.
use super::*;
use crate::logical_quote::QuoteError;

// Independent key lengths, not extracted from the production lookup site table.
const KEY_LENGTHS: [u128; 17] = [8, 10, 6, 6, 6, 7, 7, 12, 18, 6, 9, 14, 7, 12, 18, 16, 14];

fn check(m: u128) -> C9ExtractionSubtotal {
    let q = quote_c9_extraction_subtotal(m).unwrap();
    let mut lookup = 0u128;
    for (row, k) in q.lookup_rows.into_iter().zip(KEY_LENGTHS) {
        let expected = 4096 + m * 637 + (m + 1) * 52 + m * k * 95;
        assert_eq!(row, expected);
        lookup = lookup.checked_add(expected).unwrap();
    }
    assert_eq!(q.lookup as u128, lookup);
    // Independent semantic occurrence sums, not the leaf's event fold.
    let selector = 189 + 3 * 1405 + 20 * 114 + 2 * 74 + 703 + 1326 + 3 * 134 + 266 + 365;
    let facts = 284 + 2 * 1405 + 13 * 114 + 97 + 3 * 703 + 1238 + 271;
    assert_eq!((q.selector, q.facts, q.observer_tail), (selector, facts, selector + facts));
    let c = q.capture_return;
    assert_eq!((c.match_and_payloads, c.success, c.error, c.total), (210, 1292, 564, 2066));
    let h = q.local_output_handoff;
    assert_eq!((h.forward_and_try, h.build_success, h.build_error, h.mapper_schedule,
        h.map_success, h.map_error, h.returns, h.total),
        (2425, 1227, 1291, 1303, 712, 806, 512, 8276));
    assert_eq!(q.total as u128, lookup + 9894 + 8291 + 210 + 1292 + 564
        + 2425 + 1227 + 1291 + 1303 + 712 + 806 + 512);
    q
}

#[test]
fn fixture_and_original_max_domain_preserve_each_subtotal_once() {
    if !cfg!(all(target_arch = "aarch64", target_vendor = "apple", target_os = "macos")) {
        assert_eq!(FIXED_C9_EXTRACTION_SUBTOTAL, Err(QuoteError::UnsupportedLayout));
        return;
    }
    let fixture = br#"{"pipeline":{"components":{"linear":{"params":{"storage":"compact","weights":"public","range_policy":"checked","max_abs_activation":1}}}},"budget":{"max_input_tokens":1,"max_new_tokens":1}}"#;
    assert_eq!(fixture.len(), 189);
    fn members(v: &Value) -> usize {
        match v {
            Value::Object(o) => o.len() + o.values().map(members).sum::<usize>(),
            Value::Array(a) => a.iter().map(members).sum(), _ => 0,
        }
    }
    let v: Value = serde_json::from_slice(fixture).unwrap();
    assert_eq!(members(&v), 11);
    assert_eq!(check(11).total, 411_806);
    let bound = crate::original_source::IMPORTED_EXPERIMENT_OBJECT_BOUND.members();
    assert_eq!(bound, 6553);
    assert_eq!(bound, crate::plan_input::object_members_from_byte_limit(32768));
    for bytes in 0..=32768 {
        assert!(crate::plan_input::object_members_from_byte_limit(bytes) <= bound);
    }
    // Every member-bound value in the Original domain, including empty and max.
    for m in 0..=bound { check(m as u128); }
    let max = check(bound as u128);
    assert_eq!((max.lookup, max.total), (186_391_965, 186_420_492));
    assert_eq!(FIXED_C9_EXTRACTION_SUBTOTAL, Ok(max));
}

#[test]
fn checked_join_and_leaf_overflow_never_wrap_or_erase_failure() {
    assert_eq!(extraction_total([u64::MAX, 0, 0, 0]), Ok(u64::MAX));
    for parts in [[u64::MAX, 1, 0, 0], [0, u64::MAX, 1, 0], [0, 0, u64::MAX, 1]] {
        assert_eq!(extraction_total(parts), Err(QuoteError::Overflow));
    }
    if !cfg!(all(target_arch = "aarch64", target_vendor = "apple", target_os = "macos")) {
        assert_eq!(quote_c9_extraction_subtotal(0), Err(QuoteError::UnsupportedLayout));
        return;
    }
    assert_eq!(quote_c9_extraction_subtotal(u128::MAX), Err(QuoteError::Overflow));
    let last = (u64::MAX as u128 - (17 * 4096 + 17 * 52) - 28_527)
        / (17 * 637 + 17 * 52 + 176 * 95);
    assert!(quote_c9_extraction_subtotal(last).is_ok());
    assert_eq!(quote_c9_extraction_subtotal(last + 1), Err(QuoteError::Overflow));
    // The production join is monomorphic: it cannot accept a same-width fake
    // mapper or a different projection. Existing mapper leaf tests refuse ().
    let _: fn(u128) -> Result<C9ExtractionSubtotal, QuoteError> = quote_c9_extraction_subtotal;
}

fn compact(source: &str) -> String {
    source.lines().map(|l| l.split_once("//").map_or(l, |(code, _)| code))
        .collect::<Vec<_>>().join("\n").split_whitespace().collect()
}
fn body(source: &str, signature: &str) -> String {
    assert_eq!(source.matches(signature).count(), 1);
    let start = source.find(signature).unwrap();
    let open = start + source[start..].find('{').unwrap();
    let mut depth = 0;
    for (offset, byte) in source.as_bytes()[open..].iter().enumerate() {
        match byte { b'{' => depth += 1, b'}' => depth -= 1, _ => () }
        if depth == 0 { return compact(&source[open + 1..open + offset]); }
    }
    panic!("unterminated selected body");
}

#[test]
fn exact_join_is_arithmetic_only_and_has_no_production_consumer_or_issuer() {
    let source = include_str!("json_value_projection.rs");
    assert_eq!(body(source, "const fn quote_c9_extraction_subtotal("), compact(r#"
        let (lookup_rows, [lookup, selector, facts, observer_tail]) =
            match ExperimentProjection::extraction_observation_parts(m) {
                Ok(q) => q, Err(e) => return Err(e),
            };
        let capture_return = match capture_return_quote::FIXED_CAPTURE_RETURN_ONLY {
            Ok(q) => q, Err(e) => return Err(e),
        };
        let local_output_handoff = match local_output_handoff_quote::FIXED_LOCAL_OUTPUT_HANDOFF_ONLY {
            Ok(q) => q, Err(e) => return Err(e),
        };
        let total = match extraction_total([
            lookup, observer_tail, capture_return.total, local_output_handoff.total,
        ]) { Ok(n) => n, Err(e) => return Err(e), };
        Ok(C9ExtractionSubtotal { lookup_rows, lookup, selector, facts, observer_tail,
            capture_return, local_output_handoff, total })
    "#));
    let code = compact(source);
    assert_eq!(code.matches("FIXED_C9_EXTRACTION_SUBTOTAL").count(), 1);
    assert_eq!(code.matches("quote_c9_extraction_subtotal(").count(), 2); // definition + const
    assert_eq!(code.matches("FundedQuote(").count(), 1); // declaration, no issuer
    assert!(code.contains("quote_c9_extraction_subtotal(crate::original_source::IMPORTED_EXPERIMENT_OBJECT_BOUND.members()asu128)"));
    assert_eq!(body(source, "fn construct<P: Projection>"), "construct_local::<P>(self.0)");
    for signature in ["fn build<P: Projection>", "fn build_fn<P: Projection>",
        "fn construct_local<P: Projection>", "fn error_mapper("] {
        let code = body(source, signature);
        assert!(!code.contains("subtotal") && !code.contains("extraction_observation_parts"));
    }
    let original = compact(include_str!("original_source/byte_ingress.rs"));
    assert!(original.contains("constEXPERIMENT_BYTES:usize=32<<10;"));
    assert!(original.contains("ImportedExperimentObjectBound(crate::plan_input::object_members_from_byte_limit(EXPERIMENT_BYTES))"));
    let import = body(include_str!("original_source/byte_ingress.rs"), "pub(crate) fn import_experiment(");
    assert!(import.contains("self.acquire_ingress(admission,root,terminal,raw,EXPERIMENT_BYTES,&working)?"));
    assert!(import.contains("letlimits=json_limits(EXPERIMENT_BYTES);"));
}

#[test]
fn actual_branch_boundaries_and_distinct_return_owners_do_not_overlap() {
    let source = include_str!("json_value_projection.rs");
    let build = body(source, "fn build<P: Projection>");
    assert!(build.contains(".run(){Ok(value)=>{"));
    assert!(build.contains("letfacts=P::observe(&value);drop(value);"));
    assert!(build.contains("Ok(Projected{facts,c9_work:self.work.total,original:self.original,})"));
    assert!(build.contains("Err(error)=>{*self.failure=Some(error);Err(NativeError::Resource)}"));
    assert_eq!(body(source, "fn build_fn<P: Projection>"), "move|_|capture.build::<P>()");
    let native = body(include_str!("../../pllm-garble/src/shared_allocation.rs"), "pub fn try_build<T>");
    assert!(native.contains("letpayload=build(self.budget())?;Ok(OwnedCharged{payload,charge:self,})"));
    let construct = body(source, "fn construct_local<P: Projection>");
    assert!(construct.ends_with("result.map_err(error_mapper(&failure))"));
    assert_eq!(body(source, "fn error_mapper("), "move|native|failure.unwrap_or(Error::Native(native))");
    let capture = compact(include_str!("json_value_projection_capture_return_quote.rs"));
    let handoff = compact(include_str!("json_value_projection_local_output_handoff_quote.rs"));
    let tail = compact(include_str!("replicated_decoder/experiment_observation_tail_quote.rs"));
    let lookup = compact(include_str!("replicated_decoder/experiment_observation_lookup_quote.rs"));
    assert!(capture.contains("branch::<R>(\"Run.result.match\",true)"));
    assert_eq!(capture.matches("transfer::<Y>(\"build.return\",2)").count(), 2); // alternative arms
    assert!(!handoff.contains("\"build.return\"") && !capture.contains("\"build_fn.return\""));
    assert!(handoff.contains("transfer::<Y>(\"build_fn.return\",2)"));
    assert!(tail.contains("call::<V,F>(\"observe\",false)"));
    assert!(tail.contains("transfer::<F>(\"observe.return\",2)"));
    assert!(!capture.contains("\"observe.return\"") && !lookup.contains("\"observe\""));
    assert!(!tail.contains("\"Map.get\"") && lookup.contains("\"Map.get\""));
}
