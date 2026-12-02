//! Dormant flat gamma candidate sharing the actual production semantic scan.
//!
//! Production keeps its source-pinned BTreeSet destination and lifetime order.
//! Candidate uses caller-supplied capacity, with no tree, prepass or truncation.
//! No production dispatch, tariff, debit, or admission is changed.

use super::{Error, gamma_keys_from_operations};
use crate::bounded_index::{Usage, flat_registry::{FlatRegistry, SortedRegistry}};
use pllm_models::{ModelOperation, ModelOperator as Op};
use serde_json::{Value, json};
use std::collections::BTreeSet;

// Capacity is supplied before scanning, never derived by inspecting operations.
// The observer sees every well-formed RMS attempt, including duplicates and a
// capacity-refused attempt; never a malformed key or an unvisited suffix.
fn flat_from_operations(
    operations: &[ModelOperation], capacity: usize, mut emitted: impl FnMut(&str),
) -> Result<SortedRegistry<()>, Error> {
    let mut flat = FlatRegistry::new(capacity).map_err(|_| Error::Bounds)?;
    let mut usage = Usage::default();
    gamma_scan!(operations, operations, op, key, {
        emitted(key);
        let _ = flat.append_unique(&mut Some((key.to_owned(), ())), &mut usage)
            .map_err(|_| Error::Bounds)?;
    });
    Ok(flat.order(&mut usage))
}

// Independent legacy oracle, deliberately not used to construct the candidate.
fn legacy_tree(operations: &[ModelOperation]) -> Result<BTreeSet<String>, Error> {
    operations.iter().filter(|op| op.operator == Op::RmsNorm)
        .map(|op| op.attributes["weight"].as_str().map(str::to_owned).ok_or(Error::Binding))
        .collect()
}

fn operation(operator: Op, attributes: Value) -> ModelOperation {
    ModelOperation {
        id: "fixture".into(), operator, layer: None, state_kind: None,
        inputs: vec![], output_shape: vec![1], attributes,
    }
}

#[test]
fn reordered_duplicate_and_utf8_keys_match_actual_production_helper() {
    let names = ["z", "aa", "", "a", "é", "e\u{301}", "gamma", "aa", "z"];
    for shift in 0..names.len() {
        let mut operations = vec![operation(Op::Linear, json!({"weight": 12}))];
        let mut usage = Usage::default();
        for index in 0..names.len() {
            let name = names[(index + shift) % names.len()];
            operations.push(operation(Op::RmsNorm, json!({"weight": name})));
        }
        let actual = gamma_keys_from_operations(&operations).unwrap();
        assert_eq!(actual, legacy_tree(&operations).unwrap());
        let mut trace = Vec::new();
        let fixture = flat_from_operations(&operations, names.len(),
            |key| trace.push(key.to_owned())).unwrap();
        assert_eq!(trace, (0..names.len())
            .map(|index| names[(index + shift) % names.len()].to_owned()).collect::<Vec<_>>());
        assert_eq!(fixture.capacity(), names.len());
        assert_eq!(fixture.rows().iter().map(|row| &row.0).collect::<Vec<_>>(),
            actual.iter().collect::<Vec<_>>());
        for key in &actual { assert_eq!(fixture.get(key, &mut usage), Some(&())); }
        assert_eq!(fixture.get("ab", &mut usage), None); // interior insertion point
    }
}

#[test]
fn non_rms_ignored_and_malformed_rms_refused_by_actual_helper() {
    let skipped = operation(Op::Linear, Value::Null);
    assert!(flat_from_operations(&[skipped.clone()], 0, |_| panic!("non-RMS emitted"))
        .unwrap().rows().is_empty());
    for malformed in [Value::Null, json!({}), json!({"weight": 1}), json!({"weight": []})] {
        let operations = [
            skipped.clone(),
            operation(Op::RmsNorm, json!({"weight": "before"})),
            operation(Op::RmsNorm, malformed),
            operation(Op::RmsNorm, json!({"weight": "after"})),
        ];
        assert_eq!(gamma_keys_from_operations(&operations[..2]).unwrap().len(), 1);
        assert!(matches!(gamma_keys_from_operations(&operations[..3]), Err(Error::Binding)));
        assert!(matches!(legacy_tree(&operations), Err(Error::Binding)));
        let mut trace = Vec::new();
        assert!(matches!(flat_from_operations(&operations, 1, |key| trace.push(key.to_owned())),
            Err(Error::Binding)));
        assert_eq!(trace, ["before"]); // no suffix emission or capacity refusal
    }
}

#[test]
fn direct_scan_does_not_prededuplicate_prevalidate_or_truncate_at_capacity() {
    let valid = |key| operation(Op::RmsNorm, json!({"weight": key}));
    let malformed = operation(Op::RmsNorm, Value::Null);
    let mut trace = Vec::new();
    // Duplicate is emitted even at capacity, then first malformed refuses.
    let operations = [valid("first"), valid("first"), malformed.clone(), valid("suffix")];
    assert!(matches!(flat_from_operations(&operations, 1, |key| trace.push(key.to_owned())),
        Err(Error::Binding)));
    assert_eq!(trace, ["first", "first"]);
    trace.clear();
    // An earlier new key refuses capacity before reaching malformed RMS.
    let operations = [valid("first"), valid("second"), malformed, valid("suffix")];
    assert!(matches!(flat_from_operations(&operations, 1, |key| trace.push(key.to_owned())),
        Err(Error::Bounds)));
    assert_eq!(trace, ["first", "second"]);
    // No validated prepass: the production helper/oracle instead reach Binding.
    assert!(matches!(gamma_keys_from_operations(&operations), Err(Error::Binding)));
    assert!(matches!(legacy_tree(&operations), Err(Error::Binding)));
    trace.clear();
    assert!(matches!(flat_from_operations(&[valid("first")], 0,
        |key| trace.push(key.to_owned())), Err(Error::Bounds)));
    assert_eq!(trace, ["first"]);
}
