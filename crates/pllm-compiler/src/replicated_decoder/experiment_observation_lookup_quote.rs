//! INERT lookup-only tariff. No issuer, debit, constructor or observer call.
//!
//! Qualification: serde_json 1.0.151 default,std, without preserve_order or
//! arbitrary_precision; Rust 1.85.1 alloc BTree search (search_tree/search_node/
//! find_key_index). Consumers must separately pin that resolution. This leaf
//! cannot establish dependency features or compiler provenance at runtime.
//! Forward key scans visit distinct nodes on one downward path: at most m
//! entries, m+1 logical node events and m*k logical byte pairs per literal.
//! A stored escaped key can be longer than k without increasing that prefix.
//! No allocator, CPU/memcmp-read, lookup residence or backing bound is claimed.
//!
//! Existing source_entry_ingress::stage_t_header_census lookup descriptors are
//! private, use panic-on-overflow arithmetic, and compose five Index-only sites
//! against header stock. Reuse would widen that API and import wrong occurrence
//! ownership. Isolate its reviewed K+V+P convention here, with independent typed
//! oracles, checked u128 folds and fresh per-site 4096 fixed surcharges. No old
//! stock is credited. Generic circuit/token lookup machinery is not a JSON
//! BTree search contract. bounded_index's keyed lookup instead meters a sorted
//! slice's binary searches; its comparison bound is not this BTree traversal.
//! Its checked_add/checked_mul are non-const and cannot build this const Result.
//!
//! Excludes value-string comparisons, scalar conversions, selector branches,
//! observation/capture/caller tails, evaluator work, admission and all raw,
//! custody and retirement obligations other than these local logical cells.
//! Even a successful result buys no execution or returned-owner authority.

use serde_json::{Map, Value};
use std::{cmp::Ordering, collections::BTreeMap, mem::{align_of, size_of}};
use crate::logical_quote::{cell, call, bind, branch, transfer, event_work, fold,
    checked, Event, QuoteError, EMPTY};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode { Index, Get }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Site { owner: &'static str, key: &'static str, mode: Mode }

// Emitted order, not an assertion that short-circuited lookups all execute.
// Charge all sites even when the selector returns early.
const SITES: [Site; 17] = [
    Site { owner: "path.1", key: "pipeline", mode: Mode::Index },
    Site { owner: "path.2", key: "components", mode: Mode::Index },
    Site { owner: "path.3", key: "linear", mode: Mode::Index },
    Site { owner: "path.4", key: "params", mode: Mode::Index },
    Site { owner: "budget.root", key: "budget", mode: Mode::Index },
    Site { owner: "selector.1", key: "storage", mode: Mode::Get },
    Site { owner: "selector.2", key: "weights", mode: Mode::Index },
    Site { owner: "selector.3", key: "range_policy", mode: Mode::Index },
    Site { owner: "selector.4", key: "max_abs_activation", mode: Mode::Index },
    Site { owner: "selector.5", key: "lookup", mode: Mode::Get },
    Site { owner: "selector.6", key: "selection", mode: Mode::Get },
    Site { owner: "selector.7", key: "peer_transport", mode: Mode::Get },
    Site { owner: "facts.2", key: "weights", mode: Mode::Index },
    Site { owner: "facts.3", key: "range_policy", mode: Mode::Index },
    Site { owner: "facts.4", key: "max_abs_activation", mode: Mode::Get },
    Site { owner: "facts.5", key: "max_input_tokens", mode: Mode::Index },
    Site { owner: "facts.6", key: "max_new_tokens", mode: Mode::Index },
];

type Object = Map<String, Value>;
type Tree = BTreeMap<String, Value>;
const INDEX_FIXED: &[Event] = &[
    bind::<&str>("key.literal", false),
    call::<(&Value, &str), &Value>("Index.outer", false),
    call::<(&&str, &Value), Option<&Value>>("Index.borrowed.key.forward", true),
    bind::<&str>("borrowed.key.deref.reborrow", false),
    transfer::<&str>("borrowed.key.forward", 1),
    call::<(&str, &Value), Option<&Value>>("str.index_into", true),
    branch::<&Value>("Value.Object.match", false),
    bind::<&Object>("Object.loan", false),
    call::<(&Object, &str), Option<&Value>>("Map.get", true),
    bind::<&Tree>("BTree.loan", false),
    call::<(&Tree, &str), Option<&Value>>("BTreeMap.get", true),
    bind::<Option<&Value>>("Some", true), bind::<Option<&Value>>("None", true),
    bind::<&Value>("static.Null.loan", false),
    call::<(Option<&Value>, &Value), &Value>("Option.unwrap_or", false),
    branch::<Option<&Value>>("unwrap.match", true),
    transfer::<Option<&Value>>("return.str", 2),
    transfer::<Option<&Value>>("return.borrowed.key", 2),
    transfer::<Option<&Value>>("return.Map", 2),
    transfer::<Option<&Value>>("return.BTree", 2),
    transfer::<&Value>("return.outer", 2),
    transfer::<&Value>("borrowed.result.forward", 1),
];
const GET_FIXED: &[Event] = &[
    bind::<&str>("key.literal", false),
    call::<(&Value, &str), Option<&Value>>("Value.get.outer", true),
    call::<(&&str, &Value), Option<&Value>>("Index.borrowed.key.forward", true),
    bind::<&str>("borrowed.key.deref.reborrow", false),
    transfer::<&str>("borrowed.key.forward", 1),
    call::<(&str, &Value), Option<&Value>>("str.index_into", true),
    branch::<&Value>("Value.Object.match", false),
    bind::<&Object>("Object.loan", false),
    call::<(&Object, &str), Option<&Value>>("Map.get", true),
    bind::<&Tree>("BTree.loan", false),
    call::<(&Tree, &str), Option<&Value>>("BTreeMap.get", true),
    bind::<Option<&Value>>("Some", true), bind::<Option<&Value>>("None", true),
    transfer::<Option<&Value>>("return.str", 2),
    transfer::<Option<&Value>>("return.borrowed.key", 2),
    transfer::<Option<&Value>>("return.Map", 2),
    transfer::<Option<&Value>>("return.BTree", 2),
    transfer::<Option<&Value>>("return.outer", 2),
    transfer::<Option<&Value>>("optional.result.forward", 1),
];
const ENTRY: &[Event] = &[
    call::<(&String,), &str>("String.borrow", false),
    call::<(&str, &str), Ordering>("str.cmp", true),
    branch::<Ordering>("Ordering.match", true),
    call::<(&str,), usize>("stored.len", false),
    call::<(&str,), usize>("key.len", false),
    call::<(usize, usize), Ordering>("length.compare", true),
];
const NODE: &[Event] = &[
    Event { id: "BTree.logical.node", kind: "logical", kvp: [0, 1,
        2 * size_of::<usize>() as u128 + size_of::<bool>() as u128],
        cells: [cell::<usize>(false), cell::<bool>(false), EMPTY, EMPTY], count: 2 },
];
const BYTE: &[Event] = &[
    Event { id: "byte.pair", kind: "logical", kvp: [0, 1,
        2 * size_of::<u8>() as u128 + size_of::<Ordering>() as u128],
        cells: [cell::<u8>(false), cell::<u8>(false), cell::<Ordering>(true), EMPTY], count: 3 },
    branch::<Ordering>("byte.ordering", true),
];

const fn fixed(mode: Mode) -> &'static [Event] {
    match mode { Mode::Index => INDEX_FIXED, Mode::Get => GET_FIXED }
}
// Fail closed off reviewed ABI. In particular Option's niche is not permission
// to erase its logical tag, and tuple/fat-loan alignment is independently checked.
const fn reviewed_layout() -> bool {
    size_of::<usize>() == 8 && align_of::<usize>() == 8
        && size_of::<&Value>() == 8 && align_of::<&Value>() == 8
        && size_of::<&str>() == 16 && align_of::<&str>() == 8
        && size_of::<Option<&Value>>() == 8 && align_of::<Option<&Value>>() == 8
        && size_of::<(&Value, &str)>() == 24 && align_of::<(&Value, &str)>() == 8
        && size_of::<(&str, &str)>() == 32 && align_of::<(&str, &str)>() == 8
        && size_of::<Ordering>() == 1 && align_of::<Ordering>() == 1
        && size_of::<bool>() == 1 && align_of::<bool>() == 1
}

const FIXED_SURCHARGE: u128 = 4096;

// Shared fixed-row review, not a second tariff for a different consumer.
const fn reviewed_fixed_surcharge(mode: Mode) -> Result<u128, QuoteError> {
    let events = fixed(mode);
    if events.len() > 24 { return Err(QuoteError::UnsupportedLayout); }
    let mut j = 0;
    while j < events.len() {
        match event_work(events[j]) {
            Ok(w) if w <= 160 => (),
            Ok(_) => return Err(QuoteError::UnsupportedLayout),
            Err(e) => return Err(e),
        }
        j += 1;
    }
    match fold(events) {
        Ok(w) if w <= FIXED_SURCHARGE => Ok(FIXED_SURCHARGE),
        Ok(_) => Err(QuoteError::UnsupportedLayout),
        Err(e) => Err(e),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LiteralGetTariff { fixed: u128, entry: u128, node: u128, byte: u128 }

const fn reviewed_literal_get_tariff() -> Result<LiteralGetTariff, QuoteError> {
    if !reviewed_layout() { return Err(QuoteError::UnsupportedLayout); }
    let fixed = match reviewed_fixed_surcharge(Mode::Get) { Ok(w) => w, Err(e) => return Err(e) };
    let entry = match fold(ENTRY) { Ok(w) => w, Err(e) => return Err(e) };
    let node = match fold(NODE) { Ok(w) => w, Err(e) => return Err(e) };
    let byte = match fold(BYTE) { Ok(w) => w, Err(e) => return Err(e) };
    Ok(LiteralGetTariff { fixed, entry, node, byte })
}

// Certify the shared typed rows at compile time, preserving the first failure.
// Runtime quote evaluation neither reviews layouts nor iterates tariff events.
const LITERAL_GET_TARIFF: Result<LiteralGetTariff, QuoteError> = reviewed_literal_get_tariff();

/// Dormant Value::get(&str) literal-profile bound. Caller separately proves an
/// object-count bound N, aggregate object-member bound H (not a per-object
/// default), and a per-map literal-site count L and sum K of literal key bytes.
/// Every map is charged all L sites, including absent/null/short-circuited ones.
/// Aggregate calls <= N*L, compared entries <= H*L, logical nodes <= (H+N)*L,
/// and logical byte pairs <= H*K. In particular no H*N cross-product is needed.
/// Qualification is exactly this module's serde_json 1.0.151 default+std,
/// no preserve_order/arbitrary_precision, Rust 1.85.1 and reviewed ABI contract;
/// neither dependency/runtime authority nor the caller's census is established.
/// Header reads, quote evaluation and debit controls are excluded: this leaf
/// cannot discharge the seeded AttributeComparison predecessor gate. A separate
/// proof must cover those controls on the same root before any caller wiring.
pub(super) const fn quote_literal_gets_only(
    object_count: u128,
    object_members: u128,
    literal_sites: u128,
    literal_key_bytes: u128,
) -> Result<u64, QuoteError> {
    let tariff = match LITERAL_GET_TARIFF { Ok(t) => t, Err(e) => return Err(e) };
    let calls = checked!(object_count.checked_mul(literal_sites));
    let entries = checked!(object_members.checked_mul(literal_sites));
    let nodes = checked!(calls.checked_add(entries));
    let byte_pairs = checked!(object_members.checked_mul(literal_key_bytes));
    let mut total = checked!(calls.checked_mul(tariff.fixed));
    total = checked!(total.checked_add(checked!(entries.checked_mul(tariff.entry))));
    total = checked!(total.checked_add(checked!(nodes.checked_mul(tariff.node))));
    total = checked!(total.checked_add(checked!(byte_pairs.checked_mul(tariff.byte))));
    if total > u64::MAX as u128 { return Err(QuoteError::Overflow); }
    Ok(total as u64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LookupOnly { pub(super) key_rows: [u128; 17], pub(super) total: u64 }

/// Metadata-only mathematical bound; m must separately be justified by scanned
/// map_entries and object_members_from_byte_limit, never a retained-tree walk.
/// Evaluating this function is not priced by its output.
pub(super) const fn quote_lookup_only(m: u128) -> Result<LookupOnly, QuoteError> {
    if !reviewed_layout() { return Err(QuoteError::UnsupportedLayout); }
    let entry = match fold(ENTRY) { Ok(w) => w, Err(e) => return Err(e) };
    let node = match fold(NODE) { Ok(w) => w, Err(e) => return Err(e) };
    let byte = match fold(BYTE) { Ok(w) => w, Err(e) => return Err(e) };
    let mut rows = [0u128; 17];
    let mut total = 0u128;
    let mut i = 0;
    while i < SITES.len() {
        match reviewed_fixed_surcharge(SITES[i].mode) { Ok(_) => (), Err(e) => return Err(e) }
        let e = checked!(m.checked_mul(entry));
        let n = checked!(checked!(m.checked_add(1)).checked_mul(node));
        let b = checked!(checked!(m.checked_mul(SITES[i].key.len() as u128)).checked_mul(byte));
        rows[i] = checked!(checked!(checked!(FIXED_SURCHARGE.checked_add(e)).checked_add(n)).checked_add(b));
        total = checked!(total.checked_add(rows[i]));
        i += 1;
    }
    if total > u64::MAX as u128 { return Err(QuoteError::Overflow); }
    Ok(LookupOnly { key_rows: rows, total: total as u64 })
}

// Stored failure, not a panic/lazy runtime evaluator. Not used by any caller.
const GRAMMAR_MAX_LOOKUP_ONLY: Result<LookupOnly, QuoteError> = quote_lookup_only(
    crate::original_source::IMPORTED_EXPERIMENT_OBJECT_BOUND.members() as u128);

#[cfg(test)]
#[path = "experiment_observation_lookup_quote_tests.rs"]
pub(super) mod tests;
