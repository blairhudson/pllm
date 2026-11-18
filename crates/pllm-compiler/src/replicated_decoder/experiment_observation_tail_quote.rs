//! INERT fixed selector + facts only. No reader, observer invocation, issuer,
//! debit, m-dependent rows, lookup price or local JSON output handoff.
//!
//! Qualified only for serde_json 1.0.151 default,std, !arbitrary_precision and
//! !preserve_order, and the reviewed Rust 1.85.1 logical bodies/layouts. Like
//! lookup_quote, this cannot establish dependency/toolchain provenance itself.
//! Alternative constructors are prepaid, not simultaneous initialization.
//! Short circuit removes selector suffix execution ONLY: both storage Err
//! variants remain facts data; every later facts field still runs.
//! Cell retirement is logical only, not Value/drop glue/allocator/charge release,
//! backing custody, residence, CPU work, admission or permission to execute.
//! Held endpoints: observe's F return; no Projected/OwnedCharged/map_err/caller.

use super::{Activation, ExperimentFacts};
use crate::logical_quote::{bind, branch, call, checked, fold, transfer, Cell, Event, QuoteError};
use crate::replicated_decoder::sdk::{SourceStorage, SourceStorageError};
use serde_json::{Number, Value};
use std::{mem::{align_of, size_of}, num::TryFromIntError, ops::{Bound, RangeInclusive}};

type V = &'static Value;
type N = &'static Number;
type L = &'static str;
type S = Option<L>;
type G = Option<V>;
type U = Option<u64>;
type J = Option<u32>;
type I = Result<u32, TryFromIntError>;
type R = Result<SourceStorage, SourceStorageError>;
type F = ExperimentFacts;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StringSite { id: &'static str, literal: &'static str, pairs: u128, complement: bool }
// VALUE bytes, never key scans: five independent occurrences, at most 33 pairs.
const STRING_SITES: [StringSite; 5] = [
    StringSite { id: "selector.storage", literal: "compact", pairs: 7, complement: false },
    StringSite { id: "selector.weights", literal: "public", pairs: 6, complement: true },
    StringSite { id: "selector.range", literal: "checked", pairs: 7, complement: true },
    StringSite { id: "facts.weights", literal: "public", pairs: 6, complement: false },
    StringSite { id: "facts.range", literal: "checked", pairs: 7, complement: false },
];
// IDs are local to each distinct site above. Unequal length stops immediately;
// equal lengths compare at most literal.len() pairs, regardless of stored size.
const STRING: &[Event] = &[
    call::<V, S>("Value.as_str", true), branch::<V>("Value.String.match", false),
    bind::<&String>("String.loan", false), call::<&String, L>("String.deref", false),
    bind::<S>("as_str.Some", true), bind::<S>("as_str.None", true),
    bind::<L>("literal", false), bind::<S>("rhs.Some", true),
    call::<(&S, &S), bool>("Option.eq", false),
    branch::<S>("lhs.Option.match", true), branch::<S>("rhs.Option.match", true),
    call::<(L, L), bool>("str.eq", false),
    call::<L, usize>("lhs.len", false), call::<L, usize>("rhs.len", false),
    call::<(usize, usize), bool>("length.eq", false), branch::<bool>("length.equal", false),
    bind::<bool>("eq.result", false), transfer::<S>("as_str.return", 2),
    transfer::<bool>("eq.return", 2),
];
const BYTE_PAIR: &[Event] = &[
    call::<(u8, u8), bool>("value.byte.eq", false), branch::<bool>("value.byte.continue", false),
];
const COMPLEMENT: &[Event] = &[call::<bool, bool>("Option.ne.complement", false)];
const UNSIGNED_SITES: [&str; 4] = ["selector.activation", "facts.activation", "facts.input", "facts.output"];
const UNSIGNED: &[Event] = &[
    call::<V, U>("Value.as_u64", true), branch::<V>("Value.Number.match", false),
    bind::<N>("Number.loan", false), call::<N, U>("Number.as_u64", true),
    branch::<N>("Number.repr.match", false), bind::<u64>("PosInt.payload", false),
    bind::<U>("PosInt.Some", true), bind::<U>("NegInt.Float.None", true),
    bind::<U>("nonnumber.None", true), transfer::<U>("nested.outer.return", 4),
];

const SELECTOR_ENTRY: &[Event] = &[
    call::<V, R>("from_params_bounded", true), branch::<G>("storage.match", true),
    bind::<V>("storage.guard.loan", false),
];
// Generic only to retain the actual inferred closure type. Not a function pointer.
const fn range_rows<Z: FnOnce(u64) -> bool>(_: &Z) -> [Event; 18] {
    [bind::<Z>("range.closure", false), call::<(U, Z), bool>("Option.is_some_and", false),
        branch::<U>("is_some_and.match", true), call::<(Z, u64), bool>("range.dispatch", false),
        bind::<u64>("range.value", false), bind::<u64>("range.start", false),
        bind::<u64>("range.end", false), bind::<RangeInclusive<u64>>("range.aggregate", false),
        call::<(&RangeInclusive<u64>, &u64), bool>("range.contains", false),
        call::<(&u64, &u64), bool>("range.lower.le", false),
        call::<(&u64, &u64), bool>("range.upper.le", false), branch::<bool>("range.and", false),
        bind::<bool>("range.result", false), call::<bool, bool>("range.not", false),
        call::<&RangeInclusive<u64>, Bound<&u64>>("range.start_bound", true),
        branch::<Bound<&u64>>("range.start_bound.match", true),
        call::<&RangeInclusive<u64>, Bound<&u64>>("range.end_bound", true),
        branch::<Bound<&u64>>("range.end_bound.match", true)]
}
const PRESENCE: &[Event] = &[
    call::<&G, bool>("Option.is_some", false), branch::<G>("presence.match", true),
];
const SELECTOR_GATES: &[Event] = &[
    branch::<bool>("storage.compact.guard", false),
    branch::<bool>("or.weights", false), branch::<bool>("or.range", false),
    branch::<bool>("or.activation", false), branch::<bool>("or.lookup", false),
    branch::<bool>("or.selection", false), branch::<bool>("compact.if", false),
];
const SELECTOR_EXIT: &[Event] = &[
    bind::<SourceStorage>("Expanded", true), bind::<R>("Ok.Expanded", true),
    bind::<SourceStorage>("Compact", true), bind::<R>("Ok.Compact", true),
    bind::<SourceStorageError>("UnsupportedCompactComposition", true), bind::<R>("Err.Unsupported", true),
    bind::<SourceStorageError>("NoncanonicalChoice", true), bind::<R>("Err.Noncanonical", true),
    transfer::<R>("selector.return", 2), bind::<R>("observer.storage.local", true),
];
const FACTS_ENTRY: &[Event] = &[
    call::<V, F>("observe", false), bind::<V>("params.local", false), bind::<V>("budget.local", false),
];
const ACTIVATION_ENTRY: &[Event] = &[
    branch::<G>("activation.get.match", true), bind::<V>("activation.value.loan", false),
];
const fn narrow_rows<Z: FnOnce(u64) -> J>(_: &Z) -> [Event; 21] {
    [bind::<Z>("narrow.closure", false), call::<(U, Z), J>("Option.and_then", true),
        branch::<U>("and_then.match", true), call::<(Z, u64), J>("narrow.dispatch", true),
        call::<u64, I>("u32.try_from", true), call::<(u64, u64), bool>("u32.upper.compare", false),
        branch::<bool>("u32.upper.match", false), bind::<u32>("u32.payload", false),
        bind::<I>("conversion.Ok", true), bind::<I>("conversion.Err", true),
        call::<I, J>("Result.ok", true), branch::<I>("Result.ok.match", true),
        bind::<J>("ok.Some", true), bind::<J>("ok.None", true),
        transfer::<TryFromIntError>("conversion.error.payload", 1), bind::<J>("and_then.None", true),
        transfer::<J>("and_then.return", 2), branch::<J>("activation.final.match", true),
        bind::<Activation>("activation.Absent", true), bind::<Activation>("activation.Invalid", true),
        bind::<Activation>("activation.Explicit", true)]
}
const FACTS_EXIT: &[Event] = &[
    transfer::<R>("field.storage", 1), transfer::<bool>("field.public_weights", 1),
    transfer::<bool>("field.checked_range", 1), transfer::<Activation>("field.activation", 1),
    transfer::<U>("field.max_input_tokens", 1), transfer::<U>("field.max_new_tokens", 1),
    bind::<F>("facts.aggregate", false), transfer::<F>("observe.return", 2),
];

// Typed witnesses reproduce the exact two noncapturing expressions pinned by
// the source oracle, without observing anything or coercing them to fn pointers.
const RANGE_ROWS: [Event; 18] = range_rows(&|v: u64| (1..=1024).contains(&v));
const NARROW_ROWS: [Event; 21] = narrow_rows(&|n: u64| u32::try_from(n).ok());
const RANGE_CELL: Cell = RANGE_ROWS[0].cells[0];
const NARROW_CELL: Cell = NARROW_ROWS[0].cells[0];

const fn layout<T>(bytes: usize, align: usize) -> bool { size_of::<T>() == bytes && align_of::<T>() == align }
const fn reviewed_layout() -> bool {
    layout::<usize>(8, 8) && layout::<V>(8, 8) && layout::<N>(8, 8) && layout::<L>(16, 8)
        // Also reject the observable representation changes of the two excluded
        // serde features; dependency/toolchain provenance still needs its pin.
        && layout::<Number>(16, 8) && layout::<Value>(32, 8)
        && layout::<serde_json::Map<String, Value>>(24, 8)
        && layout::<S>(16, 8) && layout::<G>(8, 8) && layout::<U>(16, 8) && layout::<J>(8, 4)
        && layout::<I>(8, 4) && layout::<TryFromIntError>(0, 1)
        && layout::<bool>(1, 1) && layout::<u8>(1, 1) && layout::<u32>(4, 4) && layout::<u64>(8, 8)
        && layout::<SourceStorage>(1, 1) && layout::<SourceStorageError>(1, 1) && layout::<R>(2, 1)
        && layout::<Activation>(8, 4) && layout::<F>(48, 8)
        && layout::<RangeInclusive<u64>>(24, 8) && layout::<Bound<&u64>>(16, 8)
        && layout::<(&S, &S)>(16, 8) && layout::<(L, L)>(32, 8)
        && layout::<(usize, usize)>(16, 8) && layout::<(u8, u8)>(2, 1)
        && layout::<(&RangeInclusive<u64>, &u64)>(16, 8) && layout::<(&u64, &u64)>(16, 8)
        && RANGE_CELL.layout[0] == 0 && RANGE_CELL.layout[1] == 1
        && NARROW_CELL.layout[0] == 0 && NARROW_CELL.layout[1] == 1
        && RANGE_ROWS[1].cells[0].layout[0] == 16 && RANGE_ROWS[1].cells[0].layout[1] == 8
        && RANGE_ROWS[3].cells[0].layout[0] == 8 && RANGE_ROWS[3].cells[0].layout[1] == 8
        && NARROW_ROWS[1].cells[0].layout[0] == 16 && NARROW_ROWS[1].cells[0].layout[1] == 8
        && NARROW_ROWS[3].cells[0].layout[0] == 8 && NARROW_ROWS[3].cells[0].layout[1] == 8
}

macro_rules! work {
    ($events:expr) => { match fold($events) { Ok(w) => w, Err(e) => return Err(e) } };
}
const fn strings(site: StringSite) -> Result<u128, QuoteError> {
    let bytes = checked!(site.pairs.checked_mul(work!(BYTE_PAIR)));
    let out = checked!(work!(STRING).checked_add(bytes));
    if site.complement { Ok(checked!(out.checked_add(work!(COMPLEMENT)))) } else { Ok(out) }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ObserverTailOnly {
    pub(super) selector: u64, pub(super) facts: u64, pub(super) total: u64,
}

const fn finish(selector: u128, facts: u128) -> Result<ObserverTailOnly, QuoteError> {
    let total = checked!(selector.checked_add(facts));
    if total > u64::MAX as u128 { return Err(QuoteError::Overflow); }
    Ok(ObserverTailOnly { selector: selector as u64, facts: facts as u64, total: total as u64 })
}
const fn quote_observer_tail_only() -> Result<ObserverTailOnly, QuoteError> {
    if !reviewed_layout() { return Err(QuoteError::UnsupportedLayout); }
    let mut selector = work!(SELECTOR_ENTRY);
    let mut i = 0;
    while i < 3 {
        let s = match strings(STRING_SITES[i]) { Ok(w) => w, Err(e) => return Err(e) };
        selector = checked!(selector.checked_add(s));
        i += 1;
    }
    selector = checked!(selector.checked_add(work!(UNSIGNED)));
    selector = checked!(selector.checked_add(work!(&RANGE_ROWS)));
    selector = checked!(selector.checked_add(checked!(3u128.checked_mul(work!(PRESENCE)))));
    selector = checked!(selector.checked_add(work!(SELECTOR_GATES)));
    selector = checked!(selector.checked_add(work!(SELECTOR_EXIT)));
    let mut facts = work!(FACTS_ENTRY);
    while i < 5 {
        let s = match strings(STRING_SITES[i]) { Ok(w) => w, Err(e) => return Err(e) };
        facts = checked!(facts.checked_add(s));
        i += 1;
    }
    facts = checked!(facts.checked_add(work!(ACTIVATION_ENTRY)));
    facts = checked!(facts.checked_add(checked!(3u128.checked_mul(work!(UNSIGNED)))));
    facts = checked!(facts.checked_add(work!(&NARROW_ROWS)));
    facts = checked!(facts.checked_add(work!(FACTS_EXIT)));
    finish(selector, facts)
}

// Dormant const Result, monomorphic and stored. No joined output-handoff claim.
pub(super) const FIXED_OBSERVER_TAIL_ONLY: Result<ObserverTailOnly, QuoteError> = quote_observer_tail_only();

#[cfg(test)]
#[path = "experiment_observation_tail_quote_tests.rs"]
mod tests;
