//! INERT C9 CaptureReturnOnly: Run::run has returned; observe has returned F.
//! No Run/observe call, argument loan, or either callee's return traffic here.
//! Ends at the local Y returned to build_fn, not its closure/try_build caller.
//!
//! Qualified for the reviewed Rust 1.85.1 aarch64-apple-darwin layouts and serde_json 1.0.151
//! default,std scalar Number/B-tree Value (!arbitrary_precision, !preserve_order).
//! Layout checks do not establish toolchain/dependency provenance. Both arms are
//! prepaid alternatives, NOT simultaneous initialized stocks or a live peak.
//! Explicit drop(value) prices only C(Value, ()): never drop glue, tree/raw
//! backing, guard/Arc releases, allocator work, unwind, native stack or CPU.
//! No observer extraction/lookup, outer error recovery, payer, cap, custody,
//! route, admission, permission, or closed terminal tariff is supplied.

use super::{Error, ExperimentProjection, NativeError, OwnedCharged, Projected, Projection, Value};
use crate::logical_quote::{bind, branch, call, checked, fold, transfer, Event, QuoteError};
use std::mem::{align_of, size_of};

type A = OwnedCharged<Vec<u8>>;
type F = <ExperimentProjection as Projection>::Facts;
type P = Projected<F>;
type D = Error;
type E = NativeError;
type Y = Result<P, E>;
type R = Result<Value, D>;

// Payload bindings belong to alternative arms; no second Run return row.
const MATCH: &[Event] = &[
    branch::<R>("Run.result.match", true),
    bind::<Value>("Ok.value", true), bind::<D>("Err.error", true),
];
const SUCCESS: &[Event] = &[
    bind::<F>("facts.inner", false),
    call::<Value, ()>("drop.value.explicit.argument.only", false),
    transfer::<F>("facts.block.forward", 1), bind::<F>("facts.outer", false),
    transfer::<F>("Projected.facts", 1), transfer::<u128>("Projected.c9_work", 1),
    transfer::<A>("Projected.original", 1), bind::<P>("Projected.aggregate", false),
    bind::<Y>("Ok.Projected", true), transfer::<Y>("build.return", 2),
];
const ERROR: &[Event] = &[
    bind::<Option<D>>("failure.Some", true), transfer::<Option<D>>("failure.store", 1),
    bind::<E>("NativeError.Resource", true), bind::<Y>("Err.Resource", true),
    transfer::<Y>("build.return", 2),
];
// self.work.total and self.original are place projections: their traffic is
// exactly the u128/A field transfers above, not accessor method calls. Likewise
// *self.failure is a dereferenced field place, with no new local reference or
// reborrow argument binding. Some(error) is moved into that place once. The
// &value loan belongs to the excluded observer invocation. cfg(test) sentinels,
// shadow binding and probes are instrumentation, not production return rows.

const fn layout<T>(bytes: usize, align: usize) -> bool {
    size_of::<T>() == bytes && align_of::<T>() == align
}
const fn reviewed_layout() -> bool {
    // NativeError's spare discriminants encode Error's unit variants and
    // leave room for Option<Error>::None on this reviewed target.
    cfg!(all(target_arch = "aarch64", target_vendor = "apple", target_os = "macos"))
        && layout::<usize>(8, 8) && layout::<&mut Option<D>>(8, 8)
        && layout::<bool>(1, 1) && layout::<()>(0, 1) && layout::<u128>(16, 16)
        && layout::<Value>(32, 8) && layout::<R>(32, 8)
        && layout::<D>(1, 1) && layout::<Option<D>>(1, 1) && layout::<E>(1, 1)
        && layout::<A>(40, 8) && layout::<F>(48, 8)
        && layout::<P>(112, 16) && layout::<Y>(112, 16)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CaptureReturnOnly {
    pub(super) match_and_payloads: u64, pub(super) success: u64,
    pub(super) error: u64, pub(super) total: u64,
}

const fn finish(m: u128, success: u128, error: u128) -> Result<CaptureReturnOnly, QuoteError> {
    let total = checked!(checked!(m.checked_add(success)).checked_add(error));
    if total > u64::MAX as u128 { return Err(QuoteError::Overflow); }
    Ok(CaptureReturnOnly { match_and_payloads: m as u64, success: success as u64,
        error: error as u64, total: total as u64 })
}
const fn quote_capture_return_only() -> Result<CaptureReturnOnly, QuoteError> {
    if !reviewed_layout() { return Err(QuoteError::UnsupportedLayout); }
    let m = match fold(MATCH) { Ok(w) => w, Err(e) => return Err(e) };
    let success = match fold(SUCCESS) { Ok(w) => w, Err(e) => return Err(e) };
    let error = match fold(ERROR) { Ok(w) => w, Err(e) => return Err(e) };
    finish(m, success, error)
}
pub(super) const FIXED_CAPTURE_RETURN_ONLY: Result<CaptureReturnOnly, QuoteError> = quote_capture_return_only();

#[cfg(test)]
#[path = "json_value_projection_capture_return_quote_tests.rs"]
mod tests;
