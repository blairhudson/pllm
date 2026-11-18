//! INERT C9 LocalOutputHandoffOnly, strictly after CaptureReturnOnly.
//! Starts with build_fn's forwarding of the already-returned Y. Includes the
//! actual try_build `build(self.budget())?` payload/residual and alternative
//! result tails, then construct_local's result binding, mapper scheduling,
//! mapping and return. It does not invoke anything or quote invocation of the
//! builder, budget accessor, inline growth, or earlier construct_local work.
//!
//! Rust 1.85.1 aarch64-apple-darwin, serde_json 1.0.151 default,std scalar
//! Number/B-tree Value (!arbitrary_precision, !preserve_order). Layout checks
//! do not prove toolchain/dependency provenance. All alternative rows prepaid;
//! totals are cumulative logical K+V+P, NOT simultaneous initialized stocks.
//! Cell retirement is only logical &mut-T traffic, never qualified destruction,
//! raw/tree backing, guard/Arc release, allocator, unwind, CPU or native stack.
//! Wrapper transfers move inline owners, not a raw-byte copy. No payer, source
//! authority, admission wiring, retirement qualification or terminal tariff.

use super::{error_mapper, Error, ExperimentProjection, NativeError, OwnedCharged,
    Projected, Projection};
use crate::logical_quote::{bind, branch, call, checked, fold, transfer, Event, QuoteError};
use pllm_garble::shared_allocation::OwnedExternalCharge;
use std::{convert::Infallible, mem::{align_of, size_of}, ops::ControlFlow};

type F = <ExperimentProjection as Projection>::Facts;
type P = Projected<F>;
type E = NativeError;
type D = Error;
type Y = Result<P, E>;
type O = OwnedCharged<P>;
type Q = Result<O, E>;
type Z = Result<O, D>;
type Residual = Result<Infallible, E>;
type Flow = ControlFlow<Residual, P>;

// Try::branch and FromResidual are semantic Result operations, not guessed
// `match Y` with an untyped error. No second Capture::build return row.
const FORWARD_AND_TRY: &[Event] = &[
    transfer::<Y>("build_fn.return", 2),
    call::<(Y,), Flow>("try_build.Try.branch", true),
    branch::<Y>("Try.result.match", true),
    bind::<P>("Try.Ok.value", false), bind::<E>("Try.Err.error", true),
    bind::<Residual>("Try.Err.residual", true),
    bind::<Flow>("Try.Continue", true), bind::<Flow>("Try.Break", true),
    transfer::<Flow>("Try.branch.return", 2),
    branch::<Flow>("question.flow.match", true),
    bind::<P>("question.Continue.payload", false),
    bind::<Residual>("question.Break.residual", true),
];
const BUILD_SUCCESS: &[Event] = &[
    bind::<P>("try_build.payload", false),
    transfer::<P>("OwnedCharged.payload", 1),
    transfer::<OwnedExternalCharge>("OwnedCharged.charge.self", 1),
    bind::<O>("OwnedCharged.aggregate", false),
    bind::<Q>("try_build.Ok", true), transfer::<Q>("try_build.success.return", 2),
];
const BUILD_ERROR: &[Event] = &[
    call::<(Residual,), Q>("question.FromResidual", true),
    branch::<Residual>("FromResidual.match", true),
    bind::<E>("FromResidual.Err.error", true),
    call::<(E,), E>("From.identity", true), transfer::<E>("From.identity.return", 2),
    bind::<Q>("FromResidual.Err", true), transfer::<Q>("FromResidual.return", 2),
    transfer::<Q>("try_build.error.return", 2),
];
// M is the ACTUAL opaque lexical closure produced by error_mapper, not a fn
// pointer or a hand-written capture surrogate. Whole tuple padding is retained.
const fn mapper_schedule<M>() -> [Event; 8] {
    [bind::<Q>("construct_local.result", true),
     bind::<&Option<D>>("mapper.failure.loan", false),
     call::<(&Option<D>,), M>("mapper.factory", false),
     transfer::<&Option<D>>("mapper.capture.failure", 1),
     bind::<M>("mapper.closure", false), transfer::<M>("mapper.factory.return", 2),
     call::<(Q, M), Z>("Result.map_err", true),
     branch::<Q>("map_err.result.match", true)]
}
const MAP_SUCCESS: &[Event] = &[
    bind::<O>("map_err.Ok.output", false), bind::<Z>("map_err.Ok", true),
    transfer::<Z>("map_err.success.arm.forward", 1),
];
const fn map_error<M>() -> [Event; 13] {
    [bind::<E>("map_err.Err.native", true),
     call::<(M, (E,)), D>("mapper.FnOnce", true),
     bind::<Option<D>>("mapper.failure.copy", true),
     bind::<D>("mapper.Error.Native.eager", true),
     call::<(Option<D>, D), D>("Option.unwrap_or", true),
     branch::<Option<D>>("unwrap_or.match", true),
     bind::<D>("unwrap_or.Some.error", true),
     transfer::<D>("unwrap_or.Some.forward", 1),
     transfer::<D>("unwrap_or.None.default.forward", 1),
     transfer::<D>("unwrap_or.return", 2),
     transfer::<D>("mapper.return", 2),
     bind::<Z>("map_err.Err", true),
     transfer::<Z>("map_err.error.arm.forward", 1)]
}
const RETURN: &[Event] = &[
    transfer::<Z>("map_err.return", 2), transfer::<Z>("construct_local.return", 2),
];

const fn layout<T>(bytes: usize, align: usize) -> bool {
    size_of::<T>() == bytes && align_of::<T>() == align
}
const fn reviewed_layout<M>() -> bool {
    cfg!(all(target_arch = "aarch64", target_vendor = "apple", target_os = "macos"))
        && layout::<usize>(8, 8) && layout::<bool>(1, 1) && layout::<Infallible>(0, 1)
        && layout::<F>(48, 8) && layout::<P>(112, 16) && layout::<Y>(112, 16)
        && layout::<E>(1, 1) && layout::<D>(1, 1) && layout::<Option<D>>(1, 1)
        && layout::<OwnedExternalCharge>(16, 8) && layout::<O>(128, 16)
        && layout::<Q>(128, 16) && layout::<Z>(128, 16)
        && layout::<Residual>(1, 1) && layout::<Flow>(112, 16)
        && layout::<(Y,)>(112, 16) && layout::<(Residual,)>(1, 1)
        && layout::<(E,)>(1, 1) && layout::<(Option<D>, D)>(2, 1)
        && layout::<&Option<D>>(8, 8) && layout::<(&Option<D>,)>(8, 8)
        && layout::<M>(8, 8) && layout::<&M>(8, 8) && layout::<&mut M>(8, 8)
        && layout::<(M, (E,))>(16, 8) && layout::<(Q, M)>(144, 16)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LocalOutputHandoffOnly {
    pub(super) forward_and_try: u64, pub(super) build_success: u64, pub(super) build_error: u64,
    pub(super) mapper_schedule: u64, pub(super) map_success: u64, pub(super) map_error: u64,
    pub(super) returns: u64, pub(super) total: u64,
}
const fn finish(parts: [u128; 7]) -> Result<LocalOutputHandoffOnly, QuoteError> {
    let mut total = 0u128;
    let mut i = 0;
    while i < parts.len() {
        total = checked!(total.checked_add(parts[i]));
        i += 1;
    }
    if total > u64::MAX as u128 { return Err(QuoteError::Overflow); }
    Ok(LocalOutputHandoffOnly { forward_and_try: parts[0] as u64,
        build_success: parts[1] as u64, build_error: parts[2] as u64,
        mapper_schedule: parts[3] as u64, map_success: parts[4] as u64,
        map_error: parts[5] as u64, returns: parts[6] as u64, total: total as u64 })
}
const fn quote_with_mapper<M>() -> Result<LocalOutputHandoffOnly, QuoteError> {
    if !reviewed_layout::<M>() { return Err(QuoteError::UnsupportedLayout); }
    let rows: [&[Event]; 7] = [FORWARD_AND_TRY, BUILD_SUCCESS, BUILD_ERROR,
        &mapper_schedule::<M>(), MAP_SUCCESS, &map_error::<M>(), RETURN];
    let mut parts = [0u128; 7];
    let mut i = 0;
    while i < rows.len() {
        parts[i] = match fold(rows[i]) { Ok(w) => w, Err(e) => return Err(e) };
        i += 1;
    }
    finish(parts)
}
// Type inference only: no factory call, mapper creation, loan, or projection.
const fn quote_local_output_handoff_only<'a, M>(_: fn(&'a Option<D>) -> M)
    -> Result<LocalOutputHandoffOnly, QuoteError>
{
    quote_with_mapper::<M>()
}
pub(super) const FIXED_LOCAL_OUTPUT_HANDOFF_ONLY: Result<LocalOutputHandoffOnly, QuoteError> =
    quote_local_output_handoff_only(error_mapper);

#[cfg(test)]
#[path = "json_value_projection_local_output_handoff_quote_tests.rs"]
mod tests;
