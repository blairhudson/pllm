//! Row primitives, generic finite() inventory and inactive q00–q39 scalar leaves.
//!
//! Compiler-owned logical Call/Ctl metadata, built with checked const arithmetic.
//! These rows do not recurse into a callee, allocate, inspect a plan, acquire
//! authority or pay for execution. Certificate acquisition (`checked_for`),
//! fixture telemetry/checkpoints/debug assertions/counters, full projection body/
//! query inventories and production continuation/handoff remain separately unquoted.
//! In particular, these primitives do not price the instrumented wrapper.
//! The separate retirement bridge imports one owner-verified query evaluation;
//! its four-lifetime work outputs are not an evaluation fee or prior funding.

use std::{convert::Infallible, mem::{align_of, size_of}, ops::ControlFlow};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ArithmeticError { Overflow }

// `?` is intentionally not used: these definitions must remain const-evaluable.
macro_rules! checked {
    ($value:expr) => {
        match $value { Ok(value) => value, Err(error) => return Err(error) }
    };
}

const fn add(a: u128, b: u128) -> Result<u128, ArithmeticError> {
    match a.checked_add(b) { Some(value) => Ok(value), None => Err(ArithmeticError::Overflow) }
}

const fn mul(a: u128, b: u128) -> Result<u128, ArithmeticError> {
    match a.checked_mul(b) { Some(value) => Ok(value), None => Err(ArithmeticError::Overflow) }
}

const fn bytes_add(a: usize, b: usize) -> Result<usize, ArithmeticError> {
    match a.checked_add(b) { Some(value) => Ok(value), None => Err(ArithmeticError::Overflow) }
}

const fn bytes_mul(a: usize, b: usize) -> Result<usize, ArithmeticError> {
    match a.checked_mul(b) { Some(value) => Ok(value), None => Err(ArithmeticError::Overflow) }
}

/// A lexical sum of nominal slots, not a contiguous Rust allocation/layout.
/// `max_align` is retained independently: a zero-sized type can be highly aligned.
/// No padding, allocator overhead, private stack or resident backing is implied.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Profile { bytes: usize, max_size: usize, max_align: usize }

const EMPTY_PROFILE: Profile = Profile { bytes: 0, max_size: 0, max_align: 1 };

const fn slot<T>() -> Profile {
    Profile { bytes: size_of::<T>(), max_size: size_of::<T>(), max_align: align_of::<T>() }
}

// Infers the actual closure/function-item type; never coerces it to a fn pointer.
const fn slot_of<T>(_: &T) -> Profile { slot::<T>() }

const fn profiles<const N: usize>(items: [Profile; N]) -> Result<Profile, ArithmeticError> {
    let mut output = EMPTY_PROFILE;
    let mut index = 0;
    while index < N {
        let item = items[index];
        output.bytes = checked!(bytes_add(output.bytes, item.bytes));
        if item.max_size > output.max_size { output.max_size = item.max_size; }
        if item.max_align > output.max_align { output.max_align = item.max_align; }
        index += 1;
    }
    Ok(output)
}

const fn profile_times(item: Profile, occurrences: usize) -> Result<Profile, ArithmeticError> {
    if occurrences == 0 { return Ok(EMPTY_PROFILE); }
    Ok(Profile { bytes: checked!(bytes_mul(item.bytes, occurrences)), ..item })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Price { k: u128, v: u128, p: u128 }

impl Price {
    const fn total(self) -> Result<u128, ArithmeticError> {
        add(checked!(add(self.k, self.v)), self.p)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Row { price: Price, profile: Profile }

const EMPTY_ROW: Row = Row { price: Price { k: 0, v: 0, p: 0 }, profile: EMPTY_PROFILE };

/// Distinct textual sites union their profiles even on mutually exclusive paths.
const fn union<const N: usize>(items: [Row; N]) -> Result<Row, ArithmeticError> {
    let mut output = EMPTY_ROW;
    let mut index = 0;
    while index < N {
        let item = items[index];
        output.price.k = checked!(add(output.price.k, item.price.k));
        output.price.v = checked!(add(output.price.v, item.price.v));
        output.price.p = checked!(add(output.price.p, item.price.p));
        output.profile = checked!(profiles([output.profile, item.profile]));
        index += 1;
    }
    Ok(output)
}

/// Multiple executions of ONE site. Its lexical profile remains, including at 0.
/// The function is const-only metadata algebra; not an instrumented work meter.
const fn repeat(item: Row, executions: u128) -> Result<Row, ArithmeticError> {
    Ok(Row { price: Price {
        k: checked!(mul(item.price.k, executions)),
        v: checked!(mul(item.price.v, executions)),
        p: checked!(mul(item.price.p, executions)),
    }, profile: item.profile })
}

/// Multiple DISTINCT source occurrences. Unlike repeat, duplicates lexical slots.
const fn times(item: Row, occurrences: usize) -> Result<Row, ArithmeticError> {
    let repeated = checked!(repeat(item, occurrences as u128));
    Ok(Row { profile: checked!(profile_times(item.profile, occurrences)), ..repeated })
}

// Call(A,1) = (1,0,2*A); Ctl(U,e,1) = (0,e,2*U*(e+1)).
// Profiles retain the actual nominal members, not a fabricated size-U type.
const fn call(arguments_and_results: Profile) -> Result<Row, ArithmeticError> {
    Ok(Row { price: Price { k: 1, v: 0,
        p: checked!(mul(2, arguments_and_results.bytes as u128)) }, profile: arguments_and_results })
}

const fn ctl(controls: Profile, events: u128) -> Result<Row, ArithmeticError> {
    let extent = checked!(add(events, 1));
    let potential = checked!(mul(checked!(mul(2, controls.bytes as u128)), extent));
    Ok(Row { price: Price { k: 0, v: events, p: potential }, profile: controls })
}

const fn end<A, T>() -> Result<Profile, ArithmeticError> {
    profiles([checked!(profile_times(slot::<A>(), 2)), checked!(profile_times(slot::<T>(), 2))])
}

const fn errors<T, E>() -> Result<Profile, ArithmeticError> {
    profiles([slot::<T>(), slot::<Option<T>>(), slot::<Result<T, E>>(),
        slot::<ControlFlow<Result<Infallible, E>, T>>(), slot::<Result<Infallible, E>>()])
}

/// Option propagation is a different residual family; no Result is substituted.
const fn option_errors<T>() -> Result<Profile, ArithmeticError> {
    profiles([slot::<T>(), slot::<Option<T>>(),
        slot::<ControlFlow<Option<Infallible>, T>>(), slot::<Option<Infallible>>()])
}

const fn plain<A, T>() -> Result<Row, ArithmeticError> {
    union([checked!(call(checked!(end::<A, T>()))),
        checked!(ctl(checked!(profiles([slot::<A>(), slot::<T>()])), 2))])
}

const fn edge<A, T, E>() -> Result<Row, ArithmeticError> {
    union([checked!(call(checked!(end::<A, Result<T, E>>()))),
        checked!(ctl(checked!(errors::<T, E>()), 5))])
}

const fn option_edge<A, T>() -> Result<Row, ArithmeticError> {
    union([checked!(call(checked!(end::<A, Option<T>>()))),
        checked!(ctl(checked!(option_errors::<T>()), 5))])
}

const fn cell<T>() -> Result<Row, ArithmeticError> { ctl(slot::<T>(), 1) }
const fn branch() -> Result<Row, ArithmeticError> { cell::<bool>() }

const fn finish<T, E>() -> Result<Row, ArithmeticError> {
    ctl(checked!(profiles([slot::<T>(), slot::<Result<T, E>>()])), 2)
}

/// DIRECT From/enum-constructor FUNCTION-ITEM invocation boundary only: full
/// (X,) argument tuple and Y result, plus a retained inferred item cell.
///
/// Private API precondition: F is the actual direct function item, not a closure
/// or a coerced fn pointer. FnOnce establishes its signature but cannot enforce
/// that precondition. This is NOT a capturing-callback row: it contains no
/// callback receiver. Capturing callbacks require their own explicit receiver,
/// capture and invocation rows; a capture cell alone cannot supply those.
/// This does not price the conversion BODY or either caller's residual; those
/// must be explicit distinct sites via errors/edge/cell in the later inventory.
const fn from_conversion<X, Y, F>(_: &F) -> Result<Row, ArithmeticError>
where F: FnOnce(X) -> Y,
{
    union([checked!(plain::<(X,), Y>()), checked!(cell::<F>())])
}

/// Named direct FUNCTION-ITEM map_err transport, including consuming FnOnce and
/// forwarding into the direct item boundary. F must be the actual runtime item,
/// inferred from &item, never a coerced pointer or substitute closure. Signature
/// and layout witnesses alone cannot establish that source-identity premise.
/// The concrete helper body and caller's mapped residual/local remain separate.
/// Metadata never invokes F; this is not private std implementation pricing.
const fn named_mapper_transport<T, X, Y, F>(_: &F) -> Result<Row, ArithmeticError>
where F: FnOnce(X) -> Y,
{
    union([
        checked!(finite::local::<F>()),
        checked!(plain::<(Result<T, X>, F), Result<T, Y>>()),
        checked!(ctl(checked!(profiles([slot::<Result<T, X>>(), slot::<F>(),
            slot::<T>(), slot::<X>(), slot::<Y>(), slot::<Result<T, Y>>() ])), 2)),
        checked!(plain::<(F, (X,)), Y>()),
        checked!(cell::<F>()), checked!(cell::<X>()),
        checked!(plain::<(X,), Y>()),
    ])
}

#[path = "source_shape_projection_quote_finite.rs"]
mod finite;

#[path = "source_shape_projection_quote_query_bounds.rs"]
mod query_bounds;

#[path = "source_shape_projection_quote_retirement_bridge.rs"]
mod retirement_bridge;

#[path = "source_shape_projection_quote_initialized_pairs.rs"]
mod initialized_pairs;

#[cfg(test)]
#[path = "source_shape_projection_quote_retirement_bridge_tests.rs"]
mod retirement_bridge_tests;

#[cfg(test)]
#[path = "source_shape_projection_quote_query_bounds_tests.rs"]
mod query_bounds_tests;

#[cfg(test)]
#[path = "source_shape_projection_quote_finite_tests.rs"]
mod finite_tests;

#[cfg(test)]
#[path = "source_shape_projection_quote_tests.rs"]
mod tests;
