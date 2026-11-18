//! Inactive finite() source inventory, not a Certificate evaluator or query fee.
//!
//! This composes typed metadata for Certificate::finite and its owned scalar
//! helpers only. No Certificate value, plan scan, closure execution, factory,
//! caller integration, telemetry, authority, payment or projection-body rows.
//!
//! ABI gate: F0..F3 MUST be the four source and_then closure types, inferred in
//! the same lexical context. FnOnce constrains signatures, not capture identity.
//! Capture formation/dereference rows below require A0=&e, A1=empty,
//! A2=(&e,&self.name_bytes), A3=&e. Independent tests witness actual layouts.
//! No monomorphic constant/accepted fee is exported from these generic rows.

use super::*;
use super::super::{Certificate as C, FiniteBounds as Q, Pair, ProjectionError as E};
use crate::bounded_index::Error as B;

type U = u128;
type Z = usize;

// Each use below is a separate textual site. Helpers are const row syntax,
// not runtime implementation frames. Retirement is an explicit second cell at
// each named local, including early-return paths; no path-count multiplication.
pub(super) const fn local<T>() -> Result<Row, ArithmeticError> {
    union([checked!(cell::<T>()), checked!(cell::<T>())])
}

pub(super) const fn chk<T>() -> Result<Row, ArithmeticError> { plain::<(T, T), Option<T>>() }
const fn try_o<T>() -> Result<Row, ArithmeticError> { ctl(checked!(option_errors::<T>()), 5) }
const fn try_r<T, X>() -> Result<Row, ArithmeticError> { ctl(checked!(errors::<T, X>()), 5) }

const fn ok_or<T, X>() -> Result<Row, ArithmeticError> {
    union([checked!(plain::<(Option<T>, X), Result<T, X>>()),
        checked!(ctl(checked!(profiles([slot::<Option<T>>(), slot::<X>(), slot::<T>(),
            slot::<Result<T, X>>() ])), 2))])
}

pub(super) const fn or<T, X>() -> Result<Row, ArithmeticError> {
    union([checked!(cell::<X>()), checked!(ok_or::<T, X>()), checked!(try_r::<T, X>())])
}

// Actual named captured-reference reads plus dereference expressions. The
// resulting scalar is a returned operand, not an additional invented local.
const fn deref<T>() -> Result<Row, ArithmeticError> {
    union([checked!(cell::<&T>()), checked!(plain::<(&T,), T>())])
}

const fn callback<F>() -> Result<Row, ArithmeticError>
where F: FnOnce(U) -> Option<U>,
{
    union([
        checked!(local::<F>()), // capture construct/retire
        checked!(plain::<(Option<U>, F), Option<U>>()), // and_then receiver/item
        checked!(ctl(checked!(profiles([slot::<Option<U>>(), slot::<F>(), slot::<U>(),
            slot::<Option<U>>() ])), 2)), // select and forward
        checked!(plain::<(F, (U,)), Option<U>>()), // consuming FnOnce receiver
        checked!(local::<U>()), // callback x
        checked!(cell::<Option<U>>()), // callback tail
    ])
}

// Hchecked_add/Hchecked_mul: identical typed sites, distinct expanded bodies.
// No ? here: these helpers tail-return their ok_or Result.
pub(super) const fn checked_integer_body() -> Result<Row, ArithmeticError> {
    union([
        checked!(local::<U>()), checked!(local::<U>()), // a,b
        checked!(cell::<U>()), checked!(cell::<U>()), checked!(chk::<U>()),
        checked!(cell::<B>()), checked!(ok_or::<U, B>()),
        checked!(cell::<Result<U, B>>()),
    ])
}

pub(super) const fn search_body() -> Result<Row, ArithmeticError> {
    union([
        checked!(local::<Z>()), checked!(cell::<Z>()),
        checked!(plain::<(Z,), u32>()), // leading_zeros
        checked!(cell::<u32>()), checked!(plain::<(u32, u32), u32>()), // BITS - return
        checked!(cell::<u32>()), checked!(plain::<(u32,), U>()), // cast
        checked!(cell::<U>()),
    ])
}

pub(super) const fn from_body() -> Result<Row, ArithmeticError> {
    union([
        checked!(local::<B>()), checked!(cell::<B>()),
        checked!(plain::<(B,), E>()), // Storage(value), primitive enum construction
        checked!(cell::<E>()),
    ])
}

pub(super) const fn conversion() -> Result<Row, ArithmeticError> {
    // The actual direct From function item, never a closure or fn pointer.
    from_conversion::<B, E, _>(&<E as From<B>>::from)
}

pub(super) const fn sort_body() -> Result<Row, ArithmeticError> {
    union([
        checked!(local::<Z>()), // parameter n
        checked!(cell::<Z>()), checked!(cell::<Z>()),
        checked!(plain::<(Z, Z), bool>()), checked!(branch()), // n < 2
        checked!(cell::<U>()), checked!(finish::<U, B>()), // early Ok(0)
        checked!(cell::<Z>()), checked!(cell::<Z>()), checked!(plain::<(Z, Z), Z>()), // n/2
        checked!(cell::<Z>()), checked!(plain::<(Z,), U>()), // cast
        checked!(cell::<Z>()), checked!(cell::<Z>()), checked!(plain::<(Z, Z), Z>()), // n-1
        checked!(cell::<Z>()), checked!(plain::<(Z,), U>()), // cast
        checked!(edge::<(U, U), U, B>()), checked!(checked_integer_body()), // checked_add, ?
        checked!(local::<U>()), // sifts
        checked!(cell::<U>()), checked!(cell::<U>()), // 2,sifts
        checked!(edge::<(U, U), U, B>()), checked!(checked_integer_body()), // inner checked_mul, ?
        checked!(cell::<Z>()), checked!(plain::<(Z,), U>()), checked!(search_body()),
        checked!(plain::<(U, U), Result<U, B>>()), checked!(checked_integer_body()), // tail mul, no ?
        checked!(cell::<Result<U, B>>()),
    ])
}

pub(super) const fn f00() -> Result<Row, ArithmeticError> {
    union([
        checked!(edge::<(C,), Q, E>()), checked!(local::<C>()), // finite entry/self
        checked!(cell::<E>()), checked!(local::<E>()), // BoundOverflow, overflow
        checked!(cell::<Z>()), checked!(cell::<Z>()), checked!(chk::<Z>()), // operations*2
        checked!(or::<Z, E>()), checked!(local::<Z>()), // m
        checked!(cell::<Z>()), checked!(plain::<(Z,), U>()), checked!(local::<U>()), // m as U, e
        checked!(cell::<Z>()), checked!(plain::<(Z,), U>()), checked!(local::<U>()), // operations as U,n
    ])
}

pub(super) const fn f01() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<Z>()), checked!(edge::<(Z,), U, B>()), checked!(sort_body()),
        checked!(conversion()), checked!(from_body()), checked!(try_r::<U, E>()),
        checked!(local::<U>()), // comparisons
    ])
}

pub(super) const fn a0<F>(_: &F) -> Result<Row, ArithmeticError>
where F: FnOnce(U) -> Option<U>,
{
    union([
        checked!(cell::<&U>()), // formation: borrow e
        checked!(callback::<F>()),
        checked!(cell::<U>()), checked!(deref::<U>()), checked!(chk::<U>()), // x+e
    ])
}

pub(super) const fn a1<F>(_: &F) -> Result<Row, ArithmeticError>
where F: FnOnce(U) -> Option<U>,
{
    union([
        checked!(callback::<F>()), // no capture formation
        checked!(plain::<(), Z>()), checked!(cell::<Z>()), checked!(plain::<(Z,), U>()), // size_of Pair cast
        checked!(cell::<U>()), checked!(chk::<U>()), // x*return
    ])
}

pub(super) const fn a2<F>(_: &F) -> Result<Row, ArithmeticError>
where F: FnOnce(U) -> Option<U>,
{
    union([
        checked!(cell::<&U>()), checked!(cell::<&Z>()), // formation: e,name_bytes
        checked!(callback::<F>()),
        checked!(deref::<Z>()), checked!(cell::<Z>()), checked!(plain::<(Z,), U>()),
        checked!(deref::<U>()), checked!(chk::<U>()), checked!(try_o::<U>()), // e*name_bytes?
        checked!(cell::<U>()), checked!(chk::<U>()), // x+return
    ])
}

pub(super) const fn a3<F>(_: &F) -> Result<Row, ArithmeticError>
where F: FnOnce(U) -> Option<U>,
{
    union([
        checked!(cell::<&U>()), checked!(callback::<F>()),
        checked!(deref::<U>()), checked!(cell::<U>()), checked!(chk::<U>()), checked!(try_o::<U>()),
        checked!(plain::<(), Z>()), checked!(cell::<Z>()), checked!(plain::<(Z,), U>()),
        checked!(chk::<U>()), checked!(try_o::<U>()), // *size_of usize?
        checked!(cell::<U>()), checked!(chk::<U>()), // x+return
    ])
}

pub(super) const fn f02<F>(closure: &F) -> Result<Row, ArithmeticError>
where F: FnOnce(U) -> Option<U>,
{
    union([
        checked!(cell::<Z>()), checked!(plain::<(Z,), U>()), // name_bytes cast
        checked!(cell::<U>()), checked!(chk::<U>()), checked!(or::<U, E>()), // +4
        checked!(cell::<U>()), checked!(chk::<U>()), // comparisons*return
        checked!(a0(closure)), checked!(or::<U, E>()), checked!(local::<U>()), // sort_work
    ])
}

pub(super) const fn f03<F1, F2, F3>(one: &F1, two: &F2, three: &F3) -> Result<Row, ArithmeticError>
where F1: FnOnce(U) -> Option<U>, F2: FnOnce(U) -> Option<U>, F3: FnOnce(U) -> Option<U>,
{
    union([
        checked!(cell::<U>()), checked!(cell::<U>()), checked!(chk::<U>()), // e*2
        checked!(a1(one)), checked!(a2(two)), checked!(a3(three)),
        checked!(or::<U, E>()), checked!(local::<U>()), // backing
    ])
}

pub(super) const fn f04() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<Z>()), checked!(plain::<(Z,), U>()), // attributes cast
        checked!(cell::<U>()), checked!(chk::<U>()), checked!(or::<U, E>()), // +1
        checked!(cell::<U>()), checked!(chk::<U>()), checked!(or::<U, E>()), // e*return
        checked!(local::<U>()), // attribute_successors
    ])
}

pub(super) const fn f05() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<U>()), checked!(cell::<U>()), checked!(plain::<(U, U), bool>()), checked!(branch()),
        checked!(cell::<U>()), // then 0
        checked!(cell::<U>()), checked!(cell::<U>()), checked!(plain::<(U, U), U>()), // else n-1
        checked!(cell::<U>()), checked!(local::<U>()), // if result; named previous
        checked!(cell::<U>()), checked!(cell::<U>()), checked!(chk::<U>()), checked!(or::<U, E>()), // n*previous
        checked!(cell::<U>()), checked!(plain::<(U, U), U>()), checked!(local::<U>()), // /2, known_comparisons
    ])
}

pub(super) const fn f06() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<Z>()), checked!(plain::<(Z,), U>()), // id_bytes cast
        checked!(cell::<U>()), checked!(chk::<U>()), checked!(or::<U, E>()), // +1
        checked!(cell::<U>()), checked!(chk::<U>()), checked!(or::<U, E>()), // known_comparisons*return
        checked!(local::<U>()), // known_span
    ])
}

pub(super) const fn f07() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<U>()), checked!(cell::<U>()), checked!(plain::<(U, U), bool>()), checked!(branch()),
        checked!(cell::<U>()), // then 0
        checked!(cell::<U>()), checked!(cell::<U>()), checked!(plain::<(U, U), U>()), // else e-1
        checked!(cell::<U>()), // conditional result, NOT a named previous local
        checked!(cell::<U>()), checked!(chk::<U>()), checked!(or::<U, E>()), // e*return
        checked!(cell::<U>()), checked!(plain::<(U, U), U>()), checked!(local::<U>()), // /2, shape_comparisons
    ])
}

pub(super) const fn f08() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<Z>()), checked!(plain::<(Z,), U>()), // separate name_bytes cast
        checked!(cell::<U>()), checked!(chk::<U>()), checked!(or::<U, E>()), // +1
        checked!(cell::<U>()), checked!(chk::<U>()), checked!(or::<U, E>()), // shape_comparisons*return
        checked!(local::<U>()), // shape_span
    ])
}

pub(super) const fn f09() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<U>()), checked!(cell::<U>()), checked!(chk::<U>()), checked!(or::<U, E>()),
        checked!(cell::<U>()), // discarded known_span+shape_span
        checked!(cell::<U>()), checked!(cell::<U>()), checked!(chk::<U>()), checked!(or::<U, E>()),
        checked!(cell::<U>()), // discarded known_comparisons+shape_comparisons
        checked!(cell::<Z>()), checked!(cell::<U>()), checked!(cell::<U>()),
        checked!(cell::<U>()), checked!(cell::<U>()), checked!(cell::<U>()), // six actual fields
        checked!(plain::<(Z, U, U, U, U, U), Q>()), checked!(finish::<Q, E>()),
        // Unlike plan F09.4, source has no named Q binding. Direct construction
        // and final Ok retain their rows; no fictitious Local<Q> retirement.
    ])
}

pub(super) const fn finite_rows<F0, F1, F2, F3>(zero: &F0, one: &F1, two: &F2, three: &F3)
    -> Result<Row, ArithmeticError>
where F0: FnOnce(U) -> Option<U>, F1: FnOnce(U) -> Option<U>,
    F2: FnOnce(U) -> Option<U>, F3: FnOnce(U) -> Option<U>,
{
    union([
        checked!(f00()), checked!(f01()), checked!(f02(zero)), checked!(f03(one, two, three)),
        checked!(f04()), checked!(f05()), checked!(f06()), checked!(f07()), checked!(f08()), checked!(f09()),
    ])
}
