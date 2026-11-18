//! Inactive q36–q39 leaf: one Models evaluation, four future work lifetimes.
//! No query fee, sponsor, authority, admission or production consumer is added.
//! W.s remains one owner's lexical profile, not four allocations or a Compiler
//! Profile. q00–q35 success is a future composition premise, not a call here.

use super::*;
use super::finite::{chk, local, or};
use super::super::ProjectionError as E;
use pllm_models::owned_backing::{Error as M, retirement::{self as owner,
    LogicalRetirementWork as W, string_usize_sequence_retirement_bound_v1}};

#[derive(Debug, Eq, PartialEq)]
pub(super) struct RetirementBridge {
    pub(super) one: W,
    pub(super) k4: u128,
    pub(super) v4: u128,
    pub(super) p4: u128,
}

pub(super) fn retirement_overflow(_error: M) -> E { E::BoundOverflow }

pub(super) fn retirement_bridge(m: usize) -> Result<RetirementBridge, E> {
    let overflow = E::BoundOverflow;
    let rt = string_usize_sequence_retirement_bound_v1(m)
        .map_err(retirement_overflow)?; // q36
    let k4 = (rt.k as u128).checked_mul(4).ok_or(overflow)?; // q37
    let v4 = (rt.v as u128).checked_mul(4).ok_or(overflow)?; // q38
    let p4 = (rt.p as u128).checked_mul(4).ok_or(overflow)?; // q39
    Ok(RetirementBridge { one: rt, k4, v4, p4 })
}

// Metadata-only inventory. Models owns the complete raw Result boundary, its
// internal helper/body inventory and finish. No second raw call, raw-M residual
// or Models tail is added here. Maxima cover that whole scoped owner contract,
// including internal helper tuples; they are not inferred from W.s or bytes.
pub(super) const fn imported_query() -> Result<Row, ArithmeticError> {
    let row = Row {
        price: Price {
            k: owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_K as u128,
            v: owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_V as u128,
            p: owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_P as u128,
        },
        profile: Profile {
            bytes: owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_CONTROL_BYTES,
            max_size: owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_LAYOUT_MAX,
            max_align: owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_ALIGN_MAX,
        },
    };
    if checked!(row.price.total()) != owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_WORK as u128 {
        return Err(ArithmeticError::Overflow);
    }
    Ok(row)
}

pub(super) const fn mapper_body() -> Result<Row, ArithmeticError> {
    union([
        checked!(local::<M>()), // consumed _error: install/retire, no body read
        checked!(cell::<E>()), // BoundOverflow construction
        checked!(cell::<E>()), // helper tail
    ])
}

pub(super) const fn mapper_rows<F>(item: &F) -> Result<Row, ArithmeticError>
where F: FnOnce(M) -> E,
{
    union([checked!(named_mapper_transport::<W, M, E, F>(item)), checked!(mapper_body())])
}

pub(super) const fn entry() -> Result<Row, ArithmeticError> {
    union([checked!(edge::<(usize,), RetirementBridge, E>()), checked!(local::<usize>()),
        checked!(cell::<E>()), checked!(local::<E>())])
}

pub(super) const fn q36() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<usize>()), // m read; argument transport is imported
        checked!(imported_query()),
        checked!(mapper_rows(&retirement_overflow)),
        checked!(ctl(checked!(errors::<W, E>()), 5)), // mapped ? only
        checked!(local::<W>()),
    ])
}

// Three DISTINCT source sites, not four evaluations of the imported query.
const fn scaled_component() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<u64>()), checked!(plain::<(u64,), u128>()), // rt field cast
        checked!(cell::<u128>()), // literal 4
        checked!(chk::<u128>()), checked!(or::<u128, E>()),
        checked!(local::<u128>()),
    ])
}

pub(super) const fn q_rows() -> Result<[Row; 4], ArithmeticError> {
    Ok([checked!(q36()), checked!(scaled_component()),
        checked!(scaled_component()), checked!(scaled_component())])
}

pub(super) const fn output() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<W>()), checked!(cell::<u128>()),
        checked!(cell::<u128>()), checked!(cell::<u128>()),
        checked!(plain::<(W, u128, u128, u128), RetirementBridge>()),
        checked!(finish::<RetirementBridge, E>()),
    ])
}

pub(super) const fn retirement_bridge_rows() -> Result<Row, ArithmeticError> {
    union([checked!(entry()), checked!(union(checked!(q_rows()))), checked!(output())])
}
