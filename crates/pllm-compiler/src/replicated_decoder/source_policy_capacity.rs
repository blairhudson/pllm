//! Inactive literal policy census. Excludes alternate admitted_* entry paths,
//! checked_public, Models private controls and the separately owned SDK body.
use super::*;
use crate::original_source::{fixed_add, fixed_max, fixed_mul};
use std::{convert::Infallible, mem::size_of, ops::{ControlFlow, Range, RangeInclusive}};

type PV = OwnedCharged<json::ImportedValue>;
type P = &'static PV;
type IP = &'static json::ImportedValue;
type J = &'static serde_json::Value;
type JM = &'static serde_json::Map<String, serde_json::Value>;
type S = &'static str;
type Bytes = &'static [u8];
type Budget = pllm_garble::shared_allocation::Budget;
type BudgetRef = &'static Budget;
type OJ = Option<J>;
type OP = Option<P>;
type OS = Option<S>;
type OU = Option<u64>;
type OU32 = Option<u32>;
type OU128 = Option<u128>;
type OJM = Option<JM>;
type Pol = ServerSourcePolicy<'static>;
type PolRef = &'static Pol;
type PreparedRef = &'static original_source::PrivatePreparedConfiguration;
type Lim = original_source::Limits;
type Work = DecoderWorkload;
type Sum = pllm_models::SourceScalarSummary;
type SumRef = &'static Sum;
type SumErr = pllm_models::SourceScalarSummaryError;
type Storage = crate::replicated_decoder::sdk::SourceStorage;
type StorageErr = crate::replicated_decoder::sdk::SourceStorageError;
type Conv = std::num::TryFromIntError;
type RA = RangeInclusive<u32>;
type RO = RangeInclusive<u64>;
type RI = Range<u64>;
type Choice = (Lim, Storage);
type CM = (&'static u128,);
type CC = (&'static P,);
type Z = ();
type Row = (usize, usize); // additive bytes, largest actual nominal layout

const fn a<T>(n: usize) -> Row { (fixed_mul(fixed_mul(2, n), size_of::<T>()), size_of::<T>()) }
const fn v<T>(n: usize) -> Row { (fixed_mul(fixed_mul(4, n), size_of::<T>()), size_of::<T>()) }
const fn join(rows: &[Row]) -> Row {
    let mut out = (0, 0);
    let mut i = 0;
    while i < rows.len() {
        out.0 = fixed_add(out.0, rows[i].0);
        out.1 = fixed_max(&[out.1, rows[i].1]);
        i = fixed_add(i, 1);
    }
    out
}
const fn b<A, T>(n: usize) -> Row { join(&[a::<A>(n), v::<T>(n)]) }
const fn e<T, X>(n: usize) -> Row {
    let row = join(&[v::<T>(n), v::<Option<T>>(n), v::<Result<T, X>>(n),
        v::<ControlFlow<Result<Infallible, X>, T>>(n), v::<Result<Infallible, X>>(n)]);
    (row.0, fixed_max(&[row.1, size_of::<X>()]))
}

const ENDPOINTS: Row = join(&[
    e::<Pol, Error>(2), e::<Choice, Error>(1), e::<Sum, Error>(2),
    e::<u64, Error>(10), e::<u128, Error>(1), e::<u32, Error>(1),
    e::<u64, Conv>(1), e::<u32, Conv>(1), e::<JM, Error>(1),
]);

// A.2: actual accessor tuples and by-value resources, not scalar surrogates.
const ACCESS: Row = join(&[
    // policy_work
    b::<(P,), BudgetRef>(4), b::<(P,), IP>(3), b::<(IP,), Bytes>(1), b::<(Bytes,), usize>(1),
    b::<(IP,), json::Resources>(2), v::<json::Work>(2), v::<u128>(2), b::<(usize,), u128>(1),
    // choice_at_limit
    b::<(P,), IP>(2), b::<(IP,), J>(2), b::<(J, S), J>(1), a::<(J,)>(1), b::<(JM,), usize>(1),
    // from_server_json
    b::<(P,), BudgetRef>(2), b::<(P,), IP>(2), b::<(IP,), Bytes>(1), b::<(Bytes,), usize>(1),
    b::<(IP,), J>(1), b::<(J, S), J>(20), b::<(J, S), OJ>(3), b::<(J,), OS>(7), b::<(J,), OU>(4),
    // bounded and bootstrap getter
    b::<(P,), IP>(3), b::<(IP,), Bytes>(2), b::<(Bytes,), usize>(1), b::<(Bytes,), bool>(1),
    b::<(IP,), J>(1), b::<(PreparedRef,), P>(1),
]);

const GUARDS: Row = join(&[
    // policy_work: OR, NOT, scalar comparisons, two Budget identities
    b::<(bool, bool), bool>(1), b::<(bool,), bool>(2), b::<(u64, u64), bool>(1),
    b::<(usize, usize), bool>(1), b::<(*const Budget, *const Budget), bool>(2),
    // prepay, choice
    b::<(bool,), bool>(1), b::<(usize, usize), bool>(1),
    // server: six OR, two AND, one NOT
    b::<(bool, bool), bool>(6), b::<(bool, bool), bool>(2), b::<(bool,), bool>(1),
    b::<(u64, u64), bool>(1), b::<(usize, usize), bool>(1),
    b::<(&'static OS, &'static OS), bool>(7), b::<(&'static OU, &'static OU), bool>(1),
    b::<(&'static Storage, &'static Storage), bool>(2), b::<(*const Budget, *const Budget), bool>(1),
    // bounded: outer eleven OR / six direct u64 comparisons, plus closure and two guards
    b::<(bool, bool), bool>(13), b::<(bool,), bool>(1), b::<(u64, u64), bool>(9),
    b::<(usize, usize), bool>(3), b::<(&'static WeightMode, &'static WeightMode), bool>(1),
    b::<(&'static RangePolicy, &'static RangePolicy), bool>(1),
    // limits_for
    b::<(bool, bool), bool>(3), b::<(bool,), bool>(1), b::<(u64, u64), bool>(3),
    b::<(*const PV, *const PV), bool>(1),
    // scalar methods, max, widening, eager defaults
    b::<(SumRef,), u64>(4), b::<(SumRef,), u64>(1), b::<(u64, u64), u64>(2),
    b::<(u32,), u64>(2), b::<(), ExecutionPolicy>(2), b::<(u64,), u128>(1),
]);

const OPTIONS: Row = join(&[
    // Ranges, iterator, Option matching (not boolean surrogates)
    v::<(u32, u32)>(1), v::<RA>(1), b::<(&'static RA, &'static u32), bool>(1),
    v::<(u64, u64)>(1), v::<RO>(1), b::<(&'static RO, &'static u64), bool>(1),
    v::<(u64, u64)>(1), v::<RI>(1), a::<(RI,)>(1), v::<RI>(1),
    b::<(&'static mut RI,), OU>(1), a::<(OU,)>(1),
    a::<(OP,)>(1), v::<P>(1), a::<(OP,)>(1), v::<P>(1), a::<(OJ,)>(1), v::<J>(1),
    // Eight combinators; captures and closure calls are separate transfers.
    a::<(OU128, CM)>(1), v::<CM>(1), a::<(u128, &'static u128)>(1), v::<OU128>(1), v::<OU128>(1),
    a::<(OU128, CC)>(1), v::<CC>(1), a::<(u128, &'static P)>(1), v::<OU128>(1),
    a::<(OU128, Z)>(1), v::<Z>(1), a::<(u128,)>(1), v::<OU>(1),
    a::<(OJ, OU, Z)>(1), v::<Z>(1), a::<(J,)>(1), v::<OU>(1), v::<OU>(1),
    a::<(OU, Z)>(1), v::<Z>(1), a::<(u64,)>(1), v::<OU32>(1),
    a::<(OU, Z)>(1), v::<Z>(1), b::<(u64,), bool>(1), v::<bool>(1),
    a::<(OP, Z)>(1), v::<Z>(1), b::<(P,), J>(1), v::<OJ>(1),
    a::<(OJ, Z)>(1), v::<Z>(1), b::<(J,), bool>(1), v::<bool>(1),
    // Other Option operations and literal values. .ok outputs belong to raw E.
    b::<(&'static OJ,), bool>(1), a::<(Result<u64, Conv>,)>(1), a::<(Result<u32, Conv>,)>(1),
    v::<OU>(2), v::<OS>(7), v::<WeightMode>(1), v::<RangePolicy>(1), v::<Storage>(2),
]);

const ARITHMETIC: Row = join(&[
    // bounded guard + two endpoint calls; policy final subtraction; prepay two
    a::<(u64, u64)>(3), v::<OU>(1), a::<(u64, u64)>(1), a::<(u64, u64)>(2),
    // policy_work arithmetic contributes three of its six intermediate OU128;
    // the other three are explicit closure/combinator outputs in OPTIONS.
    a::<(u128, u128)>(3), v::<OU128>(3), a::<(u128, u128)>(1), v::<OU128>(1),
    a::<(u128,)>(1), a::<(u64,)>(1),
    a::<(OU, Error)>(8), a::<(OU128, Error)>(1), a::<(OU32, Error)>(1), a::<(OJM, Error)>(1),
]);

const CALLS_AND_LOCALS: Row = join(&[
    a::<(P, P, OP, Work)>(1), a::<(PreparedRef, u64)>(1), a::<(P, P, OP, Work, u64)>(1),
    a::<(u128, u64)>(1), a::<(P, P, OJ, Work)>(1), a::<(PolRef, P, Work)>(1),
    a::<(u64, u64, P, Work, WeightMode, ExecutionPolicy)>(1), a::<(J, Work)>(2), a::<(SumErr,)>(2),
    a::<(Result<Sum, SumErr>, Z)>(2), v::<Z>(2),
    a::<(Result<Storage, StorageErr>, Z)>(1), v::<Z>(1),
    a::<(Result<(), original_source::Error>, Z)>(1), v::<Z>(1),
    v::<(P, u64)>(1), v::<(u128, u64)>(1), v::<(u64, u64)>(1), v::<(Lim, u64, OJ)>(1),
    v::<(J, J, Storage, u32, Pol, ExecutionPolicy, OJ)>(1),
    v::<(J, u64, u64, Work, Sum, OU, Lim, DecoderExpansionBudget, ConfigLowererLimits)>(1),
    v::<Error>(30),
]);
const CONTROLS: Row = join(&[ACCESS, GUARDS, OPTIONS, ARITHMETIC, CALLS_AND_LOCALS]);

// Outer boundaries are nominal dependencies only; their bytes remain in caller.
const OUTER: Row = join(&[
    a::<(P, PreparedRef, OP, Work)>(0), a::<(J,)>(0), a::<(StorageErr,)>(0),
    a::<(original_source::Error,)>(0), e::<Choice, Error>(0), e::<Lim, Error>(0),
    e::<Sum, SumErr>(0), e::<(), original_source::Error>(0), e::<(), Error>(0),
    e::<Storage, StorageErr>(0), e::<Storage, Error>(0),
]);
pub(in crate::replicated_decoder) const POLICY_ENDPOINT_BYTES: usize = ENDPOINTS.0;
pub(in crate::replicated_decoder) const POLICY_CONTROL_BYTES: usize = CONTROLS.0;
pub(in crate::replicated_decoder) const POLICY_NOMINAL_MAX: usize = fixed_max(&[
    ENDPOINTS.1, CONTROLS.1, OUTER.1, crate::replicated_decoder::sdk::SDK_SELECTOR_NOMINAL_MAX,
]);
