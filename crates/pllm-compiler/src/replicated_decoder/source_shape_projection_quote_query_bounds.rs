//! Inactive q00–q35 scalar leaf; neither a body price nor a production query fee.
//! Certificate validity is a caller premise. No validation, finite(), factory,
//! telemetry, authority, retirement bridge or production caller is introduced.
//!
//! Narrow deviation from authoring plan line 176: q05 passes the PRIVATE NAMED
//! direct item conversion_overflow rather than an inaccessible closure. The same
//! actual item supplies const metadata and the independent ABI witness, without
//! executing it or coercing it to a function pointer. Consequently the inventory
//! includes an extra owned helper body and FnOnce-to-direct-item forwarding.
//! No other q syntax/order changes; this is not the future monolithic query ABI.

use super::*;
use super::finite::{chk, local, or};
use super::super::{Certificate as C, Pair, ProjectionError as E};
use std::num::TryFromIntError as X;

type U = u128;
type Z = usize;

#[derive(Debug, Eq, PartialEq)]
pub(super) struct QueryBounds {
    pub(super) n: U,
    pub(super) l: U,
    pub(super) i: U,
    pub(super) a: U,
    pub(super) e: U,
    pub(super) m: Z,
    pub(super) nm: U,
    pub(super) em: U,
    pub(super) ck: U,
    pub(super) cs: U,
    pub(super) ap: U,
    pub(super) an: U,
    pub(super) ip: U,
    pub(super) lp: U,
    pub(super) ks: U,
    pub(super) ss: U,
    pub(super) nc: U,
    pub(super) ns: U,
    pub(super) h: U,
    pub(super) s: U,
    pub(super) j: U,
    pub(super) b: U,
    pub(super) bs: U,
    pub(super) sw: U,
    pub(super) en: U,
    pub(super) ed: U,
    pub(super) ou: U,
    pub(super) hb: U,
    pub(super) np: U,
    pub(super) ep: U,
    pub(super) kn: U,
    pub(super) sn: U,
    pub(super) jt: U,
    pub(super) bt: U,
    pub(super) et: U,
    pub(super) ts: U,
}

// Private to the quote module (including its sibling test witness); never a
// crate/public API. Owned helper, not std's private map_err/FnOnce implementation.
pub(super) fn conversion_overflow(_error: X) -> E { E::BoundOverflow }

pub(super) fn query_bounds(certificate: C) -> Result<QueryBounds, E> {
    let overflow = E::BoundOverflow;
    let n = certificate.operations as u128; // q00
    let l = certificate.name_bytes as u128; // q01
    let i = certificate.id_bytes as u128; // q02
    let a = certificate.attributes as u128; // q03
    let e = n.checked_mul(2).ok_or(overflow)?; // q04
    let m = usize::try_from(e).map_err(conversion_overflow)?; // q05
    let nm = if n == 0 { 0 } else { n.checked_sub(1).ok_or(overflow)? }; // q06
    let em = if e == 0 { 0 } else { e.checked_sub(1).ok_or(overflow)? }; // q07
    let ck = n.checked_mul(nm).ok_or(overflow)? / 2; // q08
    let cs = e.checked_mul(em).ok_or(overflow)? / 2; // q09
    let ap = a.checked_add(1).ok_or(overflow)?; // q10
    let an = e.checked_mul(ap).ok_or(overflow)?; // q11
    let ip = i.checked_add(1).ok_or(overflow)?; // q12
    let lp = l.checked_add(1).ok_or(overflow)?; // q13
    let ks = ck.checked_mul(ip).ok_or(overflow)?; // q14
    let ss = cs.checked_mul(lp).ok_or(overflow)?; // q15
    let nc = ck.checked_add(cs).ok_or(overflow)?; // q16
    let ns = ks.checked_add(ss).ok_or(overflow)?; // q17
    let h = (usize::BITS - m.leading_zeros()) as u128; // q18
    let s = (e / 2).checked_add(em).ok_or(overflow)?; // q19
    let j = s.checked_mul(h).ok_or(overflow)?; // q20
    let b = 2u128.checked_mul(j).ok_or(overflow)?; // q21
    let bs = b.checked_mul(lp).ok_or(overflow)?; // q22
    let sw = b.checked_mul(l.checked_add(4).ok_or(overflow)?).ok_or(overflow)?.checked_add(e).ok_or(overflow)?; // q23
    let en = e.checked_mul(l).ok_or(overflow)?; // q24
    let ed = 2u128.checked_mul(e).ok_or(overflow)?; // q25
    let ou = 2u128.checked_mul(e).ok_or(overflow)?.checked_mul(size_of::<Pair>() as u128).ok_or(overflow)?; // q26
    let hb = ou.checked_add(en).ok_or(overflow)?.checked_add(ed.checked_mul(size_of::<usize>() as u128).ok_or(overflow)?).ok_or(overflow)?; // q27
    let np = n.checked_add(1).ok_or(overflow)?; // q28
    let ep = e.checked_add(1).ok_or(overflow)?; // q29
    let kn = ck.checked_add(n).ok_or(overflow)?; // q30
    let sn = cs.checked_add(e).ok_or(overflow)?; // q31
    let jt = j.checked_add(s).ok_or(overflow)?; // q32
    let bt = (e / 2).checked_add(1).ok_or(overflow)?; // q33
    let et = em.checked_add(1).ok_or(overflow)?; // q34
    let ts = 4u128.checked_add(11u128.checked_mul(n).ok_or(overflow)?).ok_or(overflow)?; // q35
    Ok(QueryBounds { n, l, i, a, e, m, nm, em, ck, cs, ap, an, ip, lp, ks, ss,
        nc, ns, h, s, j, b, bs, sw, en, ed, ou, hb, np, ep, kn, sn, jt, bt, et, ts })
}

// Metadata-only expression syntax. Each expansion is a distinct source site;
// nested results already have endpoint receipts, not invented named locals.
macro_rules! scalar {
    (read) => { checked!(cell::<U>()) };
    (checked $left:expr, $right:expr) => {
        checked!(union([$left, $right, checked!(chk::<U>()), checked!(or::<U, E>())]))
    };
    (divide $left:expr) => {
        checked!(union([$left, scalar!(read), checked!(plain::<(U, U), U>())]))
    };
    (bind $value:expr) => { checked!(union([$value, checked!(local::<U>())])) };
}

const fn widen() -> Result<Row, ArithmeticError> {
    union([checked!(cell::<Z>()), checked!(plain::<(Z,), U>())])
}

const fn size_widen<T>() -> Result<Row, ArithmeticError> {
    union([checked!(plain::<(), Z>()), checked!(widen())])
}

const fn previous() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<U>()), checked!(cell::<U>()),
        checked!(plain::<(U, U), bool>()), checked!(branch()),
        checked!(cell::<U>()), // zero arm
        scalar!(checked scalar!(read), scalar!(read)), // nonzero arm ONLY
        checked!(cell::<U>()), // conditional expression result
    ])
}

pub(super) const fn mapper_rows<F>(item: &F) -> Result<Row, ArithmeticError>
where F: FnOnce(X) -> E,
{
    union([
        checked!(named_mapper_transport::<Z, X, E, F>(item)),
        checked!(local::<X>()), // helper _error: install + cleanup, no body read
        checked!(cell::<E>()), checked!(cell::<E>()), // BoundOverflow + tail
    ])
}

pub(super) const fn q05() -> Result<Row, ArithmeticError> {
    union([
        checked!(cell::<U>()), checked!(plain::<(U,), Result<Z, X>>()), // raw, NO raw ?
        checked!(mapper_rows(&conversion_overflow)),
        checked!(ctl(checked!(errors::<Z, E>()), 5)), // mapped ? ONLY
        checked!(local::<Z>()),
    ])
}

// Actual padded construction tuple: m is SIXTH, not a trailing usize or an
// invented homogeneous byte array. No Local<QueryBounds> exists in source.
type Fields = (U, U, U, U, U, Z, U, U, U, U, U, U, U, U, U, U, U, U,
    U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U);

pub(super) const fn entry() -> Result<Row, ArithmeticError> {
    union([checked!(edge::<(C,), QueryBounds, E>()), checked!(local::<C>()),
        checked!(cell::<E>()), checked!(local::<E>())])
}

pub(super) const fn output() -> Result<Row, ArithmeticError> {
    union([checked!(times(checked!(cell::<U>()), 35)), checked!(cell::<Z>()),
        checked!(plain::<Fields, QueryBounds>()), checked!(finish::<QueryBounds, E>())])
}

pub(super) const fn q_rows() -> Result<[Row; 36], ArithmeticError> {
    Ok([
        scalar!(bind checked!(widen())), // q00 n
        scalar!(bind checked!(widen())), // q01 l
        scalar!(bind checked!(widen())), // q02 i
        scalar!(bind checked!(widen())), // q03 a
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q04 e
        checked!(q05()),
        scalar!(bind checked!(previous())), // q06 nm
        scalar!(bind checked!(previous())), // q07 em
        scalar!(bind scalar!(divide scalar!(checked scalar!(read), scalar!(read)))), // q08 ck
        scalar!(bind scalar!(divide scalar!(checked scalar!(read), scalar!(read)))), // q09 cs
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q10 ap
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q11 an
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q12 ip
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q13 lp
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q14 ks
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q15 ss
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q16 nc
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q17 ns
        scalar!(bind checked!(union([
            checked!(cell::<u32>()), checked!(cell::<Z>()), checked!(plain::<(Z,), u32>()),
            checked!(plain::<(u32, u32), u32>()), checked!(cell::<u32>()),
            checked!(plain::<(u32,), U>()),
        ]))), // q18 BITS - leading_zeros, then widening
        scalar!(bind scalar!(checked scalar!(divide scalar!(read)), scalar!(read))), // q19 s
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q20 j
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q21 b
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q22 bs
        scalar!(bind scalar!(checked scalar!(checked scalar!(read),
            scalar!(checked scalar!(read), scalar!(read))), scalar!(read))), // q23 sw
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q24 en
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q25 ed
        scalar!(bind scalar!(checked scalar!(checked scalar!(read), scalar!(read)),
            checked!(size_widen::<Pair>()))), // q26 ou
        scalar!(bind scalar!(checked scalar!(checked scalar!(read), scalar!(read)),
            scalar!(checked scalar!(read), checked!(size_widen::<Z>())))), // q27 hb
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q28 np
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q29 ep
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q30 kn
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q31 sn
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q32 jt
        scalar!(bind scalar!(checked scalar!(divide scalar!(read)), scalar!(read))), // q33 bt
        scalar!(bind scalar!(checked scalar!(read), scalar!(read))), // q34 et
        scalar!(bind scalar!(checked scalar!(read),
            scalar!(checked scalar!(read), scalar!(read)))), // q35 ts
    ])
}

pub(super) const fn query_bounds_rows() -> Result<Row, ArithmeticError> {
    let rows = checked!(q_rows());
    union([checked!(entry()), checked!(union(rows)), checked!(output())])
}
