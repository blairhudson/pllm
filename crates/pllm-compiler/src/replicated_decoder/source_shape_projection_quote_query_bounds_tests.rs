//! Independent literal source/ABI ledger; no production row builder supplies
//! expected prices or layouts. These are definitions, not recorded test passes.
use super::*;
use super::query_bounds::{self as qb, QueryBounds as Q};
use super::super::{Certificate as C, Pair, ProjectionError as E};
use std::{collections::BTreeSet, mem::{align_of_val, size_of_val}, num::TryFromIntError as X};

type U = u128;
type Z = usize;

fn sz<T>() -> (usize, usize) { (size_of::<T>(), align_of::<T>()) }
fn profile(slots: &[(usize, usize)]) -> Profile {
    Profile {
        bytes: slots.iter().map(|s| s.0).try_fold(0usize, usize::checked_add).unwrap(),
        max_size: slots.iter().map(|s| s.0).max().unwrap_or(0),
        max_align: slots.iter().map(|s| s.1).max().unwrap_or(1),
    }
}
fn sum(rows: &[Row]) -> Row {
    Row { price: Price {
        k: rows.iter().map(|r| r.price.k).try_fold(0u128, u128::checked_add).unwrap(),
        v: rows.iter().map(|r| r.price.v).try_fold(0u128, u128::checked_add).unwrap(),
        p: rows.iter().map(|r| r.price.p).try_fold(0u128, u128::checked_add).unwrap(),
    }, profile: Profile {
        bytes: rows.iter().map(|r| r.profile.bytes).try_fold(0usize, usize::checked_add).unwrap(),
        max_size: rows.iter().map(|r| r.profile.max_size).max().unwrap_or(0),
        max_align: rows.iter().map(|r| r.profile.max_align).max().unwrap_or(1),
    } }
}
fn control(slots: &[(usize, usize)], events: U) -> Row {
    let profile = profile(slots);
    Row { price: Price { k: 0, v: events, p: 2u128.checked_mul(profile.bytes as U).unwrap()
        .checked_mul(events.checked_add(1).unwrap()).unwrap() }, profile }
}
fn operation<A, T>() -> Row {
    let profile = profile(&[sz::<A>(), sz::<A>(), sz::<T>(), sz::<T>()]);
    sum(&[Row { price: Price { k: 1, v: 0, p: 2u128.checked_mul(profile.bytes as U).unwrap() }, profile },
        control(&[sz::<A>(), sz::<T>()], 2)])
}
fn residual<T, R>() -> Row {
    control(&[sz::<T>(), sz::<Option<T>>(), sz::<Result<T, R>>(),
        sz::<ControlFlow<Result<Infallible, R>, T>>(), sz::<Result<Infallible, R>>()], 5)
}
fn boundary<A, T, R>() -> Row {
    let profile = profile(&[sz::<A>(), sz::<A>(), sz::<Result<T, R>>(), sz::<Result<T, R>>()]);
    sum(&[Row { price: Price { k: 1, v: 0, p: 2u128.checked_mul(profile.bytes as U).unwrap() }, profile },
        residual::<T, R>()])
}
fn read<T>() -> Row { control(&[sz::<T>()], 1) }
fn named<T>() -> Row { sum(&[read::<T>(), read::<T>()]) }
fn result_or() -> Row {
    sum(&[read::<E>(), operation::<(Option<U>, E), Result<U, E>>(),
        control(&[sz::<Option<U>>(), sz::<E>(), sz::<U>(), sz::<Result<U, E>>()], 2),
        residual::<U, E>()])
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind { Other, Mul, Add, Sub, Or, Divide, Branch, Cast, Conversion }
struct Site { id: String, row: Row, kind: Kind }
fn site(id: &str, row: Row) -> Site { tagged(id, row, Kind::Other) }
fn tagged(id: &str, row: Row, kind: Kind) -> Site { Site { id: id.into(), row, kind } }
fn value(sites: &[Site]) -> Row { sum(&sites.iter().map(|s| s.row).collect::<Vec<_>>()) }

// Test ledger is flat source order, unlike production's expression-tree metadata.
// Every operand, nested checked/OR pair, local and receipt gets a distinct ID.
macro_rules! r { ($id:literal) => { site($id, read::<U>()) }; }
macro_rules! c {
    ($id:literal, $kind:ident) => { tagged($id, operation::<(U, U), Option<U>>(), Kind::$kind) };
}
macro_rules! o { ($id:literal) => { tagged($id, result_or(), Kind::Or) }; }
macro_rules! l { ($id:literal) => { site($id, named::<U>()) }; }
fn cast_sites(id: &str) -> Vec<Site> {
    vec![site(&format!("{id}.field"), read::<Z>()),
        tagged(&format!("{id}.widen"), operation::<(Z,), U>(), Kind::Cast),
        site(&format!("{id}.local"), named::<U>())]
}

fn mapper<F: FnOnce(X) -> E>(item: &F) -> Vec<Site> {
    // Call sites supply the SAME named item used at runtime, not a closure or
    // pointer. Neither signature nor zero size alone is taken as item identity.
    assert_eq!((size_of_val(item), align_of_val(item)), (0, 1));
    assert_eq!(slot_of(item), profile(&[sz::<F>()]));
    vec![
        site("q05.mapper.item.local", named::<F>()),
        site("q05.mapper.map_err.receiver", operation::<(Result<Z, X>, F), Result<Z, E>>()),
        site("q05.mapper.select-forward", control(&[sz::<Result<Z, X>>(), sz::<F>(),
            sz::<Z>(), sz::<X>(), sz::<E>(), sz::<Result<Z, E>>()], 2)),
        site("q05.mapper.FnOnce", operation::<(F, (X,)), E>()),
        site("q05.mapper.forward.item", read::<F>()),
        site("q05.mapper.forward.error", read::<X>()),
        site("q05.mapper.direct-item", operation::<(X,), E>()),
        site("Hconversion._error.local", named::<X>()),
        site("Hconversion.BoundOverflow", read::<E>()),
        site("Hconversion.tail", read::<E>()),
    ]
}

fn q05() -> Vec<Site> {
    let mut sites = vec![r!("q05.e"),
        tagged("q05.try_from.raw", operation::<(U,), Result<Z, X>>(), Kind::Conversion)];
    sites.extend(mapper(&qb::conversion_overflow));
    sites.extend([site("q05.mapped.residual", residual::<Z, E>()), site("q05.m.local", named::<Z>())]);
    sites
}

fn tables() -> [Vec<Site>; 36] {
    [
        cast_sites("q00.n"), cast_sites("q01.l"), cast_sites("q02.i"), cast_sites("q03.a"),
        vec![r!("q04.n"), r!("q04.2"), c!("q04.mul", Mul), o!("q04.OR"), l!("q04.e.local")],
        q05(),
        vec![r!("q06.n.test"), r!("q06.0.test"), site("q06.equal", operation::<(U, U), bool>()),
            tagged("q06.branch", read::<bool>(), Kind::Branch), r!("q06.then.0"),
            r!("q06.else.n"), r!("q06.else.1"), c!("q06.sub", Sub), o!("q06.OR"),
            r!("q06.if.receipt"), l!("q06.nm.local")],
        vec![r!("q07.e.test"), r!("q07.0.test"), site("q07.equal", operation::<(U, U), bool>()),
            tagged("q07.branch", read::<bool>(), Kind::Branch), r!("q07.then.0"),
            r!("q07.else.e"), r!("q07.else.1"), c!("q07.sub", Sub), o!("q07.OR"),
            r!("q07.if.receipt"), l!("q07.em.local")],
        vec![r!("q08.n"), r!("q08.nm"), c!("q08.mul", Mul), o!("q08.OR"), r!("q08.2"),
            tagged("q08.divide", operation::<(U, U), U>(), Kind::Divide), l!("q08.ck.local")],
        vec![r!("q09.e"), r!("q09.em"), c!("q09.mul", Mul), o!("q09.OR"), r!("q09.2"),
            tagged("q09.divide", operation::<(U, U), U>(), Kind::Divide), l!("q09.cs.local")],
        vec![r!("q10.a"), r!("q10.1"), c!("q10.add", Add), o!("q10.OR"), l!("q10.ap.local")],
        vec![r!("q11.e"), r!("q11.ap"), c!("q11.mul", Mul), o!("q11.OR"), l!("q11.an.local")],
        vec![r!("q12.i"), r!("q12.1"), c!("q12.add", Add), o!("q12.OR"), l!("q12.ip.local")],
        vec![r!("q13.l"), r!("q13.1"), c!("q13.add", Add), o!("q13.OR"), l!("q13.lp.local")],
        vec![r!("q14.ck"), r!("q14.ip"), c!("q14.mul", Mul), o!("q14.OR"), l!("q14.ks.local")],
        vec![r!("q15.cs"), r!("q15.lp"), c!("q15.mul", Mul), o!("q15.OR"), l!("q15.ss.local")],
        vec![r!("q16.ck"), r!("q16.cs"), c!("q16.add", Add), o!("q16.OR"), l!("q16.nc.local")],
        vec![r!("q17.ks"), r!("q17.ss"), c!("q17.add", Add), o!("q17.OR"), l!("q17.ns.local")],
        vec![site("q18.BITS", read::<u32>()), site("q18.m", read::<Z>()),
            site("q18.leading_zeros", operation::<(Z,), u32>()),
            site("q18.subtract", operation::<(u32, u32), u32>()), site("q18.cast.read", read::<u32>()),
            tagged("q18.widen", operation::<(u32,), U>(), Kind::Cast), l!("q18.h.local")],
        vec![r!("q19.e"), r!("q19.2"), tagged("q19.divide", operation::<(U, U), U>(), Kind::Divide),
            r!("q19.em"), c!("q19.add", Add), o!("q19.OR"), l!("q19.s.local")],
        vec![r!("q20.s"), r!("q20.h"), c!("q20.mul", Mul), o!("q20.OR"), l!("q20.j.local")],
        vec![r!("q21.2"), r!("q21.j"), c!("q21.mul", Mul), o!("q21.OR"), l!("q21.b.local")],
        vec![r!("q22.b"), r!("q22.lp"), c!("q22.mul", Mul), o!("q22.OR"), l!("q22.bs.local")],
        vec![r!("q23.b"), r!("q23.l"), r!("q23.4"), c!("q23.inner.add", Add), o!("q23.inner.OR"),
            c!("q23.mul", Mul), o!("q23.mul.OR"), r!("q23.e"), c!("q23.outer.add", Add),
            o!("q23.outer.OR"), l!("q23.sw.local")],
        vec![r!("q24.e"), r!("q24.l"), c!("q24.mul", Mul), o!("q24.OR"), l!("q24.en.local")],
        vec![r!("q25.2"), r!("q25.e"), c!("q25.mul", Mul), o!("q25.OR"), l!("q25.ed.local")],
        vec![r!("q26.2"), r!("q26.e"), c!("q26.inner.mul", Mul), o!("q26.inner.OR"),
            site("q26.size_of.Pair", operation::<(), Z>()), site("q26.cast.read", read::<Z>()),
            tagged("q26.widen", operation::<(Z,), U>(), Kind::Cast), c!("q26.outer.mul", Mul),
            o!("q26.outer.OR"), l!("q26.ou.local")],
        vec![r!("q27.ou"), r!("q27.en"), c!("q27.inner.add", Add), o!("q27.inner.OR"),
            r!("q27.ed"), site("q27.size_of.usize", operation::<(), Z>()), site("q27.cast.read", read::<Z>()),
            tagged("q27.widen", operation::<(Z,), U>(), Kind::Cast), c!("q27.mul", Mul), o!("q27.mul.OR"),
            c!("q27.outer.add", Add), o!("q27.outer.OR"), l!("q27.hb.local")],
        vec![r!("q28.n"), r!("q28.1"), c!("q28.add", Add), o!("q28.OR"), l!("q28.np.local")],
        vec![r!("q29.e"), r!("q29.1"), c!("q29.add", Add), o!("q29.OR"), l!("q29.ep.local")],
        vec![r!("q30.ck"), r!("q30.n"), c!("q30.add", Add), o!("q30.OR"), l!("q30.kn.local")],
        vec![r!("q31.cs"), r!("q31.e"), c!("q31.add", Add), o!("q31.OR"), l!("q31.sn.local")],
        vec![r!("q32.j"), r!("q32.s"), c!("q32.add", Add), o!("q32.OR"), l!("q32.jt.local")],
        vec![r!("q33.e"), r!("q33.2"), tagged("q33.divide", operation::<(U, U), U>(), Kind::Divide),
            r!("q33.1"), c!("q33.add", Add), o!("q33.OR"), l!("q33.bt.local")],
        vec![r!("q34.em"), r!("q34.1"), c!("q34.add", Add), o!("q34.OR"), l!("q34.et.local")],
        vec![r!("q35.4"), r!("q35.11"), r!("q35.n"), c!("q35.mul", Mul), o!("q35.mul.OR"),
            c!("q35.add", Add), o!("q35.add.OR"), l!("q35.ts.local")],
    ]
}

fn entry() -> Vec<Site> {
    vec![site("entry.boundary-and-caller-receipt", boundary::<(C,), Q, E>()),
        site("entry.certificate.local", named::<C>()), site("entry.BoundOverflow", read::<E>()),
        site("entry.overflow.local", named::<E>())]
}
fn output() -> Vec<Site> {
    let mut sites = Vec::new();
    for name in ["n", "l", "i", "a", "e", "m", "nm", "em", "ck", "cs", "ap", "an", "ip", "lp",
        "ks", "ss", "nc", "ns", "h", "s", "j", "b", "bs", "sw", "en", "ed", "ou", "hb", "np",
        "ep", "kn", "sn", "jt", "bt", "et", "ts"] {
        sites.push(site(&format!("output.field.{name}"), if name == "m" { read::<Z>() } else { read::<U>() }));
    }
    // Independently written full padded tuple, not production Fields alias.
    sites.push(site("output.construct", operation::<(U, U, U, U, U, Z, U, U, U, U, U, U,
        U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U), Q>()));
    sites.push(site("output.Ok", control(&[sz::<Q>(), sz::<Result<Q, E>>()], 2)));
    sites
}
fn compare(id: &str, actual: Row, sites: &[Site]) {
    let expected = value(sites);
    assert_eq!(actual.price.k, expected.price.k, "{id}: K");
    assert_eq!(actual.price.v, expected.price.v, "{id}: V");
    assert_eq!(actual.price.p, expected.price.p, "{id}: P");
    assert_eq!(actual.price.total().unwrap(), expected.price.k.checked_add(expected.price.v).unwrap()
        .checked_add(expected.price.p).unwrap(), "{id}: W");
    assert_eq!(actual.profile.bytes, expected.profile.bytes, "{id}: bytes");
    assert_eq!(actual.profile.max_size, expected.profile.max_size, "{id}: size");
    assert_eq!(actual.profile.max_align, expected.profile.max_align, "{id}: alignment");
    assert_eq!(sites.iter().map(|s| &s.id).collect::<BTreeSet<_>>().len(), sites.len(), "{id}: IDs");
}

#[test]
fn projection_query_bounds_rows_independent_sites_and_named_item_abi() {
    const ROWS: Result<[Row; 36], ArithmeticError> = qb::q_rows();
    const WHOLE: Result<Row, ArithmeticError> = qb::query_bounds_rows();
    const MAPPER: Result<Row, ArithmeticError> = qb::mapper_rows(&qb::conversion_overflow);
    let tables = tables();
    for (index, (actual, expected)) in ROWS.unwrap().into_iter().zip(&tables).enumerate() {
        compare(&format!("q{index:02}"), actual, expected);
    }
    compare("named mapper", MAPPER.unwrap(), &mapper(&qb::conversion_overflow));
    compare("entry", qb::entry().unwrap(), &entry());
    compare("output", qb::output().unwrap(), &output());
    let mut all = entry();
    all.extend(tables.into_iter().flatten());
    all.extend(output());
    compare("whole const leaf", WHOLE.unwrap(), &all);
    // These omissions must change accepted accounting, including a ZST receiver
    // whose byte profile is zero but whose control events remain nonzero.
    for omitted in ["q05.mapper.map_err.receiver", "q05.mapper.FnOnce", "q05.mapper.direct-item",
        "Hconversion._error.local", "q05.mapped.residual", "q17.ns.local", "output.field.ts",
        "entry.boundary-and-caller-receipt"] {
        let without: Vec<_> = all.iter().filter(|s| s.id != omitted).map(|s| s.row).collect();
        assert_ne!(sum(&without), value(&all), "omitted {omitted}");
    }
    assert!(!all.iter().any(|s| s.id == "output.Q.local" || s.id == "q05.raw.residual"));
    assert_eq!(all.iter().filter(|s| s.id.starts_with("output.field.")).count(), 36);
    // 36 q bindings + certificate/overflow + item/helper parameter = 40;
    // none for an aggregate: freeze the exact local count.
    let locals: Vec<_> = all.iter().filter(|s| s.id.ends_with(".local")).map(|s| s.id.as_str()).collect();
    assert_eq!(locals.len(), 40);
}

#[test]
fn projection_query_bounds_literal_source_census_and_order() {
    let source = include_str!("source_shape_projection_quote_query_bounds.rs");
    let runtime = source.split_once("pub(super) fn query_bounds(certificate: C)").unwrap().1
        .split_once("\n// Metadata-only").unwrap().0;
    for (token, count) in [(".checked_mul(", 16), (".checked_add(", 18), (".checked_sub(", 2),
        (".ok_or(overflow)?", 36), ("usize::try_from(", 1), (".map_err(conversion_overflow)?", 1),
        ("if ", 2), (" == 0", 2), (" / 2", 4), (".leading_zeros()", 1), (" as u128", 7), ("?", 37)] {
        assert_eq!(runtime.matches(token).count(), count, "{token}");
    }
    let mut position = 0;
    for index in 0..36 {
        let needle = format!("// q{index:02}");
        position += runtime[position..].find(&needle).unwrap() + needle.len();
    }
    for forbidden in ["finite(", "checked_for(", "factory", "telemetry", "rows(", "for ", "while ",
        "C_", "retirement_bound", "from_conversion", "|", " as fn"] {
        assert!(!runtime.contains(forbidden), "{forbidden}");
    }
    assert_eq!(source.matches("fn conversion_overflow(_error: X) -> E { E::BoundOverflow }").count(), 1);
    assert!(runtime.contains("let nm = if n == 0 { 0 } else { n.checked_sub(1).ok_or(overflow)? }"));
    assert!(runtime.contains("let em = if e == 0 { 0 } else { e.checked_sub(1).ok_or(overflow)? }"));
    let all: Vec<_> = tables().into_iter().flatten().collect();
    for (kind, count) in [(Kind::Mul, 16), (Kind::Add, 18), (Kind::Sub, 2), (Kind::Or, 36),
        (Kind::Conversion, 1), (Kind::Branch, 2), (Kind::Divide, 4), (Kind::Cast, 7)] {
        assert_eq!(all.iter().filter(|s| s.kind == kind).count(), count, "{kind:?}");
    }
    assert_eq!(all.iter().filter(|s| s.kind == Kind::Or).map(|s| s.id.as_str()).collect::<Vec<_>>(),
        ["q04.OR", "q06.OR", "q07.OR", "q08.OR", "q09.OR", "q10.OR", "q11.OR", "q12.OR", "q13.OR",
        "q14.OR", "q15.OR", "q16.OR", "q17.OR", "q19.OR", "q20.OR", "q21.OR", "q22.OR",
        "q23.inner.OR", "q23.mul.OR", "q23.outer.OR", "q24.OR", "q25.OR", "q26.inner.OR", "q26.outer.OR",
        "q27.inner.OR", "q27.mul.OR", "q27.outer.OR", "q28.OR", "q29.OR", "q30.OR", "q31.OR",
        "q32.OR", "q33.OR", "q34.OR", "q35.mul.OR", "q35.add.OR"]);
}

fn fields(q: Q) -> [U; 36] {
    [q.n, q.l, q.i, q.a, q.e, q.m as U, q.nm, q.em, q.ck, q.cs, q.ap, q.an, q.ip,
        q.lp, q.ks, q.ss, q.nc, q.ns, q.h, q.s, q.j, q.b, q.bs, q.sw, q.en, q.ed,
        q.ou, q.hb, q.np, q.ep, q.kn, q.sn, q.jt, q.bt, q.et, q.ts]
}

// Independent checked scalar oracle labels every literal arithmetic refusal,
// including nested children. It is test-only; production returns only E.
fn oracle(c: C) -> Result<[U; 36], &'static str> {
    macro_rules! add { ($a:expr, $b:expr, $id:literal) => { ($a).checked_add($b).ok_or($id)? }; }
    macro_rules! mul { ($a:expr, $b:expr, $id:literal) => { ($a).checked_mul($b).ok_or($id)? }; }
    let (n, l, i, a) = (c.operations as U, c.name_bytes as U, c.id_bytes as U, c.attributes as U);
    let e = mul!(n, 2, "q04.mul");
    let m = usize::try_from(e).map_err(|_| "q05.try_from")?;
    let nm = if n == 0 { 0 } else { n.checked_sub(1).ok_or("q06.sub")? };
    let em = if e == 0 { 0 } else { e.checked_sub(1).ok_or("q07.sub")? };
    let ck = mul!(n, nm, "q08.mul") / 2;
    let cs = mul!(e, em, "q09.mul") / 2;
    let ap = add!(a, 1, "q10.add");
    let an = mul!(e, ap, "q11.mul");
    let ip = add!(i, 1, "q12.add");
    let lp = add!(l, 1, "q13.add");
    let ks = mul!(ck, ip, "q14.mul");
    let ss = mul!(cs, lp, "q15.mul");
    let nc = add!(ck, cs, "q16.add");
    let ns = add!(ks, ss, "q17.add");
    let h = (usize::BITS - m.leading_zeros()) as U;
    let s = add!(e / 2, em, "q19.add");
    let j = mul!(s, h, "q20.mul");
    let b = mul!(2u128, j, "q21.mul");
    let bs = mul!(b, lp, "q22.mul");
    let sw = add!(mul!(b, add!(l, 4, "q23.inner.add"), "q23.mul"), e, "q23.outer.add");
    let en = mul!(e, l, "q24.mul");
    let ed = mul!(2u128, e, "q25.mul");
    let ou = mul!(mul!(2u128, e, "q26.inner.mul"), size_of::<Pair>() as U, "q26.outer.mul");
    let hb = add!(add!(ou, en, "q27.inner.add"),
        mul!(ed, size_of::<Z>() as U, "q27.mul"), "q27.outer.add");
    let np = add!(n, 1, "q28.add");
    let ep = add!(e, 1, "q29.add");
    let kn = add!(ck, n, "q30.add");
    let sn = add!(cs, e, "q31.add");
    let jt = add!(j, s, "q32.add");
    let bt = add!(e / 2, 1, "q33.add");
    let et = add!(em, 1, "q34.add");
    let ts = add!(4u128, mul!(11u128, n, "q35.mul"), "q35.add");
    Ok([n, l, i, a, e, m as U, nm, em, ck, cs, ap, an, ip, lp, ks, ss, nc, ns, h,
        s, j, b, bs, sw, en, ed, ou, hb, np, ep, kn, sn, jt, bt, et, ts])
}

#[test]
fn projection_query_bounds_hand_expected_and_shared_finite() {
    let pair = size_of::<Pair>() as U;
    let word = size_of::<Z>() as U;
    for (n, expected) in [
        (0, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 4]),
        (1, [1, 0, 0, 0, 2, 2, 0, 1, 0, 1, 1, 2, 1, 1, 0, 1, 1, 1,
            2, 2, 4, 8, 8, 34, 0, 4, 4 * pair, 4 * pair + 4 * word, 2, 3, 1, 3, 6, 2, 2, 15]),
        (2, [2, 0, 0, 0, 4, 4, 1, 3, 1, 6, 1, 4, 1, 1, 1, 6, 7, 7,
            3, 5, 15, 30, 30, 124, 0, 8, 8 * pair, 8 * pair + 8 * word, 3, 5, 3, 10, 20, 3, 4, 26]),
    ] {
        let c = C { operations: n, name_bytes: 0, id_bytes: 0, attributes: 0 };
        assert_eq!(fields(qb::query_bounds(c).unwrap()), expected);
        assert_eq!(oracle(c).unwrap(), expected);
    }
    // Independently hand-computed long-name/ID/attribute fixture, n=2:
    let c = C { operations: 2, name_bytes: 109, id_bytes: 257, attributes: 13 };
    let q = qb::query_bounds(c).unwrap();
    assert_eq!((q.ap, q.an, q.ip, q.lp, q.ks, q.ss, q.ns, q.bs, q.sw, q.en),
        (14, 56, 258, 110, 258, 660, 918, 3300, 3394, 436));
    assert_eq!(q.hb, 8 * pair + 436 + 8 * word);
    for n in [0, 1, 2, 3, 7, 31, 127] {
        for (l, i, a) in [(0, 0, 0), (109, 257, 13), (4096, 65535, 511)] {
            let c = C { operations: n, name_bytes: l, id_bytes: i, attributes: a };
            let f = c.finite().unwrap();
            let q = qb::query_bounds(c).unwrap();
            assert_eq!((q.m, q.b, q.sw, q.hb, q.an, q.ck),
                (f.candidates, f.comparisons, f.sort_work, f.backing, f.attribute_successors, f.known_comparisons));
            assert_eq!(fields(q), oracle(c).unwrap());
        }
    }
}

#[test]
fn projection_query_bounds_refusal_order_and_reachability_proofs() {
    assert!(usize::BITS <= 64, "reachability proof is for current <=64-bit usize targets");
    let conversion = C { operations: usize::MAX / 2 + 1, name_bytes: usize::MAX,
        id_bytes: usize::MAX, attributes: usize::MAX };
    assert_eq!(oracle(conversion), Err("q05.try_from"));
    assert_eq!(qb::query_bounds(conversion), Err(E::BoundOverflow));
    // Literal primitive limits exercise all 36 sites independently, NOT claimed
    // reachable certificates. This covers masked and guarded arithmetic too.
    for site in tables().into_iter().flatten().filter(|s| matches!(s.kind, Kind::Mul | Kind::Add | Kind::Sub)) {
        let failure = match site.kind {
            Kind::Mul => U::MAX.checked_mul(2),
            Kind::Add => U::MAX.checked_add(1),
            Kind::Sub => 0u128.checked_sub(1),
            _ => unreachable!(),
        };
        assert_eq!(failure, None, "{} isolated primitive only", site.id);
    }
    // Exact range proof for the other 33 checked sites on <=64-bit targets:
    // q05 success => even e<=2^64-2, n=e/2. q04 <=2^65-2.
    // q06/07 subtract ONLY nonzero operands. q08/09 products <2^128.
    // q10/12/13 <=2^64; q11 <2^128. q16 <=5*2^125 <MAX.
    // q19<=3e/2; h<=64; q20/21<=192e; q23.inner<=2^64+3.
    // For e<1024, q22/23/24/27 fit by small-e bounds below.
    // For e>=1024: b/cs <=384/(e-1)<1/2, so q15 success implies
    // bs<=MAX/2, sw=bs+3b+e<MAX. Also en<=ss*2/(e-1)<MAX/2.
    // q25/26/27 fixed-layout extras <=e*(2*sizeof(Pair)+2*sizeof(Z)).
    // q28/29/33/34 <=2^64+1; q30/31 <=their triangular products
    // plus 2^64 (strict headroom); q32<=194e; q35<=11*2^63+4.
    let cap = (1u128 << 64) - 2;
    assert!(cap.checked_mul(cap - 1).is_some());
    assert!(5u128.checked_mul(1u128 << 125).is_some());
    assert!(size_of::<Pair>() <= 128 && size_of::<Z>() <= 8);
    assert!(384u128 * 2 < 1023);
    assert!((192 * cap).checked_mul((1u128 << 64) + 3).is_none()); // prior ss premise matters
    assert!((U::MAX / 2).checked_add(577 * cap).is_some()); // sw large-e bound
    assert!((U::MAX / 2).checked_add(cap * (2 * size_of::<Pair>() as U + 2 * size_of::<Z>() as U)).is_some());
    assert!((192u128 * 1024).checked_mul((1u128 << 64) + 3).is_some()); // sw small-e
    assert!((1024u128 * ((1u128 << 64) - 1)).checked_add(1024 * 272).is_some()); // hb small-e
    // Thus only q14, q15, q17 can be reachable u128 refusals; q05
    // conversion precedes them. On narrower targets even those may be masked.
    #[cfg(target_pointer_width = "64")]
    {
        let cases = [
            (C { operations: usize::MAX / 2, name_bytes: usize::MAX, id_bytes: usize::MAX, attributes: usize::MAX }, "q14.mul"),
            (C { operations: usize::MAX / 2, name_bytes: usize::MAX, id_bytes: 0, attributes: 0 }, "q15.mul"),
            (C { operations: 1usize << 32, name_bytes: (1usize << 62) + (1usize << 32), id_bytes: usize::MAX, attributes: 0 }, "q17.add"),
        ];
        for (c, first) in cases {
            assert_eq!(oracle(c), Err(first));
            assert_eq!(qb::query_bounds(c), Err(E::BoundOverflow));
        }
    }
    // Zero branch success, despite isolated 0-1 refusal; actual aggregate return
    // and conversion early-return both tested, no claimed callback ABI execution.
    let zero = C { operations: 0, name_bytes: usize::MAX, id_bytes: usize::MAX, attributes: usize::MAX };
    assert_eq!(fields(qb::query_bounds(zero).unwrap()), oracle(zero).unwrap());
}

#[test]
fn projection_query_bounds_const_composition_refusals_and_real_layout() {
    const WHOLE: Result<Row, ArithmeticError> = qb::query_bounds_rows();
    const BYTES_REFUSAL: Result<Row, ArithmeticError> = {
        match WHOLE { Ok(row) => times(row, usize::MAX), Err(e) => Err(e) }
    };
    const W_REFUSAL: Result<U, ArithmeticError> = Price { k: U::MAX, v: 1, p: 0 }.total();
    const PRICE_REFUSAL: Result<Row, ArithmeticError> = {
        match WHOLE { Ok(row) => repeat(row, U::MAX), Err(e) => Err(e) }
    };
    assert_eq!(BYTES_REFUSAL, Err(ArithmeticError::Overflow));
    assert_eq!(W_REFUSAL, Err(ArithmeticError::Overflow));
    assert_eq!(PRICE_REFUSAL, Err(ArithmeticError::Overflow));
    let q_layout = sz::<Q>();
    let tuple_layout = sz::<(U, U, U, U, U, Z, U, U, U, U, U, U, U, U, U, U, U, U,
        U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U, U)>();
    assert!(q_layout.0 >= 35 * size_of::<U>() + size_of::<Z>());
    assert!(tuple_layout.0 >= 35 * size_of::<U>() + size_of::<Z>());
    assert_eq!(q_layout.1, align_of::<U>().max(align_of::<Z>()));
    assert_eq!(tuple_layout.1, align_of::<U>().max(align_of::<Z>()));
    compare("real return layout", qb::output().unwrap(), &output());
    // Raw conversion Result remains distinct from mapped propagation; no raw
    // residual is executed, and no direct-only From template substitutes FnOnce.
    assert_ne!(sz::<Result<Z, X>>(), sz::<Result<Z, E>>());
    assert_ne!(value(&q05()), residual::<Z, E>());
}
