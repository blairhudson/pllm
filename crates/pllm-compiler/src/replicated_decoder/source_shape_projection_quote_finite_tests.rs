//! Independent source-site ledger. Expected rows use literal typed endpoints and
//! scalar arithmetic, never production finite/template/primitive row builders.
use super::*;
use super::super::{Certificate as C, FiniteBounds as Q, Pair, ProjectionError as E};
use crate::bounded_index::Error as B;
use std::collections::BTreeSet;
use std::mem::{align_of_val, size_of_val};

type U = u128;
type Z = usize;

fn sz<T>() -> (usize, usize) { (size_of::<T>(), align_of::<T>()) }

fn profile(members: &[(usize, usize)]) -> Profile {
    Profile {
        bytes: members.iter().map(|m| m.0).try_fold(0usize, usize::checked_add).unwrap(),
        max_size: members.iter().map(|m| m.0).max().unwrap_or(0),
        max_align: members.iter().map(|m| m.1).max().unwrap_or(1),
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

fn control(members: &[(usize, usize)], events: u128) -> Row {
    let profile = profile(members);
    Row { price: Price { k: 0, v: events,
        p: 2u128.checked_mul(profile.bytes as u128).unwrap().checked_mul(events.checked_add(1).unwrap()).unwrap(),
    }, profile }
}

fn operation<A, T>() -> Row {
    let args = profile(&[sz::<A>(), sz::<A>(), sz::<T>(), sz::<T>()]);
    sum(&[Row { price: Price { k: 1, v: 0, p: 2u128.checked_mul(args.bytes as u128).unwrap() }, profile: args },
        control(&[sz::<A>(), sz::<T>()], 2)])
}

fn result_controls<T, X>() -> [(usize, usize); 5] {
    [sz::<T>(), sz::<Option<T>>(), sz::<Result<T, X>>(),
        sz::<ControlFlow<Result<Infallible, X>, T>>(), sz::<Result<Infallible, X>>()]
}

fn boundary<A, T, X>() -> Row {
    let args = profile(&[sz::<A>(), sz::<A>(), sz::<Result<T, X>>(), sz::<Result<T, X>>()]);
    sum(&[Row { price: Price { k: 1, v: 0, p: 2u128.checked_mul(args.bytes as u128).unwrap() }, profile: args },
        control(&result_controls::<T, X>(), 5)])
}

fn read<T>() -> Row { control(&[sz::<T>()], 1) }
fn named<T>() -> Row { sum(&[read::<T>(), read::<T>()]) }
fn checked_op<T>() -> Row { operation::<(T, T), Option<T>>() }
fn result_try<T, X>() -> Row { control(&result_controls::<T, X>(), 5) }
fn option_try<T>() -> Row {
    control(&[sz::<T>(), sz::<Option<T>>(),
        sz::<ControlFlow<Option<Infallible>, T>>(), sz::<Option<Infallible>>()], 5)
}
fn select_result<T, X>() -> Row {
    sum(&[operation::<(Option<T>, X), Result<T, X>>(),
        control(&[sz::<Option<T>>(), sz::<X>(), sz::<T>(), sz::<Result<T, X>>()], 2)])
}
fn result_or<T, X>() -> Row { sum(&[read::<X>(), select_result::<T, X>(), result_try::<T, X>()]) }
fn returned<T, X>() -> Row { control(&[sz::<T>(), sz::<Result<T, X>>()], 2) }
fn dereferenced<T>() -> Row { sum(&[read::<&T>(), operation::<(&T,), T>()]) }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind { Other, UChecked, ZChecked, ResultOr, OptionTry, Callback, Branch }

struct Site { id: String, row: Row, kind: Kind }
fn site(id: &str, row: Row) -> Site { Site { id: id.into(), row, kind: Kind::Other } }
fn tagged(id: &str, row: Row, kind: Kind) -> Site { Site { id: id.into(), row, kind } }
fn cu(id: &str) -> Site { tagged(id, checked_op::<U>(), Kind::UChecked) }
fn ro<T>(id: &str) -> Site { tagged(id, result_or::<T, E>(), Kind::ResultOr) }
fn ot(id: &str) -> Site { tagged(id, option_try::<U>(), Kind::OptionTry) }
fn branch_site(id: &str) -> Site { tagged(id, read::<bool>(), Kind::Branch) }
fn value(sites: &[Site]) -> Row { sum(&sites.iter().map(|s| s.row).collect::<Vec<_>>()) }

fn integer_body(prefix: &str) -> Vec<Site> {
    vec![
        site(&format!("{prefix}.a.local"), named::<U>()), site(&format!("{prefix}.b.local"), named::<U>()),
        site(&format!("{prefix}.a.read"), read::<U>()), site(&format!("{prefix}.b.read"), read::<U>()),
        cu(&format!("{prefix}.checked")),
        site(&format!("{prefix}.Overflow"), read::<B>()),
        site(&format!("{prefix}.ok_or"), select_result::<U, B>()),
        site(&format!("{prefix}.tail"), read::<Result<U, B>>()),
    ]
}

fn search_body() -> Vec<Site> {
    vec![
        site("Hsearch.n.local", named::<Z>()), site("Hsearch.n.read", read::<Z>()),
        site("Hsearch.leading_zeros", operation::<(Z,), u32>()),
        site("Hsearch.BITS", read::<u32>()), site("Hsearch.subtract", operation::<(u32, u32), u32>()),
        site("Hsearch.cast.read", read::<u32>()), site("Hsearch.cast", operation::<(u32,), U>()),
        site("Hsearch.tail", read::<U>()),
    ]
}

fn from_body() -> Vec<Site> {
    vec![site("Hfrom.value.local", named::<B>()), site("Hfrom.value.read", read::<B>()),
        site("Hfrom.Storage", operation::<(B,), E>()), site("Hfrom.tail", read::<E>())]
}

fn direct_conversion<F: FnOnce(B) -> E>(item: &F) -> Row {
    // Call site below supplies the actual From item. ZST alone is not evidence
    // of function-item identity; signature/layout checks do not authorize F.
    assert_eq!((size_of_val(item), align_of_val(item)), (0, 1));
    sum(&[operation::<(B,), E>(), read::<F>()])
}

fn sort_body() -> Vec<Site> {
    let mut rows = vec![
        site("Hsort.n.local", named::<Z>()),
        site("Hsort.test.n", read::<Z>()), site("Hsort.test.2", read::<Z>()),
        site("Hsort.less", operation::<(Z, Z), bool>()), branch_site("Hsort.branch"),
        site("Hsort.early.0", read::<U>()), site("Hsort.early.Ok", returned::<U, B>()),
        site("Hsort.half.n", read::<Z>()), site("Hsort.half.2", read::<Z>()),
        site("Hsort.divide", operation::<(Z, Z), Z>()),
        site("Hsort.half.cast.read", read::<Z>()), site("Hsort.half.cast", operation::<(Z,), U>()),
        site("Hsort.previous.n", read::<Z>()), site("Hsort.previous.1", read::<Z>()),
        site("Hsort.subtract", operation::<(Z, Z), Z>()),
        site("Hsort.previous.cast.read", read::<Z>()), site("Hsort.previous.cast", operation::<(Z,), U>()),
        site("Hsort.checked_add.edge", boundary::<(U, U), U, B>()),
    ];
    rows.extend(integer_body("Hadd"));
    rows.extend([
        site("Hsort.sifts.local", named::<U>()),
        site("Hsort.inner.2", read::<U>()), site("Hsort.inner.sifts", read::<U>()),
        site("Hsort.inner.checked_mul.edge", boundary::<(U, U), U, B>()),
    ]);
    rows.extend(integer_body("Hmul.inner"));
    rows.extend([site("Hsort.search.n", read::<Z>()), site("Hsort.search.edge", operation::<(Z,), U>())]);
    rows.extend(search_body());
    rows.push(site("Hsort.outer.checked_mul.edge", operation::<(U, U), Result<U, B>>()));
    rows.extend(integer_body("Hmul.outer"));
    rows.push(site("Hsort.tail", read::<Result<U, B>>()));
    rows
}

fn callback<F: FnOnce(U) -> Option<U>>(id: &str) -> Site {
    tagged(id, sum(&[
        named::<F>(),
        operation::<(Option<U>, F), Option<U>>(),
        control(&[sz::<Option<U>>(), sz::<F>(), sz::<U>(), sz::<Option<U>>()], 2),
        operation::<(F, (U,)), Option<U>>(),
        named::<U>(), read::<Option<U>>(),
    ]), Kind::Callback)
}

fn a0<F: FnOnce(U) -> Option<U>>() -> Vec<Site> {
    vec![site("A0.capture.e", read::<&U>()), callback::<F>("A0.receiver-and-capture"),
        site("A0.x", read::<U>()), site("A0.e.deref", dereferenced::<U>()), cu("A0.checked_add")]
}

fn a1<F: FnOnce(U) -> Option<U>>() -> Vec<Site> {
    vec![callback::<F>("A1.receiver-and-capture"),
        site("A1.size_of.Pair", operation::<(), Z>()), site("A1.cast.read", read::<Z>()),
        site("A1.cast", operation::<(Z,), U>()), site("A1.x", read::<U>()), cu("A1.checked_mul")]
}

fn a2<F: FnOnce(U) -> Option<U>>() -> Vec<Site> {
    vec![site("A2.capture.e", read::<&U>()), site("A2.capture.name_bytes", read::<&Z>()),
        callback::<F>("A2.receiver-and-capture"),
        site("A2.name_bytes.deref", dereferenced::<Z>()), site("A2.cast.read", read::<Z>()),
        site("A2.cast", operation::<(Z,), U>()), site("A2.e.deref", dereferenced::<U>()),
        cu("A2.inner.checked_mul"), ot("A2.inner.Option?"), site("A2.x", read::<U>()), cu("A2.outer.checked_add")]
}

fn a3<F: FnOnce(U) -> Option<U>>() -> Vec<Site> {
    vec![site("A3.capture.e", read::<&U>()), callback::<F>("A3.receiver-and-capture"),
        site("A3.e.deref", dereferenced::<U>()), site("A3.2", read::<U>()),
        cu("A3.first.checked_mul"), ot("A3.first.Option?"),
        site("A3.size_of.usize", operation::<(), Z>()), site("A3.cast.read", read::<Z>()),
        site("A3.cast", operation::<(Z,), U>()), cu("A3.second.checked_mul"), ot("A3.second.Option?"),
        site("A3.x", read::<U>()), cu("A3.outer.checked_add")]
}

fn f00() -> Vec<Site> {
    vec![site("F00.entry", boundary::<(C,), Q, E>()), site("F00.self.local", named::<C>()),
        site("F00.BoundOverflow", read::<E>()), site("F00.overflow.local", named::<E>()),
        site("F00.operations", read::<Z>()), site("F00.2", read::<Z>()),
        tagged("F00.checked_mul", checked_op::<Z>(), Kind::ZChecked), ro::<Z>("F00.OR.m"),
        site("F00.m.local", named::<Z>()), site("F00.m.read", read::<Z>()),
        site("F00.e.cast", operation::<(Z,), U>()), site("F00.e.local", named::<U>()),
        site("F00.operations.read", read::<Z>()), site("F00.n.cast", operation::<(Z,), U>()),
        site("F00.n.local", named::<U>())]
}

fn f01() -> Vec<Site> {
    let mut rows = vec![site("F01.m", read::<Z>()), site("F01.sort.edge", boundary::<(Z,), U, B>())];
    rows.extend(sort_body());
    rows.push(site("F01.From.edge", direct_conversion(&<E as From<B>>::from)));
    rows.extend(from_body());
    rows.extend([site("F01.mapped.TryR", result_try::<U, E>()), site("F01.comparisons.local", named::<U>())]);
    rows
}

fn f02<F: FnOnce(U) -> Option<U>>() -> Vec<Site> {
    let mut rows = vec![site("F02.name_bytes", read::<Z>()), site("F02.cast", operation::<(Z,), U>()),
        site("F02.4", read::<U>()), cu("F02.checked_add"), ro::<U>("F02.OR.name_plus_4"),
        site("F02.comparisons", read::<U>()), cu("F02.checked_mul")];
    rows.extend(a0::<F>());
    rows.extend([ro::<U>("F02.OR.sort_work"), site("F02.sort_work.local", named::<U>())]);
    rows
}

fn f03<F1: FnOnce(U) -> Option<U>, F2: FnOnce(U) -> Option<U>, F3: FnOnce(U) -> Option<U>>() -> Vec<Site> {
    let mut rows = vec![site("F03.e", read::<U>()), site("F03.2", read::<U>()), cu("F03.checked_mul")];
    rows.extend(a1::<F1>()); rows.extend(a2::<F2>()); rows.extend(a3::<F3>());
    rows.extend([ro::<U>("F03.OR.backing"), site("F03.backing.local", named::<U>())]);
    rows
}

fn f04() -> Vec<Site> {
    vec![site("F04.attributes", read::<Z>()), site("F04.cast", operation::<(Z,), U>()),
        site("F04.1", read::<U>()), cu("F04.checked_add"), ro::<U>("F04.OR.attributes_plus_1"),
        site("F04.e", read::<U>()), cu("F04.checked_mul"), ro::<U>("F04.OR.successors"),
        site("F04.successors.local", named::<U>())]
}

fn f05() -> Vec<Site> {
    vec![site("F05.test.n", read::<U>()), site("F05.test.0", read::<U>()),
        site("F05.equal", operation::<(U, U), bool>()), branch_site("F05.branch"),
        site("F05.then.0", read::<U>()), site("F05.else.n", read::<U>()), site("F05.else.1", read::<U>()),
        site("F05.subtract", operation::<(U, U), U>()), site("F05.if.result", read::<U>()),
        site("F05.previous.local", named::<U>()), site("F05.multiply.n", read::<U>()),
        site("F05.multiply.previous", read::<U>()), cu("F05.checked_mul"), ro::<U>("F05.OR.product"),
        site("F05.2", read::<U>()), site("F05.divide", operation::<(U, U), U>()),
        site("F05.known_comparisons.local", named::<U>())]
}

fn f06() -> Vec<Site> {
    vec![site("F06.id_bytes", read::<Z>()), site("F06.cast", operation::<(Z,), U>()),
        site("F06.1", read::<U>()), cu("F06.checked_add"), ro::<U>("F06.OR.id_plus_1"),
        site("F06.known_comparisons", read::<U>()), cu("F06.checked_mul"), ro::<U>("F06.OR.known_span"),
        site("F06.known_span.local", named::<U>())]
}

fn f07() -> Vec<Site> {
    vec![site("F07.test.e", read::<U>()), site("F07.test.0", read::<U>()),
        site("F07.equal", operation::<(U, U), bool>()), branch_site("F07.branch"),
        site("F07.then.0", read::<U>()), site("F07.else.e", read::<U>()), site("F07.else.1", read::<U>()),
        site("F07.subtract", operation::<(U, U), U>()), site("F07.if.result", read::<U>()),
        site("F07.multiply.e", read::<U>()), cu("F07.checked_mul"), ro::<U>("F07.OR.product"),
        site("F07.2", read::<U>()), site("F07.divide", operation::<(U, U), U>()),
        site("F07.shape_comparisons.local", named::<U>())]
}

fn f08() -> Vec<Site> {
    vec![site("F08.name_bytes", read::<Z>()), site("F08.cast", operation::<(Z,), U>()),
        site("F08.1", read::<U>()), cu("F08.checked_add"), ro::<U>("F08.OR.name_plus_1"),
        site("F08.shape_comparisons", read::<U>()), cu("F08.checked_mul"), ro::<U>("F08.OR.shape_span"),
        site("F08.shape_span.local", named::<U>())]
}

fn f09() -> Vec<Site> {
    vec![site("F09.known_span", read::<U>()), site("F09.shape_span", read::<U>()),
        cu("F09.spans.checked_add"), ro::<U>("F09.OR.spans"), site("F09.spans.discard", read::<U>()),
        site("F09.known_comparisons", read::<U>()), site("F09.shape_comparisons", read::<U>()),
        cu("F09.comparisons.checked_add"), ro::<U>("F09.OR.comparisons"), site("F09.comparisons.discard", read::<U>()),
        site("F09.field.m", read::<Z>()), site("F09.field.comparisons", read::<U>()),
        site("F09.field.sort_work", read::<U>()), site("F09.field.backing", read::<U>()),
        site("F09.field.attribute_successors", read::<U>()), site("F09.field.known_comparisons", read::<U>()),
        site("F09.construct", operation::<(Z, U, U, U, U, U), Q>()), site("F09.Ok", returned::<Q, E>())]
}

fn compare(id: &str, actual: Result<Row, ArithmeticError>, sites: &[Site]) {
    let actual = actual.unwrap();
    let expected = value(sites);
    assert_eq!(actual.price.k, expected.price.k, "{id}: K");
    assert_eq!(actual.price.v, expected.price.v, "{id}: V");
    assert_eq!(actual.price.p, expected.price.p, "{id}: P");
    assert_eq!(actual.price.total().unwrap(), expected.price.k.checked_add(expected.price.v).unwrap()
        .checked_add(expected.price.p).unwrap(), "{id}: W");
    assert_eq!(actual.profile.bytes, expected.profile.bytes, "{id}: lexical bytes");
    assert_eq!(actual.profile.max_size, expected.profile.max_size, "{id}: nominal size");
    assert_eq!(actual.profile.max_align, expected.profile.max_align, "{id}: nominal alignment");
    let unique: BTreeSet<_> = sites.iter().map(|s| &s.id).collect();
    assert_eq!(unique.len(), sites.len(), "{id}: duplicate source IDs");
}

impl C {
    // Const evaluation with concrete *inferred* source closure types. This is
    // test metadata only, not an exported monomorphic fee or ABI assumption.
    const fn const_finite_row_fixture(self) -> Result<Row, ArithmeticError> {
        let e = 2u128;
        let zero = |x: U| x.checked_add(e);
        let one = |x: U| x.checked_mul(std::mem::size_of::<Pair>() as U);
        let two = |x: U| x.checked_add(e.checked_mul(self.name_bytes as U)?);
        let three = |x: U| x.checked_add(e.checked_mul(2)?.checked_mul(std::mem::size_of::<usize>() as U)?);
        finite::finite_rows(&zero, &one, &two, &three)
    }

    fn assert_finite_rows(self) {
        // Same lexical self/e context and exact four source expressions. These
        // values sponsor only fixtures; neither finite() nor callbacks execute.
        fn inferred<F: FnOnce(U) -> Option<U>>(closure: F) -> F { closure }
        let e = 2u128;
        let zero = inferred(|x| x.checked_add(e));
        let one = inferred(|x| x.checked_mul(std::mem::size_of::<Pair>() as U));
        let two = inferred(|x| x.checked_add(e.checked_mul(self.name_bytes as U)?));
        let three = inferred(|x| x.checked_add(e.checked_mul(2)?.checked_mul(std::mem::size_of::<usize>() as U)?));
        fn witness<F: FnOnce(U) -> Option<U>>(id: &str, closure: &F, captures: (usize, usize)) {
            assert_eq!((size_of_val(closure), align_of_val(closure)), captures, "{id}: actual capture");
            assert_eq!(slot_of(closure), profile(&[captures]), "{id}: captured lexical slot");
            // Actual consuming receiver is F, and FnOnce arguments are (U,),
            // not borrowed &F, naked U, a ZST substitute or a function pointer.
            assert_eq!(end::<(F, (U,)), Option<U>>().unwrap(),
                profile(&[sz::<(F, (U,))>(), sz::<(F, (U,))>(), sz::<Option<U>>(), sz::<Option<U>>()]),
                "{id}: full FnOnce tuple");
        }
        witness("A0", &zero, sz::<&U>());
        witness("A1", &one, (0, 1)); // Still a closure, never passed to from_conversion.
        witness("A2", &two, sz::<(&U, &Z)>());
        witness("A3", &three, sz::<&U>());
        fn assert_all<F0, F1, F2, F3>(zero: &F0, one: &F1, two: &F2, three: &F3)
        where F0: FnOnce(U) -> Option<U>, F1: FnOnce(U) -> Option<U>,
            F2: FnOnce(U) -> Option<U>, F3: FnOnce(U) -> Option<U>,
        {
            compare("Hchecked_add", finite::checked_integer_body(), &integer_body("Hadd"));
            compare("Hchecked_mul.inner", finite::checked_integer_body(), &integer_body("Hmul.inner"));
            compare("Hchecked_mul.outer", finite::checked_integer_body(), &integer_body("Hmul.outer"));
            compare("Hsearch", finite::search_body(), &search_body());
            compare("Hsort", finite::sort_body(), &sort_body());
            compare("Hfrom", finite::from_body(), &from_body());
            let actual_from = finite::conversion().unwrap();
            assert_eq!(actual_from, direct_conversion(&<E as From<B>>::from));
            compare("A0", finite::a0(zero), &a0::<F0>());
            compare("A1", finite::a1(one), &a1::<F1>());
            compare("A2", finite::a2(two), &a2::<F2>());
            compare("A3", finite::a3(three), &a3::<F3>());
            let tables = [f00(), f01(), f02::<F0>(), f03::<F1, F2, F3>(), f04(), f05(), f06(), f07(), f08(), f09()];
            let actual = [finite::f00(), finite::f01(), finite::f02(zero), finite::f03(one, two, three),
                finite::f04(), finite::f05(), finite::f06(), finite::f07(), finite::f08(), finite::f09()];
            for (index, (actual, table)) in actual.into_iter().zip(&tables).enumerate() {
                compare(&format!("F{index:02}"), actual, table);
            }
            let all: Vec<_> = tables.into_iter().flatten().collect();
            compare("finite", finite::finite_rows(zero, one, two, three), &all);
            const CONCRETE_METADATA: Result<Row, ArithmeticError> =
                C { operations: 0, name_bytes: 0, id_bytes: 0, attributes: 0 }.const_finite_row_fixture();
            compare("const inferred finite", CONCRETE_METADATA, &all);
            let own: Vec<_> = all.iter().filter(|s| s.id.starts_with('F') || s.id.starts_with('A')).collect();
            for (kind, expected) in [(Kind::UChecked, 20), (Kind::ZChecked, 1),
                (Kind::ResultOr, 14), (Kind::OptionTry, 3), (Kind::Callback, 4)] {
                assert_eq!(own.iter().filter(|s| s.kind == kind).count(), expected, "{kind:?}");
            }
            assert_eq!(all.iter().filter(|s| s.kind == Kind::Branch).count(), 3);
            let or_ids: Vec<_> = own.iter().filter(|s| s.kind == Kind::ResultOr).map(|s| s.id.as_str()).collect();
            assert_eq!(or_ids, ["F00.OR.m", "F02.OR.name_plus_4", "F02.OR.sort_work", "F03.OR.backing",
                "F04.OR.attributes_plus_1", "F04.OR.successors", "F05.OR.product", "F06.OR.id_plus_1",
                "F06.OR.known_span", "F07.OR.product", "F08.OR.name_plus_1", "F08.OR.shape_span",
                "F09.OR.spans", "F09.OR.comparisons"]);
            let option_ids: Vec<_> = own.iter().filter(|s| s.kind == Kind::OptionTry).map(|s| s.id.as_str()).collect();
            assert_eq!(option_ids, ["A2.inner.Option?", "A3.first.Option?", "A3.second.Option?"]);
            // Removing a callback, Option residual or conversion cannot silently
            // retain the same accepted ledger. No price is copied from production.
            for omitted in ["A0.receiver-and-capture", "A2.inner.Option?", "F01.From.edge", "F09.Ok"] {
                let without: Vec<_> = all.iter().filter(|s| s.id != omitted).map(|s| s.row).collect();
                assert_ne!(sum(&without), value(&all), "omitted {omitted}");
            }
            assert!(!all.iter().any(|s| s.id == "F09.Q.local"));
        }
        assert_all(&zero, &one, &two, &three);
    }
}

#[test]
fn projection_finite_rows_independent_sites_helpers_and_actual_closure_abi() {
    C { operations: 0, name_bytes: 0, id_bytes: 0, attributes: 0 }.assert_finite_rows();
    C { operations: 7, name_bytes: 109, id_bytes: 257, attributes: 13 }.assert_finite_rows();
}

#[test]
fn projection_finite_rows_crosscounts_match_unchanged_source() {
    let source = include_str!("source_shape_projection.rs");
    let finite = source.split_once("fn finite(self)").unwrap().1.split_once("\n    }\n}").unwrap().0;
    assert_eq!(finite.matches(".checked_mul(").count(), 12); // 11 U + 1 Z
    assert_eq!(finite.matches(".checked_add(").count(), 9);
    assert_eq!(finite.matches(".ok_or(overflow)?").count(), 14);
    assert_eq!(finite.matches(".and_then(").count(), 4);
    assert_eq!(finite.matches('?').count(), 18); // 14 OR + sort conversion + 3 Option
    assert!(!finite.contains("let bounds"));
    assert!(finite.contains("Ok(FiniteBounds { candidates: m, comparisons, sort_work, backing, attribute_successors, known_comparisons })"));
    let bounded = include_str!("../bounded_index.rs");
    let sort = bounded.split_once("pub(crate) fn sort_comparison_bound(").unwrap().1
        .split_once("\npub(crate) fn search_comparison_bound(").unwrap().0;
    assert_eq!(sort.matches("checked_add(").count(), 1);
    assert_eq!(sort.matches("checked_mul(").count(), 2);
    assert_eq!(sort.matches('?').count(), 2); // outer mul is tail-forwarded
}

#[test]
fn projection_finite_rows_raw_mapped_and_option_residuals_stay_distinct() {
    assert_eq!(errors::<U, B>().unwrap(), profile(&result_controls::<U, B>()));
    assert_eq!(errors::<U, E>().unwrap(), profile(&result_controls::<U, E>()));
    assert_eq!(option_errors::<U>().unwrap(), profile(&[sz::<U>(), sz::<Option<U>>(),
        sz::<ControlFlow<Option<Infallible>, U>>(), sz::<Option<Infallible>>() ]));
    assert_ne!(result_controls::<U, E>(), result_controls::<U, B>());
    let body = value(&from_body());
    let call = direct_conversion(&<E as From<B>>::from);
    assert!(body.price.k > 0 && call.price.k > 0);
    assert_ne!(sum(&[body, call]), body);
    let inner = value(&integer_body("inner"));
    let outer = value(&integer_body("outer"));
    assert_eq!(finite::checked_integer_body().unwrap(), inner);
    assert_eq!(inner, outer);
    let twice = sum(&[inner, outer]);
    assert_eq!(times(inner, 2).unwrap(), twice);
    assert_eq!(repeat(inner, 2).unwrap().price, twice.price);
    assert_ne!(repeat(inner, 2).unwrap().profile, twice.profile);
}

#[test]
fn projection_finite_rows_const_metadata_and_checked_composition() {
    const F00: Result<Row, ArithmeticError> = finite::f00();
    const F01: Result<Row, ArithmeticError> = finite::f01();
    const F09: Result<Row, ArithmeticError> = finite::f09();
    compare("const F00", F00, &f00()); compare("const F01", F01, &f01()); compare("const F09", F09, &f09());
    // Only metadata magnitudes are adversarial here. No fabricated owners or
    // padded closure type enter the generic finite source inventory.
    const REFUSAL: Result<Row, ArithmeticError> = {
        match finite::f00() {
            Ok(row) => times(row, usize::MAX),
            Err(error) => Err(error),
        }
    };
    assert_eq!(REFUSAL, Err(ArithmeticError::Overflow));
    assert_eq!(Price { k: F00.unwrap().price.k, v: u128::MAX, p: 0 }.total(), Err(ArithmeticError::Overflow));
}
