//! Independent finite source/typed-ABI ledger. No production recipe constructs
//! expected rows. Models evaluator stays opaque; only its verified exports enter
//! this ledger. Numeric retirement-event reconstruction is separate from query
//! evaluation metadata and grants no sponsorship or production authority.
use super::*;
use super::retirement_bridge::{self as rb, RetirementBridge as B};
use super::super::{Certificate as C, ProjectionError as E};
use pllm_models::owned_backing::{Error as M, retirement::{self as owner, LogicalRetirementWork as W}};
use std::{alloc::Layout, collections::BTreeSet, mem::{align_of_val, size_of_val}};

fn abi<T>() -> (usize, usize) { (size_of::<T>(), align_of::<T>()) }
fn layout(slots: &[(usize, usize)]) -> Profile {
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
fn total(row: Row) -> u128 {
    row.price.k.checked_add(row.price.v).unwrap().checked_add(row.price.p).unwrap()
}
fn control(slots: &[(usize, usize)], events: u128) -> Row {
    let profile = layout(slots);
    Row { price: Price { k: 0, v: events,
        p: 2u128.checked_mul(profile.bytes as u128).unwrap()
            .checked_mul(events.checked_add(1).unwrap()).unwrap() }, profile }
}
fn invocation(slots: &[(usize, usize)]) -> Row {
    let profile = layout(slots);
    Row { price: Price { k: 1, v: 0, p: 2u128.checked_mul(profile.bytes as u128).unwrap() }, profile }
}
fn operation<A, T>() -> Row {
    sum(&[invocation(&[abi::<A>(), abi::<A>(), abi::<T>(), abi::<T>()]),
        control(&[abi::<A>(), abi::<T>()], 2)])
}
fn residual<T, X>() -> Row {
    control(&[abi::<T>(), abi::<Option<T>>(), abi::<Result<T, X>>(),
        abi::<ControlFlow<Result<Infallible, X>, T>>(), abi::<Result<Infallible, X>>()], 5)
}
fn read<T>() -> Row { control(&[abi::<T>()], 1) }
fn named<T>() -> Row { sum(&[read::<T>(), read::<T>()]) }

// The ONE opaque Models query row. No copied helper expansion or derived layout.
fn models_import() -> Row {
    let row = Row { price: Price {
        k: u128::from(owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_K),
        v: u128::from(owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_V),
        p: u128::from(owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_P),
    }, profile: Profile {
        bytes: owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_CONTROL_BYTES,
        max_size: owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_LAYOUT_MAX,
        max_align: owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_ALIGN_MAX,
    } };
    assert_eq!(total(row), u128::from(owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_WORK));
    row
}

#[derive(Clone)]
struct Site { id: String, row: Row }
fn site(id: &str, row: Row) -> Site { Site { id: id.into(), row } }
fn value(sites: &[Site]) -> Row { sum(&sites.iter().map(|s| s.row).collect::<Vec<_>>()) }
fn mapper_body() -> Vec<Site> {
    vec![site("Hretirement._error.local", named::<M>()),
        site("Hretirement.BoundOverflow", read::<E>()), site("Hretirement.tail", read::<E>())]
}
fn mapper<F: FnOnce(M) -> E>(item: &F) -> Vec<Site> {
    // SAME actual named item as runtime and metadata. Never fn pointer/closure.
    assert_eq!((size_of_val(item), align_of_val(item)), (0, 1));
    assert_eq!(abi::<F>(), (size_of_val(item), align_of_val(item)));
    let mut sites = vec![
        site("q36.mapper.item.local", named::<F>()),
        site("q36.mapper.receiver", operation::<(Result<W, M>, F), Result<W, E>>()),
        site("q36.mapper.select-forward", control(&[abi::<Result<W, M>>(), abi::<F>(),
            abi::<W>(), abi::<M>(), abi::<E>(), abi::<Result<W, E>>()], 2)),
        site("q36.mapper.FnOnce", operation::<(F, (M,)), E>()),
        site("q36.mapper.forward.item", read::<F>()),
        site("q36.mapper.forward.error", read::<M>()),
        site("q36.mapper.direct-item", operation::<(M,), E>()),
    ];
    sites.extend(mapper_body());
    sites
}
fn entry() -> Vec<Site> {
    vec![site("R.entry.boundary-and-caller-receipt", sum(&[
        invocation(&[abi::<(usize,)>(), abi::<(usize,)>(), abi::<Result<B, E>>(), abi::<Result<B, E>>()]),
        residual::<B, E>(),
    ])), site("R.entry.m.local", named::<usize>()),
        site("R.entry.BoundOverflow", read::<E>()), site("R.entry.overflow.local", named::<E>())]
}
fn q36() -> Vec<Site> {
    let mut sites = vec![site("q36.m", read::<usize>()), site("q36.Models.RAW_RETURN", models_import())];
    sites.extend(mapper(&rb::retirement_overflow));
    sites.extend([site("q36.mapped.residual", residual::<W, E>()), site("q36.rt.local", named::<W>())]);
    sites
}
fn scale(id: &str, field: &str, binding: &str) -> Vec<Site> {
    vec![site(&format!("{id}.rt.{field}"), read::<u64>()),
        site(&format!("{id}.cast"), operation::<(u64,), u128>()),
        site(&format!("{id}.4"), read::<u128>()),
        site(&format!("{id}.mul"), operation::<(u128, u128), Option<u128>>()),
        site(&format!("{id}.overflow"), read::<E>()),
        site(&format!("{id}.ok_or.receiver"), operation::<(Option<u128>, E), Result<u128, E>>()),
        site(&format!("{id}.ok_or.select-forward"), control(&[abi::<Option<u128>>(), abi::<E>(),
            abi::<u128>(), abi::<Result<u128, E>>()], 2)),
        site(&format!("{id}.mapped.residual"), residual::<u128, E>()),
        site(&format!("{id}.{binding}.local"), named::<u128>())]
}
fn output() -> Vec<Site> {
    vec![site("R.output.one", read::<W>()), site("R.output.k4", read::<u128>()),
        site("R.output.v4", read::<u128>()), site("R.output.p4", read::<u128>()),
        site("R.output.construct", operation::<(W, u128, u128, u128), B>()),
        site("R.output.Ok", control(&[abi::<B>(), abi::<Result<B, E>>()], 2))]
}
fn ledger() -> Vec<Site> {
    let mut sites = entry();
    sites.extend(q36());
    sites.extend(scale("q37", "k", "k4"));
    sites.extend(scale("q38", "v", "v4"));
    sites.extend(scale("q39", "p", "p4"));
    sites.extend(output());
    sites
}
fn compare(id: &str, actual: Row, sites: &[Site]) {
    assert_eq!(actual, value(sites), "{id}: K/V/P/bytes/max-size/max-align");
    assert_eq!(actual.price.total().unwrap(), total(value(sites)), "{id}: WORK");
    assert_eq!(sites.iter().map(|s| &s.id).collect::<BTreeSet<_>>().len(), sites.len(), "{id}: IDs");
}

#[test]
fn projection_retirement_bridge_independent_typed_ledger_and_item_abi() {
    const IMPORT: Result<Row, ArithmeticError> = rb::imported_query();
    const MAPPER: Result<Row, ArithmeticError> = rb::mapper_rows(&rb::retirement_overflow);
    const BODY: Result<Row, ArithmeticError> = rb::mapper_body();
    const ENTRY: Result<Row, ArithmeticError> = rb::entry();
    const OUTPUT: Result<Row, ArithmeticError> = rb::output();
    const ROWS: Result<[Row; 4], ArithmeticError> = rb::q_rows();
    const WHOLE: Result<Row, ArithmeticError> = rb::retirement_bridge_rows();
    assert_eq!(IMPORT.unwrap(), models_import());
    compare("mapper", MAPPER.unwrap(), &mapper(&rb::retirement_overflow));
    compare("helper body", BODY.unwrap(), &mapper_body());
    compare("entry", ENTRY.unwrap(), &entry());
    compare("output", OUTPUT.unwrap(), &output());
    for (index, (actual, expected)) in ROWS.unwrap().into_iter().zip([
        q36(), scale("q37", "k", "k4"), scale("q38", "v", "v4"), scale("q39", "p", "p4"),
    ]).enumerate() {
        compare(&format!("q{}", index + 36), actual, &expected);
    }
    let all = ledger();
    compare("whole const leaf", WHOLE.unwrap(), &all);
    assert_eq!(all.iter().filter(|s| s.id == "q36.Models.RAW_RETURN").count(), 1);
    assert_eq!(all.iter().filter(|s| s.id.ends_with(".local")).count(), 8);
    assert!(!all.iter().any(|s| s.id.contains("raw.residual") || s.id.contains("B.local")));
    for omitted in ["q36.Models.RAW_RETURN", "q36.mapper.receiver", "q36.mapper.FnOnce",
        "q36.mapper.forward.error", "q36.mapper.forward.item", "q36.mapper.direct-item",
        "Hretirement._error.local", "q36.mapped.residual", "q36.rt.local", "q37.k4.local",
        "R.output.construct", "R.output.Ok", "R.entry.boundary-and-caller-receipt"] {
        let without: Vec<_> = all.iter().filter(|s| s.id != omitted).map(|s| s.row).collect();
        assert_ne!(sum(&without), value(&all), "omitted {omitted}");
    }
    let mut duplicate: Vec<_> = all.iter().map(|s| s.row).collect();
    duplicate.push(models_import());
    assert_ne!(sum(&duplicate), value(&all), "second imported boundary/evaluation");
    duplicate.pop();
    duplicate.push(residual::<W, M>());
    assert_ne!(sum(&duplicate), value(&all), "invented raw-M residual");
    duplicate.pop();
    duplicate.push(operation::<(usize,), Result<W, M>>());
    assert_ne!(sum(&duplicate), value(&all), "duplicated raw Result transport");
    // Witnesses cover actual padded tuples, raw/mapped Results and both residual
    // ABIs, not homogeneous arrays or endpoint-only guessed maxima.
    for record in [abi::<Result<W, M>>(), abi::<Result<W, E>>(), abi::<Result<B, E>>(),
        abi::<ControlFlow<Result<Infallible, E>, W>>(), abi::<Result<Infallible, E>>(),
        abi::<ControlFlow<Result<Infallible, E>, u128>>(), abi::<M>(), abi::<E>(),
        abi::<(W, u128, u128, u128)>()] {
        assert!(record.1.is_power_of_two());
        assert!(WHOLE.unwrap().profile.max_size >= record.0);
        assert!(WHOLE.unwrap().profile.max_align >= record.1);
    }
}

#[test]
fn projection_retirement_bridge_literal_source_census_and_order() {
    let source = include_str!("source_shape_projection_quote_retirement_bridge.rs");
    let runtime = source.split_once("pub(super) fn retirement_bridge(m: usize)").unwrap().1
        .split_once("\n// Metadata-only").unwrap().0;
    for (token, count) in [("string_usize_sequence_retirement_bound_v1(m)", 1),
        (".map_err(retirement_overflow)?", 1), (" as u128", 3), (".checked_mul(4)", 3),
        (".ok_or(overflow)?", 3), ("?", 4), ("Ok(RetirementBridge { one: rt, k4, v4, p4 })", 1)] {
        assert_eq!(runtime.matches(token).count(), count, "{token}");
    }
    let expected_body = "{\n    let overflow = E::BoundOverflow;\n    let rt = string_usize_sequence_retirement_bound_v1(m)\n        .map_err(retirement_overflow)?; // q36\n    let k4 = (rt.k as u128).checked_mul(4).ok_or(overflow)?; // q37\n    let v4 = (rt.v as u128).checked_mul(4).ok_or(overflow)?; // q38\n    let p4 = (rt.p as u128).checked_mul(4).ok_or(overflow)?; // q39\n    Ok(RetirementBridge { one: rt, k4, v4, p4 })\n}";
    assert_eq!(runtime.split_once('{').unwrap().1.trim(), expected_body.strip_prefix('{').unwrap().trim());
    let bindings: Vec<_> = runtime.lines().filter_map(|line| line.trim().strip_prefix("let "))
        .map(|line| line.split_once(" =").unwrap().0).collect();
    assert_eq!(bindings, ["overflow", "rt", "k4", "v4", "p4"]);
    for forbidden in ["for ", "while ", "loop", "if ", "checked_add", "checked_sub", "checked_div",
        "checked_total", "query_bounds", "finite(", "checked_for", "rows(", "rt.s", " as fn", "|", " / "] {
        assert!(!runtime.contains(forbidden), "{forbidden}");
    }
    assert_eq!(source.matches("fn retirement_overflow(_error: M) -> E { E::BoundOverflow }").count(), 1);
    let q36 = source.split_once("pub(super) const fn q36()").unwrap().1
        .split_once("// Three DISTINCT").unwrap().0;
    assert_eq!(q36.matches("checked!(imported_query())").count(), 1);
    assert_eq!(q36.matches("mapper_rows(&retirement_overflow)").count(), 1);
    for forbidden in ["plain::<(usize,)", "edge::<", "errors::<W, M>", "finish::<W", "times(", "repeat("] {
        assert!(!q36.contains(forbidden), "q36 {forbidden}");
    }
    let adapter = source.split_once("pub(super) const fn imported_query()").unwrap().1
        .split_once("pub(super) const fn mapper_body()").unwrap().0;
    for suffix in ["K", "V", "P", "WORK", "CONTROL_BYTES", "LAYOUT_MAX", "ALIGN_MAX"] {
        let name = format!("owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_{suffix}");
        assert_eq!(adapter.matches(name.as_str()).count(), 1);
    }
    assert!(!adapter.contains("RETIREMENT_QUERY_LAYOUT_MAX"));
    assert!(!adapter.contains("size_of"));
    assert!(!adapter.contains("align_of"));
    let mapper = source.split_once("pub(super) const fn mapper_rows<F>").unwrap().1
        .split_once("pub(super) const fn entry()").unwrap().0;
    assert!(mapper.contains("named_mapper_transport::<W, M, E, F>(item)"));
    assert!(mapper.contains("checked!(mapper_body())"));
    let parent = include_str!("source_shape_projection_quote.rs");
    assert!(parent.contains("const fn named_mapper_transport<T, X, Y, F>"));
    let q05 = include_str!("source_shape_projection_quote_query_bounds.rs");
    assert!(q05.contains("named_mapper_transport::<Z, X, E, F>(item)"));
    // Existing five q00–q35 tests remain independent and unmodified.
}

// Numeric future-retirement oracle, NOT evaluator metadata. Reuses the Models
// tests' independent six public-ABI/event recipes, with checked intermediate
// u64 range checks and source labels to distinguish a real owner refusal from
// the bridge's unreachable widened-u128 multiplication failures.
fn narrow(value: u128, id: String) -> Result<u128, String> {
    if value <= u128::from(u64::MAX) { Ok(value) } else { Err(id) }
}
fn numeric_owner(m: usize) -> Result<W, String> {
    type P = (String, Vec<usize>);
    let a = m.checked_mul(2).ok_or("bound.releases.mul")?
        .checked_add(1).ok_or("bound.releases.add")?;
    let count = narrow(m as u128, "sequence.m.count".into())?;
    let next = m.checked_add(1).ok_or("sequence.successor.add")?;
    let next = narrow(next as u128, "sequence.successor.count".into())?;
    let releases = narrow(a as u128, "sequence.releases.count".into())?;
    let u = size_of::<usize>() as u128;
    let b = size_of::<bool>() as u128;
    let unit = size_of::<()>() as u128;
    let child = 3 * u + size_of::<*mut u8>() as u128 + size_of::<Layout>() as u128 + b;
    // (label, call pool, control pool, events, instances, header after row)
    let rows: [(&str, u128, u128, u128, u128, u128); 6] = [
        ("entry", 2 * (size_of::<&mut Vec<P>>() as u128 + unit),
            size_of::<&mut [P]>() as u128 + 3 * u + b, 8, 1, 0),
        ("next", 2 * (size_of::<(&mut [P], usize)>() as u128 + size_of::<Option<&mut P>>() as u128),
            u + b, 2, next, 0),
        ("pair", 2 * (size_of::<&mut P>() as u128 + unit), u + size_of::<u8>() as u128 + 2 * b, 5, count, 0),
        ("string", 2 * (size_of::<&mut String>() as u128 + unit), child, 6, count, size_of::<String>() as u128),
        ("vec", 2 * (size_of::<&mut Vec<usize>>() as u128 + unit), child, 6, count, size_of::<Vec<usize>>() as u128),
        ("release", 2 * (size_of::<(*mut u8, Layout)>() as u128 + unit), u + b + unit, 3, releases, 0),
    ];
    let (mut k, mut v, mut p, mut s) = (0u128, 0u128, 0u128, 0u128);
    for (id, call, control, events, n, header) in rows {
        k = narrow(k.checked_add(n).unwrap(), format!("{id}.call.k"))?;
        let twice_call = narrow(2u128.checked_mul(call).unwrap(), format!("{id}.call.p.twice"))?;
        let call_p = narrow(twice_call.checked_mul(n).unwrap(), format!("{id}.call.p.instances"))?;
        p = narrow(p.checked_add(call_p).unwrap(), format!("{id}.call.p.add"))?;
        if n != 0 { s = narrow(s.checked_add(call).unwrap(), format!("{id}.call.s"))?; }
        let visits = narrow(events.checked_mul(n).unwrap(), format!("{id}.control.v.instances"))?;
        v = narrow(v.checked_add(visits).unwrap(), format!("{id}.control.v.add"))?;
        let twice_control = narrow(2u128.checked_mul(control).unwrap(), format!("{id}.control.p.twice"))?;
        let control_extent = narrow(twice_control.checked_mul(events + 1).unwrap(), format!("{id}.control.p.extent"))?;
        let control_p = narrow(control_extent.checked_mul(n).unwrap(), format!("{id}.control.p.instances"))?;
        p = narrow(p.checked_add(control_p).unwrap(), format!("{id}.control.p.add"))?;
        if n != 0 { s = narrow(s.checked_add(control).unwrap(), format!("{id}.control.s"))?; }
        let header_p = narrow(header.checked_mul(n).unwrap(), format!("{id}.header.instances"))?;
        p = narrow(p.checked_add(header_p).unwrap(), format!("{id}.header.add"))?;
    }
    p = narrow(p.checked_add(size_of::<Vec<P>>() as u128).unwrap(), "sequence.header.add".into())?;
    let kv = narrow(k.checked_add(v).unwrap(), "sequence.total.kv".into())?;
    narrow(kv.checked_add(p).unwrap(), "sequence.total.kvp".into())?;
    Ok(W { k: u64::try_from(k).unwrap(), v: u64::try_from(v).unwrap(),
        p: u64::try_from(p).unwrap(), s: u64::try_from(s).unwrap() })
}

#[test]
fn projection_retirement_bridge_numeric_work_and_query_bounds_composition() {
    for m in [0, 1, 2, 3, 7, 19, 63] {
        let one = owner::string_usize_sequence_retirement_bound_v1(m).unwrap();
        assert_eq!(numeric_owner(m), Ok(one));
        let bridge = rb::retirement_bridge(m).unwrap();
        assert_eq!(bridge.one, one);
        assert_eq!([bridge.k4, bridge.v4, bridge.p4],
            [one.k, one.v, one.p].map(|n| u128::from(n).checked_mul(4).unwrap()));
        assert_eq!(bridge.one.s, one.s);
        assert!(one.s > 0, "including nonzero empty-sequence lexical profile");
    }
    // Composition is test-only: q00–q35 succeeds first and supplies m=2*n.
    for n in [0, 1, 2, 7, 31] {
        let q = super::query_bounds::query_bounds(C { operations: n,
            name_bytes: 109, id_bytes: 257, attributes: 13 }).unwrap();
        assert_eq!(q.m, n.checked_mul(2).unwrap());
        let bridge = rb::retirement_bridge(q.m).unwrap();
        assert_eq!(bridge.one, numeric_owner(q.m).unwrap());
        assert_eq!([bridge.k4, bridge.v4, bridge.p4], [bridge.one.k, bridge.one.v, bridge.one.p]
            .map(|v| u128::from(v).checked_mul(4).unwrap()));
    }
}

#[test]
fn projection_retirement_bridge_refusals_mapper_variants_and_reachability() {
    assert!(usize::BITS <= 64, "numeric oracle range is current <=64-bit targets");
    for m in [usize::MAX, usize::MAX / 2 + 1] {
        assert_eq!(numeric_owner(m), Err("bound.releases.mul".into()));
        assert_eq!(owner::string_usize_sequence_retirement_bound_v1(m), Err(M::Overflow));
        assert_eq!(rb::retirement_bridge(m), Err(E::BoundOverflow));
    }
    let half = usize::MAX / 2;
    assert!(half.checked_mul(2).unwrap().checked_add(1).is_some());
    match numeric_owner(half) {
        Ok(one) => {
            assert_eq!(owner::string_usize_sequence_retirement_bound_v1(half), Ok(one));
            assert_eq!(rb::retirement_bridge(half).unwrap().one, one);
        }
        Err(site) => {
            // On 64-bit ABI, first actual refusal is the next-call P product,
            // after release count fits, not a fictional q37 multiplication.
            #[cfg(target_pointer_width = "64")]
            assert_eq!(site, "next.call.p.instances");
            assert!(!site.starts_with("bound.releases"));
            assert_eq!(owner::string_usize_sequence_retirement_bound_v1(half), Err(M::Overflow));
            assert_eq!(rb::retirement_bridge(half), Err(E::BoundOverflow));
        }
    }
    // Reachable owner refusal precedes q37 by frozen source order. For EVERY
    // possible successful W, each widened field <=2^64-1, so times four fits.
    let largest = u128::from(u64::MAX).checked_mul(4).unwrap();
    assert_eq!(largest, (1u128 << 66) - 4);
    assert!(largest < u128::MAX);
    for n in [0, 1, u64::MAX / 2, u64::MAX] {
        assert!(u128::from(n).checked_mul(4).is_some());
    }
    // Isolated primitive refusals; NOT reachable successful-owner bridge paths.
    for _site in ["q37", "q38", "q39"] { assert_eq!(u128::MAX.checked_mul(4), None); }
    // ByteLimit/JsonDepth are direct mapper controls, not claimed reachable from
    // this pure bound query. Actual M is consumed even when its payload is unused.
    for raw in [M::Overflow, M::ByteLimit, M::JsonDepth] {
        assert_eq!(rb::retirement_overflow(raw), E::BoundOverflow);
    }
    compare("all mapper variant transport", rb::mapper_rows(&rb::retirement_overflow).unwrap(),
        &mapper(&rb::retirement_overflow));
}

#[test]
fn projection_retirement_bridge_metadata_refusals_and_aligned_zst_controls() {
    const WHOLE: Result<Row, ArithmeticError> = rb::retirement_bridge_rows();
    const IMPORT: Result<Row, ArithmeticError> = rb::imported_query();
    const W_OVERFLOW: Result<u128, ArithmeticError> = Price { k: u128::MAX, v: 1, p: 0 }.total();
    assert_eq!(W_OVERFLOW, Err(ArithmeticError::Overflow));
    for component in 0..3 {
        let mut huge = EMPTY_ROW;
        let mut one = EMPTY_ROW;
        match component {
            0 => { huge.price.k = u128::MAX; one.price.k = 1; }
            1 => { huge.price.v = u128::MAX; one.price.v = 1; }
            _ => { huge.price.p = u128::MAX; one.price.p = 1; }
        }
        assert_eq!(union([huge, one]), Err(ArithmeticError::Overflow));
    }
    assert_eq!(repeat(WHOLE.unwrap(), u128::MAX), Err(ArithmeticError::Overflow));
    assert_eq!(times(WHOLE.unwrap(), usize::MAX), Err(ArithmeticError::Overflow));
    let huge = Row { profile: Profile { bytes: usize::MAX, max_size: 1, max_align: 1 }, ..EMPTY_ROW };
    let byte = Row { profile: Profile { bytes: 1, max_size: 1, max_align: 1 }, ..EMPTY_ROW };
    assert_eq!(union([huge, byte]), Err(ArithmeticError::Overflow));
    assert_eq!(IMPORT.unwrap().price.total().unwrap(), u128::from(owner::RETIREMENT_QUERY_BOUND_RAW_RETURN_WORK));
    #[repr(align(64))]
    struct AlignedZst;
    assert_eq!(abi::<AlignedZst>(), (0, 64));
    let expected = read::<AlignedZst>();
    assert_eq!(cell::<AlignedZst>().unwrap(), expected);
    assert_eq!(expected.price, Price { k: 0, v: 1, p: 0 });
    assert_eq!(repeat(expected, 0).unwrap().profile, expected.profile);
    assert_eq!(times(expected, 0).unwrap(), EMPTY_ROW);
    assert_eq!(profiles([]).unwrap(), layout(&[]));
    assert_eq!(union([]).unwrap(), sum(&[]));
    assert_eq!(repeat(expected, 4).unwrap(), Row { price: Price { k: 0, v: 4, p: 0 }, profile: expected.profile });
    assert_eq!(times(expected, 4).unwrap(), sum(&[expected; 4]));
    assert_eq!(rb::output().unwrap(), value(&output()));
}
