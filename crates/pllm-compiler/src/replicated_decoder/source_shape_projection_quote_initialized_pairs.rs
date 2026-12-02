//! Inactive, PARTIAL initialized-pair shape accounting. No full phase quote.
//!
//! Reuses Row/Price and audited Call/Ctl families unchanged. Every library call
//! below prices its typed boundary ONLY, not an opaque implementation body.
//! Range/Iter/Enumerate bodies, bounds-check refusal, Usage instrumentation and
//! native frames remain unavailable. This is a finite source inventory plus
//! available typed fees, never an execution meter, admission or authority.
//! Caller geometry is for initialized-prefix searches, NOT heapsort/ID queries.

use super::*;
use crate::bounded_index::Usage;
use std::{cmp::Ordering, iter::Enumerate, ops::Range, slice::Iter};

type Z = usize;
type U = u128;

#[derive(Clone, Copy, Debug)]
struct Site { id: &'static str, row: Row, executions: U }

macro_rules! site {
    ($id:literal, $n:expr, $row:expr) => {
        Site { id: $id, row: checked!($row), executions: $n }
    };
}

const fn available<const N: usize>(sites: [Site; N]) -> Result<Row, ArithmeticError> {
    let mut output = EMPTY_ROW;
    let mut index = 0;
    while index < N {
        output = checked!(union([output,
            checked!(repeat(sites[index].row, sites[index].executions))]));
        index += 1;
    }
    Ok(output)
}

/// Counts must describe actual calls: calls = mismatches + exhaustions;
/// mismatches <= pairs, with no terminal Range::next on a mismatch path.
/// Not inferred from Usage.work: entry and byte events are different sites.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CompareEvents { calls: U, pairs: U, mismatches: U, exhaustions: U }

/// Logical observations inside the excluded comparison body, NOT caller-side
/// loads, copies, locals or K/V/P fees. Each compared pair observes two bytes.
const fn byte_observations(pairs: U) -> Result<U, ArithmeticError> { mul(2, pairs) }

/// Finite inventory for the frozen compare leaf. Separate locals' installation
/// and retirement, each read, return path and terminal iterator probe. No
/// multiplication of lexical profiles by dynamic executions.
/// Index boundaries return borrowed places directly to cmp: no synthetic byte
/// dereference/copy or reference-local row. Likewise mutable call receivers are
/// reborrowed in their boundary, not loaded into invented caller-side locals.
const fn compare_sites(e: CompareEvents) -> Result<[Site; 52], ArithmeticError> {
    let probes = checked!(add(e.pairs, e.exhaustions));
    Ok([
        site!("compare.entry", e.calls, plain::<(&str, &str, &mut Usage), Ordering>()),
        site!("compare.a.install", e.calls, cell::<&str>()),
        site!("compare.b.install", e.calls, cell::<&str>()),
        site!("compare.usage.install", e.calls, cell::<&mut Usage>()),
        site!("compare.entry.step.boundary", e.calls, plain::<(&mut Usage,), ()>()),
        site!("compare.a.read", e.calls, cell::<&str>()),
        site!("compare.a.as_bytes.boundary", e.calls, plain::<(&str,), &[u8]>()),
        site!("compare.a.bytes.install", e.calls, cell::<&[u8]>()),
        site!("compare.b.read", e.calls, cell::<&str>()),
        site!("compare.b.as_bytes.boundary", e.calls, plain::<(&str,), &[u8]>()),
        site!("compare.b.bytes.install", e.calls, cell::<&[u8]>()),
        site!("compare.range.zero", e.calls, cell::<Z>()),
        site!("compare.range.a.read", e.calls, cell::<&[u8]>()),
        site!("compare.range.a.len.boundary", e.calls, plain::<(&[u8],), Z>()),
        site!("compare.range.b.read", e.calls, cell::<&[u8]>()),
        site!("compare.range.b.len.boundary", e.calls, plain::<(&[u8],), Z>()),
        site!("compare.range.min.boundary", e.calls, plain::<(Z, Z), Z>()),
        site!("compare.range.construct", e.calls, plain::<(Z, Z), Range<Z>>()),
        site!("compare.range.into_iter.boundary", e.calls, plain::<(Range<Z>,), Range<Z>>()),
        site!("compare.range.install", e.calls, cell::<Range<Z>>()),
        site!("compare.range.next.boundary", probes, plain::<(&mut Range<Z>,), Option<Z>>()),
        site!("compare.range.select", probes, ctl(checked!(profiles([slot::<Option<Z>>(), slot::<Z>()])), 1)),
        site!("compare.index.install", e.pairs, cell::<Z>()),
        site!("compare.pair.step.boundary", e.pairs, plain::<(&mut Usage,), ()>()),
        site!("compare.left.slice.read", e.pairs, cell::<&[u8]>()),
        site!("compare.left.index.read", e.pairs, cell::<Z>()),
        site!("compare.left.index.boundary", e.pairs, plain::<(&[u8], Z), &u8>()),
        site!("compare.right.slice.read", e.pairs, cell::<&[u8]>()),
        site!("compare.right.index.read", e.pairs, cell::<Z>()),
        site!("compare.right.index.boundary", e.pairs, plain::<(&[u8], Z), &u8>()),
        site!("compare.byte.cmp.boundary", e.pairs, plain::<(&u8, &u8), Ordering>()),
        site!("compare.order.install", e.pairs, cell::<Ordering>()),
        site!("compare.order.read", e.pairs, cell::<Ordering>()),
        site!("compare.order.is_eq.boundary", e.pairs, plain::<(Ordering,), bool>()),
        site!("compare.order.not", e.pairs, plain::<(bool,), bool>()),
        site!("compare.mismatch.branch", e.pairs, branch()),
        site!("compare.mismatch.return", e.mismatches, cell::<Ordering>()),
        site!("compare.order.retire", e.pairs, cell::<Ordering>()),
        site!("compare.index.retire", e.pairs, cell::<Z>()),
        site!("compare.exhausted.a.read", e.exhaustions, cell::<&[u8]>()),
        site!("compare.exhausted.a.len.boundary", e.exhaustions, plain::<(&[u8],), Z>()),
        site!("compare.exhausted.b.read", e.exhaustions, cell::<&[u8]>()),
        site!("compare.exhausted.b.len.boundary", e.exhaustions, plain::<(&[u8],), Z>()),
        site!("compare.exhausted.cmp.boundary", e.exhaustions, plain::<(&Z, &Z), Ordering>()),
        site!("compare.exhausted.tail", e.exhaustions, cell::<Ordering>()),
        site!("compare.range.retire", e.calls, cell::<Range<Z>>()),
        site!("compare.a.bytes.retire", e.calls, cell::<&[u8]>()),
        site!("compare.b.bytes.retire", e.calls, cell::<&[u8]>()),
        site!("compare.a.retire", e.calls, cell::<&str>()),
        site!("compare.b.retire", e.calls, cell::<&str>()),
        site!("compare.usage.retire", e.calls, cell::<&mut Usage>()),
        site!("compare.exit", e.calls, cell::<Ordering>()),
    ])
}

/// Scanner does not contain compare's boundary/body rows a second time. Add
/// compare_sites for exactly `visited` calls separately. Empty and unsuccessful
/// scans each have one terminal next; successful scans have none.
const fn scanner_sites<V>(scans: U, visited: U, found: U, absent: U)
    -> Result<[Site; 31], ArithmeticError>
{
    type Item<'a, V> = (Z, &'a (String, V));
    let probes = checked!(add(visited, absent));
    Ok([
        site!("scan.entry", scans, plain::<(&[(String, V)], &str, &mut Usage), Option<Z>>()),
        site!("scan.rows.install", scans, cell::<&[(String, V)]>()),
        site!("scan.name.install", scans, cell::<&str>()),
        site!("scan.usage.install", scans, cell::<&mut Usage>()),
        site!("scan.rows.read", scans, cell::<&[(String, V)]>()),
        site!("scan.iter.boundary", scans, plain::<(&[(String, V)],), Iter<'_, (String, V)>>()),
        site!("scan.enumerate.boundary", scans,
            plain::<(Iter<'_, (String, V)>,), Enumerate<Iter<'_, (String, V)>>>()),
        site!("scan.into_iter.boundary", scans,
            plain::<(Enumerate<Iter<'_, (String, V)>>,), Enumerate<Iter<'_, (String, V)>>>()),
        site!("scan.iterator.install", scans, cell::<Enumerate<Iter<'_, (String, V)>>>()),
        site!("scan.next.boundary", probes,
            plain::<(&mut Enumerate<Iter<'_, (String, V)>>,), Option<Item<'_, V>>>()),
        site!("scan.select", probes, ctl(checked!(profiles([slot::<Option<Item<'_, V>>>(),
            slot::<Item<'_, V>>()])), 1)),
        site!("scan.index.install", visited, cell::<Z>()),
        site!("scan.stored.install", visited, cell::<&String>()),
        site!("scan.comparisons.one", visited, cell::<U>()),
        // In-place AddAssign receiver, not a caller read of the old counter.
        // Receiver formation belongs to this boundary; private body excluded.
        site!("scan.comparisons.add_assign", visited, plain::<(&mut U, U), ()>()),
        site!("scan.stored.read", visited, cell::<&String>()),
        site!("scan.stored.str.boundary", visited, plain::<(&String,), &str>()),
        site!("scan.name.read", visited, cell::<&str>()),
        site!("scan.is_eq.boundary", visited, plain::<(Ordering,), bool>()),
        site!("scan.equal.branch", visited, branch()),
        site!("scan.found.index.read", found, cell::<Z>()),
        site!("scan.found.Some", found, plain::<(Z,), Option<Z>>()),
        site!("scan.found.return", found, cell::<Option<Z>>()),
        site!("scan.absent.None.tail", absent, cell::<Option<Z>>()),
        site!("scan.index.retire", visited, cell::<Z>()),
        site!("scan.stored.retire", visited, cell::<&String>()),
        site!("scan.iterator.retire", scans, cell::<Enumerate<Iter<'_, (String, V)>>>()),
        site!("scan.rows.retire", scans, cell::<&[(String, V)]>()),
        site!("scan.name.retire", scans, cell::<&str>()),
        site!("scan.usage.retire", scans, cell::<&mut Usage>()),
        site!("scan.exit", scans, cell::<Option<Z>>()),
    ])
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SearchGeometry { scans: U, pairs: U, byte_pairs: U, scanner_next_probes: U, usage_steps: U }

/// R candidate encounters, max individual byte length L, total encounter bytes B.
/// Each visited key is an earlier encounter; each unordered encounter pair is
/// visited at most once (replacement preserves first key). Hence
/// sum min(length_i,length_j) <= floor((R-1)*B/2), also <= P*L.
/// B must bound ALL encounters, not just surviving distinct keys. No sorting.
const fn search_geometry(r: U, l: U, b: U) -> Result<SearchGeometry, ArithmeticError> {
    let previous = if r == 0 { 0 } else { r - 1 };
    let pairs = checked!(mul(r, previous)) / 2;
    let rectangular = checked!(mul(pairs, l));
    let byte_sum = checked!(mul(previous, b)) / 2;
    let byte_pairs = if rectangular < byte_sum { rectangular } else { byte_sum };
    Ok(SearchGeometry { scans: r, pairs, byte_pairs,
        scanner_next_probes: checked!(add(pairs, r)), usage_steps: checked!(add(pairs, byte_pairs)) })
}

/// Same E=2N candidate cap as finite/query families. The new B premise tightens
/// only byte-pair work; it neither replaces their rows nor prices their bodies.
const fn caller_geometry(operations: Z, name_bytes: Z, encounter_bytes: U)
    -> Result<SearchGeometry, ArithmeticError>
{
    let r = checked!(bytes_mul(operations, 2));
    search_geometry(r as U, name_bytes as U, encounter_bytes)
}

/// Exhaustive outstanding GROUPS, not false zero-price rows. Existing finite/
/// query metadata is reusable, but does not make these phase groups available.
const UNAVAILABLE: &[&str] = &[
    "certificate/domain acquisition and validation",
    "finite/query evaluation integration (existing standalone rows only)",
    "range/IntoIterator/Iterator/Enumerate bodies and bounds-check refusal",
    "library as_bytes/len/min/index/cmp/is_eq/deref bodies (boundaries only)",
    "Usage::step/AddAssign bodies, counter instrumentation and overflow premises",
    "attribute/object scan and preceding-width/ID scan",
    "existing wrapper telemetry and owner/caller transport",
    "first-outer reservation, exact factory, prefix and error transport",
    "weight/bias ShapeSpec, callbacks, dimensions, name, UTF-8 and residuals",
    "commit replace/push, incoming owners and retirement",
    "heapsort, SortState, key callback and comparator caller transport",
    "shared driver, operator dispatch, output-head lookup and shape count folds",
    "finish/ordered transfer, overlap, registry inventory and phase checks",
    "all remaining Result/Option residuals, mapping and refusal cleanup",
    "cover custody, continuation, original-root handoff and production authority",
];

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::initialized_pairs as runtime;
    use std::collections::BTreeSet;

    // Independent literal tariff oracle, deliberately not calling Row builders.
    fn literal<T>(events: U) -> Row {
        Row { price: Price { k: 0, v: events, p: 2 * size_of::<T>() as U * (events + 1) },
            profile: Profile { bytes: size_of::<T>(), max_size: size_of::<T>(), max_align: align_of::<T>() } }
    }
    fn boundary<A, T>() -> Row {
        let a = size_of::<A>();
        let t = size_of::<T>();
        Row { price: Price { k: 1, v: 2, p: 10 * (a + t) as U },
            profile: Profile { bytes: 3 * (a + t), max_size: a.max(t),
                max_align: align_of::<A>().max(align_of::<T>()) } }
    }
    fn at<'a>(sites: &'a [Site], id: &str) -> &'a Site {
        sites.iter().find(|s| s.id == id).unwrap()
    }
    fn controls(slots: &[(usize, usize)]) -> Row {
        let bytes = slots.iter().map(|s| s.0).sum::<usize>();
        Row { price: Price { k: 0, v: 1, p: 4 * bytes as U },
            profile: Profile { bytes, max_size: slots.iter().map(|s| s.0).max().unwrap(),
                max_align: slots.iter().map(|s| s.1).max().unwrap() } }
    }
    fn sz<T>() -> (usize, usize) { (size_of::<T>(), align_of::<T>()) }

    // Independent flat type census, not calls back into production row syntax.
    fn compare_oracle(id: &str) -> Row {
        match id.strip_prefix("compare.").unwrap() {
            "entry" => boundary::<(&str, &str, &mut Usage), Ordering>(),
            "a.install" | "b.install" | "a.read" | "b.read" | "a.retire" | "b.retire" => literal::<&str>(1),
            "usage.install" | "usage.retire" => literal::<&mut Usage>(1),
            "entry.step.boundary" | "pair.step.boundary" => boundary::<(&mut Usage,), ()>(),
            "a.as_bytes.boundary" | "b.as_bytes.boundary" => boundary::<(&str,), &[u8]>(),
            "a.bytes.install" | "b.bytes.install" | "range.a.read" | "range.b.read"
            | "left.slice.read" | "right.slice.read" | "exhausted.a.read"
            | "exhausted.b.read" | "a.bytes.retire" | "b.bytes.retire" => literal::<&[u8]>(1),
            "range.zero" | "index.install" | "left.index.read" | "right.index.read"
            | "index.retire" => literal::<Z>(1),
            "range.a.len.boundary" | "range.b.len.boundary" | "exhausted.a.len.boundary"
            | "exhausted.b.len.boundary" => boundary::<(&[u8],), Z>(),
            "range.min.boundary" => boundary::<(Z, Z), Z>(),
            "range.construct" => boundary::<(Z, Z), Range<Z>>(),
            "range.into_iter.boundary" => boundary::<(Range<Z>,), Range<Z>>(),
            "range.install" | "range.retire" => literal::<Range<Z>>(1),
            "range.next.boundary" => boundary::<(&mut Range<Z>,), Option<Z>>(),
            "range.select" => controls(&[sz::<Option<Z>>(), sz::<Z>()]),
            "left.index.boundary" | "right.index.boundary" => boundary::<(&[u8], Z), &u8>(),
            "byte.cmp.boundary" => boundary::<(&u8, &u8), Ordering>(),
            "order.install" | "order.read" | "mismatch.return" | "order.retire"
            | "exhausted.tail" | "exit" => literal::<Ordering>(1),
            "order.is_eq.boundary" => boundary::<(Ordering,), bool>(),
            "order.not" => boundary::<(bool,), bool>(),
            "mismatch.branch" => literal::<bool>(1),
            "exhausted.cmp.boundary" => boundary::<(&Z, &Z), Ordering>(),
            other => panic!("missing compare oracle: {other}"),
        }
    }
    fn scanner_oracle<V>(id: &str) -> Row {
        type I<'a, V> = Enumerate<Iter<'a, (String, V)>>;
        match id.strip_prefix("scan.").unwrap() {
            "entry" => boundary::<(&[(String, V)], &str, &mut Usage), Option<Z>>(),
            "rows.install" | "rows.read" | "rows.retire" => literal::<&[(String, V)]>(1),
            "name.install" | "name.read" | "name.retire" => literal::<&str>(1),
            "usage.install" | "usage.retire" => literal::<&mut Usage>(1),
            "iter.boundary" => boundary::<(&[(String, V)],), Iter<'_, (String, V)>>(),
            "enumerate.boundary" => boundary::<(Iter<'_, (String, V)>,), I<'_, V>>(),
            "into_iter.boundary" => boundary::<(I<'_, V>,), I<'_, V>>(),
            "iterator.install" | "iterator.retire" => literal::<I<'_, V>>(1),
            "next.boundary" => boundary::<(&mut I<'_, V>,), Option<(Z, &(String, V))>>(),
            "select" => controls(&[sz::<Option<(Z, &(String, V))>>(), sz::<(Z, &(String, V))>()]),
            "index.install" | "found.index.read" | "index.retire" => literal::<Z>(1),
            "stored.install" | "stored.read" | "stored.retire" => literal::<&String>(1),
            "comparisons.one" => literal::<U>(1),
            "comparisons.add_assign" => boundary::<(&mut U, U), ()>(),
            "stored.str.boundary" => boundary::<(&String,), &str>(),
            "is_eq.boundary" => boundary::<(Ordering,), bool>(),
            "equal.branch" => literal::<bool>(1),
            "found.Some" => boundary::<(Z,), Option<Z>>(),
            "found.return" | "absent.None.tail" | "exit" => literal::<Option<Z>>(1),
            other => panic!("missing scanner oracle: {other}"),
        }
    }

    // Layout-equal nominal classes may merge on a target. Count BOTH lexical
    // sites and executions so an invented zero-execution transfer also fails.
    // This aggregate cannot distinguish swaps between layout-equal nominal
    // classes; the separate per-ID typed oracle checks their source roles.
    // Derive layouts from Rust types, not fixed word sizes or assumed niches.
    fn class_totals(rows: impl IntoIterator<Item = (Row, usize, U)>) -> Vec<(Row, usize, U)> {
        let mut output: Vec<(Row, usize, U)> = Vec::new();
        for (row, lexical, executions) in rows {
            if let Some(existing) = output.iter_mut().find(|item| item.0 == row) {
                existing.1 += lexical;
                existing.2 += executions;
            } else { output.push((row, lexical, executions)); }
        }
        output
    }
    fn assert_classes(sites: &[Site], expected: impl IntoIterator<Item = (Row, usize, U)>) {
        let expected = class_totals(expected);
        let actual = class_totals(sites.iter().map(|s| (s.row, 1, s.executions)));
        assert_eq!(actual.len(), expected.len());
        for class in expected { assert!(actual.contains(&class), "missing class: {class:?}"); }
    }

    #[test]
    fn initialized_pair_standalone_class_multiplicity_oracle() {
        // Standalone source-class formulas. Neither expected rows nor expected
        // multiplicities come from compare_sites/scanner_sites or their IDs.
        let (c, p, m, x) = (4, 7, 1, 3);
        let compare = compare_sites(CompareEvents { calls: c, pairs: p,
            mismatches: m, exhaustions: x }).unwrap();
        assert_classes(&compare, [
            (boundary::<(&str, &str, &mut Usage), Ordering>(), 1, c),
            (literal::<&str>(1), 6, 6*c),
            (literal::<&mut Usage>(1), 2, 2*c),
            (boundary::<(&mut Usage,), ()>(), 2, c+p),
            (boundary::<(&str,), &[u8]>(), 2, 2*c),
            (literal::<&[u8]>(1), 10, 6*c+2*p+2*x),
            (literal::<Z>(1), 5, c+4*p),
            (boundary::<(&[u8],), Z>(), 4, 2*c+2*x),
            (boundary::<(Z, Z), Z>(), 1, c),
            (boundary::<(Z, Z), Range<Z>>(), 1, c),
            (boundary::<(Range<Z>,), Range<Z>>(), 1, c),
            (literal::<Range<Z>>(1), 2, 2*c),
            (boundary::<(&mut Range<Z>,), Option<Z>>(), 1, p+x),
            (controls(&[sz::<Option<Z>>(), sz::<Z>()]), 1, p+x),
            (boundary::<(&[u8], Z), &u8>(), 2, 2*p),
            (boundary::<(&u8, &u8), Ordering>(), 1, p),
            (literal::<Ordering>(1), 6, 3*p+m+x+c),
            (boundary::<(Ordering,), bool>(), 1, p),
            (boundary::<(bool,), bool>(), 1, p),
            (literal::<bool>(1), 1, p),
            (boundary::<(&Z, &Z), Ordering>(), 1, x),
        ]);
        let (s, v, f, a) = (5, 7, 2, 3);
        type I<'a> = Enumerate<Iter<'a, (String, u8)>>;
        let scanner = scanner_sites::<u8>(s, v, f, a).unwrap();
        assert_classes(&scanner, [
            (boundary::<(&[(String, u8)], &str, &mut Usage), Option<Z>>(), 1, s),
            (literal::<&[(String, u8)]>(1), 3, 3*s),
            // name: parameter install + retirement per scan, but the borrowed
            // argument read is inside the visited-row loop, not scan entry.
            // At (s,v,f,a)=(5,7,2,3): 2*s+v=17 executions. On layouts where
            // fat refs and Option<usize> share this Row, combine rows/name/
            // Option: 3+3+3=9 sites; 15+17+(2+3+5)=42 executions.
            // Other architectures merge only their actually equal Row values.
            (literal::<&str>(1), 3, 2*s+v),
            (literal::<&mut Usage>(1), 2, 2*s),
            (boundary::<(&[(String, u8)],), Iter<'_, (String, u8)>>(), 1, s),
            (boundary::<(Iter<'_, (String, u8)>,), I<'_>>(), 1, s),
            (boundary::<(I<'_>,), I<'_>>(), 1, s),
            (literal::<I<'_>>(1), 2, 2*s),
            (boundary::<(&mut I<'_>,), Option<(Z, &(String, u8))>>(), 1, v+a),
            (controls(&[sz::<Option<(Z, &(String, u8))>>(), sz::<(Z, &(String, u8))>()]), 1, v+a),
            (literal::<Z>(1), 3, 2*v+f),
            (literal::<&String>(1), 3, 3*v),
            (literal::<U>(1), 1, v),
            (boundary::<(&mut U, U), ()>(), 1, v),
            (boundary::<(&String,), &str>(), 1, v),
            (boundary::<(Ordering,), bool>(), 1, v),
            (literal::<bool>(1), 1, v),
            (boundary::<(Z,), Option<Z>>(), 1, f),
            (literal::<Option<Z>>(1), 3, f+a+s),
        ]);
        assert_eq!(byte_observations(p).unwrap(), 2*p);
        for id in ["compare.left.byte.read", "compare.right.byte.read",
            "compare.left.borrow", "compare.right.borrow",
            "compare.exhausted.a.borrow", "compare.exhausted.b.borrow"] {
            assert!(!compare.iter().any(|site| site.id == id));
        }
        assert!(!scanner.iter().any(|site| site.id == "scan.comparisons.read"));
    }

    #[test]
    fn initialized_pair_typed_sites_exact_oracle() {
        let e = CompareEvents { calls: 4, pairs: 7, mismatches: 1, exhaustions: 3 };
        let sites = compare_sites(e).unwrap();
        assert_eq!(sites.len(), sites.iter().map(|s| s.id).collect::<BTreeSet<_>>().len());
        for site in sites { assert_eq!(site.row, compare_oracle(site.id), "{}", site.id); }
        for id in ["compare.left.index.read", "compare.right.index.read"] {
            assert_eq!(at(&sites, id).row, literal::<Z>(1));
            assert_eq!(at(&sites, id).executions, 7);
        }
        for id in ["compare.left.index.boundary", "compare.right.index.boundary"] {
            assert_eq!(at(&sites, id).row, boundary::<(&[u8], Z), &u8>());
        }
        assert_eq!(at(&sites, "compare.entry").row, boundary::<(&str, &str, &mut Usage), Ordering>());
        assert_eq!(at(&sites, "compare.range.next.boundary").executions, 10);
        assert_eq!(at(&sites, "compare.mismatch.return").executions, 1);
        assert_eq!(at(&sites, "compare.exhausted.tail").executions, 3);
        let row = available(sites).unwrap();
        let empty = available(compare_sites(CompareEvents { calls: 0, pairs: 0,
            mismatches: 0, exhaustions: 0 }).unwrap()).unwrap();
        assert_eq!(empty.price, Price { k: 0, v: 0, p: 0 });
        assert_eq!(empty.profile, row.profile);
        let mut expected = Price { k: 0, v: 0, p: 0 };
        for site in sites {
            expected.k += site.row.price.k * site.executions;
            expected.v += site.row.price.v * site.executions;
            expected.p += site.row.price.p * site.executions;
        }
        assert_eq!(row.price, expected);
    }

    #[test]
    fn initialized_pair_compare_byte_oracle_and_paths() {
        let cases = ["", "a", "aa", "ab", "b", "é", "ê", "e\u{301}", "\0", "🦀"];
        for a in cases { for b in cases {
            let mut usage = Usage::default();
            let got = runtime::compare(a, b, &mut usage);
            let prefix = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
            let mismatch = prefix < a.len().min(b.len());
            let pairs = prefix + usize::from(mismatch);
            assert_eq!(byte_observations(pairs as U).unwrap(), 2 * pairs as U);
            assert_eq!(got, a.as_bytes().cmp(b.as_bytes()));
            assert_eq!(usage.work, 1 + pairs as U);
            assert_eq!(usage.comparisons, 0);
            let sites = compare_sites(CompareEvents { calls: 1, pairs: pairs as U,
                mismatches: U::from(mismatch), exhaustions: U::from(!mismatch) }).unwrap();
            assert_eq!(at(&sites, "compare.range.next.boundary").executions,
                (pairs + usize::from(!mismatch)) as U);
            assert_eq!(at(&sites, "compare.exhausted.tail").executions, U::from(!mismatch));
            available(sites).unwrap();
        }}
    }

    #[test]
    fn initialized_pair_scanner_empty_first_equal_and_terminal() {
        let rows = [("a".to_owned(), 1u8), ("b".to_owned(), 2), ("a".to_owned(), 3)];
        for (slice, name, found, visited) in [
            (&rows[..0], "a", None, 0u128),
            (&rows[..], "a", Some(0), 1),
            (&rows[..], "b", Some(1), 2),
            (&rows[..], "z", None, 3),
        ] {
            let mut usage = Usage::default();
            assert_eq!(runtime::first_equal(slice, name, &mut usage), found);
            assert_eq!(usage.comparisons, visited);
            let sites = scanner_sites::<u8>(1, visited, U::from(found.is_some()),
                U::from(found.is_none())).unwrap();
            assert_eq!(at(&sites, "scan.next.boundary").executions,
                visited + U::from(found.is_none()));
            assert_eq!(at(&sites, "scan.absent.None.tail").executions, U::from(found.is_none()));
            assert_eq!(at(&sites, "scan.stored.read").row, literal::<&String>(1));
            assert_eq!(sites.len(), sites.iter().map(|s| s.id).collect::<BTreeSet<_>>().len());
            for site in sites { assert_eq!(site.row, scanner_oracle::<u8>(site.id), "{}", site.id); }
            available(sites).unwrap();
        }
    }

    #[test]
    fn initialized_pair_search_geometry_oracle_and_boundaries() {
        assert_eq!(search_geometry(0, U::MAX, U::MAX).unwrap(),
            SearchGeometry { scans: 0, pairs: 0, byte_pairs: 0, scanner_next_probes: 0, usage_steps: 0 });
        assert_eq!(search_geometry(1, U::MAX, U::MAX).unwrap().byte_pairs, 0);
        assert_eq!(search_geometry(4, 10, 8).unwrap().byte_pairs, 12);
        assert_eq!(search_geometry(4, 1, 100).unwrap().byte_pairs, 6);
        assert_eq!(search_geometry(3, 10, 5).unwrap().byte_pairs, 5);
        assert_eq!(caller_geometry(2, 10, 8).unwrap(), search_geometry(4, 10, 8).unwrap());
        assert_eq!(caller_geometry(Z::MAX, 0, 0), Err(ArithmeticError::Overflow));
        assert_eq!(byte_observations(U::MAX / 2).unwrap(), U::MAX - 1);
        assert_eq!(byte_observations(U::MAX / 2 + 1), Err(ArithmeticError::Overflow));
        for r in 0usize..7 {
            for encoding in 0usize..4usize.pow(r as u32) {
                let mut code = encoding;
                let mut lengths = Vec::new();
                for _ in 0..r { lengths.push(code % 4); code /= 4; }
                let b = lengths.iter().sum::<usize>() as U;
                let l = lengths.iter().copied().max().unwrap_or(0) as U;
                let g = search_geometry(r as U, l, b).unwrap();
                let mut exact = 0;
                for i in 0..r { for j in 0..i { exact += lengths[i].min(lengths[j]) as U; }}
                assert!(exact <= g.byte_pairs);
                assert_eq!(g.pairs, (r * r.saturating_sub(1) / 2) as U);
            }
        }
        assert_eq!(search_geometry(U::MAX, 0, 0), Err(ArithmeticError::Overflow));
        assert_eq!(search_geometry(3, U::MAX, 0), Err(ArithmeticError::Overflow));
        assert_eq!(search_geometry(3, 0, U::MAX), Err(ArithmeticError::Overflow));
        assert!(compare_sites(CompareEvents { calls: 0, pairs: U::MAX,
            mismatches: 0, exhaustions: 1 }).is_err());
        assert!(scanner_sites::<u8>(0, U::MAX, 0, 1).is_err());
        assert!(available(compare_sites(CompareEvents { calls: U::MAX, pairs: 0,
            mismatches: 0, exhaustions: 0 }).unwrap()).is_err());
    }

    #[test]
    fn initialized_pair_total_caller_geometry_duplicate_prefix_oracle() {
        let names = ["", "a", "ab", "é"];
        for r in 0..7u32 {
            for mut code in 0..4usize.pow(r) {
                let mut rows = Vec::<(String, ())>::new();
                let mut usage = Usage::default();
                let mut bytes = 0;
                let mut longest = 0;
                for _ in 0..r {
                    let name = names[code % 4];
                    code /= 4;
                    bytes += name.len() as U;
                    longest = longest.max(name.len() as U);
                    let expected = rows.iter().position(|(stored, _)| stored == name);
                    assert_eq!(runtime::first_equal(&rows, name, &mut usage), expected);
                    if expected.is_none() { rows.push((name.to_owned(), ())); }
                }
                let bound = search_geometry(r as U, longest, bytes).unwrap();
                assert!(usage.comparisons <= bound.pairs);
                assert!(usage.work - usage.comparisons <= bound.byte_pairs);
                assert!(usage.work <= bound.usage_steps);
            }
        }
    }

    #[test]
    fn initialized_pair_tested_leaf_source_pin_only() {
        let source = include_str!("../bounded_index_flat_registry.rs");
        let compare = source.split("fn compare(").nth(1).unwrap()
            .split("\n    }\n").next().unwrap();
        assert_eq!(compare, "a: &str, b: &str, usage: &mut Usage) -> Ordering {\n\
        \x20       usage.step();\n\
        \x20       let a = a.as_bytes();\n\
        \x20       let b = b.as_bytes();\n\
        \x20       for index in 0..a.len().min(b.len()) {\n\
        \x20           usage.step();\n\
        \x20           let order = a[index].cmp(&b[index]);\n\
        \x20           if !order.is_eq() { return order; }\n\
        \x20       }\n\
        \x20       a.len().cmp(&b.len())");
        let scanner = source.split("fn first_equal<V>(").nth(1).unwrap()
            .split("\n    }\n").next().unwrap();
        assert_eq!(scanner, "\n\
        \x20       rows: &[(String, V)], name: &str, usage: &mut Usage,\n\
        \x20   ) -> Option<usize> {\n\
        \x20       for (index, (stored, _)) in rows.iter().enumerate() {\n\
        \x20           usage.comparisons += 1;\n\
        \x20           if compare(stored, name, usage).is_eq() { return Some(index); }\n\
        \x20       }\n\
        \x20       None");
        assert_eq!(UNAVAILABLE.len(), 15);
        assert!(UNAVAILABLE.iter().any(|s| s.contains("Range") || s.contains("range/")));
    }
}
