//! Test-only, PARTIAL logical subtotal and checked vacant-commit inventory.
//!
//! Scope starts at the outer capacity check, after an unoccupied cached rank,
//! and ends at construction of Ok(None). V is exactly (usize, usize, usize);
//! observer is the captureless no-op used by insert. No search, occupied branch,
//! refusal/panic, arbitrary callback, caller receipt, allocator, String byte
//! backing or destructor is included. No admission or funding authority.
//!
//! Boundary rows and body transfer rows are disjoint: a call prices its typed
//! ports, never its implementation. The supported subtotal is NOT a complete
//! quote. Unresolved interior visits below have unknown prices, not zero prices.
//! Rust 1.85.1 source audit: library/{alloc/src/vec/mod.rs,
//! core/src/{option.rs,mem/mod.rs,slice/mod.rs,ptr/mod.rs}}:
//! take -> replace -> read + write of Option<Row>; push checks buf.capacity
//! independently, offsets/writes one Row, then updates len; slice::swap creates
//! two checked mutable places, ptr::swap does nonoverlapping/overlapping/
//! nonoverlapping one-Row copies. No pointed-to String bytes are copied.

use super::{Error, MutationEvent, SortedRegistry, Usage};
use crate::logical_quote::{self as q, Event, QuoteError};
use std::mem::size_of;

type Value = (usize, usize, usize);
type Row = (String, Value);
type Output = Result<Option<Value>, Error>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Failure {
    InvalidPath,
    UsageOverflow,
    Arithmetic(QuoteError),
}

impl From<QuoteError> for Failure {
    fn from(error: QuoteError) -> Self { Self::Arithmetic(error) }
}

#[derive(Clone, Copy, Debug)]
struct Path {
    n: usize,
    rank: usize,
    capacity: usize,
    occupied: bool,
    incoming_some: bool,
    usage_work: u128,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Inventory {
    swaps: u128,
    guards: u128,
    vacant_emits: u128,
    swap_emits: u128,
    usage_updates: u128,
    outer_capacity_checks: u128,
    push_from_guards: u128,
    push_no_grow_checks: u128,
    option_reads: u128,
    option_writes: u128,
    row_writes: u128,
    len_updates: u128,
    checked_mutable_places: u128,
    nonoverlapping_copies: u128,
    overlapping_copies: u128,
    swap_row_transfer_ports: u128,
    index_minus_one_evaluations: u128,
    decrements: u128,
    results: u128,
}

fn add(a: u128, b: u128) -> Result<u128, Failure> {
    a.checked_add(b).ok_or(Failure::Arithmetic(QuoteError::Overflow))
}
fn mul(a: u128, b: u128) -> Result<u128, Failure> {
    a.checked_mul(b).ok_or(Failure::Arithmetic(QuoteError::Overflow))
}

fn inventory(path: Path) -> Result<Inventory, Failure> {
    if path.occupied || !path.incoming_some || path.rank > path.n
        || path.n >= path.capacity
    {
        return Err(Failure::InvalidPath);
    }
    let swaps = (path.n - path.rank) as u128;
    path.usage_work.checked_add(swaps).ok_or(Failure::UsageOverflow)?;
    inventory_for_swaps(swaps)
}

// Wide synthetic input also exercises overflow without allocating registry rows.
fn inventory_for_swaps(swaps: u128) -> Result<Inventory, Failure> {
    Ok(Inventory {
        swaps, guards: add(swaps, 1)?,
        vacant_emits: 1, swap_emits: swaps, usage_updates: swaps,
        outer_capacity_checks: 1, push_from_guards: 1, push_no_grow_checks: 1,
        option_reads: 1, option_writes: 1, row_writes: 1, len_updates: 1,
        checked_mutable_places: mul(2, swaps)?,
        nonoverlapping_copies: mul(2, swaps)?,
        overlapping_copies: swaps,
        swap_row_transfer_ports: mul(6, swaps)?,
        index_minus_one_evaluations: mul(2, swaps)?,
        decrements: swaps, results: 1,
    })
}

// Supported source rows. No invented function-entry row for this mid-function
// region, and no copy/load fee for borrowed places formed by a call boundary.
// Primitive operators are not actual Rust calls; logical_quote::call alone
// does not establish a tariff for them. Keep their work unresolved instead.
fn fixed_rows<F: FnMut(MutationEvent)>(_: &F) -> Vec<Event> {
    vec![
        q::call::<(&Vec<Row>,), usize>("outer.len", false),
        q::call::<(&Vec<Row>,), usize>("outer.capacity", false),
        q::branch::<bool>("outer.capacity.branch", false),
        q::call::<(&mut Vec<Row>, &mut Option<Row>), ()>("push_from.boundary", false),
        q::call::<(&Vec<Row>,), usize>("push_from.len", false),
        q::call::<(&Vec<Row>,), usize>("push_from.capacity", false),
        q::branch::<bool>("push_from.assert.success", false),
        q::call::<(&mut Option<Row>,), Option<Row>>("take.boundary", true),
        q::bind::<Option<Row>>("take.None", true),
        q::call::<(&mut Option<Row>, Option<Row>), Option<Row>>("replace.boundary", true),
        q::call::<(*const Option<Row>,), Option<Row>>("replace.read.boundary", true),
        q::transfer::<Option<Row>>("replace.read.port", 1),
        q::call::<(*mut Option<Row>, Option<Row>), ()>("replace.write.boundary", false),
        q::transfer::<Option<Row>>("replace.write.port", 1),
        q::call::<(Option<Row>, &str), Row>("expect.boundary.literal", false),
        q::branch::<Option<Row>>("expect.Some", true),
        q::call::<(&mut Vec<Row>, Row), ()>("push.boundary", false),
        // buf.capacity is NOT another Vec::capacity call. Its private receiver
        // type and interior mapping remain in the unresolved inventory.
        q::branch::<bool>("push.no_grow.branch", false),
        q::call::<(&mut Vec<Row>,), *mut Row>("push.as_mut_ptr.boundary", false),
        q::call::<(*mut Row, usize), *mut Row>("push.add.boundary", false),
        q::call::<(*mut Row, Row), ()>("push.write.boundary", false),
        q::transfer::<Row>("push.write.port", 1),
        q::transfer::<usize>("push.len.write", 1),
        q::bind::<MutationEvent>("Vacant.construct", true),
        q::call::<(&mut F, (MutationEvent,)), ()>("Vacant.FnMut", false),
        q::call::<(&Vec<Row>,), usize>("index.len", false),
        q::bind::<usize>("index.local", false),
        q::bind::<Option<Value>>("result.None", true),
        q::bind::<Output>("result.Ok", true),
    ]
}

const GUARD_ROWS: &[Event] = &[
    q::branch::<bool>("while.branch", false),
];

fn step_rows<F: FnMut(MutationEvent)>(_: &F) -> Vec<Event> {
    vec![
        q::call::<(&mut [Row], usize, usize), ()>("slice.swap.boundary", false),
        q::call::<(*mut Row, *mut Row), ()>("ptr.swap.boundary", false),
        q::call::<(*const Row, *mut Row, usize), ()>("swap.copy_nonoverlapping.first", false),
        q::transfer::<Row>("swap.first.read_write", 2),
        q::call::<(*const Row, *mut Row, usize), ()>("swap.copy.overlapping.middle", false),
        q::transfer::<Row>("swap.middle.read_write", 2),
        q::call::<(*const Row, *mut Row, usize), ()>("swap.copy_nonoverlapping.last", false),
        q::transfer::<Row>("swap.last.read_write", 2),
        q::bind::<MutationEvent>("Swap.construct", true),
        q::call::<(&mut F, (MutationEvent,)), ()>("Swap.FnMut", false),
        q::call::<(&mut Usage,), ()>("Usage.step.boundary", false),
    ]
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Repeats { Fixed, Guard, Step }

// These are logical site visits, NOT counts of unknown K/V/P events. A site may
// expand into multiple events. Keep them separate from the supported subtotal.
const UNRESOLVED: &[(&str, Repeats)] = &[
    ("outer Vec len/capacity metadata interiors", Repeats::Fixed),
    ("push_from Vec len/capacity metadata interiors", Repeats::Fixed),
    ("push_from parameter/local routing and assert lowering", Repeats::Fixed),
    ("take/replace/expect local routing and Some payload extraction", Repeats::Fixed),
    ("replace Option<Row> read intrinsic/precondition interiors, excluding charged read transfer", Repeats::Fixed),
    ("replace Option<Row> write intrinsic/precondition interiors, excluding charged write transfer", Repeats::Fixed),
    ("expect literal &str formation (not pointed literal bytes)", Repeats::Fixed),
    ("outer capacity equality predicate and operand work", Repeats::Fixed),
    ("push_from capacity less-than predicate and operand work", Repeats::Fixed),
    ("push no-grow equality predicate and operand work", Repeats::Fixed),
    ("push len local and private buf.capacity receiver/body", Repeats::Fixed),
    ("push len addition and operand work, excluding charged len write", Repeats::Fixed),
    ("push as_mut_ptr/add/write interiors and local routing", Repeats::Fixed),
    ("index Vec len interior and initial len-1 subtraction/operand work", Repeats::Fixed),
    ("Vacant no-op closure adapter/body and argument routing", Repeats::Fixed),
    ("None/Ok payload routing and local retirement, no caller receipt", Repeats::Fixed),
    ("while greater-than predicate and operand work", Repeats::Guard),
    ("Vec deref_mut into slice and two raw checked mutable places, not reference-returning calls", Repeats::Step),
    ("swap raw pointer and MaybeUninit temporary lifecycle", Repeats::Step),
    ("copy intrinsic wrappers/preconditions, not six transfer ports", Repeats::Step),
    ("Swap no-op closure adapter/body and argument routing", Repeats::Step),
    ("Usage primitive add-assignment and operand work", Repeats::Step),
    ("two index-1 subtractions and operand work", Repeats::Step),
    ("index primitive sub-assignment and operand work", Repeats::Step),
];

#[derive(Debug, Eq, PartialEq)]
struct PartialQuote {
    inventory: Inventory,
    supported_subtotal: u128,
    unresolved_visits: Vec<(&'static str, u128)>,
}

// fixed + (S + 1) * guard + S * step; no tariff for unresolved sites.
fn compose(fixed: u128, guard: u128, step: u128, swaps: u128) -> Result<u128, Failure> {
    add(add(fixed, mul(add(swaps, 1)?, guard)?)?, mul(swaps, step)?)
}

fn quote(path: Path) -> Result<PartialQuote, Failure> {
    let inventory = inventory(path)?;
    let noop = |_: MutationEvent| {};
    assert_eq!(size_of_val(&noop), 0);
    let supported_subtotal = compose(q::fold(&fixed_rows(&noop))?,
        q::fold(GUARD_ROWS)?, q::fold(&step_rows(&noop))?, inventory.swaps)?;
    let unresolved_visits = UNRESOLVED.iter().map(|&(id, repeats)| {
        (id, match repeats {
            Repeats::Fixed => 1,
            Repeats::Guard => inventory.guards,
            Repeats::Step => inventory.swaps,
        })
    }).collect();
    Ok(PartialQuote { inventory, supported_subtotal, unresolved_visits })
}

fn path(n: usize, rank: usize, capacity: usize) -> Path {
    Path { n, rank, capacity, occupied: false, incoming_some: true, usage_work: 0 }
}

// Independent typed K+V+P sum: do not call event_work or fold.
fn independent_sum(rows: &[Event]) -> u128 {
    rows.iter().map(|event| {
        let ports = event.kvp.iter().copied().sum::<u128>();
        ports + event.cells[..event.count].iter().map(|cell| {
            1 + u128::from(cell.tag) + 2 * cell.loan[0] as u128
        }).sum::<u128>()
    }).sum()
}

fn typed_call<A, T>(tag: bool) -> u128 {
    2 + 2 * (size_of::<A>() + size_of::<T>()) as u128
        + 2 * (1 + 2 * size_of::<&mut A>() as u128)
        + 2 * (1 + u128::from(tag) + 2 * size_of::<&mut T>() as u128)
}
fn typed_bind<T>(tag: bool) -> u128 {
    1 + 2 * size_of::<T>() as u128
        + 2 * (1 + u128::from(tag) + 2 * size_of::<&mut T>() as u128)
}
fn typed_branch<T>(tag: bool) -> u128 {
    1 + size_of::<T>() as u128 + 2 * size_of::<bool>() as u128
        + 1 + u128::from(tag) + 2 * size_of::<&mut T>() as u128
        + 1 + 2 * size_of::<&mut bool>() as u128
}

#[test]
fn independent_concrete_type_sums_include_padded_observer_arguments() {
    // Independent type ledger, not a fold over generated Event fields.
    let noop = |_: MutationEvent| {};
    fn check<F: FnMut(MutationEvent)>(noop: &F) {
        let word = size_of::<usize>() as u128;
        let row = size_of::<Row>() as u128;
        let option = size_of::<Option<Row>>() as u128;
        let fixed = [
            typed_call::<(&Vec<Row>,), usize>(false),
            typed_call::<(&Vec<Row>,), usize>(false),
            typed_branch::<bool>(false),
            typed_call::<(&mut Vec<Row>, &mut Option<Row>), ()>(false),
            typed_call::<(&Vec<Row>,), usize>(false),
            typed_call::<(&Vec<Row>,), usize>(false),
            typed_branch::<bool>(false),
            typed_call::<(&mut Option<Row>,), Option<Row>>(true),
            typed_bind::<Option<Row>>(true),
            typed_call::<(&mut Option<Row>, Option<Row>), Option<Row>>(true),
            typed_call::<(*const Option<Row>,), Option<Row>>(true),
            option,
            typed_call::<(*mut Option<Row>, Option<Row>), ()>(false),
            option,
            typed_call::<(Option<Row>, &str), Row>(false),
            typed_branch::<Option<Row>>(true),
            typed_call::<(&mut Vec<Row>, Row), ()>(false),
            typed_branch::<bool>(false),
            typed_call::<(&mut Vec<Row>,), *mut Row>(false),
            typed_call::<(*mut Row, usize), *mut Row>(false),
            typed_call::<(*mut Row, Row), ()>(false),
            row,
            word,
            typed_bind::<MutationEvent>(true),
            typed_call::<(&mut F, (MutationEvent,)), ()>(false),
            typed_call::<(&Vec<Row>,), usize>(false),
            typed_bind::<usize>(false),
            typed_bind::<Option<Value>>(true),
            typed_bind::<Output>(true),
        ];
        let guard = [
            typed_branch::<bool>(false),
        ];
        let step = [
            typed_call::<(&mut [Row], usize, usize), ()>(false),
            typed_call::<(*mut Row, *mut Row), ()>(false),
            typed_call::<(*const Row, *mut Row, usize), ()>(false),
            2 * row,
            typed_call::<(*const Row, *mut Row, usize), ()>(false),
            2 * row,
            typed_call::<(*const Row, *mut Row, usize), ()>(false),
            2 * row,
            typed_bind::<MutationEvent>(true),
            typed_call::<(&mut F, (MutationEvent,)), ()>(false),
            typed_call::<(&mut Usage,), ()>(false),
        ];
        for (rows, expected) in [
            (fixed_rows(noop), fixed.as_slice()),
            (GUARD_ROWS.to_vec(), guard.as_slice()),
            (step_rows(noop), step.as_slice()),
        ] {
            assert_eq!(rows.len(), expected.len());
            for (event, &work) in rows.iter().zip(expected) {
                assert_eq!(q::event_work(*event), Ok(work), "{}", event.id);
            }
            assert_eq!(q::fold(&rows), Ok(expected.iter().sum()));
        }
        for s in 0..=3 {
            assert_eq!(quote(path(3, 3 - s, 4)).unwrap().supported_subtotal,
                fixed.iter().sum::<u128>() + (s as u128 + 1) * guard.iter().sum::<u128>()
                    + s as u128 * step.iter().sum::<u128>());
        }
    }
    check(&noop);
}

#[test]
fn typed_rows_and_disjoint_supported_subtotal() {
    let noop = |_: MutationEvent| {};
    let fixed = fixed_rows(&noop);
    let step = step_rows(&noop);
    for rows in [&fixed[..], GUARD_ROWS, &step[..]] {
        assert_eq!(q::fold(rows), Ok(independent_sum(rows)));
    }
    let observer = q::call::<(&mut (), (MutationEvent,)), ()>("observer", false);
    let vacant = fixed.iter().find(|row| row.id == "Vacant.FnMut").unwrap();
    assert_eq!(vacant.kvp, observer.kvp);
    assert_eq!(vacant.cells, observer.cells);
    assert_eq!(vacant.cells[0].layout[0], size_of::<(&mut (), (MutationEvent,))>());
    let take = fixed.iter().filter(|row| row.kind == "transfer"
        && row.id.starts_with("replace.")).map(|row| row.kvp[2]).sum::<u128>();
    assert_eq!(take, 2 * size_of::<Option<Row>>() as u128);
    let swaps = step.iter().filter(|row| row.kind == "transfer")
        .map(|row| row.kvp[2]).sum::<u128>();
    assert_eq!(swaps, 6 * size_of::<Row>() as u128);
    let mut ids = std::collections::BTreeSet::new();
    for row in fixed.iter().chain(GUARD_ROWS).chain(&step) {
        assert!(ids.insert(row.id), "overlapping supported site {}", row.id);
    }
    for s in 0..16 {
        let quoted = quote(path(15, 15 - s, 16)).unwrap();
        assert_eq!(quoted.supported_subtotal, independent_sum(&fixed)
            + (s as u128 + 1) * independent_sum(GUARD_ROWS)
            + s as u128 * independent_sum(&step));
        assert!(!quoted.unresolved_visits.is_empty());
        assert_eq!(quoted.unresolved_visits.iter().find(|(id, _)|
            *id == "while greater-than predicate and operand work").unwrap().1,
            s as u128 + 1);
    }
}

#[test]
fn inventory_boundaries_overflow_and_refusals() {
    let zero = quote(path(0, 0, 1)).unwrap();
    assert_eq!(zero.inventory.swaps, 0);
    assert_eq!(zero.inventory.guards, 1);
    assert_eq!(zero.inventory.vacant_emits, 1);
    assert_eq!(zero.inventory.usage_updates, 0);
    for site in [
        "replace Option<Row> read intrinsic/precondition interiors, excluding charged read transfer",
        "replace Option<Row> write intrinsic/precondition interiors, excluding charged write transfer",
    ] {
        assert_eq!(zero.unresolved_visits.iter().find(|(id, _)| *id == site)
            .map(|(_, visits)| *visits), Some(1), "{site}");
    }
    for n in [0, 1, 2, 7, usize::MAX - 1] {
        for rank in [0, n / 2, n] {
            let i = inventory(path(n, rank, n + 1)).unwrap();
            let s = (n - rank) as u128;
            assert_eq!(i.index_minus_one_evaluations, 2 * s);
            assert_eq!(i.checked_mutable_places, 2 * s);
            assert_eq!(i.swap_row_transfer_ports, 6 * s);
            assert_eq!(i.nonoverlapping_copies, 2 * s);
            assert_eq!(i.overlapping_copies, s);
            assert_eq!(i.guards, s + 1);
        }
    }
    for bad in [
        path(0, 0, 0), path(1, 0, 1), path(1, 2, 2),
        Path { occupied: true, ..path(0, 0, 1) },
        Path { incoming_some: false, ..path(0, 0, 1) },
    ] {
        assert_eq!(quote(bad), Err(Failure::InvalidPath));
    }
    assert!(quote(Path { usage_work: u128::MAX, ..path(1, 1, 2) }).is_ok());
    assert_eq!(quote(Path { usage_work: u128::MAX, ..path(1, 0, 2) }),
        Err(Failure::UsageOverflow));
    let overflow = Err(Failure::Arithmetic(QuoteError::Overflow));
    assert_eq!(inventory_for_swaps(u128::MAX), overflow);
    assert_eq!(inventory_for_swaps(u128::MAX / 6 + 1), overflow);
    for (f, g, t, s) in [
        (0, 0, 0, u128::MAX), (0, 2, 0, u128::MAX / 2),
        (0, 0, 2, u128::MAX / 2 + 1), (u128::MAX, 1, 0, 0),
    ] {
        assert_eq!(compose(f, g, t, s), Err(Failure::Arithmetic(QuoteError::Overflow)));
    }
}

#[test]
fn actual_vacant_insert_matches_inventory_without_search_in_subtotal() {
    // Exercise real insert_observed; telemetry is a witness only, not the priced
    // observer. The quote monomorphization remains the captureless no-op.
    for rank in 0..=3 {
        let mut registry = SortedRegistry::<Value>::new(4).unwrap();
        let mut setup = Usage::default();
        for (index, key) in ["b", "d", "f"].into_iter().enumerate() {
            registry.insert(&mut Some((key.into(), (index, 0, 0))), &mut setup).unwrap();
        }
        let backing = registry.rows.as_ptr();
        let mut incoming: Option<Row> = Some((["a", "c", "e", "g"][rank].into(), (9, 8, 7)));
        let key_backing = incoming.as_ref().unwrap().0.as_ptr();
        let mut events = Vec::new();
        let mut usage = Usage::default();
        assert_eq!(registry.insert_observed(&mut incoming, &mut usage,
            &mut |event| events.push(event)), Ok(None));
        let i = quote(path(3, rank, 4)).unwrap().inventory;
        let start = events.iter().position(|e| *e == MutationEvent::Vacant(rank)).unwrap();
        let commit = &events[start..];
        assert_eq!(commit.len() as u128, 1 + i.swaps);
        for (offset, event) in commit[1..].iter().enumerate() {
            assert_eq!(*event, MutationEvent::Swap(2 - offset, 3 - offset));
        }
        assert!(incoming.is_none());
        assert_eq!(registry.rows.as_ptr(), backing);
        assert_eq!(registry.rows[rank].0.as_ptr(), key_backing);
        assert_eq!(registry.rows[rank].1, (9, 8, 7));
        assert_eq!(registry.rows.len(), 4);
        assert_eq!(registry.capacity(), 4);
        // Comparator contributes work separately; don't infer commit cost from
        // total Usage or conflate structural telemetry with a typed tariff.
        let comparator_work = events.iter().filter(|e| matches!(e,
            MutationEvent::ComparatorCall | MutationEvent::BytePair)).count() as u128;
        assert_eq!(usage.work - comparator_work, i.usage_updates);
    }
}

#[test]
fn scoped_source_seams_remain_the_audited_path() {
    let source = include_str!("bounded_index_flat_registry.rs");
    assert!(source.contains("self.insert_observed(incoming, usage, &mut |_| {})"));
    assert!(source.contains("assert!(rows.len() < rows.capacity());\n        rows.push(incoming.take().expect(\"staged initialized row\"));"));
    let begin = source.find("        if self.rows.len() == self.rows.capacity() {\n            emit(MutationEvent::FullMiss);").unwrap();
    let end = source[begin..].find("\n    }\n").unwrap() + begin;
    assert_eq!(&source[begin..end], r#"        if self.rows.len() == self.rows.capacity() {
            emit(MutationEvent::FullMiss);
            return Err(Error::Capacity);
        }
        initialized_pairs::push_from(&mut self.rows, incoming);
        emit(MutationEvent::Vacant(rank));
        let mut index = self.rows.len() - 1;
        while index > rank {
            self.rows.swap(index - 1, index);
            emit(MutationEvent::Swap(index - 1, index));
            usage.step();
            index -= 1;
        }
        Ok(None)"#);
    assert!(include_str!("bounded_index.rs").contains(
        "pub(crate) fn step(&mut self) {\n        self.work += 1;\n    }"));
}
