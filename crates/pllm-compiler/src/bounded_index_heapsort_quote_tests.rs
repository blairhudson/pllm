//! Method-neutral source-event envelope for executing `heapsort`, not the
//! finite `sort_body` quote for evaluating `sort_comparison_bound`.
//!
//! These counts are logical visits, not a typed tariff or admission debit.
//! Typed comparator-closure, slice-swap and `Usage::step` body fees are
//! unavailable here. The direct step count counts calls, not their body cost,
//! and excludes any work charged by the comparator.

use super::{Error, Usage, checked_add, checked_mul, heapsort, search_comparison_bound};
use std::cmp::Ordering;

#[derive(Debug, Eq, PartialEq)]
struct DriverEvents {
    build: u128,
    extract: u128,
    sifts: u128,
    build_guards: u128,
    extract_guards: u128,
    len_calls: u128,
}

#[derive(Debug, Eq, PartialEq)]
struct WorkEnvelope {
    sift_iterations: u128,
    right_comparisons: u128,
    comparisons: u128,
    swaps: u128,
    direct_steps: u128,
    sift_guards: u128,
}

fn driver_envelope(n: usize) -> Result<(DriverEvents, WorkEnvelope), Error> {
    let build = (n / 2) as u128;
    let extract = n.saturating_sub(1) as u128;
    let sifts = checked_add(build, extract)?;
    let driver = DriverEvents {
        build,
        extract,
        sifts,
        build_guards: checked_add(build, 1)?,
        extract_guards: checked_add(extract, 1)?,
        len_calls: 2,
    };
    // For nonempty input, bit width minus one is floor(log2(n)).
    // An entered iteration has a child, even if it breaks before descending.
    // Each continuing iteration descends one level, so there are at most H
    // entered iterations per sift, including a possible final break.
    let height = if n == 0 {
        0
    } else {
        search_comparison_bound(n)
            .checked_sub(1)
            .ok_or(Error::Overflow)?
    };
    Ok((driver, work_envelope(sifts, height, extract)?))
}

fn work_envelope(sifts: u128, height: u128, extract: u128) -> Result<WorkEnvelope, Error> {
    let iterations = checked_mul(sifts, height)?;
    // Each entered iteration makes one root comparison, may make one right
    // comparison, and may swap. Each extraction adds one unconditional swap.
    // Each comparison and swap has one direct step. Each sift has at most one
    // extra guard beyond its entered iterations (none when it breaks).
    Ok(WorkEnvelope {
        sift_iterations: iterations,
        right_comparisons: iterations,
        comparisons: checked_mul(2, iterations)?,
        swaps: checked_add(iterations, extract)?,
        direct_steps: checked_add(checked_mul(3, iterations)?, extract)?,
        sift_guards: checked_add(iterations, sifts)?,
    })
}

#[test]
fn heapsort_item_is_pinned() {
    let source = include_str!("bounded_index.rs");
    let start = source.find("pub(crate) fn heapsort<T>(").unwrap();
    let (item, _) = source[start..]
        .split_once("\npub(crate) fn sort_comparison_bound(")
        .unwrap();
    assert_eq!(
        item,
        r#"pub(crate) fn heapsort<T>(
    items: &mut [T],
    usage: &mut Usage,
    mut compare: impl FnMut(&T, &T, &mut Usage) -> Ordering,
) {
    fn sift<T>(
        items: &mut [T],
        state: &mut SortState,
        usage: &mut Usage,
        compare: &mut impl FnMut(&T, &T, &mut Usage) -> Ordering,
    ) {
        while state.root < state.end / 2 {
            state.child = 2 * state.root + 1;
            if state.child + 1 < state.end {
                usage.comparisons += 1;
                usage.step();
                if compare(&items[state.child], &items[state.child + 1], usage).is_lt() {
                    state.child += 1;
                }
            }
            usage.comparisons += 1;
            usage.step();
            if !compare(&items[state.root], &items[state.child], usage).is_lt() {
                break;
            }
            items.swap(state.root, state.child);
            usage.step();
            state.root = state.child;
        }
    }
    let mut state = SortState {
        root: items.len() / 2,
        child: 0,
        end: items.len(),
    };
    while state.root > 0 {
        let root = state.root - 1;
        state.root = root;
        sift(items, &mut state, usage, &mut compare);
        state.root = root;
    }
    while state.end > 1 {
        state.end -= 1;
        items.swap(0, state.end);
        usage.step();
        state.root = 0;
        sift(items, &mut state, usage, &mut compare);
    }
}
"#,
    );
}

#[test]
fn heapsort_envelope_zero_tiny_bit_width_and_overflow() {
    for n in [0, 1] {
        assert_eq!(search_comparison_bound(n), n as u128);
        assert_eq!(
            driver_envelope(n).unwrap(),
            (
                DriverEvents {
                    build: 0,
                    extract: 0,
                    sifts: 0,
                    build_guards: 1,
                    extract_guards: 1,
                    len_calls: 2,
                },
                WorkEnvelope {
                    sift_iterations: 0,
                    right_comparisons: 0,
                    comparisons: 0,
                    swaps: 0,
                    direct_steps: 0,
                    sift_guards: 0,
                },
            ),
        );
    }
    assert_eq!(
        driver_envelope(2).unwrap(),
        (
            DriverEvents {
                build: 1,
                extract: 1,
                sifts: 2,
                build_guards: 2,
                extract_guards: 2,
                len_calls: 2,
            },
            WorkEnvelope {
                sift_iterations: 2,
                right_comparisons: 2,
                comparisons: 4,
                swaps: 3,
                direct_steps: 7,
                sift_guards: 4,
            },
        ),
    );
    for bit in 1..usize::BITS {
        let power = 1usize << bit;
        for (n, width) in [(power - 1, bit), (power, bit + 1), (power + 1, bit + 1)] {
            assert_eq!(search_comparison_bound(n), u128::from(width), "n={n}");
            let (driver, work) = driver_envelope(n).unwrap();
            assert_eq!(
                work.sift_iterations,
                driver.sifts * u128::from(width - 1),
                "n={n}",
            );
        }
    }
    // Wide arithmetic keeps the combined count valid past usize::MAX.
    assert_eq!(search_comparison_bound(usize::MAX), u128::from(usize::BITS));
    let (driver, work) = driver_envelope(usize::MAX).unwrap();
    assert!(driver.sifts > usize::MAX as u128);
    assert_eq!(
        work.sift_iterations / driver.sifts,
        u128::from(usize::BITS - 1),
    );

    // Real usize lengths fit on supported targets; drive the same checked
    // composition with synthetic operands to exercise refusal without allocation.
    assert_eq!(work_envelope(u128::MAX, 2, 0), Err(Error::Overflow));
    assert_eq!(work_envelope(u128::MAX / 2 + 1, 1, 0), Err(Error::Overflow));
    assert_eq!(work_envelope(u128::MAX / 3 + 1, 1, 0), Err(Error::Overflow));
    assert_eq!(work_envelope(1, 1, u128::MAX), Err(Error::Overflow));
    assert_eq!(work_envelope(1, 1, u128::MAX - 1), Err(Error::Overflow));
}

fn assert_meter(driver: &DriverEvents, work: &WorkEnvelope, callbacks: usize, usage: Usage) {
    assert_eq!(usage.comparisons, callbacks as u128);
    assert!(usage.comparisons <= work.comparisons);
    assert!(usage.work <= work.direct_steps);
    // The callback does not meter itself. The pinned item gives one step per
    // comparison and one per swap, so the difference observes total swaps.
    let swaps = usage.work.checked_sub(usage.comparisons).unwrap();
    assert!((driver.extract..=work.swaps).contains(&swaps));
    assert!(swaps - driver.extract <= usage.comparisons);
    // No branch-specific counts (right comparisons, iterations, or guards)
    // are observed through Usage.
}

#[test]
fn heapsort_envelope_exhausts_small_comparison_tapes() {
    fn visit(n: usize, driver: &DriverEvents, work: &WorkEnvelope, tape: &mut Vec<Ordering>) {
        let mut items: Vec<_> = (0..n).collect();
        let mut usage = Usage::default();
        let mut calls = 0;
        heapsort(&mut items, &mut usage, |_, _, _| {
            let next = tape.get(calls).copied();
            calls += 1;
            assert!(calls as u128 <= work.comparisons, "n={n}, tape={tape:?}");
            // Complete this probe without unwinding. If another comparison was
            // requested, replay the prefix with each possible next outcome.
            next.unwrap_or(Ordering::Equal)
        });
        assert_meter(driver, work, calls, usage);
        assert!(calls >= tape.len());
        if calls > tape.len() {
            for next in [Ordering::Less, Ordering::Equal, Ordering::Greater] {
                tape.push(next);
                visit(n, driver, work, tape);
                tape.pop();
            }
        }
    }

    for n in 0..=4 {
        let (driver, work) = driver_envelope(n).unwrap();
        visit(n, &driver, &work, &mut Vec::new());
    }
}

#[test]
fn heapsort_envelope_meters_lawful_sorted_permutations() {
    for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33] {
        let (driver, work) = driver_envelope(n).unwrap();
        for mode in 0..4 {
            let input: Vec<_> = (0..n)
                .map(|id| {
                    let key = match mode {
                        0 => id,
                        1 => n - id,
                        2 => 0,
                        _ => (id * 7) % 5,
                    };
                    (key, id)
                })
                .collect();
            let mut items = input.clone();
            let mut usage = Usage::default();
            let mut calls = 0;
            heapsort(&mut items, &mut usage, |a, b, _| {
                calls += 1;
                a.0.cmp(&b.0)
            });
            assert_meter(&driver, &work, calls, usage);
            assert!(items.windows(2).all(|pair| pair[0].0 <= pair[1].0));
            items.sort_unstable_by_key(|row| row.1);
            assert_eq!(items, input, "n={n}, mode={mode}");
        }
    }
}
