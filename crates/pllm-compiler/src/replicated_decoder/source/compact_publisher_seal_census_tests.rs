//! Test-only authorization for the private seal header census, not the seal callback.

use super::seal_headers::{quote_headers, walk_headers, CensusError, HeaderQuote, HeaderTotals, Shape};
use super::{Collection, SourceCollector};
use crate::original_source;
use std::{mem::size_of, slice};

fn with_test_authorization(
    n: usize,
    authorize: impl FnOnce(HeaderQuote) -> bool,
    walk: impl FnOnce() -> Result<HeaderTotals, CensusError>,
) -> Result<HeaderTotals, CensusError> {
    let quote = quote_headers(n).ok_or(CensusError::QuoteOverflow)?;
    if !authorize(quote) {
        return Err(CensusError::Refused);
    }
    walk()
}

fn observe(
    shapes: &[Shape],
    authorize: impl FnOnce(HeaderQuote) -> bool,
    walk: impl FnOnce(&[Shape]) -> Result<HeaderTotals, CensusError>,
) -> Result<HeaderTotals, CensusError> {
    with_test_authorization(shapes.len(), authorize, || walk(shapes))
}

pub(super) fn check_installed_header_debit(owner: &SourceCollector<Collection>, one_short: bool) {
    let shapes = &owner.payload().unwrap().shapes;
    let (original, [controller, _, _]) = owner.seal_census_parts_for_test();
    let work = quote_headers(shapes.len()).unwrap().through_overflow.total_work().unwrap();
    let (used, limit, burned) = original.append_ledger_for_test().unwrap();
    assert!(!burned);
    let remaining = work.checked_sub(u64::from(one_short)).unwrap();
    let before = limit.checked_sub(remaining).unwrap();
    // Test prefill only. Neither quote setup nor retirement is funded here.
    original.prepay_compiler_metadata(controller, before.checked_sub(used).unwrap()).unwrap();
    assert_eq!(original.append_ledger_for_test().unwrap(), (before, limit, false));

    let mut walks = 0;
    // Do not enter the seal phase. Preserve the typed debit refusal and only
    // enter the actual census after the same-root controller admits its work.
    let result = original.prepay_compiler_metadata(controller, work).map(|()| {
        assert_eq!(original.append_ledger_for_test().unwrap(), (before + work, limit, false));
        walks += 1;
        walk_headers(shapes)
    });
    if one_short {
        assert_eq!(result, Err(original_source::Error::Work));
        assert_eq!(walks, 0);
        assert_eq!(original.append_ledger_for_test().unwrap(), (before, limit, true));
        assert_eq!(original.prepay_compiler_metadata(controller, 0), Err(original_source::Error::Burned));
        assert_eq!(original.append_ledger_for_test().unwrap(), (before, limit, true));
    } else {
        assert_eq!(result, Ok(Ok(HeaderTotals {
            key_bytes: shapes.iter().map(|(key, _)| key.len()).sum(),
            dimensions: shapes.iter().map(|(_, shape)| shape.len()).sum(),
        })));
        assert_eq!(walks, 1);
        let (after, after_limit, burned) = original.append_ledger_for_test().unwrap();
        assert_eq!((after, after_limit, burned), (limit, limit, false));
        assert_eq!(after.checked_sub(before), Some(work));
    }
}

#[test]
fn census_depends_on_header_sizes_not_values() {
    let left = [("é".into(), vec![usize::MAX, 2]), ("x".into(), vec![])];
    let right = [("ZZ".into(), vec![0, 0]), ("q".into(), vec![])];
    let expected_quote = quote_headers(2).unwrap();
    for shapes in [&left, &right] {
        assert_eq!(
            observe(shapes, |quote| quote == expected_quote, walk_headers),
            Ok(HeaderTotals {
                key_bytes: 3,
                dimensions: 2,
            }),
        );
    }
}

#[test]
fn census_uses_actual_slice_cardinality_including_empty() {
    // Derive expected layouts from walk_headers, not the quote reducer. Empty
    // takes 16 nominal endpoints and two calls (20 visits); each header adds 31
    // endpoints and five calls (41 visits), including its Some advance.
    type WalkResult = Result<HeaderTotals, CensusError>;
    let next = 2 * (size_of::<&mut slice::Iter<'_, Shape>>() + size_of::<Option<&Shape>>())
        + size_of::<bool>();
    let entry = 4 * size_of::<&[Shape]>()
        + 3 * size_of::<slice::Iter<'_, Shape>>()
        + size_of::<HeaderTotals>();
    let terminal = next + size_of::<HeaderTotals>() + 2 * size_of::<WalkResult>();
    // Per field: projected len receiver and both call endpoints, two len
    // outputs, four checked_add inputs, one Some binding, two Option outputs,
    // and the match. Repeat for key and shape, then include the Some advance.
    let header = 3 * (size_of::<&String>() + size_of::<&Vec<usize>>())
        + 2 * (7 * size_of::<usize>() + 2 * size_of::<Option<usize>>() + size_of::<bool>())
        + next;
    let tail = size_of::<CensusError>() + 2 * size_of::<WalkResult>();

    let assert_quote = |q: HeaderQuote, n: usize, calls: u64, visits: u64| {
        let bytes = entry + n * header + terminal;
        // V_E=10, V_I=41, V_T=10, V_F=3. Apply 2*B*(V+1) to each region,
        // not to the combined control bytes and visits. D is zero throughout.
        let potential = u64::try_from(22 * entry + n * 84 * header + 22 * terminal).unwrap();
        let tail_potential = u64::try_from(8 * tail).unwrap();
        assert_eq!(q.success.helper_calls, calls);
        assert_eq!(q.success.visits, visits);
        assert_eq!(q.success.control_bytes, bytes);
        assert_eq!(q.success.potential_bytes, potential);
        assert_eq!(q.success.total_work(), Some(calls + visits + potential));
        assert_eq!(q.through_overflow.helper_calls, calls);
        assert_eq!(q.through_overflow.visits, visits + 6);
        assert_eq!(q.through_overflow.control_bytes, bytes + 2 * tail);
        assert_eq!(q.through_overflow.potential_bytes, potential + 2 * tail_potential);
        assert_eq!(
            q.through_overflow.total_work(),
            Some(calls + visits + potential + 2 * (3 + tail_potential)),
        );
    };

    let shapes = [(String::new(), vec![]), ("abc".into(), vec![9])];
    for (slice, key_bytes, dimensions, calls, visits) in [
        (&shapes[..0], 0, 0, 2, 20),
        (&shapes[1..], 3, 1, 7, 61),
        (&shapes[..], 3, 1, 12, 102),
    ] {
        assert_eq!(
            observe(
                slice,
                |q| {
                    assert_quote(q, slice.len(), calls, visits);
                    true
                },
                walk_headers,
            ),
            Ok(HeaderTotals {
                key_bytes,
                dimensions,
            }),
        );
    }

    // Arithmetic-only check for the nominal 290-header case.
    let q = quote_headers(290).unwrap();
    assert_quote(q, 290, 1_452, 11_910);
    if (entry, header, terminal, tail) == (128, 259, 97, 49) {
        assert_eq!(q.through_overflow.potential_bytes, 6_314_974);
        assert_eq!(q.through_overflow.total_work(), Some(6_328_342));
    }
}

#[test]
fn quote_overflow_precedes_authorization_and_walk() {
    // Arithmetic-only inputs that overflow checked region scaling. Neither
    // count stands for a fabricated slice or owner.
    for n in [usize::MAX, usize::MAX / 2] {
        assert_eq!(
            with_test_authorization(
                n,
                |_| panic!("overflow must not reach authorization"),
                || panic!("overflow must not reach the slice walk"),
            ),
            Err(CensusError::QuoteOverflow),
        );
    }
}

#[test]
fn test_authorizer_can_refuse_before_observation() {
    let shapes = [("not observed".into(), vec![usize::MAX])];
    assert_eq!(
        observe(
            &shapes,
            |q| {
                assert_eq!(q, quote_headers(1).unwrap());
                false
            },
            |_| panic!("refusal must not reach the slice walk"),
        ),
        Err(CensusError::Refused),
    );
}
