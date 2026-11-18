use super::*;
use std::{mem::{align_of_val, size_of_val}, string::FromUtf8Error};

// Independent arithmetic: no production row/profile builder supplies expected
// values. Arrays here enumerate the actual typed endpoints, not byte surrogates.
fn nominal<T>() -> (usize, usize) { (size_of::<T>(), align_of::<T>()) }

fn expected_profile(slots: &[(usize, usize)]) -> Profile {
    Profile {
        bytes: slots.iter().map(|x| x.0).try_fold(0usize, usize::checked_add).unwrap(),
        max_size: slots.iter().map(|x| x.0).max().unwrap_or(0),
        max_align: slots.iter().map(|x| x.1).max().unwrap_or(1),
    }
}

fn expected_call(slots: &[(usize, usize)]) -> Row {
    let profile = expected_profile(slots);
    Row { price: Price { k: 1, v: 0, p: 2 * profile.bytes as u128 }, profile }
}

fn expected_ctl(slots: &[(usize, usize)], events: u128) -> Row {
    let profile = expected_profile(slots);
    Row { price: Price { k: 0, v: events, p: 2 * profile.bytes as u128 * (events + 1) }, profile }
}

fn expected_union(rows: &[Row]) -> Row {
    Row {
        price: Price {
            k: rows.iter().map(|r| r.price.k).try_fold(0u128, u128::checked_add).unwrap(),
            v: rows.iter().map(|r| r.price.v).try_fold(0u128, u128::checked_add).unwrap(),
            p: rows.iter().map(|r| r.price.p).try_fold(0u128, u128::checked_add).unwrap(),
        },
        profile: Profile {
            bytes: rows.iter().map(|r| r.profile.bytes).try_fold(0usize, usize::checked_add).unwrap(),
            max_size: rows.iter().map(|r| r.profile.max_size).max().unwrap_or(0),
            max_align: rows.iter().map(|r| r.profile.max_align).max().unwrap_or(1),
        },
    }
}

fn result_slots<T, E>() -> [(usize, usize); 5] {
    [nominal::<T>(), nominal::<Option<T>>(), nominal::<Result<T, E>>(),
        nominal::<ControlFlow<Result<Infallible, E>, T>>(), nominal::<Result<Infallible, E>>()]
}

fn option_slots<T>() -> [(usize, usize); 4] {
    [nominal::<T>(), nominal::<Option<T>>(),
        nominal::<ControlFlow<Option<Infallible>, T>>(), nominal::<Option<Infallible>>()]
}

fn check_primitives<A, T, E>() {
    let arguments = [nominal::<A>(), nominal::<A>(), nominal::<T>(), nominal::<T>()];
    assert_eq!(slot::<T>(), expected_profile(&[nominal::<T>()]));
    assert_eq!(end::<A, T>().unwrap(), expected_profile(&arguments));
    assert_eq!(errors::<T, E>().unwrap(), expected_profile(&result_slots::<T, E>()));
    assert_eq!(option_errors::<T>().unwrap(), expected_profile(&option_slots::<T>()));
    let plain_expected = expected_union(&[
        expected_call(&arguments), expected_ctl(&[nominal::<A>(), nominal::<T>()], 2),
    ]);
    let edge_expected = expected_union(&[
        expected_call(&[nominal::<A>(), nominal::<A>(),
            nominal::<Result<T, E>>(), nominal::<Result<T, E>>()]),
        expected_ctl(&result_slots::<T, E>(), 5),
    ]);
    let option_expected = expected_union(&[
        expected_call(&[nominal::<A>(), nominal::<A>(), nominal::<Option<T>>(), nominal::<Option<T>>()]),
        expected_ctl(&option_slots::<T>(), 5),
    ]);
    assert_eq!(plain::<A, T>().unwrap(), plain_expected);
    assert_eq!(edge::<A, T, E>().unwrap(), edge_expected);
    assert_eq!(option_edge::<A, T>().unwrap(), option_expected);
    assert_eq!(cell::<T>().unwrap(), expected_ctl(&[nominal::<T>()], 1));
    assert_eq!(branch().unwrap(), expected_ctl(&[nominal::<bool>()], 1));
    assert_eq!(finish::<T, E>().unwrap(),
        expected_ctl(&[nominal::<T>(), nominal::<Result<T, E>>()], 2));
    for row in [plain_expected, edge_expected, option_expected] {
        assert_eq!(row.price.total().unwrap(), row.price.k + row.price.v + row.price.p);
    }
}

#[test]
fn projection_quote_rows_match_independent_typed_endpoints() {
    use super::super::{ChildStage, Pair, ProjectionError, ProjectionOwners};
    use crate::bounded_index::{Error, ExactBuffer};
    check_primitives::<(), (), Infallible>();
    check_primitives::<(usize,), usize, Error>();
    check_primitives::<(&mut ExactBuffer<Pair>, Pair), (), Pair>();
    check_primitives::<(ExactBuffer<u8>,), Box<[u8]>, Error>();
    check_primitives::<(ExactBuffer<usize>,), Box<[usize]>, ProjectionError>();
    check_primitives::<(Vec<u8>,), String, FromUtf8Error>();
    check_primitives::<(&mut ChildStage, ChildStage), ChildStage, ProjectionError>();
    check_primitives::<(), (ProjectionOwners, usize), ProjectionError>();
    check_primitives::<(Box<[Pair]>,), Vec<Pair>, ProjectionError>();
}

#[repr(align(64))]
struct AlignedZst;

#[test]
fn projection_quote_rows_preserve_nominal_alignment_and_lexical_occurrences() {
    check_primitives::<(AlignedZst,), AlignedZst, AlignedZst>();
    let zero = slot::<AlignedZst>();
    assert_eq!(zero, Profile { bytes: 0, max_size: 0, max_align: 64 });
    assert_eq!(profiles([zero, slot::<u8>()]).unwrap(),
        expected_profile(&[nominal::<AlignedZst>(), nominal::<u8>()]));
    let row = plain::<(&str,), Option<usize>>().unwrap();
    let distinct = times(row, 3).unwrap();
    let repeated = repeat(row, 3).unwrap();
    assert_eq!(distinct.price, repeated.price);
    assert_eq!(distinct.profile, expected_union(&[row, row, row]).profile);
    assert_eq!(repeated.profile, row.profile);
    assert_eq!(union([row, row, row]).unwrap(), distinct);
    let inactive = repeat(row, 0).unwrap();
    assert_eq!(inactive.price, Price { k: 0, v: 0, p: 0 });
    assert_eq!(inactive.profile, row.profile);
    assert_eq!(times(row, 0).unwrap(), EMPTY_ROW);
    assert_eq!(times(cell::<AlignedZst>().unwrap(), 2).unwrap().profile, zero);
    assert_eq!(profiles([]).unwrap(), EMPTY_PROFILE);
    assert_eq!(union([]).unwrap(), EMPTY_ROW);
    assert_eq!(profile_times(zero, 0).unwrap(), EMPTY_PROFILE);
    for events in [0, 1, 2, 5, 19] {
        let members = [nominal::<AlignedZst>(), nominal::<usize>(), nominal::<bool>()];
        let profile = profiles([slot::<AlignedZst>(), slot::<usize>(), slot::<bool>()]).unwrap();
        assert_eq!(call(profile).unwrap(), expected_call(&members));
        assert_eq!(ctl(profile, events).unwrap(), expected_ctl(&members, events));
    }
}

#[test]
fn projection_quote_rows_option_and_from_boundaries_are_distinct() {
    use super::super::ProjectionError;
    use crate::bounded_index::Error;
    fn conversion<X, Y, F>(item: F)
    where F: FnOnce(X) -> Y,
    {
        // Calls below supply direct From/enum-constructor items only. A ZST
        // check alone would not establish that semantic API precondition.
        assert_eq!(size_of_val(&item), 0);
        assert_eq!(align_of_val(&item), 1);
        let expected = expected_union(&[
            expected_call(&[nominal::<(X,)>(), nominal::<(X,)>(), nominal::<Y>(), nominal::<Y>()]),
            expected_ctl(&[nominal::<(X,)>(), nominal::<Y>()], 2),
            expected_ctl(&[(size_of_val(&item), align_of_val(&item))], 1),
        ]);
        assert_eq!(slot_of(&item), expected_profile(&[(size_of_val(&item), align_of_val(&item))]));
        assert_eq!(from_conversion::<X, Y, F>(&item).unwrap(), expected);
    }
    conversion::<Error, ProjectionError, _>(<ProjectionError as From<Error>>::from);
    conversion::<&'static str, ProjectionError, _>(<ProjectionError as From<&'static str>>::from);
    conversion::<Error, ProjectionError, _>(ProjectionError::Storage);
    let option = option_errors::<String>().unwrap();
    let result = errors::<String, FromUtf8Error>().unwrap();
    assert_eq!(option, expected_profile(&option_slots::<String>()));
    assert_eq!(result, expected_profile(&result_slots::<String, FromUtf8Error>()));
    assert_ne!(option.bytes, result.bytes, "owning UTF-8 error cannot become an Option residual");
}

#[test]
fn projection_quote_rows_infer_actual_closure_abi_without_fn_pointers() {
    use super::super::ShapeSpec;
    fn witness<F>(name: &str, closure: &F, expected: (usize, usize)) {
        assert_eq!((size_of_val(closure), align_of_val(closure)), expected, "{name}: capture ABI");
        assert_eq!(slot_of(closure), expected_profile(&[expected]), "{name}: nominal slot");
    }
    let spec = ShapeSpec { dims: [3, 5], rank: 2 };
    let dimensions = |i: usize| spec.dims[i];
    witness("dimensions", &dimensions, nominal::<&[usize; 2]>());
    let name = "borrowed-λ";
    let bytes = |i: usize| name.as_bytes()[i];
    // as_bytes borrows the str referent through the shared reference. Precise
    // capture truncates at that shared dereference: the retained borrow is
    // &str (data + length), not &&str (a thin pointer to the local reference).
    // Thus this target's witness is 16-byte/8-aligned, not 8-byte/8-aligned.
    witness("bytes", &bytes, nominal::<&str>());
    let last = 13usize;
    let bias_dimension = |_: usize| last;
    witness("bias_dimension", &bias_dimension, nominal::<&usize>());
    let no_capture = |value: usize| value;
    witness("no_capture", &no_capture, (0, 1));
    let capture = 7usize;
    let captured_move = move |value: usize| value + capture;
    witness("captured_move", &captured_move, nominal::<usize>());
    // Callback arguments retain their actual borrowed receiver and full tuple;
    // the capture's own cell is independent of callback argument/result cells.
    fn callback<T, F: FnMut(usize) -> T>(_: &F) {
        assert_eq!(plain::<(&mut F, usize), T>().unwrap(), expected_union(&[
            expected_call(&[nominal::<(&mut F, usize)>(), nominal::<(&mut F, usize)>(),
                nominal::<T>(), nominal::<T>()]),
            expected_ctl(&[nominal::<(&mut F, usize)>(), nominal::<T>()], 2),
        ]));
    }
    callback(&dimensions);
    callback(&bytes);
    callback(&bias_dimension);
    callback(&no_capture);
}

#[test]
fn projection_quote_rows_checked_overflow_has_no_saturation_or_fallback() {
    const OVERFLOW: ArithmeticError = ArithmeticError::Overflow;
    assert_eq!(add(u128::MAX, 1), Err(OVERFLOW));
    assert_eq!(mul(u128::MAX, 2), Err(OVERFLOW));
    assert_eq!(bytes_add(usize::MAX, 1), Err(OVERFLOW));
    assert_eq!(bytes_mul(usize::MAX, 2), Err(OVERFLOW));
    assert_eq!(Price { k: u128::MAX, v: 1, p: 0 }.total(), Err(OVERFLOW));
    assert_eq!(Price { k: 0, v: u128::MAX, p: 1 }.total(), Err(OVERFLOW));
    assert_eq!(profiles([Profile { bytes: usize::MAX, ..slot::<u8>() }, slot::<u8>()]), Err(OVERFLOW));
    assert_eq!(profile_times(Profile { bytes: usize::MAX, ..slot::<u8>() }, 2), Err(OVERFLOW));
    assert_eq!(ctl(slot::<u8>(), u128::MAX), Err(OVERFLOW));
    assert_eq!(ctl(slot::<u8>(), u128::MAX / 2), Err(OVERFLOW));
    let one = Row { price: Price { k: 1, v: 1, p: 1 }, profile: slot::<u8>() };
    for price in [Price { k: u128::MAX, v: 0, p: 0 },
        Price { k: 0, v: u128::MAX, p: 0 }, Price { k: 0, v: 0, p: u128::MAX }] {
        let huge = Row { price, profile: EMPTY_PROFILE };
        assert_eq!(union([huge, one]), Err(OVERFLOW));
        assert_eq!(repeat(huge, 2), Err(OVERFLOW));
        assert_eq!(times(huge, 2), Err(OVERFLOW));
    }
    let layout_huge = Row { price: Price { k: 0, v: 0, p: 0 },
        profile: Profile { bytes: usize::MAX, ..slot::<u8>() } };
    assert_eq!(union([layout_huge, one]), Err(OVERFLOW));
    assert_eq!(times(layout_huge, 2), Err(OVERFLOW));
    assert_eq!(repeat(layout_huge, 2).unwrap().profile, layout_huge.profile);
    assert_eq!(repeat(one, 0).unwrap().profile, slot::<u8>());
}

#[test]
fn projection_quote_rows_are_const_evaluated_including_refusals() {
    use super::super::ProjectionError;
    use crate::bounded_index::Error;
    const PLAIN: Result<Row, ArithmeticError> = plain::<(&'static str,), usize>();
    const EDGE: Result<Row, ArithmeticError> = edge::<(Vec<u8>,), String, FromUtf8Error>();
    const OPTION: Result<Row, ArithmeticError> = option_edge::<(usize,), usize>();
    const REFUSAL: Result<Row, ArithmeticError> = ctl(slot::<usize>(), u128::MAX);
    const CONVERSION: Result<Row, ArithmeticError> =
        from_conversion::<Error, ProjectionError, _>(&<ProjectionError as From<Error>>::from);
    assert_eq!(PLAIN, plain::<(&str,), usize>());
    assert_eq!(EDGE, edge::<(Vec<u8>,), String, FromUtf8Error>());
    assert_eq!(OPTION, option_edge::<(usize,), usize>());
    assert_eq!(REFUSAL, Err(ArithmeticError::Overflow));
    assert_eq!(CONVERSION,
        from_conversion::<Error, ProjectionError, _>(&<ProjectionError as From<Error>>::from));
}
