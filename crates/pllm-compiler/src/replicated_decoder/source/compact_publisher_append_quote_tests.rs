//! Ordinary tests of an inactive evaluator, not genuine admission witnesses.
use super::*;

#[test]
fn seeded_census_attribute_formula_is_checked_literal_leaf_only() {
    // Independent closed form for ["weight", "bias"]: two sites, ten bytes.
    // Scalar claims only; no header, tree walk, debit or admitted execution.
    for (n, h) in [(0, 0), (1, 0), (0, 1), (1, 1), (19, 43), (256, 4096)] {
        assert_eq!(seeded_census_attribute_formula(n, h),
            Ok((8296 * n as u128 + 2328 * h as u128) as u64));
    }
    for (n, h) in [(usize::MAX, 0), (0, usize::MAX), (usize::MAX, usize::MAX)] {
        let expected = u64::try_from(8296 * n as u128 + 2328 * h as u128)
            .map_err(|_| AppendQuoteError::Bounds);
        assert_eq!(seeded_census_attribute_formula(n, h), expected);
    }
    if usize::BITS >= 64 {
        let last = usize::try_from(u64::MAX / 2328).unwrap();
        assert_eq!(seeded_census_attribute_formula(0, last), Ok(2328 * last as u64));
        assert_eq!(seeded_census_attribute_formula(0, last + 1), Err(AppendQuoteError::Bounds));
    }
}

#[test]
fn seeded_census_attribute_header_bound_and_gate_remain_disconnected() {
    fn tokens(s: &str) -> String { super::super::typed_append_tests::lexical(s) }
    fn occurrences(source: &str, name: &str) -> usize {
        source.split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|part| *part == name).count()
    }
    let quote_src = include_str!("compact_publisher_append_quote.rs");
    let compact_src = include_str!("compact_publisher.rs");
    let ingress_src = include_str!("../source_entry_ingress.rs");
    let quote = tokens(quote_src);
    let compact = tokens(compact_src);
    for expected in [
        stringify! {
            #[cfg(test)]
            fn seeded_census_attribute_header_quote(original: &OriginalSourcePlan) -> Q<u64> {
                let header = original.header();
                seeded_census_attribute_formula(header.operations(), header.entries())
            }
        },
        stringify! {
            #[cfg(test)]
            fn seeded_census_attribute_formula(objects: usize, members: usize) -> Q<u64> {
                crate::replicated_decoder::experiment_observation_lookup_quote::quote_literal_gets_only(
                    objects as u128, members as u128, 2, 10,
                ).map_err(|_| AppendQuoteError::Bounds)
            }
        },
    ] {
        assert_eq!(quote.matches(&tokens(expected)).count(), 1, "{expected}");
    }
    // Pin actual source sites and refusal order, not a fabricated paid walk.
    for expected in [
        stringify! {
            for attribute in ["weight", "bias"] {
                if let Some(key) = op.attributes.get(attribute).and_then(|v| v.as_str()) {
                    $names = $add($names, key.len())?;
                    $records = $add($records, 1)?;
                    storage.record(op.operator, attribute, lanes).map_err($map)?;
                }
            }
        },
        stringify! {
            let extra=append_quote::seeded_census_envelope(count)?;
            header.admit_collection(0,0,extra.work)?;
            append_external(AppendGate::Census,AppendImport::RegistryLookupInsertClear,
                AppendFacet::AttributeComparison)?;
        },
    ] {
        assert_eq!(compact.matches(&tokens(expected)).count(), 1, "{expected}");
    }
    // Definition only: not even the test suite executes the header candidate.
    assert_eq!(occurrences(quote_src, "seeded_census_attribute_header_quote"), 1);
    assert_eq!(occurrences(quote_src, "seeded_census_attribute_formula"), 2);
    for name in ["seeded_census_attribute_header_quote", "seeded_census_attribute_formula"] {
        assert_eq!(occurrences(compact_src, name), 0);
        assert_eq!(occurrences(ingress_src, name), 0);
    }
}

#[test]
fn second_registry_endpoints_typed_fields_and_sum() {
    use std::collections::{BTreeMap, BTreeSet};
    use BoundedRowKey::{SecondRegistryContains, SecondRegistryCopied, SecondRegistryGet};
    type Norm = (usize, usize, usize);

    // Infer the actual std items (no function pointer stand-ins or lookups).
    // The result of get borrows the map, not its independently borrowed key.
    fn typed<'m, G, C, H>(_: G, _: C, _: H)
    where
        G: for<'map, 'k> FnOnce(&'map BTreeMap<String, Norm>, &'k str) -> Option<&'map Norm>,
        C: FnOnce(Option<&'m Norm>) -> Option<Norm>,
        H: for<'s, 'k> FnOnce(&'s BTreeSet<String>, &'k str) -> bool,
    {}
    typed(BTreeMap::<String, Norm>::get::<str>, Option::<&Norm>::copied,
        BTreeSet::<String>::contains::<str>);

    fn size<T>() -> u128 { size_of::<T>() as u128 }
    let expected = [
        (SecondRegistryGet, 2 * (size::<(&BTreeMap<String, Norm>, &str)>() + size::<Option<&Norm>>())),
        (SecondRegistryCopied, 2 * (size::<(Option<&Norm>,)>() + size::<Option<Norm>>())),
        (SecondRegistryContains, 2 * (size::<(&BTreeSet<String>, &str)>() + size::<bool>())),
    ];
    let rows = second_registry_callers().unwrap();
    let mut inline = 0u128;
    for (row, (key, bytes)) in rows.into_iter().zip(expected) {
        let (k, v, p) = (1u128, 0u128, 4 * bytes);
        assert_eq!(row.key, key);
        assert_eq!(row.repetitions, 1, "{key:?}");
        assert_eq!(row.calls as u128, k, "{key:?}");
        assert_eq!(row.controls as u128, v, "{key:?}");
        assert_eq!(row.bytes as u128, bytes, "{key:?}");
        let single = reduce_bounded_rows([row]).unwrap();
        assert_eq!(single.inline_bytes as u128, bytes, "{key:?}");
        assert_eq!(single.work as u128 - k - v, p, "{key:?}");
        inline += bytes;
    }
    let envelope = second_registry_envelope().unwrap();
    assert_eq!(envelope.inline_bytes as u128, inline);
    assert_eq!(envelope.work as u128, 3 + 4 * inline);
}

#[test]
fn seal_shape_words_pins_installed_sequence_and_disconnected_cut() {
    let tokens = super::super::typed_append_tests::lexical;
    let source = tokens(include_str!("compact_publisher.rs"));
    assert_eq!(source.matches(&tokens(r#"
        fn seal_feed_callback<'a>(ids: &'a &'a [u32], expected: &'a usize)
            -> impl for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>,
                &'o crate::original_source::OriginalSourcePlan) -> Result<(), Error> + 'a
        {
        move |state: &mut Collection, records: SourceRecords<'_>, _: &crate::original_source::OriginalSourcePlan| {
        if ids.len() != *expected
            || state.cursor != state.shapes.len()
            || state.offset != 0
            || seal_vocabulary_any(&mut ids.iter(), seal_vocabulary_predicate(&state.vocabulary))
        {
            return Err(Error::Binding);
        }
        if state.snapshots.len() != state.shapes.len() {
            return Err(Error::Binding);
        }
        for ((key, shape), snapshot) in state.shapes.iter().zip(&state.snapshots) {
            let words = shape
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d).ok_or(Error::Bounds))?;
            let tensor = records.tensors.get(key).ok_or(Error::Binding)?;
    "#)).count(), 1);
    assert_eq!(source.matches(&tokens(stringify! {
        const fn shape_product_callback()
            -> impl FnMut(usize, &usize) -> Result<usize, Error> + Copy
        {
            |n: usize, d: &usize| n.checked_mul(*d).ok_or(Error::Bounds)
        }
    })).count(), 1);
    let quote = tokens(include_str!("compact_publisher_append_quote.rs"));
    // Stop at the independent tensor-metadata quote; its lookup census and
    // source pins are not part of the shape-only cut.
    let cut = quote.split_once("fnseal_shape_fold_regions").unwrap().1
        .split_once("structSealTensorMetadataBounds").unwrap().0;
    assert!(cut.contains("seal_shape_fold_regions(shape_product_callback(),"));
    for forbidden in ["records.tensors", "seal_feed_callback", "seal_snapshot_lengths_rows",
        "seal_vocabulary_caller_rows", "seal_fixed_caller_rows"] {
        assert!(!cut.contains(forbidden), "{forbidden}");
    }
    for owner in [include_str!("compact_publisher.rs"), include_str!("../source_entry_ingress.rs")] {
        assert!(!owner.contains("seal_shape_words_quote"));
        assert!(!owner.contains("seal_shape_zip_rows"));
    }
}

#[test]
fn seal_shape_words_dispatch_signatures_are_borrowed_and_by_value_at_the_installed_sites() {
    use std::iter::Zip;
    use std::slice::Iter;
    type Shape = (String, Vec<usize>);
    type Pairs<'s, 'r> = Zip<Iter<'s, Shape>, Iter<'r, Snapshot>>;
    fn zip<'s, 'r, A, Z, I, N>(_: A, _: Z, _: I, _: N)
    where
        A: FnOnce(&'s [Shape]) -> Iter<'s, Shape>,
        Z: FnOnce(Iter<'s, Shape>, &'r Vec<Snapshot>) -> Pairs<'s, 'r>,
        I: FnOnce(Pairs<'s, 'r>) -> Pairs<'s, 'r>,
        N: FnOnce(&mut Pairs<'s, 'r>) -> Option<(&'s Shape, &'r Snapshot)>,
    {}
    zip(<[Shape]>::iter, <Iter<'_, Shape> as Iterator>::zip::<&Vec<Snapshot>>,
        <Pairs<'_, '_> as IntoIterator>::into_iter, <Pairs<'_, '_> as Iterator>::next);

    fn fold<'d, A, F, D, M, O>(_: A, _: F, _: D, _: M, _: O)
    where
        A: FnOnce(&'d [usize]) -> Iter<'d, usize>,
        F: FnMut(usize, &'d usize) -> Result<usize, Error>,
        D: FnOnce(&mut Iter<'d, usize>, usize, F) -> Result<usize, Error>,
        M: FnOnce(usize, usize) -> Option<usize>,
        O: FnOnce(Option<usize>, Error) -> Result<usize, Error>,
    {}
    fold(<[usize]>::iter, shape_product_callback(),
        <Iter<'_, usize> as Iterator>::try_fold::<usize, _, Result<usize, Error>>,
        usize::checked_mul, Option::<usize>::ok_or::<Error>);
}

// Independent per-region N/K/B ledger. No production census, counts, Core
// quote function or composition is used as an oracle. Unit stands in for the
// capture-free closure's size/alignment, not for its argument tuple.
fn seal_shape_words_oracle(setup: usize, some: usize, none: usize, dimensions: usize,
    completed: usize, failure: usize) -> (u128, u128, u128, u128)
{
    use std::ops::ControlFlow;
    use std::slice::Iter;
    type Shape = (String, Vec<usize>);
    type Z = std::iter::Zip<Iter<'static, Shape>, Iter<'static, Snapshot>>;
    type Item = (&'static Shape, &'static Snapshot);
    type Rank = Iter<'static, usize>;
    type FoldResult = Result<usize, Error>;
    type Break = Result<std::convert::Infallible, Error>;
    fn b<T>() -> u128 { size_of::<T>() as u128 }
    let zip_next = 2 * (b::<(&mut Z,)>() + b::<Option<Item>>()) + b::<bool>();
    let rank_next = 2 * (b::<(&mut Rank,)>() + b::<Option<&usize>>()) + b::<bool>();
    let branch = 2 * (b::<(FoldResult,)>() + b::<ControlFlow<Break, usize>>()) + b::<bool>();
    let regions = [
        (setup, 12, 3, 2 * (b::<(&[Shape],)>() + b::<Iter<'_, Shape>>()
            + b::<(Iter<'_, Shape>, &Vec<Snapshot>)>() + 3 * b::<Z>())),
        (some, 15, 3, zip_next + b::<(&String, &Vec<usize>, &Snapshot)>()
            + 2 * (b::<(&[usize],)>() + b::<Rank>()
                + b::<(&mut Rank, usize, ())>() + b::<FoldResult>())),
        // Logical rank next/branch contribute slots, not native dispatches.
        (dimensions, 26, 3, rank_next + branch + b::<&usize>() + b::<usize>()
            + 2 * (b::<(usize, &usize)>() + b::<&mut ()>() + 2 * b::<FoldResult>()
                + b::<(usize, usize)>() + b::<Option<usize>>()
                + b::<(Option<usize>, Error)>())),
        (completed, 11, 1, rank_next + branch + b::<usize>()),
        (failure, 10, 2, b::<Break>() + branch + 2 * (b::<(Break,)>() + b::<Result<(), Error>>())),
        (none, 5, 1, zip_next),
    ];
    let (mut calls, mut visits, mut potential, mut control) = (0, 0, 0, 0);
    for (count, n, k, bytes) in regions {
        let count = count as u128;
        let v = n + 2 * k;
        calls += k * count;
        visits += v * count;
        potential += 2 * bytes * (v + 1) * count;
        control += bytes * count;
    }
    (calls, visits, potential, control)
}

fn seal_shape_words_expected((k, v, p, b): (u128, u128, u128, u128)) -> Q<PublicFileLogicalWork> {
    let as_work = |n| u64::try_from(n).map_err(|_| AppendQuoteError::Bounds);
    as_work(k + v + p)?;
    Ok(PublicFileLogicalWork {
        helper_calls: as_work(k)?, visits: as_work(v)?, potential_bytes: as_work(p)?,
        control_bytes: usize::try_from(b).map_err(|_| AppendQuoteError::Bounds)?,
    })
}

#[test]
fn seal_shape_words_typed_rows_and_exact_prefix_multiplicities() {
    use SealShapeWordsExit::*;
    // (setup, zip Some, zip None, dimension Some, dimension None, break).
    // Empty zip still calls next; empty rank still completes the fold.
    let cases = [
        (0, 0, ZipExhausted { completed_rank: 0 }, (1, 0, 1, 0, 0, 0)),
        (1, 1, ZipExhausted { completed_rank: 0 }, (1, 1, 1, 0, 1, 0)),
        (4, 4, ZipExhausted { completed_rank: 7 }, (1, 4, 1, 7, 4, 0)),
        (3, 3, BeforeTensorLookup { row: 0, completed_rank: 0, rank: 0 }, (1, 1, 0, 0, 1, 0)),
        (3, 3, BeforeTensorLookup { row: 1, completed_rank: 2, rank: 3 }, (1, 2, 0, 5, 2, 0)),
        (3, 3, BeforeTensorLookup { row: 2, completed_rank: 2, rank: 3 }, (1, 3, 0, 5, 3, 0)),
        (4, 4, ShapeMultiplyOverflow { row: 0, completed_rank: 0, rank: 5, dimension: 1 },
            (1, 1, 0, 2, 0, 1)),
        (4, 4, ShapeMultiplyOverflow { row: 1, completed_rank: 4, rank: 5, dimension: 3 },
            (1, 2, 0, 8, 1, 1)),
        (1, 2, PriorRefusal(SealSnapshotLengthsExit::LengthMismatch), (0, 0, 0, 0, 0, 0)),
        (1, 2, PriorRefusal(SealSnapshotLengthsExit::IdsLenMismatch), (0, 0, 0, 0, 0, 0)),
        (2, 2, PriorRefusal(SealSnapshotLengthsExit::CursorMismatch), (0, 0, 0, 0, 0, 0)),
        (2, 2, PriorRefusal(SealSnapshotLengthsExit::OffsetNonzero), (0, 0, 0, 0, 0, 0)),
        (usize::MAX, 0, PriorRefusal(SealSnapshotLengthsExit::VocabularyInvalid), (0, 0, 0, 0, 0, 0)),
    ];
    for (snapshots, shapes, exit, (setup, some, none, dimensions, completed, failure)) in cases {
        let oracle = seal_shape_words_oracle(setup, some, none, dimensions, completed, failure);
        assert_eq!(seal_shape_words_quote(snapshots, shapes, exit),
            seal_shape_words_expected(oracle), "{exit:?}");
    }
}

#[test]
fn seal_shape_words_checks_claims_and_distinguishes_source_from_quote_overflow() {
    use SealShapeWordsExit::*;
    for (snapshots, shapes, exit) in [
        (1, 1, PriorRefusal(SealSnapshotLengthsExit::BeforeShapeZip)),
        (1, 1, PriorRefusal(SealSnapshotLengthsExit::LengthMismatch)),
        (0, 1, ZipExhausted { completed_rank: 0 }),
        (0, 0, ZipExhausted { completed_rank: 1 }),
        (0, 0, BeforeTensorLookup { row: 0, completed_rank: 0, rank: 0 }),
        (1, 1, BeforeTensorLookup { row: 0, completed_rank: 1, rank: 0 }),
        (1, 1, ShapeMultiplyOverflow { row: 0, completed_rank: 0, rank: 2, dimension: 0 }),
        (1, 1, ShapeMultiplyOverflow { row: 0, completed_rank: 0, rank: 2, dimension: 2 }),
        (1, 1, ShapeMultiplyOverflow { row: 1, completed_rank: 0, rank: 2, dimension: 1 }),
    ] {
        assert!(matches!(seal_shape_words_quote(snapshots, shapes, exit),
            Err(AppendQuoteError::Inconsistent(_))), "{exit:?}");
    }
    for exit in [
        BeforeTensorLookup { row: 1, completed_rank: usize::MAX, rank: 1 },
        ShapeMultiplyOverflow { row: 1, completed_rank: usize::MAX, rank: 2, dimension: 1 },
    ] {
        assert_eq!(seal_shape_words_quote(2, 2, exit), Err(AppendQuoteError::Bounds));
    }
    let quote = |completed_rank| seal_shape_words_quote(1, 1, ZipExhausted { completed_rank });
    assert_eq!(quote(usize::MAX),
        seal_shape_words_expected(seal_shape_words_oracle(1, 1, 1, usize::MAX, 1, 0)));
    let (k0, v0, p0, b0) = seal_shape_words_oracle(1, 1, 1, 0, 1, 0);
    let (dk, dv, dp, db) = seal_shape_words_oracle(0, 0, 0, 1, 0, 0);
    let max_rank = ((u64::MAX as u128 - k0 - v0 - p0) / (dk + dv + dp))
        .min((usize::MAX as u128 - b0) / db);
    let last = usize::try_from(max_rank).unwrap();
    assert_eq!(quote(last), Ok(seal_shape_words_expected(
        seal_shape_words_oracle(1, 1, 1, last, 1, 0)).unwrap()));
    assert_eq!(quote(last.checked_add(1).unwrap()), Err(AppendQuoteError::Bounds));
    // The descriptor accepts a claimed source overflow and prices its residual;
    // that outcome alone is not a failure of checked quote arithmetic.
    assert_eq!([usize::MAX, 2, 0].iter().try_fold(1usize, shape_product_callback()), Err(Error::Bounds));
    assert!(seal_shape_words_quote(1, 1, ShapeMultiplyOverflow {
        row: 0, completed_rank: 0, rank: 3, dimension: 1,
    }).is_ok());
}

// Independent leaf ledgers, added componentwise without production composition.
fn seal_loop_expected(shape: (usize, usize, usize, usize, usize, usize), metadata: [usize; 14])
    -> PublicFileLogicalWork
{
    let (setup, some, none, dimensions, completed, failure) = shape;
    let (k, v, p, b) = seal_shape_words_oracle(setup, some, none, dimensions, completed, failure);
    let m = super::seal_tensor_metadata_tests::oracle(metadata);
    seal_shape_words_expected((k + m.helper_calls as u128, v + m.visits as u128,
        p + m.potential_bytes as u128, b + m.control_bytes as u128)).unwrap()
}

#[test]
fn seal_loop_two_row_failure_prefixes_and_union_coverage() {
    use SealTensorMetadataExit::*;
    let bounds = SealTensorMetadataBounds {
        map_entries: 3, lookups: 2, query_bytes: 7, dimensions: 5,
    };
    let prefix = SealTensorMetadataPrefix { completed: 1, query_bytes: 4, dimensions: 2 };
    let fold = seal_loop_quote(bounds, 2, prefix,
        SealLoopExit::FoldOverflow { rank: 3, dimension: 1 }).unwrap();
    // One successful metadata row; failing fold never attempts second lookup.
    assert_eq!(fold, seal_loop_expected((1, 2, 0, 4, 1, 1),
        [1, 3, 4, 12, 1, 1, 2 * size_of::<usize>(), 1, 32, 1, 1, 0, 0, 0]));
    let union = seal_loop_admission_union(bounds).unwrap();
    assert_eq!(union, seal_loop_expected((1, 2, 1, 5, 2, 1),
        [2, 6, 8, 21, 2, 2, 5 * size_of::<usize>(), 2, 64, 2, 2, 1, 1, 1]));
    let mut quotes = vec![fold];
    for (exit, counts) in [
        (LookupMiss { query_bytes: 3, rank: 3 },
            [2, 6, 8, 21, 1, 1, 2 * size_of::<usize>(), 1, 32, 1, 1, 1, 0, 1]),
        (RankMismatch { query_bytes: 3, rank: 3 },
            [2, 6, 8, 21, 2, 2, 2 * size_of::<usize>(), 1, 32, 1, 1, 0, 1, 1]),
        (ShapeMismatch { query_bytes: 3, rank: 3 },
            [2, 6, 8, 21, 2, 2, 5 * size_of::<usize>(), 1, 32, 1, 1, 0, 1, 1]),
        (DigestMismatch { query_bytes: 3, rank: 3 },
            [2, 6, 8, 21, 2, 2, 5 * size_of::<usize>(), 2, 64, 1, 1, 0, 1, 1]),
        (EncodedSizeMismatch { query_bytes: 3, rank: 3 },
            [2, 6, 8, 21, 2, 2, 5 * size_of::<usize>(), 2, 64, 2, 1, 0, 1, 1]),
        (RawSizeMismatch { query_bytes: 3, rank: 3 },
            [2, 6, 8, 21, 2, 2, 5 * size_of::<usize>(), 2, 64, 2, 2, 0, 1, 1]),
    ] {
        let quote = seal_loop_quote(bounds, 2, prefix, SealLoopExit::MetadataRefusal(exit)).unwrap();
        assert_eq!(quote, seal_loop_expected((1, 2, 0, 5, 2, 0), counts), "{exit:?}");
        quotes.push(quote);
    }
    let exhausted = seal_loop_quote(bounds, 2, SealTensorMetadataPrefix {
        completed: 2, query_bytes: 7, dimensions: 5,
    }, SealLoopExit::Exhausted).unwrap();
    assert_eq!(exhausted, seal_loop_expected((1, 2, 1, 5, 2, 0),
        [2, 6, 8, 21, 2, 2, 5 * size_of::<usize>(), 2, 64, 2, 2, 0, 0, 0]));
    quotes.push(exhausted);
    for q in quotes {
        assert!(q.helper_calls <= union.helper_calls && q.visits <= union.visits
            && q.potential_bytes <= union.potential_bytes && q.control_bytes <= union.control_bytes);
    }
}

#[test]
fn seal_loop_zero_rows_and_checked_claims() {
    use SealLoopExit::*;
    use SealTensorMetadataExit::LookupMiss;
    let zero = SealTensorMetadataBounds {
        map_entries: usize::MAX, lookups: 0, query_bytes: usize::MAX, dimensions: usize::MAX,
    };
    let expected = seal_loop_expected((1, 0, 1, 0, 0, 0), [0; 14]);
    assert_eq!(seal_loop_quote(zero, 0, Default::default(), Exhausted), Ok(expected));
    assert_eq!(seal_loop_admission_union(zero), Ok(expected));
    let bounds = SealTensorMetadataBounds {
        map_entries: 1, lookups: 2, query_bytes: 2, dimensions: 3,
    };
    let prefix = SealTensorMetadataPrefix { completed: 1, query_bytes: 1, dimensions: 1 };
    for (b, rows, p, exit) in [
        (bounds, 3, prefix, Exhausted), // rows > L
        (bounds, 2, prefix, Exhausted), // incomplete exhaustion
        (bounds, 1, prefix, FoldOverflow { rank: 2, dimension: 1 }),
        (bounds, 2, prefix, FoldOverflow { rank: 3, dimension: 1 }), // full rank > D
        (bounds, 2, prefix, FoldOverflow { rank: 2, dimension: 0 }),
        (bounds, 2, prefix, MetadataRefusal(SealTensorMetadataExit::Complete)),
        (bounds, 2, prefix, MetadataRefusal(SealTensorMetadataExit::PriorRefusal)),
        (bounds, 2, prefix, MetadataRefusal(LookupMiss { query_bytes: 2, rank: 2 })),
        (bounds, 2, prefix, MetadataRefusal(LookupMiss { query_bytes: 1, rank: 3 })),
        (bounds, 2, SealTensorMetadataPrefix { completed: 3, ..prefix }, Exhausted),
    ] {
        assert!(matches!(seal_loop_quote(b, rows, p, exit),
            Err(AppendQuoteError::Inconsistent(_))), "{exit:?}");
    }
    let huge = SealTensorMetadataBounds { dimensions: usize::MAX, ..bounds };
    let p = SealTensorMetadataPrefix { dimensions: usize::MAX, ..prefix };
    assert_eq!(seal_loop_quote(huge, 1, p, Exhausted), Err(AppendQuoteError::Bounds));
    for exit in [FoldOverflow { rank: 2, dimension: 1 },
        MetadataRefusal(LookupMiss { query_bytes: 1, rank: 1 })] {
        assert_eq!(seal_loop_quote(huge, 2, p, exit), Err(AppendQuoteError::Bounds));
    }
    for b in [huge, SealTensorMetadataBounds { lookups: usize::MAX, ..bounds },
        SealTensorMetadataBounds { map_entries: usize::MAX, ..bounds }] {
        assert_eq!(seal_loop_admission_union(b), Err(AppendQuoteError::Bounds));
    }
    // No possible multiply overflow for D<2; zero-rank rows still complete.
    for d in [0, 1] {
        let scalar = SealTensorMetadataBounds { dimensions: d, ..bounds };
        assert_eq!(seal_loop_admission_union(scalar).unwrap(),
            seal_loop_expected((1, 2, 1, d, 2, 0),
                [2, 2, 4, 2, 2, 2, d * size_of::<usize>(), 2, 64, 2, 2, 1, 1, 1]));
    }
}

#[test]
fn seal_loop_pins_cut_delimiters_and_no_routing() {
    let tokens = super::super::typed_append_tests::lexical;
    let source = tokens(include_str!("compact_publisher.rs"));
    assert_eq!(source.matches(&tokens(r#"
        if state.snapshots.len() != state.shapes.len() {
            return Err(Error::Binding);
        }
        for ((key, shape), snapshot) in state.shapes.iter().zip(&state.snapshots) {
            let words = shape.iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d).ok_or(Error::Bounds))?;
            let tensor = records.tensors.get(key).ok_or(Error::Binding)?;
            if tensor.shape != *shape
                || tensor.digest != snapshot.encoded.digest()
                || snapshot.encoded.size() != words as u64 * 8
                || snapshot.raw.size() != words as u64 * 4
            {
                return Err(Error::Binding);
            }
        }
        state.tokens.try_reserve_exact(ids.len()).map_err(allocation)?;
    "#)).count(), 1);
    for owner in [include_str!("compact_publisher.rs"), include_str!("../source_entry_ingress.rs")] {
        assert!(!owner.contains("seal_loop_quote"));
        assert!(!owner.contains("seal_loop_admission_union"));
    }
}

#[test]
fn seal_metadata_candidate_uses_alternatives_not_serial_refusals() {
    fn max_paths(paths: &[Vec<PublicFileLogicalWork>]) -> PublicFileLogicalWork {
        let mut max = [0u128; 4];
        for path in paths {
            let mut sum = [0u128; 4];
            for q in path {
                sum[0] += q.helper_calls as u128;
                sum[1] += q.visits as u128;
                sum[2] += q.potential_bytes as u128;
                sum[3] += q.control_bytes as u128;
            }
            for (high, value) in max.iter_mut().zip(sum) { *high = (*high).max(value); }
        }
        seal_shape_words_expected((max[0], max[1], max[2], max[3])).unwrap()
    }
    use super::{seal_early_prefix_tests as early, seal_token_copy_tests as copy,
        seal_token_reserve_tests as reserve};
    let facts = SealMetadataCandidateFacts {
        cursor: 2, offset: 0, snapshots: 2, shapes: 2, map_entries: 3, query_bytes_bound: 7,
    };
    for n in [0, 3] {
        // Inputs should have the same quote before looking at values.
        let valid = &[0u32; 3][..n];
        let invalid = &[u32::MAX; 3][..n];
        let vocabulary = 1;
        let apply = seal_feed_callback(&valid, &n);
        let predicate = seal_vocabulary_predicate(&vocabulary);
        for (facts, mismatch, stops_in_loop, reaches_reserve) in [
            (facts, false, true, true),
            (SealMetadataCandidateFacts { map_entries: 1, ..facts }, false, true, false),
            (SealMetadataCandidateFacts { snapshots: 1, query_bytes_bound: usize::MAX, ..facts },
                true, false, false),
            (SealMetadataCandidateFacts { cursor: 0, shapes: 0, snapshots: 0,
                query_bytes_bound: usize::MAX, ..facts }, false, false, true),
        ] {
            let exhausted = early::oracle(&apply, &predicate, None, Some(n), false, Some(mismatch));
            let mut bounded = exhausted.bounded;
            let mut paths = vec![vec![exhausted.traversal]];
            if n > 0 {
                let invalid = early::oracle(&apply, &predicate, None, Some(n), true, None);
                bounded.work = bounded.work.max(invalid.bounded.work);
                bounded.inline_bytes = bounded.inline_bytes.max(invalid.bounded.inline_bytes);
                paths.push(vec![invalid.traversal]);
            }
            if stops_in_loop {
                let lookup_counts = if facts.map_entries == 3 { [6, 8, 21] } else { [2, 4, 7] };
                let [entries, nodes, bytes] = lookup_counts;
                paths.push(vec![exhausted.traversal, seal_loop_expected((1, 2, 1, 4, 2, 1),
                    [2, entries, nodes, bytes, 2, 2, 4 * size_of::<usize>(), 2, 64,
                        2, 2, 1, 1, 1])]);
            }
            if reaches_reserve {
                let done = if facts.shapes == 0 {
                    seal_loop_expected((1, 0, 1, 0, 0, 0), [0; 14])
                } else {
                    seal_loop_expected((1, 2, 1, 4, 2, 0),
                        [2, 6, 8, 21, 2, 2, 4 * size_of::<usize>(), 2, 64, 2, 2, 0, 0, 0])
                };
                paths.push(vec![exhausted.traversal, done, reserve::oracle([1, 1, 1, 1, 0, 0])]);
                paths.push(vec![exhausted.traversal, done, reserve::oracle([1, 0, 1, 0, 1, 1])]);
                paths.push(vec![exhausted.traversal, done,
                    reserve::oracle([1, 0, 1, 0, 1, 0]), copy::oracle(n).unwrap()]);
            }
            let expected = Ok(SealMetadataRowsCandidate { bounded, logical: max_paths(&paths) });
            for ids in [valid, invalid] {
                assert_eq!(seal_metadata_rows_candidate(&ids, &n, &vocabulary, facts), expected);
            }
        }
    }
}

#[test]
fn seal_metadata_candidate_prunes_early_stops_before_checked_loop_arithmetic() {
    use SealScalarExit::*;
    let ids: &[u32] = &[u32::MAX; 3];
    let facts = SealMetadataCandidateFacts {
        cursor: usize::MAX, offset: 0, snapshots: usize::MAX, shapes: usize::MAX,
        map_entries: usize::MAX, query_bytes_bound: usize::MAX,
    };
    let apply = seal_feed_callback(&ids, &3);
    let predicate = seal_vocabulary_predicate(&0);
    let assert_prefix = |n, vocabulary, facts, exit, hits| {
        let p = super::seal_early_prefix_tests::oracle(&apply, &predicate, exit, hits, hits.is_some(), None);
        assert_eq!(seal_metadata_rows_candidate(&ids, &n, &vocabulary, facts),
            Ok(SealMetadataRowsCandidate { bounded: p.bounded, logical: p.traversal }));
    };
    assert_prefix(2, 0, facts, Some(IdsLenMismatch), None);
    assert_prefix(3, 0, SealMetadataCandidateFacts { cursor: 0, ..facts }, Some(CursorMismatch), None);
    assert_prefix(3, 0, SealMetadataCandidateFacts { offset: 1, ..facts }, Some(OffsetNonzero), None);
    assert_prefix(3, 0, facts, None, Some(1));
    assert_eq!(seal_metadata_rows_candidate(&ids, &3, &1, facts), Err(AppendQuoteError::Bounds));
    assert_eq!(seal_metadata_rows_candidate(&ids, &3, &1, SealMetadataCandidateFacts {
        cursor: 1, shapes: 1, snapshots: 1, ..facts
    }), Err(AppendQuoteError::Bounds));

    // Individually representable work vectors can still overflow the total
    // after a componentwise max; a failed join must not update the candidate.
    let mut out = SealMetadataRowsCandidate {
        bounded: BoundedEnvelope { work: u64::MAX, inline_bytes: usize::MAX },
        logical: PublicFileLogicalWork { visits: u64::MAX, ..Default::default() },
    };
    let prior = out;
    assert_eq!(out.include_logical(PublicFileLogicalWork { helper_calls: 1, ..Default::default() }),
        Err(AppendQuoteError::Bounds));
    assert_eq!(out, prior);
}

#[test]
fn seal_metadata_candidate_checks_sum_even_when_each_cut_fits() {
    if usize::BITS < 64 { return; }
    let mut bounds = SealTensorMetadataBounds { map_entries: 1, lookups: 1, dimensions: 2, query_bytes: 0 };
    let (mut lo, mut hi) = (0, usize::MAX);
    while hi - lo > 1 {
        bounds.query_bytes = lo + (hi - lo) / 2;
        if seal_loop_admission_union(bounds).is_ok() { lo = bounds.query_bytes; }
        else { hi = bounds.query_bytes; }
    }
    bounds.query_bytes = lo;
    let loop_total = seal_loop_admission_union(bounds).unwrap().total_work().unwrap();
    let ids: &[u32] = &[0; 16];
    let (expected, vocabulary) = (ids.len(), 1);
    let apply = seal_feed_callback(&ids, &expected);
    let predicate = seal_vocabulary_predicate(&vocabulary);
    let pre = super::seal_early_prefix_tests::oracle(&apply, &predicate, None, Some(ids.len()),
        false, Some(false)).traversal.total_work().unwrap();
    assert!(u128::from(pre) + u128::from(loop_total) > u128::from(u64::MAX));
    let facts = SealMetadataCandidateFacts {
        cursor: 1, offset: 0, snapshots: 1, shapes: 1, map_entries: 1, query_bytes_bound: lo,
    };
    assert_eq!(seal_metadata_rows_candidate(&ids, &expected, &vocabulary, facts),
        Err(AppendQuoteError::Bounds));
}

#[test]
fn seal_metadata_candidate_reads_installed_lengths_without_phase_or_wire() {
    let (config, _, _) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    let experiment = serde_json::to_vec(&serde_json::json!({
        "schema": "pllm.experiment.v1", "name": "seal-metadata-rows",
        "pipeline": {"model": {"source": "original-tiny-source"}, "components": {
            "linear": {"component": crate::replicated_decoder::sdk::PROTOCOL,
                "params": {"weights": "public", "range_policy": "checked",
                    "max_abs_activation": 1, "storage": "compact"}}}},
        "deployment": {"kind": "local", "root": "."},
        "budget": {"requests": 1, "max_input_tokens": 4, "max_new_tokens": 2}
    })).unwrap();
    let publisher = Publisher::from_compact_source_request(&experiment, &config, 4, 2, [2; 32], [3; 32])
        .unwrap();
    let Stage::Collecting(owner) = &publisher.compact.as_deref().unwrap().stage else { panic!() };
    let state = owner.payload().unwrap();
    let manifest = owner.manifest();
    let facts = SealMetadataCandidateFacts::from_collection(state, &manifest.tensors, usize::MAX);
    assert_eq!((facts.snapshots, facts.map_entries, facts.cursor, facts.offset), (0, 0, 0, 0));
    assert!(facts.shapes > 0);
    let ids = vec![u32::MAX; manifest.rows];
    let p = seal_fixed_caller_quote(&ids.as_slice(), &manifest.rows, SealScalarExit::CursorMismatch).unwrap();
    assert_eq!(seal_metadata_rows_candidate(&ids.as_slice(), &manifest.rows, &state.vocabulary, facts),
        Ok(SealMetadataRowsCandidate { bounded: p, logical: PublicFileLogicalWork::default() }));

    let evaluator = include_str!("compact_publisher_append_quote.rs")
        .split_once("fn seal_metadata_rows_candidate(").unwrap().1
        .split_once("#[cfg(test)]").unwrap().0;
    for forbidden in [".iter(", ".get(", ".phase(", "walk_headers(", "try_reserve", "seal_feed_callback("] {
        assert!(!evaluator.contains(forbidden), "{forbidden}");
    }
    for owner in [include_str!("compact_publisher.rs"), include_str!("../source_entry_ingress.rs")] {
        assert!(!owner.contains("seal_metadata_rows_candidate"));
        assert!(!owner.contains("SealMetadataCandidateFacts"));
    }
}

#[test]
fn second_registry_endpoints_middle_and_refusing_prefixes() {
    use BoundedRowKey::{SecondRegistryContains, SecondRegistryCopied, SecondRegistryGet};
    type Norm = (usize, usize, usize);
    // Project the pinned selector's endpoint reachability onto supplied receipts.
    // No Collection, registry search, owner layout call, or admission is run.
    fn reached(elements: usize, norm: Option<&Norm>, layout: R<()>, gamma: bool)
        -> (Vec<BoundedRowKey>, R<(bool, Option<Norm>)>)
    {
        let mut trace = vec![SecondRegistryGet, SecondRegistryCopied];
        let result = (|| {
            let norm = norm.copied();
            if let Some((rows, columns, _)) = norm {
                layout?;
                if rows.checked_mul(columns).ok_or(Error::Bounds)? != elements {
                    return Err(Error::Shape);
                }
            }
            trace.push(SecondRegistryContains);
            Ok((gamma, norm))
        })();
        (trace, result)
    }

    // Two rows by three columns; one element at offset two is neither first nor last.
    let (offset, bytes, elements) = (2, [0u8; 4], 6);
    assert_ne!(offset, 0);
    assert!(offset + bytes.len() / 4 < elements);
    let rows = second_registry_callers().unwrap().map(|row| row.key);
    for gamma in [false, true] {
        for (norm, layout) in [(None, Err(Error::Bounds)), (Some(&(2, 3, 1)), Ok(()))] {
            let (trace, result) = reached(elements, norm, layout, gamma);
            assert_eq!(trace.as_slice(), &rows[..]);
            assert_eq!(result.unwrap(), (gamma, norm.copied()));
        }
    }
    let (trace, result) = reached(elements, Some(&(2, 3, 0)), Err(Error::Shape), true);
    assert!(matches!(result, Err(Error::Shape)));
    assert_eq!(trace.as_slice(), &[SecondRegistryGet, SecondRegistryCopied]);
    // Layout refusal wins even when the request would also mismatch elements.
    let (trace, result) = reached(elements, Some(&(2, 2, 1)), Err(Error::Bounds), true);
    assert!(matches!(result, Err(Error::Bounds)));
    assert_eq!(trace.as_slice(), &[SecondRegistryGet, SecondRegistryCopied]);
    let (trace, result) = reached(elements, Some(&(2, 2, 1)), Ok(()), true);
    assert!(matches!(result, Err(Error::Shape)));
    assert_eq!(trace.as_slice(), &[SecondRegistryGet, SecondRegistryCopied]);
}

#[test]
fn second_registry_endpoints_source_order_and_disconnection() {
    fn tokens(s: &str) -> String { super::super::typed_append_tests::lexical(s) }
    fn pin(source: &str, expected: &str) {
        assert_eq!(source.matches(&tokens(expected)).count(), 1, "{expected}");
    }
    fn occurrences(source: &str, name: &str) -> usize {
        source.split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|part| *part == name).count()
    }
    let compact_src = include_str!("compact_publisher.rs");
    let ingress_src = include_str!("../source_entry_ingress.rs");
    let quote_src = include_str!("compact_publisher_append_quote.rs")
        .split("mod tests;").next().unwrap();
    let compact = tokens(compact_src);
    let ingress = tokens(ingress_src);
    let quote = tokens(quote_src);
    // The companion seeded selector test pins the entire selector macro and
    // both instantiations. These checks tie those expressions to real fields,
    // U's selected arm, and the shared ordered A invocation.
    pin(&compact, stringify! {
        requests: BTreeMap<String, (usize, usize, usize)>,
        gamma_keys: std::collections::BTreeSet<String>,
    });
    pin(&compact, stringify! {
        (move |state,manifest| capture_append_dimensions(state,manifest,key,bytes),
         move |state,manifest,dimensions| query_seeded_append(state,manifest,dimensions,key,offset,bytes),
         append_apply_bounded_typed(key,offset,bytes))
    });
    pin(&compact, stringify! {
        (move |state, manifest| capture_append_dimensions(state, manifest, key, bytes),
         move |state, manifest, dimensions| query_append_admission(state, manifest, dimensions,
            key, offset, bytes, contracts),
         append_apply_bounded_typed(key, offset, bytes))
    });
    pin(&compact, stringify! {
        macro_rules! emit_query_admission {
            ($name:ident, $result:ty, $mapper:path, $binding:expr,
             ($state:ident,$manifest:ident,$dimensions:ident,$key:ident,$offset:ident,$bytes:ident,
              $selected:ident,$baseline:ident,$local:ident,$manifest_peak:ident,$collection_peak:ident),
             [$($params:tt)*], $select:path, $baselines:path, [$($tail:tt)*]) => {
                fn $name($state: &Collection, $manifest: &Manifest, $dimensions: QueryDimensions,
                    $key: &str, $offset: usize, $bytes: &[u8], $($params)*) -> $result {
                    let $selected = $select($state, $key, $offset, $bytes)?;
                    let $baseline = $baselines($state, $manifest)?;
                    if !$selected.first && (!$dimensions.writer_present || !$dimensions.raw_writer_present
                        || !$dimensions.scanner_present || $dimensions.gamma_present != $selected.gamma
                        || $dimensions.norm_present != $selected.norm.is_some())
                    { return Err($binding); }
                    let $local = append_quote::bounded_apply_local($dimensions, $selected).map_err($mapper)?;
                    let ($manifest_peak, $collection_peak) = append_acquisition_peaks($state, $manifest, $baseline,
                        $selected, $local.inline_bytes)?;
                    $($tail)*
                }
            };
        }
    });
    pin(&compact, stringify! {
        emit_query_admission!(query_append_admission, Result<AppendAdmission, Error>, bounded_quote_error, Error::Binding,
            (state,manifest,dimensions,key,offset,bytes,selected,baseline,local,manifest_peak,collection_peak),
            [contracts: &BoundedContracts], select_append, append_payload_baselines, [
                let _prefix = contracts.prefix_requirements().map_err(bounded_quote_error)?;
                let imported = contracts.apply_requirements().map_err(bounded_quote_error)?;
                Ok(AppendAdmission {
                    manifest_peak: bounded_add(manifest_peak, imported.manifest_bytes)?,
                    collection_peak: bounded_add(collection_peak, imported.collection_bytes)?,
                    apply_work: local.work.checked_add(imported.work).ok_or(Error::Bounds)?,
                })
            ]);
    });
    pin(&compact, stringify! {
        emit_query_admission!(query_seeded_append, Result<SeededAdmission, AppendFailure>,
            append_quote::append_quote_failure, Error::Binding.into(),
            (state,manifest,dimensions,key,offset,bytes,selected,baseline,local,manifest_peak,collection_peak),
            [], select_seeded_append, seeded_append_payload_baselines, [
                qualify_seeded_apply(selected)?;
                let apply_control_bytes = append_quote::seeded_apply_control_bytes()?;
                Ok(SeededAdmission { measured: AppendAdmission { manifest_peak, collection_peak,
                    apply_work: local.work }, apply_control_bytes })
            ]);
    });
    let apply = compact.split("fnappend_apply_bounded_typed").nth(1).unwrap()
        .split("fnbounded_callbacks").next().unwrap();
    pin(apply, stringify! {
        if !std::ptr::eq(state.root.budget(), original.budget()) { return Err(Error::Binding); }
        let selected = select_append(state, key, offset, bytes)?;
        let (_, shape) = state.shapes.get(state.cursor).ok_or(Error::Binding)?;
    });
    pin(&ingress, stringify! {
        macro_rules! compact_query_statement {
            ($admission:ident,$query:ident,$attempt:ident,$dimensions:ident) => {
                let $admission = $query($attempt.owner.payload.as_ref().ok_or(Error::Retired)?,
                    &$attempt.owner.header.manifest,$dimensions)?;
            };
        }
    });
    pin(&ingress, stringify! {
        macro_rules! compact_apply_statement {
            ($result:ident,$apply:ident,$attempt:ident) => {
                let $result = $apply($attempt.owner.payload.as_mut().ok_or(Error::Retired)?,
                    SourceRecords { tensors:&mut $attempt.owner.header.manifest.tensors,
                        norms:&mut $attempt.owner.header.manifest.norms, },&$attempt.owner.header.original);
            };
        }
    });
    let seeded = ingress.split("fnphase_seeded_append(").nth(1).unwrap()
        .split("fnseeded_phase_inline_bytes(").next().unwrap();
    pin(seeded, stringify! {
        let mut attempt=CollectorAttempt {owner:self,committed:false};
        let (capture,query,apply)=compact::seeded_callbacks(key,offset,bytes);
    });
    pin(seeded, stringify! {
        compact_query_statement!(admission,query,attempt,dimensions);
        let extra=plus(both_covers,admission.apply_control_bytes)?;
        grow_seeded_apply_cover(&mut attempt.owner.header,retained,extra)?;
        let measured=admission.measured;
        let successor=measured.apply_work.checked_add(compact::APPEND_ENTRY_WORK).ok_or(Error::Bounds)?;
        attempt.owner.header.admit_collection(measured.manifest_peak,measured.collection_peak,successor)?;
        #[cfg(test)] query_tests::observe_admission(attempt.owner,measured);
        #[cfg(test)] query_tests::observe(attempt.owner,query_tests::Point::Apply,successor);
        compact_apply_statement!(result,apply,attempt);
        if result.is_ok() { attempt.committed=true; }
        result.map_err(compact::AppendFailure::from)
    });
    let ordinary = ingress.split("fnphase_compact_bounded_contracts(").nth(1).unwrap()
        .split("fnbounded_phase_inline_bytes(").next().unwrap();
    pin(ordinary, stringify! {
        compact_query_statement!(admission,query,attempt,dimensions);
        attempt.owner.header.admit_collection(admission.manifest_peak,
            admission.collection_peak, admission.apply_work)?;
        #[cfg(test)] query_tests::observe_admission(attempt.owner, admission);
        #[cfg(test)] query_tests::observe(attempt.owner, query_tests::Point::Apply, admission.apply_work);
        compact_apply_statement!(result,apply,attempt);
        if result.is_ok() { attempt.committed = true; }
        result
    });

    // Size equalities alone can't detect substituting a different same-size type.
    pin(&quote, stringify! {
        type N = (usize, usize, usize);
        Ok([
            bounded_plain_row::<(&BTreeMap<String, N>, &str), Option<&N>>(SecondRegistryGet, 1, 0, 1)?,
            bounded_plain_row::<(Option<&N>,), Option<N>>(SecondRegistryCopied, 1, 0, 1)?,
            bounded_plain_row::<(&std::collections::BTreeSet<String>, &str), bool>(
                SecondRegistryContains, 1, 0, 1)?,
        ])
    });
    pin(&quote, stringify! {
        fn second_registry_envelope() -> Q<BoundedEnvelope> {
            reduce_bounded_rows(second_registry_callers()?)
        }
    });
    for (name, local) in [("second_registry_callers", 2), ("second_registry_envelope", 1)] {
        assert_eq!(occurrences(quote_src, name), local, "quote: {name}");
        assert_eq!(occurrences(compact_src, name), 0, "compact: {name}");
        assert_eq!(occurrences(ingress_src, name), 0, "ingress: {name}");
    }
}

#[test]
fn typed_specialization_uses_actual_error_rows_and_keeps_native_ingress_frontier_open() {
    let f = facts(4, 0, 4, true, true);
    let legacy = local_inventory(&f).unwrap();
    let typed = local_inventory_typed(&f).unwrap();
    assert_eq!(legacy.iter().map(|p| p.path).collect::<Vec<_>>(),
        typed.iter().map(|p| p.path).collect::<Vec<_>>());
    for path in &typed {
        assert_eq!(path.transient_scanner_content, 0);
        assert_eq!(path.escaped_error_content, Some(0));
        for row in &path.rows {
            if [0, 2, 3, 6, 7, 11, 17].contains(&row.family) {
                for endpoint in &row.endpoints {
                    assert!(!endpoint.ty.contains("alloc::string::String"), "{}: {}", row.expression, endpoint.ty);
                }
            }
        }
        for removed in [Import::WriterCreationStringBody, Import::WriterFinishStringBody,
            Import::NativeErrorDisplay, Import::EscapedStringConsumer] {
            assert!(!path.imports.iter().any(|i| i.id == removed));
        }
        assert!(path.imports.iter().any(|i| i.id == Import::PredecessorQueryAndDebit));
        assert!(path.imports.iter().any(|i| i.id == Import::ResidentCapacity));
    }
    let complete = terminal(&typed, Site::Success);
    for required in [Import::IngressPhase, Import::IngressCallableAbi, Import::CollectorAttemptDrop,
        Import::TypedWriterCreationBody, Import::TypedWriterFinishBody, Import::ActualDirectoryBody] {
        assert!(complete.imports.iter().any(|i| i.id == required));
    }
    assert!(matches!(quote_append_attempt_typed(&f, &Dependencies::unresolved()),
        Err(AppendQuoteError::Unresolved(_))));
    // Old synthetic ledger cannot stand in for typed native body contracts.
    assert!(matches!(quote_append_attempt_typed(&f, &synthetic(f.original)),
        Err(AppendQuoteError::Unresolved(Import::TypedWriterCreationBody))));
    assert_eq!(IMPORTS.len(), 23);
}

// Joined arithmetic oracle: independent source milestones/owner outcomes, not
// AppendPath::stage, production rows, lifetime() or lifecycle_contribution().
// Shared scalar leaves have separate handwritten N/K/B/V/P tests in their
// source owners; this test checks their once-only boundary composition.
fn assert_lifecycle_terms(actual: &LifecycleContribution,
    reached: &[(PublicFileLogicalWork,usize)], future: &[(PublicFileLogicalWork,usize)]) {
    fn sum(terms: &[(PublicFileLogicalWork,usize)]) -> (u128,u128,u128,usize) {
        terms.iter().fold((0,0,0,0), |s,(q,n)| (s.0+q.helper_calls as u128*(*n as u128),
            s.1+q.visits as u128*(*n as u128),s.2+q.potential_bytes as u128*(*n as u128),
            s.3+q.control_bytes*n))
    }
    let a = sum(reached); let b = sum(future);
    assert_eq!((actual.work.k as u128,actual.work.v as u128,actual.work.p as u128,actual.control_union),a);
    assert_eq!((actual.reserved_work.k as u128,actual.reserved_work.v as u128,
        actual.reserved_work.p as u128,actual.future_control_union),b);
    assert_eq!(actual.work.add(actual.reserved_work).unwrap().total().unwrap() as u128,
        a.0+a.1+a.2+b.0+b.1+b.2);
}

type OwnerOracle = (Identity, LogicalOwnerKind, LogicalOwnerTiming, PublicFileLogicalWork);
// Literal fixture identities, independently of expected_identity and of any
// observed role. In particular two Encoded records cannot stand in for Raw.
const JOIN_ENCODED: Identity = Identity { original:11,cursor:0,association:17,occurrence:23,role:Role::Encoded };
const JOIN_RAW: Identity = Identity { original:11,cursor:0,association:17,occurrence:23,role:Role::Raw };
struct JoinedOracle {
    caller: (u128,u128,u128), leaf: u128, inline: usize,
    reached: (u128,u128,u128,usize), future: (u128,u128,u128,usize),
    creates: usize, finishes: usize, case: Option<DirectoryLogicalCase>,
    owners: Vec<OwnerOracle>, imports: Vec<(Import,usize)>,
}
fn source_term_sum(terms: &[(PublicFileLogicalWork,usize)]) -> (u128,u128,u128,usize) {
    terms.iter().fold((0,0,0,0),|s,(q,n)| (s.0+q.helper_calls as u128*(*n as u128),
        s.1+q.visits as u128*(*n as u128),s.2+q.potential_bytes as u128*(*n as u128),s.3+q.control_bytes*n))
}
impl JoinedOracle {
    fn total_with_residuals(&self) -> u128 {
        self.caller.0+self.caller.1+self.caller.2+self.leaf
            +self.reached.0+self.reached.1+self.reached.2
            +self.future.0+self.future.1+self.future.2
            +7*self.imports.iter().map(|(_,n)| *n as u128).sum::<u128>()
    }
    fn validate(&self, a: &AppendInventory) -> Result<(), &'static str> {
        if (a.local.k as u128,a.local.v as u128,a.local.p as u128) != self.caller { return Err("caller"); }
        if a.delegated_leaf as u128 != self.leaf { return Err("scanner leaf"); }
        if a.logical_inline_union != self.inline { return Err("joined inline"); }
        let c = &a.lifecycle;
        if (c.work.k as u128,c.work.v as u128,c.work.p as u128,c.control_union) != self.reached { return Err("reached lifecycle"); }
        if (c.reserved_work.k as u128,c.reserved_work.v as u128,c.reserved_work.p as u128,c.future_control_union) != self.future { return Err("future lifecycle"); }
        if (c.creates,c.finishes,c.conditional_directory) != (self.creates,self.finishes,self.case) { return Err("lifecycle selection"); }
        let observed = &a.lifetime.logical_obligations;
        if observed.len() != self.owners.len() { return Err("owner count"); }
        for &(identity,kind,timing,logical) in &self.owners {
            if observed.iter().filter(|o| o.identity == identity && o.kind == kind
                && o.timing == timing && o.logical == logical).count() != 1 { return Err("keyed owner"); }
        }
        if a.imports.len() != self.imports.len() { return Err("import count"); }
        for &(id,n) in &self.imports {
            if a.imports.iter().filter(|i| i.id == id && i.occurrences == n).count() != 1 { return Err("import multiplicity"); }
        }
        Ok(())
    }
}

// A bounded, explicit scenario oracle. No production stage/rows/totals/imports
// are inputs. Caller definitions below were handwritten independently; leaf
// queries here are delegated contracts, NOT a recensus of their owner's work.
fn joined_oracle(f: &AppendFacts, case: DirectoryLogicalCase, site: Site) -> JoinedOracle {
    assert_eq!((f.original,f.cursor,f.association,f.construction),(11,0,17,23));
    let first = f.offset == 0;
    let final_frame = f.offset+f.byte_len/4 == f.shape.iter().product::<usize>();
    let (creates,finishes,discard_roles,snapshot_roles,payload,finish_leaf):
        (usize,usize,Vec<Identity>,Vec<Identity>,bool,bool) = match site {
        Site::Success => (if first {2} else {0},if final_frame {2} else {0},vec![],vec![],true,final_frame),
        Site::EncodedNew => (1,0,vec![],vec![],false,false),
        Site::RawNew => (2,0,vec![JOIN_ENCODED],vec![],false,false),
        Site::ScannerWriteFailure => (2,0,vec![JOIN_RAW],vec![],true,false),
        Site::RawFailure => (2,0,vec![JOIN_ENCODED],vec![],true,false),
        Site::ScanFinish => (2,0,vec![JOIN_ENCODED,JOIN_RAW],vec![],true,true),
        Site::EncodedFinish => (2,1,vec![JOIN_RAW],vec![],true,true),
        Site::RawFinish => (2,2,vec![],vec![JOIN_ENCODED],true,true),
        Site::Digest => (2,2,vec![],vec![JOIN_ENCODED,JOIN_RAW],true,true),
        _ => panic!("scenario not independently enumerated"),
    };
    let success = site == Site::Success;
    if !success { assert!(first && final_frame); }
    let mut families = independent_success_typed(f);
    if !success {
        let mut changed = independent_typed_changed_prefix(f,AppendPath { site,unwind:false });
        for family in [0,1,2,3,6,7,11,17] { families[family] = std::mem::take(&mut changed[family]); }
        // All these scenarios passed binding/shape/frame guards (families 4/5).
        // Both early creation refusals precede gamma and norm construction.
        if !payload { families[8] = Oracle::default(); families[9] = Oracle::default(); }
        if site != Site::Digest { families[12] = Oracle::default(); }
        for family in [13,14,15,16] { families[family] = Oracle::default(); }
    }
    let mut caller = (0,0,0); let mut inline = 0;
    for o in families { caller.0 += o.k; caller.1 += o.v; caller.2 += o.p; inline += o.inline; }
    let elements = f.shape.iter().product();
    let columns = if f.shape.len() == 2 { Some(f.shape[1]) } else { None };
    let mut leaf = 0u128;
    for (selected,new,pay,finish) in [(first,true,false,false),(payload,false,true,false),(finish_leaf,false,false,true)] {
        if selected {
            let (work,control,_) = super::super::super::compact_publisher_scan::append_transaction_leaf_typed(
                elements,columns,f.gamma,f.norm,f.offset,f.byte_len,new,pay,finish).unwrap();
            leaf += work as u128; inline += control;
        }
    }
    let q = public_file_lifecycle_logical_quote_v1().unwrap();
    let d = directory_interior_logical_quote_v1(case).unwrap();
    let reached = source_term_sum(&[(q.create_computed_in,creates),(d.path,3*creates),(d.check,creates),
        (q.finish_file,finishes),(q.discard_pending_file,discard_roles.len()),
        (q.release_snapshot_handle,snapshot_roles.len()),(q.release_last_file_backing,snapshot_roles.len())]);
    let future = if success && final_frame {
        source_term_sum(&[(q.release_snapshot_handle,2),(q.release_last_file_backing,2)])
    } else if success { source_term_sum(&[(q.discard_pending_file,2)]) } else { (0,0,0,0) };
    inline += reached.3+future.3;
    let mut owners = Vec::new();
    for identity in discard_roles.iter().copied() {
        owners.push((identity,LogicalOwnerKind::Pending,LogicalOwnerTiming::ReachedCleanup,q.discard_pending_file));
    }
    for identity in snapshot_roles.iter().copied() {
        owners.push((identity,LogicalOwnerKind::SnapshotHandle,LogicalOwnerTiming::ReachedCleanup,q.release_snapshot_handle));
        owners.push((identity,LogicalOwnerKind::LastFileBacking,LogicalOwnerTiming::ReachedCleanup,q.release_last_file_backing));
    }
    if success {
        for identity in [JOIN_ENCODED,JOIN_RAW] {
            if final_frame {
                owners.push((identity,LogicalOwnerKind::SnapshotHandle,LogicalOwnerTiming::FutureReserve,q.release_snapshot_handle));
                owners.push((identity,LogicalOwnerKind::LastFileBacking,LogicalOwnerTiming::FutureReserve,q.release_last_file_backing));
            } else { owners.push((identity,LogicalOwnerKind::Pending,LogicalOwnerTiming::FutureReserve,q.discard_pending_file)); }
        }
    }
    // Independent full-facet requirement/multiplicity list for these prefixes.
    // Availability of logical leaves removes NONE of these residual requirements.
    let mut imports = vec![(Import::IngressPhase,1),(Import::IngressAdmission,1),
        (Import::CollectorAttemptDrop,1),(Import::IngressCallableAbi,1),
        (Import::OriginalPrepay,1),(Import::ChargeResizePeak,1),(Import::ScannerPremises,1)];
    if creates != 0 { imports.push((Import::TypedWriterCreationBody,creates)); }
    if finishes != 0 { imports.push((Import::TypedWriterFinishBody,finishes)); }
    imports.push((Import::ActualDirectoryBody,1));
    let cleanup = discard_roles.len()+snapshot_roles.len();
    if cleanup != 0 { imports.push((Import::PendingRemainingRetirement,cleanup)); }
    imports.push((Import::LastDirectoryArc,1));
    if f.gamma && payload { imports.push((Import::VecZeroAllocator,1)); }
    // The open caller requirement deliberately reserves the publication clone
    // facet on every normal success, even an interior frame without publication.
    if success { imports.push((Import::CloneStringAllocator,1)); }
    if f.norm.is_some() && payload { imports.push((Import::NormConstructFinishRetire,1)); }
    imports.extend([(Import::RegistryLookupInsertClear,1),(Import::SnapshotVecGrowthDrop,1)]);
    if !success { imports.push((Import::CollectionAndManifestDrop,1)); }
    imports.extend([(Import::PredecessorQueryAndDebit,1),(Import::ResidentCapacity,1)]);
    if !success { imports.push((Import::PublicCancelRetirement,1)); }
    JoinedOracle { caller,leaf,inline,reached,future,creates,finishes,
        case: if creates == 0 { None } else { Some(case) },owners,imports }
}

// Handwritten typed residual ledger: no production IMPORTS or observed path
// requirements generate it. Costs are residual synthetic arithmetic only.
const TYPED_RESIDUAL_IDS: [Import;21] = [Import::IngressPhase,Import::IngressAdmission,
    Import::CollectorAttemptDrop,Import::IngressCallableAbi,Import::OriginalPrepay,
    Import::ChargeResizePeak,Import::ScannerPremises,Import::TypedWriterCreationBody,
    Import::TypedWriterFinishBody,Import::ActualDirectoryBody,Import::PendingRemainingRetirement,
    Import::LastDirectoryArc,Import::VecZeroAllocator,Import::CloneStringAllocator,
    Import::NormConstructFinishRetire,Import::RegistryLookupInsertClear,
    Import::SnapshotVecGrowthDrop,Import::CollectionAndManifestDrop,
    Import::PredecessorQueryAndDebit,Import::ResidentCapacity,Import::PublicCancelRetirement];
fn typed_residual_ledger() -> Dependencies {
    Dependencies { entries: TYPED_RESIDUAL_IDS.into_iter().map(|id| (id,Contract::Synthetic {
        original:11,work:7,backing:13,escaped_capacity:4096 })).collect() }
}

#[test]
fn typed_integrated_lifecycle_first_interior_final_and_conditional_directory_oracle() {
    let q = public_file_lifecycle_logical_quote_v1().unwrap();
    for case in [DirectoryLogicalCase::OwnedFallback,DirectoryLogicalCase::OwnedPendingRaw,DirectoryLogicalCase::DirectRaw] {
        let d = directory_interior_logical_quote_v1(case).unwrap();
        for norm in [false,true] {
            for (offset,n,creates,finishes) in [(0,6,2,2),(0,3,2,0),(2,2,0,0),(2,4,0,2)] {
                let f = facts(6,offset,n,true,norm);
                let paths = local_inventory_typed_conditional(&f,case).unwrap();
                let a = terminal(&paths,Site::Success);
                let reached = [(q.create_computed_in,creates),(d.path,3*creates),(d.check,creates),
                    (q.finish_file,finishes)];
                let future = if finishes != 0 {
                    vec![(q.release_snapshot_handle,2),(q.release_last_file_backing,2)]
                } else { vec![(q.discard_pending_file,2)] };
                assert_lifecycle_terms(&a.lifecycle,&reached,&future);
                assert_eq!((a.lifecycle.creates,a.lifecycle.finishes),(creates,finishes));
                assert_eq!(a.lifecycle.conditional_directory,if creates == 0 { None } else { Some(case) });
                if offset != 0 && finishes == 0 {
                    assert_eq!(a.lifecycle.work,Work::zero());
                    assert_eq!(a.lifecycle.control_union,0); // future Pending is not an executed discard
                }
                let expected = joined_oracle(&f,case,Site::Success);
                assert_eq!(expected.validate(a),Ok(()));
                for id in [Import::ActualDirectoryBody,Import::LastDirectoryArc,
                    Import::ResidentCapacity,Import::PredecessorQueryAndDebit] {
                    assert!(a.imports.iter().any(|i| i.id == id));
                }
                assert!(matches!(quote_append_attempt_typed(&f,&Dependencies::unresolved()),Err(AppendQuoteError::Unresolved(_))));
            }
        }
    }
    let f = absent_facts(false);
    let (paths,elements) = candidates(&f).unwrap();
    let cache = LeafCache::prepare_conditional(&f,&paths,elements,true,DirectoryLogicalCase::DirectRaw).unwrap();
    assert!(cache.lifecycle.is_none() && cache.directory.is_none());
    let paths = local_inventory_typed(&f).unwrap();
    assert_lifecycle_terms(&paths[0].lifecycle,&[],&[]);
    assert!(paths[0].lifetime.logical_obligations.is_empty());
    let legacy = local_inventory(&facts(6,0,6,false,false)).unwrap();
    for p in legacy { assert_lifecycle_terms(&p.lifecycle,&[],&[]); assert!(p.lifetime.logical_obligations.is_empty()); }
}

#[test]
fn typed_integrated_lifecycle_refusal_write_finish_and_cleanup_owner_oracle() {
    let q = public_file_lifecycle_logical_quote_v1().unwrap();
    let d = directory_interior_logical_quote_v1(DirectoryLogicalCase::OwnedPendingRaw).unwrap();
    for norm in [false,true] {
        let f = facts(6,0,6,false,norm);
        let paths = local_inventory_typed(&f).unwrap();
        // Exact source-prefix unions. Failures of write v1 and finish already
        // own their Pending; only the OTHER live writer is discarded here.
        for (site,creates,finishes,discard,handle,last_backing) in [
            (Site::EncodedNew,1,0,0,0,0),(Site::RawNew,2,0,1,0,0),
            (Site::ScannerWriteFailure,2,0,1,0,0),(Site::RawFailure,2,0,1,0,0),
            (Site::ScanFinish,2,0,2,0,0),(Site::EncodedFinish,2,1,1,0,0),
            (Site::RawFinish,2,2,0,1,1),(Site::Digest,2,2,0,2,2)] {
            let a = terminal(&paths,site);
            assert_lifecycle_terms(&a.lifecycle,&[(q.create_computed_in,creates),(d.path,3*creates),
                (d.check,creates),(q.finish_file,finishes),(q.discard_pending_file,discard),
                (q.release_snapshot_handle,handle),(q.release_last_file_backing,last_backing)],&[]);
            assert_eq!(joined_oracle(&f,DirectoryLogicalCase::OwnedPendingRaw,site).validate(a),Ok(()));
        }
        // Recoverable and unwind prefixes retain native/public-cancel differences
        // without moving those diagnostic/ingress imports into lifecycle prices.
        for a in paths.iter().filter(|a| a.path.unwind) {
            assert!(!a.lifetime.public_checked && !a.lifetime.public_cancel);
            assert!(a.imports.iter().any(|i| i.id == Import::CollectionAndManifestDrop));
        }
    }
    // Low-level composition is checked, never allowed to wrap or close imports.
    let mut c = LifecycleContribution::empty();
    assert!(c.include(PublicFileLogicalWork { helper_calls:u64::MAX,visits:1,
        potential_bytes:0,control_bytes:0 },false).is_err());
}

#[test]
fn typed_integrated_lifecycle_initial_sum_and_residual_only_synthetic_gate() {
    let case = DirectoryLogicalCase::OwnedPendingRaw;
    for gamma in [false,true] {
        for norm in [false,true] {
            for (offset,n) in [(0,6),(0,3),(2,2),(2,4)] {
                let f = facts(6,offset,n,gamma,norm);
                let sites = if offset == 0 && n == 6 { vec![Site::EncodedNew,Site::RawNew,
                    Site::ScannerWriteFailure,Site::RawFailure,Site::ScanFinish,
                    Site::EncodedFinish,Site::RawFinish,Site::Digest,Site::Success] }
                    else { vec![Site::Success] };
                // Expected maxima come ONLY from handwritten caller events,
                // contracted leaves, literal owner scenarios and residual list.
                let expected: Vec<_> = sites.iter().map(|site| joined_oracle(&f,case,*site)).collect();
                let work = expected.iter().map(JoinedOracle::total_with_residuals).max().unwrap();
                let inline = expected.iter().map(|e| e.inline).max().unwrap();
                let selected: Vec<_> = local_inventory_typed(&f).unwrap().into_iter()
                    .filter(|p| !p.path.unwind && sites.contains(&p.path.site)).collect();
                assert_eq!(selected.len(),sites.len());
                for (site,e) in sites.iter().zip(&expected) {
                    assert_eq!(e.validate(terminal(&selected,*site)),Ok(()));
                }
                let result = close_append_paths(&f,&typed_residual_ledger(),selected).unwrap();
                assert_eq!(result.logical_work as u128,work);
                assert_eq!(result.logical_inline_union,inline);
                assert!(result.synthetic_imports_only && result.predecessor_still_required);
            }
        }
    }
    let f = facts(6,0,6,true,true);
    assert!(quote_append_attempt_typed(&f,&typed_residual_ledger()).is_ok());
    assert!(matches!(quote_append_attempt_typed(&f,&Dependencies::unresolved()),
        Err(AppendQuoteError::Unresolved(Import::IngressPhase))));
    // Delete EVERY reached typed/full requirement, not just turn its contract
    // into Unresolved. An otherwise complete residual ledger must refuse exactly
    // the missing key, including both typed bodies and all owner/native facets.
    for id in TYPED_RESIDUAL_IDS {
        let mut missing = typed_residual_ledger();
        missing.entries.retain(|(key,_)| *key != id);
        assert!(matches!(quote_append_attempt_typed(&f,&missing),
            Err(AppendQuoteError::Unresolved(key)) if key == id));
        let mut unresolved = typed_residual_ledger();
        *unresolved.entries.iter_mut().find(|(key,_)| *key == id).unwrap() = (id,Contract::Unresolved);
        assert!(matches!(quote_append_attempt_typed(&f,&unresolved),
            Err(AppendQuoteError::Unresolved(key)) if key == id));
    }
}

#[test]
fn typed_integrated_lifecycle_cache_query_source_contract() {
    let source = include_str!("compact_publisher_append_quote.rs");
    let cache = source.split_once("fn prepare_conditional(").unwrap().1
        .split_once("\nfn inventory(").unwrap().0;
    // A single source call site for each pure leaf, outside alternative traversal.
    // These pins are not dynamic execution counts or native test evidence.
    assert_eq!(cache.matches("public_file_lifecycle_logical_quote_v1()").count(),1);
    assert_eq!(cache.matches("directory_interior_logical_quote_v1(case)").count(),1);
    assert!(cache.contains("if typed && (creates || finishes || f.encoded.is_some() || f.raw.is_some())"));
    assert!(cache.contains("if creates {"));
    assert!(!cache.contains(".state.lock()") && !cache.contains("tempfile::tempfile"));
    // Actual consumption is direct K/V/P, never ExpressionRow's other recipe.
    let component = source.split_once("impl LifecycleContribution {").unwrap().1
        .split_once("#[derive(Debug)]\nstruct LifetimeTrace").unwrap().0;
    assert!(component.contains("k: logical.helper_calls, v: logical.visits, p: logical.potential_bytes"));
    assert!(!component.contains("ExpressionRow {"));
}

#[test]
fn typed_integrated_lifecycle_independent_validator_rejects_component_and_owner_mutations() {
    let f = facts(6,0,6,true,true);
    let case = DirectoryLogicalCase::OwnedPendingRaw;
    let expected = joined_oracle(&f,case,Site::Success);
    let q = public_file_lifecycle_logical_quote_v1().unwrap();
    let d = directory_interior_logical_quote_v1(case).unwrap();
    fn delete_term(a: &mut AppendInventory, q: PublicFileLogicalWork, n: usize, future: bool) {
        let c = &mut a.lifecycle;
        let work = if future { &mut c.reserved_work } else { &mut c.work };
        work.k -= q.helper_calls*n as u64; work.v -= q.visits*n as u64;
        work.p -= q.potential_bytes*n as u64;
        if future { c.future_control_union -= q.control_bytes*n; }
        else { c.control_union -= q.control_bytes*n; }
        a.logical_inline_union -= q.control_bytes*n;
    }
    // Deletions change component AND joined inline consistently: an internal
    // self-consistency check alone would miss them. Expected prices/owners are
    // never recomputed from the changed values.
    for mutation in 0..15 {
        let mut actual = local_inventory_typed(&f).unwrap().into_iter()
            .find(|p| p.path == AppendPath { site:Site::Success,unwind:false }).unwrap();
        assert_eq!(expected.validate(&actual),Ok(()));
        match mutation {
            0 => delete_term(&mut actual,q.create_computed_in,1,false),
            1 => delete_term(&mut actual,d.path,3,false),
            2 => delete_term(&mut actual,d.check,1,false),
            3 => delete_term(&mut actual,q.finish_file,1,false),
            4 => delete_term(&mut actual,q.release_snapshot_handle,1,true),
            5 => delete_term(&mut actual,q.release_last_file_backing,1,true),
            6 => { actual.lifetime.logical_obligations.pop().unwrap(); }
            7 => { // Keep count, kind, timing and work; duplicate Encoded for Raw.
                let o = actual.lifetime.logical_obligations.iter_mut().find(|o|
                    o.identity == JOIN_RAW && o.kind == LogicalOwnerKind::SnapshotHandle).unwrap();
                o.identity = JOIN_ENCODED;
            }
            8 => actual.lifetime.logical_obligations.retain(|o| o.identity != JOIN_RAW),
            9 => actual.lifetime.logical_obligations[0].logical.potential_bytes += 1,
            10 => actual.lifetime.logical_obligations[0].kind = LogicalOwnerKind::Pending,
            11 => actual.lifetime.logical_obligations[0].timing = LogicalOwnerTiming::ReachedCleanup,
            12 => { // Delete lifecycle-to-inline consumption, leaving its Work intact.
                actual.logical_inline_union -= expected.reached.3+expected.future.3;
            }
            13 => actual.lifecycle.work.p += 1,
            _ => actual.lifetime.logical_obligations[0].identity.occurrence += 1,
        }
        assert!(expected.validate(&actual).is_err(),"undetected mutation {mutation}");
    }
}

#[test]
fn typed_integrated_lifecycle_valid_input_accumulation_and_inline_overflows() {
    let large = PublicFileLogicalWork::checked_source_union(u64::MAX-1,0,0,0).unwrap();
    let two = PublicFileLogicalWork::checked_source_union(2,0,0,0).unwrap();
    let almost = PublicFileLogicalWork::checked_source_union(u64::MAX-2,0,0,0).unwrap();
    let call = PublicFileLogicalWork::checked_source_union(0,1,0,0).unwrap();
    for future in [false,true] {
        for (a,b) in [(large,two),(almost,call)] {
            assert!(a.total_work().is_some() && b.total_work().is_some());
            let mut c = LifecycleContribution::empty();
            c.include(a,future).unwrap();
            // First pair overflows V; second fits every scalar component but
            // overflows K+V+P. Exercise both reached and future buckets.
            assert_eq!(c.include(b,future),Err(AppendQuoteError::Bounds));
        }
    }
    let mut c = LifecycleContribution::empty();
    c.include(almost,false).unwrap(); c.include(call,true).unwrap();
    assert!(c.work.total().is_ok() && c.reserved_work.total().is_ok());
    assert_eq!(c.work.add(c.reserved_work),Err(AppendQuoteError::Bounds));
    let f = facts(6,0,6,true,true);
    let mut a = local_inventory_typed(&f).unwrap().into_iter()
        .find(|p| p.path == AppendPath { site:Site::Success,unwind:false }).unwrap();
    a.lifecycle = c;
    assert!(matches!(close_append_paths(&f,&typed_residual_ledger(),vec![a]),Err(AppendQuoteError::Bounds)));

    // Isolate control transport arithmetic. These field-valid synthetic leaves
    // have valid work totals; they are NOT claimed source-census receipts or
    // actual layouts. Unlike MAX+1 work, each input passes include's work gate.
    for future in [false,true] {
        let mut c = LifecycleContribution::empty();
        let huge = PublicFileLogicalWork { control_bytes:usize::MAX,..PublicFileLogicalWork::default() };
        let one = PublicFileLogicalWork { control_bytes:1,..PublicFileLogicalWork::default() };
        assert_eq!((huge.total_work(),one.total_work()),(Some(0),Some(0)));
        c.include(huge,future).unwrap();
        assert_eq!(c.include(one,future),Err(AppendQuoteError::Bounds));
    }
    let f = facts(6,2,4,false,false);
    let p = AppendPath { site:Site::Success,unwind:false };
    let caller_inline: usize = independent_success_typed(&f).iter().map(|o| o.inline).sum();
    assert!(caller_inline > 1);
    for last_control in [0usize,1] {
        let mut cache = LeafCache::prepare_conditional(&f,&[p],Some(6),true,
            DirectoryLogicalCase::OwnedPendingRaw).unwrap();
        let zero = PublicFileLogicalWork::default();
        cache.lifecycle = Some(PublicFileLifecycleLogicalQuote {
            create_computed_in:zero,create_authenticated_in:zero,
            finish_file:PublicFileLogicalWork { control_bytes:usize::MAX/2,..zero },
            discard_pending_file:zero,release_snapshot_handle:zero,
            release_last_file_backing:PublicFileLogicalWork { control_bytes:last_control,..zero },
        });
        let mut trace = lifetime(&f,p,Some(6)).unwrap();
        let c = lifecycle_contribution(&f,p,Some(6),&cache,&mut trace).unwrap();
        assert_eq!((c.control_union,c.future_control_union),(usize::MAX-1,2*last_control));
        assert_eq!((c.work.total(),c.reserved_work.total()),(Ok(0),Ok(0)));
        if last_control == 0 {
            assert_eq!((usize::MAX-1).checked_add(caller_inline),None);
        } else { assert_eq!((usize::MAX-1).checked_add(2),None); }
        // last_control=1: cross-bucket control sum overflows. =0: bucket sum
        // fits, but caller inline + lifecycle inline overflows at the real join.
        assert!(matches!(inventory_specialized(&f,p,Some(6),&cache,&[],true),Err(AppendQuoteError::Bounds)));
    }
}

fn facts(elements: usize, offset: usize, n: usize, gamma: bool, norm: bool) -> AppendFacts {
    let mut f = AppendFacts {
        original: 11, root: 11, directory_original: 11, association: 17,
        cursor: 0, construction: 23, shape: vec![elements], key_len: 6,
        expected_key_len: 6, key_matches: true, supplied_offset: offset,
        offset, byte_len: n * 4, visits: 19,
        ready: true, collecting: true, failed: false,
        public: true, compact_present: true, retained: true, raw_host: false, custody: CustodyFacts::Started, gamma,
        norm: norm.then_some((elements, 1, 2)),
        scanner_live: offset != 0, encoded: None, raw: None,
        scanner_offset: (offset != 0).then_some(offset), encoded_written: None, raw_written: None,
        gamma_live: gamma && offset != 0, norm_live: norm && offset != 0,
        capacities: Capacities {
            key: 12, shape: 3, gamma: if gamma { elements } else { 0 },
            snapshots_len: 0, snapshots_capacity: 1, shapes_len: 1,
            tensor_population: 0, norm_population: 0, tensor_old: None, norm_old: None,
            manifest_baseline: 256, collection_baseline: 512,
            used: 1500, manifest_charge: 400, collection_charge: 600,
        },
    };
    if offset != 0 {
        f.encoded = Some(expected_identity(&f, Role::Encoded));
        f.raw = Some(expected_identity(&f, Role::Raw));
        f.encoded_written = Some(offset * 8);
        f.raw_written = Some(offset * 4);
    }
    f
}

fn synthetic(original: u64) -> Dependencies {
    // Test-only arithmetic inputs, deliberately not exported as owner contracts.
    Dependencies { entries: IMPORTS.into_iter().map(|id| (id,
        Contract::Synthetic { original, work: 7, backing: 13, escaped_capacity: 4096 })).collect() }
}

fn terminal<'a>(paths: &'a [AppendInventory], site: Site) -> &'a AppendInventory {
    paths.iter().find(|p| p.path.site == site && !p.path.unwind).unwrap()
}

macro_rules! size_sum {
    ($($t:ty),+ $(,)?) => { 0usize $(+ std::mem::size_of::<$t>())+ };
}
#[derive(Default)]
struct Oracle { k: u128, v: u128, p: u128, inline: usize }
impl Oracle {
    fn call(&mut self, b: usize, c: usize) {
        self.k += c as u128;
        self.p += 2 * b as u128 * c as u128;
        if c != 0 { self.inline += b; }
    }
    fn ctl(&mut self, b: usize, e: usize, c: usize) {
        self.v += e as u128 * c as u128;
        self.p += 2 * b as u128 * (e as u128 + 1) * c as u128;
        if c != 0 { self.inline += b; }
    }
    fn assert(&self, inventory: &AppendInventory) {
        assert_eq!((inventory.local.k as u128, inventory.local.v as u128, inventory.local.p as u128),
            (self.k, self.v, self.p));
        assert_eq!(inventory.logical_inline_union, self.inline);
    }
}

fn oracle_call<A, T>(o: &mut Oracle, n: usize) {
    o.call(std::mem::size_of::<A>() + 2 * std::mem::size_of::<T>(), n);
}
fn oracle_question<T>(o: &mut Oracle, n: usize) {
    o.ctl(size_sum!(ControlFlow<Result<Infallible, Error>, T>,
        Result<Infallible, Error>, Result<Infallible, Error>, Error, Error), 3, n);
}
fn oracle_map<E, T, F: FnOnce(E) -> T>(o: &mut Oracle, f: F, n: usize) {
    // Callback only. Source adapter receiver/container returns are enumerated
    // separately; a callback Error result is never a mapped Result<_,Error>.
    o.ctl(3 * std::mem::size_of_val(&f) + 2 * std::mem::size_of::<(E,)>()
        + std::mem::size_of::<E>() + 2 * std::mem::size_of::<T>(), 4, n);
    o.call(0, n); // actual FnOnce dispatch, NOT the enclosing adapter
}
fn oracle_allocation<S>(o: &mut Oracle, n: usize) {
    // Independent expansion of source `producer.map_err(allocation)`: moved
    // String callback, concrete map_err receiver and two mapped Result slots,
    // then the ignored argument's one disposal loan and drop call.
    oracle_map::<String, Error, _>(o, allocation, n);
    o.ctl(size_sum!(Result<S, String>, Result<S, Error>, Result<S, Error>), 1, n);
    o.call(0, n); // map_err even on its successful producer-result alternative
    oracle_call::<(&mut String,), ()>(o, n);
}
fn oracle_take<T>(o: &mut Oracle, n: usize) {
    oracle_call::<(&mut Option<T>,), Option<T>>(o, n);
    oracle_call::<(Option<T>, Error), Result<T, Error>>(o, n);
    oracle_question::<T>(o, n);
}

fn absent_facts(raw_host: bool) -> AppendFacts {
    AppendFacts { original: 11, root: 0, directory_original: 0, association: 0,
        cursor: 0, construction: 0, shape: vec![], key_len: 6, expected_key_len: 0,
        key_matches: false, supplied_offset: 7, offset: 0, byte_len: 3, visits: 0,
        ready: false, collecting: false, failed: false, public: true, compact_present: false,
        retained: false, raw_host, custody: CustodyFacts::Legacy, gamma: false, norm: None,
        scanner_live: false, encoded: None, raw: None, scanner_offset: None,
        encoded_written: None, raw_written: None, gamma_live: false, norm_live: false,
        capacities: Capacities { key: 0, shape: 0, gamma: 0, snapshots_len: 0,
            snapshots_capacity: 0, shapes_len: 0, tensor_population: 0, norm_population: 0,
            tensor_old: None, norm_old: None, manifest_baseline: 0, collection_baseline: 0,
            used: 1500, manifest_charge: 0, collection_charge: 0 } }
}

#[test]
fn typed_absent_compact_independent_entry_checked_cancel_oracles() {
    use crate::replicated_decoder::program::source_entry::ingress::RawHost;
    // Companion runtime tests: typed_absent_compact_is_binding_and_checked_cancels_without_noncompact_fallback
    // and typed_checked_absent_compact_preserves_actual_raw_host_early_return.
    // This synthetic census supplies no admission, native destructor or issuer evidence.
    for raw_host in [false, true] {
        let f = absent_facts(raw_host);
        let paths = local_inventory_typed(&f).unwrap();
        assert_eq!(paths.len(), 1);
        let actual = &paths[0];
        assert_eq!(actual.path, AppendPath { site: Site::AbsentCompact, unwind: false });
        let mut o = Oracle::default();
        o.ctl(size_sum!(Option<Box<CompactPublisher>>, &mut Option<Box<CompactPublisher>>,
            Option<&mut Box<CompactPublisher>>), 2, 1);
        o.ctl(size_sum!(Error, Result<(), Error>), 2, 1);
        o.ctl(size_of::<Result<(), Error>>(), 1, 1);
        oracle_call::<(&mut Publisher, Result<(), Error>), Result<(), Error>>(&mut o, 1);
        o.ctl(size_sum!(&Result<(), Error>, bool), 2, 1);
        oracle_call::<(&mut Publisher,), ()>(&mut o, 1);
        o.ctl(size_of::<&Option<RawHost>>(), 1, 1);
        oracle_call::<(&Option<RawHost>,), bool>(&mut o, 1);
        o.ctl(size_of::<bool>(), 1, 1);
        if !raw_host {
            o.ctl(size_sum!(&mut Option<Box<CompactPublisher>>, Option<&mut Box<CompactPublisher>>), 2, 1);
            o.ctl(size_sum!(Option<Box<CompactPublisher>>, Option<Box<CompactPublisher>>), 2, 1);
            o.ctl(size_of::<bool>(), 1, 1);
            oracle_call::<(&mut Vec<Zeroizing<Vec<i64>>>,), ()>(&mut o, 1);
            o.ctl(size_sum!(Option<Arc<Program>>, Option<Arc<Program>>), 2, 1);
            o.ctl(size_sum!(Option<source_norms::BlockScan>, Option<source_norms::BlockScan>), 2, 1);
        }
        o.ctl(size_sum!(Result<(), Error>, Result<(), Error>), 2, 1);
        o.assert(actual);
        assert_eq!(actual.delegated_leaf, 0);
        assert!(actual.callback_abi.is_empty());
        assert!(actual.rows.iter().all(|r| [0, 17].contains(&r.family)));
        assert!(actual.lifetime.owners.is_empty());
        assert!(!actual.lifetime.payload_before_map_clear && !actual.lifetime.custody_failed);
        assert!(actual.lifetime.public_checked && actual.lifetime.public_cancel);
        assert_eq!(actual.lifetime.outer_retired_assignment, !raw_host);
        assert!(!actual.lifetime.legacy_retired); // no compact Stage to retire
        assert_eq!(actual.resident.prospective_total, 1500);
        assert_eq!(actual.imports.iter().map(|i| i.id).collect::<Vec<_>>(),
            [Import::PublicCancelRetirement, Import::PredecessorQueryAndDebit, Import::ResidentCapacity]);
        assert!(matches!(quote_append_attempt_typed(&f, &Dependencies::unresolved()),
            Err(AppendQuoteError::Unresolved(Import::PublicCancelRetirement))));
        assert!(local_inventory(&f).is_err()); // legacy domain unchanged
    }
    for invalid in 0..5 {
        let mut f = absent_facts(false);
        match invalid {
            0 => f.retained = true,
            1 => f.custody = CustodyFacts::Pending,
            2 => f.scanner_live = true,
            3 => f.directory_original = 11,
            _ => f.capacities.manifest_charge = 1,
        }
        assert!(matches!(local_inventory_typed(&f),
            Err(AppendQuoteError::Inconsistent("absent compact observations"))));
    }
}

// Independently written SUCCESS source-event lists, partitioned by source family.
// Do not read production rows, extents, event counts, pools or Work constants.
macro_rules! independent_success_definition {
($name:ident, $outer:ty, $work:ty, $apply:ident, $scan:ident, $create:ident, $finish:ident, $typed:expr) => {
fn $name(f: &AppendFacts) -> [Oracle; 18] {
    let mut out: [Oracle; 18] = std::array::from_fn(|_| Oracle::default());
    let first = usize::from(f.offset == 0);
    let elements: usize = f.shape.iter().product();
    let last = usize::from(f.offset + f.byte_len / 4 == elements);
    let g = usize::from(f.gamma);
    let n = usize::from(f.norm.is_some());
    let r = f.shape.len();
    let o = &mut out[0];
    o.ctl(size_sum!(Option<Box<CompactPublisher>>, &mut Option<Box<CompactPublisher>>,
        Option<&mut Box<CompactPublisher>>), 2, 1);
    oracle_call::<(&mut CompactPublisher, &str, usize, &[u8]), Result<(), $outer>>(o, 1);
    o.ctl(size_of::<Result<(), $outer>>(), 1, 1);
    oracle_call::<(&mut Publisher, Result<(), $outer>), Result<(), $outer>>(o, 1);
    let o = &mut out[1];
    oracle_call::<(&CompactPublisher,), bool>(o, 1);
    oracle_call::<(&Option<CompactDirectoryCustody>,), Option<&CompactDirectoryCustody>>(o, 1);
    oracle_map(o, readiness_callback(), 1);
    o.ctl(size_sum!(Option<&CompactDirectoryCustody>, bool, bool), 1, 1);
    o.call(0, 1);
    o.ctl(size_sum!(CompactDirectoryState, bool), 2, 1);
    o.ctl(size_of::<bool>(), 2, 1);
    let o = &mut out[2];
    o.ctl(size_sum!(&mut Stage, &mut SourceCollector<Collection>), 2, 1);
    o.ctl(size_sum!(usize, usize, u64), 3, 1);
    oracle_call::<(&[u8],), usize>(o, 1);
    o.ctl(size_sum!(u64, u64, u64), 2, 1);
    oracle_call::<(u64, u64), Option<u64>>(o, 1);
    oracle_call::<(Option<u64>, $work), Result<u64, $work>>(o, 1);
    o.ctl(size_sum!(ControlFlow<Result<Infallible, $work>, u64>,
        Result<Infallible, $work>, Result<(), $outer>), 3, 1);
    let o = &mut out[3];
    fn actual_apply<F>(o: &mut Oracle, _: F) {
        oracle_call::<(&str, usize, &[u8]), F>(o, 1);
        o.ctl(2 * size_of::<F>() + size_sum!(&str, usize, &[u8]), 2, 1);
        o.ctl(size_of::<F>() + 2 * size_of::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan)>()
            + size_sum!(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan,
                Result<(), Error>, Result<(), Error>), 3, 1);
    }
    actual_apply(o, $apply("weight", f.offset, &[]));
    let o = &mut out[4];
    oracle_call::<(&OwnedBudget,), &pllm_garble::shared_allocation::Budget>(o, 1);
    oracle_call::<(&OriginalSourcePlan,), &pllm_garble::shared_allocation::Budget>(o, 1);
    oracle_call::<(&pllm_garble::shared_allocation::Budget, &pllm_garble::shared_allocation::Budget), bool>(o, 1);
    o.ctl(size_sum!(bool, Error), 2, 1);
    let o = &mut out[5];
    oracle_call::<(&[(String, Vec<usize>)], usize), Option<&(String, Vec<usize>)>>(o, 1);
    oracle_call::<(Option<&(String, Vec<usize>)>, Error), Result<&(String, Vec<usize>), Error>>(o, 1);
    oracle_question::<&(String, Vec<usize>)>(o, 1);
    oracle_call::<(&String, &str), bool>(o, 1);
    o.ctl(size_sum!(&String, &Vec<usize>, (usize, usize), bool), 2, 1);
    oracle_call::<(&[usize],), std::slice::Iter<'_, usize>>(o, 1);
    oracle_call::<(&mut std::slice::Iter<'_, usize>,), Option<&usize>>(o, r + 1);
    fn actual_fold<F>(o: &mut Oracle, _: F, r: usize) {
        oracle_call::<(&mut std::slice::Iter<'_, usize>, usize, F), Result<usize, Error>>(o, 1);
        o.ctl(size_sum!((F, F, &mut F), (usize, &usize), (usize, &usize), usize, &usize,
            Result<usize, Error>, Result<usize, Error>), 4, r);
        o.call(0, r);
    }
    actual_fold(o, shape_product_callback(), r);
    oracle_call::<(usize, usize), Option<usize>>(o, r);
    oracle_call::<(Option<usize>, Error), Result<usize, Error>>(o, r);
    oracle_question::<usize>(o, r);
    oracle_question::<usize>(o, 1);
    oracle_call::<(&[u8],), bool>(o, 1);
    oracle_call::<(&[u8],), usize>(o, 1);
    o.ctl(size_sum!(usize, bool), 1, 1);
    oracle_call::<(&[u8],), usize>(o, 1);
    o.ctl(size_sum!(usize, bool), 2, 1);
    oracle_call::<(&[u8],), usize>(o, 1);
    oracle_call::<(usize, usize), Option<usize>>(o, 1);
    fn actual_end<F>(o: &mut Oracle, f: F) where F: FnOnce(usize) -> bool {
        oracle_call::<(&usize,), F>(o, 1);
        oracle_map(o, f, 1);
    }
    actual_end(o, checked_end_callback(&elements));
    o.ctl(size_sum!(Option<usize>, bool, bool), 1, 1);
    o.call(0, 1);
    o.ctl(size_sum!(usize, bool), 3, 1);
    let o = &mut out[6];
    o.ctl(size_sum!(usize, bool), 1, 1);
    o.ctl(size_sum!(&Vec<usize>, usize, usize, Option<usize>), 3, first);
    $scan::<Scan>(o, first);
    oracle_question::<Scan>(o, first);
    o.ctl(size_sum!(Option<Scan>, Option<Scan>), 2, first);
    let o = &mut out[7];
    for _role in ["encoded", "raw"] {
        o.ctl(size_sum!(usize, u64), 1, first);
        oracle_call::<(u64, u64), Option<u64>>(o, first);
        oracle_call::<(Option<u64>, Error), Result<u64, Error>>(o, first);
        oracle_question::<u64>(o, first);
        oracle_call::<(&Arc<dyn pllm_core::public_file::SnapshotDirectory>,),
            Arc<dyn pllm_core::public_file::SnapshotDirectory>>(o, first);
        $create::<PublicFileWriter>(o, first);
        oracle_question::<PublicFileWriter>(o, first);
        o.ctl(size_sum!(Option<PublicFileWriter>, Option<PublicFileWriter>), 2, first);
    }
    let o = &mut out[8];
    oracle_call::<(&std::collections::BTreeSet<String>, &str), bool>(o, first);
    oracle_question::<Vec<i64>>(o, first * g);
    oracle_call::<(&Vec<i64>,), usize>(o, first * g);
    o.ctl(size_sum!(usize, usize, bool), 1, first * g);
    oracle_call::<(Vec<i64>,), Zeroizing<Vec<i64>>>(o, first * g);
    o.ctl(size_sum!(Option<Zeroizing<Vec<i64>>>, Option<Zeroizing<Vec<i64>>>), 2, first);
    let o = &mut out[9];
    oracle_call::<(&BTreeMap<String, (usize, usize, usize)>, &str), Option<&(usize, usize, usize)>>(o, first);
    oracle_map(o, norm_constructor_callback(), first * n);
    o.ctl(size_sum!(usize, usize, usize), 3, first * n);
    o.ctl(size_sum!(Option<&(usize, usize, usize)>, Option<Result<source_norms::BlockScan, Error>>,
        Option<Result<source_norms::BlockScan, Error>>), 2, first);
    o.call(0, first); // Option::map still executes for None
    oracle_call::<(Option<Result<source_norms::BlockScan, Error>>,),
        Result<Option<source_norms::BlockScan>, Error>>(o, first);
    oracle_question::<Option<source_norms::BlockScan>>(o, first);
    o.ctl(size_sum!(Option<source_norms::BlockScan>, Option<source_norms::BlockScan>), 1, first);
    // A10 exclusively delegated; no second local row/write/offset fee.
    let o = &mut out[11];
    o.ctl(size_sum!(usize, usize, bool), 1, 1);
    oracle_take::<Scan>(o, last);
    $scan::<super::super::super::compact_publisher_scan::Summary>(o, last);
    oracle_question::<super::super::super::compact_publisher_scan::Summary>(o, last);
    for _role in ["encoded", "raw"] {
        oracle_take::<PublicFileWriter>(o, last);
        $finish::<PublicFile>(o, last);
        oracle_question::<PublicFile>(o, last);
    }
    let o = &mut out[12];
    oracle_call::<(&PublicFile,), [u8; 32]>(o, last);
    o.ctl(size_sum!([u8; 32], bool, Error), 2, last);
    let o = &mut out[13];
    oracle_call::<(&mut Option<Zeroizing<Vec<i64>>>,), Option<Zeroizing<Vec<i64>>>>(o, last);
    oracle_map(o, gamma_extraction_callback(), last * g);
    o.ctl(size_sum!(Option<Zeroizing<Vec<i64>>>, Option<Vec<i64>>, Option<Vec<i64>>), 2, last);
    o.call(0, last); // Option::map still executes for None
    oracle_call::<(&mut Zeroizing<Vec<i64>>,), &mut Vec<i64>>(o, last * g);
    oracle_call::<(&mut Vec<i64>,), Vec<i64>>(o, last * g);
    oracle_call::<(&mut Zeroizing<Vec<i64>>,), ()>(o, last * g);
    let o = &mut out[14];
    oracle_call::<(&str,), String>(o, last);
    oracle_call::<(&Vec<usize>,), Vec<usize>>(o, last);
    o.ctl(size_sum!(SourceTensor, Option<SourceTensor>), 2, last);
    let o = &mut out[15];
    oracle_call::<(&mut Option<source_norms::BlockScan>,), Option<source_norms::BlockScan>>(o, last);
    oracle_call::<(&str,), String>(o, last * n);
    oracle_question::<source_norms::BlockNorms>(o, last * n);
    o.ctl(size_of::<Option<source_norms::BlockNorms>>(), 1, last * n);
    let o = &mut out[16];
    o.ctl(size_of::<Snapshot>(), 1, last);
    o.ctl(size_sum!(usize, usize, usize, usize), 2, last);
    let o = &mut out[17];
    o.ctl(size_sum!(Result<(), Error>, Result<(), Error>), 1, 1);
    if !$typed { oracle_call::<(Result<(), Error>,), Result<(), String>>(o, 1); }
    o.ctl(size_sum!(&Result<(), $outer>, bool), 1, 1);
    o.ctl(size_sum!(&Result<(), $outer>, bool), 2, 1);
    o.ctl(size_sum!(Result<(), $outer>, Result<(), $outer>), 2, 1);
    out
}
};
}
// Shared only independent, unchanged event definitions, never production rows.
independent_success_definition!(independent_success, String, &'static str, append_apply,
    oracle_allocation, oracle_allocation, oracle_allocation, false);
independent_success_definition!(independent_success_typed, Error, Error, append_apply_typed,
    oracle_direct, oracle_create_typed, oracle_finish_typed, true);

fn oracle_direct<T>(_: &mut Oracle, _: usize) {} // direct ?; no map_err or disposal
fn oracle_typed_bridge<S, E, F: FnOnce(E) -> Error>(o: &mut Oracle, f: F, n: usize) {
    oracle_map(o, f, n);
    o.ctl(size_sum!(Result<S, E>, Result<S, Error>, Result<S, Error>), 1, n);
    o.call(0, n); // adapter dispatch; fixed Error and native enum need no drop call
}
fn oracle_create_typed<T>(o: &mut Oracle, n: usize) {
    oracle_typed_bridge::<T, pllm_core::public_file::PublicFileCreateError, _>(o, typed_create_error, n);
}
fn oracle_finish_typed<T>(o: &mut Oracle, n: usize) {
    oracle_typed_bridge::<T, pllm_core::public_file::PublicFileFinishError, _>(o, typed_finish_error, n);
}

#[test]
fn append_transaction_independent_success_all_expression_families_u128() {
    for gamma in [false, true] {
        for norm in [false, true] {
            for (elements, offset, n) in [(6, 0, 6), (4097, 0, 4096), (12, 2, 7), (12, 7, 5)] {
                let mut f = facts(elements, offset, n, gamma, norm);
                if elements == 12 { f.shape = vec![3, 4]; }
                let expected = independent_success(&f);
                let paths = local_inventory(&f).unwrap();
                let actual = terminal(&paths, Site::Success);
                let mut local = (0u128, 0u128, 0u128);
                let mut inline = 0;
                for (family, oracle) in expected.iter().enumerate() {
                    let observed = actual.rows.iter().filter(|r| r.family as usize == family)
                        .try_fold(Work::zero(), |s, r| s.add(r.work()?)).unwrap();
                    assert_eq!((observed.k as u128, observed.v as u128, observed.p as u128),
                        (oracle.k, oracle.v, oracle.p), "A{family:02} F={} L={} G={gamma} N={norm}", offset == 0, offset + n == elements);
                    local.0 += oracle.k; local.1 += oracle.v; local.2 += oracle.p;
                    inline += oracle.inline;
                }
                assert_eq!((actual.local.k as u128, actual.local.v as u128, actual.local.p as u128), local);
                // Delegated scanner peak is independent of the caller row sum.
                let caller_inline: usize = actual.rows.iter().filter(|r| r.repetitions != 0)
                    .map(|r| r.extent().unwrap()).sum();
                assert_eq!(inline, caller_inline);
            }
        }
    }
}

#[test]
fn typed_append_independent_success_all_families_u128() {
    for gamma in [false, true] {
        for norm in [false, true] {
            for (elements, offset, n, matrix) in [(6, 0, 6, false), (4097, 0, 4096, false),
                (12, 2, 7, true), (12, 7, 5, true), (6, 0, 6, true)] {
                let mut f = facts(elements, offset, n, gamma, norm);
                if matrix { f.shape = vec![2, elements / 2]; }
                let expected = independent_success_typed(&f);
                let paths = local_inventory_typed(&f).unwrap();
                let actual = terminal(&paths, Site::Success);
                let mut total = (0, 0, 0);
                let mut inline = 0;
                for (family, o) in expected.iter().enumerate() {
                    assert_family(actual, family as u8, o);
                    total.0 += o.k; total.1 += o.v; total.2 += o.p; inline += o.inline;
                }
                assert_eq!((actual.local.k as u128, actual.local.v as u128, actual.local.p as u128), total);
                assert_eq!(actual.rows.iter().filter(|r| r.repetitions != 0).map(|r| r.extent().unwrap()).sum::<usize>(), inline);
                // Caller + contracted scanner leaves + lifecycle reached/future
                // controls, including rank-two and gamma/norm Some/None cases.
                assert_eq!(joined_oracle(&f,DirectoryLogicalCase::OwnedPendingRaw,Site::Success)
                    .validate(actual),Ok(()));
                for (id, count) in [(Import::TypedWriterCreationBody, 2 * usize::from(offset == 0)),
                    (Import::TypedWriterFinishBody, 2 * usize::from(offset + n == elements))] {
                    assert_eq!(actual.imports.iter().filter(|i| i.id == id).map(|i| i.occurrences).sum::<usize>(), count);
                }
                assert!(!actual.rows.iter().any(|r| r.expression == "drop ignored allocation String"));
            }
        }
    }
}

fn assert_family(actual: &AppendInventory, family: u8, o: &Oracle) {
    let rows: Vec<_> = actual.rows.iter().filter(|r| r.family == family).collect();
    let work = rows.iter().try_fold(Work::zero(), |s, r| s.add(r.work()?)).unwrap();
    assert_eq!((work.k as u128, work.v as u128, work.p as u128), (o.k, o.v, o.p),
        "family {family}, {:?}", actual.path);
    assert_eq!(rows.iter().filter(|r| r.repetitions != 0 && r.kind != RowKind::Payload)
        .map(|r| r.extent().unwrap()).sum::<usize>(), o.inline, "family {family}, {:?}", actual.path);
}

// Independent source milestones for the specialized families. Not p.stage(),
// production rows, or differences subtracted from a legacy total. Unchanged
// families have the shared independent success definitions above; failure tests
// below focus the changed bodies and their ordinary-return/unwind cutoffs.
fn independent_typed_changed_prefix(f: &AppendFacts, p: AppendPath) -> [Oracle; 18] {
    let cut = match p.site {
        Site::Readiness => 0, Site::WrongStage => 1, Site::WorkOverflow => 2,
        Site::Admission => 3, Site::Root => 4, Site::ShapeLookup => 5, Site::KeyOrder => 6,
        Site::ShapeMultiply(_) => 7,
        Site::FrameEmpty | Site::FrameLength | Site::FrameAlignment | Site::FrameEnd => 8,
        Site::ScanNew => 9, Site::EncodedSize => 10, Site::EncodedNew => 11,
        Site::RawSize => 12, Site::RawNew => 13, Site::GammaNew => 14, Site::GammaCapacity => 15,
        Site::NormNew => 16, Site::MissingScan => 17, Site::MissingEncoded => 18,
        Site::ScannerFailure | Site::ScannerWriteFailure => 19, Site::RawMissing => 20,
        Site::RawFailure => 21, Site::OffsetOverflow => 22, Site::ScanMissingFinish => 23,
        Site::ScanFinish => 24, Site::EncodedMissingFinish => 25, Site::EncodedFinish => 26,
        Site::RawMissingFinish => 27, Site::RawFinish => 28, Site::Digest => 29,
        Site::TensorInsertUnwind => 30, Site::NormFinish => 31, Site::NormInsertUnwind => 32,
        Site::SnapshotPushUnwind => 33, Site::Success => 34,
        Site::AbsentCompact => panic!("separate actual absent branch oracle"),
    };
    let mut out = std::array::from_fn(|_| Oracle::default());
    let reached = |milestone| usize::from(cut >= milestone);
    let phase = usize::from(cut >= 3);
    let apply = usize::from(cut >= 4);
    let first = usize::from(f.offset == 0 && cut >= 9);
    let final_frame = f.shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))
        .is_some_and(|e| f.offset.checked_add(f.byte_len / 4) == Some(e));
    let last = usize::from(final_frame && cut >= 23);
    let error = p.site != Site::Success && !p.unwind;
    if f.public {
        let o = &mut out[0];
        o.ctl(size_sum!(Option<Box<CompactPublisher>>, &mut Option<Box<CompactPublisher>>,
            Option<&mut Box<CompactPublisher>>), 2, 1);
        oracle_call::<(&mut CompactPublisher, &str, usize, &[u8]), Result<(), Error>>(o, 1);
        o.ctl(size_of::<Result<(), Error>>(), 1, usize::from(!p.unwind));
        oracle_call::<(&mut Publisher, Result<(), Error>), Result<(), Error>>(o, usize::from(!p.unwind));
    }
    let o = &mut out[1];
    oracle_call::<(&CompactPublisher,), bool>(o, 1);
    oracle_call::<(&Option<CompactDirectoryCustody>,), Option<&CompactDirectoryCustody>>(o, 1);
    oracle_map(o, readiness_callback(), usize::from(f.retained));
    o.ctl(size_sum!(Option<&CompactDirectoryCustody>, bool, bool), 1, 1);
    o.call(0, 1);
    o.ctl(size_sum!(CompactDirectoryState, bool), 2, usize::from(f.retained));
    o.ctl(size_of::<bool>(), 2, 1);
    let o = &mut out[2];
    o.ctl(size_sum!(&mut Stage, &mut SourceCollector<Collection>), 2, reached(1));
    let arithmetic = usize::from(cut >= 2);
    o.ctl(size_sum!(usize, usize, u64), 3, arithmetic);
    oracle_call::<(&[u8],), usize>(o, arithmetic);
    o.ctl(size_sum!(u64, u64, u64), 2, arithmetic);
    oracle_call::<(u64, u64), Option<u64>>(o, arithmetic);
    oracle_call::<(Option<u64>, Error), Result<u64, Error>>(o, arithmetic);
    o.ctl(size_sum!(ControlFlow<Result<Infallible, Error>, u64>,
        Result<Infallible, Error>, Result<(), Error>), 3, arithmetic);
    fn actual_apply<F>(o: &mut Oracle, _: F, phase: usize, apply: usize) {
        oracle_call::<(&str, usize, &[u8]), F>(o, phase);
        o.ctl(2 * size_of::<F>() + size_sum!(&str, usize, &[u8]), 2, phase);
        o.ctl(size_of::<F>() + 2 * size_of::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan)>()
            + size_sum!(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan,
                Result<(), Error>, Result<(), Error>), 3, apply);
    }
    actual_apply(&mut out[3], append_apply_typed("weight", f.offset, &[]), phase, apply);
    let o = &mut out[6];
    o.ctl(size_sum!(usize, bool), 1, reached(9));
    o.ctl(size_sum!(&Vec<usize>, usize, usize, Option<usize>), 3, first);
    oracle_question::<Scan>(o, first); // typed Scan::new has no allocation mapper
    o.ctl(size_sum!(Option<Scan>, Option<Scan>), 2, first * reached(10));
    let o = &mut out[7];
    for size_milestone in [10, 12] { // encoded before raw
        let n = first * reached(size_milestone);
        o.ctl(size_sum!(usize, u64), 1, n);
        oracle_call::<(u64, u64), Option<u64>>(o, n);
        oracle_call::<(Option<u64>, Error), Result<u64, Error>>(o, n);
        oracle_question::<u64>(o, n);
        let create = first * reached(size_milestone + 1);
        oracle_call::<(&Arc<dyn pllm_core::public_file::SnapshotDirectory>,),
            Arc<dyn pllm_core::public_file::SnapshotDirectory>>(o, create);
        oracle_create_typed::<PublicFileWriter>(o, create);
        oracle_question::<PublicFileWriter>(o, create);
        o.ctl(size_sum!(Option<PublicFileWriter>, Option<PublicFileWriter>), 2,
            create * reached(size_milestone + 2));
    }
    let o = &mut out[11];
    o.ctl(size_sum!(usize, usize, bool), 1, reached(23));
    for take_milestone in [23, 25, 27] {
        let n = last * reached(take_milestone);
        let finish = n * reached(take_milestone + 1);
        if take_milestone == 23 {
            oracle_take::<Scan>(o, n);
            oracle_question::<super::super::super::compact_publisher_scan::Summary>(o, finish);
        } else {
            oracle_take::<PublicFileWriter>(o, n);
            oracle_finish_typed::<PublicFile>(o, finish);
            oracle_question::<PublicFile>(o, finish);
        }
    }
    let o = &mut out[17];
    o.ctl(size_sum!(Result<(), Error>, Result<(), Error>), 1, usize::from(p.site == Site::Success));
    if !p.unwind {
        let compact_epilogue = !matches!(p.site, Site::Readiness | Site::WorkOverflow);
        o.ctl(size_sum!(&Result<(), Error>, bool), 1, usize::from(compact_epilogue));
        o.ctl(size_sum!(Option<&mut CompactDirectoryCustody>, CompactDirectoryState, Stage),
            3, usize::from(error && compact_epilogue));
        if f.public {
            o.ctl(size_sum!(&Result<(), Error>, bool), 2, 1);
            oracle_call::<(&mut Publisher,), ()>(o, usize::from(error));
            o.ctl(size_sum!(bool, Option<&mut CompactPublisher>, bool), 4, usize::from(error));
            oracle_call::<(&mut CompactPublisher,), ()>(o, usize::from(error && !f.raw_host));
            o.ctl(size_sum!(Option<Box<CompactPublisher>>, bool, &mut Vec<Zeroizing<Vec<i64>>>,
                &mut Option<Arc<Program>>, Option<source_norms::BlockScan>), 5,
                usize::from(error && !f.raw_host && !f.retained));
        }
        o.ctl(size_sum!(Result<(), Error>, Result<(), Error>), 2, 1);
        o.ctl(size_sum!(Error, Error), 2,
            usize::from(error && matches!(p.site, Site::Readiness | Site::WrongStage)));
    }
    out
}

#[test]
fn typed_changed_families_independent_refusal_failure_and_unwind_prefixes() {
    let mut fixtures = Vec::new();
    for gamma in [false, true] {
        for norm in [false, true] {
            for (offset, n) in [(0, 6), (0, 3), (2, 2), (2, 4)] {
                fixtures.push(facts(6, offset, n, gamma, norm));
            }
        }
    }
    for kind in 0..11 {
        let mut f = facts(6, 0, 6, false, false);
        match kind {
            0 => { f.ready = false; f.custody = CustodyFacts::Pending; }
            1 => f.collecting = false,
            2 => f.visits = u64::MAX,
            3 => f.root = 99,
            4 => f.key_matches = false,
            5 => f.byte_len = 0,
            6 => f.byte_len = 3,
            7 => f.byte_len = 28,
            8 => f.byte_len = (CHUNK + 1) * 4,
            9 => f.shape = vec![usize::MAX, 2],
            _ => f.failed = true,
        }
        fixtures.push(f);
    }
    for mut f in fixtures {
        for mode in 0..4 {
            if mode == 1 { f.public = false; }
            if mode == 2 { f.public = true; f.raw_host = true; }
            if mode == 3 {
                if !f.ready { continue; }
                f.raw_host = false; f.retained = false; f.custody = CustodyFacts::Legacy;
            }
            for actual in local_inventory_typed(&f).unwrap() {
                let expected = independent_typed_changed_prefix(&f, actual.path);
                for family in [0, 1, 2, 3, 6, 7, 11, 17] {
                    assert_family(&actual, family, &expected[family as usize]);
                }
                for absent in [Import::WriterCreationStringBody, Import::WriterFinishStringBody,
                    Import::NativeErrorDisplay, Import::EscapedStringConsumer] {
                    assert!(!actual.imports.iter().any(|i| i.id == absent));
                }
                let creates = if f.offset != 0 { 0 } else { match actual.path.site {
                    Site::Readiness | Site::WrongStage | Site::WorkOverflow | Site::Admission |
                    Site::Root | Site::ShapeLookup | Site::KeyOrder | Site::ShapeMultiply(_) |
                    Site::FrameEmpty | Site::FrameLength | Site::FrameAlignment | Site::FrameEnd |
                    Site::ScanNew | Site::EncodedSize => 0,
                    Site::EncodedNew | Site::RawSize => 1,
                    _ => 2,
                }};
                let final_frame = f.shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))
                    .is_some_and(|e| f.offset.checked_add(f.byte_len / 4) == Some(e));
                let finishes = if !final_frame { 0 } else { match actual.path.site {
                    Site::EncodedFinish | Site::RawMissingFinish => 1,
                    Site::RawFinish | Site::Digest | Site::TensorInsertUnwind | Site::NormFinish |
                    Site::NormInsertUnwind | Site::SnapshotPushUnwind | Site::Success => 2,
                    _ => 0,
                }};
                for (id, expected) in [(Import::TypedWriterCreationBody, creates),
                    (Import::TypedWriterFinishBody, finishes)] {
                    assert_eq!(actual.imports.iter().filter(|i| i.id == id)
                        .map(|i| i.occurrences).sum::<usize>(), expected, "{:?}", actual.path);
                }
            }
        }
    }
}

#[test]
fn append_transaction_concrete_result_adapters_and_ignored_string_drop_prefixes() {
    let paths = local_inventory(&facts(6, 0, 6, true, true)).unwrap();
    // Source chronology: scan new, encoded new, raw new; scan finish, encoded
    // finish, raw finish. Each map_err error alternative disposes one String.
    for (site, expected_drops) in [(Site::EncodedNew, 2), (Site::RawNew, 3),
        (Site::ScanFinish, 4), (Site::EncodedFinish, 5), (Site::RawFinish, 6), (Site::Success, 6)]
    {
        let path = terminal(&paths, site);
        assert_eq!(path.rows.iter().filter(|r| r.expression == "drop ignored allocation String")
            .map(|r| r.repetitions).sum::<usize>(), expected_drops);
        let disposal_loans: usize = path.rows.iter().filter(|r| r.expression == "drop ignored allocation String")
            .map(|r| r.repetitions * r.endpoints.iter().filter(|e|
                e.ty == std::any::type_name::<(&mut String,)>() && e.occurrences == 1).count()).sum();
        assert_eq!(disposal_loans, expected_drops);
        assert!(!path.rows.iter().any(|r| r.expression == "ignored allocation String disposal receiver"));
    }
    let success = terminal(&paths, Site::Success);
    for (family, expected_types) in [
        (6, vec![std::any::type_name::<Result<Scan, Error>>()]),
        (7, vec![std::any::type_name::<Result<PublicFileWriter, Error>>(); 2]),
        (11, vec![std::any::type_name::<Result<super::super::super::compact_publisher_scan::Summary, Error>>(),
            std::any::type_name::<Result<PublicFile, Error>>(), std::any::type_name::<Result<PublicFile, Error>>()]),
    ] {
        let adapters: Vec<_> = success.rows.iter().filter(|r| r.family == family
            && r.expression == "map_err concrete receiver/mapped Result endpoints" && r.repetitions != 0).collect();
        assert_eq!(adapters.len(), expected_types.len());
        for (row, ty) in adapters.into_iter().zip(expected_types) {
            assert_eq!(row.endpoints.iter().map(|e| e.name).collect::<Vec<_>>(),
                ["adapter receiver", "adapter formal return", "adapter received return"]);
            assert_eq!(row.endpoints[1].ty, ty);
            assert_eq!(row.endpoints[2].ty, ty);
        }
    }
    // Independently expanded A06, not the production adapter/row helper.
    let mut expected = Oracle::default();
    expected.ctl(size_sum!(usize, bool), 1, 1);
    expected.ctl(size_sum!(&Vec<usize>, usize, usize, Option<usize>), 3, 1);
    fn string_item_size<F: FnOnce(String) -> Error>(_: F) -> usize { size_of::<F>() }
    expected.ctl(3 * string_item_size(allocation) + size_sum!((String,), (String,), String, Error, Error), 4, 1);
    expected.call(0, 2); // FnOnce plus map_err
    expected.ctl(size_sum!(Result<Scan, String>, Result<Scan, Error>, Result<Scan, Error>), 1, 1);
    expected.call(size_of::<(&mut String,)>(), 1);
    expected.ctl(size_sum!(ControlFlow<Result<Infallible, Error>, Scan>,
        Result<Infallible, Error>, Result<Infallible, Error>, Error, Error), 3, 1);
    expected.ctl(size_sum!(Option<Scan>, Option<Scan>), 2, 1);
    let observed = success.rows.iter().filter(|r| r.family == 6)
        .try_fold(Work::zero(), |s, r| s.add(r.work()?)).unwrap();
    assert_eq!((observed.k as u128, observed.v as u128, observed.p as u128),
        (expected.k, expected.v, expected.p));
}

// ABI expectation reconstruction below deliberately uses no production ABI,
// endpoint, layout or pricing helper. These references witness layout only.
type ExpectedAbi = (&'static str, &'static str, usize, usize);
fn expected_abi<T>(role: &'static str) -> ExpectedAbi {
    (role, std::any::type_name::<T>(), std::mem::size_of::<T>(), std::mem::align_of::<T>())
}

#[test]
fn instrumented_diagnostic_profile_independent_layout_call_and_drop_endpoint_oracles() {
    use retirement::{Event, HeaderFacts, PayloadFacts, Point, ProbeId, Scope, Sentinel, Trace};
    let bytes = [0u8; 4];
    let d = diagnostic_profile("borrowed-key", 1, &bytes, &4);
    let expected = vec![
        expected_abi::<Collection>("actual instrumented Collection"),
        expected_abi::<SourceHeaderEntry>("actual instrumented Header"),
        expected_abi::<SourceCollector<Collection>>("actual instrumented collector"),
        expected_abi::<SourceRecords<'_>>("actual SourceRecords loans"),
        expected_abi::<Sentinel>("ID-only destructor sentinel"), expected_abi::<ProbeId>("selected ID"),
        expected_abi::<std::sync::atomic::AtomicU64>("actual atomic sentinel ID storage"),
        expected_abi::<std::sync::atomic::Ordering>("actual atomic ordering argument"),
        expected_abi::<HeaderFacts>("copied header facts"), expected_abi::<PayloadFacts>("copied payload facts"),
        expected_abi::<Event>("copied event"), expected_abi::<[Event; 32]>("fixed TLS event array"),
        expected_abi::<Trace>("copied trace"), expected_abi::<Scope>("external thread-affine scope"),
        expected_abi::<OwnedBudget>("external charged root clone"),
        expected_abi::<std::cell::Cell<bool>>("separate sticky invalid flag"),
        expected_abi::<std::cell::Cell<u64>>("TLS next ID"),
        expected_abi::<std::cell::BorrowMutError>("failed recorder borrow"),
        expected_abi::<std::thread::AccessError>("unavailable TLS"),
    ];
    assert_eq!(d.layouts.iter().map(|s| (s.role, s.ty, s.size, s.alignment)).collect::<Vec<_>>(), expected);
    assert_eq!(d.event_capacity, 32);
    assert_eq!(d.observer_clone_reservation, std::mem::size_of::<OwnedBudget>());
    fn copy<T: Copy>() { assert!(!std::mem::needs_drop::<T>()); }
    copy::<ProbeId>(); copy::<HeaderFacts>(); copy::<PayloadFacts>(); copy::<Event>(); copy::<Trace>();
    assert!(std::mem::needs_drop::<Sentinel>() && std::mem::needs_drop::<Scope>());
    assert!(std::mem::needs_drop::<Collection>() && std::mem::needs_drop::<SourceHeaderEntry>());
    assert!(std::mem::needs_drop::<SourceCollector<Collection>>() && std::mem::needs_drop::<OwnedBudget>());
    // Compile-time requirements on the actual instrumented owners, not a
    // lookalike witness/unsafe assertion. Scope remains thread-affine.
    fn required<T: Send + Sync>() {}
    required::<Sentinel>(); required::<SourceHeaderEntry>(); required::<Publisher>();
    macro_rules! direct {
        ($i:expr, $name:literal, $item:expr, ($($a:ty),*), $t:ty) => {{
            fn actual<F: FnOnce($($a),*) -> $t>(a: &DiagnosticAbi, f: F) {
                assert_eq!(size_of_val(&f), 0);
                assert_eq!(align_of::<F>(), 1);
                assert!(!std::mem::needs_drop::<F>());
                let expected = vec![
                    expected_abi::<F>("actual direct function item"),
                    expected_abi::<&F>("shared item witness"), expected_abi::<&mut F>("mutable item witness"),
                    expected_abi::<($($a,)*)>("whole padded direct arguments"),
                    expected_abi::<$t>("formal direct result"), expected_abi::<$t>("received direct result"),
                ];
                assert_eq!(a.slots.iter().map(|s| (s.role, s.ty, s.size, s.alignment)).collect::<Vec<_>>(), expected);
            }
            assert_eq!(d.direct_calls[$i].definition, $name);
            actual(&d.direct_calls[$i], $item);
        }};
    }
    assert_eq!(d.direct_calls.len(), 12);
    direct!(0, "retirement_payload_facts", retirement_payload_facts, (&Collection), PayloadFacts);
    direct!(1, "typed raw-write checkpoint", typed_append_retirement_checkpoint, (&Collection), ());
    direct!(2, "checkpoint", retirement::checkpoint, (ProbeId, PayloadFacts), ());
    direct!(3, "payload Drop observer", retirement::payload, (ProbeId, Point, PayloadFacts), ());
    direct!(4, "snapshot", retirement::snapshot::<Collection>, (&SourceCollector<Collection>), HeaderFacts);
    direct!(5, "external Scope::trace", Scope::trace, (&Scope), Result<Trace, &'static str>);
    direct!(6, "Sentinel::dormant", Sentinel::dormant, (), Sentinel);
    direct!(7, "Sentinel::armed", Sentinel::armed, (ProbeId, Point), Sentinel);
    direct!(8, "Sentinel::id", Sentinel::id, (&Sentinel), ProbeId);
    // Actual atomic function items/signatures. No AtomicU64/u64/Cell ABI
    // equality, alignment equivalence or instruction/tariff assumption.
    direct!(9, "AtomicU64::new", std::sync::atomic::AtomicU64::new,
        (u64), std::sync::atomic::AtomicU64);
    direct!(10, "AtomicU64::load", std::sync::atomic::AtomicU64::load,
        (&std::sync::atomic::AtomicU64, std::sync::atomic::Ordering), u64);
    direct!(11, "AtomicU64::store", std::sync::atomic::AtomicU64::store,
        (&std::sync::atomic::AtomicU64, u64, std::sync::atomic::Ordering), ());
    let expected = vec![
        expected_abi::<(&SourceCollector<Collection>, Point)>("private attempt checkpoint arguments"),
        expected_abi::<(&mut Collection,)>("Collection::drop receiver tuple"),
        expected_abi::<(&mut Sentinel,)>("Sentinel::drop receiver tuple"),
        expected_abi::<(&mut Scope,)>("Scope::drop receiver tuple"),
        expected_abi::<(&mut Collection, ProbeId)>("arm setup sent invocation"),
        expected_abi::<(&mut Collection, ProbeId)>("arm setup received invocation"),
        expected_abi::<&mut Collection>("arm setup payload body loan"),
        expected_abi::<ProbeId>("arm setup ID body binding"),
        expected_abi::<()>("arm setup formal result"), expected_abi::<()>("arm setup received result"),
        expected_abi::<Result<Scope, &'static str>>("arm formal result"),
        expected_abi::<Result<Scope, &'static str>>("arm received result"),
        expected_abi::<(&OwnedBudget,)>("diagnostic clone receiver tuple"),
        expected_abi::<HeaderFacts>("push owned header facts body binding"),
        expected_abi::<PayloadFacts>("push owned payload facts body binding"),
        expected_abi::<Event>("push event initialization"), expected_abi::<Trace>("external trace receipt"),
        expected_abi::<(&SourceHeaderEntry,)>("private consuming_transition shared Header tuple"),
        expected_abi::<()>("consuming_transition formal result"),
        expected_abi::<()>("consuming_transition received result"),
    ];
    assert_eq!(d.endpoints.iter().map(|s| (s.role, s.ty, s.size, s.alignment)).collect::<Vec<_>>(), expected);
    assert_eq!(d.attempt_points, [Point::AttemptBeforePayloadDrop, Point::AttemptAfterPayloadDrop,
        Point::BeforeTensorClear, Point::AfterTensorClear, Point::BeforeNormClear,
        Point::AfterNormClear, Point::AttemptCleanupReturned]);
    assert_eq!(d.collection_points, [Point::SnapshotsFieldDropReturned, Point::EncodedWriterFieldDropReturned,
        Point::RawWriterFieldDropReturned, Point::AllCollectionFieldsDropReturned]);
    assert_eq!(d.guard_points, [Point::BeforeManifestCharge, Point::AfterManifestCharge,
        Point::BeforeCollectionCharge, Point::AfterCollectionCharge]);
    assert_eq!(d.omissions, [
        "private CollectorAttempt ABI/body remains ingress-owned; no tuple substitute",
        "private Registration and RefCell/RefMut/TLS internals not sized or priced",
        "private access/push/try_with callbacks, consuming_transition/disarm items and capture/self ABIs not exported",
        "exact-test anonymous arm setup F and whole arm arguments containing F not exported",
        "Collection/Sentinel/Scope drop glue, feed probe/nested callbacks and atomic bodies not priced",
        "diagnostic root clone/native reserve/release/counter operations unresolved",
        "intentional panic payload/runtime, catch/validator/trace copies need external sponsorship",
        "no diagnostic K/V/P, peak, default layout by subtraction, admission or funding closure",
    ]);
    // No source-event oracle gains a diagnostic fee. Same layouts are witnessed
    // under this test build, not claimed equal to default cfg-stripped sizes.
    let f = facts(1, 0, 1, false, false);
    assert_eq!(quote_append_attempt(&f, &synthetic(f.original)).unwrap().profile,
        SourceProfile::InstrumentedLayoutsDefaultEvents);
}

#[test]
fn instrumented_source_cut_literal_order_scope_and_omission_contracts() {
    // Same whitespace/comment normalizer as the independent legacy baseline;
    // string literal contents stay exact. These pins inspect frozen definitions,
    // not a replayed cleanup or a copied closure used as an ABI witness.
    fn tokens(s: &str) -> String { super::super::typed_append_tests::lexical(s) }
    fn pin(source: &str, expected: &str) { assert!(tokens(source).contains(&tokens(expected)), "{expected}"); }
    let compact = include_str!("compact_publisher.rs");
    let ingress = include_str!("../source_entry_ingress.rs");
    let support = include_str!("../source_entry_ingress_append_retirement_support.rs");
    // Only the frozen header initializer and raw consuming-tail repair are
    // pinned here. No Stage-T/producer implementation or accounting expansion.
    let energy_header = include_str!("../source_geometry/energy_entry/header_entry.rs");
    let raw_owner = include_str!("../../verified_source/raw_owner.rs");
    let exact_tests = include_str!("compact_publisher_exact_retirement_tests.rs");
    pin(exact_tests, stringify! {
        #[test] fn exact_retirement_actual_owners_send_sync() {
            fn required<T: Send + Sync>() {}
            required::<retirement::Sentinel>();
            required::<SourceHeaderEntry>();
            required::<Publisher>();
        }
    });
    pin(compact, stringify! {
        struct Collection {
            directory: Arc<dyn pllm_core::public_file::SnapshotDirectory>,
            shapes: Vec<(String, Vec<usize>)>, requests: BTreeMap<String, (usize, usize, usize)>,
            gamma_keys: std::collections::BTreeSet<String>, snapshots: Vec<Snapshot>,
            #[cfg(test)] retirement_snapshots: retirement::Sentinel,
            writer: Option<PublicFileWriter>,
            #[cfg(test)] retirement_writer: retirement::Sentinel,
            raw_writer: Option<PublicFileWriter>,
            #[cfg(test)] retirement_raw_writer: retirement::Sentinel,
            #[cfg(all(test, unix))] byte_raw_writer: Option<OrderedRawFileWriter>,
            #[cfg(all(test, unix))] geometry_active: Option<GeometryActive>,
            scan: Option<Scan>, gamma: Option<Zeroizing<Vec<i64>>>, norms: Option<source_norms::BlockScan>,
            tokens: Zeroizing<Vec<i64>>, cursor: usize, offset: usize, issued: usize,
            issue_offset: usize, vocabulary: usize, root: OwnedBudget,
            #[cfg(test)] retirement_all_fields: retirement::Sentinel,
        }
    });
    pin(compact, stringify! {
        struct Snapshot {
            raw: RawSnapshot,
            #[cfg(not(all(test, unix)))]
            encoded: PublicFile,
            #[cfg(all(test, unix))]
            encoded: EncodedSnapshot,
        }
    });
    pin(compact, stringify! {
        #[cfg(not(all(test, unix)))]
        type RawSnapshot = PublicFile;
        #[cfg(all(test, unix))]
        enum RawSnapshot {
            Legacy(PublicFile),
            Bytes(PublicByteFile),
        }
    });
    pin(compact, stringify! {
        raw_writer: None,
        #[cfg(test)] retirement_raw_writer: retirement::Sentinel::dormant(),
        #[cfg(all(test, unix))] byte_raw_writer: None,
        #[cfg(all(test, unix))] geometry_active: None,
    });
    pin(ingress, stringify! {
        #[cfg(test)] retirement_manifest_before: append_retirement_support::Sentinel,
        manifest_charge: OwnedExternalCharge,
        #[cfg(test)] retirement_manifest_after: append_retirement_support::Sentinel,
        #[cfg(test)] collection_drop_probe: Option<handoff_tests::DropProbe>,
        #[cfg(test)] retirement_collection_before: append_retirement_support::Sentinel,
        collection_charge: OwnedExternalCharge,
        #[cfg(test)] retirement_collection_after: append_retirement_support::Sentinel,
        #[cfg(test)] collection_after_drop_probe: Option<handoff_tests::DropProbe>,
    });
    pin(ingress, stringify! {
        impl<T> Drop for CollectorAttempt<'_, T> {
            fn drop(&mut self) {
                if !self.committed {
                    #[cfg(test)] append_retirement_support::attempt(self.owner, append_retirement_support::Point::AttemptBeforePayloadDrop);
                    drop(self.owner.payload.take());
                    #[cfg(test)] append_retirement_support::attempt(self.owner, append_retirement_support::Point::AttemptAfterPayloadDrop);
                    self.owner.header.failed = true;
                    #[cfg(test)] append_retirement_support::attempt(self.owner, append_retirement_support::Point::BeforeTensorClear);
                    self.owner.header.manifest.tensors.clear();
                    #[cfg(test)] append_retirement_support::attempt(self.owner, append_retirement_support::Point::AfterTensorClear);
                    #[cfg(test)] append_retirement_support::attempt(self.owner, append_retirement_support::Point::BeforeNormClear);
                    self.owner.header.manifest.norms.clear();
                    #[cfg(test)] append_retirement_support::attempt(self.owner, append_retirement_support::Point::AfterNormClear);
                    #[cfg(test)] append_retirement_support::attempt(self.owner, append_retirement_support::Point::AttemptCleanupReturned);
                }
            }
        }
    });
    pin(compact, stringify! {
        #[cfg(test)] fn typed_append_retirement_checkpoint(state: &Collection) {
            retirement::checkpoint(state.retirement_all_fields.id(), retirement_payload_facts(state));
        }
    });
    let legacy_raw = compact.split_once("macro_rules! legacy_append_raw {").unwrap().1
        .split_once("macro_rules! byte_append_raw {").unwrap().0;
    pin(legacy_raw, stringify! {
        (write, $state:ident, $offset:ident, $bytes:ident) => {
            $state.raw_writer.as_mut().ok_or(Error::Binding)?
                .write_typed($bytes).map_err(const { payload_raw_callback() })?;
        };
    });
    pin(compact, "#[cfg(all(test, unix))] macro_rules! byte_append_raw {");
    let apply = compact.split_once("macro_rules! emit_append_apply {").unwrap().1
        .split_once("emit_append_apply!(append_apply,").unwrap().0;
    pin(apply, stringify! {
        state.scan.as_mut().ok_or(Error::Binding)?.$scan_append(
            offset, bytes, state.writer.as_mut().ok_or(Error::Binding)?,
            state.gamma.as_mut().map(const { payload_gamma_callback() }),
            state.norms.as_mut(),
        )$($scan_map)*?;
        $raw!(write, state, offset, bytes $(, $($arg),+)?);
        $(#[cfg(test)] $checkpoint(state);)?
        state.offset = state.offset.checked_add(bytes.len() / 4).ok_or(Error::Bounds)?;
        if state.offset == elements {
            let summary = state.scan.take().ok_or(Error::Binding)?.$scan_finish()$($scan_map)*?;
            let encoded = state.writer.take().ok_or(Error::Binding)?.$finish().map_err($finish_error)?;
            let raw = $raw!(finish, state, $finish, $finish_error $(, $($arg),+)?);
            if encoded.digest() != summary.digest { return Err(Error::Binding); }
            let gamma = state.gamma.take().map(const { gamma_extraction_callback() });
            records.tensors.insert(key.to_owned(), SourceTensor {
                shape: shape.clone(), lower: summary.lower, upper: summary.upper,
                digest: summary.digest, public_q18: gamma, row_l1: summary.row_l1,
                row_squared_norm: summary.row_squared_norm,
                row_l1_squared_sum: summary.row_l1_squared_sum,
            });
            if let Some(norms) = state.norms.take() {
                records.norms.insert(key.to_owned(), norms.finish()?);
            }
            state.snapshots.push($raw!(retain, raw, encoded));
            state.cursor += 1;
            state.offset = 0;
        }
    });
    pin(compact, stringify! {
        emit_append_apply!(append_apply, new, append, finish, [.map_err(allocation)],
            new_computed_in, allocation, finish, allocation, [], legacy_append_raw);
        emit_append_apply!(append_apply_typed, new_typed, append_typed, finish_typed, [],
            new_computed_in_typed, typed_create_error, finish_typed, typed_finish_error,
            [typed_append_retirement_checkpoint], legacy_append_raw);
        #[cfg(all(test, unix))]
        emit_append_apply!(append_apply_byte_raw, new_bounded_typed, append_bounded_typed,
            finish_bounded_typed, [], new_computed_in_typed, typed_create_error, finish_typed,
            typed_finish_error, [], byte_append_raw, probe: impl FnOnce(&Collection, usize) -> usize + 'a);
    });
    pin(compact, stringify! {
        #[cfg(not(all(test, unix)))]
        $snapshot.raw.read(($offset * 4) as u64, &mut frame[..n * 4])
            .map_err(allocation)?;
        #[cfg(all(test, unix))]
        $snapshot.raw.read_words($offset, &mut frame[..n * 4])?;
    });
    pin(compact, stringify! {
        #[cfg(test)] impl Drop for Collection {
            fn drop(&mut self) {
                retirement::payload(self.retirement_all_fields.id(), retirement::Point::PayloadDropEnter,
                    retirement_payload_facts(self));
                use crate::replicated_decoder::program::source_entry::ingress::handoff_tests;
                if handoff_tests::real_payload_probe_armed(self.root.budget()) {
                    let backing = self.snapshots.first().and_then(|snapshot| snapshot.raw.backing().ok().flatten());
                    handoff_tests::observe_real_payload_drop(self.root.budget(), backing,
                        (self.snapshots.as_ptr() as usize, self.snapshots.len(), self.snapshots.capacity()),);
                }
            }
        }
    });
    pin(support, stringify! {
        pub(in crate::replicated_decoder) const CAPACITY: usize = 32;
    });
    pin(support, stringify! {
        struct Registration { id: ProbeId, observer: OwnedBudget, trace: Trace, disabled: bool, }
        thread_local! {
            static SLOT: RefCell<Option<Registration>> = const { RefCell::new(None) };
            static INVALID: Cell<bool> = const { Cell::new(false) };
            static NEXT_ID: Cell<u64> = const { Cell::new(1) };
        }
    });
    pin(support, stringify! {
        pub(in crate::replicated_decoder) struct Scope { id: ProbeId, _thread: PhantomData<Rc<()>>, }
    });
    pin(support, stringify! {
        pub(in crate::replicated_decoder) struct Sentinel { id: AtomicU64, point: Point, }
        impl Sentinel {
            pub fn dormant() -> Self { Self { id: AtomicU64::new(0), point: Point::Dormant } }
            pub fn armed(id: ProbeId, point: Point) -> Self { Self { id: AtomicU64::new(id.0), point } }
            pub fn id(&self) -> ProbeId { ProbeId(self.id.load(Ordering::Relaxed)) }
            fn disarm(&self) { self.id.store(0, Ordering::Relaxed); }
        }
    });
    pin(support, stringify! {
        impl Drop for Sentinel {
            fn drop(&mut self) {
                access(self.id(), |r| push(r, self.point, HeaderFacts::default(), PayloadFacts::default()));
            }
        }
    });
    pin(support, stringify! {
        pub(in crate::replicated_decoder) fn arm<T>(
            owner: &mut SourceCollector<T>, payload_counter: usize, payload_directory: usize,
            fault: bool, setup: impl FnOnce(&mut T, ProbeId),
        ) -> Result<Scope, &'static str>
    });
    pin(support, stringify! {
        let observer = owner.header.root.try_clone().map_err(|_| "diagnostic root sponsorship refused")?;
        let baseline = observer.budget().used_bytes();
    });
    pin(support, stringify! {
        impl Drop for Scope {
            fn drop(&mut self) {
                let removed = SLOT.try_with(|slot| {
                    let Ok(mut slot) = slot.try_borrow_mut() else { invalid(); return None; };
                    if slot.as_ref().is_some_and(|r| r.id == self.id) { slot.take() } else { None }
                });
                if let Ok(removed) = removed { drop(removed); } else { invalid(); }
            }
        }
    });
    pin(support, stringify! {
        pub(super) fn consuming_transition(h: &SourceHeaderEntry) {
            let id = h.retirement_manifest_before.id();
            access(id, |r| { invalid(); r.disabled = true; r.trace.fault_pending = false; });
            h.retirement_manifest_before.disarm();
            h.retirement_manifest_after.disarm();
            h.retirement_collection_before.disarm();
            h.retirement_collection_after.disarm();
        }
    });
    pin(energy_header, stringify! {
        let header = SourceHeaderEntry {
            #[cfg(test)] header_drop_probe: None,
            #[cfg(test)] collection_drop_probe: None,
            #[cfg(test)] collection_after_drop_probe: None,
            #[cfg(test)] retirement_manifest_before: append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_manifest_after: append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_collection_before: append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_collection_after: append_retirement_support::Sentinel::dormant(),
            raw_premise: None, manifest, directory: None, original, experiment, limits,
            manifest_charge, collection_charge, controller, root, failed: false, candidate_directory: false,
        };
    });
    // Literal prefix through the actual destructure, not a generated/trimmed
    // whole-body expectation. Subsequent native preparation is out of scope.
    pin(raw_owner, r#"
        fn split_original_preparation_checked(mut self) -> LegacyPreparation {
            #[cfg(test)] super::append_retirement_support::consuming_transition(&self);
            let bounds = physical_json_bounds();
            #[cfg(test)] drop(self.header_drop_probe.take());
            let premise = self.raw_premise.take().expect("checked private raw premise");
            let SourceHeaderEntry {
                #[cfg(test)] retirement_manifest_before: _,
                #[cfg(test)] retirement_manifest_after: _,
                #[cfg(test)] retirement_collection_before: _,
                #[cfg(test)] retirement_collection_after: _,
                #[cfg(test)] header_drop_probe: _, raw_premise: _, manifest, directory: _, original, experiment, limits,
                manifest_charge, #[cfg(test)] collection_drop_probe, collection_charge,
                #[cfg(test)] collection_after_drop_probe, controller, root, failed: _, candidate_directory: _,
            } = self;
    "#);
}
fn assert_actual_abi<F, FA, AA, I, T, Receiver, Dispatch>(a: &CallableAbi, f: F, extra: Vec<ExpectedAbi>) {
    assert!(!std::mem::needs_drop::<F>());
    assert_eq!((a.actual.size, a.actual.alignment), (size_of_val(&f), align_of::<F>()));
    assert_eq!((a.actual.shared, a.actual.shared_alignment), (size_of::<&F>(), align_of::<&F>()));
    assert_eq!((a.actual.mutable, a.actual.mutable_alignment), (size_of::<&mut F>(), align_of::<&mut F>()));
    let mut expected = vec![
        expected_abi::<F>("actual F"), expected_abi::<&F>("shared F witness"), expected_abi::<&mut F>("mutable F witness"),
        expected_abi::<FA>("whole padded factory arguments"),
        expected_abi::<F>("factory formal return"), expected_abi::<F>("factory received return"),
        expected_abi::<AA>("whole padded adapter arguments"), expected_abi::<Receiver>("adapter receiver"),
        expected_abi::<Dispatch>("actual dispatch self"),
        expected_abi::<(Dispatch, I)>("whole padded dispatch self and invocation"),
        expected_abi::<I>("whole padded sent invocation"), expected_abi::<I>("whole padded received invocation"),
        expected_abi::<T>("callback formal result"), expected_abi::<T>("callback received result"),
    ];
    expected.extend(extra);
    assert_eq!(a.slots.iter().map(|s| (s.role, s.ty, s.size, s.alignment)).collect::<Vec<_>>(), expected, "{}", a.definition);
}

#[test]
fn append_transaction_six_actual_definition_abi_full_padded_matrices() {
    for typed in [false, true] {
    for element in [1usize, 4096] {
        let key = String::from("weight");
        let frame = 1f32.to_le_bytes();
        let records = if typed { diagnostic_profile(&key, 7, &frame, &element).append_abi }
            else { complete_callable_abi(&key, 7, &frame, &element) };
        assert_eq!(records.iter().map(|r| r.definition).collect::<Vec<_>>(),
            ["readiness", "rank", "checked_end", "norm", "gamma_extraction", "apply"]);
        fn ready<F: FnOnce(&CompactDirectoryCustody) -> bool>(a: &CallableAbi, f: F) {
            assert_actual_abi::<F, (), (Option<&CompactDirectoryCustody>, F), (&CompactDirectoryCustody,),
                bool, Option<&CompactDirectoryCustody>, F>(a, f,
                vec![expected_abi::<bool>("adapter formal result"), expected_abi::<bool>("adapter received result"),
                    expected_abi::<&CompactDirectoryCustody>("c body binding")]);
        }
        ready(&records[0], readiness_callback());
        fn rank<F: FnMut(usize, &usize) -> R<usize>>(a: &CallableAbi, f: F) {
            assert_actual_abi::<F, (), (&mut std::slice::Iter<'_, usize>, usize, F), (usize, &usize),
                Result<usize, Error>, &mut std::slice::Iter<'_, usize>, &mut F>(a, f, vec![
                expected_abi::<Result<usize, Error>>("adapter formal result"), expected_abi::<Result<usize, Error>>("adapter received result"),
                expected_abi::<ControlFlow<Result<Infallible, Error>, usize>>("branch ControlFlow"),
                expected_abi::<Result<Infallible, Error>>("formal residual"), expected_abi::<Result<Infallible, Error>>("received residual"),
                expected_abi::<Error>("formal residual Error"), expected_abi::<Error>("received residual Error"),
                expected_abi::<usize>("n body binding"), expected_abi::<&usize>("d body binding")]);
        }
        rank(&records[1], shape_product_callback());
        fn end<F: FnOnce(usize) -> bool>(a: &CallableAbi, f: F) {
            assert_actual_abi::<F, (&usize,), (Option<usize>, F), (usize,), bool, Option<usize>, F>(a, f, vec![
                expected_abi::<bool>("adapter formal result"), expected_abi::<bool>("adapter received result"),
                expected_abi::<&usize>("captured elements loan"), expected_abi::<usize>("borrowed elements referent"),
                expected_abi::<usize>("end body binding")]);
        }
        end(&records[2], checked_end_callback(&element));
        fn norm<F: FnOnce(&(usize, usize, usize)) -> R<source_norms::BlockScan>>(a: &CallableAbi, f: F) {
            assert_actual_abi::<F, (), (Option<&(usize, usize, usize)>, F), (&(usize, usize, usize),),
                Result<source_norms::BlockScan, Error>, Option<&(usize, usize, usize)>, F>(a, f, vec![
                expected_abi::<Option<Result<source_norms::BlockScan, Error>>>("adapter formal result"),
                expected_abi::<Option<Result<source_norms::BlockScan, Error>>>("adapter received result"),
                expected_abi::<(Option<Result<source_norms::BlockScan, Error>>,)>("whole padded transpose arguments"),
                expected_abi::<Result<Option<source_norms::BlockScan>, Error>>("transpose formal result"),
                expected_abi::<Result<Option<source_norms::BlockScan>, Error>>("transpose received result"),
                expected_abi::<ControlFlow<Result<Infallible, Error>, Option<source_norms::BlockScan>>>("branch ControlFlow"),
                expected_abi::<Result<Infallible, Error>>("formal residual"), expected_abi::<Result<Infallible, Error>>("received residual"),
                expected_abi::<Error>("formal residual Error"), expected_abi::<Error>("received residual Error"),
                expected_abi::<(usize, usize, usize)>("borrowed tuple referent"),
                expected_abi::<usize>("r body binding"), expected_abi::<usize>("c body binding"), expected_abi::<usize>("b body binding")]);
        }
        norm(&records[3], norm_constructor_callback());
        fn gamma<F: FnOnce(Zeroizing<Vec<i64>>) -> Vec<i64>>(a: &CallableAbi, f: F) {
            assert_actual_abi::<F, (), (Option<Zeroizing<Vec<i64>>>, F), (Zeroizing<Vec<i64>>,),
                Vec<i64>, Option<Zeroizing<Vec<i64>>>, F>(a, f, vec![
                expected_abi::<Option<Vec<i64>>>("adapter formal result"), expected_abi::<Option<Vec<i64>>>("adapter received result"),
                expected_abi::<&mut Zeroizing<Vec<i64>>>("DerefMut and empty shell disposal receiver"),
                expected_abi::<&mut Vec<i64>>("DerefMut result / mem::take receiver"),
                expected_abi::<(&mut Vec<i64>,)>("whole padded mem::take arguments"),
                expected_abi::<Zeroizing<Vec<i64>>>("v body binding")]);
        }
        gamma(&records[4], gamma_extraction_callback());
        fn apply<F>(a: &CallableAbi, f: F)
        where F: for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>, &'o OriginalSourcePlan) -> R<()> {
            assert_actual_abi::<F, (&str, usize, &[u8]), (&mut SourceCollector<Collection>, usize, usize, u64, F),
                (&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), Result<(), Error>, &mut SourceCollector<Collection>, F>(a, f, vec![
                expected_abi::<Result<(), Error>>("adapter formal result"), expected_abi::<Result<(), Error>>("adapter received result"),
                expected_abi::<ControlFlow<Result<Infallible, Error>, ()>>("branch ControlFlow"),
                expected_abi::<Result<Infallible, Error>>("formal residual"), expected_abi::<Result<Infallible, Error>>("received residual"),
                expected_abi::<Error>("formal residual Error"), expected_abi::<Error>("received residual Error"),
                expected_abi::<&str>("captured key loan"), expected_abi::<usize>("captured offset scalar"), expected_abi::<&[u8]>("captured frame loan"),
                expected_abi::<&mut Collection>("state body binding"), expected_abi::<SourceRecords<'_>>("records body binding"),
                expected_abi::<&OriginalSourcePlan>("original body binding")]);
        }
        if typed { apply(&records[5], append_apply_typed(&key, 7, &frame)); }
        else { apply(&records[5], append_apply(&key, 7, &frame)); }
        for (i, a) in records.iter().enumerate() {
            assert_eq!(a.factory, if i == 2 || i == 5 { FactoryChronology::RuntimePriced } else { FactoryChronology::InlineConst });
            assert_eq!(a.captures, if i == 2 { CaptureQualification::BorrowedElements }
                else if i == 5 { CaptureQualification::BorrowedKeyFrameAndScalarOffset } else { CaptureQualification::None });
        }
        let f = facts(element, 0, 1, false, false);
        let inv = if typed { local_inventory_typed(&f) } else { local_inventory(&f) }.unwrap();
        assert_eq!(inv[0].profile, SourceProfile::InstrumentedLayoutsDefaultEvents);
        assert_eq!(inv[0].callback_abi.len(), 6);
        assert!(inv[0].rows.iter().flat_map(|r| &r.endpoints).all(|e|
            e.name != "shared F witness" && e.name != "mutable F witness"));
    }
    }
}

#[test]
fn append_transaction_independent_readiness_expression_oracle() {
    // Complete direct readiness-refusal body, independently enumerated. No
    // production row/pool/extent/event constant supplies expected values.
    let mut f = facts(1, 0, 1, false, false);
    f.ready = false;
    f.custody = CustodyFacts::Pending;
    f.public = false;
    let paths = local_inventory(&f).unwrap();
    assert_eq!(paths.len(), 1);
    let mut expected = Oracle::default();
    expected.call(size_sum!((&CompactPublisher,), bool, bool), 1); // ready
    expected.call(size_sum!((&Option<CompactDirectoryCustody>,),
        Option<&CompactDirectoryCustody>, Option<&CompactDirectoryCustody>), 1); // as_ref
    expected.ctl(size_sum!((&CompactDirectoryCustody,), (&CompactDirectoryCustody,),
        &CompactDirectoryCustody, bool, bool), 1 + 1 + 1 + 1, 1); // predicate
    expected.call(0, 2); // is_none_or + FnOnce dispatch, actual zero-sized item
    expected.ctl(size_sum!(Option<&CompactDirectoryCustody>, bool, bool), 1, 1);
    expected.ctl(size_sum!(CompactDirectoryState, bool), 1 + 1, 1);
    expected.ctl(size_of::<bool>(), 1 + 1, 1);
    expected.ctl(size_sum!(Result<(), String>, Result<(), String>), 1 + 1, 1);
    expected.call(size_sum!((&str,), String, String), 1);
    expected.p += 2 * 29; // source literal read + outward String initialized content
    expected.assert(&paths[0]);
    assert_eq!(paths[0].delegated_leaf, 0);
    assert_eq!(paths[0].escaped_error_content, Some(29)); // exact literal content, not capacity
    assert!(paths[0].lifetime.error_escapes);
    assert!(!paths[0].lifetime.custody_failed); // direct early return bypasses block
    assert!(!paths[0].lifetime.public_checked);
}

#[test]
fn append_transaction_all_local_families_and_rank_callback_oracle() {
    let mut f = facts(6, 0, 6, true, true);
    f.shape = vec![2, 3];
    let paths = local_inventory(&f).unwrap();
    let success = terminal(&paths, Site::Success);
    for family in 0..18 {
        assert!(success.rows.iter().any(|row| row.family == family), "missing A{family:02}");
    }
    assert_eq!(success.rows.iter().filter(|r| r.expression == "delegated quote_payload_step exactly once").count(), 1);
    // Rank has r callbacks/multiplies/propagations and r+1 next observations.
    let expected_events = [
        ("fold iterator.next observations", 3), ("rank checked_mul", 2),
        ("rank ok_or(Bounds)", 2), ("rank successful/error propagation", 2),
        ("try_fold?", 1),
    ];
    for (expression, count) in expected_events {
        assert_eq!(success.rows.iter().find(|r| r.expression == expression).unwrap().repetitions, count);
    }
    let checked_mul = success.rows.iter().find(|r| r.expression == "rank checked_mul").unwrap();
    let expected_b = size_sum!((usize, usize), Option<usize>, Option<usize>);
    assert_eq!(checked_mul.work().unwrap(), Work {
        k: 2, v: 0, p: (2 * expected_b * 2) as u64,
    });
    let callback = success.rows.iter().find(|r| r.expression == "try_fold actual callback endpoints").unwrap();
    let expected_b = size_sum!(&mut (), (usize, &usize), (usize, &usize),
        usize, &usize, Result<usize, Error>, Result<usize, Error>);
    let mut oracle = Oracle::default();
    oracle.ctl(expected_b, 4, 2);
    let observed = callback.work().unwrap();
    assert_eq!((observed.k as u128, observed.v as u128, observed.p as u128),
        (oracle.k, oracle.v, oracle.p));
    // Target type alignment/padded tuples are explicit, not pointer-size guesses.
    for row in &success.rows {
        assert!(row.family <= 17);
        for e in &row.endpoints { assert!(e.alignment.is_power_of_two()); assert!(!e.ty.is_empty()); }
    }
    // Every dependency has exactly one body owner per path (multiplicity is in
    // occurrences); no duplicate native/leaf/retirement price under another ID.
    for path in &paths {
        for (i, import) in path.imports.iter().enumerate() {
            assert!(!import.expression.is_empty());
            assert!(!path.imports[..i].iter().any(|old| old.id == import.id));
        }
    }
}

#[test]
fn append_transaction_each_missing_import_refuses_no_partial_total() {
    let f = facts(1, 0, 1, true, true);
    let baseline = quote_append_attempt(&f, &synthetic(f.original)).unwrap();
    assert!(baseline.synthetic_imports_only);
    assert!(baseline.predecessor_still_required);
    assert_eq!(baseline.original, 11);
    assert!(baseline.logical_work > 0);
    assert!(baseline.logical_inline_union > 0);
    assert!(baseline.backing_obligation > 1500);
    assert_eq!(baseline.escaped_capacity_obligation, 4096);
    for missing in IMPORTS {
        assert!(baseline.paths.iter().any(|p| p.imports.iter().any(|u| u.id == missing)),
            "fixture never reached {missing:?}");
        let mut dependencies = synthetic(f.original);
        dependencies.entries.iter_mut().find(|(id, _)| *id == missing).unwrap().1 = Contract::Unresolved;
        assert!(matches!(quote_append_attempt(&f, &dependencies),
            Err(AppendQuoteError::Unresolved(id)) if id == missing));
        let mut absent = synthetic(f.original);
        absent.entries.retain(|(id, _)| *id != missing);
        assert!(matches!(quote_append_attempt(&f, &absent),
            Err(AppendQuoteError::Unresolved(id)) if id == missing));
    }
    assert!(matches!(quote_append_attempt(&f, &Dependencies::unresolved()),
        Err(AppendQuoteError::Unresolved(Import::IngressPhase))));
    assert!(matches!(quote_append_attempt(&f, &synthetic(999)),
        Err(AppendQuoteError::Inconsistent("import original"))));
    let mut duplicate = synthetic(11);
    duplicate.entries.push((Import::IngressPhase, Contract::Unresolved));
    assert!(matches!(quote_append_attempt(&f, &duplicate),
        Err(AppendQuoteError::Inconsistent("duplicate import"))));
}

#[test]
fn append_transaction_independent_identity_trace_first_interior_final() {
    // Separate trace oracle: derive occurrences from frame chronology, not Rows.
    for elements in [1, 4096, 4097] {
        for gamma in [false, true] {
            for norm in [false, true] {
                for (offset, n) in [(0, elements.min(4096)), (elements - 1, 1)] {
                    let f = facts(elements, offset, n, gamma, norm);
                    let paths = local_inventory(&f).unwrap();
                    let success = terminal(&paths, Site::Success);
                    let t = &success.lifetime;
                    let first = offset == 0;
                    let last = offset + n == elements;
                    assert_eq!(t.creations, if first { 2 } else { 0 });
                    assert_eq!((t.encoded_write_bytes, t.raw_write_bytes), (8 * n, 4 * n));
                    assert_eq!(t.finishes, if last { 2 } else { 0 });
                    assert_eq!(t.tensor_insertions, usize::from(last));
                    assert_eq!(t.norm_insertions, usize::from(last && norm));
                    assert_eq!(t.snapshots, usize::from(last));
                    assert_eq!(t.owners.len(), 2);
                    for (owner, role) in t.owners.iter().zip([Role::Encoded, Role::Raw]) {
                        assert_eq!(owner.identity, Identity { original: 11, cursor: 0,
                            association: 17, occurrence: 23, role });
                        assert_eq!(owner.disposition, if last { Disposition::FinishedBacking } else { Disposition::Remains });
                    }
                    assert!(!t.payload_before_map_clear);
                    assert!(!t.error_escapes);
                    assert_eq!(t.gamma_transferred_not_zeroized, last && gamma);
                }
            }
        }
    }
    // Interior frame independent of completion, rectangular row/block crossings.
    let mut f = facts(12, 2, 7, true, true);
    f.shape = vec![3, 4];
    f.norm = Some((4, 3, 2));
    let paths = local_inventory(&f).unwrap();
    let t = &terminal(&paths, Site::Success).lifetime;
    assert_eq!((t.creations, t.finishes, t.snapshots), (0, 0, 0));
    assert_eq!((t.encoded_write_bytes, t.raw_write_bytes), (56, 28));
}

#[test]
fn append_transaction_failed_prefix_pending_consumption_and_unwind_order() {
    let f = facts(1, 0, 1, true, true);
    let paths = local_inventory(&f).unwrap();
    for (site, created, finishes) in [
        (Site::Admission, 0, 0), (Site::EncodedNew, 0, 0),
        (Site::RawNew, 1, 0), (Site::GammaNew, 2, 0), (Site::NormNew, 2, 0),
        (Site::ScannerFailure, 2, 0), (Site::ScannerWriteFailure, 2, 0),
        (Site::RawFailure, 2, 0), (Site::ScanFinish, 2, 0),
        (Site::EncodedFinish, 2, 1), (Site::RawFinish, 2, 2), (Site::Digest, 2, 2),
        (Site::NormFinish, 2, 2),
    ] {
        let p = terminal(&paths, site);
        assert_eq!((p.lifetime.creations, p.lifetime.finishes), (created, finishes), "{site:?}");
        assert!(p.lifetime.payload_before_map_clear);
        assert!(p.lifetime.public_checked && p.lifetime.public_cancel);
        assert!(p.lifetime.custody_failed);
        assert!(!p.lifetime.legacy_retired);
        let leaf_retired = p.lifetime.owners.iter().filter(|o| o.disposition == Disposition::LeafRetired).count();
        assert_eq!(leaf_retired, usize::from(matches!(site, Site::ScannerWriteFailure | Site::RawFailure)));
        let imported_cleanup = p.imports.iter().find(|u| u.id == Import::PendingRemainingRetirement)
            .map_or(0, |u| u.occurrences);
        assert_eq!(imported_cleanup, p.lifetime.owners.iter()
            .filter(|o| o.disposition == Disposition::CleanupRetired).count());
    }
    let scanner = &terminal(&paths, Site::ScannerWriteFailure).lifetime;
    assert_eq!((scanner.encoded_write_bytes, scanner.raw_write_bytes), (8, 0));
    let raw = &terminal(&paths, Site::RawFailure).lifetime;
    assert_eq!((raw.encoded_write_bytes, raw.raw_write_bytes), (8, 4));
    assert_eq!(raw.scanner_offset_after, Some(1));
    assert_eq!(raw.collection_offset_after, 0); // terminal, never retry
    assert!(terminal(&paths, Site::RawFinish).lifetime.temporary_encoded_backing_retired);
    for unwind in paths.iter().filter(|p| p.path.unwind) {
        assert!(!unwind.lifetime.public_checked);
        assert!(!unwind.lifetime.public_cancel);
        assert!(!unwind.lifetime.custody_failed);
        assert!(unwind.lifetime.payload_before_map_clear);
        assert!(!unwind.lifetime.error_escapes);
        assert!(!unwind.imports.iter().any(|u| u.id == Import::NativeErrorDisplay));
    }
    // Direct early-return versus public checked/cancel; neither runs phase guard.
    let mut early = facts(1, 0, 1, false, false);
    early.visits = u64::MAX; // same pre-phase escape, on actual legacy custody
    early.retained = false;
    early.custody = CustodyFacts::Legacy;
    let public = local_inventory(&early).unwrap();
    assert!(public[0].lifetime.legacy_retired);
    early.public = false;
    let direct = local_inventory(&early).unwrap();
    assert!(!direct[0].lifetime.legacy_retired);
    assert!(!direct[0].lifetime.payload_before_map_clear);
}

#[test]
fn append_transaction_lastwins_capacity_and_resident_equation() {
    let mut f = facts(6, 0, 6, true, true);
    f.capacities.tensor_population = 3;
    f.capacities.norm_population = 2;
    let old = PriorValue { key_capacity: 31, shape_capacity: 5, gamma_capacity: 7, norm_bytes: 101 };
    f.capacities.tensor_old = Some(old);
    f.capacities.norm_old = Some(old);
    for cap in [0, 1] {
        f.capacities.snapshots_capacity = cap;
        let paths = local_inventory(&f).unwrap();
        let success = terminal(&paths, Site::Success);
        assert!(success.lifetime.replaced_tensor && success.lifetime.replaced_norm);
        assert_eq!(success.lifetime.snapshots, 1); // never last-wins
        assert_eq!(success.lifetime.snapshot_growth_required, cap == 0);
        let r = &success.resident;
        let discarded = 2 * (31 + 5 * std::mem::size_of::<usize>() + 7 * 8 + 101);
        assert_eq!(r.displaced_bytes, discarded);
        assert_eq!(r.gamma_bytes, 6 * 8);
        assert_eq!(r.shape_bytes, 3 * std::mem::size_of::<usize>());
        let c = f.capacities;
        let expected = c.used as u128 - c.manifest_charge as u128 - c.collection_charge as u128
            + (c.manifest_charge.max(r.manifest_need)) as u128
            + (c.collection_charge.max(r.collection_need)) as u128;
        assert_eq!(r.prospective_total as u128, expected);
    }
    // Norm absence leaves an earlier norm entry untouched.
    f.norm = None;
    let paths = local_inventory(&f).unwrap();
    let success = terminal(&paths, Site::Success);
    assert!(!success.lifetime.replaced_norm);
    assert_eq!(success.lifetime.norm_insertions, 0);
    f.capacities.snapshots_len = 2;
    assert!(matches!(local_inventory(&f), Err(AppendQuoteError::Inconsistent(_))));
}

#[test]
fn append_transaction_malformed_prefixes_checked_arithmetic_and_identity() {
    for (len, site) in [(0, Site::FrameEmpty), (16385, Site::FrameLength), (3, Site::FrameAlignment)] {
        let mut f = facts(1, 0, 1, false, false);
        f.byte_len = len;
        let paths = local_inventory(&f).unwrap();
        let p = terminal(&paths, site);
        assert_eq!(p.delegated_leaf, 0);
        assert_eq!(p.lifetime.creations, 0);
    }
    for site in [Site::Root, Site::KeyOrder, Site::FrameEnd, Site::WrongStage, Site::WorkOverflow] {
        let mut f = facts(1, 0, 1, false, false);
        match site {
            Site::Root => f.root = 12, Site::KeyOrder => f.key_matches = false,
            Site::FrameEnd => f.byte_len = 8, Site::WrongStage => f.collecting = false,
            Site::WorkOverflow => f.visits = u64::MAX, _ => unreachable!(),
        }
        let paths = local_inventory(&f).unwrap();
        assert_eq!(terminal(&paths, site).delegated_leaf, 0);
    }
    let mut shape = facts(1, 0, 1, false, false);
    shape.shape = vec![usize::MAX, 2, 7];
    let paths = local_inventory(&shape).unwrap();
    let failed = terminal(&paths, Site::ShapeMultiply(1));
    for expr in ["rank checked_mul", "rank ok_or(Bounds)", "fold iterator.next observations"] {
        assert_eq!(failed.rows.iter().find(|r| r.expression == expr).unwrap().repetitions, 2);
    }
    let mut f = facts(4097, 1, 1, false, false);
    f.encoded.as_mut().unwrap().occurrence += 1;
    assert!(matches!(local_inventory(&f), Err(AppendQuoteError::Inconsistent("Pending identity"))));
    let mut f = facts(4097, 1, 1, false, false);
    f.raw = None;
    f.raw_written = None;
    let paths = local_inventory(&f).unwrap();
    assert_eq!(terminal(&paths, Site::RawMissing).lifetime.raw_write_bytes, 0);
    assert!(!paths.iter().any(|p| p.path.site == Site::Success));
    assert_eq!(add(u64::MAX, 1), Err(AppendQuoteError::Bounds));
    assert_eq!(mul(u64::MAX, 2), Err(AppendQuoteError::Bounds));
    assert_eq!(plus(usize::MAX, 1), Err(AppendQuoteError::Bounds));
    assert_eq!(times(usize::MAX, 2), Err(AppendQuoteError::Bounds));
    let mut deps = synthetic(11);
    deps.entries[0].1 = Contract::Synthetic { original: 11, work: u64::MAX, backing: 0, escaped_capacity: 4096 };
    assert!(matches!(quote_append_attempt(&facts(1, 0, 1, false, false), &deps), Err(AppendQuoteError::Bounds)));
}

#[test]
fn append_transaction_actual_callable_abi_short_borrows_and_negative_capture() {
    let actual = public_callable_layouts();
    for item in actual {
        assert_eq!((item.size, item.alignment), (0, 1));
        assert_eq!((item.shared, item.mutable), (size_of::<&()>(), size_of::<&mut ()>()));
        assert_eq!((item.shared_alignment, item.mutable_alignment),
            (align_of::<&()>(), align_of::<&mut ()>()));
    }
    let ready = readiness_callback();
    let fold = shape_product_callback();
    let norm = norm_constructor_callback();
    let gamma = gamma_extraction_callback();
    assert_eq!(size_of_val(&ready), 0);
    assert_eq!(size_of_val(&fold), 0);
    assert_eq!(size_of_val(&norm), 0);
    assert_eq!(size_of_val(&gamma), 0);
    fn bound<F: for<'a> FnMut(usize, &'a usize) -> R<usize>>(_: F) {}
    bound(fold);
    assert_eq!([2usize, 3].iter().try_fold(1, shape_product_callback()), Ok(6));
    let mut source = vec![3i64, 5, 8];
    source.reserve_exact(5);
    let pointer = source.as_ptr();
    let capacity = source.capacity();
    let moved = gamma(Zeroizing::new(source));
    assert_eq!((moved.as_ptr(), moved.capacity()), (pointer, capacity));
    assert_eq!(moved, [3, 5, 8]); // transferred ordinary Vec not zeroized by old shell
    for element in [1usize, 4096] {
        let predicate = checked_end_callback(&element);
        assert_eq!(size_of_val(&predicate), size_of::<&usize>());
        assert!(predicate(element + 1));
        let bytes = 1f32.to_le_bytes();
        let key = String::from("weight");
        let apply = append_apply(&key, 0, &bytes);
        fn apply_bound<F>(_: &F)
        where F: for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>, &'o OriginalSourcePlan) -> R<()> {}
        apply_bound(&apply);
        assert_eq!(size_of_val(&apply), size_sum!(&str, usize, &[u8]));
        // Apply cannot outlive key/frame; no root or collector fabricated here.
        drop(apply);
    }
    let capture = [3u64, 5, 8];
    let synthetic = move |_: usize| capture[0] != capture[1];
    assert!(size_of_val(&synthetic) > 0);
    let mut rows = Vec::new();
    callback_rows(&mut rows, 5, "test-only nonzero capture", synthetic, 1);
    let independently_expected = 3 * size_of_val(&synthetic)
        + 2 * size_of::<(usize,)>() + size_of::<usize>() + 2 * size_of::<bool>();
    assert_eq!(rows[0].extent().unwrap(), independently_expected);
}

#[test]
fn append_transaction_independent_ledger_is_not_authenticated_payer() {
    let f = facts(1, 0, 1, false, false);
    let quote = quote_append_attempt(&f, &synthetic(11)).unwrap();
    struct Ledger { original: u64, remaining: u128, spent: u128, callbacks: usize }
    impl Ledger {
        fn attempt(&mut self, original: u64, work: u128, resize_ok: bool) -> bool {
            if self.original != original || self.remaining < work { return false; }
            self.remaining -= work;
            self.spent += work;
            if !resize_ok { return false; } // no refund after prepay
            self.callbacks += 1;
            true
        }
    }
    let cost = quote.logical_work as u128;
    for available in [cost - 1, cost] {
        let mut l = Ledger { original: 11, remaining: available, spent: 0, callbacks: 0 };
        assert_eq!(l.attempt(11, cost, true), available == cost);
        assert_eq!(l.callbacks, usize::from(available == cost));
    }
    let mut l = Ledger { original: 11, remaining: cost, spent: 0, callbacks: 0 };
    assert!(!l.attempt(12, cost, true));
    assert_eq!((l.spent, l.callbacks), (0, 0));
    assert!(!l.attempt(11, cost, false));
    assert_eq!((l.spent, l.callbacks), (cost, 0));
    assert!(quote.predecessor_still_required);
    assert!(quote.synthetic_imports_only);
}
