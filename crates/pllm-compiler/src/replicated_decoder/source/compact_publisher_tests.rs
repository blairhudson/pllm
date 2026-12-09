//! Generated source only. Definitions are NOT evidence until native gates run.
use super::*;
use super::super::compact_publisher_scan::quote::ScanEstimate;

impl Publisher {
    /// Quote scanner construction, frame processing (including both writers)
    /// and scanner finish. Excludes outer collector, seal and replay work.
    pub(in crate::replicated_decoder) fn shape_only_scan_work(&self) -> ScanEstimate {
        let Stage::Collecting(owner) = &self.compact.as_ref().unwrap().stage else {
            panic!("scan estimate requires collecting publisher");
        };
        let collection = owner.payload().unwrap();
        let mut estimate = ScanEstimate::default();
        for (key, shape) in &collection.shapes {
            let elements = shape.iter().try_fold(1usize, shape_product_callback()).unwrap();
            let columns = match shape.as_slice() { [_, c] => Some(*c), _ => None };
            let gamma = collection.gamma_keys.contains(key);
            let norm = collection.requests.get(key).copied();
            estimate.count_tensor(elements, columns, gamma, norm);
        }
        estimate
    }
}

#[path = "compact_publisher_structural_puma_seam_tests.rs"]
pub(super) mod structural_puma_seam;

// DISCONNECTED scalar prefix model, not public seal, continuation, or prepaid
// grant. Authenticity and payload acquisition precede this proposed scalar cut;
// no CollectorAttempt is installed and no ID element is fetched here.
fn proposed_terminal_scalars(expected: usize, ids: &[u32], cursor: impl FnOnce() -> usize,
    shapes: impl FnOnce() -> usize, offset: impl FnOnce() -> usize) -> Result<usize, Error> {
    let length = ids.len();
    if length != expected { return Err(Error::Binding); }
    if cursor() != shapes() || offset() != 0 { return Err(Error::Binding); }
    Ok(length) // Dimension only: NOT vocabulary/snapshot/record validation.
}

fn proposed_vocabulary<'a>(ids: &'a [u32]) -> impl for<'s, 'r, 'o> FnOnce(
    &'s mut Collection,
    crate::replicated_decoder::program::source_entry::ingress::SourceRecords<'r>,
    &'o crate::original_source::OriginalSourcePlan,
) -> Result<(), Error> + 'a {
    move |state: &mut Collection, _, _| {
        if ids.iter().any(|id| *id as usize >= state.vocabulary) { return Err(Error::Binding); }
        Ok(())
    }
}

#[test]
fn seal_entry_proposed_length_cursor_offset_refuse_without_guard_or_id_reads() {
    let owner = bounded_test_collector();
    let expected = owner.manifest().rows;
    let root = owner.payload().unwrap().root.budget() as *const _;
    let payload = owner.payload().unwrap() as *const _;
    let used = owner.payload().unwrap().root.budget().used_bytes();
    assert!(expected > 0);
    // Poison vocabulary values never inspected: each earlier scalar refuses.
    let ids = vec![u32::MAX; expected];
    let state = owner.payload().unwrap();
    assert!(state.cursor < state.shapes.len());
    assert_eq!(proposed_terminal_scalars(expected, &ids[..expected - 1],
        || panic!("length refusal read cursor"), || panic!("length refusal read shapes"),
        || panic!("length refusal read offset")),
        Err(Error::Binding));
    let reads = std::cell::Cell::new([0usize; 3]);
    let probe = |index: usize, value: usize| {
        let reads = &reads;
        move || {
            let mut counts = reads.get();
            counts[index] += 1;
            reads.set(counts);
            value
        }
    };
    assert_eq!(proposed_terminal_scalars(expected, &ids, probe(0, state.cursor),
        probe(1, state.shapes.len()), || panic!("cursor refusal read offset")), Err(Error::Binding));
    assert_eq!(reads.get(), [1, 1, 0]);
    reads.set([0; 3]);
    // Separate scalar-model input, not mutation of genuine collection completion.
    assert_eq!(proposed_terminal_scalars(expected, &ids, probe(0, state.shapes.len()),
        probe(1, state.shapes.len()), probe(2, 1)), Err(Error::Binding));
    assert_eq!(reads.get(), [1, 1, 1]);
    assert_eq!(owner.payload().unwrap() as *const _, payload);
    assert_eq!(owner.payload().unwrap().root.budget() as *const _, root);
    assert_eq!(owner.payload().unwrap().root.budget().used_bytes(), used);
    // Pin model's whole body: no hidden iter/phase/read after length mismatch.
    let text = include_str!("compact_publisher_tests.rs");
    let body = text.split_once("fn proposed_terminal_scalars(").unwrap().1
        .split_once("fn proposed_vocabulary").unwrap().0;
    let tokens = |s: &str| s.lines().map(|line| line.split("//").next().unwrap())
        .collect::<String>().chars().filter(|c| !c.is_whitespace()).collect::<String>();
    assert_eq!(tokens(body), tokens(r#"
        expected: usize, ids: &[u32], cursor: impl FnOnce() -> usize,
        shapes: impl FnOnce() -> usize, offset: impl FnOnce() -> usize) -> Result<usize, Error> {
        let length = ids.len();
        if length != expected { return Err(Error::Binding); }
        if cursor() != shapes() || offset() != 0 { return Err(Error::Binding); }
        Ok(length)
    }
    "#));
    // Exact vocabulary-only factory and closure: duplicate ID walks, snapshots,
    // record validation, or token copying must change this pinned body.
    let vocabulary = text.split_once("fn proposed_vocabulary<'a>(").unwrap().1
        .split_once("#[test]").unwrap().0;
    assert_eq!(tokens(vocabulary), tokens(r#"
        ids: &'a [u32]) -> impl for<'s, 'r, 'o> FnOnce(
            &'s mut Collection,
            crate::replicated_decoder::program::source_entry::ingress::SourceRecords<'r>,
            &'o crate::original_source::OriginalSourcePlan,
        ) -> Result<(), Error> + 'a {
            move |state: &mut Collection, _, _| {
                if ids.iter().any(|id| *id as usize >= state.vocabulary) { return Err(Error::Binding); }
                Ok(())
            }
        }
    "#));
}

#[test]
fn seal_entry_zero_frames_selects_terminal_once_and_append_error_abandons_it() {
    // Selector model only, paired with exact current driver body in ingress
    // tests. No real build/append refusal is bypassed to obtain a terminal owner.
    let select = |frames: &[Result<(), Error>], terminal: &std::cell::Cell<usize>| -> Result<(), Error> {
        let mut frames = frames.iter();
        loop {
            let Some(frame) = frames.next() else {
                terminal.set(terminal.get() + 1);
                return Err(Error::Binding); // Proposed terminal refusal, no success.
            };
            (*frame)?;
        }
    };
    for (frames, count) in [(&[][..], 1), (&[Ok(())][..], 1), (&[Err(Error::Bounds)][..], 0)] {
        let terminal = std::cell::Cell::new(0);
        assert_eq!(select(frames, &terminal), Err(if count == 0 { Error::Bounds } else { Error::Binding }));
        assert_eq!(terminal.get(), count);
    }
}

#[test]
fn seal_entry_terminal_plain_checked_abi_rows_stop_before_unpriced_deep_drop() {
    use std::{convert::Infallible, mem::size_of_val, ops::ControlFlow};
    use crate::replicated_decoder::program::source_entry::ingress::SourceRecords;
    use crate::original_source::OriginalSourcePlan;
    type C = SourceCollector<Collection>;
    type Frame = (&'static str, usize, &'static [u8]);
    type R<T> = Result<T, Error>;
    type Row = (usize, usize, usize, usize); // calls, controls, repetitions, bytes
    // Const fixed_group equivalents of append_quote's plain/checked equations.
    // Separate calls, controls, repetitions. These are ABI observations ONLY;
    // neither this evaluator nor deep retirement has an entry payer here.
    const fn plain<A, T>() -> usize { 2 * size_of::<A>() + 2 * size_of::<T>() }
    const fn checked<A, T>() -> usize {
        plain::<A, R<T>>() + size_of::<ControlFlow<R<Infallible>, T>>() + size_of::<R<Infallible>>()
    }
    fn factory<F, P>(item: &F) -> (Row, Row, usize)
    where F: Fn(&'static [u32]) -> P,
        P: for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>, &'o OriginalSourcePlan) -> R<()>,
    {
        // Factory item is inferred, never coerced to fn pointer. Plain factory
        // return has no Try; phase's checked caller includes waiting/moved F.
        let _ = item;
        let factory = (1, 0, 1, plain::<(&[u32],), P>() + 4 * size_of::<F>());
        let phase = (1, 1, 1, checked::<(&mut C, usize, usize, u64, P), ()>() + 4 * size_of::<P>());
        // Independent extents: whole padded actual/formal tuple and Result,
        // Try Flow/residual, plus callable waiting/moved/consumed/drop slots.
        assert_eq!(factory, (1, 0, 1,
            size_of::<(&[u32],)>() + size_of::<(&[u32],)>()
            + size_of::<P>() + size_of::<P>() + 4 * size_of::<F>()));
        assert_eq!(phase, (1, 1, 1,
            size_of::<(&mut C, usize, usize, u64, P)>()
            + size_of::<(&mut C, usize, usize, u64, P)>()
            + size_of::<R<()>>() + size_of::<R<()>>()
            + size_of::<ControlFlow<R<Infallible>, ()>>() + size_of::<R<Infallible>>()
            + size_of::<P>() + size_of::<P>() + size_of::<P>() + size_of::<P>()));
        (factory, phase, size_of::<P>())
    }
    let (factory_row, phase_row, callable) = factory(&proposed_vocabulary);
    let rows = [
        (1usize, 1usize, 1usize, plain::<(&mut std::slice::Iter<'_, Frame>,), Option<&Frame>>()),
        (1, 0, 1, plain::<(&mut Option<C>,), Option<&mut C>>()),
        (1, 1, 1, checked::<(Option<&mut C>, Error), &mut C>()),
        // Terminal is a tail return Result, not a fictional propagated `?`.
        (1, 0, 1, plain::<(&mut C, &[u32]), R<()>>()),
        (1, 0, 1, plain::<(&mut Option<Collection>,), Option<Collection>>()),
        (1, 0, 1, plain::<(Option<Collection>,), ()>()),
        factory_row,
        phase_row,
    ];
    // No helper reuse in oracle. Every row pins its own control multiplicity
    // and exact padded byte extent, not merely a positive/large-enough bound.
    let expected = [
        (1, 1, 1, 2 * size_of::<(&mut std::slice::Iter<'_, Frame>,)>() + 2 * size_of::<Option<&Frame>>()),
        (1, 0, 1, 2 * size_of::<(&mut Option<C>,)>() + 2 * size_of::<Option<&mut C>>()),
        (1, 1, 1, 2 * size_of::<(Option<&mut C>, Error)>() + 2 * size_of::<R<&mut C>>()
            + size_of::<ControlFlow<R<Infallible>, &mut C>>() + size_of::<R<Infallible>>()),
        (1, 0, 1, 2 * size_of::<(&mut C, &[u32])>() + 2 * size_of::<R<()>>()),
        (1, 0, 1, 2 * size_of::<(&mut Option<Collection>,)>() + 2 * size_of::<Option<Collection>>()),
        (1, 0, 1, 2 * size_of::<(Option<Collection>,)>() + 2 * size_of::<()>()),
    ];
    assert_eq!(&rows[..6], &expected);
    assert_eq!(rows[6].0, 1);
    assert_eq!(rows[6].1, 0);
    assert_eq!(rows[6].2, 1);
    assert_eq!(rows[7].0, 1);
    assert_eq!(rows[7].1, 1);
    assert_eq!(rows[7].2, 1);
    for (index, (calls, controls, repetitions, bytes)) in rows.into_iter().enumerate() {
        let work = repetitions * (calls + controls + 2 * bytes * (calls + controls + 1));
        let expected_work = match index {
            0 | 2 | 7 => 2 + 6 * bytes,
            1 | 3 | 4 | 5 | 6 => 1 + 4 * bytes,
            _ => unreachable!(),
        };
        assert_eq!(work, expected_work, "row {index}");
    }
    assert_ne!(rows[2].3, plain::<(Option<&mut C>, Error), R<&mut C>>());
    assert_ne!(rows[3].3, checked::<(&mut C, &[u32]), ()>());
    assert_ne!(rows[5].3, plain::<(Option<&Collection>,), ()>());
    let closure = proposed_vocabulary(&[]);
    assert_eq!(callable, size_of_val(&closure));
    assert_eq!(callable, size_of::<&[u32]>());
    assert_eq!(size_of_val(&proposed_vocabulary), 0);
    assert_eq!(factory_row.3, 2 * size_of::<(&[u32],)>() + 2 * callable);
    // No numeric fee for drop(Some(Collection)) follows from these transfer
    // rows. Owned shapes/keys/ranks/snapshots require missing deep-drop import.
    let collection = include_str!("compact_publisher.rs").split_once("struct Collection {").unwrap().1
        .split_once("// One lexical apply definition").unwrap().0;
    for owned in ["shapes: Vec<(String, Vec<usize>)>", "snapshots: Vec<Snapshot>",
        "requests: BTreeMap<String, (usize, usize, usize)>", "tokens: Zeroizing<Vec<i64>>"] {
        assert!(collection.contains(owned), "deep-drop owner import remains required: {owned}");
    }
    // Existing owner-neutral import still refuses. This is an explicit request
    // for its missing collection-retirement facet, NOT a new seal call site or
    // a claim that a transfer row buys that owned traversal.
    assert!(matches!(append_external(AppendGate::Build, AppendImport::ResidentCapacity,
        AppendFacet::CollectionPartialDrop), Err(AppendFailure::Refused {
            gate: AppendGate::Build, import: AppendImport::ResidentCapacity,
            facet: AppendFacet::CollectionPartialDrop,
        })));
}

#[test]
fn seal_entry_current_public_seal_prices_before_scalar_and_snapshot_checks() {
    let compact = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    let source = include_str!("compact_publisher.rs");
    let body = source.split_once("pub(super) fn seal(&mut self, ids: &[u32]) -> Result<(), String> {").unwrap().1
        .split_once("// Feed original retained F32 bytes").unwrap().0;
    // Strip only comments, not statements; whole current entry/feed body pinned.
    let body = body.lines().filter(|line| !line.trim_start().starts_with("//")).collect::<String>();
    let call = "seal_feed_callback(&ids, &expected)";
    assert_eq!(body.matches(call).count(), 1);
    let factory = source.split_once("fn seal_feed_callback").unwrap().1
        .split_once("fn typed_create_error").unwrap().0;
    let (signature, callback) = factory.split_once("move |state:").unwrap();
    assert_eq!(compact(signature), compact(r#"
        <'a>(ids: &'a &'a [u32], expected: &'a usize)
            -> impl for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>,
                &'o crate::original_source::OriginalSourcePlan) -> Result<(), Error> + 'a
        {
    "#));
    let (args, callback) = callback.split_once("| {").unwrap();
    assert_eq!(compact(args), compact(r#"
        &mut Collection, records: SourceRecords<'_>, _: &crate::original_source::OriginalSourcePlan
    "#));
    let callback = callback.trim_end().strip_suffix('}').unwrap();
    assert_eq!(callback.matches("ids.len() != *expected").count(), 1);
    let predicate_call = "seal_vocabulary_predicate(&state.vocabulary)";
    assert_eq!(callback.matches(predicate_call).count(), 1);
    let traversal_call = "seal_vocabulary_any(&mut ids.iter(), seal_vocabulary_predicate(&state.vocabulary))";
    assert_eq!(callback.matches(traversal_call).count(), 1);
    let predicate = source.split_once("fn seal_vocabulary_predicate").unwrap().1
        .split_once("\n}\n").unwrap().0;
    assert_eq!(compact(predicate), compact(r#"
        (vocabulary: &usize) -> impl FnMut(&u32) -> bool + '_ {
            move |id| *id as usize >= *vocabulary
    "#));
    // Pin the installed copy loop, then undo it, the explicit traversal helper
    // call and the genuine factory extractions to reconstruct the independent legacy feed.
    // Both guards and every subsequent statement must retain original order.
    let explicit_copy = "for &id in *ids {\n            state.tokens.push(i64::from(id));\n        }";
    assert_eq!(callback.matches(explicit_copy).count(), 1);
    assert!(!callback.contains(".extend("));
    let inline = format!("|state, records, _| {{{}",
        callback.replacen("ids.len() != *expected", "ids.len() != expected", 1)
            .replacen(traversal_call, "ids.iter().any(|id| *id as usize >= state.vocabulary)", 1)
            .replacen(explicit_copy, "state.tokens.extend(ids.iter().map(|v| i64::from(*v)));", 1));
    assert_eq!(compact(&body.replacen(call, &inline, 1)), compact(r#"
        if !self.ready() { return Err("compact acquisition not ready".into()); }
        if !matches!(&self.stage, Stage::Collecting(owner) if owner.payload().is_ok()) {
            return Err("compact publisher is not collecting".into());
        }
        let stage = std::mem::replace(&mut self.stage, Stage::Retired);
        let Stage::Collecting(mut owner) = stage else {
            return Err("compact publisher is not collecting".into());
        };
        let expected = owner.manifest().rows;
        let feed_visits = self.visits.checked_mul((self.disk_bytes / 20)
            .checked_add(ids.len()).and_then(|n| n.checked_add(1))
            .ok_or("compact feed work overflow")? as u64,)
            .ok_or("compact feed work overflow")?;
        owner.phase(self.manifest_bytes, self.collection_bytes, feed_visits,
            |state, records, _| {
                if ids.len() != expected || state.cursor != state.shapes.len() || state.offset != 0
                    || ids.iter().any(|id| *id as usize >= state.vocabulary) {
                    return Err(Error::Binding);
                }
                if state.snapshots.len() != state.shapes.len() { return Err(Error::Binding); }
                for ((key, shape), snapshot) in state.shapes.iter().zip(&state.snapshots) {
                    let words = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d).ok_or(Error::Bounds))?;
                    let tensor = records.tensors.get(key).ok_or(Error::Binding)?;
                    if tensor.shape != *shape || tensor.digest != snapshot.encoded.digest()
                        || snapshot.encoded.size() != words as u64 * 8 || snapshot.raw.size() != words as u64 * 4 {
                        return Err(Error::Binding);
                    }
                }
                state.tokens.try_reserve_exact(ids.len()).map_err(allocation)?;
                if state.tokens.capacity() != ids.len() { return Err(Error::Bounds); }
                state.tokens.extend(ids.iter().map(|v| i64::from(*v)));
                Ok(())
            },
        ).map_err(native)?;
    "#));
}

#[test]
fn seal_post_zip_explicit_token_copy_matches_frozen_callback() {
    // Independent old tail. Never share the installed explicit copy loop.
    // This fixture supplies neither a new seal route nor a price for reaching it.
    fn old_extend(tokens: &mut Zeroizing<Vec<i64>>, ids: &[u32]) -> Result<(), Error> {
        tokens.try_reserve_exact(ids.len()).map_err(allocation)?;
        if tokens.capacity() != ids.len() {
            return Err(Error::Bounds);
        }
        tokens.extend(ids.iter().map(|v| i64::from(*v)));
        Ok(())
    }

    let (mut p, values) = fixture();
    collect(&mut p, &values);
    let compact = p.compact.as_deref_mut().unwrap();
    let Stage::Collecting(owner) = &mut compact.stage else { panic!("not collecting") };
    let rows = owner.manifest().rows;
    let ids: &[u32] = &[2, u32::MAX - 1, 0, 2];
    assert_eq!(ids.len(), rows);
    for (ids, expected, want) in [
        (&[][..], 0, &[][..]),
        (&[0][..], 1, &[0i64][..]),
        (&[2, 0, 1][..], 3, &[2i64, 0, 1][..]),
        (ids, rows, &[2i64, 4_294_967_294, 0, 2][..]),
    ] {
        for preallocated in [false, true] {
            owner.phase(0, 0, 1, |state, records, original| {
                // Only callback scalar inputs are adapted: expected for each small
                // case, and a wider vocabulary for the high valid ID.
                // The records and nonempty snapshot zip come from real collection.
                assert_eq!(state.tokens.capacity(), 0);
                state.vocabulary = u32::MAX as usize;
                assert_eq!(old_extend(&mut state.tokens, ids), Ok(()));
                let candidate = std::mem::replace(&mut state.tokens, Zeroizing::new(Vec::new()));
                assert_eq!(candidate.as_slice(), want);
                assert_eq!((candidate.len(), candidate.capacity()), (expected, expected));

                // Exercise fresh acquisition and exact pre-reserved backing. In
                // the latter case, reserve and the loop must retain allocation.
                if preallocated { state.tokens.try_reserve_exact(ids.len()).unwrap(); }
                let backing = (state.tokens.as_ptr(), state.tokens.capacity());
                assert_eq!(backing.1, if preallocated { expected } else { 0 });
                assert_eq!(seal_feed_callback(&ids, &expected)(state, records, original), Ok(()));
                assert_eq!(state.tokens.as_slice(), candidate.as_slice());
                assert_eq!((state.tokens.len(), state.tokens.capacity()), (expected, expected));
                if preallocated {
                    assert_eq!((state.tokens.as_ptr(), state.tokens.capacity()), backing);
                }
                state.tokens = Zeroizing::new(Vec::new());
                Ok(())
            }).unwrap();
        }
    }

    owner.phase(0, 0, 1, |state, records, original| {
        // Oversize before reserve, with enough spare slots that reserve is a
        // no-op even with an initialized canary. Neither tail may append.
        state.tokens.reserve_exact(rows + 1);
        state.tokens.push(-17);
        let backing = (state.tokens.as_ptr(), state.tokens.capacity());
        assert!(backing.1 > rows);
        assert_eq!(old_extend(&mut state.tokens, ids), Err(Error::Bounds));
        assert_eq!(state.tokens.as_slice(), &[-17]);
        assert_eq!((state.tokens.as_ptr(), state.tokens.capacity()), backing);
        assert_eq!(seal_feed_callback(&ids, &rows)(state, records, original), Err(Error::Bounds));
        assert_eq!(state.tokens.as_slice(), &[-17]);
        assert_eq!((state.tokens.as_ptr(), state.tokens.capacity()), backing);
        Ok(()) // Inspect the leaf, not owner retirement (covered by the public seal test).
    }).unwrap();
}

// Test-only counters for one selected row: shape pairs, digest pairs, encoded
// size getters, raw size getters. No observer callbacks or heap-backed trace.
#[derive(Default)]
struct OrderedSealObservation {
    row: usize,
    reaches: [usize; 4],
}

impl OrderedSealObservation {
    fn reach(&mut self, row: usize, kind: usize) {
        if row == self.row { self.reaches[kind] += 1; }
    }
}

macro_rules! ordered_seal_scalar_mismatch {
    ($name:ident, $scalar:ty, $kind:expr) => {
        fn $name(left: &[$scalar], right: &[$scalar], row: usize,
            observation: &mut OrderedSealObservation) -> bool
        {
            let left_len = left.len();
            let right_len = right.len();
            if left_len != right_len { return true; }
            let mut index = 0;
            // Equal lengths and index < left_len establish both index bounds.
            while index < left_len {
                observation.reach(row, $kind);
                if left[index] != right[index] { return true; }
                index += 1;
            }
            false
        }
    };
}

ordered_seal_scalar_mismatch!(ordered_seal_shape_mismatch, usize, 0);
ordered_seal_scalar_mismatch!(ordered_seal_digest_mismatch, u8, 1);

// Test-only metadata prefix, NOT an installed seal route or allocation/work
// quote. Caller must establish ordered key identity separately: equal counts
// alone do not license replacing get(key) with next(). No token tail here.
fn ordered_seal_metadata_candidate<'a>(state: &Collection, ids: &[u32], expected: usize,
    values: &mut impl Iterator<Item = &'a crate::replicated_decoder::program::SourceTensor>,
    observation: &mut OrderedSealObservation) -> Result<(), Error>
{
    if ids.len() != expected
        || state.cursor != state.shapes.len()
        || state.offset != 0
        || ids.iter().any(seal_vocabulary_predicate(&state.vocabulary))
    {
        return Err(Error::Binding);
    }
    if state.snapshots.len() != state.shapes.len() {
        return Err(Error::Binding);
    }
    for (row, ((_key, shape), snapshot)) in state.shapes.iter().zip(&state.snapshots).enumerate() {
        let words = shape.iter()
            .try_fold(1usize, |n, d| n.checked_mul(*d).ok_or(Error::Bounds))?;
        let tensor = values.next().ok_or(Error::Binding)?;
        if ordered_seal_shape_mismatch(&tensor.shape, shape, row, observation)
            || ordered_seal_digest_mismatch(&tensor.digest, &snapshot.encoded.digest(), row, observation)
            || { observation.reach(row, 2); snapshot.encoded.size() != words as u64 * 8 }
            || { observation.reach(row, 3); snapshot.raw.size() != words as u64 * 4 }
        {
            return Err(Error::Binding);
        }
    }
    Ok(())
}

#[test]
fn seal_metadata_ordered_borrowed_values_replacement_parity_witness() {
    use crate::replicated_decoder::program::SourceTensor;

    fn observed<'a>(state: &Collection, ids: &[u32], expected: usize,
        mut values: impl Iterator<Item = &'a SourceTensor>) -> (Result<(), Error>, usize)
    {
        let mut polls = 0;
        let result = ordered_seal_metadata_candidate(state, ids, expected, &mut std::iter::from_fn(|| {
            polls += 1; // Count None polls too, unlike Iterator::inspect.
            values.next()
        }), &mut OrderedSealObservation::default());
        (result, polls)
    }

    fn observed_row<'a>(state: &Collection, ids: &[u32], expected: usize,
        mut values: impl Iterator<Item = &'a SourceTensor>, row: usize)
        -> (Result<(), Error>, usize, [usize; 4])
    {
        let mut observation = OrderedSealObservation { row, ..Default::default() };
        let mut polls = 0;
        let result = ordered_seal_metadata_candidate(state, ids, expected, &mut std::iter::from_fn(|| {
            polls += 1;
            values.next()
        }), &mut observation);
        (result, polls, observation.reaches)
    }

    let (mut p, values) = fixture();
    collect(&mut p, &values); // Real append, including installed authentication.
    let compact = p.compact.as_deref_mut().unwrap();
    let Stage::Collecting(owner) = &mut compact.stage else { panic!("not collecting") };
    let expected = owner.manifest().rows;
    let ids: &[u32] = &[0, 1, 2, 0];
    assert_eq!(expected, ids.len());
    owner.phase(0, 0, 1, |state, records, original| {
        let n = state.shapes.len();
        assert!(n > 2);
        assert_eq!((state.cursor, state.offset, state.snapshots.len()), (n, 0, n));
        assert_eq!(records.tensors.len(), n);
        // Compare actual ordered keys, not cardinalities or metadata equality.
        assert!(state.shapes.iter().map(|(key, _)| key)
            .eq(records.tensors.keys()));
        let keys: Vec<_> = records.tensors.keys().cloned().collect();
        let ownership = || records.tensors.iter().map(|(key, tensor)| (
            key.as_ptr(), tensor as *const SourceTensor,
            tensor.public_q18.as_ref().map(|v| (v.as_ptr(), v.len(), v.capacity())),
        )).collect::<Vec<_>>();
        let before = ownership();
        let retained = state.snapshots.iter().map(|snapshot| (
            snapshot as *const Snapshot, snapshot.encoded.digest(),
            snapshot.encoded.size(), snapshot.raw.size(),
        )).collect::<Vec<_>>();
        // Fixture must distinguish order, even where shape extents coincide.
        assert!(records.tensors.values().zip(records.tensors.values().skip(1))
            .any(|(a, b)| a.shape == b.shape && a.digest != b.digest));
        assert_eq!(observed(state, ids, expected, records.tensors.values()), (Ok(()), n));
        for row in 0..n {
            assert_eq!(observed_row(state, ids, expected, records.tensors.values(), row),
                (Ok(()), n, [state.shapes[row].1.len(), 32, 1, 1]));
        }
        assert_eq!(observed(state, ids, expected, records.tensors.values().rev()).0,
            Err(Error::Binding));
        assert_eq!((state.tokens.len(), state.tokens.capacity()), (0, 0));
        assert_eq!(seal_feed_callback(&ids, &expected)(state, SourceRecords {
            tensors: &mut *records.tensors, norms: &mut *records.norms,
        }, original), Ok(()));
        assert_eq!(state.tokens.as_slice(), &[0i64, 1, 2, 0]);
        // Metadata candidate neither reserves nor copies tokens. Reset only
        // live callback's successful tail before comparing failure effects.
        state.tokens = Zeroizing::new(Vec::new());
        assert_eq!((state.tokens.len(), state.tokens.capacity()), (0, 0));

        // Real prefix guards all refuse before any value poll; later faults
        // coexist deliberately. Existing callback remains independent oracle.
        let cursor = state.cursor;
        let offset = state.offset;
        let vocabulary = state.vocabulary;
        for case in 0..5 {
            state.cursor = if case <= 1 { 0 } else { cursor };
            state.offset = if case <= 2 { 1 } else { offset };
            state.vocabulary = if case <= 3 { 0 } else { vocabulary };
            let want = if case == 0 { expected + 1 } else { expected };
            if case == 4 {
                state.shapes.push(state.shapes[0].clone());
                state.cursor += 1; // Reach snapshot-length guard, not cursor guard.
            }
            assert_eq!(observed(state, ids, want, records.tensors.values()),
                (Err(Error::Binding), 0));
            assert_eq!(seal_feed_callback(&ids, &want)(state, SourceRecords {
                tensors: &mut *records.tensors, norms: &mut *records.norms,
            }, original), Err(Error::Binding));
            assert_eq!((state.tokens.len(), state.tokens.capacity()), (0, 0));
            if case == 4 { state.shapes.pop(); }
        }
        state.cursor = cursor;
        state.offset = offset;
        state.vocabulary = vocabulary;

        let key = keys[1].clone();
        let digest = records.tensors[&key].digest;
        records.tensors.get_mut(&key).unwrap().digest[31] ^= 1;
        // Row 0 is valid. On row 1 both malformed shape product and record
        // mismatch exist. Bounds must precede polling that row (zip(values)
        // would poll twice); moving validation before product would yield Binding.
        let shape = std::mem::replace(&mut state.shapes[1].1, vec![usize::MAX, 2]);
        assert_eq!(observed(state, ids, expected, records.tensors.values()),
            (Err(Error::Bounds), 1));
        assert_eq!(seal_feed_callback(&ids, &expected)(state, SourceRecords {
            tensors: &mut *records.tensors, norms: &mut *records.norms,
        }, original), Err(Error::Bounds));
        assert_eq!((state.tokens.len(), state.tokens.capacity()), (0, 0));
        state.shapes[1].1 = shape;
        assert_eq!(observed_row(state, ids, expected, records.tensors.values(), 1),
            (Err(Error::Binding), 2, [state.shapes[1].1.len(), 32, 0, 0]));
        assert_eq!(observed_row(state, ids, expected, records.tensors.values(), 0),
            (Err(Error::Binding), 2, [state.shapes[0].1.len(), 32, 1, 1]));
        assert_eq!(observed_row(state, ids, expected, records.tensors.values(), 2),
            (Err(Error::Binding), 2, [0; 4]));
        assert_eq!(seal_feed_callback(&ids, &expected)(state, SourceRecords {
            tensors: &mut *records.tensors, norms: &mut *records.norms,
        }, original), Err(Error::Binding));
        records.tensors.get_mut(&key).unwrap().digest = digest;
        assert_eq!((state.tokens.len(), state.tokens.capacity()), (0, 0));

        // Rank mismatch refuses before comparing any dimension or digest pair.
        // Change only the record shape so the collection product remains valid.
        let shape = records.tensors[&key].shape.clone();
        records.tensors.get_mut(&key).unwrap().shape.push(1);
        assert_eq!(observed_row(state, ids, expected, records.tensors.values(), 1),
            (Err(Error::Binding), 2, [0; 4]));
        assert_eq!(seal_feed_callback(&ids, &expected)(state, SourceRecords {
            tensors: &mut *records.tensors, norms: &mut *records.norms,
        }, original), Err(Error::Binding));
        assert_eq!((state.tokens.len(), state.tokens.capacity()), (0, 0));
        records.tensors.get_mut(&key).unwrap().shape = shape;

        // Equal ranks still compare through the last differing dimension.
        let rank = records.tensors[&key].shape.len();
        assert!(rank > 0);
        records.tensors.get_mut(&key).unwrap().shape[rank - 1] ^= 1;
        assert_eq!(observed_row(state, ids, expected, records.tensors.values(), 1),
            (Err(Error::Binding), 2, [rank, 0, 0, 0]));
        assert_eq!(seal_feed_callback(&ids, &expected)(state, SourceRecords {
            tensors: &mut *records.tensors, norms: &mut *records.norms,
        }, original), Err(Error::Binding));
        assert_eq!((state.tokens.len(), state.tokens.capacity()), (0, 0));
        records.tensors.get_mut(&key).unwrap().shape[rank - 1] ^= 1;
        // These deliberately corrupted fixtures distinguish first errors; not
        // generic promises about all malformed collections or authenticated input.
        assert_eq!(observed(state, ids, expected, records.tensors.values().take(1)),
            (Err(Error::Binding), 2)); // Exactly one reached missing-value poll.

        // Same-cardinality off-route replacement: borrow descriptors only, no
        // SourceTensor/public payload/snapshot/key ownership leaves real owners.
        let mut off_route: BTreeMap<&str, &SourceTensor> = records.tensors.iter()
            .map(|(key, tensor)| (key.as_str(), tensor)).collect();
        let last = keys.last().unwrap().as_str();
        let wrong = "\u{10ffff}off-route";
        assert!(wrong > last);
        let tensor = off_route.remove(last).unwrap();
        assert!(off_route.insert(wrong, tensor).is_none());
        assert_eq!(off_route.len(), n);
        // Legacy get(last) would fail, although ordered values remain identical.
        assert!(off_route.get(last).is_none());
        assert_eq!(observed(state, ids, expected, off_route.values().copied()), (Ok(()), n));
        assert!(records.tensors.contains_key(last));
        assert!(!records.tensors.contains_key(wrong));
        assert_eq!(records.tensors.keys().collect::<Vec<_>>(), keys.iter().collect::<Vec<_>>());
        assert_eq!(records.tensors.iter().map(|(key, tensor)| (
            key.as_ptr(), tensor as *const SourceTensor,
            tensor.public_q18.as_ref().map(|v| (v.as_ptr(), v.len(), v.capacity())),
        )).collect::<Vec<_>>(), before);
        assert_eq!(state.snapshots.iter().map(|snapshot| (
            snapshot as *const Snapshot, snapshot.encoded.digest(),
            snapshot.encoded.size(), snapshot.raw.size(),
        )).collect::<Vec<_>>(), retained);
        assert_eq!(observed(state, ids, expected, records.tensors.values()), (Ok(()), n));
        assert_eq!((state.tokens.len(), state.tokens.capacity()), (0, 0));
        Ok(())
    }).unwrap();
}

#[test]
fn seal_fixed_caller_pins_typed_endpoints_and_ingress_apply_order() {
    // Type/lexical pins, not numeric layout comparisons: &Manifest can have
    // the same extent as &OriginalSourcePlan; neither is interchangeable.
    let tokens = |s: &str| s.lines().map(|line| line.split("//").next().unwrap())
        .flat_map(str::chars).filter(|c| !c.is_whitespace()).collect::<String>();
    let quote = tokens(include_str!("compact_publisher_append_quote.rs"));
    for exact in [
        "bounded_plain_row::<(&&[u32], &usize), F>(SealConstruct, 1, 0, 1)?",
        "bounded_item_row::<D, (&mut SourceCollector<Collection>, usize, usize, u64, F), ()>(phase, SealPhaseDispatch, 1, 0, 1)?",
        "bounded_plain_row::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), ()>(SealConsume, 1, 0, 1)?",
        "let apply = seal_feed_callback(ids, expected); seal_fixed_rows(&apply, &SourceCollector::<Collection>::phase::<()>, exit)",
    ] {
        assert!(quote.contains(&tokens(exact)), "missing exact typed endpoint: {exact}");
    }
    let ingress = include_str!("../source_entry_ingress.rs");
    let phase = ingress.split_once("impl<T> SourceCollector<T> {").unwrap().1
        .split_once("fn phase<U>(").unwrap().1.split_once("pub(in crate::replicated_decoder) fn finish").unwrap().0;
    assert!(tokens(phase).contains(&tokens(r#"
        let result = apply(
            attempt.owner.payload.as_mut().ok_or(Error::Retired)?,
            SourceRecords {
                tensors: &mut attempt.owner.header.manifest.tensors,
                norms: &mut attempt.owner.header.manifest.norms,
            },
            &attempt.owner.header.original,
        );
    "#)));
}

#[test]
fn seal_fixed_caller_four_exits_have_independent_rows_and_ignore_backing() {
    use append_quote::{seal_fixed_caller_quote, seal_fixed_caller_row_profile, BoundedEnvelope, SealScalarExit::*};
    use crate::original_source::OriginalSourcePlan;
    use std::mem::{align_of, align_of_val, size_of_val};
    type C = SourceCollector<Collection>;
    type Shapes = Vec<(String, Vec<usize>)>;
    type SealResult = Result<(), Error>;

    fn oracle<F>(apply: &F) -> [(usize, usize, usize, usize); 10] {
        let f = size_of_val(apply);
        assert_eq!(f, size_of::<(&&[u32], &usize)>());
        assert_eq!(align_of_val(apply), align_of::<(&&[u32], &usize)>());
        let compare = 4 * size_of::<usize>() + 2 * size_of::<bool>();
        [
            (1, 0, 1, 2 * size_of::<(&&[u32], &usize)>() + 2 * f),
            (1, 0, 1, 2 * size_of::<(&mut C, usize, usize, u64, F)>()),
            (0, 0, 1, f),
            (1, 0, 1, 2 * f + 2 * size_of::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan)>()),
            (1, 0, 1, 2 * size_of::<&[u32]>() + 2 * size_of::<usize>()),
            (0, 2, 1, compare),
            (1, 0, 1, 2 * size_of::<&Shapes>() + 2 * size_of::<usize>()),
            (0, 2, 1, compare),
            (0, 2, 1, compare),
            (0, 1, 1, size_of::<Error>() + 2 * size_of::<SealResult>()),
        ]
    }

    for (case, (exit, reached)) in [
        (IdsLenMismatch, &[0, 1, 2, 3, 4, 5, 9][..]),
        (CursorMismatch, &[0, 1, 2, 3, 4, 5, 6, 7, 9][..]),
        (OffsetNonzero, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9][..]),
        (BeforeIdsIter, &[0, 1, 2, 3, 4, 5, 6, 7, 8][..]),
    ].into_iter().enumerate() {
        let mut baseline = None;
        for n in [1, 9, 33] {
            let ids_backing = vec![u32::MAX; n * 4];
            let ids = &ids_backing[..n];
            let shapes: Shapes = (0..n).map(|_| ("s".repeat(n), vec![n; n])).collect();
            // All later predicates would refuse too: assert earliest one wins.
            let expected = if case == 0 { n + 1 } else { n };
            let cursor = if case < 2 { 0 } else { shapes.len() };
            let offset = if case < 3 { n } else { 0 };
            let observed_exit = match (ids.len() == expected, cursor == shapes.len(), offset == 0) {
                (false, _, _) => IdsLenMismatch,
                (true, false, _) => CursorMismatch,
                (true, true, false) => OffsetNonzero,
                (true, true, true) => BeforeIdsIter,
            };
            assert_eq!(observed_exit, exit);
            let apply = seal_feed_callback(&ids, &expected);
            let expected_rows = oracle(&apply);
            let rows = seal_fixed_caller_row_profile(&ids, &expected, observed_exit).unwrap();
            let mut work = 0;
            let mut inline_bytes = 0;
            for (i, (calls, controls, reps, bytes)) in expected_rows.into_iter().enumerate() {
                if reached.contains(&i) {
                    assert_eq!(rows[i], (calls, controls, reps, bytes), "{exit:?} row {i}");
                    inline_bytes += bytes;
                    work += match i {
                        0 | 1 | 3 | 4 | 6 => 1 + 4 * bytes,
                        2 => 2 * bytes,
                        5 | 7 | 8 => 2 + 6 * bytes,
                        9 => 1 + 4 * bytes,
                        _ => unreachable!(),
                    };
                } else {
                    assert_eq!(rows[i], (calls, controls, 0, 0), "{exit:?} row {i}");
                }
            }
            let quoted = seal_fixed_caller_quote(&ids, &expected, observed_exit).unwrap();
            assert_eq!(quoted, BoundedEnvelope { work: work as u64, inline_bytes });
            assert_eq!(quoted, *baseline.get_or_insert(quoted));
        }
    }
}

#[test]
fn seal_vocabulary_prefix_pins_real_items_guard_and_invocation_endpoints() {
    let tokens = |s: &str| s.lines().map(|line| line.split("//").next().unwrap())
        .flat_map(str::chars).filter(|c| !c.is_whitespace()).collect::<String>();
    let source = tokens(include_str!("compact_publisher.rs"));
    assert_eq!(source.matches(&tokens(r#"
        fn seal_vocabulary_any<'a, P>(iter: &mut std::slice::Iter<'a, u32>, mut predicate: P) -> bool
        where P: FnMut(&'a u32) -> bool,
        {
            while let Some(id) = iter.next() {
                if predicate(id) {
                    return true;
                }
            }
            false
        }
    "#)).count(), 1);
    assert!(source.contains(&tokens(r#"
        if ids.len() != *expected
            || state.cursor != state.shapes.len()
            || state.offset != 0
            || seal_vocabulary_any(&mut ids.iter(), seal_vocabulary_predicate(&state.vocabulary))
        { return Err(Error::Binding); }
        if state.snapshots.len() != state.shapes.len()
    "#)));
    let quote = tokens(include_str!("compact_publisher_append_quote.rs"));
    for exact in [
        "F: FnOnce(&'v usize) -> P, P: FnMut(&u32) -> bool",
        "bounded_item_row::<_, (&[u32],), std::slice::Iter<'_, u32>>(&<[u32]>::iter, SealIdsIter, 1, 0, 1)?",
        "bounded_item_row::<F, (&usize,), P>(factory, SealPredicateFactory, 1, 0, 1)?",
        "bounded_item_row::<_, (&mut std::slice::Iter<'_, u32>, P), bool>(&seal_vocabulary_any::<P>, SealAny, 1, 0, 1)?",
        "bounded_plain_row::<(&u32,), bool>(SealPredicateInvoke, 1, 0, k)?",
        "rows[3].bytes = plus(rows[3].bytes, times(2, size_of::<&mut P>())?)?;",
        "let predicate = seal_vocabulary_predicate(vocabulary);",
        "seal_vocabulary_rows(&seal_vocabulary_predicate, &predicate, ids.len(), exit)?",
        "seal_fixed_caller_rows(ids, expected, SealScalarExit::BeforeIdsIter)?",
        "reduce_bounded_rows(seal_vocabulary_caller_rows(ids, expected, vocabulary, exit)?)",
    ] {
        assert!(quote.contains(&tokens(exact)), "missing real endpoint: {exact}");
    }
    // Production must not evaluate this disconnected quote or turn it into a
    // payer. Count only production file, not the tests or quote definition.
    assert!(!source.contains("seal_vocabulary_caller_quote"));
}

#[test]
fn seal_vocabulary_prefix_independent_rows_sums_layout_and_real_any_order() {
    use append_quote::{seal_vocabulary_caller_quote, seal_vocabulary_caller_row_profile,
        BoundedEnvelope, SealVocabularyExit, SealVocabularyExit::*};
    use crate::original_source::OriginalSourcePlan;
    use std::mem::{align_of, align_of_val, size_of_val};
    type Row = (usize, usize, usize, usize);
    type C = SourceCollector<Collection>;
    type Shapes = Vec<(String, Vec<usize>)>;

    fn oracle<F, P>(apply: &F, predicate: &P, k: usize, hit: bool) -> [Row; 20] {
        let f = size_of_val(apply);
        let p = size_of_val(predicate);
        assert_eq!(f, size_of::<(&&[u32], &usize)>());
        assert_eq!(align_of_val(apply), align_of::<(&&[u32], &usize)>());
        assert_eq!(p, size_of::<&usize>());
        assert_eq!(align_of_val(predicate), align_of::<&usize>());
        let compare = 4 * size_of::<usize>() + 2 * size_of::<bool>();
        let active = |bytes| if k == 0 { 0 } else { bytes };
        [
            (1, 0, 1, 2 * size_of::<(&&[u32], &usize)>() + 2 * f),
            (1, 0, 1, 2 * size_of::<(&mut C, usize, usize, u64, F)>()),
            (0, 0, 1, f),
            (1, 0, 1, 2 * f + 2 * size_of::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan)>()),
            (1, 0, 1, 2 * size_of::<&[u32]>() + 2 * size_of::<usize>()),
            (0, 2, 1, compare),
            (1, 0, 1, 2 * size_of::<&Shapes>() + 2 * size_of::<usize>()),
            (0, 2, 1, compare),
            (0, 2, 1, compare),
            (0, 1, 0, 0), // Earlier scalar Binding unreachable.
            (1, 0, 1, 2 * size_of::<(&[u32],)>() + 2 * size_of::<std::slice::Iter<'_, u32>>()),
            (1, 0, 1, 2 * size_of::<(&usize,)>() + 2 * p),
            (1, 0, 1, 2 * size_of::<(&mut std::slice::Iter<'_, u32>, P)>() + 2 * size_of::<bool>()),
            (1, 0, k, active(2 * size_of::<(&u32,)>() + 2 * size_of::<bool>() + 2 * size_of::<&mut P>())),
            (0, 1, k, active(2 * size_of::<(&u32,)>() + 2 * size_of::<u32>())),
            (0, 1, k, active(2 * size_of::<(u32,)>() + 2 * size_of::<usize>())),
            (0, 1, k, active(2 * size_of::<(&usize,)>() + 2 * size_of::<usize>())),
            (0, 1, k, active(compare)),
            (0, 1, 1, 2 * size_of::<(bool,)>()),
            (0, 1, usize::from(hit), if hit { size_of::<Error>() + 2 * size_of::<Result<(), Error>>() } else { 0 }),
        ]
    }

    // Expected exits/counts literal, never inferred by another predicate scan.
    let cases: &[(&str, &[u32], usize, SealVocabularyExit, usize)] = &[
        ("empty", &[], 0, Exhausted, 0),
        ("all", &[0, 1, 2], 3, Exhausted, 3),
        ("first", &[9, 0, 1], 3, FirstInvalid(0), 1),
        ("middle", &[0, 9, 1], 3, FirstInvalid(1), 2),
        ("last", &[0, 1, 9], 3, FirstInvalid(2), 3),
        ("equal", &[0, 3, 1], 3, FirstInvalid(1), 2),
        ("two hits", &[0, 3, 9], 3, FirstInvalid(1), 2),
        ("zero threshold", &[0, 1], 0, FirstInvalid(0), 1),
        ("full u32", &[u32::MAX], u32::MAX as usize, FirstInvalid(0), 1),
    ];
    for &(name, values, vocabulary, exit, k) in cases {
        let hit = matches!(exit, FirstInvalid(_));
        let mut baseline = None;
        for extra in [0, 7, 63] {
            let mut backing = Vec::with_capacity(values.len() + extra + 1);
            backing.extend_from_slice(values);
            // Unseen backing tail deliberately invalid, even for empty/all-valid.
            backing.extend(std::iter::repeat(u32::MAX).take(extra));
            let ids = &backing[..values.len()];
            let expected = ids.len();
            let apply = seal_feed_callback(&ids, &expected);
            let predicate = seal_vocabulary_predicate(&vocabulary);
            let expected_rows = oracle(&apply, &predicate, k, hit);
            let rows = seal_vocabulary_caller_row_profile(&ids, &expected, &vocabulary, exit).unwrap();
            assert_eq!(rows, expected_rows, "{name}, capacity/tail {extra}");
            let mut work = 0u64;
            let mut inline_bytes = 0;
            for (i, &(_, _, reps, bytes)) in expected_rows.iter().enumerate() {
                let per = match i {
                    0 | 1 | 3 | 4 | 6 | 10 | 11 | 12 | 13 => 1 + 4 * bytes,
                    2 => 2 * bytes,
                    5 | 7 | 8 => 2 + 6 * bytes,
                    9 | 14..=19 => 1 + 4 * bytes,
                    _ => unreachable!(),
                };
                work += reps as u64 * per as u64;
                inline_bytes += bytes;
                if reps == 0 { assert_eq!(bytes, 0, "unreachable row {i}"); }
            }
            let quoted = seal_vocabulary_caller_quote(&ids, &expected, &vocabulary, exit).unwrap();
            assert_eq!(quoted, BoundedEnvelope { work, inline_bytes }, "{name}");
            assert_eq!(quoted, *baseline.get_or_insert(quoted), "capacity/tail credit");

            // Invoke actual std item with actual P. Its remaining iterator pins
            // first-hit invocation order, including equality and two-hit cases.
            let mut iter = ids.iter();
            assert_eq!(iter.any(predicate), hit, "{name}");
            assert_eq!(iter.as_slice(), &ids[k..], "{name}: visited prefix");
            assert_eq!(size_of_val(&seal_vocabulary_predicate), 0);
        }
    }
    // In-slice tails also remain unvisited: changing their length or contents
    // cannot alter the reached quote after the same first invalid index.
    for (prefix, i) in [(&[3][..], 0), (&[0, 3][..], 1)] {
        let mut baseline = None;
        for tail_len in [0, 1, 29] {
            for tail_value in [0, u32::MAX] {
                let mut backing = prefix.to_vec();
                backing.extend(std::iter::repeat(tail_value).take(tail_len));
                let ids = backing.as_slice();
                let quoted = seal_vocabulary_caller_quote(&ids, &ids.len(), &3, FirstInvalid(i)).unwrap();
                assert_eq!(quoted, *baseline.get_or_insert(quoted), "unreached in-slice tail");
                let mut iter = ids.iter();
                assert!(iter.any(seal_vocabulary_predicate(&3)));
                assert_eq!(iter.as_slice(), &ids[i + 1..]);
            }
        }
    }
}

#[test]
fn seal_vocabulary_prefix_rejects_impossible_claims_and_checked_overflow() {
    use append_quote::{seal_vocabulary_caller_quote, seal_vocabulary_length_probe,
        AppendQuoteError, SealVocabularyExit::*};
    let empty: &[u32] = &[];
    assert!(matches!(seal_vocabulary_caller_quote(&empty, &0, &0, FirstInvalid(0)),
        Err(AppendQuoteError::Inconsistent(_))));
    for (len, index) in [(0, 0), (3, 3), (3, usize::MAX), (usize::MAX, usize::MAX)] {
        assert!(matches!(seal_vocabulary_length_probe(len, FirstInvalid(index)),
            Err(AppendQuoteError::Inconsistent(_))), "len {len}, index {index}");
    }
    // Checked k=i+1 is representable here; checked row reduction must still
    // refuse its huge products/sum. No overflow wraps into a cheap quote.
    if usize::BITS == 64 {
        for exit in [Exhausted, FirstInvalid(usize::MAX - 1)] {
            assert_eq!(seal_vocabulary_length_probe(usize::MAX, exit), Err(AppendQuoteError::Bounds));
        }
    }
    // Arithmetic quotes deliberately do not verify facts or rescan ids.
    let ids: &[u32] = &[0, 0, 0];
    assert!(seal_vocabulary_caller_quote(&ids, &3, &9, FirstInvalid(1)).is_ok());
}

#[test]
fn seal_snapshot_lengths_pins_disjoint_typed_cut_and_real_statement_order() {
    let tokens = |s: &str| s.lines().map(|line| line.split("//").next().unwrap())
        .flat_map(str::chars).filter(|c| !c.is_whitespace()).collect::<String>();
    let source = tokens(include_str!("compact_publisher.rs"));
    assert!(source.contains(&tokens(r#"
        if ids.len() != *expected
            || state.cursor != state.shapes.len()
            || state.offset != 0
            || seal_vocabulary_any(&mut ids.iter(), seal_vocabulary_predicate(&state.vocabulary))
        { return Err(Error::Binding); }
        if state.snapshots.len() != state.shapes.len() {
            return Err(Error::Binding);
        }
        for ((key, shape), snapshot) in state.shapes.iter().zip(&state.snapshots) {
    "#)));
    let quote = tokens(include_str!("compact_publisher_append_quote.rs"));
    let cut = quote.split_once("fnseal_snapshot_lengths_rows(").unwrap().1
        .split_once("pub(super)fnseal_snapshot_lengths_quote(").unwrap().0;
    for exact in [
        "bounded_plain_row::<(&Vec<Snapshot>,), usize>(SealSnapshotsLen, 1, 0, usize::from(reached))?",
        "bounded_plain_row::<(&Vec<(String, Vec<usize>)>,), usize>(SealSnapshotShapesLen, 1, 0, usize::from(reached))?",
        "bounded_plain_row::<(usize, usize), bool>(SealSnapshotLengthsMismatch, 0, 2, usize::from(reached))?",
        "bytes: plus(size_of::<Error>(), times(2, size_of::<R<()>>())?)?",
    ] {
        assert!(cut.contains(&tokens(exact)), "missing typed length endpoint: {exact}");
    }
    for forbidden in ["seal_fixed_caller_rows", "seal_vocabulary_caller_rows", ".zip(",
        "seal_feed_callback", "SourceCollector", "bounded_checked_row"] {
        assert!(!cut.contains(forbidden), "disjoint cut includes {forbidden}");
    }
    assert!(!source.contains("seal_snapshot_lengths_quote"));
    assert!(!source.contains("seal_snapshot_lengths_rows"));
}

#[test]
fn seal_snapshot_lengths_independent_scalar_rows_and_short_circuit_order() {
    use append_quote::{seal_snapshot_lengths_quote, seal_snapshot_lengths_row_profile,
        BoundedEnvelope, SealSnapshotLengthsExit, SealSnapshotLengthsExit::*};
    type Row = (usize, usize, usize, usize);
    type Shapes = Vec<(String, Vec<usize>)>;
    // Independent scalar endpoint equations. No preceding quote is used as an
    // oracle, and these local rows claim no funding for reaching this statement.
    let expected_rows = |reached: bool, binding: bool| -> [Row; 4] {
        let active = |bytes| if reached { bytes } else { 0 };
        [
            (1, 0, usize::from(reached), active(2 * size_of::<(&Vec<Snapshot>,)>() + 2 * size_of::<usize>())),
            (1, 0, usize::from(reached), active(2 * size_of::<(&Shapes,)>() + 2 * size_of::<usize>())),
            (0, 2, usize::from(reached), active(4 * size_of::<usize>() + 2 * size_of::<bool>())),
            (0, 1, usize::from(binding), if binding { size_of::<Error>() + 2 * size_of::<Result<(), Error>>() } else { 0 }),
        ]
    };
    // Literal expected exits: earlier rows intentionally also have later
    // failures. Real statement order is pinned by the neighboring lexical test.
    let cases: &[(&[u32], usize, usize, usize, usize, usize, usize, SealSnapshotLengthsExit)] = &[
        (&[9, 0], 1, 0, 1, 1, 3, 2, IdsLenMismatch),
        (&[9, 0], 2, 0, 1, 1, 3, 2, CursorMismatch),
        (&[9, 0], 2, 1, 1, 1, 3, 2, OffsetNonzero),
        (&[9, 0], 2, 1, 1, 0, 3, 2, VocabularyInvalid),
        (&[0, 3, 9], 3, 1, 1, 0, 3, 2, VocabularyInvalid),
        (&[0, 1, 3], 3, 1, 1, 0, 3, 2, VocabularyInvalid),
        (&[], 0, 0, 0, 0, 0, 0, BeforeShapeZip),
        (&[], 0, 0, 0, 0, 0, 1, LengthMismatch),
        (&[0, 1], 2, 2, 2, 0, 3, 1, LengthMismatch),
        (&[0, 1], 2, 1, 1, 0, 3, 2, LengthMismatch),
        (&[0, 1], 2, 2, 2, 0, 3, 2, BeforeShapeZip),
    ];
    for &(ids, expected, cursor, shapes, offset, vocabulary, snapshots, exit) in cases {
        let mut length_receivers = 0;
        let observed = if ids.len() != expected { IdsLenMismatch }
            else if cursor != shapes { CursorMismatch }
            else if offset != 0 { OffsetNonzero }
            else if ids.iter().any(seal_vocabulary_predicate(&vocabulary)) { VocabularyInvalid }
            else {
                length_receivers += 2;
                if snapshots != shapes { LengthMismatch } else { BeforeShapeZip }
            };
        assert_eq!(observed, exit);
        let reached = matches!(exit, LengthMismatch | BeforeShapeZip);
        assert_eq!(length_receivers, if reached { 2 } else { 0 });
        let rows = expected_rows(reached, exit == LengthMismatch);
        assert_eq!(seal_snapshot_lengths_row_profile(snapshots, shapes, exit).unwrap(), rows);
        let mut work = 0u64;
        let mut inline_bytes = 0;
        for (i, &(_, _, reps, bytes)) in rows.iter().enumerate() {
            let per = if i == 2 { 2 + 6 * bytes } else { 1 + 4 * bytes };
            work += (reps * per) as u64;
            inline_bytes += bytes;
        }
        assert_eq!(seal_snapshot_lengths_quote(snapshots, shapes, exit).unwrap(),
            BoundedEnvelope { work, inline_bytes });
        if !reached { assert_eq!((work, inline_bytes), (0, 0)); }
        if exit == BeforeShapeZip { assert_eq!(rows[3], (0, 1, 0, 0)); }
    }
}

#[test]
fn seal_snapshot_lengths_refuses_inconsistent_claims_without_state_authority() {
    use append_quote::{seal_snapshot_lengths_quote, seal_snapshot_lengths_row_profile,
        AppendQuoteError, BoundedEnvelope, SealSnapshotLengthsExit::*};
    for (snapshots, shapes, exit) in [
        (0, 0, LengthMismatch), (7, 7, LengthMismatch),
        (usize::MAX, usize::MAX, LengthMismatch),
        (0, 1, BeforeShapeZip), (1, 0, BeforeShapeZip),
        (usize::MAX, 0, BeforeShapeZip),
    ] {
        assert!(matches!(seal_snapshot_lengths_quote(snapshots, shapes, exit),
            Err(AppendQuoteError::Inconsistent(_))));
        assert!(matches!(seal_snapshot_lengths_row_profile(snapshots, shapes, exit),
            Err(AppendQuoteError::Inconsistent(_))));
    }
    // Lengths are scalar claims, not allocation sizes, iteration counts, or
    // authenticated Collection observations. No multiplication by either len.
    assert_eq!(seal_snapshot_lengths_quote(usize::MAX, usize::MAX, BeforeShapeZip),
        seal_snapshot_lengths_quote(0, 0, BeforeShapeZip));
    assert_eq!(seal_snapshot_lengths_quote(usize::MAX, 0, LengthMismatch),
        seal_snapshot_lengths_quote(0, 1, LengthMismatch));
    for exit in [IdsLenMismatch, CursorMismatch, OffsetNonzero, VocabularyInvalid] {
        for (snapshots, shapes) in [(0, 0), (0, usize::MAX), (usize::MAX, 0)] {
            assert_eq!(seal_snapshot_lengths_quote(snapshots, shapes, exit),
                Ok(BoundedEnvelope { work: 0, inline_bytes: 0 }));
        }
    }
}

thread_local! {
    // Armed only by the witness; no retained field in the publisher or collection.
    static CONSTRUCTOR_NAMES: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

pub(super) fn observe_constructor_names(names: usize) {
    CONSTRUCTOR_NAMES.with(|slot| {
        if slot.get().is_some() {
            slot.set(Some(names));
        }
    });
}

fn seal_metadata_upper_bound<'a>(
    graph: &pllm_models::DecoderGraph,
    shapes: impl ExactSizeIterator<Item = (&'a String, &'a Vec<usize>)>,
    gamma: &std::collections::BTreeSet<&str>,
    // Constructor names, exact shape count, key bytes, dimensions, unique gammas.
    expected: (usize, usize, usize, usize, usize),
    // Proposed attribute-only subtotal and its logical byte-pair slack at m = N.
    expected_attr_bound: (usize, usize),
) {
    use std::collections::BTreeSet;

    // Independent census of the real plan. Count every attribute occurrence
    // before deduplication; String::len counts bytes, not Unicode scalars.
    // These generated Qwen keys/IDs are canonical ASCII; no plan is rewritten.
    let id_bytes: usize = graph.operations.iter().map(|op| op.id.len()).sum();
    let attributes = |attribute: &'static str| {
        graph.operations.iter().filter_map(move |op| {
            op.attributes.get(attribute).and_then(|value| value.as_str())
        })
    };
    let weight_bytes: usize = attributes("weight").map(str::len).sum();
    let bias_bytes: usize = attributes("bias").map(str::len).sum();
    let attr_bytes = weight_bytes + bias_bytes;
    let names = id_bytes + attr_bytes;
    let mut occurrences = BTreeMap::<&str, usize>::new();
    for key in attributes("weight").chain(attributes("bias")) {
        *occurrences.entry(key).or_default() += 1;
    }
    let biases: BTreeSet<_> = attributes("bias").collect();
    assert!(!biases.is_empty(), "fixture must exercise bias keys");
    let norm_weights: BTreeSet<_> = graph.operations.iter()
        .filter(|op| op.operator == pllm_models::ModelOperator::RmsNorm)
        .map(|op| op.attributes["weight"].as_str().unwrap()).collect();
    assert_eq!(gamma, &norm_weights);

    let n = shapes.len();
    let (mut k, mut d, mut logical_pairs) = (0usize, 0usize, 0usize);
    let mut duplicate_bytes = 0usize;
    // Assert exact unique ordered inventory, not just a matching byte total.
    assert_eq!(n, occurrences.len());
    for ((key, shape), (expected_key, count)) in shapes.zip(occurrences) {
        assert_eq!(key.as_str(), expected_key);
        assert!((1..=2).contains(&shape.len()));
        if gamma.contains(key.as_str()) || biases.contains(key.as_str()) {
            assert_eq!(shape.len(), 1, "{key}");
        }
        k += key.len();
        d += shape.len();
        duplicate_bytes += (count - 1) * key.len();
        logical_pairs += n * key.len(); // m = N for the matching-set example below.
    }
    let g = gamma.len();
    assert_eq!((names, n, k, d, g), expected);
    assert!(k <= attr_bytes && attr_bytes <= names);
    assert_eq!(attr_bytes - k, duplicate_bytes);
    assert!(d <= 2 * n - g && 2 * n - g <= 2 * n);

    // Seal's zip performs one tensor map lookup per reached shape. With at
    // most m occupied entries compared per lookup and k_i bytes in its query,
    // sum(m*k_i) = m*K <= m*attr_bytes <= m*names (or less on refusal).
    // Logical byte-pair bound only: not actual comparisons, physical work,
    // or a seal grant.
    // Illustrate with m = N for a complete matching record set.
    assert_eq!(logical_pairs, n * k);
    let slack_pairs = n * attr_bytes - logical_pairs;
    assert_eq!(slack_pairs, n * duplicate_bytes);
    assert_eq!((attr_bytes, slack_pairs), expected_attr_bound);
}

#[test]
fn seal_metadata_bound_from_real_compact_constructor() {
    CONSTRUCTOR_NAMES.with(|slot| assert_eq!(slot.replace(Some(0)), None));
    let (mut publisher, values) = fixture();
    let names = CONSTRUCTOR_NAMES.with(|slot| slot.take().expect("constructor names not observed"));
    assert_eq!(names, 1_075);
    // Reach genuine seal input without executing seal or making a grant.
    collect(&mut publisher, &values);
    let compact = publisher.compact.as_deref().unwrap();
    let Stage::Collecting(owner) = &compact.stage else { panic!("not collecting") };
    let state = owner.payload().unwrap();
    let (original, _) = owner.seal_census_parts_for_test();
    assert_eq!((state.cursor, state.offset, state.snapshots.len()),
        (state.shapes.len(), 0, state.shapes.len()));
    seal_metadata_upper_bound(
        &original.plan().prefill,
        state.shapes.iter().map(|(key, shape)| (key, shape)),
        &state.gamma_keys.iter().map(String::as_str).collect(),
        (names, 15, 502, 24, 3),
        (502, 0), // Untied: lm_head.weight is distinct from the embedding key.
    );
}

#[test]
fn pinned_qwen_metadata_inventory_and_legacy_negative_screen() {
    use pllm_models::ModelOperator as Op;
    use std::collections::BTreeSet;

    // Metadata only: genuine generated 4+2 plan, no publisher/root, source
    // values, snapshots, scans or model files. This is neither a replacement
    // quote nor evidence of fit, authentication, admission or prepaid funding.
    let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
    let plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
    let graph = &plan.prefill;
    let (shapes, vocabulary) = program::source_shapes_from_plan(&plan, WeightMode::Public).unwrap();
    let requests = source_norms::requests(graph).unwrap();
    // lower_graph emits 28 operations/layer plus six outer operations; each
    // layer references seven matrices, three Q/K/V biases and two RMS gammas.
    assert_eq!(graph.operations.len(), 24 * 28 + 6);
    assert_eq!(vocabulary, 151_936);
    let mut occurrences = BTreeMap::<&str, usize>::new();
    let mut width = 1u64;
    for op in &graph.operations {
        width = width.max(*op.output_shape.last().unwrap());
        for attribute in ["weight", "bias"] {
            if let Some(key) = op.attributes.get(attribute).and_then(|v| v.as_str()) {
                *occurrences.entry(key).or_default() += 1;
            }
        }
    }
    let records = occurrences.values().sum::<usize>();
    assert_eq!(records, 24 * (7 + 3 + 2) + 3);
    assert_eq!(shapes.len(), 290);
    assert_eq!(occurrences.len(), shapes.len());
    assert!(occurrences.keys().all(|key| shapes.contains_key(*key)));
    // Exactly one alias: lookup and readout share the same source descriptor.
    assert_eq!(occurrences["model.embed_tokens.weight"], 2);
    assert!(occurrences.iter().all(|(key, n)|
        *n == if *key == "model.embed_tokens.weight" { 2 } else { 1 }));
    for operator in [Op::TokenLookup, Op::OutputHead] {
        let op = graph.operations.iter().find(|op| op.operator == operator).unwrap();
        assert_eq!(op.attributes["weight"].as_str(), Some("model.embed_tokens.weight"));
    }
    assert_eq!(shapes["model.embed_tokens.weight"], [151_936, 896]);
    assert!(!shapes.contains_key("lm_head.weight"));

    // Gamma lanes and Q/K certificate blocks are disjoint semantic inventories,
    // not records*vocabulary. Count eventual numeric payload only, not owners,
    // key/rank backing, tree nodes, request maps, scratch or overlap/clones.
    let gamma: BTreeSet<&str> = graph.operations.iter()
        .filter(|op| op.operator == Op::RmsNorm)
        .map(|op| op.attributes["weight"].as_str().unwrap()).collect();
    assert_eq!(gamma.len(), 24 * 2 + 1);
    // Projection only: the large fixture does not install a Collection.
    seal_metadata_upper_bound(
        graph, shapes.iter(), &gamma, (23_404, 290, 10_914, 459, 49), (10_939, 7_250),
    );
    let gamma_lanes = gamma.iter().map(|key| {
        assert_eq!(shapes[*key], [896]);
        shapes[*key][0]
    }).sum::<usize>();
    assert_eq!(gamma_lanes.checked_mul(size_of::<i64>()), Some(351_232));
    assert_eq!(requests.len(), 24 * 4);
    let mut geometries = BTreeMap::new();
    let mut blocks = 0usize;
    for (key, &(rows, columns, block_rows)) in &requests {
        assert!(!gamma.contains(key.as_str()));
        let shape = &shapes[key];
        assert!(shape.as_slice() == [rows, columns] || (columns == 1 && shape.as_slice() == [rows]));
        *geometries.entry((rows, columns, block_rows)).or_insert(0usize) += 1;
        blocks = blocks.checked_add(rows.div_ceil(block_rows)).unwrap();
    }
    assert_eq!(geometries, BTreeMap::from([
        ((896, 896, 64), 24), ((128, 896, 64), 24),
        ((896, 1, 64), 24), ((128, 1, 64), 24),
    ]));
    assert_eq!(blocks, 768);
    // Block's maximum_row_l1, maximum_column_l1, frobenius_squared: three
    // u128 payload values. No claim about private Block layout or total storage.
    assert_eq!(blocks.checked_mul(3 * size_of::<u128>()), Some(36_864));
    let source_words = shapes.values().try_fold(0u64, |sum, shape| {
        let words = shape.iter().try_fold(1u64, |n, d| n.checked_mul(*d as u64))?;
        sum.checked_add(words)
    }).unwrap();
    // Independently expand actual geometry: tied table once; per-layer Q/K/V/O,
    // three MLP matrices, Q/K/V biases, two gammas; final gamma once.
    assert_eq!(source_words, 151_936 * 896 + 24 * (
        2 * 896 * 896 + 2 * 128 * 896 + 3 * 4864 * 896
        + 896 + 2 * 128 + 2 * 896) + 896);
    assert_eq!(source_words, 494_032_768);

    // Model the successful private seal replay cadence, not actual append
    // execution, a quote, funding or fit. Seal restarts CHUNK framing per tensor.
    // Collection takes gamma_keys into state.gamma and then SourceTensor::public_q18;
    // PublicSourceImport::append checks inline gamma but writes only non-inline
    // encoded frames. This excludes the collector's own raw and encoded writes.
    assert_eq!(gamma, gamma_keys_from_operations(&graph.operations).unwrap()
        .iter().map(String::as_str).collect::<BTreeSet<_>>());
    for layer in 0..24 {
        for (projection, rows) in [("q", 896), ("k", 128)] {
            let stem = format!("model.layers.{layer}.self_attn.{projection}_proj");
            assert_eq!(requests[&format!("{stem}.weight")], (rows, 896, 64));
            assert_eq!(requests[&format!("{stem}.bias")], (rows, 1, 64));
        }
    }
    assert_eq!(CHUNK, 4096);
    let mut replay_frames = 0usize;
    let mut writer_lengths = BTreeMap::<usize, usize>::new();
    // (words, frames) for the prospective full-frame branch and its remainder.
    // GeometryCandidate is private and test-only; no cross-key dispatch is installed.
    let mut cadence = [(0u64, 0usize); 2];
    let (mut matrix_words, mut o_words) = (0u64, 0u64);
    let (mut collection_leaf_work, mut collection_write_work) = (0u64, 0u64);
    let writer_work = |bytes| {
        let quote = pllm_core::public_file::public_write_logical_quote_v1(bytes).unwrap();
        quote.helper_calls.checked_add(quote.visits).unwrap()
            .checked_add(quote.potential_bytes).unwrap()
    };
    for (key, shape) in &shapes {
        let words = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).unwrap();
        assert!(words > 0);
        let (full, tail) = (words / CHUNK, words % CHUNK);
        let matrix = shape.len() == 2;
        let inline = gamma.contains(key.as_str());
        // Evaluate the existing typed collection quote at each actual frame
        // offset: partial matrix rows and Q/K block completion depend on it.
        // This prices the scanner, norm append, both writes, and scanner
        // construction/completion, not outer publisher admission or custody.
        for offset in (0..words).step_by(CHUNK) {
            let lanes = CHUNK.min(words - offset);
            let raw_bytes = lanes.checked_mul(size_of::<f32>()).unwrap();
            let encoded_bytes = lanes.checked_mul(size_of::<i64>()).unwrap();
            let (work, _, _) = super::super::compact_publisher_scan::append_transaction_leaf_typed(
                words, shape.get(1).copied(), inline, requests.get(key).copied(),
                offset, raw_bytes, offset == 0, true, offset + lanes == words,
            ).unwrap();
            collection_leaf_work = collection_leaf_work.checked_add(work).unwrap();
            collection_write_work = collection_write_work.checked_add(
                writer_work(raw_bytes).checked_add(writer_work(encoded_bytes)).unwrap(),
            ).unwrap();
        }
        if matrix {
            matrix_words = matrix_words.checked_add(words as u64).unwrap();
        }
        let unattributed_matrix =
            matrix && !gamma.contains(key.as_str()) && !requests.contains_key(key);
        if unattributed_matrix && full != 0 {
            // GeometryRowProof premises for accepted lanes: both actual Q18
            // encoders share the finite, |scaled| <= 2^40 policy in source.rs.
            // Row boundaries need not align with frames. No source values
            // are checked here, and this does not run the candidate.
            let (rows, columns) = (shape[0] as u128, shape[1] as u128);
            assert!(rows > 0 && columns > 0);
            assert_eq!(rows.checked_mul(columns), Some(words as u128));
            let magnitude = 1u128 << 40;
            let l1 = columns.checked_mul(magnitude).unwrap();
            assert!(u64::try_from(l1).is_ok());
            assert!(columns.checked_mul(magnitude.checked_mul(magnitude).unwrap()).is_some());
            assert!(rows.checked_mul(l1.checked_mul(l1).unwrap()).is_some());
        }
        if key.ends_with(".self_attn.o_proj.weight") {
            assert!(unattributed_matrix && tail == 0);
            o_words = o_words.checked_add(words as u64).unwrap();
        }
        for (lanes, frames) in [(CHUNK, full), (tail, usize::from(tail != 0))] {
            let bucket = usize::from(!(unattributed_matrix && lanes == CHUNK));
            let (w, f) = &mut cadence[bucket];
            *w = w.checked_add((lanes as u64).checked_mul(frames as u64).unwrap()).unwrap();
            *f = f.checked_add(frames).unwrap();
        }
        replay_frames = replay_frames.checked_add(full).unwrap()
            .checked_add(usize::from(tail != 0)).unwrap();
        if !gamma.contains(key.as_str()) {
            for (lanes, frames) in [(CHUNK, full), (tail, usize::from(tail != 0))] {
                if frames == 0 { continue; }
                let bytes = lanes.checked_mul(size_of::<i64>()).unwrap();
                let count = writer_lengths.entry(bytes).or_default();
                *count = count.checked_add(frames).unwrap();
            }
        }
    }
    assert_eq!(replay_frames, 120_717);
    // Independent closed form: tied table once, O/V/three MLP matrices;
    // remainder = Q/K matrices, all three biases, two gammas/layer + final gamma.
    let eligible_words = 151_936u64 * 896 + 24 * (896 * 896 + 128 * 896 + 3 * 4864 * 896);
    let qk_words = 24u64 * (896 * 896 + 128 * 896);
    let vector_words = 24u64 * (896 + 2 * 128 + 2 * 896) + 896;
    let remainder_words = qk_words + vector_words;
    assert_eq!(cadence, [
        (eligible_words, (eligible_words / 4096) as usize),
        (remainder_words, (qk_words / 4096) as usize + 24 * 5 + 1),
    ]);
    assert_eq!(cadence, [(471_941_120, 115_220), (22_091_648, 5_497)]);
    assert_eq!(cadence[0].0.checked_add(cadence[1].0), Some(source_words));
    assert_eq!(cadence[0].1.checked_add(cadence[1].1), Some(replay_frames));
    assert_eq!(matrix_words.checked_sub(cadence[0].0), Some(qk_words));
    assert_eq!(source_words.checked_sub(matrix_words), Some(vector_words));
    assert_eq!(o_words, 24 * 896 * 896);

    // Three per-word Rows::ctl pools from quote_append_typed, in source order:
    // scanner word, Q18 encoder body, and matrix-only checked arithmetic.
    // Both outer and literal Result/Flow slots use the same typed error.
    // Call, payload, row closure, and other controls are priced separately.
    use std::{array::TryFromSliceError, convert::Infallible, ops::ControlFlow};
    type TypedResult<T> = Result<T, pllm_core::puma::Error>;
    type TypedResidual = TypedResult<Infallible>;
    type TypedFlow<T> = ControlFlow<TypedResidual, T>;
    let extent = |sizes: &[usize]| {
        sizes.iter().try_fold(0u64, |sum, &size| sum.checked_add(u64::try_from(size).ok()?))
            .unwrap()
    };
    let scanner_extent = extent(&[
        size_of::<i64>(), size_of::<[u8; 8]>(), size_of::<usize>(), size_of::<usize>(),
        size_of::<Option<usize>>(), size_of::<&mut [u8]>(), size_of::<bool>(),
        size_of::<TypedFlow<i64>>(), size_of::<TypedResidual>(),
    ]);
    let encode_extent = extent(&[
        size_of::<[u8; 4]>(), size_of::<TryFromSliceError>(),
        size_of::<Result<[u8; 4], TryFromSliceError>>(), size_of::<TypedResult<[u8; 4]>>(),
        size_of::<TypedFlow<[u8; 4]>>(), size_of::<TypedResidual>(),
        size_of::<f32>(), size_of::<f32>(), size_of::<bool>(), size_of::<i64>(),
    ]);
    let matrix_extent = extent(&[
        size_of::<u64>(), size_of::<u64>(), size_of::<u128>(), size_of::<u128>(),
        size_of::<Option<u64>>(), size_of::<Option<u128>>(),
        size_of::<TypedResult<u64>>(), size_of::<TypedResult<u128>>(),
        size_of::<TypedFlow<u64>>(), size_of::<TypedFlow<u128>>(), size_of::<TypedResidual>(),
        size_of::<usize>(), size_of::<bool>(),
    ]);
    // Per instance: visits + potential bytes (2 * extent * (visits + 1)).
    let control = |extent: u64, events: u64| {
        extent.checked_mul(2)?.checked_mul(events.checked_add(1)?)?.checked_add(events)
    };
    let scanner_rate = control(scanner_extent, 9).unwrap();
    let encode_rate = control(encode_extent, 8).unwrap();
    let matrix_extra = control(matrix_extent, 3).unwrap();
    let vector_rate = scanner_rate.checked_add(encode_rate).unwrap();
    let matrix_rate = vector_rate.checked_add(matrix_extra).unwrap();
    let selected_controls = |matrix: u64, vector: u64| {
        matrix.checked_mul(matrix_rate)?.checked_add(vector.checked_mul(vector_rate)?)
    };
    let selected = selected_controls(matrix_words, vector_words).unwrap();
    // Free O is a separate counterfactual, not an extra credit on top of
    // replacing the eligible bucket (which already includes O).
    let free_o = selected_controls(o_words, 0).unwrap();
    let after_free_o = selected.checked_sub(free_o).unwrap();
    assert_eq!(after_free_o, selected_controls(matrix_words.checked_sub(o_words).unwrap(),
        vector_words).unwrap());
    let retained = selected_controls(qk_words, vector_words).unwrap();
    assert_eq!(selected.checked_sub(selected_controls(cadence[0].0, 0).unwrap()), Some(retained));
    // Ceiling arithmetic for these disjoint terms alone; no writer/import
    // credit, candidate quote, funding or fit claim.
    let ceiling = crate::replicated_decoder::source_policy::SOURCE_WORK;
    assert_eq!(ceiling, 1_000_000_000_000);
    let available = ceiling.checked_sub(retained).unwrap();
    let lanes = cadence[0].0;
    let per_lane = available.checked_div(lanes).unwrap();
    let remainder = available.checked_rem(lanes).unwrap();
    assert!(remainder < lanes);
    assert_eq!(per_lane.checked_mul(lanes).unwrap().checked_add(remainder), Some(available));
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!((scanner_extent, encode_extent, matrix_extent), (82, 37, 202));
        assert_eq!((scanner_rate, encode_rate, matrix_extra), (1_649, 674, 1_619));
        assert_eq!((vector_rate, matrix_rate), (2_323, 3_942));
        assert_eq!(selected, 1_947_361_328_768);
        assert_eq!(free_o, 75_952_816_128);
        assert_eq!(after_free_o, 1_871_408_512_640);
        assert_eq!(retained, 86_969_433_728);
        assert_eq!((available, per_lane, remainder), (913_030_566_272, 1_934, 296_440_192));
    }

    // All matrices (including the tied table once) fill whole frames; each
    // layer adds one 896-lane bias and two 128-lane biases as short writes.
    assert_eq!(writer_lengths, BTreeMap::from([(32_768, 120_596), (7_168, 24), (1_024, 48)]));
    let (writes, writer_blocks, scalar_tail_bytes) = writer_lengths.iter()
        .try_fold((0usize, 0usize, 0usize), |(writes, blocks, tails), (&bytes, &n)| {
            // Block/tail counts describe the 16-byte writer statistic geometry.
            Some((writes.checked_add(n)?,
                blocks.checked_add((bytes / 16).checked_mul(n)?)?,
                tails.checked_add((bytes % 16).checked_mul(n)?)?))
        }).unwrap();
    assert_eq!((writes, writer_blocks, scalar_tail_bytes), (120_668, 246_994_432, 0));

    // The collector writes raw and encoded for every frame. Only the
    // non-inline encoded write repeats at replay; don't count it as a
    // collector debit or mistake it for a quote for replay's F32 work.
    let replay_write_work = writer_lengths.iter().try_fold(0u64, |total, (&len, &count)| {
        total.checked_add(writer_work(len).checked_mul(u64::try_from(count).ok()?)?)
    }).unwrap();
    let partial_work = collection_leaf_work.checked_add(replay_write_work).unwrap();
    let collection_without_writes = collection_leaf_work.checked_sub(collection_write_work).unwrap();
    assert!(collection_without_writes > ceiling);
    eprintln!("Qwen 4+2 conditional quote: collection_leaves={collection_leaf_work} \
        collection_writes_included={collection_write_work} \
        collection_without_writes={collection_without_writes} \
        replay_encoded_writes_only={replay_write_work} partial_total={partial_work} \
        source_work_cap={ceiling}");

    // Independent lower bounds from compact_constructor_census: BOTH manifest
    // and collection multiply these legacy gamma/norm terms by four. Omitted
    // positive owner/tree/name/file/scratch terms cannot rescue either bound.
    assert_eq!(width, vocabulary as u64);
    let records = u64::try_from(records).unwrap();
    let legacy_gamma = records.checked_mul(width).unwrap()
        .checked_mul(size_of::<i64>() as u64).unwrap();
    let legacy_norm = records.checked_mul(width).unwrap()
        .checked_mul((3 * size_of::<u128>()) as u64).unwrap();
    let manifest_min = legacy_gamma.checked_add(legacy_norm).unwrap().checked_mul(4).unwrap();
    let collection_min = legacy_gamma.checked_add(legacy_norm).unwrap().checked_mul(4).unwrap();
    assert_eq!(manifest_min.checked_add(collection_min), Some(19_807_592_448));
    assert!(manifest_min > crate::replicated_decoder::MAX_PROGRAM_BYTES as u64);
    assert!(collection_min > crate::replicated_decoder::MAX_PROGRAM_BYTES as u64);
    let square_work = |n: u64| n.checked_add(1)?.checked_mul(n.checked_add(1)?)?.checked_mul(256);
    let width_square = square_work(width).unwrap();
    assert_eq!(width_square, 5_909_722_104_064);
    assert!(width_square > 1_000_000_000_000);
    let count_square = square_work(graph.operations.len() as u64).unwrap();
    let visits = count_square.checked_add(width_square).unwrap();
    // compact_disk_tail uses 20 bytes/word; seal divides by 20 then adds IDs+1.
    let disk_bytes = source_words.checked_mul(20).unwrap();
    let feed_factor = (disk_bytes / 20).checked_add(4).unwrap().checked_add(1).unwrap();
    assert!(visits.checked_mul(feed_factor).is_none());
    assert!(u128::from(visits) * u128::from(feed_factor) > u128::from(u64::MAX));
    // Replacing the dense width operand in the constructor cannot fix the
    // shared per-phase tariff. Even deleting it outright leaves a full append
    // frame and seal feed each over the whole ceiling, before any prior debit.
    assert!(shapes["model.embed_tokens.weight"].iter().product::<usize>() >= CHUNK);
    let frame_factor = u64::try_from(CHUNK * size_of::<f32>()).unwrap() + 1;
    let append_without_width = count_square.checked_mul(frame_factor).unwrap();
    let feed_without_width = count_square.checked_mul(feed_factor).unwrap();
    assert_eq!(append_without_width, 1_933_864_136_960);
    assert_eq!(feed_without_width, 58_308_957_106_353_408);
    let source_work_cap = crate::replicated_decoder::source_policy::SOURCE_WORK;
    assert!(append_without_width > source_work_cap);
    assert!(feed_without_width > source_work_cap);
    eprintln!("Qwen 4+2 legacy full-frame debit operand without width={append_without_width}");
    super::super::compact_publisher_scan::quote::frame_census::report_frame(
        "Qwen 4+2 full embedding frame", &shapes["model.embed_tokens.weight"], false, None, 0,
    ).unwrap();
    // Checked outlier witnesses, scalar only: neither overflow can wrap cheap.
    assert_eq!(square_work(u64::MAX), None);
    assert_eq!(square_work(1 << 32), None);
}

#[test]
fn authenticated_cursor_zero_dispatch_keeps_unfunded_lookup_body_closed() {
    use crate::original_source::authenticated_entry_witness::{Event, Scope};
    // Same tiny Qwen2 config, values, experiment, dimensions and IDs as fixture().
    // Its legacy constructor succeeds and has no explicit compact custody, so
    // use the genuine prepared/started owner for this cleanup-sensitive probe.
    // Do not change fixture() or the seven existing seal/lowering failures.
    let (_, _, values) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    // Start before preparation: observe the genuine quoted-work debit/grant,
    // not a reconstructed grant or caller-supplied permission. Drop resets the
    // thread-local trace even when preparation, assertions, or retirement panic.
    let witness = Scope::start();
    let mut p = pending_fixture();
    let body = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        assert!(p.has_retained_compact());
        let (owner, directory) = {
            let compact = p.compact.as_deref().unwrap();
            (compact as *const CompactPublisher,
                Arc::as_ptr(&compact.custody.as_ref().unwrap().directory))
        };
        p.compact_start().expect("barrier fixture: start retained publisher");
        let scan = p.shape_only_scan_work();
        let started = std::time::Instant::now();
        collect(&mut p, &values);
        let collection_time = started.elapsed();
        eprintln!("tiny fixture collection: values={} frames={} scan_quote={} elapsed_ns={}",
            scan.values, scan.frames, scan.total_work, collection_time.as_nanos());
        // Construction/collection are not the obstruction. The real original
        // importer/lowering path reaches semantic TokenLookup dispatch, but
        // must refuse before entering the unpriced operator body.
        let error = p.seal(&[0, 1, 1, 2])
            .expect_err("cursor-zero dispatch must not fund lookup lowering");
        // Seal maps the genuine Error::Binding through compact_norm_error.
        assert_eq!(error, "PUMA truncation rejected: Binding");
        let events = witness.events();
        assert!(matches!(events.as_slice(), [
            Event::FinalDebit { .. }, Event::Grant { .. }, Event::Installed { .. },
            Event::GraphEntry { cursor: 0, .. }, Event::CursorZeroDispatched { .. },
            Event::Unfunded { cursor: 0, .. },
        ]), "exact dispatch/lookup refusal chronology: {events:?}");
        let milestones = events.iter().enumerate().filter_map(|(index, event)| match event {
            Event::FinalDebit { after, .. } => Some((index, 0, *after)),
            Event::Grant { snapshot } => Some((index, 1, *snapshot)),
            Event::Installed { snapshot, grant_root, origin_installed, .. } => {
                assert_eq!(*grant_root, Some(snapshot.root), "installed grant: {events:?}");
                assert!(*origin_installed, "origin not installed: {events:?}");
                Some((index, 2, *snapshot))
            }
            Event::GraphEntry { snapshot, cursor, .. } => {
                assert_eq!(*cursor, 0, "not first graph entry: {events:?}");
                Some((index, 3, *snapshot))
            }
            Event::CursorZeroDispatched { snapshot, .. } => Some((index, 4, *snapshot)),
            Event::Unfunded { snapshot, cursor, .. } => {
                assert_eq!(*cursor, 0, "not first unfunded boundary: {events:?}");
                Some((index, 5, *snapshot))
            }
            _ => None,
        }).collect::<Vec<_>>();
        assert_eq!(milestones.iter().map(|(_, stage, _)| *stage).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5], "Binding alone is not a boundary witness: {events:?}");
        let grant = milestones[1].2;
        let Event::FinalDebit { before_first, before, after, first, quoted_base,
            quoted_request, amount, total } = events[milestones[0].0]
        else { unreachable!("final debit milestone") };
        // Compare actual ledger deltas with the factory quote, not any earlier
        // successful payment or merely a positive final ledger balance.
        let complete = quoted_base.checked_add(quoted_request).expect("complete quote");
        assert!(first > 0 && amount > 0 && quoted_request > 0, "positive request payment: {events:?}");
        assert_eq!(complete.checked_sub(first), Some(amount), "final quoted amount: {events:?}");
        for snapshot in [before_first, before, after] {
            assert_eq!((snapshot.root, snapshot.ledger), (grant.root, grant.ledger),
                "payment ledger changed: {events:?}");
            let (used, limit, burned) = snapshot.balance.expect("payment ledger available");
            assert!(!burned && used <= limit, "invalid payment ledger: {events:?}");
            assert_eq!(limit, grant.balance.unwrap().1, "payment limit changed: {events:?}");
        }
        let initial_used = before_first.balance.unwrap().0;
        let before_used = before.balance.unwrap().0;
        let after_used = after.balance.unwrap().0;
        assert_eq!(before_used.checked_sub(initial_used), Some(first), "first payment: {events:?}");
        assert_eq!(after_used.checked_sub(before_used), Some(amount), "exact final debit: {events:?}");
        assert_eq!(after_used.checked_sub(initial_used), Some(complete), "full quote paid: {events:?}");
        assert_eq!(after_used, total, "actual debit return: {events:?}");
        assert_eq!(after, grant, "grant must follow exact final debit: {events:?}");
        let plans = events.iter().filter_map(|event| match event {
            Event::Installed { plan, .. } | Event::GraphEntry { plan, .. }
                | Event::CursorZeroDispatched { plan, .. }
                | Event::Unfunded { plan, .. } => Some(*plan),
            _ => None,
        }).collect::<Vec<_>>();
        assert_eq!(plans.len(), 4, "plan continuity boundaries: {events:?}");
        assert!(plans.iter().all(|plan| *plan == plans[0]), "installed plan changed: {events:?}");
        let mut previous_used = grant.balance.expect("grant ledger available").0;
        for (_, _, snapshot) in &milestones {
            assert_eq!((snapshot.root, snapshot.ledger), (grant.root, grant.ledger),
                "original root/ledger changed: {events:?}");
            let (used, limit, burned) = snapshot.balance.expect("original ledger available");
            assert!(!burned && previous_used <= used && used <= limit,
                "invalid original-ledger balance: {events:?}");
            assert_eq!(limit, grant.balance.unwrap().1, "ledger limit changed: {events:?}");
            previous_used = used;
        }
        assert_eq!(milestones[3].2, milestones[4].2, "dispatch must already be prepaid");
        assert_eq!(milestones[4].2, milestones[5].2, "refusal must not debit native work");
        assert!(!events.iter().any(|event| matches!(event, Event::InnerDispatch)),
            "lookup body must not execute: {events:?}");
        let compact = p.compact.as_deref().unwrap();
        assert_eq!(compact as *const CompactPublisher, owner);
        let custody = compact.custody.as_ref().unwrap();
        assert_eq!(Arc::as_ptr(&custody.directory), directory);
        assert!(matches!(custody.state, CompactDirectoryState::Failed));
        // Existing STDERR marker remains diagnostic only. The scoped events
        // prove the actual boundary; neither they nor Binding prove paid entry
        // closure or successful lowering.
    }));
    // Exactly one explicit retirement attempt on normal return, assertion/start/
    // collect/seal failure, or panic. Keep the real owner alive for retirement;
    // never replace its directory or rely on external filesystem cleanup.
    let retirement = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.compact_retire()));
    match (body, retirement) {
        (Ok(()), Ok(Ok(()))) => {}
        (Ok(()), Ok(Err(error))) => panic!("barrier fixture: retire publisher: {error}"),
        (Ok(()), Err(payload)) => std::panic::resume_unwind(payload),
        (Err(primary), retirement) => {
            use std::io::Write;
            match retirement {
                Ok(Err(error)) => {
                    let _ = writeln!(std::io::stderr(), "barrier fixture: retire publisher: {error}");
                }
                Err(_) => {
                    let _ = writeln!(std::io::stderr(), "barrier fixture: retirement also panicked");
                }
                Ok(Ok(())) => {}
            }
            std::panic::resume_unwind(primary);
        }
    }
}

#[test]
fn raw_append_leaf_typed_matches_legacy_mixed_f32_snapshots() {
    // Shared-writer leaf only: no SourceRoot, publisher admission or phase quote.
    // Raw backing is 4n bytes, not the scanner's distinct 8n encoded backing.
    let values = [0.0f32, -0.0, 1.0, -1.5, f32::from_bits(0xbf7f_ff80), 0.25];
    for n in [1usize, values.len(), CHUNK] {
        let bytes = (0..n)
            .flat_map(|index| values[(index + 1) % values.len()].to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(bytes.len(), 4 * n);
        assert_ne!(bytes.len(), 8 * n);
        assert!(bytes.contains(&0x80)); // Include signed/high-byte edge in raw parity.
        if n > 1 {
            assert!(bytes.contains(&0xff));
        }
        let expected: [u8; 32] = Sha256::digest(&bytes).into();
        let mut legacy = PublicFileWriter::new_computed(bytes.len() as u64).unwrap();
        let mut typed = PublicFileWriter::new_computed(bytes.len() as u64).unwrap();
        // One-coefficient first frame, then bounded remainder when present.
        for frame in [&bytes[..4], &bytes[4..]].into_iter().filter(|frame| !frame.is_empty()) {
            legacy.write(frame).map_err(allocation).map_err(native).unwrap();
            typed.write_typed(frame).map_err(|_| Error::Bounds).map_err(native).unwrap();
        }
        let legacy = legacy.finish().unwrap();
        let typed = typed.finish().unwrap();
        for snapshot in [&legacy, &typed] {
            assert_eq!(snapshot.size(), (4 * n) as u64);
            assert_eq!(snapshot.digest(), expected);
            let mut actual = vec![0; bytes.len()];
            snapshot.read(0, &mut actual).unwrap();
            assert_eq!(actual, bytes);
        }
    }
    // max_i8 is core-private: parity is covered by core's
    // typed_writes_match_legacy_all_bytes_and_signed_abs_edge_in_two_frames
    // and shared complete_append bookkeeping, not observed by this test.
}

#[test]
fn raw_append_leaf_bounds_and_closed_keep_existing_outward_error_and_retirement() {
    // Reach actual shared-writer refusals, independent of the publisher fixture's
    // known Binding obstruction. This does not certify whole-caller retirement.
    for (prefix, refused) in [
        (&[][..], &[][..]),
        (&[][..], &[0u8; 8][..]),
        (&[0u8; 4][..], &[0u8; 4][..]),
    ] {
        let mut legacy = PublicFileWriter::new_computed(4).unwrap();
        let mut typed = PublicFileWriter::new_computed(4).unwrap();
        if !prefix.is_empty() {
            legacy.write(prefix).unwrap();
            typed.write_typed(prefix).unwrap();
        }
        let result = typed.write_typed(refused);
        assert_eq!(result, Err(pllm_core::public_file::PublicWriteError::Bounds));
        let outward = result.map_err(|_| Error::Bounds).map_err(native).unwrap_err();
        assert_eq!(outward, Error::Bounds.to_string());
        assert_eq!(legacy.write(refused).map_err(allocation).map_err(native).unwrap_err(), outward);
        for retry in [&[0u8; 4][..], &[][..]] {
            let result = typed.write_typed(retry);
            assert_eq!(result, Err(pllm_core::public_file::PublicWriteError::Closed));
            assert_eq!(result.map_err(|_| Error::Bounds).map_err(native).unwrap_err(), outward);
            assert_eq!(legacy.write(retry).map_err(allocation).map_err(native).unwrap_err(), outward);
        }
        assert_eq!(typed.finish().err().unwrap(), "public snapshot writer is closed");
        assert_eq!(legacy.finish().err().unwrap(), "public snapshot writer is closed");
    }
    // Real OS Io failure + Pending/directory release already covered in core by
    // typed_write_real_readonly_os_failure_retires_pending_and_directory_arc.
    // No new fault API or claim about partial writes/physical close is needed.
}

fn experiment() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({"schema":"pllm.experiment.v1","name":"compact-client","pipeline":{"model":{"source":"original-tiny-source"},"components":{"linear":{"component":crate::replicated_decoder::sdk::PROTOCOL,"params":{"weights":"public","range_policy":"checked","max_abs_activation":1,"storage":"compact"}}}},"deployment":{"kind":"local","root":"."},"budget":{"requests":1,"max_input_tokens":4,"max_new_tokens":2}})).unwrap()
}
fn fixture() -> (Publisher, BTreeMap<String, Vec<i64>>) {
    let (config, _, values) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    (
        Publisher::from_compact_source_request(&experiment(), &config, 4, 2, [2; 32], [3; 32])
            .unwrap(),
        values,
    )
}
fn collect(p: &mut Publisher, values: &BTreeMap<String, Vec<i64>>) {
    for index in 0..p.shapes().len() {
        let (key, shape) = &p.shapes()[index];
        let v = &values[key];
        assert_eq!(v.len(), shape.iter().product::<usize>());
        let key = key.clone();
        for (offset, chunk) in v.chunks(CHUNK).enumerate() {
            let bytes = chunk
                .iter()
                .flat_map(|v| (*v as f32 / ONE as f32).to_le_bytes())
                .collect::<Vec<_>>();
            p.append(&key, offset * CHUNK, &bytes).unwrap();
        }
    }
}
fn counter(p: &Publisher) -> OwnedBudget {
    let c = p.compact.as_ref().unwrap();
    let Stage::Collecting(o) = &c.stage else {
        panic!("not collecting")
    };
    o.payload().unwrap().root.try_clone().unwrap()
}
fn observer_only_bytes() -> usize {
    // One remaining OwnedBudget observer: original root metadata was refunded,
    // its clone's metadata remains, as does the shared bootstrap/control block.
    OwnedBudget::resources().unwrap().initial_reserved_bytes
}

// Authoring only: safe filesystem fixtures; no runtime qualification claimed.
fn pending_fixture() -> Publisher {
    let (config, _, _) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    Publisher::prepare_compact_source_request(&experiment(), &config, 4, 2, [2; 32], [3; 32]).unwrap()
}
#[test]
fn native_pending_zero_source_seal_and_manifest() {
    // Source-only reproduction definition, not a fix or execution qualification.
    // Preserve the native fixture's raw config bytes, including field order.
    let config = br#"{"model_type":"qwen2","hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":3,"max_position_embeddings":16,"rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"rope_theta":10000.0}"#;
    let experiment = serde_json::to_vec(&serde_json::json!({
        "schema":"pllm.experiment.v1","name":"native-compact-owner",
        "pipeline":{"model":{"source":"original-tiny-source"},"components":{
            "linear":{"component":crate::replicated_decoder::sdk::PROTOCOL,
                "params":{"weights":"public","range_policy":"checked",
                    "max_abs_activation":1,"storage":"compact"}}
        }},"deployment":{"kind":"local","root":"."},
        "budget":{"requests":1,"max_input_tokens":4,"max_new_tokens":2}
    }))
    .expect("native fixture: encode experiment");
    let mut p = Publisher::prepare_compact_source_request(
        &experiment, config, 4, 2, [61; 32], [62; 32],
    )
    .expect("native fixture: prepare publisher");
    let body = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // Qwen2 canonical mapping retains Q/K/V biases even when the raw
        // attention_bias field is false. Use actual shapes without filtering.
        assert_eq!(p.shapes().len(), 15, "native fixture: tensor count");
        assert_eq!(
            p.shapes().iter().map(|(_, shape)| shape.iter().product::<usize>()).sum::<usize>(),
            52,
            "native fixture: source F32 count"
        );
        p.compact_start().expect("native fixture: start publisher");
        for index in 0..p.shapes().len() {
            let (key, shape) = &p.shapes()[index];
            let count: usize = shape.iter().product();
            let value = if key.contains("norm") { 1f32 } else { 0f32 };
            let bytes = value.to_le_bytes().repeat(count);
            let key = key.clone();
            p.append(&key, 0, &bytes).expect("native fixture: append source tensor");
        }
        p.seal(&[0, 1, 0, 1]).expect("native fixture: seal publisher");
        let bytes = p.manifest_checked().expect("native fixture: obtain sealed manifest");
        let manifest: Manifest =
            serde_json::from_slice(&bytes).expect("native fixture: decode sealed manifest");
        assert_ne!(manifest.program, [0; 32], "native fixture: program binding");
    }));
    // Explicitly retire once while the publisher remains live, even on panic.
    // Retirement errors are ordinary terminal test failures, not proof that
    // files were retired; neither Drop nor an external cleanup is evidence.
    let retirement = p.compact_retire();
    match (body, retirement) {
        (Ok(()), Ok(())) => {}
        (Ok(()), Err(error)) => panic!("native fixture: retire publisher: {error}"),
        (Err(payload), retirement) => {
            if let Err(error) = retirement {
                use std::io::Write;
                let _ = writeln!(std::io::stderr(), "native fixture: retire publisher: {error}");
            }
            std::panic::resume_unwind(payload);
        }
    }
}
struct CompactFaultReset;
impl Drop for CompactFaultReset {
    fn drop(&mut self) {
        program::source_entry::snapshot_directory::set_compact_fault(None);
    }
}
#[test]
fn pending_compact_cancel_is_terminal_until_explicit_retirement() {
    let mut publisher = pending_fixture();
    let key = publisher.shapes().first().unwrap().0.clone();
    let budget = counter(&publisher);
    let native = publisher.compact.as_deref().unwrap() as *const CompactPublisher;
    let before = budget.budget().used_bytes();
    publisher.cancel();
    assert!(publisher.has_retained_compact());
    assert_eq!(publisher.compact.as_deref().unwrap() as *const CompactPublisher, native);
    assert!(matches!(publisher.compact.as_ref().unwrap().custody.as_ref().unwrap().state,
        CompactDirectoryState::Failed));
    let original = counter(&publisher);
    assert!(std::ptr::eq(budget.budget(), original.budget()));
    drop(original);
    assert_eq!(budget.budget().used_bytes(), before);
    assert_eq!(publisher.compact_start().unwrap_err(), "compact acquisition already attempted");
    assert_eq!(publisher.append(&key, 0, &0f32.to_le_bytes()).unwrap_err(),
        "compact acquisition not ready");
    assert!(publisher.has_retained_compact());
    assert_eq!(publisher.compact.as_deref().unwrap() as *const CompactPublisher, native);
    assert!(matches!(publisher.compact.as_ref().unwrap().custody.as_ref().unwrap().state,
        CompactDirectoryState::Failed));
    let original = counter(&publisher);
    assert!(std::ptr::eq(budget.budget(), original.budget()));
    drop(original);
    assert_eq!(budget.budget().used_bytes(), before);
    assert_eq!(publisher.compact.as_ref().unwrap().custody.as_ref().unwrap()
        .directory.pending_state_for_tests(), (false, false, false, false));
    publisher.compact_retire().unwrap();
    assert!(matches!(publisher.compact.as_ref().unwrap().stage, Stage::Retired));
    assert!(budget.budget().used_bytes() < before);
    let retired = budget.budget().used_bytes();
    publisher.compact_retire().unwrap();
    assert_eq!(budget.budget().used_bytes(), retired);
    drop(publisher);
    assert_eq!(budget.budget().used_bytes(), observer_only_bytes());
}
#[test]
fn started_compact_cancel_preserves_exact_owner_payload_directory_and_charges_until_retirement() {
    let mut publisher = pending_fixture();
    let budget = counter(&publisher);
    let (key, shape) = publisher.shapes().first().unwrap().clone();
    let (_, _, values) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    let bytes = values[&key].iter()
        .flat_map(|value| (*value as f32 / ONE as f32).to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(bytes.len(), shape.iter().product::<usize>() * 4);
    assert!(!bytes.is_empty() && bytes.len() <= CHUNK * 4);
    publisher.compact_start().unwrap();
    let path = publisher.collection_disk_directory().unwrap().to_path_buf();
    assert!(path.is_dir());
    let identity = |p: &Publisher| {
        let compact = p.compact.as_deref().unwrap();
        let custody = compact.custody.as_ref().unwrap();
        let Stage::Collecting(owner) = &compact.stage else { panic!("lost collecting stage") };
        assert!(std::ptr::eq(budget.budget(), owner.payload().unwrap().root.budget()));
        (
            compact as *const _ as usize,
            custody as *const _ as usize,
            owner as *const _ as usize,
            owner.payload().unwrap() as *const _ as usize,
            Arc::as_ptr(&custody.directory) as usize,
            &owner.payload().unwrap().root as *const _ as usize,
        )
    };
    let original = identity(&publisher);
    let charged = budget.budget().used_bytes();
    let disk = publisher.collection_disk_bytes();
    publisher.cancel();
    assert_eq!(identity(&publisher), original);
    assert_eq!(budget.budget().used_bytes(), charged);
    assert!(publisher.has_retained_compact());
    assert!(!publisher.retired);
    assert!(matches!(publisher.compact.as_ref().unwrap().custody.as_ref().unwrap().state,
        CompactDirectoryState::Failed));
    assert_eq!(publisher.compact_start().unwrap_err(), "compact acquisition already attempted");
    assert_eq!(publisher.append(&key, 0, &bytes).unwrap_err(), "compact acquisition not ready");
    assert_eq!(publisher.seal(&[0, 1, 1, 2]).unwrap_err(), "compact acquisition not ready");
    assert_eq!(publisher.next_chunk().err().unwrap(), "compact acquisition not ready");
    // finish_outcome checks readiness before decoding even well-typed frames.
    assert_eq!(publisher.compact_finish_numeric_outcome([&[0; 145]; 3]).unwrap_err(),
        "compact acquisition not ready");
    assert_eq!(identity(&publisher), original);
    assert_eq!(budget.budget().used_bytes(), charged);
    assert_eq!(publisher.collection_disk_bytes(), disk);
    assert!(publisher.collection_disk_directory().is_err());
    assert!(path.is_dir());
    assert_eq!(publisher.compact.as_ref().unwrap().custody.as_ref().unwrap()
        .directory.pending_state_for_tests(), (true, true, false, false));
    publisher.compact_retire().unwrap();
    assert!(!path.exists());
    assert!(matches!(publisher.compact.as_ref().unwrap().stage, Stage::Retired));
    assert!(budget.budget().used_bytes() < charged);
    let retired = budget.budget().used_bytes();
    publisher.compact_retire().unwrap();
    assert_eq!(budget.budget().used_bytes(), retired);
    drop(publisher);
    assert_eq!(budget.budget().used_bytes(), observer_only_bytes());
}
#[test]
fn pending_compact_premature_append_is_terminal_until_explicit_retirement() {
    let mut publisher = pending_fixture();
    let key = publisher.shapes().first().unwrap().0.clone();
    let budget = counter(&publisher);
    let native = publisher.compact.as_deref().unwrap() as *const CompactPublisher;
    let before = budget.budget().used_bytes();
    assert_eq!(publisher.append(&key, 0, &0f32.to_le_bytes()).unwrap_err(),
        "compact acquisition not ready");
    assert!(publisher.has_retained_compact());
    assert_eq!(publisher.compact.as_deref().unwrap() as *const CompactPublisher, native);
    assert!(matches!(publisher.compact.as_ref().unwrap().custody.as_ref().unwrap().state,
        CompactDirectoryState::Failed));
    let original = counter(&publisher);
    assert!(std::ptr::eq(budget.budget(), original.budget()));
    drop(original);
    assert_eq!(budget.budget().used_bytes(), before);
    assert_eq!(publisher.compact_start().unwrap_err(), "compact acquisition already attempted");
    assert_eq!(publisher.append(&key, 0, &0f32.to_le_bytes()).unwrap_err(),
        "compact acquisition not ready");
    assert!(publisher.has_retained_compact());
    assert_eq!(publisher.compact.as_deref().unwrap() as *const CompactPublisher, native);
    assert!(matches!(publisher.compact.as_ref().unwrap().custody.as_ref().unwrap().state,
        CompactDirectoryState::Failed));
    let original = counter(&publisher);
    assert!(std::ptr::eq(budget.budget(), original.budget()));
    drop(original);
    assert_eq!(budget.budget().used_bytes(), before);
    assert_eq!(publisher.compact.as_ref().unwrap().custody.as_ref().unwrap()
        .directory.pending_state_for_tests(), (false, false, false, false));
    publisher.compact_retire().unwrap();
    assert!(matches!(publisher.compact.as_ref().unwrap().stage, Stage::Retired));
    assert!(budget.budget().used_bytes() < before);
    let retired = budget.budget().used_bytes();
    publisher.compact_retire().unwrap();
    assert_eq!(budget.budget().used_bytes(), retired);
    drop(publisher);
    assert_eq!(budget.budget().used_bytes(), observer_only_bytes());
}
#[test]
fn pending_compact_is_close_ready_without_directory_acquisition() {
    let mut publisher = pending_fixture();
    let budget = counter(&publisher);
    let before = budget.budget().used_bytes();
    let native = publisher.compact.as_deref().unwrap() as *const CompactPublisher;
    assert_eq!(publisher.collection_disk_directory().unwrap(),
        program::source_entry::snapshot_directory::parent().unwrap());
    publisher.compact_retire().unwrap();
    assert_eq!(publisher.compact.as_deref().unwrap() as *const CompactPublisher, native);
    assert!(budget.budget().used_bytes() < before);
    let after = budget.budget().used_bytes();
    publisher.compact_retire().unwrap();
    assert_eq!(budget.budget().used_bytes(), after);
    assert!(publisher.compact_start().is_err());
    drop(publisher);
    assert_eq!(budget.budget().used_bytes(), observer_only_bytes());
}
#[test]
fn compact_start_failure_before_factory_has_no_directory_to_retire() {
    use program::source_entry::snapshot_directory::{self as directory, CompactFault};
    let _reset = CompactFaultReset;
    let mut publisher = pending_fixture();
    let budget = counter(&publisher);
    directory::set_compact_fault(Some(CompactFault::Before));
    assert!(publisher.compact_start().is_err());
    let custody = publisher.compact.as_ref().unwrap().custody.as_ref().unwrap();
    assert_eq!(custody.directory.pending_state_for_tests(), (false, false, false, false));
    publisher.compact_retire().unwrap();
    drop(publisher);
    assert_eq!(budget.budget().used_bytes(), observer_only_bytes());
}
#[test]
fn compact_synthetic_pre_factory_uncertainty_retains_unknown_not_a_live_handle() {
    use program::source_entry::snapshot_directory::{self as directory, CompactFault};
    let _reset = CompactFaultReset;
    let mut publisher = pending_fixture();
    let budget = counter(&publisher);
    let charge = budget.budget().used_bytes();
    // Synthetic failure BEFORE tempfile's factory call, after uncertainty is
    // marked. No failure inside its mkdir implementation is injected/observed.
    directory::set_compact_fault(Some(CompactFault::Opaque));
    assert!(publisher.compact_start().is_err());
    assert!(publisher.collection_disk_directory().is_err());
    let native = publisher.compact.as_deref().unwrap() as *const CompactPublisher;
    assert_eq!(publisher.compact.as_ref().unwrap().custody.as_ref().unwrap()
        .directory.pending_state_for_tests(), (false, false, false, true));
    directory::set_compact_fault(None);
    assert!(publisher.compact_retire().is_err());
    assert!(publisher.compact_retire().is_err());
    assert_eq!(publisher.compact.as_deref().unwrap() as *const CompactPublisher, native);
    assert_eq!(budget.budget().used_bytes(), charge);
    assert_eq!(publisher.compact.as_ref().unwrap().custody.as_ref().unwrap()
        .directory.pending_state_for_tests(), (false, false, true, true));
    let retained = assert_failed_directory_charge_survives_drop(publisher, &budget);
    // No returned path/handle exists here. Only unresolved charge is observable;
    // do not turn this pre-factory synthetic uncertainty into live-file evidence.
    assert_eq!(budget.budget().used_bytes(), retained);
}
#[test]
fn compact_partial_acquisition_keeps_original_owner_until_explicit_retirement() {
    use program::source_entry::snapshot_directory::{self as directory, CompactFault};
    // Existing cuts: returned directory plus copied path; returned anonymous
    // anchor; completed metadata checks. Not faults inside tempfile internals.
    for point in [CompactFault::Directory, CompactFault::Anchor, CompactFault::Metadata] {
        let _reset = CompactFaultReset;
        let mut publisher = pending_fixture();
        let budget = counter(&publisher);
        let native = publisher.compact.as_deref().unwrap() as *const CompactPublisher;
        let charge = budget.budget().used_bytes();
        directory::set_compact_fault(Some(point));
        assert!(publisher.compact_start().is_err());
        let custody = publisher.compact.as_ref().unwrap().custody.as_ref().unwrap();
        let path = custody.directory.path().to_path_buf();
        assert!(path.is_dir());
        assert_eq!(budget.budget().used_bytes(), charge);
        assert_eq!(publisher.compact.as_deref().unwrap() as *const CompactPublisher, native);
        assert!(publisher.compact_start().is_err());
        directory::set_compact_fault(None);
        publisher.compact_retire().unwrap();
        assert!(!path.exists());
        let retired = budget.budget().used_bytes();
        publisher.compact_retire().unwrap();
        assert_eq!(budget.budget().used_bytes(), retired);
        drop(publisher);
        assert_eq!(budget.budget().used_bytes(), observer_only_bytes());
    }
}
#[test]
fn compact_remove_error_preserves_exact_stage_directory_and_charge_without_retry() {
    use program::source_entry::snapshot_directory::{self as directory, CompactFault};
    let _reset = CompactFaultReset;
    let mut publisher = pending_fixture();
    let budget = counter(&publisher);
    publisher.compact_start().unwrap();
    let path = publisher.collection_disk_directory().unwrap().to_path_buf();
    let owner = publisher.compact.as_deref().unwrap() as *const CompactPublisher;
    let original = counter(&publisher);
    assert!(std::ptr::eq(budget.budget(), original.budget()));
    drop(original);
    let before = budget.budget().used_bytes();
    directory::set_compact_fault(Some(CompactFault::Remove));
    assert!(publisher.compact_retire().is_err());
    directory::set_compact_fault(None); // No reset/recovery privilege follows.
    assert!(publisher.compact_retire().is_err());
    assert!(publisher.compact_start().is_err());
    assert!(path.is_dir());
    assert_eq!(publisher.compact.as_deref().unwrap() as *const CompactPublisher, owner);
    assert!(matches!(publisher.compact.as_ref().unwrap().stage, Stage::Collecting(_)));
    assert_eq!(budget.budget().used_bytes(), before);
    let retained = assert_failed_directory_charge_survives_drop(publisher, &budget);
    assert!(path.is_dir()); // Drop did NOT automatically retry successful removal.
    // Test-only fixture removal is NOT product retirement. No publisher or
    // directory Arc remains on the caller stack to hold the native location.
    std::fs::remove_dir(&path).unwrap();
    assert!(!path.exists());
    assert_eq!(budget.budget().used_bytes(), retained);
}
// Keep only the original accounting observer and a Weak wrapper observation.
// Publisher/collector allocations legitimately disappear on Drop; the shared
// directory's original charge must remain, without a caller-owned directory Arc.
fn assert_failed_directory_charge_survives_drop(publisher: Publisher, budget: &OwnedBudget) -> usize {
    let wrapper = Arc::downgrade(&publisher.compact.as_ref().unwrap().custody.as_ref().unwrap().directory);
    let before = budget.budget().used_bytes();
    drop(publisher);
    assert!(wrapper.upgrade().is_none(), "caller-facing directory wrapper was not dropped");
    let retained = budget.budget().used_bytes();
    assert!(retained > observer_only_bytes() && retained < before,
        "payload must drop, original location charge must remain above observer-only baseline");
    drop(wrapper);
    assert_eq!(budget.budget().used_bytes(), retained);
    retained
}
#[test]
fn compact_nonempty_path_replacement_retains_both_directories_and_original_charge() {
    use program::source_entry::snapshot_directory as directory;
    let mut publisher = pending_fixture();
    let budget = counter(&publisher);
    publisher.compact_start().unwrap();
    let path = publisher.collection_disk_directory().unwrap().to_path_buf();
    let fixture = tempfile::tempdir_in(directory::parent().unwrap()).unwrap();
    let moved = fixture.path().join("original");
    std::fs::rename(&path, &moved).unwrap();
    std::fs::create_dir(&path).unwrap();
    let marker = path.join("replacement-marker");
    std::fs::write(&marker, b"replacement belongs to fixture").unwrap();
    let before = budget.budget().used_bytes();
    // Existing nonrecursive removal must fail on nonempty replacement. This
    // does NOT assert an inode-identity policy for an empty replacement.
    assert!(publisher.compact_retire().is_err());
    assert!(publisher.compact_retire().is_err());
    assert_eq!(budget.budget().used_bytes(), before);
    let retained = assert_failed_directory_charge_survives_drop(publisher, &budget);
    assert!(moved.is_dir() && path.is_dir());
    assert_eq!(std::fs::read(&marker).unwrap(), b"replacement belongs to fixture");
    // External fixture cleanup, NOT native retirement/recovery or refund proof.
    std::fs::remove_file(&marker).unwrap();
    std::fs::remove_dir(&path).unwrap();
    drop(fixture);
    assert_eq!(budget.budget().used_bytes(), retained);
}
#[cfg(unix)]
#[test]
fn compact_symlink_path_replacement_never_removes_target_or_refunds_on_drop() {
    use program::source_entry::snapshot_directory as directory;
    let mut publisher = pending_fixture();
    let budget = counter(&publisher);
    publisher.compact_start().unwrap();
    let path = publisher.collection_disk_directory().unwrap().to_path_buf();
    let fixture = tempfile::tempdir_in(directory::parent().unwrap()).unwrap();
    let moved = fixture.path().join("original");
    let target = fixture.path().join("target");
    std::fs::rename(&path, &moved).unwrap();
    std::fs::create_dir(&target).unwrap();
    std::os::unix::fs::symlink(&target, &path).unwrap();
    let before = budget.budget().used_bytes();
    assert!(publisher.compact_retire().is_err()); // rmdir does not follow symlink.
    assert!(publisher.compact_retire().is_err());
    assert_eq!(budget.budget().used_bytes(), before);
    let retained = assert_failed_directory_charge_survives_drop(publisher, &budget);
    assert!(std::fs::symlink_metadata(&path).unwrap().file_type().is_symlink());
    assert!(target.is_dir() && moved.is_dir());
    std::fs::remove_file(&path).unwrap(); // External fixture cleanup only.
    drop(fixture);
    assert_eq!(budget.budget().used_bytes(), retained);
}
#[test]
fn compact_externally_unlinked_directory_is_not_native_retirement_or_refund_proof() {
    let mut publisher = pending_fixture();
    let budget = counter(&publisher);
    publisher.compact_start().unwrap();
    let path = publisher.collection_disk_directory().unwrap().to_path_buf();
    std::fs::remove_dir(&path).unwrap(); // Fixture interference, not native close.
    let before = budget.budget().used_bytes();
    assert!(publisher.compact_retire().is_err());
    assert!(publisher.compact_retire().is_err());
    assert_eq!(publisher.compact.as_ref().unwrap().custody.as_ref().unwrap()
        .directory.pending_state_for_tests(), (true, true, true, false));
    assert_eq!(budget.budget().used_bytes(), before);
    let retained = assert_failed_directory_charge_survives_drop(publisher, &budget);
    assert!(!path.exists());
    assert_eq!(budget.budget().used_bytes(), retained);
}
#[test]
fn compact_collection_failure_does_not_implicitly_drop_acquired_directory() {
    let mut publisher = pending_fixture();
    let budget = counter(&publisher);
    publisher.compact_start().unwrap();
    let path = publisher.collection_disk_directory().unwrap().to_path_buf();
    let native = publisher.compact.as_deref().unwrap() as *const CompactPublisher;
    let (key, shape) = publisher.shapes().first().unwrap().clone();
    let elements = shape.iter().product::<usize>();
    let (_, _, values) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    let values = &values[&key];
    assert_eq!(values.len(), elements);
    assert!(elements > 0 && elements <= CHUNK);
    let bytes = values.iter().enumerate().flat_map(|(index, value)| {
        let value = if index == 0 { f32::NAN } else { *value as f32 / ONE as f32 };
        value.to_le_bytes()
    }).collect::<Vec<_>>();
    assert_eq!(bytes.len(), elements * 4); // Full first tensor, exact F32 framing.
    assert_eq!(&bytes[..4], &f32::NAN.to_le_bytes());
    // Actual first key, offset zero and full valid frame pass ordering/length
    // guards. Scan's first-lane conversion maps NaN to Bounds, not Binding.
    assert_eq!(publisher.append(&key, 0, &bytes).unwrap_err(), Error::Bounds.to_string());
    assert!(path.is_dir());
    assert_eq!(publisher.compact.as_deref().unwrap() as *const CompactPublisher, native);
    assert!(budget.budget().used_bytes() > observer_only_bytes()); // Same original counter.
    assert!(publisher.compact_start().is_err());
    publisher.compact_retire().unwrap();
    assert!(!path.exists());
    let retired = budget.budget().used_bytes();
    publisher.compact_retire().unwrap();
    assert_eq!(budget.budget().used_bytes(), retired);
    drop(publisher);
    assert_eq!(budget.budget().used_bytes(), observer_only_bytes());
}

#[test]
fn compact_route_requires_two_epochs_and_real_experiment_before_collection() {
    assert!(Publisher::from_compact_source_request(&[], &[], 4, 1, [2; 32], [3; 32]).is_err());
    let (config, _, _) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    let mut e: serde_json::Value = serde_json::from_slice(&experiment()).unwrap();
    e["pipeline"]["components"]["linear"]["params"]["storage"] = "expanded".into();
    assert!(Publisher::from_compact_source_request(
        &serde_json::to_vec(&e).unwrap(),
        &config,
        4,
        2,
        [2; 32],
        [3; 32]
    )
    .is_err());
}
#[test]
fn all_snapshots_include_gamma_and_actual_counter_survives_collection() {
    let (mut p, values) = fixture();
    let counter = counter(&p);
    assert_eq!(p.storage_kind(), None);
    collect(&mut p, &values);
    let c = p.compact.as_ref().unwrap();
    let Stage::Collecting(owner) = &c.stage else {
        panic!()
    };
    let state = owner.payload().unwrap();
    assert!(std::ptr::eq(counter.budget(), state.root.budget()));
    for ((key, shape), snapshot) in state.shapes.iter().zip(&state.snapshots) {
        assert_eq!(
            snapshot.encoded.size(),
            shape.iter().product::<usize>() as u64 * 8
        );
        assert_eq!(
            snapshot.raw.size(),
            shape.iter().product::<usize>() as u64 * 4
        );
        assert_eq!(
            snapshot.encoded.digest(),
            owner.manifest().tensors[key].digest
        );
    }
    assert!(owner
        .manifest()
        .tensors
        .values()
        .any(|v| v.public_q18.is_some()));
    let used = counter.budget().used_bytes();
    p.cancel();
    assert!(counter.budget().used_bytes() < used);
}
#[test]
fn conversion_error_burns_entire_collector_not_just_borrowed_scanner() {
    let (mut p, _) = fixture();
    let counter = counter(&p);
    let before = counter.budget().used_bytes();
    let key = p.shapes()[0].0.clone();
    assert!(p.append(&key, 0, &f32::NAN.to_le_bytes()).is_err());
    assert!(p.retired);
    assert!(p.compact.is_none());
    assert!(p.append(&key, 0, &0f32.to_le_bytes()).is_err());
    assert!(counter.budget().used_bytes() < before);
}
#[test]
fn wrong_order_and_incomplete_seal_never_export_executable_manifest() {
    let (mut p, _) = fixture();
    assert!(p
        .append("not-original-source", 0, &0f32.to_le_bytes())
        .is_err());
    assert!(p.manifest_checked().is_err());
    let (mut p, _) = fixture();
    assert!(p.seal(&[0, 1, 1, 2]).is_err());
    assert!(p.manifest_checked().is_err());
    assert!(p.retired);
}
#[test]
fn repeated_seal_preserves_actual_resident_sealed_owner_payload_program_and_charges() {
    let (mut publisher, values) = fixture();
    let budget = counter(&publisher);
    collect(&mut publisher, &values);
    publisher.seal(&[0, 1, 1, 2]).unwrap();
    let compact = publisher.compact.as_mut().unwrap();
    let Stage::Sealed(owner) = &compact.stage else {
        panic!("genuine fixture did not seal")
    };
    let identities = (
        owner as *const _,
        owner.program().unwrap() as *const _,
        owner.payload().unwrap() as *const _,
        Arc::as_ptr(owner.directory().unwrap()),
    );
    assert!(std::ptr::eq(budget.budget(), owner.payload().unwrap().root.budget()));
    assert_eq!(owner.program().unwrap().program().storage_kind(), "compact");
    let charged = budget.budget().used_bytes();
    assert!(charged > observer_only_bytes());
    // Exercise the narrow CompactPublisher guard directly. This does not claim
    // the outer legacy Publisher error path or consuming seal is repaired.
    for ids in [&[0, 1, 1, 2][..], &[][..]] {
        assert_eq!(compact.seal(ids).unwrap_err(), "compact publisher is not collecting");
        let Stage::Sealed(owner) = &compact.stage else {
            panic!("wrong-stage seal extracted the resident sealed owner")
        };
        assert_eq!((
            owner as *const _,
            owner.program().unwrap() as *const _,
            owner.payload().unwrap() as *const _,
            Arc::as_ptr(owner.directory().unwrap()),
        ), identities);
        assert!(std::ptr::eq(budget.budget(), owner.payload().unwrap().root.budget()));
        assert_eq!(owner.program().unwrap().program().storage_kind(), "compact");
        assert_eq!(budget.budget().used_bytes(), charged);
    }
}
#[test]
fn fallback_acceptance_repeats_original_constant_one_with_exact_bounds() {
    use crate::replicated_decoder::program::schedule_access::Kind;
    let (mut publisher, values) = fixture();
    collect(&mut publisher, &values);
    publisher.seal(&[0, 1, 1, 2]).unwrap();
    let Stage::Sealed(owner) = &publisher.compact.as_ref().unwrap().stage else {
        panic!("not sealed")
    };
    let access = owner.program().unwrap().program().schedule_access();
    let outputs = access.outputs().unwrap();
    assert_eq!(outputs.len(), 3);
    let (valid, lane) = outputs[2];
    assert_eq!(lane, 0);
    let one = access.node(valid).unwrap();
    let (anchor, right, coefficients) = one.affine().unwrap();
    assert_eq!(*right, None);
    assert_eq!(
        (coefficients.left, coefficients.right, coefficients.constant),
        (0, 0, 1)
    );
    assert_eq!(one.bounds(), Interval::new(1, 1).unwrap());
    let anchor = access.node(*anchor).unwrap();
    let root = anchor
        .lane_refs()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(root.len(), 1);
    assert_eq!(root[0].1, 0);
    let input = access.node(root[0].0).unwrap();
    assert_eq!(input.kind(), Kind::Input);
    assert_eq!(input.lanes(), 4);
    assert_eq!(anchor.bounds(), input.bounds());
    let mask = access.node(outputs[0].0).unwrap();
    assert_eq!(outputs[1], (outputs[0].0, 1));
    let (selected, repeated, shape, rescale, norm) = mask.product().unwrap();
    assert!(shape.is_none() && !rescale && norm.is_none());
    let repeated = access.node(*repeated).unwrap();
    assert_eq!(repeated.bounds(), one.bounds());
    assert_eq!(
        repeated
            .lane_refs()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
        [(valid, 0); 2]
    );
    assert_eq!(mask.bounds(), access.node(*selected).unwrap().bounds());
}
#[test]
fn genuine_seal_matches_expanded_oracle_without_production_expanded_construction() {
    let (mut p, values) = fixture();
    collect(&mut p, &values);
    p.seal(&[0, 1, 1, 2]).unwrap();
    assert_eq!(p.storage_kind(), Some("compact"));
    let manifest: Manifest = serde_json::from_slice(&p.manifest_checked().unwrap()).unwrap();
    assert_ne!(manifest.program, [0; 32]);
    let mut reference = Program::compile_with_norms(
        &manifest.config,
        4,
        2,
        &manifest.tensors,
        WeightMode::Public,
        manifest.execution,
        &manifest.norms,
    )
    .unwrap();
    let compact = {
        let Stage::Sealed(owner) = &p.compact.as_ref().unwrap().stage else {
            panic!()
        };
        let header = owner.program().unwrap().source_manifest().unwrap();
        assert_eq!(
            header.config, manifest.config,
            "first difference: original config bytes"
        );
        assert_eq!(
            header.source, manifest.source,
            "first difference: source identity"
        );
        assert_eq!(
            header.composition, manifest.composition,
            "first difference: composition identity"
        );
        assert_eq!(
            source_norms::digest(&header.norms),
            source_norms::digest(&manifest.norms),
            "first difference: canonical norms"
        );
        assert_eq!(
            program::source_binding_with_norms(&header.tensors, &header.norms),
            program::source_binding_with_norms(&manifest.tensors, &manifest.norms),
            "first difference: canonical source records"
        );
        Arc::clone(owner.program().unwrap().program())
    };
    let actual = compact.schedule_access();
    let expected = reference.schedule_access();
    assert_eq!(
        actual.source_binding().unwrap(),
        expected.source_binding().unwrap(),
        "first difference: compiled source prefix"
    );
    assert_eq!(
        actual.input_count().unwrap(),
        expected.input_count().unwrap(),
        "first difference: input prefix"
    );
    assert_eq!(
        actual.len(),
        expected.len(),
        "first difference: recipe count"
    );
    let mut first_exact_recipe_mismatch = None;
    for ordinal in 0..actual.len() {
        let a = actual.node(ordinal).unwrap();
        let b = expected.node(ordinal).unwrap();
        if matches!(
            (a.kind(), b.kind()),
            (
                program::schedule_access::Kind::GeneratedPublicValues,
                program::schedule_access::Kind::PublicValues
            )
        ) {
            // The original encoder hashes these representations identically.
            // Compare ACTUAL retained generated values to independent literals.
            let literals = b.public_values().unwrap();
            assert_eq!(actual.generated_len(ordinal).unwrap(), literals.len());
            for (index, literal) in literals.iter().enumerate() {
                assert_eq!(
                    actual.generated_element(ordinal, index).unwrap(),
                    *literal,
                    "first difference: generated/literal value at {ordinal}:{index}"
                );
            }
        } else {
            assert_eq!(a.kind(), b.kind(), "first difference: kind at {ordinal}");
        }
        assert_eq!(a.lanes(), b.lanes(), "first difference: lanes at {ordinal}");
        assert_eq!(
            a.bounds(),
            b.bounds(),
            "first difference: bounds at {ordinal}"
        );
        if !a.exact_oracle_recipe(b) && first_exact_recipe_mismatch.is_none() {
            first_exact_recipe_mismatch = Some(ordinal);
            eprintln!("first exact_oracle_recipe mismatch at {ordinal}, kind {:?}; this custody comparator uses Arc identity and returns false for unsupported families, NOT necessarily a numerical difference", a.kind());
        }
        // Real native digests, not pointer equality or a second canonical encoder.
        if let (Ok((ai, ap)), Ok((bi, bp))) = (a.tensor(), b.tensor()) {
            assert_eq!(
                (ai, ap.digest()),
                (bi, bp.digest()),
                "first difference: native tensor at {ordinal}"
            );
        }
        if let (Ok((ap, at)), Ok((bp, bt))) = (a.loop_programs(), b.loop_programs()) {
            assert_eq!(
                (ap.digest(), at.map(|p| p.digest())),
                (bp.digest(), bt.map(|p| p.digest())),
                "first difference: native full/tail at {ordinal}"
            );
        }
        if let (Ok((ai, aw, ap)), Ok((bi, bw, bp))) = (a.public_lookup(), b.public_lookup()) {
            assert_eq!(
                (ai, aw, ap.digest()),
                (bi, bw, bp.digest()),
                "first difference: native lookup at {ordinal}"
            );
        }
        if let (Ok((ai, aw, ap)), Ok((bi, bw, bp))) = (a.trie(), b.trie()) {
            assert_eq!(
                (ai, aw, ap.digest()),
                (bi, bw, bp.digest()),
                "first difference: native trie at {ordinal}"
            );
        }
        if let (Ok((ai, ap)), Ok((bi, bp))) = (a.selection(), b.selection()) {
            assert_eq!(
                (ai, ap.digest()),
                (bi, bp.digest()),
                "first difference: native selection at {ordinal}"
            );
        }
    }
    assert_eq!(
        compact.work_budget().operations(),
        reference.work_budget().operations(),
        "first difference: operation work"
    );
    assert_eq!(
        compact.work_budget().cursors(),
        reference.work_budget().cursors(),
        "first difference: work cursors"
    );
    assert_eq!(
        actual.outputs().unwrap(),
        expected.outputs().unwrap(),
        "first difference: output coordinates"
    );
    reference.bind(manifest.source, manifest.composition);
    assert_eq!(reference.digest(), manifest.program, "bound digest mismatch remains unresolved; first custody-recipe mismatch: {first_exact_recipe_mismatch:?}. If all structural checks above passed, inspect ORIGINAL canonical_prefix/finalization_prefix next; custody mismatch alone is not semantic proof.");
    let mut count = 0;
    while let Some(chunk) = p.next_chunk().unwrap() {
        for i in 0..chunk.shares[0].len() / 16 {
            let word = (0..3)
                .map(|j| {
                    u64::from_le_bytes(chunk.shares[j][i * 16..i * 16 + 8].try_into().unwrap())
                })
                .fold(0u64, u64::wrapping_add);
            assert_eq!(word, [0, 1, 1, 2][count]);
            count += 1;
        }
    }
    assert_eq!(count, 4);
}

fn actual_frames(mut p: Publisher) -> (Publisher, [Zeroizing<Vec<u8>>; 3]) {
    use crate::replicated_decoder::puma;
    let manifest: Manifest = serde_json::from_slice(&p.manifest_checked().unwrap()).unwrap();
    let program = {
        let Stage::Sealed(owner) = &p.compact.as_ref().unwrap().stage else {
            panic!()
        };
        Arc::clone(owner.program().unwrap().program())
    };
    let context = puma::Context::new(manifest.session, program.digest(), 0).unwrap();
    let runtimes = puma::prss::insecure_test_support::fresh_compound_parties(
        context,
        program.work_budget().limits().unwrap(),
    )
    .unwrap();
    let mut workers = runtimes.map(|runtime| {
        program
            .source_request_worker(runtime, manifest.session)
            .unwrap()
    });
    while let Some(chunk) = p.next_chunk().unwrap() {
        for (j, worker) in workers.iter_mut().enumerate() {
            let a = chunk.shares[j]
                .chunks_exact(16)
                .map(|r| u64::from_le_bytes(r[..8].try_into().unwrap()))
                .collect::<Vec<_>>();
            let b = chunk.shares[j]
                .chunks_exact(16)
                .map(|r| u64::from_le_bytes(r[8..].try_into().unwrap()))
                .collect::<Vec<_>>();
            worker.import(&chunk.key, &a, &b).unwrap();
        }
    }
    (p, routed_frames(workers))
}

fn routed_frames(mut workers: [crate::replicated_decoder::Worker; 3]) -> [Zeroizing<Vec<u8>>; 3] {
    use crate::replicated_decoder::Worker;
    let mut queue = Vec::new();
    for _ in 0..100_000 {
        if workers.iter().all(Worker::complete) {
            assert!(queue.is_empty());
            return workers.map(|w| w.finish_frame().unwrap());
        }
        if queue.is_empty() {
            for w in &mut workers {
                if !w.complete() {
                    let from = w.party();
                    queue.extend(
                        w.advance()
                            .unwrap()
                            .into_iter()
                            .map(|(to, f)| (from, to, f)),
                    );
                }
            }
        } else {
            for (from, to, frame) in std::mem::take(&mut queue) {
                queue.extend(
                    workers[to as usize]
                        .receive(frame.as_bytes(), from)
                        .unwrap()
                        .into_iter()
                        .map(|(next, f)| (to, next, f)),
                );
            }
        }
    }
    panic!("original tiny worker failed to complete");
}
#[test]
fn actual_original_workers_four_to_five_accept_two_final_ids() {
    let (mut p, values) = fixture();
    collect(&mut p, &values);
    p.seal(&[0, 1, 1, 2]).unwrap();
    let (p, f) = actual_frames(p);
    assert_eq!(
        p.finish_numeric_outcome([&f[0], &f[1], &f[2]]).unwrap(),
        Some(vec![1, 0])
    );
}
#[test]
fn actual_early_and_late_activation_failures_mask_all_final_ids() {
    let (late, _) = range_fixture(true, &[0, 0, 0, 0]);
    assert_expanded_safe_prefix_selects_feedback_id_one();
    // Only feedback token 1's ±1.5 embedding violates checked cap 1 here.
    let (late, f) = actual_frames(late);
    assert_eq!(opened_words(&f), [0, 0, 0]);
    assert_eq!(
        late.finish_numeric_outcome([&f[0], &f[1], &f[2]]).unwrap(),
        None
    );
    // Genuine unsafe INITIAL activation: original shares, no post-seal mutation.
    let (early, _) = range_fixture(true, &[1, 0, 0, 0]);
    let (early, f) = actual_frames(early);
    assert_eq!(opened_words(&f), [0, 0, 0]);
    assert_eq!(
        early.finish_numeric_outcome([&f[0], &f[1], &f[2]]).unwrap(),
        None
    );
}

#[test]
fn expanded_safe_prefix_selects_feedback_id_one_without_compact_seal() {
    assert_expanded_safe_prefix_selects_feedback_id_one();
}

fn assert_expanded_safe_prefix_selects_feedback_id_one() {
    // Run the one-epoch control even when the compact source-entry gate refuses.
    let (mut control, clear) = range_fixture(false, &[0, 0, 0, 0]);
    // Ordinary stream completion advances the real publisher issuance cursor.
    // The independent clear-role control below uses the same fixture inputs.
    while control.next_chunk().unwrap().is_some() {}
    let workers = crate::replicated_decoder::tests::workers(
        Arc::clone(control.program.as_ref().unwrap()),
        &clear,
    );
    let f = routed_frames(workers);
    assert_eq!(opened_words(&f), [1, 1]);
    assert_eq!(
        control
            .finish_numeric_outcome([&f[0], &f[1], &f[2]])
            .unwrap(),
        Some(vec![1])
    );
}

fn range_fixture(compact: bool, ids: &[u32; 4]) -> (Publisher, BTreeMap<String, Vec<i64>>) {
    let (config, _, _) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    let mut p = if compact {
        Publisher::from_compact_source_request(&experiment(), &config, 4, 2, [2; 32], [3; 32])
            .unwrap()
    } else {
        Publisher::new_with_policy(
            &config,
            4,
            1,
            [2; 32],
            [3; 32],
            WeightMode::Public,
            ExecutionPolicy {
                range_policy: RangePolicy::Checked,
                max_abs_activation: 1,
                ..ExecutionPolicy::default()
            },
        )
        .unwrap()
    };
    if !compact {
        p.manifest.session = [42; 32];
    } // Original expanded test-runtime session only.
    let mut values = p
        .shapes()
        .iter()
        .map(|(key, shape)| {
            let floats = if key == "model.embed_tokens.weight" {
                vec![0.25f32, -0.25, 1.5, -1.5, 0.75, -0.75]
            } else if key == "lm_head.weight" {
                vec![-0.25, 0.25, 0.25, -0.25, 0.0, 0.0]
            } else if key.contains("norm") {
                vec![1.0; shape.iter().product()]
            } else {
                vec![0.0; shape.iter().product()]
            };
            (
                key.clone(),
                floats
                    .iter()
                    .map(|v| encode_q18(&v.to_le_bytes()).unwrap())
                    .collect(),
            )
        })
        .collect::<BTreeMap<String, Vec<i64>>>();
    collect(&mut p, &values);
    p.seal(ids).unwrap();
    values.insert(
        "input.tokens".into(),
        ids.iter().map(|v| i64::from(*v)).collect(),
    );
    (p, values)
}
fn opened_words(frames: &[Zeroizing<Vec<u8>>; 3]) -> Vec<u64> {
    (73..frames[0].len())
        .step_by(8)
        .map(|offset| {
            frames.iter().fold(0u64, |s, f| {
                s.wrapping_add(u64::from_le_bytes(
                    f[offset..offset + 8].try_into().unwrap(),
                ))
            })
        })
        .collect()
}
#[test]
fn handle_is_send_sync_and_explicit_cancel_retires_sealed_payloads() {
    fn required<T: Send + Sync>() {}
    required::<Publisher>();
    let (mut p, values) = fixture();
    let counter = counter(&p);
    collect(&mut p, &values);
    p.seal(&[0, 1, 1, 2]).unwrap();
    let live = counter.budget().used_bytes();
    p.cancel();
    assert!(counter.budget().used_bytes() < live);
    assert!(p.next_chunk().is_err());
}

#[test]
fn unwind_inside_original_collection_phase_burns_and_drops_payload_without_retry() {
    let (mut p, _) = fixture();
    let counter = counter(&p);
    let c = p.compact.as_mut().unwrap();
    let Stage::Collecting(owner) = &mut c.stage else {
        panic!()
    };
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _: Result<(), Error> =
            owner.phase(c.manifest_bytes, c.collection_bytes, c.visits, |_, _, _| {
                panic!("injected collector unwind")
            });
    }));
    assert!(failed.is_err());
    assert!(owner.payload().is_err());
    let retained = counter.budget().used_bytes();
    assert!(p.seal(&[0, 1, 1, 2]).is_err());
    assert!(p.retired);
    assert!(counter.budget().used_bytes() < retained);
    // Counter release, not empirical payload-deallocation/erasure timing.
}
#[test]
fn failed_token_binding_consumes_collection_and_cannot_be_resealed() {
    let (mut p, values) = fixture();
    collect(&mut p, &values);
    assert_eq!(p.seal(&[0, 1, 1, 3]), Err(native(Error::Binding)));
    assert!(p.retired);
    assert!(p.compact.is_none());
    assert!(p.seal(&[0, 1, 1, 2]).is_err());
    assert_eq!(p.storage_kind(), None);
    assert!(p.manifest_checked().is_err());
}
