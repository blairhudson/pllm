//! Source definitions only until parent runs ordinary tests. No seal/issuer bypass.
use super::*;
use pllm_core::public_file::{PublicFileCreateError, PublicFileFinishError,
    SnapshotDirectory, SnapshotDirectoryError, FileBacking};

fn experiment() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({"schema":"pllm.experiment.v1","name":"compact-client","pipeline":{"model":{"source":"original-tiny-source"},"components":{"linear":{"component":crate::replicated_decoder::sdk::PROTOCOL,"params":{"weights":"public","range_policy":"checked","max_abs_activation":1,"storage":"compact"}}}},"deployment":{"kind":"local","root":"."},"budget":{"requests":1,"max_input_tokens":4,"max_new_tokens":2}})).unwrap()
}

fn with_publisher(body: impl FnOnce(&mut Publisher)) {
    let (config, _, _) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    let mut publisher = Publisher::prepare_compact_source_request(
        &experiment(), &config, 4, 2, [2; 32], [3; 32]).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(&mut publisher)));
    let retirement = publisher.compact_retire();
    match result {
        Ok(()) => retirement.unwrap(),
        Err(panic) => {
            assert!(retirement.is_ok(), "typed fixture retirement also failed");
            std::panic::resume_unwind(panic);
        }
    }
}

fn owner(p: &Publisher) -> &SourceCollector<Collection> {
    let Stage::Collecting(owner) = &p.compact.as_ref().unwrap().stage else { panic!("not collecting") };
    owner
}
fn owner_mut(p: &mut Publisher) -> &mut SourceCollector<Collection> {
    let Stage::Collecting(owner) = &mut p.compact.as_mut().unwrap().stage else { panic!("not collecting") };
    owner
}

fn compare(a: &Publisher, b: &Publisher) {
    let a = owner(a);
    let b = owner(b);
    let x = a.payload().unwrap();
    let y = b.payload().unwrap();
    assert_eq!((x.cursor, x.offset), (y.cursor, y.offset));
    assert_eq!(x.gamma.as_ref().map(|g| g.as_slice()), y.gamma.as_ref().map(|g| g.as_slice()));
    assert_eq!(x.norms.is_some(), y.norms.is_some());
    assert_eq!(a.manifest().norms, b.manifest().norms);
    assert_eq!(a.manifest().tensors.len(), b.manifest().tensors.len());
    for (key, tensor) in &a.manifest().tensors {
        let other = &b.manifest().tensors[key];
        assert_eq!(tensor.shape, other.shape);
        assert_eq!((tensor.lower, tensor.upper, tensor.digest),
            (other.lower, other.upper, other.digest));
        assert_eq!(tensor.public_q18, other.public_q18);
        assert_eq!((tensor.row_l1, tensor.row_squared_norm, tensor.row_l1_squared_sum),
            (other.row_l1, other.row_squared_norm, other.row_l1_squared_sum));
    }
    assert_eq!(x.snapshots.len(), y.snapshots.len());
    fn compare_file(a: &PublicFile, b: &PublicFile) {
        assert_eq!((a.size(), a.digest()), (b.size(), b.digest()));
        let mut av = vec![0; a.size() as usize];
        let mut bv = vec![0; b.size() as usize];
        a.read(0, &mut av).unwrap();
        b.read(0, &mut bv).unwrap();
        assert_eq!(av, bv);
    }
    for (a, b) in x.snapshots.iter().zip(&y.snapshots) {
        #[cfg(all(test, unix))]
        {
            let (RawSnapshot::Legacy(x), RawSnapshot::Legacy(y)) = (&a.raw, &b.raw)
                else { panic!("ordinary routes must retain legacy raw files"); };
            compare_file(x, y);
        }
        #[cfg(not(all(test, unix)))]
        compare_file(&a.raw, &b.raw);
        compare_file(legacy_encoded(&a.encoded), legacy_encoded(&b.encoded));
    }
}

#[test]
fn typed_entry_real_phase_multiframe_snapshots_norms_gamma_and_last_wins_match_legacy() {
    with_publisher(|legacy| with_publisher(|typed| {
        legacy.compact_start().unwrap();
        typed.compact_start().unwrap();
        // Genuine construction provenance, not a caller-supplied owner-kind flag.
        for p in [&*legacy, &*typed] {
            let o = owner(p);
            let directory: Arc<dyn SnapshotDirectory> = Arc::clone(o.directory()) as Arc<dyn SnapshotDirectory>;
            assert!(Arc::ptr_eq(&directory, &o.payload().unwrap().directory));
        }
        let (_, _, values) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
        let shapes = legacy.shapes().to_vec();
        assert_eq!(shapes, typed.shapes());
        for (key, shape) in shapes {
            let values = &values[&key];
            assert_eq!(values.len(), shape.iter().product::<usize>());
            // Use real phase to seed displaced tensor/norm values. Actual typed
            // append must replace these, not a test implementation of insertion.
            for p in [&mut *legacy, &mut *typed] {
                let previous = SourceTensor { shape: vec![1], lower: -1, upper: -1,
                    digest: [7; 32], public_q18: Some(vec![-1]), row_l1: None,
                    row_squared_norm: None, row_l1_squared_sum: None };
                owner_mut(p).phase(0, 0, 1, |state, records, _| {
                    records.tensors.insert(key.clone(), previous);
                    if let Some(&(r, c, b)) = state.requests.get(&key) {
                        let mut norm = source_norms::BlockScan::new(r, c, b)?;
                        norm.append(0, &vec![0; r * c])?;
                        records.norms.insert(key.clone(), norm.finish()?);
                    }
                    Ok(())
                }).unwrap();
            }
            for (offset, value) in values.iter().enumerate() {
                let bytes = (*value as f32 / ONE as f32).to_le_bytes();
                legacy.append(&key, offset, &bytes).unwrap();
                typed.append_compact_typed(&key, offset, &bytes).unwrap();
                compare(legacy, typed);
            }
            if let Some(&(r, c, b)) = owner(typed).payload().unwrap().requests.get(&key) {
                let coefficients: Vec<_> = values.iter().map(|v| {
                    let f32_value = *v as f32 / ONE as f32;
                    (f32_value * ONE as f32) as i64
                }).collect();
                let mut expected = source_norms::BlockScan::new(r, c, b).unwrap();
                expected.append(0, &coefficients).unwrap();
                assert_eq!(owner(typed).manifest().norms[&key], expected.finish().unwrap());
            }
        }
        assert_eq!(owner(typed).payload().unwrap().cursor, typed.shapes().len());
        assert!(!owner(typed).manifest().norms.is_empty());
        assert!(owner(typed).manifest().tensors.values().any(|t| t.public_q18.is_some()));
    }));
}

#[test]
fn typed_entry_returned_refusals_cancel_retained_owner_without_refund_claim() {
    for fault in 0..7 {
        with_publisher(|p| {
            let (key, _) = p.shapes()[0].clone();
            let identity = p.compact.as_deref().unwrap() as *const CompactPublisher;
            if fault != 0 { p.compact_start().unwrap(); }
            let bad_float = f32::NAN.to_le_bytes();
            let good = 0f32.to_le_bytes();
            let (name, offset, bytes): (&str, usize, &[u8]) = match fault {
                1 => ("wrong-key", 0, &good),
                2 => (&key, 1, &good),
                3 => (&key, 0, &[]),
                4 => (&key, 0, &good[..3]),
                5 => (&key, 0, &bad_float),
                6 => {
                    p.compact.as_mut().unwrap().visits = u64::MAX;
                    (&key, 0, &good)
                }
                _ => (&key, 0, &good),
            };
            assert_eq!(p.append_compact_typed(name, offset, bytes),
                Err(if fault >= 5 { Error::Bounds } else { Error::Binding }));
            assert_eq!(p.compact.as_deref().unwrap() as *const CompactPublisher, identity);
            assert!(matches!(p.compact.as_ref().unwrap().custody.as_ref().unwrap().state,
                CompactDirectoryState::Failed));
            // Readiness/work overflow bypass phase. Outer checked still calls
            // cancel; retained custody keeps their actual collection alive.
            if fault == 0 || fault == 6 { assert!(owner(p).payload().is_ok()); }
            else {
                assert!(owner(p).payload().is_err());
                assert!(owner(p).manifest().tensors.is_empty());
                assert!(owner(p).manifest().norms.is_empty());
            }
        });
    }
}

#[test]
fn typed_compact_entry_work_overflow_bypasses_its_own_failure_block_and_wrong_stage_does_not() {
    with_publisher(|p| {
        p.compact_start().unwrap();
        let c = p.compact.as_mut().unwrap();
        c.visits = u64::MAX;
        assert_eq!(c.append_typed("ignored", 0, &[0; 4]), Err(Error::Bounds));
        assert!(matches!(c.custody.as_ref().unwrap().state, CompactDirectoryState::Started));
        assert!(matches!(&c.stage, Stage::Collecting(o) if o.payload().is_ok()));
        c.stage = Stage::Retired;
        assert_eq!(c.append_typed("ignored", 0, &[0; 4]), Err(Error::Binding));
        assert!(matches!(c.custody.as_ref().unwrap().state, CompactDirectoryState::Failed));
    });
}

#[test]
fn typed_absent_compact_is_binding_and_checked_cancels_without_noncompact_fallback() {
    let mut p = Publisher::empty(None, None);
    assert!(!p.retired);
    assert_eq!(p.append_compact_typed("ignored", 0, &[0; 4]), Err(Error::Binding));
    assert!(p.retired);
    assert!(p.compact.is_none());
}

#[test]
fn typed_checked_failure_retires_genuine_nonretained_compact_owner() {
    let (config, _, _) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
    let mut p = Publisher::from_compact_source_request(&experiment(), &config,
        4, 2, [2; 32], [3; 32]).unwrap();
    assert!(!p.compact.as_ref().unwrap().retained());
    assert_eq!(p.append_compact_typed("wrong-key", 0, &[0; 4]), Err(Error::Binding));
    assert!(p.compact.is_none());
    assert!(p.retired);
}

#[cfg(feature = "lifecycle-test-support")]
#[test]
fn typed_checked_absent_compact_preserves_actual_raw_host_early_return() {
    let mut p = Publisher::test_raw_prepare_fixture().unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let before = p.test_raw_snapshot().unwrap();
        assert_eq!(p.append_compact_typed("ignored", 0, &[0; 4]), Err(Error::Binding));
        assert!(p.has_raw_host());
        assert!(!p.retired);
        assert_eq!(p.test_raw_snapshot().unwrap(), before);
    }));
    assert!(p.raw_begin_retire().unwrap());
    p.raw_retire().unwrap();
    if let Err(panic) = result { std::panic::resume_unwind(panic); }
}

#[test]
fn typed_apply_then_error_or_panic_uses_real_phase_retirement_not_outer_checked() {
    for unwind in [false, true] {
        with_publisher(|p| {
            p.compact_start().unwrap();
            let key = p.shapes()[0].0.clone();
            let bytes = 0f32.to_le_bytes();
            let c = p.compact.as_mut().unwrap();
            let Stage::Collecting(o) = &mut c.stage else { unreachable!() };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                o.phase::<()>(c.manifest_bytes, c.collection_bytes, c.visits * 5,
                    |state, records, original| {
                        append_apply_typed(&key, 0, &bytes)(state, records, original)?;
                        if unwind { panic!("post-apply phase unwind") }
                        Err(Error::Binding)
                    })
            }));
            if unwind { assert!(result.is_err()); }
            else { assert_eq!(result.unwrap(), Err(Error::Binding)); }
            assert!(o.payload().is_err());
            assert!(o.manifest().tensors.is_empty());
            assert!(o.manifest().norms.is_empty());
            // Wrapper panic is AFTER typed apply, not inside typed outer entry.
            // No feed probe or private header/guard-order observation claimed.
            assert!(matches!(c.custody.as_ref().unwrap().state, CompactDirectoryState::Started));
        });
    }
}

#[test]
fn typed_fixed_bridges_and_actual_closure_layouts_have_no_string_error_abi() {
    for e in [PublicFileCreateError::Bounds, PublicFileCreateError::DirectoryPolicy,
        PublicFileCreateError::Io, PublicFileCreateError::ObservationUnsupported,
        PublicFileCreateError::Directory(SnapshotDirectoryError::Unsupported)] {
        assert_eq!(typed_create_error(e), Error::Bounds);
    }
    for e in [PublicFileFinishError::Closed, PublicFileFinishError::ContentMismatch] {
        assert_eq!(typed_finish_error(e), Error::Bounds);
    }
    let key = String::from("borrowed-key");
    let bytes = [0; 4];
    let legacy = append_apply(&key, 3, &bytes);
    let typed = append_apply_typed(&key, 3, &bytes);
    assert_eq!(std::mem::size_of_val(&legacy), std::mem::size_of_val(&typed));
    assert_eq!(std::mem::align_of_val(&legacy), std::mem::align_of_val(&typed));
    assert_eq!(std::mem::size_of_val(&legacy), size_of::<(&str, usize, &[u8])>());
    fn no_drop<T>(_: &T) { assert!(!std::mem::needs_drop::<T>()); }
    no_drop(&legacy);
    no_drop(&typed);
    assert!(!std::mem::needs_drop::<Result<(), Error>>());
    assert!(!std::mem::needs_drop::<PublicFileCreateError>());
    assert!(!std::mem::needs_drop::<PublicFileFinishError>());
}

#[test]
fn typed_creation_rejects_default_unsupported_without_legacy_fallback() {
    struct LegacyOnly(std::path::PathBuf);
    impl SnapshotDirectory for LegacyOnly {
        fn path(&self) -> &std::path::Path { &self.0 }
        fn check_file(&self, _: FileBacking) -> Result<(), String> {
            panic!("typed creation must not call legacy check_file")
        }
    }
    let directory = tempfile::tempdir().unwrap();
    let owner: Arc<dyn SnapshotDirectory> = Arc::new(LegacyOnly(directory.path().to_owned()));
    assert_eq!(PublicFileWriter::new_computed_in_typed(8, owner).err(),
        Some(PublicFileCreateError::Directory(SnapshotDirectoryError::Unsupported)));
}

#[test]
fn typed_real_entry_encoded_then_raw_creation_failures_never_use_legacy_directory_check() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Refuse {
        genuine: Arc<dyn SnapshotDirectory>, calls: AtomicUsize, fail_at: usize,
    }
    impl SnapshotDirectory for Refuse {
        fn path(&self) -> &std::path::Path { self.genuine.path() }
        fn check_file(&self, _: FileBacking) -> Result<(), String> { panic!("legacy check") }
        fn check_file_typed(&self, file: FileBacking) -> Result<(), SnapshotDirectoryError> {
            self.genuine.check_file_typed(file)?;
            if self.calls.fetch_add(1, Ordering::SeqCst) + 1 == self.fail_at {
                Err(SnapshotDirectoryError::Unavailable)
            } else { Ok(()) }
        }
    }
    for fail_at in [1, 2] {
        with_publisher(|p| {
            p.compact_start().unwrap();
            let key = p.shapes()[0].0.clone();
            // Explicit test policy injection, NOT production owner provenance.
            // Successful production owner path is checked separately above.
            let policy = Arc::new(Refuse { genuine: Arc::clone(&owner(p).payload().unwrap().directory),
                calls: AtomicUsize::new(0), fail_at });
            owner_mut(p).phase(0, 0, 1, |state, _, _| {
                state.directory = Arc::clone(&policy) as Arc<dyn SnapshotDirectory>;
                Ok(())
            }).unwrap();
            assert_eq!(p.append_compact_typed(&key, 0, &0f32.to_le_bytes()), Err(Error::Bounds));
            assert_eq!(policy.calls.load(Ordering::SeqCst), fail_at);
            assert!(owner(p).payload().is_err());
            assert!(owner(p).manifest().tensors.is_empty());
        });
    }
}

#[test]
fn typed_real_entry_partial_scan_writer_finish_digest_and_root_refusals() {
    for fault in 0..7 {
        with_publisher(|p| {
            p.compact_start().unwrap();
            let (key, shape) = p.shapes()[0].clone();
            let elements = shape.iter().product::<usize>();
            assert!(elements >= 2 && elements <= CHUNK);
            if fault == 0 {
                let bytes: Vec<_> = [0f32, f32::NAN].into_iter().flat_map(f32::to_le_bytes).collect();
                assert_eq!(p.append_compact_typed(&key, 0, &bytes), Err(Error::Bounds));
            } else if fault == 6 {
                let (config, _, _) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
                let other = SourceHeaderEntry::begin(&experiment(), &config, 4, 2,
                    [4; 32], [5; 32], [6; 32]).unwrap();
                let other_root = other.clone_collection_budget().unwrap();
                owner_mut(p).phase(0, 0, 1, |state, _, _| { state.root = other_root; Ok(()) }).unwrap();
                assert_eq!(p.append_compact_typed(&key, 0, &0f32.to_le_bytes()), Err(Error::Binding));
            } else {
                p.append_compact_typed(&key, 0, &1f32.to_le_bytes()).unwrap();
                owner_mut(p).phase(0, 0, 1, |state, _, _| {
                    match fault {
                        1 => state.norms = Some(source_norms::BlockScan::new(1, 1, 1)?),
                        2 => state.writer = Some(PublicFileWriter::new_computed(1).unwrap()),
                        3 => state.writer = Some(PublicFileWriter::new_computed((elements * 8 + 8) as u64).unwrap()),
                        4 => state.raw_writer = Some(PublicFileWriter::new_computed((elements * 4 + 4) as u64).unwrap()),
                        5 => state.writer = Some(PublicFileWriter::new_computed(((elements - 1) * 8) as u64).unwrap()),
                        _ => unreachable!(),
                    }
                    Ok(())
                }).unwrap();
                let bytes: Vec<_> = (1..elements).flat_map(|_| 2f32.to_le_bytes()).collect();
                assert_eq!(p.append_compact_typed(&key, 1, &bytes),
                    Err(if fault == 5 { Error::Binding } else { Error::Bounds }));
            }
            assert!(owner(p).payload().is_err());
            assert!(owner(p).manifest().tensors.is_empty());
            assert!(owner(p).manifest().norms.is_empty());
        });
    }
    // Deterministic state/policy seams above do not execute allocator failure,
    // gamma exact-capacity refusal, insertion allocation unwind or snapshot
    // growth unwind. Those remain census/model obligations, not coverage claims.
}

#[test]
fn generic_observable_payload_real_phase_error_unwind_and_admission_refusal() {
    use std::{cell::Cell, rc::Rc};
    struct Observed {
        dropped: Rc<Cell<bool>>,
        root: OwnedBudget,
        directory: Arc<program::source_entry::snapshot_directory::OwnedSnapshotDirectory>,
    }
    impl Drop for Observed {
        fn drop(&mut self) {
            // Generic payload observation only. Header/charges remain live;
            // exact same-Collection private guard/map ordering needs owner probe.
            assert!(self.root.budget().used_bytes() > 0);
            assert!(self.directory.path().is_dir());
            assert!(!self.dropped.replace(true));
        }
    }
    for mode in 0..3 {
        let (config, _, _) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
        let header = SourceHeaderEntry::begin(&experiment(), &config, 4, 2,
            [1; 32], [2; 32], [3; 32]).unwrap();
        let root = header.clone_collection_budget().unwrap();
        let directory = Arc::clone(header.directory());
        let dropped = Rc::new(Cell::new(false));
        let mut collector = header.collect(0, 0, 1, |_, records| {
            records.tensors.insert("observed".to_owned(), SourceTensor {
                shape: vec![1], lower: 0, upper: 0, digest: [7; 32],
                public_q18: Some(vec![0]), row_l1: None,
                row_squared_norm: None, row_l1_squared_sum: None,
            });
            let mut norm = source_norms::BlockScan::new(1, 1, 1)?;
            norm.append(0, &[0])?;
            records.norms.insert("observed".to_owned(), norm.finish()?);
            Ok(Observed { dropped: Rc::clone(&dropped), root, directory })
        }).unwrap();
        assert_eq!(collector.manifest().tensors.len(), 1);
        assert_eq!(collector.manifest().norms.len(), 1);
        let called = Cell::new(false);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            collector.phase::<()>(0, if mode == 2 { usize::MAX } else { 0 }, 1,
                |_, _, _| {
                    called.set(true);
                    if mode == 1 { panic!("generic real-phase unwind") }
                    Err(Error::Binding)
                })
        }));
        assert_eq!(called.get(), mode != 2);
        assert!(dropped.get());
        assert!(collector.payload().is_err());
        assert!(collector.manifest().tensors.is_empty());
        assert!(collector.manifest().norms.is_empty());
        if mode == 1 { assert!(result.is_err()); }
        else { assert_eq!(result.unwrap(), Err(if mode == 2 { Error::Bounds } else { Error::Binding })); }
    }
}

// Independent pre-extraction definitions captured from the scoped file reads,
// not reconstructed from emitters or a guessed Git baseline. Whitespace outside
// literals and comments are not tokens. Calls/expressions/order remain exact.
// Source-token-normalized comparison, not compiler expansion proof.
pub(super) fn lexical(text: &str) -> String {
    let mut result = String::new();
    let mut chars = text.chars().peekable();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        if quoted {
            result.push(c);
            if c == '\\' { result.push(chars.next().unwrap()); }
            else if c == '"' { quoted = false; }
        } else if c == '"' {
            quoted = true;
            result.push(c);
        } else if c == '/' && chars.peek() == Some(&'/') {
            for c in chars.by_ref() { if c == '\n' { break; } }
        } else if !c.is_whitespace() { result.push(c); }
    }
    result
}

fn emitter(source: &str, name: &str, substitutions: &[(&str, &str)]) -> String {
    let marker = format!("macro_rules! {name} {{");
    let rest = source.split_once(&marker).unwrap().1;
    let body = rest.split_once("=> {").unwrap().1.split_once("\n    };\n}").unwrap().0;
    let mut body = body.to_owned();
    let mut substitutions = substitutions.to_vec();
    substitutions.sort_by_key(|(from, _)| std::cmp::Reverse(from.len()));
    for (from, to) in substitutions { body = body.replace(from, to); }
    assert!(!body.contains('$'));
    body
}

fn function(source: &str, signature: &str) -> String {
    let start = source.find(signature).unwrap();
    let open = start + source[start..].find('{').unwrap();
    // All compared definitions have braces only in Rust blocks, not literals.
    let mut depth = 0;
    for (i, c) in source[open..].char_indices() {
        if c == '{' { depth += 1; }
        if c == '}' {
            depth -= 1;
            if depth == 0 { return lexical(&source[start..open + i + 1]); }
        }
    }
    panic!("unterminated function")
}

// Exactly one lexical leaf expansion, never recursive macro/cfg interpretation.
fn expand_word_prefix(source: &str, body: &str, invocation: &str,
    substitutions: &[(&str, &str)]) -> String {
    let expected = lexical(stringify! {
        macro_rules! encode_and_append_norm {
            ($value:ident, $raw:ident, $encode:path, $scan:ident, $norms:expr,
             $offset:ident, $i:ident, $norm_append:ident, $norm_error:expr) => {
                let $value = $encode($raw)?;
                if let Some($scan) = $norms {
                    $scan.$norm_append($offset + $i, std::slice::from_ref(&$value))
                        .map_err($norm_error)?;
                }
            };
        }
    });
    let source_tokens = lexical(source);
    assert_eq!(source_tokens.matches("macro_rules!encode_and_append_norm{").count(), 1);
    assert_eq!(source_tokens.matches(&expected).count(), 1);
    assert!(source_tokens.contains(&format!("{expected}pub(super)useencode_and_append_norm;")));
    let body = lexical(body);
    let invocation = lexical(invocation);
    assert_eq!(body.matches("encode_and_append_norm!").count(), 1);
    assert_eq!(body.matches(&invocation).count(), 1);
    let expanded = emitter(source, "encode_and_append_norm", substitutions);
    body.replacen(&invocation, &lexical(&expanded), 1)
}

#[test]
fn ordinary_live_word_prefixes_expand_to_frozen_whole_function_tokens() {
    let source = include_str!("../source.rs");
    let public = include_str!("../public_source.rs");
    for text in [source, public] {
        assert_eq!(lexical(text).matches("encode_and_append_norm!(").count(), 1);
    }
    let public_append = crate::replicated_decoder::public_source::ordinary_append_source(public);
    for (text, signature, invocation, loop_start, successor, encoder, borrow, frozen) in [
        (source, "pub fn append(&mut self, key: &str, offset: usize, data: &[u8]) -> Result<(), String>",
         stringify! { encode_and_append_norm!(value, raw, encode_q18, scan, &mut self.norm_scan,
             offset, i, append, |e| e.to_string()); },
         "for (i, raw) in data.chunks_exact(4).enumerate() {",
         "if !self.values[self.cursor].is_empty() {", "encode_q18", "&mut self.norm_scan",
         "71c657a5cfac3e7b1ea0dcfbeac8c3db723a68e300d7340f994cd3d84122c9e1"),
        (public_append.as_str(), "pub fn append(&mut self, key: &str, offset: usize, bytes: &[u8]) -> Result<(), String>",
         stringify! { super::source::encode_and_append_norm!(value, raw, super::source::encode_q18,
             scan, &mut pending.norm_scan, offset, i, append, |e| e.to_string()); },
         "for (i, (raw, out)) in bytes.chunks_exact(4).zip(encoded.chunks_exact_mut(8)).enumerate() {",
         "if value < tensor.lower", "super::source::encode_q18", "&mut pending.norm_scan",
         "6986ca8a91a6cb096509b47d70505727fddca6d6d0f0de1dfa533f4e1c5e726f"),
    ] {
        let body = function(text, signature);
        let reached = lexical(&format!("{loop_start}{invocation}{successor}"));
        assert_eq!(body.matches(&reached).count(), 1);
        let expanded = expand_word_prefix(source, &body, invocation, &[
            ("$value", "value"), ("$raw", "raw"), ("$encode", encoder), ("$scan", "scan"),
            ("$norms", borrow), ("$offset", "offset"), ("$i", "i"),
            ("$norm_append", "append"), ("$norm_error", "|e| e.to_string()")]);
        let expanded = if signature.contains("bytes: &[u8]") {
            expand_public_row_adds(public, &expanded)
        } else { expanded };
        // Frozen from complete pre-step-2 function tokens, not an emitter baseline.
        assert_eq!(format!("{:x}", Sha256::digest(expanded.as_bytes())), frozen);
    }
}

// Exactly the three historical checked additions, in original row-update
// order. No recursive/general macro expansion and no changed hash baseline.
fn expand_public_row_adds(source: &str, body: &str) -> String {
    let arm = "(checked,$left:expr,$right:expr,$error:literal)=>{";
    let expected = format!("{arm}$left.checked_add($right).ok_or($error)?}};");
    let tokens = lexical(source);
    assert_eq!(tokens.matches("macro_rules!row_add{").count(), 1);
    assert_eq!(tokens.matches(&expected).count(), 1);
    let leaf = tokens.split_once("macro_rules!row_add{").unwrap().1
        .strip_prefix(arm).unwrap().split_once("};").unwrap().0;
    let mut body = lexical(body);
    assert_eq!(body.matches("row_add!(").count(), 3);
    let mut previous = 0;
    for (left, right, error) in [
        ("pending.row_sum", "value.unsigned_abs()", "\"public row bound overflow\""),
        ("pending.row_square_sum", "u128::from(value.unsigned_abs()).pow(2)", "\"public row square bound overflow\""),
        ("pending.row_l1_squared_sum", "u128::from(pending.row_sum).pow(2)", "\"public row energy overflow\""),
    ] {
        let invocation = lexical(&format!("row_add!(checked, {left}, {right}, {error})"));
        assert_eq!(body.matches(&invocation).count(), 1);
        let position = body.find(&invocation).unwrap();
        assert!(position > previous);
        previous = position;
        let expanded = leaf.replace("$left", left).replace("$right", right).replace("$error", error);
        assert!(!expanded.contains('$'));
        body = body.replacen(&invocation, &lexical(&expanded), 1);
    }
    assert!(!body.contains("row_add!("));
    body
}

#[test]
fn typed_actual_method_and_lifecycle_bridge_items_have_fixed_error_signatures() {
    use pllm_core::public_file::{PublicFileCreateError, PublicFileFinishError, PublicWriteError};
    // Pass actual definitions under exact FnOnce bounds. No fn-pointer coercion
    // or copied closure can supply these witnesses. Factory/phase/FnOnce padded
    // tuples for the capturing apply are independently checked in append_quote
    // tests; these direct methods add no generic operational dispatch frame.
    macro_rules! actual {
        ($item:expr, ($($argument:ty),*), $success:ty) => {{
            fn check<F: FnOnce($($argument),*) -> Result<$success, Error>>(f: F) {
                assert_eq!(std::mem::size_of_val(&f), 0);
                assert_eq!(std::mem::align_of::<F>(), 1);
                assert!(!std::mem::needs_drop::<F>());
                assert!(!std::mem::needs_drop::<Result<std::convert::Infallible, Error>>());
                assert_eq!(std::mem::needs_drop::<Result<$success, Error>>(),
                    std::mem::needs_drop::<$success>());
                assert_eq!(std::mem::needs_drop::<std::ops::ControlFlow<
                    Result<std::convert::Infallible, Error>, $success>>(),
                    std::mem::needs_drop::<$success>());
            }
            check($item);
        }};
    }
    actual!(Publisher::append_compact_typed, (&mut Publisher, &str, usize, &[u8]), ());
    actual!(Publisher::checked_typed::<()>, (&mut Publisher, Result<(), Error>), ());
    actual!(CompactPublisher::append_typed, (&mut CompactPublisher, &str, usize, &[u8]), ());
    actual!(Scan::new_typed, (usize, Option<usize>), Scan);
    actual!(Scan::append_typed, (&mut Scan, usize, &[u8], &mut PublicFileWriter,
        Option<&mut [i64]>, Option<&mut source_norms::BlockScan>), ());
    actual!(Scan::finish_typed, (Scan), super::super::compact_publisher_scan::Summary);
    actual!(encode_q18_typed, (&[u8]), i64);
    fn bridge<E, F: FnOnce(E) -> Error>(f: F) {
        assert_eq!(std::mem::size_of_val(&f), 0);
        assert_eq!(std::mem::align_of::<F>(), 1);
        assert!(!std::mem::needs_drop::<F>() && !std::mem::needs_drop::<E>());
    }
    bridge::<PublicFileCreateError, _>(typed_create_error);
    bridge::<PublicFileFinishError, _>(typed_finish_error);
    bridge::<PublicWriteError, _>(payload_raw_callback());
    fn create<F: FnOnce(u64, Arc<dyn SnapshotDirectory>) -> Result<PublicFileWriter, PublicFileCreateError>>(f: F) {
        assert_eq!(std::mem::size_of_val(&f), 0);
        assert_eq!(std::mem::align_of::<F>(), 1);
        assert!(!std::mem::needs_drop::<F>());
    }
    fn finish<F: FnOnce(PublicFileWriter) -> Result<PublicFile, PublicFileFinishError>>(f: F) {
        assert_eq!(std::mem::size_of_val(&f), 0);
        assert_eq!(std::mem::align_of::<F>(), 1);
        assert!(!std::mem::needs_drop::<F>());
    }
    // Native signatures/layout witnesses only: imported lifecycle bodies and
    // directory/backing/hash/cleanup contracts remain unresolved.
    create(PublicFileWriter::new_computed_in_typed);
    finish(PublicFileWriter::finish_typed);
}

#[test]
fn legacy_encoder_scanner_apply_and_entry_tokens_match_independent_pre_extraction_definitions() {
    let source = include_str!("../source.rs");
    let scan = include_str!("compact_publisher_scan.rs");
    let compact = include_str!("compact_publisher.rs");
    // Bind substitutions to the actual legacy instantiations, independently of
    // emitter implementation. A changed invocation cannot pass this comparison.
    for (text, invocation) in [
        (source, stringify! { emit_encode_q18!(encode_q18, String,
            "invalid float32 source word", "replicated Q18 source range".into()); }),
        (source, stringify! { emit_encode_q18!(encode_q18_typed, Error, Error::Bounds, Error::Bounds); }),
        (source, stringify! { emit_checked!(checked, String); }),
        (scan, stringify! { emit_scan!(new, append, finish, String, encode_q18,
            compact_norm_error, compact_write_error, append, "invalid compact source scan shape".into(),
            "retired compact source scan".into(), "invalid ordered replicated source frame".into(),
            "public row bound overflow", "public row square bound overflow", "public row energy overflow",
            "incomplete compact source scan".into()); }),
        (compact, stringify! { emit_append_apply!(append_apply, new, append, finish,
            [.map_err(allocation)], new_computed_in, allocation, finish, allocation, [], legacy_append_raw); }),
        (compact, stringify! { emit_append_apply!(append_apply_typed, new_typed, append_typed,
            finish_typed, [], new_computed_in_typed, typed_create_error, finish_typed,
            typed_finish_error, [typed_append_retirement_checkpoint], legacy_append_raw); }),
        (compact, stringify! { emit_compact_append!(append, String,
            "compact acquisition not ready".into(), "compact frame work overflow",
            "compact publisher is not collecting".into(), append_apply, [.map_err(native)]); }),
    ] {
        assert!(lexical(text).contains(&lexical(invocation)));
    }
    let encoder = emitter(source, "emit_encode_q18", &[
        ("$name", "encode_q18"), ("$error", "String"),
        ("$width", "\"invalid float32 source word\""),
        ("$range", "\"replicated Q18 source range\".into()")]);
    let delegate = stringify! {
        Ok(encode_q18_word!(raw, "invalid float32 source word", "replicated Q18 source range".into()))
    };
    let encoder = lexical(&encoder);
    assert_eq!(encoder, lexical(&format!(
        "pub(super) fn encode_q18(raw: &[u8]) -> Result<i64, String> {{ {delegate} }}")));
    let typed_encoder = emitter(source, "emit_encode_q18", &[
        ("$name", "encode_q18_typed"), ("$error", "Error"),
        ("$width", "Error::Bounds"), ("$range", "Error::Bounds")]);
    assert_eq!(lexical(&typed_encoder), lexical(stringify! {
        pub(super) fn encode_q18_typed(raw: &[u8]) -> Result<i64, Error> {
            Ok(encode_q18_word!(raw, Error::Bounds, Error::Bounds))
        }
    }));
    // Undo only the exact block-expression boundary and move Ok back to the
    // cast for comparison with the original callable body below.
    let word = lexical(&emitter(source, "encode_q18_word", &[
        ("$raw", "raw"), ("$width", "\"invalid float32 source word\""),
        ("$range", "\"replicated Q18 source range\".into()"),
    ]));
    let statements = word.strip_prefix('{').unwrap().strip_suffix("scaledasi64}").unwrap();
    let encoder = encoder.replacen(&lexical(delegate), &format!("{statements}Ok(scaledasi64)"), 1);
    assert_eq!(encoder, lexical(stringify! {
        pub(super) fn encode_q18(raw: &[u8]) -> Result<i64, String> {
            let value = f32::from_le_bytes(raw.try_into().map_err(|_| "invalid float32 source word")?);
            let scaled = value * ONE as f32;
            if !scaled.is_finite() || scaled.abs() > (1u64 << 40) as f32 {
                return Err("replicated Q18 source range".into());
            }
            Ok(scaled as i64)
        }
    }));
    let checked = emitter(source, "emit_checked", &[("$name", "checked"), ("$error", "String")]);
    assert_eq!(lexical(&checked), lexical(stringify! {
        fn checked<T>(&mut self, result: Result<T, String>) -> Result<T, String> {
            if result.is_err() { self.cancel(); }
            result
        }
    }));
    // Only these two exact live digest nodes and the pinned scratch selector
    // seam below differ from the frozen scanner.
    // Legacy invocation above has no frame_digest: retain the LE word update,
    // omit the frame-tail update. Pin both nodes once and in loop/writer order.
    let word_hash = "if !(false $(|| $frame_digest)?) {
                self.hash.update(word);
            }";
    let frame_hash = "if false $(|| $frame_digest)? {
            self.hash.update(&encoded[..bytes.len() * 2]);
        }";
    let scan_body = scan.split_once("macro_rules! emit_scan {").unwrap().1
        .split_once("=> {").unwrap().1.split_once("\n    };\n}").unwrap().0;
    let production = scan.split("\n#[cfg(test)]\nmod bounded_scan_tests").next().unwrap();
    let production = lexical(production);
    assert_eq!(production.matches("encode_and_append_norm!(").count(), 1);
    assert_eq!(production.matches("emit_scan!(").count(), 4);
    // Check actual invocations, not the macro matcher (which names scratch).
    // Even the dormant frame-digest specialization in this region must retain
    // the original stack owner; no production specialization may select reuse.
    for (start, _) in production.match_indices("emit_scan!(") {
        let invocation = production[start..].split_once(");").unwrap().0;
        assert!(!invocation.contains("scratch="));
    }
    for invocation in [
        stringify! { emit_scan!(new_typed, append_typed, finish_typed, Error, encode_q18_typed,
            compact_norm_error_typed, compact_write_error_typed, append,
            Error::Bounds, Error::Bounds, Error::Bounds, Error::Bounds,
            Error::Bounds, Error::Bounds, Error::Bounds); },
        stringify! { emit_scan!(new_bounded_typed, append_bounded_typed, finish_bounded_typed,
            Error, encode_q18_typed, compact_norm_error_typed, compact_write_error_typed,
            append_exact, Error::Bounds, Error::Bounds, Error::Bounds, Error::Bounds,
            Error::Bounds, Error::Bounds, Error::Bounds); },
        stringify! { emit_scan!(new_frame_digest_typed, append_frame_digest_typed,
            finish_frame_digest_typed, Error, encode_q18_typed, compact_norm_error_typed,
            compact_write_error_typed, append, Error::Bounds, Error::Bounds, Error::Bounds,
            Error::Bounds, Error::Bounds, Error::Bounds, Error::Bounds, frame_digest = true); },
    ] {
        assert_eq!(production.matches(&lexical(invocation)).count(), 1);
    }
    for node in [word_hash, frame_hash] {
        assert_eq!(lexical(scan_body).matches(&lexical(node)).count(), 1);
    }
    // Expand only this exact default selector, never arbitrary helper bodies.
    // Pin BOTH arms so replacing the allocation below cannot hide a change to
    // the actual default owner or the test-only borrowed guard.
    let scratch_selector = stringify! {
        macro_rules! scan_encoded {
            () => { Zeroizing::new([0u8; ENCODED_BYTES]) };
            ($scratch:ident) => { $scratch.borrow_frame() };
        }
    };
    assert_eq!(lexical(scan).matches(&lexical(scratch_selector)).count(), 1);
    let scratch_argument = "$($scratch: &mut ScratchSlot<'_>,)?";
    let scratch_allocation = "scan_encoded!($($scratch)?)";
    for node in [scratch_argument, scratch_allocation] {
        assert_eq!(lexical(scan_body).matches(&lexical(node)).count(), 1);
    }
    assert!(lexical(scan_body).contains(&lexical(&format!(
        "encoded[i * 8..i * 8 + 8].copy_from_slice(&word);
         {word_hash}
         self.lower = self.lower.min(value);"
    ))));
    assert!(lexical(scan_body).contains(&lexical(&format!(
        "}} }} }}
         {frame_hash}
         writer.write_typed(&encoded[..bytes.len() * 2]).map_err($write_error)?;"
    ))));
    let invocation = stringify! {
        encode_and_append_norm!(value, raw, $encode, scan, norms.as_mut(),
            offset, i, $norm_append, $norm_error);
    };
    let reached = lexical(&format!(
        "for (i, raw) in bytes.chunks_exact(4).enumerate() {{ {invocation}
         if let Some(g) = gamma.as_mut() {{ g[offset + i] = value; }}
         let word = value.to_le_bytes();"));
    assert_eq!(lexical(scan_body).matches(&reached).count(), 1);
    let expanded_scan = expand_word_prefix(source, scan_body, invocation, &[
        ("$value", "value"), ("$raw", "raw"), ("$encode", "encode_q18"), ("$scan", "scan"),
        ("$norms", "norms.as_mut()"), ("$offset", "offset"), ("$i", "i"),
        ("$norm_append", "append"), ("$norm_error", "compact_norm_error")]);
    // Only the exact legacy specialization is compared to the independent body.
    let expanded_scan = scan.replacen(scan_body, &expanded_scan, 1);
    let scanner = emitter(&expanded_scan, "emit_scan", &[
        (&lexical(word_hash), "self.hash.update(word);"), (&lexical(frame_hash), ""),
        (&lexical(scratch_argument), ""),
        (&lexical(scratch_allocation), "Zeroizing::new([0u8; ENCODED_BYTES])"),
        ("$new", "new"), ("$append", "append"), ("$finish", "finish"),
        ("$error", "String"), ("$encode", "encode_q18"),
        ("$norm_error", "compact_norm_error"), ("$write_error", "compact_write_error"),
        ("$norm_append", "append"),
        ("$shape", "\"invalid compact source scan shape\".into()"),
        ("$retired", "\"retired compact source scan\".into()"),
        ("$frame", "\"invalid ordered replicated source frame\".into()"),
        ("$row", "\"public row bound overflow\""),
        ("$square", "\"public row square bound overflow\""),
        ("$energy", "\"public row energy overflow\""),
        ("$incomplete", "\"incomplete compact source scan\".into()")]);
    let before = stringify! {
        pub(super) fn new(elements: usize, columns: Option<usize>) -> Result<Self, String> {
            if elements == 0 || columns.is_some_and(|c| c == 0 || elements % c != 0) {
                return Err("invalid compact source scan shape".into());
            }
            Ok(Self { elements, columns, offset: 0, hash: Sha256::new(),
                lower: i64::MAX, upper: i64::MIN, row_sum: 0, row_l1: 0,
                row_square_sum: 0, row_squared_norm: 0, row_l1_squared_sum: 0, retired: false, })
        }
        pub(super) fn append(
            &mut self, offset: usize, bytes: &[u8], writer: &mut PublicFileWriter,
            mut gamma: Option<&mut [i64]>, mut norms: Option<&mut source_norms::BlockScan>,
        ) -> Result<(), String> {
            if self.retired { return Err("retired compact source scan".into()); }
            self.retired = true;
            if offset != self.offset || bytes.is_empty() || bytes.len() > CHUNK * 4
                || bytes.len() % 4 != 0
                || offset.checked_add(bytes.len() / 4).is_none_or(|end| end > self.elements)
                || gamma.as_ref().is_some_and(|g| g.len() != self.elements)
            { return Err("invalid ordered replicated source frame".into()); }
            let mut encoded = Zeroizing::new([0u8; ENCODED_BYTES]);
            for (i, raw) in bytes.chunks_exact(4).enumerate() {
                let value = encode_q18(raw)?;
                if let Some(scan) = norms.as_mut() {
                    scan.append(offset + i, std::slice::from_ref(&value)).map_err(compact_norm_error)?;
                }
                if let Some(g) = gamma.as_mut() { g[offset + i] = value; }
                let word = value.to_le_bytes();
                encoded[i * 8..i * 8 + 8].copy_from_slice(&word);
                self.hash.update(word);
                self.lower = self.lower.min(value);
                self.upper = self.upper.max(value);
                if let Some(columns) = self.columns {
                    self.row_sum = self.row_sum.checked_add(value.unsigned_abs()).ok_or("public row bound overflow")?;
                    self.row_square_sum = self.row_square_sum.checked_add(u128::from(value.unsigned_abs()).pow(2))
                        .ok_or("public row square bound overflow")?;
                    if (offset + i + 1) % columns == 0 {
                        self.row_l1 = self.row_l1.max(self.row_sum);
                        self.row_l1_squared_sum = self.row_l1_squared_sum.checked_add(u128::from(self.row_sum).pow(2))
                            .ok_or("public row energy overflow")?;
                        self.row_squared_norm = self.row_squared_norm.max(self.row_square_sum);
                        self.row_sum = 0;
                        self.row_square_sum = 0;
                    }
                }
            }
            writer.write_typed(&encoded[..bytes.len() * 2]).map_err(compact_write_error)?;
            self.offset += bytes.len() / 4;
            self.retired = false;
            Ok(())
        }
        pub(super) fn finish(mut self) -> Result<Summary, String> {
            if self.retired || self.offset != self.elements || self.row_sum != 0 || self.row_square_sum != 0 {
                return Err("incomplete compact source scan".into());
            }
            self.retired = true;
            Ok(Summary { lower: self.lower, upper: self.upper, digest: self.hash.finalize().into(),
                row_l1: self.columns.map(|_| self.row_l1),
                row_squared_norm: self.columns.map(|_| self.row_squared_norm),
                row_l1_squared_sum: self.columns.map(|_| self.row_l1_squared_sum), })
        }
    };
    for signature in ["pub(super) fn new(", "pub(super) fn append(", "pub(super) fn finish("] {
        // stringify! may insert spaces between tokens. Locate functions after
        // whitespace normalization, but never normalize expressions or literals.
        let signature = lexical(signature);
        assert_eq!(function(&lexical(&scanner), &signature), function(&lexical(before), &signature));
    }
    // Only the exact hygienic optional nodes may disappear for legacy [] and
    // its empty extra argument list. No general cfg stripping or generated baseline.
    // Pin the physical matcher as well as BOTH actual invocations above.
    assert!(lexical(compact).contains(&lexical(stringify! {
        ($name:ident, $scan_new:ident, $scan_append:ident, $scan_finish:ident,
         [$($scan_map:tt)*], $create:ident, $create_error:ident,
         $finish:ident, $finish_error:ident, [$($checkpoint:ident)?],
         $raw:ident $(, $($arg:ident : $arg_ty:ty),+)?)
    })));
    let optional_checkpoint = "$(#[cfg(test)] $checkpoint(state);)?";
    assert_eq!(lexical(compact).matches(&lexical(optional_checkpoint)).count(), 1);
    // Expand only the actual selected legacy arms. The independent expected
    // append body below remains frozen, including create/write/finish order.
    let compact_tokens = lexical(compact);
    let raw = compact_tokens.split_once("macro_rules!legacy_append_raw{").unwrap().1
        .split_once("#[cfg(all(test,unix))]").unwrap().0;
    let arm = |matcher: &str, next: &str| {
        raw.split_once(matcher).unwrap().1.split_once(next).unwrap().0
            .strip_suffix("};").unwrap().to_owned()
    };
    let create = arm("(create,$state:ident,$elements:ident,$create:ident,$error:ident)=>{", "(write,")
        .replace("$state", "state").replace("$elements", "elements")
        .replace("$create", "new_computed_in").replace("$error", "allocation");
    let write = arm("(write,$state:ident,$offset:ident,$bytes:ident)=>{", "(finish,")
        .replace("$state", "state").replace("$bytes", "bytes");
    let finish = arm("(finish,$state:ident,$finish:ident,$error:ident)=>{", "(norm_constructor)")
        .replace("$state", "state").replace("$finish", "finish").replace("$error", "allocation");
    let norm = arm("(norm_constructor)=>{", "(retain,");
    assert_eq!(raw.split_once("(retain,$raw:ident,$encoded:ident)=>{").unwrap().1,
        "legacy_raw_pair!($raw,$encoded)};}");
    let pair = compact_tokens
        .split_once("#[cfg(not(all(test,unix)))]macro_rules!legacy_raw_pair{($raw:ident,$encoded:ident)=>{")
        .unwrap().1.split_once("};}").unwrap().0.replace("$raw", "raw").replace("$encoded", "encoded");
    let apply = emitter(compact, "emit_append_apply", &[
        (optional_checkpoint, ""),
        ("$(, $($arg: $arg_ty),+)?", ""),
        ("$raw!(create, state, elements, $create, $create_error $(, $($arg),+)?);", &create),
        ("$raw!(write, state, offset, bytes $(, $($arg),+)?);", &write),
        ("$raw!(finish, state, $finish, $finish_error $(, $($arg),+)?)", &finish),
        ("$raw!(norm_constructor)", &norm),
        ("$raw!(retain, raw, encoded)", &pair),
        ("$name", "append_apply"), ("$scan_new", "new"), ("$scan_append", "append"),
        ("$scan_finish", "finish"), ("$($scan_map)*", ".map_err(allocation)"),
        ("$create_error", "allocation"), ("$create", "new_computed_in"),
        ("$finish_error", "allocation"), ("$finish", "finish")]);
    assert_eq!(lexical(&apply), lexical(stringify! {
        fn append_apply<'a>(key: &'a str, offset: usize, bytes: &'a [u8])
            -> impl for<'s, 'r, 'o> FnOnce(
                &'s mut Collection,
                crate::replicated_decoder::program::source_entry::ingress::SourceRecords<'r>,
                &'o crate::original_source::OriginalSourcePlan,
            ) -> Result<(), Error> + 'a
        {
            move |state: &mut Collection,
                records: crate::replicated_decoder::program::source_entry::ingress::SourceRecords<'_>,
                original: &crate::original_source::OriginalSourcePlan| {
                if !std::ptr::eq(state.root.budget(), original.budget()) { return Err(Error::Binding); }
                let (name, shape) = state.shapes.get(state.cursor).ok_or(Error::Binding)?;
                if name != key || offset != state.offset { return Err(Error::Binding); }
                let elements = shape.iter().try_fold(1usize, const { shape_product_callback() })?;
                if bytes.is_empty() || bytes.len() > CHUNK * 4 || bytes.len() % 4 != 0
                    || offset.checked_add(bytes.len() / 4).is_none_or(checked_end_callback(&elements))
                { return Err(Error::Binding); }
                if offset == 0 {
                    state.scan = Some(Scan::new(elements,
                        if shape.len() == 2 { Some(shape[1]) } else { None }).map_err(allocation)?);
                    state.writer = Some(PublicFileWriter::new_computed_in(
                        (elements as u64).checked_mul(8).ok_or(Error::Bounds)?,
                        Arc::clone(&state.directory),
                    ).map_err(allocation)?);
                    state.raw_writer = Some(PublicFileWriter::new_computed_in(
                        (elements as u64).checked_mul(4).ok_or(Error::Bounds)?,
                        Arc::clone(&state.directory),
                    ).map_err(allocation)?);
                    state.gamma = if state.gamma_keys.contains(key) {
                        let values = vec_zero(elements)?;
                        if values.capacity() != elements { return Err(Error::Bounds); }
                        Some(Zeroizing::new(values))
                    } else { None };
                    state.norms = state.requests.get(key).map(const { norm_constructor_callback() }).transpose()?;
                }
                state.scan.as_mut().ok_or(Error::Binding)?.append(
                    offset, bytes, state.writer.as_mut().ok_or(Error::Binding)?,
                    state.gamma.as_mut().map(const { payload_gamma_callback() }),
                    state.norms.as_mut(),
                ).map_err(allocation)?;
                state.raw_writer.as_mut().ok_or(Error::Binding)?
                    .write_typed(bytes).map_err(const { payload_raw_callback() })?;
                state.offset = state.offset.checked_add(bytes.len() / 4).ok_or(Error::Bounds)?;
                if state.offset == elements {
                    let summary = state.scan.take().ok_or(Error::Binding)?.finish().map_err(allocation)?;
                    let encoded = state.writer.take().ok_or(Error::Binding)?.finish().map_err(allocation)?;
                    let raw = state.raw_writer.take().ok_or(Error::Binding)?.finish().map_err(allocation)?;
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
                    state.snapshots.push(Snapshot { raw, encoded });
                    state.cursor += 1;
                    state.offset = 0;
                }
                Ok(())
            }
        }
    }));
    let entry = emitter(compact, "emit_compact_append", &[
        ("$name", "append"), ("$error", "String"),
        ("$ready", "\"compact acquisition not ready\".into()"),
        ("$work", "\"compact frame work overflow\""),
        ("$stage", "\"compact publisher is not collecting\".into()"),
        ("$apply", "append_apply"), ("$($phase_map)*", ".map_err(native)")]);
    assert_eq!(lexical(&entry), lexical(stringify! {
        pub(super) fn append(&mut self, key: &str, offset: usize, bytes: &[u8]) -> Result<(), String> {
            if !self.ready() { return Err("compact acquisition not ready".into()); }
            let result = match &mut self.stage {
                Stage::Collecting(c) => c.phase(
                    self.manifest_bytes, self.collection_bytes,
                    self.visits.checked_mul(bytes.len() as u64 + 1).ok_or("compact frame work overflow")?,
                    append_apply(key, offset, bytes),
                ).map_err(native),
                _ => Err("compact publisher is not collecting".into()),
            };
            if result.is_err() {
                if let Some(custody) = &mut self.custody { custody.state = CompactDirectoryState::Failed; }
                else { self.stage = Stage::Retired; }
            }
            result
        }
    }));
}
