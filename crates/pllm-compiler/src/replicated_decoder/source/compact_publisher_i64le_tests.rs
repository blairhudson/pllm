//! Source/test-only vertical slice. No PagedMatrix or graph/share eligibility.
use super::*;
use crate::replicated_decoder::program::source_entry::take_i64le_refusal;
use crate::replicated_decoder::public_source::{replay_frame_digest_quote, replay_frame_scratch_quote};
use pllm_core::public_file::PublicFileFinishError;
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super::super) enum Mode {
    Publish, MissingPrefix, Commitment,
    #[cfg(target_os = "macos")]
    ExactPieceDebit { one_short: bool },
    #[cfg(unix)]
    Eof,
}

#[cfg(unix)]
#[path = "compact_publisher_i64le_eof_tests.rs"]
mod eof;

#[cfg(target_os = "macos")]
#[path = "compact_publisher_exact_piece_debit_tests.rs"]
mod exact_piece;

thread_local! {
    static SELECTOR: Cell<Option<Mode>> = const { Cell::new(None) };
    static WITNESS: RefCell<Option<ByteWitness>> = const { RefCell::new(None) };
}

struct ByteWitness {
    before: Option<CollectedReplayCheckpoint>,
    second: Option<CollectedReplayCheckpoint>,
    after: Option<CollectedReplayCheckpoint>,
    paths: Vec<InstalledRowPath>,
    borrowed: bool,
    o_append: Option<(CollectedReplayCheckpoint, usize)>,
    o_after: Option<CollectedReplayCheckpoint>,
    o_paths: Vec<(usize, InstalledRowPath)>,
}

struct ByteScope;
impl ByteScope {
    fn arm(mode: Mode, borrowed: bool) -> Self {
        assert!(SELECTOR.with(|slot| slot.replace(Some(mode))).is_none());
        assert!(WITNESS.with(|slot| slot.replace(Some(ByteWitness {
            before: None, second: None, after: None, paths: Vec::new(),
            borrowed, o_append: None, o_after: None, o_paths: Vec::new(),
        }))).is_none());
        assert!(take_i64le_refusal().is_none());
        assert!(take_collected_replay_retirement().is_none());
        Self
    }
}
impl Drop for ByteScope {
    fn drop(&mut self) {
        SELECTOR.with(|slot| slot.set(None));
        WITNESS.with(|slot| { slot.take(); });
        let _ = PublicSourceImport::take_installed_typed_writer_for_tests();
        let _ = take_i64le_refusal();
        let _ = take_collected_replay_retirement();
    }
}

pub(in super::super::super) fn select() -> Option<Mode> {
    SELECTOR.with(|slot| slot.take())
}

pub(in super::super::super) fn rows(mode: Mode) -> CollectedReplayRows {
    match mode {
        #[cfg(target_os = "macos")]
        Mode::ExactPieceDebit { one_short } =>
            CollectedReplayRows::FixedTryProofI64LeExactPieceDebit { target: Q_WEIGHT, one_short },
        _ => CollectedReplayRows::FixedTryProofI64Le,
    }
}

pub(in super::super::super) fn reaches_eof(mode: Mode) -> bool {
    match mode {
        #[cfg(unix)]
        Mode::Eof => true,
        _ => false,
    }
}

pub(in super::super::super) fn at_eof(
    mode: Mode, state: &Collection, replay: &CollectedReplay<'_>,
) -> Result<(), Error> {
    #[cfg(unix)]
    if reaches_eof(mode) { return eof::at_eof(state, replay); }
    let _ = (mode, state, replay);
    Ok(())
}

pub(in super::super::super) fn after_read(
    replay: &CollectedReplay<'_>, mode: Mode, key: &str, offset: usize,
) -> Result<(), Error> {
    #[cfg(target_os = "macos")]
    if let Mode::ExactPieceDebit { .. } = mode {
        return exact_piece::after_read(replay, key, offset);
    }
    #[cfg(unix)]
    if reaches_eof(mode) { return eof::after_read(replay, key, offset); }
    if borrowed_o(key) { return o_after_read(replay, key, offset); }
    if key != Q_WEIGHT { return Ok(()); }
    let actual = replay.checkpoint(key)?;
    PublicSourceImport::observe_installed_typed_writer_for_tests(
        offset == CHUNK && mode == Mode::MissingPrefix,
    );
    WITNESS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        if offset == 0 {
            assert!(!actual.child.writer && actual.child.published.is_none());
            w.before = Some(actual);
        } else {
            assert_eq!(offset, CHUNK);
            assert_same_installed(w.before.as_ref().unwrap(), &actual);
            assert_eq!(actual.child.rows, QFixture::NonzeroCarry.carry());
            assert!(actual.child.writer && actual.child.norm_scan);
            assert!(actual.child.published.is_none());
            replay.arm_retirement_observation()?;
            w.second = Some(actual);
        }
        Ok(())
    })
}

pub(in super::super::super) fn corrupt_frame(
    mode: Mode, key: &str, offset: usize, bytes: &[u8],
) -> Option<Vec<u8>> {
    if mode != Mode::Commitment || key != Q_WEIGHT || offset != 0 { return None; }
    let mut corrupt = bytes.to_vec();
    // Coordinate 0: +1 -> -1 Q18, both inside authenticated [-128, 1].
    // The old coordinate CHUNK changed -128 -> +128, exceeding upper=1
    // and failing "public source coefficient/range differs" before the hash.
    // Only the F32 sign changes; every absolute row/block certificate survives.
    let positive = 1.0f32 / ONE as f32;
    assert_eq!(&corrupt[..4], &positive.to_le_bytes());
    assert_eq!(positive.to_bits(), QFixture::NonzeroCarry.raw(0).to_bits());
    corrupt[3] ^= 0x80;
    assert_eq!(&corrupt[..4], &(-positive).to_le_bytes());
    assert_eq!(corrupt[3] ^ bytes[3], 0x80);
    assert_eq!(&corrupt[..3], &bytes[..3]);
    assert_eq!(&corrupt[4..], &bytes[4..]);
    Some(corrupt)
}

pub(in super::super::super) fn word_path(key: &str, offset: usize, path: InstalledRowPath) {
    #[cfg(target_os = "macos")]
    if exact_piece::active() { return exact_piece::word_path(key, offset, path); }
    #[cfg(unix)]
    if eof::active() { return eof::word_path(key, offset, path); }
    if borrowed_o(key) {
        WITNESS.with(|slot| {
            let mut slot = slot.borrow_mut();
            let w = slot.as_mut().unwrap();
            assert!(w.o_append.is_some(), "path must belong to bracketed installed append");
            assert_eq!(path, if offset == 0 {
                InstalledRowPath::BorrowedProven
            } else {
                assert_eq!(offset, CHUNK);
                InstalledRowPath::BorrowedPlainFallback
            });
            w.o_paths.push((offset, path));
        });
    }
    if key == Q_WEIGHT {
        WITNESS.with(|slot| slot.borrow_mut().as_mut().unwrap().paths.push(path));
    }
}

pub(in super::super::super) fn after_append(
    replay: &CollectedReplay<'_>, key: &str, offset: usize,
    raw: &RawSnapshot, encoded: &EncodedSnapshot,
) -> Result<(), Error> {
    #[cfg(target_os = "macos")]
    if exact_piece::active() { return exact_piece::after_append(replay, key, offset); }
    #[cfg(unix)]
    if eof::active() { return eof::after_append(replay, key, offset); }
    if borrowed_o(key) { return o_after_append(replay, key, offset); }
    if key != Q_WEIGHT { return Ok(()); }
    let frame = PublicSourceImport::take_installed_typed_writer_for_tests().unwrap();
    let expected = QFixture::NonzeroCarry.file();
    let actual = replay.checkpoint(key)?;
    WITNESS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        let before = w.before.as_ref().unwrap();
        assert_same_installed(before, &actual);
        assert_eq!(frame.written, Some(("write_typed", if offset == 0 { CHUNK * 8 } else { 260 * 8 })));
        assert!(!frame.replace_prefix);
        if offset == 0 {
            assert_eq!(frame.created, Some((actual.directory, expected.1, expected.0)));
            assert_eq!(frame.finished, None);
            assert_eq!((actual.child.cursor, actual.child.offset), (before.child.cursor, CHUNK));
            assert_eq!(actual.child.rows, QFixture::NonzeroCarry.carry());
            assert_eq!(actual.child.remaining, before.child.remaining);
            assert_eq!(actual.child.files, before.child.files);
            assert!(actual.child.writer && actual.child.norm_scan);
            assert!(replay.installed_i64le_file(key).is_none());
            return Ok(());
        }
        assert_eq!(offset, CHUNK);
        assert_eq!(frame.created, None);
        assert_eq!(frame.finished, Some(Ok(())));
        assert_eq!(actual.child.published, Some(expected));
        assert_eq!((actual.child.cursor, actual.child.offset), (before.child.cursor + 1, 0));
        assert!(!actual.child.writer && !actual.child.norm_scan);
        assert_eq!(actual.child.rows, (0, 0, 0, 0, 0));
        assert_eq!(actual.child.remaining + 1, before.child.remaining);
        assert_eq!(actual.child.files, before.child.files + 1);
        let file = replay.installed_i64le_file(key).expect("opaque digest-only publication");
        assert_eq!((file.digest(), file.size()), expected);
        assert_eq!((encoded.digest(), encoded.size()), expected);
        #[cfg(unix)]
        {
            let identity = |backing: pllm_core::public_file::FileBacking| (backing.device, backing.file);
            let output = identity(file.backing().unwrap().unwrap());
            assert_ne!(output, identity(raw.backing().unwrap().unwrap()));
            assert_ne!(output, identity(encoded.backing().unwrap().unwrap()));
        }
        #[cfg(not(unix))]
        let _ = raw;
        for (start, count) in [(0, CHUNK), (CHUNK, 260)] {
            let mut output = vec![0; count * 8];
            let mut collector = vec![0; count * 8];
            file.read((start * 8) as u64, &mut output).unwrap();
            #[cfg(unix)]
            match encoded {
                EncodedSnapshot::Legacy(file) => file.read((start * 8) as u64, &mut collector).unwrap(),
                EncodedSnapshot::Bytes(file) => file.read((start * 8) as u64, &mut collector).unwrap(),
                EncodedSnapshot::Commitment { .. } => panic!("Q fixture must retain its encoded file"),
            }
            #[cfg(not(unix))]
            encoded.read((start * 8) as u64, &mut collector).unwrap();
            assert_eq!(output, collector);
            for (i, word) in output.chunks_exact(8).enumerate() {
                assert_eq!(word, QFixture::NonzeroCarry.word(start + i));
            }
        }
        // Natural borrowed checkpoint only: no owner conversion, graph, or share.
        // Independent closed form for x = [1, ..., 66]: sum(x)=2211.
        // Row 0 flips coefficient 1; row 62 crosses the replay frame boundary,
        // with four +1s, one -128 at column 4, then -2s. Last rows are all -2.
        let input: Vec<u64> = (1..=66).collect();
        let mut output = vec![0; 66];
        let geometry = pllm_core::streamed_matrix::MatrixGeometry::new(
            1, 66, 66, pllm_core::streamed_matrix::MatrixLayout::OutputInput,
        ).unwrap();
        pllm_core::streamed_matrix::multiply_public_byte_for_tests(
            file, &[&input], &mut [&mut output], geometry,
        ).unwrap();
        let mut expected = vec![2211u64; 66];
        expected[0] = 2207;
        expected[62] = (-5022i64) as u64;
        expected[63..].fill((-4422i64) as u64);
        assert_eq!(output, expected);
        w.after = Some(actual);
        // Deliberate fail-closed stop while replay retirement guard remains armed.
        Err(Error::Retired)
    })
}

fn borrowed_o(key: &str) -> bool {
    key == O_WEIGHT && WITNESS.with(|slot| slot.borrow().as_ref().unwrap().borrowed)
}

// Zero O only: this installed witness makes no carry or numeric-refusal claim.
fn o_after_read(replay: &CollectedReplay<'_>, key: &str, offset: usize) -> Result<(), Error> {
    let actual = replay.checkpoint(key)?;
    assert!(!actual.child.norm_scan && actual.child.published.is_none());
    assert_eq!(actual.child.rows, (0, 0, 0, 0, 0));
    assert_eq!(actual.child.offset, offset);
    WITNESS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert!(w.before.is_none(), "O must precede Q's deliberate stop");
        assert!(w.o_append.is_none());
        if offset == 0 {
            assert!(w.o_after.is_none());
            assert!(!actual.child.writer);
        } else {
            assert_eq!(offset, CHUNK);
            let previous = w.o_after.as_ref().expect("successful O full frame");
            assert_same_installed(previous, &actual);
            assert_eq!((actual.child.cursor, actual.child.offset),
                (previous.child.cursor, previous.child.offset));
            assert_eq!(actual.child.remaining, previous.child.remaining);
            assert_eq!(actual.child.files, previous.child.files);
            assert!(actual.child.writer);
        }
        PublicSourceImport::observe_installed_typed_writer_for_tests(false);
        w.o_append = Some((actual, fixed_lane_visits_for_tests()));
    });
    Ok(())
}

fn o_after_append(replay: &CollectedReplay<'_>, key: &str, offset: usize) -> Result<(), Error> {
    let visits = fixed_lane_visits_for_tests();
    let actual = replay.checkpoint(key)?;
    let frame = PublicSourceImport::take_installed_typed_writer_for_tests().unwrap();
    let expected: ([u8; 32], u64) =
        (Sha256::digest(vec![0u8; 66 * 66 * 8]).into(), (66 * 66 * 8) as u64);
    WITNESS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        let (before, visits_before) = w.o_append.take().expect("actual append bracket");
        assert_same_installed(&before, &actual);
        let words = if offset == 0 { CHUNK } else { assert_eq!(offset, CHUNK); 260 };
        assert_eq!(visits.checked_sub(visits_before), Some(if offset == 0 { 0 } else { 260 }));
        assert_eq!(frame.written, Some(("write_typed", words * 8)));
        assert!(!frame.replace_prefix && !actual.child.norm_scan);
        assert_eq!(actual.child.rows, (0, 0, 0, 0, 0));
        if offset == 0 {
            assert_eq!(w.o_paths, [(0, InstalledRowPath::BorrowedProven)]);
            assert_eq!(frame.created, Some((actual.directory, expected.1, expected.0)));
            assert_eq!(frame.finished, None);
            assert_eq!((actual.child.cursor, actual.child.offset), (before.child.cursor, CHUNK));
            assert!(actual.child.writer && actual.child.published.is_none());
            assert_eq!(actual.child.remaining, before.child.remaining);
            assert_eq!(actual.child.files, before.child.files);
            assert!(replay.installed_i64le_file(key).is_none());
        } else {
            assert_eq!(w.o_paths, [(0, InstalledRowPath::BorrowedProven),
                (CHUNK, InstalledRowPath::BorrowedPlainFallback)]);
            assert_eq!(frame.created, None);
            assert_eq!(frame.finished, Some(Ok(())));
            assert_eq!((actual.child.cursor, actual.child.offset), (before.child.cursor + 1, 0));
            assert!(!actual.child.writer);
            assert_eq!(actual.child.published, Some(expected));
            assert_eq!(actual.child.remaining + 1, before.child.remaining);
            assert_eq!(actual.child.files, before.child.files + 1);
            let file = replay.installed_i64le_file(key).expect("actual O i64LE publication");
            assert_eq!((file.digest(), file.size()), expected);
        }
        w.o_after = Some(actual);
    });
    Ok(())
}

fn run(mode: Mode) {
    run_selected(mode, false);
}

fn run_selected(mode: Mode, borrowed: bool) {
    struct Selection(bool);
    impl Drop for Selection {
        fn drop(&mut self) {
            PublicSourceImport::select_installed_borrowed_frame_for_tests(self.0);
        }
    }
    let _selection = Selection(PublicSourceImport::select_installed_borrowed_frame_for_tests(borrowed));
    with_two_offset_fixture(QFixture::NonzeroCarry, |publisher| {
        let tensor = &owner(publisher).manifest().tensors[Q_WEIGHT];
        assert_eq!((tensor.lower, tensor.upper), (-128, 1));
        assert!(tensor.public_q18.is_none());
        if borrowed {
            let state = owner(publisher).payload().unwrap();
            let o = state.shapes.iter().position(|(key, _)| key == O_WEIGHT).unwrap();
            let q = state.shapes.iter().position(|(key, _)| key == Q_WEIGHT).unwrap();
            assert!(o < q, "real replay order must reach O before Q stops");
            let manifest = owner(publisher).manifest();
            let tensor = &manifest.tensors[O_WEIGHT];
            assert_eq!(tensor.shape, [66, 66]);
            assert_eq!((tensor.lower, tensor.upper), (0, 0));
            assert!(tensor.public_q18.is_none());
            assert!(!manifest.norms.contains_key(O_WEIGHT));
            assert!(tensor.row_l1.is_some() || tensor.row_squared_norm.is_some()
                || tensor.row_l1_squared_sum.is_some());
        }
        let _scope = ByteScope::arm(mode, borrowed);
        collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
        let ((result, digests), scratch) = replay_frame_scratch_quote::capture(|| {
            replay_frame_digest_quote::capture(|| publisher.seal(&[0, 1, 1, 2]))
        });
        assert_eq!(result, Err(if mode == Mode::Publish { Error::Retired } else { Error::Binding }.to_string()));
        WITNESS.with(|slot| {
            let slot = slot.borrow();
            let w = slot.as_ref().unwrap();
            if borrowed {
                assert!(w.o_append.is_none());
                assert_eq!(w.o_paths, [(0, InstalledRowPath::BorrowedProven),
                    (CHUNK, InstalledRowPath::BorrowedPlainFallback)]);
                let o = w.o_after.as_ref().expect("O completed before Q's deliberate stop");
                assert_eq!(o.child.offset, 0);
                assert!(!o.child.writer && !o.child.norm_scan);
                assert!(o.child.published.is_some());
                assert!(o.child.cursor <= w.before.as_ref().unwrap().child.cursor);
            }
            assert_eq!(w.paths, [if borrowed {
                // Live norm scan excludes borrowed arrays, not the installed row
                // proof. Norms remain checked/scanned; row arithmetic stays plain.
                InstalledRowPath::BorrowedPlainFallback
            } else { InstalledRowPath::FixedProven }; 2]);
            let second = w.second.as_ref().expect("real second raw frame");
            let q_scratch: Vec<_> = scratch.iter()
                .filter(|event| event.cursor == second.child.cursor).collect();
            assert_eq!(q_scratch.len(), 2, "one scratch initialization per Q frame");
            for (event, (offset, zero_bytes)) in q_scratch.into_iter().zip([(0, 32_768), (CHUNK, 2_080)]) {
                assert_eq!(event.offset, offset);
                assert_eq!(event.quote.zero_bytes, zero_bytes);
                assert_eq!((event.quote.reserve_exact_calls, event.quote.resize_calls), (1, 1));
            }
            let q_digests: Vec<_> = digests.iter()
                .filter(|event| event.cursor == second.child.cursor).collect();
            assert_eq!(q_digests.len(), 2, "full and tail hash even on later refusal");
            let mut expected = Sha256::new();
            for (event, (offset, words)) in q_digests.into_iter().zip([(0, CHUNK), (CHUNK, 260)]) {
                for index in offset..offset + words {
                    let word = if mode == Mode::Commitment && index == 0 {
                        (-1i64).to_le_bytes()
                    } else {
                        QFixture::NonzeroCarry.word(index)
                    };
                    expected.update(word);
                }
                assert_eq!(event.offset, offset);
                assert_eq!(event.quote.input_bytes, (words * 8) as u64);
                assert_eq!(event.quote.work.helper_calls, 1);
                assert_eq!(event.prefix_digest, <[u8; 32]>::from(expected.clone().finalize()));
            }
            let trace = take_collected_replay_retirement().expect("guard retirement");
            assert_eq!(trace.retirements, 1);
            let entering = trace.before_child.unwrap();
            let retired = trace.after_child.unwrap();
            for hold in [trace.at_fault, entering, retired] {
                assert_eq!((hold.outer, hold.root, hold.directory),
                    (second.outer, second.root, Some(second.directory)));
                assert_eq!(hold.imports, (second.imports.0, second.imports.1, second.imports.2, true));
            }
            assert_eq!(trace.at_fault.entry, entering.entry);
            assert!(entering.entry.unwrap().3 && !entering.child_empty);
            assert!(retired.child_empty && retired.entry.is_none());
            assert_eq!(retired.terminals, (entering.terminals.0 + 1, entering.terminals.1 + 1));
            let (empty, used, terminals) = trace.after_outer.unwrap();
            assert!(empty && used < retired.used);
            assert_eq!(terminals, retired.terminals);
            if mode == Mode::Publish {
                assert!(w.after.is_some());
                assert!(take_i64le_refusal().is_none());
                assert_eq!(entering.publications, trace.at_fault.publications + 1);
            } else {
                assert!(w.after.is_none());
                let (diagnostic, failed) = take_i64le_refusal().expect("installed child still present on refusal");
                assert_eq!(diagnostic, if mode == Mode::MissingPrefix { "" } else {
                    "public source digest differs"
                }, "unexpected earlier refusal; installed child state: {failed:?}");
                // Both child identities are genuinely captured. Outer identity is
                // independently checked against the retirement observations above.
                assert_eq!(failed.pending, second.child.pending);
                assert_eq!(failed.entry, second.child.entry);
                assert_eq!(failed.sponsor, second.child.sponsor);
                assert!(failed.published.is_none() && !failed.norm_scan);
                assert_eq!(failed.offset, 4356);
                assert_eq!(failed.cursor, second.child.cursor);
                assert_eq!(failed.files, second.child.files);
                assert_eq!(failed.rows, (0, 254, 0, 16632, 386860));
                assert_eq!(entering.publications, trace.at_fault.publications);
                let writer = PublicSourceImport::take_installed_typed_writer_for_tests().unwrap();
                assert_eq!(writer.written, Some(("write_typed", 260 * 8)));
                if mode == Mode::MissingPrefix {
                    assert_eq!(writer.finished, Some(Err(PublicFileFinishError::ContentMismatch)));
                    assert_eq!(writer.created, Some((second.directory, 4356 * 8, QFixture::NonzeroCarry.file().0)));
                    assert!(!failed.writer);
                    assert_eq!(failed.remaining + 1, second.child.remaining);
                } else {
                    assert_eq!(writer.finished, None, "independent importer commitment rejects before writer finish");
                    assert!(writer.created.is_none() && !writer.replace_prefix);
                    assert!(failed.writer);
                    assert_eq!(failed.remaining, second.child.remaining);
                }
            }
        });
        assert!(publisher.manifest().is_err());
        let compact = publisher.compact.as_deref().unwrap();
        assert!(matches!(compact.stage, Stage::Retired));
        assert!(matches!(compact.custody.as_ref().unwrap().state, CompactDirectoryState::Failed));
    });
}

#[test]
fn installed_i64le_borrowed_selector_keeps_actual_norm_scan_on_plain_row_fallback() {
    run_selected(Mode::Publish, true);
}

#[test]
fn installed_i64le_multiframe_publication_has_independent_digest_only_backing() {
    run(Mode::Publish);
}

#[test]
fn installed_i64le_missing_writer_prefix_fails_typed_finish_without_publication() {
    run(Mode::MissingPrefix);
}

#[test]
fn installed_i64le_replay_commitment_rejects_before_writer_finish() {
    run(Mode::Commitment);
}
