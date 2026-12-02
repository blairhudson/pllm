//! macOS-only second-frame exact-piece experiment. No traversal tariff or cap.
use super::*;
use crate::original_source;
use crate::replicated_decoder::program::source_entry::take_exact_piece_debit;
use pllm_core::public_file::{FacadeError, IoAttempt,
    public_byte_write_logical_quote_v1, public_write_logical_quote_v1};

thread_local! {
    static EXACT: RefCell<Option<Witness>> = const { RefCell::new(None) };
}

struct Witness {
    next: ReplayStep,
    paths: usize,
    first: Option<CollectedReplayCheckpoint>,
    before: Option<CollectedReplayCheckpoint>,
    after: Option<CollectedReplayCheckpoint>,
}

struct Scope;
impl Scope {
    fn arm(one_short: bool) -> Self {
        assert!(SELECTOR.with(|slot| slot.replace(Some(Mode::ExactPieceDebit { one_short }))).is_none());
        assert!(EXACT.with(|slot| slot.replace(Some(Witness {
            next: ReplayStep::RawRead(0), paths: 0, first: None, before: None, after: None,
        }))).is_none());
        assert!(take_exact_piece_debit().is_none());
        assert!(take_collected_replay_retirement().is_none());
        Self
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        SELECTOR.with(|slot| slot.set(None));
        EXACT.with(|slot| { slot.take(); });
        let _ = take_exact_piece_debit();
        let _ = take_collected_replay_retirement();
        let _ = PublicSourceImport::take_installed_typed_writer_for_tests();
    }
}

pub(super) fn active() -> bool {
    EXACT.with(|slot| slot.borrow().is_some())
}

pub(super) fn after_read(replay: &CollectedReplay<'_>, key: &str, offset: usize) -> Result<(), Error> {
    EXACT.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        if key != Q_WEIGHT && w.next == ReplayStep::RawRead(0) { return Ok(()); }
        assert_eq!(key, Q_WEIGHT);
        assert_eq!(w.next, ReplayStep::RawRead(offset), "third frame must not be reached");
        assert!(matches!(offset, 0 | CHUNK));
        PublicSourceImport::observe_installed_typed_writer_for_tests(false);
        if offset == CHUNK {
            let actual = replay.checkpoint(key)?;
            let first = w.first.as_ref().expect("real typed prefix completed");
            assert_same_installed(first, &actual);
            assert_eq!((actual.child.cursor, actual.child.offset), (first.child.cursor, CHUNK));
            assert!(actual.child.writer && actual.child.norm_scan);
            assert!(actual.child.published.is_none() && replay.installed_i64le_file(key).is_none());
            replay.arm_retirement_observation()?;
            w.before = Some(actual);
        }
        w.next = ReplayStep::Append(offset);
        Ok(())
    })
}

pub(super) fn word_path(key: &str, offset: usize, path: InstalledRowPath) {
    if key != Q_WEIGHT { return; }
    EXACT.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.next, ReplayStep::Append(offset));
        assert_eq!(path, InstalledRowPath::FixedProven);
        w.paths += 1;
    });
}

pub(super) fn after_append(replay: &CollectedReplay<'_>, key: &str, offset: usize) -> Result<(), Error> {
    if key != Q_WEIGHT { return Ok(()); }
    EXACT.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.next, ReplayStep::Append(offset));
        if offset == 0 {
            let frame = PublicSourceImport::take_installed_typed_writer_for_tests().unwrap();
            let actual = replay.checkpoint(key)?;
            let digest: [u8; 32] = Sha256::digest(vec![0u8; 96 * 96 * 8]).into();
            assert_eq!(frame.created, Some((actual.directory, (96 * 96 * 8) as u64, digest)));
            assert_eq!(frame.written, Some(("write_typed", 32_768)));
            assert_eq!(frame.finished, None);
            assert_eq!(actual.child.offset, CHUNK);
            assert!(actual.child.writer && actual.child.norm_scan && actual.child.published.is_none());
            w.first = Some(actual);
            w.next = ReplayStep::RawRead(CHUNK);
            return Ok(());
        }
        assert_eq!(offset, CHUNK);
        w.after = Some(replay.checkpoint(key)?);
        w.next = ReplayStep::Reached;
        // Stop through the armed guard, never traverse or publish the third frame.
        Err(Error::Retired)
    })
}

#[test]
fn installed_i64le_exact_piece_second_full_frame_pays_one_actual_proposal_or_retires() {
    const WORK: u64 = 32_769;
    // Only authorization's actual proposal is paid here. Encode/hash, setup,
    // views, controls, fixture prefill, native work and retirement aren't a new
    // whole-append quote, activation or funding authority.
    // Independent old policies, not reimplemented write-view/scalar formulae.
    let digest = public_byte_write_logical_quote_v1(32_768).unwrap();
    let scalar = public_write_logical_quote_v1(32_768).unwrap();
    let digest_work = digest.helper_calls + digest.visits + digest.potential_bytes;
    let scalar_work = scalar.helper_calls + scalar.visits + scalar.potential_bytes;
    assert!(WORK < digest_work && digest_work < scalar_work);
    for one_short in [false, true] {
        let _probe = collected_header_probe::Scope::arm();
        retire_after(replay_publisher(96), |publisher| {
            publisher.compact_start().unwrap();
            feed_replay_fixture(publisher, QFixture::SignedZero, Publisher::append_compact_typed).unwrap();
            assert_eq!(owner(publisher).manifest().tensors[Q_WEIGHT].shape, [96, 96]);
            let _scope = Scope::arm(one_short);
            collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
            let result = publisher.seal(&[0, 1, 1, 2]);
            assert_eq!(result, Err(if one_short { Error::Binding } else { Error::Retired }.to_string()));
            let debit = take_exact_piece_debit().expect("actual Core exact-piece proposal");
            assert_eq!(debit.proposal, IoAttempt::Write { bytes: 32_768, logical_offset: 32_768 });
            let (used, limit, burned) = debit.before;
            assert!(!burned);
            assert_eq!(limit - used, WORK - u64::from(one_short));
            let frame = PublicSourceImport::take_installed_typed_writer_for_tests().unwrap();
            EXACT.with(|slot| {
                let slot = slot.borrow();
                let w = slot.as_ref().unwrap();
                assert_eq!(w.paths, 2);
                let before = w.before.as_ref().expect("genuine retained second Q frame");
                assert!(before.child.files > 0);
                assert_eq!(before.child.rows, (0, 0, 0, 0, 0));
                let retired_offset = if one_short {
                    assert_eq!(debit.debit, Err(original_source::Error::Work));
                    assert_eq!(debit.after, (used, limit, true));
                    assert!(matches!(debit.write, Err(FacadeError::Authorization(original_source::Error::Work))));
                    assert_eq!(frame, InstalledTypedWriterFrame::default());
                    assert_eq!(w.next, ReplayStep::Append(CHUNK));
                    assert!(w.after.is_none());
                    CHUNK
                } else {
                    assert_eq!(debit.debit, Ok(()));
                    assert_eq!(debit.after, (limit, limit, false));
                    assert!(debit.write.is_ok(), "typed exact-piece result: {:?}", debit.write);
                    assert_eq!(frame, InstalledTypedWriterFrame {
                        written: Some(("write_exact_piece_authorized_for_tests", 32_768)),
                        ..InstalledTypedWriterFrame::default()
                    });
                    assert_eq!(w.next, ReplayStep::Reached);
                    let after = w.after.as_ref().unwrap();
                    assert_same_installed(before, after);
                    assert_eq!((after.child.cursor, after.child.offset), (before.child.cursor, 8192));
                    assert_eq!(after.child.rows, (0, 0, 0, 0, 0));
                    assert!(after.child.writer && after.child.norm_scan && after.child.published.is_none());
                    assert_eq!(after.child.remaining, before.child.remaining);
                    assert_eq!(after.child.files, before.child.files);
                    8192
                };
                check_full_q_replay_retirement(before, retired_offset);
            });
            assert!(publisher.manifest().is_err());
            assert!(matches!(publisher.compact.as_deref().unwrap().stage, Stage::Retired));
        });
    }
}
