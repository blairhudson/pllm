//! One collected replay read boundary. Only bytes + 1 per accepted proposal
//! debit the original Pending ledger. No traversal, control, cap, or funding
//! claim; fixture prefill, append and retirement are not part of this debit.
use super::*;
#[cfg(target_os = "macos")]
use super::super::super::bounded_read;
use crate::original_source;
use crate::replicated_decoder::program::source_entry::{
    CollectedRawReadAuthorization, CollectedRawReadCredit, CollectedRawReadEvent,
    CollectedRawReadOutcome,
};
use pllm_core::public_file::{FacadeError, FileBacking};

const RAW_BYTES: usize = 16_384;
const HALF: usize = 8_192;
const WORK: u64 = 8_193;

fn fixture_q_word(i: usize) -> f32 {
    let half_words = HALF / 4;
    if (CHUNK..CHUNK + half_words).contains(&i)
        || ((CHUNK + half_words..2 * CHUNK).contains(&i) && i % 2 == 1)
    {
        -0.0
    } else {
        0.0
    }
}

fn check_fixture_frame(offset: usize, bytes: &[u8]) {
    // Independent byte pins: swapping halves or leaving either half stale
    // must fail even though every lane encodes to the same Q18 zero.
    const POS: [u8; 4] = [0, 0, 0, 0];
    const NEG: [u8; 4] = [0, 0, 0, 0x80];
    assert_eq!(bytes.len(), 16_384);
    match offset {
        0 => assert!(bytes.chunks_exact(4).all(|word| word == POS.as_slice())),
        4096 => {
            let (first, second) = bytes.split_at(8_192);
            assert!(first.chunks_exact(4).all(|word| word == NEG.as_slice()));
            for pair in second.chunks_exact(8) {
                assert_eq!(&pair[..4], POS.as_slice());
                assert_eq!(&pair[4..], NEG.as_slice());
            }
        }
        _ => panic!("unexpected Q frame at {offset}"),
    }
}

#[derive(Clone, Copy, Debug)]
pub(in super::super::super) enum Mode {
    Baseline,
    Debit(CollectedRawReadCredit),
    Bounds,
    #[cfg(target_os = "macos")]
    LegacyBaseline,
    #[cfg(target_os = "macos")]
    Bounded(CollectedRawReadCredit),
}

impl Mode {
    fn legacy(self) -> bool {
        match self {
            #[cfg(target_os = "macos")]
            Self::LegacyBaseline | Self::Bounded(_) => true,
            _ => false,
        }
    }

    fn completes(self) -> bool {
        match self {
            Self::Baseline | Self::Debit(CollectedRawReadCredit::Exact) => true,
            #[cfg(target_os = "macos")]
            Self::LegacyBaseline | Self::Bounded(CollectedRawReadCredit::Exact) => true,
            _ => false,
        }
    }
}

#[derive(Debug)]
enum ReadFailure {
    Byte(FacadeError<CollectedRawReadAuthorization>),
    #[cfg(target_os = "macos")]
    Bounded(bounded_read::ReadError<CollectedRawReadAuthorization>),
}

fn retained_address(raw: &RawSnapshot, mode: Mode) -> usize {
    match raw {
        RawSnapshot::Legacy(file) if mode.legacy() => file as *const _ as usize,
        RawSnapshot::Bytes(file) if !mode.legacy() => file as *const _ as usize,
        _ => panic!("unexpected retained raw representation: {mode:?}"),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct CheckpointFact {
    cursor: usize,
    offset: usize,
    writer: bool,
    norm_scan: bool,
    files: usize,
    remaining: usize,
    published: Option<([u8; 32], u64)>,
    rows: (u64, u64, u128, u128, u128),
    publications: usize,
}

fn checkpoint_fact(c: &CollectedReplayCheckpoint, publications: usize) -> CheckpointFact {
    let c = c.child;
    CheckpointFact {
        cursor: c.cursor, offset: c.offset, writer: c.writer, norm_scan: c.norm_scan,
        files: c.files, remaining: c.remaining, published: c.published, rows: c.rows,
        publications,
    }
}

struct Witness {
    next: ReplayStep,
    paths: usize,
    root: usize,
    directory: usize,
    ordinal: usize,
    raw_address: usize,
    raw_backing: FileBacking,
    raw_digest: [u8; 32],
    before: Option<CollectedReplayCheckpoint>,
    publications_before: Option<usize>,
    after: Option<CheckpointFact>,
    digest: Option<[u8; 32]>,
    events: Vec<CollectedRawReadEvent>,
    outcome: Option<CollectedRawReadOutcome<ReadFailure>>,
}

impl Witness {
    fn record<E>(
        &mut self, outcome: CollectedRawReadOutcome<E>, failure: impl FnOnce(E) -> ReadFailure,
    ) -> Result<(), Error> {
        let result = outcome.result.map_err(failure);
        let completed = result.is_ok();
        assert!(self.outcome.replace(CollectedRawReadOutcome {
            initial: outcome.initial, final_ledger: outcome.final_ledger, result,
        }).is_none());
        // Preserve typed errors before crossing the seal's generic boundary.
        if completed { Ok(()) } else { Err(Error::Bounds) }
    }
}

thread_local! {
    static SELECT: Cell<Option<Mode>> = const { Cell::new(None) };
    static TRACE: RefCell<Option<Witness>> = const { RefCell::new(None) };
}

struct Scope;
impl Drop for Scope {
    fn drop(&mut self) {
        SELECT.with(|slot| slot.set(None));
        TRACE.with(|slot| { slot.take(); });
        let _ = take_collected_replay_retirement();
        let _ = PublicSourceImport::take_installed_typed_writer_for_tests();
    }
}

pub(in super::super::super) fn select() -> Option<Mode> {
    SELECT.with(Cell::take)
}

pub(in super::super::super) fn read_frame(
    replay: &CollectedReplay<'_>, mode: Mode, key: &str, offset: usize,
    raw: &RawSnapshot, scratch: &mut Zeroizing<[u8; RAW_BYTES]>, bytes: usize,
) -> Result<(), Error> {
    TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        if key != Q_WEIGHT && w.next == ReplayStep::RawRead(0) {
            return raw.read_words(offset, &mut scratch[..bytes]);
        }
        assert_eq!(key, Q_WEIGHT);
        assert_eq!(w.next, ReplayStep::RawRead(offset), "read past selected frame");
        assert_eq!(bytes, RAW_BYTES);
        assert_eq!(retained_address(raw, mode), w.raw_address);
        if offset == 0 {
            return raw.read_words(offset, &mut scratch[..bytes]);
        }
        assert_eq!((offset, w.paths), (CHUNK, 1));
        let before = replay.checkpoint(key)?;
        assert_eq!((before.root, before.directory), (w.root, w.directory));
        assert_eq!((before.child.cursor, before.child.offset), (w.ordinal, CHUNK));
        assert!(before.child.writer && before.child.norm_scan);
        assert!(before.child.files > 0 && before.child.published.is_none());
        replay.arm_retirement_observation()?;
        w.before = Some(before);
        w.publications_before = Some(PublicSourceImport::key_file_publications_for_tests());

        let start = u64::try_from(offset).ok().and_then(|words| words.checked_mul(4))
            .ok_or(Error::Bounds)?;
        match (mode, raw) {
            (Mode::Baseline, _) => raw.read_words(offset, &mut scratch[..bytes]),
            (Mode::Debit(_) | Mode::Bounds, RawSnapshot::Bytes(file)) => {
                // Invalid first request in Bounds mode; Core must not authorize.
                let (start, credit) = match mode {
                    Mode::Debit(credit) => (start, credit),
                    _ => (file.size(), CollectedRawReadCredit::Exact),
                };
                let outcome = replay.read_raw_debit_for_tests(file, start, &mut scratch[..bytes], credit,
                    |event| w.events.push(event))?;
                w.record(outcome, ReadFailure::Byte)
            }
            #[cfg(target_os = "macos")]
            (Mode::LegacyBaseline, _) => raw.read_words(offset, &mut scratch[..bytes]),
            #[cfg(target_os = "macos")]
            (Mode::Bounded(credit), RawSnapshot::Legacy(file)) => {
                use pllm_core::public_file::IoAttempt;
                let outcome = replay.with_raw_read_debit_for_tests(credit, |debit| {
                    let events = RefCell::new(&mut w.events);
                    bounded_read::read_frame(file, start, bytes, scratch, &mut |attempt| {
                        let IoAttempt::Read { offset, bytes } = attempt else {
                            return Err(CollectedRawReadAuthorization::Proposal);
                        };
                        debit.pay(offset, bytes, |event| events.borrow_mut().push(event))
                    }, |offset, bytes| {
                        events.borrow_mut().push(CollectedRawReadEvent::RequestComplete { offset, bytes });
                    }).map(|_| ())
                })?;
                if outcome.result.is_err() {
                    assert!(scratch.iter().all(|&byte| byte == 0), "failed strict frame wiped");
                }
                w.record(outcome, ReadFailure::Bounded)
            }
            _ => unreachable!("retained representation checked above"),
        }
    })
}

pub(in super::super::super) fn after_read(key: &str, offset: usize, bytes: &[u8], raw: &RawSnapshot) {
    if key != Q_WEIGHT { return; }
    TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.next, ReplayStep::RawRead(offset));
        assert_eq!(raw.backing().unwrap(), Some(w.raw_backing));
        assert_eq!(raw.digest(), w.raw_digest);
        check_fixture_frame(offset, bytes);
        if offset == CHUNK {
            assert!(w.digest.replace(Sha256::digest(bytes).into()).is_none());
        }
        PublicSourceImport::observe_installed_typed_writer_for_tests(false);
        w.next = ReplayStep::Append(offset);
    });
}

pub(in super::super::super) fn word_path(key: &str, offset: usize, path: InstalledRowPath) {
    if key != Q_WEIGHT { return; }
    TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.next, ReplayStep::Append(offset));
        assert_eq!(path, InstalledRowPath::FixedProven);
        w.paths += 1;
    });
}

pub(in super::super::super) fn after_append(
    replay: &CollectedReplay<'_>, key: &str, offset: usize,
) -> Result<(), Error> {
    if key != Q_WEIGHT { return Ok(()); }
    TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.next, ReplayStep::Append(offset));
        let frame = PublicSourceImport::take_installed_typed_writer_for_tests().unwrap();
        assert_eq!(frame.created.is_some(), offset == 0);
        assert_eq!(frame.written, Some(("write_typed", CHUNK * 8)));
        assert_eq!(frame.finished, None);
        if offset == 0 {
            w.next = ReplayStep::RawRead(CHUNK);
            return Ok(());
        }
        let before = w.before.as_ref().unwrap();
        let after = replay.checkpoint(key)?;
        assert_same_installed(before, &after);
        assert_eq!((after.child.cursor, after.child.offset), (w.ordinal, 2 * CHUNK));
        assert!(after.child.writer && after.child.norm_scan && after.child.published.is_none());
        assert_eq!(after.child.files, before.child.files);
        assert_eq!(after.child.remaining, before.child.remaining);
        let publications = PublicSourceImport::key_file_publications_for_tests();
        let new_publications = publications - w.publications_before.unwrap();
        assert_eq!(new_publications, 0);
        w.after = Some(checkpoint_fact(&after, new_publications));
        w.next = ReplayStep::Reached;
        // Stop baseline and exact-credit traversal at the same real append.
        Err(Error::Retired)
    })
}

fn check_debit(w: &Witness, mode: Mode) {
    use CollectedRawReadAuthorization::Debit;
    use CollectedRawReadCredit::{Exact, FirstShort, SecondShort};
    use CollectedRawReadEvent::{Debit as Paid, RequestComplete};

    let outcome = match mode {
        Mode::Baseline => {
            assert!(w.events.is_empty() && w.outcome.is_none());
            return;
        }
        #[cfg(target_os = "macos")]
        Mode::LegacyBaseline => {
            assert!(w.events.is_empty() && w.outcome.is_none());
            return;
        }
        _ => w.outcome.as_ref().unwrap(),
    };
    let (initial_used, limit, burned) = outcome.initial;
    assert!(!burned);
    let (credit, bounded) = match mode {
        Mode::Debit(credit) => (credit, false),
        #[cfg(target_os = "macos")]
        Mode::Bounded(credit) => (credit, true),
        Mode::Bounds => {
            assert!(matches!(&outcome.result, Err(ReadFailure::Byte(FacadeError::Bounds))));
            assert!(w.events.is_empty());
            assert_eq!(outcome.final_ledger, outcome.initial);
            return;
        }
        _ => unreachable!(),
    };
    let (credit, first, second) = match credit {
        Exact => (2 * WORK, Ok(()), Some(Ok(()))),
        FirstShort => (WORK - 1, Err(original_source::Error::Work), None),
        SecondShort => (2 * WORK - 1, Ok(()), Some(Err(original_source::Error::Work))),
    };
    if mode.completes() {
        assert!(outcome.result.is_ok(), "{:?}", outcome.result);
    } else {
        let refused = match (&outcome.result, bounded) {
            (Err(ReadFailure::Byte(FacadeError::Authorization(Debit(original_source::Error::Work)))), false) => true,
            #[cfg(target_os = "macos")]
            (Err(ReadFailure::Bounded(bounded_read::ReadError::Work(Debit(original_source::Error::Work)))), true) => true,
            _ => false,
        };
        assert!(refused, "expected real work refusal, not an I/O failure: {:?}", outcome.result);
    }

    let mut events = w.events.iter();
    let mut used = limit - credit;
    assert!(used >= initial_used);
    let mut burned = false;
    for (i, result) in [Some(first), second].into_iter().flatten().enumerate() {
        let offset = (RAW_BYTES + i * HALF) as u64;
        let before = (used, limit, false);
        if result.is_ok() { used += WORK; } else { burned = true; }
        assert_eq!(events.next(), Some(&Paid {
            offset, bytes: HALF, work: WORK, before, after: (used, limit, burned), result,
        }));
        if result.is_ok() {
            assert_eq!(events.next(), Some(&RequestComplete { offset, bytes: HALF }));
        }
    }
    assert_eq!(events.next(), None, "no extra transfer, debit or retry");
    assert_eq!(outcome.final_ledger, (used, limit, burned));
}

fn run(mode: Mode) -> Option<(CheckpointFact, [u8; 32])> {
    let _probe = collected_header_probe::Scope::arm();
    let mut parity = None;
    retire_after(replay_publisher(96), |p| {
        p.compact_start().unwrap();
        feed_replay_fixture_with_q(p, fixture_q_word, |p, key, offset, bytes| {
            if mode.legacy() {
                // Ordinary collector append, not a separate raw adapter or sidecar.
                p.append(key, offset, bytes).unwrap();
                Ok(())
            } else if key == Q_WEIGHT {
                append_byte_raw_q(p, key, offset, bytes, |_, offset| offset)
            } else {
                p.append_compact_typed(key, offset, bytes)
            }
        }).unwrap();
        let state = owner(p).payload().unwrap();
        let ordinal = state.shapes.iter().position(|(key, _)| key == Q_WEIGHT).unwrap();
        assert_eq!(state.shapes[ordinal].1, [96, 96]);
        let raw = &state.snapshots[ordinal].raw;
        let raw_address = retained_address(raw, mode);
        assert_eq!(raw.size(), 96 * 96 * 4);
        let encoded = &state.snapshots[ordinal].encoded;
        let mut zero_q18 = Sha256::new();
        for _ in 0..96 * 96 {
            zero_q18.update([0u8; 8]);
        }
        let expected_q18: [u8; 32] = zero_q18.finalize().into();
        assert_eq!((encoded.size(), encoded.digest()), (96 * 96 * 8, expected_q18));
        let raw_backing = raw.backing().unwrap().unwrap();
        let encoded_backing = encoded.backing().unwrap().unwrap();
        assert_ne!((raw_backing.device, raw_backing.file), (encoded_backing.device, encoded_backing.file));
        assert!(TRACE.with(|slot| slot.replace(Some(Witness {
            next: ReplayStep::RawRead(0), paths: 0, root: state.root.budget() as *const _ as usize,
            directory: Arc::as_ptr(&state.directory) as *const () as usize, ordinal,
            raw_address, raw_backing, raw_digest: raw.digest(),
            before: None, publications_before: None, after: None, digest: None,
            events: Vec::with_capacity(4), outcome: None,
        }))).is_none());
        let _scope = Scope;
        assert!(SELECT.with(|slot| slot.replace(Some(mode))).is_none());
        collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
        let complete = mode.completes();
        let expected = if complete { Error::Retired } else { Error::Bounds };
        let seal = p.seal(&[0, 1, 1, 2]);
        assert_eq!(collected_header_probe::step(), Some(Step::Reached), "{seal:?}");
        TRACE.with(|slot| {
            let mut slot = slot.borrow_mut();
            let w = slot.as_mut().unwrap();
            check_debit(w, mode);
            assert_eq!(w.paths, if complete { 2 } else { 1 });
            assert_eq!(w.next, if complete { ReplayStep::Reached } else { ReplayStep::RawRead(CHUNK) });
            if complete {
                parity = Some((w.after.take().unwrap(), w.digest.unwrap()));
            } else {
                assert!(w.after.is_none() && w.digest.is_none());
            }
            assert!(PublicSourceImport::take_installed_typed_writer_for_tests().is_none());
            check_full_q_replay_retirement(w.before.as_ref().unwrap(), if complete { 2 * CHUNK } else { CHUNK });
        });
        assert_eq!(seal, Err(expected.to_string()));
        assert!(p.seal(&[0, 1, 1, 2]).is_err());
        assert!(take_collected_replay_retirement().is_none(), "no second guarded traversal");
    });
    parity
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "Core's one-shot native read is macOS-only")]
fn second_full_q_raw_read_exact_credit_matches_baseline() {
    let baseline = run(Mode::Baseline).unwrap();
    assert_eq!(run(Mode::Debit(CollectedRawReadCredit::Exact)).unwrap(), baseline);
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "Core's one-shot native read is macOS-only")]
fn second_full_q_raw_read_second_debit_refusal_keeps_first_paid() {
    assert!(run(Mode::Debit(CollectedRawReadCredit::SecondShort)).is_none());
}

#[test]
fn second_full_q_raw_read_refusals_before_first_transfer() {
    for mode in [Mode::Debit(CollectedRawReadCredit::FirstShort), Mode::Bounds] {
        assert!(run(mode).is_none());
    }
}

#[cfg(target_os = "macos")]
#[test]
fn second_full_q_bounded_retained_raw_read_exact_matches_ordinary_replay() {
    let baseline = run(Mode::LegacyBaseline).unwrap();
    assert_eq!(run(Mode::Bounded(CollectedRawReadCredit::Exact)).unwrap(), baseline);
}

#[cfg(target_os = "macos")]
#[test]
fn second_full_q_bounded_retained_raw_read_one_short_retires_without_append() {
    assert!(run(Mode::Bounded(CollectedRawReadCredit::SecondShort)).is_none());
}
