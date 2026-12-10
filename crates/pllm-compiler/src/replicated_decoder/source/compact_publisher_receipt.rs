//! Inactive generated-fixture handoff. No production admission selects it.
use super::*;
use crate::original_source::OriginalSourcePlan;
use crate::replicated_decoder::program::source_entry::{CollectedReplay, CollectedReplayRows};
use pllm_core::public_file::{IoAttempt, SnapshotDirectory};
use pllm_garble::shared_allocation::{Budget, OwnedExternalCharge};
use sha2::Digest as _;
use std::cell::{Cell, RefCell};

/// Only the completed collection traversal below can issue this value. Backing
/// moves out of the ordered snapshot collection once, with no constructor or
/// Clone API for a receiving module. No byte-only file can become coefficients.
pub(in crate::replicated_decoder) struct ScannerReceipt<'a> {
    root: &'a Budget,
    directory: &'a dyn SnapshotDirectory,
    ordinal: usize,
    key: &'a str,
    shape: &'a [usize],
    raw: RawSnapshot,
    raw_digest: [u8; 32],
    raw_identity: Option<(u64, u64)>,
    encoded: PublicFile,
    corrupt_last_read: bool,
}

fn backing_identity(raw: &RawSnapshot) -> Result<(u64, u64), Error> {
    let backing = raw.backing().map_err(allocation)?.ok_or(Error::Binding)?;
    Ok((backing.device, backing.file))
}

impl ScannerReceipt<'_> {
    pub(in crate::replicated_decoder) fn belongs_to(
        &self,
        root: &Budget,
        directory: &dyn SnapshotDirectory,
    ) -> bool {
        std::ptr::eq(self.root, root) && std::ptr::addr_eq(self.directory, directory)
    }

    pub(in crate::replicated_decoder) fn ordinal(&self) -> usize {
        self.ordinal
    }

    pub(in crate::replicated_decoder) fn key(&self) -> &str {
        self.key
    }

    pub(in crate::replicated_decoder) fn shape(&self) -> &[usize] {
        self.shape
    }

    pub(in crate::replicated_decoder) fn check_encoded(
        &self,
        tensor: &SourceTensor,
        producer: &SourceTensor,
    ) -> Result<(), Error> {
        let lanes = self.shape.iter().try_fold(1_u64, |n, &dim| {
            n.checked_mul(u64::try_from(dim).ok()?)
        }).ok_or(Error::Bounds)?;
        if lanes == 0 || lanes.checked_mul(4) != Some(self.raw.size())
            || lanes.checked_mul(8) != Some(self.encoded.size())
            || self.encoded.digest() != tensor.digest
            || tensor.public_q18 != producer.public_q18
            || self.raw.digest() != self.raw_digest
        {
            return Err(Error::Binding);
        }
        if let Some(expected) = self.raw_identity {
            if backing_identity(&self.raw)? != expected {
                return Err(Error::Binding);
            }
        }
        if let Some(values) = &tensor.public_q18 {
            if u64::try_from(values.len()).ok() != Some(lanes) {
                return Err(Error::Binding);
            }
            let mut sha = Sha256::new();
            for value in values {
                sha.update(value.to_le_bytes());
            }
            if <[u8; 32]>::from(sha.finalize()) != tensor.digest {
                return Err(Error::Binding);
            }
        }
        Ok(())
    }

    pub(in crate::replicated_decoder) fn verify_raw(
        &self,
        original: &OriginalSourcePlan,
        controller: &OwnedExternalCharge,
    ) -> Result<(), Error> {
        // Test lane uses the owning primitive ledger. Cover one positional
        // attempt, scratch and SHA input per frame, plus init/finalization.
        // Any short read is terminal; a second syscall is never authorized.
        const FRAME: usize = CHUNK * 4;
        const CONTROLS: u64 = 4096;
        let before = if self.corrupt_last_read {
            Some(original.append_ledger_for_test().unwrap().0)
        } else {
            None
        };
        original.prepay_primitive_work(controller, CONTROLS + 4 * FRAME as u64)
            .map_err(|_| Error::Bounds)?;
        let mut sha = Sha256::new();
        let mut frame = Zeroizing::new([0_u8; FRAME]);
        let mut offset = 0;
        while offset < self.raw.size() {
            let len = (self.raw.size() - offset).min(FRAME as u64) as usize;
            let mut attempted = false;
            let authorize = &mut |attempt| {
                if attempted || attempt != (IoAttempt::Read { offset, bytes: len }) {
                    return Err(Error::Bounds);
                }
                attempted = true;
                // The fixture grants a coarse byte-rate allowance, not a
                // calibrated SHA or native syscall tariff.
                let work = CONTROLS + 64 * len as u64;
                original.prepay_primitive_work(controller, work).map_err(|_| Error::Bounds)
            };
            let dst = &mut frame[..len];
            match &self.raw {
                RawSnapshot::Legacy(file) => file.read_authorized(offset, dst, authorize),
                RawSnapshot::Bytes(file) => file.read_authorized(offset, dst, authorize),
            }.map_err(|_| Error::Bounds)?;
            RAW_BYTES.with(|bytes| bytes.set(bytes.get() + len as u64));
            if self.corrupt_last_read && offset + len as u64 == self.raw.size() {
                let first = u32::from_le_bytes(frame[..4].try_into().unwrap());
                let changed = match first {
                    0x0000_0000 | 0x8000_0000 => first ^ (1 << 31),
                    0x3f80_0000 => first + 1,
                    _ => panic!("fixture needs a zero or unit coefficient"),
                };
                let q18 = |bits| (f32::from_bits(bits) * ONE as f32) as i64;
                assert_ne!(first, changed);
                assert_eq!(q18(first), q18(changed));
                frame[..4].copy_from_slice(&changed.to_le_bytes());
            }
            sha.update(&frame[..len]);
            offset += len as u64;
        }
        if <[u8; 32]>::from(sha.finalize()) != self.raw_digest {
            if let Some(before) = before {
                let frames = self.raw.size().div_ceil(FRAME as u64);
                let charged = CONTROLS * (1 + frames) + 4 * FRAME as u64 + 64 * self.raw.size();
                let ledger = original.append_ledger_for_test().unwrap();
                assert_eq!(ledger.0, before + charged);
                RAW_REFUSAL_LEDGER.with(|slot| assert!(slot.replace(Some(ledger)).is_none()));
            }
            return Err(Error::Binding);
        }
        Ok(())
    }

    pub(in crate::replicated_decoder) fn into_encoded(self) -> PublicFile {
        self.encoded
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Replay,
    Adopt,
    WrongOrder,
    WrongRoot,
    RawMismatch,
    RawAlias,
    IncompleteEof,
}

enum Foreign {
    Root(OwnedBudget),
    Raw(PublicByteFile),
}

#[derive(Debug, PartialEq, Eq)]
struct FileContents {
    key: String,
    digest: [u8; 32],
    bytes: Vec<u8>,
    max_i8: u32,
}

thread_local! {
    static MODE: Cell<Option<Mode>> = const { Cell::new(None) };
    static FOREIGN: RefCell<Option<Foreign>> = const { RefCell::new(None) };
    static EOF: RefCell<Option<Vec<FileContents>>> = const { RefCell::new(None) };
    static RAW_BYTES: Cell<u64> = const { Cell::new(0) };
    static RAW_REFUSAL_LEDGER: Cell<Option<(u64, u64, bool)>> = const { Cell::new(None) };
}

struct Selection;

impl Selection {
    fn arm(mode: Mode, foreign: Option<Foreign>) -> Self {
        MODE.with(|slot| assert!(slot.replace(Some(mode)).is_none()));
        FOREIGN.with(|slot| assert!(slot.replace(foreign).is_none()));
        RAW_BYTES.with(|bytes| bytes.set(0));
        Self
    }
}

impl Drop for Selection {
    fn drop(&mut self) {
        MODE.with(|slot| slot.set(None));
        let _ = FOREIGN.with(|slot| slot.replace(None));
        let _ = EOF.with(|slot| slot.replace(None));
        RAW_REFUSAL_LEDGER.with(|slot| slot.set(None));
        let _ = program::source_entry::take_collected_replay_retirement();
    }
}

fn generated_case(
    mode: Mode,
    typed_raw: bool,
    foreign: Option<Foreign>,
) -> (Result<(), String>, Option<Vec<FileContents>>) {
    use tests::structural_puma_seam::{QFixture, owner, with_two_offset_byte_raw_fixture,
        with_two_offset_fixture};
    use program::source_entry::ingress::collected_header_probe::{self, Step};

    let mut result = None;
    let mut custody = None;
    let fixture = if mode == Mode::RawMismatch { QFixture::SignedZero } else { QFixture::NonzeroCarry };
    let run = |publisher: &mut Publisher| {
        let collector = owner(publisher);
        let state = collector.payload().unwrap();
        let budget = state.root.try_clone().unwrap();
        custody = Some((Arc::downgrade(collector.directory()), collector.directory().path().to_owned()));
        let raw_len = |n: usize| state.shapes[n].1.iter().product::<usize>() as u64 * 4;
        let total: u64 = (0..state.shapes.len()).map(raw_len).sum();
        let fault_ordinal = fault_ordinal(mode, state);
        let prefix: u64 = (0..fault_ordinal).map(raw_len).sum();
        let read_on_refusal = if mode == Mode::RawMismatch {
            prefix + raw_len(fault_ordinal)
        } else {
            prefix
        };
        let staged_files = state.shapes[..fault_ordinal].iter()
            .filter(|(key, _)| !state.gamma_keys.contains(key)).count();
        assert!(state.snapshots.iter().all(|snapshot|
            matches!(&snapshot.raw, RawSnapshot::Bytes(_)) == typed_raw));
        let foreign = if mode == Mode::RawAlias {
            // Same directory, bytes, shape and digest; only backing identity
            // differs. Build this test input outside the receipt traversal.
            let raw = &state.snapshots[fault_ordinal].raw;
            let words = (raw.size() / 4) as usize;
            let mut writer = OrderedRawFileWriter::new(words, Arc::clone(&state.directory)).unwrap();
            for offset in (0..words).step_by(CHUNK) {
                let mut bytes = vec![0; 4 * (words - offset).min(CHUNK)];
                raw.read_words(offset, &mut bytes).unwrap();
                writer.write(offset, &bytes).unwrap();
            }
            let alias = writer.finish().unwrap();
            assert_eq!((alias.size(), alias.digest()), (raw.size(), raw.digest()));
            Some(Foreign::Raw(alias))
        } else {
            foreign
        };
        let _select = Selection::arm(mode, foreign);
        let ledger = (mode == Mode::RawMismatch).then(|| {
            let (original, _) = collector.seal_census_parts_for_test();
            original.observe_append_ledger_for_test()
        });
        collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
        let (sealed, replay_sha) =
            crate::replicated_decoder::public_source::replay_frame_digest_quote::capture(|| {
                publisher.seal(&[0, 1, 1, 2])
            });
        assert_eq!(replay_sha.is_empty(), mode != Mode::Replay);
        let eof = EOF.with(|slot| slot.borrow_mut().take());
        match mode {
            Mode::Replay => assert!(eof.is_some()),
            Mode::Adopt => {
                assert!(eof.is_some());
                assert_eq!(RAW_BYTES.with(Cell::get), total);
            }
            Mode::WrongOrder | Mode::WrongRoot | Mode::RawMismatch | Mode::RawAlias
            | Mode::IncompleteEof => {
                assert_eq!(sealed, Err(Error::Binding.to_string()));
                assert!(eof.is_none());
                assert_eq!(RAW_BYTES.with(Cell::get), read_on_refusal);
                let trace = program::source_entry::take_collected_replay_retirement().unwrap();
                assert_eq!(trace.retirements, 1);
                let at_fault = trace.at_fault;
                assert_eq!(at_fault.root, budget.budget() as *const Budget as usize);
                assert_eq!(at_fault.child_custody, Some((fault_ordinal, 0, false, staged_files)));
                let before_child = trace.before_child.unwrap();
                assert_eq!(before_child.child_custody, at_fault.child_custody);
                assert_eq!(before_child.publications, at_fault.publications);
                let child = trace.after_child.unwrap();
                assert!(child.child_empty);
                assert!(child.entry.is_none() && child.child_custody.is_none());
                let entry = before_child.entry.unwrap();
                assert!(entry.3 && at_fault.imports.3);
                for hold in [before_child, child] {
                    assert_eq!((hold.outer, hold.root, hold.directory),
                        (at_fault.outer, at_fault.root, at_fault.directory));
                    assert_eq!(hold.imports, at_fault.imports);
                    assert_eq!(hold.publications, at_fault.publications);
                }
                assert_eq!(before_child.used.checked_sub(child.used), Some(entry.2));
                let (outer_empty, outer_used, terminals) = trace.after_outer.unwrap();
                assert!(outer_empty);
                assert_eq!(terminals, child.terminals);
                assert!(budget.budget().used_bytes() <= outer_used);
                // Outer teardown also releases other charges. The trace
                // cannot attribute the entire outer delta to imports alone.
                let outer_delta = child.used.checked_sub(outer_used).unwrap();
                assert!(child.imports.2 > 0 && outer_delta >= child.imports.2);
                let raw_refusal = RAW_REFUSAL_LEDGER.with(|slot| slot.take());
                if let Some(ledger) = &ledger {
                    assert_eq!(ledger.snapshot().unwrap(), raw_refusal.unwrap());
                }
                assert!(publisher.manifest_checked().is_err());
                assert!(publisher.seal(&[0, 1, 1, 2]).is_err());
                if let Some(ledger) = &ledger {
                    assert_eq!(ledger.snapshot().unwrap(), raw_refusal.unwrap());
                }
            }
        }
        result = Some((sealed, eof));
    };
    if typed_raw {
        with_two_offset_byte_raw_fixture(fixture, run);
    } else {
        with_two_offset_fixture(fixture, run);
    }
    let (directory, path) = custody.unwrap();
    assert!(directory.upgrade().is_none());
    assert!(!path.exists());
    result.unwrap()
}

#[test]
fn one_pass_scanner_receipt_matches_replay_at_importer_eof() {
    // If ScannerReceipt gains Clone both blanket implementations are selected.
    trait AmbiguousIfClone<T> {
        fn check() {}
    }
    impl<T: ?Sized> AmbiguousIfClone<()> for T {}
    impl<T: ?Sized + Clone> AmbiguousIfClone<u8> for T {}
    let _ = <ScannerReceipt<'static> as AmbiguousIfClone<_>>::check;

    let (legacy, files) = generated_case(Mode::Replay, false, None);
    let (adopt, adopted) = generated_case(Mode::Adopt, false, None);
    assert_eq!(files, adopted);
    assert_eq!(legacy, adopt);
}

#[test]
fn one_pass_scanner_receipt_retires_after_second_receipt_refusal() {
    use tests::structural_puma_seam::{QFixture, owner, with_two_offset_fixture};
    let mut foreign = None;
    with_two_offset_fixture(QFixture::SignedZero, |publisher| {
        foreign = Some(Foreign::Root(owner(publisher).payload().unwrap().root.try_clone().unwrap()));
    });
    let _ = generated_case(Mode::WrongRoot, false, foreign);
    let _ = generated_case(Mode::WrongOrder, false, None);
    let _ = generated_case(Mode::RawMismatch, false, None);
}

#[test]
fn one_pass_scanner_receipt_typed_raw_matches_checked_replay() {
    assert_eq!(
        generated_case(Mode::Adopt, true, None),
        generated_case(Mode::Replay, false, None),
    );
}

#[test]
fn one_pass_scanner_receipt_typed_raw_retires_on_binding_digest_and_eof_failures() {
    use tests::structural_puma_seam::{QFixture, owner, with_two_offset_byte_raw_fixture};
    let mut foreign = None;
    with_two_offset_byte_raw_fixture(QFixture::SignedZero, |publisher| {
        foreign = Some(Foreign::Root(owner(publisher).payload().unwrap().root.try_clone().unwrap()));
    });
    let _ = generated_case(Mode::WrongRoot, true, foreign);
    let _ = generated_case(Mode::WrongOrder, true, None);
    let _ = generated_case(Mode::RawAlias, true, None);
    let _ = generated_case(Mode::RawMismatch, true, None);
    let _ = generated_case(Mode::IncompleteEof, true, None);
}

fn fault_ordinal(mode: Mode, state: &Collection) -> usize {
    match mode {
        Mode::IncompleteEof => state.shapes.len() - 1,
        Mode::RawMismatch if matches!(&state.snapshots[0].raw, RawSnapshot::Bytes(_)) => {
            // The Q fixture spans a full frame and a short tail. Its raw
            // accepted prefix must be unchanged before the final read fault.
            state.shapes.iter().position(|(key, _)|
                key == tests::structural_puma_seam::Q_WEIGHT).unwrap()
        }
        _ => 1,
    }
}

pub(super) fn selected() -> Option<Mode> {
    MODE.with(Cell::get)
}

fn capture_files(state: &Collection, replay: &CollectedReplay<'_>) -> Result<Vec<FileContents>, Error> {
    let mut files = Vec::new();
    for (key, _) in &state.shapes {
        let Some(file) = replay.installed_published_file(key) else {
            assert!(state.gamma_keys.contains(key));
            continue;
        };
        let mut bytes = vec![0; file.size().try_into().unwrap()];
        file.read(0, &mut bytes).map_err(allocation)?;
        files.push(FileContents { key: key.clone(), digest: file.digest(), bytes,
            max_i8: file.max_i8_for_tests() });
    }
    Ok(files)
}

pub(super) fn feed(
    mode: Mode,
    state: &mut Collection,
    import: &mut program::source_entry::SourceRequestImport,
) -> Result<(), Error> {
    let mut files = None;
    feed_and_capture(mode, state, import, &mut files)?;
    // replay_collected_for_tests has passed the real installed EOF check.
    let files = files.ok_or(Error::Binding)?;
    EOF.with(|out| assert!(out.replace(Some(files)).is_none()));
    Ok(())
}

fn feed_and_capture(
    mode: Mode,
    state: &mut Collection,
    import: &mut program::source_entry::SourceRequestImport,
    files: &mut Option<Vec<FileContents>>,
) -> Result<(), Error> {
    if mode == Mode::Replay {
        return import.replay_collected_for_tests(state.root.budget(), state.directory.as_ref(), |mut replay| {
            replay_raw_frames!(state, (key, offset, bytes, snapshot), [], [
                replay = replay.append(key, offset, bytes, CollectedReplayRows::Checked, |_| {})?;
            ], [], [replay =], [replay.after_real_import_append], []);
            *files = Some(capture_files(state, &replay)?);
            Ok(replay)
        });
    }

    if state.cursor != state.shapes.len() || state.snapshots.len() != state.shapes.len() || state.offset != 0 {
        return Err(Error::Binding);
    }
    let fault_ordinal = fault_ordinal(mode, state);
    let snapshots = std::mem::take(&mut state.snapshots);
    let root = state.root.budget();
    let directory = state.directory.as_ref();
    FOREIGN.with(|foreign| {
        let mut foreign = foreign.borrow_mut();
        import.replay_collected_for_tests(root, directory, |mut replay| {
            let mut ordered = state.shapes.iter().zip(snapshots).enumerate();
            while let Some((ordinal, ((key, shape), snapshot))) = ordered.next() {
                let fault = ordinal == fault_ordinal && mode != Mode::Adopt;
                if fault {
                    replay.arm_retirement_observation()?;
                    if mode == Mode::IncompleteEof {
                        // Return the incomplete traversal to the real importer
                        // EOF gate, without exposing the staged files.
                        return Ok(replay);
                    }
                }
                let (ordinal, (key, shape), snapshot) = if fault && mode == Mode::WrongOrder {
                    let (ordinal, ((key, shape), snapshot)) = ordered.next().ok_or(Error::Binding)?;
                    (ordinal, (key, shape), snapshot)
                } else {
                    (ordinal, (key, shape), snapshot)
                };
                let Snapshot { raw, encoded } = snapshot;
                let EncodedSnapshot::Legacy(encoded) = encoded else {
                    return Err(Error::Binding);
                };
                let raw_digest = raw.digest();
                let raw_identity = match &raw {
                    RawSnapshot::Legacy(_) => None,
                    RawSnapshot::Bytes(_) => Some(backing_identity(&raw)?),
                };
                let (raw, _original_at_fault) = if fault && mode == Mode::RawAlias {
                    let Some(Foreign::Raw(alias)) = foreign.take() else {
                        panic!("fixture needs a raw backing alias");
                    };
                    (RawSnapshot::Bytes(alias), Some(raw))
                } else {
                    (raw, None)
                };
                let expected_backing = if !fault && !state.gamma_keys.contains(key) {
                    Some(encoded.backing().map_err(allocation)?.ok_or(Error::Binding)?)
                } else {
                    None
                };
                let receipt_root = if fault && mode == Mode::WrongRoot {
                    let Some(Foreign::Root(foreign)) = foreign.as_ref() else {
                        panic!("fixture needs a foreign source root");
                    };
                    foreign.budget()
                } else {
                    root
                };
                let receipt = ScannerReceipt {
                    root: receipt_root,
                    directory,
                    ordinal,
                    key,
                    shape,
                    raw,
                    raw_digest,
                    raw_identity,
                    encoded,
                    corrupt_last_read: fault && mode == Mode::RawMismatch,
                };
                replay = replay.adopt_scanner_receipt(receipt)?;
                assert!(!fault, "invalid receipt was accepted");
                if let Some(expected_backing) = expected_backing {
                    let file = replay.installed_published_file(key).expect("accepted coefficient backing");
                    assert_eq!(file.backing().map_err(allocation)?, Some(expected_backing));
                }
            }
            *files = Some(capture_files(state, &replay)?);
            Ok(replay)
        })
    })
}
