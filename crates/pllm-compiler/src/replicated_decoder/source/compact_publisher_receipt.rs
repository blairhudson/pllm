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
    raw: PublicFile,
    encoded: PublicFile,
    corrupt_read: bool,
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
        {
            return Err(Error::Binding);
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
        original.prepay_primitive_work(controller, CONTROLS + 4 * FRAME as u64)
            .map_err(|_| Error::Bounds)?;
        let mut sha = Sha256::new();
        let mut frame = Zeroizing::new([0_u8; FRAME]);
        let mut offset = 0;
        while offset < self.raw.size() {
            let len = (self.raw.size() - offset).min(FRAME as u64) as usize;
            let mut attempted = false;
            self.raw.read_authorized(offset, &mut frame[..len], &mut |attempt| {
                if attempted || attempt != (IoAttempt::Read { offset, bytes: len }) {
                    return Err(Error::Bounds);
                }
                attempted = true;
                // The fixture grants a coarse byte-rate allowance, not a
                // calibrated SHA or native syscall tariff.
                let work = CONTROLS + 64 * len as u64;
                original.prepay_primitive_work(controller, work).map_err(|_| Error::Bounds)
            }).map_err(|_| Error::Bounds)?;
            RAW_BYTES.with(|bytes| bytes.set(bytes.get() + len as u64));
            if self.corrupt_read && offset == 0 {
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
        if <[u8; 32]>::from(sha.finalize()) != self.raw.digest() {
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
}

#[derive(Debug, PartialEq, Eq)]
struct FileContents {
    key: String,
    digest: [u8; 32],
    bytes: Vec<u8>,
}

thread_local! {
    static MODE: Cell<Option<Mode>> = const { Cell::new(None) };
    static FOREIGN_ROOT: RefCell<Option<OwnedBudget>> = const { RefCell::new(None) };
    static EOF: RefCell<Option<Vec<FileContents>>> = const { RefCell::new(None) };
    static RAW_BYTES: Cell<u64> = const { Cell::new(0) };
}

struct Selection;

impl Selection {
    fn arm(mode: Mode, foreign_root: Option<OwnedBudget>) -> Self {
        MODE.with(|slot| assert!(slot.replace(Some(mode)).is_none()));
        FOREIGN_ROOT.with(|slot| assert!(slot.replace(foreign_root).is_none()));
        RAW_BYTES.with(|bytes| bytes.set(0));
        Self
    }
}

impl Drop for Selection {
    fn drop(&mut self) {
        MODE.with(|slot| slot.set(None));
        let _ = FOREIGN_ROOT.with(|slot| slot.replace(None));
        let _ = EOF.with(|slot| slot.replace(None));
        let _ = program::source_entry::take_collected_replay_retirement();
    }
}

fn generated_case(
    mode: Mode,
    foreign: Option<OwnedBudget>,
) -> (Result<(), String>, Option<Vec<FileContents>>) {
    use tests::structural_puma_seam::{QFixture, owner, with_two_offset_fixture};
    use program::source_entry::ingress::collected_header_probe::{self, Step};

    let _select = Selection::arm(mode, foreign);
    let mut result = None;
    let mut custody = None;
    with_two_offset_fixture(QFixture::SignedZero, |publisher| {
        let collector = owner(publisher);
        let state = collector.payload().unwrap();
        let budget = state.root.try_clone().unwrap();
        custody = Some((Arc::downgrade(collector.directory()), collector.directory().path().to_owned()));
        let raw_len = |n: usize| state.shapes[n].1.iter().product::<usize>() as u64 * 4;
        let first = raw_len(0);
        let second = raw_len(1);
        let total: u64 = (0..state.shapes.len()).map(raw_len).sum();
        let before = budget.budget().used_bytes();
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
            Mode::WrongOrder | Mode::WrongRoot | Mode::RawMismatch => {
                assert_eq!(sealed, Err(Error::Binding.to_string()));
                assert!(eof.is_none());
                let read = if mode == Mode::RawMismatch { first + second } else { first };
                assert_eq!(RAW_BYTES.with(Cell::get), read);
                let trace = program::source_entry::take_collected_replay_retirement().unwrap();
                assert_eq!(trace.retirements, 1);
                let at_fault = trace.at_fault;
                assert_eq!(at_fault.child_custody, Some((1, 0, false, 1)));
                let child = trace.after_child.unwrap();
                assert!(child.child_empty);
                assert_eq!(child.imports, at_fault.imports);
                assert_eq!(child.directory, at_fault.directory);
                assert_eq!(child.publications, at_fault.publications);
                assert!(trace.after_outer.unwrap().0);
                assert!(budget.budget().used_bytes() < before);
                assert!(publisher.seal(&[0, 1, 1, 2]).is_err());
            }
        }
        result = Some((sealed, eof));
    });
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

    let (legacy, files) = generated_case(Mode::Replay, None);
    let (adopt, adopted) = generated_case(Mode::Adopt, None);
    assert_eq!(files, adopted);
    assert_eq!(legacy, adopt);
}

#[test]
fn one_pass_scanner_receipt_retires_after_second_receipt_refusal() {
    use tests::structural_puma_seam::{QFixture, owner, with_two_offset_fixture};
    let mut foreign = None;
    with_two_offset_fixture(QFixture::SignedZero, |publisher| {
        foreign = Some(owner(publisher).payload().unwrap().root.try_clone().unwrap());
    });
    generated_case(Mode::WrongRoot, foreign);
    generated_case(Mode::WrongOrder, None);
    generated_case(Mode::RawMismatch, None);
}

pub(super) fn selected() -> Option<Mode> {
    MODE.with(Cell::get)
}

fn observe_eof(state: &Collection, replay: &CollectedReplay<'_>) -> Result<(), Error> {
    let mut files = Vec::new();
    for (key, _) in &state.shapes {
        let Some(file) = replay.installed_published_file(key) else {
            assert!(state.gamma_keys.contains(key));
            continue;
        };
        let mut bytes = vec![0; file.size().try_into().unwrap()];
        file.read(0, &mut bytes).map_err(allocation)?;
        files.push(FileContents { key: key.clone(), digest: file.digest(), bytes });
    }
    EOF.with(|out| assert!(out.replace(Some(files)).is_none()));
    Ok(())
}

pub(super) fn feed(
    mode: Mode,
    state: &mut Collection,
    import: &mut program::source_entry::SourceRequestImport,
) -> Result<(), Error> {
    if mode == Mode::Replay {
        return import.replay_collected_for_tests(state.root.budget(), state.directory.as_ref(), |mut replay| {
            replay_raw_frames!(state, (key, offset, bytes, snapshot), [], [
                replay = replay.append(key, offset, bytes, CollectedReplayRows::Checked, |_| {})?;
            ], [], [replay =], [replay.after_real_import_append], []);
            observe_eof(state, &replay)?;
            Ok(replay)
        });
    }

    if state.cursor != state.shapes.len() || state.snapshots.len() != state.shapes.len() || state.offset != 0 {
        return Err(Error::Binding);
    }
    let snapshots = std::mem::take(&mut state.snapshots);
    let root = state.root.budget();
    let directory = state.directory.as_ref();
    FOREIGN_ROOT.with(|foreign| {
        let foreign = foreign.borrow();
        import.replay_collected_for_tests(root, directory, |mut replay| {
            let mut ordered = state.shapes.iter().zip(snapshots).enumerate();
            while let Some((ordinal, ((key, shape), snapshot))) = ordered.next() {
                let fault = ordinal == 1 && mode != Mode::Adopt;
                if fault {
                    replay.arm_retirement_observation()?;
                }
                let (ordinal, (key, shape), snapshot) = if fault && mode == Mode::WrongOrder {
                    let (ordinal, ((key, shape), snapshot)) = ordered.next().ok_or(Error::Binding)?;
                    (ordinal, (key, shape), snapshot)
                } else {
                    (ordinal, (key, shape), snapshot)
                };
                let (RawSnapshot::Legacy(raw), EncodedSnapshot::Legacy(encoded)) =
                    (snapshot.raw, snapshot.encoded)
                else {
                    return Err(Error::Binding);
                };
                let expected_backing = if !fault && !state.gamma_keys.contains(key) {
                    Some(encoded.backing().map_err(allocation)?.ok_or(Error::Binding)?)
                } else {
                    None
                };
                let receipt = ScannerReceipt {
                    root: if fault && mode == Mode::WrongRoot {
                        foreign.as_ref().expect("foreign source fixture").budget()
                    } else {
                        root
                    },
                    directory,
                    ordinal,
                    key,
                    shape,
                    raw,
                    encoded,
                    corrupt_read: fault && mode == Mode::RawMismatch,
                };
                replay = replay.adopt_scanner_receipt(receipt)?;
                assert!(!fault, "invalid receipt was accepted");
                if let Some(expected_backing) = expected_backing {
                    let file = replay.installed_published_file(key).expect("accepted coefficient backing");
                    assert_eq!(file.backing().map_err(allocation)?, Some(expected_backing));
                }
            }
            observe_eof(state, &replay)?;
            Ok(replay)
        })
    })
}
