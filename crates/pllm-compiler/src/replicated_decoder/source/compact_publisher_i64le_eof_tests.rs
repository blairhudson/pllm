//! Complete retained replay, followed by the prototype's real finish refusal.
use super::*;
use crate::replicated_decoder::program::source_entry::i64le_eof_observation;
use std::collections::BTreeSet;

struct Expected {
    key: String,
    shape: Vec<usize>,
    digest: [u8; 32],
    inline: Option<Vec<i64>>,
}
struct Witness {
    expected: Vec<Expected>,
    reads: Vec<(String, usize)>,
    appends: Vec<(String, usize)>,
    paths: usize,
    first: Option<CollectedReplayCheckpoint>,
    reached: bool,
}
thread_local! {
    static EOF: RefCell<Option<Witness>> = const { RefCell::new(None) };
}
struct Scope;
impl Scope {
    fn arm(publisher: &Publisher) -> Self {
        assert!(SELECTOR.with(|slot| slot.get().is_none()), "i64LE selector already armed");
        assert!(EOF.with(|slot| slot.borrow().is_none()), "EOF witness already armed");
        let collector = owner(publisher);
        let state = collector.payload().unwrap();
        let manifest = collector.manifest();
        assert_eq!(state.shapes.len(), state.snapshots.len());
        assert_eq!(manifest.tensors.len(), 15);
        let mut keys = BTreeSet::new();
        let expected: Vec<_> = state.shapes.iter().zip(&state.snapshots).map(|((key, shape), snapshot)| {
            assert!(keys.insert(key.as_str()));
            let descriptor = &manifest.tensors[key];
            assert_eq!(&descriptor.shape, shape);
            let words = shape.iter().product::<usize>();
            assert_eq!(snapshot.raw.size(), (words * 4) as u64);
            assert_eq!(snapshot.encoded.size(), (words * 8) as u64);
            assert_eq!(snapshot.encoded.digest(), descriptor.digest);
            if let Some(inline) = &descriptor.public_q18 {
                // Independent gamma oracle, authenticated against the genuine
                // pre-seal descriptor AND both retained representations.
                assert!(state.gamma_keys.contains(key));
                assert_eq!(shape.as_slice(), &[66]);
                let values = vec![ONE; 66];
                assert_eq!(inline, &values);
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                let digest: [u8; 32] = Sha256::digest(&bytes).into();
                assert_eq!(descriptor.digest, digest);
                let mut retained = vec![0; bytes.len()];
                legacy_encoded(&snapshot.encoded).read(0, &mut retained).unwrap();
                assert_eq!(retained, bytes);
                let mut raw = vec![0; 66 * 4];
                snapshot.raw.read_words(0, &mut raw).unwrap();
                assert_eq!(raw, 1.0f32.to_le_bytes().repeat(66));
            } else {
                assert!(!state.gamma_keys.contains(key));
            }
            Expected { key: key.clone(), shape: shape.clone(), digest: descriptor.digest,
                inline: descriptor.public_q18.clone() }
        }).collect();
        assert_eq!(expected.len(), 15);
        assert_eq!(expected.iter().filter(|e| e.inline.is_some()).count(), 3);
        assert_eq!(expected.iter().filter_map(|e| e.inline.as_ref()).map(Vec::len).sum::<usize>(), 198);
        assert_eq!(expected.iter().filter(|e| e.inline.is_none())
            .map(|e| e.shape.iter().product::<usize>()).sum::<usize>(), 9838);
        assert_eq!(expected.iter().map(|e| e.shape.iter().product::<usize>().div_ceil(CHUNK))
            .sum::<usize>(), 17);
        assert!(SELECTOR.with(|slot| slot.replace(Some(Mode::Eof))).is_none());
        assert!(EOF.with(|slot| slot.replace(Some(Witness {
            expected, reads: Vec::new(), appends: Vec::new(), paths: 0, first: None, reached: false,
        }))).is_none());
        Self
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        SELECTOR.with(|slot| slot.set(None));
        EOF.with(|slot| { slot.take(); });
        i64le_eof_observation::clear();
    }
}
pub(super) fn active() -> bool {
    EOF.with(|slot| slot.borrow().is_some())
}
pub(super) fn after_read(replay: &CollectedReplay<'_>, key: &str, offset: usize) -> Result<(), Error> {
    EOF.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert!(!w.reached);
        assert_eq!(w.reads, w.appends);
        assert_eq!(w.paths, w.appends.len());
        if w.first.is_none() { w.first = Some(replay.checkpoint(key)?); }
        w.reads.push((key.into(), offset));
        Ok(())
    })
}
pub(super) fn word_path(key: &str, offset: usize, path: InstalledRowPath) {
    EOF.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.reads.last(), Some(&(key.to_owned(), offset)));
        assert_eq!(w.paths, w.appends.len());
        assert!(matches!(path, InstalledRowPath::FixedProven | InstalledRowPath::FixedFallback));
        w.paths += 1;
    });
}
pub(super) fn after_append(replay: &CollectedReplay<'_>, key: &str, offset: usize) -> Result<(), Error> {
    EOF.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert_eq!(w.reads.last(), Some(&(key.to_owned(), offset)));
        assert_eq!(w.paths, w.appends.len() + 1);
        assert_same_installed(w.first.as_ref().unwrap(), &replay.checkpoint(key)?);
        w.appends.push((key.into(), offset));
        Ok(())
    })
}
pub(super) fn at_eof(state: &Collection, replay: &CollectedReplay<'_>) -> Result<(), Error> {
    EOF.with(|slot| {
        let mut slot = slot.borrow_mut();
        let w = slot.as_mut().unwrap();
        assert!(!w.reached);
        assert_eq!((state.shapes.len(), state.snapshots.len(), w.expected.len()), (15, 15, 15));
        let expected_frames: Vec<_> = w.expected.iter().flat_map(|e| {
            let words = e.shape.iter().product::<usize>();
            (0..words).step_by(CHUNK).map(move |offset| (e.key.clone(), offset))
        }).collect();
        assert_eq!(expected_frames.len(), 17);
        assert_eq!(w.reads, expected_frames);
        assert_eq!(w.appends, expected_frames);
        assert_eq!(w.paths, 17);
        let terminal = replay.checkpoint(Q_WEIGHT)?;
        assert_same_installed(w.first.as_ref().unwrap(), &terminal);
        assert_eq!(terminal.root, state.root.budget() as *const _ as usize);
        assert_eq!(terminal.directory, Arc::as_ptr(&state.directory) as *const () as usize);
        assert_eq!((terminal.child.cursor, terminal.child.offset, terminal.child.files), (15, 0, 12));
        assert!(!terminal.child.writer && !terminal.child.norm_scan);
        assert_eq!(terminal.child.rows, (0, 0, 0, 0, 0));
        assert_eq!(terminal.child.remaining, 0);
        let mut keys = BTreeSet::new();
        let mut retained_backings = BTreeSet::new();
        let mut child_backings = BTreeSet::new();
        let (mut files, mut words, mut bytes, mut inline_words) = (0, 0, 0u64, 0);
        // All owners remain live throughout every backing comparison. Only
        // scalar identities are collected; no file/Arc/reader handle is cloned.
        for (((key, shape), snapshot), expected) in state.shapes.iter().zip(&state.snapshots).zip(&w.expected) {
            assert!(keys.insert(key.as_str()));
            assert_eq!((key, shape), (&expected.key, &expected.shape));
            for backing in [snapshot.raw.backing().unwrap().unwrap(), snapshot.encoded.backing().unwrap().unwrap()] {
                assert!(retained_backings.insert((backing.device, backing.file)));
            }
            let n = shape.iter().product::<usize>();
            assert_eq!(snapshot.encoded.size(), (n * 8) as u64);
            assert_eq!(snapshot.encoded.digest(), expected.digest);
            if let Some(inline) = &expected.inline {
                assert!(replay.installed_i64le_file(key).is_none());
                assert_eq!(inline, &vec![ONE; 66]);
                let encoded: Vec<u8> = inline.iter().flat_map(|v| v.to_le_bytes()).collect();
                let independent: [u8; 32] = Sha256::digest(&encoded).into();
                assert_eq!(independent, expected.digest);
                inline_words += inline.len();
            } else {
                // Twelve DISTINCT successful lookups plus combined file count
                // prove the complete child set, not one sample or aliases.
                let child = replay.installed_i64le_file(key).expect("installed EOF file");
                assert_eq!((child.size(), child.digest()),
                    (snapshot.encoded.size(), snapshot.encoded.digest()));
                let backing = child.backing().unwrap().unwrap();
                assert!(child_backings.insert((backing.device, backing.file)));
                files += 1;
                words += n;
                bytes += child.size();
            }
        }
        assert_eq!((keys.len(), retained_backings.len(), child_backings.len()), (15, 30, 12));
        assert!(retained_backings.is_disjoint(&child_backings));
        assert_eq!((files, words, bytes, inline_words), (12, 9838, 78704, 198));
        i64le_eof_observation::arm(replay)?;
        w.reached = true;
        Ok(())
    })
}

#[test]
fn installed_i64le_complete_retained_eof_reaches_real_digest_only_finish_refusal() {
    let mut retired_directory = None;
    with_two_offset_fixture(QFixture::NonzeroCarry, |publisher| {
        let _scope = Scope::arm(publisher);
        retired_directory = Some((Arc::downgrade(owner(publisher).directory()),
            owner(publisher).directory().path().to_owned()));
        collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
        assert_eq!(publisher.seal(&[0, 1, 1, 2]), Err(Error::Binding.to_string()));
        EOF.with(|slot| assert!(slot.borrow().as_ref().unwrap().reached));
        i64le_eof_observation::check();
        assert!(publisher.manifest().is_err());
        assert_eq!(publisher.storage_kind(), None);
        assert!(publisher.program.is_none());
        assert!(matches!(publisher.compact.as_deref().unwrap().stage, Stage::Retired));
        // with_two_offset_fixture explicitly calls compact_retire after this
        // closure, while this scope holds no strong directory/file handles.
    });
    let (directory, path) = retired_directory.unwrap();
    assert_eq!(directory.strong_count(), 0);
    assert!(!path.exists());
}
