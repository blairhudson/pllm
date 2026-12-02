//! Read-only ordinary tiny-route witness. Multiplicities, not a funded tariff.
//! Callback-only arithmetic remains conditional on separately checked geometry;
//! this fixture makes no large-model, native-work, or authenticated-finish claim.
use super::*;
use crate::replicated_decoder::public_source::ordinary_encoded_writes_for_tests;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Frame {
    key: String,
    offset: usize,
    raw_len: usize,
    digest: [u8; 32],
    gamma: bool,
}

#[derive(Default)]
struct Trace {
    root: usize,
    directory: usize,
    pending: Option<(Frame, Vec<u8>)>,
    prefix: Sha256,
    collected: Vec<Frame>,
    reads: Vec<Frame>,
    appended: Vec<Frame>,
    inline_keys: Vec<String>,
    projections: usize,
    extractions: usize,
    replay: bool,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

struct Scope;
impl Scope {
    fn arm(state: &Collection) -> Self {
        assert!(ordinary_encoded_writes_for_tests(Some(Vec::new())).is_none());
        TRACE.with(|slot| assert!(slot.replace(Some(Trace {
            root: state.root.budget() as *const _ as usize,
            directory: Arc::as_ptr(&state.directory) as *const () as usize,
            ..Trace::default()
        })).is_none()));
        Self
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        TRACE.with(|slot| { slot.borrow_mut().take(); });
        ordinary_encoded_writes_for_tests(None);
    }
}

fn same(t: &Trace, state: &Collection) {
    assert_eq!(state.root.budget() as *const _ as usize, t.root);
    assert_eq!(Arc::as_ptr(&state.directory) as *const () as usize, t.directory);
}

// Independent expected encoding for this zero/one/signed-zero fixture only.
fn frame(state: &Collection, key: &str, offset: usize, bytes: &[u8]) -> Frame {
    let mut hash = Sha256::new();
    for lane in bytes.chunks_exact(4) {
        let raw = f32::from_le_bytes(lane.try_into().unwrap());
        assert!(raw == 0.0 || raw == 1.0);
        hash.update((if raw == 1.0 { 1i64 << 18 } else { 0 }).to_le_bytes());
    }
    Frame { key: key.to_owned(), offset, raw_len: bytes.len(),
        digest: hash.finalize().into(), gamma: state.gamma_keys.contains(key) }
}

pub(in super::super::super) fn projected(extraction: bool) {
    TRACE.with(|slot| {
        if let Some(t) = slot.borrow_mut().as_mut() {
            assert!(!t.replay, "ordinary importer must not call collector projections");
            if extraction { t.extractions += 1; } else { t.projections += 1; }
        }
    });
}

// Existing checkpoint follows BOTH successful real encoded and raw writes.
// Successful scan offset/digest binds those writes to this original frame.
// Frozen emitter tests independently pin hash/store/write/offset ordering.
pub(in super::super::super) fn collector_written(state: &Collection) {
    TRACE.with(|slot| {
        if let Some(t) = slot.borrow_mut().as_mut() {
            same(t, state);
            assert!(!t.replay);
            let (f, encoded) = t.pending.take().expect("original append frame pending");
            assert_eq!(state.shapes[state.cursor].0, f.key);
            assert_eq!(state.offset, f.offset);
            assert_eq!(state.gamma.is_some(), f.gamma);
            if f.offset == 0 { t.prefix = Sha256::new(); }
            t.prefix.update(&encoded);
            assert_eq!(state.scan.as_ref().unwrap().successful_prefix_for_tests(),
                (f.offset + f.raw_len / 4, false, t.prefix.clone().finalize().into()));
            t.collected.push(f);
        }
    });
}

pub(super) fn before_replay(state: &Collection, import: &SourceRequestImport) {
    TRACE.with(|slot| {
        if let Some(t) = slot.borrow_mut().as_mut() {
            same(t, state);
            assert!(!t.replay && t.pending.is_none());
            import.check_collected_contained_norms_for_tests(state.root.budget()).unwrap();
            t.replay = true;
        }
    });
}

pub(super) fn raw_read(state: &Collection, key: &str, offset: usize, bytes: &[u8]) {
    TRACE.with(|slot| {
        if let Some(t) = slot.borrow_mut().as_mut() {
            same(t, state);
            assert!(t.replay);
            assert_eq!(t.reads.len(), t.appended.len(), "no skipped/refused append");
            let f = frame(state, key, offset, bytes);
            assert_eq!(t.collected.get(t.reads.len()), Some(&f));
            t.reads.push(f);
        }
    });
}

pub(super) fn appended(state: &Collection, key: &str, offset: usize, bytes: &[u8]) {
    TRACE.with(|slot| {
        if let Some(t) = slot.borrow_mut().as_mut() {
            same(t, state);
            let f = frame(state, key, offset, bytes);
            assert_eq!(t.reads.get(t.appended.len()), Some(&f));
            t.appended.push(f);
        }
    });
}

#[test]
fn ordinary_tiny_encoded_write_multiplicities_bind_actual_frames_and_gamma() {
    let _header = collected_header_probe::Scope::arm();
    retire_after(replay_publisher(66), |p| {
        p.compact_start().unwrap();
        let _scope = Scope::arm(owner(p).payload().unwrap());
        feed_replay_fixture(p, QFixture::SignedZero, |p, key, offset, bytes| {
            let f = frame(owner(p).payload().unwrap(), key, offset, bytes);
            let encoded: Vec<_> = bytes.chunks_exact(4).flat_map(|lane| {
                let raw = f32::from_le_bytes(lane.try_into().unwrap());
                (if raw == 1.0 { 1i64 << 18 } else { 0 }).to_le_bytes()
            }).collect();
            TRACE.with(|slot| {
                assert!(slot.borrow_mut().as_mut().unwrap().pending.replace((f, encoded)).is_none());
            });
            // Observe input only. No substitute writer, append, root or quote.
            p.append_compact_typed(key, offset, bytes)
        }).unwrap();
        let state = owner(p).payload().unwrap();
        let shapes = state.shapes.clone();
        let inline: Vec<_> = owner(p).manifest().tensors.iter()
            .filter(|(_, tensor)| tensor.public_q18.is_some()).map(|(key, _)| key.clone()).collect();
        assert!(!inline.is_empty());
        TRACE.with(|slot| slot.borrow_mut().as_mut().unwrap().inline_keys = inline);
        collected_header_probe::advance(Step::ConstructPublisher, Step::SealPhase);
        let seal = p.seal(&[0, 1, 1, 2]);
        assert_eq!(collected_header_probe::step(), Some(Step::Reached));
        assert_eq!(seal, Err(Error::Binding.to_string()), "real finish remains fail closed");
        let writes = ordinary_encoded_writes_for_tests(None).unwrap();
        TRACE.with(|slot| {
            let slot = slot.borrow();
            let t = slot.as_ref().unwrap();
            assert!(t.replay && t.pending.is_none());
            assert_eq!(t.collected, t.reads);
            assert_eq!(t.reads, t.appended);
            let expected_frames: usize = shapes.iter()
                .map(|(_, shape)| shape.iter().product::<usize>().div_ceil(CHUNK)).sum();
            assert_eq!(t.collected.len(), expected_frames);
            let raw: Vec<_> = t.collected.iter().filter(|f| !f.gamma).collect();
            let gamma: Vec<_> = t.collected.iter().filter(|f| f.gamma).collect();
            assert!(!raw.is_empty() && !gamma.is_empty());
            assert_eq!(t.projections, gamma.len(), "actual Option::map call sites, not forced callbacks");
            assert_eq!(t.extractions, t.inline_keys.len());
            for f in &t.collected {
                assert_eq!(f.gamma, t.inline_keys.contains(&f.key));
            }
            assert_eq!(writes, raw.iter().map(|f|
                (t.directory, f.key.clone(), f.offset, f.raw_len * 2, f.digest)
            ).collect::<Vec<_>>(), "gamma importer inline values create no encoded file write");
            // Leading result: collector writes every frame; ordinary importer
            // writes only non-inline frames. Each successful write binds bytes.
            assert_eq!(t.collected.len() + writes.len(), 2 * raw.len() + gamma.len());
            let q: Vec<_> = raw.iter().filter(|f| f.key == Q_WEIGHT).collect();
            assert_eq!(q.iter().map(|f| (f.offset, f.raw_len)).collect::<Vec<_>>(),
                vec![(0, 16384), (4096, 1040)]);
        });
    });
}

#[test]
fn write_observers_are_dormant_without_scope() {
    assert!(TRACE.with(|slot| slot.borrow().is_none()));
    projected(false);
    projected(true);
    assert!(ordinary_encoded_writes_for_tests(None).is_none());
}

#[test]
fn successful_write_observation_stays_after_real_writes_and_before_collector_commit() {
    let compact = include_str!("compact_publisher.rs");
    let boundary = concat!(
        "        )$($scan_map)*?;\n",
        "        $raw!(write, state, offset, bytes $(, $($arg),+)?);\n",
        "        $(#[cfg(test)] $checkpoint(state);)?\n",
        "        state.offset = state.offset.checked_add(bytes.len() / 4).ok_or(Error::Bounds)?;",
    );
    assert_eq!(compact.matches(boundary).count(), 1);
    let scan = include_str!("compact_publisher_scan.rs");
    let successful_write = concat!(
        "        writer.write_typed(&encoded[..bytes.len() * 2])\n",
        "            .map_err($write_error)?;\n",
        "        self.offset += bytes.len() / 4;\n",
        "        self.retired = false;\n",
        "        Ok(())",
    );
    assert_eq!(scan.matches(successful_write).count(), 1);
    // Also runs the unchanged ordinary source expansion and its narrow
    // observation-position check. Existing frozen whole-function pins remain
    // independent; no updated expected operational body lives in this witness.
    crate::replicated_decoder::public_source::ordinary_append_source(
        include_str!("../public_source.rs"));
}

#[test]
fn refused_original_append_cannot_be_counted_as_successful_encoded_write() {
    let _header = collected_header_probe::Scope::arm();
    retire_after(replay_publisher(66), |p| {
        p.compact_start().unwrap();
        let _scope = Scope::arm(owner(p).payload().unwrap());
        let key = p.shapes()[0].0.clone();
        assert_eq!(p.append_compact_typed(&key, 1, &0.0f32.to_le_bytes()), Err(Error::Binding));
        assert!(matches!(owner(p).payload(), Err(Error::Retired)));
        assert_eq!(p.append_compact_typed(&key, 0, &0.0f32.to_le_bytes()), Err(Error::Binding));
        TRACE.with(|slot| {
            let slot = slot.borrow();
            let t = slot.as_ref().unwrap();
            assert!(!t.replay && t.pending.is_none());
            assert!(t.collected.is_empty() && t.reads.is_empty() && t.appended.is_empty());
            assert_eq!((t.projections, t.extractions), (0, 0));
        });
        assert!(ordinary_encoded_writes_for_tests(None).unwrap().is_empty());
        assert!(p.seal(&[0, 1, 1, 2]).is_err());
    });
}
