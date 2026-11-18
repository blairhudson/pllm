//! Observation of the existing consuming transfer only. No new backing adoption,
//! scanner authority, authenticated-entry funding, or successful lowering claim.
use super::*;
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Debug)]
struct FileFact {
    #[cfg(unix)]
    backing: (u64, u64),
    digest: [u8; 32],
    bytes: Vec<u8>,
}

impl FileFact {
    fn capture(file: &PublicFile) -> Self {
        assert!(file.size() <= (CHUNK * 8) as u64, "bounded tiny snapshot only");
        let mut bytes = vec![0; usize::try_from(file.size()).unwrap()];
        file.read(0, &mut bytes).unwrap();
        #[cfg(unix)]
        let backing = file.backing().unwrap().expect("Unix fixture requires physical file identity");
        Self {
            #[cfg(unix)]
            backing: (backing.device, backing.file),
            digest: file.digest(),
            bytes,
        }
    }

    fn check(&self, file: &PublicFile) {
        let actual = Self::capture(file);
        // Identifiers are compared only while original snapshots remain live,
        // never after close when the filesystem may reuse them. No Arc claim.
        #[cfg(unix)]
        assert_eq!(self.backing, actual.backing);
        assert_eq!(self.digest, actual.digest);
        assert_eq!(self.bytes, actual.bytes);
    }
}

struct PairFact {
    key: String,
    key_heap: usize,
    shape_heap: usize,
    raw: FileFact,
    encoded: FileFact,
}

struct Witness {
    root: usize,
    directory: usize,
    shapes: usize,
    snapshots: (usize, usize, usize),
    pairs: Vec<PairFact>,
    next: usize,
}

impl Witness {
    fn capture(owner: &SourceCollector<Collection>) -> Self {
        let state = owner.payload().unwrap();
        assert!((1..=32).contains(&state.shapes.len()), "bounded tiny fixture only");
        let directory: Arc<dyn pllm_core::public_file::SnapshotDirectory> = owner.directory().clone();
        assert!(Arc::ptr_eq(&directory, &state.directory));
        assert_eq!((state.cursor, state.offset), (state.shapes.len(), 0));
        assert_eq!(state.snapshots.len(), state.shapes.len());
        let pairs = state.shapes.iter().zip(&state.snapshots).map(|((key, shape), snapshot)| {
            let tensor = &owner.manifest().tensors[key];
            assert_eq!(tensor.shape, *shape);
            assert_eq!(tensor.digest, snapshot.encoded.digest());
            if !state.gamma_keys.contains(key) { assert!(tensor.public_q18.is_none()); }
            PairFact {
                key: key.clone(), key_heap: key.as_ptr() as usize, shape_heap: shape.as_ptr() as usize,
                raw: FileFact::capture(&snapshot.raw), encoded: FileFact::capture(&snapshot.encoded),
            }
        }).collect();
        Self {
            root: state.root.budget() as *const _ as usize,
            directory: Arc::as_ptr(&state.directory) as *const () as usize,
            shapes: state.shapes.as_ptr() as usize,
            snapshots: (state.snapshots.as_ptr() as usize, state.snapshots.len(), state.snapshots.capacity()),
            pairs, next: 0,
        }
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Rc<RefCell<Witness>>>> = const { RefCell::new(None) };
}

struct Scope;
impl Scope {
    fn arm(witness: &Rc<RefCell<Witness>>) -> Self {
        ACTIVE.with(|slot| {
            let mut slot = slot.borrow_mut();
            assert!(slot.is_none());
            *slot = Some(Rc::clone(witness));
        });
        Self
    }
}
impl Drop for Scope {
    fn drop(&mut self) { ACTIVE.with(|slot| { slot.borrow_mut().take(); }); }
}

// Called only after the real retained raw read AND real importer append return.
// Observer cannot return a grant/error, replace owners, or bypass any boundary.
pub(in super::super) fn after_append(state: &Collection, key: &str, offset: usize, bytes: &[u8]) {
    ACTIVE.with(|slot| {
        let slot = slot.borrow();
        let Some(witness) = slot.as_ref() else { return };
        let mut w = witness.borrow_mut();
        // Fixtures use one bounded frame per tensor. Exact ordered identity is
        // checked throughout consuming finish, not addresses of moved headers.
        assert_eq!(state.root.budget() as *const _ as usize, w.root);
        assert_eq!(Arc::as_ptr(&state.directory) as *const () as usize, w.directory);
        assert_eq!(state.shapes.as_ptr() as usize, w.shapes);
        assert_eq!((state.snapshots.as_ptr() as usize, state.snapshots.len(), state.snapshots.capacity()), w.snapshots);
        let ordinal = w.next;
        let pair = &w.pairs[ordinal];
        assert_eq!(key, pair.key);
        assert_eq!(offset, 0);
        assert_eq!(bytes, pair.raw.bytes);
        for (((key, shape), snapshot), expected) in state.shapes.iter().zip(&state.snapshots).zip(&w.pairs) {
            assert_eq!(key, &expected.key);
            assert_eq!(key.as_ptr() as usize, expected.key_heap);
            assert_eq!(shape.as_ptr() as usize, expected.shape_heap);
            expected.raw.check(&snapshot.raw);
            expected.encoded.check(&snapshot.encoded);
        }
        w.next += 1;
    });
}

fn owner(p: &Publisher) -> &SourceCollector<Collection> {
    let Stage::Collecting(owner) = &p.compact.as_deref().unwrap().stage else { panic!("not collecting") };
    owner
}

fn with_retirement(body: impl FnOnce(&mut Publisher)) {
    let mut publisher = pending_fixture();
    let primary = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(&mut publisher)));
    let retirement = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| publisher.compact_retire()));
    match (primary, retirement) {
        (Ok(()), Ok(retired)) => retired.unwrap(),
        (Ok(()), Err(panic)) => std::panic::resume_unwind(panic),
        (Err(primary), retirement) => {
            if !matches!(retirement, Ok(Ok(()))) {
                use std::io::Write;
                let _ = writeln!(std::io::stderr(), "structural PUMA fixture: explicit retirement also failed");
            }
            std::panic::resume_unwind(primary);
        }
    }
    let compact = publisher.compact.as_deref().unwrap();
    assert!(matches!(compact.stage, Stage::Retired));
    assert!(matches!(compact.custody.as_ref().unwrap().state, CompactDirectoryState::Retired));
}

fn transfer(zero: f32) -> ([u8; 32], Vec<u8>, [u8; 32], Vec<u8>) {
    let mut result = None;
    with_retirement(|p| {
        p.compact_start().unwrap();
        let (_, _, values) = crate::replicated_decoder::tests::fixture_sources("qwen2", false);
        let shapes = p.shapes().to_vec();
        let first = &shapes[0].0;
        assert!(!owner(p).payload().unwrap().gamma_keys.contains(first));
        for (key, shape) in &shapes {
            let count: usize = shape.iter().product();
            assert!((1..=CHUNK).contains(&count));
            let bytes = if key == first { zero.to_le_bytes().repeat(count) } else {
                values[key].iter().flat_map(|v| (*v as f32 / ONE as f32).to_le_bytes()).collect()
            };
            // Real public typed append, no synthetic records or cursor advance.
            p.append_compact_typed(key, 0, &bytes).unwrap();
        }
        let witness = Rc::new(RefCell::new(Witness::capture(owner(p))));
        let directory = Arc::as_ptr(&p.compact.as_deref().unwrap().custody.as_ref().unwrap().directory);
        let _scope = Scope::arm(&witness);
        assert_eq!(p.seal(&[0, 1, 1, 2]), Err("PUMA truncation rejected: Binding".into()));
        let w = witness.borrow();
        assert_eq!(w.next, w.pairs.len(), "all real feed appends must precede existing lowering refusal");
        let pair = &w.pairs[0];
        assert_eq!(pair.raw.bytes, zero.to_le_bytes().repeat(shapes[0].1.iter().product()));
        assert_eq!(pair.encoded.bytes, 0i64.to_le_bytes().repeat(shapes[0].1.iter().product()));
        #[cfg(unix)]
        assert_ne!(pair.raw.backing, pair.encoded.backing);
        result = Some((pair.raw.digest, pair.raw.bytes.clone(), pair.encoded.digest, pair.encoded.bytes.clone()));
        // Observations retain no file handles. Only failed stage and explicit
        // directory retirement are checked; no physical close acknowledgement.
        let compact = p.compact.as_deref().unwrap();
        assert_eq!(Arc::as_ptr(&compact.custody.as_ref().unwrap().directory), directory);
        assert!(matches!(compact.stage, Stage::Retired));
        assert!(matches!(compact.custody.as_ref().unwrap().state, CompactDirectoryState::Failed));
        assert!(p.manifest().is_err());
        assert_eq!(p.append_compact_typed(first, 0, &zero.to_le_bytes()), Err(Error::Binding));
    });
    result.unwrap()
}

#[test]
fn structural_puma_consuming_finish_preserves_snapshot_pair_and_signed_zero_raw_distinction() {
    let positive = transfer(0.0);
    let negative = transfer(-0.0);
    // Actual append/scan/file/read/import statements above, not a float model.
    assert_ne!(positive.0, negative.0);
    assert_ne!(positive.1, negative.1);
    assert_eq!(positive.2, negative.2);
    assert_eq!(positive.3, negative.3);
}
