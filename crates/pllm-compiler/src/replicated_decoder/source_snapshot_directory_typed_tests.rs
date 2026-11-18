//! Private fixtures exercise the actual owner implementations, not trait proxies.
use super::*;
use pllm_core::public_file::{FileBacking, PublicFileWriter};
use std::{mem::{align_of, align_of_val, size_of, size_of_val},
    sync::{MutexGuard, PoisonError, atomic::{AtomicUsize, Ordering}}};

fn root() -> OwnedBudget { OwnedBudget::new(pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES).unwrap() }
fn raw(root: &OwnedBudget) -> Arc<RawSnapshotDirectory> {
    Arc::new(RawSnapshotDirectory {
        path: std::sync::OnceLock::new(),
        state: std::sync::Mutex::new(RawDirectoryState {
            anchor: None, directory: None, retained: None, attempted: false,
            retire_attempted: false, retired: false, acquisition_unknown: false,
            source_sponsor: None, directory_tail: None,
        }),
        charge: root.charge_external(size_of::<RawSnapshotDirectory>()).unwrap(),
    })
}
fn wrapped(raw: Arc<RawSnapshotDirectory>) -> OwnedSnapshotDirectory {
    OwnedSnapshotDirectory { payload: None, pending: Some(raw), source_sponsor: std::sync::OnceLock::new() }
}
fn unavailable() -> OwnedSnapshotDirectory {
    OwnedSnapshotDirectory { payload: None, pending: None, source_sponsor: std::sync::OnceLock::new() }
}
fn fallback(root: &OwnedBudget) -> OwnedSnapshotDirectory {
    let directory = tempfile::tempdir().unwrap();
    let anchor = tempfile::tempfile_in(directory.path()).unwrap();
    let payload = root.charge_external(size_of::<DirectoryPayload>()).unwrap()
        .try_build(|_| Ok(DirectoryPayload { anchor, directory, directory_tail: None })).unwrap();
    OwnedSnapshotDirectory { payload: Some(payload), pending: None,
        source_sponsor: std::sync::OnceLock::new() }
}
fn observed(file: &File) -> FileBacking {
    #[cfg(unix)] {
        use std::os::unix::fs::MetadataExt;
        let metadata = file.metadata().unwrap();
        FileBacking { device: metadata.dev(), file: metadata.ino(), allocated_bytes: metadata.blocks()*512 }
    }
    #[cfg(not(unix))] { let _ = file; FileBacking { device: 0, file: 0, allocated_bytes: 0 } }
}

#[cfg(unix)]
#[test]
fn typed_owned_fallback_real_anchor_and_unavailable_parity() {
    let root = root();
    let owner = Arc::new(fallback(&root));
    let file = tempfile::tempfile_in(owner.path()).unwrap();
    let backing = observed(&file);
    assert_eq!(owner.check_file(backing), Ok(()));
    assert_eq!(owner.check_file_typed(backing), Ok(()));
    let foreign = FileBacking { device: backing.device ^ 1, ..backing };
    assert_eq!(owner.check_file(foreign).err().as_deref(), Some("snapshot filesystem differs from retained anchor"));
    assert_eq!(owner.check_file_typed(foreign), Err(SnapshotDirectoryError::DeviceMismatch));
    let absent = unavailable();
    assert_eq!(absent.check_file(backing).err().as_deref(), Some("directory unavailable"));
    assert_eq!(absent.check_file_typed(backing), Err(SnapshotDirectoryError::Unavailable));
    let mut writer = PublicFileWriter::new_computed_in_typed(1, owner).unwrap();
    writer.write_typed(b"x").unwrap(); assert_eq!(writer.finish_typed().unwrap().size(), 1);
}

#[cfg(unix)]
#[test]
fn typed_raw_and_owned_delegation_preserve_priority_and_state() {
    let root = root(); let raw = raw(&root); let owner = wrapped(raw.clone());
    let backing = observed(&tempfile::tempfile().unwrap());
    assert_eq!(raw.check_file(backing).err().as_deref(), Some("raw directory not started"));
    assert_eq!(owner.check_file_typed(backing), Err(SnapshotDirectoryError::Unavailable));
    // Actual check intentionally does not inspect attempted/acquisition_unknown
    // or directory presence. A real retained anchor suffices for this check.
    {
        let mut state = raw.state.lock().unwrap();
        state.anchor = Some(tempfile::tempfile().unwrap());
        state.acquisition_unknown = true;
    }
    let backing = observed(raw.state.lock().unwrap().anchor.as_ref().unwrap());
    assert_eq!(owner.check_file(backing), Ok(()));
    assert_eq!(owner.check_file_typed(backing), Ok(()));
    let foreign = FileBacking { device: backing.device ^ 1, ..backing };
    assert_eq!(owner.check_file(foreign).err().as_deref(), Some("raw snapshot device differs"));
    assert_eq!(owner.check_file_typed(foreign), Err(SnapshotDirectoryError::DeviceMismatch));
    for attempted in [false, true] {
        {
            let mut state = raw.state.lock().unwrap();
            state.retired = !attempted; state.retire_attempted = attempted;
            state.anchor = None;
        }
        assert_eq!(owner.check_file(backing).err().as_deref(), Some("raw directory retired"));
        assert_eq!(owner.check_file_typed(backing), Err(SnapshotDirectoryError::Retired));
        assert!(raw.state.try_lock().is_ok(), "caller guard released on refusal");
    }
}

#[cfg(unix)]
#[test]
fn typed_actual_started_raw_is_not_started_or_retired_by_check_or_finish() {
    let root = root(); let raw = raw(&root);
    raw.start(RawSnapshotDirectory::parent_device().unwrap()).unwrap();
    let owner = Arc::new(wrapped(raw.clone()));
    let mut writer = PublicFileWriter::new_computed_in_typed(1, owner).unwrap();
    writer.write_typed(b"x").unwrap();
    let snapshot = writer.finish_typed().unwrap();
    {
        let state = raw.state.lock().unwrap();
        assert!(state.attempted); assert!(!state.retired); assert!(!state.retire_attempted);
        assert!(state.retained.as_ref().is_some_and(|v| Arc::ptr_eq(v, &raw)));
        assert!(state.anchor.is_some()); assert!(state.directory.is_some());
    }
    drop(snapshot);
    raw.retire().unwrap();
    assert!(raw.state.lock().unwrap().retained.is_none());
}

// Higher-ranked actual item witness. No pointer coercion or surrogate guard.
fn poison_item<F>(f: F)
where F: for<'a> FnOnce(PoisonError<MutexGuard<'a, RawDirectoryState>>) -> SnapshotDirectoryError {
    assert_eq!(size_of_val(&f), 0); assert_eq!(align_of_val(&f), 1);
    assert_eq!(size_of::<&F>(), size_of::<usize>());
    let root = root(); let raw = raw(&root);
    let anchor = tempfile::tempfile().unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().to_owned();
    {
        let mut state = raw.state.lock().unwrap();
        state.anchor = Some(anchor); state.directory = Some(directory);
        state.retained = Some(raw.clone());
        state.directory_tail = Some(DirectoryTail { prepaid_work: 17 });
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut guard = raw.state.lock().unwrap(); guard.retired = true;
        panic!("poison actual RawDirectoryState");
    }));
    // Poison wins over retired with anchor PRESENT; both production overrides use
    // the named item, and legacy exact String remains unchanged.
    let backing = observed(&tempfile::tempfile().unwrap());
    assert_eq!(raw.check_file(backing).err().as_deref(), Some("raw directory poisoned"));
    assert_eq!(raw.check_file_typed(backing), Err(SnapshotDirectoryError::Poisoned));
    assert_eq!(wrapped(raw.clone()).check_file_typed(backing), Err(SnapshotDirectoryError::Poisoned));
    let error = match raw.state.lock() { Err(e) => e, Ok(_) => panic!("poison remains") };
    fn borrowed_layout<'a, F>(_: &F, error: &PoisonError<MutexGuard<'a, RawDirectoryState>>) {
        use std::{convert::Infallible, ops::ControlFlow};
        type E = SnapshotDirectoryError;
        assert_eq!(size_of_val(error), size_of::<PoisonError<MutexGuard<'a, RawDirectoryState>>>());
        assert_eq!(align_of_val(error), align_of::<PoisonError<MutexGuard<'a, RawDirectoryState>>>());
        assert!(size_of::<(F, (PoisonError<MutexGuard<'a, RawDirectoryState>>,))>() >= size_of_val(error));
        assert!(size_of::<(std::sync::LockResult<MutexGuard<'a, RawDirectoryState>>, F)>() >= size_of_val(error));
        assert!(size_of::<Result<MutexGuard<'a, RawDirectoryState>, E>>() >= size_of::<MutexGuard<'a, RawDirectoryState>>());
        assert!(size_of::<ControlFlow<Result<Infallible,E>,MutexGuard<'a, RawDirectoryState>>>() >= size_of::<MutexGuard<'a, RawDirectoryState>>());
    }
    borrowed_layout(&f, &error);
    let received = f(error); assert_eq!(received, SnapshotDirectoryError::Poisoned);
    let mut error = match raw.state.try_lock() {
        Err(std::sync::TryLockError::Poisoned(e)) => e,
        _ => panic!("helper must unlock and preserve poison"),
    };
    // Inspecting through get_ref does not clear poison or move the guard/state.
    assert!(error.get_ref().anchor.is_some()); assert!(error.get_ref().retired);
    assert!(!error.get_ref().retire_attempted);
    assert!(error.get_ref().directory.is_some()); assert!(path.exists());
    assert!(error.get_ref().retained.as_ref().is_some_and(|v| Arc::ptr_eq(v,&raw)));
    assert_eq!(error.get_ref().directory_tail.as_ref().unwrap().prepaid_work,17);
    // Test fixture teardown only: production check/helper never breaks retention.
    let retained = error.get_mut().retained.take(); drop(error); drop(retained);
}

#[derive(Debug)]
struct Payload(Arc<AtomicUsize>);
impl std::fmt::Display for Payload {
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { panic!("must not format") }
}
impl std::error::Error for Payload {}
impl Drop for Payload { fn drop(&mut self) { self.0.fetch_add(1, Ordering::SeqCst); } }

#[test]
fn typed_directory_actual_named_error_helpers_and_guard_lifetimes() {
    poison_item(raw_directory_poison_error);
    fn io_item<F: FnOnce(std::io::Error) -> SnapshotDirectoryError>(f: F) {
        assert_eq!(size_of_val(&f), 0); assert_eq!(align_of_val(&f), 1);
        assert!(size_of::<(F,(std::io::Error,))>() >= size_of::<std::io::Error>());
        assert_eq!(size_of::<&F>(),size_of::<usize>());
        assert_eq!(size_of::<&mut F>(),size_of::<usize>());
        assert!(size_of::<(Result<std::fs::Metadata,std::io::Error>,F)>() >= size_of::<std::io::Error>());
        assert!(size_of::<Result<std::fs::Metadata,SnapshotDirectoryError>>() >= size_of::<std::fs::Metadata>());
        assert!(size_of::<std::ops::ControlFlow<Result<std::convert::Infallible,SnapshotDirectoryError>,std::fs::Metadata>>() >= size_of::<std::fs::Metadata>());
        let drop_item = std::mem::drop::<std::io::Error>;
        assert_eq!((size_of_val(&drop_item),align_of_val(&drop_item)),(0,1));
        let root = root(); let raw = raw(&root);
        let drops = Arc::new(AtomicUsize::new(0));
        let guard = raw.state.lock().unwrap();
        let result = Err::<(),_>(std::io::Error::new(std::io::ErrorKind::Other, Payload(drops.clone()))).map_err(f);
        assert_eq!(drops.load(Ordering::SeqCst), 1); assert_eq!(result, Err(SnapshotDirectoryError::Io));
        assert!(matches!(raw.state.try_lock(), Err(std::sync::TryLockError::WouldBlock)));
        drop(guard); assert!(raw.state.try_lock().is_ok());
    }
    io_item(directory_io_error);
    // This constructed native error tests erasure/drop ordering, not an injected
    // metadata result. No safe live-owned-descriptor metadata failure fixture is
    // available here; never close somebody else's live File to fabricate one.
}

#[test]
fn typed_directory_emitter_actual_definition_source_contract() {
    // Strings are lexical assertions, never duplicated callable witnesses.
    let compact: String = include_str!("source_snapshot_directory.rs").chars()
        .filter(|c| !c.is_whitespace()).collect();
    assert_eq!(compact.matches("fndirectory_io_error(").count(),1);
    assert_eq!(compact.matches("fnraw_directory_poison_error<'a>(").count(),1);
    assert!(compact.contains("fndirectory_io_error(error:std::io::Error)->SnapshotDirectoryError{std::mem::drop(error);SnapshotDirectoryError::Io}"));
    assert!(compact.contains("fnraw_directory_poison_error<'a>(error:std::sync::PoisonError<std::sync::MutexGuard<'a,RawDirectoryState>>,)->SnapshotDirectoryError{std::mem::drop(error);SnapshotDirectoryError::Poisoned}"));
    assert!(compact.contains("let$state=$self.state.lock().map_err($poison)?;if$state.retired||$state.retire_attempted{returnErr($retired);}"));
    assert!(compact.contains("ifletSome($pending)=&$self.pending{return$pending.$delegate($file);}"));
    assert!(compact.contains("emit_owned_check!(check_file_typed,self,file,pending,anchor,SnapshotDirectoryError,check_file_typed,SnapshotDirectoryError::Unavailable,directory_io_error,SnapshotDirectoryError::DeviceMismatch,SnapshotDirectoryError::Unsupported);"));
    assert!(compact.contains("emit_raw_check!(check_file_typed,self,file,state,anchor,SnapshotDirectoryError,raw_directory_poison_error,SnapshotDirectoryError::Retired,SnapshotDirectoryError::Unavailable,directory_io_error,SnapshotDirectoryError::DeviceMismatch,SnapshotDirectoryError::Unsupported);"));
    assert!(compact.contains("emit_raw_check!(check_file,self,file,state,anchor,String,|_|\"rawdirectorypoisoned\",\"rawdirectoryretired\".into(),\"rawdirectorynotstarted\",|e|e.to_string(),\"rawsnapshotdevicediffers\".into(),\"rawfilesystemunsupported\".into());"));
}

#[test]
fn typed_directory_native_destructor_unwind_releases_caller_guard() {
    #[derive(Debug)]
    struct Unwinds(Arc<AtomicUsize>);
    impl std::fmt::Display for Unwinds {
        fn fmt(&self,_:&mut std::fmt::Formatter<'_>)->std::fmt::Result { panic!("no Display") }
    }
    impl std::error::Error for Unwinds {}
    impl Drop for Unwinds {
        fn drop(&mut self) { self.0.fetch_add(1,Ordering::SeqCst); panic!("opaque native destructor"); }
    }
    let root = root(); let raw = raw(&root);
    let drops = Arc::new(AtomicUsize::new(0));
    let received = AtomicUsize::new(0);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = raw.state.lock().unwrap();
        let _ = directory_io_error(std::io::Error::new(std::io::ErrorKind::Other,Unwinds(drops.clone())));
        received.fetch_add(1,Ordering::SeqCst);
    }));
    assert!(result.is_err()); assert_eq!(drops.load(Ordering::SeqCst),1);
    assert_eq!(received.load(Ordering::SeqCst),0);
    assert!(matches!(raw.state.try_lock(),Err(std::sync::TryLockError::Poisoned(_))));
}

#[cfg(not(unix))]
#[test]
fn typed_non_unix_still_checks_lock_and_retirement_before_unsupported() {
    let root = root(); let raw = raw(&root);
    let backing = observed(&tempfile::tempfile().unwrap());
    assert_eq!(unavailable().check_file_typed(backing), Err(SnapshotDirectoryError::Unsupported));
    assert_eq!(raw.check_file_typed(backing), Err(SnapshotDirectoryError::Unsupported));
    raw.state.lock().unwrap().retired = true;
    assert_eq!(raw.check_file_typed(backing), Err(SnapshotDirectoryError::Retired));
}

#[test]
fn typed_actual_owner_independent_endpoint_census() {
    use std::{convert::Infallible, fs::Metadata, ops::ControlFlow};
    type E = SnapshotDirectoryError;
    type G<'a> = MutexGuard<'a,RawDirectoryState>;
    let mut rows = Vec::new();
    macro_rules! row {
        ($owner:literal,$branch:literal,$n:expr,$t:ty) => {
            rows.push(($owner,$branch,$n as usize,size_of::<$t>(),align_of::<$t>()));
        };
    }
    row!("Owned actual/formal tuple","entry",2,(&OwnedSnapshotDirectory,FileBacking));
    row!("pending Option borrow/match","entry",1,&Option<Arc<RawSnapshotDirectory>>);
    row!("pending Some binding","delegation",1,&Arc<RawSnapshotDirectory>);
    row!("Raw delegation actual/formal tuple","delegation",2,(&RawSnapshotDirectory,FileBacking));
    row!("pending Arc::deref actual/formal","delegation",2,(&Arc<RawSnapshotDirectory>,));
    row!("pending Arc::deref return/receipt","delegation",2,&RawSnapshotDirectory);
    row!("delegation result/receipt/outer return/consumer receipt","delegation",4,Result<(),E>);
    row!("payload as_ref receiver actual/formal","Unix fallback",2,(&Option<OwnedCharged<DirectoryPayload>>,));
    row!("as_ref return/ok_or receiver","Unix fallback",2,Option<&OwnedCharged<DirectoryPayload>>);
    row!("Unavailable eager argument","Unix fallback",1,E);
    row!("payload ok_or return","Unix fallback",1,Result<&OwnedCharged<DirectoryPayload>,E>);
    row!("payload ? ControlFlow","Unix fallback",1,ControlFlow<Result<Infallible,E>,&OwnedCharged<DirectoryPayload>>);
    row!("payload ? residual","absent fallback",1,Result<Infallible,E>);
    row!("payload() receiver actual/formal","Unix fallback present",2,(&OwnedCharged<DirectoryPayload>,));
    row!("payload return/receipt","Unix fallback present",2,&DirectoryPayload);
    row!("OwnedCharged::payload body &self.payload","Unix fallback present",1,&DirectoryPayload);
    row!("anchor metadata actual/formal","Unix fallback present",2,(&File,));
    row!("metadata native return/map receiver","Unix fallback present",2,Result<Metadata,std::io::Error>);
    row!("metadata mapped return","Unix fallback present",1,Result<Metadata,E>);
    row!("metadata ? ControlFlow","Unix fallback present",1,ControlFlow<Result<Infallible,E>,Metadata>);
    row!("metadata ? residual","Unix fallback native error",1,Result<Infallible,E>);
    row!("anchor Metadata binding","Unix fallback metadata success",1,Metadata);
    row!("device field read/dev return/receipt","Unix fallback metadata success",3,u64);
    row!("dev receiver actual/formal","Unix fallback metadata success",2,(&Metadata,));
    row!("device != result","Unix fallback metadata success",1,bool);
    row!("DeviceMismatch enum construction","Unix fallback mismatch",1,E);
    row!("Unavailable outward return/consumer receipt","Unix fallback absent",2,Result<(),E>);
    row!("Io outward return/consumer receipt","Unix fallback native error",2,Result<(),E>);
    row!("DeviceMismatch outward return/consumer receipt","Unix fallback mismatch",2,Result<(),E>);
    row!("Ok unit and result return/receipt","Unix fallback match",2,Result<(),E>);
    row!("unsupported file borrow","non-Unix fallback",1,FileBacking);
    row!("Unsupported enum construction","non-Unix fallback",1,E);
    row!("unsupported result return/receipt","non-Unix fallback",2,Result<(),E>);
    row!("Owned Metadata retirement endpoint","initialized fallback exits/unwind",1,&mut Metadata);
    row!("Raw actual/formal tuple","entry",2,(&RawSnapshotDirectory,FileBacking));
    row!("lock receiver actual/formal","entry",2,(&std::sync::Mutex<RawDirectoryState>,));
    // 'static here spells only a layout representative. Real borrowed guard
    // and PoisonError ABI are measured independently by poison_item above.
    row!("raw LockResult return/map receiver","lock reached",2,std::sync::LockResult<G<'static>>);
    row!("mapped lock result","lock reached",1,Result<G<'static>,E>);
    row!("lock ? ControlFlow","lock reached",1,ControlFlow<Result<Infallible,E>,G<'static>>);
    row!("lock ? residual","poison",1,Result<Infallible,E>);
    row!("bound state guard","lock success",1,G<'static>);
    row!("state deref actual/formal for two reads","retirement guard",4,(&G<'static>,));
    row!("state deref returned/received references for two reads","retirement guard",4,&RawDirectoryState);
    row!("retired/retire_attempted reads and || result","retirement guard",3,bool);
    row!("Retired enum construction","retirement refusal",1,E);
    row!("Retired result return/receipt","retirement refusal",2,Result<(),E>);
    row!("state deref actual/formal for anchor","Unix not retired",2,(&G<'static>,));
    row!("state deref returned/received reference for anchor","Unix not retired",2,&RawDirectoryState);
    row!("anchor Option receiver actual/formal","Unix not retired",2,(&Option<File>,));
    row!("anchor as_ref return/ok_or receiver","Unix not retired",2,Option<&File>);
    row!("Unavailable eager argument","Unix not retired",1,E);
    row!("anchor ok_or return","Unix not retired",1,Result<&File,E>);
    row!("anchor ? ControlFlow","Unix not retired",1,ControlFlow<Result<Infallible,E>,&File>);
    row!("anchor ? residual","Unix missing anchor",1,Result<Infallible,E>);
    row!("metadata actual/formal","Unix anchor present",2,(&File,));
    row!("metadata native return/map receiver","Unix anchor present",2,Result<Metadata,std::io::Error>);
    row!("metadata mapped result","Unix anchor present",1,Result<Metadata,E>);
    row!("metadata ? ControlFlow","Unix anchor present",1,ControlFlow<Result<Infallible,E>,Metadata>);
    row!("metadata ? residual","Unix native error",1,Result<Infallible,E>);
    row!("Poisoned outward return/consumer receipt","poison",2,Result<(),E>);
    row!("Unavailable outward return/consumer receipt","Unix missing anchor",2,Result<(),E>);
    row!("Io outward return/consumer receipt","Unix native error",2,Result<(),E>);
    row!("anchor Metadata binding","Unix metadata success",1,Metadata);
    row!("device field/dev return/receipt","Unix metadata success",3,u64);
    row!("dev receiver actual/formal","Unix metadata success",2,(&Metadata,));
    row!("device comparison","Unix metadata success",1,bool);
    row!("DeviceMismatch enum construction","Unix mismatch",1,E);
    row!("mismatch result return/receipt","Unix mismatch",2,Result<(),E>);
    row!("Ok result return/receipt","Unix device match",2,Result<(),E>);
    row!("unsupported file borrow","non-Unix, after lock and retirement",1,FileBacking);
    row!("Unsupported enum construction","non-Unix, after lock and retirement",1,E);
    row!("Unsupported result return/receipt","non-Unix",2,Result<(),E>);
    row!("Raw Metadata retirement","Unix initialized exit/unwind",1,&mut Metadata);
    row!("guard unlock retirement endpoint","each initialized exit/unwind, disjoint union",6,&mut G<'static>);
    row!("two io helper incoming/drop actual/formal","Owned fallback OR Raw; union",6,(std::io::Error,));
    row!("two io helper error destructor endpoint","Err only",2,&mut std::io::Error);
    row!("two io helper unit return/receipt","normal destructor return",4,());
    row!("two Io enum construction/return/receipt","Err only",6,E);
    row!("poison helper incoming formal/drop actual/formal","poison only",3,(PoisonError<G<'static>>,));
    row!("poison drop guard/unlock endpoint","poison only; never state fields",1,&mut G<'static>);
    row!("poison drop unit return/receipt","normal unlock return",2,());
    row!("Poisoned enum construction/return/receipt","poison only",3,E);
    fn io_slots<F: FnOnce(std::io::Error)->E>(rows: &mut Vec<Endpoint<'static>>,owner: &'static str,f:F) {
        rows.push((owner,"named item expression",1,size_of_val(&f),std::mem::align_of_val(&f)));
        rows.push((owner,"map receiver/adapter tuple",1,size_of::<(Result<Metadata,std::io::Error>,F)>(),align_of::<(Result<Metadata,std::io::Error>,F)>()));
        rows.push((owner,"FnOnce self/input tuple",1,size_of::<(F,(std::io::Error,))>(),align_of::<(F,(std::io::Error,))>()));
    }
    fn poison_slots<F>(rows: &mut Vec<Endpoint<'static>>,f:F)
    where F: for<'a> FnOnce(PoisonError<G<'a>>)->E {
        rows.push(("Raw poison item","named item expression",1,size_of_val(&f),std::mem::align_of_val(&f)));
        rows.push(("Raw poison item","map receiver/adapter tuple",1,size_of::<(std::sync::LockResult<G<'static>>,F)>(),align_of::<(std::sync::LockResult<G<'static>>,F)>()));
        rows.push(("Raw poison item","FnOnce self/input tuple",1,size_of::<(F,(PoisonError<G<'static>>,))>(),align_of::<(F,(PoisonError<G<'static>>,))>()));
    }
    io_slots(&mut rows,"Owned directory_io_error",directory_io_error);
    io_slots(&mut rows,"Raw directory_io_error",directory_io_error);
    poison_slots(&mut rows,raw_directory_poison_error);
    let union = rows.iter().try_fold(0usize,|sum,(_,_,n,s,_)|
        n.checked_mul(*s).and_then(|v| sum.checked_add(v))).unwrap();
    let expected = assert_endpoint_oracle(&rows, OWNER_CHECK_ENDPOINTS);
    assert_eq!(union,expected);
    #[cfg(unix)] {
        // Partition handwritten standalone rows BEFORE nonlinear potential.
        let raw_start = rows.iter().position(|r| r.0 == "Raw actual/formal tuple").unwrap();
        let raw_end = rows.iter().position(|r| r.0 == "guard unlock retirement endpoint").unwrap();
        let mut raw_n = 0u64; let mut raw_b = 0usize;
        for &(key,branch,n,b,_) in &rows[raw_start..=raw_end] {
            if key == "Raw actual/formal tuple" || branch.starts_with("non-Unix") { continue; }
            // Keep local construction; outer transfer belongs to core.
            let count = if key.contains("result return/receipt") || key.contains("outward return/consumer receipt") { 1 } else { n };
            raw_n += count as u64; raw_b += count*b;
        }
        for &(_,_,n,b,_) in rows.iter().filter(|r| r.0 == "Raw directory_io_error" || r.0 == "Raw poison item") {
            raw_n += n as u64; raw_b += n*b;
        }
        let io = [(3u64,size_of::<(std::io::Error,)>()),(1,size_of::<&mut std::io::Error>()),
            (2,0),(3,size_of::<E>()),(1,0)]; // last: actual ZST drop item
        let poison = [(3u64,size_of::<(PoisonError<G<'static>>,)>()),
            (1,size_of::<&mut G<'static>>()),(2,0),(3,size_of::<E>()),(1,0)];
        for (n,b) in io.into_iter().chain(poison) { raw_n += n; raw_b += n as usize*b; }
        raw_n += 12; // six guard unit return/receipt pairs
        let direct = directory_interior_logical_quote_v1(DirectoryLogicalCase::DirectRaw).unwrap();
        assert_directory_logical(direct.check,raw_n+1,29,raw_b+size_of::<(&RawSnapshotDirectory,FileBacking)>());
        assert_eq!((direct.check.helper_calls,direct.check.visits),(29,157));
        let pending_b = size_of::<(&OwnedSnapshotDirectory,FileBacking)>()
            + size_of::<&Option<Arc<RawSnapshotDirectory>>>() + size_of::<bool>()
            + size_of::<&Arc<RawSnapshotDirectory>>() + 2*size_of::<(&Arc<RawSnapshotDirectory>,)>()
            + 2*size_of::<&RawSnapshotDirectory>() + 2*size_of::<(&RawSnapshotDirectory,FileBacking)>()
            + 2*size_of::<Result<(),E>>();
        let pending = directory_interior_logical_quote_v1(DirectoryLogicalCase::OwnedPendingRaw).unwrap();
        assert_directory_logical(pending.check,raw_n+12,31,raw_b+pending_b);
        assert_eq!((pending.check.helper_calls,pending.check.visits),(31,172));
        let mut n = 0u64; let mut b = 0usize;
        for &(key,branch,count,bytes,_) in rows.iter().take(raw_start) {
            if !branch.starts_with("Unix") && !branch.starts_with("absent fallback")
                && !branch.starts_with("initialized fallback") { continue; }
            let count = if key.contains("outward return/consumer receipt") || key == "Ok unit and result return/receipt" { 1 } else { count };
            n += count as u64; b += count*bytes;
        }
        for &(_,_,count,bytes,_) in rows.iter().filter(|r| r.0 == "Owned directory_io_error") {
            n += count as u64; b += count*bytes;
        }
        for (count,bytes) in io { n += count; b += count as usize*bytes; }
        let head = size_of::<(&OwnedSnapshotDirectory,FileBacking)>()
            + size_of::<&Option<Arc<RawSnapshotDirectory>>>() + size_of::<bool>();
        let fallback = directory_interior_logical_quote_v1(DirectoryLogicalCase::OwnedFallback).unwrap();
        assert_directory_logical(fallback.check,n+3,14,b+head);
        assert_eq!((fallback.check.helper_calls,fallback.check.visits),(14,77));
    }
    assert!(!std::mem::needs_drop::<E>());
    let returned_error_backing = 0usize;
    let returned_success_backing = 0usize; // check returns (), not a new owner
    assert_eq!((returned_error_backing,returned_success_backing),(0,0));
    eprintln!("actual owner logical endpoint conservative union={union}; Owned delegation/fallback and Raw errors/success/disjoint exits included together. File::metadata, MetadataExt::dev, Mutex::lock, MutexGuard::drop/unlock and io::Error::drop internals opaque; no retained owner/state-field destruction in borrowed checks. Local OwnedCharged::payload is expanded, not opaque. Path bodies inventoried separately; not native backing/work closure");
}

type Endpoint<'a> = (&'a str,&'a str,usize,usize,usize);
fn assert_directory_logical(q: pllm_core::public_file::PublicFileLogicalWork, n: u64, k: u64, b: usize) {
    let v = n as u128 + 2*k as u128;
    let p = 2*b as u128*(v+1);
    assert_eq!((q.helper_calls as u128,q.visits as u128,q.potential_bytes as u128,q.control_bytes),
        (k as u128,v,p,b));
    assert_eq!(q.total_work().unwrap() as u128,k as u128+v+p);
}
// Independent fixed key/count oracle; layouts are actual target observations.
// factor connects a single path body to 1/2/3 reached constructor invocations.
fn checked_endpoint_oracle(rows: &[Endpoint<'_>], specification: &str, factor: usize) -> Option<usize> {
    use std::collections::BTreeMap;
    let mut actual = BTreeMap::new();
    let mut actual_total = 0usize;
    for &(key,branch,n,size,align) in rows {
        if n == 0 || !align.is_power_of_two() || size % align != 0
            || actual.insert((key,branch),(n,size)).is_some() { return None; }
        actual_total = actual_total.checked_add(n.checked_mul(size)?)?;
    }
    let mut expected = BTreeMap::new();
    let mut expected_total = 0usize;
    for line in specification.lines().map(str::trim).filter(|s| !s.is_empty()) {
        let mut fields = line.split('@');
        let n = fields.next()?.parse::<usize>().ok()?.checked_mul(factor)?;
        let key = (fields.next()?,fields.next()?);
        if fields.next().is_some() || expected.insert(key,n).is_some() { return None; }
        let &(observed,size) = actual.get(&key)?;
        if observed != n { return None; }
        expected_total = expected_total.checked_add(n.checked_mul(size)?)?;
    }
    if actual.len() != expected.len() || actual_total != expected_total { return None; }
    Some(expected_total)
}
fn assert_endpoint_oracle(rows: &[Endpoint<'_>], specification: &str) -> usize {
    let total = checked_endpoint_oracle(rows,specification,1).expect("exact endpoint set/count/checked total");
    for i in 0..rows.len() {
        let mut missing = rows.to_vec(); missing.remove(i);
        assert_eq!(checked_endpoint_oracle(&missing,specification,1),None);
        let mut changed = rows.to_vec(); changed[i].2 = changed[i].2.checked_add(1).unwrap();
        assert_eq!(checked_endpoint_oracle(&changed,specification,1),None);
    }
    let mut duplicate = rows.to_vec(); duplicate.push(rows[0]);
    assert_eq!(checked_endpoint_oracle(&duplicate,specification,1),None);
    total
}

// Hand-reviewed separately from the row declarations. In particular the lock
// residual, anchor dereference, and each outward Owned error are mandatory keys.
const OWNER_CHECK_ENDPOINTS: &str = r#"
2@Owned actual/formal tuple@entry
1@pending Option borrow/match@entry
1@pending Some binding@delegation
2@Raw delegation actual/formal tuple@delegation
2@pending Arc::deref actual/formal@delegation
2@pending Arc::deref return/receipt@delegation
4@delegation result/receipt/outer return/consumer receipt@delegation
2@payload as_ref receiver actual/formal@Unix fallback
2@as_ref return/ok_or receiver@Unix fallback
1@Unavailable eager argument@Unix fallback
1@payload ok_or return@Unix fallback
1@payload ? ControlFlow@Unix fallback
1@payload ? residual@absent fallback
2@payload() receiver actual/formal@Unix fallback present
2@payload return/receipt@Unix fallback present
1@OwnedCharged::payload body &self.payload@Unix fallback present
2@anchor metadata actual/formal@Unix fallback present
2@metadata native return/map receiver@Unix fallback present
1@metadata mapped return@Unix fallback present
1@metadata ? ControlFlow@Unix fallback present
1@metadata ? residual@Unix fallback native error
1@anchor Metadata binding@Unix fallback metadata success
3@device field read/dev return/receipt@Unix fallback metadata success
2@dev receiver actual/formal@Unix fallback metadata success
1@device != result@Unix fallback metadata success
1@DeviceMismatch enum construction@Unix fallback mismatch
2@Unavailable outward return/consumer receipt@Unix fallback absent
2@Io outward return/consumer receipt@Unix fallback native error
2@DeviceMismatch outward return/consumer receipt@Unix fallback mismatch
2@Ok unit and result return/receipt@Unix fallback match
1@unsupported file borrow@non-Unix fallback
1@Unsupported enum construction@non-Unix fallback
2@unsupported result return/receipt@non-Unix fallback
1@Owned Metadata retirement endpoint@initialized fallback exits/unwind
2@Raw actual/formal tuple@entry
2@lock receiver actual/formal@entry
2@raw LockResult return/map receiver@lock reached
1@mapped lock result@lock reached
1@lock ? ControlFlow@lock reached
1@lock ? residual@poison
1@bound state guard@lock success
4@state deref actual/formal for two reads@retirement guard
4@state deref returned/received references for two reads@retirement guard
3@retired/retire_attempted reads and || result@retirement guard
1@Retired enum construction@retirement refusal
2@Retired result return/receipt@retirement refusal
2@state deref actual/formal for anchor@Unix not retired
2@state deref returned/received reference for anchor@Unix not retired
2@anchor Option receiver actual/formal@Unix not retired
2@anchor as_ref return/ok_or receiver@Unix not retired
1@Unavailable eager argument@Unix not retired
1@anchor ok_or return@Unix not retired
1@anchor ? ControlFlow@Unix not retired
1@anchor ? residual@Unix missing anchor
2@metadata actual/formal@Unix anchor present
2@metadata native return/map receiver@Unix anchor present
1@metadata mapped result@Unix anchor present
1@metadata ? ControlFlow@Unix anchor present
1@metadata ? residual@Unix native error
2@Poisoned outward return/consumer receipt@poison
2@Unavailable outward return/consumer receipt@Unix missing anchor
2@Io outward return/consumer receipt@Unix native error
1@anchor Metadata binding@Unix metadata success
3@device field/dev return/receipt@Unix metadata success
2@dev receiver actual/formal@Unix metadata success
1@device comparison@Unix metadata success
1@DeviceMismatch enum construction@Unix mismatch
2@mismatch result return/receipt@Unix mismatch
2@Ok result return/receipt@Unix device match
1@unsupported file borrow@non-Unix, after lock and retirement
1@Unsupported enum construction@non-Unix, after lock and retirement
2@Unsupported result return/receipt@non-Unix
1@Raw Metadata retirement@Unix initialized exit/unwind
6@guard unlock retirement endpoint@each initialized exit/unwind, disjoint union
6@two io helper incoming/drop actual/formal@Owned fallback OR Raw; union
2@two io helper error destructor endpoint@Err only
4@two io helper unit return/receipt@normal destructor return
6@two Io enum construction/return/receipt@Err only
3@poison helper incoming formal/drop actual/formal@poison only
1@poison drop guard/unlock endpoint@poison only; never state fields
2@poison drop unit return/receipt@normal unlock return
3@Poisoned enum construction/return/receipt@poison only
1@Owned directory_io_error@named item expression
1@Owned directory_io_error@map receiver/adapter tuple
1@Owned directory_io_error@FnOnce self/input tuple
1@Raw directory_io_error@named item expression
1@Raw directory_io_error@map receiver/adapter tuple
1@Raw directory_io_error@FnOnce self/input tuple
1@Raw poison item@named item expression
1@Raw poison item@map receiver/adapter tuple
1@Raw poison item@FnOnce self/input tuple
"#;

#[test]
fn typed_concrete_path_delegation_constructor_prefix_census() {
    // Actual local bodies audited: Owned trait path -> Self::path; inherent
    // Owned pending match OR payload.as_ref().expect(...).payload().directory.path();
    // Raw trait path -> Self::path -> self.path.get().expect(...).as_path().
    // OwnedCharged::payload (shared_allocation.rs) is exactly &self.payload.
    // It is local code, NOT an opaque allocation/authority endpoint.
    // Opaque operations START at std Option::as_ref/expect (including panic),
    // Arc::deref, OnceLock::get, PathBuf::as_path, tempfile::TempDir::path.
    // No Rust/local delegation is hidden inside a generic "owner path" boundary.
    for mode in ["Owned fallback","Owned pending Raw","direct Raw"] {
        let mut rows: Vec<Endpoint<'_>> = Vec::new();
        macro_rules! row {
            ($key:literal,$branch:literal,$n:expr,$t:ty) => {
                rows.push(($key,$branch,$n,size_of::<$t>(),align_of::<$t>()));
            };
        }
        if mode != "direct Raw" {
            row!("Owned trait receiver actual/formal","each path",2,(&OwnedSnapshotDirectory,));
            row!("Owned inherent receiver actual/formal","each path",2,(&OwnedSnapshotDirectory,));
            row!("Owned pending Option borrow/match","each path",1,&Option<Arc<RawSnapshotDirectory>>);
            row!("Owned panic-prefix borrowed formal retirement","callee panic",2,(&OwnedSnapshotDirectory,));
            row!("Owned inherent return/trait receipt","normal return",2,&Path);
            row!("Owned trait return/constructor receipt","normal return",2,&Path);
        } else {
            row!("Raw trait receiver actual/formal","each path",2,(&RawSnapshotDirectory,));
            row!("Raw trait return/constructor receipt","normal return",2,&Path);
            row!("Raw trait borrowed formal retirement","callee panic",1,(&RawSnapshotDirectory,));
        }
        if mode == "Owned fallback" {
            row!("payload as_ref receiver actual/formal","fallback",2,(&Option<OwnedCharged<DirectoryPayload>>,));
            row!("payload as_ref return/expect receiver","fallback",2,Option<&OwnedCharged<DirectoryPayload>>);
            row!("payload expect tuple actual/formal","fallback",2,(Option<&OwnedCharged<DirectoryPayload>>,&str));
            row!("legacy directory literal borrow","fallback",1,&str);
            row!("payload expect return/receipt","fallback present",2,&OwnedCharged<DirectoryPayload>);
            row!("OwnedCharged payload receiver actual/formal","fallback present",2,(&OwnedCharged<DirectoryPayload>,));
            row!("OwnedCharged payload field borrow","fallback present",1,&DirectoryPayload);
            row!("OwnedCharged payload return/receipt","fallback present",2,&DirectoryPayload);
            row!("TempDir field borrow","fallback present",1,&tempfile::TempDir);
            row!("TempDir path tuple actual/formal","fallback present",2,(&tempfile::TempDir,));
            row!("TempDir path return/receipt","fallback present",2,&Path);
            // Absent payload: expect panics before payload(), directory borrow,
            // or TempDir::path. Only borrowed parameters/temporary Options live;
            // no owning File/directory value is initialized or destroyed here.
            row!("absent payload expect receiver retirement","fallback absent",1,Option<&OwnedCharged<DirectoryPayload>>);
        } else {
            if mode == "Owned pending Raw" {
                row!("pending binding","pending",1,&Arc<RawSnapshotDirectory>);
                row!("pending Arc deref tuple actual/formal","pending",2,(&Arc<RawSnapshotDirectory>,));
                row!("pending Arc deref return/receipt","pending",2,&RawSnapshotDirectory);
                row!("pending binding borrow end on Raw panic","unset OnceLock",1,&Arc<RawSnapshotDirectory>);
            }
            row!("Raw inherent receiver actual/formal","each Raw path",2,(&RawSnapshotDirectory,));
            row!("OnceLock field borrow","each Raw path",1,&std::sync::OnceLock<PathBuf>);
            row!("OnceLock get tuple actual/formal","each Raw path",2,(&std::sync::OnceLock<PathBuf>,));
            row!("OnceLock get return/expect receiver","each Raw path",2,Option<&PathBuf>);
            row!("raw expect tuple actual/formal","each Raw path",2,(Option<&PathBuf>,&str));
            row!("raw snapshot started literal borrow","each Raw path",1,&str);
            row!("raw expect return/receipt","started",2,&PathBuf);
            row!("PathBuf as_path tuple actual/formal","started",2,(&PathBuf,));
            row!("PathBuf as_path return/receipt","started",2,&Path);
            row!("Raw inherent outward return/receipt","started",2,&Path);
            // Unset OnceLock: expect panics before as_path/return. Each reached
            // layer's borrowed formal retires; no state lock/anchor access.
            row!("unstarted Raw panic-prefix borrowed receiver retirement","unset OnceLock",1,(&RawSnapshotDirectory,));
        }
        let specification = match mode {
            "Owned fallback" => PATH_OWNED_FALLBACK_ENDPOINTS,
            "Owned pending Raw" => PATH_OWNED_PENDING_ENDPOINTS,
            _ => PATH_RAW_ENDPOINTS,
        };
        let once = assert_endpoint_oracle(&rows,specification);
        let (case,k) = match mode {
            "Owned fallback" => (DirectoryLogicalCase::OwnedFallback,5),
            "Owned pending Raw" => (DirectoryLogicalCase::OwnedPendingRaw,6),
            _ => (DirectoryLogicalCase::DirectRaw,4),
        };
        let all_n: u64 = rows.iter().map(|r| r.2 as u64).sum();
        let removed_b = if mode == "direct Raw" {
            size_of::<(&RawSnapshotDirectory,)>() + 2*size_of::<&Path>()
        } else { size_of::<(&OwnedSnapshotDirectory,)>() + 2*size_of::<&Path>() };
        let branch_n = u64::from(mode != "direct Raw");
        let branch_b = if branch_n == 0 { 0 } else { size_of::<bool>() };
        let quote = directory_interior_logical_quote_v1(case).unwrap().path;
        assert_directory_logical(quote,all_n-3+branch_n,k,once-removed_b+branch_b);
        let expected_n = match mode { "Owned fallback" => 29, "Owned pending Raw" => 34, _ => 21 };
        assert_eq!(quote.visits,expected_n+2*k);
        for calls in [0u64,1,2,3] {
            let scaled = quote.checked_scale(calls).unwrap();
            assert_eq!(scaled.helper_calls,k*calls);
            assert_eq!(scaled.control_bytes,quote.control_bytes*calls as usize);
            assert_eq!(scaled.potential_bytes,quote.potential_bytes*calls);
        }
        assert_ne!(quote.control_bytes,once+branch_b); // outer boundary not repeated
        // 1: relative refusal; 2: absolute then length refusal; 3: policy passed,
        // third path supplies tempfile_in. A panic stops at its reached prefix.
        // Size refusal/None directory reaches ZERO concrete path bodies.
        for calls in [1usize,2,3] {
            let scaled: Vec<_> = rows.iter().map(|&(k,b,n,s,a)|
                (k,b,n.checked_mul(calls).unwrap(),s,a)).collect();
            let total = checked_endpoint_oracle(&scaled,specification,calls).unwrap();
            assert_eq!(total,once.checked_mul(calls).unwrap());
            for i in 0..scaled.len() {
                let mut removed = scaled.clone(); removed.remove(i);
                assert_eq!(checked_endpoint_oracle(&removed,specification,calls),None);
            }
            eprintln!("{mode}: reached path calls={calls}, conservative local control union={total}; std/tempfile boundaries NOT native backing/work closure");
        }
    }
}

const PATH_OWNED_FALLBACK_ENDPOINTS: &str = r#"
2@Owned trait receiver actual/formal@each path
2@Owned inherent receiver actual/formal@each path
1@Owned pending Option borrow/match@each path
2@Owned panic-prefix borrowed formal retirement@callee panic
2@Owned inherent return/trait receipt@normal return
2@Owned trait return/constructor receipt@normal return
2@payload as_ref receiver actual/formal@fallback
2@payload as_ref return/expect receiver@fallback
2@payload expect tuple actual/formal@fallback
1@legacy directory literal borrow@fallback
2@payload expect return/receipt@fallback present
2@OwnedCharged payload receiver actual/formal@fallback present
1@OwnedCharged payload field borrow@fallback present
2@OwnedCharged payload return/receipt@fallback present
1@TempDir field borrow@fallback present
2@TempDir path tuple actual/formal@fallback present
2@TempDir path return/receipt@fallback present
1@absent payload expect receiver retirement@fallback absent
"#;
const PATH_OWNED_PENDING_ENDPOINTS: &str = r#"
2@Owned trait receiver actual/formal@each path
2@Owned inherent receiver actual/formal@each path
1@Owned pending Option borrow/match@each path
2@Owned panic-prefix borrowed formal retirement@callee panic
2@Owned inherent return/trait receipt@normal return
2@Owned trait return/constructor receipt@normal return
1@pending binding@pending
2@pending Arc deref tuple actual/formal@pending
2@pending Arc deref return/receipt@pending
1@pending binding borrow end on Raw panic@unset OnceLock
2@Raw inherent receiver actual/formal@each Raw path
1@OnceLock field borrow@each Raw path
2@OnceLock get tuple actual/formal@each Raw path
2@OnceLock get return/expect receiver@each Raw path
2@raw expect tuple actual/formal@each Raw path
1@raw snapshot started literal borrow@each Raw path
2@raw expect return/receipt@started
2@PathBuf as_path tuple actual/formal@started
2@PathBuf as_path return/receipt@started
2@Raw inherent outward return/receipt@started
1@unstarted Raw panic-prefix borrowed receiver retirement@unset OnceLock
"#;
const PATH_RAW_ENDPOINTS: &str = r#"
2@Raw trait receiver actual/formal@each path
2@Raw trait return/constructor receipt@normal return
1@Raw trait borrowed formal retirement@callee panic
2@Raw inherent receiver actual/formal@each Raw path
1@OnceLock field borrow@each Raw path
2@OnceLock get tuple actual/formal@each Raw path
2@OnceLock get return/expect receiver@each Raw path
2@raw expect tuple actual/formal@each Raw path
1@raw snapshot started literal borrow@each Raw path
2@raw expect return/receipt@started
2@PathBuf as_path tuple actual/formal@started
2@PathBuf as_path return/receipt@started
2@Raw inherent outward return/receipt@started
1@unstarted Raw panic-prefix borrowed receiver retirement@unset OnceLock
"#;

// PRE-CUT PROVENANCE: genuine initial dirty working-tree reads, not HEAD or an
// invented revision. Owned item: initial source_snapshot_directory.rs read call
// call_412eb6e64ffa468a8ce6d548fc685b71, lines 747-769. Raw item: follow-up read
// call_c53d57cc758c4c1abef88f7a5c52c487, lines 977-988. Both preceded this
// writer's first patch. The initial working tree already had unrelated directory
// lifecycle work absent from HEAD; scoped read-only git diff confirms that fact.
// These complete literal expectations were transcribed from those original
// reads, NOT generated by the shared emitters. They are lexical, not callable
// closure/ABI witnesses; native test execution remains a separate parent step.
const PRE_CUT_OWNED_CHECK: &str = r#"
fn check_file(&self, file: pllm_core::public_file::FileBacking) -> Result<(), String> {
    if let Some(pending) = &self.pending { return pending.check_file(file); }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let anchor = self
            .payload
            .as_ref().ok_or("directory unavailable")?
            .payload()
            .anchor
            .metadata()
            .map_err(|e| e.to_string())?;
        if file.device != anchor.dev() {
            return Err("snapshot filesystem differs from retained anchor".into());
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        Err("snapshot filesystem identity unsupported".into())
    }
}
"#;
const PRE_CUT_RAW_CHECK: &str = r#"
fn check_file(&self, file: pllm_core::public_file::FileBacking) -> Result<(), String> {
    let state = self.state.lock().map_err(|_| "raw directory poisoned")?;
    if state.retired || state.retire_attempted { return Err("raw directory retired".into()); }
    #[cfg(unix)] {
        use std::os::unix::fs::MetadataExt;
        let anchor = state.anchor.as_ref().ok_or("raw directory not started")?
            .metadata().map_err(|e| e.to_string())?;
        if file.device != anchor.dev() { return Err("raw snapshot device differs".into()); }
        Ok(())
    }
    #[cfg(not(unix))] { let _ = file; Err("raw filesystem unsupported".into()) }
}
"#;

// Finite test-only lexical substitution, duplicated locally to avoid adding a
// production probe/export or cross-crate test dependency. Supports precisely the
// five simple literal emitters in this cut, not arbitrary Rust macro expansion.
// Whitespace/comments outside strings ignored; complete string tokens preserved.
fn legacy_tokens(source: &str) -> Vec<String> {
    let bytes = source.as_bytes(); let mut i = 0; let mut tokens = Vec::new();
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() { i += 1; continue; }
        if bytes[i..].starts_with(b"//") {
            while i < bytes.len() && bytes[i] != b'\n' { i += 1; }
            continue;
        }
        if bytes[i..].starts_with(b"/*") {
            let mut nesting = 1usize; i += 2;
            while nesting != 0 {
                assert!(i < bytes.len(),"unterminated block comment");
                if bytes[i..].starts_with(b"/*") { nesting += 1; i += 2; }
                else if bytes[i..].starts_with(b"*/") { nesting -= 1; i += 2; }
                else { i += 1; }
            }
            continue;
        }
        let start = i; i += 1;
        if bytes[start] == b'"' {
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\\' { i += 2; continue; }
                if bytes[i] == b'"' { i += 1; closed = true; break; }
                i += 1;
            }
            assert!(closed,"unterminated literal in finite legacy fixture");
        } else if bytes[start].is_ascii_alphanumeric() || bytes[start] == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') { i += 1; }
        } else {
            for operator in ["<<=",">>=","...","..=","::","->","=>","==","!=","<=",">=","&&","||","+=","-=","*=","/=","%=","^=","&=","|=","<<",">>",".."] {
                if bytes[start..].starts_with(operator.as_bytes()) { i = start + operator.len(); break; }
            }
        }
        tokens.push(source[start..i].to_owned());
    }
    tokens
}
fn legacy_expansion(source: &str, emitter: &str, parameters: &[&str]) -> Vec<String> {
    let definition_marker = format!("macro_rules! {emitter} {{");
    let definition = source.split_once(definition_marker.as_str()).unwrap().1;
    let template = definition.split_once("=> {").unwrap().1.split_once("\n    };\n}").unwrap().0;
    let invocation_marker = format!("{emitter}!(");
    let invocation = source.split_once(invocation_marker.as_str()).unwrap().1;
    let invocation = format!("{})",invocation.split_once(");").unwrap().0);
    let mut arguments = Vec::new(); let mut argument = Vec::new(); let mut depth = 0usize;
    for token in legacy_tokens(&invocation) {
        match token.as_str() {
            ")" if depth == 0 => { if !argument.is_empty() { arguments.push(argument); } break; }
            "," if depth == 0 => { arguments.push(std::mem::take(&mut argument)); }
            "(" | "[" | "{" => { depth += 1; argument.push(token); }
            ")" | "]" | "}" => { depth = depth.checked_sub(1).unwrap(); argument.push(token); }
            _ => argument.push(token),
        }
    }
    assert_eq!(arguments.len(),parameters.len(),"finite emitter signature changed");
    let mut expanded = Vec::new(); let mut tokens = legacy_tokens(template).into_iter();
    while let Some(token) = tokens.next() {
        if token == "$" {
            let name = tokens.next().unwrap();
            let index = parameters.iter().position(|p| *p == name.as_str()).expect("unknown emitter binding");
            expanded.extend(arguments[index].iter().cloned());
        } else { expanded.push(token); }
    }
    expanded
}

#[test]
fn typed_complete_legacy_owner_items_match_genuine_dirty_pre_cut_literals() {
    let source = include_str!("source_snapshot_directory.rs");
    let owned = ["name","self","file","pending","anchor","error","delegate","unavailable","mapper","mismatch","unsupported"];
    let raw = ["name","self","file","state","anchor","error","poison","retired","unavailable","mapper","mismatch","unsupported"];
    assert_eq!(legacy_expansion(source,"emit_owned_check",&owned),legacy_tokens(PRE_CUT_OWNED_CHECK));
    assert_eq!(legacy_expansion(source,"emit_raw_check",&raw),legacy_tokens(PRE_CUT_RAW_CHECK));
    // Closure/priority/device/literal/cfg changes cannot hide in shared templates.
    let lock = source.replacen("|_| \"raw directory poisoned\"","|_| \"raw directory changed\"",1);
    assert_ne!(legacy_expansion(&lock,"emit_raw_check",&raw),legacy_tokens(PRE_CUT_RAW_CHECK));
    let device = source.replacen("$file.device != $anchor.dev()","$file.device == $anchor.dev()",1);
    assert_ne!(legacy_expansion(&device,"emit_owned_check",&owned),legacy_tokens(PRE_CUT_OWNED_CHECK));
}

#[test]
fn typed_path_inventory_is_bound_to_actual_local_delegation_bodies() {
    let source = include_str!("source_snapshot_directory.rs");
    let owned = source.split_once("pub(in crate::replicated_decoder) fn path(&self) -> &Path {")
        .unwrap().1.split_once("\n    }").unwrap().0;
    assert_eq!(legacy_tokens(owned),legacy_tokens(r#"
        if let Some(pending) = &self.pending { return pending.path(); }
        self.payload.as_ref().expect("legacy directory").payload().directory.path()
    "#));
    let owned_trait = source.split_once("impl SnapshotDirectory for OwnedSnapshotDirectory {")
        .unwrap().1.split_once("\n    }").unwrap().0;
    assert_eq!(legacy_tokens(owned_trait),legacy_tokens("fn path(&self) -> &Path { Self::path(self)"));
    let raw = source.lines().find(|line| line.contains("fn path(&self) -> &Path { self.path.get()"))
        .expect("review Raw path inventory if its local body changes");
    assert_eq!(legacy_tokens(raw),legacy_tokens(r#"
        fn path(&self) -> &Path { self.path.get().expect("raw snapshot started").as_path() }
    "#));
    let raw_trait = source.split_once("impl SnapshotDirectory for RawSnapshotDirectory {")
        .unwrap().1.lines().find(|line| line.contains("fn path(")).unwrap();
    assert_eq!(legacy_tokens(raw_trait),legacy_tokens("fn path(&self) -> &Path { Self::path(self) }"));
    // This is the actual cross-crate local callee, read-only; no source copy or
    // generated witness replaces it. Only std/tempfile internals remain opaque.
    let charged = include_str!("../../../pllm-garble/src/shared_allocation.rs");
    let payload = charged.split_once("pub fn payload(&self) -> &T {")
        .unwrap().1.split_once("\n    }").unwrap().0;
    assert_eq!(legacy_tokens(payload),legacy_tokens("&self.payload"));
}

#[test]
fn typed_endpoint_checked_arithmetic_rejects_overflow_and_bad_layout() {
    assert_eq!(checked_endpoint_oracle(&[("x","b",2,usize::MAX,1)],"2@x@b",1),None);
    assert_eq!(checked_endpoint_oracle(&[("x","b",1,usize::MAX,1),("y","b",1,1,1)],"1@x@b\n1@y@b",1),None);
    assert_eq!(checked_endpoint_oracle(&[("x","b",1,1,2)],"1@x@b",1),None);
    assert_eq!(checked_endpoint_oracle(&[("x","b",1,1,1)],"2@x@b",usize::MAX),None);
}
