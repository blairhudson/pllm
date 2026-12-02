//! Independent byte-only profile and real File regressions. No native bounds.
use super::*;

fn independent_byte_write_fixed() -> usize {
    use std::{convert::Infallible, ops::ControlFlow};
    type W = PublicByteFileWriter;
    type P = Pending<File, ()>;
    type E = PublicWriteError;
    // Separate source regions, not production constants or legacy subtraction.
    let entry = size_of::<&mut W>() + size_of::<&[u8]>() + size_of::<W>();
    let take = 2 * size_of::<Option<P>>() + size_of::<P>()
        + size_of::<Result<P,E>>()
        + size_of::<ControlFlow<Result<Infallible,E>,P>>()
        + size_of::<Result<Infallible,E>>();
    let bounds = size_of::<usize>() + 2 * size_of::<u64>()
        + size_of::<Option<u64>>() + 4 * size_of::<bool>() + size_of::<&u64>();
    let write = size_of::<&mut File>() + size_of::<&[u8]>()
        + 2 * size_of::<Result<(),io::Error>>() + size_of::<io::Error>()
        + size_of::<Result<(),E>>() + size_of::<ControlFlow<Result<Infallible,E>,()>>()
        + size_of::<Result<Infallible,E>>();
    let hash_count = size_of::<&mut Sha256>() + size_of::<&[u8]>()
        + 2 * size_of::<()>() + size_of::<usize>() + 2 * size_of::<u64>();
    let exit = size_of::<E>() + 2 * size_of::<Result<(),E>>()
        + size_of::<&mut io::Error>() + size_of::<&mut File>()
        + size_of::<&mut Option<Arc<dyn SnapshotDirectory>>>()
        + size_of::<&mut P>() + size_of::<&mut W>();
    entry + take + bounds + write + hash_count + exit
}

#[test]
fn byte_write_quote_independent_all_fields_zero_and_edges() {
    let fixed = independent_byte_write_fixed();
    assert_eq!(PUBLIC_BYTE_WRITE_LOGICAL_VERSION, 1);
    for n in [0, 1, 2, 32768, MAX_CHUNK_BYTES - 1, MAX_CHUNK_BYTES] {
        let quote = public_byte_write_logical_quote_v1(n).unwrap();
        // Wide oracle arithmetic; no production recipe/pool as expected input.
        let expected_p = 2 * fixed as u128 * (22 + 1) + 2 * n as u128;
        assert_eq!((quote.helper_calls, quote.visits, quote.potential_bytes as u128,
            quote.control_bytes, quote.returned_owned_bytes), (5, 22, expected_p, fixed, 0));
        assert_eq!(quote.helper_calls as u128 + quote.visits as u128
            + quote.potential_bytes as u128, 27 + expected_p);
        if n < MAX_CHUNK_BYTES {
            let next = public_byte_write_logical_quote_v1(n + 1).unwrap();
            assert_eq!(next, PublicWriteLogicalQuote { potential_bytes: quote.potential_bytes + 2, ..quote });
        }
    }
    for n in [MAX_CHUNK_BYTES + 1, usize::MAX] {
        assert_eq!(public_byte_write_logical_quote_v1(n), None);
    }
    assert_eq!(byte_write_logical_quote_parts(u64::MAX, 0), None);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(byte_write_logical_quote_parts(0, usize::MAX), None);
    // P fits, but whole H+V+P must also fit.
    assert!(u64::MAX.checked_sub(1).unwrap().checked_add(27).is_none());
    assert_eq!(byte_write_logical_quote_parts((u64::MAX - 1) / 2, 0), None);
}

const BYTE_APPEND_BODY: &str = r#"
pub fn write_typed(&mut self, bytes: &[u8]) -> Result<(), PublicWriteError> {
    let mut pending = self.pending.take().ok_or(PublicWriteError::Closed)?;
    if bytes.is_empty() || bytes.len() > MAX_CHUNK_BYTES
        || pending.written.checked_add(bytes.len() as u64).is_none_or(|end| end > pending.size)
    { return Err(PublicWriteError::Bounds); }
    pending.file.write_all(bytes).map_err(|_| PublicWriteError::Io)?;
    pending.hash.update(bytes);
    pending.written += bytes.len() as u64;
    self.pending = Some(pending);
    Ok(())
}
"#;

fn expanded_byte_append(source: &str) -> Vec<String> {
    // Finite literal specialization of these two known emitters only. Neither
    // compiler expansion nor a source generator; preserves complete body tokens.
    let writer = source.split_once("impl PublicByteFileWriter {").unwrap().1;
    assert!(writer.split_once("// Finish census:").unwrap().0
        .contains("emit_write_typed!(self, pending, bytes, []);"));
    let emitter = source.split_once("macro_rules! emit_write_typed {").unwrap().1;
    let (default, named) = emitter.split_once(
        "($(#[$attr:meta])* $name:ident; $self:ident, $pending:ident, $bytes:ident, [$($metadata:tt)*]) => {",
    ).unwrap();
    assert!(default.trim_start().starts_with(
        "($self:ident, $pending:ident, $bytes:ident, [$($metadata:tt)*]) => {\n        emit_write_typed!(",
    ));
    assert!(default.trim_end().ends_with(
        "write_typed; $self, $pending, $bytes, [$($metadata)*]\n        );\n    };",
    ));
    let template = named.trim_start().strip_prefix("$(#[$attr])*").unwrap()
        .split_once("\n    };\n}").unwrap().0;
    let bookkeeping = source.split_once("($pending:ident, $bytes:ident, [$($metadata:tt)*]) => {")
        .unwrap().1.split_once("\n    };\n}").unwrap().0;
    let specialize = |text: &str| text.replace("$($metadata)*", "")
        .replace("$pending", "pending").replace("$bytes", "bytes").replace("$self", "self");
    let body = specialize(template).replace("$name", "write_typed")
        .replace("complete_append!(pending, bytes, []);", &specialize(bookkeeping));
    legacy_tokens(&body)
}

#[test]
fn byte_expanded_append_exact_no_callback_statistic_or_mode_call() {
    let source = include_str!("public_file.rs");
    assert_eq!(expanded_byte_append(source), legacy_tokens(BYTE_APPEND_BODY));
    // Shared body mutations must invalidate this independent literal.
    for (before, after) in [("$bytes.len() > MAX_CHUNK_BYTES", "$bytes.len() >= MAX_CHUNK_BYTES"),
        ("$pending.hash.update($bytes);", "$pending.hash.update(&[]);"),
        ("$pending.written += $bytes.len() as u64;", "$pending.written += 0;")] {
        let changed = source.replace(before, after);
        assert_ne!(expanded_byte_append(&changed), legacy_tokens(BYTE_APPEND_BODY));
    }
}

#[test]
fn byte_actual_roundtrip_computed_authenticated_and_read_bounds() {
    let all: Vec<u8> = (0..=255).collect();
    for bytes in [all.as_slice(), &[0, 127, 128, 255], b"x"] {
        let digest: [u8;32] = Sha256::digest(bytes).into();
        for authenticated in [false, true] {
            let mut writer = if authenticated {
                PublicByteFileWriter::new(bytes.len() as u64, digest).unwrap()
            } else { PublicByteFileWriter::new_computed(bytes.len() as u64).unwrap() };
            let _: &() = &writer.pending.as_ref().unwrap().max_i8;
            for chunk in bytes.chunks(17) { writer.write_typed(chunk).unwrap(); }
            let snapshot: PublicByteFile = writer.finish_typed().unwrap();
            let _: &() = &snapshot.max_i8;
            assert_eq!((snapshot.size(), snapshot.digest()), (bytes.len() as u64, digest));
            let clone = snapshot.clone(); drop(snapshot);
            let mut actual = vec![0; bytes.len()];
            clone.read_unformatted(0, &mut actual).unwrap(); assert_eq!(actual, bytes);
            for (offset, length) in [(0, 0), (0, MAX_CHUNK_BYTES + 1),
                (bytes.len() as u64, 1), (u64::MAX, 1)] {
                assert!(matches!(clone.read_unformatted(offset, &mut vec![0; length]), Err(PublicReadError::Bounds)));
            }
        }
    }
    // Legacy-string finish remains available without creating a coefficient snapshot.
    let mut writer = PublicByteFileWriter::new_computed(1).unwrap();
    writer.write_typed(b"x").unwrap(); let _: PublicByteFile = writer.finish().unwrap();
}

fn assert_closed(mut writer: PublicByteFileWriter) {
    assert!(writer.pending.is_none());
    assert_eq!(writer.write_typed(b"x"), Err(PublicWriteError::Closed));
    assert_eq!(writer.write_typed(&[]), Err(PublicWriteError::Closed));
    assert_eq!(writer.finish_typed().err(), Some(PublicFileFinishError::Closed));
}

#[test]
fn byte_actual_bounds_and_finish_failures_stay_closed() {
    for size in [0, MAX_BYTES + 1] {
        assert!(PublicByteFileWriter::new_computed(size).is_err());
        assert!(PublicByteFileWriter::new(size, [0;32]).is_err());
    }
    let oversized = vec![0; MAX_CHUNK_BYTES + 1];
    for bytes in [b"".as_slice(), b"abcde", oversized.as_slice()] {
        let mut writer = PublicByteFileWriter::new_computed(4).unwrap();
        assert_eq!(writer.write_typed(bytes), Err(PublicWriteError::Bounds)); assert_closed(writer);
    }
    let mut writer = PublicByteFileWriter::new_computed(4).unwrap();
    writer.write_typed(b"abc").unwrap();
    assert_eq!(writer.write_typed(b"de"), Err(PublicWriteError::Bounds)); assert_closed(writer);
    let mut writer = PublicByteFileWriter::new_computed(1).unwrap();
    writer.pending.as_mut().unwrap().written = u64::MAX; // private scalar overflow fixture
    assert_eq!(writer.write_typed(b"x"), Err(PublicWriteError::Bounds)); assert_closed(writer);
    for (size, expected, bytes) in [(2, None, b"x".as_slice()), (1, Some([0;32]), b"x")] {
        let mut writer = PublicByteFileWriter::with_directory_typed(size, expected, None).unwrap();
        writer.write_typed(bytes).unwrap();
        assert_eq!(writer.finish_typed().err(), Some(PublicFileFinishError::ContentMismatch));
    }
    let mut writer = PublicByteFileWriter::new_computed(MAX_CHUNK_BYTES as u64).unwrap();
    writer.write_typed(&oversized[..MAX_CHUNK_BYTES]).unwrap();
    let snapshot = writer.finish_typed().unwrap();
    assert_eq!(snapshot.digest(), <[u8;32]>::from(Sha256::digest(&oversized[..MAX_CHUNK_BYTES])));
}

#[cfg(unix)]
#[test]
fn byte_actual_readonly_io_failure_retires_directory_arc() {
    let owner = Location::new();
    let mut named = tempfile::NamedTempFile::new().unwrap(); named.write_all(b"kept").unwrap();
    let mut writer = PublicByteFileWriter::new_computed_in_typed(4, owner.clone()).unwrap();
    let old = std::mem::replace(&mut writer.pending.as_mut().unwrap().file, File::open(named.path()).unwrap());
    drop(old);
    assert_eq!(Arc::strong_count(&owner), 2);
    assert_eq!(writer.write_typed(b"abcd"), Err(PublicWriteError::Io));
    assert_eq!(std::fs::read(named.path()).unwrap(), b"kept");
    assert_eq!(Arc::strong_count(&owner), 1); assert_closed(writer);
}

#[cfg(unix)]
#[test]
fn byte_actual_directory_policy_authentication_and_last_backing_custody() {
    let owner = Location::new();
    for size in [0, MAX_BYTES + 1] {
        assert_eq!(PublicByteFileWriter::new_computed_in_typed(size, owner.clone()).err(), Some(PublicFileCreateError::Bounds));
        assert_eq!(PublicByteFileWriter::new_in_typed(size, [0;32], owner.clone()).err(), Some(PublicFileCreateError::Bounds));
    }
    assert!(owner.events.lock().unwrap().is_empty());
    let expected = Sha256::digest(b"abcd").into();
    let mut writer = PublicByteFileWriter::new_in_typed(4, expected, owner.clone()).unwrap();
    assert_eq!(*owner.events.lock().unwrap(), ["path", "path", "path", "typed"]);
    writer.write_typed(b"abcd").unwrap();
    let before = owner.events.lock().unwrap().len();
    let snapshot = writer.finish_typed().unwrap();
    assert_eq!(owner.events.lock().unwrap().len(), before);
    let path = owner.path.clone(); let weak = Arc::downgrade(&owner);
    let escaped = snapshot.file(); let clone = snapshot.clone();
    drop(owner); drop(snapshot); drop(clone);
    assert!(path.exists()); assert!(weak.upgrade().is_some());
    let mut bytes = [0;4]; read_at(&escaped, &mut bytes, 0).unwrap(); assert_eq!(&bytes, b"abcd");
    drop(escaped); assert!(weak.upgrade().is_none()); assert!(!path.exists());

    for panic in [false, true] {
        let mut owner = Location::new();
        let fixture = Arc::get_mut(&mut owner).unwrap(); fixture.refuse = true; fixture.panic = panic;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
            PublicByteFileWriter::new_computed_in_typed(1, owner.clone())));
        if panic { assert!(result.is_err()); } else {
            assert_eq!(result.unwrap().err(), Some(PublicFileCreateError::Directory(SnapshotDirectoryError::DeviceMismatch)));
        }
        assert_eq!(Arc::strong_count(&owner), 1);
    }
}

#[test]
fn byte_explicit_directory_path_failures_and_typed_default_fail_closed() {
    let owner = Location::new();
    for (path, calls, error) in [
        (PathBuf::from("relative"), 1, PublicFileCreateError::DirectoryPolicy),
        (owner.path.join("x".repeat(MAX_DIRECTORY_PATH_BYTES)), 2,
            PublicFileCreateError::DirectoryPolicy),
        (owner.path.join("missing-parent"), 3, PublicFileCreateError::Io),
    ] {
        let fixture = Arc::new(Location { path, _directory: None, events: Mutex::new(Vec::new()),
            refuse: false, panic: false });
        assert_eq!(PublicByteFileWriter::new_computed_in_typed(1, fixture.clone()).err(), Some(error));
        assert_eq!(*fixture.events.lock().unwrap(), vec!["path"; calls]);
    }
    struct LegacyOnly(tempfile::TempDir);
    impl SnapshotDirectory for LegacyOnly {
        fn path(&self) -> &Path { self.0.path() }
        fn check_file(&self, _: FileBacking) -> Result<(), String> { panic!("legacy must not run") }
    }
    let legacy = Arc::new(LegacyOnly(tempfile::tempdir().unwrap()));
    let error = PublicByteFileWriter::new_computed_in_typed(1, legacy).err();
    #[cfg(unix)]
    assert_eq!(error, Some(PublicFileCreateError::Directory(SnapshotDirectoryError::Unsupported)));
    #[cfg(not(unix))]
    assert_eq!(error, Some(PublicFileCreateError::ObservationUnsupported));
}

#[test]
fn byte_generic_finish_and_discard_file_before_directory() {
    for finish in [false, true] {
        for success in [false, true] {
            DROPS.with(|v| v.borrow_mut().clear());
            let writer = PublicFileWriterStorage { pending: Some(Pending {
                file: DropBacking, directory: Some(Arc::new(DropDirectory)), size: 1,
                expected: None, written: u64::from(success), hash: Sha256::new(), max_i8: (),
            }) };
            if finish {
                let result = writer.finish_typed(); assert_eq!(result.is_ok(), success);
                drop(result);
            } else { drop(writer); }
            DROPS.with(|v| assert_eq!(*v.borrow(), ["file", "directory"]));
        }
    }
}
