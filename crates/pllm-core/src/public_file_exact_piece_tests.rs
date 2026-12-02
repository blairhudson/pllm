//! Exact-piece regressions, independent of resident remaining-suffix policy.
use super::*;

fn assert_closed(mut writer: PublicByteFileWriter) {
    assert!(writer.pending.is_none());
    assert!(matches!(
        writer.write_exact_piece_authorized_with(
            b"x", &mut |_| -> Result<(), ()> { panic!("closed authorization") },
            |_, _| panic!("closed attempt"),
        ),
        Err(FacadeError::Closed),
    ));
    assert_eq!(writer.write_typed(b"x"), Err(PublicWriteError::Closed));
    assert!(matches!(writer.finish_typed(), Err(PublicFileFinishError::Closed)));
}

#[test]
fn bounds_take_pending_before_any_authorization_or_attempt() {
    let oversized = vec![0; MAX_CHUNK_BYTES + 1];
    for (bytes, extent) in [
        (b"".as_slice(), 4),
        (b"abcde".as_slice(), 4),
        (oversized.as_slice(), (MAX_CHUNK_BYTES + 1) as u64),
    ] {
        let mut writer = PublicByteFileWriter::new_computed(extent).unwrap();
        assert!(matches!(
            writer.write_exact_piece_authorized_with(
                bytes, &mut |_| -> Result<(), ()> { panic!("bounds authorization") },
                |_, _| panic!("bounds attempt"),
            ),
            Err(FacadeError::Bounds),
        ));
        assert_closed(writer);
    }
    for written in [3, u64::MAX] {
        let mut writer = PublicByteFileWriter::new_computed(4).unwrap();
        // Private scalar injection covers remaining extent and checked overflow.
        writer.pending.as_mut().unwrap().written = written;
        assert!(matches!(
            writer.write_exact_piece_authorized_with(
                b"xy", &mut |_| -> Result<(), ()> { panic!("extent authorization") },
                |_, _| panic!("extent attempt"),
            ),
            Err(FacadeError::Bounds),
        ));
        assert_closed(writer);
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn unsupported_profile_refuses_without_authorization_or_attempt() {
    let mut writer = PublicByteFileWriter::new_computed(4).unwrap();
    assert!(matches!(
        writer.write_exact_piece_authorized_with(
            b"abcd", &mut |_| -> Result<(), ()> { panic!("unsupported authorization") },
            |_, _| panic!("unsupported attempt"),
        ),
        Err(FacadeError::Io(IoOnceError::Unsupported)),
    ));
    assert_closed(writer);
    let mut writer = PublicByteFileWriter::new_computed(4).unwrap();
    assert!(matches!(
        writer.write_exact_piece_authorized_for_tests(
            b"abcd", &mut |_| -> Result<(), ()> { panic!("unsupported authorization") },
        ),
        Err(FacadeError::Io(IoOnceError::Unsupported)),
    ));
    assert_closed(writer);
}

#[cfg(target_os = "macos")]
mod macos {
    use super::*;
    use std::{cell::Cell, panic::{catch_unwind, AssertUnwindSafe}};
    use std::os::unix::fs::MetadataExt;

    struct Location(tempfile::TempDir);
    impl SnapshotDirectory for Location {
        fn path(&self) -> &Path { self.0.path() }
        fn check_file(&self, _: FileBacking) -> Result<(), String> {
            panic!("legacy directory boundary")
        }
        fn check_file_typed(&self, file: FileBacking) -> Result<(), SnapshotDirectoryError> {
            assert_eq!(file.device, self.path().metadata().unwrap().dev());
            Ok(())
        }
    }

    fn located(size: u64) -> (PublicByteFileWriter, Arc<Location>) {
        let owner = Arc::new(Location(tempfile::tempdir().unwrap()));
        let writer = PublicByteFileWriter::new_computed_in_typed(size, owner.clone()).unwrap();
        (writer, owner)
    }

    #[test]
    fn exact_result_alone_advances_pending_digest_and_count() {
        use std::os::fd::AsRawFd;
        let (mut writer, owner) = located(8);
        let original_fd = writer.pending.as_ref().unwrap().file.as_raw_fd();
        for (offset, piece) in [(0, b"abcd"), (4, b"efgh")] {
            let stage = Cell::new(0);
            writer.write_exact_piece_authorized_with(piece, &mut |proposal| {
                assert_eq!(stage.replace(1), 0);
                assert_eq!(proposal, IoAttempt::Write { bytes: 4, logical_offset: offset });
                Ok::<_, ()>(())
            }, |fd, bytes| {
                assert_eq!(stage.replace(2), 1);
                assert_eq!(fd.as_raw_fd(), original_fd);
                assert_eq!(bytes, piece);
                Ok(bytes.len())
            }).unwrap();
            assert_eq!(stage.get(), 2);
            let pending = writer.pending.as_ref().unwrap();
            assert_eq!(pending.written, offset + 4);
            let expected = if offset == 0 { b"abcd".as_slice() } else { b"abcdefgh".as_slice() };
            assert_eq!(<[u8; 32]>::from(pending.hash.clone().finalize()),
                <[u8; 32]>::from(Sha256::digest(expected)));
            assert_eq!(pending.max_i8, ());
            assert_eq!(Arc::strong_count(&owner), 2);
        }
        // Injected scalar success proves control flow, not physical persistence.
        // Never finish or expose this deliberately unwritten fixture.
        drop(writer);
        assert_eq!(Arc::strong_count(&owner), 1);
    }

    #[test]
    fn real_anonymous_full_pieces_seal_size_digest_bytes_and_same_directory() {
        let bytes: Vec<u8> = (0..MAX_CHUNK_BYTES + 17).map(|i| (i % 256) as u8).collect();
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        for authenticated in [false, true] {
            let owner = Arc::new(Location(tempfile::tempdir().unwrap()));
            let directory: Arc<dyn SnapshotDirectory> = owner.clone();
            let mut writer = if authenticated {
                PublicByteFileWriter::new_in_typed(bytes.len() as u64, digest, directory.clone()).unwrap()
            } else {
                PublicByteFileWriter::new_computed_in_typed(bytes.len() as u64, directory.clone()).unwrap()
            };
            assert!(Arc::ptr_eq(
                writer.pending.as_ref().unwrap().directory.as_ref().unwrap(), &directory,
            ));
            let mut proposals = Vec::new();
            for piece in bytes.chunks(MAX_CHUNK_BYTES) {
                writer.write_exact_piece_authorized_for_tests(piece, &mut |proposal| {
                    proposals.push(proposal);
                    Ok::<_, ()>(())
                }).unwrap();
            }
            assert_eq!(proposals, [
                IoAttempt::Write { bytes: MAX_CHUNK_BYTES, logical_offset: 0 },
                IoAttempt::Write { bytes: 17, logical_offset: MAX_CHUNK_BYTES as u64 },
            ]);
            let snapshot = writer.finish_typed().unwrap();
            assert_eq!(snapshot.size(), bytes.len() as u64);
            assert_eq!(snapshot.digest(), digest);
            assert_eq!(snapshot.file.file.metadata().unwrap().len(), bytes.len() as u64);
            assert_eq!(snapshot.file.file.metadata().unwrap().nlink(), 0);
            assert!(Arc::ptr_eq(snapshot.file._directory.as_ref().unwrap(), &directory));
            for (i, piece) in bytes.chunks(MAX_CHUNK_BYTES).enumerate() {
                let mut actual = vec![0; piece.len()];
                snapshot.read_unformatted((i * MAX_CHUNK_BYTES) as u64, &mut actual).unwrap();
                assert_eq!(actual, piece);
            }
            let path = owner.path().to_path_buf();
            let weak = Arc::downgrade(&owner);
            let reader = snapshot.clone();
            drop(directory);
            drop(owner);
            drop(snapshot);
            assert!(weak.upgrade().is_some());
            assert!(path.is_dir());
            drop(reader);
            assert!(weak.upgrade().is_none());
            assert!(!path.exists());
        }
    }

    #[test]
    fn injected_failures_authorize_once_attempt_once_never_restore_or_publish() {
        for result in [
            Ok(0), Ok(1), Ok(3), Ok(5), Ok(usize::MAX),
            Err(IoOnceError::Errno(libc::EINTR)),
            Err(IoOnceError::Errno(libc::EIO)),
            Err(IoOnceError::Unsupported), Err(IoOnceError::OffsetRange),
        ] {
            let (mut writer, owner) = located(4);
            let stage = Cell::new(0);
            let error = writer.write_exact_piece_authorized_with(b"abcd", &mut |proposal| {
                assert_eq!(stage.replace(1), 0);
                assert_eq!(proposal, IoAttempt::Write { bytes: 4, logical_offset: 0 });
                Ok::<_, ()>(())
            }, |_, piece| {
                assert_eq!(stage.replace(2), 1);
                assert_eq!(piece, b"abcd");
                result
            }).unwrap_err();
            match result {
                Ok(0) => assert!(matches!(error, FacadeError::WriteZero)),
                Ok(_) => assert!(matches!(error, FacadeError::Backend)),
                Err(expected) => assert!(matches!(error, FacadeError::Io(e) if e == expected)),
            }
            assert_eq!(stage.get(), 2);
            assert_eq!(Arc::strong_count(&owner), 1);
            assert_closed(writer);
        }
    }

    #[test]
    fn refusal_and_both_unwind_boundaries_retire_without_fallback() {
        let (mut writer, owner) = located(4);
        let calls = Cell::new(0);
        assert!(matches!(writer.write_exact_piece_authorized_with(b"abcd", &mut |_| {
            calls.set(calls.get() + 1);
            Err(7)
        }, |_, _| panic!("refused attempt")), Err(FacadeError::Authorization(7))));
        assert_eq!(calls.get(), 1);
        assert_eq!(Arc::strong_count(&owner), 1);
        assert_closed(writer);

        for panic_in_authorization in [true, false] {
            let (mut writer, owner) = located(4);
            let stage = Cell::new(0);
            let result = catch_unwind(AssertUnwindSafe(|| {
                let _ = writer.write_exact_piece_authorized_with(b"abcd", &mut |_| {
                    assert_eq!(stage.replace(1), 0);
                    if panic_in_authorization { panic!("authorization unwind"); }
                    Ok::<_, ()>(())
                }, |_, _| {
                    assert_eq!(stage.replace(2), 1);
                    panic!("attempt unwind")
                });
            }));
            assert!(result.is_err());
            assert_eq!(stage.get(), if panic_in_authorization { 1 } else { 2 });
            assert_eq!(Arc::strong_count(&owner), 1);
            assert_closed(writer);
        }
    }

    #[test]
    fn actual_partial_write_after_prior_success_cannot_publish_or_retry() {
        let (mut writer, owner) = located(8);
        writer.write_exact_piece_authorized_for_tests(
            b"abcd", &mut |_| Ok::<_, ()>(()),
        ).unwrap();
        let calls = Cell::new(0);
        assert!(matches!(writer.write_exact_piece_authorized_with(b"efgh", &mut |proposal| {
            assert_eq!(proposal, IoAttempt::Write { bytes: 4, logical_offset: 4 });
            Ok::<_, ()>(())
        }, |fd, piece| {
            calls.set(calls.get() + 1);
            // Real prefix mutation is deliberately not rolled back or published.
            write_once(fd, &piece[..2])
        }), Err(FacadeError::Backend)));
        assert_eq!(calls.get(), 1);
        assert_eq!(Arc::strong_count(&owner), 1);
        assert_closed(writer);
    }

    #[test]
    fn native_readonly_error_and_finish_authentication_remain_fail_closed() {
        let named = tempfile::NamedTempFile::new().unwrap();
        let (mut writer, owner) = located(4);
        writer.pending.as_mut().unwrap().file = File::open(named.path()).unwrap();
        assert!(matches!(writer.write_exact_piece_authorized_for_tests(
            b"abcd", &mut |_| Ok::<_, ()>(()),
        ), Err(FacadeError::Io(IoOnceError::Errno(libc::EBADF)))));
        assert_eq!(Arc::strong_count(&owner), 1);
        assert_closed(writer);
        for (size, expected) in [(5, None), (4, Some([0; 32]))] {
            let mut writer = PublicByteFileWriter::with_expected(size, expected).unwrap();
            writer.write_exact_piece_authorized_for_tests(
                b"abcd", &mut |_| Ok::<_, ()>(()),
            ).unwrap();
            assert!(matches!(writer.finish_typed(), Err(PublicFileFinishError::ContentMismatch)));
        }
    }
}
