//! Original File reference plus shared authorized File-path regressions.
//! The test-only reference explicitly retries EINTR; the public API does not.
//! Neither the reference nor local debits establish a production ledger proof.

use super::{File, PublicFile, PublicFileStorage, PublicFileWriter, PublicReadError, MAX_CHUNK_BYTES};
use crate::fd_close_once::{read_at_once, read_at_once_flat_for_test, IoOnceError};
use std::{
    cell::Cell,
    io,
    os::fd::{AsFd, BorrowedFd},
};

#[derive(Debug)]
enum AuthorizedReadError<E> {
    Bounds,
    Authorization(E),
    File(io::Error),
    Backend,
}

impl<M> PublicFileStorage<File, M> {
    /// Authorize each proposed (remaining byte count, offset) before attempting
    /// it. Finite quota may refuse work that the legacy loop would continue.
    /// On any error the output is unusable, even if a prefix was filled.
    fn read_exact_authorized_for_test<E>(
        &self,
        offset: u64,
        dst: &mut [u8],
        authorize: &mut impl FnMut(usize, u64) -> Result<(), E>,
    ) -> Result<(), AuthorizedReadError<E>> {
        self.read_exact_authorized_with(offset, dst, authorize, read_at_once)
    }

    fn read_exact_authorized_with<E>(
        &self,
        offset: u64,
        mut dst: &mut [u8],
        authorize: &mut impl FnMut(usize, u64) -> Result<(), E>,
        mut attempt: impl FnMut(BorrowedFd<'_>, &mut [u8], u64) -> Result<usize, IoOnceError>,
    ) -> Result<(), AuthorizedReadError<E>> {
        let length = dst.len();
        if length == 0 || length > MAX_CHUNK_BYTES {
            return Err(AuthorizedReadError::Bounds);
        }
        let end = offset
            .checked_add(length as u64)
            .ok_or(AuthorizedReadError::Bounds)?;
        if end > self.size {
            return Err(AuthorizedReadError::Bounds);
        }

        let mut offset = offset;
        while !dst.is_empty() {
            authorize(dst.len(), offset).map_err(AuthorizedReadError::Authorization)?;
            match attempt(File::as_fd(&self.file.file), dst, offset) {
                Ok(0) => {
                    // Match Rust 1.85.1 FileExt::read_exact_at kind and display.
                    return Err(AuthorizedReadError::File(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer",
                    )));
                }
                Ok(n) if n <= dst.len() => {
                    dst = &mut dst[n..];
                    offset += n as u64;
                }
                Err(IoOnceError::Errno(libc::EINTR)) => continue,
                Err(IoOnceError::Errno(errno)) => {
                    return Err(AuthorizedReadError::File(io::Error::from_raw_os_error(errno)));
                }
                // A bad test result or a mismatch with the macOS bounded profile.
                _ => return Err(AuthorizedReadError::Backend),
            }
        }
        Ok(())
    }
}

const CONTENT: &[u8] = b"abcdef";
const SENTINEL: u8 = 0xaa;

fn seal(bytes: &[u8]) -> PublicFile {
    let mut writer = PublicFileWriter::new_computed(bytes.len() as u64).unwrap();
    for chunk in bytes.chunks(MAX_CHUNK_BYTES) {
        writer.write_typed(chunk).unwrap();
    }
    writer.finish_typed().unwrap()
}

#[test]
fn full_first_attempt_succeeds_after_one_local_debit() {
    let snapshot = seal(CONTENT);
    type ReadOnce = fn(BorrowedFd<'_>, &mut [u8], u64) -> Result<usize, IoOnceError>;
    let reads: [ReadOnce; 2] = [read_at_once, read_at_once_flat_for_test];
    for read_once in reads {
        let credits = Cell::new(1);
        let mut attempted = false;
        let mut dst = [SENTINEL; 6];
        let result = snapshot.read_exact_authorized_with(
            1,
            &mut dst[..5],
            &mut |count, offset| {
                assert_eq!((count, offset), (5, 1));
                assert_eq!(credits.get(), 1, "unexpected second proposal");
                credits.set(0);
                Ok::<_, ()>(())
            },
            |fd, suffix, offset| {
                assert!(!attempted, "unexpected second attempt");
                assert_eq!(credits.get(), 0, "read attempted before debit");
                assert_eq!((suffix.len(), offset), (5, 1));
                attempted = true;
                read_once(fd, suffix, offset)
            },
        );
        result.unwrap();
        assert!(attempted);
        assert_eq!(dst, [b'b', b'c', b'd', b'e', b'f', SENTINEL]);
    }
}

#[test]
fn short_read_then_injected_eintr_needs_a_new_debit_for_each_suffix_attempt() {
    let snapshot = seal(CONTENT);
    let suffixes = [(5, 1), (3, 3), (3, 3)];
    type ReadOnce = fn(BorrowedFd<'_>, &mut [u8], u64) -> Result<usize, IoOnceError>;
    let (nested, flat): (ReadOnce, ReadOnce) = (read_at_once, read_at_once_flat_for_test);
    for (read_once, allowance) in [(nested, 2usize), (nested, 3), (flat, 2), (flat, 3)] {
        // Local ordering witness only; these credits are not an original ledger.
        let credits = Cell::new(allowance);
        let mut proposals = Vec::new();
        let mut attempts = Vec::new();
        let mut dst = [SENTINEL; 6];
        let result = snapshot.read_exact_authorized_with(
            1,
            &mut dst[..5],
            &mut |count, offset| {
                proposals.push((count, offset));
                let remaining = credits.get().checked_sub(1).ok_or("attempt quota")?;
                credits.set(remaining);
                Ok(())
            },
            |fd, suffix, offset| {
                let step = attempts.len();
                assert_eq!(credits.get(), allowance - step - 1);
                attempts.push((suffix.len(), offset));
                match step {
                    // Real transfer, short relative to the proposed suffix.
                    0 => read_once(fd, &mut suffix[..2], offset),
                    // Injected return, not an interrupted physical syscall.
                    1 => Err(IoOnceError::Errno(libc::EINTR)),
                    2 => read_once(fd, suffix, offset),
                    _ => panic!("unexpected attempt"),
                }
            },
        );
        assert_eq!(proposals, suffixes);
        assert_eq!(attempts, suffixes[..allowance]);
        assert_eq!(credits.get(), 0);
        if allowance == 2 {
            assert!(matches!(
                result,
                Err(AuthorizedReadError::Authorization("attempt quota"))
            ));
            assert_eq!(dst, [b'b', b'c', SENTINEL, SENTINEL, SENTINEL, SENTINEL]);
        } else {
            result.unwrap();
            assert_eq!(dst, [b'b', b'c', b'd', b'e', b'f', SENTINEL]);
        }
    }
}

#[test]
fn bounds_win_before_authorization_or_attempt() {
    // Oversized slice fits the sealed size, so the chunk guard must reject it.
    let mut dst = vec![SENTINEL; MAX_CHUNK_BYTES + 1];
    let snapshot = seal(&dst);
    for (offset, len) in [
        (0, 0),
        (0, dst.len()),
        (u64::MAX, 1),
        (snapshot.size() - 1, 2),
    ] {
        assert!(matches!(
            snapshot.read_exact_authorized_with::<()>(
                offset,
                &mut dst[..len],
                &mut |_, _| panic!("invalid request authorized"),
                |_, _, _| panic!("invalid request attempted"),
            ),
            Err(AuthorizedReadError::Bounds)
        ));
        assert!(matches!(
            snapshot.read_unformatted(offset, &mut dst[..len]),
            Err(PublicReadError::Bounds)
        ));
    }
    assert!(dst.iter().all(|&byte| byte == SENTINEL));
}

#[test]
fn real_truncated_snapshot_matches_legacy_unexpected_eof() {
    let snapshot = seal(CONTENT);
    // Only this test owns the snapshot. Leave the cached sealed size unchanged.
    snapshot.file.file.set_len(3).unwrap();
    assert_eq!(snapshot.size(), CONTENT.len() as u64);

    let mut dst = [SENTINEL; 6];
    let mut proposals = Vec::new();
    let result = snapshot.read_exact_authorized_for_test(1, &mut dst[..5], &mut |count, offset| {
        proposals.push((count, offset));
        Ok::<_, ()>(())
    });
    let Err(AuthorizedReadError::File(error)) = result else {
        panic!("expected file EOF, got {result:?}");
    };
    assert_eq!(proposals, [(5, 1), (3, 3)]);
    assert_eq!(dst, [b'b', b'c', SENTINEL, SENTINEL, SENTINEL, SENTINEL]);

    let mut legacy_dst = [SENTINEL; 6];
    let Err(PublicReadError::Io(legacy)) = snapshot.read_unformatted(1, &mut legacy_dst[..5]) else {
        panic!("expected legacy file EOF");
    };
    assert_eq!(legacy_dst, dst);
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    assert_eq!(error.kind(), legacy.kind());
    assert_eq!(error.to_string(), legacy.to_string());
    assert_eq!(error.raw_os_error(), legacy.raw_os_error());
}

#[test]
fn injected_non_eintr_errno_is_preserved_without_retry() {
    let snapshot = seal(CONTENT);
    let mut calls = 0;
    let result = snapshot.read_exact_authorized_with(
        1,
        &mut [SENTINEL],
        &mut |_, _| {
            calls += 1;
            assert_eq!(calls, 1);
            Ok::<_, ()>(())
        },
        |_, _, _| Err(IoOnceError::Errno(libc::EIO)),
    );
    let Err(AuthorizedReadError::File(error)) = result else {
        panic!("expected file errno, got {result:?}");
    };
    let expected = io::Error::from_raw_os_error(libc::EIO);
    assert_eq!(error.raw_os_error(), Some(libc::EIO));
    assert_eq!(error.kind(), expected.kind());
    assert_eq!(error.to_string(), expected.to_string());
    assert_eq!(calls, 1);
}

#[test]
fn shared_file_api_reads_real_coefficient_and_byte_snapshots() {
    use super::{IoAttempt, PublicByteFile, PublicByteFileWriter};

    let snapshot = seal(CONTENT);
    let mut writer = PublicByteFileWriter::new_computed(CONTENT.len() as u64).unwrap();
    writer.write_typed(CONTENT).unwrap();
    let byte_snapshot: PublicByteFile = writer.finish_typed().unwrap();

    fn check<M>(snapshot: &PublicFileStorage<File, M>) {
        let mut proposals = Vec::new();
        let mut dst = [SENTINEL; 6];
        snapshot.read_authorized(1, &mut dst[..5], &mut |proposal| {
            proposals.push(proposal);
            Ok::<_, ()>(())
        }).unwrap();
        assert_eq!(proposals, [IoAttempt::Read { bytes: 5, offset: 1 }]);
        assert_eq!(dst, [b'b', b'c', b'd', b'e', b'f', SENTINEL]);
    }
    check(&snapshot);
    check(&byte_snapshot);
}

#[test]
fn shared_file_short_progress_obeys_external_two_call_limit() {
    use super::{FacadeError, IoAttempt};

    let snapshot = seal(CONTENT);
    // This callback alone owns the finite policy; the reusable loop has no cap.
    let credits = Cell::new(2usize);
    let mut proposals = Vec::new();
    let mut attempts = Vec::new();
    let mut dst = [SENTINEL; 6];
    let result = snapshot.read_authorized_with(
        1, &mut dst[..5],
        &mut |proposal| {
            proposals.push(proposal);
            credits.set(credits.get().checked_sub(1).ok_or("call limit")?);
            Ok(())
        },
        |fd, suffix, offset| {
            assert_eq!(credits.get(), 1 - attempts.len(), "attempt before debit");
            attempts.push((suffix.len(), offset));
            read_at_once(fd, &mut suffix[..1], offset)
        },
    );
    assert!(matches!(result, Err(FacadeError::Authorization("call limit"))));
    assert_eq!(proposals, [
        IoAttempt::Read { bytes: 5, offset: 1 },
        IoAttempt::Read { bytes: 4, offset: 2 },
        IoAttempt::Read { bytes: 3, offset: 3 },
    ]);
    assert_eq!(attempts, [(5, 1), (4, 2)]);
    assert_eq!(credits.get(), 0);
    // Prefix evidence only: any error makes the whole requested output unusable.
    assert_eq!(dst, [b'b', b'c', SENTINEL, SENTINEL, SENTINEL, SENTINEL]);
}

#[test]
fn shared_file_eintr_returns_immediately_without_retry_or_legacy_fallback() {
    use super::{FacadeError, IoAttempt};

    let snapshot = seal(CONTENT);
    let mut proposals = Vec::new();
    let mut attempts = 0;
    let mut dst = [SENTINEL; 5];
    let result = snapshot.read_authorized_with(
        1, &mut dst,
        &mut |proposal| {
            proposals.push(proposal);
            Ok::<_, ()>(())
        },
        |fd, suffix, offset| {
            attempts += 1;
            match attempts {
                1 => read_at_once(fd, &mut suffix[..2], offset),
                2 => Err(IoOnceError::Errno(libc::EINTR)),
                _ => panic!("EINTR must not retry"),
            }
        },
    );
    assert!(matches!(result, Err(FacadeError::Io(IoOnceError::Errno(libc::EINTR)))));
    assert_eq!(attempts, 2);
    assert_eq!(proposals, [
        IoAttempt::Read { bytes: 5, offset: 1 },
        IoAttempt::Read { bytes: 3, offset: 3 },
    ]);
    assert_eq!(dst, [b'b', b'c', SENTINEL, SENTINEL, SENTINEL]);
}

#[test]
fn shared_file_bounds_and_initial_refusal_do_not_attempt_io() {
    use super::{FacadeError, IoAttempt};

    let mut dst = vec![SENTINEL; MAX_CHUNK_BYTES + 1];
    // Oversized request fits the sealed size, isolating the chunk guard.
    let snapshot = seal(&dst);
    for (offset, length) in [
        (0, 0),
        (0, dst.len()),
        (u64::MAX, 1),
        (snapshot.size() - 1, 2),
    ] {
        assert!(matches!(
            snapshot.read_authorized_with::<()>(
                offset, &mut dst[..length],
                &mut |_| panic!("invalid request authorized"),
                |_, _, _| panic!("invalid request attempted"),
            ),
            Err(FacadeError::Bounds)
        ));
    }
    assert!(matches!(
        snapshot.read_authorized_with(
            1, &mut dst[..5],
            &mut |proposal| {
                assert_eq!(proposal, IoAttempt::Read { bytes: 5, offset: 1 });
                Err("refused")
            },
            |_, _, _| panic!("refused request attempted"),
        ),
        Err(FacadeError::Authorization("refused"))
    ));
    assert!(dst.iter().all(|&byte| byte == SENTINEL));
}

#[test]
fn shared_file_real_eof_and_injected_overreport_remain_typed() {
    use super::FacadeError;

    let snapshot = seal(CONTENT);
    snapshot.file.file.set_len(3).unwrap();
    let mut dst = [SENTINEL; 5];
    let mut proposals = 0;
    let result = snapshot.read_authorized(1, &mut dst, &mut |_| {
        proposals += 1;
        Ok::<_, ()>(())
    });
    assert!(matches!(result, Err(FacadeError::UnexpectedEof)));
    assert_eq!(proposals, 2);
    assert_eq!(dst, [b'b', b'c', SENTINEL, SENTINEL, SENTINEL]);

    let mut attempts = 0;
    let result = snapshot.read_authorized_with(
        0, &mut dst[..1], &mut |_| Ok::<_, ()>(()),
        |_, suffix, _| {
            attempts += 1;
            Ok(suffix.len() + 1)
        },
    );
    assert!(matches!(result, Err(FacadeError::Backend)));
    assert_eq!(attempts, 1);
}
