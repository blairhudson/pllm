// Real legacy File writers, with only the candidate's statistic splice changed.
use super::*;

fn assert_pair_closed(mut candidate: PublicFileWriter, mut legacy: PublicFileWriter) {
    assert!(candidate.pending.is_none());
    assert!(legacy.pending.is_none());
    for bytes in [b"x".as_slice(), b""] {
        assert_eq!(candidate.write_block_stat_for_tests(bytes).unwrap_err(),
            "public snapshot writer is closed");
        assert_eq!(legacy.write(bytes).unwrap_err(), "public snapshot writer is closed");
    }
    assert_eq!(candidate.finish().err().unwrap(), "public snapshot writer is closed");
    assert_eq!(legacy.finish().err().unwrap(), "public snapshot writer is closed");
}

fn assert_snapshot(snapshot: &PublicFile, bytes: &[u8]) {
    // Expected values come from the original input, not either writer's output.
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    assert_eq!(snapshot.size(), bytes.len() as u64);
    assert_eq!(snapshot.digest(), digest);
    assert_eq!(snapshot.max_i8(), signed_i8_max_abs_oracle(bytes));
    let mut actual = vec![0; bytes.len()];
    snapshot.read(0, &mut actual).unwrap();
    assert_eq!(actual, bytes);
    assert_eq!(snapshot.file.metadata().unwrap().len(), bytes.len() as u64);
}

#[test]
fn block_stat_writer_exact_roundtrip_minimum_early_and_without_minimum() {
    for minimum in [true, false] {
        let mut bytes = vec![3; 79];
        bytes[0] = if minimum { 0x80 } else { 0x81 };
        bytes[32] = 91;
        bytes[64] = 0xff;
        assert_eq!(signed_i8_max_abs_oracle(&bytes), if minimum { 128 } else { 127 });
        for authenticated in [false, true] {
            let digest: [u8; 32] = Sha256::digest(&bytes).into();
            let make = || if authenticated {
                PublicFileWriter::new(bytes.len() as u64, digest).unwrap()
            } else {
                PublicFileWriter::new_computed(bytes.len() as u64).unwrap()
            };
            let mut candidate = make();
            let mut legacy = make();
            // Each append has full vectors plus a tail. The final, smaller
            // maximum must not overwrite the earlier 128 (or 127).
            for (start, end) in [(0, 33), (33, 79)] {
                candidate.write_block_stat_for_tests(&bytes[start..end]).unwrap();
                legacy.write(&bytes[start..end]).unwrap();
                let expected = signed_i8_max_abs_oracle(&bytes[..end]);
                for writer in [&candidate, &legacy] {
                    let pending = writer.pending.as_ref().unwrap();
                    assert_eq!(pending.max_i8, expected);
                    assert_eq!(pending.written, end as u64);
                    let digest: [u8; 32] = Sha256::digest(&bytes[..end]).into();
                    assert_eq!(<[u8; 32]>::from(pending.hash.clone().finalize()), digest);
                }
            }
            assert_snapshot(&candidate.finish().unwrap(), &bytes);
            assert_snapshot(&legacy.finish().unwrap(), &bytes);
        }
    }
}

#[test]
fn block_stat_writer_bounds_precede_readonly_io_and_retire_sticky() {
    let mut named = tempfile::NamedTempFile::new().unwrap();
    named.write_all(b"kept").unwrap();
    let oversized = vec![0; MAX_CHUNK_BYTES + 1];
    // Include remaining-size refusal after a successful append and checked-add
    // overflow; read-only backing would yield a native error if I/O ran first.
    // The chunk-cap case fits its declared size, so only the cap refuses it.
    // Remaining-size cases use inputs within the cap, independently.
    for (size, written, bytes) in [(4, 0, b"".as_slice()), (4, 0, b"abcde"),
        (oversized.len() as u64, 0, oversized.as_slice()),
        (4, 3, b"de"), (4, u64::MAX, b"x")] {
        let mut candidate = PublicFileWriter::new_computed(size).unwrap();
        let mut legacy = PublicFileWriter::new_computed(size).unwrap();
        if written == 3 {
            candidate.write_block_stat_for_tests(b"abc").unwrap();
            legacy.write(b"abc").unwrap();
        }
        for writer in [&mut candidate, &mut legacy] {
            let pending = writer.pending.as_mut().unwrap();
            pending.file = File::open(named.path()).unwrap();
            pending.written = written;
        }
        assert_eq!(candidate.write_block_stat_for_tests(bytes).unwrap_err(),
            "public snapshot chunk exceeds bounds");
        assert_eq!(legacy.write(bytes).unwrap_err(), "public snapshot chunk exceeds bounds");
        assert_eq!(std::fs::read(named.path()).unwrap(), b"kept");
        assert_pair_closed(candidate, legacy);
    }
}

#[test]
fn block_stat_writer_native_io_parity_and_failure_directory_sponsorship() {
    let mut named = tempfile::NamedTempFile::new().unwrap();
    named.write_all(b"kept").unwrap();
    let native = File::open(named.path()).unwrap().write_all(b"abcd").unwrap_err().to_string();
    for bounds in [false, true] {
        let owner = Arc::new(Location { directory: tempfile::tempdir().unwrap(), reject: false });
        let weak = Arc::downgrade(&owner);
        let path = owner.path().to_path_buf();
        let mut candidate = PublicFileWriter::new_computed_in(4, owner.clone()).unwrap();
        let mut legacy = PublicFileWriter::new_computed_in(4, owner.clone()).unwrap();
        for writer in [&mut candidate, &mut legacy] {
            writer.pending.as_mut().unwrap().file = File::open(named.path()).unwrap();
        }
        let bytes = if bounds { b"".as_slice() } else { b"abcd" };
        let expected = if bounds { "public snapshot chunk exceeds bounds" } else { &native };
        assert_eq!(candidate.write_block_stat_for_tests(bytes).unwrap_err(), expected);
        assert_eq!(legacy.write(bytes).unwrap_err(), expected);
        assert_pair_closed(candidate, legacy);
        assert_eq!(std::fs::read(named.path()).unwrap(), b"kept");
        // The independent concrete sponsor survives retirement. These checks
        // concern directory custody, never physical File-close acknowledgement.
        assert!(weak.upgrade().is_some());
        assert!(path.is_dir());
        drop(owner);
        assert!(weak.upgrade().is_none());
        assert!(!path.exists());
    }
}

#[test]
fn block_stat_writer_short_and_digest_finish_failures_release_directory() {
    for short in [false, true] {
        let owner = Arc::new(Location { directory: tempfile::tempdir().unwrap(), reject: false });
        let weak = Arc::downgrade(&owner);
        let path = owner.path().to_path_buf();
        let mut candidate = PublicFileWriter::new_in(4, [0; 32], owner.clone()).unwrap();
        let mut legacy = PublicFileWriter::new_in(4, [0; 32], owner.clone()).unwrap();
        let bytes = if short { b"abc".as_slice() } else { b"abcd" };
        let digest: [u8; 32] = Sha256::digest(bytes).into();
        assert_ne!(digest, [0; 32]);
        candidate.write_block_stat_for_tests(bytes).unwrap();
        legacy.write(bytes).unwrap();
        if short {
            // Isolate size failure from authentication failure.
            candidate.pending.as_mut().unwrap().expected = Some(digest);
            legacy.pending.as_mut().unwrap().expected = Some(digest);
        }
        assert_eq!(candidate.finish().err().unwrap(), "public snapshot digest or size differs");
        assert_eq!(legacy.finish().err().unwrap(), "public snapshot digest or size differs");
        assert!(weak.upgrade().is_some());
        assert!(path.is_dir());
        drop(owner);
        assert!(weak.upgrade().is_none());
        assert!(!path.exists());
    }
}

#[test]
fn block_stat_writer_success_retains_directory_until_last_snapshot_clone() {
    let owner = Arc::new(Location { directory: tempfile::tempdir().unwrap(), reject: false });
    let weak = Arc::downgrade(&owner);
    let path = owner.path().to_path_buf();
    let bytes = [0x80; 33];
    let mut candidate = PublicFileWriter::new_computed_in(33, owner.clone()).unwrap();
    let mut legacy = PublicFileWriter::new_computed_in(33, owner.clone()).unwrap();
    candidate.write_block_stat_for_tests(&bytes).unwrap();
    legacy.write(&bytes).unwrap();
    let candidate = candidate.finish().unwrap();
    let legacy = legacy.finish().unwrap();
    let candidate_clone = candidate.clone();
    let legacy_clone = legacy.clone();
    assert_snapshot(&legacy, &bytes);
    assert_snapshot(&legacy_clone, &bytes);
    drop(legacy);
    drop(legacy_clone);
    drop(owner);
    // No legacy owner or external sponsor can mask candidate custody loss.
    assert!(weak.upgrade().is_some());
    assert!(path.is_dir());
    assert_snapshot(&candidate, &bytes);
    drop(candidate);
    assert!(weak.upgrade().is_some());
    assert!(path.is_dir());
    assert_snapshot(&candidate_clone, &bytes);
    drop(candidate_clone);
    assert!(weak.upgrade().is_none());
    assert!(!path.exists());
    // No Arc-count inference about descriptor close or storage retirement.
}
