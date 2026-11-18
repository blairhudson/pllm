use super::*;
use pllm_core::public_file::{
    FileBacking, PublicByteFile, PublicByteFileWriter, SnapshotDirectory, SnapshotDirectoryError,
};
use std::{os::unix::fs::MetadataExt, path::Path};

// Only a directory location/device check. Core creates, observes, writes and
// seals the real files. This fixture grants no collector or admission authority.
struct Directory(tempfile::TempDir);

impl SnapshotDirectory for Directory {
    fn path(&self) -> &Path {
        self.0.path()
    }

    fn check_file(&self, _: FileBacking) -> Result<(), String> {
        panic!("expected typed directory check")
    }

    fn check_file_typed(&self, file: FileBacking) -> Result<(), SnapshotDirectoryError> {
        let metadata = self.path().metadata().map_err(|_| SnapshotDirectoryError::Io)?;
        if file.device != metadata.dev() {
            return Err(SnapshotDirectoryError::DeviceMismatch);
        }
        Ok(())
    }
}

#[test]
fn split_matrix_matches_public_files_and_preserves_raw_signed_zero() {
    let rows = CHUNK / 3 + 4;
    let elements = rows * 3;
    let fractions = [3.75f32, -5.25, -0.0, 0.0, -2.5, 7.125, 1.5, 4.0];
    let words = [3i64, -5, 0, 0, -2, 7, 1, 4];
    let raw: Vec<_> = (0..elements)
        .flat_map(|i| (fractions[i % fractions.len()] / ONE as f32).to_le_bytes())
        .collect();
    let values: Vec<_> = (0..elements).map(|i| words[i % words.len()]).collect();
    let encoded: Vec<_> = values.iter().flat_map(|word| word.to_le_bytes()).collect();
    let raw_digest: [u8; 32] = Sha256::digest(&raw).into();
    let encoded_digest: [u8; 32] = Sha256::digest(&encoded).into();
    let raw_size = raw.len() as u64;
    let encoded_size = encoded.len() as u64;

    let directory: Arc<dyn SnapshotDirectory> = Arc::new(Directory(tempfile::tempdir().unwrap()));
    let mut ordinary_writer =
        PublicFileWriter::new_computed_in_typed(encoded_size, directory.clone()).unwrap();
    let mut exact_writer =
        PublicFileWriter::new_computed_in_typed(encoded_size, directory.clone()).unwrap();
    let mut byte_writer =
        PublicByteFileWriter::new_computed_in_typed(encoded_size, directory.clone()).unwrap();
    // Raw pairing belongs only to this harness, not the scanner or collector.
    let mut raw_writer =
        PublicByteFileWriter::new_computed_in_typed(raw_size, directory.clone()).unwrap();
    let mut ordinary = Scan::new(elements, Some(3)).unwrap();
    let mut exact = Scan::new_bounded_typed(elements, Some(3)).unwrap();
    let mut byte = Scan::new_byte_backing_typed(elements, Some(3)).unwrap();
    let mut ordinary_norms = source_norms::BlockScan::new(rows, 3, 2).unwrap();
    let mut exact_norms = source_norms::BlockScan::new_exact(rows, 3, 2).unwrap();
    let mut byte_norms = source_norms::BlockScan::new_exact(rows, 3, 2).unwrap();
    let mut offset = 0;
    // Split a row, cross it with a full frame, then close the partial norm block.
    // Scanner accepts short ordered frames; this is not an exact-frame gate.
    for count in [1, CHUNK, elements - CHUNK - 1] {
        let frame = &raw[offset * 4..(offset + count) * 4];
        ordinary.append(offset, frame, &mut ordinary_writer, None, Some(&mut ordinary_norms))
            .unwrap();
        exact.append_bounded_typed(offset, frame, &mut exact_writer, None, Some(&mut exact_norms))
            .unwrap();
        byte.append_byte_backing_typed(offset, frame, &mut byte_writer, None, Some(&mut byte_norms))
            .unwrap();
        raw_writer.write_typed(frame).unwrap();
        offset += count;
    }
    let summaries = [
        ordinary.finish().unwrap(),
        exact.finish_bounded_typed().unwrap(),
        byte.finish_byte_backing_typed().unwrap(),
    ];
    let l1: Vec<u64> = values.chunks_exact(3)
        .map(|r| r.iter().map(|v| v.unsigned_abs()).sum()).collect();
    let square = values.chunks_exact(3)
        .map(|r| r.iter().map(|v| u128::from(v.unsigned_abs()).pow(2)).sum::<u128>()).max();
    let energy = l1.iter().map(|&v| u128::from(v).pow(2)).sum::<u128>();
    for s in summaries {
        assert_eq!((s.lower, s.upper, s.digest), (-5, 7, encoded_digest));
        assert_eq!(s.row_l1, l1.iter().copied().max());
        assert_eq!(s.row_squared_norm, square);
        assert_eq!(s.row_l1_squared_sum, Some(energy));
    }
    let norms = ordinary_norms.finish().unwrap();
    assert_eq!(norms, exact_norms.finish().unwrap());
    assert_eq!(norms, byte_norms.finish().unwrap());

    let byte_file: PublicByteFile = byte_writer.finish_typed().unwrap();
    let raw_file: PublicByteFile = raw_writer.finish_typed().unwrap();
    let mut actual = vec![0; encoded.len()];
    for file in [ordinary_writer.finish().unwrap(), exact_writer.finish_typed().unwrap()] {
        assert_eq!((file.size(), file.digest()), (encoded_size, encoded_digest));
        file.read_unformatted(0, &mut actual).unwrap();
        assert_eq!(actual, encoded);
    }
    // The completed witnesses keep the directory alive after the fixture drops.
    let weak = Arc::downgrade(&directory);
    drop(directory);
    assert_eq!((byte_file.size(), byte_file.digest()), (encoded_size, encoded_digest));
    actual.fill(0xa5);
    byte_file.read_unformatted(0, &mut actual).unwrap();
    assert_eq!(actual, encoded);
    assert_eq!(&actual[16..32], &[0; 16]);
    assert_eq!((raw_file.size(), raw_file.digest()), (raw_size, raw_digest));
    actual.resize(raw.len(), 0);
    raw_file.read_unformatted(0, &mut actual).unwrap();
    assert_eq!(actual, raw);
    assert_eq!(&actual[8..12], &(-0.0f32).to_le_bytes());
    assert_eq!(&actual[12..16], &0.0f32.to_le_bytes());
    drop(byte_file);
    assert!(weak.upgrade().is_some());
    drop(raw_file);
    assert!(weak.upgrade().is_none());
}

#[test]
fn gamma_prefix_burns_scan_on_malformed_word_or_writer_bounds() {
    let directory: Arc<dyn SnapshotDirectory> = Arc::new(Directory(tempfile::tempdir().unwrap()));
    for malformed in [true, false] {
        let mut writer = PublicByteFileWriter::new_computed_in_typed(
            if malformed { 24 } else { 8 }, directory.clone(),
        ).unwrap();
        let mut scan = Scan::new_byte_backing_typed(3, None).unwrap();
        let mut gamma = [i64::MIN; 3];
        scan.append_byte_backing_typed(0, &1f32.to_le_bytes(), &mut writer, Some(&mut gamma), None)
            .unwrap();
        let last = if malformed { f32::NAN } else { 3.0 };
        let frame = [(-2f32).to_le_bytes(), last.to_le_bytes()].concat();
        assert_eq!(
            scan.append_byte_backing_typed(1, &frame, &mut writer, Some(&mut gamma), None),
            Err(Error::Bounds),
        );
        let expected = [ONE, -2 * ONE, if malformed { i64::MIN } else { 3 * ONE }];
        assert_eq!(gamma, expected);
        assert_eq!(scan.offset, 1);
        assert!(scan.retired);
        // Malformed input never reaches the sink failure path. Bounds failure
        // comes after all gamma stores and retires the provisional backing.
        assert_eq!(Arc::strong_count(&directory), if malformed { 2 } else { 1 });
        let retry = [2f32.to_le_bytes(), 3f32.to_le_bytes()].concat();
        assert_eq!(
            scan.append_byte_backing_typed(1, &retry, &mut writer, Some(&mut gamma), None),
            Err(Error::Bounds),
        );
        assert_eq!(gamma, expected);
        assert!(matches!(scan.finish_byte_backing_typed(), Err(Error::Bounds)));
        drop(writer); // No snapshot from either provisional pair.
        assert_eq!(Arc::strong_count(&directory), 1);
    }
}
