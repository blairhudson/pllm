//! Test-only importer cut. Integer oracle never reads collector encoded values.
#![cfg(unix)]
use super::*;
use pllm_core::public_file::{FileBacking, SnapshotDirectoryError};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

struct Directory(tempfile::TempDir);
impl SnapshotDirectory for Directory {
    fn path(&self) -> &Path { self.0.path() }
    fn check_file(&self, backing: FileBacking) -> Result<(), String> {
        if self.path().metadata().map_err(|e| e.to_string())?.dev() == backing.device {
            Ok(())
        } else {
            Err("fixture device differs".into())
        }
    }
    fn check_file_typed(&self, backing: FileBacking) -> Result<(), SnapshotDirectoryError> {
        let device = self.path().metadata().map_err(|_| SnapshotDirectoryError::Io)?.dev();
        if device == backing.device {
            Ok(())
        } else {
            Err(SnapshotDirectoryError::DeviceMismatch)
        }
    }
}

fn fixture(rows: usize, columns: usize) -> (Pending, Vec<i64>) {
    let values: Vec<i64> = (0..rows * columns).map(|i| if i % 3 == 0 { -2 } else { 1 }).collect();
    let row_l1: Vec<u64> = values.chunks(columns)
        .map(|row| row.iter().map(|n| n.unsigned_abs()).sum()).collect();
    let row_squared_norm = values.chunks(columns).map(|row| row.iter()
        .map(|n| u128::from(n.unsigned_abs()).pow(2)).sum::<u128>()).max().unwrap();
    let expected: Vec<u8> = values.iter().flat_map(|n| n.to_le_bytes()).collect();
    let tensor = SourceTensor {
        shape: vec![rows, columns], lower: -2, upper: 1,
        digest: Sha256::digest(&expected).into(), public_q18: None,
        row_l1: row_l1.iter().copied().max(), row_squared_norm: Some(row_squared_norm),
        row_l1_squared_sum: Some(row_l1.iter().map(|n| u128::from(*n).pow(2)).sum()),
    };
    let pending = Pending {
        tensors: vec![("matrix".into(), tensor)], cursor: 0, offset: 0,
        writer: None, i64le: Some(InstalledI64LeOutput::default()),
        hash: Sha256::new(), files: BTreeMap::new(),
        row_sum: 0, row_l1: 0, row_square_sum: 0, row_squared_norm: 0,
        row_l1_squared_sum: 0, binding: [0; 32], norm_scan: None,
        directory: Some(Arc::new(Directory(tempfile::tempdir().unwrap()))),
        norm_state: NormImportState { norms: ImportNorms::Legacy(SourceNorms::new()), sponsor: None },
        norm_entry: None,
    };
    (pending, values)
}

fn raw(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|n| (*n as f32 / ONE as f32).to_le_bytes()).collect()
}

fn append(pending: &mut Pending, offset: usize, bytes: &[u8], borrowed: bool,
    observe: impl FnOnce(InstalledRowPath)) -> Result<(), String> {
    let key = "matrix";
    if borrowed {
        append_frame!([borrowed_proof, observe], [i64le], pending, key, offset, bytes, [i64le]);
    } else {
        append_frame!([fixed_proof, observe], [i64le], pending, key, offset, bytes, [i64le]);
    }
    Ok(())
}

fn state(p: &Pending) -> (usize, usize, u64, u64, u128, u128, u128, [u8; 32]) {
    (p.cursor, p.offset, p.row_sum, p.row_l1, p.row_square_sum,
        p.row_squared_norm, p.row_l1_squared_sum, p.hash.clone().finalize().into())
}

#[test]
fn borrowed_frame_full_tail_second_full_nonzero_carry_matches_fixed_i64le() {
    for (rows, columns) in [(66, 66), (97, 97)] {
        let (mut borrowed, values) = fixture(rows, columns);
        let (mut fixed, _) = fixture(rows, columns);
        for (index, chunk) in values.chunks(4096).enumerate() {
            let offset = index * 4096;
            if index == 1 {
                assert!(borrowed.row_sum > 0 && borrowed.row_square_sum > 0);
            }
            let bytes = raw(chunk);
            let visits = super::super::source::fixed_lane_visits_for_tests();
            append(&mut borrowed, offset, &bytes, true, |path| {
                assert_eq!(path, if chunk.len() == 4096 {
                    InstalledRowPath::BorrowedProven
                } else { InstalledRowPath::BorrowedPlainFallback });
            }).unwrap();
            assert_eq!(super::super::source::fixed_lane_visits_for_tests() - visits,
                if chunk.len() == 4096 { 0 } else { chunk.len() });
            append(&mut fixed, offset, &bytes, false,
                |path| assert_eq!(path, InstalledRowPath::FixedProven)).unwrap();
            assert_eq!(state(&borrowed), state(&fixed));
        }
        assert_eq!((borrowed.cursor, borrowed.offset), (1, 0));
        assert_eq!((borrowed.row_sum, borrowed.row_l1, borrowed.row_square_sum,
            borrowed.row_squared_norm, borrowed.row_l1_squared_sum), (0, 0, 0, 0, 0));
        let expected: Vec<u8> = values.iter().flat_map(|n| n.to_le_bytes()).collect();
        for pending in [&borrowed, &fixed] {
            let owner = pending.i64le.as_ref().unwrap();
            assert!(owner.writer.is_none());
            let file = &owner.files["matrix"].0;
            assert_eq!(file.digest(), <[u8; 32]>::from(Sha256::digest(&expected)));
            let mut output = vec![0; expected.len()];
            file.read(0, &mut output).unwrap();
            assert_eq!(output, expected);
        }
    }
}

#[test]
fn borrowed_frame_numeric_descriptor_first_last_refuse_before_hash_write_advance() {
    for lane in [0, 4095] {
        for (bad, diagnostic) in [
            (f32::INFINITY, "replicated Q18 source range"),
            (2.0 / ONE as f32, "public source coefficient/range differs"),
        ] {
            let (mut pending, values) = fixture(97, 97);
            append(&mut pending, 0, &raw(&values[..4096]), true, |_| ()).unwrap();
            let before = state(&pending);
            let mut bytes = raw(&values[4096..8192]);
            bytes[lane * 4..lane * 4 + 4].copy_from_slice(&bad.to_le_bytes());
            PublicSourceImport::observe_installed_typed_writer_for_tests(false);
            assert_eq!(append(&mut pending, 4096, &bytes, true,
                |path| assert_eq!(path, InstalledRowPath::BorrowedProven)), Err(diagnostic.into()));
            let writer = PublicSourceImport::take_installed_typed_writer_for_tests().unwrap();
            assert_eq!(writer, InstalledTypedWriterFrame::default(), "no write or finish on failed frame");
            let after = state(&pending);
            assert_eq!((after.0, after.1, after.7), (before.0, before.1, before.7));
            assert!(pending.i64le.as_ref().unwrap().writer.is_some());
            assert!(pending.i64le.as_ref().unwrap().files.is_empty());
            // Only successful lanes update row effects; failed lane itself never stores.
            let (mut prefix, _) = fixture(97, 97);
            append(&mut prefix, 0, &raw(&values[..4096]), true, |_| ()).unwrap();
            if lane != 0 {
                append(&mut prefix, 4096, &raw(&values[4096..4096 + lane]), false, |_| ()).unwrap();
            }
            assert_eq!((pending.row_sum, pending.row_l1, pending.row_square_sum,
                pending.row_squared_norm, pending.row_l1_squared_sum),
                (prefix.row_sum, prefix.row_l1, prefix.row_square_sum,
                prefix.row_squared_norm, prefix.row_l1_squared_sum));

            // Inspect the real lane kernel's existing output allocation directly:
            // failed lane and every following lane retain their sentinel bytes.
            let (mut kernel, _) = fixture(97, 97);
            let mut encoded = vec![0xa5; 32_768];
            let mut bytes = raw(&values[..4096]);
            bytes[lane * 4..lane * 4 + 4].copy_from_slice(&bad.to_le_bytes());
            assert_eq!(words(&mut kernel, &bytes, &mut encoded,
                |path| assert_eq!(path, InstalledRowPath::BorrowedProven)), Err(diagnostic.into()));
            assert_eq!(&encoded[..lane * 8],
                values[..lane].iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>());
            assert!(encoded[lane * 8..].iter().all(|byte| *byte == 0xa5));
        }
    }
}

fn words(pending: &mut Pending, bytes: &[u8], encoded: &mut Vec<u8>,
    observe: impl FnOnce(InstalledRowPath)) -> Result<(), String> {
    let tensor = &pending.tensors[pending.cursor].1;
    let offset = pending.offset;
    append_frame_words!(borrowed_proof, observe; pending, tensor, encoded, offset, bytes);
    Ok(())
}

#[test]
fn borrowed_frame_plain_fallback_norm_inline_tail_and_checked_missing_proof() {
    for mode in 0..4 {
        let (mut pending, values) = fixture(97, 97);
        let count = if mode == 3 { 4095 } else { 4096 };
        match mode {
            0 => pending.norm_scan = Some(source_norms::BlockScan::new(97, 97, 1).unwrap()),
            1 => pending.tensors[0].1.public_q18 = Some(values.clone()),
            2 => {
                let tensor = &mut pending.tensors[0].1;
                tensor.row_l1 = None;
                tensor.row_squared_norm = None;
                tensor.row_l1_squared_sum = None;
            }
            _ => (),
        }
        let mut encoded = vec![0; count * 8];
        assert_eq!(RowProof::classify(&pending.tensors[0].1, &pending.cursor).is_some(), mode != 2);
        let visits = super::super::source::fixed_lane_visits_for_tests();
        words(&mut pending, &raw(&values[..count]), &mut encoded,
            |path| assert_eq!(path, if mode == 2 {
                InstalledRowPath::BorrowedCheckedFallback
            } else { InstalledRowPath::BorrowedPlainFallback })).unwrap();
        assert_eq!(super::super::source::fixed_lane_visits_for_tests() - visits, count);
        assert_eq!(encoded, values[..count].iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>());
    }
}

#[test]
fn borrowed_frame_alignment_one_views_check_both_extents_without_copy() {
    let input = vec![0; 16_385];
    let mut output = vec![0; 32_769];
    let input_address = input[1..].as_ptr();
    let output_address = output[1..].as_ptr();
    let (raw, out) = borrowed_frame_lanes(&input[1..], &mut output[1..]).unwrap();
    assert_eq!(raw.as_ptr().cast::<u8>(), input_address);
    assert_eq!(out.as_ptr().cast::<u8>(), output_address);
    for (n, m) in [(16380, 32768), (16384, 32760), (16384, 32769), (16385, 32768)] {
        assert!(borrowed_frame_lanes(&input[..n], &mut output[..m]).is_err());
    }
}
