use super::*;
use pllm_core::public_file::{
    FileBacking, PublicByteFile, PublicByteFileWriter, SnapshotDirectory, SnapshotDirectoryError,
};
use std::{os::unix::fs::MetadataExt, path::Path};
use std::cell::Cell;
use pllm_garble::shared_allocation::{Budget, ExternalCharge, Error as CapacityError};

#[derive(Default)]
struct ScratchObservations {
    initializations: Cell<usize>,
    frame_wipes: Cell<usize>,
    final_wipes: Cell<usize>,
}

// A separate fixture root, never a live request work grant. Only the lexical
// byte slot is covered here; scanner/writer/norm/diagnostic owners remain outside
// this leaf claim. Charge metadata is included by the ordinary charge API.
fn with_scratch(
    root: &Budget,
    observed: &ScratchObservations,
    run: impl FnOnce(&mut ScratchSlot<'_>),
) -> Result<(), CapacityError> {
    assert_eq!(ENCODED_BYTES, 32768);
    let before = root.used_bytes();
    let cover = root.charge_external(ENCODED_BYTES)?;
    assert!(cover.is_for(root));
    assert_eq!(cover.payload_bytes(), ENCODED_BYTES);
    let final_wipes_before = observed.final_wipes.get();
    {
        // No array initialization may precede successful external cover.
        observed.initializations.set(observed.initializations.get() + 1);
        let mut bytes = [0u8; ENCODED_BYTES];
        {
            let mut slot = ScratchSlot {
                bytes: &mut bytes,
                frame_wipes: &observed.frame_wipes,
                final_wipes: &observed.final_wipes,
            };
            run(&mut slot);
            // Deliberately dirty an unused tail even for zero-frame collection.
            // Final cleanup must wipe independently of any frame-guard cleanup.
            slot.bytes[ENCODED_BYTES - 1] = 0xd3;
        }
        assert!(bytes.iter().all(|&b| b == 0));
        assert_eq!(observed.final_wipes.get(), final_wipes_before + 1);
        assert_eq!(root.used_bytes(), before + cover.charged_bytes());
    }
    drop(cover); // Backing scope, final wipe and inspection precede release.
    assert_eq!(root.used_bytes(), before);
    Ok(())
}

fn assert_clean_frame(slot: &ScratchSlot<'_>, address: *const u8, wipes: usize) {
    assert_eq!(slot.bytes.as_ptr(), address);
    assert_eq!(slot.frame_wipes.get(), wipes);
    assert!(slot.bytes.iter().all(|&b| b == 0));
}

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
    let mut scratch_writer =
        PublicByteFileWriter::new_computed_in_typed(encoded_size, directory.clone()).unwrap();
    // Raw pairing belongs only to this harness, not the scanner or collector.
    let mut raw_writer =
        PublicByteFileWriter::new_computed_in_typed(raw_size, directory.clone()).unwrap();
    let mut ordinary = Scan::new(elements, Some(3)).unwrap();
    let mut exact = Scan::new_bounded_typed(elements, Some(3)).unwrap();
    let mut byte = Scan::new_byte_backing_typed(elements, Some(3)).unwrap();
    let mut scratch = Scan::new_scratch_typed(elements, Some(3)).unwrap();
    let mut ordinary_norms = source_norms::BlockScan::new(rows, 3, 2).unwrap();
    let mut exact_norms = source_norms::BlockScan::new_exact(rows, 3, 2).unwrap();
    let mut byte_norms = source_norms::BlockScan::new_exact(rows, 3, 2).unwrap();
    let mut scratch_norms = source_norms::BlockScan::new_exact(rows, 3, 2).unwrap();
    let mut byte_gamma = vec![i64::MIN; elements];
    let mut scratch_gamma = vec![i64::MIN; elements];
    let root = Budget::new(1 << 20).unwrap();
    let observed = ScratchObservations::default();
    let mut offset = 0;
    // Split a row, cross it with a full frame, then close the partial norm block.
    // Scanner accepts short ordered frames; this is not an exact-frame gate.
    with_scratch(&root, &observed, |slot| {
        let address = slot.bytes.as_ptr();
        for (index, count) in [1, CHUNK, elements - CHUNK - 1].into_iter().enumerate() {
            let frame = &raw[offset * 4..(offset + count) * 4];
            ordinary.append(offset, frame, &mut ordinary_writer, None, Some(&mut ordinary_norms))
                .unwrap();
            exact.append_bounded_typed(offset, frame, &mut exact_writer, None, Some(&mut exact_norms))
                .unwrap();
            byte.append_byte_backing_typed(offset, frame, &mut byte_writer,
                Some(&mut byte_gamma), Some(&mut byte_norms))
                .unwrap();
            // Tail is dirty BEFORE each guard acquisition, including short frames.
            slot.bytes.fill(0xa5);
            scratch.append_scratch_typed(offset, frame, &mut scratch_writer,
                Some(&mut scratch_gamma), Some(&mut scratch_norms), slot).unwrap();
            assert_clean_frame(slot, address, index + 1);
            raw_writer.write_typed(frame).unwrap();
            offset += count;
        }
    }).unwrap();
    assert_eq!((observed.initializations.get(), observed.frame_wipes.get(),
        observed.final_wipes.get()), (1, 3, 1));
    assert_eq!(byte_gamma, values);
    assert_eq!(scratch_gamma, values);
    let summaries = [
        ordinary.finish().unwrap(),
        exact.finish_bounded_typed().unwrap(),
        byte.finish_byte_backing_typed().unwrap(),
        scratch.finish_scratch_typed().unwrap(),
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
    assert_eq!(norms, scratch_norms.finish().unwrap());

    let byte_file: PublicByteFile = byte_writer.finish_typed().unwrap();
    let scratch_file = scratch_writer.finish_typed().unwrap();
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
    assert_eq!((scratch_file.size(), scratch_file.digest()), (encoded_size, encoded_digest));
    actual.fill(0xa5);
    scratch_file.read_unformatted(0, &mut actual).unwrap();
    assert_eq!(actual, encoded);
    drop(scratch_file);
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

#[test]
fn scratch_conversion_and_writer_failure_match_same_byte_sink_and_wipe_full_slot() {
    for malformed in [true, false] {
        let directory: Arc<dyn SnapshotDirectory> =
            Arc::new(Directory(tempfile::tempdir().unwrap()));
        let size = if malformed { 24 } else { 8 };
        let mut ordinary_writer =
            PublicByteFileWriter::new_computed_in_typed(size, directory.clone()).unwrap();
        let mut scratch_writer =
            PublicByteFileWriter::new_computed_in_typed(size, directory.clone()).unwrap();
        let mut ordinary = Scan::new_byte_backing_typed(3, None).unwrap();
        let mut scratch = Scan::new_scratch_typed(3, None).unwrap();
        let mut ordinary_gamma = [i64::MIN; 3];
        let mut scratch_gamma = [i64::MIN; 3];
        let root = Budget::new(1 << 20).unwrap();
        let observed = ScratchObservations::default();
        with_scratch(&root, &observed, |slot| {
            let address = slot.bytes.as_ptr();
            let first = 1f32.to_le_bytes();
            ordinary.append_byte_backing_typed(0, &first, &mut ordinary_writer,
                Some(&mut ordinary_gamma), None).unwrap();
            slot.bytes.fill(0xa5);
            scratch.append_scratch_typed(0, &first, &mut scratch_writer,
                Some(&mut scratch_gamma), None, slot).unwrap();
            assert_clean_frame(slot, address, 1);

            let frame = [(-2f32).to_le_bytes(),
                (if malformed { f32::NAN } else { 3.0f32 }).to_le_bytes()].concat();
            let expected = ordinary.append_byte_backing_typed(1, &frame, &mut ordinary_writer,
                Some(&mut ordinary_gamma), None);
            slot.bytes.fill(0x6b);
            let actual = scratch.append_scratch_typed(1, &frame, &mut scratch_writer,
                Some(&mut scratch_gamma), None, slot);
            assert_eq!(expected, Err(Error::Bounds));
            assert_eq!(actual, expected);
            assert_clean_frame(slot, address, 2);
            assert_eq!(scratch_gamma, ordinary_gamma);
            assert_eq!(scratch_gamma,
                [ONE, -2 * ONE, if malformed { i64::MIN } else { 3 * ONE }]);
            assert_eq!((scratch.offset, scratch.retired), (ordinary.offset, ordinary.retired));
            assert_eq!((scratch.offset, scratch.retired), (1, true));
            // Even private failed-prefix hashing remains unchanged.
            assert_eq!(scratch.hash.clone().finalize(), ordinary.hash.clone().finalize());
            // Conversion failure leaves BOTH writers live; bounds failure
            // retires BOTH writers. No altered ownership seam or panic writer.
            assert_eq!(Arc::strong_count(&directory), if malformed { 3 } else { 1 });
            slot.bytes.fill(0x29);
            assert_eq!(scratch.append_scratch_typed(1, &frame, &mut scratch_writer,
                Some(&mut scratch_gamma), None, slot), Err(Error::Bounds));
            assert_eq!(ordinary.append_byte_backing_typed(1, &frame, &mut ordinary_writer,
                Some(&mut ordinary_gamma), None), Err(Error::Bounds));
            assert_eq!(slot.frame_wipes.get(), 2); // retired refusal never borrows
            assert!(slot.bytes.iter().all(|&b| b == 0x29));
        }).unwrap();
        assert_eq!((observed.initializations.get(), observed.frame_wipes.get(),
            observed.final_wipes.get()), (1, 2, 1));
        assert!(matches!(ordinary.finish_byte_backing_typed(), Err(Error::Bounds)));
        assert!(matches!(scratch.finish_scratch_typed(), Err(Error::Bounds)));
        drop(ordinary_writer);
        drop(scratch_writer);
        assert_eq!(Arc::strong_count(&directory), 1);
    }
}

#[test]
fn scratch_zero_frames_and_early_validation_refusal_do_not_wipe_frames() {
    let root = Budget::new(1 << 20).unwrap();
    for refusal in [None, Some((0, Vec::new())), Some((1, 1f32.to_le_bytes().to_vec()))] {
        let observed = ScratchObservations::default();
        let directory: Arc<dyn SnapshotDirectory> =
            Arc::new(Directory(tempfile::tempdir().unwrap()));
        let mut writer =
            PublicByteFileWriter::new_computed_in_typed(8, directory.clone()).unwrap();
        let mut scan = Scan::new_scratch_typed(1, None).unwrap();
        with_scratch(&root, &observed, |slot| {
            slot.bytes.fill(0xa7);
            if let Some((offset, frame)) = &refusal {
                assert_eq!(scan.append_scratch_typed(*offset, frame, &mut writer,
                    None, None, slot), Err(Error::Bounds));
                assert!(scan.retired);
            }
            assert_eq!(slot.frame_wipes.get(), 0);
            assert!(slot.bytes.iter().all(|&b| b == 0xa7));
            assert_eq!(Arc::strong_count(&directory), 2);
        }).unwrap();
        assert_eq!((observed.initializations.get(), observed.frame_wipes.get(),
            observed.final_wipes.get()), (1, 0, 1));
        assert!(matches!(scan.finish_scratch_typed(), Err(Error::Bounds)));
        drop(writer);
        assert_eq!(Arc::strong_count(&directory), 1);
    }
}

#[test]
fn scratch_exact_and_one_short_cover_share_fixture_root_and_refuse_before_initialization() {
    const LIMIT: usize = 1 << 20;
    let root = Budget::new(LIMIT).unwrap();
    let marker = root.charge_external(17).unwrap();
    assert!(marker.is_for(&root));
    let baseline = root.used_bytes();
    let required = ENCODED_BYTES + size_of::<ExternalCharge<'_>>();
    for short in [true, false] {
        let available = required - usize::from(short);
        let pressure = root.charge_external(
            LIMIT - baseline - available - size_of::<ExternalCharge<'_>>(),
        ).unwrap();
        assert!(pressure.is_for(&root));
        assert_eq!(LIMIT - root.used_bytes(), available);
        let before = root.used_bytes();
        let observed = ScratchObservations::default();
        let called = Cell::new(false);
        let result = with_scratch(&root, &observed, |_| {
            called.set(true);
            assert_eq!(root.used_bytes(), LIMIT);
        });
        assert_eq!(result, if short { Err(CapacityError::Resource) } else { Ok(()) });
        assert_eq!(called.get(), !short);
        assert_eq!((observed.initializations.get(), observed.frame_wipes.get(),
            observed.final_wipes.get()), if short { (0, 0, 0) } else { (1, 0, 1) });
        assert_eq!(root.used_bytes(), before);
        drop(pressure);
        assert_eq!(root.used_bytes(), baseline);
    }
    drop(marker);
    assert_eq!(root.used_bytes(), 0);
}

#[test]
fn scratch_guard_unwind_wipes_dirty_unused_tail_without_scanner_or_writer_probe() {
    let root = Budget::new(1 << 20).unwrap();
    let observed = ScratchObservations::default();
    with_scratch(&root, &observed, |slot| {
        let address = slot.bytes.as_ptr();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut frame = slot.borrow_frame();
            assert_eq!(frame.as_ptr(), address);
            frame.fill(0x81);
            panic!("test-only scratch guard unwind");
        }));
        let payload = result.expect_err("expected injected scratch guard unwind");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"test-only scratch guard unwind"));
        assert_clean_frame(slot, address, 1);
    }).unwrap();
    assert_eq!((observed.frame_wipes.get(), observed.final_wipes.get()), (1, 1));
    assert_eq!(root.used_bytes(), 0);
}

#[test]
fn scratch_leaf_uses_shared_validated_loop_and_original_stack_specialization() {
    let source = include_str!("compact_publisher_scan.rs");
    let body = source.split_once("macro_rules! emit_scan {").unwrap().1
        .split_once("=> {").unwrap().1.split_once("\n    };\n}").unwrap().0;
    let validate = body.find("if offset != self.offset").unwrap();
    let borrow = body.find("let mut encoded = scan_encoded!($($scratch)?);").unwrap();
    let words = body.find("for (i, raw) in bytes.chunks_exact(4).enumerate()").unwrap();
    let write = body.find("writer.write_typed(&encoded[..bytes.len() * 2])").unwrap();
    assert!(validate < borrow && borrow < words && words < write);
    assert_eq!(body.matches("encode_and_append_norm!(").count(), 1);
    assert_eq!(body.matches("writer.write_typed(").count(), 1);
    assert!(source.contains("() => { Zeroizing::new([0u8; ENCODED_BYTES]) };"));
    let enabled: Vec<_> = source.match_indices("emit_scan!(").filter_map(|(start, _)| {
        let invocation = source[start..].split_once(");").unwrap().0;
        invocation.contains("scratch =").then_some(start)
    }).collect();
    assert_eq!(enabled.len(), 1);
    let module = source.find("#[cfg(all(test, unix))]\nmod byte_backing_scan").unwrap();
    assert!(module < enabled[0]);
    assert!(!source[..module].contains("scratch = scratch"));
    assert!(source.contains("$($scratch: &mut ScratchSlot<'_>,)?"));
}
