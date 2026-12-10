use super::*;
#[cfg(all(test, unix))]
use pllm_core::public_file::PublicByteFileWriter;

fn same_state(old: &Scan, new: &Scan) {
    assert_eq!((old.elements, old.columns, old.offset, old.retired),
        (new.elements, new.columns, new.offset, new.retired));
    assert_eq!((old.lower, old.upper, old.row_sum, old.row_l1,
        old.row_square_sum, old.row_squared_norm, old.row_l1_squared_sum),
        (new.lower, new.upper, new.row_sum, new.row_l1,
        new.row_square_sum, new.row_squared_norm, new.row_l1_squared_sum));
    assert_eq!(old.hash.clone().finalize(), new.hash.clone().finalize());
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn assert_sealed(writer: PublicFileWriter, expected: &[u8]) {
    let file = writer.finish().unwrap();
    let mut actual = vec![0; expected.len()];
    file.read(0, &mut actual).unwrap();
    assert_eq!(actual.as_slice(), expected);
    assert_eq!(file.digest(), digest(expected));
}

const FIXED_COLUMNS: usize = 95;
const FIXED_ELEMENTS: usize = FIXED_COLUMNS * FIXED_COLUMNS;

fn fixed_matrix() -> (Vec<u8>, Vec<i64>, Vec<u8>) {
    let f32_words = [
        [-3.75f32, 5.25, -0.0, -1.5, 7.125],
        [-9.75, 11.25, 0.0, -2.5, 8.125],
        [-13.75, 15.25, -0.0, -3.5, 9.125],
    ];
    let q18_words = [[-3i64, 5, 0, -1, 7], [-9, 11, 0, -2, 8], [-13, 15, 0, -3, 9]];
    let input = (0..FIXED_ELEMENTS)
        .flat_map(|i| (f32_words[i / CHUNK][i % CHUNK % 5] / ONE as f32).to_le_bytes())
        .collect();
    let words: Vec<i64> = (0..FIXED_ELEMENTS).map(|i| q18_words[i / CHUNK][i % CHUNK % 5]).collect();
    let expected = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    (input, words, expected)
}

fn assert_fixed_prefix(scan: &Scan, words: &[i64], encoded: &[u8]) {
    let row_l1 = |row: &[i64]| row.iter().map(|v| v.unsigned_abs()).sum::<u64>();
    let row_square = |row: &[i64]| row.iter().map(|&v| (i128::from(v) * i128::from(v)) as u128).sum::<u128>();
    let rows = words.chunks_exact(FIXED_COLUMNS);
    let carry = rows.remainder();
    assert_eq!(scan.lower, *words.iter().min().unwrap());
    assert_eq!(scan.upper, *words.iter().max().unwrap());
    assert_eq!(scan.row_l1, rows.clone().map(row_l1).max().unwrap());
    assert_eq!(scan.row_squared_norm, rows.clone().map(row_square).max().unwrap());
    assert_eq!(scan.row_l1_squared_sum, rows.map(|r| u128::from(row_l1(r)).pow(2)).sum::<u128>());
    assert_eq!((scan.row_sum, scan.row_square_sum), (row_l1(carry), row_square(carry)));
    let actual: [u8; 32] = scan.hash.clone().finalize().into();
    assert_eq!(actual, digest(&encoded[..words.len() * 8]));
}

fn assert_only_first_frame_written(mut writer: PublicFileWriter, encoded: &[u8]) {
    // Diagnostic only: fill the entire remainder with distinct bytes. If any
    // second-frame bytes advanced the writer, this write would exceed bounds.
    let mut expected = encoded[..CHUNK * 8].to_vec();
    expected.resize(encoded.len(), 0xa5);
    writer.write_typed(&expected[CHUNK * 8..]).unwrap();
    assert_sealed(writer, &expected);
}

#[test]
fn geometry_candidate_fixed_frames_and_short_tail_match_independent_bytes_and_rows() {
    assert_eq!((CHUNK, CHUNK % FIXED_COLUMNS, FIXED_ELEMENTS - 2 * CHUNK), (4096, 11, 833));
    let (input, words, expected) = fixed_matrix();
    let mut old = Scan::new_typed(FIXED_ELEMENTS, Some(FIXED_COLUMNS)).unwrap();
    let mut new = GeometryCandidate::new(FIXED_ELEMENTS, Some(FIXED_COLUMNS)).unwrap();
    let mut ow = PublicFileWriter::new_computed(expected.len() as u64).unwrap();
    let mut nw = PublicFileWriter::new_computed(expected.len() as u64).unwrap();
    #[cfg(all(test, unix))]
    let (mut byte, mut bw) = (
        GeometryCandidate::new(FIXED_ELEMENTS, Some(FIXED_COLUMNS)).unwrap(),
        PublicByteFileWriter::new_computed(expected.len() as u64).unwrap(),
    );
    let mut offset = 0;
    for (index, end) in [CHUNK, 2 * CHUNK, FIXED_ELEMENTS].into_iter().enumerate() {
        let frame = &input[offset * 4..end * 4];
        old.append_typed(offset, frame, &mut ow, None, None).unwrap();
        new.append(offset, frame, &mut nw, None, None).unwrap();
        same_state(&old, &new.scan);
        assert_eq!(new.dispatches, [0, index + 1, index + 1]);
        assert_eq!(new.scan.offset, end);
        assert!(!new.scan.retired);
        assert_fixed_prefix(&new.scan, &words[..end], &expected);
        #[cfg(all(test, unix))]
        {
            byte.append_proven_bytes(offset, frame, Some(&mut bw)).unwrap();
            assert_eq!(byte.dispatches, [0, index + 1, index + 1]);
            same_state(&new.scan, &byte.scan);
        }
        offset = end;
    }
    let o = old.finish_typed().unwrap();
    let n = new.finish().unwrap();
    assert_eq!((o.lower, o.upper, o.digest, o.row_l1, o.row_squared_norm, o.row_l1_squared_sum),
        (n.lower, n.upper, n.digest, n.row_l1, n.row_squared_norm, n.row_l1_squared_sum));
    assert_eq!(n.digest, digest(&expected));
    assert_sealed(ow, &expected);
    assert_sealed(nw, &expected);
    #[cfg(all(test, unix))]
    {
        let b = byte.finish().unwrap();
        assert_eq!((b.lower, b.upper, b.digest, b.row_l1, b.row_squared_norm, b.row_l1_squared_sum),
            (n.lower, n.upper, n.digest, n.row_l1, n.row_squared_norm, n.row_l1_squared_sum));
        let file = bw.finish_typed().unwrap();
        let mut actual = vec![0; expected.len()];
        file.read(0, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(file.digest(), digest(&expected));
    }
}

#[test]
fn geometry_candidate_short_tail_refusal_hashes_only_its_valid_prefix() {
    let (mut raw, words, expected) = fixed_matrix();
    let invalid = FIXED_ELEMENTS - 1;
    raw[invalid * 4..].copy_from_slice(&0x4a80_0001u32.to_le_bytes());
    let mut checked = Scan::new_typed(FIXED_ELEMENTS, Some(FIXED_COLUMNS)).unwrap();
    let mut candidate = GeometryCandidate::new(FIXED_ELEMENTS, Some(FIXED_COLUMNS)).unwrap();
    let mut checked_writer = PublicFileWriter::new_computed(expected.len() as u64).unwrap();
    let mut candidate_writer = PublicFileWriter::new_computed(expected.len() as u64).unwrap();
    let tail = 2 * CHUNK;
    for offset in [0, CHUNK] {
        let frame = &raw[offset * 4..(offset + CHUNK) * 4];
        checked.append_typed(offset, frame, &mut checked_writer, None, None).unwrap();
        candidate.append(offset, frame, &mut candidate_writer, None, None).unwrap();
    }
    assert_eq!(checked.append_typed(tail, &raw[tail * 4..], &mut checked_writer, None, None),
        Err(Error::Bounds));
    assert_eq!(candidate.append(tail, &raw[tail * 4..], &mut candidate_writer, None, None),
        Err(Error::Bounds));
    assert_eq!(candidate.dispatches, [0, 3, 3]);
    same_state(&checked, &candidate.scan);
    assert_fixed_prefix(&candidate.scan, &words[..invalid], &expected);
    assert_eq!(candidate.scan.offset, tail);
    assert!(matches!(candidate.finish(), Err(Error::Bounds)));
    let mut committed = expected;
    committed[tail * 8..].fill(0xa5);
    candidate_writer.write_typed(&committed[tail * 8..]).unwrap();
    assert_sealed(candidate_writer, &committed);
}

#[test]
fn geometry_candidate_full_gamma_only_frame_uses_proven_slice_loop() {
    let raw = [1f32, -2., 0., 3.5];
    let q18 = [ONE, -2 * ONE, 0, 7 * ONE / 2];
    let input: Vec<u8> = (0..CHUNK).flat_map(|i| raw[i % raw.len()].to_le_bytes()).collect();
    let expected_gamma: Vec<i64> = (0..CHUNK).map(|i| q18[i % q18.len()]).collect();
    let expected_bytes: Vec<u8> = expected_gamma.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut scan = GeometryCandidate::new(CHUNK, Some(4)).unwrap();
    let mut writer = PublicFileWriter::new_computed(expected_bytes.len() as u64).unwrap();
    let mut gamma = vec![i64::MAX; CHUNK];

    scan.append(0, &input, &mut writer, Some(&mut gamma), None).unwrap();
    assert_eq!(scan.dispatches, [0, 1, 0]);
    assert_eq!(gamma, expected_gamma);
    assert_eq!(scan.finish().unwrap().digest, digest(&expected_bytes));
    assert_sealed(writer, &expected_bytes);
}

#[test]
fn geometry_candidate_fixed_invalid_lanes_in_second_frame_keep_only_valid_prefix() {
    let (input, words, expected) = fixed_matrix();
    let first = &input[..CHUNK * 4];
    let second = &input[CHUNK * 4..2 * CHUNK * 4];
    for bad in [0x7fc0_0000u32, 0x7f80_0000, 0xff80_0000, 0x4a80_0001] {
        for i in [0, 2, CHUNK - 1] {
            let mut frame = second.to_vec();
            frame[i * 4..i * 4 + 4].copy_from_slice(&bad.to_le_bytes());
            let mut old = Scan::new_typed(FIXED_ELEMENTS, Some(FIXED_COLUMNS)).unwrap();
            let mut new = GeometryCandidate::new(FIXED_ELEMENTS, Some(FIXED_COLUMNS)).unwrap();
            let mut ow = PublicFileWriter::new_computed(expected.len() as u64).unwrap();
            let mut nw = PublicFileWriter::new_computed(expected.len() as u64).unwrap();
            old.append_typed(0, first, &mut ow, None, None).unwrap();
            new.append(0, first, &mut nw, None, None).unwrap();

            assert_eq!(old.append_typed(CHUNK, &frame, &mut ow, None, None), Err(Error::Bounds));
            assert_eq!(new.append(CHUNK, &frame, &mut nw, None, None), Err(Error::Bounds));
            assert_eq!(new.dispatches, [0, 2, 2]);
            assert_eq!(new.scan.offset, CHUNK);
            assert!(new.scan.retired);
            same_state(&old, &new.scan);
            assert_fixed_prefix(&new.scan, &words[..CHUNK + i], &expected);

            assert_eq!(old.append_typed(CHUNK, second, &mut ow, None, None), Err(Error::Bounds));
            assert_eq!(new.append(CHUNK, second, &mut nw, None, None), Err(Error::Bounds));
            assert_eq!(new.dispatches, [0, 3, 2]);
            same_state(&old, &new.scan);
            assert_fixed_prefix(&new.scan, &words[..CHUNK + i], &expected);
            assert!(matches!(old.finish_typed(), Err(Error::Bounds)));
            assert!(matches!(new.finish(), Err(Error::Bounds)));
            assert_only_first_frame_written(ow, &expected);
            assert_only_first_frame_written(nw, &expected);
        }
    }
}

#[test]
fn geometry_candidate_fixed_second_frame_pre_write_unwind_keeps_full_state_without_commit() {
    let (input, words, expected) = fixed_matrix();
    let second = &input[CHUNK * 4..2 * CHUNK * 4];
    let mut scan = GeometryCandidate::new(FIXED_ELEMENTS, Some(FIXED_COLUMNS)).unwrap();
    let mut writer = PublicFileWriter::new_computed(expected.len() as u64).unwrap();
    scan.append(0, &input[..CHUNK * 4], &mut writer, None, None).unwrap();
    scan.unwind_before_write = true;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        scan.append(CHUNK, second, &mut writer, None, None)
    }));
    let panic = result.expect_err("expected pre-write unwind");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"geometry candidate pre-write unwind"));
    assert_eq!(scan.dispatches, [0, 2, 2]);
    assert_eq!(scan.scan.offset, CHUNK);
    assert!(scan.scan.retired);
    assert_fixed_prefix(&scan.scan, &words[..2 * CHUNK], &expected);
    scan.unwind_before_write = false;
    assert_eq!(scan.append(CHUNK, second, &mut writer, None, None), Err(Error::Bounds));
    assert_eq!(scan.dispatches, [0, 3, 2]);
    assert!(matches!(scan.finish(), Err(Error::Bounds)));
    assert_only_first_frame_written(writer, &expected);
}

#[test]
fn geometry_candidate_proof_exact_boundary_and_predecessor_without_tensor_allocation() {
    let rows = 1usize << 26;
    let columns = 1usize << 11;
    // Independent powers: row L1=2^51, square=2^102, total=2^128.
    assert_eq!(u128::MAX / (1u128 << 102), (1u128 << 26) - 1);
    assert!(GeometryRowProof::derive(rows * columns, Some(columns)).is_none());
    let proof = GeometryRowProof::derive((rows - 1) * columns, Some(columns)).unwrap();
    assert_eq!((proof.rows, proof.columns), (rows - 1, columns));
    assert!(GeometryRowProof::derive(1usize << 24, Some(1usize << 24)).is_none());
    assert!(GeometryRowProof::derive((1usize << 24) - 1, Some((1usize << 24) - 1)).is_some());
    for (n, c) in [(0, Some(1)), (1, Some(0)), (3, Some(2)), (3, None)] {
        assert!(GeometryRowProof::derive(n, c).is_none());
    }
    // Geometry refuses proof, not a legal small-valued tensor prefix.
    let n = rows * columns;
    let mut candidate = GeometryCandidate::new(n, Some(columns)).unwrap();
    assert!(candidate.proof.is_none());
    let mut old = Scan::new_typed(n, Some(columns)).unwrap();
    let mut ow = PublicFileWriter::new_computed(8).unwrap();
    let mut nw = PublicFileWriter::new_computed(8).unwrap();
    old.append_typed(0, &1f32.to_le_bytes(), &mut ow, None, None).unwrap();
    candidate.append(0, &1f32.to_le_bytes(), &mut nw, None, None).unwrap();
    assert_eq!(candidate.dispatches, [1, 0, 0]);
    same_state(&old, &candidate.scan);
    assert_eq!(ow.finish().unwrap().digest(), nw.finish().unwrap().digest());
    assert!(old.finish_typed().is_err());
    assert!(candidate.finish().is_err());
}

#[test]
fn geometry_candidate_distinct_loop_literal_extremes_zero_subnormal_split_frames() {
    let bits = [0x4a80_0000u32, 0xca80_0000, 0x0000_0000, 0x8000_0000,
        0x0000_0001, 0x8000_0001, 0x4a7f_ffff, 0xca7f_ffff];
    let expected = [1i64 << 40, -(1i64 << 40), 0, 0, 0, 0,
        1_099_511_562_240, -1_099_511_562_240];
    let bytes: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut old = Scan::new_typed(8, Some(4)).unwrap();
    let mut new = GeometryCandidate::new(8, Some(4)).unwrap();
    assert!(new.proof.is_some());
    let mut ow = PublicFileWriter::new_computed(64).unwrap();
    let mut nw = PublicFileWriter::new_computed(64).unwrap();
    let mut og = [9; 8]; let mut ng = [9; 8];
    let mut offset = 0;
    for (frame_index, count) in [1, 2, 3, 2].into_iter().enumerate() {
        let frame = &bytes[offset * 4..(offset + count) * 4];
        old.append_typed(offset, frame, &mut ow, Some(&mut og), None).unwrap();
        new.append(offset, frame, &mut nw, Some(&mut ng), None).unwrap();
        assert_eq!(new.dispatches, [0, frame_index + 1, 0]);
        same_state(&old, &new.scan);
        offset += count;
    }
    assert_eq!(og, expected); assert_eq!(ng, expected);
    let o = old.finish_typed().unwrap(); let n = new.finish().unwrap();
    let row_l1 = [2u128 << 40, 2 * 1_099_511_562_240u128];
    assert_eq!(n.row_l1, Some(2u64 << 40));
    assert_eq!(n.row_squared_norm, Some(2u128 << 80));
    assert_eq!(n.row_l1_squared_sum, Some(row_l1.iter().map(|x| x * x).sum()));
    assert_eq!((o.lower, o.upper, o.digest, o.row_l1, o.row_squared_norm, o.row_l1_squared_sum),
        (n.lower, n.upper, n.digest, n.row_l1, n.row_squared_norm, n.row_l1_squared_sum));
    let of = ow.finish().unwrap(); let nf = nw.finish().unwrap();
    let expected_bytes: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    for file in [&of, &nf] {
        let mut actual = [0; 64]; file.read(0, &mut actual).unwrap();
        assert_eq!(actual.as_slice(), expected_bytes);
        assert_eq!(file.digest(), n.digest);
    }
}

#[test]
fn geometry_candidate_odd_rows_energy_boundary_rejects_rounding_down_rows() {
    // c=k*2^20 gives (c*M)^2=k^2*2^120. Independently, u128
    // holds at most 255 such units: 3*100 overflows, 2*100 and 3*81 fit.
    assert_eq!(u128::MAX >> 120, 255);
    let columns = 10usize << 20;
    assert!(3 * 100 > 255);
    assert!(GeometryRowProof::derive(3 * columns, Some(columns)).is_none());
    for (rows, columns, units) in [(1, columns, 100), (2, columns, 200),
        (3, 9usize << 20, 243)] {
        assert!(units <= 255);
        let proof = GeometryRowProof::derive(rows * columns, Some(columns)).unwrap();
        assert_eq!((proof.rows, proof.columns), (rows, columns));
    }
    // Construction itself must retain genuine odd geometry and choose fallback;
    // only scalar scanner state is allocated, never the large tensor.
    let candidate = GeometryCandidate::new(3 * columns, Some(columns)).unwrap();
    assert!(candidate.proof.is_none());
    assert_eq!(candidate.scan.elements, 3 * columns);
    assert_eq!(candidate.dispatches, [0, 0, 0]);
}

#[test]
fn geometry_candidate_observes_executed_dispatch_not_preappend_proof_presence() {
    let mut candidate = GeometryCandidate::new(2, Some(2)).unwrap();
    let mut writer = PublicFileWriter::new_computed(16).unwrap();
    assert!(candidate.proof.is_some());
    assert_eq!(candidate.dispatches, [0, 0, 0]);
    candidate.append(0, &1f32.to_le_bytes(), &mut writer, None, None).unwrap();
    // Clearing proof inside append before dispatch cannot satisfy this assertion.
    assert_eq!(candidate.dispatches, [0, 1, 1]);
    // Explicit test-local control: the same qualifying scanner really executes
    // checked fallback when its proof is absent, rather than reporting its shape.
    candidate.proof = None;
    candidate.append(1, &2f32.to_le_bytes(), &mut writer, None, None).unwrap();
    assert_eq!(candidate.dispatches, [1, 1, 1]);
    let summary = candidate.finish().unwrap();
    assert_eq!(summary.row_l1, Some(3 * ONE as u64));
    assert_eq!(summary.digest, writer.finish().unwrap().digest());
}

#[test]
fn geometry_candidate_bad_after_valid_prefix_same_retirement_and_norm_order() {
    for bad in [0x7fc0_0000u32, 0x7f80_0000, 0xff80_0000, 0x4a80_0001] {
        let mut old = Scan::new_typed(4, Some(2)).unwrap();
        let mut new = GeometryCandidate::new(4, Some(2)).unwrap();
        let mut ow = PublicFileWriter::new_computed(32).unwrap();
        let mut nw = PublicFileWriter::new_computed(32).unwrap();
        let mut og = [0; 4]; let mut ng = [0; 4];
        let mut on = source_norms::BlockScan::new(2, 2, 1).unwrap();
        let mut nn = source_norms::BlockScan::new(2, 2, 1).unwrap();
        let first = 1f32.to_le_bytes();
        old.append_typed(0, &first, &mut ow, Some(&mut og), Some(&mut on)).unwrap();
        new.append(0, &first, &mut nw, Some(&mut ng), Some(&mut nn)).unwrap();
        let frame: Vec<u8> = [2f32.to_bits(), bad, 3f32.to_bits()].iter()
            .flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(old.append_typed(1, &frame, &mut ow, Some(&mut og), Some(&mut on)),
            Err(Error::Bounds));
        assert_eq!(new.append(1, &frame, &mut nw, Some(&mut ng), Some(&mut nn)),
            Err(Error::Bounds));
        same_state(&old, &new.scan);
        assert_eq!(og, [ONE, 2 * ONE, 0, 0]); assert_eq!(ng, og);
        assert_eq!(on.finish(), nn.finish());
        assert_eq!(old.append_typed(1, &first, &mut ow, None, None), Err(Error::Bounds));
        assert_eq!(new.append(1, &first, &mut nw, None, None), Err(Error::Bounds));
        assert!(old.finish_typed().is_err()); assert!(new.finish().is_err());
        // Failed frame wrote no bytes. Borrowed writer still open, not retired
        // by scanner; completing here is diagnostic only, never publication.
        ow.write_typed(&[0; 24]).unwrap(); nw.write_typed(&[0; 24]).unwrap();
        assert_eq!(ow.finish().unwrap().digest(), nw.finish().unwrap().digest());
    }
}

#[test]
fn geometry_candidate_success_many_norm_replacements_and_partial_final_block() {
    let rows = CHUNK / 3 + 4;
    let elements = rows * 3;
    let bytes: Vec<u8> = (0..elements).flat_map(|i|
        [1f32, -2., 0.][i % 3].to_le_bytes()).collect();
    let mut old = Scan::new_typed(elements, Some(3)).unwrap();
    let mut new = GeometryCandidate::new(elements, Some(3)).unwrap();
    let mut ow = PublicFileWriter::new_computed((elements * 8) as u64).unwrap();
    let mut nw = PublicFileWriter::new_computed((elements * 8) as u64).unwrap();
    let mut on = source_norms::BlockScan::new(rows, 3, 2).unwrap();
    let mut nn = source_norms::BlockScan::new(rows, 3, 2).unwrap();
    let mut offset = 0;
    for count in [1, CHUNK, elements - CHUNK - 1] {
        let frame = &bytes[offset * 4..(offset + count) * 4];
        old.append_typed(offset, frame, &mut ow, None, Some(&mut on)).unwrap();
        new.append(offset, frame, &mut nw, None, Some(&mut nn)).unwrap();
        same_state(&old, &new.scan);
        offset += count;
    }
    assert_eq!(new.dispatches, [0, 3, 0]);
    assert_eq!(on.finish().unwrap(), nn.finish().unwrap());
    let o = old.finish_typed().unwrap(); let n = new.finish().unwrap();
    assert_eq!(o.digest, n.digest);
    assert_eq!(n.row_l1_squared_sum, Some(rows as u128 * 9 * (ONE as u128).pow(2)));
    assert_eq!(ow.finish().unwrap().digest(), nw.finish().unwrap().digest());
}

#[test]
fn geometry_candidate_independent_actual_source_work_inventory_including_setup_and_replacements() {
    // Source-level operation inventory, NOT K/V/P or a whole-publisher quote.
    // Bind distinct actual bodies; do not compare two aliases or subtract a
    // guessed discount from a legacy quote. Existing nominal quote oracles
    // cover the checked path, not either candidate branch.
    let source = include_str!("compact_publisher_scan.rs");
    let old = source.split("if let Some(columns) = self.columns {").nth(1).unwrap()
        .split("\n        writer.write_typed").next().unwrap();
    let new = source.split("macro_rules! proven_word_effects {").nth(1).unwrap()
        .split("\n#[cfg(test)]").next().unwrap();
    assert_eq!(old.matches(".checked_add(").count(), 3);
    assert_eq!(old.matches(".ok_or(").count(), 3);
    assert_eq!(old.matches(".unsigned_abs()").count(), 2);
    assert_eq!(old.matches(".pow(2)").count(), 2);
    assert_eq!(new.matches(".checked_add(").count(), 0);
    assert_eq!(new.matches(" += ").count(), 3);
    assert!(new.contains("magnitude * magnitude"));
    assert!(new.contains("l1 * l1"));
    assert!(!new.contains(".hash.update("));
    let proof = source.split("impl GeometryRowProof {").nth(1).unwrap()
        .split("\n#[cfg(test)]").next().unwrap();
    assert_eq!(proof.matches(".checked_mul(").count(), 5);
    assert_eq!(proof.matches("u64::try_from(").count(), 1);
    let constructor = source.split("impl GeometryCandidate {").nth(1).unwrap()
        .split("    fn append(").next().unwrap();
    assert_eq!(constructor.matches("GeometryRowProof::derive(").count(), 1);
    let dispatch = source.split("let Some(proof) = &self.proof else {").nth(1).unwrap()
        .split("    fn append_proven(").next().unwrap();
    assert_eq!(dispatch.matches("self.scan.append_typed(").count(), 1);
    assert!(dispatch.contains("self.append_proven(columns, offset, bytes, gamma, norms, |frame| writer.write_typed(frame))"));
    let append = source.split("    fn append_proven(").nth(1).unwrap()
        .split("    pub(super) fn finish(self)").next().unwrap();
    assert!(!append.contains("self.proof"));
    assert_eq!(append.matches("proven_word_effects!(").count(), 2);
    assert_eq!(append.matches("write(frame).map_err(compact_write_error_typed)?;").count(), 1);
    assert_eq!(append.matches("Zeroizing::new(").count(), 1);
    let fixed = append.split("self.dispatches[2] += 1;").nth(1).unwrap()
        .split("\n        } else {").next().unwrap();
    let (fill, after_fill) = fixed.split_once("})();").unwrap();
    assert!(fill.contains("let fill = (|| -> Result<(), usize> {"));
    assert!(fill.contains("lanes.iter().zip(encoded.iter_mut()).enumerate()"));
    let encode = fill.find("super::encode_q18_fixed_word!(*raw, i)").unwrap();
    let store = fill.find("*out = word;").unwrap();
    let effects = fill.find("proven_word_effects!(").unwrap();
    assert!(encode < store && store < effects);
    assert!(!fill.contains(".hash.update("));
    assert_eq!(after_fill.matches(".hash.update(").count(), 2);
    assert!(after_fill.contains("Ok(()) => scan.hash.update(frame)"));
    assert!(after_fill.contains("if i != 0 { scan.hash.update(&frame[..8 * i]); }"));
    assert!(after_fill.find("scan.hash.update(&frame[..8 * i]);").unwrap()
        < after_fill.find("return Err(Error::Bounds);").unwrap());
    let attributed = append.split("let encoded = encoded.as_flattened_mut();").nth(1).unwrap();
    assert_eq!(attributed.matches(".hash.update(").count(), 1);
    assert!(attributed.find("scan.hash.update(word);").unwrap()
        < attributed.find("proven_word_effects!(").unwrap());

    // Independent reached-success operation counts across split frames. Setup
    // is charged once, not once per word/frame/block replacement. Replacement
    // counts derive from individual completed block endpoints, not rate helpers.
    let rows = CHUNK / 3 + 4;
    let columns = 3;
    let n = rows * columns;
    let mut words = 0; let mut closures = 0; let mut replacements = 0;
    let mut offset = 0;
    for count in [1, CHUNK, n - CHUNK - 1] {
        for index in offset..offset + count {
            words += 1;
            if (index + 1) % columns == 0 { closures += 1; }
            if (index + 1) % (2 * columns) == 0 && index + 1 < n {
                replacements += 1;
            }
        }
        offset += count;
    }
    let old_checked_adds = words * 2 + closures;
    let new_plain_adds = n * 2 + rows;
    assert_eq!(old_checked_adds, new_plain_adds);
    assert_eq!(closures, rows);
    assert_eq!(replacements, (rows - 1) / 2);
    assert!(old_checked_adds > 5); // five proof multiplies do not recur
    // Both attributed paths call the SAME ordinary norm owner per word,
    // preserving replacement construction/lifecycle work.
    let old_body = source.split("macro_rules! emit_scan {").nth(1).unwrap()
        .split("\n    };\n}").next().unwrap();
    let live = old_body.lines().map(|line| line.split_once("//").map_or(line, |(code, _)| code))
        .collect::<String>().split_whitespace().collect::<String>();
    assert_eq!(live.matches("encode_and_append_norm!(").count(), 1);
    assert_eq!(live.matches(stringify! {
        for (i, raw) in bytes.chunks_exact(4).enumerate() {
            encode_and_append_norm!(value, raw, $encode, scan, norms.as_mut(),
                offset, i, $norm_append, $norm_error);
            if let Some(g) = gamma.as_mut() { g[offset + i] = value; }
            let word = value.to_le_bytes();
        }
    }.split_whitespace().collect::<String>().trim_end_matches('}')).count(), 1);
    assert!(!live.contains("scan.$norm_append("));
    assert!(append.contains("norm.append(offset + i, std::slice::from_ref(&value))"));
    // Counts above cannot authorize a debit: ABI/control/move/cleanup rows and
    // failure-prefix maxima remain explicitly outstanding in quote module.
}

#[test]
fn geometry_candidate_frame_norm_and_writer_refusals_match_checked_path() {
    for fault in 0..5 {
        let mut old = Scan::new_typed(4, Some(2)).unwrap();
        let mut new = GeometryCandidate::new(4, Some(2)).unwrap();
        let size = if fault == 4 { 8 } else { 32 };
        let mut ow = PublicFileWriter::new_computed(size).unwrap();
        let mut nw = PublicFileWriter::new_computed(size).unwrap();
        let mut og = vec![0; if fault == 2 { 3 } else { 4 }];
        let mut ng = og.clone();
        let mut on = source_norms::BlockScan::new(if fault == 3 { 1 } else { 2 }, 2, 1).unwrap();
        let mut nn = source_norms::BlockScan::new(if fault == 3 { 1 } else { 2 }, 2, 1).unwrap();
        let bytes: Vec<u8> = [1f32, -2., 3., -4.].iter().flat_map(|v| v.to_le_bytes()).collect();
        let offset = usize::from(fault == 0);
        let frame = if fault == 1 { &bytes[..3] } else { &bytes[..] };
        assert_eq!(old.append_typed(offset, frame, &mut ow, Some(&mut og), Some(&mut on)), Err(Error::Bounds));
        assert_eq!(new.append(offset, frame, &mut nw, Some(&mut ng), Some(&mut nn)), Err(Error::Bounds));
        same_state(&old, &new.scan);
        assert_eq!(og, ng);
        assert_eq!(on.finish(), nn.finish());
        assert!(old.finish_typed().is_err()); assert!(new.finish().is_err());
    }
}
