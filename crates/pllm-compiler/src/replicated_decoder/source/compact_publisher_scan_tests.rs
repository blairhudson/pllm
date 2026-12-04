use super::*;

#[test]
#[ignore = "measures local snapshot throughput; run explicitly"]
fn smollm2_compact_scan_and_write_sample() {
    use std::time::Instant;

    // Same input width as SmolLM2. Sample an embedding slice and one complete
    // Q projection, whose block norms use the 64-wide attention head geometry.
    // The two paths have different rates; pooling them would hide that cost.
    for (label, rows, block_rows) in [
        ("embedding_slice", 512, None),
        ("query_projection", 576, Some(64)),
    ] {
        let columns = 576;
        let elements = rows * columns;
        let norm = block_rows.map(|rows_per_block| (rows, columns, rows_per_block));
        let mut estimate = quote::ScanEstimate::default();
        estimate.count_tensor(elements, Some(columns), false, norm);
        let mut frame = [0; CHUNK * size_of::<f32>()];
        for (i, word) in frame.chunks_exact_mut(size_of::<f32>()).enumerate() {
            let coefficient = (i as f32 % 31.0 - 15.0) / 1024.0;
            word.copy_from_slice(&coefficient.to_le_bytes());
        }

        for trial in 1..=3 {
            let started = Instant::now();
            let mut scan = Scan::new(elements, Some(columns)).unwrap();
            let mut norms = norm.map(|(r, c, b)| source_norms::BlockScan::new(r, c, b).unwrap());
            let raw_bytes = elements as u64 * 4;
            let mut raw = PublicFileWriter::new_computed(raw_bytes).unwrap();
            let mut encoded = PublicFileWriter::new_computed(raw_bytes * 2).unwrap();
            for offset in (0..elements).step_by(CHUNK) {
                let bytes = &frame[..(elements - offset).min(CHUNK) * 4];
                scan.append(offset, bytes, &mut encoded, None, norms.as_mut()).unwrap();
                raw.write_typed(bytes).unwrap();
            }
            let summary = scan.finish().unwrap();
            let raw = raw.finish().unwrap();
            let encoded = encoded.finish().unwrap();
            let norms = norms.map(|scan| scan.finish().unwrap());
            let elapsed = started.elapsed();

            assert_eq!(raw.size(), raw_bytes);
            assert_eq!(encoded.size(), raw_bytes * 2);
            assert_eq!(encoded.digest(), summary.digest);
            assert_eq!((summary.lower, summary.upper), (-3840, 3840));
            assert_eq!(norms.is_some(), block_rows.is_some());
            eprintln!(
                "{label} trial={trial} values={elements} frames={} logical_work={} elapsed_ns={}",
                estimate.frames, estimate.total_work, elapsed.as_nanos(),
            );
        }
    }
}

#[test]
fn publisher_f32_epsilon_boundaries_have_independent_literal_q18_words() {
    // Binary32 predecessor of 2^-18, then exact 2^-18 and 2^-17.
    // Expected words are literals, not results from either encoder.
    let input = [
        1e-6_f32,
        f32::from_bits(0x367f_ffff),
        f32::from_bits(0x3680_0000),
        f32::from_bits(0x3700_0000),
    ];
    let expected = [0_i64, 0, 1, 2];
    assert_eq!(input[0].to_bits(), 0x3586_37bd);
    let bytes: Vec<_> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    for typed in [false, true] {
        let mut scan = if typed { Scan::new_typed(4, None).unwrap() }
            else { Scan::new(4, None).unwrap() };
        let mut writer = PublicFileWriter::new_computed(32).unwrap();
        let mut gamma = [-1; 4];
        for (offset, word) in bytes.chunks_exact(4).enumerate() {
            assert_eq!(encode_q18(word).unwrap(), expected[offset]);
            assert_eq!(encode_q18_typed(word).unwrap(), expected[offset]);
            if typed {
                scan.append_typed(offset, word, &mut writer, Some(&mut gamma), None).unwrap();
            } else {
                scan.append(offset, word, &mut writer, Some(&mut gamma), None).unwrap();
            }
        }
        let summary = if typed { scan.finish_typed().unwrap() }
            else { scan.finish().unwrap() };
        let snapshot = if typed { writer.finish_typed().unwrap() }
            else { writer.finish().unwrap() };
        assert_eq!(gamma, expected);
        let mut actual = [0; 32];
        snapshot.read(0, &mut actual).unwrap();
        let expected_bytes: Vec<_> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(actual.as_slice(), expected_bytes);
        assert_eq!(summary.digest, snapshot.digest());
        assert_eq!((summary.lower, summary.upper), (0, 2));
    }
}

#[test]
fn typed_encoder_independent_toward_zero_range_and_width_oracle() {
    for (value, expected) in [
        (0.5 / ONE as f32, 0), (-0.5 / ONE as f32, 0),
        (1.5 / ONE as f32, 1), (-1.5 / ONE as f32, -1),
        (f32::from_bits(1), 0), (-f32::from_bits(1), 0),
        ((1u64 << 40) as f32 / ONE as f32, 1i64 << 40),
        (-((1u64 << 40) as f32) / ONE as f32, -(1i64 << 40)),
    ] {
        assert_eq!(encode_q18_typed(&value.to_le_bytes()), Ok(expected));
        assert_eq!(encode_q18(&value.to_le_bytes()).unwrap(), expected);
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY,
        f32::from_bits(((1u64 << 40) as f32 / ONE as f32).to_bits() + 1)] {
        assert_eq!(encode_q18_typed(&value.to_le_bytes()), Err(Error::Bounds));
        assert_eq!(encode_q18(&value.to_le_bytes()).unwrap_err(), "replicated Q18 source range");
    }
    for width in [0, 1, 3, 5, 8] {
        assert_eq!(encode_q18_typed(&[0; 8][..width]), Err(Error::Bounds));
        assert_eq!(encode_q18(&[0; 8][..width]).unwrap_err(), "invalid float32 source word");
    }
}

#[test]
fn typed_scan_fixed_bridges_consume_concrete_errors_without_string_result() {
    for error in [PublicWriteError::Closed, PublicWriteError::Bounds, PublicWriteError::Io] {
        assert_eq!(compact_write_error_typed(error), Error::Bounds);
    }
    for error in [Error::Bounds, Error::Allocation, Error::Binding, Error::Role,
        Error::Phase, Error::Shape, Error::Entropy, Error::Retired] {
        assert_eq!(compact_norm_error_typed(error), Error::Bounds);
    }
    assert!(!std::mem::needs_drop::<Result<i64, Error>>());
    assert!(!std::mem::needs_drop::<Result<(), Error>>());
    // Legacy formula deliberately retains its String-result layout.
    assert_eq!(Scan::inline_peak_bytes(), 2 * size_of::<Scan>()
        + 2 * size_of::<Zeroizing<[u8; ENCODED_BYTES]>>()
        + size_of::<Result<Summary, String>>() + 16 * size_of::<usize>());
}

#[test]
fn typed_scan_same_partial_mutations_sticky_retirement_and_legacy_failure_prefixes() {
    for fault in 0..9 {
        let mut legacy = Scan::new(2, Some(1)).unwrap();
        let mut typed = Scan::new_typed(2, Some(1)).unwrap();
        let mut lw = PublicFileWriter::new_computed(if fault == 8 { 8 } else { 16 }).unwrap();
        let mut tw = PublicFileWriter::new_computed(if fault == 8 { 8 } else { 16 }).unwrap();
        let mut lg = [0; 2];
        let mut tg = [0; 2];
        let mut ln = source_norms::BlockScan::new(if fault == 4 { 1 } else { 2 }, 1, 1).unwrap();
        let mut tn = source_norms::BlockScan::new(if fault == 4 { 1 } else { 2 }, 1, 1).unwrap();
        match fault {
            5 => { legacy.row_sum = u64::MAX; typed.row_sum = u64::MAX; }
            6 => { legacy.row_square_sum = u128::MAX; typed.row_square_sum = u128::MAX; }
            7 => { legacy.row_l1_squared_sum = u128::MAX; typed.row_l1_squared_sum = u128::MAX; }
            _ => {}
        }
        let values = [1f32, if fault == 3 { f32::NAN } else { 2f32 }];
        let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let frame = if fault == 2 { &bytes[..3] } else { &bytes[..] };
        let offset = usize::from(fault == 1);
        let l = legacy.append(offset, frame, &mut lw, Some(&mut lg), Some(&mut ln));
        let t = typed.append_typed(offset, frame, &mut tw, Some(&mut tg), Some(&mut tn));
        assert_eq!(lg, tg);
        assert_eq!((legacy.offset, legacy.retired, legacy.lower, legacy.upper,
            legacy.row_sum, legacy.row_square_sum, legacy.row_l1_squared_sum),
            (typed.offset, typed.retired, typed.lower, typed.upper,
            typed.row_sum, typed.row_square_sum, typed.row_l1_squared_sum));
        assert_eq!(ln.finish(), tn.finish());
        if fault == 0 {
            l.unwrap(); t.unwrap();
            let l = legacy.finish().unwrap();
            let t = typed.finish_typed().unwrap();
            assert_eq!((l.digest, l.lower, l.upper, l.row_l1, l.row_squared_norm, l.row_l1_squared_sum),
                (t.digest, t.lower, t.upper, t.row_l1, t.row_squared_norm, t.row_l1_squared_sum));
            assert_eq!(lw.finish().unwrap().digest(), tw.finish_typed().unwrap().digest());
        } else {
            let expected = match fault {
                1 | 2 => "invalid ordered replicated source frame",
                3 => "replicated Q18 source range",
                4 => "PUMA truncation rejected: Shape",
                5 => "public row bound overflow",
                6 => "public row square bound overflow",
                7 => "public row energy overflow",
                _ => "public snapshot chunk exceeds bounds",
            };
            assert_eq!(l.unwrap_err(), expected);
            assert_eq!(t, Err(Error::Bounds));
            assert_eq!(legacy.append(0, &bytes, &mut lw, None, None).unwrap_err(),
                "retired compact source scan");
            assert_eq!(typed.append_typed(0, &bytes, &mut tw, None, None), Err(Error::Bounds));
            assert_eq!(legacy.finish().err().unwrap(), "incomplete compact source scan");
            assert!(matches!(typed.finish_typed(), Err(Error::Bounds)));
        }
    }
    for (elements, columns) in [(0, None), (2, Some(0)), (2, Some(3))] {
        assert_eq!(Scan::new(elements, columns).err().unwrap(), "invalid compact source scan shape");
        assert!(matches!(Scan::new_typed(elements, columns), Err(Error::Bounds)));
    }
}

#[test]
fn original_f32_cast_toward_zero_and_subnormal_behavior_is_not_reinterpreted() {
    for (value, expected) in [
        (0.5 / ONE as f32, 0),
        (-0.5 / ONE as f32, 0),
        (1.5 / ONE as f32, 1),
        (-1.5 / ONE as f32, -1),
        (f32::from_bits(1), 0),
        (-f32::from_bits(1), 0),
    ] {
        assert_eq!(encode_q18(&value.to_le_bytes()).unwrap(), expected);
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(encode_q18(&value.to_le_bytes()).is_err());
    }
}

#[test]
fn actual_snapshot_word_boundaries_128_and_4096_preserve_full_tail_bytes() {
    for count in [127, 128, 129, 4095, 4096, 4097] {
        let words: Vec<_> = (0..count)
            .map(|i| if i % 2 == 0 { 0.125f32 } else { -0.375f32 })
            .collect();
        let bytes: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut scan = Scan::new(count, None).unwrap();
        let mut writer = PublicFileWriter::new_computed((count * 8) as u64).unwrap();
        let mut gamma = vec![0; count];
        for (frame, chunk) in bytes.chunks(CHUNK * 4).enumerate() {
            scan.append(frame * CHUNK, chunk, &mut writer, Some(&mut gamma), None)
                .unwrap();
        }
        let summary = scan.finish().unwrap();
        let snapshot = writer.finish().unwrap();
        let expected: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| encode_q18(v).unwrap())
            .collect();
        assert_eq!(gamma, expected);
        let expected_bytes: Vec<_> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut actual = vec![0; count * 8];
        snapshot.read(0, &mut actual).unwrap();
        assert_eq!(actual, expected_bytes);
        assert_eq!(summary.digest, snapshot.digest());
    }
}

#[test]
fn borrowed_block_scan_crosses_original_row_and_block_boundaries() {
    let bytes: Vec<_> = (1..=8).flat_map(|v| (v as f32).to_le_bytes()).collect();
    let expected: Vec<_> = bytes
        .chunks_exact(4)
        .map(|v| encode_q18(v).unwrap())
        .collect();
    let mut reference = source_norms::BlockScan::new(4, 2, 2).unwrap();
    reference.append(0, &expected).unwrap();
    let mut norms = source_norms::BlockScan::new(4, 2, 2).unwrap();
    let mut scan = Scan::new(8, Some(2)).unwrap();
    let mut writer = PublicFileWriter::new_computed(64).unwrap();
    for (i, chunk) in bytes.chunks(12).enumerate() {
        scan.append(i * 3, chunk, &mut writer, None, Some(&mut norms))
            .unwrap();
    }
    assert_eq!(norms.finish().unwrap(), reference.finish().unwrap());
    assert_eq!(
        scan.finish().unwrap().digest,
        writer.finish().unwrap().digest()
    );
}

#[test]
fn borrowed_failure_leaves_partial_gamma_norm_and_open_writer_for_collector_cleanup() {
    for broken_norm in [false, true] {
        let mut scan = Scan::new(2, None).unwrap();
        let mut writer = PublicFileWriter::new_computed(16).unwrap();
        let mut gamma = [0; 2];
        let mut norms =
            source_norms::BlockScan::new(if broken_norm { 1 } else { 2 }, 1, 1).unwrap();
        let bytes: Vec<_> = [1f32, if broken_norm { 2. } else { f32::NAN }]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert!(scan
            .append(0, &bytes, &mut writer, Some(&mut gamma), Some(&mut norms))
            .is_err());
        assert_eq!(gamma, [ONE, 0]);
        assert!(norms.finish().is_err());
        assert!(scan.finish().is_err());
        // Deliberately show component does NOT close a borrowed writer. A real
        // collector must DROP it, never complete/publish it as done below solely
        // to observe the open handle in this non-authoritative component test.
        writer.write(&[0; 16]).unwrap();
        assert!(writer.finish().is_ok());
    }
}

#[test]
fn private_stat_overflow_branch_burns_without_huge_source_or_wrapping() {
    for energy in [false, true] {
        let mut scan = Scan::new(1, Some(1)).unwrap();
        if energy {
            scan.row_l1_squared_sum = u128::MAX;
        } else {
            scan.row_sum = u64::MAX;
        }
        let mut writer = PublicFileWriter::new_computed(8).unwrap();
        let mut gamma = [0];
        // Unit-level branch injection, NOT a genuine source/certificate fixture.
        assert!(scan
            .append(0, &1f32.to_le_bytes(), &mut writer, Some(&mut gamma), None)
            .is_err());
        assert_eq!(gamma, [ONE]);
        assert!(scan.finish().is_err());
        drop(writer);
    }
}

#[test]
fn bounded_scan_matches_original_q18_row_statistics_and_snapshot_bytes() {
    let mut scan = Scan::new(6, Some(3)).unwrap();
    let mut writer = PublicFileWriter::new_computed(48).unwrap();
    let input = [1f32, -2., 0.5, 0., 3., -1.];
    let bytes: Vec<_> = input.iter().flat_map(|f| f.to_le_bytes()).collect();
    scan.append(0, &bytes[..8], &mut writer, None, None)
        .unwrap();
    scan.append(2, &bytes[8..], &mut writer, None, None)
        .unwrap();
    let summary = scan.finish().unwrap();
    let file = writer.finish().unwrap();
    let expected: Vec<_> = bytes
        .chunks_exact(4)
        .map(|v| encode_q18(v).unwrap())
        .collect();
    let expected_bytes: Vec<_> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut actual = [0; 48];
    file.read(0, &mut actual).unwrap();
    assert_eq!(actual.as_slice(), expected_bytes);
    assert_eq!(summary.digest, file.digest());
    assert_eq!(summary.lower, -2 * ONE);
    assert_eq!(summary.upper, 3 * ONE);
    assert_eq!(summary.row_l1, Some(4 * ONE as u64));
    assert_eq!(summary.row_squared_norm, Some(10 * (ONE as u128).pow(2)));
    assert_eq!(
        summary.row_l1_squared_sum,
        Some(113 * (ONE as u128).pow(2) / 4)
    );
}

#[test]
fn gamma_stays_in_snapshot_and_actual_preallocated_destination() {
    let mut scan = Scan::new(2, None).unwrap();
    let mut gamma = [0; 2];
    let mut writer = PublicFileWriter::new_computed(16).unwrap();
    let bytes: Vec<_> = [1f32, 2.].iter().flat_map(|f| f.to_le_bytes()).collect();
    scan.append(0, &bytes, &mut writer, Some(&mut gamma), None)
        .unwrap();
    let summary = scan.finish().unwrap();
    let file = writer.finish().unwrap();
    assert_eq!(gamma, [ONE, 2 * ONE]);
    assert_eq!(summary.row_l1, None);
    assert_eq!(summary.digest, file.digest());
    assert!(Scan::inline_peak_bytes() >= ENCODED_BYTES + 2 * size_of::<Scan>());
    assert_eq!(
        super::super::compact_publisher_scan_bytes(),
        Scan::inline_peak_bytes()
    );
}

#[test]
fn bad_order_length_float_and_writer_failure_burn_scan_without_retry() {
    for fault in 0..4 {
        let mut scan = Scan::new(2, None).unwrap();
        let mut writer = PublicFileWriter::new_computed(if fault == 3 { 8 } else { 16 }).unwrap();
        let valid: Vec<_> = [1f32, 2.].iter().flat_map(|f| f.to_le_bytes()).collect();
        let invalid = f32::NAN.to_le_bytes();
        let (offset, bytes) = match fault {
            0 => (1, valid.as_slice()),
            1 => (0, &valid[..3]),
            2 => (0, invalid.as_slice()),
            _ => (0, valid.as_slice()),
        };
        assert!(scan.append(offset, bytes, &mut writer, None, None).is_err());
        assert!(scan.append(0, &valid, &mut writer, None, None).is_err());
        assert!(scan.finish().is_err());
    }
}
