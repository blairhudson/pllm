use super::*;

fn summary_fields(s: &Summary) -> (i64, i64, [u8; 32], Option<u64>, Option<u128>, Option<u128>) {
    (s.lower, s.upper, s.digest, s.row_l1, s.row_squared_norm, s.row_l1_squared_sum)
}

#[test]
fn frame_digest_shared_scan_single_full_and_split_tail_differential() {
    assert_eq!(CHUNK, 4096);
    for counts in [vec![1], vec![4096], vec![1, 4096, 5]] {
        let elements: usize = counts.iter().sum();
        let values: Vec<i64> = (0..elements).map(|i| [3, -5, 0, -2, 7, 1, 4][i % 7]).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| (*v as f32 / ONE as f32).to_le_bytes()).collect();
        let encoded: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        // Two columns makes the split fixture cross both row and norm-block boundaries.
        let columns = if elements == 4102 { 2 } else { 1 };
        let mut ordinary = Scan::new_typed(elements, Some(columns)).unwrap();
        let mut candidate = Scan::new_frame_digest_typed(elements, Some(columns)).unwrap();
        let mut ow = PublicFileWriter::new_computed((elements * 8) as u64).unwrap();
        let mut cw = PublicFileWriter::new_computed((elements * 8) as u64).unwrap();
        let mut on = source_norms::BlockScan::new(elements / columns, columns, 2).unwrap();
        let mut cn = source_norms::BlockScan::new(elements / columns, columns, 2).unwrap();
        let mut og = vec![i64::MIN; elements];
        let mut cg = og.clone();
        let mut offset = 0;
        for count in counts {
            let frame = &bytes[offset * 4..(offset + count) * 4];
            ordinary.append_typed(offset, frame, &mut ow, Some(&mut og), Some(&mut on)).unwrap();
            candidate.append_frame_digest_typed(offset, frame, &mut cw, Some(&mut cg), Some(&mut cn)).unwrap();
            offset += count;
            let expected: [u8; 32] = Sha256::digest(&encoded[..offset * 8]).into();
            let actual: [u8; 32] = candidate.hash.clone().finalize().into();
            assert_eq!(actual, expected); // excludes unused zero tail of frame buffer
        }
        let ordinary = ordinary.finish_typed().unwrap();
        let candidate = candidate.finish_frame_digest_typed().unwrap();
        assert_eq!(summary_fields(&ordinary), summary_fields(&candidate));
        assert_eq!(og, values);
        assert_eq!(cg, values);
        assert_eq!(on.finish().unwrap(), cn.finish().unwrap());
        let of = ow.finish().unwrap();
        let cf = cw.finish().unwrap();
        assert_eq!(candidate.digest, of.digest());
        assert_eq!(candidate.digest, cf.digest());
        let mut actual = vec![0; encoded.len()];
        cf.read(0, &mut actual).unwrap();
        assert_eq!(actual, encoded);
        of.read(0, &mut actual).unwrap();
        assert_eq!(actual, encoded);
        let l1: Vec<u64> = values.chunks(columns).map(|r| r.iter().map(|v| v.unsigned_abs()).sum()).collect();
        assert_eq!(candidate.row_l1, l1.iter().copied().max());
        assert_eq!(candidate.row_squared_norm, values.chunks(columns)
            .map(|r| r.iter().map(|v| u128::from(v.unsigned_abs()).pow(2)).sum::<u128>()).max());
        assert_eq!(candidate.row_l1_squared_sum, Some(l1.iter().map(|v| u128::from(*v).pow(2)).sum()));
    }
}

#[test]
fn frame_digest_is_encoded_not_raw_signed_zero_and_q18_collision() {
    for (left, right, expected) in [
        (0.0f32, -0.0f32, 0i64),
        (1.25f32 / ONE as f32, 1.75f32 / ONE as f32, 1i64),
    ] {
        let left = left.to_le_bytes();
        let right = right.to_le_bytes();
        assert_ne!(left, right);
        assert_ne!(Sha256::digest(left), Sha256::digest(right));
        let mut outputs = Vec::new();
        for raw in [left, right] {
            for candidate in [false, true] {
                let mut scan = Scan::new_typed(1, Some(1)).unwrap();
                let mut writer = PublicFileWriter::new_computed(8).unwrap();
                let mut gamma = [i64::MIN];
                let mut norms = source_norms::BlockScan::new(1, 1, 1).unwrap();
                if candidate {
                    scan.append_frame_digest_typed(0, &raw, &mut writer, Some(&mut gamma), Some(&mut norms)).unwrap();
                } else {
                    scan.append_typed(0, &raw, &mut writer, Some(&mut gamma), Some(&mut norms)).unwrap();
                }
                let summary = scan.finish_typed().unwrap();
                let snapshot = writer.finish().unwrap();
                let mut encoded = [0; 8];
                snapshot.read(0, &mut encoded).unwrap();
                assert_eq!(encoded, expected.to_le_bytes());
                assert_eq!(gamma, [expected]);
                let digest: [u8; 32] = Sha256::digest(expected.to_le_bytes()).into();
                assert_eq!(summary.digest, digest);
                assert_eq!(summary.digest, snapshot.digest());
                outputs.push((summary_fields(&summary), gamma, norms.finish().unwrap(), encoded));
            }
        }
        for output in &outputs[1..] { assert_eq!(output, &outputs[0]); }
    }
}

#[test]
fn frame_digest_failure_after_nonempty_prefix_is_terminal_without_output() {
    // Nonfinite conversion, borrowed norm, checked row, writer, and finite
    // encoder-range failures. Every case
    // accepts one prior frame, then fails after a nonempty second-frame prefix.
    for fault in 0..5 {
        let mut ordinary = Scan::new_typed(4, Some(1)).unwrap();
        let mut candidate = Scan::new_frame_digest_typed(4, Some(1)).unwrap();
        let capacity = if fault == 3 { 8 } else { 32 };
        let mut ow = PublicFileWriter::new_computed(capacity).unwrap();
        let mut cw = PublicFileWriter::new_computed(capacity).unwrap();
        let mut og = [0; 4]; let mut cg = [0; 4];
        let rows = if fault == 1 { 2 } else { 4 };
        let mut on = source_norms::BlockScan::new(rows, 1, 1).unwrap();
        let mut cn = source_norms::BlockScan::new(rows, 1, 1).unwrap();
        ordinary.append_typed(0, &1f32.to_le_bytes(), &mut ow, Some(&mut og), Some(&mut on)).unwrap();
        candidate.append_frame_digest_typed(0, &1f32.to_le_bytes(), &mut cw, Some(&mut cg), Some(&mut cn)).unwrap();
        let prior: [u8; 32] = Sha256::digest(ONE.to_le_bytes()).into();
        assert_eq!(<[u8; 32]>::from(ordinary.hash.clone().finalize()), prior);
        assert_eq!(<[u8; 32]>::from(candidate.hash.clone().finalize()), prior);
        if fault == 2 {
            ordinary.row_l1_squared_sum = u128::MAX - (2 * ONE as u128).pow(2);
            candidate.row_l1_squared_sum = ordinary.row_l1_squared_sum;
        }
        let bytes: Vec<u8> = [2f32, match fault { 0 => f32::NAN, 4 => f32::MAX, _ => 3f32 }]
            .iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(ordinary.append_typed(1, &bytes, &mut ow, Some(&mut og), Some(&mut on)), Err(Error::Bounds));
        assert_eq!(candidate.append_frame_digest_typed(1, &bytes, &mut cw, Some(&mut cg), Some(&mut cn)), Err(Error::Bounds));
        assert_eq!(og, cg);
        assert_eq!(cg[0..2], [ONE, 2 * ONE]);
        assert_eq!((ordinary.offset, ordinary.retired, ordinary.lower, ordinary.upper,
            ordinary.row_sum, ordinary.row_square_sum, ordinary.row_l1,
            ordinary.row_squared_norm, ordinary.row_l1_squared_sum),
            (candidate.offset, candidate.retired, candidate.lower, candidate.upper,
            candidate.row_sum, candidate.row_square_sum, candidate.row_l1,
            candidate.row_squared_norm, candidate.row_l1_squared_sum));
        assert_eq!(on.finish(), cn.finish());
        assert_eq!(candidate.offset, 1);
        assert!(candidate.retired);
        // Independent byte-prefix oracles: norm/conversion failures exclude
        // the rejected word; checked-row failure occurs after its word hash.
        // The frame hash advances only after the full loop, even if write fails.
        let encoded: Vec<u8> = [ONE, 2 * ONE, 3 * ONE]
            .iter().flat_map(|v| v.to_le_bytes()).collect();
        let ordinary_words = if matches!(fault, 2 | 3) { 3 } else { 2 };
        let ordinary_expected: [u8; 32] = Sha256::digest(&encoded[..ordinary_words * 8]).into();
        let candidate_expected: [u8; 32] = if fault == 3 {
            Sha256::digest(&encoded).into()
        } else { prior };
        assert_eq!(<[u8; 32]>::from(ordinary.hash.clone().finalize()), ordinary_expected);
        assert_eq!(<[u8; 32]>::from(candidate.hash.clone().finalize()), candidate_expected);

        // Retry is otherwise valid: correct offset, all remaining coefficients,
        // fresh full-sized gamma, no failed norm owner, and fresh real writer.
        // Filling/sealing that writer afterward proves retry wrote no bytes
        // and did not retire it. These sentinel snapshots are not failed output.
        let retry: Vec<u8> = [2f32, 3f32, 4f32].iter().flat_map(|v| v.to_le_bytes()).collect();
        for (scan, frame_digest, expected) in [
            (&mut ordinary, false, ordinary_expected),
            (&mut candidate, true, candidate_expected),
        ] {
            let mut writer = PublicFileWriter::new_computed(24).unwrap();
            let mut gamma = [i64::MIN; 4];
            let result = if frame_digest {
                scan.append_frame_digest_typed(1, &retry, &mut writer, Some(&mut gamma), None)
            } else {
                scan.append_typed(1, &retry, &mut writer, Some(&mut gamma), None)
            };
            assert_eq!(result, Err(Error::Bounds));
            assert_eq!(gamma, [i64::MIN; 4]);
            assert_eq!(scan.offset, 1);
            assert!(scan.retired);
            assert_eq!(<[u8; 32]>::from(scan.hash.clone().finalize()), expected);
            let sentinel = [0xa5; 24];
            writer.write_typed(&sentinel).unwrap();
            let snapshot = writer.finish().unwrap();
            let mut actual = [0; 24];
            snapshot.read(0, &mut actual).unwrap();
            assert_eq!(actual, sentinel);
            assert_eq!(snapshot.digest(), <[u8; 32]>::from(Sha256::digest(sentinel)));
        }
        assert!(matches!(candidate.finish_frame_digest_typed(), Err(Error::Bounds)));
        assert!(matches!(ordinary.finish_typed(), Err(Error::Bounds)));
        // Do not finish/publish either provisional writer. Collector cleanup
        // remains mandatory, including successfully written earlier frames.
        drop(ow); drop(cw);
    }
}

#[test]
fn frame_digest_remains_test_only_shared_literal_specialization() {
    let source = include_str!("compact_publisher_scan.rs");
    let body = source.split("macro_rules! emit_scan {").nth(1).unwrap()
        .split("\n    };\n}").next().unwrap();
    let live = body.lines().map(|line| line.split_once("//").map_or(line, |(code, _)| code))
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
    assert!(!live.contains("$encode(raw)?"));
    assert!(!live.contains("scan.$norm_append("));
    assert_eq!(body.matches("writer.write_typed(").count(), 1);
    assert!(body.contains("if !(false $(|| $frame_digest)?) {\n                self.hash.update(word);"));
    let frame_hash = body.find("self.hash.update(&encoded[..bytes.len() * 2]);").unwrap();
    let loop_start = body.find("for (i, raw) in bytes.chunks_exact(4).enumerate()").unwrap();
    let frame_guard = body.find("\n        if false $(|| $frame_digest)? {").unwrap();
    let write = body.find("writer.write_typed(").unwrap();
    assert!(loop_start < frame_guard && frame_guard < frame_hash && frame_hash < write);
    assert_eq!(body.matches("self.hash.update(&encoded[..bytes.len() * 2]);").count(), 1);
    // Census every shared-macro invocation, not merely one matching substring.
    // Whitespace-independent exact arguments pin the sole enabled copy, while
    // its immediately preceding attribute must remain the test-only boundary.
    let enabled: Vec<_> = source.match_indices("emit_scan!(").filter_map(|(start, _)| {
        let invocation = source[start..].split_once(");").unwrap().0;
        let compact = invocation.split_whitespace().collect::<String>();
        compact.contains("frame_digest=").then_some((start, compact))
    }).collect();
    assert_eq!(enabled.len(), 1);
    let (start, invocation) = &enabled[0];
    let expected = stringify! {
        emit_scan!(new_frame_digest_typed, append_frame_digest_typed, finish_frame_digest_typed,
            Error, encode_q18_typed, compact_norm_error_typed, compact_write_error_typed, append,
            Error::Bounds, Error::Bounds, Error::Bounds, Error::Bounds,
            Error::Bounds, Error::Bounds, Error::Bounds, frame_digest = true);
    }.split_whitespace().collect::<String>();
    let expected = expected.strip_suffix(");").unwrap();
    assert_eq!(invocation, expected);
    assert!(source[..*start].split_whitespace().collect::<String>().ends_with("#[cfg(test)]"));
    assert!(source.split_whitespace().collect::<String>().contains(
        "#[cfg(test)]#[path=\"compact_publisher_scan_frame_digest_tests.rs\"]modframe_digest_tests;"));
}
