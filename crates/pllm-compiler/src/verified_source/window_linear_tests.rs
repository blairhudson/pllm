use super::*;
use super::super::{
    tests::independent_binding, verify_selected_source, ExpectedSelectedSource,
    SelectedSourceBytes,
};
use pllm_core::coded_linear::CODED_LINEAR_FIELD;
use pllm_types::{Digest, NamedDigest};
use sha2::{Digest as _, Sha256};

fn declaration(scales: bool, shape: [usize; 2], rows: Vec<usize>, columns: Vec<usize>) -> SelectedSourceTuple {
    SelectedSourceTuple {
        checkpoint: "independent-conformance-premise-not-original-authority".into(),
        immutable_revision: "0123456789abcdef0123456789abcdef01234567".into(),
        tensor: if scales { "projection.scale" } else { "projection.weight" }.into(),
        original_shape: shape,
        output_coordinates: rows,
        inner_coordinates: columns,
        output_input_row_major: true,
        dtype: if scales { SourceDtype::Bf16 } else { SourceDtype::E4m3Fn },
        endian: SourceEndian::Little,
        tensor_offset: if scales { 4096 } else { 128 },
        expected_config: [1; 32],
        expected_semantic_plan: [2; 32],
    }
}

fn owner(tuple: SelectedSourceTuple, bytes: &[u8]) -> VerifiedSelectedSource {
    // Expected digest and offsets independently derived from literal test bytes
    // and original axes, never forged opaque owners or production offset helper.
    let offsets: Vec<_> = tuple.output_coordinates.iter().flat_map(|&row| {
        let tuple = &tuple;
        tuple.inner_coordinates.iter().map(move |&column| {
            tuple.tensor_offset + ((row * tuple.original_shape[1] + column) * tuple.dtype.bytes()) as u64
        })
    }).collect();
    let expected = ExpectedSelectedSource::from_trusted_publisher(NamedDigest {
        id: "fixture.bytes".into(),
        digest: Digest::from_sha256(Sha256::digest(bytes).into()),
    }, tuple.clone(), bytes.len()).unwrap();
    let binding = independent_binding(&expected, bytes);
    let result = verify_selected_source(expected, SelectedSourceBytes {
        artifact_name: "fixture.bytes",
        tuple: &tuple,
        scalar_artifact_offsets: &offsets,
        bytes,
    }).unwrap();
    assert_eq!(result.source_binding(), binding);
    result
}

fn pair(window: SourceWindow, bytes: &[u8], scale: u16) -> (VerifiedSelectedSource, VerifiedSelectedSource) {
    let rows = window.row_start..window.row_start + window.rows;
    let columns = window.column_start..window.column_start + window.columns;
    let scale_rows = window.row_start / 128..=(window.row_start + window.rows - 1) / 128;
    let scale_columns = window.column_start / 128..=(window.column_start + window.columns - 1) / 128;
    let scale_count = scale_rows.clone().count() * scale_columns.clone().count();
    let scale_bytes: Vec<_> = (0..scale_count).flat_map(|_| scale.to_le_bytes()).collect();
    (owner(declaration(false, [256, 256], rows.collect(), columns.collect()), bytes),
        owner(declaration(true, [2, 2], scale_rows.collect(), scale_columns.collect()), &scale_bytes))
}

fn premises() -> (SelectedSourceTuple, SelectedSourceTuple) {
    (declaration(false, [256, 256], vec![0], vec![0]),
        declaration(true, [2, 2], vec![0], vec![0]))
}

// Rational oracle: encoded magnitude in units 1/512; scale is 1/256 or 1.
// Integer division implements ties-even independently of scalar float bridge.
fn oracle(byte: u8, denominator: i64) -> i64 {
    let exponent = (byte >> 3) & 15;
    let fraction = byte & 7;
    let units = if exponent == 0 { i64::from(fraction) }
        else { i64::from(8 + fraction) << (exponent - 1) };
    let quotient = units / denominator;
    let remainder = units % denominator;
    let rounded = quotient + i64::from(remainder * 2 > denominator
        || (remainder * 2 == denominator && quotient % 2 == 1));
    if byte & 128 == 0 { rounded } else { -rounded }
}

#[test]
fn full_matvec_literal_rational_bridge_all_finite_fp8_and_ties() {
    for (scale, denominator) in [(0x3b80, 512), (0x3f80, 2)] {
        let geometry = Block128Geometry::new(256, 256).unwrap();
        let input: Vec<_> = (0..256).map(|column| if column < 128 { 0x3f80 } else { 0x4000 }).collect();
        let mut prepared = [0; 256];
        let input = QuantizedInput::new(geometry, &input, &mut prepared, 768).unwrap();
        let mut fields = [99; 256];
        let mut output = [77; 256];
        let mut bf16 = [66; 256];
        let (weights, scales) = premises();
        let mut session = SelectedLinearSession::new(&input, &mut fields, &mut output, &mut bf16,
            LinearSession::required_work(geometry).unwrap(), weights, scales).unwrap();
        let mut expected = [0; 256];
        for row in 0..256 {
            let mut private_input = [9; 256];
            let mut sums = [9; 1];
            let mut coefficients = [0; 256];
            let window = SourceWindow { row_start: row, rows: 1, column_start: 0, columns: 256 };
            let bytes: Vec<_> = (0..256).map(|column| {
                let byte = (column + row) as u8;
                if byte & 127 == 127 { 0 } else { byte }
            }).collect();
            let sum: i64 = bytes.iter().enumerate().map(|(column, &byte)| {
                oracle(byte, denominator) * if column < 128 { 256 } else { 512 }
            }).sum();
            expected[row] = sum.rem_euclid(i64::from(CODED_LINEAR_FIELD)) as u32;
            let (weights, scales) = pair(window, &bytes, scale);
            session = session.band(&input, row, 1, BandScratch {
                input: &mut private_input, sums: &mut sums, coefficients: &mut coefficients,
            }).unwrap().append(window, weights, scales).unwrap().finish().unwrap();
            assert_eq!(private_input, [0; 256]);
            assert_eq!(sums, [0]);
            assert_eq!(coefficients, [0; 256]);
        }
        let complete = session.finish().unwrap();
        assert_eq!(complete.row_start, 0);
        assert_eq!(complete.field, &expected);
        assert_eq!(complete.bf16.len(), 256);
        drop(complete);
        assert_eq!(fields, [0; 256]);
        drop(input);
        assert_eq!(prepared, [0; 256]);
    }
}

#[test]
fn original_127_128_crossings_require_exact_touched_rectangle() {
    let (weights, scales) = premises();
    let identity = PairIdentity::new(weights, scales).unwrap();
    let window = SourceWindow { row_start: 127, rows: 2, column_start: 127, columns: 2 };
    let (weights, scales) = pair(window, &[0x38; 4], 0x3f80);
    let pair = BytePair { weights, scales, scale_words: ScaleStage([0; 256]) };
    assert!(identity.validate(&pair, window).is_ok());
    for case in 0..8 {
        let (weights, scales) = pair_for_mutation(window, case);
        let pair = BytePair { weights, scales, scale_words: ScaleStage([0; 256]) };
        assert!(identity.validate(&pair, window).is_err(), "case {case}");
    }
}

fn pair_for_mutation(window: SourceWindow, case: usize) -> (VerifiedSelectedSource, VerifiedSelectedSource) {
    let mut weights = declaration(false, [256, 256], vec![127, 128], vec![127, 128]);
    let mut scales = declaration(true, [2, 2], vec![0, 1], vec![0, 1]);
    match case {
        0 => weights.output_coordinates = vec![126, 128],
        1 => weights.inner_coordinates.reverse(),
        2 => scales.original_shape = [4, 4],
        3 => scales.output_coordinates = vec![0],
        4 => { scales.original_shape = [3, 2]; scales.output_coordinates = vec![0, 1, 2]; }
        5 => scales.tensor_offset += 2,
        6 => scales.dtype = SourceDtype::E4m3Fn,
        _ => { scales.expected_semantic_plan[0] ^= 1; weights.expected_semantic_plan[0] ^= 1; }
    }
    let weight_bytes = vec![0x38; window.rows * window.columns];
    let scale_bytes = if scales.dtype == SourceDtype::Bf16 {
        (0..scales.output_coordinates.len() * scales.inner_coordinates.len())
            .flat_map(|_| 0x3f80u16.to_le_bytes()).collect::<Vec<_>>()
    } else { vec![0x38; 4] };
    (owner(weights, &weight_bytes), owner(scales, &scale_bytes))
}

#[test]
fn role_shape_dtype_and_pair_premise_rejections() {
    for case in 0..11 {
        let (mut weights, mut scales) = premises();
        match case {
            0 => weights.original_shape = [0, 256],
            1 => weights.original_shape = [256, 255],
            2 => scales.original_shape = [1, 2],
            3 => weights.dtype = SourceDtype::Bf16,
            4 => scales.dtype = SourceDtype::F32,
            5 => scales.tensor = weights.tensor.clone(),
            6 => scales.checkpoint.push('x'),
            7 => scales.immutable_revision = "f".repeat(40),
            8 => scales.expected_config[0] ^= 1,
            9 => scales.expected_semantic_plan[0] ^= 1,
            _ => scales.endian = SourceEndian::Big,
        }
        assert!(PairIdentity::new(weights, scales).is_err(), "case {case}");
    }
}

#[test]
fn failures_after_success_and_abandonment_clear_private_state_leave_outputs_untouched() {
    // Validation failure, coverage gap/duplicate/reorder, numeric failure,
    // incomplete finish and abandonment all consume the sole session.
    for case in 0..12 {
        let geometry = Block128Geometry::new(256, 256).unwrap();
        let mut prepared = [0; 256];
        let input = QuantizedInput::new(geometry, &[0x3f80; 256], &mut prepared, 768).unwrap();
        let mut fields = [9; 256];
        let mut output = [77; 256];
        let mut bf16 = [66; 256];
        let (weights, scales) = premises();
        let session = SelectedLinearSession::new(&input, &mut fields, &mut output, &mut bf16,
            LinearSession::required_work(geometry).unwrap(), weights, scales).unwrap();
        let mut private_input = [9; 256];
        let mut sums = [9; 1];
        let mut coefficients = [0; 128];
        let first = SourceWindow { row_start: 0, rows: 1, column_start: 0, columns: 128 };
        let (weights, scales) = pair(first, &[0x38; 128], 0x3f80);
        let band = session.band(&input, 0, 1, BandScratch {
            input: &mut private_input, sums: &mut sums, coefficients: &mut coefficients,
        }).unwrap().append(first, weights, scales).unwrap();
        if case == 10 {
            drop(band);
        } else if case == 11 {
            assert!(band.finish().is_err());
        } else {
            let mut window = SourceWindow { column_start: 128, ..first };
            match case {
                0 => window.column_start = 129,
                1 => window.column_start = 0,
                2 => window.column_start = 127,
                _ => {}
            }
            if case == 0 { window.columns = 127; }
            let scale = match case { 4 => 0, 5 => 0x8000, 6 => 0xbf80, 7 => 0x7f7f,
                8 | 9 => 0x5b00, _ => 0x3f80 };
            let byte = if case == 9 { 0xb8 } else { 0x38 };
            let (weights, mut scales) = pair(window, &vec![byte; window.columns], scale);
            if case == 3 {
                let mut changed = scales.expected_tuple().clone();
                changed.expected_config[0] ^= 1;
                scales = owner(changed, &scale.to_le_bytes());
            }
            let result = band.append(window, weights, scales);
            if case == 9 {
                // -2^63 Q8 is allowed; positive endpoint in case 8 rejects.
                let session = result.unwrap().finish().unwrap();
                assert!(session.finish().is_err());
            } else { assert!(result.is_err(), "case {case}"); }
        }
        assert_eq!(private_input, [0; 256]);
        assert_eq!(sums, [0]);
        assert_eq!(coefficients, [0; 128]);
        assert_eq!(fields, [0; 256]);
        assert_eq!(output, [77; 256]);
        assert_eq!(bf16, [66; 256]);
        // Prepared owner still lives; no premature erasure claim.
        drop(input);
        assert_eq!(prepared, [0; 256]);
    }
}

std::thread_local! {
    // Copied scalar snapshot only: no source owner, callback or retained root.
    static DROPPED_SCALE_WORDS: std::cell::Cell<Option<[u16; 256]>> = const {
        std::cell::Cell::new(None)
    };
    static PANIC_AFTER_SCALE_DECODE: std::cell::Cell<bool> = const {
        std::cell::Cell::new(false)
    };
}

pub(super) fn maybe_panic_after_scale_decode() {
    PANIC_AFTER_SCALE_DECODE.with(|flag| {
        if flag.replace(false) { panic!("injected conditional append unwind"); }
    });
}

pub(super) fn observe_scale_drop(words: [u16; 256]) {
    DROPPED_SCALE_WORDS.with(|snapshot| snapshot.set(Some(words)));
}

#[test]
fn bounded_scale_stage_actual_drop_cleanup() {
    let window = SourceWindow { row_start: 0, rows: 1, column_start: 0, columns: 1 };
    let (weights, scales) = pair(window, &[0x38], 0x3f80);
    let pair = BytePair { weights, scales, scale_words: ScaleStage([0x3f80; 256]) };
    assert_eq!(std::mem::size_of_val(&pair.scale_words), 512);
    assert_eq!(pair.scale_words.0, [0x3f80; 256]);
    assert_eq!(pair.weights.bytes(), &[0x38]);
    assert_eq!(pair.scales.bytes(), &[0x80, 0x3f]);
    DROPPED_SCALE_WORDS.with(|snapshot| snapshot.set(None));
    drop(pair);
    // Actual destructor copies scalar values AFTER its wipe. Removing either
    // the Drop observation or its zeroize call makes this assertion fail.
    // No access after deallocation or physical-secure-erasure claim.
    assert_eq!(DROPPED_SCALE_WORDS.with(|snapshot| snapshot.take()), Some([0; 256]));
}

#[test]
fn full_matvec_crosses_both_original_axes_without_local_retiling() {
    let geometry = Block128Geometry::new(256, 256).unwrap();
    let mut input_words = [0; 256];
    input_words[127] = 0x3f80;
    input_words[128] = 0x3f80;
    let mut prepared = [0; 256];
    let input = QuantizedInput::new(geometry, &input_words, &mut prepared, 768).unwrap();
    let mut fields = [9; 256];
    let mut output = [77; 256];
    let mut bf16 = [66; 256];
    let (weights, scales) = premises();
    let mut session = SelectedLinearSession::new(&input, &mut fields, &mut output, &mut bf16,
        LinearSession::required_work(geometry).unwrap(), weights, scales).unwrap();
    for (row_start, rows) in [(0, 127), (127, 2), (129, 127)] {
        let mut private_input = [9; 256];
        let mut sums = [9; 127];
        let mut coefficients = [0; 256];
        let mut band = session.band(&input, row_start, rows, BandScratch {
            input: &mut private_input, sums: &mut sums, coefficients: &mut coefficients,
        }).unwrap();
        let widths = if rows == 2 { vec![127, 2, 127] } else { vec![2; 128] };
        let mut column_start = 0;
        for columns in widths {
            let window = SourceWindow { row_start, rows, column_start, columns };
            let (weights, _) = pair(window, &vec![0x38; rows * columns], 0x3f80);
            let scale_rows: Vec<_> = (row_start / 128..=(row_start + rows - 1) / 128).collect();
            let scale_columns: Vec<_> = (column_start / 128..=(column_start + columns - 1) / 128).collect();
            let literal_scales = [0x3f80u16, 0x4000, 0x4040, 0x4080];
            let mut bytes = Vec::new();
            for &row in &scale_rows {
                for &column in &scale_columns {
                    bytes.extend_from_slice(&literal_scales[row * 2 + column].to_le_bytes());
                }
            }
            let scales = owner(declaration(true, [2, 2], scale_rows, scale_columns), &bytes);
            band = band.append(window, weights, scales).unwrap();
            column_start += columns;
        }
        session = band.finish().unwrap();
        assert!(private_input.iter().all(|&word| word == 0));
        assert!(sums[..rows].iter().all(|&word| word == 0));
        assert!(coefficients.iter().all(|&word| word == 0));
    }
    let complete = session.finish().unwrap();
    for row in 0..256 {
        assert_eq!(complete.field[row], if row < 128 { 3 * 65536 } else { 7 * 65536 });
        assert_eq!(complete.bf16[row], if row < 128 { 0x4040 } else { 0x40e0 });
    }
}

#[test]
fn frozen_pair_rejects_retiling_and_joint_identity_redeclaration() {
    let (weights, scales) = premises();
    let identity = PairIdentity::new(weights, scales).unwrap();
    let window = SourceWindow { row_start: 128, rows: 1, column_start: 128, columns: 1 };
    for case in 0..8 {
        let mut weight = declaration(false, [256, 256], vec![128], vec![128]);
        let mut scale = declaration(true, [2, 2], vec![1], vec![1]);
        match case {
            0 => { scale.output_coordinates = vec![0]; scale.inner_coordinates = vec![0]; }
            1 => { weight.checkpoint.push('x'); scale.checkpoint.push('x'); }
            2 => { weight.immutable_revision = "f".repeat(40); scale.immutable_revision = "f".repeat(40); }
            3 => { weight.expected_config = [3; 32]; scale.expected_config = [3; 32]; }
            4 => { weight.expected_semantic_plan = [3; 32]; scale.expected_semantic_plan = [3; 32]; }
            5 => weight.tensor.push('x'),
            6 => scale.tensor.push('x'),
            _ => weight.tensor_offset += 1,
        }
        let pair = BytePair {
            weights: owner(weight, &[0x38]),
            scales: owner(scale, &[0x80, 0x3f]),
            scale_words: ScaleStage([0; 256]),
        };
        assert!(identity.validate(&pair, window).is_err(), "case {case}");
    }
}

#[test]
fn nonfinite_scale_bytes_cannot_become_verified_owners() {
    let tuple = declaration(true, [2, 2], vec![0], vec![0]);
    for word in [0x7f80u16, 0xff80, 0x7fc0, 0xffc0] {
        let bytes = word.to_le_bytes();
        let expected = ExpectedSelectedSource::from_trusted_publisher(NamedDigest {
            id: "fixture.bytes".into(),
            digest: Digest::from_sha256(Sha256::digest(bytes).into()),
        }, tuple.clone(), 2).unwrap();
        assert!(verify_selected_source(expected, SelectedSourceBytes {
            artifact_name: "fixture.bytes", tuple: &tuple,
            scalar_artifact_offsets: &[4096], bytes: &bytes,
        }).is_err());
    }
}

#[test]
fn fresh_constructor_signature_and_lifecycle_cannot_adopt_raw_progress() {
    // This checks the actual callable signature, not a privacy-induced failing
    // doctest. A constructor accepting LinearSession cannot satisfy this type.
    fn check_signature<'s, 'a>() {
        let _constructor: fn(
            &'s QuantizedInput<'s>,
            &'a mut [u32],
            &'a mut [u32],
            &'a mut [u16],
            usize,
            SelectedSourceTuple,
            SelectedSourceTuple,
        ) -> Result<SelectedLinearSession<'s, 'a>, SourceError> = SelectedLinearSession::new;
    }
    check_signature();
    let geometry = Block128Geometry::new(256, 256).unwrap();
    let mut prepared = [0; 256];
    let input = QuantizedInput::new(geometry, &[0x3f80; 256], &mut prepared, 768).unwrap();
    let mut fields = [9; 256];
    let mut output = [77; 256];
    let mut bf16 = [66; 256];
    let (weights, scales) = premises();
    let session = SelectedLinearSession::new(
        &input, &mut fields, &mut output, &mut bf16,
        LinearSession::required_work(geometry).unwrap(), weights, scales,
    ).unwrap();
    assert!(session.finish().is_err());
    assert_eq!(fields, [0; 256]);
    assert_eq!(output, [77; 256]);
    assert_eq!(bf16, [66; 256]);
    drop(input);
    assert_eq!(prepared, [0; 256]);
}

#[test]
fn scale_rectangle_missing_reversed_and_extra_columns_without_identity_masking() {
    let (weights, scales) = premises();
    let identity = PairIdentity::new(weights, scales).unwrap();
    for case in 0..4 {
        let window = SourceWindow {
            row_start: 0, rows: 1,
            column_start: if case == 3 { 128 } else { 127 },
            columns: if case == 3 { 1 } else { 2 },
        };
        let columns = match case {
            0 => vec![0],
            1 => vec![1],
            2 => vec![1, 0],
            _ => vec![0, 1],
        };
        let scale_bytes: Vec<_> = (0..columns.len())
            .flat_map(|_| 0x3f80u16.to_le_bytes()).collect();
        let pair = BytePair {
            weights: owner(declaration(false, [256, 256], vec![0],
                (window.column_start..window.column_start + window.columns).collect()),
                &vec![0x38; window.columns]),
            // Generic verification permits distinct coordinates in caller's
            // declared order, including reversed order. These are genuine
            // verified owners; no token is forged to reach rectangle checking.
            scales: owner(declaration(true, [2, 2], vec![0], columns), &scale_bytes),
            scale_words: ScaleStage([0; 256]),
        };
        assert!(same_identity(pair.weights.expected_tuple(), &identity.weights));
        assert!(same_identity(pair.scales.expected_tuple(), &identity.scales));
        assert_eq!(identity.validate(&pair, window), Err("source scale window mismatch"),
            "case {case}");
    }
}

fn checked_identity(tuple: &SelectedSourceTuple) -> LinearIdentityRef<'_> {
    LinearIdentityRef::new(&tuple.checkpoint, &tuple.immutable_revision, &tuple.tensor,
        tuple.original_shape, tuple.output_input_row_major, tuple.dtype, tuple.endian,
        tuple.tensor_offset, tuple.expected_config, tuple.expected_semantic_plan).unwrap()
}

fn contiguous(start: usize, count: usize) -> Coordinates<'static> {
    Coordinates::Contiguous { start, count }
}

#[test]
fn conditional_owned_borrowed_explicit_contiguous_full_matvec_parity() {
    let mut reference = None;
    for mode in 0..3 {
        let geometry = Block128Geometry::new(256, 256).unwrap();
        let mut prepared = [0; 256];
        let input = QuantizedInput::new(geometry, &[0x3f80; 256], &mut prepared, 768).unwrap();
        let mut fields = [9; 256];
        let mut output = [77; 256];
        let mut bf16 = [66; 256];
        let (weights, scales) = premises();
        let weight_identity = checked_identity(&weights);
        let scale_identity = checked_identity(&scales);
        let work = LinearSession::required_work(geometry).unwrap();
        // Coerce the owned static premise to the shorter shared test lifetime.
        let mut session = if mode == 0 {
            SelectedLinearSession::new(&input, &mut fields, &mut output, &mut bf16,
                work, weights.clone(), scales.clone()).unwrap()
        } else {
            ConditionalLinearSession::new_borrowed(&input, &mut fields, &mut output, &mut bf16,
                work, weight_identity, scale_identity).unwrap()
        };
        for row in 0..256 {
            let mut private_input = [9; 256];
            let mut sums = [9; 1];
            let mut coefficients = [0; 256];
            let window = SourceWindow { row_start: row, rows: 1, column_start: 0, columns: 256 };
            let bytes: Vec<_> = (0..256).map(|column| if column < 128 { 0x38 } else { 0x40 }).collect();
            let scale_bytes = [0x80, 0x3f, 0x00, 0x40];
            let band = session.band(&input, row, 1, BandScratch {
                input: &mut private_input, sums: &mut sums, coefficients: &mut coefficients,
            }).unwrap();
            session = if mode == 0 {
                let weight = owner(declaration(false, [256, 256], vec![row], (0..256).collect()), &bytes);
                let scale = owner(declaration(true, [2, 2], vec![row / 128], vec![0, 1]), &scale_bytes);
                band.append(window, weight, scale).unwrap().finish().unwrap()
            } else {
                let rows = [row];
                let columns: Vec<_> = (0..256).collect();
                let scale_rows = [row / 128];
                let scale_columns = [0, 1];
                let (wr, wc, sr, sc) = if mode == 1 {
                    (Coordinates::Explicit(&rows), Coordinates::Explicit(&columns),
                        Coordinates::Explicit(&scale_rows), Coordinates::Explicit(&scale_columns))
                } else {
                    (contiguous(row, 1), contiguous(0, 256), contiguous(row / 128, 1), contiguous(0, 2))
                };
                let weight = LinearWindowRef::new(weight_identity, wr, wc, &bytes).unwrap();
                let scale = LinearWindowRef::new(scale_identity, sr, sc, &scale_bytes).unwrap();
                DROPPED_SCALE_WORDS.with(|snapshot| snapshot.set(None));
                let session = band.append_borrowed(window, weight, scale).unwrap().finish().unwrap();
                assert_eq!(DROPPED_SCALE_WORDS.with(|snapshot| snapshot.take()), Some([0; 256]));
                session
            };
            assert_eq!(private_input, [0; 256]);
            assert_eq!(sums, [0]);
            assert_eq!(coefficients, [0; 256]);
        }
        let completed = session.finish().unwrap();
        assert_eq!(completed.field, &[640 * 65536; 256]);
        let values = (completed.field.to_vec(), completed.bf16.to_vec());
        if let Some(expected) = &reference { assert_eq!(&values, expected); }
        else { reference = Some(values); }
    }
}

#[test]
fn conditional_metadata_shape_extent_offset_bounds() {
    let (tuple, _) = premises();
    let base = checked_identity(&tuple);
    for case in 0..16 {
        let mut value = base;
        let oversized = "x".repeat(1025);
        match case {
            0 => value.checkpoint = "",
            1 => value.tensor = "",
            2 => value.checkpoint = &oversized,
            3 => value.tensor = &oversized,
            4 => value.immutable_revision = &oversized,
            5 => value.immutable_revision = "0123",
            6 => value.immutable_revision = "gggggggggggggggggggggggggggggggggggggggg",
            7 => value.output_input_row_major = false,
            8 => value.endian = SourceEndian::Big,
            9 => { value.dtype = SourceDtype::Bf16; value.tensor_offset = 1; }
            10 => value.original_shape = [0, 256],
            11 => value.original_shape = [256, 0],
            12 => value.original_shape = [usize::MAX, 2],
            13 => { value.original_shape = [usize::MAX / 2, 1]; value.dtype = SourceDtype::F32; value.tensor_offset = 0; }
            14 => value.tensor_offset = u64::MAX,
            _ => value.immutable_revision = "éééééééééééééééééééé",
        }
        assert!(LinearIdentityRef::new(value.checkpoint, value.immutable_revision, value.tensor,
            value.original_shape, value.output_input_row_major, value.dtype, value.endian,
            value.tensor_offset, value.expected_config, value.expected_semantic_plan).is_err(), "case {case}");
    }
    let name = "x".repeat(1024);
    for revision in ["A".repeat(40), "f".repeat(64)] {
        assert!(LinearIdentityRef::new(&name, &revision, &name, [1, 1], true,
            SourceDtype::F32, SourceEndian::Little, 4, [0; 32], [0; 32]).is_ok());
    }
}

#[test]
fn conditional_coordinate_caps_overflow_duplicates_and_order() {
    let (tuple, _) = premises();
    let identity = checked_identity(&tuple);
    let duplicates = [0, 0];
    let outside = [256];
    let many = [0; 257];
    for coords in [Coordinates::Explicit(&[]), Coordinates::Explicit(&duplicates),
        Coordinates::Explicit(&outside), Coordinates::Explicit(&many), contiguous(0, 0),
        contiguous(0, 257), contiguous(256, 1), contiguous(usize::MAX, 2)]
    {
        assert!(LinearWindowRef::new(identity, coords, contiguous(0, 1), &[0; 257]).is_err());
        assert!(LinearWindowRef::new(identity, contiguous(0, 1), coords, &[0; 257]).is_err());
    }
    assert!(LinearWindowRef::new(identity, contiguous(0, 16), contiguous(0, 17), &[0; 272]).is_err());
    assert!(LinearWindowRef::new(identity, contiguous(0, 16), contiguous(0, 16), &[0; 256]).is_ok());
    let reversed = [128, 127];
    let weight = LinearWindowRef::new(identity, Coordinates::Explicit(&reversed), contiguous(127, 2), &[0x38; 4]).unwrap();
    let (_, scale_tuple) = premises();
    let scale_identity = checked_identity(&scale_tuple);
    let scale = LinearWindowRef::new(scale_identity, contiguous(0, 2), contiguous(0, 2), &[0x80, 0x3f, 0x80, 0x3f, 0x80, 0x3f, 0x80, 0x3f]).unwrap();
    assert_eq!(validate_views(identity, scale_identity, weight, scale,
        SourceWindow { row_start: 127, rows: 2, column_start: 127, columns: 2 }), Err("source weight window mismatch"));
}

#[test]
fn conditional_exact_payload_lengths_for_all_existing_dtypes() {
    let (tuple, _) = premises();
    for dtype in [SourceDtype::E4m3Fn, SourceDtype::Bf16, SourceDtype::F32] {
        let mut identity = checked_identity(&tuple);
        identity.dtype = dtype;
        let length = 4 * dtype.bytes();
        for actual in [0, length - 1, length, length + 1] {
            let bytes = vec![0; actual];
            assert_eq!(LinearWindowRef::new(identity, contiguous(0, 2), contiguous(0, 2), &bytes).is_ok(), actual == length);
        }
    }
}

#[test]
fn conditional_original_axis_crossing_exact_scale_rectangle() {
    let (weight_tuple, scale_tuple) = premises();
    let wi = checked_identity(&weight_tuple);
    let si = checked_identity(&scale_tuple);
    for (start, count) in [(127, 2), (128, 1)] {
        let weight_bytes = vec![0x38; count * count];
        let weight = LinearWindowRef::new(wi, contiguous(start, count), contiguous(start, count), &weight_bytes).unwrap();
        for case in 0..5 {
            let expected = if start == 127 { vec![0, 1] } else { vec![1] };
            let mut rows = expected.clone();
            let mut columns = expected;
            match case {
                1 => { rows = vec![0]; columns = vec![0]; }
                2 => { rows.reverse(); columns.reverse(); }
                3 => { rows = vec![0, 1]; columns = vec![0]; }
                4 => { rows = vec![0, 1]; columns = vec![0, 1]; }
                _ => {}
            }
            let bytes: Vec<_> = (0..rows.len() * columns.len()).flat_map(|_| 0x3f80u16.to_le_bytes()).collect();
            let scale = LinearWindowRef::new(si, Coordinates::Explicit(&rows), Coordinates::Explicit(&columns), &bytes).unwrap();
            let valid = rows == (start / 128..=(start + count - 1) / 128).collect::<Vec<_>>()
                && columns == rows;
            assert_eq!(validate_views(wi, si, weight, scale, SourceWindow {
                row_start: start, rows: count, column_start: start, columns: count,
            }).is_ok(), valid, "start {start} case {case}");
        }
    }
}

#[test]
fn conditional_identity_config_semantic_and_scale_role_mismatch() {
    let (weight_tuple, scale_tuple) = premises();
    let wi = checked_identity(&weight_tuple);
    let si = checked_identity(&scale_tuple);
    let window = SourceWindow { row_start: 0, rows: 1, column_start: 0, columns: 1 };
    for role in 0..2 {
        for case in 0..8 {
            let mut changed = if role == 0 { wi } else { si };
            match case {
                0 => changed.checkpoint = "different",
                1 => changed.immutable_revision = "ffffffffffffffffffffffffffffffffffffffff",
                2 => changed.tensor = "different.tensor",
                3 => changed.original_shape[0] *= 2,
                4 => changed.tensor_offset += changed.dtype.bytes() as u64,
                5 => changed.expected_config[0] ^= 1,
                6 => changed.expected_semantic_plan[0] ^= 1,
                _ => changed.dtype = SourceDtype::F32,
            }
            let (weight, scale) = if role == 0 { (changed, si) } else { (wi, changed) };
            let wb = vec![0; weight.dtype.bytes()];
            let sb = vec![0; scale.dtype.bytes()];
            let weight = LinearWindowRef::new(weight, contiguous(0, 1), contiguous(0, 1), &wb).unwrap();
            let scale = LinearWindowRef::new(scale, contiguous(0, 1), contiguous(0, 1), &sb).unwrap();
            assert_eq!(validate_views(wi, si, weight, scale, window), Err("source weight window mismatch"));
        }
    }
    for case in 0..9 {
        let mut weight = wi;
        let mut scale = si;
        match case {
            0 => weight.dtype = SourceDtype::Bf16,
            1 => scale.dtype = SourceDtype::F32,
            2 => scale.tensor = weight.tensor,
            3 => scale.original_shape = [1, 2],
            4 => scale.checkpoint = "different",
            5 => scale.immutable_revision = "ffffffffffffffffffffffffffffffffffffffff",
            6 => scale.expected_config[0] ^= 1,
            7 => scale.expected_semantic_plan[0] ^= 1,
            _ => weight.original_shape = [256, 255],
        }
        assert!(pair_geometry(weight, scale).is_err(), "case {case}");
    }
}

#[test]
fn conditional_fresh_borrowed_signature_incomplete_and_first_band_geometry() {
    fn check_signature<'s, 'a, 'i>() {
        let _constructor: fn(&'s QuantizedInput<'s>, &'a mut [u32], &'a mut [u32],
            &'a mut [u16], usize, LinearIdentityRef<'i>, LinearIdentityRef<'i>)
            -> Result<ConditionalLinearSession<'s, 'a, 'i>, SourceError>
            = ConditionalLinearSession::new_borrowed;
    }
    check_signature();
    for case in 0..3 {
        let geometry = Block128Geometry::new(256, 256).unwrap();
        let mut prepared = [0; 256];
        let input = QuantizedInput::new(geometry, &[0x3f80; 256], &mut prepared, 768).unwrap();
        let mut fields = [9; 256];
        let mut output = [77; 256];
        let mut bf16 = [66; 256];
        let (mut wt, mut st) = premises();
        if case == 2 { wt.original_shape = [128, 256]; st.original_shape = [1, 2]; }
        let session = ConditionalLinearSession::new_borrowed(&input, &mut fields, &mut output, &mut bf16,
            LinearSession::required_work(geometry).unwrap(), checked_identity(&wt), checked_identity(&st)).unwrap();
        if case == 0 { assert!(session.finish().is_err()); }
        else {
            let mut private_input = [9; 256];
            let mut sums = [9; 1];
            let mut coefficients = [0; 256];
            let band = session.band(&input, 0, 1, BandScratch {
                input: &mut private_input, sums: &mut sums, coefficients: &mut coefficients,
            });
            if case == 2 { assert!(band.is_err()); }
            else {
                let wi = checked_identity(&wt);
                let si = checked_identity(&st);
                let window = SourceWindow { row_start: 0, rows: 1, column_start: 0, columns: 128 };
                let weight = LinearWindowRef::new(wi, contiguous(0, 1), contiguous(0, 128), &[0x38; 128]).unwrap();
                let scale = LinearWindowRef::new(si, contiguous(0, 1), contiguous(0, 1), &[0x80, 0x3f]).unwrap();
                assert!(band.unwrap().append_borrowed(window, weight, scale).unwrap().finish().is_err());
            }
        }
        assert_eq!(fields, [0; 256]);
        assert_eq!(output, [77; 256]);
        assert_eq!(bf16, [66; 256]);
    }
}

#[test]
fn conditional_consuming_rejection_precedence_and_borrowed_stage_drop() {
    for case in 0..6 {
        let geometry = Block128Geometry::new(256, 256).unwrap();
        let mut prepared = [0; 256];
        let input = QuantizedInput::new(geometry, &[0x3f80; 256], &mut prepared, 768).unwrap();
        let mut fields = [9; 256];
        let mut output = [77; 256];
        let mut bf16 = [66; 256];
        let (wt, st) = premises();
        let wi = checked_identity(&wt);
        let si = checked_identity(&st);
        let session = ConditionalLinearSession::new_borrowed(&input, &mut fields, &mut output, &mut bf16,
            LinearSession::required_work(geometry).unwrap(), wi, si).unwrap();
        let mut private_input = [9; 256];
        let mut sums = [9; 1];
        let mut coefficients = [0; 256];
        let band = session.band(&input, 0, 1, BandScratch {
            input: &mut private_input, sums: &mut sums, coefficients: &mut coefficients,
        }).unwrap();
        let band = if case == 5 {
            let first = SourceWindow { row_start: 0, rows: 1, column_start: 0, columns: 128 };
            let weight = LinearWindowRef::new(wi, contiguous(0, 1), contiguous(0, 128), &[0x38; 128]).unwrap();
            let scale = LinearWindowRef::new(si, contiguous(0, 1), contiguous(0, 1), &[0x80, 0x3f]).unwrap();
            band.append_borrowed(first, weight, scale).unwrap()
        } else { band };
        let weight = LinearWindowRef::new(wi, contiguous(0, 1), contiguous(0, 256), &[0x38; 256]).unwrap();
        // Dirty first decoded word, invalid second scale: failure cleanup must
        // erase actual nonzero borrowed-route staging, not only an empty stage.
        let sb = if case == 3 { [0x80, 0x3f, 0, 0] } else { [0x80, 0x3f, 0x80, 0x3f] };
        let columns = if case == 4 { Coordinates::Explicit(&[1, 0]) } else { contiguous(0, 2) };
        let scale = LinearWindowRef::new(si, contiguous(0, 1), columns, &sb).unwrap();
        let mut window = SourceWindow { row_start: 0, rows: 1, column_start: 0, columns: 256 };
        match case {
            0 => { window.row_start = usize::MAX; window.rows = 2; }
            1 => { window.column_start = usize::MAX; window.columns = 2; }
            2 => window.rows = 0,
            _ => {}
        }
        DROPPED_SCALE_WORDS.with(|snapshot| snapshot.set(None));
        let error = band.append_borrowed(window, weight, scale).err().unwrap();
        assert_eq!(error, match case {
            0 | 1 => "source window overflow",
            2 => "source weight window mismatch",
            3 | 5 => "source linear append rejected",
            _ => "source scale window mismatch",
        });
        assert_eq!(DROPPED_SCALE_WORDS.with(|snapshot| snapshot.take()), Some([0; 256]));
        assert_eq!(private_input, [0; 256]);
        assert_eq!(sums, [0]);
        assert_eq!(coefficients, [0; 256]);
        assert_eq!(fields, [0; 256]);
        assert_eq!(output, [77; 256]);
        assert_eq!(bf16, [66; 256]);
        drop(input);
        assert_eq!(prepared, [0; 256]);
    }
}

#[test]
fn conditional_actual_stage_drop_wipes_borrowed_and_owned_injected_unwind() {
    for borrowed in [false, true] {
        let geometry = Block128Geometry::new(256, 256).unwrap();
        let mut prepared = [0; 256];
        let input = QuantizedInput::new(geometry, &[0x3f80; 256], &mut prepared, 768).unwrap();
        let mut fields = [9; 256];
        let mut output = [77; 256];
        let mut bf16 = [66; 256];
        let mut private_input = [9; 256];
        let mut sums = [9; 1];
        let mut coefficients = [0; 256];
        DROPPED_SCALE_WORDS.with(|snapshot| snapshot.set(None));
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (wt, st) = premises();
            let wi = checked_identity(&wt);
            let si = checked_identity(&st);
            let session = ConditionalLinearSession::new_borrowed(&input, &mut fields, &mut output, &mut bf16,
                LinearSession::required_work(geometry).unwrap(), wi, si).unwrap();
            let band = session.band(&input, 0, 1, BandScratch {
                input: &mut private_input, sums: &mut sums, coefficients: &mut coefficients,
            }).unwrap();
            let window = SourceWindow { row_start: 0, rows: 1, column_start: 0, columns: 256 };
            if borrowed {
                let weight = LinearWindowRef::new(wi, contiguous(0, 1), contiguous(0, 256), &[0x38; 256]).unwrap();
                let scale = LinearWindowRef::new(si, contiguous(0, 1), contiguous(0, 2), &[0x80, 0x3f, 0x80, 0x3f]).unwrap();
                PANIC_AFTER_SCALE_DECODE.with(|flag| flag.set(true));
                drop(band.append_borrowed(window, weight, scale));
            } else {
                let (weight, scale) = pair(window, &[0x38; 256], 0x3f80);
                PANIC_AFTER_SCALE_DECODE.with(|flag| flag.set(true));
                drop(band.append(window, weight, scale));
            }
        }));
        assert!(unwind.is_err());
        assert!(!PANIC_AFTER_SCALE_DECODE.with(|flag| flag.get()));
        assert_eq!(DROPPED_SCALE_WORDS.with(|snapshot| snapshot.take()), Some([0; 256]));
        assert_eq!(private_input, [0; 256]);
        assert_eq!(sums, [0]);
        assert_eq!(coefficients, [0; 256]);
        assert_eq!(fields, [0; 256]);
        assert_eq!(output, [77; 256]);
        assert_eq!(bf16, [66; 256]);
    }
}

#[test]
fn conditional_borrowed_metadata_coordinates_payload_pointer_identity() {
    let (tuple, _) = premises();
    let identity = checked_identity(&tuple);
    assert_eq!(identity.checkpoint.as_ptr(), tuple.checkpoint.as_ptr());
    assert_eq!(identity.immutable_revision.as_ptr(), tuple.immutable_revision.as_ptr());
    assert_eq!(identity.tensor.as_ptr(), tuple.tensor.as_ptr());
    let rows = [1, 0];
    let columns = [3, 2];
    let bytes = [0x38; 4];
    let view = LinearWindowRef::new(identity, Coordinates::Explicit(&rows), Coordinates::Explicit(&columns), &bytes).unwrap();
    assert_eq!(view.bytes.as_ptr(), bytes.as_ptr());
    match view.output { Coordinates::Explicit(v) => assert_eq!(v.as_ptr(), rows.as_ptr()), _ => panic!("copied coordinates") }
    match view.inner { Coordinates::Explicit(v) => assert_eq!(v.as_ptr(), columns.as_ptr()), _ => panic!("copied coordinates") }
    let owned = owner(declaration(false, [256, 256], vec![1, 0], vec![3, 2]), &bytes);
    let internal = LinearWindowRef::from_owned(&owned);
    assert_eq!(internal.bytes.as_ptr(), owned.bytes().as_ptr());
    assert_eq!(internal.identity.tensor.as_ptr(), owned.expected_tuple().tensor.as_ptr());
    assert_eq!(std::mem::size_of::<ScaleStage>(), 512);
}

// Independent integer/rational BF16 oracle. No production converters or core
// expected values. Q8 range is signed i64, not a 40-bit profile restriction.
fn bf16_rational_q8(word: u16) -> Option<i64> {
    let exponent = (word >> 7) & 255;
    if exponent == 255 { return None; }
    let fraction = i128::from(word & 127);
    let (significand, power) = if exponent == 0 { (fraction, -125) }
        else { (128 + fraction, i32::from(exponent) - 126) };
    let magnitude = if power >= 0 {
        // Anything beyond this bound is outside signed i64 even before shift.
        if power > 63 { return None; }
        significand << power
    } else if -power >= 128 { 0 }
    else {
        let divisor = 1i128 << -power;
        let quotient = significand / divisor;
        let remainder = significand % divisor;
        quotient + i128::from(remainder > divisor / 2
            || (remainder == divisor / 2 && quotient & 1 != 0))
    };
    i64::try_from(if word & 0x8000 == 0 { magnitude } else { -magnitude }).ok()
}

const BF16_ORACLE_P: i128 = 2_013_265_921;

fn bf16_oracle_product_sum(words: &[u16], input: &[u16]) -> u32 {
    assert_eq!(words.len(), input.len());
    words.iter().zip(input).fold(0i128, |sum, (&weight, &value)| {
        // Reduce BEFORE multiplication: both operands < p, product < p^2.
        let weight = i128::from(bf16_rational_q8(weight).unwrap()).rem_euclid(BF16_ORACLE_P);
        let value = i128::from(bf16_rational_q8(value).unwrap()).rem_euclid(BF16_ORACLE_P);
        (sum + weight * value).rem_euclid(BF16_ORACLE_P)
    }) as u32
}

// Direct rational centered-residue / 65536 -> nearest-even BF16. Integer
// precision selection avoids the FP32 intermediate and its double rounding.
fn bf16_oracle_reply(field: u32) -> u16 {
    assert!(i128::from(field) < BF16_ORACLE_P);
    let centered = if i128::from(field) > BF16_ORACLE_P / 2 {
        i128::from(field) - BF16_ORACLE_P
    } else { i128::from(field) };
    if centered == 0 { return 0; }
    let sign = if centered < 0 { 0x8000 } else { 0 };
    let numerator = centered.unsigned_abs();
    let top = 127 - numerator.leading_zeros();
    let mut exponent = top as i32 - 16 + 127;
    let mut mantissa = if top <= 7 { numerator << (7 - top) } else {
        let shift = top - 7;
        let divisor = 1u128 << shift;
        let quotient = numerator / divisor;
        let remainder = numerator % divisor;
        quotient + u128::from(remainder * 2 > divisor
            || (remainder * 2 == divisor && quotient & 1 != 0))
    };
    if mantissa == 256 { mantissa = 128; exponent += 1; }
    sign | ((exponent as u16) << 7) | (mantissa as u16 - 128)
}

fn bf16_premise() -> SelectedSourceTuple {
    let mut tuple = declaration(false, [128, 128], vec![0], vec![0]);
    tuple.dtype = SourceDtype::Bf16;
    tuple
}

std::thread_local! {
    static STAGE_WAS_DIRTY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(super) fn observe_stage_before_wipe(words: &[u16; 256]) {
    STAGE_WAS_DIRTY.with(|snapshot| snapshot.set(Some(words.iter().any(|&word| word != 0))));
}

fn reset_bf16_stage_observation() {
    STAGE_WAS_DIRTY.with(|snapshot| snapshot.set(None));
    DROPPED_SCALE_WORDS.with(|snapshot| snapshot.set(None));
}

fn assert_dirty_stage_wiped() {
    assert_eq!(STAGE_WAS_DIRTY.with(|snapshot| snapshot.take()), Some(true));
    assert_eq!(DROPPED_SCALE_WORDS.with(|snapshot| snapshot.take()), Some([0; 256]));
}

#[test]
fn bf16_independent_oracle_literals_endpoints_subnormals_and_rounding_traps() {
    for (word, expected) in [(0, Some(0)), (0x8000, Some(0)), (1, Some(0)),
        (0x807f, Some(0)), (0x3b00, Some(0)), (0x3b01, Some(1)),
        (0xbb01, Some(-1)), (0x3bc0, Some(2)), (0x3c20, Some(2)),
        (0xdb00, Some(i64::MIN)), (0x5b00, None), (0x7f80, None),
        (0xff80, None), (0x7fc1, None), (0xffc1, None)]
    { assert_eq!(bf16_rational_q8(word), expected, "word {word:04x}"); }
    assert_eq!(BF16_ORACLE_P, i128::from(CODED_LINEAR_FIELD));
    // Adjacent integers around exact BF16 midpoint. FP32 rounds +/-1 to
    // midpoint here; direct rational rounding must still choose correct side.
    let midpoint = (1u32 << 29) + (1u32 << 21);
    for (value, positive, negative) in [(midpoint - 1, 0x4600, 0xc600),
        (midpoint, 0x4600, 0xc600), (midpoint + 1, 0x4601, 0xc601)] {
        assert_eq!(bf16_oracle_reply(value), positive);
        assert_eq!(bf16_oracle_reply((BF16_ORACLE_P - i128::from(value)) as u32), negative);
    }
    assert_eq!(bf16_oracle_reply(1), 0x3780);
    assert_eq!(bf16_oracle_reply((BF16_ORACLE_P - 1) as u32), 0xb780);
}

#[test]
fn bf16_partitioned_full_matvec_independent_oracle_explicit_contiguous_parity() {
    let palette = [0, 0x8000, 1, 0x807f, 0x3b00, 0x3b01, 0xbb01,
        0x3bc0, 0x3c20, 0x3f80, 0xbf80, 0x4781, 0xc781, 0xdb00];
    let input_words: Vec<_> = (0..128).map(|c| palette[(c * 3 + 9) % palette.len()]).collect();
    let mut reference = None;
    for explicit in [false, true] {
        let geometry = Block128Geometry::new(128, 128).unwrap();
        let mut prepared = [17; 130];
        let input = QuantizedInput::new(geometry, &input_words, &mut prepared, 384).unwrap();
        let mut fields = [19; 130];
        let mut output = [77; 130];
        let mut reply = [66; 130];
        let tuple = bf16_premise();
        let identity = checked_identity(&tuple);
        let mut session = ConditionalLinearSession::new_borrowed_bf16(&input,
            &mut fields, &mut output, &mut reply, LinearSession::required_work(geometry).unwrap(), identity).unwrap();
        let mut expected = Vec::new();
        for row in 0..128 {
            let row_words: Vec<_> = (0..128).map(|c| palette[(row + c) % palette.len()]).collect();
            expected.push(bf16_oracle_product_sum(&row_words, &input_words));
            let mut private_input = [29; 130];
            let mut sums = [31; 3];
            let mut coefficients = [37; 258];
            let mut band = session.band(&input, row, 1, BandScratch {
                input: &mut private_input, sums: &mut sums, coefficients: &mut coefficients,
            }).unwrap();
            let mut start = 0;
            for count in [1, 63, 64] {
                // These owners (coordinates AND payload) die before next append.
                let mut bytes: Vec<_> = row_words[start..start + count].iter()
                    .flat_map(|word| word.to_le_bytes()).collect();
                let original_bytes = bytes.clone();
                let mut rows = vec![row];
                let mut columns: Vec<_> = (start..start + count).collect();
                let (r, c) = if explicit { (Coordinates::Explicit(&rows), Coordinates::Explicit(&columns)) }
                    else { (contiguous(row, 1), contiguous(start, count)) };
                let view = LinearWindowRef::new(identity, r, c, &bytes).unwrap();
                band = band.append_bf16_borrowed(SourceWindow {
                    row_start: row, rows: 1, column_start: start, columns: count,
                }, view).unwrap();
                assert_eq!(bytes, original_bytes);
                bytes.fill(0xa5);
                rows.clear();
                columns.clear();
                start += count;
            }
            session = band.finish().unwrap();
            assert_eq!(&private_input[..128], &[0; 128]);
            assert_eq!(&private_input[128..], &[29; 2]);
            assert_eq!(sums, [0, 31, 31]);
            assert_eq!(&coefficients[..64], &[0; 64]);
            assert_eq!(&coefficients[64..], &[37; 194]);
        }
        let complete = session.finish().unwrap();
        assert_eq!(complete.field, expected);
        let expected_reply: Vec<_> = expected.iter().map(|&field| bf16_oracle_reply(field)).collect();
        assert_eq!(complete.bf16, expected_reply);
        let values = (complete.field.to_vec(), complete.bf16.to_vec());
        if let Some(reference) = &reference { assert_eq!(&values, reference); }
        else { reference = Some(values); }
        drop(complete);
        assert_eq!(&fields[..128], &[0; 128]);
        assert_eq!(&fields[128..], &[19; 2]);
        assert_eq!(&output[128..], &[77; 2]);
        assert_eq!(&reply[128..], &[66; 2]);
        drop(input);
        assert_eq!(&prepared[..128], &[0; 128]);
        assert_eq!(&prepared[128..], &[17; 2]);
    }
}

#[test]
fn bf16_fresh_constructor_signature_metadata_geometry_and_session_authority() {
    fn signature<'s, 'a, 'i>() {
        let _: fn(&'s QuantizedInput<'s>, &'a mut [u32], &'a mut [u32],
            &'a mut [u16], usize, LinearIdentityRef<'i>)
            -> Result<ConditionalLinearSession<'s, 'a, 'i>, SourceError>
            = ConditionalLinearSession::new_borrowed_bf16;
    }
    signature();
    let tuple = bf16_premise();
    let base = checked_identity(&tuple);
    // Production-shaped metadata fits geometry; no huge allocation required.
    let mut large = base;
    large.original_shape = [151936, 2560];
    assert!(large.check().is_ok());
    assert!(Block128Geometry::new(151936, 2560).is_ok());
    for case in 0..15 {
        let geometry = Block128Geometry::new(128, 128).unwrap();
        let mut prepared = [0; 128];
        let input = QuantizedInput::new(geometry, &[0x3f80; 128], &mut prepared, 384).unwrap();
        let mut fields = [19; 128];
        let mut output = [77; 128];
        let mut reply = [66; 128];
        let mut identity = base;
        match case {
            0 => identity.dtype = SourceDtype::E4m3Fn,
            1 => identity.dtype = SourceDtype::F32,
            2 => identity.endian = SourceEndian::Big,
            3 => identity.output_input_row_major = false,
            4 => identity.tensor_offset = 1,
            5 => identity.original_shape = [0, 128],
            6 => identity.original_shape = [128, 127],
            7 => identity.original_shape = [usize::MAX, 128],
            8 => identity.tensor_offset = u64::MAX - 1,
            9 => identity.original_shape = [256, 128],
            10 => {}, // Fresh incomplete finish.
            11 => {}, // Numerically equal but distinct prepared input rejected.
            12 => identity.checkpoint = "",
            13 => identity.immutable_revision = "bad",
            _ => identity.original_shape = [128, 0],
        }
        let result = ConditionalLinearSession::new_borrowed_bf16(&input,
            &mut fields, &mut output, &mut reply, LinearSession::required_work(geometry).unwrap(), identity);
        if (9..=11).contains(&case) {
            let session = result.unwrap();
            if case == 10 { assert!(session.finish().is_err()); }
            else {
                let mut other_prepared = [0; 128];
                let other = QuantizedInput::new(geometry, &[0x3f80; 128], &mut other_prepared, 384).unwrap();
                let mut private_input = [29; 128];
                let mut sums = [31];
                let mut coefficients = [37; 128];
                assert!(session.band(if case == 11 { &other } else { &input }, 0, 1,
                    BandScratch { input: &mut private_input, sums: &mut sums,
                        coefficients: &mut coefficients }).is_err());
                assert_eq!(private_input, [29; 128]);
                assert_eq!(sums, [31]);
                assert_eq!(coefficients, [37; 128]);
            }
            assert_eq!(fields, [0; 128]);
        } else {
            assert!(result.is_err(), "case {case}");
            drop(result);
            assert_eq!(fields, [19; 128]);
        }
        assert_eq!(output, [77; 128]);
        assert_eq!(reply, [66; 128]);
    }
}

#[test]
fn bf16_append_checks_identity_endpoints_order_count_and_bytes_before_copy() {
    let tuple = bf16_premise();
    let identity = checked_identity(&tuple);
    for case in 0..22 {
        let geometry = Block128Geometry::new(128, 128).unwrap();
        let mut prepared = [0; 128];
        let input = QuantizedInput::new(geometry, &[0x3f80; 128], &mut prepared, 384).unwrap();
        let mut fields = [19; 130];
        let mut output = [77; 130];
        let mut reply = [66; 130];
        let session = ConditionalLinearSession::new_borrowed_bf16(&input,
            &mut fields, &mut output, &mut reply, LinearSession::required_work(geometry).unwrap(), identity).unwrap();
        let mut private_input = [29; 130];
        let mut sums = [31; 3];
        let mut coefficients = [37; 258];
        let band = session.band(&input, 0, 1, BandScratch { input: &mut private_input,
            sums: &mut sums, coefficients: &mut coefficients }).unwrap();
        let mut window = SourceWindow { row_start: 0, rows: 1, column_start: 0, columns: 2 };
        // Private tests bypass view constructor to exercise append's independent
        // pre-copy bounds, including malformed lengths that safe views exclude.
        let bytes = [0x80, 0x3f, 0x80, 0x3f];
        let mut view = LinearWindowRef { identity, output: contiguous(0, 1),
            inner: contiguous(0, 2), bytes: &bytes };
        match case {
            0 => { window.row_start = usize::MAX; window.rows = 2; }
            1 => { window.column_start = usize::MAX; window.columns = 2; }
            2 => window.rows = 0,
            3 => window.columns = 0,
            4 => window.row_start = 128,
            5 => window.column_start = 127,
            6 => view.identity.checkpoint = "different",
            7 => view.identity.immutable_revision = "ffffffffffffffffffffffffffffffffffffffff",
            8 => view.identity.tensor = "other.weight",
            9 => view.identity.original_shape = [256, 128],
            10 => view.identity.output_input_row_major = false,
            11 => view.identity.dtype = SourceDtype::E4m3Fn,
            12 => view.identity.endian = SourceEndian::Big,
            13 => view.identity.tensor_offset += 2,
            14 => view.identity.expected_config[0] ^= 1,
            15 => view.identity.expected_semantic_plan[0] ^= 1,
            16 => view.output = contiguous(1, 1),
            17 => view.inner = Coordinates::Explicit(&[1, 0]),
            18 => view.inner = Coordinates::Explicit(&[0, 2]),
            19 => {
                window.rows = 3; window.columns = 128;
                view.output = contiguous(0, 3); view.inner = contiguous(0, 128);
            }
            20 => view.bytes = &bytes[..3],
            _ => view.bytes = &[0x80, 0x3f, 0x80, 0x3f, 0],
        }
        reset_bf16_stage_observation();
        let error = band.append_bf16_borrowed(window, view).err().unwrap();
        assert_eq!(error, match case {
            0 | 1 => "source window overflow",
            19 => "selected source exceeds 256 elements",
            20 | 21 => "source window byte length mismatch",
            _ => "source weight window mismatch",
        }, "case {case}");
        assert_eq!(STAGE_WAS_DIRTY.with(|snapshot| snapshot.take()), Some(false));
        assert_eq!(DROPPED_SCALE_WORDS.with(|snapshot| snapshot.take()), Some([0; 256]));
        assert_eq!(bytes, [0x80, 0x3f, 0x80, 0x3f]);
        assert_eq!(&private_input[..128], &[0; 128]);
        assert_eq!(&private_input[128..], &[29; 2]);
        assert_eq!(sums, [0, 31, 31]);
        assert_eq!(coefficients, [37; 258]);
        assert_eq!(&fields[..128], &[0; 128]);
        assert_eq!(&fields[128..], &[19; 2]);
        assert_eq!(output, [77; 130]);
        assert_eq!(reply, [66; 130]);
    }
}

#[test]
fn bf16_dirty_stage_actual_drop_success_atomic_error_coverage_capacity_and_unwind() {
    let tuple = bf16_premise();
    let identity = checked_identity(&tuple);
    for case in 0..13 {
        let geometry = Block128Geometry::new(128, 128).unwrap();
        let mut prepared = [0; 128];
        let input = QuantizedInput::new(geometry, &[0x3f80; 128], &mut prepared, 384).unwrap();
        let mut fields = [19; 130];
        let mut output = [77; 130];
        let mut reply = [66; 130];
        let mut private_input = [29; 130];
        let mut sums = [31; 3];
        let mut coefficients = [37; 130];
        let mut bytes: Vec<_> = [0x3f80u16, match case {
            1 => 0x5b00, 2 => 0x7f80, 3 => 0xff80, 4 => 0x7fc1,
            5 => 0xffc1, 6 => 0xdb00, _ => 0x3f80,
        }].iter().flat_map(|word| word.to_le_bytes()).collect();
        let original_bytes = bytes.clone();
        reset_bf16_stage_observation();
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let session = ConditionalLinearSession::new_borrowed_bf16(&input,
                &mut fields, &mut output, &mut reply, LinearSession::required_work(geometry).unwrap(), identity).unwrap();
            let mut band = session.band(&input, 0, 1, BandScratch {
                input: &mut private_input, sums: &mut sums,
                coefficients: if case == 8 { &mut coefficients[..1] } else { &mut coefficients },
            }).unwrap();
            if case == 10 || case == 11 {
                let first = LinearWindowRef::new(identity, contiguous(0, 1), contiguous(0, 2), &bytes).unwrap();
                band = band.append_bf16_borrowed(SourceWindow {
                    row_start: 0, rows: 1, column_start: 0, columns: 2,
                }, first).unwrap();
                reset_bf16_stage_observation();
            }
            let row = usize::from(case == 7);
            let start = match case { 9 => 1, 10 => 3, _ => 0 };
            let view = LinearWindowRef::new(identity, contiguous(row, 1), contiguous(start, 2), &bytes).unwrap();
            if case == 12 { PANIC_AFTER_SCALE_DECODE.with(|flag| flag.set(true)); }
            let result = band.append_bf16_borrowed(SourceWindow {
                row_start: row, rows: 1, column_start: start, columns: 2,
            }, view);
            if case == 0 || case == 6 {
                // Numeric success still cannot publish incomplete columns.
                assert!(result.unwrap().finish().is_err());
            } else if case != 12 {
                assert_eq!(result.err(), Some("source linear append rejected"), "case {case}");
            }
        }));
        assert_eq!(unwind.is_err(), case == 12);
        assert!(!PANIC_AFTER_SCALE_DECODE.with(|flag| flag.get()));
        assert_dirty_stage_wiped();
        assert_eq!(bytes, original_bytes);
        bytes.fill(0xa5); // Borrow ended even on consuming failure/unwind.
        let cleared = if matches!(case, 0 | 6 | 10 | 11) { 2 } else { 0 };
        assert_eq!(&coefficients[..cleared], &vec![0; cleared]);
        assert_eq!(&coefficients[cleared..], &vec![37; 130 - cleared]);
        assert_eq!(&private_input[..128], &[0; 128]);
        assert_eq!(&private_input[128..], &[29; 2]);
        assert_eq!(sums, [0, 31, 31]);
        assert_eq!(&fields[..128], &[0; 128]);
        assert_eq!(&fields[128..], &[19; 2]);
        assert_eq!(output, [77; 130]);
        assert_eq!(reply, [66; 130]);
    }
}

#[test]
fn bf16_frozen_mode_wins_competing_endpoint_and_nonfinite_failures_both_directions() {
    for mode in 0..4 {
        for malformed in [false, true] {
            let geometry = Block128Geometry::new(256, 256).unwrap();
            let mut prepared = [0; 256];
            let input = QuantizedInput::new(geometry, &[0x3f80; 256], &mut prepared, 768).unwrap();
            let mut fields = [19; 256];
            let mut output = [77; 256];
            let mut reply = [66; 256];
            let (wt, st) = premises();
            let wi = checked_identity(&wt);
            let si = checked_identity(&st);
            let mut bi = wi;
            bi.dtype = SourceDtype::Bf16;
            let work = LinearSession::required_work(geometry).unwrap();
            let session = match mode {
                0 | 1 => ConditionalLinearSession::new_borrowed_bf16(&input,
                    &mut fields, &mut output, &mut reply, work, bi).unwrap(),
                2 => ConditionalLinearSession::new_borrowed(&input,
                    &mut fields, &mut output, &mut reply, work, wi, si).unwrap(),
                _ => ConditionalLinearSession::new(&input,
                    &mut fields, &mut output, &mut reply, work, wt.clone(), st.clone()).unwrap(),
            };
            let mut private_input = [29; 256];
            let mut sums = [31];
            let mut coefficients = [37; 256];
            let band = session.band(&input, 0, 1, BandScratch { input: &mut private_input,
                sums: &mut sums, coefficients: &mut coefficients }).unwrap();
            let window = SourceWindow { row_start: if malformed { usize::MAX } else { 0 },
                rows: if malformed { 2 } else { 1 }, column_start: 0, columns: 1 };
            reset_bf16_stage_observation();
            let result = if mode == 0 {
                // Owned owner verification rejects NaN earlier; finite negative
                // scale is independently invalid at FP8 core numeric import.
                let weight = owner(wt.clone(), &[0x38]);
                let scale = owner(st.clone(), &0xbf80u16.to_le_bytes());
                band.append(window, weight, scale)
            } else if mode == 1 {
                let weight = LinearWindowRef::new(wi, contiguous(0, 1), contiguous(0, 1), &[0x7f]).unwrap();
                let scale = LinearWindowRef::new(si, contiguous(0, 1), contiguous(0, 1), &[0x80, 0x7f]).unwrap();
                band.append_borrowed(window, weight, scale)
            } else {
                let weight = LinearWindowRef::new(bi, contiguous(0, 1), contiguous(0, 1), &[0xc1, 0x7f]).unwrap();
                band.append_bf16_borrowed(window, weight)
            };
            assert_eq!(result.err(), Some("source linear mode mismatch"));
            assert_ne!(STAGE_WAS_DIRTY.with(|snapshot| snapshot.take()), Some(true));
            assert_eq!(coefficients, [37; 256]);
            assert_eq!(private_input, [0; 256]);
            assert_eq!(sums, [0]);
            assert_eq!(fields, [0; 256]);
            assert_eq!(output, [77; 256]);
            assert_eq!(reply, [66; 256]);
        }
    }
}

#[test]
fn bf16_adapter_direct_rounding_midpoint_adjacent_signs_and_modular_wrap() {
    let geometry = Block128Geometry::new(128, 128).unwrap();
    let mut input_words = [0; 128];
    input_words[..3].fill(0x3b80); // Q8 = 1, not float 1.
    let mut prepared = [0; 128];
    let input = QuantizedInput::new(geometry, &input_words, &mut prepared, 384).unwrap();
    let tuple = bf16_premise();
    let identity = checked_identity(&tuple);
    let mut fields = [19; 128];
    let mut output = [77; 128];
    let mut reply = [66; 128];
    let mut session = ConditionalLinearSession::new_borrowed_bf16(&input,
        &mut fields, &mut output, &mut reply, LinearSession::required_work(geometry).unwrap(), identity).unwrap();
    let mut expected = Vec::new();
    for row in 0..128 {
        let mut words = [0u16; 128];
        words[..3].copy_from_slice(&[0x4a00, 0x4600, match row % 3 {
            0 => 0xbb80, 1 => 0, _ => 0x3b80,
        }]);
        if row % 6 >= 3 { for word in &mut words[..3] { *word ^= 0x8000; } }
        if row >= 12 {
            // Large positive products wrap p; endpoint-negative products also
            // exercise reductions before bounded multiplication in the oracle.
            words[..3].copy_from_slice(&[0x4b80, 0xdb00, 0x4781]);
        }
        expected.push(bf16_oracle_product_sum(&words, &input_words));
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let mut private_input = [29; 128];
        let mut sums = [31];
        let mut coefficients = [37; 128];
        session = session.band(&input, row, 1, BandScratch { input: &mut private_input,
            sums: &mut sums, coefficients: &mut coefficients }).unwrap()
            .append_bf16_borrowed(SourceWindow { row_start: row, rows: 1,
                column_start: 0, columns: 128 }, LinearWindowRef::new(identity,
                contiguous(row, 1), contiguous(0, 128), &bytes).unwrap()).unwrap().finish().unwrap();
    }
    let complete = session.finish().unwrap();
    assert_eq!(complete.field, expected);
    let expected_reply: Vec<_> = expected.iter().map(|&field| bf16_oracle_reply(field)).collect();
    assert_eq!(complete.bf16, expected_reply);
    assert_eq!(&complete.bf16[..6], &[0x4600, 0x4600, 0x4601, 0xc600, 0xc600, 0xc601]);
}

#[test]
fn bf16_maximum_512_byte_windows_multiband_original_axes_and_incomplete_rows() {
    for incomplete in [false, true] {
        let geometry = Block128Geometry::new(256, 256).unwrap();
        let mut prepared = [0; 256];
        let input = QuantizedInput::new(geometry, &[0x3f80; 256], &mut prepared, 768).unwrap();
        let mut tuple = bf16_premise();
        tuple.original_shape = [256, 256];
        let identity = checked_identity(&tuple);
        for length in [511, 512, 513] {
            let bytes = vec![0; length];
            assert_eq!(LinearWindowRef::new(identity, contiguous(0, 2), contiguous(0, 128),
                &bytes).is_ok(), length == 512);
        }
        let mut fields = [19; 256];
        let mut output = [77; 256];
        let mut reply = [66; 256];
        let mut session = ConditionalLinearSession::new_borrowed_bf16(&input,
            &mut fields, &mut output, &mut reply, LinearSession::required_work(geometry).unwrap(), identity).unwrap();
        for (row_start, rows) in [(0, 127), (127, 2), (129, 127)] {
            if incomplete && row_start == 129 { break; }
            let mut private_input = [29; 256];
            let mut sums = [31; 127];
            let mut coefficients = [37; 258];
            let mut band = session.band(&input, row_start, rows, BandScratch {
                input: &mut private_input, sums: &mut sums, coefficients: &mut coefficients,
            }).unwrap();
            let widths = if rows == 2 { vec![128, 128] } else { vec![2; 128] };
            let mut column_start = 0;
            for columns in widths {
                let words: Vec<_> = (row_start..row_start + rows).flat_map(|row| {
                    (column_start..column_start + columns).map(move |column|
                        if row < 128 { if column < 128 { 0x3f80u16 } else { 0x4000 } }
                        else if column < 128 { 0xbf80 } else { 0xc000 })
                }).collect();
                let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                reset_bf16_stage_observation();
                band = band.append_bf16_borrowed(SourceWindow {
                    row_start, rows, column_start, columns,
                }, LinearWindowRef::new(identity, contiguous(row_start, rows),
                    contiguous(column_start, columns), &bytes).unwrap()).unwrap();
                assert_dirty_stage_wiped();
                column_start += columns;
            }
            session = band.finish().unwrap();
        }
        if incomplete {
            assert_eq!(session.finish().err(), Some("source linear session incomplete"));
            assert_eq!(output, [77; 256]);
            assert_eq!(reply, [66; 256]);
        } else {
            let complete = session.finish().unwrap();
            for row in 0..256 {
                let words: Vec<_> = (0..256).map(|column|
                    if row < 128 { if column < 128 { 0x3f80 } else { 0x4000 } }
                    else if column < 128 { 0xbf80 } else { 0xc000 }).collect();
                let expected = bf16_oracle_product_sum(&words, &[0x3f80; 256]);
                assert_eq!(complete.field[row], expected);
                assert_eq!(complete.bf16[row], bf16_oracle_reply(expected));
            }
        }
        assert_eq!(fields, [0; 256]);
    }
}
