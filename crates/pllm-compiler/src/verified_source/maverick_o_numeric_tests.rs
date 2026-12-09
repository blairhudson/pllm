//! Numeric replay only: sealed O weights and private context, with local field
//! products standing in for accepted replies. This issues no O claims.
use super::*;
use pllm_core::field_float::{
    column_partials::IntegerColumnPartials, decode_reply_bf16, integer_interval::IntegerInterval,
    Error as NumericError,
};

const COLUMNS: usize = SIDE / DIMENSION;
const FRACTIONAL_BITS: u32 = 16;
const _: () = assert!(COLUMNS == 4 && DIMENSION % 2 == 0);

fn pair_enclosure(
    weights: &[i64; DIMENSION],
    input: &[i64; DIMENSION],
) -> Result<IntegerInterval, NumericError> {
    weights.chunks_exact(2).zip(input.chunks_exact(2)).try_fold(
        IntegerInterval::default(),
        |sum, (weight, input)| {
            let positive = weight[0]
                .max(0)
                .checked_add(weight[1].max(0))
                .ok_or(NumericError::IntegerRange)?;
            let negative = weight[0]
                .min(0)
                .checked_add(weight[1].min(0))
                .ok_or(NumericError::IntegerRange)?;
            let low = input[0].min(input[1]);
            let high = input[0].max(input[1]);
            sum.checked_add(IntegerInterval::from_signed_sums(
                positive, negative, low, high,
            )?)
        },
    )
}

fn require_centered(interval: IntegerInterval) -> Result<(), PairError> {
    if interval.max_abs() > CENTERED_LIMIT {
        return Err(PairError::NoWrap);
    }
    Ok(())
}

fn lift(residue: u32, interval: IntegerInterval) -> Result<i64, PairError> {
    require_centered(interval)?;
    if residue >= FIELD {
        return Err(CapsuleError::Field.into());
    }
    let residue = i64::from(residue);
    let centered = if residue > CENTERED_LIMIT as i64 {
        residue - i64::from(FIELD)
    } else {
        residue
    };
    if !interval.contains(centered) {
        return Err(PairError::NoWrap);
    }
    Ok(centered)
}

fn local_reply(weights: &[i64; DIMENSION], input: &[i64; DIMENSION]) -> u32 {
    weights.iter().zip(input).fold(0, |sum, (&weight, &value)| {
        let product = i64::from(q8_to_field(weight)) * i64::from(q8_to_field(value));
        q8_to_field(i64::from(sum) + product)
    })
}

#[test]
fn sealed_o_integer_reduction_matches_full_fixture_oracle() {
    let (host, ordinals) = seal_distinct_norm_fixture(true);
    let norm = accepted_norm(&host);
    let catalog = join_layer(norm.reader(), [2; 32], 0, &ordinals[..7]).unwrap();
    let [q, k, v, o] = [0, 1, 2, 3].map(|i| catalog.fp8_projection(ordinals[i]).unwrap());
    let sources = [&q, &k, &v];
    let indices = std::array::from_fn(|index| index as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&indices, &ones);
    let before = used(&host.0);
    let context = ContextRequest::admit(
        sources,
        sources.map(|source| source.tile_pin(0, 0)),
        codes.pins().unwrap(),
        codes,
        &norm,
        RotarySpec::generated_prefill(),
    )
    .unwrap()
    .run()
    .unwrap();
    assert_eq!(
        digest(&context.words),
        "c080fc430a5c74fad2e781b7fc00d81d9a372de1d7b53a1de333b89404364258"
    );

    let mut input = Zeroizing::new([[0; SIDE]; POSITIONS]);
    let mut expected_input = Zeroizing::new([[0; SIDE]; POSITIONS]);
    for (position, (input, expected)) in input.iter_mut().zip(expected_input.iter_mut()).enumerate()
    {
        for (head, words) in context.words.iter().enumerate() {
            let columns = head * WIDTH..(head + 1) * WIDTH;
            let words = &words[position];
            import_bf16_q8_into(words, &mut input[columns.clone()], 2 * WIDTH).unwrap();
            for (out, &word) in expected[columns].iter_mut().zip(words) {
                *out = q8_word(word);
            }
        }
    }
    assert_eq!(*input, *expected_input);

    let grid = bound_grid::<SIDE, SIDE>(o.0.shape(), &o.1).unwrap();
    let mut bounds =
        Zeroizing::new([[[IntegerInterval::default(); DIMENSION]; POSITIONS]; MAX_TILES]);
    let mut replies = Zeroizing::new([[[0; DIMENSION]; POSITIONS]; MAX_TILES]);
    let mut max_endpoint = 0;
    for tile in 0..grid.tile_count() as usize {
        let (extent, _) = grid.batch((tile * PAIRS_PER_TILE) as u64).unwrap();
        let raw = o.tile(extent.row as usize, extent.column as usize).unwrap();
        let mut matrix = Zeroizing::new([0; WORDS]);
        raw.import_q8(&mut matrix).unwrap();
        for (position, input) in input.iter().enumerate() {
            let input = input[extent.column as usize..].first_chunk().unwrap();
            for (local_row, weights) in matrix.chunks_exact(DIMENSION).enumerate() {
                let weights = weights.try_into().unwrap();
                let interval = pair_enclosure(weights, input).unwrap();
                require_centered(interval).unwrap();
                max_endpoint = max_endpoint.max(interval.max_abs());
                bounds[tile][position][local_row] = interval;
                replies[tile][position][local_row] = local_reply(weights, input);
            }
        }
    }
    assert_eq!(max_endpoint, 921_815_864);
    let mut reducer =
        IntegerColumnPartials::<SIDE, POSITIONS>::new(DIMENSION, COLUMNS, BATCH_SIZE).unwrap();
    let mut count = 0;
    for ordinal in 0..grid.batch_count() as usize {
        let (extent, positions) = grid.batch(ordinal as u64).unwrap();
        let tile = ordinal / PAIRS_PER_TILE;
        let mut lifted = Zeroizing::new([[0; DIMENSION]; BATCH_SIZE]);
        for (slot, position) in positions.into_iter().enumerate() {
            let position = position as usize;
            for (local_row, partial) in lifted[slot].iter_mut().enumerate() {
                *partial = lift(
                    replies[tile][position][local_row],
                    bounds[tile][position][local_row],
                )
                .unwrap();
                let row = extent.row as usize + local_row;
                let col = extent.column as usize;
                let expected: i64 = (col..col + DIMENSION)
                    .map(|j| oracle_q8(row, j) * expected_input[position][j])
                    .sum();
                assert_eq!(
                    *partial, expected,
                    "position {position}, row {row}, column {col}"
                );
                count += 1;
            }
        }
        reducer.append(ordinal, &[&lifted[0], &lifted[1]]).unwrap();
    }
    assert_eq!(count, 8192);
    let output = reducer.finish_bf16(FRACTIONAL_BITS).unwrap();
    let mut hash = Sha256::new();
    for (position, rows) in output.iter().enumerate() {
        for (row, &word) in rows.iter().enumerate() {
            let expected = (0..SIDE)
                .map(|j| oracle_q8(row, j) * expected_input[position][j])
                .sum();
            assert_eq!(
                word,
                oracle_bf16(expected),
                "position {position}, row {row}"
            );
            hash.update(word.to_le_bytes());
        }
    }
    assert_eq!(output.as_flattened().len(), 2048);
    assert_eq!(
        format!("{:x}", hash.finalize()),
        "b6fa73a645f3eb457eaa9378bc1bce15bb8508161b118387b95a1e8844e0ff22"
    );
    drop(context);
    assert_eq!(used(&host.0), before);
}

#[test]
fn sealed_o_token_zero_witness_requires_wide_sum_and_tighter_bounds() {
    let (host, ordinals) = seal_distinct_norm_fixture(true);
    let reader = host.0.claim_reader().unwrap();
    let catalog = join_layer(&reader, [2; 32], 0, &ordinals[..7]).unwrap();
    let o = catalog.fp8_projection(ordinals[3]).unwrap();
    // First causal context equals V. In this fixture both query heads share
    // the same V head, whose matrix is the sign-flipped fixture matrix.
    let norm = Zeroizing::new(fixture_norm_words(0).map(q8_word));
    let activation = Zeroizing::new(std::array::from_fn::<_, WIDTH, _>(|row| {
        let dot = (0..SIDE).map(|j| -oracle_q8(row, j) * norm[j]).sum();
        q8_word(oracle_bf16(dot))
    }));
    let expected = [86_106_560, -297_449_920, -225_163_648, -644_987_104];
    let mut reducer = IntegerColumnPartials::<1, 1>::new(1, COLUMNS, 1).unwrap();
    let mut wrapped = 0;
    for (ordinal, exact) in expected.into_iter().enumerate() {
        let column = ordinal * DIMENSION;
        let row = 130 / DIMENSION * DIMENSION;
        let mut matrix = Zeroizing::new([0; WORDS]);
        o.tile(row, column).unwrap().import_q8(&mut matrix).unwrap();
        let weights = matrix[(130 - row) * DIMENSION..].first_chunk().unwrap();
        let input = activation[column % WIDTH..].first_chunk().unwrap();
        let pair_bound = pair_enclosure(weights, input).unwrap();
        assert_eq!(require_centered(pair_bound).is_ok(), ordinal == 0);
        // Certify this diagnostic row using exact per-weight intervals; the
        // paired enclosure above does not admit token 0 for the O fixture.
        let exact_interval = weights
            .iter()
            .zip(input)
            .try_fold(IntegerInterval::default(), |sum, (&w, &x)| {
                sum.checked_add(IntegerInterval::from_signed_sums(w.max(0), w.min(0), x, x)?)
            })
            .unwrap();
        let residue = local_reply(weights, input);
        let partial = lift(residue, exact_interval).unwrap();
        assert_eq!(partial, exact);
        reducer.append(ordinal, &[&[partial]]).unwrap();
        wrapped = q8_to_field(i64::from(wrapped) + i64::from(residue));
    }
    assert_eq!(expected.into_iter().sum::<i64>(), -1_081_494_112);
    assert_eq!(*reducer.finish_bf16(FRACTIONAL_BITS).unwrap(), [[0xc681]]);
    assert_eq!(decode_reply_bf16(wrapped), Ok(0x465e));
}

#[test]
fn centered_lift_accepts_both_limits_and_refuses_one_beyond() {
    let limit = CENTERED_LIMIT as i64;
    for sign in [-1, 1] {
        let endpoint = sign * limit;
        let bound = IntegerInterval::from_signed_sums(1, 0, endpoint, endpoint).unwrap();
        assert_eq!(lift(q8_to_field(endpoint), bound).unwrap(), endpoint);
        assert!(matches!(
            lift(q8_to_field(endpoint - sign), bound),
            Err(PairError::NoWrap)
        ));
        let beyond = endpoint + sign;
        let bound = IntegerInterval::from_signed_sums(1, 0, beyond, beyond).unwrap();
        assert!(matches!(
            lift(q8_to_field(beyond), bound),
            Err(PairError::NoWrap)
        ));
    }
    assert!(matches!(
        lift(FIELD, IntegerInterval::default()),
        Err(PairError::Capsule(CapsuleError::Field))
    ));
}
