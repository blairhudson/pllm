use super::*;

include!("exp_rn32_vectors.in");

const SENTINEL: u64 = 0xbc84_0732_f5e8_55f3;

fn assert_vectors(vectors: &[(u32, u32)]) {
    let mut scratch = [SENTINEL; WORDS + 2];
    for &(argument, expected) in vectors {
        scratch.fill(SENTINEL);
        let actual = exp_nonpositive_rn32_with_scratch(
            f32::from_bits(argument),
            &mut scratch,
            EXP_NONPOSITIVE_RN32_WORK,
        );
        assert_eq!(actual.map(f32::to_bits), Ok(expected), "arg {argument:#010x}");
        assert_eq!(&scratch[..WORDS], &[0; WORDS]);
        assert_eq!(&scratch[WORDS..], &[SENTINEL; 2]);
    }
}

#[test]
fn scalar_matches_oracle_at_zero_near_one_and_across_gradual_underflow() {
    assert_vectors(&SCALAR);
}

#[test]
fn matches_oracle_for_all_generated_causal_score_minus_max_words() {
    assert_vectors(&CAUSAL);
}

#[test]
fn preflight_preserves_scratch_and_is_independent_of_input_bits() {
    assert_eq!(exp_nonpositive_rn32_scratch_words(), 82);
    assert_eq!(EXP_NONPOSITIVE_RN32_WORK, 3_869_440);
    let mut scratch = [SENTINEL; WORDS + 2];
    let work = EXP_NONPOSITIVE_RN32_WORK;
    for bits in [0, 0x8000_0000, 0xbf80_0001, 0xff7f_ffff, 0x7fc0_0000, 1] {
        let x = f32::from_bits(bits);
        assert_eq!(
            exp_nonpositive_rn32_with_scratch(x, &mut scratch[..WORDS - 1], work - 1),
            Err(Error::Capacity),
        );
        assert_eq!(
            exp_nonpositive_rn32_with_scratch(x, &mut scratch, work - 1),
            Err(Error::WorkLimit),
        );
        assert_eq!(scratch, [SENTINEL; WORDS + 2]);
    }
    for bits in [0x7f80_0000, 0xff80_0000, 0x7f80_0001, 0xffc0_0000] {
        assert_eq!(
            exp_nonpositive_rn32_with_scratch(f32::from_bits(bits), &mut scratch, work),
            Err(Error::NonFinite),
        );
    }
    for bits in [1, 0x3f80_0000, 0x7f7f_ffff] {
        assert_eq!(
            exp_nonpositive_rn32_with_scratch(f32::from_bits(bits), &mut scratch, work),
            Err(Error::NonCanonical),
        );
    }
    assert_eq!(scratch, [SENTINEL; WORDS + 2]);
    assert_eq!(
        exp_nonpositive_rn32_with_scratch(0.0, &mut scratch[..WORDS], work),
        Ok(1.0),
    );
    assert_eq!(&scratch[..WORDS], &[0; WORDS]);
    assert_eq!(&scratch[WORDS..], &[SENTINEL; 2]);
}

#[test]
fn inconclusive_enclosure_returns_no_word_and_clears_only_active_scratch() {
    let mut scratch = [SENTINEL; WORDS + 2];
    assert_eq!(
        kernel::<true>(-1.0, &mut scratch, EXP_NONPOSITIVE_RN32_WORK),
        Err(Error::TieMismatch),
    );
    assert_eq!(&scratch[..WORDS], &[0; WORDS]);
    assert_eq!(&scratch[WORDS..], &[SENTINEL; 2]);
}
