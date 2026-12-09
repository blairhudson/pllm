//! Borrowed Q256 directed arithmetic shared by the scalar exponential and SiLU.
//! Callers own admission, scratch layout, rounding policy and failure cleanup.

use super::{fixed_uint as wide, Error};
use wide::{U1024, U512};

// Returns references only; all backing stays in caller scratch.
pub(super) fn take<const N: usize>(
    words: &mut [u64],
) -> Result<(&mut [u64; N], &mut [u64]), Error> {
    if words.len() < N {
        return Err(Error::Geometry);
    }
    let (head, rest) = words.split_at_mut(N);
    Ok((head.try_into().map_err(|_| Error::Geometry)?, rest))
}

// Sparse coefficient*2^shift into an already zeroed buffer; callers prove fit.
pub(super) fn coefficient(out: &mut U512, value: u64, shift: usize) {
    let limb = shift / 64;
    let offset = shift % 64;
    out[limb] = value << offset;
    if offset != 0 && limb + 1 < 8 {
        out[limb + 1] = value >> (64 - offset);
    }
}

fn scaled_product(
    a: &U512,
    b: &U512,
    d: u64,
    ceil: bool,
    product: &mut U1024,
    q: &mut U512,
) -> Result<(), Error> {
    wide::mul_into(a, b, product);
    let sticky = wide::shr_words_div_word_into(product, 4, d, q)
        .map_err(|_| Error::IntegerRange)?;
    if ceil && sticky && wide::increment(q) {
        return Err(Error::IntegerRange);
    }
    Ok(())
}

/// Enclose exp(t) for exact 0 <= t < 1. Terms and sums start zeroed.
pub(super) fn taylor(
    t: &U512,
    term_lo: &mut U512,
    term_hi: &mut U512,
    sum_lo: &mut U512,
    sum_hi: &mut U512,
    product: &mut U1024,
    q: &mut U512,
) -> Result<(), Error> {
    term_lo[4] = 1;
    term_hi[4] = 1;
    sum_lo[4] = 1;
    sum_hi[4] = 1;
    for k in 1..=64_u64 {
        scaled_product(term_lo, t, k, false, product, q)?;
        term_lo.copy_from_slice(q);
        if wide::add_assign(sum_lo, term_lo) {
            return Err(Error::IntegerRange);
        }
        scaled_product(term_hi, t, k, true, product, q)?;
        term_hi.copy_from_slice(q);
        if wide::add_assign(sum_hi, term_hi) {
            return Err(Error::IntegerRange);
        }
    }
    // Omitted tail < (1/65!)/(1-1/66) < 2^-256 (65! > 2^257).
    if wide::increment(sum_hi) {
        return Err(Error::IntegerRange);
    }
    Ok(())
}

/// Seven directed squares undo exact division of the argument by 128.
pub(super) fn square(
    sum_lo: &mut U512,
    sum_hi: &mut U512,
    product: &mut U1024,
    q: &mut U512,
) -> Result<(), Error> {
    for _ in 0..7 {
        scaled_product(sum_lo, sum_lo, 1, false, product, q)?;
        sum_lo.copy_from_slice(q);
        scaled_product(sum_hi, sum_hi, 1, true, product, q)?;
        sum_hi.copy_from_slice(q);
    }
    Ok(())
}

pub(super) fn directed_divide(
    numerator: &U1024,
    denominator: &U512,
    ceil: bool,
    q: &mut U512,
    rem: &mut [u64; 9],
    trial: &mut [u64; 9],
) -> Result<(), Error> {
    wide::div_rem_into(numerator, denominator, q, rem, trial)
        .map_err(|_| Error::IntegerRange)?;
    let mut remainder = 0_u64;
    for limb in rem.iter() {
        remainder |= *limb;
    }
    if ceil && remainder != 0 && wide::increment(q) {
        return Err(Error::IntegerRange);
    }
    Ok(())
}
