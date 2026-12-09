//! Clear scalar RN32(exp(x)) for finite x <= 0. Success is bit-exact; a fixed
//! enclosure budget can refuse. No private failure or totality guarantee.

use super::exp_q256::{coefficient, directed_divide, square, take, taylor};
use super::{finite_r32, Error};
use crate::kernel_support::WipeGuard;

const WORDS: usize = 82;
const TAIL_MAGNITUDE: u32 = 0x4300_0000; // 128.0

/// Caller scratch only; excludes scalar locals and hidden stack copies.
pub fn exp_nonpositive_rn32_scratch_words() -> usize {
    WORDS
}

/// Public logical-source-work ceiling for every call, including both fast paths.
/// Same helper unit prices as SiLU. Fixed slack covers all scalar control,
/// decode, 9 typed borrows, sparse stores, clears, calls and guard cleanup.
/// Not a CPU/time bound, security guarantee or ledger debit.
pub const EXP_NONPOSITIVE_RN32_WORK: usize = 262_144
    + 142 * (4_992 + 4_736 + 384) // wide products, word division and copies
    + 145 * 384                   // directed increments (including reciprocal)
    + 128 * 384                   // Taylor sum additions
    + 2 * 1_016_768               // 1024-step restoring divisions
    + 2 * 16_512;                 // borrowed Q256 endpoint rounds

/// RN32(exp(x)), with gradual underflow and +0 on rounded underflow, or a
/// typed refusal. Capacity and work are checked before inspecting the input.
/// Nonfinite and strictly positive inputs then return `NonFinite` and
/// `NonCanonical`, respectively. These preflight failures preserve all
/// scratch. Once admitted, the active prefix is wiped on success, error or
/// ordinary unwind; spare scratch is untouched. `TieMismatch` means the
/// enclosure did not prove one rounded word and no result is returned.
pub fn exp_nonpositive_rn32_with_scratch(
    x: f32,
    scratch: &mut [u64],
    work_limit: usize,
) -> Result<f32, Error> {
    kernel::<false>(x, scratch, work_limit)
}

fn kernel<const WIDEN: bool>(x: f32, scratch: &mut [u64], work_limit: usize) -> Result<f32, Error> {
    if scratch.len() < WORDS {
        return Err(Error::Capacity);
    }
    if work_limit < EXP_NONPOSITIVE_RN32_WORK {
        return Err(Error::WorkLimit);
    }
    let parts = finite_r32::decode(x)?;
    if !parts.negative && parts.m != 0 {
        return Err(Error::NonCanonical);
    }
    let (active, _) = scratch.split_at_mut(WORDS);
    let guard = WipeGuard::new(active);
    guard.words.fill(0);
    if parts.m == 0 {
        return Ok(1.0);
    }
    // e > 1+1+1/2 = 5/2 and (5/2)^4 > 2^5, so exp(-128) < 2^-160.
    // Monotonicity puts the entire finite tail below the first midpoint 2^-150.
    if (x.to_bits() & 0x7fff_ffff) >= TAIL_MAGNITUDE {
        return Ok(0.0);
    }

    let (t, rest) = take::<8>(&mut *guard.words)?;
    let (term_lo, rest) = take::<8>(rest)?;
    let (term_hi, rest) = take::<8>(rest)?;
    let (sum_lo, rest) = take::<8>(rest)?;
    let (sum_hi, rest) = take::<8>(rest)?;
    let (product, rest) = take::<16>(rest)?;
    let (q, rest) = take::<8>(rest)?;
    let (rem, rest) = take::<9>(rest)?;
    let (trial, _) = take::<9>(rest)?;

    // t = |x|/128. Keep all 24 significand bits, even for subnormal x:
    // exponent e is in [-149,-17], so Q*t=m*2^(e+249) is exact.
    coefficient(t, u64::from(parts.m), (parts.e + 249) as usize);
    // With t < 1, each upper term's error is <2 Q256 quanta (contraction
    // by <=1/2 after the exact first term). Their sum plus tail is <129
    // quanta, so the initial upper/Q < 3 (e < 11/4). Directed squaring
    // from u < 4-1 preserves u_j < 4^(2^j)-1: (B-1)^2+1/Q < B^2-1
    // for B >= 4. Thus all seven results fit 512 bits, products 1024.
    taylor(t, term_lo, term_hi, sum_lo, sum_hi, product, q)?;
    square(sum_lo, sum_hi, product, q)?;

    // For exp(-|x|) reverse the positive enclosure endpoints, using
    // floor(Q²/upper) and ceil(Q²/lower) in Q256. Both denominators
    // are >= Q, so the result fits and no reciprocal can overflow.
    product.fill(0);
    product[8] = 1;
    directed_divide(product, sum_hi, false, q, rem, trial)?;
    let lower = finite_r32::round_q256(q, false)?;
    directed_divide(product, sum_lo, true, q, rem, trial)?;
    #[cfg(test)]
    if WIDEN {
        // Force an inconclusive upper bound without bypassing endpoint rounding.
        q[4] |= 2;
    }
    let upper = finite_r32::round_q256(q, false)?;
    if lower.to_bits() != upper.to_bits() {
        return Err(Error::TieMismatch);
    }
    Ok(lower)
}

#[cfg(test)]
#[path = "exp_rn32_tests.rs"]
mod tests;
