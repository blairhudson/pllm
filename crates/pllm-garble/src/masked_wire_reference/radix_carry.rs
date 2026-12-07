//! Exact 40/12 GapARS with independently masked 6-bit digit predicates.
//!
//! Each table is XOR-shared in full. The parties open only three masked bits
//! at the agreed input. Arithmetic shares of the bit masks and the product
//! of the equality and low-digit masks suffice to recover a carry share.
//! This is a one-use, semi-honest dealer construction.
use super::*;
use crate::compact_dpf::BitSource;

pub(super) const WIDTH: usize = 3;
pub(super) const TABLE_BITS: usize = WIDTH * 64;
pub(super) const SHARE_BITS: usize = 5 * N as usize + 12;
pub(super) const KEY_BITS: usize = TABLE_BITS + SHARE_BITS;

pub(super) struct RadixCarry {
    tables: Zeroizing<[u64; WIDTH]>,
    // Three predicate masks, their equality-times-low product, output bias,
    // and the 12-bit wrap coefficient (shifted back by 28 at evaluation).
    coefficients: Zeroizing<[u64; 6]>,
}

impl RadixCarry {
    pub(super) fn issue(rin: u64, rout: u64, coins: &mut Coins) -> Result<[Self; 2], Error> {
        let predicates = Zeroizing::new([random(1)?, random(1)?, random(1)?]);
        let [lt, eq, low] = *predicates;
        let hi_digit = (rin >> 6) & 63;
        let lo_digit = rin & 63;
        let tables = Zeroizing::new([
            coins.xor_word(((1 << hi_digit) - 1) ^ 0u64.wrapping_sub(lt))?,
            coins.xor_word((1 << hi_digit) ^ 0u64.wrapping_sub(eq))?,
            coins.xor_word(((1 << lo_digit) - 1) ^ 0u64.wrapping_sub(low))?,
        ]);
        let coefficients = Zeroizing::new([
            coins.share(lt, N)?,
            coins.share(eq, N)?,
            coins.share(low, N)?,
            coins.share(eq * low, N)?,
            coins.share(rout.wrapping_sub(rin >> 12).wrapping_sub(1 << (N - 14)), N)?,
            coins.share(rin >> (N - 1), 12)?,
        ]);
        Ok([0, 1].map(|party| Self {
            tables: Zeroizing::new(tables.map(|shares| shares[party])),
            coefficients: Zeroizing::new(coefficients.map(|shares| shares[party])),
        }))
    }

    pub(super) fn start(&self, input: u64) -> [u64; WIDTH] {
        let hi = (input >> 6) & 63;
        let lo = input & 63;
        let [less, equal, lower] = *self.tables;
        [(less >> hi) & 1, (equal >> hi) & 1, (lower >> lo) & 1]
    }

    pub(super) fn finish(&self, party: u8, input: u64, opened: &[u64]) -> u64 {
        let p = opened[0];
        let q = opened[1];
        let r = opened[2];
        let [lt, eq, low, eq_low, bias, wrap] = *self.coefficients;
        let sign = |bit: u64| 1u64.wrapping_sub(2 * bit);
        // carry = hi_less + hi_equal * lo_less (the terms are disjoint).
        // Expand each unmasking as bit XOR mask = bit + (1 - 2*bit)*mask.
        let carry = u64::from(party)
            .wrapping_mul(p + q * r)
            .wrapping_add(sign(p).wrapping_mul(lt))
            .wrapping_add((sign(q) & 0u64.wrapping_sub(r)).wrapping_mul(eq))
            .wrapping_add((sign(r) & 0u64.wrapping_sub(q)).wrapping_mul(low))
            .wrapping_add(sign(q).wrapping_mul(sign(r)).wrapping_mul(eq_low));
        rescale::finish_with_carry(
            party,
            rescale::adjusted(input, N, true),
            N,
            12,
            N,
            [bias, wrap << (N - 12), carry],
        )
    }

    pub(super) fn encode(&self, out: &mut impl BitSink) {
        for table in *self.tables {
            out.random(table.into(), 64, RandomField::FirstParty);
        }
        for coefficient in &self.coefficients[..5] {
            out.random((*coefficient).into(), N.into(), RandomField::FirstParty);
        }
        out.random(self.coefficients[5].into(), 12, RandomField::FirstParty);
    }

    pub(super) fn decode(input: &mut impl BitSource) -> Result<Self, Error> {
        let mut tables = Zeroizing::new([0; WIDTH]);
        let mut coefficients = Zeroizing::new([0; 6]);
        for table in tables.iter_mut() {
            *table = input.random(64, RandomField::FirstParty)? as u64;
        }
        for coefficient in &mut coefficients[..5] {
            *coefficient = input.random(N.into(), RandomField::FirstParty)? as u64;
        }
        coefficients[5] = input.random(12, RandomField::FirstParty)? as u64;
        Ok(Self {
            tables,
            coefficients,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_twelve_bit_mask_and_opened_low_word_gives_the_exact_carry() {
        let rout = 829;
        for low_mask in 0..4096 {
            let rin = ((low_mask & 1) << (N - 1)) + low_mask;
            let keys = RadixCarry::issue(rin, rout, &mut Coins::default()).unwrap();
            for low_input in 0..4096 {
                let left = keys[0].start(low_input);
                let right = keys[1].start(low_input);
                let opened = [0, 1, 2].map(|i| left[i] ^ right[i]);
                for upper in [0, 1 << (N - 1)] {
                    let masked = low_input + upper;
                    let clear = signed(masked.wrapping_sub(rin) & mask(N), N);
                    if !(-(1 << (N - 2))..1 << (N - 2)).contains(&clear) {
                        continue;
                    }
                    let result = keys[0]
                        .finish(0, masked, &opened)
                        .wrapping_add(keys[1].finish(1, masked, &opened))
                        .wrapping_sub(rout)
                        & mask(N);
                    assert_eq!(signed(result, N), clear >> 12);
                }
            }
        }
    }
}
