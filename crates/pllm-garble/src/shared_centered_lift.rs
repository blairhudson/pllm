//! Dealer-aided odd-modulus share conversion. Canonical BFV residues are an
//! honest-input contract. No Ferret setup or BFV circuit privacy is provided.
use crate::shared_circuit::{issue_widths, Party, Progress, Resources, MAX_WIRES};
use crate::shared_rescale_reference::{Context, Error};
use sha2::{Digest, Sha256};

pub struct CenteredLiftParty {
    modulus: u32,
    party: Party,
}

impl CenteredLiftParty {
    /// The local owner supplies only its canonical share. Rejecting invalid
    /// local input retires the one-use material.
    pub fn start(&mut self, residue: u32) -> Result<Vec<u8>, Error> {
        if residue >= self.modulus {
            self.cancel();
            return Err(Error::Domain);
        }
        self.party.start(&[residue.into()])
    }

    pub fn advance(&mut self, frame: &[u8]) -> Result<Progress, Error> {
        self.party.advance(frame)
    }

    pub fn cancel(&mut self) {
        self.party.cancel();
    }
}

/// Recover the centered residue under opaque labels and apply the public
/// fixed-point ratio `factor / 2^shift` with signed ties-to-even rounding.
/// Both outputs are fresh additive shares modulo 2^64.
pub fn issue_centered_lift(
    modulus: u32,
    factor: u32,
    shift: usize,
    mut context: Context,
) -> Result<([CenteredLiftParty; 2], Resources), Error> {
    if modulus < 3
        || modulus % 2 == 0
        || !(1..=1 << 27).contains(&factor)
        || !(1..=30).contains(&shift)
    {
        return Err(Error::Domain);
    }
    let mut binding = Sha256::new();
    binding.update(b"pllm.shared_centered_lift.v1\0");
    binding.update(context.operation);
    binding.update(modulus.to_le_bytes());
    binding.update(factor.to_le_bytes());
    binding.update([shift as u8]);
    context.operation = binding.finalize().into();
    let bits = (u32::BITS - modulus.leading_zeros()) as usize;
    // The extra input bit retains the carry until reduction by the odd modulus.
    let (parties, resources) =
        issue_widths(&[bits + 1], 64, 1, MAX_WIRES, context, |builder, words| {
            let sum = &words[0];
            let modulus_word = builder.constant_word(modulus.into(), sum.len())?;
            let (reduced, borrow) = builder.subtract_unsigned(sum, &modulus_word)?;
            let residue = builder.select_word(borrow, &reduced, sum)?;
            let (nonnegative, _) =
                builder.compare_unsigned_to_constant(&residue, u128::from(modulus / 2 + 1))?;
            let (negative, _) = builder.subtract_unsigned(&residue, &modulus_word)?;
            let centered = builder.select_word(nonnegative, &negative, &residue)?;
            Ok(vec![builder.multiply_signed_by_public_round_ties_even(
                &centered[..bits],
                factor.into(),
                shift,
                64,
            )?])
        })?;
    Ok((
        parties.map(|party| CenteredLiftParty { modulus, party }),
        resources,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared_circuit::Progress;

    #[test]
    fn odd_modulus_lift_wraps_centers_and_rounds_into_fresh_shares() {
        const MODULUS: u32 = 1_073_692_673;
        let half = i64::from(MODULUS / 2);
        for (index, (factor, shift, code, expected)) in [
            (1, 1, 0, 0),
            (1, 1, half, half / 2),
            (1, 1, -half, -half / 2),
            (1, 1, -3, -2),
            (1, 1, -1, 0),
            (1, 1, 1, 0),
            (1, 1, 3, 2),
            (1, 1, 5, 2),
            (12, 4, -6, -4),
            (12, 4, 7, 5),
        ]
        .into_iter()
        .enumerate()
        {
            let context = Context {
                plan: [1; 32],
                session: [2; 32],
                operation: [3; 32],
                first_tensor_index: index as u64,
            };
            let ([mut a, mut b], resources) =
                issue_centered_lift(MODULUS, factor, shift, context).unwrap();
            let mask = MODULUS - 2;
            let other = (code - i64::from(mask)).rem_euclid(i64::from(MODULUS)) as u32;
            let (f, g) = (a.start(mask).unwrap(), b.start(other).unwrap());
            assert_eq!([f.len(), g.len()], resources.phase_bytes[0]);
            let (Progress::Open(f), Progress::Open(g)) =
                (a.advance(&g).unwrap(), b.advance(&f).unwrap())
            else {
                panic!()
            };
            assert_eq!([f.len(), g.len()], resources.phase_bytes[1]);
            let (Progress::Complete(x), Progress::Complete(y)) =
                (a.advance(&g).unwrap(), b.advance(&f).unwrap())
            else {
                panic!()
            };
            assert_eq!(x[0].wrapping_add(y[0]) as i64, expected);
            assert!(a.advance(&g).is_err());
        }
    }

    #[test]
    fn rejects_noncanonical_local_inputs_and_burns_material() {
        let context = Context {
            plan: [1; 32],
            session: [2; 32],
            operation: [3; 32],
            first_tensor_index: 0,
        };
        let ([mut party, _peer], _) = issue_centered_lift(127, 3, 2, context).unwrap();
        assert_eq!(party.start(127).unwrap_err(), Error::Domain);
        assert!(party.start(0).is_err());
    }
}
