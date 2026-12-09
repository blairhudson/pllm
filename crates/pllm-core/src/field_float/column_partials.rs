//! Private release barrier for already-verified row/column bands.
use crate::coded_linear::{field_add, CODED_LINEAR_FIELD};
use zeroize::{Zeroize, Zeroizing};

use super::{decode_reply_bf16, Error};

/// Order is row band, column band, then position group. Caller must bind
/// accepted partials to this order and establish the full-row no-wrap bound.
pub struct ColumnPartials<const ROWS: usize, const POSITIONS: usize> {
    sums: Zeroizing<[[u32; ROWS]; POSITIONS]>,
    row_band: usize,
    columns: usize,
    position_group: usize,
    total: usize,
    next: Option<usize>,
}

impl<const ROWS: usize, const POSITIONS: usize> ColumnPartials<ROWS, POSITIONS> {
    pub fn new(row_band: usize, columns: usize, position_group: usize) -> Result<Self, Error> {
        if ROWS == 0
            || POSITIONS == 0
            || row_band == 0
            || position_group == 0
            || columns == 0
            || ROWS % row_band != 0
            || POSITIONS % position_group != 0
        {
            return Err(Error::Geometry);
        }
        let total = (ROWS / row_band)
            .checked_mul(columns)
            .and_then(|v| v.checked_mul(POSITIONS / position_group))
            .ok_or(Error::Capacity)?;
        Ok(Self {
            sums: Zeroizing::new([[0; ROWS]; POSITIONS]),
            row_band,
            columns,
            position_group,
            total,
            next: Some(0),
        })
    }

    pub fn append(&mut self, ordinal: usize, partials: &[&[u32]]) -> Result<(), Error> {
        if self.next.take() != Some(ordinal)
            || ordinal >= self.total
            || partials.len() != self.position_group
            || partials.iter().any(|p| p.len() != self.row_band)
        {
            self.sums.zeroize();
            return Err(Error::Coverage);
        }
        if partials
            .iter()
            .any(|p| p.iter().any(|&v| v >= CODED_LINEAR_FIELD))
        {
            self.sums.zeroize();
            return Err(Error::NonCanonical);
        }
        let groups = POSITIONS / self.position_group;
        let row = (ordinal / groups / self.columns) * self.row_band;
        let position = (ordinal % groups) * self.position_group;
        for (slot, partial) in partials.iter().enumerate() {
            for (sum, &value) in self.sums[position + slot][row..][..self.row_band]
                .iter_mut()
                .zip(*partial)
            {
                *sum = field_add(*sum, value);
            }
        }
        self.next = Some(ordinal + 1);
        Ok(())
    }

    /// Lift and round once, after every expected partial. Consumes the barrier
    /// on success or failure; the unrounded private sums are always wiped.
    pub fn finish(self) -> Result<Zeroizing<[[u16; ROWS]; POSITIONS]>, Error> {
        if self.next != Some(self.total) {
            return Err(Error::Incomplete);
        }
        let mut output = Zeroizing::new([[0; ROWS]; POSITIONS]);
        for (sums, dest) in self.sums.iter().zip(output.iter_mut()) {
            for (&sum, result) in sums.iter().zip(dest) {
                *result = decode_reply_bf16(sum)?;
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_partials_consume_complete_order_or_wipe_and_refuse() {
        let mut ordered = ColumnPartials::<2, 2>::new(1, 2, 1).unwrap();
        for (ordinal, partial) in [1, 2, CODED_LINEAR_FIELD - 1, 3, 1, 2, 1, 2]
            .into_iter()
            .enumerate()
        {
            ordered.append(ordinal, &[&[partial]]).unwrap();
        }
        assert_eq!(*ordered.finish().unwrap(), [[0, 0x3800], [0x38a0, 0x3880]]);

        let mut wrong = ColumnPartials::<2, 2>::new(1, 2, 1).unwrap();
        wrong.append(0, &[&[9]]).unwrap();
        assert_eq!(wrong.append(2, &[&[9]]), Err(Error::Coverage));
        assert_eq!(*wrong.sums, [[0; 2]; 2]);
        assert_eq!(wrong.append(1, &[&[9]]), Err(Error::Coverage));
        assert!(matches!(wrong.finish(), Err(Error::Incomplete)));

        let mut incomplete = ColumnPartials::<1, 1>::new(1, 2, 1).unwrap();
        incomplete.append(0, &[&[9]]).unwrap();
        assert!(matches!(incomplete.finish(), Err(Error::Incomplete)));
    }
}
