//! Private release barrier for already-verified row/column bands.
use crate::coded_linear::{field_add, CODED_LINEAR_FIELD};
use zeroize::{Zeroize, Zeroizing};

use super::{decode_reply_bf16, round_scaled_integer_bf16, Error};

/// Order is row band, column band, then position group. Caller must bind
/// accepted partials to this order and establish the full-row no-wrap bound.
pub struct ColumnPartials<const ROWS: usize, const POSITIONS: usize> {
    sums: Zeroizing<[[u32; ROWS]; POSITIONS]>,
    coverage: Coverage<ROWS, POSITIONS>,
}

struct Coverage<const ROWS: usize, const POSITIONS: usize> {
    row_band: usize,
    columns: usize,
    position_group: usize,
    total: usize,
    next: Option<usize>,
}

impl<const ROWS: usize, const POSITIONS: usize> Coverage<ROWS, POSITIONS> {
    fn new(row_band: usize, columns: usize, position_group: usize) -> Result<Self, Error> {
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
            row_band,
            columns,
            position_group,
            total,
            next: Some(0),
        })
    }

    fn take<T>(&mut self, ordinal: usize, partials: &[&[T]]) -> Result<(usize, usize), Error> {
        if self.next.take() != Some(ordinal)
            || ordinal >= self.total
            || partials.len() != self.position_group
            || partials.iter().any(|p| p.len() != self.row_band)
        {
            return Err(Error::Coverage);
        }
        let groups = POSITIONS / self.position_group;
        let row = (ordinal / groups / self.columns) * self.row_band;
        let position = (ordinal % groups) * self.position_group;
        Ok((row, position))
    }

    fn advance(&mut self, ordinal: usize) {
        self.next = Some(ordinal + 1);
    }

    fn require_complete(&self) -> Result<(), Error> {
        if self.next != Some(self.total) {
            return Err(Error::Incomplete);
        }
        Ok(())
    }
}

impl<const ROWS: usize, const POSITIONS: usize> ColumnPartials<ROWS, POSITIONS> {
    pub fn new(row_band: usize, columns: usize, position_group: usize) -> Result<Self, Error> {
        Ok(Self {
            coverage: Coverage::new(row_band, columns, position_group)?,
            sums: Zeroizing::new([[0; ROWS]; POSITIONS]),
        })
    }

    pub fn append(&mut self, ordinal: usize, partials: &[&[u32]]) -> Result<(), Error> {
        let (row, position) = self.coverage.take(ordinal, partials).inspect_err(|_| {
            self.sums.zeroize();
        })?;
        if partials
            .iter()
            .any(|p| p.iter().any(|&v| v >= CODED_LINEAR_FIELD))
        {
            self.sums.zeroize();
            return Err(Error::NonCanonical);
        }
        for (slot, partial) in partials.iter().enumerate() {
            for (sum, &value) in self.sums[position + slot][row..][..self.coverage.row_band]
                .iter_mut()
                .zip(*partial)
            {
                *sum = field_add(*sum, value);
            }
        }
        self.coverage.advance(ordinal);
        Ok(())
    }

    /// Lift and round once, after every expected partial. Consumes the barrier
    /// on success or failure; the unrounded private sums are always wiped.
    pub fn finish(self) -> Result<Zeroizing<[[u16; ROWS]; POSITIONS]>, Error> {
        self.coverage.require_complete()?;
        let mut output = Zeroizing::new([[0; ROWS]; POSITIONS]);
        for (sums, dest) in self.sums.iter().zip(output.iter_mut()) {
            for (&sum, result) in sums.iter().zip(dest) {
                *result = decode_reply_bf16(sum)?;
            }
        }
        Ok(output)
    }
}

/// Checked private integer reduction in row-band, column-band, position-group
/// order. Callers must authenticate inputs and perform any certified residue
/// lift before passing signed integers here.
pub struct IntegerColumnPartials<const ROWS: usize, const POSITIONS: usize> {
    sums: Zeroizing<[[i64; ROWS]; POSITIONS]>,
    coverage: Coverage<ROWS, POSITIONS>,
}

impl<const ROWS: usize, const POSITIONS: usize> IntegerColumnPartials<ROWS, POSITIONS> {
    pub fn new(row_band: usize, columns: usize, position_group: usize) -> Result<Self, Error> {
        Ok(Self {
            coverage: Coverage::new(row_band, columns, position_group)?,
            sums: Zeroizing::new([[0; ROWS]; POSITIONS]),
        })
    }

    pub fn append(&mut self, ordinal: usize, partials: &[&[i64]]) -> Result<(), Error> {
        let result = (|| {
            let (row, position) = self.coverage.take(ordinal, partials)?;
            for (slot, partial) in partials.iter().enumerate() {
                for (sum, &value) in self.sums[position + slot][row..][..self.coverage.row_band]
                    .iter_mut()
                    .zip(*partial)
                {
                    *sum = sum.checked_add(value).ok_or(Error::IntegerRange)?;
                }
            }
            self.coverage.advance(ordinal);
            Ok(())
        })();
        if result.is_err() {
            self.sums.zeroize();
        }
        result
    }

    /// Only complete coverage releases words, rounded once from the wide sums.
    pub fn finish_bf16(
        self,
        fractional_bits: u32,
    ) -> Result<Zeroizing<[[u16; ROWS]; POSITIONS]>, Error> {
        self.coverage.require_complete()?;
        let mut output = Zeroizing::new([[0; ROWS]; POSITIONS]);
        for (sums, dest) in self.sums.iter().zip(output.iter_mut()) {
            for (&sum, result) in sums.iter().zip(dest) {
                *result = round_scaled_integer_bf16(sum, fractional_bits)?;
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

    #[test]
    fn integer_columns_round_negative_ties_and_cancellation_once() {
        let mut parts = IntegerColumnPartials::<3, 1>::new(3, 4, 1).unwrap();
        for (ordinal, row) in [
            [1_000_000_000, -1_000_000_000, 1_000_000_000],
            [1_000_000_000, -1_000_000_000, 1_000_000_000],
            [-1_000_000_000, 1_000_000_000, -1_000_000_000],
            [-1_000_065_792, 999_933_696, -1_000_000_000],
        ]
        .iter()
        .enumerate()
        {
            parts.append(ordinal, &[row]).unwrap();
        }
        // -257/256 ties to -1; -259/256 ties to -130/128.
        assert_eq!(*parts.finish_bf16(16).unwrap(), [[0xbf80, 0xbf82, 0]]);
        assert_eq!(round_scaled_integer_bf16(i64::MIN, 16), Ok(0xd700));
        assert_eq!(round_scaled_integer_bf16(1, 126), Ok(0x0080));
        assert_eq!(round_scaled_integer_bf16(1, 127), Err(Error::IntegerRange));
    }

    #[test]
    fn integer_columns_burn_on_order_or_overflow_and_withhold_incomplete() {
        let mut wrong = IntegerColumnPartials::<2, 1>::new(2, 4, 1).unwrap();
        wrong.append(0, &[&[7, 9]]).unwrap();
        assert_eq!(wrong.append(2, &[&[7, 9]]), Err(Error::Coverage));
        assert_eq!(*wrong.sums, [[0, 0]]);
        assert_eq!(wrong.append(1, &[&[7, 9]]), Err(Error::Coverage));
        assert!(matches!(wrong.finish_bf16(16), Err(Error::Incomplete)));

        let mut overflow = IntegerColumnPartials::<2, 1>::new(2, 4, 1).unwrap();
        overflow.append(0, &[&[1, i64::MAX]]).unwrap();
        assert_eq!(overflow.append(1, &[&[1, 1]]), Err(Error::IntegerRange));
        assert_eq!(*overflow.sums, [[0, 0]]);
        assert!(matches!(overflow.finish_bf16(16), Err(Error::Incomplete)));

        let mut incomplete = IntegerColumnPartials::<1, 1>::new(1, 4, 1).unwrap();
        incomplete.append(0, &[&[9]]).unwrap();
        assert!(matches!(incomplete.finish_bf16(16), Err(Error::Incomplete)));
    }
}
