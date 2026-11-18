//! Dormant bounded segment experiment; no source, admission, work-cap or compiler claim.
use super::*;

const MAGNITUDE: u64 = 1 << 40;

// Every product is checked during compilation, using the actual full-scan
// limits. Prefixes are nonnegative and bounded by these complete totals. No
// caller proof, mutable-inner alias, live conversion or row-only start exists.
const fn proof_product(a: u128, b: u128) -> u128 {
    match a.checked_mul(b) {
        Some(product) => product,
        None => panic!("bounded full scan proof overflow"),
    }
}
const _: () = {
    assert!(MAGNITUDE <= i64::MAX as u64);
    let square = proof_product(MAGNITUDE as u128, MAGNITUDE as u128);
    let _row_l1 = proof_product(MAX_COLUMNS as u128, MAGNITUDE as u128);
    let _column_l1 = proof_product(MAX_ROWS as u128, MAGNITUDE as u128);
    let row_energy = proof_product(MAX_COLUMNS as u128, square);
    let _block_frobenius = proof_product(MAX_ROWS as u128, row_energy);
};

pub struct BoundedMatrixScan(Option<Pending>);

impl BoundedMatrixScan {
    pub fn new(rows: usize, columns: usize, payload_limit: usize) -> Result<Self, Error> {
        // The only starting path is the existing fallible full constructor.
        let scan = MatrixScan::new(rows, columns, payload_limit)?;
        Ok(Self(scan.0))
    }

    #[cfg(test)]
    matrix_scan_append!(bounded, pub(self));

    #[cfg(test)]
    fn cancel(&mut self) {
        self.0 = None;
    }

    pub fn finish(self) -> Result<MatrixCertificate, Error> {
        MatrixScan(self.0).finish()
    }
}

// Callbacks and tests stay outside this trusted child. Private fields prevent
// callers from changing the backing loan, extent, or sticky refusal.
mod segment {
    use super::{BoundedMatrixScan, Error, Pending, MAGNITUDE};

    impl BoundedMatrixScan {
        // Dormant ownership witness only: no routing, pricing, signing authority,
        // allocator or physical-close claim. The actual owner leaves self before
        // validation or callback; every non-commit exit drops that stack owner.
        pub fn with_segment<E, F>(&mut self, local: usize, words: usize, f: F)
            -> Result<i64, SegmentError<E>>
        where
            F: for<'w> FnOnce(&mut Window<'w>) -> Result<i64, E>,
        {
            let mut pending = self.0.take().ok_or(SegmentError::Scan(Error::Retired))?;
            let end = local.checked_add(words).ok_or(SegmentError::Scan(Error::Shape))?;
            if words == 0 || local != pending.offset || end > pending.rows * pending.width {
                return Err(SegmentError::Scan(Error::Shape));
            }
            let mut window = Window { pending: &mut pending, end, refusal: None };
            let effect = f(&mut window);
            // A caught push refusal cannot be erased by Ok, another push, or an
            // effect error. Otherwise effect failure precedes short detection.
            if let Some(error) = window.refusal {
                return Err(SegmentError::Scan(error));
            }
            let result = effect.map_err(SegmentError::Effect)?;
            if window.pending.offset != end {
                return Err(SegmentError::Scan(Error::Shape));
            }
            self.0 = Some(pending);
            Ok(result)
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum SegmentError<E> {
        Scan(Error),
        Effect(E),
    }

    // Callback receives no owner, mutable-inner accessor, or finish/restore path.
    // Lifetime-quantified loan cannot be returned in the fixed i64 result.
    pub struct Window<'w> {
        pending: &'w mut Pending,
        end: usize,
        refusal: Option<Error>,
    }

    impl Window<'_> {
        pub fn push(&mut self, value: i64) -> Result<(), Error> {
            if let Some(error) = self.refusal {
                return Err(error);
            }
            // Extent before magnitude, including the first excess word.
            let error = if self.pending.offset >= self.end {
                Some(Error::Shape)
            } else if value.unsigned_abs() > MAGNITUDE {
                Some(Error::Bounds)
            } else {
                None
            };
            if let Some(error) = error {
                self.refusal = Some(error);
                return Err(error);
            }
            let magnitude = u128::from(value.unsigned_abs());
            let pending = &mut *self.pending;
            matrix_scan_accumulate!(bounded, pending, magnitude);
            Ok(())
        }
    }
}

pub use segment::{SegmentError, Window};

#[cfg(test)]
#[path = "integer_bounds_bounded_tests.rs"]
mod integer_bounds_bounded_tests;
