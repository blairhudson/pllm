//! Checked integer enclosures. Numeric data only; carries no source or request authority.

use super::Error;
use zeroize::Zeroize;

#[derive(Clone, Copy, Default)]
pub struct IntegerInterval {
    lower: i64,
    upper: i64,
}

impl IntegerInterval {
    /// Dot-product enclosure if positive coefficients sum to `positive`,
    /// negative coefficients sum to `negative`, and every input is in `[low, high]`.
    pub fn from_signed_sums(
        positive: i64,
        negative: i64,
        low: i64,
        high: i64,
    ) -> Result<Self, Error> {
        if positive < 0 || negative > 0 || low > high {
            return Err(Error::IntegerRange);
        }
        let endpoint = |p, n| {
            positive
                .checked_mul(p)?
                .checked_add(negative.checked_mul(n)?)
        };
        Ok(Self {
            lower: endpoint(low, high).ok_or(Error::IntegerRange)?,
            upper: endpoint(high, low).ok_or(Error::IntegerRange)?,
        })
    }

    pub fn checked_add(self, other: Self) -> Result<Self, Error> {
        Ok(Self {
            lower: self
                .lower
                .checked_add(other.lower)
                .ok_or(Error::IntegerRange)?,
            upper: self
                .upper
                .checked_add(other.upper)
                .ok_or(Error::IntegerRange)?,
        })
    }

    pub fn max_abs(self) -> u64 {
        self.lower.unsigned_abs().max(self.upper.unsigned_abs())
    }

    pub fn contains(self, value: i64) -> bool {
        (self.lower..=self.upper).contains(&value)
    }
}

impl Zeroize for IntegerInterval {
    fn zeroize(&mut self) {
        self.lower.zeroize();
        self.upper.zeroize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_products_compose_exact_endpoints_and_reject_overflow() {
        let pair = IntegerInterval::from_signed_sums(3, -5, -2, 9).unwrap();
        let sum = pair
            .checked_add(IntegerInterval::from_signed_sums(2, 0, 7, 7).unwrap())
            .unwrap();
        assert_eq!((sum.lower, sum.upper), (-37, 51));
        assert!(sum.contains(-37) && sum.contains(51));
        assert!(!sum.contains(-38) && !sum.contains(52));
        assert_eq!(sum.max_abs(), 51);
        assert!(IntegerInterval::from_signed_sums(2, 0, 0, i64::MAX).is_err());
        assert!(IntegerInterval::from_signed_sums(1, -1, i64::MIN, i64::MAX).is_err());
        let largest = IntegerInterval::from_signed_sums(i64::MAX, 0, 1, 1).unwrap();
        assert!(largest.checked_add(pair).is_err());
        assert!(IntegerInterval::from_signed_sums(-1, 0, 0, 1).is_err());
        assert!(IntegerInterval::from_signed_sums(0, 1, 0, 1).is_err());
        assert!(IntegerInterval::from_signed_sums(1, 0, 1, 0).is_err());
    }
}
