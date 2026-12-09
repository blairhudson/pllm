//! Consuming, allocation-free reply fixation for one bounded pass.
//!
//! The caller binds ordinals to its immutable schedule and supplies the
//! protocol-specific validation and owned copy. This module holds the fixed
//! values privately until every ordinal is present. It does not verify
//! equations or authorize publication.

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum FixationError {
    Order,
    Incomplete,
}

pub(crate) struct OrderedReplies<T, const N: usize> {
    fixed: [Option<T>; N],
    next: usize,
}

impl<T, const N: usize> OrderedReplies<T, N> {
    pub(crate) fn new() -> Self {
        Self {
            fixed: std::array::from_fn(|_| None),
            next: 0,
        }
    }

    /// Fix a reply exactly once, in order. Invalid ordinals never call `fix`.
    /// Failure consumes and drops the entire prefix, including on unwind.
    pub(crate) fn try_fix<E: From<FixationError>>(
        mut self,
        ordinal: usize,
        fix: impl FnOnce(usize) -> Result<T, E>,
    ) -> Result<Self, E> {
        if ordinal != self.next || ordinal >= N {
            return Err(FixationError::Order.into());
        }
        self.fixed[ordinal] = Some(fix(ordinal)?);
        self.next += 1;
        Ok(self)
    }

    /// Consume the complete pass before entering the next protocol phase.
    pub(crate) fn finish(self) -> Result<[T; N], FixationError> {
        if N == 0 || self.next != N {
            return Err(FixationError::Incomplete);
        }
        Ok(self
            .fixed
            .map(|value| value.expect("complete fixed prefix")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn releases_values_only_when_the_whole_pass_is_fixed() {
        let prefix = OrderedReplies::<_, 3>::new()
            .try_fix::<FixationError>(0, |_| Ok(17))
            .unwrap()
            .try_fix::<FixationError>(1, |_| Ok(23))
            .unwrap();
        let complete = prefix.try_fix::<FixationError>(2, |_| Ok(31)).unwrap();
        assert_eq!(complete.finish(), Ok([17, 23, 31]));
        assert_eq!(
            OrderedReplies::<(), 0>::new().finish(),
            Err(FixationError::Incomplete)
        );
    }

    struct Reply<'a>(&'a Cell<usize>);

    impl Drop for Reply<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    fn invalid_ordinals_drop_prefix_without_calling_fixation() {
        for ordinal in [0, 2, usize::MAX] {
            let drops = Cell::new(0);
            let prefix = OrderedReplies::<_, 3>::new()
                .try_fix::<FixationError>(0, |_| Ok(Reply(&drops)))
                .unwrap();
            assert!(matches!(
                prefix.try_fix::<FixationError>(ordinal, |_| panic!("out of order")),
                Err(FixationError::Order)
            ));
            assert_eq!(drops.get(), 1);
        }
    }

    #[test]
    fn incomplete_or_failed_fixation_drops_owned_prefix() {
        let drops = Cell::new(0);
        let prefix = || {
            OrderedReplies::<_, 3>::new()
                .try_fix::<FixationError>(0, |_| Ok(Reply(&drops)))
                .unwrap()
        };
        assert!(matches!(prefix().finish(), Err(FixationError::Incomplete)));
        assert_eq!(drops.get(), 1);
        assert!(matches!(
            prefix().try_fix(1, |_| Err(FixationError::Incomplete)),
            Err(FixationError::Incomplete)
        ));
        assert_eq!(drops.get(), 2);
    }
}
