//! Bounded scheduling for ordered, independent work with the same round shape.

use std::ops::Range;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Limits {
    max_items: usize,
    max_live_bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Capacity;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Batch {
    pub items: Range<usize>,
    pub live_bytes: usize,
}

impl Limits {
    pub fn new(max_items: usize, max_live_bytes: usize) -> Result<Self, Capacity> {
        if max_items == 0 || max_live_bytes == 0 {
            return Err(Capacity);
        }
        Ok(Self {
            max_items,
            max_live_bytes,
        })
    }

    /// Admit the next ordered prefix. Each quote must bound all storage that
    /// stays live for the item during the round, including transport buffers.
    /// Callers retain ownership of work, sequencing, barriers and failures.
    pub fn next(
        self,
        remaining: Range<usize>,
        mut live_bytes: impl FnMut(usize) -> Result<usize, Capacity>,
    ) -> Result<Option<Batch>, Capacity> {
        if remaining.is_empty() {
            return Ok(None);
        }
        let start = remaining.start;
        let mut batch = Batch {
            items: start..start,
            live_bytes: 0,
        };
        for index in remaining.take(self.max_items) {
            let bytes = live_bytes(index)?;
            if bytes == 0 {
                return Err(Capacity);
            }
            if bytes > self.max_live_bytes - batch.live_bytes {
                break;
            }
            batch.live_bytes += bytes;
            batch.items.end = index + 1;
        }
        if batch.items.is_empty() {
            return Err(Capacity);
        }
        Ok(Some(batch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_batch_checks_count_storage_and_tail_independently() {
        let limits = Limits::new(2, 10).unwrap();
        let next = |range| limits.next(range, |i| Ok([4, 6, 9, 2, 1, 1][i]));
        assert_eq!(next(0..6).unwrap().unwrap().items, 0..2);
        assert_eq!(next(2..6).unwrap().unwrap().items, 2..3);
        assert_eq!(next(3..6).unwrap().unwrap().items, 3..5);
        assert_eq!(next(5..6).unwrap().unwrap().items, 5..6);
        assert_eq!(next(6..6), Ok(None));
        assert_eq!(limits.next(0..1, |_| Ok(usize::MAX)), Err(Capacity));
        assert_eq!(limits.next(0..1, |_| Ok(0)), Err(Capacity));
    }
}
