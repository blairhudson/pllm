//! Test-only exact-capacity flat storage, with no admission or pricing authority.

use super::{Error, ExactBuffer, Usage, heapsort, lower_bound_by};

#[cfg(test)]
#[path = "bounded_index_flat_registry_vacant_quote.rs"]
mod vacant_quote;

// Structural telemetry, not charged work or a production admission contract.
// Release is the explicit incoming String drop endpoint, not allocator tracing:
// capacity 0 has no backing; nonzero capacity releases that byte allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MutationEvent {
    RowProbe(usize),
    ComparatorCall,
    BytePair,
    Mismatch,
    LengthTerminal,
    Vacant(usize),
    Duplicate(usize),
    FullMiss,
    Swap(usize, usize),
    IncomingKeyReleased { capacity: usize },
}

pub(crate) mod initialized_pairs {
    use super::{MutationEvent, Usage};
    use std::cmp::Ordering;

    // One entry event plus one event per compared byte pair, stopping at the
    // first mismatch. Equal/prefix inputs inspect exactly min(a.len(), b.len())
    // pairs; every call costs <= min lengths + 1. UTF-8 is compared as bytes,
    // without normalization, scalar decoding, or an opaque string Ord call.
    // Usage is a logical event counter only. Caller must prove aggregate u128
    // bounds before entry; cursor/control ABI, allocator/native frames, borrowed
    // inputs, telemetry and any eventual typed work census are NOT priced here.
    pub(crate) fn compare(a: &str, b: &str, usage: &mut Usage) -> Ordering {
        usage.step();
        let a = a.as_bytes();
        let b = b.as_bytes();
        for index in 0..a.len().min(b.len()) {
            usage.step();
            let order = a[index].cmp(&b[index]);
            if !order.is_eq() { return order; }
        }
        a.len().cmp(&b.len())
    }

    // Dormant sorted-mutation telemetry mirrors the pinned legacy comparator.
    // Focused parity tests check ordering and the unchanged Usage convention.
    pub(crate) fn compare_observed(
        a: &str, b: &str, usage: &mut Usage, emit: &mut impl FnMut(MutationEvent),
    ) -> Ordering {
        emit(MutationEvent::ComparatorCall);
        usage.step();
        let a = a.as_bytes();
        let b = b.as_bytes();
        for index in 0..a.len().min(b.len()) {
            usage.step();
            emit(MutationEvent::BytePair);
            let order = a[index].cmp(&b[index]);
            if !order.is_eq() {
                emit(MutationEvent::Mismatch);
                return order;
            }
        }
        emit(MutationEvent::LengthTerminal);
        a.len().cmp(&b.len())
    }

    // Initialized rows only. At most rows.len() comparisons, first equal ordinal
    // wins, and no extra lookup at commit. Total byte events <= visited*(L+1)
    // when both names have certified byte bound L. Empty scan has zero events.
    pub(crate) fn first_equal<V>(
        rows: &[(String, V)], name: &str, usage: &mut Usage,
    ) -> Option<usize> {
        for (index, (stored, _)) in rows.iter().enumerate() {
            usage.comparisons += 1;
            if compare(stored, name, usage).is_eq() { return Some(index); }
        }
        None
    }

    // Guard before taking incoming ownership. No growth, search, or retirement
    // hook hidden here; on guard failure incoming remains installed in caller.
    pub(crate) fn push_from<T>(rows: &mut Vec<T>, incoming: &mut Option<T>) {
        assert!(rows.len() < rows.capacity());
        rows.push(incoming.take().expect("staged initialized row"));
    }
}

pub(crate) struct FlatRegistry<V> {
    rows: Vec<(String, V)>,
}

pub(crate) struct SortedRegistry<V> {
    rows: Vec<(String, V)>,
}

impl<V> FlatRegistry<V> {
    pub(crate) fn new(capacity: usize) -> Result<Self, Error> {
        let rows = ExactBuffer::new(capacity)?.into_initialized_vec();
        if !rows.is_empty() || rows.capacity() != capacity {
            return Err(Error::Capacity);
        }
        Ok(Self { rows })
    }

    /// `Some(ordinal)` reports the first stored row; `None` means appended.
    /// A hit or capacity refusal leaves `incoming` untouched, even at capacity.
    pub(crate) fn append_unique(
        &mut self,
        incoming: &mut Option<(String, V)>,
        usage: &mut Usage,
    ) -> Result<Option<usize>, Error> {
        let name = &incoming.as_ref().expect("incoming row").0;
        if let Some(index) = initialized_pairs::first_equal(&self.rows, name, usage) {
            return Ok(Some(index));
        }
        if self.rows.len() == self.rows.capacity() {
            return Err(Error::Capacity);
        }
        initialized_pairs::push_from(&mut self.rows, incoming);
        Ok(None)
    }

    pub(crate) fn value(&self, ordinal: usize) -> Option<&V> {
        self.rows.get(ordinal).map(|row| &row.1)
    }

    pub(crate) fn order(mut self, usage: &mut Usage) -> SortedRegistry<V> {
        heapsort(&mut self.rows, usage, |a, b, usage| {
            initialized_pairs::compare(&a.0, &b.0, usage)
        });
        SortedRegistry { rows: self.rows }
    }
}

impl<V> SortedRegistry<V> {
    #[cfg(test)]
    pub(crate) fn new(capacity: usize) -> Result<Self, Error> {
        let rows = ExactBuffer::new(capacity)?.into_initialized_vec();
        if !rows.is_empty() || rows.capacity() != capacity {
            return Err(Error::Capacity);
        }
        Ok(Self { rows })
    }

    /// Test-only sorted-prefix mutation, not a production tree mutation model.
    /// A duplicate retains the first key, installs the new value, and explicitly
    /// retires the incoming key before returning the displaced value to caller.
    /// A full miss leaves both owners untouched; no clone or growth is required.
    #[cfg(test)]
    pub(crate) fn insert(
        &mut self,
        incoming: &mut Option<(String, V)>,
        usage: &mut Usage,
    ) -> Result<Option<V>, Error> {
        self.insert_observed(incoming, usage, &mut |_| {})
    }

    #[cfg(test)]
    pub(crate) fn insert_observed(
        &mut self,
        incoming: &mut Option<(String, V)>,
        usage: &mut Usage,
        emit: &mut impl FnMut(MutationEvent),
    ) -> Result<Option<V>, Error> {
        let name = &incoming.as_ref().expect("incoming row").0;
        let mut rank = self.rows.len();
        let mut occupied = false;
        for (index, (stored, _)) in self.rows.iter().enumerate() {
            emit(MutationEvent::RowProbe(index));
            usage.comparisons += 1;
            let order = initialized_pairs::compare_observed(stored, name, usage, emit);
            if !order.is_lt() {
                rank = index;
                occupied = order.is_eq();
                break;
            }
        }
        if occupied {
            emit(MutationEvent::Duplicate(rank));
            let (key, value) = incoming.take().expect("staged initialized row");
            let displaced = std::mem::replace(&mut self.rows[rank].1, value);
            let capacity = key.capacity();
            drop(key);
            emit(MutationEvent::IncomingKeyReleased { capacity });
            return Ok(Some(displaced));
        }
        if self.rows.len() == self.rows.capacity() {
            emit(MutationEvent::FullMiss);
            return Err(Error::Capacity);
        }
        initialized_pairs::push_from(&mut self.rows, incoming);
        emit(MutationEvent::Vacant(rank));
        let mut index = self.rows.len() - 1;
        while index > rank {
            self.rows.swap(index - 1, index);
            emit(MutationEvent::Swap(index - 1, index));
            usage.step();
            index -= 1;
        }
        Ok(None)
    }

    pub(crate) fn rows(&self) -> &[(String, V)] {
        &self.rows
    }

    pub(crate) fn capacity(&self) -> usize {
        self.rows.capacity()
    }

    // Lower bound alone is not membership: probe equality even on interior miss.
    pub(crate) fn get(&self, name: &str, usage: &mut Usage) -> Option<&V> {
        let index = lower_bound_by(&self.rows, |row| {
            usage.comparisons += 1;
            initialized_pairs::compare(&row.0, name, usage)
        });
        let row = self.rows.get(index)?;
        usage.comparisons += 1;
        initialized_pairs::compare(&row.0, name, usage).is_eq().then_some(&row.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_byte_comparator_matches_str_order_and_raw_prefix_oracle() {
        use MutationEvent::*;
        for a in ["", "a", "ab", "abcdefx", "abcdefy", "é", "ê", "éa", "🦀"] {
            for b in ["", "a", "ab", "abcdefx", "abcdefy", "é", "ê", "éa", "🦀"] {
                let mut events = Vec::new();
                let mut usage = Usage::default();
                let order = initialized_pairs::compare_observed(a, b, &mut usage,
                    &mut |event| events.push(event));
                assert_eq!(order, a.cmp(b), "{a:?} vs {b:?}");
                let prefix = a.bytes().zip(b.bytes()).take_while(|(a, b)| a == b).count();
                let mismatch = prefix < a.len().min(b.len());
                let pairs = prefix + usize::from(mismatch);
                let mut expected = vec![ComparatorCall];
                expected.extend(std::iter::repeat_n(BytePair, pairs));
                expected.push(if mismatch { Mismatch } else { LengthTerminal });
                assert_eq!(events, expected);
                assert_eq!(usage.work, 1 + pairs as u128);
                assert_eq!(usage.comparisons, 0);
                let mut legacy = Usage::default();
                assert_eq!(initialized_pairs::compare(a, b, &mut legacy), order);
                assert_eq!(legacy, usage);
            }
        }
    }

    #[test]
    fn mutation_events_cover_ranks_full_miss_and_string_release_classes() {
        use MutationEvent::*;
        let mut registry = SortedRegistry::new(4).unwrap();
        let mut usage = Usage::default();
        for (key, rank, swaps) in [("m", 0, 0), ("z", 1, 0), ("a", 0, 2), ("n", 2, 1)] {
            let mut events = Vec::new();
            assert_eq!(registry.insert_observed(&mut Some((key.into(), ())), &mut usage,
                &mut |event| events.push(event)), Ok(None));
            assert!(events.contains(&Vacant(rank)));
            assert_eq!(events.iter().filter(|e| matches!(e, Swap(..))).count(), swaps);
            assert_eq!(events.iter().filter(|e| matches!(e, RowProbe(_))).count(),
                events.iter().filter(|e| **e == ComparatorCall).count());
        }
        let mut events = Vec::new();
        let mut incoming = Some(("b".to_owned(), ()));
        let before = incoming.as_ref().unwrap().0.as_ptr();
        assert_eq!(registry.insert_observed(&mut incoming, &mut usage,
            &mut |event| events.push(event)), Err(Error::Capacity));
        assert_eq!(incoming.as_ref().unwrap().0.as_ptr(), before);
        assert_eq!(events, [
            RowProbe(0), ComparatorCall, BytePair, Mismatch,
            RowProbe(1), ComparatorCall, BytePair, Mismatch, FullMiss,
        ]);
        for key in ["a", "n", "z"] {
            let mut incoming = String::with_capacity(17);
            incoming.push_str(key);
            let mut events = Vec::new();
            assert_eq!(registry.insert_observed(&mut Some((incoming, ())), &mut usage,
                &mut |event| events.push(event)), Ok(Some(())));
            assert!(matches!(events[events.len() - 2], Duplicate(_)));
            assert_eq!(events.last(), Some(&IncomingKeyReleased { capacity: 17 }));
        }
        let mut empty = SortedRegistry::new(1).unwrap();
        empty.insert(&mut Some((String::new(), ())), &mut usage).unwrap();
        let mut events = Vec::new();
        empty.insert_observed(&mut Some((String::new(), ())), &mut usage,
            &mut |event| events.push(event)).unwrap();
        assert_eq!(events, [RowProbe(0), ComparatorCall, LengthTerminal, Duplicate(0),
            IncomingKeyReleased { capacity: 0 }]);
    }

    #[test]
    fn sorted_prefix_mutation_moves_owned_values_and_refuses_full_miss_intact() {
        use std::{cell::Cell, rc::Rc};

        // Deliberately not Clone: displaced and retained values have one owner.
        struct Value(u8, Rc<Cell<usize>>);
        impl Drop for Value {
            fn drop(&mut self) { self.1.set(self.1.get() + 1); }
        }
        let drops = Rc::new(Cell::new(0));
        let mut sorted = SortedRegistry::new(3).unwrap();
        let backing = sorted.rows.as_ptr();
        let mut usage = Usage::default();
        for (key, value, expected_keys, comparisons, work) in [
            ("m", 1, vec!["m"], 0, 0),
            ("z", 2, vec!["m", "z"], 1, 2),
            ("a", 3, vec!["a", "m", "z"], 1, 4),
        ] {
            let before = usage;
            let mut incoming = Some((key.to_owned(), Value(value, drops.clone())));
            assert!(sorted.insert(&mut incoming, &mut usage).unwrap().is_none());
            assert!(incoming.is_none());
            assert_eq!(sorted.rows.iter().map(|row| row.0.as_str()).collect::<Vec<_>>(),
                expected_keys);
            assert_eq!(usage.comparisons - before.comparisons, comparisons);
            // Single-byte comparisons cost two; only adjacent swaps add work.
            assert_eq!(usage.work - before.work, work);
            assert_eq!(sorted.rows.as_ptr(), backing);
            assert_eq!(sorted.capacity(), 3);
            assert_eq!(drops.get(), 0);
        }
        let slots = sorted.rows.iter().map(|(key, value)| (key.as_ptr(), value.0))
            .collect::<Vec<_>>();
        let mut incoming = Some(("b".to_owned(), Value(4, drops.clone())));
        let incoming_backing = incoming.as_ref().unwrap().0.as_ptr();
        assert!(matches!(sorted.insert(&mut incoming, &mut usage), Err(Error::Capacity)));
        assert_eq!(incoming.as_ref().unwrap().0.as_ptr(), incoming_backing);
        assert_eq!(incoming.as_ref().unwrap().1.0, 4);
        assert_eq!(sorted.rows.as_ptr(), backing);
        assert_eq!(sorted.capacity(), 3);
        assert_eq!(sorted.rows.iter().map(|(key, value)| (key.as_ptr(), value.0))
            .collect::<Vec<_>>(), slots);
        assert_eq!(drops.get(), 0);
        drop(incoming);

        for (index, key, value) in [(0, "a", 3), (1, "m", 1), (2, "z", 2)] {
            let mut incoming = Some((key.to_owned(), Value(value + 10, drops.clone())));
            assert_ne!(incoming.as_ref().unwrap().0.as_ptr(), slots[index].0);
            let displaced = sorted.insert(&mut incoming, &mut usage).unwrap().unwrap();
            assert!(incoming.is_none());
            assert_eq!(displaced.0, value);
            assert_eq!(drops.get(), 1 + index);
            assert_eq!(sorted.rows[index].0.as_ptr(), slots[index].0);
            assert_eq!(sorted.rows[index].1.0, value + 10);
            assert_eq!(sorted.rows.as_ptr(), backing);
            assert_eq!(sorted.capacity(), 3);
            drop(displaced);
        }
        drop(sorted);
        assert_eq!(drops.get(), 7);
    }

    #[test]
    fn generic_unique_append_retains_first_key_and_value_without_growth() {
        let mut usage = Usage::default();
        let mut flat = FlatRegistry::new(3).unwrap();
        let backing = flat.rows.as_ptr();
        let first = String::from("middle");
        let key_backing = first.as_ptr();
        let mut incoming = Some((first, 17));
        assert_eq!(flat.append_unique(&mut incoming, &mut usage), Ok(None));
        assert!(incoming.is_none());
        for (key, value) in [("z", 23), ("a", 7), ("middle", 99)] {
            let mut incoming = Some((key.to_owned(), value));
            assert_eq!(
                flat.append_unique(&mut incoming, &mut usage),
                Ok((key == "middle").then_some(0))
            );
            assert_eq!(incoming.is_some(), key == "middle");
            assert_eq!(flat.rows.as_ptr(), backing);
            assert_eq!(flat.rows.capacity(), 3);
        }
        assert_eq!(flat.rows[0].0.as_ptr(), key_backing);
        assert_eq!(flat.value(0), Some(&17));
        assert_eq!(flat.value(3), None);
        let mut refused = Some(("new".to_owned(), 42));
        assert_eq!(flat.append_unique(&mut refused, &mut usage), Err(Error::Capacity));
        assert_eq!(refused.as_ref().unwrap().0, "new");
        assert_eq!(flat.rows.len(), 3);
        let sorted = flat.order(&mut usage);
        assert_eq!(sorted.rows().as_ptr(), backing);
        assert_eq!(sorted.capacity(), 3);
        for (query, expected) in [("a", Some(&7)), ("middle", Some(&17)), ("z", Some(&23)),
            ("b", None), ("", None), ("zz", None)] {
            assert_eq!(sorted.get(query, &mut usage), expected);
        }
        assert_eq!(sorted.rows()[1].0.as_ptr(), key_backing);
    }

    #[test]
    fn empty_registry_refuses_growth_and_borrowed_lookup_misses() {
        let mut usage = Usage::default();
        let mut sorted = SortedRegistry::<()>::new(0).unwrap();
        let mut incoming = Some(("x".to_owned(), ()));
        let key_backing = incoming.as_ref().unwrap().0.as_ptr();
        assert_eq!(sorted.insert(&mut incoming, &mut usage), Err(Error::Capacity));
        assert_eq!(incoming.as_ref().unwrap().0.as_ptr(), key_backing);
        assert!(sorted.rows().is_empty());
        assert_eq!(sorted.capacity(), 0);
        assert_eq!(usage, Usage::default());
        let mut flat = FlatRegistry::<()>::new(0).unwrap();
        assert_eq!(flat.append_unique(&mut Some(("x".into(), ())), &mut usage),
            Err(Error::Capacity));
        let sorted = flat.order(&mut usage);
        assert_eq!(sorted.get("x", &mut usage), None);
        assert_eq!(sorted.capacity(), 0);
    }
}
