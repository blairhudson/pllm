//! Test harness only. Replay, root-span geometry, index storage, and retained
//! root lookup are separate witnesses. None discounts C9 or pays for reading or
//! decoding key bytes during member selection. No production API, lexical owner,
//! or Manifest deserializer.
use super::*;
use super::super::{factory, wide_mul, Frame, Kind, ScanObservation, DEPTH};
use crate::logical_quote::QuoteError;
use pllm_garble::shared_allocation::ExternalCharge;
use std::{
    alloc::Layout,
    cmp::Ordering,
    mem::{ManuallyDrop, MaybeUninit},
    ptr::NonNull,
};

pub(crate) enum Step<'a> {
    Member(&'a str),
    Index(usize),
}

/// Borrows the genuine owner, never a pointer to a Value before it moves.
pub(crate) struct Witness<'a> {
    owner: &'a ImportedValue,
    spans: Vec<Span>,
}

/// Replay storage only. Field order keeps the guard live through span drop.
pub(crate) struct ChargedWitness<'a> {
    witness: Witness<'a>,
    _storage: ExternalCharge<'a>,
}

const REPLAY_CONTROL_TERMS: usize = 22;
// Metadata, checked control terms, fold setup/end, layout/doubling/add,
// checked R arithmetic, second debit attempt, quote return.
const REPLAY_QUOTE_WORK: u128 = 1 + REPLAY_CONTROL_TERMS as u128 + 1 + 3 + 3 + 1 + 1;

const MANIFEST_ROOT_NAMES: [&str; 2] = ["tensors", "norms"];
// Retained metadata, evaluator dispatch, tariff match, 11 checked ops/matches,
// u64 check/narrow/return, evaluator result/widening, second pay, result endpoint.
const ROOT_GET_QUOTE_WORK: u128 = 6 + 1 + 1 + 22 + 3 + 2 + 7 + 1;

// Fixed part of the replay tariff. S is the number of physical spans.
const REPLAY_FIXED_WORK: u128 =
    8 // guard: budget, guard size, checked sum, logical reserve, peak, lease, wrap, result
    + 3 // replay setup: raw owner, counts, dispatch to shared replay
    + 3 // construction layout checks: replay, adapter, core
    + 5 // replay factory, adapter factory, backing request, pointer check, owner install
    + 1 // init loop end (plus 5S: loop advance/EMPTY, plan-input push/result,
        // adapter push/error map, core slot/bounds decision, write/prefix increment)
    + 5 // finish: completeness, suppress prefix drop, take backing, Box, Vec
    + 4 // scanner: prepaid meter, observation setup, scanner setup, cleanup (plus 2*DEPTH slots)
    + 4 // handoff: replay Vec, Witness assembly, ChargedWitness assembly, result
    + 5; // retirement: span owner/backing, guard/lease/byte release (plus S logical span retirements)

impl<'a> ChargedWitness<'a> {
    pub(crate) fn payload_bytes(owner: &ImportedValue) -> Result<usize, Error> {
        Self::replay_layout_bytes(owner.counts().spans)
    }

    fn replay_layout_bytes(spans: usize) -> Result<usize, Error> {
        type Buffer = ExactBuffer<Span>;
        type CoreBuffer = pllm_core::exact_buffer::ExactBuffer<Span>;
        type CoreError = pllm_core::exact_buffer::Error;
        type BufferError = crate::bounded_index::Error;
        // One exact allocation: initialization, Box finish and Vec transfer
        // share the backing. Sum logical controls without claiming reuse across
        // calls, failure cleanup or return moves. No machine stack/allocator
        // internals. This stops at the Witness, before any selection or decode.
        let controls: [usize; REPLAY_CONTROL_TERMS] = [
            // replay / replay_policy and Scanner::run_with_observation
            size_of::<(&OwnedCharged<Vec<u8>>, Limits, SourceCounts)>(),
            size_of::<(&[u8], Option<&mut [Span]>, Meter)>(),
            size_of::<(Option<&mut ScanObservation>, Option<&mut SourceCounts>)>(),
            size_of::<Scanner<'_, '_, '_>>(),
            size_of::<[Frame; DEPTH]>(), // scanner initialization source
            size_of::<Result<SourceCounts, Error>>(),
            // Iterative grammar: one current frame and one active value/key
            // branch. Include emit/escape/number helper operands and endpoints.
            size_of::<(Frame, Kind, Span, Span, std::ops::Range<usize>)>(),
            size_of::<([usize; 8], [u128; 4], [u8; 8], [u16; 3], u32, Option<char>)>(),
            size_of::<(Result<Option<u8>, Error>, Result<u8, Error>, Result<u16, Error>)>(),
            size_of::<(Result<(), Error>, Result<usize, Error>, Result<u128, Error>)>(),
            // exact / push / finish, including the shared buffer adapter,
            // initialization refusal, Box transfer and the resulting Vec.
            size_of::<(Layout, Result<Layout, std::alloc::LayoutError>, Result<usize, BufferError>)>(),
            size_of::<(NonNull<MaybeUninit<Span>>, *mut [MaybeUninit<Span>], usize)>(),
            size_of::<(usize, Option<usize>, Option<usize>)>(), // factory snapshot
            size_of::<(Buffer, CoreBuffer, ManuallyDrop<CoreBuffer>, Box<[MaybeUninit<Span>]>)>(),
            size_of::<(Result<Buffer, Error>, Result<Buffer, BufferError>, Result<CoreBuffer, CoreError>)>(),
            size_of::<(Result<(), BufferError>, Result<(), Span>)>(),
            size_of::<(Box<[Span]>, Result<Box<[Span]>, BufferError>, Result<Box<[Span]>, CoreError>)>(),
            size_of::<(Vec<Span>, Result<Vec<Span>, Error>)>(),
            // Admission, witness assembly, and both result endpoints. Charge
            // the resident guard once via charge_external, not as payload.
            size_of::<(&ImportedValue, &Budget, Result<ExternalCharge<'_>, NativeError>)>(),
            size_of::<Result<Witness<'_>, Error>>(),
            size_of::<Result<ChargedWitness<'_>, Error>>(),
            size_of::<ChargedWitness<'_>>() - size_of::<ExternalCharge<'_>>(),
        ];
        let controls = controls.into_iter().try_fold(0, add)?;
        let spans = layout_bytes::<Span>(spans).map_err(|_| Error::Overflow)?;
        // Full origin/destination control sets; never two copies of backing.
        add(spans, super::super::mul(controls, 2)?)
    }

    pub(crate) fn new(owner: &'a ImportedValue, limits: Limits) -> Result<Self, Error> {
        Self::new_with_layout(owner, limits, Self::payload_bytes(owner)?)
    }

    /// Checked payload and replay-through-retirement work. Computing this quote
    /// (including layout) and narrowing its work are outside the replay bound.
    pub(crate) fn quote_replay(owner: &ImportedValue) -> Result<(usize, u128), Error> {
        let counts = owner.counts();
        let payload = Self::replay_layout_bytes(counts.spans)?;
        let span_work = wide_mul(counts.spans as u128, 6)?;
        let replay_work = wide_add(counts.scan_work, span_work)?;
        let replay_work = wide_add(replay_work, 2 * DEPTH as u128 + REPLAY_FIXED_WORK)?;
        Ok((payload, replay_work))
    }

    fn new_metered(owner: &'a ImportedValue, limits: Limits, meter: &mut Meter) -> Result<Self, Error> {
        // The caller's already-used work stays used. The first pay's own
        // controls are outside this quote; neither debit draws on the import.
        meter.pay(REPLAY_QUOTE_WORK)?;
        let (payload, replay_work) = Self::quote_replay(owner)?;
        meter.pay(replay_work)?;
        Self::new_with_layout(owner, limits, payload)
    }

    pub(crate) fn new_with_layout(owner: &'a ImportedValue, limits: Limits, payload: usize) -> Result<Self, Error> {
        // Work is a logical tariff, not CAS iterations, native allocator
        // internals, physical stack bytes, or extra scanner-body accounting.
        // Keep replay's original scan_work subcap; outer work is not scanner fuel.
        let storage = owner.budget().charge_external(payload)
            .map_err(Error::Native)?;
        // On error/unwind, replay destroys partial spans before storage drops.
        let witness = Witness::new(owner, limits)?;
        Ok(Self { witness, _storage: storage })
    }

    pub(crate) fn witness(&self) -> &Witness<'a> {
        &self.witness
    }

    fn manifest_root_members(
        &self,
        meter: &mut Meter,
        quote_literal_gets_only: impl FnOnce(u128, u128, u128, u128) -> Result<u64, QuoteError>,
        on_get: impl FnMut(),
    ) -> Result<([Option<Selected<'_>>; 2], KeyScan), Error> {
        self.witness().root().members_with(MANIFEST_ROOT_NAMES, |root| {
            // Local work only. P/G physical scan and escaped-key scratch precede
            // this seam. First pay controls, bind controls/observation and cache
            // publication are outside both slices. No original-ledger credit.
            meter.pay(ROOT_GET_QUOTE_WORK)?;
            let retained = match root.value.as_object() {
                Some(retained) => retained,
                None => return Err(Error::Schema),
            };
            let h = retained.len() as u128;
            // Both literal sites are priced even if a physical slot is absent.
            let lookup_work = match quote_literal_gets_only(1, h, 2, 12) {
                Ok(work) => work as u128,
                Err(QuoteError::Overflow) => return Err(Error::Overflow),
                Err(QuoteError::UnsupportedLayout) => return Err(Error::Schema),
            };
            meter.pay(lookup_work)?;
            Ok(())
        }, on_get)
    }
}

pub(crate) struct Leaf<'a> {
    value: &'a Value,
    raw: &'a [u8],
    kind: Kind,
}

impl Leaf<'_> {
    pub(crate) fn value(&self) -> &Value { self.value }

    /// Called only at the typed unsigned use. Never convert via f64/Number.
    pub(crate) fn u128(&self) -> Result<u128, Error> {
        if self.kind != Kind::Number || self.raw.is_empty()
            || !self.raw.iter().all(u8::is_ascii_digit)
        {
            return Err(Error::Schema);
        }
        self.raw.iter().try_fold(0_u128, |n, digit| {
            n.checked_mul(10).and_then(|n| n.checked_add(u128::from(digit - b'0')))
                .ok_or(Error::Overflow)
        })
    }
}

impl<'a> Witness<'a> {
    pub(crate) fn new(owner: &'a ImportedValue, limits: Limits) -> Result<Self, Error> {
        // Same immutable original, measured counts, scanner checks and replay.
        let spans = replay(owner.raw_owner(), owner.counts(), limits)?;
        Ok(Self { owner, spans })
    }

    pub(crate) fn imported(&self) -> &'a ImportedValue {
        self.owner
    }

    pub(crate) fn span_len_capacity(&self) -> (usize, usize) {
        (self.spans.len(), self.spans.capacity())
    }

    pub(crate) fn select(&self, path: &[Step<'_>]) -> Result<Option<Leaf<'a>>, Error> {
        let builder = Builder {
            raw: self.owner.raw(), spans: &self.spans,
            numeric: Cell::new(Meter { used: 0, limit: 0 }),
        };
        let mut node = 0;
        let mut value = self.owner.value();
        for step in path {
            let span = builder.span(node)?;
            let mut child = node + 1;
            match step {
                Step::Member(name) => {
                    if span.kind != Kind::Object { return Err(Error::Schema); }
                    let mut selected = None;
                    while child < span.next {
                        let next_value = builder.span(child)?.next;
                        // Existing decoder handles escapes and surrogate pairs.
                        // Skip whole subtrees, never search for matching leaves.
                        if builder.string(child)? == *name { selected = Some(next_value); }
                        child = builder.span(next_value)?.next;
                    }
                    let Some(selected) = selected else { return Ok(None); };
                    node = selected;
                    value = value.get(*name).ok_or(Error::Schema)?;
                }
                Step::Index(index) => {
                    if span.kind != Kind::Array { return Err(Error::Schema); }
                    if *index >= span.children { return Ok(None); }
                    for _ in 0..*index { child = builder.span(child)?.next; }
                    node = child;
                    value = value.get(*index).ok_or(Error::Schema)?;
                }
            }
        }
        let span = builder.span(node)?;
        Ok(Some(Leaf { value, raw: &self.owner.raw()[span.start..span.end], kind: span.kind }))
    }

    pub(crate) fn root(&self) -> Selected<'_> {
        Selected { witness: self, value: self.owner.value(), node: 0 }
    }
}

/// The retained value and its last physical span travel together. Callers can
/// inspect either, but cannot supply either half or rebind the handle.
#[derive(Clone, Copy)]
pub(crate) struct Selected<'w> {
    witness: &'w Witness<'w>,
    value: &'w Value,
    node: usize,
}

/// Observations for one direct-member scan, not a tariff or CPU measurement.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct KeyScan {
    pub(crate) visits: usize, // One per physical key, including overwritten aliases.
    pub(crate) encoded_bytes: usize, // Source key content once, excluding quotes.
    pub(crate) decoded_bytes: usize, // Decoded UTF-8 length once per key, borrowed or not.
    pub(crate) escaped_keys: usize, // Number passed to Builder::string.
    // Logical backing bound only: Builder::string allocates exactly this
    // key's decoded length, and its temporary drops before the next key.
    pub(crate) max_escaped_decoded_bytes: usize,
    pub(crate) comparisons: u128, // Explicit decoded-key vs slot/retained-key calls.
    pub(crate) compared_byte_pairs: u128, // Each pair tested, including the first mismatch.
}

impl KeyScan {
    fn compare(&mut self, left: &str, right: &str) -> Ordering {
        self.comparisons += 1;
        for (a, b) in left.bytes().zip(right.bytes()) {
            self.compared_byte_pairs += 1;
            match a.cmp(&b) {
                Ordering::Equal => (),
                order => return order,
            }
        }
        // Prefix length comparison is a key comparison, not another byte pair.
        left.len().cmp(&right.len())
    }
}

/// Post-replay, direct-root geometry only. These are physical source counts,
/// never retained-map cardinalities, scan observations used as quote authority,
/// or permission to decode/copy keys.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct ManifestRootGeometry {
    p: usize,  // Physical direct members, including overwritten aliases.
    e: usize,  // Encoded key-content bytes, excluding quotes.
    d: usize,  // Decoded UTF-8 key bytes.
    a: usize,  // Escaped direct keys.
    ea: usize, // Encoded bytes of escaped direct keys only.
    da: usize, // Decoded bytes of escaped direct keys only.
    m: usize,  // Maximum escaped-key decoded length.
}

// Local logical-event tariff, not native instructions or a later scan tariff.
// Entry: owner/root/span-count access and validation (8), checked bound/quote
// arithmetic and result branches (12), setup and debit handoff (12).
const ROOT_GEOMETRY_ENTRY_WORK: u128 = 8 + 12 + 12;
// Walk fixed events: builder/accumulator/cursor setup (4), terminal checks (4),
// result/retirement (4). Per physical pair: loop/key access/kind (4),
// checked content-length subtraction and decoded-length validation (6),
// P/E/D checked accumulation (6), escaped branch and A/Ea/Da accumulation
// plus maximum (9), value-span/next access and cursor handoff (3),
// loop/return control allowance (4). Includes the escaped branch for every
// pair. No raw-byte inspection, Builder::string, comparisons, allocations,
// retained gets, replay work/storage, live-ledger credit, or pre-copy claim.
fn root_geometry_walk_work(p: usize) -> Result<u128, Error> {
    wide_add(4 + 4 + 4, wide_mul(p as u128, 4 + 6 + 6 + 9 + 3 + 4)?)
}

impl Witness<'_> {
    fn manifest_root_geometry(&self, meter: &mut Meter) -> Result<ManifestRootGeometry, Error> {
        // A fresh, caller-owned post-replay meter; neither reads nor debits the
        // import's original work ledger. Pay before root or span-count reads.
        meter.pay(ROOT_GEOMETRY_ENTRY_WORK)?;
        let builder = self.root().builder();
        let object = builder.span(0)?;
        let span_count = self.spans.len();
        if object.kind != Kind::Object || object.next != span_count
            || object.children > span_count.checked_sub(1).ok_or(Error::Overflow)? / 2
        {
            return Err(Error::Schema);
        }
        // Authenticated replay's direct-member count bounds this walk. Never
        // derive admission from a completed KeyScan or scan key bytes to quote.
        meter.pay(root_geometry_walk_work(object.children)?)?;
        let mut geometry = ManifestRootGeometry::default();
        let mut key_node = 1;
        for _ in 0..object.children {
            if key_node >= object.next {
                return Err(Error::Schema);
            }
            let key = member_key_span(&builder, key_node)?;
            let encoded = key.end.checked_sub(key.start)
                .and_then(|n| n.checked_sub(2)).ok_or(Error::Overflow)?;
            if key.decoded > encoded {
                return Err(Error::Schema);
            }
            geometry.p = add(geometry.p, 1)?;
            geometry.e = add(geometry.e, encoded)?;
            geometry.d = add(geometry.d, key.decoded)?;
            // For replay-validated ordinary UTF-8, plain bytes preserve length.
            // Every JSON short escape, Unicode escape, or surrogate pair
            // strictly shrinks when decoded. No decoding or byte scan needed.
            if key.decoded < encoded {
                geometry.a = add(geometry.a, 1)?;
                geometry.ea = add(geometry.ea, encoded)?;
                geometry.da = add(geometry.da, key.decoded)?;
                geometry.m = geometry.m.max(key.decoded);
            }
            key_node = member_next_span(&builder, key.next)?;
        }
        if key_node != object.next || geometry.p != object.children {
            return Err(Error::Schema);
        }
        Ok(geometry)
    }
}

// Share only the two accesses, not an eager key/value pair. In visit_members
// the callback (including decoder/factory refusal) must precede value access.
fn member_key_span(builder: &Builder<'_>, node: usize) -> Result<Span, Error> {
    let key = builder.span(node)?;
    if key.kind != Kind::String {
        return Err(Error::Schema);
    }
    Ok(key)
}

fn member_next_span(builder: &Builder<'_>, value_node: usize) -> Result<usize, Error> {
    Ok(builder.span(value_node)?.next)
}

impl<'w> Selected<'w> {
    pub(crate) fn value(self) -> &'w Value {
        self.value
    }

    pub(crate) fn leaf(self) -> Result<Leaf<'w>, Error> {
        let span = self.builder().span(self.node)?;
        Ok(Leaf {
            value: self.value,
            raw: &self.witness.owner.raw()[span.start..span.end],
            kind: span.kind,
        })
    }

    fn builder(self) -> Builder<'w> {
        Builder {
            raw: self.witness.owner.raw(),
            spans: &self.witness.spans,
            numeric: Cell::new(Meter { used: 0, limit: 0 }),
        }
    }

    pub(crate) fn array(self) -> Result<SelectedArray<'w>, Error> {
        let span = self.builder().span(self.node)?;
        let values = self.value.as_array().ok_or(Error::Schema)?;
        if span.kind != Kind::Array || span.children != values.len() {
            return Err(Error::Schema);
        }
        Ok(SelectedArray {
            parent: self, values: values.iter(), next: self.node + 1, end: span.next,
        })
    }

    fn visit_members(
        self,
        mut visit: impl FnMut(&str, usize, &mut KeyScan) -> Result<(), Error>,
    ) -> Result<KeyScan, Error> {
        let builder = self.builder();
        let object = builder.span(self.node)?;
        if object.kind != Kind::Object || !self.value.is_object() {
            return Err(Error::Schema);
        }
        let mut scan = KeyScan::default();
        let mut key_node = self.node + 1;
        while key_node < object.next {
            let key = member_key_span(&builder, key_node)?;
            let content = &builder.raw[key.start + 1..key.end - 1];
            scan.visits += 1;
            scan.encoded_bytes += content.len();
            scan.decoded_bytes += key.decoded;
            let value_node = key.next;
            if content.contains(&b'\\') {
                scan.escaped_keys += 1;
                scan.max_escaped_decoded_bytes = scan.max_escaped_decoded_bytes.max(key.decoded);
                visit(&builder.string(key_node)?, value_node, &mut scan)?;
            } else {
                // Replay validated UTF-8; borrow the plain spelling without allocation.
                let text = std::str::from_utf8(content).map_err(|_| Error::Syntax)?;
                visit(text, value_node, &mut scan)?;
            }
            // Skip the entire record, including any overwritten or nested data.
            key_node = member_next_span(&builder, value_node)?;
        }
        if key_node != object.next || scan.visits != object.children {
            return Err(Error::Schema);
        }
        Ok(scan)
    }

    /// Resolve fixed slots (for example at the root) in one physical scan.
    /// The counters exclude the retained-map lookups after the scan.
    pub(crate) fn members<const N: usize>(
        self,
        names: [&str; N],
    ) -> Result<([Option<Self>; N], KeyScan), Error> {
        self.members_with(names, |_| Ok(()), || {})
    }

    fn members_with<const N: usize>(
        self,
        names: [&str; N],
        before_bind: impl FnOnce(Self) -> Result<(), Error>,
        mut on_get: impl FnMut(),
    ) -> Result<([Option<Self>; N], KeyScan), Error> {
        let mut nodes = [None; N];
        let scan = self.visit_members(|key, node, scan| {
            for (name, slot) in names.iter().zip(&mut nodes) {
                if scan.compare(key, name) == Ordering::Equal {
                    *slot = Some(node);
                }
            }
            Ok(())
        })?;
        before_bind(self)?;
        let mut slots = [None; N];
        for ((name, node), slot) in names.into_iter().zip(nodes).zip(&mut slots) {
            if let Some(node) = node {
                on_get();
                let value = self.value.get(name).ok_or(Error::Schema)?;
                *slot = Some(Self { value, node, ..self });
            }
        }
        Ok((slots, scan))
    }

    pub(crate) fn index_payload_bytes(self) -> Result<usize, Error> {
        let map = self.value.as_object().ok_or(Error::Schema)?;
        retained_index_payload_bytes(map.len())
    }

    pub(crate) fn index(self, scratch: ExternalCharge<'w>) -> Result<ObjectIndex<'w>, Error> {
        if !scratch.is_for(self.witness.owner.budget()) {
            return Err(Error::Counter);
        }
        if scratch.payload_bytes() != self.index_payload_bytes()? {
            return Err(Error::Capacity);
        }
        let map = self.value.as_object().ok_or(Error::Schema)?;
        factory()?;
        let mut entries = Vec::new();
        entries.try_reserve_exact(map.len()).map_err(|_| Error::Capacity)?;
        if entries.capacity() != map.len() {
            return Err(Error::Capacity);
        }
        // Seed in native retained-key order (the importer's B-tree Map policy).
        // No temporary table of physical members or descendants.
        for (key, value) in map {
            entries.push(IndexEntry { key, value, node: 0 });
        }
        let scan = self.visit_members(|key, node, scan| {
            let (mut lo, mut hi) = (0, entries.len());
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                match scan.compare(entries[mid].key, key) {
                    Ordering::Less => lo = mid + 1,
                    Ordering::Greater => hi = mid,
                    Ordering::Equal => {
                        // The map already has the final whole retained value.
                        // Replace its physical counterpart on each decoded match.
                        entries[mid].node = node;
                        return Ok(());
                    }
                }
            }
            Err(Error::Schema)
        })?;
        if entries.iter().any(|entry| entry.node == 0) {
            return Err(Error::Schema);
        }
        Ok(ObjectIndex { witness: self.witness, entries, scan, _scratch: scratch })
    }
}

/// Forward-only direct children. Each successful advance follows one Span::next;
/// no descendant is opened and no element is selected from a caller's value.
pub(crate) struct SelectedArray<'w> {
    parent: Selected<'w>,
    values: std::slice::Iter<'w, Value>,
    next: usize,
    end: usize,
}

impl<'w> SelectedArray<'w> {
    pub(crate) fn advance(&mut self) -> Result<Option<Selected<'w>>, Error> {
        let Some(value) = self.values.next() else {
            return if self.next == self.end { Ok(None) } else { Err(Error::Schema) };
        };
        let node = self.next;
        let next = self.parent.builder().span(node)?.next;
        if node >= next || next > self.end {
            return Err(Error::Schema);
        }
        self.next = next;
        Ok(Some(Selected { value, node, ..self.parent }))
    }
}

struct IndexEntry<'w> {
    key: &'w str,
    value: &'w Value,
    node: usize, // Zero is root, never a member value node.
}

/// Inline index plus its Vec backing, less the metadata `charge_external`
/// adds. Excludes replay, transient decoder/stack storage, allocator overhead
/// and work. A scalar layout quote only; it creates no selected handle.
#[cfg(test)]
pub(crate) fn retained_index_payload_bytes(retained_len: usize) -> Result<usize, Error> {
    let backing = layout_bytes::<IndexEntry<'_>>(retained_len).map_err(|_| Error::Overflow)?;
    add(size_of::<ObjectIndex<'_>>() - size_of::<ExternalCharge<'_>>(), backing)
}

pub(crate) struct ObjectIndex<'w> {
    witness: &'w Witness<'w>,
    entries: Vec<IndexEntry<'w>>,
    scan: KeyScan,
    _scratch: ExternalCharge<'w>, // Drops after the backing.
}

impl<'w> ObjectIndex<'w> {
    pub(crate) fn scan(&self) -> KeyScan {
        self.scan
    }

    fn selected(&self, entry: &IndexEntry<'w>) -> Selected<'w> {
        Selected { witness: self.witness, value: entry.value, node: entry.node }
    }

    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = (&'w str, Selected<'w>)> + '_ {
        self.entries.iter().map(|entry| (entry.key, self.selected(entry)))
    }

    pub(crate) fn get(&self, name: &str) -> Option<Selected<'w>> {
        let i = self.entries.binary_search_by(|entry| entry.key.cmp(name)).ok()?;
        Some(self.selected(&self.entries[i]))
    }
}

fn retained_backing(owner: &ImportedValue, limits: Limits) -> usize {
    let mut frames = CensusPool([const { NativeFrame::empty() }; CENSUS_SLOTS]);
    let limits = census_limits(limits, owner.counts(), owner.resources().work.census).unwrap();
    census::Census::new(&mut frames.0, limits).unwrap()
        .json(owner.value()).unwrap().backing_bytes()
}

#[test]
fn exact_unsigned_survivors_keep_ordinary_value_and_independent_census() {
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};
    use Step::{Index as I, Member as M};

    let raw = br#"{"a":[18446744073709551616,18446744073709551617,340282366920938463463374607431768211455,340282366920938463463374607431768211456,1.5,1e0,-1,-0,"12",null],"parent":{"gone":18446744073709551616},"\u0070arent":{"x":7,"\u0078":18446744073709551617},"optional":null,"\ud83d\ude00":{"v":340282366920938463463374607431768211455}}"#;
    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let original = root.charge_external(raw.len()).unwrap()
        .try_build(|_| Ok(raw.to_vec())).unwrap();
    let working = root.charge_external(bootstrap_bytes().unwrap()).unwrap();
    let imported = quote(original, working, limits).unwrap().construct().unwrap();
    let owner = imported.payload();
    let expected: Value = serde_json::from_slice(raw).unwrap(); // Oracle only.
    assert_eq!(owner.value(), &expected);
    let backing = retained_backing(owner, limits);
    let resources = owner.resources();
    let charged = root.budget().used_bytes();
    let witness = Witness::new(owner, limits).unwrap();
    for (index, expected) in [u128::from(u64::MAX) + 1, u128::from(u64::MAX) + 2, u128::MAX]
        .into_iter().enumerate()
    {
        let leaf = witness.select(&[M("a"), I(index)]).unwrap().unwrap();
        assert!(std::ptr::eq(leaf.value(), &owner.value()["a"][index]));
        assert_eq!(leaf.u128(), Ok(expected));
        assert!(leaf.value().as_number().unwrap().is_f64());
    }
    assert_eq!(owner.value()["a"][0], owner.value()["a"][1]); // f64 collision.
    assert_eq!(witness.select(&[M("a"), I(3)]).unwrap().unwrap().u128(), Err(Error::Overflow));
    for index in 4..10 {
        assert_eq!(witness.select(&[M("a"), I(index)]).unwrap().unwrap().u128(), Err(Error::Schema));
    }
    assert!(witness.select(&[M("missing")]).unwrap().is_none());
    assert!(witness.select(&[M("optional")]).unwrap().unwrap().value().is_null());
    assert!(witness.select(&[M("parent"), M("gone")]).unwrap().is_none());
    assert_eq!(witness.select(&[M("parent"), M("x")]).unwrap().unwrap().u128(),
        Ok(u128::from(u64::MAX) + 2));
    assert_eq!(witness.select(&[M("😀"), M("v")]).unwrap().unwrap().u128(), Ok(u128::MAX));
    assert_eq!(owner.value(), &expected);
    assert_eq!(owner.raw(), raw);
    assert_eq!(owner.resources(), resources);
    assert_eq!(retained_backing(owner, limits), backing);
    assert!(backing <= source_backing(owner.counts(), size_of::<Value>()).unwrap());
    assert_eq!(root.budget().used_bytes(), charged); // No C9 accounting credit.
}

#[test]
fn exact_path_selects_last_whole_parent_even_when_leaf_disappears() {
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};
    use Step::Member as M;
    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for suffix in [r#"{"other":null}"#, "null", "[]"] {
        let raw = format!(r#"{{"p":{{"x":18446744073709551616}},"\u0070":{suffix}}}"#).into_bytes();
        let original = root.charge_external(raw.capacity()).unwrap().try_build(|_| Ok(raw)).unwrap();
        let working = root.charge_external(bootstrap_bytes().unwrap()).unwrap();
        let imported = quote(original, working, limits).unwrap().construct().unwrap();
        let witness = Witness::new(imported.payload(), limits).unwrap();
        let selected = witness.select(&[M("p"), M("x")]);
        if suffix.starts_with('{') { assert!(selected.unwrap().is_none()); }
        else { assert!(matches!(selected, Err(Error::Schema))); }
    }
}

fn index_fixture(
    root: &pllm_garble::shared_allocation::OwnedBudget,
    raw: &[u8],
    limits: Limits,
) -> Result<OwnedCharged<ImportedValue>, Error> {
    let original = root.charge_external(raw.len()).unwrap()
        .try_build(|_| Ok(raw.to_vec())).unwrap();
    let working = root.charge_external(bootstrap_bytes().unwrap()).unwrap();
    quote(original, working, limits)?.construct()
}

#[test]
fn manifest_direct_root_geometry_matches_genuine_physical_key_scan() {
    use super::super::allocation_factories_for_test;
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let fixtures: &[(&[u8], ManifestRootGeometry)] = &[
        (br#"{}"#, ManifestRootGeometry::default()),
        (r#"{"é😀":null,"":0}"#.as_bytes(), ManifestRootGeometry {
            p: 2, e: 6, d: 6, a: 0, ea: 0, da: 0, m: 0,
        }),
        (br#"{"\n":null,"\"":null,"\\":null,"\/":null}"#, ManifestRootGeometry {
            p: 4, e: 8, d: 4, a: 4, ea: 8, da: 4, m: 1,
        }),
        (br#"{"\u00e9":null,"\ud83d\ude00":null}"#, ManifestRootGeometry {
            p: 2, e: 18, d: 6, a: 2, ea: 18, da: 6, m: 4,
        }),
        (concat!(
            r#"{"tensors":{"\u0078":[{"\n":0}]},"\u0074ensors":{"kept":1},"#,
            r#""norms":[{"\ud83d\ude00":null}],"é😀":null}"#,
        ).as_bytes(), ManifestRootGeometry {
            p: 4, e: 30, d: 25, a: 1, ea: 12, da: 7, m: 7,
        }),
    ];
    for (fixture, &(raw, expected)) in fixtures.iter().enumerate() {
        let imported = index_fixture(&budget, raw, limits).unwrap();
        let owner = imported.payload();
        let witness = Witness::new(owner, limits).unwrap();
        let counts = owner.counts();
        let resources = owner.resources();
        let baseline = owner.budget().used_bytes();
        let peak = owner.budget().admitted_peak_bytes();
        let factories = allocation_factories_for_test();
        // Independent expansion of the documented geometry-only event tariff.
        // Fixture P is an assertion oracle, not the implementation's authority.
        let walk = 12 + 32 * expected.p as u128;
        let prior = 7;
        for (remaining, spent, succeeds) in [
            (32 - 1, 0, false),
            (32, 32, false),
            (32 + walk - 1, 32, false),
            (32 + walk, 32 + walk, true),
        ] {
            let mut meter = Meter { used: prior, limit: prior + remaining };
            let result = witness.manifest_root_geometry(&mut meter);
            assert_eq!(meter.used, prior + spent);
            if succeeds {
                assert_eq!(result.unwrap(), expected);
            } else {
                assert!(matches!(result, Err(Error::WorkLimit)));
            }
            assert_eq!(allocation_factories_for_test(), factories);
            assert_eq!(owner.budget().used_bytes(), baseline);
            assert_eq!(owner.budget().admitted_peak_bytes(), peak);
            assert_eq!(owner.counts(), counts);
            assert_eq!(owner.resources(), resources);
        }

        // Separate ordinary scan, same owner and physical root. Its empirical
        // counters are comparison evidence only, never geometry quote inputs.
        let ([tensors, norms], scan) = witness.root().members(MANIFEST_ROOT_NAMES).unwrap();
        assert_eq!((scan.visits, scan.encoded_bytes, scan.decoded_bytes),
            (expected.p, expected.e, expected.d));
        assert_eq!((scan.escaped_keys, scan.max_escaped_decoded_bytes),
            (expected.a, expected.m));
        assert_eq!(expected.e - expected.ea, expected.d - expected.da);
        if fixture + 1 == fixtures.len() {
            let tensors = tensors.expect("escaped tensors alias selects the last physical value");
            let norms = norms.expect("norms sibling remains selected");
            assert_eq!(tensors.leaf().unwrap().raw, br#"{"kept":1}"#);
            assert!(std::ptr::eq(tensors.value(), &owner.value()["tensors"]));
            assert!(std::ptr::eq(norms.value(), &owner.value()["norms"]));
            assert!(counts.spans > 1 + 2 * expected.p); // Descendants skipped.
        } else {
            assert!(tensors.is_none() && norms.is_none());
        }
    }
}

#[test]
fn manifest_geometry_entry_precedes_root_refusal_and_member_callback_precedes_value_access() {
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let imported = index_fixture(&budget, b"[]", limits).unwrap();
    let witness = Witness::new(imported.payload(), limits).unwrap();
    let mut short = Meter { used: 0, limit: 31 };
    assert!(matches!(witness.manifest_root_geometry(&mut short), Err(Error::WorkLimit)));
    assert_eq!(short.used, 0);
    let mut entry = Meter { used: 0, limit: 32 };
    assert!(matches!(witness.manifest_root_geometry(&mut entry), Err(Error::Schema)));
    assert_eq!(entry.used, 32);

    let imported = index_fixture(&budget, br#"{"plain":null}"#, limits).unwrap();
    let mut witness = Witness::new(imported.payload(), limits).unwrap();
    // Deliberately break only the value-span access for this precedence test.
    // This is not an authenticated geometry input or a quote authority.
    witness.spans.truncate(2);
    let calls = Cell::new(0);
    let result = witness.root().visit_members(|key, _, _| {
        assert_eq!(key, "plain");
        calls.set(calls.get() + 1);
        Err(Error::Counter)
    });
    assert!(matches!(result, Err(Error::Counter)));
    assert_eq!(calls.get(), 1);
    assert!(matches!(witness.root().visit_members(|_, _, _| Ok(())), Err(Error::Schema)));
}

/// Fixture-only escaped-key backing witness. Preparation pays geometry once on
/// the captured witness; no completed KeyScan supplies admission authority.
/// Payload is M bytes only, not inline nodes, closures, guard/stack state, scan
/// work, allocator internals, retained binds, or the original work ledger.
/// charge_external separately accounts for its own lease metadata.
#[cfg(test)]
struct PreparedManifestScan<'w, 'a> {
    charged: &'w ChargedWitness<'a>,
    geometry: ManifestRootGeometry,
}

#[cfg(test)]
impl<'w, 'a> PreparedManifestScan<'w, 'a> {
    fn new(charged: &'w ChargedWitness<'a>, meter: &mut Meter) -> Result<Self, Error> {
        let geometry = charged.witness().manifest_root_geometry(meter)?;
        Ok(Self { charged, geometry })
    }

    fn scan(
        &self,
        before_bind: impl FnOnce(Selected<'w>) -> Result<(), Error>,
        on_get: impl FnMut(),
    ) -> Result<([Option<Selected<'w>>; 2], KeyScan), Error> {
        let backing = self.charged.witness().owner.budget().charge_external(self.geometry.m)
            .map_err(Error::Native)?;
        self.charged.witness().root().members_with(MANIFEST_ROOT_NAMES, move |root| {
            // The FnOnce capture keeps backing live throughout traversal;
            // historical peak alone would not prove this lifetime.
            // visit_members has destroyed its last temporary decoded String.
            // Release at bind entry, before any retained-map operation.
            drop(backing);
            before_bind(root)
        }, on_get)
        // If parsing/factory construction fails before bind, dropping the unused
        // FnOnce capture releases the lease, including during ordinary unwinding.
    }
}

#[test]
fn manifest_escaped_backing_exact_pressure_orders_factory_bind_and_retirement() {
    use super::super::{allocation_factories_for_test, FACTORIES};
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

    let raw = br#"{"\u0074ensors":{"discarded":0},"tensors":{"kept":18446744073709551617},"\u006eorms":{},"\u006congest_key":0,"longest_key":null}"#;
    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let imported = index_fixture(&root, raw, limits).unwrap();
    let owner = imported.payload();
    let budget = owner.budget();
    let counts = owner.counts();
    let resources = owner.resources();
    let imported_bytes = budget.used_bytes();
    let mut meter = Meter { used: 0, limit: u128::MAX };
    let charged = ChargedWitness::new_metered(owner, limits, &mut meter).unwrap();
    let prepared = PreparedManifestScan::new(&charged, &mut meter).unwrap();
    // Physical escaped spellings decode to 7, 5, 11 bytes, including both
    // overwritten aliases. The independently known longest escaped key is
    // "longest_key", not either retained slot or the sum 23.
    assert_eq!(prepared.geometry, ManifestRootGeometry {
        p: 5, e: 56, d: 41, a: 3, ea: 38, da: 23, m: 11,
    });
    assert_eq!(prepared.geometry.m, "longest_key".len());
    assert_eq!(owner.value().as_object().unwrap().len(), 3);
    let paid = meter.used;
    let baseline = budget.used_bytes(); // Genuine import AND replay remain live.
    let guard_bytes = size_of::<ExternalCharge<'_>>();
    let backing_bytes = 11 + guard_bytes;
    let pressure_payload = MAX_ALLOCATION_BYTES - baseline - backing_bytes - guard_bytes;
    let bind_calls = Cell::new(0);
    let get_calls = Cell::new(0);

    // Same owner/budget: one byte short must refuse before even the first
    // decoder factory, which is independently armed to fail if reached.
    let pressure = budget.charge_external(pressure_payload + 1).unwrap();
    let pressured = budget.used_bytes();
    assert_eq!(MAX_ALLOCATION_BYTES - pressured, backing_bytes - 1);
    let historical_peak = budget.admitted_peak_bytes();
    FACTORIES.with(|state| {
        let (calls, fail, panic) = state.get();
        state.set((calls, Some(calls + 1), panic));
        let result = prepared.scan(|_| {
            bind_calls.set(bind_calls.get() + 1);
            Ok(())
        }, || get_calls.set(get_calls.get() + 1));
        let after = state.get().0;
        state.set((after, fail, panic));
        assert!(matches!(result, Err(Error::Native(NativeError::Resource))));
        assert_eq!(after, calls);
    });
    assert_eq!((bind_calls.get(), get_calls.get()), (0, 0));
    assert_eq!(budget.used_bytes(), pressured);
    assert_eq!(budget.admitted_peak_bytes(), historical_peak);
    drop(pressure);
    assert_eq!(budget.used_bytes(), baseline);

    let pressure = budget.charge_external(pressure_payload).unwrap();
    let pressured = budget.used_bytes();
    assert_eq!(MAX_ALLOCATION_BYTES - pressured, backing_bytes);
    // Refuse each successive escaped key. Earlier temporaries retire normally;
    // no bind/get runs, and the unused FnOnce capture releases the full lease.
    for site in 1..=3 {
        FACTORIES.with(|state| {
            let (calls, fail, panic) = state.get();
            state.set((calls, Some(calls + site), panic));
            let result = prepared.scan(|_| {
                bind_calls.set(bind_calls.get() + 1);
                Ok(())
            }, || get_calls.set(get_calls.get() + 1));
            let after = state.get().0;
            state.set((after, fail, panic));
            assert!(matches!(result, Err(Error::Factory)));
            assert_eq!(after, calls + site);
        });
        assert_eq!((bind_calls.get(), get_calls.get()), (0, 0));
        assert_eq!(budget.used_bytes(), pressured);
    }
    // Panic at the second factory also drops the uncalled bind capture.
    FACTORIES.with(|state| {
        let (calls, fail, panic) = state.get();
        state.set((calls, None, Some(calls + 2)));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prepared.scan(|_| {
                bind_calls.set(bind_calls.get() + 1);
                Ok(())
            }, || get_calls.set(get_calls.get() + 1))
        }));
        let after = state.get().0;
        state.set((after, fail, panic));
        assert!(result.is_err());
        assert_eq!(after, calls + 2);
    });
    assert_eq!((bind_calls.get(), get_calls.get()), (0, 0));
    assert_eq!(budget.used_bytes(), pressured);

    let factories = allocation_factories_for_test();
    let ([tensors, norms], scan) = prepared.scan(
        |_| {
            assert_eq!(allocation_factories_for_test(), factories + 3);
            assert_eq!(budget.used_bytes(), pressured);
            assert_eq!(get_calls.get(), 0);
            bind_calls.set(bind_calls.get() + 1);
            Ok(())
        },
        || {
            assert_eq!(bind_calls.get(), 1);
            assert_eq!(budget.used_bytes(), pressured);
            get_calls.set(get_calls.get() + 1);
        },
    ).unwrap();
    assert_eq!((bind_calls.get(), get_calls.get()), (1, 2));
    assert_eq!(allocation_factories_for_test(), factories + 3);
    assert_eq!((scan.visits, scan.escaped_keys, scan.max_escaped_decoded_bytes), (5, 3, 11));
    let tensors = tensors.unwrap();
    assert_eq!(tensors.leaf().unwrap().raw, br#"{"kept":18446744073709551617}"#);
    assert!(std::ptr::eq(tensors.value(), &owner.value()["tensors"]));
    assert!(std::ptr::eq(norms.unwrap().value(), &owner.value()["norms"]));
    assert_eq!(budget.used_bytes(), pressured);
    // Exact pressure reaches the cap. This is a pressure high-water witness,
    // not baseline + M as a claim about the import's historical peak.
    assert_eq!(budget.admitted_peak_bytes(), MAX_ALLOCATION_BYTES);
    drop(pressure);
    assert_eq!(budget.used_bytes(), baseline);
    assert_eq!(meter.used, paid); // No live scan debit or original-ledger credit.
    assert_eq!(owner.counts(), counts);
    assert_eq!(owner.resources(), resources);
    drop(charged);
    assert_eq!(budget.used_bytes(), imported_bytes);
}

// Invoked by the Manifest wire test, which can name the restricted evaluator;
// keep Meter and the genuine root/bind seam private to this harness.
pub(crate) fn check_manifest_root_get_work(
    quote_literal_gets_only: fn(u128, u128, u128, u128) -> Result<u64, QuoteError>,
) {
    use super::super::FACTORIES;
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

    let raw = br#"{"tensors":{"discarded":null},"norms":{},"\u0074ensors":{"kept":18446744073709551617},"other":null}"#;
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let imported = index_fixture(&budget, raw, limits).unwrap();
    let owner = imported.payload();
    let retained = owner.value().as_object().unwrap();
    assert_eq!(retained.len(), 3);
    let counts = owner.counts();

    let prior = 7;
    let through_replay = prior + 32 + counts.scan_work
        + 6 * counts.spans as u128 + 2 * DEPTH as u128 + 38;
    let quote_work = 43;
    // Independent reviewed rates, expanded per literal site. H is 3 retained
    // members, not 4 physical keys, nor either selected map's size.
    let get_work: u128 = [7, 5].into_iter()
        .map(|bytes| 4096 + 3 * 637 + 4 * 52 + 3 * bytes * 95).sum();

    for (remaining, spent, quotes, gets, scan_failure) in [
        (quote_work - 1, 0, 0, 0, false),
        (quote_work, quote_work, 1, 0, false),
        (quote_work + get_work - 1, quote_work, 1, 0, false),
        (quote_work + get_work, quote_work + get_work, 1, 2, false),
        (quote_work - 1, 0, 0, 0, true),
        (quote_work + get_work, 0, 0, 0, true),
    ] {
        let mut meter = Meter { used: 0, limit: through_replay + remaining };
        meter.pay(prior).unwrap();
        let charged = ChargedWitness::new_metered(owner, limits, &mut meter).unwrap();
        assert_eq!(meter.used, through_replay);
        assert!(std::ptr::eq(charged.witness().root().value(), owner.value()));
        let quote_calls = Cell::new(0);
        let get_calls = Cell::new(0);
        let mut select = || charged.manifest_root_members(&mut meter, |n, h, l, k| {
            assert_eq!(get_calls.get(), 0);
            assert_eq!((n, h, l, k), (1, 3, 2, 12));
            quote_calls.set(quote_calls.get() + 1);
            quote_literal_gets_only(n, h, l, k)
        }, || get_calls.set(get_calls.get() + 1));
        let result = if scan_failure {
            // Fail the escaped alias's scratch factory after two plain keys.
            // Factory wins even at short Q, and spends nothing at exact work.
            FACTORIES.with(|state| {
                let (count, fail, panic) = state.get();
                state.set((count, Some(count + 1), panic));
                let result = select();
                state.set((state.get().0, fail, panic));
                assert_eq!(state.get().0, count + 1);
                result
            })
        } else {
            select()
        };
        assert_eq!(meter.used, through_replay + spent);
        assert_eq!((quote_calls.get(), get_calls.get()), (quotes, gets));
        if scan_failure {
            assert!(matches!(result, Err(Error::Factory)));
        } else if gets == 0 {
            assert!(matches!(result, Err(Error::WorkLimit)));
        } else {
            assert_eq!(meter.used, meter.limit);
            let ([tensors, norms], scan) = result.unwrap();
            assert_eq!((scan.visits, scan.escaped_keys), (4, 1));
            let tensors = tensors.unwrap().leaf().unwrap();
            assert!(std::ptr::eq(tensors.value(), &retained["tensors"]));
            assert!(std::ptr::eq(norms.unwrap().value(), &retained["norms"]));
            assert_eq!(tensors.raw, br#"{"kept":18446744073709551617}"#);
        }
    }
}

#[test]
fn charged_replay_debits_continuous_work_before_storage_and_factory() {
    use super::super::allocation_factories_for_test;
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let imported = index_fixture(&root, br#"{"a":[null,7]}"#, limits).unwrap();
    let owner = imported.payload();
    let budget = owner.budget();
    let baseline = budget.used_bytes();
    let counts = owner.counts();
    assert_eq!(counts.spans, 5);
    assert!(counts.scan_work > 0);
    let q = 32;
    let r = counts.scan_work + 6 * counts.spans as u128 + 2 * DEPTH as u128 + 38;
    let prior = 7;
    let meter_with_remaining = |remaining| {
        let mut meter = Meter { used: 0, limit: prior + remaining };
        meter.pay(prior).unwrap();
        meter
    };

    let guard_bytes = size_of::<ExternalCharge<'_>>();
    let replay_bytes = ChargedWitness::payload_bytes(owner).unwrap() + guard_bytes;
    let pressure_payload = MAX_ALLOCATION_BYTES - baseline - replay_bytes - guard_bytes;
    let factories = allocation_factories_for_test();

    let mut first_short = meter_with_remaining(q - 1);
    let mut second_short = meter_with_remaining(q + r - 1);
    let peak = budget.admitted_peak_bytes();
    for (meter, used) in [(&mut first_short, prior), (&mut second_short, prior + q)] {
        assert!(matches!(ChargedWitness::new_metered(owner, limits, meter), Err(Error::WorkLimit)));
        assert_eq!(meter.used, used);
        assert_eq!(allocation_factories_for_test(), factories);
        assert_eq!(budget.used_bytes(), baseline);
        assert_eq!(budget.admitted_peak_bytes(), peak);
    }

    let pressure = budget.charge_external(pressure_payload + 1).unwrap();
    let pressured = budget.used_bytes();
    assert_eq!(MAX_ALLOCATION_BYTES - pressured, replay_bytes - 1);
    let mut meter = meter_with_remaining(q + r);
    assert!(matches!(
        ChargedWitness::new_metered(owner, limits, &mut meter),
        Err(Error::Native(NativeError::Resource))
    ));
    assert_eq!(meter.used, meter.limit);
    assert_eq!(allocation_factories_for_test(), factories);
    assert_eq!(budget.used_bytes(), pressured);
    drop(pressure);
    assert_eq!(budget.used_bytes(), baseline);

    let pressure = budget.charge_external(pressure_payload).unwrap();
    let pressured = budget.used_bytes();
    assert_eq!(MAX_ALLOCATION_BYTES - pressured, replay_bytes);
    let mut meter = meter_with_remaining(q + r);
    let charged = ChargedWitness::new_metered(owner, limits, &mut meter).unwrap();
    assert_eq!(meter.used, meter.limit);
    assert_eq!(allocation_factories_for_test(), factories + 1);
    assert_eq!(budget.used_bytes(), MAX_ALLOCATION_BYTES);
    assert!(std::ptr::eq(charged.witness().imported(), owner));
    assert_eq!(charged.witness().spans.len(), counts.spans);
    assert_eq!(charged.witness().spans.capacity(), counts.spans);
    drop(charged);
    assert_eq!(budget.used_bytes(), pressured);
    assert_eq!(meter.used, meter.limit); // Work is not refunded with storage.
    drop(pressure);
    assert_eq!(budget.used_bytes(), baseline);
}

#[test]
fn object_index_binds_retained_order_to_last_whole_physical_records() {
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

    let raw = br#"{"target":{"parent_gone":{"\u0078":9}},"optional":null,"\u0074arget":{"z":null,"m":{"gone":{"\u0078":0},"n":18446744073709551616},"\u006d":{"n":18446744073709551617},"a":7}}"#;
    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let imported = index_fixture(&root, raw, limits).unwrap();
    let owner = imported.payload();
    let witness = Witness::new(owner, limits).unwrap();
    let ([target, optional, missing], root_scan) =
        witness.root().members(["target", "optional", "missing"]).unwrap();
    assert_eq!(root_scan, KeyScan {
        visits: 3, encoded_bytes: 25, decoded_bytes: 20, escaped_keys: 1,
        max_escaped_decoded_bytes: 6,
        comparisons: 9, compared_byte_pairs: 26,
    });
    assert!(optional.unwrap().leaf().unwrap().value().is_null());
    assert!(missing.is_none());
    let target = target.unwrap();
    assert!(std::ptr::eq(target.leaf().unwrap().value(), &owner.value()["target"]));

    let baseline = owner.budget().used_bytes();
    let payload = target.index_payload_bytes().unwrap();
    let scratch = owner.budget().charge_external(payload).unwrap();
    let charged = scratch.charged_bytes();
    let index = target.index(scratch).unwrap();
    assert_eq!(index.entries.len(), 3);
    assert_eq!(index.entries.capacity(), 3);
    assert_eq!(charged, size_of::<ObjectIndex<'_>>() + 3 * size_of::<IndexEntry<'_>>());
    assert_eq!(owner.budget().used_bytes(), baseline + charged);
    // Physical z, m, m, a vs retained a, m, z. Only direct keys count;
    // the escaped x keys in both overwritten subtrees are not decoded here.
    assert_eq!(index.scan(), KeyScan {
        visits: 4, encoded_bytes: 9, decoded_bytes: 4, escaped_keys: 1,
        max_escaped_decoded_bytes: 1,
        comparisons: 6, compared_byte_pairs: 6,
    });
    let map = owner.value()["target"].as_object().unwrap();
    let mut entries = index.iter();
    assert_eq!(entries.len(), map.len());
    for (name, (key, retained)) in ["a", "m", "z"].into_iter().zip(map) {
        let (indexed_key, selected) = entries.next().unwrap();
        assert_eq!(indexed_key, name);
        assert!(std::ptr::eq(indexed_key, key.as_str()));
        assert!(std::ptr::eq(selected.leaf().unwrap().value(), retained));
    }
    assert!(entries.next().is_none());
    assert!(index.get("parent_gone").is_none());
    assert!(index.get("z").unwrap().leaf().unwrap().value().is_null());
    let record = index.get("m").unwrap();
    let record_raw = br#"{"n":18446744073709551617}"#;
    let start = owner.raw().windows(record_raw.len()).position(|w| w == record_raw).unwrap();
    assert!(std::ptr::eq(record.leaf().unwrap().raw, &owner.raw()[start..start + record_raw.len()]));
    let ([n, gone], scan) = record.members(["n", "gone"]).unwrap();
    assert_eq!(scan.visits, 1);
    assert!(gone.is_none());
    assert_eq!(n.unwrap().leaf().unwrap().u128(), Ok(u128::from(u64::MAX) + 2));
    drop(entries);
    drop(index);
    assert_eq!(owner.budget().used_bytes(), baseline);
}

#[test]
fn object_index_rejects_short_and_foreign_scratch_before_factories() {
    use super::super::allocation_factories_for_test;
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let raw = r#"{"😀":0,"\ud83d\ude00":null}"#;
    let imported = index_fixture(&root, raw.as_bytes(), limits).unwrap();
    let owner = imported.payload();
    let witness = Witness::new(owner, limits).unwrap();
    let object = witness.root();
    let payload = object.index_payload_bytes().unwrap();
    let baseline = owner.budget().used_bytes();
    let foreign_baseline = foreign.budget().used_bytes();
    let calls = allocation_factories_for_test();
    let short = owner.budget().charge_external(payload - 1).unwrap();
    assert!(matches!(object.index(short), Err(Error::Capacity)));
    let wrong = foreign.budget().charge_external(payload).unwrap();
    assert!(matches!(object.index(wrong), Err(Error::Counter)));
    assert_eq!(allocation_factories_for_test(), calls);
    assert_eq!(owner.budget().used_bytes(), baseline);
    assert_eq!(foreign.budget().used_bytes(), foreign_baseline);

    let scratch = owner.budget().charge_external(payload).unwrap();
    let index = object.index(scratch).unwrap();
    assert_eq!(allocation_factories_for_test(), calls + 2); // Vec and escaped alias only.
    assert_eq!(index.scan(), KeyScan {
        visits: 2, encoded_bytes: 16, decoded_bytes: 8, escaped_keys: 1,
        max_escaped_decoded_bytes: 4,
        comparisons: 2, compared_byte_pairs: 8,
    });
    assert_eq!(index.entries.capacity(), 1);
    assert!(index.get("😀").unwrap().leaf().unwrap().value().is_null());
}

#[test]
fn object_index_distinguishes_empty_wrong_kind_and_malformed_input() {
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

    let limits = crate::original_source::byte_ingress_json_limits(1 << 20);
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for raw in [b"null".as_slice(), b"[]"] {
        let imported = index_fixture(&root, raw, limits).unwrap();
        let owner = imported.payload();
        let witness = Witness::new(owner, limits).unwrap();
        let selected = witness.root();
        assert!(matches!(selected.members(["x"]), Err(Error::Schema)));
        assert_eq!(selected.index_payload_bytes(), Err(Error::Schema));
        let scratch = owner.budget().charge_external(0).unwrap();
        assert!(matches!(selected.index(scratch), Err(Error::Schema)));
    }
    assert!(matches!(index_fixture(&root, br#"{"x":]}"#, limits), Err(Error::Syntax)));

    let imported = index_fixture(&root, b"{}", limits).unwrap();
    let owner = imported.payload();
    let witness = Witness::new(owner, limits).unwrap();
    let second_witness = Witness::new(owner, limits).unwrap();
    let selected = witness.root();
    let bytes = selected.index_payload_bytes().unwrap();
    let baseline = owner.budget().used_bytes();
    let excess = owner.budget().charge_external(bytes + 1).unwrap();
    assert!(matches!(selected.index(excess), Err(Error::Capacity)));
    assert_eq!(owner.budget().used_bytes(), baseline);

    // The charge binds the counter and exact size, not an individual replay.
    let scratch = owner.budget().charge_external(bytes).unwrap();
    let index = second_witness.root().index(scratch).unwrap();
    assert_eq!(index.entries.capacity(), 0);
    assert_eq!(index.iter().len(), 0);
    assert_eq!(index.scan(), KeyScan::default());
    assert!(index.get("x").is_none());
    drop(index);
    assert_eq!(owner.budget().used_bytes(), baseline);
}
