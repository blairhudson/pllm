//! Inactive, one-shot owned ordered-feed attempt. Not a quote, append, or seal.
//!
//! The exclusive Collection loan keeps the original shape/key owners immutable.
//! No cloned key, externally supplied ordinal, transferable selection token, or
//! second offset/cursor. One active tensor caches only checked scalar metadata.
//! A future backed caller must perform writes inside the selection callback and
//! separately account for lookup, callback, payload, finish, and retirement work.
use super::*;

// Ownership, not Collection layout or ambient state, makes reopening impossible.
// No extraction/reset API: dropping this wrapper retires its genuine collector.
struct OrderedAttempt {
    owner: SourceCollector<Collection>,
    opened: bool,
    #[cfg(test)]
    exact: bool,
}

#[derive(PartialEq, Eq)]
enum AttemptState { Ready, Terminal, Finished }

impl OrderedAttempt {
    fn new(owner: SourceCollector<Collection>) -> Self {
        Self { owner, opened: false,
            #[cfg(test)] exact: false }
    }

    // Dormant test discipline, chosen before opening. Delivered methods never
    // change it: this is a method-level invariant, not type enforcement.
    // Trusted module internals and child tests can mutate the private fields.
    // Ordinary builds retain their original layout, factory, and feed API.
    #[cfg(test)]
    fn new_exact(owner: SourceCollector<Collection>) -> Self {
        Self { owner, opened: false, exact: true }
    }

    // Explicit caller sponsorship only; these arguments are not a new quote or
    // proof of backing. No operational caller exists. The only cursor factory
    // lives inside this genuine collecting phase, after irrevocably opening.
    // Returning without successful finish retires the collecting phase. Neither
    // callback errors nor caught unwinds can recreate the owned attempt.
    fn run(&mut self, manifest_bytes: usize, collection_bytes: usize, visits: u64,
        feed: impl FnOnce(&mut OrderedCursor<'_>) -> Result<(), Error>) -> Result<(), Error>
    {
        if self.opened { return Err(Error::Retired); }
        self.opened = true;
        #[cfg(test)] let exact = self.exact;
        self.owner.phase(manifest_bytes, collection_bytes, visits, |owner, _, _| {
            let mut cursor = OrderedCursor::begin(owner)?;
            #[cfg(test)] { cursor.exact = exact; }
            feed(&mut cursor)?;
            if cursor.state != AttemptState::Finished { return Err(Error::Binding); }
            Ok(())
        })
    }
}

struct ActiveTensor {
    ordinal: usize,
    selected: SelectedAppend,
}

struct OrderedCursor<'a> {
    owner: &'a mut Collection,
    active: Option<ActiveTensor>,
    state: AttemptState,
    #[cfg(test)]
    counts: Counts,
    #[cfg(test)]
    exact: bool,
}

#[cfg(test)]
#[derive(Default, Debug, PartialEq, Eq)]
struct Counts {
    geometry: usize,
    norm: usize,
    gamma: usize,
    comparisons: usize,
}

impl<'a> OrderedCursor<'a> {
    fn begin(owner: &'a mut Collection) -> Result<Self, Error> {
        if owner.cursor != 0 || owner.offset != 0 || !owner.snapshots.is_empty()
            || owner.scan.is_some() || owner.writer.is_some() || owner.raw_writer.is_some()
            || owner.gamma.is_some() || owner.norms.is_some()
        { return Err(Error::Binding); }
        Ok(Self { owner, active: None, state: AttemptState::Ready,
            #[cfg(test)] counts: Counts::default(),
            #[cfg(test)] exact: false })
    }

    fn select(&mut self, key: &str, offset: usize, bytes: &[u8])
        -> Result<SelectedAppend, Error>
    {
        if self.state != AttemptState::Ready { return Err(Error::Retired); }
        // Bad frame/key/offset/end inputs before callback are deliberately
        // retryable Binding refusals. Checked geometry/layout/overflow and any
        // callback/commit failure are terminal. Header checks precede content.
        if bytes.is_empty() || bytes.len() > CHUNK * 4 || bytes.len() % 4 != 0
            || offset != self.owner.offset
        { return Err(Error::Binding); }
        let (name, shape) = self.owner.shapes.get(self.owner.cursor).ok_or(Error::Binding)?;
        let key_bytes = match &self.active {
            Some(active) => {
                if active.ordinal != self.owner.cursor { return Err(Error::Binding); }
                active.selected.key_bytes
            }
            None => name.len(),
        };
        if key.len() != key_bytes { return Err(Error::Binding); }
        #[cfg(test)] { self.counts.comparisons += 1; }
        // Exact actual length, never a cap-sized string comparison envelope.
        if name.as_str() != key { return Err(Error::Binding); }
        if self.active.is_none() {
            if offset != 0 { return Err(Error::Binding); }
            // Checked owner geometry/layout errors (and unwinds) are backed
            // failures, not harmless bad frame headers. Fail closed first.
            self.state = AttemptState::Terminal;
            #[cfg(test)] { self.counts.geometry += 1; }
            let elements = shape.iter().try_fold(1usize, const { shape_product_callback() })?;
            if elements == 0 { return Err(Error::Shape); }
            #[cfg(test)] { self.counts.norm += 1; }
            let norm = self.owner.requests.get(name.as_str()).copied();
            if let Some((rows, columns, block_rows)) = norm {
                source_norms::BlockScan::exact_layout(rows, columns, block_rows)?;
                if rows.checked_mul(columns).ok_or(Error::Bounds)? != elements {
                    return Err(Error::Shape);
                }
            }
            #[cfg(test)] { self.counts.gamma += 1; }
            let gamma = self.owner.gamma_keys.contains(name.as_str());
            self.active = Some(ActiveTensor { ordinal: self.owner.cursor,
                selected: SelectedAppend { elements,
                    columns: if shape.len() == 2 { Some(shape[1]) } else { None },
                    rank: shape.len(), key_bytes, first: true, last: false, gamma, norm } });
            self.state = AttemptState::Ready;
        }
        let mut selected = self.active.as_ref().ok_or(Error::Binding)?.selected;
        // Exact framing reuses checked/cached owner geometry, never a second
        // schedule or progress counter. A short header may cache selection but
        // cannot invoke the callback or advance the genuine ordered owner.
        #[cfg(test)]
        if self.exact {
            let remaining = selected.elements.checked_sub(offset).ok_or(Error::Binding)?;
            if bytes.len() / 4 != CHUNK.min(remaining) { return Err(Error::Binding); }
        }
        let end = match offset.checked_add(bytes.len() / 4) {
            Some(end) => end,
            None => { self.state = AttemptState::Terminal; return Err(Error::Bounds); }
        };
        if end > selected.elements { return Err(Error::Binding); }
        selected.first = offset == 0;
        selected.last = end == selected.elements;
        Ok(selected)
    }

    /// Borrow metadata only; callback success permits checked owner advance.
    /// No payload I/O or backing is supplied here. Success proves ordered feed
    /// progress only, never that a tensor, snapshot, or norm was published.
    fn with_selected(&mut self, key: &str, offset: usize, bytes: &[u8],
        write: impl FnOnce(&SelectedAppend) -> Result<(), Error>) -> Result<(), Error>
    {
        let selected = self.select(key, offset, bytes)?;
        // Pessimistic terminal guard survives both Err and caught unwind. Only
        // successful callback AND checked commit restore Ready. No replay even
        // if callback wrote partially before failing. No unwind catcher needed.
        self.state = AttemptState::Terminal;
        write(&selected)?;
        self.commit(offset, bytes.len() / 4)?;
        self.state = AttemptState::Ready;
        Ok(())
    }

    // Synchronous borrow of the supplied frame, not checkpoint identity or
    // publication authority. With the discipline unchanged, with_selected also
    // enforces exact selection; both share the same terminal/commit guard.
    #[cfg(test)]
    fn with_exact_selected(&mut self, key: &str, offset: usize, bytes: &[u8],
        write: impl FnOnce(&SelectedAppend, &[u8]) -> Result<(), Error>) -> Result<(), Error>
    {
        if !self.exact { return Err(Error::Binding); }
        self.with_selected(key, offset, bytes, |selected| write(selected, bytes))
    }

    // Not exposed as a transferable receipt. Recheck live owner and cached end
    // after callback; the only progress counters remain Collection's fields.
    fn commit(&mut self, offset: usize, words: usize) -> Result<(), Error> {
        let active = self.active.as_ref().ok_or(Error::Binding)?;
        if active.ordinal != self.owner.cursor || offset != self.owner.offset || words == 0 {
            return Err(Error::Binding);
        }
        let end = offset.checked_add(words).ok_or(Error::Bounds)?;
        if end > active.selected.elements { return Err(Error::Binding); }
        if end == active.selected.elements {
            let next = self.owner.cursor.checked_add(1).ok_or(Error::Bounds)?;
            if next > self.owner.shapes.len() { return Err(Error::Binding); }
            self.owner.cursor = next;
            self.owner.offset = 0;
            self.active = None;
        } else {
            self.owner.offset = end;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), Error> {
        if self.state != AttemptState::Ready { return Err(Error::Retired); }
        self.state = AttemptState::Terminal;
        if self.active.is_some() || self.owner.offset != 0
            || self.owner.cursor != self.owner.shapes.len()
        { return Err(Error::Binding); }
        self.state = AttemptState::Finished;
        Ok(())
    }
}

impl Drop for OrderedCursor<'_> {
    fn drop(&mut self) {
        if self.state != AttemptState::Finished { self.state = AttemptState::Terminal; }
    }
}

#[cfg(test)]
#[path = "compact_publisher_ordered_tests.rs"]
mod tests;
