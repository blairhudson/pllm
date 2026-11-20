//! Inactive, bounded owner/lifetime adapter for the existing native trie.
//!
//! Deliberately NO Plan/Arc factory or proof-accepting constructor. Initial IDs
//! need the ordinary validated PUMA input owner, not raw_clear_producer's verified
//! route. History additionally needs completed full-vocabulary Argmax custody.
//! Neither intervals nor caller hashes close those contracts. Source-work entry
//! funding and caller/factory phase overlap are also still activation holds.
//!
//! Literal added owner inventory (not an admission quote): retained payload is
//! tiles.capacity()*size_of::<CompactTrieTile>() plus each Plan::metadata_bytes;
//! Vec header/geometry/work live inline in existing PublishedOp/Op. Freeze moves
//! this backing, not a second Plan. Frozen loans add one existing GatherSpan per
//! tile; owned inspection/retention add their existing Gather/RetainedGather and
//! SourceLens/RetainedLens slots. Caller replay uses tile reference, ordinal,
//! BorrowedNode/Result, and native digest SHA state. No constructor controls,
//! proof array, SourceBinding, Plan local/result, Arc reservation/layout, or
//! metadata/hash/factory source visits are funded here: no constructor can run.
//! Execution still needs native peak_extra_bytes above actual retained baseline,
//! including enclosing public-file leases, frames and caller/results; no credit
//! for moving Gather's Secret is taken by this adapter.
use super::*;
use runtime::trie::{Plan, ROWS};

pub(super) struct CompactTrieTile {
    first: usize,
    row_start: usize,
    rows: usize,
    plan: Arc<Plan>,
}

impl CompactTrieTile {
    pub(super) fn first(&self) -> usize { self.first }
    pub(super) fn row_start(&self) -> usize { self.row_start }
    pub(super) fn rows(&self) -> usize { self.rows }
    pub(super) fn plan(&self) -> &Arc<Plan> { &self.plan }
}

pub(super) struct CompactTrie {
    tiles: Vec<CompactTrieTile>,
    vocabulary: usize,
    width: usize,
    work: WorkBudget,
}

impl CompactTrie {
    /// Pure quote, all five counters, including one local Gather per tile.
    /// Repetition is charged even when an enclosing owner retains an Arc.
    pub(super) fn pending_work(rows: usize, vocabulary: usize) -> Result<WorkBudget, Error> {
        let tile = |rows| Plan::work_for_geometry(rows, vocabulary)?
            .checked_add(WorkBudget::local());
        if rows < ROWS {
            return tile(rows);
        }
        let full = tile(ROWS)?;
        let mut work = full.checked_mul(u64::try_from(rows / ROWS).map_err(|_| Error::Bounds)?)?;
        if rows % ROWS != 0 {
            work = work.checked_add(tile(rows % ROWS)?)?;
        }
        Ok(work)
    }

    /// Peak of one sequential native lookup tile, in isolation. Retained graph
    /// owners, the compact caller, and construction peaks are separate.
    #[allow(dead_code)] // Compact trie construction is not enabled.
    pub(super) fn pending_execution_peak(
        rows: usize,
        vocabulary: usize,
        width: usize,
    ) -> Result<usize, Error> {
        // With fixed vocabulary/width the native peak is monotone in rows;
        // a short final tile cannot increase it. Zero rows still fail.
        Plan::peak_extra_bytes_for_geometry(rows.min(ROWS), vocabulary, width)
    }

    pub(super) fn tiles(&self) -> &[CompactTrieTile] { &self.tiles }
    pub(super) fn vocabulary(&self) -> usize { self.vocabulary }
    pub(super) fn width(&self) -> usize { self.width }
    pub(super) fn nodes(&self) -> Result<usize, Error> {
        self.tiles.len().checked_mul(2).ok_or(Error::Bounds)
    }
    pub(super) fn tile(&self, ordinal: usize) -> Result<&CompactTrieTile, Error> {
        let first = self.tiles.first().ok_or(Error::Binding)?.first;
        let offset = ordinal.checked_sub(first).ok_or(Error::Binding)?;
        let tile = self.tiles.get(offset / 2).ok_or(Error::Binding)?;
        if ordinal != tile.first && ordinal != add_bytes(tile.first, 1)? {
            return Err(Error::Binding);
        }
        Ok(tile)
    }
    pub(super) fn plan_owner(&self, ordinal: usize) -> Result<&Arc<Plan>, Error> {
        let tile = self.tile(ordinal)?;
        if ordinal != add_bytes(tile.first, 1)? { return Err(Error::Binding); }
        Ok(&tile.plan)
    }

    /// Consistency only, never provenance issuance or source admission.
    pub(super) fn validate(
        &self, first: usize, rows: usize, weight: usize, binding: [u8; 32],
        source: &SourceTensor,
    ) -> Result<(), Error> {
        if rows == 0 || self.width == 0 || self.width > 8192
            || source.shape != [self.vocabulary, self.width]
            || self.tiles.len() != rows.div_ceil(ROWS)
            || self.work != Self::pending_work(rows, self.vocabulary)?
        { return Err(Error::Binding); }
        let mut work = WorkBudget::default();
        for (index, tile) in self.tiles.iter().enumerate() {
            let start = index.checked_mul(ROWS).ok_or(Error::Bounds)?;
            let expected = add_bytes(first, index.checked_mul(2).ok_or(Error::Bounds)?)?;
            if tile.first != expected || tile.row_start != start
                || tile.rows != (rows - start).min(ROWS)
                || tile.plan.geometry() != (tile.rows, self.vocabulary, self.width)
            { return Err(Error::Binding); }
            tile.plan.validate_owners(tile.first, weight, binding)?;
            work = work.checked_add(WorkBudget::local())?.checked_add(tile.plan.work_budget())?;
        }
        if work != self.work { return Err(Error::Binding); }
        work.limits()?;
        Ok(())
    }

    /// Heap payload only: inline Vec/geometry already reside in PublishedOp/Op.
    /// Each native metadata_bytes includes its Arc header; no alias credit.
    pub(super) fn retained_bytes(&self) -> Result<usize, Error> {
        self.tiles.iter().try_fold(array_bytes::<CompactTrieTile>(self.tiles.capacity())?,
            |bytes, tile| add_bytes(bytes, tile.plan.metadata_bytes()))
    }
}

/// Pure coordinate mapping; last partial tile does not pad output lanes.
pub(super) fn output_word(first: usize, width: usize, index: usize) -> Result<(usize, usize), Error> {
    if width == 0 || width > 8192 { return Err(Error::Bounds); }
    let tile_lanes = width.checked_mul(ROWS).ok_or(Error::Bounds)?;
    let offset = (index / tile_lanes).checked_mul(2).ok_or(Error::Bounds)?;
    Ok((add_bytes(add_bytes(first, offset)?, 1)?, index % tile_lanes))
}

impl<G: ControllerAccounting> CompactGraph<'_, '_, G> {
    /// Explicit inert seam. Before adding any factory, close ordinary-input,
    /// history/full-head provenance, original PublicSource and source-work tickets.
    /// Then prepay actual metadata/primitive passes and admit_phase with named
    /// caller/factory overlaps, and admit_protocol_work(pending_work) BEFORE
    /// native Plan::new/Arc/reserve. `pending_execution_peak` covers only the
    /// native tile; it cannot replace those phase quotes.
    #[allow(dead_code)]
    fn lower_trie_inactive(&self) -> Result<CompactTrie, Error> {
        Err(Error::Binding)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_work_matches_each_native_counter() {
        for rows in [1, 8, 9, 30, 31, 32, 33] {
            let mut expected = WorkBudget::default();
            for start in (0..rows).step_by(ROWS) {
                expected = expected.checked_add(WorkBudget::local()).unwrap()
                    .checked_add(runtime::trie::Plan::work_for_geometry((rows - start).min(ROWS), 151936).unwrap()).unwrap();
            }
            assert_eq!(CompactTrie::pending_work(rows, 151936).unwrap(), expected);
        }
    }

    #[test]
    fn two_prefix_lookup_only_work_bound_not_request_admission() {
        // Full 8-row tile costs 9,511 including the gather; residual tiles
        // for 6, 7, and 1 rows cost 7,134, 8,324, and 1,203 respectively.
        for (initial, expected) in [(30, 72_524), (32, 77_291)] {
            let work = CompactTrie::pending_work(initial, 151936).unwrap()
                .checked_add(CompactTrie::pending_work(initial + 1, 151936).unwrap()).unwrap();
            work.limits().unwrap();
            assert_eq!(work.operations(), expected);
        }
    }

    #[test]
    fn sequential_execution_peak_is_a_tile_maximum_not_a_prefix_sum() {
        let full = Plan::peak_extra_bytes_for_geometry(ROWS, 151936, 896).unwrap();
        let one = Plan::peak_extra_bytes_for_geometry(1, 151936, 896).unwrap();
        assert!(one < full);
        assert_eq!(CompactTrie::pending_execution_peak(1, 151936, 896).unwrap(), one);
        for rows in [8, 9, 30, 31, 32, 33] {
            assert_eq!(CompactTrie::pending_execution_peak(rows, 151936, 896).unwrap(), full);
        }
    }

    #[test]
    fn malformed_geometry_and_overflow_refuse() {
        for (rows, vocabulary) in [(0, 5), (1, 1), (9, 262145), (usize::MAX, 151936)] {
            assert!(CompactTrie::pending_work(rows, vocabulary).is_err());
        }
        assert!(output_word(usize::MAX, 2, 0).is_err());
        assert!(output_word(0, 0, 0).is_err());
        assert!(output_word(0, usize::MAX, 0).is_err());
        assert!(runtime::trie::Plan::work_for_geometry(0, 5).is_err());
        assert!(runtime::trie::Plan::work_for_geometry(9, 5).is_err());
        assert!(CompactTrie::pending_execution_peak(0, 5, 3).is_err());
        assert!(CompactTrie::pending_execution_peak(32, 5, 0).is_err());
    }

    #[test]
    fn outputs_keep_adjacent_pair_coordinates_across_partial_tiles() {
        assert_eq!(output_word(10, 3, 23).unwrap(), (11, 23));
        assert_eq!(output_word(10, 3, 24).unwrap(), (13, 0));
        assert_eq!(output_word(10, 3, 26).unwrap(), (13, 2));
    }

    #[test]
    fn absent_owner_never_lends_plan() {
        // No Plan/proof/source authority fabricated to test this refusal.
        let empty = CompactTrie {
            tiles: Vec::new(),
            vocabulary: 5,
            width: 3,
            work: WorkBudget::default(),
        };
        for ordinal in [0, 1, usize::MAX] {
            assert!(empty.plan_owner(ordinal).is_err());
        }
    }
}
