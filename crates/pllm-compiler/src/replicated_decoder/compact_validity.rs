//! Compiler-local checked-row custody. No prefix-export or request acceptance issuer.
use super::*;
use super::ControllerAccounting;
use pllm_garble::shared_allocation::OwnedExternalCharge;
#[path = "compact_rms_admission.rs"]
pub(super) mod request_rms;
#[cfg(test)]
#[path = "compact_lookup_norm_tests.rs"]
mod lookup_norm_tests;

/// The original immutable import owner and its one continuing sticky scalar.
/// Never initialized from a caller's numeric ID or a purported bit interval.
pub(super) struct RequestValidity<'a> {
    original: &'a Builder,
    origin: Arc<()>,
    initial: Option<usize>,
    current: Option<usize>,
    // Compiler continuation epoch, not a runtime drain/copy assertion.
    epoch: usize,
}

impl<'a> RequestValidity<'a> {
    pub(super) fn source_request<G: ControllerAccounting>(
        original: &'a Builder,
        origin: Arc<()>,
        context: &request_origin::compact_storage::EmissionContext<'_, G>,
    ) -> Result<Self, Error> {
        context.check_imports(original)?;
        Ok(Self {
            original,
            origin,
            initial: context.history_input().and_then(|history| history.sticky()),
            current: context.history_input().and_then(|history| history.sticky()),
            epoch: context.request_epoch(),
        })
    }
    pub(super) fn original(original: &'a Builder, origin: Arc<()>) -> Self {
        Self {
            original,
            origin,
            initial: original.validity,
            current: original.validity,
            epoch: 0,
        }
    }

    pub(super) fn current(&self) -> Option<usize> {
        self.current
    }
    pub(super) fn initial(&self) -> Option<usize> {
        self.initial
    }

    pub(super) fn epoch(&self) -> usize {
        self.epoch
    }

    pub(super) fn check_frozen_owner(
        &self,
        original: &Builder,
        origin: &Arc<()>,
    ) -> Result<(), Error> {
        if !std::ptr::eq(self.original, original) || !Arc::ptr_eq(&self.origin, origin) {
            return Err(Error::Binding);
        }
        Ok(())
    }

    pub(super) fn check<G: ControllerAccounting>(&self, graph: &CompactGraph<'_, 'a, G>) -> Result<(), Error> {
        if !std::ptr::eq(self.original, graph.imports)
            || !Arc::ptr_eq(&self.origin, &graph.origin)
            || self.original.validity.is_some()
            || graph.cursor.checked_sub(graph.ops.len()) != Some(0)
        {
            // There is no genuine incoming prefix-export/sticky issuer yet.
            return Err(Error::Binding);
        }
        if graph.prebound_inputs.is_none() {
            // Genuine consumed source request is the other ORIGINAL input
            // issuer. It binds this live import allocation and semantic plan;
            // an arbitrary View/coordinate/digest still cannot enter custody.
            let context = graph.request_admission.ok_or(Error::Binding)?;
            context.check_imports(self.original)?;
            if !std::ptr::eq(
                &context.plan().plan().prefill,
                graph.frontier.semantic_graph(),
            ) {
                return Err(Error::Binding);
            }
        }
        Ok(())
    }

    pub(super) fn commit(&mut self, rows: &CheckedRows<'a>) -> Result<(), Error> {
        if !std::ptr::eq(self.original, rows.original)
            || !Arc::ptr_eq(&self.origin, &rows.input.origin)
            || self.current != rows.incoming
        {
            return Err(Error::Binding);
        }
        self.current = rows.outgoing;
        Ok(())
    }
}

const GUARD_TILE: usize = 128;
const MAX_GUARD_GROUP: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GuardShape {
    Single(u8),
    // Core checked-row capability; these rows are guard subtiles, NOT RMS rows.
    Rows(u8),
}

impl GuardShape {
    fn lanes(self) -> usize {
        match self {
            Self::Single(lanes) => usize::from(lanes),
            Self::Rows(tiles) => usize::from(tiles) * GUARD_TILE,
        }
    }

    fn constructions(self) -> [tensor::Construction; 2] {
        let lanes = self.lanes();
        [
            match self {
                Self::Single(_) => tensor::Construction::CheckedRange { lanes },
                Self::Rows(tiles) => tensor::Construction::CheckedRangeRows {
                    rows: usize::from(tiles),
                    width: GUARD_TILE,
                },
            },
            tensor::Construction::AllValid { lanes },
        ]
    }

    fn range_parameters(
        self,
        incoming: Interval,
        accepted: Interval,
    ) -> tensor::FactoryParameters<'static> {
        match self {
            Self::Single(_) => tensor::FactoryParameters::CheckedRange { incoming, accepted, fallback: 0 },
            Self::Rows(_) => tensor::FactoryParameters::CheckedRangeRows { incoming, accepted, fallback: 0 },
        }
    }

    // The Core Rows work recipe is exposed through a typed factory preflight,
    // not as a public direct work query or constructor.
    #[cfg(test)]
    fn rows_ticket(
        self,
        incoming: Interval,
        accepted: Interval,
    ) -> Result<tensor::WorkPreflight<'static>, Error> {
        let mut workspace = tensor::WorkPreflightWorkspace::empty();
        let [range, _] = self.constructions();
        range.bind(self.range_parameters(incoming, accepted))
            .and_then(|factory| factory.preflight(1, &mut workspace))
            .map_err(|_| Error::Bounds)
    }

    fn range_work(
        self,
        incoming: Interval,
        accepted: Interval,
        workspace: &mut tensor::RmsWorkWorkspace,
    ) -> Result<WorkBudget, Error> {
        match self {
            Self::Single(_) => tensor::Program::checked_range_work(self.lanes(), incoming, accepted, 0, workspace),
            #[cfg(test)]
            Self::Rows(_) => Ok(self.rows_ticket(incoming, accepted)?.summary().work),
            #[cfg(not(test))]
            Self::Rows(_) => Err(Error::Binding),
        }
    }

    fn build_local_range(
        self,
        incoming: Interval,
        accepted: Interval,
        #[cfg(test)] total: &mut WorkBudget,
    ) -> Result<tensor::Program, Error> {
        match self {
            Self::Single(_) => tensor::Program::checked_range(self.lanes(), incoming, accepted, 0),
            #[cfg(test)]
            Self::Rows(_) => {
                let ticket = self.rows_ticket(incoming, accepted)?;
                // Local compiler qualifier only. The aggregate (including RMS,
                // all-valid, sticky and preceding work) was already checked.
                let mut ledger = tensor::CallerWorkLedger::new(total,
                    puma::MAX_PROGRAM_OPERATIONS, puma::prss::MAX_PROGRAM_AES_BLOCKS)
                    .map_err(|_| Error::Bounds)?;
                let (part, tail) = ledger.admit(ticket).map_err(|_| Error::Bounds)?.into_parts();
                if tail.is_some() { return Err(Error::Binding); }
                let expected = part.summary();
                let output = part.build()?;
                if output.certificate() != tensor::ProducedCertificate::None
                    || output.program().work_budget() != expected.unit_work
                {
                    return Err(Error::Binding);
                }
                // CheckedRangeRows retains a checked identity extension, so the
                // proof-free output query is not applicable.
                let resources = output.program().resources()?;
                if resources.immutable_template_bytes > expected.construction.immutable_template_bytes
                    || resources.shared_admitted_bytes > puma::MAX_ADMITTED_BYTES
                {
                    return Err(Error::Bounds);
                }
                Ok(output.into_parts().0)
            }
            #[cfg(not(test))]
            Self::Rows(_) => Err(Error::Binding),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GuardLayout {
    Legacy,
    #[cfg(test)]
    Grouped,
}

impl GuardLayout {
    fn local() -> Self {
        #[cfg(test)]
        {
            TEST_GUARD_LAYOUT.with(|selected| selected.get())
        }
        #[cfg(not(test))]
        {
            Self::Legacy
        }
    }

    fn max_tiles(self) -> usize {
        match self {
            Self::Legacy => 1,
            #[cfg(test)]
            Self::Grouped => MAX_GUARD_GROUP,
        }
    }

    fn shape(self, remaining: usize) -> GuardShape {
        let full = remaining / GUARD_TILE;
        if self.max_tiles() > 1 && full != 0 {
            GuardShape::Rows(full.min(self.max_tiles()) as u8)
        } else {
            GuardShape::Single(remaining.min(GUARD_TILE) as u8)
        }
    }

    fn count(
        self,
        lanes: usize,
        bounds: impl FnMut(usize, usize) -> Result<Interval, Error>,
    ) -> Result<usize, Error> {
        if self == Self::Legacy {
            return Ok(lanes.div_ceil(GUARD_TILE));
        }
        self.groups(lanes, bounds).try_fold(0, |count, group| {
            group?;
            add_bytes(count, 1)
        })
    }

    fn groups(
        self,
        lanes: usize,
        mut bounds: impl FnMut(usize, usize) -> Result<Interval, Error>,
    ) -> impl Iterator<Item = Result<GuardGroup, Error>> {
        let mut start = 0;
        std::iter::from_fn(move || {
            if start == lanes {
                return None;
            }
            let group = (|| {
                let mut shape = self.shape(lanes - start);
                let incoming = bounds(start, shape.lanes().min(GUARD_TILE))?;
                if let GuardShape::Rows(limit) = shape {
                    let mut tiles = 1;
                    while tiles < limit {
                        if bounds(start + usize::from(tiles) * GUARD_TILE, GUARD_TILE)? != incoming {
                            break;
                        }
                        tiles += 1;
                    }
                    shape = GuardShape::Rows(tiles);
                }
                Ok(GuardGroup { start, shape, incoming })
            })();
            match &group {
                Ok(group) => start += group.shape.lanes(),
                Err(_) => start = lanes,
            }
            Some(group)
        })
    }

    fn work_control_bytes(self) -> Result<usize, Error> {
        match self {
            Self::Legacy => Ok(0),
            #[cfg(test)]
            Self::Grouped => {
                use std::mem::size_of;
                let r = tensor::WorkPreflightWorkspace::resources();
                [
                    r.workspace_bytes, 2 * r.factory_bytes, 2 * r.summary_bytes, r.ledger_bytes,
                    2 * r.build_result_bytes, 2 * r.ticket_result_bytes,
                    2 * size_of::<Result<tensor::AdmittedWorkSchedule<'_>, tensor::WorkPreflightError>>(),
                    2 * size_of::<Option<tensor::AdmittedFactory<'_>>>(),
                    size_of::<Result<tensor::Resources, Error>>(),
                    4 * size_of::<GuardGroup>(),
                    size_of::<WorkBudget>(),
                ].into_iter().try_fold(0, add_bytes)
            }
        }
    }

    fn seen_shape(
        self,
        lanes: usize,
        before: usize,
        shape: GuardShape,
        incoming: Option<Interval>,
        mut bounds: impl FnMut(usize, usize) -> Result<Interval, Error>,
    ) -> bool {
        if self == Self::Legacy {
            // Preserve the installed route's original bounds-walk census.
            return (0..before).any(|prior| {
                let start = prior * GUARD_TILE;
                self.shape(lanes - start) == shape
                    && incoming.is_none_or(|wanted| bounds(start, shape.lanes()).is_ok_and(|old| old == wanted))
            });
        }
        self.groups(lanes, bounds).take(before).any(|prior| {
            prior.is_ok_and(|old| if let Some(wanted) = incoming {
                old.shape == shape && old.incoming == wanted
            } else {
                old.shape.lanes() == shape.lanes()
            })
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GuardGroup {
    start: usize,
    shape: GuardShape,
    incoming: Interval,
}

fn guard_nodes(groups: usize, incoming: Option<usize>) -> Result<usize, Error> {
    groups.checked_mul(6)
        .and_then(|n| n.checked_sub(usize::from(groups != 0 && incoming.is_none())))
        .ok_or(Error::Bounds)
}

/// One contiguous run of identical guard factories. No per-lane reference array.
/// Name visibility supports the existing iterator/index associated types only;
/// storage fields and mutation remain private to compact lowering.
pub(in crate::replicated_decoder) struct GuardRun {
    first_group: usize,
    groups: usize,
    start: usize,
    shape: GuardShape,
    pub(super) incoming: Interval,
    pub(super) checked: Arc<tensor::Program>,
    owns_checked: bool,
    pub(super) all_valid: Arc<tensor::Program>,
    owns_valid: bool,
}

impl GuardRun {
    fn lane_span(&self) -> Result<usize, Error> {
        self.shape.lanes().checked_mul(self.groups).ok_or(Error::Bounds)
    }
}

pub(super) struct CheckedRows<'a> {
    original: &'a Builder,
    data: OwnedCheckedRows,
}
impl std::ops::Deref for CheckedRows<'_> {
    type Target = OwnedCheckedRows;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}
impl std::ops::DerefMut for CheckedRows<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

/// Same guarded native owners, with the lexical import borrow discharged only
/// after exact original-owner validation during consuming custody transfer.
#[derive(Clone)]
pub(super) struct OwnedCheckedRows {
    pub(super) input: PublishedView,
    pub(super) width: usize,
    pub(super) accepted: Interval,
    pub(super) first: usize,
    pub(super) incoming: Option<usize>,
    pub(super) outgoing: Option<usize>,
    pub(super) runs: GuardRuns,
    pub(super) work: WorkBudget,
}

/// Exact group extent, independently tracked coalesced live-run count. Every
/// Option entry is initialized before permit admission; unused entries stay None.
#[derive(Clone)]
pub(in crate::replicated_decoder) struct GuardRuns(Arc<RunStorage>);
struct RunStorage { slots: tensor::ExactStorage<Option<GuardRun>>, live: usize }

/// Fixture-only custody of ONE complete validated compact site, not a caller
/// selected source interval. Private owner borrow binds allocation and endpoints.
#[cfg(test)]
pub(in crate::replicated_decoder) struct BodyCheckFixtureWitness<'a> {
    rows: &'a OwnedCheckedRows,
    exclusive_end: usize,
}

#[cfg(test)]
impl BodyCheckFixtureWitness<'_> {
    pub(in crate::replicated_decoder) fn runs(&self) -> &GuardRuns { &self.rows.runs }
    pub(in crate::replicated_decoder) fn first(&self) -> usize { self.rows.first }
    pub(in crate::replicated_decoder) fn exclusive_end(&self) -> usize { self.exclusive_end }
    pub(in crate::replicated_decoder) fn incoming(&self) -> Option<usize> { self.rows.incoming }
    pub(in crate::replicated_decoder) fn outgoing(&self) -> Option<usize> { self.rows.outgoing }
    pub(in crate::replicated_decoder) fn accepted(&self) -> Interval { self.rows.accepted }
    pub(in crate::replicated_decoder) fn lanes(&self) -> usize { self.rows.input.lanes }
    pub(in crate::replicated_decoder) fn word(&self, lane: usize) -> Result<(usize, usize), Error> {
        self.rows.input.word(lane)
    }
    pub(in crate::replicated_decoder) fn work(&self) -> WorkBudget { self.rows.work }
}

#[cfg(test)]
impl OwnedCheckedRows {
    pub(super) fn body_check_fixture_witness(&self) -> Result<BodyCheckFixtureWitness<'_>, Error> {
        self.validate_owned(&self.input, self.first, self.width, self.incoming)?;
        if self.runs.is_empty() { return Err(Error::Binding); }
        let exclusive_end = self.first
            .checked_add(guard_nodes(self.runs.capacity(), self.incoming)?)
            .ok_or(Error::Bounds)?;
        Ok(BodyCheckFixtureWitness { rows: self, exclusive_end })
    }
}

/// Value-only continuation. No storage borrow or validation authority survives
/// dispatch. Fields stay private; a position is meaningful only for its runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct GuardPosition {
    run: usize,
    repetition: usize,
}

/// One logical guard invocation, borrowing the already-admitted factories.
/// `group` is the stored logical ordinal, not an expanded/native owner ID.
/// A future real-owner sink can ignore it and retain its own sticky owner.
pub(in crate::replicated_decoder) struct LogicalGuard<'s> {
    group: usize,
    pub(super) start: usize,
    pub(super) len: usize,
    pub(super) incoming: Interval,
    pub(super) sticky_product: bool,
    pub(super) checked: &'s Arc<tensor::Program>,
    pub(super) all_valid: &'s Arc<tensor::Program>,
}

impl<'s> LogicalGuard<'s> {
    pub(in crate::replicated_decoder) fn start(&self) -> usize { self.start }
    pub(in crate::replicated_decoder) fn len(&self) -> usize { self.len }
    pub(in crate::replicated_decoder) fn incoming(&self) -> Interval { self.incoming }
    pub(in crate::replicated_decoder) fn sticky_product(&self) -> bool { self.sticky_product }
    pub(in crate::replicated_decoder) fn checked(&self) -> &'s Arc<tensor::Program> { self.checked }
    pub(in crate::replicated_decoder) fn all_valid(&self) -> &'s Arc<tensor::Program> { self.all_valid }
}

impl GuardRuns {
    fn new() -> Self { Self(Arc::new(RunStorage { slots: tensor::ExactStorage::empty(), live: 0 })) }
    fn allocate(&mut self, tiles: usize) -> Result<(), Error> {
        Arc::get_mut(&mut self.0).ok_or(Error::Binding)?.slots.acquire_slots(tiles)
    }
    pub(super) fn capacity(&self) -> usize { self.0.slots.extent() }
    pub(super) fn len(&self) -> usize { self.0.live }
    pub(super) fn shares(&self, other: &Self) -> bool { Arc::ptr_eq(&self.0, &other.0) }
    fn is_empty(&self) -> bool { self.len() == 0 }
    fn iter(&self) -> impl Iterator<Item = &GuardRun> {
        // Building storage has no live runs and never escapes a failed operation.
        let ready = match &self.0.slots { tensor::ExactStorage::Ready(v) => &v[..], _ => &[] };
        ready.iter().take(self.0.live).filter_map(Option::as_ref)
    }
    pub(in crate::replicated_decoder) fn position(&self) -> GuardPosition {
        GuardPosition::default()
    }
    /// Constant-time lookup, not a row validator or a schedule constructor.
    /// Lane offset is derived from the repetition; no redundant offset state,
    /// prefix rescan, factory call, allocation, or Arc clone is needed.
    pub(in crate::replicated_decoder) fn current(
        &self,
        position: &GuardPosition,
        incoming: bool,
    ) -> Result<Option<LogicalGuard<'_>>, Error> {
        if position.run == self.0.live && position.repetition == 0 {
            return Ok(None);
        }
        if position.run >= self.0.live {
            return Err(Error::Binding);
        }
        let run = self.0.slots.ready()?.get(position.run)
            .and_then(Option::as_ref).ok_or(Error::Binding)?;
        if position.repetition >= run.groups {
            return Err(Error::Binding);
        }
        let len = run.shape.lanes();
        let offset = len.checked_mul(position.repetition).ok_or(Error::Bounds)?;
        let group = run.first_group.checked_add(position.repetition).ok_or(Error::Bounds)?;
        Ok(Some(LogicalGuard {
            group,
            start: run.start.checked_add(offset).ok_or(Error::Bounds)?,
            len,
            incoming: run.incoming,
            sticky_product: incoming || position.run != 0 || position.repetition != 0,
            checked: &run.checked,
            all_valid: &run.all_valid,
        }))
    }
    /// Commit one completed logical invocation. Pending callers simply retain
    /// their value position and reborrow `current` on their next dispatch.
    /// Errors leave the position unchanged; advancing the finish is a no-op.
    pub(in crate::replicated_decoder) fn advance(
        &self,
        position: &mut GuardPosition,
    ) -> Result<(), Error> {
        if self.current(position, false)?.is_none() {
            return Ok(());
        }
        let run = self.0.slots.ready()?.get(position.run)
            .and_then(Option::as_ref).ok_or(Error::Binding)?;
        let repetition = position.repetition.checked_add(1).ok_or(Error::Bounds)?;
        *position = if repetition == run.groups {
            GuardPosition { run: position.run.checked_add(1).ok_or(Error::Bounds)?, repetition: 0 }
        } else {
            GuardPosition { run: position.run, repetition }
        };
        Ok(())
    }
    /// Allocation-free, resumable site-flat traversal. RMS row boundaries do
    /// not split a guard group. No validation, factory work, or owner allocation
    /// happens here; the existing admission/validation path remains authoritative.
    pub(super) fn cursor(&self, incoming: bool) -> impl Iterator<Item = LogicalGuard<'_>> {
        let mut position = self.position();
        std::iter::from_fn(move || {
            let item = self.current(&position, incoming).expect("admitted guard position")?;
            self.advance(&mut position).expect("admitted guard advance");
            Some(item)
        })
    }
    fn last_mut(&mut self) -> Option<&mut GuardRun> {
        let storage = Arc::get_mut(&mut self.0)?;
        let index = storage.live.checked_sub(1)?;
        storage.slots.ready_mut().ok()?.get_mut(index)?.as_mut()
    }
    fn push(&mut self, run: GuardRun) -> Result<(), Error> {
        let storage = Arc::get_mut(&mut self.0).ok_or(Error::Binding)?;
        let slot = storage.slots.ready_mut()?.get_mut(storage.live).ok_or(Error::Bounds)?;
        if slot.is_some() { return Err(Error::Binding); }
        *slot = Some(run);
        storage.live += 1;
        Ok(())
    }
    pub(in crate::replicated_decoder) fn backing_bytes(&self) -> Result<usize, Error> {
        add_bytes(array_bytes::<Option<GuardRun>>(self.capacity())?,
            add_bytes(std::mem::size_of::<RunStorage>(), 2 * std::mem::size_of::<usize>())?)
    }
}
impl<'s> IntoIterator for &'s GuardRuns {
    type Item = &'s GuardRun;
    type IntoIter = std::iter::FilterMap<std::iter::Take<std::slice::Iter<'s, Option<GuardRun>>>, fn(&'s Option<GuardRun>) -> Option<&'s GuardRun>>;
    fn into_iter(self) -> Self::IntoIter {
        let ready = match &self.0.slots { tensor::ExactStorage::Ready(v) => &v[..], _ => &[] };
        ready.iter().take(self.0.live).filter_map(Option::as_ref)
    }
}
impl std::ops::Index<usize> for GuardRuns {
    type Output = GuardRun;
    fn index(&self, index: usize) -> &GuardRun {
        assert!(index < self.0.live, "coalesced run index");
        self.0.slots.ready().expect("live runs require ready slots")[index]
            .as_ref().expect("live run prefix must be initialized")
    }
}
impl CheckedRows<'_> {
    pub(super) fn into_owned(self, original: &Builder) -> Result<OwnedCheckedRows, Error> {
        if !std::ptr::eq(self.original, original) {
            return Err(Error::Binding);
        }
        Ok(self.data)
    }
}

/// Sealed ordered LOCAL row binding, not runtime acceptance or an energy proof.
/// Guarded case binds genuine factory safe outputs. Static alias preserves the
/// original owner/domain obligation exactly; it does not prove that declaration.
/// Neither a caller interval nor attention energy can construct this binding.
pub(super) struct SafeRow<'s, 'a> {
    rows: &'s CheckedRows<'a>,
    start: usize,
}

impl SafeRow<'_, '_> {
    pub(super) fn bounds(&self) -> Interval {
        self.rows.accepted
    }
    pub(super) fn word(&self, lane: usize) -> Result<(usize, usize), Error> {
        if lane >= self.rows.width {
            return Err(Error::Shape);
        }
        self.rows.word(self.start + lane)
    }
}

#[derive(Clone, Copy)]
pub(super) enum GuardGather {
    Original { start: usize },
    Native { owner: usize, start: usize },
}

pub(super) enum GuardCode<'s> {
    Gather(GuardGather),
    Checked {
        input: usize,
        program: &'s Arc<tensor::Program>,
    },
    AllValid {
        input: usize,
        program: &'s Arc<tensor::Program>,
    },
    Product {
        left: usize,
        right: usize,
    },
}

pub(super) struct GuardEvent<'s> {
    pub(super) owner: usize,
    pub(super) lanes: usize,
    pub(super) bounds: Interval,
    pub(super) code: GuardCode<'s>,
}

pub(super) type PreparedTransition<'a> = (
    Option<CheckedRows<'a>>,
    Interval,
    Option<u128>,
    WorkBudget,
    Option<tensor::AdmittedFactory<'a>>,
);

#[cfg(test)]
fn control_slots() -> Result<usize, Error> {
    control_slots_for::<OwnedExternalCharge>()
}

fn control_slots_for<G: ControllerAccounting>() -> Result<usize, Error> {
    use std::mem::size_of;
    let mut bytes = 0;
    for slot in [
        2 * size_of::<Result<PreparedTransition<'_>, Error>>(),
        size_of::<CheckedRows<'_>>(),
        size_of::<GuardRun>(),
        size_of::<SafeRow<'_, '_>>(),
        size_of::<LookupRow<'_, '_, '_, G>>(),
        2 * size_of::<Result<Option<LookupRow<'_, '_, '_, G>>, Error>>(),
        size_of::<[usize; 7]>(), // lookup metadata prepayment extents
        size_of::<std::collections::btree_map::Iter<'_, String, SourceTensor>>(),
        size_of::<std::slice::Iter<'_, BoundImport<'_>>>(),
        2 * size_of::<Option<(&String, &SourceTensor)>>(),
        4 * size_of::<tensor::Construction>(), // work_frames_for's construction controls
        2 * size_of::<tensor::ConstructionQuote>(),
        size_of::<Result<tensor::ConstructionQuote, tensor::ConstructionQuoteError>>(),
        4 * size_of::<Result<WorkBudget, Error>>(),
        2 * size_of::<WorkBudget>(),
    ] {
        bytes = add_bytes(bytes, slot)?;
    }
    Ok(bytes)
}

fn same_view(a: &PublishedView, b: &PublishedView) -> bool {
    Arc::ptr_eq(&a.origin, &b.origin)
        && a.slot == b.slot
        && a.mapping == b.mapping
        && a.start == b.start
        && a.lanes == b.lanes
        && a.logical == b.logical
        && a.order == b.order
        && a.import_slot == b.import_slot
        && a.bounds == b.bounds
        && a.shape == b.shape
        && a.rank == b.rank
}

impl OwnedCheckedRows {
    #[cfg(test)]
    pub(super) fn guard_tiles(&self) -> usize {
        self.runs.iter().map(|run| run.groups * run.shape.lanes().div_ceil(GUARD_TILE)).sum()
    }
    pub(super) fn nodes(&self) -> usize {
        // Extent and node arithmetic were checked before allocation.
        guard_nodes(self.runs.capacity(), self.incoming).expect("admitted guard extent")
    }

    pub(super) fn rows_first(&self) -> usize {
        self.first + self.nodes()
    }
    pub(super) fn guarded(&self) -> bool {
        !self.runs.is_empty()
    }

    fn group_first(&self, group: usize) -> usize {
        self.first + guard_nodes(group, self.incoming).expect("admitted guard prefix")
    }
}
impl<'a> CheckedRows<'a> {
    pub(super) fn row<'s>(
        &'s self,
        original: &Builder,
        input: &PublishedView,
        start: usize,
        width: usize,
    ) -> Result<SafeRow<'s, 'a>, Error> {
        if !std::ptr::eq(self.original, original) {
            return Err(Error::Binding);
        }
        self.data.validate_row(input, start, width)?;
        Ok(SafeRow { rows: self, start })
    }
}
impl OwnedCheckedRows {
    fn validate_row(&self, input: &PublishedView, start: usize, width: usize) -> Result<(), Error> {
        if width == 0
            || !same_view(&self.input, input)
            || width != self.width
            || start % width != 0
            || start.checked_add(width).is_none_or(|end| end > input.lanes)
        {
            return Err(Error::Binding);
        }
        Ok(())
    }
    pub(super) fn word(&self, lane: usize) -> Result<(usize, usize), Error> {
        if lane >= self.input.lanes {
            return Err(Error::Shape);
        }
        if self.runs.is_empty() {
            return self.input.word(lane);
        }
        // Legacy and single-subtile schedules still use direct indexing.
        if self.runs.capacity() == self.input.lanes.div_ceil(GUARD_TILE) {
            return Ok((self.group_first(lane / GUARD_TILE) + 2, lane % GUARD_TILE));
        }
        for run in &self.runs {
            let offset = lane.checked_sub(run.start).ok_or(Error::Binding)?;
            if offset < run.lane_span()? {
                let n = run.shape.lanes();
                return Ok((self.group_first(run.first_group + offset / n) + 2, offset % n));
            }
        }
        Err(Error::Binding)
    }

    pub(super) fn programs(&self) -> impl Iterator<Item = &Arc<tensor::Program>> {
        self.runs.iter().flat_map(|run| {
            [
                run.owns_checked.then_some(&run.checked),
                run.owns_valid.then_some(&run.all_valid),
            ]
            .into_iter()
            .flatten()
        })
    }

    pub(super) fn metadata_bytes(&self) -> Result<usize, Error> {
        self.runs.backing_bytes()
    }

    pub(super) fn baseline(&self) -> Result<usize, Error> {
        self.programs()
            .try_fold(self.metadata_bytes()?, |bytes, program| {
                add_bytes(bytes, program.immutable_template_bytes()?)
            })
    }
}
impl CheckedRows<'_> {
    pub(super) fn validate(
        &self,
        original: &Builder,
        input: &PublishedView,
        first: usize,
        width: usize,
        incoming: Option<usize>,
    ) -> Result<(), Error> {
        if !std::ptr::eq(self.original, original) {
            return Err(Error::Binding);
        }
        self.data.validate_owned(input, first, width, incoming)
    }
}
impl OwnedCheckedRows {
    /// Same original validator after consuming transfer discharged its Builder
    /// borrow. Input identity, geometry, guard Arcs, sticky links and work remain
    /// checked; this read-only method issues no proof or invocation authority.
    pub(super) fn validate_owned(
        &self,
        input: &PublishedView,
        first: usize,
        width: usize,
        incoming: Option<usize>,
    ) -> Result<(), Error> {
        self.validate_row(input, 0, width)?;
        if first != self.first || incoming != self.incoming {
            return Err(Error::Binding);
        }
        let mut groups = 0;
        let mut covered = 0;
        for run in &self.runs {
            let lanes = run.shape.lanes();
            let end = add_bytes(covered, run.lane_span()?)?;
            if run.first_group != groups
                || run.groups == 0
                || run.start != covered
                || covered % GUARD_TILE != 0
                || end > input.lanes
                || (match run.shape {
                    GuardShape::Single(n) => {
                        n == 0 || lanes > GUARD_TILE
                            || (lanes < GUARD_TILE && (run.groups != 1 || end != input.lanes))
                    }
                    GuardShape::Rows(n) => !(1..=MAX_GUARD_GROUP).contains(&usize::from(n)),
                })
                || run.checked.lanes() != lanes
                || run.checked.output_lanes() != lanes
                || run.checked.validity_lanes() != Some(lanes)
                || run.checked.output_bounds() != self.accepted
                || run.all_valid.lanes() != lanes
                || run.all_valid.output_lanes() != 1
                || run.all_valid.validity_lanes().is_some()
            {
                return Err(Error::Binding);
            }
            groups = add_bytes(groups, run.groups)?;
            covered = end;
        }
        if groups != self.runs.capacity() {
            return Err(Error::Binding);
        }
        let outgoing = if groups == 0 {
            incoming
        } else {
            if covered != input.lanes {
                return Err(Error::Binding);
            }
            Some(add_bytes(self.first, guard_nodes(groups, incoming)? - 1)?)
        };
        if self.outgoing != outgoing {
            return Err(Error::Binding);
        }
        let mut actual = WorkBudget::default();
        for run in &self.runs {
            actual = actual.checked_add(
                run.checked
                    .work_budget()
                    .checked_add(run.all_valid.work_budget())?
                    .checked_mul(run.groups as u64)?,
            )?;
        }
        if groups > 0 {
            actual = actual.checked_add(
                WorkBudget::product(1, false)?
                    .checked_mul((groups - usize::from(incoming.is_none())) as u64)?,
            )?;
        }
        if actual != self.work {
            return Err(Error::Binding);
        }
        Ok(())
    }
}
impl OwnedCheckedRows {
    /// One original traversal shared by hashing and frozen schedule publication.
    /// All these events precede every RMS row event, including heterogeneous runs.
    pub(super) fn visit<'s>(
        &'s self,
        visit: &mut impl FnMut(GuardEvent<'s>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let bits = Interval::new(0, 1)?;
        let owner_bounds = Interval::new(self.accepted.lower(), self.accepted.upper().max(1))?;
        let mut previous = self.incoming;
        for guard in self.runs.cursor(self.incoming.is_some()) {
            let first = self.group_first(guard.group);
            let n = guard.len;
            visit(GuardEvent {
                owner: first,
                lanes: n,
                bounds: guard.incoming,
                code: GuardCode::Gather(GuardGather::Original { start: guard.start }),
            })?;
            visit(GuardEvent {
                owner: first + 1,
                lanes: 2 * n,
                bounds: owner_bounds,
                code: GuardCode::Checked {
                    input: first,
                    program: guard.checked,
                },
            })?;
            visit(GuardEvent {
                owner: first + 2,
                lanes: n,
                bounds: self.accepted,
                code: GuardCode::Gather(GuardGather::Native {
                    owner: first + 1,
                    start: 0,
                }),
            })?;
            visit(GuardEvent {
                owner: first + 3,
                lanes: n,
                bounds: bits,
                code: GuardCode::Gather(GuardGather::Native {
                    owner: first + 1,
                    start: n,
                }),
            })?;
            visit(GuardEvent {
                owner: first + 4,
                lanes: 1,
                bounds: bits,
                code: GuardCode::AllValid {
                    input: first + 3,
                    program: guard.all_valid,
                },
            })?;
            previous = Some(if guard.sticky_product {
                // The logical rule only tracks presence. Expanded owner
                // assignment and the final outgoing check stay in this sink.
                let left = previous.expect("incoming or preceding guard sticky");
                visit(GuardEvent {
                    owner: first + 5,
                    lanes: 1,
                    bounds: bits,
                    code: GuardCode::Product {
                        left,
                        right: first + 4,
                    },
                })?;
                first + 5
            } else {
                first + 4
            });
        }
        if previous != self.outgoing {
            return Err(Error::Binding);
        }
        Ok(())
    }
}

/// Exact original gather hull, from original nodes or compiler-owned output
/// publications. This is numeric metadata, NOT a validity/row certificate issuer.
pub(super) fn input_bounds<G: ControllerAccounting>(
    graph: &CompactGraph<'_, '_, G>,
    view: &PublishedView,
    start: usize,
    lanes: usize,
) -> Result<Interval, Error> {
    graph.validate_view(view)?;
    if lanes == 0 || start.checked_add(lanes).is_none_or(|end| end > view.lanes) {
        return Err(Error::Shape);
    }
    let mut lo = i64::MAX;
    let mut hi = i64::MIN;
    for lane in start..start + lanes {
        let (owner, _) = view.word(lane)?;
        let bounds = if let Some(node) = graph.imports.nodes.get(owner) {
            node.bounds
        } else {
            let op = graph
                .ops
                .iter()
                .rev()
                .find(|op| {
                    op.first <= owner
                        && !matches!(
                            op.kind,
                            PublishedKind::Reshape
                                | PublishedKind::KvInitialize { .. }
                                | PublishedKind::CacheSuffix
                                | PublishedKind::LastToken { .. }
                                | PublishedKind::TokenFeedback
                        )
                })
                .ok_or(Error::Binding)?;
            match &op.kind {
                PublishedKind::Rotary(rows) => {
                    let offset = owner - op.first;
                    if offset % 2 != 1 {
                        return Err(Error::Binding);
                    }
                    rows.native.get(offset / 2).ok_or(Error::Binding)?.bounds
                }
                PublishedKind::RmsNorm {
                    program, checked, ..
                } => {
                    let first = checked.as_ref().map_or(op.first, |rows| rows.rows_first());
                    if owner < first || (owner - first) % 2 != 1 {
                        return Err(Error::Binding);
                    }
                    program.output_bounds()
                }
                PublishedKind::Projection { bias, .. } => {
                    let slot = op.output.slot.ok_or(Error::Binding)?;
                    let floor = graph.kernel(slot)?.output_bounds()?;
                    let bounds = if let Some(bias) = bias {
                        if owner < op.first + 3 || (owner - op.first - 3) % 3 != 2 {
                            return Err(Error::Binding);
                        }
                        bias.coefficients.output_bounds(InputBounds {
                            left: floor,
                            right: graph
                                .imports
                                .nodes
                                .get(bias.owner)
                                .ok_or(Error::Binding)?
                                .bounds,
                        })?
                    } else {
                        if owner != op.first + 2 {
                            return Err(Error::Binding);
                        }
                        floor
                    };
                    if bounds != op.output.bounds {
                        return Err(Error::Binding);
                    }
                    bounds
                }
                PublishedKind::Silu => {
                    if owner != op.first + 1 {
                        return Err(Error::Binding);
                    }
                    graph
                        .kernel(op.output.slot.ok_or(Error::Binding)?)?
                        .output_bounds()?
                }
                PublishedKind::Binary { right, product, .. } => {
                    let offset = owner - op.first;
                    if offset % 3 != 2 {
                        return Err(Error::Binding);
                    }
                    let start = 128 * (offset / 3);
                    let n = op
                        .output
                        .lanes
                        .checked_sub(start)
                        .ok_or(Error::Binding)?
                        .min(128);
                    let bounds = InputBounds {
                        left: input_bounds(graph, &op.input, start, n)?,
                        right: input_bounds(graph, right, start, n)?,
                    };
                    let exact = if *product {
                        product_bounds(bounds, 1, false, true, None)?
                    } else {
                        affine(1, 1, 0).output_bounds(bounds)?
                    };
                    // Existing binary publication is uniform. Do not silently
                    // accept a newly heterogeneous predecessor it cannot encode.
                    if exact != op.output.bounds {
                        return Err(Error::Binding);
                    }
                    exact
                }
                PublishedKind::TokenLookup { weight, .. } => {
                    if (owner - op.first) % 3 != 2 {
                        return Err(Error::Binding);
                    }
                    graph
                        .imports
                        .nodes
                        .get(*weight)
                        .ok_or(Error::Binding)?
                        .bounds
                }
                _ => return Err(Error::Binding),
            }
        };
        lo = lo.min(bounds.lower());
        hi = hi.max(bounds.upper());
    }
    Interval::new(lo, hi)
}

/// Exact ordered GENERAL row lineage only. A whole-row permutation may move a
/// row, but cannot change its original full width or supply attention energy.
pub(super) fn row_energy<G: ControllerAccounting>(
    graph: &CompactGraph<'_, '_, G>,
    input: &PublishedView,
    row: usize,
) -> Result<Option<u128>, Error> {
    row_energy_for(graph, input, row, false)
}

// Lookup proofs are enabled only inside the already-admitted RMS preparation
// frame. Rotary/attention callers of row_energy retain their existing contract.
fn row_energy_for<G: ControllerAccounting>(
    graph: &CompactGraph<'_, '_, G>,
    input: &PublishedView,
    row: usize,
    lookup: bool,
) -> Result<Option<u128>, Error> {
    let width = input.logical.row_width();
    if row >= input.lanes / width {
        return Err(Error::Shape);
    }
    let Some(slot) = input.slot else {
        return Ok(None);
    };
    match &graph.ops[slot].kind {
        PublishedKind::Reshape
        | PublishedKind::LastToken { .. }
        | PublishedKind::TokenFeedback
        | PublishedKind::KvInitialize { .. }
        | PublishedKind::CacheSuffix => {
            let Some((original, start)) = graph.alias_range(input, row * width, width)? else {
                return Ok(None);
            };
            if original.logical.row_width() != width || start % width != 0 {
                return Ok(None);
            }
            row_energy_for(graph, original, start / width, lookup)
        }
        PublishedKind::TokenLookup { .. } if lookup => LookupRow::original(graph, input, row)?
            .map(|proof| proof.energy(graph, input, row))
            .transpose(),
        PublishedKind::RmsNorm { output_energy, .. } => Ok(Some(*output_energy)),
        PublishedKind::Binary { row_energy, .. } => Ok(*row_energy),
        _ => Ok(graph.complete_row(input, row)?.map(|proof| proof.energy)),
    }
}

/// Ephemeral compiler-local custody, never a digest/caller-B issuer. Borrowing
/// the original graph retains its genuine request, import and source owners;
/// the producer and ordered row cannot be exchanged for a same-budget graph.
struct LookupRow<'s, 'g, 'a, G: ControllerAccounting = OwnedExternalCharge> {
    graph: &'s CompactGraph<'g, 'a, G>,
    producer: &'s PublishedOp<'a, G>,
    input: &'s PublishedView,
    source: &'a SourceTensor,
    start: usize,
    width: usize,
    epoch: usize,
}

impl<'s, 'g, 'a, G: ControllerAccounting> LookupRow<'s, 'g, 'a, G> {
    fn original(
        graph: &'s CompactGraph<'g, 'a, G>,
        input: &'s PublishedView,
        row: usize,
    ) -> Result<Option<Self>, Error> {
        let context = graph.request_admission.ok_or(Error::Binding)?;
        context.check_open()?;
        if graph.prebound_inputs.is_some() || context.request_epoch() != 0 || context.history_input().is_some() {
            // No continuation/row-transport authority is generalized here.
            return Err(Error::Binding);
        }
        let slot = input.slot.ok_or(Error::Binding)?;
        let producer = graph.ops.get(slot).ok_or(Error::Binding)?;
        let PublishedKind::TokenLookup { weight, source, plan } = &producer.kind else {
            return Err(Error::Binding);
        };
        let [vocabulary, width] = source.shape.as_slice() else {
            return Err(Error::Binding);
        };
        let node = graph.imports.nodes.get(*weight).ok_or(Error::Binding)?;
        let Code::PublicInput {
            key, digest, row_l1, row_squared_norm, row_l1_squared_sum,
        } = &node.code else {
            return Err(Error::Binding);
        };
        // Debit the ORIGINAL continuing ledger before the new source/import
        // walks and proof construction. No fresh reservation, reset or tariff.
        request_rms::prepay_lookup_proof(graph, key.len())?;
        graph.validity.check(graph)?;
        graph.validate_view(input)?;
        graph.validate_view(&producer.input)?;
        if !std::ptr::eq(graph.sources, context.registry().source_records())
            || graph.validity.epoch() != context.request_epoch()
            || !same_view(input, &producer.output)
            || input.order != LaneOrder::Linear
            || input.start != 0
            || *vocabulary != plan.vocabulary
            || input.logical.row_width() != *width
            || producer.input.lanes.checked_mul(*width) != Some(input.lanes)
        {
            return Err(Error::Binding);
        }
        let token = graph.bound_imports.iter()
            .find(|bound| bound.semantic == "input.tokens")
            .ok_or(Error::Binding)?;
        if !same_view(&producer.input, &token.view) {
            return Err(Error::Binding);
        }
        let (name, retained) = graph.sources.iter()
            .find(|(_, record)| std::ptr::eq(*record, *source))
            .ok_or(Error::Binding)?;
        if name != key
            || retained.public_q18.is_some()
            || node.lanes != plan.vocabulary.checked_mul(*width).ok_or(Error::Bounds)?
            || node.bounds != Interval::new(retained.lower, retained.upper)?
            || retained.digest != *digest
            || retained.row_l1 != *row_l1
            || retained.row_squared_norm != *row_squared_norm
            || retained.row_l1_squared_sum != *row_l1_squared_sum
        {
            return Err(Error::Binding);
        }
        let start = row.checked_mul(*width).ok_or(Error::Bounds)?;
        if row >= producer.input.lanes || start.checked_add(*width).is_none_or(|end| end > input.lanes) {
            return Err(Error::Shape);
        }
        if retained.row_squared_norm.is_none() {
            // No new premise: the legacy certified recipe must still stand on
            // its own. A malformed owner above never takes this absence branch.
            return Ok(None);
        }
        Ok(Some(Self {
            graph, producer, input, source: retained, start, width: *width,
            epoch: context.request_epoch(),
        }))
    }

    fn energy(self, graph: &CompactGraph<'g, 'a, G>, input: &PublishedView, row: usize) -> Result<u128, Error> {
        let context = graph.request_admission.ok_or(Error::Binding)?;
        context.check_open()?;
        if !std::ptr::eq(self.graph, graph)
            || !same_view(self.input, input)
            || row.checked_mul(self.width) != Some(self.start)
            || context.request_epoch() != self.epoch
            || context.history_input().is_some()
            || !std::ptr::eq(graph.ops.get(input.slot.ok_or(Error::Binding)?).ok_or(Error::Binding)?, self.producer)
        {
            return Err(Error::Binding);
        }
        // Publisher statistic: sum of squared ENCODED integers, not Q18 energy.
        // Existing source_binding/import trust only; no new authentication.
        self.source.row_squared_norm.ok_or(Error::Binding)
    }
}

pub(super) fn guarded_energy<G: ControllerAccounting>(
    graph: &CompactGraph<'_, '_, G>,
    input: &PublishedView,
    row: usize,
    bound: Option<i64>,
) -> Result<Option<u128>, Error> {
    // Only the initial genuine request opts into the new proof path. Other
    // epochs/legacy qualifiers keep their own pre-existing certified contract;
    // a failed proof attempt below is never converted into that legacy path.
    let lookup = graph.prebound_inputs.is_none() && graph.request_admission.is_some_and(|context| {
        context.request_epoch() == 0 && context.history_input().is_none()
    });
    let energy = row_energy_for(graph, input, row, lookup)?;
    let Some(bound) = bound else {
        return Ok(energy);
    };
    let cap = crate::replicated_decoder::checked_row_energy::cap_energy(
        input.logical.row_width(),
        bound,
    )?;
    // The owned safe-zero guard preserves E(y)<=min(B,n*C^2). At equality
    // the ordinary guarded interval already supplies the cap; only a strict
    // row-energy improvement selects the new premise. B=0 remains legitimate.
    Ok(energy.and_then(|energy| {
        crate::replicated_decoder::checked_row_energy::strict_improvement(energy, cap)
    }))
}

fn previous_runs<'s, G: ControllerAccounting>(graph: &'s CompactGraph<'_, '_, G>) -> impl Iterator<Item = &'s GuardRun> {
    graph
        .ops
        .iter()
        .filter_map(|op| match &op.kind {
            PublishedKind::RmsNorm {
                checked: Some(rows),
                ..
            } => Some(rows),
            _ => None,
        })
        .flat_map(|rows| rows.runs.iter())
}

// The lookup witness always prices Legacy, independent of the test selector.
#[cfg(test)]
fn work_frames(width: usize, gamma_len: usize, lanes: usize) -> Result<usize, Error> {
    work_frames_for(GuardLayout::Legacy, width, gamma_len, lanes)
}

/// Use Core's construction envelopes in addition to the fixed work workspaces.
fn work_frames_for(
    layout: GuardLayout,
    width: usize,
    gamma_len: usize,
    lanes: usize,
) -> Result<usize, Error> {
    let mut bytes = 0;
    for construction in [
        tensor::Construction::RmsNormCertified {
            rows: 1,
            width,
            gamma_len,
        },
        tensor::Construction::RmsNormWithInputNorm {
            rows: 1,
            width,
            gamma_len,
        },
    ] {
        bytes = bytes.max(native_construction_quote(construction)?.new_peak_bytes);
    }
    Ok(bytes.max(guard_work_frames(layout, lanes)?))
}

/// Enumerate all guard shapes possible at this extent, without a native work
/// query or an additional walk of the input bounds.
fn guard_work_frames(layout: GuardLayout, lanes: usize) -> Result<usize, Error> {
    let mut bytes = 0;
    let mut include = |shape: GuardShape| {
        for construction in shape.constructions() {
            bytes = bytes.max(native_construction_quote(construction)?.new_peak_bytes);
        }
        Ok::<(), Error>(())
    };
    match layout.shape(lanes) {
        // Keep the legacy quote, even for aliases.
        single @ GuardShape::Single(_) => include(single)?,
        GuardShape::Rows(max) => {
            // Heterogeneous bounds can force any shorter full group.
            for tiles in 1..=max {
                include(GuardShape::Rows(tiles))?;
            }
            let tail = lanes % GUARD_TILE;
            if tail != 0 {
                include(layout.shape(tail))?;
            }
        }
    }
    Ok(bytes)
}

/// Known original work before compact container factories. Only direct original
/// state declarations at region start qualify. No unpublished producer proof or
/// numeric recipe is reconstructed from a declared future output envelope.
pub(super) fn pending_input_work_for<G: ControllerAccounting>(
    imports: &Builder,
    semantic: &DecoderGraph,
    start: usize,
    sources: &BTreeMap<String, SourceTensor>,
    baseline: usize,
    cap: usize,
) -> Result<(WorkBudget, usize), Error> {
    let mut work = WorkBudget::default();
    let mut peak = baseline;
    let mut sticky = imports.validity.is_some();
    if start != 0 || !imports.public_weights {
        return Ok((work, peak));
    }
    // This preflight is for bound local imports, not authenticated requests.
    let layout = GuardLayout::local();
    for op in &semantic.operations {
        if op.operator != Op::RmsNorm
            || op.inputs.len() != 1
            || op.attributes.get("weight_offset").and_then(|v| v.as_i64()) != Some(0)
        {
            break;
        }
        let Some(state) = semantic
            .state_inputs
            .iter()
            .find(|state| state.id == op.inputs[0])
        else {
            break;
        };
        let Some(node) = imports
            .nodes
            .iter()
            .find(|node| matches!(&node.code, Code::Input(key) if key == &state.id))
        else {
            break;
        };
        let Some(gamma) = op
            .attributes
            .get("weight")
            .and_then(|v| v.as_str())
            .and_then(|key| sources.get(key))
        else {
            break;
        };
        let Some(coefficients) = gamma.public_q18.as_ref() else {
            break;
        };
        let [1, rows, width] = state.shape.as_slice() else {
            break;
        };
        let (rows, width) = (
            usize::try_from(*rows).map_err(|_| Error::Bounds)?,
            usize::try_from(*width).map_err(|_| Error::Bounds)?,
        );
        if rows == 0
            || width == 0
            || rows.checked_mul(width) != Some(node.lanes)
            || state.shape != op.output_shape
            || gamma.shape != [width]
        {
            break;
        }
        let extra = add_bytes(layout.work_control_bytes()?, add_bytes(
            compact_norm::driver_slots_for::<G>()?,
            add_bytes(
                tensor::RmsWorkWorkspace::workspace_bytes(),
                work_frames_for(layout, width, coefficients.len(), node.lanes)?,
            )?,
        )?)?;
        peak = peak.max(add_bytes(baseline, extra)?);
        if peak > cap.min(MAX_PROGRAM_BYTES) {
            return Err(Error::Bounds);
        }
        let mut workspace = tensor::RmsWorkWorkspace::empty();
        let mut bounds = node.bounds;
        if let Some(bound) = imports.checked_bound {
            if bound < 0 {
                return Err(Error::Bounds);
            }
            let accepted = Interval::new(-bound, bound)?;
            if bounds.lower() < accepted.lower() || bounds.upper() > accepted.upper() {
                for group in layout.groups(node.lanes, |_, _| Ok(bounds)) {
                    let shape = group?.shape;
                    work = work
                        .checked_add(shape.range_work(bounds, accepted, &mut workspace)?)?
                        .checked_add(tensor::Program::all_valid_work(shape.lanes(), &mut workspace)?)?;
                    if sticky {
                        work = work.checked_add(WorkBudget::product(1, false)?)?;
                    }
                    sticky = true;
                }
                bounds = accepted;
            }
        }
        work = work.checked_add(
            tensor::Program::rms_norm_certified_work(
                1,
                width,
                bounds,
                coefficients,
                &mut workspace,
            )?
            .checked_mul(rows as u64)?,
        )?;
    }
    Ok((work, peak))
}

/// Quote native work and ALL pending native/control backing before Vec, Program
/// or Arc construction. Workspace is native-owned fixed metadata, not a recipe.
pub(super) fn prepare<'a, G: ControllerAccounting>(
    graph: &CompactGraph<'_, 'a, G>,
    input: &PublishedView,
    width: usize,
    gamma: &'a SourceTensor,
) -> Result<PreparedTransition<'a>, Error> {
    use std::mem::size_of;
    let checked = graph.imports.checked_bound;
    let incoming = input_bounds(graph, input, 0, input.lanes)?;
    let accepted = match checked {
        Some(bound) if bound >= 0 => Interval::new(-bound, bound)?,
        Some(_) => return Err(Error::Bounds),
        None => incoming,
    };
    if checked.is_some() {
        graph.validity.check(graph)?;
    }
    let guarded = checked.is_some()
        && (incoming.lower() < accepted.lower() || incoming.upper() > accepted.upper());
    let layout = if graph.request_admission.is_none() {
        GuardLayout::local()
    } else {
        GuardLayout::Legacy
    };
    let guard_lanes = if guarded { input.lanes } else { 0 };
    let bounds_at = |start, lanes| input_bounds(graph, input, start, lanes);
    let groups = || layout.groups(guard_lanes, bounds_at);
    let count = layout.count(guard_lanes, bounds_at)?;
    let nodes = guard_nodes(count, graph.validity.current())?;
    let end = add_bytes(
        add_bytes(graph.next, nodes)?,
        (input.lanes / width).checked_mul(2).ok_or(Error::Bounds)?,
    )?;
    if end > MAX_NODES {
        return Err(Error::Bounds);
    }
    let storage = add_bytes(array_bytes::<Option<GuardRun>>(count)?,
        add_bytes(std::mem::size_of::<RunStorage>(), 2 * std::mem::size_of::<usize>())?)?;
    let gamma_bytes = add_bytes(
        size_of::<SourceTensor>(),
        add_bytes(
            array_bytes::<usize>(gamma.shape.capacity())?,
            array_bytes::<i64>(gamma.public_q18.as_ref().map_or(0, |v| v.capacity()))?,
        )?,
    )?;
    let ticket_slots = if graph.request_admission.is_some() {
        request_rms::slots(count)?
    } else {
        0
    };
    let controls = add_bytes(
        add_bytes(add_bytes(storage, control_slots_for::<G>()?)?, ticket_slots)?,
        layout.work_control_bytes()?,
    )?;
    let baseline = add_bytes(add_bytes(graph.baseline()?, gamma_bytes)?, controls)?;
    let admit = |extra| {
        graph.admit_total_with_source(
            add_bytes(graph.outside_owner_bytes, add_bytes(baseline, extra)?)?,
            gamma_bytes,
        )?;
        if let Some(context) = graph.request_admission {
            context.admit_phase(
                add_bytes(
                    add_bytes(controls, graph.contraction_control_bytes.get())?,
                    extra,
                )?,
                0,
            )?;
        }
        Ok::<(), Error>(())
    };
    admit(add_bytes(
        compact_norm::driver_slots_for::<G>()?,
        add_bytes(
            tensor::RmsWorkWorkspace::workspace_bytes(),
            work_frames_for(
                layout,
                width,
                gamma.public_q18.as_ref().map_or(0, |v| v.len()),
                input.lanes,
            )?,
        )?,
    )?)?;
    // BEFORE fixed-workspace initialization, even when work will reject.
    let mut workspace = tensor::RmsWorkWorkspace::empty();
    let mut guard_work = WorkBudget::default();
    let mut retained = 0;
    let mut peak = 0;
    let mut last = None;
    for (index, group) in groups().enumerate() {
        let GuardGroup { shape, incoming: bounds, .. } = group?;
        let n = shape.lanes();
        let mut price = || -> Result<(WorkBudget, WorkBudget), Error> {
            Ok((shape.range_work(bounds, accepted, &mut workspace)?,
                tensor::Program::all_valid_work(n, &mut workspace)?))
        };
        let (range_work, valid_work) = match last {
            Some((old_shape, old_bounds, range, valid)) if old_shape == shape && old_bounds == bounds => (range, valid),
            _ => price()?,
        };
        last = Some((shape, bounds, range_work, valid_work));
        guard_work = guard_work
            .checked_add(range_work)?
            .checked_add(valid_work)?;
        if index > 0 || graph.validity.current().is_some() {
            guard_work = guard_work.checked_add(WorkBudget::product(1, false)?)?;
        }
        // Exact source-bound key, not bounds-only proof or Program-digest authority.
        let seen_range = previous_runs(graph).any(|run| {
            run.shape == shape && run.incoming == bounds && run.checked.output_bounds() == accepted
        }) || layout.seen_shape(guard_lanes, index, shape, Some(bounds), bounds_at);
        let seen_valid = previous_runs(graph).any(|run| run.shape.lanes() == n)
            || layout.seen_shape(guard_lanes, index, shape, None, bounds_at);
        let [range, valid] = shape.constructions();
        for construction in [
            (!seen_range).then_some(range),
            (!seen_valid).then_some(valid),
        ]
        .into_iter()
        .flatten()
        {
            let quote = native_construction_quote(construction)?;
            peak = peak.max(add_bytes(retained, quote.new_peak_bytes)?);
            retained = add_bytes(retained, quote.immutable_template_bytes)?;
        }
    }
    // Native guard validation/work always wins over any later RMS recipe error.
    let coefficients = gamma.public_q18.as_ref().ok_or(Error::Binding)?;
    let bounds = if guarded { accepted } else { incoming };
    let energy = guarded_energy(graph, input, 0, if guarded { checked } else { None })?;
    if !guarded && input_bounds(graph, input, 0, width)? != bounds {
        return Err(Error::Binding);
    }
    for row in 1..input.lanes / width {
        if !guarded && input_bounds(graph, input, row * width, width)? != bounds {
            // No common original RMS template for these row domains.
            return Err(Error::Binding);
        }
        if guarded_energy(graph, input, row, if guarded { checked } else { None })? != energy {
            // Current compact RMS publication has one row template. Never widen
            // heterogeneous proof obligations into a different original factory.
            return Err(Error::Binding);
        }
    }
    let row_work = if let Some(energy) = energy {
        tensor::Program::rms_norm_with_input_norm_work(
            1,
            width,
            bounds,
            coefficients,
            energy,
            &mut workspace,
        )?
    } else {
        tensor::Program::rms_norm_certified_work(1, width, bounds, coefficients, &mut workspace)?
    };
    let work = guard_work.checked_add(row_work.checked_mul((input.lanes / width) as u64)?)?;
    let aggregate = graph.work.checked_add(work)?;
    aggregate.limits()?;
    if let Some(owner) = &graph.prebound_inputs {
        owner.work.checked_add(aggregate)?.limits()?;
    }
    let construction = if energy.is_some() {
        tensor::Construction::RmsNormWithInputNorm {
            rows: 1,
            width,
            gamma_len: coefficients.len(),
        }
    } else {
        tensor::Construction::RmsNormCertified {
            rows: 1,
            width,
            gamma_len: coefficients.len(),
        }
    };
    let quote = native_construction_quote(construction)?;
    // The fixed workspace remains in THIS callframe through guard capture.
    // RMS construction is later, after this frame returns to the shared driver.
    let guard_peak = add_bytes(
        peak,
        add_bytes(
            tensor::RmsWorkWorkspace::workspace_bytes(),
            compact_norm::driver_slots_for::<G>()?,
        )?,
    )?;
    let rms_peak = add_bytes(
        add_bytes(retained, quote.new_peak_bytes)?,
        compact_norm::factory_slots_for::<G>()?,
    )?;
    admit(guard_peak.max(rms_peak))?;
    // Original guard/work validation above still precedes RMS binding. Capture
    // and debit ALL guards, scalar sticky uses and RMS row invocations now,
    // before GuardRun allocation or the FIRST native constructor below.
    let request_tickets = request_rms::prepare(
        graph,
        input,
        request_rms::RequestNorm {
            width,
            gamma,
            accepted,
            bounds,
            energy,
            layout,
            guard_lanes,
            count,
            controls,
        },
    )?;
    let rms_part = None;
    if checked.is_none() {
        return Ok((None, bounds, energy, work, rms_part));
    }
    let mut local_rows = None;
    let mut pending = if request_tickets { Some(graph.rms_pending.borrow_mut()) } else { None };
    let (rows, mut tickets) = if let Some(owner) = pending.as_mut() {
        let request_rms::Tickets { rows, guards, .. } = owner.as_mut().ok_or(Error::Binding)?;
        let rows = rows.as_mut().ok_or(Error::Binding)?;
        rows.work = guard_work;
        (rows, Some(guards))
    } else {
        local_rows = Some(OwnedCheckedRows {
            input: input.clone(),
            width,
            accepted: bounds,
            first: graph.next,
            incoming: graph.validity.current(),
            outgoing: graph.validity.current(),
            runs: GuardRuns::new(),
            work: guard_work,
        });
        let rows = local_rows.as_mut().ok_or(Error::Binding)?;
        rows.runs.allocate(count)?;
        (rows, None)
    };
    if count != 0 {
        #[cfg(test)]
        STORAGE.with(|n| n.set(n.get() + 1));
        if rows.runs.capacity() != count {
            return Err(Error::Allocation);
        }
    }
    #[cfg(test)]
    let mut local_work = graph.prebound_inputs.as_ref()
        .map_or(Ok(graph.work), |owner| owner.work.checked_add(graph.work))?;
    for (index, group) in groups().enumerate() {
        let GuardGroup { start, shape, incoming } = group?;
        let n = shape.lanes();
        if let Some(run) = rows
            .runs
            .last_mut()
            .filter(|run| run.shape == shape && run.incoming == incoming)
        {
            run.groups += 1;
            continue;
        }
        let old = rows.runs.iter().chain(previous_runs(graph)).find(|run| {
            run.shape == shape && run.incoming == incoming && run.checked.output_bounds() == accepted
        });
        let (program, owns_checked) = if let Some(old) = old {
            (old.checked.clone(), false)
        } else {
            #[cfg(test)]
            FACTORIES.with(|n| n.set(n.get() + 1));
            let program = if let Some(tickets) = tickets.as_mut() {
                let guard = tickets.ready_mut()?.get_mut(index).and_then(Option::as_mut).ok_or(Error::Binding)?;
                request_rms::build_guard(guard, false)?
            } else {
                Arc::new(shape.build_local_range(
                    incoming,
                    accepted,
                    #[cfg(test)]
                    &mut local_work,
                )?)
            };
            (program, true)
        };
        let old = rows
            .runs
            .iter()
            .chain(previous_runs(graph))
            .find(|run| run.shape.lanes() == n);
        let (all_valid, owns_valid) = if let Some(old) = old {
            (old.all_valid.clone(), false)
        } else {
            #[cfg(test)]
            FACTORIES.with(|n| n.set(n.get() + 1));
            let program = if let Some(tickets) = tickets.as_mut() {
                let guard = tickets.ready_mut()?.get_mut(index).and_then(Option::as_mut).ok_or(Error::Binding)?;
                request_rms::build_guard(guard, true)?
            } else {
                Arc::new(tensor::Program::all_valid(n)?)
            };
            (program, true)
        };
        rows.runs.push(GuardRun {
            first_group: index,
            groups: 1,
            start,
            shape,
            incoming,
            checked: program,
            owns_checked,
            all_valid,
            owns_valid,
        })?;
    }
    if count != 0 {
        rows.outgoing = Some(graph.next + rows.nodes() - 1);
    }
    let rows = CheckedRows { original: graph.imports, data: rows.clone() };
    rows.validate(
        graph.imports,
        input,
        graph.next,
        width,
        graph.validity.current(),
    )?;
    if let Some(context) = graph.request_admission {
        let retained = rows
            .programs()
            .try_fold(rows.metadata_bytes()?, |bytes, program| {
                add_bytes(
                    bytes,
                    program.immutable_template_bytes()?,
                )
            })?;
        context.retain(retained)?;
    }
    Ok((Some(rows), bounds, energy, work, rms_part))
}

#[cfg(test)]
thread_local! {
    static TEST_GUARD_LAYOUT: std::cell::Cell<GuardLayout> = const { std::cell::Cell::new(GuardLayout::Legacy) };
    pub(super) static FACTORIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static STORAGE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "compact_validity_tests.rs"]
mod tests;
