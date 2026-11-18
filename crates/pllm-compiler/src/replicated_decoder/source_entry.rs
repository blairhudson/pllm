//! Consuming source-factory -> original request join. No serialized plan,
//! executable oracle, caller-selected coordinates or Python-issued permit.
use super::*;
use crate::original_source::{self, OriginalSourcePlan};
use crate::plan_input::json;
use crate::replicated_decoder::source_registry::{self, SourceConstructionOwners, SourceRegistry};
use pllm_garble::shared_allocation::{
    Budget, Error as NativeError, OwnedBudgetResources, OwnedExternalCharge,
};
use pllm_garble::shared_allocation::{OwnedBudget, OwnedCharged, MAX_ALLOCATION_BYTES};

#[path = "source_entry_compact_pending.rs"]
pub(in crate::replicated_decoder::program) mod compact_pending;
use serde::Deserialize;

fn add(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::Bounds)
}
fn bytes<T>(n: usize) -> Result<usize, Error> {
    n.checked_mul(size_of::<T>()).ok_or(Error::Bounds)
}

/// Allocation-free scalar/layout arguments, before admission. NO graph, source
/// map or norm-set query: source_norms exposes only its private Block limits.
fn request_source_limits(epochs: u64) -> Result<pllm_models::source_work::RequestSourceLimits, Error> {
    let (per_record, total) = source_norms::quote_block_limits();
    let control_bytes = add(
        original_source::request_source_control_bytes().map_err(|_| Error::Bounds)?,
        add(compact_lowering::request_entry_control_bytes()?,
            request_origin::compact_storage::request_entry_control_bytes()?)?,
    )?;
    Ok(pllm_models::source_work::RequestSourceLimits {
        epochs, control_bytes,
        blocks_per_record: u64::try_from(per_record).map_err(|_| Error::Bounds)?,
        blocks_total: u64::try_from(total).map_err(|_| Error::Bounds)?,
        source_domain_bytes: b"pllm.replicated-decoder.source-descriptors.v1".len() as u64,
        row_energy_domain_bytes: b"public-row-l1-energy/v1".len() as u64,
        norm_domain_bytes: b"pllm.replicated-decoder.public-source-block-norms.v1".len() as u64,
        combined_domain_bytes: b"pllm.replicated-decoder.norm-certified-source.v1".len() as u64,
    })
}

fn prefix_bounds_error<T>(_: T) -> Error {
    Error::Bounds
}

// These helpers are used only to evaluate the typed constants below. Overflow
// fails constant evaluation rather than silently weakening the source union.
const fn source_union_weight<T>(count: usize) -> usize {
    match size_of::<T>().checked_mul(count) {
        Some(value) => value,
        None => panic!("source union weight overflow"),
    }
}

const fn source_union_sum<const N: usize>(weights: [usize; N]) -> usize {
    let mut total = 0usize;
    let mut index = 0;
    while index < N {
        total = match total.checked_add(weights[index]) {
            Some(value) => value,
            None => panic!("source union sum overflow"),
        };
        index += 1;
    }
    total
}

// Corrected zero-padding recipe (24): conservative typed, non-test SOURCE
// union, not a physical peak, exact minimum or resource/work funding proof.
// Q remains unchanged; this additional E neither subtracts Q nor repeats Arc
// backing. Opaque U, CAS retries, cleanup and post-JSON custody remain open.
const KCTOR: usize = source_union_sum([
    source_union_weight::<usize>(13),
    source_union_weight::<bool>(4),
    source_union_weight::<NativeError>(2),
    source_union_weight::<std::sync::atomic::AtomicUsize>(2),
    source_union_weight::<Budget>(4),
    source_union_weight::<Result<Budget, NativeError>>(3),
    source_union_weight::<Result<OwnedBudget, NativeError>>(6),
    source_union_weight::<OwnedBudgetResources>(2),
    source_union_weight::<Result<OwnedBudgetResources, NativeError>>(1),
    source_union_weight::<&Budget>(4),
    source_union_weight::<Result<(), NativeError>>(4),
    source_union_weight::<()>(3),
    source_union_weight::<Arc<Budget>>(1),
    source_union_weight::<OwnedBudget>(1),
]);
const KUSED: usize = source_union_sum([
    source_union_weight::<&Budget>(1),
    source_union_weight::<&std::sync::atomic::AtomicUsize>(1),
    source_union_weight::<std::sync::atomic::Ordering>(1),
    source_union_weight::<usize>(2),
]);
// 61 source occurrences; Layout::extend returns (Layout, usize), in that order.
const KRESOURCES: usize = source_union_sum([
    source_union_weight::<usize>(26),
    source_union_weight::<std::alloc::Layout>(3),
    source_union_weight::<&std::alloc::Layout>(3),
    source_union_weight::<(std::alloc::Layout, usize)>(1),
    source_union_weight::<Result<(std::alloc::Layout, usize), std::alloc::LayoutError>>(1),
    source_union_weight::<Result<(std::alloc::Layout, usize), NativeError>>(1),
    source_union_weight::<std::alloc::LayoutError>(1),
    source_union_weight::<[usize; 7]>(1),
    source_union_weight::<std::array::IntoIter<usize, 7>>(1),
    source_union_weight::<&mut std::array::IntoIter<usize, 7>>(1),
    source_union_weight::<Option<usize>>(3),
    source_union_weight::<Result<usize, NativeError>>(3),
    source_union_weight::<NativeError>(9),
    source_union_weight::<OwnedBudgetResources>(1),
    source_union_weight::<Result<OwnedBudgetResources, NativeError>>(6),
]);
const KRESERVE_FIXED: usize = source_union_sum([
    source_union_weight::<usize>(19),
    source_union_weight::<&Budget>(1),
    source_union_weight::<&std::sync::atomic::AtomicUsize>(2),
    source_union_weight::<std::sync::atomic::Ordering>(3),
    source_union_weight::<Option<usize>>(5),
    source_union_weight::<bool>(1),
    source_union_weight::<Result<usize, usize>>(1),
    source_union_weight::<Result<usize, NativeError>>(1),
    source_union_weight::<NativeError>(3),
    source_union_weight::<Result<(), NativeError>>(2),
    source_union_weight::<()>(1),
]);
const KCHARGE: usize = source_union_sum([
    source_union_weight::<usize>(7),
    source_union_weight::<&OwnedBudget>(1),
    source_union_weight::<&Budget>(1),
    source_union_weight::<&Arc<Budget>>(1),
    source_union_weight::<Option<usize>>(1),
    source_union_weight::<Result<usize, NativeError>>(1),
    source_union_weight::<NativeError>(3),
    source_union_weight::<Result<(), NativeError>>(1),
    source_union_weight::<()>(1),
    source_union_weight::<Arc<Budget>>(1),
    source_union_weight::<OwnedExternalCharge>(1),
    source_union_weight::<Result<OwnedExternalCharge, NativeError>>(4),
]);
const KCALLER: usize = source_union_sum([
    source_union_weight::<usize>(56),
    source_union_weight::<i32>(1),
    source_union_weight::<bool>(3),
    source_union_weight::<&[u8]>(3),
    source_union_weight::<Option<(&[u8], &[u8])>>(1),
    source_union_weight::<&OwnedBudget>(2),
    source_union_weight::<OwnedBudget>(2),
    source_union_weight::<OwnedExternalCharge>(3),
    source_union_weight::<Option<OwnedExternalCharge>>(4),
    source_union_weight::<Result<OwnedBudget, NativeError>>(1),
    source_union_weight::<Result<OwnedBudget, Error>>(1),
    source_union_weight::<Result<OwnedExternalCharge, NativeError>>(2),
    source_union_weight::<Result<OwnedExternalCharge, Error>>(2),
    source_union_weight::<Result<SourceRequestImport, Error>>(5),
    source_union_weight::<Error>(10),
    source_union_weight::<NativeError>(3),
]);
const DELTA_CALLER: usize = source_union_sum([
    source_union_weight::<usize>(3),
    source_union_weight::<&OwnedBudget>(1),
    source_union_weight::<()>(1),
    source_union_weight::<Result<usize, NativeError>>(1),
    source_union_weight::<Result<usize, Error>>(1),
    source_union_weight::<Result<(), NativeError>>(1),
    source_union_weight::<Result<(), Error>>(1),
    source_union_weight::<Result<SourceRequestImport, Error>>(2),
    source_union_weight::<Error>(6),
    source_union_weight::<NativeError>(2),
]);
const KAPI: usize = source_union_sum([
    source_union_weight::<usize>(2),
    source_union_weight::<&OwnedBudget>(1),
    source_union_weight::<&Budget>(1),
    source_union_weight::<Result<(), NativeError>>(2),
]);
const HFIXED: usize = source_union_sum([
    source_union_weight::<usize>(31),
    source_union_weight::<(usize, usize)>(6),
    source_union_weight::<Option<usize>>(8),
    source_union_weight::<Result<usize, NativeError>>(10),
    source_union_weight::<NativeError>(4),
]);
const NC: usize = 16;
const NR: usize = 2;
const FIXED: usize = source_union_sum([
    KCTOR,
    KUSED,
    KRESOURCES,
    match KRESERVE_FIXED.checked_mul(4) {
        Some(value) => value,
        None => panic!("source union reserve multiplicity overflow"),
    },
    match KCHARGE.checked_mul(2) {
        Some(value) => value,
        None => panic!("source union charge multiplicity overflow"),
    },
    KCALLER,
    DELTA_CALLER,
    KAPI,
    HFIXED,
]);

fn source_union_quote() -> Result<usize, NativeError> {
    let widths = OwnedBudgetResources::reserve_update_layout();
    let closure_bytes = NC.checked_mul(widths.0);
    let closure_bytes = match closure_bytes {
        Some(value) => value,
        None => return Err(NativeError::Resource),
    };
    let reference_bytes = NR.checked_mul(widths.1);
    let reference_bytes = match reference_bytes {
        Some(value) => value,
        None => return Err(NativeError::Resource),
    };
    let subtotal = FIXED.checked_add(closure_bytes);
    let subtotal = match subtotal {
        Some(value) => value,
        None => return Err(NativeError::Resource),
    };
    let total = subtotal.checked_add(reference_bytes);
    let total = match total {
        Some(value) => value,
        None => return Err(NativeError::Resource),
    };
    Ok(total)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ImportQuote {
    pub payload_bytes: usize,
    pub metadata_work: u64,
    pub declarations: usize,
}

fn check_source(source: &OriginalSourcePlan, manifest: &Manifest) -> Result<(), Error> {
    let workload = source.workload();
    if manifest.schema != "pllm.replicated-decoder.manifest.v1"
        || manifest.weights != WeightMode::Public
        || manifest.execution.checked_bound().is_none()
        || manifest.source == [0; 32]
        || manifest.composition == [0; 32]
        || manifest.session == [0; 32]
        || source.raw_configuration() != manifest.config
        || workload.batch != 1
        || workload.max_input_tokens != u64::try_from(manifest.rows).map_err(|_| Error::Bounds)?
        || workload.max_new_tokens != u64::try_from(manifest.outputs).map_err(|_| Error::Bounds)?
    {
        return Err(Error::Binding);
    }
    Ok(())
}

/// Input factories only; graph/native emission retains the original Builder's
/// admission contract. No complete CPU/RSS or compact-capacity claim.
pub(super) fn quote_imports(
    original: &OriginalSourcePlan,
    manifest: &Manifest,
    registry: &SourceRegistry<'_>,
    public: &Arc<PublicSource>,
    guard: &OwnedExternalCharge,
) -> Result<ImportQuote, Error> {
    if !guard.is_for(original.budget()) {
        return Err(Error::Binding);
    }
    check_source(original, manifest)?;
    let mut declarations = 0usize;
    let mut payload = add(size_of::<CreatedInputs<'_>>(), size_of::<Builder>())?;
    let mut work = 1usize;
    for (key, source) in &manifest.tensors {
        work = add(work, add(key.len(), source.shape.len())?)?;
        if source.public_q18.is_some() {
            continue;
        }
        declarations = add(declarations, 1)?;
        // Separate actual strings in Code::PublicInput and the source-view map.
        payload = add(
            payload,
            bytes::<u8>(key.capacity().checked_mul(2).ok_or(Error::Bounds)?)?,
        )?;
        payload = add(payload, bytes::<usize>(source.shape.capacity())?)?;
        payload = add(
            payload,
            source_registry::tree_entry_bytes::<(String, SourceView)>()?,
        )?;
    }
    // Reserve leading public declarations and the genuine token Input together.
    // request_origin::declare owns/prices the token record/Words/shape factory.
    payload = add(payload, bytes::<Node>(add(declarations, 1)?)?)?;
    payload = add(payload, size_of::<BTreeMap<String, SourceView>>())?;
    // Same conservative norm-copy envelope as original expanded import. Do not
    // discount shared/equal records. This covers actual norm map spare backing.
    let norm_bytes = source_norms::import_envelope(&manifest.norms)?.total_bytes;
    payload = add(payload, norm_bytes)?;
    work = add(work, norm_bytes)?;
    for n in [
        size_of::<ImportQuote>(),
        size_of::<Result<ImportQuote, Error>>(),
        size_of::<request_origin::RequestSources<'_>>(),
        size_of::<Result<CreatedInputs<'_>, Error>>(),
        size_of::<SourceView>(),
        size_of::<Code>(),
        size_of::<Node>(),
        OriginalSourcePlan::compiler_metadata_control_bytes().map_err(|_| Error::Bounds)?,
    ] {
        payload = add(payload, n)?;
    }
    // Empty policy-identical Builder overquotes token-node growth: the real
    // import pool reserves its token slot already. No fake declarations/views.
    let seed = empty_builder(manifest, registry);
    let sources = request_origin::RequestSources::new(manifest, registry, Arc::clone(public))?;
    let request = request_origin::quote(&seed, original, &sources)?;
    payload = add(
        payload,
        add(request.payload_bytes, size_of::<OwnedExternalCharge>())?,
    )?;
    let metadata_work = u64::try_from(work)
        .map_err(|_| Error::Bounds)?
        .checked_add(request.metadata_work.checked_mul(2).ok_or(Error::Bounds)?)
        .ok_or(Error::Bounds)?;
    Ok(ImportQuote {
        payload_bytes: payload,
        metadata_work,
        declarations,
    })
}

fn empty_builder(manifest: &Manifest, registry: &SourceRegistry<'_>) -> Builder {
    Builder {
        public_weights: true,
        checked_bound: manifest.execution.checked_bound(),
        lookup: manifest.execution.lookup,
        selection: manifest.execution.selection,
        token_source_binding: if manifest.execution.lookup == LookupPolicy::Trie {
            registry.binding()
        } else {
            [0; 32]
        },
        ..Builder::default()
    }
}

/// This aggregate is never returned to Python. Drop order retires the emitted
/// input/map/permit owners before their original continuous factory reservation.
pub(super) struct CreatedInputs<'s> {
    pub(super) builder: Builder,
    pub(super) inputs: BTreeMap<String, SourceView>,
    pub(super) permit: request_origin::RequestInputPermit<'s>,
    pub(super) charge: OwnedExternalCharge,
    // Only the prequoted actual input-emission path can mint this aggregate.
    created: (),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReceiverState {
    Empty,
    Entering,
    CleanupOnly,
    Complete,
    Drained,
}

struct ReceiverAttempt<'a>(&'a mut ReceiverState);
impl Drop for ReceiverAttempt<'_> {
    fn drop(&mut self) {
        if *self.0 == ReceiverState::Entering {
            *self.0 = ReceiverState::CleanupOnly;
        }
    }
}

#[derive(Default)]
struct PendingMap {
    key: Option<String>,
    shape: Vec<usize>,
    owner: Option<usize>,
    norm: Option<BlockNorms>,
}

/// Inactive input/declaration/context prerequisite, NOT importer/seal custody.
/// New resident slots, move overlap and control work remain UNFUNDED/OPEN.
/// Field order destroys payloads before their actual covering reservations.
struct InputReceiver<'loan> {
    builder: Option<Builder>,
    inputs: Option<BTreeMap<String, SourceView>>,
    pending_code: Option<Code>,
    pending_map: PendingMap,
    declaration: request_origin::DeclarationReceiver,
    setup: Option<request_origin::compact_storage::ResidentSetup>,
    binding: Option<request_origin::PreparedSourceBinding>,
    original: Arc<OriginalSourcePlan>,
    public: Arc<PublicSource>,
    state: ReceiverState,
    imports: Option<OwnedExternalCharge>,
    controller: Option<std::cell::RefCell<request_origin::compact_storage::ControllerLoan<'loan>>>,
}

// Source-logical inline component; not a complete frontier/admission quote.
fn input_receiver_bytes() -> Result<usize, Error> {
    bytes::<InputReceiver<'_>>(1)
}

impl Drop for InputReceiver<'_> {
    fn drop(&mut self) {
        drop(self.builder.take());
        drop(self.inputs.take());
        drop(self.pending_code.take());
        drop(std::mem::take(&mut self.pending_map));
        self.declaration.retire_payloads();
        drop(self.setup.take());
        #[cfg(test)]
        RECEIVER_DROP.with(|record| record.set(Some((
            self.builder.is_none() && self.inputs.is_none()
                && self.pending_map.shape.capacity() == 0 && self.pending_code.is_none(),
            self.original.budget().used_bytes(),
            self.imports.as_ref().map(|c| (c.charged_bytes(), c.budget() as *const _ as usize)).unwrap_or((0, 0)),
            self.controller.as_ref().map(|c| {
                use request_origin::compact_storage::ControllerAccounting;
                let loan = c.borrow();
                (loan.charged_bytes(), if loan.is_for(self.original.budget()) {
                    self.original.budget() as *const _ as usize
                } else { 0 })
            }).unwrap_or((0, 0)),
        ))));
        // Import coverage follows dependent fields. The lexical loan cannot
        // release its original controller, retained by the enclosing owner.
    }
}

impl<'loan> InputReceiver<'loan> {
    /// No validation/fallible factory before genuine owners become resident.
    /// Arc wrapping allocates; it is not an allocation-free custody claim.
    fn new(
        original: OriginalSourcePlan,
        public: Arc<PublicSource>,
        imports: OwnedExternalCharge,
        controller: request_origin::compact_storage::ControllerLoan<'loan>,
        cap: usize,
    ) -> Self {
        let attachment = original.attach_request();
        let original = Arc::clone(attachment.plan());
        Self {
            builder: Some(Builder::default()), inputs: Some(BTreeMap::new()),
            pending_code: None, pending_map: PendingMap::default(),
            declaration: request_origin::DeclarationReceiver::for_source(attachment),
            setup: Some(request_origin::compact_storage::ResidentSetup::empty(cap)), binding: None,
            original, public, state: ReceiverState::Empty,
            imports: Some(imports), controller: Some(std::cell::RefCell::new(controller)),
        }
    }

    fn prepare<'s>(
        &mut self,
        manifest: &'s Manifest,
        registry: &'s SourceRegistry<'s>,
    ) -> Result<(), Error> {
        use request_origin::compact_storage::ControllerAccounting;
        if self.state != ReceiverState::Empty {
            return Err(Error::Retired);
        }
        self.state = ReceiverState::Entering;
        let Self { builder, inputs, pending_code, pending_map, declaration, setup,
            binding, original, public, state, imports, controller } = self;
        // This guard borrows ONLY state; all payloads remain in their fields.
        let attempt = ReceiverAttempt(state);
        let builder = builder.as_mut().ok_or(Error::Binding)?;
        let inputs = inputs.as_mut().ok_or(Error::Binding)?;
        let setup = setup.as_mut().ok_or(Error::Binding)?;
        let imports = imports.as_mut().ok_or(Error::Binding)?;
        let controller = controller.as_ref().ok_or(Error::Binding)?.borrow();
        if !controller.is_for(original.budget()) {
            return Err(Error::Binding);
        }
        let q = quote_imports(original, manifest, registry, public, imports)?;
        if imports.payload_bytes() < q.payload_bytes {
            return Err(Error::Bounds);
        }
        original.prepay_compiler_metadata(imports, q.metadata_work).map_err(|_| Error::Bounds)?;
        public.check_registry(registry)?;
        let sources = request_origin::RequestSources::new(manifest, registry, Arc::clone(public))?;
        original.budget().admit_peak(original.budget().used_bytes()).map_err(|_| Error::Bounds)?;
        *builder = empty_builder(manifest, registry);
        builder.allocated = source_norms::import_envelope(&manifest.norms)?.total_bytes;
        let node_capacity = add(q.declarations, 1)?;
        builder.nodes.try_reserve_exact(node_capacity).map_err(|_| Error::Allocation)?;
        if builder.nodes.capacity() != node_capacity {
            return Err(Error::Allocation);
        }
        for (key, source) in &manifest.tensors {
            if source.public_q18.is_some() {
                continue;
            }
            let lanes = source.shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d).ok_or(Error::Bounds))?;
            *pending_code = Some(Code::PublicInput {
                key: key.clone(), digest: source.digest, row_l1: source.row_l1,
                row_squared_norm: source.row_squared_norm,
                row_l1_squared_sum: source.row_l1_squared_sum,
            });
            pending_map.key = Some(key.clone());
            pending_map.shape = source.shape.clone();
            pending_map.norm = manifest.norms.get(key).cloned();
            pending_map.owner = Some(builder.push_retained(pending_code, lanes, Interval::new(source.lower, source.upper)?)?);
            #[cfg(test)]
            receiver_checkpoint(1)?;
            // Concrete String/usize ordering has no user callbacks or returned
            // allocator errors. No failpoint/fallibility between take and insert.
            let owner = pending_map.owner.take().expect("resident public owner");
            inputs.insert(pending_map.key.take().expect("resident map key"), SourceView {
                owner, shape: std::mem::take(&mut pending_map.shape),
            });
            if let Some(norm) = pending_map.norm.take() {
                builder.public_norms.insert(owner, norm);
            }
        }
        request_origin::declare_into(builder, original, &sources, imports, pending_code, declaration)?;
        setup.prepare(declaration, &sources, builder, imports, &*controller)?;
        *binding = Some(sources.prepared_binding());
        *attempt.0 = ReceiverState::Complete;
        Ok(())
    }

    fn refuse_drain(&mut self) {
        if self.state != ReceiverState::Drained { self.state = ReceiverState::CleanupOnly; }
        self.declaration.refuse_drain();
    }

    fn check_transport(&self, sources: Option<&request_origin::RequestSources<'_>>, empty: bool) -> Result<(), Error> {
        use request_origin::compact_storage::ControllerAccounting;
        if self.state != ReceiverState::Complete || !empty || self.pending_code.is_some()
            || self.pending_map.key.is_some() || self.pending_map.owner.is_some()
            || self.pending_map.norm.is_some() || self.pending_map.shape.capacity() != 0
        { return Err(Error::Binding); }
        let builder = self.builder.as_ref().ok_or(Error::Binding)?;
        let inputs = self.inputs.as_ref().ok_or(Error::Binding)?;
        let sources = sources.ok_or(Error::Binding)?;
        if !sources.matches_prepared(self.binding.as_ref().ok_or(Error::Binding)?)
            || !self.declaration.prepared_for(&self.original, &self.public)
            || !self.imports.as_ref().ok_or(Error::Binding)?.is_for(self.original.budget())
            || !self.controller.as_ref().ok_or(Error::Binding)?.borrow().is_for(self.original.budget())
            || self.setup.is_none()
        { return Err(Error::Binding); }
        // Immutable successful-prepare invariants, not a new source authority.
        sources.check_prepared_maps(builder, inputs)?;
        Ok(())
    }

    fn drain_complete<'s>(&mut self, sources: &mut Option<request_origin::RequestSources<'s>>,
        dst: &mut Option<request_origin::compact_storage::ResidentEmission<'s, 'loan>>,
    ) -> Result<(), Error> {
        resident_commit::drain(self, sources, dst)
    }
}

// Separate leaf: compact_pending must not inherit field construction access.
pub(in crate::replicated_decoder::program) mod resident_commit {
    use super::*;

    pub(in crate::replicated_decoder::program) struct ResidentCommit<'s, 'loan> {
        created: CreatedInputs<'s>,
        setup: request_origin::compact_storage::ResidentSetup,
        context: request_origin::compact_storage::ResidentContextOwners,
        loan: std::cell::RefCell<request_origin::compact_storage::ControllerLoan<'loan>>,
    }

    // Source-logical inline component; not a complete frontier/admission quote.
    fn resident_commit_bytes() -> Result<usize, Error> {
        bytes::<ResidentCommit<'_, '_>>(1)
    }

    impl<'s, 'loan> ResidentCommit<'s, 'loan> {
        // Only storage can construct this destination. No raw-parts getter,
        // arbitrary callback, constructor, Clone or Default is exposed.
        pub(in crate::replicated_decoder::program) fn install(self,
            destination: request_origin::compact_storage::ResidentCommitDestination<'_, 's, 'loan>,
        ) {
            let Self { created, setup, context, loan } = self;
            destination.install(created, setup, context, loan);
        }
    }

    pub(super) fn drain<'s, 'loan>(receiver: &mut InputReceiver<'loan>,
        sources: &mut Option<request_origin::RequestSources<'s>>,
        dst: &mut Option<request_origin::compact_storage::ResidentEmission<'s, 'loan>>,
    ) -> Result<(), Error> {
        if let Err(error) = receiver.check_transport(sources.as_ref(), dst.is_none()) {
            receiver.refuse_drain();
            return Err(error);
        }
        let InputReceiver { builder, inputs, declaration, setup, imports, controller, state, binding, .. } = receiver;
        // Both receivers and the destination are checked before extraction.
        let checked = match declaration.prevalidate_drain(builder.as_ref().expect("checked builder"), sources, true) {
            Ok(checked) => checked,
            Err(error) => { *state = ReceiverState::CleanupOnly; return Err(error); }
        };
        // Clone existing context references before extracting any owner.
        let context = request_origin::compact_storage::ResidentContextOwners::for_drain(&checked);
        // Concrete infallible commit: no callback, allocation, new RefCell,
        // fallible validation or live-payload destruction until installation.
        let permit = checked.commit();
        let created = CreatedInputs { builder: builder.take().expect("checked builder"),
            inputs: inputs.take().expect("checked maps"), permit,
            charge: imports.take().expect("checked import coverage"), created: () };
        let commit = ResidentCommit {
            created, setup: setup.take().expect("checked setup"), context,
            loan: controller.take().expect("checked lexical loan"),
        };
        request_origin::compact_storage::install_resident_commit(commit, dst);
        *binding = None;
        *state = ReceiverState::Drained;
        Ok(())
    }
}

/// Whole-owner commit: rejection leaves both slots, backing and debit intact.
fn transfer_complete<'loan>(
    src: &mut Option<InputReceiver<'loan>>,
    dst: &mut Option<InputReceiver<'loan>>,
) -> Result<(), Error> {
    if src.as_ref().ok_or(Error::Retired)?.state != ReceiverState::Complete {
        return Err(Error::Binding);
    }
    if dst.is_some() {
        return Err(Error::Binding);
    }
    *dst = src.take();
    Ok(())
}

#[cfg(test)]
thread_local! {
    // (resident checkpoint, panic rather than returned refusal).
    static RECEIVER_FAULT: std::cell::Cell<Option<(u8, bool)>> = const { std::cell::Cell::new(None) };
    static RECEIVER_DROP: std::cell::Cell<Option<(bool, usize, (usize, usize), (usize, usize))>> = const { std::cell::Cell::new(None) };
}
#[cfg(test)]
pub(super) fn receiver_checkpoint(point: u8) -> Result<(), Error> {
    RECEIVER_FAULT.with(|fault| {
        if let Some((armed, panic)) = fault.get() {
            if armed == point {
                fault.set(None);
                if panic {
                    panic!("resident input checkpoint {point}");
                }
                return Err(Error::Binding);
            }
        }
        Ok(())
    })
}

/// Consumes source + admission on every outcome: no retry token/borrowed plan is
/// returned on failure. Request origin's existing Attempt burns later failures.
pub(super) fn create_inputs<'s>(
    original: OriginalSourcePlan,
    manifest: &'s Manifest,
    registry: &'s SourceRegistry<'s>,
    public: Arc<PublicSource>,
    mut charge: OwnedExternalCharge,
) -> Result<CreatedInputs<'s>, Error> {
    let q = quote_imports(&original, manifest, registry, &public, &charge)?;
    if charge.payload_bytes() < q.payload_bytes {
        return Err(Error::Bounds);
    }
    original
        .prepay_compiler_metadata(&charge, q.metadata_work)
        .map_err(|_| Error::Bounds)?;
    public.check_registry(registry)?;
    let sources = request_origin::RequestSources::new(manifest, registry, public)?;
    original
        .budget()
        .admit_peak(original.budget().used_bytes())
        .map_err(|_| Error::Bounds)?;
    let mut builder = empty_builder(manifest, registry);
    builder.allocated = source_norms::import_envelope(&manifest.norms)?.total_bytes;
    let node_capacity = add(q.declarations, 1)?;
    builder
        .nodes
        .try_reserve_exact(node_capacity)
        .map_err(|_| Error::Allocation)?;
    if builder.nodes.capacity() != node_capacity {
        return Err(Error::Allocation);
    }
    let mut inputs = BTreeMap::new();
    for (key, source) in &manifest.tensors {
        if source.public_q18.is_some() {
            continue;
        }
        let lanes = source
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d).ok_or(Error::Bounds))?;
        let owner = builder.push(
            Code::PublicInput {
                key: key.clone(),
                digest: source.digest,
                row_l1: source.row_l1,
                row_squared_norm: source.row_squared_norm,
                row_l1_squared_sum: source.row_l1_squared_sum,
            },
            lanes,
            Interval::new(source.lower, source.upper)?,
        )?;
        inputs.insert(
            key.clone(),
            SourceView {
                owner,
                shape: source.shape.clone(),
            },
        );
        if let Some(norm) = manifest.norms.get(key) {
            builder.public_norms.insert(owner, norm.clone());
        }
    }
    let request = request_origin::quote(&builder, &original, &sources)?;
    let declaration = charge
        .split_owned(request.payload_bytes)
        .map_err(|_| Error::Bounds)?;
    let permit = request_origin::declare(&mut builder, original, sources, declaration)?;
    Ok(CreatedInputs {
        builder,
        inputs,
        permit,
        charge,
        created: (),
    })
}

/// No temporary Manifest/registry borrow escapes: finalization moves genuine
/// source/epoch/sticky/public-file custody into the SAME Program used by Worker.
/// Registry construction is SolBIAS's shared original-plan checked helper.
pub(in crate::replicated_decoder) struct EntryGuards {
    pub registry: OwnedExternalCharge,
    pub imports: OwnedExternalCharge,
    pub controller: OwnedExternalCharge,
}

pub(in crate::replicated_decoder) fn compile(
    original: OriginalSourcePlan,
    owners: SourceConstructionOwners<'_>,
    public: Arc<PublicSource>,
    guards: EntryGuards,
    limits: original_source::Limits,
    cap: usize,
) -> Result<Arc<Program>, Error> {
    #[cfg(test)]
    test_policy_factory_trap();
    let EntryGuards {
        registry: mut registry_guard,
        imports: mut imports_guard,
        mut controller,
    } = guards;
    if !controller.is_for(original.budget()) || !imports_guard.is_for(original.budget()) {
        return Err(Error::Binding);
    }
    let validation = SourceRegistry::original_construction_quote(&original, &owners, cap)?;
    if registry_guard.payload_bytes() < validation.new_owned_peak_bytes {
        registry_guard
            .resize_payload(validation.new_owned_peak_bytes)
            .map_err(|_| Error::Bounds)?;
    }
    let registry =
        SourceRegistry::from_original_checked(&original, &owners, &public, &registry_guard, cap)?;
    let imports = quote_imports(
        &original,
        owners.manifest,
        &registry,
        &public,
        &imports_guard,
    )?;
    if imports_guard.payload_bytes() < imports.payload_bytes {
        imports_guard
            .resize_payload(imports.payload_bytes)
            .map_err(|_| Error::Bounds)?;
    }
    let CreatedInputs {
        builder,
        inputs,
        permit,
        charge,
        created: (),
    } = create_inputs(original, owners.manifest, &registry, public, imports_guard)?;
    let lowering = permit.lowering_control_bytes(limits)?;
    if controller.payload_bytes() < lowering {
        controller
            .resize_payload(lowering)
            .map_err(|_| Error::Bounds)?;
    }
    // The import reservation itself becomes finalization's retained charge.
    // Never drop/reacquire or use a second unrelated counter at this handoff.
    let mut program = request_origin::schedule::compile(
        builder, permit, &inputs, controller, limits, charge, cap,
    )?;
    // Preserve existing binding/framing. Manifest digest is a POSTCONSTRUCTION
    // check only; never a source/plan/import/feedback constructor argument.
    Arc::get_mut(&mut program)
        .ok_or(Error::Binding)?
        .bind(owners.manifest.source, owners.manifest.composition);
    if program.digest() != owners.manifest.program {
        return Err(Error::Binding);
    }
    Ok(program)
}

/// Staged native ingress. The Option is a sticky consuming entry: every append
/// error takes/drops the entire owner, so neither a failed seal nor input can be
/// retried. No reference into an owned field is stored across calls.
pub struct SourceRequestImport(Option<Pending>);
#[path = "source_entry_ingress.rs"]
pub(in crate::replicated_decoder) mod ingress;
#[path = "source_snapshot_directory.rs"]
pub(in crate::replicated_decoder) mod snapshot_directory;
pub(super) enum SourceIngressRaw {
    Wire(OwnedCharged<json::ImportedValue>),
    CollectedHeader(OwnedCharged<json::ImportedValue>),
}
impl SourceIngressRaw {
    fn budget(&self) -> &pllm_garble::shared_allocation::Budget {
        match self {
            Self::Wire(raw) | Self::CollectedHeader(raw) => raw.budget(),
        }
    }
}
struct Pending {
    directory: Option<Arc<snapshot_directory::OwnedSnapshotDirectory>>,
    importer: PublicSourceImport,
    original: OriginalSourcePlan,
    manifest: OwnedCharged<Manifest>,
    raw: SourceIngressRaw,
    limits: original_source::Limits,
    storage: crate::replicated_decoder::sdk::SourceStorage,
    registry: OwnedExternalCharge,
    imports: OwnedExternalCharge,
    controller: OwnedExternalCharge,
    root: OwnedBudget,
}

trait RetirementOwner {
    fn retire_candidate(&mut self);
}
impl RetirementOwner for Pending {
    fn retire_candidate(&mut self) {
        #[cfg(test)]
        {
            observe_child_entry_for_tests(TestHoldPhase::RetireBefore, Some(&self.importer), self.root.budget());
            observe_parent_hold_for_tests(TestHoldPhase::RetireBefore, &self.imports, &self.root, self.importer.is_empty_for_tests());
        }
        self.importer.retire_candidate_in_place();
        #[cfg(test)]
        {
            observe_child_entry_for_tests(TestHoldPhase::RetireAfter, Some(&self.importer), self.root.budget());
            observe_parent_hold_for_tests(TestHoldPhase::RetireAfter, &self.imports, &self.root, self.importer.is_empty_for_tests());
        }
    }
}
// No Drop on Pending: finalizers still move its fields. Guard owns whole outer
// owner on refusal/unwind, including concrete directory and original imports.
struct PendingRetirementGuard<T: RetirementOwner = Pending>(Option<T>);
impl<T: RetirementOwner> Drop for PendingRetirementGuard<T> {
    fn drop(&mut self) {
        if let Some(pending) = self.0.as_mut() { pending.retire_candidate(); }
        #[cfg(test)]
        if self.0.is_none() { EMPTY_GUARD_DROPS.with(|n| n.set(n.get() + 1)); }
    }
}
#[cfg(test)]
thread_local! { static EMPTY_GUARD_DROPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

// Scalar testimony from borrowed, actual guards. Fixed test-only records neither
// clone a lease/root nor allocate during unwind/Drop. Addresses identify budgets;
// guard addresses are compared only across observations without an owner move.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TestHoldPhase {
    Baseline, AppendBefore, AppendRefusal, RetireBefore, RetireAfter,
    AdapterBeforeEmpty, AdapterAfterEmpty, CompactBeforeEmpty, CompactAfterEmpty,
    ResidentBeforeEmpty, ResidentAfterEmpty, ExpandedBeforeEmpty, ExpandedAfterEmpty,
    ExpandedBeforeFinish, ExpandedFinishRefusal, StageBeforeRetire, StageAfterRetire,
}
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
struct TestParentHold {
    phase: TestHoldPhase, guard_address: usize, budget_address: usize,
    same_budget: bool, payload: usize, charged: usize, used: usize,
    importer_empty: bool, sequence: usize, empty_guard_drops: usize,
    terminals: (usize, usize),
}
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
struct TestChildHold {
    phase: TestHoldPhase, budget_address: usize, payload: Option<usize>,
    charged: Option<usize>, same_budget: Option<bool>, used: usize, sequence: usize,
}
#[cfg(test)]
thread_local! {
    static TEST_HOLD_SEQUENCE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_PARENT_HOLDS: std::cell::Cell<[Option<TestParentHold>; 64]> = const { std::cell::Cell::new([None; 64]) };
    static TEST_CHILD_HOLDS: std::cell::Cell<[Option<TestChildHold>; 64]> = const { std::cell::Cell::new([None; 64]) };
    static TEST_EXPANDED_FINISH_UNWIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[cfg(test)]
fn next_test_hold_sequence() -> usize {
    TEST_HOLD_SEQUENCE.with(|n| { let sequence = n.get(); n.set(sequence + 1); sequence })
}
#[cfg(test)]
fn reset_parent_holds_for_tests() {
    TEST_HOLD_SEQUENCE.with(|n| n.set(0));
    TEST_PARENT_HOLDS.with(|n| n.set([None; 64]));
    TEST_CHILD_HOLDS.with(|n| n.set([None; 64]));
    TEST_EXPANDED_FINISH_UNWIND.with(|n| n.set(false));
}
#[cfg(test)]
fn observe_parent_hold_for_tests(phase: TestHoldPhase, imports: &OwnedExternalCharge,
    root: &OwnedBudget, importer_empty: bool) -> TestParentHold {
    observe_parent_budget_hold_for_tests(phase, imports, root.budget(), importer_empty)
}
#[cfg(test)]
fn observe_parent_budget_hold_for_tests(phase: TestHoldPhase, imports: &OwnedExternalCharge,
    budget: &Budget, importer_empty: bool) -> TestParentHold {
    let record = TestParentHold {
        phase, guard_address: imports as *const _ as usize,
        budget_address: imports.budget() as *const _ as usize, same_budget: imports.is_for(budget),
        payload: imports.payload_bytes(), charged: imports.charged_bytes(), used: budget.used_bytes(),
        importer_empty, sequence: next_test_hold_sequence(),
        empty_guard_drops: EMPTY_GUARD_DROPS.with(|n| n.get()),
        terminals: PublicSourceImport::key_terminals_for_tests(),
    };
    TEST_PARENT_HOLDS.with(|n| {
        let mut records = n.get();
        if let Some(slot) = records.get_mut(record.sequence) { *slot = Some(record); }
        n.set(records);
    });
    record
}
#[cfg(test)]
fn observe_child_entry_for_tests(phase: TestHoldPhase, importer: Option<&PublicSourceImport>, budget: &Budget) {
    let charge = importer.and_then(PublicSourceImport::entry_charge_for_tests);
    let record = TestChildHold {
        phase, budget_address: budget as *const _ as usize,
        payload: charge.map(OwnedExternalCharge::payload_bytes),
        charged: charge.map(OwnedExternalCharge::charged_bytes),
        same_budget: charge.map(|charge| charge.is_for(budget)),
        used: budget.used_bytes(), sequence: next_test_hold_sequence(),
    };
    TEST_CHILD_HOLDS.with(|n| {
        let mut records = n.get();
        if let Some(slot) = records.get_mut(record.sequence) { *slot = Some(record); }
        n.set(records);
    });
}
#[cfg(test)]
fn parent_holds_for_tests() -> Vec<TestParentHold> {
    TEST_PARENT_HOLDS.with(|n| n.get().into_iter().flatten().collect())
}
#[cfg(test)]
fn child_holds_for_tests() -> Vec<TestChildHold> {
    TEST_CHILD_HOLDS.with(|n| n.get().into_iter().flatten().collect())
}
impl<T: RetirementOwner> std::ops::Deref for PendingRetirementGuard<T> {
    type Target = T;
    fn deref(&self) -> &T { self.0.as_ref().expect("retirement owner installed") }
}
impl<T: RetirementOwner> std::ops::DerefMut for PendingRetirementGuard<T> {
    fn deref_mut(&mut self) -> &mut T { self.0.as_mut().expect("retirement owner installed") }
}
impl Drop for SourceRequestImport {
    fn drop(&mut self) {
        if let Some(pending) = self.0.as_mut() { pending.retire_candidate(); }
        #[cfg(test)]
        ingress::handoff_tests::observe_source_request_import_drop(self);
    }
}

// O belongs to surviving parent imports, never child's ENTRY reservation.
// Box/slice-free scalar layout: no array-sized const cycle through INNER.
pub(in crate::replicated_decoder) const KEY_OUTER_LAYOUT: (usize, usize) = {
    use crate::replicated_decoder::public_source::{norm_frame, norm_slot};
    norm_frame([
        norm_slot::<PendingRetirementGuard>(), norm_slot::<PendingRetirementGuard>(),
        norm_slot::<Option<Pending>>(), norm_slot::<Option<Pending>>(),
        norm_slot::<&'static mut PublicSourceImport>(), norm_slot::<&'static mut PublicSourceImport>(),
        norm_slot::<&'static mut PendingRetirementGuard>(), norm_slot::<&'static mut PendingRetirementGuard>(),
        norm_slot::<Option<&'static mut Pending>>(), norm_slot::<Option<&'static mut Pending>>(),
        norm_slot::<Option<&'static mut PublicSourceImport>>(), norm_slot::<Option<&'static mut PublicSourceImport>>(),
        norm_slot::<bool>(), norm_slot::<bool>(), norm_slot::<()>(), norm_slot::<()>(),
    ])
};

fn json_limits() -> json::Limits {
    original_source::byte_ingress_json_limits(1 << 20)
}
fn source_limits() -> original_source::Limits {
    original_source::Limits {
        expansion: DecoderExpansionBudget {
            max_layers: 8,
            max_feature_width: 128,
            max_attention_heads: 8,
            max_vocabulary: 128,
            max_tensor_elements: 32768,
        },
        factory: pllm_models::ConfigLowererLimits {
            max_operations_per_phase: 256,
            max_string_bytes: 1024,
            max_attribute_nodes: 32768,
            max_retained_strings: 1 << 20,
            max_factory_bytes: MAX_ALLOCATION_BYTES,
        },
        max_work: 1_000_000_000_000,
        max_working_payload: MAX_ALLOCATION_BYTES,
    }
}

fn server_controller_bytes() -> usize {
    size_of::<Option<(&[u8], &[u8])>>()
        + size_of::<Option<OwnedCharged<json::ImportedValue>>>()
        + size_of::<crate::replicated_decoder::source_policy::ServerSourcePolicy<'_>>()
        + size_of::<Result<original_source::Limits, Error>>()
        + size_of::<Result<original_source::SourceQuote, crate::original_source::Error>>()
        + size_of::<original_source::Resources>()
        + size_of::<pllm_models::SourceScalarSummary>()
        + size_of::<Result<pllm_models::SourceScalarSummary, pllm_models::SourceScalarSummaryError>>(
        )
        + size_of::<std::iter::Zip<std::slice::Iter<'_, serde_json::Value>, std::slice::Iter<'_, u8>>>(
        )
        + size_of::<u128>()
        + size_of::<Option<u64>>()
        + 3 * size_of::<original_source::SourceAdmission>()
        + 3 * size_of::<original_source::PrivatePreparedConfiguration>()
        + 3 * size_of::<OriginalSourcePlan>()
        + 3 * size_of::<Result<(OriginalSourcePlan, original_source::Limits, super::sdk::SourceStorage), Error>>()
        + size_of::<
            Result<
                (
                    original_source::Limits,
                    crate::replicated_decoder::sdk::SourceStorage,
                ),
                Error,
            >,
        >()
}

fn pending_controller_bytes() -> usize {
    // Logical coverage assignment: three inline phase envelopes for ingress
    // staging, pending assembly/transfer and destination Pending. Wrapper/result
    // terms below are unchanged. This is not a measured SOURCE census, a full
    // transition-capacity proof, transitive payload coverage or a physical stack
    // lifetime claim. Other storage, cleanup and opaque U remain unproved.
    3 * size_of::<Pending>()
        + size_of::<SourceRequestImport>()
        + size_of::<Result<SourceRequestImport, Error>>()
        + size_of::<Result<crate::replicated_decoder::sdk::SourceRequestProgram, Error>>()
}

#[cfg(test)]
thread_local! { static POLICY_FACTORY_TRAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
#[cfg(test)]
pub(in crate::replicated_decoder) struct PolicyFactoryTrap(bool);
#[cfg(test)]
impl PolicyFactoryTrap {
    pub(in crate::replicated_decoder) fn arm() -> Self {
        Self(POLICY_FACTORY_TRAP.with(|v| v.replace(true)))
    }
}
#[cfg(test)]
impl Drop for PolicyFactoryTrap {
    fn drop(&mut self) {
        POLICY_FACTORY_TRAP.with(|v| v.set(self.0));
    }
}
#[cfg(test)]
fn test_policy_factory_trap() {
    POLICY_FACTORY_TRAP.with(|v| {
        assert!(
            !v.get(),
            "metadata-only query entered source/payload/request factory"
        )
    });
}
fn import_json(root: &OwnedBudget, raw: &[u8]) -> Result<OwnedCharged<json::ImportedValue>, Error> {
    let original = original_source::acquire_raw(root, raw).map_err(|_| Error::Bounds)?;
    import_json_owner(root, original)
}
fn import_json_owner(
    root: &OwnedBudget,
    original: OwnedCharged<Vec<u8>>,
) -> Result<OwnedCharged<json::ImportedValue>, Error> {
    json::quote(
        original,
        root.charge_external(json::bootstrap_bytes().map_err(|_| Error::Bounds)?)
            .map_err(|_| Error::Bounds)?,
        json_limits(),
    )
    .map_err(|_| Error::Binding)?
    .construct()
    .map_err(|_| Error::Binding)
}

/// Staged native unit, deliberately NOT wired into ingress. Caller has one
/// admission from before C9 config import, never a loaded-config adoption path.
/// Server/manifest authentication remains the existing independent obligation.
/// Not a replacement for ordinary-serde SDK/Python configuration acceptance;
/// C9 numeric/duplicate faithfulness and that full domain remain unestablished.
pub(in crate::replicated_decoder) fn configure_bootstrap(
    admission: original_source::SourceAdmission,
    prepared: original_source::PrivatePreparedConfiguration,
    server: &OwnedCharged<json::ImportedValue>,
    manifest: Option<&OwnedCharged<json::ImportedValue>>,
    mut working: OwnedExternalCharge,
) -> Result<(OriginalSourcePlan, original_source::Limits, super::sdk::SourceStorage), Error> {
    admission.check_prepared(&prepared).map_err(|_| Error::Binding)?;
    if !working.is_for(prepared.configuration().budget())
        || working.payload_bytes() < server_controller_bytes()
    { return Err(Error::Bounds); }
    let (limits, storage) = super::source_policy::bootstrap_choice(server, &prepared, manifest, prepared.workload())?;
    let bytes = prepared.bootstrap_bytes(limits).map_err(|_| Error::Bounds)?;
    working.resize_payload(working.payload_bytes().max(bytes)).map_err(|_| Error::Bounds)?;
    let original = admission.configure(prepared, working, limits).map_err(|_| Error::Bounds)?;
    Ok((original, limits, storage))
}
#[cfg(test)]
thread_local! {
    static PUBLIC_OWNER_DROP:std::cell::Cell<Option<(bool,usize,usize)>>=const{std::cell::Cell::new(None)};
    // Copied fixed inventory inputs, NOT prepaid-work outputs or authority.
    // Tests independently reconstruct both finalization quotes and compare
    // their entire sum plus PUBLIC-only tail with the genuine ledger delta.
    static PUBLIC_FINALIZE_INPUTS:std::cell::Cell<(usize,usize)>=const{std::cell::Cell::new((0,0))};
}
#[cfg(test)]
pub(in crate::replicated_decoder::program) fn test_public_owner_drop(
) -> Option<(bool, usize, usize)> {
    PUBLIC_OWNER_DROP.with(|state| state.take())
}

// Field drop order: last outer PUBLIC payload, weak observer/control, THEN
// its independent same-counter reservation. No credit from request/import
// guards, which may already have retired inside emit.
// Staged private compact ingress; production dispatch waits for owning Storage.
// Source-once logical cover only. No root/plan/context/callback reference and no
// Clone: moving this scalar into the location cannot form a retention cycle or
// grant any later request another work allowance. Minting remains gated on the
// shared source-work quote and a successful original-ledger debit.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct SourceBackingTail {
    prepaid_work: u64,
}
#[derive(Clone, Copy)]
enum SourceSnapshotMode { Legacy, Candidate }
impl SourceBackingTail {
    fn prepay(original: &OriginalSourcePlan, controller: &OwnedExternalCharge, q_pub: usize, q_dir: usize) -> Result<Self, Error> {
        let prepaid_work = pllm_models::source_work::source_backing_tail_quote(
            pllm_models::source_work::SourceBackingBounds { q_pub, q_dir },
        ).and_then(|quote| quote.total_work()).map_err(|_| Error::Bounds)?;
        original.prepay_compiler_metadata(controller, prepaid_work).map_err(|_| Error::Bounds)?;
        Ok(Self { prepaid_work })
    }
    pub(super) fn is_prepaid(&self) -> bool { self.prepaid_work != 0 }
    #[cfg(test)]
    pub(super) fn prepaid_work_for_tests(&self) -> u64 { self.prepaid_work }
}

#[cfg_attr(not(test), allow(dead_code))]
struct PublicSnapshotOwner {
    public: Arc<PublicSource>,
    charge: PublicSnapshotCharge,
}
// Same staged ingress owner; tests exercise payload-before-reservation retirement.
#[cfg_attr(not(test), allow(dead_code))]
struct PublicSnapshotCharge {
    #[cfg(test)]
    weak: std::sync::Weak<PublicSource>,
    guard: PublicSnapshotReservation,
}
enum PublicSnapshotReservation {
    Legacy(OwnedExternalCharge),
    // Reservation moved, not duplicated: the concrete directory owns it now.
    Sponsored,
}
impl PublicSnapshotReservation {
    fn is_for(&self, budget: &Budget) -> bool {
        matches!(self, Self::Legacy(guard) if guard.is_for(budget))
    }
}
#[cfg(test)]
impl Drop for PublicSnapshotCharge {
    fn drop(&mut self) {
        if let PublicSnapshotReservation::Legacy(guard) = &self.guard { PUBLIC_OWNER_DROP.with(|state| {
            state.set(Some((
                self.weak.upgrade().is_none(),
                guard.budget().used_bytes(),
                guard.charged_bytes(),
            )))
        }); }
    }
}
impl PublicSnapshotOwner {
    fn from_reserved(public: PublicSource, guard: PublicSnapshotReservation) -> Self {
        let public = Arc::new(public);
        #[cfg(test)]
        let weak = match &guard {
            PublicSnapshotReservation::Legacy(_) => Arc::downgrade(&public),
            PublicSnapshotReservation::Sponsored => std::sync::Weak::new(),
        };
        Self { public, charge: PublicSnapshotCharge {
            #[cfg(test)] weak,
            guard,
        } }
    }
    fn finish_source(
        mode: SourceSnapshotMode, importer: PublicSourceImport,
        original: &OriginalSourcePlan, controller: &OwnedExternalCharge,
        imports: &OwnedExternalCharge, root: &OwnedBudget,
        directory: Option<&snapshot_directory::OwnedSnapshotDirectory>,
    ) -> Result<Self, Error> {
        match mode {
            SourceSnapshotMode::Legacy => Self::new(importer.finish().map_err(|_| Error::Binding)?, root),
            SourceSnapshotMode::Candidate => Self::finish_candidate(
                importer, original, controller, imports, root, directory.ok_or(Error::Binding)?,
            ),
        }
    }
    fn payload_bytes(public: &PublicSource) -> Result<usize, Error> {
        let (layout, _) = std::alloc::Layout::new::<[std::sync::atomic::AtomicUsize; 2]>()
            .extend(std::alloc::Layout::new::<PublicSource>()).map_err(|_| Error::Bounds)?;
        let outside = public.resident_metadata_bytes()?.checked_sub(size_of::<PublicSource>()).ok_or(Error::Bounds)?;
        add(add(outside, layout.pad_to_align().size())?, size_of::<Self>())
    }
    fn check_budget(&self, budget: &Budget, directory: Option<&snapshot_directory::OwnedSnapshotDirectory>) -> Result<(), Error> {
        match &self.charge.guard {
            PublicSnapshotReservation::Legacy(guard) => {
                if !guard.is_for(budget) { return Err(Error::Binding); }
            }
            PublicSnapshotReservation::Sponsored => {
                let directory = directory.ok_or(Error::Binding)?;
                if !self.public.retains_directory(directory) { return Err(Error::Binding); }
                directory.check_source_sponsor(budget)?;
            }
        }
        Ok(())
    }
    // Not a default-route factory: only the staged consuming ingress calls this.
    #[cfg_attr(not(test), allow(dead_code))]
    fn new(public: PublicSource, root: &OwnedBudget) -> Result<Self, Error> {
        let payload = Self::payload_bytes(&public)?;
        let phase = add(
            root.budget().used_bytes(),
            add(payload, size_of::<OwnedExternalCharge>())?,
        )?;
        if phase > MAX_PROGRAM_BYTES {
            return Err(Error::Bounds);
        }
        let guard = root.charge_external(payload).map_err(|_| Error::Bounds)?;
        // Reservation precedes Arc allocation. Its peak is recorded by SAME
        // source counter; descriptor/file backing comes from actual finish.
        Ok(Self::from_reserved(public, PublicSnapshotReservation::Legacy(guard)))
    }

    // Private source-only opt-in. Both consuming representations keep genuine
    // original/controller/import reservation alive across this entire call.
    // No request/history/ExtendedMetadata route selects this constructor.
    // Still authoring-only: the norm marker does NOT close variable importer
    // refusal, finalizer ENTRY or late-census funding. No activation permission.
    fn finish_candidate(
        importer: PublicSourceImport,
        original: &OriginalSourcePlan,
        controller: &OwnedExternalCharge,
        imports: &OwnedExternalCharge,
        root: &OwnedBudget,
        directory: &snapshot_directory::OwnedSnapshotDirectory,
    ) -> Result<Self, Error> {
        // Concrete fixed header/result/move slots. The stage embeds its tail;
        // no second token is added for that same embedded storage.
        struct FinalizeStage {
            public: Option<PublicSource>,
            tail: Option<SourceBackingTail>,
            sponsor: Option<snapshot_directory::SourceBackingSponsor>,
        }
        let slots = [
            size_of::<FinalizeStage>(),
            size_of::<PublicSourceImport>(),
            size_of::<Result<PublicSource, String>>(),
            size_of::<Result<Self, Error>>(),
            size_of::<Self>(),
            size_of::<PublicSource>(), // shared Arc factory's moved payload
            size_of::<PublicSnapshotReservation>(), // moved factory argument
            size_of::<OwnedExternalCharge>(),
            size_of::<Result<OwnedExternalCharge, NativeError>>(),
            size_of::<Result<SourceBackingTail, Error>>(),
            size_of::<pllm_models::source_work::SourceFinalizeBounds>(),
            size_of::<pllm_models::source_work::SourceBackingBounds>(),
            2 * size_of::<pllm_models::source_work::SourceControlQuote>(),
            size_of::<Result<pllm_models::source_work::SourceControlQuote, pllm_models::source_work::SourceWorkError>>(),
            size_of::<Result<u64, pllm_models::source_work::SourceWorkError>>(),
            size_of::<(&OriginalSourcePlan, &OwnedExternalCharge, &OwnedExternalCharge,
                &OwnedBudget, &snapshot_directory::OwnedSnapshotDirectory)>(),
            16 * size_of::<usize>(),
            // finish's fixed diagnostic, including String backing on refusal.
            "incomplete public source import".len(),
            "public source importer is retired".len(),
        ];
        let fixed = slots.into_iter().try_fold(std::mem::size_of_val(&slots), add)?;
        #[cfg(test)]
        PUBLIC_FINALIZE_INPUTS.with(|state| state.set((fixed, slots.len())));
        let seed = pllm_models::source_work::source_finalize_seed_quote(
            pllm_models::source_work::SourceFinalizeBounds {
                // Fixed identity/Option/header checks, three quote/debit results,
                // finish cursor/length/offset/writer checks and stage transport.
                protected_header: pllm_models::source_work::SourceControlBounds { visits: 64, logical_slot_bytes: fixed },
                quote: pllm_models::source_work::SourceControlBounds { visits: slots.len(), logical_slot_bytes: fixed },
                debit_refusal: pllm_models::source_work::SourceControlBounds { visits: 16, logical_slot_bytes: fixed },
            },
        ).and_then(|quote| quote.total_work()).map_err(|_| Error::Bounds)?;
        original.prepay_compiler_metadata(controller, seed).map_err(|_| Error::Bounds)?;
        if !std::ptr::eq(original.budget(), root.budget()) || !imports.is_for(root.budget()) {
            return Err(Error::Binding);
        }
        directory.check_budget(root.budget())?;
        directory.check_directory_sponsor(root.budget())?;
        // New finalization/move/result slots need their own reservation too;
        // the old importer/DTO reservation is only a borrowed size bound.
        if add(root.budget().used_bytes(), add(fixed, size_of::<OwnedExternalCharge>())?)? > MAX_PROGRAM_BYTES {
            return Err(Error::Bounds);
        }
        let _finalize_charge = root.charge_external(fixed).map_err(|_| Error::Bounds)?;
        // The existing importer construction quote bounds its copied keys, map
        // entries and file Arcs by this reservation. It is a size bound ONLY:
        // pay fresh work here, never spend its old DTO/import work a second time.
        // A map entry costs >= one byte, so 16 visits per admitted payload byte
        // bounds the census loop's key/entry/Arc/checked-arithmetic transitions.
        let import_bytes = imports.payload_bytes();
        if import_bytes > MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
        let census_visits = import_bytes.checked_mul(16).ok_or(Error::Bounds)?;
        let census = pllm_models::source_work::source_finalize_seed_quote(
            pllm_models::source_work::SourceFinalizeBounds {
                protected_header: pllm_models::source_work::SourceControlBounds { visits: 16, logical_slot_bytes: fixed },
                quote: pllm_models::source_work::SourceControlBounds { visits: census_visits, logical_slot_bytes: add(import_bytes, fixed)? },
                debit_refusal: pllm_models::source_work::SourceControlBounds { visits: 16, logical_slot_bytes: fixed },
            },
        ).and_then(|quote| quote.total_work()).map_err(|_| Error::Bounds)?;
        original.prepay_compiler_metadata(controller, census).map_err(|_| Error::Bounds)?;
        let mut stage = FinalizeStage { public: Some(importer.finish().map_err(|_| Error::Binding)?), tail: None, sponsor: None };
        let public = stage.public.as_ref().ok_or(Error::Retired)?;
        if !public.retains_directory(directory) { return Err(Error::Binding); }
        let q_pub = Self::payload_bytes(public)?;
        // Directory acquisition/retirement was paid before acquisition. This
        // later PUBLIC-only obligation cannot remint its directory component.
        stage.tail = Some(SourceBackingTail::prepay(original, controller, q_pub, 0)?);
        if add(root.budget().used_bytes(), add(q_pub, size_of::<OwnedExternalCharge>())?)? > MAX_PROGRAM_BYTES {
            return Err(Error::Bounds);
        }
        stage.sponsor = Some(snapshot_directory::SourceBackingSponsor {
            tail: stage.tail.take().ok_or(Error::Retired)?,
            charge: root.charge_external(q_pub).map_err(|_| Error::Bounds)?,
        });
        if let Err((error, sponsor)) = directory.install_source_sponsor(stage.sponsor.take().ok_or(Error::Retired)?) {
            // Public payload first, intact failed candidate next; caller still
            // holds original/controller/import guard/root. Keep original error.
            stage.sponsor = Some(sponsor);
            return Err(error);
        }
        // Install precedes public Arc creation/escape; directory backs F=0 too.
        Ok(Self::from_reserved(stage.public.take().ok_or(Error::Retired)?, PublicSnapshotReservation::Sponsored))
    }
}

impl SourceRequestImport {
    /// Lexical test adapter over actual production source/import/input factories.
    /// Not a storage publication or an executable entry. The complete compact
    /// entry must take over this custody before production activation.
    #[cfg(test)]
    pub(in crate::replicated_decoder::program) fn with_created<R>(
        self,
        emit: impl FnOnce(CreatedInputs<'_>, OwnedExternalCharge) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.consume_compact(|created, guard, _, _, _| emit(created, guard))
            .map(compact_pending::SourceCustody::into_test_payload)
    }

    /// Fixed bounded opt-in admission, not a new numeric/protocol choice. Large
    /// or unknown shapes fail closed; old constructors never enter this route.
    pub fn new(raw: &[u8]) -> Result<Self, Error> {
        Self::new_inner(raw, None)
    }

    /// Private native server opt-in. These bytes come from the server's trusted
    /// Experiment/config path, NEVER a client Manifest policy selector. This is
    /// resource permission only; original config factory and public snapshot
    /// verification remain independent and unchanged.
    #[doc(hidden)]
    pub fn new_checked_public(
        raw: &[u8],
        server_experiment: &[u8],
        server_config: &[u8],
    ) -> Result<Self, Error> {
        if server_experiment.is_empty()
            || server_experiment.len() > 32 << 10
            || server_config.is_empty()
            || server_config.len() > crate::replicated_decoder::source_policy::CONFIG_BYTES
        {
            return Err(Error::Bounds);
        }
        Self::new_inner(raw, Some((server_experiment, server_config)))
    }

    /// Nonconstructing original source quote. No checkpoint/tensor reads, native
    /// arithmetic factory, request, worker or child process is part of this API.
    /// Finite memory/phase/work refusal remains a normal typed result.
    /// Returns ORIGINAL source-owner resources only, not aggregate admission:
    /// server C9/policy work is separately removed from its ledger ceiling and
    /// same-counter server owners remain live during the entire query phase.
    #[doc(hidden)]
    pub fn quote_checked_public(
        server_experiment: &[u8],
        server_config: &[u8],
        rows: usize,
        outputs: usize,
    ) -> Result<original_source::Resources, Error> {
        use crate::replicated_decoder::source_policy;
        if server_experiment.is_empty()
            || server_experiment.len() > 32 << 10
            || server_config.is_empty()
            || server_config.len() > source_policy::CONFIG_BYTES
        {
            return Err(Error::Bounds);
        }
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).map_err(|_| Error::Bounds)?;
        let _controls = root
            .charge_external(server_controller_bytes())
            .map_err(|_| Error::Bounds)?;
        let server = import_json(&root, server_experiment)?;
        let config = import_json(&root, server_config)?;
        let workload = DecoderWorkload {
            batch: 1,
            max_input_tokens: u64::try_from(rows).map_err(|_| Error::Bounds)?,
            max_new_tokens: u64::try_from(outputs).map_err(|_| Error::Bounds)?,
        };
        let limits = source_policy::admitted_limits(&server, &config, None, workload)?;
        let bootstrap =
            original_source::bootstrap_bytes(&config, limits).map_err(|_| Error::Bounds)?;
        let quote = original_source::quote(
            config,
            root.charge_external(bootstrap).map_err(|_| Error::Bounds)?,
            workload,
            limits,
        )
        .map_err(|_| Error::Bounds)?;
        Ok(quote.resources())
    }

    fn new_inner(raw: &[u8], server: Option<(&[u8], &[u8])>) -> Result<Self, Error> {
        Self::new_inner_mode(raw, server, None)
    }

    // Genuine directory-only candidate test ingress, selected BEFORE geometry
    // or directory acquisition. Ordinary public constructors cannot select it.
    // Importer remains Legacy here: genuine norm/key adapters separately enter
    // into_pending_candidate; directory funding must not activate that profile.
    #[cfg(test)]
    fn new_checked_public_directory_candidate(
        raw: &[u8], experiment: &[u8], config: &[u8], prepared: bool,
    ) -> Result<Self, Error> {
        if experiment.is_empty() || experiment.len() > 32 << 10
            || config.is_empty() || config.len() > crate::replicated_decoder::source_policy::CONFIG_BYTES {
            return Err(Error::Bounds);
        }
        Self::new_inner_mode(raw, Some((experiment, config)), Some(prepared))
    }

    fn new_inner_mode(
        raw: &[u8], server: Option<(&[u8], &[u8])>, candidate_directory: Option<bool>,
    ) -> Result<Self, Error> {
        use crate::replicated_decoder::source_policy;
        if raw.is_empty() || raw.len() > 1 << 20 {
            return Err(Error::Bounds);
        }
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).map_err(prefix_bounds_error)?;
        let bootstrap = source_union_quote().map_err(prefix_bounds_error)?;
        root.reserve_bootstrap(bootstrap).map_err(prefix_bounds_error)?;
        // Full actual Pending/control layouts, before all source factories.
        // SAME guard subsequently transfers into emission/finalization.
        // Candidate issuer boundary precedes C9/original geometry. Storage is
        // admitted for the whole opt-in ingress before policy knows Compact vs
        // Expanded. Expanded leaves these optional directory slots unused and
        // never creates a directory or debits a directory tail.
        let controller_bytes = if candidate_directory.is_some() {
            pending_controller_bytes().checked_add(snapshot_directory::DIRECTORY_ENTRY_BYTES)
                .ok_or(Error::Bounds)?
        } else { pending_controller_bytes() };
        let controller = root
            .charge_external(controller_bytes)
            .map_err(prefix_bounds_error)?;
        // Additional named server controller/return slots BEFORE C9 factories.
        // Caller CPython backing/allocator/RSS remains outside this logical
        // counter; import_json preserves E11's explicit borrowed-copy window.
        let _server_controls = match server {
            Some(_) => Some(
                root.charge_external(server_controller_bytes())
                    .map_err(prefix_bounds_error)?,
            ),
            None => None,
        };
        let server_document = server
            .map(|(experiment, _)| import_json(&root, experiment))
            .transpose()?;
        let imported = import_json(&root, raw)?;
        let counts = imported.payload().counts();
        let document = imported.payload().value();
        if document.get("storage").is_some() {
            return Err(Error::Binding);
        }
        if server.is_some()
            && (document.get("source_policy").is_some() || document.get("source_limits").is_some())
        {
            return Err(Error::Binding);
        }
        let config_values = document
            .get("config")
            .and_then(|v| v.as_array())
            .ok_or(Error::Binding)?;
        if config_values.is_empty() || config_values.len() > 1 << 20 {
            return Err(Error::Bounds);
        }
        let workload = DecoderWorkload {
            batch: 1,
            max_input_tokens: document
                .get("rows")
                .and_then(|v| v.as_u64())
                .ok_or(Error::Binding)?,
            max_new_tokens: document
                .get("outputs")
                .and_then(|v| v.as_u64())
                .ok_or(Error::Binding)?,
        };
        let config = if let Some((_, actual)) = server {
            if config_values.len() != actual.len()
                || !config_values
                    .iter()
                    .zip(actual)
                    .all(|(value, byte)| value.as_u64() == Some(u64::from(*byte)))
            {
                return Err(Error::Binding);
            }
            // The actual SERVER configuration is the original factory input.
            import_json(&root, actual)?
        } else {
            let config = root
                .charge_external(config_values.len())
                .map_err(|_| Error::Bounds)?
                .try_build(|_| {
                    // Config destination, source JSON owner, raw owner and result
                    // overlap are already represented by these live reservations.
                    root.budget().admit_peak(root.budget().used_bytes())?;
                    let mut bytes = Vec::new();
                    bytes
                        .try_reserve_exact(config_values.len())
                        .map_err(|_| pllm_garble::shared_allocation::Error::Resource)?;
                    if bytes.capacity() != config_values.len() {
                        return Err(pllm_garble::shared_allocation::Error::Resource);
                    }
                    for value in config_values {
                        bytes.push(
                            value
                                .as_u64()
                                .and_then(|n| u8::try_from(n).ok())
                                .ok_or(pllm_garble::shared_allocation::Error::Resource)?,
                        );
                    }
                    Ok(bytes)
                })
                .map_err(|_| Error::Binding)?;
            import_json_owner(&root, config)?
        };
        let (limits, storage) = if let Some(server_document) = &server_document {
            source_policy::admitted_choice(server_document, &config, Some(&imported), workload)?
        } else {
            (
                source_limits(),
                crate::replicated_decoder::sdk::SourceStorage::Expanded,
            )
        };
        let original = if storage == crate::replicated_decoder::sdk::SourceStorage::Compact
            && candidate_directory.is_none() {
            let request = request_source_limits(workload.max_new_tokens)?;
            let bootstrap = original_source::request_bootstrap_bytes(&config, limits, request)
                .map_err(|_| Error::Bounds)?;
            let quote = original_source::quote_request(config,
                root.charge_external(bootstrap).map_err(|_| Error::Bounds)?, workload, limits, request,
            ).map_err(|_| Error::Binding)?;
            #[cfg(test)] test_policy_factory_trap();
            quote.construct().map_err(|_| Error::Binding)?.into_transport()
        } else {
            // Generic Expanded/isolated and inactive Candidate stay generic.
            let bootstrap = original_source::bootstrap_bytes(&config, limits).map_err(|_| Error::Bounds)?;
            let quote = original_source::quote(config,
                root.charge_external(bootstrap).map_err(|_| Error::Bounds)?, workload, limits,
            ).map_err(|_| Error::Binding)?;
            #[cfg(test)] test_policy_factory_trap();
            quote.construct().map_err(|_| Error::Binding)?
        };
        // Manifest DTO bound from the SAME admitted immutable C9 tree. Price a
        // complete typed tree node per JSON span (including staging/overwrite),
        // plus all decoded text. This is deliberately conservative, no MAX-cap
        // credit or unbounded serde parse. Borrowed Value deserialization only.
        let node = source_registry::tree_entry_bytes::<(String, SourceTensor)>()?
            .max(source_registry::tree_entry_bytes::<(String, BlockNorms)>()?);
        let dto_bytes = counts
            .spans
            .checked_mul(node)
            .and_then(|n| n.checked_add(counts.decoded_string_bytes))
            .and_then(|n| n.checked_add(size_of::<Manifest>()))
            .ok_or(Error::Bounds)?;
        let dto_guard = root.charge_external(dto_bytes).map_err(|_| Error::Bounds)?;
        // Prepay the borrowed typed-DTO pass under the genuine source's same
        // cumulative ledger before serde allocates. No JSON reparse or Value
        // clone. Opaque serde/private allocator CPU remains unqualified.
        let dto_work = counts
            .spans
            .checked_mul(
                counts
                    .decoded_string_bytes
                    .checked_add(counts.spans)
                    .ok_or(Error::Bounds)?,
            )
            .ok_or(Error::Bounds)?;
        original
            .prepay_compiler_metadata(
                &dto_guard,
                u64::try_from(dto_work).map_err(|_| Error::Bounds)?,
            )
            .map_err(|_| Error::Bounds)?;
        let manifest = dto_guard
            .try_build(|_| {
                root.budget().admit_peak(root.budget().used_bytes())?;
                Manifest::deserialize(imported.payload().value())
                    .map_err(|_| pllm_garble::shared_allocation::Error::Resource)
            })
            .map_err(|_| Error::Binding)?;
        let directory = match (candidate_directory, storage) {
            (Some(prepared), crate::replicated_decoder::sdk::SourceStorage::Compact) => {
                let directory = if prepared {
                    let directory = snapshot_directory::OwnedSnapshotDirectory::prepare_candidate(&original, &controller, &root)?;
                    directory.start()?;
                    directory
                } else {
                    snapshot_directory::OwnedSnapshotDirectory::create_candidate(&original, &controller, &root)?
                };
                Some(directory)
            }
            _ => None,
        };
        let ingress = ingress::OwnedSourceIngress {
            directory,
            original,
            raw: SourceIngressRaw::Wire(imported),
            limits,
            storage,
            controller,
            root,
        };
        ingress.into_pending(manifest)
    }

    pub fn session(&self) -> Result<[u8; 32], Error> {
        Ok(self
            .0
            .as_ref()
            .ok_or(Error::Retired)?
            .manifest
            .payload()
            .session)
    }
    pub fn append(&mut self, key: &str, offset: usize, bytes: &[u8]) -> Result<(), Error> {
        #[cfg(test)]
        test_policy_factory_trap();
        let mut owner = PendingRetirementGuard(Some(self.0.take().ok_or(Error::Retired)?));
        #[cfg(test)]
        {
            observe_child_entry_for_tests(TestHoldPhase::AppendBefore, Some(&owner.importer), owner.root.budget());
            observe_parent_hold_for_tests(TestHoldPhase::AppendBefore, &owner.imports, &owner.root, owner.importer.is_empty_for_tests());
        }
        owner
            .importer
            .append(key, offset, bytes)
            .map_err(|_| {
                #[cfg(test)]
                observe_parent_hold_for_tests(TestHoldPhase::AppendRefusal, &owner.imports, &owner.root, owner.importer.is_empty_for_tests());
                Error::Binding
            })?;
        self.0 = owner.0.take();
        drop(owner); // empty O retires while restored parent's imports cover it
        Ok(())
    }
    pub fn finish(mut self) -> Result<crate::replicated_decoder::sdk::SourceRequestProgram, Error> {
        if self.0.as_ref().ok_or(Error::Retired)?.storage
            == crate::replicated_decoder::sdk::SourceStorage::Compact
        {
            return crate::replicated_decoder::sdk::SourceRequestProgram::finish_compact(self);
        }
        let mut owner = PendingRetirementGuard(Some(self.0.take().ok_or(Error::Retired)?));
        owner.root.budget()
            .admit_peak(owner.root.budget().used_bytes())
            .map_err(|_| Error::Bounds)?;
        let Pending {
            directory,
            importer,
            original,
            manifest,
            raw,
            limits,
            storage: _,
            registry,
            imports,
            controller,
            root,
        } = owner.0.take().expect("expanded retirement owner installed");
        let mut importing = compact_pending::ImportStage {
            importer: Some(importer), charge: Some(imports),
        };
        // Destination owns original imports BEFORE empty O is destroyed; no
        // callbacks/fallible work or repricing intervene in this handoff.
        #[cfg(test)]
        {
            observe_child_entry_for_tests(TestHoldPhase::ExpandedBeforeEmpty, importing.importer.as_ref(), root.budget());
            observe_parent_hold_for_tests(TestHoldPhase::ExpandedBeforeEmpty, importing.charge.as_ref().unwrap(), &root, false);
        }
        drop(owner);
        #[cfg(test)]
        {
            observe_parent_hold_for_tests(TestHoldPhase::ExpandedAfterEmpty, importing.charge.as_ref().unwrap(), &root, false);
            observe_parent_hold_for_tests(TestHoldPhase::ExpandedBeforeFinish, importing.charge.as_ref().unwrap(), &root, false);
            if TEST_EXPANDED_FINISH_UNWIND.with(|flag| flag.replace(false)) {
                panic!("expanded unwind after empty guard, before importer finish");
            }
        }
        let public = Arc::new(importing.importer.take().ok_or(Error::Retired)?
            .finish().map_err(|_| {
                #[cfg(test)]
                observe_parent_hold_for_tests(TestHoldPhase::ExpandedFinishRefusal, importing.charge.as_ref().unwrap(), &root, importing.importer.is_none());
                Error::Binding
            })?);
        let result = crate::replicated_decoder::sdk::SourceRequestProgram::construct(
            original,
            manifest,
            public,
            registry,
            importing.charge.take().ok_or(Error::Retired)?,
            controller,
            limits,
            MAX_PROGRAM_BYTES,
        );
        drop(directory); // concrete keepalive spans importer finish/refusal
        drop(raw);
        drop(root);
        result
    }
}

#[cfg(not(test))]
type HandoffIngress = ingress::OwnedSourceIngress;
#[cfg(not(test))]
pub(in crate::replicated_decoder::program) type HandoffSlot<T> = T;
#[cfg(test)]
pub(in crate::replicated_decoder::program) type HandoffSlot<T> = Observed<T>;

// Test-only mirror preserves the actual ingress field/drop order. No observer
// enters real ingress, Pending or downstream owners.
#[cfg(test)]
struct HandoffIngress {
    directory: Observed<Option<Arc<snapshot_directory::OwnedSnapshotDirectory>>>,
    original: Observed<OriginalSourcePlan>,
    raw: Observed<SourceIngressRaw>,
    limits: original_source::Limits,
    storage: crate::replicated_decoder::sdk::SourceStorage,
    controller: Observed<OwnedExternalCharge>,
    root: OwnedBudget,
}

#[cfg(test)]
pub(in crate::replicated_decoder::program) struct Observed<T> {
    value: T,
    after: AfterDrop,
}
#[cfg(test)]
struct AfterDrop {
    trace: Option<Arc<Trace>>,
    event: Event,
    armed: bool,
}
#[cfg(test)]
#[derive(Clone, Copy)]
pub(in crate::replicated_decoder::program) enum Event {
    DirectorySlot,
    OriginalSlot,
    RawSlot,
    ManifestSlot,
    ControllerCharge,
    CreatedInputs,
}
#[cfg(test)]
pub(in crate::replicated_decoder::program) struct Trace {
    next: std::sync::atomic::AtomicUsize,
    completed: [std::sync::atomic::AtomicUsize; 5],
    // Inert identity only; never dereferenced.
    budget_id: usize,
}
#[cfg(test)]
impl Drop for AfterDrop {
    fn drop(&mut self) {
        // Normal nonpanicking destruction only, not unwind-completion evidence.
        // The test retains its Arc until all markers have retired.
        if self.armed {
            if let Some(trace) = &self.trace {
                let ordinal = trace.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // Separate per-instance traces reuse the original-slot cell for
                // the constructor's complete CreatedInputs aggregate.
                let index = match self.event {
                    Event::CreatedInputs => Event::OriginalSlot as usize,
                    event => event as usize,
                };
                trace.completed[index]
                    .store(ordinal, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}

#[cfg(not(test))]
pub(in crate::replicated_decoder::program) fn slot_ref<T>(slot: &HandoffSlot<T>) -> &T {
    slot
}
#[cfg(test)]
pub(in crate::replicated_decoder::program) fn slot_ref<T>(slot: &HandoffSlot<T>) -> &T {
    &slot.value
}
#[cfg(not(test))]
fn slot_mut<T>(slot: &mut HandoffSlot<T>) -> &mut T {
    slot
}
#[cfg(test)]
fn slot_mut<T>(slot: &mut HandoffSlot<T>) -> &mut T {
    &mut slot.value
}
#[cfg(not(test))]
pub(in crate::replicated_decoder::program) fn slot_take<T>(slot: HandoffSlot<T>) -> T {
    slot
}
#[cfg(test)]
pub(in crate::replicated_decoder::program) fn slot_take<T>(slot: HandoffSlot<T>) -> T {
    let Observed { value, mut after } = slot;
    after.armed = false;
    value
}

#[cfg(test)]
pub(in crate::replicated_decoder::program) fn observe<T>(value: T, trace: Option<&Arc<Trace>>, event: Event) -> Observed<T> {
    Observed {
        value,
        after: AfterDrop { trace: trace.map(Arc::clone), event, armed: true },
    }
}

#[cfg(test)]
impl Trace {
    pub(in crate::replicated_decoder::program) fn new(budget: &Budget) -> Arc<Self> {
        Arc::new(Self {
            next: std::sync::atomic::AtomicUsize::new(1),
            completed: std::array::from_fn(|_| std::sync::atomic::AtomicUsize::new(0)),
            budget_id: budget as *const _ as usize,
        })
    }
    pub(in crate::replicated_decoder::program) fn completion(&self, event: Event) -> usize {
        let index = match event {
            Event::CreatedInputs => Event::OriginalSlot as usize,
            event => event as usize,
        };
        self.completed[index].load(std::sync::atomic::Ordering::Relaxed)
    }
    pub(in crate::replicated_decoder::program) fn budget_id(&self) -> usize {
        self.budget_id
    }
    pub(in crate::replicated_decoder::program) fn next_ordinal(&self) -> usize {
        self.next.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(test)]
fn wrap_handoff(
    ingress: ingress::OwnedSourceIngress,
    manifest: OwnedCharged<Manifest>,
    trace: Option<&Arc<Trace>>,
) -> (HandoffIngress, HandoffSlot<OwnedCharged<Manifest>>) {
    let ingress::OwnedSourceIngress {
        directory, original, raw, limits, storage, controller, root,
    } = ingress;
    (
        HandoffIngress {
            directory: observe(directory, trace, Event::DirectorySlot),
            original: observe(original, trace, Event::OriginalSlot),
            raw: observe(raw, trace, Event::RawSlot),
            limits,
            storage,
            controller: observe(controller, trace, Event::ControllerCharge),
            root,
        },
        observe(manifest, trace, Event::ManifestSlot),
    )
}

impl ingress::OwnedSourceIngress {
    // Shared worker/publisher transition; never constructs a Budget or reparses
    // raw configuration. All inputs are owned fields of the genuine ingress.
    fn into_pending(self, manifest: OwnedCharged<Manifest>) -> Result<SourceRequestImport, Error> {
        #[cfg(not(test))]
        {
            pending_transition(self, manifest)
        }
        #[cfg(test)]
        {
            let (ingress, manifest) = wrap_handoff(self, manifest, None);
            pending_transition(ingress, manifest)
        }
    }

    // Private source-only norm-check candidate. Legacy wrappers never select
    // this mode; a norm completion is not finalizer ENTRY permission.
    fn into_pending_candidate(mut self, manifest: OwnedCharged<Manifest>) -> Result<SourceRequestImport, Error> {
        if self.storage == crate::replicated_decoder::sdk::SourceStorage::Compact {
            if let Some(directory) = &self.directory {
                directory.check_directory_sponsor(self.root.budget())?;
            } else {
                // Earlier issuer admission, before the directory helper. The
                // actual surviving controller is resized; a numeric bound alone
                // is not substituted for its reservation. Keep self intact.
                snapshot_directory::admit_candidate_entry(
                    &self.original, &mut self.controller, &self.root,
                )?;
            }
        }
        #[cfg(not(test))]
        { pending_transition_mode(self, manifest, SourceSnapshotMode::Candidate) }
        #[cfg(test)]
        {
            let (ingress, manifest) = wrap_handoff(self, manifest, None);
            pending_transition_mode(ingress, manifest, SourceSnapshotMode::Candidate)
        }
    }

    #[cfg(test)]
    fn into_pending_observed(
        self,
        manifest: OwnedCharged<Manifest>,
        trace: &Arc<Trace>,
    ) -> Result<SourceRequestImport, Error> {
        let (ingress, manifest) = wrap_handoff(self, manifest, Some(trace));
        pending_transition(ingress, manifest)
    }
}

fn pending_transition(
    ingress: HandoffIngress,
    manifest: HandoffSlot<OwnedCharged<Manifest>>,
) -> Result<SourceRequestImport, Error> {
    pending_transition_mode(ingress, manifest, SourceSnapshotMode::Legacy)
}

fn pending_transition_mode(
    ingress: HandoffIngress,
    manifest: HandoffSlot<OwnedCharged<Manifest>>,
    mode: SourceSnapshotMode,
) -> Result<SourceRequestImport, Error> {
    // Bind in this order so refusal/unwind retires manifest before intact
    // ingress. This makes no claim that moved-from parameter storage retires.
    let ingress = ingress;
    let manifest = manifest;
    if !std::ptr::eq(slot_ref(&manifest).budget(), ingress.root.budget())
        || !std::ptr::eq(slot_ref(&ingress.original).budget(), ingress.root.budget())
        || !std::ptr::eq(slot_ref(&ingress.raw).budget(), ingress.root.budget())
        || !slot_ref(&ingress.controller).is_for(ingress.root.budget())
    {
        return Err(Error::Binding);
    }
    check_source(slot_ref(&ingress.original), slot_ref(&manifest).payload())?;
    let new_directory = match (ingress.storage, slot_ref(&ingress.directory).as_ref()) {
        (crate::replicated_decoder::sdk::SourceStorage::Compact, Some(owner)) => {
            owner.check_budget(ingress.root.budget())?;
            if matches!(mode, SourceSnapshotMode::Candidate) {
                owner.check_directory_sponsor(ingress.root.budget())?;
            }
            None
        }
        (crate::replicated_decoder::sdk::SourceStorage::Compact, None) => Some(match mode {
            SourceSnapshotMode::Legacy => snapshot_directory::OwnedSnapshotDirectory::create(
                slot_ref(&ingress.original),
                slot_ref(&ingress.controller),
                &ingress.root,
            )?,
            SourceSnapshotMode::Candidate => snapshot_directory::OwnedSnapshotDirectory::create_candidate(
                slot_ref(&ingress.original), slot_ref(&ingress.controller), &ingress.root,
            )?,
        }),
        (crate::replicated_decoder::sdk::SourceStorage::Expanded, None) => None,
        _ => return Err(Error::Binding),
    };
    // Preparation borrows intact ingress; later preparation locals retire
    // before new_directory, manifest and ingress on refusal/unwind. Partial
    // directory creation likewise borrows ingress. Escaped Arcs, allocator
    // cleanup, abort and full-resource funding are outside this ordering claim.
    let (importer, registry, imports) = {
        let directory = slot_ref(&ingress.directory).as_ref().or(new_directory.as_ref());
        let mut registry = ingress.root.charge_external(0).map_err(|_| Error::Bounds)?;
        let mut imports = ingress.root.charge_external(0).map_err(|_| Error::Bounds)?;
        let owners = SourceConstructionOwners {
            manifest: slot_ref(&manifest).payload(),
            incoming: None,
            public: None,
            retained_baseline_bytes: ingress.root
                .budget()
                .used_bytes()
                .checked_sub(registry.payload_bytes())
                .ok_or(Error::Bounds)?,
        };
        let q = SourceRegistry::original_construction_quote(slot_ref(&ingress.original), &owners, MAX_PROGRAM_BYTES)?;
        registry
            .resize_payload(q.new_owned_peak_bytes)
            .map_err(|_| Error::Bounds)?;
        // The new request constructor allowance is for VALIDATED records only.
        // This existing funnel separately debits its actual semantic/source
        // metadata visit envelope BEFORE source_shapes/validate_source_records.
        // Its preceding admission/census scans are NOT funded retrospectively
        // from the new postvalidation T/R/K/D/B bound.
        let descriptors = SourceRegistry::from_original_records_checked(
            slot_ref(&ingress.original),
            &owners,
            &registry,
            MAX_PROGRAM_BYTES,
        )?;
        let q = match mode {
            SourceSnapshotMode::Legacy => PublicSourceImport::construction_quote(&descriptors, ingress.root.budget().used_bytes())?,
            SourceSnapshotMode::Candidate => PublicSourceImport::construction_quote_candidate(&descriptors, ingress.root.budget().used_bytes())?,
        };
        q.admit(MAX_PROGRAM_BYTES)?;
        imports
            .resize_payload(q.new_owned_peak_bytes)
            .map_err(|_| Error::Bounds)?;
        ingress.root.budget()
            .admit_peak(ingress.root.budget().used_bytes())
            .map_err(|_| Error::Bounds)?;
        let importer = match mode {
            SourceSnapshotMode::Legacy => PublicSourceImport::new_checked_location(
                &descriptors,
                ingress.root.budget().used_bytes().checked_sub(imports.payload_bytes()).ok_or(Error::Bounds)?,
                MAX_PROGRAM_BYTES,
                directory.map(|owner| Arc::clone(owner) as Arc<dyn pllm_core::public_file::SnapshotDirectory>),
            )?,
            SourceSnapshotMode::Candidate => PublicSourceImport::new_checked_location_candidate(
                &descriptors,
                slot_ref(&ingress.original),
                slot_ref(&ingress.controller),
                &imports,
                &ingress.root,
                directory,
                q.new_owned_peak_bytes,
            )?,
        };
        (importer, registry, imports)
    };
    // Commit only after the last fallible call and the preparation borrows.
    let HandoffIngress {
        directory,
        original,
        raw,
        limits,
        storage,
        controller,
        root,
    } = ingress;
    let directory = slot_take(directory).or(new_directory);
    let original = slot_take(original);
    let raw = slot_take(raw);
    let controller = slot_take(controller);
    let manifest = slot_take(manifest);
    Ok(SourceRequestImport(Some(Pending {
        directory,
        importer,
        original,
        manifest,
        raw,
        limits,
        storage,
        registry,
        imports,
        controller,
        root,
    })))
}

#[cfg(test)]
#[path = "source_entry_tests.rs"]
mod tests;

#[cfg(test)]
mod shared_raw_ingress_regression {
    use super::*;
    use pllm_garble::shared_allocation::MAX_ALLOCATION_BYTES;

    #[test]
    fn legacy_json_limits_remain_frozen_after_generic_extraction() {
        let limits = json_limits();
        assert_eq!((limits.max_source_bytes, limits.max_nodes, limits.max_depth),
            (1 << 20, 65536, 16));
        assert_eq!((limits.max_string_bytes, limits.max_number_bytes, limits.max_number_work),
            (1 << 20, 64, 100_000_000));
        assert_eq!((limits.max_work, limits.max_payload_bytes), (1_000_000_000, 8 << 20));
        assert_eq!(original_source::bootstrap_json_limits().max_source_bytes, 16384);
    }

    #[test]
    fn legacy_raw_import_and_shared_acquisition_retain_same_original_owners_and_work() {
        let first = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let second = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let raw = br#"{"a":[1,true,"text"],"b":null}"#;
        let legacy = import_json(&first, raw).unwrap();
        let original = original_source::acquire_raw(&second, raw).unwrap();
        let pointer = original.payload().as_ptr();
        let shared = import_json_owner(&second, original).unwrap();
        assert_eq!(legacy.payload().value(), shared.payload().value());
        assert_eq!(shared.payload().raw().as_ptr(), pointer);
        assert_eq!(shared.payload().raw(), raw);
        assert!(std::ptr::eq(shared.payload().budget(), second.budget()));
        let old = legacy.payload().resources();
        let new = shared.payload().resources();
        assert_eq!(old.work, new.work);
        assert_eq!(old.incoming_owner_bytes, new.incoming_owner_bytes);
        assert_eq!(old.required_working_payload, new.required_working_payload);
        assert_eq!(old.working_charge_bytes, new.working_charge_bytes);
        assert_eq!(old.original_owners_peak_bytes, new.original_owners_peak_bytes);
        assert_eq!(first.budget().used_bytes(), second.budget().used_bytes());
        assert_eq!(first.budget().admitted_peak_bytes(), second.budget().admitted_peak_bytes());
    }

    #[test]
    fn legacy_raw_import_keeps_allocation_before_parser_refusal_and_error_mapping() {
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        assert!(matches!(import_json(&budget, b"{"), Err(Error::Binding)));
        assert!(matches!(import_json(&budget, b""), Err(Error::Binding)));
        let baseline = budget.budget().used_bytes();
        // This is legacy's 1MiB ceiling, NOT either new private ceiling. Legacy
        // still acquires the raw owner before JSON's max_source refusal.
        let raw = vec![b' '; (1 << 20) + 1];
        assert!(matches!(import_json(&budget, &raw), Err(Error::Binding)));
        assert!(budget.budget().admitted_peak_bytes()
            >= baseline + 2 * raw.len() + size_of::<OwnedCharged<Vec<u8>>>());
        let small = OwnedBudget::new(baseline).unwrap();
        assert!(matches!(import_json(&small, b"{"), Err(Error::Bounds)));
    }
}
