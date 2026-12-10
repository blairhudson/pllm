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

// Only this module can mint a permit, and only the consuming frame method
// mints one. The child borrowed expansion is not an alternative append API.
#[cfg(test)]
pub(in crate::replicated_decoder) struct CollectedReplayFrame(());

/// Minted only after the owning importer validates the receipt and raw bytes.
#[cfg(all(test, target_os = "macos"))]
pub(in crate::replicated_decoder) struct AuthenticatedScannerReceipt(());

#[cfg(test)]
#[derive(Clone, Copy)]
pub(in crate::replicated_decoder) enum CollectedReplayRows {
    Checked,
    TryProof,
    FixedTryProof,
    // Same fixed row loop; opt in only to the authenticated typed writer tail.
    FixedTryProofTypedWriter,
    // Digest-only output, deliberately ineligible for graph/share handoff.
    FixedTryProofI64Le,
    #[cfg(unix)]
    FixedTryProofTypedBlockStatWriter,
    #[cfg(unix)]
    FixedTryProofScalarWriteDebit { target: &'static str, one_short: bool },
    #[cfg(target_os = "macos")]
    FixedTryProofI64LeExactPieceDebit { target: &'static str, one_short: bool },
}

// Only the guarded replay append can supply these loans. Its selector chooses
// a frame and an exact/short fixture, not a payer, quote or authorization result.
#[cfg(all(test, unix))]
pub(in crate::replicated_decoder) struct CollectedReplayScalarDebit<'a> {
    original: &'a OriginalSourcePlan,
    controller: &'a OwnedExternalCharge,
    one_short: bool,
}

#[cfg(all(test, unix))]
#[derive(Clone, Copy, Debug)]
pub(in crate::replicated_decoder) struct ScalarWriteDebitObservation {
    pub work: u64,
    pub before: (u64, u64, bool),
    pub after: (u64, u64, bool),
    pub debit: Result<(), original_source::Error>,
    pub write: Option<(usize, Result<(), pllm_core::public_file::PublicWriteError>)>,
}

#[cfg(all(test, unix))]
thread_local! {
    static SCALAR_WRITE_DEBIT: std::cell::Cell<Option<ScalarWriteDebitObservation>> = const { std::cell::Cell::new(None) };
}

#[cfg(all(test, unix))]
pub(in crate::replicated_decoder) fn take_scalar_write_debit() -> Option<ScalarWriteDebitObservation> {
    SCALAR_WRITE_DEBIT.with(|slot| slot.take())
}

#[cfg(all(test, unix))]
impl CollectedReplayScalarDebit<'_> {
    pub(in crate::replicated_decoder) fn prepay(&self, encoded_len: usize) -> Result<(), original_source::Error> {
        use pllm_core::public_file::public_write_logical_quote_v1;
        assert_eq!(encoded_len, 32_768);
        let quote = public_write_logical_quote_v1(encoded_len).expect("pinned full-frame scalar write quote");
        let work = quote.helper_calls.checked_add(quote.visits)
            .and_then(|sum| sum.checked_add(quote.potential_bytes)).expect("scalar write quote total");
        let remaining = work.checked_sub(u64::from(self.one_short)).unwrap();
        let before = prefill_collected_replay_debit(self.original, self.controller, remaining);

        let debit = self.original.prepay_primitive_work(self.controller, work);
        let after = self.original.append_ledger_for_test().unwrap();
        SCALAR_WRITE_DEBIT.with(|slot| {
            assert!(slot.replace(Some(ScalarWriteDebitObservation {
                work, before, after, debit, write: None,
            })).is_none());
        });
        debit
    }

    pub(in crate::replicated_decoder) fn observe_write(
        &self, bytes: usize, result: Result<(), pllm_core::public_file::PublicWriteError>,
    ) {
        SCALAR_WRITE_DEBIT.with(|slot| {
            let mut trace = slot.get().expect("debit before scalar write");
            assert_eq!(trace.debit, Ok(()));
            assert!(trace.write.replace((bytes, result)).is_none());
            slot.set(Some(trace));
        });
    }
}

// Reuse the guarded replay's original/controller loans and fixture prefill.
// This is a separate exact-piece test policy, never a scalar/write-view quote.
#[cfg(all(test, target_os = "macos"))]
#[derive(Debug)]
pub(in crate::replicated_decoder) struct ExactPieceDebitObservation {
    pub proposal: pllm_core::public_file::IoAttempt,
    pub before: (u64, u64, bool),
    pub after: (u64, u64, bool),
    pub debit: Result<(), original_source::Error>,
    pub write: Result<(), pllm_core::public_file::FacadeError<original_source::Error>>,
}

#[cfg(all(test, target_os = "macos"))]
thread_local! {
    static EXACT_PIECE_DEBIT: std::cell::RefCell<Option<ExactPieceDebitObservation>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(all(test, target_os = "macos"))]
pub(in crate::replicated_decoder) fn take_exact_piece_debit() -> Option<ExactPieceDebitObservation> {
    EXACT_PIECE_DEBIT.with(|slot| slot.take())
}

#[cfg(all(test, target_os = "macos"))]
impl CollectedReplayScalarDebit<'_> {
    pub(in crate::replicated_decoder) fn write_exact_piece(
        self, writer: &mut pllm_core::public_file::PublicByteFileWriter, encoded: &[u8],
    ) -> Result<(), String> {
        use pllm_core::public_file::IoAttempt;
        assert_eq!(encoded.len(), 32_768);
        let mut observation = None;
        let write = writer.write_exact_piece_authorized_for_tests(encoded, &mut |proposal| {
            assert!(observation.is_none(), "one proposal, no retry");
            assert_eq!(proposal, IoAttempt::Write { bytes: 32_768, logical_offset: 32_768 });
            let IoAttempt::Write { bytes, .. } = proposal else { unreachable!() };
            let work = u64::try_from(bytes).unwrap().checked_add(1).unwrap();
            let before = prefill_collected_replay_debit(
                self.original, self.controller, work - u64::from(self.one_short),
            );
            let debit = self.original.prepay_primitive_work(self.controller, work);
            let after = self.original.append_ledger_for_test().unwrap();
            observation = Some((proposal, before, after, debit));
            debit
        });
        let (proposal, before, after, debit) = observation.expect("actual Core proposal");
        let success = write.is_ok();
        EXACT_PIECE_DEBIT.with(|slot| {
            assert!(slot.replace(Some(ExactPieceDebitObservation {
                proposal, before, after, debit, write,
            })).is_none());
        });
        // Preserve the typed result above before the existing importer mapping.
        if success { Ok(()) } else { Err(String::new()) }
    }
}

#[cfg(all(test, unix))]
fn prefill_collected_replay_debit(
    original: &OriginalSourcePlan, controller: &OwnedExternalCharge, remaining: u64,
) -> (u64, u64, bool) {
    let (used, limit, burned) = original.append_ledger_for_test().unwrap();
    assert!(!burned);
    let prefill = limit.checked_sub(remaining).unwrap().checked_sub(used).unwrap();
    // Out-of-band fixture setup on the same real ledger; no limit change.
    original.prepay_compiler_metadata(controller, prefill).unwrap();
    let before = original.append_ledger_for_test().unwrap();
    assert_eq!(before, (limit - remaining, limit, false));
    before
}

#[cfg(all(test, unix))]
#[derive(Clone, Copy, Debug)]
pub(in crate::replicated_decoder) enum CollectedRawReadCredit {
    Exact,
    FirstShort,
    SecondShort,
}

#[cfg(all(test, unix))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) enum CollectedRawReadAuthorization {
    Proposal,
    AttemptLimit,
    Debit(original_source::Error),
}

#[cfg(all(test, unix))]
#[derive(Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) enum CollectedRawReadEvent {
    Debit {
        offset: u64,
        bytes: usize,
        work: u64,
        before: (u64, u64, bool),
        after: (u64, u64, bool),
        result: Result<(), original_source::Error>,
    },
    RequestComplete { offset: u64, bytes: usize },
}

#[cfg(all(test, unix))]
pub(in crate::replicated_decoder) struct CollectedRawReadOutcome<
    E = pllm_core::public_file::FacadeError<CollectedRawReadAuthorization>,
> {
    pub initial: (u64, u64, bool),
    pub final_ledger: (u64, u64, bool),
    pub result: Result<(), E>,
}

#[cfg(all(test, unix))]
pub(in crate::replicated_decoder) struct CollectedRawReadDebit<'a> {
    original: &'a OriginalSourcePlan,
    controller: &'a OwnedExternalCharge,
    remaining: u64,
    started: bool,
}

#[cfg(all(test, unix))]
fn collected_raw_read_work(bytes: usize) -> Option<u64> {
    u64::try_from(bytes).ok()?.checked_add(1)
}

#[cfg(all(test, unix))]
impl CollectedRawReadDebit<'_> {
    // Called only after the reader accepts a Core read proposal. Fixture prefill
    // sets available credit, not the limit; the real debit validates the controller.
    pub(in crate::replicated_decoder) fn pay(
        &mut self, offset: u64, bytes: usize, observe: impl FnOnce(CollectedRawReadEvent),
    ) -> Result<(), CollectedRawReadAuthorization> {
        use CollectedRawReadAuthorization::{Debit, Proposal};
        let work = collected_raw_read_work(bytes).ok_or(Proposal)?;
        let before = if !self.started {
            self.started = true;
            prefill_collected_replay_debit(self.original, self.controller, self.remaining)
        } else {
            self.original.append_ledger_for_test().unwrap()
        };
        let result = self.original.prepay_primitive_work(self.controller, work);
        let after = self.original.append_ledger_for_test().unwrap();
        observe(CollectedRawReadEvent::Debit { offset, bytes, work, before, after, result });
        result.map_err(Debit)
    }
}

#[cfg(test)]
struct CollectedReplayGuard<'a> {
    // Armed while the real Pending stays in the original import slot.
    import: Option<&'a mut SourceRequestImport>,
    collection_root: &'a Budget,
}

#[cfg(test)]
impl Drop for CollectedReplayGuard<'_> {
    fn drop(&mut self) {
        if let Some(import) = self.import.as_deref_mut() {
            let mut trace = COLLECTED_REPLAY_RETIREMENT.try_with(|slot| slot.get()).ok().flatten();
            if let Some(pending) = import.0.as_mut() {
                if let Some(trace) = &mut trace {
                    trace.before_child = Some(CollectedReplayHold::capture(pending));
                }
                pending.retire_candidate();
                if let Some(trace) = &mut trace {
                    trace.after_child = Some(CollectedReplayHold::capture(pending));
                }
            }
            drop(import.0.take());
            if let Some(mut trace) = trace {
                trace.after_outer = Some((import.0.is_none(), self.collection_root.used_bytes(),
                    PublicSourceImport::key_terminals_for_tests()));
                trace.retirements = trace.retirements.saturating_add(1);
                let _ = COLLECTED_REPLAY_RETIREMENT.try_with(|slot| slot.set(Some(trace)));
            }
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(in crate::replicated_decoder) struct CollectedReplayHold {
    pub outer: usize,
    pub directory: Option<usize>,
    pub root: usize,
    pub imports: (usize, usize, usize, bool),
    pub entry: Option<(usize, usize, usize, bool)>,
    pub child_empty: bool,
    #[cfg(unix)]
    pub child_custody: Option<(usize, usize, bool, usize)>, // cursor, offset, current writer, published files
    pub remaining: Option<usize>,
    pub publications: usize,
    pub terminals: (usize, usize),
    pub used: usize,
}

#[cfg(test)]
impl CollectedReplayHold {
    fn capture(pending: &Pending) -> Self {
        let root = pending.root.budget();
        let charge = |guard: &OwnedExternalCharge| {
            (guard as *const _ as usize, guard.payload_bytes(), guard.charged_bytes(), guard.is_for(root))
        };
        Self {
            outer: pending as *const _ as usize,
            directory: pending.directory.as_ref().map(|dir| Arc::as_ptr(dir) as usize),
            root: root as *const _ as usize,
            imports: charge(&pending.imports),
            entry: pending.importer.entry_charge_for_tests().map(charge),
            child_empty: pending.importer.is_empty_for_tests(),
            #[cfg(unix)]
            child_custody: pending.importer.installed_child_custody_for_tests(),
            remaining: pending.importer.key_sponsor_remaining_for_tests(),
            publications: PublicSourceImport::key_file_publications_for_tests(),
            terminals: PublicSourceImport::key_terminals_for_tests(),
            used: root.used_bytes(),
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(in crate::replicated_decoder) struct CollectedReplayRetirement {
    pub at_fault: CollectedReplayHold,
    pub before_child: Option<CollectedReplayHold>,
    pub after_child: Option<CollectedReplayHold>,
    pub after_outer: Option<(bool, usize, (usize, usize))>,
    pub retirements: u8,
}

#[cfg(test)]
thread_local! {
    // One fault and its retirement boundaries, independent of per-frame probes.
    static COLLECTED_REPLAY_RETIREMENT: std::cell::Cell<Option<CollectedReplayRetirement>> = const { std::cell::Cell::new(None) };
    static I64LE_REFUSAL: std::cell::RefCell<Option<(String,
        crate::replicated_decoder::public_source::InstalledChildCheckpoint)>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(in crate::replicated_decoder) fn take_i64le_refusal() -> Option<(String,
    crate::replicated_decoder::public_source::InstalledChildCheckpoint)> {
    I64LE_REFUSAL.with(|slot| slot.take())
}

#[cfg(test)]
pub(in crate::replicated_decoder) fn take_collected_replay_retirement() -> Option<CollectedReplayRetirement> {
    COLLECTED_REPLAY_RETIREMENT.with(|slot| slot.take())
}

#[cfg(test)]
pub(in crate::replicated_decoder) struct CollectedReplay<'a> {
    import: &'a mut SourceRequestImport,
}

#[cfg(test)]
pub(in crate::replicated_decoder) struct CollectedReplayCheckpoint {
    pub outer: usize,
    pub root: usize,
    pub imports: (usize, usize, usize),
    pub directory: usize,
    pub child: crate::replicated_decoder::public_source::InstalledChildCheckpoint,
}

// Scoped scalar evidence only. No retained Budget, directory, file or charge.
#[cfg(all(test, unix))]
pub(in crate::replicated_decoder) mod i64le_eof_observation {
    use super::*;
    struct TraceScope {
        sequence: usize,
        parents: [Option<TestParentHold>; 64],
        children: [Option<TestChildHold>; 64],
    }
    impl TraceScope {
        fn replace() -> Self {
            Self {
                sequence: TEST_HOLD_SEQUENCE.with(|slot| slot.replace(0)),
                parents: TEST_PARENT_HOLDS.with(|slot| slot.replace([None; 64])),
                children: TEST_CHILD_HOLDS.with(|slot| slot.replace([None; 64])),
            }
        }
    }
    impl Drop for TraceScope {
        fn drop(&mut self) {
            TEST_HOLD_SEQUENCE.with(|slot| slot.set(self.sequence));
            TEST_PARENT_HOLDS.with(|slot| slot.set(self.parents));
            TEST_CHILD_HOLDS.with(|slot| slot.set(self.children));
        }
    }
    #[derive(Default)]
    struct Observation {
        root: usize, directory: usize, payload: usize, charged: usize,
        entry_payload: usize, entry_charged: usize,
        before: Option<TestParentHold>, files: Option<(usize, (usize, usize))>,
        after: Option<TestParentHold>,
        traces: Option<TraceScope>,
    }
    thread_local! {
        static RECORD: std::cell::RefCell<Option<Observation>> = const { std::cell::RefCell::new(None) };
    }
    fn install(mut observation: Observation) {
        RECORD.with(|slot| {
            let mut record = slot.borrow_mut();
            // Refuse nesting before replacing any trace or the active record.
            assert!(record.is_none(), "EOF observation already armed");
            observation.traces = Some(TraceScope::replace());
            *record = Some(observation);
        });
    }
    pub(in crate::replicated_decoder) fn arm(replay: &CollectedReplay<'_>) -> Result<(), Error> {
        let p = replay.pending()?;
        let entry = p.importer.entry_charge_for_tests().ok_or(Error::Binding)?;
        assert!(entry.is_for(p.root.budget()));
        let directory = p.directory.as_deref().ok_or(Error::Binding)? as *const _ as usize;
        install(Observation {
            root: p.root.budget() as *const _ as usize,
            directory,
            payload: p.imports.payload_bytes(), charged: p.imports.charged_bytes(),
            entry_payload: entry.payload_bytes(), entry_charged: entry.charged_bytes(),
            ..Observation::default()
        });
        Ok(())
    }
    pub(in crate::replicated_decoder) fn clear() {
        RECORD.with(|slot| { slot.take(); });
    }
    pub(in crate::replicated_decoder) fn files_dropped() {
        RECORD.with(|slot| {
            if let Some(r) = slot.borrow_mut().as_mut() {
                assert!(r.files.replace((next_test_hold_sequence(),
                    PublicSourceImport::key_terminals_for_tests())).is_none());
            }
        });
    }
    fn check_cover(r: &Observation, imports: &OwnedExternalCharge, root: &OwnedBudget,
        directory: Option<&snapshot_directory::OwnedSnapshotDirectory>) {
        assert_eq!(root.budget() as *const _ as usize, r.root);
        assert_eq!(directory.unwrap() as *const _ as usize, r.directory);
        assert!(imports.is_for(root.budget()));
        assert_eq!((imports.payload_bytes(), imports.charged_bytes()), (r.payload, r.charged));
    }
    pub(super) fn before_finish(importer: &PublicSourceImport, imports: &OwnedExternalCharge,
        root: &OwnedBudget, directory: Option<&snapshot_directory::OwnedSnapshotDirectory>) {
        RECORD.with(|slot| {
            if let Some(r) = slot.borrow_mut().as_mut() {
                check_cover(r, imports, root, directory);
                importer.check_installed_replay_directory(directory.unwrap()).unwrap();
                importer.installed_replay_complete().unwrap();
                let entry = importer.entry_charge_for_tests().unwrap();
                assert!(entry.is_for(root.budget()));
                assert_eq!((entry.payload_bytes(), entry.charged_bytes()),
                    (r.entry_payload, r.entry_charged));
                assert_eq!(importer.installed_child_custody_for_tests(), Some((15, 0, false, 12)));
                assert!(r.before.replace(observe_parent_hold_for_tests(
                    TestHoldPhase::ExpandedBeforeFinish, imports, root, false)).is_none());
            }
        });
    }
    pub(super) fn after_finish(result: &Result<PublicSource, String>, imports: &OwnedExternalCharge,
        root: &OwnedBudget, directory: Option<&snapshot_directory::OwnedSnapshotDirectory>) {
        RECORD.with(|slot| {
            if let Some(r) = slot.borrow_mut().as_mut() {
                // Inspect the real result by reference, before Binding mapping.
                assert_eq!(result.as_ref().err().map(String::as_str),
                    Some("digest-only i64LE prototype stops before graph/share handoff"));
                check_cover(r, imports, root, directory);
                assert!(r.after.replace(observe_parent_hold_for_tests(
                    TestHoldPhase::ExpandedFinishRefusal, imports, root, true)).is_none());
            }
        });
    }
    pub(in crate::replicated_decoder) fn check() {
        RECORD.with(|slot| {
            let slot = slot.borrow();
            let r = slot.as_ref().expect("EOF observation armed");
            let before = r.before.expect("actual consuming finish entered");
            let (files_sequence, terminals) = r.files.expect("actual child files dropped");
            let after = r.after.expect("actual finish Err observed before mapping");
            assert!(before.sequence < files_sequence && files_sequence < after.sequence);
            assert_eq!(terminals, before.terminals, "files precede child sponsor retirement");
            assert_eq!(after.terminals, (terminals.0 + 1, terminals.1 + 1));
            assert_eq!(before.used.checked_sub(after.used), Some(r.entry_charged));
            let records = TEST_PARENT_HOLDS.with(|slot| slot.get());
            let at = |phase| records.iter().flatten().find(|h| h.phase == phase).copied().unwrap();
            let mut previous = 0;
            for (index, phase) in [TestHoldPhase::AdapterBeforeEmpty, TestHoldPhase::AdapterAfterEmpty,
                TestHoldPhase::CompactBeforeEmpty, TestHoldPhase::CompactAfterEmpty,
                TestHoldPhase::ExpandedBeforeFinish, TestHoldPhase::ExpandedFinishRefusal,
                TestHoldPhase::StageBeforeRetire, TestHoldPhase::StageAfterRetire].into_iter().enumerate() {
                let h = at(phase);
                assert_eq!(h.budget_address, r.root);
                assert!(h.same_budget);
                assert_eq!((h.payload, h.charged), (r.payload, r.charged));
                if index != 0 { assert!(previous < h.sequence); }
                previous = h.sequence;
                // ImportStage moves its charge: deliberately no address equality.
            }
            assert!(at(TestHoldPhase::StageBeforeRetire).importer_empty);
            assert!(at(TestHoldPhase::StageAfterRetire).importer_empty);
            for (start, end) in [
                (TestHoldPhase::AdapterBeforeEmpty, TestHoldPhase::AdapterAfterEmpty),
                (TestHoldPhase::CompactBeforeEmpty, TestHoldPhase::CompactAfterEmpty),
            ] {
                let (a, b) = (at(start), at(end));
                assert_eq!(b.empty_guard_drops, a.empty_guard_drops + 1);
                assert_eq!(a.used, b.used);
                assert_eq!(a.terminals, b.terminals);
                assert!(!a.importer_empty && !b.importer_empty);
            }
        });
    }

    #[test]
    fn i64le_eof_trace_scope_restores_normal_and_unwind_without_resetting_other_hooks() {
        use std::panic::{catch_unwind, AssertUnwindSafe};
        struct ClearOnDrop;
        impl Drop for ClearOnDrop {
            fn drop(&mut self) { clear(); }
        }
        struct RestoreFlag(bool);
        impl Drop for RestoreFlag {
            fn drop(&mut self) { TEST_EXPANDED_FINISH_UNWIND.with(|slot| slot.set(self.0)); }
        }
        assert!(RECORD.with(|slot| slot.borrow().is_none()));
        let _restore_traces = TraceScope::replace();
        // Seed the unrelated hook to prove the observation never resets it.
        let _restore_flag = RestoreFlag(TEST_EXPANDED_FINISH_UNWIND.with(|slot| slot.replace(true)));
        let parent = TestParentHold {
            phase: TestHoldPhase::Baseline, guard_address: 11, budget_address: 12,
            same_budget: true, payload: 13, charged: 14, used: 15,
            importer_empty: false, sequence: 16, empty_guard_drops: 17, terminals: (18, 19),
        };
        let child = TestChildHold {
            phase: TestHoldPhase::Baseline, budget_address: 21, payload: Some(22),
            charged: Some(23), same_budget: Some(true), used: 24, sequence: 25,
        };
        for unwind in [false, true] {
            TEST_HOLD_SEQUENCE.with(|slot| slot.set(91));
            TEST_PARENT_HOLDS.with(|slot| slot.set([Some(parent); 64]));
            TEST_CHILD_HOLDS.with(|slot| slot.set([Some(child); 64]));
            let result = catch_unwind(AssertUnwindSafe(|| {
                install(Observation::default());
                let _scope = ClearOnDrop;
                assert_eq!(TEST_HOLD_SEQUENCE.with(|slot| slot.get()), 0);
                assert!(TEST_PARENT_HOLDS.with(|slot| slot.get()).iter().all(Option::is_none));
                assert!(TEST_CHILD_HOLDS.with(|slot| slot.get()).iter().all(Option::is_none));
                TEST_HOLD_SEQUENCE.with(|slot| slot.set(7));
                TEST_PARENT_HOLDS.with(|slot| slot.set([Some(TestParentHold {
                    sequence: 71, used: 72, ..parent
                }); 64]));
                TEST_CHILD_HOLDS.with(|slot| slot.set([Some(TestChildHold {
                    sequence: 81, used: 82, payload: None, ..child
                }); 64]));
                assert!(catch_unwind(AssertUnwindSafe(|| install(Observation {
                    root: 999, ..Observation::default()
                }))).is_err());
                // Failed nesting preserves both the record and active traces.
                assert_eq!(RECORD.with(|slot| slot.borrow().as_ref().unwrap().root), 0);
                assert_eq!(TEST_HOLD_SEQUENCE.with(|slot| slot.get()), 7);
                assert!(TEST_PARENT_HOLDS.with(|slot| slot.get()).iter()
                    .all(|r| r.is_some_and(|h| h.sequence == 71 && h.used == 72)));
                assert!(TEST_CHILD_HOLDS.with(|slot| slot.get()).iter()
                    .all(|r| r.is_some_and(|h| h.sequence == 81 && h.used == 82 && h.payload.is_none())));
                assert!(TEST_EXPANDED_FINISH_UNWIND.with(|slot| slot.get()));
                if unwind { panic!("EOF trace restoration fixture"); }
            }));
            assert_eq!(result.is_err(), unwind);
            assert!(RECORD.with(|slot| slot.borrow().is_none()));
            assert_eq!(TEST_HOLD_SEQUENCE.with(|slot| slot.get()), 91);
            assert!(TEST_PARENT_HOLDS.with(|slot| slot.get()).iter().all(Option::is_some));
            assert!(TEST_CHILD_HOLDS.with(|slot| slot.get()).iter().all(Option::is_some));
            for h in TEST_PARENT_HOLDS.with(|slot| slot.get()).into_iter().flatten() {
                assert_eq!((h.phase, h.guard_address, h.budget_address, h.same_budget,
                    h.payload, h.charged, h.used, h.importer_empty, h.sequence,
                    h.empty_guard_drops, h.terminals),
                    (parent.phase, parent.guard_address, parent.budget_address, parent.same_budget,
                    parent.payload, parent.charged, parent.used, parent.importer_empty, parent.sequence,
                    parent.empty_guard_drops, parent.terminals));
            }
            for h in TEST_CHILD_HOLDS.with(|slot| slot.get()).into_iter().flatten() {
                assert_eq!((h.phase, h.budget_address, h.payload, h.charged, h.same_budget, h.used, h.sequence),
                    (child.phase, child.budget_address, child.payload, child.charged,
                    child.same_budget, child.used, child.sequence));
            }
            assert!(TEST_EXPANDED_FINISH_UNWIND.with(|slot| slot.get()));
        }
    }
}

#[cfg(test)]
impl CollectedReplay<'_> {
    fn pending(&self) -> Result<&Pending, Error> {
        self.import.0.as_ref().ok_or(Error::Retired)
    }

    #[cfg(target_os = "macos")]
    pub(in crate::replicated_decoder) fn adopt_scanner_receipt(
        self, receipt: super::super::source::ScannerReceipt<'_>,
    ) -> Result<Self, Error> {
        let pending = self.import.0.as_mut().ok_or(Error::Retired)?;
        let root = pending.root.budget();
        let directory = pending.directory.as_deref().ok_or(Error::Binding)?;
        if !receipt.belongs_to(root, directory) {
            return Err(Error::Binding);
        }
        let manifest = pending.manifest.payload();
        let key = receipt.key();
        let tensor = manifest.tensors.get(key).ok_or(Error::Binding)?;
        if let Some(values) = &tensor.public_q18 {
            // This experiment separately funds the inline comparison and SHA
            // over the manifest values; the installed route does not use it.
            let work = u64::try_from(values.len()).ok()
                .and_then(|len| len.checked_mul(4096))
                .and_then(|work| work.checked_add(4096))
                .ok_or(Error::Bounds)?;
            pending.original.prepay_primitive_work(&pending.controller, work)
                .map_err(|_| Error::Bounds)?;
        }
        pending.importer.check_scanner_receipt(
            &receipt, tensor, manifest.norms.get(key),
        )?;
        receipt.verify_raw(&pending.original, &pending.controller)?;
        pending.importer.adopt_scanner_file(
            AuthenticatedScannerReceipt(()),
            receipt.into_encoded(),
        )?;
        Ok(self)
    }

    #[cfg(unix)]
    pub(in crate::replicated_decoder) fn with_raw_read_debit_for_tests<E>(
        &self, credit: CollectedRawReadCredit,
        read: impl FnOnce(&mut CollectedRawReadDebit<'_>) -> Result<(), E>,
    ) -> Result<CollectedRawReadOutcome<E>, Error> {
        let Pending { original, controller, .. } = self.pending()?;
        let initial = original.append_ledger_for_test().unwrap();
        let half_work = collected_raw_read_work(8_192).unwrap();
        let remaining = match credit {
            CollectedRawReadCredit::Exact => 2 * half_work,
            CollectedRawReadCredit::FirstShort => half_work - 1,
            CollectedRawReadCredit::SecondShort => 2 * half_work - 1,
        };
        let result = read(&mut CollectedRawReadDebit { original, controller, remaining, started: false });
        let final_ledger = original.append_ledger_for_test().unwrap();
        Ok(CollectedRawReadOutcome { initial, final_ledger, result })
    }

    #[cfg(unix)]
    pub(in crate::replicated_decoder) fn read_raw_debit_for_tests(
        &self, raw: &pllm_core::public_file::PublicByteFile, offset: u64, frame: &mut [u8],
        credit: CollectedRawReadCredit, mut observe: impl FnMut(CollectedRawReadEvent),
    ) -> Result<CollectedRawReadOutcome, Error> {
        use pllm_core::public_file::{FacadeError, IoAttempt};
        use CollectedRawReadAuthorization::{AttemptLimit, Proposal};

        self.with_raw_read_debit_for_tests(credit, |debit| {
            const HALF: usize = 8_192;
            let mut proposals = 0;
            if frame.len() != 2 * HALF {
                return Err(FacadeError::Bounds);
            }
            let second = offset.checked_add(HALF as u64).ok_or(FacadeError::Bounds)?;
            let end = second.checked_add(HALF as u64).ok_or(FacadeError::Bounds)?;
            // Two adjacent caller requests, not an injected short read.
            for (dst, (start, end)) in frame.chunks_exact_mut(HALF).zip([(offset, second), (second, end)]) {
                raw.read_authorized(start, dst, &mut |attempt| {
                    let IoAttempt::Read { bytes, offset } = attempt else { return Err(Proposal) };
                    let count = u64::try_from(bytes).map_err(|_| Proposal)?;
                    if bytes == 0 || offset < start || offset.checked_add(count) != Some(end) {
                        return Err(Proposal);
                    }
                    if proposals == 2 {
                        return Err(AttemptLimit);
                    }
                    proposals += 1;
                    debit.pay(offset, bytes, &mut observe)
                })?;
                observe(CollectedRawReadEvent::RequestComplete { offset: start, bytes: dst.len() });
            }
            Ok(())
        })
    }

    pub(in crate::replicated_decoder) fn append(
        self, key: &str, offset: usize, bytes: &[u8], rows: CollectedReplayRows,
        observe: impl FnOnce(crate::replicated_decoder::public_source::InstalledRowPath),
    ) -> Result<Self, Error> {
        test_policy_factory_trap();
        let pending = self.import.0.as_mut().ok_or(Error::Retired)?;
        #[cfg(unix)]
        let scalar_debit = match rows {
            CollectedReplayRows::FixedTryProofScalarWriteDebit { target, one_short }
                if key == target && offset == 4096 =>
            {
                Some(CollectedReplayScalarDebit {
                    original: &pending.original, controller: &pending.controller, one_short,
                })
            }
            #[cfg(target_os = "macos")]
            CollectedReplayRows::FixedTryProofI64LeExactPieceDebit { target, one_short }
                if key == target && offset == 4096 =>
            {
                Some(CollectedReplayScalarDebit {
                    original: &pending.original, controller: &pending.controller, one_short,
                })
            }
            _ => None,
        };
        let result = pending.importer.append_installed_for_replay(
            CollectedReplayFrame(()), key, offset, bytes, rows, observe,
            #[cfg(unix)]
            scalar_debit,
        );
        if matches!(rows, CollectedReplayRows::FixedTryProofI64Le) {
            if let Err(error) = &result {
                let checkpoint = pending.importer.installed_child_checkpoint(key)?;
                I64LE_REFUSAL.with(|slot| {
                    *slot.borrow_mut() = Some((error.clone(), checkpoint));
                });
            }
        }
        result.map_err(|_| Error::Binding)?;
        Ok(self)
    }

    pub(in crate::replicated_decoder) fn checkpoint(&self, key: &str) -> Result<CollectedReplayCheckpoint, Error> {
        let pending = self.pending()?;
        let directory = pending.directory.as_ref().ok_or(Error::Binding)?;
        Ok(CollectedReplayCheckpoint {
            outer: pending as *const _ as usize,
            root: pending.root.budget() as *const _ as usize,
            imports: (&pending.imports as *const _ as usize, pending.imports.payload_bytes(), pending.imports.charged_bytes()),
            directory: Arc::as_ptr(directory) as usize,
            child: pending.importer.installed_child_checkpoint(key)?,
        })
    }

    pub(in crate::replicated_decoder) fn installed_i64le_file(
        &self, key: &str,
    ) -> Option<&pllm_core::public_file::PublicByteFile> {
        self.import.0.as_ref()?.importer.installed_i64le_file(key)
    }

    #[cfg(unix)]
    pub(in crate::replicated_decoder) fn installed_published_file(
        &self, key: &str,
    ) -> Option<&pllm_core::public_file::PublicFile> {
        self.import.0.as_ref()?.importer.installed_published_file(key)
    }

    pub(in crate::replicated_decoder) fn after_real_import_append(
        self, backing: pllm_core::public_file::FileBacking, snapshot_heap: (usize, usize, usize),
    ) -> Result<Self, Error> {
        ingress::handoff_tests::after_real_import_append(self.import, backing, snapshot_heap)?;
        Ok(self)
    }

    pub(in crate::replicated_decoder) fn arm_retirement_observation(&self) -> Result<(), Error> {
        let at_fault = CollectedReplayHold::capture(self.pending()?);
        COLLECTED_REPLAY_RETIREMENT.with(|slot| {
            assert!(slot.get().is_none());
            slot.set(Some(CollectedReplayRetirement {
                at_fault, before_child: None, after_child: None, after_outer: None, retirements: 0,
            }));
        });
        Ok(())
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

// Manifest DTO bound from the SAME admitted immutable C9 tree. Price a
// complete typed tree node per JSON span (including staging/overwrite),
// plus all decoded text. This is deliberately conservative, no MAX-cap
// credit or unbounded serde parse. Borrowed Value deserialization only.
fn manifest_dto_bytes(counts: crate::plan_input::SourceCounts) -> Result<usize, Error> {
    let node = source_registry::tree_entry_bytes::<(String, SourceTensor)>()?
        .max(source_registry::tree_entry_bytes::<(String, BlockNorms)>()?);
    counts
        .spans
        .checked_mul(node)
        .and_then(|n| n.checked_add(counts.decoded_string_bytes))
        .and_then(|n| n.checked_add(size_of::<Manifest>()))
        .ok_or(Error::Bounds)
}

fn build_wire_manifest(
    root: &OwnedBudget,
    imported: &json::ImportedValue,
    bounded_public: bool,
    prepay: impl FnOnce(&OwnedExternalCharge) -> Result<(), Error>,
) -> Result<OwnedCharged<Manifest>, Error> {
    use super::source::manifest_dto;

    let (_controls, dto_bytes) = if bounded_public {
        if !std::ptr::eq(imported.budget(), root.budget()) {
            return Err(Error::Binding);
        }
        let controls = root.charge_external(manifest_dto::controls(imported)?)
            .map_err(prefix_bounds_error)?;
        (Some(controls), manifest_dto::backing(imported)?)
    } else {
        (None, manifest_dto_bytes(imported.counts())?)
    };
    #[cfg(test)]
    let used_before_dto = root.budget().used_bytes();
    let dto_guard = root.charge_external(dto_bytes);
    #[cfg(test)]
    worker_intake_observation::record_dto_reservation(
        dto_bytes, used_before_dto, dto_guard.as_ref().map(|_| ()).map_err(|err| *err),
    );
    let dto_guard = dto_guard.map_err(prefix_bounds_error)?;
    if bounded_public {
        // Check the entire owner fits before the work debit. try_build claims
        // the inline increment before invoking serde on the same root.
        root.budget().admit_peak(add(root.budget().used_bytes(), manifest_dto::INLINE_BYTES)?)
            .map_err(prefix_bounds_error)?;
    }
    prepay(&dto_guard)?;
    dto_guard.try_build(|budget| {
        budget.admit_peak(budget.used_bytes())?;
        if bounded_public {
            Manifest::deserialize(super::source::borrowed_manifest_value(imported.value()))
                .map_err(|_| NativeError::Resource)
        } else {
            Manifest::deserialize(imported.value()).map_err(|_| NativeError::Resource)
        }
    }).map_err(|_| Error::Binding)
}

#[test]
fn bounded_public_manifest_dto_exact_fit_and_late_refusal() {
    use super::source::manifest_dto;
    use pllm_garble::shared_allocation::ExternalCharge;
    use serde_json::json;
    use std::cell::Cell;

    let object = json!({
        "schema": "pllm.replicated-decoder.manifest.v1",
        "weights": "public",
        "config": [123, 125],
        "rows": 4, "outputs": 2,
        "source": vec![1; 32], "composition": vec![2; 32],
        "session": vec![3; 32], "program": vec![4; 32],
        "tensors": {"γ": {
            "shape": [3], "lower": -2, "upper": 3, "public_q18": [1, -2, 3],
            "digest": vec![5; 32]
        }},
        "norms": {"weight": {
            "rows": 1, "columns": 1, "block_rows": 1,
            "blocks": [{"maximum_row_l1": 1, "maximum_column_l1": 1, "frobenius_squared": 1}]
        }}
    });
    let positional = json!([
        object["schema"], object["weights"], json!({
            "range_policy": "checked", "max_abs_activation": 128,
            "lookup": "trie", "peer_transport": "streams"
        }), object["config"], object["rows"], object["outputs"], object["source"],
        object["composition"], object["session"], object["tensors"], object["norms"],
        object["program"],
    ]);
    // Sorted after tensors and norms: both maps can own backing when the
    // unknown key triggers a closed error and drops the DTO.
    let mut late_refusal = object.clone();
    late_refusal["zzz_late_unknown"] = json!("untrusted".repeat(512));
    for (value, valid) in [(object, true), (positional, true), (late_refusal, false)] {
        let raw = serde_json::to_vec(&value).unwrap();
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let owner = json::construct_locally_metered_borrowed(&root, &raw, json_limits()).unwrap();
        let imported = owner.payload();
        let budget = root.budget();
        let floor = budget.used_bytes();
        let legacy = build_wire_manifest(&root, imported, false, |_| Ok(()));
        assert_eq!(legacy.is_ok(), valid);
        let expected = legacy.ok().map(|dto| serde_json::to_vec(dto.payload()).unwrap());
        assert_eq!(budget.used_bytes(), floor);

        let controls = manifest_dto::controls(imported).unwrap() + size_of::<OwnedExternalCharge>();
        let dto = manifest_dto::backing(imported).unwrap() + size_of::<OwnedCharged<Manifest>>();
        let total = controls + dto;
        for short in [1, 0] {
            let pressure = budget.charge_external(
                MAX_ALLOCATION_BYTES - floor - total - size_of::<ExternalCharge<'_>>() + short,
            ).unwrap();
            let before = budget.used_bytes();
            let debit = Cell::new(false);
            let result = build_wire_manifest(&root, imported, true, |guard| {
                assert!(guard.is_for(budget));
                assert_eq!(budget.used_bytes(), MAX_ALLOCATION_BYTES - manifest_dto::INLINE_BYTES);
                debit.set(true);
                Ok(())
            });
            assert_eq!(debit.get(), short == 0);
            match (short, result) {
                (1, Err(Error::Bounds)) => {}
                (0, Err(Error::Binding)) if !valid => {}
                (0, Ok(built)) if valid => {
                    assert_eq!(built.charged_bytes(), dto);
                    assert!(std::ptr::eq(built.budget(), budget));
                    assert_eq!(budget.used_bytes(), before + dto);
                    assert_eq!(serde_json::to_vec(built.payload()).unwrap(), *expected.as_ref().unwrap());
                }
                (_, result) => panic!("unexpected admission status: {:?}", result.err()),
            }
            assert_eq!(budget.used_bytes(), before);
            drop(pressure);
            assert_eq!(budget.used_bytes(), floor);
        }
    }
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

// Test-only observation and quote selection at the actual worker boundary.
#[cfg(test)]
pub(in crate::replicated_decoder) mod worker_intake_observation {
    use super::*;
    use crate::plan_input::json::exact_wide_tests::{retained_index_payload_bytes, ChargedWitness};
    use pllm_garble::shared_allocation::ExternalCharge;
    use std::cell::Cell;

    #[derive(Clone, Copy)]
    pub(in crate::replicated_decoder) enum ManifestQuoteMode {
        Production,
        Ordinary,
        FreshSmallMapOrdinaryNumeric,
        LocallyMetered,
        LocallyMeteredWorkingResize,
        LocallyMeteredSourceConstruct { raw_ptr: usize, raw_len: usize },
        LocallyMeteredBackingReservation { raw_ptr: usize, raw_len: usize },
        LocallyMeteredCombinedReservation { raw_ptr: usize, raw_len: usize },
        LocallyMeteredReplay { raw_ptr: usize, raw_len: usize, storage_short: bool },
    }

    #[derive(Clone, Copy)]
    pub(super) enum PostSourceStop {
        OrdinaryDtoRefusal,
        BackingReservation,
        CombinedReservation,
        Replay { storage_short: bool },
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub(in crate::replicated_decoder) struct Trace {
        pub json_imports: usize,
        pub manifest: Option<ManifestCall>,
        pub dto_reservation: Option<(usize, usize, Result<(), NativeError>)>,
        pub dto_built: Option<(usize, usize, usize, usize)>,
        pub pending_source_check: Option<bool>,
    }

    #[derive(Clone, Copy, Debug)]
    pub(in crate::replicated_decoder) struct ManifestCall {
        pub bootstrap_bytes: usize,
        pub controller_bytes: usize,
        pub server_controller_bytes: usize,
        pub server_document_bytes: usize,
        pub server_owners_match: bool,
        pub used_before: usize,
        pub used_after: Option<usize>,
        pub quote_error: Option<json::Error>,
        pub local_error: Option<json::Error>,
        pub local: Option<LocalManifest>,
        pub used_at_config_byte_mismatch: Option<usize>,
        pub used_after_config_byte_mismatch: Option<usize>,
        pub config: Option<ConfigImport>,
        pub policy_admitted: Option<bool>,
        pub source_quote_admitted: Option<bool>,
        pub source_quote_error: Option<original_source::Error>,
        pub stopped_before_factory: bool,
        pub working_resize: Option<original_source::SourceWorkingResizeWitness>,
        pub source_construct: Option<SourceConstruct>,
    }

    #[derive(Clone, Copy, Debug)]
    pub(in crate::replicated_decoder) struct SourceConstruct {
        pub source_result: Result<(), original_source::Error>,
        pub used_before: usize,
        pub used_after_construct: usize,
        pub dto_reservation_refusal: Option<DtoReservationRefusal>,
        pub backing_reservation: Option<BackingReservation>,
        pub combined_reservation: Option<CombinedReservation>,
        pub replay: Option<ReplayRetirement>,
        pub used_after_source_retired: usize,
        pub used_after_manifest_retired: usize,
        pub used_after_worker_owners_retired: usize,
    }

    #[derive(Clone, Copy, Debug)]
    pub(in crate::replicated_decoder) struct DtoReservationRefusal {
        pub payload_bytes: usize,
        pub native_error: NativeError,
        pub used_before_reserve: usize,
        pub used_after_refusal: usize,
        pub live_owners_match: bool,
        pub ledger_before: (u64, u64, bool),
        pub ledger_after: (u64, u64, bool),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::replicated_decoder) struct BackingQuote {
        pub counts: crate::plan_input::SourceCounts,
        pub tensors: usize,
        pub norms: usize,
        pub backing_bytes: usize,
        pub owner_inline_bytes: usize,
        pub external_guard_bytes: usize,
    }

    #[derive(Clone, Copy, Debug)]
    pub(in crate::replicated_decoder) struct BackingReservation {
        pub quote: BackingQuote,
        pub exact_charged_bytes: usize,
        pub used_before: usize,
        pub used_after: usize,
        pub work_before: (u64, u64, bool),
        pub peak_before_pressure: usize,
        pub peak_after_pressure: usize,
    }

    #[derive(Clone, Copy, Debug)]
    pub(in crate::replicated_decoder) struct CombinedReservation {
        pub quote: BackingQuote,
        pub replay_payload: usize,
        pub index_payload: usize,
        pub escaped_payload: usize,
        pub borrowed_guard_bytes: usize,
        pub combined_charged_bytes: usize,
        pub used_before: usize,
        pub used_at_combined: usize,
        pub used_after: usize,
        pub work_before: (u64, u64, bool),
        pub peak_before_reservation: usize,
        pub peak_before_pressure: usize,
        pub peak_after_pressure: usize,
    }

    #[derive(Clone, Copy, Debug)]
    pub(in crate::replicated_decoder) struct ReplayRetirement {
        pub payload_bytes: usize,
        pub replay_work: u64,
        pub result: Result<(), json::Error>,
        pub ledger_before: (u64, u64, bool),
        pub ledger_live: (u64, u64, bool),
        pub ledger_final: (u64, u64, bool),
    }

    #[derive(Clone, Copy, Debug)]
    pub(in crate::replicated_decoder) struct ConfigImport {
        pub used_bytes: usize,
        pub raw_bytes: usize,
        pub working_bytes: usize,
        pub owners_match: bool,
        pub manifest_raw_matches: bool,
        pub server_bytes_match: bool,
    }

    #[derive(Clone, Copy, Debug)]
    pub(in crate::replicated_decoder) struct LocalManifest {
        pub bootstrap_payload: usize,
        pub raw_bytes: usize,
        pub working_bytes: usize,
        pub lineage_matches: bool,
        pub resources: json::Resources,
        pub raw_ptr: usize,
    }

    thread_local! {
        static STATE: Cell<Option<(Trace, ManifestQuoteMode)>> = const { Cell::new(None) };
    }

    fn update<R>(f: impl FnOnce(&mut Trace, ManifestQuoteMode) -> R) -> Option<R> {
        STATE.with(|slot| {
            let (mut trace, mode) = slot.get()?;
            let result = f(&mut trace, mode);
            slot.set(Some((trace, mode)));
            Some(result)
        })
    }

    pub(in crate::replicated_decoder) fn observe<R>(
        mode: ManifestQuoteMode,
        call: impl FnOnce() -> R,
    ) -> (R, Trace) {
        struct Scope;
        impl Drop for Scope {
            fn drop(&mut self) {
                STATE.with(|slot| slot.set(None));
            }
        }
        STATE.with(|slot| {
            assert!(slot.get().is_none());
            slot.set(Some((Trace::default(), mode)));
        });
        let _scope = Scope;
        let result = call();
        (result, STATE.with(|slot| slot.get().unwrap().0))
    }

    pub(super) fn enter_json() -> ManifestQuoteMode {
        update(|trace, mode| {
            trace.json_imports += 1;
            // Only while the server-backed Manifest import is on the stack.
            if trace.manifest.is_some_and(|call| {
                call.used_after.is_none() && call.server_owners_match
            }) {
                mode
            } else {
                ManifestQuoteMode::Ordinary
            }
        })
        .unwrap_or(ManifestQuoteMode::Ordinary)
    }

    pub(super) fn has_override() -> bool {
        STATE.with(|slot| slot.get().is_some_and(|(_, mode)| {
            !matches!(mode, ManifestQuoteMode::Production)
        }))
    }

    pub(super) fn record_dto_reservation(
        payload: usize, used_before: usize, result: Result<(), NativeError>,
    ) {
        let _ = update(|trace, _| {
            trace.dto_reservation = Some((payload, used_before, result));
        });
    }

    pub(super) fn record_dto_built(manifest: &OwnedCharged<Manifest>, budget: &Budget) {
        let _ = update(|trace, mode| {
            if matches!(mode, ManifestQuoteMode::Production) {
                assert!(std::ptr::eq(manifest.budget(), budget));
                let value = manifest.payload();
                trace.dto_built = Some((
                    manifest.charged_bytes(), budget.used_bytes(), value.tensors.len(), value.norms.len(),
                ));
            }
        });
    }

    pub(super) fn record_pending_source_check(accepted: bool) {
        let _ = update(|trace, mode| {
            if matches!(mode, ManifestQuoteMode::Production) {
                trace.pending_source_check = Some(accepted);
            }
        });
    }

    pub(super) fn quote_refused(error: json::Error) {
        let _ = update(|trace, _| {
            if let Some(call) = trace.manifest.as_mut().filter(|call| call.used_after.is_none()) {
                call.quote_error = Some(error);
            }
        });
    }

    pub(super) fn construct_local(
        root: &OwnedBudget,
        original: OwnedCharged<Vec<u8>>,
        working: OwnedExternalCharge,
    ) -> Result<OwnedCharged<json::ImportedValue>, Error> {
        let raw_ptr = original.payload().as_ptr();
        let raw_bytes = original.charged_bytes();
        let bootstrap_payload = working.payload_bytes();
        let budget = root.budget();
        let original_root_matches = std::ptr::eq(original.budget(), budget) && working.is_for(budget);
        // One selected construction, from the acquired owner. Local accounting
        // only: no ingress admission, source-ledger prepayment, or fallback.
        match json::construct_locally_metered_candidates_for_test(original, working, json_limits()) {
            Ok(imported) => {
                let payload = imported.payload();
                let _ = update(|trace, _| {
                    trace.manifest.as_mut().unwrap().local = Some(LocalManifest {
                        bootstrap_payload,
                        raw_bytes,
                        working_bytes: imported.charged_bytes(),
                        lineage_matches: original_root_matches
                            && std::ptr::eq(imported.budget(), budget)
                            && std::ptr::eq(payload.budget(), budget)
                            && payload.raw().as_ptr() == raw_ptr
                            && payload.raw_owner().charged_bytes() == raw_bytes,
                        resources: payload.resources(),
                        raw_ptr: raw_ptr as usize,
                    });
                });
                Ok(imported)
            }
            Err(error) => {
                let _ = update(|trace, _| trace.manifest.as_mut().unwrap().local_error = Some(error));
                Err(Error::Binding)
            }
        }
    }

    pub(super) struct ManifestBoundary<'a>(&'a Budget);

    impl<'a> ManifestBoundary<'a> {
        pub(super) fn enter(
            root: &'a OwnedBudget,
            bootstrap_bytes: usize,
            controller: &OwnedExternalCharge,
            server_controls: Option<&OwnedExternalCharge>,
            server_document: Option<&OwnedCharged<json::ImportedValue>>,
            experiment: Option<&[u8]>,
        ) -> Self {
            let budget = root.budget();
            let _ = update(|trace, _| {
                trace.manifest = Some(ManifestCall {
                    bootstrap_bytes,
                    controller_bytes: controller.charged_bytes(),
                    server_controller_bytes: server_controls.map_or(0, OwnedExternalCharge::charged_bytes),
                    server_document_bytes: server_document.map_or(0, |doc| {
                        doc.charged_bytes() + doc.payload().raw_owner().charged_bytes()
                    }),
                    server_owners_match: controller.is_for(budget)
                        && server_controls.is_some_and(|guard| guard.is_for(budget))
                        && server_document.is_some_and(|doc| {
                            std::ptr::eq(doc.budget(), budget)
                                && std::ptr::eq(doc.payload().budget(), budget)
                                && Some(doc.payload().raw()) == experiment
                        }),
                    used_before: budget.used_bytes(),
                    used_after: None,
                    quote_error: None,
                    local_error: None,
                    local: None,
                    used_at_config_byte_mismatch: None,
                    used_after_config_byte_mismatch: None,
                    config: None,
                    policy_admitted: None,
                    source_quote_admitted: None,
                    source_quote_error: None,
                    stopped_before_factory: false,
                    working_resize: None,
                    source_construct: None,
                });
            });
            Self(budget)
        }

        pub(super) fn import_succeeded(&self) {
            let _ = update(|trace, _| {
                trace.manifest.as_mut().unwrap().used_after = Some(self.0.used_bytes());
            });
        }

        pub(super) fn config_byte_mismatch(&self) {
            let _ = update(|trace, _| {
                trace.manifest.as_mut().unwrap().used_at_config_byte_mismatch = Some(self.0.used_bytes());
            });
        }
    }

    impl Drop for ManifestBoundary<'_> {
        fn drop(&mut self) {
            // Declared after the standing owners and before the Manifest owner:
            // both import refusal and later byte mismatch retire Manifest
            // charges before this observation, with standing owners still live.
            let _ = update(|trace, _| {
                if let Some(call) = trace.manifest.as_mut() {
                    if call.used_after.is_none() {
                        call.used_after = Some(self.0.used_bytes());
                    }
                    if call.used_at_config_byte_mismatch.is_some() {
                        call.used_after_config_byte_mismatch = Some(self.0.used_bytes());
                    }
                }
            });
        }
    }

    pub(super) fn config_imported(
        root: &OwnedBudget,
        manifest: &OwnedCharged<json::ImportedValue>,
        config: &OwnedCharged<json::ImportedValue>,
        server: Option<&OwnedCharged<json::ImportedValue>>,
        actual: Option<&[u8]>,
    ) {
        let _ = update(|trace, _| {
            let call = trace.manifest.as_mut().unwrap();
            call.config = Some(ConfigImport {
                used_bytes: root.budget().used_bytes(),
                raw_bytes: config.payload().raw_owner().charged_bytes(),
                working_bytes: config.charged_bytes(),
                owners_match: std::ptr::eq(manifest.budget(), root.budget())
                    && std::ptr::eq(manifest.payload().budget(), root.budget())
                    && std::ptr::eq(config.budget(), root.budget())
                    && std::ptr::eq(config.payload().budget(), root.budget())
                    && server.is_some_and(|owner| {
                        std::ptr::eq(owner.budget(), root.budget())
                            && std::ptr::eq(owner.payload().budget(), root.budget())
                    }),
                manifest_raw_matches: call.local.is_some_and(|local| {
                    local.raw_ptr == manifest.payload().raw().as_ptr() as usize
                        && local.raw_bytes == manifest.payload().raw_owner().charged_bytes()
                        && local.working_bytes == manifest.charged_bytes()
                }),
                server_bytes_match: Some(config.payload().raw()) == actual,
            });
        });
    }

    pub(super) fn policy_result(admitted: bool) {
        let _ = update(|trace, _| trace.manifest.as_mut().unwrap().policy_admitted = Some(admitted));
    }

    pub(super) fn source_quote_result<T>(result: &Result<T, original_source::Error>) {
        let _ = update(|trace, _| {
            let call = trace.manifest.as_mut().unwrap();
            call.source_quote_admitted = Some(result.is_ok());
            call.source_quote_error = result.as_ref().err().copied();
        });
    }

    // No panic interception and no DTO advance. Only this scoped local witness
    // can stop, after the real source quote has succeeded and before construct.
    pub(super) fn stop_before_factory() -> bool {
        update(|trace, mode| {
            let call = trace.manifest.as_mut().unwrap();
            let stop = matches!(mode, ManifestQuoteMode::LocallyMetered)
                && call.server_owners_match
                && call.config.is_some_and(|config| {
                    config.owners_match && config.manifest_raw_matches && config.server_bytes_match
                })
                && call.policy_admitted == Some(true)
                && call.source_quote_admitted == Some(true);
            call.stopped_before_factory = stop;
            stop
        }).unwrap_or(false)
    }

    pub(super) fn resize_only_selected() -> bool {
        update(|trace, mode| {
            matches!(mode, ManifestQuoteMode::LocallyMeteredWorkingResize)
                && trace.manifest.is_some_and(|call| {
                    call.server_owners_match
                        && call.config.is_some_and(|config| {
                            config.owners_match && config.manifest_raw_matches && config.server_bytes_match
                        })
                        && call.policy_admitted == Some(true)
                        && call.source_quote_admitted == Some(true)
                })
        }).unwrap_or(false)
    }

    pub(super) fn record_working_resize(witness: original_source::SourceWorkingResizeWitness) {
        let _ = update(|trace, _| {
            let call = trace.manifest.as_mut().unwrap();
            call.working_resize = Some(witness);
            call.stopped_before_factory = true;
        });
    }

    pub(super) fn construct_selected(raw: &[u8], candidate: Option<bool>) -> Option<PostSourceStop> {
        update(|trace, mode| {
            let (raw_ptr, raw_len, stop) = match mode {
                ManifestQuoteMode::LocallyMeteredSourceConstruct { raw_ptr, raw_len } =>
                    (raw_ptr, raw_len, PostSourceStop::OrdinaryDtoRefusal),
                ManifestQuoteMode::LocallyMeteredBackingReservation { raw_ptr, raw_len } =>
                    (raw_ptr, raw_len, PostSourceStop::BackingReservation),
                ManifestQuoteMode::LocallyMeteredCombinedReservation { raw_ptr, raw_len } =>
                    (raw_ptr, raw_len, PostSourceStop::CombinedReservation),
                ManifestQuoteMode::LocallyMeteredReplay { raw_ptr, raw_len, storage_short } =>
                    (raw_ptr, raw_len, PostSourceStop::Replay { storage_short }),
                _ => return None,
            };
            (raw_ptr == raw.as_ptr() as usize && raw_len == raw.len()
                && candidate.is_none() && trace.manifest.is_some_and(|call| {
                    call.server_owners_match
                        && call.config.is_some_and(|config| {
                            config.owners_match && config.manifest_raw_matches && config.server_bytes_match
                        })
                        && call.policy_admitted == Some(true)
                        && call.source_quote_admitted == Some(true)
                })).then_some(stop)
        }).flatten()
    }

    // Only quote destination backing, assuming an exact config destination.
    // No replay/index controls, work, typed state storage or config
    // exact-decode parity. Neither probe ever builds a DTO or payload.
    fn backing_quote(
        root: &OwnedBudget,
        source: &OriginalSourcePlan,
        imported: &OwnedCharged<json::ImportedValue>,
        controller: &OwnedExternalCharge,
        counts: crate::plan_input::SourceCounts,
    ) -> Result<BackingQuote, Error> {
        let budget = root.budget();
        let manifest = imported.payload();
        assert!(std::ptr::eq(source.budget(), budget)
            && std::ptr::eq(imported.budget(), budget)
            && std::ptr::eq(manifest.budget(), budget)
            && controller.is_for(budget));
        assert_eq!(counts, manifest.counts());
        let document = manifest.value();
        let tensors = document.get("tensors").and_then(|v| v.as_object()).ok_or(Error::Binding)?.len();
        let norms = document.get("norms").and_then(|v| v.as_object()).ok_or(Error::Binding)?.len();

        // Each destination vector element (including config bytes) uses a
        // distinct source span; decoded text covers owned strings. Only the
        // selected retained map entries need typed node allowances.
        let width = size_of::<u8>().max(size_of::<usize>()).max(size_of::<i64>())
            .max(source_norms::block_element_bytes());
        let tensor_nodes = tensors.checked_mul(source_registry::tree_entry_bytes::<(String, SourceTensor)>()?)
            .ok_or(Error::Bounds)?;
        let norm_nodes = norms.checked_mul(source_registry::tree_entry_bytes::<(String, BlockNorms)>()?)
            .ok_or(Error::Bounds)?;
        let vector_bytes = counts.spans.checked_mul(width).ok_or(Error::Bounds)?;
        let backing_bytes = add(add(tensor_nodes, norm_nodes)?, add(counts.decoded_string_bytes, vector_bytes)?)?;

        // Match try_build's actual owner layout without invoking it. External
        // reservation adds its own guard metadata; do not count that twice.
        let external_guard_bytes = size_of::<OwnedExternalCharge>();
        let owner_inline_bytes = size_of::<OwnedCharged<Manifest>>()
            .checked_sub(external_guard_bytes).ok_or(Error::Bounds)?;
        Ok(BackingQuote { counts, tensors, norms, backing_bytes, owner_inline_bytes, external_guard_bytes })
    }

    fn exact_pressure_payload(used: usize, requested_bytes: usize) -> usize {
        let guard_bytes = size_of::<OwnedExternalCharge>();
        MAX_ALLOCATION_BYTES.checked_sub(used)
            .and_then(|free| free.checked_sub(requested_bytes))
            .and_then(|pressure| pressure.checked_sub(guard_bytes))
            .unwrap_or_else(|| panic!(
                "cannot add temporary pressure without changing standing: \
                 cap={MAX_ALLOCATION_BYTES}, used={used}, requested={requested_bytes}, \
                 pressure guard={guard_bytes}"
            ))
    }

    pub(super) fn reserve_backing_only(
        root: &OwnedBudget,
        source: &OriginalSourcePlan,
        imported: &OwnedCharged<json::ImportedValue>,
        controller: &OwnedExternalCharge,
        counts: crate::plan_input::SourceCounts,
    ) -> Result<BackingReservation, Error> {
        let quote = backing_quote(root, source, imported, controller, counts)?;
        let payload_bytes = add(quote.backing_bytes, quote.owner_inline_bytes)?;
        let requested_bytes = add(payload_bytes, quote.external_guard_bytes)?;
        let budget = root.budget();
        let used_before = budget.used_bytes();
        let work_before = source.append_ledger_for_test().unwrap();
        let peak_before_pressure = budget.admitted_peak_bytes();
        let pressure_payload = exact_pressure_payload(used_before, requested_bytes);
        let mut exact_charged_bytes = 0;
        for shortfall in [1, 0] {
            let pressure = root.charge_external(add(pressure_payload, shortfall)?)
                .map_err(prefix_bounds_error)?;
            let pressured = budget.used_bytes();
            assert!(pressure.is_for(budget));
            assert_eq!(pressured, used_before + pressure.charged_bytes());
            assert_eq!(MAX_ALLOCATION_BYTES - pressured, requested_bytes - shortfall);
            assert_eq!(source.append_ledger_for_test().unwrap(), work_before);
            if shortfall == 1 {
                let peak = budget.admitted_peak_bytes();
                assert_eq!(root.charge_external(payload_bytes).err(), Some(NativeError::Resource));
                assert_eq!(budget.admitted_peak_bytes(), peak);
            } else {
                let guard = root.charge_external(payload_bytes).expect("exact backing reservation");
                assert!(guard.is_for(budget));
                assert_eq!(guard.payload_bytes(), payload_bytes);
                exact_charged_bytes = guard.charged_bytes();
                assert_eq!(exact_charged_bytes, requested_bytes);
                assert_eq!(budget.used_bytes(), MAX_ALLOCATION_BYTES);
                assert_eq!(source.append_ledger_for_test().unwrap(), work_before);
                drop(guard);
            }
            assert_eq!(budget.used_bytes(), pressured);
            assert_eq!(source.append_ledger_for_test().unwrap(), work_before);
            drop(pressure);
            assert_eq!(budget.used_bytes(), used_before);
            assert_eq!(source.append_ledger_for_test().unwrap(), work_before);
        }
        // Synthetic pressure advances the monotonic reservation high-water mark.
        // This worker run stops here; only live standing and work are restored.
        Ok(BackingReservation {
            quote,
            exact_charged_bytes, used_before, used_after: budget.used_bytes(), work_before,
            peak_before_pressure, peak_after_pressure: budget.admitted_peak_bytes(),
        })
    }

    // Combined reservation only: the four named charges may coexist. Owned
    // typed-state storage, cursor and escaped-decoder controls, and all work
    // remain unquoted. No full fit, exact config decode parity or overlapping
    // indexes claimed.
    pub(super) fn reserve_combined_only(
        root: &OwnedBudget,
        source: &OriginalSourcePlan,
        imported: &OwnedCharged<json::ImportedValue>,
        controller: &OwnedExternalCharge,
        counts: crate::plan_input::SourceCounts,
    ) -> Result<CombinedReservation, Error> {
        let quote = backing_quote(root, source, imported, controller, counts)?;
        let dto_payload = add(quote.backing_bytes, quote.owner_inline_bytes)?;
        let dto_charge = add(dto_payload, quote.external_guard_bytes)?;
        let replay_payload = ChargedWitness::payload_bytes(imported.payload()).map_err(prefix_bounds_error)?;
        let index_payload = retained_index_payload_bytes(quote.tensors.max(quote.norms))
            .map_err(prefix_bounds_error)?;
        // At most one escaped decoded text backing at a time. This is its
        // byte allowance, not a String owner, decoding scratch or work quote.
        let escaped_payload = quote.counts.largest_string;
        let borrowed_guard_bytes = size_of::<ExternalCharge<'_>>();
        let replay_charge = add(replay_payload, borrowed_guard_bytes)?;
        let index_charge = add(index_payload, borrowed_guard_bytes)?;
        let escaped_charge = add(escaped_payload, borrowed_guard_bytes)?;
        let prior_charge = add(add(dto_charge, replay_charge)?, index_charge)?;
        let combined_charged_bytes = add(prior_charge, escaped_charge)?;
        let budget = root.budget();
        let used_before = budget.used_bytes();
        let work_before = source.append_ledger_for_test().unwrap();
        let peak_before_reservation = budget.admitted_peak_bytes();
        let used_with_prior = add(used_before, prior_charge)?;
        let pressure_payload = exact_pressure_payload(used_with_prior, escaped_charge);

        let dto = root.charge_external(dto_payload).map_err(prefix_bounds_error)?;
        assert!(dto.is_for(budget));
        assert_eq!((dto.payload_bytes(), dto.charged_bytes()), (dto_payload, dto_charge));
        let replay = budget.charge_external(replay_payload).map_err(prefix_bounds_error)?;
        assert!(replay.is_for(budget));
        assert_eq!((replay.payload_bytes(), replay.charged_bytes()), (replay_payload, replay_charge));
        let index = budget.charge_external(index_payload).map_err(prefix_bounds_error)?;
        assert!(index.is_for(budget));
        assert_eq!((index.payload_bytes(), index.charged_bytes()), (index_payload, index_charge));
        assert_eq!(budget.used_bytes(), used_with_prior);
        assert_eq!(source.append_ledger_for_test().unwrap(), work_before);

        let reserve_escaped = || budget.charge_external(escaped_payload).map(|guard| {
            assert!(guard.is_for(budget));
            assert_eq!((guard.payload_bytes(), guard.charged_bytes()), (escaped_payload, escaped_charge));
            assert_eq!(source.append_ledger_for_test().unwrap(), work_before);
            guard
        });
        // Measure the actual four-guard standing before synthetic pressure can
        // raise the monotonic peak; it need not exceed an earlier worker peak.
        let escaped = reserve_escaped().map_err(prefix_bounds_error)?;
        let used_at_combined = budget.used_bytes();
        assert_eq!(used_at_combined, add(used_before, combined_charged_bytes)?);
        let peak_before_pressure = budget.admitted_peak_bytes();
        assert_eq!(peak_before_pressure, peak_before_reservation.max(used_at_combined));
        drop(escaped);
        assert_eq!(budget.used_bytes(), used_with_prior);

        for shortfall in [1, 0] {
            let pressure = root.charge_external(add(pressure_payload, shortfall)?)
                .map_err(prefix_bounds_error)?;
            assert!(pressure.is_for(budget));
            let pressured = budget.used_bytes();
            assert_eq!(pressured, add(used_with_prior, pressure.charged_bytes())?);
            assert_eq!(MAX_ALLOCATION_BYTES - pressured, escaped_charge - shortfall);
            if shortfall == 1 {
                let peak = budget.admitted_peak_bytes();
                assert_eq!(reserve_escaped().err(), Some(NativeError::Resource));
                assert_eq!(budget.admitted_peak_bytes(), peak);
            } else {
                let escaped = reserve_escaped().expect("exact final guard with other charges live");
                assert_eq!(budget.used_bytes(), MAX_ALLOCATION_BYTES);
                drop(escaped);
            }
            assert_eq!(budget.used_bytes(), pressured);
            assert_eq!(source.append_ledger_for_test().unwrap(), work_before);
            drop(pressure);
            assert_eq!(budget.used_bytes(), used_with_prior);
            assert_eq!(source.append_ledger_for_test().unwrap(), work_before);
        }
        drop(index);
        assert_eq!(budget.used_bytes(), used_with_prior - index_charge);
        drop(replay);
        assert_eq!(budget.used_bytes(), used_before + dto_charge);
        drop(dto);
        assert_eq!(budget.used_bytes(), used_before);
        assert_eq!(source.append_ledger_for_test().unwrap(), work_before);
        Ok(CombinedReservation {
            quote, replay_payload, index_payload, escaped_payload, borrowed_guard_bytes,
            combined_charged_bytes, used_before, used_at_combined, used_after: budget.used_bytes(),
            work_before, peak_before_reservation, peak_before_pressure,
            peak_after_pressure: budget.admitted_peak_bytes(),
        })
    }

    pub(super) fn replay_through_retirement(
        root: &OwnedBudget,
        source: &OriginalSourcePlan,
        imported: &OwnedCharged<json::ImportedValue>,
        storage_short: bool,
    ) -> ReplayRetirement {
        let budget = root.budget();
        let owner = imported.payload();
        assert!(std::ptr::eq(source.budget(), budget)
            && std::ptr::eq(imported.budget(), budget)
            && std::ptr::eq(owner.budget(), budget)
            && std::ptr::eq(owner.raw_owner().budget(), budget));
        let used_before = budget.used_bytes();
        let ledger_before = source.append_ledger_for_test().unwrap();

        // Quote/layout, narrowing, controller acquisition, and source entry,
        // commit and abandon controls are outside R. The primitive's +1 is
        // its entry fee, not a bound on those controls. No outer local meter.
        let (payload_bytes, replay_work) = ChargedWitness::quote_replay(owner).unwrap();
        let replay_work = u64::try_from(replay_work).unwrap();
        let replay_bytes = payload_bytes + size_of::<ExternalCharge<'_>>();
        let control_payload = OriginalSourcePlan::primitive_attempt_control_bytes().unwrap();
        let controller = root.charge_external(control_payload).unwrap();
        let control_bytes = controller.charged_bytes();
        assert_eq!(control_bytes, control_payload + size_of::<OwnedExternalCharge>());
        let used_with_controller = used_before + control_bytes;
        assert_eq!(budget.used_bytes(), used_with_controller);

        // Only the refusal invocation adds synthetic pressure. Do not reserve
        // replay storage here: new_with_layout performs its only admission.
        let pressure = storage_short.then(|| {
            let payload = exact_pressure_payload(used_with_controller, replay_bytes - 1);
            root.charge_external(payload).unwrap()
        });
        let pressure_bytes = pressure.as_ref().map_or(0, OwnedExternalCharge::charged_bytes);
        let used_before_replay = budget.used_bytes();
        assert_eq!(used_before_replay, used_with_controller + pressure_bytes);
        if storage_short {
            assert_eq!(MAX_ALLOCATION_BYTES - used_before_replay, replay_bytes - 1);
        }
        assert_eq!(source.append_ledger_for_test().unwrap(), ledger_before);
        let attempt = source.begin_primitive_attempt(controller, replay_work).unwrap();
        let ledger_live = source.append_ledger_for_test().unwrap();
        assert_eq!(budget.used_bytes(), used_before_replay);
        let peak_before_replay = budget.admitted_peak_bytes();
        let factories = crate::plan_input::allocation_factories_for_test;
        let factories_before = factories();
        let replay = ChargedWitness::new_with_layout(owner, json_limits(), payload_bytes);
        let result = if storage_short {
            let Err(error) = replay else { panic!("one-byte-short replay unexpectedly fit") };
            assert_eq!(error, json::Error::Native(NativeError::Resource));
            assert_eq!(factories(), factories_before);
            assert_eq!(budget.admitted_peak_bytes(), peak_before_replay);
            assert_eq!(budget.used_bytes(), used_before_replay);
            assert_eq!(source.append_ledger_for_test().unwrap(), ledger_live);
            drop(attempt);
            Err(error)
        } else {
            let witness = replay.expect("unpressured replay must fit");
            assert!(std::ptr::eq(witness.witness().imported(), owner));
            let spans = owner.counts().spans;
            assert_eq!(witness.witness().span_len_capacity(), (spans, spans));
            assert_eq!(factories(), factories_before + 1);
            assert_eq!(budget.used_bytes(), used_before_replay + replay_bytes);
            assert_eq!(source.append_ledger_for_test().unwrap(), ledger_live);
            drop(witness);
            assert_eq!(budget.used_bytes(), used_before_replay);
            assert_eq!(source.append_ledger_for_test().unwrap(), ledger_live);
            let returned = attempt.commit().unwrap();
            assert!(returned.is_for(budget));
            assert_eq!((returned.payload_bytes(), returned.charged_bytes()), (control_payload, control_bytes));
            assert_eq!(budget.used_bytes(), used_before_replay);
            drop(returned);
            Ok(())
        };
        // Observe commit/abandon with the genuine original still live, before
        // retiring pressure and then the worker owners in the caller.
        let ledger_final = source.append_ledger_for_test().unwrap();
        assert_eq!(budget.used_bytes(), used_before + pressure_bytes);
        drop(pressure);
        assert_eq!(budget.used_bytes(), used_before);
        assert_eq!(source.append_ledger_for_test().unwrap(), ledger_final);
        ReplayRetirement { payload_bytes, replay_work, result, ledger_before, ledger_live, ledger_final }
    }

    pub(super) fn record_construct(witness: SourceConstruct) {
        let _ = update(|trace, _| trace.manifest.as_mut().unwrap().source_construct = Some(witness));
    }
}

fn import_json(root: &OwnedBudget, raw: &[u8]) -> Result<OwnedCharged<json::ImportedValue>, Error> {
    let original = original_source::acquire_raw(root, raw).map_err(|_| Error::Bounds)?;
    import_json_owner(root, original)
}
fn import_json_owner(
    root: &OwnedBudget,
    original: OwnedCharged<Vec<u8>>,
) -> Result<OwnedCharged<json::ImportedValue>, Error> {
    let quote_refused = |_error| {
        #[cfg(test)]
        worker_intake_observation::quote_refused(_error);
        Error::Binding
    };
    #[cfg(test)]
    {
        use worker_intake_observation::ManifestQuoteMode;
        let mode = worker_intake_observation::enter_json();
        if !matches!(mode, ManifestQuoteMode::Ordinary) {
            let working = root
                .charge_external(json::local_bootstrap_bytes().map_err(|_| Error::Bounds)?)
                .map_err(|_| Error::Bounds)?;
            if matches!(mode, ManifestQuoteMode::LocallyMetered | ManifestQuoteMode::LocallyMeteredWorkingResize
                | ManifestQuoteMode::LocallyMeteredSourceConstruct { .. }
                | ManifestQuoteMode::LocallyMeteredBackingReservation { .. }
                | ManifestQuoteMode::LocallyMeteredCombinedReservation { .. }
                | ManifestQuoteMode::LocallyMeteredReplay { .. }) {
                return worker_intake_observation::construct_local(root, original, working);
            }
            // Quote-only witness: a pass is a failed test, not a construction
            // route. Move the acquired owner once; never retry an ordinary refusal.
            let error = json::quote_fresh_small_map_ordinary_numeric_for_test(
                original, working, json_limits(),
            )
            .expect_err("worker Manifest next-refusal witness passed the numeric gate");
            return Err(quote_refused(error));
        }
    }
    json::quote(
        original,
        root.charge_external(json::bootstrap_bytes().map_err(|_| Error::Bounds)?)
            .map_err(|_| Error::Bounds)?,
        json_limits(),
    )
    .map_err(quote_refused)?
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
            SourceSnapshotMode::Legacy => {
                #[cfg(all(test, unix))]
                {
                    i64le_eof_observation::before_finish(&importer, imports, root, directory);
                    let result = importer.finish();
                    i64le_eof_observation::after_finish(&result, imports, root, directory);
                    Self::new(result.map_err(|_| Error::Binding)?, root)
                }
                #[cfg(not(all(test, unix)))]
                { Self::new(importer.finish().map_err(|_| Error::Binding)?, root) }
            }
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
        #[cfg(test)]
        let manifest_boundary = worker_intake_observation::ManifestBoundary::enter(
            &root, bootstrap, &controller, _server_controls.as_ref(),
            server_document.as_ref(), server.map(|(experiment, _)| experiment),
        );
        // Only the ordinary server-backed public Manifest selects local
        // tariffs. Experiment and config use ordinary C9 admission.
        let metered_manifest = server.is_some() && candidate_directory.is_none();
        #[cfg(test)]
        let metered_manifest = metered_manifest && !worker_intake_observation::has_override();
        let imported = if metered_manifest {
            use json::MeteredBorrowedError as Stage;
            #[cfg(test)]
            worker_intake_observation::enter_json();
            json::construct_locally_metered_borrowed(&root, raw, json_limits()).map_err(|error| match error {
                Stage::Length | Stage::Raw(_) | Stage::BootstrapLayout(_) | Stage::BootstrapCharge(_) =>
                    Error::Bounds,
                Stage::Prepay(_) | Stage::C9(_) => Error::Binding,
            })?
        } else {
            import_json(&root, raw)?
        };
        #[cfg(test)]
        manifest_boundary.import_succeeded();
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
                #[cfg(test)]
                if config_values.len() == actual.len() {
                    manifest_boundary.config_byte_mismatch();
                }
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
        #[cfg(test)]
        worker_intake_observation::config_imported(
            &root, &imported, &config, server_document.as_ref(), server.map(|(_, actual)| actual),
        );
        #[cfg(test)]
        drop(manifest_boundary);
        let (limits, storage) = if let Some(server_document) = &server_document {
            let choice = source_policy::admitted_choice(server_document, &config, Some(&imported), workload);
            #[cfg(test)]
            worker_intake_observation::policy_result(choice.is_ok());
            choice?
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
            let quoted = original_source::quote_request(config,
                root.charge_external(bootstrap).map_err(|_| Error::Bounds)?, workload, limits, request,
            );
            #[cfg(test)]
            worker_intake_observation::source_quote_result(&quoted);
            let quote = quoted.map_err(|_| Error::Binding)?;
            #[cfg(test)]
            if worker_intake_observation::stop_before_factory() { return Err(Error::Binding); }
            #[cfg(test)] test_policy_factory_trap();
            quote.construct().map_err(|_| Error::Binding)?.into_transport()
        } else {
            // Generic Expanded/isolated and inactive Candidate stay generic.
            let bootstrap = original_source::bootstrap_bytes(&config, limits).map_err(|_| Error::Bounds)?;
            let quoted = original_source::quote(config,
                root.charge_external(bootstrap).map_err(|_| Error::Bounds)?, workload, limits,
            );
            #[cfg(test)]
            worker_intake_observation::source_quote_result(&quoted);
            let quote = quoted.map_err(|_| Error::Binding)?;
            #[cfg(test)]
            if worker_intake_observation::stop_before_factory() { return Err(Error::Binding); }
            #[cfg(test)]
            if storage == crate::replicated_decoder::sdk::SourceStorage::Expanded
                && worker_intake_observation::resize_only_selected() {
                let witness = quote.working_resize_witness_for_test(root.budget());
                worker_intake_observation::record_working_resize(witness);
                return Err(Error::Binding);
            }
            #[cfg(test)]
            if let Some(stop) = worker_intake_observation::construct_selected(raw, candidate_directory)
                .filter(|_| storage == crate::replicated_decoder::sdk::SourceStorage::Expanded) {
                // Only the explicitly scoped synthetic fixture may enter this
                // arm. The original constructor and all its admissions remain
                // unchanged; no checkpoint/weight factory is involved.
                assert_eq!(workload.batch, 1);
                assert_eq!(workload.max_input_tokens, 4);
                assert_eq!(workload.max_new_tokens, 2);
                assert_eq!(quote.raw_configuration_for_construct_witness(),
                    include_bytes!("../../../../tests/fixtures/qwen25_0_5b_config.json"));
                let used_before = root.budget().used_bytes();
                test_policy_factory_trap();
                let result = quote.construct();
                let used_after_construct = root.budget().used_bytes();
                let typed_result = result.as_ref().map(|_| ()).map_err(|error| *error);
                use worker_intake_observation::PostSourceStop;
                let mut backing_reservation = None;
                let mut combined_reservation = None;
                let mut replay = None;
                let (dto_reservation_refusal, refusal) = match (stop, result.as_ref()) {
                    (PostSourceStop::BackingReservation, Ok(source)) => {
                        backing_reservation = Some(worker_intake_observation::reserve_backing_only(
                            &root, source, &imported, &controller, counts,
                        )?);
                        (None, Error::Binding)
                    }
                    (PostSourceStop::CombinedReservation, Ok(source)) => {
                        combined_reservation = Some(worker_intake_observation::reserve_combined_only(
                            &root, source, &imported, &controller, counts,
                        )?);
                        (None, Error::Binding)
                    }
                    (PostSourceStop::Replay { storage_short }, Ok(source)) => {
                        replay = Some(worker_intake_observation::replay_through_retirement(
                            &root, source, &imported, storage_short,
                        ));
                        (None, Error::Binding)
                    }
                    (PostSourceStop::OrdinaryDtoRefusal, Ok(source)) => {
                        let payload_bytes = manifest_dto_bytes(counts)?;
                        let budget = root.budget();
                        let live_owners_match = std::ptr::eq(source.budget(), budget)
                            && std::ptr::eq(imported.budget(), budget)
                            && std::ptr::eq(imported.payload().budget(), budget)
                            && controller.is_for(budget);
                        let ledger_before = source.append_ledger_for_test().unwrap();
                        let used_before_reserve = budget.used_bytes();
                        // Same native reservation as ordinary intake. Refusal
                        // yields no guard for the downstream work debit or builder.
                        let Err(native_error) = root.charge_external(payload_bytes) else {
                            panic!("pinned Qwen Manifest DTO reservation unexpectedly fit");
                        };
                        let witness = worker_intake_observation::DtoReservationRefusal {
                            payload_bytes,
                            native_error,
                            used_before_reserve,
                            used_after_refusal: budget.used_bytes(),
                            live_owners_match,
                            ledger_before,
                            ledger_after: source.append_ledger_for_test().unwrap(),
                        };
                        (Some(witness), prefix_bounds_error(native_error))
                    }
                    // Preserve ordinary source-constructor error mapping.
                    (_, Err(_)) => (None, Error::Binding),
                };
                drop(result);
                let used_after_source_retired = root.budget().used_bytes();
                drop(imported);
                let used_after_manifest_retired = root.budget().used_bytes();
                drop(server_document);
                drop(_server_controls);
                drop(controller);
                worker_intake_observation::record_construct(worker_intake_observation::SourceConstruct {
                    source_result: typed_result,
                    used_before,
                    used_after_construct,
                    dto_reservation_refusal,
                    backing_reservation,
                    combined_reservation,
                    replay,
                    used_after_source_retired,
                    used_after_manifest_retired,
                    used_after_worker_owners_retired: root.budget().used_bytes(),
                });
                return Err(refusal);
            }
            #[cfg(test)] test_policy_factory_trap();
            quote.construct().map_err(|_| Error::Binding)?
        };
        // Preserve the same cumulative work debit before either decoder runs.
        // Both decode the admitted value directly without reparsing or cloning.
        let manifest = build_wire_manifest(&root, imported.payload(), metered_manifest, |guard| {
            let dto_work = counts.spans
                .checked_mul(add(counts.decoded_string_bytes, counts.spans)?)
                .ok_or(Error::Bounds)?;
            original.prepay_compiler_metadata(
                guard, u64::try_from(dto_work).map_err(|_| Error::Bounds)?,
            ).map_err(|_| Error::Bounds)
        })?;
        #[cfg(test)]
        worker_intake_observation::record_dto_built(&manifest, root.budget());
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
    #[cfg(test)]
    pub(in crate::replicated_decoder) fn check_collected_contained_norms_for_tests(
        &self,
        collection_root: &pllm_garble::shared_allocation::Budget,
    ) -> Result<(), Error> {
        let pending = self.0.as_ref().ok_or(Error::Retired)?;
        let root = pending.root.budget();
        if !matches!(&pending.raw, SourceIngressRaw::CollectedHeader(_))
            || !std::ptr::eq(root, collection_root)
        {
            return Err(Error::Binding);
        }
        pending.importer.require_contained_norms(root)
    }

    #[cfg(test)]
    pub(in crate::replicated_decoder) fn replay_collected_for_tests(
        &mut self,
        collection_root: &Budget,
        actual_directory: &dyn pllm_core::public_file::SnapshotDirectory,
        traverse: impl for<'a> FnOnce(CollectedReplay<'a>) -> Result<CollectedReplay<'a>, Error>,
    ) -> Result<(), Error> {
        use ingress::collected_header_probe::{advance, Step};
        let mut guard = CollectedReplayGuard { import: Some(self), collection_root };
        advance(Step::ConstructCandidateImporter, Step::CheckContainedNorms);
        let import = guard.import.as_deref_mut().ok_or(Error::Retired)?;
        let pending = import.0.as_ref().ok_or(Error::Retired)?;
        let root = pending.root.budget();
        if !matches!(&pending.raw, SourceIngressRaw::CollectedHeader(_))
            || pending.storage != crate::replicated_decoder::sdk::SourceStorage::Compact
            || !std::ptr::eq(root, collection_root)
            || !std::ptr::eq(root, pending.original.budget())
            || !std::ptr::eq(root, pending.raw.budget())
            || !std::ptr::eq(root, pending.manifest.budget())
            || !pending.controller.is_for(root) || !pending.registry.is_for(root)
            || !pending.imports.is_for(root)
        {
            return Err(Error::Binding);
        }
        pending.importer.require_contained_norms(root)?;
        let directory = pending.directory.as_deref().ok_or(Error::Binding)?;
        if !std::ptr::addr_eq(directory, actual_directory as *const _ as *const ()) {
            return Err(Error::Binding);
        }
        directory.check_directory_sponsor(root)?;
        pending.importer.check_installed_replay_directory(actual_directory)?;
        advance(Step::CheckContainedNorms, Step::FirstRawRead);

        // A failed frame cannot return its cursor. Raw read and post-append
        // failures also leave the guard armed. The original finish gate remains
        // with SourceCollector after this complete traversal returns.
        let CollectedReplay { .. } = traverse(CollectedReplay { import: &mut *import })?;
        import.0.as_ref().ok_or(Error::Retired)?.importer.installed_replay_complete()?;
        guard.import = None;
        Ok(())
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
    let bound_source = check_source(slot_ref(&ingress.original), slot_ref(&manifest).payload());
    #[cfg(test)]
    worker_intake_observation::record_pending_source_check(bound_source.is_ok());
    bound_source?;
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
        #[cfg(test)]
        if matches!(mode, SourceSnapshotMode::Candidate) {
            use ingress::collected_header_probe::{advance, Step};
            advance(Step::IntoPendingCandidate, Step::ConstructCandidateImporter);
        }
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
