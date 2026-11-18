//! Compiler-private geometry custody, not numeric/executable admission.
//! No manifest, collection, directory, snapshot, issuer or source activation.
use super::*;
use pllm_models::DecoderPlan;

// Inactive candidate only. No ingress/request caller or owner-layout change.
#[path = "source_geometry/metadata.rs"]
mod metadata;


#[path = "source_geometry/bounded_model_capacity.rs"]
mod bounded_model_capacity;
// Scalar-only cross-owner bridge. Neither Geometry visibility nor source
// custody escapes; the seed reads this const without a runtime quote.
pub(crate) const STAGE_S_NOMINAL_MAX: usize = bounded_model_capacity::STAGE_S_NOMINAL_MAX;
#[cfg(test)]
#[path = "source_geometry_bounded_model_capacity_tests.rs"]
mod bounded_model_capacity_tests;

#[cfg(test)]
#[path = "source_geometry_metadata_tests.rs"]
mod metadata_tests;

enum StageSPhase { Fresh, Entered }

/// Closed, one-shot private INITIAL SOURCE custody. Declaration order releases
/// the admission Arc, then actual configured payload/grant, before cover and H.
/// There is deliberately no extraction, reset, replacement or custom Drop API.
pub(super) struct StageSOwner {
    admission: Option<original_source::SourceAdmission>,
    source: Option<original_source::FundedRequestSource>,
    cover: Option<original_source::EarlyRequestCover>,
    root_charge: Option<OwnedExternalCharge>,
    attempt_charge: Option<OwnedExternalCharge>,
    terminal: Option<OwnedExternalCharge>,
    phase: StageSPhase,
}

impl StageSOwner {
    pub(super) const fn vacant() -> Self {
        Self { admission: None, source: None, cover: None, root_charge: None,
            attempt_charge: None, terminal: None, phase: StageSPhase::Fresh }
    }
}

/// Dormant external boundary. Caller supplies real budget/workload/cap and keeps
/// the whole owner after every outcome. These are structural operands, not work
/// authority. Prior sponsorship is required before terminal/Context even exist.
macro_rules! prepare_bounds_s { () => { |_| Error::Bounds }; }
macro_rules! prepare_binding_s { () => { |_| Error::Binding }; }
macro_rules! prepare_bounds_t { () => { stage_t_bounds }; }
macro_rules! prepare_binding_t { () => { stage_t_binding }; }
// Whole item, lexical selections only. Hook brackets delimit tokens, not extra
// runtime blocks. Every identifier shared with a hook is supplied by its caller.
macro_rules! define_stage_prepare {
    ($name:ident, [$($vis:tt)*], $owner_ty:ty, [$($path:ident),*], $seed:ident,
     $terminal_bytes:expr, $bounds:ident, $binding:ident,
     ($budget:ident,$workload:ident,$cap:ident,$experiment:ident,$configuration:ident,$owner:ident,
      $terminal:ident,$root_charge:ident,$charge:ident,$attempt_charge:ident,$admission:ident,
      $phase:ident,$bytes:ident,$working:ident,$prepared:ident,$limits:ident,$storage:ident,
      $request:ident,$cover:ident),
     [$($params:tt)*], [$($guard_before:tt)*], [$($guard_after:tt)*], [$($phase_extra:tt)*],
     [$($retain:tt)*], [$($borrow:tt)*], [$($policy_experiment:tt)*],
      [$($header:tt)*], [$($token_bytes:tt)*], [$($peak:tt)*], [$($tail:tt)*]) => {
    $($vis)* fn $name(
        $budget: &OwnedBudget, $workload: DecoderWorkload, $cap: u64,
        $experiment: &[u8], $configuration: &[u8], $($params)* $owner: &mut $owner_ty,
    ) -> Result<(), Error> {
        let $terminal = $budget.charge_external($terminal_bytes).map_err($bounds!())?;
        if $($guard_before)* !matches!($owner$(.$path)*.phase, StageSPhase::Fresh)
            || $owner$(.$path)*.admission.is_some() || $owner$(.$path)*.source.is_some()
            || $owner$(.$path)*.cover.is_some() || $owner$(.$path)*.root_charge.is_some()
            || $owner$(.$path)*.attempt_charge.is_some() || $owner$(.$path)*.terminal.is_some()
            $($guard_after)*
        { return Err(Error::Binding); }
        $owner$(.$path)*.terminal = Some($terminal);
        $($phase_extra)*
        $owner$(.$path)*.phase = StageSPhase::Entered;
        $owner$(.$path)*.root_charge = Some($budget.charge_external(original_source::STAGE_S_ROOT_PAYLOAD)
            .map_err($bounds!())?);
        $owner$(.$path)*.attempt_charge = Some($budget.charge_external(original_source::STAGE_S_ATTEMPT_PAYLOAD)
            .map_err($bounds!())?);
        let $root_charge = match $owner$(.$path)*.root_charge.take() {
            Some($charge) => $charge, None => return Err(Error::Binding),
        };
        $owner$(.$path)*.admission = Some(original_source::SourceAdmission::$seed($root_charge, $workload, $cap)
            .map_err($binding!())?);
        let $attempt_charge = match $owner$(.$path)*.attempt_charge.take() {
            Some($charge) => $charge, None => return Err(Error::Binding),
        };
        let $admission = match $owner$(.$path)*.admission.as_mut() {
            Some($admission) => $admission, None => return Err(Error::Binding),
        };
        let $terminal = match $owner$(.$path)*.terminal.as_ref() {
            Some($terminal) => $terminal, None => return Err(Error::Binding),
        };
        let mut $phase = $admission.reserve_byte_ingress_stage_s($attempt_charge, $terminal)
            .map_err($binding!())?;
        let $bytes = $phase.byte_ingress_working_bytes($admission, $terminal).map_err($binding!())?;
        let $working = $budget.charge_external($bytes).map_err($bounds!())?;
        let $experiment = $phase.import_experiment($admission, $budget, $terminal, $experiment, $working)
            .map_err($binding!())?;
        $($retain)*
        let $bytes = $phase.byte_ingress_working_bytes($admission, $terminal).map_err($binding!())?;
        let $working = $budget.charge_external($bytes).map_err($bounds!())?;
        let $prepared = $phase.acquire_configuration($admission, $budget, $terminal, $configuration, $working)
            .map_err($binding!())?;
        $($borrow)*
        let ($limits, $storage) = source_policy::bootstrap_choice($($policy_experiment)*, &$prepared, None, $workload)?;
        if $storage != SourceStorage::Compact { return Err(Error::Binding); }
        $($header)*
        let $request = request_source_limits($workload.max_new_tokens)?;
        let $bytes = $admission.request_bootstrap_bytes_bounded(&$prepared, $limits, $request)
            .map_err($binding!())?;
        $($token_bytes)*
        let mut $working = $budget.charge_external($bytes).map_err($bounds!())?;
        $owner$(.$path)*.cover = Some($admission.reserve_request_cover_bounded(&$prepared, &mut $working)
            .map_err($binding!())?);
        $($peak)*
        let $admission = match $owner$(.$path)*.admission.as_ref() {
            Some($admission) => $admission, None => return Err(Error::Binding),
        };
        let $cover = match $owner$(.$path)*.cover.as_mut() {
            Some($cover) => $cover, None => return Err(Error::Binding),
        };
        $($tail)*
    }
    };
}
// Exclusive destination. Collector never leaves this module and dies before
// header/source/experiment, then cover/controller/root/attempt/outer terminal.
// Entered remains sticky on end, refusal and unwind; no reset or getter exists.
pub(super) struct AppendResident {
    collecting: Option<SourceCollector<crate::replicated_decoder::source::BoundedCollection>>,
    header: Option<SourceHeaderEntry>,
    admission: Option<original_source::SourceAdmission>,
    source: Option<original_source::FundedRequestSource>,
    experiment: Option<OwnedCharged<json::ImportedValue>>,
    cover: Option<original_source::EarlyRequestCover>,
    controller: Option<OwnedExternalCharge>,
    root_charge: Option<OwnedExternalCharge>,
    attempt_charge: Option<OwnedExternalCharge>,
    terminal: Option<OwnedExternalCharge>,
    phase: StageSPhase,
}
impl AppendResident {
    pub(super) const fn vacant() -> Self {
        Self { collecting:None,header:None,admission:None,source:None,experiment:None,
            cover:None,controller:None,root_charge:None,attempt_charge:None,terminal:None,
            phase:StageSPhase::Fresh }
    }
}
pub(crate) const APPEND_SEED_DELTA: u64 = bounded_model_capacity::APPEND_SEED_DELTA;
pub(crate) const APPEND_ENTRY_WORK: u64 = crate::replicated_decoder::source::APPEND_ENTRY_WORK;

macro_rules! prepare_bounds_append { () => { append_bounds }; }
macro_rules! prepare_binding_append { () => { append_binding }; }
fn append_bounds<E>(_:E) -> Error { Error::Bounds }
fn append_binding<E>(_:E) -> Error { Error::Binding }

fn append_standing_controller(budget:&OwnedBudget, controller:&mut Option<OwnedExternalCharge>)->Result<(),Error> {
    let controller_bytes=plus(geometry_controller_floor()?,
        plus(crate::replicated_decoder::source::APPEND_ENTRY_BYTES,
            snapshot_directory::DIRECTORY_ENTRY_BYTES)?)?;
    let controller_bytes=plus(controller_bytes,
        OriginalSourcePlan::compiler_metadata_control_bytes().map_err(append_bounds)?)?;
    let total=plus(budget.budget().used_bytes(),plus(controller_bytes,size_of::<OwnedExternalCharge>())?)?;
    if total>MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
    *controller=Some(budget.charge_external(controller_bytes).map_err(append_bounds)?);
    budget.budget().admit_peak(total).map_err(append_bounds)
}

define_stage_prepare!(drive_append, [pub(super)], AppendResident, [], new_append_s,
    bounded_model_capacity::APPEND_TERMINAL_PAYLOAD, prepare_bounds_append, prepare_binding_append,
    (budget,workload,user_source_cap,experiment,configuration,owner,terminal,root_charge,charge,
     attempt_charge,admission,phase,bytes,working,prepared,limits,storage,request,cover),
    [session:[u8;32], source:[u8;32], composition:[u8;32], frames:&[(&str,usize,&[u8])],],
    [], [|| owner.collecting.is_some() || owner.header.is_some()
        || owner.experiment.is_some() || owner.controller.is_some()], [
        // Reuse the existing empty old-route splice. Entered must precede even
        // this new refusal; the emitter's subsequent assignment is idempotent.
        owner.phase=StageSPhase::Entered;
        let next=plus(original_source::STAGE_S_ROOT_PAYLOAD,original_source::STAGE_S_ATTEMPT_PAYLOAD)?;
        let next=plus(next,size_of::<OwnedExternalCharge>().checked_mul(2).ok_or(Error::Bounds)?)?;
        let total=plus(budget.budget().used_bytes(),next)?;
        if total>MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
        budget.budget().admit_peak(total).map_err(append_bounds)?;
    ], [
        // Import owns local retirement under its original guards. Extension
        // into AppendResident has no matching whole-lifetime contract yet.
        use crate::replicated_decoder::source::{append_external,AppendGate,AppendImport,AppendFacet};
        let retain=append_external(AppendGate::ExperimentRetain,AppendImport::ResidentCapacity,
            AppendFacet::ImportedJsonOwnerRetirement);
        #[cfg(test)]
        let retain=retain.inspect_err(|failure| bounded_model_capacity_tests::record_append_retain(admission,failure));
        retain.map_err(crate::replicated_decoder::source::append_boundary_error)?;
        owner.experiment=Some(experiment);
    ], [
        let experiment=owner.experiment.as_ref().ok_or(Error::Binding)?;
    ], [experiment], [
        if experiment.payload().raw().is_empty() || experiment.payload().raw().len()>32<<10
            || configuration.is_empty() || configuration.len()>source_policy::CONFIG_BYTES
            || session==[0;32] || source==[0;32] || composition==[0;32]
            || workload.batch!=1 || workload.max_new_tokens!=2
        { return Err(Error::Binding); }
        let rows=usize::try_from(workload.max_input_tokens).map_err(append_bounds)?;
        let outputs=usize::try_from(workload.max_new_tokens).map_err(append_bounds)?;
        rows.checked_add(outputs).and_then(|n|n.checked_add(1)).ok_or(Error::Bounds)?;
        append_standing_controller(budget,&mut owner.controller)?;
    ], [], [], [
        original_source::consume_stage_s::<MAX_PROGRAM_BYTES>(admission,prepared,working,limits,
            request,cover,&mut owner.source).map_err(append_binding)?;
        // Borrowed original-owned identity check precedes the once-only grant
        // move. Same budget or same root alone cannot substitute a derived plan.
        admission.check_append_install(owner.source.as_ref().ok_or(Error::Binding)?)
            .map_err(append_binding)?;
        qualify_append_header().map_err(crate::replicated_decoder::source::append_boundary_error)?;
        let root=append_clone_for_header(budget)?;
        let original=owner.source.take().ok_or(Error::Binding)?.into_transport();
        let experiment=owner.experiment.take().ok_or(Error::Binding)?;
        let controller=owner.controller.take().ok_or(Error::Binding)?;
        owner.header=Some(append_header(original,experiment,limits,controller,root,
            rows,outputs,session,source,composition)
            .map_err(crate::replicated_decoder::source::append_boundary_error)?);
        let header=owner.header.take().ok_or(Error::Binding)?;
        owner.collecting=Some(crate::replicated_decoder::source::build_collecting(header)
            .map_err(crate::replicated_decoder::source::append_boundary_error)?);
        // Seed includes first Wentry even for zero frames. Only committed Ok
        // buys the next one; end/error/unwind abandons successor, no refund.
        let mut frames=frames.iter();
        loop {
            let Some(&(key,offset,bytes))=frames.next() else { return Ok(()); };
            owner.collecting.as_mut().ok_or(Error::Binding)?
                .phase_seeded_append(key,offset,bytes)
                .map_err(crate::replicated_decoder::source::append_boundary_error)?;
        }
    ]);

define_stage_prepare!(prepare_stage_s, [pub(super)], StageSOwner, [], new_stage_s,
    bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD, prepare_bounds_s, prepare_binding_s,
    (budget,workload,user_source_cap,experiment,configuration,owner,terminal,root_charge,charge,
     attempt_charge,admission,phase,bytes,working,prepared,limits,storage,request,cover),
    [], [], [], [], [], [], [&experiment], [], [], [], [
        original_source::consume_stage_s::<MAX_PROGRAM_BYTES>(admission, prepared, working, limits,
            request, cover, &mut owner.source).map_err(|_| Error::Binding)
    ]);

#[path = "source_geometry/stage_t.rs"]
mod stage_t;
pub(crate) use stage_t::{T_INITIAL_SEED, T_SUCCESSOR_COMPLETE, T_TOKEN_PAYLOAD, COPY_WINDOW};

/// OriginalSourcePlan owns the configured Arc<OwnedCharged<Context>> and its
/// configuration. Plan views borrow that owner; no clone or self-reference.
/// Payloads retire before their controller, which retires before the root.
pub(in crate::replicated_decoder) struct GeometryOwner {
    original: OriginalSourcePlan,
    experiment: OwnedCharged<json::ImportedValue>,
    limits: original_source::Limits,
    controller: OwnedExternalCharge,
    root: OwnedBudget,
}

type IngressParts = (
    OriginalSourcePlan,
    OwnedCharged<json::ImportedValue>,
    original_source::Limits,
    OwnedExternalCharge,
    OwnedBudget,
);

// Additional logical SOURCE controls introduced by this extraction: owner
// assembly/return/destination, Result return/propagation, decomposition moves,
// input and view references, and aggregate helper arguments/result. These are
// conservative typed slots, not a physical-stack or cleanup-funding proof.
fn additional_controller_bytes() -> Result<usize, Error> {
    [
        size_of::<GeometryOwner>().checked_mul(3),
        size_of::<Result<GeometryOwner, Error>>().checked_mul(2),
        size_of::<IngressParts>().checked_mul(3),
        size_of::<&[u8]>().checked_mul(2),
        Some(size_of::<&GeometryOwner>()),
        Some(size_of::<&OriginalSourcePlan>()),
        Some(size_of::<&DecoderPlan>()),
        size_of::<usize>().checked_mul(5),
        Some(size_of::<Result<usize, Error>>()),
    ]
    .into_iter()
    .try_fold(0, |sum, term| plus(sum, term.ok_or(Error::Bounds)?))
}

// No refund for anything except the actual replaced bootstrap payload.
fn aggregate_phase(used: usize, bootstrap: usize, working: usize) -> Result<usize, Error> {
    let phase = plus(used.checked_sub(bootstrap).ok_or(Error::Bounds)?, working)?;
    if phase > MAX_PROGRAM_BYTES {
        return Err(Error::Bounds);
    }
    Ok(phase)
}

// Source expansion only: captured bindings make final assembly hygienic without
// a callback, extra helper frame, Result mapper or changed pre-debit endpoint.
macro_rules! geometry_prepare_body {
    ($experiment:ident, $config:ident, $rows:ident, $outputs:ident,
     $candidate:ident, $extra_bytes:ident, $extra_work:ident,
     |$original:ident, $imported_experiment:ident, $limits:ident,
      $controller:ident, $root:ident| $finish:block) => {{
        if $experiment.is_empty()
            || $experiment.len() > 32 << 10
            || $config.is_empty()
            || $config.len() > source_policy::CONFIG_BYTES
        {
            return Err(Error::Binding);
        }
        let $root = OwnedBudget::new(MAX_ALLOCATION_BYTES).map_err(|_| Error::Bounds)?;
        // Issuer prefix admits storage, not retrospective work credit.
        let controller_bytes = plus(geometry_controller_floor()?, additional_controller_bytes()?)?;
        let controller_bytes = if $candidate {
            plus(controller_bytes, snapshot_directory::DIRECTORY_ENTRY_BYTES)?
        } else { controller_bytes };
        let controller_bytes = if $extra_bytes != 0 {
            plus(controller_bytes, $extra_bytes)?
        } else { controller_bytes };
        let $controller = $root
            .charge_external(controller_bytes)
            .map_err(|_| Error::Bounds)?;
        let $imported_experiment = import_json(&$root, $experiment)?;
        let config = import_json(&$root, $config)?;
        #[cfg(test)]
        if !$candidate && $extra_bytes == 0 {
            legacy_compact_gate_tests::record_imports(&$root, &$controller, &$imported_experiment, &config);
        }
        let workload = DecoderWorkload {
            batch: 1,
            max_input_tokens: u64::try_from($rows).map_err(|_| Error::Bounds)?,
            max_new_tokens: u64::try_from($outputs).map_err(|_| Error::Bounds)?,
        };
        let ($limits, storage) =
            source_policy::admitted_choice(&$imported_experiment, &config, None, workload)?;
        if storage != SourceStorage::Compact {
            return Err(Error::Binding);
        }
        let $original = if !$candidate && $extra_bytes == 0 {
            // ONLY the active Legacy compact issuer chooses request quotation.
            let request = request_source_limits(workload.max_new_tokens)?;
            let bootstrap = original_source::request_bootstrap_bytes(&config, $limits, request)
                .map_err(|_| Error::Bounds)?;
            #[cfg(test)]
            legacy_compact_gate_tests::record_bootstrap(bootstrap);
            let quote = original_source::quote_request(config,
                $root.charge_external(bootstrap).map_err(|_| Error::Bounds)?, workload, $limits, request,
            ).map_err(|_error| {
                #[cfg(test)]
                legacy_compact_gate_tests::record_quote_refusal(&_error);
                Error::Binding
            })?;
            #[cfg(test)]
            legacy_compact_gate_tests::record_aggregate($root.budget().used_bytes(), bootstrap,
                quote.resources().working_charge_bytes);
            let phase = aggregate_phase($root.budget().used_bytes(), bootstrap, quote.resources().working_charge_bytes)?;
            #[cfg(test)]
            {
                let admission = $root.budget().admit_peak(phase);
                legacy_compact_gate_tests::record_gate(phase, &admission);
                admission.map_err(|_| Error::Bounds)?;
            }
            #[cfg(not(test))]
            $root.budget().admit_peak(phase).map_err(|_| Error::Bounds)?;
            quote.construct().map_err(|_| Error::Binding)?.into_transport()
        } else {
            // Candidate and raw-bootstrap experiments retain their old issuer.
            let bootstrap = original_source::bootstrap_bytes(&config, $limits).map_err(|_| Error::Bounds)?;
            let quote = original_source::quote(config,
                $root.charge_external(bootstrap).map_err(|_| Error::Bounds)?, workload, $limits,
            ).map_err(|_| Error::Binding)?;
            let phase = aggregate_phase($root.budget().used_bytes(), bootstrap, quote.resources().working_charge_bytes)?;
            $root.budget().admit_peak(phase).map_err(|_| Error::Bounds)?;
            quote.construct().map_err(|_| Error::Binding)?
        };
        // SAME Original and controller: genuine entry debit stays before owner
        // assembly/return or any new protected quotation. No work refund.
        if $extra_work != 0 {
            $original.prepay_compiler_metadata(&$controller, $extra_work).map_err(|_| Error::Bounds)?;
        }
        $finish
    }};
}

#[path = "source_geometry/energy_entry.rs"]
mod energy_entry;
pub(super) use energy_entry::PreparedEnergyGeometry;

impl GeometryOwner {
    pub(in crate::replicated_decoder) fn prepare(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
    ) -> Result<Self, Error> {
        Self::prepare_with_entry::<0,0>(experiment, config, rows, outputs, false)
    }

    pub(super) fn prepare_candidate(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
    ) -> Result<Self, Error> {
        Self::prepare_with_entry::<0,0>(experiment, config, rows, outputs, true)
    }

    pub(super) fn prepare_raw_entry(experiment:&[u8],config:&[u8],rows:usize,outputs:usize)->Result<Self,Error> {
        Self::prepare_with_entry::<RAW_IMPORT_ENTRY_BYTES,RAW_IMPORT_ENTRY_WORK>(experiment,config,rows,outputs,false)
    }

    fn prepare_with_entry<const EXTRA_BYTES:usize,const EXTRA_WORK:u64>(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
        candidate_directory: bool,
    ) -> Result<Self, Error> {
        geometry_prepare_body!(
            experiment, config, rows, outputs, candidate_directory,
            EXTRA_BYTES, EXTRA_WORK,
            |original, experiment, limits, controller, root| {
                Ok(Self { original, experiment, limits, controller, root })
            }
        )
    }

    pub(in crate::replicated_decoder) fn original(&self) -> &OriginalSourcePlan {
        &self.original
    }

    pub(in crate::replicated_decoder) fn plan(&self) -> &DecoderPlan {
        self.original.plan()
    }

    // Only ingress (and its descendants) may consume this ownership capsule.
    pub(super) fn into_ingress(self) -> IngressParts {
        let Self { original, experiment, limits, controller, root } = self;
        (original, experiment, limits, controller, root)
    }
}

#[cfg(test)]
#[path = "source_geometry_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "source_geometry/legacy_compact_gate_tests.rs"]
mod legacy_compact_gate_tests;
