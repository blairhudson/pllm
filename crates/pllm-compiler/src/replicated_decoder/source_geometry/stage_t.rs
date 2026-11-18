use super::*;

enum StageTPhase { Fresh, Entered, Finished }

fn stage_t_bounds<E>(_: E) -> Error { Error::Bounds }
fn stage_t_binding<E>(_: E) -> Error { Error::Binding }

#[path = "stage_t/producer_census.rs"]
mod producer_census;
pub(crate) use producer_census::{T_INITIAL_SEED, T_SUCCESSOR_COMPLETE, T_TOKEN_PAYLOAD, COPY_WINDOW};
use producer_census::{T_TERMINAL_PAYLOAD, T_TOKEN_CHILD, MANIFEST_PAYLOAD, COLLECTION_PAYLOAD};

pub(in crate::replicated_decoder) struct StageTOwner {
    header: Option<RawHeaderStage>,
    experiment: Option<OwnedCharged<json::ImportedValue>>,
    successor: Option<original_source::PrepaidSuccessor>,
    phase: StageTPhase,
    initial: StageSOwner,
}

fn successor_error(_: original_source::Error) -> Error {
    Error::Binding
}

impl StageTOwner {
    const fn vacant() -> Self {
        Self { header: None, experiment: None, successor: None,
            phase: StageTPhase::Fresh, initial: StageSOwner::vacant() }
    }
    fn finish(&mut self) -> Result<(), Error> {
        if !matches!(self.phase, StageTPhase::Entered) {
            return Err(Error::Binding);
        }
        let _header = match self.header.as_ref() {
            Some(header) => header,
            None => return Err(Error::Binding),
        };
        let _experiment = match self.experiment.as_ref() {
            Some(experiment) => experiment,
            None => return Err(Error::Binding),
        };
        let admission = match self.initial.admission.as_ref() {
            Some(admission) => admission,
            None => return Err(Error::Binding),
        };
        let source = match self.initial.source.as_ref() {
            Some(source) => source,
            None => return Err(Error::Binding),
        };
        let _cover = match self.initial.cover.as_ref() {
            Some(cover) => cover,
            None => return Err(Error::Binding),
        };
        let _terminal = match self.initial.terminal.as_ref() {
            Some(terminal) => terminal,
            None => return Err(Error::Binding),
        };
        let successor = match self.successor.as_mut() {
            Some(successor) => successor,
            None => return Err(Error::Binding),
        };
        successor.spend(admission, source).map_err(successor_error)?;
        self.phase = StageTPhase::Finished;
        Ok(())
    }
}

define_stage_prepare!(prepare_stage_t, [], StageTOwner, [initial], new_stage_t,
    T_TERMINAL_PAYLOAD, prepare_bounds_t, prepare_binding_t,
    (budget,workload,user_source_cap,experiment,configuration,owner,terminal,root_charge,charge,
     attempt_charge,admission,phase,bytes,working,prepared,limits,storage,request,cover),
    [session: [u8;32], identity: [u8;32], composition: [u8;32],],
    [!matches!(owner.phase, StageTPhase::Fresh) ||],
    [|| owner.header.is_some() || owner.experiment.is_some() || owner.successor.is_some()],
    [owner.phase = StageTPhase::Entered;],
    [owner.experiment = Some(experiment);],
    [let experiment = match owner.experiment.as_ref() {
        Some(experiment) => experiment, None => return Err(Error::Binding),
    };], [experiment], [
        if session == [0;32] || identity == [0;32] || composition == [0;32] {
            return Err(Error::Binding);
        }
        if workload.batch != 1 { return Err(Error::Binding); }
        let rows = usize::try_from(workload.max_input_tokens).map_err(stage_t_bounds)?;
        let outputs = usize::try_from(workload.max_new_tokens).map_err(stage_t_bounds)?;
        let manifest_charge = budget.charge_external(MANIFEST_PAYLOAD).map_err(stage_t_bounds)?;
        let collection_charge = budget.charge_external(COLLECTION_PAYLOAD).map_err(stage_t_bounds)?;
        let used = budget.budget().used_bytes();
        if used > MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
        budget.budget().admit_peak(used).map_err(stage_t_bounds)?;
    ], [let bytes = bytes.checked_add(T_TOKEN_CHILD).ok_or(Error::Bounds)?;], [
        let peak = budget.budget().used_bytes().checked_add(COPY_WINDOW).ok_or(Error::Bounds)?;
        if peak > MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
        budget.budget().admit_peak(peak).map_err(stage_t_bounds)?;
    ], [
        original_source::consume_stage_t::<MAX_PROGRAM_BYTES>(admission, prepared, working,
            limits, request, cover, &mut owner.initial.source, &mut owner.successor)
            .map_err(stage_t_binding)?;
        let source = match owner.initial.source.as_ref() {
            Some(source) => source, None => return Err(Error::Binding),
        };
        let experiment = match owner.experiment.as_ref() {
            Some(experiment) => experiment, None => return Err(Error::Binding),
        };
        let header = original_source::build_stage_t_header(admission, source, experiment, budget,
            rows, outputs, session, identity, composition, manifest_charge, collection_charge)?;
        owner.header = Some(header);
        owner.finish()
    ]);

#[cfg(test)]
#[path = "stage_t/producer_tests.rs"]
mod producer_tests;

#[path = "stage_t/finish_census.rs"]
mod finish_census;

#[path = "stage_t/whole_composition.rs"]
mod whole_composition;

// Standalone ABI metadata only. No occurrence count, fee, payload or
// authority follows from these layouts. 'static is used solely for size aliases.
mod abi {
    use super::*;
    use original_source::{EarlyRequestCover, FundedRequestSource, PrepaidSuccessor, SourceAdmission};
    use std::{collections::TryReserveError, convert::Infallible, mem::{align_of, size_of},
        num::TryFromIntError, ops::ControlFlow};

    const fn slot<T>() -> [usize; 2] { [size_of::<T>(), align_of::<T>()] }
    const fn endpoints<T, X>() -> [[usize; 2]; 14] {
        [slot::<T>(), slot::<Option<T>>(), slot::<&T>(), slot::<&mut T>(),
            slot::<Option<&T>>(), slot::<Option<&mut T>>(), slot::<Result<T, X>>(),
            slot::<ControlFlow<Result<Infallible, X>, T>>(),
            slot::<Result<Infallible, X>>(), slot::<X>(), slot::<Option<X>>(),
            slot::<ControlFlow<Option<Infallible>, T>>(), slot::<Option<Infallible>>(),
            slot::<()>()]
    }

    pub(super) const T: [usize; 2] = slot::<StageTOwner>();
    pub(super) const H: [usize; 2] = slot::<RawHeaderStage>();
    pub(super) const T_FIELD_LAYOUTS: [[usize; 2]; 5] = [slot::<Option<RawHeaderStage>>(),
        slot::<Option<OwnedCharged<json::ImportedValue>>>(), slot::<Option<PrepaidSuccessor>>(),
        slot::<StageTPhase>(), slot::<StageSOwner>()];
    pub(super) const T_FIELDS: usize = original_source::fixed_sum(&[
        size_of::<Option<RawHeaderStage>>(), size_of::<Option<OwnedCharged<json::ImportedValue>>>(),
        size_of::<Option<PrepaidSuccessor>>(), size_of::<StageTPhase>(), size_of::<StageSOwner>(),
    ]);
    // RawHeaderStage fields remain private to their existing owner. These are
    // its declared operand types, not a mirror struct or a field-offset claim.
    pub(super) const H_FIELD_LAYOUTS: [[usize; 2]; 3] = [slot::<Manifest>(),
        slot::<OwnedExternalCharge>(), slot::<OwnedExternalCharge>()];
    pub(super) const H_FIELDS: usize = original_source::fixed_add(size_of::<Manifest>(),
        original_source::fixed_mul(2, size_of::<OwnedExternalCharge>()));
    pub(super) const OWNER_FIELDS_TUPLE: [usize; 2] = slot::<(Option<RawHeaderStage>,
        Option<OwnedCharged<json::ImportedValue>>, Option<PrepaidSuccessor>, StageTPhase, StageSOwner)>();
    pub(super) const HEADER_FIELDS_TUPLE: [usize; 2] = slot::<(Manifest, OwnedExternalCharge, OwnedExternalCharge)>();

    type PrepareArgs = (&'static OwnedBudget, DecoderWorkload, u64, &'static [u8],
        &'static [u8], [u8; 32], [u8; 32], [u8; 32], &'static mut StageTOwner);
    type BridgeArgs = (&'static SourceAdmission, &'static FundedRequestSource,
        &'static OwnedCharged<json::ImportedValue>, &'static OwnedBudget, usize, usize,
        [u8; 32], [u8; 32], [u8; 32], OwnedExternalCharge, OwnedExternalCharge);
    type HeaderArgs = (&'static OriginalSourcePlan, &'static OwnedCharged<json::ImportedValue>,
        &'static OwnedBudget, usize, usize, [u8; 32], [u8; 32], [u8; 32],
        OwnedExternalCharge, OwnedExternalCharge);
    type FinishArgs = (&'static mut StageTOwner,);
    pub(super) const PREPARE_ARGS: [usize; 2] = slot::<PrepareArgs>();
    pub(super) const BRIDGE_ARGS: [usize; 2] = slot::<BridgeArgs>();
    pub(super) const HEADER_ARGS: [usize; 2] = slot::<HeaderArgs>();
    pub(super) const FINISH_ARGS: [usize; 2] = slot::<FinishArgs>();

    pub(super) const T_ENDPOINTS: [[usize; 2]; 14] = endpoints::<StageTOwner, Error>();
    pub(super) const H_ENDPOINTS: [[usize; 2]; 14] = endpoints::<RawHeaderStage, Error>();
    pub(super) const EXPERIMENT_ENDPOINTS: [[usize; 2]; 14] = endpoints::<OwnedCharged<json::ImportedValue>, Error>();
    pub(super) const ADMISSION_ENDPOINTS: [[usize; 2]; 14] = endpoints::<SourceAdmission, Error>();
    pub(super) const COVER_ENDPOINTS: [[usize; 2]; 14] = endpoints::<EarlyRequestCover, Error>();
    pub(super) const CHARGE_ENDPOINTS: [[usize; 2]; 14] = endpoints::<OwnedExternalCharge, Error>();
    pub(super) const NATIVE_CHARGE_ENDPOINTS: [[usize; 2]; 14] = endpoints::<OwnedExternalCharge, pllm_garble::shared_allocation::Error>();
    pub(super) const UNIT_ENDPOINTS: [[usize; 2]; 14] = endpoints::<(), Error>();
    pub(super) const USIZE_ENDPOINTS: [[usize; 2]; 14] = endpoints::<usize, Error>();
    pub(super) const U64_ENDPOINTS: [[usize; 2]; 14] = endpoints::<u64, Error>();
    pub(super) const U32_ENDPOINTS: [[usize; 2]; 14] = endpoints::<u32, Error>();
    pub(super) const NATIVE_USIZE_ENDPOINTS: [[usize; 2]; 14] = endpoints::<usize, pllm_garble::shared_allocation::Error>();
    pub(super) const NATIVE_UNIT_ENDPOINTS: [[usize; 2]; 14] = endpoints::<(), pllm_garble::shared_allocation::Error>();
    pub(super) const CONVERSION_ENDPOINTS: [[usize; 2]; 14] = endpoints::<usize, TryFromIntError>();
    pub(super) const RESERVE_ENDPOINTS: [[usize; 2]; 14] = endpoints::<(), TryReserveError>();
}

#[cfg(test)]
mod tests {
    use super::*;
    use original_source::{EarlyRequestCover, FundedRequestSource, PrepaidSuccessor, SourceAdmission};
    use std::{collections::TryReserveError, convert::Infallible,
        mem::{align_of, align_of_val, size_of, size_of_val}, num::TryFromIntError, ops::ControlFlow};

    fn layout<T>() -> [usize; 2] { [size_of::<T>(), align_of::<T>()] }
    fn field<T>(_: fn(&StageTOwner) -> &T) -> [usize; 2] { layout::<T>() }

    #[test]
    fn stage_t_abi_owner_and_header_layouts() {
        let fields = [field(|v| &v.header), field(|v| &v.experiment), field(|v| &v.successor),
            field(|v| &v.phase), field(|v| &v.initial)];
        assert_eq!(abi::T_FIELD_LAYOUTS, fields);
        assert_eq!(abi::T_FIELDS, fields.into_iter().try_fold(0usize,
            |sum, [bytes, _]| sum.checked_add(bytes)).unwrap());
        assert_eq!(abi::T, layout::<StageTOwner>());
        assert_eq!(abi::H, layout::<RawHeaderStage>());
        // Header field projections are inaccessible here; do not widen them.
        // Independently sum the existing declared types, never infer struct ABI.
        let header = [layout::<Manifest>(), layout::<OwnedExternalCharge>(), layout::<OwnedExternalCharge>()];
        assert_eq!(abi::H_FIELD_LAYOUTS, header);
        assert_eq!(abi::H_FIELDS, header.into_iter().try_fold(0usize,
            |sum, [bytes, _]| sum.checked_add(bytes)).unwrap());
        assert_eq!(abi::OWNER_FIELDS_TUPLE, layout::<(Option<RawHeaderStage>,
            Option<OwnedCharged<json::ImportedValue>>, Option<PrepaidSuccessor>, StageTPhase, StageSOwner)>());
        assert_eq!(abi::HEADER_FIELDS_TUPLE, layout::<(Manifest, OwnedExternalCharge, OwnedExternalCharge)>());
        let none: Option<RawHeaderStage> = None;
        assert_eq!(abi::H_ENDPOINTS[1], [size_of_val(&none), align_of_val(&none)]);
        let phase = StageTPhase::Fresh;
        assert_eq!(fields[3], [size_of_val(&phase), align_of_val(&phase)]);
        let initial = StageSOwner::vacant();
        assert_eq!(fields[4], [size_of_val(&initial), align_of_val(&initial)]);
        // No whole/tuple/field-sum equality or legacy decimal baseline asserted.
    }

    #[test]
    fn stage_t_abi_argument_tuples() {
        // Independent concrete tuples: no production aliases, function items,
        // guessed pointer widths or planned-body occurrence witnesses.
        assert_eq!(abi::PREPARE_ARGS, layout::<(&OwnedBudget, DecoderWorkload, u64, &[u8], &[u8],
            [u8; 32], [u8; 32], [u8; 32], &mut StageTOwner)>());
        assert_eq!(abi::BRIDGE_ARGS, layout::<(&SourceAdmission, &FundedRequestSource,
            &OwnedCharged<json::ImportedValue>, &OwnedBudget, usize, usize,
            [u8; 32], [u8; 32], [u8; 32], OwnedExternalCharge, OwnedExternalCharge)>());
        assert_eq!(abi::HEADER_ARGS, layout::<(&OriginalSourcePlan, &OwnedCharged<json::ImportedValue>,
            &OwnedBudget, usize, usize, [u8; 32], [u8; 32], [u8; 32], OwnedExternalCharge, OwnedExternalCharge)>());
        assert_eq!(abi::FINISH_ARGS, layout::<(&mut StageTOwner,)>());
    }

    #[test]
    fn stage_t_abi_endpoint_families() {
        macro_rules! check {
            ($actual:expr, $t:ty, $x:ty) => { assert_eq!($actual, [
                layout::<$t>(), layout::<Option<$t>>(), layout::<&$t>(), layout::<&mut $t>(),
                layout::<Option<&$t>>(), layout::<Option<&mut $t>>(), layout::<Result<$t, $x>>(),
                layout::<ControlFlow<Result<Infallible, $x>, $t>>(), layout::<Result<Infallible, $x>>(),
                layout::<$x>(), layout::<Option<$x>>(), layout::<ControlFlow<Option<Infallible>, $t>>(),
                layout::<Option<Infallible>>(), layout::<()>()]); };
        }
        check!(abi::T_ENDPOINTS, StageTOwner, Error);
        check!(abi::H_ENDPOINTS, RawHeaderStage, Error);
        check!(abi::EXPERIMENT_ENDPOINTS, OwnedCharged<json::ImportedValue>, Error);
        check!(abi::ADMISSION_ENDPOINTS, SourceAdmission, Error);
        check!(abi::COVER_ENDPOINTS, EarlyRequestCover, Error);
        check!(abi::CHARGE_ENDPOINTS, OwnedExternalCharge, Error);
        check!(abi::NATIVE_CHARGE_ENDPOINTS, OwnedExternalCharge, pllm_garble::shared_allocation::Error);
        check!(abi::UNIT_ENDPOINTS, (), Error);
        check!(abi::USIZE_ENDPOINTS, usize, Error);
        check!(abi::U64_ENDPOINTS, u64, Error);
        check!(abi::U32_ENDPOINTS, u32, Error);
        check!(abi::NATIVE_USIZE_ENDPOINTS, usize, pllm_garble::shared_allocation::Error);
        check!(abi::NATIVE_UNIT_ENDPOINTS, (), pllm_garble::shared_allocation::Error);
        check!(abi::CONVERSION_ENDPOINTS, usize, TryFromIntError);
        check!(abi::RESERVE_ENDPOINTS, (), TryReserveError);
    }
}
