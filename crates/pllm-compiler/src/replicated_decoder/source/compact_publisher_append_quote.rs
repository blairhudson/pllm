//! Inactive complete-attempt composition. This is NOT a debit or admission API.
//!
//! Facts are unauthenticated observations. Query loops, including the payload's
//! 16384 possible norm failure candidates, need predecessor funding. Logical
//! inline union is not allocator/backing/RSS coverage. Production imports remain
//! unresolved: neither a layout nor a typed logical write closes today's String
//! writer lifecycle, directory, ingress, allocator or escaping caller lifetime.
//! Legacy domain remains present-compact only; typed also inventories the actual
//! absent-compact entry/checked/cancel branch. No synthetic Collection is formed.
//! Test builds measure instrumented owner layouts but price DEFAULT source
//! events only. diagnostic_profile separately records externally sponsored
//! hook/drop/callback endpoints; it is not a tariff, peak or admission quote.
//! AppendPath enumerates default source branches, not the injected hook fault.
//! Do not relabel RawFailure or Success/unwind as that exact before-offset cut.
use super::*;
use crate::original_source::OriginalSourcePlan;
use pllm_garble::shared_allocation::OwnedExternalCharge;
use crate::replicated_decoder::program::source_entry::ingress::SourceRecords;
use std::{convert::Infallible, mem::{align_of, size_of_val}, ops::ControlFlow};
use pllm_core::public_file::{PublicFileLogicalWork, PublicFileLifecycleLogicalQuote,
    public_file_lifecycle_logical_quote_v1, public_write_logical_quote_v1};
use crate::replicated_decoder::program::source_entry::snapshot_directory::{DirectoryLogicalCase,
    DirectoryInteriorLogicalQuote, directory_interior_logical_quote_v1};

type R<T> = Result<T, Error>;
type Residual = R<Infallible>;
type Flow<T> = ControlFlow<Residual, T>;
type Q<T> = Result<T, AppendQuoteError>;

// Sponsored sibling keeps provenance until its ONE ingress boundary mapper.
// These facets describe missing owner suppliers, not fabricated contracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) enum AppendGate {
    Header, Directory, Census, Build, Disk, QueryLookup, QueryObservation,
    Apply, PublicCancel, ExperimentRetain,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) enum AppendFacet {
    HeaderReservePartialDrop, ActivationJsonLookup, PathFactoryPartialDrop,
    LastHandle, AttributeComparison, ShapesKnownMapStringError,
    CoreBackingStringError, CollectionPartialDrop, DiskBacking,
    RegistryComparisonClear, PendingObservationRetirement,
    ScannerBacking, WriterCreateBacking, WriterFinishBacking,
    ExactZeroBacking, KeyShapeBacking, NormRetirement, SnapshotRetirement,
    ResidentBacking, PublicRetirement, ImportedJsonOwnerRetirement,
}
#[derive(Debug)]
pub(in crate::replicated_decoder) enum AppendFailure {
    Native(Error),
    Refused { gate: AppendGate, import: Import, facet: AppendFacet },
}
impl From<Error> for AppendFailure {
    fn from(error: Error) -> Self { Self::Native(error) }
}
impl From<AppendQuoteError> for AppendFailure {
    fn from(error: AppendQuoteError) -> Self { append_quote_failure(error) }
}
pub(in crate::replicated_decoder) fn append_boundary_error(error: AppendFailure) -> Error {
    match error { AppendFailure::Native(error) => error, AppendFailure::Refused { .. } => Error::Bounds }
}
pub(super) fn append_quote_failure(error: AppendQuoteError) -> AppendFailure {
    match error {
        AppendQuoteError::Bounds | AppendQuoteError::Inconsistent(_) => AppendFailure::Native(Error::Bounds),
        AppendQuoteError::Unresolved(import) => AppendFailure::Refused {
            gate: AppendGate::QueryObservation, import, facet: AppendFacet::ResidentBacking,
        },
    }
}

// Each call belongs BEFORE the corresponding owner/walk, including cleanup of
// a partially initialized owner. No test fixture can supply this production API.
pub(in crate::replicated_decoder) fn append_external(
    gate: AppendGate, import: Import, facet: AppendFacet,
) -> Result<(), AppendFailure> {
    Err(AppendFailure::Refused { gate, import, facet })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct SeededAdmission {
    pub measured: AppendAdmission,
    pub apply_control_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct AppendFixedGroup {
    pub calls: usize,
    pub controls: usize,
    pub bytes: usize,
    pub retained: usize,
    pub peak: usize,
}
const fn fixed_group<A, T, E>(calls: usize, controls: usize, retained: usize) -> AppendFixedGroup {
    use crate::original_source::{fixed_add as a, fixed_mul as m};
    let bytes = a(m(2, size_of::<A>()), a(m(2, size_of::<Result<T,E>>()),
        a(size_of::<ControlFlow<Result<Infallible,E>,T>>(), size_of::<Result<Infallible,E>>())));
    AppendFixedGroup { calls, controls, bytes, retained, peak: a(bytes, retained) }
}
pub(in crate::replicated_decoder) const fn append_group_work(group: AppendFixedGroup) -> u64 {
    use crate::original_source::{fixed_add as a, fixed_mul as m, fixed_u64};
    fixed_u64(a(a(group.calls, group.controls),
        m(m(2, group.bytes), a(a(group.calls,group.controls),1))))
}

// Factory ITEM reference, not a coerced pointer and not an evaluated closure.
// Static operands constrain inference only; runtime loans remain frame-local.
const fn seeded_factory_layout<F,C,U,A>(_: &F) -> [AppendFixedGroup; 5]
where
    F: Fn(&'static str, usize, &'static [u8]) -> (C,U,A),
    C: for<'s,'m> FnOnce(&'s Collection,&'m Manifest) -> R<QueryDimensions>,
    U: for<'s,'m> FnOnce(&'s Collection,&'m Manifest,QueryDimensions)
        -> Result<SeededAdmission,AppendFailure>,
    A: for<'s,'r,'o> FnOnce(&'s mut Collection,SourceRecords<'r>,&'o OriginalSourcePlan) -> R<()>,
{
    use crate::original_source::{fixed_add as a, fixed_mul as m};
    [
        fixed_group::<(&'static str,usize,&'static [u8]),(C,U,A),AppendFailure>(1,1,
            a(m(4,size_of::<F>()),a(size_of::<(C,U,A)>(),align_of::<(C,U,A)>()))),
        fixed_group::<(&'static Collection,&'static Manifest),QueryDimensions,Error>(1,1,m(4,size_of::<C>())),
        fixed_group::<(&'static Collection,&'static Manifest,QueryDimensions),SeededAdmission,AppendFailure>(1,1,m(4,size_of::<U>())),
        fixed_group::<(&'static mut Collection,SourceRecords<'static>,&'static OriginalSourcePlan),(),Error>(1,1,m(4,size_of::<A>())),
        fixed_group::<(&'static mut std::slice::Iter<'static,(&'static str,usize,&'static [u8])>,),
            Option<&'static (&'static str,usize,&'static [u8])>,AppendFailure>(3,4,0),
    ]
}
pub(in crate::replicated_decoder) const APPEND_FACTORY_GROUPS: [AppendFixedGroup;5] =
    seeded_factory_layout(&seeded_callbacks);
// Fixed entry includes next/end dispatch, attempt install, factory, header
// identities/baseline, capture-recipe evaluation and first resize/debit refusal.
// The collection identity itself is in the capture envelope, not an entry gate.
pub(in crate::replicated_decoder) const APPEND_ENTRY_GROUPS: [AppendFixedGroup;4] = [
    fixed_group::<(&'static Collection,&'static Manifest),QueryDimensions,Error>(21,10,0),
    // Two additional row helpers/constructors and two reduction advances;
    // their Try, row placement and reduction controls stay prepaid.
    fixed_group::<([BoundedRow;10],BoundedEnvelope),BoundedEnvelope,AppendFailure>(23,24,0),
    fixed_group::<(&'static OriginalSourcePlan,&'static mut OwnedExternalCharge,usize,u64),(),Error>(19,13,0),
    fixed_group::<(usize,usize),usize,Error>(8,8,0),
];
const fn entry_sum() -> u64 {
    let mut work=0u64;
    let mut i=0;
    while i<APPEND_FACTORY_GROUPS.len()+APPEND_ENTRY_GROUPS.len() {
        let group=if i<5 {APPEND_FACTORY_GROUPS[i]} else {APPEND_ENTRY_GROUPS[i-5]};
        work=match work.checked_add(append_group_work(group)) {Some(n)=>n,None=>panic!("append entry work overflow")};
        i+=1;
    }
    work
}
pub(in crate::replicated_decoder) const APPEND_ENTRY_WORK: u64 = entry_sum();

const fn build_factory_layout<F,B>(_: &F) -> [AppendFixedGroup;4]
where
    F: Fn(Arc<dyn pllm_core::public_file::SnapshotDirectory>,OwnedBudget,usize,usize,usize) -> B,
    B: for<'o,'r> FnOnce(&'o OriginalSourcePlan,SourceRecords<'r>) -> R<Collection>,
{
    use crate::original_source::{fixed_add as a,fixed_mul as m};
    [fixed_group::<(Arc<dyn pllm_core::public_file::SnapshotDirectory>,OwnedBudget,usize,usize,usize),B,Error>(1,1,
        a(m(4,size_of::<F>()),m(4,size_of::<B>()))),
     fixed_group::<(&'static OriginalSourcePlan,SourceRecords<'static>),Collection,Error>(1,1,0),
     fixed_group::<(&'static pllm_models::DecoderPlan,WeightMode),
        (BTreeMap<String,Vec<usize>>,usize),String>(1,1,
            size_of::<BTreeMap<String,usize>>()),
     fixed_group::<(),usize,String>(2,2,0)]
}
pub(in crate::replicated_decoder) const APPEND_BUILD_GROUPS:[AppendFixedGroup;4]=
    build_factory_layout(&seeded_build_factory);

// Dormant arithmetic descriptor. The independent five-row reducer below
// remains unchanged. Fitting this domain establishes no funding.
mod census_descriptor {
    use super::{fixed_group, Error};
    use crate::original_source::fixed_u64;
    use std::mem::size_of;

    pub(super) type CensusAdvance<'a> = &'a mut std::slice::Iter<'a, pllm_models::ModelOperation>;
    pub(super) type CensusNext<'a> = Option<&'a pllm_models::ModelOperation>;
    pub(super) type CensusShape<'a> = (&'a str, &'a Vec<u64>);
    pub(super) type CensusAttr<'a> = (&'a serde_json::Value, &'a str);
    pub(super) type CensusAttrResult<'a> = Option<&'a serde_json::Value>;

    pub(super) const FIXED_BYTES: usize = fixed_group::<(usize, usize), usize, Error>(0, 0, 0).bytes;
    pub(super) const ADVANCE_BYTES: usize = 2 * size_of::<CensusAdvance<'static>>()
        + 2 * size_of::<CensusNext<'static>>();
    pub(super) const SHAPE_BYTES: usize = fixed_group::<CensusShape<'static>, usize, Error>(0, 0, 0).bytes;
    pub(super) const ATTR_BYTES: usize =
        fixed_group::<CensusAttr<'static>, CensusAttrResult<'static>, Error>(0, 0, 0).bytes;

    // Row work is (calls + controls) + 2*bytes*(calls + controls + 1).
    // Capture/acquire and the terminal advance form the base; each item adds
    // one advance, one shape row, and two attribute rows. Inline never scales.
    pub(super) const BASE: u64 = 101 + 202 * fixed_u64(FIXED_BYTES) + 6 * fixed_u64(ADVANCE_BYTES);
    pub(super) const SLOPE: u64 = 36 + 6 * fixed_u64(ADVANCE_BYTES)
        + 38 * fixed_u64(SHAPE_BYTES) + 36 * fixed_u64(ATTR_BYTES);
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) const INLINE: usize = 2 * FIXED_BYTES + ADVANCE_BYTES + SHAPE_BYTES + ATTR_BYTES;

    // The original first debit computes 256*(count+1)^2 + 2*count in usize,
    // then converts to u64. Check both sides of its arithmetic boundary in
    // wider arithmetic. All original intermediates are nonnegative and no
    // greater than the total, which is strictly increasing with count.
    const FIRST_BITS: u32 = if usize::BITS < u64::BITS { usize::BITS } else { u64::BITS };
    pub(super) const LAST_COUNT: usize = (1usize << ((FIRST_BITS - 8) / 2)) - 2;
    const fn first_census_wide(count: usize) -> u128 {
        let n = count as u128;
        256 * (n + 1) * (n + 1) + 2 * n
    }
    const _: () = {
        let first_limit = (1u128 << FIRST_BITS) - 1;
        assert!(first_census_wide(LAST_COUNT) <= first_limit);
        assert!(first_census_wide(LAST_COUNT + 1) > first_limit);
        // Typed endpoint evaluation proves the monotone affine work fits u64.
        const LAST_WORK: u64 = BASE + SLOPE * fixed_u64(LAST_COUNT);
        assert!(LAST_WORK >= BASE);
    };
}

// Disconnected test-only candidate for the census's two literal get sites.
// Header operations cover prefill (and other graphs); entries cover all JSON
// members (and array elements). These are authenticated upper bounds, not H
// discovered by traversing op.attributes. Overcounting is deliberate.
//
// BLOCKER: neither this header access nor checked quotation/debit controls have
// a predecessor source-row/seed join. Header destruction on quote/debit refusal
// also needs its owner-qualified retirement contract. The literal leaf excludes
// all three obligations. Do not substitute this witness for append_external.
#[cfg(test)]
fn seeded_census_attribute_header_quote(original: &OriginalSourcePlan) -> Q<u64> {
    let header = original.header();
    seeded_census_attribute_formula(header.operations(), header.entries())
}

#[cfg(test)]
fn seeded_census_attribute_formula(objects: usize, members: usize) -> Q<u64> {
    crate::replicated_decoder::experiment_observation_lookup_quote::quote_literal_gets_only(
        objects as u128, members as u128, 2, 10,
    ).map_err(|_| AppendQuoteError::Bounds)
}

pub(super) fn seeded_census_envelope(count:usize) -> Result<BoundedEnvelope,AppendFailure> {
    // Evaluated under seed before the first op walk. Each op's two attributes,
    // ID/output-shape lengths, width/record totals, next acquisition and terminal
    // advance are purchased here, not by counts learned from the walk itself.
    reduce_bounded_rows([
        bounded_row::<(usize,usize),usize>(BoundedRowKey::CaptureRecipe,18,12,1)?,
        bounded_plain_row::<&mut std::slice::Iter<'_,pllm_models::ModelOperation>,
            Option<&pllm_models::ModelOperation>>(BoundedRowKey::ShapeAdvance,1,1,advances(count)?)?,
        bounded_row::<(&str,&Vec<u64>),usize>(BoundedRowKey::ShapeItem,12,6,count)?,
        bounded_checked_row::<(&serde_json::Value,&str),
            Option<&serde_json::Value>,Error>(BoundedRowKey::RequestItem,4,4,times(2,count)?)?,
        bounded_row::<(usize,usize),usize>(BoundedRowKey::AcquisitionPeaks,47,22,1)?,
    ]).map_err(append_quote_failure)
}

pub(super) fn seeded_build_envelope(count:usize,records:usize,max_id:usize,names:usize,width:usize)
    -> Result<BoundedEnvelope,AppendFailure>
{
    // Source shapes/known maps, reverse requests and gamma keys retain distinct
    // owners. No missing allocator/retirement supplier is filled by these rows.
    let fixed=APPEND_BUILD_GROUPS.into_iter().try_fold(BoundedEnvelope {work:0,inline_bytes:0},|out,g| {
        Ok::<_,AppendFailure>(BoundedEnvelope {
            work:out.work.checked_add(append_group_work(g)).ok_or(Error::Bounds)?,
            inline_bytes:out.inline_bytes.checked_add(g.peak).ok_or(Error::Bounds)?,
        })
    })?;
    let dynamic=reduce_bounded_rows([
        bounded_row::<(&str,usize),usize>(BoundedRowKey::ShapeItem,32,16,advances(count)?)?,
        bounded_row::<(&str,usize),usize>(BoundedRowKey::KeyComparison,4,2,times(count,advances(max_id)?)?)?,
        bounded_row::<(&String,&Vec<usize>),usize>(BoundedRowKey::RankItem,8,4,times(advances(records)?,3)?)?,
        bounded_row::<(&str,usize),String>(BoundedRowKey::KeyCopy,4,3,advances(names)?)?,
        bounded_row::<(usize,usize),usize>(BoundedRowKey::ApplyControl,18,12,advances(width)?)?,
        bounded_row::<(SourceCollector<Collection>,usize),SourceCollector<Collection>>(BoundedRowKey::AcquisitionHeaders,9,9,1)?,
    ]).map_err(append_quote_failure)?;
    Ok(BoundedEnvelope {work:add(fixed.work,dynamic.work)?,inline_bytes:plus(fixed.inline_bytes,dynamic.inline_bytes)?})
}

pub(super) fn append_disk_backing(demand:usize) -> Result<(),AppendFailure> {
    // Actual words*20 demand is an operand to the missing external obligation.
    // No conversion to resident byte credit, no caller-selected success scalar.
    let _actual_demand=demand;
    append_external(AppendGate::Disk,Import::ResidentCapacity,AppendFacet::DiskBacking)
}

pub(super) fn seeded_apply_control_bytes() -> Result<usize,AppendFailure> {
    // Disjoint from bounded_apply_local.inline_bytes, which is already assigned
    // ONCE to append_acquisition_peaks. New staged receipts/import controls and
    // successor admission arguments belong to the controller, not M/C.
    [size_of::<SeededAdmission>(), size_of::<Result<SeededAdmission,AppendFailure>>(),
        size_of::<ControlFlow<Result<Infallible,AppendFailure>,SeededAdmission>>(),
        size_of::<AppendFailure>(), size_of::<(AppendGate,Import,AppendFacet)>(),
        size_of::<(usize,usize,u64)>(), size_of::<Result<(),Error>>(),
        size_of::<ControlFlow<Result<Infallible,Error>,()>>()]
        .into_iter().try_fold(0usize, |sum,n| sum.checked_add(n).ok_or(Error::Bounds.into()))
}

fn seeded_abi<F,A,T,E>(_:&F,key:BoundedRowKey)->Q<BoundedRow> {
    let mut row=bounded_checked_row::<A,T,E>(key,1,1,1)?;
    row.bytes=plus(row.bytes,times(4,size_of::<F>())?)?;
    Ok(row)
}

pub(in crate::replicated_decoder) fn seeded_capture_envelope<C,U,A>(capture: &C, query: &U, apply: &A)
    -> Result<BoundedEnvelope,AppendFailure>
where
    C: for<'s,'m> FnOnce(&'s Collection,&'m Manifest) -> R<QueryDimensions>,
    U: for<'s,'m> FnOnce(&'s Collection,&'m Manifest,QueryDimensions) -> Result<SeededAdmission,AppendFailure>,
    A: for<'s,'r,'o> FnOnce(&'s mut Collection,SourceRecords<'r>,&'o OriginalSourcePlan) -> R<()>,
{
    // Wentry pays evaluation of these ten descriptors and reduction, not the
    // debit they compute. No diagnostic Vec or unresolved synthetic join.
    reduce_bounded_rows([
        bounded_plain_row::<(&str,usize,&[u8]),(C,U,A)>(BoundedRowKey::Factory,1,1,1)?,
        seeded_abi::<C,(&Collection,&Manifest),QueryDimensions,Error>(capture,BoundedRowKey::CaptureInvoke)?,
        seeded_abi::<U,(&Collection,&Manifest,QueryDimensions),SeededAdmission,AppendFailure>(query,BoundedRowKey::QueryInvoke)?,
        seeded_abi::<A,(&mut Collection,SourceRecords<'_>,&OriginalSourcePlan),(),Error>(apply,BoundedRowKey::ApplyWaiting)?,
        // Post-debit payload Option/Retired Try, root/original comparison and
        // Binding conversion. Typed phase return slots are retained by ingress.
        bounded_row::<(&Option<Collection>,&Collection,&OriginalSourcePlan,bool),&Collection>(
            BoundedRowKey::CollectionIdentity,9,4,1)?,
        bounded_row::<(&Collection,&Manifest,&str,&[u8]),QueryDimensions>(BoundedRowKey::Dimensions,1,23,1)?,
        bounded_row::<QueryDimensions,()>(BoundedRowKey::Preflight,19,10,1)?,
        capture_lookup_row()?,
        capture_lengths_row()?,
        bounded_checked_row::<([BoundedRow;32],[BoundedRow;8],BoundedEnvelope,(usize,usize,usize)),BoundedEnvelope,AppendFailure>(
            BoundedRowKey::CaptureRecipe,40,46,1)?,
    ]).map_err(append_quote_failure)
}

pub(in crate::replicated_decoder) fn seeded_query_envelope<U,A>(query: &U, apply: &A, dimensions: QueryDimensions)
    -> Result<BoundedEnvelope,AppendFailure>
where
    U: for<'s,'m> FnOnce(&'s Collection,&'m Manifest,QueryDimensions) -> Result<SeededAdmission,AppendFailure>,
    A: for<'s,'r,'o> FnOnce(&'s mut Collection,SourceRecords<'r>,&'o OriginalSourcePlan) -> R<()>,
{
    let mut local=reduce_bounded_rows(bounded_query_rows(dimensions).map_err(append_quote_failure)?)
        .map_err(append_quote_failure)?;
    let waiting=reduce_bounded_rows([
        seeded_abi::<U,(&Collection,&Manifest,QueryDimensions),SeededAdmission,AppendFailure>(query,BoundedRowKey::QueryInvoke).map_err(append_quote_failure)?,
        seeded_abi::<A,(&mut Collection,SourceRecords<'_>,&OriginalSourcePlan),(),Error>(apply,BoundedRowKey::ApplyWaiting).map_err(append_quote_failure)?,
        // Only local qualifier call/Try/return slots. No imported registry
        // comparison, pending observation or cleanup work is supplied here.
        bounded_checked_row::<(AppendGate,Import,AppendFacet),(),AppendFailure>(BoundedRowKey::RegistryQualifier,3,2,1)?,
        bounded_checked_row::<(AppendGate,Import,AppendFacet),(),AppendFailure>(BoundedRowKey::ObservationQualifier,3,2,1)?,
        // Shared geometry/baseline rows still buy the ordinary statement work.
        // Add the seeded native-error conversion and typed caller receipt/Try.
        bounded_checked_row::<(Error,Residual),SelectedAppend,AppendFailure>(BoundedRowKey::SeededSelectionTry,3,3,1)?,
        bounded_checked_row::<(Error,Residual),PayloadBaselines,AppendFailure>(BoundedRowKey::SeededBaselineTry,3,3,1)?,
        bounded_checked_row::<(AppendGate,Import,AppendFacet),(),AppendFailure>(BoundedRowKey::ApplyControl,18,18,1).map_err(append_quote_failure)?,
        bounded_checked_row::<(usize,usize,u64),(),Error>(BoundedRowKey::AcquisitionPeaks,31,19,1).map_err(append_quote_failure)?,
    ]).map_err(append_quote_failure)?;
    local.work=add(local.work,waiting.work).map_err(append_quote_failure)?;
    local.inline_bytes=plus(local.inline_bytes,waiting.inline_bytes).map_err(append_quote_failure)?;
    Ok(local)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) enum AppendQuoteError {
    Bounds,
    Inconsistent(&'static str),
    Unresolved(Import),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) enum Import {
    // Body/ABI contracts must come from these owners; never infer from layouts.
    IngressPhase, IngressAdmission, CollectorAttemptDrop, IngressCallableAbi,
    OriginalPrepay, ChargeResizePeak,
    ScannerPremises, WriterCreationStringBody, WriterFinishStringBody,
    ActualDirectoryBody, PendingRemainingRetirement, LastDirectoryArc,
    VecZeroAllocator, CloneStringAllocator, NormConstructFinishRetire,
    RegistryLookupInsertClear, SnapshotVecGrowthDrop, NativeErrorDisplay,
    CollectionAndManifestDrop, EscapedStringConsumer,
    PredecessorQueryAndDebit, ResidentCapacity, PublicCancelRetirement,
    // Typed sibling has no String lifecycle/Display import. Native creation,
    // observation and destruction obligations remain unresolved in their place.
    TypedWriterCreationBody, TypedWriterFinishBody,
}
const IMPORTS: [Import; 23] = [
    Import::IngressPhase, Import::IngressAdmission, Import::CollectorAttemptDrop,
    Import::IngressCallableAbi, Import::OriginalPrepay, Import::ChargeResizePeak,
    Import::ScannerPremises, Import::WriterCreationStringBody,
    Import::WriterFinishStringBody, Import::ActualDirectoryBody,
    Import::PendingRemainingRetirement, Import::LastDirectoryArc,
    Import::VecZeroAllocator, Import::CloneStringAllocator,
    Import::NormConstructFinishRetire, Import::RegistryLookupInsertClear,
    Import::SnapshotVecGrowthDrop, Import::NativeErrorDisplay,
    Import::CollectionAndManifestDrop, Import::EscapedStringConsumer,
    Import::PredecessorQueryAndDebit, Import::ResidentCapacity, Import::PublicCancelRetirement,
];

// No Default, no production constructor for a closed import. Future owner joins
// must supply actual body AND callable AND capacity/lifetime contracts here.
#[derive(Clone, Copy)]
enum Contract {
    Unresolved,
    #[cfg(test)]
    Synthetic { original: u64, work: u64, backing: usize, escaped_capacity: usize },
}
struct Dependencies { entries: Vec<(Import, Contract)> }

// Fixed requirement reduction for the dormant real query/phase, NOT the Vec
// diagnostic inventory above. No production closed constructor or caller costs.
// The exact 21 typed requirements remain named even where exact acquisitions
// replace the ordinary Vec/clone/growth sites. Their owner work/destruction and
// native backing/lifetime contracts have not thereby become zero.
const BOUNDED_REQUIREMENTS: [Import; 21] = [
    Import::PredecessorQueryAndDebit, Import::IngressPhase, Import::IngressAdmission,
    Import::CollectorAttemptDrop, Import::IngressCallableAbi, Import::OriginalPrepay,
    Import::ChargeResizePeak, Import::ScannerPremises, Import::TypedWriterCreationBody,
    Import::TypedWriterFinishBody, Import::ActualDirectoryBody,
    Import::PendingRemainingRetirement, Import::LastDirectoryArc,
    Import::VecZeroAllocator, Import::CloneStringAllocator, Import::NormConstructFinishRetire,
    Import::RegistryLookupInsertClear, Import::SnapshotVecGrowthDrop,
    Import::CollectionAndManifestDrop, Import::ResidentCapacity, Import::PublicCancelRetirement,
];
const PREFIX_REQUIREMENTS: [usize; 6] = [0, 1, 3, 4, 5, 6];
const APPLY_REQUIREMENTS: [usize; 15] = [2, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];

// Ownership/source census, NOT a successful contract array. Private entries
// identify the real lexical debit/guard; external entries remain refused at
// their pre-call gates. Public cancel has no caller in the exclusive loop.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum SeededRequirementOwner { Predecessor, Phase, Admission, Attempt, Factory, Original,
    Charge, External(AppendGate,AppendFacet), HeldPublic }
const SEEDED_REQUIREMENT_OWNERS:[(Import,SeededRequirementOwner);21]=[
    (Import::PredecessorQueryAndDebit,SeededRequirementOwner::Predecessor),
    (Import::IngressPhase,SeededRequirementOwner::Phase),
    (Import::IngressAdmission,SeededRequirementOwner::Admission),
    (Import::CollectorAttemptDrop,SeededRequirementOwner::Attempt),
    (Import::IngressCallableAbi,SeededRequirementOwner::Factory),
    (Import::OriginalPrepay,SeededRequirementOwner::Original),
    (Import::ChargeResizePeak,SeededRequirementOwner::Charge),
    (Import::ScannerPremises,SeededRequirementOwner::External(AppendGate::Apply,AppendFacet::ScannerBacking)),
    (Import::TypedWriterCreationBody,SeededRequirementOwner::External(AppendGate::Apply,AppendFacet::WriterCreateBacking)),
    (Import::TypedWriterFinishBody,SeededRequirementOwner::External(AppendGate::Apply,AppendFacet::WriterFinishBacking)),
    (Import::ActualDirectoryBody,SeededRequirementOwner::External(AppendGate::Directory,AppendFacet::PathFactoryPartialDrop)),
    (Import::PendingRemainingRetirement,SeededRequirementOwner::External(AppendGate::QueryObservation,AppendFacet::PendingObservationRetirement)),
    (Import::LastDirectoryArc,SeededRequirementOwner::External(AppendGate::Directory,AppendFacet::LastHandle)),
    (Import::VecZeroAllocator,SeededRequirementOwner::External(AppendGate::Apply,AppendFacet::ExactZeroBacking)),
    (Import::CloneStringAllocator,SeededRequirementOwner::External(AppendGate::Build,AppendFacet::ShapesKnownMapStringError)),
    (Import::NormConstructFinishRetire,SeededRequirementOwner::External(AppendGate::Apply,AppendFacet::NormRetirement)),
    (Import::RegistryLookupInsertClear,SeededRequirementOwner::External(AppendGate::QueryLookup,AppendFacet::RegistryComparisonClear)),
    (Import::SnapshotVecGrowthDrop,SeededRequirementOwner::External(AppendGate::Apply,AppendFacet::SnapshotRetirement)),
    (Import::CollectionAndManifestDrop,SeededRequirementOwner::External(AppendGate::Build,AppendFacet::CollectionPartialDrop)),
    (Import::ResidentCapacity,SeededRequirementOwner::External(AppendGate::Build,AppendFacet::ResidentBacking)),
    (Import::PublicCancelRetirement,SeededRequirementOwner::HeldPublic),
];

pub(in crate::replicated_decoder) struct BoundedContracts {
    entries: [Contract; 21],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct BoundedContribution {
    pub work: u64,
    pub manifest_bytes: usize,
    pub collection_bytes: usize,
    pub control_bytes: usize,
}

impl BoundedContracts {
    pub(in crate::replicated_decoder) const fn unresolved() -> Self {
        Self { entries: [Contract::Unresolved; 21] }
    }

    // Source-local join preserves WHICH requirement refused. A layout/local
    // total can never be projected into a successful complete contribution.
    fn reduce(&self, indices: &[usize]) -> Q<BoundedContribution> {
        let mut total = BoundedContribution::default();
        for &index in indices {
            let id = *BOUNDED_REQUIREMENTS.get(index).ok_or(AppendQuoteError::Bounds)?;
            match self.entries.get(index).ok_or(AppendQuoteError::Bounds)? {
                Contract::Unresolved => return Err(AppendQuoteError::Unresolved(id)),
                #[cfg(test)]
                Contract::Synthetic { work, backing, escaped_capacity, .. } => {
                    // Arithmetic fixture only, never authority or an identity
                    // comparison. Actual header/root identity is checked in phase.
                    total.work = add(total.work, *work)?;
                    if indices == PREFIX_REQUIREMENTS.as_slice() {
                        total.control_bytes = plus(total.control_bytes, *backing)?;
                    } else {
                        total.collection_bytes = plus(total.collection_bytes, *backing)?;
                    }
                    total.control_bytes = plus(total.control_bytes, *escaped_capacity)?;
                }
            }
        }
        Ok(total)
    }

    pub(in crate::replicated_decoder) fn prefix_requirements(&self) -> Q<BoundedContribution> {
        self.reduce(&PREFIX_REQUIREMENTS)
    }
    pub(in crate::replicated_decoder) fn apply_requirements(&self) -> Q<BoundedContribution> {
        self.reduce(&APPLY_REQUIREMENTS)
    }
    #[cfg(test)]
    pub(in crate::replicated_decoder) fn synthetic_arithmetic_only() -> Self {
        Self { entries: [Contract::Synthetic {
            original: 0, work: 1, backing: 1, escaped_capacity: 1,
        }; 21] }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct BoundedEnvelope {
    pub work: u64,
    pub inline_bytes: usize,
}

// Owner-local nonallocating source-row vocabulary. Typed actual/formal tuples
// retain padding; neither F nor its argument tuple is reconstructed from a sum
// of captured reference sizes. K/V/P use the existing ExpressionRow convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundedRowKey {
    Factory, CaptureInvoke, QueryInvoke, ApplyWaiting, Dimensions, Preflight,
    CaptureRecipe, CaptureSelectedLookup, CaptureSelectedLengths,
    ShapeDriver, RequestDriver, GammaDriver, TensorDriver, NormValidationDriver, NormPayloadDriver,
    ShapeAdvance, ShapeItem, RequestAdvance, RequestItem, GammaAdvance, GammaItem,
    TensorAdvance, TensorItem, NormValidationAdvance, NormValidationItem,
    NormPayloadAdvance, NormPayloadItem, RankAdvance, RankItem, KeyComparison,
    PendingObservation, AdapterObservation, CoreObservation, SelectedGeometry, BaselineFinish, AcquisitionPeaks,
    GammaInitialize, GammaInitializeAdvance, KeyCopy, KeyCopyAdvance, Utf8Validation,
    ShapeCopy, ShapeCopyAdvance, AcquisitionHeaders, SnapshotAdvance, SnapshotMove,
    GammaMap, GammaMapper, GammaTry, GammaResidual,
    KeyMap, KeyMapper, KeyTry, KeyResidual,
    ShapeMap, ShapeMapper, ShapeTry, ShapeResidual,
    Utf8Map, Utf8Mapper, Utf8Dispose, Utf8Return, Utf8Try, Utf8Residual,
    ApplyControl, ApplyRecipeMap, ApplyRecipeMapper, ApplyRecipeTry, ApplyRecipeResidual,
    CollectionIdentity, RegistryQualifier, ObservationQualifier, SeededSelectionTry, SeededBaselineTry,
    SecondRegistryGet, SecondRegistryCopied, SecondRegistryContains,
    SealConstruct, SealPhaseDispatch, SealWait, SealConsume,
    SealIdsLen, SealIdsMismatch, SealShapesLen, SealCursorMismatch, SealOffsetNonzero, SealBinding,
    SealIdsIter, SealPredicateFactory, SealAny, SealPredicateInvoke,
    SealIdLoad, SealIdCast, SealVocabularyRead, SealVocabularyCompare, SealVocabularyGuard,
    SealSnapshotsLen, SealSnapshotShapesLen, SealSnapshotLengthsMismatch, SealSnapshotBinding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BoundedRow {
    key: BoundedRowKey,
    calls: usize,
    controls: usize,
    repetitions: usize,
    bytes: usize,
}

fn bounded_row<A, T>(key: BoundedRowKey, calls: usize, controls: usize,
    repetitions: usize) -> Q<BoundedRow>
{
    bounded_checked_row::<A, T, Error>(key, calls, controls, repetitions)
}
fn bounded_checked_row<A, T, E>(key: BoundedRowKey, calls: usize, controls: usize,
    repetitions: usize) -> Q<BoundedRow>
{
    // Call arguments/results at actual AND formal/receipt boundaries, plus Try
    // branch/residual conversion. Controls retain both Result and Flow variants.
    let bytes = plus(times(2, size_of::<A>())?, times(2, size_of::<Result<T, E>>())?)?;
    let bytes = plus(bytes, plus(size_of::<ControlFlow<Result<Infallible, E>, T>>(),
        size_of::<Result<Infallible, E>>())?)?;
    Ok(BoundedRow { key, calls, controls, repetitions, bytes })
}

fn bounded_abi<F, A, T>(same_callable: &F, key: BoundedRowKey) -> Q<BoundedRow> {
    let mut row = bounded_row::<A, T>(key, 1, 1, 1)?;
    // FnOnce moved self at actual/formal, waiting and consumed/drop endpoint.
    // Alignment is observed from this same F; it is not converted to payload.
    let _alignment = std::mem::align_of_val(same_callable);
    row.bytes = plus(row.bytes, times(4, size_of_val(same_callable))?)?;
    Ok(row)
}

fn bounded_plain_row<A, T>(key: BoundedRowKey, calls: usize, controls: usize,
    repetitions: usize) -> Q<BoundedRow>
{
    Ok(BoundedRow { key, calls, controls, repetitions,
        bytes: plus(times(2, size_of::<A>())?, times(2, size_of::<T>())?)? })
}

fn bounded_factory<C, U, A>(_: &C, _: &U, _: &A) -> Q<BoundedRow> {
    // Whole actual factory argument tuple and whole returned tuple (padding
    // retained), not a hand-added capture-size approximation of the three Fs.
    bounded_plain_row::<(&str, usize, &[u8], &BoundedContracts), (C, U, A)>(
        BoundedRowKey::Factory, 1, 1, 1)
}

// Named items are inferred from the real source sites, never coerced to a
// function pointer or replaced with a closure having a supposedly similar ABI.
fn bounded_item_row<F, A, T>(item: &F, key: BoundedRowKey, calls: usize,
    controls: usize, repetitions: usize) -> Q<BoundedRow>
{
    let mut row = bounded_plain_row::<A, T>(key, calls, controls, repetitions)?;
    row.bytes = plus(row.bytes, times(4, size_of_val(item))?)?;
    Ok(row)
}

fn bounded_acquisition_row<F>(item: &F) -> Q<BoundedRow>
where F: for<'s, 'm> FnOnce(&'s Collection, &'m Manifest, PayloadBaselines,
    SelectedAppend, usize) -> R<(usize, usize)>
{
    let mut row = bounded_row::<(&Collection, &Manifest, PayloadBaselines,
        SelectedAppend, usize), (usize, usize)>(BoundedRowKey::AcquisitionPeaks, 26, 10, 1)?;
    row.bytes = plus(row.bytes, times(4, size_of_val(item))?)?;
    Ok(row)
}

fn bounded_push_rows<T, Out, P, F>(push: &P, mapper: &F,
    keys: [BoundedRowKey; 5], count: usize) -> Q<[BoundedRow; 5]>
where P: for<'a> FnOnce(&'a mut pllm_core::exact_buffer::ExactBuffer<T>, T) -> Result<(), T>,
    F: FnOnce(T) -> Error,
{
    // Raw push and Result::map_err occur per element. Mapper/disposal and
    // FromResidual occur at most once in this ordered helper's failing prefix.
    // These separate rows own their cells; the mapped result is NOT substituted
    // for Result<(), T>, and the helper's own return is NOT always Result<()>.
    Ok([
        bounded_item_row::<P, (&mut pllm_core::exact_buffer::ExactBuffer<T>, T), Result<(), T>>(
            push, keys[0], 1, 0, count)?,
        bounded_plain_row::<(Result<(), T>, F), R<()>>(keys[1], 1, 0, count)?,
        bounded_item_row::<F, (T,), Error>(mapper, keys[2], 1, 1, usize::from(count != 0))?,
        bounded_plain_row::<R<()>, Flow<()>>(keys[3], 1, 1, count)?,
        bounded_plain_row::<(Residual,), R<Out>>(keys[4], 1, 1, usize::from(count != 0))?,
    ])
}

fn bounded_utf8_rows<F, D>(mapper: &F, dispose: &D, count: usize) -> Q<[BoundedRow; 7]>
where F: FnOnce(std::string::FromUtf8Error) -> Error,
    D: FnOnce(std::string::FromUtf8Error),
{
    type E = std::string::FromUtf8Error;
    let failure = usize::from(count != 0);
    Ok([
        bounded_item_row::<_, Vec<u8>, Result<String, E>>(&String::from_utf8,
            BoundedRowKey::Utf8Validation, 1, 0, count)?,
        bounded_plain_row::<(Result<String, E>, F), R<String>>(BoundedRowKey::Utf8Map, 1, 0, count)?,
        bounded_item_row::<F, (E,), Error>(mapper, BoundedRowKey::Utf8Mapper, 1, 1, failure)?,
        // The actual named mapper calls drop(error). Own the transferred error
        // and unit receipt here; no recursive Drop ABI/native-body gate.
        bounded_item_row::<D, (E,), ()>(dispose, BoundedRowKey::Utf8Dispose, 1, 1, failure)?,
        bounded_plain_row::<R<String>, R<String>>(BoundedRowKey::Utf8Return, 0, 1, count)?,
        bounded_plain_row::<R<String>, Flow<String>>(BoundedRowKey::Utf8Try, 1, 1, count)?,
        bounded_plain_row::<(Residual,), R<()>>(BoundedRowKey::Utf8Residual, 1, 1, failure)?,
    ])
}

fn reduce_bounded_rows<const N: usize>(rows: [BoundedRow; N]) -> Q<BoundedEnvelope> {
    let mut work = 0u64;
    let mut inline_bytes = 0usize;
    for row in rows {
        let repetitions = number(row.repetitions)?;
        let events = number(row.controls)?;
        let bytes = number(row.bytes)?;
        let calls = number(row.calls)?;
        let k = mul(calls, repetitions)?;
        let v = mul(events, repetitions)?;
        let p = mul(mul(mul(2, bytes)?, add(add(calls, events)?, 1)?)?, repetitions)?;
        work = add(work, add(add(k, v)?, p)?)?;
        // These are live logical slots, not N copies of a loop body at once.
        inline_bytes = plus(inline_bytes, row.bytes)?;
    }
    Ok(BoundedEnvelope { work, inline_bytes })
}

// Only the second selector's caller endpoints on conditional success. The
// borrowed map get and set contains are at <str>; copied takes its Option by
// value. A miss still pays the dispatch. Some layout/mismatch can stop before
// contains; this is not a failing-prefix price or a price for any method body.
fn second_registry_callers() -> Q<[BoundedRow; 3]> {
    use BoundedRowKey::{SecondRegistryContains, SecondRegistryCopied, SecondRegistryGet};
    type N = (usize, usize, usize);
    Ok([
        bounded_plain_row::<(&BTreeMap<String, N>, &str), Option<&N>>(SecondRegistryGet, 1, 0, 1)?,
        bounded_plain_row::<(Option<&N>,), Option<N>>(SecondRegistryCopied, 1, 0, 1)?,
        bounded_plain_row::<(&std::collections::BTreeSet<String>, &str), bool>(
            SecondRegistryContains, 1, 0, 1)?,
    ])
}

// Disconnected: neither quote evaluation in U nor the call in A is funded here.
fn second_registry_envelope() -> Q<BoundedEnvelope> {
    reduce_bounded_rows(second_registry_callers()?)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SealScalarExit {
    IdsLenMismatch,
    CursorMismatch,
    OffsetNonzero,
    BeforeIdsIter,
}

// Conditional on ingress reaching its apply call. No guard/admission or payload
// acquisition is priced here. Dispatch and consume stop before the result;
// only a reached scalar refusal transfers an actual callback Result to ingress.
// No phase return, outer mapper, `?`, or iterator work belongs to this cut.
fn seal_fixed_rows<F, D>(_: &F, phase: &D, exit: SealScalarExit) -> Q<[BoundedRow; 10]>
where
    F: for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>, &'o OriginalSourcePlan) -> R<()>,
    D: for<'c> FnOnce(&'c mut SourceCollector<Collection>, usize, usize, u64, F) -> R<()>,
{
    use BoundedRowKey::*;
    let mut rows = [
        bounded_plain_row::<(&&[u32], &usize), F>(SealConstruct, 1, 0, 1)?,
        // Unit contributes zero bytes: no phase result/receipt has been reached.
        bounded_item_row::<D, (&mut SourceCollector<Collection>, usize, usize, u64, F), ()>(
            phase, SealPhaseDispatch, 1, 0, 1)?,
        BoundedRow { key: SealWait, calls: 0, controls: 0, repetitions: 1, bytes: size_of::<F>() },
        // FnOnce self moves at both call endpoints. The separate Args tuple
        // owns its padding and the by-value SourceRecords, not &SourceRecords.
        bounded_plain_row::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), ()>(
            SealConsume, 1, 0, 1)?,
        bounded_plain_row::<(&[u32],), usize>(SealIdsLen, 1, 0, 1)?,
        bounded_plain_row::<(usize, usize), bool>(SealIdsMismatch, 0, 2, 1)?,
        bounded_plain_row::<(&Vec<(String, Vec<usize>)>,), usize>(SealShapesLen, 1, 0, 1)?,
        bounded_plain_row::<(usize, usize), bool>(SealCursorMismatch, 0, 2, 1)?,
        bounded_plain_row::<(usize, usize), bool>(SealOffsetNonzero, 0, 2, 1)?,
        // Direct enum construction + return, not a call or a Try residual.
        BoundedRow { key: SealBinding, calls: 0, controls: 1, repetitions: 1,
            bytes: plus(size_of::<Error>(), times(2, size_of::<R<()>>())?)? },
    ];
    rows[3].bytes = plus(rows[3].bytes, times(2, size_of::<F>())?)?;

    let unseen = match exit {
        SealScalarExit::IdsLenMismatch => 6..9,
        SealScalarExit::CursorMismatch => 8..9,
        SealScalarExit::OffsetNonzero => 9..9,
        // False offset edge already paid in its short-circuit row. No return
        // yet, not even a successful Result; ids.iter() is the next expression.
        SealScalarExit::BeforeIdsIter => 9..10,
    };
    for row in &mut rows[unseen] {
        // Reducer adds inline slots independently of repetition count.
        row.repetitions = 0;
        row.bytes = 0;
    }
    Ok(rows)
}

// Disconnected source quote, not a scalar validator. Caller-supplied exit is
// unauthenticated. Borrowing the genuine factory's F here buys no execution of
// the quote itself, and supplies neither backing nor retirement authority.
pub(super) fn seal_fixed_caller_quote(ids: &&[u32], expected: &usize, exit: SealScalarExit)
    -> Q<BoundedEnvelope>
{
    reduce_bounded_rows(seal_fixed_caller_rows(ids, expected, exit)?)
}

fn seal_fixed_caller_rows(ids: &&[u32], expected: &usize, exit: SealScalarExit) -> Q<[BoundedRow; 10]> {
    let apply = seal_feed_callback(ids, expected);
    seal_fixed_rows(&apply, &SourceCollector::<Collection>::phase::<()>, exit)
}

#[cfg(test)]
pub(super) fn seal_fixed_caller_row_profile(ids: &&[u32], expected: &usize, exit: SealScalarExit)
    -> Q<[(usize, usize, usize, usize); 10]>
{
    Ok(seal_fixed_caller_rows(ids, expected, exit)?
        .map(|r| (r.calls, r.controls, r.repetitions, r.bytes)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SealVocabularyExit {
    Exhausted,
    FirstInvalid(usize),
}

// A claimed reached prefix, not evidence about the values. No rescan, capacity
// credit, helper traversal body, next/end traffic, or std body is priced.
// P comes from the same factory used inside the genuine outer F. The factory
// item and source-owned helper item stay uncoerced; no surrogate closure ABI is used.
fn seal_vocabulary_rows<'v, F, P>(factory: &F, predicate: &P, len: usize,
    exit: SealVocabularyExit) -> Q<[BoundedRow; 10]>
where F: FnOnce(&'v usize) -> P, P: FnMut(&u32) -> bool,
{
    use BoundedRowKey::*;
    let (k, binding) = match exit {
        SealVocabularyExit::Exhausted => (len, false),
        SealVocabularyExit::FirstInvalid(i) => {
            if i >= len { return Err(AppendQuoteError::Inconsistent("vocabulary index outside len")); }
            (plus(i, 1)?, true)
        }
    };
    let mut rows = [
        bounded_item_row::<_, (&[u32],), std::slice::Iter<'_, u32>>(
            &<[u32]>::iter, SealIdsIter, 1, 0, 1)?,
        bounded_item_row::<F, (&usize,), P>(factory, SealPredicateFactory, 1, 0, 1)?,
        bounded_item_row::<_, (&mut std::slice::Iter<'_, u32>, P), bool>(
            &seal_vocabulary_any::<P>, SealAny, 1, 0, 1)?,
        // FnMut self is borrowed at both invocation endpoints, not moved P.
        bounded_plain_row::<(&u32,), bool>(SealPredicateInvoke, 1, 0, k)?,
        bounded_plain_row::<(&u32,), u32>(SealIdLoad, 0, 1, k)?,
        bounded_plain_row::<(u32,), usize>(SealIdCast, 0, 1, k)?,
        bounded_plain_row::<(&usize,), usize>(SealVocabularyRead, 0, 1, k)?,
        bounded_plain_row::<(usize, usize), bool>(SealVocabularyCompare, 0, 1, k)?,
        bounded_plain_row::<(bool,), ()>(SealVocabularyGuard, 0, 1, 1)?,
        BoundedRow { key: SealBinding, calls: 0, controls: 1,
            repetitions: usize::from(binding),
            bytes: plus(size_of::<Error>(), times(2, size_of::<R<()>>())?)? },
    ];
    rows[3].bytes = plus(rows[3].bytes, times(2, size_of::<&mut P>())?)?;
    let _same_p = predicate;
    for row in &mut rows {
        // The shared reducer unions inline slots even for zero repetitions.
        if row.repetitions == 0 { row.bytes = 0; }
    }
    Ok(rows)
}

fn seal_vocabulary_caller_rows(ids: &&[u32], expected: &usize, vocabulary: &usize,
    exit: SealVocabularyExit) -> Q<[BoundedRow; 20]>
{
    let predicate = seal_vocabulary_predicate(vocabulary);
    let fixed = seal_fixed_caller_rows(ids, expected, SealScalarExit::BeforeIdsIter)?;
    let reached = seal_vocabulary_rows(&seal_vocabulary_predicate, &predicate, ids.len(), exit)?;
    Ok(std::array::from_fn(|i| if i < 10 { fixed[i] } else { reached[i - 10] }))
}

// Disconnected and unauthenticated like the fixed leaf. Exhaustion stops BEFORE
// snapshots.len(), without constructing even Ok(()). Only a hit returns Binding.
// This quote neither funds its own evaluation nor enables a production payer.
pub(super) fn seal_vocabulary_caller_quote(ids: &&[u32], expected: &usize, vocabulary: &usize,
    exit: SealVocabularyExit) -> Q<BoundedEnvelope>
{
    reduce_bounded_rows(seal_vocabulary_caller_rows(ids, expected, vocabulary, exit)?)
}

#[cfg(test)]
pub(super) fn seal_vocabulary_caller_row_profile(ids: &&[u32], expected: &usize, vocabulary: &usize,
    exit: SealVocabularyExit) -> Q<[(usize, usize, usize, usize); 20]>
{
    Ok(seal_vocabulary_caller_rows(ids, expected, vocabulary, exit)?
        .map(|r| (r.calls, r.controls, r.repetitions, r.bytes)))
}

#[cfg(test)]
pub(super) fn seal_vocabulary_length_probe(len: usize, exit: SealVocabularyExit) -> Q<BoundedEnvelope> {
    let vocabulary = 1;
    let predicate = seal_vocabulary_predicate(&vocabulary);
    reduce_bounded_rows(seal_vocabulary_rows(&seal_vocabulary_predicate, &predicate, len, exit)?)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SealSnapshotLengthsExit {
    IdsLenMismatch,
    CursorMismatch,
    OffsetNonzero,
    VocabularyInvalid,
    LengthMismatch,
    BeforeShapeZip,
}

// Disjoint continuation only: predecessors are neither repeated nor funded.
// Lengths and exit are unauthenticated claims. Checking their scalar consistency
// does not establish collection state, authority, admission, or seal success.
fn seal_snapshot_lengths_rows(snapshots_len: usize, shapes_len: usize,
    exit: SealSnapshotLengthsExit) -> Q<[BoundedRow; 4]>
{
    use BoundedRowKey::*;
    use SealSnapshotLengthsExit::*;
    let (reached, binding) = match exit {
        IdsLenMismatch | CursorMismatch | OffsetNonzero | VocabularyInvalid => (false, false),
        LengthMismatch if snapshots_len != shapes_len => (true, true),
        BeforeShapeZip if snapshots_len == shapes_len => (true, false),
        _ => return Err(AppendQuoteError::Inconsistent("snapshot length exit disagrees with lengths")),
    };
    let mut rows = [
        bounded_plain_row::<(&Vec<Snapshot>,), usize>(SealSnapshotsLen, 1, 0, usize::from(reached))?,
        bounded_plain_row::<(&Vec<(String, Vec<usize>)>,), usize>(
            SealSnapshotShapesLen, 1, 0, usize::from(reached))?,
        // One comparison and its branch, not two comparisons or a Try edge.
        bounded_plain_row::<(usize, usize), bool>(
            SealSnapshotLengthsMismatch, 0, 2, usize::from(reached))?,
        BoundedRow { key: SealSnapshotBinding, calls: 0, controls: 1,
            repetitions: usize::from(binding),
            bytes: plus(size_of::<Error>(), times(2, size_of::<R<()>>())?)? },
    ];
    for row in &mut rows {
        if row.repetitions == 0 { row.bytes = 0; }
    }
    Ok(rows)
}

// Stops before shapes.iter().zip(...). Equal lengths transfer no Result at all;
// only mismatch constructs Binding and transfers the callback's actual Result.
// No Vec implementation body, zip, quote evaluation, or production payer here.
pub(super) fn seal_snapshot_lengths_quote(snapshots_len: usize, shapes_len: usize,
    exit: SealSnapshotLengthsExit) -> Q<BoundedEnvelope>
{
    reduce_bounded_rows(seal_snapshot_lengths_rows(snapshots_len, shapes_len, exit)?)
}

#[cfg(test)]
pub(super) fn seal_snapshot_lengths_row_profile(snapshots_len: usize, shapes_len: usize,
    exit: SealSnapshotLengthsExit) -> Q<[(usize, usize, usize, usize); 4]>
{
    Ok(seal_snapshot_lengths_rows(snapshots_len, shapes_len, exit)?
        .map(|r| (r.calls, r.controls, r.repetitions, r.bytes)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SealEarlyPrefixExit {
    ScalarRefusal(SealScalarExit),
    FirstInvalid(usize),
    SnapshotLengthMismatch,
    BeforeShapeZip,
}

// Different currencies remain separate. In particular, bounded inline slots
// are not Core's scaled logical control bytes, capacity or resident storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SealEarlyPrefixQuote {
    pub bounded: BoundedEnvelope,
    pub traversal: PublicFileLogicalWork,
}

/// Disconnected claimed prefix through early guards, stopping BEFORE shape zip.
/// Exits, lengths and immutable inputs are not authorization or observed state.
/// Only scalar length consistency is checked; cursor/offset and reached-path
/// claims still need independent authentication and predecessor funding.
/// No rescan, shape work, successful callback return, evaluator/caller funding,
/// backing/retirement, common tariff, full callback quote or production debit.
pub(super) fn seal_early_prefix_quote(ids: &&[u32], expected: &usize, vocabulary: &usize,
    snapshots_len: usize, shapes_len: usize, exit: SealEarlyPrefixExit) -> Q<SealEarlyPrefixQuote>
{
    use SealEarlyPrefixExit::*;
    let inconsistent = AppendQuoteError::Inconsistent("early seal exit disagrees with prefix");
    if let ScalarRefusal(scalar) = exit {
        if scalar == SealScalarExit::BeforeIdsIter
            || ((scalar == SealScalarExit::IdsLenMismatch) != (ids.len() != *expected))
        {
            return Err(inconsistent);
        }
        return Ok(SealEarlyPrefixQuote {
            bounded: seal_fixed_caller_quote(ids, expected, scalar)?,
            traversal: PublicFileLogicalWork::default(),
        });
    }
    if ids.len() != *expected { return Err(inconsistent); }
    let vocabulary_exit = match exit {
        FirstInvalid(i) => SealVocabularyExit::FirstInvalid(i),
        SnapshotLengthMismatch | BeforeShapeZip => SealVocabularyExit::Exhausted,
        ScalarRefusal(_) => unreachable!(),
    };
    // This caller leaf already includes the fixed prefix exactly once.
    let mut bounded = seal_vocabulary_caller_quote(ids, expected, vocabulary, vocabulary_exit)?;
    let traversal = seal_vocabulary_traversal_quote(ids.len(), vocabulary_exit)?;
    let snapshot_exit = match exit {
        FirstInvalid(_) => return Ok(SealEarlyPrefixQuote { bounded, traversal }),
        SnapshotLengthMismatch => SealSnapshotLengthsExit::LengthMismatch,
        BeforeShapeZip => SealSnapshotLengthsExit::BeforeShapeZip,
        ScalarRefusal(_) => unreachable!(),
    };
    let snapshot = seal_snapshot_lengths_quote(snapshots_len, shapes_len, snapshot_exit)?;
    bounded.work = add(bounded.work, snapshot.work)?;
    bounded.inline_bytes = plus(bounded.inline_bytes, snapshot.inline_bytes)?;
    Ok(SealEarlyPrefixQuote { bounded, traversal })
}

#[cfg(test)]
mod seal_early_prefix_tests {
    use super::*;

    // Independent field/layout inventory and selected-row arithmetic. No leaf
    // quote, source census, bounded reducer, production add/scale or rescan.
    pub(super) fn oracle<F, P>(apply: &F, predicate: &P, scalar: Option<SealScalarExit>,
        hits: Option<usize>, invalid: bool, snapshot: Option<bool>) -> SealEarlyPrefixQuote
    {
        fn b<T>() -> usize { size_of::<T>() }
        type Shapes = Vec<(String, Vec<usize>)>;
        type Iter<'a> = std::slice::Iter<'a, u32>;
        let (f, p) = (size_of_val(apply), size_of_val(predicate));
        let compare = 4 * b::<usize>() + 2 * b::<bool>();
        let binding = b::<Error>() + 2 * b::<R<()>>();
        let fixed = [
            (1, 0, 2 * b::<(&&[u32], &usize)>() + 2 * f),
            (1, 0, 2 * b::<(&mut SourceCollector<Collection>, usize, usize, u64, F)>()),
            (0, 0, f),
            (1, 0, 2 * f + 2 * b::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan)>()),
            (1, 0, 2 * (b::<&[u32]>() + b::<usize>())),
            (0, 2, compare),
            (1, 0, 2 * (b::<&Shapes>() + b::<usize>())),
            (0, 2, compare),
            (0, 2, compare),
        ];
        let mut bounded = BoundedEnvelope { work: 0, inline_bytes: 0 };
        let mut row = |calls: usize, controls: usize, bytes: usize, count: usize| {
            if count != 0 {
                bounded.work += ((calls + controls + 2 * bytes * (calls + controls + 1))
                    * count) as u64;
                bounded.inline_bytes += bytes;
            }
        };
        let reached = match scalar {
            Some(SealScalarExit::IdsLenMismatch) => 6,
            Some(SealScalarExit::CursorMismatch) => 8,
            _ => 9,
        };
        for &(calls, controls, bytes) in &fixed[..reached] { row(calls, controls, bytes, 1); }
        if scalar.is_some() { row(0, 1, binding, 1); }
        if let Some(k) = hits {
            row(1, 0, 2 * (b::<(&[u32],)>() + b::<Iter<'_>>()), 1);
            row(1, 0, 2 * (b::<(&usize,)>() + p), 1);
            row(1, 0, 2 * (b::<(&mut Iter<'_>, P)>() + b::<bool>()), 1);
            row(1, 0, 2 * (b::<(&u32,)>() + b::<bool>() + b::<&mut P>()), k);
            row(0, 1, 2 * (b::<(&u32,)>() + b::<u32>()), k);
            row(0, 1, 2 * (b::<(u32,)>() + b::<usize>()), k);
            row(0, 1, 2 * (b::<(&usize,)>() + b::<usize>()), k);
            row(0, 1, compare, k);
            row(0, 1, 2 * b::<(bool,)>(), 1);
            row(0, 1, binding, usize::from(invalid));
        }
        if let Some(mismatch) = snapshot {
            row(1, 0, 2 * (b::<(&Vec<Snapshot>,)>() + b::<usize>()), 1);
            row(1, 0, 2 * (b::<(&Shapes,)>() + b::<usize>()), 1);
            row(0, 2, compare, 1);
            row(0, 1, binding, usize::from(mismatch));
        }
        let mut traversal = PublicFileLogicalWork::default();
        if let Some(k) = hits {
            for (n, calls, bytes, count) in [
                (5, 1, 2 * (b::<(&mut Iter<'_>,)>() + b::<Option<&u32>>()) + b::<bool>(),
                    k + usize::from(!invalid)),
                (2, 0, b::<&u32>() + b::<bool>(), k),
                (1, 0, b::<bool>(), 1),
            ] {
                traversal.helper_calls += (calls * count) as u64;
                traversal.visits += ((n + 2 * calls) * count) as u64;
                traversal.potential_bytes += (2 * bytes * (n + 2 * calls + 1) * count) as u64;
                traversal.control_bytes += bytes * count;
            }
        }
        SealEarlyPrefixQuote { bounded, traversal }
    }

    #[test]
    fn independently_selected_fields_no_duplicate_fixed_or_unreached_snapshot() {
        use SealEarlyPrefixExit::*;
        use SealScalarExit::*;
        let ids: &[u32] = &[u32::MAX, 0, u32::MAX];
        let vocabulary = 1;
        let expected = ids.len();
        let apply = seal_feed_callback(&ids, &expected);
        let predicate = seal_vocabulary_predicate(&vocabulary);
        for scalar in [IdsLenMismatch, CursorMismatch, OffsetNonzero] {
            let expected = if scalar == IdsLenMismatch { 4 } else { 3 };
            let actual = seal_early_prefix_quote(&ids, &expected, &vocabulary,
                usize::MAX, 0, ScalarRefusal(scalar)).unwrap();
            assert_eq!(actual, oracle(&apply, &predicate, Some(scalar), None, false, None));
        }
        for (exit, k, invalid, snapshot, lengths) in [
            (FirstInvalid(0), 1, true, None, (usize::MAX, 0)),
            (FirstInvalid(2), 3, true, None, (0, usize::MAX)),
            (SnapshotLengthMismatch, 3, false, Some(true), (2, 3)),
            (BeforeShapeZip, 3, false, Some(false), (3, 3)),
        ] {
            // Deliberately value-inconsistent claims remain arithmetic, not validation.
            assert_eq!(seal_early_prefix_quote(&ids, &expected, &vocabulary,
                lengths.0, lengths.1, exit).unwrap(),
                oracle(&apply, &predicate, None, Some(k), invalid, snapshot));
        }
        let empty: &[u32] = &[];
        for (exit, snapshots, mismatch) in [
            (BeforeShapeZip, 0, false), (SnapshotLengthMismatch, 1, true),
        ] {
            assert_eq!(seal_early_prefix_quote(&empty, &0, &vocabulary, snapshots, 0, exit).unwrap(),
                oracle(&apply, &predicate, None, Some(0), false, Some(mismatch)));
        }
    }

    #[test]
    fn impossible_claims_refuse_without_authenticating_values() {
        use SealEarlyPrefixExit::*;
        let ids: &[u32] = &[0, 1];
        for (expected, snapshots, shapes, exit) in [
            (2, 0, 0, ScalarRefusal(SealScalarExit::BeforeIdsIter)),
            (2, 0, 0, ScalarRefusal(SealScalarExit::IdsLenMismatch)),
            (1, 0, 0, ScalarRefusal(SealScalarExit::CursorMismatch)),
            (1, 0, 0, ScalarRefusal(SealScalarExit::OffsetNonzero)),
            (1, 0, 0, FirstInvalid(0)),
            (2, 0, 0, FirstInvalid(2)),
            (2, 0, 0, FirstInvalid(usize::MAX)),
            (2, 0, 0, SnapshotLengthMismatch),
            (2, 0, 1, BeforeShapeZip),
        ] {
            assert!(matches!(seal_early_prefix_quote(&ids, &expected, &0,
                snapshots, shapes, exit), Err(AppendQuoteError::Inconsistent(_))));
        }
        assert!(matches!(seal_early_prefix_quote(&&[][..], &0, &0, 0, 0, FirstInvalid(0)),
            Err(AppendQuoteError::Inconsistent(_))));
        for owner in [include_str!("compact_publisher.rs"), include_str!("../source_entry_ingress.rs")] {
            assert!(!owner.contains("seal_early_prefix_quote"));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SealShapeWordsExit {
    PriorRefusal(SealSnapshotLengthsExit),
    // All rows finished; interleaved statements after each fold are outside
    // this region. `completed_rank` is the sum of their full ranks.
    ZipExhausted { completed_rank: usize },
    // `row` is zero-based. `completed_rank` excludes that row in both cases.
    BeforeTensorLookup { row: usize, completed_rank: usize, rank: usize },
    ShapeMultiplyOverflow { row: usize, completed_rank: usize, rank: usize, dimension: usize },
}

#[derive(Default)]
struct SealShapeCounts {
    setup: usize,
    rows: usize,
    zip_end: usize,
    dimensions: usize,
    completed_folds: usize,
    failure: usize,
}

impl SealShapeCounts {
    fn from_exit(snapshots_len: usize, shapes_len: usize, exit: SealShapeWordsExit) -> Q<Self> {
        use SealShapeWordsExit::*;
        let inconsistent = AppendQuoteError::Inconsistent("shape-word exit disagrees with prefix counts");
        match exit {
            PriorRefusal(SealSnapshotLengthsExit::BeforeShapeZip) => return Err(inconsistent),
            PriorRefusal(SealSnapshotLengthsExit::LengthMismatch) if snapshots_len == shapes_len =>
                return Err(inconsistent),
            PriorRefusal(_) => return Ok(Self::default()),
            _ if snapshots_len != shapes_len => return Err(inconsistent),
            _ => {}
        }
        match exit {
            ZipExhausted { completed_rank } if shapes_len != 0 || completed_rank == 0 => Ok(Self {
                setup: 1, rows: shapes_len, zip_end: 1, dimensions: completed_rank,
                completed_folds: shapes_len, failure: 0,
            }),
            BeforeTensorLookup { row, completed_rank, rank }
                if row < shapes_len && (row != 0 || completed_rank == 0) =>
            {
                let rows = plus(row, 1)?;
                Ok(Self {
                    setup: 1, rows, zip_end: 0, dimensions: plus(completed_rank, rank)?,
                    completed_folds: rows, failure: 0,
                })
            }
            ShapeMultiplyOverflow { row, completed_rank, rank, dimension }
                if row < shapes_len && (row != 0 || completed_rank == 0)
                    // Starting from 1usize, the first multiply cannot overflow.
                    && dimension != 0 && dimension < rank =>
            {
                Ok(Self {
                    setup: 1, rows: plus(row, 1)?, zip_end: 0,
                    dimensions: plus(completed_rank, plus(dimension, 1)?)?,
                    completed_folds: row, failure: 1,
                })
            }
            _ => Err(inconsistent),
        }
    }
}

// This cut uses Core's source union, not the append bounded-row tariff.
// N is the count of typed slots (including ZSTs); B sums their whole layouts.
// K is separate: do not also add a nominal control for the act of calling.
#[derive(Default)]
struct ShapeSourceCensus {
    nominal: u64,
    calls: u64,
    bytes: usize,
}

impl ShapeSourceCensus {
    fn slots<T>(&mut self, count: usize) -> Q<()> {
        self.nominal = add(self.nominal, number(count)?)?;
        self.bytes = plus(self.bytes, times(count, size_of::<T>())?)?;
        Ok(())
    }

    fn endpoints<A, T>(&mut self) -> Q<()> {
        self.slots::<A>(2)?; // actual and formal argument tuple
        self.slots::<T>(2) // return and receipt
    }

    fn call<A, T>(&mut self) -> Q<()> {
        self.endpoints::<A, T>()?;
        self.calls = add(self.calls, 1)?;
        Ok(())
    }

    fn next<I: Iterator>(&mut self) -> Q<()> {
        self.call::<(&mut I,), Option<I::Item>>()?;
        self.slots::<bool>(1) // match slot, independent of the dispatch
    }

    fn rank_observation(&mut self) -> Q<()> {
        self.endpoints::<(&mut SealRankIter<'_>,), Option<&usize>>()?;
        self.slots::<bool>(1)
    }

    fn result_branch(&mut self) -> Q<()> {
        self.call::<(R<usize>,), Flow<usize>>()?;
        self.slots::<bool>(1) // Continue/Break match slot
    }

    fn scaled(&self, count: usize) -> Q<PublicFileLogicalWork> {
        if count == 0 {
            return Ok(PublicFileLogicalWork::default());
        }
        // No external-read tariff: borrowed dimension loads are typed local
        // slots, not bytes read from tensor, snapshot payload, or filesystem.
        PublicFileLogicalWork::checked_source_union(self.nominal, self.calls, self.bytes, 0)
            .ok_or(AppendQuoteError::Bounds)?
            .checked_scale(number(count)?)
            .ok_or(AppendQuoteError::Bounds)
    }
}

// The private production seal_vocabulary_any owns the explicit while-let loop.
// No qualification of std's private any specialization is needed. Reuse only the
// borrowed cursor's next endpoints/match: no iterator setup, FnMut endpoints,
// loaded u32, comparison, any return/receipt, outer guard or error belongs here.
fn seal_vocabulary_traversal_regions() -> Q<[ShapeSourceCensus; 3]> {
    let mut advance = ShapeSourceCensus::default();
    advance.next::<std::slice::Iter<'_, u32>>()?;
    let mut hit = ShapeSourceCensus::default();
    hit.slots::<&u32>(1)?; // Some(id) binding, not *id or predicate argument
    hit.slots::<bool>(1)?; // if predicate(id) selector, not its result/receipt
    let mut selected = ShapeSourceCensus::default();
    selected.slots::<bool>(1)?; // exactly one true/false literal, no return endpoints
    Ok([advance, hit, selected])
}

/// Disconnected complement to seal_vocabulary_caller_quote, conditional on
/// reaching its source-owned seal_vocabulary_any. Claims are not authenticated or rescanned.
/// FirstInvalid(i < len): i+1 Some, no None; Exhausted: len Some, one None.
/// Only source-owned logical traversal observations, not next's native implementation
/// or pointer/allocator work. Existing vocabulary quote owns iterator setup,
/// helper dispatch/return/receipt, predicate invocation/body and outer guard/error.
/// Replacing .any with this helper preserves the same iterator/P argument tuple
/// and bool result layouts, one dispatch, and the same zero-sized item layout.
/// No composition, tariff/routing change, admission, backing, retirement,
/// predecessor/caller/evaluator funding, or full seal-feed payment.
pub(super) fn seal_vocabulary_traversal_quote(len: usize, exit: SealVocabularyExit)
    -> Q<PublicFileLogicalWork>
{
    let (hits, nexts) = match exit {
        SealVocabularyExit::Exhausted => (len, advances(len)?),
        SealVocabularyExit::FirstInvalid(i) => {
            if i >= len {
                return Err(AppendQuoteError::Inconsistent("vocabulary index outside len"));
            }
            let hits = plus(i, 1)?;
            (hits, hits)
        }
    };
    let mut quote = PublicFileLogicalWork::default();
    for (region, count) in seal_vocabulary_traversal_regions()?.into_iter().zip([nexts, hits, 1]) {
        quote = quote.checked_add(region.scaled(count)?).ok_or(AppendQuoteError::Bounds)?;
    }
    Ok(quote)
}

#[cfg(test)]
mod seal_vocabulary_traversal_tests {
    use super::*;

    // Independent u128 arithmetic/layout oracle; no census/union/scale/add or
    // production region/count helper, and no ids allocation or traversal.
    fn oracle(len: usize, invalid: Option<usize>) -> Option<PublicFileLogicalWork> {
        fn b<T>() -> u128 { size_of::<T>() as u128 }
        type Iter = std::slice::Iter<'static, u32>;
        let hits = match invalid {
            Some(i) if i < len => i as u128 + 1,
            Some(_) => return None,
            None => len as u128,
        };
        let nexts = hits + u128::from(invalid.is_none());
        let rows = [
            (5, 1, 2 * (b::<(&mut Iter,)>() + b::<Option<&u32>>()) + b::<bool>(), nexts),
            (2, 0, b::<&u32>() + b::<bool>(), hits),
            (1, 0, b::<bool>(), 1),
        ];
        let (mut k, mut v, mut p, mut bytes) = (0u128, 0u128, 0u128, 0u128);
        for (nominal, calls, width, count) in rows {
            k += calls * count;
            v += (nominal + 2 * calls) * count;
            p += 2 * width * (nominal + 2 * calls + 1) * count;
            bytes += width * count;
        }
        u64::try_from(k + v + p).ok()?;
        Some(PublicFileLogicalWork {
            helper_calls: k.try_into().ok()?, visits: v.try_into().ok()?,
            potential_bytes: p.try_into().ok()?, control_bytes: bytes.try_into().ok()?,
        })
    }

    #[test]
    fn empty_exhausted_first_and_last_invalid_fields() {
        use SealVocabularyExit::*;
        for len in [0, 1, 2, 7] {
            let exhausted = seal_vocabulary_traversal_quote(len, Exhausted).unwrap();
            assert_eq!(exhausted, oracle(len, None).unwrap());
            assert_eq!(exhausted.helper_calls, len as u64 + 1);
            for i in 0..len {
                let invalid = seal_vocabulary_traversal_quote(len, FirstInvalid(i)).unwrap();
                assert_eq!(invalid, oracle(len, Some(i)).unwrap());
                assert_eq!(invalid.helper_calls, i as u64 + 1); // no terminal None
            }
            for i in [len, usize::MAX] {
                assert!(matches!(seal_vocabulary_traversal_quote(len, FirstInvalid(i)),
                    Err(AppendQuoteError::Inconsistent(_))));
            }
        }
        // Huge unused suffix is irrelevant to the first invalid prefix.
        assert_eq!(seal_vocabulary_traversal_quote(usize::MAX, FirstInvalid(0)).unwrap(),
            oracle(usize::MAX, Some(0)).unwrap());
        assert_ne!(oracle(0, None).unwrap(), PublicFileLogicalWork::default());
    }

    #[test]
    fn checked_arithmetic_boundaries() {
        use SealVocabularyExit::*;
        for invalid in [false, true] {
            let (mut lo, mut hi) = (1usize, usize::MAX);
            let at = |n| if invalid { Some(n - 1) } else { None };
            assert!(oracle(lo, at(lo)).is_some());
            assert!(oracle(hi, at(hi)).is_none());
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if oracle(mid, at(mid)).is_some() { lo = mid; } else { hi = mid; }
            }
            let exit = |n| if invalid { FirstInvalid(n - 1) } else { Exhausted };
            assert_eq!(seal_vocabulary_traversal_quote(lo, exit(lo)).unwrap(),
                oracle(lo, at(lo)).unwrap());
            assert_eq!(seal_vocabulary_traversal_quote(hi, exit(hi)), Err(AppendQuoteError::Bounds));
            assert_eq!(seal_vocabulary_traversal_quote(usize::MAX, exit(usize::MAX)),
                Err(AppendQuoteError::Bounds));
        }
        assert!(matches!(seal_vocabulary_traversal_quote(usize::MAX, FirstInvalid(usize::MAX)),
            Err(AppendQuoteError::Inconsistent(_))));
    }

    #[test]
    fn direct_any_semantics_production_source_and_disconnection() {
        // Semantic comparison only: neither result nor remaining-slice behavior
        // verifies any private std implementation. Production source is pinned below.
        for ids in [&[][..], &[0][..], &[0, 1, 2][..]] {
            for vocabulary in [0usize, 1, 2, 3, usize::MAX] {
                let (mut direct, mut owned) = (ids.iter(), ids.iter());
                let (mut direct_hits, mut owned_hits) = (0usize, 0usize);
                let expected = direct.any(|x| { direct_hits += 1; *x as usize >= vocabulary });
                let mut predicate = seal_vocabulary_predicate(&vocabulary);
                let actual = seal_vocabulary_any(&mut owned,
                    |x| { owned_hits += 1; predicate(x) });
                assert_eq!((actual, owned_hits, owned.as_slice()),
                    (expected, direct_hits, direct.as_slice()));
            }
        }
        fn tokens(s: &str) -> String { s.split_whitespace().collect() }
        let source = tokens(include_str!("compact_publisher.rs"));
        assert!(source.contains(&tokens(r#"
            fn seal_vocabulary_any<'a, P>(iter: &mut std::slice::Iter<'a, u32>, mut predicate: P) -> bool
            where P: FnMut(&'a u32) -> bool,
            {
                while let Some(id) = iter.next() {
                    if predicate(id) {
                        return true;
                    }
                }
                false
            }
        "#)));
        assert!(source.contains(&tokens(r#"
            fn seal_vocabulary_predicate(vocabulary: &usize) -> impl FnMut(&u32) -> bool + '_ {
                move |id| *id as usize >= *vocabulary
            }
        "#)));
        assert!(source.contains(&tokens(r#"
            if ids.len() != *expected
                || state.cursor != state.shapes.len()
                || state.offset != 0
                || seal_vocabulary_any(&mut ids.iter(), seal_vocabulary_predicate(&state.vocabulary))
            {
                return Err(Error::Binding);
            }
        "#)));
        for owner in [include_str!("compact_publisher.rs"), include_str!("../source_entry_ingress.rs")] {
            assert!(!owner.contains("seal_vocabulary_traversal_quote"));
            assert!(!owner.contains("seal_vocabulary_traversal_regions"));
        }
    }
}

type SealRankIter<'d> = std::slice::Iter<'d, usize>;

fn seal_shape_fold_regions<'d, F, D>(_: F, _: D, row: &mut ShapeSourceCensus, dim: &mut ShapeSourceCensus)
    -> Q<()>
where
    F: FnMut(usize, &'d usize) -> R<usize>,
    D: FnOnce(&mut SealRankIter<'d>, usize, F) -> R<usize>,
{
    row.call::<(&'d [usize],), SealRankIter<'d>>()?;
    row.slots::<F>(1)?; // inline closure expression, no factory dispatch
    row.call::<(&mut SealRankIter<'d>, usize, F), R<usize>>()?;

    // Logical fold observations contribute typed slots, not exposed calls:
    // native try_fold need not dispatch next or Try::branch at these points.
    dim.rank_observation()?;
    dim.call::<(usize, &'d usize), R<usize>>()?; // linked FnMut invocation
    dim.slots::<&mut F>(2)?; // borrowed self at actual and formal endpoints
    dim.slots::<&'d usize>(1)?; // dereference operand
    dim.slots::<usize>(1)?; // loaded dimension
    dim.call::<(usize, usize), Option<usize>>()?; // checked_mul
    dim.call::<(Option<usize>, Error), R<usize>>()?; // ok_or(Bounds)
    dim.endpoints::<(R<usize>,), Flow<usize>>()?;
    dim.slots::<bool>(1) // fold-internal logical Try observation
}

fn seal_shape_zip_regions(count: SealShapeCounts) -> Q<[(ShapeSourceCensus, usize); 6]> {
    type Shape = (String, Vec<usize>);
    type Shapes<'a> = std::slice::Iter<'a, Shape>;
    type Zip<'a> = std::iter::Zip<Shapes<'a>, std::slice::Iter<'a, Snapshot>>;

    let mut setup = ShapeSourceCensus::default();
    setup.call::<(&[Shape],), Shapes<'_>>()?;
    // IntoIterator for zip's borrowed Vec is inside zip, not a source call
    // here. The separate IntoIterator dispatch is the `for` lowering.
    setup.call::<(Shapes<'_>, &Vec<Snapshot>), Zip<'_>>()?;
    setup.call::<(Zip<'_>,), Zip<'_>>()?;

    let mut row = ShapeSourceCensus::default();
    row.next::<Zip<'_>>()?;
    row.slots::<(&String, &Vec<usize>, &Snapshot)>(1)?; // pattern bindings
    let mut dim = ShapeSourceCensus::default();
    // Same capture-free expression as installed inline, pinned in the tests.
    // The concrete F is constrained both by try_fold and by FnMut above.
    seal_shape_fold_regions(shape_product_callback(),
        <SealRankIter<'_> as Iterator>::try_fold::<usize, _, R<usize>>, &mut row, &mut dim)?;

    let mut complete = ShapeSourceCensus::default();
    complete.rank_observation()?; // terminal rank None, no exposed dispatch
    complete.result_branch()?; // caller's fold `?`
    complete.slots::<usize>(1)?; // words binding

    let mut failure = ShapeSourceCensus::default();
    failure.slots::<Residual>(1)?; // logical inner break to already counted fold Result
    failure.result_branch()?; // caller's fold `?`
    failure.call::<(Residual,), R<()>>()?; // FromResidual + callback return/receipt

    let mut terminal = ShapeSourceCensus::default();
    terminal.next::<Zip<'_>>()?; // terminal zip None, no pattern or fold
    Ok([
        (setup, count.setup), (row, count.rows), (dim, count.dimensions),
        (complete, count.completed_folds), (failure, count.failure), (terminal, count.zip_end),
    ])
}

// Disconnected continuation after BeforeShapeZip. Counts are bounded claims,
// not observations: no rank scan, multiplication of dimensions, or lookup.
// Success on the selected row stops BEFORE records.tensors.get; exhaustion
// only prices in-region observations across rows, not their interleaved bodies.
// No std helper body, phase return, caller/funding, or seal-feed total. Control
// bytes are Core's scaled union of typed slots, not live storage or capacity.
pub(super) fn seal_shape_words_quote(snapshots_len: usize, shapes_len: usize,
    exit: SealShapeWordsExit) -> Q<PublicFileLogicalWork>
{
    let count = SealShapeCounts::from_exit(snapshots_len, shapes_len, exit)?;
    seal_shape_words_reduce(count)
}

fn seal_shape_words_reduce(count: SealShapeCounts) -> Q<PublicFileLogicalWork> {
    let mut quote = PublicFileLogicalWork::default();
    if count.setup == 0 { return Ok(quote); }
    for (region, reached) in seal_shape_zip_regions(count)? {
        quote = quote.checked_add(region.scaled(reached)?).ok_or(AppendQuoteError::Bounds)?;
    }
    Ok(quote)
}

/// Symbolic upper bounds supplied BEFORE traversal by a separate authority.
/// M map entries, L lookups, K aggregate query bytes, D aggregate query ranks.
/// This arithmetic descriptor neither authenticates these bounds nor admits work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SealTensorMetadataBounds {
    pub map_entries: usize,
    pub lookups: usize,
    pub query_bytes: usize,
    pub dimensions: usize,
}

/// Claimed successful prefix; never use observed exits to decide admission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SealTensorMetadataPrefix {
    pub completed: usize,
    pub query_bytes: usize,
    pub dimensions: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SealTensorMetadataExit {
    // Earlier guard, or a later row's shape fold: that refusal/return belongs
    // to its own leaf. Already completed metadata rows still belong here.
    PriorRefusal,
    // All requested metadata checks passed; stops before token allocation.
    Complete,
    LookupMiss { query_bytes: usize, rank: usize },
    RankMismatch { query_bytes: usize, rank: usize },
    // Equal-rank Vec inequality logically compares ALL rank*sizeof(usize)
    // bytes, including when the first dimension already differs.
    ShapeMismatch { query_bytes: usize, rank: usize },
    DigestMismatch { query_bytes: usize, rank: usize },
    EncodedSizeMismatch { query_bytes: usize, rank: usize },
    RawSizeMismatch { query_bytes: usize, rank: usize },
}

// Regions, not scalar tariffs. Only get/ok_or/Try and the PublicFile getters
// are exposed calls. Getter layouts are production-only: test-only snapshot
// wrappers and their dispatch are not priced. BTree/Vec/String observations have
// typed logical endpoints, not a claim about native dispatch or memcmp reads.
fn seal_tensor_metadata_regions() -> Q<[ShapeSourceCensus; 14]> {
    use std::cmp::Ordering;
    let mut regions = std::array::from_fn(|_| ShapeSourceCensus::default());
    let [lookup, entry, node, key_byte, found, shape, shape_byte, digest,
        digest_byte, encoded, raw, residual, explicit, tail] = &mut regions;

    lookup.slots::<&BTreeMap<String, SourceTensor>>(1)?; // &mut -> shared reborrow
    lookup.call::<(&BTreeMap<String, SourceTensor>, &String), Option<&SourceTensor>>()?;
    lookup.call::<(Option<&SourceTensor>, Error), R<&SourceTensor>>()?;
    lookup.call::<(R<&SourceTensor>,), Flow<&SourceTensor>>()?;
    lookup.slots::<bool>(1)?; // caller's Continue/Break match

    // get::<String>, NOT get::<str>. Stored K.borrow() is reflexive Borrow.
    entry.endpoints::<(&String,), &String>()?;
    entry.endpoints::<(&String, &String), Ordering>()?;
    // String Ord delegates to Vec<u8>/slice ordering, not str ordering.
    entry.slots::<&[u8]>(2)?; // stored and query byte views
    entry.slots::<(usize, usize)>(1)?; // lengths, including final length order
    entry.slots::<usize>(1)?; // minimum length, even with zero query bytes
    entry.slots::<bool>(1)?; // equal-prefix selector for the length tie-break
    entry.slots::<Ordering>(1)?; // final length order
    entry.slots::<bool>(1)?; // search comparison selector
    // At most one forward scan per occupied key and one downward edge.
    node.slots::<usize>(1)?;
    node.slots::<bool>(1)?;
    key_byte.slots::<u8>(2)?;
    key_byte.slots::<Ordering>(1)?;
    key_byte.slots::<bool>(1)?;
    found.slots::<&SourceTensor>(1)?; // tensor binding, absent on lookup miss

    shape.endpoints::<(&Vec<usize>, &Vec<usize>), bool>()?;
    shape.slots::<(usize, usize)>(1)?; // length-first Vec equality
    shape.slots::<bool>(2)?; // length equality and short-circuit guard
    shape_byte.slots::<u8>(2)?;
    shape_byte.slots::<bool>(2)?; // byte equality and logical selector

    digest.call::<(&PublicFile,), [u8; 32]>()?; // getter returns a VALUE
    digest.slots::<&[u8; 32]>(2)?; // tensor field and returned temporary loans
    digest.endpoints::<(&[u8; 32], &[u8; 32]), bool>()?;
    digest.slots::<bool>(1)?; // short-circuit guard
    digest_byte.slots::<u8>(2)?;
    digest_byte.slots::<bool>(2)?;

    for size in [encoded, raw] {
        size.call::<(&PublicFile,), u64>()?; // stored u64, no file access
        size.slots::<usize>(1)?; // words cast operand
        size.slots::<u64>(3)?; // cast, literal 8/4, product
        size.endpoints::<(u64, u64), bool>()?; // logical inequality
        size.slots::<bool>(1)?; // short-circuit / final if guard
    }
    residual.slots::<Residual>(1)?;
    residual.call::<(Residual,), R<()>>()?; // FromResidual, NOT callback tail
    explicit.slots::<Error>(1)?;
    explicit.slots::<R<()>>(1)?; // direct Err(Binding) construction, no Try
    // Exactly one callback return/receipt on either refusal. Success has none:
    // tokens.try_reserve_exact and the final Ok(()) lie outside this cut.
    tail.slots::<R<()>>(2)?;
    Ok(regions)
}

fn seal_tensor_metadata_reduce(counts: [usize; 14]) -> Q<PublicFileLogicalWork> {
    let mut quote = PublicFileLogicalWork::default();
    for (region, count) in seal_tensor_metadata_regions()?.into_iter().zip(counts) {
        quote = quote.checked_add(region.scaled(count)?).ok_or(AppendQuoteError::Bounds)?;
    }
    Ok(quote)
}

// Rust 1.85.1 alloc BTree search_tree/search_node/find_key_index qualification:
// forward scans inspect each occupied key at most once along a downward path.
// For L lookups, M entries, K aggregate query bytes: comparisons <= L*M,
// node events <= L*(M+1), byte pairs <= M*K, since each comparison prefix is
// bounded by min(stored.len(), query.len()). Long stored keys do not enlarge K.
// This borrows the lookup experiment's COUNT proof, never its tariff.
//
// Disjoint from shape-fold/zip and earlier refusals. Includes only get through
// raw-size comparison and explicit metadata refusal. No std physical/native
// internals, filesystem reads/hash, backing/residence, caller funding, quote
// evaluation, importer, retirement, token copy/allocation or production routing.
// Plain words-as-u64 multiplication is the installed source's operation, not a
// fabricated checked failure: native arithmetic panic/unwind remains excluded.
// Production getter layouts only; test-wrapper dispatch is excluded.
// Getter/byte rows are logical observations, not claims of actual byte reads.
pub(super) fn seal_tensor_metadata_quote(bounds: SealTensorMetadataBounds,
    prefix: SealTensorMetadataPrefix, exit: SealTensorMetadataExit) -> Q<PublicFileLogicalWork>
{
    use SealTensorMetadataExit::*;
    let inconsistent = AppendQuoteError::Inconsistent("tensor metadata exit exceeds symbolic bounds");
    if prefix.completed == 0 && (prefix.query_bytes != 0 || prefix.dimensions != 0) {
        return Err(inconsistent);
    }
    let (key, rank, stage) = match exit {
        PriorRefusal | Complete => (0, 0, 0),
        LookupMiss { query_bytes, rank } => (query_bytes, rank, 1),
        RankMismatch { query_bytes, rank } => (query_bytes, rank, 2),
        ShapeMismatch { query_bytes, rank } => (query_bytes, rank, 3),
        DigestMismatch { query_bytes, rank } => (query_bytes, rank, 4),
        EncodedSizeMismatch { query_bytes, rank } => (query_bytes, rank, 5),
        RawSizeMismatch { query_bytes, rank } => (query_bytes, rank, 6),
    };
    if stage == 3 && rank == 0 { return Err(inconsistent); }
    let attempted = plus(prefix.completed, usize::from(stage != 0))?;
    let keys = plus(prefix.query_bytes, key)?;
    let dimensions = plus(prefix.dimensions, rank)?;
    if attempted > bounds.lookups || keys > bounds.query_bytes || dimensions > bounds.dimensions
        || (bounds.map_entries == 0 && (prefix.completed != 0 || stage > 1))
    {
        return Err(inconsistent);
    }
    if attempted == 0 { return Ok(PublicFileLogicalWork::default()); }
    let n = prefix.completed;
    let shape_dimensions = plus(prefix.dimensions, if stage >= 3 { rank } else { 0 })?;
    seal_tensor_metadata_reduce([
        attempted, times(attempted, bounds.map_entries)?,
        times(attempted, plus(bounds.map_entries, 1)?)?,
        times(bounds.map_entries, keys)?,
        plus(n, usize::from(stage >= 2))?, // binding after successful get
        plus(n, usize::from(stage >= 2))?, // length-first shape comparison
        times(shape_dimensions, size_of::<usize>())?,
        plus(n, usize::from(stage >= 4))?,
        times(plus(n, usize::from(stage >= 4))?, 32)?,
        plus(n, usize::from(stage >= 5))?,
        plus(n, usize::from(stage >= 6))?,
        usize::from(stage == 1), usize::from(stage >= 2), usize::from(stage != 0),
    ])
}

/// Pre-traversal logical branch union. A success-shaped L/K/D body plus BOTH
/// possible terminal constructors and ONE return tail dominates every supported
/// successful prefix/refusal. No observed exit supplies this bound. Caller must
/// authenticate M/L/K/D and fund this evaluator BEFORE traversal; no such owner
/// join exists here. Not exact executed work, and not an admission API.
pub(super) fn seal_tensor_metadata_admission_union(bounds: SealTensorMetadataBounds)
    -> Q<PublicFileLogicalWork>
{
    let SealTensorMetadataBounds { map_entries: m, lookups: l, query_bytes: k, dimensions: d } = bounds;
    // K/D are upper bounds, not exact totals. Unused slack is valid for L=0,
    // just as in the prefix quote; do not evaluate irrelevant products.
    if l == 0 {
        return Ok(PublicFileLogicalWork::default());
    }
    seal_tensor_metadata_reduce([
        l, times(l, m)?, times(l, plus(m, 1)?)?, times(m, k)?,
        l, l, times(d, size_of::<usize>())?, l, times(l, 32)?, l, l, 1, 1, 1,
    ])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SealLoopExit {
    Exhausted,
    FoldOverflow { rank: usize, dimension: usize },
    // Only the six metadata failures are valid, not Complete/PriorRefusal.
    MetadataRefusal(SealTensorMetadataExit),
}

/// Disconnected cut AFTER snapshot/shape length equality, BEFORE token reserve.
/// `rows` is their common length. Prefix counts ONLY rows successful in BOTH
/// leaves; selected failing row's full rank/key bytes are not prefix totals.
/// Claims are unauthenticated; no earlier guards, payer, evaluator, backing,
/// retirement, native panic/unwind, test getter wrappers or routing are supplied.
pub(super) fn seal_loop_quote(bounds: SealTensorMetadataBounds, rows: usize,
    prefix: SealTensorMetadataPrefix, exit: SealLoopExit) -> Q<PublicFileLogicalWork>
{
    use SealShapeWordsExit::{BeforeTensorLookup, ShapeMultiplyOverflow, ZipExhausted};
    use SealTensorMetadataExit::*;
    let inconsistent = AppendQuoteError::Inconsistent("seal loop exit disagrees with bounded prefix");
    if rows > bounds.lookups || prefix.completed > rows {
        return Err(inconsistent);
    }
    let (shape_exit, metadata_exit, selected_rank) = match exit {
        SealLoopExit::Exhausted if prefix.completed == rows =>
            (ZipExhausted { completed_rank: prefix.dimensions }, Complete, 0),
        SealLoopExit::FoldOverflow { rank, dimension } if prefix.completed < rows =>
            (ShapeMultiplyOverflow { row: prefix.completed, completed_rank: prefix.dimensions,
                rank, dimension }, PriorRefusal, rank),
        SealLoopExit::MetadataRefusal(failure) if prefix.completed < rows => {
            let rank = match failure {
                LookupMiss { rank, .. } | RankMismatch { rank, .. } | ShapeMismatch { rank, .. }
                | DigestMismatch { rank, .. } | EncodedSizeMismatch { rank, .. }
                | RawSizeMismatch { rank, .. } => rank,
                _ => return Err(inconsistent),
            };
            (BeforeTensorLookup { row: prefix.completed, completed_rank: prefix.dimensions, rank },
                failure, rank)
        }
        _ => return Err(inconsistent),
    };
    // Full selected rank must fit even when the fold fails before its end.
    if plus(prefix.dimensions, selected_rank)? > bounds.dimensions {
        return Err(inconsistent);
    }
    let shape = seal_shape_words_quote(rows, rows, shape_exit)?;
    let metadata = seal_tensor_metadata_quote(bounds, prefix, metadata_exit)?;
    // Add prepriced leaves, never merge their nonlinear source censuses.
    shape.checked_add(metadata).ok_or(AppendQuoteError::Bounds)
}

/// Pre-traversal branch union, independent of observed exits. L bounds rows as
/// well as lookups; D bounds full ranks, including a row whose fold might fail.
/// No successful owner/admission join: bounds and evaluator need prior funding.
pub(super) fn seal_loop_admission_union(bounds: SealTensorMetadataBounds)
    -> Q<PublicFileLogicalWork>
{
    let l = bounds.lookups;
    let d = bounds.dimensions;
    let shape = seal_shape_words_reduce(SealShapeCounts {
        setup: 1, rows: l, dimensions: if l > 0 { d } else { 0 },
        completed_folds: l, failure: usize::from(l > 0 && d >= 2), zip_end: 1,
    })?;
    shape.checked_add(seal_tensor_metadata_admission_union(bounds)?)
        .ok_or(AppendQuoteError::Bounds)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SealTokenReserveExit {
    PriorLoopRefusal,
    ReserveRefusal,
    CapacityMismatch,
    BeforeTokenCopy,
}

// Actual allocation item is inferred at TryReserveError, not coerced to a
// pointer or replaced with a closure. This describes caller endpoints only.
fn seal_token_reserve_regions<F>(_: F) -> Q<[ShapeSourceCensus; 6]>
where F: FnOnce(std::collections::TryReserveError) -> Error,
{
    type E = std::collections::TryReserveError;
    let mut regions = std::array::from_fn(|_| ShapeSourceCensus::default());
    let [reserve, mapper, branch, residual, capacity, explicit] = &mut regions;
    reserve.slots::<&mut Zeroizing<Vec<i64>>>(1)?; // field loan
    reserve.call::<(&mut Zeroizing<Vec<i64>>,), &mut Vec<i64>>()?; // DerefMut
    reserve.call::<(&[u32],), usize>()?; // ids.len(), no ids traversal
    reserve.call::<(&mut Vec<i64>, usize), Result<(), E>>()?;
    reserve.slots::<F>(1)?; // allocation item expression
    reserve.call::<(Result<(), E>, F), R<()>>()?; // map_err, even on Ok

    mapper.slots::<F>(2)?; // consuming FnOnce self endpoints
    mapper.call::<(E,), Error>()?;
    mapper.slots::<E>(1)?; // ignored formal `_`; no formatting/allocator body
    branch.call::<(R<()>,), Flow<()>>()?;
    branch.slots::<bool>(1)?; // Continue/Break selector
    residual.slots::<Residual>(1)?;
    residual.call::<(Residual,), R<()>>()?; // FromResidual + callback return/receipt

    capacity.slots::<&Zeroizing<Vec<i64>>>(1)?;
    capacity.call::<(&Zeroizing<Vec<i64>>,), &Vec<i64>>()?; // Deref
    capacity.call::<(&Vec<i64>,), usize>()?;
    capacity.call::<(&[u32],), usize>()?;
    capacity.endpoints::<(usize, usize), bool>()?; // != observation, not std body
    capacity.slots::<bool>(1)?; // if guard
    explicit.slots::<Error>(1)?;
    explicit.slots::<R<()>>(3)?; // Err construction, callback return/receipt
    Ok(regions)
}

/// Disconnected post-zip caller cut. Exit is an unauthenticated claim, not an
/// allocation attempt, capacity observation, admission, or all-in fit proof.
/// Starts at `state.tokens.try_reserve_exact(ids.len())`; success stops BEFORE
/// `for &id in *ids`, before even iterator setup and without Ok(()).
/// Prior loop refusal contributes zero. No allocator body/backing, vector copy,
/// retirement, quote-evaluation funding, phase/outer error, or full-feed work.
/// Zeroizing deref endpoints are inline loans, not ownership of its Vec backing.
pub(super) fn seal_token_reserve_quote(exit: SealTokenReserveExit) -> Q<PublicFileLogicalWork> {
    use SealTokenReserveExit::*;
    if exit == PriorLoopRefusal { return Ok(PublicFileLogicalWork::default()); }
    let counts = match exit {
        ReserveRefusal => [1, 1, 1, 1, 0, 0],
        CapacityMismatch => [1, 0, 1, 0, 1, 1],
        BeforeTokenCopy => [1, 0, 1, 0, 1, 0],
        PriorLoopRefusal => unreachable!(),
    };
    let mut quote = PublicFileLogicalWork::default();
    for (region, reached) in seal_token_reserve_regions(allocation)?.into_iter().zip(counts) {
        quote = quote.checked_add(region.scaled(reached)?).ok_or(AppendQuoteError::Bounds)?;
    }
    Ok(quote)
}

fn seal_token_copy_regions() -> Q<[ShapeSourceCensus; 4]> {
    type Iter<'a> = std::slice::Iter<'a, u32>;
    let mut setup = ShapeSourceCensus::default();
    setup.slots::<&&[u32]>(1)?; // explicit *ids operand
    setup.slots::<&[u32]>(1)?; // borrowed slice value, not a slice copy
    setup.call::<(&[u32],), Iter<'_>>()?; // for's IntoIterator, no separate .iter()

    let mut advance = ShapeSourceCensus::default();
    advance.next::<Iter<'_>>()?; // n Some matches and the final None

    let mut item = ShapeSourceCensus::default();
    item.slots::<&u32>(1)?; // &id pattern's dereference operand
    item.slots::<u32>(1)?; // loaded id binding
    item.call::<(u32,), i64>()?; // i64::from, not a fallible cast
    item.slots::<&mut Zeroizing<Vec<i64>>>(1)?; // storage field loan
    item.call::<(&mut Zeroizing<Vec<i64>>,), &mut Vec<i64>>()?; // DerefMut
    item.call::<(&mut Vec<i64>, i64), ()>()?; // push caller endpoints only

    let mut tail = ShapeSourceCensus::default();
    tail.slots::<()>(1)?; // Ok payload expression
    tail.slots::<R<()>>(3)?; // Ok construction, callback return and receipt
    Ok([setup, advance, item, tail])
}

/// Disconnected continuation starting exactly at BeforeTokenCopy. `len` and the
/// predecessor exit are unauthenticated claims; this does not run the callback.
/// Prices only `for &id in *ids { state.tokens.push(i64::from(id)); } Ok(())`,
/// through the callback Result receipt, NOT ingress's Try or phase return.
/// Earlier exits contribute zero, even with an unrepresentable unused len.
///
/// Under admitted callback invariants, successful try_reserve_exact(n) guarantees
/// capacity >= old_len + n. The reached exact capacity == n check therefore
/// implies old_len == 0 for non-ZST i64. With the same immutable ids slice and
/// exclusive state loan, push j has length j < n; Vec::push cannot grow. This is
/// conditional reasoning, not authentication or an allocator/backing quote.
/// Reserve failure and capacity mismatch never enter this region.
///
/// No reserve/predecessor work, std/Zeroizing/conversion/push implementation,
/// allocator, native panic/unwind, retirement, root debit, authority, caller
/// funding, evaluator funding, new capacity bound, or whole-callback payment.
pub(super) fn seal_token_copy_quote(len: usize, predecessor: SealTokenReserveExit)
    -> Q<PublicFileLogicalWork>
{
    if predecessor != SealTokenReserveExit::BeforeTokenCopy {
        return Ok(PublicFileLogicalWork::default());
    }
    let counts = [1, advances(len)?, len, 1];
    let mut quote = PublicFileLogicalWork::default();
    for (region, reached) in seal_token_copy_regions()?.into_iter().zip(counts) {
        quote = quote.checked_add(region.scaled(reached)?).ok_or(AppendQuoteError::Bounds)?;
    }
    Ok(quote)
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SealMetadataCandidateFacts {
    cursor: usize,
    offset: usize,
    snapshots: usize,
    shapes: usize,
    map_entries: usize,
    // Upper bound from the constructor's `names` census (or a tighter supplied
    // bound). Not retained/authenticated at seal; no census is run here.
    query_bytes_bound: usize,
}

#[cfg(test)]
impl SealMetadataCandidateFacts {
    fn from_collection(
        state: &Collection, tensors: &BTreeMap<String, SourceTensor>, query_bytes_bound: usize,
    ) -> Self {
        Self {
            cursor: state.cursor, offset: state.offset,
            snapshots: state.snapshots.len(), shapes: state.shapes.len(),
            map_entries: tensors.len(), query_bytes_bound,
        }
    }
}

/// Candidate for the covered rows only. These are two independent currencies;
/// component maxima need not describe one executed path. Excludes fact
/// acquisition, the evaluator, native lookup and other callee interiors,
/// fallible allocation/backing, panic/unwind, the ingress/phase continuation,
/// test getter wrappers, and owner retirement. Not a whole-callback bound,
/// authority, or payer.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SealMetadataRowsCandidate {
    bounded: BoundedEnvelope,
    logical: PublicFileLogicalWork,
}

#[cfg(test)]
impl SealMetadataRowsCandidate {
    fn include_logical(&mut self, alternative: PublicFileLogicalWork) -> Q<()> {
        let current = self.logical;
        let max = PublicFileLogicalWork {
            helper_calls: current.helper_calls.max(alternative.helper_calls),
            visits: current.visits.max(alternative.visits),
            potential_bytes: current.potential_bytes.max(alternative.potential_bytes),
            control_bytes: current.control_bytes.max(alternative.control_bytes),
        };
        max.total_work().ok_or(AppendQuoteError::Bounds)?;
        self.logical = max;
        Ok(())
    }
}

// Installed Collection inventory only: source_shapes_from_plan supplies unique
// keys and ranks <= 2. Evaluate before any id, shape, or map traversal. A last
// possible vocabulary hit and exhaustion are alternatives, not serial work.
#[cfg(test)]
fn seal_metadata_rows_candidate(
    ids: &&[u32], expected: &usize, vocabulary: &usize, facts: SealMetadataCandidateFacts,
) -> Q<SealMetadataRowsCandidate> {
    use SealEarlyPrefixExit::*;
    use SealTokenReserveExit::*;
    let prefix = |exit| {
        seal_early_prefix_quote(ids, expected, vocabulary, facts.snapshots, facts.shapes, exit)
    };
    let from_prefix = |p: SealEarlyPrefixQuote| SealMetadataRowsCandidate {
        bounded: p.bounded, logical: p.traversal,
    };
    let scalar = if ids.len() != *expected {
        Some(SealScalarExit::IdsLenMismatch)
    } else if facts.cursor != facts.shapes {
        Some(SealScalarExit::CursorMismatch)
    } else if facts.offset != 0 {
        Some(SealScalarExit::OffsetNonzero)
    } else {
        None
    };
    if let Some(exit) = scalar { return Ok(from_prefix(prefix(ScalarRefusal(exit))?)); }

    if !ids.is_empty() && *vocabulary == 0 {
        return Ok(from_prefix(prefix(FirstInvalid(0))?));
    }
    let lengths_match = facts.shapes == facts.snapshots;
    let exhausted = prefix(if lengths_match { BeforeShapeZip } else { SnapshotLengthMismatch })?;
    let mut candidate = from_prefix(exhausted);
    if let Some(last) = ids.len().checked_sub(1).filter(|_| *vocabulary <= u32::MAX as usize) {
        let p = prefix(FirstInvalid(last))?;
        candidate.bounded.work = candidate.bounded.work.max(p.bounded.work);
        candidate.bounded.inline_bytes = candidate.bounded.inline_bytes.max(p.bounded.inline_bytes);
        candidate.include_logical(p.traversal)?;
    }
    if !lengths_match { return Ok(candidate); }

    let bounds = SealTensorMetadataBounds {
        map_entries: facts.map_entries, lookups: facts.shapes,
        query_bytes: facts.query_bytes_bound, dimensions: times(facts.shapes, 2)?,
    };
    let with_prefix = |work| exhausted.traversal.checked_add(work).ok_or(AppendQuoteError::Bounds);
    if facts.shapes != 0 {
        // Reuse the conservative loop union for stopping in the loop only.
        candidate.include_logical(with_prefix(seal_loop_admission_union(bounds)?)?)?;
    }
    if facts.map_entries >= facts.shapes {
        // Unique shape keys require at least this many map entries. Exhaustion
        // uses only completed rows at their upper counts, never refusal tails.
        let loop_done = seal_loop_quote(bounds, facts.shapes, SealTensorMetadataPrefix {
            completed: facts.shapes,
            query_bytes: if facts.shapes == 0 { 0 } else { bounds.query_bytes },
            dimensions: bounds.dimensions,
        }, SealLoopExit::Exhausted)?;
        let base = with_prefix(loop_done)?;
        for exit in [ReserveRefusal, CapacityMismatch, BeforeTokenCopy] {
            let copy = seal_token_copy_quote(ids.len(), exit)?;
            let path = base.checked_add(seal_token_reserve_quote(exit)?)
                .and_then(|q| q.checked_add(copy))
                .ok_or(AppendQuoteError::Bounds)?;
            candidate.include_logical(path)?;
        }
    }
    Ok(candidate)
}

#[cfg(test)]
mod seal_token_copy_tests {
    use super::*;

    // Independent field/layout oracle. No census, union, scale, add or region
    // helper; u128 also exposes boundaries without allocating or traversing ids.
    pub(super) fn oracle(len: usize) -> Option<PublicFileLogicalWork> {
        fn b<T>() -> u128 { size_of::<T>() as u128 }
        type Iter = std::slice::Iter<'static, u32>;
        let n = len as u128;
        let rows = [
            (6, 1, b::<&&[u32]>() + b::<&[u32]>()
                + 2 * (b::<(&[u32],)>() + b::<Iter>()), 1),
            (5, 1, 2 * (b::<(&mut Iter,)>() + b::<Option<&u32>>()) + b::<bool>(), n + 1),
            (15, 3, b::<&u32>() + b::<u32>()
                + 2 * (b::<(u32,)>() + b::<i64>())
                + b::<&mut Zeroizing<Vec<i64>>>()
                + 2 * (b::<(&mut Zeroizing<Vec<i64>>,)>() + b::<&mut Vec<i64>>())
                + 2 * (b::<(&mut Vec<i64>, i64)>() + b::<()>()), n),
            (4, 0, b::<()>() + 3 * b::<R<()>>(), 1),
        ];
        let (mut k, mut v, mut p, mut bytes) = (0u128, 0u128, 0u128, 0u128);
        for (nominal, calls, width, count) in rows {
            k += calls * count;
            v += (nominal + 2 * calls) * count;
            p += 2 * width * (nominal + 2 * calls + 1) * count;
            bytes += width * count;
        }
        u64::try_from(k + v + p).ok()?;
        Some(PublicFileLogicalWork {
            helper_calls: k.try_into().ok()?, visits: v.try_into().ok()?,
            potential_bytes: p.try_into().ok()?, control_bytes: bytes.try_into().ok()?,
        })
    }

    #[test]
    fn reached_copy_fields_and_unreached_reserve_prefixes() {
        use SealTokenReserveExit::*;
        for n in [0, 1, 4] {
            assert_eq!(seal_token_copy_quote(n, BeforeTokenCopy).unwrap(), oracle(n).unwrap());
        }
        // Empty input still has IntoIterator, terminal next and Ok/receipt.
        assert_ne!(oracle(0).unwrap(), PublicFileLogicalWork::default());
        for exit in [PriorLoopRefusal, ReserveRefusal, CapacityMismatch] {
            assert_eq!(seal_token_copy_quote(usize::MAX, exit),
                Ok(PublicFileLogicalWork::default()));
        }
    }

    #[test]
    fn checked_representable_boundary() {
        use SealTokenReserveExit::BeforeTokenCopy;
        // Independently locate the monotone field/total boundary. No buffer or
        // model-sized fixture; scalar quote arithmetic only.
        let (mut lo, mut hi) = (0usize, usize::MAX);
        assert!(oracle(lo).is_some());
        assert!(oracle(hi).is_none());
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if oracle(mid).is_some() { lo = mid; } else { hi = mid; }
        }
        assert_eq!(seal_token_copy_quote(lo, BeforeTokenCopy).unwrap(), oracle(lo).unwrap());
        assert_eq!(seal_token_copy_quote(hi, BeforeTokenCopy), Err(AppendQuoteError::Bounds));
        assert_eq!(seal_token_copy_quote(usize::MAX, BeforeTokenCopy), Err(AppendQuoteError::Bounds));
    }

    #[test]
    fn installed_copy_region_and_disconnection() {
        fn tokens(s: &str) -> String { s.split_whitespace().collect() }
        let source = tokens(include_str!("compact_publisher.rs"));
        assert!(source.contains("tokens:Zeroizing<Vec<i64>>,"));
        assert!(source.contains(&tokens(r#"
            if state.tokens.capacity() != ids.len() {
                return Err(Error::Bounds);
            }
            for &id in *ids {
                state.tokens.push(i64::from(id));
            }
            Ok(())
        "#)));
        for owner in [include_str!("compact_publisher.rs"), include_str!("../source_entry_ingress.rs")] {
            assert!(!owner.contains("seal_token_copy_quote"));
            assert!(!owner.contains("seal_token_copy_regions"));
        }
    }
}

#[cfg(test)]
mod seal_token_reserve_tests {
    use super::*;

    // Independent arithmetic/layout inventory; no census/union/add/scale helper.
    pub(super) fn oracle(counts: [u128; 6]) -> PublicFileLogicalWork {
        fn b<T>() -> u128 { size_of::<T>() as u128 }
        type E = std::collections::TryReserveError;
        let rows = [
            (18, 4, b::<&mut Zeroizing<Vec<i64>>>()
                + 2 * (b::<(&mut Zeroizing<Vec<i64>>,)>() + b::<&mut Vec<i64>>()
                    + b::<(&[u32],)>() + b::<usize>()
                    + b::<(&mut Vec<i64>, usize)>() + b::<Result<(), E>>()
                    // allocation's concrete function item is zero-sized.
                    + b::<(Result<(), E>,)>() + b::<R<()>>())),
            (7, 1, 2 * (b::<(E,)>() + b::<Error>()) + b::<E>()),
            (5, 1, 2 * (b::<(R<()>,)>() + b::<Flow<()>>()) + b::<bool>()),
            (5, 1, b::<Residual>() + 2 * (b::<(Residual,)>() + b::<R<()>>())),
            (18, 3, b::<&Zeroizing<Vec<i64>>>()
                + 2 * (b::<(&Zeroizing<Vec<i64>>,)>() + b::<&Vec<i64>>()
                    + b::<(&Vec<i64>,)>() + b::<usize>()
                    + b::<(&[u32],)>() + b::<usize>()
                    + b::<(usize, usize)>() + b::<bool>()) + b::<bool>()),
            (4, 0, b::<Error>() + 3 * b::<R<()>>()),
        ];
        let (mut k, mut v, mut p, mut bytes) = (0u128, 0u128, 0u128, 0u128);
        for ((n, calls, width), count) in rows.into_iter().zip(counts) {
            k += calls * count;
            v += (n + 2 * calls) * count;
            p += 2 * width * (n + 2 * calls + 1) * count;
            bytes += width * count;
        }
        u64::try_from(k + v + p).unwrap();
        PublicFileLogicalWork {
            helper_calls: k.try_into().unwrap(), visits: v.try_into().unwrap(),
            potential_bytes: p.try_into().unwrap(), control_bytes: bytes.try_into().unwrap(),
        }
    }

    #[test]
    fn distinct_reached_endpoints_match_independent_fields() {
        use SealTokenReserveExit::*;
        for (exit, counts) in [
            (PriorLoopRefusal, [0, 0, 0, 0, 0, 0]),
            (ReserveRefusal, [1, 1, 1, 1, 0, 0]),
            (CapacityMismatch, [1, 0, 1, 0, 1, 1]),
            (BeforeTokenCopy, [1, 0, 1, 0, 1, 0]),
        ] {
            assert_eq!(seal_token_reserve_quote(exit).unwrap(), oracle(counts), "{exit:?}");
        }
        // No per-token/rank/row operand or multiplier: endpoints only, even
        // for empty ids. No actual allocator or callback is executed here.
        assert_eq!(seal_token_reserve_quote(PriorLoopRefusal).unwrap(),
            PublicFileLogicalWork::default());
    }

    #[test]
    fn installed_source_delimiters_and_disconnection() {
        fn tokens(s: &str) -> String { s.split_whitespace().collect() }
        let source = tokens(include_str!("compact_publisher.rs"));
        assert!(source.contains("tokens:Zeroizing<Vec<i64>>,"));
        assert!(source.contains(&tokens(r#"
            fn allocation(_: impl std::fmt::Display) -> Error { Error::Bounds }
        "#)));
        assert!(source.contains(&tokens(r#"
                return Err(Error::Binding);
            }
        }
        state.tokens.try_reserve_exact(ids.len()).map_err(allocation)?;
        if state.tokens.capacity() != ids.len() {
            return Err(Error::Bounds);
        }
        for &id in *ids {
            state.tokens.push(i64::from(id));
        }
        Ok(())
        "#)));
        fn item_size<F: FnOnce(std::collections::TryReserveError) -> Error>(item: F) -> usize {
            size_of_val(&item)
        }
        assert_eq!(item_size(allocation), 0);
        for owner in [include_str!("compact_publisher.rs"), include_str!("../source_entry_ingress.rs")] {
            assert!(!owner.contains("seal_token_reserve_quote"));
        }
    }
}

#[cfg(test)]
mod seal_tensor_metadata_tests {
    use super::*;
    use std::cmp::Ordering;

    // Independent N/K/B arithmetic. No production census, region builder,
    // source_union, scale or add participates in the oracle.
    pub(super) fn oracle(counts: [usize; 14]) -> PublicFileLogicalWork {
        fn b<T>() -> u128 { size_of::<T>() as u128 }
        type Tree = BTreeMap<String, SourceTensor>;
        type T = &'static SourceTensor;
        let rows = [
            (14, 3, b::<&Tree>()
                + 2 * (b::<(&Tree, &String)>() + b::<Option<T>>()
                    + b::<(Option<T>, Error)>() + b::<R<T>>()
                    + b::<(R<T>,)>() + b::<Flow<T>>()) + b::<bool>()),
            (15, 0, 2 * (b::<(&String,)>() + b::<&String>()
                + b::<(&String, &String)>() + b::<Ordering>())
                + 2 * b::<&[u8]>() + b::<(usize, usize)>() + b::<usize>()
                + b::<bool>() + b::<Ordering>() + b::<bool>()),
            (2, 0, b::<usize>() + b::<bool>()),
            (4, 0, 2 * b::<u8>() + b::<Ordering>() + b::<bool>()),
            (1, 0, b::<T>()),
            (7, 0, 2 * (b::<(&Vec<usize>, &Vec<usize>)>() + b::<bool>())
                + b::<(usize, usize)>() + 2 * b::<bool>()),
            (4, 0, 2 * b::<u8>() + 2 * b::<bool>()),
            (11, 1, 2 * (b::<(&PublicFile,)>() + b::<[u8; 32]>())
                + 2 * b::<&[u8; 32]>()
                + 2 * (b::<(&[u8; 32], &[u8; 32])>() + b::<bool>()) + b::<bool>()),
            (4, 0, 2 * b::<u8>() + 2 * b::<bool>()),
            (13, 1, 2 * (b::<(&PublicFile,)>() + b::<u64>())
                + b::<usize>() + 3 * b::<u64>()
                + 2 * (b::<(u64, u64)>() + b::<bool>()) + b::<bool>()),
            (13, 1, 2 * (b::<(&PublicFile,)>() + b::<u64>())
                + b::<usize>() + 3 * b::<u64>()
                + 2 * (b::<(u64, u64)>() + b::<bool>()) + b::<bool>()),
            (5, 1, b::<Residual>() + 2 * (b::<(Residual,)>() + b::<R<()>>())),
            (2, 0, b::<Error>() + b::<R<()>>()),
            (2, 0, 2 * b::<R<()>>()),
        ];
        let (mut calls, mut visits, mut potential, mut control) = (0u128, 0u128, 0u128, 0u128);
        for ((n, k, bytes), count) in rows.into_iter().zip(counts) {
            let count = count as u128;
            calls += k * count;
            visits += (n + 2 * k) * count;
            potential += 2 * bytes * (n + 2 * k + 1) * count;
            control += bytes * count;
        }
        u64::try_from(calls + visits + potential).unwrap();
        PublicFileLogicalWork {
            helper_calls: u64::try_from(calls).unwrap(),
            visits: u64::try_from(visits).unwrap(),
            potential_bytes: u64::try_from(potential).unwrap(),
            control_bytes: usize::try_from(control).unwrap(),
        }
    }

    #[test]
    fn bounded_prefixes_and_distinct_terminal_tails() {
        use SealTensorMetadataExit::*;
        let bounds = SealTensorMetadataBounds {
            map_entries: 5, lookups: 3, query_bytes: 11, dimensions: 7,
        };
        let prefix = SealTensorMetadataPrefix { completed: 2, query_bytes: 8, dimensions: 5 };
        // Two complete rows then a terminal query of 3 bytes, rank 2.
        // 40 or 56 shape bytes on 64-bit, regardless of mismatch position.
        let cases = [
            (Complete, [2, 10, 12, 40, 2, 2, 5 * size_of::<usize>(), 2, 64, 2, 2, 0, 0, 0]),
            (LookupMiss { query_bytes: 3, rank: 2 },
                [3, 15, 18, 55, 2, 2, 5 * size_of::<usize>(), 2, 64, 2, 2, 1, 0, 1]),
            (RankMismatch { query_bytes: 3, rank: 2 },
                [3, 15, 18, 55, 3, 3, 5 * size_of::<usize>(), 2, 64, 2, 2, 0, 1, 1]),
            (ShapeMismatch { query_bytes: 3, rank: 2 },
                [3, 15, 18, 55, 3, 3, 7 * size_of::<usize>(), 2, 64, 2, 2, 0, 1, 1]),
            (DigestMismatch { query_bytes: 3, rank: 2 },
                [3, 15, 18, 55, 3, 3, 7 * size_of::<usize>(), 3, 96, 2, 2, 0, 1, 1]),
            (EncodedSizeMismatch { query_bytes: 3, rank: 2 },
                [3, 15, 18, 55, 3, 3, 7 * size_of::<usize>(), 3, 96, 3, 2, 0, 1, 1]),
            (RawSizeMismatch { query_bytes: 3, rank: 2 },
                [3, 15, 18, 55, 3, 3, 7 * size_of::<usize>(), 3, 96, 3, 3, 0, 1, 1]),
        ];
        let union = seal_tensor_metadata_admission_union(bounds).unwrap();
        assert_eq!(union, oracle([
            3, 15, 18, 55, 3, 3, 7 * size_of::<usize>(), 3, 96, 3, 3, 1, 1, 1,
        ]));
        for (exit, counts) in cases {
            let actual = seal_tensor_metadata_quote(bounds, prefix, exit).unwrap();
            assert_eq!(actual, oracle(counts), "{exit:?}");
            assert!(actual.helper_calls <= union.helper_calls);
            assert!(actual.visits <= union.visits);
            assert!(actual.potential_bytes <= union.potential_bytes);
            assert!(actual.control_bytes <= union.control_bytes);
        }
        assert_eq!(seal_tensor_metadata_quote(bounds, Default::default(), PriorRefusal),
            Ok(PublicFileLogicalWork::default()));
        assert_eq!(seal_tensor_metadata_quote(bounds, prefix, PriorRefusal),
            seal_tensor_metadata_quote(bounds, prefix, Complete));
    }

    #[test]
    fn zero_byte_queries_keep_entry_selectors_and_zero_lookup_slack() {
        use SealTensorMetadataExit::*;
        let bounds = SealTensorMetadataBounds { map_entries: 2, lookups: 1, ..Default::default() };
        let quote = seal_tensor_metadata_quote(bounds, Default::default(),
            LookupMiss { query_bytes: 0, rank: 0 }).unwrap();
        // Entry length/minimum/tie-break slots remain even without byte pairs.
        assert_eq!(quote, oracle([1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1]));
        assert_eq!(seal_tensor_metadata_admission_union(bounds).unwrap(),
            oracle([1, 2, 3, 0, 1, 1, 0, 1, 32, 1, 1, 1, 1, 1]));
        let slack = SealTensorMetadataBounds {
            map_entries: usize::MAX, lookups: 0, query_bytes: usize::MAX, dimensions: usize::MAX,
        };
        let union = seal_tensor_metadata_admission_union(slack).unwrap();
        assert_eq!(union, PublicFileLogicalWork::default());
        for exit in [PriorRefusal, Complete] {
            assert_eq!(seal_tensor_metadata_quote(slack, Default::default(), exit), Ok(union));
        }
        assert!(matches!(seal_tensor_metadata_quote(slack, Default::default(),
            LookupMiss { query_bytes: 0, rank: 0 }), Err(AppendQuoteError::Inconsistent(_))));
    }

    #[test]
    fn empty_map_zero_rank_and_checked_boundaries() {
        use SealTensorMetadataExit::*;
        let empty = SealTensorMetadataBounds { lookups: 1, query_bytes: 4, ..Default::default() };
        assert_eq!(seal_tensor_metadata_quote(empty, Default::default(),
            LookupMiss { query_bytes: 4, rank: 0 }).unwrap(),
            oracle([1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1]));
        assert!(matches!(seal_tensor_metadata_quote(empty, Default::default(),
            RankMismatch { query_bytes: 4, rank: 0 }), Err(AppendQuoteError::Inconsistent(_))));
        let bounds = SealTensorMetadataBounds { map_entries: 1, ..empty };
        assert!(matches!(seal_tensor_metadata_quote(bounds, Default::default(),
            ShapeMismatch { query_bytes: 4, rank: 0 }), Err(AppendQuoteError::Inconsistent(_))));
        // Scalar shape succeeds without dimension bytes, but still checks digest.
        let scalar = SealTensorMetadataPrefix { completed: 1, query_bytes: 4, dimensions: 0 };
        assert_eq!(seal_tensor_metadata_quote(bounds, scalar, Complete).unwrap(),
            oracle([1, 1, 2, 4, 1, 1, 0, 1, 32, 1, 1, 0, 0, 0]));
        assert!(matches!(seal_tensor_metadata_quote(bounds, scalar,
            LookupMiss { query_bytes: 0, rank: 0 }), Err(AppendQuoteError::Inconsistent(_))));
        assert_eq!(seal_tensor_metadata_admission_union(Default::default()).unwrap(),
            PublicFileLogicalWork::default());
        for huge in [
            SealTensorMetadataBounds { map_entries: usize::MAX, ..bounds },
            SealTensorMetadataBounds { dimensions: usize::MAX, ..bounds },
            SealTensorMetadataBounds { query_bytes: usize::MAX, ..bounds },
            SealTensorMetadataBounds { lookups: usize::MAX, ..bounds },
        ] {
            assert_eq!(seal_tensor_metadata_admission_union(huge), Err(AppendQuoteError::Bounds));
        }
    }

    #[test]
    fn projection_is_only_symbolic_arithmetic() {
        let projection = SealTensorMetadataBounds {
            map_entries: 290, lookups: 290, query_bytes: 10_914, dimensions: 459,
        };
        assert_eq!(seal_tensor_metadata_admission_union(projection).unwrap(),
            oracle([290, 84_100, 84_390, 3_165_060, 290, 290,
                459 * size_of::<usize>(), 290, 9_280, 290, 290, 1, 1, 1]));
        // No assertion that these counts describe an installed model or payer.
    }

    #[test]
    fn installed_callback_and_getter_source_pins() {
        fn tokens(s: &str) -> String { s.split_whitespace().collect() }
        let source = tokens(include_str!("compact_publisher.rs"));
        // Pin installed key inference and map owner, not a surrogate get wrapper.
        assert!(source.contains("shapes:Vec<(String,Vec<usize>)>,"));
        assert!(source.contains("for((key,shape),snapshot)instate.shapes.iter().zip(&state.snapshots){"));
        assert!(source.contains(&tokens(r#"
            let tensor = records.tensors.get(key).ok_or(Error::Binding)?;
            if tensor.shape != *shape
                || tensor.digest != snapshot.encoded.digest()
                || snapshot.encoded.size() != words as u64 * 8
                || snapshot.raw.size() != words as u64 * 4
            {
                return Err(Error::Binding);
            }
        "#)));
        let ingress = tokens(include_str!("../source_entry_ingress.rs"));
        assert!(ingress.contains(&tokens(r#"
            pub(in crate::replicated_decoder) struct SourceRecords<'a> {
                pub(in crate::replicated_decoder) tensors: &'a mut BTreeMap<String, SourceTensor>,
        "#)));
        assert!(source.contains("usepllm_core::public_file::{PublicFile,PublicFileWriter};"));
        assert!(source.contains(&tokens(r#"
            struct Snapshot {
                raw: RawSnapshot,
                #[cfg(not(all(test, unix)))]
                encoded: PublicFile,
        "#)));
        assert!(source.contains("#[cfg(not(all(test,unix)))]typeRawSnapshot=PublicFile;"));
        let core = tokens(include_str!("../../../../pllm-core/src/public_file.rs"));
        assert!(core.contains("pubtypePublicFile=PublicFileStorage<File>;"));
        assert!(core.contains(&tokens(r#"
            pub struct PublicFileStorage<B, M = u32> {
                file: Arc<PublicFileBacking<B>>,
                size: u64,
                digest: [u8; 32],
                max_i8: M,
            }
        "#)));
        assert!(core.contains("impl<B,M>PublicFileStorage<B,M>{pubfnsize(&self)->u64{self.size}"));
        assert!(core.contains("pubfnsize(&self)->u64{self.size}"));
        assert!(core.contains("pubfndigest(&self)->[u8;32]{self.digest}"));
        for owner in [include_str!("compact_publisher.rs"), include_str!("../source_entry_ingress.rs")] {
            assert!(!owner.contains("seal_tensor_metadata_quote"));
            assert!(!owner.contains("seal_tensor_metadata_admission_union"));
        }
    }
}

type ShapeRecord = (String, Vec<usize>);

fn capture_lookup_row() -> Q<BoundedRow> {
    // Vec-to-slice, index lookup, Option -> Result and Try (including None).
    bounded_row::<(&Vec<ShapeRecord>, &[ShapeRecord], usize, Option<&ShapeRecord>, Error), &ShapeRecord>(
        BoundedRowKey::CaptureSelectedLookup, 4, 4, 1)
}

fn capture_lengths_row() -> Q<BoundedRow> {
    // Destructure the borrowed pair, read both lengths, write both fields.
    bounded_plain_row::<(&String, &Vec<usize>), (usize, usize)>(
        BoundedRowKey::CaptureSelectedLengths, 2, 3, 1)
}

fn bounded_capture_rows<C, U, A>(capture: &C, query: &U, apply: &A) -> Q<[BoundedRow; 9]>
where
    C: for<'s, 'm> FnOnce(&'s Collection, &'m Manifest) -> R<QueryDimensions>,
    U: for<'s, 'm> FnOnce(&'s Collection, &'m Manifest, QueryDimensions) -> R<AppendAdmission>,
    A: for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>, &'o OriginalSourcePlan) -> R<()>,
{
    Ok([
        bounded_factory(capture, query, apply)?,
        bounded_abi::<C, (&Collection, &Manifest), QueryDimensions>(capture, BoundedRowKey::CaptureInvoke)?,
        bounded_abi::<U, (&Collection, &Manifest, QueryDimensions), AppendAdmission>(query, BoundedRowKey::QueryInvoke)?,
        bounded_abi::<A, (&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), ()>(apply, BoundedRowKey::ApplyWaiting)?,
        bounded_row::<(&Collection, &Manifest, &str, &[u8]), QueryDimensions>(BoundedRowKey::Dimensions, 1, 23, 1)?,
        bounded_row::<QueryDimensions, ()>(BoundedRowKey::Preflight, 19, 10, 1)?,
        capture_lookup_row()?,
        capture_lengths_row()?,
        // Finite query-quotation recipe: 32 descriptors, extent/length branch,
        // reduction iteration (including terminal None), two waiting ABI rows,
        // fixed 15-import reduction, result/mapper/resize-debit controls. The
        // recipe's own source work remains subject to the ingress owner import.
        bounded_row::<([BoundedRow; 32], BoundedContribution, BoundedEnvelope, (usize, usize, usize)), BoundedEnvelope>(
            BoundedRowKey::CaptureRecipe, 49, 56, 1)?,
    ])
}

pub(in crate::replicated_decoder) fn bounded_capture_envelope<C, U, A>(capture: &C,
    query: &U, apply: &A, contracts: &BoundedContracts) -> Q<BoundedEnvelope>
where
    C: for<'s, 'm> FnOnce(&'s Collection, &'m Manifest) -> R<QueryDimensions>,
    U: for<'s, 'm> FnOnce(&'s Collection, &'m Manifest, QueryDimensions) -> R<AppendAdmission>,
    A: for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>, &'o OriginalSourcePlan) -> R<()>,
{
    // Check predecessor FIRST. Evaluation/construction of this fixed reduction
    // itself still requires that genuine predecessor; this API does not mint it.
    let imports = contracts.prefix_requirements()?;
    let mut local = reduce_bounded_rows(bounded_capture_rows(capture, query, apply)?)?;
    local.work = add(local.work, imports.work)?;
    local.inline_bytes = plus(local.inline_bytes, imports.control_bytes)?;
    Ok(local)
}

fn advances(n: usize) -> Q<usize> { plus(n, 1) }

fn bounded_query_rows(d: QueryDimensions) -> Q<[BoundedRow; 32]> {
    // Quote a fixed refusal path for invalid extents/unequal lengths. Still
    // debit and let the selector produce the original error in phase order.
    let (key_bytes, rank, rank_advances) = if d.owned_key_bytes <= MAX_PROGRAM_BYTES
        && d.owned_rank <= MAX_PROGRAM_BYTES / size_of::<usize>()
        && d.owned_key_bytes == d.key_bytes
    {
        (d.owned_key_bytes, d.owned_rank, advances(d.owned_rank)?)
    } else {
        (0, 0, 0)
    };
    // Six actual map/vector passes: one shapes, one requests, one gamma, one
    // tensor, norm metadata validation and norm payload. Every advance count
    // includes the terminal None. Payload/column values are never traversed.
    Ok([
        bounded_plain_row::<(&Vec<(String, Vec<usize>)>, std::slice::Iter<'_, (String, Vec<usize>)>),
            std::slice::Iter<'_, (String, Vec<usize>)>>(BoundedRowKey::ShapeDriver, 2, 1, 1)?,
        bounded_plain_row::<&mut std::slice::Iter<'_, (String, Vec<usize>)>, Option<&(String, Vec<usize>)>>(
            BoundedRowKey::ShapeAdvance, 1, 1, advances(d.shapes)?)?,
        bounded_row::<(&String, &Vec<usize>), usize>(BoundedRowKey::ShapeItem, 5, 3, d.shapes)?,
        bounded_plain_row::<(&BTreeMap<String, (usize, usize, usize)>,
            std::collections::btree_map::Keys<'_, String, (usize, usize, usize)>),
            std::collections::btree_map::Keys<'_, String, (usize, usize, usize)>>(
                BoundedRowKey::RequestDriver, 2, 1, 1)?,
        bounded_plain_row::<&mut std::collections::btree_map::Keys<'_, String, (usize, usize, usize)>, Option<&String>>(
            BoundedRowKey::RequestAdvance, 1, 1, advances(d.requests)?)?,
        bounded_row::<&String, usize>(BoundedRowKey::RequestItem, 2, 1, d.requests)?,
        bounded_plain_row::<(&std::collections::BTreeSet<String>,
            std::collections::btree_set::Iter<'_, String>), std::collections::btree_set::Iter<'_, String>>(
                BoundedRowKey::GammaDriver, 2, 1, 1)?,
        bounded_plain_row::<&mut std::collections::btree_set::Iter<'_, String>, Option<&String>>(
            BoundedRowKey::GammaAdvance, 1, 1, advances(d.gamma_keys)?)?,
        bounded_row::<&String, usize>(BoundedRowKey::GammaItem, 2, 1, d.gamma_keys)?,
        bounded_plain_row::<(&BTreeMap<String, SourceTensor>,
            std::collections::btree_map::Iter<'_, String, SourceTensor>),
            std::collections::btree_map::Iter<'_, String, SourceTensor>>(
                BoundedRowKey::TensorDriver, 2, 1, 1)?,
        bounded_plain_row::<&mut std::collections::btree_map::Iter<'_, String, SourceTensor>, Option<(&String, &SourceTensor)>>(
            BoundedRowKey::TensorAdvance, 1, 1, advances(d.tensors)?)?,
        bounded_row::<(&String, &SourceTensor), usize>(BoundedRowKey::TensorItem, 10, 8, d.tensors)?,
        bounded_plain_row::<(&crate::replicated_decoder::SourceNorms,
            std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>),
            std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>>(
                BoundedRowKey::NormValidationDriver, 2, 1, 1)?,
        bounded_plain_row::<&mut std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>, Option<(&String, &source_norms::BlockNorms)>>(
            BoundedRowKey::NormValidationAdvance, 1, 1, advances(d.norms)?)?,
        bounded_row::<(usize, (&String, &source_norms::BlockNorms)), usize>(
            BoundedRowKey::NormValidationItem, 12, 2, d.norms)?,
        bounded_plain_row::<(&crate::replicated_decoder::SourceNorms,
            std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>),
            std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>>(
                BoundedRowKey::NormPayloadDriver, 2, 1, 1)?,
        bounded_plain_row::<&mut std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>, Option<(&String, &source_norms::BlockNorms)>>(
            BoundedRowKey::NormPayloadAdvance, 1, 1, advances(d.norms)?)?,
        bounded_row::<(&String, &source_norms::BlockNorms), usize>(BoundedRowKey::NormPayloadItem, 6, 5, d.norms)?,
        // Capture observed these extents on the same immutable owner.
        bounded_plain_row::<&mut std::slice::Iter<'_, usize>, Option<&usize>>(BoundedRowKey::RankAdvance, 1, 1,
            rank_advances)?,
        bounded_row::<(usize, &usize), usize>(BoundedRowKey::RankItem, 2, 1,
            rank)?,
        bounded_plain_row::<(&str, &str), bool>(BoundedRowKey::KeyComparison, 1, 1, key_bytes)?,
        bounded_row::<&source_norms::BlockScan, Option<source_norms::PendingBlockBacking>>(
            BoundedRowKey::PendingObservation, 1, 4, 1)?,
        bounded_row::<&crate::replicated_decoder::norm_bounds::MatrixScan,
            Option<pllm_core::integer_bounds::ColumnBacking>>(
                BoundedRowKey::AdapterObservation, 1, 2, 1)?,
        bounded_checked_row::<&pllm_core::integer_bounds::MatrixScan,
            Option<pllm_core::integer_bounds::ColumnBacking>, pllm_core::integer_bounds::Error>(
                BoundedRowKey::CoreObservation, 4, 2, 1)?,
        bounded_row::<(&Collection, &str, usize, &[u8], (usize, usize)), SelectedAppend>(
            BoundedRowKey::SelectedGeometry, 13, 14, 1)?,
        bounded_row::<(&Collection, &Manifest), PayloadBaselines>(BoundedRowKey::BaselineFinish, 22, 7, 1)?,
        bounded_acquisition_row(&append_acquisition_peaks)?,
        bounded_plain_row::<(QueryDimensions, SelectedAppend), Q<BoundedEnvelope>>(
            BoundedRowKey::ApplyControl, 1, 0, 1)?,
        bounded_apply_recipe_map(&bounded_quote_error)?,
        bounded_item_row::<_, (AppendQuoteError,), Error>(&bounded_quote_error,
            BoundedRowKey::ApplyRecipeMapper, 1, 1, 1)?,
        bounded_plain_row::<R<BoundedEnvelope>, Flow<BoundedEnvelope>>(
            BoundedRowKey::ApplyRecipeTry, 1, 1, 1)?,
        bounded_plain_row::<(Residual,), R<AppendAdmission>>(
            BoundedRowKey::ApplyRecipeResidual, 1, 1, 1)?,
    ])
}

fn bounded_apply_recipe_map<F>(_: &F) -> Q<BoundedRow>
where F: FnOnce(AppendQuoteError) -> Error
{
    bounded_plain_row::<(Q<BoundedEnvelope>, F), R<BoundedEnvelope>>(
        BoundedRowKey::ApplyRecipeMap, 1, 0, 1)
}

pub(in crate::replicated_decoder) fn bounded_query_envelope<U, A>(query: &U, apply: &A,
    dimensions: QueryDimensions, contracts: &BoundedContracts) -> Q<BoundedEnvelope>
where
    U: for<'s, 'm> FnOnce(&'s Collection, &'m Manifest, QueryDimensions) -> R<AppendAdmission>,
    A: for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>, &'o OriginalSourcePlan) -> R<()>,
{
    // These owner contracts include std lookup/comparison, norm observation,
    // imported cleanup and query quotation. Local rows alone cannot close them.
    let imports = contracts.apply_requirements()?;
    let mut local = reduce_bounded_rows(bounded_query_rows(dimensions)?)?;
    let waiting = reduce_bounded_rows([
        bounded_abi::<U, (&Collection, &Manifest, QueryDimensions), AppendAdmission>(query, BoundedRowKey::QueryInvoke)?,
        bounded_abi::<A, (&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), ()>(apply, BoundedRowKey::ApplyWaiting)?,
    ])?;
    local.work = add(add(local.work, waiting.work)?, imports.work)?;
    local.inline_bytes = plus(plus(local.inline_bytes, waiting.inline_bytes)?, imports.control_bytes)?;
    Ok(local)
}

fn bounded_apply_rows(d: QueryDimensions, selected: SelectedAppend) -> Q<[BoundedRow; 31]> {
    let copies = usize::from(selected.last);
    let keys = times(copies, 1 + usize::from(selected.norm.is_some()))?;
    use BoundedRowKey::*;
    let gamma = if selected.first && selected.gamma { selected.elements } else { 0 };
    let [g0, g1, g2, g3, g4] = bounded_push_rows::<i64, Vec<i64>, _, _>(
        &pllm_core::exact_buffer::ExactBuffer::<i64>::push, &exact_i64_push_error,
        [GammaInitialize, GammaMap, GammaMapper, GammaTry, GammaResidual], gamma)?;
    let [k0, k1, k2, k3, k4] = bounded_push_rows::<u8, String, _, _>(
        &pllm_core::exact_buffer::ExactBuffer::<u8>::push, &exact_u8_push_error,
        [KeyCopy, KeyMap, KeyMapper, KeyTry, KeyResidual], times(keys, selected.key_bytes)?)?;
    let [s0, s1, s2, s3, s4] = bounded_push_rows::<usize, Vec<usize>, _, _>(
        &pllm_core::exact_buffer::ExactBuffer::<usize>::push, &exact_usize_push_error,
        [ShapeCopy, ShapeMap, ShapeMapper, ShapeTry, ShapeResidual], times(copies, selected.rank)?)?;
    let [u0, u1, u2, u3, u4, u5, u6] = bounded_utf8_rows(&exact_utf8_error,
        &std::mem::drop::<std::string::FromUtf8Error>, keys)?;
    Ok([
        bounded_plain_row::<&mut std::ops::Range<usize>, Option<usize>>(
            BoundedRowKey::GammaInitializeAdvance, 1, 1,
            if selected.first && selected.gamma { advances(selected.elements)? } else { 0 })?,
        g0, g1, g2, g3, g4,
        bounded_plain_row::<&mut std::slice::Iter<'_, u8>, Option<&u8>>(
            BoundedRowKey::KeyCopyAdvance, 1, 1, times(keys, advances(selected.key_bytes)?)?)?,
        k0, k1, k2, k3, k4,
        u0, u1, u2, u3, u4, u5, u6,
        bounded_plain_row::<&mut std::slice::Iter<'_, usize>, Option<&usize>>(
            BoundedRowKey::ShapeCopyAdvance, 1, 1, times(copies, advances(selected.rank)?)?)?,
        s0, s1, s2, s3, s4,
        bounded_plain_row::<&mut std::vec::Drain<'_, Snapshot>, Option<Snapshot>>(BoundedRowKey::SnapshotAdvance, 1, 1,
            if selected.last && d.snapshots == d.snapshot_capacity { advances(d.snapshots)? } else { 0 })?,
        bounded_plain_row::<(&mut Vec<Snapshot>, Snapshot), ()>(BoundedRowKey::SnapshotMove, 3, 1,
            if selected.last && d.snapshots == d.snapshot_capacity { d.snapshots } else { 0 })?,
        // Apply rechecks immutable selection on its actual borrowed owner. The
        // query's rank/key rows cannot be reused as payment for this second call.
        bounded_plain_row::<&mut std::slice::Iter<'_, usize>, Option<&usize>>(
            BoundedRowKey::RankAdvance, 1, 1, advances(selected.rank)?)?,
        bounded_row::<(usize, &usize), usize>(BoundedRowKey::RankItem, 2, 1, selected.rank)?,
        bounded_plain_row::<(&str, &str), bool>(BoundedRowKey::KeyComparison, 1, 1, selected.key_bytes)?,
        bounded_row::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan, (usize, usize)), ()>(
            BoundedRowKey::ApplyControl, 42, 20, 1)?,
    ])
}

fn bounded_helper_headers() -> [usize; 20] {
    // Typed helper owners and iterator state, separate from heap payload. A
    // logical union of real complete types, NOT an invented tuple/ABI frame.
    // Box -> Vec transfer shares backing; two header move slots may coexist.
    [
        size_of::<pllm_core::exact_buffer::ExactBuffer<i64>>(),
        size_of::<pllm_core::exact_buffer::ExactBuffer<u8>>(),
        size_of::<pllm_core::exact_buffer::ExactBuffer<usize>>(),
        size_of::<pllm_core::exact_buffer::ExactBuffer<Snapshot>>(),
        size_of::<Box<[i64]>>(), size_of::<Box<[u8]>>(), size_of::<Box<[usize]>>(),
        size_of::<Vec<i64>>(), size_of::<Vec<u8>>(), size_of::<Vec<usize>>(),
        size_of::<Vec<Snapshot>>(), size_of::<String>(), size_of::<std::string::FromUtf8Error>(),
        size_of::<std::ops::Range<usize>>(), size_of::<std::slice::Iter<'_, u8>>(),
        size_of::<std::slice::Iter<'_, usize>>(), size_of::<std::vec::Drain<'_, Snapshot>>(),
        size_of::<PublicFile>(), size_of::<PublicFile>(), size_of::<SourceTensor>(),
    ]
}

fn bounded_header_row() -> Q<BoundedRow> {
    let headers = bounded_helper_headers().into_iter().try_fold(0usize, plus)?;
    Ok(BoundedRow { key: BoundedRowKey::AcquisitionHeaders,
        calls: 0, controls: 0, repetitions: 1, bytes: times(2, headers)? })
}

pub(super) fn bounded_apply_local(d: QueryDimensions, selected: SelectedAppend) -> Q<BoundedEnvelope> {
    let mut local = reduce_bounded_rows(bounded_apply_rows(d, selected)?)?;
    let slots = reduce_bounded_rows([bounded_header_row()?])?;
    local.work = add(local.work, slots.work)?;
    local.inline_bytes = plus(local.inline_bytes, slots.inline_bytes)?;
    // ONE qualified source-owner leaf, with these exact geometry/frame/selection
    // inputs. Its (work, inline) partition owns scanner/exact-norm source work;
    // upper adds no second local norm lifecycle/retirement tariff. External
    // PendingRemainingRetirement/NormConstructFinishRetire remain qualification
    // and OUT-OF-LEAF ownership/cleanup obligations, not another payment for the
    // same in-leaf moved-live-owner retirement. PublicCancelRetirement and final
    // directory/root/remaining-Collection retirement remain external too. All
    // are Unresolved in production. Do not infer native backing or release from
    // this tuple, or replace it with the ordinary allocating diagnostic quote.
    let scanner = super::super::compact_publisher_scan::quote::bounded_local_envelope(
        selected.elements, selected.columns, selected.gamma, d.offset, d.frame_bytes,
        selected.norm, selected.first, selected.last)
        .map_err(|_| AppendQuoteError::Bounds)?;
    local.work = add(local.work, scanner.0)?;
    local.inline_bytes = plus(local.inline_bytes, scanner.1)?;
    Ok(local)
}
impl Dependencies {
    fn unresolved() -> Self {
        Self { entries: IMPORTS.into_iter().map(|id| (id, Contract::Unresolved)).collect() }
    }
    fn contract(&self, id: Import) -> Q<&Contract> {
        let mut matches = self.entries.iter().filter(|(key, _)| *key == id);
        let value = matches.next().ok_or(AppendQuoteError::Unresolved(id))?;
        if matches.next().is_some() { return Err(AppendQuoteError::Inconsistent("duplicate import")); }
        Ok(&value.1)
    }
}

// Selected file body only: no manifest or controller increment, no second
// scanner/encoded/norm charge, and no remaining-owner retirement or backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SelectedFileDelta { work: u64, apply_local_bytes: usize }

fn selected_file_leaf<T>(quote: Option<T>) -> Q<T> {
    quote.ok_or(AppendQuoteError::Bounds)
}

impl SelectedFileDelta {
    fn include(&mut self, leaf: PublicFileLogicalWork, count: u64) -> Q<()> {
        let scaled = selected_file_leaf(leaf.checked_scale(count))?;
        let work = add(self.work, selected_file_leaf(scaled.total_work())?)?;
        let apply_local_bytes = plus(self.apply_local_bytes, scaled.control_bytes)?;
        *self = Self { work, apply_local_bytes };
        Ok(())
    }
}

// Keep dormant: U does not prepay quote evaluation. These numbers neither
// fund the second selection in A nor witness ownership through A and cleanup.
#[allow(dead_code)]
fn selected_file_delta(d: QueryDimensions, selected: SelectedAppend) -> Q<SelectedFileDelta> {
    let raw = selected_file_leaf(public_write_logical_quote_v1(d.frame_bytes))?;
    // Core v1 owns the raw write body (including its failed Pending); returns
    // zero owned bytes. Reserve only its logical control union in C.
    let mut delta = SelectedFileDelta {
        work: add(add(raw.helper_calls, raw.visits)?, raw.potential_bytes)?,
        apply_local_bytes: raw.control_bytes,
    };
    if selected.first || selected.last {
        let lifecycle = selected_file_leaf(public_file_lifecycle_logical_quote_v1())?;
        // Encoded and raw share the same logical rows but are separate owners.
        const ROLES: u64 = 2;
        if selected.first {
            let interior = selected_file_leaf(directory_interior_logical_quote_v1(
                DirectoryLogicalCase::OwnedFallback))?;
            // Each computed prepare reserves three possible paths and one
            // check; these are branch unions, not observed failure traversals.
            delta.include(lifecycle.create_computed_in, ROLES)?;
            delta.include(interior.path, ROLES * 3)?;
            delta.include(interior.check, ROLES)?;
        }
        if selected.last {
            delta.include(lifecycle.finish_file, ROLES)?;
        }
    }
    Ok(delta)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role { Encoded, Raw }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Identity { original: u64, cursor: usize, association: u64, occurrence: u64, role: Role }
#[derive(Clone, Copy, Debug)]
struct PriorValue {
    key_capacity: usize, shape_capacity: usize, gamma_capacity: usize, norm_bytes: usize,
}
#[derive(Clone, Copy, Debug)]
struct Capacities {
    key: usize, shape: usize, gamma: usize,
    snapshots_len: usize, snapshots_capacity: usize, shapes_len: usize,
    tensor_population: usize, norm_population: usize,
    tensor_old: Option<PriorValue>, norm_old: Option<PriorValue>,
    manifest_baseline: usize, collection_baseline: usize,
    used: usize, manifest_charge: usize, collection_charge: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CustodyFacts { Legacy, Pending, Started, Failed, RetireFailed, Retired }
struct AppendFacts {
    original: u64, root: u64, directory_original: u64, association: u64,
    cursor: usize, construction: u64,
    shape: Vec<usize>, key_len: usize, expected_key_len: usize,
    key_matches: bool, supplied_offset: usize, offset: usize, byte_len: usize,
    visits: u64, ready: bool, collecting: bool, failed: bool,
    public: bool, compact_present: bool, retained: bool, raw_host: bool, custody: CustodyFacts,
    gamma: bool, norm: Option<(usize, usize, usize)>,
    scanner_live: bool, encoded: Option<Identity>, raw: Option<Identity>,
    scanner_offset: Option<usize>, encoded_written: Option<usize>, raw_written: Option<usize>,
    gamma_live: bool, norm_live: bool,
    capacities: Capacities,
}

/// Concrete terminal expressions, not one aggregate "failure" helper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Site {
    AbsentCompact, Readiness, WrongStage, WorkOverflow, Admission, Root, ShapeLookup, KeyOrder,
    ShapeMultiply(usize), FrameEmpty, FrameLength, FrameAlignment, FrameEnd,
    ScanNew, EncodedSize, EncodedNew, RawSize, RawNew, GammaNew, GammaCapacity,
    NormNew, MissingScan, MissingEncoded, ScannerFailure, ScannerWriteFailure, RawMissing, RawFailure,
    OffsetOverflow, ScanMissingFinish, ScanFinish, EncodedMissingFinish,
    EncodedFinish, RawMissingFinish, RawFinish, Digest, NormFinish,
    TensorInsertUnwind, NormInsertUnwind, SnapshotPushUnwind, Success,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AppendPath { site: Site, unwind: bool }
impl AppendPath {
    fn phase(self) -> bool {
        !matches!(self.site, Site::AbsentCompact | Site::Readiness | Site::WrongStage | Site::WorkOverflow)
    }
    fn apply(self) -> bool { self.phase() && self.site != Site::Admission }
    fn error(self) -> bool { self.site != Site::Success && !self.unwind }
    fn at_least(self, stage: u8) -> bool { self.stage() >= stage }
    fn stage(self) -> u8 {
        match self.site {
            Site::AbsentCompact | Site::Readiness => 0, Site::WrongStage => 1, Site::WorkOverflow => 2,
            Site::Admission => 3, Site::Root => 4, Site::ShapeLookup => 5,
            Site::KeyOrder => 6, Site::ShapeMultiply(_) => 7,
            Site::FrameEmpty | Site::FrameLength | Site::FrameAlignment | Site::FrameEnd => 8,
            Site::ScanNew => 9, Site::EncodedSize => 10, Site::EncodedNew => 11,
            Site::RawSize => 12, Site::RawNew => 13, Site::GammaNew => 14,
            Site::GammaCapacity => 15, Site::NormNew => 16,
            Site::MissingScan => 17, Site::MissingEncoded => 18,
            Site::ScannerFailure | Site::ScannerWriteFailure => 19,
            Site::RawMissing => 20, Site::RawFailure => 21, Site::OffsetOverflow => 22,
            Site::ScanMissingFinish => 23, Site::ScanFinish => 24,
            Site::EncodedMissingFinish => 25, Site::EncodedFinish => 26,
            Site::RawMissingFinish => 27, Site::RawFinish => 28, Site::Digest => 29,
            Site::TensorInsertUnwind => 30, Site::NormFinish => 31,
            Site::NormInsertUnwind => 32, Site::SnapshotPushUnwind => 33, Site::Success => 34,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowKind { Call, Control, Payload }
#[derive(Clone, Debug)]
struct Endpoint {
    name: &'static str, ty: &'static str, bytes: usize, alignment: usize, occurrences: usize,
}
fn endpoint<T>(name: &'static str, occurrences: usize) -> Endpoint {
    Endpoint { name, ty: std::any::type_name::<T>(), bytes: size_of::<T>(),
        alignment: align_of::<T>(), occurrences }
}
#[derive(Clone, Debug)]
struct ExpressionRow {
    family: u8, expression: &'static str, kind: RowKind, events: usize,
    repetitions: usize, endpoints: Vec<Endpoint>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Work { k: u64, v: u64, p: u64 }
impl Work {
    fn zero() -> Self { Self { k: 0, v: 0, p: 0 } }
    fn add(self, rhs: Self) -> Q<Self> {
        let value = Self { k: add(self.k, rhs.k)?, v: add(self.v, rhs.v)?, p: add(self.p, rhs.p)? };
        value.total()?;
        Ok(value)
    }
    fn total(self) -> Q<u64> { add(add(self.k, self.v)?, self.p) }
}
fn add(a: u64, b: u64) -> Q<u64> { a.checked_add(b).ok_or(AppendQuoteError::Bounds) }
fn mul(a: u64, b: u64) -> Q<u64> { a.checked_mul(b).ok_or(AppendQuoteError::Bounds) }
fn number(a: usize) -> Q<u64> { u64::try_from(a).map_err(|_| AppendQuoteError::Bounds) }
fn plus(a: usize, b: usize) -> Q<usize> { a.checked_add(b).ok_or(AppendQuoteError::Bounds) }
fn times(a: usize, b: usize) -> Q<usize> { a.checked_mul(b).ok_or(AppendQuoteError::Bounds) }

impl ExpressionRow {
    fn extent(&self) -> Q<usize> {
        self.endpoints.iter().try_fold(0, |s, e| plus(s, times(e.bytes, e.occurrences)?))
    }
    fn work(&self) -> Q<Work> {
        let b = number(self.extent()?)?;
        let c = number(self.repetitions)?;
        match self.kind {
            RowKind::Call => Ok(Work { k: c, v: 0, p: mul(mul(2, b)?, c)? }),
            RowKind::Control => Ok(Work { k: 0, v: mul(number(self.events)?, c)?,
                p: mul(mul(mul(2, b)?, add(number(self.events)?, 1)?)?, c)? }),
            RowKind::Payload => Ok(Work { k: 0, v: 0, p: mul(b, c)? }),
        }
    }
}

#[derive(Debug)]
struct ImportUse { id: Import, expression: &'static str, occurrences: usize }
#[derive(Debug)]
struct ResidentObligations {
    // Lower bounds on observed backing only. Allocation results and error String
    // capacity still require ResidentCapacity; these are not certified peaks.
    gamma_bytes: usize, shape_bytes: usize, keys: usize, snapshot_bytes: usize,
    tree_bytes: usize, norm_hull: usize, displaced_bytes: usize,
    manifest_need: usize, collection_need: usize, prospective_total: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Disposition { Remains, LeafRetired, FinishRetired, FinishedBacking, CleanupRetired }
#[derive(Clone, Copy, Debug)]
struct OwnerEndpoint { identity: Identity, disposition: Disposition }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LogicalOwnerKind { Pending, SnapshotHandle, LastFileBacking }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LogicalOwnerTiming {
    // Reached source cleanup boundary, NOT a native retirement receipt.
    ReachedCleanup,
    // Attached to escaped/live owner; not executed by this append prefix.
    FutureReserve,
}
#[derive(Clone, Copy, Debug)]
struct LogicalOwnerObligation {
    identity: Identity, kind: LogicalOwnerKind, timing: LogicalOwnerTiming,
    logical: PublicFileLogicalWork,
}
#[derive(Debug)]
struct LifecycleContribution {
    // Conditional body case, never authenticated ActualDirectoryBody provenance.
    conditional_directory: Option<DirectoryLogicalCase>,
    work: Work, reserved_work: Work, control_union: usize,
    future_control_union: usize,
    creates: usize, finishes: usize,
}
impl LifecycleContribution {
    fn empty() -> Self { Self { conditional_directory: None, work: Work::zero(),
        reserved_work: Work::zero(), control_union: 0, future_control_union: 0, creates: 0, finishes: 0 } }
    fn include(&mut self, logical: PublicFileLogicalWork, future: bool) -> Q<()> {
        logical.total_work().ok_or(AppendQuoteError::Bounds)?;
        // Deliberately NOT ExpressionRow::work(): leaf V/P use another recipe.
        let work = Work { k: logical.helper_calls, v: logical.visits, p: logical.potential_bytes };
        if future { self.reserved_work = self.reserved_work.add(work)?; }
        else { self.work = self.work.add(work)?; }
        if future { self.future_control_union = plus(self.future_control_union, logical.control_bytes)?; }
        else { self.control_union = plus(self.control_union, logical.control_bytes)?; }
        Ok(())
    }
}
#[derive(Debug)]
struct LifetimeTrace {
    owners: Vec<OwnerEndpoint>, creations: usize,
    logical_obligations: Vec<LogicalOwnerObligation>,
    encoded_write_bytes: usize, raw_write_bytes: usize, finishes: usize,
    tensor_insertions: usize, norm_insertions: usize, snapshots: usize,
    replaced_tensor: bool, replaced_norm: bool,
    payload_before_map_clear: bool, public_checked: bool, public_cancel: bool,
    custody_failed: bool, legacy_retired: bool, outer_retired_assignment: bool,
    error_escapes: bool, gamma_transferred_not_zeroized: bool,
    snapshot_growth_required: bool,
    temporary_encoded_backing_retired: bool,
    scanner_offset_after: Option<usize>, collection_offset_after: usize,
}
#[derive(Debug)]
struct AppendInventory {
    profile: SourceProfile,
    path: AppendPath, rows: Vec<ExpressionRow>, imports: Vec<ImportUse>,
    // Definition-specific ABI observations only: not initialized runtime slots,
    // authority, or an extra charge for witness references/factory invocation.
    callback_abi: Vec<CallableAbi>,
    local: Work, delegated_leaf: u64, logical_inline_union: usize,
    lifecycle: LifecycleContribution,
    transient_scanner_content: usize,
    // None means dynamic native content unresolved, NOT zero returned bytes.
    escaped_error_content: Option<usize>,
    resident: ResidentObligations, lifetime: LifetimeTrace,
}

// No total on AppendInventory: this is an OPEN, independently inspectable local
// inventory. Only the closure gate below can form ClosedAppendQuote.
#[derive(Debug)]
struct ClosedAppendQuote {
    profile: SourceProfile,
    logical_work: u64, logical_inline_union: usize, backing_obligation: usize,
    escaped_capacity_obligation: usize, original: u64,
    paths: Vec<AppendInventory>,
    // Even a future production closed logical quote cannot pay for invocation.
    predecessor_still_required: bool,
    #[cfg(test)] synthetic_imports_only: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceProfile {
    DefaultCfgStripped,
    // Actual size_of/align_of under cfg(test), but no diagnostic hook/drop work
    // included in K/V/P. Never reinterpret this as a complete test-profile fee.
    InstrumentedLayoutsDefaultEvents,
}
fn source_profile() -> SourceProfile {
    if cfg!(test) { SourceProfile::InstrumentedLayoutsDefaultEvents }
    else { SourceProfile::DefaultCfgStripped }
}

macro_rules! control {
    ($rows:expr, $a:expr, $expr:expr, $e:expr, $c:expr; $($name:literal => $t:ty),+ $(,)?) => {
        $rows.push(ExpressionRow { family: $a, expression: $expr, kind: RowKind::Control,
            events: $e, repetitions: $c,
            endpoints: vec![$(endpoint::<$t>($name, 1)),+] });
    };
}
fn call<A, T>(rows: &mut Vec<ExpressionRow>, family: u8, expression: &'static str, count: usize) {
    rows.push(ExpressionRow { family, expression, kind: RowKind::Call, events: 0,
        repetitions: count, endpoints: vec![
            endpoint::<A>("formal argument tuple (including padding)", 1),
            endpoint::<T>("formal return", 1), endpoint::<T>("received return", 1),
        ] });
}
fn propagate<T>(rows: &mut Vec<ExpressionRow>, family: u8, expr: &'static str, count: usize) {
    control!(rows, family, expr, 3, count;
        "branch ControlFlow" => Flow<T>, "formal residual" => Residual,
        "received residual" => Residual, "formal error" => Error, "received error" => Error);
}
fn select<T>(rows: &mut Vec<ExpressionRow>, family: u8, expr: &'static str, count: usize) {
    call::<(&mut Option<T>,), Option<T>>(rows, family, expr, count);
    call::<(Option<T>, Error), R<T>>(rows, family, "taken.ok_or(Error::Binding)", count);
    propagate::<T>(rows, family, "taken? branch/residual", count);
}

#[derive(Clone, Copy, Debug)]
struct Layout {
    size: usize, alignment: usize, shared: usize, shared_alignment: usize,
    mutable: usize, mutable_alignment: usize,
}
fn layout<T>(value: &T) -> Layout {
    Layout { size: size_of_val(value), alignment: align_of::<T>(),
        shared: size_of::<&T>(), shared_alignment: align_of::<&T>(),
        mutable: size_of::<&mut T>(), mutable_alignment: align_of::<&mut T>() }
}

#[derive(Clone, Debug)]
struct AbiSlot { role: &'static str, ty: &'static str, size: usize, alignment: usize }
fn abi_slot<T>(role: &'static str) -> AbiSlot {
    AbiSlot { role, ty: std::any::type_name::<T>(), size: size_of::<T>(), alignment: align_of::<T>() }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FactoryChronology { InlineConst, RuntimePriced }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureQualification { None, BorrowedElements, BorrowedKeyFrameAndScalarOffset }
#[derive(Clone, Debug)]
struct CallableAbi {
    definition: &'static str, actual: Layout, factory: FactoryChronology,
    captures: CaptureQualification, slots: Vec<AbiSlot>,
}
fn callable_record<F, FactoryArgs, AdapterArgs, Invocation, Return, Receiver, Dispatch>(
    definition: &'static str, actual: F, factory: FactoryChronology, captures: CaptureQualification,
) -> CallableAbi {
    CallableAbi { definition, actual: layout(&actual), factory, captures, slots: vec![
        abi_slot::<F>("actual F"), abi_slot::<&F>("shared F witness"), abi_slot::<&mut F>("mutable F witness"),
        abi_slot::<FactoryArgs>("whole padded factory arguments"),
        abi_slot::<F>("factory formal return"), abi_slot::<F>("factory received return"),
        abi_slot::<AdapterArgs>("whole padded adapter arguments"),
        abi_slot::<Receiver>("adapter receiver"), abi_slot::<Dispatch>("actual dispatch self"),
        abi_slot::<(Dispatch, Invocation)>("whole padded dispatch self and invocation"),
        abi_slot::<Invocation>("whole padded sent invocation"),
        abi_slot::<Invocation>("whole padded received invocation"),
        abi_slot::<Return>("callback formal result"), abi_slot::<Return>("callback received result"),
    ] }
}

// All six F values come from their actual lexical factories. Placeholder key /
// frame values in an inactive query witness types and short capture loans only;
// they cannot authenticate provenance or close the private ingress ABI import.
fn complete_callable_abi(key: &str, offset: usize, bytes: &[u8], elements: &usize) -> Vec<CallableAbi> {
    complete_callable_abi_specialized(key, offset, bytes, elements, false)
}
fn complete_callable_abi_specialized(key: &str, offset: usize, bytes: &[u8], elements: &usize,
    typed: bool) -> Vec<CallableAbi> {
    fn readiness<F: FnOnce(&CompactDirectoryCustody) -> bool>(f: F) -> CallableAbi {
        let mut a = callable_record::<F, (), (Option<&CompactDirectoryCustody>, F),
            (&CompactDirectoryCustody,), bool, Option<&CompactDirectoryCustody>, F>(
            "readiness", f, FactoryChronology::InlineConst, CaptureQualification::None);
        a.slots.extend([abi_slot::<bool>("adapter formal result"), abi_slot::<bool>("adapter received result"),
            abi_slot::<&CompactDirectoryCustody>("c body binding")]);
        a
    }
    fn rank<F: FnMut(usize, &usize) -> R<usize>>(f: F) -> CallableAbi {
        let mut a = callable_record::<F, (), (&mut std::slice::Iter<'_, usize>, usize, F),
            (usize, &usize), R<usize>, &mut std::slice::Iter<'_, usize>, &mut F>(
            "rank", f, FactoryChronology::InlineConst, CaptureQualification::None);
        a.slots.extend([abi_slot::<R<usize>>("adapter formal result"),
            abi_slot::<R<usize>>("adapter received result"), abi_slot::<Flow<usize>>("branch ControlFlow"),
            abi_slot::<Residual>("formal residual"), abi_slot::<Residual>("received residual"),
            abi_slot::<Error>("formal residual Error"), abi_slot::<Error>("received residual Error"),
            abi_slot::<usize>("n body binding"), abi_slot::<&usize>("d body binding")]);
        a
    }
    fn end<F: FnOnce(usize) -> bool>(f: F) -> CallableAbi {
        let mut a = callable_record::<F, (&usize,), (Option<usize>, F), (usize,), bool, Option<usize>, F>(
            "checked_end", f, FactoryChronology::RuntimePriced, CaptureQualification::BorrowedElements);
        a.slots.extend([abi_slot::<bool>("adapter formal result"), abi_slot::<bool>("adapter received result"),
            abi_slot::<&usize>("captured elements loan"), abi_slot::<usize>("borrowed elements referent"),
            abi_slot::<usize>("end body binding")]);
        a
    }
    fn norm<F: FnOnce(&(usize, usize, usize)) -> R<source_norms::BlockScan>>(f: F) -> CallableAbi {
        let mut a = callable_record::<F, (), (Option<&(usize, usize, usize)>, F),
            (&(usize, usize, usize),), R<source_norms::BlockScan>, Option<&(usize, usize, usize)>, F>(
            "norm", f, FactoryChronology::InlineConst, CaptureQualification::None);
        a.slots.extend([abi_slot::<Option<R<source_norms::BlockScan>>>("adapter formal result"),
            abi_slot::<Option<R<source_norms::BlockScan>>>("adapter received result"),
            abi_slot::<(Option<R<source_norms::BlockScan>>,)>("whole padded transpose arguments"),
            abi_slot::<R<Option<source_norms::BlockScan>>>("transpose formal result"),
            abi_slot::<R<Option<source_norms::BlockScan>>>("transpose received result"),
            abi_slot::<Flow<Option<source_norms::BlockScan>>>("branch ControlFlow"),
            abi_slot::<Residual>("formal residual"), abi_slot::<Residual>("received residual"),
            abi_slot::<Error>("formal residual Error"), abi_slot::<Error>("received residual Error"),
            abi_slot::<(usize, usize, usize)>("borrowed tuple referent"),
            abi_slot::<usize>("r body binding"), abi_slot::<usize>("c body binding"), abi_slot::<usize>("b body binding")]);
        a
    }
    fn gamma<F: FnOnce(Zeroizing<Vec<i64>>) -> Vec<i64>>(f: F) -> CallableAbi {
        let mut a = callable_record::<F, (), (Option<Zeroizing<Vec<i64>>>, F),
            (Zeroizing<Vec<i64>>,), Vec<i64>, Option<Zeroizing<Vec<i64>>>, F>(
            "gamma_extraction", f, FactoryChronology::InlineConst, CaptureQualification::None);
        a.slots.extend([abi_slot::<Option<Vec<i64>>>("adapter formal result"),
            abi_slot::<Option<Vec<i64>>>("adapter received result"),
            abi_slot::<&mut Zeroizing<Vec<i64>>>("DerefMut and empty shell disposal receiver"),
            abi_slot::<&mut Vec<i64>>("DerefMut result / mem::take receiver"),
            abi_slot::<(&mut Vec<i64>,)>("whole padded mem::take arguments"),
            abi_slot::<Zeroizing<Vec<i64>>>("v body binding")]);
        a
    }
    fn apply<F>(f: F) -> CallableAbi
    where F: for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>, &'o OriginalSourcePlan) -> R<()> {
        let mut a = callable_record::<F, (&str, usize, &[u8]),
            (&mut SourceCollector<Collection>, usize, usize, u64, F),
            (&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), R<()>, &mut SourceCollector<Collection>, F>(
            "apply", f, FactoryChronology::RuntimePriced, CaptureQualification::BorrowedKeyFrameAndScalarOffset);
        a.slots.extend([abi_slot::<R<()>>("adapter formal result"), abi_slot::<R<()>>("adapter received result"),
            abi_slot::<Flow<()>>("branch ControlFlow"), abi_slot::<Residual>("formal residual"),
            abi_slot::<Residual>("received residual"), abi_slot::<Error>("formal residual Error"),
            abi_slot::<Error>("received residual Error"), abi_slot::<&str>("captured key loan"),
            abi_slot::<usize>("captured offset scalar"), abi_slot::<&[u8]>("captured frame loan"),
            abi_slot::<&mut Collection>("state body binding"), abi_slot::<SourceRecords<'_>>("records body binding"),
            abi_slot::<&OriginalSourcePlan>("original body binding")]);
        a
    }
    vec![readiness(readiness_callback()), rank(shape_product_callback()), end(checked_end_callback(elements)),
        norm(norm_constructor_callback()), gamma(gamma_extraction_callback()),
        if typed { apply(append_apply_typed(key, offset, bytes)) }
        else { apply(append_apply(key, offset, bytes)) }]
}
fn callback_rows<E, T, F: FnOnce(E) -> T>(rows: &mut Vec<ExpressionRow>, family: u8,
    expr: &'static str, value: F, count: usize)
{
    // expression, adapter formal, FnOnce self; padded sent/received invocation
    // tuples; body binding; formal/received CALLBACK return only. Each adapter
    // below separately owns its concrete receiver and mapped-container returns.
    let endpoints = vec![endpoint::<F>("expression", 3),
        endpoint::<(E,)>("invocation tuples", 2), endpoint::<E>("body binding", 1),
        endpoint::<T>("return endpoints", 2)];
    let _ = value; // F is inferred from the actual definition, never a fn pointer.
    rows.push(ExpressionRow { family, expression: expr, kind: RowKind::Control,
        events: 4, repetitions: count, endpoints });
    // Dispatch K only: endpoints already owned by the Ctl row.
    rows.push(ExpressionRow { family, expression: "FnOnce callback dispatch only",
        kind: RowKind::Call, events: 0, repetitions: count, endpoints: vec![] });
}

fn result_mapper<S, E, T, F: FnOnce(E) -> T>(
    rows: &mut Vec<ExpressionRow>, family: u8, expr: &'static str, value: F, count: usize,
) {
    callback_rows(rows, family, expr, value, count);
    // Producer's formal/received Result<S,E> belongs to its imported body. Moving
    // it into map_err initializes this distinct ADAPTER RECEIVER occurrence.
    // Error callback returns T; map_err returns Result<S,T>, not T.
    control!(rows, family, "map_err concrete receiver/mapped Result endpoints", 1, count;
        "adapter receiver" => Result<S, E>,
        "adapter formal return" => Result<S, T>,
        "adapter received return" => Result<S, T>);
    call::<(), ()>(rows, family, "map_err adapter dispatch (endpoints above)", count);
}

fn allocation_mapper<S>(rows: &mut Vec<ExpressionRow>, family: u8, expr: &'static str, count: usize) {
    result_mapper::<S, String, Error, _>(rows, family, expr, allocation, count);
    // Conservative error alternative: allocation(String) ignores its owned
    // String. Its backing drops here, once, not in the producer or residual.
    // This Call owns the single disposal &mut String endpoint; no second
    // receiver Ctl or second String/backing initialization is manufactured.
    call::<(&mut String,), ()>(rows, family, "drop ignored allocation String", count);
}
fn expected_identity(f: &AppendFacts, role: Role) -> Identity {
    Identity { original: f.original, cursor: f.cursor, association: f.association,
        occurrence: f.construction, role }
}
fn validate_observations(f: &AppendFacts) -> Q<()> {
    let c = f.capacities;
    if !f.compact_present {
        // Compact observations must be empty. Caller identity/used bytes do not
        // imply a Collection, charge, directory or authenticated predecessor.
        if !f.public || f.retained || f.custody != CustodyFacts::Legacy
            || f.ready || f.collecting || f.failed || f.root != 0 || f.directory_original != 0
            || f.association != 0 || f.cursor != 0 || f.construction != 0 || !f.shape.is_empty()
            || f.expected_key_len != 0 || f.offset != 0 || f.visits != 0 || f.gamma || f.norm.is_some()
            || f.scanner_live || f.encoded.is_some() || f.raw.is_some() || f.scanner_offset.is_some()
            || f.encoded_written.is_some() || f.raw_written.is_some() || f.gamma_live || f.norm_live
            || c.key != 0 || c.shape != 0 || c.gamma != 0 || c.snapshots_len != 0
            || c.snapshots_capacity != 0 || c.shapes_len != 0 || c.tensor_population != 0
            || c.norm_population != 0 || c.tensor_old.is_some() || c.norm_old.is_some()
            || c.manifest_baseline != 0 || c.collection_baseline != 0
            || c.manifest_charge != 0 || c.collection_charge != 0
        { return Err(AppendQuoteError::Inconsistent("absent compact observations")); }
        if f.original == 0 { return Err(AppendQuoteError::Inconsistent("caller identity")); }
        return Ok(());
    }
    if f.retained != (f.custody != CustodyFacts::Legacy)
        || f.ready != matches!(f.custody, CustodyFacts::Legacy | CustodyFacts::Started)
    { return Err(AppendQuoteError::Inconsistent("custody/readiness facts")); }
    if f.original == 0 || f.directory_original != f.original || f.construction == 0 {
        return Err(AppendQuoteError::Inconsistent("original/directory/construction identity"));
    }
    if c.key < f.key_len || c.shape < f.shape.len() || c.snapshots_len > c.snapshots_capacity
        || c.snapshots_len > c.shapes_len || f.cursor > c.shapes_len
        || c.snapshots_len != f.cursor
    { return Err(AppendQuoteError::Inconsistent("observed capacity/cursor")); }
    for (owner, role) in [(f.encoded, Role::Encoded), (f.raw, Role::Raw)] {
        if owner.is_some_and(|id| id != expected_identity(f, role)) {
            return Err(AppendQuoteError::Inconsistent("Pending identity"));
        }
    }
    if f.offset == 0 && (f.scanner_live || f.encoded.is_some() || f.raw.is_some()
        || f.gamma_live || f.norm_live)
    { return Err(AppendQuoteError::Inconsistent("first frame replaces live owner")); }
    if f.scanner_offset != f.scanner_live.then_some(f.offset)
        || f.encoded_written != if f.encoded.is_some() { Some(times(f.offset, 8)?) } else { None }
        || f.raw_written != if f.raw.is_some() { Some(times(f.offset, 4)?) } else { None }
    { return Err(AppendQuoteError::Inconsistent("live owner offset/length identity")); }
    if c.tensor_old.is_some() && c.tensor_population == 0
        || c.norm_old.is_some() && c.norm_population == 0
    { return Err(AppendQuoteError::Inconsistent("last-wins population")); }
    // Existing charge shells are already inside used, not added again.
    c.used.checked_sub(plus(c.manifest_charge, c.collection_charge)?)
        .ok_or(AppendQuoteError::Inconsistent("charges exceed used"))?;
    Ok(())
}

fn candidates(f: &AppendFacts) -> Q<(Vec<AppendPath>, Option<usize>)> {
    validate_observations(f)?;
    let path = |site| AppendPath { site, unwind: false };
    if !f.compact_present { return Ok((vec![path(Site::AbsentCompact)], None)); }
    if !f.ready { return Ok((vec![path(Site::Readiness)], None)); }
    if !f.collecting { return Ok((vec![path(Site::WrongStage)], None)); }
    let length = number(f.byte_len)?;
    if length.checked_add(1).and_then(|n| f.visits.checked_mul(n)).is_none() {
        return Ok((vec![path(Site::WorkOverflow)], None));
    }
    let mut paths = vec![path(Site::Admission)];
    if f.failed { return Ok((paths, None)); }
    if f.root != f.original { paths.push(path(Site::Root)); return Ok((paths, None)); }
    if f.cursor == f.capacities.shapes_len {
        paths.push(path(Site::ShapeLookup)); return Ok((paths, None));
    }
    if !f.key_matches || f.key_len != f.expected_key_len || f.supplied_offset != f.offset {
        paths.push(path(Site::KeyOrder)); return Ok((paths, None));
    }
    let mut elements = 1usize;
    for (index, dimension) in f.shape.iter().enumerate() {
        match elements.checked_mul(*dimension) {
            Some(next) => elements = next,
            None => { paths.push(path(Site::ShapeMultiply(index))); return Ok((paths, None)); }
        }
    }
    let malformed = if f.byte_len == 0 { Some(Site::FrameEmpty) }
        else if f.byte_len > times(CHUNK, 4)? { Some(Site::FrameLength) }
        else if f.byte_len % 4 != 0 { Some(Site::FrameAlignment) }
        else if f.offset.checked_add(f.byte_len / 4).is_none_or(|n| n > elements) {
            Some(Site::FrameEnd)
        } else { None };
    if let Some(site) = malformed { paths.push(path(site)); return Ok((paths, Some(elements))); }
    if elements == 0 { return Err(AppendQuoteError::Inconsistent("zero valid elements")); }
    if f.offset != 0 && f.gamma_live && f.capacities.gamma != elements {
        return Err(AppendQuoteError::Inconsistent("live gamma exact capacity"));
    }
    if let Some((r, c, b)) = f.norm {
        if r == 0 || c == 0 || b == 0 || times(r, c)? != elements {
            return Err(AppendQuoteError::Inconsistent("norm geometry"));
        }
        times(b, c)?;
    }
    if f.shape.len() == 2 && (f.shape[1] == 0 || elements % f.shape[1] != 0) {
        return Err(AppendQuoteError::Inconsistent("scanner geometry"));
    }
    if f.offset == 0 {
        // Valid product/frame implies Scan::new's shape guard succeeds. Its
        // unwind frontier still exists, but do not invent a recoverable failure.
        paths.push(AppendPath { site: Site::ScanNew, unwind: true });
        // Size overflows truncate construction; no invented Pending on failure.
        if number(elements)?.checked_mul(8).is_none() {
            paths.push(path(Site::EncodedSize)); return Ok((paths, Some(elements)));
        }
        paths.push(path(Site::EncodedNew));
        if number(elements)?.checked_mul(4).is_none() {
            paths.push(path(Site::RawSize)); return Ok((paths, Some(elements)));
        }
        paths.push(path(Site::RawNew));
        if f.gamma { paths.extend([path(Site::GammaNew), path(Site::GammaCapacity)]); }
        if f.norm.is_some() { paths.push(path(Site::NormNew)); }
    } else {
        let missing = if !f.scanner_live { Some(Site::MissingScan) }
            else if f.encoded.is_none() { Some(Site::MissingEncoded) }
            else if f.gamma_live != f.gamma || f.norm_live != f.norm.is_some() {
                return Err(AppendQuoteError::Inconsistent("live gamma/norm geometry"));
            } else { None };
        if let Some(site) = missing { paths.push(path(site)); return Ok((paths, Some(elements))); }
    }
    paths.push(path(Site::ScannerFailure));
    paths.push(path(Site::ScannerWriteFailure));
    if f.offset != 0 && f.raw.is_none() {
        paths.push(path(Site::RawMissing)); return Ok((paths, Some(elements)));
    }
    paths.push(path(Site::RawFailure));
    if f.offset.checked_add(f.byte_len / 4) == Some(elements) {
        paths.extend([Site::ScanFinish, Site::EncodedFinish, Site::RawFinish, Site::Digest]
            .into_iter().map(path));
        paths.push(AppendPath { site: Site::TensorInsertUnwind, unwind: true });
        if f.norm.is_some() {
            paths.push(path(Site::NormFinish));
            paths.push(AppendPath { site: Site::NormInsertUnwind, unwind: true });
        }
        paths.push(AppendPath { site: Site::SnapshotPushUnwind, unwind: true });
    }
    paths.push(path(Site::Success));
    // A panic anywhere inside apply is conservatively covered by a reached
    // prefix candidate; it skips native/outer checked/cancel, never commits.
    let unwinds: Vec<_> = paths.iter().copied().filter(|p| p.apply() && !p.unwind)
        .map(|p| AppendPath { unwind: true, ..p }).collect();
    paths.extend(unwinds);
    Ok((paths, Some(elements)))
}

fn add_import(imports: &mut Vec<ImportUse>, id: Import, expression: &'static str, n: usize) {
    if n != 0 { imports.push(ImportUse { id, expression, occurrences: n }); }
}

macro_rules! emit_local_rows {
    ($name:ident, $outer_error:ty, $work_error:ty, $apply:ident, $typed:expr) => {
fn $name(f: &AppendFacts, p: AppendPath, elements: Option<usize>) -> Q<Vec<ExpressionRow>> {
    if !f.compact_present {
        if !$typed { return Err(AppendQuoteError::Inconsistent("legacy requires compact")); }
        return absent_compact_rows(f);
    }
    type Out<T> = Result<T, $outer_error>;
    let mut rows = Vec::new();
    let applied = usize::from(p.apply());
    let first = usize::from(f.offset == 0 && p.at_least(9));
    let final_frame = elements.is_some_and(|e| f.offset.checked_add(f.byte_len / 4) == Some(e));
    let last = usize::from(final_frame && p.at_least(23));
    let reached = |stage| usize::from(p.at_least(stage));
    if f.public {
        control!(rows, 0, "Publisher::append compact field selection", 2, 1;
            "field" => Option<Box<CompactPublisher>>, "loan" => &mut Option<Box<CompactPublisher>>,
            "selected" => Option<&mut Box<CompactPublisher>>);
        call::<(&mut CompactPublisher, &str, usize, &[u8]), Out<()>>(
            &mut rows, 0, "c.append(key,offset,data)", 1);
        control!(rows, 0, "result move to checked", 1, usize::from(!p.unwind);
            "result binding" => Out<()>);
        call::<(&mut Publisher, Out<()>), Out<()>>(
            &mut rows, 0, "self.checked(result)", usize::from(!p.unwind));
    }
    call::<(&CompactPublisher,), bool>(&mut rows, 1, "self.ready()", 1);
    call::<(&Option<CompactDirectoryCustody>,), Option<&CompactDirectoryCustody>>(
        &mut rows, 1, "custody.as_ref()", 1);
    callback_rows(&mut rows, 1, "is_none_or actual readiness callback", readiness_callback(), usize::from(f.retained));
    control!(rows, 1, "readiness Option adapter receiver/return endpoints", 1, 1;
        "adapter receiver" => Option<&CompactDirectoryCustody>,
        "adapter formal return" => bool, "adapter received return" => bool);
    call::<(), ()>(&mut rows, 1, "readiness is_none_or adapter dispatch", 1);
    control!(rows, 1, "readiness callback match/state", 2, usize::from(f.retained);
        "state referent" => CompactDirectoryState, "test" => bool);
    control!(rows, 1, "outer readiness negation/refusal branch", 2, 1;
        "outer guard" => bool);
    control!(rows, 2, "mutable Stage match", 2, reached(1);
        "stage loan" => &mut Stage, "collector loan" => &mut SourceCollector<Collection>);
    control!(rows, 2, "manifest/collection/visits field reads", 3, usize::from(p.phase() || p.site == Site::WorkOverflow);
        "manifest" => usize, "collection" => usize, "visits" => u64);
    let arithmetic = usize::from(p.phase() || p.site == Site::WorkOverflow);
    call::<(&[u8],), usize>(&mut rows, 2, "bytes.len()", arithmetic);
    control!(rows, 2, "len as u64; +1", 2, arithmetic;
        "cast" => u64, "one" => u64, "sum" => u64);
    call::<(u64, u64), Option<u64>>(&mut rows, 2, "visits.checked_mul", arithmetic);
    call::<(Option<u64>, $work_error), Result<u64, $work_error>>(&mut rows, 2, "work.ok_or(literal)", arithmetic);
    control!(rows, 2, "work? pre-phase residual conversion", 3, arithmetic;
        "flow" => ControlFlow<Result<Infallible, $work_error>, u64>,
        "residual" => Result<Infallible, $work_error>, "outward" => Out<()>);

    // A03 delegates phase/attempt internals, NOT guessed CollectorAttempt layout.
    let apply = $apply("", 0, &[]);
    fn apply_rows<F>(rows: &mut Vec<ExpressionRow>, _: &F, phase: usize, n: usize)
    where F: for<'s, 'r, 'o> FnOnce(&'s mut Collection, SourceRecords<'r>, &'o OriginalSourcePlan) -> R<()> {
        call::<(&str, usize, &[u8]), F>(rows, 3, "append_apply actual factory", phase);
        control!(rows, 3, "actual phase apply expression/formal", 2, phase;
            "expression" => F, "phase formal" => F,
            "key referent" => &str, "offset referent" => usize, "bytes referent" => &[u8]);
        control!(rows, 3, "actual phase FnOnce invocation", 3, n;
            "FnOnce self" => F,
            "sent tuple" => (&mut Collection, SourceRecords<'_>, &OriginalSourcePlan),
            "received tuple" => (&mut Collection, SourceRecords<'_>, &OriginalSourcePlan),
            "state binding" => &mut Collection, "records binding" => SourceRecords<'_>,
            "original binding" => &OriginalSourcePlan,
            "formal result" => R<()>, "received result" => R<()>);
    }
    apply_rows(&mut rows, &apply, usize::from(p.phase()), applied);
    call::<(&OwnedBudget,), &pllm_garble::shared_allocation::Budget>(
        &mut rows, 4, "state.root.budget()", applied);
    // OriginalSourcePlan::budget return is the same concrete budget reference.
    call::<(&OriginalSourcePlan,), &pllm_garble::shared_allocation::Budget>(
        &mut rows, 4, "original.budget()", applied);
    call::<(&pllm_garble::shared_allocation::Budget, &pllm_garble::shared_allocation::Budget), bool>(
        &mut rows, 4, "ptr::eq", applied);
    control!(rows, 4, "!eq; Binding branch", 2, applied; "test" => bool, "error" => Error);
    call::<(&[(String, Vec<usize>)], usize), Option<&(String, Vec<usize>)>>(
        &mut rows, 5, "shapes.get(cursor)", reached(5));
    call::<(Option<&(String, Vec<usize>)>, Error), R<&(String, Vec<usize>)>>(
        &mut rows, 5, "shape.ok_or(Binding)", reached(5));
    propagate::<&(String, Vec<usize>)>(&mut rows, 5, "shape?", reached(5));
    call::<(&String, &str), bool>(&mut rows, 5, "name != key", reached(6));
    control!(rows, 5, "offset comparison; || short circuit", 2, reached(6);
        "name binding" => &String, "shape binding" => &Vec<usize>,
        "offsets" => (usize, usize), "branch" => bool);
    let fold_count = if let Site::ShapeMultiply(i) = p.site { plus(i, 1)? }
        else if p.at_least(8) { f.shape.len() } else { 0 };
    if p.at_least(7) {
        call::<(&[usize],), std::slice::Iter<'_, usize>>(&mut rows, 5, "shape.iter()", 1);
        call::<(&mut std::slice::Iter<'_, usize>,), Option<&usize>>(&mut rows, 5,
            "fold iterator.next observations", plus(fold_count, usize::from(!matches!(p.site, Site::ShapeMultiply(_))))?);
        // The actual callback has FnMut bounds; each invocation has distinct
        // padded (usize,&usize) tuple and scalar/formal return endpoints.
        fn fold<F: FnMut(usize, &usize) -> R<usize>>(rows: &mut Vec<ExpressionRow>, _: F, n: usize) {
            call::<(&mut std::slice::Iter<'_, usize>, usize, F), R<usize>>(
                rows, 5, "Iterator::try_fold actual adapter call", 1);
            control!(rows, 5, "try_fold actual callback endpoints", 4, n;
                "expression/formal/self" => (F, F, &mut F),
                "sent tuple" => (usize, &usize), "received tuple" => (usize, &usize),
                "n binding" => usize, "d binding" => &usize,
                "formal result" => R<usize>, "received result" => R<usize>);
            rows.push(ExpressionRow { family: 5, expression: "rank FnMut invocation",
                kind: RowKind::Call, events: 0, repetitions: n, endpoints: vec![] });
        }
        fold(&mut rows, shape_product_callback(), fold_count);
        call::<(usize, usize), Option<usize>>(&mut rows, 5, "rank checked_mul", fold_count);
        call::<(Option<usize>, Error), R<usize>>(&mut rows, 5, "rank ok_or(Bounds)", fold_count);
        propagate::<usize>(&mut rows, 5, "rank successful/error propagation", fold_count);
        propagate::<usize>(&mut rows, 5, "try_fold?", 1);
    }
    let guard = reached(8);
    call::<(&[u8],), bool>(&mut rows, 5, "bytes.is_empty()", guard);
    let length_guard = usize::from(p.at_least(8) && p.site != Site::FrameEmpty);
    call::<(&[u8],), usize>(&mut rows, 5, "bytes.len() > CHUNK*4", length_guard);
    control!(rows, 5, "frame length comparison", 1, length_guard; "length" => usize, "test" => bool);
    let align_guard = usize::from(length_guard != 0 && p.site != Site::FrameLength);
    call::<(&[u8],), usize>(&mut rows, 5, "bytes.len() %4", align_guard);
    control!(rows, 5, "frame alignment comparison", 2, align_guard;
        "remainder" => usize, "test" => bool);
    let end_guard = usize::from(align_guard != 0 && p.site != Site::FrameAlignment);
    call::<(&[u8],), usize>(&mut rows, 5, "bytes.len()/4", end_guard);
    call::<(usize, usize), Option<usize>>(&mut rows, 5, "offset.checked_add(n)", end_guard);
    let element = elements.unwrap_or(0);
    fn end_factory_row<F: FnOnce(usize) -> bool>(rows: &mut Vec<ExpressionRow>, _: &F, n: usize) {
        call::<(&usize,), F>(rows, 5, "checked_end_callback actual factory", n);
    }
    end_factory_row(&mut rows, &checked_end_callback(&element), end_guard);
    let end_callback = usize::from(end_guard != 0 && f.offset.checked_add(f.byte_len / 4).is_some());
    callback_rows(&mut rows, 5, "actual checked-end predicate", checked_end_callback(&element), end_callback);
    control!(rows, 5, "checked-end Option adapter receiver/return endpoints", 1, end_guard;
        "adapter receiver" => Option<usize>,
        "adapter formal return" => bool, "adapter received return" => bool);
    call::<(), ()>(&mut rows, 5, "checked-end is_none_or adapter dispatch", end_guard);
    control!(rows, 5, "end predicate capture/referent and guard branch", 3, end_guard;
        "captured referent" => usize, "guard result" => bool);

    control!(rows, 6, "offset==0", 1, reached(9); "offset" => usize, "first" => bool);
    control!(rows, 6, "shape.len()==2; shape[1]; Some/None", 3, first;
        "shape receiver" => &Vec<usize>, "rank" => usize, "column" => usize,
        "columns" => Option<usize>);
    if !$typed {
        allocation_mapper::<Scan>(&mut rows, 6, "Scan::new.map_err(allocation String)", first);
    }
    propagate::<Scan>(&mut rows, 6, "Scan::new?", first);
    control!(rows, 6, "state.scan=Some(scan); replaced Option disposal", 2,
        usize::from(first != 0 && p.at_least(10)); "new" => Option<Scan>, "old" => Option<Scan>);
    for (stage, expr) in [(10, "encoded size conversion"), (12, "raw size conversion")] {
        let n = usize::from(first != 0 && p.at_least(stage));
        control!(rows, 7, expr, 1, n; "elements" => usize, "cast" => u64);
        call::<(u64, u64), Option<u64>>(&mut rows, 7, "file size checked_mul", n);
        call::<(Option<u64>, Error), R<u64>>(&mut rows, 7, "size.ok_or(Bounds)", n);
        propagate::<u64>(&mut rows, 7, "size?", n);
        let create = usize::from(first != 0 && p.at_least(stage + 1));
        call::<(&Arc<dyn pllm_core::public_file::SnapshotDirectory>,), Arc<dyn pllm_core::public_file::SnapshotDirectory>>(
            &mut rows, 7, "Arc::clone(directory)", create);
        // Imported creation owns producer-result endpoints. The distinct
        // map_err receiver, mapped Result and ignored String disposal are local.
        if $typed {
            result_mapper::<PublicFileWriter, pllm_core::public_file::PublicFileCreateError, Error, _>(
                &mut rows, 7, "typed create fixed bridge", typed_create_error, create);
        } else {
            allocation_mapper::<PublicFileWriter>(&mut rows, 7, "new_computed_in.map_err(allocation String)", create);
        }
        propagate::<PublicFileWriter>(&mut rows, 7, "new_computed_in?", create);
        control!(rows, 7, "writer=Some(new); old Option disposal", 2,
            usize::from(create != 0 && p.at_least(stage + 2));
            "new" => Option<PublicFileWriter>, "old" => Option<PublicFileWriter>);
    }
    let gamma_branch = usize::from(first != 0 && p.at_least(14));
    call::<(&std::collections::BTreeSet<String>, &str), bool>(&mut rows, 8,
        "gamma_keys.contains(key) caller endpoints", gamma_branch);
    let g = usize::from(gamma_branch != 0 && f.gamma);
    propagate::<Vec<i64>>(&mut rows, 8, "vec_zero?", g);
    call::<(&Vec<i64>,), usize>(&mut rows, 8, "values.capacity()", usize::from(g != 0 && p.at_least(15)));
    control!(rows, 8, "capacity!=elements", 1, usize::from(g != 0 && p.at_least(15));
        "capacity" => usize, "elements" => usize, "test" => bool);
    let gamma_success = usize::from(g != 0 && p.at_least(16));
    call::<(Vec<i64>,), Zeroizing<Vec<i64>>>(&mut rows, 8, "Zeroizing::new(values)", gamma_success);
    control!(rows, 8, "gamma Some/None assignment; old Option disposal", 2,
        usize::from(gamma_branch != 0 && (!f.gamma || gamma_success != 0));
        "new" => Option<Zeroizing<Vec<i64>>>, "old" => Option<Zeroizing<Vec<i64>>>);
    let norms = usize::from(first != 0 && p.at_least(16));
    call::<(&BTreeMap<String, (usize, usize, usize)>, &str), Option<&(usize, usize, usize)>>(
        &mut rows, 9, "requests.get(key)", norms);
    callback_rows(&mut rows, 9, "actual tuple-pattern norm constructor callback",
        norm_constructor_callback(), usize::from(norms != 0 && f.norm.is_some()));
    control!(rows, 9, "norm callback &(r,c,b) destructuring", 3,
        usize::from(norms != 0 && f.norm.is_some());
        "r binding" => usize, "c binding" => usize, "b binding" => usize);
    control!(rows, 9, "norm Option::map adapter endpoints", 2, norms;
        "receiver" => Option<&(usize, usize, usize)>,
        "formal return" => Option<R<source_norms::BlockScan>>,
        "received return" => Option<R<source_norms::BlockScan>>);
    call::<(), ()>(&mut rows, 9, "norm Option::map adapter dispatch including None", norms);
    call::<(Option<R<source_norms::BlockScan>>,), R<Option<source_norms::BlockScan>>>(
        &mut rows, 9, "norm map.transpose()", norms);
    propagate::<Option<source_norms::BlockScan>>(&mut rows, 9, "norm transpose?", norms);
    control!(rows, 9, "norms assignment / old Option disposal", 1,
        usize::from(norms != 0 && p.at_least(17));
        "new" => Option<source_norms::BlockScan>, "old" => Option<source_norms::BlockScan>);
    // A10 is the reviewed leaf, never another scanner/raw/offset inventory.
    control!(rows, 10, "delegated quote_payload_step exactly once", 0, 0; "no local endpoint" => ());
    control!(rows, 11, "state.offset==elements", 1,
        usize::from(p.at_least(23) || p.site == Site::Success);
        "offset" => usize, "elements" => usize, "comparison" => bool);
    for (stage, expr) in [(23, "scan.take/ok_or/finish"), (25, "encoded.take/ok_or/finish"),
        (27, "raw.take/ok_or/finish")]
    {
        let n = usize::from(last != 0 && p.at_least(stage));
        if stage == 23 { select::<Scan>(&mut rows, 11, expr, n); }
        else { select::<PublicFileWriter>(&mut rows, 11, expr, n); }
        let finish = usize::from(n != 0 && p.at_least(stage + 1));
        if stage == 23 {
            if !$typed {
                allocation_mapper::<super::super::compact_publisher_scan::Summary>(&mut rows, 11, "scan finish.map_err(allocation String)", finish);
            }
            propagate::<super::super::compact_publisher_scan::Summary>(&mut rows, 11, "scan finish?", finish);
        } else {
            if $typed {
                result_mapper::<PublicFile, pllm_core::public_file::PublicFileFinishError, Error, _>(
                    &mut rows, 11, "typed finish fixed bridge", typed_finish_error, finish);
            } else {
                allocation_mapper::<PublicFile>(&mut rows, 11, "file finish.map_err(allocation String)", finish);
            }
            propagate::<PublicFile>(&mut rows, 11, "file finish?", finish);
        }
    }
    let digest = usize::from(last != 0 && p.at_least(29));
    call::<(&PublicFile,), [u8; 32]>(&mut rows, 12, "encoded.digest()", digest);
    control!(rows, 12, "encoded digest != summary.digest; Binding", 2, digest;
        "summary digest referent" => [u8; 32], "test" => bool, "error" => Error);
    let publish = usize::from(last != 0 && p.at_least(30));
    call::<(&mut Option<Zeroizing<Vec<i64>>>,), Option<Zeroizing<Vec<i64>>>>(
        &mut rows, 13, "gamma.take()", publish);
    callback_rows(&mut rows, 13, "actual mut-v gamma extraction map",
        gamma_extraction_callback(), usize::from(publish != 0 && f.gamma));
    control!(rows, 13, "gamma Option::map adapter endpoints", 2, publish;
        "receiver" => Option<Zeroizing<Vec<i64>>>,
        "formal return" => Option<Vec<i64>>, "received return" => Option<Vec<i64>>);
    call::<(), ()>(&mut rows, 13, "gamma Option::map adapter dispatch including None", publish);
    call::<(&mut Zeroizing<Vec<i64>>,), &mut Vec<i64>>(&mut rows, 13,
        "gamma callback DerefMut", usize::from(publish != 0 && f.gamma));
    call::<(&mut Vec<i64>,), Vec<i64>>(&mut rows, 13,
        "mem::take(gamma Vec)", usize::from(publish != 0 && f.gamma));
    call::<(&mut Zeroizing<Vec<i64>>,), ()>(&mut rows, 13,
        "drop empty Zeroizing shell (not transferred Vec)", usize::from(publish != 0 && f.gamma));
    call::<(&str,), String>(&mut rows, 14, "key.to_owned tensor", publish);
    call::<(&Vec<usize>,), Vec<usize>>(&mut rows, 14, "shape.clone()", publish);
    control!(rows, 14, "SourceTensor construction / insert discard", 2, publish;
        "new tensor" => SourceTensor, "discarded old Option" => Option<SourceTensor>);
    let norm_final = usize::from(last != 0 && p.at_least(31));
    call::<(&mut Option<source_norms::BlockScan>,), Option<source_norms::BlockScan>>(
        &mut rows, 15, "norms.take() and if-let", norm_final);
    let nf = usize::from(norm_final != 0 && f.norm.is_some());
    // Rust evaluates insert's key before norms.finish()?; retain that temporary
    // on failure, not merely on successful insert.
    call::<(&str,), String>(&mut rows, 15, "key.to_owned norm before finish", nf);
    propagate::<source_norms::BlockNorms>(&mut rows, 15, "norms.finish()?", nf);
    control!(rows, 15, "norm insert discarded Option", 1,
        usize::from(nf != 0 && p.at_least(32)); "old" => Option<source_norms::BlockNorms>);
    let snapshot = usize::from(last != 0 && p.at_least(33));
    control!(rows, 16, "Snapshot{raw,encoded}", 1, snapshot;
        "snapshot" => Snapshot);
    control!(rows, 16, "cursor+=1; offset=0", 2,
        usize::from(snapshot != 0 && p.site == Site::Success);
        "cursor" => usize, "one" => usize, "next" => usize, "offset" => usize);
    control!(rows, 17, "Ok(()) / result return", 1, usize::from(p.site == Site::Success);
        "formal Ok" => R<()>, "received result" => R<()>);
    if !p.unwind {
        if p.phase() && !$typed {
            result_mapper::<(), Error, String, _>(&mut rows, 17, "native actual Error function item", native,
                usize::from(p.error()));
            call::<(R<()>,), Result<(), String>>(&mut rows, 17,
                "native map_err success adapter (no native invocation)", usize::from(!p.error()));
        }
        control!(rows, 17, "result.is_err()", 1,
            usize::from(!matches!(p.site, Site::Readiness | Site::WorkOverflow));
            "result borrow" => &Out<()>, "predicate" => bool);
        control!(rows, 17, "custody.as_mut/Failed or stage replacement", 3,
            usize::from(p.error() && !matches!(p.site, Site::Readiness | Site::WorkOverflow));
            "custody option" => Option<&mut CompactDirectoryCustody>,
            "state" => CompactDirectoryState, "retired stage" => Stage);
        if f.public {
            control!(rows, 17, "checked result.is_err/cancel branch", 2, 1;
                "result borrow" => &Out<()>, "predicate" => bool);
            call::<(&mut Publisher,), ()>(&mut rows, 17, "public self.cancel()", usize::from(p.error()));
            control!(rows, 17, "cancel raw_host/compact/retained selections", 4, usize::from(p.error());
                "raw host test" => bool, "compact selection" => Option<&mut CompactPublisher>,
                "retained test" => bool);
            call::<(&mut CompactPublisher,), ()>(&mut rows, 17,
                "compact.cancel()", usize::from(p.error() && !f.raw_host && f.compact_present));
            control!(rows, 17, "legacy compact removal/retired/clear fields", 5,
                usize::from(p.error() && !f.raw_host && !f.retained);
                "compact Option" => Option<Box<CompactPublisher>>, "retired" => bool,
                "values receiver" => &mut Vec<Zeroizing<Vec<i64>>>,
                "program Option receiver" => &mut Option<Arc<Program>>,
                "norm Option" => Option<source_norms::BlockScan>);
        }
        control!(rows, 17, "return result and cleanup shells", 2, 1;
            "result binding" => Out<()>, "outward result" => Out<()>);
        if $typed && p.error() && matches!(p.site, Site::Readiness | Site::WrongStage) {
            control!(rows, 17, "fixed outward Binding construction/receipt", 2, 1;
                "constructed error" => Error, "received error" => Error);
        }
        if !$typed && p.error() && matches!(p.site, Site::Readiness | Site::WrongStage | Site::WorkOverflow) {
            call::<(&str,), String>(&mut rows, 17, "literal into outward String", 1);
            let length = match p.site {
                Site::Readiness => "compact acquisition not ready".len(),
                Site::WrongStage => "compact publisher is not collecting".len(),
                _ => "compact frame work overflow".len(),
            };
            rows.push(ExpressionRow { family: 17, expression: "literal content read and String initialization",
                kind: RowKind::Payload, events: 0, repetitions: 2,
                endpoints: vec![endpoint::<u8>("literal content bytes (capacity unresolved)", length)] });
        }
    }
    Ok(rows)
}
    };
}
emit_local_rows!(local_rows, String, &'static str, append_apply, false);
emit_local_rows!(local_rows_typed, Error, Error, append_apply_typed, true);

// Only local shells of the actual absent branch and checked_typed/cancel.
// Opaque outer Vec/program/norm destruction remains imported, not priced here.
fn absent_compact_rows(f: &AppendFacts) -> Q<Vec<ExpressionRow>> {
    use crate::replicated_decoder::program::source_entry::ingress::RawHost;
    let mut rows = Vec::new();
    control!(rows, 0, "typed compact Option selection", 2, 1;
        "field" => Option<Box<CompactPublisher>>, "loan" => &mut Option<Box<CompactPublisher>>,
        "selected" => Option<&mut Box<CompactPublisher>>);
    control!(rows, 0, "absent compact Binding and Err construction", 2, 1;
        "fixed error" => Error, "Err receipt" => R<()>);
    control!(rows, 0, "typed result binding move", 1, 1; "result" => R<()>);
    call::<(&mut Publisher, R<()>), R<()>>(&mut rows, 0, "actual checked_typed(result)", 1);
    control!(rows, 17, "checked typed error branch", 2, 1;
        "result borrow" => &R<()>, "predicate" => bool);
    call::<(&mut Publisher,), ()>(&mut rows, 17, "actual Publisher::cancel", 1);
    control!(rows, 17, "cancel raw_host borrow", 1, 1; "loan" => &Option<RawHost>);
    call::<(&Option<RawHost>,), bool>(&mut rows, 17, "raw_host.is_some()", 1);
    control!(rows, 17, "raw_host early return selection", 1, 1; "predicate" => bool);
    if !f.raw_host {
        control!(rows, 17, "cancel absent compact Option selection", 2, 1;
            "loan" => &mut Option<Box<CompactPublisher>>,
            "selected" => Option<&mut Box<CompactPublisher>>);
        control!(rows, 17, "cancel compact None assignment and old shell disposal", 2, 1;
            "None" => Option<Box<CompactPublisher>>, "old" => Option<Box<CompactPublisher>>);
        control!(rows, 17, "cancel retired assignment", 1, 1; "retired" => bool);
        call::<(&mut Vec<Zeroizing<Vec<i64>>>,), ()>(&mut rows, 17, "values.clear() shells", 1);
        control!(rows, 17, "program None assignment/disposal", 2, 1;
            "None" => Option<Arc<Program>>, "old" => Option<Arc<Program>>);
        control!(rows, 17, "norm_scan None assignment/disposal", 2, 1;
            "None" => Option<source_norms::BlockScan>, "old" => Option<source_norms::BlockScan>);
    }
    control!(rows, 17, "checked result body binding and outer return shell", 2, 1;
        "checked body binding" => R<()>, "outer return shell" => R<()>);
    Ok(rows)
}

fn resident(f: &AppendFacts, elements: Option<usize>, p: AppendPath) -> Q<ResidentObligations> {
    let c = f.capacities;
    if !f.compact_present {
        return Ok(ResidentObligations { gamma_bytes: 0, shape_bytes: 0, keys: 0,
            snapshot_bytes: 0, tree_bytes: 0, norm_hull: 0, displaced_bytes: 0,
            manifest_need: 0, collection_need: 0, prospective_total: c.used });
    }
    let e = elements.unwrap_or(0);
    let gamma_bytes = times(c.gamma.max(if f.gamma && p.at_least(14) { e } else { 0 }), size_of::<i64>())?;
    let shape_bytes = times(c.shape, size_of::<usize>())?;
    let keys = plus(c.key, if p.at_least(30) { f.key_len } else { 0 })?;
    let snapshot_bytes = times(c.snapshots_capacity, size_of::<Snapshot>())?;
    // Reuse neutral registry tree policy; never build a second resolver/table.
    let tensor_node = source_registry::tree_entry_bytes::<(String, SourceTensor)>()
        .map_err(|_| AppendQuoteError::Bounds)?;
    let norm_node = source_registry::tree_entry_bytes::<(String, source_norms::BlockNorms)>()
        .map_err(|_| AppendQuoteError::Bounds)?;
    let tree_bytes = plus(times(c.tensor_population, tensor_node)?, times(c.norm_population, norm_node)?)?;
    let norm_hull = match f.norm {
        Some((_, columns, _)) => source_norms::BlockScan::storage_hull_bytes(columns)
            .map_err(|_| AppendQuoteError::Bounds)?,
        None => 0,
    };
    let mut displaced_bytes = 0;
    for old in [c.tensor_old, c.norm_old].into_iter().flatten() {
        displaced_bytes = plus(displaced_bytes, plus(old.key_capacity,
            plus(times(old.shape_capacity, size_of::<usize>())?,
                plus(times(old.gamma_capacity, size_of::<i64>())?, old.norm_bytes)?)?)?)?;
    }
    // Separate old/new/scratch coexistence, never logical file bytes as heap.
    let manifest_need = plus(c.manifest_baseline,
        plus(tree_bytes, plus(displaced_bytes, plus(shape_bytes, keys)?)?)?)?;
    let collection_need = plus(c.collection_baseline,
        plus(snapshot_bytes, plus(gamma_bytes, norm_hull)?)?)?;
    let old = plus(c.manifest_charge, c.collection_charge)?;
    let next = plus(c.manifest_charge.max(manifest_need), c.collection_charge.max(collection_need))?;
    let prospective_total = plus(c.used.checked_sub(old)
        .ok_or(AppendQuoteError::Inconsistent("charge subtraction"))?, next)?;
    Ok(ResidentObligations { gamma_bytes, shape_bytes, keys, snapshot_bytes,
        tree_bytes, norm_hull, displaced_bytes, manifest_need, collection_need, prospective_total })
}

fn lifetime(f: &AppendFacts, p: AppendPath, elements: Option<usize>) -> Q<LifetimeTrace> {
    let first = f.offset == 0;
    let last = elements.is_some_and(|e| f.offset.checked_add(f.byte_len / 4) == Some(e));
    let in_apply = p.apply();
    let final_reached = last && p.at_least(23);
    let failed_attempt = p.phase() && (p.error() || p.unwind);
    let compact_failure_block = f.compact_present && p.error() && !matches!(p.site, Site::Readiness | Site::WorkOverflow);
    let public_cancel = f.public && p.error();
    let caller_destroys = f.compact_present && public_cancel && !f.raw_host && !f.retained;
    let cleanup = failed_attempt || caller_destroys || (compact_failure_block && !f.retained);
    let mut owners = Vec::new();
    let mut creations = 0;
    let mut finishes = 0;
    for role in [Role::Encoded, Role::Raw] {
        let acquired = if first {
            in_apply && p.at_least(if role == Role::Encoded { 12 } else { 14 })
        } else { if role == Role::Encoded { f.encoded.is_some() } else { f.raw.is_some() } };
        if !acquired { continue; }
        if first { creations += 1; }
        let finish_reached = final_reached && p.at_least(if role == Role::Encoded { 26 } else { 28 });
        if finish_reached { finishes += 1; }
        let write_retired = (role == Role::Encoded && p.site == Site::ScannerWriteFailure)
            || (role == Role::Raw && p.site == Site::RawFailure);
        let finish_retired = (role == Role::Encoded && p.site == Site::EncodedFinish)
            || (role == Role::Raw && p.site == Site::RawFinish);
        let disposition = if write_retired { Disposition::LeafRetired }
            else if finish_retired { Disposition::FinishRetired }
            else if cleanup { Disposition::CleanupRetired }
            else if finish_reached { Disposition::FinishedBacking }
            else { Disposition::Remains };
        owners.push(OwnerEndpoint { identity: expected_identity(f, role), disposition });
    }
    let encoded_write = in_apply && p.at_least(19) && p.site != Site::ScannerFailure;
    let raw_write = in_apply && p.at_least(21);
    let published_tensor = last && p.at_least(31);
    let published_norm = last && f.norm.is_some() && p.at_least(33);
    let snapshot = last && p.site == Site::Success;
    Ok(LifetimeTrace {
        owners, creations, logical_obligations: Vec::new(),
        encoded_write_bytes: if encoded_write { times(f.byte_len / 4, 8)? } else { 0 },
        raw_write_bytes: if raw_write { f.byte_len } else { 0 }, finishes,
        tensor_insertions: usize::from(published_tensor), norm_insertions: usize::from(published_norm),
        snapshots: usize::from(snapshot),
        replaced_tensor: published_tensor && f.capacities.tensor_old.is_some(),
        replaced_norm: published_norm && f.capacities.norm_old.is_some(),
        payload_before_map_clear: failed_attempt, public_checked: f.public && !p.unwind,
        public_cancel, custody_failed: compact_failure_block && f.retained
            || f.compact_present && public_cancel && !f.raw_host
                && matches!(f.custody, CustodyFacts::Pending | CustodyFacts::Started | CustodyFacts::Failed),
        legacy_retired: compact_failure_block && !f.retained || caller_destroys,
        outer_retired_assignment: public_cancel && !f.raw_host && !f.retained,
        error_escapes: p.error(), gamma_transferred_not_zeroized: last && p.at_least(30) && f.gamma,
        snapshot_growth_required: last && p.at_least(33)
            && f.capacities.snapshots_len == f.capacities.snapshots_capacity,
        temporary_encoded_backing_retired: last && cleanup && p.at_least(27),
        scanner_offset_after: if in_apply && p.at_least(20) {
            Some(plus(f.offset, f.byte_len / 4)?)
        } else { f.scanner_offset },
        collection_offset_after: if p.site == Site::Success && last { 0 }
            else if p.at_least(23) { plus(f.offset, f.byte_len / 4)? } else { f.offset },
    })
}

fn path_imports(f: &AppendFacts, p: AppendPath, trace: &LifetimeTrace) -> Vec<ImportUse> {
    path_imports_specialized(f, p, trace, false)
}
fn path_imports_specialized(f: &AppendFacts, p: AppendPath, trace: &LifetimeTrace,
    typed: bool) -> Vec<ImportUse> {
    let mut imports = Vec::new();
    if !f.compact_present {
        add_import(&mut imports, Import::PublicCancelRetirement,
            "outer cancel: RawHost early return or legacy shell retirement", 1);
        add_import(&mut imports, Import::PredecessorQueryAndDebit,
            "outer caller/query/refusal/result ownership; no compact predecessor", 1);
        add_import(&mut imports, Import::ResidentCapacity,
            "outer shell/RawHost backing unresolved; no Collection resident claim", 1);
        return imports;
    }
    let phase = usize::from(p.phase());
    let apply = usize::from(p.apply());
    let first = f.offset == 0;
    let last = trace.finishes != 0 || matches!(p.site, Site::ScanMissingFinish | Site::ScanFinish);
    let n = |yes| usize::from(yes);
    add_import(&mut imports, Import::IngressPhase, "SourceCollector::phase body", phase);
    add_import(&mut imports, Import::IngressAdmission, "admit_collection before apply", phase);
    add_import(&mut imports, Import::CollectorAttemptDrop, "attempt construct/commit/drop and failed payload->maps", phase);
    add_import(&mut imports, Import::IngressCallableAbi, "phase actual apply adapter and private attempt ABI", phase);
    add_import(&mut imports, Import::OriginalPrepay, "same-original prepay before resize", phase);
    add_import(&mut imports, Import::ChargeResizePeak, "both charge resize shells/peak", phase);
    add_import(&mut imports, Import::ScannerPremises, "existing checked new/payload/finish premises", n(apply != 0 && p.at_least(9)));
    let creates = usize::from(first && p.at_least(11)) + usize::from(first && p.at_least(13));
    add_import(&mut imports, if typed { Import::TypedWriterCreationBody } else { Import::WriterCreationStringBody },
        if typed { "encoded then raw typed creation; native transients/retirement remain" }
        else { "encoded then raw actual new_computed_in" }, creates);
    add_import(&mut imports, if typed { Import::TypedWriterFinishBody } else { Import::WriterFinishStringBody },
        if typed { "encoded then raw typed finish; native transients/retirement remain" }
        else { "encoded then raw actual finish" }, trace.finishes);
    add_import(&mut imports, Import::ActualDirectoryBody, "actual directory check_file/path/new_file and lifetime", n(creates != 0 || !trace.owners.is_empty()));
    let remaining = trace.owners.iter().filter(|o| o.disposition == Disposition::CleanupRetired).count();
    add_import(&mut imports, Import::PendingRemainingRetirement,
        "remaining Pending or completed temporary backing disposal (not leaf-retired Pending)", remaining);
    add_import(&mut imports, Import::LastDirectoryArc, "live-directory or funded last-Arc endpoint", 1);
    add_import(&mut imports, Import::VecZeroAllocator,
        "vec_zero, gamma wrapper/empty shell and replaced backing lifecycle",
        n(f.gamma && (first && p.at_least(14) || f.gamma_live)));
    add_import(&mut imports, Import::CloneStringAllocator, "literal String, shape clone, tensor/norm to_owned and displaced keys",
        n(trace.gamma_transferred_not_zeroized || p.at_least(30)
            || !typed && p.error() && matches!(p.site, Site::Readiness | Site::WrongStage | Site::WorkOverflow)));
    add_import(&mut imports, Import::NormConstructFinishRetire, "shared norm lifecycle/hull/destruction",
        n(f.norm.is_some() && (f.norm_live || first && p.at_least(16) || last)));
    add_import(&mut imports, Import::RegistryLookupInsertClear,
        "shape/key/gamma/request lookups; last-wins insert; map clear", n(apply != 0 || trace.payload_before_map_clear));
    add_import(&mut imports, Import::SnapshotVecGrowthDrop, "push/reservation/spare-capacity and Vec disposal",
        n(p.at_least(33) || trace.payload_before_map_clear || trace.legacy_retired));
    add_import(&mut imports, Import::NativeErrorDisplay, "actual native(Error) -> String Display/allocator",
        n(!typed && p.phase() && p.error()));
    add_import(&mut imports, Import::CollectionAndManifestDrop,
        "charges/header/root/Collection/maps/temporary and replaced values", n(trace.payload_before_map_clear || trace.legacy_retired || p.unwind));
    add_import(&mut imports, Import::EscapedStringConsumer, "outward String capacity and caller disposal", n(!typed && trace.error_escapes));
    add_import(&mut imports, Import::PredecessorQueryAndDebit,
        "prior same-original entry/facts/query/refusal/debit control coverage", 1);
    add_import(&mut imports, Import::ResidentCapacity, "actual allocator/backing old/new/scratch overlap", 1);
    add_import(&mut imports, Import::PublicCancelRetirement,
        "public cancellation legacy Vec/program/norm disposal and retained early return",
        n(trace.public_cancel));
    imports
}

fn lifecycle_contribution(f: &AppendFacts, p: AppendPath, elements: Option<usize>,
    cache: &LeafCache, trace: &mut LifetimeTrace) -> Q<LifecycleContribution> {
    let mut out = LifecycleContribution::empty();
    if !f.compact_present { return Ok(out); }
    let creates = if f.offset == 0 {
        usize::from(p.at_least(11)) + usize::from(p.at_least(13))
    } else { 0 };
    let final_frame = elements.is_some_and(|e| f.offset.checked_add(f.byte_len / 4) == Some(e));
    let finishes = if final_frame {
        usize::from(p.at_least(26)) + usize::from(p.at_least(28))
    } else { 0 };
    if creates == 0 && finishes == 0 && trace.owners.is_empty() { return Ok(out); }
    let q = cache.lifecycle.as_ref().ok_or(AppendQuoteError::Inconsistent("missing lifecycle query"))?;
    out.creates = creates; out.finishes = finishes;
    if creates != 0 {
        let (case, interior) = cache.directory.as_ref()
            .ok_or(AppendQuoteError::Inconsistent("missing directory query"))?;
        out.conditional_directory = Some(*case);
        for _ in 0..creates {
            // Refusal/unwind candidate reserves the bounded branch union: three
            // possible paths and one check, not a claim all executed on refusal.
            out.include(q.create_computed_in, false)?;
            out.include(interior.path.checked_scale(3).ok_or(AppendQuoteError::Bounds)?, false)?;
            out.include(interior.check, false)?;
        }
    }
    for _ in 0..finishes { out.include(q.finish_file, false)?; }
    for owner in &trace.owners {
        // Use actual keyed owner transitions, NOT one cleanup per create or one
        // drop per finish. write v1 and failed finish already own their Pending.
        if matches!(owner.disposition, Disposition::LeafRetired | Disposition::FinishRetired) { continue; }
        let finished = final_frame && p.at_least(if owner.identity.role == Role::Encoded { 27 } else { 29 });
        let cleanup = owner.disposition == Disposition::CleanupRetired;
        let timing = if cleanup { LogicalOwnerTiming::ReachedCleanup } else { LogicalOwnerTiming::FutureReserve };
        let (kind, logical) = if finished {
            (LogicalOwnerKind::SnapshotHandle, q.release_snapshot_handle)
        } else { (LogicalOwnerKind::Pending, q.discard_pending_file) };
        trace.logical_obligations.push(LogicalOwnerObligation { identity: owner.identity, kind, timing, logical });
        out.include(logical, !cleanup)?;
        if finished {
            // Reserve the possible last-strong branch ON local cleanup, not an
            // assertion that dropping one handle proves last ownership. This is
            // a conditional source union, not a native close/directory receipt.
            // Without cleanup, the separate reserve remains attached through
            // escaped readers/clones and is not an executed finish endpoint.
            let logical = q.release_last_file_backing;
            trace.logical_obligations.push(LogicalOwnerObligation { identity: owner.identity,
                kind: LogicalOwnerKind::LastFileBacking, timing, logical });
            out.include(logical, !cleanup)?;
        }
    }
    Ok(out)
}

type Leaf = (u64, usize, usize);
struct LeafCache {
    new: Leaf, payload: Leaf, finish: Leaf, missing: Leaf,
    lifecycle: Option<PublicFileLifecycleLogicalQuote>,
    directory: Option<(DirectoryLogicalCase, DirectoryInteriorLogicalQuote)>,
}
impl LeafCache {
    fn prepare(f: &AppendFacts, paths: &[AppendPath], elements: Option<usize>) -> Q<Self> {
        Self::prepare_specialized(f, paths, elements, false)
    }
    fn prepare_specialized(f: &AppendFacts, paths: &[AppendPath], elements: Option<usize>, typed: bool) -> Q<Self> {
        Self::prepare_conditional(f, paths, elements, typed, DirectoryLogicalCase::OwnedPendingRaw)
    }
    fn prepare_conditional(f: &AppendFacts, paths: &[AppendPath], elements: Option<usize>,
        typed: bool, case: DirectoryLogicalCase) -> Q<Self> {
        let mut cache = Self { new: (0, 0, 0), payload: (0, 0, 0), finish: (0, 0, 0), missing: (0, 0, 0),
            lifecycle: None, directory: None };
        // Once per preparation, never per alternative and never for absent
        // compact. No custody/mode flag or equal original authenticates case.
        let creates = f.compact_present && f.offset == 0 && paths.iter().any(|p| p.at_least(11));
        let finishes = f.compact_present && elements.is_some_and(|e|
            f.offset.checked_add(f.byte_len / 4) == Some(e)) && paths.iter().any(|p| p.at_least(26));
        if typed && (creates || finishes || f.encoded.is_some() || f.raw.is_some()) {
            cache.lifecycle = Some(public_file_lifecycle_logical_quote_v1().ok_or(AppendQuoteError::Bounds)?);
            if creates {
                cache.directory = Some((case, directory_interior_logical_quote_v1(case)
                    .ok_or(AppendQuoteError::Bounds)?));
            }
        }
        let Some(elements) = elements else { return Ok(cache); };
        let columns = if f.shape.len() == 2 { Some(f.shape[1]) } else { None };
        let leaf = if typed { super::super::compact_publisher_scan::append_transaction_leaf_typed }
            else { super::super::compact_publisher_scan::append_transaction_leaf };
        let query = |new, payload, finish| leaf(
            elements, columns, f.gamma, f.norm, f.offset, f.byte_len, new, payload, finish,
        ).map_err(|_| AppendQuoteError::Bounds);
        if f.offset == 0 && paths.iter().any(|p| p.at_least(9)) {
            cache.new = query(true, false, false)?;
        }
        let missing = if paths.iter().any(|p| p.site == Site::MissingScan) { 1 }
            else if paths.iter().any(|p| p.site == Site::MissingEncoded) { 2 }
            else if paths.iter().any(|p| p.site == Site::RawMissing) { 3 } else { 0 };
        if missing != 0 {
            let missing_leaf = if typed { super::super::compact_publisher_scan::append_transaction_missing_payload_typed }
                else { super::super::compact_publisher_scan::append_transaction_missing_payload };
            cache.missing = missing_leaf(
                elements, columns, f.gamma, f.norm, f.offset, f.byte_len, missing,
            ).map_err(|_| AppendQuoteError::Bounds)?;
        }
        if paths.iter().any(|p| p.at_least(19)) {
            // One reviewed scanner failure union per attempt, not per outer
            // terminal. Missing raw selects scanner + selection only; no raw
            // write contract can be invoked without its genuine writer owner.
            cache.payload = if missing == 3 { cache.missing }
                else { query(false, true, false)? };
        }
        if f.offset.checked_add(f.byte_len / 4) == Some(elements)
            && paths.iter().any(|p| p.at_least(24))
        { cache.finish = query(false, false, true)?; }
        Ok(cache)
    }
}

fn inventory(f: &AppendFacts, p: AppendPath, elements: Option<usize>, cache: &LeafCache,
    callback_abi: &[CallableAbi]) -> Q<AppendInventory> {
    inventory_specialized(f, p, elements, cache, callback_abi, false)
}
fn inventory_specialized(f: &AppendFacts, p: AppendPath, elements: Option<usize>, cache: &LeafCache,
    callback_abi: &[CallableAbi], typed: bool) -> Q<AppendInventory> {
    let rows = if typed { local_rows_typed(f, p, elements)? } else { local_rows(f, p, elements)? };
    let mut local = Work::zero();
    let mut logical_inline_union = 0;
    for row in &rows {
        local = local.add(row.work()?)?;
        if row.repetitions != 0 && row.kind != RowKind::Payload {
            logical_inline_union = plus(logical_inline_union, row.extent()?)?;
        }
    }
    let mut lifetime = lifetime(f, p, elements)?;
    let lifecycle = if typed { lifecycle_contribution(f, p, elements, cache, &mut lifetime)? }
        else { LifecycleContribution::empty() };
    logical_inline_union = plus(logical_inline_union,
        plus(lifecycle.control_union, lifecycle.future_control_union)?)?;
    let imports = if typed { path_imports_specialized(f, p, &lifetime, true) }
        else { path_imports(f, p, &lifetime) };
    let mut delegated_leaf = 0;
    let mut transient_scanner_content = 0;
    if let Some(elements) = elements {
        let new = f.offset == 0 && p.at_least(9);
        let missing = match p.site {
            Site::MissingScan => 1, Site::MissingEncoded => 2, Site::RawMissing => 3, _ => 0,
        };
        let payload = p.at_least(19) && missing == 0;
        let last = f.offset.checked_add(f.byte_len / 4) == Some(elements) && p.at_least(24);
        for (selected, (work, inline, transient)) in [
            (new, cache.new), (payload, cache.payload), (last, cache.finish),
            (missing != 0, cache.missing),
        ] {
            if !selected { continue; }
            delegated_leaf = add(delegated_leaf, work)?;
            logical_inline_union = plus(logical_inline_union, inline)?;
            transient_scanner_content = transient_scanner_content.max(transient);
        }
    }
    let escaped_error_content = if typed { Some(0) } else if p.error() { match p.site {
        Site::Readiness => Some("compact acquisition not ready".len()),
        Site::WrongStage => Some("compact publisher is not collecting".len()),
        Site::WorkOverflow => Some("compact frame work overflow".len()),
        // Native Display content is owned by its unresolved contract, not guessed
        // from an enum layout or the payload's zero returned-error content.
        _ => None,
    }} else { Some(0) };
    Ok(AppendInventory { profile: source_profile(), path: p, rows, imports, callback_abi: callback_abi.to_vec(), local, delegated_leaf, lifecycle,
        logical_inline_union, transient_scanner_content, escaped_error_content,
        resident: resident(f, elements, p)?, lifetime })
}

fn local_inventory(facts: &AppendFacts) -> Q<Vec<AppendInventory>> {
    if !facts.compact_present { return Err(AppendQuoteError::Inconsistent("legacy requires compact")); }
    let (paths, elements) = candidates(facts)?;
    let cache = LeafCache::prepare(facts, &paths, elements)?;
    let element = elements.unwrap_or(0);
    let callback_abi = complete_callable_abi("", facts.offset, &[], &element);
    paths.into_iter().map(|p| inventory(facts, p, elements, &cache, &callback_abi)).collect()
}

fn local_inventory_typed(facts: &AppendFacts) -> Q<Vec<AppendInventory>> {
    // This existing facts-only evaluator is an explicitly CONDITIONAL concrete
    // case. It is not runtime selection or proof about facts.directory_original.
    local_inventory_typed_conditional(facts, DirectoryLogicalCase::OwnedPendingRaw)
}
fn local_inventory_typed_conditional(facts: &AppendFacts, case: DirectoryLogicalCase) -> Q<Vec<AppendInventory>> {
    let (paths, elements) = candidates(facts)?;
    let cache = LeafCache::prepare_conditional(facts, &paths, elements, true, case)?;
    let element = elements.unwrap_or(0);
    let callback_abi = if facts.compact_present {
        complete_callable_abi_specialized("", facts.offset, &[], &element, true)
    } else { Vec::new() };
    paths.into_iter().map(|p| inventory_specialized(facts, p, elements, &cache, &callback_abi, true)).collect()
}

// Actual method/function items, without fn-pointer coercion. A callable layout
// is evidence about ABI only; it neither prices a body nor closes an import.
fn public_callable_layouts() -> [Layout; 5] {
    fn infer<A, C, X, N, M>(a: A, c: C, x: X, n: N, m: M) -> [Layout; 5]
    where
        A: for<'a, 'b, 'c> Fn(&'a mut Publisher, &'b str, usize, &'c [u8]) -> Result<(), String>,
        C: Fn(&mut Publisher, Result<(), String>) -> Result<(), String>,
        X: Fn(&mut Publisher), N: FnOnce(Error) -> String, M: FnOnce(String) -> Error,
    { [layout(&a), layout(&c), layout(&x), layout(&n), layout(&m)] }
    infer(Publisher::append, Publisher::checked::<()>, Publisher::cancel, native, allocation)
}

/// Checked conservative maximum over reached prefixes. No successful total is
/// returned while ANY required body/ABI/capacity/lifetime import is unresolved.
/// Test-only synthetic contracts exercise arithmetic, never production closure.
fn quote_append_attempt(facts: &AppendFacts, dependencies: &Dependencies) -> Q<ClosedAppendQuote> {
    close_append_paths(facts, dependencies, local_inventory(facts)?)
}
fn quote_append_attempt_typed(facts: &AppendFacts, dependencies: &Dependencies) -> Q<ClosedAppendQuote> {
    close_append_paths(facts, dependencies, local_inventory_typed(facts)?)
}
fn close_append_paths(facts: &AppendFacts, dependencies: &Dependencies, paths: Vec<AppendInventory>) -> Q<ClosedAppendQuote> {
    let mut logical_work = 0;
    let mut logical_inline_union = 0;
    let mut backing_obligation = 0;
    let mut escaped_capacity_obligation = 0;
    for path in &paths {
        let mut work = add(add(path.local.total()?, path.delegated_leaf)?,
            path.lifecycle.work.add(path.lifecycle.reserved_work)?.total()?)?;
        let mut backing = path.resident.prospective_total;
        let mut escaped = path.escaped_error_content.unwrap_or(0);
        for import in &path.imports {
            match dependencies.contract(import.id)? {
                Contract::Unresolved => return Err(AppendQuoteError::Unresolved(import.id)),
                #[cfg(test)]
                Contract::Synthetic { original, work: cost, backing: bytes, escaped_capacity } => {
                    if *original != facts.original {
                        return Err(AppendQuoteError::Inconsistent("import original"));
                    }
                    work = add(work, mul(*cost, number(import.occurrences)?)?)?;
                    backing = plus(backing, times(*bytes, import.occurrences)?)?;
                    if import.id == Import::EscapedStringConsumer {
                        if *escaped_capacity < escaped { return Err(AppendQuoteError::Inconsistent("escaped capacity")); }
                        escaped = *escaped_capacity;
                    }
                }
            }
        }
        logical_work = logical_work.max(work);
        logical_inline_union = logical_inline_union.max(path.logical_inline_union);
        backing_obligation = backing_obligation.max(backing);
        escaped_capacity_obligation = escaped_capacity_obligation.max(escaped);
    }
    Ok(ClosedAppendQuote { profile: source_profile(), logical_work, logical_inline_union, backing_obligation,
        escaped_capacity_obligation, original: facts.original, paths,
        predecessor_still_required: true, #[cfg(test)] synthetic_imports_only: true })
}

// Diagnostic-only endpoint census. Deliberately NOT ExpressionRow/Work: neither
// production source fees nor a synthetic import ledger sponsors these probes.
// A union of layout witnesses is not initialized storage, coexistence or a peak.
// Recorded events are NOT call counts: uncommitted attempt cleanup calls seven
// checkpoints even when dormant; Collection::drop still builds PayloadFacts;
// every typed successful raw-write prefix calls its hook/builds facts, although
// checkpoint records only when its one-shot fault is pending. Dormant sentinels
// still run Drop/id/access. The feed observer branch remains independently
// conditional. Eight armed sentinels plus payload entry/seven attempt points
// yield the exact scenario's 16 events, or 17 with its unwind-only hook; this
// is a source census, not an observed trace or a bound on all diagnostic work.
#[cfg(test)]
struct DiagnosticAbi { definition: &'static str, slots: Vec<AbiSlot> }
#[cfg(test)]
fn diagnostic_call<F, A, T>(definition: &'static str, actual: F) -> DiagnosticAbi {
    let _ = actual;
    DiagnosticAbi { definition, slots: vec![
        abi_slot::<F>("actual direct function item"),
        abi_slot::<&F>("shared item witness"), abi_slot::<&mut F>("mutable item witness"),
        abi_slot::<A>("whole padded direct arguments"),
        abi_slot::<T>("formal direct result"), abi_slot::<T>("received direct result"),
    ] }
}
#[cfg(test)]
struct DiagnosticProfile {
    layouts: Vec<AbiSlot>, direct_calls: Vec<DiagnosticAbi>, endpoints: Vec<AbiSlot>,
    append_abi: Vec<CallableAbi>,
    attempt_points: [retirement::Point; 7], collection_points: [retirement::Point; 4],
    guard_points: [retirement::Point; 4],
    event_capacity: usize, observer_clone_reservation: usize,
    omissions: [&'static str; 8],
}
#[cfg(test)]
fn diagnostic_profile(key: &str, offset: usize, bytes: &[u8], elements: &usize) -> DiagnosticProfile {
    use retirement::{Event, HeaderFacts, PayloadFacts, Point, ProbeId, Scope, Sentinel, Trace};
    DiagnosticProfile {
        layouts: vec![abi_slot::<Collection>("actual instrumented Collection"),
            abi_slot::<SourceHeaderEntry>("actual instrumented Header"),
            abi_slot::<SourceCollector<Collection>>("actual instrumented collector"),
            abi_slot::<SourceRecords<'_>>("actual SourceRecords loans"),
            abi_slot::<Sentinel>("ID-only destructor sentinel"), abi_slot::<ProbeId>("selected ID"),
            abi_slot::<std::sync::atomic::AtomicU64>("actual atomic sentinel ID storage"),
            abi_slot::<std::sync::atomic::Ordering>("actual atomic ordering argument"),
            abi_slot::<HeaderFacts>("copied header facts"), abi_slot::<PayloadFacts>("copied payload facts"),
            abi_slot::<Event>("copied event"), abi_slot::<[Event; retirement::CAPACITY]>("fixed TLS event array"),
            abi_slot::<Trace>("copied trace"), abi_slot::<Scope>("external thread-affine scope"),
            abi_slot::<OwnedBudget>("external charged root clone"),
            abi_slot::<std::cell::Cell<bool>>("separate sticky invalid flag"),
            abi_slot::<std::cell::Cell<u64>>("TLS next ID"),
            abi_slot::<std::cell::BorrowMutError>("failed recorder borrow"),
            abi_slot::<std::thread::AccessError>("unavailable TLS"),
        ],
        direct_calls: vec![
            diagnostic_call::<_, (&Collection,), retirement::PayloadFacts>(
                "retirement_payload_facts", retirement_payload_facts),
            diagnostic_call::<_, (&Collection,), ()>(
                "typed raw-write checkpoint", typed_append_retirement_checkpoint),
            diagnostic_call::<_, (ProbeId, PayloadFacts), ()>(
                "checkpoint", retirement::checkpoint),
            diagnostic_call::<_, (ProbeId, Point, PayloadFacts), ()>(
                "payload Drop observer", retirement::payload),
            diagnostic_call::<_, (&SourceCollector<Collection>,), HeaderFacts>(
                "snapshot", retirement::snapshot::<Collection>),
            diagnostic_call::<_, (&Scope,), Result<Trace, &'static str>>(
                "external Scope::trace", Scope::trace),
            diagnostic_call::<_, (), Sentinel>("Sentinel::dormant", Sentinel::dormant),
            diagnostic_call::<_, (ProbeId, Point), Sentinel>("Sentinel::armed", Sentinel::armed),
            diagnostic_call::<_, (&Sentinel,), ProbeId>("Sentinel::id", Sentinel::id),
            diagnostic_call::<_, (u64,), std::sync::atomic::AtomicU64>(
                "AtomicU64::new", std::sync::atomic::AtomicU64::new),
            diagnostic_call::<_, (&std::sync::atomic::AtomicU64, std::sync::atomic::Ordering), u64>(
                "AtomicU64::load", std::sync::atomic::AtomicU64::load),
            diagnostic_call::<_, (&std::sync::atomic::AtomicU64, u64, std::sync::atomic::Ordering), ()>(
                "AtomicU64::store", std::sync::atomic::AtomicU64::store),
        ],
        endpoints: vec![
            abi_slot::<(&SourceCollector<Collection>, Point)>("private attempt checkpoint arguments"),
            abi_slot::<(&mut Collection,)>("Collection::drop receiver tuple"),
            abi_slot::<(&mut Sentinel,)>("Sentinel::drop receiver tuple"),
            abi_slot::<(&mut Scope,)>("Scope::drop receiver tuple"),
            abi_slot::<(&mut Collection, ProbeId)>("arm setup sent invocation"),
            abi_slot::<(&mut Collection, ProbeId)>("arm setup received invocation"),
            abi_slot::<&mut Collection>("arm setup payload body loan"),
            abi_slot::<ProbeId>("arm setup ID body binding"),
            abi_slot::<()>("arm setup formal result"), abi_slot::<()>("arm setup received result"),
            abi_slot::<Result<Scope, &'static str>>("arm formal result"),
            abi_slot::<Result<Scope, &'static str>>("arm received result"),
            abi_slot::<(&OwnedBudget,)>("diagnostic clone receiver tuple"),
            abi_slot::<HeaderFacts>("push owned header facts body binding"),
            abi_slot::<PayloadFacts>("push owned payload facts body binding"),
            abi_slot::<Event>("push event initialization"), abi_slot::<Trace>("external trace receipt"),
            abi_slot::<(&SourceHeaderEntry,)>("private consuming_transition shared Header tuple"),
            abi_slot::<()>("consuming_transition formal result"),
            abi_slot::<()>("consuming_transition received result"),
        ],
        // The SAME opaque typed F, not a copied closure/wrapper. Full padded
        // factory/phase/self/invocation/results/residuals retain their real types.
        append_abi: complete_callable_abi_specialized(key, offset, bytes, elements, true),
        attempt_points: [Point::AttemptBeforePayloadDrop, Point::AttemptAfterPayloadDrop,
            Point::BeforeTensorClear, Point::AfterTensorClear, Point::BeforeNormClear,
            Point::AfterNormClear, Point::AttemptCleanupReturned],
        collection_points: [Point::SnapshotsFieldDropReturned, Point::EncodedWriterFieldDropReturned,
            Point::RawWriterFieldDropReturned, Point::AllCollectionFieldsDropReturned],
        guard_points: [Point::BeforeManifestCharge, Point::AfterManifestCharge,
            Point::BeforeCollectionCharge, Point::AfterCollectionCharge],
        event_capacity: retirement::CAPACITY, observer_clone_reservation: size_of::<OwnedBudget>(),
        omissions: [
            "private CollectorAttempt ABI/body remains ingress-owned; no tuple substitute",
            "private Registration and RefCell/RefMut/TLS internals not sized or priced",
            "private access/push/try_with callbacks, consuming_transition/disarm items and capture/self ABIs not exported",
            "exact-test anonymous arm setup F and whole arm arguments containing F not exported",
            "Collection/Sentinel/Scope drop glue, feed probe/nested callbacks and atomic bodies not priced",
            "diagnostic root clone/native reserve/release/counter operations unresolved",
            "intentional panic payload/runtime, catch/validator/trace copies need external sponsorship",
            "no diagnostic K/V/P, peak, default layout by subtraction, admission or funding closure",
        ],
    }
}

#[cfg(test)]
#[path = "compact_publisher_append_quote_tests.rs"]
mod tests;

#[cfg(test)]
mod seeded_source_tests {
    use super::*;
    use crate::original_source::fixed_u64;
    use std::any::{type_name,TypeId};

    // Dormant candidate on the first-debit arithmetic domain only. Count is
    // not authenticated; fitting the arithmetic says nothing about funding.
    const fn seeded_census_affine(count: usize) -> Result<BoundedEnvelope, AppendFailure> {
        use super::census_descriptor::{BASE, INLINE, LAST_COUNT, SLOPE};
        if count > LAST_COUNT {
            return Err(AppendFailure::Native(Error::Bounds));
        }
        Ok(BoundedEnvelope {
            work: BASE + SLOPE * fixed_u64(count),
            inline_bytes: INLINE,
        })
    }

    #[test]
    fn seeded_census_affine_matches_descriptor_reducer() {
        use super::census_descriptor::{CensusAdvance, CensusAttr, CensusAttrResult, CensusNext,
            CensusShape, ADVANCE_BYTES, ATTR_BYTES, FIXED_BYTES, LAST_COUNT, SHAPE_BYTES};
        use BoundedRowKey::*;
        let widths = [
            bounded_row::<(usize, usize), usize>(CaptureRecipe, 0, 0, 0).unwrap().bytes,
            bounded_plain_row::<CensusAdvance<'_>, CensusNext<'_>>(ShapeAdvance, 0, 0, 0).unwrap().bytes,
            bounded_row::<CensusShape<'_>, usize>(ShapeItem, 0, 0, 0).unwrap().bytes,
            bounded_checked_row::<CensusAttr<'_>, CensusAttrResult<'_>, Error>(RequestItem, 0, 0, 0).unwrap().bytes,
            bounded_row::<(usize, usize), usize>(AcquisitionPeaks, 0, 0, 0).unwrap().bytes,
        ];
        assert_eq!(widths, [FIXED_BYTES, ADVANCE_BYTES, SHAPE_BYTES, ATTR_BYTES, FIXED_BYTES]);
        for count in [0, 1, 2, 7, 13, LAST_COUNT / 2, LAST_COUNT - 1, LAST_COUNT] {
            let affine = seeded_census_affine(count).unwrap();
            assert_eq!(affine, seeded_census_envelope(count).unwrap(), "count={count}");
            assert_eq!(affine.inline_bytes, widths.into_iter().sum::<usize>());
        }
        assert!(matches!(seeded_census_affine(LAST_COUNT + 1), Err(AppendFailure::Native(Error::Bounds))));
    }

    type FileFields = [u128; 4]; // K, V, P, B

    fn file_leaf_fields(q: PublicFileLogicalWork) -> FileFields {
        [q.helper_calls.into(), q.visits.into(), q.potential_bytes.into(), q.control_bytes as u128]
    }

    fn owner_file_row(n: u128, k: u128, b: u128) -> FileFields {
        let v = n.checked_add(k.checked_mul(2).unwrap()).unwrap();
        let p = b.checked_mul(2).unwrap().checked_mul(v.checked_add(1).unwrap()).unwrap();
        [k, v, p, b]
    }

    fn fallback_directory_rows() -> [FileFields; 2] {
        use crate::replicated_decoder::program::source_entry::snapshot_directory::{
            OwnedSnapshotDirectory, RawSnapshotDirectory,
        };
        use pllm_core::public_file::{FileBacking, SnapshotDirectoryError as E};
        use std::path::Path;

        // Mirror the interior partition of the directory owner's typed tests.
        // The private payload only occurs behind a thin sized borrow here;
        // use that borrow shape, including in padded Option/Result/tuples.
        // The owner tests measure the private types and real mapper item.
        type Payload = &'static ();
        type Charged = &'static ();
        type Pending = &'static Option<Arc<RawSnapshotDirectory>>;
        let bytes = |rows: &[(u128, usize)]| -> u128 {
            rows.iter().map(|&(n, width)| n * width as u128).sum()
        };
        let path = bytes(&[
            // Conversion, inherent delegation, and borrowed panic endpoints.
            (5, size_of::<(&OwnedSnapshotDirectory,)>()), (1, size_of::<Pending>()),
            (1, size_of::<bool>()), (4, size_of::<&Path>()),
            // Borrow payload Option, expect, then payload() and TempDir::path.
            (2, size_of::<(&Option<()>,)>()), (3, size_of::<Option<Charged>>()),
            (2, size_of::<(Option<Charged>, &str)>()), (1, size_of::<&str>()),
            (2, size_of::<Charged>()), (2, size_of::<(Charged,)>()),
            (3, size_of::<Payload>()), (1, size_of::<&tempfile::TempDir>()),
            (2, size_of::<(&tempfile::TempDir,)>()),
        ]);
        let check_head = bytes(&[
            (1, size_of::<(&OwnedSnapshotDirectory, FileBacking)>()),
            (1, size_of::<Pending>()), (1, size_of::<bool>()),
        ]);
        #[cfg(unix)]
        let check = {
            use std::{fs::{File, Metadata}, io};
            type Residual = Result<Infallible, E>;
            // A function item has zero size and alignment one; no fn pointer.
            type ItemSlot = ();
            check_head + bytes(&[
                // Payload match/?, payload(), then metadata and its ?.
                (2, size_of::<(&Option<()>,)>()), (2, size_of::<Option<Charged>>()),
                (1, size_of::<Result<Charged, E>>()),
                (1, size_of::<ControlFlow<Residual, Charged>>()), (2, size_of::<Residual>()),
                (2, size_of::<(Charged,)>()), (3, size_of::<Payload>()),
                (2, size_of::<(&File,)>()), (2, size_of::<Result<Metadata, io::Error>>()),
                (1, size_of::<Result<Metadata, E>>()), (1, size_of::<ControlFlow<Residual, Metadata>>()),
                (1, size_of::<Metadata>()), (1, size_of::<&mut Metadata>()),
                // Device comparison and local result construction (outer transfer is Core's).
                (3, size_of::<u64>()), (2, size_of::<(&Metadata,)>()), (1, size_of::<bool>()),
                (2, size_of::<E>()), (4, size_of::<Result<(), E>>()),
                // Mapper, FnOnce Err arm and drop boundary.
                (1, size_of::<(Result<Metadata, io::Error>, ItemSlot)>()),
                (1, size_of::<(ItemSlot, (io::Error,))>()),
                (1, size_of::<io::Error>()), (2, size_of::<(io::Error,)>()),
                (1, size_of::<&mut io::Error>()), (3, size_of::<E>()),
            ])
        };
        #[cfg(not(unix))]
        let check = check_head + bytes(&[
            (1, size_of::<FileBacking>()), (1, size_of::<E>()), (1, size_of::<Result<(), E>>()),
        ]);
        [owner_file_row(29, 5, path), if cfg!(unix) { owner_file_row(49, 14, check) }
            else { owner_file_row(6, 0, check) }]
    }

    fn without_observed_core_lifecycle(got: SelectedFileDelta, rows: [PublicFileLogicalWork; 2],
        counts: [u128; 2]) -> Option<(u64, usize)>
    {
        // Actual-side projection only. Do not use the leaf's P/B to predict
        // expected totals: exact Core P/B checks live with the private types
        // in the Core owner tests and are not accessible to this module.
        let (work, bytes) = file_delta_oracle(rows.map(file_leaf_fields), counts)?;
        Some((got.work.checked_sub(work)?, got.apply_local_bytes.checked_sub(bytes)?))
    }

    fn file_delta_oracle<const N: usize>(rows: [FileFields; N], counts: [u128; N])
        -> Option<(u64, usize)>
    {
        let mut sum = [0u128; 4];
        for (row, count) in rows.into_iter().zip(counts) {
            for (slot, value) in sum.iter_mut().zip(row) {
                *slot = slot.checked_add(value.checked_mul(count)?)?;
            }
        }
        let [k, v, p, b] = sum;
        Some((u64::try_from(k.checked_add(v)?.checked_add(p)?).ok()?, usize::try_from(b).ok()?))
    }

    fn file_delta_frame(elements: usize, offset: usize, words: usize, norm_gamma: bool,
        snapshot_capacity: usize) -> (QueryDimensions, SelectedAppend)
    {
        let first = offset == 0;
        let last = offset.checked_add(words).unwrap() == elements;
        let d = QueryDimensions {
            shapes: 1, shape_capacity: 1, requests: usize::from(norm_gamma),
            gamma_keys: usize::from(norm_gamma), snapshots: 0, snapshot_capacity,
            gamma_capacity: 0, token_capacity: 0, tensors: 0, norms: 0,
            schema_capacity: 0, config_capacity: 0, cursor: 0, offset,
            key_bytes: 1, frame_bytes: words.checked_mul(4).unwrap(),
            owned_key_bytes: 1, owned_rank: if norm_gamma { 2 } else { 1 },
            writer_present: !first, raw_writer_present: !first, scanner_present: !first,
            gamma_present: !first && norm_gamma, norm_present: !first && norm_gamma,
        };
        let selected = SelectedAppend { elements, columns: norm_gamma.then_some(elements),
            rank: if norm_gamma { 2 } else { 1 }, key_bytes: 1, first, last,
            gamma: norm_gamma, norm: norm_gamma.then_some((1, elements, 1)) };
        (d, selected)
    }

    #[test]
    fn seeded_selected_file_delta_independent_branch_oracle() {
        use pllm_core::public_file::{MAX_CHUNK_BYTES, PUBLIC_WRITE_LOGICAL_VERSION};
        assert_eq!(PUBLIC_WRITE_LOGICAL_VERSION, 1);
        // Core's typed_write_quote_matches_independent_fixed_and_scalar_endpoint_equations
        // owns F. Anchor just F at zero, then derive callback sizes and the
        // finite-length slope independently. No production aggregate is input.
        let zero = public_write_logical_quote_v1(0).unwrap();
        let refs = (size_of::<&u8>() as u128).checked_mul(2).unwrap();
        let byte = size_of::<u8>() as u128;
        let word = size_of::<u32>() as u128;
        let callback = refs.checked_add(2 * byte).unwrap().checked_add(6 * word).unwrap();
        let reads = refs.checked_add(3 * byte).unwrap().checked_add(5 * word).unwrap();
        let fixed = (zero.control_bytes as u128).checked_sub(callback).unwrap();
        let raw_at = |n: u128| {
            let slope = callback.checked_mul(2).unwrap().checked_add(reads).unwrap().checked_add(2).unwrap();
            [6u128.checked_add(n.checked_mul(2).unwrap()).unwrap(),
                26u128.checked_add(n.checked_mul(9).unwrap()).unwrap(),
                fixed.checked_mul(54).unwrap().checked_add(n.checked_mul(slope).unwrap()).unwrap(),
                fixed.checked_add(callback).unwrap()]
        };
        assert_eq!(raw_at(0), [zero.helper_calls.into(), zero.visits.into(),
            zero.potential_bytes.into(), zero.control_bytes as u128]);

        // Core's lifecycle_independent_creation_observation_endpoint_census
        // and lifecycle_independent_file_and_lease_finish_layouts independently
        // pin the typed lifecycle B/P on the active target. This test pins
        // N/K and checks composition net of those observed Core leaves.
        let lifecycle = public_file_lifecycle_logical_quote_v1().unwrap();
        let core = [lifecycle.create_computed_in, lifecycle.finish_file];
        let (n, k) = if cfg!(unix) { (208, 56) } else { (161, 41) };
        assert_eq!((core[0].helper_calls, core[0].visits), (k, n + 2 * k));
        assert_eq!((core[1].helper_calls, core[1].visits), (15, 72 + 2 * 15));
        let interior = directory_interior_logical_quote_v1(DirectoryLogicalCase::OwnedFallback).unwrap();
        let [path, check] = fallback_directory_rows();
        assert_eq!(file_leaf_fields(interior.path), path, "OwnedFallback path K/V/P/B");
        assert_eq!(file_leaf_fields(interior.check), check, "OwnedFallback check K/V/P/B");
        for (actual, [k, v, _, b]) in [(interior.path, path), (interior.check, check)] {
            // Counterfeit B with coherently recomputed P used to pass.
            assert_ne!(file_leaf_fields(actual), owner_file_row(v - 2 * k, k, b + 1));
        }
        let pending = directory_interior_logical_quote_v1(DirectoryLogicalCase::OwnedPendingRaw).unwrap();

        // Raw frame bytes and row counts are independent of selector flags.
        // Counts: raw, computed prepare, fallback path, fallback check, finish.
        for (branch, elements, offset, words, raw_bytes, flags, counts) in [
            ("singleton", 3, 0, 3, 12u128, (true, true), [1, 2, 6, 2, 2]),
            ("middle", 6, 2, 2, 8, (false, false), [1, 0, 0, 0, 0]),
            ("last-only", 6, 5, 1, 4, (false, true), [1, 0, 0, 0, 2]),
            ("first-only", 6, 0, 2, 8, (true, false), [1, 2, 6, 2, 0]),
        ] {
            let rows = [raw_at(raw_bytes), path, check];
            let [raw_count, create_count, path_count, check_count, finish_count] = counts;
            let core_counts = [create_count, finish_count];
            let local_counts = [raw_count, path_count, check_count];
            let raw = public_write_logical_quote_v1(usize::try_from(raw_bytes).unwrap()).unwrap();
            assert_eq!([raw.helper_calls.into(), raw.visits.into(), raw.potential_bytes.into(),
                raw.control_bytes as u128], rows[0], "{branch}: raw K/V/P/B");
            assert_eq!(raw.returned_owned_bytes, 0, "{branch}: raw returned owner");
            let expected = file_delta_oracle(rows, local_counts).unwrap();
            for (norm_gamma, snapshot_capacity) in [(false, 0), (true, 0), (true, 1)] {
                let (d, selected) = file_delta_frame(elements, offset, words, norm_gamma, snapshot_capacity);
                assert_eq!((selected.first, selected.last), flags, "{branch}");
                assert_eq!(d.frame_bytes as u128, raw_bytes, "{branch}");
                let got = selected_file_delta(d, selected).unwrap();
                assert_eq!(without_observed_core_lifecycle(got, core, core_counts),
                    Some(expected), "{branch}: work/C net of observed Core lifecycle");
                for i in 0..core_counts.len() {
                    let mut wrong = core_counts;
                    wrong[i] = if wrong[i] == 0 { 1 } else { wrong[i] - 1 };
                    assert_ne!(without_observed_core_lifecycle(got, core, wrong), Some(expected),
                        "{branch}: {} count mutation", ["computed prepare", "finish"][i]);
                }
            }

            for (i, label) in ["raw write", "fallback path", "fallback check"].into_iter().enumerate()
            {
                let mut wrong = local_counts;
                wrong[i] = if wrong[i] == 0 { 1 } else { wrong[i] - 1 };
                let (work, bytes) = file_delta_oracle(rows, wrong).unwrap();
                assert_ne!(work, expected.0, "{branch}: {label} work mutation");
                assert_ne!(bytes, expected.1, "{branch}: {label} C mutation");
            }
            for (label, n) in [("encoded length", 2 * raw_bytes), ("declared raw size", 4 * elements as u128),
                ("chunk limit", MAX_CHUNK_BYTES as u128)]
            {
                if n == raw_bytes { continue; } // singleton already writes the whole raw file
                let mut wrong = rows;
                wrong[0] = raw_at(n);
                let (work, bytes) = file_delta_oracle(wrong, local_counts).unwrap();
                assert_ne!(work, expected.0, "{branch}: {label}");
                assert_eq!(bytes, expected.1, "{branch}: only raw work depends on length");
            }
            if flags.0 {
                let mut wrong = rows;
                wrong[1] = file_leaf_fields(pending.path);
                wrong[2] = file_leaf_fields(pending.check);
                assert_ne!(file_delta_oracle(wrong, local_counts), Some(expected), "{branch}: wrong directory case");
            }
        }
    }

    #[test]
    fn seeded_selected_file_delta_checks_overflow_and_quote_refusal() {
        use pllm_core::public_file::MAX_CHUNK_BYTES;
        let (mut d, selected) = file_delta_frame(6, 2, 2, false, 0);
        for invalid in [MAX_CHUNK_BYTES + 1, usize::MAX] {
            d.frame_bytes = invalid;
            assert_eq!(selected_file_delta(d, selected), Err(AppendQuoteError::Bounds));
        }
        // Fixed-layout suppliers cannot be made to refuse by a frame. Check
        // their actual typed None mapper, not an alternate production supplier.
        assert_eq!(selected_file_leaf::<PublicFileLifecycleLogicalQuote>(None), Err(AppendQuoteError::Bounds));
        assert_eq!(selected_file_leaf::<DirectoryInteriorLogicalQuote>(None), Err(AppendQuoteError::Bounds));
        assert!(matches!(append_quote_failure(AppendQuoteError::Bounds), AppendFailure::Native(Error::Bounds)));

        let mut delta = SelectedFileDelta { work: u64::MAX - 6, apply_local_bytes: usize::MAX - 8 };
        let row = PublicFileLogicalWork { helper_calls: 1, visits: 1, potential_bytes: 1, control_bytes: 4 };
        let expected = file_delta_oracle([
            [u128::from(u64::MAX - 6), 0, 0, (usize::MAX - 8) as u128], [1, 1, 1, 4]], [1, 2]);
        delta.include(row, 2).unwrap();
        assert_eq!(Some((delta.work, delta.apply_local_bytes)), expected);
        assert_eq!(expected, Some((u64::MAX, usize::MAX)));
        for (label, leaf) in [("work sum", PublicFileLogicalWork { visits: 1, ..Default::default() }),
            ("C sum", PublicFileLogicalWork { control_bytes: 1, ..Default::default() })]
        {
            assert_eq!(file_delta_oracle([[u64::MAX as u128, 0, 0, usize::MAX as u128],
                file_leaf_fields(leaf)], [1, 1]), None, "{label}");
            assert_eq!(delta.include(leaf, 1), Err(AppendQuoteError::Bounds), "{label}");
            assert_eq!((delta.work, delta.apply_local_bytes), expected.unwrap(), "{label}: no partial sum");
        }
        for (label, leaf, count) in [
            ("work scale", PublicFileLogicalWork { potential_bytes: u64::MAX, ..Default::default() }, 2),
            ("C scale", PublicFileLogicalWork { control_bytes: usize::MAX, ..Default::default() }, 2),
            ("K+V+P", PublicFileLogicalWork { helper_calls: 1, visits: 1,
                potential_bytes: u64::MAX, ..Default::default() }, 1),
        ] {
            let mut zero = SelectedFileDelta { work: 0, apply_local_bytes: 0 };
            assert_eq!(file_delta_oracle([file_leaf_fields(leaf)], [count.into()]), None, "{label}");
            assert_eq!(zero.include(leaf, count), Err(AppendQuoteError::Bounds), "{label}");
        }
    }

    #[test]
    fn seeded_selected_file_delta_source_matches_typed_roles_and_stays_dormant() {
        use super::super::typed_append_tests::lexical;

        let quote = include_str!("compact_publisher_append_quote.rs")
            .split("mod seeded_source_tests").next().unwrap();
        assert_eq!(quote.matches("selected_file_delta(").count(), 1); // definition only
        let body = lexical(quote.split_once("fn selected_file_delta(").unwrap().1
            .split_once("\n}\n").unwrap().0);
        // Pin evaluation, not merely uses: middle does not fetch lifecycle or
        // directory; last-only fetches lifecycle but not directory. First-only
        // fetches both but does not finish; singleton executes both inner arms.
        let guarded = lexical(r#"
            d: QueryDimensions, selected: SelectedAppend) -> Q<SelectedFileDelta> {
                let raw = selected_file_leaf(public_write_logical_quote_v1(d.frame_bytes))?;
                let mut delta = SelectedFileDelta {
                    work: add(add(raw.helper_calls, raw.visits)?, raw.potential_bytes)?,
                    apply_local_bytes: raw.control_bytes,
                };
                if selected.first || selected.last {
                    let lifecycle = selected_file_leaf(public_file_lifecycle_logical_quote_v1())?;
                    const ROLES: u64 = 2;
                    if selected.first {
                        let interior = selected_file_leaf(directory_interior_logical_quote_v1(
                            DirectoryLogicalCase::OwnedFallback))?;
                        delta.include(lifecycle.create_computed_in, ROLES)?;
                        delta.include(interior.path, ROLES * 3)?;
                        delta.include(interior.check, ROLES)?;
                    }
                    if selected.last {
                        delta.include(lifecycle.finish_file, ROLES)?;
                    }
                }
                Ok(delta)
        "#);
        assert_eq!(body, guarded);
        for (guard, evaluation) in [
            ("ifselected.first||selected.last{",
             "letlifecycle=selected_file_leaf(public_file_lifecycle_logical_quote_v1())?;"),
            ("ifselected.first{",
             "letinterior=selected_file_leaf(directory_interior_logical_quote_v1(DirectoryLogicalCase::OwnedFallback))?;"),
        ] {
            let reached = format!("{guard}{evaluation}");
            assert!(body.contains(reached.as_str()));
            let hoisted = body.replacen(reached.as_str(), &format!("{evaluation}{guard}"), 1);
            assert_ne!(hoisted, guarded, "hoist across {guard}");
        }
        let source = lexical(include_str!("compact_publisher.rs"));
        assert!(!source.contains("selected_file_delta"));
        assert!(source.contains("key_bytes:key.len(),frame_bytes:bytes.len(),"));
        let apply = source.split_once("fnappend_apply_bounded_typed").unwrap().1
            .split_once("fnbounded_callbacks").unwrap().0;
        fn branch<'a>(source: &'a str, marker: &str) -> (&'a str, &'a str, &'a str) {
            let (before, after_open) = source.split_once(marker).unwrap();
            let mut depth = 1;
            for (i, ch) in after_open.char_indices() {
                if ch == '{' { depth += 1; }
                if ch == '}' { depth -= 1; }
                if depth == 0 { return (before, &after_open[..i], &after_open[i + 1..]); }
            }
            panic!("unclosed {marker}");
        }
        let (before_first, first, after_first) = branch(apply, "ifselected.first{");
        assert!(before_first.ends_with("let(_,shape)=state.shapes.get(state.cursor).ok_or(Error::Binding)?;"));
        let first_prefix = lexical(r#"
            state.scan = Some(Scan::new_typed(selected.elements,
                if shape.len() == 2 { Some(shape[1]) } else { None })?);
            state.writer = Some(PublicFileWriter::new_computed_in_typed(
                u64::try_from(selected.elements).map_err(bounded_integer_error)?
                    .checked_mul(8).ok_or(Error::Bounds)?, Arc::clone(&state.directory))
                    .map_err(typed_create_error)?);
            state.raw_writer = Some(PublicFileWriter::new_computed_in_typed(
                u64::try_from(selected.elements).map_err(bounded_integer_error)?
                    .checked_mul(4).ok_or(Error::Bounds)?, Arc::clone(&state.directory))
                    .map_err(typed_create_error)?);
        "#);
        assert!(first.starts_with(first_prefix.as_str()));
        let (middle, last, after_last) = branch(after_first, "ifstate.offset==selected.elements{");
        assert_eq!(middle, lexical(r#"
            state.scan.as_mut().ok_or(Error::Binding)?.append_bounded_typed(offset, bytes,
                state.writer.as_mut().ok_or(Error::Binding)?,
                state.gamma.as_mut().map(const { payload_gamma_callback() }), state.norms.as_mut())?;
            state.raw_writer.as_mut().ok_or(Error::Binding)?.write_typed(bytes)
                .map_err(const { payload_raw_callback() })?;
            #[cfg(test)] typed_append_retirement_checkpoint(state);
            state.offset = state.offset.checked_add(bytes.len() / 4).ok_or(Error::Bounds)?;
        "#).as_str());
        assert!(last.starts_with(lexical("let summary = state.scan.take().ok_or(Error::Binding)?.finish_typed()?;
            let encoded = state.writer.take().ok_or(Error::Binding)?.finish_typed().map_err(typed_finish_error)?;
            let raw = state.raw_writer.take().ok_or(Error::Binding)?.finish_typed().map_err(typed_finish_error)?;").as_str()));
        for outside_first in [before_first, after_first] {
            assert!(!outside_first.contains("PublicFileWriter::new_computed_in_typed("));
        }
        for outside_last in [before_first, first, middle, after_last] {
            assert!(!outside_last.contains(".finish_typed("));
        }
    }

    fn expected<A,T,E>(calls:usize,controls:usize,retained:usize)->AppendFixedGroup {
        let bytes=2*size_of::<A>()+2*size_of::<Result<T,E>>()
            +size_of::<ControlFlow<Result<Infallible,E>,T>>()+size_of::<Result<Infallible,E>>();
        AppendFixedGroup {calls,controls,bytes,retained,peak:bytes+retained}
    }
    fn factory<F,C,U,A>(_:&F)->[AppendFixedGroup;5] where
        F: Fn(&'static str,usize,&'static [u8])->(C,U,A),
        C: for<'s,'m> FnOnce(&'s Collection,&'m Manifest)->R<QueryDimensions>,
        U: for<'s,'m> FnOnce(&'s Collection,&'m Manifest,QueryDimensions)->Result<SeededAdmission,AppendFailure>,
        A: for<'s,'r,'o> FnOnce(&'s mut Collection,SourceRecords<'r>,&'o OriginalSourcePlan)->R<()>,
    {
        assert!(type_name::<F>().ends_with("compact_publisher::seeded_callbacks"));
        let expected=[
            expected::<(&str,usize,&[u8]),(C,U,A),AppendFailure>(1,1,
                4*size_of::<F>()+size_of::<(C,U,A)>()+align_of::<(C,U,A)>()),
            expected::<(&Collection,&Manifest),QueryDimensions,Error>(1,1,4*size_of::<C>()),
            expected::<(&Collection,&Manifest,QueryDimensions),SeededAdmission,AppendFailure>(1,1,4*size_of::<U>()),
            expected::<(&mut Collection,SourceRecords<'_>,&OriginalSourcePlan),(),Error>(1,1,4*size_of::<A>()),
            expected::<(&mut std::slice::Iter<'_,(&str,usize,&[u8])>,),Option<&(&str,usize,&[u8])>,AppendFailure>(3,4,0),
        ];
        assert_eq!(expected,APPEND_FACTORY_GROUPS);
        for group in expected {
            assert_eq!(append_group_work(group),
                (group.calls+group.controls+2*group.bytes*(group.calls+group.controls+1)) as u64);
        }
        expected
    }
    fn build<F,B>(_:&F) where
        F: Fn(Arc<dyn pllm_core::public_file::SnapshotDirectory>,OwnedBudget,usize,usize,usize)->B,
        B: for<'o,'r> FnOnce(&'o OriginalSourcePlan,SourceRecords<'r>)->R<Collection>,
    {
        assert!(type_name::<F>().ends_with("compact_publisher::seeded_build_factory"));
        let expected=[
            expected::<(Arc<dyn pllm_core::public_file::SnapshotDirectory>,OwnedBudget,usize,usize,usize),B,Error>(
                1,1,4*size_of::<F>()+4*size_of::<B>()),
            expected::<(&OriginalSourcePlan,SourceRecords<'_>),Collection,Error>(1,1,0),
            expected::<(&pllm_models::DecoderPlan,WeightMode),(BTreeMap<String,Vec<usize>>,usize),String>(
                1,1,size_of::<BTreeMap<String,usize>>()),
            expected::<(),usize,String>(2,2,0),
        ];
        assert_eq!(expected,APPEND_BUILD_GROUPS);
    }
    #[test]
    fn seeded_append_actual_named_factory_items_and_independent_abi_census() {
        let factory=factory(&seeded_callbacks);
        build(&seeded_build_factory);
        let entry=[
            expected::<(&Collection,&Manifest),QueryDimensions,Error>(21,10,0),
            expected::<([BoundedRow;10],BoundedEnvelope),BoundedEnvelope,AppendFailure>(23,24,0),
            expected::<(&OriginalSourcePlan,&mut OwnedExternalCharge,usize,u64),(),Error>(19,13,0),
            expected::<(usize,usize),usize,Error>(8,8,0),
        ];
        assert_eq!(entry,APPEND_ENTRY_GROUPS);
        let all=factory.into_iter().chain(entry);
        let independently_priced=all.clone().map(|g|
            (g.calls+g.controls+2*g.bytes*(g.calls+g.controls+1)) as u64).sum::<u64>();
        assert_eq!(APPEND_ENTRY_WORK,independently_priced);
        assert_eq!(crate::replicated_decoder::source::APPEND_ENTRY_BYTES,
            all.clone().map(|g|g.peak).sum::<usize>());
        for g in all {
            let work=(g.calls+g.controls+2*g.bytes*(g.calls+g.controls+1)) as u64;
            assert_ne!(independently_priced-work,APPEND_ENTRY_WORK);
        }
        // Reference witnesses must be const and name the actual factory item;
        // neither a same-sized closure nor a function-pointer coercion suffices.
        let source=include_str!("compact_publisher_append_quote.rs").split("mod seeded_source_tests").next().unwrap();
        assert_eq!(source.matches("seeded_factory_layout(&seeded_callbacks)").count(),1);
        assert_eq!(source.matches("build_factory_layout(&seeded_build_factory)").count(),1);
        assert!(!source.contains("seeded_callbacks as fn"));
        assert!(!source.contains("seeded_build_factory as fn"));
    }
    fn check_callbacks<C:'static,U:'static,A:'static>(capture:&C,query:&U,apply:&A)
    where
        C: for<'s,'m> FnOnce(&'s Collection,&'m Manifest)->R<QueryDimensions>,
        U: for<'s,'m> FnOnce(&'s Collection,&'m Manifest,QueryDimensions)->Result<SeededAdmission,AppendFailure>,
        A: for<'s,'r,'o> FnOnce(&'s mut Collection,SourceRecords<'r>,&'o OriginalSourcePlan)->R<()>,
    {
        assert_ne!(TypeId::of::<C>(),TypeId::of::<U>());
        assert_ne!(TypeId::of::<C>(),TypeId::of::<A>());
        assert_ne!(TypeId::of::<U>(),TypeId::of::<A>());
        assert!(type_name::<C>().contains("seeded_callbacks::"));
        assert!(type_name::<U>().contains("seeded_callbacks::"));
        assert!(type_name::<A>().contains("append_apply_bounded_typed::"));
        let row=|bytes:usize,k:usize,v:usize| ((k+v+2*bytes*(k+v+1)) as u64,bytes);
        let r=[
            row(2*size_of::<(&str,usize,&[u8])>()+2*size_of::<(C,U,A)>(),1,1),
            row(expected::<(&Collection,&Manifest),QueryDimensions,Error>(1,1,0).bytes+4*size_of::<C>(),1,1),
            row(expected::<(&Collection,&Manifest,QueryDimensions),SeededAdmission,AppendFailure>(1,1,0).bytes+4*size_of::<U>(),1,1),
            row(expected::<(&mut Collection,SourceRecords<'_>,&OriginalSourcePlan),(),Error>(1,1,0).bytes+4*size_of::<A>(),1,1),
            row(expected::<(&Option<Collection>,&Collection,&OriginalSourcePlan,bool),&Collection,Error>(9,4,0).bytes,9,4),
            row(expected::<(&Collection,&Manifest,&str,&[u8]),QueryDimensions,Error>(1,23,0).bytes,1,23),
            row(expected::<QueryDimensions,(),Error>(19,10,0).bytes,19,10),
            row(expected::<(&Vec<(String, Vec<usize>)>, &[(String, Vec<usize>)], usize,
                Option<&(String, Vec<usize>)>, Error), &(String, Vec<usize>), Error>(4,4,0).bytes,4,4),
            row(2*size_of::<(&String,&Vec<usize>)>()+2*size_of::<(usize,usize)>(),2,3),
            row(expected::<([BoundedRow;32],[BoundedRow;8],BoundedEnvelope,(usize,usize,usize)),
                BoundedEnvelope,AppendFailure>(40,46,0).bytes,40,46),
        ];
        let got=seeded_capture_envelope(capture,query,apply).unwrap();
        assert_eq!(got.work,r.iter().map(|x|x.0).sum::<u64>());
        assert_eq!(got.inline_bytes,r.iter().map(|x|x.1).sum::<usize>());
        for (work,bytes) in r {
            assert_ne!(got.work-work,got.work);
            assert_ne!(got.inline_bytes-bytes,got.inline_bytes);
        }
    }
    #[test]
    fn seeded_append_real_cua_identity_and_capture_rows_independent_of_layout_only() {
        // Arithmetic ABI fixture only. No C/U/A is invoked or production entry
        // permitted. Production const witnesses never evaluate this factory.
        let (capture,query,apply)=seeded_callbacks("abi",0,&[0,0,0,0]);
        check_callbacks(&capture,&query,&apply);
    }

    #[test]
    fn seeded_append_shared_selector_and_pending_observation_splices_match_ordinary() {
        let source=include_str!("compact_publisher.rs");
        let selector=source.split("macro_rules! emit_select_append").nth(1).unwrap()
            .split("emit_select_append!(select_append").next().unwrap();
        let expected=r#"{
            ($name:ident, $error:ty, [$($convert:ident)?], [$($before_lookup:tt)*]) => {
            fn $name(state: &Collection, key: &str, offset: usize, bytes: &[u8])
                -> Result<SelectedAppend, $error>
            {
            let (name, shape) = state.shapes.get(state.cursor).ok_or(Error::Binding)?;
            let name_len = name.len();
            let key_len = key.len();
            if name_len > MAX_PROGRAM_BYTES || key_len > MAX_PROGRAM_BYTES
                || source_registry::array_bytes::<usize>(shape.len())? > MAX_PROGRAM_BYTES
            { return Err(Error::Bounds$(.$convert())?); }
            if name_len != key_len || name != key || offset != state.offset
            { return Err(Error::Binding$(.$convert())?); }
            let elements = shape.iter().try_fold(1usize, const { shape_product_callback() })?;
            let end = offset.checked_add(bytes.len() / 4).ok_or(Error::Bounds)?;
            if elements == 0 || bytes.is_empty() || bytes.len() > CHUNK * 4
                || bytes.len() % 4 != 0 || end > elements
            { return Err(Error::Binding$(.$convert())?); }
            $($before_lookup)*
            let norm = state.requests.get(key).copied();
            if let Some((rows, columns, block_rows)) = norm {
                source_norms::BlockScan::exact_layout(rows, columns, block_rows)?;
                if rows.checked_mul(columns).ok_or(Error::Bounds)? != elements {
                    return Err(Error::Shape$(.$convert())?);
                }
            }
            Ok(SelectedAppend { elements, columns: if shape.len() == 2 { Some(shape[1]) } else { None },
                rank: shape.len(), key_bytes: key.len(),
                first: offset == 0, last: end == elements,
                gamma: state.gamma_keys.contains(key), norm })
            }
            };
        }"#;
        let normalize=|s:&str| s.lines().filter(|line|!line.trim_start().starts_with("//"))
            .flat_map(str::chars).filter(|c|!c.is_whitespace()).collect::<String>();
        assert_eq!(normalize(selector),normalize(expected));
        let bounded=source.split("fn append_apply_bounded_typed<'a>").nth(1).unwrap()
            .split("pub(in crate::replicated_decoder) fn bounded_callbacks").next().unwrap();
        let geometry=source.split("fn append_apply_geometry_bytes<'a>").nth(1).unwrap()
            .split("// Exact acquisitions").next().unwrap();
        let selected="letselected=select_append(state,key,offset,bytes)?;";
        // These are distinct items, not interchangeable duplicate occurrences.
        assert_eq!(normalize(bounded).matches(selected).count(),1);
        assert_eq!(normalize(geometry).matches(selected).count(),1);
        let source=normalize(source);
        assert_eq!(source.matches("#[cfg(all(test,unix))]fnappend_apply_geometry_bytes<'a>").count(),1);
        let byte_raw=r#"#[cfg(all(test,unix))]
            emit_append_apply!(append_apply_byte_raw,new_bounded_typed,append_bounded_typed,
                finish_bounded_typed,[],new_computed_in_typed,typed_create_error,finish_typed,
                typed_finish_error,[],byte_append_raw,probe:impl FnOnce(&Collection,usize)->usize+'a);"#;
        assert_eq!(source.matches(&normalize(byte_raw)).count(),1);
        for statement in [
            "emit_select_append!(select_append,Error,[],[]);",
            "emit_select_append!(select_seeded_append,AppendFailure,[into],[append_external(AppendGate::QueryLookup,AppendImport::RegistryLookupInsertClear,AppendFacet::RegistryComparisonClear)?;]);",
            "$($before_observation)*ifletSome(norms)=&state.norms{matchnorms.pending_backing()?{",
            "emit_append_payload_baselines!(append_payload_baselines,Error,[],[]);",
            "emit_append_payload_baselines!(seeded_append_payload_baselines,AppendFailure,[into],[append_external(AppendGate::QueryObservation,AppendImport::PendingRemainingRetirement,AppendFacet::PendingObservationRetirement)?;]);",
            "[contracts:&BoundedContracts],select_append,append_payload_baselines,[",
            "[],select_seeded_append,seeded_append_payload_baselines,[",
        ] {
            assert_eq!(source.matches(statement).count(),1,"{statement}");
        }
    }
    #[test]
    fn seeded_append_all_twenty_one_requirements_independently_omissible() {
        use SeededRequirementOwner as O;
        let expected=[
            (Import::PredecessorQueryAndDebit,O::Predecessor),(Import::IngressPhase,O::Phase),
            (Import::IngressAdmission,O::Admission),(Import::CollectorAttemptDrop,O::Attempt),
            (Import::IngressCallableAbi,O::Factory),(Import::OriginalPrepay,O::Original),
            (Import::ChargeResizePeak,O::Charge),
            (Import::ScannerPremises,O::External(AppendGate::Apply,AppendFacet::ScannerBacking)),
            (Import::TypedWriterCreationBody,O::External(AppendGate::Apply,AppendFacet::WriterCreateBacking)),
            (Import::TypedWriterFinishBody,O::External(AppendGate::Apply,AppendFacet::WriterFinishBacking)),
            (Import::ActualDirectoryBody,O::External(AppendGate::Directory,AppendFacet::PathFactoryPartialDrop)),
            (Import::PendingRemainingRetirement,O::External(AppendGate::QueryObservation,AppendFacet::PendingObservationRetirement)),
            (Import::LastDirectoryArc,O::External(AppendGate::Directory,AppendFacet::LastHandle)),
            (Import::VecZeroAllocator,O::External(AppendGate::Apply,AppendFacet::ExactZeroBacking)),
            (Import::CloneStringAllocator,O::External(AppendGate::Build,AppendFacet::ShapesKnownMapStringError)),
            (Import::NormConstructFinishRetire,O::External(AppendGate::Apply,AppendFacet::NormRetirement)),
            (Import::RegistryLookupInsertClear,O::External(AppendGate::QueryLookup,AppendFacet::RegistryComparisonClear)),
            (Import::SnapshotVecGrowthDrop,O::External(AppendGate::Apply,AppendFacet::SnapshotRetirement)),
            (Import::CollectionAndManifestDrop,O::External(AppendGate::Build,AppendFacet::CollectionPartialDrop)),
            (Import::ResidentCapacity,O::External(AppendGate::Build,AppendFacet::ResidentBacking)),
            (Import::PublicCancelRetirement,O::HeldPublic),
        ];
        assert_eq!(expected,SEEDED_REQUIREMENT_OWNERS);
        assert_eq!(expected.map(|row|row.0),BOUNDED_REQUIREMENTS);
        for omitted in 0..21 {
            let mut reduced=expected.to_vec();reduced.remove(omitted);
            assert_ne!(reduced.as_slice(),SEEDED_REQUIREMENT_OWNERS.as_slice());
        }
        for (import,owner) in expected {
            if let O::External(gate,facet)=owner {
                assert!(matches!(append_external(gate,import,facet),Err(AppendFailure::Refused {
                    gate:g,import:i,facet:f }) if (g,i,f)==(gate,import,facet)));
            }
        }
        assert!(matches!(append_external(AppendGate::PublicCancel,Import::PublicCancelRetirement,
            AppendFacet::PublicRetirement),Err(AppendFailure::Refused {..})));
    }
    fn tokens(s:&str)->String { s.chars().filter(|c|!c.is_whitespace()).collect() }
    #[test]
    fn seeded_append_full_legacy_constructor_emitters_literal_oracle() {
        let source=include_str!("compact_publisher.rs");
        let expected_build=r#"{
            ($original:ident,$directory:ident,$root:ident,$norm_scan:ident,$norm_bytes:ident,$names:ident) => {{
                let (shapes,vocabulary)=program::source_shapes_from_plan($original.plan(),WeightMode::Public).map_err(allocation)?;
                let requests=source_norms::requests_funded(&$original.plan().prefill)?;
                let envelope=source_norms::requests_envelope(&requests)?;
                if envelope.total_bytes>mul(4,add($norm_scan,add($norm_bytes,$names).map_err(allocation)?).map_err(allocation)?,).map_err(allocation)? {
                    return Err(Error::Bounds);
                }
                let gamma_keys=gamma_keys_from_operations(&$original.plan().prefill.operations)?;
                let mut ordered=Vec::new();
                ordered.try_reserve_exact(shapes.len()).map_err(allocation)?;
                ordered.extend(shapes);
                let mut snapshots=Vec::new();
                snapshots.try_reserve_exact(ordered.len()).map_err(allocation)?;
                if snapshots.capacity()!=ordered.len()||ordered.capacity()!=ordered.len() {return Err(Error::Bounds);}
                Ok(Collection {
                    $directory,shapes:ordered,requests,gamma_keys,snapshots,
                    #[cfg(test)]retirement_snapshots:retirement::Sentinel::dormant(),
                    writer:None,#[cfg(test)]retirement_writer:retirement::Sentinel::dormant(),
                    raw_writer:None,#[cfg(test)]retirement_raw_writer:retirement::Sentinel::dormant(),
                    scan:None,gamma:None,norms:None,tokens:Zeroizing::new(Vec::new()),
                    cursor:0,offset:0,issued:0,issue_offset:0,vocabulary,$root,
                    #[cfg(test)]retirement_all_fields:retirement::Sentinel::dormant(),
                })
            }};
        }"#;
        let actual=source.split("macro_rules! compact_build_body").nth(1).unwrap()
            .split("fn seeded_build_factory").next().unwrap();
        let mut actual=tokens(actual);
        // Pin each test-only initializer, then compare the entire remaining
        // emitter against the legacy literal with the reviewed gamma helper.
        for candidate in [
            "#[cfg(all(test,unix))]byte_raw_writer:None,",
            "#[cfg(all(test,unix))]geometry_active:None,",
        ] {
            assert_eq!(actual.matches(candidate).count(),1,"{candidate}");
            actual=actual.replacen(candidate,"",1);
        }
        assert_eq!(actual,tokens(expected_build));
        assert_ne!(actual.replace("ordered.extend(shapes);",""),tokens(expected_build));
        let expected_census=r#"{
            ($header:ident,$rows:ident,$outputs:ident,$publisher:ty,$add:ident,$mul:ident,$map:ident,
             ($count:ident,$names:ident,$width:ident,$records:ident,$max_id_bytes:ident,
              $norm_scan:ident,$norm_bytes:ident,$manifest_bytes:ident,$collection_bytes:ident,
              $visits:ident,$initial_collection_bytes:ident,$initial_visits:ident),
             ($census_error:expr,$shape_error:expr,$width_error:expr,$visits_error:expr,$initial_error:expr),
             [$($pre_walk:tt)*],[$($pre_core:tt)*],$backing_bytes:expr,$writer_creation_bytes:expr) => {
                let $count=$header.original().plan().prefill.operations.len();
                let census_work=$mul($mul($add($count,1)?,$add($count,1)?)?,256)?;
                let census_with_id_bound=$add(census_work,$mul(2,$count)?)?;
                $header.admit_collection(0,0,u64::try_from(census_with_id_bound).map_err(|_|$census_error)?,).map_err($map)?;
                $($pre_walk)*
                let plan=$header.original().plan();
                let mut $names=0usize;let mut $width=1usize;let mut $records=0usize;let mut $max_id_bytes=0usize;
                let mut storage=SourceStorageShape::default();
                for op in &plan.prefill.operations {
                    $names=$add($names,op.id.len())?;$max_id_bytes=$max_id_bytes.max(op.id.len());
                    let lanes=usize::try_from(*op.output_shape.last().ok_or($shape_error)?).map_err(|_|$width_error)?;
                    $width=$width.max(lanes);
                    if op.operator==pllm_models::ModelOperator::RotaryEmbedding {
                        let width=lanes.max(1);
                        storage.rotary_width=Some(storage.rotary_width.map_or(width,|old|old.min(width)));
                    }
                    for attribute in ["weight","bias"] {
                        if let Some(key)=op.attributes.get(attribute).and_then(|v|v.as_str()) {
                            $names=$add($names,key.len())?;$records=$add($records,1)?;
                            storage.record(op.operator,attribute,lanes).map_err($map)?;
                        }
                    }
                }
                let tree=source_registry::tree_entry_bytes::<(String,SourceTensor)>().map_err($map)?;
                let norm_tree=source_registry::tree_entry_bytes::<(String,source_norms::BlockNorms)>().map_err($map)?;
                let shape_bytes=$mul($records,$add(tree,2*size_of::<usize>())?)?;
                let gamma_bytes=storage.gamma_bytes().map_err($map)?;
                let $norm_bytes=$add($mul($records,norm_tree)?,storage.norm_block_bytes().map_err($map)?)?;
                let $manifest_bytes=$add($add(size_of::<Manifest>(),
                    $add($header.manifest().schema.capacity(),$header.manifest().config.capacity(),)?,)?,
                    $mul(4,$add($add(shape_bytes,gamma_bytes)?,$add($norm_bytes,$names)?)?,)?,)?;
                let $norm_scan=source_norms::BlockScan::storage_hull_bytes($width).map_err($map)?;
                $($pre_core)*
                let files=$mul($records,$add($add(size_of::<Snapshot>(),
                    $mul(2,$backing_bytes)?,)?,
                    $add(2*size_of::<PublicFileWriter>()+4*size_of::<Sha256>(),
                        $mul(2,$writer_creation_bytes)?,)?,)?,)?;
                let scratch=$add($add(compact_publisher_scan_bytes(),
                    $mul(4,size_of::<Arc<dyn pllm_core::public_file::SnapshotDirectory>>(),)?,)?,
                    $add(8*CHUNK*size_of::<u64>(),$mul($rows+$outputs+1,32)?)?,)?;
                let $collection_bytes=$add($mul(4,$names)?,$add(
                    $mul(3,size_of::<Publisher>()+size_of::<$publisher>()+size_of::<Collection>(),)?,
                    $add(scratch,$mul(4,$add($add(shape_bytes,$names)?,
                        $add(gamma_bytes,$add($add(files,$norm_scan)?,$norm_bytes)?)?,)?,)?,)?,)?,)?;
                let $visits=u64::try_from($add(census_work,
                    $mul($mul($add($width,1)?,$add($width,1)?)?,256)?,)?).map_err(|_|$visits_error)?;
                let reverse=source_norms::funded_reverse_quote($count,$max_id_bytes).map_err($map)?;
                let known=constructor_retained::known_retained_bytes($count,$names).map_err($map)?;
                let $initial_collection_bytes=$add($collection_bytes,$add(reverse.peak_bytes,known)?)?;
                let $initial_visits=$visits.checked_add(reverse.work).ok_or($initial_error)?;
            };
        }"#;
        let actual=source.split("macro_rules! compact_constructor_census").nth(1).unwrap()
            .split("macro_rules! compact_disk_tail").next().unwrap();
        assert_eq!(tokens(actual),tokens(expected_census));
        assert_ne!(tokens(actual).replace("$max_id_bytes.max(op.id.len())","0"),tokens(expected_census));
        // Pin COMPLETE ordinary invocation operands, not just counts/templates.
        let call=r#"compact_constructor_census!(header,rows,outputs,Self,add,mul,compact_norm_error,
            (count,names,width,records,max_id_bytes,norm_scan,norm_bytes,manifest_bytes,
             collection_bytes,visits,initial_collection_bytes,initial_visits),
            ("compact census work overflow","empty compact source shape","compact width overflow",
             "compact visits overflow","compact initial visits overflow"),[],[],
            pllm_core::public_file::backing_bytes()?,
            pllm_core::public_file::writer_creation_bytes()?);"#;
        assert_eq!(tokens(source).matches(&tokens(call)).count(),1);
        assert_eq!(source.matches("compact_build_body!(original,directory,root,norm_scan,norm_bytes,names)").count(),2);
        assert_eq!(source.matches("compact_disk_tail!(owner,disk_bytes,compact_norm_error,String::from(\"compact publisher capacity overflow\"));").count(),1);
        assert_eq!(source.matches("compact_disk_tail!(owner,disk_bytes,seeded_native,Error::Bounds);").count(),1);
    }
    #[test]
    fn seeded_constructor_second_census_debit_one_short() {
        // Seeded ingress refuses before installing a header. Exercise the real
        // constructor at its private seam with ordinary owner-funded headers.
        let experiment = serde_json::to_vec(&serde_json::json!({
            "schema":"pllm.experiment.v1", "name":"second-census-debit",
            "pipeline":{"model":{"source":"original-tiny-source"},"components":{
                "linear":{"component":crate::replicated_decoder::sdk::PROTOCOL,"params":{
                    "weights":"public","range_policy":"checked","max_abs_activation":1,"storage":"compact"
                }}
            }},
            "deployment":{"kind":"local","root":"."},
            "budget":{"requests":1,"max_input_tokens":4,"max_new_tokens":2}
        })).unwrap();
        let config = br#"{"model_type":"llama","hidden_size":2,"intermediate_size":2,
            "num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,
            "vocab_size":3,"max_position_embeddings":64,"rope_theta":10000,
            "rms_norm_eps":0.000001,"tie_word_embeddings":false,"hidden_act":"silu",
            "attention_bias":false,"head_dim":2,"attention_dropout":0.0,"use_cache":true}"#;
        let fresh = || SourceHeaderEntry::prepare_compact(
            &experiment, config, 1, 2, [1; 32], [2; 32], [3; 32],
        ).unwrap();

        let baseline = fresh();
        let witness = baseline.clone_collection_budget().unwrap();
        drop(baseline);
        let retired_bytes = witness.budget().used_bytes();
        drop(witness);

        for case in ["F-1", "(F+A)-1", "F+A"] {
            let mut header = fresh();
            let witness = header.clone_collection_budget().unwrap();
            let count = header.original().plan().prefill.operations.len();
            let first = u64::try_from(256 * (count + 1).pow(2) + 2 * count).unwrap();
            let second = seeded_census_affine(count).unwrap().work;
            // Metadata prepay burns on exhaustion without committing that debit.
            // Successful prepays clear the burn bit; header drop is not an attempt.
            let (available, committed, burned_on_refusal) = match case {
                "F-1" => (first - 1, 0, true),
                "(F+A)-1" => (first + second - 1, first, true),
                "F+A" => (first + second, first + second, false),
                _ => unreachable!(),
            };
            let (used, limit, burned) = header.original().append_ledger_for_test().unwrap();
            assert!(!burned);
            let drain = (limit - used).checked_sub(available).unwrap();
            header.admit_collection(0, 0, drain).unwrap();
            let active_bytes = witness.budget().used_bytes();
            let ledger = header.original().observe_append_ledger_for_test();
            assert_eq!(witness.budget().used_bytes(), active_bytes, "{case}");
            let before = limit - available;
            assert_eq!(ledger.snapshot().unwrap(), (before, limit, false), "{case}");

            let failure = build_collecting(header).err().expect("constructor must refuse");
            assert!(if burned_on_refusal {
                matches!(&failure, AppendFailure::Native(Error::Bounds))
            } else {
                matches!(&failure, AppendFailure::Refused {
                    gate: AppendGate::Census, import: Import::RegistryLookupInsertClear,
                    facet: AppendFacet::AttributeComparison,
                })
            }, "{case}: {failure:?}");
            assert_eq!(ledger.snapshot().unwrap(), (before + committed, limit, burned_on_refusal), "{case}");
            drop(ledger);
            assert_eq!(witness.budget().used_bytes(), retired_bytes, "{case}");
        }
    }

    #[test]
    fn seeded_append_constructor_tail_and_census_invocation_template_correspondence() {
        let source=include_str!("compact_publisher.rs");
        let body=source.split("macro_rules! compact_constructor_census").nth(1).unwrap()
            .split("macro_rules! compact_disk_tail").next().unwrap();
        let body=tokens(body);
        for (needle,n) in [("$header.original().plan()",2),("$header.admit_collection(",1),
            ("foropin&plan.prefill.operations",1),("[\"weight\",\"bias\"]",1),
            ("$header.manifest().schema.capacity()",1),("$header.manifest().config.capacity()",1),
            ("$backing_bytes:expr",1),("$writer_creation_bytes:expr",1),
            ("$mul(2,$backing_bytes)",1),("$mul(2,$writer_creation_bytes)",1),
            ("$($pre_walk)*",1),("$($pre_core)*",1),
            ("funded_reverse_quote($count,$max_id_bytes)",1)] {
            assert_eq!(body.matches(needle).count(),n,"{needle}");
        }
        let mut cursor=0;
        for needle in ["let$norm_scan=", "$($pre_core)*", "letfiles=",
            "$mul(2,$backing_bytes)", "$mul(2,$writer_creation_bytes)", "letscratch="] {
            cursor+=body[cursor..].find(needle).unwrap()+needle.len();
        }
        // append is macro-emitted now; its former spelling was not an item
        // boundary and included ordinary_collection_for_test in this slice.
        let ordinary=source.split("fn construct(").nth(1).unwrap()
            .split("pub(super) fn retained(").next().unwrap();
        assert_eq!(ordinary.matches("compact_constructor_census!(header,rows,outputs,Self,add,mul,compact_norm_error,").count(),1);
        assert_eq!(tokens(ordinary).matches("[],[],pllm_core::public_file::backing_bytes()?,pllm_core::public_file::writer_creation_bytes()?);").count(),1);
        assert_eq!(ordinary.matches("compact_build_body!(original,directory,root,norm_scan,norm_bytes,names)").count(),1);
        assert_eq!(ordinary.matches("compact_disk_tail!(owner,disk_bytes,compact_norm_error,String::from(\"compact publisher capacity overflow\"))").count(),1);
        let fixture=source.split("pub(in crate::replicated_decoder) fn ordinary_collection_for_test(")
            .nth(1).unwrap().split("// Same wire Manifest fields/order").next().unwrap();
        let fixture_call=r#"compact_constructor_census!(header,rows,outputs,CompactPublisher,add,mul,native,
            (count,names,width,records,max_id_bytes,norm_scan,norm_bytes,manifest_bytes,
             collection_bytes,visits,initial_collection_bytes,initial_visits),
            ("compact census work overflow","empty compact source shape","compact width overflow",
             "compact visits overflow","compact initial visits overflow"),[],[],
            pllm_core::public_file::backing_bytes()?,
            pllm_core::public_file::writer_creation_bytes()?);"#;
        assert_eq!(fixture.matches("compact_constructor_census!(").count(),1);
        assert_eq!(tokens(fixture).matches(&tokens(fixture_call)).count(),1);
        let tail=r#"macro_rules! compact_disk_tail {
            ($owner:ident,$disk_bytes:ident,$map:ident,$overflow:expr) => {
                let $disk_bytes = checked_disk_demand(&$owner.payload().map_err($map)?.shapes)
                    .ok_or_else(|| $overflow)?;
            };
        }"#;
        assert_eq!(tokens(source).matches(&tokens(tail)).count(),1);
        let seeded=source.split("fn build_collecting(").nth(1).unwrap().split("impl CompactPublisher").next().unwrap();
        assert_eq!(seeded.matches("compact_constructor_census!(header,rows,outputs,CompactPublisher,bounded_add,seeded_mul,seeded_native,").count(),1);
        let call=r#"compact_constructor_census!(header,rows,outputs,CompactPublisher,bounded_add,seeded_mul,seeded_native,
            (count,names,width,records,max_id_bytes,norm_scan,norm_bytes,manifest_bytes,
             collection_bytes,visits,initial_collection_bytes,initial_visits),
            (Error::Bounds,Error::Binding,Error::Bounds,Error::Bounds,Error::Bounds),[
                let extra=append_quote::seeded_census_envelope(count)?;
                header.admit_collection(0,0,extra.work)?;
                append_external(AppendGate::Census,AppendImport::RegistryLookupInsertClear,
                    AppendFacet::AttributeComparison)?;
            ],[
                // Typed substitution does not qualify evaluation, parent arithmetic,
                // or lifecycle, or authorize crossing the existing refusal.
                append_external(AppendGate::Build,AppendImport::TypedWriterCreationBody,
                    AppendFacet::CoreBackingStringError)?;
            ],match pllm_core::public_file::BACKING_BYTES {
                Ok(bytes)=>bytes,
                Err(_)=>return Err(AppendFailure::Native(Error::Bounds)),
            },match pllm_core::public_file::WRITER_CREATION_BYTES {
                Ok(bytes)=>bytes,
                Err(_)=>return Err(AppendFailure::Native(Error::Bounds)),
            });"#;
        assert_eq!(tokens(seeded).matches(&tokens(call)).count(),1);
        let mut cursor=0;
        for needle in ["seeded_census_envelope(","header.admit_collection(","AppendFacet::AttributeComparison",
            "AppendFacet::CoreBackingStringError","match pllm_core::public_file::BACKING_BYTES",
            "match pllm_core::public_file::WRITER_CREATION_BYTES","seeded_build_envelope(","AppendFacet::ShapesKnownMapStringError",
            "AppendFacet::CollectionPartialDrop","header.admit_collection(","clone_collection_budget(",
            "seeded_build_factory(","header.collect(","compact_disk_tail!","append_disk_backing(disk_bytes)"] {
            cursor+=seeded[cursor..].find(needle).unwrap()+needle.len();
        }
        assert!(!seeded.contains("CompactPublisher::new"));
        assert!(!seeded.contains("SourceHeaderEntry::begin"));
    }
}

#[cfg(test)]
mod bounded_source_tests {
    use super::*;
    use std::any::TypeId;
    type Expected = (BoundedRowKey, usize, usize, usize, usize);

    fn fallible<A, T>() -> usize {
        2 * size_of::<A>() + 2 * size_of::<Result<T, Error>>()
            + size_of::<ControlFlow<Result<Infallible, Error>, T>>()
            + size_of::<Result<Infallible, Error>>()
    }
    fn plain<A, T>() -> usize { 2 * size_of::<A>() + 2 * size_of::<T>() }
    fn named<F, A, T>(item: &F) -> usize { plain::<A, T>() + 4 * size_of_val(item) }
    fn mapped<F, E, T>(_: &F) -> usize { plain::<(Result<T, E>, F), R<T>>() }
    fn independent_work(expected: &[Expected]) -> u128 {
        expected.iter().map(|&(_, k, v, n, b)| {
            let (k, v, b, n) = (k as u128, v as u128, b as u128, n as u128);
            n * (k + v + 2 * b * (k + v + 1))
        }).sum()
    }
    fn independent_inline(expected: &[Expected]) -> u128 {
        expected.iter().map(|e| e.4 as u128).sum()
    }
    fn matches(rows: &[BoundedRow], expected: &[Expected]) -> bool {
        rows.len() == expected.len() && rows.iter().zip(expected).all(|(r, e)|
            (r.key, r.calls, r.controls, r.repetitions, r.bytes) == *e)
    }
    fn assert_complete<const N: usize>(rows: [BoundedRow; N], expected: &[Expected]) {
        assert!(matches(&rows, expected), "actual {rows:?}; expected {expected:?}");
        let actual = reduce_bounded_rows(rows).unwrap();
        assert_eq!(actual.work as u128, independent_work(expected));
        assert_eq!(actual.inline_bytes as u128, independent_inline(expected));
        for i in 0..N {
            let mut missing = rows.to_vec(); missing.remove(i);
            assert!(!matches(&missing, expected), "missing {i}");
            let mut duplicate = rows.to_vec(); duplicate.insert(i, rows[i]);
            assert!(!matches(&duplicate, expected), "duplicate {i}");
            let mut wrong = rows;
            wrong[i].key = if rows[i].key == BoundedRowKey::Factory {
                BoundedRowKey::ApplyWaiting
            } else { BoundedRowKey::Factory };
            assert!(!matches(&wrong, expected), "wrong payer/endpoint {i}");
            wrong = rows; wrong[i].bytes += 1;
            assert!(!matches(&wrong, expected), "wrong cells {i}");
            wrong = rows; wrong[i].repetitions += 1;
            assert!(!matches(&wrong, expected), "wrong occurrence {i}");
        }
    }
    fn normalized(source: &str) -> String {
        source.chars().filter(|c| !c.is_whitespace()).collect()
    }

    // Handwritten independently of both the production requirement roster and
    // its partitions. In particular PublicCancelRetirement is an actual apply
    // obligation, not something inferred from today's first refusal.
    const EXPECTED_IMPORTS: [Import; 21] = [
        Import::PredecessorQueryAndDebit, Import::IngressPhase, Import::IngressAdmission,
        Import::CollectorAttemptDrop, Import::IngressCallableAbi, Import::OriginalPrepay,
        Import::ChargeResizePeak, Import::ScannerPremises, Import::TypedWriterCreationBody,
        Import::TypedWriterFinishBody, Import::ActualDirectoryBody,
        Import::PendingRemainingRetirement, Import::LastDirectoryArc,
        Import::VecZeroAllocator, Import::CloneStringAllocator, Import::NormConstructFinishRetire,
        Import::RegistryLookupInsertClear, Import::SnapshotVecGrowthDrop,
        Import::CollectionAndManifestDrop, Import::ResidentCapacity, Import::PublicCancelRetirement,
    ];
    const EXPECTED_PREFIX: [Import; 6] = [Import::PredecessorQueryAndDebit, Import::IngressPhase,
        Import::CollectorAttemptDrop, Import::IngressCallableAbi, Import::OriginalPrepay, Import::ChargeResizePeak];
    const EXPECTED_APPLY: [Import; 15] = [Import::IngressAdmission, Import::ScannerPremises,
        Import::TypedWriterCreationBody, Import::TypedWriterFinishBody, Import::ActualDirectoryBody,
        Import::PendingRemainingRetirement, Import::LastDirectoryArc, Import::VecZeroAllocator,
        Import::CloneStringAllocator, Import::NormConstructFinishRetire, Import::RegistryLookupInsertClear,
        Import::SnapshotVecGrowthDrop, Import::CollectionAndManifestDrop,
        Import::ResidentCapacity, Import::PublicCancelRetirement];
    fn exact_partition(roster: &[Import], prefix: &[usize], apply: &[usize]) -> bool {
        let prefix: Option<Vec<_>> = prefix.iter().map(|&i| roster.get(i).copied()).collect();
        let apply: Option<Vec<_>> = apply.iter().map(|&i| roster.get(i).copied()).collect();
        roster == EXPECTED_IMPORTS && prefix.as_deref() == Some(EXPECTED_PREFIX.as_slice())
            && apply.as_deref() == Some(EXPECTED_APPLY.as_slice())
            && EXPECTED_IMPORTS.into_iter().all(|id|
                prefix.as_ref().unwrap().iter().chain(apply.as_ref().unwrap()).filter(|&&x| x == id).count() == 1)
    }

    #[test]
    fn bounded_fixed_join_preserves_each_of_twenty_one_missing_requirements() {
        assert!(exact_partition(&BOUNDED_REQUIREMENTS, &PREFIX_REQUIREMENTS, &APPLY_REQUIREMENTS));
        let mut removed = APPLY_REQUIREMENTS.to_vec(); removed.retain(|&i| i != 20);
        assert!(!exact_partition(&BOUNDED_REQUIREMENTS, &PREFIX_REQUIREMENTS, &removed));
        let mut duplicate = APPLY_REQUIREMENTS.to_vec(); duplicate.push(20);
        assert!(!exact_partition(&BOUNDED_REQUIREMENTS, &PREFIX_REQUIREMENTS, &duplicate));
        let mut substituted = APPLY_REQUIREMENTS; substituted[14] = 19;
        assert!(!exact_partition(&BOUNDED_REQUIREMENTS, &PREFIX_REQUIREMENTS, &substituted));
        let mut identities = BOUNDED_REQUIREMENTS; identities[20] = Import::PendingRemainingRetirement;
        assert!(!exact_partition(&identities, &PREFIX_REQUIREMENTS, &APPLY_REQUIREMENTS));
        let mut wrong_payer = PREFIX_REQUIREMENTS; wrong_payer[5] = 20;
        assert!(!exact_partition(&BOUNDED_REQUIREMENTS, &wrong_payer, &APPLY_REQUIREMENTS));

        let owner = bounded_test_collector();
        let (key, bytes) = bounded_test_frame(owner.payload().unwrap());
        let state = owner.payload().unwrap();
        let d = capture_append_dimensions(state, owner.manifest(), &key, &bytes).unwrap();
        // Local fixture is independently known to reach the final join, not an
        // earlier malformed-shape refusal. This is NOT a prepaid phase trace.
        assert!(query_append_admission(state, owner.manifest(), d, &key, 0, &bytes,
            &BoundedContracts::synthetic_arithmetic_only()).is_ok());
        for (index, id) in EXPECTED_IMPORTS.into_iter().enumerate() {
            let mut contracts = BoundedContracts::synthetic_arithmetic_only();
            contracts.entries[index] = Contract::Unresolved;
            let (capture, query, apply) = bounded_callbacks(&key, 0, &bytes, &contracts);
            if EXPECTED_PREFIX.contains(&id) {
                assert_eq!(contracts.prefix_requirements(), Err(AppendQuoteError::Unresolved(id)));
                assert!(contracts.apply_requirements().is_ok());
                assert_eq!(bounded_capture_envelope(&capture, &query, &apply, &contracts),
                    Err(AppendQuoteError::Unresolved(id)));
            } else {
                assert!(contracts.prefix_requirements().is_ok());
                assert_eq!(contracts.apply_requirements(), Err(AppendQuoteError::Unresolved(id)));
                assert!(bounded_capture_envelope(&capture, &query, &apply, &contracts).is_ok());
                assert_eq!(bounded_query_envelope(&query, &apply, d, &contracts),
                    Err(AppendQuoteError::Unresolved(id)));
            }
            // Consume the real capture/query Fs. Exact Import was checked above
            // before the intentionally fixed outward typed Error mapping.
            assert_eq!(capture(state, owner.manifest()).unwrap(), d);
            assert_eq!(query(state, owner.manifest(), d), Err(Error::Bounds));
            drop(apply);
        }
        let production = BoundedContracts::unresolved();
        let (c, q, a) = bounded_callbacks(&key, 0, &bytes, &production);
        assert_eq!(bounded_capture_envelope(&c, &q, &a, &production),
            Err(AppendQuoteError::Unresolved(Import::PredecessorQueryAndDebit)));
        assert_eq!(bounded_query_envelope(&q, &a, d, &production),
            Err(AppendQuoteError::Unresolved(Import::IngressAdmission)));
        assert_eq!(q(state, owner.manifest(), d), Err(Error::Bounds));
        drop((c, a));
        let mut contracts = BoundedContracts::synthetic_arithmetic_only();
        contracts.entries[0] = Contract::Synthetic {
            original: 0, work: u64::MAX, backing: 1, escaped_capacity: 1,
        };
        assert_eq!(contracts.prefix_requirements(), Err(AppendQuoteError::Bounds));
        let contracts = BoundedContracts::synthetic_arithmetic_only();
        assert_eq!(contracts.prefix_requirements().unwrap().control_bytes, 12);
        assert_eq!(contracts.prefix_requirements().unwrap().collection_bytes, 0);
    }

    #[test]
    fn bounded_query_pass_oracle_prices_25_byte_rank2_embedding_and_refusals() {
        let owner = bounded_test_collector();
        const KEY: &str = "model.embed_tokens.weight";
        let bytes = [0; 4];
        let mut d = capture_append_dimensions(owner.payload().unwrap(), owner.manifest(), KEY, &bytes).unwrap();
        // Arithmetic-only multiplicity fixture. Never used as owner authority.
        (d.shapes, d.requests, d.gamma_keys, d.tensors, d.norms) = (2, 3, 4, 5, 6);
        // First Qwen2.5 embedding is [151_936, 896]; query prices only its
        // 25 name bytes and 2 dimension items, not element count or payload.
        assert_eq!(KEY.len(), 25);
        (d.owned_key_bytes, d.owned_rank) = (25, 2);
        let rows = bounded_query_rows(d).unwrap();
        use BoundedRowKey::*;
        let expected = [
            (ShapeDriver, 2, 1, 1, plain::<(&Vec<(String, Vec<usize>)>, std::slice::Iter<'_, (String, Vec<usize>)>), std::slice::Iter<'_, (String, Vec<usize>)>>()),
            (ShapeAdvance, 1, 1, 3, plain::<&mut std::slice::Iter<'_, (String, Vec<usize>)>, Option<&(String, Vec<usize>)>>()),
            (ShapeItem, 5, 3, 2, fallible::<(&String, &Vec<usize>), usize>()),
            (RequestDriver, 2, 1, 1, plain::<(&BTreeMap<String, (usize, usize, usize)>, std::collections::btree_map::Keys<'_, String, (usize, usize, usize)>), std::collections::btree_map::Keys<'_, String, (usize, usize, usize)>>()),
            (RequestAdvance, 1, 1, 4, plain::<&mut std::collections::btree_map::Keys<'_, String, (usize, usize, usize)>, Option<&String>>()),
            (RequestItem, 2, 1, 3, fallible::<&String, usize>()),
            (GammaDriver, 2, 1, 1, plain::<(&std::collections::BTreeSet<String>, std::collections::btree_set::Iter<'_, String>), std::collections::btree_set::Iter<'_, String>>()),
            (GammaAdvance, 1, 1, 5, plain::<&mut std::collections::btree_set::Iter<'_, String>, Option<&String>>()),
            (GammaItem, 2, 1, 4, fallible::<&String, usize>()),
            (TensorDriver, 2, 1, 1, plain::<(&BTreeMap<String, SourceTensor>, std::collections::btree_map::Iter<'_, String, SourceTensor>), std::collections::btree_map::Iter<'_, String, SourceTensor>>()),
            (TensorAdvance, 1, 1, 6, plain::<&mut std::collections::btree_map::Iter<'_, String, SourceTensor>, Option<(&String, &SourceTensor)>>()),
            (TensorItem, 10, 8, 5, fallible::<(&String, &SourceTensor), usize>()),
            (NormValidationDriver, 2, 1, 1, plain::<(&crate::replicated_decoder::SourceNorms, std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>), std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>>()),
            (NormValidationAdvance, 1, 1, 7, plain::<&mut std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>, Option<(&String, &source_norms::BlockNorms)>>()),
            (NormValidationItem, 12, 2, 6, fallible::<(usize, (&String, &source_norms::BlockNorms)), usize>()),
            (NormPayloadDriver, 2, 1, 1, plain::<(&crate::replicated_decoder::SourceNorms, std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>), std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>>()),
            (NormPayloadAdvance, 1, 1, 7, plain::<&mut std::collections::btree_map::Iter<'_, String, source_norms::BlockNorms>, Option<(&String, &source_norms::BlockNorms)>>()),
            (NormPayloadItem, 6, 5, 6, fallible::<(&String, &source_norms::BlockNorms), usize>()),
            (RankAdvance, 1, 1, 3, plain::<&mut std::slice::Iter<'_, usize>, Option<&usize>>()),
            (RankItem, 2, 1, 2, fallible::<(usize, &usize), usize>()),
            (KeyComparison, 1, 1, 25, plain::<(&str, &str), bool>()),
            (PendingObservation, 1, 4, 1, fallible::<&source_norms::BlockScan, Option<source_norms::PendingBlockBacking>>()),
            (AdapterObservation, 1, 2, 1, fallible::<&crate::replicated_decoder::norm_bounds::MatrixScan, Option<pllm_core::integer_bounds::ColumnBacking>>()),
            (CoreObservation, 4, 2, 1, 2 * size_of::<&pllm_core::integer_bounds::MatrixScan>()
                + 2 * size_of::<Result<Option<pllm_core::integer_bounds::ColumnBacking>, pllm_core::integer_bounds::Error>>()
                + size_of::<ControlFlow<Result<Infallible, pllm_core::integer_bounds::Error>, Option<pllm_core::integer_bounds::ColumnBacking>>>()
                + size_of::<Result<Infallible, pllm_core::integer_bounds::Error>>()),
            (SelectedGeometry, 13, 14, 1, fallible::<(&Collection, &str, usize, &[u8], (usize, usize)), SelectedAppend>()),
            (BaselineFinish, 22, 7, 1, fallible::<(&Collection, &Manifest), PayloadBaselines>()),
            (AcquisitionPeaks, 26, 10, 1, fallible::<(&Collection, &Manifest, PayloadBaselines,
                SelectedAppend, usize), (usize, usize)>() + 4 * size_of_val(&append_acquisition_peaks)),
            (ApplyControl, 1, 0, 1, plain::<(QueryDimensions, SelectedAppend), Q<BoundedEnvelope>>()),
            (ApplyRecipeMap, 1, 0, 1, mapped::<_, AppendQuoteError, BoundedEnvelope>(&bounded_quote_error)),
            (ApplyRecipeMapper, 1, 1, 1, named::<_, (AppendQuoteError,), Error>(&bounded_quote_error)),
            (ApplyRecipeTry, 1, 1, 1, plain::<R<BoundedEnvelope>, Flow<BoundedEnvelope>>()),
            (ApplyRecipeResidual, 1, 1, 1, plain::<(Residual,), R<AppendAdmission>>()),
        ];
        assert_complete(rows, &expected);
        let contracts = BoundedContracts::synthetic_arithmetic_only();
        let (_, q, a) = bounded_callbacks(KEY, 0, &bytes, &contracts);
        let expected_waiting = [
            (QueryInvoke, 1, 1, 1, fallible::<(&Collection, &Manifest, QueryDimensions), AppendAdmission>()
                + 4 * size_of_val(&q)),
            (ApplyWaiting, 1, 1, 1, fallible::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), ()>()
                + 4 * size_of_val(&a)),
        ];
        let joined = bounded_query_envelope(&q, &a, d, &contracts).unwrap();
        assert_eq!(joined.work as u128, independent_work(&expected) + independent_work(&expected_waiting) + 15);
        assert_eq!(joined.inline_bytes as u128, independent_inline(&expected) + independent_inline(&expected_waiting) + 15);

        // Same arithmetic geometry through the seeded envelope, without
        // invoking C/U/A or satisfying any of the external imports.
        let (_, q, a) = seeded_callbacks(KEY, 0, &bytes);
        fn seeded_slots<A, T>() -> usize {
            2 * size_of::<A>() + 2 * size_of::<Result<T, AppendFailure>>()
                + size_of::<ControlFlow<Result<Infallible, AppendFailure>, T>>()
                + size_of::<Result<Infallible, AppendFailure>>()
        }
        type Qualifier = (AppendGate, Import, AppendFacet);
        let seeded_waiting = [
            (QueryInvoke, 1, 1, 1, seeded_slots::<(&Collection, &Manifest, QueryDimensions), SeededAdmission>()
                + 4 * size_of_val(&q)),
            (ApplyWaiting, 1, 1, 1, fallible::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), ()>()
                + 4 * size_of_val(&a)),
            (RegistryQualifier, 3, 2, 1, seeded_slots::<Qualifier, ()>()),
            (ObservationQualifier, 3, 2, 1, seeded_slots::<Qualifier, ()>()),
            (SeededSelectionTry, 3, 3, 1, seeded_slots::<(Error, Residual), SelectedAppend>()),
            (SeededBaselineTry, 3, 3, 1, seeded_slots::<(Error, Residual), PayloadBaselines>()),
            (ApplyControl, 18, 18, 1, seeded_slots::<Qualifier, ()>()),
            (AcquisitionPeaks, 31, 19, 1, fallible::<(usize, usize, u64), ()>()),
        ];
        let seeded = seeded_query_envelope(&q, &a, d).unwrap();
        assert_eq!(seeded.work as u128, independent_work(&expected) + independent_work(&seeded_waiting));
        assert_eq!(seeded.inline_bytes as u128, independent_inline(&expected) + independent_inline(&seeded_waiting));
        let mut mutated = rows;
        mutated[1].repetitions -= 1; // Missing terminal None.
        assert!(!matches(&mutated, &expected));
        mutated = rows; mutated[13].repetitions *= 2; // Duplicated norm pass.
        assert!(!matches(&mutated, &expected));
        mutated = rows; mutated[24].bytes = size_of::<(&Collection, &str)>();
        assert!(!matches(&mutated, &expected)); // Wrong padded argument tuple.
        mutated = rows; mutated[27].key = ApplyWaiting;
        assert!(!matches(&mutated, &expected)); // Wrong branch/callable endpoint.
        assert!(!matches(&rows[..31], &expected));
        let mut doubled = rows.to_vec(); doubled.push(rows[0]);
        assert!(!matches(&doubled, &expected));
        let mut overflow = rows; overflow[0].repetitions = usize::MAX;
        assert_eq!(reduce_bounded_rows(overflow), Err(AppendQuoteError::Bounds));
        for (name_len, rank) in [(24, 2), (26, 2), (MAX_PROGRAM_BYTES + 1, 2),
            (25, MAX_PROGRAM_BYTES / size_of::<usize>() + 1), (25, usize::MAX)]
        {
            let refused = QueryDimensions { owned_key_bytes: name_len, owned_rank: rank, ..d };
            let mut expected_refusal = expected;
            for (key, _, _, repetitions, _) in &mut expected_refusal {
                if matches!(*key, RankAdvance | RankItem | KeyComparison) { *repetitions = 0; }
            }
            assert_complete(bounded_query_rows(refused).unwrap(), &expected_refusal);
            let refusal = reduce_bounded_rows(bounded_query_rows(refused).unwrap()).unwrap();
            assert_eq!(refusal.work as u128, independent_work(&expected_refusal));
            assert_eq!(refusal.inline_bytes as u128, independent_inline(&expected_refusal));
        }
        assert_eq!(bounded_query_rows(QueryDimensions { shapes: usize::MAX, ..d }),
            Err(AppendQuoteError::Bounds));
    }

    #[test]
    fn bounded_same_real_factory_abi_and_poison_fnonce_domains() {
        let owner = bounded_test_collector();
        let (key, bytes) = bounded_test_frame(owner.payload().unwrap());
        let contracts = BoundedContracts::synthetic_arithmetic_only();
        let (c, q, a) = bounded_callbacks(&key, 0, &bytes, &contracts);
        let c_row = bounded_abi::<_, (&Collection, &Manifest), QueryDimensions>(&c, BoundedRowKey::CaptureInvoke).unwrap();
        assert_eq!(c_row.bytes, fallible::<(&Collection, &Manifest), QueryDimensions>() + 4 * size_of_val(&c));
        let q_row = bounded_abi::<_, (&Collection, &Manifest, QueryDimensions), AppendAdmission>(&q, BoundedRowKey::QueryInvoke).unwrap();
        assert_eq!(q_row.bytes, fallible::<(&Collection, &Manifest, QueryDimensions), AppendAdmission>() + 4 * size_of_val(&q));
        let a_row = bounded_abi::<_, (&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), ()>(&a, BoundedRowKey::ApplyWaiting).unwrap();
        assert_eq!(a_row.bytes, fallible::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), ()>() + 4 * size_of_val(&a));
        assert!(bounded_capture_envelope(&c, &q, &a, &contracts).unwrap().inline_bytes > a_row.bytes);
        let d = c(owner.payload().unwrap(), owner.manifest()).unwrap();
        bounded_query_envelope(&q, &a, d, &contracts).unwrap();
        q(owner.payload().unwrap(), owner.manifest(), d).unwrap();
        drop(a);
        // Each move-only Box is consumed; these Fs implement FnOnce, not FnMut
        // or Fn. Same HRTB domains, no weakened lifetime tied to owner loans.
        let token = Box::new(1);
        let c = move |_: &Collection, _: &Manifest| { drop(token); Err(Error::Binding) };
        let token = Box::new(2);
        let q = move |_: &Collection, _: &Manifest, _: QueryDimensions| { drop(token); Err(Error::Binding) };
        let token = Box::new(3);
        let a = move |_: &mut Collection, _: SourceRecords<'_>, _: &OriginalSourcePlan| { drop(token); Err(Error::Binding) };
        bounded_capture_envelope(&c, &q, &a, &contracts).unwrap();
        assert!(matches!(c(owner.payload().unwrap(), owner.manifest()), Err(Error::Binding)));
    }

    #[test]
    fn bounded_complete_capture_oracle_factory_tuple_recipe_and_all_nine_rows() {
        let owner = bounded_test_collector();
        let (key, bytes) = bounded_test_frame(owner.payload().unwrap());
        let contracts = BoundedContracts::synthetic_arithmetic_only();
        let (c, q, a) = bounded_callbacks(&key, 0, &bytes, &contracts);
        fn factory_cells<C, U, A>(_: &C, _: &U, _: &A) -> usize {
            // Actual Fs, but no produced fee/component and no sum-of-captures
            // reconstruction of the padded factory's returned tuple.
            2 * size_of::<(&str, usize, &[u8], &BoundedContracts)>()
                + 2 * size_of::<(C, U, A)>()
        }
        use BoundedRowKey::*;
        let expected = [
            (Factory, 1, 1, 1, factory_cells(&c, &q, &a)),
            (CaptureInvoke, 1, 1, 1, fallible::<(&Collection, &Manifest), QueryDimensions>() + 4 * size_of_val(&c)),
            (QueryInvoke, 1, 1, 1, fallible::<(&Collection, &Manifest, QueryDimensions), AppendAdmission>() + 4 * size_of_val(&q)),
            (ApplyWaiting, 1, 1, 1, fallible::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), ()>() + 4 * size_of_val(&a)),
            (Dimensions, 1, 23, 1, fallible::<(&Collection, &Manifest, &str, &[u8]), QueryDimensions>()),
            (Preflight, 19, 10, 1, fallible::<QueryDimensions, ()>()),
            (CaptureSelectedLookup, 4, 4, 1, fallible::<(&Vec<(String, Vec<usize>)>, &[(String, Vec<usize>)], usize,
                Option<&(String, Vec<usize>)>, Error), &(String, Vec<usize>)>()),
            (CaptureSelectedLengths, 2, 3, 1, plain::<(&String, &Vec<usize>), (usize, usize)>()),
            (CaptureRecipe, 49, 56, 1,
                fallible::<([BoundedRow; 32], BoundedContribution, BoundedEnvelope, (usize, usize, usize)), BoundedEnvelope>()),
        ];
        assert_complete(bounded_capture_rows(&c, &q, &a).unwrap(), &expected);
        let envelope = bounded_capture_envelope(&c, &q, &a, &contracts).unwrap();
        // Six distinct test-only prefix imports: work=1, two control bytes each.
        assert_eq!(envelope.work as u128, independent_work(&expected) + 6);
        assert_eq!(envelope.inline_bytes as u128, independent_inline(&expected) + 12);
        let d = c(owner.payload().unwrap(), owner.manifest()).unwrap();
        assert!(q(owner.payload().unwrap(), owner.manifest(), d).is_ok());
        drop(a);
    }

    fn expected_apply(s: SelectedAppend, d: QueryDimensions) -> [Expected; 31] {
        use BoundedRowKey::*;
        use pllm_core::exact_buffer::ExactBuffer;
        let g = if s.first && s.gamma { s.elements } else { 0 };
        let keys = if s.last { if s.norm.is_some() { 2 } else { 1 } } else { 0 };
        let key_bytes = keys * s.key_bytes;
        let shape = if s.last { s.rank } else { 0 };
        let growth = s.last && d.snapshots == d.snapshot_capacity;
        [
            (GammaInitializeAdvance, 1, 1, if s.first && s.gamma { s.elements + 1 } else { 0 },
                plain::<&mut std::ops::Range<usize>, Option<usize>>()),
            (GammaInitialize, 1, 0, g,
                named::<_, (&mut ExactBuffer<i64>, i64), Result<(), i64>>(&ExactBuffer::<i64>::push)),
            (GammaMap, 1, 0, g, mapped::<_, i64, ()>(&exact_i64_push_error)),
            (GammaMapper, 1, 1, usize::from(g != 0), named::<_, (i64,), Error>(&exact_i64_push_error)),
            (GammaTry, 1, 1, g, plain::<R<()>, Flow<()>>()),
            (GammaResidual, 1, 1, usize::from(g != 0), plain::<(Residual,), R<Vec<i64>>>()),
            (KeyCopyAdvance, 1, 1, keys * (s.key_bytes + 1),
                plain::<&mut std::slice::Iter<'_, u8>, Option<&u8>>()),
            (KeyCopy, 1, 0, key_bytes,
                named::<_, (&mut ExactBuffer<u8>, u8), Result<(), u8>>(&ExactBuffer::<u8>::push)),
            (KeyMap, 1, 0, key_bytes, mapped::<_, u8, ()>(&exact_u8_push_error)),
            (KeyMapper, 1, 1, usize::from(key_bytes != 0), named::<_, (u8,), Error>(&exact_u8_push_error)),
            (KeyTry, 1, 1, key_bytes, plain::<R<()>, Flow<()>>()),
            (KeyResidual, 1, 1, usize::from(key_bytes != 0), plain::<(Residual,), R<String>>()),
            (Utf8Validation, 1, 0, keys,
                named::<_, Vec<u8>, Result<String, std::string::FromUtf8Error>>(&String::from_utf8)),
            (Utf8Map, 1, 0, keys, mapped::<_, std::string::FromUtf8Error, String>(&exact_utf8_error)),
            (Utf8Mapper, 1, 1, usize::from(keys != 0),
                named::<_, (std::string::FromUtf8Error,), Error>(&exact_utf8_error)),
            (Utf8Dispose, 1, 1, usize::from(keys != 0),
                named::<_, (std::string::FromUtf8Error,), ()>(&std::mem::drop::<std::string::FromUtf8Error>)),
            (Utf8Return, 0, 1, keys, plain::<R<String>, R<String>>()),
            (Utf8Try, 1, 1, keys, plain::<R<String>, Flow<String>>()),
            (Utf8Residual, 1, 1, usize::from(keys != 0), plain::<(Residual,), R<()>>()),
            (ShapeCopyAdvance, 1, 1, if s.last { s.rank + 1 } else { 0 },
                plain::<&mut std::slice::Iter<'_, usize>, Option<&usize>>()),
            (ShapeCopy, 1, 0, shape,
                named::<_, (&mut ExactBuffer<usize>, usize), Result<(), usize>>(&ExactBuffer::<usize>::push)),
            (ShapeMap, 1, 0, shape, mapped::<_, usize, ()>(&exact_usize_push_error)),
            (ShapeMapper, 1, 1, usize::from(shape != 0), named::<_, (usize,), Error>(&exact_usize_push_error)),
            (ShapeTry, 1, 1, shape, plain::<R<()>, Flow<()>>()),
            (ShapeResidual, 1, 1, usize::from(shape != 0), plain::<(Residual,), R<Vec<usize>>>()),
            (SnapshotAdvance, 1, 1, if growth { d.snapshots + 1 } else { 0 },
                plain::<&mut std::vec::Drain<'_, Snapshot>, Option<Snapshot>>()),
            (SnapshotMove, 3, 1, if growth { d.snapshots } else { 0 }, plain::<(&mut Vec<Snapshot>, Snapshot), ()>()),
            (RankAdvance, 1, 1, s.rank + 1, plain::<&mut std::slice::Iter<'_, usize>, Option<&usize>>()),
            (RankItem, 2, 1, s.rank, fallible::<(usize, &usize), usize>()),
            (KeyComparison, 1, 1, s.key_bytes, plain::<(&str, &str), bool>()),
            (ApplyControl, 42, 20, 1, fallible::<(&mut Collection, SourceRecords<'_>, &OriginalSourcePlan, (usize, usize)), ()>()),
        ]
    }

    #[test]
    fn bounded_complete_apply_oracle_raw_maps_helpers_and_qualified_leaf_once() {
        use pllm_core::exact_buffer::ExactBuffer;
        let owner = bounded_test_collector();
        let (key, bytes) = bounded_test_frame(owner.payload().unwrap());
        let actual = capture_append_dimensions(owner.payload().unwrap(), owner.manifest(), &key, &bytes).unwrap();
        let expected_headers = [
            size_of::<ExactBuffer<i64>>(), size_of::<ExactBuffer<u8>>(), size_of::<ExactBuffer<usize>>(),
            size_of::<ExactBuffer<Snapshot>>(), size_of::<Box<[i64]>>(), size_of::<Box<[u8]>>(),
            size_of::<Box<[usize]>>(), size_of::<Vec<i64>>(), size_of::<Vec<u8>>(), size_of::<Vec<usize>>(),
            size_of::<Vec<Snapshot>>(), size_of::<String>(), size_of::<std::string::FromUtf8Error>(),
            size_of::<std::ops::Range<usize>>(), size_of::<std::slice::Iter<'_, u8>>(),
            size_of::<std::slice::Iter<'_, usize>>(), size_of::<std::vec::Drain<'_, Snapshot>>(),
            size_of::<PublicFile>(), size_of::<PublicFile>(), size_of::<SourceTensor>(),
        ];
        assert_eq!(bounded_helper_headers(), expected_headers);
        let expected_header_row = [(BoundedRowKey::AcquisitionHeaders, 0, 0, 1,
            2 * expected_headers.into_iter().sum::<usize>())];
        assert_complete([bounded_header_row().unwrap()], &expected_header_row);
        for gamma in [false, true] {
            for norm in [false, true] {
                for growth in [false, true] {
                    for (first, last, offset, frame_bytes) in [
                        (true, false, 0, 4), (false, false, 1, 4),
                        (false, true, 7, 4), (true, true, 0, 32),
                    ] {
                        // Arithmetic-only branch geometry; NOT fabricated owner
                        // observations and not used to authorize a real phase.
                        let mut d = actual;
                        (d.snapshots, d.snapshot_capacity, d.offset, d.frame_bytes) =
                            (2, if growth { 2 } else { 5 }, offset, frame_bytes);
                        let s = SelectedAppend { elements: 8, columns: Some(2), rank: 2, key_bytes: 5,
                            first, last, gamma, norm: if norm { Some((4, 2, 1)) } else { None } };
                        let expected = expected_apply(s, d);
                        assert_complete(bounded_apply_rows(d, s).unwrap(), &expected);
                        // Qualified lower-owner tuple is opaque to this upper
                        // oracle. Same exact eight inputs, multiplicity ONE;
                        // no copied moving lower formula or retirement tariff.
                        let leaf = super::super::super::compact_publisher_scan::quote::bounded_local_envelope(
                            8, Some(2), gamma, offset, frame_bytes, s.norm, first, last).unwrap();
                        let joined = bounded_apply_local(d, s).unwrap();
                        assert_eq!(joined.work as u128,
                            independent_work(&expected) + independent_work(&expected_header_row) + leaf.0 as u128);
                        assert_eq!(joined.inline_bytes as u128,
                            independent_inline(&expected) + independent_inline(&expected_header_row) + leaf.1 as u128);
                    }
                }
            }
        }
        let source = include_str!("compact_publisher_append_quote.rs");
        let body = source.split("pub(super) fn bounded_apply_local(").nth(1).unwrap()
            .split("impl Dependencies").next().unwrap();
        assert_eq!(body.matches("quote::bounded_local_envelope(").count(), 1);
        assert!(!body.contains("exact_work_envelope(")); // no second norm join
        assert!(!body.contains("remaining_retirement(")); // external identity stays required
    }

    #[test]
    fn bounded_actual_item_nominal_types_reject_same_layout_and_missing_owner_cells() {
        // Infer nominal types from the actual named item's FnOnce implementation.
        // No invocation, pointer coercion, copied closure or reconstructed F.
        fn five<F, A: 'static, B: 'static, C: 'static, D: 'static, E: 'static, T: 'static>(_: F)
            -> (TypeId, TypeId)
        where F: FnOnce(A, B, C, D, E) -> T {
            (TypeId::of::<(A, B, C, D, E)>(), TypeId::of::<T>())
        }
        fn two<F, A: 'static, B: 'static, T: 'static>(_: F) -> (TypeId, TypeId)
        where F: FnOnce(A, B) -> T { (TypeId::of::<(A, B)>(), TypeId::of::<T>()) }
        fn one<F, A: 'static, T: 'static>(_: F) -> (TypeId, TypeId)
        where F: FnOnce(A) -> T { (TypeId::of::<A>(), TypeId::of::<T>()) }
        let peaks = five(append_acquisition_peaks);
        assert_eq!(peaks, (TypeId::of::<(&'static Collection, &'static Manifest, PayloadBaselines, SelectedAppend, usize)>(),
            TypeId::of::<R<(usize, usize)>>()));
        assert_ne!(peaks.0, TypeId::of::<(&'static Manifest, PayloadBaselines, SelectedAppend, usize)>());
        assert_ne!(peaks.0, TypeId::of::<(&'static Collection, PayloadBaselines, SelectedAppend, usize)>());
        // Both owner borrows have pointer width; swapping their domains is NOT
        // expected to change byte prices. Nominal signature evidence rejects it.
        assert_ne!(peaks.0, TypeId::of::<(&'static Manifest, &'static Collection, PayloadBaselines, SelectedAppend, usize)>());
        use pllm_core::exact_buffer::ExactBuffer;
        assert_eq!(two(ExactBuffer::<i64>::push),
            (TypeId::of::<(&'static mut ExactBuffer<i64>, i64)>(), TypeId::of::<Result<(), i64>>()));
        assert_eq!(two(ExactBuffer::<u8>::push),
            (TypeId::of::<(&'static mut ExactBuffer<u8>, u8)>(), TypeId::of::<Result<(), u8>>()));
        assert_eq!(two(ExactBuffer::<usize>::push),
            (TypeId::of::<(&'static mut ExactBuffer<usize>, usize)>(), TypeId::of::<Result<(), usize>>()));
        assert_ne!(two(ExactBuffer::<i64>::push).1, TypeId::of::<Result<(), u64>>());
        assert_ne!(two(ExactBuffer::<usize>::push).1, TypeId::of::<R<()>>());
        assert_eq!(one(exact_i64_push_error), (TypeId::of::<i64>(), TypeId::of::<Error>()));
        assert_eq!(one(exact_u8_push_error), (TypeId::of::<u8>(), TypeId::of::<Error>()));
        assert_eq!(one(exact_usize_push_error), (TypeId::of::<usize>(), TypeId::of::<Error>()));
        assert_eq!(one(String::from_utf8),
            (TypeId::of::<Vec<u8>>(), TypeId::of::<Result<String, std::string::FromUtf8Error>>()));
        assert_eq!(one(exact_utf8_error), (TypeId::of::<std::string::FromUtf8Error>(), TypeId::of::<Error>()));
        assert_eq!(one(std::mem::drop::<std::string::FromUtf8Error>),
            (TypeId::of::<std::string::FromUtf8Error>(), TypeId::of::<()>()));
        assert_eq!(one(bounded_quote_error), (TypeId::of::<AppendQuoteError>(), TypeId::of::<Error>()));
        assert_eq!(two(bounded_apply_local), (TypeId::of::<(QueryDimensions, SelectedAppend)>(),
            TypeId::of::<Q<BoundedEnvelope>>()));
        fn map_signature<E: 'static, T: 'static, F: 'static>(_: F)
        where F: FnOnce(E) -> Error {
            let actual = two(Result::<T, E>::map_err::<Error, F>);
            assert_eq!(actual, (TypeId::of::<(Result<T, E>, F)>(), TypeId::of::<R<T>>()));
        }
        map_signature::<i64, (), _>(exact_i64_push_error);
        map_signature::<u8, (), _>(exact_u8_push_error);
        map_signature::<usize, (), _>(exact_usize_push_error);
        map_signature::<std::string::FromUtf8Error, String, _>(exact_utf8_error);
        map_signature::<AppendQuoteError, BoundedEnvelope, _>(bounded_quote_error);
        assert_eq!(one(exact_zeros).1, TypeId::of::<R<Vec<i64>>>());
        assert_eq!(one(exact_key).1, TypeId::of::<R<String>>());
        assert_ne!(one(exact_key).1, TypeId::of::<R<Vec<u8>>>());
        assert_eq!(one(exact_shape).1, TypeId::of::<R<Vec<usize>>>());
    }

    #[test]
    fn bounded_nominal_source_pins_bind_actual_items_to_descriptor_and_header_domains() {
        // Byte sums intentionally do not discriminate same-layout nominal types.
        // These independent source pins tie the item witnesses and the expected
        // rosters to the actual descriptor specialization and ownership sites.
        let quote = normalized(include_str!("compact_publisher_append_quote.rs")
            .split("#[cfg(test)]\nmod bounded_source_tests").next().unwrap());
        let compact = normalized(include_str!("compact_publisher.rs")
            .split("#[cfg(test)]\npub(in crate::replicated_decoder) fn bounded_test_collector").next().unwrap());
        for expected in [
            stringify!(bounded_row::<(&Collection, &Manifest, PayloadBaselines, SelectedAppend, usize),
                (usize, usize)>(BoundedRowKey::AcquisitionPeaks, 26, 10, 1)),
            stringify!(bounded_acquisition_row(&append_acquisition_peaks)),
            stringify!(bounded_plain_row::<(&str, usize, &[u8], &BoundedContracts), (C, U, A)>(
                BoundedRowKey::Factory, 1, 1, 1)),
            stringify!(bounded_abi::<C, (&Collection, &Manifest), QueryDimensions>(capture, BoundedRowKey::CaptureInvoke)),
            stringify!(bounded_abi::<U, (&Collection, &Manifest, QueryDimensions), AppendAdmission>(query, BoundedRowKey::QueryInvoke)),
            stringify!(bounded_abi::<A, (&mut Collection, SourceRecords<'_>, &OriginalSourcePlan), ()>(apply, BoundedRowKey::ApplyWaiting)),
            stringify!(bounded_item_row::<P, (&mut pllm_core::exact_buffer::ExactBuffer<T>, T), Result<(), T>>(
                push, keys[0], 1, 0, count)),
            stringify!(bounded_plain_row::<(Result<(), T>, F), R<()>>(keys[1], 1, 0, count)),
            stringify!(bounded_item_row::<F, (T,), Error>(mapper, keys[2], 1, 1, usize::from(count != 0))),
            stringify!(bounded_plain_row::<R<()>, Flow<()>>(keys[3], 1, 1, count)),
            stringify!(bounded_plain_row::<(Residual,), R<Out>>(keys[4], 1, 1, usize::from(count != 0))),
            stringify!(bounded_push_rows::<i64, Vec<i64>, _, _>(
                &pllm_core::exact_buffer::ExactBuffer::<i64>::push, &exact_i64_push_error,
                [GammaInitialize, GammaMap, GammaMapper, GammaTry, GammaResidual], gamma)),
            stringify!(bounded_push_rows::<u8, String, _, _>(
                &pllm_core::exact_buffer::ExactBuffer::<u8>::push, &exact_u8_push_error,
                [KeyCopy, KeyMap, KeyMapper, KeyTry, KeyResidual], times(keys, selected.key_bytes)?)),
            stringify!(bounded_push_rows::<usize, Vec<usize>, _, _>(
                &pllm_core::exact_buffer::ExactBuffer::<usize>::push, &exact_usize_push_error,
                [ShapeCopy, ShapeMap, ShapeMapper, ShapeTry, ShapeResidual], times(copies, selected.rank)?)),
            stringify!(bounded_item_row::<_, Vec<u8>, Result<String, E>>(&String::from_utf8,
                BoundedRowKey::Utf8Validation, 1, 0, count)),
            stringify!(bounded_plain_row::<(Result<String, E>, F), R<String>>(BoundedRowKey::Utf8Map, 1, 0, count)),
            stringify!(bounded_item_row::<F, (E,), Error>(mapper, BoundedRowKey::Utf8Mapper, 1, 1, failure)),
            stringify!(bounded_item_row::<D, (E,), ()>(dispose, BoundedRowKey::Utf8Dispose, 1, 1, failure)),
            stringify!(bounded_plain_row::<R<String>, R<String>>(BoundedRowKey::Utf8Return, 0, 1, count)),
            stringify!(bounded_plain_row::<R<String>, Flow<String>>(BoundedRowKey::Utf8Try, 1, 1, count)),
            stringify!(bounded_plain_row::<(Residual,), R<()>>(BoundedRowKey::Utf8Residual, 1, 1, failure)),
            stringify!(bounded_plain_row::<(QueryDimensions, SelectedAppend), Q<BoundedEnvelope>>(
                BoundedRowKey::ApplyControl, 1, 0, 1)),
            stringify!(bounded_plain_row::<(Q<BoundedEnvelope>, F), R<BoundedEnvelope>>(
                BoundedRowKey::ApplyRecipeMap, 1, 0, 1)),
            stringify!(bounded_plain_row::<R<BoundedEnvelope>, Flow<BoundedEnvelope>>(
                BoundedRowKey::ApplyRecipeTry, 1, 1, 1)),
            stringify!(bounded_plain_row::<(Residual,), R<AppendAdmission>>(
                BoundedRowKey::ApplyRecipeResidual, 1, 1, 1)),
        ] {
            assert!(quote.contains(&normalized(expected)), "missing nominal source cells: {expected}");
        }
        for expected in [
            "values.push(0i64).map_err(exact_i64_push_error)?",
            "bytes.push(byte).map_err(exact_u8_push_error)?",
            "dimensions.push(dimension).map_err(exact_usize_push_error)?",
            "String::from_utf8(bytes).map_err(exact_utf8_error)",
            "fn exact_utf8_error(error: std::string::FromUtf8Error) -> Error { drop(error); Error::Binding }",
            "contracts.prefix_requirements().map_err(bounded_quote_error)?",
            "contracts.apply_requirements().map_err(bounded_quote_error)?",
        ] {
            assert!(compact.contains(&normalized(expected)), "missing actual source site: {expected}");
        }
        // Tie the template's typed owner roles and ordered calls to the actual
        // bounded expansion, not the seeded expansion's different error mapper.
        let (_, query) = compact.split_once("macro_rules!emit_query_admission{").unwrap();
        let (template, bounded) = query.split_once("emit_query_admission!(").unwrap();
        let (signature, body) = template.split_once("->$result{").unwrap();
        assert_eq!(signature, normalized(r#"
            ($name:ident, $result:ty, $mapper:path, $binding:expr,
             ($state:ident, $manifest:ident, $dimensions:ident, $key:ident, $offset:ident, $bytes:ident,
              $selected:ident, $baseline:ident, $local:ident, $manifest_peak:ident, $collection_peak:ident),
             [$($params:tt)*], $select:path, $baselines:path, [$($tail:tt)*]) => {
                fn $name($state: &Collection, $manifest: &Manifest, $dimensions: QueryDimensions,
                    $key: &str, $offset: usize, $bytes: &[u8], $($params)*)
        "#));
        let selectors = stringify! {
            let $selected = $select($state, $key, $offset, $bytes)?;
            let $baseline = $baselines($state, $manifest)?;
        };
        let (_, after_selection) = body.split_once(&normalized(selectors)).unwrap();
        let calls = stringify! {
            let $local = append_quote::bounded_apply_local($dimensions, $selected).map_err($mapper)?;
            let ($manifest_peak, $collection_peak) = append_acquisition_peaks($state, $manifest, $baseline,
                $selected, $local.inline_bytes)?;
        };
        assert_eq!(template.matches(&normalized(calls)).count(), 1, "{calls}");
        assert!(after_selection.contains(&normalized(calls)), "{calls}");
        assert!(bounded.starts_with(&normalized(
            "query_append_admission, Result<AppendAdmission, Error>, bounded_quote_error, Error::Binding,
             (state, manifest, dimensions, key, offset, bytes, selected, baseline, local, manifest_peak, collection_peak),
             [contracts: &BoundedContracts], select_append, append_payload_baselines, ["
        )));
        let expected_headers = stringify!([
            size_of::<pllm_core::exact_buffer::ExactBuffer<i64>>(),
            size_of::<pllm_core::exact_buffer::ExactBuffer<u8>>(),
            size_of::<pllm_core::exact_buffer::ExactBuffer<usize>>(),
            size_of::<pllm_core::exact_buffer::ExactBuffer<Snapshot>>(),
            size_of::<Box<[i64]>>(), size_of::<Box<[u8]>>(), size_of::<Box<[usize]>>(),
            size_of::<Vec<i64>>(), size_of::<Vec<u8>>(), size_of::<Vec<usize>>(),
            size_of::<Vec<Snapshot>>(), size_of::<String>(), size_of::<std::string::FromUtf8Error>(),
            size_of::<std::ops::Range<usize>>(), size_of::<std::slice::Iter<'_, u8>>(),
            size_of::<std::slice::Iter<'_, usize>>(), size_of::<std::vec::Drain<'_, Snapshot>>(),
            size_of::<PublicFile>(), size_of::<PublicFile>(), size_of::<SourceTensor>(),
        ]);
        assert!(quote.contains(&normalized(expected_headers)));
        let wrong_owner = normalized(stringify!(bounded_row::<(&Manifest, &Collection, PayloadBaselines,
            SelectedAppend, usize), (usize, usize)>(BoundedRowKey::AcquisitionPeaks, 26, 10, 1)));
        assert_ne!(wrong_owner, normalized(stringify!(bounded_row::<(&Collection, &Manifest, PayloadBaselines,
            SelectedAppend, usize), (usize, usize)>(BoundedRowKey::AcquisitionPeaks, 26, 10, 1))));
        assert!(!quote.contains(&wrong_owner));
        // Prove deletion/substitution mutations are rejected by the source
        // evidence even when an ABI happens to assign the same byte price.
        let peaks = normalized(stringify!(bounded_row::<(&Collection, &Manifest, PayloadBaselines,
            SelectedAppend, usize), (usize, usize)>(BoundedRowKey::AcquisitionPeaks, 26, 10, 1)));
        let swapped = quote.replacen(&peaks, &wrong_owner, 1);
        assert!(!swapped.contains(&peaks));
        for missing in ["&Collection,", "&Manifest,"] {
            let deleted = peaks.replacen(missing, "", 1);
            assert!(!quote.replacen(&peaks, &deleted, 1).contains(&peaks));
        }
    }

    #[test]
    fn bounded_checked_recipe_overflow_and_real_owned_mapper_refusals() {
        use pllm_core::exact_buffer::ExactBuffer;
        let mut i = ExactBuffer::<i64>::new(0).unwrap();
        let mut b = ExactBuffer::<u8>::new(0).unwrap();
        let mut s = ExactBuffer::<usize>::new(0).unwrap();
        assert_eq!(i.push(-7).map_err(exact_i64_push_error), Err(Error::Bounds));
        assert_eq!(b.push(7).map_err(exact_u8_push_error), Err(Error::Bounds));
        assert_eq!(s.push(7).map_err(exact_usize_push_error), Err(Error::Bounds));
        let invalid = String::from_utf8(vec![0xff]).unwrap_err();
        assert_eq!(exact_utf8_error(invalid), Error::Binding); // actual owned error consumed
        let owner = bounded_test_collector();
        let (key, bytes) = bounded_test_frame(owner.payload().unwrap());
        let actual = capture_append_dimensions(owner.payload().unwrap(), owner.manifest(), &key, &bytes).unwrap();
        for index in 0..5 {
            let mut d = actual;
            match index { 0 => d.shapes = usize::MAX, 1 => d.requests = usize::MAX,
                2 => d.gamma_keys = usize::MAX, 3 => d.tensors = usize::MAX, _ => d.norms = usize::MAX }
            assert_eq!(bounded_query_rows(d), Err(AppendQuoteError::Bounds));
        }
        let selected = SelectedAppend { elements: 8, columns: Some(2), rank: 2, key_bytes: 5,
            first: true, last: true, gamma: true, norm: Some((4, 2, 1)) };
        for index in 0..4 {
            let mut d = actual;
            let mut s = selected;
            match index { 0 => s.elements = usize::MAX, 1 => s.key_bytes = usize::MAX,
                2 => s.rank = usize::MAX, _ => { d.snapshots = usize::MAX; d.snapshot_capacity = usize::MAX; } }
            assert_eq!(bounded_apply_rows(d, s), Err(AppendQuoteError::Bounds));
        }
        let mut malformed = selected; malformed.norm = Some((4, 2, 0));
        assert_eq!(bounded_apply_local(actual, malformed), Err(AppendQuoteError::Bounds));
        for (index, prefix, work, backing) in [(0, true, u64::MAX, 1),
            (2, false, u64::MAX, 1), (0, true, 1, usize::MAX), (2, false, 1, usize::MAX)]
        {
            let mut contracts = BoundedContracts::synthetic_arithmetic_only();
            contracts.entries[index] = Contract::Synthetic { original: 0, work, backing, escaped_capacity: 1 };
            assert_eq!(if prefix { contracts.prefix_requirements() } else { contracts.apply_requirements() },
                Err(AppendQuoteError::Bounds));
        }
    }
}
