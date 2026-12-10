//! Conditional host-pin integrity, rooted reads and genuine BF16 TokenLookup.
//! Not publisher authentication, a CLEAR projection or external lease proof.
//! Lives under source_entry::ingress so header custody remains private. No SDK,
//! worker deserializer, fixture producer, source registry or Q18 import is added.
//!
//! Logical original-counter reservations cover the named owned slots and borrowed
//! chunk window, not allocator/RSS, native I/O call frames or caller spare capacity.
//! Caller must retain/admit its actual chunk backing separately; append borrows
//! only a nonempty <= PublicFile MAX_CHUNK_BYTES window for that call. All original
//! work is prepaid before writers, including worst-case one-byte chunk overhead,
//! complete hashes/writes, JSON scanner/parser visits, numeric/scale/Q8 passes and
//! head comparison. Raw codec quote alone does NOT cover these additional passes.
use super::*;
use crate::verified_source::{raw, SourceDecodeWorkspace};
use pllm_core::public_file::{self, PublicFile, PublicFileWriter, SnapshotDirectory};
use pllm_models::bounded_canonical as canonical;
use pllm_types::bounded_canonical::{StreamFrame, StreamLimits};
use sha2::{Digest as _, Sha256};
use crate::original_import::{ExpectedFile, ExpectedTensor, RawBacking, CheckedInventory};
#[cfg(test)]
use crate::original_import::test_support::{
    BACKING_DROP, READER_PROBES, READER_ALLOC_FAULT, READER_IO_FAULT, reader_probe,
};

#[cfg(test)]
thread_local! {
    // Fail only the weight quotation, after its genuine bootstrap payment and
    // operation latch. Never alter inventory, custody, or the sticky failure.
    static WEIGHT_QUOTE_FAULT:std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    // Only the unscaled eligibility payload pass, excluding headers and tied-head reads.
    static UNSCALED_SCAN_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl From<crate::original_import::ImportError> for Error {
    fn from(error: crate::original_import::ImportError) -> Self {
        match error {
            crate::original_import::ImportError::Bounds => Self::Bounds,
            crate::original_import::ImportError::Binding => Self::Binding,
            crate::original_import::ImportError::Allocation => Self::Allocation,
            crate::original_import::ImportError::Retired => Self::Retired,
            crate::original_import::ImportError::Busy => Self::Binding,
        }
    }
}

#[cfg(any(test, feature = "lifecycle-test-support"))]
#[path = "raw_fixture.rs"]
mod raw_fixture;

#[allow(dead_code)] // Private metadata qualification; no runtime route.
#[path = "maverick_source_catalog.rs"]
mod maverick_source_catalog;

// Child of the raw custody owner, not a parallel source authority. Keeping this
// private declaration here avoids touching the provider-owned source adapter.
#[path = "../replicated_decoder/raw_clear_producer.rs"]
mod raw_clear_producer;
pub(in crate::replicated_decoder) use raw_clear_producer::{
    AdmittedRawInput, PrivateSourceInstance, RawLookupActivation,
};
use raw_clear_producer::RawFirstNormActivation;

// Sole canonical future energy output. Representation only: no issuer or
// numeric constructor exists in this preparation-only cut.
struct EnergyFirstNorm {
    q8_row_energy: u128,
    activation: raw_clear_producer::RawFirstNormActivation,
}
pub(super) const ENERGY_FIRST_NORM_RESULT_BYTES: usize =
    size_of::<Result<EnergyFirstNorm, Error>>();

const NAME: usize = 1024;
const JSON_BYTES: usize = 1 << 20; // existing source-entry JSON cap, not a cap raise
const FRAME: usize = 4096;
const _: () = assert!(FRAME % 4 == 0); // tile into complete BF16 and F32 scalars
const CANONICAL_WORK: usize = 1 << 28;

const fn aligned_size(bytes:usize,alignment:usize)->usize {
    let adjustment=match alignment.checked_sub(1) {Some(value)=>value,None=>panic!("zero import alignment")};
    let end=layout_sum([bytes,adjustment]);layout_mul(end/alignment,alignment)
}
const fn arc_allocation<T>()->usize {
    let header=size_of::<[std::sync::atomic::AtomicUsize;2]>();
    let data_alignment=std::mem::align_of::<T>();
    let header_alignment=std::mem::align_of::<[std::sync::atomic::AtomicUsize;2]>();
    let alignment=if data_alignment>header_alignment {data_alignment} else {header_alignment};
    aligned_size(layout_sum([aligned_size(header,data_alignment),size_of::<T>()]),alignment)
}
// Fixed RAW consumer inventory. These are the actual Legacy monomorphizations,
// not an SDK-selected bound or a guessed uniform C. No runtime quote object is
// constructed before geometry's genuine issuer/Original debit boundary.
pub(super) const RAW_ENTRY_BYTES:usize=layout_sum([
    // EntryArguments/PurposeDispatch: prepare -> seven-argument raw ingress ->
    // four-argument geometry; constant raw purpose has no runtime role owner.
    layout_mul(4,size_of::<&[u8]>()),layout_mul(4,size_of::<usize>()),
    layout_mul(3,size_of::<[u8;32]>()),size_of::<Option<HostRawExpectations<'static>>>(),
    size_of::<Result<Option<HostRawExpectations<'static>>,Error>>(),
    // GeometryHeaderReturnOverlap and split: existing geometry storage is
    // additive, not refunded. Each listed move/result is a distinct new slot.
    size_of::<source_geometry::GeometryOwner>(),size_of::<Result<source_geometry::GeometryOwner,Error>>(),
    size_of::<SourceHeaderEntry>(),size_of::<Result<SourceHeaderEntry,Error>>(),
    size_of::<LegacyPreparation>(),size_of::<Result<LegacyPreparation,Error>>(),
    size_of::<crate::original_import::RootFinalCustody>(),size_of::<LegacyCompanion>(),
    size_of::<CheckedInventory>(),size_of::<RawPending>(),size_of::<Result<RawPending,Error>>(),
    size_of::<LegacyPayload>(),size_of::<Result<LegacyPayload,Error>>(),
    // RootArcMutexFlags+self-retention: actual Arc header/alignment and actual
    // Mutex<OwnerState<LegacyCompanion>>, not merely sizeof Arc or a C surrogate.
    arc_allocation::<LegacyRoot>(),size_of::<Arc<LegacyRoot>>(),size_of::<Option<Arc<LegacyRoot>>>(),
    crate::original_import::owner_guard_bytes::<LegacyCompanion>(),
    crate::original_import::owner_lock_result_bytes::<LegacyCompanion>(),
    size_of::<crate::original_import::StartInspection<'static,LegacyCompanion>>(),
    size_of::<Result<crate::original_import::StartInspection<'static,LegacyCompanion>,crate::original_import::ImportError>>(),
    size_of::<LegacyFinishAttempt<'static>>(),
    size_of::<Result<crate::original_import::PhysicalInspection<'static,LegacyCompanion>,crate::original_import::ImportError>>(),
    // QuoteArithmeticResults: provision's eight-term source array and actual
    // IntoIter, checked arithmetic and conversion/map result representations.
    size_of::<[usize;8]>(),size_of::<std::array::IntoIter<usize,8>>(),
    layout_mul(8,size_of::<usize>()),layout_mul(8,size_of::<Option<usize>>()),
    layout_mul(8,size_of::<Result<usize,Error>>()),
    size_of::<Result<u64,std::num::TryFromIntError>>(),size_of::<Result<u64,Error>>(),
    size_of::<pllm_models::source_work::SourceControlQuote>(),
    // ErrorFailureRetireSlots, including writer take, files clear and later
    // concrete directory retirement. Outer controller owns the final None path.
    size_of::<Option<PublicFileWriter>>(),size_of::<Vec<RawBacking>>(),
    size_of::<Option<Arc<snapshot_directory::RawSnapshotDirectory>>>(),
    size_of::<Result<(),crate::original_import::ImportError>>(),size_of::<Result<(),Error>>(),
    size_of::<Result<(),original_source::Error>>(),
    size_of::<Result<RetirementReadiness,Error>>(),size_of::<Result<RawHost,Error>>(),
    size_of::<Option<LegacyPayload>>(),size_of::<RawHost>(),
    size_of::<crate::original_import::PhysicalJsonBounds>(),
    size_of::<Result<Arc<snapshot_directory::RawSnapshotDirectory>,Error>>(),
]);
const RAW_ENTRY_EVENTS:[&str;31]=["raw entry argument moves","constant role selection","controller bytes add",
    "controller result map","genuine Original entry debit","debit result map","geometry result",
    "header return","raw provision dispatch","initial array assembly","initial array iteration",
    "initial fold results","checked selection ownership","ordered split","header probe retirement",
    "final custody construction","companion construction","inventory move","directory preparation",
    "directory installation","late admission results","same Arc clone","Arc trait coercion",
    "physical assembly","payload assembly","root mutex assembly","root Arc publication",
    "same root retention","start failure latch","retirement dispatch","outer final None return"];
const RAW_ENTRY_OPAQUE_HELPERS:[&str;6]=["compiler entry debit","directory prepare","Arc clone",
    "Arc downgrade","root Arc allocation","Mutex construction"];
pub(super) const RAW_ENTRY_WORK:u64=layout_work(layout_sum([
    RAW_ENTRY_EVENTS.len(),layout_mul(2,RAW_ENTRY_BYTES),RAW_ENTRY_OPAQUE_HELPERS.len(),
]));

/// Borrowed immutable independently provisioned HOST configuration only. No
/// Deserialize, Clone, payload setter, self-attestation or expected-pin issuer.
/// File order is config, index, shards. Tensor tuple = name, file ordinal, dtype
/// (F32/BF16/F8_E4M3), row-major shape, relative data begin/end, optional BF16
/// block-scale name. Safetensors supplies LE contiguous row-major layout only.
pub(in crate::replicated_decoder) type HostRawExpectations<'a> = crate::original_import::ApprovedSource<'a>;
impl<'a> HostRawExpectations<'a> {
    // Fixed bounded FILE census only, before any original JSON/factory/directory.
    fn preflight(&self) -> Result<(), Error> {
        if !(3..=source_policy::DESCRIPTORS).contains(&self.files().len())
            || self.tensors().is_empty()
            || self.tensors().len() > source_policy::DESCRIPTORS
        { return Err(Error::Bounds); }
        for (_, size, _) in self.files() {
            if *size == 0 || *size > public_file::MAX_BYTES { return Err(Error::Bounds); }
        }
        Ok(())
    }
}

/// Only this CHILD can construct. Actual retained directory Arc identity plus
/// its original budget are custody, not equal labels, digests or fstat tuples.
/// Directory was privately created with this header's immutable original plan.
pub(super) struct TrustedRawPremise {
    inventory: CheckedInventory,
    identity: OwnedBudget,
    work: u64,
    phase_bytes: usize,
}

/// Decoder interpretation only. This data never supplies a physical-source
/// policy callback. Owned consumer witnesses all retire before manifest_charge.
struct LegacyCompanion {
    #[cfg(any(test,feature="lifecycle-test-support"))]
    fixture:Option<raw_fixture::Fixture>,
    manifest:Manifest,
    experiment:OwnedCharged<json::ImportedValue>,
    limits:original_source::Limits,
    json_bounds:crate::original_import::PhysicalJsonBounds,
    concrete_directory:Option<Arc<snapshot_directory::RawSnapshotDirectory>>,
    directory_identity:std::sync::Weak<snapshot_directory::RawSnapshotDirectory>,
    identity:OwnedBudget,
    work:u64,
    phase_bytes:usize,
    reader_charge:Option<OwnedExternalCharge>,
    sealed:Option<LegacySealed>,
    manifest_charge:OwnedExternalCharge,
    #[cfg(test)]
    _fields_dropped:CompanionFieldsDropped,
}
#[cfg(test)]
struct CompanionFieldsDropped;
#[cfg(test)]
impl Drop for CompanionFieldsDropped {
    fn drop(&mut self) {crate::original_import::test_support::companion_fields_dropped();}
}
struct LegacySealed;
type LegacyPreparation=crate::original_import::ImportPreparation<LegacyCompanion>;
type LegacyPayload=crate::original_import::ImportPayload<LegacyCompanion>;
type LegacyRoot=crate::original_import::ImportRoot<LegacyCompanion>;

fn check_legacy_parts(physical:&crate::original_import::ImportPhysical,companion:&LegacyCompanion,
    final_custody:&crate::original_import::RootFinalCustody) -> Result<(),Error> {
    #[cfg(test)] reader_probe(6);
    let budget=final_custody.original.budget();
    if !std::ptr::eq(companion.identity.budget(),budget)
        || !std::ptr::eq(final_custody.root.budget(),budget)
        || !final_custody.controller.is_for(budget) || !final_custody.collection_charge.is_for(budget)
    {return Err(Error::Binding);}
    let directory=companion.concrete_directory.as_ref().ok_or(Error::Binding)?;
    let original=companion.directory_identity.upgrade().ok_or(Error::Binding)?;
    if !Arc::ptr_eq(&original,directory)
        || Arc::as_ptr(&physical.location).cast::<()>()!=Arc::as_ptr(directory).cast::<()>()
    {return Err(Error::Binding);}
    directory.check_budget(budget)
}

// No inspection, generic commit, or detachable proof leaves this wrapper. A
// physical-only commit cannot construct the private Legacy seal in companion.
struct LegacyFinishAttempt<'a> {
    inspection:crate::original_import::PhysicalInspection<'a,LegacyCompanion>,
}
impl LegacyFinishAttempt<'_> {
    fn complete(mut self)->Result<(),Error> {
        {
            let (physical,companion,final_custody)=self.inspection.parts();
            check_legacy_parts(physical,companion,final_custody)?;
            validate_numeric_inventory(&final_custody.original,&physical.inventory,&physical.files)?;
            companion.sealed=Some(LegacySealed);
        }
        // Consuming and infallible: nothing can fail/call back after Legacy
        // publication and before the physical gate is committed under this lock.
        self.inspection.commit_physical();Ok(())
    }
}

impl SourceHeaderEntry {
    fn check_original_preparation(&mut self) -> Result<(),Error> {
        self.raw_premise.as_ref().ok_or(Error::Binding)?.check(&self)?;
        // OwnedSnapshotDirectory is NOT RawSnapshotDirectory. Never throw away
        // an ordinary/candidate directory to reinterpret it as raw authority.
        if self.directory.is_some() {return Err(Error::Binding);}
        Ok(())
    }
    // Private consuming tail. Sole callers check while their WHOLE initial
    // owner (including any generated fixture) remains intact, immediately above.
    fn split_original_preparation_checked(mut self) -> LegacyPreparation {
        #[cfg(test)]
        super::append_retirement_support::consuming_transition(&self);
        let bounds=physical_json_bounds();
        // This consuming split, not C's later destructor, ends intact Header
        // custody. All actual covering fields are still here during observation.
        #[cfg(test)] drop(self.header_drop_probe.take());
        let premise=self.raw_premise.take().expect("checked private raw premise");
        let SourceHeaderEntry {
            #[cfg(test)] retirement_manifest_before:_,
            #[cfg(test)] retirement_manifest_after:_,
            #[cfg(test)] retirement_collection_before:_,
            #[cfg(test)] retirement_collection_after:_,
            #[cfg(test)] header_drop_probe:_,raw_premise:_,manifest,directory:_,original,experiment,limits,
            manifest_charge,#[cfg(test)] collection_drop_probe,collection_charge,
            #[cfg(test)] collection_after_drop_probe,controller,root,failed:_,candidate_directory:_,
        }=self;
        let TrustedRawPremise {inventory,identity,work,phase_bytes}=premise;
        // No fallible operation, callback, allocation or arithmetic occurs
        // between these moves. Reverse local unwind order is intentional.
        let final_custody=crate::original_import::RootFinalCustody {original,
            #[cfg(test)] collection_drop_probe,collection_charge,
            #[cfg(test)] collection_after_drop_probe,controller,root};
        let companion=LegacyCompanion {#[cfg(any(test,feature="lifecycle-test-support"))] fixture:None,
            manifest,experiment,limits,json_bounds:bounds,concrete_directory:None,
            directory_identity:std::sync::Weak::new(),identity,work,phase_bytes,reader_charge:None,sealed:None,
            manifest_charge,#[cfg(test)] _fields_dropped:CompanionFieldsDropped};
        let inventory=inventory;
        crate::original_import::ImportPreparation {inventory,companion,final_custody}
    }
}

fn assemble_original_payload(mut preparation:LegacyPreparation) -> Result<LegacyPayload,Error> {
    let directory=snapshot_directory::RawSnapshotDirectory::prepare(&preparation.final_custody.original,
        &preparation.final_custody.controller,&preparation.final_custody.root)?;
    // Install the actual UNSTARTED directory immediately. prepare has acquired
    // no filesystem object; whole preparation owns its own charge on error.
    preparation.companion.directory_identity=Arc::downgrade(&directory);
    preparation.companion.concrete_directory=Some(directory);
    if preparation.final_custody.collection_charge.payload_bytes()<preparation.companion.phase_bytes {return Err(Error::Bounds);}
    preparation.final_custody.original.prepay_compiler_metadata(&preparation.final_custody.controller,
        preparation.companion.work).map_err(|_|Error::Bounds)?;
    let files=crate::original_import::reserve_files(&preparation.inventory)?;
    let bounds=preparation.companion.json_bounds;
    let location=Arc::clone(preparation.companion.concrete_directory.as_ref().expect("installed private raw directory"))
        as Arc<dyn SnapshotDirectory>;
    // All fallible admission is over. No new arithmetic, callback or allocation
    // between the partial moves and the complete ordered payload.
    let crate::original_import::ImportPreparation {inventory,companion,final_custody}=preparation;
    let physical=crate::original_import::ImportPhysical::assemble(inventory,files,location,bounds);
    Ok(crate::original_import::ImportPayload {physical,companion,final_custody})
}
impl std::ops::Deref for TrustedRawPremise {
    type Target=CheckedInventory;
    fn deref(&self) -> &CheckedInventory {&self.inventory}
}
impl TrustedRawPremise {
    fn check(&self, header: &SourceHeaderEntry) -> Result<(), Error> {
        if header.failed || header.directory.is_some()
            || !std::ptr::eq(self.identity.budget(), header.root.budget())
            || !std::ptr::eq(self.identity.budget(), header.original.budget())
            || !header.controller.is_for(self.identity.budget())
            || !header.collection_charge.is_for(self.identity.budget())
        { return Err(Error::Binding); }
        Ok(())
    }
    fn provision(header: &mut SourceHeaderEntry, expected: HostRawExpectations<'_>) -> Result<Self, Error> {
        let f = expected.files().len();
        let t = expected.tensors().len();
        let ops = header.original.plan().prefill.operations.len();
        // Bounds depend only on scalar counts and existing caps: no string or
        // inventory traversal before visitor/copy/validation/retirement prepay.
        let metadata = plus(
            mul(f, plus(size_of::<ExpectedFile>(), NAME)?)?,
            mul(t, plus(size_of::<ExpectedTensor>(), mul(2, NAME)?)?)?,
        )?;
        let shapes = mul(ops, plus(
            plus(source_registry::tree_entry_bytes::<(String, Vec<usize>)>()?, source_registry::tree_entry_bytes::<(String, usize)>()?)?,
            plus(mul(2, NAME)?, mul(2, size_of::<usize>())?)?,
        )?)?;
        let controls = plus(mul(3, size_of::<TrustedRawPremise>())?, plus(size_of::<OwnedBudget>(), mul(3, size_of::<HostRawExpectations<'_>>())?)?)?;
        // Synthetic preparation can already own funded payload on this SAME
        // header. Retain that whole debit while provisioning/runtime overlap.
        let selection_storage=CheckedInventory::selection_storage_bytes();
        let initial=[header.collection_charge.payload_bytes(),REGISTRATION_READER_IO_BOOTSTRAP_BYTES,
            selection_storage,mul(2,source_policy::CONFIG_BYTES)?,mul(2,metadata)?,mul(2,shapes)?,controls,
            canonical::resources::<std::io::Sink>(16).map_err(|_|Error::Bounds)?.hash_workspace_bytes]
            .into_iter().try_fold(0,plus)?;
        let comparisons = mul(mul(plus(plus(f, t)?, ops)?, plus(plus(f, t)?, ops)?)?, NAME)?;
        let visits = plus(mul(2, CANONICAL_WORK)?, plus(comparisons, plus(initial, mul(4, source_policy::CONFIG_BYTES)?)?)?)?;
        // The existing square covers deduplication and the other preparation
        // passes, NOT two additional independent scale-name searches. Each can
        // visit all t candidates for all t tensors, comparing NAME bytes even
        // for equal-length names with a common prefix and a late shared scale.
        // Quote from LEN alone: do not scan for FP8 tensors before paying. Burn
        // both passes on the SAME original ledger before any inventory allocation
        // or traversal; the later ingestion comparison charge is not retroactive.
        let scale_relationship_comparisons = mul(mul(t, t)?, NAME)?;
        let scale_index_comparisons = mul(mul(t, t)?, NAME)?;
        header.admit_collection(0, 0, u64::try_from(plus(
            scale_relationship_comparisons, scale_index_comparisons,
        )?).map_err(|_| Error::Bounds)?)?;
        header.admit_collection(0, initial, u64::try_from(visits).map_err(|_| Error::Bounds)?)?;
        if header.raw_premise.is_some() || expected.configuration() == [0;32] || expected.semantic() == [0;32]
            || !matches!(expected.recipe(), "D31" | "D32") { return Err(Error::Binding); }
        let inventory=CheckedInventory::from_approved(&expected,&header.original,
            &header.controller,&header.collection_charge,&header.root,JSON_BYTES)?;
        let files=&inventory.files;
        let tensors=&inventory.tensors;
        for file in 2..f { if !tensors.iter().any(|x| x.file == file) { return Err(Error::Binding); } }
        for tensor in tensors {
            match (tensor.dtype, tensor.scale.as_deref()) {
                (raw::RawScalarType::E4m3Fn, Some(name)) if tensor.rank == 2 => {
                    let scale = tensors.iter().find(|x| x.name == name).ok_or(Error::Binding)?;
                    raw::block128_scale_index(tensor.shape[0], tensor.shape[1], 0, 0).map_err(|_| Error::Shape)?;
                    if scale.dtype != raw::RawScalarType::Bf16Le || scale.rank != 2
                        || scale.shape != [tensor.shape[0]/128,tensor.shape[1]/128] || scale.scale.is_some()
                    { return Err(Error::Binding); }
                }
                (raw::RawScalarType::F32Le | raw::RawScalarType::Bf16Le, None) => (),
                _ => return Err(Error::Binding),
            }
        }
        // Existing model-neutral semantic shape owner, not projection custody.
        let (required, _) = crate::replicated_decoder::program::source_shapes_from_plan(header.original.plan(), WeightMode::Public).map_err(|_| Error::Binding)?;
        for (name, shape) in &required {
            let found = tensors.iter().find(|x| &x.name == name).ok_or(Error::Binding)?;
            if found.shape[..found.rank] != shape[..] { return Err(Error::Shape); }
        }
        let config = parse_borrowed_configuration(header)?;
        if expected.recipe() == "D32" {
            let q = &config.payload().value()["quantization_config"];
            if q["quant_method"].as_str() != Some("fp8") || q["fmt"].as_str() != Some("e4m3")
                || q["weight_block_size"].as_array().is_none_or(|a| a.len()!=2 || a[0].as_u64()!=Some(128) || a[1].as_u64()!=Some(128))
            { return Err(Error::Binding); }
        } else if config.payload().value().get("quantization_config").is_some_and(|q| !q.is_null()) { return Err(Error::Binding); }
        drop(config);
        let head = semantic_weight(header, pllm_models::ModelOperator::OutputHead)?;
        let embedding = semantic_weight(header, pllm_models::ModelOperator::TokenLookup)?;
        for name in [head, embedding] {
            if tensors.iter().find(|t| t.name == name).is_none_or(|t| t.dtype != raw::RawScalarType::Bf16Le) { return Err(Error::Binding); }
        }
        // Full future work prepaid once at prepare, before its first writer.
        // JSON calls each retain their existing 1e9 own cap; original ledger also
        // pays that complete cap, not just a scalar-decode quote or observed use.
        let ledger = PassLedger::quote(&files, &tensors, header.original.raw_configuration().len(),
            tensors.iter().find(|t| t.name == head).ok_or(Error::Binding)?.end
                .checked_sub(tensors.iter().find(|t| t.name == head).ok_or(Error::Binding)?.begin).ok_or(Error::Bounds)?)?;
        let work = plus(ledger.work()?, comparisons)?;
        let backing = [size_of::<RawBacking>(), public_arc_bytes()?,
            public_file::backing_bytes().map_err(|_| Error::Bounds)?]
            .into_iter().try_fold(0, plus)?;
        let phase_bytes = [initial, mul(f, backing)?,
            public_file::writer_creation_bytes().map_err(|_| Error::Bounds)?,
            host_control_bytes()?, public_file::MAX_CHUNK_BYTES, mul(2, JSON_BYTES)?,
            json::bootstrap_bytes().map_err(|_| Error::Bounds)?, 2*FRAME,
            size_of::<SourceDecodeWorkspace>(), mul(4, size_of::<Sha256>())?]
            .into_iter().try_fold(0, plus)?;
        // Feature-only SOURCE logical inventory, not a physical Rust stack or
        // CPython peak proof. Pay before header freeze and publisher construction.
        #[cfg(feature = "lifecycle-test-support")]
        let phase_bytes = plus(phase_bytes, lifecycle_storage_bytes()?)?;
        #[cfg(feature = "lifecycle-test-support")]
        let work = plus(work, plus(
            mul(LIFECYCLE_OBSERVATIONS, LIFECYCLE_OBSERVATION_WORK)?,
            mul(LIFECYCLE_CHUNKS, 3 * 17 + LIFECYCLE_OBSERVATION_WORK)?,
        )?)?;
        let identity = header.root.try_clone().map_err(|_| Error::Bounds)?;
        // Grow the ORIGINAL live charge, not merely its claimed future size.
        // This must precede the header Arc/Weak freeze and every host allocation.
        header.admit_collection(0, phase_bytes, 0)?;
        Ok(Self { inventory, identity,
            work: u64::try_from(work).map_err(|_| Error::Bounds)?, phase_bytes })
    }
}

impl SourceHeaderEntry {
    /// No raw expectation is accepted by ordinary begin or any worker payload.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::replicated_decoder) fn begin_raw_host(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
        session: [u8;32], source: [u8;32], composition: [u8;32],
        expected: Option<HostRawExpectations<'_>>,
    ) -> Result<RawPending, Error> {
        let expected = expected.ok_or(Error::Binding)?;
        expected.preflight()?;
        Self::begin_raw_entry(experiment,config,rows,outputs,session,source,composition)?.into_raw_host(expected)
    }
    // Private consuming tail: never constructs another original/root/ledger.
    fn into_raw_host(mut self, expected:HostRawExpectations<'_>) -> Result<RawPending,Error> {
        self.prepare_raw_host(expected)?;
        self.check_original_preparation()?;
        Ok(RawPending {preparation:self.split_original_preparation_checked()})
    }
    fn prepare_raw_host(&mut self, expected:HostRawExpectations<'_>) -> Result<(),Error> {
        expected.preflight()?;
        let premise=TrustedRawPremise::provision(self,expected)?;
        self.raw_premise=Some(premise);
        Ok(())
    }
}

/// Custody of all manifest/session/config/execution/plan/limits and original
/// charges, including experiment and prepaid work. Not a digest permission.
pub(in crate::replicated_decoder) struct RawPending {
    preparation:LegacyPreparation,
}
impl std::ops::Deref for RawPending {
    type Target = crate::original_import::RootFinalCustody;
    fn deref(&self) -> &Self::Target { &self.preparation.final_custody }
}
impl RawPending {
    fn check(&self) -> Result<(), Error> {
        let final_custody=&self.preparation.final_custody;
        if !std::ptr::eq(self.preparation.companion.identity.budget(),final_custody.original.budget())
            || !std::ptr::eq(final_custody.root.budget(),final_custody.original.budget())
            || !final_custody.controller.is_for(final_custody.original.budget())
            || !final_custody.collection_charge.is_for(final_custody.original.budget())
            || self.preparation.companion.concrete_directory.is_some() {return Err(Error::Binding);}
        Ok(())
    }
    fn manifest(&self)->&Manifest {&self.preparation.companion.manifest}
}

/// Checked logical API/pass counts, NOT CPU fuel, RSS, native syscall retries,
/// elapsed time, allocator enforcement or thread/timeouts. C9 parser allocations
/// retain their separately checked actual quote/construct overlap below.
struct PassLedger { appends: usize, factories: usize, writes: usize, reads: usize,
    finalizations: usize, read_bytes: usize, json_bytes: usize, json_calls: usize,
    decodes: usize, comparisons: usize }
fn ceil(n: usize, d: usize) -> Result<usize, Error> {
    if d == 0 { return Err(Error::Bounds); }
    plus(n / d, usize::from(n % d != 0))
}
impl PassLedger {
    fn quote(files: &[ExpectedFile], tensors: &[ExpectedTensor], c: usize, h: u64) -> Result<Self, Error> {
        let f = files.len();
        let shards = f.checked_sub(2).ok_or(Error::Bounds)?;
        let s = files.iter().try_fold(0, |n, f| plus(n, usize::try_from(f.size).map_err(|_| Error::Bounds)?))?;
        let (mut e, mut p, mut d) = (0, 0, 0);
        for t in tensors {
            let n = t.elements()?;
            e = plus(e, n)?;
            d = plus(d, mul(n, t.width() as usize)?)?;
            if t.scale_index.is_some() { p = plus(p, n)?; }
        }
        let h = usize::try_from(h).map_err(|_| Error::Bounds)?;
        // J bounds the index plus each actual <=JSON_BYTES shard header. We
        // cannot read headers before admission; reject excess before allocation.
        let j = plus(usize::try_from(files.get(1).ok_or(Error::Bounds)?.size).map_err(|_| Error::Bounds)?, mul(shards, JSON_BYTES)?)?;
        // Keep the original prepaid one-read-per-element ceiling. Contiguous
        // unscaled frames reduce calls without crediting any budget back.
        let reads = [ceil(c, FRAME)?, 1, mul(2, shards)?, tensors.len(), e,
            mul(2, p)?, 2, mul(2, ceil(h, FRAME)?)?].into_iter().try_fold(0, plus)?;
        let read_bytes = [c, j, mul(8, shards)?, mul(8, tensors.len())?, d,
            mul(10, p)?, 16, mul(2, h)?].into_iter().try_fold(0, plus)?;
        Ok(Self { appends: plus(s, 1)?, factories: mul(2, f)?, finalizations: f, writes: mul(3, s)?,
            reads, read_bytes, json_bytes: j, json_calls: plus(shards, 1)?,
            decodes: plus(mul(2, e)?, mul(3, p)?)?, comparisons: mul(2, plus(c, h)?)? })
    }
    fn work(&self) -> Result<usize, Error> {
        // Successful nonempty appends <=S, plus ONE terminal invalid attempt.
        // Writes include write/SHA/max-i8 byte passes; appends include update and
        // handoff controls. Finishes/create <=F each, never application retries.
        [mul(3, self.appends)?, self.factories, self.writes, self.reads,
            // Outside C9: source-member scanner, retained node/edge walk,
            // destination zero-fill, and optional metadata-value walk. Each
            // is bounded by J; parser/copy internals also retain C9's full cap.
            self.read_bytes, mul(5, self.json_bytes)?,
            mul(self.json_calls, 1_000_000_000)?, self.decodes, self.comparisons,
            // At most two SHA padding blocks per file, plus final digest and
            // backing comparisons. No retry credits: terminal failures latch.
            mul(self.finalizations, 128 + 32)?, self.appends].into_iter().try_fold(0, plus)
    }
}

type RootedRawHost=LegacyRoot;
type RawRegistration<'a>=crate::original_import::ReaderParts<'a,LegacyCompanion>;
type LegacyReaderInspection<'a>=crate::original_import::ReaderInspection<'a,LegacyCompanion>;
struct LegacyReaderOperation<'a> {inner:crate::original_import::ReaderOperation<'a,LegacyCompanion>}
impl LegacyReaderOperation<'_> {
    fn inspect(&self)->Result<LegacyReaderInspection<'_>,Error> {
        let inspection=self.inner.inspect()?;
        check_legacy_reader(&inspection.parts())?;Ok(inspection)
    }
    fn commit(self)->Result<(),Error> {self.inner.commit().map_err(Error::from)}
}
fn check_legacy_reader(parts:&RawRegistration<'_>)->Result<(),Error> {
    if parts.companion.sealed.is_none() {return Err(Error::Retired);}
    Ok(())
}

/// Readiness is a typed lifecycle result, not disk/lease authority. Ready means
/// the exact rooted host has atomically stopped admission pending cleanup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder) enum RetirementReadiness { Busy, Ready }
impl RetirementReadiness {
    pub(in crate::replicated_decoder) fn is_ready(self) -> bool { self==Self::Ready }
}

/// Filesystem-free opaque preparation result, NOT disk authority. No Clone,
/// receipt, callback, replacement boolean, or compiler-to-Python dependency.
///
/// PRIVATE HOST API FOR THE NEXT BRIDGE (not production-wired):
/// 1. Adopt this exact holder into a persistent genuine DiskLease owner first.
/// 2. Under that existing admitted lease call private start(device); device is
///    only a filesystem predicate, never proof of admission. No bound-backing
///    credit during ingestion: keep the full disk reservation UNBOUND.
/// 3. append/finish borrow the holder. Every terminal failure latches, retaining
///    completed files, pins, header, directory and original cumulative debits.
/// 4. Under the lease lock, begin_retire first: Busy changes nothing; Ready
///    reserves the exact holder before clearing any future backing credit.
///    retire consumes that reservation, burns writers/files, then removes the
///    directory. Failure must retain BOTH this holder and the real outer lease;
///    never exit/GC/refund that lease and never retry removal.
/// 5. ONLY after successful retire and actual lease exit exactly once call
///    release_final_charges. These two operations deliberately remain separate.
///
    /// The private host adapter enforces that order. Native code cannot certify
    /// a Python lease; device is a predicate, never caller-minted disk authority.
pub(in crate::replicated_decoder) struct RawHost {
    root: Arc<RootedRawHost>,
}

/// Selects an ORIGINAL graph; neither this selector nor an operation ordinal is
/// source authority. Only the sealed, single-claim reader supplies that custody.
#[derive(Clone, Copy)]
pub(in crate::replicated_decoder) enum RawGraph { Prefill, Decode }

/// Non-Clone original-root retention. Every tensor/window borrows this owner;
/// therefore its last descendant dies before reader_live can be cleared.
/// No constructor accepts a file, label, digest, declaration or caller buffer.
pub(in crate::replicated_decoder) struct RawReader {
    inner:crate::original_import::OpaqueImportReader<LegacyCompanion>,
}

/// Original semantic operation and ExpectedTensor index, never a detached file.
pub(in crate::replicated_decoder) struct RawTensor<'r> {
    reader: &'r RawReader,
    graph: RawGraph,
    operation: usize,
    tensor: usize,
    shape: [usize; 2],
    charge: OwnedExternalCharge,
}

/// Numeric bytes alone carry NO source authority. The window retains its whole
/// semantic tensor and reader until all bytes have been wiped, before refund.
pub(in crate::replicated_decoder) struct RawWindow<'t, 'r> {
    source: &'t RawTensor<'r>,
    bytes: [u8; FRAME],
    len: usize,
    charge: OwnedExternalCharge,
}

// One claim transition, original header/directory/owner checks, flag publication
// and eventual Drop flag clear. Logical control work, not measured CPU fuel.
const READER_CLAIM_WORK: u64 = 64;
// All layout arithmetic is evaluated by rustc, including usize -> u64.
// A target-layout overflow is a compile error, never a runtime free fold.
const fn layout_add(a: usize, b: usize) -> usize {
    match a.checked_add(b) { Some(n)=>n, None=>panic!("raw control layout overflow") }
}
const fn layout_mul(a: usize, b: usize) -> usize {
    match a.checked_mul(b) { Some(n)=>n, None=>panic!("raw control layout overflow") }
}
const fn layout_sum<const N: usize>(parts: [usize;N]) -> usize {
    let mut n=0; let mut i=0;
    while i<N { n=layout_add(n,parts[i]); i+=1; }
    n
}
const fn layout_work(n: usize) -> u64 {
    assert!((n as u128)<=u64::MAX as u128, "raw control work overflow");
    n as u64
}
const READER_CONTROL_BYTES: usize = layout_sum([
    layout_mul(3,size_of::<RawReader>()),
    layout_mul(2,size_of::<Result<RawReader,Error>>()),
    layout_mul(2,crate::original_import::owner_guard_bytes::<LegacyCompanion>()),
    size_of::<OwnedExternalCharge>(),
]);
const TENSOR_CONTROL_BYTES: usize = layout_add(
    layout_mul(3,size_of::<RawTensor<'static>>()),
    layout_mul(2,size_of::<Result<RawTensor<'static>,Error>>()));
const PRIMITIVE_CONTROL_BYTES: usize = layout_sum([
    layout_mul(2,crate::original_import::owner_guard_bytes::<LegacyCompanion>()),
    layout_mul(2,size_of::<OriginalOperationKey>()),layout_mul(3,size_of::<PrimitiveQuote>()),
    layout_mul(2,size_of::<OwnedExternalCharge>()),layout_mul(4,size_of::<Arc<PublicFile>>()),
    layout_mul(2,size_of::<Arc<RootedRawHost>>()),layout_mul(16,size_of::<u64>()),
]);
const PRIMITIVE_CONTROL_WORK: u64 = layout_work(PRIMITIVE_CONTROL_BYTES);
fn reader_control_bytes() -> Result<usize,Error> { Ok(READER_CONTROL_BYTES) }

// Shared typed-plus-legacy logical control inventory D_RAW_IO, retained from
// INITIAL provision before registration I/O through original final release.
// D_TIO includes typed 2B; the ADDITIONAL 2B here covers legacy PublicFile::read
// call transfer and parameters. No assumed reuse between typed and legacy slots.
// Six E: direct extract/drop transfer/drop formal plus legacy extract/formatter
// argument/formal. Three I: formatter binding/drop transfer/formal. Eight String
// slots and two legacy results conservatively include the existing wildcard
// String->Binding map_err closures: those are a subset, not extra staged owners.
// String HEAP and std formatter/destructor internals are EXCLUDED, not free or
// fully admitted registration. Native zero-owned-heap error premise ONLY covers
// audited Rust 1.85.1 unmodified Unix/Windows native constructors. Neither this
// quote nor the typed core quote establishes whole-request/native-stack memory.
const RAW_SHARED_IO_CONTROL_BYTES: usize = layout_sum([
    public_file::READ_UNFORMATTED_CONTROL_BYTES,
    layout_mul(2,layout_sum([size_of::<&PublicFile>(),size_of::<u64>(),size_of::<&mut [u8]>()])),
    layout_mul(6,size_of::<public_file::PublicReadError>()),
    layout_mul(3,size_of::<std::io::Error>()),size_of::<&std::io::Error>(),
    layout_mul(8,size_of::<String>()),layout_mul(2,size_of::<Result<(),String>>()),
]);

// Fixed, independently named logical frame inventory, NOT a native-stack/RSS
// bound. Every size_of includes this target's actual field padding. The original
// collection_charge retains ALL slots, from initial provision through final
// release (including failed claims and live reader descendants). No caller
// budget, detached bootstrap charge, or unfunded header/result slot is borrowed.
// Mutually exclusive entry paths share this fixed inventory under the host mutex;
// array and its owning IntoIter are BOTH counted, including move overlap.
const REGISTRATION_READER_IO_BOOTSTRAP_BYTES: usize = layout_sum([
    raw_clear_producer::NORM_BOOTSTRAP_BYTES,
    // Shared registration/header/payload I/O lifetime: add ONCE to INITIAL, not
    // phase/demand or a detached charge. Old two full window Err slots stay below.
    RAW_SHARED_IO_CONTROL_BYTES,
    // Entry/lock result, guard plus move, host/reader/tensor and header borrows.
    crate::original_import::owner_lock_result_bytes::<LegacyCompanion>(),
    size_of::<Result<LegacyReaderInspection<'static>,Error>>(),
    layout_mul(2,crate::original_import::owner_guard_bytes::<LegacyCompanion>()),
    size_of::<&'static RawHost>(),size_of::<&'static RawReader>(),
    size_of::<&'static RawTensor<'static>>(),
    layout_mul(2,size_of::<&'static RawRegistration>()),
    size_of::<Result<&'static RawRegistration,Error>>(),
    size_of::<&'static RawPending>(),size_of::<&'static SourceHeaderEntry>(),
    size_of::<&'static OriginalSourcePlan>(),
    size_of::<&'static OwnedExternalCharge>(),
    // Quote arguments, plan/premise borrows, counts, returned and moved quotes.
    size_of::<RawGraph>(),size_of::<OriginalOperationKey>(),
    size_of::<&'static OriginalOperationKey>(),
    size_of::<&'static pllm_models::DecoderPlan>(),
    size_of::<&'static TrustedRawPremise>(),
    size_of::<Result<&'static TrustedRawPremise,Error>>(),
    layout_mul(3,size_of::<PrimitiveQuote>()),
    layout_mul(2,size_of::<Result<PrimitiveQuote,Error>>()),
    layout_mul(3,size_of::<usize>()),size_of::<[usize;4]>(),
    size_of::<std::array::IntoIter<usize,4>>(),
    // Sixteen checked-usize logical slots: 3 products, 4 fold steps,
    // doubling, include's byte add, 2 admission peak adds, and 5 overlapping
    // operand/result moves across quote/include/admit_reader. Each slot reserves
    // scalar + checked Option + mapped Result (not merely Error's tag size).
    layout_mul(16,size_of::<usize>()),layout_mul(16,size_of::<Option<usize>>()),
    layout_mul(16,size_of::<Result<usize,Error>>()),
    layout_mul(4,size_of::<u64>()),layout_mul(4,size_of::<Option<u64>>()),
    layout_mul(4,size_of::<Result<u64,Error>>()),
    size_of::<Result<u64,std::num::TryFromIntError>>(), // quote conversion before map_err
    // Bootstrap and demand admission args/results, peak check and charge move.
    layout_mul(2,size_of::<Result<(),Error>>()),
    layout_mul(2,size_of::<OwnedExternalCharge>()),
    layout_mul(2,size_of::<Result<OwnedExternalCharge,Error>>()),
    // Early returns exist BEFORE per-call admission; do not fund them only with
    // the eventual successful reader/tensor/window charge. Full result layouts.
    size_of::<Result<RawReader,Error>>(),size_of::<Result<RawTensor<'static>,Error>>(),
    // Helper and wrapper error results must BOTH remain funded after the
    // per-call demand charge is gone. Retained on original collection_charge.
    layout_mul(2,size_of::<Result<RawWindow<'static,'static>,Error>>()),
]);

// Approved logical events, NOT machine instructions. Positive admission attempt
// is one event, including this fixed positive check; arbitrary zero calls fail.
// Qp=23: 3 count reads, graph selection, premise check, 3 products, 4 stores,
// 4 fold adds, doubling, conversion, controls add, 2 demand adds, capacity check,
// result publication. Control-byte conversion above is compile-time only.
// Qw=6: premise check, tensor count, product, add, conversion, publication.
// Claim/read use const layouts: no runtime quotation traversal to invent.
const PRIMITIVE_BOOTSTRAP_WORK: u64 = 24;
const WEIGHT_BOOTSTRAP_WORK: u64 = 7;
const CLAIM_BOOTSTRAP_WORK: u64 = 1;
const READ_BOOTSTRAP_WORK: u64 = 1;
fn prepay_reader_bootstrap(payload: &RawRegistration, work: u64) -> Result<(),Error> {
    if work==0 { return Err(Error::Bounds); }
    let header=payload.final_custody;
    // Existing bounded original-counter transition is the trusted base. It
    // uses the genuine retained controller directly, without host lock reentry,
    // allocation, inventory traversal or callback. Successful debits stay spent.
    // Ledger overflow/exhaustion burns siblings; counter/controller precondition
    // errors precede that burn. Late reader-local errors do NOT abandon source.
    header.original.prepay_primitive_work(&header.controller,work).map_err(|_|Error::Bounds)
}

// Post-registration work is NOT drawn from the exhausted registration quote.
// Reserve against the actual original counter and debit the actual original
// ledger before any search, read, zero-fill, copy or destination publication.
fn admit_reader(payload: &RawRegistration, bytes: usize, work: u64) -> Result<OwnedExternalCharge,Error> {
    let header=payload.final_custody;
    header.original.prepay_primitive_work(&header.controller,work).map_err(|_|Error::Bounds)?;
    let peak=plus(header.root.budget().used_bytes(),plus(bytes,size_of::<OwnedExternalCharge>())?)?;
    if peak>MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
    header.root.budget().admit_peak(peak).map_err(|_|Error::Bounds)?;
    header.root.charge_external(bytes).map_err(|_|Error::Bounds)
}

// Original-admission slice: private DEMAND and immutable owner-derived identity,
// not a numeric profile, source constructor or detached reservation authority.
#[derive(Clone, Copy)]
struct PrimitiveQuote { work: u64, resident_bytes: usize }
impl PrimitiveQuote {
    fn checked(work: u64, resident_bytes: usize) -> Result<Self,Error> {
        if resident_bytes>MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
        Ok(Self {work,resident_bytes})
    }
    fn include(self, work: u64, bytes: usize) -> Result<Self,Error> {
        Self::checked(self.work.checked_add(work).ok_or(Error::Bounds)?,plus(self.resident_bytes,bytes)?)
    }
}
struct OriginalOperationKey { graph: RawGraph, operation: usize, tensor: usize }

fn primitive_admission_quote(payload: &RawRegistration, key: &OriginalOperationKey,
    demand: PrimitiveQuote) -> Result<PrimitiveQuote,Error> {
    #[cfg(test)]
    reader_probe(0);
    let plan=payload.final_custody.original.plan();
    let operations=match key.graph { RawGraph::Prefill=>plan.prefill.operations.len(),
        RawGraph::Decode=>plan.decode.operations.len() };
    let premise=&payload.physical.inventory;
    // Counts only, not traversals. Covers owner validation AND concrete lookup
    // revalidation, complete bounded inventory/backing scans and cleanup. Work
    // is logical original-ledger work, not measured native CPU instructions.
    let visits=[mul(operations,4*NAME+64)?,mul(premise.tensors.len(),NAME+1)?,
        mul(payload.physical.files.len(),64)?,1024].into_iter().try_fold(0,plus)?;
    let work=u64::try_from(mul(2,visits)?).map_err(|_|Error::Bounds)?;
    let controls=PRIMITIVE_CONTROL_BYTES;
    let work=work.checked_add(PRIMITIVE_CONTROL_WORK).ok_or(Error::Bounds)?;
    demand.include(work,controls)
}

// Owner-INTERNAL only. The charge is immediately enclosed with the concrete
// producer; no callable path exports/re-attaches it as source authority.
fn admit_primitive(reader: &RawReader, key: &OriginalOperationKey,
    demand: PrimitiveQuote) -> Result<OwnedExternalCharge,Error> {
    let operation=reader.begin_operation()?;
    let charge={
    let inspection=operation.inspect()?;
    let payload=inspection.parts();
    prepay_reader_bootstrap(&payload,PRIMITIVE_BOOTSTRAP_WORK)?;
    let quote=primitive_admission_quote(&payload,key,demand)?;
    // Work -> original peak/cap -> original charge, BEFORE semantic traversal.
    let charge=admit_reader(&payload,quote.resident_bytes,quote.work)?;
    let name=original_weight(&payload,key.graph,key.operation)?;
    let premise=&payload.physical.inventory;
    let selected=premise.tensors.iter().position(|t|t.name==name).ok_or(Error::Binding)?;
    if selected!=key.tensor || premise.tensors.get(key.tensor).ok_or(Error::Binding)?.rank!=2
        || payload.physical.files.len()!=premise.files.len() { return Err(Error::Binding); }
    for (backing,expected) in payload.physical.files.iter().zip(&premise.files) {
        let original=backing.original.upgrade().ok_or(Error::Binding)?;
        let file=backing.file.as_ref().ok_or(Error::Binding)?;
        if !Arc::ptr_eq(&original,file) || file.size()!=expected.size { return Err(Error::Binding); }
    }
    let expected=&premise.tensors[key.tensor];
    let file=payload.physical.files.get(expected.file).and_then(|b|b.file.as_ref()).ok_or(Error::Binding)?;
    // This actual 8-byte header read (one call + eight bytes) is included in
    // the existing 1024 validation allowance; bootstrap never replaces it.
    let start=data_start(file)?;
    let begin=start.checked_add(expected.begin).ok_or(Error::Bounds)?;
    let end=start.checked_add(expected.end).ok_or(Error::Bounds)?;
    if begin>=end || end>file.size() { return Err(Error::Bounds); }
    charge};
    operation.commit()?;
    Ok(charge)
}

fn original_weight<'p>(payload: &'p RawRegistration<'_>, graph: RawGraph, operation: usize) -> Result<&'p str,Error> {
    #[cfg(test)]
    reader_probe(2);
    check_legacy_parts(payload.physical,payload.companion,payload.final_custody)?;
    let plan=payload.final_custody.original.plan();
    let graph=match graph { RawGraph::Prefill=>&plan.prefill, RawGraph::Decode=>&plan.decode };
    let op=graph.operations.get(operation).ok_or(Error::Binding)?;
    if !matches!(op.operator,pllm_models::ModelOperator::TokenLookup
        | pllm_models::ModelOperator::Linear | pllm_models::ModelOperator::OutputHead) {
        return Err(Error::Binding);
    }
    op.attributes.get("weight").and_then(|s|s.as_str()).ok_or(Error::Binding)
}

impl RawReader {
    fn prepay_bootstrap(&self,work:u64)->Result<(),Error> {self.inner.prepay_reader_bootstrap(work).map_err(Error::from)}
    fn inspect_idle(&self)->Result<LegacyReaderInspection<'_>,Error> {
        let inspection=self.inner.inspect_idle()?;
        check_legacy_reader(&inspection.parts())?;Ok(inspection)
    }
    fn begin_operation(&self)->Result<LegacyReaderOperation<'_>,Error> {
        let inspection=self.inspect_idle()?;
        Ok(LegacyReaderOperation {inner:inspection.begin_operation()?})
    }
    pub(in crate::replicated_decoder) fn weight(&self, graph: RawGraph, operation: usize) -> Result<RawTensor<'_>,Error> {
        let token=self.begin_operation()?;
        let (tensor,shape,charge)={
        let inspection=token.inspect()?;
        let payload=inspection.parts();
        prepay_reader_bootstrap(&payload,WEIGHT_BOOTSTRAP_WORK)?;
        #[cfg(test)]
        reader_probe(1);
        #[cfg(test)]
        if WEIGHT_QUOTE_FAULT.with(|fault|fault.get()) {return Err(Error::Bounds);}
        let count=payload.physical.inventory.tensors.len();
        // Scan at most the full sealed inventory, including long equal prefixes.
        let work=u64::try_from(plus(mul(count,NAME+1)?,128)?).map_err(|_|Error::Bounds)?;
        let charge=admit_reader(&payload,TENSOR_CONTROL_BYTES,work)?;
        let name=original_weight(&payload,graph,operation)?;
        let tensors=&payload.physical.inventory.tensors;
        let tensor=tensors.iter().position(|t|t.name==name).ok_or(Error::Binding)?;
        let expected=&tensors[tensor];
        if expected.rank!=2 { return Err(Error::Shape); }
        let shape=expected.shape;
        (tensor,shape,charge)};
        token.commit()?;
        Ok(RawTensor {reader:self,graph,operation,tensor,shape,charge})
    }
}

impl<'r> RawTensor<'r> {
    pub(in crate::replicated_decoder) fn shape(&self) -> [usize;2] { self.shape }

    pub(in crate::replicated_decoder) fn read(&self, offset: u64, len: usize) -> Result<RawWindow<'_, 'r>,Error> {
        let operation=self.reader.begin_operation()?;
        let window={
        let inspection=operation.inspect()?;
        let payload=inspection.parts();
        prepay_reader_bootstrap(&payload,READ_BOOTSTRAP_WORK)?;
        // Full fixed window zero-fill, payload I/O, result/move overlap and full
        // Drop wipe are paid even on a late invalid extent or failed final read.
        let charge=admit_reader(&payload,raw_window_bytes()?,RAW_WINDOW_WORK)?;
        let args=LockedReadArgs {payload:&payload,source:self,offset,len,charge};
        read_window_locked(args)?};
        operation.commit()?;Ok(window)
    }
}


// Internal precondition-bearing mechanism, NOT a capability or authority token.
// These are logical custody/funding preconditions, NOT Rust memory-safety rules:
// the actual original source-root lock is held; payload, source and charge share
// that original custody; prior reader failure was rejected, the entry latch was
// set, and bootstrap plus full demand admission were paid. The sole production
// caller derives payload from source.reader.root while holding that lock and
// admits the charge against the same original payload before constructing args.
// Independent fields do NOT authenticate each other. Arbitrary future mismatched
// args are NOT promised to refuse. Another caller requires a separately reviewed
// original-lock/admission/matching/publication transaction. Nothing is exported
// to sibling modules of raw_owner. No lock, debit, or latch publication here.
struct LockedReadArgs<'p,'t,'r> {
    payload: &'p RawRegistration<'p>,
    source: &'t RawTensor<'r>,
    offset: u64,
    len: usize,
    charge: OwnedExternalCharge,
}
fn read_window_locked<'p,'t,'r>(args: LockedReadArgs<'p,'t,'r>) -> Result<RawWindow<'t,'r>,Error> {
    let LockedReadArgs {payload,source,offset,len,charge}=args;
    if len==0 || len>FRAME { return Err(Error::Bounds); }
    let name=original_weight(payload,source.graph,source.operation)?;
    let expected=payload.physical.inventory.tensors.get(source.tensor).ok_or(Error::Binding)?;
    if expected.name!=name || expected.rank!=2 || expected.shape!=source.shape { return Err(Error::Binding); }
    let backing=payload.physical.files.get(expected.file).ok_or(Error::Binding)?;
    let original=backing.original.upgrade().ok_or(Error::Binding)?;
    let file=backing.file.as_ref().ok_or(Error::Binding)?;
    if !Arc::ptr_eq(&original,file) { return Err(Error::Binding); }
    let relative_end=offset.checked_add(len as u64).ok_or(Error::Bounds)?;
    let extent=expected.end.checked_sub(expected.begin).ok_or(Error::Bounds)?;
    if relative_end>extent { return Err(Error::Bounds); }
    // Actual header read: one call + eight bytes within the existing
    // NAME+256 validation allowance, separate from payload I/O/zero/wipe.
    let begin=data_start(file)?.checked_add(expected.begin)
        .and_then(|n|n.checked_add(offset)).ok_or(Error::Bounds)?;
    if begin.checked_add(len as u64).is_none_or(|end|end>file.size()) { return Err(Error::Bounds); }
    let mut window=RawWindow {source,bytes:[0;FRAME],len,charge};
    #[cfg(test)]
    WINDOW_FACTORIES.with(|n|n.set(n.get()+1));
    #[cfg(test)]
    {
        reader_probe(4); // actual payload-read call path, not publication
        if READER_IO_FAULT.with(|n|n.get())==Some(1) {
            window.bytes[0]=0xa5; // simulate a partially filled failed read
            return Err(Error::Binding);
        }
    }
    match file.read_unformatted(begin,&mut window.bytes[..len]) {
        Ok(())=>{},
        Err(error)=>{ drop(error); return Err(Error::Binding); }
    }
    Ok(window)
}

impl Drop for RawTensor<'_> {
    fn drop(&mut self) {
        // Explicit Drop keeps the reader borrow live through destruction (drop
        // checking), even when this tensor will perform no further reads. Its
        // reservation drops afterwards; there is no detached payload to erase.
    }
}

impl RawWindow<'_, '_> {
    /// Borrowed numeric representation only. Cannot mint a producer or replace
    /// this window's original operation/source custody in any downstream API.
    pub(in crate::replicated_decoder) fn bytes(&self) -> &[u8] { &self.bytes[..self.len] }
}
impl Drop for RawWindow<'_, '_> {
    fn drop(&mut self) {
        self.bytes.fill(0);
        #[cfg(test)]
        WINDOW_DROP.with(|s|s.set(Some((self.bytes.iter().all(|b|*b==0),self.charge.budget().used_bytes()))));
    }
}

// Fixed-capacity window, result and move slots are charged in full, not len.
// Old returned windows retain their own charges throughout the next read.
// Four added logical events: construct args, transfer args, invoke kernel,
// forward result. Bootstrap remains one positive attempt, not this demand.
const RAW_WINDOW_WORK: u64 = layout_work(layout_sum([layout_mul(8,FRAME),NAME,256,4]));
const RAW_WINDOW_BYTES: usize = layout_sum([
    layout_mul(3,size_of::<RawWindow<'static,'static>>()),
    layout_mul(2,size_of::<Result<RawWindow<'static,'static>,Error>>()),
    crate::original_import::owner_guard_bytes::<LegacyCompanion>(),
    size_of::<[u8;8]>(),layout_mul(2,size_of::<Arc<PublicFile>>()),
    layout_mul(4,size_of::<u64>()),
    // Demand owns both concrete argument move slots and one additional full
    // result slot. Original Cw above is unchanged; old windows stay charged.
    layout_mul(2,size_of::<LockedReadArgs<'static,'static,'static>>()),
    size_of::<Result<RawWindow<'static,'static>,Error>>(),
]);
fn raw_window_bytes() -> Result<usize,Error> { Ok(RAW_WINDOW_BYTES) }

fn host_control_bytes() -> Result<usize, Error> {
    fn arc_bytes<T>() -> Result<usize, Error> {
        let (layout, _) = std::alloc::Layout::new::<[std::sync::atomic::AtomicUsize; 2]>()
            .extend(std::alloc::Layout::new::<T>()).map_err(|_| Error::Bounds)?;
        Ok(layout.pad_to_align().size())
    }
    // Named stack-to-owner move overlap, plus the actual Arc allocations and
    // whole-header custody handles. No anonymous capacity padding.
    [mul(2, size_of::<LegacyPayload>())?, mul(2, crate::original_import::owner_state_bytes::<LegacyCompanion>())?,
        mul(2, size_of::<RawHost>())?, mul(2, size_of::<RawPending>())?,
        mul(2, crate::original_import::owner_guard_bytes::<LegacyCompanion>())?,
        mul(2, size_of::<Result<RetirementReadiness,Error>>())?,
        arc_bytes::<RootedRawHost>()?]
        .into_iter().try_fold(0, plus)
}

#[cfg(feature = "lifecycle-test-support")]
const LIFECYCLE_OBSERVATIONS: usize = 128;
#[cfg(feature = "lifecycle-test-support")]
// Four ten-scalar snapshot moves, three digest moves, fixed lock/control work.
const LIFECYCLE_OBSERVATION_WORK: usize = 4 * 10 + 3 * 32 + 64;
#[cfg(feature = "lifecycle-test-support")]
const LIFECYCLE_CHUNKS: usize = 3 * (JSON_BYTES / 17 + 1);

#[cfg(feature = "lifecycle-test-support")]
fn lifecycle_storage_bytes() -> Result<usize, Error> {
    use crate::replicated_decoder::source::Publisher;
    // The real feature-enabled Publisher layout includes Option<RawReader>,
    // with compiler-selected padding/alignment. Named value/result/move slots;
    // no assumed CPython/PyCell layout or allocator/RSS claim. RawRegistration
    // and RawHostState's new inline fields also enter host_control_bytes above.
    [mul(3, std::alloc::Layout::new::<Publisher>().pad_to_align().size())?,
        mul(2, std::alloc::Layout::new::<Option<Publisher>>().pad_to_align().size())?,
        mul(2, size_of::<Result<Publisher, String>>())?,
        mul(4, size_of::<[usize; 10]>())?,
        mul(2, size_of::<Result<[usize; 10], Error>>())?,
        mul(3, plus(size_of::<(String, Vec<u8>)>(), plus(NAME, JSON_BYTES)?)?)?,
        mul(3, size_of::<Vec<(String, Vec<u8>)>>())?,
        mul(3, size_of::<[u8; 17]>())?,
        mul(2, size_of::<Result<([u8; 17], usize), Error>>())?,
        mul(3, size_of::<(u64, [u8; 32], usize)>())?,
        mul(2, size_of::<Result<(u64, [u8; 32], usize), Error>>())?]
        .into_iter().try_fold(0, plus)
}

impl RawHost {
    pub(in crate::replicated_decoder) fn prepare(header: RawPending) -> Result<Self, Error> {
        header.check()?;
        let payload=assemble_original_payload(header.preparation)?;
        #[cfg(not(feature="lifecycle-test-support"))]
        let root=LegacyRoot::publish(payload);
        #[cfg(feature="lifecycle-test-support")]
        let root=LegacyRoot::publish_observed(payload,crate::original_import::ObservationLimits {
            observations:LIFECYCLE_OBSERVATIONS,fixture_chunks:LIFECYCLE_CHUNKS});
        Ok(Self {root})
    }

    #[cfg(feature = "lifecycle-test-support")]
    pub(in crate::replicated_decoder) fn test_fixture() -> Result<Self, Error> {
        // External synthetic trust construction, not candidate-derived approval.
        // All exact lengths, digests, descriptors and D31 premises freeze here,
        // before prepare and before Python can append its first candidate byte.
        let fixture = raw_fixture::Fixture::try_positive(raw_fixture::CONFIG,false)?;
        if fixture.files.len() != 3 || fixture.files.capacity() != 3
            || fixture.tensors.len() > 64
            || fixture.files.iter().any(|(name, bytes)| name.capacity() > NAME || bytes.capacity() > JSON_BYTES)
        { return Err(Error::Bounds); }
        Self::prepare(fixture.header_result()?)
    }

    #[cfg(feature = "lifecycle-test-support")]
    pub(in crate::replicated_decoder) fn test_maverick_fixture(selected: [u8; 32]) -> Result<Self, Error> {
        Self::prepare(raw_fixture::Fixture::tile_pending(selected)?)
    }

    #[cfg(feature = "lifecycle-test-support")]
    pub(in crate::replicated_decoder) fn test_maverick_tile(
        &self, selected: [u8; 32], late_fault: bool,
    ) -> Result<Option<[[i64; 64]; 2]>, Error> {
        let reader = self.claim_reader()?;
        let operation = {
            let inspection = reader.inspect_idle()?;
            let parts = inspection.parts();
            if parts.physical.inventory.approved_lock() != selected
                || !parts.companion.fixture.as_ref().is_some_and(raw_fixture::Fixture::is_tile_fixture)
            {
                return Err(Error::Binding);
            }
            let operations = &parts.final_custody.original.plan().prefill.operations;
            let work = mul(operations.len(), NAME + 64)?;
            prepay_reader_bootstrap(&parts, u64::try_from(work).map_err(|_| Error::Bounds)?)?;
            // Fixed identity of the one generated fixture; not a model adapter.
            operations.iter().position(|op| {
                op.operator == pllm_models::ModelOperator::Linear
                    && op.attributes.get("weight").and_then(|name| name.as_str())
                        == Some("model.layers.0.self_attn.q_proj.weight")
            }).ok_or(Error::Binding)?
        };
        use maverick_source_catalog::tile_pair::PairError;
        match maverick_source_catalog::tile_pair::projection::bf16_projection::qualify_generated_tile(
            &reader, selected, operation, late_fault,
        ) {
            Ok(dots) => Ok(Some(dots)),
            // This fixture's local flag can only be set after the lift.
            Err(PairError::Cancelled) if late_fault => Ok(None),
            Err(PairError::Source(error)) => Err(error),
            Err(_) => Err(Error::Binding),
        }
    }

    #[cfg(feature = "lifecycle-test-support")]
    pub(in crate::replicated_decoder) fn test_snapshot(&self) -> Result<[usize; 10], Error> {
        let inspection=self.root.observe_host()?;
        let (used, collection, reader, files, descriptors) = match inspection.optional_parts() {
            Some(p) => (p.final_custody.root.budget().used_bytes(), p.final_custody.collection_charge.charged_bytes(),
                p.companion.reader_charge.as_ref().map_or(0, |c| c.charged_bytes()), p.physical.files.len(),
                p.physical.inventory.tensors.len()),
            None => (0, 0, 0, 0, 0),
        };
        let [stage,live,attempted,reserved,retained,_]=inspection.observations();
        Ok([stage,used,collection,reader,files,live,reserved,attempted,retained,descriptors])
    }

    #[cfg(feature = "lifecycle-test-support")]
    pub(in crate::replicated_decoder) fn test_inventory(&self, file: usize) -> Result<(u64, [u8; 32], usize), Error> {
        let inspection=self.root.observe_host()?;
        let p=inspection.optional_parts().ok_or(Error::Retired)?;
        let premise=&p.physical.inventory;
        let f = premise.files.get(file).ok_or(Error::Bounds)?;
        Ok((f.size, f.digest, premise.tensors.len()))
    }

    #[cfg(feature = "lifecycle-test-support")]
    pub(in crate::replicated_decoder) fn test_chunk(&self, file: usize, offset: usize) -> Result<([u8; 17], usize), Error> {
        let inspection=self.root.observe_chunk()?;
        let p=inspection.parts();
        let files = &p.companion.fixture.as_ref().ok_or(Error::Binding)?.files;
        let bytes = &files.get(file).ok_or(Error::Bounds)?.1;
        let remaining = bytes.get(offset..).ok_or(Error::Bounds)?;
        let n = remaining.len().min(17);
        let mut chunk = [0; 17]; chunk[..n].copy_from_slice(&remaining[..n]);
        Ok((chunk, n))
    }

    pub(in crate::replicated_decoder) fn disk_bytes(&self) -> Result<usize, Error> {
        let inspection=self.root.inspect_host()?;
        inspection.parts().physical.inventory.files.iter()
            .try_fold(0, |n, file| plus(n, usize::try_from(file.size).map_err(|_| Error::Bounds)?))
    }

    pub(in crate::replicated_decoder) fn disk_directory(&self) -> Result<&'static std::path::Path, Error> {
        let _inspection=self.root.inspect_host()?;
        snapshot_directory::parent()
    }

    pub(in crate::replicated_decoder) fn start(&self, device: u64) -> Result<(), Error> {
        let mut attempt=self.root.begin_start()?;
        {
            let (physical,companion,final_custody)=attempt.parts();
            check_legacy_parts(physical,companion,final_custody)?;
            companion.concrete_directory.as_ref().ok_or(Error::Binding)?.start(device)?;
        }
        attempt.commit_started().map_err(Error::from)
    }

    pub(in crate::replicated_decoder) fn append(&self, file: usize, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        let mut attempt=self.root.begin_ingestion()?;
        {let parts=attempt.inspect();check_legacy_parts(parts.physical,parts.companion,parts.final_custody)?;}
        attempt.parts().0.append(file,offset,bytes)?;
        attempt.commit().map_err(Error::from)
    }

    // Also lets unit fixtures borrow generated bytes under this SAME mutex and
    // covering header. No payload escapes while another handle could retire it.
    #[cfg(any(test,feature="lifecycle-test-support"))]
    fn append_fixture_slice(&self,file:usize,offset:usize,len:usize)->Result<(),Error> {
        let mut attempt=self.root.begin_ingestion()?;
        {let parts=attempt.inspect();check_legacy_parts(parts.physical,parts.companion,parts.final_custody)?;}
        {
            let (mut appender,companion,_)=attempt.parts();
            let bytes=&companion.fixture.as_ref().ok_or(Error::Binding)?.files.get(file).ok_or(Error::Bounds)?.1;
            let end=offset.checked_add(len).ok_or(Error::Bounds)?;
            appender.append(file,offset as u64,bytes.get(offset..end).ok_or(Error::Bounds)?)?;
        }
        attempt.commit().map_err(Error::from)
    }

    pub(in crate::replicated_decoder) fn finish(&self) -> Result<(), Error> {
        LegacyFinishAttempt {inspection:self.root.finish_physical()?}.complete()
    }

    pub(in crate::replicated_decoder) fn claim_reader(&self) -> Result<RawReader,Error> {
        let mut claim=self.root.inspect_claim()?;
        if claim.parts().1.sealed.is_none() {return Err(Error::Retired);}
        let mut admission=claim.begin_admission();
        {
            let (physical,companion,final_custody)=admission.parts();
            let parts=RawRegistration {physical,companion:&*companion,final_custody};
            prepay_reader_bootstrap(&parts,CLAIM_BOOTSTRAP_WORK)?;
            let charge=admit_reader(&parts,reader_control_bytes()?,READER_CLAIM_WORK)?;
            check_legacy_parts(physical,companion,final_custody)?;
            companion.reader_charge=Some(charge);
        }
        #[cfg(test)]
        READER_FACTORIES.with(|n|n.set(n.get()+1));
        Ok(RawReader {inner:admission.claim()})
    }

    pub(in crate::replicated_decoder) fn begin_retire(&self) -> Result<RetirementReadiness,Error> {
        Ok(if self.root.begin_retire()? {RetirementReadiness::Ready}else{RetirementReadiness::Busy})
    }

    pub(in crate::replicated_decoder) fn retire(&self) -> Result<(), Error> {
        match self.root.inspect_retirement()? {
            crate::original_import::RetirementAttempt::Retired=>Ok(()),
            crate::original_import::RetirementAttempt::Active(mut attempt)=>{
                // Shared owner has dropped writer FIRST and cleared files;
                // inventory, canonical location, C and final guards stay rooted.
                attempt.companion().concrete_directory.as_ref().ok_or(Error::Binding)?.retire()?;
                attempt.commit_retired();Ok(())
            }
        }
    }

    pub(in crate::replicated_decoder) fn release_final_charges(&self) -> Result<(), Error> {
        self.root.release_final_charges().map_err(Error::from)
    }
}
#[cfg(test)]
use crate::original_import::test_support::WRITER_FACTORIES;
#[cfg(test)]
thread_local! { static READER_FACTORIES:std::cell::Cell<usize>=const {std::cell::Cell::new(0)}; }
#[cfg(test)]
thread_local! { static WINDOW_FACTORIES:std::cell::Cell<usize>=const {std::cell::Cell::new(0)}; }
#[cfg(test)]
thread_local! { static WINDOW_DROP:std::cell::Cell<Option<(bool,usize)>>=const {std::cell::Cell::new(None)}; }
fn public_arc_bytes() -> Result<usize, Error> {
    let (layout,_) = std::alloc::Layout::new::<[std::sync::atomic::AtomicUsize;2]>()
        .extend(std::alloc::Layout::new::<PublicFile>()).map_err(|_| Error::Bounds)?;
    Ok(layout.pad_to_align().size())
}
fn mul(a: usize, b: usize) -> Result<usize, Error> { a.checked_mul(b).ok_or(Error::Bounds) }
fn exact_vec<T>(n: usize) -> Result<Vec<T>, Error> {
    #[cfg(test)]
    {
        reader_probe(5); // actual allocation call path, before Vec::try_reserve
        if READER_ALLOC_FAULT.with(|n|n.get()) { return Err(Error::Allocation); }
    }
    let mut v = Vec::new(); v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    if v.capacity()!=n { return Err(Error::Bounds); } Ok(v)
}
fn valid_name(s: &str) -> bool { !s.is_empty() && s.len()<=NAME && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)) }
fn copy_text(s: &str) -> Result<String, Error> {
    let mut v = String::new(); v.try_reserve_exact(s.len()).map_err(|_| Error::Allocation)?;
    if v.capacity()!=s.len() { return Err(Error::Bounds); } v.push_str(s); Ok(v)
}
fn semantic_identity(plan: &pllm_models::DecoderPlan) -> Result<[u8;32], Error> {
    crate::original_import::semantic_identity(plan).map_err(Error::from)
}
fn semantic_weight(header: &SourceHeaderEntry, operator: pllm_models::ModelOperator) -> Result<&str, Error> {
    semantic_weight_from_original(&header.original,operator)
}
fn semantic_weight_from_original(original:&OriginalSourcePlan,operator:pllm_models::ModelOperator)->Result<&str,Error> {
    original.plan().prefill.operations.iter().find(|o| o.operator==operator)
        .and_then(|o| o.attributes.get("weight")).and_then(|s| s.as_str()).ok_or(Error::Binding)
}
fn parse_borrowed_configuration(header: &mut SourceHeaderEntry) -> Result<OwnedCharged<json::ImportedValue>, Error> {
    // Existing admitted JSON owner; its additional charge overlaps collection.
    // Prepay its complete existing work cap on the ORIGINAL ledger as well.
    header.admit_collection(0, header.collection_charge.payload_bytes(), 1_000_000_000)?;
    let mut bytes=exact_vec(header.original.raw_configuration().len())?;
    bytes.extend_from_slice(header.original.raw_configuration());
    import_raw_json(header,bytes)
}

/// Reuse C9 quote/construct unchanged, retaining its original source owner and
/// guards. Check the actual quoted old/new peak against the unchanged program
/// cap BEFORE its factories, in addition to the original-counter work prepay.
fn import_raw_json(header: &SourceHeaderEntry, bytes: Vec<u8>) -> Result<OwnedCharged<json::ImportedValue>, Error> {
    crate::original_import::import_json(&header.root,&physical_json_bounds(),bytes).map_err(Error::from)
}

fn physical_json_bounds() -> crate::original_import::PhysicalJsonBounds {
    crate::original_import::PhysicalJsonBounds {limits:json_limits(),max_program_bytes:MAX_PROGRAM_BYTES,max_window_bytes:JSON_BYTES}
}

// C9 JSON intentionally has last-value-wins duplicate semantics. Keep that
// existing API unchanged. This raw consumer additionally compares the number of
// source ':' tokens outside strings against ALL retained object members. Any
// duplicate discards at least one member/subtree, so counts differ, even for
// escaped equivalent keys or duplicates nested in arrays. Syntax is C9's job.
fn source_members(bytes: &[u8]) -> usize {
    crate::original_import::source_members(bytes)
}
fn retained_members(value: &serde_json::Value) -> usize {
    crate::original_import::retained_members(value)
}
fn data_start(file: &PublicFile) -> Result<u64, Error> {
    data_start_into(file,&mut [0;8])
}
fn data_start_into(file: &PublicFile, bytes: &mut [u8;8]) -> Result<u64, Error> {
    crate::original_import::data_start_into(file,bytes,JSON_BYTES).map_err(Error::from)
}
fn validate_numeric_inventory(original:&OriginalSourcePlan,p:&CheckedInventory,files:&[RawBacking])->Result<(),Error> {
    let mut frame = [0u8;FRAME];
    // Full finite/scale/Q8 validation, not just the subsequently selected range.
    let mut workspace = SourceDecodeWorkspace::new();
    for tensor in &p.tensors {
        let file = &files[tensor.file]; let start = data_start(file)?;
        let offset = start.checked_add(tensor.begin).ok_or(Error::Bounds)?;
        let end = start.checked_add(tensor.end).ok_or(Error::Bounds)?;
        let Some(index) = tensor.scale_index else {
            // Reuse the already prepaid tied-head frame. The inventory proved
            // exact scalar widths and contiguous extents before this pass.
            let width = tensor.width() as usize;
            if (end - offset) % width as u64 != 0 {
                return Err(Error::Binding);
            }
            let mut position = offset;
            while position < end {
                let len = (end - position).min(FRAME as u64) as usize;
                let bytes = &mut frame[..len];
                #[cfg(test)]
                UNSCALED_SCAN_READS.with(|reads| reads.set(reads.get() + 1));
                file.read_unformatted(position, bytes).map_err(|_| Error::Binding)?;
                for scalar in bytes.chunks_exact(width) {
                    let value = raw::decode_finite(tensor.dtype, scalar, &mut workspace)
                        .map_err(|_| Error::Binding)?;
                    raw::q8(value).map_err(|_| Error::Binding)?;
                }
                position += len as u64;
            }
            continue;
        };
        let scale = p.tensors.get(index).ok_or(Error::Binding)?;
        for coordinate in 0..tensor.elements()? {
            let mut bytes = [0;4];
            let offset = offset.checked_add((coordinate as u64).checked_mul(tensor.width()).ok_or(Error::Bounds)?).ok_or(Error::Bounds)?;
            file.read(offset,&mut bytes[..tensor.width() as usize]).map_err(|_| Error::Binding)?;
            let tile = raw::block128_scale_index(tensor.shape[0],tensor.shape[1],coordinate/tensor.shape[1],coordinate%tensor.shape[1]).map_err(|_| Error::Shape)?;
            let mut scale_bytes=[0;2];
            let scale_offset=data_start(&files[scale.file])?.checked_add(scale.begin).and_then(|n| n.checked_add((tile as u64).checked_mul(2)?)).ok_or(Error::Bounds)?;
            files[scale.file].read(scale_offset,&mut scale_bytes).map_err(|_| Error::Binding)?;
            raw::positive_bf16_scale(&scale_bytes,&mut workspace).map_err(|_| Error::Binding)?;
            let value = raw::scaled_e4m3fn(bytes[0],scale_bytes).map_err(|_| Error::Binding)?;
            raw::q8(value).map_err(|_| Error::Binding)?;
        }
    }
    let head_name=semantic_weight_from_original(original,pllm_models::ModelOperator::OutputHead)?;
    let embedding_name=semantic_weight_from_original(original,pllm_models::ModelOperator::TokenLookup)?;
    let head=p.tensors.iter().find(|t| t.name==head_name).ok_or(Error::Binding)?;
    let embedding=p.tensors.iter().find(|t| t.name==embedding_name).ok_or(Error::Binding)?;
    if head.shape!=embedding.shape || head.rank!=2 || embedding.rank!=2 { return Err(Error::Shape); }
    let mut other=[0u8;FRAME];
    let count=head.end-head.begin;
    let (hs,es)=(data_start(&files[head.file])?,data_start(&files[embedding.file])?);
    let mut offset=0;
    while offset<count {
        let len=usize::try_from((count-offset).min(FRAME as u64)).map_err(|_| Error::Bounds)?;
        files[head.file].read(hs.checked_add(head.begin).and_then(|n| n.checked_add(offset)).ok_or(Error::Bounds)?,&mut frame[..len]).map_err(|_| Error::Binding)?;
        files[embedding.file].read(es.checked_add(embedding.begin).and_then(|n| n.checked_add(offset)).ok_or(Error::Bounds)?,&mut other[..len]).map_err(|_| Error::Binding)?;
        if frame[..len]!=other[..len] { return Err(Error::Binding); } offset+=len as u64;
    }
    Ok(())
}

#[cfg(test)]
#[path = "raw_owner_tests.rs"]
mod tests;
