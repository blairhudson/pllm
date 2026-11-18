//! Shared original-import custody. No decoder policy or execution authority.

use crate::verified_source::raw;
use crate::original_source::OriginalSourcePlan;
use crate::plan_input::json;
use pllm_core::public_file::PublicFile;
use pllm_core::public_file::{PublicFileWriter, SnapshotDirectory};
use pllm_garble::shared_allocation::{OwnedBudget, OwnedExternalCharge, OwnedCharged};
use pllm_models::bounded_canonical as canonical;
use pllm_types::bounded_canonical::{StreamFrame, StreamLimits};
use sha2::{Digest as _, Sha256};
use std::sync::{Arc, Weak};

pub(crate) const DESCRIPTORS: usize = 65536;

#[path = "replicated_decoder/host_source_config.rs"]
mod startup;
pub(crate) use startup::ApprovedSource;
pub use startup::{AbsentStartupSnapshot, StartupObservationUnavailable};

pub(crate) fn observe_absent_startup() -> Result<AbsentStartupSnapshot, StartupObservationUnavailable> {
    startup::observe_absent_startup()
}

pub(crate) fn initialize_from_startup() -> Result<(), &'static str> {
    startup::initialize_from_startup()
}

pub(crate) fn with_expected<T>(source: [u8; 32],
    callback: impl for<'a> FnOnce(Option<ApprovedSource<'a>>) -> Result<T, String>,
) -> Result<T, String> {
    startup::with_expected(source, callback)
}

#[cfg(any(test, feature = "lifecycle-test-support"))]
pub(crate) use startup::LocalStartup;
#[cfg(test)]
pub(crate) use startup::{LocalRecordGuard, LocalStats, RecordObservation, local_validation_work, local_scratch_bytes, local_validation_prefix};

/// Physical failures only. Consumers retain their own policy/error boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImportError {
    Bounds,
    Binding,
    Allocation,
    Retired,
    Busy,
}

fn add(a:usize,b:usize) -> Result<usize,ImportError> { a.checked_add(b).ok_or(ImportError::Bounds) }
fn mul(a:usize,b:usize) -> Result<usize,ImportError> { a.checked_mul(b).ok_or(ImportError::Bounds) }
fn exact_vec<T>(count:usize) -> Result<Vec<T>,ImportError> {
    #[cfg(test)] {
        test_support::reader_probe(5);
        if test_support::READER_ALLOC_FAULT.with(|n|n.get()) {return Err(ImportError::Allocation);}
    }
    let mut values=Vec::new();
    values.try_reserve_exact(count).map_err(|_|ImportError::Allocation)?;
    if values.capacity()!=count {return Err(ImportError::Bounds);}
    Ok(values)
}
fn copy_text(value:&str) -> Result<String,ImportError> {
    let mut text=String::new();
    text.try_reserve_exact(value.len()).map_err(|_|ImportError::Allocation)?;
    if text.capacity()!=value.len() {return Err(ImportError::Bounds);}
    text.push_str(value); Ok(text)
}

/// Exact factory semantics, not checkpoint identity or execution admission.
pub(crate) fn semantic_identity(plan:&pllm_models::DecoderPlan) -> Result<[u8;32],ImportError> {
    let limits=canonical::Limits {
        canonical:StreamLimits {max_nodes:1<<20,max_depth:16,max_bytes:1<<24,
            max_string_bytes:1024,max_key_bytes:1024,max_total_string_bytes:1<<20,
            max_work:1<<28,max_stack_bytes:std::mem::size_of::<[StreamFrame<'_>;16]>()},
        max_operations:DESCRIPTORS*2,max_states:DESCRIPTORS*4,max_inputs:DESCRIPTORS*16,
        max_rank:5,max_transformations:0,max_domain_bytes:pllm_models::DECODER_PLAN_SCHEMA_VERSION.len(),
    };
    canonical::bounded_plan_digest(plan,limits,&mut [StreamFrame::empty();16]).map_err(|_|ImportError::Binding)
}

pub(crate) struct InventoryItems {
    pub(crate) files:Vec<ExpectedFile>,
    pub(crate) tensors:Vec<ExpectedTensor>,
}
/// Only a real startup selection and its genuine factory/guards construct this
/// owner. The full operator lock is retained separately from architecture/config
/// agreement; future consumers must also bind their runtime source identity.
pub(crate) struct CheckedInventory {
    // Two real singleton allocations preserve the legacy two-Vec inline entry
    // layout. Raw admission pays both new allocations; ordinary None entries
    // gain neither storage nor a larger quotation. No padding/refund credit.
    items:Vec<InventoryItems>,
    approved_lock:Vec<[u8;32]>,
}
const _:()=assert!(std::mem::size_of::<CheckedInventory>()==std::mem::size_of::<InventoryItems>());
const _:()=assert!(std::mem::align_of::<CheckedInventory>()==std::mem::align_of::<InventoryItems>());
impl std::ops::Deref for CheckedInventory {
    type Target=InventoryItems;
    fn deref(&self) -> &InventoryItems { &self.items[0] }
}
impl CheckedInventory {
    pub(crate) fn approved_lock(&self) -> [u8;32] {self.approved_lock[0]}
    pub(crate) const fn selection_storage_bytes()->usize {
        match std::mem::size_of::<InventoryItems>().checked_add(std::mem::size_of::<[u8;32]>()) {
            Some(bytes)=>bytes,None=>panic!("selection storage overflow"),
        }
    }
    pub(crate) fn from_approved(expected:&ApprovedSource<'_>, original:&OriginalSourcePlan,
        controller:&OwnedExternalCharge, collection:&OwnedExternalCharge, root:&OwnedBudget,
        max_json_bytes:usize,
    ) -> Result<Self,ImportError> {
        if !std::ptr::eq(root.budget(),original.budget())
            || !controller.is_for(original.budget()) || !collection.is_for(original.budget())
            || expected.configuration()==[0;32] || expected.semantic()==[0;32]
            || expected.files().is_empty()
            || <[u8;32]>::from(Sha256::digest(original.raw_configuration()))!=expected.configuration()
            || expected.files()[0].2!=expected.configuration()
            || expected.files()[0].1!=original.raw_configuration().len() as u64
            || semantic_identity(original.plan())?!=expected.semantic() {return Err(ImportError::Binding);}
        let mut files=exact_vec(expected.files().len())?;
        let mut total=0usize;
        for (i,(name,size,digest)) in expected.files().iter().enumerate() {
            if i<2 && *size>max_json_bytes as u64 {return Err(ImportError::Bounds);}
            total=add(total,usize::try_from(*size).map_err(|_|ImportError::Bounds)?)?;
            files.push(ExpectedFile {name:copy_text(name)?,size:*size,digest:*digest});
        }
        let mut tensors:Vec<ExpectedTensor>=exact_vec(expected.tensors().len())?;
        for (i,(name,file,dtype,shape,begin,end,scale)) in expected.tensors().iter().enumerate() {
            let dtype=match *dtype {"F32"=>raw::RawScalarType::F32Le,"BF16"=>raw::RawScalarType::Bf16Le,
                "F8_E4M3"=>raw::RawScalarType::E4m3Fn,_=>return Err(ImportError::Binding)};
            if !(1..=2).contains(&shape.len()) || *file<2 || *file>=files.len() {return Err(ImportError::Binding);}
            let mut dimensions=[1;2]; dimensions[..shape.len()].copy_from_slice(shape);
            let tensor=ExpectedTensor {name:copy_text(name)?,file:*file,dtype,shape:dimensions,rank:shape.len(),
                begin:*begin,end:*end,scale:scale.map(copy_text).transpose()?,scale_index:None};
            let quote=raw::quote(dtype,tensor.elements()?,usize::MAX,usize::MAX).map_err(|_|ImportError::Bounds)?;
            if begin.checked_add(quote.source_bytes as u64)!=Some(*end) || *end>files[*file].size
                || *begin%tensor.width()!=0
                || (i>0 && (tensors[i-1].file>*file || (tensors[i-1].file==*file && tensors[i-1].end!=*begin)))
                || ((i==0 || tensors[i-1].file!=*file) && *begin!=0) {return Err(ImportError::Binding);}
            tensors.push(tensor);
        }
        for i in 0..tensors.len() {
            let index=tensors[i].scale.as_ref().map(|name|tensors.iter().position(|s|&s.name==name)
                .ok_or(ImportError::Binding)).transpose()?;
            tensors[i].scale_index=index;
        }
        let mut items=exact_vec(1)?;
        items.push(InventoryItems {files,tensors});
        let mut approved_lock=exact_vec(1)?;
        approved_lock.push(expected.selected_lock());
        Ok(Self {items,approved_lock})
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PhysicalJsonBounds {
    pub(crate) limits:json::Limits,
    pub(crate) max_program_bytes:usize,
    pub(crate) max_window_bytes:usize,
}

/// Declaration order is the custody contract, including preparation failures.
pub(crate) struct ImportPreparation<C> {
    pub(crate) inventory:CheckedInventory,
    pub(crate) companion:C,
    pub(crate) final_custody:RootFinalCustody,
}
pub(crate) struct ImportPhysical {
    pub(crate) inventory:CheckedInventory,
    pub(crate) writer:Option<PublicFileWriter>,
    pub(crate) files:Vec<RawBacking>,
    pub(crate) location:Arc<dyn SnapshotDirectory>,
    pub(crate) json_bounds:PhysicalJsonBounds,
    cursor:usize,
    offset:u64,
}
pub(crate) struct EmptyFileStorage {files:Vec<RawBacking>}
pub(crate) fn reserve_files(inventory:&CheckedInventory)->Result<EmptyFileStorage,ImportError> {
    Ok(EmptyFileStorage {files:exact_vec(inventory.files.len())?})
}
pub(crate) struct ImportPayload<C> {
    pub(crate) physical:ImportPhysical,
    pub(crate) companion:C,
    pub(crate) final_custody:RootFinalCustody,
}
pub(crate) struct RootFinalCustody {
    pub(crate) original:OriginalSourcePlan,
    #[cfg(test)] pub(crate) collection_drop_probe:Option<test_support::DropProbe>,
    pub(crate) collection_charge:OwnedExternalCharge,
    #[cfg(test)] pub(crate) collection_after_drop_probe:Option<test_support::DropProbe>,
    pub(crate) controller:OwnedExternalCharge,
    pub(crate) root:OwnedBudget,
}

pub(crate) fn source_members(bytes:&[u8]) -> usize {
    let (mut string,mut escape,mut count)=(false,false,0);
    for &b in bytes {
        if string {if escape {escape=false;} else if b==b'\\' {escape=true;} else if b==b'"' {string=false;}}
        else if b==b'"' {string=true;} else if b==b':' {count+=1;}
    } count
}
pub(crate) fn retained_members(value:&serde_json::Value) -> usize {
    match value {
        serde_json::Value::Object(object)=>object.len()+object.values().map(retained_members).sum::<usize>(),
        serde_json::Value::Array(array)=>array.iter().map(retained_members).sum(),_=>0,
    }
}
pub(crate) fn import_json(root:&OwnedBudget,bounds:&PhysicalJsonBounds,bytes:Vec<u8>)
    -> Result<OwnedCharged<json::ImportedValue>,ImportError> {
    let members=source_members(&bytes);
    let baseline=root.budget().used_bytes();
    let bootstrap=json::bootstrap_bytes().map_err(|_|ImportError::Bounds)?;
    let start=add(baseline,add(bytes.len(),add(bootstrap,add(
        std::mem::size_of::<OwnedCharged<Vec<u8>>>(),std::mem::size_of::<OwnedExternalCharge>())?)?)?)?;
    if start>bounds.max_program_bytes {return Err(ImportError::Bounds);}
    root.budget().admit_peak(start).map_err(|_|ImportError::Bounds)?;
    let source=root.charge_external(bytes.len()).map_err(|_|ImportError::Bounds)?
        .try_build(|_|Ok(bytes)).map_err(|_|ImportError::Bounds)?;
    let quote=json::quote(source,root.charge_external(bootstrap).map_err(|_|ImportError::Bounds)?,bounds.limits)
        .map_err(|_|ImportError::Binding)?;
    let peak=add(baseline,quote.resources().original_owners_peak_bytes)?;
    if peak>bounds.max_program_bytes {return Err(ImportError::Bounds);}
    root.budget().admit_peak(peak).map_err(|_|ImportError::Bounds)?;
    let value=quote.construct().map_err(|_|ImportError::Binding)?;
    if members!=retained_members(value.payload().value()) {return Err(ImportError::Binding);}
    Ok(value)
}
fn parse_window(root:&OwnedBudget,bounds:&PhysicalJsonBounds,file:&PublicFile,offset:u64,len:usize)
    -> Result<OwnedCharged<json::ImportedValue>,ImportError> {
    if len==0 || len>bounds.max_window_bytes {return Err(ImportError::Bounds);}
    let mut bytes=exact_vec(len)?; bytes.resize(len,0);
    file.read(offset,&mut bytes).map_err(|_|ImportError::Binding)?;
    import_json(root,bounds,bytes)
}
pub(crate) fn data_start_into(file:&PublicFile,bytes:&mut [u8;8],max_window_bytes:usize) -> Result<u64,ImportError> {
    #[cfg(test)] {
        test_support::reader_probe(3);
        if test_support::READER_IO_FAULT.with(|n|n.get())==Some(0) {return Err(ImportError::Binding);}
    }
    match file.read_unformatted(0,bytes) {
        Ok(())=>{},Err(error)=>{drop(error);return Err(ImportError::Binding);}
    }
    let n=u64::from_le_bytes(*bytes);
    if n==0 || n>max_window_bytes as u64 {return Err(ImportError::Bounds);}
    n.checked_add(8).filter(|end|*end<file.size()).ok_or(ImportError::Bounds)
}
pub(crate) fn validate_backings(inventory:&CheckedInventory,files:&[RawBacking]) -> Result<(),ImportError> {
    if files.len()!=inventory.files.len() {return Err(ImportError::Binding);}
    for (backing,expected) in files.iter().zip(&inventory.files) {
        let original=backing.original.upgrade().ok_or(ImportError::Binding)?;
        let file=backing.file.as_ref().ok_or(ImportError::Binding)?;
        if !Arc::ptr_eq(&original,file) || file.size()!=expected.size || file.digest()!=expected.digest {
            return Err(ImportError::Binding);
        }
    } Ok(())
}
/// Physical JSON/file inspection only. No numeric, recipe, directory-admission,
/// reader-claim or execution proof can be produced by this function.
pub(crate) fn validate_inventory(inventory:&CheckedInventory,files:&[RawBacking],original:&OriginalSourcePlan,
    root:&OwnedBudget,bounds:&PhysicalJsonBounds) -> Result<(),ImportError> {
    let mut frame=[0u8;4096];
    for (offset,configuration) in original.raw_configuration().chunks(4096).enumerate() {
        files[0].read((offset*4096) as u64,&mut frame[..configuration.len()]).map_err(|_|ImportError::Binding)?;
        if &frame[..configuration.len()]!=configuration {return Err(ImportError::Binding);}
    }
    let index_owner=parse_window(root,bounds,&files[1],0,usize::try_from(files[1].size()).map_err(|_|ImportError::Bounds)?)?;
    let index=index_owner.payload().value().as_object().ok_or(ImportError::Binding)?;
    if index.keys().any(|key|key!="metadata" && key!="weight_map") {return Err(ImportError::Binding);}
    let map=index.get("weight_map").and_then(|map|map.as_object()).ok_or(ImportError::Binding)?;
    if map.len()!=inventory.tensors.len() {return Err(ImportError::Binding);}
    for tensor in &inventory.tensors {
        if map.get(&tensor.name).and_then(|name|name.as_str())!=Some(inventory.files[tensor.file].name.as_str()) {
            return Err(ImportError::Binding);
        }
    }
    drop(index_owner);
    for (ordinal,file) in files.iter().enumerate().skip(2) {
        let start=data_start_into(file,&mut [0;8],bounds.max_window_bytes)?;
        let document=parse_window(root,bounds,file,8,(start-8) as usize)?;
        let object=document.payload().value().as_object().ok_or(ImportError::Binding)?;
        let expected=inventory.tensors.iter().filter(|tensor|tensor.file==ordinal);
        let count=expected.clone().count();
        if object.len()!=count+usize::from(object.contains_key("__metadata__")) {return Err(ImportError::Binding);}
        if object.get("__metadata__").is_some_and(|metadata|metadata.as_object().is_none_or(
            |metadata|metadata.values().any(|value|!value.is_string()))) {return Err(ImportError::Binding);}
        let mut end=0;
        for tensor in expected {
            let record=object.get(&tensor.name).and_then(|record|record.as_object()).ok_or(ImportError::Binding)?;
            if record.len()!=3 {return Err(ImportError::Binding);}
            let dtype=match tensor.dtype {raw::RawScalarType::F32Le=>"F32",raw::RawScalarType::Bf16Le=>"BF16",raw::RawScalarType::E4m3Fn=>"F8_E4M3"};
            let shape=record.get("shape").and_then(|shape|shape.as_array()).ok_or(ImportError::Binding)?;
            let offsets=record.get("data_offsets").and_then(|offsets|offsets.as_array()).ok_or(ImportError::Binding)?;
            if record.get("dtype").and_then(|dtype|dtype.as_str())!=Some(dtype) || shape.len()!=tensor.rank
                || shape.iter().zip(tensor.shape).any(|(a,b)|a.as_u64()!=u64::try_from(b).ok())
                || offsets.len()!=2 || offsets[0].as_u64()!=Some(tensor.begin) || offsets[1].as_u64()!=Some(tensor.end)
                || tensor.begin!=end {return Err(ImportError::Binding);}
            end=tensor.end;
        }
        if start.checked_add(end)!=Some(file.size()) {return Err(ImportError::Binding);}
    } Ok(())
}

impl ImportPhysical {
    /// The caller completes its own directory admission while the ordered
    /// preparation is intact. Location alone carries no admission authority.
    pub(crate) fn assemble(inventory:CheckedInventory,files:EmptyFileStorage,
        location:Arc<dyn SnapshotDirectory>,json_bounds:PhysicalJsonBounds) -> Self {
        Self {inventory,writer:None,files:files.files,location,json_bounds,cursor:0,offset:0}
    }
    fn start_writer(&self,index:usize) -> Result<PublicFileWriter,ImportError> {
        let expected=self.inventory.files.get(index).ok_or(ImportError::Binding)?;
        #[cfg(test)] test_support::WRITER_FACTORIES.with(|n|n.set(n.get()+1));
        PublicFileWriter::new_in(expected.size,expected.digest,Arc::clone(&self.location)).map_err(|_|ImportError::Binding)
    }
    fn start(&mut self) -> Result<(),ImportError> {
        self.writer=Some(self.start_writer(0)?); Ok(())
    }
    fn append(&mut self,file:usize,offset:u64,bytes:&[u8]) -> Result<(),ImportError> {
        let expected=self.inventory.files.get(self.cursor).ok_or(ImportError::Binding)?;
        let end=offset.checked_add(bytes.len() as u64).ok_or(ImportError::Bounds)?;
        if file!=self.cursor || offset!=self.offset || bytes.is_empty()
            || bytes.len()>pllm_core::public_file::MAX_CHUNK_BYTES || end>expected.size {return Err(ImportError::Binding);}
        self.writer.as_mut().ok_or(ImportError::Retired)?.write(bytes).map_err(|_|ImportError::Binding)?;
        self.offset=end;
        if end==expected.size {
            let file=self.writer.take().ok_or(ImportError::Retired)?.finish().map_err(|_|ImportError::Binding)?;
            let file=Arc::new(file); let original=Arc::downgrade(&file);
            self.files.push(RawBacking {file:Some(file),original,#[cfg(test)] observe:None});
            self.cursor+=1; self.offset=0;
            if self.cursor<self.inventory.files.len() {self.writer=Some(self.start_writer(self.cursor)?);}
        } Ok(())
    }
    fn finish(&self,final_custody:&RootFinalCustody) -> Result<(),ImportError> {
        if self.cursor!=self.inventory.files.len() || self.offset!=0 || self.writer.is_some()
            || self.files.len()!=self.inventory.files.len() {return Err(ImportError::Binding);}
        validate_backings(&self.inventory,&self.files)?;
        validate_inventory(&self.inventory,&self.files,&final_custody.original,&final_custody.root,&self.json_bounds)
    }
    fn retire_files(&mut self) {drop(self.writer.take());self.files.clear();}
}

#[derive(Clone,Copy,PartialEq,Eq)]
enum PhysicalStage {Pending,Collecting,Failed,Ready,DirectoryRetired,Released}
struct OuterControls {
    _controller:OwnedExternalCharge,
    _root:OwnedBudget,
}
struct FinalCollection {
    _original:OriginalSourcePlan,
    #[cfg(test)] _before:Option<test_support::DropProbe>,
    _charge:OwnedExternalCharge,
    #[cfg(test)] _after:Option<test_support::DropProbe>,
}
struct RetiringPayload<C,F=FinalCollection> {
    _physical:ImportPhysical,
    _companion:C,
    _collection:F,
}
// Caller-owned test instrumentation only. This borrowed wrapper and observer
// frames are NOT claimed Source-meter-funded payload, universal prepayment,
// native-stack/RSS coverage, or a new payer. The default retiring type above
// remains the genuine normal Source layout used by resource assertions.
#[cfg(test)]
struct ObservedFinalCollection<'a> {
    collection:Option<FinalCollection>,
    budget:&'a pllm_garble::shared_allocation::Budget,
}
#[cfg(test)]
impl Drop for ObservedFinalCollection<'_> {
    fn drop(&mut self) {
        if let Some(FinalCollection {_original,_before,_charge,_after})=self.collection.take() {
            if _before.is_some() || _after.is_some() {test_support::invalidate_retirement_events();}
            drop(_original);
            drop(_before);
            test_support::collection_before(self.budget.used_bytes());
            drop(_charge);
            test_support::collection_after(self.budget.used_bytes());
            drop(_after);
        }
    }
}
struct OwnerState<C> {
    #[cfg(feature="lifecycle-test-support")] observations_left:usize,
    #[cfg(feature="lifecycle-test-support")] fixture_chunks_left:usize,
    payload:Option<ImportPayload<C>>,
    retained:Option<Arc<ImportRoot<C>>>,
    stage:PhysicalStage,
    retire_attempted:bool,
    retire_reserved:bool,
    reader_claimed:bool,
    reader_live:bool,
    reader_active:bool,
    reader_poison:bool,
    // Actual original controller/root moved here on final release. They cover
    // the None-state controls and remain until the final external root dies.
    outer:Option<OuterControls>,
}
pub(crate) struct ImportRoot<C> {state:std::sync::Mutex<OwnerState<C>>}
pub(crate) const fn owner_state_bytes<C>()->usize {std::mem::size_of::<OwnerState<C>>()}
pub(crate) const fn owner_guard_bytes<C>()->usize {std::mem::size_of::<std::sync::MutexGuard<'_,OwnerState<C>>>()}
pub(crate) const fn owner_lock_result_bytes<C>()->usize {std::mem::size_of::<std::sync::LockResult<std::sync::MutexGuard<'_,OwnerState<C>>>>()}
#[cfg(feature="lifecycle-test-support")]
pub(crate) struct ObservationLimits {pub(crate) observations:usize,pub(crate) fixture_chunks:usize}
impl RootFinalCustody {
    fn split_for_release(self) -> (FinalCollection,OuterControls) {
        let Self {original,#[cfg(test)] collection_drop_probe,collection_charge,
            #[cfg(test)] collection_after_drop_probe,controller,root}=self;
        (FinalCollection {_original:original,#[cfg(test)] _before:collection_drop_probe,_charge:collection_charge,
            #[cfg(test)] _after:collection_after_drop_probe},OuterControls {_controller:controller,_root:root})
    }
}
impl<C> ImportRoot<C> {
    pub(crate) fn publish(payload:ImportPayload<C>) -> Arc<Self> {
        Self::publish_inner(payload,#[cfg(feature="lifecycle-test-support")] ObservationLimits {observations:0,fixture_chunks:0})
    }
    #[cfg(feature="lifecycle-test-support")]
    pub(crate) fn publish_observed(payload:ImportPayload<C>,limits:ObservationLimits)->Arc<Self> {
        Self::publish_inner(payload,limits)
    }
    fn publish_inner(payload:ImportPayload<C>,#[cfg(feature="lifecycle-test-support")] limits:ObservationLimits)->Arc<Self> {
        Arc::new(Self {state:std::sync::Mutex::new(OwnerState {payload:Some(payload),retained:None,
            #[cfg(feature="lifecycle-test-support")] observations_left:limits.observations,
            #[cfg(feature="lifecycle-test-support")] fixture_chunks_left:limits.fixture_chunks,
            stage:PhysicalStage::Pending,retire_attempted:false,retire_reserved:false,reader_claimed:false,
            reader_live:false,reader_active:false,reader_poison:false,outer:None})})
    }
    /// Consumer starts its actual admitted directory through this private
    /// inspection only after whole-root publication/self-retention.
    pub(crate) fn begin_start(self:&Arc<Self>) -> Result<StartInspection<'_,C>,ImportError> {
        let mut guard=self.state.lock().map_err(|_|ImportError::Binding)?;
        if guard.retire_attempted || guard.retire_reserved || guard.stage!=PhysicalStage::Pending {
            self.reject_ingestion(&mut guard);return Err(ImportError::Retired);
        }
        // Unstarted publication itself needs no retention cycle. Install it
        // under this SAME lock before the consumer can acquire filesystem state.
        guard.retained=Some(Arc::clone(self));
        guard.stage=PhysicalStage::Failed;
        Ok(StartInspection {guard})
    }
    pub(crate) fn append(self:&Arc<Self>,file:usize,offset:u64,bytes:&[u8]) -> Result<(),ImportError> {
        let mut attempt=self.begin_ingestion()?;
        attempt.parts().0.append(file,offset,bytes)?;
        attempt.commit()
    }
    pub(crate) fn begin_ingestion(self:&Arc<Self>)->Result<IngestionInspection<'_,C>,ImportError> {
        let mut guard=self.state.lock().map_err(|_|ImportError::Binding)?;
        if guard.retire_attempted || guard.retire_reserved || guard.stage!=PhysicalStage::Collecting {
            self.reject_ingestion(&mut guard);return Err(ImportError::Retired);
        }
        guard.stage=PhysicalStage::Failed;
        if guard.payload.is_none() {return Err(ImportError::Retired);}
        Ok(IngestionInspection {guard,attempt:IngestionAttempt {attempted:false,success:false}})
    }
    pub(crate) fn finish_physical(self:&Arc<Self>) -> Result<PhysicalInspection<'_,C>,ImportError> {
        let mut guard=self.state.lock().map_err(|_|ImportError::Binding)?;
        if guard.retire_attempted || guard.retire_reserved || guard.stage!=PhysicalStage::Collecting {
            self.reject_ingestion(&mut guard);return Err(ImportError::Retired);
        }
        guard.stage=PhysicalStage::Failed;
        let payload=guard.payload.as_ref().ok_or(ImportError::Retired)?;
        payload.physical.finish(&payload.final_custody)?;
        // Drop, error, unwind and consumer panic all leave the Failed latch.
        Ok(PhysicalInspection {guard})
    }
    pub(crate) fn inspect_claim(self:&Arc<Self>) -> Result<ReaderClaim<'_,C>,ImportError> {
        let guard=self.state.lock().map_err(|_|ImportError::Binding)?;
        if guard.stage!=PhysicalStage::Ready || guard.retire_attempted || guard.retire_reserved
            || guard.reader_claimed || guard.reader_live || guard.reader_active || guard.reader_poison {
            return Err(ImportError::Retired);
        }
        Ok(ReaderClaim {root:self,guard})
    }
    /// Administrative consumer data only; this is neither a reader nor a seal.
    /// It cannot change physical lifecycle, adopt backing, or commit ingestion.
    pub(crate) fn inspect_host(&self)->Result<HostInspection<'_,C>,ImportError> {
        let guard=self.state.lock().map_err(|_|ImportError::Binding)?;
        if guard.payload.is_none() {return Err(ImportError::Retired);}
        Ok(HostInspection {guard})
    }
    #[cfg(feature="lifecycle-test-support")]
    pub(crate) fn observe_host(&self)->Result<HostInspection<'_,C>,ImportError> {
        let mut guard=self.state.lock().map_err(|_|ImportError::Binding)?;
        guard.observations_left=guard.observations_left.checked_sub(1).ok_or(ImportError::Bounds)?;
        Ok(HostInspection {guard})
    }
    #[cfg(feature="lifecycle-test-support")]
    pub(crate) fn observe_chunk(&self)->Result<HostInspection<'_,C>,ImportError> {
        let mut guard=self.state.lock().map_err(|_|ImportError::Binding)?;
        guard.fixture_chunks_left=guard.fixture_chunks_left.checked_sub(1).ok_or(ImportError::Bounds)?;
        if guard.payload.is_none() {return Err(ImportError::Retired);}
        Ok(HostInspection {guard})
    }
    pub(crate) fn begin_retire(self:&Arc<Self>) -> Result<bool,ImportError> {
        let mut guard=self.state.lock().map_err(|_|ImportError::Binding)?;
        if guard.payload.is_none() || guard.retire_reserved || guard.retire_attempted
            || matches!(guard.stage,PhysicalStage::DirectoryRetired|PhysicalStage::Released) {return Err(ImportError::Retired);}
        if guard.reader_live {return Ok(false);}
        guard.retained=Some(Arc::clone(self));
        guard.retire_reserved=true;guard.stage=PhysicalStage::Failed;Ok(true)
    }
    pub(crate) fn inspect_retirement(self:&Arc<Self>) -> Result<RetirementAttempt<'_,C>,ImportError> {
        let mut guard=self.state.lock().map_err(|_|ImportError::Binding)?;
        if guard.reader_live {return Err(ImportError::Busy);}
        if guard.payload.is_none() || guard.stage==PhysicalStage::Released {return Err(ImportError::Retired);}
        if guard.stage==PhysicalStage::DirectoryRetired {return Ok(RetirementAttempt::Retired);}
        if guard.retire_attempted {return Err(ImportError::Retired);}
        guard.retained=Some(Arc::clone(self));
        guard.retire_attempted=true;guard.retire_reserved=false;guard.stage=PhysicalStage::Failed;
        guard.payload.as_mut().ok_or(ImportError::Retired)?.physical.retire_files();
        Ok(RetirementAttempt::Active(RetirementInspection {guard}))
    }
    pub(crate) fn directory_retired(&self) -> Result<bool,ImportError> {
        let guard=self.state.lock().map_err(|_|ImportError::Binding)?;
        if guard.payload.is_none() {return Err(ImportError::Retired);}
        Ok(guard.stage==PhysicalStage::DirectoryRetired)
    }
    /// The consumer's actual outer lease exit must already have succeeded.
    pub(crate) fn release_final_charges(&self) -> Result<(),ImportError> {
        let mut guard=self.state.lock().map_err(|_|ImportError::Binding)?;
        if guard.stage!=PhysicalStage::DirectoryRetired || guard.reader_live {return Err(ImportError::Retired);}
        let ImportPayload {physical,companion,final_custody}=guard.payload.take().ok_or(ImportError::Retired)?;
        let (collection,outer)=final_custody.split_for_release();
        // Move the ACTUAL outer guards into retained state before any destructor
        // can unwind. The ordered retiring value still covers physical/C drops.
        guard.outer=Some(outer);
        #[cfg(test)]
        if test_support::retirement_events_armed() {
            if let Some(outer)=guard.outer.as_ref() {
                // Borrow the actual installed outer root. No observer owns a
                // source/physical/companion/collection owner or escapes the lock.
                drop(RetiringPayload {_physical:physical,_companion:companion,
                    _collection:ObservedFinalCollection {collection:Some(collection),budget:outer._root.budget()}});
            } else {
                test_support::invalidate_retirement_events();
                drop(RetiringPayload {_physical:physical,_companion:companion,_collection:collection});
            }
        } else {
            drop(RetiringPayload {_physical:physical,_companion:companion,_collection:collection});
        }
        #[cfg(not(test))]
        drop(RetiringPayload {_physical:physical,_companion:companion,_collection:collection});
        guard.stage=PhysicalStage::Released;
        drop(guard.retained.take()); Ok(())
    }
    fn reject_ingestion(self:&Arc<Self>,state:&mut OwnerState<C>) {
        if matches!(state.stage,PhysicalStage::Pending|PhysicalStage::Collecting|PhysicalStage::Ready) {
            state.retained=Some(Arc::clone(self));state.stage=PhysicalStage::Failed;
        }
    }
}
pub(crate) struct StartInspection<'a,C> {guard:std::sync::MutexGuard<'a,OwnerState<C>>}
impl<C> StartInspection<'_,C> {
    pub(crate) fn parts(&mut self) -> (&ImportPhysical,&mut C,&RootFinalCustody) {
        let ImportPayload {physical,companion,final_custody}=self.guard.payload.as_mut().expect("retained start payload");
        (physical,companion,final_custody)
    }
    pub(crate) fn commit_started(mut self) -> Result<(),ImportError> {
        self.guard.payload.as_mut().ok_or(ImportError::Retired)?.physical.start()?;
        self.guard.stage=PhysicalStage::Collecting;Ok(())
    }
}
pub(crate) struct PhysicalInspection<'a,C> {guard:std::sync::MutexGuard<'a,OwnerState<C>>}
impl<C> PhysicalInspection<'_,C> {
    pub(crate) fn parts(&mut self) -> (&ImportPhysical,&mut C,&RootFinalCustody) {
        let ImportPayload {physical,companion,final_custody}=self.guard.payload.as_mut().expect("retained physical inspection");
        (physical,companion,final_custody)
    }
    pub(crate) fn commit_physical(mut self) {self.guard.stage=PhysicalStage::Ready;}
}
struct IngestionAttempt {attempted:bool,success:bool}
pub(crate) struct PhysicalAppender<'a> {physical:&'a mut ImportPhysical,attempt:&'a mut IngestionAttempt}
impl PhysicalAppender<'_> {
    pub(crate) fn append(&mut self,file:usize,offset:u64,bytes:&[u8])->Result<(),ImportError> {
        if self.attempt.attempted {self.attempt.success=false;return Err(ImportError::Retired);}
        self.attempt.attempted=true;
        self.physical.append(file,offset,bytes)?;self.attempt.success=true;Ok(())
    }
}
pub(crate) struct IngestionInspection<'a,C> {guard:std::sync::MutexGuard<'a,OwnerState<C>>,attempt:IngestionAttempt}
impl<C> IngestionInspection<'_,C> {
    pub(crate) fn inspect(&self)->ReaderParts<'_,C> {
        let payload=self.guard.payload.as_ref().expect("retained ingestion inspection");
        ReaderParts {physical:&payload.physical,companion:&payload.companion,final_custody:&payload.final_custody}
    }
    pub(crate) fn parts(&mut self)->(PhysicalAppender<'_>,&mut C,&RootFinalCustody) {
        let ImportPayload {physical,companion,final_custody}=self.guard.payload.as_mut().expect("retained ingestion payload");
        (PhysicalAppender {physical,attempt:&mut self.attempt},companion,final_custody)
    }
    pub(crate) fn commit(mut self)->Result<(),ImportError> {
        if !self.attempt.attempted || !self.attempt.success {return Err(ImportError::Retired);}
        self.guard.stage=PhysicalStage::Collecting;Ok(())
    }
}
pub(crate) struct RetirementInspection<'a,C> {guard:std::sync::MutexGuard<'a,OwnerState<C>>}
pub(crate) enum RetirementAttempt<'a,C> {Retired,Active(RetirementInspection<'a,C>)}
impl<C> RetirementInspection<'_,C> {
    pub(crate) fn companion(&mut self) -> &mut C {&mut self.guard.payload.as_mut().expect("retained retirement payload").companion}
    pub(crate) fn commit_retired(mut self) {self.guard.stage=PhysicalStage::DirectoryRetired;}
}
pub(crate) struct ReaderClaim<'a,C> {root:&'a Arc<ImportRoot<C>>,guard:std::sync::MutexGuard<'a,OwnerState<C>>}
impl<'a,C> ReaderClaim<'a,C> {
    pub(crate) fn parts(&mut self) -> (&ImportPhysical,&mut C,&RootFinalCustody) {
        let ImportPayload {physical,companion,final_custody}=self.guard.payload.as_mut().expect("retained reader claim");
        (physical,companion,final_custody)
    }
    pub(crate) fn begin_admission(mut self) -> ReaderAdmission<'a,C> {
        // Consuming claim precedes fallible consumer admission. Dropping this
        // guard cannot reopen it, even when ORIGINAL payment fails or panics.
        self.guard.reader_claimed=true;
        ReaderAdmission {root:self.root,guard:self.guard}
    }
}
pub(crate) struct ReaderAdmission<'a,C> {root:&'a Arc<ImportRoot<C>>,guard:std::sync::MutexGuard<'a,OwnerState<C>>}
impl<'a,C> ReaderAdmission<'a,C> {
    pub(crate) fn parts(&mut self) -> (&ImportPhysical,&mut C,&RootFinalCustody) {
        let ImportPayload {physical,companion,final_custody}=self.guard.payload.as_mut().expect("retained reader admission");
        (physical,companion,final_custody)
    }
    pub(crate) fn claim(mut self) -> OpaqueImportReader<C> {
        self.guard.reader_live=true;OpaqueImportReader {root:Arc::clone(self.root)}
    }
}
pub(crate) struct OpaqueImportReader<C> {root:Arc<ImportRoot<C>>}
impl<C> OpaqueImportReader<C> {
    /// Existing ORIGINAL-counter bootstrap boundary, extended without exporting
    /// a context getter. Only lifecycle controls and genuine plan/controller are
    /// touched here: no factory graph, inventory, C or backing projection precedes
    /// the debit. Its transition storage belongs to the retained collection.
    pub(crate) fn prepay_reader_bootstrap(&self,work:u64)->Result<(),ImportError> {
        if work==0 {return Err(ImportError::Bounds);}
        let guard=self.root.state.lock().map_err(|_|ImportError::Binding)?;
        check_reader(&guard)?;
        if guard.reader_active || guard.reader_poison {return Err(ImportError::Retired);}
        let final_custody=&guard.payload.as_ref().ok_or(ImportError::Retired)?.final_custody;
        final_custody.original.prepay_primitive_work(&final_custody.controller,work).map_err(|_|ImportError::Bounds)
    }
    pub(crate) fn same_root(&self,root:&Arc<ImportRoot<C>>) -> bool {Arc::ptr_eq(&self.root,root)}
    pub(crate) fn origin(&self) -> Weak<ImportRoot<C>> {Arc::downgrade(&self.root)}
    pub(crate) fn inspect_idle(&self) -> Result<ReaderInspection<'_,C>,ImportError> {
        let guard=self.root.state.lock().map_err(|_|ImportError::Binding)?;
        check_reader(&guard)?;
        if guard.reader_active || guard.reader_poison {return Err(ImportError::Retired);}
        Ok(ReaderInspection {guard,reader:self})
    }
    pub(crate) fn begin_operation(&self) -> Result<ReaderOperation<'_,C>,ImportError> {
        self.inspect_idle()?.begin_operation()
    }
}
fn check_reader<C>(state:&OwnerState<C>) -> Result<(),ImportError> {
    if state.stage!=PhysicalStage::Ready || state.retire_attempted || state.retire_reserved
        || !state.reader_claimed || !state.reader_live || state.payload.is_none() {return Err(ImportError::Retired);}
    Ok(())
}
impl<C> Drop for OpaqueImportReader<C> {
    fn drop(&mut self) {
        self.root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).reader_live=false;
    }
}
pub(crate) struct ReaderParts<'a,C> {
    pub(crate) physical:&'a ImportPhysical,
    pub(crate) companion:&'a C,
    pub(crate) final_custody:&'a RootFinalCustody,
}
pub(crate) struct HostInspection<'a,C> {guard:std::sync::MutexGuard<'a,OwnerState<C>>}
impl<C> HostInspection<'_,C> {
    #[cfg(any(test,feature="lifecycle-test-support"))]
    pub(crate) fn optional_parts(&self)->Option<ReaderParts<'_,C>> {
        self.guard.payload.as_ref().map(|payload|ReaderParts {physical:&payload.physical,
            companion:&payload.companion,final_custody:&payload.final_custody})
    }
    pub(crate) fn parts(&self)->ReaderParts<'_,C> {
        let payload=self.guard.payload.as_ref().expect("retained administrative payload");
        ReaderParts {physical:&payload.physical,companion:&payload.companion,final_custody:&payload.final_custody}
    }
    pub(crate) fn companion_mut(&mut self)->&mut C {&mut self.guard.payload.as_mut().expect("retained administrative payload").companion}
    #[cfg(any(test,feature="lifecycle-test-support"))]
    pub(crate) fn observations(&self)->[usize;6] {
        let state=&self.guard;
        [match state.stage {PhysicalStage::Pending=>0,PhysicalStage::Collecting=>1,PhysicalStage::Ready=>2,
            PhysicalStage::Failed=>3,PhysicalStage::DirectoryRetired=>4,PhysicalStage::Released=>5},
            usize::from(state.reader_live),usize::from(state.retire_attempted),usize::from(state.retire_reserved),
            usize::from(state.retained.is_some()),usize::from(state.reader_active||state.reader_poison)]
    }
}
pub(crate) struct ReaderInspection<'a,C> {guard:std::sync::MutexGuard<'a,OwnerState<C>>,reader:&'a OpaqueImportReader<C>}
impl<'a,C> ReaderInspection<'a,C> {
    pub(crate) fn parts(&self) -> ReaderParts<'_,C> {
        let payload=self.guard.payload.as_ref().expect("retained reader inspection");
        ReaderParts {physical:&payload.physical,companion:&payload.companion,final_custody:&payload.final_custody}
    }
    pub(crate) fn parameter(&self,graph:FactoryGraph,ordinal:usize)->Result<SharedParameter<'_,C>,ImportError> {
        // Existing admitted reader-bootstrap boundary, before the new quotation,
        // argument aggregate or protected factory/inventory projection. Repeated
        // queries debit again; registration/old I/O supply no query work credit.
        let final_custody=&self.guard.payload.as_ref().ok_or(ImportError::Retired)?.final_custody;
        final_custody.original.prepay_primitive_work(&final_custody.controller,
            ParameterLayout::<C>::ENTRY_WORK).map_err(|_|ImportError::Bounds)?;
        resolve_parameter(ParameterArgs {inspection:self,graph,ordinal})
    }
    /// Consumer checks its private proof before consuming THIS SAME locked idle
    /// inspection. An operation inspection cannot start/deactivate another op.
    pub(crate) fn begin_operation(mut self)->Result<ReaderOperation<'a,C>,ImportError> {
        check_reader(&self.guard)?;
        if self.guard.reader_active || self.guard.reader_poison {return Err(ImportError::Retired);}
        self.guard.reader_active=true;
        Ok(ReaderOperation {reader:self.reader,acknowledged:false})
    }
}

#[derive(Clone,Copy)]
pub(crate) enum FactoryGraph {Prefill,Decode}
struct ParameterArgs<'inspection,'reader,C> {
    inspection:&'inspection ReaderInspection<'reader,C>,graph:FactoryGraph,ordinal:usize,
}
/// Borrowed from the LOCKED inspection, never merely from a reader/root Arc.
/// Its own actual incremental charge survives all projections and final Drop.
pub(crate) struct SharedParameter<'a,C> {
    parts:ReaderParts<'a,C>,
    operation:&'a pllm_models::ModelOperation,
    tensor:usize,
    _charge:OwnedExternalCharge,
}
pub(crate) struct SharedScale<'a,C> {
    parameter:&'a SharedParameter<'a,C>,tensor:usize,_charge:OwnedExternalCharge,
}
const fn layout_sum<const N:usize>(parts:[usize;N])->usize {
    let mut result=0usize;let mut i=0;
    while i<N {result=match result.checked_add(parts[i]) {Some(value)=>value,None=>panic!("import layout overflow")};i+=1;}result
}
const fn layout_mul(count:usize,bytes:usize)->usize {
    match count.checked_mul(bytes) {Some(value)=>value,None=>panic!("import layout overflow")}
}
const fn work_number(bytes:usize)->u64 {
    if bytes as u128>u64::MAX as u128 {panic!("import work conversion overflow");}bytes as u64
}
// Each name denotes an actual exposed control event, not native CPU fuel.
const PARAMETER_ENTRY_EVENTS:[&str;15]=["bootstrap result","argument construction","argument move",
    "parts borrow","original census","operation count","input count","dimension count",
    "text count","key count","JSON count","byte bound","limits assembly","model quote","quote result"];
const PARAMETER_BODY_EVENTS:[&str;20]=["graph dispatch","ordinal lookup","weight attribute","weight string",
    "inventory search","inventory result","requirement search","requirement result","rank comparison",
    "dimension iterator","dimension conversion","dimension comparison","record index","scratch scope exit",
    "operation borrow","companion borrow","final borrow","parameter construction","parameter move","return result"];
struct ParameterLayout<C>(std::marker::PhantomData<fn()->C>);
impl<C> ParameterLayout<C> {
    const BYTES:usize=layout_sum([
        layout_mul(2,std::mem::size_of::<ParameterArgs<'_,'_,C>>()),
        layout_mul(2,std::mem::size_of::<ReaderParts<'_,C>>()),
        layout_mul(3,std::mem::size_of::<SharedParameter<'_,C>>()),
        layout_mul(2,std::mem::size_of::<Result<SharedParameter<'_,C>,ImportError>>()),
        std::mem::size_of::<pllm_models::checkpoint_requirements::Limits>(),
        std::mem::size_of::<pllm_models::checkpoint_requirements::Quote>(),
        std::mem::size_of::<Result<pllm_models::checkpoint_requirements::Quote,pllm_models::checkpoint_requirements::Error>>(),
        std::mem::size_of::<Vec<pllm_models::checkpoint_requirements::OperationSlot<'_>>>(),
        std::mem::size_of::<Vec<pllm_models::checkpoint_requirements::Requirement<'_>>>(),
        std::mem::size_of::<Vec<pllm_types::bounded_canonical::borrowed::NativeFrame<'_>>>(),
        std::mem::size_of::<pllm_models::checkpoint_requirements::Scratch<'_,'_>>(),
        std::mem::size_of::<Result<pllm_models::checkpoint_requirements::RequirementsView<'_,'_>,pllm_models::checkpoint_requirements::Error>>(),
        std::mem::size_of::<std::slice::Iter<'_,pllm_models::checkpoint_requirements::Requirement<'_>>>(),
        std::mem::size_of::<std::slice::Iter<'_,ExpectedTensor>>(),
        std::mem::size_of::<std::slice::Iter<'_,u64>>(),
        std::mem::size_of::<std::slice::Iter<'_,usize>>(),
        layout_mul(2,std::mem::size_of::<Option<&pllm_models::ModelOperation>>()),
        std::mem::size_of::<Option<&pllm_models::checkpoint_requirements::Requirement<'_>>>(),
        std::mem::size_of::<Option<usize>>(),std::mem::size_of::<Result<usize,ImportError>>(),
        std::mem::size_of::<Option<&str>>(),std::mem::size_of::<&str>(),
        layout_mul(12,std::mem::size_of::<usize>()),layout_mul(12,std::mem::size_of::<Option<usize>>()),
        layout_mul(12,std::mem::size_of::<Result<usize,ImportError>>()),
        std::mem::size_of::<Result<usize,std::num::TryFromIntError>>(),
        std::mem::size_of::<Result<u64,std::num::TryFromIntError>>(),
        std::mem::size_of::<pllm_models::source_work::SourceControlQuote>(),
        layout_mul(2,std::mem::size_of::<OwnedExternalCharge>()),
        std::mem::size_of::<Result<OwnedExternalCharge,pllm_garble::shared_allocation::Error>>(),
        std::mem::size_of::<Result<(),crate::original_source::Error>>(),
        std::mem::size_of::<Result<(),ImportError>>(),
    ]);
    const ENTRY_WORK:u64=work_number(layout_sum([layout_mul(2,Self::BYTES),PARAMETER_ENTRY_EVENTS.len(),1]));
    const SCALE_BYTES:usize=layout_sum([
        layout_mul(2,std::mem::size_of::<SharedScale<'_,C>>()),
        layout_mul(2,std::mem::size_of::<Result<Option<SharedScale<'_,C>>,ImportError>>()),
        std::mem::size_of::<Option<usize>>(),std::mem::size_of::<Option<&ExpectedTensor>>(),
        std::mem::size_of::<Result<OwnedExternalCharge,ImportError>>(),
        std::mem::size_of::<Result<(),crate::original_source::Error>>(),
        std::mem::size_of::<pllm_models::source_work::SourceControlQuote>(),
    ]);
    const SCALE_ENTRY_WORK:u64=work_number(layout_sum([layout_mul(2,Self::SCALE_BYTES),3]));
}
fn control_work(bytes:usize,visits:usize,helpers:u64)->Result<u64,ImportError> {
    pllm_models::source_work::SourceControlQuote {
        helper:pllm_models::source_work::SourceHelperKind::SourceFinalize,
        helper_calls:helpers,visits:u64::try_from(visits).map_err(|_|ImportError::Bounds)?,
        potential_bytes:u64::try_from(mul(2,bytes)?).map_err(|_|ImportError::Bounds)?,
    }.total_work().map_err(|_|ImportError::Bounds)
}
fn query_charge(final_custody:&RootFinalCustody,max_bytes:usize,bytes:usize,work:u64)->Result<OwnedExternalCharge,ImportError> {
    final_custody.original.prepay_primitive_work(&final_custody.controller,work).map_err(|_|ImportError::Bounds)?;
    let peak=add(final_custody.root.budget().used_bytes(),add(bytes,std::mem::size_of::<OwnedExternalCharge>())?)?;
    if peak>max_bytes {return Err(ImportError::Bounds);}
    final_custody.root.budget().admit_peak(peak).map_err(|_|ImportError::Bounds)?;
    final_custody.root.charge_external(bytes).map_err(|_|ImportError::Bounds)
}
fn resolve_parameter<'inspection,'reader,C>(args:ParameterArgs<'inspection,'reader,C>)->Result<SharedParameter<'inspection,C>,ImportError> {
    use pllm_models::checkpoint_requirements as requirements;
    let parts=args.inspection.parts();
    let original=&parts.final_custody.original;
    let census=original.header();
    // Genuine factory Census, not caller graph DTOs. The same rank/string/depth
    // bounds were already checked by this owner's canonical semantic binding.
    let mut limits=requirements::Limits {max_operations:census.operations(),max_inputs:census.input_refs(),
        max_dimensions:census.dimensions(),max_rank:5,max_string_bytes:1024,
        max_attribute_nodes:census.json_values(),max_attribute_bytes:add(add(census.text_bytes(),census.key_bytes())?,mul(128,census.json_values())?)?,
        max_attribute_depth:16,max_work:usize::MAX,max_scratch_bytes:usize::MAX};
    let quote=requirements::quote(limits).map_err(|_|ImportError::Bounds)?;
    limits.max_work=quote.work_ceiling;limits.max_scratch_bytes=quote.scratch_bytes;
    let bytes=add(ParameterLayout::<C>::BYTES,add(quote.scratch_bytes,quote.attribute_workspace_bytes)?)?;
    let scans=mul(add(parts.physical.inventory.tensors.len(),quote.requirement_slots)?,1025)?;
    let work=control_work(bytes,add(PARAMETER_BODY_EVENTS.len(),scans)?,4)?
        .checked_add(u64::try_from(quote.work_ceiling).map_err(|_|ImportError::Bounds)?).ok_or(ImportError::Bounds)?;
    let charge=query_charge(parts.final_custody,parts.physical.json_bounds.max_program_bytes,bytes,work)?;
    let plan=original.plan();
    let graph=match args.graph {FactoryGraph::Prefill=>&plan.prefill,FactoryGraph::Decode=>&plan.decode};
    let operation=graph.operations.get(args.ordinal).ok_or(ImportError::Binding)?;
    let name=operation.attributes.get("weight").and_then(serde_json::Value::as_str).ok_or(ImportError::Binding)?;
    let tensor=parts.physical.inventory.tensors.iter().position(|tensor|tensor.name==name).ok_or(ImportError::Binding)?;
    {
        // Public existing model-neutral checker borrows the ACTUAL factory and
        // typed caller pools. No copied plan, owned requirement names or aliases.
        let mut operations=exact_vec(quote.operation_slots)?;
        operations.resize(quote.operation_slots,requirements::OperationSlot::empty());
        let mut records=exact_vec(quote.requirement_slots)?;
        records.resize(quote.requirement_slots,requirements::Requirement::empty());
        let mut attributes=exact_vec(quote.attribute_frame_slots)?;
        attributes.resize_with(quote.attribute_frame_slots,pllm_types::bounded_canonical::borrowed::NativeFrame::empty);
        let view=requirements::check(plan,limits,requirements::Scratch {operations:&mut operations,requirements:&mut records,attributes:&mut attributes})
            .map_err(|_|ImportError::Binding)?;
        let required=view.records().iter().find(|required|required.name==name).ok_or(ImportError::Binding)?;
        let expected=&parts.physical.inventory.tensors[tensor];
        if required.shape.dimensions().len()!=expected.rank {return Err(ImportError::Binding);}
        for (required,actual) in required.shape.dimensions().iter().zip(&expected.shape[..expected.rank]) {
            if usize::try_from(*required).map_err(|_|ImportError::Bounds)?!=*actual {return Err(ImportError::Binding);}
        }
    } // all typed scratch retires BEFORE its actual charge moves to result
    Ok(SharedParameter {parts,operation,tensor,_charge:charge})
}
impl<C> SharedParameter<'_,C> {
    pub(crate) fn index(&self)->usize {self.tensor}
    pub(crate) fn tensor(&self)->&ExpectedTensor {&self.parts.physical.inventory.tensors[self.tensor]}
    pub(crate) fn operation(&self)->&pllm_models::ModelOperation {self.operation}
    pub(crate) fn approved_lock(&self)->[u8;32] {self.parts.physical.inventory.approved_lock()}
    pub(crate) fn scale(&self)->Result<Option<SharedScale<'_,C>>,ImportError> {
        self.parts.final_custody.original.prepay_primitive_work(&self.parts.final_custody.controller,
            ParameterLayout::<C>::SCALE_ENTRY_WORK).map_err(|_|ImportError::Bounds)?;
        let bytes=ParameterLayout::<C>::SCALE_BYTES;
        // Separate payment on EVERY scale query, including absent/invalid scale.
        let charge=query_charge(self.parts.final_custody,self.parts.physical.json_bounds.max_program_bytes,bytes,
            control_work(bytes,add(8,1025)?,0)?)?;
        let expected=self.tensor();
        let Some(tensor)=expected.scale_index else {
            if expected.scale.is_some() {return Err(ImportError::Binding);}return Ok(None);
        };
        let scale=self.parts.physical.inventory.tensors.get(tensor).ok_or(ImportError::Binding)?;
        if expected.scale.as_deref()!=Some(scale.name.as_str()) {return Err(ImportError::Binding);}
        Ok(Some(SharedScale {parameter:self,tensor,_charge:charge}))
    }
}
impl<C> SharedScale<'_,C> {
    pub(crate) fn index(&self)->usize {self.tensor}
    pub(crate) fn tensor(&self)->&ExpectedTensor {&self.parameter.parts.physical.inventory.tensors[self.tensor]}
}
pub(crate) struct ReaderOperation<'a,C> {reader:&'a OpaqueImportReader<C>,acknowledged:bool}
impl<C> ReaderOperation<'_,C> {
    pub(crate) fn inspect(&self) -> Result<ReaderInspection<'_,C>,ImportError> {
        let guard=self.reader.root.state.lock().map_err(|_|ImportError::Binding)?;
        check_reader(&guard)?;
        if !guard.reader_active || guard.reader_poison {return Err(ImportError::Retired);}
        Ok(ReaderInspection {guard,reader:self.reader})
    }
    pub(crate) fn commit(mut self) -> Result<(),ImportError> {
        let mut guard=self.reader.root.state.lock().map_err(|_|ImportError::Binding)?;
        check_reader(&guard)?;
        if !guard.reader_active || guard.reader_poison {return Err(ImportError::Retired);}
        guard.reader_active=false;self.acknowledged=true;Ok(())
    }
}
impl<C> Drop for ReaderOperation<'_,C> {
    fn drop(&mut self) {
        if !self.acknowledged {
            let mut guard=self.reader.root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.reader_poison=true;guard.reader_active=false;
        }
    }
}

pub(crate) struct ExpectedFile {
    pub(crate) name: String,
    pub(crate) size: u64,
    pub(crate) digest: [u8; 32],
}

pub(crate) struct ExpectedTensor {
    pub(crate) name: String,
    pub(crate) file: usize,
    pub(crate) dtype: raw::RawScalarType,
    pub(crate) shape: [usize; 2],
    pub(crate) rank: usize,
    pub(crate) begin: u64,
    pub(crate) end: u64,
    pub(crate) scale: Option<String>,
    pub(crate) scale_index: Option<usize>,
}
impl ExpectedTensor {
    pub(crate) fn elements(&self) -> Result<usize, ImportError> {
        self.shape[..self.rank].iter().try_fold(1usize, |n, d| {
            n.checked_mul(*d).ok_or(ImportError::Bounds)
        })
    }

    pub(crate) fn width(&self) -> u64 {
        match self.dtype {
            raw::RawScalarType::F32Le => 4,
            raw::RawScalarType::Bf16Le => 2,
            raw::RawScalarType::E4m3Fn => 1,
        }
    }
}

/// Actual completed backing and its original allocation identity. The file
/// retires before its observation and the enclosing physical owner's location.
pub(crate) struct RawBacking {
    pub(crate) file: Option<Arc<PublicFile>>,
    pub(crate) original: Weak<PublicFile>,
    #[cfg(test)]
    pub(crate) observe: Option<(OwnedBudget, usize)>,
}
impl std::ops::Deref for RawBacking {
    type Target = PublicFile;
    fn deref(&self) -> &Self::Target {
        self.file.as_ref().expect("live private raw backing")
    }
}
impl Drop for RawBacking {
    fn drop(&mut self) {
        drop(self.file.take());
        #[cfg(test)]
        test_support::backing_file_dropped(self.original.strong_count()==0);
        #[cfg(test)]
        if let Some((counter, cover)) = &self.observe {
            let gone=self.original.upgrade().is_none();let used=counter.budget().used_bytes();
            test_support::BACKING_DROP.with(|s| {
                s.set(Some((gone,used,*cover)));
            });
        }
    }
}

#[cfg(test)]
#[path = "original_import/tests.rs"]
mod tests;

#[cfg(test)]
pub(crate) mod test_support {
    use pllm_garble::shared_allocation::OwnedBudget;
    use std::sync::{Arc, Mutex, MutexGuard};

    #[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
    pub(crate) struct RetirementEvents {
        pub(crate) armed:bool,pub(crate) invalid:bool,pub(crate) emitting:bool,pub(crate) next:usize,
        pub(crate) companion_count:usize,pub(crate) companion_at:usize,
        pub(crate) before_count:usize,pub(crate) before_at:usize,pub(crate) before_used:usize,
        pub(crate) after_count:usize,pub(crate) after_at:usize,pub(crate) after_used:usize,
        pub(crate) backing_count:usize,pub(crate) backing_at:usize,pub(crate) backing_any_live:bool,
    }
    thread_local! {
        static RETIREMENT_EVENTS:std::cell::Cell<RetirementEvents> = const {
            std::cell::Cell::new(RetirementEvents {armed:false,invalid:false,emitting:false,next:0,
                companion_count:0,companion_at:0,before_count:0,before_at:0,before_used:0,
                after_count:0,after_at:0,after_used:0,backing_count:0,backing_at:0,backing_any_live:false})
        };
    }
    // Closed scalar-only events. Never borrow source owners or observation locks;
    // teardown/unwind/TLS destruction cannot make this observation path panic.
    fn retirement_event(kind:u8,used:usize,cover:usize,gone:bool) {
        let _=RETIREMENT_EVENTS.try_with(|cell| {
            let mut state=cell.get();
            if !state.armed {return;}
            if state.emitting {state.invalid=true;cell.set(state);return;}
            state.emitting=true;cell.set(state);
            if std::thread::panicking() {state.invalid=true;}
            if !gone || used<cover {state.invalid=true;}
            if kind==3 {state.backing_any_live|=!gone;}
            match state.next.checked_add(1) {
                Some(next)=>state.next=next,None=>state.invalid=true,
            }
            let (count,at)=match kind {
                0=>(&mut state.companion_count,&mut state.companion_at),
                1=>{state.before_used=used;(&mut state.before_count,&mut state.before_at)},
                2=>{state.after_used=used;(&mut state.after_count,&mut state.after_at)},
                3=>(&mut state.backing_count,&mut state.backing_at),
                _=>{state.invalid=true;state.emitting=false;cell.set(state);return;},
            };
            match count.checked_add(1) {Some(next)=>*count=next,None=>state.invalid=true}
            *at=state.next;
            state.invalid|=cell.get().invalid;
            state.emitting=false;
            cell.set(state);
        });
    }
    pub(crate) fn companion_fields_dropped() {retirement_event(0,0,0,true);}
    pub(crate) fn backing_file_dropped(gone:bool) {retirement_event(3,0,0,gone);}
    pub(super) fn collection_before(used:usize) {retirement_event(1,used,0,true);}
    pub(super) fn collection_after(used:usize) {retirement_event(2,used,0,true);}
    pub(super) fn retirement_events_armed()->bool {
        matches!(RETIREMENT_EVENTS.try_with(|cell|cell.get().armed),Ok(true))
    }
    pub(super) fn invalidate_retirement_events() {
        let _=RETIREMENT_EVENTS.try_with(|cell| {
            let state=cell.get();cell.set(RetirementEvents {invalid:true,..state});
        });
    }
    pub(crate) fn arm_retirement_events() {
        RETIREMENT_EVENTS.with(|cell| {
            assert!(!cell.get().armed,"overlapping retirement observation");
            cell.set(RetirementEvents {armed:true,..RetirementEvents::default()});
        });
    }
    pub(crate) fn disarm_retirement_events()->RetirementEvents {
        RETIREMENT_EVENTS.try_with(|cell| {
            let mut state=cell.get();
            state.invalid|=std::thread::panicking() || state.emitting;
            cell.set(RetirementEvents {armed:false,..state});state
        }).unwrap_or(RetirementEvents {invalid:true,..RetirementEvents::default()})
    }

    pub(crate) fn collection_probes_empty<C>(root:&super::ImportRoot<C>)->bool {
        let state=root.state.lock().unwrap();
        let custody=&state.payload.as_ref().expect("retained final custody").final_custody;
        custody.collection_drop_probe.is_none() && custody.collection_after_drop_probe.is_none()
    }
    pub(crate) fn outer_cover<C>(root:&super::ImportRoot<C>)->usize {
        let state=root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let outer=state.outer.as_ref().expect("actual retained outer controls");
        assert!(outer._controller.is_for(outer._root.budget()));
        outer._controller.charged_bytes().checked_add(std::mem::size_of::<OwnedBudget>()).unwrap()
    }
    pub(crate) fn outer_used<C>(root:&super::ImportRoot<C>)->usize {
        let state=root.state.lock().unwrap();
        state.outer.as_ref().expect("actual retained outer controls")._root.budget().used_bytes()
    }

    pub(crate) fn state_layout<C>()->(usize,usize) {
        (std::mem::size_of::<super::OwnerState<C>>(),std::mem::align_of::<super::OwnerState<C>>())
    }
    pub(crate) fn root_layout<C>()->(usize,usize) {
        (std::mem::size_of::<super::ImportRoot<C>>(),std::mem::align_of::<super::ImportRoot<C>>())
    }
    pub(crate) fn retiring_layout<C>()->(usize,usize) {
        // Default FinalCollection, never the caller-owned observed wrapper.
        (std::mem::size_of::<super::RetiringPayload<C>>(),std::mem::align_of::<super::RetiringPayload<C>>())
    }
    pub(crate) fn guard_layout<C>()->(usize,usize) {
        (std::mem::size_of::<MutexGuard<'_,super::OwnerState<C>>>(),std::mem::align_of::<MutexGuard<'_,super::OwnerState<C>>>())
    }
    pub(crate) fn lock_result_layout<C>()->(usize,usize) {
        (std::mem::size_of::<std::sync::LockResult<MutexGuard<'_,super::OwnerState<C>>>>(),
            std::mem::align_of::<std::sync::LockResult<MutexGuard<'_,super::OwnerState<C>>>>())
    }
    pub(crate) fn state_observation<C>(root:&Arc<super::ImportRoot<C>>)->[usize;14] {
        let state=root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (files,writer,used)=state.payload.as_ref().map_or((0,0,0),|payload|
            (payload.physical.files.len(),usize::from(payload.physical.writer.is_some()),payload.final_custody.root.budget().used_bytes()));
        [match state.stage {super::PhysicalStage::Pending=>0,super::PhysicalStage::Collecting=>1,
            super::PhysicalStage::Ready=>2,super::PhysicalStage::Failed=>3,
            super::PhysicalStage::DirectoryRetired=>4,super::PhysicalStage::Released=>5},
            usize::from(state.retire_reserved),usize::from(state.retire_attempted),usize::from(state.reader_live),
            usize::from(state.reader_claimed),usize::from(state.reader_poison),
            state.retained.as_ref().map_or(0,|root|Arc::as_ptr(root) as usize),files,writer,used,
            Arc::strong_count(root),usize::from(state.payload.is_some()),usize::from(state.reader_active),
            usize::from(state.outer.is_some())]
    }
    pub(crate) fn custody_present<C>(root:&std::sync::Weak<super::ImportRoot<C>>)->bool {
        let Some(root)=root.upgrade() else {return false;};
        let state=root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.payload.as_ref().is_some_and(|payload| {
            let custody=&payload.final_custody;
            std::ptr::eq(custody.root.budget(),custody.original.budget())
                && custody.controller.is_for(custody.original.budget())
                && custody.collection_charge.is_for(custody.original.budget())
        })
    }
    pub(crate) fn collection_cover<C>(root:&super::ImportRoot<C>)->usize {
        let state=root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.payload.as_ref().expect("retained collection").final_custody.collection_charge.payload_bytes()
    }
    pub(crate) fn collection_charged<C>(root:&super::ImportRoot<C>)->usize {
        let state=root.state.lock().unwrap();
        state.payload.as_ref().expect("retained collection").final_custody.collection_charge.charged_bytes()
    }
    pub(crate) fn tensor_count<C>(root:&super::ImportRoot<C>)->usize {
        let state=root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.payload.as_ref().expect("retained inventory").physical.inventory.tensors.len()
    }
    pub(crate) fn poison_lock<C>(root:&super::ImportRoot<C>)->bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard=root.state.lock().unwrap();panic!("test-only poisoned original import lock");
        })).is_err()
    }
    pub(crate) fn lock_poisoned<C>(root:&super::ImportRoot<C>)->bool {root.state.is_poisoned()}

    pub(crate) enum TensorFault {Rank,Dtype,Scale,ScaleIndex,Begin,End,Shape}
    enum SavedTensorField {
        Rank(usize),Dtype(crate::verified_source::raw::RawScalarType),Scale(Option<String>),
        ScaleIndex(Option<usize>),Begin(u64),End(u64),Shape(usize),
    }
    pub(crate) struct TensorFaultRestore<'a,C> {
        root:&'a super::ImportRoot<C>,tensor:usize,saved:Option<SavedTensorField>,
    }
    pub(crate) fn fault_tensor_field<C>(root:&super::ImportRoot<C>,tensor:usize,fault:TensorFault)->TensorFaultRestore<'_,C> {
        let mut state=root.state.lock().unwrap();
        let selected=&mut state.payload.as_mut().expect("retained inventory").physical.inventory.items[0].tensors[tensor];
        let saved=match fault {
            TensorFault::Rank=>SavedTensorField::Rank(std::mem::replace(&mut selected.rank,2)),
            TensorFault::Dtype=>SavedTensorField::Dtype(std::mem::replace(&mut selected.dtype,crate::verified_source::raw::RawScalarType::F32Le)),
            TensorFault::Scale=>SavedTensorField::Scale(selected.scale.replace("foreign.scale".into())),
            TensorFault::ScaleIndex=>SavedTensorField::ScaleIndex(selected.scale_index.replace(0)),
            TensorFault::Begin=>{let old=selected.begin;selected.begin=old.checked_add(1).unwrap();SavedTensorField::Begin(old)},
            TensorFault::End=>{let old=selected.end;selected.end=old.checked_add(2).unwrap();SavedTensorField::End(old)},
            TensorFault::Shape=>{let old=selected.shape[0];selected.shape[0]=old.checked_add(1).unwrap();SavedTensorField::Shape(old)},
        };
        TensorFaultRestore {root,tensor,saved:Some(saved)}
    }
    impl<C> Drop for TensorFaultRestore<'_,C> {
        fn drop(&mut self) {
            let mut state=self.root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let selected=&mut state.payload.as_mut().expect("retained inventory").physical.inventory.items[0].tensors[self.tensor];
            match self.saved.take().expect("one fault restoration") {
                SavedTensorField::Rank(value)=>selected.rank=value,SavedTensorField::Dtype(value)=>selected.dtype=value,
                SavedTensorField::Scale(value)=>selected.scale=value,SavedTensorField::ScaleIndex(value)=>selected.scale_index=value,
                SavedTensorField::Begin(value)=>selected.begin=value,SavedTensorField::End(value)=>selected.end=value,
                SavedTensorField::Shape(value)=>selected.shape[0]=value,
            }
        }
    }

    pub(crate) struct OriginalSwap<'a,C> {left:&'a super::ImportRoot<C>,right:&'a super::ImportRoot<C>}
    fn exchange_original<C>(left:&super::ImportRoot<C>,right:&super::ImportRoot<C>) {
        assert!(!std::ptr::eq(left,right));
        if (left as *const _ as usize)>(right as *const _ as usize) {return exchange_original(right,left);}
        let mut left=left.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut right=right.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let a=&mut left.payload.as_mut().expect("live left custody").final_custody.original;
        let b=&mut right.payload.as_mut().expect("live right custody").final_custody.original;
        assert!(!a.same_origin(b));std::mem::swap(a,b);
    }
    pub(crate) fn swap_originals<'a,C>(left:&'a super::ImportRoot<C>,right:&'a super::ImportRoot<C>)->OriginalSwap<'a,C> {
        exchange_original(left,right);OriginalSwap {left,right}
    }
    impl<C> Drop for OriginalSwap<'_,C> {
        fn drop(&mut self) {exchange_original(self.left,self.right);}
    }
    pub(crate) struct ControllerCapacityFault<'a,C> {root:&'a super::ImportRoot<C>,capacity:usize}
    pub(crate) fn empty_controller<C>(root:&super::ImportRoot<C>)->ControllerCapacityFault<'_,C> {
        let mut state=root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let controller=&mut state.payload.as_mut().expect("retained controller").final_custody.controller;
        let capacity=controller.payload_bytes();controller.resize_payload(0).unwrap();
        ControllerCapacityFault {root,capacity}
    }
    impl<C> Drop for ControllerCapacityFault<'_,C> {
        fn drop(&mut self) {
            let mut state=self.root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            state.payload.as_mut().expect("retained controller").final_custody.controller.resize_payload(self.capacity).unwrap();
        }
    }

    pub(crate) fn observe_backing_drops<C>(root:&super::ImportRoot<C>) {
        let mut state=root.state.lock().unwrap();
        let payload=state.payload.as_mut().expect("retained backing");
        let cover=payload.final_custody.collection_charge.charged_bytes();
        for file in &mut payload.physical.files {
            file.observe=Some((payload.final_custody.root.try_clone().unwrap(),cover));
        }
    }

    pub(crate) fn reader_failed<C>(root:&super::ImportRoot<C>)->bool {
        let state=root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.reader_poison
    }
    pub(crate) fn reader_state_refused<C>(root:&super::ImportRoot<C>)->bool {
        let state=root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        super::check_reader(&state).is_err()
    }

    pub(crate) fn used_bytes<C>(root:&super::ImportRoot<C>)->usize {
        let state=root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match &state.payload {
            Some(payload)=>payload.final_custody.root.budget().used_bytes(),
            None=>state.outer.as_ref().expect("retained outer custody")._root.budget().used_bytes(),
        }
    }

    /// Closed fault: exchange genuinely ingested backing between two live,
    /// independently charged owners. Original Weak identities stay untouched.
    /// The token borrows both owners, cloning neither root nor backing. Restore
    /// only during teardown after refusal; restoration never repairs the latch.
    pub(crate) struct BackingSwap<'a,C> {
        left:&'a super::ImportRoot<C>,right:&'a super::ImportRoot<C>,file:usize,
    }
    pub(crate) fn swap_backing_files<'a,C>(left:&'a super::ImportRoot<C>,
        right:&'a super::ImportRoot<C>,file:usize,
    )->BackingSwap<'a,C> {
        assert!(!std::ptr::eq(left,right));
        exchange_backing_files(left,right,file);
        BackingSwap {left,right,file}
    }
    fn exchange_backing_files<C>(left:&super::ImportRoot<C>,right:&super::ImportRoot<C>,file:usize) {
        // Fixed address order also makes opposite-direction test faults safe.
        if (left as *const _ as usize)>(right as *const _ as usize) {
            return exchange_backing_files(right,left,file);
        }
        let mut left=left.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut right=right.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let left=left.payload.as_mut().expect("live left owner");
        let right=right.payload.as_mut().expect("live right owner");
        assert!(!std::ptr::eq(left.final_custody.original.budget(),right.final_custody.original.budget()));
        let left=left.physical.files.get_mut(file).expect("left ingested backing");
        let right=right.physical.files.get_mut(file).expect("right ingested backing");
        let a=left.file.as_ref().expect("live left backing");
        let b=right.file.as_ref().expect("live right backing");
        assert!(!Arc::ptr_eq(a,b));
        assert_eq!(a.size(),b.size());assert_eq!(a.digest(),b.digest());
        std::mem::swap(&mut left.file,&mut right.file);
    }
    impl<C> Drop for BackingSwap<'_,C> {
        fn drop(&mut self) {exchange_backing_files(self.left,self.right,self.file);}
    }

    /// Debit/check the caller's genuine sibling against the ACTUAL retained
    /// controller. No replacement payer, copied ledger, or failure reset.
    pub(crate) fn pay_original_sibling<C>(root:&super::ImportRoot<C>,
        sibling:&crate::original_source::OriginalSourcePlan,work:u64,
    )->Result<(),crate::original_source::Error> {
        let state=root.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let custody=&state.payload.as_ref().expect("retained original custody").final_custody;
        assert!(sibling.same_origin(&custody.original));
        assert!(std::ptr::eq(custody.root.budget(),custody.original.budget()));
        assert!(custody.controller.is_for(custody.original.budget()));
        sibling.prepay_primitive_work(&custody.controller,work)
    }

    thread_local! {
        pub(crate) static WRITER_FACTORIES:std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub(crate) static BACKING_DROP: std::cell::Cell<Option<(bool, usize, usize)>> = const { std::cell::Cell::new(None) };
        pub(crate) static READER_PROBES: std::cell::Cell<[usize; 7]> = const { std::cell::Cell::new([0; 7]) };
        pub(crate) static READER_ALLOC_FAULT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        pub(crate) static READER_IO_FAULT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    }

    pub(crate) fn reader_probe(i: usize) {
        READER_PROBES.with(|n| {
            let mut v = n.get();
            v[i] += 1;
            n.set(v);
        });
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct PayloadDrop {
        pub(crate) at: usize,
        pub(crate) covering_lease_live: bool,
        pub(crate) header_live: bool,
        pub(crate) directory_live: bool,
    }

    pub(crate) struct DropTrace {
        pub(crate) counter: OwnedBudget,
        pub(crate) state: Mutex<DropTraceState>,
    }
    #[derive(Clone, Copy)]
    pub(crate) struct DropTraceState {
        pub(crate) next: usize,
        pub(crate) covering_lease_live: bool,
        pub(crate) header_live: bool,
        pub(crate) payload: Option<PayloadDrop>,
        pub(crate) lease_retiring_at: Option<usize>,
        pub(crate) header_retiring_at: Option<usize>,
        pub(crate) before_guard_used: Option<usize>,
        pub(crate) at_header_used: Option<usize>,
        pub(crate) after_guard_used: Option<usize>,
        pub(crate) lease_retired_at: Option<usize>,
    }
    impl DropTraceState {
        pub(crate) fn tick(&mut self) -> usize {
            let at = self.next;
            self.next = at + 1;
            at
        }
    }
    impl DropTrace {
        pub(crate) fn lock(&self) -> MutexGuard<'_, DropTraceState> {
            // Observation-only state: a prior failed assertion must not introduce a
            // poison panic in a destructor and mask the original error/unwind.
            // No guard escapes an observation or spans owner/lease destruction.
            self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
        }

        pub(crate) fn snapshot(&self) -> DropTraceState {
            *self.lock()
        }

        pub(crate) fn tick(&self) -> usize {
            self.lock().tick()
        }
    }

    pub(crate) enum ProbeKind {
        Header,
        CoveringLease,
        AfterCoveringLease,
    }

    /// Observation only, never a lease or runtime capability. The non-cloneable
    /// covering-lease witness occupies the field immediately BEFORE that exact guard;
    /// Rust field-drop order makes its LIVE state conservative: while LIVE, that
    /// guard's destructor cannot have begun. Ingress moves it with the actual guard,
    /// not with the replacement zero lease. No aggregate budget inequality is used.
    pub(crate) struct DropProbe {
        pub(crate) trace: Arc<DropTrace>,
        pub(crate) kind: ProbeKind,
    }
    impl Drop for DropProbe {
        fn drop(&mut self) {
            let used = self.trace.counter.budget().used_bytes();
            let mut trace = self.trace.lock();
            match self.kind {
                ProbeKind::Header => {
                    trace.at_header_used = Some(used);
                    assert!(std::mem::replace(&mut trace.header_live, false));
                    trace.header_retiring_at = Some(trace.tick());
                }
                ProbeKind::CoveringLease => {
                    trace.before_guard_used = Some(used);
                    assert!(std::mem::replace(&mut trace.covering_lease_live, false));
                    trace.lease_retiring_at = Some(trace.tick());
                }
                ProbeKind::AfterCoveringLease => {
                    trace.after_guard_used = Some(used);
                    trace.lease_retired_at = Some(trace.tick());
                }
            }
        }
    }
}
