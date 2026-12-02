//! Precollection client ownership; no fresh counter at the collected-header join.
use super::*;
use crate::replicated_decoder::sdk::{SourceRequestProgram, SourceStorage};

macro_rules! header_allocation_legacy { () => { |_|Error::Allocation }; }
macro_rules! header_activation_legacy { () => { |n|u32::try_from(n).ok() }; }
macro_rules! header_bounds_legacy { () => { |_| Error::Bounds }; }
macro_rules! header_allocation_t09 { () => { t09_allocation }; }
macro_rules! header_activation_t09 { () => { t09_activation }; }
macro_rules! header_bounds_t09 { () => { t09_bounds }; }

fn t09_allocation(_: std::collections::TryReserveError) -> Error { Error::Allocation }
fn t09_bounds<E>(_: E) -> Error { Error::Bounds }
fn t09_activation(n: u64) -> Option<u32> { u32::try_from(n).ok() }

macro_rules! header_capacity_error {
    () => { Error::Bounds };
    ($error:expr) => { $error };
}

// Function-item expansion: no additional runtime block, reference alias, helper
// frame or Stage endpoint on either legacy function. Capture finish locals.
macro_rules! header_payload_function {
    (
        @shared
        $(#[$attr:meta])* $vis:vis fn $name:ident($($args:tt)*) -> $result:ty;
        helpers($resize:ident, $visits:ident, $allocation:ident, $activation_mapper:ident);
        $(bounds($bound_error:expr);)?
        before { $($before:tt)* }
        owners($original:tt, $experiment:tt, $root:tt);
        dimensions($rows:ident, $outputs:ident);
        identities($session:ident, $source:ident, $composition:ident);
        locals($schema:ident, $metadata:ident, $manifest_charge:ident,
               $bytes:ident, $params:ident, $activation:ident,
               $manifest:ident, $collection_charge:ident);
        manifest_reservation { $($manifest_reservation:tt)* }
        pre_copy { $($pre_copy:tt)* }
        collection_reservation { $($collection_reservation:tt)* }
        after { $($after:tt)* }
    ) => {
        $(#[$attr])* $vis fn $name($($args)*) -> $result {
            $($before)*
            let $schema="pllm.replicated-decoder.manifest.v1";
            let $metadata=plus(size_of::<Manifest>(),plus($schema.len(),$original.raw_configuration().len())?)?;
            $($manifest_reservation)*
            $resize(&$original,&mut $manifest_charge,$metadata,$visits($original.raw_configuration().len())?)?;
            $($pre_copy)*
            let mut $bytes=Vec::new();
            $bytes.try_reserve_exact($original.raw_configuration().len()).map_err($allocation!())?;
            if $bytes.capacity()!=$original.raw_configuration().len() {return Err(header_capacity_error!($($bound_error)?));}
            $bytes.extend_from_slice($original.raw_configuration());
            let $params=&$experiment.payload().value()["pipeline"]["components"]["linear"]["params"];
            let $activation=$params["max_abs_activation"].as_u64().and_then($activation_mapper!()).ok_or(Error::Binding)?;
            let $manifest=Manifest {schema:$schema.into(),weights:WeightMode::Public,
                execution:ExecutionPolicy {range_policy:RangePolicy::Checked,max_abs_activation:$activation,..ExecutionPolicy::default()},
                config:$bytes,rows:$rows,outputs:$outputs,source:$source,composition:$composition,session:$session,
                tensors:BTreeMap::new(),norms:BTreeMap::new(),program:[0;32]};
            $($collection_reservation)*
            $($after)*
        }
    };
    (
        @pre_reserved($budget:ident)
        $(#[$attr:meta])* $vis:vis fn $name:ident($($args:tt)*) -> $result:ty;
        before { $($before:tt)* }
        owners($original:tt, $experiment:tt, $root:tt);
        dimensions($rows:ident, $outputs:ident);
        identities($session:ident, $source:ident, $composition:ident);
        locals($schema:ident, $metadata:ident, $manifest_charge:ident,
               $bytes:ident, $params:ident, $activation:ident,
               $manifest:ident, $collection_charge:ident);
        after { $($after:tt)* }
    ) => {
        header_payload_function! {
            @shared
            $(#[$attr])* $vis fn $name($($args)*) -> $result;
            helpers(t09_resize, t09_config_copy_visits, header_allocation_t09, header_activation_t09);
            before { $($before)* }
            owners($original, $experiment, $root);
            dimensions($rows, $outputs);
            identities($session, $source, $composition);
            locals($schema, $metadata, $manifest_charge,
                   $bytes, $params, $activation, $manifest, $collection_charge);
            manifest_reservation {}
            pre_copy {
                let peak = $budget.budget().used_bytes()
                    .checked_add(original_source::BOOTSTRAP_CONFIG_BYTES)
                    .ok_or(Error::Bounds)?;
                if peak > MAX_PROGRAM_BYTES {
                    return Err(Error::Bounds);
                }
                $budget.budget().admit_peak(peak).map_err(header_bounds_t09!())?;
            }
            collection_reservation {}
            after { $($after)* }
        }
    };
    (
        $(#[$attr:meta])* $vis:vis fn $name:ident($($args:tt)*) -> $result:ty;
        before { $($before:tt)* }
        owners($original:tt, $experiment:tt, $root:tt);
        dimensions($rows:ident, $outputs:ident);
        identities($session:ident, $source:ident, $composition:ident);
        locals($schema:ident, $metadata:ident, $manifest_charge:ident,
               $bytes:ident, $params:ident, $activation:ident,
               $manifest:ident, $collection_charge:ident);
        after { $($after:tt)* }
    ) => {
        header_payload_function! {
            @shared
            $(#[$attr])* $vis fn $name($($args)*) -> $result;
            helpers(resize, config_copy_visits, header_allocation_legacy, header_activation_legacy);
            before { $($before)* }
            owners($original, $experiment, $root);
            dimensions($rows, $outputs);
            identities($session, $source, $composition);
            locals($schema, $metadata, $manifest_charge,
                   $bytes, $params, $activation, $manifest, $collection_charge);
            manifest_reservation {
                let mut $manifest_charge=$root.charge_external(0).map_err(|_|Error::Bounds)?;
            }
            pre_copy {}
            collection_reservation {
                let $collection_charge=$root.charge_external(0).map_err(|_|Error::Bounds)?;
            }
            after { $($after)* }
        }
    };
}

#[path = "source_geometry.rs"]
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::replicated_decoder) mod source_geometry;

#[path = "../verified_source/raw_owner.rs"]
mod raw_owner;
// Lifecycle fixture stays mounted beneath ORIGINAL ingress custody. This alias
// adds no ordinary-build reader visibility or public reader/window interface.
#[cfg(feature = "lifecycle-test-support")]
pub(in crate::replicated_decoder) use raw_owner::RawReader as LifecycleReader;
pub(in crate::replicated_decoder) use raw_owner::{
    HostRawExpectations, RawHost, RawGraph, RawReader, RawTensor, RawWindow,
    AdmittedRawInput, PrivateSourceInstance, RawLookupActivation,
};
#[cfg(test)]
thread_local! { static HEADER_FACTORIES:std::cell::Cell<usize>=const {std::cell::Cell::new(0)}; }

/// Private common move capsule. Only this module and original worker ingress
/// construct it; no constructor accepts a caller Budget or source/registry seal.
/// Pending preparation keeps this capsule intact until its last fallible call.
/// Declaration order retires directory/original/raw before controller/root on
/// refusal/unwind; this is not an escaped-Arc or allocator-cleanup funding proof.
pub(super) struct OwnedSourceIngress {
    pub(super) directory: Option<Arc<snapshot_directory::OwnedSnapshotDirectory>>,
    pub(super) original: OriginalSourcePlan,
    pub(super) raw: SourceIngressRaw,
    pub(super) limits: original_source::Limits,
    pub(super) storage: SourceStorage,
    pub(super) controller: OwnedExternalCharge,
    pub(super) root: OwnedBudget,
}

/// Born BEFORE the collector's first record or coefficient. Manifest is an
/// unpublished descriptor; its program stays zero until real compilation.
pub(in crate::replicated_decoder) struct SourceHeaderEntry {
    // Observation only: first field marks intact-header destruction; consuming
    // header transitions retire this witness too, not the moved resources.
    #[cfg(test)]
    header_drop_probe: Option<handoff_tests::DropProbe>,
    // Child-private provisioner; legacy begin never supplies raw authority.
    raw_premise: Option<raw_owner::TrustedRawPremise>,
    manifest: Manifest,
    directory: Option<Arc<snapshot_directory::OwnedSnapshotDirectory>>,
    original: OriginalSourcePlan,
    experiment: OwnedCharged<json::ImportedValue>,
    limits: original_source::Limits,
    #[cfg(test)]
    retirement_manifest_before: append_retirement_support::Sentinel,
    manifest_charge: OwnedExternalCharge,
    #[cfg(test)]
    retirement_manifest_after: append_retirement_support::Sentinel,
    // The non-cloneable probe retires immediately BEFORE this exact guard.
    #[cfg(test)]
    collection_drop_probe: Option<handoff_tests::DropProbe>,
    #[cfg(test)]
    retirement_collection_before: append_retirement_support::Sentinel,
    collection_charge: OwnedExternalCharge,
    #[cfg(test)]
    retirement_collection_after: append_retirement_support::Sentinel,
    #[cfg(test)]
    collection_after_drop_probe: Option<handoff_tests::DropProbe>,
    controller: OwnedExternalCharge,
    root: OwnedBudget,
    failed: bool,
    candidate_directory: bool,
}

// Payload first, guards next. Borrowed staging never takes the Geometry owner.
pub(crate) struct RawHeaderStage {
    manifest: Manifest,
    manifest_charge: OwnedExternalCharge,
    collection_charge: OwnedExternalCharge,
}

// Disconnected T09 body. Genuine T predecessor funding/custody must be closed
// before its sole original-source bridge may be invoked.
header_payload_function! {
    @pre_reserved(budget)
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_t_header(
        original: &OriginalSourcePlan,
        experiment: &OwnedCharged<json::ImportedValue>,
        budget: &OwnedBudget,
        rows: usize,
        outputs: usize,
        session: [u8; 32],
        source: [u8; 32],
        composition: [u8; 32],
        mut manifest_charge: OwnedExternalCharge,
        collection_charge: OwnedExternalCharge,
    ) -> Result<RawHeaderStage, Error>;
    before {}
    owners(original,experiment,budget);
    dimensions(rows,outputs); identities(session,source,composition);
    locals(schema,metadata,manifest_charge,bytes,params,activation,manifest,collection_charge);
    after {
        Ok(RawHeaderStage {manifest,manifest_charge,collection_charge})
    }
}

const HEADER_PREMISE_OPTION_BYTES: usize = size_of::<Option<raw_owner::TrustedRawPremise>>();

/// Disconnected T09 descriptor. No production caller, charge, runtime quote,
/// token, activation or adopted total. Exact named items bind this compilation
/// unit only; lookup specialization additionally requires serde_json default,std.
#[allow(dead_code)]
pub(in crate::replicated_decoder) mod stage_t_header_census {
    use super::*;
    use original_source::{fixed_add, fixed_mul, fixed_sum, fixed_u64,
        HEADER_ORIGINAL_ABI, HEADER_ORIGINAL_CAPACITY, HEADER_ORIGINAL_IMPORTS,
        HEADER_ORIGINAL_TABLES, HEADER_ORIGINAL_POISON};
    use pllm_garble::shared_allocation::{Budget, Error as N};
    use std::{cmp::Ordering, collections::TryReserveError, convert::Infallible,
        mem::align_of, num::TryFromIntError, ops::ControlFlow,
        sync::atomic::{AtomicUsize, Ordering as AtomicOrdering}};
    type D = Error;
    type O = original_source::Error;
    type Q = OwnedExternalCharge;
    type H = RawHeaderStage;
    type E = OwnedCharged<json::ImportedValue>;
    type Id = [u8;32];
    type TensorMap = BTreeMap<String,SourceTensor>;
    type Value = serde_json::Value;
    type Object = serde_json::Map<String,Value>;
    type Tree = BTreeMap<String,Value>;
    type Fields = (String,WeightMode,ExecutionPolicy,Vec<u8>,usize,usize,Id,Id,Id,TensorMap,SourceNorms,Id);
    const CMAX: usize = original_source::BOOTSTRAP_CONFIG_BYTES;
    pub(in crate::replicated_decoder) const NODES: usize = 65536;
    const SCHEMA: &str = "pllm.replicated-decoder.manifest.v1";
    pub(in crate::replicated_decoder) const KEYS: [&str;5] = ["pipeline","components","linear","params","max_abs_activation"];
    pub(in crate::replicated_decoder) const LENGTHS: [usize;5] = [8,10,6,6,18];

    #[derive(Clone,Copy,Debug,Eq,PartialEq)]
    struct Row { k:u64, v:u64, p:u64, s:usize }
    const ZERO: Row = Row { k:0,v:0,p:0,s:0 };
    const fn row(k:usize,v:usize,p:usize,s:usize) -> Row {
        Row {k:fixed_u64(k),v:fixed_u64(v),p:fixed_u64(p),s}
    }
    const fn add(a:Row,b:Row) -> Row {
        Row {k:match a.k.checked_add(b.k){Some(n)=>n,None=>panic!("T09 K overflow")},
            v:match a.v.checked_add(b.v){Some(n)=>n,None=>panic!("T09 V overflow")},
            p:match a.p.checked_add(b.p){Some(n)=>n,None=>panic!("T09 P overflow")},s:fixed_add(a.s,b.s)}
    }
    const fn repeat(n:usize,a:Row) -> Row {
        let n64=fixed_u64(n);
        Row {k:match n64.checked_mul(a.k){Some(n)=>n,None=>panic!("T09 K product")},
            v:match n64.checked_mul(a.v){Some(n)=>n,None=>panic!("T09 V product")},
            p:match n64.checked_mul(a.p){Some(n)=>n,None=>panic!("T09 P product")},s:fixed_mul(n,a.s)}
    }
    const fn sum(xs:&[Row]) -> Row {
        let mut out=ZERO; let mut i=0;
        while i<xs.len(){out=add(out,xs[i]);i=fixed_add(i,1);} out
    }
    const fn work(x:Row) -> u64 {
        match x.v.checked_add(x.p) {Some(vp)=>match x.k.checked_add(vp){Some(w)=>w,None=>panic!("T09 work")},None=>panic!("T09 work")}
    }
    pub(in crate::replicated_decoder) type Abi = [usize;2];
    pub(in crate::replicated_decoder) type Cell = (usize,usize,usize,usize,bool);
    pub(in crate::replicated_decoder) type Site = (&'static str,&'static str,[u64;3],usize,[Cell;4],usize);
    const EMPTY: Cell = (0,1,0,1,false);
    const fn abi<T>() -> Abi {[size_of::<T>(),align_of::<T>()]}
    const fn cell<T>(en:bool) -> Cell {(size_of::<T>(),align_of::<T>(),size_of::<&mut T>(),align_of::<&mut T>(),en)}
    const fn site(id:&'static str,kind:&'static str,r:Row,cs:[Cell;4],n:usize) -> Site {
        (id,kind,[r.k,r.v,r.p],r.s,cs,n)
    }
    const fn c<A,T>(id:&'static str,en:bool) -> Site {
        let bytes=fixed_mul(2,fixed_add(size_of::<A>(),size_of::<T>()));
        site(id,"C",row(1,1,bytes,bytes),[cell::<A>(false),cell::<A>(false),cell::<T>(en),cell::<T>(en)],4)
    }
    const fn b<T>(id:&'static str,en:bool) -> Site {
        let bytes=fixed_mul(2,size_of::<T>());
        site(id,"B",row(0,1,bytes,bytes),[cell::<T>(en),cell::<T>(en),EMPTY,EMPTY],2)
    }
    const fn h<T>(id:&'static str,en:bool) -> Site {
        site(id,"H",row(0,1,fixed_add(size_of::<T>(),fixed_mul(2,size_of::<bool>())),
            fixed_add(size_of::<T>(),size_of::<bool>())),[cell::<T>(en),cell::<bool>(false),EMPTY,EMPTY],2)
    }
    const fn q<T,X>(id:&'static str) -> Site {
        type Resid<X> = Result<Infallible,X>;
        type Flow<T,X> = ControlFlow<Resid<X>,T>;
        site(id,"Q",row(0,2,fixed_sum(&[size_of::<Result<T,X>>(),fixed_mul(2,size_of::<Flow<T,X>>()),
            size_of::<T>(),fixed_mul(2,size_of::<Resid<X>>()),size_of::<X>()]),
            fixed_sum(&[size_of::<Flow<T,X>>(),size_of::<Resid<X>>(),size_of::<T>(),size_of::<X>()])),
            [cell::<Flow<T,X>>(true),cell::<Resid<X>>(true),cell::<T>(false),cell::<X>(true)],4)
    }
    const fn t<T>(id:&'static str,n:usize,events:usize) -> Site {
        site(id,"traffic",row(0,events,fixed_mul(n,size_of::<T>()),0),[EMPTY;4],0)
    }
    const fn control(s:Site) -> Row {Row{k:s.2[0],v:s.2[1],p:s.2[2],s:s.3}}
    const fn retirement(c:Cell) -> Row {
        // Same logical Z convention as spend/finish; backing destruction separate.
        row(1,if c.4 {1}else{0},fixed_mul(2,c.2),c.2)
    }
    const fn descriptor(xs:&[Site]) -> Row {
        let mut out=ZERO;let mut i=0;
        while i<xs.len(){out=add(out,control(xs[i]));let mut j=0;
            while j<xs[i].5 {out=add(out,retirement(xs[i].4[j]));j=fixed_add(j,1);}
            i=fixed_add(i,1);}out
    }

    const HC: &[Site] = &[
        // HC00 C is imported exactly once as HB06/HC00, including whole tuples.
        t::<(&OriginalSourcePlan,&E,&OwnedBudget,usize,usize,Id,Id,Id,Q,Q)>("HC00.parameter.bindings",1,10),
        t::<Q>("HC00.manifest.mut.binding",1,0),
        b::<&str>("HC01.schema",false),c::<(&str,),usize>("HC01.schema.len",false),
        c::<(),usize>("HC01.size_of.Manifest",false),
        q::<usize,D>("HC01.inner.plus.question"),q::<usize,D>("HC01.outer.plus.question"),
        b::<usize>("HC01.metadata",false),
        c::<(usize,),Result<u64,D>>("HC02.t09_config_copy_visits",true),b::<usize>("HC02.one",false),
        c::<(usize,usize),Option<usize>>("HC02.checked_add",true),b::<D>("HC02.eager.Bounds",true),
        c::<(Option<usize>,D),Result<usize,D>>("HC02.ok_or",true),q::<usize,D>("HC02.inner.question"),
        c::<(usize,),Result<u64,TryFromIntError>>("HC02.u64.try_from",true),
        t::<Result<u64,D>>("HC02.t09_config_copy_visits.tail",2,0),q::<u64,D>("HC02.visits.question"),
        b::<&&OriginalSourcePlan>("HC02.original.reborrow",false),
        b::<&OriginalSourcePlan>("HC02.original.coerce",false),b::<&mut Q>("HC02.manifest.loan",false),
        q::<(),D>("HC02.resize.question"),
        c::<(usize,usize),Option<usize>>("HC03.checked_add.CMAX",true),b::<usize>("HC03.CMAX",false),
        b::<D>("HC03.eager.Bounds",true),c::<(Option<usize>,D),Result<usize,D>>("HC03.ok_or",true),
        q::<usize,D>("HC03.peak.question"),b::<usize>("HC03.peak",false),
        t::<usize>("HC03.cap.compare",2,1),b::<bool>("HC03.cap.greater",false),h::<bool>("HC03.cap.if",false),
        b::<D>("HC03.cap.Bounds",true),b::<Result<H,D>>("HC03.cap.Err",true),t::<Result<H,D>>("HC03.cap.return",2,0),
        q::<(),D>("HC03.admit.question"),
        c::<(),Vec<u8>>("HC04.Vec.new",false),b::<Vec<u8>>("HC04.bytes",false),
        b::<usize>("HC04.Vec.new.len.zero",false),b::<usize>("HC04.Vec.new.capacity.zero",false),
        b::<&mut Vec<u8>>("HC04.reserve.loan",false),
        c::<(&mut Vec<u8>,usize),Result<(),TryReserveError>>("HC04.try_reserve_exact",true),
        q::<(),D>("HC04.reserve.question"),
        c::<(&Vec<u8>,),usize>("HC04.capacity",false),t::<usize>("HC04.capacity.field.read",1,0),
        t::<usize>("HC04.capacity.compare",2,1),b::<bool>("HC04.capacity.not_equal",false),
        h::<bool>("HC04.capacity.if",false),b::<D>("HC04.capacity.Bounds",true),
        b::<Result<H,D>>("HC04.capacity.Err",true),t::<Result<H,D>>("HC04.capacity.return",2,0),
        b::<&mut Vec<u8>>("HC04.copy.loan",false),
        c::<(&mut Vec<u8>,&[u8]),()>("HC04.extend_from_slice",false),
        t::<usize>("HC04.copy.length.read.write",2,1),
        c::<(&E,),&json::ImportedValue>("HC05.E.payload",false),b::<&json::ImportedValue>("HC05.payload.loan",false),
        t::<&json::ImportedValue>("HC05.payload.return",2,0),
        c::<(&json::ImportedValue,),&Value>("HC05.ImportedValue.value",false),b::<&Value>("HC05.value.loan",false),
        t::<&Value>("HC05.value.return",2,0),b::<&Value>("HC05.params",false),
        c::<(&Value,),Option<u64>>("HC06.as_u64",true),h::<&Value>("HC06.Value.match",false),
        c::<(&serde_json::Number,),Option<u64>>("HC06.Number.as_u64",true),
        h::<&serde_json::Number>("HC06.Number.match",false),
        b::<Option<u64>>("HC06.as_u64.Some",true),b::<Option<u64>>("HC06.as_u64.None",true),
        c::<(u64,),Result<u32,TryFromIntError>>("HC06.u32.try_from",true),
        c::<(Result<u32,TryFromIntError>,),Option<u32>>("HC06.Result.ok",true),
        h::<Result<u32,TryFromIntError>>("HC06.Result.ok.match",true),
        b::<Option<u32>>("HC06.Result.ok.Some",true),b::<Option<u32>>("HC06.Result.ok.None",true),
        t::<TryFromIntError>("HC06.Result.ok.discard.error",1,0),
        b::<D>("HC06.eager.Binding",true),c::<(Option<u32>,D),Result<u32,D>>("HC06.ok_or",true),
        q::<u32,D>("HC06.activation.question"),b::<u32>("HC06.activation",false),
        c::<(&str,),String>("HC07.Into.String",false),c::<(&str,),String>("HC07.From.str",false),
        c::<(&str,),String>("HC07.str.to_owned",false),
        b::<String>("HC07.String",false),t::<usize>("HC07.String.fields",3,0),
        c::<(),ExecutionPolicy>("HC07.ExecutionPolicy.default",false),
        b::<RangePolicy>("HC07.default.Static",true),b::<u32>("HC07.default.activation",false),
        b::<LookupPolicy>("HC07.default.PerToken",true),b::<SelectionPolicy>("HC07.default.Expanded",true),
        b::<PeerTransport>("HC07.default.Http",true),b::<ExecutionPolicy>("HC07.default.struct",false),
        b::<RangePolicy>("HC07.Checked",true),t::<u32>("HC07.activation.field",1,0),
        t::<LookupPolicy>("HC07.update.lookup.move",1,0),
        t::<SelectionPolicy>("HC07.update.selection.move",1,0),
        t::<PeerTransport>("HC07.update.transport.move",1,0),
        b::<ExecutionPolicy>("HC07.policy.struct",false),
        c::<(),TensorMap>("HC08.tensors.new",false),c::<(),SourceNorms>("HC08.norms.new",false),
        b::<WeightMode>("HC08.Public",true),b::<Id>("HC08.program.zero",false),
        b::<String>("HC08.schema.field.move",false),b::<WeightMode>("HC08.weights.field",true),
        b::<ExecutionPolicy>("HC08.execution.field.move",false),b::<Vec<u8>>("HC08.config.field.move",false),
        b::<usize>("HC08.rows.field",false),b::<usize>("HC08.outputs.field",false),
        b::<Id>("HC08.source.field",false),b::<Id>("HC08.composition.field",false),b::<Id>("HC08.session.field",false),
        b::<TensorMap>("HC08.tensors.field.move",false),b::<SourceNorms>("HC08.norms.field.move",false),
        b::<Id>("HC08.program.field",false),b::<Manifest>("HC08.Manifest.literal",false),
        b::<Manifest>("HC08.manifest.binding",false),b::<Manifest>("HC08.H.manifest.field.move",false),
        b::<Q>("HC08.H.manifest_charge.field.move",false),b::<Q>("HC08.H.collection_charge.field.move",false),
        b::<H>("HC08.H.literal",false),b::<Result<H,D>>("HC08.Ok.H",true),
        t::<Result<H,D>>("HC08.return",2,0),
    ];
    const RAW_LEN: &[Site] = &[c::<(&[u8],),usize>("slice.len",false),t::<usize>("slice.len.read",1,0)];
    const PLUS: &[Site] = &[
        c::<(usize,usize),Result<usize,D>>("plus",true),
        c::<(usize,usize),Option<usize>>("checked_add",true),b::<D>("eager.Bounds",true),
        c::<(Option<usize>,D),Result<usize,D>>("ok_or",true),t::<Result<usize,D>>("return",2,0),
    ];
    const RS: &[Site] = &[
        c::<(&OriginalSourcePlan,&mut Q,usize,u64),Result<(),D>>("RS00.t09_resize",true),
        t::<bool>("RS01.not.read",1,1),b::<bool>("RS01.not",false),h::<bool>("RS01.if",false),
        b::<D>("RS01.Binding",true),b::<Result<(),D>>("RS01.Err",true),t::<Result<(),D>>("RS01.return",2,0),
        c::<(usize,usize),usize>("RS02.max.bytes",false),q::<usize,D>("RS02.floor.question"),
        c::<(usize,usize),usize>("RS02.max.floor",false),b::<usize>("RS02.target",false),
        c::<(usize,usize),Option<usize>>("RS03.checked_sub",true),b::<D>("RS03.eager.Binding",true),
        c::<(Option<usize>,D),Result<usize,D>>("RS03.ok_or",true),q::<usize,D>("RS03.sub.question"),
        q::<usize,D>("RS03.plus.question"),b::<usize>("RS03.total",false),
        t::<usize>("RS03.cap.compare",2,1),b::<bool>("RS03.cap.greater",false),h::<bool>("RS03.cap.if",false),
        b::<D>("RS03.Bounds",true),b::<Result<(),D>>("RS03.Err",true),t::<Result<(),D>>("RS03.return",2,0),
        q::<(),D>("RS04.resize.question"),b::<&Q>("RS05.prepay.reborrow",false),q::<(),D>("RS05.prepay.question"),
        t::<Result<(),D>>("RS06.admit.tail",2,0),
    ];
    const PAYLOAD: &[Site] = &[
        c::<(&Q,),usize>("Q.payload_bytes",false),t::<usize>("charged.bytes.read",1,0),
        c::<(),usize>("size_of.Q",false),t::<usize>("subtract.operands",2,1),b::<usize>("subtract.result",false),
        t::<usize>("return",2,0),
    ];
    const USED: &[Site] = &[
        c::<(&Budget,),usize>("Budget.used_bytes",false),b::<&AtomicUsize>("used.loan",false),
        b::<AtomicOrdering>("SeqCst",true),c::<(&AtomicUsize,AtomicOrdering),usize>("Atomic.load",false),
        t::<usize>("return",2,0),
    ];
    const ADMIT: &[Site] = &[
        c::<(&Budget,usize),Result<(),N>>("Budget.admit_peak",true),t::<usize>("limit.read",1,0),
        t::<usize>("limit.compare",2,1),b::<bool>("greater",false),h::<bool>("if",false),
        b::<N>("Resource",true),b::<Result<(),N>>("Err",true),t::<Result<(),N>>("refusal.return",2,0),
        b::<&AtomicUsize>("peak.loan",false),b::<AtomicOrdering>("SeqCst",true),
        c::<(&AtomicUsize,usize,AtomicOrdering),usize>("Atomic.fetch_max",false),
        b::<()>("unit",false),b::<Result<(),N>>("Ok",true),t::<Result<(),N>>("return",2,0),
    ];
    const RESIZE: &[Site] = &[
        c::<(&mut Q,usize),Result<(),N>>("Q.resize_payload",true),c::<(),usize>("size_of.Q",false),
        c::<(usize,usize),Option<usize>>("checked_add",true),b::<N>("eager.Resource",true),
        c::<(Option<usize>,N),Result<usize,N>>("ok_or",true),q::<usize,N>("bytes.question"),
        b::<usize>("bytes",false),t::<usize>("charged.bytes.read",1,0),t::<usize>("greater.compare",2,1),
        b::<bool>("greater",false),h::<bool>("if",false),
        t::<usize>("growth.subtract",2,1),b::<usize>("growth.delta",false),
        b::<&Arc<Budget>>("growth.arc.loan",false),c::<(&Arc<Budget>,),&Budget>("growth.Arc.deref",false),
        q::<(),N>("reserve.question"),
        t::<usize>("nongrowth.subtract",2,1),b::<usize>("nongrowth.delta.including.zero",false),
        b::<&Arc<Budget>>("nongrowth.arc.loan",false),c::<(&Arc<Budget>,),&Budget>("nongrowth.Arc.deref",false),
        t::<usize>("charged.bytes.assign",1,1),b::<()>("unit",false),b::<Result<(),N>>("Ok",true),
        t::<Result<(),N>>("return",2,0),
    ];
    const RESERVE: &[Site] = &[
        c::<(&Budget,usize),Result<(),N>>("Budget.reserve_bytes",true),
        t::<usize>("limit.read",1,0),b::<&AtomicUsize>("used.loan",false),
        b::<AtomicOrdering>("fetch_update.success.SeqCst",true),b::<AtomicOrdering>("fetch_update.failure.SeqCst",true),
        // factory/F/fetch_update/resource_error rows parameterized below.
        q::<usize,N>("previous.question"),b::<usize>("previous",false),
        t::<usize>("previous.plus.bytes",2,1),b::<usize>("sum",false),
        b::<&AtomicUsize>("peak.loan",false),b::<AtomicOrdering>("peak.SeqCst",true),
        c::<(&AtomicUsize,usize,AtomicOrdering),usize>("Atomic.fetch_max",false),
        b::<()>("unit",false),b::<Result<(),N>>("Ok",true),t::<Result<(),N>>("return",2,0),
    ];
    const PROPOSAL: &[Site] = &[
        // One LOGICAL terminal proposal. Physical CAS retry count is unbounded
        // concurrency, neither claimed finite nor repeated by NODES/CMAX.
        t::<(usize,usize)>("capture.bytes.limit.read",1,0),
        c::<(usize,usize),Option<usize>>("checked_add",true),h::<Option<usize>>("match",true),
        b::<usize>("Some.next",false),t::<usize>("limit.compare",2,1),b::<bool>("less_equal",false),
        h::<bool>("guard",false),b::<Option<usize>>("Some",true),b::<Option<usize>>("None",true),
        t::<Option<usize>>("return",2,0),
    ];
    const RELEASE: &[Site] = &[
        c::<(&Budget,usize),()>("Budget.release_bytes",false),b::<&AtomicUsize>("used.loan",false),
        b::<AtomicOrdering>("SeqCst",true),c::<(&AtomicUsize,usize,AtomicOrdering),usize>("Atomic.fetch_sub",false),
        t::<()>("return",2,0),
    ];
    const DROP_Q: &[Site] = &[
        c::<(&mut Q,),()>("Q.drop",false),b::<&Arc<Budget>>("arc.loan",false),
        c::<(&Arc<Budget>,),&Budget>("Arc.deref",false),t::<usize>("bytes.read",1,0),
        c::<(&mut Arc<Budget>,),()>("Arc.field.drop.native",false),t::<usize>("bytes.endpoint",1,0),
    ];

    // Six fixed wrapper C families. This replaces, not supplements, HC05's five
    // outer indexes. No key allocation, owned Value, private BTree node ABI or Q.
    const LOOKUP_FIXED: &[Site] = &[
        b::<&str>("key.literal",false),c::<(&Value,&str),&Value>("Index.outer",false),
        c::<(&&str,&Value),Option<&Value>>("Index.borrowed.key.forward",true),
        b::<&str>("borrowed.key.deref.reborrow",false),t::<&str>("borrowed.key.forward",1,0),
        c::<(&str,&Value),Option<&Value>>("str.index_into",true),h::<&Value>("Value.Object.match",false),
        b::<&Object>("Object.loan",false),c::<(&Object,&str),Option<&Value>>("Map.get",true),
        b::<&Tree>("BTree.loan",false),c::<(&Tree,&str),Option<&Value>>("BTreeMap.get",true),
        b::<Option<&Value>>("Some",true),b::<Option<&Value>>("None",true),
        b::<&Value>("static.Null.loan",false),
        c::<(Option<&Value>,&Value),&Value>("Option.unwrap_or",false),h::<Option<&Value>>("unwrap.match",true),
        t::<Option<&Value>>("return.str",2,0),t::<Option<&Value>>("return.borrowed.key",2,0),
        t::<Option<&Value>>("return.Map",2,0),t::<Option<&Value>>("return.BTree",2,0),
        t::<&Value>("return.outer",2,0),
    ];
    const LOOKUP_ENTRY: &[Site] = &[
        c::<(&String,),&str>("String.borrow",false),c::<(&str,&str),Ordering>("str.cmp",true),
        h::<Ordering>("Ordering.match",true),c::<(&str,),usize>("stored.len",false),
        c::<(&str,),usize>("key.len",false),c::<(usize,usize),Ordering>("length.compare",true),
    ];
    const LOOKUP_NODE: &[Site] = &[
        // Opaque logical event: no invented node-pointer or private-node layout.
        site("BTree.logical.node","native",row(0,1,
            fixed_sum(&[fixed_mul(2,size_of::<usize>()),size_of::<bool>()]),
            fixed_add(size_of::<usize>(),size_of::<bool>())),
            [cell::<usize>(false),cell::<bool>(false),EMPTY,EMPTY],2),
    ];
    const LOOKUP_BYTE: &[Site] = &[
        site("byte.pair","native",row(0,1,
            fixed_sum(&[fixed_mul(2,size_of::<u8>()),size_of::<Ordering>()]),
            fixed_sum(&[fixed_mul(2,size_of::<u8>()),size_of::<Ordering>()])),
            [cell::<u8>(false),cell::<u8>(false),cell::<Ordering>(true),EMPTY],3),
        h::<Ordering>("byte.ordering",true),
    ];
    const LOOKUP_ENDPOINT: &[Site] = &[
        t::<&Value>("borrowed.result.forward",1,0),
    ];
    pub(in crate::replicated_decoder) const LOOKUP_TEMPLATES:&[(&str,&[Site])]=&[
        ("F",LOOKUP_FIXED),("E",LOOKUP_ENTRY),("J",LOOKUP_NODE),("U",LOOKUP_BYTE),("endpoints",LOOKUP_ENDPOINT),
    ];
    const fn ok_or_arms<T,X>() -> [Site;6] {
        [h::<Option<T>>("ok_or.match",true),b::<Result<T,X>>("ok_or.Ok",true),
            b::<Result<T,X>>("ok_or.Err",true),t::<T>("ok_or.success.forward",1,0),
            t::<X>("ok_or.error.forward",1,0),t::<Result<T,X>>("ok_or.return",2,0)]
    }
    const OK_USIZE_D:&[Site]=&ok_or_arms::<usize,D>();
    const OK_U32_D:&[Site]=&ok_or_arms::<u32,D>();
    const OK_USIZE_N:&[Site]=&ok_or_arms::<usize,N>();

    #[cfg(test)]
    mod equal_resize_endpoint {
        use super::*;

        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        enum OccurrenceId { Manifest, Collection }

        #[derive(Clone, Copy)]
        struct Occurrence { id: OccurrenceId, row: Row }

        struct Subtotal { occurrences: [Occurrence; 2], row: Row, work: u64 }

        const fn resize_site(id: &str) -> bool {
            !prefix(id, "growth.") && !equal(id, "reserve.question")
        }

        // ok_or's call and the whole logical Q family are in RESIZE. Its
        // separately catalogued body takes only the Some arm on equality.
        const fn ok_or_site(id: &str) -> bool {
            !equal(id, "ok_or.Err") && !equal(id, "ok_or.error.forward")
        }

        const fn endpoint(id: OccurrenceId) -> Occurrence {
            let mut row = ZERO;
            let mut i = 0;
            while i < RESIZE.len() {
                if resize_site(RESIZE[i].0) {
                    row = add(row, descriptor(std::slice::from_ref(&RESIZE[i])));
                }
                i += 1;
            }
            i = 0;
            while i < OK_USIZE_N.len() {
                if ok_or_site(OK_USIZE_N[i].0) {
                    row = add(row, descriptor(std::slice::from_ref(&OK_USIZE_N[i])));
                }
                i += 1;
            }
            // Strict > selects nongrowth on equality; release_bytes(0) still
            // executes. Count the native call through its native Result only.
            Occurrence { id, row: add(row, descriptor(RELEASE)) }
        }

        // Arithmetic only. Excludes caller argument evaluation, caller loans,
        // Result mapping, and peak admission. No admission or spending use.
        const SUBTOTAL: Subtotal = {
            let manifest = endpoint(OccurrenceId::Manifest);
            let collection = endpoint(OccurrenceId::Collection);
            let row = add(manifest.row, collection.row);
            Subtotal { occurrences: [manifest, collection], row, work: work(row) }
        };

        #[test]
        fn equal_resize_endpoint_source_and_typed_subtotal_oracle() {
            use original_source::header_census_oracle::Record;
            type R<T> = Result<T, N>;
            let _: fn(&mut Q, usize) -> R<()> = Q::resize_payload;

            let compact = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
            let native = include_str!("../../../pllm-garble/src/shared_allocation.rs");
            let guard = native.split_once("impl OwnedExternalCharge {").unwrap().1;
            let payload = guard.split_once("pub fn payload_bytes(&self) -> usize {").unwrap().1
                .split_once("\n    }").unwrap().0;
            assert_eq!(compact(payload), "self.bytes-size_of::<Self>()");
            let resize = guard.split_once("pub fn resize_payload(&mut self, payload_bytes: usize) -> Result<(), Error> {")
                .unwrap().1.split_once("\n    }").unwrap().0;
            assert_eq!(compact(resize), compact(r#"
                let bytes = payload_bytes.checked_add(size_of::<Self>()).ok_or(Error::Resource)?;
                if bytes > self.bytes {
                    self.budget.reserve_bytes(bytes - self.bytes)?;
                } else {
                    self.budget.release_bytes(self.bytes - bytes);
                }
                self.bytes = bytes;
                Ok(())
            "#));
            let release = native.split_once("fn release_bytes(&self, bytes: usize) {").unwrap().1
                .split_once("\n    }").unwrap().0;
            // The compiler test links normal garble, not garble's cfg(test) unit.
            assert_eq!(compact(release), compact(r#"
                #[cfg(test)]
                self.accounting_updates.fetch_add(1, Ordering::SeqCst);
                self.used.fetch_sub(bytes, Ordering::SeqCst);
            "#));
            let ingress = include_str!("source_entry_ingress.rs");
            // Keep literal delimiters unique in the source for other oracles.
            let admission = ingress.split_once(concat!("fn ", "admit_collection(")).unwrap().1
                .split_once(concat!("pub(in crate::replicated_decoder) fn ", "collect<T>(")).unwrap().0;
            let manifest_call = compact(r#"
                self.manifest_charge.resize_payload(self.manifest_charge.payload_bytes().max(manifest_bytes))
                    .map_err(|_| Error::Bounds)?;
            "#);
            let collection_call = compact(r#"
                self.collection_charge.resize_payload(self.collection_charge.payload_bytes().max(collection_bytes))
                    .map_err(|_| Error::Bounds)?;
            "#);
            let admission = compact(admission);
            // Test-only observations may separate the real statements; require
            // each exact call once and preserve manifest-before-collection order.
            assert_eq!(admission.matches(manifest_call.as_str()).count(), 1);
            assert_eq!(admission.matches(collection_call.as_str()).count(), 1);
            assert!(admission.find(manifest_call.as_str()).unwrap()
                < admission.find(collection_call.as_str()).unwrap());
            // At the equality endpoint, checked_add restores the same stored
            // count (including guard size), so the else arm passes zero.
            let overhead = size_of::<Q>();
            for old in [overhead, overhead + 1, usize::MAX] {
                let payload = old - overhead;
                let bytes = payload.max(payload).checked_add(overhead).unwrap();
                assert_eq!(bytes, old);
                assert_eq!(old - bytes, 0);
            }

            // Independent registrations describe only this native path, not
            // the header table or its all-arms tariff.
            let mut r = Record::default();
            let g = "equal.resize";
            r.call::<(&mut Q, usize), R<()>>(g, "Q.resize_payload", true);
            r.call::<(), usize>(g, "size_of.Q", false);
            r.call::<(usize, usize), Option<usize>>(g, "checked_add", true);
            r.bind::<N>(g, "eager.Resource", true);
            r.call::<(Option<usize>, N), R<usize>>(g, "ok_or", true);
            r.question::<usize, N>(g, "bytes.question");
            r.bind::<usize>(g, "bytes nongrowth.delta.including.zero", false);
            r.traffic::<usize>(g, "charged.bytes.read", 1, 0);
            r.traffic::<usize>(g, "greater.compare nongrowth.subtract", 2, 1);
            r.bind::<bool>(g, "greater", false);
            r.branch::<bool>(g, "if", false);
            r.bind::<&Arc<Budget>>(g, "nongrowth.arc.loan", false);
            r.call::<(&Arc<Budget>,), &Budget>(g, "nongrowth.Arc.deref", false);
            r.traffic::<usize>(g, "charged.bytes.assign", 1, 1);
            r.bind::<()>(g, "unit", false);
            r.bind::<R<()>>(g, "Ok", true);
            r.traffic::<R<()>>(g, "return", 2, 0);
            r.assert_group(g, &RESIZE.iter().copied().filter(|s| resize_site(s.0)).collect::<Vec<_>>());

            let ok = "equal.ok_or";
            r.branch::<Option<usize>>(ok, "ok_or.match", true);
            r.bind::<R<usize>>(ok, "ok_or.Ok", true);
            r.traffic::<usize>(ok, "ok_or.success.forward", 1, 0);
            r.traffic::<R<usize>>(ok, "ok_or.return", 2, 0);
            r.assert_group(ok, &OK_USIZE_N.iter().copied().filter(|s| ok_or_site(s.0)).collect::<Vec<_>>());

            let rel = "equal.release";
            r.call::<(&Budget, usize), ()>(rel, "Budget.release_bytes", false);
            r.bind::<&AtomicUsize>(rel, "used.loan", false);
            r.bind::<AtomicOrdering>(rel, "SeqCst", true);
            r.call::<(&AtomicUsize, usize, AtomicOrdering), usize>(rel, "Atomic.fetch_sub", false);
            r.traffic::<()>(rel, "return", 2, 0);
            r.assert_group(rel, RELEASE);

            let one = [g, ok, rel].into_iter().flat_map(|g| r.groups[g].values())
                .fold([0; 4], |a, e| {
                    let b = e.total();
                    std::array::from_fn(|i| a[i] + b[i])
                });
            let lanes = |row: Row| [u128::from(row.k), u128::from(row.v), u128::from(row.p), row.s as u128];
            let [manifest, collection] = SUBTOTAL.occurrences;
            assert_eq!([manifest.id, collection.id], [OccurrenceId::Manifest, OccurrenceId::Collection]);
            assert_eq!(lanes(manifest.row), one);
            assert_eq!(lanes(collection.row), one);
            assert_eq!(lanes(SUBTOTAL.row), one.map(|n| 2 * n));
            assert_eq!(u128::from(SUBTOTAL.work), 2 * (one[0] + one[1] + one[2]));
        }
    }

    // Header-owned exact descriptors. Table owns its C; import adds no extra C.
    const TABLES: &[&[Site]] = &[HC,RAW_LEN,PLUS,RS,PAYLOAD,USED,ADMIT,RESIZE,
        RESERVE,PROPOSAL,RELEASE,DROP_Q,OK_USIZE_D,OK_U32_D,OK_USIZE_N];
    const IMPORTS: &[(&str,usize,usize)] = &[
        ("HC",0,1),("R1.len",1,1),("R2.len",1,1),("R3.len",1,1),("R4.len",1,1),
        ("HC01.inner.plus",2,1),("HC01.outer.plus",2,1),("RS03.plus",2,1),("RS",3,1),
        ("RS02.payload",4,1),("RS03.payload",4,1),("RS.prepay.payload",4,1),
        ("HC03.used",5,1),("RS03.used",5,1),("HC03.admit",6,1),("RS06.admit",6,1),
        ("RS04.native.resize",7,1),("RS04.native.reserve",8,1),("RS04.native.proposal",9,1),
        ("RS04.native.release",10,1),
        ("manifest.Q.drop",11,1),("collection.Q.drop",11,1),
        ("manifest.Q.release",10,1),("collection.Q.release",10,1),
        ("HC01.inner.plus.ok_or",12,1),("HC01.outer.plus.ok_or",12,1),
        ("HC02.visits.ok_or",12,1),("HC03.peak.ok_or",12,1),
        ("RS03.sub.ok_or",12,1),("RS03.plus.ok_or",12,1),
        ("HC06.activation.ok_or",13,1),("RS04.native.resize.ok_or",14,1),
    ];

    // Occurrence identities remain distinct even when item types coincide.
    pub(in crate::replicated_decoder) const CALLABLE_SITES: [&str;11] = [
        "HC02.t09_config_copy_visits.t09_bounds::<TryFromIntError>",
        "HC03.T09P.t09_bounds::<N>",
        "HC04.t09_allocation",
        "HC06.t09_activation",
        "RS02.t09_bounds::<O>",
        "RS04.t09_bounds::<N>",
        "RS05.t09_prepay_compiler_metadata.t09_bounds::<O>",
        "RS06.t09_bounds::<N>",
        "RS.t09_prepay_primitive_work.t09_poison::<PoisonError<G>>",
        "NA.shared_allocation.reserve_update(bytes,limit).opaque.F",
        "NA.shared_allocation.reserve_bytes.resource_error::<usize>.item",
    ];
    #[derive(Clone,Copy,Debug,Eq,PartialEq)]
    pub(in crate::replicated_decoder) struct Callable {
        pub(in crate::replicated_decoder) f:Abi,
        pub(in crate::replicated_decoder) shared_f:Abi,
        pub(in crate::replicated_decoder) mutable_f:Abi,
        pub(in crate::replicated_decoder) adapter:Abi,
        pub(in crate::replicated_decoder) invocation:Abi,
        pub(in crate::replicated_decoder) arguments:Abi,
        pub(in crate::replicated_decoder) result:Abi,
        pub(in crate::replicated_decoder) receiver:Abi,
        pub(in crate::replicated_decoder) mapped_result:Abi,
        // Source-derived capture operands, never an inferred closure-field ABI.
        // Actual F is independently measured; nominal tuples do not replace it.
        pub(in crate::replicated_decoder) captures:Abi,
        pub(in crate::replicated_decoder) nominal_captures:Abi,
        pub(in crate::replicated_decoder) adapter_reference:Abi,
        pub(in crate::replicated_decoder) invocation_reference:Abi,
        pub(in crate::replicated_decoder) argument_reference:Abi,
        pub(in crate::replicated_decoder) result_reference:Abi,
        // reserve_update additionally requires these complete padded tuples.
        pub(in crate::replicated_decoder) fetch_update:Abi,
        pub(in crate::replicated_decoder) proposal_receiver:Abi,
    }
    struct Layouts { sites:[Option<Callable>;11] }
    #[cfg(test)]
    const UNRESOLVED: Layouts = Layouts {sites:[None;11]};
    const fn inferred<R,A,B,M,F>(_: &F) -> Callable where F: FnOnce(A)->B {
        Callable {f:abi::<F>(),shared_f:abi::<&F>(),mutable_f:abi::<&mut F>(),
            adapter:abi::<(R,F)>(),invocation:abi::<(F,(A,))>(),arguments:abi::<(A,)>(),
            result:abi::<B>(),receiver:abi::<R>(),mapped_result:abi::<M>(),
            captures:abi::<()>(),nominal_captures:abi::<()>(),
            adapter_reference:abi::<&mut (R,F)>(),invocation_reference:abi::<&mut (F,(A,))>(),
            argument_reference:abi::<&mut (A,)>(),result_reference:abi::<&mut B>(),
            fetch_update:abi::<()>(),proposal_receiver:abi::<()>()}
    }
    const fn original_poison() -> Callable {
        let x=HEADER_ORIGINAL_POISON;
        Callable {f:x[0],shared_f:x[1],mutable_f:x[2],adapter:x[3],invocation:x[4],arguments:x[5],
            result:x[6],receiver:x[7],mapped_result:x[8],captures:x[9],nominal_captures:x[10],
            adapter_reference:x[11],invocation_reference:x[12],argument_reference:x[13],result_reference:x[14],
            fetch_update:x[15],proposal_receiver:x[16]}
    }
    const fn native_abi(x:pllm_garble::shared_allocation::CallableTypeLayout) -> Abi {[x.size,x.alignment]}
    const NATIVE:pllm_garble::shared_allocation::ReservationCallableLayouts =
        pllm_garble::shared_allocation::OwnedBudgetResources::RESERVATION_CALLABLE_LAYOUTS;
    const fn native_proposal() -> Callable {
        let x=NATIVE.proposal;
        Callable {f:native_abi(x.callable),shared_f:native_abi(x.shared_reference),mutable_f:native_abi(x.mutable_reference),
            adapter:native_abi(x.adapter_operands),invocation:native_abi(x.owned_call),arguments:native_abi(x.arguments),
            result:native_abi(x.output),receiver:native_abi(x.receiver),mapped_result:native_abi(x.fetch_update_result),
            captures:native_abi(x.nominal_captures),nominal_captures:native_abi(x.nominal_captures),
            adapter_reference:native_abi(x.mutable_adapter_reference),
            // Sized tuple references share Rust's thin-reference contract. Native
            // record separately measures the actual &mut F invocation tuple.
            invocation_reference:abi::<&mut ()>(),argument_reference:abi::<&mut (usize,)>(),
            result_reference:abi::<&mut Option<usize>>(),fetch_update:native_abi(x.fetch_update_operands),
            proposal_receiver:native_abi(x.mutable_call)}
    }
    const fn native_mapper() -> Callable {
        let x=NATIVE.failure_mapper;
        Callable {f:native_abi(x.callable),shared_f:native_abi(x.shared_reference),mutable_f:native_abi(x.mutable_reference),
            adapter:native_abi(x.adapter_operands),invocation:native_abi(x.owned_call),arguments:native_abi(x.arguments),
            result:native_abi(x.output),receiver:native_abi(x.receiver),mapped_result:native_abi(x.mapped_output),
            captures:native_abi(x.nominal_captures),nominal_captures:native_abi(x.nominal_captures),
            adapter_reference:native_abi(x.mutable_adapter_reference),invocation_reference:abi::<&mut ()>(),
            argument_reference:abi::<&mut (usize,)>(),result_reference:abi::<&mut N>(),
            fetch_update:abi::<()>(),proposal_receiver:abi::<()>()}
    }
    const EXACT:Layouts=Layouts {sites:[
        Some(inferred::<Result<u64,TryFromIntError>,TryFromIntError,D,Result<u64,D>,_>(&t09_bounds::<TryFromIntError>)),
        Some(inferred::<Result<(),N>,N,D,Result<(),D>,_>(&t09_bounds::<N>)),
        Some(inferred::<Result<(),TryReserveError>,TryReserveError,D,Result<(),D>,_>(&t09_allocation)),
        Some(inferred::<Option<u64>,u64,Option<u32>,Option<u32>,_>(&t09_activation)),
        Some(inferred::<Result<usize,O>,O,D,Result<usize,D>,_>(&t09_bounds::<O>)),
        Some(inferred::<Result<(),N>,N,D,Result<(),D>,_>(&t09_bounds::<N>)),
        Some(inferred::<Result<(),O>,O,D,Result<(),D>,_>(&t09_bounds::<O>)),
        Some(inferred::<Result<(),N>,N,D,Result<(),D>,_>(&t09_bounds::<N>)),
        Some(original_poison()),Some(native_proposal()),Some(native_mapper())]};
    // Inactive, feature-qualified concrete descriptor. No runtime consumer or
    // adoption. Compiler/target/cfg come from this unit's const type inference;
    // parent acceptance must separately confirm default,std dependency features.
    const EXACT_DEFAULT_STD:Row=match evaluate(&EXACT) {Ok(row)=>row,Err(_)=>panic!("T09 exact callable binding")};
    const EXACT_CONTROL_WORK:u64=work(EXACT_DEFAULT_STD);
    const EXACT_CONTROL_RESIDENCE:usize=EXACT_DEFAULT_STD.s;
    const fn dynamic_cell(a:Abi,en:bool) -> Cell {
        (a[0],a[1],size_of::<&mut ()>(),align_of::<&mut ()>(),en)
    }
    const fn dynamic_c(a:Abi,r:Abi,en:bool) -> Row {
        let bytes=fixed_mul(2,fixed_add(a[0],r[0]));
        sum(&[row(1,1,bytes,bytes),repeat(2,retirement(dynamic_cell(a,false))),
            repeat(2,retirement(dynamic_cell(r,en)))])
    }
    const fn dynamic_b(a:Abi,en:bool) -> Row {
        add(row(0,1,fixed_mul(2,a[0]),fixed_mul(2,a[0])),repeat(2,retirement(dynamic_cell(a,en))))
    }
    const fn valid_abi(a:Abi) -> bool {a[1]!=0 && a[1].is_power_of_two() && a[0]%a[1]==0}
    const fn dc(id:&'static str,a:Abi,r:Abi,en:bool) -> Site {
        let bytes=fixed_mul(2,fixed_add(a[0],r[0]));
        site(id,"C",row(1,1,bytes,bytes),[dynamic_cell(a,false),dynamic_cell(a,false),dynamic_cell(r,en),dynamic_cell(r,en)],4)
    }
    const fn db(id:&'static str,a:Abi,en:bool) -> Site {
        let bytes=fixed_mul(2,a[0]);
        site(id,"B",row(0,1,bytes,bytes),[dynamic_cell(a,en),dynamic_cell(a,en),EMPTY,EMPTY],2)
    }
    const fn dh(id:&'static str,a:Abi,en:bool) -> Site {
        site(id,"H",row(0,1,fixed_add(a[0],fixed_mul(2,size_of::<bool>())),fixed_add(a[0],size_of::<bool>())),
            [dynamic_cell(a,en),cell::<bool>(false),EMPTY,EMPTY],2)
    }
    const fn dt(id:&'static str,a:Abi,n:usize) -> Site {
        site(id,"traffic",row(0,0,fixed_mul(n,a[0]),0),[EMPTY;4],0)
    }
    const fn operand_site(w:Callable) -> Site {
        // Actual &mut F supplied independently, never from a copied closure.
        // Other sized-cell Z references share the thin-reference ABI by Rust's
        // sized-reference contract; exact adapter/invocation references remain
        // separate mandatory witness fields, independently validated below.
        let f=(w.f[0],w.f[1],w.mutable_f[0],w.mutable_f[1],false);
        site("callable.operand","B",row(0,1,fixed_mul(2,w.f[0]),fixed_mul(2,w.f[0])),[f,f,EMPTY,EMPTY],2)
    }
    const fn map_sites(w:Callable,receiver:Abi,arg:Abi,output:Abi,error:Abi,mapped:Abi) -> [Site;12] {
        [operand_site(w),dc("map_err.adapter",w.adapter,mapped,true),dh("map_err.match",receiver,true),
            dt("map_err.ok.forward",output,2),db("map_err.ok.Result",mapped,true),
            dt("map_err.error.forward",error,2),dc("map_err.invoke",w.invocation,w.result,true),
            dt("map_err.item.ignored.input",arg,1),db("map_err.body.error",w.result,true),
            dt("map_err.item.return",w.result,2),
            db("map_err.error.Result",mapped,true),dt("map_err.return",mapped,2)]
    }
    const fn and_then_sites(w:Callable) -> [Site;10] {
        [operand_site(w),dc("and_then.adapter",w.adapter,abi::<Option<u32>>(),true),
            h::<Option<u64>>("and_then.match",true),b::<u64>("and_then.Some.n",false),
            t::<u64>("and_then.forward.n",1,0),b::<Option<u32>>("and_then.None",true),
            dc("and_then.invoke",w.invocation,abi::<Option<u32>>(),true),
            t::<u64>("and_then.item.parameter.n",1,1),t::<Option<u32>>("and_then.item.return",2,0),
            t::<Option<u32>>("and_then.return",2,0)]
    }
    const fn proposal_sites(w:Callable) -> [Site;6] {
        [dc("reserve_update.factory",abi::<(usize,usize)>(),w.f,false),
            t::<(usize,usize)>("reserve_update.parameter.bindings",1,2),
            dt("reserve_update.factory.return",w.f,2),
            dc("fetch_update.call",w.fetch_update,abi::<Result<usize,usize>>(),true),
            dc("terminal.proposal.call",w.proposal_receiver,abi::<Option<usize>>(),true),
            db("reserve_update.closure",w.f,false)]
    }
    enum CallableSites { Map([Site;12]), AndThen([Site;10]), Proposal([Site;6]) }
    impl CallableSites {
        const fn sites(&self) -> &[Site] {
            match self { Self::Map(s)=>s,Self::AndThen(s)=>s,Self::Proposal(s)=>s }
        }
    }
    // One dispatch owns both the checked sum and borrowed-witness endpoint view.
    const fn generated_callable_sites(i:usize,w:Callable) -> CallableSites {
        match i {
            0=>CallableSites::Map(map_sites(w,abi::<Result<u64,TryFromIntError>>(),abi::<(TryFromIntError,)>(),abi::<u64>(),abi::<TryFromIntError>(),abi::<Result<u64,D>>())),
            1|5|7=>CallableSites::Map(map_sites(w,abi::<Result<(),N>>(),abi::<(N,)>(),abi::<()>(),abi::<N>(),abi::<Result<(),D>>())),
            2=>CallableSites::Map(map_sites(w,abi::<Result<(),TryReserveError>>(),abi::<(TryReserveError,)>(),abi::<()>(),abi::<TryReserveError>(),abi::<Result<(),D>>())),
            3=>CallableSites::AndThen(and_then_sites(w)),
            4=>CallableSites::Map(map_sites(w,abi::<Result<usize,O>>(),abi::<(O,)>(),abi::<usize>(),abi::<O>(),abi::<Result<usize,D>>())),
            6=>CallableSites::Map(map_sites(w,abi::<Result<(),O>>(),abi::<(O,)>(),abi::<()>(),abi::<O>(),abi::<Result<(),D>>())),
            8=>CallableSites::Map(map_sites(w,HEADER_ORIGINAL_ABI[9],HEADER_ORIGINAL_ABI[26],HEADER_ORIGINAL_ABI[7],HEADER_ORIGINAL_ABI[8],HEADER_ORIGINAL_ABI[27])),
            9=>CallableSites::Proposal(proposal_sites(w)),
            10=>CallableSites::Map(map_sites(w,abi::<Result<usize,usize>>(),abi::<(usize,)>(),abi::<usize>(),abi::<usize>(),abi::<Result<usize,N>>())),
            _=>panic!("T09 callable index"),
        }
    }
    const fn callable_rows(i:usize,w:Callable) -> Row {
        descriptor(generated_callable_sites(i,w).sites())
    }
    pub(in crate::replicated_decoder) const fn composition_callable(index:usize) -> Option<&'static Callable> {
        if index>=EXACT.sites.len() {return None;}
        EXACT.sites[index].as_ref()
    }
    pub(in crate::replicated_decoder) const fn composition_callable_site(index:usize,site:usize) -> Option<Site> {
        let w=match composition_callable(index) {Some(w)=>*w,None=>return None};
        let generated=generated_callable_sites(index,w);
        let sites=generated.sites();
        if site<sites.len() {Some(sites[site])}else{None}
    }
    const fn expected_argument(i:usize) -> Abi {
        match i {0=>abi::<(TryFromIntError,)>(),1|5|7=>abi::<(N,)>(),2=>abi::<(TryReserveError,)>(),
            3=>abi::<(u64,)>(),4|6=>abi::<(O,)>(),8=>HEADER_ORIGINAL_ABI[26],
            9|10=>abi::<(usize,)>(),_=>panic!("T09 callable index")}
    }
    const fn expected_result(i:usize) -> Abi {
        match i {0..=2|4..=7=>abi::<D>(),3=>abi::<Option<u32>>(),8=>abi::<O>(),
            9=>abi::<Option<usize>>(),10=>abi::<N>(),_=>panic!("T09 callable index")}
    }
    const fn same(a:Abi,b:Abi) -> bool {a[0]==b[0] && a[1]==b[1]}
    const fn expected_receiver(i:usize) -> Abi {
        match i {0=>abi::<Result<u64,TryFromIntError>>(),1|5|7=>abi::<Result<(),N>>(),
            2=>abi::<Result<(),TryReserveError>>(),3=>abi::<Option<u64>>(),
            4=>abi::<Result<usize,O>>(),6=>abi::<Result<(),O>>(),8=>HEADER_ORIGINAL_ABI[9],
            9=>abi::<(&AtomicUsize,AtomicOrdering,AtomicOrdering)>(),10=>abi::<Result<usize,usize>>(),
            _=>panic!("T09 callable index")}
    }
    const fn expected_mapped(i:usize) -> Abi {
        match i {0=>abi::<Result<u64,D>>(),1|2|5|6|7=>abi::<Result<(),D>>(),3=>abi::<Option<u32>>(),
            4=>abi::<Result<usize,D>>(),8=>HEADER_ORIGINAL_ABI[27],
            9=>abi::<Result<usize,usize>>(),10=>abi::<Result<usize,N>>(),_=>panic!("T09 callable index")}
    }
    const fn lookup(i:usize) -> Row {
        sum(&[descriptor(LOOKUP_FIXED),repeat(NODES,descriptor(LOOKUP_ENTRY)),
            repeat(fixed_add(NODES,1),descriptor(LOOKUP_NODE)),
            repeat(fixed_mul(NODES,LENGTHS[i]),descriptor(LOOKUP_BYTE)),descriptor(LOOKUP_ENDPOINT)])
    }
    const fn fixed_rows() -> Row {
        let mut out=ZERO;let mut i=0;
        while i<HEADER_ORIGINAL_IMPORTS.len(){let x=HEADER_ORIGINAL_IMPORTS[i];
            out=add(out,repeat(x.2,descriptor(HEADER_ORIGINAL_TABLES[x.1])));i=fixed_add(i,1);}
        i=0;while i<IMPORTS.len(){let x=IMPORTS[i];out=add(out,repeat(x.2,descriptor(TABLES[x.1])));i=fixed_add(i,1);}
        i=0;while i<5 {out=add(out,lookup(i));i=fixed_add(i,1);}
        // Distinct native allocation leaves: requested length n <= CMAX, one
        // Vec copy and one schema owned copy. Abort is not Allocation/Q.
        add(out,sum(&[descriptor(ALLOCATIONS),descriptor(DEEP_ENDPOINTS)]))
    }
    const fn evaluate(layouts:&Layouts) -> Result<Row,&'static str> {
        let mut out=fixed_rows();let mut i=0;
        while i<CALLABLE_SITES.len() {
            let w=match layouts.sites[i]{Some(w)=>w,None=>return Err(CALLABLE_SITES[i])};
            let parts=[w.f,w.shared_f,w.mutable_f,w.adapter,w.invocation,w.arguments,w.result,w.captures,w.nominal_captures,
                w.receiver,w.mapped_result,w.adapter_reference,w.invocation_reference,w.argument_reference,w.result_reference];
            let mut j=0;while j<parts.len(){if !valid_abi(parts[j]) {return Err("invalid actual callable ABI");}j=fixed_add(j,1);}
            if !same(w.arguments,expected_argument(i)) || !same(w.result,expected_result(i)) {return Err("callable argument/result mismatch");}
            if !same(w.receiver,expected_receiver(i)) || !same(w.mapped_result,expected_mapped(i)) {return Err("callable receiver/mapped-result mismatch");}
            let nominal=if i==9 {abi::<(usize,usize)>()}else{abi::<()>()};
            if !same(w.nominal_captures,nominal) {return Err("source nominal capture mismatch");}
            // All concrete records above infer actual named definitions in this
            // unit, or import the native owner's exact const numeric metadata.
            let reference=abi::<&mut ()>();
            if !same(w.shared_f,abi::<&()>()) || !same(w.mutable_f,reference)
                || !same(w.adapter_reference,reference) || !same(w.invocation_reference,reference)
                || !same(w.argument_reference,reference) || !same(w.result_reference,reference) {
                return Err("actual sized-reference witness mismatch");
            }
            if i==9 && (!valid_abi(w.fetch_update)||!valid_abi(w.proposal_receiver)) {return Err("missing native padded tuples");}
            out=add(out,callable_rows(i,w));i=fixed_add(i,1);
        }
        Ok(out)
    }
    const fn extra_metadata_visits(n:usize) -> u64 {
        // EXTRA_METADATA_VISITS(n): same-ledger amount, not descriptor work.
        if n>CMAX {panic!("T09 configuration bound");} fixed_u64(fixed_add(n,1))
    }
    const MF:usize=HEADER_ORIGINAL_CAPACITY;
    const MANIFEST_BACKING:usize=fixed_sum(&[size_of::<Manifest>(),SCHEMA.len(),CMAX]);
    const MANIFEST_PAYLOAD:usize=if MANIFEST_BACKING>MF {MANIFEST_BACKING}else{MF};
    const MANIFEST_CHILD:usize=fixed_add(MANIFEST_PAYLOAD,size_of::<Q>());
    const COLLECTION_PAYLOAD:usize=0;
    const COLLECTION_CHILD:usize=size_of::<Q>();
    const COPY_WINDOW:usize=CMAX;

    pub(in crate::replicated_decoder) struct CompositionSource {
        pub(in crate::replicated_decoder) t09:(u64,u64,u64,usize),
        pub(in crate::replicated_decoder) t09p:(u64,u64,u64,usize),
        pub(in crate::replicated_decoder) schema_length:usize,
        pub(in crate::replicated_decoder) manifest_floor:usize,
        pub(in crate::replicated_decoder) config_max:usize,
        pub(in crate::replicated_decoder) manifest:usize,
        pub(in crate::replicated_decoder) charge:usize,
    }
    // Select source occurrences before folding; never subtract an aggregate.
    #[derive(Clone,Copy)]
    enum SourceGroup { T09, T09P }
    const fn import_group(instance:&str) -> SourceGroup {
        if equal(instance,"HC03.owned.budget.used") || equal(instance,"HC03.owned.budget.peak")
            || equal(instance,"HC03.used") || equal(instance,"HC03.admit") || equal(instance,"HC03.peak.ok_or") {
            SourceGroup::T09P
        }else{SourceGroup::T09}
    }
    const fn group_index(group:SourceGroup) -> usize {
        match group {SourceGroup::T09=>0,SourceGroup::T09P=>1}
    }
    const fn nonlookup_groups() -> [Row;2] {
        let mut groups=[ZERO;2];let mut found=[0usize;5];let mut i=0;
        while i<HEADER_ORIGINAL_IMPORTS.len() {
            let x=HEADER_ORIGINAL_IMPORTS[i];let g=group_index(import_group(x.0));
            if equal(x.0,"HC03.owned.budget.used") {found[0]=fixed_add(found[0],1);}
            if equal(x.0,"HC03.owned.budget.peak") {found[1]=fixed_add(found[1],1);}
            groups[g]=add(groups[g],repeat(x.2,descriptor(HEADER_ORIGINAL_TABLES[x.1])));
            i=fixed_add(i,1);
        }
        i=0;while i<IMPORTS.len() {
            let x=IMPORTS[i];
            if equal(x.0,"HC03.used") {found[2]=fixed_add(found[2],1);}
            if equal(x.0,"HC03.admit") {found[3]=fixed_add(found[3],1);}
            if equal(x.0,"HC03.peak.ok_or") {found[4]=fixed_add(found[4],1);}
            let mut j=0;while j<TABLES[x.1].len() {
                let s=TABLES[x.1][j];
                let group=if equal(x.0,"HC") && prefix(s.0,"HC03.") {SourceGroup::T09P}else{import_group(x.0)};
                let g=group_index(group);let mut r=control(s);let mut role=0;
                while role<s.5 {r=add(r,retirement(s.4[role]));role=fixed_add(role,1);}
                groups[g]=add(groups[g],repeat(x.2,r));j=fixed_add(j,1);
            }
            i=fixed_add(i,1);
        }
        i=0;while i<found.len() {if found[i]!=1 {panic!("T09P named import coverage");}i=fixed_add(i,1);}
        let mut peak_callables=0; i=0;
        while i<CALLABLE_SITES.len() {
            let w=match EXACT.sites[i] {Some(w)=>w,None=>panic!("T09 composition missing callable")};
            let g=if i==1 {
                if !equal(CALLABLE_SITES[i],"HC03.T09P.t09_bounds::<N>") {panic!("T09P callable identity");}
                peak_callables=fixed_add(peak_callables,1);1
            }else{0};
            groups[g]=add(groups[g],callable_rows(i,w));i=fixed_add(i,1);
        }
        if peak_callables!=1 {panic!("T09P callable coverage");}
        groups[0]=add(groups[0],add(descriptor(ALLOCATIONS),descriptor(DEEP_ENDPOINTS)));
        groups
    }
    const NONLOOKUP_GROUPS:[Row;2]=nonlookup_groups();

    const fn composition_source() -> CompositionSource {
        // All eleven actual same-unit witnesses are mandatory before export.
        let full=EXACT_DEFAULT_STD;
        let mut groups=NONLOOKUP_GROUPS;
        let mut i=0;while i<KEYS.len() {groups[0]=add(groups[0],lookup(i));i=fixed_add(i,1);}
        let joined=add(groups[0],groups[1]);
        if joined.k!=full.k || joined.v!=full.v || joined.p!=full.p || joined.s!=full.s {
            panic!("T09 composition partition mismatch");
        }
        if MANIFEST_BACKING!=fixed_sum(&[size_of::<Manifest>(),SCHEMA.len(),CMAX])
            || MANIFEST_CHILD!=fixed_add(MANIFEST_PAYLOAD,size_of::<Q>())
            || COLLECTION_PAYLOAD!=0 || COLLECTION_CHILD!=size_of::<Q>() || COPY_WINDOW!=CMAX {
            panic!("T09 composition layout mismatch");
        }
        CompositionSource {t09:(groups[0].k,groups[0].v,groups[0].p,groups[0].s),
            t09p:(groups[1].k,groups[1].v,groups[1].p,groups[1].s),schema_length:SCHEMA.len(),
            manifest_floor:MF,config_max:CMAX,manifest:size_of::<Manifest>(),charge:size_of::<Q>()}
    }
    // Recomputed in each compilation unit, not an assertion that cfg(test) ABI
    // equals default ABI. No operational helper or callback executes here.
    pub(in crate::replicated_decoder) const COMPOSITION_SOURCE:CompositionSource=composition_source();

    pub(in crate::replicated_decoder) struct ExperimentHeaderStock {
        pub(in crate::replicated_decoder) t09_nonlookup:usize,
        pub(in crate::replicated_decoder) lookup:usize,
        pub(in crate::replicated_decoder) t09p:usize,
    }

    // Qualified default,std lookup: pinned BTree search visits a single path,
    // scanning distinct occupied entries once per visited node. Each comparison
    // inspects at most k logical byte pairs. Allow one extra terminal/empty
    // event, and reserve all cells (including Z) without temporal reuse.
    const fn lookup_stock(n:usize,i:usize) -> usize {
        fixed_sum(&[descriptor(LOOKUP_FIXED).s,
            fixed_mul(n,descriptor(LOOKUP_ENTRY).s),
            fixed_mul(fixed_add(n,1),descriptor(LOOKUP_NODE).s),
            fixed_mul(fixed_mul(n,LENGTHS[i]),descriptor(LOOKUP_BYTE).s),
            descriptor(LOOKUP_ENDPOINT).s])
    }
    const fn all_lookup_stock(n:usize) -> usize {
        let mut out=0;let mut i=0;
        while i<KEYS.len() {out=fixed_add(out,lookup_stock(n,i));i=fixed_add(i,1);}
        out
    }
    // Only the Stage T producer's private custody proves this application.
    // Not an alternate T09 work row or a contract on shared header callers.
    pub(in crate::replicated_decoder) const fn experiment_header_stock(
        bound:original_source::ImportedExperimentObjectBound,
    ) -> ExperimentHeaderStock {
        let full=COMPOSITION_SOURCE;
        assert!(fixed_add(NONLOOKUP_GROUPS[0].s,all_lookup_stock(NODES))==full.t09.3);
        assert!(NONLOOKUP_GROUPS[1].s==full.t09p.3);
        ExperimentHeaderStock {t09_nonlookup:NONLOOKUP_GROUPS[0].s,
            lookup:all_lookup_stock(bound.members()),t09p:NONLOOKUP_GROUPS[1].s}
    }

    // Separate inactive residence candidate. The original lookup census and
    // experiment_header_stock remain all-entry simultaneous inventories.
    const fn lookup_episode_stock(n:usize,i:usize,limit:usize) -> Result<usize,json::Error> {
        json::borrowed_lookup_episode_residence(n,LENGTHS[i],json::BorrowedLookupEpisodeCells {
            fixed:descriptor(LOOKUP_FIXED).s,
            entry:descriptor(LOOKUP_ENTRY).s,
            node:descriptor(LOOKUP_NODE).s,
            byte:descriptor(LOOKUP_BYTE).s,
            endpoint:descriptor(LOOKUP_ENDPOINT).s,
        },limit)
    }
    const fn all_lookup_episode_stock(n:usize) -> usize {
        let mut out=0;let mut i=0;
        while i<KEYS.len() {
            let stock=match lookup_episode_stock(n,i,usize::MAX) {
                Ok(stock)=>stock,Err(_)=>panic!("T09 lookup episode overflow"),
            };
            out=fixed_add(out,stock);i=fixed_add(i,1);
        }
        out
    }
    // Nominal admitted experiment bound only. No production routing, changed
    // work/retirement inventory, cap, payment or native-stack qualification.
    pub(in crate::replicated_decoder) const fn experiment_header_episode_stock(
        bound:original_source::ImportedExperimentObjectBound,
    ) -> ExperimentHeaderStock {
        ExperimentHeaderStock {t09_nonlookup:NONLOOKUP_GROUPS[0].s,
            lookup:all_lookup_episode_stock(bound.members()),t09p:NONLOOKUP_GROUPS[1].s}
    }

    pub(in crate::replicated_decoder) struct CompositionMetadata {
        pub(in crate::replicated_decoder) original_tables:&'static [&'static [Site]],
        pub(in crate::replicated_decoder) original_imports:&'static [(&'static str,usize,usize)],
        pub(in crate::replicated_decoder) original_abi:&'static [[usize;2]],
        pub(in crate::replicated_decoder) original_poison:&'static [[usize;2];17],
        pub(in crate::replicated_decoder) tables:&'static [&'static [Site]],
        pub(in crate::replicated_decoder) imports:&'static [(&'static str,usize,usize)],
        pub(in crate::replicated_decoder) allocations:&'static [Site],
        pub(in crate::replicated_decoder) deep_endpoints:&'static [Site],
        pub(in crate::replicated_decoder) frontiers:&'static [&'static str;47],
        pub(in crate::replicated_decoder) custody:&'static [(&'static str,u64,u64,u64)],
        pub(in crate::replicated_decoder) guard_custody:&'static [(&'static str,u64)],
        pub(in crate::replicated_decoder) failure_index:&'static [(&'static str,usize,&'static str)],
        pub(in crate::replicated_decoder) q_paths:&'static [(&'static str,&'static str,u64)],
        pub(in crate::replicated_decoder) refusal_order:&'static [&'static str;3],
        pub(in crate::replicated_decoder) success_order:&'static [&'static str;14],
        pub(in crate::replicated_decoder) aliases:&'static [(&'static str,&'static str)],
        pub(in crate::replicated_decoder) backing_delegation:&'static [(&'static str,&'static str)],
        pub(in crate::replicated_decoder) native_boundaries:&'static [(&'static str,&'static str)],
    }
    pub(in crate::replicated_decoder) const fn composition_metadata() -> CompositionMetadata {
        CompositionMetadata {original_tables:HEADER_ORIGINAL_TABLES,original_imports:HEADER_ORIGINAL_IMPORTS,
            original_abi:HEADER_ORIGINAL_ABI,original_poison:&HEADER_ORIGINAL_POISON,
            tables:TABLES,imports:IMPORTS,allocations:ALLOCATIONS,deep_endpoints:DEEP_ENDPOINTS,
            frontiers:&FRONTIERS,custody:CUSTODY,guard_custody:GUARD_CUSTODY,failure_index:FAILURE_INDEX,
            q_paths:Q_PATHS,refusal_order:&REFUSAL_ORDER,success_order:&SUCCESS_ORDER,aliases:ALIASES,
            backing_delegation:BACKING_DELEGATION,native_boundaries:NATIVE_BOUNDARIES}
    }

    const ALLOCATIONS:&[Site]=&[
        site("HC04.Vec.native.allocation.request.n","native",row(1,1,0,0),[EMPTY;4],0),
        site("HC07.String.native.allocation.OOM.abort","native",row(1,1,0,0),[EMPTY;4],0),
        t::<u8>("HC04.config.byte.read.write",fixed_mul(2,CMAX),0),
        t::<u8>("HC07.schema.byte.read.write",fixed_mul(2,SCHEMA.len()),0),
    ];
    const NATIVE_BOUNDARIES:&[(&str,&str)]=&[
        ("std::sync::Arc/Mutex","logical deref/drop/lock/unlock; no physical contention bound"),
        ("AtomicUsize","logical SeqCst load/fetch_max/fetch_sub/fetch_update"),
        ("fetch_update","one terminal pure proposal; CAS failures stutter, no finite retry claim"),
        ("Vec.try_reserve_exact","request n<=CMAX, may refuse; no exact capacity guarantee"),
        ("String.from.str","separate owned copy/allocation; native OOM abort, no Allocation Q"),
        ("serde_json","1.0.151 default,std; feature change invalidates BTree/scalar specialization"),
        ("pllm_garble cfg","compiler tests use normal dependency unit; no dependency cfg(test) accounting_updates"),
        ("previously funded backing","admission/import/model/construct/cover prerequisites, not proven by E type"),
    ];

    const DEEP_ENDPOINTS: &[Site] = &[
        // Alternative paths alias these same owned identities. Z of argument or
        // field slots is NOT a second deallocation/release of their backing.
        c::<(&mut Vec<u8>,),()>("config.Vec.drop.native",false),
        c::<(&mut String,),()>("schema.String.drop.native",false),
        c::<(&mut TensorMap,),()>("tensors.empty.drop.native",false),
        c::<(&mut SourceNorms,),()>("norms.empty.drop.native",false),
    ];

    // Path bits name failed prefixes, not simultaneously live owners. Panics
    // are separate from recoverable refusals; native OOM abort does not unwind.
    const FRONTIERS: [&str;47] = ["HB01","HB02","HB03","HB04","HB05",
        "HC01.inner.plus","HC01.outer.plus","HC02.visits.add","HC02.visits.convert",
        "RS.identity","RS.floor","RS.sub","RS.plus","RS.cap","RS.resize",
        "prepay.identity","prepay.floor","prepay.capacity","prepay.ledger",
        "prepay.poison","prepay.burned","prepay.checked_add.overflow","RS.admit",
        "T09P.add","T09P.cap","T09P.admit","HC04.reserve","HC04.capacity",
        "HC06.activation","success","unwind.before.Vec","unwind.with.Vec","String.OOM.abort",
        "RS.floor.add1","RS.floor.add2","RS.floor.add3","RS.floor.add4","RS.floor.add5",
        "prepay.floor.add1","prepay.floor.add2","prepay.floor.add3","prepay.floor.add4","prepay.floor.add5",
        "NA.proposal.overflow","NA.proposal.limit","prepay.limit.greater","HC06.conversion.None"];
    const SUCCESS:u64=1<<29;
    const BEFORE_VEC:u64=((1<<26)-1)|(((1<<13)-1)<<33);
    const VEC_REFUSAL:u64=(1<<26)|(1<<27)|(1<<28)|(1<<46);
    const UNWIND:u64=(1<<30)|(1<<31);
    const ALL:u64=(1<<47)-1;
    // endpoint, acquired, moved, retired masks. References never retire backing.
    const CUSTODY: &[(&str,u64,u64,u64)] = &[
        ("manifest.Q",ALL,SUCCESS,BEFORE_VEC|VEC_REFUSAL|UNWIND|SUCCESS),
        ("collection.Q",ALL,SUCCESS,BEFORE_VEC|VEC_REFUSAL|UNWIND|SUCCESS),
        ("config.Vec",VEC_REFUSAL|SUCCESS|(1<<31)|(1<<32),SUCCESS,VEC_REFUSAL|SUCCESS|(1<<31)),
        ("schema.String",SUCCESS,SUCCESS,SUCCESS),
        ("tensors.empty",SUCCESS,SUCCESS,SUCCESS),("norms.empty",SUCCESS,SUCCESS,SUCCESS),
        ("Manifest",SUCCESS,SUCCESS,SUCCESS),("H",SUCCESS,SUCCESS,SUCCESS),
        ("source.reference",ALL,0,ALL&!(1<<32)),("E.reference",ALL,0,ALL&!(1<<32)),("budget.reference",ALL,0,ALL&!(1<<32)),
    ];
    const REFUSAL_ORDER:[&str;3]=["config.Vec.if.acquired","collection.Q","manifest.Q"];
    const SUCCESS_ORDER:[&str;14]=["schema.String","weights","execution","config.Vec","rows","outputs",
        "source.Id","composition.Id","session.Id","tensors.empty","norms.empty","program.Id","manifest.Q","collection.Q"];
    const ALIASES: &[(&str,&str)] = &[("T13.I4","HC08.H/Manifest/Q endpoints"),
        ("T13.I1.header.references","HB00/HC00 reference endpoints"),
        ("T13.I6.header.references","HB00/HC00 reference endpoints"),
        ("T09.caller.question","OUTSIDE: future caller Q(H,D), not bridge"),
        ("HC00.call","HB06/HC00.call.owned.by.HB06")];
    const fn alias_row(_:usize) -> Row {ZERO}
    const BACKING_DELEGATION: &[(&str,&str)] = &[
        ("source/model","previously funded: borrowed only, no deep drop here"),
        ("experiment/import","previously funded: immutable loans, no deep E drop"),
        ("cover/token/terminal","outer resident backing, not header fields or header credit"),
        ("manifest/config/schema/maps","header-owned: capacity stays under manifest.Q"),
        ("n+1","same-ledger extra debit, persists on later refusal; never a row repeat"),
    ];

    const fn prefix(s:&str,p:&str) -> bool {
        let s=s.as_bytes();let p=p.as_bytes();if s.len()<p.len(){return false;}
        let mut i=0;while i<p.len(){if s[i]!=p[i]{return false;}i=fixed_add(i,1);}true
    }
    const fn since(stage:usize) -> u64 {
        // Conservative failed-prefix union. Unwind scope selectors are separate
        // from the chronologically ordered recoverable/success selectors.
        let mut ordinary=SUCCESS;let mut i=stage;
        while i<29 {ordinary|=failure_group(i);i=fixed_add(i,1);}
        ordinary|if stage<26 {UNWIND|(1<<32)}else{(1<<31)|(1<<32)}
    }
    const fn failure_group(stage:usize) -> u64 {
        (1u64<<stage)|match stage {10=>31u64<<33,16=>31u64<<38,
            14=>(1<<43)|(1<<44),21=>1<<45,28=>1<<46,_=>0}
    }
    const fn equal(a:&str,b:&str) -> bool {a.len()==b.len() && prefix(a,b)}
    const fn local_stage(local:&str) -> usize {
        if prefix(local,"HB01"){0}else if prefix(local,"HB02"){1}
        else if prefix(local,"HB03"){2}else if prefix(local,"HB04"){3}else if prefix(local,"HB05"){4}
        else if prefix(local,"HB06")||prefix(local,"HC00")||prefix(local,"HC01"){5}
        else if prefix(local,"HC02"){7}else if prefix(local,"HC03"){23}
        else if prefix(local,"HC04.capacity"){27}else if prefix(local,"HC04.copy")||prefix(local,"HC04.extend"){28}
        else if prefix(local,"HC04"){26}else if prefix(local,"HC05")||prefix(local,"HC06"){28}
        else if prefix(local,"HC07")||prefix(local,"HC08"){29}
        else if prefix(local,"RS00")||prefix(local,"RS01"){9}else if prefix(local,"RS02"){10}
        else if prefix(local,"RS03.cap")||equal(local,"RS03.Bounds")||equal(local,"RS03.Err")||equal(local,"RS03.return"){13}
        else if prefix(local,"RS03.plus"){12}else if prefix(local,"RS03"){11}
        else if prefix(local,"RS04"){14}else if prefix(local,"RS05"){15}else if prefix(local,"RS06"){22}
        else {0}
    }
    const fn import_stage(instance:&str) -> usize {
        if prefix(instance,"HB01") {0}
        else if prefix(instance,"HB02") {1}
        else if prefix(instance,"HB03") {2}
        else if prefix(instance,"HB04") {3}
        else if prefix(instance,"HB05") {4}
        else if prefix(instance,"R1")||prefix(instance,"HC01") {5}
        else if prefix(instance,"R2")||prefix(instance,"HC02") {7}
        else if prefix(instance,"R3") {26}
        else if prefix(instance,"R4") {27}
        else if prefix(instance,"R5")||prefix(instance,"HC06") {28}
        else if prefix(instance,"HC03") {23}
        else if prefix(instance,"RS.prepay.poison") {19}
        else if prefix(instance,"RS.prepay.floor") {16}
        else if prefix(instance,"RS.prepay.root") {18}
        else if prefix(instance,"RS.prepay") {15}
        else if prefix(instance,"RS.identity") {9}
        else if prefix(instance,"RS.floor")||prefix(instance,"RS02") {10}
        else if prefix(instance,"RS03")||prefix(instance,"RS.total") {11}
        else if prefix(instance,"RS04") {14}
        else if prefix(instance,"RS05") {15}
        else if prefix(instance,"RS06")||prefix(instance,"RS.peak") {22}
        else if prefix(instance,"RS") {9}
        else {0}
    }
    // Derived, queryable metadata only, not executed by any runtime descriptor.
    // Cell endpoint ID adds role index 0..site.5 to this index. Repeated helpers
    // add their iteration index. Templates never alias their caller's C cells.
    pub(in crate::replicated_decoder) struct Index {
        pub(in crate::replicated_decoder) instance:&'static str,
        pub(in crate::replicated_decoder) local:&'static str,
        pub(in crate::replicated_decoder) primitive:&'static str,
        pub(in crate::replicated_decoder) paths:u64,
        pub(in crate::replicated_decoder) owner:&'static str,
        pub(in crate::replicated_decoder) delegation:&'static str,
    }
    pub(in crate::replicated_decoder) const fn lookup_site_index(key:usize,s:Site) -> Index {
        Index {instance:KEYS[key],local:s.0,primitive:s.1,paths:since(28),
            owner:"T09 fixed-key controls; E owns all borrowed Value/Map/String backing",
            delegation:"header-owned LOOKUP_i = F + N*E + (N+1)*J + N*k_i*U + endpoints"}
    }
    pub(in crate::replicated_decoder) const fn callable_site_index(callable:usize,s:Site) -> Index {
        let start=match callable {0=>7,1=>25,2=>26,3=>28,4=>10,5=>14,6=>15,7=>22,8=>19,9|10=>14,_=>panic!("T09 callable index")};
        let paths=since(start);
        Index {instance:CALLABLE_SITES[callable],local:s.0,primitive:s.1,paths,
            owner:"T09 header controls; actual same-definition callable ABI",
            delegation:"exact inactive occurrence descriptor, no adopted fee"}
    }
    pub(in crate::replicated_decoder) const fn index(instance:&'static str,s:Site) -> Index {
        let stage=import_stage(instance);let local=local_stage(s.0);
        let start=if stage>local {stage}else{local};
        let mut paths=since(start);
        if prefix(s.1,"panic") {paths=if import_stage(instance)<26 {1<<30}else{1<<31};}
        if prefix(instance,"HB") && (equal(s.0,"Binding")||equal(s.0,"Err")||equal(s.0,"early.return")) {paths=1<<stage;}
        if equal(s.0,"HC03.cap.Bounds")||equal(s.0,"HC03.cap.Err")||equal(s.0,"HC03.cap.return"){paths=1<<24;}
        if equal(s.0,"HC04.capacity.Bounds")||equal(s.0,"HC04.capacity.Err")||equal(s.0,"HC04.capacity.return"){paths=1<<27;}
        if equal(s.0,"RS01.Binding")||equal(s.0,"RS01.Err")||equal(s.0,"RS01.return"){paths=1<<9;}
        if equal(s.0,"RS03.Bounds")||equal(s.0,"RS03.Err")||equal(s.0,"RS03.return"){paths=1<<13;}
        if prefix(instance,"RS.prepay.poison"){paths=1<<19;}
        if equal(instance,"RS.prepay") {
            if equal(s.0,"guard.drop.unlock")||equal(s.0,"ledger.binding"){paths=since(20);}
            else if prefix(s.0,"Counter"){paths=1<<15;}
            else if prefix(s.0,"Capacity"){paths=1<<17;}
            else if prefix(s.0,"Burned"){paths=1<<20;}
            else if prefix(s.0,"burned"){paths=since(20);}
            else if prefix(s.0,"accumulate.overflow"){paths=1<<21;}
            else if equal(s.0,"accumulate.None.transfer"){paths=1<<21;}
            else if prefix(s.0,"accumulate.limit.Work")||prefix(s.0,"accumulate.limit.Err")||prefix(s.0,"accumulate.limit.return"){paths=1<<45;}
            else if prefix(s.0,"accumulate.Some.tail")||equal(s.0,"used.binding"){paths=since(22);}
            else if prefix(s.0,"accumulate.Some")||equal(s.0,"accumulate.next")||prefix(s.0,"accumulate.limit.")||prefix(s.0,"accumulate.greater"){paths=since(21)&!(1<<21);}
            else if prefix(s.0,"burn.")||prefix(s.0,"used.")||prefix(s.0,"accumulate."){paths=since(21);}
            else if prefix(s.0,"commit.")||prefix(s.0,"reset.")||equal(s.0,"Ok")||equal(s.0,"unit"){paths=since(22);}
            else if prefix(s.0,"floor."){paths=since(16);}
            else if prefix(s.0,"root.")||prefix(s.0,"ledger.")||prefix(s.0,"as_ref.")||prefix(s.0,"Option.as_ref"){paths=since(18);}
            else if prefix(s.0,"lock.")||prefix(s.0,"Mutex.lock"){paths=since(19);}
        }
        if prefix(instance,"manifest.Q")||prefix(instance,"collection.Q"){paths=BEFORE_VEC|VEC_REFUSAL|UNWIND|SUCCESS;}
        Index {instance,local:s.0,primitive:s.1,paths,owner:"T09 header controls (inactive)",
            delegation:"accounting import: exact named template, C included once"}
    }
    const Q_PATHS:&[(&str,&str,u64)]=&[
        ("HC","HC01.inner.plus.question",1<<5),("HC","HC01.outer.plus.question",1<<6),
        ("HC","HC02.inner.question",1<<7),("HC","HC02.visits.question",(1<<7)|(1<<8)),
        ("HC","HC02.resize.question",(((1<<23)-1)&!((1<<9)-1))|(((1<<13)-1)<<33)),
        ("HC","HC03.peak.question",1<<23),("HC","HC03.admit.question",1<<25),
        ("HC","HC04.reserve.question",1<<26),("HC","HC06.activation.question",failure_group(28)),
        ("RS","RS02.floor.question",failure_group(10)),("RS","RS03.sub.question",1<<11),
        ("RS","RS03.plus.question",1<<12),("RS","RS04.resize.question",failure_group(14)),
        ("RS","RS05.prepay.question",(((1<<22)-1)&!((1<<15)-1))|(31<<38)|(1<<45)),
        ("RS.floor.add","question",1<<10),("RS.prepay.floor.add","question",1<<16),
        ("RS.prepay","floor.question",failure_group(16)),("RS.prepay","ledger.question",1<<18),
        ("RS.prepay","lock.question",1<<19),
        ("RS04.native.resize","bytes.question",1<<14),("RS04.native.resize","reserve.question",(1<<43)|(1<<44)),
        ("RS04.native.reserve","previous.question",(1<<43)|(1<<44)),
    ];
    pub(in crate::replicated_decoder) const fn cell_paths(instance:&'static str,s:Site,role:usize,iteration:usize) -> u64 {
        let paths=index(instance,s).paths;
        if equal(s.1,"Q") {let mut i=0;while i<Q_PATHS.len(){let rule=Q_PATHS[i];
            if equal(instance,rule.0)&&equal(s.0,rule.1) {
                let errors=if equal(instance,"RS.floor.add")&&iteration>0 {1<<(32+iteration)}
                    else if equal(instance,"RS.prepay.floor.add")&&iteration>0 {1<<(37+iteration)}else{rule.2};
                return if role==1||role==3 {errors}else if role==2 {paths&!errors}else{paths};}
            i=fixed_add(i,1);}panic!("T09 Q missing frontier");}
        paths
    }
    // One guard inventory per executable path. Poison contains a guard but is
    // alternative to the successful lock's local G, never its second owner.
    const GUARD_CUSTODY:&[(&str,u64)]=&[
        ("PoisonError<G>.contained.G",1<<19),
        ("prepay.local.G",since(20)),
    ];
    // Detailed inner frontiers sharing a caller's refusal selector. No closure
    // mapper, overflow refusal or failed native proposal is silently delegated
    // to a debit. Error operands precede Q; successful assignments persist.
    const FAILURE_INDEX: &[(&str,usize,&str)] = &[
        ("HB01.Binding",0,"collection.Q -> manifest.Q"),
        ("HB02.Binding",1,"collection.Q -> manifest.Q"),
        ("HB03.Binding",2,"collection.Q -> manifest.Q"),
        ("HB04.Binding",3,"collection.Q -> manifest.Q"),
        ("HB05.Binding",4,"collection.Q -> manifest.Q"),
        ("HC01.inner.plus.Bounds",5,"Q residual -> collection.Q -> manifest.Q"),
        ("HC01.outer.plus.Bounds",6,"Q residual -> collection.Q -> manifest.Q"),
        ("HC02.checked_add.Bounds",7,"Q residual -> collection.Q -> manifest.Q"),
        ("HC02.u64.try_from.Bounds",8,"mapper/error/Q -> collection.Q -> manifest.Q"),
        ("RS.identity.Binding",9,"helper temporaries -> collection.Q -> manifest.Q"),
        ("RS.floor.add0.Overflow",10,"iterator/mapper/Q -> collection.Q -> manifest.Q"),
        ("RS.floor.add1.Overflow",33,"iterator/mapper/Q -> collection.Q -> manifest.Q"),
        ("RS.floor.add2.Overflow",34,"iterator/mapper/Q -> collection.Q -> manifest.Q"),
        ("RS.floor.add3.Overflow",35,"iterator/mapper/Q -> collection.Q -> manifest.Q"),
        ("RS.floor.add4.Overflow",36,"iterator/mapper/Q -> collection.Q -> manifest.Q"),
        ("RS.floor.add5.Overflow",37,"iterator/mapper/Q -> collection.Q -> manifest.Q"),
        ("RS.total.checked_sub.Binding",11,"helper temporaries/Q -> collection.Q -> manifest.Q"),
        ("RS.total.plus.Bounds",12,"helper temporaries/Q -> collection.Q -> manifest.Q"),
        ("RS.total.cap.Bounds",13,"helper temporaries -> collection.Q -> manifest.Q"),
        ("NA.resize.checked_add.Resource",14,"mapper/Q -> collection.Q -> manifest.Q"),
        ("NA.reserve.proposal.overflow.None",43,"F/resource_error/N residual/mapper/Q -> collection.Q -> manifest.Q"),
        ("NA.reserve.proposal.limit.None",44,"F/resource_error/N residual/mapper/Q -> collection.Q -> manifest.Q"),
        ("prepay.identity.Counter",15,"resize effects persist; collection.Q -> manifest.Q"),
        ("prepay.floor.add0.Overflow",16,"resize effects persist; collection.Q -> manifest.Q"),
        ("prepay.floor.add1.Overflow",38,"resize effects persist; collection.Q -> manifest.Q"),
        ("prepay.floor.add2.Overflow",39,"resize effects persist; collection.Q -> manifest.Q"),
        ("prepay.floor.add3.Overflow",40,"resize effects persist; collection.Q -> manifest.Q"),
        ("prepay.floor.add4.Overflow",41,"resize effects persist; collection.Q -> manifest.Q"),
        ("prepay.floor.add5.Overflow",42,"resize effects persist; collection.Q -> manifest.Q"),
        ("prepay.payload.Capacity",17,"resize effects persist; collection.Q -> manifest.Q"),
        ("prepay.ledger.None.Burned",18,"resize effects persist; collection.Q -> manifest.Q"),
        ("prepay.lock.Poison.Burned",19,"PoisonError<G> unlock -> collection.Q -> manifest.Q"),
        ("prepay.burned.Burned",20,"G unlock -> collection.Q -> manifest.Q"),
        ("prepay.checked_add.Work",21,"burn remains true; G unlock -> collection.Q -> manifest.Q"),
        ("prepay.limit.greater.Work",45,"burn remains true; next retires; G unlock -> collection.Q -> manifest.Q"),
        ("RS.admit_peak.Resource.Bounds",22,"n+1 debit persists; collection.Q -> manifest.Q"),
        ("T09P.checked_add.Bounds",23,"n+1 debit persists; collection.Q -> manifest.Q"),
        ("T09P.cap.Bounds",24,"n+1 debit persists; collection.Q -> manifest.Q"),
        ("T09P.admit_peak.Resource.Bounds",25,"n+1 debit persists; collection.Q -> manifest.Q"),
        ("HC04.try_reserve_exact.Allocation",26,"error/F/Q -> empty-or-allocated Vec -> collection.Q -> manifest.Q"),
        ("HC04.capacity.Bounds",27,"allocated Vec -> collection.Q -> manifest.Q"),
        ("HC06.as_u64.None.Binding",28,"Vec -> collection.Q -> manifest.Q"),
        ("HC06.u32.try_from.Err.None.Binding",46,"discard TryFromIntError; Vec -> collection.Q -> manifest.Q"),
        ("OR.expect/OriginalContext.invariant.panic",30,"live temporaries/G before Q; references only to source/E"),
        ("OR.with.Vec.invariant.panic",31,"live temporaries -> Vec -> collection.Q -> manifest.Q"),
        ("HC07.String.OOM",32,"native abort, not recoverable Q or unwind cleanup"),
    ];

    #[cfg(test)]
    pub(in crate::replicated_decoder) mod tests {
        use super::*;
        use original_source::header_census_oracle as oracle;
        pub(in crate::replicated_decoder) fn producer_header_oracle()->original_source::stage_t_expectation::Ledger{
            partitioned_header_oracle(lookup_source_record())
        }
        pub(in crate::replicated_decoder) fn bounded_producer_header_oracle(n:u128)->original_source::stage_t_expectation::Ledger{
            partitioned_header_oracle(bounded_lookup_source_record(n))
        }
        fn partitioned_header_oracle(lookups:oracle::Record)->original_source::stage_t_expectation::Ledger{
            use original_source::stage_t_expectation::{Occurrence,checked_ledger};
            let peak_sites=["HC03.checked_add.CMAX","HC03.CMAX","HC03.eager.Bounds","HC03.ok_or",
                "HC03.peak.question","HC03.peak","HC03.cap.compare","HC03.cap.greater","HC03.cap.if",
                "HC03.cap.Bounds","HC03.cap.Err","HC03.cap.return","HC03.admit.question"];
            let mut occurrences=Vec::new();
            for (owner,record) in [("original",oracle::original()),("header",header_source_record()),
                ("lookup",lookups),("leaves",leaves_source_record()),("callable",callable_source_record())]{
                if owner=="callable"{assert_eq!(record.imports.len(),11);}
                for &(instance,group,n) in &record.imports{assert!(n>0);for (&site,e) in &record.groups[group]{
                    let peak=match owner{
                        "original"=>["HC03.owned.budget.used","HC03.owned.budget.peak"].contains(&instance),
                        "header"=>(group=="header"&&peak_sites.contains(&site))||["HC03.used","HC03.admit","HC03.peak.ok_or"].contains(&instance),
                        "callable"=>instance=="precopy.bounds",_=>false};
                    let row=if peak{"T09P"}else{"T09"};
                    occurrences.push(Occurrence{owner,instance,group,site,role:"control",index:0,multiplicity:n as u128,row,kvps:e.cost,paths:None});
                    for (index,&(role,c)) in e.endpoints.iter().enumerate(){let z=c.2 as u128;
                        occurrences.push(Occurrence{owner,instance,group,site,role,index,multiplicity:n as u128,row,
                            kvps:[1,u128::from(c.4),z.checked_mul(2).unwrap(),z],paths:None});}
                }}
            }
            checked_ledger(&[("T09","INITIAL"),("T09P","INITIAL")],occurrences)
        }
        pub(in crate::replicated_decoder) fn producer_header_metadata_oracle()->[u128;5]{
            [16384,"pllm.replicated-decoder.manifest.v1".len() as u128,size_of::<Manifest>() as u128,
                size_of::<Q>() as u128,original_source::stage_t_expectation::private_layouts().manifest_floor]
        }
        // Source/type registrations, not table traversal or production helper
        // reuse. Same-typed sites share a registration only when their source
        // IDs are explicitly listed. Every logical cell owns its named Z role.
        fn header_source_record()->oracle::Record {
            let mut r=oracle::Record::default();let g="header";
            r.traffic::<(&OriginalSourcePlan,&E,&OwnedBudget,usize,usize,Id,Id,Id,Q,Q)>(g,"HC00.parameter.bindings",1,10);
            r.traffic::<Q>(g,"HC00.manifest.mut.binding",1,0);
            r.bind::<&str>(g,"HC01.schema",false);r.call::<(&str,),usize>(g,"HC01.schema.len",false);
            r.call::<(),usize>(g,"HC01.size_of.Manifest",false);
            r.question::<usize,D>(g,"HC01.inner.plus.question HC01.outer.plus.question HC02.inner.question HC03.peak.question");
            r.bind::<usize>(g,"HC01.metadata HC02.one HC03.CMAX HC03.peak HC04.Vec.new.len.zero HC04.Vec.new.capacity.zero HC08.rows.field HC08.outputs.field",false);
            r.call::<(usize,),Result<u64,D>>(g,"HC02.t09_config_copy_visits",true);
            r.call::<(usize,usize),Option<usize>>(g,"HC02.checked_add HC03.checked_add.CMAX",true);
            r.bind::<D>(g,"HC02.eager.Bounds HC03.eager.Bounds HC03.cap.Bounds HC04.capacity.Bounds HC06.eager.Binding",true);
            r.call::<(Option<usize>,D),Result<usize,D>>(g,"HC02.ok_or HC03.ok_or",true);
            r.call::<(usize,),Result<u64,TryFromIntError>>(g,"HC02.u64.try_from",true);
            r.traffic::<Result<u64,D>>(g,"HC02.t09_config_copy_visits.tail",2,0);r.question::<u64,D>(g,"HC02.visits.question");
            r.bind::<&&OriginalSourcePlan>(g,"HC02.original.reborrow",false);r.bind::<&OriginalSourcePlan>(g,"HC02.original.coerce",false);
            r.bind::<&mut Q>(g,"HC02.manifest.loan",false);
            r.question::<(),D>(g,"HC02.resize.question HC03.admit.question HC04.reserve.question");
            r.traffic::<usize>(g,"HC03.cap.compare HC04.capacity.compare HC04.copy.length.read.write",2,1);
            r.bind::<bool>(g,"HC03.cap.greater HC04.capacity.not_equal",false);r.branch::<bool>(g,"HC03.cap.if HC04.capacity.if",false);
            r.bind::<Result<H,D>>(g,"HC03.cap.Err HC04.capacity.Err HC08.Ok.H",true);
            r.traffic::<Result<H,D>>(g,"HC03.cap.return HC04.capacity.return HC08.return",2,0);
            r.call::<(),Vec<u8>>(g,"HC04.Vec.new",false);r.bind::<Vec<u8>>(g,"HC04.bytes HC08.config.field.move",false);
            r.bind::<&mut Vec<u8>>(g,"HC04.reserve.loan HC04.copy.loan",false);
            r.call::<(&mut Vec<u8>,usize),Result<(),TryReserveError>>(g,"HC04.try_reserve_exact",true);
            r.call::<(&Vec<u8>,),usize>(g,"HC04.capacity",false);r.traffic::<usize>(g,"HC04.capacity.field.read",1,0);
            r.call::<(&mut Vec<u8>,&[u8]),()>(g,"HC04.extend_from_slice",false);
            r.call::<(&E,),&json::ImportedValue>(g,"HC05.E.payload",false);r.bind::<&json::ImportedValue>(g,"HC05.payload.loan",false);
            r.traffic::<&json::ImportedValue>(g,"HC05.payload.return",2,0);
            r.call::<(&json::ImportedValue,),&Value>(g,"HC05.ImportedValue.value",false);
            r.bind::<&Value>(g,"HC05.value.loan HC05.params",false);r.traffic::<&Value>(g,"HC05.value.return",2,0);
            r.call::<(&Value,),Option<u64>>(g,"HC06.as_u64",true);r.branch::<&Value>(g,"HC06.Value.match",false);
            r.call::<(&serde_json::Number,),Option<u64>>(g,"HC06.Number.as_u64",true);r.branch::<&serde_json::Number>(g,"HC06.Number.match",false);
            r.bind::<Option<u64>>(g,"HC06.as_u64.Some HC06.as_u64.None",true);
            r.call::<(u64,),Result<u32,TryFromIntError>>(g,"HC06.u32.try_from",true);
            r.call::<(Result<u32,TryFromIntError>,),Option<u32>>(g,"HC06.Result.ok",true);
            r.branch::<Result<u32,TryFromIntError>>(g,"HC06.Result.ok.match",true);
            r.bind::<Option<u32>>(g,"HC06.Result.ok.Some HC06.Result.ok.None",true);
            r.traffic::<TryFromIntError>(g,"HC06.Result.ok.discard.error",1,0);
            r.call::<(Option<u32>,D),Result<u32,D>>(g,"HC06.ok_or",true);r.question::<u32,D>(g,"HC06.activation.question");
            r.bind::<u32>(g,"HC06.activation HC07.default.activation",false);
            r.call::<(&str,),String>(g,"HC07.Into.String HC07.From.str HC07.str.to_owned",false);
            r.bind::<String>(g,"HC07.String HC08.schema.field.move",false);r.traffic::<usize>(g,"HC07.String.fields",3,0);
            r.call::<(),ExecutionPolicy>(g,"HC07.ExecutionPolicy.default",false);
            r.bind::<RangePolicy>(g,"HC07.default.Static HC07.Checked",true);r.bind::<LookupPolicy>(g,"HC07.default.PerToken",true);
            r.bind::<SelectionPolicy>(g,"HC07.default.Expanded",true);r.bind::<PeerTransport>(g,"HC07.default.Http",true);
            r.bind::<ExecutionPolicy>(g,"HC07.default.struct HC07.policy.struct HC08.execution.field.move",false);
            r.traffic::<u32>(g,"HC07.activation.field",1,0);r.traffic::<LookupPolicy>(g,"HC07.update.lookup.move",1,0);
            r.traffic::<SelectionPolicy>(g,"HC07.update.selection.move",1,0);r.traffic::<PeerTransport>(g,"HC07.update.transport.move",1,0);
            r.call::<(),TensorMap>(g,"HC08.tensors.new",false);r.call::<(),SourceNorms>(g,"HC08.norms.new",false);
            r.bind::<WeightMode>(g,"HC08.Public HC08.weights.field",true);
            r.bind::<Id>(g,"HC08.program.zero HC08.source.field HC08.composition.field HC08.session.field HC08.program.field",false);
            r.bind::<TensorMap>(g,"HC08.tensors.field.move",false);r.bind::<SourceNorms>(g,"HC08.norms.field.move",false);
            r.bind::<Manifest>(g,"HC08.Manifest.literal HC08.manifest.binding HC08.H.manifest.field.move",false);
            r.bind::<Q>(g,"HC08.H.manifest_charge.field.move HC08.H.collection_charge.field.move",false);r.bind::<H>(g,"HC08.H.literal",false);
            let g="raw.len";r.call::<(&[u8],),usize>(g,"slice.len",false);r.traffic::<usize>(g,"slice.len.read",1,0);
            let g="plus";
            r.call::<(usize,usize),Result<usize,D>>(g,"plus",true);r.call::<(usize,usize),Option<usize>>(g,"checked_add",true);
            r.bind::<D>(g,"eager.Bounds",true);r.call::<(Option<usize>,D),Result<usize,D>>(g,"ok_or",true);
            r.traffic::<Result<usize,D>>(g,"return",2,0);
            let g="resize";
            r.call::<(&OriginalSourcePlan,&mut Q,usize,u64),Result<(),D>>(g,"RS00.t09_resize",true);
            r.traffic::<bool>(g,"RS01.not.read",1,1);r.bind::<bool>(g,"RS01.not RS03.cap.greater",false);
            r.branch::<bool>(g,"RS01.if RS03.cap.if",false);r.bind::<D>(g,"RS01.Binding RS03.eager.Binding RS03.Bounds",true);
            r.bind::<Result<(),D>>(g,"RS01.Err RS03.Err",true);r.traffic::<Result<(),D>>(g,"RS01.return RS03.return RS06.admit.tail",2,0);
            r.call::<(usize,usize),usize>(g,"RS02.max.bytes RS02.max.floor",false);
            r.question::<usize,D>(g,"RS02.floor.question RS03.sub.question RS03.plus.question");
            r.bind::<usize>(g,"RS02.target RS03.total",false);r.call::<(usize,usize),Option<usize>>(g,"RS03.checked_sub",true);
            r.call::<(Option<usize>,D),Result<usize,D>>(g,"RS03.ok_or",true);r.traffic::<usize>(g,"RS03.cap.compare",2,1);
            r.question::<(),D>(g,"RS04.resize.question RS05.prepay.question");r.bind::<&Q>(g,"RS05.prepay.reborrow",false);
            let g="payload";
            r.call::<(&Q,),usize>(g,"Q.payload_bytes",false);r.traffic::<usize>(g,"charged.bytes.read",1,0);
            r.call::<(),usize>(g,"size_of.Q",false);r.traffic::<usize>(g,"subtract.operands",2,1);
            r.bind::<usize>(g,"subtract.result",false);r.traffic::<usize>(g,"return",2,0);
            let g="used";
            r.call::<(&Budget,),usize>(g,"Budget.used_bytes",false);r.bind::<&AtomicUsize>(g,"used.loan",false);
            r.bind::<AtomicOrdering>(g,"SeqCst",true);r.call::<(&AtomicUsize,AtomicOrdering),usize>(g,"Atomic.load",false);
            r.traffic::<usize>(g,"return",2,0);
            let g="admit";
            r.call::<(&Budget,usize),Result<(),N>>(g,"Budget.admit_peak",true);r.traffic::<usize>(g,"limit.read",1,0);
            r.traffic::<usize>(g,"limit.compare",2,1);r.bind::<bool>(g,"greater",false);r.branch::<bool>(g,"if",false);
            r.bind::<N>(g,"Resource",true);r.bind::<Result<(),N>>(g,"Err Ok",true);r.traffic::<Result<(),N>>(g,"refusal.return return",2,0);
            r.bind::<&AtomicUsize>(g,"peak.loan",false);r.bind::<AtomicOrdering>(g,"SeqCst",true);
            r.call::<(&AtomicUsize,usize,AtomicOrdering),usize>(g,"Atomic.fetch_max",false);r.bind::<()>(g,"unit",false);
            let g="native.resize";
            r.call::<(&mut Q,usize),Result<(),N>>(g,"Q.resize_payload",true);r.call::<(),usize>(g,"size_of.Q",false);
            r.call::<(usize,usize),Option<usize>>(g,"checked_add",true);r.bind::<N>(g,"eager.Resource",true);
            r.call::<(Option<usize>,N),Result<usize,N>>(g,"ok_or",true);r.question::<usize,N>(g,"bytes.question");
            r.bind::<usize>(g,"bytes growth.delta nongrowth.delta.including.zero",false);r.traffic::<usize>(g,"charged.bytes.read",1,0);
            r.traffic::<usize>(g,"greater.compare growth.subtract nongrowth.subtract",2,1);
            r.bind::<bool>(g,"greater",false);r.branch::<bool>(g,"if",false);
            r.bind::<&Arc<Budget>>(g,"growth.arc.loan nongrowth.arc.loan",false);
            r.call::<(&Arc<Budget>,),&Budget>(g,"growth.Arc.deref nongrowth.Arc.deref",false);r.question::<(),N>(g,"reserve.question");
            r.traffic::<usize>(g,"charged.bytes.assign",1,1);r.bind::<()>(g,"unit",false);r.bind::<Result<(),N>>(g,"Ok",true);
            r.traffic::<Result<(),N>>(g,"return",2,0);
            let g="reserve";
            r.call::<(&Budget,usize),Result<(),N>>(g,"Budget.reserve_bytes",true);r.traffic::<usize>(g,"limit.read",1,0);
            r.bind::<&AtomicUsize>(g,"used.loan peak.loan",false);
            r.bind::<AtomicOrdering>(g,"fetch_update.success.SeqCst fetch_update.failure.SeqCst peak.SeqCst",true);
            r.question::<usize,N>(g,"previous.question");r.bind::<usize>(g,"previous sum",false);r.traffic::<usize>(g,"previous.plus.bytes",2,1);
            r.call::<(&AtomicUsize,usize,AtomicOrdering),usize>(g,"Atomic.fetch_max",false);
            r.bind::<()>(g,"unit",false);r.bind::<Result<(),N>>(g,"Ok",true);r.traffic::<Result<(),N>>(g,"return",2,0);
            let g="proposal.body";
            r.traffic::<(usize,usize)>(g,"capture.bytes.limit.read",1,0);r.call::<(usize,usize),Option<usize>>(g,"checked_add",true);
            r.branch::<Option<usize>>(g,"match",true);r.bind::<usize>(g,"Some.next",false);r.traffic::<usize>(g,"limit.compare",2,1);
            r.bind::<bool>(g,"less_equal",false);r.branch::<bool>(g,"guard",false);r.bind::<Option<usize>>(g,"Some None",true);
            r.traffic::<Option<usize>>(g,"return",2,0);
            let g="release";
            r.call::<(&Budget,usize),()>(g,"Budget.release_bytes",false);r.bind::<&AtomicUsize>(g,"used.loan",false);
            r.bind::<AtomicOrdering>(g,"SeqCst",true);r.call::<(&AtomicUsize,usize,AtomicOrdering),usize>(g,"Atomic.fetch_sub",false);
            r.traffic::<()>(g,"return",2,0);
            let g="charge.drop";
            r.call::<(&mut Q,),()>(g,"Q.drop",false);r.bind::<&Arc<Budget>>(g,"arc.loan",false);
            r.call::<(&Arc<Budget>,),&Budget>(g,"Arc.deref",false);r.traffic::<usize>(g,"bytes.read bytes.endpoint",1,0);
            r.call::<(&mut Arc<Budget>,),()>(g,"Arc.field.drop.native",false);
            // Three distinct ok_or specializations, with the same six source
            // roles but independently typed T/X whole containers and endpoints.
            fn ok<T,X>(r:&mut oracle::Record,g:&'static str) {
                r.branch::<Option<T>>(g,"ok_or.match",true);r.bind::<Result<T,X>>(g,"ok_or.Ok ok_or.Err",true);
                r.traffic::<T>(g,"ok_or.success.forward",1,0);r.traffic::<X>(g,"ok_or.error.forward",1,0);
                r.traffic::<Result<T,X>>(g,"ok_or.return",2,0);
            }
            ok::<usize,D>(&mut r,"ok.usize.D");ok::<u32,D>(&mut r,"ok.u32.D");ok::<usize,N>(&mut r,"ok.usize.N");
            r.import("header","HC",1);r.import("raw.len","R1.len R2.len R3.len R4.len",1);
            r.import("plus","HC01.inner.plus HC01.outer.plus RS03.plus",1);r.import("resize","RS",1);
            r.import("payload","RS02.payload RS03.payload RS.prepay.payload",1);r.import("used","HC03.used RS03.used",1);
            r.import("admit","HC03.admit RS06.admit",1);r.import("native.resize","RS04.native.resize",1);
            r.import("reserve","RS04.native.reserve",1);r.import("proposal.body","RS04.native.proposal",1);
            r.import("release","RS04.native.release manifest.Q.release collection.Q.release",1);
            r.import("charge.drop","manifest.Q.drop collection.Q.drop",1);
            r.import("ok.usize.D","HC01.inner.plus.ok_or HC01.outer.plus.ok_or HC02.visits.ok_or HC03.peak.ok_or RS03.sub.ok_or RS03.plus.ok_or",1);
            r.import("ok.u32.D","HC06.activation.ok_or",1);r.import("ok.usize.N","RS04.native.resize.ok_or",1);r
        }
        fn lookup_source_groups()->oracle::Record {
            let mut r=oracle::Record::default();let g="lookup.fixed";
            r.bind::<&str>(g,"key.literal borrowed.key.deref.reborrow",false);
            r.call::<(&Value,&str),&Value>(g,"Index.outer",false);
            r.call::<(&&str,&Value),Option<&Value>>(g,"Index.borrowed.key.forward",true);
            r.traffic::<&str>(g,"borrowed.key.forward",1,0);r.call::<(&str,&Value),Option<&Value>>(g,"str.index_into",true);
            r.branch::<&Value>(g,"Value.Object.match",false);r.bind::<&Object>(g,"Object.loan",false);
            r.call::<(&Object,&str),Option<&Value>>(g,"Map.get",true);r.bind::<&Tree>(g,"BTree.loan",false);
            r.call::<(&Tree,&str),Option<&Value>>(g,"BTreeMap.get",true);r.bind::<Option<&Value>>(g,"Some None",true);
            r.bind::<&Value>(g,"static.Null.loan",false);r.call::<(Option<&Value>,&Value),&Value>(g,"Option.unwrap_or",false);
            r.branch::<Option<&Value>>(g,"unwrap.match",true);
            r.traffic::<Option<&Value>>(g,"return.str return.borrowed.key return.Map return.BTree",2,0);r.traffic::<&Value>(g,"return.outer",2,0);
            let g="lookup.entry";
            r.call::<(&String,),&str>(g,"String.borrow",false);r.call::<(&str,&str),Ordering>(g,"str.cmp",true);
            r.branch::<Ordering>(g,"Ordering.match",true);r.call::<(&str,),usize>(g,"stored.len key.len",false);
            r.call::<(usize,usize),Ordering>(g,"length.compare",true);
            r.raw("lookup.node","BTree.logical.node","native",[0,1,2*size_of::<usize>() as u128+size_of::<bool>() as u128,
                size_of::<usize>() as u128+size_of::<bool>() as u128],vec![
                ("node.index",oracle::endpoint::<usize>(false)),("node.predicate",oracle::endpoint::<bool>(false))]);
            let bytes=2*size_of::<u8>() as u128+size_of::<Ordering>() as u128;
            r.raw("lookup.byte","byte.pair","native",[0,1,bytes,bytes],vec![
                ("stored.byte",oracle::endpoint::<u8>(false)),("key.byte",oracle::endpoint::<u8>(false)),("byte.order",oracle::endpoint::<Ordering>(true))]);
            r.branch::<Ordering>("lookup.byte","byte.ordering",true);r.traffic::<&Value>("lookup.endpoint","borrowed.result.forward",1,0);
            r
        }
        fn lookup_source_record()->oracle::Record {
            let mut r=lookup_source_groups();
            // Explicit source keys and length bounds. No production LENGTHS or
            // lookup() composition supplies these five independent instances.
            r.import("lookup.fixed","pipeline.F components.F linear.F params.F max_abs_activation.F",1);
            r.import("lookup.entry","pipeline.E components.E linear.E params.E max_abs_activation.E",65536);
            r.import("lookup.node","pipeline.J components.J linear.J params.J max_abs_activation.J",65537);
            r.import("lookup.byte","pipeline.U",65536*8);r.import("lookup.byte","components.U",65536*10);
            r.import("lookup.byte","linear.U params.U",65536*6);r.import("lookup.byte","max_abs_activation.U",65536*18);
            r.import("lookup.endpoint","pipeline.end components.end linear.end params.end max_abs_activation.end",1);r
        }
        fn bounded_lookup_source_record(n:u128)->oracle::Record {
            let mut r=lookup_source_groups();
            // Handwritten source instances. Size of the literal, not of the
            // stored key, limits pairs (including equal prefixes and misses).
            for (width,ids) in [
                (8u128,["pipeline.F","pipeline.E","pipeline.J","pipeline.U","pipeline.end"]),
                (10,["components.F","components.E","components.J","components.U","components.end"]),
                (6,["linear.F","linear.E","linear.J","linear.U","linear.end"]),
                (6,["params.F","params.E","params.J","params.U","params.end"]),
                (18,["max_abs_activation.F","max_abs_activation.E","max_abs_activation.J","max_abs_activation.U","max_abs_activation.end"]),
            ] {
                let counts=[1,n,n.checked_add(1).unwrap(),n.checked_mul(width).unwrap(),1];
                let groups=["lookup.fixed","lookup.entry","lookup.node","lookup.byte","lookup.endpoint"];
                for ((id,group),count) in ids.into_iter().zip(groups).zip(counts) {
                    if count!=0 {r.import(group,id,usize::try_from(count).unwrap());}
                }
            }
            r
        }
        fn leaves_source_record()->oracle::Record {
            let mut r=oracle::Record::default();let g="allocations";
            r.raw(g,"HC04.Vec.native.allocation.request.n HC07.String.native.allocation.OOM.abort","native",[1,1,0,0],vec![]);
            r.traffic::<u8>(g,"HC04.config.byte.read.write",2*16384,0);
            r.traffic::<u8>(g,"HC07.schema.byte.read.write",2*"pllm.replicated-decoder.manifest.v1".len(),0);
            let g="deep.endpoints";
            r.call::<(&mut Vec<u8>,),()>(g,"config.Vec.drop.native",false);
            r.call::<(&mut String,),()>(g,"schema.String.drop.native",false);
            r.call::<(&mut TensorMap,),()>(g,"tensors.empty.drop.native",false);
            r.call::<(&mut SourceNorms,),()>(g,"norms.empty.drop.native",false);
            r.import("allocations","allocation.leaves",1);r.import("deep.endpoints","owned.backing.endpoints",1);r
        }
        fn callable_source_record()->oracle::Record {
            let mut r=oracle::poison_mapper();
            oracle::mapper::<Result<u64,TryFromIntError>,TryFromIntError,D,Result<u64,D>,_>(&mut r,"visits.bounds",&t09_bounds::<TryFromIntError>);
            r.traffic::<u64>("visits.bounds","map_err.ok.forward",2,0);
            oracle::mapper::<Result<(),N>,N,D,Result<(),D>,_>(&mut r,"precopy.bounds",&t09_bounds::<N>);
            r.traffic::<()>("precopy.bounds","map_err.ok.forward",2,0);
            oracle::mapper::<Result<(),TryReserveError>,TryReserveError,D,Result<(),D>,_>(&mut r,"allocation",&t09_allocation);
            r.traffic::<()>("allocation","map_err.ok.forward",2,0);
            fn activation<F:FnOnce(u64)->Option<u32>>(r:&mut oracle::Record,_:&F) {
                let g="activation";r.bind::<F>(g,"callable.operand",false);
                r.call::<(Option<u64>,F),Option<u32>>(g,"and_then.adapter",true);r.branch::<Option<u64>>(g,"and_then.match",true);
                r.bind::<u64>(g,"and_then.Some.n",false);r.traffic::<u64>(g,"and_then.forward.n",1,0);
                r.bind::<Option<u32>>(g,"and_then.None",true);r.call::<(F,(u64,)),Option<u32>>(g,"and_then.invoke",true);
                r.traffic::<u64>(g,"and_then.item.parameter.n",1,1);r.traffic::<Option<u32>>(g,"and_then.item.return and_then.return",2,0);
            }
            activation(&mut r,&t09_activation);
            oracle::mapper::<Result<usize,O>,O,D,Result<usize,D>,_>(&mut r,"floor.bounds",&t09_bounds::<O>);
            r.traffic::<usize>("floor.bounds","map_err.ok.forward",2,0);
            oracle::mapper::<Result<(),N>,N,D,Result<(),D>,_>(&mut r,"resize.bounds",&t09_bounds::<N>);
            r.traffic::<()>("resize.bounds","map_err.ok.forward",2,0);
            oracle::mapper::<Result<(),O>,O,D,Result<(),D>,_>(&mut r,"prepay.bounds",&t09_bounds::<O>);
            r.traffic::<()>("prepay.bounds","map_err.ok.forward",2,0);
            oracle::mapper::<Result<(),N>,N,D,Result<(),D>,_>(&mut r,"admit.bounds",&t09_bounds::<N>);
            r.traffic::<()>("admit.bounds","map_err.ok.forward",2,0);
            // Opaque native F stays at its owner. Consume its reviewed whole
            // numeric record, never EXACT or a guessed field-size sum.
            let n=pllm_garble::shared_allocation::OwnedBudgetResources::RESERVATION_CALLABLE_LAYOUTS;
            let g="proposal";let f=[n.proposal.callable.size,n.proposal.callable.alignment];
            r.call_layout(g,"reserve_update.factory",oracle::layout::<(usize,usize)>(),f,false);
            r.traffic::<(usize,usize)>(g,"reserve_update.parameter.bindings",1,2);
            r.traffic_layout(g,"reserve_update.factory.return",f,2,0);
            r.call_layout(g,"fetch_update.call",[n.proposal.fetch_update_operands.size,n.proposal.fetch_update_operands.alignment],oracle::layout::<Result<usize,usize>>(),true);
            r.call_layout(g,"terminal.proposal.call",[n.proposal.mutable_call.size,n.proposal.mutable_call.alignment],oracle::layout::<Option<usize>>(),true);
            r.bind_layout(g,"reserve_update.closure",f,false);
            let n=n.failure_mapper;let g="resource.mapper";
            r.bind_layout(g,"callable.operand",[n.callable.size,n.callable.alignment],false);
            r.call_layout(g,"map_err.adapter",[n.adapter_operands.size,n.adapter_operands.alignment],oracle::layout::<Result<usize,N>>(),true);
            r.branch::<Result<usize,usize>>(g,"map_err.match",true);
            r.traffic::<usize>(g,"map_err.ok.forward map_err.error.forward",2,0);
            r.bind::<Result<usize,N>>(g,"map_err.ok.Result map_err.error.Result",true);
            r.call_layout(g,"map_err.invoke",[n.owned_call.size,n.owned_call.alignment],oracle::layout::<N>(),true);
            r.traffic::<(usize,)>(g,"map_err.item.ignored.input",1,0);r.bind::<N>(g,"map_err.body.error",true);
            r.traffic::<N>(g,"map_err.item.return",2,0);r.traffic::<Result<usize,N>>(g,"map_err.return",2,0);
            for g in ["visits.bounds","precopy.bounds","allocation","activation","floor.bounds","resize.bounds","prepay.bounds","admit.bounds","proposal","resource.mapper"] {r.import(g,g,1);}r
        }
        fn tokens(s:&str)->String {s.chars().filter(|c|!c.is_whitespace()).collect()}
        fn legacy_shared(source:&str)->String {
            let body=source.split(concat!("macro_rules! ","header_payload_function")).nth(1).unwrap()
                .split_once("=> {").unwrap().1.split("    };\n").next().unwrap();
            body.replace("$resize", "resize").replace("$visits", "config_copy_visits")
                .replace("$allocation!()", "|_|Error::Allocation")
                .replace("$activation_mapper!()", "|n|u32::try_from(n).ok()")
                .replace("header_capacity_error!($($bound_error)?)", "Error::Bounds")
        }
        // Finite source expander for these macro arms, not an operational call or
        // an archive/replay driver. Preserve strings, token boundaries, nested
        // groups and all actual invocation splices. Expected items below are
        // independent literals, never assembled from the current template.
        fn item_tokens(s:&str)->Vec<String> {
            let mut out=Vec::new();let mut it=s.chars().peekable();
            while let Some(c)=it.next() {
                if c.is_whitespace() {continue;}
                let mut token=c.to_string();
                if c=='"' {
                    let mut escaped=false;
                    for x in it.by_ref() {token.push(x);if x=='"'&&!escaped {break;}
                        escaped=if escaped {false}else{x=='\\'};}
                } else if c.is_alphanumeric()||c=='_' {
                    while it.peek().is_some_and(|x|x.is_alphanumeric()||*x=='_') {token.push(it.next().unwrap());}
                } else if let Some(&n)=it.peek() {
                    if ["::","->","=>","..","==","!=","<=",">=","<<",">>","||","&&"].contains(&format!("{c}{n}").as_str()) {
                        token.push(it.next().unwrap());
                    }
                }
                out.push(token);
            } out
        }
        fn group(s:&str,open:char,close:char)->(&str,&str) {
            let s=s.trim_start();assert!(s.starts_with(open));
            let mut depth=0;let mut quoted=false;let mut escaped=false;
            for (i,c) in s.char_indices() {
                if quoted {if c=='"'&&!escaped {quoted=false;}escaped=if escaped {false}else{c=='\\'};continue;}
                if c=='"' {quoted=true;continue;}
                if c==open {depth+=1;}else if c==close {depth-=1;if depth==0 {return (&s[1..i],&s[i+1..]);}}
            } panic!("unterminated fixture group")
        }
        fn arms<'a>(source:&'a str,name:&str)->Vec<(&'a str,&'a str)> {
            let definition=source.split_once(&format!("macro_rules! {name}")).unwrap().1;
            let (mut rest,_)=group(definition,'{','}');let mut out=Vec::new();
            while !rest.trim().is_empty() {
                let (pattern,tail)=group(rest,'(',')');
                let (body,tail)=group(tail.trim_start().strip_prefix("=>").unwrap(),'{','}');
                out.push((pattern,body));rest=tail.trim_start().strip_prefix(';').unwrap();
            } out
        }
        fn bindings(input:&str,shared:bool)->Vec<(String,String)> {
            // Array types contain semicolons too. Only the top-level item
            // signature terminator separates the actual invocation splices.
            let mut depth=0;let mut end=None;
            for (i,c) in input.char_indices() {match c {
                '('|'['=>depth+=1,')'|']'=>depth-=1,';' if depth==0=>{end=Some(i);break;},_=>{}
            }}
            let end=end.unwrap();let (signature,mut rest)=(&input[..end],&input[end+1..]);
            let signature=signature.trim_start().strip_prefix("@shared").unwrap_or(signature).trim();
            let mut fields=vec![("$(#[$attr])* $vis fn $name($($args)*) -> $result".into(),signature.into())];
            if shared {
                let (helpers,tail)=group(rest.trim_start().strip_prefix("helpers").unwrap(),'(',')');rest=tail.trim_start().strip_prefix(';').unwrap();
                for (name,value) in ["resize","visits","allocation","activation_mapper"].into_iter().zip(helpers.split(',')) {
                    fields.push((format!("${name}"),value.trim().into()));
                }
            }
            let (before,tail)=group(rest.trim_start().strip_prefix("before").unwrap(),'{','}');rest=tail;
            fields.push(("$($before)*".into(),before.into()));
            for (keyword,names) in [("owners",&["original","experiment","root"][..]),
                ("dimensions",&["rows","outputs"][..]),("identities",&["session","source","composition"][..]),
                ("locals",&["schema","metadata","manifest_charge","bytes","params","activation","manifest","collection_charge"][..])] {
                let (values,tail)=group(rest.trim_start().strip_prefix(keyword).unwrap(),'(',')');rest=tail.trim_start().strip_prefix(';').unwrap();
                let values=values.split(',').map(str::trim).collect::<Vec<_>>();assert_eq!(values.len(),names.len());
                for (name,value) in names.iter().zip(values) {fields.push((format!("${name}"),value.into()));}
            }
            if shared {for keyword in ["manifest_reservation","pre_copy","collection_reservation"] {
                let (value,tail)=group(rest.trim_start().strip_prefix(keyword).unwrap(),'{','}');rest=tail;
                fields.push((format!("$(${keyword})*"),value.into()));
            }}
            let (after,rest)=group(rest.trim_start().strip_prefix("after").unwrap(),'{','}');assert!(rest.trim().is_empty());
            fields.push(("$($after)*".into(),after.into()));fields
        }
        fn substitute(mut text:String,mut fields:Vec<(String,String)>)->String {
            // Longest first: $manifest must not eat $manifest_charge; likewise
            // replacements inserted as source splices must not be reinterpreted.
            fields.sort_by_key(|x|std::cmp::Reverse(x.0.len()));
            for (i,(name,_)) in fields.iter().enumerate() {text=text.replace(name,&format!("@@{i}@@"));}
            for (i,(_,value)) in fields.into_iter().enumerate() {text=text.replace(&format!("@@{i}@@"),&value);}text
        }
        fn expanded_legacy_item(source:&str,invocation:&str)->String {
            let macro_arms=arms(source,"header_payload_function");assert_eq!(macro_arms.len(),3);
            let forward=substitute(macro_arms[2].1.into(),bindings(invocation,false));
            let forwarded=group(forward.trim_start().strip_prefix("header_payload_function!").unwrap(),'{','}').0;
            let expanded=substitute(macro_arms[0].1.into(),bindings(forwarded,true));
            let mut expanded=expanded.replace("header_capacity_error!($($bound_error)?)", "Error::Bounds");
            for name in ["header_allocation_legacy","header_activation_legacy"] {
                let selector=arms(source,name);assert_eq!(selector.len(),1);
                expanded=expanded.replace(&format!("{name}!()"),selector[0].1);
            }
            assert!(!expanded.contains('$'));assert!(!expanded.contains("_legacy!"));expanded
        }
        #[test]
        fn t09_header_literal_occurrence_oracle() {
            let source=include_str!("source_entry_ingress.rs");
            let macro_body=source.split(concat!("macro_rules! ","header_payload_function")).nth(1).unwrap().split("#[path = \"source_geometry.rs\"]").next().unwrap();
            let expanded=legacy_shared(source);let shared=expanded.as_str();
            assert_eq!(shared.matches(".raw_configuration()").count(),5);
            assert_eq!(shared.matches("raw_configuration().len()").count(),4);
            assert_eq!(shared.matches("plus(").count(),2);
            assert_eq!(shared.matches("BTreeMap::new()").count(),2);
            for (needle,count) in [("$schema.len()",1),("resize(&",1),("config_copy_visits(",1),
                ("Vec::new()",1),(".try_reserve_exact(",1),(".capacity()",1),(".extend_from_slice(",1),
                (".payload().value()",1),(".as_u64()",1),(".and_then(|n|u32::try_from(n).ok())",1),
                ("schema:$schema.into()",1),("ExecutionPolicy::default()",1)] {
                assert_eq!(shared.matches(needle).count(),count,"{needle}");
            }
            assert_eq!(shared.matches("charge_external").count(),0);
            assert!(shared.contains("[\"pipeline\"][\"components\"][\"linear\"][\"params\"]"));
            assert!(shared.contains("$params[\"max_abs_activation\"]"));
            let pre_reserved=macro_body.split("@pre_reserved($budget:ident)").nth(1).unwrap().split("    };\n").next().unwrap();
            assert!(pre_reserved.contains("manifest_reservation {}"));
            assert!(pre_reserved.contains("collection_reservation {}"));
            assert!(!pre_reserved.contains("charge_external"));
            let needles=["let $schema=","let $metadata=","resize(&","$($pre_copy)*","let mut $bytes=",
                "let $params=","let $activation=","let $manifest="];
            let mut rest=shared;for n in needles {rest=&rest[rest.find(n).unwrap()+n.len()..];}
            // Separate independent finite counts, not copied aggregate tariffs.
            assert_eq!(IMPORTS.iter().filter(|x|x.1==1).count(),4);
            assert_eq!(IMPORTS.len(),32);
            assert_eq!(IMPORTS.iter().filter(|x|x.1==2).count(),3);
            assert_eq!(IMPORTS.iter().filter(|x|x.1==4).count(),3);
            assert_eq!(IMPORTS.iter().filter(|x|x.1==6).count(),2);
            assert_eq!(CALLABLE_SITES.len(),11);
            assert_eq!(LOOKUP_FIXED.iter().filter(|s|s.1=="C").count(),6);
            assert_eq!(HC.iter().filter(|s|s.0.starts_with("HC00")&&s.1=="C").count(),0);
            assert_eq!(HC.iter().filter(|s|s.0.starts_with("HC07")&&s.1=="Q").count(),0);
            assert_eq!(HEADER_ORIGINAL_TABLES[0].iter().filter(|s|s.0=="HC00.call.owned.by.HB06").count(),1);
            assert!(!HC.iter().any(|s|s.0.contains("conversion.question")));
        }
        #[test]
        fn t09_header_legacy_shared_whole_item_expansion_oracle() {
            let source=include_str!("source_entry_ingress.rs");
            let expected=r#"
                $(#[$attr])* $vis fn $name($($args)*) -> $result {
                    $($before)*
                    let $schema="pllm.replicated-decoder.manifest.v1";
                    let $metadata=plus(size_of::<Manifest>(),plus($schema.len(),$original.raw_configuration().len())?)?;
                    $($manifest_reservation)*
                    resize(&$original,&mut $manifest_charge,$metadata,config_copy_visits($original.raw_configuration().len())?)?;
                    $($pre_copy)*
                    let mut $bytes=Vec::new();
                    $bytes.try_reserve_exact($original.raw_configuration().len()).map_err(|_|Error::Allocation)?;
                    if $bytes.capacity()!=$original.raw_configuration().len() {return Err(Error::Bounds);}
                    $bytes.extend_from_slice($original.raw_configuration());
                    let $params=&$experiment.payload().value()["pipeline"]["components"]["linear"]["params"];
                    let $activation=$params["max_abs_activation"].as_u64().and_then(|n|u32::try_from(n).ok()).ok_or(Error::Binding)?;
                    let $manifest=Manifest {schema:$schema.into(),weights:WeightMode::Public,
                        execution:ExecutionPolicy {range_policy:RangePolicy::Checked,max_abs_activation:$activation,..ExecutionPolicy::default()},
                        config:$bytes,rows:$rows,outputs:$outputs,source:$source,composition:$composition,session:$session,
                        tensors:BTreeMap::new(),norms:BTreeMap::new(),program:[0;32]};
                    $($collection_reservation)*
                    $($after)*
                }
            "#;
            assert_eq!(tokens(&legacy_shared(source)),tokens(expected));
            let emitter=source.split(concat!("macro_rules! ","header_payload_function")).nth(1).unwrap()
                .split("#[path = \"source_geometry.rs\"]").next().unwrap();
            let legacy=emitter.split("helpers(resize, config_copy_visits, header_allocation_legacy, header_activation_legacy);").nth(1).unwrap();
            assert!(legacy.contains("pre_copy {}"));
            assert_eq!(legacy.matches("charge_external(0).map_err(|_|Error::Bounds)?").count(),2);
            // All three original invocations still enter this same legacy arm;
            // their original before/after splices and local bindings stay owned
            // by those sites. No new runtime forwarding frame is generated.
            let clients=source.split("impl SourceHeaderEntry {").last().unwrap();
            assert!(clients.contains("fn begin_mode("));assert!(clients.contains("fn begin_raw_entry("));
            let energy=include_str!("source_geometry/energy_entry/header_entry.rs");
            assert_eq!(energy.matches("header_payload_function! {").count(),1);
            assert!(!energy.contains("@pre_reserved("));
            assert_eq!(source.matches("    @pre_reserved(budget)\n").count(),1);
            assert!(source.contains("macro_rules! header_allocation_legacy { () => { |_|Error::Allocation }; }"));
            assert!(source.contains("macro_rules! header_activation_legacy { () => { |n|u32::try_from(n).ok() }; }"));
            assert!(source.contains("macro_rules! header_bounds_legacy { () => { |_| Error::Bounds }; }"));
        }
        #[test]
        fn t09_header_three_full_legacy_items_oracle() {
            // Provenance: the pre-specialization shared body/reservation arms
            // were read before this writer's first patch (old owner lines
            // 7–109). Its literal closures and tokens are frozen below. Actual
            // client splices are independently transcribed from the untouched
            // invocation owners: begin_mode, begin_raw_entry and HeaderPrepared
            // ::stage. Those invocation sites were NOT changed by the cut.
            // No Git revision or historical full-item snapshot is claimed: this
            // is the observed pre-cut emitter applied to unchanged client sites,
            // compared against the current recursively expanded full items.
            let source=include_str!("source_entry_ingress.rs");
            let clients=source.rsplit("impl SourceHeaderEntry {").next().unwrap();
            let actual=clients.split("header_payload_function! {").skip(1)
                .map(|s|expanded_legacy_item(source,group(&format!("{{{s}"),'{','}').0)).collect::<Vec<_>>();
            assert_eq!(actual.len(),2);
            let mode=r#"
                #[allow(clippy::too_many_arguments)]
                fn begin_mode(experiment:&[u8],config:&[u8],rows:usize,outputs:usize,
                    session:[u8;32],source:[u8;32],composition:[u8;32],defer_directory:bool,
                    candidate_directory:bool,) -> Result<Self,Error> {
                    if experiment.is_empty() || experiment.len()>32<<10 || config.is_empty()
                        || config.len()>source_policy::CONFIG_BYTES || session==[0;32]
                        || source==[0;32] || composition==[0;32] {return Err(Error::Binding);}
                    #[cfg(test)] HEADER_FACTORIES.with(|n|n.set(n.get()+1));
                    let geometry=(if candidate_directory {
                        source_geometry::GeometryOwner::prepare_candidate(experiment,config,rows,outputs)
                    } else {source_geometry::GeometryOwner::prepare(experiment,config,rows,outputs)})?;
                    let (original,experiment,limits,controller,root)=geometry.into_ingress();
                    let schema="pllm.replicated-decoder.manifest.v1";
                    let metadata=plus(size_of::<Manifest>(),plus(schema.len(),original.raw_configuration().len())?)?;
                    let mut manifest_charge=root.charge_external(0).map_err(|_|Error::Bounds)?;
                    resize(&original,&mut manifest_charge,metadata,config_copy_visits(original.raw_configuration().len())?)?;
                    let mut bytes=Vec::new();
                    bytes.try_reserve_exact(original.raw_configuration().len()).map_err(|_|Error::Allocation)?;
                    if bytes.capacity()!=original.raw_configuration().len() {return Err(Error::Bounds);}
                    bytes.extend_from_slice(original.raw_configuration());
                    let params=&experiment.payload().value()["pipeline"]["components"]["linear"]["params"];
                    let activation=params["max_abs_activation"].as_u64().and_then(|n|u32::try_from(n).ok()).ok_or(Error::Binding)?;
                    let manifest=Manifest {schema:schema.into(),weights:WeightMode::Public,
                        execution:ExecutionPolicy {range_policy:RangePolicy::Checked,max_abs_activation:activation,..ExecutionPolicy::default()},
                        config:bytes,rows:rows,outputs:outputs,source:source,composition:composition,session:session,
                        tensors:BTreeMap::new(),norms:BTreeMap::new(),program:[0;32]};
                    let collection_charge=root.charge_external(0).map_err(|_|Error::Bounds)?;
                    let directory=if defer_directory {None} else {
                        Some(snapshot_directory::OwnedSnapshotDirectory::create(&original,&controller,&root)?)
                    };
                    Ok(Self {
                        #[cfg(test)] header_drop_probe:None,
                        #[cfg(test)] collection_drop_probe:None,
                        #[cfg(test)] collection_after_drop_probe:None,
                        #[cfg(test)] retirement_manifest_before:append_retirement_support::Sentinel::dormant(),
                        #[cfg(test)] retirement_manifest_after:append_retirement_support::Sentinel::dormant(),
                        #[cfg(test)] retirement_collection_before:append_retirement_support::Sentinel::dormant(),
                        #[cfg(test)] retirement_collection_after:append_retirement_support::Sentinel::dormant(),
                        raw_premise:None,manifest,directory,original,experiment,limits,manifest_charge,
                        collection_charge,controller,root,failed:false,candidate_directory:candidate_directory,
                    })
                }
            "#;
            let raw=r#"
                #[allow(clippy::too_many_arguments)]
                fn begin_raw_entry(experiment:&[u8],config:&[u8],rows:usize,outputs:usize,
                    session:[u8;32],source:[u8;32],composition:[u8;32])->Result<Self,Error> {
                    if experiment.is_empty() || experiment.len()>32<<10 || config.is_empty()
                        || config.len()>source_policy::CONFIG_BYTES || session==[0;32]
                        || source==[0;32] || composition==[0;32] {return Err(Error::Binding);}
                    #[cfg(test)] HEADER_FACTORIES.with(|n|n.set(n.get()+1));
                    let geometry=source_geometry::GeometryOwner::prepare_raw_entry(experiment,config,rows,outputs)?;
                    let (original,experiment,limits,controller,root)=geometry.into_ingress();
                    let schema="pllm.replicated-decoder.manifest.v1";
                    let metadata=plus(size_of::<Manifest>(),plus(schema.len(),original.raw_configuration().len())?)?;
                    let mut manifest_charge=root.charge_external(0).map_err(|_|Error::Bounds)?;
                    resize(&original,&mut manifest_charge,metadata,config_copy_visits(original.raw_configuration().len())?)?;
                    let mut bytes=Vec::new();
                    bytes.try_reserve_exact(original.raw_configuration().len()).map_err(|_|Error::Allocation)?;
                    if bytes.capacity()!=original.raw_configuration().len() {return Err(Error::Bounds);}
                    bytes.extend_from_slice(original.raw_configuration());
                    let params=&experiment.payload().value()["pipeline"]["components"]["linear"]["params"];
                    let activation=params["max_abs_activation"].as_u64().and_then(|n|u32::try_from(n).ok()).ok_or(Error::Binding)?;
                    let manifest=Manifest {schema:schema.into(),weights:WeightMode::Public,
                        execution:ExecutionPolicy {range_policy:RangePolicy::Checked,max_abs_activation:activation,..ExecutionPolicy::default()},
                        config:bytes,rows:rows,outputs:outputs,source:source,composition:composition,session:session,
                        tensors:BTreeMap::new(),norms:BTreeMap::new(),program:[0;32]};
                    let collection_charge=root.charge_external(0).map_err(|_|Error::Bounds)?;
                    let directory=if true {None} else {
                        Some(snapshot_directory::OwnedSnapshotDirectory::create(&original,&controller,&root)?)
                    };
                    Ok(Self {
                        #[cfg(test)] header_drop_probe:None,
                        #[cfg(test)] collection_drop_probe:None,
                        #[cfg(test)] collection_after_drop_probe:None,
                        #[cfg(test)] retirement_manifest_before:append_retirement_support::Sentinel::dormant(),
                        #[cfg(test)] retirement_manifest_after:append_retirement_support::Sentinel::dormant(),
                        #[cfg(test)] retirement_collection_before:append_retirement_support::Sentinel::dormant(),
                        #[cfg(test)] retirement_collection_after:append_retirement_support::Sentinel::dormant(),
                        raw_premise:None,manifest,directory,original,experiment,limits,manifest_charge,
                        collection_charge,controller,root,failed:false,candidate_directory:false,
                    })
                }
            "#;
            let stage=r#"
                fn stage(geometry:&GeometryOwner,rows:usize,outputs:usize,
                    session:[u8;32],source:[u8;32],composition:[u8;32])->Result<RawHeaderStage,Error> {
                    let schema="pllm.replicated-decoder.manifest.v1";
                    let metadata=plus(size_of::<Manifest>(),plus(schema.len(),(geometry.original).raw_configuration().len())?)?;
                    let mut manifest_charge=(geometry.root).charge_external(0).map_err(|_|Error::Bounds)?;
                    resize(&(geometry.original),&mut manifest_charge,metadata,config_copy_visits((geometry.original).raw_configuration().len())?)?;
                    let mut bytes=Vec::new();
                    bytes.try_reserve_exact((geometry.original).raw_configuration().len()).map_err(|_|Error::Allocation)?;
                    if bytes.capacity()!=(geometry.original).raw_configuration().len() {return Err(Error::Bounds);}
                    bytes.extend_from_slice((geometry.original).raw_configuration());
                    let params=&(geometry.experiment).payload().value()["pipeline"]["components"]["linear"]["params"];
                    let activation=params["max_abs_activation"].as_u64().and_then(|n|u32::try_from(n).ok()).ok_or(Error::Binding)?;
                    let manifest=Manifest {schema:schema.into(),weights:WeightMode::Public,
                        execution:ExecutionPolicy {range_policy:RangePolicy::Checked,max_abs_activation:activation,..ExecutionPolicy::default()},
                        config:bytes,rows:rows,outputs:outputs,source:source,composition:composition,session:session,
                        tensors:BTreeMap::new(),norms:BTreeMap::new(),program:[0;32]};
                    let collection_charge=(geometry.root).charge_external(0).map_err(|_|Error::Bounds)?;
                    Ok(RawHeaderStage {manifest,manifest_charge,collection_charge})
                }
            "#;
            assert_eq!(item_tokens(&actual[0]),item_tokens(mode));
            assert_eq!(item_tokens(&actual[1]),item_tokens(raw));
            let energy=include_str!("source_geometry/energy_entry/header_entry.rs");
            let invocation=energy.split_once("header_payload_function! {").unwrap().1;
            let input=format!("{{{invocation}");let invocation=group(&input,'{','}').0;
            assert_eq!(item_tokens(&expanded_legacy_item(source,invocation)),item_tokens(stage));
        }
        #[test]
        fn t09_header_named_source_graph_and_callback_inventory_oracle() {
            let source=include_str!("source_entry_ingress.rs");
            let operational=source.split("mod stage_t_header_census {").next().unwrap();
            assert!(operational.contains("helpers(t09_resize, t09_config_copy_visits, header_allocation_t09, header_activation_t09);"));
            assert!(operational.contains("$budget.budget().admit_peak(peak).map_err(header_bounds_t09!())?"));
            for definition in [
                "fn t09_allocation(_: std::collections::TryReserveError) -> Error { Error::Allocation }",
                "fn t09_bounds<E>(_: E) -> Error { Error::Bounds }",
                "fn t09_activation(n: u64) -> Option<u32> { u32::try_from(n).ok() }",
                "macro_rules! header_allocation_t09 { () => { t09_allocation }; }",
                "macro_rules! header_activation_t09 { () => { t09_activation }; }",
                "macro_rules! header_bounds_t09 { () => { t09_bounds }; }",
            ] {assert!(operational.contains(definition),"{definition}");}
            let tail=source.split("\nconst HEADER_DIRECTORY_OPTION_BYTES:").nth(1).unwrap();
            assert_eq!(tail.matches("header_resize_item!(t09_resize, header_bounds_t09, t09_prepay_compiler_metadata);").count(),1);
            assert_eq!(tail.matches("header_visits_item!(t09_config_copy_visits, header_bounds_t09);").count(),1);
            assert_eq!(tail.matches("header_resize_item!(pub(in crate::replicated_decoder::program) resize, header_bounds_legacy, prepay_compiler_metadata);").count(),1);
            assert_eq!(tail.matches("header_visits_item!(config_copy_visits, header_bounds_legacy);").count(),1);
            assert_eq!(CALLABLE_SITES,[
                "HC02.t09_config_copy_visits.t09_bounds::<TryFromIntError>","HC03.T09P.t09_bounds::<N>",
                "HC04.t09_allocation","HC06.t09_activation","RS02.t09_bounds::<O>","RS04.t09_bounds::<N>",
                "RS05.t09_prepay_compiler_metadata.t09_bounds::<O>","RS06.t09_bounds::<N>",
                "RS.t09_prepay_primitive_work.t09_poison::<PoisonError<G>>",
                "NA.shared_allocation.reserve_update(bytes,limit).opaque.F",
                "NA.shared_allocation.reserve_bytes.resource_error::<usize>.item"]);
            let w=EXACT.sites[0].unwrap();
            let mapped=map_sites(w,expected_receiver(0),expected_argument(0),abi::<u64>(),abi::<TryFromIntError>(),expected_mapped(0));
            assert_eq!(mapped.iter().map(|s|(s.0,s.1)).collect::<Vec<_>>(),vec![
                ("callable.operand","B"),("map_err.adapter","C"),("map_err.match","H"),
                ("map_err.ok.forward","traffic"),("map_err.ok.Result","B"),("map_err.error.forward","traffic"),
                ("map_err.invoke","C"),("map_err.item.ignored.input","traffic"),("map_err.body.error","B"),
                ("map_err.item.return","traffic"),("map_err.error.Result","B"),("map_err.return","traffic")]);
            assert_eq!(mapped.iter().filter(|s|s.1=="C").count(),2); // adapter + callback, not a third direct call.
            assert_eq!(and_then_sites(EXACT.sites[3].unwrap()).iter().filter(|s|s.1=="C").count(),2);
            assert_eq!(RS[0].0,"RS00.t09_resize");
            assert_eq!(HC.iter().filter(|s|s.0=="HC02.t09_config_copy_visits").count(),1);
            let native=include_str!("../../../pllm-garble/src/shared_allocation.rs");
            let factory=native.split("fn reserve_update(bytes: usize, limit: usize)").nth(1).unwrap()
                .split("\n}\n").next().unwrap();
            assert_eq!(tokens(factory),tokens("-> impl FnMut(usize) -> Option<usize> { move |used| match used.checked_add(bytes) { Some(next) if next <= limit => Some(next), _ => None, }"));
            let mapper=native.split("fn resource_error<T>(_: T)").nth(1).unwrap().split("\n}\n").next().unwrap();
            assert_eq!(tokens(mapper),tokens("-> Error { Error::Resource"));
            // Unchanged source/type groups reused exactly once at these existing
            // owners, not imported as legacy tariff credit: bridge/accessors/
            // floor, payload/used/admit/native resize/reserve/proposal/release,
            // lookup wrappers, scalar conversion, policy/Manifest/endpoints.
            assert_eq!(PROPOSAL.iter().filter(|s|s.1=="C").count(),1);
            assert_eq!(proposal_sites(EXACT.sites[9].unwrap()).iter().map(|s|(s.0,s.1)).collect::<Vec<_>>(),vec![
                ("reserve_update.factory","C"),("reserve_update.parameter.bindings","traffic"),
                ("reserve_update.factory.return","traffic"),("fetch_update.call","C"),
                ("terminal.proposal.call","C"),("reserve_update.closure","B")]);
        }
        #[test]
        fn t09_header_arithmetic_oracle() {
            let a=Row{k:2,v:3,p:5,s:7};let b=Row{k:11,v:13,p:17,s:19};
            assert_eq!(sum(&[a,b]),Row{k:13,v:16,p:22,s:26});
            assert_eq!(repeat(3,a),Row{k:6,v:9,p:15,s:21});
            assert_eq!(work(a),10);
            // Composition-only checksum of implementation rows. Stronger,
            // source-independent inventory acceptance is the recensus test.
            fn literal(xs:&[Site])->[u128;4] {
                let mut r=[0;4];for s in xs {r[0]+=s.2[0] as u128;r[1]+=s.2[1] as u128;r[2]+=s.2[2] as u128;r[3]+=s.3 as u128;
                    for c in &s.4[..s.5] {r[0]+=1;r[1]+=if c.4 {1}else{0};r[2]+=2*c.2 as u128;r[3]+=c.2 as u128;}}
                r
            }
            let mut expected=[0u128;4];
            for &(..,table,n) in HEADER_ORIGINAL_IMPORTS {let v=literal(HEADER_ORIGINAL_TABLES[table]);for j in 0..4 {expected[j]+=n as u128*v[j];}}
            for &(..,table,n) in IMPORTS {let v=literal(TABLES[table]);for j in 0..4 {expected[j]+=n as u128*v[j];}}
            for k in [8u128,10,6,6,18] {for (n,xs) in [(1,LOOKUP_FIXED),(65536,LOOKUP_ENTRY),(65537,LOOKUP_NODE),(65536*k,LOOKUP_BYTE),(1,LOOKUP_ENDPOINT)] {
                let v=literal(xs);for j in 0..4 {expected[j]+=n*v[j];}}}
            let drops=literal(DEEP_ENDPOINTS);for j in 0..4 {expected[j]+=drops[j];}
            expected[0]+=2;expected[1]+=2;expected[2]+=2*16384+2*SCHEMA.len() as u128;
            let got=fixed_rows();assert_eq!([got.k as u128,got.v as u128,got.p as u128,got.s as u128],expected);
            assert_eq!(work(got) as u128,expected[0]+expected[1]+expected[2]);
            assert_eq!(5*NODES,327680);assert_eq!(5*(NODES+1),327685);assert_eq!(48*NODES,3145728);
            assert_eq!(extra_metadata_visits(0),1);assert_eq!(extra_metadata_visits(CMAX),16385);
            assert!(std::panic::catch_unwind(||extra_metadata_visits(CMAX+1)).is_err());
            assert!(std::panic::catch_unwind(||add(Row{k:u64::MAX,..ZERO},Row{k:1,..ZERO})).is_err());
            assert!(std::panic::catch_unwind(||repeat(2,Row{s:usize::MAX,..ZERO})).is_err());
            assert!(std::panic::catch_unwind(||work(Row{k:u64::MAX,v:1,..ZERO})).is_err());
            assert_eq!(fixed_u64(CMAX),16384);
            assert_eq!(fixed_u64(usize::MAX),u64::try_from(usize::MAX).unwrap());
            assert_eq!(MANIFEST_BACKING as u128,size_of::<Manifest>() as u128+SCHEMA.len() as u128+16384);
            assert_eq!(MANIFEST_PAYLOAD,MANIFEST_BACKING.max(HEADER_ORIGINAL_CAPACITY));
            assert_eq!(MANIFEST_CHILD,MANIFEST_PAYLOAD+size_of::<Q>());
            assert_eq!((COLLECTION_PAYLOAD,COLLECTION_CHILD,COPY_WINDOW),(0,size_of::<Q>(),16384));
        }
        #[test]
        fn t09_header_composition_partition_typed_oracle() {
            let peak_sites=["HC03.checked_add.CMAX","HC03.CMAX","HC03.eager.Bounds","HC03.ok_or",
                "HC03.peak.question","HC03.peak","HC03.cap.compare","HC03.cap.greater","HC03.cap.if",
                "HC03.cap.Bounds","HC03.cap.Err","HC03.cap.return","HC03.admit.question"];
            let actual=HC.iter().filter(|s|s.0.starts_with("HC03.")).map(|s|s.0).collect::<Vec<_>>();
            assert_eq!(actual,peak_sites);
            let mut expected=[[0u128;4];2];
            // Independent original owner's typed registrations, not production
            // descriptor rows or aggregate subtraction, supply both partitions.
            let original=oracle::original();
            for &(instance,g,n) in &original.imports {
                let group=usize::from(["HC03.owned.budget.used","HC03.owned.budget.peak"].contains(&instance));
                for e in original.groups[g].values() {
                    let r=e.total();
                    for lane in 0..4 {expected[group][lane]+=n as u128*r[lane];}
                }
            }
            let header=header_source_record();
            for &(instance,g,n) in &header.imports {
                for (&local,e) in &header.groups[g] {
                    let group=usize::from((g=="header" && peak_sites.contains(&local))
                        || ["HC03.used","HC03.admit","HC03.peak.ok_or"].contains(&instance));
                    let r=e.total();for lane in 0..4 {expected[group][lane]+=n as u128*r[lane];}
                }
            }
            for record in [lookup_source_record(),leaves_source_record()] {
                let r=record.total();for lane in 0..4 {expected[0][lane]+=r[lane];}
            }
            let callables=callable_source_record();
            for &(instance,g,n) in &callables.imports {
                let group=usize::from(instance=="precopy.bounds");
                for e in callables.groups[g].values() {
                    let r=e.total();for lane in 0..4 {expected[group][lane]+=n as u128*r[lane];}
                }
            }
            let source=COMPOSITION_SOURCE;
            for (r,e) in [source.t09,source.t09p].into_iter().zip(expected) {
                assert_eq!([r.0 as u128,r.1 as u128,r.2 as u128,r.3 as u128],e);
            }
            let got=EXACT_DEFAULT_STD;
            assert_eq!([got.k as u128,got.v as u128,got.p as u128,got.s as u128],
                std::array::from_fn::<_,4,_>(|lane|expected[0][lane]+expected[1][lane]));
            assert_eq!((source.schema_length,source.manifest_floor,source.config_max,source.manifest,source.charge),
                (SCHEMA.len(),MF,CMAX,size_of::<Manifest>(),size_of::<Q>()));
        }

        #[test]
        fn t09_header_composition_requires_every_actual_witness() {
            for i in 0..11 {
                let mut missing=Layouts {sites:EXACT.sites};missing.sites[i]=None;
                assert_eq!(evaluate(&missing),Err(CALLABLE_SITES[i]));
                let actual=composition_callable(i).unwrap();
                assert_eq!(actual,EXACT.sites[i].as_ref().unwrap());
                // Every numeric field is exercised independently, including
                // actual padded adapter/invocation and reference witnesses.
                for field in 0..17 {
                    if field>=15 && i!=9 {continue;}
                    let mut invalid=Layouts {sites:EXACT.sites};
                    let w=invalid.sites[i].as_mut().unwrap();
                    let slots=[&mut w.f,&mut w.shared_f,&mut w.mutable_f,&mut w.adapter,&mut w.invocation,
                        &mut w.arguments,&mut w.result,&mut w.receiver,&mut w.mapped_result,&mut w.captures,
                        &mut w.nominal_captures,&mut w.adapter_reference,&mut w.invocation_reference,
                        &mut w.argument_reference,&mut w.result_reference,&mut w.fetch_update,&mut w.proposal_receiver];
                    *slots.into_iter().nth(field).unwrap()=[1,0];
                    assert!(evaluate(&invalid).is_err(),"{i}/{field}");
                }
                let mut overflow=Layouts {sites:EXACT.sites};
                overflow.sites[i].as_mut().unwrap().f=[usize::MAX,1];
                assert!(std::panic::catch_unwind(||evaluate(&overflow)).is_err(),"{i}");
                let count=match i {3=>10,9=>6,_=>12};
                let generated=generated_callable_sites(i,*actual);
                for site in 0..count {assert_eq!(composition_callable_site(i,site),Some(generated.sites()[site]));}
                assert_eq!(composition_callable_site(i,count),None);
                assert_eq!(composition_callable_site(i,usize::MAX),None);
            }
            assert!(composition_callable(11).is_none());
            assert!(composition_callable(usize::MAX).is_none());
            assert_eq!(composition_callable_site(11,0),None);
        }

        #[test]
        fn t09_header_abi_and_exact_witness_oracle() {
            let nominal_manifest=size_of::<String>()+size_of::<WeightMode>()+size_of::<ExecutionPolicy>()
                +size_of::<Vec<u8>>()+2*size_of::<usize>()+4*size_of::<Id>()+size_of::<TensorMap>()+size_of::<SourceNorms>();
            assert!(size_of::<Manifest>()>=nominal_manifest);
            assert!(size_of::<Fields>()>=nominal_manifest);
            assert!(size_of::<H>()>=size_of::<Manifest>()+2*size_of::<Q>());
            let policy=size_of::<RangePolicy>()+size_of::<u32>()+size_of::<LookupPolicy>()+size_of::<SelectionPolicy>()+size_of::<PeerTransport>();
            assert!(size_of::<ExecutionPolicy>()>=policy);
            for a in [abi::<H>(),abi::<Option<H>>(),abi::<Result<H,D>>(),abi::<Manifest>(),abi::<Fields>(),
                abi::<ExecutionPolicy>(),abi::<Vec<u8>>(),abi::<String>(),abi::<TensorMap>(),abi::<SourceNorms>(),
                abi::<Result<Infallible,D>>(),abi::<ControlFlow<Result<Infallible,D>,H>>(),
                abi::<Result<Infallible,O>>(),abi::<Result<Infallible,N>>(),abi::<TryReserveError>(),abi::<TryFromIntError>()] {assert!(valid_abi(a));}
            assert_eq!(evaluate(&UNRESOLVED),Err(CALLABLE_SITES[0]));
            assert_eq!(evaluate(&EXACT),Ok(EXACT_DEFAULT_STD));
            assert_eq!(expected_result(3),abi::<Option<u32>>());
            assert_eq!(expected_result(9),abi::<Option<usize>>());
            assert_ne!(CALLABLE_SITES[9],CALLABLE_SITES[10]);
        }
        #[test]
        fn t09_header_parameter_algebra_not_callable_witness() {
            // Deliberately artificial, distinct widths. Never evaluate a whole
            // header with these or label them original callable evidence.
            let a=[24,8];let r=[12,4];let p=size_of::<&mut ()>() as u128;
            let got=dynamic_c(a,r,true);
            assert_eq!(got.k as u128,1+4);
            assert_eq!(got.v as u128,1+2);
            assert_eq!(got.p as u128,2*(24+12)+8*p);
            assert_eq!(got.s as u128,2*(24+12)+4*p);
            let b=dynamic_b([3,1],false);
            assert_eq!([b.k as u128,b.v as u128,b.p as u128,b.s as u128],[2,1,6+4*p,6+2*p]);
            assert_eq!(repeat(7,got),sum(&[got,got,got,got,got,got,got]));
            // Synthetic metadata exercises row/identity plumbing only. No F is
            // created, no frozen closure is copied, no whole quote is closed.
            let reference=abi::<&mut ()>();
            let w=Callable {f:[3,1],shared_f:abi::<&()>(),mutable_f:reference,
                adapter:[24,8],invocation:[16,8],arguments:abi::<(u64,)>(),result:abi::<Option<u32>>(),
                receiver:abi::<Option<u64>>(),mapped_result:abi::<Option<u32>>(),
                captures:abi::<()>(),nominal_captures:abi::<()>(),adapter_reference:reference,
                invocation_reference:reference,argument_reference:reference,result_reference:reference,
                fetch_update:[32,8],proposal_receiver:[16,8]};
            let and_then=and_then_sites(w);
            let expected=[("callable.operand","B"),("and_then.adapter","C"),("and_then.match","H"),
                ("and_then.Some.n","B"),("and_then.forward.n","traffic"),("and_then.None","B"),
                ("and_then.invoke","C"),("and_then.item.parameter.n","traffic"),
                ("and_then.item.return","traffic"),("and_then.return","traffic")];
            for (s,expected) in and_then.iter().zip(expected) {assert_eq!((s.0,s.1),expected);}
            assert_eq!(and_then[1].4[0].0,24);assert_eq!(and_then[6].4[0].0,16);
            assert_eq!(and_then[0].4[0].2,reference[0]);
            assert_eq!(descriptor(&[dc("synthetic",a,r,true)]),got);
            let mut identities=std::collections::BTreeSet::new();
            for (i,xs) in [(3,&and_then[..]),(9,&proposal_sites(w)[..]),
                (0,&map_sites(w,abi::<Result<u64,TryFromIntError>>(),abi::<(TryFromIntError,)>(),abi::<u64>(),abi::<TryFromIntError>(),abi::<Result<u64,D>>())[..])] {
                for &s in xs {let meta=callable_site_index(i,s);assert!(identities.insert((meta.instance,meta.local)));assert_ne!(meta.paths,0);}
            }
        }
        #[test]
        fn t09_header_same_item_whole_layout_noninvoking_oracle() {
            fn check<R,A,B,M,F:FnOnce(A)->B>(_:&F,w:Callable) {
                let measured=[abi::<F>(),abi::<&F>(),abi::<&mut F>(),abi::<R>(),
                    abi::<(R,F)>(),abi::<(F,(A,))>(),abi::<(A,)>(),abi::<B>(),abi::<M>(),
                    abi::<&mut (R,F)>(),abi::<&mut (F,(A,))>(),abi::<&mut (A,)>(),abi::<&mut B>(),abi::<()>()];
                assert_eq!(measured,[w.f,w.shared_f,w.mutable_f,w.receiver,w.adapter,w.invocation,
                    w.arguments,w.result,w.mapped_result,w.adapter_reference,w.invocation_reference,
                    w.argument_reference,w.result_reference,w.nominal_captures]);
                assert_eq!(w.captures,abi::<()>());
            }
            let at=|i:usize|EXACT.sites[i].unwrap();
            check::<Result<u64,TryFromIntError>,TryFromIntError,D,Result<u64,D>,_>(&t09_bounds::<TryFromIntError>,at(0));
            check::<Result<(),N>,N,D,Result<(),D>,_>(&t09_bounds::<N>,at(1));
            check::<Result<(),TryReserveError>,TryReserveError,D,Result<(),D>,_>(&t09_allocation,at(2));
            check::<Option<u64>,u64,Option<u32>,Option<u32>,_>(&t09_activation,at(3));
            check::<Result<usize,O>,O,D,Result<usize,D>,_>(&t09_bounds::<O>,at(4));
            check::<Result<(),N>,N,D,Result<(),D>,_>(&t09_bounds::<N>,at(5));
            check::<Result<(),O>,O,D,Result<(),D>,_>(&t09_bounds::<O>,at(6));
            check::<Result<(),N>,N,D,Result<(),D>,_>(&t09_bounds::<N>,at(7));
            assert_eq!(at(8),original_poison()); // private owner independently tests every field.
            let proposal=at(9);let native=NATIVE.proposal;
            assert_eq!([proposal.f,proposal.shared_f,proposal.mutable_f,proposal.receiver,proposal.adapter,
                proposal.invocation,proposal.arguments,proposal.result,proposal.mapped_result,proposal.nominal_captures,
                proposal.adapter_reference,proposal.fetch_update,proposal.proposal_receiver],
                [native_abi(native.callable),native_abi(native.shared_reference),native_abi(native.mutable_reference),
                    native_abi(native.receiver),native_abi(native.adapter_operands),native_abi(native.owned_call),
                    native_abi(native.arguments),native_abi(native.output),native_abi(native.fetch_update_result),
                    native_abi(native.nominal_captures),native_abi(native.mutable_adapter_reference),
                    native_abi(native.fetch_update_operands),native_abi(native.mutable_call)]);
            assert_eq!(native_abi(native.factory.arguments),abi::<(usize,usize)>());
            assert_eq!(native_abi(native.factory.output),proposal.f);
            let mapper=at(10);let native=NATIVE.failure_mapper;
            assert_eq!([mapper.f,mapper.shared_f,mapper.mutable_f,mapper.receiver,mapper.adapter,
                mapper.invocation,mapper.arguments,mapper.result,mapper.mapped_result,mapper.adapter_reference,mapper.nominal_captures],
                [native_abi(native.callable),native_abi(native.shared_reference),native_abi(native.mutable_reference),
                    native_abi(native.receiver),native_abi(native.adapter_operands),native_abi(native.owned_call),
                    native_abi(native.arguments),native_abi(native.output),native_abi(native.mapped_output),
                    native_abi(native.mutable_adapter_reference),native_abi(native.nominal_captures)]);
            // Over-aligned ordinary type catches padded-tuple collectors; never
            // substituted for an operational callable or whole descriptor.
            #[repr(align(64))] struct Aligned(u8);
            assert_eq!(abi::<(u8,Aligned)>(),[128,64]);
            assert!(abi::<(u8,Aligned)>()[0]>size_of::<u8>()+size_of::<Aligned>());
        }
        #[test]
        fn t09_header_single_episode_residence_typed_oracle() {
            let typed=lookup_source_groups();
            for (name,actual) in [("lookup.fixed",LOOKUP_FIXED),("lookup.entry",LOOKUP_ENTRY),
                ("lookup.node",LOOKUP_NODE),("lookup.byte",LOOKUP_BYTE),("lookup.endpoint",LOOKUP_ENDPOINT)] {
                typed.assert_group(name,actual);
            }
            // Independent typed controls + every Z, not descriptor().s or the
            // proposed generator. Full E and all k U coexist within an episode.
            let s=|g:&str| typed.groups[g].values().try_fold(0u128,|sum,e|
                sum.checked_add(e.total()[3])).unwrap();
            let [f,e,j,u,end]=["lookup.fixed","lookup.entry","lookup.node","lookup.byte","lookup.endpoint"].map(s);
            let pinned=original_source::IMPORTED_EXPERIMENT_OBJECT_BOUND;
            assert_eq!(pinned.members(),6553);
            let candidate=experiment_header_episode_stock(pinned);
            for n in (0..=512).chain([1024,4096,6553,65536,1_000_000]) {
                let mut total=0u128;
                for (i,k) in [8u128,10,6,6,18].into_iter().enumerate() {
                    let expected=f+(n as u128+1)*j+e+k*u+end;
                    let exact=usize::try_from(expected).unwrap();
                    for cap in [0,exact-1,exact,exact+1,usize::MAX] {
                        let want=if expected>cap as u128 {Err(json::Error::Capacity)}else{Ok(exact)};
                        assert_eq!(lookup_episode_stock(n,i,cap),want,"n={n} key={i} cap={cap}");
                    }
                    total+=expected;
                }
                assert_eq!(all_lookup_episode_stock(n) as u128,total);
                if n==6553 {
                    let independent=bounded_producer_header_oracle(n as u128);
                    let nonlookup=independent.occurrences.iter().filter(|o|o.row=="T09"&&o.owner!="lookup")
                        .map(|o|o.kvps[3]*o.multiplicity as u128).sum::<u128>();
                    let peak=independent.rows.iter().find(|r|r.id=="T09P").unwrap().kvps[3];
                    assert_eq!([candidate.t09_nonlookup,candidate.lookup,candidate.t09p].map(|s|s as u128),
                        [nonlookup,total,peak]);
                }
                if n==0 {
                    // Empty search still conservatively retains E plus k U.
                    assert_eq!(total,5*(f+j+e+end)+48*u);
                }
            }
            // Includes N+1 overflow, node-product overflow, and five-key fold
            // overflow even when each per-key stock remains representable.
            assert_eq!(lookup_episode_stock(usize::MAX,0,usize::MAX),Err(json::Error::Overflow));
            assert_eq!(lookup_episode_stock(usize::MAX/2,0,usize::MAX),Err(json::Error::Overflow));
            let fold_only=usize::MAX/usize::try_from(j).unwrap()/2;
            assert!(lookup_episode_stock(fold_only,0,usize::MAX).is_ok());
            assert!(std::panic::catch_unwind(||all_lookup_episode_stock(fold_only)).is_err());

            // Zero-S borrowed endpoint must remain explicit despite numeric
            // invisibility. Pin typed operand roles and nominal-bound routing.
            let source=include_str!("source_entry_ingress.rs");
            let fold=source.split_once(concat!("const fn ","lookup_episode_stock(")).unwrap().1;
            let (fold,_)=group(&fold[fold.find('{').unwrap()..],'{','}');
            assert_eq!(item_tokens(fold),item_tokens(r#"
                json::borrowed_lookup_episode_residence(n,LENGTHS[i],json::BorrowedLookupEpisodeCells {
                    fixed:descriptor(LOOKUP_FIXED).s,
                    entry:descriptor(LOOKUP_ENTRY).s,
                    node:descriptor(LOOKUP_NODE).s,
                    byte:descriptor(LOOKUP_BYTE).s,
                    endpoint:descriptor(LOOKUP_ENDPOINT).s,
                },limit)
            "#));
            let wrapper=source.split_once(concat!("const fn ","experiment_header_episode_stock(")).unwrap().1;
            let (wrapper,_)=group(&wrapper[wrapper.find('{').unwrap()..],'{','}');
            assert_eq!(item_tokens(wrapper),item_tokens(r#"
                ExperimentHeaderStock {t09_nonlookup:NONLOOKUP_GROUPS[0].s,
                    lookup:all_lookup_episode_stock(bound.members()),t09p:NONLOOKUP_GROUPS[1].s}
            "#));
        }
        #[test]
        fn t09_header_experiment_lookup_stock_oracle() {
            let experiment=original_source::IMPORTED_EXPERIMENT_OBJECT_BOUND;
            let n=u128::try_from((32*1024u32-1)/5).unwrap();
            assert_eq!(experiment.members() as u128,n);
            assert_eq!(KEYS,["pipeline","components","linear","params","max_abs_activation"]);
            let source=include_str!("source_entry_ingress.rs");
            let body=source.split("macro_rules! header_payload_function {").nth(1).unwrap()
                .split("@pre_reserved($budget:ident)").next().unwrap();
            assert!(tokens(body).contains(&tokens(r#"
                $bytes.extend_from_slice($original.raw_configuration());
                let $params=&$experiment.payload().value()["pipeline"]["components"]["linear"]["params"];
                let $activation=$params["max_abs_activation"].as_u64().and_then($activation_mapper!()).ok_or(Error::Binding)?;
            "#)));
            let typed=lookup_source_groups();
            for (name,actual) in [("lookup.fixed",LOOKUP_FIXED),("lookup.entry",LOOKUP_ENTRY),("lookup.node",LOOKUP_NODE),
                ("lookup.byte",LOOKUP_BYTE),("lookup.endpoint",LOOKUP_ENDPOINT)] {typed.assert_group(name,actual);}
            // Pin the active fold, not just its numeric result: the borrowed
            // endpoint has zero stock, so the u128 oracle cannot detect its omission.
            let fold=source.split_once(concat!("const fn ","lookup_stock(")).unwrap().1;
            let (fold,_)=group(&fold[fold.find('{').unwrap()..],'{','}');
            let expected_fold=item_tokens(r#"
                fixed_sum(&[descriptor(LOOKUP_FIXED).s,
                    fixed_mul(n,descriptor(LOOKUP_ENTRY).s),
                    fixed_mul(fixed_add(n,1),descriptor(LOOKUP_NODE).s),
                    fixed_mul(fixed_mul(n,LENGTHS[i]),descriptor(LOOKUP_BYTE).s),
                    descriptor(LOOKUP_ENDPOINT).s])
            "#);
            assert_eq!(item_tokens(fold),expected_fold);
            let omitted=fold.replacen("descriptor(LOOKUP_ENDPOINT).s","",1);
            assert_ne!(item_tokens(&omitted),expected_fold);
            let stock=experiment_header_stock(experiment);
            for bound in [0,1,n,65536] {
                let expected=bounded_producer_header_oracle(bound);
                let mut lookup=0u128;
                for (i,key) in ["pipeline","components","linear","params","max_abs_activation"].into_iter().enumerate() {
                    let per_key=expected.occurrences.iter().filter(|o|o.owner=="lookup"&&o.instance.split('.').next()==Some(key))
                        .try_fold(0u128,|s,o|s.checked_add(o.kvps[3].checked_mul(o.multiplicity as u128).unwrap())).unwrap();
                    assert_eq!(lookup_stock(usize::try_from(bound).unwrap(),i),usize::try_from(per_key).unwrap(),"{key}");
                    lookup=lookup.checked_add(per_key).unwrap();
                }
                assert_eq!(all_lookup_stock(usize::try_from(bound).unwrap()),usize::try_from(lookup).unwrap());
                if bound==n {
                    let nonlookup=expected.occurrences.iter().filter(|o|o.row=="T09"&&o.owner!="lookup")
                        .try_fold(0u128,|s,o|s.checked_add(o.kvps[3].checked_mul(o.multiplicity as u128).unwrap())).unwrap();
                    let peak=expected.rows.iter().find(|r|r.id=="T09P").unwrap();
                    assert_eq!([stock.t09_nonlookup,stock.lookup,stock.t09p],
                        [nonlookup,lookup,peak.kvps[3]].map(|s|usize::try_from(s).unwrap()));
                    assert_eq!(peak.kvps,[COMPOSITION_SOURCE.t09p.0 as u128,COMPOSITION_SOURCE.t09p.1 as u128,
                        COMPOSITION_SOURCE.t09p.2 as u128,COMPOSITION_SOURCE.t09p.3 as u128]);
                }
                if bound==65536 {assert_eq!(expected.rows,producer_header_oracle().rows);}
            }
            // Node +1 and a weighted product must reject overflow, not yield
            // a deceptively smaller quote (including on non-pinned layouts).
            for bad in [usize::MAX,usize::MAX/8+1] {
                assert!(std::panic::catch_unwind(||lookup_stock(bad,0)).is_err());
            }
        }
        #[test]
        fn t09_header_exact_recensus_and_frontier_oracle() {
            // All expected inventory and u128 costs originate in the separate
            // typed source recorder. Production rows/generators occur ONLY on
            // the actual side of comparisons, never as expected inputs.
            let header=header_source_record();
            header.assert_tables(&["header","raw.len","plus","resize","payload","used","admit","native.resize",
                "reserve","proposal.body","release","charge.drop","ok.usize.D","ok.u32.D","ok.usize.N"],TABLES,IMPORTS);
            let lookups=lookup_source_record();
            assert_eq!(LOOKUP_TEMPLATES.len(),5);
            for (name,actual) in [("lookup.fixed",LOOKUP_FIXED),("lookup.entry",LOOKUP_ENTRY),("lookup.node",LOOKUP_NODE),
                ("lookup.byte",LOOKUP_BYTE),("lookup.endpoint",LOOKUP_ENDPOINT)] {lookups.assert_group(name,actual);}
            assert_eq!(KEYS,["pipeline","components","linear","params","max_abs_activation"]);
            assert_eq!(LENGTHS,[8,10,6,6,18]);assert_eq!(NODES,65536);assert_eq!(CMAX,16384);
            let lookup_names=["pipeline","components","linear","params","max_abs_activation"];
            let mut actual_lookup_imports=Vec::new();
            for (i,key) in KEYS.iter().enumerate() {
                for (name,_,n) in [("F",LOOKUP_FIXED,1),("E",LOOKUP_ENTRY,NODES),("J",LOOKUP_NODE,NODES+1),
                    ("U",LOOKUP_BYTE,NODES*LENGTHS[i]),("end",LOOKUP_ENDPOINT,1)] {
                    let group=match name {"F"=>"lookup.fixed","E"=>"lookup.entry","J"=>"lookup.node","U"=>"lookup.byte",_=>"lookup.endpoint"};
                    actual_lookup_imports.push((format!("{key}.{name}"),group,n));
                }
                let mut per_key=[0u128;4];
                for &(instance,g,n) in &lookups.imports {if instance.split('.').next()==Some(lookup_names[i]) {
                    for e in lookups.groups[g].values() {let row=e.total();for j in 0..4 {per_key[j]+=n as u128*row[j];}}
                }}
                let actual=lookup(i);assert_eq!([actual.k as u128,actual.v as u128,actual.p as u128,actual.s as u128],per_key);
            }
            actual_lookup_imports.sort();let mut expected_lookup_imports=lookups.imports.iter().map(|&(i,g,n)|(i.to_string(),g,n)).collect::<Vec<_>>();
            expected_lookup_imports.sort();assert_eq!(actual_lookup_imports,expected_lookup_imports);
            let leaves=leaves_source_record();leaves.assert_group("allocations",ALLOCATIONS);leaves.assert_group("deep.endpoints",DEEP_ENDPOINTS);
            let mut expected=oracle::checked_original();
            for n in [header.total(),lookups.total(),leaves.total()] {for j in 0..4 {expected[j]+=n[j];}}
            let fixed=fixed_rows();assert_eq!([fixed.k as u128,fixed.v as u128,fixed.p as u128,fixed.s as u128],expected);
            let callables=callable_source_record();
            let names=["visits.bounds","precopy.bounds","allocation","activation","floor.bounds","resize.bounds",
                "prepay.bounds","admit.bounds","poison","proposal","resource.mapper"];
            assert_eq!(callables.groups.len(),11);assert_eq!(CALLABLE_SITES.len(),11);
            let mut expected_callable_imports=names.iter().map(|&n|(n,n,1usize)).collect::<Vec<_>>();expected_callable_imports.sort();
            let mut registered_callable_imports=callables.imports.clone();registered_callable_imports.sort();
            assert_eq!(registered_callable_imports,expected_callable_imports);
            for i in 0..11 {
                let w=EXACT.sites[i].unwrap();
                let xs=generated_callable_sites(i,w).sites().to_vec();
                callables.assert_group(names[i],&xs);
                let mut independent=[0u128;4];for e in callables.groups[names[i]].values() {
                    let n=e.total();for j in 0..4 {independent[j]+=n[j];}
                }
                let actual=callable_rows(i,w);
                assert_eq!([actual.k as u128,actual.v as u128,actual.p as u128,actual.s as u128],independent,"{}",names[i]);
                let mut ids=std::collections::BTreeSet::new();
                for s in xs {
                    assert!(!s.0.contains("filter"));assert!(!s.0.contains("closure.body"));
                    let meta=callable_site_index(i,s);assert!(ids.insert((meta.instance,meta.local)));
                    assert_ne!(meta.paths,0);
                    for role in 0..s.5 {assert!(s.4[role].1.is_power_of_two());assert!(s.4[role].3.is_power_of_two());}
                }
            }
            let n=callables.total();for j in 0..4 {expected[j]+=n[j];}
            let got=EXACT_DEFAULT_STD;
            assert_eq!([got.k as u128,got.v as u128,got.p as u128,got.s as u128],expected);
            assert_eq!(work(got) as u128,expected[0]+expected[1]+expected[2]);
            assert_eq!(EXACT_CONTROL_WORK as u128,expected[0]+expected[1]+expected[2]);
            assert_eq!(EXACT_CONTROL_RESIDENCE as u128,expected[3]);
            assert_eq!(FRONTIERS[21],"prepay.checked_add.overflow");assert_eq!(FRONTIERS[45],"prepay.limit.greater");
            let prepay=HEADER_ORIGINAL_TABLES[12];
            for (id,path) in [("accumulate.overflow.Work",21),("accumulate.overflow.Err",21),
                ("accumulate.overflow.return",21),("accumulate.limit.Work",45),
                ("accumulate.limit.Err",45),("accumulate.limit.return",45)] {
                let s=*prepay.iter().find(|s|s.0==id).unwrap();
                assert_eq!(index("RS.prepay",s).paths,1<<path);
                for role in 0..s.5 {assert_eq!(cell_paths("RS.prepay",s,role,0),1<<path);}
            }
            assert!(!Q_PATHS.iter().any(|x|x.0=="RS.prepay"&&x.1=="used.question"));
            for id in ["accumulate.Some.transfer","accumulate.next","accumulate.limit.guard.loan",
                "accumulate.limit.Deref","accumulate.limit.read","accumulate.greater"] {
                let s=*prepay.iter().find(|s|s.0==id).unwrap();let paths=index("RS.prepay",s).paths;
                assert_eq!(paths&(1<<21),0);assert_ne!(paths&(1<<45),0);assert_ne!(paths&SUCCESS,0);
            }
            assert_eq!(GUARD_CUSTODY[0].1,1<<19);
            assert_ne!(GUARD_CUSTODY[1].1&(1<<21),0);assert_ne!(GUARD_CUSTODY[1].1&(1<<45),0);
            assert_eq!(FRONTIERS.len(),47);assert_eq!(FAILURE_INDEX.len(),46);
        }
        #[test]
        fn t09_header_endpoint_delegation_oracle() {
            let mut ids=std::collections::BTreeSet::new();
            for &(instance,table,n) in IMPORTS {for iteration in 0..n {for s in TABLES[table] {assert!(ids.insert((instance,iteration,s.0)));}}}
            for &(instance,table,n) in HEADER_ORIGINAL_IMPORTS {for &s in HEADER_ORIGINAL_TABLES[table] {
                let meta=index(instance,s);assert_ne!(meta.paths,0);assert_ne!(meta.owner,"");assert_ne!(meta.delegation,"");
                for iteration in 0..n {for role in 0..s.5 {assert_ne!(cell_paths(instance,s,role,iteration),0);}}
            }}
            for &(instance,table,n) in IMPORTS {for &s in TABLES[table] {for iteration in 0..n {for role in 0..s.5 {assert_ne!(cell_paths(instance,s,role,iteration),0);}}}}
            let mut lookup_ids=std::collections::BTreeSet::new();
            for key in 0..5 {for &(family,xs) in LOOKUP_TEMPLATES {for &s in xs {
                let meta=lookup_site_index(key,s);assert!(lookup_ids.insert((meta.instance,family,meta.local)));
                assert_ne!(meta.paths&SUCCESS,0);
                assert!(s.1!="Q");
            }}}
            let mut frontier_names=std::collections::BTreeSet::new();
            for &(name,path,_) in FAILURE_INDEX {assert!(frontier_names.insert(name));assert!(path<FRONTIERS.len());}
            assert_eq!(FAILURE_INDEX.len(),46);
            assert_eq!(GUARD_CUSTODY[0].1&GUARD_CUSTODY[1].1,0);
            for path in (0..29).chain(33..47) {let mask=1u64<<path;
                for q in &CUSTODY[..2] {assert_ne!(q.1&mask,0);assert_ne!(q.3&mask,0);assert_eq!(q.2&mask,0);}
                if (26..29).contains(&path)||path==46 {assert_ne!(CUSTODY[2].3&mask,0);}else{assert_eq!(CUSTODY[2].1&mask,0);}
            }
            assert_eq!(REFUSAL_ORDER,["config.Vec.if.acquired","collection.Q","manifest.Q"]);
            assert_eq!(&SUCCESS_ORDER[12..],["manifest.Q","collection.Q"]);
            let source=include_str!("source.rs");let fields=source.split("pub struct Manifest {").nth(1).unwrap().split("impl Manifest").next().unwrap();
            let mut rest=fields;for n in ["pub schema:","pub weights:","pub execution:","pub config:","pub rows:","pub outputs:","pub source:","pub composition:","pub session:","pub tensors:","pub norms:","pub program:"] {rest=&rest[rest.find(n).unwrap()+n.len()..];}
            for q in &CUSTODY[..2] {assert_ne!(q.2&SUCCESS,0);assert_ne!(q.3&SUCCESS,0);}
            assert!(!DEEP_ENDPOINTS.iter().any(|s|s.0.contains("source")||s.0.contains("experiment")||s.0.contains("cover")));
            assert_eq!(ALIASES.iter().filter(|x|x.0.starts_with("T13")).count(),3);
            assert_eq!((0..ALIASES.len()).fold(ZERO,|r,i|add(r,alias_row(i))),ZERO);
        }
        #[test]
        fn t09_header_frozen_boundary_oracle() {
            let source=include_str!("source_entry_ingress.rs");
            let before=source.split("mod stage_t_header_census {").next().unwrap();
            let after=source.split("\nconst HEADER_DIRECTORY_OPTION_BYTES: usize =").nth(1).unwrap();
            assert!(!before.contains("evaluate(&"));assert!(!after.contains("stage_t_header_census::"));
            assert_eq!(CMAX,16384);for i in 0..5 {assert_eq!(KEYS[i].len(),LENGTHS[i]);}
            // Parent metadata-only cargo tree --locked --offline (Rust 1.85.1):
            // serde_json 1.0.151 default,std. Future feature-unified builds must
            // reconfirm this exact dependency unit; preserve_order/indexmap or
            // arbitrary_precision invalidates this specialization.
            let original=include_str!("../original_source.rs");
            let limits=original.split("pub(crate) fn bootstrap_json_limits()").nth(1).unwrap().split("\n}").next().unwrap();
            assert!(limits.contains("max_nodes: 65536,"));
            assert!(limits.contains("max_source_bytes: BOOTSTRAP_CONFIG_BYTES,"));
            fn tokens(s:&str)->String {s.chars().filter(|c|!c.is_whitespace()).collect()}
            let visits=source.rsplit("fn $name(bytes: usize)").next().unwrap().split("\n    }\n").next().unwrap()
                .replace("$bounds!()", "|_| Error::Bounds");
            assert_eq!(tokens(&visits),tokens(" -> Result<u64, Error> { u64::try_from(bytes.checked_add(1).ok_or(Error::Bounds)?).map_err(|_| Error::Bounds)"));
            let plus=source.split("\nfn plus(a: usize, b: usize)").nth(1).unwrap().split("\n}\n").next().unwrap();
            assert_eq!(tokens(plus),tokens(" -> Result<usize, Error> { a.checked_add(b).ok_or(Error::Bounds)"));
            let constructor=before.split("header_payload_function! {\n    @pre_reserved(budget)").nth(1).unwrap();
            assert!(constructor.contains("before {}"));
            assert!(constructor.contains("Ok(RawHeaderStage {manifest,manifest_charge,collection_charge})"));
            assert!(!constructor.contains("charge_external"));
            let fields=before.split("pub(crate) struct RawHeaderStage").nth(1).unwrap().split("\n}").next().unwrap();
            assert_eq!(tokens(fields),tokens("{ manifest: Manifest, manifest_charge: OwnedExternalCharge, collection_charge: OwnedExternalCharge,"));
            fn resize_item(source:&str)->String {
                let tail=source.split_once("$vis fn $name(\n    original:").unwrap().1;
                let (signature,_)=tail.split_once('{').unwrap();
                let body=group(&tail[signature.len()..],'{','}').0;
                format!("\n    original:{signature}{{{body}")
            }
            // The nested guard's closing delimiter must not end extraction;
            // compare the complete body and exclude the following item.
            let nested="$vis fn $name(\n    original: Plan) {\n    if guard {\n        reject();\n    }\n    finish();\n    }\n    following();";
            let nested_expected="original: Plan) { if guard { reject(); } finish();";
            assert_eq!(tokens(&resize_item(nested)),tokens(nested_expected));
            assert_ne!(tokens(&resize_item(&nested.replace("finish();","changed();"))),tokens(nested_expected));
            let resize=resize_item(source).replace("$prepay", "prepay_compiler_metadata")
                .replace("$bounds!()", "|_| Error::Bounds");
            let expected=r#"
                original: &OriginalSourcePlan, guard: &mut OwnedExternalCharge,
                bytes: usize, visits: u64,
            ) -> Result<(), Error> {
                if !guard.is_for(original.budget()) { return Err(Error::Binding); }
                let target = guard.payload_bytes().max(bytes)
                    .max(OriginalSourcePlan::compiler_metadata_control_bytes().map_err(|_| Error::Bounds)?);
                let total = plus(original.budget().used_bytes().checked_sub(guard.payload_bytes()).ok_or(Error::Binding)?, target,)?;
                if total > MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
                guard.resize_payload(target).map_err(|_| Error::Bounds)?;
                original.prepay_compiler_metadata(guard, visits).map_err(|_| Error::Bounds)?;
                original.budget().admit_peak(total).map_err(|_| Error::Bounds)
            "#;
            assert_eq!(tokens(&resize),tokens(expected));
            let policy=include_str!("policy.rs");
            let default=policy.split("impl Default for ExecutionPolicy").nth(1).unwrap().split("impl ExecutionPolicy").next().unwrap();
            assert_eq!(tokens(default),tokens(r#"{ fn default() -> Self { Self {
                range_policy: RangePolicy::Static, max_abs_activation: DEFAULT_MAX_ABS_ACTIVATION,
                lookup: LookupPolicy::PerToken, selection: SelectionPolicy::Expanded, peer_transport: PeerTransport::Http,
            } } }"#));
            // Existing three legacy expansion/source-review tests remain external
            // dependencies. These inactive tests neither replace nor weaken them.
        }
    }
}
const HEADER_DIRECTORY_OPTION_BYTES: usize = size_of::<Option<Arc<snapshot_directory::OwnedSnapshotDirectory>>>();
#[cfg(test)]
const HEADER_PROBE_OPTION_BYTES: usize = size_of::<Option<handoff_tests::DropProbe>>();
#[cfg(not(test))]
const HEADER_PROBE_OPTION_BYTES: usize = 0;

// Checked finite polynomials, evaluated only at const time. S is distinct
// logical storage; P is repeated typed traffic, never an inferred multiple S.
const fn header_terms<const N: usize>(terms: [(usize, usize); N]) -> usize {
    let mut sum = 0usize;
    let mut i = 0;
    while i < N {
        let term = match terms[i].0.checked_mul(terms[i].1) {
            Some(n) => n,
            None => panic!("header quote product overflow"),
        };
        sum = match sum.checked_add(term) {
            Some(n) => n,
            None => panic!("header quote sum overflow"),
        };
        i += 1;
    }
    sum
}

mod header_stage_quote {
    use super::*;
    use pllm_garble::shared_allocation::Error as NativeError;
    use std::{collections::TryReserveError, convert::Infallible, num::TryFromIntError, ops::ControlFlow};
    const U: usize = size_of::<usize>();
    const V: usize = size_of::<u64>();
    const W: usize = size_of::<u32>();
    const B: usize = size_of::<bool>();
    const D: usize = size_of::<[u8; 32]>();
    const E: usize = size_of::<Error>();
    const Q: usize = size_of::<OwnedExternalCharge>();
    const M: usize = size_of::<Manifest>();
    const G: usize = size_of::<RawHeaderStage>();
    const Z: usize = size_of::<Result<RawHeaderStage, Error>>();
    const X: usize = size_of::<Result<Infallible, Error>>();
    const N: usize = size_of::<NativeError>();
    const A: usize = size_of::<TryReserveError>();
    const J: usize = size_of::<TryFromIntError>();
    const RN: usize = size_of::<Result<OwnedExternalCharge, NativeError>>();
    const RA: usize = size_of::<Result<(), TryReserveError>>();
    const RJ: usize = size_of::<Result<u32, TryFromIntError>>();
    const RU: usize = size_of::<Result<usize, Error>>();
    const RQ: usize = size_of::<Result<OwnedExternalCharge, Error>>();
    const RV: usize = size_of::<Result<u64, Error>>();
    const R0: usize = size_of::<Result<(), Error>>();
    const RW: usize = size_of::<Result<u32, Error>>();
    const O64: usize = size_of::<Option<u64>>();
    const O32: usize = size_of::<Option<u32>>();
    const H: usize = size_of::<&str>();
    const I: usize = size_of::<&[u8]>();
    const JSON: usize = size_of::<&serde_json::Value>();
    const O: usize = size_of::<&OriginalSourcePlan>();
    const C: usize = size_of::<&source_geometry::GeometryOwner>();
    const R: usize = size_of::<&OwnedBudget>();
    const T: usize = size_of::<&mut OwnedExternalCharge>();
    const F: usize = size_of::<&mut Vec<u8>>();
    const K: usize = size_of::<&Vec<u8>>();
    const AI: usize = size_of::<&OwnedCharged<json::ImportedValue>>();
    const IMPORTED: usize = size_of::<&json::ImportedValue>();
    const VEC: usize = size_of::<Vec<u8>>();
    const STR: usize = size_of::<String>();
    const POLICY: usize = size_of::<ExecutionPolicy>();
    const WT: usize = size_of::<WeightMode>();
    const RP: usize = size_of::<RangePolicy>();
    const LP: usize = size_of::<LookupPolicy>();
    const SP: usize = size_of::<SelectionPolicy>();
    const PP: usize = size_of::<PeerTransport>();
    const MT: usize = size_of::<BTreeMap<String, SourceTensor>>();
    const MN: usize = size_of::<crate::replicated_decoder::SourceNorms>();
    const DA: usize = size_of::<&mut RawHeaderStage>();
    const DM: usize = size_of::<&mut Manifest>();
    const DQ: usize = size_of::<&mut OwnedExternalCharge>();
    const DV: usize = size_of::<&mut Vec<u8>>();
    const DS: usize = size_of::<&mut String>();
    const DT: usize = size_of::<&mut BTreeMap<String, SourceTensor>>();
    const DN: usize = size_of::<&mut crate::replicated_decoder::SourceNorms>();

    const APLAIN: usize = header_terms([(6,O),(7,H),(5,I),(9,U),(2,R),(1,T),(1,V),(2,F),(1,K),(1,AI),(1,IMPORTED),(6,JSON)]);
    const RBPLAIN: usize = header_terms([(5,I),(6,U),(2,RN),(1,VEC),(1,RA),(1,size_of::<()>()),(1,IMPORTED),(6,JSON),(1,O64),(1,STR),(1,POLICY),(1,MT),(1,MN)]);
    const RCPLAIN: usize = header_terms([(2,RU),(1,RV),(1,R0)]);
    const PLAIN_S: usize = header_terms([(2,APLAIN),(2,RBPLAIN),(1,RCPLAIN)]);
    const PLAIN_P: usize = header_terms([(6,APLAIN),(6,RBPLAIN),(3,RCPLAIN)]);
    const MAP_S: usize = header_terms([(4,RN),(2,RQ),(2,Q),(6,N),(2,RA),(1,R0),(1,size_of::<()>()),(3,A),(6,E)]);
    const MAP_P: usize = header_terms([(14,RN),(6,RQ),(10,Q),(20,N),(7,RA),(3,R0),(5,size_of::<()>()),(10,A),(21,E)]);
    const AND_S: usize = header_terms([(2,O64),(5,V),(4,RJ),(6,O32),(1,W),(1,J)]);
    const AND_P: usize = header_terms([(7,O64),(16,V),(13,RJ),(18,O32),(5,W),(4,J)]);
    const OR_S: usize = header_terms([(2,O32),(2,E),(1,RW),(1,W)]);
    const OR_P: usize = header_terms([(7,O32),(7,E),(3,RW),(5,W)]);
    const RSUM: usize = header_terms([(2,RU),(2,RQ),(1,RV),(2,R0),(1,RW)]);
    const TSUM: usize = header_terms([(2,U),(2,Q),(1,V),(2,size_of::<()>()),(1,W)]);
    const CSUM: usize = header_terms([
        (2,size_of::<ControlFlow<Result<Infallible,Error>,usize>>()),
        (2,size_of::<ControlFlow<Result<Infallible,Error>,OwnedExternalCharge>>()),
        (1,size_of::<ControlFlow<Result<Infallible,Error>,u64>>()),
        (2,size_of::<ControlFlow<Result<Infallible,Error>,()>>()),
        (1,size_of::<ControlFlow<Result<Infallible,Error>,u32>>()),
    ]);
    const Q8_S: usize = header_terms([(3,RSUM),(2,TSUM),(48,E),(32,X),(2,CSUM),(24,Z)]);
    const Q8_P: usize = header_terms([(10,RSUM),(9,TSUM),(176,E),(120,X),(7,CSUM),(72,Z)]);
    const FORMALS: usize = header_terms([(1,C),(2,U),(3,D)]);
    const LOCALS: usize = header_terms([(1,H),(1,U),(2,Q),(1,VEC),(1,JSON),(1,W),(1,M)]);
    const MF: usize = header_terms([(1,STR),(1,WT),(1,POLICY),(1,VEC),(2,U),(4,D),(1,MT),(1,MN)]);
    const DROP_S: usize = header_terms([(2,DA),(2,DM),(4,DQ),(1,DV),(1,DS),(1,DT),(1,DN)]);
    const DROP_P: usize = header_terms([(8,DA),(8,DM),(16,DQ),(4,DV),(4,DS),(4,DT),(4,DN)]);
    pub(super) const S: usize = header_terms([
        (1,PLAIN_S),(1,MAP_S),(1,AND_S),(1,OR_S),(1,Q8_S),
        (1,FORMALS),(1,LOCALS),(1,POLICY),(1,B),(1,E),(1,G),(2,Z),(1,DROP_S),
    ]);
    pub(super) const P: usize = header_terms([
        (1,PLAIN_P),(1,MAP_P),(1,AND_P),(1,OR_P),(1,Q8_P),(3,FORMALS),(3,LOCALS),
        (8,C),(1,H),(3,VEC),(1,Q),
        (3,POLICY),(2,RP),(2,W),(3,LP),(3,SP),(3,PP),(1,MF),
        (3,B),(4,E),(4,G),(6,Z),(1,M),(2,Q),(1,DROP_P),
    ]);
}
const HEADER_STAGE_S: usize = header_stage_quote::S;
const HEADER_STAGE_P: usize = header_stage_quote::P;
const HEADER_STAGE_K: u64 = 78;
const HEADER_STAGE_V: u64 = 2247;

/// Actual payload always dies BEFORE its original covering lease, including
/// any header/import/compilation error. R owns T's scanner/record implementation.
pub(in crate::replicated_decoder) struct SourceCollector<T> {
    payload: Option<T>,
    header: SourceHeaderEntry,
}
pub(in crate::replicated_decoder) struct CompiledSource<T> {
    payload: Option<T>,
    program: SourceRequestProgram,
    #[cfg(test)]
    charge_drop_probe: Option<handoff_tests::DropProbe>,
    charge: OwnedExternalCharge,
    #[cfg(test)]
    charge_after_drop_probe: Option<handoff_tests::DropProbe>,
    failed: bool,
}
struct PayloadLease<T> {
    payload: T,
    #[cfg(test)]
    charge_drop_probe: Option<handoff_tests::DropProbe>,
    charge: OwnedExternalCharge,
    #[cfg(test)]
    charge_after_drop_probe: Option<handoff_tests::DropProbe>,
}
/// Private consuming move, not an owner-adoption or projection-binding API.
/// Keep the original header beside the original payload/lease until the next
/// ingress-owned transition. Field order also covers cancellation and unwind.
struct CollectedSource<T> {
    retained: PayloadLease<T>,
    header: SourceHeaderEntry,
}
struct CollectorAttempt<'a, T> {
    owner: &'a mut SourceCollector<T>,
    committed: bool,
}
impl<T> Drop for CollectorAttempt<'_, T> {
    fn drop(&mut self) {
        if !self.committed {
            #[cfg(test)]
            append_retirement_support::attempt(self.owner, append_retirement_support::Point::AttemptBeforePayloadDrop);
            drop(self.owner.payload.take());
            #[cfg(test)]
            append_retirement_support::attempt(self.owner, append_retirement_support::Point::AttemptAfterPayloadDrop);
            self.owner.header.failed = true;
            #[cfg(test)]
            append_retirement_support::attempt(self.owner, append_retirement_support::Point::BeforeTensorClear);
            self.owner.header.manifest.tensors.clear();
            #[cfg(test)]
            append_retirement_support::attempt(self.owner, append_retirement_support::Point::AfterTensorClear);
            #[cfg(test)]
            append_retirement_support::attempt(self.owner, append_retirement_support::Point::BeforeNormClear);
            self.owner.header.manifest.norms.clear();
            #[cfg(test)]
            append_retirement_support::attempt(self.owner, append_retirement_support::Point::AfterNormClear);
            #[cfg(test)]
            append_retirement_support::attempt(self.owner, append_retirement_support::Point::AttemptCleanupReturned);
        }
    }
}
struct CompiledAttempt<'a, T> {
    owner: &'a mut CompiledSource<T>,
    committed: bool,
}
impl<T> Drop for CompiledAttempt<'_, T> {
    fn drop(&mut self) {
        if !self.committed {
            drop(self.owner.payload.take());
            self.owner.failed = true;
        }
    }
}
/// Only collected records are mutable. Admission, arithmetic, session and source
/// header identities cannot be changed by the collector closure.
pub(in crate::replicated_decoder) struct SourceRecords<'a> {
    pub(in crate::replicated_decoder) tensors: &'a mut BTreeMap<String, SourceTensor>,
    pub(in crate::replicated_decoder) norms: &'a mut crate::replicated_decoder::SourceNorms,
}

fn plus(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::Bounds)
}

// Compatibility floor belongs to ingress, including its three header envelopes.
// Geometry adds its own typed move/control slots; it does not borrow this floor
// as free capacity or change the program/allocation caps.
fn geometry_controller_floor() -> Result<usize, Error> {
    plus(
        pending_controller_bytes(),
        plus(server_controller_bytes(), 3 * size_of::<SourceHeaderEntry>())?,
    )
}
macro_rules! header_resize_item {
    ($vis:vis $name:ident, $bounds:ident, $prepay:ident) => {
    $vis fn $name(
    original: &OriginalSourcePlan,
    guard: &mut OwnedExternalCharge,
    bytes: usize,
    visits: u64,
) -> Result<(), Error> {
    if !guard.is_for(original.budget()) {
        return Err(Error::Binding);
    }
    let target = guard
        .payload_bytes()
        .max(bytes)
        .max(OriginalSourcePlan::compiler_metadata_control_bytes().map_err($bounds!())?);
    let total = plus(
        original
            .budget()
            .used_bytes()
            .checked_sub(guard.payload_bytes())
            .ok_or(Error::Binding)?,
        target,
    )?;
    if total > MAX_PROGRAM_BYTES {
        return Err(Error::Bounds);
    }
    guard.resize_payload(target).map_err($bounds!())?;
    original
        .$prepay(guard, visits)
        .map_err($bounds!())?;
    original
        .budget()
        .admit_peak(total)
        .map_err($bounds!())
    }
    };
}
header_resize_item!(pub(in crate::replicated_decoder::program) resize, header_bounds_legacy, prepay_compiler_metadata);
header_resize_item!(t09_resize, header_bounds_t09, t09_prepay_compiler_metadata);

// Compiler consumer owns the monomorphized Legacy layout; geometry receives
// fixed checked constants only, not Header/C/approval or caller-selected bounds.
pub(super) const RAW_IMPORT_ENTRY_BYTES:usize=raw_owner::RAW_ENTRY_BYTES;
pub(super) const RAW_IMPORT_ENTRY_WORK:u64=raw_owner::RAW_ENTRY_WORK;

// Separate sibling, deliberately outside the legacy oracle's final header impl.
// No allocation, lookup or owner transfer is authorized by this qualification.
fn qualify_append_header() -> Result<(),crate::replicated_decoder::source::AppendFailure> {
    use crate::replicated_decoder::source::{append_external,AppendGate as G,AppendImport as I,AppendFacet as F};
    append_external(G::Header,I::CloneStringAllocator,F::HeaderReservePartialDrop)?;
    append_external(G::Header,I::RegistryLookupInsertClear,F::ActivationJsonLookup)?;
    append_external(G::Header,I::CollectionAndManifestDrop,F::CollectionPartialDrop)?;
    append_external(G::Header,I::ResidentCapacity,F::ResidentBacking)
}

fn append_acquisition_bounds(_: pllm_garble::shared_allocation::Error) -> Error { Error::Bounds }

fn append_room(root: &OwnedBudget, additional: usize) -> Result<(), Error> {
    let total=plus(root.budget().used_bytes(),additional)?;
    if total>MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
    root.budget().admit_peak(total).map_err(append_acquisition_bounds)
}

const APPEND_LEASE_METADATA:usize=size_of::<OwnedExternalCharge>();
const APPEND_TWO_LEASE_METADATA:usize=APPEND_LEASE_METADATA.checked_mul(2).expect("append lease metadata");
const APPEND_HEADER_ACQUISITION:usize=size_of::<OwnedBudget>().checked_add(APPEND_TWO_LEASE_METADATA)
    .expect("append header metadata");

#[cfg(test)]
std::thread_local! {
    static APPEND_NATIVE_ACQUISITIONS:std::cell::Cell<[usize;3]>=const { std::cell::Cell::new([0;3]) };
}

#[cfg(test)]
fn record_append_native_acquisition(role:usize) {
    APPEND_NATIVE_ACQUISITIONS.with(|counts| {
        let mut next=counts.get();
        next[role]+=1;
        counts.set(next);
    });
}

fn append_clone_for_header(root:&OwnedBudget)->Result<OwnedBudget,Error> {
    append_room(root,APPEND_HEADER_ACQUISITION)?;
    #[cfg(test)]
    record_append_native_acquisition(0);
    root.try_clone().map_err(append_acquisition_bounds)
}

fn append_manifest_zero(root:&OwnedBudget)->Result<OwnedExternalCharge,Error> {
    append_room(root,APPEND_TWO_LEASE_METADATA)?;
    #[cfg(test)]
    record_append_native_acquisition(1);
    root.charge_external(0).map_err(append_acquisition_bounds)
}

fn append_collection_zero(root:&OwnedBudget)->Result<OwnedExternalCharge,Error> {
    append_room(root,APPEND_LEASE_METADATA)?;
    #[cfg(test)]
    record_append_native_acquisition(2);
    root.charge_external(0).map_err(append_acquisition_bounds)
}

header_payload_function! {
    @shared
    #[allow(clippy::too_many_arguments)]
    fn append_header(original:OriginalSourcePlan,experiment:OwnedCharged<json::ImportedValue>,
        limits:original_source::Limits,controller:OwnedExternalCharge,root:OwnedBudget,
        rows:usize,outputs:usize,session:[u8;32],source:[u8;32],composition:[u8;32])
        -> Result<SourceHeaderEntry,crate::replicated_decoder::source::AppendFailure>;
    helpers(resize,config_copy_visits,header_allocation_legacy,header_activation_legacy);
    bounds(Error::Bounds.into());
    before {}
    owners(original,experiment,root);
    dimensions(rows,outputs); identities(session,source,composition);
    locals(schema,metadata,manifest_charge,bytes,params,activation,manifest,collection_charge);
    manifest_reservation {
        let mut manifest_charge=append_manifest_zero(&root)?;
    }
    pre_copy {}
    collection_reservation {
        let collection_charge=append_collection_zero(&root)?;
    }
    after {
        use crate::replicated_decoder::source::{append_external,AppendGate as G,AppendImport as I,AppendFacet as F};
        append_external(G::Directory,I::ActualDirectoryBody,F::PathFactoryPartialDrop)?;
        append_external(G::Directory,I::LastDirectoryArc,F::LastHandle)?;
        let directory=Some(snapshot_directory::OwnedSnapshotDirectory::create_candidate(&original,&controller,&root)?);
        Ok(SourceHeaderEntry {
            #[cfg(test)] header_drop_probe:None,
            #[cfg(test)] collection_drop_probe:None,
            #[cfg(test)] collection_after_drop_probe:None,
            #[cfg(test)] retirement_manifest_before:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_manifest_after:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_collection_before:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_collection_after:append_retirement_support::Sentinel::dormant(),
            raw_premise:None,manifest,directory,original,experiment,limits,manifest_charge,
            collection_charge,controller,root,failed:false,candidate_directory:true,
        })
    }
}

#[cfg(test)]
pub(in crate::replicated_decoder) mod collected_header_probe {
    use std::cell::Cell;

    // A selected fixture records the next boundary without holding an owner or
    // changing any admission/result. Inactive threads keep the legacy route.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Step {
        PrepareHeader,
        PrepareDirectory,
        ConstructPublisher,
        SealPhase,
        IntoRetained,
        IntoCompactImport,
        IntoPendingCandidate,
        ConstructCandidateImporter,
        CheckContainedNorms,
        FirstRawRead,
        FirstAppend,
        Reached,
    }

    thread_local! {
        static STEP: Cell<Option<Step>> = const { Cell::new(None) };
    }

    pub(crate) struct Scope(());
    impl Scope {
        pub(crate) fn arm() -> Self {
            STEP.with(|slot| {
                assert!(slot.get().is_none());
                slot.set(Some(Step::PrepareHeader));
            });
            Self(())
        }
    }
    impl Drop for Scope {
        fn drop(&mut self) {
            STEP.with(|slot| slot.set(None));
        }
    }

    pub(crate) fn step() -> Option<Step> {
        STEP.with(Cell::get)
    }

    pub(crate) fn advance(from: Step, to: Step) {
        STEP.with(|slot| {
            if slot.get() == Some(from) {
                slot.set(Some(to));
            }
        });
    }
}

impl SourceHeaderEntry {
    /// Compact client pending descriptor, without raw-host authority or factories.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::replicated_decoder) fn prepare_compact(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
        session: [u8; 32], source: [u8; 32], composition: [u8; 32],
    ) -> Result<Self, Error> {
        #[cfg(test)]
        if collected_header_probe::step() == Some(collected_header_probe::Step::PrepareHeader) {
            use collected_header_probe::{advance, Step};
            let header = Self::prepare_compact_candidate(
                experiment, config, rows, outputs, session, source, composition,
            )?;
            advance(Step::PrepareDirectory, Step::ConstructPublisher);
            return Ok(header);
        }
        let mut header = Self::begin_mode(experiment, config, rows, outputs, session, source, composition, true, false)?;
        header.directory = Some(snapshot_directory::OwnedSnapshotDirectory::prepare(
            &header.original, &header.controller, &header.root,
        )?);
        Ok(header)
    }
    /// Private inactive candidate. Selects its controller storage boundary
    /// before geometry and never upgrades an ordinary prepared directory.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_compact_candidate(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
        session: [u8; 32], source: [u8; 32], composition: [u8; 32],
    ) -> Result<Self, Error> {
        let mut header = Self::begin_mode(experiment, config, rows, outputs, session, source, composition, true, true)?;
        #[cfg(test)]
        collected_header_probe::advance(
            collected_header_probe::Step::PrepareHeader,
            collected_header_probe::Step::PrepareDirectory,
        );
        header.directory = Some(snapshot_directory::OwnedSnapshotDirectory::prepare_candidate(
            &header.original, &header.controller, &header.root,
        )?);
        Ok(header)
    }
    /// Caller is the admitted CLIENT Experiment path, not a worker request body.
    /// Resource policy is independently rechecked against actual admitted C9
    /// owners; checkpoint/source-pin authentication remains R's original scanner.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::replicated_decoder) fn begin(
        experiment: &[u8],
        config: &[u8],
        rows: usize,
        outputs: usize,
        session: [u8; 32],
        source: [u8; 32],
        composition: [u8; 32],
    ) -> Result<Self, Error> {
        Self::begin_mode(experiment, config, rows, outputs, session, source, composition, false, false)
    }
    header_payload_function! {
    #[allow(clippy::too_many_arguments)]
    fn begin_mode(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
        session: [u8; 32], source: [u8; 32], composition: [u8; 32], defer_directory: bool,
        candidate_directory: bool,
    ) -> Result<Self, Error>;
    before {
        if experiment.is_empty() || experiment.len()>32<<10 || config.is_empty()
            || config.len()>source_policy::CONFIG_BYTES || session==[0;32]
            || source==[0;32] || composition==[0;32] {return Err(Error::Binding);}
        #[cfg(test)] HEADER_FACTORIES.with(|n|n.set(n.get()+1));
        let geometry=(if candidate_directory {
            source_geometry::GeometryOwner::prepare_candidate(experiment,config,rows,outputs)
        } else {
            source_geometry::GeometryOwner::prepare(experiment,config,rows,outputs)
        })?;
        let (original,experiment,limits,controller,root)=geometry.into_ingress();
    }
    owners(original,experiment,root);
    dimensions(rows,outputs); identities(session,source,composition);
    locals(schema,metadata,manifest_charge,bytes,params,activation,manifest,collection_charge);
    after {
        let directory=if defer_directory {None} else {
            Some(snapshot_directory::OwnedSnapshotDirectory::create(&original,&controller,&root)?)
        };
        Ok(Self {
            #[cfg(test)] header_drop_probe:None,
            #[cfg(test)] collection_drop_probe:None,
            #[cfg(test)] collection_after_drop_probe:None,
            #[cfg(test)] retirement_manifest_before:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_manifest_after:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_collection_before:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_collection_after:append_retirement_support::Sentinel::dormant(),
            raw_premise:None,manifest,directory,original,experiment,limits,manifest_charge,
            collection_charge,controller,root,failed:false,candidate_directory:candidate_directory,
        })
    }
    }
    header_payload_function! {
    #[allow(clippy::too_many_arguments)]
    fn begin_raw_entry(experiment:&[u8],config:&[u8],rows:usize,outputs:usize,
        session:[u8;32],source:[u8;32],composition:[u8;32])->Result<Self,Error>;
    before {
        if experiment.is_empty() || experiment.len()>32<<10 || config.is_empty()
            || config.len()>source_policy::CONFIG_BYTES || session==[0;32]
            || source==[0;32] || composition==[0;32] {return Err(Error::Binding);}
        #[cfg(test)] HEADER_FACTORIES.with(|n|n.set(n.get()+1));
        let geometry=source_geometry::GeometryOwner::prepare_raw_entry(experiment,config,rows,outputs)?;
        let (original,experiment,limits,controller,root)=geometry.into_ingress();
    }
    owners(original,experiment,root);
    dimensions(rows,outputs); identities(session,source,composition);
    locals(schema,metadata,manifest_charge,bytes,params,activation,manifest,collection_charge);
    after {
        let directory=if true {None} else {
            Some(snapshot_directory::OwnedSnapshotDirectory::create(&original,&controller,&root)?)
        };
        Ok(Self {
            #[cfg(test)] header_drop_probe:None,
            #[cfg(test)] collection_drop_probe:None,
            #[cfg(test)] collection_after_drop_probe:None,
            #[cfg(test)] retirement_manifest_before:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_manifest_after:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_collection_before:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_collection_after:append_retirement_support::Sentinel::dormant(),
            raw_premise:None,manifest,directory,original,experiment,limits,manifest_charge,
            collection_charge,controller,root,failed:false,candidate_directory:false,
        })
    }
    }
    pub(in crate::replicated_decoder) fn original(&self) -> &OriginalSourcePlan {
        &self.original
    }
    pub(in crate::replicated_decoder) fn manifest(&self) -> &Manifest {
        &self.manifest
    }
    pub(in crate::replicated_decoder) fn directory(
        &self,
    ) -> &Arc<snapshot_directory::OwnedSnapshotDirectory> {
        self.directory.as_ref().expect("legacy header owns its directory")
    }
    /// One actually-needed owned disk/snapshot counter handle; never a fresh
    /// counter or an ingress constructor accepting a caller's Budget identity.
    pub(in crate::replicated_decoder) fn clone_collection_budget(
        &self,
    ) -> Result<OwnedBudget, Error> {
        if self.failed {
            return Err(Error::Retired);
        }
        if plus(self.root.budget().used_bytes(), size_of::<OwnedBudget>())? > MAX_PROGRAM_BYTES {
            return Err(Error::Bounds);
        }
        self.root.try_clone().map_err(|_| Error::Bounds)
    }
    /// Totals include old/new/scratch overlap. No inner refund or guessed credit.
    pub(in crate::replicated_decoder) fn admit_collection(
        &mut self,
        manifest_bytes: usize,
        collection_bytes: usize,
        visits: u64,
    ) -> Result<(), Error> {
        if self.failed {
            return Err(Error::Retired);
        }
        let result = (|| {
            let old = plus(
                self.manifest_charge.payload_bytes(),
                self.collection_charge.payload_bytes(),
            )?;
            let next = plus(
                self.manifest_charge.payload_bytes().max(manifest_bytes),
                self.collection_charge.payload_bytes().max(collection_bytes),
            )?;
            let total = plus(
                self.root
                    .budget()
                    .used_bytes()
                    .checked_sub(old)
                    .ok_or(Error::Binding)?,
                next,
            )?;
            if total > MAX_PROGRAM_BYTES {
                #[cfg(test)]
                seal_resize_probe::record(self, seal_resize_probe::Point::CapacityRefused, visits, total, None);
                return Err(Error::Bounds);
            }
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::BeforeDebit, visits, total, None);
            let debit = self.original
                .prepay_compiler_metadata(&self.controller, visits)
                .map_err(|_| Error::Bounds);
            #[cfg(test)]
            if debit.is_err() {
                seal_resize_probe::record(self, seal_resize_probe::Point::DebitRefused, visits, total, None);
            }
            debit?;
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::BeforeManifest, visits,
                self.manifest_charge.payload_bytes().max(manifest_bytes), None);
            self.manifest_charge
                .resize_payload(self.manifest_charge.payload_bytes().max(manifest_bytes))
                .map_err(|_| Error::Bounds)?;
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::AfterManifest, visits,
                self.manifest_charge.payload_bytes().max(manifest_bytes), None);
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::BeforeCollection, visits,
                self.collection_charge.payload_bytes().max(collection_bytes), None);
            self.collection_charge
                .resize_payload(self.collection_charge.payload_bytes().max(collection_bytes))
                .map_err(|_| Error::Bounds)?;
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::AfterCollection, visits,
                self.collection_charge.payload_bytes().max(collection_bytes), None);
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::BeforePeak, visits, total, None);
            self.root
                .budget()
                .admit_peak(total)
                .map_err(|_| Error::Bounds)?;
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::AfterPeak, visits, total, None);
            Ok(())
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    pub(in crate::replicated_decoder) fn collect<T>(
        mut self,
        manifest_bytes: usize,
        collection_bytes: usize,
        visits: u64,
        build: impl FnOnce(&OriginalSourcePlan, SourceRecords<'_>) -> Result<T, Error>,
    ) -> Result<SourceCollector<T>, Error> {
        if self.raw_premise.is_some() {
            return Err(Error::Binding);
        }
        #[cfg(test)]
        let checkpoint = seal_resize_probe::collect_layout_checkpoint(&self);
        let admission = self.admit_collection(
            manifest_bytes,
            plus(
                collection_bytes,
                size_of::<SourceCollector<T>>()
                    .checked_mul(3)
                    .ok_or(Error::Bounds)?,
            )?,
            visits,
        );
        #[cfg(test)]
        if let (Err(Error::Bounds), Some(checkpoint)) = (&admission, checkpoint) {
            seal_resize_probe::record_collect_layout(checkpoint, seal_resize_probe::CollectLayout {
                build: std::mem::size_of_val(&build),
                payload: size_of::<T>(),
                optional_payload: size_of::<Option<T>>(),
                payload_result: size_of::<Result<T, Error>>(),
                collector: size_of::<SourceCollector<T>>(),
                collector_result: size_of::<Result<SourceCollector<T>, Error>>(),
                collector_string_result: size_of::<Result<SourceCollector<T>, String>>(),
            });
        }
        admission?;
        let payload = build(
            &self.original,
            SourceRecords {
                tensors: &mut self.manifest.tensors,
                norms: &mut self.manifest.norms,
            },
        )?;
        Ok(SourceCollector {
            payload: Some(payload),
            header: self,
        })
    }
    fn into_compact_import(self) -> Result<SourceRequestImport, Error> {
        #[cfg(test)]
        append_retirement_support::consuming_transition(&self);
        if self.raw_premise.is_some() {
            return Err(Error::Binding);
        }
        if self.failed {
            return Err(Error::Retired);
        }
        self.original
            .prepay_compiler_metadata(
                &self.controller,
                u64::try_from(self.manifest_charge.payload_bytes()).map_err(|_| Error::Bounds)?,
            )
            .map_err(|_| Error::Bounds)?;
        let minimum = plus(
            size_of::<Manifest>(),
            plus(
                self.manifest.schema.capacity(),
                plus(
                    self.manifest.config.capacity(),
                    source_registry::source_metadata_bytes(
                        &self.manifest.tensors,
                        &self.manifest.norms,
                    )?,
                )?,
            )?,
        )?;
        if self.manifest_charge.payload_bytes() < minimum {
            return Err(Error::Bounds);
        }
        let inline = size_of::<OwnedCharged<Manifest>>()
            .checked_sub(size_of::<OwnedExternalCharge>())
            .ok_or(Error::Bounds)?;
        if plus(self.root.budget().used_bytes(), inline)? > MAX_PROGRAM_BYTES {
            return Err(Error::Bounds);
        }
        let Self {
            manifest,
            directory,
            original,
            experiment,
            limits,
            manifest_charge,
            collection_charge,
            controller,
            root,
            candidate_directory,
            ..
        } = self;
        let manifest = manifest_charge
            .try_build(|_| Ok(manifest))
            .map_err(|_| Error::Bounds)?;
        // Remaining collection allowance has no detached payload: finish moves
        // its full actual lease to PayloadLease BEFORE entering this transition.
        drop(collection_charge);
        let ingress = OwnedSourceIngress {
            directory,
            original,
            raw: SourceIngressRaw::CollectedHeader(experiment),
            limits,
            storage: SourceStorage::Compact,
            controller,
            root,
        };
        #[cfg(test)]
        if candidate_directory {
            use collected_header_probe::{advance, Step};
            advance(Step::IntoCompactImport, Step::IntoPendingCandidate);
        }
        if candidate_directory { ingress.into_pending_candidate(manifest) }
        else { ingress.into_pending(manifest) }
    }
}
macro_rules! header_visits_item {
    ($name:ident, $bounds:ident) => {
    fn $name(bytes: usize) -> Result<u64, Error> {
    u64::try_from(bytes.checked_add(1).ok_or(Error::Bounds)?).map_err($bounds!())
    }
    };
}
header_visits_item!(config_copy_visits, header_bounds_legacy);
header_visits_item!(t09_config_copy_visits, header_bounds_t09);

// Common lexical statements: sibling keeps raw C/U/A call operands, ? endpoints
// and actual apply closure unchanged. No forwarding callback or extra block.
macro_rules! compact_capture_statement {
    ($dimensions:ident,$capture:ident,$state:expr,$manifest:expr) => {
        let $dimensions = $capture($state,$manifest)?;
    };
}
macro_rules! compact_query_statement {
    ($admission:ident,$query:ident,$attempt:ident,$dimensions:ident) => {
        let $admission = $query($attempt.owner.payload.as_ref().ok_or(Error::Retired)?,
            &$attempt.owner.header.manifest,$dimensions)?;
    };
}
macro_rules! compact_apply_statement {
    ($result:ident,$apply:ident,$attempt:ident) => {
        let $result = $apply($attempt.owner.payload.as_mut().ok_or(Error::Retired)?,
            SourceRecords { tensors:&mut $attempt.owner.header.manifest.tensors,
                norms:&mut $attempt.owner.header.manifest.norms, },&$attempt.owner.header.original);
    };
}

impl<T> SourceCollector<T> {
    pub(in crate::replicated_decoder) fn directory(
        &self,
    ) -> &Arc<snapshot_directory::OwnedSnapshotDirectory> {
        self.header.directory()
    }
    pub(in crate::replicated_decoder) fn payload(&self) -> Result<&T, Error> {
        self.payload.as_ref().ok_or(Error::Retired)
    }
    pub(in crate::replicated_decoder) fn manifest(&self) -> &Manifest {
        &self.header.manifest
    }
    pub(in crate::replicated_decoder) fn phase<U>(
        &mut self,
        manifest_bytes: usize,
        collection_bytes: usize,
        visits: u64,
        apply: impl FnOnce(&mut T, SourceRecords<'_>, &OriginalSourcePlan) -> Result<U, Error>,
    ) -> Result<U, Error> {
        let mut attempt = CollectorAttempt {
            owner: self,
            committed: false,
        };
        attempt
            .owner
            .header
            .admit_collection(manifest_bytes, collection_bytes, visits)?;
        #[cfg(test)]
        seal_resize_probe::record(&attempt.owner.header, seal_resize_probe::Point::Callback, visits, 0, None);
        let result = apply(
            attempt.owner.payload.as_mut().ok_or(Error::Retired)?,
            SourceRecords {
                tensors: &mut attempt.owner.header.manifest.tensors,
                norms: &mut attempt.owner.header.manifest.norms,
            },
            &attempt.owner.header.original,
        );
        #[cfg(test)]
        seal_resize_probe::record(&attempt.owner.header, seal_resize_probe::Point::CallbackReturned,
            visits, 0, result.as_ref().err().map(|e| matches!(e, Error::Binding)));
        if result.is_ok() {
            attempt.committed = true;
        }
        result
    }
    /// Retains T and its SAME lease through EVERY import/compile error. feed uses
    /// R's actual collected snapshot, never a reparsed/fresh-budget publisher.
    pub(in crate::replicated_decoder) fn finish(
        self,
        feed: impl FnOnce(&mut T, &mut SourceRequestImport) -> Result<(), Error>,
    ) -> Result<CompiledSource<T>, Error> {
        #[cfg(test)]
        use collected_header_probe::{advance, Step};
        #[cfg(test)]
        advance(Step::SealPhase, Step::IntoRetained);
        let CollectedSource {
            mut retained,
            header,
        } = self.into_retained()?;
        #[cfg(test)]
        advance(Step::IntoRetained, Step::IntoCompactImport);
        let mut import = header.into_compact_import()?;
        feed(&mut retained.payload, &mut import)?;
        let program = import.finish()?;
        let PayloadLease {
            payload,
            charge,
            #[cfg(test)]
            charge_drop_probe,
            #[cfg(test)]
            charge_after_drop_probe,
        } = retained;
        Ok(CompiledSource {
            payload: Some(payload),
            program,
            #[cfg(test)]
            charge_drop_probe,
            charge,
            #[cfg(test)]
            charge_after_drop_probe,
            failed: false,
        })
    }

    /// Only ingress may detach collector fields. No caller supplies a header,
    /// payload, budget, ledger or replacement backing. In particular this move
    /// grants no scanner provenance and cannot mint a projection binding.
    fn into_retained(mut self) -> Result<CollectedSource<T>, Error> {
        #[cfg(test)]
        append_retirement_support::consuming_transition(&self.header);
        if self.header.failed {
            return Err(Error::Retired);
        }
        if self.header.raw_premise.is_some()
            || !std::ptr::eq(self.header.root.budget(), self.header.original.budget())
            || !self.header.controller.is_for(self.header.original.budget())
            || !self.header.manifest_charge.is_for(self.header.original.budget())
            || !self.header.collection_charge.is_for(self.header.original.budget())
        {
            return Err(Error::Binding);
        }
        // Prepay old/new move overlap before detaching either field. Carve the
        // replacement zero lease from this allowance rather than opening another
        // root reservation after the MAX_PROGRAM_BYTES check. Original payload
        // allowance remains covered in full after carving its control metadata.
        let controls = plus(
            size_of::<OwnedExternalCharge>(),
            plus(
                size_of::<Self>(),
                plus(size_of::<CollectedSource<T>>(), size_of::<CompiledSource<T>>())?,
            )?
            .checked_mul(3)
            .ok_or(Error::Bounds)?,
        )?;
        let collection_bytes = plus(self.header.collection_charge.payload_bytes(), controls)?;
        self.header.admit_collection(
            self.header.manifest_charge.payload_bytes(),
            collection_bytes,
            u64::try_from(controls).map_err(|_| Error::Bounds)?,
        )?;
        let zero = self
            .header
            .collection_charge
            .split_owned(0)
            .map_err(|_| Error::Bounds)?;
        let charge = std::mem::replace(&mut self.header.collection_charge, zero);
        // Test witness follows the actual moved guard, never the zero substitute.
        #[cfg(test)]
        let charge_drop_probe = self.header.collection_drop_probe.take();
        #[cfg(test)]
        let charge_after_drop_probe = self.header.collection_after_drop_probe.take();
        #[cfg(test)]
        handoff_tests::note_real_covering_charge(&charge);
        let payload = self.payload.take().ok_or(Error::Retired)?;
        let Self { payload: _, header } = self;
        Ok(CollectedSource {
            retained: PayloadLease {
                payload,
                #[cfg(test)]
                charge_drop_probe,
                charge,
                #[cfg(test)]
                charge_after_drop_probe,
            },
            header,
        })
    }
}
impl<T> CompiledSource<T> {
    pub(in crate::replicated_decoder) fn directory(
        &self,
    ) -> Result<&Arc<snapshot_directory::OwnedSnapshotDirectory>, Error> {
        self.program()?.snapshot_directory()
    }
    pub(in crate::replicated_decoder) fn program(&self) -> Result<&SourceRequestProgram, Error> {
        if self.failed {
            return Err(Error::Retired);
        }
        Ok(&self.program)
    }
    pub(in crate::replicated_decoder) fn payload(&self) -> Result<&T, Error> {
        self.payload.as_ref().ok_or(Error::Retired)
    }
    pub(in crate::replicated_decoder) fn phase<U>(
        &mut self,
        bytes: usize,
        visits: u64,
        apply: impl FnOnce(&mut T) -> Result<U, Error>,
    ) -> Result<U, Error> {
        if self.failed {
            return Err(Error::Retired);
        }
        let mut attempt = CompiledAttempt {
            owner: self,
            committed: false,
        };
        let result = (|| {
            attempt
                .owner
                .program
                .collection_phase(&mut attempt.owner.charge, bytes, visits)?;
            apply(attempt.owner.payload.as_mut().ok_or(Error::Retired)?)
        })();
        if result.is_ok() {
            attempt.committed = true;
        }
        result
    }
}

#[cfg(test)]
#[path = "source_entry_ingress_handoff_tests.rs"]
pub(in crate::replicated_decoder) mod handoff_tests;

// Concrete compact specialization, not a generic callback/work-authority API.
impl SourceCollector<crate::replicated_decoder::source::BoundedCollection> {
    // Only ingress descendants can invoke this continuation. Its sole normally
    // compiled call site is the private slice loop; no publisher/ready/cancel.
    fn phase_seeded_append(&mut self,key:&str,offset:usize,bytes:&[u8])
        -> Result<(),crate::replicated_decoder::source::AppendFailure>
    {
        use crate::replicated_decoder::source as compact;
        let mut attempt=CollectorAttempt {owner:self,committed:false};
        let (capture,query,apply)=compact::seeded_callbacks(key,offset,bytes);
        let header=&attempt.owner.header;
        if header.failed { return Err(Error::Retired.into()); }
        if !std::ptr::eq(header.root.budget(),header.original.budget())
            || !header.controller.is_for(header.original.budget())
            || !header.manifest_charge.is_for(header.original.budget())
            || !header.collection_charge.is_for(header.original.budget())
        { return Err(Error::Binding.into()); }
        let retained=header.controller.payload_bytes();
        let capture_envelope=compact::seeded_capture_envelope(&capture,&query,&apply)?;
        let phase_inline=plus(bounded_phase_inline_bytes()?,seeded_phase_inline_bytes()?)?;
        let capture_cover=plus(capture_envelope.inline_bytes,phase_inline)?;
        retain_bounded_query_cover(&mut attempt.owner.header,retained,capture_cover,capture_envelope.work)?;
        #[cfg(test)] query_tests::observe(attempt.owner,query_tests::Point::CaptureDebit,capture_envelope.work);
        let state=attempt.owner.payload.as_ref().ok_or(Error::Retired)?;
        if !compact::bounded_root_matches(state,&attempt.owner.header.original) {
            return Err(Error::Binding.into());
        }
        #[cfg(test)] query_tests::observe(attempt.owner,query_tests::Point::Capture,capture_envelope.work);
        compact_capture_statement!(dimensions,capture,state,&attempt.owner.header.manifest);
        let query_envelope=compact::seeded_query_envelope(&query,&apply,dimensions)?;
        let both_covers=plus(capture_cover,query_envelope.inline_bytes)?;
        retain_bounded_query_cover(&mut attempt.owner.header,retained,both_covers,query_envelope.work)?;
        #[cfg(test)] query_tests::observe(attempt.owner,query_tests::Point::Query,query_envelope.work);
        compact_query_statement!(admission,query,attempt,dimensions);
        let extra=plus(both_covers,admission.apply_control_bytes)?;
        grow_seeded_apply_cover(&mut attempt.owner.header,retained,extra)?;
        let measured=admission.measured;
        let successor=measured.apply_work.checked_add(compact::APPEND_ENTRY_WORK).ok_or(Error::Bounds)?;
        attempt.owner.header.admit_collection(measured.manifest_peak,measured.collection_peak,successor)?;
        #[cfg(test)] query_tests::observe_admission(attempt.owner,measured);
        #[cfg(test)] query_tests::observe(attempt.owner,query_tests::Point::Apply,successor);
        compact_apply_statement!(result,apply,attempt);
        if result.is_ok() { attempt.committed=true; }
        result.map_err(compact::AppendFailure::from)
    }
}

fn seeded_phase_inline_bytes() -> Result<usize,Error> {
    use crate::replicated_decoder::source::{SeededAdmission,AppendFailure};
    use std::{convert::Infallible,ops::ControlFlow};
    [size_of::<SeededAdmission>(),size_of::<Result<SeededAdmission,AppendFailure>>(),
        size_of::<Result<(),AppendFailure>>(),size_of::<Result<Infallible,AppendFailure>>(),
        size_of::<ControlFlow<Result<Infallible,AppendFailure>,SeededAdmission>>(),
        size_of::<ControlFlow<Result<Infallible,AppendFailure>,()>>(),size_of::<u64>()]
        .into_iter().try_fold(0usize,plus)
}

fn grow_seeded_apply_cover(header:&mut SourceHeaderEntry,retained:usize,extra:usize)
    -> Result<(),Error>
{
    if !header.controller.is_for(header.original.budget())
        || !std::ptr::eq(header.root.budget(),header.original.budget())
    { return Err(Error::Binding); }
    let target=header.controller.payload_bytes().max(plus(retained,extra)?);
    let total=plus(header.root.budget().used_bytes()
        .checked_sub(header.controller.payload_bytes()).ok_or(Error::Binding)?,target)?;
    if total>MAX_PROGRAM_BYTES {return Err(Error::Bounds);}
    header.controller.resize_payload(target).map_err(|_|Error::Bounds)?;
    // Evaluation/growth is paid by U's query fee. No fictional zero-work prepay.
    header.root.budget().admit_peak(total).map_err(|_|Error::Bounds)
}

// Construction/identity/initial cover refusal still requires genuine entry
// predecessor sponsorship. No existing metadata floor is treated as spare cover.
impl SourceCollector<crate::replicated_decoder::source::BoundedCollection> {
    pub(in crate::replicated_decoder) fn phase_compact_bounded(&mut self,
        key: &str, offset: usize, bytes: &[u8]) -> Result<(), Error>
    {
        self.phase_compact_bounded_contracts(key, offset, bytes,
            &crate::replicated_decoder::source::BoundedContracts::unresolved())
    }

    fn phase_compact_bounded_contracts(&mut self, key: &str, offset: usize,
        bytes: &[u8], contracts: &crate::replicated_decoder::source::BoundedContracts)
        -> Result<(), Error>
    {
        use crate::replicated_decoder::source as compact;
        let mut attempt = CollectorAttempt { owner: self, committed: false };
        // All real factories (including the apply factory) run after attempt
        // selection. Layouts are inferred from THESE same Fs later consumed.
        let (capture, query, apply) = compact::bounded_callbacks(key, offset, bytes, contracts);
        let header = &attempt.owner.header;
        if header.failed { return Err(Error::Retired); }
        if !std::ptr::eq(header.root.budget(), header.original.budget())
            || !header.controller.is_for(header.original.budget())
            || !header.manifest_charge.is_for(header.original.budget())
            || !header.collection_charge.is_for(header.original.budget())
        { return Err(Error::Binding); }
        // Existing independent retained controller baseline is additive, never
        // assumed unused. Keep this baseline for both stages in THIS attempt.
        let retained = header.controller.payload_bytes();
        let capture_envelope = compact::bounded_capture_envelope(&capture, &query, &apply, contracts)
            .map_err(|_| Error::Bounds)?;
        let phase_inline = bounded_phase_inline_bytes()?;
        let capture_cover = plus(capture_envelope.inline_bytes, phase_inline)?;
        retain_bounded_query_cover(&mut attempt.owner.header, retained, capture_cover, capture_envelope.work)?;
        #[cfg(test)] query_tests::observe(attempt.owner, query_tests::Point::Capture, capture_envelope.work);
        let state = attempt.owner.payload.as_ref().ok_or(Error::Retired)?;
        if !compact::bounded_root_matches(state, &attempt.owner.header.original) {
            return Err(Error::Binding);
        }
        compact_capture_statement!(dimensions,capture,state,&attempt.owner.header.manifest);
        // Capture borrows end here. Query envelope derivation is under the
        // independently prepaid capture recipe, NOT paid by a future admission.
        let query_envelope = compact::bounded_query_envelope(&query, &apply, dimensions, contracts)
            .map_err(|_| Error::Bounds)?;
        #[cfg(test)] query_tests::observe(attempt.owner, query_tests::Point::QueryRecipe, query_envelope.work);
        let both_covers = plus(capture_cover, query_envelope.inline_bytes)?;
        retain_bounded_query_cover(&mut attempt.owner.header, retained, both_covers, query_envelope.work)?;
        #[cfg(test)] query_tests::observe(attempt.owner, query_tests::Point::Query, query_envelope.work);
        compact_query_statement!(admission,query,attempt,dimensions);
        // No payload mutation or ordinary append between query and admission.
        // Controller growth is already in root.used: do not duplicate it into
        // either payload peak. Partial-resize errors use this same attempt.
        attempt.owner.header.admit_collection(admission.manifest_peak,
            admission.collection_peak, admission.apply_work)?;
        #[cfg(test)] query_tests::observe_admission(attempt.owner, admission);
        #[cfg(test)] query_tests::observe(attempt.owner, query_tests::Point::Apply, admission.apply_work);
        compact_apply_statement!(result,apply,attempt);
        if result.is_ok() { attempt.committed = true; }
        // Header controller is retained through waiting-F destruction, returned
        // error, unwind, payload drop and both map clears; never resize it down.
        result
    }
}

fn bounded_phase_inline_bytes() -> Result<usize, Error> {
    use crate::replicated_decoder::source::{BoundedCollection, QueryDimensions, AppendAdmission,
        BoundedEnvelope};
    use std::{convert::Infallible, ops::ControlFlow};
    type R<T> = Result<T, Error>;
    // Actual owner-local attempt and its borrow, phase result/admission receipt,
    // cover targets, original/controller/charge reborrows, all Try variants.
    [size_of::<CollectorAttempt<'_, BoundedCollection>>(),
        size_of::<&mut SourceCollector<BoundedCollection>>(),
        size_of::<QueryDimensions>(), size_of::<AppendAdmission>(),
        2 * size_of::<BoundedEnvelope>(), 4 * size_of::<usize>(),
        size_of::<&OriginalSourcePlan>(), size_of::<&mut OwnedExternalCharge>(),
        2 * size_of::<R<()>>(), size_of::<R<QueryDimensions>>(),
        size_of::<R<AppendAdmission>>(), size_of::<R<Infallible>>(),
        // Each recipe's mapped Result is consumed by its own Try. These are
        // phase-owned endpoints, not the plain waiting envelopes above and not
        // an allocator/import payment hidden in a payload peak.
        2 * size_of::<R<BoundedEnvelope>>(),
        2 * size_of::<ControlFlow<R<Infallible>, BoundedEnvelope>>(),
        size_of::<ControlFlow<R<Infallible>, QueryDimensions>>(),
        size_of::<ControlFlow<R<Infallible>, AppendAdmission>>(),
        size_of::<ControlFlow<R<Infallible>, ()>>()]
        .into_iter().try_fold(0usize, plus)
}

fn retain_bounded_query_cover(header: &mut SourceHeaderEntry, retained: usize,
    extra: usize, work: u64) -> Result<(), Error>
{
    if !header.controller.is_for(header.original.budget())
        || !std::ptr::eq(header.root.budget(), header.original.budget())
    { return Err(Error::Binding); }
    let target = header.controller.payload_bytes().max(plus(retained, extra)?);
    let total = plus(header.root.budget().used_bytes()
        .checked_sub(header.controller.payload_bytes()).ok_or(Error::Binding)?, target)?;
    if total > MAX_PROGRAM_BYTES { return Err(Error::Bounds); }
    header.controller.resize_payload(target).map_err(|_| Error::Bounds)?;
    // Real original-associated controller, after live cover, before callback.
    header.original.prepay_compiler_metadata(&header.controller, work).map_err(|_| Error::Bounds)?;
    header.root.budget().admit_peak(total).map_err(|_| Error::Bounds)
}

#[cfg(test)]
#[path = "source_entry_ingress_query_tests.rs"]
mod query_tests;

#[cfg(test)]
impl SourceCollector<crate::replicated_decoder::source::BoundedCollection> {
    /// Borrow the installed header's actual ledger owner and covering guards.
    pub(in crate::replicated_decoder) fn seal_census_parts_for_test(
        &self,
    ) -> (&OriginalSourcePlan, [&OwnedExternalCharge; 3]) {
        let header = &self.header;
        assert!(std::ptr::eq(header.root.budget(), header.original.budget()));
        (&header.original, [&header.controller, &header.manifest_charge, &header.collection_charge])
    }
}

#[cfg(test)]
#[path = "source_entry_ingress_append_retirement_support.rs"]
pub(in crate::replicated_decoder) mod append_retirement_support;

/// Read-only, allocation-free checkpoints around the installed seal admission.
/// Match the stable budget root, never addresses of guards moved by seal.
#[cfg(test)]
pub(in crate::replicated_decoder) mod seal_resize_probe {
    use super::*;
    use crate::original_source::authenticated_entry_witness::{native_plan_snapshot, Snapshot};
    use std::cell::RefCell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Point {
        CapacityRefused, BeforeDebit, DebitRefused, BeforeManifest, AfterManifest,
        BeforeCollection, AfterCollection, BeforePeak, AfterPeak,
        Callback, CallbackReturned,
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub struct Event {
        pub point: Point,
        pub root: usize,
        pub same_root: bool,
        original: Snapshot,
        pub payload: [usize; 2],
        pub charged: [usize; 2],
        pub used: usize,
        pub ledger: (u64, u64, bool),
        pub visits: u64,
        pub requested: usize,
        pub binding: Option<bool>,
    }
    impl Event {
        pub fn same_original_as(&self, other: &Snapshot) -> bool {
            self.original.root == other.root && self.original.ledger == other.ledger
        }
    }
    // Inline type sizes in this test compilation, not live stack or charge bytes.
    #[derive(Clone, Copy, Debug)]
    pub struct CollectLayout {
        pub build: usize,
        pub payload: usize,
        pub optional_payload: usize,
        pub payload_result: usize,
        pub collector: usize,
        pub collector_result: usize,
        pub collector_string_result: usize,
    }
    #[derive(Clone, Copy)]
    pub struct Trace {
        root: Option<usize>,
        pub events: [Option<Event>; 10],
        pub len: usize,
        pub overflow: bool,
        observe_collect_layout: bool,
        pub collect_layout: Option<(usize, CollectLayout)>,
    }
    thread_local! {
        static ACTIVE: RefCell<Option<Trace>> = const { RefCell::new(None) };
    }
    pub struct Scope(std::marker::PhantomData<std::rc::Rc<()>>);
    pub fn arm(root: usize) -> Scope {
        arm_optional(Some(root), false)
    }
    /// Bind once to the first observed header; later foreign roots are ignored.
    pub fn arm_first() -> Scope {
        arm_optional(None, false)
    }
    /// Also read the ordinary collect layout if its later admission refuses.
    pub fn arm_first_collect_layout() -> Scope {
        arm_optional(None, true)
    }
    fn arm_optional(root: Option<usize>, observe_collect_layout: bool) -> Scope {
        ACTIVE.with(|slot| {
            let mut slot = slot.borrow_mut();
            assert!(slot.is_none());
            *slot = Some(Trace {
                root, events: [None; 10], len: 0, overflow: false,
                observe_collect_layout, collect_layout: None,
            });
        });
        Scope(std::marker::PhantomData)
    }
    impl Scope {
        pub fn trace(&self) -> Trace { ACTIVE.with(|slot| slot.borrow().unwrap()) }
    }
    impl Drop for Scope {
        fn drop(&mut self) { ACTIVE.with(|slot| *slot.borrow_mut() = None); }
    }
    pub(super) fn collect_layout_checkpoint(header: &SourceHeaderEntry) -> Option<usize> {
        ACTIVE.with_borrow(|slot| {
            let trace = slot.as_ref()?;
            (trace.observe_collect_layout && !header.candidate_directory
                && trace.root == Some(header.root.budget() as *const _ as usize))
                .then_some(trace.len)
        })
    }
    pub(super) fn record_collect_layout(checkpoint: usize, layout: CollectLayout) {
        ACTIVE.with_borrow_mut(|slot| {
            let Some(trace) = slot.as_mut() else { return; };
            // Associate only with the new refusal from this admission, never
            // an earlier CapacityRefused or an event ignored as foreign.
            if trace.len == checkpoint + 1 && !trace.overflow
                && trace.events[checkpoint].is_some_and(|event|
                    event.point == Point::CapacityRefused && event.same_root)
            {
                assert!(trace.collect_layout.is_none());
                trace.collect_layout = Some((checkpoint, layout));
            }
        });
    }
    pub(super) fn record(header: &SourceHeaderEntry, point: Point, visits: u64,
        requested: usize, binding: Option<bool>)
    {
        ACTIVE.with(|slot| {
            let mut slot = slot.borrow_mut();
            let Some(trace) = slot.as_mut() else { return; };
            let root = header.root.budget() as *const _ as usize;
            if root != *trace.root.get_or_insert(root) { return; }
            let original = native_plan_snapshot(&header.original);
            let event = Event {
                point, root, original,
                same_root: std::ptr::eq(header.root.budget(), header.original.budget())
                    && [&header.controller, &header.manifest_charge, &header.collection_charge]
                        .iter().all(|guard| guard.is_for(header.root.budget())),
                payload: [header.manifest_charge.payload_bytes(), header.collection_charge.payload_bytes()],
                charged: [header.manifest_charge.charged_bytes(), header.collection_charge.charged_bytes()],
                used: header.root.budget().used_bytes(),
                ledger: original.balance.expect("header ledger available"),
                visits, requested, binding,
            };
            if trace.len == trace.events.len() { trace.overflow = true; return; }
            trace.events[trace.len] = Some(event);
            trace.len += 1;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;
    #[test]
    fn stage_t_abi_actual_header_field_projections() {
        use std::mem::{align_of, size_of};

        // Test-only witness in the real private owner: infer each actual field
        // type without constructing a header, source, token, or mirror struct.
        fn field<T>(project: fn(&RawHeaderStage) -> &T) -> ([usize; 2], fn(&RawHeaderStage) -> &T) {
            ([size_of::<T>(), align_of::<T>()], project)
        }
        let (manifest, manifest_projection) = field(|header| &header.manifest);
        let (manifest_charge, manifest_charge_projection) = field(|header| &header.manifest_charge);
        let (collection_charge, collection_charge_projection) = field(|header| &header.collection_charge);

        // These function-signature assignments check exact inferred types, not
        // merely equal sizes or alignments of potentially different types.
        let _: fn(&RawHeaderStage) -> &Manifest = manifest_projection;
        let _: fn(&RawHeaderStage) -> &OwnedExternalCharge = manifest_charge_projection;
        let _: fn(&RawHeaderStage) -> &OwnedExternalCharge = collection_charge_projection;

        let actual = [manifest, manifest_charge, collection_charge];
        let expected = [
            [size_of::<Manifest>(), align_of::<Manifest>()],
            [size_of::<OwnedExternalCharge>(), align_of::<OwnedExternalCharge>()],
            [size_of::<OwnedExternalCharge>(), align_of::<OwnedExternalCharge>()],
        ];
        assert_eq!(actual, expected);
        let actual_field_sum = actual.into_iter().try_fold(0usize,
            |sum, [bytes, _]| sum.checked_add(bytes)).unwrap();
        let literal_field_sum = size_of::<Manifest>()
            .checked_add(size_of::<OwnedExternalCharge>())
            .and_then(|sum| sum.checked_add(size_of::<OwnedExternalCharge>()))
            .unwrap();
        assert_eq!(actual_field_sum, literal_field_sum);
        // Logical field-type storage only: no offsets, physical layout theorem,
        // whole/field-sum or tuple/struct equality, runtime behavior, or fees.
        // StageT ABI vocabulary and its existing tests remain unchanged.
    }
    #[test]
    fn owned_directory_lives_through_last_escaped_paged_reader() {
        use pllm_core::public_file::{PublicFileWriter, SnapshotDirectory};
        let mut header = begin();
        let path = header.directory().path().to_path_buf();
        let counter = header.root.try_clone().unwrap();
        let bytes = pllm_core::public_file::backing_bytes().unwrap()
            + 4 * size_of::<PublicFileWriter>()
            + 1024;
        header
            .admit_collection(header.manifest_charge.payload_bytes(), bytes, 64)
            .unwrap();
        let location: Arc<dyn SnapshotDirectory> =
            Arc::clone(header.directory()) as Arc<dyn SnapshotDirectory>;
        let mut writer = PublicFileWriter::new_computed_in(4, location).unwrap();
        writer.write(&[1, 2, 3, 4]).unwrap();
        let snapshot = writer.finish().unwrap();
        let matrix = pllm_core::paged::PagedMatrix::from_public_file(
            &snapshot,
            snapshot.digest(),
            1,
            4,
            Arc::new(pllm_core::kernels::Executor::new(1, false).unwrap()),
        )
        .unwrap();
        drop(snapshot);
        drop(header);
        assert!(path.is_dir());
        let live = counter.budget().used_bytes();
        drop(matrix);
        assert!(!path.exists());
        assert!(counter.budget().used_bytes() < live);
    }
    #[test]
    fn owned_directory_setup_exact_and_one_short_precedes_factory() {
        let header = begin();
        let need =
            snapshot_directory::OwnedSnapshotDirectory::additional_bytes_for_tests().unwrap();
        let mut outside = header.root.charge_external(0).unwrap();
        let exact = MAX_PROGRAM_BYTES - header.root.budget().used_bytes() - need;
        outside.resize_payload(exact + 1).unwrap();
        let used = header.root.budget().used_bytes();
        let factories = snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
        assert!(snapshot_directory::OwnedSnapshotDirectory::create(
            &header.original,
            &header.controller,
            &header.root
        )
        .is_err());
        assert_eq!(header.root.budget().used_bytes(), used);
        assert_eq!(
            snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(),
            factories
        );
        outside.resize_payload(exact).unwrap();
        let second = snapshot_directory::OwnedSnapshotDirectory::create(
            &header.original,
            &header.controller,
            &header.root,
        )
        .unwrap();
        assert!(second.path().is_absolute());
        assert!(header.root.budget().used_bytes() <= MAX_PROGRAM_BYTES);
    }
    #[test]
    fn partial_snapshot_dies_before_collection_lease_on_ingress_failure() {
        use pllm_core::public_file::{PublicFileWriter, SnapshotDirectory};
        let header = begin();
        let directory: Arc<dyn SnapshotDirectory> =
            Arc::clone(header.directory()) as Arc<dyn SnapshotDirectory>;
        let weak = Arc::downgrade(header.directory());
        let path = directory.path().to_path_buf();
        let m = header.manifest_charge.payload_bytes();
        let collector = header
            .collect(
                m,
                pllm_core::public_file::writer_creation_bytes().unwrap() + 1024,
                64,
                |_, _| {
                    let mut writer = PublicFileWriter::new_computed_in(8, directory)
                        .map_err(|_| Error::Binding)?;
                    writer.write(&[0; 4]).map_err(|_| Error::Binding)?;
                    Ok(writer)
                },
            )
            .unwrap();
        assert!(collector
            .finish(|_, _| panic!("invalid records must fail before feed"))
            .is_err());
        assert!(weak.upgrade().is_none());
        assert!(!path.exists());
    }
    fn begin() -> SourceHeaderEntry {
        let config=br#"{"model_type":"qwen2","hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":3,"max_position_embeddings":16,"rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"rope_theta":10000.0}"#;
        let experiment=serde_json::to_vec(&serde_json::json!({"schema":"pllm.experiment.v1","name":"compact-client-owner","pipeline":{"model":{"source":"original-tiny-source"},"components":{"linear":{"component":crate::replicated_decoder::sdk::PROTOCOL,"params":{"weights":"public","range_policy":"checked","max_abs_activation":1,"storage":"compact"}}}},"deployment":{"kind":"local","root":"."},"budget":{"requests":1,"max_input_tokens":4,"max_new_tokens":2}})).unwrap();
        SourceHeaderEntry::begin(&experiment, config, 4, 2, [1; 32], [2; 32], [3; 32]).unwrap()
    }
    #[test]
    fn collection_refusal_precedes_builder_and_cannot_retry() {
        let header = begin();
        assert!(header.manifest().tensors.is_empty());
        assert!(std::ptr::eq(
            header.original().budget(),
            header.root.budget()
        ));
        let m = header.manifest_charge.payload_bytes();
        let mut collector = header.collect(m, 256, 1, |_, _| Ok(())).unwrap();
        let before = collector.header.root.budget().used_bytes();
        let called = Cell::new(false);
        assert!(collector
            .phase(m, usize::MAX, 1, |_, _, _| {
                called.set(true);
                Ok(())
            })
            .is_err());
        assert!(!called.get());
        assert_eq!(collector.header.root.budget().used_bytes(), before);
        assert!(matches!(
            collector.phase(m, 0, 0, |_, _, _| Ok(())),
            Err(Error::Retired)
        ));
    }
    #[test]
    fn empty_collected_records_never_publish_and_payload_retires_before_lease() {
        struct Observe {
            counter: OwnedBudget,
            event: Rc<Cell<Option<usize>>>,
        }
        impl Drop for Observe {
            fn drop(&mut self) {
                self.event.set(Some(self.counter.budget().used_bytes()));
            }
        }
        let header = begin();
        let counter = header.root.try_clone().unwrap();
        let event = Rc::new(Cell::new(None));
        let m = header.manifest_charge.payload_bytes();
        let collector = header
            .collect(m, 256, 1, |_, _| {
                Ok(Observe {
                    counter,
                    event: Rc::clone(&event),
                })
            })
            .unwrap();
        let live_lease = collector.header.collection_charge.charged_bytes();
        assert!(collector
            .finish(|_, _| panic!("missing records reached feed"))
            .is_err());
        assert!(event.get().unwrap() >= live_lease);
    }
}
