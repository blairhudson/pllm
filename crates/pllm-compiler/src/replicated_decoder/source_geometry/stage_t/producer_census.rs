//! Dormant producer's source-owned candidate data. No authorization follows
//! from a const, budget, charge or successfully constructed descriptor.
use super::*;
use super::whole_composition::{self as graph, Row, OwnedRow, SiteId, Payer,
    Block, ClosedBlock, SuccessorInputs, SuccessorLayout};
use graph::{OwnerId as Owner, OwnerObligation as Obligation};
use super::super::super::stage_t_header_census as header_source;
use original_source::{fixed_add, fixed_mul, fixed_sum, fixed_u64, SourceAdmission as J,
    FundedRequestSource as F, EarlyRequestCover as C, PrepaidSuccessor as Y,
    PrivatePreparedConfiguration as P, ByteIngressPhase as B};
use pllm_garble::shared_allocation::{Budget, Error as N};
use std::mem::{size_of,align_of};
type Q = OwnedExternalCharge;
type E = OwnedCharged<json::ImportedValue>;
type H = RawHeaderStage;
type O = original_source::Error;
type D = Error;
type R<T> = Result<T,D>;
type Request = pllm_models::source_work::RequestSourceLimits;
type PrepareArgs = (&'static OwnedBudget,DecoderWorkload,u64,&'static [u8],&'static [u8],
    [u8;32],[u8;32],[u8;32],&'static mut StageTOwner);

const fn layout<T>()->[usize;2]{[size_of::<T>(),align_of::<T>()]}
const fn add64(a:u64,b:u64)->u64 {match a.checked_add(b){Some(n)=>n,None=>panic!("producer control overflow")}}
pub(super) const fn add(a:Row,b:Row)->Row {
    (add64(a.0,b.0),add64(a.1,b.1),add64(a.2,b.2),fixed_add(a.3,b.3))
}
const fn times(a:Row,n:usize)->Row{
    (match a.0.checked_mul(fixed_u64(n)){Some(x)=>x,None=>panic!("K overflow")},
     match a.1.checked_mul(fixed_u64(n)){Some(x)=>x,None=>panic!("V overflow")},
     match a.2.checked_mul(fixed_u64(n)){Some(x)=>x,None=>panic!("P overflow")},fixed_mul(a.3,n))
}
pub(super) const fn work(r:Row)->u64{add64(add64(r.0,r.1),r.2)}
// Canonical model-neutral controls, through source owner's numeric-only bridge.
pub(super) type Site=original_source::StageTSourceSite;
const fn c<A,T>(id:&'static str,n:usize,en:bool)->Site{
    Site::call::<A,T>(id,n,en)
}
const fn b<T>(id:&'static str,n:usize,en:bool)->Site{Site::binding::<T>(id,n,en)}
const fn h<T>(id:&'static str,n:usize,en:bool)->Site{
    Site::branch::<T>(id,n,en)}
const fn t<T>(id:&'static str,n:usize,visits:usize,repeats:usize)->Site{
    Site::traffic::<T>(id,n,visits,repeats)}
const fn q<T,X>(id:&'static str,n:usize)->Site{
    Site::propagate::<T,X>(id,n)}
pub(super) const fn total(sites:&[Site])->Row {
    let mut out=(0,0,0,0);let mut i=0;
    while i<sites.len(){let s=sites[i];assert!(s.count>0);let mut j=0;
        while j<i{assert!(!same(s.id,sites[j].id),"duplicate producer identity");j+=1;}
        out=add(out,times(add(s.control,s.retirement),s.count));i+=1;}
    out
}
const fn same(a:&str,b:&str)->bool{let a=a.as_bytes();let b=b.as_bytes();if a.len()!=b.len(){return false;}
    let mut i=0;while i<a.len(){if a[i]!=b[i]{return false;}i+=1;}true}

// Actual item inference, never fn-pointer coercion or copied closures.
#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub(super) struct Callable {pub(super) item:[usize;2],pub(super) shared:[usize;2],pub(super) retirement:[usize;2],
    pub(super) arguments:[usize;2],pub(super) call:[usize;2],pub(super) output:[usize;2]}
const fn prepare_abi<G>(_:&G)->Callable where G:FnOnce(&'static OwnedBudget,DecoderWorkload,u64,&'static [u8],&'static [u8],
    [u8;32],[u8;32],[u8;32],&'static mut StageTOwner)->R<()>{
    Callable{item:layout::<G>(),shared:layout::<&G>(),retirement:layout::<&mut G>(),
        arguments:layout::<PrepareArgs>(),call:layout::<(G,PrepareArgs)>(),output:layout::<R<()>>()}}
pub(super) const PREPARE_ABI:Callable=prepare_abi(&super::prepare_stage_t);
type ConsumeArgs=(&'static J,P,Q,original_source::Limits,Request,&'static mut C,
    &'static mut Option<F>,&'static mut Option<Y>);
const fn consume_abi<G>(_:&G)->Callable where G:FnOnce(&'static J,P,Q,original_source::Limits,Request,
    &'static mut C,&'static mut Option<F>,&'static mut Option<Y>)->Result<(),O>{
    Callable{item:layout::<G>(),shared:layout::<&G>(),retirement:layout::<&mut G>(),
        arguments:layout::<ConsumeArgs>(),call:layout::<(G,ConsumeArgs)>(),output:layout::<Result<(),O>>()}}
// The cap-owning scope borrows the SAME instantiation selected by the caller.
// This is item evidence, not an additional charged FnOnce/forwarding call.
pub(super) const CONSUME_ABI:Callable=consume_abi(&original_source::consume_stage_t::<{super::MAX_PROGRAM_BYTES}>);
const fn charge_abi<G>(_:&G)->Callable
where G:FnOnce(&'static OwnedBudget,usize)->Result<Q,N>{
    Callable{item:layout::<G>(),shared:layout::<&G>(),retirement:layout::<&mut G>(),
        arguments:layout::<(&'static OwnedBudget,usize)>(),call:layout::<(G,(&'static OwnedBudget,usize))>(),output:layout::<Result<Q,N>>()}}
const fn peak_abi<G>(_:&G)->Callable
where G:FnOnce(&'static Budget,usize)->Result<(),N>{
    Callable{item:layout::<G>(),shared:layout::<&G>(),retirement:layout::<&mut G>(),
        arguments:layout::<(&'static Budget,usize)>(),call:layout::<(G,(&'static Budget,usize))>(),output:layout::<Result<(),N>>()}}
const fn convert_abi<G>(_:&G)->Callable
where G:FnOnce(u64)->Result<usize,std::num::TryFromIntError>{
    Callable{item:layout::<G>(),shared:layout::<&G>(),retirement:layout::<&mut G>(),arguments:layout::<(u64,)>(),
        call:layout::<(G,(u64,))>(),output:layout::<Result<usize,std::num::TryFromIntError>>()}}
pub(super) const CHARGE_ABI:Callable=charge_abi(&OwnedBudget::charge_external);
pub(super) const PEAK_ABI:Callable=peak_abi(&Budget::admit_peak);
pub(super) const CONVERT_ABI:Callable=convert_abi(&usize::try_from);
const fn map_sites<T,X,G>(f:&G,n:usize)->[Site;7] where G:FnOnce(X)->D {
    let _=f;[c::<(Result<T,X>,G),R<T>>("map.adapter",n,true),
        c::<(G,(X,)),D>("map.item.call",n,true),c::<(X,),D>("map.body",n,true),
        b::<G>("map.item",n,false),b::<D>("map.Error",n,true),
        // Actual stage_t_bounds/stage_t_binding helper return, not adapter C.
        t::<D>("map.Error.return",2,0,n),q::<T,D>("map.?",n)]}
pub(super) const MAP_Q:[Site;7]=map_sites::<Q,N,_>(&stage_t_bounds::<N>,1);
pub(super) const MAP_PEAK:[Site;7]=map_sites::<(),N,_>(&stage_t_bounds::<N>,1);
pub(super) const MAP_CONVERT:[Site;7]=map_sites::<usize,std::num::TryFromIntError,_>(&stage_t_bounds::<std::num::TryFromIntError>,2);
pub(super) const MAP_J:[Site;7]=map_sites::<J,O,_>(&stage_t_binding::<O>,1);
pub(super) const MAP_B:[Site;7]=map_sites::<B,O,_>(&stage_t_binding::<O>,1);
pub(super) const MAP_BYTES:[Site;7]=map_sites::<usize,O,_>(&stage_t_binding::<O>,1);
pub(super) const MAP_E:[Site;7]=map_sites::<E,O,_>(&stage_t_binding::<O>,1);
pub(super) const MAP_P:[Site;7]=map_sites::<P,O,_>(&stage_t_binding::<O>,1);
pub(super) const MAP_C:[Site;7]=map_sites::<C,O,_>(&stage_t_binding::<O>,1);
pub(super) const MAP_CONSUME:[Site;7]=map_sites::<(),O,_>(&stage_t_binding::<O>,1);

// T00 entry, vacant and all nine disjoint occupied slots. Terminal acquisition
// precedes both phase tests. Conservative INITIAL inclusion is not prior payment.
pub(super) const T00:&[Site]=&[
    c::<(),StageTOwner>("vacant.entry",1,false), c::<(),StageSOwner>("vacant.S",1,false),
    b::<Option<H>>("vacant.header",1,true),b::<Option<E>>("vacant.experiment",1,true),
    b::<Option<Y>>("vacant.successor",1,true),b::<StageTPhase>("vacant.phase",1,true),
    b::<StageTOwner>("vacant.aggregate",1,false),t::<StageTOwner>("vacant.return",2,0,1),
    c::<PrepareArgs,R<()>>("prepare.entry",1,true),
    c::<(&OwnedBudget,usize),Result<Q,N>>("terminal.charge",1,true),b::<Q>("terminal",1,false),
    h::<StageTPhase>("outer.Fresh",1,true),h::<StageSPhase>("inner.Fresh",1,true),
    c::<(&Option<J>,),bool>("admission.is_some",1,false),c::<(&Option<F>,),bool>("source.is_some",1,false),
    c::<(&Option<C>,),bool>("cover.is_some",1,false),c::<(&Option<Q>,),bool>("charge.is_some",3,false),
    c::<(&Option<H>,),bool>("header.is_some",1,false),c::<(&Option<E>,),bool>("experiment.is_some",1,false),
    c::<(&Option<Y>,),bool>("successor.is_some",1,false),
    h::<bool>("entry.or",11,false), b::<D>("entry.Binding",1,true),c::<(D,),R<()>>("entry.Err",1,true),
    t::<R<()>>("entry.return",2,0,1),b::<Option<Q>>("terminal.Some",1,true),t::<Option<Q>>("terminal.install",1,1,1),
    b::<StageTPhase>("outer.Entered",1,true),t::<StageTPhase>("outer.phase.store",1,1,1),
    b::<StageSPhase>("inner.Entered",1,true),t::<StageSPhase>("inner.phase.store",1,1,1),
];
pub(super) const T01:&[Site]=&[
    c::<(&OwnedBudget,usize),Result<Q,N>>("root.attempt.charge",2,true),
    b::<Option<Q>>("charges.Some",2,true),t::<Option<Q>>("charges.install",1,1,2),
    c::<(&mut Option<Q>,),Option<Q>>("charges.take",2,true),h::<Option<Q>>("charges.match",2,true),
    b::<Q>("charge.pattern",2,false),b::<Q>("charge.binding",2,false),
    b::<D>("charges.Binding",2,true),c::<(D,),R<()>>("charges.Err",2,true),t::<R<()>>("charges.return",2,0,2),
    // new_stage_t C is owned by original source, not repeated here.
    t::<(Q,DecoderWorkload,u64)>("constructor.forward",1,0,1),
    b::<Option<J>>("admission.Some",1,true),t::<Option<J>>("admission.install",1,1,1),
    c::<(&mut Option<J>,),Option<&mut J>>("admission.as_mut",1,true),h::<Option<&mut J>>("admission.match",1,true),
    b::<&mut J>("admission.pattern",1,false),b::<&mut J>("admission.loan",1,false),
    c::<(&Option<Q>,),Option<&Q>>("terminal.as_ref",1,true),h::<Option<&Q>>("terminal.match",1,true),
    b::<&Q>("terminal.pattern",1,false),b::<&Q>("terminal.loan",1,false),
    b::<D>("loans.Binding",2,true),c::<(D,),R<()>>("loans.Err",2,true),t::<R<()>>("loans.return",2,0,2),
];
pub(super) const T02:&[Site]=&[
    c::<(&mut J,Q,&Q),Result<B,O>>("ingress.reserve",1,true),b::<B>("phase",1,false),
    c::<(&B,&J,&Q),Result<usize,O>>("ingress.queries",2,true),b::<usize>("bytes",2,false),
    c::<(&OwnedBudget,usize),Result<Q,N>>("ingress.working",2,true),b::<Q>("working",2,false),
    c::<(&mut B,&J,&OwnedBudget,&Q,&[u8],Q),Result<E,O>>("import.experiment",1,true),
    b::<E>("experiment",1,false),b::<Option<E>>("experiment.Some",1,true),t::<Option<E>>("experiment.install",1,1,1),
    c::<(B,&J,&OwnedBudget,&Q,&[u8],Q),Result<P,O>>("acquire.configuration",1,true),b::<P>("prepared",1,false),
    c::<(&Option<E>,),Option<&E>>("experiment.as_ref",1,true),h::<Option<&E>>("experiment.match",1,true),
    b::<&E>("experiment.pattern",1,false),b::<&E>("experiment.loan",1,false),
    b::<D>("experiment.Binding",1,true),c::<(D,),R<()>>("experiment.Err",1,true),t::<R<()>>("experiment.return",2,0,1),
    b::<Option<&E>>("bootstrap.policy.None",1,true), // evaluated caller operand, not the C tuple or resident Some(E)
    c::<(&E,&P,Option<&E>,DecoderWorkload),R<(original_source::Limits,SourceStorage)>>("bootstrap.policy",1,true),
    q::<(original_source::Limits,SourceStorage),D>("policy.?",1),b::<original_source::Limits>("limits",1,false),
    b::<SourceStorage>("storage",1,true),h::<SourceStorage>("Compact",1,true),
    b::<D>("storage.Binding",1,true),c::<(D,),R<()>>("storage.Err",1,true),t::<R<()>>("storage.return",2,0,1),
];
pub(super) const T03:&[Site]=&[
    b::<[u8;32]>("zero.identity",3,false),t::<[u8;32]>("identity.reads",2,1,3),
    h::<bool>("identity.or",3,false),h::<u64>("batch.one",1,false),
    b::<D>("Binding",2,true),c::<(D,),R<()>>("Err",2,true),t::<R<()>>("return",2,0,2),
    c::<(u64,),Result<usize,std::num::TryFromIntError>>("usize.convert",2,true),b::<usize>("rows.outputs",2,false),
];
pub(super) const T04:&[Site]=&[
    c::<(&OwnedBudget,usize),Result<Q,N>>("header.charges",2,true),b::<Q>("header.guards",2,false),
    c::<(&OwnedBudget,),&Budget>("budget",2,false),c::<(&Budget,),usize>("used_bytes",1,false),b::<usize>("used",1,false),
    h::<usize>("program.cap",1,false),b::<D>("Bounds",1,true),c::<(D,),R<()>>("Err",1,true),t::<R<()>>("return",2,0,1),
    c::<(&Budget,usize),Result<(),N>>("admit_peak",1,true),
];
pub(super) const T05:&[Site]=&[
    c::<(u64,),R<Request>>("request.limits",1,true),q::<Request,D>("request.?",1),b::<Request>("request",1,false),
    c::<(&J,&P,original_source::Limits,Request),Result<usize,O>>("bootstrap.query",1,true),b::<usize>("bootstrap.bytes",1,false),
    c::<(usize,usize),Option<usize>>("token.child.checked_add",1,true),
    b::<D>("token.child.Bounds.operand",1,true), // stage_t.rs token-child ok_or
    c::<(Option<usize>,D),R<usize>>("token.child.ok_or",1,true),q::<usize,D>("token.child.?",1),b::<usize>("bytes",1,false),
    c::<(&OwnedBudget,usize),Result<Q,N>>("working.charge",1,true),b::<Q>("working",1,false),
    c::<(&J,&P,&mut Q),Result<C,O>>("reserve.cover",1,true),b::<Option<C>>("cover.Some",1,true),t::<Option<C>>("cover.install",1,1,1),
];
pub(super) const T05P:&[Site]=&[
    c::<(&OwnedBudget,),&Budget>("budget",2,false),c::<(&Budget,),usize>("used_bytes",1,false),
    c::<(usize,usize),Option<usize>>("copy.checked_add",1,true),
    b::<D>("copy.Bounds.operand",1,true), // eager ok_or, NOT program-cap refusal
    c::<(Option<usize>,D),R<usize>>("copy.ok_or",1,true),
    q::<usize,D>("copy.?",1),b::<usize>("peak",1,false),h::<usize>("program.cap",1,false),
    b::<D>("Bounds",1,true),c::<(D,),R<()>>("Err",1,true),t::<R<()>>("return",2,0,1),
    c::<(&Budget,usize),Result<(),N>>("admit_peak",1,true),
];
pub(super) const T06:&[Site]=&[
    c::<(&Option<J>,),Option<&J>>("admission.as_ref",1,true),h::<Option<&J>>("admission.match",1,true),
    b::<&J>("admission.pattern",1,false),b::<&J>("admission.loan",1,false),
    c::<(&mut Option<C>,),Option<&mut C>>("cover.as_mut",1,true),h::<Option<&mut C>>("cover.match",1,true),
    b::<&mut C>("cover.pattern",1,false),b::<&mut C>("cover.loan",1,false),
    b::<D>("Binding",2,true),c::<(D,),R<()>>("Err",2,true),t::<R<()>>("return",2,0,2),
    // Original consume owns C; map/Try remain INITIAL even after its debit.
    t::<(&J,P,Q,original_source::Limits,Request,&mut C,&mut Option<F>,&mut Option<Y>)>("consume.forward",1,0,1),
];
pub(super) const HEADER_CALLER_SITES:&[Site]=&[
    c::<(&Option<F>,),Option<&F>>("source.as_ref",1,true),h::<Option<&F>>("source.match",1,true),
    b::<&F>("source.pattern",1,false),b::<&F>("source.loan",1,false),
    c::<(&Option<E>,),Option<&E>>("experiment.as_ref",1,true),h::<Option<&E>>("experiment.match",1,true),
    b::<&E>("experiment.pattern",1,false),b::<&E>("experiment.loan",1,false),
    b::<D>("Binding",2,true),c::<(D,),R<()>>("Err",2,true),t::<R<()>>("return",2,0,2),
    t::<(&J,&F,&E,&OwnedBudget,usize,usize,[u8;32],[u8;32],[u8;32],Q,Q)>("header.forward",1,0,1),
    q::<H,D>("header.?",1),
];
pub(super) const T10:&[Site]=&[
    b::<H>("header.receive",1,false),b::<Option<H>>("header.Some",1,true),t::<Option<H>>("header.install",1,1,1),
    // finish C and receiver are FinishInitial(1), not another call row here.
    t::<R<()>>("finish.forward.return",2,0,1),
];
// T13 local cells only. H/Manifest/Q native deep endpoints already in T09;
// Y.root/charge dispatch only once here, not once per alternative failure path.
pub(super) const RETIRE_I:&[Site]=&[
    c::<(&mut StageTOwner,),()>("outer.logical.entry",1,false),
    c::<(&mut Q,),()>("uninstalled.header.guards",2,false),
    c::<(&mut P,),()>("prepared.failure.dispatch",1,false),
    c::<(&mut Option<H>,),()>("resident.header.Option",1,true),
    c::<(&mut Option<E>,),()>("resident.experiment.Option",1,true),
    c::<(&mut StageTPhase,),()>("resident.phase",1,true),
    c::<(&mut StageSOwner,),()>("resident.initial.dispatch",1,false),
];
pub(super) const RETIRE_C:&[Site]=&[
    c::<(&mut Option<Q>,),()>("local.token.Option",1,true),
    c::<(&mut Option<F>,),()>("installed.source.Option",1,true),
    c::<(&mut Option<Y>,),()>("resident.token.Option",1,true),
    c::<(&mut Y,),()>("token.entry",1,false),
    // Root dispatch is supplied by its actual private owner, not a mirror type.
    c::<(&mut bool,),()>("token.spent",1,false),c::<(&mut Q,),()>("token.charge.dispatch",1,false),
    c::<(&mut F,),()>("returned.source.dispatch",1,false),
];

pub(super) const HEADER_CALLER:Row=total(HEADER_CALLER_SITES);
const fn group(id:SiteId,payer:Payer,r:Row)->OwnedRow{OwnedRow{id,payer,row:r}}
const fn issuer(which:&str,complete:bool)->Row{
    let data=original_source::STAGE_T_ISSUER_SOURCE;let mut i=0;
    while i<data.groups.len(){let (name,payer,r)=data.groups[i];if same(name,which){assert!(payer==complete);return r;}i+=1;}
    panic!("missing actual issuer source group")
}
const fn maps(which:u8)->Row{match which {
    0=>total(&MAP_Q),1=>total(&MAP_PEAK),2=>total(&MAP_CONVERT),3=>total(&MAP_J),4=>total(&MAP_B),
    5=>total(&MAP_BYTES),6=>total(&MAP_E),7=>total(&MAP_P),8=>total(&MAP_C),9=>total(&MAP_CONSUME),
    _=>panic!("missing actual mapper")}}
pub(super) const CANONICAL_ROWS:[OwnedRow;24]=[
    group(SiteId::T00,Payer::Initial,add(total(T00),maps(0))),
    group(SiteId::T01,Payer::Initial,add(total(T01),add(times(maps(0),2),add(issuer("accepted.seed",false),add(issuer("constructor",false),maps(3)))))),
    group(SiteId::ExternalEntry,Payer::External,(0,0,0,0)),
    group(SiteId::T02,Payer::Initial,add(total(T02),add(times(maps(0),2),add(maps(4),add(times(maps(5),2),add(maps(6),maps(7))))))),
    group(SiteId::T03,Payer::Initial,add(total(T03),maps(2))),
    group(SiteId::T04,Payer::Initial,add(total(T04),add(times(maps(0),2),maps(1)))),
    group(SiteId::T05,Payer::Initial,add(total(T05),add(maps(0),add(maps(5),maps(8))))),
    group(SiteId::T05P,Payer::Initial,add(total(T05P),maps(1))),
    group(SiteId::T06,Payer::Initial,add(total(T06),add(maps(9),add(issuer("consume.initial",false),issuer("debit",false))))),
    group(SiteId::T07,Payer::Complete,add(issuer("split",true),issuer("model.caller",true))),
    group(SiteId::T07P,Payer::Initial,issuer("copy.peak",false)),
    group(SiteId::T08,Payer::Complete,issuer("mint",true)),
    group(SiteId::T10Receive,Payer::Initial,total(&[T10[0],T10[1],T10[2]])),
    group(SiteId::T10Return,Payer::Initial,total(&[T10[3]])),
    group(SiteId::RetirementInitial(1),Payer::Initial,total(&[RETIRE_I[0]])),
    group(SiteId::RetirementInitial(2),Payer::Initial,total(&[RETIRE_I[1]])),
    group(SiteId::RetirementInitial(3),Payer::Initial,total(&[RETIRE_I[2]])),
    group(SiteId::RetirementInitial(4),Payer::Initial,total(&[RETIRE_I[3]])),
    group(SiteId::RetirementInitial(5),Payer::Initial,total(&[RETIRE_I[4],RETIRE_I[5],RETIRE_I[6]])),
    group(SiteId::RetirementComplete(1),Payer::Complete,total(&[RETIRE_C[0]])),
    group(SiteId::RetirementComplete(2),Payer::Complete,total(&[RETIRE_C[1]])),
    group(SiteId::RetirementComplete(3),Payer::Complete,add(
        total(&[RETIRE_C[2],RETIRE_C[3],RETIRE_C[4],RETIRE_C[5]]),original_source::STAGE_T_ISSUER_SOURCE.token_root_dispatch)),
    // Source dispatch is distinct from alias T13C4 (SP11's borrowed locals).
    group(SiteId::RetirementComplete(4),Payer::Complete,total(&[RETIRE_C[6]])),
    group(SiteId::InheritedCleanup,Payer::Inherited,(0,0,0,0)),
];

const fn payer_key(payer:Payer)->u8{match payer{Payer::Initial=>0,Payer::Complete=>1,Payer::Inherited=>2,Payer::External=>3}}
// Exact source occurrence domain, independent of byte layout or enum equality.
// Match-only keys work in Rust 1.85.1 const evaluation; no const PartialEq.
const fn canonical_key(id:SiteId)->(u32,u8){match id{
    SiteId::T00=>(0,0),SiteId::T01=>(1,0),SiteId::ExternalEntry=>(2,3),
    SiteId::T02=>(3,0),SiteId::T03=>(4,0),SiteId::T04=>(5,0),SiteId::T05=>(6,0),SiteId::T05P=>(7,0),
    SiteId::T06=>(8,0),SiteId::T07=>(9,1),SiteId::T07P=>(10,0),SiteId::T08=>(11,1),
    SiteId::T10Receive=>(12,0),SiteId::T10Return=>(13,0),
    SiteId::RetirementInitial(1..=5)=>(14+match id{SiteId::RetirementInitial(n)=>n as u32-1,_=>panic!("initial key")},0),
    SiteId::RetirementComplete(1..=4)=>(19+match id{SiteId::RetirementComplete(n)=>n as u32-1,_=>panic!("complete key")},1),
    SiteId::InheritedCleanup=>(23,2),_=>panic!("unknown canonical source identity")}}
pub(super) const fn validate_canonical(rows:&[OwnedRow]){
    assert!(rows.len()==24,"missing/extra canonical source occurrence");
    let mut seen=0u32;let mut i=0;while i<rows.len(){let (key,payer)=canonical_key(rows[i].id);
        assert!(payer_key(rows[i].payer)==payer,"wrong canonical payer");let bit=1u32<<key;
        assert!(seen&bit==0,"duplicate canonical source occurrence");
        assert!(key as usize==i,"canonical source order differs from runtime blocks");seen|=bit;i+=1;}
    assert!(seen==(1u32<<24)-1,"missing canonical source identity");
}
pub(super) const fn fold(rows:&[OwnedRow],payer:Payer)->Row{
    validate_canonical(rows);
    let mut result=(0,0,0,0);let mut i=0;
    while i<rows.len(){let r=rows[i];
        if matches!((r.payer,payer),(Payer::Initial,Payer::Initial)|(Payer::Complete,Payer::Complete)){result=add(result,r.row);}i+=1;}
    let header=graph::header_source_rows();i=0;while i<header.len(){if matches!(payer,Payer::Initial){result=add(result,header[i].row);}i+=1;}
    if matches!(payer,Payer::Initial){result=add(result,HEADER_CALLER);}
    let finish=super::finish_census::whole_composition_descriptor();i=0;
    while i<finish.rows.len(){let r=finish.rows[i];if matches!((r.payer,payer),(Payer::Initial,Payer::Initial)|(Payer::Complete,Payer::Complete)){result=add(result,r.row);}i+=1;}
    result
}
pub(super) const INITIAL:Row=fold(&CANONICAL_ROWS,Payer::Initial);
pub(super) const COMPLETE:Row=fold(&CANONICAL_ROWS,Payer::Complete);
pub(crate) const T_INITIAL_SEED:u64=add64(original_source::STAGE_S_INITIAL_SEED,work(INITIAL));
pub(crate) const T_SUCCESSOR_COMPLETE:u64=work(COMPLETE);
pub(super) const fn token_payload(whole:usize,fields:usize,stack:usize)->usize{fixed_sum(&[whole,fields,stack])}
pub(super) const fn token_child(payload:usize,metadata:usize)->usize{fixed_add(payload,metadata)}
pub(super) const fn terminal_payload(base:usize,whole:usize,fields:usize,args:usize,i:usize,c:usize)->usize{
    fixed_sum(&[base,whole,fields,args,i,c])}
pub(super) const fn manifest_payload(manifest:usize,schema:usize,copy:usize,floor:usize)->usize{
    let n=fixed_sum(&[manifest,schema,copy]);if n>floor{n}else{floor}}
pub(crate) const T_TOKEN_PAYLOAD:usize=token_payload(size_of::<Y>(),original_source::stage_t_abi::Y_FIELDS,COMPLETE.3);
pub(crate) const T_TOKEN_CHILD:usize=token_child(T_TOKEN_PAYLOAD,size_of::<Q>());
pub(crate) const T_TERMINAL_PAYLOAD:usize=terminal_payload(super::super::bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD,
    abi::T[0],abi::T_FIELDS,PREPARE_ABI.arguments[0],INITIAL.3,COMPLETE.3);

const fn initial_stock_without_header() -> usize {
    validate_canonical(&CANONICAL_ROWS);
    let mut stock=HEADER_CALLER.3;
    let mut i=0;
    while i<CANONICAL_ROWS.len() {
        let r=CANONICAL_ROWS[i];
        if matches!(r.payer,Payer::Initial) {stock=fixed_add(stock,r.row.3);}
        i+=1;
    }
    let finish=super::finish_census::whole_composition_descriptor();
    i=0;
    while i<finish.rows.len() {
        let r=finish.rows[i];
        if matches!(r.payer,Payer::Initial) {stock=fixed_add(stock,r.row.3);}
        i+=1;
    }
    stock
}

// Nominal producer-only candidate. prepare_stage_t retains the exact result of
// import_experiment and later borrows it through the bridge without replacement.
// No first payment, settled backing or aggregate fit follows from this stock.
pub(super) const T_EXPERIMENT_BOUNDED_TERMINAL_PAYLOAD:usize={
    let header=header_source::experiment_header_stock(original_source::IMPORTED_EXPERIMENT_OBJECT_BOUND);
    let local=initial_stock_without_header();
    let full=header_source::COMPOSITION_SOURCE;
    assert!(fixed_sum(&[local,full.t09.3,full.t09p.3])==INITIAL.3);
    let initial=fixed_sum(&[local,header.t09_nonlookup,header.lookup,header.t09p]);
    terminal_payload(super::super::bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD,
        abi::T[0],abi::T_FIELDS,PREPARE_ABI.arguments[0],initial,COMPLETE.3)
};

pub(crate) const COPY_WINDOW:usize=header_source::COMPOSITION_SOURCE.config_max;
pub(crate) const MANIFEST_PAYLOAD:usize={let h=header_source::COMPOSITION_SOURCE;
    manifest_payload(h.manifest,h.schema_length,COPY_WINDOW,h.manifest_floor)};
pub(crate) const COLLECTION_PAYLOAD:usize=0; // actual empty header collection

// Production-shaped dormant assembly; intentionally not registered into the
// compositor's current_source_inputs. Missing deep backing is not forged closed.
pub(super) fn source_inputs<'a>(header:&'a graph::HeaderAssembly)->SuccessorInputs<'a>{
    let rows=&CANONICAL_ROWS;let header_layout=header_source::COMPOSITION_SOURCE;
    let local=|start:usize,end:usize,obligations:&'static [Obligation]|ClosedBlock{rows:&rows[start..end],aliases:&[],obligations,open_backing:&[]};
    SuccessorInputs{blocks:[Block::Closed(local(0,3,ENTRY_OWNERS)),Block::Closed(local(3,5,EXPERIMENT_OWNERS)),Block::Closed(local(5,6,HEADER_GUARD_OWNERS)),
        Block::Closed(local(6,8,WORKING_OWNERS)),Block::Closed(local(8,9,DEBIT_OWNERS)),Block::Closed(local(9,11,SPLIT_OWNERS)),Block::Closed(local(11,12,MINT_OWNERS)),
        Block::Closed(header.descriptor()),Block::Closed(local(12,14,RETURN_OWNERS)),
        Block::Closed(super::finish_census::whole_composition_descriptor()),Block::Closed(local(14,23,RESIDENT_OWNERS)),
        Block::Closed(ClosedBlock{rows:&rows[23..24],aliases:&[],obligations:INHERITED_OWNERS,
            open_backing:&[Owner::InheritedReturnedSource]})],
        layout:SuccessorLayout{whole_t:Some(abi::T[0]),t_fields:Some(abi::T_FIELDS),whole_token:Some(size_of::<Y>()),
            token_fields:Some(original_source::stage_t_abi::Y_FIELDS),prepare_args:Some(PREPARE_ABI.arguments[0]),charge:Some(size_of::<Q>()),
            config_max:Some(COPY_WINDOW),schema_length:Some(header_layout.schema_length),manifest:Some(header_layout.manifest),manifest_floor:Some(header_layout.manifest_floor)},
        inherited:Some(INHERITED_CONTRACT)}
}

const fn own(owner:Owner,acquisition:SiteId,retirement:SiteId,payer:Payer)->Obligation{
    Obligation{owner,acquisition,retirement,payer}}
const ENTRY_OWNERS:&[Obligation]=&[
    own(Owner::CallerCreation,SiteId::T00,SiteId::RetirementInitial(1),Payer::Initial),
    own(Owner::CallerRefusal,SiteId::T01,SiteId::RetirementInitial(1),Payer::Initial),
    own(Owner::CallerUnwind,SiteId::T00,SiteId::RetirementInitial(1),Payer::Initial)];
const EXPERIMENT_OWNERS:&[Obligation]=&[
    own(Owner::ExperimentInstall,SiteId::T02,SiteId::RetirementInitial(5),Payer::Initial),
    own(Owner::ExperimentLoan,SiteId::T03,SiteId::RetirementInitial(5),Payer::Initial)];
const HEADER_GUARD_OWNERS:&[Obligation]=&[
    own(Owner::HeaderGuardRefusal,SiteId::T04,SiteId::RetirementInitial(2),Payer::Initial),
    own(Owner::HeaderGuardUnwind,SiteId::T04,SiteId::RetirementInitial(2),Payer::Initial)];
const WORKING_OWNERS:&[Obligation]=&[
    own(Owner::WorkingRefusal,SiteId::T05,SiteId::RetirementInitial(2),Payer::Initial),
    own(Owner::CoverRefusal,SiteId::T05,SiteId::RetirementInitial(2),Payer::Initial)];
const DEBIT_OWNERS:&[Obligation]=&[
    own(Owner::PreparedRefusal,SiteId::T06,SiteId::RetirementInitial(3),Payer::Initial),
    own(Owner::DebitRefusal,SiteId::T06,SiteId::RetirementInitial(3),Payer::Initial)];
const SPLIT_OWNERS:&[Obligation]=&[
    own(Owner::TokenLocalRefusal,SiteId::T07,SiteId::RetirementComplete(1),Payer::Complete),
    own(Owner::QuoteRefusal,SiteId::T07,SiteId::RetirementComplete(2),Payer::Complete),
    own(Owner::ConstructReturnedFailure,SiteId::T07,SiteId::RetirementComplete(2),Payer::Complete)];
const MINT_OWNERS:&[Obligation]=&[
    own(Owner::PostInstallPremintRefusal,SiteId::T08,SiteId::RetirementComplete(2),Payer::Complete),
    own(Owner::TokenMintSuccess,SiteId::T08,SiteId::RetirementComplete(3),Payer::Complete),
    own(Owner::TokenMintUnwind,SiteId::T08,SiteId::RetirementComplete(3),Payer::Complete)];
const RETURN_OWNERS:&[Obligation]=&[
    own(Owner::HeaderInstall,SiteId::T10Receive,SiteId::RetirementInitial(4),Payer::Initial),
    own(Owner::ProducerReturn,SiteId::T10Return,SiteId::RetirementInitial(1),Payer::Initial)];
const RESIDENT_OWNERS:&[Obligation]=&[
    own(Owner::FinalHeader,SiteId::T10Receive,SiteId::RetirementInitial(4),Payer::Initial),
    own(Owner::FinalExperiment,SiteId::T02,SiteId::RetirementInitial(5),Payer::Initial),
    own(Owner::FinalTokenRootBeforeCharge,SiteId::T08,SiteId::RetirementComplete(3),Payer::Complete),
    own(Owner::FinalPhase,SiteId::T01,SiteId::RetirementInitial(5),Payer::Initial),
    own(Owner::FinalSAdmissionSourceBeforeCoverTerminal,SiteId::T07,SiteId::RetirementInitial(5),Payer::Initial),
    own(Owner::FinalOuter,SiteId::T00,SiteId::RetirementInitial(1),Payer::Initial),
    own(Owner::FinalResidentUnwind,SiteId::T00,SiteId::RetirementInitial(1),Payer::Initial)];
const INHERITED_OWNERS:&[Obligation]=&[
    own(Owner::InheritedPrepared,SiteId::InheritedCleanup,SiteId::InheritedCleanup,Payer::Inherited),
    own(Owner::InheritedQuote,SiteId::InheritedCleanup,SiteId::InheritedCleanup,Payer::Inherited),
    // Ultimate returned-source/root holder is not yet supplied. Do not forge
    // this owner solely to turn the compositor's Missing result into success.
    own(Owner::InheritedImport,SiteId::InheritedCleanup,SiteId::InheritedCleanup,Payer::Inherited)];
const INHERITED_CONTRACT:graph::InheritedContract<'static>=graph::InheritedContract{
    seed:original_source::STAGE_S_INITIAL_SEED,
    terminal:super::super::bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD,
    shared_bodies:&[graph::InheritedBody::BootstrapQuery,graph::InheritedBody::Cover,graph::InheritedBody::Quote,
        graph::InheritedBody::Resources,graph::InheritedBody::Construct,graph::InheritedBody::ImportCleanup]};

// Explicit inherited owner attachments, not six enum memberships or receipts.
// Constants are selected from their actual source owner in this compilation unit.
pub(super) const INHERITED:&[(&str,&str,u64,&str,&str,&str)]=&[
    ("BootstrapQuery","define_request_bootstrap!(request_bootstrap_bytes_bounded,bootstrap_bytes_bounded,BOUNDED_QUERY_WORK)",
        original_source::BOUNDED_QUERY_WORK,"T05: identity then debit before metadata query/additions",
        "early root floor; no prospective working-child credit; failure retains metadata-only entry",
        "admission/root retained through returned result/Try and outer refusal/unwind"),
    ("Cover","define_request_cover!(reserve_request_cover_bounded,BOUNDED_RESERVE_WORK); native split_owned unchanged",
        original_source::BOUNDED_RESERVE_WORK,"T05: debit before counter check/split",
        "root holds prospective child; native metadata-inclusive transfer; failed debit/counter/split retains root",
        "real non-Clone cover outside consume through quote/construct/error/unwind; no same-budget root inference"),
    ("Quote","define_quote_prepared_request!(quote_prepared_request_bounded,bootstrap_bytes_bounded,quote_on_root_mode_bounded,BOUNDED_BODY_WORK)",
        original_source::BOUNDED_BODY_WORK,"T07: body debit; first/remainder Models payments before grant; JsonPayment::Prepaid",
        "actual cover/working floors before reliance; existing source/working/attempt declaration order; abandonment burns attempt",
        "quote consumed by construct or retired on resources/peak refusal; cover survives all outcomes"),
    ("Resources","define_early_request_resources!(resources_bounded,BOUNDED_EXPOSE_WORK)",
        original_source::BOUNDED_EXPOSE_WORK,"T07: each call debits then updates BOTH prepaid_work snapshots before resources",
        "mutable quote owns source/grant/attempt and borrows cover; checked arithmetic may fail after debit",
        "local aggregate replacement/copy/cap/peak before construct; scalar neither backing nor permission"),
    ("Construct","EarlyRequestQuote::construct_bounded -> SourceQuote::construct_bounded -> build_plan_bounded -> install_bounded",
        original_source::BOUNDED_BODY_WORK,"T07: existing fixed controls and separately prepaid Models second-pass/factory/census, no new debit",
        "aggregate resize before destructure; native inline admission before actual callback; failure slot/cover survive working consumption",
        "refused configured before request before controller; successful SAME original root installed; opaque inherited F qualified, not guessed"),
    ("ImportCleanup","byte_ingress phase/query/import_experiment/acquire_configuration; JSON quote/construct/ImportedValue; original configuration/attempt/admission",
        original_source::STAGE_S_INITIAL_SEED,"T02 two query/import paths: FIRST_VISITS, per-query, body+byte and JSON existing distinct payments; policy separate",
        "terminal/admission outside consuming operation; partial frames/values/buffers before raw guard; payload before Q",
        "retained owned E in T until resident retirement, borrowed E loans retire reference only; ultimate Context/backing OPEN"),
];
pub(super) const OPEN:&[&str]=&["EXTERNAL_FIRST_PAYMENT","FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP",
    "INHERITED_PAYMENT_BACKING_ATTACHMENT","AGGREGATE_FIT","CLAIM_QUERY_TRANSPORT"];

pub(super) const FRONTIERS:&[(&str,&str,&str,&str)]=&[
    ("T04","after real manifest and collection Q reservations; before either header child",
        "used <= MAX_PROGRAM_BYTES; admit_peak(used)","actual header guards and terminal/root/admission/attempt/experiment/prepared remain resident"),
    ("T05P","after request cover split and original working plus token-child reservation",
        "used.checked_add(COPY_WINDOW) <= MAX_PROGRAM_BYTES; admit_peak(peak)","real working residual, cover and header guards retained; overflow/refusal no prospective credits"),
    ("T07P","after COMPLETE and token split; resources queried; bootstrap is the REAL residual charged_bytes",
        "used.checked_sub(bootstrap).checked_add(replacement).checked_add(COPY_WINDOW); cap; admit_peak before construct",
        "actual local Some(Q), bounded quote and outer cover survive resources/peak refusal and unwind"),
    ("T09P","accepted header body/bridge checked peak at actual invocation",
        "canonical COMPOSITION_SOURCE.t09p once; existing header native copy/inline admission unchanged",
        "outer terminal/cover/experiment/F/Y retain custody across header return/error/unwind and finish/spend"),
];
pub(super) const DEPENDENCIES:&[(&str,&[&str])]=&[
    ("local rows",&["actual types/items/layouts","source multiplicities","mutable retirement cells"]),
    ("INITIAL",&["S base","unique I source rows","header I once","finish I once"]),
    ("COMPLETE",&["unique C source rows","finish C once","spend once"]),
    ("token payload",&["whole Y","nominal Y fields","COMPLETE.S"]),
    ("terminal payload",&["S terminal","whole T","nominal T fields","actual PrepareArgs","INITIAL.S","COMPLETE.S"]),
    ("mint",&["real same-attempt COMPLETE debit","real token split","bounded installed F","three Arc bindings","epoch zero","original Budget"]),
];
pub(super) const RESIDENT_ENDPOINTS:&[(&str,usize,&str,&str)]=&[
    ("header",0,"returned H is uninstalled until T10; header failure has no resident H; H/Manifest/Q deep endpoints remain T09-owned",
        "T10 Option/install and T13.I4 local dispatch only; no repeat HB/HC or Q release subtree"),
    ("experiment",1,"owned E installed after import; policy and header borrow only references; E retained until actual resident T retirement",
        "inherited ImportCleanup payload before charged wrapper Q, not reference-loan retirement"),
    ("successor",2,"unspent Y after header refusal/unwind; spent Y after successful spend or finish's post-spend refusal/unwind",
        "actual Y.root then spent then charge; nonfinal Arc release not final escaped Context; remaining source/admission holders stay distinct"),
    ("phase",3,"actual StageTPhase storage, Entered->Finished replacement owned by accepted finish rows",
        "old phase/reborrows/finish boundary aliases add no second row"),
    ("initial",4,"real StageSOwner admission/source before cover/terminal in existing declaration order",
        "retained F after premint failure and retained cover/terminal through header/finish/spend; actual final-root/caller/backing OPEN"),
];
pub(super) fn source_quote()->Result<graph::ClosedSuccessorQuote,graph::CompositionError>{
    let header=graph::assemble_header(HEADER_CALLER);
    graph::compose(&source_inputs(&header))
}
