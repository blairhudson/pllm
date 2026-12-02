//! Dormant source/type/candidate regressions. Never invoke producer/issuer,
//! operational constructors, factories, locks or destructors. No payment/fit proof.
use super::{finish_census, whole_composition as composition};
use composition::{ClosedBlock, OwnerId, Payer, Row, SiteId};
use super::{producer_census as pc, StageTOwner, StageSOwner, StageSPhase, StageTPhase,
    OwnedBudget, OwnedCharged, OwnedExternalCharge, RawHeaderStage, DecoderWorkload,
    Error, SourceStorage, json, original_source};
use original_source::{SourceAdmission as PJ, FundedRequestSource as PF, EarlyRequestCover as PC,
    PrepaidSuccessor as PY, PrivatePreparedConfiguration as PP, ByteIngressPhase as PB};
use pllm_garble::shared_allocation::{Budget as PBudget,Error as PN};
use std::{mem::{size_of,align_of},convert::Infallible,ops::ControlFlow};
type PQ=OwnedExternalCharge;
type PE=OwnedCharged<json::ImportedValue>;
type PH=RawHeaderStage;
type PO=original_source::Error;
type PR<T>=Result<T,Error>;
type PL=original_source::Limits;
type PRequest=pllm_models::source_work::RequestSourceLimits;
type PA=(&'static OwnedBudget,DecoderWorkload,u64,&'static [u8],&'static [u8],
    [u8;32],[u8;32],[u8;32],&'static mut StageTOwner);

#[derive(Clone,Debug)]
struct PX {id:&'static str,kind:&'static str,n:usize,row:[u128;4],cells:Vec<([usize;2],[usize;2],bool)>}
fn pa<T>()->[usize;2]{[size_of::<T>(),align_of::<T>()]}
fn px_c<A,T>(id:&'static str,n:usize,en:bool)->PX{
    let bytes=2*((size_of::<A>() as u128)+(size_of::<T>() as u128));
    PX{id,kind:"C",n,row:[1,1,bytes,bytes],cells:vec![(pa::<A>(),pa::<&mut A>(),false),
        (pa::<A>(),pa::<&mut A>(),false),(pa::<T>(),pa::<&mut T>(),en),(pa::<T>(),pa::<&mut T>(),en)]}}
fn px_b<T>(id:&'static str,n:usize,en:bool)->PX{let bytes=2*size_of::<T>() as u128;
    PX{id,kind:"B",n,row:[0,1,bytes,bytes],cells:vec![(pa::<T>(),pa::<&mut T>(),en),(pa::<T>(),pa::<&mut T>(),en)]}}
fn px_h<T>(id:&'static str,n:usize,en:bool)->PX{
    PX{id,kind:"H",n,row:[0,1,size_of::<T>() as u128+2*size_of::<bool>() as u128,size_of::<T>() as u128+size_of::<bool>() as u128],
        cells:vec![(pa::<T>(),pa::<&mut T>(),en),(pa::<bool>(),pa::<&mut bool>(),false)]}}
fn px_t<T>(id:&'static str,transfers:usize,events:usize,n:usize)->PX{
    PX{id,kind:"traffic",n,row:[0,events as u128,transfers as u128*size_of::<T>() as u128,0],cells:vec![]}}
fn px_q<T,E>(id:&'static str,n:usize)->PX{
    let r=size_of::<Result<T,E>>() as u128;let f=size_of::<ControlFlow<Result<Infallible,E>,T>>() as u128;
    let z=size_of::<Result<Infallible,E>>() as u128;let t=size_of::<T>() as u128;let e=size_of::<E>() as u128;
    PX{id,kind:"Q",n,row:[0,2,r+2*f+t+2*z+e,f+z+t+e],cells:vec![
        (pa::<ControlFlow<Result<Infallible,E>,T>>(),pa::<&mut ControlFlow<Result<Infallible,E>,T>>(),true),
        (pa::<Result<Infallible,E>>(),pa::<&mut Result<Infallible,E>>(),true),(pa::<T>(),pa::<&mut T>(),false),(pa::<E>(),pa::<&mut E>(),true)]}}
fn px_total(table:&[PX])->[u128;4]{
    let mut out=[0u128;4];for s in table{let mut r=s.row;
        for (_,z,en) in &s.cells{for (i,x) in [1,if *en{1}else{0},2*z[0] as u128,z[0] as u128].into_iter().enumerate(){r[i]=r[i].checked_add(x).unwrap();}}
        for i in 0..4{out[i]=out[i].checked_add(r[i].checked_mul(s.n as u128).unwrap()).unwrap();}}out
}
fn producer_oracles()->Vec<Vec<PX>>{vec![vec![
    px_c::<(),StageTOwner>("vacant.entry",1,false),px_c::<(),StageSOwner>("vacant.S",1,false),
    px_b::<Option<PH>>("vacant.header",1,true),px_b::<Option<PE>>("vacant.experiment",1,true),px_b::<Option<PY>>("vacant.successor",1,true),
    px_b::<StageTPhase>("vacant.phase",1,true),px_b::<StageTOwner>("vacant.aggregate",1,false),px_t::<StageTOwner>("vacant.return",2,0,1),
    px_c::<PA,PR<()>>("prepare.entry",1,true),px_c::<(&OwnedBudget,usize),Result<PQ,PN>>("terminal.charge",1,true),px_b::<PQ>("terminal",1,false),
    px_h::<StageTPhase>("outer.Fresh",1,true),px_h::<StageSPhase>("inner.Fresh",1,true),
    px_c::<(&Option<PJ>,),bool>("admission.is_some",1,false),px_c::<(&Option<PF>,),bool>("source.is_some",1,false),px_c::<(&Option<PC>,),bool>("cover.is_some",1,false),
    px_c::<(&Option<PQ>,),bool>("charge.is_some",3,false),px_c::<(&Option<PH>,),bool>("header.is_some",1,false),
    px_c::<(&Option<PE>,),bool>("experiment.is_some",1,false),px_c::<(&Option<PY>,),bool>("successor.is_some",1,false),
    px_h::<bool>("entry.or",11,false),px_b::<Error>("entry.Binding",1,true),px_c::<(Error,),PR<()>>("entry.Err",1,true),px_t::<PR<()>>("entry.return",2,0,1),
    px_b::<Option<PQ>>("terminal.Some",1,true),px_t::<Option<PQ>>("terminal.install",1,1,1),px_b::<StageTPhase>("outer.Entered",1,true),
    px_t::<StageTPhase>("outer.phase.store",1,1,1),px_b::<StageSPhase>("inner.Entered",1,true),px_t::<StageSPhase>("inner.phase.store",1,1,1),
],vec![
    px_c::<(&OwnedBudget,usize),Result<PQ,PN>>("root.attempt.charge",2,true),px_b::<Option<PQ>>("charges.Some",2,true),px_t::<Option<PQ>>("charges.install",1,1,2),
    px_c::<(&mut Option<PQ>,),Option<PQ>>("charges.take",2,true),px_h::<Option<PQ>>("charges.match",2,true),
    px_b::<PQ>("charge.pattern",2,false),px_b::<PQ>("charge.binding",2,false),px_b::<Error>("charges.Binding",2,true),
    px_c::<(Error,),PR<()>>("charges.Err",2,true),px_t::<PR<()>>("charges.return",2,0,2),px_t::<(PQ,DecoderWorkload,u64)>("constructor.forward",1,0,1),
    px_b::<Option<PJ>>("admission.Some",1,true),px_t::<Option<PJ>>("admission.install",1,1,1),
    px_c::<(&mut Option<PJ>,),Option<&mut PJ>>("admission.as_mut",1,true),px_h::<Option<&mut PJ>>("admission.match",1,true),
    px_b::<&mut PJ>("admission.pattern",1,false),px_b::<&mut PJ>("admission.loan",1,false),
    px_c::<(&Option<PQ>,),Option<&PQ>>("terminal.as_ref",1,true),px_h::<Option<&PQ>>("terminal.match",1,true),px_b::<&PQ>("terminal.pattern",1,false),px_b::<&PQ>("terminal.loan",1,false),
    px_b::<Error>("loans.Binding",2,true),px_c::<(Error,),PR<()>>("loans.Err",2,true),px_t::<PR<()>>("loans.return",2,0,2),
],vec![
    px_c::<(&mut PJ,PQ,&PQ),Result<PB,PO>>("ingress.reserve",1,true),px_b::<PB>("phase",1,false),
    px_c::<(&PB,&PJ,&PQ),Result<usize,PO>>("ingress.queries",2,true),px_b::<usize>("bytes",2,false),px_c::<(&OwnedBudget,usize),Result<PQ,PN>>("ingress.working",2,true),px_b::<PQ>("working",2,false),
    px_c::<(&mut PB,&PJ,&OwnedBudget,&PQ,&[u8],PQ),Result<PE,PO>>("import.experiment",1,true),px_b::<PE>("experiment",1,false),
    px_b::<Option<PE>>("experiment.Some",1,true),px_t::<Option<PE>>("experiment.install",1,1,1),
    px_c::<(PB,&PJ,&OwnedBudget,&PQ,&[u8],PQ),Result<PP,PO>>("acquire.configuration",1,true),px_b::<PP>("prepared",1,false),
    px_c::<(&Option<PE>,),Option<&PE>>("experiment.as_ref",1,true),px_h::<Option<&PE>>("experiment.match",1,true),px_b::<&PE>("experiment.pattern",1,false),px_b::<&PE>("experiment.loan",1,false),
    px_b::<Error>("experiment.Binding",1,true),px_c::<(Error,),PR<()>>("experiment.Err",1,true),px_t::<PR<()>>("experiment.return",2,0,1),
    px_b::<Option<&PE>>("bootstrap.policy.None",1,true),
    px_c::<(&PE,&PP,Option<&PE>,DecoderWorkload),PR<(PL,SourceStorage)>>("bootstrap.policy",1,true),px_q::<(PL,SourceStorage),Error>("policy.?",1),
    px_b::<PL>("limits",1,false),px_b::<SourceStorage>("storage",1,true),px_h::<SourceStorage>("Compact",1,true),px_b::<Error>("storage.Binding",1,true),
    px_c::<(Error,),PR<()>>("storage.Err",1,true),px_t::<PR<()>>("storage.return",2,0,1),
],vec![
    px_b::<[u8;32]>("zero.identity",3,false),px_t::<[u8;32]>("identity.reads",2,1,3),px_h::<bool>("identity.or",3,false),px_h::<u64>("batch.one",1,false),
    px_b::<Error>("Binding",2,true),px_c::<(Error,),PR<()>>("Err",2,true),px_t::<PR<()>>("return",2,0,2),
    px_c::<(u64,),Result<usize,std::num::TryFromIntError>>("usize.convert",2,true),px_b::<usize>("rows.outputs",2,false),
],vec![
    px_c::<(&OwnedBudget,usize),Result<PQ,PN>>("header.charges",2,true),px_b::<PQ>("header.guards",2,false),px_c::<(&OwnedBudget,),&PBudget>("budget",2,false),
    px_c::<(&PBudget,),usize>("used_bytes",1,false),px_b::<usize>("used",1,false),px_h::<usize>("program.cap",1,false),
    px_b::<Error>("Bounds",1,true),px_c::<(Error,),PR<()>>("Err",1,true),px_t::<PR<()>>("return",2,0,1),px_c::<(&PBudget,usize),Result<(),PN>>("admit_peak",1,true),
],vec![
    px_c::<(u64,),PR<PRequest>>("request.limits",1,true),px_q::<PRequest,Error>("request.?",1),px_b::<PRequest>("request",1,false),
    px_c::<(&PJ,&PP,PL,PRequest),Result<usize,PO>>("bootstrap.query",1,true),px_b::<usize>("bootstrap.bytes",1,false),
    px_c::<(usize,usize),Option<usize>>("token.child.checked_add",1,true),px_b::<Error>("token.child.Bounds.operand",1,true),
    px_c::<(Option<usize>,Error),PR<usize>>("token.child.ok_or",1,true),
    px_q::<usize,Error>("token.child.?",1),px_b::<usize>("bytes",1,false),px_c::<(&OwnedBudget,usize),Result<PQ,PN>>("working.charge",1,true),px_b::<PQ>("working",1,false),
    px_c::<(&PJ,&PP,&mut PQ),Result<PC,PO>>("reserve.cover",1,true),px_b::<Option<PC>>("cover.Some",1,true),px_t::<Option<PC>>("cover.install",1,1,1),
],vec![
    px_c::<(&OwnedBudget,),&PBudget>("budget",2,false),px_c::<(&PBudget,),usize>("used_bytes",1,false),px_c::<(usize,usize),Option<usize>>("copy.checked_add",1,true),
    px_b::<Error>("copy.Bounds.operand",1,true),
    px_c::<(Option<usize>,Error),PR<usize>>("copy.ok_or",1,true),px_q::<usize,Error>("copy.?",1),px_b::<usize>("peak",1,false),px_h::<usize>("program.cap",1,false),
    px_b::<Error>("Bounds",1,true),px_c::<(Error,),PR<()>>("Err",1,true),px_t::<PR<()>>("return",2,0,1),px_c::<(&PBudget,usize),Result<(),PN>>("admit_peak",1,true),
],vec![
    px_c::<(&Option<PJ>,),Option<&PJ>>("admission.as_ref",1,true),px_h::<Option<&PJ>>("admission.match",1,true),px_b::<&PJ>("admission.pattern",1,false),px_b::<&PJ>("admission.loan",1,false),
    px_c::<(&mut Option<PC>,),Option<&mut PC>>("cover.as_mut",1,true),px_h::<Option<&mut PC>>("cover.match",1,true),px_b::<&mut PC>("cover.pattern",1,false),px_b::<&mut PC>("cover.loan",1,false),
    px_b::<Error>("Binding",2,true),px_c::<(Error,),PR<()>>("Err",2,true),px_t::<PR<()>>("return",2,0,2),
    px_t::<(&PJ,PP,PQ,PL,PRequest,&mut PC,&mut Option<PF>,&mut Option<PY>)>("consume.forward",1,0,1),
],vec![
    px_c::<(&Option<PF>,),Option<&PF>>("source.as_ref",1,true),px_h::<Option<&PF>>("source.match",1,true),px_b::<&PF>("source.pattern",1,false),px_b::<&PF>("source.loan",1,false),
    px_c::<(&Option<PE>,),Option<&PE>>("experiment.as_ref",1,true),px_h::<Option<&PE>>("experiment.match",1,true),px_b::<&PE>("experiment.pattern",1,false),px_b::<&PE>("experiment.loan",1,false),
    px_b::<Error>("Binding",2,true),px_c::<(Error,),PR<()>>("Err",2,true),px_t::<PR<()>>("return",2,0,2),
    px_t::<(&PJ,&PF,&PE,&OwnedBudget,usize,usize,[u8;32],[u8;32],[u8;32],PQ,PQ)>("header.forward",1,0,1),px_q::<PH,Error>("header.?",1),
],vec![px_b::<PH>("header.receive",1,false),px_b::<Option<PH>>("header.Some",1,true),px_t::<Option<PH>>("header.install",1,1,1),px_t::<PR<()>>("finish.forward.return",2,0,1)],vec![
    px_c::<(&mut StageTOwner,),()>("outer.logical.entry",1,false),px_c::<(&mut PQ,),()>("uninstalled.header.guards",2,false),px_c::<(&mut PP,),()>("prepared.failure.dispatch",1,false),
    px_c::<(&mut Option<PH>,),()>("resident.header.Option",1,true),px_c::<(&mut Option<PE>,),()>("resident.experiment.Option",1,true),
    px_c::<(&mut StageTPhase,),()>("resident.phase",1,true),px_c::<(&mut StageSOwner,),()>("resident.initial.dispatch",1,false),
],vec![
    px_c::<(&mut Option<PQ>,),()>("local.token.Option",1,true),px_c::<(&mut Option<PF>,),()>("installed.source.Option",1,true),px_c::<(&mut Option<PY>,),()>("resident.token.Option",1,true),
    px_c::<(&mut PY,),()>("token.entry",1,false),px_c::<(&mut bool,),()>("token.spent",1,false),px_c::<(&mut PQ,),()>("token.charge.dispatch",1,false),
    px_c::<(&mut PF,),()>("returned.source.dispatch",1,false),
]]}
fn producer_tables()->Vec<Vec<pc::Site>>{[pc::T00,pc::T01,pc::T02,pc::T03,pc::T04,pc::T05,pc::T05P,pc::T06,
    pc::HEADER_CALLER_SITES,pc::T10,pc::RETIRE_I,pc::RETIRE_C].iter().map(|s|s.to_vec()).collect()}
// Layout transport cannot distinguish &J from &mut J. Independently authored
// typed oracle declarations therefore also witness the *source* nominal cells.
fn producer_nominal_type(ts:&[String])->String{
    let mut out=Vec::new();let mut i=0;while i<ts.len(){let t=ts[i].as_str();
        if matches!(t,"R"|"PR")&&ts.get(i+1).is_some_and(|t|t=="<"){
            let start=i+2;let mut end=start;let mut depth=1;while depth>0{match ts[end].as_str(){"<"=>depth+=1,">"=>depth-=1,_=>{}}if depth>0{end+=1;}}
            out.push(format!("Result < {} , Error >",producer_nominal_type(&ts[start..end])));i=end+1;continue;}
        let word=match t{"Q"|"PQ"=>"OwnedExternalCharge","J"|"PJ"=>"SourceAdmission","F"|"PF"=>"FundedRequestSource",
            "C"|"PC"=>"EarlyRequestCover","Y"|"PY"=>"PrepaidSuccessor","P"|"PP"=>"PrivatePreparedConfiguration",
            "B"|"PB"=>"ByteIngressPhase","E"|"PE"=>"OwnedCharged < json : : ImportedValue >","H"|"PH"=>"RawHeaderStage",
            "O"|"PO"=>"original_source : : Error","D"=>"Error","N"|"PN"=>"NativeError","PBudget"=>"Budget",
            "Request"|"PRequest"=>"RequestSourceLimits","PL"=>"original_source : : Limits","PA"=>"PrepareArgs",_=>t};
        out.push(word.to_owned());i+=1;}
    out.join(" ")
}
fn producer_nominal_declarations(source:&str,oracle:bool)->Vec<(String,String,String)>{
    let ts=ptokens(source);let mut out=Vec::new();let mut i=0;while i+4<ts.len(){
        let kind=match ts[i].as_str(){"c"|"px_c"=>"C","b"|"px_b"=>"B","h"|"px_h"=>"H","t"|"px_t"=>"T","q"|"px_q"=>"Q",_=>{i+=1;continue;}};
        if oracle!=ts[i].starts_with("px_")||ts[i+1..i+4]!=[":",":","<"]{i+=1;continue;}
        let start=i+4;let mut end=start;let mut depth=1;while depth>0{match ts[end].as_str(){"<"=>depth+=1,">"=>depth-=1,_=>{}}if depth>0{end+=1;}}
        if ts.get(end+2).map(String::as_str)!=Some("\""){i=end+1;continue;}
        let id_start=end+3;let id_end=id_start+ts[id_start..].iter().position(|t|t=="\"").unwrap();
        out.push((ts[id_start..id_end].join(" "),kind.to_owned(),producer_nominal_type(&ts[start..end])));i=id_end+1;
    }out.sort();out
}
fn producer_nominal_audit(source:&str)->bool{
    let text=ptokens(source).join(" ");if ![
        "SourceAdmission as J","FundedRequestSource as F","EarlyRequestCover as C","PrepaidSuccessor as Y",
        "PrivatePreparedConfiguration as P","ByteIngressPhase as B",
        "type Q = OwnedExternalCharge;","type E = OwnedCharged<json::ImportedValue>;","type H = RawHeaderStage;",
        "type O = original_source::Error;","type D = Error;","type R<T> = Result<T,D>;",
        "type Request = pllm_models::source_work::RequestSourceLimits;",
        "type PrepareArgs = (&'static OwnedBudget,DecoderWorkload,u64,&'static [u8],&'static [u8], [u8;32],[u8;32],[u8;32],&'static mut StageTOwner);",
    ].iter().all(|pin|text.contains(&ptokens(pin).join(" "))){return false;}
    let oracle=include_str!("producer_tests.rs").split("fn producer_oracles()->Vec<Vec<PX>>{vec![vec![").nth(1).unwrap().split("fn producer_tables()").next().unwrap();
    let expected:Vec<_>=oracle.split("],vec![").collect();
    let groups=["T00","T01","T02","T03","T04","T05","T05P","T06","HEADER_CALLER_SITES","T10","RETIRE_I","RETIRE_C"];
    if expected.len()!=groups.len(){return false;}
    groups.iter().zip(expected).all(|(group,want)|{
        let marker=format!("pub(super) const {group}:");
        let Some(actual)=source.split(marker.as_str()).nth(1) else{return false;};
        let actual=actual.split("\n];").next().unwrap();
        producer_nominal_declarations(actual,false)==producer_nominal_declarations(want,true)})
}
#[test]
fn stage_t_producer_nominal_declarations_reject_same_layout_mutability_and_errors(){
    let source=include_str!("producer_census.rs");assert!(producer_nominal_audit(source));
    assert_eq!(pa::<&PJ>(),pa::<&mut PJ>());
    // Equal-layout declarations cannot exchange their executed match owners.
    let swapped=source.replacen("b::<&J>(\"admission.pattern\"","b::<&mut J>(\"admission.pattern\"",1)
        .replacen("b::<&mut J>(\"admission.pattern\"","b::<&J>(\"admission.pattern\"",1);
    assert_ne!(swapped,source);assert!(!producer_nominal_audit(&swapped));
    for (old,new) in [("SourceAdmission as J","FundedRequestSource as J"),
        ("b::<&mut J>(\"admission.loan\"","b::<&J>(\"admission.loan\""),
        ("b::<Q>(\"working\",2", "b::<&Q>(\"working\",2"),
        ("c::<(&mut J,Q,&Q),Result<B,O>>", "c::<(&J,Q,&Q),Result<B,O>>"),
        ("q::<H,D>(\"header.?\"", "q::<H,O>(\"header.?\"")]{
        let bad=source.replace(old,new);assert_ne!(bad,source);assert!(!producer_nominal_audit(&bad));}
    // All actual mapper specializations, including raw error and selected item.
    let declarations=[("MAP_Q","Q,N,_","stage_t_bounds::<N>",1),("MAP_PEAK","(),N,_","stage_t_bounds::<N>",1),
        ("MAP_CONVERT","usize,std::num::TryFromIntError,_","stage_t_bounds::<std::num::TryFromIntError>",2),
        ("MAP_J","J,O,_","stage_t_binding::<O>",1),("MAP_B","B,O,_","stage_t_binding::<O>",1),
        ("MAP_BYTES","usize,O,_","stage_t_binding::<O>",1),("MAP_E","E,O,_","stage_t_binding::<O>",1),
        ("MAP_P","P,O,_","stage_t_binding::<O>",1),("MAP_C","C,O,_","stage_t_binding::<O>",1),("MAP_CONSUME","(),O,_","stage_t_binding::<O>",1)];
    let check=|text:&str|declarations.iter().all(|(name,args,item,n)|{
        let pin=format!("const {name}:[Site;7]=map_sites::<{args}>(&{item},{n});");
        ptokens(text).join(" ").contains(&ptokens(&pin).join(" "))});
    assert!(check(source));for (old,new) in [("map_sites::<J,O,_>","map_sites::<J,D,_>"),
        ("map_sites::<Q,N,_>(&stage_t_bounds::<N>","map_sites::<Q,N,_>(&stage_t_binding::<N>")]{
        let bad=source.replace(old,new);assert_ne!(bad,source);assert!(!check(&bad));}
    let template=|text:&str|ptokens(text.split("const fn map_sites<T,X,G>").nth(1).unwrap().split("pub(super) const MAP_Q").next().unwrap());
    let expected=ptokens(r#"(f:&G,n:usize)->[Site;7] where G:FnOnce(X)->D {
        let _=f;[c::<(Result<T,X>,G),R<T>>("map.adapter",n,true),
            c::<(G,(X,)),D>("map.item.call",n,true),c::<(X,),D>("map.body",n,true),
            b::<G>("map.item",n,false),b::<D>("map.Error",n,true),
            t::<D>("map.Error.return",2,0,n),q::<T,D>("map.?",n)]}"#);
    assert_eq!(template(source),expected);
    for (old,new) in [("Result<T,X>,G","Result<T,D>,G"),("(G,(X,)),D","(&G,(X,)),D"),
        ("t::<D>(\"map.Error.return\"","t::<X>(\"map.Error.return\"")]{
        let bad=source.replace(old,new);assert_ne!(bad,source);assert_ne!(template(&bad),expected);}
}
fn producer_audit(observed:&[Vec<pc::Site>])->Result<(),&'static str>{
    let expected=producer_oracles();if observed.len()!=expected.len(){return Err("producer table count");}
    for (actual,expected) in observed.iter().zip(expected){if actual.len()!=expected.len(){return Err("producer site count");}
        for (s,x) in actual.iter().zip(expected){if (s.id,s.kind,s.count,s.cells_used)!=(x.id,x.kind,x.n,x.cells.len())||wide(s.control)!=x.row{return Err(x.id);}
            let mut retirement=[0u128;4];for (_,z,en) in &x.cells{
                retirement=plus(retirement,[1,if *en{1}else{0},2*z[0] as u128,z[0] as u128]);}
            if wide(s.retirement)!=retirement{return Err(x.id);}
            for (c,expected) in s.cells.iter().zip(x.cells){if *c!=expected{return Err(x.id);}}}}
    Ok(())
}
fn map_oracles()->Vec<Vec<PX>>{
    fn maps<T,E,G>(_:&G,n:usize)->Vec<PX> where G:FnOnce(E)->Error{vec![
        px_c::<(Result<T,E>,G),PR<T>>("map.adapter",n,true),px_c::<(G,(E,)),Error>("map.item.call",n,true),
        px_c::<(E,),Error>("map.body",n,true),px_b::<G>("map.item",n,false),px_b::<Error>("map.Error",n,true),
        px_t::<Error>("map.Error.return",2,0,n),px_q::<T,Error>("map.?",n)]}
    vec![maps::<PQ,PN,_>(&super::stage_t_bounds::<PN>,1),maps::<(),PN,_>(&super::stage_t_bounds::<PN>,1),
        maps::<usize,std::num::TryFromIntError,_>(&super::stage_t_bounds::<std::num::TryFromIntError>,2),
        maps::<PJ,PO,_>(&super::stage_t_binding::<PO>,1),maps::<PB,PO,_>(&super::stage_t_binding::<PO>,1),
        maps::<usize,PO,_>(&super::stage_t_binding::<PO>,1),maps::<PE,PO,_>(&super::stage_t_binding::<PO>,1),
        maps::<PP,PO,_>(&super::stage_t_binding::<PO>,1),maps::<PC,PO,_>(&super::stage_t_binding::<PO>,1),maps::<(),PO,_>(&super::stage_t_binding::<PO>,1)]
}

// Independent source ownership list, not REQUIRED_OWNERS/endpoints() output.
fn producer_owner_oracle()->Vec<(OwnerId,SiteId,SiteId,Payer)>{
    use OwnerId::*;use SiteId::*;use Payer::{Initial as I,Complete as C,Inherited as H};
    vec![(CallerCreation,T00,RetirementInitial(1),I),(CallerRefusal,T01,RetirementInitial(1),I),(CallerUnwind,T00,RetirementInitial(1),I),
        (ExperimentInstall,T02,RetirementInitial(5),I),(ExperimentLoan,T03,RetirementInitial(5),I),
        (HeaderGuardRefusal,T04,RetirementInitial(2),I),(HeaderGuardUnwind,T04,RetirementInitial(2),I),
        (WorkingRefusal,T05,RetirementInitial(2),I),(CoverRefusal,T05,RetirementInitial(2),I),
        (PreparedRefusal,T06,RetirementInitial(3),I),(DebitRefusal,T06,RetirementInitial(3),I),
        (TokenLocalRefusal,T07,RetirementComplete(1),C),(QuoteRefusal,T07,RetirementComplete(2),C),(ConstructReturnedFailure,T07,RetirementComplete(2),C),
        (PostInstallPremintRefusal,T08,RetirementComplete(2),C),(TokenMintSuccess,T08,RetirementComplete(3),C),(TokenMintUnwind,T08,RetirementComplete(3),C),
        (HeaderReturnedSuccess,T09,T10Receive,I),(HeaderReturnedRefusal,T09,RetirementInitial(4),I),(HeaderReturnedUnwind,T09,RetirementInitial(4),I),
        (HeaderInstall,T10Receive,RetirementInitial(4),I),(ProducerReturn,T10Return,RetirementInitial(1),I),
        (FinishBorrowedInitial,FinishInitial(3),FinishInitial(5),I),(FinishMappedError,FinishLocalComplete(2),FinishLocalComplete(4),C),
        (FinishPhaseReplacement,FinishLocalComplete(3),FinishLocalComplete(4),C),(SpendLocals,Spend(0),Spend(11),C),
        (FinalHeader,T10Receive,RetirementInitial(4),I),(FinalExperiment,T02,RetirementInitial(5),I),(FinalTokenRootBeforeCharge,T08,RetirementComplete(3),C),
        (FinalPhase,T01,RetirementInitial(5),I),(FinalSAdmissionSourceBeforeCoverTerminal,T07,RetirementInitial(5),I),
        (FinalOuter,T00,RetirementInitial(1),I),(FinalResidentUnwind,T00,RetirementInitial(1),I),
        (InheritedPrepared,InheritedCleanup,InheritedCleanup,H),(InheritedQuote,InheritedCleanup,InheritedCleanup,H),
        (InheritedReturnedSource,InheritedCleanup,InheritedCleanup,H),(InheritedImport,InheritedCleanup,InheritedCleanup,H)]
}
fn producer_owner_audit(actual:&[(OwnerId,SiteId,SiteId,Payer)])->Result<(),OwnerId>{
    let expected:Vec<_>=producer_owner_oracle().into_iter().filter(|o|o.0!=OwnerId::InheritedReturnedSource).collect();
    if actual.iter().any(|o|o.0==OwnerId::InheritedReturnedSource){return Err(OwnerId::InheritedReturnedSource);}
    for x in &expected{let found:Vec<_>=actual.iter().filter(|o|o.0==x.0).collect();
        if found.len()!=1||*found[0]!=*x{return Err(x.0);}}
    if actual.len()!=expected.len(){return Err(OwnerId::FinalOuter);}Ok(())
}
#[test]
fn stage_t_producer_conditional_source_graph_and_owner_mutations(){
    let h=composition::assemble_header(pc::HEADER_CALLER);let inputs=pc::source_inputs(&h);
    let actual:Vec<_>=inputs.blocks.iter().flat_map(|b|match b{composition::Block::Closed(b)=>b.obligations,_=>&[]})
        .map(|o|(o.owner,o.acquisition,o.retirement,o.payer)).collect();
    assert_eq!(producer_owner_audit(&actual),Ok(()));assert_eq!(actual.len(),36);
    match pc::source_quote(){Err(composition::CompositionError::Missing(missing))=>
        assert!(missing.contains(composition::Dependency::InheritedPaymentsAndCleanup)),other=>panic!("unexpected source closure: {other:?}")}
    assert!(matches!(inputs.blocks[11],composition::Block::Closed(b) if b.open_backing==[OwnerId::InheritedReturnedSource]));
    // This graph is a conditional source quote, not registry activation, actual
    // prior sponsorship, final-root body resolution or inherited payment evidence.
    assert!(composition::current_source_quote().is_err());
    for id in [OwnerId::CallerCreation,OwnerId::PreparedRefusal,OwnerId::TokenMintUnwind,OwnerId::FinalTokenRootBeforeCharge,
        OwnerId::InheritedQuote,OwnerId::HeaderReturnedUnwind,OwnerId::SpendLocals]{
        let mut wrong=actual.clone();wrong.retain(|o|o.0!=id);assert_eq!(producer_owner_audit(&wrong),Err(id));
        let mut wrong=actual.clone();let entry=*wrong.iter().find(|o|o.0==id).unwrap();wrong.push(entry);assert_eq!(producer_owner_audit(&wrong),Err(id));
        let mut wrong=actual.clone();wrong.iter_mut().find(|o|o.0==id).unwrap().2=SiteId::T00;assert_eq!(producer_owner_audit(&wrong),Err(id));
    }
}
fn plus(a:[u128;4],b:[u128;4])->[u128;4]{std::array::from_fn(|i|a[i].checked_add(b[i]).unwrap())}
fn repeat(a:[u128;4],n:u128)->[u128;4]{a.map(|x|x.checked_mul(n).unwrap())}
fn candidate_oracle_rows()->Vec<(SiteId,Payer,[u128;4])>{
    use SiteId::*;use Payer::{Initial as I,Complete as C,Inherited as H,External as E};
    let p=producer_oracles();let m:Vec<_>=map_oracles().iter().map(|s|px_total(s)).collect();let o=original_source::issuer_oracle_rows();
    let t=|i:usize|px_total(&p[i]);
    let sub=|i:usize,start:usize,end:usize|px_total(&p[i][start..end]);
    // Root dispatch is independently typed inside its private owner; the bridge
    // supplies only data. Its source-local regression above checks every cell.
    let root_dispatch=o[8]; // independently typed at the private root's owner
    vec![(T00,I,plus(t(0),m[0])),(T01,I,plus(t(1),plus(repeat(m[0],2),plus(o[7],plus(o[0],m[3]))))),
        (ExternalEntry,E,[0;4]),(T02,I,plus(t(2),plus(repeat(m[0],2),plus(m[4],plus(repeat(m[5],2),plus(m[6],m[7])))))),
        (T03,I,plus(t(3),m[2])),(T04,I,plus(t(4),plus(repeat(m[0],2),m[1]))),
        (T05,I,plus(t(5),plus(m[0],plus(m[5],m[8])))),(T05P,I,plus(t(6),m[1])),
        (T06,I,plus(t(7),plus(m[9],plus(o[1],o[2])))),(T07,C,plus(o[4],o[5])),(T07P,I,o[3]),(T08,C,o[6]),
        (T10Receive,I,sub(9,0,3)),(T10Return,I,sub(9,3,4)),
        (RetirementInitial(1),I,sub(10,0,1)),(RetirementInitial(2),I,sub(10,1,2)),(RetirementInitial(3),I,sub(10,2,3)),
        (RetirementInitial(4),I,sub(10,3,4)),(RetirementInitial(5),I,sub(10,4,7)),
        (RetirementComplete(1),C,sub(11,0,1)),(RetirementComplete(2),C,sub(11,1,2)),
        (RetirementComplete(3),C,plus(sub(11,2,6),root_dispatch)),(RetirementComplete(4),C,sub(11,6,7)),(InheritedCleanup,H,[0;4])]
}
fn candidate_partition_audit(rows:&[composition::OwnedRow])->Result<(),SiteId>{
    for (id,payer,value) in candidate_oracle_rows(){let found:Vec<_>=rows.iter().filter(|r|r.id==id).collect();
        if found.len()!=1||found[0].payer!=payer||wide(found[0].row)!=value{return Err(id);}}
    if rows.len()!=24{return Err(SiteId::T00);}Ok(())
}
use original_source::stage_t_expectation as expectation;
fn row_key(id:SiteId)->&'static str{known_row_key(id).expect("unexpected full candidate key")}
fn known_row_key(id:SiteId)->Option<&'static str>{Some(match id{
    SiteId::T00=>"T00",SiteId::T01=>"T01",SiteId::T02=>"T02",SiteId::T03=>"T03",SiteId::T04=>"T04",SiteId::T05=>"T05",SiteId::T05P=>"T05P",
    SiteId::T06=>"T06",SiteId::T07=>"T07",SiteId::T07P=>"T07P",SiteId::T08=>"T08",SiteId::T09=>"T09",SiteId::T09P=>"T09P",
    SiteId::T10Receive=>"T10.receive",SiteId::T10Return=>"T10.return",SiteId::ExternalEntry=>"EXTERNAL_ENTRY",SiteId::InheritedCleanup=>"INHERITED_CLEANUP",
    SiteId::RetirementInitial(n @ 1..=5)=>["T13.I1","T13.I2","T13.I3","T13.I4","T13.I5"][n as usize-1],
    SiteId::RetirementComplete(n @ 1..=4)=>["T13.C1","T13.C2","T13.C3","T13.C4"][n as usize-1],
    SiteId::FinishInitial(n @ 1..=5)=>["T11.I1","T11.I2","T11.I3","T11.I4","T11.I5"][n as usize-1],
    SiteId::FinishLocalComplete(n @ 1..=4)=>["T11.C1","T11.C2","T11.C3","T11.C4"][n as usize-1],
    SiteId::Spend(n @ 0..=11)=>["SP00","SP01","SP02","SP03","SP04","SP05","SP06","SP07","SP08","SP09","SP10","SP11"][n as usize],
    _=>return None})}
fn payer_name(p:Payer)->&'static str{match p{Payer::Initial=>"INITIAL",Payer::Complete=>"COMPLETE",Payer::External=>"EXTERNAL",Payer::Inherited=>"INHERITED"}}
fn full_candidate_oracle()->expectation::Ledger{
    use expectation::{Occurrence,checked_ledger};
    // Local values come solely from handwritten producer/issuer/accepted-seed
    // primitives. The other owners supply independent finite occurrence ledgers.
    let local=candidate_oracle_rows();let ids:Vec<_>=local.iter().map(|(id,p,_)|(row_key(*id),payer_name(*p))).collect();
    let occurrences=local.into_iter().map(|(id,_,kvps)|{let key=row_key(id);Occurrence{owner:"producer/issuer/seed",instance:key,group:key,
        site:key,role:"control",index:0,multiplicity:1,row:key,kvps,paths:None}}).collect();
    let mut result=checked_ledger(&ids,occurrences);
    let mut header=super::super::super::stage_t_header_census::tests::producer_header_oracle();
    header.occurrences.push(Occurrence{owner:"producer",instance:"HEADER_CALLER",group:"HEADER_CALLER",site:"caller",role:"control",index:0,
        multiplicity:1,row:"T09",kvps:px_total(&producer_oracles()[8]),paths:None});
    header=checked_ledger(&[("T09","INITIAL"),("T09P","INITIAL")],header.occurrences);
    let finish=finish_census::tests::producer_finish_oracle();
    result.rows.extend(header.rows);result.rows.extend(finish.rows);
    result.occurrences.extend(header.occurrences);result.occurrences.extend(finish.occurrences);result
}
fn runtime_candidate_blocks()->Vec<Vec<composition::OwnedRow>>{
    let h=composition::assemble_header(pc::HEADER_CALLER);let actual=pc::source_inputs(&h);
    actual.blocks.iter().map(|block|match block{composition::Block::Closed(b)=>b.rows.to_vec(),_=>panic!("runtime block is not source-closed")}).collect()
}
fn runtime_partition_audit(blocks:&[Vec<composition::OwnedRow>],expected:&[expectation::Row])->Result<(),&'static str>{
    // Runtime handoff order is a separate contract from canonical const order.
    let keys:&[&[&str]]=&[&["T00","T01","EXTERNAL_ENTRY"],&["T02","T03"],&["T04"],&["T05","T05P"],&["T06"],
        &["T07","T07P"],&["T08"],&["T09","T09P"],&["T10.receive","T10.return"],
        &["T11.I1","T11.I2","T11.I3","T11.I4","T11.I5","T11.C1","T11.C2","T11.C3","T11.C4",
          "SP00","SP01","SP02","SP03","SP04","SP05","SP06","SP07","SP08","SP09","SP10","SP11"],
        &["T13.I1","T13.I2","T13.I3","T13.I4","T13.I5","T13.C1","T13.C2","T13.C3","T13.C4"],&["INHERITED_CLEANUP"]];
    if blocks.len()!=keys.len()||expected.len()!=47{return Err("runtime block/universe count");}
    let mut seen=std::collections::BTreeSet::new();
    for (block,ids) in blocks.iter().zip(keys){if block.len()!=ids.len(){return Err("runtime block length");}
        for (actual,&id) in block.iter().zip(*ids){let key=known_row_key(actual.id).ok_or("runtime unknown key")?;
            if !seen.insert(key){return Err("runtime duplicate key");}if key!=id{return Err("runtime block order/partition");}
            let mut found=expected.iter().filter(|r|r.id==key);let want=found.next().ok_or("runtime expected key missing")?;
            if found.next().is_some()||want.multiplicity!=1||want.payer!=payer_name(actual.payer)||want.kvps!=wide(actual.row){return Err("runtime key/payer/multiplicity/KVPS");}
        }}
    if seen.len()!=expected.len()||expected.iter().any(|r|!seen.contains(r.id)){return Err("runtime once-only coverage");}Ok(())
}
fn routing_span(source:&str,start:&str,end:&str,expected:&str)->bool{
    let Some((_,tail))=source.split_once(start) else{return false;};
    let Some((body,_))=tail.split_once(end) else{return false;};
    ptokens(&format!("{start}{body}"))==ptokens(expected)
}
fn actual_routing_audit(header:&str,finish:&str)->Result<(),&'static str>{
    // Observe active production decisions *before* they disappear into equal
    // row sums. The independent occurrence ledger alone cannot observe these.
    let header_expected=r#"const fn import_group(instance:&str) -> SourceGroup {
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
        let full=EXACT_DEFAULT_STD;
        let mut groups=NONLOOKUP_GROUPS;
        let mut i=0;while i<KEYS.len() {groups[0]=add(groups[0],lookup(i));i=fixed_add(i,1);}
    "#;
    if !routing_span(header,"const fn import_group(","let joined=",header_expected)
        || !ptokens(header).join(" ").contains(&ptokens("pub(in crate::replicated_decoder) const COMPOSITION_SOURCE:CompositionSource=composition_source();").join(" ")){
        return Err("actual header occurrence routing");}
    let endpoints=r#"const fn endpoint_group(g: usize) -> usize {
        match g { 2 => 4, 6 | 7 => 8, _ => g }
    }
    const fn retirement(s: Site) -> Row {
        let mut out = ZERO;
        let mut i = 0;
        while i < s.count {
            let x = s.cells[i];
            out = add(out, row(1, if x.enumeration { 1 } else { 0 }, fixed_mul(2, x.z_abi[0]), x.z_abi[0]));
            i = fixed_add(i, 1);
        }
        out
    }"#;
    let fold=r#"const fn local_rows<F>(mapper: &F) -> [Row; 9]
    where F: FnOnce(O) -> D,
    {
        let all = sites(mapper);
        let mut rows = [ZERO; 9];
        let mut i = 0;
        while i < all.len() {
            let s = all[i];
            rows[s.group] = add(rows[s.group], s.control);
            let g = endpoint_group(s.group);
            rows[g] = add(rows[g], retirement(s));
            i = fixed_add(i, 1);
        }
        rows
    }
    const LOCAL_ROWS: [Row; 9] = local_rows(&super::successor_error);"#;
    if !routing_span(finish,"const fn endpoint_group(","const IMPORTS:",endpoints)
        || !routing_span(finish,"const fn local_rows<","const fn initial(",fold){
        return Err("actual finish retirement destination fold");}Ok(())
}
fn occurrence_partition_audit(occurrences:&[expectation::Occurrence])->Result<(),&'static str>{
    // Independently literal peak identities, not the exported bridge's selector
    // or aggregate prices. Equal-cost HC03/HC04 Bounds cannot trade membership.
    let peak_sites=["HC03.checked_add.CMAX","HC03.CMAX","HC03.eager.Bounds","HC03.ok_or","HC03.peak.question","HC03.peak",
        "HC03.cap.compare","HC03.cap.greater","HC03.cap.if","HC03.cap.Bounds","HC03.cap.Err","HC03.cap.return","HC03.admit.question"];
    for o in occurrences{match o.owner{
        "original"|"header"|"lookup"|"leaves"|"callable"|"producer"=>{
            let peak=match o.owner{
                "original"=>["HC03.owned.budget.used","HC03.owned.budget.peak"].contains(&o.instance),
                "header"=>(o.group=="header"&&peak_sites.contains(&o.site))||["HC03.used","HC03.admit","HC03.peak.ok_or"].contains(&o.instance),
                "callable"=>o.instance=="precopy.bounds",_=>false};
            if o.row!=(if peak{"T09P"}else{"T09"})||o.paths.is_some(){return Err("header occurrence peak identity/path");}
            if o.owner=="producer"&&(o.instance!="HEADER_CALLER"||o.group!="HEADER_CALLER"){return Err("caller provenance");}
        },
        "finish"=>{
            let prefix=o.site.split('.').next().ok_or("finish site")?;
            let (group,endpoint)=match prefix{"I1"=>("T11.I1","T11.I1"),"I2"=>("T11.I2","T11.I2"),
                "I3"=>("T11.I3","T11.I5"),"I4"=>("T11.I4","T11.I4"),"C2"=>("T11.C2","T11.C4"),"C3"=>("T11.C3","T11.C4"),_=>return Err("finish group")};
            if o.instance!="finish"||o.group!=group||o.row!=(if o.role=="control"{group}else{endpoint}){return Err("finish occurrence group/endpoint");}
            let all=1023u16;let spent=768u16;let failure=256u16;let success=512u16;
            let mut paths=match prefix{
                "I1"=>all,"I2"=>if ["I2.Binding","I2.Err","I2.return"].contains(&o.site){1}else{all},
                "I3"|"I4"=>{
                    let slot=match o.site.split('.').nth(1){Some("H")=>1,Some("E")=>2,Some("J")=>3,Some("F")=>4,Some("C")=>5,Some("Q")=>6,Some("Y")=>7,_=>return Err("finish slot")};
                    if prefix=="I4"||o.site.ends_with(".helper.None"){1<<slot}
                    else if [".helper.project",".helper.Some",".pattern",".local"].iter().any(|s|o.site.ends_with(*s)){all&!((1<<(slot+1))-1)}
                    else{all&!((1<<slot)-1)}},
                "C2"=>if ["C2.item","C2.adapter","C2.adapter.match","C2.question"].contains(&o.site){spent}
                    else if ["C2.adapter.ok","C2.adapter.ok_result"].contains(&o.site){success}else{failure},
                "C3"=>success,_=>return Err("finish path")};
            if o.site=="C2.question"&&o.role!="control"{paths=match o.role{"flow"=>spent,"success"=>success,"residual"|"error"=>failure,_=>return Err("finish question role")};}
            if o.paths!=Some(paths){return Err("finish occurrence branch/path");}
        },
        "spend"=>{if o.instance!="spend"||o.paths.is_some(){return Err("spend provenance");}
            if o.role!="control"&&o.row!="SP11"{return Err("spend endpoint owner");}},
        "producer/issuer/seed"=>{if o.instance!=o.site||o.group!=o.site||o.row!=o.site||o.paths.is_some(){return Err("local summary provenance");}},
        _=>return Err("unexpected occurrence owner"),
    }}
    let cleanup:Vec<_>=occurrences.iter().filter(|o|o.owner=="spend"&&o.role=="deep-alternative")
        .map(|o|(o.site,o.role,o.index,o.group,o.row,o.multiplicity)).collect();
    if cleanup!=[("SP08.helper.drop","deep-alternative",0,"SP11","SP11",1),
        ("SP09.guard.drop","deep-alternative",0,"SP11","SP11",1),
        ("SP10.guard.drop","deep-alternative",0,"SP11","SP11",1)]{
        return Err("spend ordered alternate cleanup register");}Ok(())
}
fn full_ledger_audit(ledger:&expectation::Ledger)->Result<(),&'static str>{
    // Refold FIRST. Deletion/multiplicity/cleanup mutations must reach arithmetic
    // and the actual runtime rows, not stop at equality against a fresh builder.
    let ids:Vec<_>=ledger.rows.iter().map(|r|(r.id,r.payer)).collect();
    let checked=std::panic::catch_unwind(||expectation::checked_ledger(&ids,ledger.occurrences.clone())).map_err(|_|"invalid occurrence fold")?;
    runtime_partition_audit(&runtime_candidate_blocks(),&checked.rows)?;
    if checked.rows!=ledger.rows{return Err("full checked occurrence fold");}
    occurrence_partition_audit(&ledger.occurrences)?;
    let expected=full_candidate_oracle();
    if ledger.rows!=expected.rows{return Err("full keys/payers/multiplicity/KVPS");}
    if ledger.occurrences!=expected.occurrences{return Err("full occurrence ownership/multiplicity/endpoint");}Ok(())
}
fn wide_sum(xs:&[u128])->u128{xs.iter().copied().try_fold(0u128,|a,b|a.checked_add(b)).unwrap()}
fn independent_t_fields()->u128{
    fn header(t:&StageTOwner)->&Option<PH>{&t.header}fn experiment(t:&StageTOwner)->&Option<PE>{&t.experiment}
    fn successor(t:&StageTOwner)->&Option<PY>{&t.successor}fn phase(t:&StageTOwner)->&StageTPhase{&t.phase}
    fn initial(t:&StageTOwner)->&StageSOwner{&t.initial}
    fn field<T>(_:fn(&StageTOwner)->&T)->u128{size_of::<T>() as u128}
    wide_sum(&[field(header),field(experiment),field(successor),field(phase),field(initial)])
}
fn actual_header_metadata()->[u128;5]{
    let h=super::super::super::stage_t_header_census::COMPOSITION_SOURCE;
    [h.config_max as u128,h.schema_length as u128,h.manifest as u128,h.charge as u128,h.manifest_floor as u128]
}
fn metadata_audit(actual:[u128;5])->Result<(),&'static str>{
    let expected=super::super::super::stage_t_header_census::tests::producer_header_metadata_oracle();
    if actual!=expected{return Err("header window/schema/manifest/charge/floor");}Ok(())
}
#[test]
fn stage_t_producer_checked_candidates_independent_union_and_nominals(){
    assert_eq!(candidate_partition_audit(&pc::CANONICAL_ROWS),Ok(()));
    let ledger=full_candidate_oracle();assert_eq!(full_ledger_audit(&ledger),Ok(()));assert_eq!(ledger.rows.len(),47);
    assert_eq!(runtime_partition_audit(&runtime_candidate_blocks(),&ledger.rows),Ok(()));
    let mut i=[0u128;4];let mut c=[0u128;4];for row in &ledger.rows{
        assert_eq!(row.multiplicity,1);for lane in &row.kvps[..3]{u64::try_from(*lane).unwrap();}usize::try_from(row.kvps[3]).unwrap();
        match row.payer{"INITIAL"=>i=plus(i,row.kvps),"COMPLETE"=>c=plus(c,row.kvps),_=>assert_eq!(row.kvps,[0;4])}}
    assert_eq!(wide(pc::INITIAL),i);assert_eq!(wide(pc::COMPLETE),c);
    assert_eq!(pc::T_INITIAL_SEED,u64::try_from(wide_sum(&[original_source::STAGE_S_INITIAL_SEED as u128,i[0],i[1],i[2]])).unwrap());
    assert_eq!(pc::T_SUCCESSOR_COMPLETE,u64::try_from(wide_sum(&c[..3])).unwrap());
    let y=expectation::private_layouts();assert_eq!(y.whole,pa::<PY>());
    assert_eq!(y.fields.map(|f|f.0),["root","spent","charge"]);
    let payload=wide_sum(&[size_of::<PY>() as u128,y.field_sum,c[3]]);
    assert_eq!(pc::T_TOKEN_PAYLOAD,usize::try_from(payload).unwrap());
    assert_eq!(pc::T_TOKEN_CHILD,usize::try_from(wide_sum(&[payload,size_of::<PQ>() as u128])).unwrap());
    let terminal=wide_sum(&[super::super::bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD as u128,
        size_of::<StageTOwner>() as u128,independent_t_fields(),size_of::<PA>() as u128,i[3],c[3]]);
    assert_eq!(pc::T_TERMINAL_PAYLOAD,usize::try_from(terminal).unwrap());
    let metadata=super::super::super::stage_t_header_census::tests::producer_header_metadata_oracle();
    let [window,schema,manifest,charge,floor]=metadata;assert_eq!((window,schema,charge),(16384,"pllm.replicated-decoder.manifest.v1".len() as u128,size_of::<PQ>() as u128));
    assert_eq!(metadata_audit(actual_header_metadata()),Ok(()));
    assert_eq!(pc::COPY_WINDOW,usize::try_from(window).unwrap());assert_eq!(pc::COLLECTION_PAYLOAD,0);
    assert_eq!(pc::MANIFEST_PAYLOAD,usize::try_from(floor.max(wide_sum(&[manifest,schema,window]))).unwrap());
    // No claim that all simultaneously resident inherited phases fit. These
    // inequalities only expose outright candidate impossibility to acceptance.
    assert!(pc::T_INITIAL_SEED<=original_source::BOOTSTRAP_SOURCE_WORK,"candidate INITIAL exceeds preserved source-work cap");
    let mut largest:Vec<_>=ledger.rows.iter().map(|r|(r.id,r.payer,r.kvps[3])).collect();
    largest.sort_by(|a,b|b.2.cmp(&a.2).then_with(||a.0.cmp(b.0)));largest.truncate(6);
    // Supplemental diagnosis only. These are the existing independent header
    // oracle's occurrences, already joined above, including typed retirements.
    // Neither subtraction is a production credit or a different capacity test.
    let t09=ledger.rows.iter().find(|r|r.id=="T09").unwrap().kvps[3];
    let lookup_s=ledger.occurrences.iter().filter(|o|o.owner=="lookup").fold(0u128,|sum,o|
        sum.checked_add(o.kvps[3].checked_mul(o.multiplicity as u128).expect("lookup S multiplication")).expect("lookup S addition"));
    let lookup_byte_s=ledger.occurrences.iter().filter(|o|o.owner=="lookup"&&o.group=="lookup.byte").fold(0u128,|sum,o|
        sum.checked_add(o.kvps[3].checked_mul(o.multiplicity as u128).expect("lookup byte S multiplication")).expect("lookup byte S addition"));
    assert!(pc::T_TERMINAL_PAYLOAD<=super::MAX_PROGRAM_BYTES,
        "candidate terminal alone exceeds preserved program cap: total={} cap={} inherited_S_terminal={} sizeof_StageTOwner={} T_fields={} sizeof_PA={} I.S={} C.S={} T09.S={} FULLLOOKUP.S={} BYTEONLYLOOKUP.S={} terminal_minus_FULLLOOKUP={:?} terminal_minus_BYTEONLYLOOKUP={:?} largest_row_S={:?}",
        pc::T_TERMINAL_PAYLOAD,super::MAX_PROGRAM_BYTES,super::super::bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD,
        size_of::<StageTOwner>(),independent_t_fields(),size_of::<PA>(),i[3],c[3],t09,lookup_s,lookup_byte_s,
        terminal.checked_sub(lookup_s),terminal.checked_sub(lookup_byte_s),largest);
}

// Pinned ordinary macOS arm64 layout; also runs in the unfiltered test suite.
// No producer, original import, stage preparation, grant or role is constructed.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn stage_t_producer_pinned_compact_candidate_configured_grant_layout(){
    use pllm_models::{DecoderPlan,ModelOperation,ConfigLowererLimits};
    use pllm_models::source_work::{self,SourceInputLimits,BoundedSourceWorkError};
    use serde_json::Value;
    use super::super::super::stage_t_header_census::tests::{
        bounded_producer_header_oracle,producer_header_metadata_oracle};
    fn mul(a:u128,b:u128)->u128{a.checked_mul(b).expect("layout product")}
    fn sub(a:u128,b:u128)->u128{a.checked_sub(b).expect("layout subtraction")}
    fn narrow(a:u128)->usize{usize::try_from(a).expect("target layout range")}
    fn signed(a:u128)->i128{i128::try_from(a).expect("signed layout range")}
    fn allowance(cap:u128,used:u128)->i128{
        signed(cap).checked_sub(signed(used)).expect("signed allowance")
    }
    fn signed_add(a:i128,b:u128)->i128{a.checked_add(signed(b)).expect("signed layout addition")}

    // Same literal as tests/delegated_capacity.rs: Qwen/Qwen2.5-0.5B-Instruct,
    // revision 7ae557604adf67be50417f59c2c2f167def9a775,
    // config Git blob 0dbb161213629a23f0fc00ef286e6b1e366d180f.
    const CONFIG:&[u8]=br#"{
  "architectures": ["Qwen2ForCausalLM"], "attention_dropout": 0.0,
  "bos_token_id": 151643, "eos_token_id": 151645, "hidden_act": "silu",
  "hidden_size": 896, "initializer_range": 0.02, "intermediate_size": 4864,
  "max_position_embeddings": 32768, "max_window_layers": 21, "model_type": "qwen2",
  "num_attention_heads": 14, "num_hidden_layers": 24, "num_key_value_heads": 2,
  "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "sliding_window": 32768,
  "tie_word_embeddings": true, "torch_dtype": "bfloat16",
  "transformers_version": "4.43.1", "use_cache": true,
  "use_sliding_window": false, "vocab_size": 151936
}"#;
    // Ordinary test DOM only: never passed to a compiler importer/factory.
    let config:Value=serde_json::from_slice(CONFIG).unwrap();
    let dim=|key:&str|u128::from(config[key].as_u64().unwrap());
    let layers=dim("num_hidden_layers");
    assert_eq!((layers,dim("hidden_size"),dim("intermediate_size")),(24,896,4864));
    assert_eq!((dim("num_attention_heads"),dim("num_key_value_heads"),
        dim("hidden_size")/dim("num_attention_heads"),dim("vocab_size")),(14,2,64,151936));
    assert_eq!(config["tie_word_embeddings"],Value::Bool(true));
    assert!(config["rms_norm_eps"].is_number());
    let workload=DecoderWorkload{batch:1,max_input_tokens:4,max_new_tokens:2};
    assert_eq!((workload.batch,workload.max_input_tokens,workload.max_new_tokens),(1,4,2));

    #[derive(Clone,Copy,Debug,PartialEq,Eq)]
    struct Counts{raw:u128,spans:u128,objects:u128,entries:u128,arrays:u128,decoded:u128,depth:u128}
    // Independent semantic walk is applicable to this unique-key literal only;
    // not a replacement scanner for duplicate-key original byte documents.
    fn walk(v:&Value,active:u128,c:&mut Counts){
        c.spans=wide_sum(&[c.spans,1]);
        match v{
            Value::Object(m)=>{
                let active=wide_sum(&[active,1]);c.depth=c.depth.max(active);
                c.objects=wide_sum(&[c.objects,1]);
                for (key,value) in m{
                    c.entries=wide_sum(&[c.entries,1]);c.spans=wide_sum(&[c.spans,1]);
                    c.decoded=wide_sum(&[c.decoded,key.len() as u128]);walk(value,active,c);
                }
            },
            Value::Array(a)=>{
                let active=wide_sum(&[active,1]);c.depth=c.depth.max(active);
                c.arrays=wide_sum(&[c.arrays,a.len() as u128]);
                for value in a{walk(value,active,c);}
            },
            Value::String(s)=>c.decoded=wide_sum(&[c.decoded,s.len() as u128]),_=>{}
        }
    }
    let configuration=Counts{raw:622,spans:48,objects:1,entries:23,arrays:1,decoded:376,depth:2};
    let mut observed=Counts{raw:CONFIG.len() as u128,spans:0,objects:0,entries:0,arrays:0,decoded:0,depth:0};
    walk(&config,0,&mut observed);assert_eq!(observed,configuration);
    // Independently reproduced with Python json.dumps(json.loads(CONFIG),
    // sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    // allow_nan=False).encode(), matching delegated_source._canonical.
    // Pin bytes rather than assume serde's float spelling matches Python:
    // Python retains 0.0, 1000000.0 and the zero in 1e-06. No checkpoint read.
    const PYTHON_CANONICAL_CONFIG:&[u8]=br#"{"architectures":["Qwen2ForCausalLM"],"attention_dropout":0.0,"bos_token_id":151643,"eos_token_id":151645,"hidden_act":"silu","hidden_size":896,"initializer_range":0.02,"intermediate_size":4864,"max_position_embeddings":32768,"max_window_layers":21,"model_type":"qwen2","num_attention_heads":14,"num_hidden_layers":24,"num_key_value_heads":2,"rms_norm_eps":1e-06,"rope_theta":1000000.0,"sliding_window":32768,"tie_word_embeddings":true,"torch_dtype":"bfloat16","transformers_version":"4.43.1","use_cache":true,"use_sliding_window":false,"vocab_size":151936}"#;
    assert_eq!(PYTHON_CANONICAL_CONFIG.len(),557);
    let canonical_config:Value=serde_json::from_slice(PYTHON_CANONICAL_CONFIG).unwrap();
    assert_eq!(canonical_config,config);
    let canonical_configuration=Counts{raw:557,..configuration};
    let mut canonical_observed=Counts{raw:PYTHON_CANONICAL_CONFIG.len() as u128,
        spans:0,objects:0,entries:0,arrays:0,decoded:0,depth:0};
    walk(&canonical_config,0,&mut canonical_observed);
    assert_eq!(canonical_observed,canonical_configuration);
    // Independently caller-supplied counts and digest, NOT a Rust observation of
    // original experiment bytes, Compact selection, import or admitted input.
    const SUPPLIED_EXPERIMENT_SHA256:&str="53e40092021ca3182740f16000264e133a24a614f5f7773e192af6530b3a376e";
    let experiment=Counts{raw:693,spans:65,objects:14,entries:32,arrays:0,decoded:512,depth:5};
    let parser=crate::plan_input::json_layout_scalars().unwrap();
    let layouts=expectation::configured_layouts().unwrap();
    let tree=pllm_models::owned_backing::checked_tree_node_bytes::<(String,Value)>().unwrap() as u128;
    let validation_node=pllm_models::owned_backing::checked_tree_node_bytes::<(String,Vec<u64>)>().unwrap() as u128;
    let v=size_of::<Value>() as u128;
    let inline=wide_sum(&[size_of::<OwnedCharged<Vec<u8>>>() as u128,size_of::<PE>() as u128]);
    let j0=json::bootstrap_bytes().unwrap() as u128;
    let n0=parser.number_resources as u128;let v0=parser.frame_slots as u128;
    let variable=|c:Counts|wide_sum(&[c.raw,mul(c.spans,parser.span as u128),
        mul(wide_sum(&[c.objects,c.entries]),tree),mul(c.arrays,v),c.decoded]);
    let frames=|c:Counts|mul(mul(2,wide_sum(&[c.depth,2])),v0);
    let fixed_document=wide_sum(&[inline,j0,n0]);
    let c=wide_sum(&[variable(configuration),fixed_document,frames(configuration)]);
    let e=wide_sum(&[variable(experiment),fixed_document,frames(experiment)]);

    // Independent registered metadata formula, numeric epsilon, LastToken,
    // 4+2 and derived 5+1. No graph, quote or model factory is invoked.
    let operations=wide_sum(&[mul(28,layers),6]);
    let states=mul(2,layers);
    let config_nodes=sub(configuration.spans,configuration.entries);
    let attribute_nodes=wide_sum(&[mul(2,wide_sum(&[mul(layers,352),256])),mul(2,config_nodes)]);
    let retained_strings=mul(2,wide_sum(&[mul(wide_sum(&[layers,1]),4096),mul(wide_sum(&[mul(4,layers),1]),32)]));
    let retained=wide_sum(&[mul(attribute_nodes,v),mul(mul(2,operations),
        wide_sum(&[size_of::<ModelOperation>() as u128,512,8192])),mul(2,256<<10),mul(2,retained_strings)]);
    let keys=config.as_object().unwrap().keys().map(|k|k.len() as u128).collect::<Vec<_>>();
    let key_bytes=wide_sum(&keys);assert_eq!(key_bytes,337);
    let strings=sub(configuration.decoded,key_bytes);assert_eq!(strings,39);
    let extra_copy=wide_sum(&[mul(configuration.entries,tree),key_bytes,strings,mul(configuration.arrays,v)]);
    let validation_entries=wide_sum(&[mul(4,mul(2,operations)),mul(4,mul(4,states)),32]);
    let factory=wide_sum(&[mul(2,retained),mul(4,extra_copy),mul(validation_entries,validation_node),size_of::<DecoderPlan>() as u128]);
    let crossover=sub(factory,retained);

    // U is queried at F-R, not inferred from another test's workspace permission.
    // Small legal arithmetic bounds suffice: U is fixed by this target/features.
    let input=SourceInputLimits{max_nodes:1,max_payload_bytes:1,max_string_bytes:1,
        max_key_bytes:1,max_depth:1,max_traversal_work:1,max_total_work:u64::MAX,
        max_workspace_bytes:narrow(crossover)};
    let lowerer=ConfigLowererLimits{max_operations_per_phase:1,max_string_bytes:1,
        max_attribute_nodes:1,max_retained_strings:1,max_factory_bytes:1};
    let (u,excess)=match source_work::bootstrap_bounded(input,lowerer){
        Ok(result)=>{let u=result.bootstrap_bytes as u128;assert!(u<=crossover);(u,0)},
        Err(BoundedSourceWorkError::Workspace)=>{
            let result=source_work::bootstrap_bounded(SourceInputLimits{max_workspace_bytes:usize::MAX,..input},lowerer)
                .expect("only Workspace allows unbounded-layout retry");
            let u=result.bootstrap_bytes as u128;assert!(u>crossover);(u,sub(u,crossover))
        },
        other=>panic!("bootstrap layout query failed, neither branch established: {other:?}"),
    };

    // Candidate stock is independently bounded, never the selected frozen tariff.
    let ledger=full_candidate_oracle();
    let complete=ledger.rows.iter().filter(|r|r.payer=="COMPLETE").fold([0;4],|sum,r|plus(sum,r.kvps));
    assert_eq!(wide(pc::COMPLETE),complete);
    let local_initial=ledger.rows.iter().filter(|r|r.payer=="INITIAL"&&! ["T09","T09P"].contains(&r.id))
        .fold([0;4],|sum,r|plus(sum,r.kvps));
    let header=bounded_producer_header_oracle(6553);
    assert_eq!(header.rows.iter().map(|r|(r.id,r.payer)).collect::<Vec<_>>(),[("T09","INITIAL"),("T09P","INITIAL")]);
    let candidate_initial_stock=wide_sum(&[local_initial[3],px_total(&producer_oracles()[8])[3],header.rows[0].kvps[3],header.rows[1].kvps[3]]);
    let candidate_payload=wide_sum(&[super::super::bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD as u128,
        size_of::<StageTOwner>() as u128,independent_t_fields(),size_of::<PA>() as u128,candidate_initial_stock,complete[3]]);
    assert_eq!(candidate_payload,pc::T_EXPERIMENT_BOUNDED_TERMINAL_PAYLOAD as u128);
    let token=expectation::private_layouts();assert_eq!(token.whole,pa::<PY>());
    let q=size_of::<PQ>() as u128;
    let y=wide_sum(&[size_of::<PY>() as u128,token.field_sum,complete[3],q]);
    assert_eq!(y,pc::T_TOKEN_CHILD as u128);
    let [window,schema,manifest,charge,floor]=producer_header_metadata_oracle();
    assert_eq!(charge,q);assert_eq!(metadata_audit(actual_header_metadata()),Ok(()));
    let m=wide_sum(&[floor.max(wide_sum(&[manifest,schema,window])),q]);
    let r=wide_sum(&[original_source::STAGE_S_ROOT_PAYLOAD as u128,layouts.context_charged as u128]);
    let a=wide_sum(&[original_source::STAGE_S_ATTEMPT_PAYLOAD as u128,q]);
    let z=q;let k=layouts.cover_charged as u128;
    let request=super::super::super::super::request_source_limits(2).unwrap();
    let g=wide_sum(&[request.control_bytes as u128,q]);
    let s=layouts.configured_charged_test as u128;
    let l=layouts.control as u128;let arc=layouts.context_arc_header as u128;
    let k_sum=wide_sum(&[q,r,z,a,k,sub(m,window),sub(y,complete[3]),g,s,l,arc,
        fixed_document,frames(configuration)]);
    let k_pair=wide_sum(&[k_sum,fixed_document,frames(experiment)]);
    let native_ceiling=64u128<<20; // Algebraic reference only, not available capacity.
    let base=allowance(native_ceiling,wide_sum(&[candidate_payload,window,factory,window,complete[3],variable(configuration)]));
    let pair_rhs=base.checked_sub(signed(variable(experiment))).expect("pair allowance");
    let known_partial=wide_sum(&[q,r,a,z,mul(2,wide_sum(&[inline,j0]))]);
    let residual=pair_rhs.checked_sub(signed(known_partial)).expect("residual allowance");
    let rest=wide_sum(&[k,sub(m,window),sub(y,complete[3]),g,s,l,arc,mul(2,n0),
        frames(configuration),frames(experiment)]);
    assert_eq!(k_pair,wide_sum(&[known_partial,rest]));
    // Both branches are reported and reconciled. Actual Stage T B07 remains
    // unobserved; this fixture admits neither document.
    // Signed slack preserves negative results; no implicit empty-budget fit check.
    let factory_branch=allowance(native_ceiling,wide_sum(&[candidate_payload,q,r,e,c,m,z,a,k,y,g,s,l,arc,window,factory]));
    let retained_branch=allowance(native_ceiling,wide_sum(&[candidate_payload,q,r,e,c,m,z,a,k,y,g,s,l,arc,window,retained]));
    assert_eq!(signed_add(factory_branch,k_pair),pair_rhs);
    assert_eq!(retained_branch,signed_add(factory_branch,crossover));
    assert_eq!(factory.max(wide_sum(&[retained,u])),wide_sum(&[factory,excess]));

    // T07P accounting witness only. Query independent same-build resource
    // scalars, without constructing a budget, geometry owner or Stage T gate.
    // I+G predicts legacy root/controller co-residency, NOT observed Stage T B07.
    // Uppercase G differs from request-source grant g already included in Kpair.
    let initial_reserved=OwnedBudget::resources().unwrap().initial_reserved_bytes as u128;
    let geometry_controller=wide_sum(&[
        super::super::geometry_controller_floor().unwrap() as u128,
        super::super::additional_controller_bytes().unwrap() as u128,
        size_of::<OwnedExternalCharge>() as u128]);
    let legacy_b07=wide_sum(&[initial_reserved,geometry_controller]);
    let literal_b07_allowance=factory_branch.checked_sub(signed(excess)).unwrap();
    assert_eq!(literal_b07_allowance,
        pair_rhs.checked_sub(signed(wide_sum(&[k_pair,excess]))).unwrap());
    let canonical_c=wide_sum(&[variable(canonical_configuration),fixed_document,
        frames(canonical_configuration)]);
    let canonical_pair_rhs=allowance(native_ceiling,wide_sum(&[candidate_payload,
        window,factory,window,complete[3],variable(canonical_configuration),variable(experiment)]));
    let canonical_b07_allowance=canonical_pair_rhs.checked_sub(signed(wide_sum(&[k_pair,excess]))).unwrap();
    let canonical_factory_branch=allowance(native_ceiling,wide_sum(&[candidate_payload,
        q,r,e,canonical_c,m,z,a,k,y,g,s,l,arc,window,factory]));
    assert_eq!(canonical_b07_allowance,canonical_factory_branch.checked_sub(signed(excess)).unwrap());
    assert_eq!(sub(c,canonical_c),65);
    assert_eq!(canonical_b07_allowance,signed_add(literal_b07_allowance,65));
    for (encoding,allowed,rhs) in [("literal-622",literal_b07_allowance,pair_rhs),
        ("Python-canonical-557",canonical_b07_allowance,canonical_pair_rhs)]{
        // Signed arithmetic deliberately keeps negative allowances/slack.
        let slack=allowed.checked_sub(signed(legacy_b07)).unwrap();
        let one_over=allowed.checked_add(1).unwrap();
        assert_eq!(allowed.checked_sub(allowed),Some(0));
        assert_eq!(allowed.checked_sub(one_over),Some(-1));
        let total=|b07:i128|signed_add(signed_add(b07,k_pair),excess);
        assert_eq!(total(allowed),rhs);
        assert_eq!(total(one_over),rhs.checked_add(1).unwrap());
        let fits=|b07:i128|total(b07)<=rhs;
        assert!(fits(allowed));assert!(!fits(one_over));
        assert_eq!(fits(signed(legacy_b07)),slack>=0);
        eprintln!("TEST-ONLY T07P {encoding}: I={initial_reserved} G={geometry_controller} predicted legacy B07=I+G={legacy_b07}; B07 allowance={allowed}; signed legacy slack={slack}; exact boundary passes, one-byte-over fails algebra only; no observed Stage T production gate/admission");
    }

    // Historical decimals are cross-checks ONLY after all relevant anchors match.
    let predecessor=[size_of::<usize>(),size_of::<String>(),size_of::<Vec<u64>>(),size_of::<Value>(),
        size_of::<ModelOperation>(),size_of::<DecoderPlan>(),size_of::<PQ>(),parser.span,
        narrow(tree),narrow(validation_node)]==[8,24,24,32,128,384,16,48,1152,1024];
    if predecessor{
        assert_eq!((retained,factory,crossover),(13481152,33443680,19962528));
        assert_eq!((variable(configuration),variable(experiment)),(30982,57317));
        if (original_source::STAGE_S_ROOT_PAYLOAD,original_source::STAGE_S_ATTEMPT_PAYLOAD,
            layouts.context_charged,inline,j0,candidate_payload,complete[3])==
            (22947,1139,976,360,16155,29895374,26344){
            assert_eq!((base,pair_rhs,known_partial,residual),(3679716,3622399,58140,3564259));
            assert_eq!((literal_b07_allowance,canonical_b07_allowance),(2_818_707,2_818_772));
        }
    }
    eprintln!("TEST-ONLY Configured layout (retirement observer included), not production: S={s} Context={} L={l} A={arc}; supplied experiment sha256={SUPPLIED_EXPERIMENT_SHA256} counts={experiment:?}; E={e} C={c}; candidate={candidate_payload} F={factory} R={retained} F-R={crossover} U={u} excess={excess}; K={k_sum} Kpair={k_pair}; B07+Kpair+excess <= {pair_rhs}; known_partial={known_partial} residual={residual}; branches: B07 <= {factory_branch}, B07+U <= {retained_branch}; predecessor model anchors={predecessor}; B07 unknown, no native fit/admission claim",layouts.context_charged);
    eprintln!("named layout terms: q={q} r={r} z={z} a={a} k={k} m={m} y={y} g={g} S_test={s} L={l} A={arc} I0={inline} J0={j0} N0={n0} V0={v0} span={} window={window} COMPLETE.stock={} config_frames={} experiment_frames={}",parser.span,complete[3],frames(configuration),frames(experiment));
}

#[test]
fn stage_t_producer_experiment_bounded_terminal_layout_oracle(){
    use super::super::super::stage_t_header_census::tests::bounded_producer_header_oracle;
    // Independent grammar cost in wide arithmetic: braces, quotes, colon,
    // shortest value and intervening commas. Do not take n from the witness.
    let bytes=32u128.checked_mul(1024).unwrap();
    let cost=|m:u128|wide_sum(&[2,m.checked_mul(2).unwrap(),m,m,m.checked_sub(1).unwrap()]);
    let n=6553u128;
    assert!(cost(n)<=bytes && cost(n+1)>bytes);
    assert_eq!(original_source::IMPORTED_EXPERIMENT_OBJECT_BOUND.members() as u128,n);
    let baseline=full_candidate_oracle();
    assert_eq!(runtime_partition_audit(&runtime_candidate_blocks(),&baseline.rows),Ok(()));
    let sum_rows=|payer,header:bool|baseline.rows.iter().filter(|r|r.payer==payer &&
        (header || !["T09","T09P"].contains(&r.id))).fold([0;4],|sum,r|plus(sum,r.kvps));
    let initial=sum_rows("INITIAL",true);
    let complete=sum_rows("COMPLETE",true);
    // No discounted work lane, even though the stock-only quote is smaller.
    assert_eq!(wide(pc::INITIAL),initial);
    assert_eq!(wide(pc::COMPLETE),complete);
    assert_eq!(pc::T_INITIAL_SEED as u128,wide_sum(&[original_source::STAGE_S_INITIAL_SEED as u128,initial[0],initial[1],initial[2]]));
    assert_eq!(pc::T_SUCCESSOR_COMPLETE as u128,wide_sum(&complete[..3]));
    let local=sum_rows("INITIAL",false)[3];
    let caller=px_total(&producer_oracles()[8])[3];
    let terminal=|members|{
        let h=bounded_producer_header_oracle(members);
        assert_eq!(h.rows.iter().map(|r|(r.id,r.payer)).collect::<Vec<_>>(),[("T09","INITIAL"),("T09P","INITIAL")]);
        let stock=wide_sum(&[local,caller,h.rows[0].kvps[3],h.rows[1].kvps[3]]);
        usize::try_from(wide_sum(&[super::super::bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD as u128,
            size_of::<StageTOwner>() as u128,independent_t_fields(),size_of::<PA>() as u128,stock,complete[3]])).unwrap()
    };
    assert_eq!(pc::T_TERMINAL_PAYLOAD,terminal(65536));
    assert_eq!(pc::T_EXPERIMENT_BOUNDED_TERMINAL_PAYLOAD,terminal(n));
    assert!(pc::T_EXPERIMENT_BOUNDED_TERMINAL_PAYLOAD<pc::T_TERMINAL_PAYLOAD);
}

#[test]
fn stage_t_producer_full_expected_owner_ledger_mutations_and_wide_overflow(){
    let original=full_candidate_oracle();assert_eq!(full_ledger_audit(&original),Ok(()));
    for id in ["T09","T09P","T11.C1","SP00","SP11"]{
        let mut bad=original.clone();bad.rows.retain(|r|r.id!=id);assert!(full_ledger_audit(&bad).is_err());
        let mut bad=original.clone();let row=bad.rows.iter().find(|r|r.id==id).unwrap().clone();bad.rows.push(row);assert!(full_ledger_audit(&bad).is_err());
        let mut bad=original.clone();let r=bad.rows.iter_mut().find(|r|r.id==id).unwrap();r.payer=if r.payer=="INITIAL"{"COMPLETE"}else{"INITIAL"};assert!(full_ledger_audit(&bad).is_err());}
    let mut bad=original.clone();bad.rows.iter_mut().find(|r|r.id=="T11.C1").unwrap().kvps[0]=1;assert!(full_ledger_audit(&bad).is_err());
    let mut bad=original.clone();bad.rows[0].multiplicity=2;assert!(full_ledger_audit(&bad).is_err());
    let mut bad=original.clone();bad.occurrences[0].multiplicity+=1;assert_eq!(full_ledger_audit(&bad),Err("runtime key/payer/multiplicity/KVPS"));
    let mut bad=original.clone();let i=bad.occurrences.iter().position(|o|o.role!="control").unwrap();bad.occurrences.remove(i);assert_eq!(full_ledger_audit(&bad),Err("runtime key/payer/multiplicity/KVPS"));
    for owner in ["original","header","lookup","leaves","callable","finish","spend"]{
        let mut bad=original.clone();let i=bad.occurrences.iter().position(|o|o.owner==owner&&o.role!="control").unwrap();
        bad.occurrences.remove(i);assert_eq!(full_ledger_audit(&bad),Err("runtime key/payer/multiplicity/KVPS"));}
    for site in ["SP08.helper.drop","SP09.guard.drop","SP10.guard.drop"]{
        let mut bad=original.clone();bad.occurrences.retain(|o|o.site!=site);assert_eq!(full_ledger_audit(&bad),Err("runtime key/payer/multiplicity/KVPS"));}
    let ids:Vec<_>=original.rows.iter().map(|r|(r.id,r.payer)).collect();
    let mut overflow=original.occurrences.clone();overflow[0].kvps[2]=u128::MAX;overflow[0].multiplicity=2;
    assert!(std::panic::catch_unwind(||expectation::checked_ledger(&ids,overflow)).is_err());
    let mut overflow=original.occurrences.clone();let a=overflow.iter().position(|o|o.row=="T09").unwrap();
    overflow[a].kvps[0]=u128::MAX;overflow[a].multiplicity=1;
    assert!(std::panic::catch_unwind(||expectation::checked_ledger(&ids,overflow)).is_err());
    assert!(std::panic::catch_unwind(||wide_sum(&[u128::MAX,1])).is_err()); // field/payload/metadata addition
    let metadata=actual_header_metadata();assert_eq!(metadata_audit(metadata),Ok(()));
    for i in 0..5{let mut wrong=metadata;wrong[i]+=1;assert_eq!(metadata_audit(wrong),Err("header window/schema/manifest/charge/floor"));}
}
#[test]
fn stage_t_producer_runtime_blocks_and_equal_cost_occurrence_partition_mutations(){
    let ledger=full_candidate_oracle();let blocks=runtime_candidate_blocks();assert_eq!(runtime_partition_audit(&blocks,&ledger.rows),Ok(()));
    let mut bad=blocks.clone();bad[5].pop();assert!(runtime_partition_audit(&bad,&ledger.rows).is_err()); // omitted T07P slice
    let mut bad=blocks.clone();let peak=bad[5].pop().unwrap();bad[6].insert(0,peak);assert!(runtime_partition_audit(&bad,&ledger.rows).is_err());
    let mut bad=blocks.clone();bad[5].swap(0,1);assert!(runtime_partition_audit(&bad,&ledger.rows).is_err());
    let mut bad=blocks.clone();bad.swap(5,6);assert!(runtime_partition_audit(&bad,&ledger.rows).is_err());
    let mut bad=blocks.clone();let duplicate=bad[0][0];bad[0][1]=duplicate;assert!(runtime_partition_audit(&bad,&ledger.rows).is_err());
    let mut bad=blocks.clone();bad[0][0].id=SiteId::RetirementInitial(99);assert_eq!(runtime_partition_audit(&bad,&ledger.rows),Err("runtime unknown key"));
    let mut bad=blocks.clone();bad[5][1].payer=Payer::Complete;assert!(runtime_partition_audit(&bad,&ledger.rows).is_err());
    let mut bad=blocks.clone();bad[5][0].row.0+=1;assert!(runtime_partition_audit(&bad,&ledger.rows).is_err());
    let a=ledger.occurrences.iter().find(|o|o.owner=="header"&&o.site=="HC03.cap.Bounds"&&o.role=="control").unwrap();
    let b=ledger.occurrences.iter().find(|o|o.owner=="header"&&o.site=="HC04.capacity.Bounds"&&o.role=="control").unwrap();assert_eq!(a.kvps,b.kvps);
    let mut bad=ledger.clone();for o in &mut bad.occurrences{if o.owner=="header"{match o.site{
        "HC03.cap.Bounds"=>o.row="T09","HC04.capacity.Bounds"=>o.row="T09P",_=>{}}}}
    let ids:Vec<_>=bad.rows.iter().map(|r|(r.id,r.payer)).collect();
    assert_eq!(expectation::checked_ledger(&ids,bad.occurrences.clone()).rows,ledger.rows); // equal prices really survive numeric comparison
    assert_eq!(full_ledger_audit(&bad),Err("header occurrence peak identity/path"));
    let mut bad=ledger.clone();let flow=bad.occurrences.iter_mut().find(|o|o.owner=="finish"&&o.site=="C2.question"&&o.role=="flow").unwrap();
    flow.paths=Some(256);assert_eq!(full_ledger_audit(&bad),Err("finish occurrence branch/path"));
    let mut bad=ledger.clone();bad.occurrences.iter_mut().find(|o|o.owner=="finish"&&o.site=="I3.H.loan").unwrap().group="T11.I4";
    assert_eq!(full_ledger_audit(&bad),Err("finish occurrence group/endpoint"));
    let a=ledger.occurrences.iter().position(|o|o.owner=="spend"&&o.site=="SP09.guard.drop"&&o.role=="deep-alternative").unwrap();
    let b=ledger.occurrences.iter().position(|o|o.owner=="spend"&&o.site=="SP10.guard.drop"&&o.role=="deep-alternative").unwrap();
    assert_eq!(ledger.occurrences[a].kvps,ledger.occurrences[b].kvps);
    let mut bad=ledger.clone();bad.occurrences.swap(a,b);
    assert_eq!(full_ledger_audit(&bad),Err("spend ordered alternate cleanup register"));
    let header=include_str!("../../source_entry_ingress.rs");let finish=include_str!("finish_census.rs");
    assert_eq!(actual_routing_audit(header,finish),Ok(()));
    let old="equal(x.0,\"HC\") && prefix(s.0,\"HC03.\")";
    let bad=header.replace(old,"equal(x.0,\"HC\") && ((prefix(s.0,\"HC03.\") && !equal(s.0,\"HC03.cap.Bounds\")) || equal(s.0,\"HC04.capacity.Bounds\"))");
    assert_ne!(bad,header);assert_eq!(actual_routing_audit(&bad,finish),Err("actual header occurrence routing"));
    // Actual site indices 8/21 are the two independently checked equal-layout
    // Error bindings. Change only the consumer's destinations, not the sites.
    let a=ledger.occurrences.iter().find(|o|o.owner=="finish"&&o.site=="I2.Binding"&&o.role=="operand").unwrap();
    let b=ledger.occurrences.iter().find(|o|o.owner=="finish"&&o.site=="I4.H.Binding"&&o.role=="operand").unwrap();assert_eq!(a.kvps,b.kvps);
    let bad=finish.replace("let g = endpoint_group(s.group);","let g = match i { 8 => 3, 21 => 1, _ => endpoint_group(s.group) };");
    assert_ne!(bad,finish);assert_eq!(actual_routing_audit(header,&bad),Err("actual finish retirement destination fold"));
}
#[test]
fn stage_t_producer_candidate_partition_rejects_shifts_duplicates_refunds(){
    let original=pc::CANONICAL_ROWS.to_vec();for id in [SiteId::T00,SiteId::T06,SiteId::T07P,SiteId::T08,SiteId::RetirementComplete(3)]{
        let mut bad=original.clone();bad.retain(|r|r.id!=id);assert_eq!(candidate_partition_audit(&bad),Err(id));
        let mut bad=original.clone();let r=*bad.iter().find(|r|r.id==id).unwrap();bad.push(r);assert_eq!(candidate_partition_audit(&bad),Err(id));
        let mut bad=original.clone();bad.iter_mut().find(|r|r.id==id).unwrap().payer=Payer::External;assert_eq!(candidate_partition_audit(&bad),Err(id));
        let mut bad=original.clone();bad.iter_mut().find(|r|r.id==id).unwrap().row.2-=1;assert_eq!(candidate_partition_audit(&bad),Err(id));
    }
    assert_eq!(pc::CANONICAL_ROWS.iter().filter(|r|r.id==SiteId::T07P).count(),1);
    assert_eq!(FINISH.rows.iter().filter(|r|matches!(r.id,SiteId::Spend(_))).count(),12);
}
#[test]
fn stage_t_producer_const_entry_partition_and_checked_overflow_mutations(){
    use std::panic::catch_unwind;
    // These are the very const functions used by INITIAL/COMPLETE, not a second
    // test validator or an external compile-fail driver.
    pc::validate_canonical(&pc::CANONICAL_ROWS);
    assert_eq!(pc::fold(&pc::CANONICAL_ROWS,Payer::Initial),pc::INITIAL);
    let original=pc::CANONICAL_ROWS.to_vec();
    let mut variants=Vec::new();let mut missing=original.clone();missing.pop();variants.push(missing);
    let mut duplicate=original.clone();duplicate[10].id=SiteId::T07;variants.push(duplicate);
    let mut unknown=original.clone();unknown[10].id=SiteId::T09;variants.push(unknown);
    let mut payer=original.clone();payer[10].payer=Payer::Complete;variants.push(payer);
    let mut order=original.clone();order.swap(0,1);variants.push(order);
    for bad in variants{assert!(catch_unwind(||pc::fold(&bad,Payer::Initial)).is_err());}
    for cell in 0..4{let mut bad=original.clone();match cell{
        0=>bad[0].row.0=u64::MAX,1=>bad[0].row.1=u64::MAX,2=>bad[0].row.2=u64::MAX,_=>bad[0].row.3=usize::MAX}
        assert!(catch_unwind(||pc::fold(&bad,Payer::Initial)).is_err());}
    let mut multiply=pc::T00.to_vec();multiply[0].count=usize::MAX;
    assert!(catch_unwind(||pc::total(&multiply)).is_err());
    assert!(catch_unwind(||pc::token_payload(usize::MAX,1,1)).is_err());
    assert!(catch_unwind(||pc::token_child(usize::MAX,1)).is_err());
    assert!(catch_unwind(||pc::terminal_payload(1,1,1,1,usize::MAX,1)).is_err());
    assert!(catch_unwind(||pc::manifest_payload(usize::MAX,1,1,1)).is_err());
    // Exact representable boundaries remain values; no zero/MAX fallback.
    assert_eq!(pc::token_child(usize::MAX-1,1),usize::MAX);
    assert_eq!(pc::token_payload(usize::MAX-2,1,1),usize::MAX);
}

fn ptokens(source:&str)->Vec<String>{
    let mut chars=source.chars().peekable();let mut out=Vec::new();
    while let Some(c)=chars.next(){if c.is_whitespace(){continue;}
        if c=='/'&&chars.peek()==Some(&'/'){chars.next();while chars.next().is_some_and(|x|x!='\n'){}continue;}
        if c.is_alphanumeric()||c=='_' {let mut word=String::from(c);while chars.peek().is_some_and(|x|x.is_alphanumeric()||*x=='_'){word.push(chars.next().unwrap());}out.push(word);}
        else{out.push(c.to_string());}}
    out
}
fn prepare_macro(source:&str,name:&str,expected:&str)->Result<String,&'static str>{
    let all=ptokens(source);let start=all.windows(4).position(|w|w==["macro_rules","!",name,"{"]).ok_or("selected macro absent")?;
    let mut depth=0;let mut end=start+3;for (i,t) in all.iter().enumerate().skip(start+3){
        if t=="{"{depth+=1;}if t=="}"{depth-=1;if depth==0{end=i+1;break;}}}
    let definition=&all[start..end];if definition!=ptokens(expected){return Err("selected macro changed");}
    let arrow=definition.windows(3).position(|w|w==["=",">","{"]).ok_or("macro body absent")?+3;
    let mut depth=1;let mut end=arrow;while end<definition.len(){
        if definition[end]=="{"{depth+=1;}if definition[end]=="}"{depth-=1;if depth==0{break;}}end+=1;}
    Ok(definition[arrow..end].join(" "))
}
fn prepare_matcher(source:&str)->Result<(),&'static str>{
    let ts=ptokens(source);let start=ts.windows(4).position(|w|w==["macro_rules","!","define_stage_prepare","{"]).ok_or("prepare matcher absent")?+4;
    let end=start+ts[start..].windows(3).position(|w|w==["=",">","{"]).ok_or("prepare matcher absent")?;
    if ts[start..end]!=ptokens(r#"($name:ident, [$($vis:tt)*], $owner_ty:ty, [$($path:ident),*], $seed:ident,
        $terminal_bytes:expr, $bounds:ident, $binding:ident,
        ($budget:ident,$workload:ident,$cap:ident,$experiment:ident,$configuration:ident,$owner:ident,
         $terminal:ident,$root_charge:ident,$charge:ident,$attempt_charge:ident,$admission:ident,
         $phase:ident,$bytes:ident,$working:ident,$prepared:ident,$limits:ident,$storage:ident,$request:ident,$cover:ident),
        [$($params:tt)*], [$($guard_before:tt)*], [$($guard_after:tt)*], [$($phase_extra:tt)*],
        [$($retain:tt)*], [$($borrow:tt)*], [$($policy_experiment:tt)*],
        [$($header:tt)*], [$($token_bytes:tt)*], [$($peak:tt)*], [$($tail:tt)*])"#){return Err("prepare matcher changed");}Ok(())
}
fn prepare_transcriber_audit(source:&str)->Result<(),&'static str>{
    let body=source.split("    $($vis)* fn $name(").nth(1)
        .and_then(|s|s.split("\n    }\n    };\n}").next()).ok_or("prepare ordered transcriber")?;
    let actual=format!("$($vis)* fn $name({body}\n}}");
    // S erases these slots. Check the original ordered transcriber as well as
    // its S expansion and the independently checked complete T invocation.
    let expected=r#"$($vis)* fn $name(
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
    }"#;
    if ptokens(&actual)!=ptokens(expected){return Err("prepare ordered transcriber");}Ok(())
}
fn expand_prepare_s_from(source:&str)->Result<String,&'static str>{
    prepare_matcher(source)?;
    let bounds=prepare_macro(source,"prepare_bounds_s","macro_rules! prepare_bounds_s { () => { |_| Error::Bounds }; }")?;
    let binding=prepare_macro(source,"prepare_binding_s","macro_rules! prepare_binding_s { () => { |_| Error::Binding }; }")?;
    let facade=source.split("define_stage_prepare!(prepare_stage_s,").nth(1).ok_or("S selection changed")?;
    let selected=facade.split("(budget").next().unwrap();
    if ptokens(selected)!=ptokens("[pub(super)], StageSOwner, [], new_stage_s, bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD, prepare_bounds_s, prepare_binding_s,"){
        return Err("S selection changed");}
    let body=source.split("    $($vis)* fn $name(").nth(1).unwrap().split("\n    }\n    };\n}").next().unwrap();
    let mut text=format!("$($vis)* fn $name({body}\n}}");
    text=text.replace("$owner$(.$path)*","owner");
    for (key,value) in [
        ("$($vis)*","pub(super)"),("$($params)*",""),("$($guard_before)*",""),("$($guard_after)*",""),
        ("$($phase_extra)*",""),("$($retain)*",""),("$($borrow)*",""),("$($policy_experiment)*","&experiment"),
        ("$($header)*",""),("$($token_bytes)*",""),("$($peak)*",""),
        ("$($tail)*","original_source::consume_stage_s::<MAX_PROGRAM_BYTES>(admission, prepared, working, limits, request, cover, &mut owner.source).map_err(|_| Error::Binding)"),
        ("$bounds!()",bounds.as_str()),("$binding!()",binding.as_str()),
        ("$terminal_bytes","bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD"),("$owner_ty","StageSOwner"),
        ("$root_charge","root_charge"),("$attempt_charge","attempt_charge"),("$configuration","configuration"),
        ("$experiment","experiment"),("$admission","admission"),("$terminal","terminal"),("$workload","workload"),
        ("$prepared","prepared"),("$working","working"),("$request","request"),("$storage","storage"),("$limits","limits"),
        ("$charge","charge"),("$budget","budget"),("$phase","phase"),("$bytes","bytes"),("$cover","cover"),
        ("$owner","owner"),("$cap","user_source_cap"),("$seed","new_stage_s"),("$name","prepare_stage_s")]{text=text.replace(key,value);}
    assert!(!text.contains('$'));Ok(text)
}
fn expand_prepare_s()->String{expand_prepare_s_from(include_str!("../../source_geometry.rs")).unwrap()}
const PREPARE_S_BEFORE:&str=r#"
pub(super) fn prepare_stage_s(
    budget: &OwnedBudget, workload: DecoderWorkload, user_source_cap: u64,
    experiment: &[u8], configuration: &[u8], owner: &mut StageSOwner,
) -> Result<(), Error> {
    let terminal = budget.charge_external(bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD)
        .map_err(|_| Error::Bounds)?;
    if !matches!(owner.phase, StageSPhase::Fresh)
        || owner.admission.is_some() || owner.source.is_some() || owner.cover.is_some()
        || owner.root_charge.is_some() || owner.attempt_charge.is_some() || owner.terminal.is_some()
    { return Err(Error::Binding); }
    owner.terminal = Some(terminal);
    owner.phase = StageSPhase::Entered;
    owner.root_charge = Some(budget.charge_external(original_source::STAGE_S_ROOT_PAYLOAD)
        .map_err(|_| Error::Bounds)?);
    owner.attempt_charge = Some(budget.charge_external(original_source::STAGE_S_ATTEMPT_PAYLOAD)
        .map_err(|_| Error::Bounds)?);
    let root_charge = match owner.root_charge.take() {
        Some(charge) => charge, None => return Err(Error::Binding),
    };
    owner.admission = Some(original_source::SourceAdmission::new_stage_s(root_charge, workload, user_source_cap)
        .map_err(|_| Error::Binding)?);
    let attempt_charge = match owner.attempt_charge.take() {
        Some(charge) => charge, None => return Err(Error::Binding),
    };
    let admission = match owner.admission.as_mut() {
        Some(admission) => admission, None => return Err(Error::Binding),
    };
    let terminal = match owner.terminal.as_ref() {
        Some(terminal) => terminal, None => return Err(Error::Binding),
    };
    let mut phase = admission.reserve_byte_ingress_stage_s(attempt_charge, terminal)
        .map_err(|_| Error::Binding)?;
    let bytes = phase.byte_ingress_working_bytes(admission, terminal).map_err(|_| Error::Binding)?;
    let working = budget.charge_external(bytes).map_err(|_| Error::Bounds)?;
    let experiment = phase.import_experiment(admission, budget, terminal, experiment, working)
        .map_err(|_| Error::Binding)?;
    let bytes = phase.byte_ingress_working_bytes(admission, terminal).map_err(|_| Error::Binding)?;
    let working = budget.charge_external(bytes).map_err(|_| Error::Bounds)?;
    let prepared = phase.acquire_configuration(admission, budget, terminal, configuration, working)
        .map_err(|_| Error::Binding)?;
    let (limits, storage) = source_policy::bootstrap_choice(&experiment, &prepared, None, workload)?;
    if storage != SourceStorage::Compact { return Err(Error::Binding); }
    let request = request_source_limits(workload.max_new_tokens)?;
    let bytes = admission.request_bootstrap_bytes_bounded(&prepared, limits, request)
        .map_err(|_| Error::Binding)?;
    let mut working = budget.charge_external(bytes).map_err(|_| Error::Bounds)?;
    owner.cover = Some(admission.reserve_request_cover_bounded(&prepared, &mut working)
        .map_err(|_| Error::Binding)?);
    let admission = match owner.admission.as_ref() {
        Some(admission) => admission, None => return Err(Error::Binding),
    };
    let cover = match owner.cover.as_mut() {
        Some(cover) => cover, None => return Err(Error::Binding),
    };
    original_source::consume_stage_s::<MAX_PROGRAM_BYTES>(admission, prepared, working, limits,
        request, cover, &mut owner.source).map_err(|_| Error::Binding)
}"#;
#[test]
fn stage_t_producer_legacy_complete_prepare_expansion_and_s_facade(){
    let expanded=expand_prepare_s();assert_eq!(ptokens(&expanded),ptokens(PREPARE_S_BEFORE));
    let facade=include_str!("../../source_geometry.rs").split("define_stage_prepare!(prepare_stage_s,").nth(1).unwrap().split("\n\n#[path").next().unwrap();
    assert_eq!(ptokens(&format!("define_stage_prepare!(prepare_stage_s,{facade}")),ptokens(r#"
    define_stage_prepare!(prepare_stage_s, [pub(super)], StageSOwner, [], new_stage_s,
        bounded_model_capacity::STAGE_S_TERMINAL_PAYLOAD, prepare_bounds_s, prepare_binding_s,
        (budget,workload,user_source_cap,experiment,configuration,owner,terminal,root_charge,charge,
         attempt_charge,admission,phase,bytes,working,prepared,limits,storage,request,cover),
        [], [], [], [], [], [], [&experiment], [], [], [], [
            original_source::consume_stage_s::<MAX_PROGRAM_BYTES>(admission, prepared, working, limits,
                request, cover, &mut owner.source).map_err(|_| Error::Binding)
        ]);
    "#));
    assert_ne!(ptokens(&expanded.replace("reserve_byte_ingress_stage_s","reserve_byte_ingress")),ptokens(PREPARE_S_BEFORE));
    let actual=include_str!("../../source_geometry.rs");
    for (old,new) in [("prepare_bounds_s { () => { |_| Error::Bounds", "prepare_bounds_s { () => { |_| Error::Binding"),
        ("prepare_binding_s { () => { |_| Error::Binding", "prepare_binding_s { () => { |_| Error::Bounds")]{
        let bad=actual.replace(old,new);assert_ne!(bad,actual);
        assert_eq!(expand_prepare_s_from(&bad),Err("selected macro changed"));}
    let bad=actual.replace("prepare_bounds_s, prepare_binding_s,","prepare_bounds_s, prepare_bounds_s,");
    assert_ne!(bad,actual);assert_eq!(expand_prepare_s_from(&bad),Err("S selection changed"));
    for (old,new) in [
        ("$bounds:ident, $binding:ident","$binding:ident, $bounds:ident"),
        ("$budget:ident,$workload:ident","$workload:ident,$budget:ident"),
        ("[$($token_bytes:tt)*], [$($peak:tt)*]","[$($peak:tt)*], [$($token_bytes:tt)*]")]{
        let bad=actual.replace(old,new);assert_ne!(bad,actual);assert_eq!(expand_prepare_s_from(&bad),Err("prepare matcher changed"));}
}
fn selected_t_occurrences(source:&str)->Result<(),&'static str>{
    let ts=ptokens(source);let marker=ptokens("define_stage_prepare!(prepare_stage_t");
    let starts:Vec<_>=ts.windows(marker.len()).enumerate().filter(|(_,w)|*w==marker.as_slice()).map(|(i,_)|i).collect();
    if starts.len()!=1{return Err("T ordered selected occurrences");}
    let start=starts[0];let mut depth=0;let mut end=None;
    for (i,t) in ts.iter().enumerate().skip(start+2){match t.as_str(){"("=>depth+=1,
        ")"=>{depth-=1;if depth==0{end=Some(i+1);break;}},_=>{}}}
    let end=end.ok_or("T ordered selected occurrences")?;
    if ts.get(end).map(String::as_str)!=Some(";"){return Err("T ordered selected occurrences");}
    // Complete ordered hook selection, not a set of required substrings. A
    // repeated conversion legally shadows rows, but creates another real call.
    let expected=r#"define_stage_prepare!(prepare_stage_t, [], StageTOwner, [initial], new_stage_t,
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
            if session == [0;32] || identity == [0;32] || composition == [0;32] { return Err(Error::Binding); }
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
                limits, request, cover, &mut owner.initial.source, &mut owner.successor).map_err(stage_t_binding)?;
            let source = match owner.initial.source.as_ref() { Some(source) => source, None => return Err(Error::Binding), };
            let experiment = match owner.experiment.as_ref() { Some(experiment) => experiment, None => return Err(Error::Binding), };
            let header = original_source::build_stage_t_header(admission, source, experiment, budget,
                rows, outputs, session, identity, composition, manifest_charge, collection_charge)?;
            owner.header = Some(header);
            owner.finish()
        ]);"#;
    if ts[start..=end]!=ptokens(expected){return Err("T ordered selected occurrences");}Ok(())
}
fn producer_source_audit(source:&str)->Result<(),&'static str>{
    let text=ptokens(source).join(" ");
    for (pin,why) in [
        ("fn stage_t_bounds<E>(_: E) -> Error { Error::Bounds }","bounds item body"),
        ("fn stage_t_binding<E>(_: E) -> Error { Error::Binding }","binding item body"),
        ("define_stage_prepare!(prepare_stage_t, [], StageTOwner, [initial], new_stage_t,","T selection"),
        ("T_TERMINAL_PAYLOAD, prepare_bounds_t, prepare_binding_t, (budget,workload,user_source_cap,experiment,configuration,owner,terminal,root_charge,charge, attempt_charge,admission,phase,bytes,working,prepared,limits,storage,request,cover)","T positional forwarding"),
        ("session: [u8;32], identity: [u8;32], composition: [u8;32],","owner-last extra parameters"),
        ("!matches!(owner.phase, StageTPhase::Fresh) ||","outer entry"),
        ("|| owner.header.is_some() || owner.experiment.is_some() || owner.successor.is_some()","occupied outer slots"),
        ("owner.phase = StageTPhase::Entered;","outer phase"),("owner.experiment = Some(experiment);","retained experiment"),
        ("[experiment]","borrowed policy argument"),("budget.charge_external(MANIFEST_PAYLOAD)","manifest Q"),
        ("budget.charge_external(COLLECTION_PAYLOAD)","collection Q"),
        ("let rows = usize::try_from(workload.max_input_tokens).map_err(stage_t_bounds)?;","rows input/mapper"),
        ("let outputs = usize::try_from(workload.max_new_tokens).map_err(stage_t_bounds)?;","outputs input/mapper"),
        ("budget.charge_external(MANIFEST_PAYLOAD).map_err(stage_t_bounds)?","manifest mapper"),
        ("budget.charge_external(COLLECTION_PAYLOAD).map_err(stage_t_bounds)?","collection mapper"),
        ("budget.budget().admit_peak(used).map_err(stage_t_bounds)?","T04 peak mapper"),
        ("budget.budget().admit_peak(peak).map_err(stage_t_bounds)?","T05P peak mapper"),
        ("let bytes = bytes.checked_add(T_TOKEN_CHILD).ok_or(Error::Bounds)?;","token child"),
        ("budget.budget().used_bytes().checked_add(COPY_WINDOW).ok_or(Error::Bounds)?","T05P"),
        ("&mut owner.initial.source, &mut owner.successor","real output owners"),
        ("original_source::consume_stage_t::<MAX_PROGRAM_BYTES>(admission, prepared, working, limits, request, cover, &mut owner.initial.source, &mut owner.successor).map_err(stage_t_binding)?;","selected consume cap/arguments/mapper"),
        ("original_source::build_stage_t_header(admission, source, experiment, budget, rows, outputs, session, identity, composition, manifest_charge, collection_charge)?;","real header caller"),
        ("owner.header = Some(header); owner.finish()","header install finish tail")]{
        if !text.contains(&ptokens(pin).join(" ")){return Err(why);}}
    if text.matches("define_stage_prepare ! ( prepare_stage_t").count()!=1{return Err("producer selection count");}selected_t_occurrences(source)
}

fn experiment_ingress_selector_audit(ingress:&str)->Result<(),&'static str>{
    let text=ptokens(ingress).join(" ");
    for pin in [
        "const EXPERIMENT_BYTES: usize = 32 << 10;",
        "pub(crate) struct ImportedExperimentObjectBound(usize);",
        "IMPORTED_EXPERIMENT_OBJECT_BOUND: ImportedExperimentObjectBound = ImportedExperimentObjectBound(crate::plan_input::object_members_from_byte_limit(EXPERIMENT_BYTES));",
        "json::Limits { max_source_bytes, ..bootstrap_json_limits() }",
        r#"self.check_ingress(admission, terminal)?;
           if !std::ptr::eq(root.budget(), self.phase.attempt.root.budget())
               || !working.is_for(self.phase.attempt.root.budget()) { return Err(Error::Counter); }
           if raw.is_empty() || raw.len() > maximum { return Err(Error::Capacity); }
           self.phase.attempt.debit(work(raw.len())?)?;"#,
        "root.budget().admit_peak(peak).map_err(Error::Native)?; acquire_raw(root, raw).map_err(Error::Native)",
        "bytes.extend_from_slice(raw);",
        r#"let original = self.acquire_ingress(admission, root, terminal, raw, EXPERIMENT_BYTES, &working)?;
           let limits = json_limits(EXPERIMENT_BYTES);
           self.phase.attempt.debit(u64::try_from(limits.max_work).map_err(|_| Error::Overflow)?)?;
           let source = json::quote(original, working, limits).map_err(|_| Error::Quote)?
               .construct().map_err(|_| Error::Factory)?;
           failure.complete = true;
           Ok(source) }"#,
    ] {
        if text.matches(&ptokens(pin).join(" ")).count()!=1{return Err("experiment byte ingress selector/custody");}
    }
    Ok(())
}

#[test]
fn stage_t_producer_experiment_bound_source_provenance(){
    let ingress=include_str!("../../../original_source/byte_ingress.rs");
    assert_eq!(experiment_ingress_selector_audit(ingress),Ok(()));
    for (from,to) in [
        ("32 << 10","16 << 10"),("raw, EXPERIMENT_BYTES, &working","raw, BOOTSTRAP_CONFIG_BYTES, &working"),
        ("json_limits(EXPERIMENT_BYTES)","json_limits(65536)"),
        ("object_members_from_byte_limit(EXPERIMENT_BYTES)","object_members_from_byte_limit(BOOTSTRAP_CONFIG_BYTES)"),
        ("json::quote(original, working, limits)","json::quote(replacement, working, limits)"),
        ("bytes.extend_from_slice(raw);","bytes.extend_from_slice(&[]);"),
    ]{
        let bad=ingress.replace(from,to);assert_ne!(bad,ingress);
        assert_eq!(experiment_ingress_selector_audit(&bad),Err("experiment byte ingress selector/custody"));
    }
    let ordinary=ptokens(include_str!("../../../plan_input.rs")).join(" ");
    for pin in [
        "let byte = self.raw.get(self.position).copied().ok_or(Error::Syntax)?.grammar(); self.position += 1; Ok(byte)",
        "if self.byte()? != b'\"' { return Err(Error::Syntax); }",
        "if byte == b'[' || byte == b'{' { self.byte()?;",
        "if next == closing && (frame.state == 0 || frame.state == 1) { self.byte()?;",
        "if frame.state == 1 { if self.byte()? != b',' { return Err(Error::Syntax); } self.stack[top].state = 2; continue; }",
        "if frame.kind == Kind::Object { self.string()?; self.whitespace()?; if self.byte()? != b':' { return Err(Error::Syntax); }",
        "self.stack[top].children = add(frame.children, 1)?; self.value(#[cfg(test)] observation.as_deref_mut(),)?;",
        "replay_policy::<DEPTH, false>(original, counts, limits, #[cfg(test)] None, )",
        "Scanner::<SLOTS, LEXICAL> { raw: original.payload(),",
        "let mut object = Map::new(); let mut current = n + 1; while current < span.next { let key = self.string(current)?; let value = self.span(current)?.next; let item = self.json(value)?; factory()?; object.insert(key, item); current = self.span(value)?.next; } Value::Object(object)",
    ]{assert!(ordinary.contains(&ptokens(pin).join(" ")),"ordinary grammar/builder: {pin}");}
    let json=ptokens(include_str!("../../../json_value_input.rs")).join(" ");
    for pin in [
        "let (counts, meter) = scan_original(&original, limits, bootstrap_bytes()?, &working)?;",
        "finish_quote(original, working, limits, counts, meter, required, construction, numeric)",
        "Ok(ValueQuote { original, charge: working, limits, counts, resources, })",
        "pub fn construct(self) -> Result<OwnedCharged<ImportedValue>, Error> { self.construct_selected(#[cfg(test)] None,) }",
        "let result = charge.try_build(|_| { let run = Run { original: &original, limits, counts, work: resources.work, }; #[cfg(not(test))] let value = run.run(); #[cfg(test)] let value = match local { Some(facts) => run.run_local(facts), None => run.run(), }; match value { Ok(value) => Ok(ImportedValue { value, original, counts, resources, }),",
        "fn run(self) -> Result<Value, Error> { let spans = replay(self.original, self.counts, self.limits)?; self.build_and_census(&spans) }",
        "fn build_and_census(self, spans: &[Span]) -> Result<Value, Error> { let builder = Builder { raw: self.original.payload(), spans,",
        "let value = builder.json(0)?; #[cfg(test)] partial.disarm(); let limits = census_limits(self.limits, self.counts, self.work.census)?;",
        "if backing > source_backing(self.counts, size_of::<Value>())? { return Err(Error::Capacity); }",
        "pub fn value(&self) -> &Value { &self.value }",
    ]{assert!(json.contains(&ptokens(pin).join(" ")),"original immutable Value: {pin}");}
    let bridge=ptokens(include_str!("../../../original_source/stage_t_header.rs")).join(" ");
    assert!(bridge.contains(&ptokens(r#"
        if !Arc::ptr_eq(&admission.root, &source.original.inner) { return Err(Error::Binding); }
        if !std::ptr::eq(admission.root.budget(), experiment.budget()) { return Err(Error::Binding); }
        if !std::ptr::eq(admission.root.budget(), budget.budget()) { return Err(Error::Binding); }
        if !manifest_charge.is_for(admission.root.budget()) { return Err(Error::Binding); }
        if !collection_charge.is_for(admission.root.budget()) { return Err(Error::Binding); }
        stage_t_header(&source.original, experiment, budget, rows, outputs,
            session, identity, composition, manifest_charge, collection_charge, )
    "#).join(" ")));
    let selector=include_str!("../stage_t.rs");
    assert_eq!(selected_t_occurrences(selector),Ok(()));
    assert_eq!(prepare_transcriber_audit(include_str!("../../source_geometry.rs")),Ok(()));
    assert!(!selector.contains("T_EXPERIMENT_BOUNDED_TERMINAL_PAYLOAD"));
    let admission=ptokens(include_str!("../../../original_source.rs")).join(" ");
    assert!(admission.contains(&ptokens("controller, workload, crate::replicated_decoder::T_INITIAL_SEED, limit,").join(" ")));
    let issuer=ptokens(include_str!("../../../original_source/stage_t_issuer.rs")).join(" ");
    assert!(issuer.contains(&ptokens("prepared.prepay_policy_stage_t(crate::replicated_decoder::T_SUCCESSOR_COMPLETE)?;").join(" ")));
    let bad=selector.replace("source, experiment, budget,","source, same_counter_experiment, budget,");
    assert_ne!(bad,selector);assert_eq!(selected_t_occurrences(&bad),Err("T ordered selected occurrences"));
}

#[test]
fn stage_t_producer_actual_source_order_frontiers_and_same_layout_mutations(){
    let source=include_str!("../stage_t.rs");assert_eq!(producer_source_audit(source),Ok(()));
    let statement="let rows = usize::try_from(workload.max_input_tokens).map_err(stage_t_bounds)?;";
    let bad=source.replace(statement,&format!("{statement} {statement}"));assert_ne!(bad,source);
    assert_eq!(producer_source_audit(&bad),Err("T ordered selected occurrences"));
    let outputs="let outputs = usize::try_from(workload.max_new_tokens).map_err(stage_t_bounds)?;";
    let bad=source.replace(statement,"SWAP_CONVERSION").replace(outputs,statement).replace("SWAP_CONVERSION",outputs);
    assert_eq!(producer_source_audit(&bad),Err("T ordered selected occurrences"));
    for (old,new,why) in [("StageTOwner, [initial], new_stage_t","StageTOwner, [initial], new_stage_s","T selection"),
        ("fn stage_t_bounds<E>(_: E) -> Error { Error::Bounds }","fn stage_t_bounds<E>(_: E) -> Error { Error::Binding }","bounds item body"),
        ("fn stage_t_binding<E>(_: E) -> Error { Error::Binding }","fn stage_t_binding<E>(_: E) -> Error { Error::Bounds }","binding item body"),
        ("owner.experiment = Some(experiment)","owner.experiment = None","retained experiment"),
        ("[experiment], [","[&experiment], [","borrowed policy argument"),
        ("bytes.checked_add(T_TOKEN_CHILD)","bytes.checked_add(0)","token child"),
        ("used_bytes().checked_add(COPY_WINDOW)","used_bytes().checked_add(0)","T05P"),
        ("&mut owner.initial.source, &mut owner.successor","&owner.initial.source, &mut owner.successor","real output owners"),
        ("let rows = usize::try_from(workload.max_input_tokens)","let rows = usize::try_from(workload.max_new_tokens)","rows input/mapper"),
        ("let rows = usize::try_from(workload.max_input_tokens).map_err(stage_t_bounds)","let rows = usize::try_from(workload.max_input_tokens).map_err(stage_t_binding)","rows input/mapper"),
        ("let outputs = usize::try_from(workload.max_new_tokens)","let outputs = usize::try_from(workload.max_input_tokens)","outputs input/mapper"),
        ("let outputs = usize::try_from(workload.max_new_tokens).map_err(stage_t_bounds)","let outputs = usize::try_from(workload.max_new_tokens).map_err(stage_t_binding)","outputs input/mapper"),
        ("T_TERMINAL_PAYLOAD, prepare_bounds_t, prepare_binding_t","T_TERMINAL_PAYLOAD, prepare_binding_t, prepare_bounds_t","T positional forwarding"),
        ("consume_stage_t::<MAX_PROGRAM_BYTES>","consume_stage_t::<1>","selected consume cap/arguments/mapper"),
        ("limits, request, cover, &mut owner.initial.source","limits, request, &mut cover, &mut owner.initial.source","selected consume cap/arguments/mapper")]{
        let bad=source.replace(old,new);assert_ne!(source,bad);assert_eq!(producer_source_audit(&bad),Err(why));}
    assert_eq!(pc::FRONTIERS.iter().map(|f|f.0).collect::<Vec<_>>(),["T04","T05P","T07P","T09P"]);
    for f in pc::FRONTIERS{assert!(!f.1.is_empty()&&!f.2.is_empty()&&!f.3.is_empty());}
    let definitions=include_str!("../../source_geometry.rs");let check=|s:&str|->Result<(),&'static str>{prepare_matcher(s)?;
        prepare_macro(s,"prepare_bounds_t","macro_rules! prepare_bounds_t { () => { stage_t_bounds }; }")?;
        prepare_macro(s,"prepare_binding_t","macro_rules! prepare_binding_t { () => { stage_t_binding }; }")?;Ok(())};
    assert_eq!(check(definitions),Ok(()));for (old,new) in [
        ("prepare_bounds_t { () => { stage_t_bounds", "prepare_bounds_t { () => { stage_t_binding"),
        ("prepare_binding_t { () => { stage_t_binding", "prepare_binding_t { () => { stage_t_bounds")]{
        let bad=definitions.replace(old,new);assert_ne!(bad,definitions);assert!(check(&bad).is_err());}
    assert_eq!(prepare_transcriber_audit(definitions),Ok(()));
    for bad in [definitions.replace("$($header)*","$($header)* $($header)*"),
        definitions.replace("$($peak)*","$($peak)* $($peak)*"),
        definitions.replace("$($header)*\n        let $request", "let $request")]{
        assert_ne!(bad,definitions);assert_eq!(prepare_transcriber_audit(&bad),Err("prepare ordered transcriber"));}
    let moved=definitions.replace("$($header)*","").replace("let ($limits, $storage) =",
        "$($header)* let ($limits, $storage) =");
    assert_ne!(moved,definitions);assert_eq!(prepare_transcriber_audit(&moved),Err("prepare ordered transcriber"));
    let census=include_str!("producer_census.rs");let pin="consume_abi(&original_source::consume_stage_t::<{super::MAX_PROGRAM_BYTES}>)";
    assert!(ptokens(census).join(" ").contains(&ptokens(pin).join(" ")));
    let wrong=census.replace("consume_stage_t::<{super::MAX_PROGRAM_BYTES}>","consume_stage_t::<1>");
    assert!(!ptokens(&wrong).join(" ").contains(&ptokens(pin).join(" ")));
}
#[test]
fn stage_t_producer_inherited_qualified_scope_and_activation_barrier(){
    assert_eq!(pc::INHERITED.iter().map(|c|c.0).collect::<Vec<_>>(),["BootstrapQuery","Cover","Quote","Resources","Construct","ImportCleanup"]);
    for c in pc::INHERITED{assert!(!c.1.is_empty()&&c.2>0&&!c.3.is_empty()&&!c.4.is_empty()&&!c.5.is_empty());}
    assert!(pc::INHERITED[2].3.contains("JsonPayment::Prepaid"));assert!(pc::INHERITED[3].3.contains("BOTH prepaid_work snapshots"));
    assert!(pc::INHERITED[4].5.contains("refused configured before request before controller"));
    assert!(pc::INHERITED[5].5.contains("borrowed E loans retire reference only"));
    assert_eq!(pc::OPEN,["EXTERNAL_FIRST_PAYMENT","FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP","INHERITED_PAYMENT_BACKING_ATTACHMENT","AGGREGATE_FIT","CLAIM_QUERY_TRANSPORT"]);
    let issuer=original_source::STAGE_T_ISSUER_SOURCE;assert!(!issuer.whole_seed_closed);
    let parent=ptokens(include_str!("../../source_geometry.rs")).join(" ");
    assert!(!parent.contains("prepare_stage_t ("));assert!(!parent.contains("new_stage_t ("));
    let top=ptokens(include_str!("../../../replicated_decoder.rs")).join(" ");assert!(!top.contains("prepare_stage_t"));
    assert!(!ptokens(include_str!("producer_census.rs")).join(" ").contains("prepare_stage_t ("));
    assert!(!ptokens(include_str!("producer_census.rs")).join(" ").contains("new_stage_t ("));
    // Data dependencies have no candidate fee -> type/layout backedge.
    assert_eq!(pc::DEPENDENCIES[0].1,["actual types/items/layouts","source multiplicities","mutable retirement cells"]);
    assert_eq!(pc::RESIDENT_ENDPOINTS.iter().map(|e|(e.0,e.1)).collect::<Vec<_>>(),[
        ("header",0),("experiment",1),("successor",2),("phase",3),("initial",4)]);
    assert!(pc::RESIDENT_ENDPOINTS[2].2.contains("unspent Y after header refusal"));
    assert!(pc::RESIDENT_ENDPOINTS[2].2.contains("spent Y after successful spend"));
    assert!(pc::RESIDENT_ENDPOINTS[2].3.contains("nonfinal Arc release not final escaped Context"));
}

#[test]
fn stage_t_producer_actual_owner_last_callable_and_mappers(){
    fn witness<G>(_:&G)->([usize;2],[usize;2],[usize;2],[usize;2])
    where G:FnOnce(&'static OwnedBudget,DecoderWorkload,u64,&'static [u8],&'static [u8],
        [u8;32],[u8;32],[u8;32],&'static mut StageTOwner)->PR<()>{
        (pa::<G>(),pa::<&G>(),pa::<&mut G>(),pa::<(G,PA)>())}
    let (f,r,z,c)=witness(&super::prepare_stage_t);let a=pc::PREPARE_ABI;
    assert_eq!((a.item,a.shared,a.retirement,a.call),(f,r,z,c));assert_eq!(a.arguments,pa::<PA>());assert_eq!(a.output,pa::<PR<()>>());
    type CA=(&'static PJ,PP,PQ,PL,PRequest,&'static mut PC,&'static mut Option<PF>,&'static mut Option<PY>);
    fn consume<G>(_:&G)->([usize;2],[usize;2],[usize;2],[usize;2]) where G:FnOnce(&'static PJ,PP,PQ,PL,PRequest,
        &'static mut PC,&'static mut Option<PF>,&'static mut Option<PY>)->Result<(),PO>{
        (pa::<G>(),pa::<&G>(),pa::<&mut G>(),pa::<(G,CA)>())}
    let (f,r,z,c)=consume(&original_source::consume_stage_t::<{super::MAX_PROGRAM_BYTES}>);let a=pc::CONSUME_ABI;
    assert_eq!((a.item,a.shared,a.retirement,a.call),(f,r,z,c));assert_eq!(a.arguments,pa::<CA>());assert_eq!(a.output,pa::<Result<(),PO>>());
    fn charge<G>(_:&G) where G:FnOnce(&'static OwnedBudget,usize)->Result<PQ,PN>{}
    fn peak<G>(_:&G) where G:FnOnce(&'static PBudget,usize)->Result<(),PN>{}
    fn convert<G>(_:&G) where G:FnOnce(u64)->Result<usize,std::num::TryFromIntError>{}
    charge(&OwnedBudget::charge_external);peak(&PBudget::admit_peak);convert(&usize::try_from);
    assert_eq!(pc::CHARGE_ABI.arguments,pa::<(&OwnedBudget,usize)>());assert_eq!(pc::CHARGE_ABI.output,pa::<Result<PQ,PN>>());
    assert_eq!(pc::PEAK_ABI.arguments,pa::<(&PBudget,usize)>());assert_eq!(pc::PEAK_ABI.output,pa::<Result<(),PN>>());
    assert_eq!(pc::CONVERT_ABI.output,pa::<Result<usize,std::num::TryFromIntError>>());
    fn maps<T,E,G>(_:&G,n:usize)->Vec<PX> where G:FnOnce(E)->Error{vec![
        px_c::<(Result<T,E>,G),PR<T>>("map.adapter",n,true),px_c::<(G,(E,)),Error>("map.item.call",n,true),
        px_c::<(E,),Error>("map.body",n,true),px_b::<G>("map.item",n,false),px_b::<Error>("map.Error",n,true),
        px_t::<Error>("map.Error.return",2,0,n),px_q::<T,Error>("map.?",n)]}
    let expected=[maps::<PQ,PN,_>(&super::stage_t_bounds::<PN>,1),maps::<(),PN,_>(&super::stage_t_bounds::<PN>,1),
        maps::<usize,std::num::TryFromIntError,_>(&super::stage_t_bounds::<std::num::TryFromIntError>,2),
        maps::<PJ,PO,_>(&super::stage_t_binding::<PO>,1),maps::<PB,PO,_>(&super::stage_t_binding::<PO>,1),
        maps::<usize,PO,_>(&super::stage_t_binding::<PO>,1),maps::<PE,PO,_>(&super::stage_t_binding::<PO>,1),
        maps::<PP,PO,_>(&super::stage_t_binding::<PO>,1),maps::<PC,PO,_>(&super::stage_t_binding::<PO>,1),maps::<(),PO,_>(&super::stage_t_binding::<PO>,1)];
    let actual=[&pc::MAP_Q,&pc::MAP_PEAK,&pc::MAP_CONVERT,&pc::MAP_J,&pc::MAP_B,&pc::MAP_BYTES,&pc::MAP_E,&pc::MAP_P,&pc::MAP_C,&pc::MAP_CONSUME];
    for (table,expected) in actual.into_iter().zip(expected){assert_eq!(wide(pc::total(table)),px_total(&expected));}
}
#[test]
fn stage_t_producer_handwritten_source_type_u128_oracle(){
    let actual=producer_tables();assert_eq!(producer_audit(&actual),Ok(()));
    assert_eq!(actual.iter().map(Vec::len).collect::<Vec<_>>(),[30,24,28,9,10,15,12,12,13,4,7,7]);
    for (table,expected) in actual.iter().zip(producer_oracles()){assert_eq!(wide(pc::total(table)),px_total(&expected));}
}
#[test]
fn stage_t_producer_specific_source_and_retirement_mutations(){
    let original=producer_tables();let mut bad=original.clone();bad[0].pop();assert_eq!(producer_audit(&bad),Err("producer site count"));
    let mut bad=original.clone();let s=bad[2][0];bad[2].push(s);assert_eq!(producer_audit(&bad),Err("producer site count"));
    for (i,table) in original.iter().enumerate(){let mut bad=original.clone();bad[i][0].count+=1;assert_eq!(producer_audit(&bad),Err(table[0].id));
        let mut bad=original.clone();bad[i][0].cells[0].1=[0,1];assert_eq!(producer_audit(&bad),Err(table[0].id));}
}

// This initializer is deliberately an actual const call, not a function item
// signature witness or a runtime fold standing in for candidate const pricing.
const FINISH: ClosedBlock<'static> = finish_census::whole_composition_descriptor();

const fn checked(a: Row, b: Row) -> Row {
    (
        match a.0.checked_add(b.0) { Some(n) => n, None => panic!("finisher import K overflow") },
        match a.1.checked_add(b.1) { Some(n) => n, None => panic!("finisher import V overflow") },
        match a.2.checked_add(b.2) { Some(n) => n, None => panic!("finisher import P overflow") },
        match a.3.checked_add(b.3) { Some(n) => n, None => panic!("finisher import S overflow") },
    )
}

const fn imported_totals() -> [Row; 3] {
    // INITIAL, local COMPLETE, imported spend COMPLETE. No aliases add work.
    let mut out = [(0, 0, 0, 0); 3];
    let mut i = 0;
    while i < FINISH.rows.len() {
        let row = FINISH.rows[i];
        let group = match (row.id, row.payer) {
            (SiteId::FinishInitial(1..=5), Payer::Initial) => 0,
            (SiteId::FinishLocalComplete(1..=4), Payer::Complete) => 1,
            (SiteId::Spend(0..=11), Payer::Complete) => 2,
            _ => panic!("unexpected finisher import identity/payer"),
        };
        out[group] = checked(out[group], row.row);
        i += 1;
    }
    out
}
const TOTALS: [Row; 3] = imported_totals();

fn wide(row: Row) -> [u128; 4] {
    [u128::from(row.0), u128::from(row.1), u128::from(row.2), row.3 as u128]
}

#[test]
fn stage_t_producer_const_finisher_adapter() {
    assert_eq!(FINISH.rows.len(), 21);
    assert_eq!(FINISH.aliases.len(), 6);
    assert_eq!(FINISH.obligations.len(), 4);
    let mut expected = [SiteId::FinishInitial(1), SiteId::FinishInitial(2),
        SiteId::FinishInitial(3), SiteId::FinishInitial(4), SiteId::FinishInitial(5),
        SiteId::FinishLocalComplete(1), SiteId::FinishLocalComplete(2),
        SiteId::FinishLocalComplete(3), SiteId::FinishLocalComplete(4)].to_vec();
    expected.extend((0..12).map(SiteId::Spend));
    for id in expected {
        assert_eq!(FINISH.rows.iter().filter(|row| row.id == id).count(), 1, "{id:?}");
    }

    // Separate wide arithmetic and selection, without implementation checked()
    // or imported_totals(). Source-owner local rows remain its accepted census;
    // this is an independent import/aggregate oracle, not a new local-row oracle.
    for (group, expected) in TOTALS.into_iter().enumerate() {
        let sum = FINISH.rows.iter().filter(|row| match group {
            0 => matches!(row.payer, Payer::Initial),
            1 => matches!(row.id, SiteId::FinishLocalComplete(_)),
            2 => matches!(row.id, SiteId::Spend(_)),
            _ => unreachable!(),
        }).map(|row| wide(row.row)).fold([0u128; 4], |mut sum, value| {
            for i in 0..4 { sum[i] = sum[i].checked_add(value[i]).unwrap(); }
            sum
        });
        assert_eq!(wide(expected), sum);
    }
    assert_eq!(FINISH.rows.iter().find(|row|
        row.id == SiteId::FinishLocalComplete(1)).unwrap().row, (0, 0, 0, 0));
}

#[test]
fn stage_t_producer_const_finisher_spend_import_once() {
    // Compare accepted finisher imports with the actual original-source owner,
    // not copied numeric rows or an assumed whole-COMPLETE equality.
    let source = crate::original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS;
    assert_eq!(source.len(), 12);
    let mut expected = [0u128; 4];
    for (index, row) in source.into_iter().enumerate() {
        let found = FINISH.rows.iter().filter(|r| r.id == SiteId::Spend(index as u8))
            .collect::<Vec<_>>();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].payer, Payer::Complete);
        assert_eq!(found[0].row, row);
        for (sum, value) in expected.iter_mut().zip(wide(row)) {
            *sum = sum.checked_add(value).unwrap();
        }
    }
    assert_eq!(wide(TOTALS[2]), expected);
}

#[test]
fn stage_t_producer_const_finisher_keeps_backing_open() {
    assert_eq!(FINISH.open_backing, &[OwnerId::FinalHeader, OwnerId::FinalExperiment,
        OwnerId::FinalSAdmissionSourceBeforeCoverTerminal,
        OwnerId::FinalTokenRootBeforeCharge, OwnerId::FinalPhase]);
    assert_eq!(FINISH.obligations.iter().map(|o| o.owner).collect::<Vec<_>>(),
        [OwnerId::FinishBorrowedInitial, OwnerId::FinishMappedError,
            OwnerId::FinishPhaseReplacement, OwnerId::SpendLocals]);
    for alias in FINISH.aliases {
        assert!(!FINISH.rows.iter().any(|row| row.id == alias.id));
        assert!(!alias.owners.is_empty());
        for owner in alias.owners {
            assert_eq!(FINISH.rows.iter().filter(|row| row.id == *owner).count(), 1);
        }
    }
}
