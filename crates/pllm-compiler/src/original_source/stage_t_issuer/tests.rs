//! Independent literal/source/type regressions. Nothing creates a ledger, calls
//! a factory/helper, or issues a token. Default and cfg(test) helper tokens are
//! identical; containing private types are measured anew in this unit.
use super::census as evidence;
use super::super::*;
use std::{alloc::LayoutError, array::IntoIter, convert::Infallible,
    mem::{align_of, size_of}, ops::ControlFlow};

// New cut's independent literal source/type oracle. Existing seed tables below
// remain unchanged, and are composed through their independent expectations.
type IP = PrivatePreparedConfiguration;
type IC = EarlyRequestCover;
type IF = FundedRequestSource;
type IY = PrepaidSuccessor;
type IG = RequestContinuationGrant;
type IQ = EarlyRequestQuote<'static>;
type IR = source_work::RequestSourceLimits;
type IL = std::sync::MutexGuard<'static,Ledger>;
type IE = std::sync::PoisonError<IL>;
type IA = (&'static SourceAdmission,IP,OwnedExternalCharge,Limits,IR,&'static mut IC,
    &'static mut Option<IF>,&'static mut Option<IY>);
fn issuer_oracles()->Vec<Vec<X>>{
    let mut tables=vec![vec![
        xc::<(OwnedExternalCharge,DecoderWorkload,u64),Result<SourceAdmission,Error>>("entry",255,1,true),
        xb::<u64>("source.cap",255,1,false),xc::<(u64,u64),u64>("min",255,1,false),
        xb::<u64>("limit",255,1,false),xb::<u64>("candidate.operand",255,1,false),
        xt::<u64>("compare.reads",2,1,255,1),xb::<bool>("compare",255,1,false),xh::<bool>("insufficient",255,1,false),
        xb::<Error>("Work",255,1,true),xc::<(Error,),Result<SourceAdmission,Error>>("Err",255,1,true),
        xt::<Result<SourceAdmission,Error>>("refusal.return",2,0,255,1),
        xt::<(OwnedExternalCharge,DecoderWorkload,u64,u64)>("envelope.forward",1,0,255,1),
        xt::<Result<SourceAdmission,Error>>("envelope.return",2,0,255,1),
    ],vec![
        xc::<IA,Result<(),Error>>("entry",255,1,true),
        xc::<(&Option<IF>,),bool>("destination.occupied",255,1,false),
        xc::<(&Option<IY>,),bool>("successor.occupied",255,1,false),xh::<bool>("occupied.or",255,2,false),
        xb::<Error>("Counter",255,2,true),xc::<(Error,),Result<(),Error>>("Err",255,2,true),xt::<Result<(),Error>>("refusal.return",2,0,255,2),
        xc::<(&SourceAdmission,&IP),Result<(),Error>>("check.prepared",255,1,true),
        xc::<(&Arc<OwnedCharged<Context>>,&Arc<OwnedCharged<Context>>),bool>("check.prepared.ptr_eq",255,1,false),
        xh::<bool>("check.prepared.foreign",255,1,false),xb::<Error>("check.prepared.Counter",255,1,true),
        xc::<(Error,),Result<(),Error>>("check.prepared.Err",255,1,true),xt::<Result<(),Error>>("check.prepared.refusal.return",2,0,255,1),
        xc::<((),),Result<(),Error>>("check.prepared.Ok",255,1,true),xt::<Result<(),Error>>("check.prepared.success.return",2,0,255,1),
        xq::<(),Error>("check.prepared.?",255,1),
        xc::<(&OwnedCharged<Context>,),&Budget>("root.budget",255,1,false),
        xc::<(&OwnedExternalCharge,&Budget),bool>("working.is_for",255,1,false),xh::<bool>("foreign.working",255,1,false),
        xt::<(&IP,u64)>("policy.forward",1,0,255,1),xq::<(),Error>("policy.?",255,1),
    ],vec![
        xc::<(&IP,u64),Result<(),Error>>("policy.entry",255,1,true),
        xc::<(&PrimitiveAttempt,u64),Result<u64,Error>>("debit.entry",255,1,true),
        xc::<(&Arc<OwnedCharged<Context>>,),&OwnedCharged<Context>>("root.deref",255,1,false),
        xc::<(&OwnedCharged<Context>,),&Context>("root.payload",255,1,false),
        xc::<(&Option<Mutex<Ledger>>,),Option<&Mutex<Ledger>>>("ledger.as_ref",255,1,true),
        xb::<Error>("ledger.Burned.operand",255,1,true),
        xc::<(Option<&Mutex<Ledger>>,Error),Result<&Mutex<Ledger>,Error>>("ledger.ok_or",255,1,true),
        xq::<&Mutex<Ledger>,Error>("ledger.?",255,1),xc::<(&Mutex<Ledger>,),LockResult<IL>>("lock",255,1,true),
    ],vec![
        xb::<usize>("COPY_WINDOW.operand",255,1,false),xc::<(usize,usize),Option<usize>>("checked_add",255,1,true),
        xb::<Error>("copy.Overflow.operand",255,1,true),
        xc::<(Option<usize>,Error),Result<usize,Error>>("ok_or",255,1,true),xq::<usize,Error>("?",255,1),xb::<usize>("phase",255,1,false),
    ],vec![
        xb::<Option<OwnedExternalCharge>>("token.None",255,1,true),
        xc::<(&mut OwnedExternalCharge,usize,&mut Option<OwnedExternalCharge>),Result<(),NativeError>>("split.entry",255,1,true),
        xc::<(&Option<OwnedExternalCharge>,),bool>("split.occupied",255,1,false),xh::<bool>("split.occupied.branch",255,1,false),
        xc::<(),usize>("split.size_of.Q",255,1,false),xc::<(usize,usize),Option<usize>>("split.checked_add",255,1,true),
        xc::<(Option<usize>,NativeError),Result<usize,NativeError>>("split.ok_or",255,1,true),xq::<usize,NativeError>("split.bytes.?",255,1),
        xb::<usize>("split.bytes",255,1,false),xc::<(&OwnedExternalCharge,),usize>("split.payload",255,1,false),
        xt::<usize>("split.compare",2,1,255,1),xh::<bool>("split.capacity",255,1,false),xb::<NativeError>("split.Resource",255,3,true),
        xc::<(NativeError,),Result<(),NativeError>>("split.Err",255,2,true),xt::<Result<(),NativeError>>("split.refusal.return",2,0,255,2),
        xc::<(&Arc<Budget>,),Arc<Budget>>("split.arc.clone",255,1,false),
        xb::<Arc<Budget>>("split.budget.field",255,1,false),xb::<usize>("split.bytes.field",255,1,false),
        xt::<(Arc<Budget>,usize)>("split.child.fields",1,1,255,1),xb::<OwnedExternalCharge>("split.child",255,1,false),
        xt::<usize>("split.subtract",3,1,255,1),xb::<Option<OwnedExternalCharge>>("split.Some",255,1,true),
        xt::<Option<OwnedExternalCharge>>("split.install",1,1,255,1),xc::<((),),Result<(),NativeError>>("split.Ok",255,1,true),
        xt::<Result<(),NativeError>>("split.return",2,0,255,1),
    ],vec![
        xc::<(&OwnedExternalCharge,),usize>("residual.charged_bytes",255,1,false),xb::<usize>("bootstrap",255,1,false),
        xc::<(&SourceAdmission,IP,OwnedExternalCharge,Limits,IR,&mut IC),Result<IQ,Error>>("quote.bounded",255,1,true),
        xq::<IQ,Error>("quote.?",255,1),xb::<IQ>("quote",255,1,false),
        xc::<(&mut IQ,),Result<EarlyRequestResources,Error>>("resources.bounded",255,1,true),
        xq::<EarlyRequestResources,Error>("resources.?",255,1),xb::<EarlyRequestResources>("resources",255,1,false),
        xc::<(&OwnedCharged<Context>,),&Budget>("budget",255,1,false),xb::<&Budget>("budget.loan",255,1,false),
        xc::<(&Budget,),usize>("used_bytes",255,1,false),xb::<usize>("used",255,1,false),xb::<usize>("replacement",255,1,false),
        xc::<(usize,usize),Option<usize>>("checked_sub",255,1,true),xb::<Error>("sub.Overflow.operand",255,1,true),
        xc::<(Option<usize>,Error),Result<usize,Error>>("sub.ok_or",255,1,true),
        xq::<usize,Error>("sub.?",255,1),xb::<usize>("without.bootstrap",255,1,false),
        xc::<(usize,usize),Option<usize>>("checked_add",255,1,true),xb::<Error>("add.Overflow.operand",255,1,true),
        xc::<(Option<usize>,Error),Result<usize,Error>>("add.ok_or",255,1,true),
        xq::<usize,Error>("add.?",255,1),xb::<usize>("phase",255,1,false),xh::<usize>("program.cap",255,1,false),
        xb::<Error>("Capacity",255,1,true),xc::<(Error,),Result<(),Error>>("capacity.Err",255,1,true),xt::<Result<(),Error>>("capacity.return",2,0,255,1),
        xc::<(&Budget,usize),Result<(),NativeError>>("admit_peak",255,1,true),
    ],vec![
        xc::<(&mut Option<OwnedExternalCharge>,),Option<OwnedExternalCharge>>("token.take",255,1,true),xh::<Option<OwnedExternalCharge>>("token.match",255,1,true),
        xb::<OwnedExternalCharge>("token.pattern",255,1,false),xb::<OwnedExternalCharge>("token.charge",255,1,false),
        xc::<(&Option<IF>,),Option<&IF>>("source.as_ref",255,1,true),
        xh::<Option<&IF>>("source.match",255,1,true),xb::<&IF>("source.pattern",255,1,false),xb::<&IF>("source.loan",255,1,false),
        xc::<(&Option<IG>,),Option<&IG>>("grant.as_ref",255,1,true),xh::<Option<&IG>>("grant.match",255,1,true),
        xb::<&IG>("grant.pattern",255,1,false),xb::<&IG>("grant.loan",255,1,false),
        xc::<(&Arc<OwnedCharged<Context>>,&Arc<OwnedCharged<Context>>),bool>("root.ptr_eq",255,3,false),xh::<bool>("roots.or",255,3,false),
        xc::<(&OwnedCharged<Context>,),&Budget>("source.budget",255,1,false),xc::<(&OwnedExternalCharge,&Budget),bool>("token.is_for",255,1,false),
        xh::<bool>("token.foreign",255,1,false),xh::<u64>("epoch.zero",255,1,false),
        xb::<Error>("Counter",255,6,true),xc::<(Error,),Result<(),Error>>("Err",255,6,true),xt::<Result<(),Error>>("refusal.return",2,0,255,6),
        xc::<(&Arc<OwnedCharged<Context>>,),Arc<OwnedCharged<Context>>>("mint.arc.clone",255,1,false),xb::<bool>("spent.false",255,1,false),
        xt::<(Arc<OwnedCharged<Context>>,bool,OwnedExternalCharge)>("mint.fields",1,1,255,1),xb::<IY>("token",255,1,false),
        xb::<Option<IY>>("token.Some",255,1,true),xt::<Option<IY>>("successor.install",1,1,255,1),
        xc::<((),),Result<(),Error>>("Ok",255,1,true),xt::<Result<(),Error>>("return",2,0,255,1),
    ]];
    fn poison<F>(_:&F)->Vec<X> where F:FnOnce(IE)->Error {
        vec![xc::<(LockResult<IL>,F),Result<IL,Error>>("poison.adapter",255,1,true),
            xc::<(F,(IE,)),Error>("poison.item.call",255,1,true)]
    }
    tables[2].extend(poison(&t09_poison::<IE>));
    tables[2].extend(vec![xc::<(IE,),Error>("poison.body",255,1,true),xb::<Error>("poison.Burned",255,1,true),
        xt::<Error>("poison.return",2,0,255,1),xq::<IL,Error>("lock.?",255,1),xb::<IL>("guard",255,1,false),
        xc::<(&IL,),&Ledger>("guard.deref.burned",255,1,false),xh::<bool>("burned",255,1,false),xb::<Error>("Burned",255,1,true),
        xc::<(Error,),Result<u64,Error>>("burned.Err",255,1,true),xt::<Result<u64,Error>>("burned.return",2,0,255,1),
        xc::<(&mut IL,),&mut Ledger>("burn.deref_mut",255,1,false),xt::<bool>("burn.true",1,1,255,1),
        xc::<(&IL,),&Ledger>("guard.deref.used",255,1,false),xc::<(u64,u64),Option<u64>>("checked_add",255,1,true),
        xh::<Option<u64>>("sum.match",255,1,true),xb::<u64>("next",255,1,false),xc::<(&IL,),&Ledger>("guard.deref.limit",255,1,false),
        xt::<u64>("limit.compare",2,1,255,1),xh::<bool>("over.limit",255,1,false),xb::<Error>("Work",255,2,true),
        xc::<(Error,),Result<u64,Error>>("Work.Err",255,2,true),xt::<Result<u64,Error>>("Work.return",2,0,255,2),
        xb::<u64>("used",255,1,false),xc::<(&mut IL,),&mut Ledger>("store.deref_mut",255,2,false),
        xt::<u64>("used.store",1,1,255,1),xt::<bool>("burn.false",1,1,255,1),
        xc::<(u64,),Result<u64,Error>>("Ok.used",255,1,true),xt::<Result<u64,Error>>("debit.return",2,0,255,1)]);
    fn unit<F>(_:&F)->Vec<X> where F:FnOnce(u64)->(){vec![
        xc::<(Result<u64,Error>,F),Result<(),Error>>("unit.adapter",255,1,true),xc::<(F,(u64,)),()>("unit.item.call",255,1,false)]}
    tables[2].extend(unit(&stage_t_debit_unit));
    tables[2].extend(vec![xc::<(u64,),()>("unit.body",255,1,false),xt::<Result<(),Error>>("policy.return",2,0,255,1),xc::<(&mut IL,),()>("guard.logical.unlock",255,1,false)]);
    fn native<F>(_:&F,prefix:bool)->Vec<X> where F:FnOnce(NativeError)->Error {vec![
        xc::<(Result<(),NativeError>,F),Result<(),Error>>(if prefix{"split.native.map"}else{"peak.native.map"},255,1,true),
        xc::<(F,(NativeError,)),Error>(if prefix{"split.native.call"}else{"peak.native.call"},255,1,true),
        xc::<(NativeError,),Error>(if prefix{"split.native.body"}else{"peak.native.body"},255,1,true),
        xq::<(),Error>(if prefix{"split.?"}else{"peak.?"},255,1)]}
    tables[4].extend(native(&Error::Native,true));tables[5].extend(native(&Error::Native,false));
    tables[5].extend(vec![xc::<(IQ,),Result<IF,Error>>("construct.bounded",255,1,true),xq::<IF,Error>("construct.?",255,1),
        xb::<IF>("source",255,1,false),xb::<Option<IF>>("source.Some",255,1,true),xt::<Option<IF>>("destination.install",1,1,255,1)]);
    tables
}

fn issuer_rows_audit(tables:&[Vec<evidence::HelperSite>])->Result<(),&'static str>{
    let expected=issuer_oracles();if tables.len()!=expected.len(){return Err("issuer table count");}
    for (table,oracle) in tables.iter().zip(expected){if table.len()!=oracle.len(){return Err("issuer site count");}
        for (s,x) in table.iter().zip(oracle){if !site_matches(s,&x){return Err(x.id);}}
    }Ok(())
}
fn issuer_nominal_type(ts:&[String])->String{
    let mut out=Vec::new();let mut i=0;while i<ts.len(){let t=ts[i].as_str();
        if t=="Res"&&ts.get(i+1).is_some_and(|t|t=="<"){
            let start=i+2;let mut end=start;let mut depth=1;while depth>0{match ts[end].as_str(){"<"=>depth+=1,">"=>depth-=1,_=>{}}if depth>0{end+=1;}}
            out.push(format!("Result < {} , Error >",issuer_nominal_type(&ts[start..end])));i=end+1;continue;}
        out.push(match t{"Q"=>"OwnedExternalCharge","Root"=>"Arc < OwnedCharged < Context > >","OC"=>"OwnedCharged < Context >",
            "Prepared"|"IP"=>"PrivatePreparedConfiguration","Attempt"=>"PrimitiveAttempt","Cover"|"IC"=>"EarlyRequestCover",
            "Source"|"IF"=>"FundedRequestSource","Token"|"IY"=>"PrepaidSuccessor","Grant"|"IG"=>"RequestContinuationGrant",
            "Quote"|"IQ"=>"EarlyRequestQuote < ' static >","Request"|"IR"=>"source_work : : RequestSourceLimits",
            "Guard"|"IL"=>"MutexGuard < ' static , Ledger >","Poison"|"IE"=>"PoisonError < MutexGuard < ' static , Ledger > >",_=>t}.to_owned());i+=1;}
    // The private source qualifies this return inline rather than via an alias.
    out.join(" ").replace("super : : super : : EarlyRequestResources","EarlyRequestResources")
}
fn issuer_nominal_declarations(source:&str,oracle:bool)->Vec<(String,String,String)>{
    let ts=tokens(source);let mut out=Vec::new();let mut i=0;while i+4<ts.len(){
        let kind=match ts[i].as_str(){"c"|"xc"=>"C","b"|"xb"=>"B","h"|"xh"=>"H","t"|"xt"=>"T","q"|"xq"=>"Q",_=>{i+=1;continue;}};
        if oracle!=ts[i].starts_with('x')||ts[i+1..i+4]!=[":",":","<"]{i+=1;continue;}
        let start=i+4;let mut end=start;let mut depth=1;while depth>0{match ts[end].as_str(){"<"=>depth+=1,">"=>depth-=1,_=>{}}if depth>0{end+=1;}}
        let Some(id)=ts.get(end+2).filter(|id|id.starts_with('"')) else{i=end+1;continue;};
        let id=id.trim_matches('"');
        // Actual-item ABI cells have their independent FnOnce/source witnesses;
        // the explicit native helper shared by two occurrences is checked below.
        if !["entry","policy.entry","debit.entry","split.entry","poison.adapter","poison.item.call","unit.adapter","unit.item.call",
            "split.native.map","split.native.call","peak.native.map","peak.native.call","split.native.body","peak.native.body","split.?","peak.?"].contains(&id){
            out.push((id.to_owned(),kind.to_owned(),issuer_nominal_type(&ts[start..end])));}
        i=end+3;
    }out.sort();out
}
fn issuer_nominal_audit(source:&str)->bool{
    // Canonical names below are valid only after checking their actual source
    // owners. In particular two Option<&T> layouts cannot identify a grant.
    let declarations=tokens(source).join(" ");
    for declaration in ["use super::super::{PrivatePreparedConfiguration as Prepared, PrimitiveAttempt as Attempt,
        EarlyRequestCover as Cover, FundedRequestSource as Source, PrepaidSuccessor as Token,
        RequestContinuationGrant as Grant, Limits, source_work, t09_poison, stage_t_debit_unit};",
        "type Request = source_work::RequestSourceLimits;","type Quote = super::super::EarlyRequestQuote<'static>;"]{
        if !declarations.contains(&tokens(declaration).join(" ")){return false;}}
    let expected=include_str!("tests.rs").split("fn issuer_oracles()->Vec<Vec<X>>{").nth(1).unwrap().split("fn issuer_rows_audit(").next().unwrap();
    let initial=expected.split("]];").next().unwrap();let parts:Vec<_>=initial.split("],vec![").collect();
    let groups=["CONSTRUCTOR_SOURCE","CONSUME_INITIAL","DEBIT_SOURCE","COPY_PEAK_SOURCE","SPLIT_SOURCE","MODEL_CALLER_SOURCE","MINT_SOURCE"];
    if parts.len()!=groups.len(){return false;}
    for (index,(group,part)) in groups.iter().zip(parts).enumerate(){
        let marker=format!("const {group}:");let Some(actual)=source.split(marker.as_str()).nth(1) else{return false;};
        let actual=actual.split("\n];").next().unwrap();let mut want=issuer_nominal_declarations(part,true);
        let marker=format!("tables[{index}].extend(vec![");for extra in expected.split(marker.as_str()).skip(1){
            want.extend(issuer_nominal_declarations(extra.split("]);").next().unwrap(),true));}
        want.sort();if issuer_nominal_declarations(actual,false)!=want{return false;}
    }
    let source=tokens(source).join(" ");[
        "method3::<Q, DecoderWorkload, u64, Res<SourceAdmission>, _>(&SourceAdmission::new_stage_t)",
        "const CONSUME_ABI: BoundaryLayouts = boundary::<ConsumeArgs,Res<()>>();",
        "type ConsumeArgs = (&'static SourceAdmission, Prepared, Q, Limits, Request, &'static mut Cover, &'static mut Option<Source>, &'static mut Option<Token>);",
        "method2::<&'static Attempt, u64, Res<u64>, _>(&Attempt::debit_stage_t)",
        "method2::<&'static Prepared, u64, Res<()>, _>(&Prepared::prepay_policy_stage_t)",
        "method3::<&'static mut Q,usize, &'static mut Option<Q>,Result<(),NativeError>,_>(&Q::split_owned_into)",
        "unary::<LockResult<Guard>, Poison, Error, Res<Guard>, _>(&t09_poison::<Poison>)",
        "unary::<Res<u64>, u64, (), Res<()>, _>(&stage_t_debit_unit)",
        "c::<(NativeError,),Error>(\"split.native.body\", LIVE, 1, true)",
        "c::<(NativeError,),Error>(\"peak.native.body\", LIVE, 1, true)",
        "unary::<Result<(),NativeError>,NativeError,Error,Res<()>,_>(&Error::Native).call",
    ].iter().all(|pin|source.contains(&tokens(pin).join(" ")))
}
#[test]
fn stage_t_issuer_nominal_source_declarations_and_same_layout_mutations(){
    let source=include_str!("census.rs");assert!(issuer_nominal_audit(source));
    assert_eq!(layout::<&IQ>(),layout::<&mut IQ>());
    assert_eq!(layout::<Option<&IG>>(),layout::<Option<&IF>>());
    for (old,new) in [("c::<(&mut Quote,),Res<super::super::EarlyRequestResources>>","c::<(&Quote,),Res<super::super::EarlyRequestResources>>"),
        ("RequestContinuationGrant as Grant","FundedRequestSource as Grant"),
        ("b::<&Source>(\"source.loan\"","b::<&Grant>(\"source.loan\""),
        ("c::<(NativeError,),Error>(\"split.native.body\"","c::<(Error,),Error>(\"split.native.body\""),
        ("(&t09_poison::<Poison>)","(&stage_t_debit_unit)")]{
        let bad=source.replace(old,new);assert_ne!(bad,source);assert!(!issuer_nominal_audit(&bad));}
}
#[test]
fn stage_t_issuer_constructor_consume_debit_actual_abi(){
    fn constructor<F0>(_:&F0) where F0:FnOnce(OwnedExternalCharge,DecoderWorkload,u64)->Result<SourceAdmission,Error>{}
    constructor(&SourceAdmission::new_stage_t);
    // Item/const-argument proof is at the actual cap-owning producer scope.
    // Here these are solely the same eight typed entry cells, not a cap-1 item.
    check_boundary(evidence::CONSTRUCTOR_ABI.boundary,
        call_layouts::<(OwnedExternalCharge,DecoderWorkload,u64),Result<SourceAdmission,Error>>());
    assert_eq!(evidence::CONSUME_ABI.actual,layout::<IA>());
    assert_eq!(evidence::CONSUME_ABI.actual_retirement,layout::<&mut IA>());
    assert_eq!(evidence::DEBIT_ABI.boundary.actual,layout::<(&PrimitiveAttempt,u64)>());
    assert_eq!(evidence::POLICY_ABI.boundary.actual,layout::<(&IP,u64)>());
    fn split<F0>(_:&F0) where F0:FnOnce(&'static mut OwnedExternalCharge,usize,
        &'static mut Option<OwnedExternalCharge>)->Result<(),NativeError>{}
    split(&OwnedExternalCharge::split_owned_into);
    assert_eq!(evidence::SPLIT_ABI.boundary.actual,layout::<(&mut OwnedExternalCharge,usize,&mut Option<OwnedExternalCharge>)>());
}
#[test]
fn stage_t_issuer_literal_source_rows_and_u128(){
    let observed:Vec<_>=evidence::ISSUER_TABLES.iter().map(|t|t.2.to_vec()).collect();
    assert_eq!(issuer_rows_audit(&observed),Ok(()));
    assert_eq!(observed.iter().map(Vec::len).collect::<Vec<_>>(),[13,21,44,6,29,37,29]);
    let d=evidence::STAGE_T_ISSUER_SOURCE;
    for (i,oracle) in issuer_oracles().iter().enumerate(){assert_eq!(row128(d.groups[i].2),oracle_total(oracle,1));
        for j in 0..oracle.len(){let s=d.site(i,j).unwrap();assert_eq!(s.id,oracle[j].id);assert_eq!(s.cells_used,oracle[j].cells.len());}
        assert!(d.site(i,oracle.len()).is_none());}
    assert_eq!(evidence::SEED_ADMISSION_COMPONENT.occurrences.iter().map(|o|o.sites.len()).sum::<usize>(),101);
    assert_eq!(evidence::SEED_HELPER_COMPONENT.occurrences.len(),28);
}
#[test]
fn stage_t_issuer_source_row_type_count_retirement_mutations(){
    let original:Vec<_>=evidence::ISSUER_TABLES.iter().map(|t|t.2.to_vec()).collect();
    let mut wrong=original.clone();wrong[0].pop();assert_eq!(issuer_rows_audit(&wrong),Err("issuer site count"));
    let mut wrong=original.clone();let s=wrong[2][0];wrong[2].push(s);assert_eq!(issuer_rows_audit(&wrong),Err("issuer site count"));
    for (g,i) in [(0,0),(1,0),(2,0),(3,0),(4,0),(5,0),(6,0)] {
        let mut wrong=original.clone();wrong[g][i].count+=1;assert_eq!(issuer_rows_audit(&wrong),Err(original[g][i].id));
        let mut wrong=original.clone();wrong[g][i].control.3+=1;assert_eq!(issuer_rows_audit(&wrong),Err(original[g][i].id));
        let mut wrong=original.clone();wrong[g][i].cells[0].retirement=[0,1];assert_eq!(issuer_rows_audit(&wrong),Err(original[g][i].id));
    }
}
fn issuer_order(source:&str)->Result<(),&'static str>{
    let text=tokens(source).join(" ");
    let pins=["admission.check_prepared(&prepared)?;","if !working.is_for(admission.root.budget())",
        "prepared.prepay_policy_stage_t(crate::replicated_decoder::T_SUCCESSOR_COMPLETE)?;",
        "let mut token_charge: Option<OwnedExternalCharge> = None;","working.split_owned_into(crate::replicated_decoder::T_TOKEN_PAYLOAD, &mut token_charge)"];
    let mut last=0;for pin in pins {let p=text.find(&tokens(pin).join(" ")).ok_or("consume order missing")?;
        if p<last{return Err("consume order");}last=p;}
    for pin in ["Arc::ptr_eq(&grant.root, &source.original.inner)","Arc::ptr_eq(&source.original.inner, &admission.root)",
        "Arc::ptr_eq(&grant.root, &admission.root)","if !token_charge.is_for(source.original.inner.budget())",
        "if grant.next_epoch != 0","root: Arc::clone(&source.original.inner), spent: false, charge: token_charge"]{
        if !text.contains(&tokens(pin).join(" ")){return Err("mint identity");}}
    let tail=text.split("* successor = Some ( token ) ;").nth(1).ok_or("mint placement")?.split("] ) ;").next().unwrap();
    if tail.contains('?')||tail.contains("return"){return Err("fallible mint tail");}Ok(())
}
#[test]
fn stage_t_issuer_same_root_debit_split_mint_source_order(){
    let source=include_str!("../stage_t_issuer.rs");assert_eq!(issuer_order(source),Ok(()));
    assert_eq!(tokens(source).join(" ").matches("PrepaidSuccessor {").count(),1);
    for bad in [source.replace("&grant.root, &admission.root","&grant.root, &grant.root"),
        source.replace("grant.next_epoch != 0","grant.next_epoch != 1"),source.replace("spent: false","spent: true"),
        source.replace("*successor = Some(token);","*successor = Some(token); fallible()?;")] {assert!(issuer_order(&bad).is_err());}
    let bad=source.replace("        admission.check_prepared(&prepared)?;","")
        .replace("let token_charge = match", "admission.check_prepared(&prepared)?; let token_charge = match");
    assert_eq!(issuer_order(&bad),Err("consume order"));
}
// Unlike the legacy S expansion, this retains T-only transcriber slots and
// their positions relative to real statements. Empty S slots cannot prove it.
fn consume_transcriber_audit(source:&str)->Result<(),&'static str>{
    let body=source.split("    pub(crate) fn $name<const PROGRAM_CAP: usize>(").nth(1)
        .and_then(|s|s.split("\n    }\n    };\n}").next()).ok_or("consume ordered transcriber")?;
    let actual=format!("pub(crate) fn $name<const PROGRAM_CAP: usize>({body}\n}}");
    let expected=r#"pub(crate) fn $name<const PROGRAM_CAP: usize>(
        $admission: &SourceAdmission,
        $prepared: PrivatePreparedConfiguration,
        $($mutable)* $working: OwnedExternalCharge,
        $limits: Limits,
        $request: source_work::RequestSourceLimits,
        $cover: &mut EarlyRequestCover,
        $destination: &mut Option<FundedRequestSource>,
        $($extra_params)*
    ) -> Result<(), Error> {
        if $destination.is_some() $($guard)* { return Err(Error::Counter); }
        $($prefix)*
        let $bootstrap = $working.charged_bytes();
        let mut $quote = $admission.quote_prepared_request_bounded($prepared, $working, $limits, $request, $cover)?;
        let $resources = $quote.resources_bounded()?;
        let $budget = $admission.root.budget();
        let $used = $budget.used_bytes();
        let $replacement = $resources.source.working_charge_bytes;
        $($observe)*
        let $without_bootstrap = $used.checked_sub($bootstrap).ok_or(Error::Overflow)?;
        let $phase = $without_bootstrap.checked_add($replacement).ok_or(Error::Overflow)?;
        $($peak)*
        if $phase > PROGRAM_CAP { return Err(Error::Capacity); }
        $budget.admit_peak($phase).map_err(Error::Native)?;
        let $source = $quote.construct_bounded()?;
        *$destination = Some($source);
        $($mint)*
        Ok(())
    }"#;
    if tokens(&actual)!=tokens(expected){return Err("consume ordered transcriber");}Ok(())
}
fn selected_t_consume_audit(source:&str)->Result<(),&'static str>{
    let ts=tokens(source);let marker=tokens("define_stage_consume!(consume_stage_t");
    let starts:Vec<_>=ts.windows(marker.len()).enumerate().filter(|(_,w)|*w==marker.as_slice()).map(|(i,_)|i).collect();
    if starts.len()!=1{return Err("consume ordered T selection");}
    let start=starts[0];let mut depth=0;let mut end=None;
    for (i,t) in ts.iter().enumerate().skip(start+2){match t.as_str(){"("=>depth+=1,
        ")"=>{depth-=1;if depth==0{end=Some(i+1);break;}},_=>{}}}
    let end=end.ok_or("consume ordered T selection")?;
    if ts.get(end).map(String::as_str)!=Some(";"){return Err("consume ordered T selection");}
    // Complete selection, including prefix, empty observe, peak and mint. A
    // single transcriber slot does not prove its argument executes one add.
    let expected=r#"define_stage_consume!(consume_stage_t, [mut],
        (admission,prepared,working,limits,request,cover,destination,bootstrap,quote,resources,budget,
         used,replacement,without_bootstrap,phase,source),
        [successor: &mut Option<PrepaidSuccessor>,], [|| successor.is_some()], [
            admission.check_prepared(&prepared)?;
            if !working.is_for(admission.root.budget()) { return Err(Error::Counter); }
            prepared.prepay_policy_stage_t(crate::replicated_decoder::T_SUCCESSOR_COMPLETE)?;
            let mut token_charge: Option<OwnedExternalCharge> = None;
            working.split_owned_into(crate::replicated_decoder::T_TOKEN_PAYLOAD, &mut token_charge).map_err(Error::Native)?;
        ], [], [
            let phase = phase.checked_add(crate::replicated_decoder::COPY_WINDOW).ok_or(Error::Overflow)?;
        ], [
            let token_charge = match token_charge.take() { Some(charge) => charge, None => return Err(Error::Counter), };
            let source = match destination.as_ref() { Some(source) => source, None => return Err(Error::Counter), };
            let grant = match source.original.request.as_ref() { Some(grant) => grant, None => return Err(Error::Counter), };
            if !Arc::ptr_eq(&grant.root, &source.original.inner)
                || !Arc::ptr_eq(&source.original.inner, &admission.root)
                || !Arc::ptr_eq(&grant.root, &admission.root) { return Err(Error::Counter); }
            if !token_charge.is_for(source.original.inner.budget()) { return Err(Error::Counter); }
            if grant.next_epoch != 0 { return Err(Error::Counter); }
            let token = PrepaidSuccessor { root: Arc::clone(&source.original.inner), spent: false, charge: token_charge, };
            *successor = Some(token);
        ]);"#;
    if ts[start..=end]!=tokens(expected){return Err("consume ordered T selection");}Ok(())
}
#[test]
fn stage_t_issuer_residual_peak_and_legacy_consume_selection(){
    let source=include_str!("../../original_source.rs");let text=tokens(source).join(" ");
    assert_eq!(consume_transcriber_audit(source),Ok(()));
    for bad in [source.replace("$($peak)*","$($peak)* $($peak)*"),
        source.replace("$($peak)*\n        if $phase > PROGRAM_CAP", "if $phase > PROGRAM_CAP"),
        source.replace("$($mint)*\n        Ok(())", "$($mint)* $($mint)*\n        Ok(())")]{
        assert_ne!(bad,source);assert_eq!(consume_transcriber_audit(&bad),Err("consume ordered transcriber"));}
    for pin in ["let $bootstrap = $working.charged_bytes();",
        "let mut $quote = $admission.quote_prepared_request_bounded($prepared, $working, $limits, $request, $cover)?;",
        "let $without_bootstrap = $used.checked_sub($bootstrap).ok_or(Error::Overflow)?;",
        "let $phase = $without_bootstrap.checked_add($replacement).ok_or(Error::Overflow)?;",
        "let $source = $quote.construct_bounded()?;", "*$destination = Some($source);", "$($mint)*", "Ok(())"] {
        assert!(text.contains(&tokens(pin).join(" ")),"{pin}");}
    assert!(text.contains(&tokens(r#"define_stage_consume!(consume_stage_s, [],
        (admission,prepared,working,limits,request,cover,destination,bootstrap,quote,resources,budget,
         used,replacement,without_bootstrap,phase,source), [], [], [], [
        #[cfg(test)] STAGE_S_AGGREGATE_ACTUAL.with(|slot| slot.set(Some((used, bootstrap, replacement))));
        #[cfg(test)] let (used, bootstrap, replacement) = STAGE_S_AGGREGATE_FAULT.with(|slot| slot.take()).unwrap_or((used, bootstrap, replacement));
        ], [], []);"#).join(" ")));
    let issuer=tokens(include_str!("../stage_t_issuer.rs")).join(" ");
    assert!(issuer.contains(&tokens("let phase = phase.checked_add(crate::replicated_decoder::COPY_WINDOW).ok_or(Error::Overflow)?;").join(" ")));
    let issuer_source=include_str!("../stage_t_issuer.rs");assert_eq!(selected_t_consume_audit(issuer_source),Ok(()));
    let add="let phase = phase.checked_add(crate::replicated_decoder::COPY_WINDOW).ok_or(Error::Overflow)?;";
    let repeated=issuer_source.replace(add,&format!("{add} {add}"));assert_ne!(repeated,issuer_source);
    assert_eq!(selected_t_consume_audit(&repeated),Err("consume ordered T selection"));
    let missing=issuer_source.replace(add,"");assert_ne!(missing,issuer_source);
    assert_eq!(selected_t_consume_audit(&missing),Err("consume ordered T selection"));
}
#[test]
fn stage_t_issuer_debit_source_burn_tree_and_no_filter(){
    let source=include_str!("../../original_source.rs");let text=tokens(source).join(" ");
    for pin in [r#"macro_rules! prepay_accumulate_t09 { ($ledger:ident, $visits:ident) => {
        match $ledger.used.checked_add($visits) { Some(next) => { if next > $ledger.limit { return Err(Error::Work); } next } None => return Err(Error::Work), } }; }"#,
        "attempt_debit_item!(debit_stage_t, self, visits, ledger, used, slot, prepay_poison_t09, prepay_accumulate_t09);",
        "attempt_debit_item!(debit, self, visits, ledger, used, slot, prepay_poison_legacy, prepay_accumulate_legacy);",
        "prepared_policy_item!(prepay_policy_stage_t, debit_stage_t, self, visits, policy_unit_stage_t);",
        "prepared_policy_item!(prepay_policy, debit, self, visits, policy_unit_legacy);"]{assert!(text.contains(&tokens(pin).join(" ")),"{pin}");}
    let mut last=0;for pin in ["if $ledger.burned", "$ledger.burned = true;", "let $used = $accumulate!($ledger, $visits);", "$ledger.used = $used;", "$ledger.burned = false;", "Ok($used)"]{
        let p=text.find(&tokens(pin).join(" ")).unwrap();assert!(p>last);last=p;}
}
#[test]
fn stage_t_issuer_legacy_complete_consume_debit_policy_expansions(){
    let source=include_str!("../../original_source.rs");
    let (poison,accumulate,unit)=issuer_legacy_macros(source).unwrap();
    let body=source.split("    pub(crate) fn $name<const PROGRAM_CAP: usize>(").nth(1).unwrap()
        .split("\n    }\n    };\n}").next().unwrap();
    let mut expanded=format!("pub(crate) fn $name<const PROGRAM_CAP: usize>({body}\n}}");
    for (key,value) in [("$($mutable)*",""),("$($extra_params)*",""),("$($guard)*",""),("$($prefix)*",""),
        ("$($observe)*",r#"#[cfg(test)] STAGE_S_AGGREGATE_ACTUAL.with(|slot| slot.set(Some((used, bootstrap, replacement))));
            #[cfg(test)] let (used, bootstrap, replacement) = STAGE_S_AGGREGATE_FAULT.with(|slot| slot.take()).unwrap_or((used, bootstrap, replacement));"#),
        ("$($peak)*",""),("$($mint)*",""),("$without_bootstrap","without_bootstrap"),("$replacement","replacement"),
        ("$destination","destination"),("$admission","admission"),("$prepared","prepared"),("$bootstrap","bootstrap"),
        ("$resources","resources"),("$working","working"),("$request","request"),("$limits","limits"),("$cover","cover"),
        ("$quote","quote"),("$budget","budget"),("$used","used"),("$phase","phase"),("$source","source"),("$name","consume_stage_s")]{expanded=expanded.replace(key,value);}
    let expected=r#"pub(crate) fn consume_stage_s<const PROGRAM_CAP: usize>(
        admission: &SourceAdmission, prepared: PrivatePreparedConfiguration, working: OwnedExternalCharge,
        limits: Limits, request: source_work::RequestSourceLimits, cover: &mut EarlyRequestCover,
        destination: &mut Option<FundedRequestSource>,
    ) -> Result<(), Error> {
        if destination.is_some() { return Err(Error::Counter); }
        let bootstrap = working.charged_bytes();
        let mut quote = admission.quote_prepared_request_bounded(prepared, working, limits, request, cover)?;
        let resources = quote.resources_bounded()?;
        let budget = admission.root.budget();
        let used = budget.used_bytes();
        let replacement = resources.source.working_charge_bytes;
        #[cfg(test)] STAGE_S_AGGREGATE_ACTUAL.with(|slot| slot.set(Some((used, bootstrap, replacement))));
        #[cfg(test)] let (used, bootstrap, replacement) = STAGE_S_AGGREGATE_FAULT.with(|slot| slot.take()).unwrap_or((used, bootstrap, replacement));
        let without_bootstrap = used.checked_sub(bootstrap).ok_or(Error::Overflow)?;
        let phase = without_bootstrap.checked_add(replacement).ok_or(Error::Overflow)?;
        if phase > PROGRAM_CAP { return Err(Error::Capacity); }
        budget.admit_peak(phase).map_err(Error::Native)?;
        let source = quote.construct_bounded()?;
        *destination = Some(source);
        Ok(())
    }"#;
    assert_eq!(tokens(&expanded),tokens(expected));assert!(!expanded.contains('$'));
    let debit=source.split("        fn $name(&$this, $visits: u64) -> Result<u64, Error> {").nth(1).unwrap()
        .split("\n        }\n    };\n}").next().unwrap();
    let mut expanded=format!("fn debit(&self, visits: u64) -> Result<u64, Error> {{{debit}\n}}");
    expanded=expanded.replace("$poison!()",&poison).replace("$accumulate!($ledger, $visits)",&accumulate);
    for (key,value) in [("$this","self"),("$visits","visits"),("$ledger","ledger"),("$used","used"),("$slot","slot")]{expanded=expanded.replace(key,value);}
    assert_eq!(tokens(&expanded),tokens(r#"fn debit(&self, visits: u64) -> Result<u64, Error> {
        #[cfg(test)] STAGE_S_LATEST_DEBIT.with(|slot| { if slot.get().0 { slot.set((true, Some(visits))); } });
        let mut ledger = self.root.payload().ledger.as_ref().ok_or(Error::Burned)?.lock().map_err(|_| Error::Burned)?;
        if ledger.burned { return Err(Error::Burned); }
        ledger.burned = true;
        let used = ledger.used.checked_add(visits).filter(|used| *used <= ledger.limit).ok_or(Error::Work)?;
        ledger.used = used;
        ledger.burned = false;
        Ok(used)
    }"#));
    let policy=source.split("        pub(crate) fn $name(&$this, $visits: u64) -> Result<(), Error> {").nth(1).unwrap()
        .split("\n        }\n    };\n}").next().unwrap();
    let expanded=format!("pub(crate) fn prepay_policy(&self, visits: u64) -> Result<(), Error> {{{policy}\n}}")
        .replace("$this","self").replace("$visits","visits").replace("$target","debit").replace("$unit!()",&unit);
    assert_eq!(tokens(&expanded),tokens("pub(crate) fn prepay_policy(&self, visits: u64) -> Result<(), Error> { self.attempt.debit(visits).map(|_| ()) }"));
    for (old,new) in [("prepay_poison_legacy { () => { |_| Error::Burned", "prepay_poison_legacy { () => { |_| Error::Work"),
        (".filter(|used| *used <= $ledger.limit)",".filter(|used| *used < $ledger.limit)"),
        ("policy_unit_legacy { () => { |_| ()", "policy_unit_legacy { () => { |used| used")]{
        let bad=source.replace(old,new);assert_ne!(bad,source);assert!(issuer_legacy_macros(&bad).is_err());}
    for (old,new) in [("$slot:ident, $poison:ident, $accumulate:ident","$slot:ident, $accumulate:ident, $poison:ident"),
        ("$name:ident, $target:ident, $this:ident","$name:ident, $this:ident, $target:ident"),
        ("$limits:ident,$request:ident,$cover:ident","$request:ident,$limits:ident,$cover:ident"),
        ("(admission,prepared,working,limits,request,cover,destination","(admission,prepared,working,request,limits,cover,destination")]{
        let bad=source.replace(old,new);assert_ne!(bad,source);assert!(issuer_legacy_macros(&bad).is_err());}
}
fn issuer_selected_macro(source:&str,name:&str,expected:&str)->Result<String,&'static str>{
    let all=tokens(source);let start=all.windows(4).position(|w|w==["macro_rules","!",name,"{"]).ok_or("legacy macro absent")?;
    let mut depth=0;let mut end=start+3;for (i,t) in all.iter().enumerate().skip(start+3){
        if t=="{"{depth+=1;}if t=="}"{depth-=1;if depth==0{end=i+1;break;}}}
    let d=&all[start..end];if d!=tokens(expected){return Err("legacy macro changed");}
    let start=d.windows(3).position(|w|w==["=",">","{"]).ok_or("legacy body absent")?+3;
    let mut depth=1;let mut end=start;while end<d.len(){if d[end]=="{"{depth+=1;}if d[end]=="}"{depth-=1;if depth==0{break;}}end+=1;}
    Ok(d[start..end].join(" ").replace("$ ","$"))
}
fn issuer_legacy_macros(source:&str)->Result<(String,String,String),&'static str>{
    let ts=tokens(source);for (name,matcher) in [
        ("attempt_debit_item",r#"($name:ident, $this:ident, $visits:ident, $ledger:ident, $used:ident,
            $slot:ident, $poison:ident, $accumulate:ident)"#),
        ("prepared_policy_item","($name:ident, $target:ident, $this:ident, $visits:ident, $unit:ident)"),
        ("define_stage_consume",r#"($name:ident, [$($mutable:tt)*],
            ($admission:ident,$prepared:ident,$working:ident,$limits:ident,$request:ident,$cover:ident,
             $destination:ident,$bootstrap:ident,$quote:ident,$resources:ident,$budget:ident,$used:ident,
             $replacement:ident,$without_bootstrap:ident,$phase:ident,$source:ident),
            [$($extra_params:tt)*], [$($guard:tt)*], [$($prefix:tt)*],
            [$($observe:tt)*], [$($peak:tt)*], [$($mint:tt)*])"#)]{
        let start=ts.windows(4).position(|w|w==["macro_rules","!",name,"{"]).ok_or("issuer matcher absent")?+4;
        let end=start+ts[start..].windows(3).position(|w|w==["=",">","{"]).ok_or("issuer matcher absent")?;
        if ts[start..end]!=tokens(matcher){return Err("issuer matcher changed");}}
    let text=ts.join(" ");for selection in [
        "attempt_debit_item!(debit, self, visits, ledger, used, slot, prepay_poison_legacy, prepay_accumulate_legacy);",
        "prepared_policy_item!(prepay_policy, debit, self, visits, policy_unit_legacy);",
        r#"define_stage_consume!(consume_stage_s, [],
            (admission,prepared,working,limits,request,cover,destination,bootstrap,quote,resources,budget,
             used,replacement,without_bootstrap,phase,source), [], [], [], [
            #[cfg(test)] STAGE_S_AGGREGATE_ACTUAL.with(|slot| slot.set(Some((used, bootstrap, replacement))));
            #[cfg(test)] let (used, bootstrap, replacement) = STAGE_S_AGGREGATE_FAULT.with(|slot| slot.take())
                .unwrap_or((used, bootstrap, replacement)); ], [], []);"#]{
        if !text.contains(&tokens(selection).join(" ")){return Err("issuer forwarding changed");}}
    Ok((issuer_selected_macro(source,"prepay_poison_legacy","macro_rules! prepay_poison_legacy { () => { |_| Error::Burned }; }")?,
        issuer_selected_macro(source,"prepay_accumulate_legacy",r#"macro_rules! prepay_accumulate_legacy {
            ($ledger:ident,$visits:ident) => { $ledger.used.checked_add($visits).filter(|used| *used <= $ledger.limit).ok_or(Error::Work)? }; }"#)?,
        issuer_selected_macro(source,"policy_unit_legacy","macro_rules! policy_unit_legacy { () => { |_| () }; }")?))
}
#[test]
fn stage_t_issuer_owner_branches_open_scope_and_no_drop_item(){
    let d=evidence::STAGE_T_ISSUER_SOURCE;assert!(d.connected_local_source);assert!(!d.whole_seed_closed);
    assert_eq!(d.groups.iter().map(|g|(g.0,g.1)).collect::<Vec<_>>(),[
        ("constructor",false),("consume.initial",false),("debit",false),("copy.peak",false),
        ("split",true),("model.caller",true),("mint",true),("accepted.seed",false)]);
    assert_eq!(d.owners.len(),11);assert_eq!(d.branches.len(),10);
    assert_eq!(d.imports.iter().map(|i|i.0).collect::<Vec<_>>(),[
        "NATIVE_SPLIT_SELECTED_LEAF","STD_ARC_LOGICAL","STD_ADMISSION_LOCK_UNLOCK","NATIVE_CHARGE_DROP"]);
    for i in d.imports{assert!(!i.1.is_empty()&&!i.2.is_empty()&&!i.3.is_empty());}
    for (i,o) in evidence::HELPER_OCCURRENCES.iter().chain(evidence::ADMISSION_OCCURRENCES).enumerate(){
        let (edge,definition,repeats,sites,_)=d.accepted_occurrence(i).unwrap();
        assert_eq!((edge,definition,repeats,sites),(o.edge,o.definition,o.repeats,o.sites.len()));
        assert_eq!(d.accepted_site(i,0).unwrap().id,o.sites[0].id);
        assert!(d.accepted_site(i,sites).is_none());}
    assert!(d.accepted_occurrence(31).is_none());
    let imports:Vec<_>=(0..12).map(|i|d.accepted_import(i).unwrap()).collect();
    assert!(imports.iter().any(|i|i.0=="FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP"&&!i.4));
    assert!(imports.iter().any(|i|i.0=="FIRST_SPONSOR_BACKING_FIT"&&!i.4));
    assert!(d.accepted_import(12).is_none());
    for endpoint in ["constructor.controller","consume.prepared","consume.working","consume.cover.loan","split.local.Some.Q",
        "split.local.None","token.local.Q","quote.owned","installed.F","mint.Y.root","mint.Y.charge"] {
        let owner=d.owners.iter().find(|o|o.0==endpoint).unwrap();assert!(!owner.1.is_empty()&&!owner.2.is_empty()&&!owner.3.is_empty());}
    assert!(d.owners[9].2.contains("nonfinal Arc release"));assert!(d.owners[10].2.contains("Y.root then spent then charge"));
    assert_eq!(d.open,["FIRST_SPONSOR_BACKING_FIT","FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP","ACTUAL_PREPAYMENT","AGGREGATE_FIT","CLAIM_QUERY_TRANSPORT"]);
    assert_eq!(admission_typed_source_audit(include_str!("census.rs")),Ok(()));
    assert_eq!(evidence::SEED_ADMISSION_COMPONENT.imports.len(),4);
}

// Data-only test bridge, not a production pricing dependency. Returns wide
// expectations assembled from the independent handwritten tables, never rows.
pub(crate) fn issuer_oracle_rows()->[[u128;4];9]{
    let tables=issuer_oracles();let mut out=[[0;4];9];for i in 0..7{out[i]=oracle_total(&tables[i],1);}
    let seed=source_oracles();for o in occurrence_oracle(){let r=oracle_total(&seed[o.table],o.repeats);for i in 0..4{out[7][i]=ua(out[7][i],r[i]);}}
    for e in endpoint_oracle().into_iter().chain(admission_endpoint_oracle()){
        if matches!(e.action,evidence::EndpointAction::RetireCell|evidence::EndpointAction::ImportDeepDrop){
            let z=e.retirement[0] as u128;for (i,n) in [1,if e.enumeration{1}else{0},2*z,z].into_iter().enumerate(){out[7][i]=ua(out[7][i],n);}}}
    for table in admission_source_oracles(){let r=oracle_total(&table,1);for i in 0..4{out[7][i]=ua(out[7][i],r[i]);}}
    out[8]=oracle_total(&[xc::<(&mut Arc<OwnedCharged<Context>>,),()>("token.root.dispatch",255,1,false)],1);
    out
}

macro_rules! seed_test_item {
    (($name:ident) ; $($tokens:tt)*) => { const $name: &str = stringify!($($tokens)*); };
}

// Admission extraction keeps ONE expression block. Macro transcriber braces
// are not an additional runtime block. Full independent literals follow.
macro_rules! admission_test_expression {
    (($name:ident) ; $body:expr) => { const $name: &str = stringify!($body); };
}
define_seed_admission_body!(admission_test_expression(ADMISSION_NEW), controller, workload,
    0, BOOTSTRAP_SOURCE_WORK, root_control_bytes, new_context, [|n| n > 40]);
define_seed_admission_body!(admission_test_expression(ADMISSION_S), controller, workload,
    STAGE_S_INITIAL_SEED, limit, root_control_bytes, new_context, [|n| n > 40]);
define_seed_admission_body!(admission_test_expression(ADMISSION_T), controller, workload,
    used, limit, root_control_bytes_stage_t, new_context_stage_t, [stage_t_seed_sum_exceeds]);
const ADMISSION_NEW_BEFORE: &str = r#"{
    if workload.batch != 1 || workload.max_input_tokens == 0
        || !(1..=8).contains(&workload.max_new_tokens)
        || workload.max_input_tokens.checked_add(workload.max_new_tokens).is_none_or(|n| n > 40)
    { return Err(Error::Capacity); }
    if controller.payload_bytes() < Self::root_control_bytes()? { return Err(Error::Capacity); }
    Ok(Self {
        root: new_context(controller, Some(Ledger { used: 0, limit: BOOTSTRAP_SOURCE_WORK, burned: false }))?,
        workload,
        reserved: false,
    })
}"#;
const ADMISSION_S_BEFORE: &str = r#"{
    if workload.batch != 1 || workload.max_input_tokens == 0
        || !(1..=8).contains(&workload.max_new_tokens)
        || workload.max_input_tokens.checked_add(workload.max_new_tokens).is_none_or(|n| n > 40)
    { return Err(Error::Capacity); }
    if controller.payload_bytes() < Self::root_control_bytes()? { return Err(Error::Capacity); }
    Ok(Self {
        root: new_context(controller, Some(Ledger { used: STAGE_S_INITIAL_SEED, limit: limit, burned: false }))?,
        workload,
        reserved: false,
    })
}"#;
const ADMISSION_T_EXPECTED: &str = r#"{
    if workload.batch != 1 || workload.max_input_tokens == 0
        || !(1..=8).contains(&workload.max_new_tokens)
        || workload.max_input_tokens.checked_add(workload.max_new_tokens).is_none_or(stage_t_seed_sum_exceeds)
    { return Err(Error::Capacity); }
    if controller.payload_bytes() < Self::root_control_bytes_stage_t()? { return Err(Error::Capacity); }
    Ok(Self {
        root: new_context_stage_t(controller, Some(Ledger { used: used, limit: limit, burned: false }))?,
        workload,
        reserved: false,
    })
}"#;

#[test]
fn stage_t_seed_admission_full_expansion_and_legacy_constructors() {
    assert_eq!(tokens(ADMISSION_NEW), tokens(ADMISSION_NEW_BEFORE));
    assert_eq!(tokens(ADMISSION_S), tokens(ADMISSION_S_BEFORE));
    assert_eq!(tokens(ADMISSION_T), tokens(ADMISSION_T_EXPECTED));
    let source = include_str!("../../original_source.rs");
    // Reconstruct entire actually selected constructor tokens, not merely body
    // excerpts. Expected constructors are handwritten, not emitter-derived.
    let new = source.split("    pub(crate) fn new(controller: OwnedExternalCharge, workload: DecoderWorkload)")
        .nth(1).unwrap().split("    pub(crate) fn new_stage_s").next().unwrap();
    let expanded = format!("pub(crate) fn new(controller: OwnedExternalCharge, workload: DecoderWorkload){}", new)
        .replace("admission_new_body!(controller, workload, 0, BOOTSTRAP_SOURCE_WORK)", ADMISSION_NEW);
    assert_eq!(tokens(&expanded), tokens(r#"
    pub(crate) fn new(controller: OwnedExternalCharge, workload: DecoderWorkload) -> Result<Self, Error> {
        {
            if workload.batch != 1 || workload.max_input_tokens == 0
                || !(1..=8).contains(&workload.max_new_tokens)
                || workload.max_input_tokens.checked_add(workload.max_new_tokens).is_none_or(|n| n > 40)
            { return Err(Error::Capacity); }
            if controller.payload_bytes() < Self::root_control_bytes()? { return Err(Error::Capacity); }
            Ok(Self { root: new_context(controller, Some(Ledger { used: 0, limit: BOOTSTRAP_SOURCE_WORK, burned: false }))?, workload, reserved: false, })
        }
    }"#));
    let stage_s = source.split("    pub(crate) fn new_stage_s").nth(1).unwrap()
        .split("    pub(crate) fn new_stage_t").next().unwrap();
    let expanded = format!("pub(crate) fn new_stage_s{}", stage_s)
        .replace("admission_new_body!(controller, workload, STAGE_S_INITIAL_SEED, limit)", ADMISSION_S);
    assert_eq!(tokens(&expanded), tokens(r#"
    pub(crate) fn new_stage_s(controller: OwnedExternalCharge, workload: DecoderWorkload, user_source_cap: u64) -> Result<Self, Error> {
        let limit = user_source_cap.min(BOOTSTRAP_SOURCE_WORK);
        if limit < STAGE_S_INITIAL_SEED { return Err(Error::Work); }
        {
            if workload.batch != 1 || workload.max_input_tokens == 0
                || !(1..=8).contains(&workload.max_new_tokens)
                || workload.max_input_tokens.checked_add(workload.max_new_tokens).is_none_or(|n| n > 40)
            { return Err(Error::Capacity); }
            if controller.payload_bytes() < Self::root_control_bytes()? { return Err(Error::Capacity); }
            Ok(Self { root: new_context(controller, Some(Ledger { used: STAGE_S_INITIAL_SEED, limit: limit, burned: false }))?, workload, reserved: false, })
        }
    }"#));
}

// These independent generic constraints witness actual associated/method items.
// No cast, copied closure, guessed range/guard representation, or invocation.
struct AdmissionItemOracle { item: [A;3], boundary: [A;10], call: [A;10] }
const fn admission_item_oracle<F>(f: &F) -> AdmissionItemOracle
where F: FnOnce(OwnedExternalCharge, DecoderWorkload, u64, u64) -> Result<SourceAdmission, Error>,
{
    AdmissionItemOracle { item: function_layouts(f),
        boundary: call_layouts::<(OwnedExternalCharge, DecoderWorkload, u64, u64), Result<SourceAdmission, Error>>(),
        call: call_layouts::<(F, (OwnedExternalCharge, DecoderWorkload, u64, u64)), Result<SourceAdmission, Error>>() }
}
const ADMISSION_ITEM_ORACLE: AdmissionItemOracle = admission_item_oracle(&SourceAdmission::seed_admission_envelope_stage_t);
const fn one_method_oracle<A0,R,F>(f:&F)->AdmissionItemOracle where F:FnOnce(A0)->R {
    AdmissionItemOracle { item:function_layouts(f),boundary:call_layouts::<(A0,),R>(),call:call_layouts::<(F,(A0,)),R>() }
}
const fn two_method_oracle<A0,B,R,F>(f:&F)->AdmissionItemOracle where F:FnOnce(A0,B)->R {
    AdmissionItemOracle { item:function_layouts(f),boundary:call_layouts::<(A0,B),R>(),call:call_layouts::<(F,(A0,B)),R>() }
}
fn check_method(e:evidence::MethodLayouts,o:&AdmissionItemOracle) {
    check_item(e.item,o.item);check_boundary(e.boundary,o.boundary);check_boundary(e.call,o.call);
}
type TestGuard = std::sync::MutexGuard<'static, Ledger>;
type TestPoison = std::sync::PoisonError<TestGuard>;

#[test]
fn stage_t_seed_admission_actual_four_argument_and_method_abis() {
    let e=evidence::ADMISSION_ABI;
    check_method(e.envelope,&ADMISSION_ITEM_ORACLE);
    check_method(e.contains,&two_method_oracle::<&'static std::ops::RangeInclusive<u64>, &'static u64,bool,_>(
        &std::ops::RangeInclusive::<u64>::contains::<u64>));
    check_method(e.checked_add,&two_method_oracle::<u64,u64,Option<u64>,_>(&u64::checked_add));
    check_try::<SourceAdmission,Error>(e.admission_try);check_try::<XR,Error>(e.root_try);
    let d=evidence::ADMISSION_DROP_ABI;
    // Implicit destructor entries are typed source boundaries, not first-class
    // callable items. No F, item size or nested FnOnce tuple is inferred here.
    check_boundary(d.destructor_entry,call_layouts::<(&'static mut SourceAdmission,),()>());
    check_method(d.root_deref,&one_method_oracle::<&'static XR,&'static XOC,_>(&<XR as std::ops::Deref>::deref));
    check_method(d.payload,&one_method_oracle::<&'static XOC,&'static Context,_>(&XOC::payload));
    check_method(d.configured_get,&one_method_oracle::<&'static OnceLock<OwnedCharged<Configured>>,Option<&'static OwnedCharged<Configured>>,_>(
        &OnceLock::<OwnedCharged<Configured>>::get));
    check_method(d.configured_none,&one_method_oracle::<&'static Option<&'static OwnedCharged<Configured>>,bool,_>(
        &Option::<&OwnedCharged<Configured>>::is_none));
    check_method(d.ledger_ref,&one_method_oracle::<&'static Option<Mutex<Ledger>>,Option<&'static Mutex<Ledger>>,_>(&Option::<Mutex<Ledger>>::as_ref));
    check_method(d.lock,&one_method_oracle::<&'static Mutex<Ledger>,std::sync::LockResult<TestGuard>,_>(&Mutex::<Ledger>::lock));
    check_method(d.poison,&one_method_oracle::<TestPoison,TestGuard,_>(&std::sync::PoisonError::<TestGuard>::into_inner));
    check_method(d.guard_mut,&one_method_oracle::<&'static mut TestGuard,&'static mut Ledger,_>(&<TestGuard as std::ops::DerefMut>::deref_mut));
    check_boundary(d.guard_drop_entry,call_layouts::<(&'static mut TestGuard,),()>());
}

fn admission_selection_valid(text:&str)->bool { tokens(text)==tokens(ADMISSION_T_EXPECTED) }
#[test]
fn stage_t_seed_admission_source_identity_selection_and_dormancy() {
    let source=tokens(include_str!("../../original_source.rs")).join(" ");
    for pin in [r#"fn seed_admission_envelope_stage_t(
        controller: OwnedExternalCharge, workload: DecoderWorkload, used: u64, limit: u64,
    ) -> Result<Self, Error> {
        define_seed_admission_body!(seed_emit_expression(), controller, workload,
            used, limit, root_control_bytes_stage_t, new_context_stage_t, [stage_t_seed_sum_exceeds])
    }"#,
    r#"impl Drop for SourceAdmission {
        fn drop(&mut self) {
            if self.root.payload().configured.get().is_none() {
                if let Some(ledger) = self.root.payload().ledger.as_ref() {
                    let mut ledger = match ledger.lock() {
                        Ok(ledger) => ledger,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    ledger.burned = true;
                }
            }
        }
    }"#,
    "macro_rules! seed_emit_expression { (() ; $body:expr) => { $body }; }"] {
        assert!(source.contains(&tokens(pin).join(" ")),"missing actual source: {pin}");
    }
    assert_eq!(source.matches("seed_admission_envelope_stage_t").count(),2); // definition + sole constructor edge
    assert_eq!(source.matches("fn new_stage_t").count(),1);
    assert!(!source.contains("fn consume_stage_t")); // descendant emitted selection only
    assert!(!source.contains("T_TERMINAL_PAYLOAD")); // producer owns capacity, not seed
    assert!(admission_selection_valid(ADMISSION_T));
    for wrong in [ADMISSION_T_EXPECTED.replace("stage_t_seed_sum_exceeds","|n| n > 40"),
        ADMISSION_T_EXPECTED.replace("root_control_bytes_stage_t","root_control_bytes"),
        ADMISSION_T_EXPECTED.replace("new_context_stage_t","new_context"),
        format!("{{{ADMISSION_T_EXPECTED}}}")] {assert!(!admission_selection_valid(&wrong));}
    let mut swapped=tokens(ADMISSION_T_EXPECTED);
    let first=swapped.iter().position(|x|x=="if").unwrap();
    let second=swapped.iter().enumerate().skip(first+1).find(|(_,x)|x.as_str()=="if").unwrap().0;
    swapped.swap(first+1,second+1);assert!(!admission_selection_valid(&swapped.join(" ")));
}

// Handwritten admission path masks, independent from production constants.
// 1=batch,2=input,4=range,8=None overflow,16=Some above,32=floor Error,
// 64=root Capacity,128=context Error,256=pretransfer unwind,512=success,
// 1024=allocation abort,2048=posttransfer unwind. Destructor namespace separate.
const YA:u16=4095;const YI:u16=4094;const YR:u16=4092;const YSUM:u16=4088;
const YSOME:u16=4080;const YROOT:u16=4064;const YCTX:u16=3712;const YCOMPARE:u16=3776;
type YRange = std::ops::RangeInclusive<u64>;
fn admission_source_oracles()->Vec<Vec<X>> {
    vec![vec![
        xc0("envelope.entry",ADMISSION_ITEM_ORACLE.boundary,YA,1,true),
        xb::<u64>("batch.member",YA,1,false),xb::<u64>("batch.one",YA,1,false),
        xt::<u64>("batch.compare",2,1,YA,1),xb::<bool>("batch.invalid",YA,1,false),xh::<bool>("batch.or",YA,1,false),
        xb::<u64>("input.member",YI,1,false),xb::<u64>("input.zero",YI,1,false),
        xt::<u64>("input.compare",2,1,YI,1),xb::<bool>("input.invalid",YI,1,false),xh::<bool>("input.or",YI,1,false),
        xb::<u64>("range.start",YR,1,false),xb::<u64>("range.end",YR,1,false),xb::<YRange>("range.aggregate",YR,1,false),
        xb::<&YRange>("range.loan",YR,1,false),xb::<&u64>("output.loan",YR,1,false),
        xc::<(&'static YRange,&'static u64),bool>("range.contains",YR,1,false),
        xt::<bool>("range.not",1,1,YR,1),xb::<bool>("range.invalid",YR,1,false),xh::<bool>("range.or",YR,1,false),
        xb::<u64>("sum.input.member",YSUM,1,false),xb::<u64>("sum.output.member",YSUM,1,false),
        xc::<(u64,u64),Option<u64>>("sum.checked_add",YSUM,1,true),
        xb0("predicate.item",PREDICATE_ORACLE.item[0],PREDICATE_ORACLE.item[2],YSUM,1,false),
        xc0("sum.is_none_or",PREDICATE_ORACLE.boundaries[0],YSUM,1,false),xh::<Option<u64>>("sum.match",YSUM,1,true),
        xb::<bool>("sum.None.true",8,1,false),xb::<u64>("sum.Some.field",YSOME,1,false),
        xc0("predicate.call",PREDICATE_ORACLE.boundaries[1],YSOME,1,false),xh::<bool>("request.if",YA,1,false),
        xb::<Error>("request.Capacity",31,1,true),xt::<Error>("request.Err.field",1,0,31,1),
        xb::<XE<SourceAdmission>>("request.Err",31,1,true),xt::<XE<SourceAdmission>>("request.return",2,0,31,1),
        xb::<&XQ>("controller.loan",YROOT,1,false),xc::<(&XQ,),usize>("controller.payload_bytes",YROOT,1,false),
        xt::<XE<usize>>("root.floor.forward",2,0,YROOT,1),xq::<usize,Error>("root.floor.?",YROOT,1),
        xt::<usize>("root.compare",2,1,YCOMPARE,1),xb::<bool>("root.less",YCOMPARE,1,false),xh::<bool>("root.if",YCOMPARE,1,false),
        xb::<Error>("root.Capacity",64,1,true),xt::<Error>("root.Err.field",1,0,64,1),
        xb::<XE<SourceAdmission>>("root.Err",64,1,true),xt::<XE<SourceAdmission>>("root.return",2,0,64,1),
        xb::<u64>("ledger.used",YCTX,1,false),xb::<u64>("ledger.limit",YCTX,1,false),
        xb::<bool>("ledger.burned.false",YCTX,1,false),xb::<Ledger>("ledger.aggregate",YCTX,1,false),
        xt::<Ledger>("ledger.Some.field",1,0,YCTX,1),xb::<Option<Ledger>>("ledger.Some",YCTX,1,true),
        xt::<(XQ,Option<Ledger>)>("context.arguments.forward",1,0,YCTX,1),
        xt::<XE<XR>>("context.result.forward",2,0,640,1),xq::<XR,Error>("context.?",640,1),
        xc::<(Result<Infallible,Error>,),XE<SourceAdmission>>("root.residual.convert",32,1,true),
        xc::<(Result<Infallible,Error>,),XE<SourceAdmission>>("context.residual.convert",128,1,true),
        xt::<XE<SourceAdmission>>("residual.return",2,0,160,1),xt::<XR>("Self.root.field",1,0,512,1),
        xt::<DecoderWorkload>("Self.workload.field",1,0,512,1),xb::<bool>("Self.reserved.false",512,1,false),
        xb::<SourceAdmission>("Self.aggregate",512,1,false),xt::<SourceAdmission>("Ok.field",1,0,512,1),
        xb::<XE<SourceAdmission>>("Ok.aggregate",512,1,true),xt::<XE<SourceAdmission>>("envelope.return",2,0,512,1),
    ],vec![
        xc0("predicate.formal",PREDICATE_ORACLE.boundaries[2],YSOME,1,false),
        xb::<u64>("predicate.forty",YSOME,1,false),xt::<u64>("predicate.compare",2,1,YSOME,1),
        xb::<bool>("predicate.greater",YSOME,1,false),xt::<bool>("predicate.return",2,0,YSOME,1),
    ],vec![
        xc::<(&'static mut SourceAdmission,),()>("drop.entry",31,1,false),xb::<&XR>("configured.root.loan",31,1,false),
        xc::<(&'static XR,),&'static XOC>("configured.root.deref",31,1,false),
        xc::<(&'static XOC,),&'static Context>("configured.payload",31,1,false),
        xb::<&OnceLock<OwnedCharged<Configured>>>("configured.cell.loan",31,1,false),
        xc::<(&'static OnceLock<OwnedCharged<Configured>>,),Option<&'static OwnedCharged<Configured>>>("configured.get",31,1,true),
        xb::<&Option<&OwnedCharged<Configured>>>("configured.option.loan",31,1,false),
        xc::<(&'static Option<&'static OwnedCharged<Configured>>,),bool>("configured.is_none",31,1,false),
        xh::<bool>("configured.if",31,1,false),xb::<&XR>("ledger.root.loan",30,1,false),
        xc::<(&'static XR,),&'static XOC>("ledger.root.deref",30,1,false),
        xc::<(&'static XOC,),&'static Context>("ledger.payload",30,1,false),
        xb::<&Option<Mutex<Ledger>>>("ledger.cell.loan",30,1,false),
        xc::<(&'static Option<Mutex<Ledger>>,),Option<&'static Mutex<Ledger>>>("ledger.as_ref",30,1,true),
        xh::<Option<&Mutex<Ledger>>>("ledger.if.Some",30,1,true),xb::<&Mutex<Ledger>>("ledger.Some.loan",28,1,false),
        xc::<(&'static Mutex<Ledger>,),std::sync::LockResult<TestGuard>>("ledger.lock",28,1,true),
        xh::<std::sync::LockResult<TestGuard>>("lock.match",12,1,true),
        xb::<TestGuard>("lock.Ok.guard",4,1,false),xb::<TestPoison>("lock.Err.poison",8,1,false),
        xc::<(TestPoison,),TestGuard>("poison.into_inner",8,1,false),xb::<TestGuard>("ledger.guard.binding",12,1,false),
        xb::<&mut TestGuard>("ledger.guard.loan",12,1,false),
        xc::<(&'static mut TestGuard,),&'static mut Ledger>("ledger.guard.deref_mut",12,1,false),
        xb::<bool>("burn.true",12,1,false),xt::<bool>("burn.write",1,1,12,1),
        xc::<(&'static mut TestGuard,),()>("guard.drop.unlock",12,1,false),
        xb::<()>("drop.unit",15,1,false),xt::<()>("drop.return",2,0,15,1),
        xc::<(&mut XR,),()>("field.root.dispatch",31,1,false),
        xc::<(&mut DecoderWorkload,),()>("field.workload.dispatch",31,1,false),
        xc::<(&mut bool,),()>("field.reserved.dispatch",31,1,false),
    ]]
}
fn admission_observations()->Vec<Observed> {
    evidence::ADMISSION_OCCURRENCES.iter().map(|o|Observed{instance:o.instance,edge:o.edge,definition:o.definition,
        role:o.role,repeats:o.repeats,sites:o.sites.to_vec()}).collect()
}
// Returns specific failed contract, not merely grand-total inequality.
fn admission_audit(observed:&[Observed])->Result<(),&'static str> {
    use evidence::HelperInstance as I;
    let expected=[(I::AdmissionEnvelope,"admission.envelope","SourceAdmission::seed_admission_envelope_stage_t"),
        (I::SelectedPredicate,"admission.sum.Some","stage_t_seed_sum_exceeds"),
        (I::AdmissionDrop,"admission.local.drop","<SourceAdmission as Drop>::drop")];
    if observed.len()!=3{return Err("occurrence count");}
    let tables=admission_source_oracles();
    for ((o,(instance,edge,definition)),table) in observed.iter().zip(expected).zip(tables) {
        if (o.instance,o.edge,o.definition,o.repeats)!=(instance,edge,definition,1){return Err("selected item");}
        if o.role!=evidence::HelperRole::InitialSponsorRequired{return Err("Initial payer");}
        if o.sites.len()!=table.len(){return Err("site count");}
        for (s,x) in o.sites.iter().zip(table) {if !site_matches(s,&x){return Err(x.id);}}
    }
    Ok(())
}
#[test]
fn stage_t_seed_admission_handwritten_source_and_u128_dimensions() {
    assert_eq!(admission_audit(&admission_observations()),Ok(()));
    let tables=admission_source_oracles();let mut total=[0;4];
    for table in &tables {let subtotal=oracle_total(table,1);for i in 0..4{total[i]=ua(total[i],subtotal[i]);}}
    assert_eq!(row128(evidence::SEED_ADMISSION_COMPONENT.local_source),total);
    let envelope=&tables[0];
    for (path,last,skipped) in [(1,"batch.or","input.member"),(2,"input.or","range.start"),
        (4,"range.or","sum.checked_add"),(8,"sum.None.true","predicate.call")] {
        assert_ne!(envelope.iter().find(|x|x.id==last).unwrap().paths & path,0);
        assert_eq!(envelope.iter().find(|x|x.id==skipped).unwrap().paths & path,0);
    }
    assert_eq!(envelope.iter().find(|x|x.id=="predicate.call").unwrap().paths & 8,0);
    assert_eq!(tables[2].iter().find(|x|x.id=="burn.write").unwrap().paths,12);
    assert!(!tables[2].iter().any(|x|x.kind=="Q")); // poison is match, never Try
}
#[test]
fn stage_t_seed_admission_rejects_specific_source_mutations() {
    let good=admission_observations();assert_eq!(admission_audit(&good),Ok(()));
    let mut wrong=good.clone();wrong[0].sites.remove(0);assert_eq!(admission_audit(&wrong),Err("site count"));
    let mut wrong=good.clone();let duplicate=wrong[0].sites[0];wrong[0].sites.push(duplicate);assert_eq!(admission_audit(&wrong),Err("site count"));
    let mut wrong=good.clone();wrong[0].role=evidence::HelperRole::UnselectedDefinition;assert_eq!(admission_audit(&wrong),Err("Initial payer"));
    let mut wrong=good.clone();wrong[1].definition="legacy.inline.predicate";assert_eq!(admission_audit(&wrong),Err("selected item"));
    for id in ["sum.None.true","root.floor.?","context.?","poison.into_inner"] {
        let mut wrong=good.clone();let table=if id=="poison.into_inner"{2}else{0};
        wrong[table].sites.retain(|s|s.id!=id);assert_eq!(admission_audit(&wrong),Err("site count"));
    }
    for (table,id) in [(0,"predicate.call"),(0,"Self.aggregate"),(2,"burn.write")] {
        let mut wrong=good.clone();let row=wrong[table].sites.iter_mut().find(|s|s.id==id).unwrap();
        if id=="predicate.call"{row.paths|=8;}else if id=="burn.write"{row.paths=1;}else{row.cells[0].layout=layout::<(XR,DecoderWorkload,bool)>();row.cells[0].retirement=[0,1];}
        assert_eq!(admission_audit(&wrong),Err(id));
    }
    let mut wrong=good.clone();let row=wrong[2].sites.iter_mut().find(|s|s.id=="ledger.guard.loan").unwrap();
    row.cells[0].retirement=[0,1];assert_eq!(admission_audit(&wrong),Err("ledger.guard.loan"));
}

fn admission_endpoint_oracle()->Vec<evidence::OwnerEndpoint> {
    use evidence::EndpointAction as E;
    let e=|id,owner,paths,order,action,layout,retirement,enumeration,import|evidence::OwnerEndpoint{
        id,owner,paths,order,action,layout,retirement,enumeration,import};
    vec![
        e("envelope.scalars.early","workload.used.limit",383,0,E::RetireCell,
            layout::<(DecoderWorkload,u64,u64)>(),layout::<&mut (DecoderWorkload,u64,u64)>(),false,None),
        e("envelope.controller.early","envelope.controller.before.context",383,1,E::ImportDeepDrop,
            layout::<XQ>(),layout::<&mut XQ>(),false,Some("NATIVE_CHARGE_DROP")),
        e("envelope.controller.transfer","controller.to.helper",3712,0,E::Transfer,
            layout::<XQ>(),layout::<&mut XQ>(),false,None),
        e("envelope.ledger.transfer","Copy.ledger.to.helper",3712,1,E::Transfer,
            layout::<Option<Ledger>>(),layout::<&mut Option<Ledger>>(),true,None),
        e("envelope.scalars.after.context","workload.used.limit",2688,2,E::RetireCell,
            layout::<(DecoderWorkload,u64,u64)>(),layout::<&mut (DecoderWorkload,u64,u64)>(),false,None),
        e("envelope.root.to.admission","helper.root.to.admission.root",512,0,E::Transfer,
            layout::<XR>(),layout::<&mut XR>(),false,None),
        e("envelope.admission.escape","SourceAdmission",512,0,E::EscapedOwner,
            layout::<SourceAdmission>(),layout::<&mut SourceAdmission>(),false,None),
        e("admission.guard.unlock","MutexGuard.Ledger",12,0,E::Transfer,
            layout::<TestGuard>(),layout::<&mut TestGuard>(),false,Some("STD_ADMISSION_LOCK_UNLOCK")),
        e("admission.field.root.dispatch","admission.root.Arc.release",31,0,E::Transfer,
            layout::<XR>(),layout::<&mut XR>(),false,Some("FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP")),
        e("admission.field.workload.dispatch","admission.workload",31,1,E::Transfer,
            layout::<DecoderWorkload>(),layout::<&mut DecoderWorkload>(),false,None),
        e("admission.field.reserved.dispatch","admission.reserved",31,2,E::Transfer,
            layout::<bool>(),layout::<&mut bool>(),false,None),
    ]
}
fn admission_branch_oracle()->Vec<evidence::AdmissionBranch> {
    let b=|id,paths,last,predicate,controller_owner|evidence::AdmissionBranch{id,paths,last,predicate,controller_owner};
    vec![
        b("invalid.batch",1,"batch.or",false,"envelope.controller.early"),
        b("zero.input",2,"input.or",false,"envelope.controller.early"),
        b("outside.range",4,"range.or",false,"envelope.controller.early"),
        b("sum.overflow.None",8,"sum.None.true",false,"envelope.controller.early"),
        b("sum.above.Some",16,"predicate.return",true,"envelope.controller.early"),
        b("accepted.sum",4064,"request.if",true,"envelope.controller.transfer"),
        b("root.floor.Error",32,"root.residual.convert",true,"envelope.controller.early"),
        b("root.Capacity",64,"root.return",true,"envelope.controller.early"),
        b("context.floor.Error",128,"context.residual.convert",true,"helper.controller.early"),
        b("context.native.Error",128,"context.residual.convert",true,"native.self.after.builder"),
        b("envelope.pretransfer.unwind",256,"root.floor.forward",true,"envelope.controller.early"),
        b("helper.floor.unwind",2048,"context.arguments.forward",true,"helper.controller.early"),
        b("helper.native.unwind",2048,"context.arguments.forward",true,"native.self.after.builder"),
        b("helper.callback.unwind",2048,"context.arguments.forward",true,"callback.self.unwind"),
        b("success",512,"envelope.return",true,"envelope.admission.escape"),
        b("configured.skip.burn",1,"drop.return",false,"admission.field.root.dispatch"),
        b("unconfigured.ledger.None",2,"ledger.if.Some",false,"admission.field.root.dispatch"),
        b("unconfigured.lock.Ok",4,"guard.drop.unlock",false,"admission.field.root.dispatch"),
        b("unconfigured.lock.poison",8,"guard.drop.unlock",false,"admission.field.root.dispatch"),
    ]
}
fn admission_alias_oracle()->Vec<evidence::AdmissionAlias> {
    let a=|caller,owner,convention|evidence::AdmissionAlias{caller,owner,convention};
    vec![
        a("root.floor.forward","root.entry/entry","callee C owns tuple cells; caller traffic only; root floor instance"),
        a("context.arguments.forward","context.entry/entry","callee C owns actual/formal; consumes controller and Copy ledger"),
        a("context.result.forward","context.entry/return","callee C owns result/return; caller forwarding and Try remain local"),
        a("envelope.root.to.admission","root.escape","same returned root transfer; metadata not second backing drop"),
        a("admission.sum.Some","unselected.admission.predicate","standalone witness excluded; selected body billed once here"),
        a("admission.field.root.dispatch","FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP","local dispatch only; nonfinal Arc release is not final Context destruction"),
    ]
}
fn admission_endpoints_audit(actual:&[evidence::OwnerEndpoint])->Result<(),&'static str> {
    let expected=admission_endpoint_oracle();if actual.len()!=expected.len(){return Err("endpoint count");}
    for (a,e) in actual.iter().zip(expected){if *a!=e{return Err(e.id);}}
    Ok(())
}
#[test]
fn stage_t_seed_admission_branch_owner_endpoint_and_alias_oracles() {
    use evidence::EndpointAction as E;
    let d=evidence::SEED_ADMISSION_COMPONENT;
    assert_eq!(admission_endpoints_audit(d.endpoints),Ok(()));
    assert_eq!(d.branches,admission_branch_oracle());assert_eq!(d.aliases,admission_alias_oracle());
    let mut total=[0;4];
    for e in admission_endpoint_oracle() {
        if matches!(e.action,E::RetireCell|E::ImportDeepDrop) {
            let z=e.retirement[0] as u128;
            for (i,n) in [1,if e.enumeration{1}else{0},um(2,z),z].into_iter().enumerate(){total[i]=ua(total[i],n);}
        }
    }
    assert_eq!(row128(d.endpoint_frontiers),total);
    let early=d.endpoints.iter().find(|e|e.id=="envelope.controller.early").unwrap();
    assert_eq!(early.paths & (128|512|1024|2048),0); // no double retirement after transfer/abort
    assert_eq!(d.endpoints.iter().filter(|e|e.owner=="helper.root.to.admission.root").count(),1);
    assert_eq!(d.occurrences.iter().filter(|o|o.instance==evidence::HelperInstance::SelectedPredicate).count(),1);
    let mut wrong=admission_endpoint_oracle();wrong.remove(0);assert_eq!(admission_endpoints_audit(&wrong),Err("endpoint count"));
    let mut wrong=admission_endpoint_oracle();wrong[1].paths|=128;assert_eq!(admission_endpoints_audit(&wrong),Err("envelope.controller.early"));
    let mut wrong=admission_endpoint_oracle();wrong[8].action=E::ImportDeepDrop;assert_eq!(admission_endpoints_audit(&wrong),Err("admission.field.root.dispatch"));
    let mut wrong=admission_endpoint_oracle();wrong.push(wrong[8]);assert_eq!(admission_endpoints_audit(&wrong),Err("endpoint count"));
    let mut branches=admission_branch_oracle();branches[3].predicate=true;assert_ne!(d.branches,branches);
    let mut branches=admission_branch_oracle();branches.iter_mut().find(|b|b.id=="configured.skip.burn").unwrap().last="burn.write";assert_ne!(d.branches,branches);
    let mut aliases=admission_alias_oracle();aliases[0].owner="context.entry/entry";assert_ne!(d.aliases,aliases);
}
fn admission_imports_audit(local:&[evidence::HelperImport],parent:&[evidence::HelperImport])->Result<(),&'static str> {
    use evidence::ImportStatus::{QualifiedInherited as Q,Unresolved as U};
    let expected=[("ACCEPTED_SEED_HELPERS",false,Q),("CandidateConstructorAndCaller",false,U),("STD_ADMISSION_LOCK_UNLOCK",false,Q),
        ("NATIVE_PUBLIC_PAYLOAD_ACCESSORS",false,Q)];
    if local.len()!=expected.len(){return Err("local import count");}
    for (i,(id,deep,status)) in local.iter().zip(expected) {
        if (i.id,i.deep_owner,i.status,i.occurrences)!=(id,deep,status,1){return Err(id);}
    }
    for id in ["ADMISSION_ENVELOPE","FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP","FIRST_SPONSOR_BACKING_FIT"] {
        let found:Vec<_>=parent.iter().filter(|i|i.id==id).collect();
        if found.len()!=1||found[0].status!=U||found[0].occurrences!=1{return Err(id);}
    }
    Ok(())
}
fn admission_resolution_audit(d:evidence::EnvelopeBodyAndLocalAdmissionDrop)->Result<(),&'static str> {
    if !d.envelope_body_source_resolved{return Err("body/typed-boundary inventory");}
    if d.admission_envelope_resolved{return Err("ADMISSION_ENVELOPE");}
    if d.whole_seed_closed{return Err("whole_seed_closed");}
    if !d.local_totals_exclude_import_bodies{return Err("import body exclusions");}
    Ok(())
}
#[test]
fn stage_t_seed_admission_import_partition_and_open_gates() {
    let d=evidence::SEED_ADMISSION_COMPONENT;let parent=evidence::SEED_HELPER_COMPONENT;
    assert_eq!(admission_imports_audit(d.imports,parent.imports),Ok(()));
    assert_eq!(d.imports.len(),4);
    assert_eq!(admission_resolution_audit(d),Ok(()));
    assert!(d.envelope_body_source_resolved);assert!(!d.admission_envelope_resolved);assert!(!d.whole_seed_closed);
    assert!(d.local_totals_exclude_import_bodies);
    let synchronization=d.imports.iter().find(|i|i.id=="STD_ADMISSION_LOCK_UNLOCK").unwrap();
    for pin in ["qualified logical source-facing boundaries", "drop.entry and guard.drop.unlock",
        "typed mutable receiver/formal/result/retirement cells", "no runtime F operand exists",
        "no compiled-glue ABI is measured", "guard retirement/unlock and admission field dispatch remain accounted once",
        "native guard-unlock implementation is inherited", "not free work or a second backing destruction",
        "Std synchronization contention/retries, unwind runtime and physical CPU internals excluded",
        "no bounded lock execution claim or final-root custody closure"] {assert!(synchronization.contract.contains(pin));}
    let native=parent.imports.iter().find(|i|i.id=="NATIVE_CHARGE_DROP").unwrap();
    assert_eq!((native.status,native.occurrences,native.deep_owner),(evidence::ImportStatus::QualifiedInherited,1,true));
    for pin in ["releases on original Budget", "typed source entry/return and retirement cells",
        "no runtime F operand or measured compiled-glue ABI", "not imported twice",
        "neither adds another deep-root drop nor closes final-root custody",
        "unwind-runtime and physical CPU internals remain outside"] {assert!(native.contract.contains(pin));}
    let mut flags=d;flags.envelope_body_source_resolved=false;
    assert_eq!(admission_resolution_audit(flags),Err("body/typed-boundary inventory"));
    let mut flags=d;flags.admission_envelope_resolved=true;
    assert_eq!(admission_resolution_audit(flags),Err("ADMISSION_ENVELOPE"));
    let mut flags=d;flags.whole_seed_closed=true;
    assert_eq!(admission_resolution_audit(flags),Err("whole_seed_closed"));
    let mut flags=d;flags.local_totals_exclude_import_bodies=false;
    assert_eq!(admission_resolution_audit(flags),Err("import body exclusions"));
    assert!(!parent.admission_envelope_resolved);assert!(!parent.whole_seed_closed);
    assert_eq!(parent.envelope_body_and_local_admission_drop.occurrences.len(),3);
    assert!(d.imports[1].contract.contains("actual new_stage_t clamp/seed Work guard"));
    assert!(d.imports[1].contract.contains("extra priced boundary"));
    let final_root=parent.imports.iter().find(|i|i.id=="FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP").unwrap();
    for pin in ["nonfinal release is NOT Context destruction","Context::drop configured.take",
        "excludes newly owned SourceAdmission burn/lock","qualified inherited audit"] {assert!(final_root.contract.contains(pin));}
    // Explicit remap: old combined FINAL_CONTEXT_CONFIGURED_ADMISSION_CLEANUP
    // becomes remaining root cleanup only; local burn/lock/field dispatch here.
    assert!(!parent.imports.iter().any(|i|i.id=="FINAL_CONTEXT_CONFIGURED_ADMISSION_CLEANUP"));
    assert_eq!(parent.endpoints.iter().find(|e|e.id=="root.escape").unwrap().import,Some("FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP"));
    let floor_instances:Vec<_>=parent.occurrences.iter().filter(|o|o.edge.ends_with("floor.literal")).collect();
    assert_eq!(floor_instances.len(),2);assert_eq!(floor_instances[0].repeats,22);assert_eq!(floor_instances[1].repeats,22);
    assert_ne!(floor_instances[0].instance,floor_instances[1].instance);
    assert_eq!(parent.occurrences.len(),28); // accepted tables imported unchanged once
    assert!(!d.occurrences.iter().any(|o|o.instance==evidence::HelperInstance::PredicateDefinition));
    let mut local=d.imports.to_vec();local.remove(1);assert_eq!(admission_imports_audit(&local,parent.imports),Err("local import count"));
    let mut local=d.imports.to_vec();local[1].status=evidence::ImportStatus::QualifiedInherited;
    assert_eq!(admission_imports_audit(&local,parent.imports),Err("CandidateConstructorAndCaller"));
    for (index,id) in ["ACCEPTED_SEED_HELPERS","CandidateConstructorAndCaller","STD_ADMISSION_LOCK_UNLOCK","NATIVE_PUBLIC_PAYLOAD_ACCESSORS"].into_iter().enumerate() {
        let mut local=d.imports.to_vec();local.remove(index);
        assert_eq!(admission_imports_audit(&local,parent.imports),Err("local import count"));
        let mut local=d.imports.to_vec();local[index].occurrences=2;
        assert_eq!(admission_imports_audit(&local,parent.imports),Err(id));
        let mut local=d.imports.to_vec();local[index].deep_owner=true;
        assert_eq!(admission_imports_audit(&local,parent.imports),Err(id));
        let mut local=d.imports.to_vec();local[index].status=match local[index].status {
            evidence::ImportStatus::QualifiedInherited=>evidence::ImportStatus::Unresolved,
            evidence::ImportStatus::Unresolved=>evidence::ImportStatus::QualifiedInherited,
        };
        assert_eq!(admission_imports_audit(&local,parent.imports),Err(id));
    }
    for id in ["ADMISSION_ENVELOPE","FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP","FIRST_SPONSOR_BACKING_FIT"] {
        let mut imports=parent.imports.to_vec();imports.retain(|i|i.id!=id);
        assert_eq!(admission_imports_audit(d.imports,&imports),Err(id));
        let mut imports=parent.imports.to_vec();imports.iter_mut().find(|i|i.id==id).unwrap().status=evidence::ImportStatus::QualifiedInherited;
        assert_eq!(admission_imports_audit(d.imports,&imports),Err(id));
    }
}

fn admission_typed_source_audit(source:&str)->Result<(),&'static str> {
    let typed_scope=source.contains("/// Body/typed-boundary inventory only; excludes callable ABI/import closure.");
    let source=tokens(source).join(" ");
    // Reject forbidden trait-method references in production census, including
    // qualified trait paths. These are strings only, never compiled probes.
    if source.contains("Drop > : : drop") || source.contains("Drop : : drop") {
        return Err("forbidden explicit Drop item");
    }
    if !typed_scope{return Err("typed source resolution scope");}
    for (id,pin) in [
        ("four-argument item","where F: FnOnce(Q, DecoderWorkload, u64, u64) -> Res<SourceAdmission>"),
        ("real associated item","admission_layouts(&SourceAdmission::seed_admission_envelope_stage_t)"),
        ("u64 inclusive range","&RangeInclusive::<u64>::contains::<u64>"),
        ("whole range","b::<RangeInclusive<u64>>(\"range.aggregate\", ERANGE, 1, false)"),
        ("whole admission","b::<SourceAdmission>(\"Self.aggregate\", ES, 1, false)"),
        ("typed destructor declaration","pub(super) destructor_entry: BoundaryLayouts"),
        ("typed destructor entry","destructor_entry: boundary::<(&'static mut SourceAdmission,), ()>()"),
        ("real payload loan","payload: method1::<&'static OC, &'static Context, _>(&OC::payload)"),
        ("real lock result","lock: method1::<&'static Mutex<Ledger>, LockResult<Guard>, _>(&Mutex::<Ledger>::lock)"),
        ("real guard recovery","poison: method1::<Poison, Guard, _>(&PoisonError::<Guard>::into_inner)"),
        ("typed guard declaration","pub(super) guard_drop_entry: BoundaryLayouts"),
        ("mutable guard endpoint","guard_drop_entry: boundary::<(&'static mut Guard,), ()>()"),
    ] {if !source.contains(&tokens(pin).join(" ")){return Err(id);}}
    Ok(())
}
#[test]
fn stage_t_seed_admission_same_layout_source_type_substitutions_rejected() {
    let source=include_str!("census.rs");assert_eq!(admission_typed_source_audit(source),Ok(()));
    // Same numeric layout is no proof of type/item identity. Check source and
    // actual-item constraints, rather than require unequal pointer/tuple sizes.
    for (from,to,error) in [
        ("FnOnce(Q, DecoderWorkload, u64, u64)","FnOnce((Q, DecoderWorkload, u64, u64))","four-argument item"),
        ("&RangeInclusive::<u64>::contains::<u64>","&RangeInclusive::<i64>::contains::<i64>","u64 inclusive range"),
        ("b::<SourceAdmission>(\"Self.aggregate\"","b::<(Root, DecoderWorkload, bool)>(\"Self.aggregate\"","whole admission"),
        ("&OC::payload","&<Context as Deref>::deref","real payload loan"),
        ("guard_drop_entry: boundary::<(&'static mut Guard,)","guard_drop_entry: boundary::<(&'static Guard,)","mutable guard endpoint"),
        ("destructor_entry: boundary::<(&'static mut SourceAdmission,)","destructor_entry: boundary::<(&'static SourceAdmission,)","typed destructor entry"),
        ("pub(super) destructor_entry: BoundaryLayouts","pub(super) destructor_entry: MethodLayouts","typed destructor declaration"),
        ("pub(super) guard_drop_entry: BoundaryLayouts","pub(super) guard_drop_entry: MethodLayouts","typed guard declaration"),
        ("destructor_entry: boundary::<(&'static mut SourceAdmission,), ()>()","destructor_entry: method1(&unavailable)","typed destructor entry"),
        ("guard_drop_entry: boundary::<(&'static mut Guard,), ()>()","guard_drop_entry: method1(&unavailable)","mutable guard endpoint"),
        ("/// Body/typed-boundary inventory only; excludes callable ABI/import closure.","/// Whole callable closure claimed.","typed source resolution scope"),
    ] {assert_eq!(admission_typed_source_audit(&source.replace(from,to)),Err(error));}
    for forbidden in ["&<SourceAdmission as Drop>::drop", "&<Guard as std::ops::Drop>::drop", "&Drop::drop"] {
        assert_eq!(admission_typed_source_audit(&format!("{source}\n{forbidden}")),Err("forbidden explicit Drop item"));
    }
}
define_seed_context_floor!(seed_test_item(LEGACY_FLOOR), context_control_bytes,
    arc_header_bytes, slots, iter, bytes);
define_seed_context_floor!(seed_test_item(T_FLOOR), stage_t_seed_context_control_bytes,
    stage_t_seed_arc_header_bytes, slots, iter, bytes);
define_seed_context_helper!(seed_test_item(LEGACY_CONTEXT), legacy, new_context,
    context_control_bytes, controller, ledger, charged);
define_seed_context_helper!(seed_test_item(T_CONTEXT), stage_t, new_context_stage_t,
    stage_t_seed_context_control_bytes, controller, ledger, charged);
define_seed_context_factory!(seed_test_item(T_FACTORY), ledger);
define_seed_root_floor!(seed_test_item(LEGACY_ROOT), [pub(crate)], root_control_bytes,
    context_control_bytes, bytes);
define_seed_root_floor!(seed_test_item(T_ROOT), [], root_control_bytes_stage_t,
    stage_t_seed_context_control_bytes, bytes);
define_seed_arc_floor!(seed_test_item(LEGACY_ARC), [pub(crate)], arc_header_bytes,
    T, layout, offset, |_| Error::Overflow);
define_seed_arc_floor!(seed_test_item(T_ARC), [], stage_t_seed_arc_header_bytes,
    T, layout, offset, stage_t_seed_layout_error);

// Frozen pre-extraction literals, not generated from production tables/source.
const FLOOR_BEFORE: &str = r#"
fn context_control_bytes() -> Result<usize, Error> {
    let slots = [
        3 * size_of::<Context>(),
        3 * size_of::<OnceLock<OwnedCharged<Configured>>>(),
        3 * size_of::<OwnedCharged<Context>>(),
        3 * size_of::<Arc<OwnedCharged<Context>>>(),
        3 * size_of::<SourceAdmission>(),
        3 * size_of::<ReserveBootstrapPhase>(),
        3 * size_of::<PrivatePreparedConfiguration>(),
        3 * size_of::<Result<SourceAdmission, Error>>(),
        3 * size_of::<Result<ReserveBootstrapPhase, Error>>(),
        3 * size_of::<Result<PrivatePreparedConfiguration, Error>>(),
        3 * size_of::<Result<OwnedCharged<Configured>, OwnedCharged<Configured>>>(),
        3 * size_of::<json::Limits>(),
        3 * size_of::<Result<json::ValueQuote, json::Error>>(),
        3 * size_of::<json::ValueQuote>(),
        3 * size_of::<Result<OwnedCharged<ImportedValue>, json::Error>>(),
        3 * size_of::<OwnedCharged<Vec<u8>>>(),
        3 * size_of::<Result<OwnedCharged<Context>, NativeError>>(),
        3 * size_of::<Result<Arc<OwnedCharged<Context>>, Error>>(),
        3 * size_of::<Option<Ledger>>(),
        3 * size_of::<Mutex<Ledger>>(),
        3 * size_of::<Result<u64, std::num::TryFromIntError>>(),
        3 * size_of::<JsonPayment>(),
    ];
    let mut iter = slots.into_iter();
    let bytes = add(std::mem::size_of_val(&slots), std::mem::size_of_val(&iter))?;
    iter.try_fold(add(bytes, arc_header_bytes::<OwnedCharged<Context>>()?)?, add)
}
"#;
const CONTEXT_BEFORE: &str = r#"
fn new_context(
    controller: OwnedExternalCharge,
    ledger: Option<Ledger>,
) -> Result<Arc<OwnedCharged<Context>>, Error> {
    if controller.payload_bytes() < context_control_bytes()? { return Err(Error::Capacity); }
    let charged = controller.try_build(|_| Ok(Context {
        configured: OnceLock::new(),
        ledger: ledger.map(Mutex::new),
    })).map_err(Error::Native)?;
    Ok(Arc::new(charged))
}
"#;
const ROOT_BEFORE: &str = r#"
pub(crate) fn root_control_bytes() -> Result<usize, Error> {
    let bytes = add(context_control_bytes()?, EARLY_QUERY_PEAK_BYTES)?;
    add(bytes, EARLY_RESERVE_ENTRY_BYTES)
}
"#;
const ARC_BEFORE: &str = r#"
pub(crate) fn arc_header_bytes<T>() -> Result<usize, Error> {
    let (layout, offset) = Layout::new::<[AtomicUsize; 2]>()
        .extend(Layout::new::<T>())
        .map_err(|_| Error::Overflow)?;
    add(
        offset,
        layout
            .pad_to_align()
            .size()
            .checked_sub(add(offset, size_of::<T>())?)
            .ok_or(Error::Overflow)?,
    )
}
"#;

// Narrow lexer for these pinned Rust items: preserve identifiers, numbers,
// literals, delimiters and punctuation. Never erase identifier boundaries.
fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let ch = rest.chars().next().unwrap();
        if ch.is_whitespace() { rest = &rest[ch.len_utf8()..]; continue; }
        if rest.starts_with("//") {
            rest = rest.find('\n').map(|i| &rest[i + 1..]).unwrap_or("");
            continue;
        }
        if rest.starts_with("/*") {
            let mut depth = 1;
            let mut i = 2;
            while depth != 0 {
                assert!(i < rest.len(), "unterminated comment");
                if rest[i..].starts_with("/*") { depth += 1; i += 2; }
                else if rest[i..].starts_with("*/") { depth -= 1; i += 2; }
                else { i += rest[i..].chars().next().unwrap().len_utf8(); }
            }
            rest = &rest[i..]; continue;
        }
        let n = if ch.is_ascii_alphanumeric() || ch == '_' {
            rest.char_indices().find(|(_, c)| !c.is_ascii_alphanumeric() && *c != '_')
                .map(|(i, _)| i).unwrap_or(rest.len())
        } else if ch == '"' {
            let mut escaped = false;
            let mut end = None;
            for (i, c) in rest.char_indices().skip(1) {
                if !escaped && c == '"' { end = Some(i + 1); break; }
                if !escaped && c == '\\' { escaped = true; } else { escaped = false; }
            }
            end.expect("unterminated string")
        } else { ch.len_utf8() };
        out.push(rest[..n].to_owned()); rest = &rest[n..];
    }
    out
}

#[test]
fn stage_t_seed_helpers_legacy_expanded_tokens() {
    for (actual, baseline) in [(LEGACY_FLOOR, FLOOR_BEFORE), (LEGACY_CONTEXT, CONTEXT_BEFORE),
        (LEGACY_ROOT, ROOT_BEFORE), (LEGACY_ARC, ARC_BEFORE)] {
        assert_eq!(tokens(actual), tokens(baseline));
        // No cfg-dependent executable helper tokens; default/test comparison is
        // identical. Configured's existing cfg-dependent layout is NOT equated.
        assert!(!tokens(actual).iter().any(|t| t == "cfg"));
    }
    assert_ne!(tokens("a b"), tokens("ab"));
    assert_ne!(tokens("(a)"), tokens("a"));
}

#[test]
fn stage_t_seed_helpers_selected_expanded_tokens() {
    assert_eq!(tokens(T_FACTORY), tokens(r#"
fn stage_t_context_builder(ledger: Option<Ledger>)
    -> impl FnOnce(&Budget) -> Result<Context, NativeError>
{
    move |_| Ok(Context {
        configured: OnceLock::new(),
        ledger: ledger.map(Mutex::new),
    })
}
"#));
    assert_eq!(tokens(T_CONTEXT), tokens(r#"
fn new_context_stage_t(
    controller: OwnedExternalCharge,
    ledger: Option<Ledger>,
) -> Result<Arc<OwnedCharged<Context>>, Error> {
    if controller.payload_bytes() < stage_t_seed_context_control_bytes()? { return Err(Error::Capacity); }
    let charged = controller.try_build(stage_t_context_builder(ledger)).map_err(Error::Native)?;
    Ok(Arc::new(charged))
}
"#));
    assert_eq!(tokens(T_ROOT), tokens(r#"
fn root_control_bytes_stage_t() -> Result<usize, Error> {
    let bytes = add(stage_t_seed_context_control_bytes()?, EARLY_QUERY_PEAK_BYTES)?;
    add(bytes, EARLY_RESERVE_ENTRY_BYTES)
}
"#));
    // Explicit, finite substitutions of two callee identifiers; all other floor
    // operands must retain the independent 22-slot baseline verbatim.
    let expected_floor: Vec<_> = tokens(FLOOR_BEFORE).into_iter().map(|t| match t.as_str() {
        "context_control_bytes" => "stage_t_seed_context_control_bytes".to_owned(),
        "arc_header_bytes" => "stage_t_seed_arc_header_bytes".to_owned(), _ => t,
    }).collect();
    assert_eq!(tokens(T_FLOOR), expected_floor);
    assert_eq!(tokens(T_ARC), tokens(r#"
fn stage_t_seed_arc_header_bytes<T>() -> Result<usize, Error> {
    let (layout, offset) = Layout::new::<[AtomicUsize; 2]>()
        .extend(Layout::new::<T>()).map_err(stage_t_seed_layout_error)?;
    add(offset, layout.pad_to_align().size()
        .checked_sub(add(offset, size_of::<T>())?).ok_or(Error::Overflow)?,)
}
"#));
}

type A = [usize; 2];
const fn layout<T>() -> A { [size_of::<T>(), align_of::<T>()] }
const fn call_layouts<A0, R>() -> [A; 10] {
    [layout::<A0>(), layout::<A0>(), layout::<&A0>(), layout::<&mut A0>(),
        layout::<&mut A0>(), layout::<R>(), layout::<R>(), layout::<&R>(),
        layout::<&mut R>(), layout::<&mut R>()]
}
fn check_boundary(actual: evidence::BoundaryLayouts, expected: [A; 10]) {
    assert_eq!([actual.actual, actual.formal, actual.actual_shared, actual.actual_retirement,
        actual.formal_retirement, actual.output, actual.returned, actual.output_shared,
        actual.output_retirement, actual.returned_retirement], expected);
}
const fn function_layouts<F>(_: &F) -> [A; 3] {
    [layout::<F>(), layout::<&F>(), layout::<&mut F>()]
}
fn check_item(actual: evidence::ItemLayouts, expected: [A; 3]) {
    assert_eq!([actual.item, actual.shared, actual.retirement], expected);
}

struct BuilderOracle {
    factory: [A; 3], builder: [A; 3], native: [A; 3], helper: [A; 3],
    boundaries: [[A; 10]; 8],
}
// Independent inference from the real factory AND real instantiated native
// method, never a copied closure, function-pointer cast or invocation.
const fn builder_oracle<Maker, Closure, Build, Helper>(maker: &Maker, build: &Build, helper: &Helper)
    -> BuilderOracle
where
    Maker: FnOnce(Option<Ledger>) -> Closure,
    Closure: for<'b> FnOnce(&'b Budget) -> Result<Context, NativeError>,
    Build: FnOnce(OwnedExternalCharge, Closure) -> Result<OwnedCharged<Context>, NativeError>,
    Helper: FnOnce(OwnedExternalCharge, Option<Ledger>) -> Result<Arc<OwnedCharged<Context>>, Error>,
{
    BuilderOracle {
        factory: function_layouts(maker),
        builder: [layout::<Closure>(), layout::<&Closure>(), layout::<&mut Closure>()],
        native: function_layouts(build), helper: function_layouts(helper),
        boundaries: [
            call_layouts::<(Option<Ledger>,), Closure>(),
            call_layouts::<(Maker, (Option<Ledger>,)), Closure>(),
            call_layouts::<(OwnedExternalCharge, Closure), Result<OwnedCharged<Context>, NativeError>>(),
            call_layouts::<(Build, (OwnedExternalCharge, Closure)), Result<OwnedCharged<Context>, NativeError>>(),
            call_layouts::<(Closure, (&'static Budget,)), Result<Context, NativeError>>(),
            call_layouts::<(&'static Budget,), Result<Context, NativeError>>(),
            call_layouts::<(OwnedExternalCharge, Option<Ledger>), Result<Arc<OwnedCharged<Context>>, Error>>(),
            call_layouts::<(Helper, (OwnedExternalCharge, Option<Ledger>)), Result<Arc<OwnedCharged<Context>>, Error>>(),
        ],
    }
}
const BUILDER_ORACLE: BuilderOracle = builder_oracle(&stage_t_context_builder,
    &OwnedExternalCharge::try_build::<Context>, &new_context_stage_t);
const FLOOR_ITEM_ORACLE: [[A; 3]; 3] = [
    function_layouts(&stage_t_seed_context_control_bytes),
    function_layouts(&SourceAdmission::root_control_bytes_stage_t),
    function_layouts(&stage_t_seed_arc_header_bytes::<OwnedCharged<Context>>),
];

fn check_try<T, E>(actual: evidence::TryLayouts) {
    assert_eq!([actual.result, actual.result_retirement, actual.flow, actual.flow_retirement,
        actual.residual, actual.residual_retirement, actual.success, actual.success_retirement,
        actual.error, actual.error_retirement], [
        layout::<Result<T, E>>(), layout::<&mut Result<T, E>>(),
        layout::<ControlFlow<Result<Infallible, E>, T>>(),
        layout::<&mut ControlFlow<Result<Infallible, E>, T>>(),
        layout::<Result<Infallible, E>>(), layout::<&mut Result<Infallible, E>>(),
        layout::<T>(), layout::<&mut T>(), layout::<E>(), layout::<&mut E>(),
    ]);
}

#[test]
fn stage_t_seed_helpers_opaque_factory_abi() {
    let e = evidence::CONTEXT_BUILDER;
    let o = &BUILDER_ORACLE;
    check_item(e.factory, o.factory); check_item(e.builder, o.builder);
    check_item(e.native_item, o.native); check_item(e.helper_item, o.helper);
    for (actual, expected) in [e.factory_boundary, e.factory_call, e.native_boundary,
        e.native_call, e.callback_call, e.callback_boundary, e.helper_boundary, e.helper_call]
        .into_iter().zip(o.boundaries) { check_boundary(actual, expected); }
    assert_eq!(e.budget_loan, layout::<&Budget>());
    assert_eq!(e.budget_loan_retirement, layout::<&mut &Budget>());
    assert_eq!(e.capture_operand, layout::<Option<Ledger>>());
    assert_eq!(e.capture_retirement, layout::<&mut Option<Ledger>>());
    assert_eq!(e.ledger, layout::<Ledger>());
    assert_eq!(e.ledger_retirement, layout::<&mut Ledger>());
    assert_eq!(e.context_fields, [layout::<OnceLock<OwnedCharged<Configured>>>(), layout::<Option<Mutex<Ledger>>>()]);
    assert_eq!(e.context_field_retirements, [layout::<&mut OnceLock<OwnedCharged<Configured>>>(),
        layout::<&mut Option<Mutex<Ledger>>>()]);
    assert_eq!(e.charged, layout::<OwnedCharged<Context>>());
    assert_eq!(e.charged_retirement, layout::<&mut OwnedCharged<Context>>());
    assert_eq!(e.charged_fields, [layout::<Context>(), layout::<OwnedExternalCharge>()]);
    assert_eq!(e.charged_field_retirements, [layout::<&mut Context>(), layout::<&mut OwnedExternalCharge>()]);
    assert_eq!(e.root, layout::<Arc<OwnedCharged<Context>>>());
    assert_eq!(e.root_retirement, layout::<&mut Arc<OwnedCharged<Context>>>());
    assert_eq!(e.admission, layout::<SourceAdmission>());
    assert_eq!(e.admission_retirement, layout::<&mut SourceAdmission>());
    check_try::<OwnedCharged<Context>, NativeError>(e.native_try);
    check_try::<Context, NativeError>(e.callback_try);
    check_try::<OwnedCharged<Context>, Error>(e.mapped_try);
    check_try::<Arc<OwnedCharged<Context>>, Error>(e.helper_try);
    // Intentionally NO assertion equating opaque F with Option<Ledger>.
}

struct UnaryOracle { item: [A; 3], receiver: [A; 2], boundaries: [[A; 10]; 3], mapped: [A; 2] }
const fn unary_oracle<R, Arg, Out, Mapped, Callable>(f: &Callable) -> UnaryOracle
where Callable: FnOnce(Arg) -> Out,
{
    UnaryOracle { item: function_layouts(f), receiver: [layout::<R>(), layout::<&mut R>()],
        boundaries: [call_layouts::<(R, Callable), Mapped>(),
            call_layouts::<(Callable, (Arg,)), Out>(), call_layouts::<(Arg,), Out>()],
        mapped: [layout::<Mapped>(), layout::<&mut Mapped>()] }
}
const MUTEX_ORACLE: UnaryOracle = unary_oracle::<Option<Ledger>, Ledger, Mutex<Ledger>, Option<Mutex<Ledger>>, _>(&Mutex::<Ledger>::new);
const PREDICATE_ORACLE: UnaryOracle = unary_oracle::<Option<u64>, u64, bool, bool, _>(&stage_t_seed_sum_exceeds);
const LAYOUT_ORACLE: UnaryOracle = unary_oracle::<Result<(Layout, usize), LayoutError>, LayoutError, Error,
    Result<(Layout, usize), Error>, _>(&stage_t_seed_layout_error);
const NATIVE_ORACLE: UnaryOracle = unary_oracle::<Result<OwnedCharged<Context>, NativeError>, NativeError, Error,
    Result<OwnedCharged<Context>, Error>, _>(&Error::Native);

#[test]
fn stage_t_seed_helpers_named_mapper_abis() {
    for (e, o) in [(evidence::MUTEX_MAP, &MUTEX_ORACLE), (evidence::SUM_PREDICATE, &PREDICATE_ORACLE),
        (evidence::LAYOUT_ERROR, &LAYOUT_ORACLE), (evidence::NATIVE_ERROR, &NATIVE_ORACLE)] {
        check_item(e.item, o.item);
        assert_eq!([e.receiver, e.receiver_retirement], o.receiver);
        for (actual, expected) in [e.adapter, e.call, e.callback].into_iter().zip(o.boundaries) {
            check_boundary(actual, expected);
        }
        assert_eq!([e.mapped, e.mapped_retirement], o.mapped);
        assert_eq!(e.nominal_captures, layout::<()>());
        assert_eq!(e.captures_retirement, layout::<&mut ()>());
    }
}

#[test]
fn stage_t_seed_helpers_native_try_build_abis() {
    let e = evidence::TRY_BUILD_CONTROL;
    for b in [e.checked_inline_sub, e.checked_payload_add] {
        check_boundary(b, call_layouts::<(usize, usize), Option<usize>>());
    }
    check_boundary(e.payload_bytes, call_layouts::<(&OwnedExternalCharge,), usize>());
    check_boundary(e.resource_ok_or, call_layouts::<(Option<usize>, NativeError), Result<usize, NativeError>>());
    check_boundary(e.resize, call_layouts::<(&mut OwnedExternalCharge, usize), Result<(), NativeError>>());
    check_boundary(e.budget, call_layouts::<(&'static OwnedExternalCharge,), &'static Budget>());
    check_try::<usize, NativeError>(e.inline_try); check_try::<(), NativeError>(e.resize_try);
}

struct FoldOracle { item: [A; 3], calls: [[A; 10]; 4] }
const fn fold_oracle<Callback>(f: &Callback) -> FoldOracle
where Callback: FnMut(usize, usize) -> Result<usize, Error>,
{
    FoldOracle { item: function_layouts(f), calls: [
        call_layouts::<(&mut IntoIter<usize, 22>, usize, Callback), Result<usize, Error>>(),
        call_layouts::<(Callback, (usize, usize)), Result<usize, Error>>(),
        call_layouts::<(&mut Callback, (usize, usize)), Result<usize, Error>>(),
        call_layouts::<(usize, usize), Result<usize, Error>>(),
    ] }
}
const FOLD_ORACLE: FoldOracle = fold_oracle(&add);

#[test]
fn stage_t_seed_helpers_binary_fold_and_floor_abis() {
    let f = evidence::FLOOR_FOLD;
    check_item(f.item, FOLD_ORACLE.item);
    for (actual, expected) in [f.adapter, f.owned_call, f.mutable_call, f.callback]
        .into_iter().zip(FOLD_ORACLE.calls) { check_boundary(actual, expected); }
    assert_eq!([f.array, f.array_retirement], [layout::<[usize; 22]>(), layout::<&mut [usize; 22]>()]);
    assert_eq!([f.iterator, f.iterator_retirement], [layout::<IntoIter<usize, 22>>(), layout::<&mut IntoIter<usize, 22>>()]);
    assert_eq!([f.iterator_loan, f.iterator_loan_retirement], [layout::<&mut IntoIter<usize, 22>>(), layout::<&mut &mut IntoIter<usize, 22>>()]);
    assert_eq!([f.initial, f.initial_retirement], [layout::<usize>(), layout::<&mut usize>()]);
    assert_eq!([f.next, f.next_retirement], [layout::<Option<usize>>(), layout::<&mut Option<usize>>()]);
    check_try::<usize, Error>(f.result_try);
    assert_eq!([f.fold_flow, f.fold_flow_retirement], [layout::<ControlFlow<Result<Infallible, Error>, usize>>(),
        layout::<&mut ControlFlow<Result<Infallible, Error>, usize>>()]);
    let e = evidence::FLOORS;
    check_item(e.context_item, FLOOR_ITEM_ORACLE[0]);
    check_item(e.root_item, FLOOR_ITEM_ORACLE[1]);
    check_item(e.arc_item, FLOOR_ITEM_ORACLE[2]);
    for b in [e.context, e.root, e.arc] { check_boundary(b, call_layouts::<(), Result<usize, Error>>()); }
    for b in [e.arc_new, e.payload_new] { check_boundary(b, call_layouts::<(), Layout>()); }
    check_boundary(e.extend, call_layouts::<(&Layout, Layout), Result<(Layout, usize), LayoutError>>());
    check_boundary(e.pad, call_layouts::<(&Layout,), Layout>());
    check_boundary(e.size, call_layouts::<(&Layout,), usize>());
    check_boundary(e.checked_sub, call_layouts::<(usize, usize), Option<usize>>());
    check_boundary(e.option_ok_or, call_layouts::<(Option<usize>, Error), Result<usize, Error>>());
    check_try::<(Layout, usize), Error>(e.layout_try); check_try::<usize, Error>(e.scalar_try);
}

#[test]
fn stage_t_seed_helpers_definition_identity_and_source_barrier() {
    let source = include_str!("../../original_source.rs");
    let compact = tokens(source).join(" ");
    for pin in [
        "fn stage_t_seed_sum_exceeds(n: u64) -> bool { n > 40 }",
        "fn stage_t_seed_layout_error(_: std::alloc::LayoutError) -> Error { Error::Overflow }",
        "admission_new_body!(controller, workload, 0, BOOTSTRAP_SOURCE_WORK)",
        "admission_new_body!(controller, workload, STAGE_S_INITIAL_SEED, limit)",
        "define_seed_context_factory!(seed_emit_item(), ledger);",
        "define_seed_context_floor!(seed_emit_item(), context_control_bytes, arc_header_bytes, slots, iter, bytes);",
        "define_seed_context_floor!(seed_emit_item(), stage_t_seed_context_control_bytes, stage_t_seed_arc_header_bytes, slots, iter, bytes);",
        "define_seed_context_helper!(seed_emit_item(), legacy, new_context, context_control_bytes, controller, ledger, charged);",
        "define_seed_context_helper!(seed_emit_item(), stage_t, new_context_stage_t, stage_t_seed_context_control_bytes, controller, ledger, charged);",
        "define_seed_root_floor!(seed_emit_item(), [pub(crate)], root_control_bytes, context_control_bytes, bytes);",
        "define_seed_root_floor!(seed_emit_item(), [], root_control_bytes_stage_t, stage_t_seed_context_control_bytes, bytes);",
        "define_seed_arc_floor!(seed_emit_item(), [pub(crate)], arc_header_bytes, T, layout, offset, |_| Error::Overflow);",
        "define_seed_arc_floor!(seed_emit_item(), [], stage_t_seed_arc_header_bytes, T, layout, offset, stage_t_seed_layout_error);",
        "struct Context { configured: OnceLock<OwnedCharged<Configured>>, ledger: Option<Mutex<Ledger>>, }",
        "struct Ledger { used: u64, limit: u64, burned: bool, }",
        // Old definition pin remapped to facade selection; complete emitted
        // literals and both full constructors independently pinned below.
        r#"macro_rules! admission_new_body {
    ($controller:ident, $workload:ident, $used:expr, $limit:expr) => {
        define_seed_admission_body!(seed_emit_expression(), $controller, $workload,
            $used, $limit, root_control_bytes, new_context, [|n| n > 40])
    };
}"#,
        r#"pub(crate) fn new(controller: OwnedExternalCharge, workload: DecoderWorkload) -> Result<Self, Error> {
    admission_new_body!(controller, workload, 0, BOOTSTRAP_SOURCE_WORK)
}"#,
        r#"pub(crate) fn new_stage_s(controller: OwnedExternalCharge, workload: DecoderWorkload, user_source_cap: u64) -> Result<Self, Error> {
    let limit = user_source_cap.min(BOOTSTRAP_SOURCE_WORK);
    if limit < STAGE_S_INITIAL_SEED { return Err(Error::Work); }
    admission_new_body!(controller, workload, STAGE_S_INITIAL_SEED, limit)
}"#,
    ] { assert!(compact.contains(&tokens(pin).join(" ")), "missing source pin: {pin}"); }
    assert_eq!(compact.matches("fn stage_t_context_builder").count(), 1);
    assert_eq!(compact.matches("define_seed_context_factory ! ( seed_emit_item").count(), 1);
    assert_eq!(compact.matches("stage_t_context_builder ( $ ledger )").count(), 1);
    // Only the newly authorized dormant constructor/consume selections connect;
    // no direct root/floor helper call or standalone issuing item is introduced.
    assert_eq!(compact.matches("fn new_stage_t").count(),1);
    assert!(!compact.contains("fn consume_stage_t"));
    assert_eq!(compact.matches("T_INITIAL_SEED").count(),2);
    assert!(!compact.contains("T_TERMINAL_PAYLOAD"));
    assert!(!compact.contains("new_context_stage_t ("));
    assert!(!compact.contains("root_control_bytes_stage_t ("));
    let issuer = include_str!("../stage_t_issuer.rs");
    assert_eq!(tokens(issuer).join(" ").matches("define_stage_consume ! ( consume_stage_t").count(),1);
    assert!(!tokens(issuer).join(" ").contains("pub fn"));
    assert!(tokens(issuer).join(" ").contains(&tokens(
        "pub(super) use census::{SeedHelperComponent, SEED_HELPER_COMPONENT};").join(" ")));
    let native = tokens(include_str!("../../../../pllm-garble/src/shared_allocation.rs")).join(" ");
    assert!(native.contains(&tokens(r#"
let inline_bytes = size_of::<OwnedCharged<T>>()
    .checked_sub(size_of::<Self>()).ok_or(Error::Resource)?;
let payload_bytes = self.payload_bytes().checked_add(inline_bytes).ok_or(Error::Resource)?;
self.resize_payload(payload_bytes)?;
let payload = build(self.budget())?;
Ok(OwnedCharged { payload, charge: self, })
"#).join(" ")));
}

// Independent u128 source oracle. No production row/constructor/totals generate
// these expectations. Opaque callable layouts use the independent const-only
// witnesses above; all source identities and multiplicities below are literal.
#[derive(Clone)]
struct X {
    id: &'static str, kind: &'static str, paths: u16, n: usize,
    row: [u128; 4], cells: Vec<(A, A, bool)>,
}
const fn ua(a: u128, b: u128) -> u128 {
    match a.checked_add(b) { Some(n) => n, None => panic!("oracle add overflow") }
}
const fn um(a: u128, b: u128) -> u128 {
    match a.checked_mul(b) { Some(n) => n, None => panic!("oracle mul overflow") }
}
fn xc0(id: &'static str, a: [A; 10], paths: u16, n: usize, e: bool) -> X {
    let bytes = um(2, ua(a[0][0] as u128, a[5][0] as u128));
    X { id, kind: "C", paths, n, row: [1,1,bytes,bytes], cells: vec![
        (a[0],a[3],false),(a[1],a[4],false),(a[5],a[8],e),(a[6],a[9],e)] }
}
fn xc<T,R>(id: &'static str, p: u16, n: usize, e: bool) -> X { xc0(id,call_layouts::<T,R>(),p,n,e) }
fn xb0(id: &'static str, a: A, z: A, paths: u16, n: usize, e: bool) -> X {
    X { id, kind: "B", paths, n, row: [0,1,um(2,a[0] as u128),um(2,a[0] as u128)], cells: vec![(a,z,e),(a,z,e)] }
}
fn xb<T>(id: &'static str, p: u16, n: usize, e: bool) -> X { xb0(id,layout::<T>(),layout::<&mut T>(),p,n,e) }
fn xh<T>(id: &'static str, paths: u16, n: usize, e: bool) -> X {
    let a=layout::<T>(); let z=layout::<&mut T>(); let bit=layout::<bool>();
    X { id, kind:"H", paths,n, row:[0,1,ua(a[0] as u128,um(2,bit[0] as u128)),ua(a[0] as u128,bit[0] as u128)],
        cells:vec![(a,z,e),(bit,layout::<&mut bool>(),false)] }
}
fn xq<T,E0>(id: &'static str, paths: u16, n: usize) -> X {
    let r=layout::<Result<T,E0>>(); let f=layout::<ControlFlow<Result<Infallible,E0>,T>>();
    let residual=layout::<Result<Infallible,E0>>(); let t=layout::<T>(); let e=layout::<E0>();
    X { id,kind:"Q",paths,n,row:[0,2,
        ua(r[0] as u128,ua(um(2,f[0] as u128),ua(t[0] as u128,ua(um(2,residual[0] as u128),e[0] as u128)))),
        ua(f[0] as u128,ua(residual[0] as u128,ua(t[0] as u128,e[0] as u128)))],
        cells:vec![(f,layout::<&mut ControlFlow<Result<Infallible,E0>,T>>(),true),
            (residual,layout::<&mut Result<Infallible,E0>>(),true),(t,layout::<&mut T>(),false),(e,layout::<&mut E0>(),true)] }
}
fn xt0(id: &'static str, a:A, transfers:usize, events:usize, paths:u16, n:usize)->X {
    X { id,kind:"traffic",paths,n,row:[0,events as u128,um(transfers as u128,a[0] as u128),0],cells:vec![] }
}
fn xt<T>(id: &'static str,tr:usize,ev:usize,p:u16,n:usize)->X { xt0(id,layout::<T>(),tr,ev,p,n) }
// Independent literal path bits: overflow/capacity/native refusal/floor unwind/
// native unwind/callback unwind/success/abort. Not derived from production enum.
const XO:u16=1; const XC:u16=2; const XN:u16=4; const XFU:u16=8;
const XNU:u16=16; const XCU:u16=32; const XS:u16=64; const XA:u16=128;
const XF:u16=73; const XL:u16=255; const XPOST:u16=244;
type XR=Arc<OwnedCharged<Context>>;
type XOC=OwnedCharged<Context>;
type XQ=OwnedExternalCharge;
type XE<T>=Result<T,Error>;

fn source_oracles()->Vec<Vec<X>> {
    vec![vec![ // 0 root
        xc::<(),XE<usize>>("entry",XF,1,true),xc::<(),XE<usize>>("context.floor",XF,1,true),
        xq::<usize,Error>("context.floor.?",XF,1),xb::<usize>("early.query.constant",XF,1,false),
        xc::<(usize,usize),XE<usize>>("add.query",XF,1,true),xq::<usize,Error>("add.query.?",XF,1),
        xb::<usize>("bytes",XF,1,false),xb::<usize>("early.reserve.constant",XF,1,false),
        xc::<(usize,usize),XE<usize>>("add.reserve",XF,1,true),xt::<XE<usize>>("return",2,0,XF,1),
    ],vec![ // 1 floor, reused at two DISTINCT call instances
        xb::<[usize;22]>("slots",XF,1,false),xc::<([usize;22],),IntoIter<usize,22>>("into_iter",XF,1,false),
        xb::<IntoIter<usize,22>>("iter",XF,1,false),xb::<&[usize;22]>("slots.loan",XF,1,false),
        xc::<(&[usize;22],),usize>("size_of_val.slots",XF,1,false),xb::<&IntoIter<usize,22>>("iter.loan",XF,1,false),
        xc::<(&IntoIter<usize,22>,),usize>("size_of_val.iter",XF,1,false),
        xc::<(usize,usize),XE<usize>>("add.containers",XF,1,true),xq::<usize,Error>("add.containers.?",XF,1),
        xb::<usize>("bytes",XF,1,false),xb::<&mut IntoIter<usize,22>>("iter.mutable.loan",XF,1,false),
        xc::<(),XE<usize>>("arc.floor",XF,1,true),xq::<usize,Error>("arc.floor.?",XF,1),
        xc::<(usize,usize),XE<usize>>("add.arc",XF,1,true),xq::<usize,Error>("add.arc.?",XF,1),
        xb0("fold.item",FOLD_ORACLE.item[0],FOLD_ORACLE.item[2],XF,1,false),
        xc0("try_fold",FOLD_ORACLE.calls[0],XF,1,true),xc0("fold.mutable.call",FOLD_ORACLE.calls[2],XF,22,true),
        xc0("fold.callback",FOLD_ORACLE.calls[3],XF,22,true),xt::<XE<usize>>("fold.callback.return",2,0,XF,22),
        xt::<XE<usize>>("return",2,0,XF,1),
    ],vec![ // 2 Arc layout helper; pad_to_align receiver is BORROWED
        xc::<(),Layout>("layout.controls",XF,1,false),xc::<(),Layout>("layout.payload",XF,1,false),
        xb::<&Layout>("extend.loan",XF,1,false),xc::<(&Layout,Layout),Result<(Layout,usize),LayoutError>>("extend",XF,1,true),
        xb0("mapper.item",LAYOUT_ORACLE.item[0],LAYOUT_ORACLE.item[2],XF,1,false),
        xc0("map_err",LAYOUT_ORACLE.boundaries[0],XF,1,true),
        xh::<Result<(Layout,usize),LayoutError>>("map_err.match",XF,1,true),
        xc0("mapper.call",LAYOUT_ORACLE.boundaries[1],XO|XFU,1,true),xc0("mapper.formal",LAYOUT_ORACLE.boundaries[2],XO|XFU,1,true),
        xb::<Error>("mapper.Overflow",XO|XFU,1,true),xt::<Error>("mapper.return",2,0,XO|XFU,1),
        xb::<XE<(Layout,usize)>>("map_err.Ok",XF,1,true),xt::<(Layout,usize)>("map_err.success.field",1,0,XF,1),
        xb::<XE<(Layout,usize)>>("map_err.Err",XO|XFU,1,true),xt::<Error>("map_err.error.field",1,0,XO|XFU,1),
        xq::<(Layout,usize),Error>("layout.?",XF,1),xb::<Layout>("layout",XF,1,false),xb::<usize>("offset",XF,1,false),
        xb::<&Layout>("pad.loan",XF,1,false),xc::<(&Layout,),Layout>("pad_to_align",XF,1,false),
        xb::<&Layout>("size.loan",XF,1,false),xc::<(&Layout,),usize>("size",XF,1,false),xc::<(),usize>("size_of.payload",XF,1,false),
        xc::<(usize,usize),XE<usize>>("add.offset.payload",XF,1,true),xq::<usize,Error>("add.offset.payload.?",XF,1),
        xc::<(usize,usize),Option<usize>>("checked_sub",XF,1,true),xb::<Error>("eager.Overflow",XF,1,true),
        xc::<(Option<usize>,Error),XE<usize>>("ok_or",XF,1,true),xh::<Option<usize>>("ok_or.match",XF,1,true),
        xb::<XE<usize>>("ok_or.Ok",XF,1,true),xb::<XE<usize>>("ok_or.Err",XO|XFU,1,true),xq::<usize,Error>("sub.?",XF,1),
        xc::<(usize,usize),XE<usize>>("add.padding",XF,1,true),xt::<XE<usize>>("return",2,0,XF,1),
    ],vec![ // 3 add body (caller C appears at each actual call site)
        xc::<(usize,usize),Option<usize>>("checked_add",XF,1,true),xb::<Error>("eager.Overflow",XF,1,true),
        xc::<(Option<usize>,Error),XE<usize>>("ok_or",XF,1,true),xh::<Option<usize>>("ok_or.match",XF,1,true),
        xb::<XE<usize>>("ok_or.Ok",XF,1,true),xb::<XE<usize>>("ok_or.Err",XO|XFU,1,true),
        xt::<usize>("success.forward",1,0,XF,1),xt::<Error>("error.forward",1,0,XO|XFU,1),xt::<XE<usize>>("return",2,0,XF,1),
    ],vec![ // 4 operational context helper
        xc0("entry",BUILDER_ORACLE.boundaries[6],XL,1,true),xb::<&XQ>("controller.loan",XL,1,false),
        xc::<(&XQ,),usize>("payload_bytes",XL,1,false),xc::<(),XE<usize>>("context.floor",XL,1,true),
        xq::<usize,Error>("context.floor.?",XL,1),xt::<usize>("floor.compare",2,1,XL,1),xb::<bool>("floor.less",XL,1,false),
        xh::<bool>("floor.if",XL,1,false),xb::<Error>("Capacity",XC,1,true),xb::<XE<XR>>("Capacity.Err",XC,1,true),
        xt::<Error>("Capacity.field",1,0,XC,1),
        xt::<XE<XR>>("Capacity.return",2,0,XC,1),xb0("factory.item",BUILDER_ORACLE.factory[0],BUILDER_ORACLE.factory[2],XPOST,1,false),
        xc0("factory",BUILDER_ORACLE.boundaries[0],XPOST,1,false),xc0("try_build",BUILDER_ORACLE.boundaries[2],XPOST,1,true),
        xb0("native.mapper.item",NATIVE_ORACLE.item[0],NATIVE_ORACLE.item[2],XN|XS|XA,1,false),
        xc0("native.map_err",NATIVE_ORACLE.boundaries[0],XN|XS|XA,1,true),
        xh::<Result<XOC,NativeError>>("native.map_err.match",XN|XS|XA,1,true),
        xb::<XE<XOC>>("native.map_err.Ok",XS|XA,1,true),xt::<XOC>("native.map_err.success.field",1,0,XS|XA,1),
        xb::<XE<XOC>>("native.map_err.Err",XN,1,true),xt::<Error>("native.map_err.error.field",1,0,XN,1),
        xq::<XOC,Error>("native.?",XN|XS|XA,1),xb::<XOC>("charged",XS|XA,1,false),
        xc::<(XOC,),XR>("Arc.new",XS|XA,1,false),xt::<XR>("Ok.root.field",1,0,XS,1),
        xb::<XE<XR>>("Ok.root",XS,1,true),xt::<XE<XR>>("return",2,0,XS,1),
    ],vec![ // 5 single actual factory definition
        xb::<Option<Ledger>>("capture.operand",XPOST,1,true),
        xb0("closure",BUILDER_ORACLE.builder[0],BUILDER_ORACLE.builder[2],XPOST,1,false),
        xt0("return",BUILDER_ORACLE.boundaries[0][5],2,0,XPOST,1),
    ],vec![ // 6 selected native try_build source, not private reservation internals
        xc::<(),usize>("size_of.owned",XPOST,1,false),xc::<(),usize>("size_of.self",XPOST,1,false),
        xc::<(usize,usize),Option<usize>>("inline.checked_sub",XPOST,1,true),xb::<NativeError>("inline.Resource",XPOST,1,true),
        xc::<(Option<usize>,NativeError),Result<usize,NativeError>>("inline.ok_or",XPOST,1,true),
        xh::<Option<usize>>("inline.match",XPOST,1,true),xb::<Result<usize,NativeError>>("inline.Ok",XPOST,1,true),
        xb::<Result<usize,NativeError>>("inline.Err",XN,1,true),xq::<usize,NativeError>("inline.?",XPOST,1),
        xb::<usize>("inline_bytes",XPOST,1,false),xb::<&XQ>("payload.loan",XPOST,1,false),
        xc::<(&XQ,),usize>("payload_bytes",XPOST,1,false),xc::<(usize,usize),Option<usize>>("payload.checked_add",XPOST,1,true),
        xb::<NativeError>("payload.Resource",XPOST,1,true),xc::<(Option<usize>,NativeError),Result<usize,NativeError>>("payload.ok_or",XPOST,1,true),
        xh::<Option<usize>>("payload.match",XPOST,1,true),xb::<Result<usize,NativeError>>("payload.Ok",XPOST,1,true),
        xb::<Result<usize,NativeError>>("payload.Err",XN,1,true),xq::<usize,NativeError>("payload.?",XPOST,1),
        xb::<usize>("payload_bytes.binding",XPOST,1,false),xb::<&mut XQ>("resize.loan",XPOST,1,false),
        xc::<(&mut XQ,usize),Result<(),NativeError>>("resize",XPOST,1,true),xq::<(),NativeError>("resize.?",XPOST,1),
        xb::<&XQ>("budget.loan",XCU|XS|XA,1,false),xc::<(&'static XQ,),&'static Budget>("budget",XCU|XS|XA,1,false),
        xc0("builder.call",BUILDER_ORACLE.boundaries[4],XCU|XS|XA,1,true),
        xc0("builder.formal",BUILDER_ORACLE.boundaries[5],XCU|XS|XA,1,true),
        xq::<Context,NativeError>("builder.?",XCU|XS|XA,1),xb::<Context>("payload",XS|XA,1,false),
        xt::<Context>("owned.payload.field",1,0,XS|XA,1),xt::<XQ>("owned.charge.field",1,0,XS|XA,1),
        xb::<XOC>("OwnedCharged",XS|XA,1,false),xb::<Result<XOC,NativeError>>("Ok.owned",XS|XA,1,true),
        xt::<XOC>("Ok.owned.field",1,0,XS|XA,1),
        xt::<Result<XOC,NativeError>>("return",2,0,XN|XS|XA,1),
    ],vec![ // 7 public resize definition including its real else arm
        xc::<(),usize>("size_of.self",XN|XNU|XS,1,false),xc::<(usize,usize),Option<usize>>("checked_add",XN|XNU|XS,1,true),
        xb::<NativeError>("Resource",XN|XNU|XS,1,true),xc::<(Option<usize>,NativeError),Result<usize,NativeError>>("ok_or",XN|XNU|XS,1,true),
        xh::<Option<usize>>("ok_or.match",XN|XNU|XS,1,true),xb::<Result<usize,NativeError>>("ok_or.Ok",XN|XNU|XS,1,true),
        xb::<Result<usize,NativeError>>("ok_or.Err",XN,1,true),xq::<usize,NativeError>("bytes.?",XN|XNU|XS,1),
        xb::<usize>("bytes",XN|XNU|XS,1,false),xt::<usize>("compare",2,1,XN|XNU|XS,1),xb::<bool>("greater",XN|XNU|XS,1,false),
        xh::<bool>("if",XN|XNU|XS,1,false),xt::<usize>("growth.subtract",2,1,XN|XNU|XS,1),xb::<usize>("growth.increment",XN|XNU|XS,1,false),
        xb::<&Arc<Budget>>("growth.arc.loan",XN|XNU|XS,1,false),xc::<(&Arc<Budget>,),&Budget>("growth.arc.deref",XN|XNU|XS,1,false),
        xc::<(&Budget,usize),Result<(),NativeError>>("reserve_bytes.import",XN|XNU|XS,1,true),xq::<(),NativeError>("reserve.?",XN|XNU|XS,1),
        xt::<usize>("shrink.subtract",2,1,XS,1),xb::<usize>("shrink.released",XS,1,false),xb::<&Arc<Budget>>("shrink.arc.loan",XS,1,false),
        xc::<(&Arc<Budget>,),&Budget>("shrink.arc.deref",XS,1,false),xc::<(&Budget,usize),()>("release_bytes.import",XS,1,false),
        xt::<usize>("bytes.write",1,1,XS,1),xb::<Result<(),NativeError>>("Ok.unit",XS,1,true),xt::<Result<(),NativeError>>("return",2,0,XN|XS,1),
    ],vec![ // 8 callback has NO Err constructor
        xc::<(),OnceLock<OwnedCharged<Configured>>>("OnceLock.new",XCU|XS|XA,1,false),
        xt::<OnceLock<OwnedCharged<Configured>>>("configured.field",1,0,XCU|XS|XA,1),
        xb0("Mutex.item",MUTEX_ORACLE.item[0],MUTEX_ORACLE.item[2],XCU|XS|XA,1,false),
        xc0("Option.map",MUTEX_ORACLE.boundaries[0],XCU|XS|XA,1,true),xh::<Option<Ledger>>("Option.match",XCU|XS|XA,1,true),
        xb::<Ledger>("Some.ledger",XCU|XS|XA,1,false),xc0("Mutex.call",MUTEX_ORACLE.boundaries[1],XCU|XS|XA,1,false),
        xc0("Mutex.formal",MUTEX_ORACLE.boundaries[2],XCU|XS|XA,1,false),
        xb::<Option<Mutex<Ledger>>>("map.Some",XCU|XS|XA,1,true),xt::<Mutex<Ledger>>("map.Some.field",1,0,XCU|XS|XA,1),
        xb::<Option<Mutex<Ledger>>>("map.None",XCU|XS|XA,1,true),
        xt::<Option<Mutex<Ledger>>>("ledger.field",1,0,XS|XA,1),xb::<Context>("Context",XS|XA,1,false),
        xb::<Result<Context,NativeError>>("Ok.context",XS|XA,1,true),xt::<Context>("Ok.context.field",1,0,XS|XA,1),
        xt::<Result<Context,NativeError>>("return",2,0,XS|XA,1),
    ],vec![ // 9 Error::Native body
        xc0("mapper.call",NATIVE_ORACLE.boundaries[1],XN,1,true),xc0("mapper.formal",NATIVE_ORACLE.boundaries[2],XN,1,true),
        xb::<Error>("Native",XN,1,true),xt::<NativeError>("Native.field",1,0,XN,1),xt::<Error>("return",2,0,XN,1),
    ],vec![ // 10 unselected predicate definition, never a selected envelope call
        xc0("definition.boundary",PREDICATE_ORACLE.boundaries[2],XS,1,false),xb::<u64>("forty",XS,1,false),
        xt::<u64>("compare",2,1,XS,1),xb::<bool>("greater",XS,1,false),xt::<bool>("return",2,0,XS,1),
    ],vec![ // 11 each literal slot: actual type identities checked separately
        xc::<(),usize>("size_of",XF,1,false),xb::<usize>("three",XF,1,false),
        xt::<usize>("multiply.read",2,1,XF,1),xb::<usize>("multiply.result",XF,1,false),
    ],vec![ // 12 native public payload accessor, two distinct call sites
        xc::<(),usize>("size_of.self",XS,1,false),xt::<usize>("subtract.read",2,1,XS,1),
        xb::<usize>("difference",XS,1,false),xt::<usize>("return",2,0,XS,1),
    ],vec![ // 13 native public Budget accessor
        xb::<&Arc<Budget>>("arc.loan",XCU|XS|XA,1,false),
        xc::<(&Arc<Budget>,),&Budget>("arc.deref",XCU|XS|XA,1,false),xt::<&Budget>("return",2,0,XCU|XS|XA,1),
    ]]
}

struct XOCC { instance:evidence::HelperInstance,edge:&'static str,definition:&'static str,repeats:usize,table:usize }
fn occurrence_oracle()->Vec<XOCC> {
    use evidence::HelperInstance as I;
    let f=|instance,edge,definition,repeats,table|XOCC{instance,edge,definition,repeats,table};
    vec![
        f(I::Root,"root.entry","SourceAdmission::root_control_bytes_stage_t",1,0),
        f(I::RootFloor,"root.context.floor","stage_t_seed_context_control_bytes",1,1),
        f(I::RootFloor,"root.floor.literal","context.floor.slot",22,11),
        f(I::RootArc,"root.floor.arc","stage_t_seed_arc_header_bytes::<OC>",1,2),
        f(I::Root,"root.add.query","add",1,3),f(I::Root,"root.add.reserve","add",1,3),
        f(I::RootFloor,"root.floor.add.containers","add",1,3),f(I::RootFloor,"root.floor.add.arc","add",1,3),
        f(I::RootFloor,"root.floor.fold.add","add",22,3),f(I::RootArc,"root.arc.add.offset","add",1,3),f(I::RootArc,"root.arc.add.padding","add",1,3),
        f(I::Context,"context.entry","new_context_stage_t",1,4),
        f(I::ContextFloor,"context.context.floor","stage_t_seed_context_control_bytes",1,1),
        f(I::ContextFloor,"context.floor.literal","context.floor.slot",22,11),
        f(I::ContextArc,"context.floor.arc","stage_t_seed_arc_header_bytes::<OC>",1,2),
        f(I::ContextFloor,"context.floor.add.containers","add",1,3),f(I::ContextFloor,"context.floor.add.arc","add",1,3),
        f(I::ContextFloor,"context.floor.fold.add","add",22,3),f(I::ContextArc,"context.arc.add.offset","add",1,3),f(I::ContextArc,"context.arc.add.padding","add",1,3),
        f(I::Factory,"context.factory","stage_t_context_builder",1,5),
        f(I::NativeBuild,"context.try_build","OwnedExternalCharge::try_build::<Context,F>",1,6),
        f(I::NativeResize,"native.resize","OwnedExternalCharge::resize_payload",1,7),
        f(I::Callback,"native.builder","stage_t_context_builder::opaque_F",1,8),f(I::NativeMap,"context.map_err","Error::Native",1,9),
        f(I::Context,"context.payload_bytes","OwnedExternalCharge::payload_bytes",1,12),
        f(I::NativeBuild,"native.payload_bytes","OwnedExternalCharge::payload_bytes",1,12),
        f(I::NativeBuild,"native.budget","OwnedExternalCharge::budget",1,13),
    ]
}

#[derive(Clone)]
struct Observed { instance:evidence::HelperInstance,edge:&'static str,definition:&'static str,
    role:evidence::HelperRole,repeats:usize,sites:Vec<evidence::HelperSite> }
fn observations()->Vec<Observed> {
    evidence::HELPER_OCCURRENCES.iter().map(|o|Observed{instance:o.instance,edge:o.edge,definition:o.definition,
        role:o.role,repeats:o.repeats,sites:o.sites.to_vec()}).collect()
}
fn row128(r:(u64,u64,u64,usize))->[u128;4] { [r.0 as u128,r.1 as u128,r.2 as u128,r.3 as u128] }
fn site_matches(s:&evidence::HelperSite,x:&X)->bool {
    if (s.id,s.kind,s.paths,s.count,s.cells_used)!=(x.id,x.kind,x.paths,x.n,x.cells.len()) || row128(s.control)!=x.row {return false;}
    for (actual,(a,z,e)) in s.cells.iter().take(s.cells_used).zip(&x.cells) {
        if (actual.layout,actual.retirement,actual.enumeration)!=(*a,*z,*e) {return false;}
    }
    true
}
fn audit(observed:&[Observed])->bool {
    let tables=source_oracles();let occurrences=occurrence_oracle();
    if observed.len()!=occurrences.len(){return false;}
    for (o,x) in observed.iter().zip(&occurrences) {
        if (o.instance,o.edge,o.definition,o.repeats)!=(x.instance,x.edge,x.definition,x.repeats)
            || o.role!=evidence::HelperRole::InitialSponsorRequired || o.sites.len()!=tables[x.table].len(){return false;}
        for (s,expected) in o.sites.iter().zip(&tables[x.table]) {if !site_matches(s,expected){return false;}}
    }
    true
}
fn oracle_total(table:&[X],repeat:usize)->[u128;4] {
    let mut total=[0;4];
    for x in table {
        let mut bytes=0;let mut enums=0;
        for (_,z,e) in &x.cells {bytes=ua(bytes,z[0] as u128);if *e{enums=ua(enums,1);}}
        let z=[x.cells.len() as u128,enums,um(2,bytes),bytes];
        for i in 0..4 {total[i]=ua(total[i],um(ua(x.row[i],z[i]),um(repeat as u128,x.n as u128)));}
    }
    total
}

#[test]
fn stage_t_seed_census_literal_source_rows_and_checked_u128() {
    assert!(audit(&observations()));
    let tables=source_oracles();let occurrences=occurrence_oracle();let mut root=[0;4];let mut context=[0;4];
    // Literal independent entry partition: 11 root-definition occurrences,
    // followed by 17 context-definition occurrences. NOT production dispatch.
    for (i,o) in occurrences.iter().enumerate() {
        let sum=oracle_total(&tables[o.table],o.repeats);let total=if i<11{&mut root}else{&mut context};
        for j in 0..4 {total[j]=ua(total[j],sum[j]);}
    }
    let d=evidence::SEED_HELPER_COMPONENT;
    assert_eq!(row128(d.root_definition),root);assert_eq!(row128(d.context_definition),context);
    assert_eq!(row128(d.unselected_predicate),oracle_total(&tables[10],1));
    assert_eq!(d.occurrences.len(),28);
    assert!(evidence::PREDICATE_DEFINITION.sites.iter().zip(&tables[10]).all(|(s,x)|site_matches(s,x)));
    assert_eq!(evidence::PREDICATE_DEFINITION.sites.len(),5);
    assert_eq!(evidence::PREDICATE_DEFINITION.role,evidence::HelperRole::UnselectedDefinition);
}

#[test]
fn stage_t_seed_census_rejects_missing_duplicate_payer_refusal_and_retirement() {
    let good=observations();assert!(audit(&good));
    let mut missing=good.clone();missing.remove(1);assert!(!audit(&missing));
    let mut duplicate=good.clone();duplicate.insert(2,duplicate[1].clone());assert!(!audit(&duplicate));
    let mut wrong_payer=good.clone();wrong_payer[1].role=evidence::HelperRole::UnselectedDefinition;assert!(!audit(&wrong_payer));
    let mut wrong_instance=good.clone();wrong_instance[12].instance=evidence::HelperInstance::RootFloor;assert!(!audit(&wrong_instance));
    let mut no_refusal=good.clone();no_refusal[11].sites.retain(|s|s.id!="Capacity.Err");assert!(!audit(&no_refusal));
    let mut no_native_refusal=good.clone();no_native_refusal[21].sites.retain(|s|s.id!="resize.?");assert!(!audit(&no_native_refusal));
    let mut wrong_z=good.clone();wrong_z[21].sites[0].cells[0].retirement=[0,1];assert!(!audit(&wrong_z));
    let mut wrong_count=good.clone();wrong_count[1].sites[18].count=21;assert!(!audit(&wrong_count));
    let mut wrong_path=good.clone();wrong_path[21].sites[0].paths=XS;assert!(!audit(&wrong_path));
}

fn endpoint_oracle()->Vec<evidence::OwnerEndpoint> {
    use evidence::EndpointAction as E;
    let e=|id,owner,paths,order,action,layout,retirement,enumeration,import|evidence::OwnerEndpoint{
        id,owner,paths,order,action,layout,retirement,enumeration,import};
    vec![
        e("helper.ledger.early","helper.ledger.copy.cell",XO|XC|XFU,0,E::RetireCell,layout::<Option<Ledger>>(),layout::<&mut Option<Ledger>>(),true,None),
        e("helper.controller.early","controller",XO|XC|XFU,1,E::ImportDeepDrop,layout::<XQ>(),layout::<&mut XQ>(),false,Some("NATIVE_CHARGE_DROP")),
        e("factory.capture.once","factory.F",XPOST,0,E::Transfer,BUILDER_ORACLE.builder[0],BUILDER_ORACLE.builder[2],false,None),
        e("native.builder.before.self","native.F",XN|XNU,0,E::RetireCell,BUILDER_ORACLE.builder[0],BUILDER_ORACLE.builder[2],false,None),
        e("native.capture.before.self","native.F.capture",XN|XNU,1,E::RetireCell,layout::<Option<Ledger>>(),layout::<&mut Option<Ledger>>(),true,None),
        e("native.self.after.builder","controller",XN|XNU,2,E::ImportDeepDrop,layout::<XQ>(),layout::<&mut XQ>(),false,Some("NATIVE_CHARGE_DROP")),
        e("callback.capture.consume","native.F.capture",XCU|XS|XA,0,E::Transfer,layout::<Option<Ledger>>(),layout::<&mut Option<Ledger>>(),true,None),
        e("callback.configured.partial","callback.configured.field",XCU,1,E::ImportDeepDrop,
            layout::<OnceLock<OwnedCharged<Configured>>>(),layout::<&mut OnceLock<OwnedCharged<Configured>>>(),false,Some("EMPTY_ONCELOCK_RETIREMENT")),
        e("callback.ledger.partial","callback.ledger.field",XCU,0,E::ImportDeepDrop,
            layout::<Option<Mutex<Ledger>>>(),layout::<&mut Option<Mutex<Ledger>>>(),true,Some("MUTEX_OPTION_RETIREMENT")),
        e("callback.self.unwind","controller",XCU,2,E::ImportDeepDrop,layout::<XQ>(),layout::<&mut XQ>(),false,Some("NATIVE_CHARGE_DROP")),
        e("context.to.charged","Context",XS|XA,0,E::Transfer,layout::<Context>(),layout::<&mut Context>(),false,None),
        e("charge.to.charged","controller",XS|XA,1,E::Transfer,layout::<XQ>(),layout::<&mut XQ>(),false,None),
        e("charged.to.arc","OwnedCharged.Context",XS|XA,0,E::Transfer,layout::<XOC>(),layout::<&mut XOC>(),false,None),
        e("root.escape","Arc.root",XS,0,E::EscapedOwner,layout::<XR>(),layout::<&mut XR>(),false,Some("FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP")),
        e("helper.ledger.success","helper.ledger.copy.cell",XN|XNU|XCU|XS,3,E::RetireCell,
            layout::<Option<Ledger>>(),layout::<&mut Option<Ledger>>(),true,None),
    ]
}
fn endpoints_match(actual:&[evidence::OwnerEndpoint])->bool { actual==endpoint_oracle().as_slice() }

#[test]
fn stage_t_seed_census_literal_endpoints_capture_order_and_single_escape() {
    use evidence::EndpointAction as E;
    let expected=endpoint_oracle();assert!(endpoints_match(evidence::OWNER_ENDPOINTS));
    let mut total=[0;4];
    for e in &expected {
        // Independent reference-frontier formula. Transfers are ALREADY source
        // traffic. Escaping root is NOT a second final destructor invocation.
        if matches!(e.action,E::RetireCell|E::ImportDeepDrop) {
            let z=e.retirement[0] as u128;
            for (i,n) in [1,if e.enumeration{1}else{0},um(2,z),z].into_iter().enumerate(){total[i]=ua(total[i],n);}
        }
    }
    assert_eq!(row128(evidence::SEED_HELPER_COMPONENT.endpoint_frontiers),total);
    assert_eq!(expected.len(),15);
    assert_eq!(expected.iter().filter(|e|e.owner=="native.F.capture"&&e.action==E::Transfer).count(),1);
    assert_eq!(expected.iter().filter(|e|e.owner=="Arc.root"&&e.action==E::EscapedOwner).count(),1);
    assert_eq!(expected.iter().filter(|e|e.owner=="Arc.root"&&e.action==E::ImportDeepDrop).count(),0);
    let mut missing=expected.clone();missing.remove(3);assert!(!endpoints_match(&missing));
    let mut duplicate=expected.clone();duplicate.push(duplicate[13]);assert!(!endpoints_match(&duplicate));
    let mut wrong_order=expected.clone();wrong_order[3].order=3;assert!(!endpoints_match(&wrong_order));
    let mut no_refusal=expected.clone();no_refusal[5].paths=XS;assert!(!endpoints_match(&no_refusal));
    let mut double_drop=expected.clone();double_drop[13].action=E::ImportDeepDrop;assert!(!endpoints_match(&double_drop));
    let mut wrong_ref=expected;wrong_ref[4].retirement=layout::<&Option<Ledger>>();
    // Shared/mutable references happen to have equal layouts. Shape alone
    // cannot distinguish them: the independent ABI tuple/source pins above do.
    wrong_ref[4].retirement=[0,1];assert!(!endpoints_match(&wrong_ref));
}

#[test]
fn stage_t_seed_census_literal_22_operand_identities_and_containers() {
    // Literal actual types, not the production operand table as an oracle.
    let expected=[
        ("Context",layout::<Context>()),("Configured.cell",layout::<OnceLock<OwnedCharged<Configured>>>()),
        ("OwnedCharged.Context",layout::<XOC>()),("Arc.root",layout::<XR>()),("SourceAdmission",layout::<SourceAdmission>()),
        ("ReserveBootstrapPhase",layout::<ReserveBootstrapPhase>()),("PrivatePreparedConfiguration",layout::<PrivatePreparedConfiguration>()),
        ("Result.SourceAdmission",layout::<XE<SourceAdmission>>()),("Result.ReserveBootstrapPhase",layout::<XE<ReserveBootstrapPhase>>()),
        ("Result.PrivatePreparedConfiguration",layout::<XE<PrivatePreparedConfiguration>>()),
        ("Configured.set.result",layout::<Result<OwnedCharged<Configured>,OwnedCharged<Configured>>>()),
        ("json.Limits",layout::<json::Limits>()),("json.ValueQuote.result",layout::<Result<json::ValueQuote,json::Error>>()),
        ("json.ValueQuote",layout::<json::ValueQuote>()),("json.ImportedValue.result",layout::<Result<OwnedCharged<ImportedValue>,json::Error>>()),
        ("OwnedCharged.raw",layout::<OwnedCharged<Vec<u8>>>()),("native.Context.result",layout::<Result<XOC,NativeError>>()),
        ("root.result",layout::<XE<XR>>()),("Option.Ledger",layout::<Option<Ledger>>()),("Mutex.Ledger",layout::<Mutex<Ledger>>()),
        ("u64.conversion.result",layout::<Result<u64,std::num::TryFromIntError>>()),("JsonPayment",layout::<JsonPayment>()),
    ];
    assert_eq!(evidence::FLOOR_OPERANDS.len(),22);
    assert_eq!(evidence::SEED_HELPER_COMPONENT.floor_operands,&evidence::FLOOR_OPERANDS);
    for (actual,(name,ty)) in evidence::FLOOR_OPERANDS.iter().zip(expected) {assert_eq!((actual.name,actual.ty),(name,ty));}
    let occurrence_expected=occurrence_oracle();
    assert_eq!(occurrence_expected.iter().filter(|o|o.table==1).count(),2);
    assert_eq!(occurrence_expected.iter().filter(|o|o.table==11).map(|o|o.repeats).sum::<usize>(),44);
    assert_eq!(occurrence_expected.iter().filter(|o|o.edge.ends_with("fold.add")).map(|o|o.repeats).sum::<usize>(),44);
    assert_eq!(layout::<[usize;22]>(),[size_of::<[usize;22]>(),align_of::<[usize;22]>()]);
    assert_eq!(layout::<IntoIter<usize,22>>(),[size_of::<IntoIter<usize,22>>(),align_of::<IntoIter<usize,22>>()]);
}

#[test]
fn stage_t_seed_census_partial_component_imports_and_native_opacity() {
    use evidence::ImportStatus::{QualifiedInherited as Q,Unresolved as U};
    let d=evidence::SEED_HELPER_COMPONENT;
    let expected=[("ADMISSION_ENVELOPE",false,U),("NATIVE_RESERVATION",false,Q),
        ("NATIVE_CHARGE_DROP",true,Q),("EMPTY_ONCELOCK_RETIREMENT",true,Q),("MUTEX_OPTION_RETIREMENT",true,Q),
        ("FINAL_ESCAPED_ROOT_CONTEXT_CLEANUP",true,U),("STD_LOGICAL_BOUNDARIES",false,Q),("FIRST_SPONSOR_BACKING_FIT",false,U)];
    assert_eq!(d.imports.len(),8);
    for (actual,(id,deep,status)) in d.imports.iter().zip(expected) {
        assert_eq!((actual.id,actual.deep_owner,actual.status,actual.occurrences),(id,deep,status,1));
        assert!(!actual.contract.is_empty());
    }
    assert_eq!(d.unresolved_prerequisites,3);assert!(!d.admission_envelope_resolved);assert!(!d.whole_seed_closed);
    assert!(d.local_totals_exclude_import_bodies);
    assert!(d.scope.starts_with("PARTIAL_COMPONENT:"));assert_eq!(d.endpoints,evidence::OWNER_ENDPOINTS);
    assert_eq!(d.unselected_predicate_callable,PREDICATE_ORACLE.item);
    assert!(d.imports[0].contract.starts_with("UNRESOLVED: aggregate prior payment/final custody"));
    assert!(d.imports[0].contract.contains("real new_stage_t and dormant prepare_stage_t"));
    assert!(d.imports[1].contract.contains("one terminal proposal logical slice, no atomic retry/CPU bound"));
    assert!(d.imports[1].contract.contains("opaque reservation F NOT recursively specialized"));
    assert!(d.imports[5].contract.contains("final cleanup imported ONCE"));
    assert!(d.imports[7].contract.starts_with("OPEN:"));
    assert_eq!(d.native_reservation_abi,
        pllm_garble::shared_allocation::OwnedBudgetResources::RESERVATION_CALLABLE_LAYOUTS);
    // Native closure F remains its actual exported opaque layout. Only known
    // source operands are independently typed here; F != capture-size is NOT
    // inferred. Normal dependency's Budget, never copied cfg(test) Budget.
    let p=d.native_reservation_abi.proposal;
    assert_eq!([p.arguments.size,p.arguments.alignment],layout::<(usize,)>());
    assert_eq!([p.output.size,p.output.alignment],layout::<Option<usize>>());
    assert_eq!([p.nominal_captures.size,p.nominal_captures.alignment],layout::<(usize,usize)>());
    assert_eq!([p.factory.arguments.size,p.factory.arguments.alignment],layout::<(usize,usize)>());
    assert_eq!([p.receiver.size,p.receiver.alignment],layout::<(&AtomicUsize,std::sync::atomic::Ordering,std::sync::atomic::Ordering)>());
    let compiler=tokens(include_str!("../../original_source.rs")).join(" ");
    assert!(compiler.contains(&tokens(
        "fn add(a: usize, b: usize) -> Result<usize, Error> { a.checked_add(b).ok_or(Error::Overflow) }").join(" ")));
    let native=tokens(include_str!("../../../../pllm-garble/src/shared_allocation.rs")).join(" ");
    for pin in [
        "proposal: reservation_proposal_layouts(&reserve_update)",
        "failure_mapper: reservation_mapper_layouts::<Result<usize, usize>, usize, Error, Result<usize, Error>, _,>(&resource_error::<usize>)",
        "pub fn payload_bytes(&self) -> usize { self.bytes - size_of::<Self>() }",
        "pub fn budget(&self) -> &Budget { &self.budget }",
        r#"pub fn resize_payload(&mut self, payload_bytes: usize) -> Result<(), Error> {
            let bytes = payload_bytes.checked_add(size_of::<Self>()).ok_or(Error::Resource)?;
            if bytes > self.bytes { self.budget.reserve_bytes(bytes - self.bytes)?; }
            else { self.budget.release_bytes(self.bytes - bytes); }
            self.bytes = bytes; Ok(())
        }"#,
    ] {assert!(native.contains(&tokens(pin).join(" ")),"missing native source identity: {pin}");}
}
