//! Real dormant-compact attempt seams. Synthetic contracts are arithmetic-only;
//! none of these tests establishes predecessor funding, native closure or fit.
use super::*;
use crate::replicated_decoder::source as compact;
use std::cell::RefCell;

#[test]
fn seal_resize_probe_first_root_binding_and_explicit_root_ignore_foreign_headers() {
    let owner = compact::bounded_test_collector();
    let foreign = compact::bounded_test_collector();
    let root = owner.header.root.budget() as *const _ as usize;
    for first in [false, true] {
        let scope = if first { seal_resize_probe::arm_first() } else { seal_resize_probe::arm(root) };
        if !first {
            seal_resize_probe::record(&foreign.header, seal_resize_probe::Point::Callback, 0, 0, None);
            assert_eq!(scope.trace().len, 0);
        }
        seal_resize_probe::record(&owner.header, seal_resize_probe::Point::BeforeDebit, 0, 0, None);
        seal_resize_probe::record(&foreign.header, seal_resize_probe::Point::Callback, 0, 0, None);
        seal_resize_probe::record(&owner.header, seal_resize_probe::Point::AfterPeak, 0, 0, None);
        let trace = scope.trace();
        assert!(!trace.overflow);
        assert_eq!(trace.len, 2);
        assert!(trace.events[2..].iter().all(Option::is_none));
        for event in trace.events[..2].iter().flatten() {
            assert!(event.root == root, "probe accepted foreign budget root");
            assert!(event.same_root);
        }
        assert_eq!(trace.events[0].unwrap().point, seal_resize_probe::Point::BeforeDebit);
        assert_eq!(trace.events[1].unwrap().point, seal_resize_probe::Point::AfterPeak);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Point { CaptureDebit, Capture, QueryRecipe, Query, Admission, Apply }
#[derive(Clone, Copy, Debug)]
struct Observation {
    point: Point,
    root: usize,
    controller: usize,
    manifest: usize,
    collection: usize,
    work: u64,
    ledger: (u64,u64,bool),
}
const EMPTY: Observation = Observation { point: Point::Capture, root: 0,
    controller: 0, manifest: 0, collection: 0, work: 0, ledger:(0,0,false) };
struct Observations { entries: [Observation; 8], len: usize }
impl Observations {
    const fn new() -> Self { Self { entries: [EMPTY; 8], len: 0 } }
    fn clear(&mut self) { self.len = 0; }
    fn push(&mut self, value: Observation) {
        assert!(self.len < self.entries.len(), "query diagnostic trace overflow");
        self.entries[self.len] = value;
        self.len += 1;
    }
}
impl std::ops::Deref for Observations {
    type Target = [Observation];
    fn deref(&self) -> &[Observation] { &self.entries[..self.len] }
}
thread_local! {
    static OBSERVATIONS: RefCell<Observations> = const { RefCell::new(Observations::new()) };
    static PANIC_AT: std::cell::Cell<Option<Point>> = const { std::cell::Cell::new(None) };
}

pub(super) fn observe(owner: &SourceCollector<compact::BoundedCollection>, point: Point, work: u64) {
    OBSERVATIONS.with(|rows| rows.borrow_mut().push(Observation {
        point, root: owner.header.root.budget() as *const _ as usize,
        controller: owner.header.controller.payload_bytes(),
        manifest: owner.header.manifest_charge.payload_bytes(),
        collection: owner.header.collection_charge.payload_bytes(), work,
        ledger:owner.header.original.append_ledger_for_test().unwrap(),
    }));
    PANIC_AT.with(|fault| {
        if fault.get() == Some(point) { fault.set(None); panic!("bounded query diagnostic unwind"); }
    });
}
pub(super) fn observe_admission(owner: &SourceCollector<compact::BoundedCollection>, admission: compact::AppendAdmission) {
    assert!(owner.header.manifest_charge.payload_bytes() >= admission.manifest_peak);
    assert!(owner.header.collection_charge.payload_bytes() >= admission.collection_peak);
    observe(owner, Point::Admission, admission.apply_work);
}

fn reset() {
    OBSERVATIONS.with(|rows| rows.borrow_mut().clear());
    PANIC_AT.with(|fault| fault.set(None));
}
fn expanded_phase_statements(body:&str)->String {
    let mut body=body.to_owned();
    for (actual,expanded) in [
        ("compact_capture_statement!(dimensions,capture,state,&attempt.owner.header.manifest);",
         "let dimensions = capture(state, &attempt.owner.header.manifest)?;"),
        ("compact_query_statement!(admission,query,attempt,dimensions);",
         "let admission = query(attempt.owner.payload.as_ref().ok_or(Error::Retired)?, &attempt.owner.header.manifest, dimensions)?;"),
        ("compact_apply_statement!(result,apply,attempt);",
         "let result = apply(attempt.owner.payload.as_mut().ok_or(Error::Retired)?, SourceRecords { tensors: &mut attempt.owner.header.manifest.tensors, norms: &mut attempt.owner.header.manifest.norms, }, &attempt.owner.header.original);"),
    ] {
        assert_eq!(body.matches(actual).count(),1,"whole invocation must remain pinned");
        body=body.replace(actual,expanded);
    }
    body
}

#[test]
fn seeded_raw_cua_templates_and_both_invocations_preserve_exact_statements() {
    let source=include_str!("source_entry_ingress.rs");
    let compact=source.chars().filter(|c|!c.is_whitespace()).collect::<String>();
    for definition in [
        r#"macro_rules! compact_capture_statement {
            ($dimensions:ident,$capture:ident,$state:expr,$manifest:expr) => {
                let $dimensions = $capture($state,$manifest)?;
            };
        }"#,
        r#"macro_rules! compact_query_statement {
            ($admission:ident,$query:ident,$attempt:ident,$dimensions:ident) => {
                let $admission = $query($attempt.owner.payload.as_ref().ok_or(Error::Retired)?,
                    &$attempt.owner.header.manifest,$dimensions)?;
            };
        }"#,
        r#"macro_rules! compact_apply_statement {
            ($result:ident,$apply:ident,$attempt:ident) => {
                let $result = $apply($attempt.owner.payload.as_mut().ok_or(Error::Retired)?,
                    SourceRecords { tensors:&mut $attempt.owner.header.manifest.tensors,
                        norms:&mut $attempt.owner.header.manifest.norms, },&$attempt.owner.header.original);
            };
        }"#,
    ] {
        let expected=definition.chars().filter(|c|!c.is_whitespace()).collect::<String>();
        assert_eq!(compact.matches(&expected).count(),1);
        assert!(!compact.replace(&expected,"").contains(&expected));
    }
    for invocation in ["compact_capture_statement!(dimensions,capture,state,&attempt.owner.header.manifest);",
        "compact_query_statement!(admission,query,attempt,dimensions);","compact_apply_statement!(result,apply,attempt);"] {
        assert_eq!(source.matches(invocation).count(),2);
    }
}

#[test]
fn seeded_header_exact_default_selector_and_before_owner_transfer_oracle() {
    let source=include_str!("source_entry_ingress.rs");
    let compact=source.chars().filter(|c|!c.is_whitespace()).collect::<String>();
    assert_eq!(compact.matches("macro_rules!header_capacity_error{()=>{Error::Bounds};($error:expr)=>{$error};}").count(),1);
    let template=source.split("macro_rules! header_payload_function").nth(1).unwrap()
        .split("#[path = \"source_geometry.rs\"]").next().unwrap();
    assert_eq!(template.matches("$(bounds($bound_error:expr);)?").count(),1);
    assert_eq!(template.matches("return Err(header_capacity_error!($($bound_error)?))").count(),1);
    let sibling=source.split("fn append_header(").nth(1).unwrap()
        .split("impl SourceHeaderEntry {").next().unwrap();
    assert_eq!(sibling.matches("bounds(Error::Bounds.into());").count(),1);
    assert_eq!(sibling.matches("::create_candidate(&original,&controller,&root)").count(),1);
    let mut cursor=0;
    for needle in ["AppendFacet", "F::PathFactoryPartialDrop", "F::LastHandle", "::create_candidate("] {
        // The import names AppendFacet before each specific directory facet.
        cursor+=sibling[cursor..].find(needle).unwrap()+needle.len();
    }
    let final_impl=source.rsplit("impl SourceHeaderEntry {").next().unwrap();
    assert_eq!(final_impl.matches("header_payload_function! {").count(),2);
    let geometry=include_str!("source_geometry.rs");
    let driver=geometry.split_once("define_stage_prepare!(drive_append,").expect("append driver splice").1
        .split_once("define_stage_prepare!(prepare_stage_s,").expect("end of append driver splice").0;
    let ordered_once=|scope:&str,body:&str,steps:&[&str]| {
        let mut cursor=0;
        for &step in steps {
            assert_eq!(body.matches(step).count(),1,"{scope}: expected exactly one `{step}`");
            let offset=body.find(step).expect("unique step checked above");
            assert!(offset>=cursor,"{scope}: `{step}` is out of order");
            cursor=offset+step.len();
        }
    };
    let driver_tokens=driver.chars().filter(|c|!c.is_whitespace()).collect::<String>();
    ordered_once("append driver",&driver_tokens,&[
        "letretain=append_external(AppendGate::ExperimentRetain,AppendImport::ResidentCapacity,AppendFacet::ImportedJsonOwnerRetirement);",
        "retain.map_err(crate::replicated_decoder::source::append_boundary_error)?;",
        "owner.experiment=Some(experiment);",
        "original_source::consume_stage_s::<MAX_PROGRAM_BYTES>",
        "admission.check_append_install(owner.source.as_ref().ok_or(Error::Binding)?).map_err(append_binding)?;",
        "qualify_append_header().map_err(crate::replicated_decoder::source::append_boundary_error)?;",
        "letroot=append_clone_for_header(budget)?;",
        "letoriginal=owner.source.take().ok_or(Error::Binding)?.into_transport();",
        "letexperiment=owner.experiment.take().ok_or(Error::Binding)?;",
        "letcontroller=owner.controller.take().ok_or(Error::Binding)?;",
        "owner.header=Some(append_header(",
        "letheader=owner.header.take().ok_or(Error::Binding)?;",
        "owner.collecting=Some(crate::replicated_decoder::source::build_collecting(header)",
        "frames.iter()",
    ]);
    assert_eq!(driver_tokens.matches(".take(").count(),4,"append driver: all takes must be pinned");
    assert!(!driver_tokens.contains(".try_clone("),"append driver: clone must use checked helper");
    let clone_helper=compact.split_once("fnappend_clone_for_header(").expect("header clone helper").1
        .split_once("fnappend_manifest_zero(").expect("end of header clone helper").0;
    ordered_once("header clone helper",clone_helper,&[
        "append_room(root,APPEND_HEADER_ACQUISITION)?;",
        "root.try_clone().map_err(append_acquisition_bounds)",
    ]);
    assert_eq!(clone_helper.matches(".try_clone(").count(),1,"header clone helper: all clones must be pinned");
    for slot in ["collecting","header","experiment","controller"] {
        assert_eq!(driver.matches(&format!("owner.{slot}.is_some()")).count(),1);
    }
    let emitter=geometry.split("macro_rules! define_stage_prepare").nth(1).unwrap()
        .split("pub(super) struct AppendResident").next().unwrap();
    for slot in ["admission","source","cover","root_charge","attempt_charge","terminal"] {
        assert_eq!(emitter.matches(&format!(".$path)*.{slot}.is_some()")).count(),1);
    }
}

// These begin with externally sponsored ordinary collectors. They test suffix
// mechanics ONLY: no test supplies an external facet, seeded grant or rooted
// success, and the real query refusal remains installed.
#[test]
fn seeded_suffix_capture_query_debits_precede_exact_external_refusal() {
    reset();
    let mut owner=compact::bounded_test_collector();
    let (key,bytes)=compact::bounded_test_frame(owner.payload().unwrap());
    let (capture,query,apply)=compact::seeded_callbacks(&key,0,&bytes);
    let c=compact::seeded_capture_envelope(&capture,&query,&apply).unwrap();
    let dimensions=capture(owner.payload().unwrap(),owner.manifest()).unwrap();
    let q=compact::seeded_query_envelope(&query,&apply,dimensions).unwrap();
    drop((query,apply));
    let before=owner.header.original.append_ledger_for_test().unwrap();
    let retained=owner.header.controller.payload_bytes();
    let manifest=owner.header.manifest_charge.payload_bytes();
    let collection=owner.header.collection_charge.payload_bytes();
    let error=owner.phase_seeded_append(&key,0,&bytes).unwrap_err();
    assert!(matches!(&error,compact::AppendFailure::Refused {
        gate:compact::AppendGate::QueryLookup,
        import:compact::AppendImport::RegistryLookupInsertClear,
        facet:compact::AppendFacet::RegistryComparisonClear,
    }));
    assert_eq!(compact::append_boundary_error(error),Error::Bounds);
    assert!(owner.header.failed && owner.payload.is_none());
    assert!(owner.manifest().tensors.is_empty() && owner.manifest().norms.is_empty());
    OBSERVATIONS.with(|rows| {
        let rows=rows.borrow();
        let [debit,capture,query]=&**rows else { panic!("expected only capture debit, C and U"); };
        assert_eq!((debit.point,capture.point,query.point),(Point::CaptureDebit,Point::Capture,Point::Query));
        assert_eq!((debit.work,query.work),(c.work,q.work));
        assert_eq!(debit.ledger,(before.0+debit.work,before.1,false));
        assert_eq!(capture.ledger,debit.ledger);
        assert_eq!(query.ledger,(before.0+debit.work+query.work,before.1,false));
        assert!(debit.controller>retained && query.controller>=debit.controller);
        assert_eq!(capture.controller,debit.controller);
        for row in rows.iter() {
            assert_eq!(row.root,owner.header.original.budget() as *const _ as usize);
            assert_eq!((row.manifest,row.collection),(manifest,collection));
        }
        assert_eq!(owner.header.original.append_ledger_for_test().unwrap(),query.ledger);
    });
    // No A, no successor debit/refund/retry after this refusal.
    assert!(matches!(owner.phase_seeded_append(&key,0,&bytes),
        Err(compact::AppendFailure::Native(Error::Retired))));
}

#[test]
fn seeded_suffix_malformed_capture_refuses_after_only_capture_fee() {
    reset();
    let mut owner=compact::bounded_test_collector();
    let (key,_)=compact::bounded_test_frame(owner.payload().unwrap());
    let before=owner.header.original.append_ledger_for_test().unwrap();
    assert!(matches!(owner.phase_seeded_append(&key,0,&[]),
        Err(compact::AppendFailure::Native(Error::Binding))));
    OBSERVATIONS.with(|rows| {
        let rows=rows.borrow();
        let [debit,capture]=&**rows else { panic!("expected only capture debit and C"); };
        assert_eq!((debit.point,capture.point),(Point::CaptureDebit,Point::Capture));
        assert_eq!(debit.ledger.0,before.0+debit.work);
        assert_eq!(capture.ledger,debit.ledger);
    });
    assert!(owner.header.failed && owner.payload.is_none());
}

#[test]
fn seeded_suffix_aligned_wrong_offset_with_valid_key_refuses_before_registry() {
    reset();
    let mut owner=compact::bounded_test_collector();
    let (key,bytes)=compact::bounded_test_frame(owner.payload().unwrap());
    let (capture,query,apply)=compact::seeded_callbacks(&key,1,&bytes);
    let c=compact::seeded_capture_envelope(&capture,&query,&apply).unwrap();
    let dimensions=capture(owner.payload().unwrap(),owner.manifest()).unwrap();
    let q=compact::seeded_query_envelope(&query,&apply,dimensions).unwrap();
    drop((query,apply));
    let before=owner.header.original.append_ledger_for_test().unwrap();
    let error=owner.phase_seeded_append(&key,1,&bytes).unwrap_err();
    assert!(matches!(&error,compact::AppendFailure::Native(Error::Binding)));
    assert_eq!(compact::append_boundary_error(error),Error::Binding);
    assert_eq!(owner.header.original.append_ledger_for_test().unwrap(),(before.0+c.work+q.work,before.1,false));
    assert!(owner.header.failed && owner.payload.is_none());
    OBSERVATIONS.with(|rows| {
        let rows=rows.borrow();
        let [debit,capture,query]=&**rows else { panic!("expected only capture debit, C and U"); };
        assert_eq!((debit.point,capture.point,query.point),(Point::CaptureDebit,Point::Capture,Point::Query));
        assert_eq!((debit.work,query.work),(c.work,q.work));
    });
}

#[test]
fn seeded_suffix_capture_and_query_one_work_short_burn_same_original_before_call() {
    for short_query in [false,true] {
        reset();
        let mut owner=compact::bounded_test_collector();
        let (key,bytes)=compact::bounded_test_frame(owner.payload().unwrap());
        // Test-only observation of real factory types/immutable dimensions.
        // Does not install a permit or mutate/replace any ledger.
        let (capture,query,apply)=compact::seeded_callbacks(&key,0,&bytes);
        let c=compact::seeded_capture_envelope(&capture,&query,&apply).unwrap();
        let dimensions=capture(owner.payload().unwrap(),owner.manifest()).unwrap();
        let q=compact::seeded_query_envelope(&query,&apply,dimensions).unwrap();
        drop((query,apply));
        let remaining=if short_query {c.work+q.work-1} else {c.work-1};
        let initial=owner.header.original.append_ledger_for_test().unwrap();
        let spend=initial.1.checked_sub(initial.0).unwrap().checked_sub(remaining).unwrap();
        owner.header.original.prepay_compiler_metadata(&owner.header.controller,spend).unwrap();
        let before=owner.header.original.append_ledger_for_test().unwrap();
        assert_eq!(before.1-before.0,remaining);
        assert!(matches!(owner.phase_seeded_append(&key,0,&bytes),
            Err(compact::AppendFailure::Native(Error::Bounds))));
        let after=owner.header.original.append_ledger_for_test().unwrap();
        assert!(after.2 && after.1==before.1);
        assert_eq!(after.0,before.0+if short_query {c.work} else {0});
        assert!(owner.header.failed && owner.payload.is_none());
        OBSERVATIONS.with(|rows| {
            let rows=rows.borrow();
            if short_query {
                let [debit,capture]=&**rows else { panic!("expected only capture debit and C"); };
                assert_eq!((debit.point,capture.point),(Point::CaptureDebit,Point::Capture));
                assert_eq!(debit.ledger.0,before.0+c.work);
                assert_eq!(capture.ledger,debit.ledger);
            } else { assert!(rows.is_empty()); }
        });
    }
}

#[test]
fn seeded_suffix_attempt_unwind_retains_real_header_and_cover() {
    for point in [Point::Capture,Point::Query] {
        reset();
        let mut owner=compact::bounded_test_collector();
        let (key,bytes)=compact::bounded_test_frame(owner.payload().unwrap());
        let retained=owner.header.controller.payload_bytes();
        let root=owner.header.original.budget() as *const _;
        PANIC_AT.with(|p|p.set(Some(point)));
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
            owner.phase_seeded_append(&key,0,&bytes)));
        assert!(result.is_err());
        assert!(owner.header.failed && owner.payload.is_none());
        assert_eq!(owner.header.original.budget() as *const _,root);
        assert!(owner.header.controller.payload_bytes()>retained);
        assert!(owner.manifest().tensors.is_empty() && owner.manifest().norms.is_empty());
        drop(result); // panic payload retires under retained original header
    }
}

#[test]
fn seeded_suffix_foreign_controller_refuses_before_capture_debit() {
    reset();
    let mut owner=compact::bounded_test_collector();
    let foreign=compact::bounded_test_collector();
    let (key,bytes)=compact::bounded_test_frame(owner.payload().unwrap());
    owner.header.controller=foreign.header.root.charge_external(1024).unwrap();
    let before=owner.header.original.append_ledger_for_test().unwrap();
    let foreign_before=foreign.header.original.append_ledger_for_test().unwrap();
    let retained=owner.header.controller.payload_bytes();
    let payload_charges=(owner.header.manifest_charge.payload_bytes(),owner.header.collection_charge.payload_bytes());
    assert!(matches!(owner.phase_seeded_append(&key,0,&bytes),
        Err(compact::AppendFailure::Native(Error::Binding))));
    assert!(owner.header.failed && owner.payload.is_none());
    assert_eq!(owner.header.original.append_ledger_for_test().unwrap(),before);
    assert_eq!(foreign.header.original.append_ledger_for_test().unwrap(),foreign_before);
    assert_eq!(owner.header.controller.payload_bytes(),retained);
    assert_eq!((owner.header.manifest_charge.payload_bytes(),owner.header.collection_charge.payload_bytes()),payload_charges);
    OBSERVATIONS.with(|rows|assert!(rows.borrow().is_empty()));
}

#[test]
fn seeded_suffix_foreign_collection_pays_capture_on_original_but_never_enters_cua() {
    reset();
    let mut owner=compact::bounded_test_collector();
    let foreign=compact::bounded_test_collector();
    let (key,bytes)=compact::bounded_test_frame(owner.payload().unwrap());
    let foreign_root=foreign.header.root.try_clone().unwrap();
    assert!(!std::ptr::eq(foreign_root.budget(),owner.header.original.budget()));
    compact::bounded_test_replace_root(owner.payload.as_mut().unwrap(),foreign_root);
    let (capture,query,apply)=compact::seeded_callbacks(&key,0,&bytes);
    let c=compact::seeded_capture_envelope(&capture,&query,&apply).unwrap();
    drop((capture,query,apply));
    let before=owner.header.original.append_ledger_for_test().unwrap();
    let foreign_before=foreign.header.original.append_ledger_for_test().unwrap();
    let target=owner.header.controller.payload_bytes()+c.inline_bytes
        +bounded_phase_inline_bytes().unwrap()+seeded_phase_inline_bytes().unwrap();
    let payload_charges=(owner.header.manifest_charge.payload_bytes(),owner.header.collection_charge.payload_bytes());
    assert!(matches!(owner.phase_seeded_append(&key,0,&bytes),
        Err(compact::AppendFailure::Native(Error::Binding))));
    assert!(owner.header.failed && owner.payload.is_none());
    let expected_ledger=(before.0+c.work,before.1,false);
    assert_eq!(owner.header.original.append_ledger_for_test().unwrap(),expected_ledger);
    assert_eq!(foreign.header.original.append_ledger_for_test().unwrap(),foreign_before);
    assert_eq!(owner.header.controller.payload_bytes(),target);
    assert_eq!((owner.header.manifest_charge.payload_bytes(),owner.header.collection_charge.payload_bytes()),payload_charges);
    OBSERVATIONS.with(|rows| {
        let rows=rows.borrow();
        let [debit]=&**rows else { panic!("capture debit only; no C, U or A"); };
        assert_eq!(debit.point,Point::CaptureDebit);
        assert_eq!(debit.root,owner.header.original.budget() as *const _ as usize);
        assert_eq!((debit.work,debit.ledger,debit.controller),(c.work,expected_ledger,target));
        assert_eq!((debit.manifest,debit.collection),payload_charges);
    });
}

#[test]
fn seeded_suffix_separate_apply_control_growth_and_real_debit_refusals() {
    let mut owner=compact::bounded_test_collector();
    let before=owner.header.controller.payload_bytes();
    let manifest=owner.header.manifest_charge.payload_bytes();
    let collection=owner.header.collection_charge.payload_bytes();
    let ledger=owner.header.original.append_ledger_for_test().unwrap();
    grow_seeded_apply_cover(&mut owner.header,before,97).unwrap();
    assert_eq!(owner.header.controller.payload_bytes(),before+97);
    assert_eq!(owner.header.original.append_ledger_for_test().unwrap(),ledger);
    assert_eq!((owner.header.manifest_charge.payload_bytes(),owner.header.collection_charge.payload_bytes()),
        (manifest,collection));
    assert_eq!(grow_seeded_apply_cover(&mut owner.header,before,usize::MAX),Err(Error::Bounds));
    let covered=owner.header.controller.payload_bytes();
    assert_eq!(owner.header.admit_collection(manifest,collection,u64::MAX),Err(Error::Bounds));
    assert_eq!(owner.header.controller.payload_bytes(),covered);
}

#[test]
fn seeded_suffix_source_order_and_nonallocating_private_driver_oracle() {
    let source=include_str!("source_entry_ingress.rs");
    let phase=expanded_phase_statements(source.split("fn phase_seeded_append(").nth(1).unwrap()
        .split("fn seeded_phase_inline_bytes").next().unwrap());
    let mut cursor=0;
    for needle in ["CollectorAttempt {","compact::seeded_callbacks(","header.failed","header.root.budget()",
        "header.controller.is_for(","header.manifest_charge.is_for(","header.collection_charge.is_for(",
        "compact::seeded_capture_envelope(","retain_bounded_query_cover(","Point::CaptureDebit,",
        "compact::bounded_root_matches(","Point::Capture,","let dimensions = capture(","compact::seeded_query_envelope(",
        "retain_bounded_query_cover(","let admission = query(","grow_seeded_apply_cover(",
        "checked_add(compact::APPEND_ENTRY_WORK)",".admit_collection(","let result = apply(",
        "attempt.committed=true"] {
        cursor+=phase[cursor..].find(needle).unwrap()+needle.len();
    }
    for needle in ["seeded_callbacks(","let dimensions = capture(","let admission = query(","let result = apply("] {
        assert_eq!(phase.matches(needle).count(),1);
    }
    assert!(!phase.contains("BoundedContracts"));
    assert!(!phase.contains("Vec::new"));
    let geometry=include_str!("source_geometry.rs");
    let body=geometry.split("define_stage_prepare!(drive_append,").nth(1).unwrap()
        .split("define_stage_prepare!(prepare_stage_s,").next().unwrap();
    assert_eq!(body.matches("frames.iter()").count(),1);
    assert_eq!(body.matches("frames.next()").count(),1);
    assert_eq!(body.matches(".phase_seeded_append(").count(),1);
    assert!(body.contains("else { return Ok(()); }"));
    assert!(!body.contains("CompactPublisher::new"));
    assert!(!body.contains("SourceHeaderEntry::begin"));
}

#[test]
fn bounded_production_missing_contract_refuses_inside_real_attempt_and_clears_maps() {
    reset();
    let mut owner = compact::bounded_test_collector();
    let (key, bytes) = compact::bounded_test_frame(owner.payload().unwrap());
    owner.phase(0, 0, 1, |_, records, _| {
        records.tensors.insert("prior".into(), SourceTensor {
            shape: vec![1], lower: 0, upper: 0, digest: [0; 32], public_q18: None,
            row_l1: None, row_squared_norm: None, row_l1_squared_sum: None,
        });
        Ok(())
    }).unwrap();
    let before = owner.header.controller.payload_bytes();
    assert_eq!(owner.phase_compact_bounded(&key, 0, &bytes), Err(Error::Bounds));
    assert!(owner.payload().is_err());
    assert!(owner.header.failed);
    assert!(owner.manifest().tensors.is_empty());
    assert!(owner.manifest().norms.is_empty());
    assert_eq!(owner.header.controller.payload_bytes(), before);
    OBSERVATIONS.with(|rows| assert!(rows.borrow().is_empty()));
}

#[test]
fn bounded_cover_growth_uses_same_original_retains_baseline_and_never_duplicates_payload_peaks() {
    let mut owner = compact::bounded_test_collector();
    let before = owner.header.controller.payload_bytes();
    let old_manifest = owner.header.manifest_charge.payload_bytes();
    let old_collection = owner.header.collection_charge.payload_bytes();
    retain_bounded_query_cover(&mut owner.header, before, 128, 1).unwrap();
    assert_eq!(owner.header.controller.payload_bytes(), before + 128);
    assert_eq!(owner.header.manifest_charge.payload_bytes(), old_manifest);
    assert_eq!(owner.header.collection_charge.payload_bytes(), old_collection);
    retain_bounded_query_cover(&mut owner.header, before, 1, 1).unwrap();
    assert_eq!(owner.header.controller.payload_bytes(), before + 128);
    assert_eq!(retain_bounded_query_cover(&mut owner.header, before, usize::MAX, 1), Err(Error::Bounds));
    assert_eq!(owner.header.controller.payload_bytes(), before + 128);
}

#[test]
fn bounded_foreign_actual_root_and_controller_cannot_be_replaced_by_equal_scalars() {
    reset();
    let mut owner = compact::bounded_test_collector();
    let foreign = compact::bounded_test_collector();
    let (key, bytes) = compact::bounded_test_frame(owner.payload().unwrap());
    let root = foreign.header.root.try_clone().unwrap();
    compact::bounded_test_replace_root(owner.payload.as_mut().unwrap(), root);
    assert!(!compact::bounded_root_matches(owner.payload().unwrap(), &owner.header.original));
    // Real foreign controller identity, not forged pointer/equal integer IDs.
    let foreign_controller = foreign.header.root.charge_external(1024).unwrap();
    let original = std::mem::replace(&mut owner.header.controller, foreign_controller);
    assert_eq!(owner.phase_compact_bounded(&key, 0, &bytes), Err(Error::Binding));
    assert!(owner.payload().is_err());
    drop(original);
    OBSERVATIONS.with(|rows| assert!(rows.borrow().is_empty()));
}

#[test]
fn bounded_capture_error_uses_real_attempt_after_covered_prepaid_entry() {
    reset();
    let mut owner = compact::bounded_test_collector();
    let (key, _) = compact::bounded_test_frame(owner.payload().unwrap());
    let contracts = compact::BoundedContracts::synthetic_arithmetic_only();
    let before = owner.header.controller.payload_bytes();
    assert_eq!(owner.phase_compact_bounded_contracts(&key, 0, &[], &contracts), Err(Error::Binding));
    assert!(owner.header.failed && owner.payload().is_err());
    assert!(owner.header.controller.payload_bytes() > before);
    OBSERVATIONS.with(|rows| {
        let rows = rows.borrow();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].point, Point::Capture);
        assert_eq!(rows[0].root, owner.header.original.budget() as *const _ as usize);
        assert!(rows[0].controller > before && rows[0].work > 0);
    });
}

#[test]
fn bounded_capture_unwind_keeps_real_header_cover_through_attempt_cleanup() {
    reset();
    let mut owner = compact::bounded_test_collector();
    let (key, bytes) = compact::bounded_test_frame(owner.payload().unwrap());
    let contracts = compact::BoundedContracts::synthetic_arithmetic_only();
    let before = owner.header.controller.payload_bytes();
    PANIC_AT.with(|fault| fault.set(Some(Point::Capture)));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
        owner.phase_compact_bounded_contracts(&key, 0, &bytes, &contracts)));
    assert!(result.is_err());
    assert!(owner.header.failed && owner.payload().is_err());
    assert!(owner.header.controller.payload_bytes() > before);
    assert!(owner.manifest().tensors.is_empty() && owner.manifest().norms.is_empty());
}

#[test]
fn bounded_controller_debit_and_cover_refusals_leave_actual_charge_for_attempt_cleanup() {
    reset();
    let mut owner = compact::bounded_test_collector();
    let retained = owner.header.controller.payload_bytes();
    // Debit refusal occurs AFTER actual controller growth; never shrink on Err.
    assert_eq!(retain_bounded_query_cover(&mut owner.header, retained, 64, u64::MAX), Err(Error::Bounds));
    assert_eq!(owner.header.controller.payload_bytes(), retained + 64);
    let keep = owner.header.controller.payload_bytes();
    assert_eq!(retain_bounded_query_cover(&mut owner.header, retained, MAX_PROGRAM_BYTES, 0), Err(Error::Bounds));
    assert_eq!(owner.header.controller.payload_bytes(), keep);
}

#[test]
fn bounded_real_two_charge_overflow_retires_payload_maps_without_controller_refund() {
    let mut owner = compact::bounded_test_collector();
    let before = owner.header.controller.payload_bytes();
    retain_bounded_query_cover(&mut owner.header, before, 64, 0).unwrap();
    let kept = owner.header.controller.payload_bytes();
    // This is the real header admission, not a duplicate aggregate formula.
    // Collection overflow/refusal remains inside the already-selected attempt.
    let result: Result<(), Error> = owner.phase(1, usize::MAX, 0, |_, _, _| panic!("unadmitted apply"));
    assert_eq!(result, Err(Error::Bounds));
    assert!(owner.header.failed && owner.payload().is_err());
    assert_eq!(owner.header.controller.payload_bytes(), kept);
    assert!(owner.manifest().tensors.is_empty() && owner.manifest().norms.is_empty());
}

#[test]
fn bounded_phase_source_order_and_private_layout_oracle() {
    use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
    type R<T> = Result<T, Error>;
    let expected = size_of::<CollectorAttempt<'_, compact::BoundedCollection>>()
        + size_of::<&mut SourceCollector<compact::BoundedCollection>>()
        + size_of::<compact::QueryDimensions>() + size_of::<compact::AppendAdmission>()
        + 2 * size_of::<compact::BoundedEnvelope>() + 4 * size_of::<usize>()
        + size_of::<&OriginalSourcePlan>() + size_of::<&mut OwnedExternalCharge>()
        + 2 * size_of::<R<()>>() + size_of::<R<compact::QueryDimensions>>()
        + size_of::<R<compact::AppendAdmission>>() + size_of::<R<Infallible>>()
        + 2 * size_of::<R<compact::BoundedEnvelope>>()
        + 2 * size_of::<ControlFlow<R<Infallible>, compact::BoundedEnvelope>>()
        + size_of::<ControlFlow<R<Infallible>, compact::QueryDimensions>>()
        + size_of::<ControlFlow<R<Infallible>, compact::AppendAdmission>>()
        + size_of::<ControlFlow<R<Infallible>, ()>>();
    assert_eq!(bounded_phase_inline_bytes().unwrap(), expected);
    // Both mapped-envelope/Try sites are explicit phase-owned cells. They are
    // not paid again by either payload peak or hidden in a plain envelope slot.
    let recipes = 2 * size_of::<R<compact::BoundedEnvelope>>()
        + 2 * size_of::<ControlFlow<R<Infallible>, compact::BoundedEnvelope>>();
    assert_ne!(bounded_phase_inline_bytes().unwrap(), expected - recipes);
    assert_ne!(bounded_phase_inline_bytes().unwrap(), expected + recipes);
    let source = include_str!("source_entry_ingress.rs");
    let body = expanded_phase_statements(source.split("fn phase_compact_bounded_contracts(").nth(1).unwrap()
        .split("fn bounded_phase_inline_bytes").next().unwrap());
    let mut cursor = 0;
    for statement in ["CollectorAttempt {", "compact::bounded_callbacks(",
        "compact::bounded_capture_envelope(", "retain_bounded_query_cover(",
        "let dimensions = capture(", "compact::bounded_query_envelope(",
        "retain_bounded_query_cover(", "let admission = query(",
        ".admit_collection(admission.manifest_peak", "let result = apply(",
        "attempt.committed = true"]
    {
        cursor += body[cursor..].find(statement).unwrap() + statement.len();
    }
    assert_eq!(body.matches("let admission = query(").count(), 1);
    assert!(!body.contains("resize_payload(")); // No local shrink/refund route.
    let phase_union = source.split("fn bounded_phase_inline_bytes()").nth(1).unwrap()
        .split("fn retain_bounded_query_cover(").next().unwrap();
    assert!(phase_union.contains("2 * size_of::<R<BoundedEnvelope>>()"));
    assert!(phase_union.contains("2 * size_of::<ControlFlow<R<Infallible>, BoundedEnvelope>>()"));
    // New diagnostic is fixed/nonallocating, not the old Vec inventory. These
    // are externally sponsored test-only TLS/control slots, NOT production fees.
    assert_eq!(size_of::<[Observation; 8]>(), 8 * size_of::<Observation>());
    let _ = (size_of::<RefCell<Observations>>(), size_of::<std::cell::Ref<'_, Observations>>(),
        size_of::<std::cell::RefMut<'_, Observations>>(),
        size_of::<std::cell::Cell<Option<Point>>>(),
        size_of::<(&SourceCollector<compact::BoundedCollection>, Point, u64)>());
}

fn counts() -> [usize; 5] {
    OBSERVATIONS.with(|rows| {
        let rows = rows.borrow();
        [Point::Capture, Point::QueryRecipe, Point::Query, Point::Admission, Point::Apply]
            .map(|point| rows.iter().filter(|row| row.point == point).count())
    })
}

#[test]
fn bounded_full_sibling_later_unwind_seams_or_exact_unreached_counters_without_forcing_fit() {
    for target in [Point::Query, Point::Admission, Point::Apply] {
        reset();
        let mut owner = compact::bounded_test_collector();
        let (key, bytes) = compact::bounded_test_frame(owner.payload().unwrap());
        let contracts = compact::BoundedContracts::synthetic_arithmetic_only();
        let retained = owner.header.controller.payload_bytes();
        PANIC_AT.with(|fault| fault.set(Some(target)));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
            owner.phase_compact_bounded_contracts(&key, 0, &bytes, &contracts)));
        let reached = counts();
        // Exact counters distinguish capture-only/native prepay refusal from
        // an actually reached later boundary. No tariff/cap/quote is weakened
        // to turn a diagnostic arithmetic contract into funding authority.
        eprintln!("bounded sibling target={target:?}, capture/recipe/query/admission/apply={reached:?}");
        assert_eq!(reached[0], 1);
        assert_eq!(reached[1], 1); // actual query recipe was successfully built
        let target_index = match target { Point::Query => 2, Point::Admission => 3,
            Point::Apply => 4, _ => unreachable!() };
        if reached[target_index] == 1 {
            assert!(outcome.is_err(), "reached real boundary must consume its panic hook");
            PANIC_AT.with(|fault| assert_eq!(fault.get(), None));
            assert!(reached[target_index + 1..].iter().all(|&n| n == 0));
        } else {
            assert_eq!(outcome.unwrap(), Err(Error::Bounds));
            PANIC_AT.with(|fault| assert_eq!(fault.get(), Some(target)));
            assert_eq!(reached[4], 0, "unreached apply is not an apply-unwind pass");
            if reached[2] == 0 {
                assert_eq!(reached, [1, 1, 0, 0, 0]); // cover/debit/admit-peak barrier
            } else {
                assert_eq!(reached, [1, 1, 1, 0, 0]); // query/admission refusal
            }
        }
        assert!(owner.header.failed && owner.payload().is_err());
        assert!(owner.header.controller.payload_bytes() > retained);
        assert!(owner.manifest().tensors.is_empty() && owner.manifest().norms.is_empty());
        assert!(reached.iter().all(|&n| n <= 1));
    }
    reset();
}

#[test]
fn bounded_full_sibling_real_invalid_payload_error_or_exact_preapply_refusal() {
    reset();
    let mut owner = compact::bounded_test_collector();
    let (key, _) = compact::bounded_test_frame(owner.payload().unwrap());
    // Genuine input: capture and geometry accept a full word; the actual
    // bounded scanner rejects NaN if original admission ever reaches apply.
    let bytes = f32::NAN.to_le_bytes();
    let contracts = compact::BoundedContracts::synthetic_arithmetic_only();
    let retained = owner.header.controller.payload_bytes();
    let result = owner.phase_compact_bounded_contracts(&key, 0, &bytes, &contracts);
    let reached = counts();
    eprintln!("bounded NaN capture/recipe/query/admission/apply={reached:?}");
    assert!(matches!(reached, [1, 1, 0, 0, 0] | [1, 1, 1, 0, 0] | [1, 1, 1, 1, 1]));
    assert_eq!(reached[3], reached[4]); // admitted means the actual apply was called
    if reached[4] == 0 { assert_eq!(result, Err(Error::Bounds)); }
    else { assert!(result.is_err(), "actual NaN apply must return an error"); }
    assert!(owner.header.failed && owner.payload().is_err());
    assert!(owner.header.controller.payload_bytes() > retained);
    assert!(owner.manifest().tensors.is_empty() && owner.manifest().norms.is_empty());
    // A zero apply counter is explicitly NOT evidence for an apply-error seam.
    reset();
}

// Disconnected seal-entry specification. No predecessor or retirement payer is
// supplied here; real phase admission still owns its destructive failure path.
fn proposed_terminal_authenticity(owner: &SourceCollector<compact::BoundedCollection>)
    -> Result<&compact::BoundedCollection, Error>
{
    if owner.header.failed { return Err(Error::Retired); }
    let original = &owner.header.original;
    if !std::ptr::eq(owner.header.root.budget(), original.budget())
        || !owner.header.controller.is_for(original.budget())
        || !owner.header.manifest_charge.is_for(original.budget())
        || !owner.header.collection_charge.is_for(original.budget())
    { return Err(Error::Binding); }
    let state = owner.payload.as_ref().ok_or(Error::Retired)?;
    if !compact::bounded_root_matches(state, original) { return Err(Error::Binding); }
    Ok(state) // Borrow only, no phase, terminal grant, or validated seal.
}

#[test]
fn seal_entry_proposed_authenticity_refusals_precede_guard_and_preserve_payload() {
    let source = include_str!("source_entry_ingress_query_tests.rs");
    let body = source.split_once("fn proposed_terminal_authenticity(").unwrap().1
        .split_once("#[test]").unwrap().0;
    let tokens = |s: &str| s.lines().map(|line| line.split("//").next().unwrap())
        .collect::<String>().chars().filter(|c| !c.is_whitespace()).collect::<String>();
    assert_eq!(tokens(body), tokens(r#"
        owner: &SourceCollector<compact::BoundedCollection>)
            -> Result<&compact::BoundedCollection, Error>
        {
            if owner.header.failed { return Err(Error::Retired); }
            let original = &owner.header.original;
            if !std::ptr::eq(owner.header.root.budget(), original.budget())
                || !owner.header.controller.is_for(original.budget())
                || !owner.header.manifest_charge.is_for(original.budget())
                || !owner.header.collection_charge.is_for(original.budget())
            { return Err(Error::Binding); }
            let state = owner.payload.as_ref().ok_or(Error::Retired)?;
            if !compact::bounded_root_matches(state, original) { return Err(Error::Binding); }
            Ok(state)
        }
    "#));
    let untouched = compact::bounded_test_collector();
    let installed = untouched.payload.as_ref().unwrap();
    assert!(std::ptr::eq(proposed_terminal_authenticity(&untouched).unwrap(), installed));
    assert!(std::ptr::eq(untouched.payload.as_ref().unwrap(), installed));
    assert!(!untouched.header.failed);
    for fault in 0..7 {
        let mut owner = compact::bounded_test_collector();
        let foreign = compact::bounded_test_collector();
        match fault {
            0 => owner.header.failed = true,
            1 => owner.header.root = foreign.header.root.try_clone().unwrap(),
            2 => owner.header.controller = foreign.header.root.charge_external(1024).unwrap(),
            3 => owner.header.manifest_charge = foreign.header.root.charge_external(1).unwrap(),
            4 => owner.header.collection_charge = foreign.header.root.charge_external(1).unwrap(),
            5 => compact::bounded_test_replace_root(owner.payload.as_mut().unwrap(),
                foreign.header.root.try_clone().unwrap()),
            6 => { drop(owner.payload.take()); }
            _ => unreachable!(),
        }
        let payload = owner.payload.as_ref().map(|state| state as *const _);
        let ledger = owner.header.original.append_ledger_for_test().unwrap();
        let charges = (owner.header.controller.payload_bytes(), owner.header.manifest_charge.payload_bytes(),
            owner.header.collection_charge.payload_bytes());
        assert_eq!(proposed_terminal_authenticity(&owner).err(),
            Some(if fault == 0 || fault == 6 { Error::Retired } else { Error::Binding }));
        assert_eq!(owner.payload.as_ref().map(|state| state as *const _), payload);
        assert_eq!(owner.header.failed, fault == 0);
        assert_eq!(owner.header.original.append_ledger_for_test().unwrap(), ledger);
        assert_eq!((owner.header.controller.payload_bytes(), owner.header.manifest_charge.payload_bytes(),
            owner.header.collection_charge.payload_bytes()), charges);
    }
    // Independent precedence: failed beats foreign identity; foreign identity
    // beats missing payload. No guard gets installed by either direct refusal.
    let mut owner = compact::bounded_test_collector();
    let foreign = compact::bounded_test_collector();
    owner.header.controller = foreign.header.root.charge_external(1024).unwrap();
    drop(owner.payload.take());
    owner.header.failed = true;
    assert_eq!(proposed_terminal_authenticity(&owner).err(), Some(Error::Retired));
    owner.header.failed = false;
    assert_eq!(proposed_terminal_authenticity(&owner).err(), Some(Error::Binding));
}

#[test]
fn seal_entry_current_terminal_and_phase_bodies_are_not_a_retained_prefix() {
    let compact = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    let geometry = include_str!("source_geometry.rs");
    let driver = geometry.split_once("define_stage_prepare!(drive_append,").unwrap().1
        .split_once("define_stage_prepare!(prepare_stage_s,").unwrap().0;
    assert!(!driver.contains("ids:"));
    let terminal = driver.split_once("let mut frames=frames.iter();").unwrap().1;
    assert_eq!(compact(terminal), compact(r#"
        loop {
            let Some(&(key,offset,bytes))=frames.next() else { return Ok(()); };
            owner.collecting.as_mut().ok_or(Error::Binding)?
                .phase_seeded_append(key,offset,bytes)
                .map_err(crate::replicated_decoder::source::append_boundary_error)?;
        }
    ]);
    "#));
    let source = include_str!("source_entry_ingress.rs");
    let phase = source.split_once("impl<T> SourceCollector<T> {").unwrap().1
        .split_once("fn phase<U>(").unwrap().1.split_once("/// Retains T").unwrap().0;
    assert_eq!(compact(phase), compact(r#"
        &mut self, manifest_bytes: usize, collection_bytes: usize, visits: u64,
        apply: impl FnOnce(&mut T, SourceRecords<'_>, &OriginalSourcePlan) -> Result<U, Error>,
    ) -> Result<U, Error> {
        let mut attempt = CollectorAttempt { owner: self, committed: false, };
        attempt.owner.header.admit_collection(manifest_bytes, collection_bytes, visits)?;
        #[cfg(test)]
        seal_resize_probe::record(&attempt.owner.header, seal_resize_probe::Point::Callback, visits, 0, None);
        let result = apply(
            attempt.owner.payload.as_mut().ok_or(Error::Retired)?,
            SourceRecords { tensors: &mut attempt.owner.header.manifest.tensors,
                norms: &mut attempt.owner.header.manifest.norms, },
            &attempt.owner.header.original,
        );
        #[cfg(test)]
        seal_resize_probe::record(&attempt.owner.header, seal_resize_probe::Point::CallbackReturned,
            visits, 0, result.as_ref().err().map(|e| matches!(e, Error::Binding)));
        if result.is_ok() { attempt.committed = true; }
        result
    }
    "#));
    let admission = source.split_once("fn admit_collection(").unwrap().1
        .split_once("pub(in crate::replicated_decoder) fn collect<T>(").unwrap().0;
    assert_eq!(compact(admission), compact(r#"
        &mut self, manifest_bytes: usize, collection_bytes: usize, visits: u64,
    ) -> Result<(), Error> {
        if self.failed { return Err(Error::Retired); }
        let result = (|| {
            let old = plus(self.manifest_charge.payload_bytes(), self.collection_charge.payload_bytes(),)?;
            let next = plus(self.manifest_charge.payload_bytes().max(manifest_bytes),
                self.collection_charge.payload_bytes().max(collection_bytes),)?;
            let total = plus(self.root.budget().used_bytes().checked_sub(old).ok_or(Error::Binding)?, next,)?;
            if total > MAX_PROGRAM_BYTES {
                #[cfg(test)]
                seal_resize_probe::record(self, seal_resize_probe::Point::CapacityRefused, visits, total, None);
                return Err(Error::Bounds);
            }
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::BeforeDebit, visits, total, None);
            let debit = self.original.prepay_compiler_metadata(&self.controller, visits).map_err(|_| Error::Bounds);
            #[cfg(test)]
            if debit.is_err() {
                seal_resize_probe::record(self, seal_resize_probe::Point::DebitRefused, visits, total, None);
            }
            debit?;
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::BeforeManifest, visits,
                self.manifest_charge.payload_bytes().max(manifest_bytes), None);
            self.manifest_charge.resize_payload(self.manifest_charge.payload_bytes().max(manifest_bytes))
                .map_err(|_| Error::Bounds)?;
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::AfterManifest, visits,
                self.manifest_charge.payload_bytes().max(manifest_bytes), None);
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::BeforeCollection, visits,
                self.collection_charge.payload_bytes().max(collection_bytes), None);
            self.collection_charge.resize_payload(self.collection_charge.payload_bytes().max(collection_bytes))
                .map_err(|_| Error::Bounds)?;
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::AfterCollection, visits,
                self.collection_charge.payload_bytes().max(collection_bytes), None);
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::BeforePeak, visits, total, None);
            self.root.budget().admit_peak(total).map_err(|_| Error::Bounds)?;
            #[cfg(test)]
            seal_resize_probe::record(self, seal_resize_probe::Point::AfterPeak, visits, total, None);
            Ok(())
        })();
        if result.is_err() { self.failed = true; }
        result
    }
    "#));
    let cleanup = source.split_once("impl<T> Drop for CollectorAttempt<'_, T> {").unwrap().1
        .split_once("struct CompiledAttempt").unwrap().0;
    assert_eq!(compact(cleanup), compact(r#"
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
    "#));
}

#[test]
fn seal_entry_first_admission_one_short_takes_real_collection_without_callback() {
    let mut owner = compact::bounded_test_collector();
    let ledger = owner.header.original.append_ledger_for_test().unwrap();
    let remaining = 6;
    owner.header.original.prepay_compiler_metadata(&owner.header.controller,
        ledger.1 - ledger.0 - remaining).unwrap();
    let before = owner.header.original.append_ledger_for_test().unwrap();
    assert_eq!(before.1.checked_sub(before.0), Some(remaining));
    assert!(!before.2);
    let requested = remaining + 1;
    let available = before.1.checked_sub(before.0).unwrap();
    assert_eq!(requested.checked_sub(available), Some(1));
    let charges = (owner.header.controller.payload_bytes(),
        owner.header.manifest_charge.payload_bytes(), owner.header.collection_charge.payload_bytes());
    let called = std::cell::Cell::new(false);
    let result: Result<(), Error> = owner.phase(0, 0, requested, |_, _, _| {
        called.set(true);
        panic!("first refused admission must not invoke vocabulary callback")
    });
    assert_eq!(result, Err(Error::Bounds));
    assert!(!called.get());
    assert!(owner.header.failed && owner.payload.is_none());
    assert_eq!(owner.header.original.append_ledger_for_test().unwrap(), (before.0, before.1, true));
    assert_eq!((owner.header.controller.payload_bytes(), owner.header.manifest_charge.payload_bytes(),
        owner.header.collection_charge.payload_bytes()), charges);
    // Option<Collection> moved by value into drop, not Option<&Collection>.
    // Its deep retirement import is MISSING, not a zero-work fee inferred from
    // padded layout. This probe observes retirement; it does not sponsor it.
    assert!(owner.manifest().tensors.is_empty() && owner.manifest().norms.is_empty());
    assert_eq!(owner.phase(0, 0, 0, |_, _, _| Ok(())), Err(Error::Retired));
}

#[test]
fn seal_entry_late_collection_resize_failure_keeps_debit_and_manifest_growth() {
    let mut owner = compact::bounded_test_collector();
    let foreign = OwnedBudget::new(4096).unwrap();
    // Deliberately foreign saturated guard isolates the second resize failure.
    // Proposed authenticity prefix would reject it; this is current phase ONLY.
    owner.header.collection_charge = foreign.charge_external(1).unwrap();
    let used = foreign.budget().used_bytes();
    let saturation = foreign.charge_external(4096 - used - size_of::<OwnedExternalCharge>()).unwrap();
    assert_eq!(foreign.budget().used_bytes(), 4096);
    let before = owner.header.original.append_ledger_for_test().unwrap();
    let manifest = owner.header.manifest_charge.payload_bytes();
    let controller = owner.header.controller.payload_bytes();
    let result: Result<(), Error> = owner.phase(manifest + 1, 2, 1,
        |_, _, _| panic!("late refused admission must not invoke callback"));
    assert_eq!(result, Err(Error::Bounds));
    assert!(owner.header.failed && owner.payload.is_none());
    assert_eq!(owner.header.original.append_ledger_for_test().unwrap(), (before.0 + 1, before.1, false));
    assert_eq!(owner.header.manifest_charge.payload_bytes(), manifest + 1);
    assert_eq!(owner.header.collection_charge.payload_bytes(), 1);
    assert_eq!(owner.header.controller.payload_bytes(), controller);
    drop(saturation);
}
