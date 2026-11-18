//! Independent literal/u128 oracle. No production primitive, grouping or fold
//! computes expected values. Layout-only item inference never invokes authority.
use super::super::*;
use crate::original_source as owner;
use std::alloc::Layout;
use std::collections::BTreeSet;
use std::convert::Infallible;
use std::mem::{align_of, align_of_val, size_of, size_of_val};
use std::ops::ControlFlow;

type Header = RawHeaderStage;
type Experiment = OwnedCharged<json::ImportedValue>;
type Admission = owner::SourceAdmission;
type Source = owner::FundedRequestSource;
type Cover = owner::EarlyRequestCover;
type Terminal = OwnedExternalCharge;
type Token = owner::PrepaidSuccessor;
type InputError = owner::Error;
type OutputError = Error;
type Output = Result<(), OutputError>;

#[derive(Debug)]
struct Expected {
    id: &'static str, group: usize, kind: &'static str, value: [u128; 4],
    cells: Vec<(Layout, bool, Layout, u16)>, paths: u16,
}
fn bytes<T>() -> u128 { size_of::<T>() as u128 }
fn endpoint<T>(enumeration: bool, paths: u16) -> (Layout, bool, Layout, u16) {
    (Layout::new::<T>(), enumeration, Layout::new::<&mut T>(), paths)
}
fn call<A, T>(id: &'static str, group: usize, en: bool, paths: u16) -> Expected {
    let extent = 2 * bytes::<A>() + 2 * bytes::<T>();
    Expected { id, group, kind: "C", value: [1, 1, extent, extent],
        cells: vec![endpoint::<A>(false, paths), endpoint::<A>(false, paths),
            endpoint::<T>(en, paths), endpoint::<T>(en, paths)], paths }
}
fn bind<T>(id: &'static str, group: usize, en: bool, paths: u16) -> Expected {
    Expected { id, group, kind: "B", value: [0, 1, 2 * bytes::<T>(), 2 * bytes::<T>()],
        cells: vec![endpoint::<T>(en, paths), endpoint::<T>(en, paths)], paths }
}
fn branch<T>(id: &'static str, group: usize, en: bool, paths: u16) -> Expected {
    Expected { id, group, kind: "H", value: [0, 1, bytes::<T>() + 2 * bytes::<bool>(),
        bytes::<T>() + bytes::<bool>()],
        cells: vec![endpoint::<T>(en, paths), endpoint::<bool>(false, paths)], paths }
}
fn transfer<T>(id: &'static str, group: usize, n: u128, events: u128, paths: u16) -> Expected {
    Expected { id, group, kind: "traffic", value: [0, events, n * bytes::<T>(), 0], cells: vec![], paths }
}
fn literal<F: FnOnce(InputError) -> OutputError>(_: &F) -> Vec<Expected> {
    // Independently computed suffix masks, not production constants. Path 0
    // rejects phase; 1..7 reject slots; 8 maps spend error; 9 succeeds.
    let all = (1u16 << 10) - 1;
    let reached = |slot: u32| all & !((1 << slot) - 1);
    let after = |slot: u32| all & !((1 << (slot + 1)) - 1);
    let failure = 1 << 8;
    let success = 1 << 9;
    let spent = failure | success;
    vec![
        call::<(&mut StageTOwner,), Output>("I1.call", 0, true, all),
        bind::<&mut StageTOwner>("I1.self.loan", 0, false, all),
        transfer::<Output>("I1.return", 0, 2, 0, all),
        transfer::<StageTPhase>("I2.phase.read", 1, 1, 0, all),
        branch::<StageTPhase>("I2.matches", 1, true, all),
        transfer::<bool>("I2.not.read", 1, 1, 1, all),
        bind::<bool>("I2.not", 1, false, all),
        branch::<bool>("I2.if", 1, false, all),
        bind::<OutputError>("I2.Binding", 1, true, 1),
        bind::<Output>("I2.Err", 1, true, 1),
        transfer::<Output>("I2.return", 1, 2, 0, 1),

        bind::<&Option<Header>>("I3.H.loan", 2, false, reached(1)),
        call::<(&Option<Header>,), Option<&Header>>("I3.H.as_ref", 2, true, reached(1)),
        branch::<&Option<Header>>("I3.H.helper.match", 2, false, reached(1)),
        bind::<&Header>("I3.H.helper.project", 2, false, after(1)),
        bind::<Option<&Header>>("I3.H.helper.Some", 2, true, after(1)),
        bind::<Option<&Header>>("I3.H.helper.None", 2, true, 1 << 1),
        transfer::<Option<&Header>>("I3.H.helper.return", 2, 2, 0, reached(1)),
        branch::<Option<&Header>>("I3.H.match", 2, true, reached(1)),
        bind::<&Header>("I3.H.pattern", 2, false, after(1)),
        bind::<&Header>("I3.H.local", 2, false, after(1)),
        bind::<OutputError>("I4.H.Binding", 3, true, 1 << 1),
        bind::<Output>("I4.H.Err", 3, true, 1 << 1),
        transfer::<Output>("I4.H.return", 3, 2, 0, 1 << 1),

        bind::<&Option<Experiment>>("I3.E.loan", 2, false, reached(2)),
        call::<(&Option<Experiment>,), Option<&Experiment>>("I3.E.as_ref", 2, true, reached(2)),
        branch::<&Option<Experiment>>("I3.E.helper.match", 2, false, reached(2)),
        bind::<&Experiment>("I3.E.helper.project", 2, false, after(2)),
        bind::<Option<&Experiment>>("I3.E.helper.Some", 2, true, after(2)),
        bind::<Option<&Experiment>>("I3.E.helper.None", 2, true, 1 << 2),
        transfer::<Option<&Experiment>>("I3.E.helper.return", 2, 2, 0, reached(2)),
        branch::<Option<&Experiment>>("I3.E.match", 2, true, reached(2)),
        bind::<&Experiment>("I3.E.pattern", 2, false, after(2)),
        bind::<&Experiment>("I3.E.local", 2, false, after(2)),
        bind::<OutputError>("I4.E.Binding", 3, true, 1 << 2),
        bind::<Output>("I4.E.Err", 3, true, 1 << 2),
        transfer::<Output>("I4.E.return", 3, 2, 0, 1 << 2),

        bind::<&Option<Admission>>("I3.J.loan", 2, false, reached(3)),
        call::<(&Option<Admission>,), Option<&Admission>>("I3.J.as_ref", 2, true, reached(3)),
        branch::<&Option<Admission>>("I3.J.helper.match", 2, false, reached(3)),
        bind::<&Admission>("I3.J.helper.project", 2, false, after(3)),
        bind::<Option<&Admission>>("I3.J.helper.Some", 2, true, after(3)),
        bind::<Option<&Admission>>("I3.J.helper.None", 2, true, 1 << 3),
        transfer::<Option<&Admission>>("I3.J.helper.return", 2, 2, 0, reached(3)),
        branch::<Option<&Admission>>("I3.J.match", 2, true, reached(3)),
        bind::<&Admission>("I3.J.pattern", 2, false, after(3)),
        bind::<&Admission>("I3.J.local", 2, false, after(3)),
        bind::<OutputError>("I4.J.Binding", 3, true, 1 << 3),
        bind::<Output>("I4.J.Err", 3, true, 1 << 3),
        transfer::<Output>("I4.J.return", 3, 2, 0, 1 << 3),

        bind::<&Option<Source>>("I3.F.loan", 2, false, reached(4)),
        call::<(&Option<Source>,), Option<&Source>>("I3.F.as_ref", 2, true, reached(4)),
        branch::<&Option<Source>>("I3.F.helper.match", 2, false, reached(4)),
        bind::<&Source>("I3.F.helper.project", 2, false, after(4)),
        bind::<Option<&Source>>("I3.F.helper.Some", 2, true, after(4)),
        bind::<Option<&Source>>("I3.F.helper.None", 2, true, 1 << 4),
        transfer::<Option<&Source>>("I3.F.helper.return", 2, 2, 0, reached(4)),
        branch::<Option<&Source>>("I3.F.match", 2, true, reached(4)),
        bind::<&Source>("I3.F.pattern", 2, false, after(4)),
        bind::<&Source>("I3.F.local", 2, false, after(4)),
        bind::<OutputError>("I4.F.Binding", 3, true, 1 << 4),
        bind::<Output>("I4.F.Err", 3, true, 1 << 4),
        transfer::<Output>("I4.F.return", 3, 2, 0, 1 << 4),

        bind::<&Option<Cover>>("I3.C.loan", 2, false, reached(5)),
        call::<(&Option<Cover>,), Option<&Cover>>("I3.C.as_ref", 2, true, reached(5)),
        branch::<&Option<Cover>>("I3.C.helper.match", 2, false, reached(5)),
        bind::<&Cover>("I3.C.helper.project", 2, false, after(5)),
        bind::<Option<&Cover>>("I3.C.helper.Some", 2, true, after(5)),
        bind::<Option<&Cover>>("I3.C.helper.None", 2, true, 1 << 5),
        transfer::<Option<&Cover>>("I3.C.helper.return", 2, 2, 0, reached(5)),
        branch::<Option<&Cover>>("I3.C.match", 2, true, reached(5)),
        bind::<&Cover>("I3.C.pattern", 2, false, after(5)),
        bind::<&Cover>("I3.C.local", 2, false, after(5)),
        bind::<OutputError>("I4.C.Binding", 3, true, 1 << 5),
        bind::<Output>("I4.C.Err", 3, true, 1 << 5),
        transfer::<Output>("I4.C.return", 3, 2, 0, 1 << 5),

        bind::<&Option<Terminal>>("I3.Q.loan", 2, false, reached(6)),
        call::<(&Option<Terminal>,), Option<&Terminal>>("I3.Q.as_ref", 2, true, reached(6)),
        branch::<&Option<Terminal>>("I3.Q.helper.match", 2, false, reached(6)),
        bind::<&Terminal>("I3.Q.helper.project", 2, false, after(6)),
        bind::<Option<&Terminal>>("I3.Q.helper.Some", 2, true, after(6)),
        bind::<Option<&Terminal>>("I3.Q.helper.None", 2, true, 1 << 6),
        transfer::<Option<&Terminal>>("I3.Q.helper.return", 2, 2, 0, reached(6)),
        branch::<Option<&Terminal>>("I3.Q.match", 2, true, reached(6)),
        bind::<&Terminal>("I3.Q.pattern", 2, false, after(6)),
        bind::<&Terminal>("I3.Q.local", 2, false, after(6)),
        bind::<OutputError>("I4.Q.Binding", 3, true, 1 << 6),
        bind::<Output>("I4.Q.Err", 3, true, 1 << 6),
        transfer::<Output>("I4.Q.return", 3, 2, 0, 1 << 6),

        bind::<&mut Option<Token>>("I3.Y.loan", 2, false, reached(7)),
        call::<(&mut Option<Token>,), Option<&mut Token>>("I3.Y.as_mut", 2, true, reached(7)),
        branch::<&mut Option<Token>>("I3.Y.helper.match", 2, false, reached(7)),
        bind::<&mut Token>("I3.Y.helper.project", 2, false, after(7)),
        bind::<Option<&mut Token>>("I3.Y.helper.Some", 2, true, after(7)),
        bind::<Option<&mut Token>>("I3.Y.helper.None", 2, true, 1 << 7),
        transfer::<Option<&mut Token>>("I3.Y.helper.return", 2, 2, 0, reached(7)),
        branch::<Option<&mut Token>>("I3.Y.match", 2, true, reached(7)),
        bind::<&mut Token>("I3.Y.pattern", 2, false, after(7)),
        bind::<&mut Token>("I3.Y.local", 2, false, after(7)),
        bind::<OutputError>("I4.Y.Binding", 3, true, 1 << 7),
        bind::<Output>("I4.Y.Err", 3, true, 1 << 7),
        transfer::<Output>("I4.Y.return", 3, 2, 0, 1 << 7),

        Expected { id: "C2.item", group: 6, kind: "item", value: [0, 1, bytes::<F>(), bytes::<F>()],
            cells: vec![endpoint::<F>(false, spent)], paths: spent },
        call::<(Result<(), InputError>, F), Output>("C2.adapter", 6, true, spent),
        branch::<Result<(), InputError>>("C2.adapter.match", 6, true, spent),
        transfer::<()>("C2.adapter.ok", 6, 2, 0, success),
        bind::<Output>("C2.adapter.ok_result", 6, true, success),
        transfer::<InputError>("C2.adapter.err", 6, 2, 0, failure),
        call::<(F, (InputError,)), OutputError>("C2.invoke", 6, true, failure),
        call::<(InputError,), OutputError>("C2.forward", 6, true, failure),
        Expected { id: "C2.helper.input", group: 6, kind: "owned", value: [0; 4],
            cells: vec![endpoint::<InputError>(true, failure)], paths: failure },
        bind::<OutputError>("C2.helper.Binding", 6, true, failure),
        transfer::<OutputError>("C2.helper.return", 6, 2, 0, failure),
        bind::<Output>("C2.adapter.err_result", 6, true, failure),
        Expected { id: "C2.question", group: 6, kind: "Q", value: [0, 2,
            bytes::<Output>() + 2 * bytes::<ControlFlow<Result<Infallible, OutputError>, ()>>()
                + bytes::<()>() + 2 * bytes::<Result<Infallible, OutputError>>() + bytes::<OutputError>(),
            bytes::<ControlFlow<Result<Infallible, OutputError>, ()>>()
                + bytes::<Result<Infallible, OutputError>>() + bytes::<()>() + bytes::<OutputError>()],
            cells: vec![endpoint::<ControlFlow<Result<Infallible, OutputError>, ()>>(true, spent),
                endpoint::<Result<Infallible, OutputError>>(true, failure),
                endpoint::<()>(false, success), endpoint::<OutputError>(true, failure)], paths: spent },
        transfer::<Output>("C2.refusal.return", 6, 2, 0, failure),

        bind::<StageTPhase>("C3.Finished", 7, true, success),
        transfer::<StageTPhase>("C3.phase.store", 7, 1, 0, success),
        Expected { id: "C3.phase.old", group: 7, kind: "old", value: [0; 4],
            cells: vec![endpoint::<StageTPhase>(true, success)], paths: success },
        bind::<()>("C3.unit", 7, false, success),
        bind::<Output>("C3.Ok", 7, true, success),
    ]
}

fn lanes(row: super::Row) -> [u128; 4] {
    [row.k as u128, row.v as u128, row.p as u128, row.s as u128]
}
fn roles(kind: &str) -> &'static [&'static str] {
    match kind {
        "C" => &["actual", "formal", "producer", "return"],
        "B" => &["operand", "destination"], "H" => &["scrutinee", "discriminant"],
        "Q" => &["flow", "residual", "success", "error"],
        "item" => &["operand"], "old" => &["replaced"], "owned" => &["parameter"],
        "traffic" => &[], _ => panic!("unknown primitive"),
    }
}
fn accumulate(dst: &mut [u128; 4], src: [u128; 4]) {
    for i in 0..4 { dst[i] = dst[i].checked_add(src[i]).unwrap(); }
}

pub(in crate::replicated_decoder) fn producer_finish_oracle()->owner::stage_t_expectation::Ledger{
    use owner::stage_t_expectation::{Occurrence,checked_ledger};
    let ids=["T11.I1","T11.I2","T11.I3","T11.I4","T11.I5","T11.C1","T11.C2","T11.C3","T11.C4"];
    let mut occurrences=Vec::new();let literal=literal(&super::super::successor_error);assert_eq!(literal.len(),121);
    for s in literal{occurrences.push(Occurrence{owner:"finish",instance:"finish",group:ids[s.group],site:s.id,role:"control",index:0,
        multiplicity:1,row:ids[s.group],kvps:s.value,paths:Some(s.paths)});
        let destination=[0,1,4,3,4,5,8,8,8][s.group];assert_eq!(roles(s.kind).len(),s.cells.len());
        for (index,(_,en,z,paths)) in s.cells.into_iter().enumerate(){let n=z.size() as u128;
            occurrences.push(Occurrence{owner:"finish",instance:"finish",group:ids[s.group],site:s.id,role:roles(s.kind)[index],index,
                multiplicity:1,row:ids[destination],kvps:[1,u128::from(en),n.checked_mul(2).unwrap(),n],paths:Some(paths)});}}
    let mut result=checked_ledger(&ids.into_iter().enumerate().map(|(i,id)|(id,if i<5{"INITIAL"}else{"COMPLETE"})).collect::<Vec<_>>(),occurrences);
    assert_eq!(result.rows[5].kvps,[0;4]);let spend=owner::stage_t_spend_oracle();assert_eq!(spend.rows.len(),12);
    result.rows.extend(spend.rows);result.occurrences.extend(spend.occurrences);result
}

#[test]
fn literal_ledger_unique_endpoints_and_funding_ownership() {
    let expected = literal(&super::super::successor_error);
    let actual = super::sites(&super::super::successor_error);
    assert_eq!(expected.len(), 121);
    assert_eq!(actual.len(), expected.len());
    let mut ids = BTreeSet::new();
    let mut endpoints = BTreeSet::new();
    let mut rows = [[0u128; 4]; 9];
    for (want, got) in expected.iter().zip(actual) {
        assert!(ids.insert(want.id), "{}", want.id);
        assert_eq!((got.id, got.group, got.kind, got.paths), (want.id, want.group, want.kind, want.paths));
        assert_eq!(lanes(got.control), want.value, "{}", want.id);
        assert_eq!(got.count, want.cells.len());
        assert_eq!(roles(want.kind).len(), want.cells.len());
        accumulate(&mut rows[want.group], want.value);
        // Independent ownership table, NOT production endpoint_group.
        let owner = [0, 1, 4, 3, 4, 5, 8, 8, 8][want.group];
        let mut retirement = [0u128; 4];
        for (i, (abi, en, z, paths)) in want.cells.iter().enumerate() {
            assert!(endpoints.insert((want.id, roles(want.kind)[i], i)));
            assert_eq!(got.cells[i].abi, [abi.size(), abi.align()]);
            assert_eq!(got.cells[i].z_abi, [z.size(), z.align()]);
            assert_eq!((got.cells[i].enumeration, got.cells[i].paths), (*en, *paths));
            assert_ne!(*paths, 0);
            assert_eq!(*paths & !want.paths, 0);
            accumulate(&mut retirement, [1, u128::from(*en), 2 * z.size() as u128, z.size() as u128]);
            assert_eq!(owner < 5, want.id.starts_with('I'), "no retroactive COMPLETE: {}", want.id);
        }
        assert_eq!(lanes(super::retirement(got)), retirement, "{}", want.id);
        accumulate(&mut rows[owner], retirement);
    }
    assert_eq!(super::GROUP_IDS, ["T11.I1", "T11.I2", "T11.I3", "T11.I4", "T11.I5",
        "T11.C1", "T11.C2", "T11.C3", "T11.C4"]);
    for (i, want) in rows.iter().enumerate() {
        assert_eq!(lanes(super::LOCAL_ROWS[i]), *want, "{}", super::GROUP_IDS[i]);
        assert!(want[..3].iter().all(|x| *x <= u64::MAX as u128));
        assert!(want[3] <= usize::MAX as u128);
    }
    assert_eq!(rows[5], [0; 4], "C1 exists only through SP00");
    assert_eq!(expected.iter().filter(|s| s.kind == "Q").count(), 1);
    assert_eq!(expected.iter().filter(|s| s.id.ends_with(".Binding")).count(), 9);
    assert_eq!(expected.iter().filter(|s| s.id.ends_with(".Err")).count(), 8);
    assert_eq!(expected.iter().filter(|s| s.id.ends_with(".as_ref")).count(), 6);
    assert_eq!(expected.iter().filter(|s| s.id.ends_with(".as_mut")).count(), 1);
    assert_eq!(expected.iter().filter(|s| s.id.ends_with(".helper.Some")).count(), 7);
    assert_eq!(expected.iter().filter(|s| s.id.ends_with(".helper.None")).count(), 7);
    let mut initial = [0u128; 4];
    let mut complete = [0u128; 4];
    for x in &rows[..5] { accumulate(&mut initial, *x); }
    for x in &rows[5..] { accumulate(&mut complete, *x); }
    let mut imports = BTreeSet::new();
    for (index, id) in ["SP00", "SP01", "SP02", "SP03", "SP04", "SP05", "SP06", "SP07", "SP08", "SP09", "SP10", "SP11"].into_iter().enumerate() {
        assert!(imports.insert(id));
        let independent=owner::stage_t_spend_oracle();let x=&independent.rows[index];
        assert_eq!((x.id,x.payer,x.multiplicity),(id,"COMPLETE",1));
        let actual=super::IMPORTS[index];assert_eq!(actual.0,id);
        assert_eq!([actual.1.0 as u128,actual.1.1 as u128,actual.1.2 as u128,actual.1.3 as u128],x.kvps);
        accumulate(&mut complete, x.kvps);
    }
    assert_eq!(imports.len(), 12);
    assert_eq!(lanes(super::INITIAL), initial);
    assert_eq!(lanes(super::COMPLETE), complete);
    assert_eq!(super::INITIAL_WORK as u128, initial[0] + initial[1] + initial[2]);
    assert_eq!(super::COMPLETE_WORK as u128, complete[0] + complete[1] + complete[2]);
    assert!(initial[2] > initial[3]);
    assert!(complete[2] > complete[3]);
}

#[test]
fn all_refusal_prefixes_mapper_success_and_phase_endpoint_register() {
    let oracle = literal(&super::super::successor_error);
    let actual = super::sites(&super::super::successor_error);
    // Explicit path register: no backing owner is ever retired by this leaf.
    let paths: [(&str, &[&str], bool, bool); 10] = [
        ("phase", &[], false, false),
        ("header", &[], false, false),
        ("experiment", &["H"], false, false),
        ("admission", &["H", "E"], false, false),
        ("source", &["H", "E", "J"], false, false),
        ("cover", &["H", "E", "J", "F"], false, false),
        ("terminal", &["H", "E", "J", "F", "C"], false, false),
        ("successor", &["H", "E", "J", "F", "C", "Q"], false, false),
        ("spend failure", &["H", "E", "J", "F", "C", "Q", "Y"], true, false),
        ("success", &["H", "E", "J", "F", "C", "Q", "Y"], true, true),
    ];
    for (path, (name, locals, spend, success)) in paths.into_iter().enumerate() {
        let bit = 1 << path;
        let mut expected_endpoints = BTreeSet::new();
        let mut got_endpoints = BTreeSet::new();
        let mut expected_ledger = [[0u128; 4]; 2];
        let mut actual_ledger = [[0u128; 4]; 2];
        for want in &oracle {
            let funding = usize::from(want.group >= 5);
            if want.paths & bit != 0 { accumulate(&mut expected_ledger[funding], want.value); }
            for (i, (_, en, z, mask)) in want.cells.iter().enumerate() {
                if mask & bit != 0 {
                    assert!(expected_endpoints.insert((want.id, roles(want.kind)[i], i)));
                    accumulate(&mut expected_ledger[funding],
                        [1, u128::from(*en), 2 * z.size() as u128, z.size() as u128]);
                }
            }
        }
        for got in actual {
            let funding = usize::from(got.group >= 5);
            if got.paths & bit != 0 { accumulate(&mut actual_ledger[funding], lanes(got.control)); }
            for i in 0..got.count {
                if got.cells[i].paths & bit != 0 {
                    assert!(got_endpoints.insert((got.id, roles(got.kind)[i], i)));
                    let x = got.cells[i];
                    accumulate(&mut actual_ledger[funding], [1, u128::from(x.enumeration),
                        2 * x.z_abi[0] as u128, x.z_abi[0] as u128]);
                }
            }
        }
        assert_eq!(got_endpoints, expected_endpoints, "{name}");
        assert_eq!(actual_ledger, expected_ledger, "{name}: funding-separated path ledger");
        let selected = |id: &str| oracle.iter().any(|s| s.id == id && s.paths & bit != 0);
        let formed: Vec<_> = ["H", "E", "J", "F", "C", "Q", "Y"].into_iter()
            .filter(|slot| selected(&format!("I3.{slot}.local"))).collect();
        assert_eq!(formed, locals, "{name}");
        for (index, slot) in ["H", "E", "J", "F", "C", "Q", "Y"].into_iter().enumerate() {
            assert_eq!(selected(&format!("I3.{slot}.pattern")), locals.contains(&slot), "{name}");
            assert_eq!(selected(&format!("I3.{slot}.loan")), path >= index + 1, "{name}");
            assert_eq!(selected(&format!("I3.{slot}.match")), path >= index + 1, "{name}");
            assert_eq!(selected(&format!("I3.{slot}.helper.Some")), path > index + 1, "{name}");
            assert_eq!(selected(&format!("I3.{slot}.helper.None")), path == index + 1, "{name}");
        }
        assert_eq!(selected("C2.item"), spend, "{name}");
        for id in ["C2.invoke", "C2.forward", "C2.helper.input", "C2.helper.Binding", "C2.adapter.err_result", "C2.refusal.return"] {
            assert_eq!(selected(id), path == 8, "{name}: {id}");
        }
        for id in ["C3.Finished", "C3.phase.store", "C3.phase.old", "C3.unit", "C3.Ok", "C2.adapter.ok_result"] {
            assert_eq!(selected(id), success, "{name}: {id}");
        }
        let refusals = oracle.iter().filter(|s| s.id.ends_with(".Err") && s.paths & bit != 0).count();
        assert_eq!(refusals, usize::from(path < 8), "{name}");
        assert_eq!(expected_endpoints.contains(&("C2.question", "residual", 1)), path == 8);
        assert_eq!(expected_endpoints.contains(&("C2.question", "success", 2)), success);
        assert_eq!(expected_endpoints.contains(&("C3.phase.old", "replaced", 0)), success);
        // O moves across adapter -> FnOnce -> direct helper, then retires once
        // as helper's actual parameter; other logical tuple endpoints are not
        // additional deep payload drops. Success never calls mapper.
        assert_eq!(expected_endpoints.contains(&("C2.helper.input", "parameter", 0)), path == 8);
        assert!(got_endpoints.iter().all(|(id, _, _)| !id.contains("backing")));
    }
    assert_eq!(super::OPEN_BACKING, ["T13.I4.header", "T13.I5.experiment/S",
        "T13.C3.token/root/charge", "T13.I5.final-resident-phase"]);
    assert_eq!(super::ALIASES, [
        ("T10.finish.boundary", "T11.I1"), ("T11.C1", "SP00"),
        ("T13.I6", "T11.I1/I2/I4/I5"), ("T13.I5.old-phase", "C3.phase.old"),
        ("T13.C4", "SP11"), ("T11.C1.reborrows", "SP00.self/admission/source.loan -> SP11"),
    ]);
}

#[test]
fn same_item_padded_tuple_and_seven_reference_family_abi() {
    fn layout<T>() -> [usize; 2] { [size_of::<T>(), align_of::<T>()] }
    fn inspect<F: FnOnce(InputError) -> OutputError>(item: &F) {
        assert_eq!(super::MAPPER_ABI, [
            [size_of_val(item), align_of_val(item)],
            layout::<(Result<(), InputError>, F)>(), layout::<(F, (InputError,))>(),
            layout::<(InputError,)>(), layout::<OutputError>()]);
        assert_eq!(super::MAPPER_ABI[0], [0, 1]);
        assert_ne!(size_of::<&F>(), size_of::<F>());
        assert!(std::any::type_name::<F>().ends_with("stage_t::successor_error"));
        // These are full padded tuple layouts, never a sum of field widths.
        assert_eq!(super::MAPPER_ABI[1], layout::<(Result<(), InputError>, F)>());
        assert_eq!(super::MAPPER_ABI[2], layout::<(F, (InputError,))>());
    }
    inspect(&super::super::successor_error);
    assert_eq!(super::FINISH_ABI, layout::<(&mut StageTOwner,)>());
    assert_eq!(super::FINISH_ABI, super::super::abi::FINISH_ARGS);
    assert_eq!(super::SPEND_ABI, layout::<(&mut Token, &Admission, &Source)>());
    assert_eq!(super::PHASE_ABI, layout::<StageTPhase>());
    assert_eq!(super::PHASE_ABI, super::super::abi::T_FIELD_LAYOUTS[3]);
    macro_rules! family {
        ($index:expr, $t:ty) => { assert_eq!(super::FAMILIES[$index], [
            layout::<Option<$t>>(), layout::<&Option<$t>>(), layout::<&mut Option<$t>>(),
            layout::<&$t>(), layout::<&mut $t>(), layout::<Option<&$t>>(),
            layout::<Option<&mut $t>>(), layout::<(&Option<$t>,)>(),
            layout::<(&mut Option<$t>,)>(), layout::<$t>()]); };
    }
    family!(0, Header); family!(1, Experiment); family!(2, Admission);
    family!(3, Source); family!(4, Cover); family!(5, Terminal); family!(6, Token);
    for (index, existing) in [(0, super::super::abi::H_ENDPOINTS),
        (1, super::super::abi::EXPERIMENT_ENDPOINTS), (2, super::super::abi::ADMISSION_ENDPOINTS),
        (4, super::super::abi::COVER_ENDPOINTS), (5, super::super::abi::CHARGE_ENDPOINTS)] {
        assert_eq!(super::FAMILIES[index][0], existing[1]);
        assert_eq!(super::FAMILIES[index][3], existing[2]);
        assert_eq!(super::FAMILIES[index][4], existing[3]);
        assert_eq!(super::FAMILIES[index][5], existing[4]);
        assert_eq!(super::FAMILIES[index][6], existing[5]);
    }
}

#[test]
fn sp00_reborrows_and_sp11_endpoints_are_imported_not_recreated() {
    // Frozen SP00's C + three B loans + return traffic, reconstructed without
    // calling any SP helper. SP's own independent oracle covers its interior.
    let a = bytes::<(&mut Token, &Admission, &Source)>();
    let r = bytes::<Result<(), InputError>>();
    let loans = bytes::<&mut Token>() + bytes::<&Admission>() + bytes::<&Source>();
    let want = [1, 4, 2 * (a + r) + 2 * loans + 2 * r, 2 * (a + r) + 2 * loans];
    let sp = owner::STAGE_T_SPEND_DESCRIPTOR_ROWS[0];
    assert_eq!([sp.0 as u128, sp.1 as u128, sp.2 as u128, sp.3 as u128], want);
    // Ten SP00 endpoints: four call tuple/result cells, two per reborrow.
    // They are a subset of SP11, not an extra local Z ledger.
    let sp00_z = [
        Layout::new::<&mut (&mut Token, &Admission, &Source)>(),
        Layout::new::<&mut (&mut Token, &Admission, &Source)>(),
        Layout::new::<&mut Result<(), InputError>>(), Layout::new::<&mut Result<(), InputError>>(),
        Layout::new::<&mut &mut Token>(), Layout::new::<&mut &mut Token>(),
        Layout::new::<&mut &Admission>(), Layout::new::<&mut &Admission>(),
        Layout::new::<&mut &Source>(), Layout::new::<&mut &Source>(),
    ];
    let stock: u128 = sp00_z.iter().map(|z| z.size() as u128).sum();
    let cleanup = owner::STAGE_T_SPEND_DESCRIPTOR_ROWS[11];
    assert!(cleanup.0 >= 10 && cleanup.1 >= 2);
    assert!(cleanup.2 as u128 >= 2 * stock && cleanup.3 as u128 >= stock);
    assert_eq!(lanes(super::LOCAL_ROWS[5]), [0; 4]);
    assert!(literal(&super::super::successor_error).iter().all(|s| !s.id.starts_with("C1.")));
}

#[test]
fn checked_work_and_each_lane_reject_overflow() {
    for (a, b) in [
        (super::Row { k: u64::MAX, v: 0, p: 0, s: 0 }, super::Row { k: 1, v: 0, p: 0, s: 0 }),
        (super::Row { k: 0, v: u64::MAX, p: 0, s: 0 }, super::Row { k: 0, v: 1, p: 0, s: 0 }),
        (super::Row { k: 0, v: 0, p: u64::MAX, s: 0 }, super::Row { k: 0, v: 0, p: 1, s: 0 }),
        (super::Row { k: 0, v: 0, p: 0, s: usize::MAX }, super::Row { k: 0, v: 0, p: 0, s: 1 }),
    ] { assert!(std::panic::catch_unwind(|| super::add(a, b)).is_err()); }
    for value in [super::Row { k: u64::MAX, v: 1, p: 0, s: 0 },
        super::Row { k: 0, v: u64::MAX, p: 1, s: 0 }] {
        assert!(std::panic::catch_unwind(|| super::work(value)).is_err());
    }
    assert!(std::panic::catch_unwind(|| owner::fixed_add(usize::MAX, 1)).is_err());
    assert!(std::panic::catch_unwind(|| owner::fixed_mul(usize::MAX, 2)).is_err());
}
