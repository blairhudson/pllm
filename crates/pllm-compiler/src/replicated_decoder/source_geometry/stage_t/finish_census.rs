//! Disconnected finisher's literal logical union. Not a fee, reservation,
//! physical stack bound or sponsorship proof. All I cells and their endpoints
//! require INITIAL before entry; COMPLETE cannot retroactively sponsor them.
//! Caller references retire here; header/experiment/S/token backing owners do
//! not. T13 is an alias index, never an additional blanket drop sum.
use super::*;
use original_source::{fixed_add, fixed_mul, fixed_sum, fixed_u64,
    EarlyRequestCover, FundedRequestSource, PrepaidSuccessor, SourceAdmission};
use std::convert::Infallible;
use std::mem::{align_of, size_of};
use std::ops::ControlFlow;

type H = RawHeaderStage;
type E = OwnedCharged<json::ImportedValue>;
type J = SourceAdmission;
type Source = FundedRequestSource;
type Cover = EarlyRequestCover;
type Terminal = OwnedExternalCharge;
type Y = PrepaidSuccessor;
type O = original_source::Error;
type D = Error;
type Res = Result<(), D>;
type Residual = Result<Infallible, D>;
type Flow = ControlFlow<Residual, ()>;
type FinishArgs = (&'static mut StageTOwner,);
type SpendArgs = (&'static mut Y, &'static J, &'static Source);

const fn layout<T>() -> [usize; 2] { [size_of::<T>(), align_of::<T>()] }
const fn mapper_abi<F>(_: &F) -> [[usize; 2]; 5]
where F: FnOnce(O) -> D,
{
    [layout::<F>(), layout::<(Result<(), O>, F)>(),
        layout::<(F, (O,))>(), layout::<(O,)>(), layout::<D>()]
}
const MAPPER_ABI: [[usize; 2]; 5] = mapper_abi(&super::successor_error);
const FINISH_ABI: [usize; 2] = layout::<FinishArgs>();
const SPEND_ABI: [usize; 2] = layout::<SpendArgs>();
const PHASE_ABI: [usize; 2] = layout::<StageTPhase>();
const fn family<T>() -> [[usize; 2]; 10] {
    [layout::<Option<T>>(), layout::<&Option<T>>(), layout::<&mut Option<T>>(),
        layout::<&T>(), layout::<&mut T>(), layout::<Option<&T>>(),
        layout::<Option<&mut T>>(), layout::<(&Option<T>,)>(),
        layout::<(&mut Option<T>,)>(), layout::<T>()]
}
const FAMILIES: [[[usize; 2]; 10]; 7] = [family::<H>(), family::<E>(),
    family::<J>(), family::<Source>(), family::<Cover>(), family::<Terminal>(), family::<Y>()];

// Eight early refusals, spend refusal, success. These are path selectors, not
// runtime values/fixtures. Unwinding never retires backing owners through &mut T.
const SPEND_FAILURE: u16 = 1 << 8;
const SUCCESS: u16 = 1 << 9;
const CALL: u16 = SPEND_FAILURE | SUCCESS;
const ALL: u16 = (1 << 10) - 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Row { k: u64, v: u64, p: u64, s: usize }
const fn row(k: usize, v: usize, p: usize, s: usize) -> Row {
    Row { k: fixed_u64(k), v: fixed_u64(v), p: fixed_u64(p), s }
}
const ZERO: Row = row(0, 0, 0, 0);
const fn add(a: Row, b: Row) -> Row {
    Row {
        k: match a.k.checked_add(b.k) { Some(n) => n, None => panic!("finish K overflow") },
        v: match a.v.checked_add(b.v) { Some(n) => n, None => panic!("finish V overflow") },
        p: match a.p.checked_add(b.p) { Some(n) => n, None => panic!("finish P overflow") },
        s: fixed_add(a.s, b.s),
    }
}
const fn work(a: Row) -> u64 {
    let kv = match a.k.checked_add(a.v) { Some(n) => n, None => panic!("finish work overflow") };
    match kv.checked_add(a.p) { Some(n) => n, None => panic!("finish work overflow") }
}
#[derive(Clone, Copy, Debug)]
struct Cell { abi: [usize; 2], z_abi: [usize; 2], enumeration: bool, paths: u16 }
const EMPTY: Cell = Cell { abi: [0, 1], z_abi: [0, 1], enumeration: false, paths: 0 };
const fn cell<T>(enumeration: bool, paths: u16) -> Cell {
    Cell { abi: layout::<T>(), z_abi: layout::<&mut T>(), enumeration, paths }
}
#[derive(Clone, Copy, Debug)]
struct Site {
    id: &'static str,
    group: usize,
    kind: &'static str,
    control: Row,
    cells: [Cell; 4],
    count: usize,
    paths: u16,
}
// Groups 0..4 = T11.I1..I5; 5..8 = T11.C1..C4. C1 has NO
// local primitive: its sole row is imported SP00, including all three reborrows.
const GROUP_IDS: [&str; 9] = ["T11.I1", "T11.I2", "T11.I3", "T11.I4", "T11.I5",
    "T11.C1", "T11.C2", "T11.C3", "T11.C4"];
const fn site(id: &'static str, group: usize, kind: &'static str, control: Row,
    cells: [Cell; 4], count: usize, paths: u16) -> Site
{
    Site { id, group, kind, control, cells, count, paths }
}
const fn c<A, T>(id: &'static str, g: usize, en: bool, paths: u16) -> Site {
    let bytes = fixed_mul(2, fixed_add(size_of::<A>(), size_of::<T>()));
    site(id, g, "C", row(1, 1, bytes, bytes), [cell::<A>(false, paths),
        cell::<A>(false, paths), cell::<T>(en, paths), cell::<T>(en, paths)], 4, paths)
}
const fn b<T>(id: &'static str, g: usize, en: bool, paths: u16) -> Site {
    let bytes = fixed_mul(2, size_of::<T>());
    site(id, g, "B", row(0, 1, bytes, bytes),
        [cell::<T>(en, paths), cell::<T>(en, paths), EMPTY, EMPTY], 2, paths)
}
const fn h<T>(id: &'static str, g: usize, en: bool, paths: u16) -> Site {
    site(id, g, "H", row(0, 1, fixed_add(size_of::<T>(), fixed_mul(2, size_of::<bool>())),
        fixed_add(size_of::<T>(), size_of::<bool>())),
        [cell::<T>(en, paths), cell::<bool>(false, paths), EMPTY, EMPTY], 2, paths)
}
const fn traffic<T>(id: &'static str, g: usize, n: usize, events: usize, paths: u16) -> Site {
    site(id, g, "traffic", row(0, events, fixed_mul(n, size_of::<T>()), 0), [EMPTY; 4], 0, paths)
}
const fn question() -> Site {
    site("C2.question", 6, "Q", row(0, 2,
        fixed_sum(&[size_of::<Res>(), fixed_mul(2, size_of::<Flow>()), size_of::<()>(),
            fixed_mul(2, size_of::<Residual>()), size_of::<D>()]),
        fixed_sum(&[size_of::<Flow>(), size_of::<Residual>(), size_of::<()>(), size_of::<D>()])),
        [cell::<Flow>(true, CALL), cell::<Residual>(true, SPEND_FAILURE),
            cell::<()>(false, SUCCESS), cell::<D>(true, SPEND_FAILURE)], 4, CALL)
}

// Literal lexical sites. Shared/mutable Option helper bodies each expand their
// borrowed discriminant boundary and Some/None construction, not backing X.
// Pattern binding and outer let binding remain separate. No phantom Local or
// owned owner/Option<X> temporary is introduced by these borrow expansions.
const fn sites<F>(_: &F) -> [Site; 121]
where F: FnOnce(O) -> D,
{
    [
        c::<FinishArgs, Res>("I1.call", 0, true, ALL),
        b::<&mut StageTOwner>("I1.self.loan", 0, false, ALL),
        traffic::<Res>("I1.return", 0, 2, 0, ALL),

        traffic::<StageTPhase>("I2.phase.read", 1, 1, 0, ALL),
        h::<StageTPhase>("I2.matches", 1, true, ALL),
        traffic::<bool>("I2.not.read", 1, 1, 1, ALL),
        b::<bool>("I2.not", 1, false, ALL),
        h::<bool>("I2.if", 1, false, ALL),
        b::<D>("I2.Binding", 1, true, 1),
        b::<Res>("I2.Err", 1, true, 1),
        traffic::<Res>("I2.return", 1, 2, 0, 1),

        b::<&Option<H>>("I3.H.loan", 2, false, 1022),
        c::<(&Option<H>,), Option<&H>>("I3.H.as_ref", 2, true, 1022),
        h::<&Option<H>>("I3.H.helper.match", 2, false, 1022),
        b::<&H>("I3.H.helper.project", 2, false, 1020),
        b::<Option<&H>>("I3.H.helper.Some", 2, true, 1020),
        b::<Option<&H>>("I3.H.helper.None", 2, true, 2),
        traffic::<Option<&H>>("I3.H.helper.return", 2, 2, 0, 1022),
        h::<Option<&H>>("I3.H.match", 2, true, 1022),
        b::<&H>("I3.H.pattern", 2, false, 1020),
        b::<&H>("I3.H.local", 2, false, 1020),
        b::<D>("I4.H.Binding", 3, true, 2),
        b::<Res>("I4.H.Err", 3, true, 2),
        traffic::<Res>("I4.H.return", 3, 2, 0, 2),

        b::<&Option<E>>("I3.E.loan", 2, false, 1020),
        c::<(&Option<E>,), Option<&E>>("I3.E.as_ref", 2, true, 1020),
        h::<&Option<E>>("I3.E.helper.match", 2, false, 1020),
        b::<&E>("I3.E.helper.project", 2, false, 1016),
        b::<Option<&E>>("I3.E.helper.Some", 2, true, 1016),
        b::<Option<&E>>("I3.E.helper.None", 2, true, 4),
        traffic::<Option<&E>>("I3.E.helper.return", 2, 2, 0, 1020),
        h::<Option<&E>>("I3.E.match", 2, true, 1020),
        b::<&E>("I3.E.pattern", 2, false, 1016),
        b::<&E>("I3.E.local", 2, false, 1016),
        b::<D>("I4.E.Binding", 3, true, 4),
        b::<Res>("I4.E.Err", 3, true, 4),
        traffic::<Res>("I4.E.return", 3, 2, 0, 4),

        b::<&Option<J>>("I3.J.loan", 2, false, 1016),
        c::<(&Option<J>,), Option<&J>>("I3.J.as_ref", 2, true, 1016),
        h::<&Option<J>>("I3.J.helper.match", 2, false, 1016),
        b::<&J>("I3.J.helper.project", 2, false, 1008),
        b::<Option<&J>>("I3.J.helper.Some", 2, true, 1008),
        b::<Option<&J>>("I3.J.helper.None", 2, true, 8),
        traffic::<Option<&J>>("I3.J.helper.return", 2, 2, 0, 1016),
        h::<Option<&J>>("I3.J.match", 2, true, 1016),
        b::<&J>("I3.J.pattern", 2, false, 1008),
        b::<&J>("I3.J.local", 2, false, 1008),
        b::<D>("I4.J.Binding", 3, true, 8),
        b::<Res>("I4.J.Err", 3, true, 8),
        traffic::<Res>("I4.J.return", 3, 2, 0, 8),

        b::<&Option<Source>>("I3.F.loan", 2, false, 1008),
        c::<(&Option<Source>,), Option<&Source>>("I3.F.as_ref", 2, true, 1008),
        h::<&Option<Source>>("I3.F.helper.match", 2, false, 1008),
        b::<&Source>("I3.F.helper.project", 2, false, 992),
        b::<Option<&Source>>("I3.F.helper.Some", 2, true, 992),
        b::<Option<&Source>>("I3.F.helper.None", 2, true, 16),
        traffic::<Option<&Source>>("I3.F.helper.return", 2, 2, 0, 1008),
        h::<Option<&Source>>("I3.F.match", 2, true, 1008),
        b::<&Source>("I3.F.pattern", 2, false, 992),
        b::<&Source>("I3.F.local", 2, false, 992),
        b::<D>("I4.F.Binding", 3, true, 16),
        b::<Res>("I4.F.Err", 3, true, 16),
        traffic::<Res>("I4.F.return", 3, 2, 0, 16),

        b::<&Option<Cover>>("I3.C.loan", 2, false, 992),
        c::<(&Option<Cover>,), Option<&Cover>>("I3.C.as_ref", 2, true, 992),
        h::<&Option<Cover>>("I3.C.helper.match", 2, false, 992),
        b::<&Cover>("I3.C.helper.project", 2, false, 960),
        b::<Option<&Cover>>("I3.C.helper.Some", 2, true, 960),
        b::<Option<&Cover>>("I3.C.helper.None", 2, true, 32),
        traffic::<Option<&Cover>>("I3.C.helper.return", 2, 2, 0, 992),
        h::<Option<&Cover>>("I3.C.match", 2, true, 992),
        b::<&Cover>("I3.C.pattern", 2, false, 960),
        b::<&Cover>("I3.C.local", 2, false, 960),
        b::<D>("I4.C.Binding", 3, true, 32),
        b::<Res>("I4.C.Err", 3, true, 32),
        traffic::<Res>("I4.C.return", 3, 2, 0, 32),

        b::<&Option<Terminal>>("I3.Q.loan", 2, false, 960),
        c::<(&Option<Terminal>,), Option<&Terminal>>("I3.Q.as_ref", 2, true, 960),
        h::<&Option<Terminal>>("I3.Q.helper.match", 2, false, 960),
        b::<&Terminal>("I3.Q.helper.project", 2, false, 896),
        b::<Option<&Terminal>>("I3.Q.helper.Some", 2, true, 896),
        b::<Option<&Terminal>>("I3.Q.helper.None", 2, true, 64),
        traffic::<Option<&Terminal>>("I3.Q.helper.return", 2, 2, 0, 960),
        h::<Option<&Terminal>>("I3.Q.match", 2, true, 960),
        b::<&Terminal>("I3.Q.pattern", 2, false, 896),
        b::<&Terminal>("I3.Q.local", 2, false, 896),
        b::<D>("I4.Q.Binding", 3, true, 64),
        b::<Res>("I4.Q.Err", 3, true, 64),
        traffic::<Res>("I4.Q.return", 3, 2, 0, 64),

        b::<&mut Option<Y>>("I3.Y.loan", 2, false, 896),
        c::<(&mut Option<Y>,), Option<&mut Y>>("I3.Y.as_mut", 2, true, 896),
        h::<&mut Option<Y>>("I3.Y.helper.match", 2, false, 896),
        b::<&mut Y>("I3.Y.helper.project", 2, false, CALL),
        b::<Option<&mut Y>>("I3.Y.helper.Some", 2, true, CALL),
        b::<Option<&mut Y>>("I3.Y.helper.None", 2, true, 128),
        traffic::<Option<&mut Y>>("I3.Y.helper.return", 2, 2, 0, 896),
        h::<Option<&mut Y>>("I3.Y.match", 2, true, 896),
        b::<&mut Y>("I3.Y.pattern", 2, false, CALL),
        b::<&mut Y>("I3.Y.local", 2, false, CALL),
        b::<D>("I4.Y.Binding", 3, true, 128),
        b::<Res>("I4.Y.Err", 3, true, 128),
        traffic::<Res>("I4.Y.return", 3, 2, 0, 128),

        site("C2.item", 6, "item", row(0, 1, size_of::<F>(), size_of::<F>()),
            [cell::<F>(false, CALL), EMPTY, EMPTY, EMPTY], 1, CALL),
        c::<(Result<(), O>, F), Res>("C2.adapter", 6, true, CALL),
        h::<Result<(), O>>("C2.adapter.match", 6, true, CALL),
        traffic::<()>("C2.adapter.ok", 6, 2, 0, SUCCESS),
        b::<Res>("C2.adapter.ok_result", 6, true, SUCCESS),
        traffic::<O>("C2.adapter.err", 6, 2, 0, SPEND_FAILURE),
        c::<(F, (O,)), D>("C2.invoke", 6, true, SPEND_FAILURE),
        c::<(O,), D>("C2.forward", 6, true, SPEND_FAILURE),
        // The helper's by-value wildcard parameter retires O here. Tuple
        // transfers above retire logical tuple cells, not this owned payload.
        site("C2.helper.input", 6, "owned", ZERO,
            [cell::<O>(true, SPEND_FAILURE), EMPTY, EMPTY, EMPTY], 1, SPEND_FAILURE),
        b::<D>("C2.helper.Binding", 6, true, SPEND_FAILURE),
        traffic::<D>("C2.helper.return", 6, 2, 0, SPEND_FAILURE),
        b::<Res>("C2.adapter.err_result", 6, true, SPEND_FAILURE),
        question(),
        traffic::<Res>("C2.refusal.return", 6, 2, 0, SPEND_FAILURE),

        // B's destination is the logical construction/transfer cell, not a
        // second final resident phase. Store moves it to inherited residence.
        b::<StageTPhase>("C3.Finished", 7, true, SUCCESS),
        traffic::<StageTPhase>("C3.phase.store", 7, 1, 0, SUCCESS),
        // Old resident scalar is not a newly constructed T or S. Its one
        // replacement endpoint aliases T13.I5; final resident phase is inherited.
        site("C3.phase.old", 7, "old", ZERO,
            [cell::<StageTPhase>(true, SUCCESS), EMPTY, EMPTY, EMPTY], 1, SUCCESS),
        b::<()>("C3.unit", 7, false, SUCCESS),
        b::<Res>("C3.Ok", 7, true, SUCCESS),
    ]
}

// Exactly one Z per (site, role, index). Groups are funding ownership, not
// runtime timing. I3 endpoints stay INITIAL even on spend refusal/success.
const fn endpoint_group(g: usize) -> usize {
    match g { 2 => 4, 6 | 7 => 8, _ => g }
}
const fn retirement(s: Site) -> Row {
    let mut out = ZERO;
    let mut i = 0;
    while i < s.count {
        let x = s.cells[i];
        out = add(out, row(1, if x.enumeration { 1 } else { 0 },
            fixed_mul(2, x.z_abi[0]), x.z_abi[0]));
        i = fixed_add(i, 1);
    }
    out
}
const IMPORTS: [(&str, (u64, u64, u64, usize)); 12] = [
    ("SP00", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[0]),
    ("SP01", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[1]),
    ("SP02", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[2]),
    ("SP03", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[3]),
    ("SP04", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[4]),
    ("SP05", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[5]),
    ("SP06", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[6]),
    ("SP07", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[7]),
    ("SP08", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[8]),
    ("SP09", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[9]),
    ("SP10", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[10]),
    ("SP11", original_source::STAGE_T_SPEND_DESCRIPTOR_ROWS[11]),
];
const fn imported(x: (u64, u64, u64, usize)) -> Row { Row { k: x.0, v: x.1, p: x.2, s: x.3 } }
const fn local_rows<F>(mapper: &F) -> [Row; 9]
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
const LOCAL_ROWS: [Row; 9] = local_rows(&super::successor_error);
const fn initial() -> Row {
    let mut out = ZERO;
    let mut i = 0;
    while i < 5 { out = add(out, LOCAL_ROWS[i]); i = fixed_add(i, 1); }
    out
}
const fn complete() -> Row {
    let mut out = ZERO;
    let mut i = 5;
    while i < 9 { out = add(out, LOCAL_ROWS[i]); i = fixed_add(i, 1); }
    i = 0;
    while i < 12 { out = add(out, imported(IMPORTS[i].1)); i = fixed_add(i, 1); }
    out
}
const INITIAL: Row = initial();
const COMPLETE: Row = complete();
const INITIAL_WORK: u64 = work(INITIAL);
const COMPLETE_WORK: u64 = work(COMPLETE);

// Aliases only: no arithmetic contribution. Unlisted T13 producer/mint rows
// remain outside this leaf; these backing obligations remain OPEN, not zero.
const ALIASES: [(&str, &str); 6] = [
    ("T10.finish.boundary", "T11.I1"), ("T11.C1", "SP00"),
    ("T13.I6", "T11.I1/I2/I4/I5"), ("T13.I5.old-phase", "C3.phase.old"),
    ("T13.C4", "SP11"), ("T11.C1.reborrows", "SP00.self/admission/source.loan -> SP11"),
];
const OPEN_BACKING: [&str; 4] = ["T13.I4.header", "T13.I5.experiment/S",
    "T13.C3.token/root/charge", "T13.I5.final-resident-phase"];

// One complete value-only adapter. No second spend fold, source-row changes,
// runtime call, new fee or claim that the open resident backing is covered.
const fn composition_rows() -> [super::whole_composition::OwnedRow; 21] {
    use super::whole_composition::{OwnedRow, Payer, SiteId};
    let mut out = [OwnedRow { id: SiteId::FinishInitial(1), payer: Payer::Initial,
        row: (0, 0, 0, 0) }; 21];
    let mut i = 0;
    while i < 9 {
        let r = LOCAL_ROWS[i];
        out[i] = OwnedRow {
            id: if i < 5 { SiteId::FinishInitial((i + 1) as u8) }
                else { SiteId::FinishLocalComplete((i - 4) as u8) },
            payer: if i < 5 { Payer::Initial } else { Payer::Complete },
            row: (r.k, r.v, r.p, r.s),
        };
        i += 1;
    }
    i = 0;
    while i < 12 {
        out[9 + i] = OwnedRow { id: SiteId::Spend(i as u8),
            payer: Payer::Complete, row: IMPORTS[i].1 };
        i += 1;
    }
    out
}
const COMPOSITION_ROWS: [super::whole_composition::OwnedRow; 21] = composition_rows();
const COMPOSITION_ALIASES: [super::whole_composition::Alias; 6] = {
    use super::whole_composition::{Alias, SiteId::*};
    [Alias { id: T10FinishBoundary, owners: &[FinishInitial(1)] },
        Alias { id: T11C1, owners: &[Spend(0)] },
        Alias { id: T13I6, owners: &[FinishInitial(1), FinishInitial(2), FinishInitial(4), FinishInitial(5)] },
        // The old-phase Z is already in local endpoint group C4, not a new row.
        Alias { id: T13OldPhase, owners: &[FinishLocalComplete(4)] },
        Alias { id: T13C4, owners: &[Spend(11)] },
        Alias { id: T11Reborrows, owners: &[Spend(0), Spend(11)] }]
};
const COMPOSITION_OBLIGATIONS: [super::whole_composition::OwnerObligation; 4] = {
    use super::whole_composition::{OwnerId::*, OwnerObligation, Payer::*, SiteId::*};
    [OwnerObligation { owner: FinishBorrowedInitial, acquisition: FinishInitial(3),
        retirement: FinishInitial(5), payer: Initial },
        OwnerObligation { owner: FinishMappedError, acquisition: FinishLocalComplete(2),
            retirement: FinishLocalComplete(4), payer: Complete },
        OwnerObligation { owner: FinishPhaseReplacement, acquisition: FinishLocalComplete(3),
            retirement: FinishLocalComplete(4), payer: Complete },
        OwnerObligation { owner: SpendLocals, acquisition: Spend(0), retirement: Spend(11), payer: Complete }]
};
const COMPOSITION_OPEN_BACKING: [super::whole_composition::OwnerId; 5] = {
    use super::whole_composition::OwnerId::*;
    [FinalHeader, FinalExperiment, FinalSAdmissionSourceBeforeCoverTerminal,
        FinalTokenRootBeforeCharge, FinalPhase]
};
pub(super) const fn whole_composition_descriptor() -> super::whole_composition::ClosedBlock<'static> {
    super::whole_composition::ClosedBlock { rows: &COMPOSITION_ROWS,
        aliases: &COMPOSITION_ALIASES, obligations: &COMPOSITION_OBLIGATIONS,
        open_backing: &COMPOSITION_OPEN_BACKING }
}

#[cfg(test)]
#[path = "finish_census/tests.rs"]
pub(super) mod tests;
