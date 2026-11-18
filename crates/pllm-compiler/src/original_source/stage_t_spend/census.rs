//! Inactive, literal typed occurrence census. Not a fee, reservation, physical
//! lock bound, or executable witness. SP11 retires logical cells, not their
//! moved backing owners; guard custody is a separate alternative-path fact.
use super::super::{
    fixed_add, fixed_mul, fixed_sum, fixed_u64, Budget, Configured, Context,
    Error, FixedControl, FundedRequestSource, Ledger, OwnedCharged,
    OwnedExternalCharge, PrepaidSuccessor, RequestContinuationGrant, SourceAdmission,
};
use std::convert::Infallible;
use std::mem::{align_of, size_of};
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

type Y = PrepaidSuccessor;
type J = SourceAdmission;
type Source = FundedRequestSource;
type R = RequestContinuationGrant;
type OC = OwnedCharged<Context>;
type Root = Arc<OC>;
type Charge = OwnedExternalCharge;
type V = OwnedCharged<Configured>;
type AB = Arc<Budget>;
type Mx = Mutex<Ledger>;
type Guard = MutexGuard<'static, Ledger>;
type Poison = PoisonError<Guard>;
type Res<T> = Result<T, Error>;
type Residual = Result<Infallible, Error>;
type Flow<T> = ControlFlow<Residual, T>;

const fn abi<T>() -> [usize; 2] { [size_of::<T>(), align_of::<T>()] }

const fn mapper_abi<F>(_: &F) -> [[usize; 2]; 5]
where F: FnOnce(Poison) -> Error,
{
    [abi::<F>(), abi::<(Result<Guard, Poison>, F)>(),
        abi::<(F, (Poison,))>(), abi::<(Poison,)>(), abi::<Error>()]
}

// Both paths name precisely the same definition. No fn-pointer coercion.
const MAPPER_ABI: [[usize; 2]; 5] = mapper_abi(&super::poisoned_ledger);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Cell { layout: [usize; 2], retirement_layout: [usize; 2], enumeration: bool }
const VACANT: Cell = Cell { layout: [0, 1], retirement_layout: [0, 1], enumeration: false };
const fn cell<T>(enumeration: bool) -> Cell {
    Cell { layout: abi::<T>(), retirement_layout: abi::<&mut T>(), enumeration }
}

#[derive(Clone, Copy, Debug)]
struct Site {
    id: &'static str,
    group: usize,
    control: FixedControl,
    // Endpoint identity is (id, primitive role, index). Unused array tail is NOT
    // a cell. Roles: C actual/formal/producer/return; B operand/destination;
    // H scrutinee/discriminant; Q flow/residual/success/error; item operand.
    kind: &'static str,
    cells: [Cell; 4],
    count: usize,
}

const fn row(k: usize, v: usize, p: usize, s: usize) -> FixedControl {
    FixedControl { k: fixed_u64(k), v: fixed_u64(v), p: fixed_u64(p), s }
}
const fn sum(rows: &[FixedControl]) -> FixedControl {
    let mut out = row(0, 0, 0, 0);
    let mut i = 0;
    while i < rows.len() {
        out.k = match out.k.checked_add(rows[i].k) {
            Some(n) => n, None => panic!("spend census K overflow"),
        };
        out.v = match out.v.checked_add(rows[i].v) {
            Some(n) => n, None => panic!("spend census V overflow"),
        };
        out.p = match out.p.checked_add(rows[i].p) {
            Some(n) => n, None => panic!("spend census P overflow"),
        };
        out.s = fixed_add(out.s, rows[i].s);
        i = fixed_add(i, 1);
    }
    out
}
const fn site(id: &'static str, group: usize, kind: &'static str,
    control: FixedControl, cells: [Cell; 4], count: usize) -> Site
{
    Site { id, group, kind, control, cells, count }
}
const fn c<A, T>(id: &'static str, group: usize, enumeration: bool) -> Site {
    let bytes = fixed_mul(2, fixed_add(size_of::<A>(), size_of::<T>()));
    site(id, group, "C", row(1, 1, bytes, bytes),
        [cell::<A>(false), cell::<A>(false), cell::<T>(enumeration), cell::<T>(enumeration)], 4)
}
const fn b<T>(id: &'static str, group: usize, enumeration: bool) -> Site {
    let bytes = fixed_mul(2, size_of::<T>());
    site(id, group, "B", row(0, 1, bytes, bytes),
        [cell::<T>(enumeration), cell::<T>(enumeration), VACANT, VACANT], 2)
}
const fn h<T>(id: &'static str, group: usize, enumeration: bool) -> Site {
    site(id, group, "H", row(0, 1,
        fixed_add(size_of::<T>(), fixed_mul(2, size_of::<bool>())),
        fixed_add(size_of::<T>(), size_of::<bool>())),
        [cell::<T>(enumeration), cell::<bool>(false), VACANT, VACANT], 2)
}
const fn q<T>(id: &'static str, group: usize) -> Site {
    site(id, group, "Q", row(0, 2,
        fixed_sum(&[size_of::<Res<T>>(), fixed_mul(2, size_of::<Flow<T>>()),
            size_of::<T>(), fixed_mul(2, size_of::<Residual>()), size_of::<Error>()]),
        fixed_sum(&[size_of::<Flow<T>>(), size_of::<Residual>(), size_of::<T>(), size_of::<Error>()])),
        [cell::<Flow<T>>(true), cell::<Residual>(true), cell::<T>(false), cell::<Error>(true)], 4)
}
// Existing-cell reads/forwarding have traffic, not a new nominal allocation.
const fn traffic<T>(id: &'static str, group: usize, transfers: usize, events: usize) -> Site {
    site(id, group, "traffic", row(0, events, fixed_mul(transfers, size_of::<T>()), 0),
        [VACANT; 4], 0)
}

// Each occurrence below is literal, including mutually exclusive return arms.
// Std bodies stop at the frozen logical leaves. Repository bodies are expanded
// under H04/H06/H07; no line-cover envelope or projection Row is used.
const fn sites<F>(_: &F) -> [Site; 132]
where F: FnOnce(Poison) -> Error,
{
    [
        c::<(&mut Y, &J, &Source), Res<()>>("SP00.call", 0, true),
        b::<&mut Y>("SP00.self.loan", 0, false),
        b::<&J>("SP00.admission.loan", 0, false),
        b::<&Source>("SP00.source.loan", 0, false),
        traffic::<Res<()>>("SP00.return", 0, 2, 0),

        b::<&mut bool>("SP01.spent.loan", 1, false),
        b::<bool>("SP01.true", 1, false),
        c::<(&mut bool, bool), bool>("SP01.replace", 1, false),
        traffic::<bool>("SP01.replace.old", 1, 1, 0),
        traffic::<bool>("SP01.replace.write", 1, 1, 0),
        traffic::<bool>("SP01.replace.return", 1, 2, 0),
        h::<bool>("SP01.if", 1, false),
        b::<Error>("SP01.Counter", 1, true),
        b::<Res<()>>("SP01.Err", 1, true),
        traffic::<Res<()>>("SP01.return", 1, 2, 0),

        b::<&Option<R>>("SP02.request.loan", 2, false),
        c::<(&Option<R>,), Option<&R>>("SP02.as_ref", 2, true),
        h::<Option<&R>>("SP02.match", 2, true),
        b::<&R>("SP02.pattern", 2, false),
        b::<&R>("SP02.grant", 2, false),
        b::<Error>("SP02.Counter", 2, true),
        b::<Res<()>>("SP02.Err", 2, true),
        traffic::<Res<()>>("SP02.return", 2, 2, 0),

        b::<&Root>("SP03a.token.loan", 3, false),
        b::<&Root>("SP03a.source.loan", 3, false),
        c::<(&Root, &Root), bool>("SP03a.ptr_eq", 3, false),
        traffic::<bool>("SP03a.not.read", 3, 1, 1),
        b::<bool>("SP03a.not", 3, false),
        h::<bool>("SP03a.if", 3, false),
        b::<Error>("SP03a.Counter", 3, true),
        b::<Res<()>>("SP03a.Err", 3, true),
        traffic::<Res<()>>("SP03a.return", 3, 2, 0),
        b::<&Root>("SP03b.grant.loan", 3, false),
        b::<&Root>("SP03b.source.loan", 3, false),
        c::<(&Root, &Root), bool>("SP03b.ptr_eq", 3, false),
        traffic::<bool>("SP03b.not.read", 3, 1, 1),
        b::<bool>("SP03b.not", 3, false),
        h::<bool>("SP03b.if", 3, false),
        b::<Error>("SP03b.Counter", 3, true),
        b::<Res<()>>("SP03b.Err", 3, true),
        traffic::<Res<()>>("SP03b.return", 3, 2, 0),
        b::<&Root>("SP03c.admission.loan", 3, false),
        b::<&Root>("SP03c.source.loan", 3, false),
        c::<(&Root, &Root), bool>("SP03c.ptr_eq", 3, false),
        traffic::<bool>("SP03c.not.read", 3, 1, 1),
        b::<bool>("SP03c.not", 3, false),
        h::<bool>("SP03c.if", 3, false),
        b::<Error>("SP03c.Counter", 3, true),
        b::<Res<()>>("SP03c.Err", 3, true),
        traffic::<Res<()>>("SP03c.return", 3, 2, 0),

        b::<&Root>("SP04.root.loan", 4, false),
        c::<(&Root,), &OC>("SP04.root.deref", 4, false),
        c::<(&OC,), &Budget>("SP04.budget", 4, false),
        b::<&Charge>("SP04.charge.loan", 4, false),
        c::<(&Charge, &Budget), bool>("SP04.is_for", 4, false),
        traffic::<bool>("SP04.not.read", 4, 1, 1),
        b::<bool>("SP04.not", 4, false),
        h::<bool>("SP04.if", 4, false),
        b::<Error>("SP04.Counter", 4, true),
        b::<Res<()>>("SP04.Err", 4, true),
        traffic::<Res<()>>("SP04.return", 4, 2, 0),
        b::<&Charge>("H04.OC-budget.charge.loan", 4, false),
        c::<(&Charge,), &Budget>("H04.OC-budget.Q-budget", 4, false),
        traffic::<&Budget>("H04.OC-budget.return", 4, 2, 0),
        b::<&AB>("H04.Q-budget-root.field.loan", 4, false),
        c::<(&AB,), &Budget>("H04.Q-budget-root.deref", 4, false),
        traffic::<&Budget>("H04.Q-budget-root.return", 4, 2, 0),
        b::<&Charge>("H04.Q-is_for.self.loan", 4, false),
        c::<(&Charge,), &Budget>("H04.Q-is_for.Q-budget", 4, false),
        b::<*const Budget>("H04.Q-is_for.left.coerce", 4, false),
        b::<*const Budget>("H04.Q-is_for.right.coerce", 4, false),
        c::<(*const Budget, *const Budget), bool>("H04.Q-is_for.ptr_eq", 4, false),
        traffic::<bool>("H04.Q-is_for.return", 4, 2, 0),
        b::<&AB>("H04.Q-budget-token.field.loan", 4, false),
        c::<(&AB,), &Budget>("H04.Q-budget-token.deref", 4, false),
        traffic::<&Budget>("H04.Q-budget-token.return", 4, 2, 0),

        b::<u64>("SP05.zero", 5, false),
        traffic::<u64>("SP05.compare", 5, 2, 1),
        b::<bool>("SP05.comparison", 5, false),
        h::<bool>("SP05.if", 5, false),
        b::<Error>("SP05.Counter", 5, true),
        b::<Res<()>>("SP05.Err", 5, true),
        traffic::<Res<()>>("SP05.return", 5, 2, 0),

        b::<&Root>("SP06.root.loan", 6, false),
        c::<(&Root,), &OC>("SP06.root.deref", 6, false),
        c::<(&OC,), &Context>("SP06.payload", 6, false),
        b::<&OnceLock<V>>("SP06.configured.loan", 6, false),
        c::<(&OnceLock<V>,), Option<&V>>("SP06.get", 6, true),
        b::<&Option<&V>>("SP06.option.loan", 6, false),
        c::<(&Option<&V>,), bool>("SP06.is_some", 6, false),
        traffic::<bool>("SP06.not.read", 6, 1, 1),
        b::<bool>("SP06.not", 6, false),
        h::<bool>("SP06.if", 6, false),
        b::<Error>("SP06.Counter", 6, true),
        b::<Res<()>>("SP06.Err", 6, true),
        traffic::<Res<()>>("SP06.return", 6, 2, 0),
        b::<&Context>("H06.OC-payload.field.loan", 6, false),
        traffic::<&Context>("H06.OC-payload.return", 6, 2, 0),

        b::<&Root>("SP07.root.loan", 7, false),
        c::<(&Root,), &OC>("SP07.root.deref", 7, false),
        c::<(&OC,), &Context>("SP07.payload", 7, false),
        b::<&Option<Mx>>("SP07.ledger.loan", 7, false),
        c::<(&Option<Mx>,), Option<&Mx>>("SP07.as_ref", 7, true),
        c::<(Option<&Mx>, Error), Res<&Mx>>("SP07.ok_or", 7, true),
        b::<Error>("SP07.eager.Burned", 7, true),
        q::<&Mx>("SP07.question", 7),
        b::<&Context>("H07.OC-payload.field.loan", 7, false),
        traffic::<&Context>("H07.OC-payload.return", 7, 2, 0),

        c::<(&Mx,), Result<Guard, Poison>>("SP08.lock", 8, true),
        // This expression produces one item operand, not a source let binding
        // or a captured closure. Full receiver copies belong to the C rows.
        site("SP08.item", 8, "item", row(0, 1, size_of::<F>(), size_of::<F>()),
            [cell::<F>(false), VACANT, VACANT, VACANT], 1),
        c::<(Result<Guard, Poison>, F), Res<Guard>>("SP08.adapter", 8, true),
        h::<Result<Guard, Poison>>("SP08.adapter.match", 8, true),
        traffic::<Guard>("SP08.adapter.ok", 8, 2, 0),
        b::<Res<Guard>>("SP08.adapter.ok_result", 8, true),
        traffic::<Poison>("SP08.adapter.err", 8, 2, 0),
        c::<(F, (Poison,)), Error>("SP08.invoke", 8, true),
        c::<(Poison,), Error>("SP08.forward", 8, true),
        b::<Error>("SP08.helper.Burned", 8, true),
        traffic::<Error>("SP08.helper.return", 8, 2, 0),
        b::<Res<Guard>>("SP08.adapter.err_result", 8, true),
        q::<Guard>("SP08.question", 8),
        b::<Guard>("SP08.ledger", 8, false),

        b::<&Guard>("SP09.guard.loan", 9, false),
        c::<(&Guard,), &Ledger>("SP09.guard.deref", 9, false),
        traffic::<bool>("SP09.burned.read", 9, 1, 0),
        h::<bool>("SP09.if", 9, false),
        b::<Error>("SP09.Burned", 9, true),
        b::<Res<()>>("SP09.Err", 9, true),
        traffic::<Res<()>>("SP09.return", 9, 2, 0),

        c::<(Guard,), ()>("SP10.drop", 10, false),
        b::<()>("SP10.unit", 10, false),
        b::<Res<()>>("SP10.Ok", 10, true),
    ]
}

// Z(T): one typed retirement reference per created cell. Its enum event is
// logical discriminant retirement, not recursive destruction of moved payloads.
const fn retirement(item: Site) -> FixedControl {
    let mut enums = 0;
    let mut bytes = 0;
    let mut i = 0;
    while i < item.count {
        if item.cells[i].enumeration { enums = fixed_add(enums, 1); }
        bytes = fixed_add(bytes, item.cells[i].retirement_layout[0]);
        i = fixed_add(i, 1);
    }
    row(item.count, enums, fixed_mul(2, bytes), bytes)
}

// Alternate deep retirement endpoints. They do NOT retire Y/Root/Charge/Source
// owners. Poison is not enum: its contained guard unlock is precisely one path.
const GUARD_ENDPOINTS: [(&str, FixedControl); 3] = [
    ("SP08.helper.drop", row(1, 0, fixed_mul(2, size_of::<&mut Poison>()), size_of::<&mut Poison>())),
    ("SP09.guard.drop", row(1, 0, fixed_mul(2, size_of::<&mut Guard>()), size_of::<&mut Guard>())),
    ("SP10.guard.drop", row(1, 0, fixed_mul(2, size_of::<&mut Guard>()), size_of::<&mut Guard>())),
];

const fn spend_rows<F>(mapper: &F) -> [FixedControl; 12]
where F: FnOnce(Poison) -> Error,
{
    let all = sites(mapper);
    let mut rows = [row(0, 0, 0, 0); 12];
    let mut i = 0;
    while i < all.len() {
        let item = all[i];
        rows[item.group] = sum(&[rows[item.group], item.control]);
        rows[11] = sum(&[rows[11], retirement(item)]);
        i = fixed_add(i, 1);
    }
    i = 0;
    while i < GUARD_ENDPOINTS.len() {
        rows[11] = sum(&[rows[11], GUARD_ENDPOINTS[i].1]);
        i = fixed_add(i, 1);
    }
    rows
}

// All literal rows populated; no aggregate adopted before independent validation.
const SP_ROWS: [FixedControl; 12] = spend_rows(&super::poisoned_ledger);

pub(super) const DESCRIPTOR_ROWS: [(u64, u64, u64, usize); 12] = {
    let mut out = [(0, 0, 0, 0); 12];
    let mut i = 0;
    while i < 12 {
        let row = SP_ROWS[i];
        out[i] = (row.k, row.v, row.p, row.s);
        i += 1;
    }
    out
};

#[cfg(test)]
#[path = "census/tests.rs"]
pub(in crate::original_source) mod tests;
