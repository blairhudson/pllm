//! Independent literal-site oracle. No production grouping, primitive or fold
//! helper is used to compute expected values. No spend/mapper execution, mutex,
//! guard, poison, token or source fixture is required.
use crate::original_source as owner;
use std::alloc::Layout;
use std::collections::BTreeSet;
use std::convert::Infallible;
use std::mem::{align_of, align_of_val, size_of, size_of_val};
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

type Token = owner::PrepaidSuccessor;
type Admission = owner::SourceAdmission;
type Source = owner::FundedRequestSource;
type Grant = owner::RequestContinuationGrant;
type Context = owner::Context;
type Budget = owner::Budget;
type Charge = owner::OwnedExternalCharge;
type OC = owner::OwnedCharged<Context>;
type Root = Arc<OC>;
type Config = owner::OwnedCharged<owner::Configured>;
type Ledger = owner::Ledger;
type Lock = Mutex<Ledger>;
type G = MutexGuard<'static, Ledger>;
type PE = PoisonError<G>;
type E = owner::Error;
type ResultOf<T> = Result<T, E>;

#[derive(Debug)]
struct Expected {
    id: &'static str,
    group: usize,
    kind: &'static str,
    // K,V,P,S kept u128 until independently checked against contract bounds.
    value: [u128; 4],
    cells: Vec<(Layout, bool, Layout)>,
}
fn layout<T>() -> Layout { Layout::new::<T>() }
fn endpoint<T>(enumeration: bool) -> (Layout, bool, Layout) {
    (layout::<T>(), enumeration, layout::<&mut T>())
}
fn bytes<T>() -> u128 { size_of::<T>() as u128 }
fn call<A, T>(id: &'static str, group: usize, enumeration: bool) -> Expected {
    let extent = 2 * bytes::<A>() + 2 * bytes::<T>();
    Expected { id, group, kind: "C", value: [1, 1, extent, extent],
        cells: vec![endpoint::<A>(false), endpoint::<A>(false),
            endpoint::<T>(enumeration), endpoint::<T>(enumeration)] }
}
fn bind<T>(id: &'static str, group: usize, enumeration: bool) -> Expected {
    Expected { id, group, kind: "B", value: [0, 1, 2 * bytes::<T>(), 2 * bytes::<T>()],
        cells: vec![endpoint::<T>(enumeration), endpoint::<T>(enumeration)] }
}
fn branch<T>(id: &'static str, group: usize, enumeration: bool) -> Expected {
    Expected { id, group, kind: "H",
        value: [0, 1, bytes::<T>() + 2 * bytes::<bool>(), bytes::<T>() + bytes::<bool>()],
        cells: vec![endpoint::<T>(enumeration), endpoint::<bool>(false)] }
}
fn question<T>(id: &'static str, group: usize) -> Expected {
    type X = Result<Infallible, E>;
    type Flow<T> = ControlFlow<X, T>;
    let flow = bytes::<Flow<T>>();
    let residual = bytes::<X>();
    Expected { id, group, kind: "Q", value: [0, 2,
        bytes::<ResultOf<T>>() + flow + flow + bytes::<T>() + residual + residual + bytes::<E>(),
        flow + residual + bytes::<T>() + bytes::<E>()],
        cells: vec![endpoint::<Flow<T>>(true), endpoint::<X>(true),
            endpoint::<T>(false), endpoint::<E>(true)] }
}
fn transfer<T>(id: &'static str, group: usize, transfers: u128, events: u128) -> Expected {
    Expected { id, group, kind: "traffic", value: [0, events, transfers * bytes::<T>(), 0],
        cells: Vec::new() }
}

// Deliberately independent enumeration, not a production macro expansion or a
// loop over SP_ROWS. Each helper invocation has its own lexical occurrence ID.
fn literal_sites<F: FnOnce(PE) -> E>(_: &F) -> Vec<Expected> {
    vec![
        call::<(&mut Token, &Admission, &Source), ResultOf<()>>("SP00.call", 0, true),
        bind::<&mut Token>("SP00.self.loan", 0, false),
        bind::<&Admission>("SP00.admission.loan", 0, false),
        bind::<&Source>("SP00.source.loan", 0, false),
        transfer::<ResultOf<()>>("SP00.return", 0, 2, 0),

        bind::<&mut bool>("SP01.spent.loan", 1, false),
        bind::<bool>("SP01.true", 1, false),
        call::<(&mut bool, bool), bool>("SP01.replace", 1, false),
        transfer::<bool>("SP01.replace.old", 1, 1, 0),
        transfer::<bool>("SP01.replace.write", 1, 1, 0),
        transfer::<bool>("SP01.replace.return", 1, 2, 0),
        branch::<bool>("SP01.if", 1, false),
        bind::<E>("SP01.Counter", 1, true),
        bind::<ResultOf<()>>("SP01.Err", 1, true),
        transfer::<ResultOf<()>>("SP01.return", 1, 2, 0),

        bind::<&Option<Grant>>("SP02.request.loan", 2, false),
        call::<(&Option<Grant>,), Option<&Grant>>("SP02.as_ref", 2, true),
        branch::<Option<&Grant>>("SP02.match", 2, true),
        bind::<&Grant>("SP02.pattern", 2, false),
        bind::<&Grant>("SP02.grant", 2, false),
        bind::<E>("SP02.Counter", 2, true),
        bind::<ResultOf<()>>("SP02.Err", 2, true),
        transfer::<ResultOf<()>>("SP02.return", 2, 2, 0),

        bind::<&Root>("SP03a.token.loan", 3, false),
        bind::<&Root>("SP03a.source.loan", 3, false),
        call::<(&Root, &Root), bool>("SP03a.ptr_eq", 3, false),
        transfer::<bool>("SP03a.not.read", 3, 1, 1),
        bind::<bool>("SP03a.not", 3, false),
        branch::<bool>("SP03a.if", 3, false),
        bind::<E>("SP03a.Counter", 3, true),
        bind::<ResultOf<()>>("SP03a.Err", 3, true),
        transfer::<ResultOf<()>>("SP03a.return", 3, 2, 0),
        bind::<&Root>("SP03b.grant.loan", 3, false),
        bind::<&Root>("SP03b.source.loan", 3, false),
        call::<(&Root, &Root), bool>("SP03b.ptr_eq", 3, false),
        transfer::<bool>("SP03b.not.read", 3, 1, 1),
        bind::<bool>("SP03b.not", 3, false),
        branch::<bool>("SP03b.if", 3, false),
        bind::<E>("SP03b.Counter", 3, true),
        bind::<ResultOf<()>>("SP03b.Err", 3, true),
        transfer::<ResultOf<()>>("SP03b.return", 3, 2, 0),
        bind::<&Root>("SP03c.admission.loan", 3, false),
        bind::<&Root>("SP03c.source.loan", 3, false),
        call::<(&Root, &Root), bool>("SP03c.ptr_eq", 3, false),
        transfer::<bool>("SP03c.not.read", 3, 1, 1),
        bind::<bool>("SP03c.not", 3, false),
        branch::<bool>("SP03c.if", 3, false),
        bind::<E>("SP03c.Counter", 3, true),
        bind::<ResultOf<()>>("SP03c.Err", 3, true),
        transfer::<ResultOf<()>>("SP03c.return", 3, 2, 0),

        bind::<&Root>("SP04.root.loan", 4, false),
        call::<(&Root,), &OC>("SP04.root.deref", 4, false),
        call::<(&OC,), &Budget>("SP04.budget", 4, false),
        bind::<&Charge>("SP04.charge.loan", 4, false),
        call::<(&Charge, &Budget), bool>("SP04.is_for", 4, false),
        transfer::<bool>("SP04.not.read", 4, 1, 1),
        bind::<bool>("SP04.not", 4, false),
        branch::<bool>("SP04.if", 4, false),
        bind::<E>("SP04.Counter", 4, true),
        bind::<ResultOf<()>>("SP04.Err", 4, true),
        transfer::<ResultOf<()>>("SP04.return", 4, 2, 0),
        bind::<&Charge>("H04.OC-budget.charge.loan", 4, false),
        call::<(&Charge,), &Budget>("H04.OC-budget.Q-budget", 4, false),
        transfer::<&Budget>("H04.OC-budget.return", 4, 2, 0),
        bind::<&Arc<Budget>>("H04.Q-budget-root.field.loan", 4, false),
        call::<(&Arc<Budget>,), &Budget>("H04.Q-budget-root.deref", 4, false),
        transfer::<&Budget>("H04.Q-budget-root.return", 4, 2, 0),
        bind::<&Charge>("H04.Q-is_for.self.loan", 4, false),
        call::<(&Charge,), &Budget>("H04.Q-is_for.Q-budget", 4, false),
        bind::<*const Budget>("H04.Q-is_for.left.coerce", 4, false),
        bind::<*const Budget>("H04.Q-is_for.right.coerce", 4, false),
        call::<(*const Budget, *const Budget), bool>("H04.Q-is_for.ptr_eq", 4, false),
        transfer::<bool>("H04.Q-is_for.return", 4, 2, 0),
        bind::<&Arc<Budget>>("H04.Q-budget-token.field.loan", 4, false),
        call::<(&Arc<Budget>,), &Budget>("H04.Q-budget-token.deref", 4, false),
        transfer::<&Budget>("H04.Q-budget-token.return", 4, 2, 0),

        bind::<u64>("SP05.zero", 5, false),
        transfer::<u64>("SP05.compare", 5, 2, 1),
        bind::<bool>("SP05.comparison", 5, false),
        branch::<bool>("SP05.if", 5, false),
        bind::<E>("SP05.Counter", 5, true),
        bind::<ResultOf<()>>("SP05.Err", 5, true),
        transfer::<ResultOf<()>>("SP05.return", 5, 2, 0),

        bind::<&Root>("SP06.root.loan", 6, false),
        call::<(&Root,), &OC>("SP06.root.deref", 6, false),
        call::<(&OC,), &Context>("SP06.payload", 6, false),
        bind::<&OnceLock<Config>>("SP06.configured.loan", 6, false),
        call::<(&OnceLock<Config>,), Option<&Config>>("SP06.get", 6, true),
        bind::<&Option<&Config>>("SP06.option.loan", 6, false),
        call::<(&Option<&Config>,), bool>("SP06.is_some", 6, false),
        transfer::<bool>("SP06.not.read", 6, 1, 1),
        bind::<bool>("SP06.not", 6, false),
        branch::<bool>("SP06.if", 6, false),
        bind::<E>("SP06.Counter", 6, true),
        bind::<ResultOf<()>>("SP06.Err", 6, true),
        transfer::<ResultOf<()>>("SP06.return", 6, 2, 0),
        bind::<&Context>("H06.OC-payload.field.loan", 6, false),
        transfer::<&Context>("H06.OC-payload.return", 6, 2, 0),

        bind::<&Root>("SP07.root.loan", 7, false),
        call::<(&Root,), &OC>("SP07.root.deref", 7, false),
        call::<(&OC,), &Context>("SP07.payload", 7, false),
        bind::<&Option<Lock>>("SP07.ledger.loan", 7, false),
        call::<(&Option<Lock>,), Option<&Lock>>("SP07.as_ref", 7, true),
        call::<(Option<&Lock>, E), ResultOf<&Lock>>("SP07.ok_or", 7, true),
        bind::<E>("SP07.eager.Burned", 7, true),
        question::<&Lock>("SP07.question", 7),
        bind::<&Context>("H07.OC-payload.field.loan", 7, false),
        transfer::<&Context>("H07.OC-payload.return", 7, 2, 0),

        call::<(&Lock,), Result<G, PE>>("SP08.lock", 8, true),
        Expected { id: "SP08.item", group: 8, kind: "item",
            value: [0, 1, bytes::<F>(), bytes::<F>()], cells: vec![endpoint::<F>(false)] },
        call::<(Result<G, PE>, F), ResultOf<G>>("SP08.adapter", 8, true),
        branch::<Result<G, PE>>("SP08.adapter.match", 8, true),
        transfer::<G>("SP08.adapter.ok", 8, 2, 0),
        bind::<ResultOf<G>>("SP08.adapter.ok_result", 8, true),
        transfer::<PE>("SP08.adapter.err", 8, 2, 0),
        call::<(F, (PE,)), E>("SP08.invoke", 8, true),
        call::<(PE,), E>("SP08.forward", 8, true),
        bind::<E>("SP08.helper.Burned", 8, true),
        transfer::<E>("SP08.helper.return", 8, 2, 0),
        bind::<ResultOf<G>>("SP08.adapter.err_result", 8, true),
        question::<G>("SP08.question", 8),
        bind::<G>("SP08.ledger", 8, false),

        bind::<&G>("SP09.guard.loan", 9, false),
        call::<(&G,), &Ledger>("SP09.guard.deref", 9, false),
        transfer::<bool>("SP09.burned.read", 9, 1, 0),
        branch::<bool>("SP09.if", 9, false),
        bind::<E>("SP09.Burned", 9, true),
        bind::<ResultOf<()>>("SP09.Err", 9, true),
        transfer::<ResultOf<()>>("SP09.return", 9, 2, 0),

        call::<(G,), ()>("SP10.drop", 10, false),
        bind::<()>("SP10.unit", 10, false),
        bind::<ResultOf<()>>("SP10.Ok", 10, true),
    ]
}

pub(crate) fn spend_oracle()->owner::stage_t_expectation::Ledger{
    use owner::stage_t_expectation::{Occurrence,checked_ledger};
    let ids=["SP00","SP01","SP02","SP03","SP04","SP05","SP06","SP07","SP08","SP09","SP10","SP11"];
    let mut occurrences=Vec::new();let mut seen=BTreeSet::new();
    let literal=literal_sites(&super::super::poisoned_ledger);assert_eq!(literal.len(),132);
    for s in literal{assert!(seen.insert(s.id));
        occurrences.push(Occurrence{owner:"spend",instance:"spend",group:ids[s.group],site:s.id,role:"control",index:0,
            multiplicity:1,row:ids[s.group],kvps:s.value,paths:None});
        let roles:&[&str]=match s.kind{"C"=>&["actual","formal","producer","return"],"B"=>&["operand","destination"],
            "H"=>&["scrutinee","discriminant"],"Q"=>&["flow","residual","success","error"],"item"=>&["operand"],"traffic"=>&[],_=>panic!("unknown spend role")};
        assert_eq!(s.cells.len(),roles.len());for (index,(_,en,z)) in s.cells.into_iter().enumerate(){
            let n=z.size() as u128;occurrences.push(Occurrence{owner:"spend",instance:"spend",group:ids[s.group],site:s.id,
                role:roles[index],index,multiplicity:1,row:"SP11",kvps:[1,u128::from(en),n.checked_mul(2).unwrap(),n],paths:None});}}
    for (id,z) in [("SP08.helper.drop",layout::<&mut PE>()),("SP09.guard.drop",layout::<&mut G>()),("SP10.guard.drop",layout::<&mut G>())]{
        let n=z.size() as u128;occurrences.push(Occurrence{owner:"spend",instance:"spend",group:"SP11",site:id,
            role:"deep-alternative",index:0,multiplicity:1,row:"SP11",kvps:[1,0,n.checked_mul(2).unwrap(),n],paths:None});}
    checked_ledger(&ids.map(|id|(id,"COMPLETE")),occurrences)
}

#[test]
fn same_item_abi_and_late_bound_lifetime_const_inference() {
    fn inspect<F>(item: &F)
    where F: for<'a> FnOnce(PoisonError<MutexGuard<'a, Ledger>>) -> E,
    {
        let independently_inferred = [
            [size_of_val(item), align_of_val(item)],
            [size_of::<(Result<G, PE>, F)>(), align_of::<(Result<G, PE>, F)>()],
            [size_of::<(F, (PE,))>(), align_of::<(F, (PE,))>()],
            [size_of::<(PE,)>(), align_of::<(PE,)>()],
            [size_of::<E>(), align_of::<E>()],
        ];
        assert_eq!(super::MAPPER_ABI, independently_inferred);
        assert_eq!(size_of_val(item), size_of::<F>());
        assert_eq!(align_of_val(item), align_of::<F>());
        assert_eq!(independently_inferred[0], [0, 1]);
        assert!(std::any::type_name::<F>().ends_with("stage_t_spend::poisoned_ledger"));
        // A borrowed F would be a nonzero pointer; it is NOT FnOnce's receiver.
        assert_ne!(size_of::<&F>(), size_of::<F>());
    }
    inspect(&super::super::poisoned_ledger);
}

#[test]
fn literal_sites_rows_and_unique_retirement_endpoints() {
    let oracle = literal_sites(&super::super::poisoned_ledger);
    let actual = super::sites(&super::super::poisoned_ledger);
    assert_eq!(oracle.len(), 132);
    assert_eq!(actual.len(), oracle.len());
    let mut ids = BTreeSet::new();
    let mut endpoints = BTreeSet::new();
    let mut expected = [[0u128; 4]; 12];
    let roles = |kind| match kind {
        "C" => &["actual", "formal", "producer", "return"][..],
        "B" => &["operand", "destination"][..],
        "H" => &["scrutinee", "discriminant"][..],
        "Q" => &["flow", "residual", "success", "error"][..],
        "item" => &["operand"][..],
        "traffic" => &[][..],
        _ => panic!("unknown primitive"),
    };
    for (want, got) in oracle.iter().zip(actual) {
        assert!(ids.insert(want.id), "duplicate site {}", want.id);
        assert_eq!((got.id, got.group, got.kind), (want.id, want.group, want.kind));
        assert_eq!([got.control.k as u128, got.control.v as u128,
            got.control.p as u128, got.control.s as u128], want.value, "{}", want.id);
        assert_eq!(got.count, want.cells.len(), "{}", want.id);
        assert_eq!(roles(want.kind).len(), want.cells.len());
        let mut site_retirement = [0u128; 4];
        for (index, (layout, enumeration, retirement)) in want.cells.iter().enumerate() {
            assert!(endpoints.insert((want.id, roles(want.kind)[index], index)));
            assert_eq!(got.cells[index].layout, [layout.size(), layout.align()], "{} cell {index}", want.id);
            assert_eq!(got.cells[index].enumeration, *enumeration);
            assert_eq!(got.cells[index].retirement_layout, [retirement.size(), retirement.align()]);
            // All endpoint types are sized. Their &mut T is an actual thin
            // retirement reference, not bytes of backing owner T.
            let z = [1, u128::from(*enumeration), 2 * retirement.size() as u128, retirement.size() as u128];
            for lane in 0..4 {
                expected[11][lane] += z[lane];
                site_retirement[lane] += z[lane];
            }
        }
        let retired = super::retirement(got);
        assert_eq!([retired.k as u128, retired.v as u128, retired.p as u128, retired.s as u128],
            site_retirement, "{} endpoints", want.id);
        for lane in 0..4 { expected[want.group][lane] += want.value[lane]; }
    }
    // Independently expand alternate deep cleanup, not production GUARD_ENDPOINTS.
    let cleanup = [
        ("SP08.helper.drop", layout::<&mut PE>()),
        ("SP09.guard.drop", layout::<&mut G>()),
        ("SP10.guard.drop", layout::<&mut G>()),
    ];
    for ((id, layout), (actual_id, got)) in cleanup.into_iter().zip(super::GUARD_ENDPOINTS) {
        assert!(ids.insert(id));
        assert!(endpoints.insert((id, "deep-alternative", 0)));
        assert_eq!(actual_id, id);
        let z = [1, 0, 2 * layout.size() as u128, layout.size() as u128];
        assert_eq!([got.k as u128, got.v as u128, got.p as u128, got.s as u128], z);
        for lane in 0..4 { expected[11][lane] += z[lane]; }
    }
    for (group, (want, got)) in expected.into_iter().zip(super::SP_ROWS).enumerate() {
        for lane in 0..3 { assert!(want[lane] <= u64::MAX as u128); }
        assert!(want[3] <= usize::MAX as u128);
        assert_eq!([got.k as u128, got.v as u128, got.p as u128, got.s as u128], want, "SP{group:02}");
        assert_eq!(got.total_work() as u128, want[0] + want[1] + want[2]);
    }
    assert_eq!(oracle.iter().filter(|s| s.id.ends_with(".Counter")).count(), 8);
    assert_eq!(oracle.iter().filter(|s| s.id.ends_with(".if")).count(), 8);
    assert_eq!(oracle.iter().filter(|s| s.kind == "Q").count(), 2);
    assert_eq!(oracle.iter().filter(|s| s.id.ends_with(".not.read")).count(), 5);
    assert_eq!(oracle.iter().filter(|s| s.id.ends_with(".compare")).count(), 1);
    assert_eq!(oracle.iter().filter(|s| s.id.ends_with(".Err")).count(), 9);
    assert_eq!(oracle.iter().filter(|s| s.id.starts_with("H04.") && s.kind == "C").count(), 5);
    assert_eq!(oracle.iter().filter(|s| s.id.starts_with("H06.")).count(), 2);
    assert_eq!(oracle.iter().filter(|s| s.id.starts_with("H07.")).count(), 2);
    // Exactly the sixteen named expressions in spend, excluding its own entry,
    // implicit derefs and transitive helper/FnOnce forwarding boundaries.
    let named = [
        "SP01.replace", "SP02.as_ref", "SP03a.ptr_eq", "SP03b.ptr_eq", "SP03c.ptr_eq",
        "SP04.budget", "SP04.is_for", "SP06.payload", "SP06.get", "SP06.is_some",
        "SP07.payload", "SP07.as_ref", "SP07.ok_or", "SP08.lock", "SP08.adapter", "SP10.drop",
    ];
    assert_eq!(named.len(), 16);
    for id in named {
        assert_eq!(oracle.iter().filter(|s| s.id == id && s.kind == "C").count(), 1, "{id}");
    }
    let helper_groups = [
        ("H04.OC-budget.", 3), ("H04.Q-budget-root.", 3),
        ("H04.Q-is_for.", 6), ("H04.Q-budget-token.", 3),
        ("H06.OC-payload.", 2), ("H07.OC-payload.", 2),
    ];
    for (prefix, count) in helper_groups {
        assert_eq!(oracle.iter().filter(|s| s.id.starts_with(prefix)).count(), count, "{prefix}");
    }
}

#[test]
fn guard_custody_is_alternative_not_endpoint_multiplication() {
    // Cells carry logical custody through each stage; only terminal owner has
    // deep cleanup. These strings are an independent path oracle, not guards.
    let paths = [
        ("absent", &[][..], None),
        ("poisoned", &["lock.PE", "adapter.PE", "invoke.PE", "helper.PE"][..], Some("SP08.helper.drop")),
        ("burned", &["lock.G", "adapter.G", "question.G", "ledger.G"][..], Some("SP09.guard.drop")),
        ("success", &["lock.G", "adapter.G", "question.G", "ledger.G", "drop.G"][..], Some("SP10.guard.drop")),
    ];
    for (path, custody, terminal) in paths {
        let unique: BTreeSet<_> = custody.iter().collect();
        assert_eq!(unique.len(), custody.len(), "{path}");
        assert_eq!(usize::from(terminal.is_some()), usize::from(!custody.is_empty()));
        if let Some(id) = terminal {
            assert_eq!(super::GUARD_ENDPOINTS.iter().filter(|(actual, _)| *actual == id).count(), 1);
        }
        assert!(custody.iter().all(|id| !["Token", "Source", "Root", "Charge", "Grant", "Admission"]
            .iter().any(|owner| id.contains(*owner))));
    }
    assert_ne!(super::SP_ROWS[11].p as usize, super::SP_ROWS[11].s);
}

#[test]
fn checked_arithmetic_rejects_overflow_without_saturation() {
    assert!(std::panic::catch_unwind(|| owner::fixed_add(usize::MAX, 1)).is_err());
    assert!(std::panic::catch_unwind(|| owner::fixed_mul(usize::MAX, 2)).is_err());
    assert!(std::panic::catch_unwind(|| super::sum(&[
        owner::FixedControl { k: u64::MAX, v: 0, p: 0, s: 0 },
        owner::FixedControl { k: 1, v: 0, p: 0, s: 0 },
    ])).is_err());
    for lane in ["V", "P", "S"] {
        let (a, b) = match lane {
            "V" => (owner::FixedControl { k: 0, v: u64::MAX, p: 0, s: 0 },
                owner::FixedControl { k: 0, v: 1, p: 0, s: 0 }),
            "P" => (owner::FixedControl { k: 0, v: 0, p: u64::MAX, s: 0 },
                owner::FixedControl { k: 0, v: 0, p: 1, s: 0 }),
            _ => (owner::FixedControl { k: 0, v: 0, p: 0, s: usize::MAX },
                owner::FixedControl { k: 0, v: 0, p: 0, s: 1 }),
        };
        assert!(std::panic::catch_unwind(|| super::sum(&[a, b])).is_err(), "{lane}");
    }
    assert!(std::panic::catch_unwind(|| owner::FixedControl {
        k: u64::MAX, v: 1, p: 0, s: 0,
    }.total_work()).is_err());
    assert!(std::panic::catch_unwind(|| owner::FixedControl {
        k: 0, v: u64::MAX, p: 1, s: 0,
    }.total_work()).is_err());
    assert_eq!(owner::fixed_u64(0), 0);
}
