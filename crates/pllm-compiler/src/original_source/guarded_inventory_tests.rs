use super::*;
use crate::logical_quote as q;
use std::cell::Cell;

type Inventory = [usize; 5];
type InventoryResult = Result<Inventory, json::Error>;
type ImportResult = Result<OwnedCharged<ImportedValue>, Error>;

// Ends of I: inner query call + its forwarding return. C starts outside that
// function, at the additional quote staging/borrow and wrapper call. The
// ordinary quote Result, construct receiver/call, source Result, Failure and
// debit site (including refusal) stay assigned to the existing BODY.
const OUTER: &[q::Event] = &[
    q::bind::<json::ValueQuote>("stage.ordinary.quote", false),
    q::bind::<&json::ValueQuote>("borrow.staged.quote", false),
    q::call::<(&json::ValueQuote,), InventoryResult>("inventory.method", true),
    q::transfer::<InventoryResult>("inventory.method.return", 2),
    q::bind::<InventoryResult>("inventory.receive", true),
    q::branch::<InventoryResult>("inventory.match", true),
    q::transfer::<Inventory>("inventory.ok.payload", 1),
    q::bind::<Inventory>("inventory.ok.local", false),
    // Same owner leaves staging for the already-paid construct receiver.
    q::transfer::<json::ValueQuote>("quote.to.ordinary.construct", 1),
    q::transfer::<json::Error>("inventory.err.payload", 1),
    q::bind::<json::Error>("inventory.err.local", true),
    q::branch::<json::Error>("inventory.err.map", true),
    q::bind::<Error>("inventory.err.mapped", true),
    // Logical argument and retirement cells only; the existing BODY native
    // raw + working guard drop allowances pay their ordered release.
    q::call::<(json::ValueQuote,), ()>("inventory.err.drop.quote", false),
    q::transfer::<Error>("inventory.err.return.payload", 1),
    q::bind::<ImportResult>("inventory.err.return.result", true),
    q::transfer::<ImportResult>("inventory.err.return", 2),
];

const J: u64 = match BOOTSTRAP_JSON_MAX_WORK {
    work if work <= u64::MAX as u128 => work as u64,
    _ => panic!("ordinary JSON work does not fit"),
};
const I: u64 = match json::ValueQuote::EXPERIMENT_SCALAR_INVENTORY_WORK {
    Ok(work) => work,
    Err(_) => panic!("inventory work does not fit"),
};
const C: u64 = match q::fold(OUTER) {
    Ok(work) if work <= u64::MAX as u128 => work as u64,
    _ => panic!("inventory caller work does not fit"),
};
pub(super) const DEBIT: u64 = sum_work(&[J, I, C]);

// Independent logical residence ceiling: every typed cell in I and C, each
// with padding and both retirement loans. Retain their sum even for disjoint
// phases/arms. Also retain the bytes and padding for pure transfer endpoints
// (no cells in those rows). No use of traffic S, the old census partition, or
// the quote's own working charge to back this added state.
const fn inventory_stock(rows: &[q::Event]) -> usize {
    let mut stock = 0;
    let mut i = 0;
    while i < rows.len() {
        let row = rows[i];
        let mut j = 0;
        while j < row.count {
            let cell = row.cells[j];
            stock = fixed_add(stock, fixed_sum(&[
                cell.layout[0], cell.layout[1] - 1,
                fixed_mul(2, fixed_add(cell.loan[0], cell.loan[1] - 1)),
            ]));
            j += 1;
        }
        if row.count == 0 {
            // Every transfer here is sized by one of the types below. Charge
            // the maximum alignment gap per transferred byte (at most one
            // endpoint per byte for these nonempty types).
            let align = fixed_max(&[
                std::mem::align_of::<usize>(), std::mem::align_of::<Inventory>(),
                std::mem::align_of::<InventoryResult>(), std::mem::align_of::<json::Error>(),
                std::mem::align_of::<json::ValueQuote>(), std::mem::align_of::<Error>(),
                std::mem::align_of::<ImportResult>(),
            ]);
            assert!(row.kvp[2] <= usize::MAX as u128);
            stock = fixed_add(stock, fixed_mul(row.kvp[2] as usize, align));
        }
        i += 1;
    }
    stock
}

const EXTRA_PEAK: usize = fixed_add(
    inventory_stock(json::ValueQuote::EXPERIMENT_SCALAR_INVENTORY_ROWS),
    inventory_stock(OUTER),
);
// This witness ends at the returned ImportedValue. It does not enter the
// append owner's retain step and does not change live APPEND_TERMINAL_PAYLOAD.
const CANDIDATE_TERMINAL: usize = fixed_add(TERMINAL_BYTES, EXTRA_PEAK);

// Test diagnostics only, like RAW_COPY and the existing factory/debit probes.
// Fixed TLS; no callbacks or probe types in the logical inventory query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Hits {
    quote: usize,
    inventory_calls: usize,
    inventory: Option<Inventory>,
    construct: usize,
}
impl Hits {
    const ZERO: Self = Self { quote: 0, inventory_calls: 0, inventory: None, construct: 0 };
}
thread_local! {
    static HITS: Cell<Hits> = const { Cell::new(Hits::ZERO) };
}
pub(super) fn hit_quote() {
    HITS.with(|hits| hits.set(Hits { quote: hits.get().quote + 1, ..hits.get() }));
}
pub(super) fn hit_inventory() {
    HITS.with(|hits| hits.set(Hits { inventory_calls: hits.get().inventory_calls + 1, ..hits.get() }));
}
pub(super) fn saw_inventory(inventory: Inventory) {
    HITS.with(|hits| hits.set(Hits { inventory: Some(inventory), ..hits.get() }));
}
pub(super) fn hit_construct() {
    HITS.with(|hits| hits.set(Hits { construct: hits.get().construct + 1, ..hits.get() }));
}

#[test]
fn append_experiment_guarded_inventory_debit_exact_one_short_and_malformed() {
    let workload = DecoderWorkload { batch: 1, max_input_tokens: 4, max_new_tokens: 2 };
    let valid = br#"{"x":1}"#;
    let malformed = br#"{"x":,}"#;
    assert_eq!(valid.len(), malformed.len()); // same BODY+BYTE prefix
    assert_eq!(J, u64::try_from(json_limits(EXPERIMENT_BYTES).max_work).unwrap());
    assert!(I > 0 && C > 0 && EXTRA_PEAK > size_of::<json::ValueQuote>());
    let body = work(valid.len()).unwrap();
    let reserved = sum_work(&[APPEND_INITIAL_USED, STAGE_S_FIRST_VISITS, 1]);
    let after_query = sum_work(&[reserved, QUERY.total_work()]);
    let prefee = sum_work(&[after_query, body]);
    let exact = sum_work(&[prefee, DEBIT]);
    assert!(exact <= BOOTSTRAP_SOURCE_WORK);

    for (raw, cap) in [
        (valid.as_slice(), exact),
        (valid.as_slice(), exact - 1),
        (malformed.as_slice(), exact),
    ] {
        let short = cap < exact;
        let success = !short && raw == valid.as_slice();
        let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let initial_floor = budget.budget().used_bytes();
        let terminal = budget.charge_external(CANDIDATE_TERMINAL).unwrap();
        assert_eq!(terminal.payload_bytes(), CANDIDATE_TERMINAL);
        let root = budget.charge_external(SourceAdmission::root_control_bytes().unwrap()).unwrap();
        let mut admission = SourceAdmission::new_append_s(root, workload, cap).unwrap();
        let (identity, used, limit, burned) = stage_s_test_ledger(&admission);
        assert_eq!((used, limit, burned), (APPEND_INITIAL_USED, cap, false));
        let controller = budget.charge_external(
            OriginalSourcePlan::primitive_attempt_control_bytes().unwrap(),
        ).unwrap();
        let mut phase = admission.reserve_byte_ingress_stage_s(controller, &terminal).unwrap();
        assert!(Arc::ptr_eq(&phase.phase.attempt.root, &admission.root));
        assert_eq!(stage_s_test_ledger(&admission), (identity, reserved, cap, false));
        let parent_floor = budget.budget().used_bytes();
        let bytes = phase.byte_ingress_working_bytes(&admission, &terminal).unwrap();
        assert_eq!(stage_s_test_ledger(&admission), (identity, after_query, cap, false));
        let working = budget.charge_external(bytes).unwrap();
        let copy_peak = parent_floor + working.charged_bytes()
            + size_of::<OwnedCharged<Vec<u8>>>() + 2 * raw.len();

        HITS.with(|hits| hits.set(Hits::ZERO));
        let copies = RAW_COPY.with(|record| record.get().0);
        let factories = crate::plan_input::allocation_factories_for_test();
        stage_s_test_observe_debits(true);
        let result = phase.import_experiment_inventory_for_test(
            &admission, &budget, &terminal, raw, working,
        );
        let latest = stage_s_test_take_latest_debit();
        stage_s_test_observe_debits(false);
        assert_eq!(latest, Some(DEBIT));
        let (copy_count, copy_address) = RAW_COPY.with(Cell::get);
        assert_eq!(copy_count, copies + 1);
        assert_ne!(copy_address, raw.as_ptr() as usize);
        assert!(budget.budget().admitted_peak_bytes() >= copy_peak);
        assert_eq!(stage_s_test_ledger(&admission),
            (identity, if short { prefee } else { exact }, cap, !success));
        assert!(Arc::ptr_eq(&phase.phase.attempt.root, &admission.root));
        assert!(!admission.byte_ingress_configured_for_test());

        if success {
            let source = result.unwrap();
            assert!(std::ptr::eq(source.budget(), budget.budget()));
            assert!(std::ptr::eq(source.payload().budget(), budget.budget()));
            assert_eq!(source.payload().raw().as_ptr() as usize, copy_address);
            assert_eq!(source.payload().raw(), raw);
            let counts = source.payload().counts();
            assert_eq!((counts.spans, counts.map_entries), (3, 1));
            assert_eq!(HITS.with(Cell::get), Hits {
                quote: 1, inventory_calls: 1,
                inventory: Some([3, 1, 18, 1, 7]), construct: 1,
            });
            let used_factories = crate::plan_input::allocation_factories_for_test() - factories;
            assert!(used_factories > 0);

            // Independently run the ordinary importer with identical JSON
            // limits and working payload; compare normal outputs and factories.
            let ordinary_budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let ordinary_terminal = ordinary_budget.charge_external(TERMINAL_BYTES).unwrap();
            let root = ordinary_budget.charge_external(SourceAdmission::root_control_bytes().unwrap()).unwrap();
            let mut ordinary = SourceAdmission::new_append_s(root, workload, exact - I - C).unwrap();
            let controller = ordinary_budget.charge_external(
                OriginalSourcePlan::primitive_attempt_control_bytes().unwrap(),
            ).unwrap();
            let mut ordinary_phase = ordinary.reserve_byte_ingress_stage_s(controller, &ordinary_terminal).unwrap();
            let bytes = ordinary_phase.byte_ingress_working_bytes(&ordinary, &ordinary_terminal).unwrap();
            let working = ordinary_budget.charge_external(bytes).unwrap();
            let before = crate::plan_input::allocation_factories_for_test();
            let expected = ordinary_phase.import_experiment(
                &ordinary, &ordinary_budget, &ordinary_terminal, raw, working,
            ).unwrap();
            assert_eq!(source.payload().value(), expected.payload().value());
            assert_eq!(source.payload().raw(), expected.payload().raw());
            assert_eq!(source.payload().counts(), expected.payload().counts());
            assert_eq!(source.payload().resources(), expected.payload().resources());
            assert_eq!(source.charged_bytes(), expected.charged_bytes());
            assert_eq!(crate::plan_input::allocation_factories_for_test() - before, used_factories);
            drop(source);
        } else {
            if short {
                assert!(matches!(result, Err(Error::Work)));
                assert_eq!(HITS.with(Cell::get), Hits::ZERO);
            } else {
                assert!(matches!(result, Err(Error::Quote)));
                assert_eq!(HITS.with(Cell::get), Hits { quote: 1, ..Hits::ZERO });
            }
            assert_eq!(crate::plan_input::allocation_factories_for_test(), factories);
            assert!(matches!(phase.byte_ingress_working_bytes(&admission, &terminal), Err(Error::Burned)));
            assert_eq!(stage_s_test_ledger(&admission),
                (identity, if short { prefee } else { exact }, cap, true));
        }
        assert_eq!(budget.budget().used_bytes(), parent_floor);
        drop(phase);
        drop(admission);
        drop(terminal);
        assert_eq!(budget.budget().used_bytes(), initial_floor);
    }
}
