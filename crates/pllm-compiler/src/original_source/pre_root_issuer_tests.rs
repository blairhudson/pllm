//! Inactive Rust-only PUMA ownership witness, not a production issuer.
//!
//! Trust base: host admission has already been spent; startup, arming, generation
//! and cap checks below are modeled, unpriced admission. K is a positive test
//! witness, NOT a tariff or a bound on those checks or subsequent instructions.
//! No process, authentication, cancellation, source routing or execution claim.
//! The fixed native cell has one generation, no event collection or rearming.
//! Only this cfg(test) module can mint or consume its ticket.
//! Budget/charge/blocker setup is fixture storage setup BEFORE the debit, not
//! work covered by K. Both root paths reserve the real fixed root payload.
//! This bypasses production startup/workload admission and constructs only an
//! unconfigured Context: not a full root-admission or storage-completeness proof.

use super::*;
use pllm_garble::shared_allocation::OwnedBudget;

const GENERATION: u64 = 1;
const K: u64 = 17;
const STORAGE: usize = 1 << 20;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HostAdmission {
    Missing,
    Spent,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Terminal {
    Startup,
    Armed,
    UnpaidCapRefused,
    Paid,
    Transferred,
    PaidInlineRefused,
    PaidRetired,
    PaidUnwound,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Refusal {
    HostAdmission,
    Cap,
    Unarmed,
    Stale,
    Spent,
    Work,
}

// Stack-resident native fixture. No global issuer, growing history or reset API.
// The optional real ledger is custody, not a parallel scalar credit allowance.
struct Cell {
    terminal: Terminal,
    ledger: Option<Ledger>,
    paid: u64,
    body_calls: u8,
    builder_called: bool,
    retired_used: Option<u64>,
}

impl Cell {
    fn startup(host: HostAdmission, cap: u64) -> Result<Self, Refusal> {
        if host != HostAdmission::Spent {
            return Err(Refusal::HostAdmission);
        }
        if cap > BOOTSTRAP_SOURCE_WORK {
            return Err(Refusal::Cap);
        }
        Ok(Self {
            terminal: Terminal::Startup,
            ledger: Some(Ledger { used: 0, limit: cap, burned: false }),
            paid: 0,
            body_calls: 0,
            builder_called: false,
            retired_used: None,
        })
    }

    fn arm(&mut self) -> Result<(), Refusal> {
        if self.terminal != Terminal::Startup {
            return Err(Refusal::Spent);
        }
        self.terminal = Terminal::Armed;
        Ok(())
    }

    fn consume(&mut self, generation: u64) -> Result<Ticket<'_>, Refusal> {
        // Explicit modeled trust base, not operations funded by K.
        match self.terminal {
            Terminal::Startup => return Err(Refusal::Unarmed),
            Terminal::Armed => {}
            _ => return Err(Refusal::Spent),
        }
        if generation != GENERATION {
            return Err(Refusal::Stale);
        }
        if K > self.ledger.as_ref().expect("armed ledger").limit {
            // A matching generation is terminal even without enough capacity.
            // Retire the ORIGINAL zero-debit ledger; no paid work is claimed.
            let mut ledger = self.ledger.take().expect("armed ledger");
            ledger.burned = true;
            self.retired_used = Some(ledger.used);
            self.terminal = Terminal::UnpaidCapRefused;
            return Err(Refusal::Work);
        }
        // One exclusive native transition: consume generation AND reserve K
        // before any ordinary body. No fallible operation after custody moves.
        let mut ledger = self.ledger.take().expect("armed ledger");
        ledger.used = K;
        self.paid = K;
        self.terminal = Terminal::Paid;
        Ok(Ticket { ledger: Some(ledger), cell: self })
    }
}

// Ticket has no Clone/Copy, seed reconstruction or scalar-to-ledger handoff.
// Real Ledger remains Copy: stage_s_tests.rs:215,219 snapshots and Stage T
// census.rs FACTORY_SOURCE/OWNER_ENDPOINTS/admission aliases model Copy cells.
// This path moves its stored ledger; NOT a type-level Ledger uniqueness claim.
struct Ticket<'a> {
    ledger: Option<Ledger>,
    cell: &'a mut Cell,
}

impl Ticket<'_> {
    fn into_root(mut self, charge: OwnedExternalCharge) -> Result<OwnedCharged<Context>, NativeError> {
        self.cell.body_calls += 1;
        // Keep ledger in ticket across the LAST fallible inline admission.
        // Closure borrows ticket, rather than capturing an extracted ledger.
        let result = charge.try_build(|_| {
            self.cell.builder_called = true;
            let ledger = self.ledger.take().expect("ticket-owned paid ledger");
            self.cell.terminal = Terminal::Transferred;
            // After this move: no logical failure, seed factory or reconstruction.
            Ok(Context {
                configured: OnceLock::new(),
                ledger: Some(Mutex::new(ledger)),
            })
        });
        if result.is_err() {
            self.cell.terminal = Terminal::PaidInlineRefused;
        }
        result
    }
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        if let Some(mut ledger) = self.ledger.take() {
            ledger.burned = true;
            self.cell.retired_used = Some(ledger.used);
            if std::thread::panicking() {
                self.cell.terminal = Terminal::PaidUnwound;
            } else if self.cell.terminal != Terminal::PaidInlineRefused {
                self.cell.terminal = Terminal::PaidRetired;
            }
            // Real ledger retires here; paid terminal record is not authority.
        }
    }
}

fn armed(cap: u64) -> Cell {
    let mut cell = Cell::startup(HostAdmission::Spent, cap).unwrap();
    cell.arm().unwrap();
    cell
}

fn assert_spent(cell: &mut Cell) {
    assert!(cell.ledger.is_none());
    assert_eq!(cell.arm(), Err(Refusal::Spent));
    assert!(matches!(cell.consume(GENERATION), Err(Refusal::Spent)));
}

#[test]
fn exact_k_transfers_real_ledger_and_later_real_attempt_refuses() {
    let storage = OwnedBudget::new(STORAGE).unwrap();
    let baseline = storage.budget().used_bytes();
    let mut cell = armed(K);
    // Fixture storage setup, not K-covered work. Same proper fixed payload in
    // success and late-refusal fixtures; try_build separately admits inline.
    let charge = storage.charge_external(SourceAdmission::root_control_bytes().unwrap()).unwrap();
    let root = cell.consume(GENERATION).unwrap().into_root(charge).unwrap();
    assert_eq!(cell.terminal, Terminal::Transferred);
    assert_eq!(cell.body_calls, 1);
    assert!(cell.builder_called);
    assert_eq!(cell.retired_used, None);
    assert_eq!(cell.paid, K);
    assert_spent(&mut cell);
    assert!(root.payload().configured.get().is_none());
    {
        let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert_eq!((ledger.used, ledger.limit, ledger.burned), (K, K, false));
    }
    // Real attempt API needs an Arc and genuinely sufficient same-counter
    // control storage. Its positive visits + existing fee cannot fit at K.
    // Arc allocation itself is not a storage-completeness claim here.
    let root = Arc::new(root);
    let controller = storage
        .charge_external(OriginalSourcePlan::primitive_attempt_control_bytes().unwrap())
        .unwrap();
    assert!(matches!(begin_attempt(&root, controller, 1), Err(Error::Work)));
    {
        let ledger = root.payload().ledger.as_ref().unwrap().lock().unwrap();
        assert_eq!((ledger.used, ledger.limit, ledger.burned), (K, K, true));
    }
    assert!(root.payload().configured.get().is_none());
    drop(root);
    assert_eq!(storage.budget().used_bytes(), baseline);
}

#[test]
fn same_k_cap_late_inline_refusal_retires_paid_ticket_without_root_or_retry() {
    let storage = OwnedBudget::new(STORAGE).unwrap();
    let baseline = storage.budget().used_bytes();
    let charge = storage.charge_external(SourceAdmission::root_control_bytes().unwrap()).unwrap();
    // Fill remaining ordinary native capacity: charge exists, but Context's
    // positive inline/padding increment cannot fit. No failure injection.
    let free = STORAGE - storage.budget().used_bytes();
    let blocker = storage
        .charge_external(free - size_of::<OwnedExternalCharge>())
        .unwrap();
    assert_eq!(storage.budget().used_bytes(), STORAGE);
    assert!(size_of::<OwnedCharged<Context>>() > size_of::<OwnedExternalCharge>());
    let mut cell = armed(K); // Same C=K and K as success; only storage differs.
    let result = cell.consume(GENERATION).unwrap().into_root(charge);
    assert!(matches!(result, Err(NativeError::Resource)));
    assert_eq!(cell.terminal, Terminal::PaidInlineRefused);
    assert_eq!(cell.body_calls, 1);
    assert!(!cell.builder_called); // Thus no Context/root was constructed.
    assert_eq!(cell.retired_used, Some(K));
    assert_eq!(cell.paid, K);
    assert_spent(&mut cell);
    // No refund/reissue even once physical admission capacity returns.
    drop(blocker);
    assert_eq!(storage.budget().used_bytes(), baseline);
    assert_spent(&mut cell);
}

#[test]
fn k_minus_one_refuses_before_body_without_spurious_paid_debit() {
    let mut cell = armed(K - 1);
    assert!(matches!(cell.consume(GENERATION), Err(Refusal::Work)));
    assert_eq!(cell.terminal, Terminal::UnpaidCapRefused);
    assert_eq!(cell.paid, 0);
    assert_eq!(cell.body_calls, 0);
    assert!(!cell.builder_called);
    assert_eq!(cell.retired_used, Some(0));
    assert_spent(&mut cell);
    assert_eq!(cell.terminal, Terminal::UnpaidCapRefused);
    assert_eq!(cell.paid, 0);
    assert_eq!(cell.retired_used, Some(0));
}

#[test]
fn modeled_trust_base_checks_do_not_claim_payment() {
    assert!(matches!(Cell::startup(HostAdmission::Missing, K), Err(Refusal::HostAdmission)));
    assert!(matches!(
        Cell::startup(HostAdmission::Spent, BOOTSTRAP_SOURCE_WORK + 1),
        Err(Refusal::Cap)
    ));
    let mut cell = Cell::startup(HostAdmission::Spent, BOOTSTRAP_SOURCE_WORK).unwrap();
    assert!(matches!(cell.consume(GENERATION), Err(Refusal::Unarmed)));
    cell.arm().unwrap();
    assert!(matches!(cell.consume(GENERATION + 1), Err(Refusal::Stale)));
    assert_eq!(cell.terminal, Terminal::Armed);
    assert_eq!(cell.paid, 0);
    assert_eq!(cell.body_calls, 0);
    assert_eq!(cell.ledger.as_ref().unwrap().used, 0);
    assert_eq!(cell.ledger.as_ref().unwrap().limit, BOOTSTRAP_SOURCE_WORK);
    drop(cell.consume(GENERATION).unwrap());
    assert_eq!(cell.paid, K);
    assert_spent(&mut cell);
}

#[test]
fn unused_ticket_retires_real_paid_ledger_without_reissue() {
    let mut cell = armed(K);
    drop(cell.consume(GENERATION).unwrap());
    assert_eq!(cell.terminal, Terminal::PaidRetired);
    assert_eq!(cell.retired_used, Some(K));
    assert_eq!(cell.paid, K);
    assert_eq!(cell.body_calls, 0);
    assert_spent(&mut cell);
}

#[test]
fn unwind_while_ticket_owns_ledger_retires_without_reissue() {
    let mut cell = armed(K);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ticket = cell.consume(GENERATION).unwrap();
        panic!("pre-root paid ticket unwind");
    }));
    assert!(result.is_err());
    assert_eq!(cell.terminal, Terminal::PaidUnwound);
    assert_eq!(cell.retired_used, Some(K));
    assert_eq!(cell.paid, K);
    assert_eq!(cell.body_calls, 0);
    assert_spent(&mut cell);
}

// Separate dormant real-admission predecessor. This is NOT the K fixture's
// arbitrary positive debit, a total Unit1 tariff, or adoption of Stage S/T seed
// overlap. Conditional fixture-only sponsor assumption covers ALL other work:
// issuer/cap checks, recording/assertions, floors/layout arithmetic, checked-add
// and range/Option internals, calls, moves, destruction, allocator/Arc/CAS/locks,
// storage setup and later reservation work. No host payment is fabricated here.
// Q counts only evaluated source-level rejection predicates, at most four;
// the sum predicate is one visit even on overflow. No CPU/stack/RSS claim.
const Q: u64 = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AdmissionEvent {
    Empty,
    Debit,
    Predicate(u8),
    ContextEntry,
    Builder,
    Transfer,
}

struct PredicateCell {
    ledger: Option<Ledger>,
    consumed: bool,
    paid: u64,
    events: [AdmissionEvent; 8],
    count: usize,
    retired: Option<(u64, u64, bool)>,
}

impl PredicateCell {
    fn new(cap: u64) -> Self {
        Self {
            ledger: Some(Ledger { used: 0, limit: cap, burned: false }),
            consumed: false,
            paid: 0,
            events: [AdmissionEvent::Empty; 8],
            count: 0,
            retired: None,
        }
    }

    fn record(&mut self, event: AdmissionEvent) {
        self.events[self.count] = event;
        self.count += 1;
    }

    fn consume(&mut self) -> Result<PredicateTicket<'_>, Error> {
        if self.consumed { return Err(Error::Burned); }
        self.consumed = true;
        let ledger = self.ledger.as_mut().expect("fixture issuer ledger");
        if ledger.limit < Q {
            ledger.burned = true;
            let ledger = self.ledger.take().unwrap();
            self.retired = Some((ledger.used, ledger.limit, ledger.burned));
            return Err(Error::Work);
        }
        // Exclusive fixture transition, before any shared workload predicate.
        ledger.used = Q;
        self.paid = Q;
        self.record(AdmissionEvent::Debit);
        let ledger = self.ledger.take();
        Ok(PredicateTicket { ledger, cell: self })
    }

    fn trace(&self) -> &[AdmissionEvent] { &self.events[..self.count] }
}

// No Clone/Copy on ticket; real Ledger remains Copy for existing S/T contracts.
// Never extract/reconstruct a ledger from paid/limit witness scalars.
struct PredicateTicket<'a> {
    ledger: Option<Ledger>,
    cell: &'a mut PredicateCell,
}

impl PredicateTicket<'_> {
    fn visit(&mut self, index: u8, predicate: impl FnOnce() -> bool) -> bool {
        assert_eq!(self.ledger.as_ref().unwrap().used, Q);
        self.cell.record(AdmissionEvent::Predicate(index));
        predicate()
    }

    // Called by the SAME Context payload expression as legacy/T, inside the
    // genuine try_build closure, only after separate inline admission succeeds.
    fn map(mut self, build: impl FnOnce(Ledger) -> Mutex<Ledger>) -> Option<Mutex<Ledger>> {
        self.cell.record(AdmissionEvent::Builder);
        let ledger = self.ledger.take().expect("paid predecessor ledger");
        self.cell.record(AdmissionEvent::Transfer);
        Some(build(ledger))
    }
}

impl Drop for PredicateTicket<'_> {
    fn drop(&mut self) {
        if let Some(mut ledger) = self.ledger.take() {
            ledger.burned = true;
            self.cell.retired = Some((ledger.used, ledger.limit, ledger.burned));
        }
    }
}

// Shared real Context helper, floor, try_build, and payload; only its ledger
// source type differs. Ticket stays intact across both real admission floors.
macro_rules! predecessor_context_payload {
    (($ledger:ident) ; $payload:expr) => {
        seed_context_helper_item!(seed_emit_item(), predecessor_context_body,
            context_control_bytes, controller, $ledger: PredicateTicket<'_>,
            charged, |_| Ok($payload));
    };
}
seed_context_payload!(predecessor_context_payload(ledger), ledger);

fn predecessor_context(
    controller: OwnedExternalCharge, ledger: PredicateTicket<'_>,
) -> Result<Arc<OwnedCharged<Context>>, Error> {
    ledger.cell.record(AdmissionEvent::ContextEntry);
    predecessor_context_body(controller, ledger)
}

// Instrument only this continuation; production predicates/expansions remain
// verbatim. Both the OR envelope and individual predicates have shared owners.
macro_rules! predecessor_admission_predicates {
    (($controller:ident, $workload:ident, $ticket:ident) ;
        [$($batch:tt)*] [$($input:tt)*] [$($new:tt)*] [$($sum:tt)*]) => {
        seed_admission_body_predicates!((seed_emit_expression(), $controller,
            $workload, [$ticket], root_control_bytes, predecessor_context) ;
            [$ticket.visit(0, || $($batch)*)]
            [$ticket.visit(1, || $($input)*)]
            [$ticket.visit(2, || $($new)*)]
            [$ticket.visit(3, || $($sum)*)])
    };
}

impl SourceAdmission {
    fn new_predecessor(
        controller: OwnedExternalCharge, workload: DecoderWorkload,
        mut ticket: PredicateTicket<'_>,
    ) -> Result<Self, Error> {
        seed_admission_predicates!(predecessor_admission_predicates(controller, workload, ticket),
            workload, [|n| n > 40])
    }
}

fn predecessor_workload() -> DecoderWorkload {
    DecoderWorkload { batch: 1, max_input_tokens: 32, max_new_tokens: 8 }
}

fn predecessor_charge(storage: &OwnedBudget) -> OwnedExternalCharge {
    storage.charge_external(SourceAdmission::root_control_bytes().unwrap()).unwrap()
}

const ALL_PREDICATES: [AdmissionEvent; 5] = [
    AdmissionEvent::Debit,
    AdmissionEvent::Predicate(0), AdmissionEvent::Predicate(1),
    AdmissionEvent::Predicate(2), AdmissionEvent::Predicate(3),
];
const CONSTRUCTED: [AdmissionEvent; 8] = [
    AdmissionEvent::Debit,
    AdmissionEvent::Predicate(0), AdmissionEvent::Predicate(1),
    AdmissionEvent::Predicate(2), AdmissionEvent::Predicate(3),
    AdmissionEvent::ContextEntry, AdmissionEvent::Builder, AdmissionEvent::Transfer,
];

// Independent literal expression pins without heap formatting.
macro_rules! predecessor_predicate_pin {
    (() ; [$($batch:tt)*] [$($input:tt)*] [$($new:tt)*] [$($sum:tt)*]) => {
        const PREDICATE_SOURCE: [&str; 4] = [
            stringify!($($batch)*), stringify!($($input)*),
            stringify!($($new)*), stringify!($($sum)*),
        ];
    };
}
seed_admission_predicates!(predecessor_predicate_pin(), workload, [|n| n > 40]);

#[test]
fn predecessor_predicates_keep_independent_source_pins() {
    let expected = [
        stringify!(workload.batch != 1),
        stringify!(workload.max_input_tokens == 0),
        stringify!(!(1..=8).contains(&workload.max_new_tokens)),
        stringify!(workload.max_input_tokens.checked_add(workload.max_new_tokens).is_none_or(|n| n > 40)),
    ];
    // Macro-forwarded stringify! may space punctuation differently from a literal.
    for (actual, expected) in PREDICATE_SOURCE.into_iter().zip(expected) {
        assert!(
            actual.split_ascii_whitespace().flat_map(str::bytes)
                .eq(expected.split_ascii_whitespace().flat_map(str::bytes)),
            "predicate changed: {actual:?} != {expected:?}",
        );
    }
}

#[test]
fn predecessor_exact_q_real_admission_and_one_short_no_entry() {
    let storage = OwnedBudget::new(STORAGE).unwrap();
    let baseline = storage.budget().used_bytes();
    let mut cell = PredicateCell::new(Q);
    let admission = SourceAdmission::new_predecessor(
        predecessor_charge(&storage), predecessor_workload(), cell.consume().unwrap(),
    ).unwrap();
    assert_eq!(cell.trace(), CONSTRUCTED);
    assert_eq!(cell.paid, 4); // Independent literal, not a derived tariff.
    assert_eq!(cell.retired, None);
    assert!(cell.ledger.is_none());
    assert!(matches!(cell.consume(), Err(Error::Burned)));
    assert_eq!(admission.append_ledger_for_test().unwrap(), (4, 4, false));
    assert!(!admission.reserved);
    assert!(admission.root.payload().configured.get().is_none());
    drop(admission);
    assert_eq!(storage.budget().used_bytes(), baseline);

    let mut cell = PredicateCell::new(Q - 1);
    // Controller is fixture setup and retires normally on unpaid refusal.
    let charge = predecessor_charge(&storage);
    let result = (|| SourceAdmission::new_predecessor(
        charge, predecessor_workload(), cell.consume()?,
    ))();
    assert!(matches!(result, Err(Error::Work)));
    assert_eq!(cell.trace(), []);
    assert_eq!(cell.paid, 0);
    assert_eq!(cell.retired, Some((0, 3, true)));
    assert!(matches!(cell.consume(), Err(Error::Burned)));
    assert_eq!(storage.budget().used_bytes(), baseline);
}

#[test]
fn predecessor_shared_predicate_order_short_circuit_and_maximum() {
    let storage = OwnedBudget::new(STORAGE).unwrap();
    let baseline = storage.budget().used_bytes();
    // Independent expected path lengths: batch, input, range, checked sum.
    // Two range endpoints, over-limit sum and overflow all retain real logic.
    for (batch, input, new, visits) in [
        (2, 32, 8, 1), (1, 0, 8, 2),
        (1, 32, 0, 3), (1, 32, 9, 3),
        (1, 33, 8, 4), (1, u64::MAX, 1, 4),
    ] {
        let mut cell = PredicateCell::new(Q);
        let result = SourceAdmission::new_predecessor(
            predecessor_charge(&storage),
            DecoderWorkload { batch, max_input_tokens: input, max_new_tokens: new },
            cell.consume().unwrap(),
        );
        assert!(matches!(result, Err(Error::Capacity)));
        assert_eq!(cell.trace(), &ALL_PREDICATES[..1 + visits]);
        assert_eq!(cell.paid, 4); // Short circuit never refunds unused visits.
        assert_eq!(cell.retired, Some((4, 4, true)));
        assert!(matches!(cell.consume(), Err(Error::Burned)));
        assert_eq!(storage.budget().used_bytes(), baseline);
    }
}

#[test]
fn predecessor_q_plus_two_vs_one_real_phase_debit_and_burn() {
    let storage = OwnedBudget::new(STORAGE).unwrap();
    let baseline = storage.budget().used_bytes();
    for (cap, succeeds, expected_used) in [(Q + 2, true, 6), (Q + 1, false, 4)] {
        let mut cell = PredicateCell::new(cap);
        let mut admission = SourceAdmission::new_predecessor(
            predecessor_charge(&storage), predecessor_workload(), cell.consume().unwrap(),
        ).unwrap();
        assert_eq!(cell.trace(), CONSTRUCTED);
        assert_eq!(admission.append_ledger_for_test().unwrap(), (4, cap, false));
        let controller = storage.charge_external(
            OriginalSourcePlan::primitive_attempt_control_bytes().unwrap(),
        ).unwrap();
        let result = admission.reserve_bootstrap_phase(controller, 1);
        if succeeds {
            let phase = result.unwrap();
            assert!(Arc::ptr_eq(&phase.attempt.root, &admission.root));
            assert_eq!(admission.append_ledger_for_test().unwrap(), (6, 6, false));
            assert!(admission.reserved);
            drop(phase); // Genuine uncommitted attempt burns this same root.
        } else {
            assert!(matches!(result, Err(Error::Work)));
            assert!(!admission.reserved);
        }
        assert_eq!(admission.append_ledger_for_test().unwrap(), (expected_used, cap, true));
        let controller = storage.charge_external(
            OriginalSourcePlan::primitive_attempt_control_bytes().unwrap(),
        ).unwrap();
        assert!(matches!(admission.reserve_bootstrap_phase(controller, 1), Err(Error::Burned)));
        drop(admission);
        assert_eq!(storage.budget().used_bytes(), baseline);
    }
}

#[test]
fn predecessor_late_inline_refusal_keeps_paid_ticket_until_retirement() {
    let storage = OwnedBudget::new(STORAGE).unwrap();
    let baseline = storage.budget().used_bytes();
    let charge = predecessor_charge(&storage);
    let free = STORAGE - storage.budget().used_bytes();
    let blocker = storage.charge_external(free - size_of::<OwnedExternalCharge>()).unwrap();
    assert_eq!(storage.budget().used_bytes(), STORAGE);
    let mut cell = PredicateCell::new(Q);
    let result = SourceAdmission::new_predecessor(
        charge, predecessor_workload(), cell.consume().unwrap(),
    );
    assert!(matches!(result, Err(Error::Native(NativeError::Resource))));
    assert_eq!(cell.trace(), [
        AdmissionEvent::Debit,
        AdmissionEvent::Predicate(0), AdmissionEvent::Predicate(1),
        AdmissionEvent::Predicate(2), AdmissionEvent::Predicate(3),
        AdmissionEvent::ContextEntry,
    ]);
    assert_eq!(cell.paid, 4);
    assert_eq!(cell.retired, Some((4, 4, true)));
    assert!(matches!(cell.consume(), Err(Error::Burned)));
    drop(blocker);
    assert_eq!(storage.budget().used_bytes(), baseline);
}
