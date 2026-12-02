//! Passive, thread-scoped evidence for the real compact publisher fixture.
//! Integer identities only: no authority, root Arc, grant, or charge is retained.
use super::*;
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Snapshot {
    pub root: usize,
    pub ledger: usize,
    pub balance: Option<(u64, u64, bool)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    RequestQuoteRefused {
        before_first: Snapshot, after_first: Snapshot, first: u64,
        // Input remainder, not a returned base/request quote. The failed
        // source_work call exposes neither of those produced quantities.
        remaining: u64, failure: RequestQuoteFailure,
    },
    FinalQuoteRefused {
        snapshot: Snapshot, first: u64, quoted_base: u64, quoted_request: u64,
        failure: FinalQuoteFailure,
    },
    FinalDebitRefused {
        before: Snapshot, after: Snapshot, amount: u64, error: Error,
        first: u64, quoted_base: u64, quoted_request: u64,
    },
    ChargeSplitRefused {
        snapshot: Snapshot, payload_before: usize, requested: usize,
        error: NativeError,
    },
    FailureCleanup { snapshot: Snapshot },
    FinalDebit {
        before_first: Snapshot, before: Snapshot, after: Snapshot,
        first: u64, quoted_base: u64, quoted_request: u64, amount: u64, total: u64,
    },
    Grant { snapshot: Snapshot },
    Installed { snapshot: Snapshot, plan: usize, grant_root: Option<usize>, origin_installed: bool },
    GraphEntry { snapshot: Snapshot, plan: usize, cursor: usize },
    CursorZeroDispatched { snapshot: Snapshot, plan: usize },
    Unfunded { snapshot: Snapshot, plan: usize, cursor: usize },
    InnerDispatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestQuoteFailure { WorkLimit, Overflow, Other }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FinalQuoteFailure { Addition, Subtraction }

impl Event {
    fn refused_snapshot(self) -> Option<Snapshot> {
        match self {
            Self::RequestQuoteRefused { after_first, .. } => Some(after_first),
            Self::FinalQuoteRefused { snapshot, .. }
                | Self::ChargeSplitRefused { snapshot, .. } => Some(snapshot),
            Self::FinalDebitRefused { after, .. } => Some(after),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Preparation {
    before_first: Snapshot,
    after_first: Snapshot,
    first: u64,
    remaining: u64,
}

thread_local! {
    static EVENTS: RefCell<Option<Vec<Event>>> = const { RefCell::new(None) };
    static PREPARING: RefCell<Option<Preparation>> = const { RefCell::new(None) };
}

pub(crate) struct Scope {
    // Scope owns thread-local state and must never move to another thread.
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl Scope {
    pub(crate) fn start() -> Self {
        EVENTS.with(|events| {
            let mut events = events.borrow_mut();
            assert!(events.is_none(), "nested authenticated entry witness");
            *events = Some(Vec::new());
        });
        Self { _thread: std::marker::PhantomData }
    }

    pub(crate) fn events(&self) -> Vec<Event> {
        EVENTS.with(|events| events.borrow().as_ref().expect("active witness").clone())
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        PREPARING.with(|preparing| { preparing.borrow_mut().take(); });
        EVENTS.with(|events| { events.borrow_mut().take(); });
    }
}

fn record(make: impl FnOnce() -> Event) {
    EVENTS.with(|events| {
        if let Some(events) = events.borrow_mut().as_mut() {
            let event = make();
            let entry_root = match event {
                Event::Grant { snapshot } | Event::Installed { snapshot, .. }
                    | Event::GraphEntry { snapshot, .. }
                    | Event::CursorZeroDispatched { snapshot, .. }
                    | Event::Unfunded { snapshot, .. } =>
                    Some(snapshot.root),
                _ => None,
            };
            // InnerDispatch is the existing gateway before gather/Plan/RMS.
            // This is a scoped test assertion, never a production admission gate.
            for refused in events.iter().filter_map(|event| event.refused_snapshot()) {
                assert!(!(entry_root == Some(refused.root)
                    || matches!(event, Event::InnerDispatch)),
                    "refused request reached grant/entry/inner dispatch: {event:?}");
            }
            events.push(event);
        }
    });
}

fn snapshot(root: &Arc<OwnedCharged<Context>>) -> Snapshot {
    let ledger = root.payload().ledger.as_ref();
    Snapshot {
        root: Arc::as_ptr(root) as usize,
        ledger: ledger.map_or(0, |ledger| std::ptr::from_ref(ledger) as usize),
        // Observe only; never recover/clear poison or alter a ledger.
        balance: ledger.and_then(|ledger| ledger.lock().ok()
            .map(|ledger| (ledger.used, ledger.limit, ledger.burned))),
    }
}

pub(crate) fn native_plan_snapshot(plan: &OriginalSourcePlan) -> Snapshot {
    snapshot(plan.root())
}

pub(super) fn before_debit(root: &Arc<OwnedCharged<Context>>) -> Option<Snapshot> {
    EVENTS.with(|events| events.borrow().as_ref().map(|_| snapshot(root)))
}

pub(super) struct Preparing;
impl Drop for Preparing {
    fn drop(&mut self) {
        PREPARING.with(|preparing| { preparing.borrow_mut().take(); });
    }
}

pub(super) fn preparing(
    root: &Arc<OwnedCharged<Context>>, before_first: Option<Snapshot>,
    first: u64, remaining: u64,
) -> Preparing {
    if let Some(before_first) = before_first {
        PREPARING.with(|preparing| {
            assert!(preparing.borrow().is_none(), "nested request preparation");
            *preparing.borrow_mut() = Some(Preparation {
                before_first, after_first: snapshot(root), first, remaining,
            });
        });
    }
    Preparing
}

pub(super) fn request_quote_refused(failure: RequestQuoteFailure) {
    PREPARING.with(|preparing| {
        if let Some(p) = *preparing.borrow() {
            record(|| Event::RequestQuoteRefused {
                before_first: p.before_first, after_first: p.after_first,
                first: p.first, remaining: p.remaining, failure,
            });
        }
    });
}

pub(super) fn final_quote_refused(
    root: &Arc<OwnedCharged<Context>>, first: u64, quoted_base: u64,
    quoted_request: u64, failure: FinalQuoteFailure,
) {
    record(|| Event::FinalQuoteRefused {
        snapshot: snapshot(root), first, quoted_base, quoted_request, failure,
    });
}

pub(super) fn final_debit_refused(
    root: &Arc<OwnedCharged<Context>>, before: Option<Snapshot>, amount: u64, error: Error,
    first: u64, quoted_base: u64, quoted_request: u64,
) {
    record(|| Event::FinalDebitRefused {
        before: before.expect("scoped final debit snapshot"), after: snapshot(root), amount, error,
        first, quoted_base, quoted_request,
    });
}

pub(super) fn charge_split_refused(
    root: &Arc<OwnedCharged<Context>>, payload_before: usize, requested: usize, error: NativeError,
) {
    record(|| Event::ChargeSplitRefused { snapshot: snapshot(root), payload_before, requested, error });
}

pub(super) fn failure_cleanup(root: &Arc<OwnedCharged<Context>>) {
    // Only a refusal already observed on this root can produce cleanup evidence.
    // No root/ledger reference survives this call.
    EVENTS.with(|events| {
        let mut events = events.borrow_mut();
        let Some(events) = events.as_mut() else { return };
        let refused = events.last().and_then(|event| event.refused_snapshot());
        if refused.is_some_and(|s| s.root == Arc::as_ptr(root) as usize) {
            let after = snapshot(root);
            let before = refused.unwrap();
            assert_eq!(after.ledger, before.ledger, "refusal cleanup changed ledger");
            if let Some((used, limit, burned)) = after.balance {
                assert!(burned, "refusal cleanup did not burn original ledger");
                if let Some((before_used, before_limit, _)) = before.balance {
                    assert_eq!((used, limit), (before_used, before_limit),
                        "refusal cleanup refunded or reset original ledger");
                }
            }
            events.push(Event::FailureCleanup { snapshot: after });
        }
    });
}

// Sole caller is the successful exact final (complete - first) debit site.
// No generic debit hook: an earlier payment cannot produce this event.
pub(super) fn final_debit(
    root: &Arc<OwnedCharged<Context>>, before_first: Option<Snapshot>, before: Option<Snapshot>,
    first: u64, quoted_base: u64, quoted_request: u64, amount: u64, total: u64,
) {
    record(|| Event::FinalDebit {
        before_first: before_first.expect("scoped first debit snapshot"),
        before: before.expect("scoped final debit snapshot"),
        after: snapshot(root), first, quoted_base, quoted_request, amount, total,
    });
}

pub(super) fn grant(grant: &RequestContinuationGrant) {
    record(|| Event::Grant { snapshot: snapshot(&grant.root) });
}

pub(super) fn installed(source: &AttachedRequestSource) {
    record(|| Event::Installed {
        snapshot: snapshot(source.plan.root()),
        plan: Arc::as_ptr(&source.plan) as usize,
        grant_root: source.grant.as_ref().map(|grant| Arc::as_ptr(&grant.root) as usize),
        origin_installed: source.origin_installed,
    });
}

pub(crate) fn graph_entry(plan: &OriginalSourcePlan, cursor: usize) {
    record(|| Event::GraphEntry {
        snapshot: snapshot(plan.root()), plan: std::ptr::from_ref(plan) as usize, cursor,
    });
}

pub(crate) fn unfunded(plan: &OriginalSourcePlan, cursor: usize) {
    record(|| Event::Unfunded {
        snapshot: snapshot(plan.root()), plan: std::ptr::from_ref(plan) as usize, cursor,
    });
}

pub(crate) fn cursor_zero_dispatched(plan: &OriginalSourcePlan) {
    record(|| Event::CursorZeroDispatched {
        snapshot: snapshot(plan.root()),
        plan: plan as *const OriginalSourcePlan as usize,
    });
}

pub(crate) fn inner_dispatch() {
    record(|| Event::InnerDispatch);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authenticated_entry_witness_scope_cleanup_on_unwind_and_inactive_noop() {
        // No counterfeit refusal, debit or authority. Only exercise observer
        // lifetime; real request refusal is covered by byte_ingress's lifecycle.
        inner_dispatch();
        let scope = Scope::start();
        assert!(scope.events().is_empty());
        drop(scope);
        let panic = std::panic::catch_unwind(|| {
            let scope = Scope::start();
            inner_dispatch();
            assert_eq!(scope.events(), [Event::InnerDispatch]);
            panic!("observer cleanup");
        });
        assert!(panic.is_err());
        let scope = Scope::start();
        assert!(scope.events().is_empty());
        PREPARING.with(|preparing| assert!(preparing.borrow().is_none()));
    }
}
