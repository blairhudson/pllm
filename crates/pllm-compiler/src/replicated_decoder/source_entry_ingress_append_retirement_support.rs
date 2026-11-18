//! Diagnostic sponsorship only. No probe grants admission or authenticated funding.
//! Arm only after the genuine append prefix, then fail append and explicitly retire.
use super::*;
use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct ProbeId(u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::replicated_decoder) enum Point {
    #[default]
    Dormant,
    TypedPrefixReached,
    AttemptBeforePayloadDrop,
    PayloadDropEnter,
    SnapshotsFieldDropReturned,
    EncodedWriterFieldDropReturned,
    RawWriterFieldDropReturned,
    AllCollectionFieldsDropReturned,
    AttemptAfterPayloadDrop,
    BeforeTensorClear,
    AfterTensorClear,
    BeforeNormClear,
    AfterNormClear,
    AttemptCleanupReturned,
    BeforeManifestCharge,
    AfterManifestCharge,
    BeforeCollectionCharge,
    AfterCollectionCharge,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct HeaderFacts {
    pub failed: bool,
    pub payload: bool,
    pub tensors: usize,
    pub norms: usize,
    pub manifest_bytes: usize,
    pub collection_bytes: usize,
    pub counter: usize,
    pub original: usize,
    pub directory: usize,
    pub guards_same_counter: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct PayloadFacts {
    pub snapshots: usize,
    pub capacity: usize,
    pub writer: bool,
    pub raw_writer: bool,
    pub scan: bool,
    pub gamma: bool,
    pub norms: bool,
    pub cursor: usize,
    pub offset: usize,
    pub counter: usize,
    pub directory: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::replicated_decoder) struct Event {
    pub point: Point,
    pub header: HeaderFacts,
    pub payload: PayloadFacts,
    pub used: usize,
}

pub(in crate::replicated_decoder) const CAPACITY: usize = 32;
#[derive(Clone, Copy, Debug)]
pub(in crate::replicated_decoder) struct Trace {
    pub events: [Event; CAPACITY],
    pub len: usize,
    pub invalid: bool,
    pub fault_pending: bool,
    pub initial: HeaderFacts,
    pub baseline: usize,
    pub clone_bytes: usize,
}
struct Registration {
    id: ProbeId,
    observer: OwnedBudget,
    trace: Trace,
    disabled: bool,
}
thread_local! {
    static SLOT: RefCell<Option<Registration>> = const { RefCell::new(None) };
    // Separate from SLOT: a failed RefCell borrow must still invalidate evidence.
    static INVALID: Cell<bool> = const { Cell::new(false) };
    static NEXT_ID: Cell<u64> = const { Cell::new(1) };
}
fn invalid() { let _ = INVALID.try_with(|v| v.set(true)); }

// No allocation, formatting, assertion or panic in any observed destructor.
fn access<R>(id: ProbeId, f: impl FnOnce(&mut Registration) -> R) -> Option<R> {
    if id.0 == 0 { return None; }
    match SLOT.try_with(|slot| {
        let Ok(mut slot) = slot.try_borrow_mut() else { invalid(); return None; };
        match slot.as_mut() {
            Some(r) if r.id == id && !r.disabled => Some(f(r)),
            _ => None,
        }
    }) {
        Ok(value) => value,
        Err(_) => { invalid(); None }
    }
}
fn push(r: &mut Registration, point: Point, header: HeaderFacts, payload: PayloadFacts) {
    if r.trace.len >= CAPACITY { invalid(); return; }
    r.trace.events[r.trace.len] = Event {
        point, header, payload, used: r.observer.budget().used_bytes(),
    };
    r.trace.len += 1;
}

/// ID-only field witness; it never owns any observed resource.
pub(in crate::replicated_decoder) struct Sentinel {
    id: AtomicU64,
    point: Point,
}
impl Sentinel {
    pub fn dormant() -> Self { Self { id: AtomicU64::new(0), point: Point::Dormant } }
    pub fn armed(id: ProbeId, point: Point) -> Self { Self { id: AtomicU64::new(id.0), point } }
    // ID labels only: no resource data or observer state is published through
    // this atomic. Actual registration/fault/trace remains thread-local.
    pub fn id(&self) -> ProbeId { ProbeId(self.id.load(Ordering::Relaxed)) }
    fn disarm(&self) { self.id.store(0, Ordering::Relaxed); }
}
impl Drop for Sentinel {
    fn drop(&mut self) {
        access(self.id(), |r| push(r, self.point, HeaderFacts::default(), PayloadFacts::default()));
    }
}

pub(in crate::replicated_decoder) fn snapshot<T>(owner: &SourceCollector<T>) -> HeaderFacts {
    let h = &owner.header;
    HeaderFacts {
        failed: h.failed, payload: owner.payload.is_some(),
        tensors: h.manifest.tensors.len(), norms: h.manifest.norms.len(),
        manifest_bytes: h.manifest_charge.charged_bytes(),
        collection_bytes: h.collection_charge.charged_bytes(),
        counter: h.root.budget() as *const _ as usize,
        original: h.original.plan() as *const _ as usize,
        directory: h.directory.as_ref().map_or(0, |d| Arc::as_ptr(d) as usize),
        guards_same_counter: h.manifest_charge.is_for(h.root.budget())
            && h.collection_charge.is_for(h.root.budget())
            && h.controller.is_for(h.root.budget())
            && std::ptr::eq(h.root.budget(), h.original.budget()),
    }
}

/// Thread-affine external lifetime; holds no payload/Header/map loans.
pub(in crate::replicated_decoder) struct Scope {
    id: ProbeId,
    _thread: PhantomData<Rc<()>>,
}
impl Scope {
    pub fn trace(&self) -> Result<Trace, &'static str> {
        let mut trace = access(self.id, |r| r.trace).ok_or("retirement observer unavailable")?;
        trace.invalid |= INVALID.try_with(Cell::get).unwrap_or(true);
        Ok(trace)
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        // Unregister/disarm first; only then drop the one diagnostic root clone.
        let removed = SLOT.try_with(|slot| {
            let Ok(mut slot) = slot.try_borrow_mut() else { invalid(); return None; };
            if slot.as_ref().is_some_and(|r| r.id == self.id) { slot.take() } else { None }
        });
        if let Ok(removed) = removed { drop(removed); } else { invalid(); }
    }
}

/// Callback may set only compact-local test sentinel IDs. No mutable guard API.
/// Scope exists before callback: panic rolls registration back without a leaked fault.
pub(in crate::replicated_decoder) fn arm<T>(
    owner: &mut SourceCollector<T>, payload_counter: usize, payload_directory: usize,
    fault: bool, setup: impl FnOnce(&mut T, ProbeId),
) -> Result<Scope, &'static str> {
    let initial = snapshot(owner);
    if !initial.payload || initial.failed || !initial.guards_same_counter
        || initial.counter != payload_counter || initial.directory != payload_directory
        || owner.header.retirement_manifest_before.id().0 != 0
    { return Err("retirement arm requires intact same-counter genuine collector"); }
    let idle = SLOT.try_with(|s| s.try_borrow().map(|s| s.is_none()).unwrap_or(false))
        .unwrap_or(false);
    if !idle { return Err("nested retirement observer"); }
    let id = NEXT_ID.try_with(|n| {
        let id = n.get();
        if id != 0 { n.set(id.checked_add(1).unwrap_or(0)); }
        ProbeId(id)
    }).map_err(|_| "retirement TLS unavailable")?;
    if id.0 == 0 { return Err("retirement ID exhausted"); }
    let before_clone = owner.header.root.budget().used_bytes();
    let observer = owner.header.root.try_clone().map_err(|_| "diagnostic root sponsorship refused")?;
    let baseline = observer.budget().used_bytes();
    let clone_bytes = baseline.checked_sub(before_clone).ok_or("diagnostic clone accounting")?;
    if clone_bytes != size_of::<OwnedBudget>()
        || !owner.header.manifest_charge.is_for(observer.budget())
        || !owner.header.collection_charge.is_for(observer.budget())
    { return Err("diagnostic clone counter mismatch"); }
    INVALID.try_with(|v| v.set(false)).map_err(|_| "retirement TLS unavailable")?;
    let registration = Registration {
        id, observer, disabled: false,
        trace: Trace { events: [Event::default(); CAPACITY], len: 0, invalid: false,
            fault_pending: fault, initial, baseline, clone_bytes },
    };
    SLOT.try_with(|s| {
        let mut s = s.try_borrow_mut().map_err(|_| "retirement TLS busy")?;
        if s.is_some() { return Err("nested retirement observer"); }
        *s = Some(registration);
        Ok(())
    }).map_err(|_| "retirement TLS unavailable")??;
    let scope = Scope { id, _thread: PhantomData };
    // No fallible operations after instrumentation callback and before return.
    setup(owner.payload.as_mut().ok_or("missing retirement payload")?, id);
    let h = &mut owner.header;
    h.retirement_manifest_before = Sentinel::armed(id, Point::BeforeManifestCharge);
    h.retirement_manifest_after = Sentinel::armed(id, Point::AfterManifestCharge);
    h.retirement_collection_before = Sentinel::armed(id, Point::BeforeCollectionCharge);
    h.retirement_collection_after = Sentinel::armed(id, Point::AfterCollectionCharge);
    Ok(scope)
}

pub(super) fn attempt<T>(owner: &SourceCollector<T>, point: Point) {
    let id = owner.header.retirement_manifest_before.id();
    if id.0 == 0 { return; }
    let facts = snapshot(owner);
    access(id, |r| {
        if facts.counter != r.trace.initial.counter || facts.original != r.trace.initial.original
            || facts.directory != r.trace.initial.directory || !facts.guards_same_counter
        { invalid(); }
        push(r, point, facts, PayloadFacts::default());
    });
}

pub(in crate::replicated_decoder) fn payload(id: ProbeId, point: Point, facts: PayloadFacts) {
    access(id, |r| {
        if facts.counter != r.trace.initial.counter || facts.directory != r.trace.initial.directory {
            invalid();
        }
        push(r, point, HeaderFacts::default(), facts);
    });
}

pub(in crate::replicated_decoder) fn checkpoint(id: ProbeId, facts: PayloadFacts) {
    let fault = access(id, |r| {
        if !r.trace.fault_pending { return false; }
        r.trace.fault_pending = false;
        if facts.counter != r.trace.initial.counter || facts.directory != r.trace.initial.directory {
            invalid();
        }
        push(r, Point::TypedPrefixReached, HeaderFacts::default(), facts);
        true
    }).unwrap_or(false);
    // All TLS borrows and one-shot fault state are released before intentional unwind.
    if fault { panic!("typed append exact retirement checkpoint"); }
}

/// Consuming transitions are outside this diagnostic scenario. Never mistake
/// unbound remainder sentinels or a replacement zero lease for actual release.
pub(super) fn consuming_transition(h: &SourceHeaderEntry) {
    let id = h.retirement_manifest_before.id();
    access(id, |r| { invalid(); r.disabled = true; r.trace.fault_pending = false; });
    h.retirement_manifest_before.disarm();
    h.retirement_manifest_after.disarm();
    h.retirement_collection_before.disarm();
    h.retirement_collection_after.disarm();
}
