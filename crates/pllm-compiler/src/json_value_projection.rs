//! Dormant C9 projection. Capacity is not extraction work or source authority.

use super::*;
use std::mem::align_of;

// Inert local return description; not called by capture, funding or admission.
#[allow(dead_code)]
#[path = "json_value_projection_capture_return_quote.rs"]
mod capture_return_quote;

// Inert continuation only; no payer, admission or production quotation caller.
#[allow(dead_code)]
#[path = "json_value_projection_local_output_handoff_quote.rs"]
mod local_output_handoff_quote;

/// Dormant extraction subtotal, not a funded quote or permission to execute.
/// Qualified only under all four leaves' pinned toolchain/dependency/ABI terms.
/// Lookup owns the 17 key searches, not their semantic consumers. Observer tail
/// owns observe's call/return and selector semantics, not key searches. Capture
/// return starts at Run's returned Result and observe's returned facts, ending
/// at Capture::build's Y. Handoff starts at build_fn's forwarding of that Y,
/// ending at construct_local's Z. Alternative arms are all prepaid once.
///
/// Explicitly excludes pre-capture entry, quotation/reservation, Run work, builder
/// invocation, budget accessor and inline growth; Value/raw retirement, drop glue,
/// allocator, unwind, charge release and following FundedQuote/caller terms.
/// Existing logical cell-retirement rows and explicit drop's argument-only row
/// remain in their leaves: neither qualifies actual destruction. No unused leaf
/// allowance can be lent to another operation. This is not admission/CPU fuel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct C9ExtractionSubtotal {
    lookup_rows: [u128; 17],
    lookup: u64,
    selector: u64,
    facts: u64,
    observer_tail: u64,
    capture_return: capture_return_quote::CaptureReturnOnly,
    local_output_handoff: local_output_handoff_quote::LocalOutputHandoffOnly,
    total: u64,
}

const fn extraction_total(parts: [u64; 4]) -> Result<u64, crate::logical_quote::QuoteError> {
    let mut total = 0u64;
    let mut i = 0;
    while i < parts.len() {
        total = match total.checked_add(parts[i]) {
            Some(n) => n, None => return Err(crate::logical_quote::QuoteError::Overflow),
        };
        i += 1;
    }
    Ok(total)
}

// Pure arithmetic for a separately justified member bound, never a tree scan.
const fn quote_c9_extraction_subtotal(m: u128)
    -> Result<C9ExtractionSubtotal, crate::logical_quote::QuoteError>
{
    let (lookup_rows, [lookup, selector, facts, observer_tail]) =
        match ExperimentProjection::extraction_observation_parts(m) {
            Ok(q) => q, Err(e) => return Err(e),
        };
    let capture_return = match capture_return_quote::FIXED_CAPTURE_RETURN_ONLY {
        Ok(q) => q, Err(e) => return Err(e),
    };
    let local_output_handoff = match local_output_handoff_quote::FIXED_LOCAL_OUTPUT_HANDOFF_ONLY {
        Ok(q) => q, Err(e) => return Err(e),
    };
    let total = match extraction_total([
        lookup, observer_tail, capture_return.total, local_output_handoff.total,
    ]) {
        Ok(n) => n, Err(e) => return Err(e),
    };
    Ok(C9ExtractionSubtotal { lookup_rows, lookup, selector, facts, observer_tail,
        capture_return, local_output_handoff, total })
}

// Actual Original byte-import provider: internally derives its bound with the
// ordinary byte grammar helper from the real C9 ceiling. This implication holds
// only after that import succeeds; it is NOT a certificate for an arbitrary tree.
// No duplicate byte cap, fabricated authority, issuer, debit or operational use.
const FIXED_C9_EXTRACTION_SUBTOTAL: Result<C9ExtractionSubtotal, crate::logical_quote::QuoteError> =
    quote_c9_extraction_subtotal(crate::original_source::IMPORTED_EXPERIMENT_OBJECT_BOUND.members() as u128);

#[cfg(test)]
#[path = "json_value_projection_extraction_subtotal_tests.rs"]
mod extraction_subtotal_tests;

mod sealed {
    pub trait Marker {}
    impl Marker for super::ExperimentProjection {}
}

/// Nominal slot sealed here; its sole implementation lives with decoder policy.
pub(crate) enum ExperimentProjection {}

pub(crate) trait Projection: sealed::Marker + 'static {
    type Facts: Copy + 'static;
    /// Reviewed logical observer controls, not allocator/native stack bytes.
    type Controls;
    fn observe(value: &Value) -> Self::Facts;
}

/// Not an import permit. Field order retires facts then raw before outer charge.
pub(crate) struct Projected<F> {
    facts: F,
    c9_work: u128,
    original: OwnedCharged<Vec<u8>>,
}

impl<F> Projected<F> {
    pub(crate) fn facts(&self) -> &F {
        &self.facts
    }

    pub(crate) fn c9_work(&self) -> u128 {
        self.c9_work
    }

    pub(crate) fn raw(&self) -> &[u8] {
        self.original.payload()
    }

    pub(crate) fn raw_capacity(&self) -> usize {
        self.original.payload().capacity()
    }
}

pub(crate) type Output<P> = OwnedCharged<Projected<<P as Projection>::Facts>>;

// Private, linear, no production issuer. Cut B must supply the actual payer;
// there is no separately transferable receipt, nor any unpaid production entry.
#[repr(transparent)]
struct FundedQuote(ValueQuote);

impl FundedQuote {
    fn construct<P: Projection>(self) -> Result<Output<P>, Error> {
        construct_local::<P>(self.0)
    }
}

#[cfg(test)]
pub(crate) fn construct_for_test<P: Projection>(quote: ValueQuote) -> Result<Output<P>, Error> {
    // Deliberately does not create FundedQuote or simulate any debit/phase.
    construct_local::<P>(quote)
}

struct Capture<'a> {
    original: OwnedCharged<Vec<u8>>,
    limits: Limits,
    counts: SourceCounts,
    work: Work,
    failure: &'a mut Option<Error>,
}

impl Capture<'_> {
    fn build<P: Projection>(self) -> Result<Projected<P::Facts>, NativeError> {
        match (Run {
            original: &self.original,
            limits: self.limits,
            counts: self.counts,
            work: self.work,
        })
        .run()
        {
            Ok(value) => {
                let facts = {
                    // The actual Value local must be newer than the sentinel,
                    // also when the observer panics with partial facts.
                    #[cfg(test)]
                    let retired = probes::AfterValue(&self.original);
                    #[cfg(test)]
                    #[allow(clippy::redundant_locals)]
                    let value = value;
                    #[cfg(test)]
                    probes::mark(probes::Kind::Observe);
                    let facts = P::observe(&value);
                    drop(value);
                    #[cfg(test)]
                    drop(retired);
                    facts
                };
                #[cfg(test)]
                probes::mark(probes::Kind::BeforeOutput);
                Ok(Projected {
                    facts,
                    c9_work: self.work.total,
                    original: self.original,
                })
            }
            Err(error) => {
                *self.failure = Some(error);
                Err(NativeError::Resource)
            }
        }
    }
}

fn build_fn<P: Projection>(
    capture: Capture<'_>,
) -> impl FnOnce(&Budget) -> Result<Projected<P::Facts>, NativeError> + '_ {
    move |_| capture.build::<P>()
}

// One lexical mapper for execution and layout quotation. Keep the original
// shared capture and eager default evaluation; a saved parser error wins.
fn error_mapper(failure: &Option<Error>) -> impl FnOnce(NativeError) -> Error + '_ {
    move |native| failure.unwrap_or(Error::Native(native))
}

// Query actual closure type without making a closure or moving original bytes.
const fn closure_slot<'a, C>(_: fn(Capture<'a>) -> C) -> Result<usize, Error> {
    slot::<C>()
}

const fn slot<T>() -> Result<usize, Error> {
    match size_of::<T>().checked_add(align_of::<T>() - 1) {
        Some(bytes) => Ok(bytes),
        None => Err(Error::Overflow),
    }
}

const fn extra<P: Projection>() -> Result<usize, Error> {
    let inline_floor = size_of::<OwnedCharged<ImportedValue>>().saturating_sub(size_of::<Output<P>>());
    let slots = [
        slot::<FundedQuote>(),
        slot::<Capture<'_>>(),
        closure_slot(build_fn::<P>),
        slot::<P::Controls>(),
        slot::<P::Facts>(),
        slot::<Value>(),
        slot::<Projected<P::Facts>>(),
        slot::<Result<Projected<P::Facts>, NativeError>>(),
        slot::<Output<P>>(),
        slot::<Result<Output<P>, NativeError>>(),
        slot::<Result<Output<P>, Error>>(),
    ];
    let mut total = inline_floor;
    let mut i = 0;
    while i < slots.len() {
        let bytes = match slots[i] {
            Ok(bytes) => bytes,
            Err(error) => return Err(error),
        };
        let Some(pair) = bytes.checked_mul(2) else { return Err(Error::Overflow) };
        let Some(next) = total.checked_add(pair) else { return Err(Error::Overflow) };
        total = next;
        i += 1;
    }
    Ok(total)
}

pub(super) fn construction_payload<P: Projection>(quote: &ValueQuote) -> Result<usize, Error> {
    // Full old reservation plus simultaneous logical origin/destination
    // controls, including actual closure layout. try_build admits new inline.
    // No runtime layout inventory walk. B still owes entry/metadata work.
    let base = quote.charge.payload_bytes().max(quote.resources.required_working_payload);
    add(base, const { extra::<P>() }?)
}

fn construct_local<P: Projection>(mut quote: ValueQuote) -> Result<Output<P>, Error> {
    let mut meter = Meter {
        used: quote.resources.work.quotation,
        limit: quote.limits.max_work,
    };
    meter.pay(quote.resources.work.construction)?;
    meter.pay(quote.resources.work.numeric)?;
    meter.pay(quote.resources.work.census)?;

    // Leave the ordered ValueQuote intact through every early failure:
    // original (payload then its guard) before working charge.
    let payload = construction_payload::<P>(&quote)?;
    quote.charge.resize_payload(payload).map_err(Error::Native)?;
    let ValueQuote { original, charge, limits, counts, resources } = quote;
    let mut failure = None;
    let result = charge.try_build(build_fn::<P>(Capture {
        original,
        limits,
        counts,
        work: resources.work,
        failure: &mut failure,
    }));
    result.map_err(error_mapper(&failure))
}

#[cfg(test)]
pub(crate) fn first_field_for_test() {
    probes::mark(probes::Kind::FirstField);
}

#[cfg(test)]
pub(super) use probes::AfterBuildFailure;

#[cfg(test)]
pub(super) mod probes {
    use super::*;
    use std::cell::RefCell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in super::super) enum Kind {
        Observe,
        FirstField,
        ValueRetired,
        BeforeOutput,
        BuilderReturnedErrorOrUnwound,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in super::super) struct Snapshot {
        pub pointer: *const u8,
        pub len: usize,
        pub capacity: usize,
        pub counter: *const Budget,
        pub used: usize,
        pub raw_charge: usize,
    }

    pub(in super::super) type Event = (Kind, Option<Snapshot>);

    struct State {
        panic_at: Option<Kind>,
        events: Vec<Event>,
    }

    thread_local! {
        static ACTIVE: RefCell<Option<State>> = const { RefCell::new(None) };
    }

    pub(in super::super) struct Scope;
    impl Scope {
        pub(in super::super) fn start(panic_at: Option<Kind>) -> Self {
            ACTIVE.with(|active| {
                let mut active = active.borrow_mut();
                assert!(active.is_none());
                *active = Some(State { panic_at, events: Vec::with_capacity(4) });
            });
            Self
        }

        pub(in super::super) fn events(&self) -> Vec<Event> {
            ACTIVE.with(|active| active.borrow().as_ref().unwrap().events.clone())
        }
    }

    impl Drop for Scope {
        fn drop(&mut self) {
            ACTIVE.with(|active| *active.borrow_mut() = None);
        }
    }

    fn record(kind: Kind, raw: Option<&OwnedCharged<Vec<u8>>>) {
        let panic = ACTIVE.with(|active| {
            let mut active = active.borrow_mut();
            let Some(state) = active.as_mut() else { return false };
            state.events.push((kind, raw.map(|raw| Snapshot {
                pointer: raw.payload().as_ptr(),
                len: raw.payload().len(),
                capacity: raw.payload().capacity(),
                counter: raw.budget(),
                used: raw.budget().used_bytes(),
                raw_charge: raw.charged_bytes(),
            })));
            state.panic_at == Some(kind)
        });
        assert!(!panic, "injected local projection panic: {kind:?}");
    }

    pub(super) fn mark(kind: Kind) {
        record(kind, None);
    }

    pub(super) struct AfterValue<'a>(pub(super) &'a OwnedCharged<Vec<u8>>);
    impl Drop for AfterValue<'_> {
        fn drop(&mut self) {
            record(Kind::ValueRetired, Some(self.0));
        }
    }

    pub(in super::super) struct AfterBuildFailure<'a>(Option<&'a OwnedCharged<Vec<u8>>>);
    impl<'a> AfterBuildFailure<'a> {
        pub(in super::super) fn new(raw: &'a OwnedCharged<Vec<u8>>) -> Self {
            Self(Some(raw))
        }

        pub(in super::super) fn disarm(&mut self) {
            self.0 = None;
        }
    }

    impl Drop for AfterBuildFailure<'_> {
        fn drop(&mut self) {
            if let Some(raw) = self.0 {
                record(Kind::BuilderReturnedErrorOrUnwound, Some(raw));
            }
        }
    }
}
