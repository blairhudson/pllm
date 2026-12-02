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

#[cfg(test)]
impl ValueQuote {
    pub(crate) fn experiment_projection_layout_for_test(&self) -> Result<(usize, usize), Error> {
        Ok((construction_payload::<ExperimentProjection>(self)?,
            size_of::<Output<ExperimentProjection>>()))
    }

    /// Use the existing local probes without exposing them outside C9.
    pub(crate) fn construct_experiment_observed_for_test(
        self, expected_live: Option<usize>,
    ) -> Result<Output<ExperimentProjection>, Error> {
        use probes::{Kind, Scope, Snapshot};
        let retired = expected_live.map(|used| Snapshot {
            pointer: self.original.payload().as_ptr(),
            len: self.original.payload().len(),
            capacity: self.original.payload().capacity(),
            counter: self.original.budget(),
            used,
            raw_charge: self.original.charged_bytes(),
        });
        let scope = Scope::start(None);
        let result = construct_for_test::<ExperimentProjection>(self);
        let events = scope.events();
        if let Some(snapshot) = retired {
            assert_eq!(events.as_slice(), &[
                (Kind::Observe, None), (Kind::FirstField, None),
                (Kind::ValueRetired, Some(snapshot)), (Kind::BeforeOutput, None),
            ]);
        } else {
            assert!(events.is_empty());
        }
        result
    }
}

#[cfg(test)]
type ExperimentFacts = <ExperimentProjection as Projection>::Facts;

// Separate from Capture: the eventual owner never contains or observes a Value.
// No issuer until normalized selector and boundary work have a payer.
#[cfg(test)]
struct ScalarCapture<'a> {
    original: OwnedCharged<Vec<u8>>,
    limits: Limits,
    counts: SourceCounts,
    work: Work,
    failure: &'a mut Option<Error>,
}

#[cfg(test)]
impl ScalarCapture<'_> {
    fn build(self) -> Result<Projected<ExperimentFacts>, NativeError> {
        match super::super::run_experiment_scalars_for_test(
            &self.original, self.limits, self.counts, self.work.numeric,
        ) {
            Ok(facts) => Ok(Projected {
                facts,
                c9_work: self.work.total,
                original: self.original,
            }),
            Err(error) => {
                *self.failure = Some(error);
                Err(NativeError::Resource)
            }
        }
    }
}

#[cfg(test)]
fn scalar_build_fn(capture: ScalarCapture<'_>)
    -> impl FnOnce(&Budget) -> Result<Projected<ExperimentFacts>, NativeError> + '_
{
    move |_| capture.build()
}

#[cfg(test)]
fn scalar_capture_slot<'a, C>(_: fn(ScalarCapture<'a>) -> C) -> Result<usize, Error> {
    slot::<C>()
}

// Inactive construction body only. No code may create this state from an
// ordinary quote until the pre-traversal work and backing cut is qualified.
#[cfg(test)]
struct ScalarReady {
    quote: ValueQuote,
    payload: usize,
}

#[cfg(test)]
impl ScalarReady {
    fn construct(self) -> Result<Output<ExperimentProjection>, Error> {
        let Self { mut quote, payload } = self;
        // Keep raw-before-working drop order through growth refusal.
        quote.charge.resize_payload(payload).map_err(Error::Native)?;
        let ValueQuote { original, charge, limits, counts, resources } = quote;
        let mut failure = None;
        let result = charge.try_build(scalar_build_fn(ScalarCapture {
            original,
            limits,
            counts,
            work: resources.work,
            failure: &mut failure,
        }));
        result.map_err(error_mapper(&failure))
    }
}

#[cfg(test)]
impl ValueQuote {
    /// Inert post-quote work dimensions and construction backing witness.
    /// Unpriced: this fixed quotation/count arithmetic, normalized per-visit
    /// selector controls, ledger debit/guard, resize/try_build, and native/
    /// compiler adapters and release across the working-charge boundary.
    /// ByteIngress's existing terminal models ImportedValue endpoints, not
    /// these fixed-facts endpoints. No debit issuer or execution route.
    pub(crate) fn experiment_scalar_preflight_for_test(&self) -> Result<(usize, usize), Error> {
        use super::super::scalar_parity_tests::{selector_control_bytes, SelectorEvents};
        let _events = SelectorEvents::from_counts(self.counts)?;
        let slots = [
            slot::<ScalarReady>()?,
            slot::<ScalarCapture<'_>>()?,
            scalar_capture_slot(scalar_build_fn)?,
            slot::<ExperimentFacts>()?,
            slot::<Option<Error>>()?,
            slot::<Projected<ExperimentFacts>>()?,
            slot::<Result<Projected<ExperimentFacts>, NativeError>>()?,
            slot::<Result<Output<ExperimentProjection>, NativeError>>()?,
            slot::<Result<Output<ExperimentProjection>, Error>>()?,
        ];
        let extra = slots.into_iter().try_fold(selector_control_bytes()?, |sum, term| {
            add(sum, super::super::mul(2, term)?)
        })?;
        // Retain ordinary backing in full: exact spans, all decoded strings
        // (covers the one largest string), reusable numeric resources and
        // bootstrap. No tree/census backing reclaimed, no raw owner recharged.
        let required = add(self.resources.required_working_payload, extra)?;
        if required > self.limits.max_payload_bytes {
            return Err(Error::Capacity);
        }
        let payload = required.max(self.charge.payload_bytes());
        // try_build would admit this delta, not charge another inline owner.
        let inline = size_of::<Output<ExperimentProjection>>()
            .checked_sub(size_of::<OwnedExternalCharge>())
            .ok_or(Error::Overflow)?;
        Ok((payload, inline))
    }
}

/// Metadata-only query/quote pair. Deliberately no funding constructor.
///
/// This is the narrow S,M,18M,M,7M inventory, not selector execution work,
/// construction sizing, backing admission, ScalarReady or source authority.
/// The rows describe logical calls/cells only, NOT native retirement/release.
/// Local rows stop at run's forwarding return. The guarded byte-ingress test
/// prices its own caller and terminal; the trace adapter remains diagnostic.
#[cfg(test)]
mod scalar_inventory_query {
    use super::{Error, SourceCounts, ValueQuote};
    use crate::logical_quote::{self as q, Event, QuoteError};

    pub(crate) type Inventory = [usize; 5];
    type Output = Result<Inventory, Error>;

    // Actual metadata operand/return types, including whole tagged Option/Result.
    // Both arithmetic refusal arms are included in this inert upper bound.
    pub(crate) const ROWS: [Event; 31] = [
        q::call::<(&ValueQuote,), Output>("inventory.query", true),
        q::call::<(&ValueQuote,), SourceCounts>("quote.counts", false),
        q::bind::<SourceCounts>("counts", false),
        q::call::<(SourceCounts,), Output>("inventory.from_counts", true),
        q::bind::<usize>("counts.spans", false),
        q::bind::<usize>("counts.map_entries", false),
        q::call::<(usize, usize), Option<usize>>("members.checked_mul.18", true),
        q::bind::<Option<usize>>("literal_bytes.option", true),
        q::branch::<Option<usize>>("literal_bytes.match", true),
        q::bind::<usize>("literal_bytes.n", false),
        q::transfer::<usize>("literal_bytes.some", 1),
        q::call::<(usize, usize), Option<usize>>("members.checked_mul.7", true),
        q::bind::<Option<usize>>("value_bytes.option", true),
        q::branch::<Option<usize>>("value_bytes.match", true),
        q::bind::<usize>("value_bytes.n", false),
        q::transfer::<usize>("value_bytes.some", 1),
        q::bind::<Inventory>("inventory.fields", false),
        q::bind::<Output>("inventory.ok", true),
        q::transfer::<Output>("from_counts.success.return", 2),
        q::bind::<Error>("literal_bytes.overflow", true),
        q::bind::<Output>("literal_bytes.err", true),
        q::bind::<Error>("value_bytes.overflow", true),
        q::bind::<Output>("value_bytes.err", true),
        q::transfer::<usize>("inventory.array.elements", 5),
        q::transfer::<Inventory>("inventory.Ok.payload", 1),
        q::transfer::<Error>("literal_bytes.Err.payload", 1),
        q::transfer::<Output>("from_counts.literal_overflow.return", 2),
        q::transfer::<Error>("value_bytes.Err.payload", 1),
        q::transfer::<Output>("from_counts.value_overflow.return", 2),
        q::transfer::<Output>("run.forward.return", 2),
        q::bind::<Output>("run.result", true),
    ];

    // Const checked fold; no runtime layout walk, guessed pure-event tariff or
    // normalization borrowed from the already-paid ordinary JSON quotation.
    pub(crate) const WORK: Result<u64, QuoteError> = match q::fold(&ROWS) {
        Ok(n) if n <= u64::MAX as u128 => Ok(n as u64),
        Ok(_) => Err(QuoteError::Overflow),
        Err(e) => Err(e),
    };

    // Emit the same checked arithmetic with and without diagnostic callbacks.
    // The guarded expansion has no trace parameter, calls, or row lookups.
    macro_rules! row {
        ($index:literal) => {};
        ($index:literal, $trace:ident) => { $trace(ROWS[$index]); };
    }
    macro_rules! define_query {
    ($run:ident, $from_counts:ident $(, $trace:ident)?) => {
    pub(super) fn $run(quote: &ValueQuote $(, mut $trace: impl FnMut(Event))?) -> Output {
        row!(0 $(, $trace)?);
        row!(1 $(, $trace)?);
        let counts = quote.counts();
        row!(2 $(, $trace)?);
        row!(3 $(, $trace)?);
        let result = $from_counts(counts $(, &mut $trace)?);
        row!(30 $(, $trace)?);
        row!(29 $(, $trace)?);
        result
    }

    fn $from_counts(counts: SourceCounts $(, $trace: &mut impl FnMut(Event))?) -> Output {
        // Same dimensions as scalar_parity_tests::SelectorEvents::from_counts;
        // explicit matches keep this narrow checked metadata path auditable.
        let spans = counts.spans;
        row!(4 $(, $trace)?);
        let members = counts.map_entries;
        row!(5 $(, $trace)?);
        row!(6 $(, $trace)?);
        let literal_bytes = members.checked_mul(18);
        row!(7 $(, $trace)?);
        row!(8 $(, $trace)?);
        let literal_bytes = match literal_bytes {
            Some(n) => { row!(9 $(, $trace)?); row!(10 $(, $trace)?); n }
            None => {
                row!(19 $(, $trace)?);
                let error = Error::Overflow;
                row!(25 $(, $trace)?);
                let result = Err(error);
                row!(20 $(, $trace)?);
                row!(26 $(, $trace)?);
                return result;
            }
        };
        row!(11 $(, $trace)?);
        let value_bytes = members.checked_mul(7);
        row!(12 $(, $trace)?);
        row!(13 $(, $trace)?);
        let value_bytes = match value_bytes {
            Some(n) => { row!(14 $(, $trace)?); row!(15 $(, $trace)?); n }
            None => {
                row!(21 $(, $trace)?);
                let error = Error::Overflow;
                row!(27 $(, $trace)?);
                let result = Err(error);
                row!(22 $(, $trace)?);
                row!(28 $(, $trace)?);
                return result;
            }
        };
        row!(23 $(, $trace)?);
        let inventory = [spans, members, literal_bytes, members, value_bytes];
        row!(16 $(, $trace)?);
        row!(24 $(, $trace)?);
        let result = Ok(inventory);
        row!(17 $(, $trace)?);
        row!(18 $(, $trace)?);
        result
    }
    };
    }
    define_query!(run, from_counts, trace);
    define_query!(run_untraced, from_counts_untraced);

    #[test]
    fn paired_inventory_trace_has_typed_checked_bound_and_no_sizing() {
        let mut trace = Vec::new();
        let counts = SourceCounts { spans: 8, map_entries: 3, ..SourceCounts::default() };
        assert_eq!(from_counts(counts, &mut |e| trace.push(e)),
            Ok([8, 3, 54, 3, 21]));
        // Independent named-site/type oracle, not a slice of the quoted rows.
        assert_eq!(trace, vec![
            q::bind::<usize>("counts.spans", false),
            q::bind::<usize>("counts.map_entries", false),
            q::call::<(usize, usize), Option<usize>>("members.checked_mul.18", true),
            q::bind::<Option<usize>>("literal_bytes.option", true),
            q::branch::<Option<usize>>("literal_bytes.match", true),
            q::bind::<usize>("literal_bytes.n", false),
            q::transfer::<usize>("literal_bytes.some", 1),
            q::call::<(usize, usize), Option<usize>>("members.checked_mul.7", true),
            q::bind::<Option<usize>>("value_bytes.option", true),
            q::branch::<Option<usize>>("value_bytes.match", true),
            q::bind::<usize>("value_bytes.n", false),
            q::transfer::<usize>("value_bytes.some", 1),
            q::transfer::<usize>("inventory.array.elements", 5),
            q::bind::<Inventory>("inventory.fields", false),
            q::transfer::<Inventory>("inventory.Ok.payload", 1),
            q::bind::<Output>("inventory.ok", true),
            q::transfer::<Output>("from_counts.success.return", 2),
        ]);
        let at = |id| *trace.iter().find(|e| e.id == id).unwrap();
        assert_eq!(q::event_work(at("inventory.array.elements")),
            Ok(5 * std::mem::size_of::<usize>() as u128));
        assert_eq!(q::event_work(at("inventory.Ok.payload")),
            Ok(std::mem::size_of::<Inventory>() as u128));
        assert_eq!(q::event_work(at("from_counts.success.return")),
            Ok(2 * std::mem::size_of::<Output>() as u128));
        assert!(q::fold(&trace).unwrap() <= u128::from(WORK.unwrap()));
        trace.clear();
        let counts = SourceCounts {
            map_entries: usize::MAX / 18 + 1, ..SourceCounts::default()
        };
        assert_eq!(from_counts(counts, &mut |e| trace.push(e)), Err(Error::Overflow));
        assert_eq!(trace, vec![
            q::bind::<usize>("counts.spans", false),
            q::bind::<usize>("counts.map_entries", false),
            q::call::<(usize, usize), Option<usize>>("members.checked_mul.18", true),
            q::bind::<Option<usize>>("literal_bytes.option", true),
            q::branch::<Option<usize>>("literal_bytes.match", true),
            q::bind::<Error>("literal_bytes.overflow", true),
            q::transfer::<Error>("literal_bytes.Err.payload", 1),
            q::bind::<Output>("literal_bytes.err", true),
            q::transfer::<Output>("from_counts.literal_overflow.return", 2),
        ]);
        let refusal_return = trace.last().copied().unwrap();
        assert_eq!(q::event_work(refusal_return),
            Ok(2 * std::mem::size_of::<Output>() as u128));
        assert!(q::fold(&trace).unwrap() <= u128::from(WORK.unwrap()));
        // Checked 7M remains explicit; its refusal is unreachable after 18M fits.
        assert!((usize::MAX / 18).checked_mul(7).is_some());
        assert_eq!(ROWS[27], q::transfer::<Error>("value_bytes.Err.payload", 1));
        assert_eq!(ROWS[28],
            q::transfer::<Output>("from_counts.value_overflow.return", 2));
    }
}

#[cfg(test)]
impl ValueQuote {
    pub(crate) const EXPERIMENT_SCALAR_INVENTORY_ROWS: &'static [crate::logical_quote::Event] =
        &scalar_inventory_query::ROWS;
    pub(crate) const EXPERIMENT_SCALAR_INVENTORY_WORK:
        Result<u64, crate::logical_quote::QuoteError> = scalar_inventory_query::WORK;

    /// Unactivated pair only. Does not issue ScalarReady or FundedQuote.
    pub(crate) fn experiment_scalar_inventory_pair_for_test(
        &self, trace: impl FnMut(crate::logical_quote::Event),
    ) -> Result<[usize; 5], Error> {
        scalar_inventory_query::run(self, trace)
    }

    /// Actual inventory, with no trace callback or projection authority.
    pub(crate) fn experiment_scalar_inventory_for_test(&self) -> Result<[usize; 5], Error> {
        scalar_inventory_query::run_untraced(self)
    }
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
