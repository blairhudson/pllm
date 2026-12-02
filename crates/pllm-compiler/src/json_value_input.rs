//! Model-neutral specialization of the original-byte parser, NOT source trust.
//!
//! Uses the parent's scanner, exact Builder::json/string/array, Number parser,
//! opaque-tree policy and iterative model census. No unbounded serde Value parse.
//! Default/std scalar Number + B-tree Map qualification and native/dependency
//! stack/allocator/RSS exclusions are IDENTICAL to `plan_input`.
//!
//! `quote` consumes genuine original owners. Callers hold bootstrap bytes on the
//! original working charge BEFORE entry. Construction grows that same charge
//! before any factory; no refund/reacquire. The complete construction reservation
//! and original byte owner remain in the returned owner. Work.total includes
//! spent quotation and ALL independently prepaid future slices. Never lend unused
//! numeric/census/build allowances to another pass or report them as zero work.
//! Opt-in whole-Value depth is at most sixteen containers; PlanImport is unchanged.

use super::{
    active_frames, add, census, check_original, json_cursor_work, json_frame_slots, layout_bytes,
    number_resources, numeric_work, replay, scan_original, shared_build_work, source_backing,
    wide_add, Builder, CensusPool, ExactBuffer, Meter, NativeError, NativeFrame, NumberResources,
    OwnedCharged, OwnedExternalCharge, Scanner, Span, CENSUS_SLOTS, NUMBER_DISPLAY_BYTES,
};
pub use super::{Error, Limits, SourceCounts};
use pllm_garble::shared_allocation::Budget;
use serde_json::Value;
use std::{cell::Cell, mem::size_of};

#[allow(dead_code)] // Disconnected length-only metadata; not startup admission.
#[path = "json_original_intake_envelope.rs"]
mod original_intake_envelope;

#[allow(dead_code)] // Unissued until the rooted payer exists.
#[path = "json_value_projection.rs"]
mod projection;
pub(crate) use projection::{ExperimentProjection, Projection};
#[cfg(test)]
pub(crate) use projection::{construct_for_test, first_field_for_test};

/// Disjoint logical work slices, not CPU fuel or refundable credit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Work {
    pub quotation: u128,
    pub construction: u128,
    pub numeric: u128,
    pub census: u128,
    pub total: u128,
}

/// These TWO original owners only. Root/siblings remain independently charged.
/// Payload omits try_build's separately admitted final inline return/padding;
/// working_charge_bytes includes that, retained excess and charge controls.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Resources {
    pub incoming_owner_bytes: usize,
    pub required_working_payload: usize,
    pub working_charge_bytes: usize,
    pub original_owners_peak_bytes: usize,
    pub work: Work,
}

/// Immutable parsed data AND ORIGINAL bytes. No detach, mutable view, or source
/// authority. Value drops before raw source; OwnedCharged drops both before the
/// working guard. Moving this whole owner into a preadmitted source-context Arc
/// preserves original counter and lineage without self-reference.
///
/// Value references cannot outlive the actual public owning type (not privacy):
/// ```compile_fail
/// use pllm_compiler::plan_input::json::ImportedValue;
/// use pllm_garble::shared_allocation::OwnedCharged;
/// fn escape<'a>(owner: OwnedCharged<ImportedValue>) -> &'a serde_json::Value {
///     owner.payload().value()
/// }
/// ```
/// Nor can downstream code mutate the data while claiming original lineage:
/// ```compile_fail
/// use pllm_compiler::plan_input::json::ImportedValue;
/// use pllm_garble::shared_allocation::OwnedCharged;
/// fn mutate(owner: &OwnedCharged<ImportedValue>) {
///     owner.payload().value()["model_type"] = serde_json::Value::Null;
/// }
/// ```
pub struct ImportedValue {
    value: Value,
    resources: Resources,
    counts: SourceCounts,
    original: OwnedCharged<Vec<u8>>,
}
impl ImportedValue {
    pub fn value(&self) -> &Value {
        &self.value
    }
    pub fn raw(&self) -> &[u8] {
        self.original.payload()
    }
    pub fn raw_owner(&self) -> &OwnedCharged<Vec<u8>> {
        &self.original
    }
    /// Counter identity only, not a new reservation or source certificate.
    pub fn budget(&self) -> &Budget {
        self.original.budget()
    }
    pub fn resources(&self) -> Resources {
        self.resources
    }
    pub fn counts(&self) -> SourceCounts {
        self.counts
    }

    /// Same raw-payload ceiling used by this owner's bounded census. Work units
    /// count cursor events separately and cannot substitute for this byte cap.
    /// Reuses the original pinned scalar Number policy, not lexical JSON length.
    pub fn traversal_payload_bound(&self) -> Result<usize, Error> {
        traversal_payload_bound(self.counts)
    }
}

/// Inactive logical-event metadata for one immutable borrowed `str` lookup in
/// default/std serde_json 1.0.151's BTreeMap<String, Value>, Rust 1.85.1.
/// Each operand includes its complete local typed retirements. Not a tariff,
/// backing/physical-stack estimate, reservation, or authority to route a caller.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BorrowedLookupEpisodeCells {
    pub fixed: usize,
    pub entry: usize,
    pub node: usize,
    pub byte: usize,
    pub endpoint: usize,
}

/// Keep all N+1 logical node events, wrappers and result endpoints; reuse only
/// completed entry-comparison episodes. Reserve one entire E and k entire U
/// even at N=0. No intra-comparison byte reuse or inter-key overlay.
///
/// Pinned alloc search.rs `match key.cmp(k.borrow())` consumes Ordering before
/// the next iterator poll, handle conversion or descent. String Borrow<str>
/// uses &self[..]; str Ord compares byte slices. compare_bytes is synchronous
/// rustc_nounwind: no user callback, destructor, re-entry or pending work. Thus
/// comparison-local E/U retire before the next episode. Query/tree loans and
/// traversal remain in J or wrapper/result owners, never reused as E/U.
/// Intrinsic realization and private machine frames remain opaque; this bound
/// covers only the supplied logical event taxonomy, including unwind endpoints.
/// Different dependency/features/operation require separate qualification.
#[allow(dead_code)]
pub(crate) const fn borrowed_lookup_episode_residence(
    n: usize,
    k: usize,
    cells: BorrowedLookupEpisodeCells,
    limit: usize,
) -> Result<usize, Error> {
    let nodes = match n.checked_add(1) {
        Some(n) => n,
        None => return Err(Error::Overflow),
    };
    let node_stock = match nodes.checked_mul(cells.node) {
        Some(n) => n,
        None => return Err(Error::Overflow),
    };
    let byte_stock = match k.checked_mul(cells.byte) {
        Some(n) => n,
        None => return Err(Error::Overflow),
    };
    let stock = match bootstrap_checked_fold(&[
        cells.fixed, node_stock, cells.entry, byte_stock, cells.endpoint,
    ]) {
        Ok(n) => n,
        Err(e) => return Err(e),
    };
    if stock > limit { Err(Error::Capacity) } else { Ok(stock) }
}

#[cfg(test)]
mod borrowed_lookup_episode_tests {
    use super::*;

    #[test]
    fn checked_episode_fold_and_limit_independent_wide_oracle() {
        // Synthetic components isolate each checked product and ordered fold.
        // Header tests independently reconstruct the real typed components.
        let m = usize::MAX;
        for cells in [
            BorrowedLookupEpisodeCells { fixed: 0, entry: 0, node: 0, byte: 0, endpoint: 0 },
            BorrowedLookupEpisodeCells { fixed: 17, entry: 23, node: 31, byte: 43, endpoint: 59 },
            BorrowedLookupEpisodeCells { fixed: m, entry: 1, node: 0, byte: 0, endpoint: 0 },
            BorrowedLookupEpisodeCells { fixed: 0, entry: 0, node: m, byte: 0, endpoint: 0 },
            BorrowedLookupEpisodeCells { fixed: 0, entry: 0, node: 0, byte: m, endpoint: 1 },
            BorrowedLookupEpisodeCells { fixed: 0, entry: 0, node: 0, byte: 0, endpoint: m },
        ] {
            for n in [0, 1, 11, 6553, 65536, m / 2, m - 1, m] {
                for k in [0, 1, 18, m] {
                    let wide = (cells.fixed as u128)
                        .checked_add((n as u128 + 1) * cells.node as u128)
                        .and_then(|s| s.checked_add(cells.entry as u128))
                        .and_then(|s| s.checked_add(k as u128 * cells.byte as u128))
                        .and_then(|s| s.checked_add(cells.endpoint as u128));
                    let representable = n != m && wide.is_some_and(|s| s <= m as u128);
                    let exact = wide.filter(|_| representable).map(|s| s as usize);
                    for cap in [0, 1, exact.unwrap_or(m).saturating_sub(1), exact.unwrap_or(m), m] {
                        let expected = match exact {
                            None => Err(Error::Overflow),
                            Some(s) if s > cap => Err(Error::Capacity),
                            Some(s) => Ok(s),
                        };
                        assert_eq!(borrowed_lookup_episode_residence(n, k, cells, cap), expected,
                            "n={n} k={k} cap={cap} cells={cells:?}");
                    }
                }
            }
        }
    }
}

/// Consumes both ORIGINAL owners; cannot be rebound to substitute bytes/baseline.
pub struct ValueQuote {
    original: OwnedCharged<Vec<u8>>,
    charge: OwnedExternalCharge,
    limits: Limits,
    counts: SourceCounts,
    resources: Resources,
}
impl ValueQuote {
    pub fn counts(&self) -> SourceCounts {
        self.counts
    }
    pub fn resources(&self) -> Resources {
        self.resources
    }

    /// Every factory and partial/error/unwind cleanup runs under the original
    /// working charge; the raw owner remains live until those borrows retire.
    /// Errors are fixed Copy codes, never a formatted serde diagnostic.
    pub fn construct(self) -> Result<OwnedCharged<ImportedValue>, Error> {
        self.construct_selected(
            #[cfg(test)]
            None,
        )
    }

    fn construct_selected(
        self,
        #[cfg(test)] local: Option<super::ScanObservation>,
    ) -> Result<OwnedCharged<ImportedValue>, Error> {
        // Live path retains its independent quote and construction checks.
        let mut meter = Meter {
            used: self.resources.work.quotation,
            limit: self.limits.max_work,
        };
        meter.pay(self.resources.work.construction)?;
        meter.pay(self.resources.work.numeric)?;
        meter.pay(self.resources.work.census)?;
        self.construct_paid(
            #[cfg(test)]
            local,
        )
    }

    // Only called after all future slices have been admitted, before resize or
    // any factory. The inactive witness reaches this tail without a new meter.
    fn construct_paid(
        self,
        #[cfg(test)] local: Option<super::ScanObservation>,
    ) -> Result<OwnedCharged<ImportedValue>, Error> {
        let Self {
            original,
            mut charge,
            limits,
            counts,
            resources,
        } = self;
        charge
            .resize_payload(
                charge
                    .payload_bytes()
                    .max(resources.required_working_payload),
            )
            .map_err(Error::Native)?;
        let mut failure = None;
        // Captures original by VALUE: on failure its source guard retires only
        // after Run's initialized Value/frames/partial buffers have retired.
        let result = charge.try_build(|_| {
            let run = Run {
                original: &original,
                limits,
                counts,
                work: resources.work,
            };
            #[cfg(not(test))]
            let value = run.run();
            #[cfg(test)]
            let value = match local {
                Some(facts) => run.run_local(facts),
                None => run.run(),
            };
            match value {
                Ok(value) => Ok(ImportedValue {
                    value,
                    original,
                    counts,
                    resources,
                }),
                Err(error) => {
                    failure = Some(error);
                    Err(NativeError::Resource)
                }
            }
        });
        result.map_err(|native| failure.unwrap_or(Error::Native(native)))
    }
}

/// Required real working payload BEFORE fixed scanner/traversal controls exist.
pub fn bootstrap_bytes() -> Result<usize, Error> {
    BOOTSTRAP_BYTES
}

// Target-local immutable layout metadata. Store errors too: no build-time panic,
// fallback, lazy initialization or change to the caller's error chronology.
const BOOTSTRAP_BYTES: Result<usize, Error> = compute_bootstrap_bytes();

const fn compute_bootstrap_bytes() -> Result<usize, Error> {
    let resources = match census::const_resources_for_slots(CENSUS_SLOTS) {
        Ok(resources) => resources,
        Err(_) => return Err(Error::Overflow),
    };
    let terms = [
        size_of::<Scanner<'_, '_, '_>>(),
        resources.logical_workspace_bytes,
        size_of::<ValueQuote>(),
        size_of::<Run<'_>>(),
        size_of::<ImportedValue>(),
        size_of::<Limits>(),
        size_of::<SourceCounts>(),
        size_of::<Meter>(),
        size_of::<Builder<'_>>(),
        size_of::<Resources>(),
        size_of::<Work>(),
        size_of::<Result<ValueQuote, Error>>(),
        size_of::<Result<ImportedValue, NativeError>>(),
        size_of::<Result<OwnedCharged<ImportedValue>, NativeError>>(),
        size_of::<Result<OwnedCharged<ImportedValue>, Error>>(),
        size_of::<Result<Value, Error>>(),
        size_of::<Option<Error>>(),
        size_of::<OwnedCharged<ImportedValue>>(),
        size_of::<OwnedCharged<Vec<u8>>>(),
        size_of::<OwnedExternalCharge>(),
        size_of::<ExactBuffer<Span>>(),
        size_of::<Vec<Span>>(),
        size_of::<Result<Vec<Span>, Error>>(),
        size_of::<Result<(SourceCounts, Meter), Error>>(),
        size_of::<Result<SourceCounts, Error>>(),
        size_of::<Result<&str, std::str::Utf8Error>>(),
        size_of::<census::Resources>(),
        size_of::<NumberResources>(),
        size_of::<[u8; 4]>(),
    ];
    bootstrap_checked_fold(&terms)
}

// Same ordered checked left fold as the former iterator/add expansion. Also
// reused by inactive logical lookup metadata; runtime parser add is unchanged.
const fn bootstrap_checked_fold(terms: &[usize]) -> Result<usize, Error> {
    let mut total: usize = 0;
    let mut index = 0;
    while index < terms.len() {
        total = match total.checked_add(terms[index]) {
            Some(value) => value,
            None => return Err(Error::Overflow),
        };
        index += 1;
    }
    Ok(total)
}

#[cfg(test)]
mod const_layout_tests {
    use super::*;

    const FIXED: Result<usize, Error> = compute_bootstrap_bytes();
    const FOLD_OK: Result<usize, Error> = bootstrap_checked_fold(&[usize::MAX, 0]);
    const FOLD_OVERFLOW: Result<usize, Error> = bootstrap_checked_fold(&[usize::MAX, 1, 0]);

    #[test]
    fn stage_a_bootstrap_independent_29_term_typed_oracle() {
        // Census/Types own independent complete component/phase oracles. This
        // inventory independently names all 29 importer slots, with a normal
        // runtime checked fold, not the private const evaluator or its array.
        let census = census::resources_for_slots(CENSUS_SLOTS).unwrap();
        let terms: [usize; 29] = [
            size_of::<Scanner<'_, '_, '_>>(),
            census.logical_workspace_bytes,
            size_of::<ValueQuote>(),
            size_of::<Run<'_>>(),
            size_of::<ImportedValue>(),
            size_of::<Limits>(),
            size_of::<SourceCounts>(),
            size_of::<Meter>(),
            size_of::<Builder<'_>>(),
            size_of::<Resources>(),
            size_of::<Work>(),
            size_of::<Result<ValueQuote, Error>>(),
            size_of::<Result<ImportedValue, NativeError>>(),
            size_of::<Result<OwnedCharged<ImportedValue>, NativeError>>(),
            size_of::<Result<OwnedCharged<ImportedValue>, Error>>(),
            size_of::<Result<Value, Error>>(),
            size_of::<Option<Error>>(),
            size_of::<OwnedCharged<ImportedValue>>(),
            size_of::<OwnedCharged<Vec<u8>>>(),
            size_of::<OwnedExternalCharge>(),
            size_of::<ExactBuffer<Span>>(),
            size_of::<Vec<Span>>(),
            size_of::<Result<Vec<Span>, Error>>(),
            size_of::<Result<(SourceCounts, Meter), Error>>(),
            size_of::<Result<SourceCounts, Error>>(),
            size_of::<Result<&str, std::str::Utf8Error>>(),
            size_of::<census::Resources>(),
            size_of::<NumberResources>(),
            size_of::<[u8; 4]>(),
        ];
        let expected = terms.into_iter().try_fold(0, add);
        assert_eq!(bootstrap_bytes(), expected);
        assert_eq!(FIXED, expected);
        assert_eq!(compute_bootstrap_bytes(), expected);
    }

    #[test]
    fn stage_a_bootstrap_const_left_fold_checked_prefixes() {
        assert_eq!(FOLD_OK, Ok(usize::MAX));
        assert_eq!(FOLD_OVERFLOW, Err(Error::Overflow));
        for terms in [
            &[][..], &[0][..], &[1, 17, 29][..], &[usize::MAX, 0][..],
            &[usize::MAX, 1, 0][..], &[1, usize::MAX, 0][..],
        ] {
            // Every prefix checks left-to-right failure behavior, including a
            // successful MAX prefix followed by the first overflowing addition.
            for end in 0..=terms.len() {
                let prefix = &terms[..end];
                assert_eq!(bootstrap_checked_fold(prefix),
                    prefix.iter().copied().try_fold(0, add));
            }
        }
    }
}

fn payload(counts: SourceCounts) -> Result<usize, Error> {
    [
        bootstrap_bytes()?,
        layout_bytes::<Span>(counts.spans).map_err(|_| Error::Overflow)?,
        source_backing(counts, size_of::<Value>())?,
        active_frames(counts, json_frame_slots()?)?,
        number_resources()?.total()?,
    ]
    .into_iter()
    .try_fold(0, add)
}

#[cfg(test)]
#[derive(Debug)]
pub(crate) struct FreshSmallMapQuoteComparison {
    pub counts: SourceCounts,
    pub saved_tree_nodes: usize,
    pub bounded_integer_numbers: usize,
    pub legacy_payload: usize,
    pub fresh_payload: usize,
    pub fresh_capacity_then_numeric: Result<u128, Error>,
    pub fresh_capacity_then_bounded_integer_numeric: Result<u128, Error>,
}

#[cfg(test)]
fn observe_fresh_small_maps_for_test(
    original: &OwnedCharged<Vec<u8>>,
    working: &OwnedExternalCharge,
    limits: Limits,
) -> Result<(SourceCounts, super::ScanObservation), Error> {
    check_original(original, working)?;
    // Harness-only storage and work, not credited to the ordinary quote.
    let mut observation = super::ScanObservation::default();
    let (counts, _) = super::scan_original_policy::<{ super::DEPTH }, false>(
        original,
        limits,
        bootstrap_bytes()?,
        working,
        Some(&mut observation),
    )?;
    if counts.depth >= CENSUS_SLOTS {
        return Err(Error::DepthLimit);
    }
    Ok((counts, observation))
}

#[cfg(test)]
fn fresh_small_map_payload_for_test(
    legacy_payload: usize,
    saved_tree_nodes: usize,
) -> Result<usize, Error> {
    // Rust 1.85.1 alloc BTreeMap: new has no root; first vacant insert
    // creates a leaf. node.rs has B=6, CAPACITY=2*B-1, and only a vacant
    // insert into a full leaf splits. Occupied insert replaces in place.
    // Builder creates a fresh default serde_json Map and attempts exactly one
    // insert per raw member. Thus <=11 occurrences need at most one node;
    // keep one allowance even for empty. For >11 keep legacy 1+m. Do not
    // credit retirement: each overwritten nested object is counted too.
    let node = pllm_models::owned_backing::checked_tree_node_bytes::<(String, Value)>()
        .map_err(|_| Error::Overflow)?;
    let saved_bytes = super::mul(saved_tree_nodes, node)?;
    legacy_payload.checked_sub(saved_bytes).ok_or(Error::Overflow)
}

/// Test-only comparison through the payload and numeric gates. Both numeric
/// results follow the hypothetical fresh-map capacity gate; only the second
/// uses the bounded-integer tariff. Use `quote` for the actual legacy result.
/// Does not evaluate later census/aggregate work gates, owner growth, or
/// construction (including Number conversion); no retained Value is repriced.
#[cfg(test)]
pub(crate) fn compare_fresh_small_map_quote_for_test(
    original: &OwnedCharged<Vec<u8>>,
    working: &OwnedExternalCharge,
    limits: Limits,
) -> Result<FreshSmallMapQuoteComparison, Error> {
    let (counts, observation) = observe_fresh_small_maps_for_test(original, working, limits)?;
    let legacy_payload = payload(counts)?;
    let fresh_payload =
        fresh_small_map_payload_for_test(legacy_payload, observation.saved_tree_nodes)?;
    let fresh_through_build_work = if fresh_payload > limits.max_payload_bytes {
        Err(Error::Capacity)
    } else {
        // Same checked build-work arithmetic precedes numeric_work in quote.
        shared_build_work(counts, original.payload().len(), 3)
    };
    Ok(FreshSmallMapQuoteComparison {
        counts,
        saved_tree_nodes: observation.saved_tree_nodes,
        bounded_integer_numbers: observation.bounded_integer_numbers,
        legacy_payload,
        fresh_payload,
        fresh_capacity_then_numeric: fresh_through_build_work
            .and_then(|_| numeric_work(counts, limits)),
        fresh_capacity_then_bounded_integer_numeric: fresh_through_build_work.and_then(|_| {
            super::bounded_integer_numeric_work(counts, observation.bounded_integer_numbers, limits)
        }),
    })
}

fn traversal_payload_bound(counts: SourceCounts) -> Result<usize, Error> {
    add(
        counts.decoded_string_bytes,
        super::mul(counts.spans, NUMBER_DISPLAY_BYTES)?,
    )
}

fn census_limits(
    limits: Limits,
    counts: SourceCounts,
    work: u128,
) -> Result<census::Limits, Error> {
    let resources = census::resources_for_slots(CENSUS_SLOTS).map_err(|_| Error::Census)?;
    let limits = census::Limits {
        max_backing_bytes: limits.max_payload_bytes,
        max_work: usize::try_from(work).map_err(|_| Error::Overflow)?,
        max_workspace_bytes: resources.logical_workspace_bytes,
        max_json_nodes: limits.max_nodes,
        max_json_payload_bytes: traversal_payload_bound(counts)?,
        max_json_string_bytes: limits.max_string_bytes,
        max_json_key_bytes: limits.max_string_bytes,
        max_json_depth: CENSUS_SLOTS - 1,
    };
    resources.check(limits).map_err(|_| Error::Census)?;
    Ok(limits)
}

pub fn quote(
    original: OwnedCharged<Vec<u8>>,
    working: OwnedExternalCharge,
    limits: Limits,
) -> Result<ValueQuote, Error> {
    check_original(&original, &working)?;
    let (counts, meter) = scan_original(&original, limits, bootstrap_bytes()?, &working)?;
    // Whole Value, unlike Plan's separately visited attributes. Restrict BEFORE
    // factories rather than discover the native workspace/depth gate post-build.
    if counts.depth >= CENSUS_SLOTS {
        return Err(Error::DepthLimit);
    }
    let required = payload(counts)?;
    #[cfg(test)]
    let required = fresh_small_map_tests::override_payload(required)?;
    if required > limits.max_payload_bytes {
        return Err(Error::Capacity);
    }
    let construction = shared_build_work(counts, original.payload().len(), 3)?;
    #[cfg(not(test))]
    let numeric = numeric_work(counts, limits)?;
    #[cfg(test)]
    let numeric = paired_numeric_tests::quote_numeric(counts, limits)?;
    finish_quote(original, working, limits, counts, meter, required, construction, numeric)
}

fn finish_quote(
    original: OwnedCharged<Vec<u8>>,
    working: OwnedExternalCharge,
    limits: Limits,
    counts: SourceCounts,
    meter: Meter,
    required: usize,
    construction: u128,
    numeric: u128,
) -> Result<ValueQuote, Error> {
    let work = quote_work(limits, counts, meter.used, construction, numeric)?;
    let mut check = meter;
    check.pay(construction)?;
    check.pay(numeric)?;
    check.pay(work.census)?;
    quote_resources(original, working, limits, counts, required, work)
}

fn quote_work(
    limits: Limits,
    counts: SourceCounts,
    quotation: u128,
    construction: u128,
    numeric: u128,
) -> Result<Work, Error> {
    // Two Census DTO steps + Native root reset, then the SAME cursor bound.
    let census = wide_add(3, json_cursor_work(counts)?)?;
    let _ = census_limits(limits, counts, census)?; // no frame pool yet
    Ok(Work {
        quotation,
        construction,
        numeric,
        census,
        total: wide_add(
            quotation,
            wide_add(construction, wide_add(numeric, census)?)?,
        )?,
    })
}

fn quote_resources(
    original: OwnedCharged<Vec<u8>>,
    working: OwnedExternalCharge,
    limits: Limits,
    counts: SourceCounts,
    required: usize,
    work: Work,
) -> Result<ValueQuote, Error> {
    let working_charge_bytes = add(
        required.max(working.payload_bytes()),
        size_of::<OwnedCharged<ImportedValue>>(),
    )?;
    let resources = Resources {
        incoming_owner_bytes: original.charged_bytes(),
        required_working_payload: required,
        working_charge_bytes,
        original_owners_peak_bytes: add(original.charged_bytes(), working_charge_bytes)?,
        work,
    };
    Ok(ValueQuote {
        original,
        charge: working,
        limits,
        counts,
        resources,
    })
}

// Selected C9 candidate only. Fixed logical controls, not instruction counts:
// post-scan quotation tariff/hand-off, then replay setup, fixed comparison and
// hand-off, plus per-number dispatch, tag fetch/check and tariff selection.
// The ordinary build slice already includes ONE measured replay scan, including
// its local object/number events. The numeric slice ONLY funds Number helpers.
#[cfg(test)]
const LOCAL_QUOTE_CONTROL: u128 = 8;
#[cfg(test)]
fn local_build_control(counts: SourceCounts) -> Result<u128, Error> {
    wide_add(24, super::wide_mul(4, counts.numbers as u128)?)
}

#[cfg(test)]
fn local_bootstrap_extra() -> Result<usize, Error> {
    use super::ScanObservation;
    // Additional typed controls and endpoint overlap only: quote observation,
    // its selected-call origin/destination slots, replay report, borrow/control
    // pair, tag/charge temporaries and common-tail call endpoints. Span size,
    // ordinary Builder/census layouts and retained ImportedValue are unchanged.
    let endpoints = [
        super::mul(4, size_of::<ScanObservation>())?,
        super::mul(2, size_of::<Option<ScanObservation>>())?,
        super::mul(2, size_of::<SourceCounts>())?,
        super::mul(2, size_of::<Option<(&mut ScanObservation, &mut SourceCounts)>>())?,
        size_of::<(usize, bool, u128, u128)>(),
        size_of::<(SourceCounts, Meter)>(),
        size_of::<Result<(SourceCounts, Meter), Error>>(),
        size_of::<Run<'_>>(),
        super::mul(2, size_of::<Result<usize, Error>>())?,
        size_of::<Result<ValueQuote, Error>>(),
        size_of::<Result<Value, Error>>(),
        size_of::<Result<OwnedCharged<ImportedValue>, Error>>(),
        // Selected continuous-meter borrow endpoints, prefix return layout,
        // and shared work/resource tails. Deliberately additive: no new
        // lifetime overlay credit. Prior-debit probes use this same layout.
        super::mul(4, size_of::<&mut Meter>())?,
        super::mul(2, size_of::<(SourceCounts, usize, u128, ScanObservation)>())?,
        size_of::<Result<(SourceCounts, usize, u128, ScanObservation), Error>>(),
        size_of::<Result<Work, Error>>(),
        size_of::<Work>(),
        size_of::<ValueQuote>(),
        size_of::<Result<ValueQuote, Error>>(),
    ];
    endpoints.into_iter().try_fold(0, add)
}

#[cfg(test)]
pub(crate) fn local_bootstrap_bytes() -> Result<usize, Error> {
    add(bootstrap_bytes()?, local_bootstrap_extra()?)
}

/// Explicit inactive C9 candidate. Uses one quotation scan and one replay of
/// the same immutable owner; does not scope or read the old witness selector.
/// Local logical accounting only: no original-ledger work payer, acquisition,
/// allocator/RSS or dependency/native stack claim. Opaque tree/drop glue and
/// deallocation remain unpriced, not zero; no new retirement tariff.
#[cfg(test)]
pub(crate) fn construct_locally_metered_candidates_for_test(
    original: OwnedCharged<Vec<u8>>,
    working: OwnedExternalCharge,
    limits: Limits,
) -> Result<OwnedCharged<ImportedValue>, Error> {
    let mut meter = Meter { used: 0, limit: limits.max_work };
    construct_local_with_meter(original, working, limits, &mut meter)
}

#[cfg(test)]
const MANIFEST_C9_MAX_SOURCE_BYTES: usize = 1 << 20;

/// Closed stages of the private borrowed-input attempt. Preserve the underlying
/// error; no fallback to ordinary quote, a second acquisition, or a retry token.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BorrowedManifestC9Error {
    Length,
    Prepay(Error),
    Raw(NativeError),
    BootstrapLayout(Error),
    BootstrapCharge(NativeError),
    C9(Error),
}

// Additive path table: one unit per named logical source operation, branch,
// handoff or retirement. Reserve ALL rows, even when an earlier row refuses.
// A call's own internal operations are counted in its expansion row, not as
// another invocation. Opaque primitives count once, not by machine steps.
//
// Path / row                        Fixed units (upper bound)
// Raw or working charge, per call    8: size, add, check, reserve handoff,
//                                       Arc clone, guard assembly, Result, return
// Raw charge argument                1: raw.len() in acquire_raw
// One reserve, up to three calls    12: limit read/updater setup, checked add,
//                                       branch, limit test, Option, atomic update,
//                                       error adapter/check, sum/max, Result/return
// Raw inline admission              20: try_build sizes/sub/check, payload
//                                       access/sub/add/check, resize dispatch,
//                                       resize size/add/check, grow test/delta/
//                                       reserve handoff/check (or release), guard
//                                       update, resize Result/return/check
// Raw copy-window admission         12: budget accessor, used read, length read,
//                                       checked add, Option adapter, `?`, peak
//                                       call, limit decision, atomic
//                                       max, peak Result/return, caller `?`
// Raw factory / success transfer    32: sum of the following groups:
//   Callback entry                   4: closure capture, build dispatch,
//                                       budget argument, closure entry
//   Reserve Vec                      7: Vec init, length read, reserve call,
//                                       error adapter, error mapping, `?`,
//                                       refusal return
//   Exact capacity and copy          6: capacity read, length read, comparison,
//                                       branch, refusal return, copy dispatch
//   Test hook sites                  5: two checkpoint calls, two `?` checks,
//                                       one RAW_COPY.with call
//   Success and return               7: Vec Ok, callback return, build `?`,
//                                       owner assembly, owner Ok, try_build
//                                       return, acquire_raw return
//   Padding                          3: spare fixed control units
// Bootstrap layout           12 + 7*4 + 19*6: const getter, helper setup/array/
//                                       fold endpoints and final add; seven
//                                       size products (size, checked multiply,
//                                       adapter, check); 19 fold terms (size or
//                                       computed slot, iterator step, add,
//                                       adapter, check, accumulator handoff)
// C9 handoff / outer return         12: raw/layout/working adapters and checks,
//                                       two owner moves, meter loan, call,
//                                       stage mapping, Result return
// Cleanup (normal or unwind)         9: one raw Vec retirement request, two
//                                       guard retirements (drop, byte release,
//                                       atomic subtract, Arc release each)
//
// These rows cover the fixed borrowed boundary, not C9 parser/build/census
// operations or their opaque Value retirement. The copy adds one source read
// and one destination write per byte; u8 has no element destructor. Excludes
// allocator/deallocator internals, native stack/RSS, CPU and atomic retry costs,
// test-hook internals, root construction and caller input residence. The first
// length check, fee calculation and first Meter::pay (including its refusal
// adapter/return) are an unpaid bounded metadata gate, not retrospectively paid.
#[cfg(test)]
const MANIFEST_C9_ACQUIRE_FIXED: u128 =
    2 * 8 + 1 + 3 * 12 + 20 + 12 + (4 + 7 + 6 + 5 + 7 + 3)
    + (12 + 7 * 4 + 19 * 6) + 12 + 9;

/// Private test seam, not Manifest validation, source authority or production
/// routing. On success `work.quotation` and `work.total` include acquisition;
/// existing construction, numeric and census slices stay disjoint.
#[cfg(test)]
pub(crate) fn construct_borrowed_manifest_c9_for_test(
    root: &pllm_garble::shared_allocation::OwnedBudget,
    raw: &[u8],
    limits: Limits,
) -> Result<OwnedCharged<ImportedValue>, BorrowedManifestC9Error> {
    use BorrowedManifestC9Error as Stage;

    let n = raw.len();
    if n == 0 || n > MANIFEST_C9_MAX_SOURCE_BYTES.min(limits.max_source_bytes) {
        return Err(Stage::Length);
    }
    let mut meter = Meter { used: 0, limit: limits.max_work };
    let acquisition = super::wide_mul(2, n as u128)
        .and_then(|copy| wide_add(MANIFEST_C9_ACQUIRE_FIXED, copy))
        .map_err(Stage::Prepay)?;
    meter.pay(acquisition).map_err(Stage::Prepay)?;

    let original = crate::original_source::acquire_raw(root, raw).map_err(Stage::Raw)?;
    let bootstrap = local_bootstrap_bytes().map_err(Stage::BootstrapLayout)?;
    let working = root.charge_external(bootstrap).map_err(Stage::BootstrapCharge)?;
    construct_local_with_meter(original, working, limits, &mut meter).map_err(Stage::C9)
}

// Caller may prepay borrowed acquisition or inject controlled prior work on
// this same meter. Neither case establishes a production entry price.
#[cfg(test)]
fn construct_local_with_meter(
    original: OwnedCharged<Vec<u8>>,
    working: OwnedExternalCharge,
    limits: Limits,
    meter: &mut Meter,
) -> Result<OwnedCharged<ImportedValue>, Error> {
    let (counts, required, construction, facts) =
        local_quote_prefix(&original, &working, limits, meter)?;
    let numeric = super::bounded_integer_numeric_work(counts, facts.bounded_integer_numbers, limits)?;
    let work = quote_work(limits, counts, meter.used, construction, numeric)?;
    // ONE aggregate admission on the actual caller-owned top-level meter.
    // Replay and Number helpers retain their independently bounded child meters.
    meter.pay(wide_add(construction, wide_add(numeric, work.census)?)?)?;
    quote_resources(original, working, limits, counts, required, work)?
        .construct_paid(Some(facts))
}

/// Quote through the ordinary numeric gate with only the small-map backing
/// refinement. No construction/replay or original-ledger work debit.
#[cfg(test)]
pub(crate) fn quote_fresh_small_map_ordinary_numeric_for_test(
    original: OwnedCharged<Vec<u8>>,
    working: OwnedExternalCharge,
    limits: Limits,
) -> Result<u128, Error> {
    let mut meter = Meter { used: 0, limit: limits.max_work };
    let (counts, _, _, _) = local_quote_prefix(&original, &working, limits, &mut meter)?;
    numeric_work(counts, limits)
}

#[cfg(test)]
fn local_quote_prefix(
    original: &OwnedCharged<Vec<u8>>,
    working: &OwnedExternalCharge,
    limits: Limits,
    meter: &mut Meter,
) -> Result<(SourceCounts, usize, u128, super::ScanObservation), Error> {
    check_original(original, working)?;
    let bootstrap = local_bootstrap_bytes()?;
    if working.payload_bytes() < bootstrap {
        return Err(Error::Bootstrap);
    }
    let mut facts = super::ScanObservation::local();
    let counts = super::scan_original_body::<{ super::DEPTH }, false>(
        original, limits, bootstrap, working, meter, Some(&mut facts),
    )?;
    meter.pay(LOCAL_QUOTE_CONTROL)?;
    if counts.depth >= CENSUS_SLOTS {
        return Err(Error::DepthLimit);
    }
    let legacy_with_extra = add(payload(counts)?, local_bootstrap_extra()?)?;
    let required = fresh_small_map_payload_for_test(legacy_with_extra, facts.saved_tree_nodes)?;
    if required > limits.max_payload_bytes {
        return Err(Error::Capacity);
    }
    let construction = wide_add(
        shared_build_work(counts, original.payload().len(), 3)?,
        local_build_control(counts)?,
    )?;
    Ok((counts, required, construction, facts))
}

struct Run<'a> {
    original: &'a OwnedCharged<Vec<u8>>,
    limits: Limits,
    counts: SourceCounts,
    work: Work,
}
impl Run<'_> {
    fn run(self) -> Result<Value, Error> {
        let spans = replay(self.original, self.counts, self.limits)?;
        self.build_and_census(&spans)
    }

    #[cfg(test)]
    fn run_local(self, quoted: super::ScanObservation) -> Result<Value, Error> {
        let mut facts = super::ScanObservation::local();
        let mut actual = SourceCounts::default();
        let spans = super::replay_policy::<{ super::DEPTH }, false>(
            self.original, self.counts, self.limits, Some((&mut facts, &mut actual)),
        )?;
        // Both comparisons are prepaid by local_build_control. scan_work is
        // part of SourceCounts equality: success requires exact replay debit.
        if actual != self.counts || facts != quoted {
            return Err(Error::Schema);
        }
        self.build_and_census(&spans)
    }

    fn build_and_census(self, spans: &[Span]) -> Result<Value, Error> {
        let builder = Builder {
            raw: self.original.payload(),
            spans,
            numeric: Cell::new(Meter {
                used: 0,
                limit: self.work.numeric,
            }),
        };
        // Only an active local projection test records this. On failure the
        // recursive builder's initialized locals have already retired.
        #[cfg(test)]
        let mut partial = projection::AfterBuildFailure::new(self.original);
        let value = builder.json(0)?;
        #[cfg(test)]
        partial.disarm();
        let limits = census_limits(self.limits, self.counts, self.work.census)?;
        let backing = {
            let mut frames = CensusPool([const { NativeFrame::empty() }; CENSUS_SLOTS]);
            let mut session =
                census::Census::new(&mut frames.0, limits).map_err(|_| Error::Census)?;
            session
                .json(&value)
                .map_err(|_| Error::Census)?
                .backing_bytes()
        }; // erase ALL frame references before Value can move/drop
        if backing > source_backing(self.counts, size_of::<Value>())? {
            return Err(Error::Capacity);
        }
        #[cfg(test)]
        fresh_small_map_tests::record_retained_census(
            backing,
            limits.max_backing_bytes,
            self.counts,
        );
        Ok(value)
    }
}

#[cfg(test)]
#[path = "json_value_input_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "json_value_input_borrowed_manifest_tests.rs"]
mod borrowed_manifest_tests;

#[cfg(test)]
#[path = "json_value_exact_wide_tests.rs"]
pub(crate) mod exact_wide_tests;

#[cfg(test)]
mod fresh_small_map_tests {
    use super::*;
    use crate::plan_input::{allocation_factories_for_test, FACTORIES};
    use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct RetainedCensus {
        backing: usize,
        backing_cap: usize,
        legacy_source_bound: usize,
    }

    thread_local! {
        static SAVED_TREE_NODES: Cell<Option<usize>> = const { Cell::new(None) };
        static RETAINED_CENSUS: Cell<Option<RetainedCensus>> = const { Cell::new(None) };
    }

    pub(super) fn record_retained_census(backing: usize, backing_cap: usize, counts: SourceCounts) {
        // Only called after both gates passed. Observe the unchanged comparison
        // operand without introducing another fallible step into the run.
        if let Ok(legacy_source_bound) = source_backing(counts, size_of::<Value>()) {
            RETAINED_CENSUS.with(|trace| trace.set(Some(RetainedCensus {
                backing,
                backing_cap,
                legacy_source_bound,
            })));
        }
    }

    pub(super) fn take_retained_census() -> Option<(usize, usize, usize)> {
        RETAINED_CENSUS.with(Cell::take).map(|trace| {
            (trace.backing, trace.backing_cap, trace.legacy_source_bound)
        })
    }

    pub(super) fn override_payload(legacy: usize) -> Result<usize, Error> {
        match SAVED_TREE_NODES.with(Cell::take) {
            Some(saved) => fresh_small_map_payload_for_test(legacy, saved),
            None => Ok(legacy),
        }
    }

    // Disposable construction witness, not a complete quote. Its observation
    // pass and controls are outside the ordinary C9 slices/byte charge. The
    // actual quote scans again using the same immutable owners and selects only
    // a different construction payload. The census still takes the fixture
    // cap and compares against the legacy source backing bound.
    pub(super) fn construction_witness(
        original: OwnedCharged<Vec<u8>>,
        working: OwnedExternalCharge,
        limits: Limits,
    ) -> Result<ValueQuote, Error> {
        let (_, observation) = observe_fresh_small_maps_for_test(&original, &working, limits)?;
        struct ClearOverride;
        impl Drop for ClearOverride {
            fn drop(&mut self) {
                let _ = SAVED_TREE_NODES.with(Cell::take);
            }
        }
        let _clear = ClearOverride;
        SAVED_TREE_NODES.with(|saved| {
            assert!(saved.get().is_none());
            saved.set(Some(observation.saved_tree_nodes));
        });
        quote(original, working, limits)
    }

    fn limits() -> Limits {
        Limits {
            max_source_bytes: 4096,
            max_nodes: 256,
            max_depth: 16,
            max_string_bytes: 256,
            max_number_bytes: 16,
            max_number_work: 100_000,
            max_work: 1_000_000,
            max_payload_bytes: MAX_ALLOCATION_BYTES,
        }
    }

    fn owners(root: &OwnedBudget, raw: &[u8]) -> (OwnedCharged<Vec<u8>>, OwnedExternalCharge) {
        let original = root
            .charge_external(raw.len())
            .unwrap()
            .try_build(|_| {
                let mut bytes = Vec::with_capacity(raw.len());
                bytes.extend_from_slice(raw);
                assert_eq!(bytes.capacity(), raw.len());
                Ok(bytes)
            })
            .unwrap();
        let working = root.charge_external(bootstrap_bytes().unwrap()).unwrap();
        (original, working)
    }

    fn distinct_object(width: usize) -> String {
        // Preserve insertion order in the literal input, not a serialized Map.
        let entries: Vec<_> = (0..width).map(|i| format!(r#""k{i}":0"#)).collect();
        format!("{{{}}}", entries.join(","))
    }

    fn node_bytes() -> usize {
        pllm_models::owned_backing::checked_tree_node_bytes::<(String, Value)>().unwrap()
    }

    fn null_map(width: usize) -> String {
        let fields: Vec<_> = (0..width).map(|n| format!(r#""k{n:02}":null"#)).collect();
        format!("{{{}}}", fields.join(","))
    }

    // Independent logical layout arithmetic. Use the named control sizes, not
    // payload()/source_backing()/active_frames() or the tree pricing helper.
    // This is the 16-slot policy allowance, not measured std node allocation.
    const NODE_ALLOWANCE: usize =
        16 * (size_of::<(String, Value)>() + size_of::<usize>()) + 128;

    fn map_only_payload(spans: usize, depth: usize, keys: usize, tree_nodes: usize) -> usize {
        let layout = super::super::json_layout_scalars().unwrap();
        bootstrap_bytes().unwrap()
            + spans * layout.span
            + 2 * (depth + 2) * layout.frame_slots
            + layout.number_resources
            + keys
            + tree_nodes * NODE_ALLOWANCE
    }

    #[test]
    fn fresh_small_map_construction_exact_and_short_with_legacy_census() {
        let floor = OwnedBudget::resources().unwrap().initial_reserved_bytes;
        for (width, fresh_nodes, retained_nodes) in [(0, 1, 1), (11, 1, 11), (12, 13, 12)] {
            // Exercise width 11 inside a chain so the unchanged retained
            // backing cap has explicit headroom without spending that credit
            // on additional map members. Other widths use a root map.
            let wrappers = if width == 11 { 8 } else { 0 };
            let raw = format!(
                "{}{}{}",
                r#"{"x":"#.repeat(wrappers),
                null_map(width),
                "}".repeat(wrappers),
            );
            let raw = raw.as_bytes();
            let members = width + wrappers;
            let keys = 3 * width + wrappers;
            let legacy_nodes = 1 + width + 2 * wrappers;
            let fresh_nodes = fresh_nodes + wrappers;
            let legacy_source = legacy_nodes * NODE_ALLOWANCE + keys;
            let retained = (retained_nodes + wrappers) * NODE_ALLOWANCE + keys;
            let legacy_payload = map_only_payload(1 + 2 * members, 1 + wrappers, keys, legacy_nodes);
            let fresh_payload = map_only_payload(1 + 2 * members, 1 + wrappers, keys, fresh_nodes);
            assert!(retained <= fresh_payload);
            let expected_peak = floor
                + size_of::<OwnedCharged<Vec<u8>>>()
                + raw.len()
                + fresh_payload
                + size_of::<OwnedCharged<ImportedValue>>();
            let mut caps = Limits {
                max_number_work: 0,
                max_payload_bytes: legacy_payload,
                ..limits()
            };

            let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let (original, working) = owners(&root, raw);
            let comparison =
                compare_fresh_small_map_quote_for_test(&original, &working, caps).unwrap();
            assert_eq!(
                (comparison.legacy_payload, comparison.fresh_payload),
                (legacy_payload, fresh_payload),
            );
            let legacy = quote(original, working, caps).unwrap();
            let legacy_work = legacy.resources().work;
            assert_eq!(legacy_work.numeric, 0);
            let legacy = legacy.construct().unwrap();
            assert_eq!(RETAINED_CENSUS.with(Cell::take), Some(RetainedCensus {
                backing: retained, backing_cap: legacy_payload, legacy_source_bound: legacy_source,
            }));
            if width == 11 {
                // The old comparison must not be changed to the fresh source
                // backing, even though the census still fits the payload cap.
                assert!(retained > fresh_nodes * NODE_ALLOWANCE + keys);
                let (original, working) = owners(&root, raw);
                assert!(matches!(quote(original, working, Limits {
                    max_payload_bytes: fresh_payload, ..caps
                }), Err(Error::Capacity)));
            }

            caps.max_payload_bytes = fresh_payload - 1;
            let (original, working) = owners(&root, raw);
            let before = allocation_factories_for_test();
            assert!(matches!(construction_witness(original, working, caps), Err(Error::Capacity)));
            assert_eq!(allocation_factories_for_test(), before);

            caps.max_payload_bytes = fresh_payload;
            caps.max_work = legacy_work.total;
            for (root_limit, success) in [(expected_peak - 1, false), (expected_peak, true)] {
                let root = OwnedBudget::new(root_limit).unwrap();
                let (original, working) = owners(&root, raw);
                let q = construction_witness(original, working, caps).unwrap();
                assert_eq!(q.resources().required_working_payload, fresh_payload);
                assert_eq!(q.resources().work, legacy_work); // ordinary slices only
                let before = allocation_factories_for_test();
                let result = q.construct();
                if success {
                    let out = result.unwrap();
                    assert_eq!(allocation_factories_for_test() - before, 1 + 2 * members);
                    assert_eq!(out.payload().value(), legacy.payload().value());
                    assert_eq!(out.payload().raw(), raw);
                    let inner = (0..wrappers).fold(out.payload().value(), |value, _| &value["x"]);
                    let map = inner.as_object().unwrap();
                    assert_eq!(map.len(), width);
                    assert!(map.values().all(Value::is_null));
                    assert_eq!(root.budget().used_bytes(), expected_peak);
                    assert_eq!(RETAINED_CENSUS.with(Cell::take), Some(RetainedCensus {
                        backing: retained, backing_cap: fresh_payload, legacy_source_bound: legacy_source,
                    }));
                    drop(out);
                } else {
                    // Bootstrap and payload growth fit; the final inline owner
                    // admission is one byte short, before replay's first factory.
                    assert!(matches!(result, Err(Error::Native(NativeError::Resource))));
                    assert_eq!(allocation_factories_for_test(), before);
                    assert_eq!(RETAINED_CENSUS.with(Cell::take), None);
                    assert_eq!(root.budget().admitted_peak_bytes(), expected_peak
                        - size_of::<OwnedCharged<ImportedValue>>() + size_of::<OwnedExternalCharge>());
                }
                assert_eq!(root.budget().used_bytes(), floor);
            }
        }
    }

    #[test]
    fn fresh_small_map_construction_still_refuses_retained_census_cap() {
        // Same 11-wide fresh maps, but enough siblings to exceed the retained
        // cap after construction. Array slots keep their ordinary tariff.
        const MAPS: usize = 64;
        let raw = format!("[{}]", vec![null_map(11); MAPS].join(","));
        let slots = MAPS * size_of::<Value>();
        let fresh = map_only_payload(1 + MAPS * 23, 2, MAPS * 33, MAPS) + slots;
        let retained = MAPS * (11 * NODE_ALLOWANCE + 33) + slots;
        let legacy = fresh + MAPS * 11 * NODE_ALLOWANCE;
        assert!(fresh < retained && retained <= legacy);
        let caps = Limits {
            max_payload_bytes: legacy,
            max_source_bytes: 1 << 14,
            max_nodes: 2048,
            max_number_work: 0,
            ..limits()
        };
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let floor = root.budget().used_bytes();
        let (original, working) = owners(&root, raw.as_bytes());
        drop(quote(original, working, caps).unwrap().construct().unwrap());
        assert_eq!(RETAINED_CENSUS.with(Cell::take).unwrap().backing, retained);

        let (original, working) = owners(&root, raw.as_bytes());
        let q = construction_witness(
            original,
            working,
            Limits { max_payload_bytes: fresh, ..caps },
        ).unwrap();
        assert_eq!(q.resources().required_working_payload, fresh);
        let before = allocation_factories_for_test();
        assert!(matches!(q.construct(), Err(Error::Census)));
        assert_eq!(allocation_factories_for_test() - before, 2 + MAPS * 22);
        assert_eq!(RETAINED_CENSUS.with(Cell::take), None);
        assert_eq!(root.budget().used_bytes(), floor);
    }

    #[test]
    fn fresh_small_map_construction_duplicate_overlap_and_cleanup() {
        use projection::probes::{Kind, Scope};
        use std::panic::{catch_unwind, AssertUnwindSafe};

        // Five fresh nonempty maps, including both nested trees that coexist just
        // before replacing escaped 'a'; seven raw key/value occurrences.
        let raw = br#"{"a":{"old":{"x":null}},"\u0061":{"new":{"y":null}},"z":null}"#;
        let required = map_only_payload(15, 3, 11, 5);
        let caps = Limits {
            max_number_work: 0,
            max_payload_bytes: required,
            ..limits()
        };
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let floor = root.budget().used_bytes();
        let fresh = || {
            let (original, working) = owners(&root, raw);
            construction_witness(original, working, caps).unwrap()
        };
        let q = fresh();
        let peak = floor
            + size_of::<OwnedCharged<Vec<u8>>>()
            + raw.len()
            + required
            + size_of::<OwnedCharged<ImportedValue>>();
        assert_eq!(q.counts().map_entries, 7);
        assert_eq!(q.resources().required_working_payload, required);
        let out = q.construct().unwrap();
        assert_eq!(out.payload().value(), &serde_json::json!({"a": {"new": {"y": null}}, "z": null}));
        assert_eq!(RETAINED_CENSUS.with(Cell::take), Some(RetainedCensus {
            backing: 4 * NODE_ALLOWANCE + 6,
            backing_cap: required,
            legacy_source_bound: 12 * NODE_ALLOWANCE + 11,
        }));
        assert_eq!(root.budget().used_bytes(), peak);
        drop(out);
        assert_eq!(root.budget().used_bytes(), floor);

        // Replay, seven keys, seven insert attempts. At 13 the completed new
        // tree and decoded key have not been inserted; the old tree is still
        // live in the parent. At 14 insertion already retired the old tree.
        for (site, unwind) in [(13, false), (13, true), (14, false)] {
            let q = fresh();
            let raw_ptr = q.original.payload().as_ptr();
            let scope = Scope::start(None);
            let previous = FACTORIES.with(|state| {
                state.replace((0, (!unwind).then_some(site), unwind.then_some(site)))
            });
            let result = catch_unwind(AssertUnwindSafe(|| q.construct()));
            let reached = allocation_factories_for_test();
            FACTORIES.with(|state| state.set(previous));
            if unwind {
                assert!(result.is_err());
            } else {
                assert!(matches!(result.unwrap(), Err(Error::Factory)));
            }
            assert_eq!(reached, site);
            assert_eq!(RETAINED_CENSUS.with(Cell::take), None);
            // Existing post-builder probe: all recursive locals have unwound,
            // original raw and working coverage still live; not a per-drop trace.
            let events = scope.events();
            assert_eq!(events.len(), 1);
            let (kind, raw) = events[0];
            assert_eq!(kind, Kind::BuilderReturnedErrorOrUnwound);
            let raw = raw.unwrap();
            assert_eq!(raw.pointer, raw_ptr);
            assert_eq!(raw.counter, std::ptr::from_ref(root.budget()));
            assert_eq!(raw.used, peak);
            assert_eq!(root.budget().used_bytes(), floor);
        }
    }

    #[test]
    fn fresh_candidate_keeps_one_node_at_zero_and_eleven_but_not_twelve() {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        for (width, fresh_nodes) in [(0, 1), (11, 1), (12, 13)] {
            let raw = distinct_object(width);
            let (original, working) = owners(&root, raw.as_bytes());
            let limits = limits();
            let comparison = compare_fresh_small_map_quote_for_test(&original, &working, limits)
                .unwrap();
            assert_eq!(comparison.counts.objects, 1);
            assert_eq!(comparison.counts.map_entries, width);
            assert_eq!(comparison.saved_tree_nodes, 1 + width - fresh_nodes);
            let quote = quote(original, working, limits).unwrap();
            assert_eq!(comparison.legacy_payload, quote.resources().required_working_payload);
            assert_eq!(comparison.fresh_capacity_then_numeric, Ok(quote.resources().work.numeric));
            assert_eq!(
                comparison.legacy_payload - comparison.fresh_payload,
                (1 + width - fresh_nodes) * node_bytes(),
            );
            let value = quote.construct().unwrap();
            assert_eq!(value.payload().value().as_object().unwrap().len(), width);
        }
    }

    #[test]
    fn escaped_duplicate_saves_overwritten_objects_without_using_retained_width() {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        for (extra, savings) in [(0, 5), (10, 3)] {
            let raw = format!(
                r#"{{"a":{{"discard":[{{"gone":0}}]}}{},"\u0061":{{"last":1}}}}"#,
                r#", "a":null"#.repeat(extra),
            );
            let (original, working) = owners(&root, raw.as_bytes());
            let comparison = compare_fresh_small_map_quote_for_test(&original, &working, limits())
                .unwrap();
            assert_eq!(comparison.counts.objects, 4);
            assert_eq!(comparison.counts.map_entries, 5 + extra);
            assert_eq!(comparison.saved_tree_nodes, savings);
            assert_eq!(comparison.legacy_payload - comparison.fresh_payload, savings * node_bytes());
            let value = quote(original, working, limits()).unwrap().construct().unwrap();
            assert_eq!(value.payload().value(), &serde_json::json!({"a": {"last": 1}}));
        }
    }

    #[test]
    fn fresh_capacity_boundary_precedes_numeric_without_repricing_legacy_census() {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let raw = distinct_object(11);
        let (original, working) = owners(&root, raw.as_bytes());
        let mut caps = limits();
        let comparison = compare_fresh_small_map_quote_for_test(&original, &working, caps)
            .unwrap();
        let numeric = comparison.fresh_capacity_then_numeric.unwrap();
        assert!(numeric > 0);
        caps.max_number_work = 0;
        for (cap, expected) in [
            (comparison.fresh_payload - 1, Error::Capacity),
            (comparison.fresh_payload, Error::NumberWorkLimit),
        ] {
            caps.max_payload_bytes = cap;
            let (original, working) = owners(&root, raw.as_bytes());
            let hypothetical = compare_fresh_small_map_quote_for_test(&original, &working, caps)
                .unwrap();
            assert_eq!(hypothetical.fresh_capacity_then_numeric, Err(expected));
            assert!(matches!(quote(original, working, caps), Err(Error::Capacity)));
        }

        caps.max_number_work = numeric;
        caps.max_payload_bytes = comparison.fresh_payload;
        let (original, working) = owners(&root, raw.as_bytes());
        let at_fresh = compare_fresh_small_map_quote_for_test(&original, &working, caps)
            .unwrap();
        assert_eq!(at_fresh.fresh_capacity_then_numeric, Ok(numeric));
        assert!(matches!(quote(original, working, caps), Err(Error::Capacity)));

        caps.max_payload_bytes = comparison.legacy_payload - 1;
        let (original, working) = owners(&root, raw.as_bytes());
        assert!(matches!(quote(original, working, caps), Err(Error::Capacity)));
        caps.max_payload_bytes = comparison.legacy_payload;
        let (original, working) = owners(&root, raw.as_bytes());
        let quote = quote(original, working, caps).unwrap();
        let work = quote.resources().work;
        let value = quote.construct().unwrap();

        // Independent retained-Value census still prices per retained member,
        // not the fresh parser's one-node hypothesis. No reduced charge or
        // census comparison is issued by the candidate.
        let mut frames = CensusPool([const { NativeFrame::empty() }; CENSUS_SLOTS]);
        let limits = census_limits(caps, comparison.counts, work.census).unwrap();
        let mut session = census::Census::new(&mut frames.0, limits).unwrap();
        let backing = session.json(value.payload().value()).unwrap().backing_bytes();
        assert_eq!(backing, 11 * node_bytes() + comparison.counts.decoded_string_bytes);
        let fresh_source_backing = node_bytes() + comparison.counts.decoded_string_bytes;
        assert!(backing > fresh_source_backing);
        assert!(backing <= source_backing(comparison.counts, size_of::<Value>()).unwrap());
    }

    #[test]
    fn bounded_integer_mixed_spellings_keep_exact_span_number_semantics() {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let cases = [
            ("0", true),
            ("1", true),
            ("-1", true),
            ("999999999999999999", true),
            ("-999999999999999999", true),
            ("1000000000000000000", false), // representable, but 19 digits
            ("-1000000000000000000", false),
            ("-0", false),
            ("0.0", false),
            ("-0.0", false),
            ("1e0", false),
            ("-1E+2", false),
            ("0e-9", false),
            ("18446744073709551616", false),
            ("-9223372036854775809", false),
        ];
        let caps = Limits { max_number_bytes: 32, ..limits() };
        let spellings: Vec<_> = cases.iter().map(|&(spelling, _)| spelling).collect();
        // The overwritten 7 is real numeric work; numeric-looking keys/strings aren't.
        let raw = format!(r#"{{"a":7,"\u0061":[ {} ],"0":"-0"}}"#, spellings.join(", "));
        let (original, working) = owners(&root, raw.as_bytes());
        let mixed = compare_fresh_small_map_quote_for_test(&original, &working, caps).unwrap();
        let n = 1 + cases.len();
        let b = 1 + spellings.iter().map(|s| s.len()).sum::<usize>();
        let s = 1 + cases.iter().filter(|&&(_, bounded)| bounded).count();
        assert_eq!(mixed.saved_tree_nodes, 3);
        assert_eq!((mixed.counts.numbers, mixed.counts.number_bytes), (n, b));
        assert_eq!(mixed.bounded_integer_numbers, s);
        let legacy = quote(original, working, caps).unwrap();
        assert_eq!(legacy.counts().scan_work, mixed.counts.scan_work);
        assert_eq!(legacy.resources().work.numeric, (6 * b + 2102 * n) as u128);
        assert_eq!(mixed.fresh_capacity_then_numeric, Ok(legacy.resources().work.numeric));
        assert_eq!(
            mixed.fresh_capacity_then_bounded_integer_numeric,
            Ok((6 * b + 4 * n + 2098 * (n - s)) as u128),
        );
        let value = legacy.construct().unwrap();
        let array = value.payload().value()["a"].as_array().unwrap();
        assert_eq!(array.len(), cases.len());
        for ((spelling, bounded), actual) in cases.into_iter().zip(array) {
            // Isolate individual classifications so false positives and false
            // negatives cannot cancel in the mixed count.
            let (original, working) = owners(&root, spelling.as_bytes());
            let scalar = compare_fresh_small_map_quote_for_test(&original, &working, caps).unwrap();
            assert_eq!(scalar.bounded_integer_numbers, bounded as usize, "{spelling}");
            let expected = serde_json::from_slice::<serde_json::Number>(spelling.as_bytes()).unwrap();
            let Value::Number(actual) = actual else {
                panic!("constructed non-Number for {spelling}");
            };
            assert_eq!(actual, &expected, "{spelling}");
            assert_eq!(actual.is_f64(), expected.is_f64(), "{spelling}");
            if actual.is_f64() {
                assert_eq!(actual.as_f64().unwrap().to_bits(), expected.as_f64().unwrap().to_bits());
            }
            if spelling == "-0" {
                assert!(actual.is_f64());
                assert_eq!(actual.as_f64().unwrap().to_bits(), (-0.0_f64).to_bits());
            }
        }
    }

    #[test]
    fn bounded_integer_all_simple_inventory_matches_integer_and_serde_oracles() {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut spellings = vec![String::from("0")];
        let mut expected = vec![serde_json::Number::from(0_u64)];
        for digits in 1..=18 {
            let magnitude = 10_u64.pow(digits) - 1;
            spellings.extend([magnitude.to_string(), format!("-{magnitude}")]);
            expected.extend([
                serde_json::Number::from(magnitude),
                serde_json::Number::from(-(magnitude as i64)),
            ]);
        }
        let raw = format!("[{}]", spellings.join(","));
        let (original, working) = owners(&root, raw.as_bytes());
        let caps = Limits { max_number_bytes: 19, ..limits() };
        let comparison = compare_fresh_small_map_quote_for_test(&original, &working, caps).unwrap();
        // Independently count paired d/(d+1)-byte spellings for d=1..=18, plus zero.
        assert_eq!(comparison.counts.numbers, 37);
        assert_eq!(comparison.counts.number_bytes, 361);
        assert_eq!(comparison.bounded_integer_numbers, 37);
        assert_eq!(comparison.fresh_capacity_then_bounded_integer_numeric, Ok(6 * 361 + 4 * 37));
        let value = quote(original, working, caps).unwrap().construct().unwrap();
        let array = value.payload().value().as_array().unwrap();
        assert_eq!(array.len(), expected.len());
        for ((spelling, expected), actual) in spellings.iter().zip(expected).zip(array) {
            let oracle = serde_json::from_slice::<serde_json::Number>(spelling.as_bytes()).unwrap();
            assert_eq!(oracle, expected);
            assert!(!oracle.is_f64());
            assert_eq!(actual, &Value::Number(expected));
        }
    }

    #[test]
    fn bounded_integer_exact_and_one_short_after_fresh_map_capacity() {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let raw = br#"{"i":[0,-12],"f":1e0}"#;
        let (original, working) = owners(&root, raw);
        let mut caps = limits();
        let comparison = compare_fresh_small_map_quote_for_test(&original, &working, caps).unwrap();
        let exact = 6 * 7 + 4 * 3 + 2098;
        assert_eq!(comparison.fresh_capacity_then_bounded_integer_numeric, Ok(exact));
        for (payload, numeric, expected) in [
            (comparison.fresh_payload - 1, exact - 1, Err(Error::Capacity)),
            (comparison.fresh_payload, exact - 1, Err(Error::NumberWorkLimit)),
            (comparison.fresh_payload, exact, Ok(exact)),
        ] {
            caps.max_payload_bytes = payload;
            caps.max_number_work = numeric;
            let observed = compare_fresh_small_map_quote_for_test(&original, &working, caps).unwrap();
            assert_eq!(observed.fresh_capacity_then_bounded_integer_numeric, expected);
            assert_eq!(
                observed.fresh_capacity_then_numeric,
                Err(if payload < comparison.fresh_payload {
                    Error::Capacity
                } else {
                    Error::NumberWorkLimit
                }),
            );
            let (legacy_original, legacy_working) = owners(&root, raw);
            assert!(matches!(quote(legacy_original, legacy_working, caps), Err(Error::Capacity)));
        }
        caps.max_payload_bytes = comparison.legacy_payload;
        caps.max_number_work = exact;
        assert!(matches!(quote(original, working, caps), Err(Error::NumberWorkLimit)));
    }

    #[test]
    fn bounded_integer_witness_does_not_bypass_scanner_or_validate_numbers() {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut caps = limits();
        for (raw, expected) in [
            (&b"[01]"[..], Error::Syntax),
            (b"[-01]", Error::Syntax),
            (b"[1.]", Error::Syntax),
            (b"[1E+]", Error::Syntax),
            (b"[0x1]", Error::Syntax),
            (b"[1,]", Error::Syntax),
            (b"-999999999999999999", Error::NumberLimit),
        ] {
            caps.max_number_bytes = 18; // counts sign too, unlike witness digit bound
            let (original, working) = owners(&root, raw);
            assert_eq!(
                compare_fresh_small_map_quote_for_test(&original, &working, caps).unwrap_err(),
                expected,
            );
            assert!(matches!(quote(original, working, caps), Err(error) if error == expected));
        }

        let raw = b"[0, 1e9999]";
        let (original, working) = owners(&root, raw);
        let comparison = compare_fresh_small_map_quote_for_test(&original, &working, caps).unwrap();
        assert_eq!(comparison.bounded_integer_numbers, 1);
        assert_eq!(comparison.fresh_capacity_then_bounded_integer_numeric, Ok(6 * 7 + 4 * 2 + 2098));
        let legacy = quote(original, working, caps).unwrap();
        assert!(serde_json::from_slice::<serde_json::Number>(b"1e9999").is_err());
        assert!(matches!(legacy.construct(), Err(Error::InvalidNumber)));
    }
}

#[cfg(test)]
#[path = "json_value_input_paired_numeric_tests.rs"]
mod paired_numeric_tests;

/// Disposable paired-candidate construction attempt on the original ledger.
/// Observer scan/classification and harness controls are test-only, outside the
/// quoted slices: this is NOT a complete work tariff, paid baseline, production
/// fit, allocator claim, or replacement retained-Value census.
#[cfg(test)]
pub(crate) fn construct_paired_candidates_for_test(
    original: OwnedCharged<Vec<u8>>,
    working: OwnedExternalCharge,
    limits: Limits,
) -> Result<OwnedCharged<ImportedValue>, Error> {
    paired_numeric_tests::construct(original, working, limits)
}

#[cfg(test)]
pub(super) fn paired_numeric_debit_for_test(raw: &[u8]) -> Result<u128, Error> {
    paired_numeric_tests::debit(raw)
}

// Inert lexical snapshot seam. No caller/config path selects this policy yet.
// This is UTF-8 lexical ownership, NOT original-source identity or root admission.
// UTF-16/32 admission/decoding, Python strings (including lone surrogates), numeric
// conversion, export, normalization, dtype and source binding remain upstream or
// future gates. In particular no f64 or arbitrary integer is constructed here.
// Existing shared string decoding refuses lone surrogate escapes, just as the
// ordinary serde String pipeline does; this is NOT a claim to accept all Python
// strings. No new Unicode codec or decimal conversion primitive is introduced.

const LEXICAL_SLOTS: usize = 65;

/// Independent prepaid loop slices, never CPU fuel, credit lending or refunds.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct LexicalWork {
    pub quotation: u128,
    pub replay: u128,
    pub decode: u128,
    pub classify: u128,
    pub deduplicate: u128,
    pub cleanup: u128,
    pub total: u128,
}

/// Every slice has a ceiling as well as the aggregate ceiling in LexicalLimits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LexicalWorkLimits {
    pub quotation: u128,
    pub replay: u128,
    pub decode: u128,
    pub classify: u128,
    pub deduplicate: u128,
    pub cleanup: u128,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LexicalLimits {
    pub max_source_bytes: usize,
    pub max_nodes: usize,
    /// Value depth, root zero, at most 64; object keys do not increase depth.
    pub max_depth: usize,
    pub max_string_bytes: usize,
    pub max_number_bytes: usize,
    pub max_payload_bytes: usize,
    pub max_work: u128,
    pub work: LexicalWorkLimits,
}
impl LexicalLimits {
    fn scanner(self) -> Limits {
        Limits {
            max_source_bytes: self.max_source_bytes,
            max_nodes: self.max_nodes,
            max_depth: self.max_depth,
            max_string_bytes: self.max_string_bytes,
            max_number_bytes: self.max_number_bytes,
            // Lexical scanner never invokes numeric helpers or their limits.
            max_number_work: 0,
            max_work: self.max_work.min(self.work.quotation),
            max_payload_bytes: self.max_payload_bytes,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct LexicalResources {
    pub incoming_owner_bytes: usize,
    pub required_working_payload: usize,
    pub working_charge_bytes: usize,
    pub original_owners_peak_bytes: usize,
    pub work: LexicalWork,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LexicalKind {
    Object,
    Array,
    String,
    Number,
    True,
    False,
    Null,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LexicalNumberClass {
    Integer,
    Float,
}

/// Only borrowed facts; indices/ranges are descriptive, never detachable source
/// authority. Span preorder includes object keys, followed by their values.
/// Construction/retirement work is quoted here; repeated downstream traversal
/// (including borrowed UTF-8 lexeme checks) needs its own funded phase.
pub(crate) struct LexicalNodeRef<'a> {
    value: &'a LexicalValue,
    index: usize,
}
impl LexicalNodeRef<'_> {
    pub(crate) fn kind(&self) -> LexicalKind {
        lexical_kind(self.value.spans[self.index].kind)
    }
    pub(crate) fn raw_range(&self) -> std::ops::Range<usize> {
        let span = self.value.spans[self.index];
        span.start..span.end
    }
    /// Exclusive preorder span index, not a byte offset.
    pub(crate) fn subtree_end(&self) -> usize {
        self.value.spans[self.index].next
    }
    /// Object entries or array elements; scalars and keys have zero children.
    pub(crate) fn immediate_child_count(&self) -> usize {
        self.value.spans[self.index].children
    }
    pub(crate) fn decoded_string(&self) -> Option<&str> {
        self.value.strings[self.index].as_deref()
    }
    pub(crate) fn number(&self) -> Option<(&str, LexicalNumberClass)> {
        let span = self.value.spans[self.index];
        if span.kind != super::Kind::Number {
            return None;
        }
        // Immutable scanner proved UTF-8 and byte boundaries. No conversion.
        let raw = std::str::from_utf8(&self.value.raw()[span.start..span.end]).ok()?;
        Some((raw, if span.decoded == 0 {
            LexicalNumberClass::Integer
        } else {
            LexicalNumberClass::Float
        }))
    }
}

/// Declaration order: owned facts BEFORE actual UTF-8 owner, before outer guard.
/// Full original allocation (including spare capacity) is retained unchanged.
pub(crate) struct LexicalValue {
    spans: Vec<Span>,
    strings: Vec<Option<String>>,
    counts: SourceCounts,
    resources: LexicalResources,
    utf8: OwnedCharged<Vec<u8>>,
}
impl LexicalValue {
    pub(crate) fn raw(&self) -> &[u8] {
        self.utf8.payload()
    }
    pub(crate) fn raw_owner(&self) -> &OwnedCharged<Vec<u8>> {
        &self.utf8
    }
    pub(crate) fn counts(&self) -> &SourceCounts {
        &self.counts
    }
    pub(crate) fn resources(&self) -> &LexicalResources {
        &self.resources
    }
    pub(crate) fn node(&self, index: usize) -> Option<LexicalNodeRef<'_>> {
        self.spans.get(index)?;
        Some(LexicalNodeRef { value: self, index })
    }
}
impl Drop for LexicalValue {
    fn drop(&mut self) {
        // Explicit destruction also gives tests an observation AFTER actual fact
        // retirement while both actual original guards still cover the backing.
        drop(std::mem::take(&mut self.strings));
        drop(std::mem::take(&mut self.spans));
        #[cfg(test)]
        lexical_retired(self.utf8.budget());
        // utf8 then drops normally; OwnedCharged's working charge drops last.
    }
}

/// Owns actual inputs, not a borrowed byte surrogate or caller budget identity.
/// Field order also handles refusal before construction or quote cancellation.
pub(crate) struct LexicalQuote {
    utf8: OwnedCharged<Vec<u8>>,
    limits: LexicalLimits,
    counts: SourceCounts,
    resources: LexicalResources,
    charge: OwnedExternalCharge,
}
impl LexicalQuote {
    pub(crate) fn counts(&self) -> &SourceCounts {
        &self.counts
    }
    pub(crate) fn resources(&self) -> &LexicalResources {
        &self.resources
    }
    pub(crate) fn construct(mut self) -> Result<OwnedCharged<LexicalValue>, Error> {
        lexical_check_work(self.resources.work, self.limits)?;
        // Admit every future slice before growth/factories; no new ledger/root.
        let mut prepaid = Meter { used: 0, limit: self.limits.max_work };
        prepaid.pay(self.resources.work.total)?;
        self.charge.resize_payload(self.charge.payload_bytes().max(
            self.resources.required_working_payload,
        )).map_err(Error::Native)?;
        let Self { utf8, limits, counts, resources, charge } = self;
        let mut failure = None;
        // By-value capture keeps incoming owner in try_build even if its inline
        // admission fails. Partial facts retire inside run before captured utf8;
        // try_build retires its closure/locals before its covering charge.
        let result = charge.try_build(|_| {
            match (LexicalRun { utf8: &utf8, limits, counts }).run() {
                Ok((spans, strings)) => Ok(LexicalValue {
                    spans, strings, counts, resources, utf8,
                }),
                Err(error) => {
                    failure = Some(error);
                    Err(NativeError::Resource)
                }
            }
        });
        result.map_err(|native| failure.unwrap_or(Error::Native(native)))
    }
}

/// Fixed controls, scanner workspace, string partials and result-move overlap.
/// Must already be funded on the SAME actual charge before quote enters scan.
/// Logical payload/backing only: no native stack, allocator, CPU or RSS claim.
pub(crate) fn lexical_bootstrap_bytes() -> Result<usize, Error> {
    let controls = [
        size_of::<Scanner<'_, '_, '_, LEXICAL_SLOTS, true>>(),
        size_of::<LexicalQuote>(),
        size_of::<LexicalRun<'_>>(),
        size_of::<LexicalPartial<'_>>(),
        size_of::<LexicalValue>(),
        size_of::<LexicalLimits>(),
        size_of::<LexicalWorkLimits>(),
        size_of::<SourceCounts>(),
        size_of::<LexicalResources>(),
        size_of::<LexicalWork>(),
        size_of::<Meter>(),
        size_of::<Builder<'_>>(),
        size_of::<OwnedCharged<Vec<u8>>>(),
        size_of::<OwnedExternalCharge>(),
        size_of::<ExactBuffer<Span>>(),
        size_of::<ExactBuffer<Option<String>>>(),
        size_of::<ExactBuffer<u8>>(),
        size_of::<Vec<Span>>(),
        size_of::<Vec<Option<String>>>(),
        size_of::<Vec<u8>>(),
        size_of::<String>(),
        size_of::<std::string::FromUtf8Error>(),
        size_of::<Result<String, Error>>(),
        size_of::<Result<Vec<u8>, Error>>(),
        size_of::<Result<Vec<Span>, Error>>(),
        size_of::<Result<Vec<Option<String>>, Error>>(),
        size_of::<Result<(Vec<Span>, Vec<Option<String>>), Error>>(),
        size_of::<Result<(SourceCounts, Meter), Error>>(),
        size_of::<Result<SourceCounts, Error>>(),
        size_of::<Result<LexicalQuote, Error>>(),
        size_of::<Result<LexicalValue, NativeError>>(),
        size_of::<Result<OwnedCharged<LexicalValue>, NativeError>>(),
        size_of::<Result<OwnedCharged<LexicalValue>, Error>>(),
        size_of::<Result<&str, std::str::Utf8Error>>(),
        size_of::<Option<Error>>(),
        size_of::<Option<String>>(),
        size_of::<std::str::Bytes<'_>>(),
        size_of::<std::slice::Iter<'_, u8>>(),
        size_of::<std::ops::Range<usize>>(),
        size_of::<(usize, usize, usize, usize, Span, Span)>(),
        size_of::<[u8; 4]>(),
    ].into_iter().try_fold(0, add)?;
    // Full origin/destination control sets, not backing copies or ABI estimates.
    super::mul(controls, 2)
}

fn lexical_payload(counts: SourceCounts) -> Result<usize, Error> {
    [
        lexical_bootstrap_bytes()?,
        layout_bytes::<Span>(counts.spans).map_err(|_| Error::Overflow)?,
        layout_bytes::<Option<String>>(counts.spans).map_err(|_| Error::Overflow)?,
        counts.decoded_string_bytes,
        // Conservative complete partial String/error overlap; no retirement credit.
        counts.largest_string,
    ].into_iter().try_fold(0, add)
}

fn lexical_work(counts: SourceCounts, bytes: usize, quotation: u128) -> Result<LexicalWork, Error> {
    let n = counts.spans as u128;
    let b = bytes as u128;
    let d = counts.decoded_string_bytes as u128;
    let l = counts.largest_string as u128;
    // Replay: measured peek/read/emit events + N initialization visits, fixed
    // scanner init/drop and N control/finish visits. No numeric helper work.
    let replay = wide_add(counts.scan_work, wide_add(super::wide_mul(n, 2)?,
        (2 * LEXICAL_SLOTS + 4) as u128)?)?;
    // Decode: complete raw escape/hex reads (<=B), writes (D), String UTF-8
    // validation (D), and per-span initialize/dispatch/push/return controls.
    let decode = [super::wide_mul(b, 4)?, super::wide_mul(d, 4)?,
        super::wide_mul(n, 8)?, 4].into_iter().try_fold(0, wide_add)?;
    // Every numeric byte at most once; every span dispatched once plus return.
    let classify = wide_add(counts.number_bytes as u128, super::wide_mul(n, 2)?)?;
    // Per object m*(m-1)/2 comparisons <= m^2. Span.next skips whole values;
    // key equality <= largest_string bytes + length check, plus two skip visits.
    let deduplicate = wide_add(n, wide_add(
        super::wide_mul(counts.map_squares, wide_add(l, 3)?)?,
        super::wide_mul(counts.map_entries as u128, 2)?,
    )?)?;
    // Full or partial strings/spans, decoded/partial byte retirement, controls.
    // Deallocation/allocator internals are excluded; no buffer erasure is claimed.
    let cleanup = [super::wide_mul(n, 2)?, d, l,
        (2 * LEXICAL_SLOTS + 8) as u128].into_iter().try_fold(0, wide_add)?;
    let total = [quotation, replay, decode, classify, deduplicate, cleanup]
        .into_iter().try_fold(0, wide_add)?;
    Ok(LexicalWork { quotation, replay, decode, classify, deduplicate, cleanup, total })
}

fn lexical_check_work(work: LexicalWork, limits: LexicalLimits) -> Result<(), Error> {
    let caps = limits.work;
    for (used, cap) in [
        (work.quotation, caps.quotation), (work.replay, caps.replay),
        (work.decode, caps.decode), (work.classify, caps.classify),
        (work.deduplicate, caps.deduplicate), (work.cleanup, caps.cleanup),
        (work.total, limits.max_work),
    ] {
        if used > cap {
            return Err(Error::WorkLimit);
        }
    }
    Ok(())
}

pub(crate) fn quote_lexical(
    utf8: OwnedCharged<Vec<u8>>,
    charge: OwnedExternalCharge,
    limits: LexicalLimits,
) -> Result<LexicalQuote, Error> {
    // Establish deterministic backing-before-working-charge retirement even on
    // early refusal. No count-dependent factory or decoded owner exists yet.
    let mut quote = LexicalQuote {
        utf8, charge, limits, counts: SourceCounts::default(),
        resources: LexicalResources::default(),
    };
    check_original(&quote.utf8, &quote.charge)?;
    let (counts, meter) = super::scan_original_policy::<LEXICAL_SLOTS, true>(
        &quote.utf8, limits.scanner(), lexical_bootstrap_bytes()?, &quote.charge,
        #[cfg(test)]
        None,
    )?;
    let required = lexical_payload(counts)?;
    if required > limits.max_payload_bytes {
        return Err(Error::Capacity);
    }
    let work = lexical_work(counts, quote.utf8.payload().len(), meter.used)?;
    lexical_check_work(work, limits)?;
    let working_charge_bytes = add(required.max(quote.charge.payload_bytes()),
        size_of::<OwnedCharged<LexicalValue>>())?;
    quote.counts = counts;
    quote.resources = LexicalResources {
        incoming_owner_bytes: quote.utf8.charged_bytes(),
        required_working_payload: required,
        working_charge_bytes,
        original_owners_peak_bytes: add(quote.utf8.charged_bytes(), working_charge_bytes)?,
        work,
    };
    Ok(quote)
}

struct LexicalPartial<'a> {
    strings: Vec<Option<String>>,
    spans: Vec<Span>,
    budget: &'a Budget,
}
impl Drop for LexicalPartial<'_> {
    fn drop(&mut self) {
        let had_facts = !self.spans.is_empty();
        drop(std::mem::take(&mut self.strings));
        drop(std::mem::take(&mut self.spans));
        #[cfg(test)]
        if had_facts {
            lexical_retired(self.budget);
        }
        #[cfg(not(test))]
        let _ = (had_facts, self.budget);
    }
}

struct LexicalRun<'a> {
    utf8: &'a OwnedCharged<Vec<u8>>,
    limits: LexicalLimits,
    counts: SourceCounts,
}
impl LexicalRun<'_> {
    fn run(self) -> Result<(Vec<Span>, Vec<Option<String>>), Error> {
        let mut partial = LexicalPartial {
            strings: Vec::new(),
            spans: super::replay_policy::<LEXICAL_SLOTS, true>(
                self.utf8, self.counts, self.limits.scanner(),
                #[cfg(test)]
                None,
            )?,
            budget: self.utf8.budget(),
        };
        let mut strings = super::exact::<Option<String>>(self.counts.spans)?;
        // Same string primitive and immutable replay facts, NEVER Builder::number.
        let builder = Builder {
            raw: self.utf8.payload(), spans: &partial.spans,
            numeric: Cell::new(Meter { used: 0, limit: 0 }),
        };
        for index in 0..partial.spans.len() {
            let string = if partial.spans[index].kind == super::Kind::String {
                Some(builder.string(index)?)
            } else {
                None
            };
            super::push(&mut strings, string)?;
        }
        partial.strings = super::finish(strings)?;
        lexical_classify(&mut partial.spans, self.utf8.payload(), None)?;
        lexical_deduplicate(&partial.spans, &partial.strings, None)?;
        Ok((std::mem::take(&mut partial.spans), std::mem::take(&mut partial.strings)))
    }
}

fn lexical_classify<T: super::ScanUnit>(spans: &mut [Span], raw: &[T], mut meter: Option<&mut Meter>) -> Result<(), Error> {
    for span in spans {
        if let Some(m) = meter.as_deref_mut() { m.pay(1)?; }
        if span.kind == super::Kind::Number {
            span.decoded = 0;
            for unit in &raw[span.start..span.end] {
                if let Some(m) = meter.as_deref_mut() { m.pay(1)?; }
                if matches!(unit.point(), 0x2e | 0x65 | 0x45) { span.decoded = 1; break; }
            }
        }
    }
    Ok(())
}
fn lexical_deduplicate<T: PartialEq>(spans: &[Span], strings: &[Option<T>], mut payment: Option<(&mut Meter, usize)>) -> Result<(), Error> {
    for (object, span) in spans.iter().enumerate() {
        if let Some((meter, _)) = &mut payment { meter.pay(1)?; }
        if span.kind != super::Kind::Object {
            continue;
        }
        let mut left = object + 1;
        while left < span.next {
            if let Some((meter, _)) = &mut payment { meter.pay(2)?; }
            let left_value = spans[left].next;
            let mut right = spans[left_value].next;
            while right < span.next {
                if let Some((meter, largest)) = &mut payment { meter.pay(wide_add(*largest as u128, 3)?)?; }
                if strings[left] == strings[right] {
                    return Err(Error::DuplicateField);
                }
                right = spans[spans[right].next].next;
            }
            left = spans[left_value].next;
        }
    }
    Ok(())
}

// Private point lexical bridge. Not selected by any parser/configuration path.
// Explicit domains: capacities below are raw BYTES, source/string/number POINTS;
// Span ranges and number spellings below always index immutable decoded points.
use crate::json_bytes_codec::PendingDecodedCustody;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PointError { Source(crate::original_source::Error), Input(Error) }
impl From<Error> for PointError { fn from(error: Error) -> Self { Self::Input(error) } }

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PointWork {
    pub quotation: u128, pub replay: u128, pub strings: u128,
    pub classify: u128, pub deduplicate: u128, pub cleanup: u128,
    pub transition: u128, pub total: u128,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct PointLexicalLimits {
    pub max_raw_capacity_bytes: usize, pub max_points: usize, pub max_nodes: usize,
    pub max_depth: usize, pub max_string_points: usize, pub max_total_string_points: usize,
    pub max_number_points: usize, pub max_payload_bytes: usize, pub max_work: u128,
    /// Each field independently caps its named slice; total is also capped.
    pub work: PointWork,
}
impl PointLexicalLimits {
    fn scanner(self) -> super::PointScanLimits {
        super::PointScanLimits { nodes: self.max_nodes, depth: self.max_depth,
            string_points: self.max_string_points, number_points: self.max_number_points }
    }
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PointResources {
    pub points: usize, pub spans: usize, pub string_points: usize, pub largest_string_points: usize,
    pub number_points: usize, pub pending_owner_bytes: usize, pub raw_owner_bytes: usize,
    pub decoded_capacity_bytes: usize, pub required_working_payload: usize,
    pub working_charge_bytes: usize, pub work: PointWork,
}

// E01 incoming move; E02 pending coverage; E03 point coverage; E04 raw coverage;
// E05 root/controller identity; E06 working identity; E07 controls floor;
// E08 explicit length/limit checks; E09 checked Q/layout/u64 preparation;
// E10 original debit; E11 quote move; E12 scanner entry; E13 scanner return;
// E14 payload quote; E15 future-work quote/caps; E16 resources finalization;
// E17 quote return; E18 incoming retirement; E19 quote retirement; E20 working
// retirement. Success pays ALL 20; pre-debit refusal has ONLY the explicitly
// approved bounded metadata envelope, no fictional charge or content access.
const POINT_ENTRY_WORK: u128 = 20;
// C01 sticky check; C02 slice/aggregate check; C03 future debit; C04 growth;
// C05 capture move; C06 inline/factory entry; C07 run entry; C08 run return;
// C09 output assembly; C10 sticky check; C11 outcome move; C12 capture retirement.
// C13 closure-layout validation: BOTH size and alignment against the single
// admitted PointCapture slot. One qualified layout operation group, NOT CPU ops;
// prepaid separately rather than silently folding this check into C05 or old 12.
const POINT_TRANSITION_WORK: u128 = 13;
// R01 partial, R02 run, R03 quote, R04 output, R05 retained-owner wrapper,
// R06 working retirement. S string slots + S spans, NO D-point erase traversal.
const POINT_RETIRE_WORK: u128 = 6;

struct PointIncoming {
    pending: OwnedCharged<PendingDecodedCustody>,
    working: OwnedExternalCharge,
}
pub(crate) struct PointLexicalQuote {
    incoming: PointIncoming,
    limits: PointLexicalLimits,
    counts: SourceCounts, // private policy units: decoded_string_bytes means POINTS
    resources: PointResources,
}
struct PointFacts { strings: Vec<Option<Vec<u32>>>, spans: Vec<Span> }
struct PointPartial<'a> { facts: PointFacts, budget: &'a Budget }
impl Drop for PointPartial<'_> {
    fn drop(&mut self) {
        #[cfg(test)]
        let had_facts = !self.facts.spans.is_empty();
        drop(std::mem::take(&mut self.facts.strings));
        drop(std::mem::take(&mut self.facts.spans));
        #[cfg(test)]
        if had_facts { lexical_retired(self.budget); }
        #[cfg(not(test))]
        let _ = self.budget;
    }
}
/// Facts retire before the WHOLE pending owner, its raw/point backing, original
/// phase/controller and codec guard. The enclosing lexical guard retires last.
/// Borrowed views confer no source authority. Subsequent traversal/consumption
/// needs its own admission; construction funding is not reusable downstream fuel.
pub(crate) struct PointLexicalCustody {
    facts: PointFacts,
    counts: SourceCounts,
    resources: PointResources,
    pending: OwnedCharged<PendingDecodedCustody>,
}
impl Drop for PointLexicalCustody {
    fn drop(&mut self) {
        drop(std::mem::take(&mut self.facts.strings));
        drop(std::mem::take(&mut self.facts.spans));
        #[cfg(test)]
        lexical_retired(self.pending.budget());
    }
}
pub(crate) struct PointNodeRef<'a> { owner: &'a PointLexicalCustody, index: usize }
impl PointNodeRef<'_> {
    pub(crate) fn point_range(&self) -> std::ops::Range<usize> {
        let span = self.owner.facts.spans[self.index]; span.start..span.end
    }
    pub(crate) fn kind(&self) -> LexicalKind { lexical_kind(self.owner.facts.spans[self.index].kind) }
    pub(crate) fn subtree_end(&self) -> usize { self.owner.facts.spans[self.index].next }
    pub(crate) fn immediate_child_count(&self) -> usize { self.owner.facts.spans[self.index].children }
    pub(crate) fn string_points(&self) -> Option<&[u32]> { self.owner.facts.strings[self.index].as_deref() }
    /// Scanner established ASCII JSON spelling, returned without conversion or
    /// revalidation traversal. Downstream repeated use needs its own payment.
    pub(crate) fn number_points(&self) -> Option<(&[u32], LexicalNumberClass)> {
        let span = self.owner.facts.spans[self.index];
        if span.kind != super::Kind::Number { return None; }
        Some((&self.owner.points()[span.start..span.end], if span.decoded == 0 {
            LexicalNumberClass::Integer
        } else { LexicalNumberClass::Float }))
    }
}
fn lexical_kind(kind: super::Kind) -> LexicalKind {
    match kind { super::Kind::Object => LexicalKind::Object, super::Kind::Array => LexicalKind::Array,
        super::Kind::String => LexicalKind::String, super::Kind::Number => LexicalKind::Number,
        super::Kind::True => LexicalKind::True, super::Kind::False => LexicalKind::False,
        super::Kind::Null => LexicalKind::Null }
}
impl PointLexicalCustody {
    pub(crate) fn points(&self) -> &[u32] { self.pending.payload().decoded().codepoints() }
    pub(crate) fn raw_owner(&self) -> &OwnedCharged<Vec<u8>> { self.pending.payload().decoded().original_owner() }
    pub(crate) fn decoded_owner(&self) -> &OwnedCharged<PendingDecodedCustody> { &self.pending }
    pub(crate) fn resources(&self) -> &PointResources { &self.resources }
    pub(crate) fn node(&self, index: usize) -> Option<PointNodeRef<'_>> {
        self.facts.spans.get(index)?; Some(PointNodeRef { owner: self, index })
    }
}

struct PointRun<'a> {
    pending: &'a OwnedCharged<PendingDecodedCustody>, counts: SourceCounts,
    limits: PointLexicalLimits, work: PointWork,
}
struct PointFactory {
    pending: OwnedCharged<PendingDecodedCustody>, counts: SourceCounts,
    limits: PointLexicalLimits, resources: PointResources,
}
struct PointCapture<'a> { factory: PointFactory, failure: &'a Cell<Option<Error>> }
impl PointCapture<'_> {
    fn build(self) -> Result<PointLexicalCustody, NativeError> {
        let result = (PointRun { pending: &self.factory.pending, counts: self.factory.counts,
            limits: self.factory.limits, work: self.factory.resources.work }).run();
        match result {
            Ok(facts) => Ok(PointLexicalCustody { facts, counts: self.factory.counts,
                resources: self.factory.resources, pending: self.factory.pending }),
            Err(error) => { self.failure.set(Some(error)); Err(NativeError::Resource) }
        }
    }
}

/// Named inventory, evaluated at compile time: no runtime inventory traversal.
/// Each entry is an actual body/return/capture slot, not a blanket multiplier.
/// Backings are separate. Physical stack/allocator internals remain excluded.
pub(crate) fn point_lexical_control_bytes() -> Result<usize, Error> {
    const BYTES: Option<usize> = {
        let slots = [
            size_of::<PointIncoming>(), // E01 entry owner
            size_of::<OwnedCharged<PendingDecodedCustody>>(), // argument move
            size_of::<OwnedExternalCharge>(), // working argument move
            size_of::<PointLexicalLimits>(), // argument
            size_of::<PointLexicalQuote>(), // E11 quote construction
            size_of::<Result<PointLexicalQuote, PointError>>(), // E17 result move
            size_of::<PointLexicalQuote>(), // C01 consuming self
            size_of::<PointFactory>(), // C05 factory destination
            size_of::<PointCapture<'_>>(), // C05 capture origin
            size_of::<PointCapture<'_>>(), // C06 single-by-value closure slot; checked
            size_of::<PointRun<'_>>(), // C07 run frame
            size_of::<PointPartial<'_>>(), // R01 partial
            size_of::<PointFacts>(), // C08 return facts
            size_of::<PointLexicalCustody>(), // C09 output construction
            size_of::<Result<PointLexicalCustody, NativeError>>(), // factory result
            size_of::<OwnedCharged<PointLexicalCustody>>(), // C11 output owner
            size_of::<Result<OwnedCharged<PointLexicalCustody>, NativeError>>(),
            size_of::<Result<OwnedCharged<PointLexicalCustody>, PointError>>(),
            size_of::<Scanner<'_, '_, '_, 65, true, u32>>(), // shared sequential passes
            size_of::<PointLexicalLimits>(), // run/quote overlap
            size_of::<PointResources>(), // E16 resource origin
            size_of::<PointWork>(), // E15 work origin
            size_of::<SourceCounts>(), // count return
            size_of::<Result<SourceCounts, Error>>(),
            size_of::<ExactBuffer<Span>>(), // replay slots
            size_of::<ExactBuffer<Option<Vec<u32>>>>(), // string slots
            size_of::<Vec<u32>>(), // ONE partial string
            size_of::<Result<Vec<u32>, Error>>(), // partial string move
            size_of::<Result<PointFacts, Error>>(),
            size_of::<Cell<Option<Error>>>(), // failure channel
            size_of::<(Meter, Meter, Meter, Meter, Meter)>(), // quote/replay/string/classify/dedup
            size_of::<(&[u32], &[Span], &[Option<Vec<u32>>], &Budget)>(), // run borrows
            size_of::<(&mut usize, &mut Meter, Option<&mut Vec<u32>>)>(), // string call
            size_of::<(usize, usize, usize, usize, Span, Span)>(), // dedup cursor
            size_of::<(usize, usize, usize, u32, u32, u32)>(), // string/probe cursor
            size_of::<(usize, usize, usize, u128, u128, u128, u128)>(), // quote/layout
            size_of::<Result<u128, Error>>(), size_of::<Result<usize, Error>>(),
            size_of::<Result<(), crate::original_source::Error>>(),
            size_of::<std::ops::Range<usize>>(), // number cursor
        ];
        let mut total = Some(0usize);
        let mut i = 0;
        while i < slots.len() {
            total = match total { Some(n) => n.checked_add(slots[i]), None => None };
            i += 1;
        }
        total
    };
    BYTES.ok_or(Error::Overflow)
}

fn point_q(p: usize) -> Result<u128, Error> {
    let p = p as u128;
    let u = wide_add(p, 1)?;
    wide_add(130, wide_add(super::wide_mul(2, p)?, wide_add(super::wide_mul(16, u)?,
        wide_add(1, super::wide_mul(6, p / 6)?)?)?)?)
}
fn point_work(counts: SourceCounts, p: usize, quotation: u128) -> Result<PointWork, Error> {
    let s = counts.spans as u128;
    let replay = wide_add(counts.scan_work, wide_add(super::wide_mul(2, s)?, 134)?)?;
    let strings = wide_add(p as u128, wide_add(super::wide_mul(6, (p / 6) as u128)?,
        wide_add(counts.decoded_string_bytes as u128, wide_add(super::wide_mul(4, s)?, 2)?)?)?)?;
    let classify = wide_add(counts.number_bytes as u128, s)?;
    let deduplicate = wide_add(s, wide_add(super::wide_mul(counts.map_squares,
        wide_add(counts.largest_string as u128, 3)?)?, super::wide_mul(2, counts.map_entries as u128)?)?)?;
    let cleanup = wide_add(super::wide_mul(2, s)?, POINT_RETIRE_WORK)?;
    let transition = POINT_TRANSITION_WORK;
    let total = wide_add(quotation, wide_add(replay, wide_add(strings,
        wide_add(classify, wide_add(deduplicate, wide_add(cleanup, transition)?)?)?)?)?)?;
    Ok(PointWork { quotation, replay, strings, classify, deduplicate, cleanup, transition, total })
}
fn point_check(work: PointWork, limits: PointLexicalLimits) -> Result<(), Error> {
    // Seven named slice caps + two aggregate caps, no runtime inventory/fold.
    // This scalar admission
    // group is E15/C02, NOT an extra unpriced span/content traversal.
    let cap = limits.work;
    if work.quotation > cap.quotation || work.replay > cap.replay || work.strings > cap.strings
        || work.classify > cap.classify || work.deduplicate > cap.deduplicate
        || work.cleanup > cap.cleanup || work.transition > cap.transition
        || work.total > cap.total || work.total > limits.max_work { return Err(Error::WorkLimit); }
    Ok(())
}
fn point_payload(counts: SourceCounts) -> Result<usize, Error> {
    let n = add(point_lexical_control_bytes()?, layout_bytes::<Span>(counts.spans).map_err(|_| Error::Overflow)?)?;
    let n = add(n, layout_bytes::<Option<Vec<u32>>>(counts.spans).map_err(|_| Error::Overflow)?)?;
    let n = add(n, layout_bytes::<u32>(counts.decoded_string_bytes).map_err(|_| Error::Overflow)?)?;
    add(n, layout_bytes::<u32>(counts.largest_string).map_err(|_| Error::Overflow)?)
}

pub(crate) fn quote_pending_lexical(pending: OwnedCharged<PendingDecodedCustody>,
    working: OwnedExternalCharge, limits: PointLexicalLimits) -> Result<PointLexicalQuote, PointError> {
    let incoming = PointIncoming { pending, working }; // E01; fixed refusal envelope
    let pending = incoming.pending.payload();
    let decoded = pending.decoded();
    let raw = decoded.original_owner();
    // E02-E07 metadata ONLY; no points or bytes inspected.
    if incoming.pending.charged_bytes() < decoded.resources().working_charge_bytes {
        return Err(Error::OriginalOwner.into());
    }
    let capacity_bytes = layout_bytes::<u32>(pending.point_capacity()).map_err(|_| Error::Overflow)?;
    if capacity_bytes > decoded.resources().point_capacity_bytes
        || raw.charged_bytes() < add(size_of::<OwnedCharged<Vec<u8>>>(), raw.payload().capacity())? {
        return Err(Error::OriginalOwner.into());
    }
    pending.lexical_identity(incoming.pending.budget()).map_err(PointError::Source)?;
    if !std::ptr::eq(raw.budget(), incoming.pending.budget())
        || !incoming.working.is_for(incoming.pending.budget()) { return Err(Error::Counter.into()); }
    let controls = point_lexical_control_bytes()?;
    if incoming.working.payload_bytes() < controls { return Err(Error::Bootstrap.into()); }
    let p = decoded.codepoints().len(); // slice length ONLY, never content
    if raw.payload().capacity() > limits.max_raw_capacity_bytes || p > limits.max_points {
        return Err(Error::SourceLimit.into());
    }
    if incoming.working.payload_bytes() > limits.max_payload_bytes { return Err(Error::Capacity.into()); }
    let q = point_q(p)?;
    let quotation = wide_add(q, POINT_ENTRY_WORK)?;
    if quotation > limits.work.quotation || quotation > limits.max_work || quotation > limits.work.total {
        return Err(Error::WorkLimit.into());
    }
    // E08-E10: ONE original attempt debit; refusal consumes custody, no retry.
    pending.lexical_debit(quotation).map_err(PointError::Source)?;
    // All scanner controls were admitted and success entry funded BEFORE here.
    let mut quote = PointLexicalQuote { incoming, limits, counts: SourceCounts::default(), resources: PointResources::default() };
    let mut meter = Meter { used: 0, limit: q };
    meter.pay(130)?; // 65 init + actual Drop's 65 retirement visits
    #[cfg(test)]
    POINT_SCANS.with(|n| n.set(n.get() + 1));
    let counts = Scanner::<65, true, u32> {
        raw: quote.incoming.pending.payload().decoded().codepoints(), position: 0,
        stack: [super::Frame::EMPTY; 65], active: 0, stats: SourceCounts::default(),
        meter: &mut meter, output: None, limits: limits.scanner(),
    }.run()?;
    if counts.decoded_string_bytes > limits.max_total_string_points { return Err(Error::StringLimit.into()); }
    let required = point_payload(counts)?;
    let actual_payload = required.max(quote.incoming.working.payload_bytes());
    if actual_payload > limits.max_payload_bytes { return Err(Error::Capacity.into()); }
    let work = point_work(counts, p, quotation)?;
    point_check(work, limits)?;
    quote.counts = counts;
    quote.resources = PointResources { points: p, spans: counts.spans,
        string_points: counts.decoded_string_bytes, largest_string_points: counts.largest_string,
        number_points: counts.number_bytes, pending_owner_bytes: quote.incoming.pending.charged_bytes(),
        raw_owner_bytes: quote.incoming.pending.payload().decoded().original_owner().charged_bytes(),
        decoded_capacity_bytes: capacity_bytes, required_working_payload: required,
        working_charge_bytes: add(actual_payload, size_of::<OwnedCharged<PointLexicalCustody>>())?, work };
    Ok(quote)
}
impl PointLexicalQuote {
    pub(crate) fn resources(&self) -> &PointResources { &self.resources }
    pub(crate) fn construct(mut self) -> Result<OwnedCharged<PointLexicalCustody>, PointError> {
        // Same bounded consuming metadata-only refusal rule as quote entry.
        // C01-C03 are paid on SUCCESS, never fictitiously on terminal refusal.
        self.incoming.pending.payload().lexical_identity(self.incoming.pending.budget()).map_err(PointError::Source)?;
        point_check(self.resources.work, self.limits)?;
        let future = self.resources.work.total.checked_sub(self.resources.work.quotation).ok_or(Error::Overflow)?;
        // ALL future slices and cleanup BEFORE growth/capture/inline/factory.
        self.incoming.pending.payload().lexical_debit(future).map_err(PointError::Source)?;
        let payload = self.resources.required_working_payload.max(self.incoming.working.payload_bytes());
        self.incoming.working.resize_payload(payload).map_err(Error::Native)?;
        let Self { incoming: PointIncoming { pending, working }, counts, limits, resources } = self;
        let failure = Cell::new(None);
        let capture = PointCapture { factory: PointFactory { pending, counts, limits, resources }, failure: &failure };
        let build = move |_: &Budget| capture.build();
        // Actual closure has ONE by-value named capture. Refuse if compiler's
        // concrete closure exceeds its admitted named slot; no ABI claim.
        if std::mem::size_of_val(&build) > size_of::<PointCapture<'_>>()
            || std::mem::align_of_val(&build) > std::mem::align_of::<PointCapture<'_>>() {
            drop(build); return Err(Error::Capacity.into());
        }
        let output = working.try_build(build).map_err(|native| PointError::Input(failure.get().unwrap_or(Error::Native(native))))?;
        output.payload().pending.payload().lexical_identity(output.budget()).map_err(PointError::Source)?;
        Ok(output)
    }
}

impl PointRun<'_> {
    fn run(self) -> Result<PointFacts, Error> {
        #[cfg(test)]
        point_factory_entry()?;
        let points = self.pending.payload().decoded().codepoints();
        let mut partial = PointPartial { facts: PointFacts { strings: Vec::new(), spans: Vec::new() }, budget: self.pending.budget() };
        let mut spans = super::exact::<Span>(self.counts.spans)?;
        for _ in 0..self.counts.spans { super::push(&mut spans, Span::EMPTY)?; }
        partial.facts.spans = super::finish(spans)?;
        let mut meter = Meter { used: 0, limit: self.work.replay };
        meter.pay(wide_add(super::wide_mul(2, self.counts.spans as u128)?, 134)?)?;
        #[cfg(test)]
        POINT_SCANS.with(|n| n.set(n.get() + 1));
        let replay = Scanner::<65, true, u32> {
            raw: points, position: 0, stack: [super::Frame::EMPTY; 65], active: 0,
            stats: SourceCounts::default(), meter: &mut meter,
            output: Some(&mut partial.facts.spans), limits: self.limits.scanner(),
        }.run()?;
        if replay.spans != self.counts.spans || replay.scan_work != self.counts.scan_work { return Err(Error::Capacity); }
        let mut strings = super::exact::<Option<Vec<u32>>>(self.counts.spans)?;
        let string_limit = self.work.strings;
        #[cfg(test)]
        let string_limit = point_test_pass_limit(PointPass::Strings, string_limit);
        let mut meter = Meter { used: 0, limit: string_limit };
        for _ in 0..self.counts.spans { meter.pay(1)?; super::push(&mut strings, None)?; }
        partial.facts.strings = super::finish(strings)?;
        meter.pay(2)?; // string-array entry/finish controls
        for index in 0..partial.facts.spans.len() {
            meter.pay(1)?; // dispatch (plus S init above)
            let span = partial.facts.spans[index];
            if span.kind == super::Kind::String {
                meter.pay(2)?; // partial-string init/return
                let mut string = Vec::new();
                #[cfg(test)]
                point_allocation_boundary()?;
                string.try_reserve_exact(span.decoded).map_err(|_| Error::Native(NativeError::Allocation))?;
                if string.capacity() != span.decoded { return Err(Error::Capacity); }
                let mut position = span.start;
                let decoded = super::point_string(points, &mut position, &mut meter, Some(&mut string), self.limits.max_string_points)?;
                if decoded != span.decoded || position != span.end { return Err(Error::Capacity); }
                partial.facts.strings[index] = Some(string);
                #[cfg(test)]
                point_after_string()?;
            }
        }
        let classify_limit = self.work.classify;
        #[cfg(test)]
        let classify_limit = point_test_pass_limit(PointPass::Classify, classify_limit);
        let mut classify = Meter { used: 0, limit: classify_limit };
        lexical_classify(&mut partial.facts.spans, points, Some(&mut classify))?;
        let dedup_limit = self.work.deduplicate;
        #[cfg(test)]
        let dedup_limit = point_test_pass_limit(PointPass::Deduplicate, dedup_limit);
        let mut dedup = Meter { used: 0, limit: dedup_limit };
        lexical_deduplicate(&partial.facts.spans, &partial.facts.strings,
            Some((&mut dedup, self.counts.largest_string)))?;
        Ok(PointFacts { strings: std::mem::take(&mut partial.facts.strings), spans: std::mem::take(&mut partial.facts.spans) })
    }
}

#[cfg(test)]
thread_local! {
    static POINT_SCANS: Cell<usize> = const { Cell::new(0) };
    static POINT_FACTORIES: Cell<usize> = const { Cell::new(0) };
    static POINT_REFUSAL: Cell<u8> = const { Cell::new(0) };
    static POINT_PASS_LIMIT: Cell<Option<(PointPass, u128)>> = const { Cell::new(None) };
}
#[cfg(test)]
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum PointPass { Strings, Classify, Deduplicate }
#[cfg(test)]
pub(crate) struct PointPassLimit(Option<(PointPass, u128)>, std::marker::PhantomData<std::rc::Rc<()>>);
#[cfg(test)]
impl PointPassLimit {
    // Only lowers an existing local paid meter; NEVER changes quote prices,
    // root debits, pending identity, resources or production ceilings.
    pub(crate) fn arm(pass: PointPass, limit: u128) -> Self {
        Self(POINT_PASS_LIMIT.with(|f| f.replace(Some((pass, limit)))), std::marker::PhantomData)
    }
}
#[cfg(test)]
impl Drop for PointPassLimit {
    fn drop(&mut self) { POINT_PASS_LIMIT.with(|f| f.set(self.0)); }
}
#[cfg(test)]
fn point_test_pass_limit(pass: PointPass, paid: u128) -> u128 {
    POINT_PASS_LIMIT.with(|f| match f.get() {
        Some((selected, limit)) if selected == pass => paid.min(limit), _ => paid,
    })
}
#[cfg(test)]
pub(crate) struct PointRefusal(u8, std::marker::PhantomData<std::rc::Rc<()>>);
#[cfg(test)]
impl PointRefusal {
    // 1 injected allocation, 2 partial string Err, 3 partial panic, 4 factory panic,
    // 5 partial replay Err, 6 partial replay panic, 7 factory refusal.
    // Thread-scoped, not allocator proof.
    pub(crate) fn arm(mode: u8) -> Self { Self(POINT_REFUSAL.with(|f| f.replace(mode)), std::marker::PhantomData) }
}
#[cfg(test)]
impl Drop for PointRefusal { fn drop(&mut self) { POINT_REFUSAL.with(|f| f.set(self.0)); } }
#[cfg(test)]
pub(crate) fn point_test_counts() -> (usize, usize) { (POINT_SCANS.with(Cell::get), POINT_FACTORIES.with(Cell::get)) }
#[cfg(test)]
pub(crate) fn point_test_retirement() -> Option<(usize, usize)> { LEXICAL_RETIREMENTS.with(|v| v.borrow().last().copied()) }
#[cfg(test)]
fn point_factory_entry() -> Result<(), Error> {
    POINT_FACTORIES.with(|n| n.set(n.get() + 1));
    if POINT_REFUSAL.with(Cell::get) == 4 { panic!("point factory injected panic"); }
    if POINT_REFUSAL.with(Cell::get) == 7 { return Err(Error::Factory); }
    Ok(())
}
#[cfg(test)]
fn point_allocation_boundary() -> Result<(), Error> {
    if POINT_REFUSAL.with(Cell::get) == 1 { return Err(Error::Native(NativeError::Allocation)); }
    Ok(())
}
#[cfg(test)]
fn point_after_string() -> Result<(), Error> {
    match POINT_REFUSAL.with(Cell::get) {
        2 => Err(Error::Native(NativeError::Resource)), 3 => panic!("point partial injected panic"), _ => Ok(())
    }
}
#[cfg(test)]
pub(super) fn point_replay_emitted() -> Result<(), Error> {
    match POINT_REFUSAL.with(Cell::get) {
        5 => Err(Error::Native(NativeError::Resource)), 6 => panic!("point replay injected panic"), _ => Ok(())
    }
}

#[cfg(test)]
thread_local! {
    // Observes actual fact retirement while ACTUAL guards remain live. No Rc
    // stand-in, injectable production callback or extra allocation factory slot.
    static LEXICAL_RETIREMENTS: std::cell::RefCell<Vec<(usize, usize)>> = const {
        std::cell::RefCell::new(Vec::new())
    };
}
#[cfg(test)]
fn lexical_retired(budget: &Budget) {
    LEXICAL_RETIREMENTS.with(|events| events.borrow_mut().push((
        std::ptr::from_ref(budget) as usize, budget.used_bytes(),
    )));
}

#[cfg(test)]
#[path = "json_lexical_input_tests.rs"]
mod lexical_tests;
