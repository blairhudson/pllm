//! Disposable candidate witness. Observer scans and classification accounting
//! below are test-only, not a complete work tariff or paid production baseline.
use super::*;

thread_local! {
    static PAIRED: Cell<Option<usize>> = const { Cell::new(None) };
}

struct Scope;
impl Scope {
    fn enter(count: usize) -> Self {
        PAIRED.with(|state| {
            assert!(state.get().is_none(), "nested paired numeric witness");
            state.set(Some(count));
        });
        Self
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        PAIRED.with(|state| state.set(None));
    }
}

pub(super) fn quote_numeric(counts: SourceCounts, limits: Limits) -> Result<u128, Error> {
    match PAIRED.with(Cell::get) {
        Some(count) => super::super::bounded_integer_numeric_work(counts, count, limits),
        None => numeric_work(counts, limits),
    }
}

pub(super) fn debit(raw: &[u8]) -> Result<u128, Error> {
    // Never spend a quote-time count as replay authority. Reclassify the exact
    // immutable replay span immediately before the real Builder meter/factory.
    if PAIRED.with(|state| state.get().is_some())
        && super::super::bounded_integer_spelling_for_test(raw)
    {
        wide_add(super::super::wide_mul(raw.len() as u128, 6)?, 4)
    } else {
        super::super::number_work(raw.len(), 1)
    }
}

pub(super) fn construct(
    original: OwnedCharged<Vec<u8>>,
    working: OwnedExternalCharge,
    limits: Limits,
) -> Result<OwnedCharged<ImportedValue>, Error> {
    // Same owners move directly into real ValueQuote; no caller-supplied count,
    // replacement source, census baseline, or source mutation seam is accepted.
    let (_, observation) = observe_fresh_small_maps_for_test(&original, &working, limits)?;
    let _scope = Scope::enter(observation.bounded_integer_numbers);
    fresh_small_map_tests::construction_witness(original, working, limits)?.construct()
}

use pllm_garble::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

fn limits() -> Limits {
    Limits { max_source_bytes: 4096, max_nodes: 256, max_depth: 16,
        max_string_bytes: 256, max_number_bytes: 32, max_number_work: 100_000,
        max_work: 1_000_000, max_payload_bytes: MAX_ALLOCATION_BYTES }
}

fn owners(root: &OwnedBudget, raw: &[u8]) -> (OwnedCharged<Vec<u8>>, OwnedExternalCharge) {
    let original = root.charge_external(raw.len()).unwrap()
        .try_build(|_| Ok(raw.to_vec())).unwrap();
    let working = root.charge_external(bootstrap_bytes().unwrap()).unwrap();
    (original, working)
}

#[test]
fn paired_real_builder_exact_and_one_short_before_number_factory() {
    use super::super::{allocation_factories_for_test, Kind, NUMBER_CALLS};
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    // Includes overwritten numeric value, escaped duplicate key, numeric-looking
    // text, both 18-digit signs, 19 digits, negative zero, fraction and exponent.
    let raw = br#"{"a":7,"\u0061":[0,-12,999999999999999999,-999999999999999999,1000000000000000000,-0,0.0,1e0],"0":"-0"}"#;
    let caps = limits();
    let (original, working) = owners(&root, raw);
    let comparison = compare_fresh_small_map_quote_for_test(&original, &working, caps).unwrap();
    assert_eq!(comparison.bounded_integer_numbers, 5);
    let counts = comparison.counts;
    let spans = replay(&original, counts, caps).unwrap();
    let exact = comparison.fresh_capacity_then_bounded_integer_numeric.unwrap();
    let _scope = Scope::enter(comparison.bounded_integer_numbers);
    let builder = Builder { raw, spans: &spans,
        numeric: Cell::new(Meter { used: 0, limit: exact }) };
    let before_calls = NUMBER_CALLS.with(Cell::get);
    for (n, span) in spans.iter().enumerate().filter(|(_, span)| span.kind == Kind::Number) {
        let spelling = &raw[span.start..span.end];
        let amount = debit(spelling).unwrap();
        let short = Builder { raw, spans: &spans,
            numeric: Cell::new(Meter { used: 0, limit: amount - 1 }) };
        let before = allocation_factories_for_test();
        let calls = NUMBER_CALLS.with(Cell::get);
        assert_eq!(short.number(n), Err(Error::WorkLimit));
        assert_eq!(short.numeric.get().used, 0);
        assert_eq!(allocation_factories_for_test(), before);
        assert_eq!(NUMBER_CALLS.with(Cell::get), calls);
        let expected = serde_json::from_slice::<serde_json::Number>(spelling).unwrap();
        let actual = builder.number(n).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual.is_f64(), expected.is_f64());
        if actual.is_f64() {
            assert_eq!(actual.as_f64().unwrap().to_bits(), expected.as_f64().unwrap().to_bits());
        }
    }
    assert_eq!(builder.numeric.get().used, exact);
    assert_eq!(NUMBER_CALLS.with(Cell::get) - before_calls, counts.numbers);
    let short = Builder { raw, spans: &spans,
        numeric: Cell::new(Meter { used: 0, limit: exact - 1 }) };
    let numbers: Vec<_> = spans.iter().enumerate()
        .filter(|(_, span)| span.kind == Kind::Number).map(|(n, _)| n).collect();
    for &n in &numbers[..numbers.len() - 1] {
        short.number(n).unwrap();
    }
    let before = allocation_factories_for_test();
    let calls = NUMBER_CALLS.with(Cell::get);
    assert_eq!(short.number(*numbers.last().unwrap()), Err(Error::WorkLimit));
    assert_eq!(allocation_factories_for_test(), before);
    assert_eq!(NUMBER_CALLS.with(Cell::get), calls);
    drop(_scope);

    for (budget, expected) in [(exact - 1, Some(Error::NumberWorkLimit)), (exact, None)] {
        let (original, working) = owners(&root, raw);
        let before = allocation_factories_for_test();
        let result = construct_paired_candidates_for_test(original, working,
            Limits { max_number_work: budget, ..caps });
        if let Some(error) = expected {
            assert!(matches!(result, Err(actual) if actual == error));
            assert_eq!(allocation_factories_for_test(), before);
        } else {
            let out = result.unwrap();
            assert_eq!(out.payload().resources().work.numeric, exact);
            assert_eq!(out.payload().raw(), raw);
            assert_eq!(out.payload().value(), &serde_json::from_slice::<Value>(raw).unwrap());
        }
        assert!(PAIRED.with(Cell::get).is_none());
    }
    // Ordinary quote remains full price after candidate scope retires.
    let (original, working) = owners(&root, raw);
    assert!(matches!(quote(original, working, Limits { max_number_work: exact, ..caps }),
        Err(Error::NumberWorkLimit)));
}

#[test]
fn replay_discount_ignores_even_an_excess_quote_count() {
    let _scope = Scope::enter(usize::MAX);
    for raw in [b"-0".as_slice(), b"1.0", b"1e0", b"1000000000000000000"] {
        assert_eq!(debit(raw), super::super::number_work(raw.len(), 1));
    }
    assert_eq!(debit(b"-999999999999999999"), Ok(6 * 19 + 4));
}

#[test]
fn paired_quote_gate_order_exact_payload_numeric_and_total_work() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let raw = br#"{"i":[0,-12],"f":1e0}"#;
    let caps = limits();
    let (original, working) = owners(&root, raw);
    let comparison = compare_fresh_small_map_quote_for_test(&original, &working, caps).unwrap();
    let numeric = 6 * 7 + 4 * 3 + 2098;
    assert_eq!(comparison.fresh_capacity_then_bounded_integer_numeric, Ok(numeric));
    drop((original, working));
    let (original, working) = owners(&root, raw);
    let out = construct_paired_candidates_for_test(original, working, caps).unwrap();
    let resources = out.payload().resources();
    assert_eq!(resources.required_working_payload, comparison.fresh_payload);
    assert_eq!(resources.work.numeric, numeric);
    drop(out);
    for (payload, number_work, total_work, expected) in [
        (comparison.fresh_payload - 1, numeric - 1, caps.max_work, Error::Capacity),
        (comparison.fresh_payload, numeric - 1, caps.max_work, Error::NumberWorkLimit),
        (comparison.fresh_payload, numeric, resources.work.total - 1, Error::WorkLimit),
    ] {
        let (original, working) = owners(&root, raw);
        let before = super::super::allocation_factories_for_test();
        let result = construct_paired_candidates_for_test(original, working, Limits {
            max_payload_bytes: payload, max_number_work: number_work,
            max_work: total_work, ..caps
        });
        assert!(matches!(result, Err(error) if error == expected));
        assert_eq!(super::super::allocation_factories_for_test(), before);
        assert!(PAIRED.with(Cell::get).is_none());
    }
    let (original, working) = owners(&root, raw);
    let out = construct_paired_candidates_for_test(original, working, Limits {
        max_payload_bytes: comparison.fresh_payload, max_number_work: numeric,
        max_work: resources.work.total, ..caps
    }).unwrap();
    assert_eq!(out.payload().resources().work, resources.work);
    assert_eq!(out.payload().raw(), raw);
    drop(out);
    assert_eq!(root.budget().used_bytes(), OwnedBudget::resources().unwrap().initial_reserved_bytes);
}

#[test]
fn paired_scanner_refusals_and_invalid_number_still_use_real_paths() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    for (raw, caps, expected) in [
        (b"[01]".as_slice(), limits(), Error::Syntax),
        (b"[1E+]".as_slice(), limits(), Error::Syntax),
        (b"-999999999999999999".as_slice(), Limits { max_number_bytes: 18, ..limits() }, Error::NumberLimit),
        (b"[0,1e9999]".as_slice(), limits(), Error::InvalidNumber),
    ] {
        let (original, working) = owners(&root, raw);
        assert!(matches!(construct_paired_candidates_for_test(original, working, caps),
            Err(error) if error == expected));
        assert!(PAIRED.with(Cell::get).is_none());
        assert_eq!(root.budget().used_bytes(), OwnedBudget::resources().unwrap().initial_reserved_bytes);
    }
}

// Explicit locally metered call. Independent of the disposable TLS witness
// above, including its observer-only quotation and Builder spelling reread.
fn local_owners(root: &OwnedBudget, raw: &[u8]) -> (OwnedCharged<Vec<u8>>, OwnedExternalCharge) {
    let original = root.charge_external(raw.len()).unwrap()
        .try_build(|_| Ok(raw.to_vec())).unwrap();
    let working = root.charge_external(local_bootstrap_bytes().unwrap()).unwrap();
    (original, working)
}

#[test]
fn local_continuous_meter_prior_debit_exact_and_one_short_before_growth() {
    use super::super::allocation_factories_for_test;
    let raw = br#"{"a":7,"\u0061":[0,-12,-0,1e0],"empty":{}}"#;
    let caps = limits();
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let (original, working) = local_owners(&root, raw);
    let baseline = construct_locally_metered_candidates_for_test(original, working, caps).unwrap();
    let counts = baseline.payload().counts();
    let work = baseline.payload().resources().work;
    // scan_work is scanner-body debit only: not UTF8, fixed scanner setup,
    // post-scan control, or the controlled pre-entry debit below.
    assert_eq!(work.quotation,
        2 * super::super::DEPTH as u128 + raw.len() as u128
            + counts.scan_work + LOCAL_QUOTE_CONTROL);
    drop(baseline);

    // Synthetic prior work, NOT an acquisition tariff. Same selected helper,
    // slot lifetimes, and child meters as the zero-entry candidate.
    const PRIOR: u128 = 37;
    for exact in [false, true] {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let initial = root.budget().used_bytes();
        let (original, working) = local_owners(&root, raw);
        let peak = root.budget().admitted_peak_bytes();
        let before = allocation_factories_for_test();
        let total = work.total + PRIOR;
        let limits = Limits { max_work: total - u128::from(!exact), ..caps };
        let mut meter = Meter { used: 0, limit: limits.max_work };
        meter.pay(PRIOR).unwrap();
        let result = construct_local_with_meter(original, working, limits, &mut meter);
        if exact {
            let out = result.unwrap();
            let actual = out.payload().resources().work;
            assert_eq!(out.payload().counts(), counts); // replay excludes PRIOR too
            assert_eq!(actual, Work {
                quotation: work.quotation + PRIOR, total, ..work
            });
            assert_eq!(meter.used, total);
            assert_eq!(out.payload().raw(), raw);
            assert_eq!(out.payload().value(), &serde_json::from_slice::<Value>(raw).unwrap());
            drop(out);
        } else {
            assert!(matches!(result, Err(Error::WorkLimit)));
            // Atomic aggregate debit failed on the SAME meter, with no partial
            // future-slice admission, payload growth, replay or Number factory.
            assert_eq!(meter.used, work.quotation + PRIOR);
            assert_eq!(allocation_factories_for_test(), before);
            assert_eq!(root.budget().admitted_peak_bytes(), peak);
        }
        assert_eq!(root.budget().used_bytes(), initial);
    }
}

#[test]
fn local_observations_refuse_one_short_before_width_update_or_spelling_read() {
    use super::super::{ScanObservation, LOCAL_NUMBER_BOUNDED};
    for (width, saved) in [(0, 0), (11, 11), (12, 0)] {
        let mut facts = ScanObservation::local();
        let mut meter = Meter { used: 0, limit: 1 };
        assert_eq!(facts.object(&mut meter, width), Err(Error::WorkLimit));
        assert_eq!(meter.used, 0);
        assert_eq!(facts.saved_tree_nodes, 0);
        meter.limit = 2;
        facts.object(&mut meter, width).unwrap();
        assert_eq!(facts.saved_tree_nodes, saved);
        assert_eq!(meter.used, 2);
    }
    let mut facts = ScanObservation::local();
    let mut meter = Meter { used: 0, limit: 13 };
    assert_eq!(facts.number(&mut meter, 3, || panic!("unpaid spelling read")), Err(Error::WorkLimit));
    assert_eq!(facts.bounded_integer_numbers, 0);
    assert_eq!(meter.used, 0);
    meter.limit = 14;
    assert_eq!(facts.number(&mut meter, 3, || true), Ok(LOCAL_NUMBER_BOUNDED));
    assert_eq!(facts.bounded_integer_numbers, 1);
    assert_eq!(meter.used, 14);
}

#[test]
fn local_manifest_payload_copy_debit_is_continuous() {
    use crate::original_source::acquire_raw;
    use super::super::{allocation_factories_for_test, wide_mul, DEPTH};

    fn pay_then_acquire(
        meter: &mut Meter,
        len: usize,
        acquire: impl FnOnce() -> Result<OwnedCharged<Vec<u8>>, NativeError>,
    ) -> Result<OwnedCharged<Vec<u8>>, Error> {
        // Logical payload read + write only. Allocator, control, and retirement
        // remain unpriced here; this is not a complete acquisition tariff.
        meter.pay(wide_mul(2, len as u128)?)?;
        acquire().map_err(Error::Native)
    }

    // Synthetic Manifest-like JSON, not a validated or funded Manifest entry.
    let raw = br#"{"version":1,"tensors":[{"name":"weight","shape":[4,8],"offset":0}]}"#;
    let copy_work = 2 * raw.len() as u128;
    let caps = limits();
    let bootstrap = local_bootstrap_bytes().unwrap();
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let initial = root.budget().used_bytes();
    let peak = root.budget().admitted_peak_bytes();
    let mut meter = Meter { used: 0, limit: copy_work - 1 };
    assert!(matches!(
        pay_then_acquire(&mut meter, raw.len(), || panic!("unpaid acquisition")),
        Err(Error::WorkLimit)
    ));
    assert_eq!(meter.used, 0);
    assert_eq!(root.budget().used_bytes(), initial);
    assert_eq!(root.budget().admitted_peak_bytes(), peak);

    for max_work in [copy_work, caps.max_work] {
        let working = root.charge_external(bootstrap).unwrap();
        let before = allocation_factories_for_test();
        let mut meter = Meter { used: 0, limit: max_work };
        let original = pay_then_acquire(&mut meter, raw.len(), || acquire_raw(&root, raw)).unwrap();
        let ptr = original.payload().as_ptr();
        let charged = original.charged_bytes();
        assert_eq!(original.payload().as_slice(), raw);
        assert_ne!(ptr, raw.as_ptr());
        assert!(std::ptr::eq(original.budget(), root.budget()));
        assert_eq!(meter.used, copy_work);
        assert_eq!(allocation_factories_for_test(), before);

        let result = construct_local_with_meter(
            original, working, Limits { max_work, ..caps }, &mut meter,
        );
        assert_eq!(meter.limit, max_work);
        if max_work == copy_work {
            // Exact funds only the copy: scanner setup cannot spend on this meter.
            assert!(matches!(result, Err(Error::WorkLimit)));
            assert_eq!(meter.used, copy_work);
            assert_eq!(allocation_factories_for_test(), before);
        } else {
            let out = result.unwrap();
            let imported = out.payload();
            let work = imported.resources().work;
            assert_eq!(work.quotation, copy_work + 2 * DEPTH as u128 + raw.len() as u128
                + imported.counts().scan_work + LOCAL_QUOTE_CONTROL);
            assert_eq!(meter.used, work.total);
            assert_eq!(imported.raw(), raw);
            assert_eq!(imported.raw().as_ptr(), ptr);
            assert_eq!(imported.raw_owner().charged_bytes(), charged);
            assert!(std::ptr::eq(imported.budget(), root.budget()));
            assert!(std::ptr::eq(out.budget(), root.budget()));
        }
        assert_eq!(root.budget().used_bytes(), initial);
    }

    // Admit the resident raw owner, but refuse its transient copy window.
    let raw_charge = size_of::<OwnedCharged<Vec<u8>>>() + raw.len();
    let working_charge = size_of::<OwnedExternalCharge>() + bootstrap;
    let resident = initial + working_charge + raw_charge;
    let tight = OwnedBudget::new(resident + raw.len() - 1).unwrap();
    let working = tight.charge_external(bootstrap).unwrap();
    let floor = tight.budget().used_bytes();
    let mut meter = Meter { used: 0, limit: copy_work };
    assert!(matches!(
        pay_then_acquire(&mut meter, raw.len(), || acquire_raw(&tight, raw)),
        Err(Error::Native(NativeError::Resource))
    ));
    assert_eq!(meter.used, copy_work);
    assert_eq!(tight.budget().admitted_peak_bytes(), resident);
    assert_eq!(tight.budget().used_bytes(), floor);
    drop(working);
    assert_eq!(tight.budget().used_bytes(), initial);
}

#[test]
fn local_exact_scan_and_replay_tags_before_numeric_factory() {
    use super::super::{allocation_factories_for_test, replay_policy, scan_original_policy,
        Kind, ScanObservation, DEPTH, LOCAL_NUMBER_BOUNDED, LOCAL_NUMBER_FALLBACK, NUMBER_CALLS};
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let raw = br#"{"x":{},"n":[-12,-0,0,999999999999999999,-999999999999999999,1000000000000000000,0.0,1e0]}"#;
    let classes = [true, false, true, true, true, false, false, false];
    let caps = limits();
    let (original, working) = local_owners(&root, raw);
    let boot = local_bootstrap_bytes().unwrap();
    let (legacy, _) = scan_original(&original, caps, boot, &working).unwrap();
    let mut quoted = ScanObservation::local();
    let (counts, scan) = scan_original_policy::<DEPTH, false>(
        &original, caps, boot, &working, Some(&mut quoted),
    ).unwrap();
    assert_eq!(counts.scan_work - legacy.scan_work,
        2 * legacy.objects as u128 + 8 * legacy.numbers as u128 + 2 * legacy.number_bytes as u128);
    assert_eq!(quoted.saved_tree_nodes, 2);
    assert_eq!(quoted.bounded_integer_numbers, 4);
    let mut limited = ScanObservation::local();
    assert!(matches!(scan_original_policy::<DEPTH, false>(
        &original, Limits { max_number_bytes: 2, ..caps }, boot, &working, Some(&mut limited),
    ), Err(Error::NumberLimit)));
    assert_eq!(limited.bounded_integer_numbers, 0); // first spelling is -12

    for max_work in [scan.used - 1, scan.used] {
        let mut facts = ScanObservation::local();
        let result = scan_original_policy::<DEPTH, false>(
            &original, Limits { max_work, ..caps }, boot, &working, Some(&mut facts),
        );
        if max_work == scan.used {
            let (actual, meter) = result.unwrap();
            assert_eq!(actual, counts);
            assert_eq!(meter.used, scan.used);
            assert_eq!(facts, quoted);
        } else {
            assert!(matches!(result, Err(Error::WorkLimit)));
        }
    }
    let mut actual = SourceCounts::default();
    let mut facts = ScanObservation::local();
    let short = SourceCounts { scan_work: counts.scan_work - 1, ..counts };
    assert!(matches!(replay_policy::<DEPTH, false>(&original, short, caps,
        Some((&mut facts, &mut actual))), Err(Error::WorkLimit)));
    assert_eq!(actual, SourceCounts::default());
    let mut facts = ScanObservation::local();
    let spans = replay_policy::<DEPTH, false>(&original, counts, caps,
        Some((&mut facts, &mut actual))).unwrap();
    assert_eq!(actual, counts);
    assert_eq!(facts, quoted);
    let aggregate = super::super::bounded_integer_numeric_work(counts, 4, caps).unwrap();
    let exact = Builder { raw, spans: &spans, numeric: Cell::new(Meter { used: 0, limit: aggregate }) };
    let numbers: Vec<_> = spans.iter().enumerate().filter(|(_, span)| span.kind == Kind::Number).collect();
    assert_eq!(numbers.len(), classes.len());
    for ((n, span), bounded) in numbers.into_iter().zip(classes) {
        assert_eq!(span.decoded, if bounded { LOCAL_NUMBER_BOUNDED } else { LOCAL_NUMBER_FALLBACK });
        let spelling = &raw[span.start..span.end];
        let debit = spelling.len() as u128 * 6 + 4 + if bounded { 0 } else { 2098 };
        let short = Builder { raw, spans: &spans, numeric: Cell::new(Meter { used: 0, limit: debit - 1 }) };
        let before = allocation_factories_for_test();
        let calls = NUMBER_CALLS.with(Cell::get);
        assert_eq!(short.number(n), Err(Error::WorkLimit));
        assert_eq!(short.numeric.get().used, 0);
        assert_eq!(allocation_factories_for_test(), before);
        assert_eq!(NUMBER_CALLS.with(Cell::get), calls);
        let expected = serde_json::from_slice::<serde_json::Number>(spelling).unwrap();
        let actual = exact.number(n).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual.is_f64(), expected.is_f64());
        if expected.is_f64() {
            assert_eq!(actual.as_f64().unwrap().to_bits(), expected.as_f64().unwrap().to_bits());
        }
    }
    assert_eq!(exact.numeric.get().used, aggregate);
}

#[test]
fn local_quote_matches_legacy_value_and_census_with_duplicate_cleanup() {
    use super::super::allocation_factories_for_test;
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let object = |width| (0..width).map(|i| format!("\"k{i}\":null")).collect::<Vec<_>>().join(",");
    let json = format!(r#"{{"dup":{{{}}},"\u0064up":{{{}}},"empty":{{}},"nums":[0,-0,1.0,2E2]}}"#,
        object(11), object(12));
    let raw = json.as_bytes();
    let caps = limits();
    let (original, working) = owners(&root, raw);
    let legacy = quote(original, working, caps).unwrap().construct().unwrap();
    let legacy_census = fresh_small_map_tests::take_retained_census().unwrap();
    let initial = OwnedBudget::resources().unwrap().initial_reserved_bytes;
    let (original, working) = local_owners(&root, raw);
    let witness = Scope::enter(usize::MAX); // would fail the witness numeric quote
    let local = construct_locally_metered_candidates_for_test(original, working, caps).unwrap();
    drop(witness);
    let old_counts = legacy.payload().counts();
    let counts = local.payload().counts();
    let local_census = fresh_small_map_tests::take_retained_census().unwrap();
    assert_eq!(local.payload().raw(), raw);
    assert_eq!(local.payload().value(), legacy.payload().value());
    assert_eq!(local.payload().value()["dup"].as_object().unwrap().len(), 12);
    assert_eq!(local_census, legacy_census);
    assert_eq!(SourceCounts { scan_work: old_counts.scan_work, ..counts }, old_counts);
    let quoted = local.payload().resources();
    let old = legacy.payload().resources();
    let scan_extra = 2 * counts.objects as u128 + 8 * counts.numbers as u128 + 2 * counts.number_bytes as u128;
    assert_eq!(quoted.work.quotation - old.work.quotation, scan_extra + 8);
    assert_eq!(quoted.work.construction - old.work.construction, scan_extra + 24 + 4 * counts.numbers as u128);
    assert_eq!(old.work.numeric - quoted.work.numeric, 2098);
    assert_eq!(quoted.work.census, old.work.census);
    // Root width 4, overwritten width 11, retained width 12, and empty width 0.
    let expected = fresh_small_map_payload_for_test(old.required_working_payload + local_bootstrap_extra().unwrap(), 15).unwrap();
    assert_eq!(quoted.required_working_payload, expected);
    drop((legacy, local));
    assert_eq!(root.budget().used_bytes(), initial);

    let (original, working) = owners(&root, raw);
    assert!(matches!(construct_locally_metered_candidates_for_test(original, working, caps), Err(Error::Bootstrap)));
    for (budget, payload, numeric, expected) in [
        (caps.max_work, quoted.required_working_payload - 1, quoted.work.numeric - 1, Error::Capacity),
        (caps.max_work, quoted.required_working_payload, quoted.work.numeric - 1, Error::NumberWorkLimit),
        (quoted.work.total - 1, quoted.required_working_payload, quoted.work.numeric, Error::WorkLimit),
    ] {
        let (original, working) = local_owners(&root, raw);
        let before = allocation_factories_for_test();
        assert!(matches!(construct_locally_metered_candidates_for_test(original, working, Limits {
            max_work: budget, max_payload_bytes: payload, max_number_work: numeric, ..caps
        }), Err(error) if error == expected));
        assert_eq!(allocation_factories_for_test(), before);
        assert_eq!(root.budget().used_bytes(), initial);
    }
    let (original, working) = local_owners(&root, raw);
    let out = construct_locally_metered_candidates_for_test(original, working, Limits {
        max_work: quoted.work.total, max_payload_bytes: quoted.required_working_payload,
        max_number_work: quoted.work.numeric, ..caps
    }).unwrap();
    assert_eq!(out.payload().resources().work, quoted.work);
    drop(out);
    let _ = fresh_small_map_tests::take_retained_census();
    let (original, working) = local_owners(&root, br#"{"ok":["owned",1],"bad":["partial",1e9999]}"#);
    assert!(matches!(construct_locally_metered_candidates_for_test(original, working, caps), Err(Error::InvalidNumber)));
    assert_eq!(fresh_small_map_tests::take_retained_census(), None);
    assert_eq!(root.budget().used_bytes(), initial);
}
