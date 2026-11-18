//! Dormant Core-only experiment. No source, admission, work-cap or compiler claim.
use super::*;

// Private cfg(test) route: no conversion from an existing scan, no mutable
// Pending exposure, and no callback/iterator/slice at the word boundary.
struct ResidentWordScan {
    pending: Option<Pending>,
    ready: bool,
}

impl ResidentWordScan {
    fn new(rows: usize, columns: usize, payload_limit: usize) -> Result<Self, Error> {
        let scan = MatrixScan::new(rows, columns, payload_limit)?;
        Ok(Self { pending: scan.0, ready: true })
    }

    fn append_word(&mut self, offset: usize, value: i64) -> Result<(), Error> {
        if !self.ready {
            drop(self.pending.take());
            return Err(Error::Retired);
        }
        let pending = match &mut self.pending {
            Some(pending) => pending,
            None => return Err(Error::Retired),
        };
        // Constructor bounds the product and keeps width positive. Unlike an
        // iterator append, exactly one word is present: no len/end computation.
        // Shape wins over bad magnitude, including after a complete matrix.
        if offset != pending.offset || offset >= pending.rows * pending.width {
            drop(self.pending.take());
            return Err(Error::Shape);
        }
        // Fail closed BEFORE any numeric operation. If a reachable operation
        // ever unwinds, catching that unwind cannot re-enable append or finish.
        // The resident owner stays poisoned until terminal take/drop or Drop;
        // this is not a promise to release backing at the instant of unwind.
        self.ready = false;
        let magnitude = value.unsigned_abs();
        if magnitude > MAGNITUDE {
            drop(self.pending.take());
            return Err(Error::Bounds);
        }
        let magnitude = u128::from(magnitude);
        matrix_scan_accumulate!(bounded, pending, magnitude);
        self.ready = true;
        Ok(())
    }

    fn cancel(&mut self) {
        self.ready = false;
        drop(self.pending.take());
    }

    fn finish(mut self) -> Result<MatrixCertificate, Error> {
        if !self.ready {
            drop(self.pending.take());
            return Err(Error::Retired);
        }
        MatrixScan(self.pending.take()).finish()
    }
}

// Endpoint convention is ExactRow's actual/formal plus returned/received cells,
// with work = e + 2*bytes*(e+1). Local resident/shape slots retain the ordinary
// scan's byte-plus-control convention. No success Pending/Option<Pending> move
// occurs, but the resident field itself is NOT credited as a removed live slot.
// Its lifetime/retirement reserve remains SCAN_RETIRE_WORK, once per live owner.
// The six bool slots cover ready read/branch and false/true operand/install;
// geometry has three four-usize groups: order, full product, terminal bound.
const RESIDENT_WORD_LOCAL_SLOTS: &[(usize, usize)] = &[
    (1, size_of::<&mut Option<Pending>>()),
    (1, size_of::<&mut Pending>()),
    (6, size_of::<bool>()),
    (12, size_of::<usize>()),
    (6, size_of::<bool>()),
];
// Ready/match/borrow, product/order/bound, OR, arm, commit, Ok: 10*4.
const RESIDENT_WORD_LOCAL_CONTROL: usize = 40;

fn resident_word_rows() -> [ExactRow; 2] {
    [exact_item3("resident-word", ResidentWordScan::append_word),
        exact_try::<()>("resident-word-caller-try")]
}

fn resident_word_subtotal() -> Result<u64, Error> {
    exact_rows_work(resident_word_rows())?
        .checked_add(scan_work_rate(scan_work_sum(
            RESIDENT_WORD_LOCAL_SLOTS, RESIDENT_WORD_LOCAL_CONTROL))?)
        .ok_or(Error::Bounds)
}

// PARTIAL INVENTORY ONLY. Existing bounded 902 value allowance is reserved once
// per attempted numeric word, including its magnitude guard, body increment,
// column branches/index checks and loop slots conservatively retained unchanged.
// Completed rows reserve SCAN_ROW_WORK once, never inside the 392 subtotal too.
// Do not subtract ordinary append slots to finance resident calls. A refused
// shape prefix has no numeric word body; a bad magnitude attempts one body.
//
// Release: success keeps the same resident Pending and backing. Error takes and
// drops the owner; poisoned retry/finish and cancel do likewise. Natural owner
// Drop releases any remaining Option<Pending>/Vec. Each live owner reserves
// SCAN_RETIRE_WORK once, including success finish's moved backing. No refunds,
// no second retirement on an already-empty owner; allocator internals unpriced.
//
// NOT PRICED/FUNDED: new wrapper endpoints/propagation/install and ordinary full
// constructor; replacement/refusal and acquire rows; caller encode/effect and
// compiler integration; terminal take/drop endpoints/error returns; finish
// wrapper endpoints/ready branch/take and ordinary finish/column traversal;
// cancellation endpoints and poisoned retry; quote calculation and unwinding.
// These remain additional rows, not zero, and cannot establish a fit claim.
// MatrixScan's payload_limit still checks its original constructor footprint;
// ResidentWordScan's larger inline layout/ready field needs separate caller
// storage coverage. No existing payload quote is reinterpreted as covering it.

// Same Core typed slots/control convention; only the removed checked arithmetic
// and its replacement are changed. Directly generated append has no forwarding
// endpoints, and its receiver layout matches MatrixScan. Fixed constructor,
// finisher, cancellation, quote calculation and all iterator terms are OUTSIDE
// this PARTIAL quote. Reserve retire once per live owner, including failure or
// cancellation, not once per failure plus once per owner. No funding is implied.
const BOUNDED_VALUE_SLOTS: &[(usize, usize)] = &[
    (2, size_of::<i64>()),
    (2, size_of::<u64>()),
    (32, size_of::<u128>()),
    (24, size_of::<usize>()),
    (8, size_of::<bool>()),
    (1, size_of::<Option<i64>>()),
    (2, size_of::<&Vec<u128>>()),
    (1, size_of::<&mut Vec<u128>>()),
    (1, size_of::<&u128>()),
    (1, size_of::<&mut u128>()),
    (4, size_of::<u64>()), // guard operands/result/binding pool
    (2, size_of::<bool>()),
];
// Remove 5 Option<u128>, 6 Result, 5 Flow, 5 residual, 5 Error and
// 12 + 4*8 checked controls; add five plain operations * four controls,
// plus eight guard controls. Row maxima/resets remain separate and unchanged.
const BOUNDED_VALUE_CONTROL: usize = SCAN_VALUE_CONTROL - 44 + 20 + 8;

fn bounded_work_rates() -> Result<MatrixScanWorkRates, Error> {
    let failing_exit = SCAN_TAKE_FAILURE_WORK?.max(SCAN_END_FAILURE_WORK?).max(4);
    Ok(MatrixScanWorkRates {
        append_entry: scan_work_rate(SCAN_ENTRY_WORK)?,
        value: scan_work_rate(scan_work_sum(BOUNDED_VALUE_SLOTS, BOUNDED_VALUE_CONTROL))?,
        completed_row: scan_work_rate(SCAN_ROW_WORK)?,
        terminal_error: scan_work_rate(Ok(SCAN_ERROR_WORK?
            .checked_add(failing_exit).ok_or(Error::Bounds)?))?,
        retire: scan_work_rate(SCAN_RETIRE_WORK)?,
    })
}

// Handwritten matrix oracle: independent row/column traversals and direct
// integer sums, never scan helpers, certificates or imported claimed bounds.
fn stats(rows: usize, columns: usize, values: &[i64]) -> [u128; 4] {
    assert_eq!(values.len(), rows * columns);
    let abs: Vec<u128> = values.iter().map(|&n| {
        let signed = i128::from(n);
        if signed < 0 { (-signed) as u128 } else { signed as u128 }
    }).collect();
    let row_l1 = abs.chunks(columns).map(|r| r.iter().sum()).max().unwrap();
    let column_l1 = (0..columns).map(|c|
        (0..rows).map(|r| abs[r * columns + c]).sum()).max().unwrap();
    let frobenius = abs.iter().map(|n| n * n).sum();
    let row_energy = abs.chunks(columns)
        .map(|r| r.iter().map(|n| n * n).sum()).max().unwrap();
    [row_l1, column_l1, frobenius, row_energy]
}

fn observed(c: MatrixCertificate) -> [u128; 4] {
    [c.maximum_row_l1(), c.maximum_column_l1(), c.frobenius_squared(),
        c.maximum_row_squared_energy()]
}

#[test]
fn bounded_stats_oracle_and_differential() {
    let m = MAGNITUDE as i64;
    let literal = [-m, 1, m, -m];
    let m2 = (MAGNITUDE as u128) * (MAGNITUDE as u128);
    assert_eq!(stats(2, 2, &literal),
        [2 * MAGNITUDE as u128, 2 * MAGNITUDE as u128, 3 * m2 + 1, 2 * m2]);
    for (rows, columns, values) in [
        (2, 2, literal.to_vec()), (2, 3, vec![0; 6]),
        (1, 7, vec![-m, 0, 1, -1, m, 7, -9]),
        (7, 1, vec![-m, 0, 1, -1, m, 7, -9]),
        (3, 4, vec![m, -m, 0, 1, -3, 7, 0, 9, -1, 0, m, -m]),
        (1, 1, vec![m]), (1, 1, vec![-m]), (1, 1, vec![0]),
        (1, MAX_COLUMNS, vec![m; MAX_COLUMNS]),
        (MAX_ROWS, 1, vec![-m; MAX_ROWS]),
    ] {
        // Include whole, every single word, and splits inside/across rows.
        for chunk in [values.len(), 1, 2, 3, 5] {
            let mut ordinary = MatrixScan::new(rows, columns, usize::MAX).unwrap();
            let mut bounded = BoundedMatrixScan::new(rows, columns, usize::MAX).unwrap();
            let mut resident = ResidentWordScan::new(rows, columns, usize::MAX).unwrap();
            let pending_address = resident.pending.as_ref().unwrap() as *const Pending;
            let backing = resident.pending.as_ref().unwrap().columns.as_ptr();
            for (i, part) in values.chunks(chunk).enumerate() {
                let offset = i * chunk;
                ordinary.append_iter(offset, part.iter().copied()).unwrap();
                bounded.append_iter(offset, part.iter().copied()).unwrap();
                for (j, &value) in part.iter().enumerate() {
                    resident.append_word(offset + j, value).unwrap();
                    let pending = resident.pending.as_ref().unwrap();
                    assert_eq!(pending.offset, offset + j + 1);
                    assert_eq!(pending as *const Pending, pending_address);
                    assert_eq!(pending.columns.as_ptr(), backing);
                    assert!(resident.ready);
                }
            }
            let actual = bounded.finish().unwrap();
            assert_eq!((actual.rows(), actual.columns()), (rows, columns));
            assert_eq!(actual, ordinary.finish().unwrap());
            assert_eq!(actual, resident.finish().unwrap());
            assert_eq!(observed(actual), stats(rows, columns, &values));
        }
    }
}

// Deliberately dishonest safe iterator; no fabricated scan state. len() reports
// one fixed claim, while next() exposes the actual stream.
struct Claimed<'a> {
    actual: std::slice::Iter<'a, i64>,
    advertised: usize,
}
impl Iterator for Claimed<'_> {
    type Item = i64;
    fn next(&mut self) -> Option<i64> { self.actual.next().copied() }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.advertised, Some(self.advertised))
    }
}
impl ExactSizeIterator for Claimed<'_> {
    fn len(&self) -> usize { self.advertised }
}

fn claimed(actual: &[i64], advertised: usize) -> Claimed<'_> {
    Claimed { actual: actual.iter(), advertised }
}

fn retired(mut scan: BoundedMatrixScan) {
    assert!(scan.0.is_none());
    assert_eq!(scan.append_iter(0, [0].into_iter()), Err(Error::Retired));
    assert_eq!(scan.finish(), Err(Error::Retired));
}

fn resident_retired(mut scan: ResidentWordScan) {
    assert!(scan.pending.is_none());
    assert_eq!(scan.append_word(0, 0), Err(Error::Retired));
    assert_eq!(scan.finish(), Err(Error::Retired));
}

fn segment_retired(mut scan: BoundedMatrixScan) {
    assert!(scan.0.is_none());
    let retry: Result<i64, SegmentError<()>> = scan.with_segment(0, 1, |_| {
        panic!("retired segment must not invoke callback")
    });
    assert_eq!(retry, Err(SegmentError::Scan(Error::Retired)));
    retired(scan);
}

#[test]
fn segment_split_parity_independent_oracle_and_full_cutoffs() {
    let m = MAGNITUDE as i64;
    let values = [m, -m, 0, 1, -3, 7, 0, 9, -1, 0, m, -m];
    let mut scan = BoundedMatrixScan::new(3, 4, usize::MAX).unwrap();
    let mut bounded = BoundedMatrixScan::new(3, 4, usize::MAX).unwrap();
    let mut ordinary = MatrixScan::new(3, 4, usize::MAX).unwrap();
    // Split both inside a row and across row boundaries; successful segments
    // return the effect's actual scalar, not a synthetic scan acknowledgement.
    for (local, words, result) in [(0, 3, -17), (3, 6, 29), (9, 3, 41)] {
        let part = &values[local..local + words];
        let effect: Result<i64, SegmentError<Error>> = scan.with_segment(local, words, |w| {
            for &value in part { w.push(value)?; }
            Ok(result)
        });
        assert_eq!(effect, Ok(result));
        assert_eq!(scan.0.as_ref().unwrap().offset, local + words);
        bounded.append_iter(local, part.iter().copied()).unwrap();
        ordinary.append_iter(local, part.iter().copied()).unwrap();
    }
    let actual = scan.finish().unwrap();
    assert_eq!(actual, bounded.finish().unwrap());
    assert_eq!(actual, ordinary.finish().unwrap());
    assert_eq!(observed(actual), stats(3, 4, &values));

    // Exercise full-constructor maximum row and column extents, both signs.
    for value in [m, -m] {
        for (rows, columns) in [(1, MAX_COLUMNS), (MAX_ROWS, 1)] {
            let mut scan = BoundedMatrixScan::new(rows, columns, usize::MAX).unwrap();
            let values = vec![value; rows * columns];
            let effect: Result<i64, SegmentError<Error>> =
                scan.with_segment(0, values.len(), |w| {
                    for &value in &values { w.push(value)?; }
                    Ok(-5)
                });
            assert_eq!(effect, Ok(-5));
            assert_eq!(observed(scan.finish().unwrap()), stats(rows, columns, &values));
        }
    }
}

#[test]
fn segment_shape_validation_precedes_callback_and_retires() {
    // All validation consumes a real fresh owner, including checked-end overflow.
    for prefix in [false, true] {
        let offset = usize::from(prefix);
        for (local, words) in [
            (offset, 0), (offset + 1, 1), (offset, 4),
            (usize::MAX, 1), (offset + 1, usize::MAX),
        ] {
            let mut scan = BoundedMatrixScan::new(1, 3, usize::MAX).unwrap();
            if prefix { scan.append_iter(0, [7].into_iter()).unwrap(); }
            let result: Result<i64, SegmentError<()>> = scan.with_segment(local, words, |_| {
                panic!("invalid extent must not invoke callback")
            });
            assert_eq!(result, Err(SegmentError::Scan(Error::Shape)));
            segment_retired(scan);
        }
    }
    let mut scan = BoundedMatrixScan::new(1, 1, usize::MAX).unwrap();
    scan.with_segment(0, 1, |w| { w.push(0)?; Ok::<i64, Error>(1) }).unwrap();
    let result: Result<i64, SegmentError<()>> = scan.with_segment(1, 1, |_| {
        panic!("complete scan must not invoke callback")
    });
    assert_eq!(result, Err(SegmentError::Scan(Error::Shape)));
    segment_retired(scan);
}

#[test]
fn segment_sticky_refusal_extent_before_magnitude_and_short_production() {
    let m = MAGNITUDE as i64;
    for bad in [m + 1, -(m + 1), i64::MIN, i64::MAX] {
        for prefix in [false, true] {
            for effect_error in [false, true] {
                let mut scan = BoundedMatrixScan::new(1, 3, usize::MAX).unwrap();
                if prefix { scan.append_iter(0, [-m].into_iter()).unwrap(); }
                let result = scan.with_segment(usize::from(prefix), 2, |w| {
                    assert_eq!(w.push(bad), Err(Error::Bounds));
                    // Even a good retry cannot erase the first refusal.
                    assert_eq!(w.push(0), Err(Error::Bounds));
                    if effect_error { Err("effect after bounds") } else { Ok(7) }
                });
                assert_eq!(result, Err(SegmentError::Scan(Error::Bounds)));
                segment_retired(scan);
            }
        }
        for effect_error in [false, true] {
            let mut scan = BoundedMatrixScan::new(1, 2, usize::MAX).unwrap();
            let result = scan.with_segment(0, 1, |w| {
                w.push(m).unwrap();
                // Excess bad word is Shape, never Bounds, and stays Shape.
                assert_eq!(w.push(bad), Err(Error::Shape));
                assert_eq!(w.push(bad), Err(Error::Shape));
                if effect_error { Err("effect after excess") } else { Ok(7) }
            });
            assert_eq!(result, Err(SegmentError::Scan(Error::Shape)));
            segment_retired(scan);
        }
    }
    for produced in [0, 1] {
        let mut scan = BoundedMatrixScan::new(1, 2, usize::MAX).unwrap();
        let result: Result<i64, SegmentError<Error>> = scan.with_segment(0, 2, |w| {
            for _ in 0..produced { w.push(1)?; }
            Ok(7)
        });
        assert_eq!(result, Err(SegmentError::Scan(Error::Shape)));
        segment_retired(scan);
    }
}

#[test]
fn segment_early_late_effect_errors_and_intended_unwind_retire_owner() {
    use std::panic::{catch_unwind, panic_any, AssertUnwindSafe};
    #[derive(Debug, PartialEq, Eq)]
    struct IntendedSegmentPanic(usize);

    // Zero, partial, and exact production: effect Err always retires. In the
    // absence of a push refusal it wins over the short-production check.
    for produced in [0, 1, 2] {
        let mut scan = BoundedMatrixScan::new(1, 3, usize::MAX).unwrap();
        scan.append_iter(0, [7].into_iter()).unwrap();
        let result = scan.with_segment(1, 2, |w| {
            for _ in 0..produced { w.push(1).unwrap(); }
            Err("intended effect failure")
        });
        assert_eq!(result, Err(SegmentError::Effect("intended effect failure")));
        segment_retired(scan);

        let mut scan = BoundedMatrixScan::new(1, 3, usize::MAX).unwrap();
        scan.append_iter(0, [7].into_iter()).unwrap();
        let panic = catch_unwind(AssertUnwindSafe(|| {
            let _: Result<i64, SegmentError<()>> = scan.with_segment(1, 2, |w| {
                for _ in 0..produced { w.push(1).unwrap(); }
                panic_any(IntendedSegmentPanic(produced));
            });
        })).expect_err("callback must reach intended panic");
        // An assertion/unwrap panic in the callback is NOT acceptable evidence.
        assert_eq!(panic.downcast_ref::<IntendedSegmentPanic>(),
            Some(&IntendedSegmentPanic(produced)));
        segment_retired(scan);
    }
}

#[test]
fn resident_word_shape_magnitude_prefix_and_terminal_retirement() {
    let m = MAGNITUDE as i64;
    for bad in [m + 1, -(m + 1), i64::MIN, i64::MAX] {
        for prefix in [false, true] {
            let offset = usize::from(prefix);
            let mut scan = ResidentWordScan::new(1, 3, usize::MAX).unwrap();
            if prefix { scan.append_word(0, -m).unwrap(); }
            assert_eq!(scan.append_word(offset, bad), Err(Error::Bounds));
            resident_retired(scan);
            // Wrong offset wins before bad magnitude, also after a real prefix.
            for wrong in [usize::MAX, offset + 1] {
                let mut scan = ResidentWordScan::new(1, 3, usize::MAX).unwrap();
                if prefix { scan.append_word(0, m).unwrap(); }
                assert_eq!(scan.append_word(wrong, bad), Err(Error::Shape));
                resident_retired(scan);
            }
        }
        let mut scan = ResidentWordScan::new(1, 2, usize::MAX).unwrap();
        scan.append_word(0, 7).unwrap();
        assert_eq!(scan.append_word(0, bad), Err(Error::Shape));
        resident_retired(scan);
        let mut scan = ResidentWordScan::new(1, 1, usize::MAX).unwrap();
        scan.append_word(0, 0).unwrap();
        assert_eq!(scan.append_word(1, bad), Err(Error::Shape));
        resident_retired(scan);
    }
}

#[test]
fn resident_word_full_constructor_incomplete_cancel_and_owner_drop() {
    for (rows, columns, limit, error) in [
        (0, 1, usize::MAX, Error::Shape), (1, 0, usize::MAX, Error::Shape),
        (MAX_ROWS + 1, 1, usize::MAX, Error::Shape),
        (1, MAX_COLUMNS + 1, usize::MAX, Error::Shape),
        (usize::MAX, usize::MAX, usize::MAX, Error::Shape),
        (1, 1, 0, Error::Bounds),
        (1, 2, MatrixScan::payload_bytes(1, 2).unwrap() - 1, Error::Bounds),
    ] {
        assert!(matches!(ResidentWordScan::new(rows, columns, limit), Err(e) if e == error));
    }
    let limit = MatrixScan::payload_bytes(1, 2).unwrap();
    for prefix in [false, true] {
        let mut scan = ResidentWordScan::new(1, 2, limit).unwrap();
        assert_eq!(scan.pending.as_ref().unwrap().columns.len(), 2);
        assert_eq!(scan.pending.as_ref().unwrap().offset, 0);
        if prefix { scan.append_word(0, 1).unwrap(); }
        assert_eq!(scan.finish(), Err(Error::Shape));
        let mut scan = ResidentWordScan::new(1, 2, limit).unwrap();
        if prefix { scan.append_word(0, 1).unwrap(); }
        scan.cancel();
        scan.cancel();
        resident_retired(scan);
        // No fake drop instrumentation: ordinary Option/Vec drop owns cleanup.
        drop(ResidentWordScan::new(1, 2, limit).unwrap());
    }
}

#[test]
fn reachable_iterator_unwind_is_not_a_resident_word_hook() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    struct PanicNext(bool);
    impl Iterator for PanicNext {
        type Item = i64;
        fn next(&mut self) -> Option<i64> {
            if self.0 { panic!("real iterator next unwind after valid prefix"); }
            self.0 = true;
            Some(1)
        }
        fn size_hint(&self) -> (usize, Option<usize>) { (2, Some(2)) }
    }
    impl ExactSizeIterator for PanicNext {}
    // Old bounded/ordinary have a reachable callback unwind: iterator next().
    // Both have taken Pending before invoking it, so caught unwind stays retired.
    let mut bounded = BoundedMatrixScan::new(1, 2, usize::MAX).unwrap();
    assert!(catch_unwind(AssertUnwindSafe(|| bounded.append_iter(0, PanicNext(false)))).is_err());
    retired(bounded);
    let mut ordinary = MatrixScan::new(1, 2, usize::MAX).unwrap();
    assert!(catch_unwind(AssertUnwindSafe(|| ordinary.append_iter(0, PanicNext(false)))).is_err());
    assert_eq!(ordinary.append_iter(0, [0].into_iter()), Err(Error::Retired));
    assert_eq!(ordinary.finish(), Err(Error::Retired));

    // New Core word path has NO callback. Constructor/invariant proof makes its
    // arithmetic and indexing total for accepted geometry/magnitude; therefore
    // no legal input reaches an unwind between poison and commit. Do not forge
    // Pending, mutate ready, or add a production hook to pretend otherwise.
    // Its actual terminal error is reachable and distinct from that old unwind.
    let mut resident = ResidentWordScan::new(1, 2, usize::MAX).unwrap();
    resident.append_word(0, 1).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| resident.append_word(1, i64::MIN)));
    assert_eq!(result.unwrap(), Err(Error::Bounds));
    resident_retired(resident);
}

#[test]
fn bounded_refusal_prefix_and_ordinary_acceptance() {
    let m = MAGNITUDE as i64;
    for bad in [m + 1, -(m + 1), i64::MIN, i64::MAX] {
        for prefix in [false, true] {
            let mut bounded = BoundedMatrixScan::new(1, 3, usize::MAX).unwrap();
            if prefix { bounded.append_iter(0, [m].into_iter()).unwrap(); }
            let offset = usize::from(prefix);
            assert_eq!(bounded.append_iter(offset, [bad].into_iter()), Err(Error::Bounds));
            retired(bounded);
        }
        // Every individual i64 square fits u128; ordinary API remains unbounded.
        let mut ordinary = MatrixScan::new(1, 1, usize::MAX).unwrap();
        ordinary.append_iter(0, [bad].into_iter()).unwrap();
        let signed = i128::from(bad);
        assert_eq!(ordinary.finish().unwrap().frobenius_squared(),
            (signed * signed) as u128);
        let mut bounded = BoundedMatrixScan::new(1, 3, usize::MAX).unwrap();
        assert_eq!(bounded.append_iter(0, [m, bad, 0].into_iter()), Err(Error::Bounds));
        retired(bounded);
    }
}

#[test]
fn bounded_shape_iterator_precedence_and_retirement() {
    let bad = MAGNITUDE as i64 + 1;
    // (offset, actual words, advertised count, error). Geometry and checked-end
    // precede inspection; overproduction precedes magnitude; short detection
    // follows the loop, so a bad actual prefix wins over short length.
    for (offset, actual, advertised, error) in [
        (0, vec![], 0, Error::Shape),
        (1, vec![bad], 1, Error::Shape),
        (0, vec![bad], 3, Error::Shape),
        (usize::MAX, vec![bad], 1, Error::Shape),
        (1, vec![bad], usize::MAX, Error::Shape),
        (0, vec![], 1, Error::Shape),
        (0, vec![0], 2, Error::Shape),
        (0, vec![0, bad], 1, Error::Shape),
        (0, vec![bad], 2, Error::Bounds),
        (0, vec![bad, 0], 1, Error::Bounds),
    ] {
        let mut bounded = BoundedMatrixScan::new(1, 2, usize::MAX).unwrap();
        assert_eq!(bounded.append_iter(offset, claimed(&actual, advertised)), Err(error));
        retired(bounded);
    }
    // Real valid prefix, then incorrect repeated offset or end beyond shape.
    for offset in [0, 2] {
        let mut bounded = BoundedMatrixScan::new(1, 2, usize::MAX).unwrap();
        bounded.append_iter(0, [0].into_iter()).unwrap();
        assert_eq!(bounded.append_iter(offset, [bad].into_iter()), Err(Error::Shape));
        retired(bounded);
    }
    let mut bounded = BoundedMatrixScan::new(1, 1, usize::MAX).unwrap();
    bounded.append_iter(0, [0].into_iter()).unwrap();
    assert_eq!(bounded.append_iter(1, [bad].into_iter()), Err(Error::Shape));
    retired(bounded);
}

#[test]
fn bounded_construction_incomplete_and_cancel() {
    for (rows, columns, limit, error) in [
        (0, 1, usize::MAX, Error::Shape), (1, 0, usize::MAX, Error::Shape),
        (MAX_ROWS + 1, 1, usize::MAX, Error::Shape),
        (1, MAX_COLUMNS + 1, usize::MAX, Error::Shape),
        (usize::MAX, usize::MAX, usize::MAX, Error::Shape),
        (1, 1, 0, Error::Bounds),
        (1, 1, MatrixScan::payload_bytes(1, 1).unwrap() - 1, Error::Bounds),
    ] {
        assert!(matches!(BoundedMatrixScan::new(rows, columns, limit), Err(e) if e == error));
    }
    let limit = MatrixScan::payload_bytes(1, 2).unwrap();
    let mut bounded = BoundedMatrixScan::new(1, 2, limit).unwrap();
    assert_eq!(bounded.0.as_ref().unwrap().offset, 0);
    bounded.append_iter(0, [1].into_iter()).unwrap();
    assert_eq!(bounded.finish(), Err(Error::Shape));
    assert_eq!(BoundedMatrixScan::new(1, 2, limit).unwrap().finish(), Err(Error::Shape));
    for prefix in [false, true] {
        let mut bounded = BoundedMatrixScan::new(1, 2, limit).unwrap();
        if prefix { bounded.append_iter(0, [1].into_iter()).unwrap(); }
        bounded.cancel();
        bounded.cancel();
        retired(bounded);
    }
}

#[test]
fn ordinary_generated_early_errors_and_row_energy() {
    // Exercise reachable ordinary overflow, not a forged impossible Pending.
    let mut scan = MatrixScan::new(1, 4, usize::MAX).unwrap();
    assert_eq!(scan.append_iter(0, [i64::MIN; 4].into_iter()), Err(Error::Bounds));
    assert_eq!(scan.append_iter(0, [0].into_iter()), Err(Error::Retired));
    assert_eq!(scan.finish(), Err(Error::Retired));
    for (offset, actual, advertised) in [
        (0, vec![], 0), (1, vec![i64::MIN], 1),
        (usize::MAX, vec![0], 1), (0, vec![0], 2),
        (0, vec![0, i64::MIN], 1),
    ] {
        let mut scan = MatrixScan::new(1, 2, usize::MAX).unwrap();
        assert_eq!(scan.append_iter(offset, claimed(&actual, advertised)), Err(Error::Shape));
        assert_eq!(scan.finish(), Err(Error::Retired));
    }
    // Row-only geometry still exceeds full-scan width and never sums rows.
    let mut scan = MatrixScan::new_row_energy(2, MAX_COLUMNS + 1, usize::MAX).unwrap();
    let zeros = vec![0; MAX_COLUMNS + 1];
    scan.append(0, &zeros).unwrap();
    scan.append(MAX_COLUMNS + 1, &zeros).unwrap();
    assert_eq!(scan.finish_row_energy().unwrap().maximum_row_squared_energy(), 0);
}

#[test]
fn bounded_partial_price_independent_layout_oracle() {
    use std::{convert::Infallible, ops::ControlFlow};
    // Handwritten layouts, NOT production slot arrays/sums or subtraction of
    // production rates. Arithmetic uses u128; each endpoint layout is explicit.
    type Residual = Result<Infallible, Error>;
    type Flow<T> = ControlFlow<Residual, T>;
    let entry = 2 * size_of::<Pending>() + 3 * size_of::<Option<Pending>>()
        + size_of::<Result<Pending, Error>>() + size_of::<Flow<Pending>>()
        + size_of::<Option<usize>>() + size_of::<Result<usize, Error>>()
        + size_of::<Flow<usize>>() + 2 * size_of::<Residual>() + 2 * size_of::<Error>()
        + 24 * size_of::<usize>() + 8 * size_of::<bool>()
        + size_of::<&mut BoundedMatrixScan>() + size_of::<&mut Option<Pending>>()
        + size_of::<Option<i64>>() + size_of::<Result<(), Error>>() + size_of::<()>()
        + 52;
    let value = 2 * size_of::<i64>() + 6 * size_of::<u64>() + 32 * size_of::<u128>()
        + 24 * size_of::<usize>() + 10 * size_of::<bool>() + size_of::<Option<i64>>()
        + 2 * size_of::<&Vec<u128>>() + size_of::<&mut Vec<u128>>()
        + size_of::<&u128>() + size_of::<&mut u128>() + 68;
    let row = 12 * size_of::<u128>() + 12;
    let common_error = size_of::<Result<(), Error>>() + size_of::<Error>()
        + size_of::<()>() + 2 * size_of::<bool>() + 4;
    let take = size_of::<Result<Pending, Error>>() + size_of::<Flow<Pending>>()
        + size_of::<Residual>() + 8;
    let end = size_of::<Option<usize>>() + size_of::<Result<usize, Error>>()
        + size_of::<Flow<usize>>() + size_of::<Residual>() + 8;
    let error = common_error + take.max(end).max(4);
    let retire = size_of::<Pending>() + size_of::<Option<Pending>>() + size_of::<Vec<u128>>()
        + size_of::<&mut Vec<u128>>() + 3 * size_of::<usize>() + 2 * size_of::<bool>() + 9;
    let quote = bounded_work_rates().unwrap();
    assert_eq!([quote.append_entry, quote.value, quote.completed_row, quote.terminal_error, quote.retire]
        .map(u128::from), [entry, value, row, error, retire].map(|n| n as u128));
    assert_eq!(size_of::<BoundedMatrixScan>(), size_of::<MatrixScan>());
    let ordinary = MatrixScan::work_rates().unwrap();
    let removed = 5 * size_of::<Option<u128>>() + 6 * size_of::<Result<u128, Error>>()
        + 5 * size_of::<Flow<u128>>() + 5 * size_of::<Residual>() + 5 * size_of::<Error>() + 44;
    let added = 4 * size_of::<u64>() + 2 * size_of::<bool>() + 20 + 8;
    assert_eq!(ordinary.value as u128 + added as u128, quote.value as u128 + removed as u128);
    assert!(quote.value < ordinary.value);
    assert_eq!(quote.append_entry, ordinary.append_entry);
    assert_eq!(quote.completed_row, ordinary.completed_row);
    assert_eq!(quote.retire, ordinary.retire);
    let numeric_exit = size_of::<Option<u128>>() + 2 * size_of::<Result<u128, Error>>()
        + size_of::<Flow<u128>>() + size_of::<Residual>() + 2 * size_of::<Error>() + 12;
    assert_eq!(ordinary.terminal_error as u128,
        (common_error + take.max(end).max(numeric_exit).max(4)) as u128);
    assert!(quote.terminal_error <= ordinary.terminal_error);
    // Success/error/row/retirement discriminators, with no retirement per call.
    let price = |entries: u128, values: u128, rows: u128, failures: u128, owners: u128|
        entries * entry as u128 + values * value as u128 + rows * row as u128
            + failures * error as u128 + owners * retire as u128;
    assert_eq!(price(0, 0, 0, 0, 0), 0);
    assert_eq!(price(1, 4, 2, 0, 1) - price(1, 4, 0, 0, 1), 2 * row as u128);
    assert_eq!(price(1, 1, 0, 1, 1) - price(1, 1, 0, 0, 1), error as u128);
    assert_eq!(price(2, 4, 2, 0, 1) - price(1, 4, 2, 0, 1), entry as u128);
    assert_eq!(price(1, 0, 0, 1, 1), (entry + error + retire) as u128);
    assert_eq!(price(1, 0, 0, 1, 1) - price(1, 0, 0, 1, 0), retire as u128);
    assert_eq!(price(0, 0, 0, 0, 1), retire as u128); // cancellation
}

#[test]
fn resident_word_partial_interfaces_and_independent_price_oracle() {
    use std::{any::type_name, convert::Infallible, ops::ControlFlow};
    type Residual = Result<Infallible, Error>;
    type Flow = ControlFlow<Residual, ()>;
    // Lock the actual single-word interface, not a slice/iterator stand-in.
    let _: fn(&mut ResidentWordScan, usize, i64) -> Result<(), Error> =
        ResidentWordScan::append_word;
    let rows = resident_word_rows();
    assert_eq!(rows[0], ExactRow {
        key: "resident-word",
        arguments: type_name::<(&mut ResidentWordScan, usize, i64)>(),
        output: type_name::<Result<(), Error>>(),
        bytes: 2 * size_of::<(&mut ResidentWordScan, usize, i64)>()
            + 2 * size_of::<Result<(), Error>>(),
        calls: 1, controls: 0,
    });
    assert_eq!(rows[1], ExactRow {
        key: "resident-word-caller-try",
        arguments: type_name::<Result<(), Error>>(), output: type_name::<Flow>(),
        bytes: size_of::<Result<(), Error>>() + size_of::<Flow>() + size_of::<Residual>(),
        calls: 0, controls: 3,
    });
    // Independent u128 arithmetic; neither exact_cells/ExactRow::work nor the
    // local slot array supplies expected work. Every named source site retained.
    let call_bytes = 2 * size_of::<(&mut ResidentWordScan, usize, i64)>() as u128
        + 2 * size_of::<Result<(), Error>>() as u128;
    let call = 1 + 4 * call_bytes;
    let try_bytes = (size_of::<Result<(), Error>>() + size_of::<Flow>()
        + size_of::<Residual>()) as u128;
    let propagation = 3 + 8 * try_bytes;
    let local = (size_of::<&mut Option<Pending>>() + size_of::<&mut Pending>()
        + 12 * size_of::<bool>() + 12 * size_of::<usize>() + 40) as u128;
    assert_eq!(resident_word_subtotal().unwrap() as u128, call + propagation + local);
    if size_of::<usize>() == 8 {
        assert_eq!([call, propagation, local], [201, 27, 164]);
        assert_eq!(resident_word_subtotal().unwrap(), 392);
        assert_eq!(bounded_work_rates().unwrap().value, 902);
    }
    // Body and row reserved ONCE, outside interface/local subtotal. No price
    // credit from dropping reached magnitude/column/increment/row source sites.
    let value = bounded_work_rates().unwrap().value as u128;
    let row = (12 * size_of::<u128>() + 12) as u128;
    let retire = (size_of::<Pending>() + size_of::<Option<Pending>>()
        + size_of::<Vec<u128>>() + size_of::<&mut Vec<u128>>()
        + 3 * size_of::<usize>() + 2 * size_of::<bool>() + 9) as u128;
    assert_eq!(retire, SCAN_RETIRE_WORK.unwrap() as u128);
    let subtotal = |calls: u128, numeric_words: u128, completed_rows: u128, owners: u128|
        calls * (call + propagation + local) + numeric_words * value
            + completed_rows * row + owners * retire;
    assert_eq!(subtotal(0, 0, 0, 0), 0);
    assert_eq!(subtotal(1, 1, 0, 1), call + propagation + local + value + retire);
    assert_eq!(subtotal(1, 1, 1, 1) - subtotal(1, 1, 0, 1), row);
    // Shape refusal vs magnitude refusal: terminal interface rows still owed.
    assert_eq!(subtotal(1, 1, 0, 1) - subtotal(1, 0, 0, 1), value);
    // Cancellation/error does not refund prepaid lifetime retirement.
    assert_eq!(subtotal(0, 0, 0, 1), retire);
    // This remains a partial inventory, deliberately not a savings/fit test.
}
