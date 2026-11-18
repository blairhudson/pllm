//! Test-only conditional header + already-bound lane inventory.
//!
//! Lane entry owns `sum: &mut u64` and `raw: &[u8]` of exactly eight bytes.
//! End is the wrapping update, not iterator advancement. Composition counts
//! reached header predicates and bound updates only: no outer/inner iterator
//! infrastructure, allocation/zeroization, mismatch String, acceptance/finish,
//! or admission claim. Inherits the predicate's logical K/V/P conventions.
//! Quote construction and retrospective selection are separately sponsored.
use super::*;

type R = Result<[u8; 8], TryFromSliceError>;

// Named endpoint rows; actual library scratch/layout is not being priced.
fn lane(instances: usize) -> Q<Rows> {
    let mut rows = Rows::default();
    let try_into = pool!(&[u8], R, R);
    let unwrap = pool!(R, [u8; 8], [u8; 8]);
    let from_le_bytes = pool!([u8; 8], u64, u64);
    let wrapping_add = pool!(u64, u64, u64, u64);
    let update = pool!(&mut u64, u64, &mut u64);
    rows.call(try_into, instances)?;
    rows.call(unwrap, instances)?;
    rows.call(from_le_bytes, instances)?;
    rows.call(wrapping_add, instances)?;
    // Load old sum and store new sum; call-owned value endpoints stay above.
    rows.ctl(update, 2, instances)?;
    // Two potential units per byte occurrence: raw read + sum load + sum store.
    rows.payload(times(48, instances)?)?;
    Ok(rows)
}

#[derive(Clone, Copy, Debug)]
enum OutcomePrefix { Passed, Invalid { party: usize, edge: Prefix } }

#[derive(Debug)]
struct OutcomeQuote {
    work: Work,
    inline_peak: usize,
    header_frame_bytes_upper: usize,
    // Selected raw lane bytes, 8L; not the result allocation or inline pool.
    lane_referent_bytes: usize,
    lanes: usize,
}

fn checked_n(outputs: usize, checked: bool) -> Q<usize> {
    let n = bytes([outputs, usize::from(checked)])?;
    representation(n, 0)?;
    Ok(n)
}

// Retrospective only, not a pre-decision validator. The caller independently
// establishes the first failing content guard from the pinned source. Check
// actual prefix shape and reached lengths; never validate unreached parties.
fn retrospective_outcome(outputs: usize, checked: bool, lengths: [usize; 3],
    prefix: OutcomePrefix) -> Q<OutcomeQuote>
{
    let n = checked_n(outputs, checked)?;
    let passed = match prefix {
        OutcomePrefix::Passed => 3,
        OutcomePrefix::Invalid { party, edge } => {
            if party >= 3 || edge == Prefix::Pass { return Err(QuoteError::Bounds); }
            party
        }
    };
    let mut work = Work::default();
    let mut header_peak = 0;
    let mut header_frame_bytes_upper = 0;
    for (party, len) in lengths.into_iter().enumerate().take(passed + usize::from(passed < 3)) {
        let edge = if party < passed { Prefix::Pass } else {
            match prefix {
                OutcomePrefix::Invalid { edge, .. } => edge,
                OutcomePrefix::Passed => unreachable!(),
            }
        };
        let header = retrospective(n, len, edge)?;
        work = work.add(header.work)?;
        // Same predicate endpoint pools reused across parties, not summed.
        header_peak = header_peak.max(header.inline_peak);
        header_frame_bytes_upper = bytes([header_frame_bytes_upper, header.frame_bytes_upper])?;
    }
    let lanes = times(passed, n)?;
    let updates = lane(lanes)?;
    work = work.add(updates.work)?;
    // Conservative disjoint header/lane pool union; neither multiplied by L.
    Ok(OutcomeQuote { work, inline_peak: bytes([header_peak, updates.peak])?,
        header_frame_bytes_upper, lane_referent_bytes: times(8, lanes)?, lanes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replicated_decoder::source::{finish_manifest_outcome, FinalOutcome, Manifest};

    fn compact(s: &str) -> String { s.split_whitespace().collect() }

    #[test]
    fn independent_literal_u128_lane_table_and_overflow() {
        // Independent endpoint sizes, not pool!, Rows, lane, or Work arithmetic.
        let extents = [size_of::<&[u8]>() + 2 * size_of::<R>(),
            size_of::<R>() + 16, 24, 32];
        let control = 2 * size_of::<&mut u64>() + 8;
        let calls: u128 = extents.into_iter().map(|x| x as u128).sum();
        for (count, k, v, payload, referents) in
            [(0, 0, 0, 0, 0), (1, 4, 2, 48, 8), (3, 12, 6, 144, 24),
             (27, 108, 54, 1296, 216)] {
            let q = lane(count).unwrap();
            let p = count as u128 * (2 * calls + 6 * control as u128) + payload;
            assert_eq!((q.work.k as u128, q.work.v as u128, q.work.p as u128), (k, v, p));
            assert_eq!(q.work.total().unwrap() as u128, k + v + p);
            assert_eq!(q.peak, if count == 0 { 0 } else { calls as usize + control });
            assert_eq!(8 * count, referents);
        }
        assert!(lane(usize::MAX).is_err());
        assert!(checked_n(usize::MAX, true).is_err());
        assert!(checked_n(usize::MAX, false).is_err());
        if usize::BITS > 32 {
            assert!(checked_n(u32::MAX as usize, true).is_err());
        }
    }

    #[test]
    fn literal_prefix_composition_empty_invalid_count_and_pass() {
        // Independent literal table: passed headers, failing edge, header bytes.
        for (passed, edge, header_bytes) in [(0, Prefix::Length, 0),
            (0, Prefix::Magic, 4), (1, Prefix::Session, 109),
            (1, Prefix::Digest, 141), (2, Prefix::Party, 215),
            (2, Prefix::Count, 219), (3, Prefix::Pass, 219)] {
            for (outputs, checked, n) in [(0, false, 0), (0, true, 1), (3, false, 3), (8, true, 9)] {
                let len = 73 + 8 * n;
                let mut lengths = [len; 3];
                let prefix = if passed == 3 { OutcomePrefix::Passed } else {
                    if edge == Prefix::Length { lengths[passed] = 0; }
                    // Deliberately unrepresentable UNREACHED lengths.
                    for tail in &mut lengths[passed + 1..] { *tail = usize::MAX; }
                    OutcomePrefix::Invalid { party: passed, edge }
                };
                let q = retrospective_outcome(outputs, checked, lengths, prefix).unwrap();
                let h = emit(Prefix::Pass).unwrap();
                let bad = if passed < 3 { Some(emit(edge).unwrap()) } else { None };
                let l = lane(1).unwrap();
                let lanes = passed as u128 * n as u128;
                let failing = bad.as_ref().map(|x| x.work).unwrap_or_default();
                for (actual, full, failed, unit) in [(q.work.k, h.work.k, failing.k, l.work.k),
                    (q.work.v, h.work.v, failing.v, l.work.v),
                    (q.work.p, h.work.p, failing.p, l.work.p)] {
                    assert_eq!(actual as u128, passed as u128 * full as u128
                        + failed as u128 + lanes * unit as u128);
                }
                assert_eq!(q.header_frame_bytes_upper, header_bytes);
                assert_eq!(q.lanes as u128, lanes);
                assert_eq!(q.lane_referent_bytes as u128, 8 * lanes);
                let header_peak = if passed > 0 { h.inline_peak } else { bad.unwrap().inline_peak };
                assert_eq!(q.inline_peak, header_peak + if lanes == 0 { 0 } else { l.peak });
            }
        }
        let invalid = |party, edge| OutcomePrefix::Invalid { party, edge };
        for prefix in [invalid(3, Prefix::Count), invalid(0, Prefix::Pass),
            invalid(0, Prefix::Length), invalid(1, Prefix::Count), OutcomePrefix::Passed] {
            assert!(retrospective_outcome(0, false, [73, 0, 73], prefix).is_err());
        }
        assert!(retrospective_outcome(0, false, [0; 3], invalid(0, Prefix::Count)).is_err());
        assert!(retrospective_outcome(0, false, [usize::MAX, 0, 0],
            invalid(0, Prefix::Length)).is_err());
        assert_eq!(emit(Prefix::Count).unwrap().work, emit(Prefix::Pass).unwrap().work);
        // Count and Pass have identical header cost, not identical lane reach.
        let count = retrospective_outcome(1, false, [81; 3], invalid(2, Prefix::Count)).unwrap();
        let pass = retrospective_outcome(1, false, [81; 3], OutcomePrefix::Passed).unwrap();
        assert_eq!(pass.lanes - count.lanes, 1);
        assert_eq!(pass.work.k - count.work.k, 4);
    }

    #[test]
    fn source_pin_exact_header_then_nested_wrapping_update() {
        let body = include_str!("../source.rs").split("fn finish_manifest_outcome(").nth(1).unwrap();
        let region = body.split("for (party, frame) in frames.into_iter().enumerate() {")
            .nth(1).unwrap().split("if checked {").next().unwrap();
        assert_eq!(compact(region), compact(r#"
            if frame.len() != 73 + 8 * n
                || &frame[..4] != b"PUR1"
                || frame[4..36] != manifest.session
                || frame[36..68] != digest
                || frame[68] != party as u8
                || u32::from_le_bytes(frame[69..73].try_into().unwrap()) as usize != n
            { return Err("replicated final share identity mismatch".into()); }
            for (sum, raw) in result.iter_mut().zip(frame[73..].chunks_exact(8)) {
                *sum = sum.wrapping_add(u64::from_le_bytes(raw.try_into().unwrap()));
            }
        }
        "#));
    }

    fn fixture(checked: bool) -> (Manifest, [Vec<u8>; 3]) {
        let mut m = Manifest { schema: String::new(), weights: WeightMode::Public,
            execution: ExecutionPolicy::default(), config: vec![], rows: 1,
            outputs: 2, source: [1; 32], composition: [2; 32], session: [3; 32],
            tensors: BTreeMap::new(), norms: Default::default(), program: [4; 32] };
        m.execution.range_policy = if checked { RangePolicy::Checked } else { RangePolicy::Static };
        let n = 2 + usize::from(checked);
        let mut frames: [Vec<u8>; 3] = std::array::from_fn(|party| {
            let mut f = vec![0; 73 + 8*n];
            f[..4].copy_from_slice(b"PUR1");
            f[4..36].copy_from_slice(&m.session);
            f[36..68].copy_from_slice(&m.program);
            f[68] = party as u8;
            f[69..73].copy_from_slice(&(n as u32).to_le_bytes());
            f
        });
        // Every party contributes distinct nonzero shares; every lane wraps.
        let shares = [[u64::MAX, u64::MAX - 2, u64::MAX - 4], [2, 4, 7], [3, 5, u64::MAX]];
        for party in 0..3 {
            for i in 0..n {
                frames[party][73 + 8*i..81 + 8*i].copy_from_slice(&shares[party][i].to_le_bytes());
            }
        }
        (m, frames)
    }

    #[test]
    fn genuine_finish_wrap_and_late_header_precedence() {
        for checked in [false, true] {
            let (m, good) = fixture(checked);
            assert!(matches!(finish_manifest_outcome(&m, m.program,
                good.each_ref().map(Vec::as_slice), Some(10)), Ok(FinalOutcome::Accepted(v)) if v == vec![4, 6]));
            for party in 0..3 {
                for (offset, edge) in [(0, Prefix::Magic), (4, Prefix::Session),
                    (36, Prefix::Digest), (68, Prefix::Party), (69, Prefix::Count)] {
                    let mut bad = good.clone();
                    bad[party][offset] ^= 1;
                    // Would yield range error, but only AFTER all three headers
                    // and updates (and a valid checked acceptance lane).
                    assert!(matches!(finish_manifest_outcome(&m, m.program,
                        good.each_ref().map(Vec::as_slice), Some(1)),
                        Err(e) if e == "replicated final token range"));
                    assert!(matches!(finish_manifest_outcome(&m, m.program,
                        bad.each_ref().map(Vec::as_slice), Some(1)),
                        Err(e) if e == "replicated final share identity mismatch"));
                    let q = retrospective_outcome(m.outputs, checked, bad.each_ref().map(Vec::len),
                        OutcomePrefix::Invalid { party, edge }).unwrap();
                    assert_eq!(q.lanes, party * (2 + usize::from(checked)));
                }
            }
            if checked {
                let mut malformed = good.clone();
                malformed[2][89..97].copy_from_slice(&1u64.to_le_bytes());
                assert!(matches!(finish_manifest_outcome(&m, m.program,
                    malformed.each_ref().map(Vec::as_slice), Some(1)), Ok(FinalOutcome::MalformedAcceptance)));
                malformed[2][69] ^= 1;
                assert!(matches!(finish_manifest_outcome(&m, m.program,
                    malformed.each_ref().map(Vec::as_slice), Some(1)),
                    Err(e) if e == "replicated final share identity mismatch"));
            }
        }
    }
}
