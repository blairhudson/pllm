//! Dormant, conditional PUR1 predicate inventory, not an admission contract.
//!
//! Region: party/frame already bound, n/digest/manifest already live; end at
//! predicate decision, BEFORE mismatch String or lane iterator. No allocation,
//! retirement, acceptance, accumulation, outer loop, or three-frame composition.
//! Caller retains borrowed frame/manifest/digest and prior result allocation.
//! Quote evaluation/selection and any cleanup are separately sponsored.
//!
//! K counts exposed method/trait invocations, V source control transitions, P
//! logical endpoint/referent byte potential. Not CPU, physical reads, compiler
//! stack layout, opaque library scratch, or measured traffic. S sums disjoint
//! endpoint pools conservatively, not backing lengths or physical coexistence.
use super::*;
use std::ops::{Range, RangeTo};

#[path = "compact_publisher_outcome_lane_quote.rs"]
mod outcome_lane_quote;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Prefix { Length, Magic, Session, Digest, Party, Count, Pass }

impl Prefix {
    fn guards(self) -> usize {
        match self {
            Self::Length => 1, Self::Magic => 2, Self::Session => 3,
            Self::Digest => 4, Self::Party => 5, Self::Count | Self::Pass => 6,
        }
    }
}

#[derive(Debug)]
struct PredicateQuote { work: Work, inline_peak: usize, frame_bytes_upper: usize }

// No untrusted frame argument. Refuse unrepresentable codec count, source
// arithmetic overflow, and lengths that cannot describe Rust slice backing.
// n=0 is representable here; model/output validity belongs outside this region.
fn representation(n: usize, frame_len: usize) -> Q<usize> {
    u32::try_from(n).map_err(|_| QuoteError::Bounds)?;
    let expected = bytes([73, times(8, n)?])?;
    if expected > isize::MAX as usize || frame_len > isize::MAX as usize {
        return Err(QuoteError::Bounds);
    }
    Ok(expected)
}

// Primitive comparisons have no Call return endpoints: comparison result and
// edge-selection bool belong here, with separate compare and branch events.
fn decision(rows: &mut Rows) -> Q<()> { rows.ctl(pool!(bool, bool), 2, 1) }

// PartialEq::ne owns comparison invocation and formal/received bools in Call.
// Only subsequent short-circuit/terminal edge selection belongs to this Ctl.
fn comparison_edge(rows: &mut Rows) -> Q<()> { rows.ctl(pool!(bool), 1, 1) }

// Range expression endpoints/control are distinct from Index's formal range.
// Index returns &Self::Output: Call owns receiver, formal range, and BOTH formal
// and received slice references. Ctl owns range expression and later view, with
// expression construction/view formation events, not opaque Index-body checks.
fn range<R>(rows: &mut Rows, extent: usize) -> Q<()> {
    rows.ctl(bytes([size_of::<R>(), extent])?, 2, 1)?;
    rows.call(pool!(&[u8], R, &[u8], &[u8]), 1)
}

// Conservative two-byte-potential units per selected referent byte occurrence.
// No owner lifetime, whole Manifest/Vec read, payload lane, or backing in S.
fn referents(rows: &mut Rows, widths: usize) -> Q<()> { rows.payload(times(2, widths)?) }

fn emit(prefix: Prefix) -> Q<PredicateQuote> {
    let mut r = Rows::default();
    // len formal receiver + formal/received usize result.
    r.call(pool!(&[u8], usize, usize), 1)?;
    // 73 + 8*n: operand n, two literals, product, sum, comparison operands.
    // Four events: literal setup, n operand load, multiply, add. Primitive
    // comparison/branch events stay exclusively in decision below.
    r.ctl(pool!(usize, usize, usize, usize, usize, usize, usize), 4, 1)?;
    referents(&mut r, size_of::<usize>())?; // n; frame len is slice metadata
    decision(&mut r)?;
    let mut frame_bytes = 0;
    if prefix.guards() >= 2 {
        range::<RangeTo<usize>>(&mut r, size_of::<&[u8]>())?;
        // Range pool owns explicit &slice expression. This pool owns only
        // literal reference expression; Call owns borrowed reference operands.
        r.ctl(pool!(&[u8; 4]), 1, 1)?;
        r.call(pool!(&&[u8], &&[u8; 4], bool, bool), 1)?;
        referents(&mut r, 4 + 4)?; // frame magic + literal
        comparison_edge(&mut r)?;
        frame_bytes += 4;
    }
    for guard in [3, 4] {
        if prefix.guards() >= guard {
            // Index output is unsized place; borrow only for comparison.
            range::<Range<usize>>(&mut r, size_of::<&[u8]>())?;
            r.ctl(pool!(&[u8; 32]), 1, 1)?; // RHS field/local comparison borrow
            r.call(pool!(&[u8], &[u8; 32], bool, bool), 1)?;
            referents(&mut r, 32 + 32)?; // frame + session/digest, not Manifest
            comparison_edge(&mut r)?;
            frame_bytes += 32;
        }
    }
    if prefix.guards() >= 5 {
        r.ctl(pool!(usize, u8, u8, usize), 3, 1)?; // index, loaded byte, cast, party
        r.call(pool!(&[u8], usize, &u8, &u8), 1)?; // Index, including return pair
        referents(&mut r, 1 + size_of::<usize>())?;
        decision(&mut r)?;
        frame_bytes += 1;
    }
    if prefix.guards() >= 6 {
        range::<Range<usize>>(&mut r, size_of::<&[u8]>())?;
        // try_into formal receiver + formal/received result; unwrap consumes
        // received result (owned above), with distinct formal/received array.
        r.call(pool!(&[u8], Result<[u8; 4], TryFromSliceError>,
            Result<[u8; 4], TryFromSliceError>), 1)?;
        r.call(pool!(Result<[u8; 4], TryFromSliceError>, [u8; 4], [u8; 4]), 1)?;
        r.call(pool!([u8; 4], u32, u32), 1)?; // from_le_bytes
        r.ctl(pool!(usize, usize), 2, 1)?; // cast and n comparison operand
        referents(&mut r, 4 + size_of::<usize>())?;
        decision(&mut r)?;
        frame_bytes += 4;
    }
    r.work.total()?;
    Ok(PredicateQuote { work: r.work, inline_peak: r.peak,
        frame_bytes_upper: frame_bytes })
}

// Pre-decision envelope: reserves every reached row without inspecting frame.
fn worst_case(n: usize, frame_len: usize) -> Q<PredicateQuote> {
    representation(n, frame_len)?;
    emit(Prefix::Pass)
}

// Retrospective selector, NOT a validator or trusted observation. Caller must
// independently establish first failing edge using audited short-circuit source.
// Length consistency alone cannot establish any content-selected edge.
fn retrospective(n: usize, frame_len: usize, edge: Prefix) -> Q<PredicateQuote> {
    let expected = representation(n, frame_len)?;
    if (edge == Prefix::Length) != (frame_len != expected) {
        return Err(QuoteError::Bounds);
    }
    emit(edge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replicated_decoder::source::{finish_manifest_outcome, FinalOutcome, Manifest};

    fn compact(s: &str) -> String { s.split_whitespace().collect() }

    #[test]
    fn actual_short_circuit_predicate_and_runtime_codec_are_pinned() {
        let source = include_str!("../source.rs");
        let body = source.split("fn finish_manifest_outcome(").nth(1).unwrap();
        assert!(compact(body).starts_with(&compact(r#"
            manifest: &Manifest, digest: [u8; 32], frames: [&[u8]; 3],
            vocabulary: Option<usize>, ) -> Result<FinalOutcome, String> {
            let checked = manifest.execution.range_policy == RangePolicy::Checked;
            let n = manifest.outputs + usize::from(checked);
        "#)));
        let region = body.split("for (party, frame) in frames.into_iter().enumerate() {")
            .nth(1).unwrap().split("for (sum, raw)").next().unwrap();
        assert_eq!(compact(region), compact(r#"
            if frame.len() != 73 + 8 * n
                || &frame[..4] != b"PUR1"
                || frame[4..36] != manifest.session
                || frame[36..68] != digest
                || frame[68] != party as u8
                || u32::from_le_bytes(frame[69..73].try_into().unwrap()) as usize != n
            { return Err("replicated final share identity mismatch".into()); }
        "#));
        let runtime = compact(include_str!("../runtime.rs"));
        assert!(runtime.contains(&compact(r#"
            let mut frame = Zeroizing::new(vec_zero(73 + 8 * words.len())?);
            frame[..4].copy_from_slice(b"PUR1");
            frame[4..36].copy_from_slice(&session);
            frame[36..68].copy_from_slice(&program);
            frame[68] = party as u8;
            frame[69..73].copy_from_slice(&(words.len() as u32).to_le_bytes());
            for (out, value) in frame[73..].chunks_exact_mut(8).zip(words.iter()) {
                out.copy_from_slice(&value.to_le_bytes());
            }
        "#)));
        // Exact lexical || chain establishes edge order; equal mismatch Strings
        // below establish rejection only, never which guard was evaluated.
    }

    #[test]
    fn independent_typed_endpoint_inventory_and_checked_kernels() {
        macro_rules! s { ($($t:ty),*) => { 0usize $(+ size_of::<$t>())* }; }
        for edge in [Prefix::Length, Prefix::Magic, Prefix::Session, Prefix::Digest,
            Prefix::Party, Prefix::Count, Prefix::Pass] {
            // Independent u128 rows, no Rows/Work arithmetic, pool!, or emit.
            let mut k = 0u128;
            let mut v = 0u128;
            let mut p = 0u128;
            let mut peak = 0usize;
            let mut row = |extent: usize, events: usize, call: bool| {
                peak += extent;
                if call { k += 1; p += 2 * extent as u128; }
                else { v += events as u128; p += 2 * extent as u128 * (events + 1) as u128; }
            };
            row(s!(&[u8], usize, usize), 0, true);
            row(7 * size_of::<usize>(), 4, false);
            row(2 * size_of::<bool>(), 2, false);
            let mut traffic = size_of::<usize>();
            let mut frame_upper = 0;
            for (index, width) in [(2, 4), (3, 32), (4, 32)] {
                if edge.guards() < index { continue; }
                let range = if index == 2 { size_of::<RangeTo<usize>>() }
                    else { size_of::<Range<usize>>() };
                row(range + size_of::<&[u8]>(), 2, false);
                row(3 * size_of::<&[u8]>() + range, 0, true);
                row(if index == 2 { s!(&[u8; 4]) } else { s!(&[u8; 32]) }, 1, false);
                row(if index == 2 { s!(&&[u8], &&[u8; 4], bool, bool) }
                    else { s!(&[u8], &[u8; 32], bool, bool) }, 0, true);
                row(size_of::<bool>(), 1, false);
                traffic += 2 * width;
                frame_upper += width;
            }
            if edge.guards() >= 5 {
                row(s!(usize, u8, u8, usize), 3, false);
                row(s!(&[u8], usize, &u8, &u8), 0, true);
                row(2 * size_of::<bool>(), 2, false);
                traffic += 1 + size_of::<usize>();
                frame_upper += 1;
            }
            if edge.guards() >= 6 {
                row(s!(Range<usize>, &[u8]), 2, false);
                row(s!(&[u8], Range<usize>, &[u8], &[u8]), 0, true);
                row(s!(&[u8], Result<[u8; 4], TryFromSliceError>,
                    Result<[u8; 4], TryFromSliceError>), 0, true);
                row(s!(Result<[u8; 4], TryFromSliceError>, [u8; 4], [u8; 4]), 0, true);
                row(s!([u8; 4], u32, u32), 0, true);
                row(s!(usize, usize), 2, false);
                row(2 * size_of::<bool>(), 2, false);
                traffic += 4 + size_of::<usize>();
                frame_upper += 4;
            }
            p += 2 * traffic as u128;
            let q = emit(edge).unwrap();
            assert_eq!((q.work.k as u128, q.work.v as u128, q.work.p as u128), (k, v, p));
            assert_eq!(q.inline_peak, peak);
            assert_eq!(q.frame_bytes_upper, frame_upper);
            assert_eq!(q.work.total().unwrap() as u128, k + v + p);
        }
        assert!(Rows::default().ctl(usize::MAX, 1, 1).is_err());
        assert!(Rows::default().ctl(1, usize::MAX, 1).is_err());
        assert!(Rows::default().call(usize::MAX, 1).is_err());
        assert!(Work { k: u64::MAX, v: 1, p: 0 }.total().is_err());
        let mut r = Rows::default();
        r.work.p = u64::MAX;
        assert!(r.payload(1).is_err());
    }

    #[test]
    fn literal_prefix_frame_traffic_upper_bounds() {
        // Independent literal table: never derive expected traffic from guards,
        // selector rank, range helper, or emitted inventory accumulation.
        for (edge, expected) in [(Prefix::Length, 0), (Prefix::Magic, 4),
            (Prefix::Session, 36), (Prefix::Digest, 68), (Prefix::Party, 69),
            (Prefix::Count, 73), (Prefix::Pass, 73)] {
            assert_eq!(emit(edge).unwrap().frame_bytes_upper, expected);
        }
    }

    fn manifest(n: usize) -> Manifest {
        Manifest { schema: String::new(), weights: WeightMode::Public,
            execution: ExecutionPolicy::default(), config: vec![], rows: 1,
            outputs: n, source: [1; 32], composition: [2; 32], session: [3; 32],
            tensors: BTreeMap::new(), norms: Default::default(), program: [4; 32] }
    }

    fn frames(n: usize, m: &Manifest) -> [Vec<u8>; 3] {
        std::array::from_fn(|party| {
            let mut f = vec![0; 73 + 8 * n];
            f[..4].copy_from_slice(b"PUR1");
            f[4..36].copy_from_slice(&m.session);
            f[36..68].copy_from_slice(&m.program);
            f[68] = party as u8;
            f[69..73].copy_from_slice(&(n as u32).to_le_bytes());
            f
        })
    }

    #[test]
    fn actual_outcome_short_overlong_and_header_corruption_fixtures() {
        for n in [3, 9] {
            let mut m = manifest(n);
            m.execution.range_policy = RangePolicy::Static;
            let good = frames(n, &m);
            assert!(matches!(finish_manifest_outcome(&m, m.program,
                good.each_ref().map(Vec::as_slice), Some(1)), Ok(FinalOutcome::Accepted(v)) if v == vec![0; n]));
            for party in 0..3 {
                for len in [0, 1, 3, 4, 35, 68, 69, 72, 73, 73 + 8*n - 1, 73 + 8*n + 1] {
                    let mut bad = good.clone();
                    bad[party].resize(len, 0);
                    let q = retrospective(n, len, Prefix::Length).unwrap();
                    assert_eq!(q.frame_bytes_upper, 0);
                    assert!(finish_manifest_outcome(&m, m.program,
                        bad.each_ref().map(Vec::as_slice), Some(1)).is_err());
                }
                for (offset, edge) in [(0, Prefix::Magic), (4, Prefix::Session),
                    (36, Prefix::Digest), (68, Prefix::Party), (69, Prefix::Count)] {
                    let mut bad = good.clone();
                    bad[party][offset] ^= 1;
                    assert!(finish_manifest_outcome(&m, m.program,
                        bad.each_ref().map(Vec::as_slice), Some(1)).is_err());
                    let q = retrospective(n, bad[party].len(), edge).unwrap();
                    assert!(q.work.total().unwrap() <= worst_case(n, bad[party].len()).unwrap().work.total().unwrap());
                }
            }
        }
    }

    #[test]
    fn checked_policy_counts_acceptance_lane_but_quote_does_not_price_it() {
        for n in [3, 9] {
            let mut m = manifest(n - 1);
            m.execution.range_policy = RangePolicy::Checked;
            let good = frames(n, &m);
            assert!(matches!(finish_manifest_outcome(&m, m.program,
                good.each_ref().map(Vec::as_slice), Some(1)), Ok(FinalOutcome::NumericRejected)));
            let wrong = frames(n - 1, &m);
            assert!(finish_manifest_outcome(&m, m.program,
                wrong.each_ref().map(Vec::as_slice), Some(1)).is_err());
            let q = retrospective(n, good[0].len(), Prefix::Pass).unwrap();
            assert_eq!(q.frame_bytes_upper, 73); // no acceptance-lane traffic
        }
    }

    #[test]
    fn representation_and_selector_refuse_without_frame_reads() {
        assert_eq!(representation(0, 0).unwrap(), 73);
        for n in [3, 9] {
            let len = 73 + 8*n;
            assert!(retrospective(n, len, Prefix::Length).is_err());
            assert!(retrospective(n, len - 1, Prefix::Magic).is_err());
            assert_eq!(worst_case(n, 0).unwrap().frame_bytes_upper, 73);
            assert_eq!(retrospective(n, 0, Prefix::Length).unwrap().frame_bytes_upper, 0);
            assert_eq!(emit(Prefix::Count).unwrap().work, emit(Prefix::Pass).unwrap().work);
        }
        assert!(representation(usize::MAX, 0).is_err());
        assert!(representation(1, usize::MAX).is_err());
        if usize::BITS > 32 {
            assert!(representation(u32::MAX as usize + 1, 0).is_err());
            assert_eq!(representation(u32::MAX as usize, 0).unwrap(), 73 + 8 * u32::MAX as usize);
        }
    }
}
