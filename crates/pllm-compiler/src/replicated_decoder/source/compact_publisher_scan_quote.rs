//! Conditional logical source profile for this inactive scanner and payload join.
//!
//! Caller must ALREADY fund query/refusal/debit controls, including the norm
//! envelope's one success and at most five failure evaluations, plus W(n),
//! rate/layout/payload queries and result cleanup. No active Root funding is
//! assumed. Returned numbers cannot fund their own evaluation, grant admission,
//! or establish source provenance.
//! Caller binds genuine read-only rectangular construction geometry, current
//! offset, synchronized live BlockScan, gamma and writer identity to the original
//! immutable source inside its prior admitted collector scope. Caller retains
//! actual borrowed backing (norm storage_hull_bytes plus admitted metadata/column
//! capacity, gamma, writer/disk, source) separately through every error/unwind and
//! final release. Retain concrete directory owner or prior-funded last-Arc cleanup.
//! Neither borrowed-reference drop nor numeric quote retires these owners.
//! These are default source-event rows, also in cfg(test). The typed test hook
//! runs outside Scan, after raw write and BEFORE the caller offset assignment.
//! Its facts copies/TLS/fault/destruction are diagnostic-sponsored, not paid here.
//! A hook panic does not execute this join's later default offset-update rows;
//! the full successful join is not an exact instrumented panic-prefix tariff.
//!
//! K/V/P use SourceControlQuote's helper_calls/visits/potential_bytes units and
//! checked total_work normalization. Ctl is source_norms::reverse_control split
//! into V and P: e + 2*s*(e+i). No unrelated SourceHelperKind is manufactured.
//! Shared norm rates remain scalar, not fabricated K/V/P. Exposed hash/std
//! helpers are opaque internally: no CPU, physical attempts, allocator capacity,
//! private scratch, RSS, erasure or close-success bound. Literal String backing
//! means content only. Panic work and concrete cleanup remain caller obligations.
//!
//! GeometryCandidate is cfg(test) only and is NOT described by these quotes.
//! Its still-unfunded rows include proof/Option propagation and refusal paths,
//! constructor/wrapper moves and retention, per-frame dispatch and borrows,
//! replacement numeric locals/control, altered field-selector occurrences,
//! wrapper finish/drop, and complete failure-prefix/outer publisher composition.
//! Existing bounded_local_envelope still selects append_exact with CHECKED row
//! arithmetic. Neither its meaning nor any active admission changes here.
use super::*;
use pllm_core::public_file::public_write_logical_quote_v1;
use std::{array::TryFromSliceError, convert::Infallible, iter::Enumerate,
    ops::ControlFlow, slice::ChunksExact};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::replicated_decoder::source) enum QuoteError { Bounds }
type Q<T> = Result<T, QuoteError>;
const DIAGNOSTIC_RETIREMENT_EVENTS_INCLUDED: bool = false;
type RS<T> = Result<T, String>;
type ZS = RS<Infallible>;
type FS<T> = ControlFlow<ZS, T>;
type RL<T> = Result<T, &'static str>;
type ZL = RL<Infallible>;
type FL<T> = ControlFlow<ZL, T>;

#[derive(Clone, Copy, Debug)]
pub(super) struct NormGeometry { pub(super) rows: usize, pub(super) columns: usize,
    pub(super) block_rows: usize }
#[derive(Clone, Copy, Debug)]
pub(super) struct ScanGeometry { pub(super) elements: usize,
    pub(super) matrix: Option<(usize, usize)>, pub(super) gamma: bool,
    pub(super) norm: Option<NormGeometry> }
#[derive(Clone, Copy, Debug)]
pub(super) struct FrameFacts { pub(super) offset: usize, pub(super) byte_len: usize }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Work { k: u64, v: u64, p: u64 }
impl Work {
    fn total(self) -> Q<u64> { sum([self.k, self.v, self.p]) }
    fn add(self, other: Self) -> Q<Self> {
        let result = Self { k: add(self.k, other.k)?, v: add(self.v, other.v)?,
            p: add(self.p, other.p)? };
        result.total()?;
        Ok(result)
    }
}

// Immutable fields: only these pure constructors can form a local/closed quote.
#[derive(Clone, Copy, Debug)]
pub(super) struct LocalQuote {
    work: Work,
    inline_peak_bytes: usize,
    returned_error_bytes: usize,
    append: Option<AppendFacts>,
}
#[derive(Clone, Copy, Debug)]
struct AppendFacts { encoded: usize, norm_work: u64 }
#[derive(Clone, Copy, Debug)]
pub(super) struct ClosedQuote {
    local: Work,
    writer: Work,
    delegated_work: u64,
    total_work: u64,
    inline_peak_bytes: usize,
    returned_error_bytes: usize,
}

impl LocalQuote {
    /// Local rows only; append still requires close_append's delegated terms.
    pub(super) fn local_work(&self) -> Q<u64> { self.work.total() }
    pub(super) fn inline_peak_bytes(&self) -> usize { self.inline_peak_bytes }
    pub(super) fn returned_error_bytes(&self) -> usize { self.returned_error_bytes }
}
impl ClosedQuote {
    /// Conditional logical number, never a paid debit or provenance token.
    pub(super) fn total_work(&self) -> u64 { self.total_work }
    pub(super) fn delegated_work(&self) -> u64 { self.delegated_work }
    pub(super) fn inline_peak_bytes(&self) -> usize { self.inline_peak_bytes }
    pub(super) fn returned_error_bytes(&self) -> usize { self.returned_error_bytes }
}

fn add(a: u64, b: u64) -> Q<u64> { a.checked_add(b).ok_or(QuoteError::Bounds) }
fn mul(a: u64, b: u64) -> Q<u64> { a.checked_mul(b).ok_or(QuoteError::Bounds) }
fn sum<const N: usize>(a: [u64; N]) -> Q<u64> {
    a.into_iter().try_fold(0, add)
}
fn num(n: usize) -> Q<u64> { u64::try_from(n).map_err(|_| QuoteError::Bounds) }
fn bytes<const N: usize>(a: [usize; N]) -> Q<usize> {
    a.into_iter().try_fold(0usize, |s, n| s.checked_add(n).ok_or(QuoteError::Bounds))
}
fn times(a: usize, b: usize) -> Q<usize> { a.checked_mul(b).ok_or(QuoteError::Bounds) }

// Append referent tariff only; argument/control/leaf rows remain separate.
// One occurrence is one source field read OR replacement, charged 2*width.
// `x = x.op(..)` therefore has two occurrences; reset has one. An opaque
// mutable SHA receiver conservatively has both a full read and full write;
// this is not a claim about SHA internals. Reserve one complete Scan lifetime
// (2*sizeof(Scan)) per frame, independently of these field occurrences.
fn append_state_potential(n: usize, closed: usize, matrix: bool, hash_calls: usize) -> Q<u64> {
    let plus = |a: u128, b: u128| a.checked_add(b).ok_or(QuoteError::Bounds);
    let product = |a: u128, b: u128| a.checked_mul(b).ok_or(QuoteError::Bounds);
    let width = |n: usize| n as u128;
    // Entry: retired read/write, offset read, elements guard read and possible
    // gamma-length guard read. Reserve both elements reads even without gamma:
    // conservative reached-source branch union, not an exact success trace.
    // Tail: offset read/write and retired write. Never charge whole Scan here.
    let fixed = plus(product(3, width(size_of::<bool>()))?,
        product(5, width(size_of::<usize>()))?)?;
    let hash = product(width(hash_calls), width(2 * size_of::<Sha256>()))?;
    // Lower and upper each read/replace; columns selector is Option<usize>.
    let mut word = plus(product(4, width(size_of::<i64>()))?, width(size_of::<Option<usize>>()))?;
    if matrix {
        word = plus(word, plus(product(2, width(size_of::<u64>()))?,
            product(2, width(size_of::<u128>()))?)?)?;
    }
    // row_l1: read/replace + row_sum read; energy: read/replace + row_sum
    // read; squared norm: read/replace + row_square_sum read; two resets.
    // Thus 5 u64 + 6 u128, not five equal-sized whole-state transitions.
    let closure = plus(product(5, width(size_of::<u64>()))?,
        product(6, width(size_of::<u128>()))?)?;
    let occurrences = plus(plus(fixed, hash)?, plus(product(width(n), word)?,
        product(width(closed), closure)?)?)?;
    let potential = product(2, plus(width(size_of::<Scan>()), occurrences)?)?;
    u64::try_from(potential).map_err(|_| QuoteError::Bounds)
}

macro_rules! pool {
    ($($t:ty),+ $(,)?) => { bytes([$(size_of::<$t>()),+])? };
}

#[cfg(test)]
#[path = "compact_publisher_header_predicate_quote.rs"]
mod header_predicate_quote;

#[cfg(test)]
#[path = "compact_publisher_frame_census.rs"]
pub(in crate::replicated_decoder::source) mod frame_census;

#[cfg(test)]
mod proven_full_frame_lane_quote {
    //! Partial K/V/P inventory, from an already yielded `(i, (raw, out))` to
    //! the end of `proven_word_effects!`, or the encoder's `return Err(i)`.
    //! The retrospective path/counts are caller facts, not proved by this quote.
    //! Requires the actual full-frame no-gamma/no-norm dispatch, valid geometry
    //! proof, bounded offset/index and synchronized row state. The proof and
    //! guards that establish these premises are not priced here.
    //!
    //! Excludes the covered lane/hash payload, field referent potential, scratch
    //! and iterator driver (including yielded binding slots). No per-word SHA,
    //! closure invocation/receipt/cleanup or frame handling. K prices exposed
    //! helper boundaries only; internals, constant-expression evaluation,
    //! compiler-generated overflow/panic paths and lowering are not priced.
    //! No admission or complete leaf bound.
    use super::*;

    #[derive(Clone, Copy)]
    enum Lane {
        Nonclosing,
        Closing,
        Nonfinite,
        OutOfRange,
    }

    fn reached(path: Lane, n: usize) -> Q<Work> {
        let mut r = Rows::default();
        // Fixed acquisition: from_le_bytes takes an array by value. The Call
        // slot is not a second referent read through the yielded `raw`.
        r.call(pool!([u8; 4], f32, f32), n)?;
        r.ctl(pool!(f32, f32, f32), 1, n)?; // value, constant scale factor, product
        r.call(pool!(f32, bool, bool), n)?; // is_finite
        r.ctl(pool!(bool, bool), 2, n)?; // negate, select short-circuit edge
        if !matches!(path, Lane::Nonfinite) {
            r.call(pool!(f32, f32, f32), n)?; // abs
            r.ctl(pool!(f32, bool, bool), 2, n)?; // limit operand, comparison and edge
        }
        if matches!(path, Lane::Nonfinite | Lane::OutOfRange) {
            // Construct the fill closure's Err from the index, then return.
            // No store or field visit for this lane, no receipt at `let fill`.
            r.ctl(pool!(usize, Result<(), usize>), 2, n)?;
            return Ok(r.work);
        }
        r.ctl(pool!(f32, i64), 1, n)?; // scaled as i64
        r.call(pool!(i64, [u8; 8], [u8; 8]), n)?; // to_le_bytes, received as word

        r.call(pool!(i64, i64, i64, i64), n)?; // lower.min(value)
        r.call(pool!(i64, i64, i64, i64), n)?; // upper.max(value)
        r.call(pool!(i64, u64, u64), n)?; // unsigned_abs
        r.ctl(pool!(u64, u64, u64), 1, n)?; // row_sum addition
        r.call(pool!(u64, u128, u128), n)?; // widen magnitude
        r.ctl(pool!(u128, u128, u128), 1, n)?; // square
        r.ctl(pool!(u128, u128, u128), 1, n)?; // row_square_sum addition

        // Operand/result slots of two adds and one remainder. No new lifetime
        // for the captured offset/columns or the driver's yielded index.
        r.ctl(pool!(usize, usize, usize), 1, n)?; // offset + i
        r.ctl(pool!(usize, usize, usize), 1, n)?; // + 1
        r.ctl(pool!(usize, usize, usize), 1, n)?; // % columns
        r.ctl(pool!(usize, usize, bool, bool), 2, n)?; // == 0 and branch

        // One visit for the word store plus four for field updates, not one
        // visit per read/write occurrence. Arithmetic and Call slots above
        // are distinct from the updates. No referent P or new backing here.
        r.work = r.work.add(Work { k: 0, v: mul(5, num(n)?)?, p: 0 })?;
        if matches!(path, Lane::Closing) {
            r.call(pool!(u64, u64, u64, u64), n)?; // row_l1.max(row_sum)
            r.call(pool!(u64, u128, u128), n)?; // widen row_sum into l1
            r.ctl(pool!(u128, u128, u128), 1, n)?; // l1 * l1
            r.ctl(pool!(u128, u128, u128), 1, n)?; // row_l1_squared_sum addition
            r.call(pool!(u128, u128, u128, u128), n)?; // row_squared_norm.max
            r.ctl(pool!(u64), 1, n)?; // row_sum reset literal + store
            r.ctl(pool!(u128), 1, n)?; // row_square_sum reset literal + store
            // Three updates, with the two reset visits already above.
            // The row_sum read for u128::from
            // has its value endpoint in Call; its referent is already covered.
            r.work = r.work.add(Work { k: 0, v: mul(3, num(n)?)?, p: 0 })?;
        }
        Ok(r.work)
    }

    // Counts only successful lanes and their subset of row closes. A failing
    // frame can use its successful prefix here and its one refusal separately.
    fn successes(n: usize, closes: usize) -> Q<Work> {
        let open = n.checked_sub(closes).ok_or(QuoteError::Bounds)?;
        reached(Lane::Nonclosing, open)?.add(reached(Lane::Closing, closes)?)
    }

    fn compact(s: &str) -> String { s.split_whitespace().collect() }

    #[test]
    fn source_pins_fixed_selection_expansion_and_effects() {
        let scan = include_str!("compact_publisher_scan.rs");
        let append = scan.split_once("fn append_proven(").unwrap().1;
        let fixed = append.split_once(
            "if bytes.len() == CHUNK * 4 && gamma.is_none() && norms.is_none() {"
        ).unwrap().1;
        let fill = fixed.split_once("let fill = ").unwrap().1.split_once("})();").unwrap().0;
        assert_eq!(compact(fill), compact(r#"
            (|| -> Result<(), usize> {
                for (i, (raw, out)) in lanes.iter().zip(encoded.iter_mut()).enumerate() {
                    let value = super::encode_q18_fixed_word!(*raw, i);
                    let word = value.to_le_bytes();
                    *out = word;
                    proven_word_effects!(scan, value, offset, i, columns);
                }
                Ok(())
        "#));

        let source = include_str!("../source.rs");
        let emitter = source.split_once("macro_rules! emit_q18_word_paths {").unwrap().1
            .split_once("// Success is a word").unwrap().0;
        let capture = compact(r#"
            let $value:ident = f32::from_le_bytes($($acquire:tt)*);
            $($numeric:tt)*
        "#);
        assert!(compact(emitter).contains(capture.as_str()));
        assert_eq!(compact(emitter.split_once("#[cfg(test)]").unwrap().1), compact(r#"
            macro_rules! $fixed {
                ($d $raw:expr, $rd $range:expr) => {
                    {
                        let $value = f32::from_le_bytes($d $raw);
                        $($numeric)*
                    }
                };
            }
            };
            }
        "#));
        let template = source.split_once("emit_q18_word_paths! { encode_q18_fixed_word;")
            .unwrap().1.split_once("#[cfg(test)]").unwrap().0;
        assert_eq!(compact(template), compact(r#"
            macro_rules! encode_q18_word {
                ($raw:expr, $width:expr, $range:expr) => {
                    {
                        let value = f32::from_le_bytes($raw.try_into().map_err(|_| $width)?);
                        let scaled = value * ONE as f32;
                        if !scaled.is_finite() || scaled.abs() > (1u64 << 40) as f32 {
                            return Err($range);
                        }
                        scaled as i64
                    }
                };
            }
            }
        "#));

        let effects = scan.split_once("macro_rules! proven_word_effects {").unwrap().1
            .split_once("#[cfg(test)]").unwrap().0;
        assert_eq!(compact(effects), compact(r#"
            ($scan:ident, $value:ident, $offset:ident, $i:ident, $columns:ident) => {{
                $scan.lower = $scan.lower.min($value);
                $scan.upper = $scan.upper.max($value);
                let magnitude = $value.unsigned_abs();
                $scan.row_sum += magnitude;
                let magnitude = u128::from(magnitude);
                $scan.row_square_sum += magnitude * magnitude;
                if ($offset + $i + 1) % $columns == 0 {
                    $scan.row_l1 = $scan.row_l1.max($scan.row_sum);
                    let l1 = u128::from($scan.row_sum);
                    $scan.row_l1_squared_sum += l1 * l1;
                    $scan.row_squared_norm = $scan.row_squared_norm.max($scan.row_square_sum);
                    $scan.row_sum = 0;
                    $scan.row_square_sum = 0;
                }
            }};
            }
        "#));
    }

    #[test]
    fn independent_path_rates_and_checked_composition() {
        // Independent scalar inventory in u128. For a Call, P = 2*extent;
        // for one/two control events, P = 4/6*extent respectively.
        let u = size_of::<usize>() as u128;
        let err = size_of::<Result<(), usize>>() as u128;
        let finite = 2 * (12 + 6) + 4 * 12 + 6 * 2;
        let abs_and_range = 2 * 12 + 6 * 6;
        let refusal = 6 * (u + err);
        let pass = finite + abs_and_range + 4 * 12
            + 2 * (24 + 32 + 32 + 24 + 40)
            + 4 * (24 + 48 + 48 + 3 * 3 * u) + 6 * (2 * u + 2);
        let close = 2 * (32 + 40 + 64) + 4 * (48 + 48 + 8 + 16);
        let rates = [
            (Lane::Nonfinite, 2, 5, finite + refusal),
            (Lane::OutOfRange, 3, 7, finite + abs_and_range + refusal),
            (Lane::Nonclosing, 8, 19, pass),
            (Lane::Closing, 11, 26, pass + close),
        ];
        for (path, k, v, p) in rates {
            for n in [0, 1, 9] {
                let w = reached(path, n).unwrap();
                assert_eq!([w.k, w.v, w.p].map(u128::from),
                    [k, v, p].map(|rate| rate * n as u128));
            }
        }

        // Prior eligible success cadence only, not a new model census or
        // an addition to any subtotal computed under the old pool convention.
        let n = 471_941_120;
        let d = 431_488;
        assert_eq!(n, 115_220 * CHUNK);
        let w = successes(n, d).unwrap();
        let open = (n - d) as u128;
        let d = d as u128;
        assert_eq!([w.k, w.v, w.p].map(u128::from),
            [8 * open + 11 * d, 19 * open + 26 * d, pass * open + (pass + close) * d]);
        assert_eq!(successes(0, 1), Err(QuoteError::Bounds));
        // Use the first count whose combined nonclosing K+V+P cannot fit,
        // even though its components still fit individually.
        if let Ok(n) = usize::try_from(u128::from(u64::MAX) / (8 + 19 + pass) + 1) {
            assert_eq!(successes(n, 0), Err(QuoteError::Bounds));
        }
    }
}

// Infer the exact selected items, never a function-pointer cast or a copied
// anonymous callback. Numeric statements remain the shared emitter's property;
// this witnesses only its append_exact and named fixed mapper call endpoints.
fn bounded_norm_items<F, M>(append: F, mapper: M) -> Q<usize>
where
    F: for<'s, 'v> FnOnce(&'s mut source_norms::BlockScan, usize, &'v [i64]) -> Result<(), Error>,
    M: FnOnce(Error) -> Error,
{
    bytes([times(3, std::mem::size_of_val(&append))?, times(3, std::mem::size_of_val(&mapper))?])
}

/// Nonallocating exact-leaf local composition. Numeric scanner and write rows
/// reuse the actual typed literal emitter; ordinary norm construction tariffs
/// are excluded and replaced by the exact owner envelope. Missing imports still
/// block AppendAdmission at the outer fixed contract join.
pub(in crate::replicated_decoder::source) fn bounded_local_envelope(elements: usize,
    columns: Option<usize>, gamma: bool, offset: usize, byte_len: usize,
    norm: Option<(usize, usize, usize)>, first: bool, last: bool) -> Q<(u64, usize)>
{
    if columns == Some(0) { return Err(QuoteError::Bounds); }
    let matrix = match columns { Some(c) => Some((elements / c, c)), None => None };
    let geometry = ScanGeometry { elements, matrix, gamma, norm: None };
    let payload = close_append(quote_append_typed(&geometry, FrameFacts { offset, byte_len })?)?;
    let mut work = payload.total_work;
    let mut inline = payload.inline_peak_bytes;
    if first {
        let construct = quote_new_typed(&geometry)?;
        work = add(work, construct.local_work()?)?;
        inline = bytes([inline, construct.inline_peak_bytes])?;
    }
    if last {
        let finish = quote_finish_typed(&geometry)?;
        work = add(work, finish.local_work()?)?;
        inline = bytes([inline, finish.inline_peak_bytes])?;
    }
    if let Some((rows, columns, block_rows)) = norm {
        let exact = source_norms::BlockScan::exact_work_envelope(rows, columns, block_rows,
            offset, byte_len / 4, first, last).map_err(|_| QuoteError::Bounds)?;
        let mut bridge = Rows::default();
        let selected_items = bounded_norm_items(source_norms::BlockScan::append_exact,
            compact_norm_error_typed)?;
        // Item expression/argument/consumed-self slots. Invocation, argument,
        // result and mapper controls are already owned by the rows below and
        // the source recipe; zero-sized item values do not erase those rows.
        bridge.ctl(selected_items, 0, 1)?;
        bridge.ctl(pool!(Option<&mut &mut source_norms::BlockScan>,
            &mut &mut source_norms::BlockScan, usize), 2, byte_len / 4)?;
        bridge.call(pool!(&i64, &i64, &[i64], &[i64]), byte_len / 4)?;
        bridge.mapper_typed::<Error>(0, byte_len / 4)?;
        work = sum([work, exact.0, bridge.work.total()?])?;
        inline = bytes([inline, exact.1, bridge.peak])?;
    }
    Ok((work, inline))
}
// S is a conservative simultaneous union of reused pools, never n times a
// loop pool. Call-owned args/formal/received results are excluded from Ctl.
#[derive(Default)]
struct Rows { work: Work, peak: usize }
impl Rows {
    fn ctl(&mut self, extent: usize, events: usize, instances: usize) -> Q<()> {
        let work = Work { k: 0, v: mul(num(events)?, num(instances)?)?,
            p: mul(mul(2, num(extent)?)?,
                mul(num(events.checked_add(1).ok_or(QuoteError::Bounds)?)?, num(instances)?)?)? };
        self.work = self.work.add(work)?;
        if instances != 0 { self.peak = bytes([self.peak, extent])?; }
        Ok(())
    }
    // A variable-event pool with one lifetime (driver, Scan referent).
    fn live(&mut self, extent: usize, events: usize) -> Q<()> { self.ctl(extent, events, 1) }
    fn call(&mut self, extent: usize, count: usize) -> Q<()> {
        self.work = self.work.add(Work { k: num(count)?, v: 0,
            p: mul(mul(2, num(extent)?)?, num(count)?)? })?;
        if count != 0 { self.peak = bytes([self.peak, extent])?; }
        Ok(())
    }
    fn payload(&mut self, n: usize) -> Q<()> {
        self.work = self.work.add(Work { p: num(n)?, ..Work::default() })?;
        Ok(())
    }
    fn mapper<E>(&mut self, length: usize, propagations: usize) -> Q<()> {
        let m = pool!(E, &'static str, String, String, &mut String);
        self.live(m, 6)?;
        self.work = self.work.add(Work { k: 3, ..Work::default() })?;
        self.payload(times(2, length)?)?;
        self.peak = bytes([self.peak, length])?;
        self.ctl(pool!(RS<()>, FS<()>, ZS), 3, propagations)
    }
    fn mapper_typed<E>(&mut self, _: usize, propagations: usize) -> Q<()> {
        // Fixed named item: zero capture/expression/FnOnce-self bytes; moved
        // argument tuple, formal binding, fixed return/receipt and disposal.
        self.live(pool!((E,), (E,), E, Error, Error), 4)?;
        // Adapter is reached per value; fixed bridge itself runs at most once
        // in this ordered failure-prefix union. No inherited String tariff.
        self.work = self.work.add(Work { k: add(num(propagations)?, 1)?, ..Work::default() })?;
        self.ctl(pool!(RE<()>, FE<()>, ZE), 3, propagations)
    }
    fn terminal_typed(&mut self) -> Q<()> {
        self.live(pool!(Error, Error), 2)
    }
    fn finish_callback<T>(&mut self, count: usize) -> Q<()> {
        // Option::map's actual scalar argument, distinct formal usize (ignored
        // by `_`), formal scalar return and received scalar return. Outer Call
        // owns Option inputs/results; Summary owns its fields. The three &Scan
        // captures and Scan referent reads stay in finish's existing live pool.
        // Four named transitions: invoke/transfer, ignore argument, captured
        // field selection, return/receive. This frozen whole-pool Ctl owns the
        // callback endpoints, so invocation adds K only, not another Call pool.
        // Repeated u128 callbacks each pay work; their transient S pool reuses.
        self.ctl(pool!(usize, usize, T, T), 4, count)?;
        self.work = self.work.add(Work { k: num(count)?, ..Work::default() })?;
        Ok(())
    }
    fn terminal(&mut self) -> Q<()> {
        // Results/residuals belong to their row; String creation/receive/drop
        // and selected literal belong here. One local failure, never n failures.
        self.live(pool!(&'static str, String, String, &mut String), 4)?;
        self.work = self.work.add(Work { k: 2, ..Work::default() })?;
        self.payload(times(2, local_error_len())?)?;
        self.peak = bytes([self.peak, local_error_len()])?;
        Ok(())
    }
    fn quote(self, append: Option<AppendFacts>, error: usize) -> Q<LocalQuote> {
        self.work.total()?;
        Ok(LocalQuote { work: self.work, inline_peak_bytes: self.peak,
            returned_error_bytes: error, append })
    }
}

fn local_error_len() -> usize {
    ["invalid compact source scan shape", "retired compact source scan",
        "invalid ordered replicated source frame", "invalid float32 source word",
        "replicated Q18 source range", "public row bound overflow",
        "public row square bound overflow", "public row energy overflow",
        "incomplete compact source scan"].into_iter().map(str::len).max().unwrap_or(0)
}
fn writer_error_len() -> usize {
    ["public snapshot writer is closed", "public snapshot chunk exceeds bounds",
        "public snapshot write failed"].into_iter().map(str::len).max().unwrap_or(0)
}
fn norm_error_len() -> usize {
    ["PUMA truncation rejected: Bounds", "PUMA truncation rejected: Allocation",
        "PUMA truncation rejected: Binding", "PUMA truncation rejected: Role",
        "PUMA truncation rejected: Phase", "PUMA truncation rejected: Shape",
        "PUMA truncation rejected: Entropy", "PUMA truncation rejected: Retired"]
        .into_iter().map(str::len).max().unwrap_or(0)
}

fn validate(g: &ScanGeometry) -> Q<()> {
    if g.elements == 0 { return Err(QuoteError::Bounds); }
    if let Some((r, c)) = g.matrix {
        if r == 0 || c == 0 || times(r, c)? != g.elements { return Err(QuoteError::Bounds); }
    }
    if let Some(n) = g.norm {
        if n.rows == 0 || n.columns == 0 || n.block_rows == 0
            || times(n.rows, n.columns)? != g.elements {
            return Err(QuoteError::Bounds);
        }
        times(n.block_rows, n.columns)?;
        source_norms::BlockScan::payload_bytes(n.rows, n.columns, n.block_rows)
            .map_err(|_| QuoteError::Bounds)?;
    }
    Ok(())
}

fn fixed_error_len() -> usize { 0 }

// Existing row machinery, actual specialization ABI sizes. No guessed subtraction
// from legacy totals; numeric loops, norms and failure candidates stay shared.
macro_rules! emit_scan_quotes {
    ($new:ident, $append:ident, $finish:ident, $result:ident, $flow:ident, $residual:ty,
     $literal_result:ident, $literal_flow:ident, $literal_residual:ty, $literal:ty,
     $mapper:ident, $terminal:ident, $local_len:ident, $writer_len:ident, $norm_len:ident,
     frame_digest = $frame_digest:literal) => {
pub(super) fn $new(g: &ScanGeometry) -> Q<LocalQuote> {
    validate(g)?;
    let mut rows = Rows::default();
    rows.live(pool!(usize, Option<usize>, bool, Scan, $result<Scan>, $result<Scan>), 4)?;
    // is_some_and predicate: capture &elements, sending c, formal c, zero-test
    // bool, remainder-test bool, formal predicate bool, received predicate bool.
    // The original new-pool usize is elements, NOT callback c. Its bool is the
    // enclosing complete shape guard, NOT either predicate return endpoint.
    // Five named transitions: invoke/transfer, zero test, remainder/nonzero test,
    // short-circuit selection, return/receive. Reserve the branch union even for
    // columns=None. Ctl owns all endpoints; add one invocation K, no second Call.
    rows.live(pool!(&usize, usize, usize, bool, bool, bool, bool), 5)?;
    rows.work = rows.work.add(Work { k: 1, ..Work::default() })?;
    rows.call(pool!(Sha256, Sha256), 1)?; // new formal/received SHA move shells
    rows.$terminal()?;
    rows.quote(None, $local_len())
}

pub(super) fn $append(g: &ScanGeometry, f: FrameFacts) -> Q<LocalQuote> {
    validate(g)?;
    if f.byte_len == 0 || f.byte_len > times(CHUNK, 4)? || f.byte_len % 4 != 0 {
        return Err(QuoteError::Bounds);
    }
    let n = f.byte_len / 4;
    let end = f.offset.checked_add(n).ok_or(QuoteError::Bounds)?;
    if f.offset > g.elements || end > g.elements { return Err(QuoteError::Bounds); }
    let d = match g.matrix { None => 0, Some((_, c)) =>
        (end / c).checked_sub(f.offset / c).ok_or(QuoteError::Bounds)? };
    let mut rows = Rows::default();
    // Entry six events, tail five. Writer mapped propagation belongs to T, not
    // here. Guard as_ref and checked-end closure have their actual slots.
    rows.live(pool!(&mut Scan, usize, &[u8], &mut PublicFileWriter,
        Option<&mut [i64]>, Option<&mut source_norms::BlockScan>, bool,
        Option<usize>, usize, usize, $result<()>, $result<()>,
        Option<&&mut [i64]>, &&mut [i64], &Scan, &[u8]), 11)?;
    // Full array temporary + Zeroizing move shell, not an 8n tail allocation.
    rows.live(pool!([u8; ENCODED_BYTES], Zeroizing<[u8; ENCODED_BYTES]>), 2)?;
    rows.payload(times(2, ENCODED_BYTES)?)?; // full zero init and actual drop
    // Full temporary/live move shells above own the Zeroizing construction
    // endpoints; do not add their arrays again as a generic Call pool.
    rows.work = rows.work.add(Work { k: 1, ..Work::default() })?;
    rows.call(pool!(&mut Zeroizing<[u8; ENCODED_BYTES]>), 1)?; // drop boundary
    let driver_events = bytes([1, n.checked_add(1).ok_or(QuoteError::Bounds)?, n, 1])?;
    rows.live(pool!(Enumerate<ChunksExact<'_, u8>>, Option<(usize, &[u8])>,
        (usize, &[u8]), usize, &[u8]), driver_events)?;
    rows.ctl(pool!(i64, [u8; 8], usize, usize, Option<usize>, &mut [u8],
        bool, $flow<i64>, $residual), 9, n)?;
    // Encode leaf: formal input/return and caller received return owned by Call.
    rows.call(pool!(&[u8], $result<i64>, $result<i64>), n)?;
    rows.ctl(pool!([u8; 4], TryFromSliceError,
        Result<[u8; 4], TryFromSliceError>, $literal_result<[u8; 4]>, $literal_flow<[u8; 4]>, $literal_residual,
        f32, f32, bool, i64), 8, n)?;
    rows.payload(times(4, n)?)?; // original F32 read; no original reread
    rows.payload(times(16, n)?)?; // word copy read + encoded write
     let hash_calls = if $frame_digest {
         // Price the additional length lookup, range/view construction and
         // indexing separately from the writer's existing slice expression.
         rows.call(pool!(&[u8], usize, usize), 1)?;
         rows.call(pool!(&Zeroizing<[u8; ENCODED_BYTES]>, &[u8; ENCODED_BYTES],
             &[u8; ENCODED_BYTES]), 1)?;
         rows.ctl(pool!(usize, usize, usize, std::ops::RangeTo<usize>, &[u8]), 4, 1)?;
         rows.call(pool!(&[u8], std::ops::RangeTo<usize>, &[u8], &[u8]), 1)?;
         rows.call(pool!(&mut Sha256, &[u8], (), ()), 1)?;
         1
     } else {
         rows.call(pool!(&mut Sha256, [u8; 8], (), ()), n)?;
         n
     };
    rows.payload(times(8, n)?)?; // SHA exposed input read
    if g.gamma {
        rows.ctl(pool!(Option<&mut &mut [i64]>, &mut &mut [i64], usize, i64), 1, n)?;
        rows.payload(times(8, n)?)?;
    }
    if g.norm.is_some() {
        // Shared callee owns received Result<(),Error> and body invocation.
        rows.ctl(pool!(Option<&mut &mut source_norms::BlockScan>,
            &mut &mut source_norms::BlockScan, usize), 2, n)?;
        rows.call(pool!(&i64, &i64, &[i64], &[i64]), n)?; // from_ref endpoints
        rows.$mapper::<pllm_core::puma::Error>($norm_len(), n)?;
    }
    if g.matrix.is_some() {
        rows.ctl(pool!(u64, u64, u128, u128, Option<u64>, Option<u128>,
            $literal_result<u64>, $literal_result<u128>, $literal_flow<u64>, $literal_flow<u128>, $literal_residual, usize, bool), 3, n)?;
        rows.ctl(pool!(u64, u128, u128, Option<u128>, $literal_result<u128>, $literal_flow<u128>,
            $literal_residual, $literal), 5, d)?;
    }
     // Bounds and column selector visit per word; SHA receiver visits per call.
    // One complete Scan lifetime still contributes to both potential and peak.
     let state_events = bytes([5, times(3, n)?, hash_calls,
        if g.matrix.is_some() { times(2, n)? } else { 0 }, times(5, d)?])?;
    rows.work = rows.work.add(Work { k: 0, v: num(state_events)?,
         p: append_state_potential(n, d, g.matrix.is_some(), hash_calls)? })?;
    rows.peak = bytes([rows.peak, size_of::<Scan>()])?;
    rows.$mapper::<PublicWriteError>($writer_len(), 1)?;
    rows.$terminal()?;
    let norm_work = match g.norm {
        Some(norm) => norm_envelope(norm, g.elements, f.offset, n)?.work,
        None => 0,
    };
    let error = $local_len().max($writer_len())
        .max(if g.norm.is_some() { $norm_len() } else { 0 });
    rows.quote(Some(AppendFacts { encoded: times(8, n)?, norm_work }), error)
}

pub(super) fn $finish(g: &ScanGeometry) -> Q<LocalQuote> {
    validate(g)?;
    let mut rows = Rows::default();
    // Three actual map captures (&Scan), not zero-sized mapper function items.
    // Option output slots move to Call pools; three distinct closure captures
    // stay here (not again in those calls).
    rows.live(pool!(Scan, Summary, $result<Summary>, $result<Summary>,
        &Scan, &Scan, &Scan, bool), 6)?;
    rows.call(pool!(Sha256, sha2::digest::Output<Sha256>,
        sha2::digest::Output<Sha256>), 1)?;
    rows.call(pool!(sha2::digest::Output<Sha256>, [u8; 32], [u8; 32]), 1)?;
    rows.payload(64)?; // digest read/copy
    rows.call(pool!(Option<usize>, Option<u64>, Option<u64>), 1)?;
    rows.call(pool!(Option<usize>, Option<u128>, Option<u128>), 2)?;
    rows.finish_callback::<u64>(1)?;
    rows.finish_callback::<u128>(2)?;
    rows.$terminal()?;
    rows.quote(None, $local_len())
}
    };
}
emit_scan_quotes!(quote_new, quote_append, quote_finish, RS, FS, ZS, RL, FL, ZL,
     &'static str, mapper, terminal, local_error_len, writer_error_len, norm_error_len, frame_digest = true);
emit_scan_quotes!(quote_new_typed, quote_append_typed, quote_finish_typed, RE, FE, ZE,
    RE, FE, ZE, Error, mapper_typed, terminal_typed,
     fixed_error_len, fixed_error_len, fixed_error_len, frame_digest = false);

pub(super) fn close_append(q: LocalQuote) -> Q<ClosedQuote> {
    let facts = q.append.ok_or(QuoteError::Bounds)?;
    // Exactly one core writer delegate. Typed receipt/drop owned by core; no
    // legacy writer Call or duplicate typed Result slot in scanner rows.
    let core = public_write_logical_quote_v1(facts.encoded).ok_or(QuoteError::Bounds)?;
    let writer = Work { k: core.helper_calls, v: core.visits, p: core.potential_bytes };
    let total_work = sum([q.work.total()?, writer.total()?, facts.norm_work])?;
    Ok(ClosedQuote { local: q.work, writer, delegated_work: facts.norm_work, total_work,
        inline_peak_bytes: bytes([q.inline_peak_bytes, core.control_bytes])?,
        returned_error_bytes: q.returned_error_bytes })
}

type RE<T> = Result<T, pllm_core::puma::Error>;
type ZE = RE<Infallible>;
type FE<T> = ControlFlow<ZE, T>;

/// Layout-only witness, not a fee or authority.
///
/// PAYLOAD_STEP_LAYOUTS infers G/R from the same const factories used at append's
/// inline-const map sites, and A from the actual String-instantiated allocation
/// function item, not a pointer or replacement closure. Metadata construction
/// runs only in const evaluation; no runtime witness or callback adapter is added.
/// Any later production query must use that constant and be prepaid separately.
/// The bounds check argument/return types; they do not authenticate source sites.
/// Current allocation uses argument-position impl Display: its String parameter
/// must be inferred, not supplied through an unsupported explicit turbofish.
#[derive(Clone, Copy, Debug)]
pub(super) struct PayloadStepLayouts { gamma: usize, allocation: usize, raw: usize }

impl PayloadStepLayouts {
    pub(super) const fn inferred<G, A, R>(_: &G, _: &A, _: &R) -> Self
    where
        G: for<'a> FnOnce(&'a mut Zeroizing<Vec<i64>>) -> &'a mut [i64],
        A: FnOnce(String) -> pllm_core::puma::Error,
        R: FnOnce(PublicWriteError) -> pllm_core::puma::Error,
    {
        Self { gamma: size_of::<G>(), allocation: size_of::<A>(), raw: size_of::<R>() }
    }
}

pub(super) const PAYLOAD_STEP_LAYOUTS: PayloadStepLayouts = {
    let (gamma, allocation, raw) =
        super::super::compact_publisher::payload_step_callbacks();
    PayloadStepLayouts::inferred(&gamma, &allocation, &raw)
};

/// Inactive conditional common-payload join, stopping before final-frame work.
/// No physical coexistence, close success, cleanup completion, or paid fee claim.
/// Missing scan/encoded/raw owner selects Binding; scanner String, raw
/// Closed/Bounds/Io, and checked offset failure select Bounds. Scanner success
/// followed by raw failure leaves scan/encoded advanced and collection offset
/// uncommitted: retry is invalid. Retain original root/source/lease, actual gamma
/// capacity, BlockScan hull+metadata, both writers, earlier records/snapshots and
/// directory through error/unwind. Enclosing CollectorAttempt/publisher failure
/// retirement, map clearing and eventual retained-owner cleanup remain outside;
/// core already owns failed Pending retirement. Outer native formatting is outside.
#[derive(Clone, Copy, Debug)]
pub(super) struct PayloadStepQuote {
    caller: Work,
    scanner: ClosedQuote,
    raw: Work,
    total_work: u64,
    inline_peak_bytes: usize,
    transient_scanner_string_bytes: usize,
}
impl PayloadStepQuote {
    pub(super) fn total_work(&self) -> u64 { self.total_work }
    pub(super) fn inline_peak_bytes(&self) -> usize { self.inline_peak_bytes }
    pub(super) fn transient_scanner_string_bytes(&self) -> usize {
        self.transient_scanner_string_bytes
    }
    /// Final compiler Error contains no owned String; scanner String was consumed.
    pub(super) fn returned_error_bytes(&self) -> usize { 0 }
}

// Source-row / endpoint table for compact_publisher.rs's common append payload:
//
// 1 scan selection: payload_select::<Scan> below.
// 2 encoded writer selection: payload_select::<PublicFileWriter> below.
// 3 gamma: field read/borrow; as_mut; map dispatch; FnOnce transfer; deref;
//   as_mut_slice; return/receive. Three G lifetimes: expression, map formal,
//   FnOnce self. Tuples are sent/received FnOnce args; `v` is body binding.
//   Deref actual/formal receivers and formal/received Vec views, as_mut_slice
//   receiver, formal/received slice and map's
//   formal/received Option are distinct initialized endpoints. No backing copy.
// 4 norm: field read/borrow and as_mut return/receive. Only caller preparation;
//   scan formal/received norm, gamma, offset, bytes, writer and self stay delegated.
// 5 allocation: map dispatch; FnOnce transfer; ignore/drop formal String;
//   return/receive Error. A has expression/map-formal/FnOnce-self lifetimes.
//   Sent/received FnOnce tuples and allocation's formal String are distinct moves.
//   allocation ignores Display input: no formatting, native, or String allocation.
// 6 raw selection then map dispatch; FnOnce transfer; ignore raw error;
//   return/receive Error. Same three R lifetimes, sent/received tuples and binding.
//   Core owns write arguments, received typed result, Pending and error retirement.
//   Caller owns only mapper's moved argument and its trivial ignored disposal.
// 7 offset field read, slice len, divide, checked add, ok_or, ?, field
//   commit. Field accesses are usize referents, not whole Collection or &mut shells.
//
// Gamma/raw mapper expressions are inline const factory results. Their factories
// each own one lexical callback; witness tuple and layout inference are const-only.
// No runtime factory/tuple/metadata-reference endpoint belongs in these rows.
// Allocation remains the direct String-instantiated function item at map_err.
//
// Selection expands into field read/borrow, as_mut Call, ok_or Call, then branch/
// residual-transfer/return. Each Call owns formal+received outputs; propagation
// owns ControlFlow, residual and final Error endpoints, NOT another Result.
// All error alternatives are branch unions, not claims all execute together.
fn payload_select<T>(rows: &mut Rows) -> Q<()> {
    rows.live(pool!(Option<T>, &mut Option<T>), 2)?; // field read, borrow
    rows.call(pool!(&mut Option<T>, Option<&mut T>, Option<&mut T>), 1)?;
    rows.call(pool!(Option<&mut T>, pllm_core::puma::Error, pllm_core::puma::Error,
        RE<&mut T>, RE<&mut T>), 1)?; // ok_or receiver/error/return/receive
    payload_propagate::<&mut T>(rows)
}

fn payload_propagate<T>(rows: &mut Rows) -> Q<()> {
    // branch(), residual extraction/transport, enclosing error return. Distinct
    // residual formal/received occurrences; final Error formal/received moves.
    rows.live(pool!(FE<T>, ZE, ZE, pllm_core::puma::Error,
        pllm_core::puma::Error), 3)
}

fn payload_mapper<E>(rows: &mut Rows, mapper: usize, disposal: usize) -> Q<()> {
    // map_err owns mapper expression, formal mapper, consuming FnOnce receiver.
    // Original input Result and its cleanup endpoints stay with scanner/core.
    rows.live(bytes([mapper, mapper, mapper, pool!((E,), (E,), E,
        pllm_core::puma::Error, pllm_core::puma::Error, RE<()>, RE<()>), disposal])?, 4)?;
    rows.work = rows.work.add(Work { k: 2, ..Work::default() })?; // map_err, FnOnce
    payload_propagate::<()>(rows)
}

fn payload_caller(layouts: PayloadStepLayouts) -> Q<Rows> {
    payload_caller_prefix(layouts, 0)
}

// 0 = complete caller; 1/2/3 stop at missing scan/encoded/raw respectively.
// Same rows as the reviewed caller, truncated before the first unreached body.
fn payload_caller_prefix(layouts: PayloadStepLayouts, missing: u8) -> Q<Rows> {
    payload_caller_specialized(layouts, missing, false)
}

fn payload_caller_specialized(layouts: PayloadStepLayouts, missing: u8, typed: bool) -> Q<Rows> {
    let mut rows = Rows::default();
    payload_select::<Scan>(&mut rows)?; // 1
    if missing == 1 { return Ok(rows); }
    payload_select::<PublicFileWriter>(&mut rows)?; // 2
    if missing == 2 { return Ok(rows); }
    // 3: reserve absent/present union even when geometry.gamma is false.
    let gamma = bytes([layouts.gamma, layouts.gamma, layouts.gamma,
        pool!(Option<Zeroizing<Vec<i64>>>, &mut Option<Zeroizing<Vec<i64>>>,
            &mut Option<Zeroizing<Vec<i64>>>,
            Option<&mut Zeroizing<Vec<i64>>>, Option<&mut Zeroizing<Vec<i64>>>,
            Option<&mut Zeroizing<Vec<i64>>>,
            (&mut Zeroizing<Vec<i64>>,), (&mut Zeroizing<Vec<i64>>,),
            &mut Zeroizing<Vec<i64>>, &mut Zeroizing<Vec<i64>>, &mut Zeroizing<Vec<i64>>,
            &mut Vec<i64>, &mut Vec<i64>, &mut Vec<i64>, &mut [i64], &mut [i64],
            Option<&mut [i64]>, Option<&mut [i64]>)])?;
    rows.live(gamma, 7)?;
    rows.work = rows.work.add(Work { k: 5, ..Work::default() })?;
    // 4: source field read + mutable borrow, followed by as_mut endpoints.
    rows.live(pool!(Option<source_norms::BlockScan>,
        &mut Option<source_norms::BlockScan>), 2)?;
    rows.call(pool!(&mut Option<source_norms::BlockScan>,
        Option<&mut source_norms::BlockScan>, Option<&mut source_norms::BlockScan>), 1)?;
    // 5: no second String content bound or terminal String construction here.
    if typed {
        // Actual typed append has direct `?`, no allocation mapper at this site.
        payload_propagate::<()>(&mut rows)?;
    } else {
        payload_mapper::<String>(&mut rows, layouts.allocation, size_of::<&mut String>())?;
        rows.work = rows.work.add(Work { k: 1, ..Work::default() })?; // ignored String drop
    }
    // 6: core already owns typed Result and writer retirement.
    payload_select::<PublicFileWriter>(&mut rows)?;
    if missing == 3 { return Ok(rows); }
    payload_mapper::<PublicWriteError>(&mut rows, layouts.raw, 0)?;
    // 7: state.offset read and final field write, with distinct scalar lifetimes.
    rows.live(pool!(usize, usize), 2)?;
    rows.call(pool!(&[u8], usize, usize), 1)?; // len receiver/return/receive
    rows.live(pool!(usize, usize, usize), 1)?; // dividend, divisor, quotient
    rows.call(pool!(usize, usize, Option<usize>, Option<usize>), 1)?;
    rows.call(pool!(Option<usize>, pllm_core::puma::Error, pllm_core::puma::Error,
        RE<usize>, RE<usize>), 1)?;
    payload_propagate::<usize>(&mut rows)?;
    Ok(rows)
}

pub(super) fn transaction_missing_payload_prefix(
    geometry: &ScanGeometry, frame: FrameFacts, missing: u8,
) -> Q<(u64, usize, usize)> {
    transaction_missing_payload_prefix_specialized(geometry, frame, missing, false)
}

pub(super) fn transaction_missing_payload_prefix_specialized(
    geometry: &ScanGeometry, frame: FrameFacts, missing: u8, typed: bool,
) -> Q<(u64, usize, usize)> {
    if !(1..=3).contains(&missing) { return Err(QuoteError::Bounds); }
    let caller = payload_caller_specialized(PAYLOAD_STEP_LAYOUTS, missing, typed)?;
    if missing != 3 { return Ok((caller.work.total()?, caller.peak, 0)); }
    // Raw selection is reached only after scanner success. Its conservative
    // failure union remains intact, but there is no raw write/offset body here.
    let scanner = close_append(if typed { quote_append_typed(geometry, frame)? }
        else { quote_append(geometry, frame)? })?;
    Ok((add(caller.work.total()?, scanner.total_work())?,
        bytes([caller.peak, scanner.inline_peak_bytes()])?, scanner.returned_error_bytes()))
}

/// Conditional on exact original-site inferred layouts and existing scanner
/// geometry/owner premises. PAYLOAD_STEP_LAYOUTS binds actual callback items,
/// but supplies no paid caller or complete publisher fee.
pub(super) fn quote_payload_step(
    geometry: &ScanGeometry, frame: FrameFacts, layouts: PayloadStepLayouts,
) -> Q<PayloadStepQuote> {
    quote_payload_step_specialized(geometry, frame, layouts, false)
}

pub(super) fn quote_payload_step_typed(
    geometry: &ScanGeometry, frame: FrameFacts,
) -> Q<PayloadStepQuote> {
    quote_payload_step_specialized(geometry, frame, PAYLOAD_STEP_LAYOUTS, true)
}

#[cfg(test)]
#[derive(Debug, Default)]
pub(in crate::replicated_decoder) struct ScanEstimate {
    pub values: usize,
    pub frames: usize,
    pub local_scan_work: u64,
    pub block_norm_work: u64,
    pub writer_work: u64,
    pub total_work: u64,
}

#[cfg(test)]
impl ScanEstimate {
    pub(in crate::replicated_decoder::source) fn count_tensor(
        &mut self, elements: usize, columns: Option<usize>, gamma: bool,
        norm: Option<(usize, usize, usize)>,
    ) {
        let g = ScanGeometry {
            elements, gamma, matrix: columns.map(|c| (elements / c, c)),
            norm: norm.map(|(rows, columns, block_rows)| NormGeometry { rows, columns, block_rows }),
        };
        self.values += elements;
        self.total_work += quote_new(&g).unwrap().local_work().unwrap();
        for offset in (0..elements).step_by(CHUNK) {
            let frame = FrameFacts { offset, byte_len: (elements - offset).min(CHUNK) * 4 };
            let q = quote_payload_step(&g, frame, PAYLOAD_STEP_LAYOUTS).unwrap();
            self.local_scan_work += q.scanner.local.total().unwrap();
            self.block_norm_work += q.scanner.delegated_work;
            self.writer_work += q.scanner.writer.total().unwrap() + q.raw.total().unwrap();
            self.total_work += q.total_work();
            self.frames += 1;
        }
        self.total_work += quote_finish(&g).unwrap().local_work().unwrap();
    }
}

fn quote_payload_step_specialized(
    geometry: &ScanGeometry, frame: FrameFacts, layouts: PayloadStepLayouts, typed: bool,
) -> Q<PayloadStepQuote> {
    let scanner = close_append(if typed { quote_append_typed(geometry, frame)? }
        else { quote_append(geometry, frame)? })?;
    let caller = if typed { payload_caller_specialized(layouts, 0, true)? }
        else { payload_caller(layouts)? };
    // quote_append already checked length == 4*n. Exactly one additional writer.
    let raw = public_write_logical_quote_v1(frame.byte_len).ok_or(QuoteError::Bounds)?;
    let raw_work = Work { k: raw.helper_calls, v: raw.visits, p: raw.potential_bytes };
    let total_work = sum([caller.work.total()?, scanner.total_work(), raw_work.total()?])?;
    // Scanner already includes its live literal content. Moving that String into
    // allocation transfers backing; never add it again. This sum is conservative
    // branch union, NOT coexistence of encoded scratch and later raw callback.
    let inline_peak_bytes = bytes([caller.peak, scanner.inline_peak_bytes(), raw.control_bytes])?;
    Ok(PayloadStepQuote { caller: caller.work, scanner, raw: raw_work, total_work,
        inline_peak_bytes, transient_scanner_string_bytes: scanner.returned_error_bytes() })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NormCounts { rows: usize, blocks: usize, replacements: usize }
fn block_count(g: NormGeometry) -> Q<usize> {
    (g.rows / g.block_rows).checked_add(usize::from(g.rows % g.block_rows != 0))
        .ok_or(QuoteError::Bounds)
}
fn done(g: NormGeometry, elements: usize, x: usize) -> Q<usize> {
    let span = times(g.block_rows, g.columns)?;
    (x / span).checked_add(usize::from(x == elements && elements % span != 0))
        .ok_or(QuoteError::Bounds)
}
fn counts(g: NormGeometry, elements: usize, offset: usize, x: usize) -> Q<NormCounts> {
    let first = done(g, elements, offset)?;
    let last = done(g, elements, x)?;
    let before_last = block_count(g)?.checked_sub(1).ok_or(QuoteError::Bounds)?;
    Ok(NormCounts {
        rows: (x / g.columns).checked_sub(offset / g.columns).ok_or(QuoteError::Bounds)?,
        blocks: last.checked_sub(first).ok_or(QuoteError::Bounds)?,
        replacements: last.min(before_last).checked_sub(first.min(before_last))
            .ok_or(QuoteError::Bounds)?,
    })
}
#[derive(Debug)]
struct NormEnvelope { work: u64, success: u64, counts: NormCounts,
    candidates: [usize; 4] }

fn norm_envelope(g: NormGeometry, elements: usize, offset: usize, n: usize) -> Q<NormEnvelope> {
    let r = source_norms::scan_work_rates().map_err(|_| QuoteError::Bounds)?;
    norm_envelope_with_rates(g, elements, offset, n, r)
}

fn norm_envelope_with_rates(g: NormGeometry, elements: usize, offset: usize, n: usize,
    r: source_norms::SourceScanWorkRates) -> Q<NormEnvelope>
{
    let a = r.core_append;
    let l = r.core_lifecycle;
    let c = num(g.columns)?;
    let a0 = sum([r.local_k_n, r.adapter_append_v, a.append_entry, a.value])?;
    let h = sum([r.local_k_b, r.adapter_finish_f, l.finish,
        mul(c, l.finish_column)?, a.retire])?;
    let construction = sum([r.local_k_r, r.preflight_p, r.preflight_a,
        r.adapter_construct_u, l.construct, mul(c, l.initialize_column)?])?;
    // l.append aliases a. Never sum it again. Tail construction has fewer rows
    // but the same column visits/rates; shape checked by validate's payload query.
    let prefix = |i: usize, d: NormCounts| -> Q<u64> {
        sum([mul(num(i)?, a0)?, mul(num(d.rows)?, a.completed_row)?,
            mul(num(d.blocks)?, h)?, mul(num(d.replacements)?, construction)?])
    };
    let cleanup = |k: usize| -> Q<u64> {
        sum([r.source_retire_local.source_shell,
            mul(num(k)?, r.source_retire_local.retained_block)?])
    };
    let end = offset.checked_add(n).ok_or(QuoteError::Bounds)?;
    let all = counts(g, elements, offset, end)?;
    let success = prefix(n, all)?;
    let mut work = success;
    // Cardinalities of the represented candidates, not the evaluated subset.
    let candidates = [n, n, all.blocks, all.replacements];
    if n == 0 { return Ok(NormEnvelope { work, success, counts: all, candidates }); }

    let old = done(g, elements, offset)?;
    let total_blocks = block_count(g)?;
    let span = times(g.block_rows, g.columns)?;
    // The last block may be short; rounding its end up could even overflow.
    let block_end = |completed: usize| -> Q<usize> {
        if completed == total_blocks { Ok(elements) } else { times(completed, span) }
    };
    let before_word = |next: usize| -> Q<(u64, u64, usize)> {
        let x = next.checked_sub(1).ok_or(QuoteError::Bounds)?;
        let i = x.checked_sub(offset).ok_or(QuoteError::Bounds)?;
        let d = counts(g, elements, offset, x)?;
        let w = prefix(i, d)?;
        let retained = old.checked_add(d.blocks).ok_or(QuoteError::Bounds)?;
        let ai = add(a0, if next % g.columns == 0 { a.completed_row } else { 0 })?;
        Ok((w, ai, retained))
    };
    let append = |w, ai, clean| sum([w, ai, r.source_terminal_error,
        r.adapter_terminal_error_mapper, a.terminal_error, clean, a.retire]);

    // Validated rectangular geometry makes prefix and retained counts monotone.
    // Within each failure class (split append by row bonus), all terms are
    // nonnegative and dominated by the last applicable word's terms. Checking
    // those real candidates also catches overflow of omitted work sums/products.
    let (w, ai, retained) = before_word(end)?;
    let clean = cleanup(retained)?;
    work = work.max(sum([w, r.local_k_n, r.source_terminal_error, clean, a.retire])?)
        .max(append(w, ai, clean)?);
    let row_end = end - end % g.columns;
    if offset < row_end && row_end < end {
        let (w, ai, retained) = before_word(row_end)?;
        work = work.max(append(w, ai, cleanup(retained)?)?);
    }
    if all.blocks != 0 {
        let completed = old.checked_add(all.blocks).ok_or(QuoteError::Bounds)?;
        let (w, ai, retained) = before_word(block_end(completed)?)?;
        // H owns current core retirement even on failed finish.
        work = work.max(sum([w, ai, h, r.source_terminal_error,
            r.adapter_terminal_error_mapper, l.finish_error, cleanup(retained)?])?);
    }
    if all.replacements != 0 {
        // A positive replacement count implies `old` was not clamped by counts.
        let completed = old.checked_add(all.replacements).ok_or(QuoteError::Bounds)?;
        let (w, ai, retained) = before_word(block_end(completed)?)?;
        // New retained record, but no constructed Pending on failure.
        work = work.max(sum([w, ai, h, construction, r.source_terminal_error,
            add(r.adapter_terminal_error_mapper, l.construct_error)?,
            cleanup(retained.checked_add(1).ok_or(QuoteError::Bounds)?)?])?);
    }
    Ok(NormEnvelope { work, success, counts: all, candidates })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(elements: usize) -> ScanGeometry {
        ScanGeometry { elements, matrix: None, gamma: false, norm: None }
    }
    fn frame(offset: usize, n: usize) -> FrameFacts { FrameFacts { offset, byte_len: 4 * n } }

    macro_rules! sizes {
        ($($t:ty),+ $(,)?) => { 0usize $(+ std::mem::size_of::<$t>())+ };
    }

    #[test]
    fn bounded_join_selects_actual_items_and_adds_complete_norm_recipe_once() {
        assert_eq!(bounded_norm_items(source_norms::BlockScan::append_exact,
            compact_norm_error_typed).unwrap(), 0);
        for gamma in [false, true] {
            for (offset, n, first, last) in [(0, 1, true, false),
                (3, 7, false, false), (13, 1, false, true), (0, 14, true, true)] {
                let without = bounded_local_envelope(14, Some(2), gamma, offset,
                    n * 4, None, first, last).unwrap();
                let with = bounded_local_envelope(14, Some(2), gamma, offset,
                    n * 4, Some((7, 2, 2)), first, last).unwrap();
                // Imported source recipe has its independent defining-owner
                // oracle. This test independently pins only this bridge join.
                let delegated = source_norms::BlockScan::exact_work_envelope(
                    7, 2, 2, offset, n, first, last).unwrap();
                let mut bridge = Inventory::default();
                bridge.controls(sizes!(Option<&mut &mut source_norms::BlockScan>,
                    &mut &mut source_norms::BlockScan, usize), 2, n);
                bridge.boundary(sizes!(&i64, &i64, &[i64], &[i64]), n);
                bridge.controls(sizes!((Error,), (Error,), Error, Error, Error), 4, 1);
                bridge.k += n as u128 + 1;
                bridge.controls(sizes!(Result<(), Error>,
                    ControlFlow<Result<Infallible, Error>, ()>, Result<Infallible, Error>), 3, n);
                assert_eq!(u128::from(with.0) - u128::from(without.0),
                    u128::from(delegated.0) + bridge.k + bridge.v + bridge.p);
                assert_eq!(with.1 - without.1, delegated.1 + bridge.s);
            }
        }
    }

    #[test]
    fn typed_scanner_new_actual_result_layout_oracle_and_zero_string_payload() {
        let g = geometry(6);
        let mut oracle = Inventory::default();
        oracle.controls(sizes!(usize, Option<usize>, bool, Scan,
            Result<Scan, Error>, Result<Scan, Error>), 4, 1);
        oracle.controls(sizes!(&usize, usize, usize, bool, bool, bool, bool), 5, 1);
        oracle.k += 1;
        oracle.boundary(sizes!(Sha256, Sha256), 1);
        oracle.controls(sizes!(Error, Error), 2, 1);
        let q = quote_new_typed(&g).unwrap();
        assert_eq!(q.returned_error_bytes(), 0);
        oracle.assert_quote(q);
        assert!(size_of::<Result<Scan, String>>() != size_of::<Result<Scan, Error>>()
            || size_of::<String>() != size_of::<Error>());
        for offset in 0..6 {
            let q = quote_payload_step_typed(&g, frame(offset, 1)).unwrap();
            assert_eq!(q.returned_error_bytes(), 0);
            assert_eq!(q.transient_scanner_string_bytes(), 0);
            for missing in 1..=3 {
                let (_, _, transient) = transaction_missing_payload_prefix_specialized(
                    &g, frame(offset, 1), missing, true).unwrap();
                assert_eq!(transient, 0);
            }
        }
        assert_eq!(quote_finish_typed(&g).unwrap().returned_error_bytes(), 0);
    }

    // Independent nominal inventory: no Rows, pool!, Work arithmetic helpers,
    // production extent constants, or admission ledger. u128 oracle checks
    // narrowing separately. Each tuple is (extent, events, occurrences).
    #[derive(Default)]
    struct Inventory { k: u128, v: u128, p: u128, s: usize }
    impl Inventory {
        fn controls(&mut self, s: usize, e: usize, n: usize) {
            self.v += (e as u128) * (n as u128);
            self.p += 2 * (s as u128) * ((e + 1) as u128) * (n as u128);
            if n != 0 { self.s += s; }
        }
        fn boundary(&mut self, s: usize, n: usize) {
            self.k += n as u128;
            self.p += 2 * s as u128 * n as u128;
            if n != 0 { self.s += s; }
        }
        fn literal<E>(&mut self, len: usize, n: usize) {
            self.controls(sizes!(E, &str, String, String, &mut String), 6, 1);
            self.k += 3;
            self.p += 2 * len as u128;
            self.s += len;
            self.controls(sizes!(Result<(), String>,
                ControlFlow<Result<Infallible, String>, ()>, Result<Infallible, String>), 3, n);
        }
        fn terminal(&mut self) {
            self.controls(sizes!(&str, String, String, &mut String), 4, 1);
            self.k += 2;
            let len = "invalid ordered replicated source frame".len();
            self.p += 2 * len as u128;
            self.s += len;
        }
        fn assert_quote(&self, q: LocalQuote) {
            assert_eq!((q.work.k as u128, q.work.v as u128, q.work.p as u128),
                (self.k, self.v, self.p));
            assert_eq!(q.inline_peak_bytes, self.s);
            assert_eq!(q.work.total().unwrap() as u128, self.k + self.v + self.p);
        }
    }

    macro_rules! independent_append_definition {
    ($name:ident, $outer:ty, $inner:ty, $typed:expr) => {
    fn $name(g: ScanGeometry, offset: usize, n: usize) -> Inventory {
        let mut t = Inventory::default();
        let closed = (offset..offset + n).filter(|x| g.matrix
            .is_some_and(|(_, c)| (x + 1) % c == 0)).count();
        t.controls(sizes!(&mut Scan, usize, &[u8], &mut PublicFileWriter,
            Option<&mut [i64]>, Option<&mut source_norms::BlockScan>, bool,
            Option<usize>, usize, usize, Result<(), $outer>, Result<(), $outer>,
            Option<&&mut [i64]>, &&mut [i64], &Scan, &[u8]), 6 + 5, 1);
        t.controls(sizes!([u8; 32768], Zeroizing<[u8; 32768]>), 2, 1);
        t.p += 2 * 32768;
        t.k += 1;
        t.boundary(sizes!(&mut Zeroizing<[u8; 32768]>), 1);
        t.controls(sizes!(Enumerate<ChunksExact<'_, u8>>, Option<(usize, &[u8])>,
            (usize, &[u8]), usize, &[u8]), 1 + (n + 1) + n + 1, 1);
        t.controls(sizes!(i64, [u8; 8], usize, usize, Option<usize>, &mut [u8], bool,
            ControlFlow<Result<Infallible, $outer>, i64>, Result<Infallible, $outer>), 9, n);
        t.boundary(sizes!(&[u8], Result<i64, $outer>, Result<i64, $outer>), n);
        t.controls(sizes!([u8; 4], TryFromSliceError,
            Result<[u8; 4], TryFromSliceError>, Result<[u8; 4], $inner>,
            ControlFlow<Result<Infallible, $inner>, [u8; 4]>, Result<Infallible, $inner>,
            f32, f32, bool, i64), 8, n);
        t.p += (4 + 16 + 8) * n as u128;
        if $typed {
            t.boundary(sizes!(&mut Sha256, [u8; 8], (), ()), n);
        } else {
            t.boundary(sizes!(&[u8], usize, usize), 1);
            t.boundary(sizes!(&Zeroizing<[u8; 32768]>, &[u8; 32768], &[u8; 32768]), 1);
            t.controls(sizes!(usize, usize, usize, std::ops::RangeTo<usize>, &[u8]), 4, 1);
            t.boundary(sizes!(&[u8], std::ops::RangeTo<usize>, &[u8], &[u8]), 1);
            t.boundary(sizes!(&mut Sha256, &[u8], (), ()), 1);
        }
        if g.gamma {
            t.controls(sizes!(Option<&mut &mut [i64]>, &mut &mut [i64], usize, i64), 1, n);
            t.p += 8 * n as u128;
        }
        if g.norm.is_some() {
            t.controls(sizes!(Option<&mut &mut source_norms::BlockScan>,
                &mut &mut source_norms::BlockScan, usize), 2, n);
            t.boundary(sizes!(&i64, &i64, &[i64], &[i64]), n);
            if $typed { independent_fixed_bridge(&mut t, compact_norm_error_typed, n); }
            else { t.literal::<pllm_core::puma::Error>("PUMA truncation rejected: Allocation".len(), n); }
        }
        if g.matrix.is_some() {
            t.controls(sizes!(u64, u64, u128, u128, Option<u64>, Option<u128>,
                Result<u64, $inner>, Result<u128, $inner>,
                ControlFlow<Result<Infallible, $inner>, u64>,
                ControlFlow<Result<Infallible, $inner>, u128>,
                Result<Infallible, $inner>, usize, bool), 3, n);
            t.controls(sizes!(u64, u128, u128, Option<u128>, Result<u128, $inner>,
                ControlFlow<Result<Infallible, $inner>, u128>, Result<Infallible, $inner>, $inner), 5, closed);
        }
        independent_state_fields(&mut t, g, offset, n, !$typed);
        if $typed {
            independent_fixed_bridge(&mut t, compact_write_error_typed, 1);
            t.controls(sizes!(Error, Error), 2, 1);
        } else {
            t.literal::<PublicWriteError>("public snapshot chunk exceeds bounds".len(), 1);
            t.terminal();
        }
        t
    }
    };
    }
    independent_append_definition!(independent_append, String, &'static str, false);
    independent_append_definition!(independent_append_typed, Error, Error, true);

    // Statement-by-statement oracle, not production's aggregate coefficients.
    fn independent_state_fields(t: &mut Inventory, g: ScanGeometry, offset: usize, n: usize,
        frame_digest: bool)
    {
        let mut accessed = vec![size_of::<bool>(), size_of::<bool>(),
            size_of::<usize>(), size_of::<usize>(), size_of::<usize>()];
        let mut visits = 3;
        for index in offset..offset + n {
            if !frame_digest {
                accessed.extend([size_of::<Sha256>(), size_of::<Sha256>()]);
                visits += 1;
            }
            accessed.extend([size_of::<i64>(); 4]);
            accessed.push(size_of::<Option<usize>>());
            visits += 3;
            if let Some((_, columns)) = g.matrix {
                accessed.extend([size_of::<u64>(); 2]);
                accessed.extend([size_of::<u128>(); 2]);
                visits += 2;
                if (index + 1) % columns == 0 {
                    accessed.extend([size_of::<u64>(), size_of::<u64>(), size_of::<u64>()]);
                    accessed.extend([size_of::<u128>(), size_of::<u128>(), size_of::<u64>()]);
                    accessed.extend([size_of::<u128>(), size_of::<u128>(), size_of::<u128>()]);
                    accessed.extend([size_of::<u64>(), size_of::<u128>()]);
                    visits += 5;
                }
            }
        }
        if frame_digest {
            accessed.extend([size_of::<Sha256>(), size_of::<Sha256>()]);
            visits += 1;
        }
        accessed.extend([size_of::<usize>(), size_of::<usize>(), size_of::<bool>()]);
        visits += 2;
        t.v += visits;
        t.p += 2 * size_of::<Scan>() as u128;
        for bytes in accessed { t.p += 2 * bytes as u128; }
        t.s += size_of::<Scan>();
    }

    #[test]
    fn field_state_tariff_exact_wide_closing_and_split_rows() {
        let g = ScanGeometry { elements: 32, matrix: Some((2, 16)),
            gamma: false, norm: None };
        // One/two words inside a wide row, closure, and a frame splitting rows.
        for (offset, n) in [(0, 1), (0, 2), (15, 1), (14, 4)] {
            let mut state = Inventory::default();
            independent_state_fields(&mut state, g, offset, n, false);
            let closed = (offset..offset + n).filter(|i| (i + 1) % 16 == 0).count();
            assert_eq!(u128::from(append_state_potential(n, closed, true, n).unwrap()), state.p);
            let legacy = 2 * size_of::<Scan>() as u128 * (state.v + 1);
            assert!(state.p < legacy, "strict referent savings at {offset}/{n}");
            independent_append(g, offset, n).assert_quote(quote_append(&g, frame(offset, n)).unwrap());
            independent_append_typed(g, offset, n).assert_quote(quote_append_typed(&g, frame(offset, n)).unwrap());
        }
        for matrix in [None, Some((1, 1))] {
            let singleton = ScanGeometry { elements: 1, matrix, gamma: false, norm: None };
            let mut state = Inventory::default();
            independent_state_fields(&mut state, singleton, 0, 1, false);
            assert!(state.p <= 2 * size_of::<Scan>() as u128 * (state.v + 1));
            assert_eq!(u128::from(append_state_potential(1, usize::from(matrix.is_some()),
                matrix.is_some(), 1).unwrap()), state.p);
        }
        // Independent wide oracle: maximum usize counts fit the u64 tariff on
        // 32-bit targets, but must refuse narrowing on 64-bit targets. Sum field
        // occurrences directly; do not infer overflow from input counts alone.
        let fixed = sizes!(bool, bool, usize, usize, usize, usize, usize, bool) as u128;
        let word = sizes!(Sha256, Sha256, i64, i64, i64, i64, Option<usize>,
            u64, u64, u128, u128) as u128;
        let closure = sizes!(u64, u64, u64, u128, u128, u64,
            u128, u128, u128, u64, u128) as u128;
        let expected = 2 * (size_of::<Scan>() as u128 + fixed
            + usize::MAX as u128 * (word + closure));
        match u64::try_from(expected) {
            Ok(exact) => assert_eq!(append_state_potential(usize::MAX, usize::MAX, true, usize::MAX),
                Ok(exact)),
            Err(_) => assert_eq!(append_state_potential(usize::MAX, usize::MAX, true, usize::MAX),
                Err(QuoteError::Bounds)),
        }
    }

    fn independent_fixed_bridge<E, F: FnOnce(E) -> Error>(t: &mut Inventory, f: F, n: usize) {
        assert_eq!(std::mem::size_of_val(&f), 0);
        assert_eq!(std::mem::align_of::<F>(), 1);
        assert!(!std::mem::needs_drop::<F>());
        assert!(!std::mem::needs_drop::<E>());
        t.controls(sizes!((E,), (E,), E, Error, Error), 1 + 1 + 1 + 1, 1);
        t.k += n as u128 + 1; // n adapter calls, at most one fixed failure bridge
        t.controls(sizes!(Result<(), Error>, ControlFlow<Result<Infallible, Error>, ()>,
            Result<Infallible, Error>), 1 + 1 + 1, n);
    }

    // Independent generic inference from actual values, never production layout
    // fields. Also accepts explicitly synthetic captured controls below.
    fn independent_payload_items<G, A, R>(gamma: &G, allocation: &A, raw: &R) -> Inventory
    where
        G: for<'a> FnOnce(&'a mut Zeroizing<Vec<i64>>) -> &'a mut [i64],
        A: FnOnce(String) -> pllm_core::puma::Error,
        R: FnOnce(PublicWriteError) -> pllm_core::puma::Error,
    {
        independent_payload_caller(std::mem::size_of_val(gamma),
            std::mem::size_of_val(allocation), std::mem::size_of_val(raw))
    }

    fn independent_payload_propagation<T>(t: &mut Inventory) {
        use pllm_core::puma::Error;
        t.controls(sizes!(ControlFlow<Result<Infallible, Error>, T>,
            Result<Infallible, Error>, Result<Infallible, Error>, Error, Error),
            1 + 1 + 1, 1);
    }
    fn independent_payload_selection<T>(t: &mut Inventory) {
        use pllm_core::puma::Error;
        t.controls(sizes!(Option<T>, &mut Option<T>), 1 + 1, 1);
        t.boundary(sizes!(&mut Option<T>, Option<&mut T>, Option<&mut T>), 1);
        t.boundary(sizes!(Option<&mut T>, Error, Error,
            Result<&mut T, Error>, Result<&mut T, Error>), 1);
        independent_payload_propagation::<&mut T>(t);
    }
    fn independent_payload_mapper<E>(t: &mut Inventory, mapper_size: usize, drop: usize) {
        use pllm_core::puma::Error;
        let expression = mapper_size;
        let map_formal = mapper_size;
        let consuming_self = mapper_size;
        let sent_tuple = size_of::<(E,)>();
        let received_tuple = size_of::<(E,)>();
        let helper_formal = size_of::<E>();
        let returns = sizes!(Error, Error, Result<(), Error>, Result<(), Error>);
        t.controls(expression + map_formal + consuming_self + sent_tuple + received_tuple
            + helper_formal + returns + drop, 1 + 1 + 1 + 1, 1);
        t.k += 1 + 1; // map_err, FnOnce dispatch (not a third mapper helper)
        independent_payload_propagation::<()>(t);
    }
    fn independent_payload_caller(gamma: usize, allocation: usize, raw: usize) -> Inventory {
        independent_payload_caller_specialized(gamma, allocation, raw, false, 0)
    }
    fn independent_payload_caller_specialized(gamma: usize, allocation: usize, raw: usize,
        typed: bool, missing: u8) -> Inventory {
        use pllm_core::puma::Error;
        let mut t = Inventory::default();
        independent_payload_selection::<Scan>(&mut t); // row 1
        if missing == 1 { return t; }
        independent_payload_selection::<PublicFileWriter>(&mut t); // row 2
        if missing == 2 { return t; }
        let field_and_borrow = sizes!(Option<Zeroizing<Vec<i64>>>,
            &mut Option<Zeroizing<Vec<i64>>>);
        let as_mut_boundary = sizes!(&mut Option<Zeroizing<Vec<i64>>>,
            Option<&mut Zeroizing<Vec<i64>>>, Option<&mut Zeroizing<Vec<i64>>>);
        let map_receiver = size_of::<Option<&mut Zeroizing<Vec<i64>>>>();
        let mapper_lifetimes = gamma + gamma + gamma;
        let callback_args = sizes!((&mut Zeroizing<Vec<i64>>,),
            (&mut Zeroizing<Vec<i64>>,), &mut Zeroizing<Vec<i64>>);
        let deref_and_slice_receiver = sizes!(&mut Zeroizing<Vec<i64>>,
            &mut Zeroizing<Vec<i64>>, &mut Vec<i64>, &mut Vec<i64>, &mut Vec<i64>);
        let returns = sizes!(&mut [i64], &mut [i64], Option<&mut [i64]>, Option<&mut [i64]>);
        t.controls(field_and_borrow + as_mut_boundary + map_receiver + mapper_lifetimes
            + callback_args + deref_and_slice_receiver + returns, 1 + 1 + 1 + 1 + 1 + 1 + 1, 1);
        t.k += 1 + 1 + 1 + 1 + 1; // as_mut, map, FnOnce, deref_mut, as_mut_slice
        t.controls(sizes!(Option<source_norms::BlockScan>,
            &mut Option<source_norms::BlockScan>), 1 + 1, 1); // row 4
        t.boundary(sizes!(&mut Option<source_norms::BlockScan>,
            Option<&mut source_norms::BlockScan>, Option<&mut source_norms::BlockScan>), 1);
        if typed { independent_payload_propagation::<()>(&mut t); } // actual direct scanner ?
        else {
            independent_payload_mapper::<String>(&mut t, allocation, size_of::<&mut String>());
            t.k += 1; // row 5 ignored formal String disposal, backing transferred once
        }
        independent_payload_selection::<PublicFileWriter>(&mut t); // row 6
        if missing == 3 { return t; }
        independent_payload_mapper::<PublicWriteError>(&mut t, raw, 0);
        t.controls(sizes!(usize, usize), 1 + 1, 1); // row 7 field read/write
        t.boundary(sizes!(&[u8], usize, usize), 1);
        t.controls(sizes!(usize, usize, usize), 1, 1); // dividend/divisor/quotient
        t.boundary(sizes!(usize, usize, Option<usize>, Option<usize>), 1);
        t.boundary(sizes!(Option<usize>, Error, Error, Result<usize, Error>, Result<usize, Error>), 1);
        independent_payload_propagation::<usize>(&mut t);
        t
    }

    fn assert_payload_inventory(expected: &Inventory, g: ScanGeometry, f: FrameFacts,
        q: PayloadStepQuote)
    {
        assert_payload_inventory_specialized(expected, g, f, q, false);
    }
    fn assert_payload_inventory_specialized(expected: &Inventory, g: ScanGeometry, f: FrameFacts,
        q: PayloadStepQuote, typed: bool)
    {
        let n = f.byte_len / 4;
        let scanner = if typed { independent_append_typed(g, f.offset, n) }
            else { independent_append(g, f.offset, n) };
        let encoded = public_write_logical_quote_v1(8 * n).unwrap();
        let raw = public_write_logical_quote_v1(4 * n).unwrap();
        let norm = match g.norm {
            Some(norm) => independent_norm(norm, f.offset, n).0,
            None => 0,
        };
        assert_eq!((q.caller.k as u128, q.caller.v as u128, q.caller.p as u128),
            (expected.k, expected.v, expected.p));
        assert_eq!((q.scanner.local.k as u128, q.scanner.local.v as u128,
            q.scanner.local.p as u128), (scanner.k, scanner.v, scanner.p));
        assert_eq!((q.scanner.writer.k, q.scanner.writer.v, q.scanner.writer.p),
            (encoded.helper_calls, encoded.visits, encoded.potential_bytes));
        assert_eq!((q.raw.k, q.raw.v, q.raw.p),
            (raw.helper_calls, raw.visits, raw.potential_bytes));
        assert_eq!(q.scanner.delegated_work(), norm);
        let scanner_work = scanner.k + scanner.v + scanner.p
            + encoded.helper_calls as u128 + encoded.visits as u128
            + encoded.potential_bytes as u128 + norm as u128;
        assert_eq!(q.scanner.total_work() as u128, scanner_work);
        assert_eq!(q.scanner.inline_peak_bytes(), scanner.s + encoded.control_bytes);
        assert_eq!(q.total_work() as u128, expected.k + expected.v + expected.p
            + scanner_work + raw.helper_calls as u128 + raw.visits as u128
            + raw.potential_bytes as u128);
        assert_eq!(q.inline_peak_bytes(), expected.s + scanner.s
            + encoded.control_bytes + raw.control_bytes);
        assert_eq!(q.transient_scanner_string_bytes(),
            if typed { 0 } else { "invalid ordered replicated source frame".len() });
        assert_eq!(q.returned_error_bytes(), 0);
    }

    fn independent_typed_finish() -> Inventory {
        let mut t = Inventory::default();
        t.controls(sizes!(Scan, Summary, Result<Summary, Error>, Result<Summary, Error>,
            &Scan, &Scan, &Scan, bool), 6, 1);
        t.boundary(sizes!(Sha256, sha2::digest::Output<Sha256>, sha2::digest::Output<Sha256>), 1);
        t.boundary(sizes!(sha2::digest::Output<Sha256>, [u8; 32], [u8; 32]), 1);
        t.p += 64;
        t.boundary(sizes!(Option<usize>, Option<u64>, Option<u64>), 1);
        t.boundary(sizes!(Option<usize>, Option<u128>, Option<u128>), 2);
        t.controls(sizes!(usize, usize, u64, u64), 1 + 1 + 1 + 1, 1);
        t.controls(sizes!(usize, usize, u128, u128), 1 + 1 + 1 + 1, 2);
        t.k += 1 + 2;
        t.controls(sizes!(Error, Error), 2, 1);
        t
    }

    #[test]
    fn typed_scanner_and_payload_independent_kvp_inline_and_missing_prefixes() {
        assert!(!DIAGNOSTIC_RETIREMENT_EVENTS_INCLUDED);
        // ABI/layout and logical arithmetic only. Shared native writer/norm
        // delegates remain conditional; no admission/backing/destructor claim.
        // The typed post-raw-write test hook is outside these default rows. In
        // particular, this successful join includes an offset update which a
        // diagnostic hook panic skips. Do not label it that panic's exact fee.
        fn actual_items<G, R>(gamma: G, raw: R) -> (usize, usize)
        where G: for<'a> FnOnce(&'a mut Zeroizing<Vec<i64>>) -> &'a mut [i64],
            R: FnOnce(PublicWriteError) -> Error {
            assert!(!std::mem::needs_drop::<G>() && !std::mem::needs_drop::<R>());
            (std::mem::size_of_val(&gamma), std::mem::size_of_val(&raw))
        }
        let (gamma_item, _, raw_item) = super::super::super::compact_publisher::payload_step_callbacks();
        let (gamma_size, raw_size) = actual_items(gamma_item, raw_item);
        for gamma in [false, true] {
            for norm in [false, true] {
                for matrix in [false, true] {
                    let g = ScanGeometry { elements: 12, matrix: matrix.then_some((3, 4)), gamma,
                        norm: norm.then_some(NormGeometry { rows: 3, columns: 4, block_rows: 2 }) };
                    let mut new = Inventory::default();
                    new.controls(sizes!(usize, Option<usize>, bool, Scan,
                        Result<Scan, Error>, Result<Scan, Error>), 4, 1);
                    new.controls(sizes!(&usize, usize, usize, bool, bool, bool, bool), 5, 1);
                    new.k += 1;
                    new.boundary(sizes!(Sha256, Sha256), 1);
                    new.controls(sizes!(Error, Error), 2, 1);
                    new.assert_quote(quote_new_typed(&g).unwrap());
                    independent_typed_finish().assert_quote(quote_finish_typed(&g).unwrap());
                    for (offset, n) in [(0, 1), (0, 12), (2, 7), (7, 5), (11, 1)] {
                        independent_append_typed(g, offset, n).assert_quote(quote_append_typed(&g, frame(offset, n)).unwrap());
                        let caller = independent_payload_caller_specialized(gamma_size, 0, raw_size, true, 0);
                        assert_payload_inventory_specialized(&caller, g, frame(offset, n),
                            quote_payload_step_typed(&g, frame(offset, n)).unwrap(), true);
                        for missing in 1..=3 {
                            let caller = independent_payload_caller_specialized(gamma_size, 0, raw_size, true, missing);
                            let mut work = caller.k + caller.v + caller.p;
                            let mut inline = caller.s;
                            if missing == 3 {
                                let scan = independent_append_typed(g, offset, n);
                                let encoded = public_write_logical_quote_v1(8 * n).unwrap();
                                let norm_work = g.norm.map(|norm| independent_norm(norm, offset, n).0).unwrap_or(0);
                                work += scan.k + scan.v + scan.p + encoded.helper_calls as u128
                                    + encoded.visits as u128 + encoded.potential_bytes as u128 + norm_work as u128;
                                inline += scan.s + encoded.control_bytes;
                            }
                            let observed = transaction_missing_payload_prefix_specialized(&g, frame(offset, n), missing, true).unwrap();
                            assert_eq!(observed, (u64::try_from(work).unwrap(), inline, 0));
                        }
                    }
                }
            }
        }
        let g = geometry(4096);
        independent_append_typed(g, 0, 4096).assert_quote(quote_append_typed(&g, frame(0, 4096)).unwrap());
        for bad in [FrameFacts { offset: 0, byte_len: 0 }, FrameFacts { offset: 0, byte_len: 3 },
            FrameFacts { offset: 4096, byte_len: 4 }, FrameFacts { offset: usize::MAX, byte_len: 4 }] {
            assert_eq!(quote_append_typed(&g, bad).unwrap_err(), QuoteError::Bounds);
        }
    }

    #[test]
    fn payload_step_independent_rows_two_writers_boundaries_and_error_union() {
        let layouts = PAYLOAD_STEP_LAYOUTS;
        let (gamma_callback, allocation, raw_callback) =
            super::super::super::compact_publisher::payload_step_callbacks();
        assert_eq!((layouts.gamma, layouts.allocation, layouts.raw), (0, 0, 0));
        let expected = independent_payload_items(&gamma_callback, &allocation, &raw_callback);
        for elements in [1, 6, 4096, 4097] {
            for gamma in [false, true] {
                for matrix in [None, Some((1, elements)), Some((elements, 1))] {
                    let g = ScanGeometry { gamma, matrix, ..geometry(elements) };
                    for (offset, n) in [(0, elements.min(4096)), (elements - 1, 1)] {
                        let f = frame(offset, n);
                        let q = quote_payload_step(&g, f, layouts).unwrap();
                        assert_payload_inventory(&expected, g, f, q);
                        let scan = close_append(quote_append(&g, f).unwrap()).unwrap();
                        let encoded = public_write_logical_quote_v1(8 * n).unwrap();
                        let raw = public_write_logical_quote_v1(4 * n).unwrap();
                        let local = quote_append(&g, f).unwrap();
                        assert_eq!((q.caller.k as u128, q.caller.v as u128, q.caller.p as u128),
                            (expected.k, expected.v, expected.p));
                        let encoded_work = encoded.helper_calls as u128 + encoded.visits as u128
                            + encoded.potential_bytes as u128;
                        let raw_work = raw.helper_calls as u128 + raw.visits as u128
                            + raw.potential_bytes as u128;
                        assert_eq!(q.total_work() as u128, expected.k + expected.v + expected.p
                            + local.work.k as u128 + local.work.v as u128 + local.work.p as u128
                            + encoded_work + raw_work);
                        assert_eq!(q.scanner.total_work(), scan.total_work());
                        assert_eq!((q.raw.k, q.raw.v, q.raw.p),
                            (raw.helper_calls, raw.visits, raw.potential_bytes));
                        assert_eq!(q.inline_peak_bytes(), expected.s + scan.inline_peak_bytes()
                            + raw.control_bytes);
                        assert_eq!(q.transient_scanner_string_bytes(), scan.returned_error_bytes());
                        assert_eq!(q.returned_error_bytes(), 0);
                        assert!(q.inline_peak_bytes() >= 2 * 32768);
                        assert_eq!(q.total_work().checked_sub(q.total_work()), Some(0));
                        assert_eq!((q.total_work() - 1).checked_sub(q.total_work()), None);
                    }
                }
            }
        }
        // Distinct rectangular scanner and norm contracts remain delegated.
        for matrix in [Some((2, 3)), Some((3, 2)), None] {
            for gamma in [false, true] {
                let g = ScanGeometry { matrix, gamma, norm: Some(NormGeometry {
                    rows: 6, columns: 1, block_rows: 2 }), ..geometry(6) };
                for (offset, n) in [(0, 6), (1, 3), (4, 2), (5, 1)] {
                    let f = frame(offset, n);
                    let q = quote_payload_step(&g, f, layouts).unwrap();
                    assert_payload_inventory(&expected, g, f, q);
                }
            }
        }
    }

    #[test]
    fn payload_step_layout_witness_preserves_captures_and_checked_overflow() {
        use pllm_core::puma::Error;
        let captured = [1u8, 2, 3];
        let raw = move |_: PublicWriteError| {
            if captured[0] == captured[1] { Error::Binding } else { Error::Bounds }
        };
        // Synthetic nonzero capture: catches omitted mapper multiplicities.
        let (gamma, allocation, _) =
            super::super::super::compact_publisher::payload_step_callbacks();
        let layouts = PayloadStepLayouts::inferred(&gamma, &allocation, &raw);
        assert_eq!(layouts.raw, std::mem::size_of_val(&raw));
        assert!(layouts.raw > 0);
        let oracle = independent_payload_items(&gamma, &allocation, &raw);
        let rows = payload_caller(layouts).unwrap();
        assert_eq!((rows.work.k as u128, rows.work.v as u128, rows.work.p as u128),
            (oracle.k, oracle.v, oracle.p));
        assert_eq!(rows.peak, oracle.s);
        for len in [0, 1, 3, 16385] {
            assert_eq!(quote_payload_step(&geometry(4097), FrameFacts {
                offset: 0, byte_len: len }, layouts).unwrap_err(), QuoteError::Bounds);
        }
        for (g, f) in [(geometry(6), frame(6, 1)),
            (geometry(usize::MAX), frame(usize::MAX, 1))] {
            assert_eq!(quote_payload_step(&g, f, layouts).unwrap_err(), QuoteError::Bounds);
        }
        // Private corruption exercises checked arithmetic, never caller-set costs.
        for bad in [PayloadStepLayouts { gamma: usize::MAX, ..layouts },
            PayloadStepLayouts { allocation: usize::MAX, ..layouts },
            PayloadStepLayouts { raw: usize::MAX, ..layouts }] {
            assert!(payload_caller(bad).is_err());
        }
        assert_eq!(bytes([usize::MAX, 1]), Err(QuoteError::Bounds));
        assert_eq!(sum([u64::MAX, 1, 0]), Err(QuoteError::Bounds));
    }

    #[test]
    fn payload_step_raw_failure_keeps_collection_offset_uncommitted() {
        use pllm_core::puma::Error;
        let (gamma_callback, allocation, raw_callback) =
            super::super::super::compact_publisher::payload_step_callbacks();
        for error in [PublicWriteError::Closed, PublicWriteError::Bounds, PublicWriteError::Io] {
            let typed: Result<(), PublicWriteError> = Err(error);
            assert_eq!(typed.map_err(raw_callback), Err(Error::Bounds));
        }
        // Input String moves into ignored generic formal; returned Error owns none.
        let scanner_error: Result<(), String> = Err("retired compact source scan".into());
        assert_eq!(scanner_error.map_err(allocation), Err(Error::Bounds));
        for closed in [false, true] {
            let mut scan = Scan::new(1, None).unwrap();
            let mut encoded = PublicFileWriter::new_computed(8).unwrap();
            let mut raw = PublicFileWriter::new_computed(1).unwrap();
            if closed { assert_eq!(raw.write_typed(&[]), Err(PublicWriteError::Bounds)); }
            let bytes = 1f32.to_le_bytes();
            let mut collection_offset = 0usize;
            let mut gamma = Some(Zeroizing::new(vec![0]));
            scan.append(0, &bytes, &mut encoded, gamma.as_mut().map(gamma_callback), None)
                .map_err(allocation).unwrap();
            assert_eq!(scan.offset, 1);
            assert_eq!(gamma.as_ref().unwrap()[0], ONE);
            let typed = raw.write_typed(&bytes);
            assert_eq!(typed, Err(if closed { PublicWriteError::Closed } else { PublicWriteError::Bounds }));
            let mapped = typed.map_err(raw_callback);
            if mapped.is_ok() { collection_offset += bytes.len() / 4; }
            assert_eq!(mapped, Err(Error::Bounds));
            assert_eq!(collection_offset, 0);
            assert_eq!(raw.write_typed(&[0]), Err(PublicWriteError::Closed));
            // Ordinary borrowed-owner fixture only: encoded scan advanced, no
            // collector, cleanup, physical-close or directory-release assertion.
            assert!(scan.finish().is_ok());
            assert!(encoded.finish().is_ok());
            drop(raw);
        }
    }

    #[test]
    fn nominal_rows_reconstructed_for_new_append_finish_and_single_delegate() {
        for elements in [1, 6, CHUNK, CHUNK + 1] {
            let mut g = geometry(elements);
            for gamma in [false, true] {
                g.gamma = gamma;
                let n = elements.min(CHUNK);
                let local = quote_append(&g, frame(0, n)).unwrap();
                independent_append(g, 0, n).assert_quote(local);
                let closed = close_append(local).unwrap();
                let core = public_write_logical_quote_v1(8 * n).unwrap();
                let expected = local.work.total().unwrap()
                    + core.helper_calls + core.visits + core.potential_bytes;
                assert_eq!(closed.total_work, expected);
                assert_eq!(closed.local, local.work);
                assert_eq!(closed.writer, Work { k: core.helper_calls,
                    v: core.visits, p: core.potential_bytes });
                assert_eq!(closed.delegated_work, 0);
                assert_eq!(closed.inline_peak_bytes, local.inline_peak_bytes + core.control_bytes);
                assert_eq!(closed.returned_error_bytes, local.returned_error_bytes);
            }
        }
        let g = geometry(6);
        let mut new = Inventory::default();
        new.controls(sizes!(usize, Option<usize>, bool, Scan,
            Result<Scan, String>, Result<Scan, String>), 4, 1);
        // Independent predicate inventory: capture, actual/formal c, two local
        // predicate results, formal/received bool. Shape guard remains above.
        let predicate_capture = size_of::<&usize>();
        let predicate_arguments = 2 * size_of::<usize>();
        let predicate_locals = 2 * size_of::<bool>();
        let predicate_returns = 2 * size_of::<bool>();
        new.controls(predicate_capture + predicate_arguments + predicate_locals
            + predicate_returns, 5, 1);
        new.k += 1;
        new.boundary(sizes!(Sha256, Sha256), 1);
        new.terminal();
        new.assert_quote(quote_new(&g).unwrap());
        let mut finish = Inventory::default();
        finish.controls(sizes!(Scan, Summary, Result<Summary, String>,
            Result<Summary, String>, &Scan, &Scan, &Scan, bool), 6, 1);
        finish.boundary(sizes!(Sha256, sha2::digest::Output<Sha256>,
            sha2::digest::Output<Sha256>), 1);
        finish.boundary(sizes!(sha2::digest::Output<Sha256>, [u8; 32], [u8; 32]), 1);
        finish.p += 64;
        finish.boundary(sizes!(Option<usize>, Option<u64>, Option<u64>), 1);
        finish.boundary(sizes!(Option<usize>, Option<u128>, Option<u128>), 2);
        // Three distinct formal usize arguments, each paired with the actual
        // scalar sent by map. Options/captures/Summary are already owned above.
        let callback_arguments = size_of::<usize>() + size_of::<usize>();
        let first_returns = size_of::<u64>() + size_of::<u64>();
        let later_returns = size_of::<u128>() + size_of::<u128>();
        finish.controls(callback_arguments + first_returns, 4, 1);
        finish.controls(callback_arguments + later_returns, 4, 2);
        finish.k += 1 + 2;
        finish.terminal();
        finish.assert_quote(quote_finish(&g).unwrap());
        assert_eq!(close_append(quote_new(&g).unwrap()).unwrap_err(), QuoteError::Bounds);
        assert_eq!(close_append(quote_finish(&g).unwrap()).unwrap_err(), QuoteError::Bounds);
    }

    #[test]
    fn finish_callback_scalar_endpoints_once_twice_and_peak_reuse() {
        // Independent nominal endpoint equation, not production pool! or Call.
        let args = 2 * size_of::<usize>();
        let e64 = args + 2 * size_of::<u64>();
        let e128 = args + 2 * size_of::<u128>();
        let mut first = Rows::default();
        first.finish_callback::<u64>(1).unwrap();
        assert_eq!(first.work, Work { k: 1, v: 4, p: 10 * e64 as u64 });
        assert_eq!(first.peak, e64);
        let mut once = Rows::default();
        once.finish_callback::<u128>(1).unwrap();
        let mut twice = Rows::default();
        twice.finish_callback::<u128>(2).unwrap();
        assert_eq!(once.work, Work { k: 1, v: 4, p: 10 * e128 as u64 });
        assert_eq!(twice.work, Work { k: 2, v: 8, p: 20 * e128 as u64 });
        assert_eq!(twice.peak, once.peak);
        assert_eq!(twice.peak, e128);
        first.finish_callback::<u128>(2).unwrap();
        assert_eq!(first.work, Work { k: 3, v: 12,
            p: 10 * (e64 + 2 * e128) as u64 });
        assert_eq!(first.peak, e64 + e128);
    }

    // Independently simulate singleton/block state, not production boundary
    // divisions or prefix function. Rates are shared accepted scalars. There is
    // deliberately no lifecycle.append term and no record-shell retirement.
    fn independent_norm(g: NormGeometry, offset: usize, n: usize) -> (u64, u64, NormCounts, [usize; 4]) {
        independent_norm_with_rates(g, offset, n, source_norms::scan_work_rates().unwrap())
    }

    fn independent_norm_with_rates(g: NormGeometry, offset: usize, n: usize,
        r: source_norms::SourceScanWorkRates) -> (u64, u64, NormCounts, [usize; 4])
    {
        let q = r.core_append;
        let l = r.core_lifecycle;
        let ordinary = r.local_k_n + r.adapter_append_v + q.append_entry + q.value;
        let finish = r.local_k_b + r.adapter_finish_f + l.finish
            + g.columns as u64 * l.finish_column + q.retire;
        let construct = r.local_k_r + r.preflight_p + r.preflight_a + r.adapter_construct_u
            + l.construct + g.columns as u64 * l.initialize_column;
        let cleanup = |k: usize| r.source_retire_local.source_shell
            + k as u64 * r.source_retire_local.retained_block;
        let elements = g.rows * g.columns;
        let span = g.block_rows * g.columns;
        let mut block_end = span.min(elements);
        let mut retained = 0;
        while block_end <= offset {
            retained += 1;
            if block_end == elements { break; }
            block_end += span.min(elements - block_end);
        }
        let mut w = 0;
        let mut maximum = 0;
        let mut count = NormCounts { rows: 0, blocks: 0, replacements: 0 };
        let mut candidates = [0; 4];
        for x in offset..offset + n {
            let row_end = (x + 1) % g.columns == 0;
            let ai = ordinary + if row_end { q.completed_row } else { 0 };
            maximum = maximum.max(w + r.local_k_n + r.source_terminal_error
                + cleanup(retained) + q.retire);
            maximum = maximum.max(w + ai + r.source_terminal_error
                + r.adapter_terminal_error_mapper + q.terminal_error + cleanup(retained) + q.retire);
            candidates[0] += 1;
            candidates[1] += 1;
            if row_end { count.rows += 1; }
            if x + 1 == block_end {
                maximum = maximum.max(w + ai + finish + r.source_terminal_error
                    + r.adapter_terminal_error_mapper + l.finish_error + cleanup(retained));
                candidates[2] += 1;
                count.blocks += 1;
                if block_end != elements {
                    maximum = maximum.max(w + ai + finish + construct + r.source_terminal_error
                        + r.adapter_terminal_error_mapper + l.construct_error + cleanup(retained + 1));
                    candidates[3] += 1;
                    count.replacements += 1;
                    w += construct;
                }
                retained += 1;
                block_end += span.min(elements - block_end);
                w += finish;
            }
            w += ai;
        }
        (maximum.max(w), w, count, candidates)
    }

    fn assert_norm_envelope(g: NormGeometry, offset: usize, n: usize) -> NormEnvelope {
        let actual = norm_envelope(g, g.rows * g.columns, offset, n).unwrap();
        assert_eq!((actual.work, actual.success, actual.counts, actual.candidates),
            independent_norm(g, offset, n), "{g:?}, offset={offset}, n={n}");
        actual
    }

    #[test]
    fn norm_envelope_matches_enumeration_at_every_small_frame_boundary() {
        for rows in 1..=8 {
            for columns in 1..=6 {
                for block_rows in 1..=rows + 1 {
                    let g = NormGeometry { rows, columns, block_rows };
                    let elements = rows * columns;
                    for offset in 0..=elements {
                        for n in 0..=elements - offset {
                            assert_norm_envelope(g, offset, n);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn norm_envelope_last_finish_and_replacement_can_be_distinct() {
        let g = NormGeometry { rows: 5, columns: 3, block_rows: 2 };
        // Both start mid-row and mid-block. Only the second frame sees a
        // nonfinal block end, before its distinct short final block end.
        assert_eq!(assert_norm_envelope(g, 13, 2).candidates, [2, 2, 1, 0]);
        assert_eq!(assert_norm_envelope(g, 10, 5).candidates, [5, 5, 2, 1]);
    }

    #[test]
    fn norm_envelope_wide_frame_can_peak_before_final_word() {
        let g = NormGeometry { rows: 2, columns: CHUNK, block_rows: 1 };
        let ordinary = assert_norm_envelope(g, 1, CHUNK);
        // Stress the proof independently of today's tariff ordering. Only the
        // earlier replacement candidate sees this failure-only coefficient.
        let mut r = source_norms::scan_work_rates().unwrap();
        r.core_lifecycle.construct_error = u64::MAX / 2;
        let expected = independent_norm_with_rates(g, 1, CHUNK, r);
        let with_tail = norm_envelope_with_rates(g, 2 * CHUNK, 1, CHUNK, r).unwrap();
        assert_eq!((with_tail.work, with_tail.success, with_tail.counts, with_tail.candidates), expected);
        assert_eq!(with_tail.candidates, [CHUNK, CHUNK, 1, 1]);
        assert_eq!(with_tail.success, ordinary.success);
        assert!(with_tail.work > ordinary.work);
        // The mapper + error subtotal fits, but the full failure candidate
        // overflows even though success and the final word's failures fit.
        r.core_lifecycle.construct_error = u64::MAX - r.adapter_terminal_error_mapper;
        assert_eq!(norm_envelope_with_rates(g, 2 * CHUNK, 1, CHUNK, r).unwrap_err(), QuoteError::Bounds);
    }

    #[test]
    fn norm_envelope_large_usize_guards() {
        // Private evaluator arithmetic, beyond public payload layout caps:
        // rounding the second (short) block end up would overflow usize.
        let g = NormGeometry { rows: usize::MAX, columns: 1, block_rows: usize::MAX / 2 + 1 };
        assert_eq!(assert_norm_envelope(g, usize::MAX - 1, 1).candidates, [1, 1, 1, 0]);
        assert_eq!(assert_norm_envelope(g, usize::MAX, 0).candidates, [0; 4]);
        assert_eq!(norm_envelope(g, usize::MAX, usize::MAX, 1).unwrap_err(), QuoteError::Bounds);
        if usize::BITS >= 64 {
            assert_eq!(norm_envelope(g, usize::MAX, 0, usize::MAX).unwrap_err(), QuoteError::Bounds);
        }
    }

    #[test]
    fn norm_tail_failure_max_and_distinct_matrix_geometry() {
        let ng = NormGeometry { rows: 5, columns: 3, block_rows: 2 };
        for (offset, n, expected) in [(0, 15, NormCounts { rows: 5, blocks: 3, replacements: 2 }),
            (6, 9, NormCounts { rows: 3, blocks: 2, replacements: 1 })] {
            let envelope = norm_envelope(ng, 15, offset, n).unwrap();
            assert_eq!(envelope.counts, expected);
            assert_eq!(envelope.candidates, [n, n, expected.blocks, expected.replacements]);
            let g = ScanGeometry { elements: 15, matrix: Some((3, 5)), gamma: true, norm: Some(ng) };
            let local = quote_append(&g, frame(offset, n)).unwrap();
            independent_append(g, offset, n).assert_quote(local);
            let closed = close_append(local).unwrap();
            assert_eq!(closed.delegated_work, envelope.work);
            assert_eq!(closed.total_work, closed.local.total().unwrap()
                + closed.writer.total().unwrap() + envelope.work);
        }
        // Equal coefficients, different actual rectangle rows; rank-one has none.
        for matrix in [None, Some((2, 3)), Some((3, 2))] {
            let g = ScanGeometry { matrix, norm: Some(NormGeometry {
                rows: 6, columns: 1, block_rows: 2 }), ..geometry(6) };
            for (offset, n) in [(0, 6), (1, 3), (4, 2)] {
                independent_append(g, offset, n).assert_quote(quote_append(&g, frame(offset, n)).unwrap());
            }
        }
    }

    #[test]
    fn mapper_once_not_per_singleton_and_full_buffer_even_for_one_value() {
        assert_eq!(ENCODED_BYTES, 32768);
        assert_eq!(writer_error_len(), "public snapshot chunk exceeds bounds".len());
        assert_eq!(norm_error_len(), "PUMA truncation rejected: Allocation".len());
        assert_eq!((writer_error_len(), norm_error_len()), (36, 36));
        let g = geometry(CHUNK + 1);
        let full = quote_append(&g, frame(0, CHUNK)).unwrap();
        let tail = quote_append(&g, frame(CHUNK, 1)).unwrap();
        independent_append(g, CHUNK, 1).assert_quote(tail);
        assert_eq!(full.inline_peak_bytes, tail.inline_peak_bytes);
        let mut m1 = Rows::default();
        m1.mapper::<pllm_core::puma::Error>(norm_error_len(), 1).unwrap();
        let mut mn = Rows::default();
        mn.mapper::<pllm_core::puma::Error>(norm_error_len(), CHUNK).unwrap();
        let propagation = sizes!(Result<(), String>,
            ControlFlow<Result<Infallible, String>, ()>, Result<Infallible, String>);
        assert_eq!(mn.work.k, 3);
        assert_eq!(mn.work.k, m1.work.k);
        assert_eq!(mn.work.v - m1.work.v, 3 * (CHUNK as u64 - 1));
        assert_eq!(mn.work.p - m1.work.p, 8 * propagation as u64 * (CHUNK as u64 - 1));
        assert_eq!(mn.peak, m1.peak);
        let ng = NormGeometry { rows: CHUNK, columns: 1, block_rows: 1 };
        let envelope = norm_envelope(ng, CHUNK, 0, CHUNK).unwrap();
        assert_eq!(envelope.candidates, [CHUNK, CHUNK, CHUNK, CHUNK - 1]);
    }

    #[test]
    fn checked_bounds_overflow_and_exact_one_short_are_numeric_not_admission() {
        let valid = geometry(6);
        for len in [0, 1, 3, CHUNK * 4 + 1] {
            assert_eq!(quote_append(&valid, FrameFacts { offset: 0, byte_len: len }).unwrap_err(), QuoteError::Bounds);
        }
        for g in [geometry(0), ScanGeometry { matrix: Some((2, 0)), ..valid },
            ScanGeometry { matrix: Some((2, 2)), ..valid },
            ScanGeometry { matrix: Some((usize::MAX, 2)), ..valid },
            ScanGeometry { norm: Some(NormGeometry { rows: 6, columns: 1, block_rows: 0 }), ..valid },
            ScanGeometry { norm: Some(NormGeometry { rows: usize::MAX, columns: 2, block_rows: 1 }), ..valid },
            ScanGeometry { norm: Some(NormGeometry { rows: 6, columns: 0, block_rows: 1 }), ..valid }] {
            assert_eq!(quote_new(&g).unwrap_err(), QuoteError::Bounds);
        }
        assert_eq!(quote_append(&valid, frame(6, 1)).unwrap_err(), QuoteError::Bounds);
        assert_eq!(quote_append(&geometry(usize::MAX), frame(usize::MAX, 1)).unwrap_err(), QuoteError::Bounds);
        let too_many = ScanGeometry { elements: 4097, norm: Some(NormGeometry {
            rows: 4097, columns: 1, block_rows: 1 }), ..geometry(4097) };
        assert_eq!(quote_new(&too_many).unwrap_err(), QuoteError::Bounds);
        assert_eq!(times(usize::MAX, 8), Err(QuoteError::Bounds));
        assert_eq!(bytes([usize::MAX, 1]), Err(QuoteError::Bounds));
        assert_eq!(mul(u64::MAX, 2), Err(QuoteError::Bounds));
        assert_eq!(sum([u64::MAX, 1]), Err(QuoteError::Bounds));
        assert_eq!(Work { k: u64::MAX, v: 1, p: 0 }.total(), Err(QuoteError::Bounds));
        assert!(Rows::default().live(usize::MAX, usize::MAX).is_err());
        // Private scalar corruption tests arithmetic only, never a caller price
        // seam or evidence that forged geometry/quotes grant genuine authority.
        let local = quote_append(&valid, frame(0, 6)).unwrap();
        let mut overflow = local;
        overflow.work = Work { k: 0, v: 0, p: u64::MAX };
        assert_eq!(close_append(overflow).unwrap_err(), QuoteError::Bounds);
        let mut overflow = local;
        overflow.inline_peak_bytes = usize::MAX;
        assert_eq!(close_append(overflow).unwrap_err(), QuoteError::Bounds);
        let mut overflow = local;
        overflow.append.as_mut().unwrap().norm_work = u64::MAX;
        assert_eq!(close_append(overflow).unwrap_err(), QuoteError::Bounds);
        let q = close_append(quote_append(&valid, frame(0, 6)).unwrap()).unwrap();
        // Checked numeric comparison only; does not debit, authorize or run body.
        assert_eq!(q.total_work.checked_sub(q.total_work), Some(0));
        assert_eq!((q.total_work - 1).checked_sub(q.total_work), None);
    }

    #[test]
    fn actual_fixed_strings_and_sticky_writer_borrower_custody() {
        use pllm_core::puma::Error;
        for (error, text) in [(Error::Bounds, "PUMA truncation rejected: Bounds"),
            (Error::Allocation, "PUMA truncation rejected: Allocation"),
            (Error::Binding, "PUMA truncation rejected: Binding"),
            (Error::Role, "PUMA truncation rejected: Role"),
            (Error::Phase, "PUMA truncation rejected: Phase"),
            (Error::Shape, "PUMA truncation rejected: Shape"),
            (Error::Entropy, "PUMA truncation rejected: Entropy"),
            (Error::Retired, "PUMA truncation rejected: Retired")] {
            assert_eq!(compact_norm_error(error), text);
            assert_eq!(compact_norm_error(error), error.to_string()); // test only
        }
        for (error, text) in [(PublicWriteError::Closed, "public snapshot writer is closed"),
            (PublicWriteError::Bounds, "public snapshot chunk exceeds bounds"),
            (PublicWriteError::Io, "public snapshot write failed")] {
            assert_eq!(compact_write_error(error), text);
        }
        let bytes: Vec<_> = [1f32, 2.].into_iter().flat_map(f32::to_le_bytes).collect();
        for closed in [false, true] {
            let mut writer = PublicFileWriter::new_computed(8).unwrap();
            if closed { assert_eq!(writer.write_typed(&[]), Err(PublicWriteError::Bounds)); }
            let mut scan = Scan::new(2, None).unwrap();
            assert_eq!(scan.append(0, &bytes, &mut writer, None, None).unwrap_err(),
                if closed { "public snapshot writer is closed" } else { "public snapshot chunk exceeds bounds" });
            assert!(scan.retired);
            assert_eq!(writer.write_typed(&[0; 8]), Err(PublicWriteError::Closed));
            assert_eq!(scan.append(0, &bytes, &mut writer, None, None).unwrap_err(), "retired compact source scan");
        }
        for broken_norm in [false, true] {
            let mut scan = Scan::new(2, None).unwrap();
            let mut writer = PublicFileWriter::new_computed(16).unwrap();
            let mut gamma = [0; 2];
            let mut norms = source_norms::BlockScan::new(if broken_norm { 1 } else { 2 }, 1, 1).unwrap();
            let input: Vec<_> = [1f32, if broken_norm { 2. } else { f32::NAN }]
                .into_iter().flat_map(f32::to_le_bytes).collect();
            let error = scan.append(0, &input, &mut writer, Some(&mut gamma), Some(&mut norms)).unwrap_err();
            assert_eq!(error, if broken_norm { "PUMA truncation rejected: Shape" }
                else { "replicated Q18 source range" });
            assert!(scan.retired);
            assert_eq!(gamma, [ONE, 0]);
            assert!(norms.finish().is_err());
            // Test-only observation of still-open borrowed writer. Never publish
            // provisional output; enclosing collector must discard these owners.
            writer.write_typed(&[0; 16]).unwrap();
            drop(writer);
        }
    }
}
