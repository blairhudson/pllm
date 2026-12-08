//! Fixed D8 gate lowerings. Public intervals are caller assumptions, not verified
//! checkpoint provenance or secret membership checks. Every numeric obligation is
//! checked before constructing tables; no assertion digest replaces these checks.
use super::super::{
    conversions::{Operation, SignedRange},
    Budget, Error,
};
use super::{source_tables, Builder, Plan, Value};
use sha2::{Digest, Sha256};

const PROFILE: &[u8] = b"fusefss.source-derived-ring50-q12.v1";
const HALF: i128 = 1i128 << 49;
// Contract/width encoding plus two fixed row work arrays coexist with Builder.
// Reserve this public stack workspace too; retained plan owners charge separately.
const LOWERING_SCRATCH_BYTES: usize = 64 * 1024;

/// Inclusive public bounds on reconstructed integer codes. Not an input validator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputRange {
    pub min: i64,
    pub max: i64,
}

impl InputRange {
    fn checked(self) -> Result<(i128, i128), Error> {
        let lo = i128::from(self.min);
        let hi = i128::from(self.max);
        if lo > hi {
            return Err(Error::Domain);
        }
        signed50(lo)?;
        signed50(hi)?;
        Ok((lo, hi))
    }
}

/// Positions in Plan's returned share vector, never internal node identifiers.
/// Production plans expose only `final_outputs`. Extra fixture fields exist only
/// in test builds and still remain shares until test-only reconstruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputLayout {
    pub final_outputs: std::ops::Range<usize>,
    #[cfg(test)]
    pub intermediates: Vec<(&'static str, std::ops::Range<usize>)>,
}

fn signed50(x: i128) -> Result<i128, Error> {
    if (-HALF..HALF).contains(&x) {
        Ok(x)
    } else {
        Err(Error::Domain)
    }
}
fn add(a: i128, b: i128) -> Result<i128, Error> {
    signed50(a.checked_add(b).ok_or(Error::Domain)?)
}
fn sub(a: i128, b: i128) -> Result<i128, Error> {
    signed50(a.checked_sub(b).ok_or(Error::Domain)?)
}
fn mul(a: i128, b: i128) -> Result<i128, Error> {
    signed50(a.checked_mul(b).ok_or(Error::Domain)?)
}

fn source_digest() -> [u8; 32] {
    source_tables::source_digest()
}

fn builder<'a>(
    gate: &[u8],
    ranges: &[InputRange],
    active: &[bool],
    parameter: usize,
    budget: &'a Budget,
) -> Result<Builder<'a>, Error> {
    builder_source(gate, ranges, active, parameter, budget, source_digest())
}
fn builder_source<'a>(
    gate: &[u8],
    ranges: &[InputRange],
    active: &[bool],
    parameter: usize,
    budget: &'a Budget,
    source: [u8; 32],
) -> Result<Builder<'a>, Error> {
    builder_source_with_values(gate, ranges, active, parameter, budget, source, None)
}

fn builder_source_with_values<'a>(
    gate: &[u8],
    ranges: &[InputRange],
    active: &[bool],
    parameter: usize,
    budget: &'a Budget,
    source: [u8; 32],
    values: Option<(usize, InputRange)>,
) -> Result<Builder<'a>, Error> {
    // Internally computed commitment to numerically checked metadata. This is
    // not a caller-supplied proof digest. Streaming avoids unreserved buffers and
    // preserves Builder's fixed contract-size ceiling for full 1024-entry rows.
    let mut contract = Sha256::new();
    for bytes in [PROFILE, b"\0caller-assumed-inclusive-ranges\0", gate] {
        contract.update((bytes.len() as u64).to_le_bytes());
        contract.update(bytes);
    }
    contract.update((ranges.len() as u64).to_le_bytes());
    contract.update((parameter as u64).to_le_bytes());
    for range in ranges {
        for value in [range.min, range.max] {
            contract.update(value.to_le_bytes());
        }
    }
    for &bit in active {
        contract.update([u8::from(bit)]);
    }
    let mut input_count = ranges.len();
    if let Some((channels, value_range)) = values {
        contract.update((channels as u64).to_le_bytes());
        contract.update(value_range.min.to_le_bytes());
        contract.update(value_range.max.to_le_bytes());
        input_count = input_count
            .checked_mul(channels.checked_add(1).ok_or(Error::Resource)?)
            .ok_or(Error::Resource)?;
    }
    static WIDTHS: [u8; super::MAX_INPUTS] = [50; super::MAX_INPUTS];
    let widths = WIDTHS.get(..input_count).ok_or(Error::Resource)?;
    Builder::new(source, &contract.finalize(), widths, budget)
}

fn finish<'a>(
    b: Builder<'a>,
    finals: &[Value],
    intermediates: &[(&'static str, &[Value])],
) -> Result<(Plan<'a>, OutputLayout), Error> {
    #[cfg(not(test))]
    {
        let _ = intermediates;
        Ok((
            b.finish(finals)?,
            OutputLayout {
                final_outputs: 0..finals.len(),
            },
        ))
    }
    #[cfg(test)]
    {
        let mut outputs = finals.to_vec();
        let mut fields = Vec::new();
        for &(name, values) in intermediates {
            let start = outputs.len();
            outputs.extend_from_slice(values);
            fields.push((name, start..outputs.len()));
        }
        Ok((
            b.finish(&outputs)?,
            OutputLayout {
                final_outputs: 0..finals.len(),
                intermediates: fields,
            },
        ))
    }
}

fn tr_positive(b: &mut Builder<'_>, x: Value, shift: u8) -> Result<Value, Error> {
    let x = b.convert(
        x,
        Operation::Tr {
            shift,
            range: SignedRange::full_ring(50)?,
        },
        50 - shift,
    )?;
    b.convert(x, Operation::ZeroExtend, 50)
}

/// Source-effective signed38/Q12 SiLU, retaining ORIGINAL input in Phi.
pub fn silu(range: InputRange, budget: &Budget) -> Result<(Plan<'_>, OutputLayout), Error> {
    silu_inner(range, None, budget, None)
}
/// Same immutable schedule/numeric identity, retaining a request-owned source
/// Table rather than copying/hashing its payload at every scalar invocation.
pub fn silu_cached<'a>(
    range: InputRange,
    cache: &super::cache::SourceTableCache<'a>,
) -> Result<(Plan<'a>, OutputLayout), Error> {
    silu_inner(range, None, cache.budget(), Some(cache))
}

/// Source SiLU followed by a shared multiply and Q24-to-Q12 signed floor.
/// The split rescale is the same numerical contract with two conversion gates.
pub fn gated_silu_cached<'a>(
    gate: InputRange,
    up: InputRange,
    split_rescale: bool,
    cache: &super::cache::SourceTableCache<'a>,
) -> Result<(Plan<'a>, OutputLayout), Error> {
    silu_inner(gate, Some((up, split_rescale)), cache.budget(), Some(cache))
}
fn silu_inner<'a>(
    range: InputRange,
    gated: Option<(InputRange, bool)>,
    budget: &'a Budget,
    cache: Option<&super::cache::SourceTableCache<'a>>,
) -> Result<(Plan<'a>, OutputLayout), Error> {
    let (lo, hi) = range.checked()?;
    if lo < -(1i128 << 37) || hi >= 1i128 << 37 {
        return Err(Error::Domain);
    }
    let floor_lo = lo.div_euclid(64);
    let floor_hi = hi.div_euclid(64);
    // A signed b-bit floor fits exactly when both floor_hi and !floor_lo
    // fit in b-1 unsigned bits. Keep at least the table's 10 index bits.
    let magnitude = floor_hi.max(!floor_lo) as u64;
    let floor_bits = (65 - magnitude.leading_zeros()).max(10) as u8;
    let clamp = floor_lo.abs().max(floor_hi.abs()) > 1023;
    sub(lo.min(0), 65_536)?;
    signed50(hi.max(0))?;
    let _scratch = budget.reserve(LOWERING_SCRATCH_BYTES)?;
    let revision = cache.map_or_else(source_digest, |c| c.numeric_revision());
    let mut b = if let Some((up, split)) = gated {
        let (up_lo, up_hi) = up.checked()?;
        // The source table's nonnegative correction is below 16 Q12 units.
        // Conservatively bound both endpoints of the raw signed multiply.
        let silu_lo = -(16 * 4096);
        let silu_hi = hi.max(0);
        for x in [silu_lo, silu_hi] {
            for y in [up_lo, up_hi] {
                mul(x, y)?;
            }
        }
        builder_source(
            b"gated-silu",
            &[range, up],
            &[],
            usize::from(split),
            budget,
            revision,
        )?
    } else {
        builder_source(b"silu", &[range], &[], 0, budget, revision)?
    };
    let table = match cache {
        Some(c) => b.source_table(c, super::cache::Kind::Silu)?,
        None => b.table(50, source_tables::silu())?,
    };
    let original = b.input(0)?;
    let input_bits = floor_bits + 6;
    let narrowed = b.narrow(original, input_bits)?;
    let y = b.convert(
        narrowed,
        Operation::Tr {
            shift: 6,
            range: SignedRange::full_ring(input_bits)?,
        },
        floor_bits,
    )?;
    let negative = b.lt_signed_xor(y, 0)?;
    let index_sign = b.b2a(negative, floor_bits)?;
    let index_zero = b.constant(floor_bits, 0)?;
    let negated = b.sub(index_zero, y)?;
    // The absolute value of the signed minimum fits as an unsigned word.
    let absolute = b.select(index_sign, negated, y)?;
    let index = if clamp {
        let in_table = b.lt_unsigned(absolute, 1024)?;
        let cap = b.constant(floor_bits, 1023)?;
        b.select(in_table, absolute, cap)?
    } else {
        absolute
    };
    let correction = b.bounded_table_lookup(index, table)?;
    let output_sign = b.b2a(negative, 50)?;
    let zero = b.constant(50, 0)?;
    let selected = b.select(output_sign, zero, original)?;
    let result = b.sub(selected, correction)?;
    if let Some((_, split)) = gated {
        let up = b.input(1)?;
        let product = b.multiply(result, up)?;
        let result = if split {
            let truncated = b.convert(
                product,
                Operation::Tr {
                    shift: 12,
                    range: SignedRange::full_ring(50)?,
                },
                38,
            )?;
            b.convert(
                truncated,
                Operation::SignExtend {
                    range: SignedRange::full_ring(38)?,
                },
                50,
            )?
        } else {
            b.convert(
                product,
                Operation::Ars {
                    shift: 12,
                    range: SignedRange::full_ring(50)?,
                },
                50,
            )?
        };
        return finish(b, &[result], &[]);
    }
    finish(b, &[result], &[("floor", &[y]), ("index", &[index])])
}

fn check_nexp(range: InputRange) -> Result<(), Error> {
    let (lo, hi) = range.checked()?;
    if lo < 0 || hi > 65535 {
        return Err(Error::Domain);
    }
    mul(4096, 4096)?;
    Ok(())
}

fn nexp_node(b: &mut Builder<'_>, c: Value, tables: (usize, usize)) -> Result<Value, Error> {
    let low = b.narrow(c, 8)?;
    let low = b.convert(low, Operation::ZeroExtend, 50)?;
    let high = tr_positive(b, c, 8)?;
    let a = b.lookup(low, tables.0)?;
    let d = b.lookup(high, tables.1)?;
    let product = b.multiply(a, d)?;
    tr_positive(b, product, 12)
}

/// Exact source nExp on unsigned C in [0,65535], Q12 output.
pub fn nexp(range: InputRange, budget: &Budget) -> Result<(Plan<'_>, OutputLayout), Error> {
    check_nexp(range)?;
    let _scratch = budget.reserve(LOWERING_SCRATCH_BYTES)?;
    let mut b = builder(b"nexp", &[range], &[], 0, budget)?;
    let tables = (
        b.table(50, source_tables::exp0())?,
        b.table(50, source_tables::exp1())?,
    );
    let c = b.input(0)?;
    let result = nexp_node(&mut b, c, tables)?;
    finish(b, &[result], &[])
}

fn reciprocal_table(b: &mut Builder<'_>, k: usize, budget: &Budget) -> Result<usize, Error> {
    let values = source_tables::reciprocal(k, budget)?;
    b.table(50, &values)
}

/// Reciprocal of Q6 denominator; public k binds full table including sentinel.
pub fn reciprocal(
    k: usize,
    range: InputRange,
    budget: &Budget,
) -> Result<(Plan<'_>, OutputLayout), Error> {
    source_tables::reciprocal_q(k)?;
    let (lo, hi) = range.checked()?;
    let upper = mul(64, k as i128)?;
    if lo < 64 || hi > upper {
        return Err(Error::Domain);
    }
    let _scratch = budget.reserve(LOWERING_SCRATCH_BYTES)?;
    let mut b = builder(b"reciprocal", &[range], &[], k, budget)?;
    let table = reciprocal_table(&mut b, k, budget)?;
    let z = b.input(0)?;
    let result = b.lookup(z, table)?;
    finish(b, &[result], &[])
}

fn check_softmax(ranges: &[InputRange], active: &[bool]) -> Result<usize, Error> {
    if ranges.is_empty() || ranges.len() > 1024 || ranges.len() != active.len() {
        return Err(Error::Domain);
    }
    let mut lo = HALF;
    let mut hi = -HALF;
    let mut k = 0;
    for (&range, &enabled) in ranges.iter().zip(active) {
        let (a, z) = range.checked()?;
        if enabled {
            lo = lo.min(a);
            hi = hi.max(z);
            k += 1;
        }
    }
    source_tables::reciprocal_q(k)?;
    let span = sub(hi, lo)?;
    // Protected max compares signed differences, and Phi evaluates yes-no.
    signed50(-span)?;
    mul(4096, k as i128)?;
    mul(4096, 4096)?;
    add(0, mul(4096, k as i128)?)?;
    Ok(k)
}

/// Full source row softmax under public causal mask. Masked entries are never
/// compared, exponentiated, or accumulated. No output renormalization.
pub fn softmax<'a>(
    ranges: &[InputRange],
    active: &[bool],
    budget: &'a Budget,
) -> Result<(Plan<'a>, OutputLayout), Error> {
    softmax_inner(ranges, active, budget, None, None)
}
/// Cached source constants only; every lookup/input still receives fresh native
/// material and executes every original public-table evaluation.
pub fn softmax_cached<'a>(
    ranges: &[InputRange],
    active: &[bool],
    cache: &super::cache::SourceTableCache<'a>,
) -> Result<(Plan<'a>, OutputLayout), Error> {
    softmax_inner(ranges, active, cache.budget(), Some(cache), None)
}

/// Source softmax followed by a shared weighted value sum. Inputs are Q12
/// scores followed by token-major Q12 values (`scores.len() × channels`).
/// Only the Q24 context is returned, with no opening of probability weights
/// or extra truncation. `value_range` is an assumed public bound at ingress.
pub fn attention_value_cached<'a>(
    scores: &[InputRange],
    active: &[bool],
    channels: usize,
    value_range: InputRange,
    cache: &super::cache::SourceTableCache<'a>,
) -> Result<(Plan<'a>, OutputLayout), Error> {
    softmax_inner(
        scores,
        active,
        cache.budget(),
        Some(cache),
        Some((channels, value_range)),
    )
}

/// Consume additive Q12 probability shares and token-major Q12 value shares
/// from a separate circuit. Only the Q24 context shares leave this circuit.
/// Active probabilities must reconstruct to codes in `[0, 4096]`.
pub fn weighted_values<'a>(
    active: &[bool],
    channels: usize,
    value_range: InputRange,
    budget: &'a Budget,
) -> Result<(Plan<'a>, OutputLayout), Error> {
    const PROBABILITY_RANGES: [InputRange; 1024] = [InputRange { min: 0, max: 4096 }; 1024];
    let ranges = PROBABILITY_RANGES
        .get(..active.len())
        .ok_or(Error::Domain)?;
    let k = check_softmax(ranges, active)?;
    check_value_sum(k, channels, value_range)?;
    let _scratch = budget.reserve(LOWERING_SCRATCH_BYTES)?;
    let mut b = builder_source_with_values(
        b"weighted-values-q24",
        ranges,
        active,
        k,
        budget,
        source_digest(),
        Some((channels, value_range)),
    )?;
    let zero = b.constant(50, 0)?;
    let mut probabilities = [zero; 1024];
    for (token, &enabled) in active.iter().enumerate() {
        if enabled {
            probabilities[token] = b.input(token)?;
        }
    }
    value_sum(b, active, channels, zero, &probabilities[..active.len()])
}

fn check_value_sum(k: usize, channels: usize, value_range: InputRange) -> Result<(), Error> {
    if !(1..=4096).contains(&channels) {
        return Err(Error::Domain);
    }
    let (lo, hi) = value_range.checked()?;
    // Bound every partial sum, including when all tokens have the same sign.
    mul(4096 * k as i128, lo.abs().max(hi.abs()))?;
    Ok(())
}

fn value_sum<'a>(
    mut b: Builder<'a>,
    active: &[bool],
    channels: usize,
    zero: Value,
    probabilities: &[Value],
) -> Result<(Plan<'a>, OutputLayout), Error> {
    let mut context = Vec::with_capacity(channels);
    for channel in 0..channels {
        let mut sum = zero;
        for (token, &enabled) in active.iter().enumerate() {
            if enabled {
                let value = b.input(active.len() + token * channels + channel)?;
                let weighted = b.multiply(probabilities[token], value)?;
                sum = b.add(sum, weighted)?;
            }
        }
        context.push(sum);
    }
    finish(b, &context, &[])
}

fn softmax_inner<'a>(
    ranges: &[InputRange],
    active: &[bool],
    budget: &'a Budget,
    cache: Option<&super::cache::SourceTableCache<'a>>,
    values: Option<(usize, InputRange)>,
) -> Result<(Plan<'a>, OutputLayout), Error> {
    let k = check_softmax(ranges, active)?;
    if let Some((channels, value_range)) = values {
        check_value_sum(k, channels, value_range)?;
    }
    let _scratch = budget.reserve(LOWERING_SCRATCH_BYTES)?;
    let gate: &[u8] = if values.is_some() {
        b"softmax-weighted-values-q24"
    } else {
        b"softmax-public-causal-mask"
    };
    let mut b = builder_source_with_values(
        gate,
        ranges,
        active,
        k,
        budget,
        cache.map_or_else(source_digest, |c| c.numeric_revision()),
        values,
    )?;
    let (tables, inverse_table) = match cache {
        Some(c) => (
            (
                b.source_table(c, super::cache::Kind::Exp0)?,
                b.source_table(c, super::cache::Kind::Exp1)?,
            ),
            b.source_table(c, super::cache::Kind::Reciprocal { k })?,
        ),
        None => (
            (
                b.table(50, source_tables::exp0())?,
                b.table(50, source_tables::exp1())?,
            ),
            reciprocal_table(&mut b, k, budget)?,
        ),
    };
    let zero = b.constant(50, 0)?;
    let first = active.iter().position(|&bit| bit).ok_or(Error::Domain)?;
    let mut maximum = b.input(first)?;
    for (i, &enabled) in active.iter().enumerate().skip(first + 1) {
        if !enabled {
            continue;
        }
        let x = b.input(i)?;
        let difference = b.sub(x, maximum)?;
        let less = b.lt_signed(difference, 0)?;
        maximum = b.select(less, maximum, x)?;
    }
    let cap = b.constant(50, 65535)?;
    let mut exps = [zero; 1024];
    let mut total = zero;
    for (i, &enabled) in active.iter().enumerate() {
        if !enabled {
            continue;
        }
        let x = b.input(i)?;
        let difference = b.sub(maximum, x)?;
        let small = b.lt_unsigned(difference, 65536)?;
        let c = b.select(small, difference, cap)?;
        exps[i] = nexp_node(&mut b, c, tables)?;
        total = b.add(total, exps[i])?;
    }
    let denominator = tr_positive(&mut b, total, 6)?;
    let inverse = b.lookup(denominator, inverse_table)?;
    let mut outputs = [zero; 1024];
    for (i, &enabled) in active.iter().enumerate() {
        if enabled {
            let product = b.multiply(exps[i], inverse)?;
            outputs[i] = tr_positive(&mut b, product, 12)?;
        }
    }
    if let Some((channels, _)) = values {
        return value_sum(b, active, channels, zero, &outputs[..ranges.len()]);
    }
    finish(
        b,
        &outputs[..ranges.len()],
        &[
            ("exp", &exps[..ranges.len()]),
            ("denominator", &[denominator]),
            ("reciprocal", &[inverse]),
        ],
    )
}

#[cfg(test)]
#[path = "gates_tests.rs"]
mod tests;
