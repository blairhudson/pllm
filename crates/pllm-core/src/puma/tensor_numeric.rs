//! Source-ordered reciprocal/rsqrt graphs and public conditional range proofs.
//!
//! A partition by the ORIGINAL input exponent is public proof machinery only.
//! Every runtime executes the same graph; no exponent or selected box is opened.
use super::super::FRACTION_BITS;
use super::*;
use crate::fixed_point::encode_signed_toward_zero;

pub(super) const ONE: i64 = 1 << 18;
const DOMAINS: usize = 36;
const EQUAL_ZERO_SHIFTS: [u8; 6] = [32, 16, 8, 4, 2, 1];

#[path = "tensor_numeric_rsqrt_static.rs"]
mod rsqrt_static;

// Actual encoded Q18 polynomial, shared by emission and both bound proofs.
const RSQRT_COEFFICIENTS: [i64; 5] = [1086023, -4057974, 10085068, -13072088, 6823457];

#[cfg(test)]
thread_local! {
    static EQUAL_ZERO_FACTORY_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn equal_zero_factory_attempts() -> usize {
    EQUAL_ZERO_FACTORY_ATTEMPTS.with(|count| count.get())
}

/// One native-owned recipe for both instruction emission and pure work
/// traversal. Deliberately private and specific to legacy full-ring EqualZero;
/// bounded equality and its different conversion/codec are not this factory.
trait EqualZeroSink {
    type Value: Copy;
    fn bits(&mut self, input: Self::Value) -> Result<Self::Value, Error>;
    fn map(&mut self, input: Self::Value, map: BitMap) -> Result<Self::Value, Error>;
    fn or(&mut self, left: Self::Value, right: Self::Value) -> Result<Self::Value, Error>;
    fn arithmetic_bit(&mut self, input: Self::Value) -> Result<Self::Value, Error>;
    fn complement(&mut self, input: Self::Value) -> Result<Self::Value, Error>;
}

fn equal_zero_recipe<S: EqualZeroSink>(sink: &mut S, input: S::Value) -> Result<S::Value, Error> {
    let mut bits = sink.bits(input)?;
    for shift in EQUAL_ZERO_SHIFTS {
        let other = sink.map(bits, BitMap::ShiftRight(shift))?;
        bits = sink.or(bits, other)?;
    }
    let bit = sink.map(bits, BitMap::LowBits(1))?;
    let nonzero = sink.arithmetic_bit(bit)?;
    sink.complement(nonzero)
}

impl EqualZeroSink for Builder {
    type Value = Value;
    fn bits(&mut self, input: Value) -> Result<Value, Error> {
        Builder::bits(self, input)
    }
    fn map(&mut self, input: Value, map: BitMap) -> Result<Value, Error> {
        self.bit_map(input, map)
    }
    fn or(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        self.bit_or(left, right)
    }
    fn arithmetic_bit(&mut self, input: Value) -> Result<Value, Error> {
        self.from_bit(input)
    }
    fn complement(&mut self, input: Value) -> Result<Value, Error> {
        self.affine(input, None, affine(-1, 0, 1))
    }
}

#[derive(Clone, Copy)]
enum EqualityWorkValue {
    Arithmetic,
    Bits(u8),
}

impl EqualityWorkValue {
    fn width(self) -> Result<u8, Error> {
        match self {
            Self::Bits(width) => Ok(width),
            Self::Arithmetic => Err(Error::Binding),
        }
    }
}

struct EqualityWork {
    lanes: usize,
    total: WorkBudget,
}

impl EqualityWork {
    fn include(&mut self, work: WorkBudget) -> Result<(), Error> {
        self.total = self.total.checked_add(work)?;
        Ok(())
    }
}

impl EqualZeroSink for EqualityWork {
    type Value = EqualityWorkValue;
    fn bits(&mut self, input: Self::Value) -> Result<Self::Value, Error> {
        if !matches!(input, EqualityWorkValue::Arithmetic) {
            return Err(Error::Binding);
        }
        self.include(WorkBudget::conversion(self.lanes, false)?)?;
        Ok(EqualityWorkValue::Bits(64))
    }
    fn map(&mut self, input: Self::Value, map: BitMap) -> Result<Self::Value, Error> {
        let width = map.width(input.width()?)?;
        self.include(WorkBudget::local())?;
        Ok(EqualityWorkValue::Bits(width))
    }
    fn or(&mut self, left: Self::Value, right: Self::Value) -> Result<Self::Value, Error> {
        let width = left.width()?.max(right.width()?);
        self.include(WorkBudget::bit_or(self.lanes, width)?)?;
        Ok(EqualityWorkValue::Bits(width))
    }
    fn arithmetic_bit(&mut self, input: Self::Value) -> Result<Self::Value, Error> {
        let width = input.width()?;
        if width > 1 {
            return Err(Error::Bounds);
        }
        self.include(WorkBudget::from_boolean(self.lanes, width)?)?;
        Ok(EqualityWorkValue::Arithmetic)
    }
    fn complement(&mut self, input: Self::Value) -> Result<Self::Value, Error> {
        if !matches!(input, EqualityWorkValue::Arithmetic) {
            return Err(Error::Binding);
        }
        self.include(WorkBudget::local())?;
        Ok(EqualityWorkValue::Arithmetic)
    }
}

#[derive(Clone)]
struct Ranged {
    value: Value,
    boxes: [Option<Interval>; DOMAINS],
}

fn hull(boxes: &[Option<Interval>; DOMAINS]) -> Result<Interval, Error> {
    let lower = boxes
        .iter()
        .flatten()
        .map(|b| b.lower())
        .min()
        .ok_or(Error::Bounds)?;
    let upper = boxes
        .iter()
        .flatten()
        .map(|b| b.upper())
        .max()
        .ok_or(Error::Bounds)?;
    Interval::new(lower, upper)
}

impl Ranged {
    fn input(value: Value, bounds: Interval, width: u8) -> Result<Self, Error> {
        if bounds.lower() <= 0 || bounds.upper() >= 1_i64 << width {
            return Err(Error::Bounds);
        }
        let boxes = std::array::from_fn(|j| {
            let lower = bounds.lower().max(1 << j);
            let upper = bounds.upper().min((1 << (j + 1)) - 1);
            (lower <= upper).then(|| Interval::new(lower, upper).unwrap())
        });
        Ok(Self { value, boxes })
    }

    fn exact_map<S: attention_work::SoftmaxSink>(
        &self,
        b: &mut S,
        value: Value,
        f: impl Fn(usize) -> i64,
    ) -> Result<Self, Error> {
        let boxes =
            std::array::from_fn(|j| self.boxes[j].map(|_| Interval::new(f(j), f(j)).unwrap()));
        b.refine(value, hull(&boxes)?);
        Ok(Self { value, boxes })
    }

    fn affine<S: attention_work::SoftmaxSink>(
        &self,
        b: &mut S,
        other: Option<&Self>,
        coefficients: Affine,
    ) -> Result<Self, Error> {
        let mut boxes = [None; DOMAINS];
        for (j, slot) in boxes.iter_mut().enumerate() {
            if let Some(left) = self.boxes[j] {
                let right = match other {
                    Some(other) => other.boxes[j].ok_or(Error::Binding)?,
                    None => Interval::new(0, 0)?,
                };
                *slot = Some(coefficients.output_bounds(InputBounds { left, right })?);
            }
        }
        let value = b.affine(self.value, other.map(|r| r.value), coefficients)?;
        b.refine(value, hull(&boxes)?);
        Ok(Self { value, boxes })
    }

    fn product<S: attention_work::SoftmaxSink>(
        &self,
        b: &mut S,
        other: &Self,
        rescale: bool,
    ) -> Result<Self, Error> {
        let mut raw = [None; DOMAINS];
        let mut boxes = [None; DOMAINS];
        for j in 0..DOMAINS {
            if let Some(left) = self.boxes[j] {
                let right = other.boxes[j].ok_or(Error::Binding)?;
                let corners = [
                    i128::from(left.lower()) * i128::from(right.lower()),
                    i128::from(left.lower()) * i128::from(right.upper()),
                    i128::from(left.upper()) * i128::from(right.lower()),
                    i128::from(left.upper()) * i128::from(right.upper()),
                ];
                let range = Interval::new(
                    i64::try_from(*corners.iter().min().unwrap()).map_err(|_| Error::Bounds)?,
                    i64::try_from(*corners.iter().max().unwrap()).map_err(|_| Error::Bounds)?,
                )?;
                raw[j] = Some(range);
                boxes[j] = Some(if rescale {
                    rescaled_bounds(range, 18)?
                } else {
                    range
                });
            }
        }
        let value = b.push(
            Instruction::Product {
                left: self.value,
                right: other.value,
                rescale,
                certified: Some(hull(&raw)?),
            },
            hull(&boxes)?,
            false,
        )?;
        Ok(Self { value, boxes })
    }

    fn rescale<S: attention_work::SoftmaxSink>(&self, b: &mut S, shift: u8) -> Result<Self, Error> {
        let mut boxes = [None; DOMAINS];
        for (slot, source) in boxes.iter_mut().zip(self.boxes) {
            *slot = source.map(|r| rescaled_bounds(r, shift)).transpose()?;
        }
        let value = b.rescale(self.value, shift)?;
        b.refine(value, hull(&boxes)?);
        Ok(Self { value, boxes })
    }
}

pub(super) fn affine(left: i64, right: i64, constant: i64) -> Affine {
    Affine {
        left,
        right,
        constant,
    }
}

impl Builder {
    /// Inclusive frozen public interval guard, safe for every incoming i64 word.
    /// Invalid operands become `fallback` BEFORE any range-dependent arithmetic.
    /// Valid operands are unchanged, not clipped. Both predicate and selection
    /// use a fixed Boolean schedule, with fresh conversions/products charged in
    /// the program budget. The returned arithmetic bit is per lane; compose all
    /// such bits with exact products into request-wide sticky validity.
    pub fn checked_range(
        &mut self,
        input: Value,
        accepted: Interval,
        fallback: i64,
    ) -> Result<CheckedValue, Error> {
        rms_work::checked_recipe(self, input, accepted, fallback)
    }
}

fn rotary_pair(theta: f32, position: u32, width: usize, lane: usize) -> (i64, i64) {
    let frequency = 1.0_f32 / libm::powf(theta, (2 * lane) as f32 / width as f32);
    let angle = position as f32 * frequency;
    // Scaling these bounded binary32 results by 2^18 is exact even in
    // binary32, so widening before scaling preserves the original codes.
    let encode = |value| {
        encode_signed_toward_zero(f64::from(value), FRACTION_BITS.into(), 64)
            .expect("admitted rotary geometry gives finite unit-bounded coefficients")
    };
    (encode(libm::cosf(angle)), encode(libm::sinf(angle)))
}

impl Program {
    pub(crate) fn checked_range_rows(
        rows: usize, width: usize, incoming: Interval, accepted: Interval, fallback: i64,
    ) -> Result<Self, Error> {
        let mut builder = Builder::checked_range_rows(rows, width, incoming)?;
        let input = builder.input();
        let checked = rms_work::checked_recipe(&mut builder, input, accepted, fallback)?;
        builder.finish_checked(checked.safe, checked.valid)
    }

    /// Reduce proven arithmetic bits to one shared AND bit. This is local sum
    /// plus protected sign, not an opening. Use on the validity output of a guard
    /// before multiplying into a persistent request-wide scalar validity bit.
    pub fn all_valid(lanes: usize) -> Result<Self, Error> {
        #[cfg(test)]
        rms_work::entered(2);
        let mut b = Builder::row(lanes, Interval::new(0, 1)?)?;
        b.0.numeric_profile = CHECKED_RANGE_PROFILE;
        let valid = rms_work::all_valid_recipe(&mut b, lanes)?;
        b.finish(valid)
    }

    /// Standalone checked operand program. Consume with Executor::finish_checked;
    /// returns safe operands and secret per-lane validity for compiler composition.
    pub fn checked_range(
        lanes: usize,
        incoming: Interval,
        accepted: Interval,
        fallback: i64,
    ) -> Result<Self, Error> {
        #[cfg(test)]
        rms_work::entered(1);
        let mut b = Builder::new(lanes, incoming)?;
        let checked = b.checked_range(b.input(), accepted, fallback)?;
        b.finish_checked(checked.safe, checked.valid)
    }

    /// Finite binary32 default split-half coefficients, then the Q18
    /// toward-zero boundary. Fixed libm implementation; no private positions.
    pub fn rotary_coefficients(
        theta: f32,
        position: u32,
        width: usize,
    ) -> Result<(Vec<i64>, Vec<i64>), Error> {
        if !theta.is_finite()
            || theta < 1.0
            || width == 0
            || width > MAX_TILE_LANES
            || width % 2 != 0
            || position > 512
        {
            return Err(Error::Bounds);
        }
        let mut cosine = Vec::new();
        let mut sine = Vec::new();
        cosine
            .try_reserve_exact(width / 2)
            .map_err(|_| Error::Allocation)?;
        sine.try_reserve_exact(width / 2)
            .map_err(|_| Error::Allocation)?;
        for i in 0..width / 2 {
            let (c, s) = rotary_pair(theta, position, width, i);
            cosine.push(c);
            sine.push(s);
        }
        Ok((cosine, sine))
    }

    /// The same finite binary32 split-half Q18 coefficients as
    /// [`Self::rotary_coefficients`], written without allocating output storage.
    /// Each destination must have exactly `width / 2` elements. Invalid geometry
    /// returns [`Error::Bounds`]; invalid destination lengths return
    /// [`Error::Shape`]. All checks precede writes to either destination.
    ///
    /// This only fills caller-owned storage. The caller must separately admit
    /// its full backing and construction/return overlap before filling it; this
    /// API supplies no retained-owner quote or execution admission.
    pub fn rotary_coefficients_into(
        theta: f32,
        position: u32,
        width: usize,
        cosine: &mut [i64],
        sine: &mut [i64],
    ) -> Result<(), Error> {
        if !theta.is_finite()
            || theta < 1.0
            || width == 0
            || width > MAX_TILE_LANES
            || width % 2 != 0
            || position > 512
        {
            return Err(Error::Bounds);
        }
        if cosine.len() != width / 2 || sine.len() != width / 2 {
            return Err(Error::Shape);
        }
        for i in 0..width / 2 {
            (cosine[i], sine[i]) = rotary_pair(theta, position, width, i);
        }
        Ok(())
    }

    /// Half-split rotary embedding with explicit public Q18 coefficient rows.
    /// Each row supplies width/2 cosines and sines, repeated across its halves.
    /// The two signed coefficient products rescale separately before addition.
    /// Source/position validation and coefficient encoding precede this API.
    pub fn rotary_half(
        rows: usize,
        width: usize,
        input: Interval,
        cosine: &[i64],
        sine: &[i64],
    ) -> Result<Self, Error> {
        let (b, output) = prepare_rotary_half(rows, width, input, cosine, sine)?;
        b.finish(output)
    }

    /// Shifted, strictly clipped P-N1 softmax. Every eagerly evaluated power is
    /// admitted, including the lanes subsequently masked below -14.
    pub fn softmax(rows: usize, width: usize, input: Interval) -> Result<Self, Error> {
        Ok(Self::softmax_schedule(rows, width, input, false, false, false)?.0)
    }

    /// Range-safe shifted softmax. Secretly replace clipped inputs by zero
    /// before exponentiation, then zero those exponentials before summation.
    /// Retained-domain stochastic equations and the strict cutoff are unchanged;
    /// the additional exact shared product has a distinct program identity.
    pub fn softmax_guarded(rows: usize, width: usize, input: Interval) -> Result<Self, Error> {
        Ok(Self::softmax_schedule(rows, width, input, true, false, false)?.0)
    }

    /// Original guarded schedule with a public proof of each complete row's
    /// nonnegative encoded mass. Denominator partitions cover every rounding;
    /// the certificate does not disclose a selected partition or score.
    pub fn softmax_certified(
        rows: usize,
        width: usize,
        input: Interval,
    ) -> Result<(Self, u64), Error> {
        let (program, mass) = Self::softmax_schedule(rows, width, input, true, true, false)?;
        Ok((program, mass.ok_or(Error::Binding)?))
    }

    pub(super) fn softmax_schedule(
        rows: usize,
        width: usize,
        input: Interval,
        guard_tail: bool,
        certify_mass: bool,
        compact: bool,
    ) -> Result<(Self, Option<u64>), Error> {
        #[cfg(test)]
        attention_work::entered_factory();
        let lanes = attention_work::geometry(rows, width)?;
        let mut b = Builder::row(lanes, input)?;
        if compact {
            b.0.numeric_profile = COMPACT_NONLINEAR_PROFILE;
        }
        let (output, mass) =
            softmax_recipe(&mut b, width, input, guard_tail, certify_mass, compact)?;
        Ok((b.finish(output)?, mass))
    }

    /// Centered, averaged LayerNorm with E(1e-5)=2. Gamma/beta are explicit
    /// public per-column Q18 constants, applied in the approved two-step order.
    pub fn layer_norm(
        rows: usize,
        width: usize,
        input: Interval,
        gamma: &[i64],
        beta: &[i64],
    ) -> Result<Self, Error> {
        Self::layer_norm_schedule(rows, width, input, gamma, beta, false)
    }

    pub(super) fn layer_norm_schedule(
        rows: usize,
        width: usize,
        input: Interval,
        gamma: &[i64],
        beta: &[i64],
        compact: bool,
    ) -> Result<Self, Error> {
        let lanes = rows.checked_mul(width).ok_or(Error::Bounds)?;
        if width == 0 || rows == 0 || gamma.len() != width || beta.len() != width {
            return Err(Error::Shape);
        }
        let mut b = Builder::row(lanes, input)?;
        if compact {
            b.0.numeric_profile = COMPACT_NONLINEAR_PROFILE;
        }
        let x = b.input();
        let inverse_width = ((1.0_f32 / width as f32) * ONE as f32) as i64;
        let sum = b.row_map(x, width, RowMap::Sum)?;
        let raw_mean = b.affine(sum, None, affine(inverse_width, 0, 0))?;
        let mean = b.rescale(raw_mean, 18)?;
        let mean = b.row_map(mean, width, RowMap::Broadcast)?;
        let delta = b.affine(x, Some(mean), affine(1, -1, 0))?;
        let square = b.square(delta)?;
        let variance_sum = b.row_map(square, width, RowMap::Sum)?;
        let raw_variance = b.affine(variance_sum, None, affine(inverse_width, 0, 0))?;
        let variance = b.rescale(raw_variance, 18)?;
        let variance = b.affine(variance, None, affine(1, 0, 2))?;
        let bounds = b.node(variance, false)?.bounds;
        let inverse = rsqrt(&mut b, variance, bounds)?;
        let inverse = b.row_map(inverse, width, RowMap::Broadcast)?;
        let normalized = b.product(delta, inverse, true)?;
        let scales: [Affine; MAX_ROW_LANES] =
            std::array::from_fn(|i| affine(gamma[i % width], 0, 0));
        let scaled = b.affine_lanes(normalized, &scales[..lanes])?;
        let rounded = b.rescale(scaled, 18)?;
        let offsets: [Affine; MAX_ROW_LANES] =
            std::array::from_fn(|i| affine(1, 0, beta[i % width]));
        let output = b.affine_lanes(rounded, &offsets[..lanes])?;
        b.finish(output)
    }

    /// Uncentered RMSNorm under the separately named epsilon-one adaptation.
    /// Square rescaling, reciprocal-width rescaling, rsqrt, normalization and
    /// public gamma rescaling remain distinct stochastic operations. Zero rows
    /// have a positive denominator without opening or selecting on their value.
    pub fn rms_norm(
        rows: usize,
        width: usize,
        input: Interval,
        gamma: &[i64],
    ) -> Result<Self, Error> {
        Self::rms_norm_proof(rows, width, input, gamma, false, None, false)
            .map(|(program, _)| program)
    }

    /// The same RMSNorm arithmetic with a finer public proof of its rsqrt
    /// polynomial. Partitions are compiler-only; runtime never opens a bucket.
    /// Returns a certified squared Euclidean bound for each complete output row.
    pub fn rms_norm_certified(
        rows: usize,
        width: usize,
        input: Interval,
        gamma: &[i64],
    ) -> Result<(Self, u128), Error> {
        Self::rms_norm_proof(rows, width, input, gamma, true, None, false)
    }

    /// Same arithmetic under an additional caller-proved upper bound on each
    /// complete input row's sum of squared encoded integers. Like `input`, this
    /// is a public range obligation; execution never reconstructs it to check.
    pub fn rms_norm_with_input_norm(
        rows: usize,
        width: usize,
        input: Interval,
        gamma: &[i64],
        squared_norm: u128,
    ) -> Result<(Self, u128), Error> {
        Self::rms_norm_proof(rows, width, input, gamma, true, Some(squared_norm), false)
    }

    pub(super) fn rms_norm_proof(
        rows: usize,
        width: usize,
        input: Interval,
        gamma: &[i64],
        partitioned: bool,
        input_norm: Option<u128>,
        compact: bool,
    ) -> Result<(Self, u128), Error> {
        #[cfg(test)]
        rms_work::entered(0);
        let lanes = rms_work::geometry(rows, width, gamma.len())?;
        let mut b = Builder::row(lanes, input)?;
        b.0.numeric_profile = if compact {
            COMPACT_NONLINEAR_PROFILE
        } else {
            RMS_NORM_PROFILE
        };
        let (output, squared) = rms_recipe(&mut b, width, input, gamma, partitioned, input_norm)?;
        Ok((b.finish(output)?, squared))
    }

    pub fn negative(lanes: usize, input: Interval) -> Result<Self, Error> {
        #[cfg(test)]
        negative_work::entered_factory();
        let mut b = Builder::new(lanes, input)?;
        let out = negative_work::recipe(&mut b)?;
        b.finish(out)
    }

    /// Arithmetic equality to zero, with every decision retained as a share.
    pub fn equal_zero(lanes: usize, input: Interval) -> Result<Self, Error> {
        #[cfg(test)]
        EQUAL_ZERO_FACTORY_ATTEMPTS.with(|count| count.set(count.get() + 1));
        let mut b = Builder::new(lanes, input)?;
        let input = b.input();
        let out = equal_zero_recipe(&mut b, input)?;
        b.finish(out)
    }

    /// Logical validation bound for one `resources()` call on the output of
    /// legacy `equal_zero`. This recipe has no extension, so only the common
    /// resource calculation runs. Does not cover factory or caller work and
    /// must not be used for bounded equality or an arbitrary Program.
    pub fn equal_zero_resource_validation_visits() -> Result<u64, Error> {
        // Input, bits, one map + OR per shift, low bits, from_bit, affine.
        Self::resource_calculation_visits(5 + 2 * EQUAL_ZERO_SHIFTS.len())
    }

    /// Exact schedule work/cursors for ONE legacy full-64-bit EqualZero tile,
    /// before constructing any Builder, Program, Arc, or native instruction
    /// array. Runs the same private factory recipe with scalar width/work state
    /// only; no allocation, randomness, source proof or Budget authority.
    ///
    /// Every valid signed Interval is accepted by this factory. Its full-ring
    /// conversion does not specialize to the declared domain, so work is domain
    /// independent. This is NOT equal_zero_bounded's work/codec. Caller must
    /// checked-multiply full invocations, add the separately queried tail and
    /// prior request work, then enforce its limits BEFORE factories/storage.
    /// Native/dependency callframes, physical memory and execution buffers are
    /// not quoted by this work-only API. Existing equal_zero acceptance is not
    /// narrowed by an implicit limits check.
    pub fn equal_zero_work(lanes: usize, _input: Interval) -> Result<WorkBudget, Error> {
        validate_tile_lanes(lanes)?;
        let mut work = EqualityWork {
            lanes,
            total: WorkBudget::default(),
        };
        equal_zero_recipe(&mut work, EqualityWorkValue::Arithmetic)?;
        Ok(work.total)
    }

    /// Minimum positive public quotient width proving equality to zero on the
    /// inclusive interval. Every nonzero multiple of 2^k must be excluded; this
    /// also handles intervals not containing zero without overestimating width.
    pub fn equality_width(input: Interval) -> u8 {
        let lower = i128::from(input.lower());
        let upper = i128::from(input.upper());
        for bits in 1..=64 {
            let modulus = 1_i128 << bits;
            let first = -(-lower).div_euclid(modulus);
            let last = upper.div_euclid(modulus);
            if first > last || (first == 0 && last == 0) {
                return bits;
            }
        }
        unreachable!("signed i64 interval contains no nonzero multiple of 2^64")
    }

    /// Exact equality under a caller-proved public incoming interval, with a
    /// separately bound quotient-ring conversion. This is not a private range
    /// check: values violating that proof may alias zero. For lookup differences
    /// [-151935,151935], width 18 suffices; signed shares themselves remain full
    /// ring64 words until the conversion's correct component-wise ring reduction.
    /// This constructor also selects the distinct compact nominal-bit wire
    /// contract: both Boolean components are projected before encoding, while
    /// arithmetic OT payloads retain all 64 bits. No legacy codec is changed.
    pub fn equal_zero_bounded(lanes: usize, input: Interval) -> Result<Self, Error> {
        let width = Self::equality_width(input);
        let mut b = Builder::new(lanes, input)?;
        b.0.numeric_profile = BOUNDED_EQUALITY_PROFILE;
        let mut bits = b.push(
            Instruction::LowBits(b.input(), width),
            Interval::new(0, 0)?,
            true,
        )?;
        // LowBits masks after each reduction, shrinking actual Boolean backing
        // widths and their PRSS fills, not just the number of source-level loops.
        let mut remaining = width;
        while remaining > 1 {
            let half = remaining.div_ceil(2);
            let other = b.bit_map(bits, BitMap::ShiftRight(half))?;
            bits = b.push(
                Instruction::BitOrLow(bits, other, half),
                Interval::new(0, 0)?,
                true,
            )?;
            remaining = half;
        }
        let nonzero = b.from_bit(bits)?;
        let out = b.affine(nonzero, None, affine(-1, 0, 1))?;
        b.finish(out)
    }

    /// Positive source Q18 reciprocal. Exponent selection remains shared; the
    /// native range proof covers every public input bucket and every rounding.
    pub fn reciprocal(lanes: usize, input: Interval) -> Result<Self, Error> {
        let mut b = Builder::new(lanes, input)?;
        let output = reciprocal(&mut b, Value(0), input)?;
        b.finish(output)
    }

    /// Source Q18 rsqrt, including sequential U powers, one accumulated
    /// polynomial rescale, and the 724/512 integer exponent compensation.
    pub fn rsqrt(lanes: usize, input: Interval) -> Result<Self, Error> {
        let mut b = Builder::new(lanes, input)?;
        let output = rsqrt(&mut b, Value(0), input)?;
        b.finish(output)
    }
}

/// The actual factory recipe, shared with fixed-metadata work preflight. Bounds
/// refinements and reciprocal proof cells remain here, not in the work sink.
pub(super) fn softmax_recipe<S: attention_work::SoftmaxSink>(
    b: &mut S,
    width: usize,
    input: Interval,
    guard_tail: bool,
    certify_mass: bool,
    compact: bool,
) -> Result<(Value, Option<u64>), Error> {
    let x = b.input();
    let mut maximum = x;
    let mut offset = 1;
    while offset < width {
        let other = b.row_map(maximum, width, RowMap::Rotate(offset))?;
        let difference = b.affine(maximum, Some(other), affine(1, -1, 0))?;
        let bit = if compact {
            b.sign_compact(difference)?
        } else {
            b.sign(difference)?
        };
        let bit = b.from_bit(bit)?;
        maximum = select(b, bit, other, maximum)?;
        // Exact secret selection narrows to the original public input box.
        b.refine(maximum, input);
        offset *= 2;
    }
    let z = b.affine(x, Some(maximum), affine(1, -1, 0))?;
    let lower = input
        .lower()
        .checked_sub(input.upper())
        .ok_or(Error::Bounds)?;
    b.refine(z, Interval::new(lower, 0)?);
    let keep = if guard_tail {
        Some(softmax_keep(b, z)?)
    } else {
        None
    };
    let safe_z = if let Some(keep) = keep {
        let safe = b.product(z, keep, false)?;
        // keep=1 iff z>-14*ONE; otherwise safe=0, without opening a lane.
        b.refine(safe, Interval::new(lower.max(-14 * ONE + 1), 0)?);
        safe
    } else {
        z
    };
    let reduced = b.rescale(safe_z, 5)?;
    let mut exp = b.affine(reduced, None, affine(1, 0, ONE))?;
    for _ in 0..5 {
        exp = b.square(exp)?;
    }
    let keep = match keep {
        Some(keep) => keep,
        None => softmax_keep(b, z)?,
    };
    let exp = b.product(exp, keep, false)?;
    let total = b.row_map(exp, width, RowMap::Sum)?;
    let upper = b.node(total, false)?.bounds.upper();
    // At least one exact maximum survives clipping with exp=ONE.
    let total_range = Interval::new(ONE, upper)?;
    b.refine(total, total_range);
    let inverse = reciprocal(b, total, total_range)?;
    let mass = if certify_mass {
        let (range, product) = reciprocal_mass_bounds(total_range)?;
        b.refine(inverse, range);
        Some(
            u64::try_from(
                (i128::from(product.upper()) + width as i128 * i128::from(ONE - 1))
                    / i128::from(ONE),
            )
            .map_err(|_| Error::Bounds)?,
        )
    } else {
        None
    };
    let inverse = b.row_map(inverse, width, RowMap::Broadcast)?;
    let output = b.product(exp, inverse, true)?;
    Ok((output, mass))
}

fn softmax_keep<S: attention_work::SoftmaxSink>(b: &mut S, z: Value) -> Result<Value, Error> {
    let threshold = b.affine(z, None, affine(-1, 0, -14 * ONE))?;
    let keep = if b.compact() {
        b.sign_compact(threshold)?
    } else {
        b.sign(threshold)?
    };
    b.from_bit(keep)
}

// Shared prepare-through-recipe boundary only. Acquisition and any error/unwind
// here still have legacy local custody; only the returned Builder can be moved
// into a resident finish slot. Preserve geometry -> Builder -> domain -> recipe.
pub(super) fn prepare_rotary_half(
    rows: usize,
    width: usize,
    input: Interval,
    cosine: &[i64],
    sine: &[i64],
) -> Result<(Builder, Value), Error> {
    #[cfg(test)]
    rotary_work::entered_factory();
    let lanes = rotary_work::geometry(rows, width, cosine.len(), sine.len())?;
    let mut b = Builder::new(lanes, input)?;
    rotary_work::validate_coefficients(cosine, sine)?;
    let output = rotary_work::recipe(&mut b, width, cosine, sine)?;
    Ok((b, output))
}

/// The actual RMS factory, after its original geometry/profile initialization.
/// Work preflight shares every normalization, gamma and output-proof step.
pub(super) fn rms_recipe<S: rms_work::RmsSink>(
    b: &mut S,
    width: usize,
    input: Interval,
    gamma: &[i64],
    partitioned: bool,
    input_norm: Option<u128>,
) -> Result<(Value, u128), Error> {
    let (normalized, radius) = rms_normalization(b, width, input, partitioned, input_norm)?;
    let scaled = b.gamma(normalized, width, gamma)?;
    let output = b.rescale(scaled, 18)?;
    let squared = if partitioned {
        let gamma = gamma
            .iter()
            .map(|v| v.unsigned_abs())
            .max()
            .ok_or(Error::Shape)?;
        let radius = radius
            .checked_mul(u128::from(gamma))
            .ok_or(Error::Bounds)?
            .div_ceil(ONE as u128)
            .checked_add(ceil_sqrt(width as u128))
            .ok_or(Error::Bounds)?;
        radius.checked_mul(radius).ok_or(Error::Bounds)?
    } else {
        0
    };
    Ok((output, squared))
}

/// E=sum(x_i^2)<=B in encoded-integer units implies |x_i|<=floor(sqrt(B)).
/// This is a coordinate intersection, NOT a proof that a later row sum fits.
/// No rescaling, rounding down of a real-valued source bound, or profile change.
fn squared_norm_input_bounds(input: Interval, width: usize, bound: u128) -> Result<Interval, Error> {
    let minimum = if input.lower() <= 0 && input.upper() >= 0 {
        0
    } else {
        input.lower().unsigned_abs().min(input.upper().unsigned_abs())
    };
    if u128::from(minimum)
        .pow(2)
        .checked_mul(width as u128)
        .ok_or(Error::Bounds)?
        > bound
    {
        return Err(Error::Bounds);
    }
    // u128::isqrt fits i128 even when it does not fit a signed coordinate.
    let radius = bound.isqrt() as i128;
    let lower = i128::from(input.lower()).max(-radius);
    let upper = i128::from(input.upper()).min(radius);
    Interval::new(
        i64::try_from(lower).map_err(|_| Error::Bounds)?,
        i64::try_from(upper).map_err(|_| Error::Bounds)?,
    )
}

pub(super) fn rms_normalization<S: rms_work::RmsSink>(
    b: &mut S,
    width: usize,
    input: Interval,
    partitioned: bool,
    input_norm: Option<u128>,
) -> Result<(Value, u128), Error> {
    let x = b.input();
    // Both native emission and fixed-work preflight enter this shared recipe.
    // Refine BEFORE the first square: post-sum energy alone cannot rescue a
    // product overflow. Every product/sum/truncation check below still applies.
    let input = match input_norm {
        Some(bound) => squared_norm_input_bounds(input, width, bound)?,
        None => input,
    };
    if input_norm.is_some() {
        b.refine(x, input);
    }
    let square = b.square(x)?;
    let sum = b.row_map(square, width, RowMap::Sum)?;
    if let Some(squared_norm) = input_norm {
        // s_i=TR(x_i^2), so sum(s_i)<=floor((B+n*(Q-1))/Q).
        // Keep the exact squares, ordered sum and original mean rescale.
        let upper = squared_norm
            .checked_add(width as u128 * (ONE - 1) as u128)
            .ok_or(Error::Bounds)?
            / ONE as u128;
        let ordinary = b.node(sum, false)?.bounds;
        let upper = upper.min(ordinary.upper() as u128) as i64;
        b.refine(sum, Interval::new(ordinary.lower(), upper)?);
    }
    let inverse_width = rms_mean_coefficient(width)?;
    let raw_mean = b.affine(sum, None, affine(inverse_width, 0, 0))?;
    let mean = b.rescale(raw_mean, 18)?;
    let denominator = b.affine(mean, None, affine(1, 0, RMS_NORM_EPSILON_Q18))?;
    let bounds = b.node(denominator, false)?.bounds;
    let mut inverse = rsqrt_ranged::<_, false>(b, denominator, bounds, partitioned)?;
    inverse.value = b.row_map(inverse.value, width, RowMap::Broadcast)?;
    // Correlate each row value with its own denominator before multiplying.
    // For Q=2^18, c=E(1/width)>0, S=sum(TR(x_i^2)), d=TR(S*c)+epsilon:
    // d<=hi => S*c < (hi-epsilon+1)*Q and x_i^2 < (S+1)*Q.
    // Every stochastic truncation is floor or ceil, so these inequalities
    // cover every mask. Buckets are public proof cases, never runtime branches.
    let denominator_boxes = Ranged::input(denominator, bounds, 35)?.boxes;
    let mut boxes = [None; DOMAINS];
    let mut radius = 0;
    for (j, bucket) in denominator_boxes.into_iter().enumerate() {
        if let Some(bucket) = bucket {
            let sum_max = ((i128::from(bucket.upper()) - i128::from(RMS_NORM_EPSILON_Q18) + 1)
                * i128::from(ONE)
                - 1)
                / i128::from(inverse_width);
            let square_max =
                u128::try_from((sum_max + 1) * i128::from(ONE) - 1).map_err(|_| Error::Bounds)?;
            let magnitude = i64::try_from(square_max.isqrt()).map_err(|_| Error::Bounds)?;
            let lower = input.lower().max(-magnitude);
            let upper = input.upper().min(magnitude);
            if lower > upper {
                // A loose denominator hull can contain an unreachable bucket.
                inverse.boxes[j] = None;
            } else {
                boxes[j] = Some(Interval::new(lower, upper)?);
                if partitioned {
                    // Sum x_i^2 <= Q*S + width*(Q-1). This is a row proof,
                    // not width copies of the maximum component proof above.
                    let sum_squares = u128::try_from(
                        sum_max * i128::from(ONE) + width as i128 * i128::from(ONE - 1),
                    )
                    .map_err(|_| Error::Bounds)?;
                    let magnitude = u128::from(
                        input
                            .lower()
                            .unsigned_abs()
                            .max(input.upper().unsigned_abs()),
                    );
                    let sum_squares = sum_squares.min(
                        magnitude
                            .checked_mul(magnitude)
                            .and_then(|v| v.checked_mul(width as u128))
                            .ok_or(Error::Bounds)?,
                    );
                    // Both quantities bound E=sum(x_i^2) for THIS complete
                    // ordered input row, in squared encoded-integer units (not
                    // S=sum(TR(x_i^2)), nor a mean or a Q18 energy). The caller's
                    // obligation E<=B holds in every denominator bucket too.
                    // Intersect before inverse^2; do not round B into S again.
                    // This final intersection changes only the returned radius,
                    // never graph bounds, instructions, stochastic truncations
                    // or rsqrt's domain.
                    let sum_squares = match input_norm {
                        Some(bound) => sum_squares.min(bound),
                        None => sum_squares,
                    };
                    let inverse = inverse.boxes[j].ok_or(Error::Bounds)?;
                    let inverse = u128::from(
                        inverse
                            .lower()
                            .unsigned_abs()
                            .max(inverse.upper().unsigned_abs()),
                    );
                    let square = sum_squares
                        .checked_mul(inverse)
                        .and_then(|v| v.checked_mul(inverse))
                        .ok_or(Error::Bounds)?;
                    let bound = ceil_sqrt(square)
                        .div_ceil(ONE as u128)
                        .checked_add(ceil_sqrt(width as u128))
                        .ok_or(Error::Bounds)?;
                    radius = radius.max(bound);
                }
            }
        }
    }
    let normalized = Ranged { value: x, boxes }.product(b, &inverse, true)?.value;
    Ok((normalized, radius))
}

pub(super) fn rms_mean_coefficient(width: usize) -> Result<i64, Error> {
    let coefficient = ((1.0_f32 / width as f32) * ONE as f32) as i64;
    if coefficient <= 0 {
        return Err(Error::Bounds);
    }
    Ok(coefficient)
}

pub(super) fn rms_energy_inverse_bounds(
    domain: Interval,
    workspace: &mut SoftmaxWorkWorkspace,
) -> Result<Interval, Error> {
    workspace.reset(1, domain);
    let inverse = rsqrt_ranged::<_, true>(workspace, Value(0), domain, true)?;
    hull(&inverse.boxes)
}

fn ceil_sqrt(value: u128) -> u128 {
    let root = value.isqrt();
    root + u128::from(root * root != value)
}

pub(super) fn reciprocal<S: attention_work::SoftmaxSink>(
    b: &mut S,
    input: Value,
    bounds: Interval,
) -> Result<Value, Error> {
    let x = Ranged::input(input, bounds, 36)?;
    let highest = b.highest_bit(input, 36)?;
    let reversed = b.bit_map(highest, BitMap::ReverseLowBits(36))?;
    let factor = b.from_boolean(reversed)?;
    let factor = x.exact_map(b, factor, |j| 1 << (35 - j))?;
    let c = x.product(b, &factor, true)?;
    let guess = c.affine(b, None, affine(-2, 0, 763940))?;
    let w = guess.product(b, &factor, true)?;
    let xw = x.product(b, &w, true)?;
    let e = xw.affine(b, None, affine(-1, 0, ONE))?;
    let one_e = e.affine(b, None, affine(1, 0, ONE))?;
    let r = w.product(b, &one_e, true)?;
    let e2 = e.product(b, &e, true)?;
    let one_e2 = e2.affine(b, None, affine(1, 0, ONE))?;
    Ok(r.product(b, &one_e2, true)?.value)
}

/// The six source reciprocal truncations over bounded public subintervals.
/// These are proof cells only; the executable highest-bit circuit is unchanged.
/// Splitting each exponent bucket into at most 256 cells retains the relation
/// between d and r(d), instead of multiplying unrelated whole-domain extrema.
pub(super) fn reciprocal_mass_bounds(bounds: Interval) -> Result<(Interval, Interval), Error> {
    if bounds.lower() < ONE || bounds.upper() >= 1_i64 << 36 {
        return Err(Error::Bounds);
    }
    let mut inverse_lower = i64::MAX;
    let mut inverse_upper = i64::MIN;
    let mut product_lower = i64::MAX;
    let mut product_upper = i64::MIN;
    for j in 18..36 {
        let lower = bounds.lower().max(1 << j);
        let upper = bounds.upper().min((1 << (j + 1)) - 1);
        if lower > upper {
            continue;
        }
        let step = (upper - lower + 256) / 256;
        for start in (lower..=upper).step_by(step as usize) {
            let d = Interval::new(start, upper.min(start + step - 1))?;
            let r = reciprocal_cell(d, j)?;
            let product = InputBounds { left: d, right: r }.product()?;
            inverse_lower = inverse_lower.min(r.lower());
            inverse_upper = inverse_upper.max(r.upper());
            product_lower = product_lower.min(product.lower());
            product_upper = product_upper.max(product.upper());
        }
    }
    if inverse_lower < 0 {
        return Err(Error::Bounds);
    }
    Ok((
        Interval::new(inverse_lower, inverse_upper)?,
        Interval::new(product_lower, product_upper)?,
    ))
}

fn reciprocal_cell(d: Interval, exponent: usize) -> Result<Interval, Error> {
    let multiply = |left, right| InputBounds { left, right }.output();
    let linear = |input, coefficient, constant| {
        affine(coefficient, 0, constant).output_bounds(InputBounds {
            left: input,
            right: Interval::new(0, 0)?,
        })
    };
    let factor = Interval::new(1 << (35 - exponent), 1 << (35 - exponent))?;
    let c = multiply(d, factor)?;
    let guess = linear(c, -2, 763940)?;
    let w = multiply(guess, factor)?;
    let xw = multiply(d, w)?;
    let e = linear(xw, -1, ONE)?;
    let r = multiply(w, linear(e, 1, ONE)?)?;
    let e2 = multiply(e, e)?;
    multiply(r, linear(e2, 1, ONE)?)
}

pub(super) fn rsqrt(b: &mut Builder, input: Value, bounds: Interval) -> Result<Value, Error> {
    Ok(rsqrt_ranged::<_, false>(b, input, bounds, false)?.value)
}

// Ordinary production preserves legacy interval metadata and program identity.
// STATIC selects the explicit experimental compile-time enclosure; partitioned
// proofs take precedence independently of STATIC. No runtime selector is added.
fn rsqrt_ranged<S: attention_work::SoftmaxSink, const STATIC: bool>(
    b: &mut S,
    input: Value,
    bounds: Interval,
    partitioned: bool,
) -> Result<Ranged, Error> {
    let x = Ranged::input(input, bounds, 35)?;
    let highest = b.highest_bit(input, 35)?;
    let z = b.bit_map(highest, BitMap::ShiftLeft(1))?;
    let reversed = b.bit_map(z, BitMap::ReverseLowBits(36))?;
    let factor = b.from_boolean(reversed)?;
    let factor = x.exact_map(b, factor, |j| 1 << (34 - j))?;
    let u = x.product(b, &factor, true)?;
    let u2 = u.product(b, &u, true)?;
    let u3 = u2.product(b, &u, true)?;
    let u4 = u3.product(b, &u, true)?;
    let mut raw = u.affine(b, None, affine(RSQRT_COEFFICIENTS[1], 0, 0))?;
    for (power, coefficient) in [
        (&u2, RSQRT_COEFFICIENTS[2]),
        (&u3, RSQRT_COEFFICIENTS[3]),
        (&u4, RSQRT_COEFFICIENTS[4]),
    ] {
        raw = raw.affine(b, Some(power), affine(1, coefficient, 0))?;
    }
    let scaled = raw.rescale(b, 18)?;
    let mut p;
    if partitioned {
        p = scaled.affine(b, None, affine(1, 0, RSQRT_COEFFICIENTS[0]))?;
        for (slot, domain) in p.boxes.iter_mut().zip(u.boxes) {
            *slot = domain.map(rsqrt_polynomial_bounds).transpose()?;
        }
        b.refine(p.value, hull(&p.boxes)?);
    } else {
        // STATIC is monomorphized, not a selectable runtime policy.
        p = if STATIC {
            rsqrt_static::finish(b, &scaled, &u)?
        } else {
            scaled.affine(b, None, affine(1, 0, RSQRT_COEFFICIENTS[0]))?
        };
    }

    // XOR-linear pair folding and parity work on shares; the one-hot invariant
    // follows from the fixed highest-bit circuit, never a caller assertion.
    let parity = b.bit_map(z, BitMap::Parity(0x5555_5555_5555_5555))?;
    let parity = b.from_bit(parity)?;
    let parity = x.exact_map(b, parity, |j| i64::from((j + 1) % 2 == 0))?;
    let coefficient = parity.affine(b, None, affine(212, 0, 512))?;
    let folded = b.bit_map(z, BitMap::FoldPairs)?;
    let reversed = b.bit_map(folded, BitMap::ReverseLowBits(18))?;
    let scale = b.from_boolean(reversed)?;
    let scale = x.exact_map(b, scale, |j| 1 << (17 - (j + 1) / 2))?;
    let compensation = coefficient.product(b, &scale, false)?;
    p.product(b, &compensation, true)
}

/// Cover every normalized integer U and every floor/ceil choice at all three
/// powers and the final polynomial rescale. Within each 256-word public cell,
/// ordinary interval arithmetic is sound; unioning cells retains their shared U.
fn rsqrt_polynomial_bounds(input: Interval) -> Result<Interval, Error> {
    if input.lower() < ONE / 4 || input.upper() > ONE / 2 {
        return Err(Error::Bounds);
    }
    let mut lower = i64::MAX;
    let mut upper = i64::MIN;
    for start in (input.lower()..=input.upper()).step_by(256) {
        let u = Interval::new(start, input.upper().min(start + 255))?;
        let u2 = InputBounds { left: u, right: u }.output()?;
        let u3 = InputBounds { left: u2, right: u }.output()?;
        let u4 = InputBounds { left: u3, right: u }.output()?;
        let zero = Interval::new(0, 0)?;
        let mut raw = affine(RSQRT_COEFFICIENTS[1], 0, 0).output_bounds(InputBounds {
            left: u,
            right: zero,
        })?;
        for (power, coefficient) in [
            (u2, RSQRT_COEFFICIENTS[2]),
            (u3, RSQRT_COEFFICIENTS[3]),
            (u4, RSQRT_COEFFICIENTS[4]),
        ] {
            raw = affine(1, coefficient, 0).output_bounds(InputBounds {
                left: raw,
                right: power,
            })?;
        }
        let p = affine(1, 0, RSQRT_COEFFICIENTS[0]).output_bounds(InputBounds {
            left: rescaled_bounds(raw, 18)?,
            right: zero,
        })?;
        lower = lower.min(p.lower());
        upper = upper.max(p.upper());
    }
    Interval::new(lower, upper)
}

/// Public proof of the selected source activation branch. Each of at most
/// 1,025 cells per polynomial covers every integer and every stochastic carry;
/// cells affect admission only, never the shared instruction schedule.
pub(super) fn activation_bounds(kind: Activation, input: Interval) -> Result<Interval, Error> {
    let (pivots, low, high) = match kind {
        Activation::Silu => (
            [-2097152, -1048576, 1048576],
            [-80413, -21489, -1453, 0],
            [2229, 131072, 59806, -2913, 71],
        ),
        Activation::Gelu => (
            [-1048576, -511180, 786432],
            [-132488, -110694, -30952, -2892],
            [2235, 131072, 94458, -9879, 473],
        ),
    };
    let mut lower = i64::MAX;
    let mut upper = i64::MIN;
    if input.lower() < pivots[0] {
        lower = 0;
        upper = 0;
    }
    if input.upper() > pivots[2] {
        lower = lower.min(input.lower().max(pivots[2] + 1));
        upper = upper.max(input.upper());
    }
    let zero = Interval::new(0, 0)?;
    let multiply = |a, b| InputBounds { left: a, right: b }.output();
    for (lo, hi, bottom) in [
        (pivots[0], pivots[1] - 1, true),
        (pivots[1], pivots[2], false),
    ] {
        let lo = input.lower().max(lo);
        let hi = input.upper().min(hi);
        if lo > hi {
            continue;
        }
        let stride = ((hi - lo) / 1024 + 1) as usize;
        for start in (lo..=hi).step_by(stride) {
            let x = Interval::new(start, hi.min(start + stride as i64 - 1))?;
            let x2 = multiply(x, x)?;
            let x3 = if kind == Activation::Gelu {
                multiply(x2, x)?
            } else {
                zero
            };
            let x4 = multiply(x2, x2)?;
            let x6 = if kind == Activation::Gelu {
                multiply(x3, x3)?
            } else {
                multiply(x2, x4)?
            };
            let constant = if bottom { low[0] } else { high[0] };
            let mut out = Interval::new(constant, constant)?;
            let terms = if bottom {
                [(x, low[1]), (x2, low[2]), (x3, low[3]), (zero, 0)]
            } else {
                [(x, high[1]), (x2, high[2]), (x4, high[3]), (x6, high[4])]
            };
            for (power, coefficient) in terms {
                if coefficient != 0 {
                    let raw = affine(coefficient, 0, 0).output_bounds(InputBounds {
                        left: power,
                        right: zero,
                    })?;
                    let term = rescaled_bounds(raw, 18)?;
                    out = affine(1, 1, 0).output_bounds(InputBounds {
                        left: out,
                        right: term,
                    })?;
                }
            }
            lower = lower.min(out.lower());
            upper = upper.max(out.upper());
        }
    }
    Interval::new(lower, upper)
}

#[cfg(test)]
#[path = "tensor_numeric_rotary_tests.rs"]
mod rotary_tests;

#[cfg(test)]
#[path = "tensor_numeric_input_norm_tests.rs"]
mod input_norm_tests;

#[cfg(test)]
mod tests {
    use super::*;

    // Pure integer evaluator: no owners, keys, PRSS, masks or observed values
    // become certificates. Each bit chooses floor/ceil at one stochastic site;
    // exact divisions still consume a bit, so all tapes have identical indexing.
    fn rms_round(value: i128, shift: u8, tape: &mut u64) -> i128 {
        let q = 1_i128 << shift;
        let result = value.div_euclid(q)
            + i128::from(*tape & 1 != 0 && value.rem_euclid(q) != 0);
        *tape >>= 1;
        result
    }

    fn rms_integer_oracle(row: &[i64], gamma: &[i64], mut tape: u64) -> Vec<i128> {
        let q = 262_144_i128;
        // Fixtures use widths 1 and 2, whose reciprocal is exactly representable.
        assert!(matches!(row.len(), 1 | 2));
        let sum: i128 = row.iter()
            .map(|&x| rms_round(i128::from(x).pow(2), 18, &mut tape))
            .sum();
        let d = rms_round(sum * (q / row.len() as i128), 18, &mut tape) + 1;
        assert!(0 < d && d < 1_i128 << 35);
        let j = 127 - d.leading_zeros() as usize;
        let u = rms_round(d * (1_i128 << (34 - j)), 18, &mut tape);
        let u2 = rms_round(u * u, 18, &mut tape);
        let u3 = rms_round(u2 * u, 18, &mut tape);
        let u4 = rms_round(u3 * u, 18, &mut tape);
        // Independently transcribed encoded polynomial, not proof helpers.
        let p = 1_086_023 + rms_round(
            -4_057_974 * u + 10_085_068 * u2 - 13_072_088 * u3 + 6_823_457 * u4,
            18, &mut tape,
        );
        let compensation = (if j % 2 == 1 { 724 } else { 512 })
            * (1_i128 << (17 - (j + 1) / 2));
        let inverse = rms_round(p * compensation, 18, &mut tape);
        let normalized: Vec<_> = row.iter()
            .map(|&x| rms_round(i128::from(x) * inverse, 18, &mut tape))
            .collect();
        normalized.iter().zip(gamma)
            .map(|(&x, &g)| rms_round(x * i128::from(g), 18, &mut tape))
            .collect()
    }

    // Execute emitted public graph over mathematical integers, independently of
    // interval/radius recipes. Check every eager arithmetic bound as well.
    fn rms_integer_graph(program: &Program, row: &[i64], mut tape: u64) -> Vec<i128> {
        let mut values: Vec<Vec<i128>> = Vec::new();
        for node in program.nodes[..program.len].iter().map(|n| n.unwrap()) {
            let get = |v: Value| &values[v.0 as usize];
            let output: Vec<i128> = match node.instruction {
                Instruction::Input => row.iter().map(|&x| i128::from(x)).collect(),
                Instruction::Affine { left, right, coefficients: c } => get(left).iter()
                    .enumerate().map(|(i, &x)| x * i128::from(c.left)
                        + right.map_or(0, |r| get(r)[i]) * i128::from(c.right)
                        + i128::from(c.constant)).collect(),
                Instruction::Product { left, right, rescale, certified } => get(left).iter()
                    .zip(get(right)).map(|(&x, &y)| {
                        let raw = x * y;
                        if let Some(bound) = certified {
                            assert!((i128::from(bound.lower())..=i128::from(bound.upper()))
                                .contains(&raw));
                        }
                        if rescale { rms_round(raw, 18, &mut tape) } else { raw }
                    }).collect(),
                Instruction::Rescale { input, shift } => get(input).iter()
                    .map(|&x| rms_round(x, shift, &mut tape)).collect(),
                Instruction::Bits(input) | Instruction::FromBit(input) => get(input).clone(),
                Instruction::LowBits(input, width) => get(input).iter()
                    .map(|&x| x & ((1_i128 << width) - 1)).collect(),
                Instruction::BitMap(input, map) => get(input).iter().map(|&x| {
                    let x = x as u64;
                    i128::from(match map {
                        BitMap::LowBits(n) => x & (u64::MAX >> (64 - n)),
                        BitMap::ShiftRight(n) => x >> n,
                        BitMap::ShiftLeft(n) => x << n,
                        BitMap::ReverseLowBits(n) => (0..n).fold(0, |out, i|
                            out | (((x >> i) & 1) << (n - 1 - i))),
                        BitMap::FoldPairs => (0..32).fold(0, |out, i|
                            out | ((((x >> (2 * i)) ^ (x >> (2 * i + 1))) & 1) << i)),
                        BitMap::Parity(mask) => u64::from((x & mask).count_ones() % 2),
                    })
                }).collect(),
                Instruction::BitOr(a, b) | Instruction::BitOrLow(a, b, _) => {
                    let mask = match node.instruction {
                        Instruction::BitOrLow(_, _, n) => (1_i128 << n) - 1,
                        _ => -1,
                    };
                    get(a).iter().zip(get(b)).map(|(&a, &b)| (a | b) & mask).collect()
                }
                Instruction::BitXor(a, b) => get(a).iter().zip(get(b))
                    .map(|(&a, &b)| a ^ b).collect(),
                Instruction::RowMap(input, width, RowMap::Sum) => get(input)
                    .chunks_exact(width).map(|r| r.iter().sum()).collect(),
                Instruction::RowMap(input, width, RowMap::Broadcast) => get(input).iter()
                    .flat_map(|&x| std::iter::repeat(x).take(width)).collect(),
                Instruction::LaneAffine(input, table) => get(input).iter()
                    .zip(&program.public_affines[table as usize]).map(|(&x, c)| {
                        assert_eq!(c.right, 0);
                        x * i128::from(c.left) + i128::from(c.constant)
                    }).collect(),
                other => panic!("unexpected RMS instruction: {other:?}"),
            };
            assert_eq!(output.len(), node.lanes);
            if !node.bit {
                for x in &output {
                    assert!((i128::from(node.bounds.lower())..=i128::from(node.bounds.upper()))
                        .contains(x), "{node:?}: {x}");
                }
            }
            values.push(output);
        }
        values.pop().unwrap()
    }

    // Literal pre-tightening row-energy equations, using only public graph
    // denominator bounds and the existing rsqrt primitive. No duplicate runtime.
    fn rms_previous_energy(program: &Program, input: Interval, gamma: &[i64]) -> u128 {
        let width = gamma.len() as u128;
        let q = ONE as u128;
        let denominator = program.nodes.iter().flatten().find(|n| matches!(
            n.instruction, Instruction::Affine {
                right: None, coefficients: Affine { left: 1, right: 0,
                    constant: RMS_NORM_EPSILON_Q18 }, ..
            }
        )).unwrap().bounds;
        let magnitude = u128::from(input.lower().unsigned_abs().max(input.upper().unsigned_abs()));
        let mut workspace = SoftmaxWorkWorkspace::empty();
        let mut radius = 0;
        for j in 0..35 {
            let lo = denominator.lower().max(1 << j);
            let hi = denominator.upper().min((1 << (j + 1)) - 1);
            if lo > hi { continue; }
            assert!(matches!(width, 1 | 2));
            let sum_max = (hi as u128 * q - 1) / (q / width);
            let component = ((sum_max + 1) * q - 1).isqrt() as i64;
            if input.lower().max(-component) > input.upper().min(component) { continue; }
            let inverse = rms_energy_inverse_bounds(Interval::new(lo, hi).unwrap(), &mut workspace)
                .unwrap();
            let inverse = u128::from(inverse.lower().unsigned_abs().max(inverse.upper().unsigned_abs()));
            let energy = (sum_max * q + width * (q - 1)).min(width * magnitude * magnitude);
            radius = radius.max(ceil_sqrt(energy * inverse * inverse).div_ceil(q)
                + ceil_sqrt(width));
        }
        let gamma = u128::from(gamma.iter().map(|g| g.unsigned_abs()).max().unwrap());
        (radius * gamma).div_ceil(q).checked_add(ceil_sqrt(width)).unwrap().pow(2)
    }

    fn rms_assert_same_schedule(a: &Program, b: &Program) {
        assert_eq!(a.len, b.len);
        assert_eq!(a.numeric_profile, b.numeric_profile);
        assert_eq!(a.work, b.work); // Includes every cursor and AES charge.
        assert_eq!(a.last_use, b.last_use);
        assert_eq!(a.slots, b.slots);
        assert_eq!(a.register_count, b.register_count);
        assert_eq!(a.bit_widths, b.bit_widths);
        assert_eq!(a.public_affines, b.public_affines);
        for (a, b) in a.nodes.iter().flatten().zip(b.nodes.iter().flatten()) {
            assert_eq!((a.lanes, a.bit), (b.lanes, b.bit));
            // Only certified intervals may differ: actual operands, operations,
            // rescale flags and all constants must remain identical.
            match (a.instruction, b.instruction) {
                (Instruction::Product { left: al, right: ar, rescale: at, .. },
                 Instruction::Product { left: bl, right: br, rescale: bt, .. }) =>
                    assert_eq!((al, ar, at), (bl, br, bt)),
                (a, b) => assert_eq!(a, b),
            }
        }
    }

    fn rms_check_row(row: &[i64], input: Interval, gamma: &[i64], obligation: u128) {
        let width = row.len();
        assert!(row.iter().map(|&x| i128::from(x).unsigned_abs().pow(2)).sum::<u128>()
            <= obligation);
        let (program, energy) = Program::rms_norm_with_input_norm(
            1, width, input, gamma, obligation).unwrap();
        let (compact, compact_energy) = Program::rms_norm_with_input_norm_compact(
            1, width, input, gamma, obligation).unwrap();
        assert_eq!(energy, compact_energy);
        assert!(energy <= rms_previous_energy(&program, input, gamma));
        let (absent, _) = Program::rms_norm_certified(1, width, input, gamma).unwrap();
        let (compact_absent, _) = Program::rms_norm_certified_compact(
            1, width, input, gamma).unwrap();
        rms_assert_same_schedule(&absent, &program);
        rms_assert_same_schedule(&compact_absent, &compact);
        let mut workspace = RmsWorkWorkspace::empty();
        assert_eq!(Program::rms_norm_with_input_norm_work(
            1, width, input, gamma, obligation, &mut workspace).unwrap(), program.work);
        workspace.assert_native_metadata(&program);
        // Every lane's square, normalization and gamma rescale, plus mean and
        // six rsqrt sites. This exhausts all stochastic possibilities, not seeds.
        for tape in 0..1_u64 << (3 * width + 7) {
            let expected = rms_integer_oracle(row, gamma, tape);
            assert_eq!(rms_integer_graph(&program, row, tape), expected);
            assert_eq!(rms_integer_graph(&compact, row, tape), expected);
            assert!(expected.iter().map(|x| x.unsigned_abs().pow(2)).sum::<u128>() <= energy);
        }
    }

    #[test]
    fn rms_input_energy_exhaustive_bounded_rows_all_floor_ceil_and_signed_gamma() {
        let input = Interval::new(-2, 2).unwrap();
        // Public obligation fixed BEFORE enumerating rows. No measured row
        // energy is promoted to a proof; include every row satisfying E<=B.
        for obligation in [0, 1, 4, 8] {
            for gamma in [[ONE, -ONE], [0, 0], [1 << 40, -(1 << 40)]] {
                for a in -2_i64..=2 {
                    for b in -2_i64..=2 {
                        if (a * a + b * b) as u128 <= obligation {
                            rms_check_row(&[a, b], input, &gamma, obligation);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rms_input_energy_exponent_edges_and_sparse_signed_rows_all_roundings() {
        // d=1+TR(x^2/Q), with x around exact powers where d crosses buckets.
        // Also hit largest admitted RMS denominator bucket (j=34), both signs.
        for center in [0, 512, ONE / 2, ONE, 4 * ONE, 256 * ONE] {
            let magnitude = center + 1;
            let input = Interval::new(-magnitude, magnitude).unwrap();
            let obligation = (magnitude as u128).pow(2);
            for x in [center.saturating_sub(1), center, magnitude] {
                for sign in [-1, 1] {
                    rms_check_row(&[sign * x], input, &[-8 * ONE], obligation);
                }
            }
        }
        rms_check_row(&[ONE, 0], Interval::new(-ONE, ONE).unwrap(),
            &[ONE, -ONE], (ONE as u128).pow(2));
    }

    #[test]
    fn rms_input_energy_strict_improvement_and_absent_certificate_graph_unchanged() {
        let input = Interval::new(-2, 2).unwrap();
        let gamma = [ONE, -ONE];
        let (tight, energy) = Program::rms_norm_with_input_norm(1, 2, input, &gamma, 0).unwrap();
        assert!(energy < rms_previous_energy(&tight, input, &gamma));
        let (absent, absent_energy) = Program::rms_norm_certified(1, 2, input, &gamma).unwrap();
        assert_eq!(absent_energy, rms_previous_energy(&absent, input, &gamma));
        // Redundant E<=n*M^2 neither refines S nor changes radius. Exact full
        // node/digest equality proves instructions/constants/proof metadata same.
        let (redundant, redundant_energy) = Program::rms_norm_with_input_norm(
            1, 2, input, &gamma, 8).unwrap();
        assert_eq!(absent_energy, redundant_energy);
        assert_eq!(absent.nodes, redundant.nodes);
        assert_eq!(absent.digest(), redundant.digest());
        rms_assert_same_schedule(&absent, &tight);
        for tape in 0..1_u64 << 13 {
            assert_eq!(rms_integer_graph(&absent, &[0, 0], tape),
                rms_integer_graph(&tight, &[0, 0], tape));
        }
    }

    #[test]
    fn reciprocal_mass_proof_covers_denominators_and_all_rounding_choices() {
        let choices = |v: i128| {
            let q = i128::from(ONE);
            [v.div_euclid(q) as i64, (-(-v).div_euclid(q)) as i64]
        };
        for j in 18..36 {
            let lo = 1_i64 << j;
            let hi = (1_i64 << (j + 1)) - 1;
            let (inverse, product) =
                reciprocal_mass_bounds(Interval::new(lo, hi).unwrap()).unwrap();
            // Exhaust the first exponent bucket. Other exponents cover endpoints
            // and non-aligned public cells; every case checks all 64 roundings.
            let stride = if j == 18 { 1 } else { (hi - lo) / 257 };
            for d in (lo..=hi).step_by(stride as usize).chain([hi - 1, hi]) {
                let factor = 1_i128 << (35 - j);
                for c in choices(i128::from(d) * factor) {
                    for w in choices((763_940 - 2 * i128::from(c)) * factor) {
                        for xw in choices(i128::from(d) * i128::from(w)) {
                            let e = i128::from(ONE - xw);
                            for r in choices(i128::from(w) * (i128::from(ONE) + e)) {
                                for e2 in choices(e * e) {
                                    for out in choices(i128::from(r) * i128::from(ONE + e2)) {
                                        assert!((inverse.lower()..=inverse.upper()).contains(&out));
                                        let raw = d * out;
                                        assert!((product.lower()..=product.upper()).contains(&raw));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(reciprocal_mass_bounds(Interval::new(ONE - 1, ONE).unwrap()).is_err());
        assert!(reciprocal_mass_bounds(Interval::new(ONE, 1 << 36).unwrap()).is_err());
    }

    #[test]
    fn normalized_rsqrt_proof_covers_every_integer_and_rounding_choice() {
        let whole = rsqrt_polynomial_bounds(Interval::new(ONE / 4, ONE / 2).unwrap()).unwrap();
        assert!(whole.lower() > ONE && whole.upper() < 3 * ONE);
        let choices = |v: i128| {
            let q = i128::from(ONE);
            [v.div_euclid(q) as i64, (-(-v).div_euclid(q)) as i64]
        };
        // Different cell boundaries from the implementation; every integer U
        // and all 16 stochastic floor/ceil combinations are independently checked.
        for start in (ONE / 4..=ONE / 2).step_by(251) {
            let end = (start + 250).min(ONE / 2);
            let bound = rsqrt_polynomial_bounds(Interval::new(start, end).unwrap()).unwrap();
            for u in start..=end {
                let u = i128::from(u);
                for u2 in choices(u * u) {
                    for u3 in choices(i128::from(u2) * u) {
                        for u4 in choices(i128::from(u3) * u) {
                            let numerator = -4_057_974 * u + 10_085_068 * i128::from(u2)
                                - 13_072_088 * i128::from(u3)
                                + 6_823_457 * i128::from(u4);
                            for scaled in choices(numerator) {
                                let value = scaled + 1_086_023;
                                assert!((bound.lower()..=bound.upper()).contains(&value));
                                assert!((whole.lower()..=whole.upper()).contains(&value));
                            }
                        }
                    }
                }
            }
        }
        for (lo, hi) in [(0, ONE / 2), (ONE / 4 - 1, ONE / 2), (ONE / 4, ONE / 2 + 1)] {
            assert!(rsqrt_polynomial_bounds(Interval::new(lo, hi).unwrap()).is_err());
        }
    }
}
