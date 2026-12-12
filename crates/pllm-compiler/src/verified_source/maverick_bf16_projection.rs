//! In-process BF16 qualification. Tile receipts are local to these probes;
//! there is no decoder-wide claim fixation or soundness composition.
use super::super::super::bf16::{
    decoder_schedule::DecoderSchedulePin, Bf16Projection, Bf16TilePin,
};
use super::super::super::{RawGraph, RawReader, NAME};
use super::qkv::{bind_heads, WIDTH};
use super::*;
use pllm_core::field_float::column_partials::IntegerColumnPartials;
use pllm_core::maverick_batch::{Header, Mode};
use std::sync::atomic::{AtomicBool, Ordering};

const COLUMNS: usize = SIDE / DIMENSION;
const Q_PAIRS: usize = (SIDE / DIMENSION) * COLUMNS * PAIRS_PER_TILE;
const KV_PAIRS: usize = (WIDTH / DIMENSION) * COLUMNS * PAIRS_PER_TILE;
type Reducer<const ROWS: usize> = IntegerColumnPartials<ROWS, POSITIONS>;
type InputsQ8 = [[i64; SIDE]; POSITIONS];
type FieldInputs = [[u32; SIDE]; POSITIONS];
type Bounds = [[u64; DIMENSION]; POSITIONS];
type PairBounds = [[u64; DIMENSION]; BATCH_SIZE];
type PairDots = [[i64; DIMENSION]; BATCH_SIZE];

pub(in super::super::super) struct Bf16ProjectionRequest<'p, 'r, 'n, 'i, const ROWS: usize> {
    source: &'p Bf16Projection<'r>,
    norm: &'n RawFirstNormActivation,
    words: &'n [u16],
    schedule: [u8; 32],
    nonce: [u8; 32],
    plan: AllocationPlan,
    grid: CapsuleGrid,
    codes: PairCodes<'i>,
    pins: CodePins,
    #[cfg(test)]
    late_fault: Option<LateFault>,
    charge: OwnedExternalCharge,
}

pub(in super::super::super) struct Bf16ProjectionOutput<'p, 'r, 'n, const ROWS: usize> {
    words: Zeroizing<Inputs<ROWS>>,
    _source: &'p Bf16Projection<'r>,
    _norm: &'n RawFirstNormActivation,
    _charge: OwnedExternalCharge,
}

impl<const ROWS: usize> Bf16ProjectionOutput<'_, '_, '_, ROWS> {
    pub(in super::super::super) fn words(&self) -> &Inputs<ROWS> {
        &self.words
    }
}

/// Raw, once-rounded projections. Head norms, RoPE and cache updates are
/// separate contracts. No individual role can leave this grouped run early.
pub(in super::super::super) struct Bf16QkvOutput<'p, 'r, 'n> {
    q: Bf16ProjectionOutput<'p, 'r, 'n, SIDE>,
    k: Bf16ProjectionOutput<'p, 'r, 'n, WIDTH>,
    v: Bf16ProjectionOutput<'p, 'r, 'n, WIDTH>,
    _charge: OwnedExternalCharge,
}

impl Bf16QkvOutput<'_, '_, '_> {
    pub(in super::super::super) fn words(&self) -> (&Inputs<SIDE>, &Inputs<WIDTH>, &Inputs<WIDTH>) {
        (self.q.words(), self.k.words(), self.v.words())
    }
}

pub(super) fn run_bf16_qkv<'p, 'r, 'n>(
    sources: [&'p Bf16Projection<'r>; 3],
    origins: [Bf16TilePin; 3],
    norm: &'n RawFirstNormActivation,
    lock: [u8; 32],
    pins: CodePins,
    codes: PairCodes<'_>,
    cancelled: &AtomicBool,
    #[cfg(test)] final_fault: Option<LateFault>,
) -> Result<Bf16QkvOutput<'p, 'r, 'n>, PairError> {
    check_cancelled(cancelled)?;
    let reader = norm.reader();
    let charge = {
        let inspection = reader.inspect_idle()?;
        let parts = inspection.parts();
        if lock == [0; 32] || lock != parts.physical.inventory.approved_lock() {
            return Err(Error::Binding.into());
        }
        let ops = &parts.final_custody.original.plan().prefill.operations;
        // Cover the role scans and simultaneous output moves; each projection
        // funds its own receipt work and retains its output charge until drop.
        let controls = 8 * size_of::<Bf16QkvOutput<'static, 'static, 'static>>() + 4096;
        let work = ops
            .len()
            .checked_mul(16 * (NAME + 64))
            .and_then(|work| work.checked_add(2 * controls))
            .ok_or(Error::Bounds)?;
        let charge = admit_reader(&parts, controls, work as u64)?;
        for (source, origin) in sources.into_iter().zip(origins) {
            if !std::ptr::eq(reader, source.tensor().reader)
                || source.has_bias()
                || source.tile_pin(0)? != origin
            {
                return Err(Error::Binding.into());
            }
        }
        bind_heads(ops, sources.map(Bf16Projection::tensor))?;
        charge
    };
    let [q, k, v] = sources;
    let [q_pin, k_pin, v_pin] = origins;
    let mut horizon = AttemptHorizon {
        next: 0,
        limit: Q_PAIRS + 2 * KV_PAIRS,
    };
    let q = Bf16ProjectionRequest::<SIDE>::admit(q, q_pin, norm, lock, pins, codes)?.run_ordered(
        cancelled,
        &mut horizon,
        0,
    )?;
    let k = Bf16ProjectionRequest::<WIDTH>::admit(k, k_pin, norm, lock, pins, codes)?.run_ordered(
        cancelled,
        &mut horizon,
        Q_PAIRS,
    )?;
    let v = Bf16ProjectionRequest::<WIDTH>::admit(v, v_pin, norm, lock, pins, codes)?;
    #[cfg(test)]
    let v = Bf16ProjectionRequest {
        late_fault: final_fault,
        ..v
    };
    let v = v.run_ordered(cancelled, &mut horizon, Q_PAIRS + KV_PAIRS)?;
    if horizon.next != horizon.limit {
        return Err(CapsuleError::Attempts.into());
    }
    check_cancelled(cancelled)?;
    Ok(Bf16QkvOutput {
        q,
        k,
        v,
        _charge: charge,
    })
}

#[cfg(any(test, feature = "lifecycle-test-support"))]
#[derive(Clone, Copy)]
pub(super) enum LateFault {
    #[cfg(test)]
    Reply(ReplyFault),
    #[cfg(test)]
    LostReceipt,
    Cancel,
}

/// Local qualification of the first tile of an original prefill operation.
/// Inputs are fixed, public Q8 codes. The dots are column partials, without bias.
pub(in super::super::super) struct Bf16TileProbe<'r> {
    dots: Zeroizing<PairDots>,
    _source: Bf16Projection<'r>,
    _charge: OwnedExternalCharge,
}

impl Bf16TileProbe<'_> {
    pub(in super::super::super) fn dots(&self) -> &PairDots {
        &self.dots
    }
}

// Start with a reader claimed after the original host's full-inventory seal.
// A trained caller must admit the resource policy before collecting any bytes;
// this leaf has no file opener, lock provisioner or alternate admission path.
pub(in super::super::super) fn qualify_bf16_prefill_tile<'r>(
    reader: &'r RawReader,
    lock: [u8; 32],
    operation: usize,
    origin: Bf16TilePin,
    pins: CodePins,
    codes: PairCodes<'_>,
    cancelled: &AtomicBool,
) -> Result<Bf16TileProbe<'r>, PairError> {
    run_bf16_prefill_tile(
        reader,
        lock,
        operation,
        origin,
        pins,
        codes,
        cancelled,
        #[cfg(any(test, feature = "lifecycle-test-support"))]
        None,
    )
}

fn run_bf16_prefill_tile<'r>(
    reader: &'r RawReader,
    lock: [u8; 32],
    operation: usize,
    origin: Bf16TilePin,
    pins: CodePins,
    codes: PairCodes<'_>,
    cancelled: &AtomicBool,
    #[cfg(any(test, feature = "lifecycle-test-support"))] fault: Option<LateFault>,
) -> Result<Bf16TileProbe<'r>, PairError> {
    check_cancelled(cancelled)?;
    reader.prepay_bootstrap(CODE_PIN_WORK)?;
    let source = Bf16Projection::bind(reader, lock, RawGraph::Prefill, operation)?;
    if source.tile_pin(0)? != origin || codes.pins()? != pins {
        return Err(CapsuleError::Binding.into());
    }
    let schedule = DecoderSchedulePin::bind(reader, lock)?;
    let plan = AllocationPlan::bounded()?;
    let scratch = BRIDGE_BYTES
        + 8 * (2 * size_of::<PairDots>()
            + size_of::<PairBounds>()
            + size_of::<[[u32; DIMENSION]; BATCH_SIZE]>())
        + 4096;
    let mut charge = {
        let inspection = reader.inspect_idle()?;
        admit_reader(
            &inspection.parts(),
            plan.planned_peak_bytes() + scratch,
            capsule_work(plan, 1) + (8 * BATCH_SIZE * WORDS + 2 * scratch) as u64,
        )?
    };
    let dots = {
        let inputs: PairDots = [
            std::array::from_fn(|column| (column % 7) as i64 - 3),
            std::array::from_fn(|column| ((3 * column + 1) % 7) as i64 - 3),
        ];
        let field = inputs.map(|input| input.map(q8_to_field));
        check_cancelled(cancelled)?;
        let tile = source.read_tile(origin)?;
        let (actual, weights) = tile.numeric();
        if actual != origin {
            return Err(CapsuleError::Binding.into());
        }
        let mut bounds = [[0; DIMENSION]; BATCH_SIZE];
        for (input, bounds) in inputs.iter().zip(&mut bounds) {
            for (row, bound) in weights.chunks_exact(DIMENSION).zip(bounds) {
                *bound = abs_product_bound(row, input)?;
            }
        }
        let matrix = Zeroizing::new(weights.map(q8_to_field));
        drop(tile);
        check_cancelled(cancelled)?;
        let mut nonce = [0; 32];
        getrandom::fill(&mut nonce).map_err(|_| CapsuleError::Randomness)?;
        let context = bf16_context(
            b"pllm.maverick.bf16.public-first-tile.v1\0",
            nonce,
            schedule.digest(),
            origin,
            0,
            pins,
        );
        let (mut client, mut server, algebra) = split_pair(plan, context, codes, &matrix)?;
        drop(matrix);
        check_cancelled(cancelled)?;
        let field = [&field[0][..], &field[1][..]];
        #[cfg(test)]
        if matches!(fault, Some(LateFault::LostReceipt)) {
            return lose_receipt(&mut client, &mut server, field);
        }
        let session = client.session_id();
        let accepted = verify_pair(
            &mut client,
            &mut server,
            field,
            #[cfg(test)]
            fault.and_then(|fault| match fault {
                LateFault::Reply(reply) => Some(reply),
                _ => None,
            }),
        )?;
        lift_pair(&accepted, algebra, session, 0, [&bounds[0], &bounds[1]])?
    };
    #[cfg(any(test, feature = "lifecycle-test-support"))]
    if matches!(fault, Some(LateFault::Cancel)) {
        cancelled.store(true, Ordering::Release);
    }
    check_cancelled(cancelled)?;
    charge
        .resize_payload(4 * size_of::<PairDots>() + 4 * size_of::<Bf16TileProbe<'_>>())
        .map_err(|_| Error::Bounds)?;
    check_cancelled(cancelled)?;
    Ok(Bf16TileProbe {
        dots,
        _source: source,
        _charge: charge,
    })
}

#[cfg(feature = "lifecycle-test-support")]
pub(in crate::replicated_decoder::program::source_entry::ingress::raw_owner) fn qualify_generated_tile(
    reader: &RawReader,
    lock: [u8; 32],
    operation: usize,
    cancel_before_release: bool,
) -> Result<PairDots, PairError> {
    let _controls = {
        let inspection = reader.inspect_idle()?;
        admit_reader(
            &inspection.parts(),
            4 * size_of::<[u32; SECONDARY_LENGTH]>() + 4 * size_of::<PairDots>(),
            4 * SECONDARY_LENGTH as u64 + CODE_PIN_WORK,
        )?
    };
    let permutation = std::array::from_fn(|index| index as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    let pins = codes.pins()?;
    let origin = Bf16Projection::bind(reader, lock, RawGraph::Prefill, operation)?.tile_pin(0)?;
    let cancelled = AtomicBool::new(false);
    let probe = run_bf16_prefill_tile(
        reader,
        lock,
        operation,
        origin,
        pins,
        codes,
        &cancelled,
        cancel_before_release.then_some(LateFault::Cancel),
    )?;
    Ok(*probe.dots())
}

impl<'p, 'r, 'n, 'i, const ROWS: usize> Bf16ProjectionRequest<'p, 'r, 'n, 'i, ROWS> {
    pub(in super::super::super) fn admit(
        source: &'p Bf16Projection<'r>,
        origin: Bf16TilePin,
        norm: &'n RawFirstNormActivation,
        lock: [u8; 32],
        pins: CodePins,
        codes: PairCodes<'i>,
    ) -> Result<Self, PairError> {
        let reader = norm.reader();
        reader.prepay_bootstrap(CODE_PIN_WORK)?;
        if source.tile_pin(0)? != origin || codes.pins()? != pins {
            return Err(CapsuleError::Binding.into());
        }
        let (words, schedule) = source.first_norm_prefill(norm, [1, POSITIONS, SIDE], lock)?;
        if words.len() != POSITIONS * SIDE {
            return Err(Error::Shape.into());
        }
        let (shape, original) = source.prefill_geometry();
        let grid = bound_grid::<ROWS, SIDE>(shape, &original)?;
        if source.tile_count()? as u64 != grid.tile_count() {
            return Err(Error::Shape.into());
        }
        let plan = AllocationPlan::bounded()?;
        // One capsule, one tile's certificate/matrix, the converted inputs,
        // private reduction, output staging and simultaneous move slots.
        // The sealed tile and raw reader windows hold separate charges.
        let scratch = BRIDGE_BYTES
            + 8 * (size_of::<InputsQ8>()
                + size_of::<FieldInputs>()
                + size_of::<Reducer<ROWS>>()
                + size_of::<Inputs<ROWS>>()
                + size_of::<Bounds>())
            + 4096;
        let work = grid.tile_count()
            * (capsule_work(plan, PAIRS_PER_TILE as u32) + (64 * WORDS * POSITIONS) as u64)
            + 2 * scratch as u64;
        let charge = {
            let inspection = reader.inspect_idle()?;
            admit_reader(
                &inspection.parts(),
                plan.planned_peak_bytes() + scratch,
                work,
            )?
        };
        let mut nonce = [0; 32];
        getrandom::fill(&mut nonce).map_err(|_| CapsuleError::Randomness)?;
        Ok(Self {
            source,
            norm,
            words,
            schedule: schedule.digest(),
            nonce,
            plan,
            grid,
            codes,
            pins,
            #[cfg(test)]
            late_fault: None,
            charge,
        })
    }

    pub(in super::super::super) fn run(
        self,
        cancelled: &AtomicBool,
    ) -> Result<Bf16ProjectionOutput<'p, 'r, 'n, ROWS>, PairError> {
        let mut horizon = AttemptHorizon {
            next: 0,
            limit: self.grid.batch_count() as usize,
        };
        self.run_ordered(cancelled, &mut horizon, 0)
    }

    fn run_ordered(
        mut self,
        cancelled: &AtomicBool,
        horizon: &mut AttemptHorizon,
        start: usize,
    ) -> Result<Bf16ProjectionOutput<'p, 'r, 'n, ROWS>, PairError> {
        check_cancelled(cancelled)?;
        let end = start + self.grid.batch_count() as usize;
        if horizon.next != start || end > horizon.limit {
            return Err(CapsuleError::Binding.into());
        }
        let words = self.reduce(cancelled, horizon, start)?;
        if horizon.next != end {
            return Err(CapsuleError::Attempts.into());
        }
        self.charge
            .resize_payload(size_of::<Inputs<ROWS>>())
            .map_err(|_| Error::Bounds)?;
        check_cancelled(cancelled)?;
        Ok(Bf16ProjectionOutput {
            words,
            _source: self.source,
            _norm: self.norm,
            _charge: self.charge,
        })
    }

    fn reduce(
        &self,
        cancelled: &AtomicBool,
        horizon: &mut AttemptHorizon,
        start: usize,
    ) -> Result<Zeroizing<Inputs<ROWS>>, PairError> {
        let mut inputs = Zeroizing::new([[0; SIDE]; POSITIONS]);
        let mut field = Zeroizing::new([[0; SIDE]; POSITIONS]);
        for ((input, field), words) in inputs
            .iter_mut()
            .zip(field.iter_mut())
            .zip(self.words.chunks_exact(SIDE))
        {
            import_bf16_q8_into(words, input, 2 * SIDE).map_err(|_| CapsuleError::Field)?;
            for (output, &q8) in field.iter_mut().zip(input.iter()) {
                *output = q8_to_field(q8);
            }
        }
        let mut reducer =
            Reducer::<ROWS>::new(DIMENSION, COLUMNS, BATCH_SIZE).map_err(|_| Error::Shape)?;
        for index in 0..self.grid.tile_count() as usize {
            check_cancelled(cancelled)?;
            let first = index * PAIRS_PER_TILE;
            let (extent, _) = self.grid.batch(first as u64).map_err(|_| Error::Shape)?;
            let column = extent.column as usize;
            let pin = self.source.tile_pin(index)?;
            let tile = self.source.read_tile(pin)?;
            let (actual, weights) = tile.numeric();
            if actual != pin || !actual.matches_extent(extent) {
                return Err(CapsuleError::Binding.into());
            }
            let mut bounds = Zeroizing::new([[0; DIMENSION]; POSITIONS]);
            for (input, bounds) in inputs.iter().zip(bounds.iter_mut()) {
                let input = input[column..].first_chunk().ok_or(Error::Shape)?;
                for (row, bound) in weights.chunks_exact(DIMENSION).zip(bounds) {
                    *bound = abs_product_bound(row, input)?;
                }
            }
            let mut matrix = Zeroizing::new([0; WORDS]);
            for (output, &q8) in matrix.iter_mut().zip(weights.iter()) {
                *output = q8_to_field(q8);
            }
            drop(tile);
            check_cancelled(cancelled)?;
            let (mut client, mut server, algebra) = split_pair(
                self.plan,
                self.context(pin, start + first),
                self.codes,
                &matrix,
            )?;
            drop(matrix);
            let session = client.session_id();
            for attempt in 0..PAIRS_PER_TILE {
                let ordinal = first + attempt;
                let (_, positions) = self.grid.batch(ordinal as u64).map_err(|_| Error::Shape)?;
                let field = positions.map(|pos| &field[pos as usize][column..column + DIMENSION]);
                #[cfg(test)]
                let fault = self
                    .late_fault
                    .filter(|_| ordinal as u64 + 1 == self.grid.batch_count());
                check_cancelled(cancelled)?;
                if client.attempts_issued() != attempt as u32 {
                    return Err(CapsuleError::Binding.into());
                }
                horizon.burn(start + ordinal)?;
                // The context authenticates the plan and tile; this attempt's
                // ordered slots are exactly the grid's two original positions.
                #[cfg(test)]
                if matches!(fault, Some(LateFault::LostReceipt)) {
                    return lose_receipt(&mut client, &mut server, field);
                }
                let accepted = verify_pair(
                    &mut client,
                    &mut server,
                    field,
                    #[cfg(test)]
                    fault.and_then(|fault| match fault {
                        LateFault::Reply(reply) => Some(reply),
                        _ => None,
                    }),
                )?;
                let lifted = lift_pair(
                    &accepted,
                    algebra,
                    session,
                    attempt as u32,
                    positions.map(|position| &bounds[position as usize]),
                )?;
                reducer
                    .append(ordinal, &[&lifted[0], &lifted[1]])
                    .map_err(|_| CapsuleError::Binding)?;
                #[cfg(test)]
                if matches!(fault, Some(LateFault::Cancel)) {
                    cancelled.store(true, Ordering::Release);
                }
            }
        }
        check_cancelled(cancelled)?;
        reducer
            .finish_bf16(16)
            .map_err(|_| CapsuleError::Binding.into())
    }

    fn context(&self, pin: Bf16TilePin, first: usize) -> [u8; 32] {
        bf16_context(
            b"pllm.maverick.bf16.first-norm-prefill.v1\0",
            self.nonce,
            self.schedule,
            pin,
            first as u64,
            self.pins,
        )
    }
}

fn bf16_context(
    domain: &[u8],
    nonce: [u8; 32],
    schedule: [u8; 32],
    pin: Bf16TilePin,
    first: u64,
    pins: CodePins,
) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update(nonce);
    hash.update(schedule);
    pin.bind_context(&mut hash);
    hash.update(first.to_le_bytes());
    for code in pins
        .privacy
        .into_iter()
        .chain([pins.primary, pins.secondary])
    {
        hash.update(code);
    }
    hash.finalize().into()
}

fn lift_pair(
    accepted: &AcceptedBatch,
    algebra: [u8; 32],
    session: [u8; 32],
    attempt: u32,
    bounds: [&[u64; DIMENSION]; BATCH_SIZE],
) -> Result<Zeroizing<PairDots>, PairError> {
    let mut lifted = Zeroizing::new([[0; DIMENSION]; BATCH_SIZE]);
    for (slot, output) in accepted.outputs().iter().enumerate() {
        let expected = Header {
            publication: algebra,
            session,
            attempt,
            mode: Mode::Batch,
            slot: slot as u8,
        };
        if output.header() != expected || output.values().len() != DIMENSION {
            return Err(CapsuleError::Binding.into());
        }
        for ((partial, &residue), &bound) in lifted[slot]
            .iter_mut()
            .zip(output.values())
            .zip(bounds[slot])
        {
            *partial = lift(residue, bound)?;
        }
    }
    Ok(lifted)
}

fn check_cancelled(cancelled: &AtomicBool) -> Result<(), PairError> {
    if cancelled.load(Ordering::Acquire) {
        return Err(PairError::Cancelled);
    }
    Ok(())
}

fn abs_product_bound(row: &[i64], input: &[i64; DIMENSION]) -> Result<u64, PairError> {
    row.iter()
        .zip(input)
        .try_fold(0u64, |sum, (&weight, &value)| {
            weight
                .unsigned_abs()
                .checked_mul(value.unsigned_abs())
                .and_then(|product| sum.checked_add(product))
                .filter(|&bound| bound <= CENTERED_LIMIT)
                .ok_or(PairError::NoWrap)
        })
}

fn lift(residue: u32, bound: u64) -> Result<i64, PairError> {
    if residue >= FIELD {
        return Err(CapsuleError::Field.into());
    }
    let centered = if u64::from(residue) > CENTERED_LIMIT {
        i64::from(residue) - i64::from(FIELD)
    } else {
        i64::from(residue)
    };
    if centered.unsigned_abs() > bound {
        return Err(PairError::NoWrap);
    }
    Ok(centered)
}

#[cfg(test)]
fn lose_receipt<T>(
    client: &mut Client,
    server: &mut Server,
    field: [&[u32]; BATCH_SIZE],
) -> Result<T, PairError> {
    let before = client.attempts_issued();
    let (batch, requests) = client.issue_batch(field)?;
    let first = server.evaluate(requests[0].view())?;
    let last = server.evaluate(requests[1].view())?;
    let (pending, challenge) = client.begin_verification(batch, &[first.view(), last.view()])?;
    let receipt = server.project(challenge.view())?;
    drop(receipt);
    drop(pending);
    assert_eq!(client.attempts_issued(), before + 1);
    Err(PairError::LostReceipt)
}

#[cfg(all(test, unix))]
#[path = "maverick_bf16_projection_tests.rs"]
mod tests;
