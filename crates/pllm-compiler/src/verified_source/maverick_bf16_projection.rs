//! Generated, in-process first-norm projection. Tile receipts are local to this
//! request; there is no decoder-wide claim fixation or soundness composition.
use super::super::super::bf16::{Bf16Projection, Bf16TilePin};
use super::*;
use pllm_core::field_float::column_partials::IntegerColumnPartials;
use pllm_core::maverick_batch::{Header, Mode};
use std::sync::atomic::{AtomicBool, Ordering};

const COLUMNS: usize = SIDE / DIMENSION;
type Reducer = IntegerColumnPartials<SIDE, POSITIONS>;
type InputsQ8 = [[i64; SIDE]; POSITIONS];
type FieldInputs = [[u32; SIDE]; POSITIONS];
type Bounds = [[u64; DIMENSION]; POSITIONS];

pub(in super::super::super) struct Bf16ProjectionRequest<'p, 'r, 'n, 'i> {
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

pub(in super::super::super) struct Bf16ProjectionOutput<'p, 'r, 'n> {
    words: Zeroizing<Inputs<SIDE>>,
    _source: &'p Bf16Projection<'r>,
    _norm: &'n RawFirstNormActivation,
    _charge: OwnedExternalCharge,
}

impl Bf16ProjectionOutput<'_, '_, '_> {
    pub(in super::super::super) fn words(&self) -> &Inputs<SIDE> {
        &self.words
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
enum LateFault {
    Reply(ReplyFault),
    LostReceipt,
    Cancel,
}

impl<'p, 'r, 'n, 'i> Bf16ProjectionRequest<'p, 'r, 'n, 'i> {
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
        let grid = bound_grid::<SIDE, SIDE>(shape, &original)?;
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
                + size_of::<Reducer>()
                + size_of::<Inputs<SIDE>>()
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
        mut self,
        cancelled: &AtomicBool,
    ) -> Result<Bf16ProjectionOutput<'p, 'r, 'n>, PairError> {
        check_cancelled(cancelled)?;
        let words = self.reduce(cancelled)?;
        self.charge
            .resize_payload(size_of::<Inputs<SIDE>>())
            .map_err(|_| Error::Bounds)?;
        check_cancelled(cancelled)?;
        Ok(Bf16ProjectionOutput {
            words,
            _source: self.source,
            _norm: self.norm,
            _charge: self.charge,
        })
    }

    fn reduce(&self, cancelled: &AtomicBool) -> Result<Zeroizing<Inputs<SIDE>>, PairError> {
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
        let mut reducer = Reducer::new(DIMENSION, COLUMNS, BATCH_SIZE).map_err(|_| Error::Shape)?;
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
            let (mut client, mut server, algebra) =
                split_pair(self.plan, self.context(pin, first), self.codes, &matrix)?;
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
                let mut lifted = Zeroizing::new([[0; DIMENSION]; BATCH_SIZE]);
                for (slot, output) in accepted.outputs().iter().enumerate() {
                    let expected = Header {
                        publication: algebra,
                        session,
                        attempt: attempt as u32,
                        mode: Mode::Batch,
                        slot: slot as u8,
                    };
                    if output.header() != expected || output.values().len() != DIMENSION {
                        return Err(CapsuleError::Binding.into());
                    }
                    for ((partial, &residue), &bound) in lifted[slot]
                        .iter_mut()
                        .zip(output.values())
                        .zip(&bounds[positions[slot] as usize])
                    {
                        *partial = lift(residue, bound)?;
                    }
                }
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
        let mut hash = Sha256::new();
        hash.update(b"pllm.maverick.bf16.first-norm-prefill.v1\0");
        hash.update(self.nonce);
        hash.update(self.schedule);
        pin.bind_context(&mut hash);
        hash.update((first as u64).to_le_bytes());
        for code in self
            .pins
            .privacy
            .into_iter()
            .chain([self.pins.primary, self.pins.secondary])
        {
            hash.update(code);
        }
        hash.finalize().into()
    }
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
