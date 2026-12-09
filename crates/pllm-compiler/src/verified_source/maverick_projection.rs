//! In-process serial atomic release for one sealed D32 projection.
//! Earlier pairs verify before later transcripts exist; there is no global
//! fixation barrier and no composed soundness or privacy claim.
use super::super::{CapsuleGrid, RawFirstNormActivation};
use super::*;
use pllm_core::field_float::column_partials::ColumnPartials;

const SIDE: usize = 256;
const POSITIONS: usize = 8;
const BANDS: usize = SIDE / DIMENSION;
const TILES: usize = BANDS * BANDS;
const PAIRS_PER_TILE: usize = POSITIONS / BATCH_SIZE;
const ATTEMPTS: usize = TILES * PAIRS_PER_TILE;
const _: () = assert!(PAIRS_PER_TILE <= MAX_ATTEMPTS as usize);
type Inputs = [[u16; SIDE]; POSITIONS];
type Partials = ColumnPartials<SIDE, POSITIONS>;
type Matrix = Zeroizing<[u32; WORDS]>;

struct PreparedTile {
    pin: TilePin,
    matrix: Matrix,
}

// Vec payload, pinned input borrow and converted values, accumulator and final
// output, rounding temporaries and move slots. The raw reader separately
// admits live source I/O while this reservation remains held.
const PROJECTION_BYTES: usize = TILES * size_of::<PreparedTile>()
    + 8 * (size_of::<Inputs>() + size_of::<Partials>() + size_of::<[u32; SIDE * POSITIONS]>())
    + BRIDGE_BYTES;

fn quote(plan: AllocationPlan) -> Result<(usize, u64), PairError> {
    let bytes = plan
        .planned_peak_bytes()
        .checked_add(PROJECTION_BYTES)
        .ok_or(Error::Bounds)?;
    let work = capsule_work(plan, PAIRS_PER_TILE as u32)
        .checked_mul(TILES as u64)
        .and_then(|n| {
            n.checked_add(
                CODE_PIN_WORK
                    + 2 * PROJECTION_BYTES as u64
                    + 16 * (SIDE * POSITIONS + ATTEMPTS * BATCH_SIZE * DIMENSION) as u64,
            )
        })
        .ok_or(Error::Bounds)?;
    Ok((bytes, work))
}

struct AttemptHorizon {
    next: usize,
}

impl AttemptHorizon {
    fn burn(&mut self, ordinal: usize) -> Result<(), CapsuleError> {
        if self.next >= ATTEMPTS {
            return Err(CapsuleError::Attempts);
        }
        if self.next != ordinal {
            return Err(CapsuleError::Binding);
        }
        self.next += 1;
        Ok(())
    }
}

pub(in super::super::super) struct ProjectionOutput<'p, 'r> {
    values: Zeroizing<Inputs>,
    _source: &'p Fp8Projection<'r>,
    _charge: OwnedExternalCharge,
}

impl ProjectionOutput<'_, '_> {
    pub(in super::super::super) fn values(&self) -> &Inputs {
        &self.values
    }
}

/// The request owns every prepared tile and one exact root horizon. Only the
/// consuming `run` can access the per-tile protocol owners or release outputs.
pub(in super::super::super) struct ProjectionRequest<'p, 'r, 'i> {
    source: &'p Fp8Projection<'r>,
    grid: CapsuleGrid,
    codes: PairCodes<'i>,
    code_pins: CodePins,
    plan: AllocationPlan,
    tiles: Vec<PreparedTile>,
    input: Zeroizing<[[u32; SIDE]; POSITIONS]>,
    horizon: AttemptHorizon,
    #[cfg(test)]
    final_fault: Option<ReplyFault>,
    charge: OwnedExternalCharge,
}

impl<'p, 'r, 'i> ProjectionRequest<'p, 'r, 'i> {
    pub(in super::super::super) fn admit(
        source: &'p Fp8Projection<'r>,
        expected_origin: TilePin,
        code_pins: CodePins,
        codes: PairCodes<'i>,
        inputs: &Inputs,
    ) -> Result<Self, PairError> {
        Self::admit_words(
            source,
            expected_origin,
            code_pins,
            codes,
            inputs.as_flattened(),
        )
    }

    pub(in super::super::super) fn admit_from_first_norm(
        source: &'p Fp8Projection<'r>,
        expected_origin: TilePin,
        code_pins: CodePins,
        codes: PairCodes<'i>,
        norm: &RawFirstNormActivation,
    ) -> Result<Self, PairError> {
        if norm.shape() != [1, POSITIONS, SIDE] {
            return Err(Error::Shape.into());
        }
        Self::admit_words(
            source,
            expected_origin,
            code_pins,
            codes,
            norm.words_for_linear(&source.0)?,
        )
    }

    fn admit_words(
        source: &'p Fp8Projection<'r>,
        expected_origin: TilePin,
        code_pins: CodePins,
        codes: PairCodes<'i>,
        inputs: &[u16],
    ) -> Result<Self, PairError> {
        let grid = CapsuleGrid::new(&source.1).map_err(|_| Error::Shape)?;
        if inputs.len() != POSITIONS * SIDE
            || source.0.shape() != [SIDE, SIDE]
            || grid.tile_count() != TILES as u64
            || grid.batch_count() != ATTEMPTS as u64
            || grid.claim_count().map_err(|_| Error::Bounds)? != (ATTEMPTS * BATCH_SIZE) as u64
        {
            return Err(Error::Shape.into());
        }
        if source.tile_pin(0, 0) != expected_origin {
            return Err(CapsuleError::Binding.into());
        }
        let plan = AllocationPlan::bounded()?;
        let (bytes, work) = quote(plan)?;
        let charge = {
            let inspection = source.0.reader.inspect_idle()?;
            admit_reader(&inspection.parts(), bytes, work)?
        };
        if codes.pins()? != code_pins {
            return Err(CapsuleError::Binding.into());
        }

        // Every raw source read runs its existing debit and custody checks in
        // this phase. A successful request has already paid all source and
        // execution work on the same root; run never reads or debits source.
        let mut tiles = Vec::new();
        tiles.try_reserve_exact(TILES).map_err(|_| Error::Bounds)?;
        let mut row_l1 = [0; SIDE];
        for index in 0..TILES {
            let (extent, _) = grid
                .batch((index * PAIRS_PER_TILE) as u64)
                .map_err(|_| Error::Shape)?;
            let row = extent.row as usize;
            let column = extent.column as usize;
            let raw = source.tile(row, column)?;
            let pin = source.tile_pin(row, column);
            let mut matrix = Zeroizing::new([0; WORDS]);
            raw.import_field(&mut matrix, &mut row_l1[row..][..DIMENSION])?;
            tiles.push(PreparedTile { pin, matrix });
        }
        let max_row_l1 = row_l1.into_iter().max().unwrap_or(0);
        let mut q8 = Zeroizing::new([0; SIDE]);
        let mut input = Zeroizing::new([[0; SIDE]; POSITIONS]);
        for (original, field) in inputs.chunks_exact(SIDE).zip(input.iter_mut()) {
            import_bf16_q8_into(original, &mut *q8, 2 * SIDE).map_err(|_| CapsuleError::Field)?;
            let max_input = q8.iter().map(|word| word.unsigned_abs()).max().unwrap_or(0);
            if max_row_l1
                .checked_mul(max_input)
                .is_none_or(|bound| bound > CENTERED_LIMIT)
            {
                return Err(PairError::NoWrap);
            }
            for (out, &word) in field.iter_mut().zip(q8.iter()) {
                *out = q8_to_field(word);
            }
        }
        Ok(Self {
            source,
            grid,
            codes,
            code_pins,
            plan,
            tiles,
            input,
            horizon: AttemptHorizon { next: 0 },
            #[cfg(test)]
            final_fault: None,
            charge,
        })
    }

    pub(in super::super::super) fn run(mut self) -> Result<ProjectionOutput<'p, 'r>, PairError> {
        let mut partials = Partials::new(DIMENSION, BANDS, BATCH_SIZE).map_err(|_| Error::Shape)?;
        for (index, tile) in self.tiles.into_iter().enumerate() {
            let first_ordinal = index * PAIRS_PER_TILE;
            let (extent, _) = self
                .grid
                .batch(first_ordinal as u64)
                .map_err(|_| Error::Shape)?;
            let column = extent.column as usize;
            if tile.pin != self.source.tile_pin(extent.row as usize, column) {
                return Err(CapsuleError::Binding.into());
            }
            let mut protocol = PairProtocol::publish(
                self.plan,
                tile.pin,
                self.code_pins,
                self.codes,
                &tile.matrix,
            )?;
            for pair in 0..PAIRS_PER_TILE {
                let ordinal = first_ordinal + pair;
                let (_, positions) = self.grid.batch(ordinal as u64).map_err(|_| Error::Shape)?;
                let inputs = positions.map(|pos| &self.input[pos as usize][column..][..DIMENSION]);
                self.horizon.burn(ordinal)?;
                #[cfg(test)]
                if ordinal + 1 == ATTEMPTS {
                    protocol.fault = self.final_fault;
                }
                let accepted = protocol.verify(inputs)?;
                let [first, second] = accepted.outputs();
                partials
                    .append(ordinal, &[first.values(), second.values()])
                    .map_err(|_| CapsuleError::Binding)?;
            }
        }
        if self.horizon.next != ATTEMPTS {
            return Err(CapsuleError::Attempts.into());
        }
        let values = partials.finish().map_err(|_| CapsuleError::Binding)?;
        Ok(ProjectionOutput {
            values,
            _source: self.source,
            _charge: self.charge,
        })
    }
}

#[cfg(all(test, unix))]
#[path = "maverick_projection_tests.rs"]
mod tests;
