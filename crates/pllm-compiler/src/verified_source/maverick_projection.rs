//! In-process serial atomic release for one sealed D32 projection.
//! Earlier pairs verify before later transcripts exist; there is no global
//! fixation barrier and no composed soundness or privacy claim.
use super::super::{CapsuleGrid, OriginalMatrix, RawFirstNormActivation};
use super::*;
use pllm_core::field_float::column_partials::ColumnPartials;

#[path = "maverick_qkv.rs"]
pub(in super::super::super) mod qkv;

#[path = "maverick_bf16_projection.rs"]
pub(in super::super::super) mod bf16_projection;

const SIDE: usize = 256;
const POSITIONS: usize = 8;
const PAIRS_PER_TILE: usize = POSITIONS / BATCH_SIZE;
const MAX_TILES: usize = (SIDE / DIMENSION) * (SIDE / DIMENSION);
const MAX_PROJECTION_ATTEMPTS: usize = MAX_TILES * PAIRS_PER_TILE;
const _: () = assert!(PAIRS_PER_TILE <= MAX_ATTEMPTS as usize);
type Inputs<const COLUMNS: usize> = [[u16; COLUMNS]; POSITIONS];
type Partials<const ROWS: usize> = ColumnPartials<ROWS, POSITIONS>;
type Matrix = Zeroizing<[u32; WORDS]>;

struct PreparedTile {
    pin: TilePin,
    matrix: Matrix,
}

fn check_input_no_wrap(input: &[i64], max_row_l1: u64) -> Result<(), PairError> {
    let max_input = input
        .iter()
        .map(|word| word.unsigned_abs())
        .max()
        .unwrap_or(0);
    if max_row_l1
        .checked_mul(max_input)
        .is_none_or(|bound| bound > CENTERED_LIMIT)
    {
        return Err(PairError::NoWrap);
    }
    Ok(())
}

fn bound_grid<const ROWS: usize, const COLUMNS: usize>(
    shape: [usize; 2],
    original: &OriginalMatrix,
) -> Result<CapsuleGrid, PairError> {
    if shape != [ROWS, COLUMNS]
        || [original.rows, original.columns] != [ROWS as u64, COLUMNS as u64]
        || ROWS > SIDE
        || COLUMNS > SIDE
    {
        return Err(Error::Shape.into());
    }
    let grid = CapsuleGrid::new(original).map_err(|_| Error::Shape)?;
    if grid.tile_count() > MAX_TILES as u64
        || grid.batch_count() > MAX_PROJECTION_ATTEMPTS as u64
        || grid.batch_count() != grid.tile_count() * PAIRS_PER_TILE as u64
    {
        return Err(Error::Shape.into());
    }
    Ok(grid)
}

fn quote<const ROWS: usize, const COLUMNS: usize>(
    plan: AllocationPlan,
    grid: CapsuleGrid,
) -> Result<(usize, u64), PairError> {
    // Prepared tiles, converted inputs, private sums, output and move slots.
    // Raw I/O admits its live buffers separately while this charge is held.
    let projection_bytes = grid.tile_count() as usize * size_of::<PreparedTile>()
        + 8 * (size_of::<Inputs<ROWS>>()
            + size_of::<Partials<ROWS>>()
            + size_of::<[[u32; COLUMNS]; POSITIONS]>())
        + BRIDGE_BYTES;
    let bytes = plan
        .planned_peak_bytes()
        .checked_add(projection_bytes)
        .ok_or(Error::Bounds)?;
    let claims = grid.claim_count().map_err(|_| Error::Bounds)?;
    let work = capsule_work(plan, PAIRS_PER_TILE as u32)
        .checked_mul(grid.tile_count())
        .and_then(|n| {
            n.checked_add(
                CODE_PIN_WORK
                    + 2 * projection_bytes as u64
                    + 16 * ((COLUMNS * POSITIONS) as u64 + claims * DIMENSION as u64),
            )
        })
        .ok_or(Error::Bounds)?;
    Ok((bytes, work))
}

struct AttemptHorizon {
    next: usize,
    limit: usize,
}

impl AttemptHorizon {
    fn burn(&mut self, ordinal: usize) -> Result<(), CapsuleError> {
        if self.next >= self.limit {
            return Err(CapsuleError::Attempts);
        }
        if self.next != ordinal {
            return Err(CapsuleError::Binding);
        }
        self.next += 1;
        Ok(())
    }
}

pub(in super::super::super) struct ProjectionOutput<'p, 'r, const ROWS: usize> {
    values: Zeroizing<Inputs<ROWS>>,
    _source: &'p Fp8Projection<'r>,
    _charge: OwnedExternalCharge,
}

impl<const ROWS: usize> ProjectionOutput<'_, '_, ROWS> {
    pub(in super::super::super) fn values(&self) -> &Inputs<ROWS> {
        &self.values
    }
}

/// The request owns every prepared tile and one exact root horizon. Only the
/// consuming `run` can access the per-tile protocol owners or release outputs.
pub(in super::super::super) struct ProjectionRequest<
    'p,
    'r,
    'i,
    const ROWS: usize,
    const COLUMNS: usize,
> {
    prepared: PreparedProjection<'p, 'r, 'i, ROWS, COLUMNS>,
    horizon: AttemptHorizon,
    #[cfg(test)]
    final_fault: Option<ReplyFault>,
    charge: OwnedExternalCharge,
}

struct PreparedProjection<'p, 'r, 'i, const ROWS: usize, const COLUMNS: usize> {
    source: &'p Fp8Projection<'r>,
    grid: CapsuleGrid,
    codes: PairCodes<'i>,
    code_pins: CodePins,
    plan: AllocationPlan,
    tiles: Vec<PreparedTile>,
    input: Zeroizing<[[u32; COLUMNS]; POSITIONS]>,
}

impl<'p, 'r, 'i, const ROWS: usize, const COLUMNS: usize>
    ProjectionRequest<'p, 'r, 'i, ROWS, COLUMNS>
{
    pub(in super::super::super) fn admit(
        source: &'p Fp8Projection<'r>,
        expected_origin: TilePin,
        code_pins: CodePins,
        codes: PairCodes<'i>,
        inputs: &Inputs<COLUMNS>,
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
        if norm.shape() != [1, POSITIONS, COLUMNS] {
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
        let grid = bound_grid::<ROWS, COLUMNS>(source.0.shape(), &source.1)?;
        if inputs.len() != POSITIONS * COLUMNS {
            return Err(Error::Shape.into());
        }
        if source.tile_pin(0, 0) != expected_origin {
            return Err(CapsuleError::Binding.into());
        }
        let plan = AllocationPlan::bounded()?;
        let (bytes, work) = quote::<ROWS, COLUMNS>(plan, grid)?;
        let charge = {
            let inspection = source.0.reader.inspect_idle()?;
            admit_reader(&inspection.parts(), bytes, work)?
        };
        if codes.pins()? != code_pins {
            return Err(CapsuleError::Binding.into());
        }
        Ok(Self {
            prepared: PreparedProjection::prepare(source, grid, code_pins, codes, plan, inputs)?,
            horizon: AttemptHorizon {
                next: 0,
                limit: grid.batch_count() as usize,
            },
            #[cfg(test)]
            final_fault: None,
            charge,
        })
    }

    pub(in super::super::super) fn run(
        mut self,
    ) -> Result<ProjectionOutput<'p, 'r, ROWS>, PairError> {
        let source = self.prepared.source;
        let values = self.prepared.run(
            &mut self.horizon,
            #[cfg(test)]
            self.final_fault,
        )?;
        if self.horizon.next != self.horizon.limit {
            return Err(CapsuleError::Attempts.into());
        }
        Ok(ProjectionOutput {
            values,
            _source: source,
            _charge: self.charge,
        })
    }
}

impl<'p, 'r, 'i, const ROWS: usize, const COLUMNS: usize>
    PreparedProjection<'p, 'r, 'i, ROWS, COLUMNS>
{
    fn prepare(
        source: &'p Fp8Projection<'r>,
        grid: CapsuleGrid,
        code_pins: CodePins,
        codes: PairCodes<'i>,
        plan: AllocationPlan,
        inputs: &[u16],
    ) -> Result<Self, PairError> {
        // Every raw source read runs its existing debit and custody checks in
        // this phase. A successful request has already paid all source and
        // execution work on the same root; run never reads or debits source.
        let mut tiles = Vec::new();
        let tile_count = grid.tile_count() as usize;
        tiles
            .try_reserve_exact(tile_count)
            .map_err(|_| Error::Bounds)?;
        let mut row_l1 = [0; ROWS];
        for index in 0..tile_count {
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
        let mut q8 = Zeroizing::new([0; COLUMNS]);
        let mut input = Zeroizing::new([[0; COLUMNS]; POSITIONS]);
        for (original, field) in inputs.chunks_exact(COLUMNS).zip(input.iter_mut()) {
            import_bf16_q8_into(original, &mut *q8, 2 * COLUMNS)
                .map_err(|_| CapsuleError::Field)?;
            check_input_no_wrap(q8.as_slice(), max_row_l1)?;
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
        })
    }

    fn run(
        self,
        horizon: &mut AttemptHorizon,
        #[cfg(test)] final_fault: Option<ReplyFault>,
    ) -> Result<Zeroizing<Inputs<ROWS>>, PairError> {
        let start = horizon.next;
        let mut partials =
            Partials::new(DIMENSION, COLUMNS / DIMENSION, BATCH_SIZE).map_err(|_| Error::Shape)?;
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
                horizon.burn(start + ordinal)?;
                #[cfg(test)]
                if start + ordinal + 1 == horizon.limit {
                    protocol.fault = final_fault;
                }
                let accepted = protocol.verify(inputs)?;
                let [first, second] = accepted.outputs();
                partials
                    .append(ordinal, &[first.values(), second.values()])
                    .map_err(|_| CapsuleError::Binding)?;
            }
        }
        partials.finish().map_err(|_| CapsuleError::Binding.into())
    }
}

#[cfg(all(test, unix))]
#[path = "maverick_projection_tests.rs"]
mod tests;
