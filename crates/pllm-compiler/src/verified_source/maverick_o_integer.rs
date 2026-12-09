//! Inactive generated-prefill O experiment. Each pair is verified independently;
//! the private reducer is a release barrier, not a composed soundness argument.
use super::*;
use pllm_core::field_float::{
    column_partials::IntegerColumnPartials, integer_interval::IntegerInterval,
    Error as NumericError,
};
use pllm_core::maverick_batch::{Header, Mode};
use std::sync::atomic::{AtomicBool, Ordering};

const COLUMNS: usize = SIDE / DIMENSION;
const FRACTIONAL_BITS: u32 = 16;
const _: () = assert!(COLUMNS == 4 && DIMENSION % 2 == 0);

type Reducer = IntegerColumnPartials<SIDE, POSITIONS>;
type Bounds = [[IntegerInterval; DIMENSION]; POSITIONS];
type FieldInputs = [[u32; SIDE]; POSITIONS];

struct CertifiedTile {
    pin: TilePin,
    matrix: Matrix,
    bounds: Zeroizing<Bounds>,
}

#[derive(Clone, Copy)]
struct PinnedCodes<'i> {
    descriptions: PairCodes<'i>,
    pins: CodePins,
}

impl<'i> PinnedCodes<'i> {
    fn new(descriptions: PairCodes<'i>, pins: CodePins) -> Result<Self, PairError> {
        if descriptions.pins()? != pins {
            return Err(CapsuleError::Binding.into());
        }
        Ok(Self { descriptions, pins })
    }
}

struct Certificate<'p, 'r> {
    source: &'p Fp8Projection<'r>,
    grid: CapsuleGrid,
    codes: CodePins,
    inputs: Zeroizing<FieldInputs>,
    tiles: Vec<CertifiedTile>,
}

#[derive(PartialEq, Eq)]
struct PairKey {
    tile: TilePin,
    positions: [u64; BATCH_SIZE],
    attempt: u32,
}

struct PublishedO<'c, 'p, 'r> {
    certificate: &'c Certificate<'p, 'r>,
    index: usize,
    protocol: PairProtocol,
}

struct AcceptedO<'s, 'c, 'p, 'r> {
    certificate: &'c Certificate<'p, 'r>,
    key: PairKey,
    pair: AcceptedTilePair<'s>,
}

struct TilePublication {
    algebra: [u8; 32],
    session: [u8; 32],
}

struct Barrier<'c, 'p, 'r> {
    certificate: &'c Certificate<'p, 'r>,
    reducer: Option<Reducer>,
    next_ordinal: usize,
    publication: Option<TilePublication>,
}

pub(super) struct IntegerOutput<'p, 'r> {
    pub(super) words: Zeroizing<Inputs<SIDE>>,
    _source: &'p Fp8Projection<'r>,
    _charge: OwnedExternalCharge,
}

pub(super) struct IntegerOutputRequest<'p, 'r, 'i> {
    context: ContextRequest<'p, 'r, 'i>,
    source: &'p Fp8Projection<'r>,
    grid: CapsuleGrid,
    plan: AllocationPlan,
    #[cfg(test)]
    late_fault: Option<LateFault>,
    charge: OwnedExternalCharge,
}

#[cfg(test)]
enum LateFault {
    Reply(ReplyFault),
    Cancel,
}

impl<'p, 'r, 'i> IntegerOutputRequest<'p, 'r, 'i> {
    pub(super) fn admit(
        context: ContextRequest<'p, 'r, 'i>,
        source: &'p Fp8Projection<'r>,
    ) -> Result<Self, PairError> {
        let reader = context.score.binding.reader;
        if !std::ptr::eq(reader, source.0.reader) {
            return Err(Error::Binding.into());
        }
        let grid = bound_grid::<SIDE, SIDE>(source.0.shape(), &source.1)?;
        let plan = AllocationPlan::bounded()?;
        let charge = {
            let inspection = reader.inspect_idle()?;
            let parts = inspection.parts();
            let original = parts.final_custody.original.plan();
            let graph = &original.prefill;
            let (bytes, work) = output_quote(plan, grid, graph.operations.len())?;
            let charge = admit_reader(&parts, bytes, work)?;
            if original.model_family != "qwen3" || !original.transformations.is_empty() {
                return Err(Error::Binding.into());
            }
            bind_output(graph, context.context_operation, &source.0)?;
            charge
        };
        Ok(Self {
            context,
            source,
            grid,
            plan,
            #[cfg(test)]
            late_fault: None,
            charge,
        })
    }

    pub(super) fn run(self, cancelled: &AtomicBool) -> Result<IntegerOutput<'p, 'r>, PairError> {
        check_cancelled(cancelled)?;
        let Self {
            context,
            source,
            grid,
            plan,
            #[cfg(test)]
            late_fault,
            mut charge,
        } = self;
        // Carry exactly the descriptors and pins verified during prefix
        // admission. Code validation within each capsule remains mandatory.
        let prefix = &context.score.rotary.prefix.q;
        let codes = PinnedCodes::new(prefix.codes, prefix.code_pins)?;
        let context = context.run()?;
        check_cancelled(cancelled)?;
        let certificate = Certificate::build(source, grid, codes.pins, &context, cancelled)?;
        drop(context);
        let mut barrier = Barrier::new(&certificate)?;
        let mut horizon = AttemptHorizon {
            next: 0,
            limit: grid.batch_count() as usize,
        };
        for index in 0..certificate.tiles.len() {
            check_cancelled(cancelled)?;
            let mut published = barrier.publish_next(plan, codes)?;
            let first = index * PAIRS_PER_TILE;
            for ordinal in first..first + PAIRS_PER_TILE {
                #[cfg(test)]
                if ordinal + 1 == horizon.limit {
                    match late_fault {
                        Some(LateFault::Reply(fault)) => published.protocol.fault = Some(fault),
                        Some(LateFault::Cancel) => cancelled.store(true, Ordering::Release),
                        None => {}
                    }
                }
                check_cancelled(cancelled)?;
                horizon.burn(ordinal)?;
                let accepted = published.verify(ordinal, &charge)?;
                barrier.append(ordinal, accepted)?;
            }
        }
        check_cancelled(cancelled)?;
        let words = barrier.finish()?;
        drop(certificate);
        charge
            .resize_payload(size_of::<Inputs<SIDE>>())
            .map_err(|_| Error::Bounds)?;
        check_cancelled(cancelled)?;
        Ok(IntegerOutput {
            words,
            _source: source,
            _charge: charge,
        })
    }
}

fn check_cancelled(cancelled: &AtomicBool) -> Result<(), PairError> {
    if cancelled.load(Ordering::Acquire) {
        return Err(PairError::Cancelled);
    }
    Ok(())
}

fn bind_output(
    graph: &DecoderGraph,
    context_operation: usize,
    source: &RawTensor<'_>,
) -> Result<(), Error> {
    let context = graph
        .operations
        .get(context_operation)
        .ok_or(Error::Binding)?;
    let merge = follow(graph, context, ModelOperator::Reshape, None)?;
    let output = follow(graph, merge, ModelOperator::Linear, None)?;
    let shape = [1, POSITIONS as u64, SIDE as u64];
    if !matches!(source.graph, RawGraph::Prefill)
        || !std::ptr::eq(
            output,
            graph
                .operations
                .get(source.operation)
                .ok_or(Error::Binding)?,
        )
        || merge.inputs.as_slice() != [context.id.as_str()]
        || merge.output_shape != shape
        || attr_count(merge) != Some(1)
        || merge.attributes["layout"].as_str() != Some("batch_sequence_hidden")
        || output.inputs.as_slice() != [merge.id.as_str()]
        || output.output_shape != shape
        || !output.attributes["bias"].is_null()
    {
        return Err(Error::Binding);
    }
    Ok(())
}

fn output_quote(
    plan: AllocationPlan,
    grid: CapsuleGrid,
    operations: usize,
) -> Result<(usize, u64), PairError> {
    // Use the existing setup, attempt, and scratch quote, then add certificate
    // construction and retention, lifts, wide sums, moves and cleanup. Raw
    // source windows retain their separate reader charges.
    let (bytes, work) = quote::<SIDE, SIDE>(plan, grid)?;
    let tiles = grid.tile_count() as usize;
    // The fixed control allowance includes the barrier's one live tile pin.
    let scratch = (tiles + 8) * size_of::<CertifiedTile>()
        + 8 * (size_of::<Reducer>()
            + size_of::<FieldInputs>()
            + size_of::<[[i64; SIDE]; POSITIONS]>())
        + 4096;
    let certificate = 64 * tiles * POSITIONS * WORDS;
    let lift_and_reduce = 64 * (tiles + 1) * POSITIONS * DIMENSION;
    let extra = operations
        .checked_mul(8 * (NAME + 64))
        .and_then(|scan| scan.checked_add(certificate + lift_and_reduce + 2 * scratch))
        .ok_or(Error::Bounds)?;
    Ok((
        bytes.checked_add(scratch).ok_or(Error::Bounds)?,
        work.checked_add(extra as u64).ok_or(Error::Bounds)?,
    ))
}

impl<'p, 'r> Certificate<'p, 'r> {
    fn build(
        source: &'p Fp8Projection<'r>,
        grid: CapsuleGrid,
        codes: CodePins,
        context: &ContextOutput,
        cancelled: &AtomicBool,
    ) -> Result<Self, PairError> {
        let mut q8 = Zeroizing::new([[0; SIDE]; POSITIONS]);
        let mut inputs = Zeroizing::new([[0; SIDE]; POSITIONS]);
        for (position, (q8, field)) in q8.iter_mut().zip(inputs.iter_mut()).enumerate() {
            for (head, words) in context.words.iter().enumerate() {
                let range = head * WIDTH..(head + 1) * WIDTH;
                import_bf16_q8_into(&words[position], &mut q8[range], 2 * WIDTH)
                    .map_err(|_| CapsuleError::Field)?;
            }
            for (out, &word) in field.iter_mut().zip(q8.iter()) {
                *out = q8_to_field(word);
            }
        }
        let mut tiles = Vec::new();
        tiles
            .try_reserve_exact(grid.tile_count() as usize)
            .map_err(|_| Error::Bounds)?;
        for index in 0..grid.tile_count() {
            check_cancelled(cancelled)?;
            let (extent, _) = grid
                .batch(index * PAIRS_PER_TILE as u64)
                .map_err(|_| Error::Shape)?;
            let (row, column) = (extent.row as usize, extent.column as usize);
            let raw = source.tile(row, column)?;
            let mut weights = Zeroizing::new([0; WORDS]);
            raw.import_q8(&mut weights)?;
            let mut bounds = Zeroizing::new([[IntegerInterval::default(); DIMENSION]; POSITIONS]);
            for (input, bound) in q8.iter().zip(bounds.iter_mut()) {
                let input = input[column..].first_chunk().ok_or(Error::Shape)?;
                for (weights, out) in weights.chunks_exact(DIMENSION).zip(bound) {
                    *out = pair_enclosure(weights, input).map_err(|_| PairError::NoWrap)?;
                    require_centered(*out)?;
                }
            }
            let mut matrix = Matrix::new([0; WORDS]);
            for (out, &word) in matrix.iter_mut().zip(weights.iter()) {
                *out = q8_to_field(word);
            }
            tiles.push(CertifiedTile {
                pin: source.tile_pin(row, column),
                matrix,
                bounds,
            });
        }
        Ok(Self {
            source,
            grid,
            codes,
            inputs,
            tiles,
        })
    }

    fn key(&self, ordinal: usize) -> Result<PairKey, PairError> {
        let (extent, positions) = self.grid.batch(ordinal as u64).map_err(|_| Error::Shape)?;
        Ok(PairKey {
            tile: self
                .source
                .tile_pin(extent.row as usize, extent.column as usize),
            positions,
            attempt: (ordinal % PAIRS_PER_TILE) as u32,
        })
    }
}

impl<'c, 'p, 'r> PublishedO<'c, 'p, 'r> {
    fn publish(
        certificate: &'c Certificate<'p, 'r>,
        index: usize,
        plan: AllocationPlan,
        codes: PinnedCodes<'_>,
    ) -> Result<Self, PairError> {
        let tile = certificate.tiles.get(index).ok_or(CapsuleError::Binding)?;
        let key = certificate.key(index * PAIRS_PER_TILE)?;
        if tile.pin != key.tile || codes.pins != certificate.codes {
            return Err(CapsuleError::Binding.into());
        }
        let protocol = PairProtocol::publish(
            plan,
            tile.pin,
            certificate.codes,
            codes.descriptions,
            &tile.matrix,
        )?;
        Ok(Self {
            certificate,
            index,
            protocol,
        })
    }

    fn verify<'s>(
        &mut self,
        ordinal: usize,
        charge: &'s OwnedExternalCharge,
    ) -> Result<AcceptedO<'s, 'c, 'p, 'r>, PairError> {
        let cert = self.certificate;
        let key = cert.key(ordinal)?;
        let binding = self.protocol.binding;
        if self.index != ordinal / PAIRS_PER_TILE
            || binding.tile != key.tile
            || binding.codes != cert.codes
            || self.protocol.client.attempts_issued() != key.attempt
        {
            return Err(CapsuleError::Binding.into());
        }
        let column = key.tile.column;
        let input = key
            .positions
            .map(|pos| &cert.inputs[pos as usize][column..][..DIMENSION]);
        let accepted = self.protocol.verify(input)?;
        Ok(AcceptedO {
            certificate: cert,
            key,
            pair: AcceptedTilePair {
                accepted,
                _charge: charge,
            },
        })
    }
}

impl<'c, 'p, 'r> Barrier<'c, 'p, 'r> {
    fn new(certificate: &'c Certificate<'p, 'r>) -> Result<Self, PairError> {
        Ok(Self {
            certificate,
            reducer: Some(Reducer::new(DIMENSION, COLUMNS, BATCH_SIZE).map_err(|_| Error::Shape)?),
            next_ordinal: 0,
            publication: None,
        })
    }

    fn publish_next(
        &mut self,
        plan: AllocationPlan,
        codes: PinnedCodes<'_>,
    ) -> Result<PublishedO<'c, 'p, 'r>, PairError> {
        if self.reducer.is_none() || self.publication.is_some() {
            self.reducer = None;
            return Err(CapsuleError::Binding.into());
        }
        let index = self.next_ordinal / PAIRS_PER_TILE;
        let published =
            PublishedO::publish(self.certificate, index, plan, codes).inspect_err(|_| {
                self.reducer = None;
            })?;
        // Algebra can repeat across byte-identical publications. The fresh
        // split session stays fixed across this publication's four attempts.
        self.publication = Some(TilePublication {
            algebra: published.protocol.binding.algebra,
            session: published.protocol.client.session_id(),
        });
        Ok(published)
    }

    fn append(
        &mut self,
        ordinal: usize,
        accepted: AcceptedO<'_, '_, '_, '_>,
    ) -> Result<(), PairError> {
        let mut reducer = self.reducer.take().ok_or(CapsuleError::Binding)?;
        let publication = self.publication.as_ref().ok_or(CapsuleError::Binding)?;
        let expected = self.certificate.key(ordinal)?;
        if ordinal != self.next_ordinal
            || !std::ptr::eq(accepted.certificate, self.certificate)
            || accepted.key != expected
        {
            return Err(CapsuleError::Binding.into());
        }
        let tile = &self.certificate.tiles[ordinal / PAIRS_PER_TILE];
        let outputs = accepted.pair.accepted().outputs();
        let mut lifted = Zeroizing::new([[0; DIMENSION]; BATCH_SIZE]);
        for (slot, output) in outputs.iter().enumerate() {
            let expected_header = Header {
                publication: publication.algebra,
                session: publication.session,
                attempt: expected.attempt,
                mode: Mode::Batch,
                slot: slot as u8,
            };
            if output.header() != expected_header || output.values().len() != DIMENSION {
                return Err(CapsuleError::Binding.into());
            }
            let bounds = &tile.bounds[expected.positions[slot] as usize];
            for ((partial, &residue), &interval) in
                lifted[slot].iter_mut().zip(output.values()).zip(bounds)
            {
                *partial = lift(residue, interval)?;
            }
        }
        reducer
            .append(ordinal, &[&lifted[0], &lifted[1]])
            .map_err(|_| CapsuleError::Binding)?;
        self.next_ordinal += 1;
        if self.next_ordinal % PAIRS_PER_TILE == 0 {
            self.publication = None;
        }
        self.reducer = Some(reducer);
        Ok(())
    }

    fn finish(self) -> Result<Zeroizing<Inputs<SIDE>>, PairError> {
        self.reducer
            .ok_or(CapsuleError::Binding)?
            .finish_bf16(FRACTIONAL_BITS)
            .map_err(|_| CapsuleError::Binding.into())
    }
}

pub(super) fn pair_enclosure(
    weights: &[i64],
    input: &[i64; DIMENSION],
) -> Result<IntegerInterval, NumericError> {
    weights.chunks_exact(2).zip(input.chunks_exact(2)).try_fold(
        IntegerInterval::default(),
        |sum, (weight, input)| {
            let positive = weight[0]
                .max(0)
                .checked_add(weight[1].max(0))
                .ok_or(NumericError::IntegerRange)?;
            let negative = weight[0]
                .min(0)
                .checked_add(weight[1].min(0))
                .ok_or(NumericError::IntegerRange)?;
            sum.checked_add(IntegerInterval::from_signed_sums(
                positive,
                negative,
                input[0].min(input[1]),
                input[0].max(input[1]),
            )?)
        },
    )
}

pub(super) fn require_centered(interval: IntegerInterval) -> Result<(), PairError> {
    if interval.max_abs() > CENTERED_LIMIT {
        return Err(PairError::NoWrap);
    }
    Ok(())
}

pub(super) fn lift(residue: u32, interval: IntegerInterval) -> Result<i64, PairError> {
    require_centered(interval)?;
    if residue >= FIELD {
        return Err(CapsuleError::Field.into());
    }
    let residue = i64::from(residue);
    let centered = if residue > CENTERED_LIMIT as i64 {
        residue - i64::from(FIELD)
    } else {
        residue
    };
    if !interval.contains(centered) {
        return Err(PairError::NoWrap);
    }
    Ok(centered)
}

#[cfg(all(test, unix))]
#[path = "maverick_o_integer_tests.rs"]
mod tests;
