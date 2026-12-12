//! Sealed original BF16 projection weights. A tile authenticates weight terms,
//! not input activations, addition of a declared bias, or delegated execution.
use super::*;
use pllm_core::field_float::import_bf16_q8_into;
use pllm_core::maverick_batch::AllocationPlan;
use zeroize::Zeroizing;

#[path = "maverick_decoder_schedule.rs"]
pub(in super::super) mod decoder_schedule;

const WORDS: usize = DIMENSION * DIMENSION;
const ROW_BYTES: usize = DIMENSION * 2;
const PROJECTION_BYTES: usize = 8 * size_of::<Bf16Projection<'static>>()
    + 4 * size_of::<LegacyReaderInspection<'static>>()
    + 4 * size_of::<RawRegistration<'static>>()
    + 4 * size_of::<Sha256>();
const TILE_BYTES: usize = 4 * size_of::<Bf16Tile<'static, 'static>>()
    + 4 * size_of::<Result<Bf16Tile<'static, 'static>, Error>>()
    + 4 * ROW_BYTES
    + PROJECTION_BYTES;
const TILE_WORK: u64 = layout_work(layout_add(layout_mul(2, TILE_BYTES), 32 * WORDS));

pub(in super::super) struct Bf16Projection<'r> {
    tensor: RawTensor<'r>,
    digest: [u8; 32],
    bias: bool,
    _charge: OwnedExternalCharge,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) struct Bf16TilePin {
    projection: [u8; 32],
    row: usize,
    column: usize,
}

impl Bf16TilePin {
    pub(in super::super) fn matches_extent(self, extent: CapsuleTile) -> bool {
        [
            self.row as u64,
            self.column as u64,
            DIMENSION as u64,
            DIMENSION as u64,
        ] == [extent.row, extent.column, extent.rows, extent.columns]
    }

    pub(in super::super) fn bind_context(self, hash: &mut Sha256) {
        hash.update(self.projection);
        hash.update((self.row as u64).to_le_bytes());
        hash.update((self.column as u64).to_le_bytes());
    }
}

pub(in super::super) struct Bf16Tile<'p, 'r> {
    words: Zeroizing<[i64; WORDS]>,
    pin: Bf16TilePin,
    _projection: &'p Bf16Projection<'r>,
    _charge: OwnedExternalCharge,
}

impl<'r> Bf16Projection<'r> {
    /// Resolve weights and bias declaration through the sealed original graph.
    /// The reader already owns immutable, verified file extents.
    pub(in super::super) fn bind(
        reader: &'r RawReader,
        approved_lock: [u8; 32],
        phase: RawGraph,
        ordinal: usize,
    ) -> Result<Self, Error> {
        reader.prepay_bootstrap(layout_work(2 * PROJECTION_BYTES))?;
        let tensor = reader.weight(phase, ordinal)?;
        let inspection = reader.inspect_idle()?;
        let parts = inspection.parts();
        let plan = parts.final_custody.original.plan();
        let (graph, phase_tag) = match phase {
            RawGraph::Prefill => (&plan.prefill, 0u8),
            RawGraph::Decode => (&plan.decode, 1u8),
        };
        let inventory = &parts.physical.inventory;
        let scan = plus(graph.operations.len(), inventory.tensors.len())?;
        let work = plus(mul(scan, NAME + 64)?, 4 * PROJECTION_BYTES)?;
        let charge = admit_reader(
            &parts,
            PROJECTION_BYTES,
            u64::try_from(work).map_err(|_| Error::Bounds)?,
        )?;
        if approved_lock == [0; 32] || approved_lock != inventory.approved_lock() {
            return Err(Error::Binding);
        }
        let op = graph.operations.get(ordinal).ok_or(Error::Binding)?;
        let [input] = op.inputs.as_slice() else {
            return Err(Error::Binding);
        };
        let producer = graph.operations[..ordinal]
            .iter()
            .rev()
            .find(|producer| &producer.id == input)
            .ok_or(Error::Binding)?;
        let [rows, columns] = tensor.shape();
        if rows == 0 || columns == 0 || rows % DIMENSION != 0 || columns % DIMENSION != 0 {
            return Err(Error::Shape);
        }
        let [rows_u64, columns_u64] = [rows as u64, columns as u64];
        match op.operator {
            ModelOperator::Linear
                if op.output_shape == [graph.batch, graph.query_sequence, rows_u64]
                    && producer.output_shape
                        == [graph.batch, graph.query_sequence, columns_u64] => {}
            ModelOperator::OutputHead
                if producer.operator == ModelOperator::LastToken
                    && op.output_shape == [graph.batch, rows_u64]
                    && producer.output_shape == [graph.batch, columns_u64] => {}
            _ => return Err(Error::Binding),
        }
        require_bf16(inventory.tensors.get(tensor.tensor).ok_or(Error::Binding)?)?;
        let mut digest = Sha256::new();
        digest.update(b"pllm/maverick/bf16-q8-original-projection/v1\0");
        digest.update(approved_lock);
        digest.update(inventory.files.first().ok_or(Error::Binding)?.digest);
        digest.update([phase_tag]);
        for word in [
            graph.batch,
            graph.query_sequence,
            graph.maximum_key_sequence,
            ordinal as u64,
        ] {
            digest.update(word.to_le_bytes());
        }
        hash_extent(&parts, tensor.tensor, 2, &mut digest)?;
        let bias = match op.attributes.get("bias") {
            None | Some(serde_json::Value::Null) => false,
            Some(serde_json::Value::String(name)) => {
                let (index, bias) = inventory
                    .tensors
                    .iter()
                    .enumerate()
                    .find(|(_, tensor)| &tensor.name == name)
                    .ok_or(Error::Binding)?;
                require_bf16(bias)?;
                if bias.shape != [rows, 1] {
                    return Err(Error::Binding);
                }
                digest.update([1]);
                hash_extent(&parts, index, 1, &mut digest)?;
                true
            }
            _ => return Err(Error::Binding),
        };
        if !bias {
            digest.update([0]);
        }
        Ok(Self {
            tensor,
            digest: digest.finalize().into(),
            bias,
            _charge: charge,
        })
    }

    pub(in super::super) fn has_bias(&self) -> bool {
        self.bias
    }

    pub(in super::super) fn tensor(&self) -> &RawTensor<'r> {
        &self.tensor
    }

    pub(in super::super) fn first_norm_prefill<'a>(
        &self,
        norm: &'a RawFirstNormActivation,
        shape: [usize; 3],
        lock: [u8; 32],
    ) -> Result<(&'a [u16], decoder_schedule::DecoderSchedulePin), Error> {
        if !matches!(self.tensor.graph, RawGraph::Prefill) || self.bias {
            return Err(Error::Binding);
        }
        if norm.shape() != shape || self.tensor.shape()[1] != shape[2] {
            return Err(Error::Shape);
        }
        let words = norm.words_for_linear(&self.tensor)?;
        let schedule = decoder_schedule::DecoderSchedulePin::bind(self.tensor.reader, lock)?;
        Ok((words, schedule))
    }

    pub(in super::super) fn tile_count(&self) -> Result<usize, Error> {
        let [rows, columns] = self.tensor.shape();
        mul(rows / DIMENSION, columns / DIMENSION)
    }

    pub(in super::super) fn prefill_geometry(&self) -> ([usize; 2], OriginalMatrix) {
        let [rows, columns] = self.tensor.shape();
        (
            [rows, columns],
            OriginalMatrix {
                // The BF16 projection digest commits to both the physical extent
                // and selected operation in the original graph.
                operation: self.digest,
                source: self.digest,
                rows: rows as u64,
                columns: columns as u64,
                usage: Use::EightPositions,
            },
        )
    }

    pub(in super::super) fn tile_pin(&self, ordinal: usize) -> Result<Bf16TilePin, Error> {
        if ordinal >= self.tile_count()? {
            return Err(Error::Shape);
        }
        let column_tiles = self.tensor.shape()[1] / DIMENSION;
        Ok(Bf16TilePin {
            projection: self.digest,
            row: (ordinal / column_tiles) * DIMENSION,
            column: (ordinal % column_tiles) * DIMENSION,
        })
    }

    pub(in super::super) fn read_tile(&self, pin: Bf16TilePin) -> Result<Bf16Tile<'_, 'r>, Error> {
        self.tensor.reader.prepay_bootstrap(128)?;
        if pin.projection != self.digest {
            return Err(Error::Binding);
        }
        let charge = {
            let inspection = self.tensor.reader.inspect_idle()?;
            admit_reader(&inspection.parts(), TILE_BYTES, TILE_WORK)?
        };
        let mut tile = Bf16Tile {
            words: Zeroizing::new([0; WORDS]),
            pin,
            _projection: self,
            _charge: charge,
        };
        let columns = self.tensor.shape()[1];
        let mut row = Zeroizing::new([0u16; DIMENSION]);
        for (local, output) in tile.words.chunks_exact_mut(DIMENSION).enumerate() {
            let offset = mul(plus(mul(plus(pin.row, local)?, columns)?, pin.column)?, 2)?;
            let window = self.tensor.read(offset as u64, ROW_BYTES)?;
            for (word, bytes) in row.iter_mut().zip(window.bytes().chunks_exact(2)) {
                *word = u16::from_le_bytes([bytes[0], bytes[1]]);
            }
            import_bf16_q8_into(&row[..], output, 2 * DIMENSION).map_err(|_| Error::Binding)?;
        }
        Ok(tile)
    }
}

impl Bf16Tile<'_, '_> {
    pub(in super::super) fn numeric(&self) -> (Bf16TilePin, &[i64; WORDS]) {
        (self.pin, &self.words)
    }
}

fn require_bf16(tensor: &ExpectedTensor) -> Result<(), Error> {
    if tensor.dtype != raw::RawScalarType::Bf16Le
        || tensor.scale.is_some()
        || tensor.scale_index.is_some()
    {
        return Err(Error::Binding);
    }
    Ok(())
}

/// Incremental term above the already-live sealed reader/importer. Boot,
/// configured stack, OS cache and any future verifier/transcript owners are
/// separate. A capsule quote is reported separately because no capsule is run.
pub(in super::super) fn serial_tile_quote() -> Result<(usize, usize), Error> {
    let source = [
        PROJECTION_BYTES,
        TENSOR_CONTROL_BYTES,
        TILE_BYTES,
        raw_window_bytes()?,
    ]
    .into_iter()
    .try_fold(0, plus)?;
    let capsule = AllocationPlan::bounded()
        .map_err(|_| Error::Bounds)?
        .planned_peak_bytes();
    Ok((source, capsule))
}
