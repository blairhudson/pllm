//! Inactive M-X-I source join. Only a sealed original reader can issue this
//! catalog. Source-bound numeric tiles are clear projection inputs only;
//! this module admits no delegated execution or publication.
use super::*;
use pllm_core::field_float::window_linear::SourceWindow;
use pllm_core::maverick_batch::window_plan::{
    CapsuleGrid, CapsuleTile, Inventory, OriginalMatrix, Refused, Summary, Use, MAX_RECORDS,
};
use pllm_core::maverick_batch::{BATCH_SIZE, DIMENSION};
use pllm_models::ModelOperator;

#[path = "maverick_tile_pair.rs"]
pub(super) mod tile_pair;
#[path = "maverick_bf16_source.rs"]
pub(super) mod bf16;

#[derive(Debug)]
pub(super) enum JoinError {
    Source(Error),
    Planner(Refused),
}

impl From<Error> for JoinError {
    fn from(error: Error) -> Self {
        Self::Source(error)
    }
}

pub(super) struct Catalog<'r> {
    originals: Originals<'r>,
    summary: Summary,
}

struct Originals<'r> {
    matrices: Vec<OriginalMatrix>,
    plan: [u8; 32],
    has_bf16: bool,
    // Result storage retires first. No source/tensor authority is exported.
    reader: &'r RawReader,
    _charge: OwnedExternalCharge,
}

impl Catalog<'_> {
    pub(super) fn summary(&self) -> Summary {
        self.summary
    }
}

impl Drop for Originals<'_> {
    fn drop(&mut self) {
        // Keep the reader borrow live until metadata retirement, as RawTensor does.
    }
}

/// Dtype check only. Even matching weights still need source pin, exact
/// numeric/range premises, and materialization admission before execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BodyDtype {
    IneligibleBf16,
    BlockScaledE4m3Fn,
}

pub(super) struct LayerCatalog<'r> {
    originals: Originals<'r>,
    tiles: u64,
    batches: u64,
}

pub(super) struct LayerBatch<'a> {
    pub(super) original: &'a OriginalMatrix,
    pub(super) tile: CapsuleTile,
    pub(super) positions: [u64; BATCH_SIZE],
}

impl LayerCatalog<'_> {
    pub(super) fn tile_count(&self) -> u64 {
        self.tiles
    }

    pub(super) fn batch_count(&self) -> u64 {
        self.batches
    }

    pub(super) fn body_dtype(&self) -> BodyDtype {
        if self.originals.has_bf16 {
            BodyDtype::IneligibleBf16
        } else {
            BodyDtype::BlockScaledE4m3Fn
        }
    }

    pub(super) fn batch(&self, mut ordinal: u64) -> Result<LayerBatch<'_>, JoinError> {
        // Each lookup pays for a bounded scan; keeping a catalog must not give
        // unlimited free derivation or detach batches from the reader charge.
        let work = 128 + self.originals.matrices.len() as u64 * 512;
        self.originals.reader.prepay_bootstrap(work)?;
        if ordinal >= self.batches {
            return Err(JoinError::Planner(Refused::Order));
        }
        for original in &self.originals.matrices {
            let grid = CapsuleGrid::new(original).map_err(JoinError::Planner)?;
            if ordinal < grid.batch_count() {
                let (tile, positions) = grid.batch(ordinal).map_err(JoinError::Planner)?;
                return Ok(LayerBatch {
                    original,
                    tile,
                    positions,
                });
            }
            ordinal -= grid.batch_count();
        }
        Err(JoinError::Planner(Refused::Order))
    }

    pub(super) fn fp8_projection(&self, ordinal: usize) -> Result<Fp8Projection<'_>, Error> {
        let reader = self.originals.reader;
        // The catalog owns the control slots; price each lookup and extent
        // rebind independently of the RawReader::weight admission.
        reader.prepay_bootstrap(4096 + self.originals.matrices.len() as u64 * 128)?;
        let tensor = reader.weight(RawGraph::Prefill, ordinal)?;
        let (record, dtype) =
            bind_tensor(reader, &tensor, self.originals.plan, Use::EightPositions)?;
        if dtype != raw::RawScalarType::E4m3Fn
            || !self.originals.matrices.iter().any(|original| {
                original.operation == record.operation && original.source == record.source
            })
        {
            return Err(Error::Binding);
        }
        Ok(Fp8Projection(tensor, record))
    }
}

/// A D32 projection from this catalog's original reader. The host manifest
/// only admits E4M3FN under D32; it does not imply honest no-wrap for an input.
pub(super) struct Fp8Projection<'r>(RawTensor<'r>, OriginalMatrix);

pub(super) struct Fp8Tile<'p, 'r> {
    window: SourceWindow,
    weights: [u8; DIMENSION * DIMENSION],
    scales: [u16; 1],
    projection: &'p Fp8Projection<'r>,
    _charge: OwnedExternalCharge,
}

impl Fp8Tile<'_, '_> {
    pub(super) fn numeric(&self) -> (SourceWindow, &[u8], &[u16]) {
        (self.window, &self.weights, &self.scales)
    }
}

impl Drop for Fp8Tile<'_, '_> {
    fn drop(&mut self) {
        self.weights.fill(0);
        self.scales.fill(0);
    }
}

const TILE_CONTROL_BYTES: usize = layout_sum([
    layout_mul(4, size_of::<Fp8Tile<'static, 'static>>()),
    layout_mul(4, size_of::<Result<Fp8Tile<'static, 'static>, Error>>()),
    layout_mul(4, size_of::<LegacyReaderInspection<'static>>()),
    layout_mul(4, size_of::<RawRegistration<'static>>()),
    RAW_SHARED_IO_CONTROL_BYTES,
    layout_mul(64, size_of::<usize>()),
]);
const TILE_WORK: u64 = layout_work(layout_add(layout_mul(2, TILE_CONTROL_BYTES), 4 * FRAME));

impl<'r> Fp8Projection<'r> {
    pub(super) fn tile(&self, row: usize, column: usize) -> Result<Fp8Tile<'_, 'r>, Error> {
        self.0.reader.prepay_bootstrap(128)?;
        let [rows, columns] = self.0.shape();
        if row % DIMENSION != 0
            || column % DIMENSION != 0
            || plus(row, DIMENSION)? > rows
            || plus(column, DIMENSION)? > columns
        {
            return Err(Error::Shape);
        }
        let operation = self.0.reader.begin_operation()?;
        let (charge, scale) = {
            let inspection = operation.inspect()?;
            let parts = inspection.parts();
            let charge = admit_reader(&parts, TILE_CONTROL_BYTES, TILE_WORK)?;
            let scale = self.scale_at(&parts, row, column)?;
            (charge, scale)
        };
        operation.commit()?;
        let mut tile = Fp8Tile {
            window: SourceWindow {
                row_start: row,
                rows: DIMENSION,
                column_start: column,
                columns: DIMENSION,
            },
            weights: [0; DIMENSION * DIMENSION],
            scales: [scale],
            projection: self,
            _charge: charge,
        };
        for (local, output) in tile.weights.chunks_exact_mut(DIMENSION).enumerate() {
            let offset = plus(mul(plus(row, local)?, columns)?, column)?;
            let window = self
                .0
                .read(u64::try_from(offset).map_err(|_| Error::Bounds)?, DIMENSION)?;
            output.copy_from_slice(window.bytes());
        }
        Ok(tile)
    }

    // Scale selection is inseparable from the sealed weight and its global
    // coordinates. No caller-provided scale name, offset or numeric buffer.
    fn scale_at(
        &self,
        parts: &RawRegistration<'_>,
        row: usize,
        column: usize,
    ) -> Result<u16, Error> {
        let inventory = &parts.physical.inventory;
        let weight = inventory.tensors.get(self.0.tensor).ok_or(Error::Binding)?;
        let index = weight.scale_index.ok_or(Error::Binding)?;
        let scale = inventory.tensors.get(index).ok_or(Error::Binding)?;
        check_scale(weight, scale)?;
        let [rows, columns] = self.0.shape();
        let cell =
            raw::block128_scale_index(rows, columns, row, column).map_err(|_| Error::Shape)?;
        let offset = u64::try_from(mul(cell, 2)?).map_err(|_| Error::Bounds)?;
        let end = offset.checked_add(2).ok_or(Error::Bounds)?;
        if end > scale.end.checked_sub(scale.begin).ok_or(Error::Bounds)? {
            return Err(Error::Bounds);
        }
        let backing = parts.physical.files.get(scale.file).ok_or(Error::Binding)?;
        let file = backing.file.as_ref().ok_or(Error::Binding)?;
        let original = backing.original.upgrade().ok_or(Error::Binding)?;
        let pin = inventory.files.get(scale.file).ok_or(Error::Binding)?;
        if !Arc::ptr_eq(&original, file) || file.size() != pin.size {
            return Err(Error::Binding);
        }
        let position = data_start(file)?
            .checked_add(scale.begin)
            .and_then(|start| start.checked_add(offset))
            .ok_or(Error::Bounds)?;
        if position.checked_add(2).is_none_or(|end| end > file.size()) {
            return Err(Error::Bounds);
        }
        let mut bytes = [0; 2];
        file.read_unformatted(position, &mut bytes)
            .map_err(|_| Error::Binding)?;
        Ok(u16::from_le_bytes(bytes))
    }
}

#[derive(Clone, Copy)]
enum Scope {
    Prefill,
    Layer(u64),
}

// Distinct from the weight query's entry price. Covers scalar quotation,
// inspection, reservation and refusal/return slots before the record pass.
const CONTROL_BYTES: usize = layout_sum([
    layout_mul(4, size_of::<LegacyReaderInspection<'static>>()),
    layout_mul(4, size_of::<RawRegistration<'static>>()),
    layout_mul(4, size_of::<Catalog<'static>>()),
    layout_mul(4, size_of::<Result<Catalog<'static>, JoinError>>()),
    layout_mul(4, size_of::<Originals<'static>>()),
    layout_mul(4, size_of::<Result<Originals<'static>, JoinError>>()),
    layout_mul(4, size_of::<LayerCatalog<'static>>()),
    layout_mul(4, size_of::<Result<LayerCatalog<'static>, JoinError>>()),
    layout_mul(4, size_of::<CapsuleGrid>()),
    layout_mul(4, size_of::<Result<LayerBatch<'static>, JoinError>>()),
    layout_mul(4, size_of::<Result<Fp8Projection<'static>, Error>>()),
    layout_mul(4, size_of::<Inventory<'static>>()),
    layout_mul(4, size_of::<Result<Inventory<'static>, Refused>>()),
    layout_mul(4, size_of::<Sha256>()),
    layout_mul(4, size_of::<OriginalMatrix>()),
    layout_mul(4, size_of::<OwnedExternalCharge>()),
    layout_mul(64, size_of::<usize>()),
]);
const ENTRY_WORK: u64 = layout_work(layout_add(layout_mul(2, CONTROL_BYTES), 128));

fn demand(operations: usize) -> Result<(usize, u64), Error> {
    if operations > 2 * source_policy::DESCRIPTORS {
        return Err(Error::Bounds);
    }
    let records = operations.min(MAX_RECORDS);
    let bytes = plus(CONTROL_BYTES, mul(records, size_of::<OriginalMatrix>())?)?;
    // Full graph walk plus up to two backward LastToken lookups (the second
    // head, if any, is rejected before binding).
    // The core inventory's duplicate pass compares at most 32 bytes per pair.
    // Fixed slots, hashing fixed-size locators, result moves and refusal/cleanup
    // are included. RawReader::weight separately pays every source-name scan.
    let work = [
        mul(operations, 2 * NAME + 256)?,
        mul(records, 4096)?,
        mul(mul(records, records)?, 32)?,
        mul(2, bytes)?,
    ]
    .into_iter()
    .try_fold(0, plus)?;
    Ok((bytes, u64::try_from(work).map_err(|_| Error::Bounds)?))
}

/// `ordinals` is a proposed order, not a source of records, usage, or count.
/// The entire immutable original prefill decides which proposal is complete.
pub(super) fn join<'r>(
    reader: &'r RawReader,
    approved_lock: [u8; 32],
    ordinals: &[usize],
) -> Result<Catalog<'r>, JoinError> {
    let originals = collect(reader, approved_lock, ordinals, Scope::Prefill)?;
    let summary = Inventory::new(
        originals.plan,
        &originals.matrices,
        originals.matrices.len() as u64,
    )
    .map_err(JoinError::Planner)?
    .summary();
    Ok(Catalog { originals, summary })
}

/// Describes every original body projection of one sealed semantic layer.
/// `ordinals` must match the original graph's complete projection order.
pub(super) fn join_layer<'r>(
    reader: &'r RawReader,
    approved_lock: [u8; 32],
    layer: u64,
    ordinals: &[usize],
) -> Result<LayerCatalog<'r>, JoinError> {
    let originals = collect(reader, approved_lock, ordinals, Scope::Layer(layer))?;
    let mut tiles = 0u64;
    let mut batches = 0u64;
    for original in &originals.matrices {
        let grid = CapsuleGrid::new(original).map_err(JoinError::Planner)?;
        tiles = tiles.checked_add(grid.tile_count()).ok_or(Error::Bounds)?;
        batches = batches
            .checked_add(grid.batch_count())
            .ok_or(Error::Bounds)?;
    }
    Ok(LayerCatalog {
        originals,
        tiles,
        batches,
    })
}

fn collect<'r>(
    reader: &'r RawReader,
    approved_lock: [u8; 32],
    ordinals: &[usize],
    scope: Scope,
) -> Result<Originals<'r>, JoinError> {
    reader.prepay_bootstrap(ENTRY_WORK)?;
    let (charge, operations, plan) = {
        let guard = reader.inspect_idle()?;
        let parts = guard.parts();
        let prefill = &parts.final_custody.original.plan().prefill;
        let operations = prefill.operations.len();
        let (bytes, work) = demand(operations)?;
        let charge = admit_reader(&parts, bytes, work)?;
        check_legacy_parts(parts.physical, parts.companion, parts.final_custody)?;
        if approved_lock == [0; 32] || approved_lock != parts.physical.inventory.approved_lock() {
            return Err(Error::Binding.into());
        }
        if prefill.batch != 1 || prefill.query_sequence != 8 {
            return Err(JoinError::Planner(Refused::Geometry));
        }
        let mut hash = Sha256::new();
        hash.update(b"pllm/maverick/original-prefill-eight/v1");
        hash.update(approved_lock);
        hash.update(
            parts
                .physical
                .inventory
                .files
                .first()
                .ok_or(Error::Binding)?
                .digest,
        );
        (charge, operations, <[u8; 32]>::from(hash.finalize()))
    };
    if ordinals.len() > MAX_RECORDS {
        return Err(JoinError::Planner(Refused::Records));
    }
    let mut matrices = exact_vec(operations.min(MAX_RECORDS))?;
    let mut head_seen = false;
    let mut has_bf16 = false;
    for ordinal in 0..operations {
        let Some(usage) = usage(reader, ordinal, scope)? else {
            continue;
        };
        if head_seen || ordinals.get(matrices.len()) != Some(&ordinal) {
            return Err(Error::Binding.into());
        }
        head_seen = usage == Use::FinalPosition;
        let tensor = reader.weight(RawGraph::Prefill, ordinal)?;
        let (matrix, dtype) = bind_tensor(reader, &tensor, plan, usage)?;
        has_bf16 |= dtype == raw::RawScalarType::Bf16Le && usage == Use::EightPositions;
        matrices.push(matrix);
    }
    if matrices.is_empty()
        || head_seen != matches!(scope, Scope::Prefill)
        || ordinals.len() != matrices.len()
    {
        return Err(Error::Binding.into());
    }
    Ok(Originals {
        matrices,
        plan,
        has_bf16,
        reader,
        _charge: charge,
    })
}

fn usage(reader: &RawReader, ordinal: usize, scope: Scope) -> Result<Option<Use>, Error> {
    let guard = reader.inspect_idle()?;
    let parts = guard.parts();
    let operations = &parts.final_custody.original.plan().prefill.operations;
    let op = operations.get(ordinal).ok_or(Error::Binding)?;
    if let Scope::Layer(layer) = scope {
        if op.layer != Some(layer) {
            return Ok(None);
        }
    }
    Ok(match (op.operator, op.output_shape.as_slice()) {
        (ModelOperator::Linear, [1, 8, _])
            if op
                .attributes
                .get("bias")
                .is_none_or(serde_json::Value::is_null) =>
        {
            Some(Use::EightPositions)
        }
        (ModelOperator::OutputHead, [1, _])
            if op
                .attributes
                .get("bias")
                .is_none_or(serde_json::Value::is_null) =>
        {
            let [input] = op.inputs.as_slice() else {
                return Err(Error::Binding);
            };
            let last = operations[..ordinal]
                .iter()
                .rev()
                .find(|producer| &producer.id == input)
                .ok_or(Error::Binding)?;
            if last.operator != ModelOperator::LastToken {
                return Err(Error::Binding);
            }
            Some(Use::FinalPosition)
        }
        (ModelOperator::Linear | ModelOperator::OutputHead, _) => return Err(Error::Binding),
        (ModelOperator::TokenLookup | ModelOperator::RmsNorm, _) => None,
        _ if op.attributes.get("weight").is_some() => return Err(Error::Binding),
        _ => None,
    })
}

fn bind_tensor(
    reader: &RawReader,
    tensor: &RawTensor<'_>,
    plan: [u8; 32],
    usage: Use,
) -> Result<(OriginalMatrix, raw::RawScalarType), Error> {
    if !std::ptr::eq(reader, tensor.reader) || !matches!(tensor.graph, RawGraph::Prefill) {
        return Err(Error::Binding);
    }
    let guard = reader.inspect_idle()?;
    let parts = guard.parts();
    let inventory = &parts.physical.inventory;
    let expected = inventory.tensors.get(tensor.tensor).ok_or(Error::Binding)?;
    let operation = parts
        .final_custody
        .original
        .plan()
        .prefill
        .operations
        .get(tensor.operation)
        .ok_or(Error::Binding)?;
    let [rows, columns] = tensor.shape.map(|dimension| dimension as u64);
    if expected.shape != tensor.shape
        || operation.output_shape.last() != Some(&rows)
        || !matches!(
            (usage, operation.operator),
            (Use::EightPositions, ModelOperator::Linear)
                | (Use::FinalPosition, ModelOperator::OutputHead)
        )
    {
        return Err(Error::Binding);
    }
    let mut source = Sha256::new();
    source.update(b"pllm/maverick/source-extent/v1");
    source.update(inventory.approved_lock());
    let dtype = match (expected.dtype, expected.scale_index, usage) {
        (raw::RawScalarType::Bf16Le, None, _) if expected.scale.is_none() => 1,
        (raw::RawScalarType::E4m3Fn, Some(_), Use::EightPositions) => 2,
        _ => return Err(Error::Binding),
    };
    source.update([dtype]);
    hash_extent(&parts, tensor.tensor, 2, &mut source)?;
    if let Some(index) = expected.scale_index {
        let scale = inventory.tensors.get(index).ok_or(Error::Binding)?;
        check_scale(expected, scale)?;
        hash_extent(&parts, index, 2, &mut source)?;
    }
    Ok((
        OriginalMatrix {
            operation: operation_digest(plan, tensor.operation),
            source: source.finalize().into(),
            rows,
            columns,
            usage,
        },
        expected.dtype,
    ))
}

fn check_scale(weight: &ExpectedTensor, scale: &ExpectedTensor) -> Result<(), Error> {
    let [rows, columns] = weight.shape;
    raw::block128_scale_index(rows, columns, 0, 0).map_err(|_| Error::Shape)?;
    if weight.scale.as_deref() != Some(scale.name.as_str())
        || scale.rank != 2
        || scale.dtype != raw::RawScalarType::Bf16Le
        || scale.scale.is_some()
        || scale.scale_index.is_some()
        || scale.shape != [rows / 128, columns / 128]
    {
        return Err(Error::Binding);
    }
    Ok(())
}

fn operation_digest(plan: [u8; 32], ordinal: usize) -> [u8; 32] {
    let mut operation = Sha256::new();
    operation.update(plan);
    operation.update((ordinal as u64).to_le_bytes());
    operation.finalize().into()
}

fn hash_extent(
    parts: &RawRegistration<'_>,
    index: usize,
    rank: usize,
    hash: &mut Sha256,
) -> Result<(), Error> {
    let inventory = &parts.physical.inventory;
    let tensor = inventory.tensors.get(index).ok_or(Error::Binding)?;
    let pin = inventory.files.get(tensor.file).ok_or(Error::Binding)?;
    let backing = parts
        .physical
        .files
        .get(tensor.file)
        .ok_or(Error::Binding)?;
    let original = backing.original.upgrade().ok_or(Error::Binding)?;
    let file = backing.file.as_ref().ok_or(Error::Binding)?;
    if !Arc::ptr_eq(&original, file)
        || file.size() != pin.size
        || tensor.rank != rank
        || tensor.begin >= tensor.end
        || tensor.end > pin.size
    {
        return Err(Error::Binding);
    }
    hash.update(pin.digest);
    for value in [
        index as u64,
        tensor.file as u64,
        pin.size,
        tensor.begin,
        tensor.end,
        tensor.shape[0] as u64,
        tensor.shape[1] as u64,
    ] {
        hash.update(value.to_le_bytes());
    }
    Ok(())
}

#[cfg(all(test, unix))]
#[path = "maverick_source_catalog_tests.rs"]
mod tests;
