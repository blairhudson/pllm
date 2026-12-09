//! Inactive M-X-I source join. Only a sealed original reader can issue this
//! catalog. The resulting inventory describes windows; it admits no execution.
use super::*;
use pllm_core::maverick_batch::window_plan::{
    Inventory, OriginalMatrix, Refused, Summary, Use, MAX_RECORDS,
};
use pllm_models::ModelOperator;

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
    matrices: Vec<OriginalMatrix>,
    summary: Summary,
    // Result storage retires first. No source/tensor authority is exported.
    _reader: &'r RawReader,
    _charge: OwnedExternalCharge,
}

impl Catalog<'_> {
    pub(super) fn summary(&self) -> Summary {
        self.summary
    }
}

impl Drop for Catalog<'_> {
    fn drop(&mut self) {
        // Keep the reader borrow live until metadata retirement, as RawTensor does.
    }
}

// Distinct from the weight query's entry price. Covers scalar quotation,
// inspection, reservation and refusal/return slots before the record pass.
const CONTROL_BYTES: usize = layout_sum([
    layout_mul(4, size_of::<LegacyReaderInspection<'static>>()),
    layout_mul(4, size_of::<RawRegistration<'static>>()),
    layout_mul(4, size_of::<Catalog<'static>>()),
    layout_mul(4, size_of::<Result<Catalog<'static>, JoinError>>()),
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
    for ordinal in 0..operations {
        let Some(usage) = usage(reader, ordinal)? else {
            continue;
        };
        if head_seen || ordinals.get(matrices.len()) != Some(&ordinal) {
            return Err(Error::Binding.into());
        }
        head_seen = usage == Use::FinalPosition;
        let tensor = reader.weight(RawGraph::Prefill, ordinal)?;
        matrices.push(bind_tensor(reader, &tensor, plan, usage)?);
    }
    if !head_seen || ordinals.len() != matrices.len() {
        return Err(Error::Binding.into());
    }
    let count = u64::try_from(matrices.len()).map_err(|_| Error::Bounds)?;
    let summary = Inventory::new(plan, &matrices, count)
        .map_err(JoinError::Planner)?
        .summary();
    Ok(Catalog {
        matrices,
        summary,
        _reader: reader,
        _charge: charge,
    })
}

fn usage(reader: &RawReader, ordinal: usize) -> Result<Option<Use>, Error> {
    let guard = reader.inspect_idle()?;
    let parts = guard.parts();
    let operations = &parts.final_custody.original.plan().prefill.operations;
    let op = operations.get(ordinal).ok_or(Error::Binding)?;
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
) -> Result<OriginalMatrix, Error> {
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
    hash_extent(&parts, tensor.tensor, &mut source)?;
    if let Some(index) = expected.scale_index {
        let scale = inventory.tensors.get(index).ok_or(Error::Binding)?;
        check_scale(expected, scale)?;
        hash_extent(&parts, index, &mut source)?;
    }
    Ok(OriginalMatrix {
        operation: operation_digest(plan, tensor.operation),
        source: source.finalize().into(),
        rows,
        columns,
        usage,
    })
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

fn hash_extent(parts: &RawRegistration<'_>, index: usize, hash: &mut Sha256) -> Result<(), Error> {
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
        || tensor.rank != 2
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
