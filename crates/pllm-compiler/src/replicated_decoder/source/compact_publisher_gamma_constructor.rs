//! Isolated gamma metadata constructor. The remaining compact constructor
//! (shapes, reverse projection requests and their envelope) keeps its live tariff.
use super::{Error, SourceCollector, SourceHeaderEntry};
use crate::logical_quote::{bind, branch, call, fold, transfer, Event};
use pllm_core::exact_buffer::{layout_bytes, ExactBuffer};
use pllm_models::{ModelOperation, ModelOperator};

// A deliberately bounded attribute walk. Only RMSNorm objects are visited;
// equality with the literal "weight" can examine at most six key bytes.
const MAX_RMS_ATTRIBUTES: usize = 16;

/// One packed copy of the reached weight names and one end offset per RMSNorm.
/// Repeated keys are kept in operation order. The existing set remains the
/// active append lookup; this owner does not change its cost or representation.
pub(super) struct GammaKeys {
    bytes: Box<[u8]>,
    ends: Box<[usize]>,
}

impl GammaKeys {
    fn keys(&self) -> impl Iterator<Item = &[u8]> {
        let mut start = 0;
        self.ends.iter().map(move |&end| {
            let key = &self.bytes[start..end];
            start = end;
            key
        })
    }
}

#[derive(Default)]
struct Extent {
    keys: usize,
    bytes: usize,
}

impl Extent {
    fn backing(&self) -> Result<usize, Error> {
        let offsets = layout_bytes::<usize>(self.keys).map_err(|_| Error::Bounds)?;
        let names = layout_bytes::<u8>(self.bytes).map_err(|_| Error::Bounds)?;
        offsets.checked_add(names).ok_or(Error::Bounds)
    }
}

fn walk(
    operations: &[ModelOperation],
    mut emit: impl FnMut(&str) -> Result<(), Error>,
) -> Result<(), Error> {
    for operation in operations {
        if operation.operator != ModelOperator::RmsNorm {
            continue;
        }
        let attributes = operation.attributes.as_object().ok_or(Error::Binding)?;
        if attributes.len() > MAX_RMS_ATTRIBUTES {
            return Err(Error::Bounds);
        }
        let weight = attributes
            .iter()
            .find(|(name, _)| name.as_str() == "weight")
            .and_then(|(_, weight)| weight.as_str())
            .ok_or(Error::Binding)?;
        emit(weight)?;
    }
    Ok(())
}

fn measure(operations: &[ModelOperation]) -> Result<Extent, Error> {
    let mut extent = Extent::default();
    walk(operations, |key| {
        extent.keys = extent.keys.checked_add(1).ok_or(Error::Bounds)?;
        extent.bytes = extent.bytes.checked_add(key.len()).ok_or(Error::Bounds)?;
        Ok(())
    })?;
    Ok(extent)
}

fn pack(operations: &[ModelOperation], extent: Extent) -> Result<GammaKeys, Error> {
    #[cfg(test)]
    PACK_ENTRIES.with(|entries| entries.set(entries.get() + 1));
    let mut bytes = ExactBuffer::new(extent.bytes).map_err(|_| Error::Allocation)?;
    let mut ends = ExactBuffer::new(extent.keys).map_err(|_| Error::Allocation)?;
    let mut end = 0usize;
    walk(operations, |key| {
        end = end
            .checked_add(key.len())
            .filter(|&end| end <= extent.bytes)
            .ok_or(Error::Bounds)?;
        for &byte in key.as_bytes() {
            bytes.push(byte).map_err(|_| Error::Bounds)?;
        }
        ends.push(end).map_err(|_| Error::Bounds)
    })?;
    Ok(GammaKeys {
        bytes: bytes.finish().map_err(|_| Error::Binding)?,
        ends: ends.finish().map_err(|_| Error::Binding)?,
    })
}

#[cfg(test)]
thread_local! {
    static PACK_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Logical work, including refusal prefixes. Charge the widest branch at each
// operation, all attribute entries even on an early match, and terminal next
// calls. These rows cover traversal, metadata copy and ownership interfaces;
// allocation and retirement reserve the full logical byte extent in both
// directions, not allocator internals, RSS, or a public-route tariff.
fn repeated(events: &[Event], count: usize) -> Result<u64, Error> {
    let work = fold(events).map_err(|_| Error::Bounds)?;
    let work = work.checked_mul(count as u128).ok_or(Error::Bounds)?;
    u64::try_from(work).map_err(|_| Error::Bounds)
}

fn walk_work(operations: usize) -> Result<u64, Error> {
    use serde_json::Value;
    let next = call::<(), Option<&ModelOperation>>("operation next", true);
    let per_attribute = repeated(
        &[
            call::<(), Option<(&String, &Value)>>("attribute next", true),
            call::<&String, &str>("attribute name", false),
            call::<(&str, &str), bool>("literal comparison", false),
            transfer::<u8>("literal bytes inspected", 12),
            branch::<bool>("attribute match", false),
        ],
        MAX_RMS_ATTRIBUTES + 1,
    )?;
    let per_operation = repeated(
        &[
            next,
            branch::<ModelOperator>("RMSNorm dispatch", false),
            call::<&Value, Option<&serde_json::Map<String, Value>>>("attribute object", true),
            call::<&serde_json::Map<String, Value>, usize>("attribute count", false),
            branch::<usize>("attribute cap", false),
            call::<&serde_json::Map<String, Value>, serde_json::map::Iter<'_>>(
                "attribute iterator",
                false,
            ),
            call::<&Value, Option<&str>>("weight string", true),
            branch::<Option<&str>>("missing weight", true),
            call::<&str, Result<(), Error>>("emit weight", true),
            branch::<Result<(), Error>>("emit result", true),
        ],
        1,
    )?
    .checked_add(per_attribute)
    .ok_or(Error::Bounds)?;
    let fixed = repeated(
        &[
            call::<&[ModelOperation], std::slice::Iter<'_, ModelOperation>>(
                "operation iterator",
                false,
            ),
            next,
        ],
        1,
    )?;
    per_operation
        .checked_mul(u64::try_from(operations).map_err(|_| Error::Bounds)?)
        .and_then(|work| work.checked_add(fixed))
        .ok_or(Error::Bounds)
}

fn measure_work(operations: usize) -> Result<u64, Error> {
    let layout = repeated(
        &[
            bind::<Extent>("initial extent", false),
            call::<usize, Result<usize, pllm_core::exact_buffer::Error>>("array layout", true),
            branch::<Result<usize, pllm_core::exact_buffer::Error>>("invalid layout", true),
            call::<(usize, usize), Option<usize>>("combined backing", true),
            branch::<Option<usize>>("backing overflow", true),
        ],
        2,
    )?;
    let measures = repeated(
        &[
            call::<&str, usize>("key length", false),
            call::<(usize, usize), Option<usize>>("checked addition", true),
            call::<(usize, usize), Option<usize>>("checked addition", true),
            branch::<Option<usize>>("count overflow", true),
            branch::<Option<usize>>("length overflow", true),
            bind::<Extent>("extent update", false),
        ],
        operations,
    )?;
    walk_work(operations)?
        .checked_add(measures)
        .and_then(|work| work.checked_add(layout))
        .ok_or(Error::Bounds)
}

fn pack_work(operations: usize, extent: &Extent, backing: usize) -> Result<u64, Error> {
    let fixed = repeated(
        &[
            call::<usize, Result<ExactBuffer<u8>, pllm_core::exact_buffer::Error>>(
                "byte allocation",
                true,
            ),
            call::<usize, Result<ExactBuffer<usize>, pllm_core::exact_buffer::Error>>(
                "offset allocation",
                true,
            ),
            call::<ExactBuffer<u8>, Result<Box<[u8]>, pllm_core::exact_buffer::Error>>(
                "byte finish",
                true,
            ),
            call::<ExactBuffer<usize>, Result<Box<[usize]>, pllm_core::exact_buffer::Error>>(
                "offset finish",
                true,
            ),
            branch::<Result<ExactBuffer<u8>, pllm_core::exact_buffer::Error>>(
                "byte allocation refusal",
                true,
            ),
            branch::<Result<ExactBuffer<usize>, pllm_core::exact_buffer::Error>>(
                "offset allocation refusal",
                true,
            ),
            branch::<Result<Box<[u8]>, pllm_core::exact_buffer::Error>>(
                "byte finish refusal",
                true,
            ),
            branch::<Result<Box<[usize]>, pllm_core::exact_buffer::Error>>(
                "offset finish refusal",
                true,
            ),
            transfer::<(ExactBuffer<u8>, ExactBuffer<usize>)>("retire partial buffers", 2),
            bind::<GammaKeys>("packed owner", false),
            transfer::<GammaKeys>("publish or retire owner", 2),
        ],
        1,
    )?;
    let keys = repeated(
        &[
            call::<&str, usize>("key length", false),
            call::<(usize, usize), Option<usize>>("key end", true),
            branch::<Option<usize>>("key extent check", true),
            call::<&str, &[u8]>("key bytes", false),
            call::<&[u8], std::slice::Iter<'_, u8>>("key byte iterator", false),
            call::<(), Option<&u8>>("key byte terminal next", true),
            call::<(&mut ExactBuffer<usize>, usize), Result<(), usize>>("store offset", true),
            branch::<Result<(), usize>>("offset result", true),
        ],
        extent.keys,
    )?;
    let bytes = repeated(
        &[
            call::<(), Option<&u8>>("key byte next", true),
            transfer::<u8>("copy key byte", 1),
            call::<(&mut ExactBuffer<u8>, u8), Result<(), u8>>("store key byte", true),
            branch::<Result<(), u8>>("byte result", true),
        ],
        extent.bytes,
    )?;
    let backing = u64::try_from(backing).map_err(|_| Error::Bounds)?;
    [fixed, keys, bytes, backing, backing]
        .into_iter()
        .try_fold(walk_work(operations)?, |sum, work| {
            sum.checked_add(work).ok_or(Error::Bounds)
        })
}

/// Both debits bind to the same original plan and directory. A refusal drops
/// the consumed header; on success the collector holds its own payload charge
/// until the packed keys are dropped. `collect` includes its inline owner
/// allowance in the capacity check; the requested backing here is just the
/// two exact arrays. If packing fails, its partial buffers drop before
/// `collect` drops the header. On success, collector field order drops the
/// payload before the header releases the charge. Work debits are not refunded.
pub(super) fn build(mut header: SourceHeaderEntry) -> Result<SourceCollector<GammaKeys>, Error> {
    let operations = header.original().plan().prefill.operations.len();
    header.admit_collection(0, 0, measure_work(operations)?)?;
    let extent = measure(&header.original().plan().prefill.operations)?;
    let backing = extent.backing()?;
    header.collect(
        0,
        backing,
        pack_work(operations, &extent, backing)?,
        |original, _| pack(&original.plan().prefill.operations, extent),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replicated_decoder::program::source_entry::ingress::seal_resize_probe::{
        self, Point,
    };
    use crate::replicated_decoder::MAX_PROGRAM_BYTES;
    use pllm_garble::shared_allocation::OwnedExternalCharge;
    use std::{collections::BTreeSet, mem::size_of, sync::Arc};

    fn prepared_header() -> SourceHeaderEntry {
        let experiment = br#"{"schema":"pllm.experiment.v1","name":"compact-gamma-owner","pipeline":{"model":{"source":"original-tiny-source"},"components":{"linear":{"component":"pllm/puma-three-party-decoder/v1","params":{"weights":"public","range_policy":"checked","max_abs_activation":1,"storage":"compact"}}}},"deployment":{"kind":"local","root":"."},"budget":{"requests":1,"max_input_tokens":4,"max_new_tokens":2}}"#;
        let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
        SourceHeaderEntry::prepare_compact(experiment, config, 4, 2, [1; 32], [2; 32], [3; 32])
            .unwrap()
    }

    #[test]
    fn prepaid_gamma_constructor_owns_exact_keys_on_real_prepared_plan() {
        let header = prepared_header();
        let operations = &header.original().plan().prefill.operations;
        let expected = super::super::gamma_keys_from_operations(operations).unwrap();
        assert_eq!(expected.len(), 49);
        let root = header.clone_collection_budget().unwrap();
        let directory = Arc::downgrade(header.directory());
        let probe = seal_resize_probe::arm_first();
        let before_pack = PACK_ENTRIES.with(std::cell::Cell::get);
        let owner = build(header).unwrap();
        assert_eq!(PACK_ENTRIES.with(std::cell::Cell::get), before_pack + 1);
        let payload = owner.payload().unwrap();
        assert_eq!(payload.ends.len(), 49);
        assert_eq!(
            payload.keys().collect::<BTreeSet<_>>(),
            expected.iter().map(|key| key.as_bytes()).collect()
        );
        let name_bytes = expected.iter().map(String::len).sum::<usize>();
        assert_eq!(payload.bytes.len(), name_bytes);
        let trace = probe.trace();
        let census = trace.events[0].unwrap();
        let after_census = trace.events[6].unwrap();
        let pack = trace.events[7].unwrap();
        assert_eq!(
            (census.point, after_census.point, pack.point),
            (Point::BeforeDebit, Point::AfterPeak, Point::BeforeDebit)
        );
        assert_eq!(after_census.ledger.0 - census.ledger.0, census.visits);
        assert_eq!(pack.ledger, after_census.ledger);
        let after_pack_debit = trace.events[8].unwrap();
        assert_eq!(after_pack_debit.point, Point::BeforeManifest);
        assert_eq!(after_pack_debit.ledger.0 - pack.ledger.0, pack.visits);
        assert!(census.same_root && pack.same_root && after_pack_debit.same_root);
        let backing = name_bytes + 49 * size_of::<usize>();
        let reserved = backing + 3 * size_of::<SourceCollector<GammaKeys>>();
        assert_eq!(pack.requested - pack.used, reserved);
        assert!(pack.visits > 0 && pack.requested <= MAX_PROGRAM_BYTES);
        let held = root.budget().used_bytes();
        assert_eq!(held, pack.requested);
        assert!(directory.upgrade().is_some());
        drop(owner);
        assert!(directory.upgrade().is_none());
        assert!(held - root.budget().used_bytes() >= reserved);
    }

    #[test]
    fn prepaid_gamma_constructor_refuses_oversize_before_copy_and_retires() {
        let header = prepared_header();
        let root = header.clone_collection_budget().unwrap();
        let directory = Arc::downgrade(header.directory());
        let pressure = root
            .charge_external(
                MAX_PROGRAM_BYTES - root.budget().used_bytes() - size_of::<OwnedExternalCharge>(),
            )
            .unwrap();
        let probe = seal_resize_probe::arm_first();
        let before_pack = PACK_ENTRIES.with(std::cell::Cell::get);
        assert!(matches!(build(header), Err(Error::Bounds)));
        assert_eq!(PACK_ENTRIES.with(std::cell::Cell::get), before_pack);
        let trace = probe.trace();
        assert!(!trace.overflow);
        let last = trace.events[trace.len - 1].unwrap();
        assert_eq!(last.point, Point::CapacityRefused);
        assert!(last.requested > MAX_PROGRAM_BYTES);
        assert_eq!(last.ledger, trace.events[6].unwrap().ledger);
        assert!(directory.upgrade().is_none());
        assert!(root.budget().used_bytes() < MAX_PROGRAM_BYTES);
        drop(pressure);
    }

    #[test]
    fn prepaid_gamma_constructor_refuses_second_debit_and_retires() {
        let mut header = prepared_header();
        let directory = Arc::downgrade(header.directory());
        let census_work = measure_work(header.original().plan().prefill.operations.len()).unwrap();
        let remaining = {
            let probe = seal_resize_probe::arm_first();
            header.admit_collection(0, 0, 0).unwrap();
            let ledger = probe.trace().events[0].unwrap().ledger;
            ledger.1 - ledger.0
        };
        header
            .admit_collection(0, 0, remaining - census_work)
            .unwrap();
        let probe = seal_resize_probe::arm_first();
        let before_pack = PACK_ENTRIES.with(std::cell::Cell::get);
        assert!(matches!(build(header), Err(Error::Bounds)));
        assert_eq!(PACK_ENTRIES.with(std::cell::Cell::get), before_pack);
        let trace = probe.trace();
        assert!(!trace.overflow);
        let passed = trace.events[6].unwrap();
        let refused = trace.events[8].unwrap();
        assert_eq!(trace.len, 9);
        assert_eq!(refused.point, Point::DebitRefused);
        assert!(refused.requested <= MAX_PROGRAM_BYTES);
        assert_eq!(
            (refused.ledger.0, refused.ledger.1),
            (passed.ledger.0, passed.ledger.1)
        );
        assert!(refused.ledger.2);
        assert!(directory.upgrade().is_none());
    }

    #[test]
    fn packed_gamma_refuses_incomplete_extent_and_preserves_duplicate_order() {
        let header = prepared_header();
        let operation = header
            .original()
            .plan()
            .prefill
            .operations
            .iter()
            .find(|operation| operation.operator == ModelOperator::RmsNorm)
            .unwrap();
        let key = operation.attributes["weight"].as_str().unwrap();
        let operations = [operation.clone(), operation.clone()];
        let extent = measure(&operations).unwrap();
        assert_eq!(extent.keys, 2);
        assert_eq!(extent.bytes, 2 * key.len());
        let too_small = Extent {
            keys: 2,
            bytes: key.len(),
        };
        assert!(matches!(pack(&operations, too_small), Err(Error::Bounds)));
        let incomplete = Extent {
            keys: 3,
            bytes: extent.bytes,
        };
        assert!(matches!(pack(&operations, incomplete), Err(Error::Binding)));
        let owner = pack(&operations, extent).unwrap();
        assert_eq!(
            owner.keys().collect::<Vec<_>>(),
            [key.as_bytes(), key.as_bytes()]
        );
    }
}
