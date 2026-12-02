//! Bounded source-ordered row-block certificates. Each worker recomputes these
//! public records before the owning immutable source can enter execution.

use super::norm_bounds::{MatrixCertificate, MatrixScan};
#[cfg(test)]
use super::norm_bounds::{segment_scan_error, BoundedMatrixScan, SegmentError, Window};
use crate::semantic_producer_paths::{resolver_scratch_quote, Link, MemoState, ResolveError, Resolver};
use pllm_core::puma::Error;
use pllm_models::{DecoderGraph, ModelOperation, ModelOperator as Op};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::collections::BTreeMap;

#[path = "source_norms_requests_envelope_quote.rs"]
mod requests_envelope_quote;

const MAX_BLOCKS: usize = 4096;
pub(super) const MAX_METADATA_BYTES: usize = 1024 * 1024;

/// Logical source-event/typed-slot work, not cycles, RSS, authority or funding.
/// Evaluation itself needs future caller sponsorship. Only singleton, nonempty,
/// one-value append attempts are qualified; arbitrary chunks are not. Delegated
/// adapter/core work and completed/replacement bodies are separate components.
/// No live state, geometry, graph counts, admission or workload composition here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SourceScanWorkRates {
    pub preflight_p: u64,
    pub preflight_a: u64,
    pub preflight_s: u64,
    pub source_construct_j: u64,
    pub source_construct_reserve_error_k: u64,
    pub adapter_construct_u: u64,
    pub adapter_append_v: u64,
    pub adapter_finish_f: u64,
    pub adapter_terminal_error_mapper: u64,
    pub core_append: pllm_core::integer_bounds::MatrixScanWorkRates,
    pub core_lifecycle: pllm_core::integer_bounds::MatrixScanLifecycleRates,
    pub validation_fixed: u64,
    pub validation_record: u64,
    pub validation_block: u64,
    pub validation_terminal_error: u64,
    /// Includes scalar allowance 48, in addition to KN's typed extents.
    pub local_k_n: u64,
    /// Includes scalar allowance 16, in addition to KB's typed extents.
    pub local_k_b: u64,
    /// Includes scalar allowance 8, in addition to KR's typed extents.
    pub local_k_r: u64,
    /// Includes scalar allowance 16. Finish validation traversal is separate;
    /// this covers only consuming finish's receiver/result/Flow boundary.
    pub local_k_t: u64,
    pub source_retire_local: SourceRetireLocalRates,
    /// One terminal extra per source path, not per value. Inner core retirement
    /// and semantic retained blocks remain separate, each charged once.
    pub source_terminal_error: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SourceRetireLocalRates {
    pub source_shell: u64,
    pub record_shell: u64,
    pub retained_block: u64,
}

fn source_work_narrow(value: u128) -> Result<u64, Error> {
    u64::try_from(value).map_err(|_| Error::Bounds)
}

// Only fixed inventories supplied below; no collection, allocation or live scan.
fn source_work_sum<const N: usize>(terms: [u64; N]) -> Result<u64, Error> {
    terms.into_iter().try_fold(0u64, |sum, term| {
        sum.checked_add(term).ok_or(Error::Bounds)
    })
}

fn source_work_h<const N: usize>(k: u64, c: u64, types: [usize; N]) -> Result<u64, Error> {
    let sizes = types.into_iter().try_fold(0u64, |sum, bytes| {
        let bytes = source_work_narrow(u128::try_from(bytes).map_err(|_| Error::Bounds)?)?;
        sum.checked_add(bytes).ok_or(Error::Bounds)
    })?;
    sizes.checked_mul(k).and_then(|n| c.checked_add(n)).ok_or(Error::Bounds)
}

// P is shared by scanner construction and the disconnected layout observation.
// These are conservative H WORK pools, never typed inline-storage inventories.
fn payload_preflight_work() -> Result<u64, Error> {
    use pllm_core::integer_bounds::Error as K;
    use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
    type RE<T> = Result<T, Error>;
    type RK<T> = Result<T, K>;
    type ZE = RE<Infallible>;
    type ZK = RK<Infallible>;
    macro_rules! h { ($($t:ty),+ $(,)?) => {
        source_work_h(256, 512, [$(size_of::<$t>()),+])
    }; }
    source_work_sum([
        h!(usize, bool, (), K, Option<usize>, RK<usize>, RK<()>, ControlFlow<ZK, usize>, ZK)?,
        h!(usize, (), K, Option<usize>, RK<usize>, RK<()>, ControlFlow<ZK, ()>, ZK)?,
        h!(usize, bool, (), Error, RE<()>)?,
        h!(usize, (), Error, K, RE<()>, ControlFlow<ZE, ()>, ZE, RK<usize>, RE<usize>)?,
        h!(K, Error)?,
    ])
}

// S's original constructor destination remains BlockScan. Specializing the
// boundary to usize covers the source payload body instead; the layout caller's
// own try/residual destination is inventoried separately. No nominal-byte
// subtraction from a combined rate, and no adapter-constructor preflight A.
fn source_payload_preflight_work<T>() -> Result<u64, Error> {
    use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
    type ZE = Result<Infallible, Error>;
    source_work_h(256, 512, [size_of::<usize>(), size_of::<bool>(), size_of::<&usize>(),
        size_of::<Error>(), size_of::<Option<usize>>(), size_of::<Result<usize, Error>>(),
        size_of::<ControlFlow<ZE, usize>>(), size_of::<ZE>(), size_of::<Result<T, Error>>()])
}

/// Pure checked fixed inventories. Distinct types remain distinct even when
/// their sizes coincide. No private core layout or adapter internals exposed.
/// Successful caller counts (not computed here): P*(2B+2T+Tv), A*2B,
/// S*2T, J*2T, U*2B, V*2N, F*2B; core construction is separate.
/// Local per-pass counts N,B,B-T,T require checked subtraction. N bounds both
/// append calls and forwarded loop iterations in the singleton domain only.
/// Validation counts are independent attempts/records/block iterations, plus
/// at most one terminal; whole-map traversal/lookup and payload P are excluded.
/// ResidentBlockFinish::finish_into has different ownership, not qualified.
pub(super) fn scan_work_rates() -> Result<SourceScanWorkRates, Error> {
    use pllm_core::integer_bounds::{Error as K, MatrixCertificate as CC, MatrixScan as CM};
    use std::{collections::TryReserveError, convert::Infallible, mem::size_of, ops::ControlFlow};
    type E = Error;
    type AM = MatrixScan;
    type AC = MatrixCertificate;
    type P = Pending;
    type W = BlockScan;
    type D = BlockNorms;
    type RE<X> = Result<X, E>;
    type RK<X> = Result<X, K>;
    type ZE = RE<Infallible>;
    type ZK = RK<Infallible>;
    type FE<X> = ControlFlow<ZE, X>;
    type FK<X> = ControlFlow<ZK, X>;
    // Each macro expands to a fixed array, never a layout stand-in or heap bank.
    macro_rules! h {
        ($k:expr, $c:expr; $($ty:ty),+ $(,)?) => {
            source_work_h($k, $c, [$(size_of::<$ty>()),+])
        };
    }
    macro_rules! extent {
        ($count:expr; $ty:ty) => { h!($count, 0; $ty) };
    }
    let preflight_p = payload_preflight_work()?;
    // A explicitly owns norm_bounds::new's payload caller/propagation (53-54).
    // U therefore must NOT duplicate RE<usize>/FE<usize>/ZE here.
    let preflight_a = h!(256, 512; usize, E, RE<usize>, FE<usize>, ZE, RE<AM>)?;
    let preflight_s = source_payload_preflight_work::<W>()?;
    let source_construct_j = h!(64, 512;
        usize, bool, (), E, Vec<Block>, &mut Vec<Block>, P, Option<P>, W,
        RE<W>, AM, Option<AM>, RE<AM>, FE<AM>, Option<usize>, RE<usize>,
        FE<usize>, RE<()>, FE<()>, ZE, Result<(), TryReserveError>)?;
    // Only reserve failure's one local Vec cleanup, before any live Pending.
    let source_construct_reserve_error_k = h!(8, 64;
        TryReserveError, E, Vec<Block>, &mut Vec<Block>, usize, bool)?;
    let adapter_construct_u = h!(8, 64; usize, CM, AM, RK<CM>, RK<AM>, RE<AM>)?;
    let adapter_append_v = source_work_sum([
        h!(1, 0; &mut AM, &mut CM, RK<()>)?, extent!(2; usize)?,
        extent!(2; &[i64])?, extent!(2; RE<()>)?, 8,
    ])?;
    let adapter_finish_f = h!(32, 256;
        AM, CM, CC, AC, usize, u128, E, RK<CC>, RE<CC>, FE<CC>, ZE, RE<AC>)?;
    // Actual terminal mapping only; P already owns its own preflight mapping.
    let adapter_terminal_error_mapper = h!(4, 16; K, E)?;

    let kn = source_work_sum([
        h!(1, 0; P, RE<P>, FE<P>, Option<&mut AM>, RE<&mut AM>, FE<&mut AM>,
            &mut AM, FE<()>, &mut W, Option<usize>)?,
        extent!(2; Option<P>)?, extent!(2; RE<()>)?, extent!(3; &[i64])?,
        extent!(2; E)?, extent!(32; usize)?, extent!(16; bool)?,
    ])?;
    let kb = source_work_sum([
        h!(1, 0; Option<AM>, RE<AM>, FE<AM>, AM, RE<AC>, FE<AC>, AC, Block, E)?,
        extent!(8; usize)?, extent!(4; bool)?,
    ])?;
    let kr = source_work_sum([
        h!(1, 0; RE<AM>, FE<AM>, AM, Option<AM>)?, extent!(8; usize)?,
    ])?;
    let kt = source_work_sum([
        h!(1, 0; W, Option<P>, RE<P>, FE<P>, P, D, RE<D>, RE<()>, FE<()>, E, &D)?,
        extent!(8; usize)?, extent!(4; bool)?,
    ])?;
    // Union by TYPE of KN/KB/KR/KT, once each; not weighted KN totals.
    let terminal_inventory = h!(1, 0;
        P, Option<P>, RE<P>, FE<P>, Option<&mut AM>, RE<&mut AM>, FE<&mut AM>,
        &mut AM, RE<()>, FE<()>, &mut W, &[i64], E, Option<usize>, usize, bool,
        Option<AM>, RE<AM>, FE<AM>, AM, RE<AC>, FE<AC>, AC, Block,
        W, D, RE<D>, &D)?;
    let source_terminal_error = source_work_sum([terminal_inventory, h!(1, 0; ZE)?])?
        .checked_mul(32).and_then(|n| n.checked_add(64)).ok_or(Error::Bounds)?;

    let validation_h = h!(1, 0;
        Block, AC, CC, (usize, usize), &D, &Vec<Block>, &[Block], &Block,
        Option<&Block>, Option<AC>, Option<usize>, Option<u128>, Option<Infallible>,
        ControlFlow<Option<Infallible>, &Block>, RE<usize>, RE<()>, RE<AC>, RE<CC>,
        RE<u128>, RK<usize>, RK<()>, RK<CC>, RK<u128>, FE<usize>, FE<()>, FE<AC>,
        FE<CC>, FE<u128>, FK<usize>, FK<()>, FK<CC>, ZE, ZK, E, K)?;
    let validation_j = h!(1, 0; usize, u128, bool, ())?;
    let validation_u = source_work_sum([
        256, validation_h.checked_mul(64).ok_or(Error::Bounds)?,
        validation_j.checked_mul(128).ok_or(Error::Bounds)?,
    ])?;
    let validation_two = validation_u.checked_mul(2).ok_or(Error::Bounds)?;
    let validation_nine = validation_u.checked_mul(9).ok_or(Error::Bounds)?;
    Ok(SourceScanWorkRates {
        preflight_p, preflight_a, preflight_s, source_construct_j,
        source_construct_reserve_error_k, adapter_construct_u, adapter_append_v,
        adapter_finish_f, adapter_terminal_error_mapper,
        core_append: CM::work_rates().map_err(|_| Error::Bounds)?,
        core_lifecycle: CM::lifecycle_work_rates().map_err(|_| Error::Bounds)?,
        validation_fixed: validation_two,
        validation_record: validation_two,
        validation_block: validation_nine,
        validation_terminal_error: validation_nine,
        local_k_n: kn.checked_add(48).ok_or(Error::Bounds)?,
        local_k_b: kb.checked_add(16).ok_or(Error::Bounds)?,
        local_k_r: kr.checked_add(8).ok_or(Error::Bounds)?,
        local_k_t: kt.checked_add(16).ok_or(Error::Bounds)?,
        source_retire_local: SourceRetireLocalRates {
            source_shell: h!(1, 8; P, W)?,
            record_shell: h!(1, 8; D, Vec<Block>)?,
            retained_block: h!(1, 0; Block)?,
        },
        source_terminal_error,
    })
}

/// Pure scalar limits for quotation of ALREADY validated source descriptors.
/// No map inspection, validation, capacity credit, or change to admission order.
/// Actual capacity accounting below proves B*sizeof(Block) <= M; validation
/// separately proves at most MAX_BLOCKS per record. Keep Block private.
pub(super) const fn quote_block_limits() -> (usize, usize) {
    (MAX_BLOCKS, MAX_METADATA_BYTES / std::mem::size_of::<Block>())
}

#[cfg(test)]
pub(super) const fn retained_block_size() -> usize {
    std::mem::size_of::<Block>()
}

#[cfg(test)]
#[test]
fn scalar_block_quote_limits_keep_private_layout_and_metadata_boundary() {
    let (per_record, total) = quote_block_limits();
    assert_eq!(per_record, MAX_BLOCKS);
    assert!(total.checked_mul(std::mem::size_of::<Block>()).unwrap() <= MAX_METADATA_BYTES);
    assert!((total + 1).checked_mul(std::mem::size_of::<Block>()).unwrap() > MAX_METADATA_BYTES);
    assert!(per_record.checked_mul(usize::MAX).is_none());
}

#[cfg(test)]
#[test]
fn scalar_block_quote_counts_spare_capacity_not_just_block_length() {
    let mut blocks = Vec::with_capacity(7);
    blocks.push(Block { maximum_row_l1: 1, maximum_column_l1: 1, frobenius_squared: 1 });
    let charged = block_metadata_bytes(&blocks).unwrap();
    assert_eq!(charged, std::mem::size_of::<BlockNorms>() + blocks.capacity() * std::mem::size_of::<Block>());
    assert!(blocks.len() * std::mem::size_of::<Block>() <= charged);
    assert!(blocks.capacity() > blocks.len());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Block {
    maximum_row_l1: u128,
    maximum_column_l1: u128,
    frobenius_squared: u128,
}

/// Public source metadata, never a proof of a caller's private values. Shape,
/// exact source contents and every statistic are verified by the source owner.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockNorms {
    rows: usize,
    columns: usize,
    block_rows: usize,
    blocks: Vec<Block>,
}

pub type SourceNorms = BTreeMap<String, BlockNorms>;

/// Native norm-metadata payload envelope, not allocator overhead or process RSS.
/// Covers four whole-set owners (input, construction/import clones and overlap),
/// one geometry-request map, and the largest scan plus its completed output.
/// Caller-owned graph, source/frame buffers and serialized manifest bytes are
/// excluded. Call before cloning records or constructing a scan. Existing
/// geometry maps are borrowed; this calculation performs no allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ImportEnvelope {
    pub retained_bytes: usize,
    pub request_bytes: usize,
    pub largest_scan_bytes: usize,
    pub largest_output_bytes: usize,
    pub total_bytes: usize,
}

// Charge a full, generously sized tree node PER entry, including unused slots
// and child edges. Current native std BTree nodes have at most 11 key/value
// slots and 12 edges; 16 slots and 128 bookkeeping bytes deliberately overcount.
// No allocator headers, caller buffers or empirical RSS enter this allowance.
fn tree_entry_bytes<T>() -> Result<usize, Error> {
    std::mem::size_of::<T>()
        .checked_add(std::mem::size_of::<usize>())
        .and_then(|n| n.checked_mul(16))
        .and_then(|n| n.checked_add(128))
        .ok_or(Error::Bounds)
}

impl ImportEnvelope {
    fn add(
        &mut self,
        key_bytes: usize,
        rows: usize,
        columns: usize,
        width: usize,
        record_bytes: usize,
    ) -> Result<(), Error> {
        let scan = BlockScan::payload_bytes(rows, columns, width)?;
        let norm_node = tree_entry_bytes::<(String, BlockNorms)>()?;
        let record = record_bytes
            .checked_add(key_bytes)
            .and_then(|n| n.checked_add(norm_node))
            .ok_or(Error::Bounds)?;
        let request = key_bytes
            .checked_add(tree_entry_bytes::<(String, (usize, usize, usize))>()?)
            .ok_or(Error::Bounds)?;
        if self.retained_bytes == 0 {
            self.retained_bytes = std::mem::size_of::<SourceNorms>();
            self.request_bytes = std::mem::size_of::<BTreeMap<String, (usize, usize, usize)>>();
        }
        self.retained_bytes = self
            .retained_bytes
            .checked_add(record)
            .ok_or(Error::Bounds)?;
        self.request_bytes = self
            .request_bytes
            .checked_add(request)
            .ok_or(Error::Bounds)?;
        self.largest_scan_bytes = self.largest_scan_bytes.max(scan);
        self.largest_output_bytes = self.largest_output_bytes.max(record_bytes);
        self.total_bytes = self
            .retained_bytes
            .checked_mul(4)
            .and_then(|n| n.checked_add(self.request_bytes))
            .and_then(|n| n.checked_add(self.largest_scan_bytes))
            .and_then(|n| n.checked_add(self.largest_output_bytes))
            .filter(|n| *n <= MAX_METADATA_BYTES)
            .ok_or(Error::Bounds)?;
        Ok(())
    }
}

/// Builder and worker-import preflight. Includes actual Vec/String capacities,
/// so oversized caller reservations cannot hide behind their logical lengths.
pub(super) fn import_envelope(norms: &SourceNorms) -> Result<ImportEnvelope, Error> {
    metadata_bytes(norms)?;
    let mut envelope = ImportEnvelope::default();
    for (key, record) in norms {
        record.validate(record.rows, record.columns)?;
        envelope.add(
            key.capacity(),
            record.rows,
            record.columns,
            record.block_rows,
            record.metadata_bytes()?,
        )?;
    }
    Ok(envelope)
}

/// Publisher preflight before the first BlockScan or retained norm-map clone.
/// BlockScan reserves the planned record count and checks exposed capacity. Requests are
/// normally produced by `requests`; malformed/overflowing geometries reject too.
pub(super) fn requests_envelope(
    requests: &BTreeMap<String, (usize, usize, usize)>,
) -> Result<ImportEnvelope, Error> {
    let mut envelope = ImportEnvelope::default();
    for (key, &(rows, columns, width)) in requests {
        // Validate before division, including width==0 and product overflow.
        BlockScan::payload_bytes(rows, columns, width)?;
        let record = rows
            .div_ceil(width)
            .checked_mul(std::mem::size_of::<Block>())
            .and_then(|n| n.checked_add(std::mem::size_of::<BlockNorms>()))
            .ok_or(Error::Bounds)?;
        envelope.add(key.capacity(), rows, columns, width, record)?;
    }
    Ok(envelope)
}

pub(super) fn digest(norms: &SourceNorms) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"pllm.replicated-decoder.public-source-block-norms.v1");
    h.update((norms.len() as u64).to_le_bytes());
    for (key, norms) in norms {
        h.update((key.len() as u64).to_le_bytes());
        h.update(key);
        for value in [
            norms.rows,
            norms.columns,
            norms.block_rows,
            norms.blocks.len(),
        ] {
            h.update((value as u64).to_le_bytes());
        }
        for block in &norms.blocks {
            for value in [
                block.maximum_row_l1,
                block.maximum_column_l1,
                block.frobenius_squared,
            ] {
                h.update(value.to_le_bytes());
            }
        }
    }
    h.finalize().into()
}

pub(super) fn metadata_bytes(norms: &SourceNorms) -> Result<usize, Error> {
    norms.iter().try_fold(0usize, |bytes, (key, record)| {
        bytes
            .checked_add(record.metadata_bytes()?)
            .and_then(|n| n.checked_add(key.capacity()))
            .and_then(|n| n.checked_add(256))
            .filter(|n| *n <= MAX_METADATA_BYTES)
            .ok_or(Error::Bounds)
    })
}

pub(super) fn validate_set(
    graph: &DecoderGraph,
    shapes: &BTreeMap<String, Vec<usize>>,
    norms: &SourceNorms,
) -> Result<(), Error> {
    metadata_bytes(norms)?;
    if norms.is_empty() {
        return Ok(());
    }
    let required = requests(graph)?;
    if required.len() != norms.len() {
        return Err(Error::Binding);
    }
    for (key, (rows, columns, block_rows)) in required {
        let record = norms.get(&key).ok_or(Error::Binding)?;
        let shape = shapes.get(&key).ok_or(Error::Binding)?;
        if record.geometry() != (rows, columns, block_rows)
            || (shape.as_slice() != [rows, columns]
                && !(columns == 1 && shape.as_slice() == [rows]))
        {
            return Err(Error::Shape);
        }
        record.validate(rows, columns)?;
    }
    Ok(())
}

impl BlockNorms {
    #[cfg(test)]
    pub(super) fn serialized_block_count(&self) -> usize {
        self.blocks.len()
    }

    pub(super) fn validate(&self, rows: usize, columns: usize) -> Result<(), Error> {
        validate_parts(
            self.rows,
            self.columns,
            self.block_rows,
            &self.blocks,
            rows,
            columns,
        )
    }

    pub(super) fn geometry(&self) -> (usize, usize, usize) {
        (self.rows, self.columns, self.block_rows)
    }

    pub(super) fn block(&self, start: usize, rows: usize) -> Option<MatrixCertificate> {
        block_parts(
            self.rows,
            self.columns,
            self.block_rows,
            &self.blocks,
            start,
            rows,
        )
    }

    pub(super) fn metadata_bytes(&self) -> Result<usize, Error> {
        block_metadata_bytes(&self.blocks)
    }
}

#[cfg(test)]
pub(super) const fn block_element_bytes_for_test() -> usize {
    std::mem::size_of::<Block>()
}

// Vec, rather than a slice: retained capacity is part of the metadata bound.
fn block_metadata_bytes(blocks: &Vec<Block>) -> Result<usize, Error> {
    blocks
        .capacity()
        .checked_mul(std::mem::size_of::<Block>())
        .and_then(|n| n.checked_add(std::mem::size_of::<BlockNorms>()))
        .ok_or(Error::Bounds)
}

// Check actual exposed block backing against the already quoted allowance.
// This does not bound transient allocation or refusal-path allocation peaks.
fn check_block_capacity(capacity: usize, allowance: usize) -> Result<(), Error> {
    let bytes = capacity
        .checked_mul(std::mem::size_of::<Block>())
        .ok_or(Error::Bounds)?;
    if bytes > allowance {
        return Err(Error::Allocation);
    }
    Ok(())
}

fn block_parts(
    actual_rows: usize,
    actual_columns: usize,
    block_rows: usize,
    blocks: &[Block],
    start: usize,
    rows: usize,
) -> Option<MatrixCertificate> {
    if block_rows == 0 || start % block_rows != 0 || rows == 0 || start >= actual_rows {
        return None;
    }
    let record = *blocks.get(start / block_rows)?;
    if rows != block_rows.min(actual_rows - start) {
        return None;
    }
    Some(MatrixCertificate {
        rows,
        columns: actual_columns,
        maximum_row_l1: record.maximum_row_l1,
        maximum_column_l1: record.maximum_column_l1,
        frobenius_squared: record.frobenius_squared,
    })
}

// Generated test witnesses share the fixed checks, including their refusal order.
// Ordinary records always retain the complete per-block replay below.
macro_rules! block_validation_replay {
    (generated, $actual_rows:ident, $actual_columns:ident, $block_rows:ident, $blocks:ident) => {};
    (ordinary, $actual_rows:ident, $actual_columns:ident, $block_rows:ident, $blocks:ident) => {
        for index in 0..$blocks.len() {
            let rows = $block_rows.min($actual_rows - index * $block_rows);
            block_parts(
                $actual_rows,
                $actual_columns,
                $block_rows,
                $blocks,
                index * $block_rows,
                rows,
            )
            .ok_or(Error::Shape)?
            .operator_squared()?;
        }
    };
}

macro_rules! emit_block_validation {
    ($validate:ident, $mode:ident) => {
fn $validate(
    actual_rows: usize,
    actual_columns: usize,
    block_rows: usize,
    blocks: &Vec<Block>,
    rows: usize,
    columns: usize,
) -> Result<(), Error> {
    MatrixScan::payload_bytes(block_rows, columns)?;
    if (actual_rows, actual_columns) != (rows, columns)
        || rows == 0
        || blocks.len() != rows.div_ceil(block_rows)
        || blocks.len() > MAX_BLOCKS
        || block_metadata_bytes(blocks)? > MAX_METADATA_BYTES
    {
        return Err(Error::Shape);
    }
    block_validation_replay!($mode, actual_rows, actual_columns, block_rows, blocks);
    Ok(())
}
    };
}

emit_block_validation!(validate_parts, ordinary);

struct Pending {
    rows: usize,
    columns: usize,
    block_rows: usize,
    offset: usize,
    scan: Option<MatrixScan>,
    blocks: Vec<Block>,
}

/// Holds only column totals for the current block and completed public records.
/// Errors retire the entire scan; source import owns the enclosing transaction.
pub(super) struct BlockScan(Option<Pending>);

/// Dynamic backing only. Nested headers are already inside BlockScan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PendingBlockBacking {
    pub blocks_len: usize,
    pub blocks_capacity: usize,
    pub block_bytes: usize,
    pub inner: Option<Option<pllm_core::integer_bounds::ColumnBacking>>,
    pub dynamic_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExactBlockLayout {
    pub blocks: usize,
    pub block_bytes: usize,
    pub column_bytes: usize,
}

fn exact_buffer_error(error: pllm_core::exact_buffer::Error) -> Error {
    match error {
        pllm_core::exact_buffer::Error::Allocation => Error::Allocation,
        _ => Error::Bounds,
    }
}

// Both append selections use the identical numeric/take/restore body. The
// ordinary arm emits no additional statement, including no geometry division.
macro_rules! block_push_guard {
    (ordinary, $pending:ident) => {};
    (exact, $pending:ident) => {
        if $pending.block_rows == 0 { return Err(Error::Shape); }
        let target = $pending.rows.div_ceil($pending.block_rows);
        check_exact_block_push($pending.blocks.len(), target, $pending.blocks.capacity())?;
    };
}

fn check_exact_block_push(length: usize, target: usize, capacity: usize) -> Result<(), Error> {
    if length >= target { return Err(Error::Shape); }
    if length >= capacity { return Err(Error::Allocation); }
    Ok(())
}

macro_rules! block_entry_guard {
    (ordinary, $pending:ident) => {};
    (generated, $pending:ident) => {};
    (active, $pending:ident) => {};
    (exact, $pending:ident) => {
        if $pending.block_rows == 0 { return Err(Error::Shape); }
    };
}

macro_rules! block_complete {
    (generated, $pending:ident) => {
        $pending.blocks.extend($pending.scan.take().ok_or(Error::Binding)?)?;
    };
    ($mode:ident, $pending:ident) => {
        let record = $pending.scan.take().ok_or(Error::Binding)?.finish()?;
        block_push_guard!($mode, $pending);
        $pending.blocks.push(Block {
            maximum_row_l1: record.maximum_row_l1,
            maximum_column_l1: record.maximum_column_l1,
            frobenius_squared: record.frobenius_squared,
        });
    };
}

// Lexical selection only: ordinary/exact/generated retain their original
// statements and order. The dormant active witness owns its full inner scan.
macro_rules! block_append_values {
    (active, $pending:ident, $local:ident, $values:ident, $count:ident) => {
        $pending.scan.as_mut().ok_or(Error::Binding)?
            .append($pending.offset, $local, &$values[..$count])?;
    };
    ($mode:ident, $pending:ident, $local:ident, $values:ident, $count:ident) => {
        $pending
            .scan
            .as_mut()
            .ok_or(Error::Binding)?
            .append($local, &$values[..$count])?;
    };
}

macro_rules! block_advance {
    (active, $pending:ident, $new:ident, $first_row:ident, $rows:ident) => {
        let end = $pending.scan.as_ref().ok_or(Error::Binding)?.end;
        // Same consuming finish and record insertion, before any successor.
        block_complete!(ordinary, $pending);
        let next = $first_row + $rows;
        if next < $pending.rows {
            $pending.scan = Some(ActiveBlock::$new(
                ($pending.rows - next).min($pending.block_rows),
                $pending.columns,
                end,
            )?);
        }
    };
    ($mode:ident, $pending:ident, $new:ident, $first_row:ident, $rows:ident) => {
        block_advance!($mode, MatrixScan, $pending, $new, $first_row, $rows);
    };
    ($mode:ident, $scan:ident, $pending:ident, $new:ident, $first_row:ident, $rows:ident
        $(, $before_successor:ident)?) => {
        block_complete!($mode, $pending);
        let next = $first_row + $rows;
        if next < $pending.rows {
            $($before_successor(&$pending.blocks)?;)?
            $pending.scan = Some($scan::$new(
                ($pending.rows - next).min($pending.block_rows),
                $pending.columns,
            )?);
        }
    };
}

macro_rules! emit_block_append {
    ($append:ident, $new:ident, $mode:ident) => {
    pub(super) fn $append(&mut self, offset: usize, mut values: &[i64]) -> Result<(), Error> {
        let mut pending = self.0.take().ok_or(Error::Binding)?;
        block_entry_guard!($mode, pending);
        if offset != pending.offset
            || values.is_empty()
            || offset
                .checked_add(values.len())
                .is_none_or(|n| n > pending.rows * pending.columns)
        {
            return Err(Error::Shape);
        }
        while !values.is_empty() {
            let first_row = pending.blocks.len() * pending.block_rows;
            let rows = (pending.rows - first_row).min(pending.block_rows);
            let local = pending.offset - first_row * pending.columns;
            let count = values.len().min(rows * pending.columns - local);
            block_append_values!($mode, pending, local, values, count);
            pending.offset += count;
            values = &values[count..];
            if local + count == rows * pending.columns {
                block_advance!($mode, pending, $new, first_row, rows);
            }
        }
        self.0 = Some(pending);
        Ok(())
    }
    };
}

#[cfg(test)]
mod exact_block_tests {
    use super::*;

    fn endpoint<A, R>(key: &'static str, k: u64, v: u64) -> ExactNormRow {
        ExactNormRow { key, arguments: std::any::type_name::<A>(), output: std::any::type_name::<R>(),
            bytes: 2 * std::mem::size_of::<A>() + 2 * std::mem::size_of::<R>(), calls: k, controls: v }
    }
    fn propagation<T>(key: &'static str) -> ExactNormRow {
        use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
        ExactNormRow { key, arguments: std::any::type_name::<Result<T, Error>>(),
            output: std::any::type_name::<ControlFlow<Result<Infallible, Error>, T>>(),
            bytes: size_of::<Result<T, Error>>() + size_of::<ControlFlow<Result<Infallible, Error>, T>>()
                + size_of::<Result<Infallible, Error>>(), calls: 0, controls: 3 }
    }
    fn oracle(rows: &[ExactNormRow]) -> u128 {
        rows.iter().map(|r| { let e = u128::from(r.calls) + u128::from(r.controls);
            e + 2 * r.bytes as u128 * (e + 1) }).sum()
    }
    // Independent handwritten source endpoints, not norm_exact_* produced rows.
    fn expected_constructor() -> [ExactNormRow; 17] {
        use pllm_core::exact_buffer::{Error as Raw, ExactBuffer};
        [endpoint::<(usize, usize, usize), Result<ExactBlockLayout, Error>>("layout-call", 1, 0),
            propagation::<ExactBlockLayout>("layout-caller-try"),
            endpoint::<(usize, usize), usize>("block-quotient", 0, 1),
            endpoint::<usize, Result<usize, Raw>>("block-layout-raw", 1, 0),
            endpoint::<Raw, Error>("block-layout-map", 1, 0), propagation::<usize>("block-layout-try"),
            endpoint::<usize, Result<usize, Error>>("column-layout", 1, 0), propagation::<usize>("column-layout-try"),
            endpoint::<usize, Result<ExactBuffer<Block>, Raw>>("blocks-acquire-raw", 1, 0),
            endpoint::<Raw, Error>("blocks-acquire-map", 1, 0), propagation::<ExactBuffer<Block>>("blocks-acquire-try"),
            endpoint::<ExactBuffer<Block>, Vec<Block>>("prefix-transfer", 1, 0),
            propagation::<MatrixScan>("inner-constructor-caller-try"),
            endpoint::<(Raw, Error), Error>("block-map-bodies", 0, 8),
            endpoint::<(usize, usize, usize, ExactBlockLayout), Result<ExactBlockLayout, Error>>("layout-local-return", 0, 5),
            endpoint::<(ExactBuffer<Block>, Vec<Block>, Error), Result<BlockScan, Error>>("source-constructor-failure", 0, 8),
            endpoint::<(ExactBlockLayout, Vec<Block>, Pending, Option<Pending>, BlockScan,
                Option<MatrixScan>, usize), Result<BlockScan, Error>>("install-source-owner", 0, 12)]
    }
    fn expected_guards() -> [ExactNormRow; 4] {
        [endpoint::<(usize, usize, usize), Result<(), Error>>("push-guard-call", 1, 0),
            propagation::<()>("push-guard-try"),
            endpoint::<(usize, usize, usize, bool, Error), Result<(), Error>>("push-guard-body", 0, 6),
            endpoint::<(usize, usize, bool), usize>("push-zero-quotient", 0, 3)]
    }
    fn expected_adapter_rows() -> [ExactNormRow; 5] {
        use pllm_core::integer_bounds::{Error as K, MatrixScan as C};
        [endpoint::<(usize, usize, usize), Result<C, K>>("raw", 1, 0),
            endpoint::<C, MatrixScan>("map", 1, 0),
            endpoint::<Result<C, K>, Result<MatrixScan, K>>("map-result", 0, 1),
            endpoint::<K, Error>("error", 1, 0),
            endpoint::<Result<MatrixScan, K>, Result<MatrixScan, Error>>("mapped", 0, 1)]
    }
    fn expected_adapter() -> u128 {
        oracle(&expected_adapter_rows())
    }
    fn expected_column_rows() -> [ExactNormRow; 7] {
        use pllm_core::{exact_buffer::Error as Raw, integer_bounds::Error as K};
        [endpoint::<usize, Result<usize, Raw>>("raw-layout", 1, 0),
            endpoint::<Raw, K>("core-map", 1, 0),
            endpoint::<Result<usize, Raw>, Result<usize, K>>("core-return", 0, 1),
            endpoint::<(Raw, K), K>("core-map-body", 0, 4),
            endpoint::<usize, Result<usize, K>>("core-column-layout", 1, 0),
            endpoint::<K, Error>("layout-error-map", 1, 0),
             endpoint::<Result<usize, K>, Result<usize, Error>>("layout-mapped-result", 0, 1)]
    }

    // Handwritten old P/S contracts; no production H/reducer in expected values.
    fn payload_pool_oracle() -> (u128, u128, u128) {
        use pllm_core::integer_bounds::Error as K;
        use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
        type RE<T> = Result<T, Error>;
        type RK<T> = Result<T, K>;
        type ZE = RE<Infallible>;
        type ZK = RK<Infallible>;
        macro_rules! h { ($($t:ty),+ $(,)?) => {
            512u128 + 256 * [$(size_of::<$t>() as u128),+].into_iter().sum::<u128>()
        }; }
        let p = h!(usize, bool, (), K, Option<usize>, RK<usize>, RK<()>, ControlFlow<ZK, usize>, ZK)
            + h!(usize, (), K, Option<usize>, RK<usize>, RK<()>, ControlFlow<ZK, ()>, ZK)
            + h!(usize, bool, (), Error, RE<()>)
            + h!(usize, (), Error, K, RE<()>, ControlFlow<ZE, ()>, ZE, RK<usize>, RE<usize>)
            + h!(K, Error);
        let payload_s = h!(usize, bool, &usize, Error, Option<usize>, RE<usize>,
            ControlFlow<ZE, usize>, ZE, RE<usize>);
        let constructor_s = h!(usize, bool, &usize, Error, Option<usize>, RE<usize>,
            ControlFlow<ZE, usize>, ZE, RE<BlockScan>);
        (p, payload_s, constructor_s)
    }
    fn expected_raw_layout_body() -> [ExactNormRow; 7] {
        use std::alloc::{Layout, LayoutError};
        use pllm_core::exact_buffer::Error as Raw;
        [endpoint::<usize, Result<Layout, LayoutError>>("array-layout", 1, 0),
            endpoint::<Result<Layout, LayoutError>, Result<usize, LayoutError>>("layout-size-map", 1, 0),
            endpoint::<Layout, usize>("layout-size-callback", 1, 0),
            endpoint::<&Layout, usize>("layout-size-borrow", 1, 0),
            endpoint::<Result<usize, LayoutError>, Result<usize, Raw>>("layout-overflow-map", 1, 0),
            endpoint::<LayoutError, Raw>("layout-overflow-callback", 1, 0),
            endpoint::<Result<usize, Raw>, Result<usize, Raw>>("raw-layout-return", 0, 1)]
    }
    fn expected_layout_boundary() -> [ExactNormRow; 7] {
        use std::convert::Infallible;
        use pllm_core::{exact_buffer::Error as Raw, integer_bounds::Error as K};
        [endpoint::<(usize, usize, usize), Result<usize, Error>>("source-payload-call", 1, 0),
            propagation::<usize>("source-payload-try"),
            endpoint::<usize, ()>("source-payload-discard", 0, 1),
            endpoint::<Result<usize, Raw>, Result<usize, Error>>("block-layout-mapped-result", 1, 0),
            endpoint::<K, Error>("column-adapter-map-body", 0, 5),
            endpoint::<Result<Infallible, Error>, Result<ExactBlockLayout, Error>>("layout-residual-return", 1, 0),
            endpoint::<&Option<usize>, bool>("source-product-is-none", 1, 0)]
    }
    fn expected_payload_inline_cells() -> [ExactLayoutInlineCell; 17] {
        use pllm_core::integer_bounds::Error as K;
        use std::{convert::Infallible, ops::ControlFlow};
        type ZE = Result<Infallible, Error>;
        type ZK = Result<Infallible, K>;
        // Independent typed inventory, not P+S converted to an inline rate.
        fn cell<T>(key: &'static str) -> ExactLayoutInlineCell {
            ExactLayoutInlineCell { key, ty: std::any::type_name::<T>(), bytes: std::mem::size_of::<T>(), count: 256 }
        }
        [cell::<usize>("value-cells"), cell::<bool>("predicates"), cell::<()>("unit"),
            cell::<&usize>("filter-argument"), cell::<Error>("source-error"), cell::<K>("core-error"),
            cell::<Option<usize>>("checked-values"), cell::<Result<usize, Error>>("source-value-result"),
            cell::<Result<(), Error>>("source-shape-result"), cell::<Result<usize, K>>("core-value-result"),
            cell::<Result<(), K>>("core-shape-result"), cell::<ZE>("source-residual"), cell::<ZK>("core-residual"),
            cell::<ControlFlow<ZE, usize>>("source-value-branch"), cell::<ControlFlow<ZE, ()>>("source-shape-branch"),
            cell::<ControlFlow<ZK, usize>>("core-value-branch"), cell::<ControlFlow<ZK, ()>>("core-shape-branch")]
    }
    fn payload_inline_oracle() -> u128 {
        expected_payload_inline_cells().into_iter().map(|c| c.bytes as u128 * c.count as u128).sum()
    }

    #[test]
    fn disconnected_layout_profile_has_independent_rows_pools_and_two_axes() {
        use pllm_core::exact_buffer::Error as Raw;
        let layout = [endpoint::<(usize, usize), usize>("block-quotient", 0, 1),
            endpoint::<usize, Result<usize, Raw>>("block-layout-raw", 1, 0),
            endpoint::<Raw, Error>("block-layout-map", 1, 0), propagation::<usize>("block-layout-try"),
            endpoint::<usize, Result<usize, Error>>("column-layout", 1, 0), propagation::<usize>("column-layout-try"),
            endpoint::<(usize, usize, usize, ExactBlockLayout), Result<ExactBlockLayout, Error>>(
                "layout-local-return", 0, 5)];
        let mapper = [endpoint::<(Raw, Error), Error>("block-layout-map-body", 0, 4)];
        let raw = expected_raw_layout_body();
        let boundary = expected_layout_boundary();
        assert_eq!(norm_exact_layout_rows(), layout);
        assert_eq!([norm_block_layout_mapper_body()], mapper);
        assert_eq!(norm_raw_layout_body_rows::<Block>(), raw);
        assert_eq!(norm_raw_layout_body_rows::<u128>(), raw);
        assert_eq!(norm_layout_boundary_rows(), boundary);
        assert_eq!(norm_layout_payload_inline_cells(), expected_payload_inline_cells());
        // Existing scanner oracle checks EVERY key/type/count and original total.
        // Factoring must not silently split its combined mapper bank or reorder it.
        assert_eq!(norm_exact_constructor_rows(), expected_constructor());
        assert_eq!(u128::from(norm_rows_work(norm_exact_constructor_rows()).unwrap()), oracle(&expected_constructor()));
        let (p, s, old_s) = payload_pool_oracle();
        assert_eq!(u128::from(payload_preflight_work().unwrap()), p);
        assert_eq!(u128::from(source_payload_preflight_work::<usize>().unwrap()), s);
        let old = scan_work_rates().unwrap();
        assert_eq!(u128::from(old.preflight_p), p);
        assert_eq!(u128::from(old.preflight_s), old_s);
        let column = expected_column_rows();
        let terms = [p, s, oracle(&layout), oracle(&mapper), oracle(&raw), oracle(&raw),
            oracle(&column), oracle(&boundary)];
        let expected_work: u128 = terms.into_iter().sum();
        let expected_inline = payload_inline_oracle() + [&layout[..], &mapper[..], &raw[..], &raw[..],
            &column[..], &boundary[..]].into_iter().flatten().map(|r| r.bytes as u128).sum::<u128>();
        let quote = exact_layout_owner_profile().unwrap();
        assert_eq!(quote, (u64::try_from(expected_work).unwrap(), usize::try_from(expected_inline).unwrap()));
        assert_eq!(norm_layout_payload_inline().unwrap(), usize::try_from(payload_inline_oracle()).unwrap());
        assert_ne!(u128::from(quote.0), expected_inline); // W/C swap
        for term in terms { // P/S/column omission or doubling, among other parts
            assert!(term > 0);
            assert_ne!(expected_work - term, u128::from(quote.0));
            assert_ne!(expected_work + term, u128::from(quote.0));
        }
        let mut wrong = boundary.clone();
        wrong[5] = endpoint::<Result<std::convert::Infallible, Error>, Result<usize, Error>>(
            "layout-residual-return", 1, 0);
        assert_ne!(wrong, boundary); // same-size destination still nominally wrong
        let mut wrong_receiver = boundary.clone();
        wrong_receiver[6] = endpoint::<&usize, bool>("source-product-is-none", 1, 0);
        assert_ne!(wrong_receiver, boundary); // equal-size reference, wrong receiver owner
        let mut wrong_filter = expected_payload_inline_cells();
        wrong_filter[3].ty = std::any::type_name::<usize>();
        assert_ne!(wrong_filter, norm_layout_payload_inline_cells()); // same-size, wrong callback argument
    }

    fn compact_source(s: &str) -> String { s.chars().filter(|c| !c.is_whitespace()).collect() }
    fn assert_body(source: &str, start: &str, end: &str, expected: &str) {
        let body = source.rsplit_once(start).unwrap().1.split_once(end).unwrap().0;
        assert_eq!(compact_source(body), compact_source(expected));
    }

    #[test]
    fn disconnected_layout_profile_pins_owned_bodies_and_unchanged_selector_order() {
        let source = include_str!("source_norms.rs");
        assert_body(source, "\n    pub(super) fn exact_layout(", "\n    pub(super) fn new_exact(", r#"
            rows: usize, columns: usize, block_rows: usize) -> Result<ExactBlockLayout, Error> {
                // Adapter shape preflight MUST precede div_ceil, including block_rows=0.
                Self::payload_bytes(rows, columns, block_rows)?;
                let blocks = rows.div_ceil(block_rows);
                Ok(ExactBlockLayout { blocks,
                    block_bytes: pllm_core::exact_buffer::layout_bytes::<Block>(blocks).map_err(exact_buffer_error)?,
                    column_bytes: MatrixScan::exact_column_bytes(columns)?, })
            }
        "#);
        assert_body(source, "\n    pub(super) fn payload_bytes(", "\n    pub(super) fn new(", r#"
            rows: usize, columns: usize, block_rows: usize,) -> Result<usize, Error> {
                let scratch = MatrixScan::payload_bytes(block_rows, columns)?;
                if rows == 0 || rows.div_ceil(block_rows) > MAX_BLOCKS || rows.checked_mul(columns).is_none() {
                    return Err(Error::Bounds);
                }
                let retained = rows.div_ceil(block_rows).checked_mul(std::mem::size_of::<Block>())
                    .and_then(|n| n.checked_add(std::mem::size_of::<BlockNorms>()))
                    .filter(|n| *n <= MAX_METADATA_BYTES).ok_or(Error::Bounds)?;
                retained.checked_add(scratch).and_then(|n| {
                    n.checked_add(std::mem::size_of::<Self>() + std::mem::size_of::<Pending>())
                }).ok_or(Error::Bounds)
            }
        "#);
        // Definition follows this test. Pin full composition to catch same-size
        // Block/u128 substitutions, accidental acquisition, and first-only gates.
        assert_body(source, "\nfn exact_layout_owner_profile()", "\nfn norm_exact_guard_rows()", r#"
            -> Result<(u64, usize), Error> {
                let column = super::norm_bounds::exact_column_quote()?;
                let work = source_work_sum([
                    payload_preflight_work()?, source_payload_preflight_work::<usize>()?,
                    norm_rows_work(norm_exact_layout_rows())?, norm_rows_work([norm_block_layout_mapper_body()])?,
                    norm_rows_work(norm_raw_layout_body_rows::<Block>())?,
                    norm_rows_work(norm_raw_layout_body_rows::<u128>())?,
                    column.0, norm_rows_work(norm_layout_boundary_rows())?,
                ])?;
                let inline = [norm_layout_payload_inline()?, norm_rows_inline(norm_exact_layout_rows())?,
                    norm_rows_inline([norm_block_layout_mapper_body()])?, norm_rows_inline(norm_raw_layout_body_rows::<Block>())?,
                    norm_rows_inline(norm_raw_layout_body_rows::<u128>())?, column.1,
                    norm_rows_inline(norm_layout_boundary_rows())?].into_iter()
                    .try_fold(0usize, |sum, bytes| sum.checked_add(bytes).ok_or(Error::Bounds))?;
                Ok((work, inline))
            }
        "#);
        // Function-item extents and endpoint types cannot distinguish array::<T>
        // from array::<u128>. Pin the generic factory itself for BOTH callers.
        assert_body(source, "\nfn norm_raw_layout_body_rows<T>()", "\n// Missing boundary cells", r#"
            -> [ExactNormRow; 7] {
                use std::alloc::{Layout, LayoutError};
                use pllm_core::exact_buffer::Error as Raw;
                [norm_item1("array-layout", Layout::array::<T>),
                    norm_cells::<Result<Layout, LayoutError>, Result<usize, LayoutError>>("layout-size-map", 1, 0),
                    norm_cells::<Layout, usize>("layout-size-callback", 1, 0),
                    norm_item1("layout-size-borrow", Layout::size),
                    norm_cells::<Result<usize, LayoutError>, Result<usize, Raw>>("layout-overflow-map", 1, 0),
                    norm_cells::<LayoutError, Raw>("layout-overflow-callback", 1, 0),
                    norm_cells::<Result<usize, Raw>, Result<usize, Raw>>("raw-layout-return", 0, 1)]
            }
        "#);
        let raw = include_str!("../../../pllm-core/src/exact_buffer.rs");
        assert_body(raw, "\npub fn layout_bytes<T>(", "\n}\n", r#"
            count: usize) -> Result<usize, Error> {
                Layout::array::<T>(count).map(|layout| layout.size()).map_err(|_| Error::Overflow)
        "#);
        let core = include_str!("../../../pllm-core/src/integer_bounds.rs");
        assert_body(core, "\nfn shape(", "\n}\n", r#"
            rows: usize, columns: usize) -> Result<(), Error> {
                if rows == 0 || rows > MAX_ROWS || columns == 0 || columns > MAX_COLUMNS {
                    return Err(Error::Shape);
                }
                rows.checked_mul(columns).ok_or(Error::Bounds)?;
                Ok(())
        "#);
        assert_body(core, "\n    pub fn payload_bytes(", "\n    /// The caller reserves", r#"
            rows: usize, columns: usize) -> Result<usize, Error> {
                shape(rows, columns)?;
                columns.checked_mul(size_of::<u128>())
                    .and_then(|n| n.checked_add(size_of::<Self>() + size_of::<Pending>())).ok_or(Error::Bounds)
            }
        "#);
        assert_body(core, "\n    pub fn exact_column_bytes(", "\n    /// Constant-state", r#"
            columns: usize) -> Result<usize, Error> {
                crate::exact_buffer::layout_bytes::<u128>(columns).map_err(exact_error)
            }
        "#);
        assert_body(core, "\nfn exact_error(", "\nfn exact_column_push_error(", r#"
            error: crate::exact_buffer::Error) -> Error {
                match error {
                    crate::exact_buffer::Error::Allocation => Error::Allocation,
                    crate::exact_buffer::Error::Overflow | crate::exact_buffer::Error::Incomplete => Error::Bounds,
                }
            }
        "#);
        let adapter = include_str!("norm_bounds.rs");
        assert_body(adapter, "\nfn shape(", "\nfn error(", r#"
            rows: usize, columns: usize) -> Result<(), Error> {
                if rows == 0 || rows > MAX_ROWS || columns == 0 || columns > MAX_COLUMNS {
                    return Err(Error::Shape);
                }
                Ok(())
            }
        "#);
        assert_body(adapter, "\nfn error(", "\n}\n", r#"
            error: integer_bounds::Error) -> Error {
                match error {
                    integer_bounds::Error::Shape => Error::Shape,
                    integer_bounds::Error::Bounds => Error::Bounds,
                    integer_bounds::Error::Allocation => Error::Allocation,
                    integer_bounds::Error::Retired => Error::Binding,
                }
        "#);
        assert_body(adapter, "\n    pub fn payload_bytes(", "\n    pub fn new(", r#"
            rows: usize, columns: usize) -> Result<usize, Error> {
                shape(rows, columns)?;
                integer_bounds::MatrixScan::payload_bytes(rows, columns).map_err(error)
            }
        "#);
        // Source mapper controls are independently source-pinned; no inference
        // that all synthetic variants can reach it through layout_bytes.
        assert_body(source, "\nfn exact_buffer_error(", "\n}\n", r#"
            error: pllm_core::exact_buffer::Error) -> Error {
                match error {
                    pllm_core::exact_buffer::Error::Allocation => Error::Allocation,
                    _ => Error::Bounds,
                }
        "#);
        assert_body(adapter, "\n    pub fn exact_column_bytes(", "\n    pub fn append(", r#"
            columns: usize) -> Result<usize, Error> {
                integer_bounds::MatrixScan::exact_column_bytes(columns).map_err(error)
            }
        "#);
        let publisher = include_str!("source/compact_publisher.rs");
        assert_body(publisher, "    let norm = state.requests.get(key).copied();", "\n}", r#"
            if let Some((rows, columns, block_rows)) = norm {
                // Real owner preflight rejects zero block_rows BEFORE any division.
                source_norms::BlockScan::exact_layout(rows, columns, block_rows)?;
                if rows.checked_mul(columns).ok_or(Error::Bounds)? != elements {
                    return Err(Error::Shape$(.$convert())?);
                }
            }
            Ok(SelectedAppend { elements, columns: if shape.len() == 2 { Some(shape[1]) } else { None },
                rank: shape.len(), key_bytes: key.len(), first: offset == 0, last: end == elements,
                gamma: state.gamma_keys.contains(key), norm })
        "#);
        // No production join in either selector/quote owner. Quote evaluation has
        // no predecessor funding yet; neither this test nor arithmetic grants it.
        let name = concat!("exact_layout_owner_", "profile");
        assert!(!publisher.contains(name));
        assert!(!include_str!("source/compact_publisher_append_quote.rs").contains(name));
    }

    #[test]
    fn layout_only_refusal_ledger_and_middle_presence_projection() {
        use pllm_core::exact_buffer::{layout_bytes, Error as Raw};
        // Shape wins before any quotient, even with source rows=0. Source rows
        // and count refusal follow only after adapter/core payload success.
        for (r, c, b, error) in [(0, 1, 0, Error::Shape), (1, 0, 1, Error::Shape),
            (1, 1, 129, Error::Shape), (1, 16_385, 1, Error::Shape),
            (0, 1, 1, Error::Bounds), (MAX_BLOCKS + 1, 1, 1, Error::Bounds),
            (usize::MAX, 2, 1, Error::Bounds)] {
            assert_eq!(BlockScan::exact_layout(r, c, b), Err(error));
        }
        let layout = BlockScan::exact_layout(7, 2, 2).unwrap();
        assert_eq!(layout.blocks, 4);
        assert_eq!(layout.block_bytes, 4 * std::mem::size_of::<Block>());
        assert_eq!(layout.column_bytes, 2 * std::mem::size_of::<u128>());
        // Raw overflow and mapped receipts are synthetic leaf exercises, NOT
        // reachable after this owner's capped preflight. Same for Allocation:
        // layout_bytes never allocates. Do not force impossible prefixes.
        assert_eq!(layout_bytes::<Block>(usize::MAX), Err(Raw::Overflow));
        assert_eq!(layout_bytes::<u128>(usize::MAX), Err(Raw::Overflow));
        assert_eq!(exact_buffer_error(Raw::Overflow), Error::Bounds);
        assert_eq!(exact_buffer_error(Raw::Incomplete), Error::Bounds);
        assert_eq!(exact_buffer_error(Raw::Allocation), Error::Allocation);
        // Count cap dominates metadata/Block layout extent. Do not synthesize
        // impossible extent/metadata/total prefixes on an ABI where caps already
        // prove they fit. Source product overflow CAN be reachable on 32-bit.
        assert!(MAX_BLOCKS * std::mem::size_of::<Block>() + std::mem::size_of::<BlockNorms>() <= MAX_METADATA_BYTES);
        let capped_rows = MAX_BLOCKS.checked_mul(128).unwrap();
        if capped_rows.checked_mul(16_384).is_none() {
            assert_eq!(BlockScan::exact_layout(capped_rows, 16_384, 128), Err(Error::Bounds));
        } else {
            let largest = BlockScan::exact_layout(capped_rows, 16_384, 128).unwrap();
            assert_eq!(largest.blocks, MAX_BLOCKS);
            let scratch = MatrixScan::payload_bytes(128, 16_384).unwrap();
            let expected = MAX_BLOCKS as u128 * std::mem::size_of::<Block>() as u128
                + std::mem::size_of::<BlockNorms>() as u128 + scratch as u128
                + std::mem::size_of::<BlockScan>() as u128 + std::mem::size_of::<Pending>() as u128;
            assert_eq!(BlockScan::payload_bytes(capped_rows, 16_384, 128).unwrap(), usize::try_from(expected).unwrap());
        }
        // Test-only presence projection; no real selector/driver or new gate.
        // Middle Some pays once despite !first/!last; None owns no inline bank.
        for (first, last) in [(true, false), (false, false), (false, true)] {
            let present = Some((7usize, 2usize, 2usize));
            let absent: Option<(usize, usize, usize)> = None;
            let project = |norm: Option<(usize, usize, usize)>| norm.map(|_| exact_layout_owner_profile().unwrap());
            assert_eq!(project(present), Some(exact_layout_owner_profile().unwrap()));
            assert_eq!(project(absent), None);
            let _ = (first, last); // intentionally NOT a pricing predicate
        }
        // Layout succeeds before the caller's independent product/mismatch.
        assert_ne!(7usize.checked_mul(2).unwrap(), 15);
        assert_eq!(BlockScan::exact_layout(7, 2, 2), Ok(layout));
    }

    #[test]
    fn exact_norm_source_endpoints_and_query_slots_have_nominal_u128_oracles() {
        use pllm_core::{exact_buffer::{Error as Raw, ExactBuffer}, integer_bounds::ColumnBacking};
        let constructor = expected_constructor(); let guards = expected_guards();
        assert_eq!(norm_exact_constructor_rows(), constructor);
        assert_eq!(norm_exact_guard_rows(), guards);
        assert_eq!(u128::from(norm_rows_work(norm_exact_constructor_rows()).unwrap()), oracle(&constructor));
        assert_eq!(u128::from(norm_rows_work(norm_exact_guard_rows()).unwrap()), oracle(&guards));
        assert_eq!(u128::from(super::super::norm_bounds::exact_constructor_work().unwrap()), expected_adapter());
        let column = super::super::norm_bounds::exact_column_quote().unwrap();
        assert_eq!(u128::from(column.0), oracle(&expected_column_rows()));
        assert_eq!(column.1, expected_column_rows().iter().map(|r| r.bytes).sum::<usize>());
        assert_eq!(norm_exact_query_rows(), [
            endpoint::<&BlockScan, Result<Option<PendingBlockBacking>, Error>>("pending-query", 1, 0),
            endpoint::<&MatrixScan, Result<Option<ColumnBacking>, Error>>("adapter-pending-query", 1, 0),
            propagation::<Option<Option<ColumnBacking>>>("transpose-try"),
            endpoint::<(Option<&MatrixScan>, Option<Result<Option<ColumnBacking>, Error>>),
                Result<Option<Option<ColumnBacking>>, Error>>("map-transpose", 0, 2),
            endpoint::<(&Vec<Block>, usize, Option<usize>, Error), Result<usize, Error>>("block-capacity", 0, 8),
            endpoint::<(Option<Option<ColumnBacking>>, PendingBlockBacking, Option<usize>, Error),
                Result<Option<PendingBlockBacking>, Error>>("query-local", 0, 8)]);
        for index in 0..constructor.len() {
            let mut missing = constructor.to_vec(); missing.remove(index);
            let mut duplicate = constructor.to_vec(); duplicate.push(constructor[index].clone());
            assert_ne!(oracle(&missing), oracle(&constructor));
            assert_ne!(oracle(&duplicate), oracle(&constructor));
        }
        for index in 0..guards.len() {
            let mut missing = guards.to_vec(); missing.remove(index);
            let mut duplicate = guards.to_vec(); duplicate.push(guards[index].clone());
            assert_ne!(oracle(&missing), oracle(&guards));
            assert_ne!(oracle(&duplicate), oracle(&guards));
        }
        let mut wrong = constructor.clone();
        wrong[4] = endpoint::<Error, Error>("block-layout-map", 1, 0);
        assert_ne!(wrong, constructor); // nominal mutation, not a layout inequality
        wrong = constructor.clone();
        wrong[11] = endpoint::<ExactBuffer<Block>, Result<Vec<Block>, Raw>>("prefix-transfer", 1, 0);
        assert_ne!(wrong, constructor);
    }

    #[test]
    fn exact_norm_complete_recipe_counts_first_interior_final_partial_and_replacements() {
        // rows, columns, block_rows, offset, values, first, last;
        // completed, replacements, constructors, validation blocks, live owners.
        for (input, expected) in [
            ((7, 2, 2, 0, 1, true, false), (0, 0, 1, 0, 1)),
            ((7, 2, 2, 3, 7, false, false), (2, 2, 2, 0, 3)),
            ((7, 2, 2, 13, 1, false, true), (1, 0, 0, 4, 1)),
            ((7, 2, 2, 0, 14, true, true), (4, 3, 4, 4, 4)),
            ((7, 2, 2, 0, 8, true, false), (2, 2, 3, 0, 3)),
            ((5, 3, 2, 12, 3, false, true), (1, 0, 0, 3, 1)),
        ] {
            let (r, col, b, o, n, first, last) = input;
            let c = exact_norm_counts(r, col, b, o, n, first, last).unwrap();
            assert_eq!((c.completed, c.replacements, c.constructors, c.validation_blocks, c.live_inner), expected);
            let rates = scan_work_rates().unwrap();
            let core = pllm_core::integer_bounds::MatrixScan::exact_work_rates().unwrap();
            let constructor = oracle(&expected_constructor()) + oracle(&expected_column_rows());
            let guard = oracle(&expected_guards());
            let entry = oracle(&[endpoint::<(usize, bool, Error), Result<(), Error>>("entry-zero-guard", 0, 2)]);
            let f = usize::from(first); let t = usize::from(last);
            let (completed, replacements, constructors, validation, live) = expected;
            let retained = r.div_ceil(b);
            let u = |n: u64| u128::from(n);
            // Complete expected partition, independent of produced parts/counts.
            let expected_parts = [
                ("payload-preflight", constructors + f + t, u(rates.preflight_p)),
                ("adapter-preflight", constructors, u(rates.preflight_a)),
                ("source-preflight", f, u(rates.preflight_s)),
                ("source-exact-constructor", f, constructor),
                ("adapter-exact-constructor", constructors, expected_adapter()),
                ("core-exact-constructor", constructors, u(core.construct) + col as u128 * u(core.initialize_column)),
                ("source-append", n, u(rates.local_k_n)),
                ("adapter-append", n, u(rates.adapter_append_v)),
                ("core-append-entry", n, u(rates.core_append.append_entry)),
                ("core-value", n, u(rates.core_append.value)),
                ("core-row", n, u(rates.core_append.completed_row)),
                ("source-block", completed, u(rates.local_k_b)),
                ("adapter-finish", completed, u(rates.adapter_finish_f)),
                ("core-finish", completed, u(rates.core_lifecycle.finish) + col as u128 * u(rates.core_lifecycle.finish_column)),
                ("bounded-entry-guard", n, entry),
                ("bounded-push-guard", completed, guard),
                ("replacement", replacements, u(rates.local_k_r)),
                ("source-finish", t, u(rates.local_k_t)),
                ("validation-fixed", t, u(rates.validation_fixed)),
                ("validation-record", t, u(rates.validation_record)),
                ("validation-block", validation, u(rates.validation_block)),
                ("validation-terminal", t, u(rates.validation_terminal_error)),
                ("source-terminal", 1, u(rates.source_terminal_error)),
                ("core-terminal", 1, u(rates.core_append.terminal_error)),
                ("adapter-terminal-map", 1, u(rates.adapter_terminal_error_mapper)),
                ("core-finish-error", usize::from(completed != 0), u(rates.core_lifecycle.finish_error)),
                ("core-live-retire", live, u(rates.core_append.retire)),
                ("source-shell-retire", 1, u(rates.source_retire_local.source_shell)),
                ("retained-record-retire", 1, t as u128 * u(rates.source_retire_local.record_shell)
                    + retained as u128 * u(rates.source_retire_local.retained_block)),
            ];
            let actual = exact_norm_parts(c, col, retained, rates, core).unwrap();
            for (a, e) in actual.iter().zip(expected_parts) {
                assert_eq!((a.key, a.count, u(a.rate)), e);
            }
            let expected_work: u128 = expected_parts.into_iter().map(|(_, n, rate)| n as u128 * rate).sum();
            let quoted = BlockScan::exact_work_envelope(r, col, b, o, n, first, last).unwrap();
            assert_eq!(u(quoted.0), expected_work);
            let bytes = |rows: &[ExactNormRow]| rows.iter().map(|r| r.bytes as u128).sum::<u128>();
            let expected_inline = core.inline_bytes as u128 + std::mem::size_of::<Pending>() as u128
                + std::mem::size_of::<BlockScan>() as u128 + std::mem::size_of::<Block>() as u128
                + std::mem::size_of::<ExactBlockLayout>() as u128
                + if first { bytes(&expected_constructor()) + bytes(&expected_column_rows()) } else { 0 }
                + if constructors != 0 { bytes(&expected_adapter_rows()) } else { 0 }
                + if completed != 0 { bytes(&expected_guards()) } else { 0 }
                + bytes(&[endpoint::<(usize, bool, Error), Result<(), Error>>("entry-zero-guard", 0, 2)]);
            assert_eq!(quoted.1 as u128, expected_inline);
            // Every selected validation/lifecycle/mapper/guard/terminal row must
            // affect the independently computed total; no omission or duplicate.
            for (index, (_, count, rate)) in expected_parts.into_iter().enumerate() {
                if count == 0 { continue; }
                let mut mutated = actual;
                mutated[index].rate = 0;
                let changed: u128 = mutated.iter().map(|p| p.count as u128 * u(p.rate)).sum();
                assert_eq!(expected_work - changed, count as u128 * rate);
                assert_ne!(expected_work, changed);
                let mut duplicated = actual;
                duplicated[index].count += count;
                assert_ne!(expected_work, duplicated.iter().map(|p| p.count as u128 * u(p.rate)).sum::<u128>());
            }
        }
    }

    #[test]
    fn exact_norm_final_validation_two_vs_4096_and_checked_refusals() {
        let small = BlockScan::exact_work_envelope(2, 1, 1, 1, 1, false, true).unwrap().0;
        let large = BlockScan::exact_work_envelope(4096, 1, 1, 4095, 1, false, true).unwrap().0;
        let rates = scan_work_rates().unwrap();
        assert_eq!(u128::from(large) - u128::from(small), 4094 *
            (u128::from(rates.validation_block) + u128::from(rates.source_retire_local.retained_block)));
        // Final-only singleton: no constructor, but validate_parts still calls P
        // once. Qualified validation rates explicitly exclude that preflight.
        let final_counts = ExactNormCounts { values: 1, completed: 1, replacements: 0,
            constructors: 0, first: 0, last: 1, validation_blocks: 2, live_inner: 1 };
        assert_eq!(exact_norm_counts(2, 1, 1, 1, 1, false, true), Ok(final_counts));
        let core = pllm_core::integer_bounds::MatrixScan::exact_work_rates().unwrap();
        let parts = exact_norm_parts(final_counts, 1, 2, rates, core).unwrap();
        assert_eq!(parts[0], ExactNormPart { key: "payload-preflight", count: 1, rate: rates.preflight_p });
        let sum = |parts: &[ExactNormPart]| -> u128 {
            parts.iter().map(|p| p.count as u128 * u128::from(p.rate)).sum()
        };
        assert_eq!(sum(&parts), u128::from(small));
        let mut missing_p = parts;
        missing_p[0].count = 0;
        assert_eq!(u128::from(small) - sum(&missing_p), u128::from(rates.preflight_p));
        assert_ne!(sum(&missing_p), u128::from(small));
        for (r, col, b, o, n, f, t) in [
            (1, 1, 0, 0, 1, true, true), (0, 1, 1, 0, 1, true, true),
            (1, 0, 1, 0, 1, true, true), (4097, 1, 1, 0, 1, true, false),
            (1, usize::MAX, 1, 0, 1, true, false), (2, 1, 1, usize::MAX, 1, false, false),
            (2, 1, 1, 0, 0, true, false), (2, 1, 1, 0, 1, false, false),
            (2, 1, 1, 1, 1, false, false), (2, 1, 1, 0, 3, true, true),
        ] { assert!(BlockScan::exact_work_envelope(r, col, b, o, n, f, t).is_err()); }
        assert_eq!(exact_work_product(usize::MAX, u64::MAX), Err(Error::Bounds));
    }

    #[test]
    fn exact_norm_each_qualified_lifecycle_validation_mapper_and_retirement_component_is_live() {
        // Independent whole-frame counts: seven two-column rows, two-row blocks.
        let counts = ExactNormCounts { values: 14, completed: 4, replacements: 3,
            constructors: 4, first: 1, last: 1, validation_blocks: 4, live_inner: 4 };
        let rates = scan_work_rates().unwrap();
        let core = pllm_core::integer_bounds::MatrixScan::exact_work_rates().unwrap();
        let total = |r, c| -> u128 { exact_norm_parts(counts, 2, 4, r, c).unwrap()
            .iter().map(|p| p.count as u128 * u128::from(p.rate)).sum() };
        let baseline = total(rates, core);
        macro_rules! mutation {
            ($count:expr, $($field:ident).+) => {{
                let mut changed = rates;
                changed.$($field).+ = 0;
                assert_eq!(baseline - total(changed, core), $count * u128::from(rates.$($field).+));
                assert_ne!(baseline, total(changed, core));
            }};
        }
        mutation!(6, preflight_p); mutation!(4, preflight_a); mutation!(1, preflight_s);
        mutation!(14, local_k_n); mutation!(4, local_k_b); mutation!(3, local_k_r); mutation!(1, local_k_t);
        mutation!(14, adapter_append_v); mutation!(4, adapter_finish_f);
        mutation!(1, adapter_terminal_error_mapper);
        mutation!(14, core_append.append_entry); mutation!(14, core_append.value);
        mutation!(14, core_append.completed_row); mutation!(1, core_append.terminal_error);
        mutation!(4, core_append.retire);
        mutation!(4, core_lifecycle.finish); mutation!(8, core_lifecycle.finish_column);
        mutation!(1, core_lifecycle.finish_error);
        mutation!(1, validation_fixed); mutation!(1, validation_record);
        mutation!(4, validation_block); mutation!(1, validation_terminal_error);
        mutation!(1, source_terminal_error);
        mutation!(1, source_retire_local.source_shell); mutation!(1, source_retire_local.record_shell);
        mutation!(4, source_retire_local.retained_block);
        let mut changed_core = core; changed_core.construct = 0;
        assert_eq!(baseline - total(rates, changed_core), 4 * u128::from(core.construct));
        changed_core = core; changed_core.initialize_column = 0;
        assert_eq!(baseline - total(rates, changed_core), 8 * u128::from(core.initialize_column));
        // Exact constructor/failure rows replace the old reserve/resize domain.
        let mut ordinary_only = rates;
        ordinary_only.core_lifecycle.construct = 0;
        ordinary_only.core_lifecycle.construct_error = 0;
        ordinary_only.source_construct_j = 0;
        ordinary_only.source_construct_reserve_error_k = 0;
        ordinary_only.adapter_construct_u = 0;
        assert_eq!(baseline, total(ordinary_only, core));
    }

    #[test]
    fn exact_block_preflight_before_division_and_fixed_push_refusals() {
        assert!(matches!(BlockScan::new_exact(2, 2, 0), Err(Error::Shape)));
        assert!(matches!(BlockScan::new_exact(0, 2, 1), Err(Error::Bounds)));
        assert_eq!(check_exact_block_push(2, 2, 0), Err(Error::Shape));
        assert_eq!(check_exact_block_push(0, 2, 0), Err(Error::Allocation));
        let mut short = BlockScan::new_exact(2, 2, 2).unwrap();
        short.0.as_mut().unwrap().blocks = Vec::new();
        assert_eq!(short.append_exact(0, &[1, 2, 3, 4]), Err(Error::Allocation));
        assert_eq!(short.pending_backing().unwrap(), None);
        assert_eq!(short.append_exact(0, &[1]), Err(Error::Binding));
    }

    #[test]
    fn pending_actual_capacity_mixed_replacement_and_completed_transfer() {
        let mut mixed = BlockScan::new(6, 2, 2).unwrap();
        mixed.0.as_mut().unwrap().blocks = Vec::with_capacity(9);
        let actual = mixed.0.as_ref().unwrap().blocks.capacity();
        let before = mixed.pending_backing().unwrap().unwrap();
        assert_eq!(before.blocks_capacity, actual);
        assert!(actual >= 9);
        assert_eq!(before.dynamic_bytes, actual * std::mem::size_of::<Block>()
            + mixed.0.as_ref().unwrap().scan.as_ref().unwrap().pending_backing().unwrap().unwrap().bytes);
        mixed.append_exact(0, &[1, 2, 3, 4]).unwrap();
        assert_eq!(mixed.pending_backing().unwrap().unwrap().inner.unwrap().unwrap().capacity, 2);
        mixed.append(4, &[5, 6, 7, 8]).unwrap();
        let ordinary_columns = mixed.pending_backing().unwrap().unwrap().inner.unwrap().unwrap();
        assert_eq!(ordinary_columns.initialized_columns, 2);
        mixed.append_exact(8, &[9, 10, 11, 12]).unwrap();
        let completed = mixed.pending_backing().unwrap().unwrap();
        assert_eq!(completed.blocks_len, 3);
        assert_eq!(completed.blocks_capacity, actual);
        assert_eq!(completed.inner, None);
        let record = mixed.finish().unwrap();
        assert_eq!(record.metadata_bytes().unwrap(), std::mem::size_of::<BlockNorms>()
            + actual * std::mem::size_of::<Block>());
        let mut ordinary = BlockScan::new(6, 2, 2).unwrap();
        ordinary.append(0, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]).unwrap();
        assert_eq!(record, ordinary.finish().unwrap());
    }

    #[test]
    fn pending_distinguishes_absent_inner_retired_and_outer_retired() {
        let mut scan = BlockScan::new_exact(2, 2, 2).unwrap();
        let inner = scan.0.as_mut().unwrap().scan.as_mut().unwrap();
        assert_eq!(inner.append(1, &[1]), Err(Error::Shape));
        let observed = scan.pending_backing().unwrap().unwrap();
        assert_eq!(observed.inner, Some(None));
        assert_eq!(observed.dynamic_bytes, observed.block_bytes);
        assert_eq!(scan.append_exact(0, &[1]), Err(Error::Binding));
        assert_eq!(scan.pending_backing().unwrap(), None);
    }
}

/// One-use finish custody. The caller must retain this owner and its output slot
/// outside the fallible/unwinding operation. Refusal or unwind leaves the scan
/// resident for cleanup only, never for retry. This is not a charge/guard proof;
/// wrapper/state/output-slot quotation and native integration remain open.
pub(super) struct ResidentBlockFinish {
    scan: BlockScan,
    state: FinishState,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FinishState {
    Ready,
    CleanupOnly,
    Complete,
}

// Storage only: these are typed move slots, not additional heap owners. The
// constructor's Self(Some(Pending { ... })) uses Pending/Option/Self/Ok slots;
// append's take and restore use extracted Pending, Option and Result slots;
// consuming finish uses self, take, extracted Pending, BlockNorms and Ok slots.
// Resident finish additionally uses wrapper/argument/output/state/Result slots.
// Count both finish routes conservatively, although the publisher calls the
// consuming finish, NOT ResidentBlockFinish. Never subtract inline fields from
// these complete types: source-level move overlap need not be optimized away.
//
// There is only ONE block Vec backing and ONE column-total backing: construction,
// append extraction/restoration and either finish TRANSFER those allocations.
// Completed blocks coexist with current column totals; next MatrixScan is made
// only after the preceding scan is consumed. Empty Vec replacements add control
// slots, not another MAX_BLOCKS backing. The adapter owns the core scratch quote
// (columns*sizeof(u128) + sizeof(MatrixScan) + sizeof(core Pending)).
const fn storage_hull_fixed_bytes(block_count: usize) -> Option<usize> {
    let mut total = match block_count.checked_mul(std::mem::size_of::<Block>()) {
        Some(bytes) => bytes,
        None => return None,
    };
    macro_rules! slots {
        ($ty:ty, $count:expr) => {
            total = match std::mem::size_of::<$ty>().checked_mul($count) {
                Some(bytes) => match total.checked_add(bytes) {
                    Some(bytes) => bytes,
                    None => return None,
                },
                None => return None,
            };
        };
    }
    slots!(BlockNorms, 3); // retained output; consuming local; resident literal
    slots!(BlockScan, 4); // resident owner; constructor Self; finish/into args
    slots!(Pending, 3); // resident state; constructor literal; extracted local
    slots!(Vec<Block>, 4); // new local; transfer field; take local/empty replacement
    slots!(Option<Pending>, 3); // constructor Some; take result; restored Some
    slots!(Result<Pending, Error>, 2); // append/consuming-finish take.ok_or
    slots!(Result<BlockScan, Error>, 2); // constructor Ok; caller propagation
    slots!(Option<BlockScan>, 2); // caller slot and take/transpose temporary
    slots!(MatrixScan, 2); // constructor/next-block value; extracted finish arg
    slots!(Option<MatrixScan>, 2); // Some construction; take temporary
    slots!(Result<MatrixScan, Error>, 2); // new/finish extraction propagation
    slots!(MatrixCertificate, 1); // append's completed record
    slots!(Result<MatrixCertificate, Error>, 1); // MatrixScan::finish return
    slots!(Block, 1); // append push argument
    slots!(ResidentBlockFinish, 2); // wrapper literal and return/caller slot
    slots!(FinishState, 2); // prior and replacement argument
    slots!(Option<BlockNorms>, 2); // resident out slot and Some temporary
    slots!(Result<BlockNorms, Error>, 2); // consuming Ok and caller propagation
    slots!(Result<(), Error>, 3); // validation return, propagation, finish return
    slots!(Result<usize, Error>, 2); // constructor payload/capacity preflight returns
    slots!(Option<usize>, 2); // constructor checked allowance and append end
    slots!(Option<&mut Pending>, 1); // resident as_mut temporary
    slots!(Result<&mut Pending, Error>, 1); // resident as_mut().ok_or
    slots!(&mut Pending, 1); // resident pending local
    slots!(Option<&mut MatrixScan>, 1); // append as_mut temporary
    slots!(Result<&mut MatrixScan, Error>, 1); // append as_mut().ok_or
    slots!(&mut MatrixScan, 1); // forwarded append receiver
    slots!(&mut BlockScan, 1); // append self argument
    slots!(&mut ResidentBlockFinish, 1); // resident self argument
    slots!(&mut Option<BlockNorms>, 1); // resident out argument
    slots!(&[i64], 2); // append values argument and forwarded slice
    slots!(usize, 24); // constructor/append/finish args, locals and scalar moves
    Some(total)
}

// Evaluated at compile time, including every checked multiply/add above. The
// private parameter permits overflow regressions, never geometry admission.
const STORAGE_HULL_FIXED_BYTES: Option<usize> = storage_hull_fixed_bytes(MAX_BLOCKS);

impl ResidentBlockFinish {
    pub(super) fn finish_into(&mut self, out: &mut Option<BlockNorms>) -> Result<(), Error> {
        let prior = std::mem::replace(&mut self.state, FinishState::CleanupOnly);
        if out.is_some() {
            return Err(Error::Binding);
        }
        if prior != FinishState::Ready {
            return Err(Error::Binding);
        }
        let pending = self.scan.0.as_mut().ok_or(Error::Binding)?;
        if pending.offset != pending.rows * pending.columns || pending.scan.is_some() {
            return Err(Error::Shape);
        }
        validate_parts(
            pending.rows,
            pending.columns,
            pending.block_rows,
            &pending.blocks,
            pending.rows,
            pending.columns,
        )?;
        #[cfg(test)]
        PANIC_FINISH_PRECOMMIT.with(|flag| {
            if flag.replace(false) {
                panic!("test resident block finish precommit unwind");
            }
        });

        let rows = pending.rows;
        let columns = pending.columns;
        let block_rows = pending.block_rows;
        // All preflight is complete. Transfer the original Vec into the known
        // empty slot; no allocation, callback or fallible operation in commit.
        let blocks = std::mem::take(&mut pending.blocks);
        *out = Some(BlockNorms {
            rows,
            columns,
            block_rows,
            blocks,
        });
        self.state = FinishState::Complete;
        Ok(())
    }
}

fn exact_work_product(n: usize, rate: u64) -> Result<u64, Error> {
    let Ok(n) = u64::try_from(n) else { return Err(Error::Bounds); };
    n.checked_mul(rate).ok_or(Error::Bounds)
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
struct ExactNormRow {
    key: &'static str,
    arguments: &'static str,
    output: &'static str,
    bytes: usize,
    calls: u64,
    controls: u64,
}
fn norm_cells<A, R>(key: &'static str, calls: u64, controls: u64) -> ExactNormRow {
    ExactNormRow { key, arguments: std::any::type_name::<A>(), output: std::any::type_name::<R>(),
        bytes: 2 * std::mem::size_of::<A>() + 2 * std::mem::size_of::<R>(), calls, controls }
}
fn norm_item1<A, R, F: FnOnce(A) -> R>(key: &'static str, f: F) -> ExactNormRow {
    let mut r = norm_cells::<A, R>(key, 1, 0);
    r.bytes += 3 * std::mem::size_of_val(&f); r
}
fn norm_item3<A, B, C, R, F: FnOnce(A, B, C) -> R>(key: &'static str, f: F) -> ExactNormRow {
    let mut r = norm_cells::<(A, B, C), R>(key, 1, 0);
    r.bytes += 3 * std::mem::size_of_val(&f); r
}
fn norm_try<T>(key: &'static str) -> ExactNormRow {
    use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
    ExactNormRow { key, arguments: std::any::type_name::<Result<T, Error>>(),
        output: std::any::type_name::<ControlFlow<Result<Infallible, Error>, T>>(),
        bytes: size_of::<Result<T, Error>>() + size_of::<ControlFlow<Result<Infallible, Error>, T>>()
            + size_of::<Result<Infallible, Error>>(), calls: 0, controls: 3 }
}
fn norm_rows_work<const N: usize>(rows: [ExactNormRow; N]) -> Result<u64, Error> {
    rows.into_iter().try_fold(0u64, |sum, r| {
        let e = r.calls.checked_add(r.controls).ok_or(Error::Bounds)?;
        let b = u64::try_from(r.bytes).map_err(|_| Error::Bounds)?;
        let p = b.checked_mul(2).and_then(|b| b.checked_mul(e.checked_add(1)?)).ok_or(Error::Bounds)?;
        sum.checked_add(e).and_then(|s| s.checked_add(p)).ok_or(Error::Bounds)
    })
}
fn norm_rows_inline<const N: usize>(rows: [ExactNormRow; N]) -> Result<usize, Error> {
    rows.into_iter().try_fold(0usize, |sum, row| sum.checked_add(row.bytes).ok_or(Error::Bounds))
}

// P/S below own the unchanged payload preflight bodies, not these exact layout,
// acquisition, named mapping, prefix transfer and caller-propagation endpoints.
fn norm_exact_layout_rows() -> [ExactNormRow; 7] {
    [norm_cells::<(usize, usize), usize>("block-quotient", 0, 1),
        norm_item1("block-layout-raw", pllm_core::exact_buffer::layout_bytes::<Block>),
        norm_item1("block-layout-map", exact_buffer_error), norm_try::<usize>("block-layout-try"),
        norm_item1("column-layout", MatrixScan::exact_column_bytes), norm_try::<usize>("column-layout-try"),
        norm_cells::<(usize, usize, usize, ExactBlockLayout), Result<ExactBlockLayout, Error>>(
            "layout-local-return", 0, 5)]
}
fn norm_block_layout_mapper_body() -> ExactNormRow {
    norm_cells::<(pllm_core::exact_buffer::Error, Error), Error>("block-layout-map-body", 0, 4)
}
fn norm_exact_constructor_rows() -> [ExactNormRow; 17] {
    use pllm_core::exact_buffer::ExactBuffer;
    let [quotient, raw, map, propagation, column, column_try, local_return] = norm_exact_layout_rows();
    // Preserve the original combined row, including its single byte bank and
    // eight controls. The owner profile uses only the single four-control body.
    let mut map_bodies = norm_block_layout_mapper_body();
    map_bodies.key = "block-map-bodies";
    map_bodies.controls += map_bodies.controls;
    [norm_item3("layout-call", BlockScan::exact_layout),
        norm_try::<ExactBlockLayout>("layout-caller-try"),
        quotient, raw, map, propagation, column, column_try,
        norm_item1("blocks-acquire-raw", ExactBuffer::<Block>::new),
        norm_item1("blocks-acquire-map", exact_buffer_error),
        norm_try::<ExactBuffer<Block>>("blocks-acquire-try"),
        norm_item1("prefix-transfer", ExactBuffer::<Block>::into_initialized_vec),
        norm_try::<MatrixScan>("inner-constructor-caller-try"),
        map_bodies, local_return,
        norm_cells::<(ExactBuffer<Block>, Vec<Block>, Error), Result<BlockScan, Error>>(
            "source-constructor-failure", 0, 8),
        norm_cells::<(ExactBlockLayout, Vec<Block>, Pending, Option<Pending>, BlockScan,
            Option<MatrixScan>, usize), Result<BlockScan, Error>>("install-source-owner", 0, 12)]
}

// Source of layout_bytes::<T>, NOT its already priced call endpoint. T=Block
// and T=u128 execute distinct specializations. Anonymous callbacks are ZSTs;
// their argument/result cells and the borrowed Layout::size dispatch are here.
// Layout::array, Layout::size, Result::map/map_err internals remain std primitive
// boundaries, not claims about allocator work or opaque library instructions.
fn norm_raw_layout_body_rows<T>() -> [ExactNormRow; 7] {
    use std::alloc::{Layout, LayoutError};
    use pllm_core::exact_buffer::Error as Raw;
    [norm_item1("array-layout", Layout::array::<T>),
        norm_cells::<Result<Layout, LayoutError>, Result<usize, LayoutError>>("layout-size-map", 1, 0),
        norm_cells::<Layout, usize>("layout-size-callback", 1, 0),
        norm_item1("layout-size-borrow", Layout::size),
        norm_cells::<Result<usize, LayoutError>, Result<usize, Raw>>("layout-overflow-map", 1, 0),
        norm_cells::<LayoutError, Raw>("layout-overflow-callback", 1, 0),
        norm_cells::<Result<usize, Raw>, Result<usize, Raw>>("raw-layout-return", 0, 1)]
}

// Missing boundary cells at their actual source owner. norm_try captures the
// branch/residual, not the enclosing ExactBlockLayout failure receipt. One
// residual union suffices: first error returns; success discards payload's usize.
// The source payload's product check also borrows its Option temporary exactly
// once at most. Own that actual &Option<usize> receiver here, outside unchanged
// P/S pools; this row's bytes cover its receiver/result cells, not is_none's std
// interior. Neither Option<usize> nor &usize substitutes for the borrowed owner.
fn norm_layout_boundary_rows() -> [ExactNormRow; 7] {
    use std::convert::Infallible;
    use pllm_core::{exact_buffer::Error as Raw, integer_bounds::Error as K};
    [norm_item3("source-payload-call", BlockScan::payload_bytes),
        norm_try::<usize>("source-payload-try"),
        norm_cells::<usize, ()>("source-payload-discard", 0, 1),
        norm_cells::<Result<usize, Raw>, Result<usize, Error>>("block-layout-mapped-result", 1, 0),
        norm_cells::<K, Error>("column-adapter-map-body", 0, 5),
        norm_cells::<Result<Infallible, Error>, Result<ExactBlockLayout, Error>>("layout-residual-return", 1, 0),
        norm_item1("source-product-is-none", Option::<usize>::is_none)]
}

// Independent typed inline bank for P + source-payload S, NOT either H work
// rate used as bytes. Each entry is a generous 256-cell maximum per invocation,
// not a repetition of the payload body. Straight-line payloads have no loops:
// core shape product, scratch product/add; adapter shape + mapped tail; source
// <=2 quotients, product, extent/add/filter, scratch/add, and their first-error
// paths. Even counting argument/receiver/item/result/branch/residual moves and
// captured scalar callback cells separately stays below 256 of each type.
// &usize belongs to filter; and_then consumes usize. No backing Block/u128 or
// scan owners are live merely because their sizes enter payload arithmetic.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ExactLayoutInlineCell { key: &'static str, ty: &'static str, bytes: usize, count: usize }
fn norm_layout_payload_inline_cells() -> [ExactLayoutInlineCell; 17] {
    use pllm_core::integer_bounds::Error as K;
    use std::{convert::Infallible, ops::ControlFlow};
    type ZE = Result<Infallible, Error>;
    type ZK = Result<Infallible, K>;
    fn cells<T>(key: &'static str) -> ExactLayoutInlineCell {
        ExactLayoutInlineCell { key, ty: std::any::type_name::<T>(), bytes: std::mem::size_of::<T>(), count: 256 }
    }
    [cells::<usize>("value-cells"), cells::<bool>("predicates"), cells::<()>("unit"),
        cells::<&usize>("filter-argument"), cells::<Error>("source-error"), cells::<K>("core-error"),
        cells::<Option<usize>>("checked-values"), cells::<Result<usize, Error>>("source-value-result"),
        cells::<Result<(), Error>>("source-shape-result"), cells::<Result<usize, K>>("core-value-result"),
        cells::<Result<(), K>>("core-shape-result"), cells::<ZE>("source-residual"), cells::<ZK>("core-residual"),
        cells::<ControlFlow<ZE, usize>>("source-value-branch"), cells::<ControlFlow<ZE, ()>>("source-shape-branch"),
        cells::<ControlFlow<ZK, usize>>("core-value-branch"), cells::<ControlFlow<ZK, ()>>("core-shape-branch")]
}
fn norm_layout_payload_inline() -> Result<usize, Error> {
    norm_layout_payload_inline_cells().into_iter().try_fold(0usize, |sum, cell| {
        sum.checked_add(cell.bytes.checked_mul(cell.count).ok_or(Error::Bounds)?).ok_or(Error::Bounds)
    })
}

/// Disconnected profile of source-owned rows for ONE exact_layout body.
/// No geometry, state, first/last predicate or production consumer. A future
/// caller must omit the whole pair on None and select once on Some, including
/// middle frames. Caller entry, its ? into SelectedAppend, success discard and
/// later product/mismatch/contains are outside this owner. U's own selector,
/// real scanner construction and evaluation of this quote are distinct work.
///
/// Closed source rows: P once, source-payload S<usize> once, seven layout-only
/// endpoints, one Block mapper body, raw Block/u128 layout source dispatches,
/// one core-four/adapter-three column component, missing mapped/return cells,
/// and source product is_none's borrowed Option receiver once at most.
/// First-error ledger: adapter shape/core payload/source payload refusal; Block
/// raw overflow then mapped refusal; column raw/core/adapter mapped refusal; or
/// success {blocks, block_bytes, column_bytes}. None skips this entire owner.
/// Outer mismatch/overflow and contains follow only in the unchanged caller.
/// Open: std callable interiors (scalar checked arithmetic/div_ceil, Option and
/// Result combinators, Try/FromResidual/From plumbing and layout primitives),
/// quote evaluation/funding and enclosing caller/admission/cleanup. This is NOT a
/// whole native-work allowance or a qualified join. No allocator is called.
/// Joining also requires independent overlap attribution with ApplyControl(42,18),
/// rank/key and waiting FnOnce rows, and predecessor funding for quote evaluation
/// (and its predecessor in turn). Nothing here changes stock, caps or barriers.
#[cfg_attr(not(test), allow(dead_code))]
fn exact_layout_owner_profile() -> Result<(u64, usize), Error> {
    let column = super::norm_bounds::exact_column_quote()?;
    let work = source_work_sum([
        payload_preflight_work()?, source_payload_preflight_work::<usize>()?,
        norm_rows_work(norm_exact_layout_rows())?, norm_rows_work([norm_block_layout_mapper_body()])?,
        norm_rows_work(norm_raw_layout_body_rows::<Block>())?,
        norm_rows_work(norm_raw_layout_body_rows::<u128>())?,
        column.0, norm_rows_work(norm_layout_boundary_rows())?,
    ])?;
    let inline = [norm_layout_payload_inline()?, norm_rows_inline(norm_exact_layout_rows())?,
        norm_rows_inline([norm_block_layout_mapper_body()])?, norm_rows_inline(norm_raw_layout_body_rows::<Block>())?,
        norm_rows_inline(norm_raw_layout_body_rows::<u128>())?, column.1,
        norm_rows_inline(norm_layout_boundary_rows())?].into_iter()
        .try_fold(0usize, |sum, bytes| sum.checked_add(bytes).ok_or(Error::Bounds))?;
    Ok((work, inline))
}
fn norm_exact_guard_rows() -> [ExactNormRow; 4] {
    [norm_item3("push-guard-call", check_exact_block_push), norm_try::<()>("push-guard-try"),
        norm_cells::<(usize, usize, usize, bool, Error), Result<(), Error>>("push-guard-body", 0, 6),
        norm_cells::<(usize, usize, bool), usize>("push-zero-quotient", 0, 3)]
}
#[cfg_attr(not(test), allow(dead_code))]
fn norm_exact_query_rows() -> [ExactNormRow; 6] {
    [norm_item1("pending-query", BlockScan::pending_backing),
        norm_item1("adapter-pending-query", MatrixScan::pending_backing),
        norm_try::<Option<Option<pllm_core::integer_bounds::ColumnBacking>>>("transpose-try"),
        norm_cells::<(Option<&MatrixScan>, Option<Result<Option<pllm_core::integer_bounds::ColumnBacking>, Error>>),
            Result<Option<Option<pllm_core::integer_bounds::ColumnBacking>>, Error>>("map-transpose", 0, 2),
        norm_cells::<(&Vec<Block>, usize, Option<usize>, Error), Result<usize, Error>>("block-capacity", 0, 8),
        norm_cells::<(Option<Option<pllm_core::integer_bounds::ColumnBacking>>, PendingBlockBacking,
            Option<usize>, Error), Result<Option<PendingBlockBacking>, Error>>("query-local", 0, 8)]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExactNormCounts {
    values: usize,
    completed: usize,
    replacements: usize,
    constructors: usize,
    first: usize,
    last: usize,
    validation_blocks: usize,
    live_inner: usize,
}
fn exact_norm_counts(rows: usize, columns: usize, block_rows: usize, offset: usize,
    values: usize, first: bool, last: bool) -> Result<ExactNormCounts, Error>
{
    let layout = BlockScan::exact_layout(rows, columns, block_rows)?;
    let total = rows.checked_mul(columns).ok_or(Error::Bounds)?;
    let end = offset.checked_add(values).filter(|end| *end <= total).ok_or(Error::Bounds)?;
    if values == 0 || first != (offset == 0) || last != (end == total) { return Err(Error::Bounds); }
    let width = block_rows.checked_mul(columns).ok_or(Error::Bounds)?;
    let before = offset / width;
    let after = if last { layout.blocks } else { end / width };
    let completed = after.checked_sub(before).ok_or(Error::Bounds)?;
    let replacements = completed.checked_sub(usize::from(last)).ok_or(Error::Bounds)?;
    let constructors = replacements.checked_add(usize::from(first)).ok_or(Error::Bounds)?;
    Ok(ExactNormCounts { values, completed, replacements, constructors,
        first: usize::from(first), last: usize::from(last),
        validation_blocks: if last { layout.blocks } else { 0 },
        live_inner: constructors.checked_add(usize::from(!first)).ok_or(Error::Bounds)? })
}

// Each named component has exactly one owner in this invocation recipe. Source
// local retirement reserves are logical shell/retained-record/deallocation-call
// allowances, NOT opaque allocator/Drop implementation or enclosing attempt
// cleanup. Those remain nonzero unresolved upper imports. Per-frame reserves are
// conservative even for a continuing owner; they grant no lifetime spend/refund.
// No external import may claim these same source-local rows a second time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
struct ExactNormPart { key: &'static str, count: usize, rate: u64 }

fn exact_norm_parts(c: ExactNormCounts, columns: usize, retained_blocks: usize,
    rates: SourceScanWorkRates, core: pllm_core::integer_bounds::ExactScanWorkRates)
    -> Result<[ExactNormPart; 29], Error>
{
    let constructor = source_work_sum([norm_rows_work(norm_exact_constructor_rows())?,
        super::norm_bounds::exact_column_quote()?.0])?;
    let guard = norm_rows_work(norm_exact_guard_rows())?;
    let entry_guard = norm_rows_work([norm_cells::<(usize, bool, Error), Result<(), Error>>(
        "entry-zero-guard", 0, 2)])?;
    let adapter = super::norm_bounds::exact_constructor_work()?;
    let core_constructor = source_work_sum([core.construct, exact_work_product(columns, core.initialize_column)?])?;
    let finish = source_work_sum([rates.core_lifecycle.finish,
        exact_work_product(columns, rates.core_lifecycle.finish_column)?])?;
    // Qualified validation rates exclude P: consuming final validation calls
    // MatrixScan::payload_bytes once, separately from constructor preflights.
    let preflights = c.constructors.checked_add(c.first)
        .and_then(|n| n.checked_add(c.last)).ok_or(Error::Bounds)?;
    macro_rules! part { ($key:literal, $count:expr, $rate:expr) => {
        ExactNormPart { key: $key, count: $count, rate: $rate }
    }; }
    Ok([
        part!("payload-preflight", preflights, rates.preflight_p),
        part!("adapter-preflight", c.constructors, rates.preflight_a),
        part!("source-preflight", c.first, rates.preflight_s),
        part!("source-exact-constructor", c.first, constructor),
        part!("adapter-exact-constructor", c.constructors, adapter),
        part!("core-exact-constructor", c.constructors, core_constructor),
        part!("source-append", c.values, rates.local_k_n),
        part!("adapter-append", c.values, rates.adapter_append_v),
        part!("core-append-entry", c.values, rates.core_append.append_entry),
        part!("core-value", c.values, rates.core_append.value),
        part!("core-row", c.values, rates.core_append.completed_row),
        part!("source-block", c.completed, rates.local_k_b),
        part!("adapter-finish", c.completed, rates.adapter_finish_f),
        part!("core-finish", c.completed, finish),
        part!("bounded-entry-guard", c.values, entry_guard),
        part!("bounded-push-guard", c.completed, guard),
        part!("replacement", c.replacements, rates.local_k_r),
        part!("source-finish", c.last, rates.local_k_t),
        part!("validation-fixed", c.last, rates.validation_fixed),
        part!("validation-record", c.last, rates.validation_record),
        part!("validation-block", c.validation_blocks, rates.validation_block),
        part!("validation-terminal", c.last, rates.validation_terminal_error),
        // Failure-prefix union: one source terminal, one nested core terminal,
        // one constructor error and one finish error, never per-value failures.
        part!("source-terminal", 1, rates.source_terminal_error),
        part!("core-terminal", 1, rates.core_append.terminal_error),
        part!("adapter-terminal-map", 1, rates.adapter_terminal_error_mapper),
        part!("core-finish-error", usize::from(c.completed != 0), rates.core_lifecycle.finish_error),
        part!("core-live-retire", c.live_inner, rates.core_append.retire),
        part!("source-shell-retire", 1, rates.source_retire_local.source_shell),
        part!("retained-record-retire", 1, source_work_sum([
            exact_work_product(c.last, rates.source_retire_local.record_shell)?,
            exact_work_product(retained_blocks, rates.source_retire_local.retained_block)?])?),
    ])
}

// Keep the ordinary preflight and reservation statements in the expansion.
// The bounded selection changes only the owner acquired after reservation.
macro_rules! emit_block_constructor {
    ($scan:ident, $pending:ident) => {
    pub(super) fn payload_bytes(
        rows: usize,
        columns: usize,
        block_rows: usize,
    ) -> Result<usize, Error> {
        let scratch = MatrixScan::payload_bytes(block_rows, columns)?;
        if rows == 0
            || rows.div_ceil(block_rows) > MAX_BLOCKS
            || rows.checked_mul(columns).is_none()
        {
            return Err(Error::Bounds);
        }
        let retained = rows
            .div_ceil(block_rows)
            .checked_mul(std::mem::size_of::<Block>())
            .and_then(|n| n.checked_add(std::mem::size_of::<BlockNorms>()))
            .filter(|n| *n <= MAX_METADATA_BYTES)
            .ok_or(Error::Bounds)?;
        retained
            .checked_add(scratch)
            .and_then(|n| {
                n.checked_add(std::mem::size_of::<Self>() + std::mem::size_of::<Pending>())
            })
            .ok_or(Error::Bounds)
    }

    pub(super) fn new(rows: usize, columns: usize, block_rows: usize) -> Result<Self, Error> {
        Self::payload_bytes(rows, columns, block_rows)?;
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(rows.div_ceil(block_rows))
            .map_err(|_| Error::Allocation)?;
        let allowance = rows
            .div_ceil(block_rows)
            .checked_mul(std::mem::size_of::<Block>())
            .ok_or(Error::Bounds)?;
        check_block_capacity(blocks.capacity(), allowance)?;
        Ok(Self(Some($pending {
            rows,
            columns,
            block_rows,
            offset: 0,
            scan: Some($scan::new(rows.min(block_rows), columns)?),
            blocks,
        })))
    }
    };
}

macro_rules! emit_block_finish {
    () => {
    pub(super) fn finish(mut self) -> Result<BlockNorms, Error> {
        let pending = self.0.take().ok_or(Error::Binding)?;
        if pending.offset != pending.rows * pending.columns || pending.scan.is_some() {
            return Err(Error::Shape);
        }
        let result = BlockNorms {
            rows: pending.rows,
            columns: pending.columns,
            block_rows: pending.block_rows,
            blocks: pending.blocks,
        };
        result.validate(pending.rows, pending.columns)?;
        Ok(result)
    }
    };
}

impl BlockScan {
    /// Whole source-owned exact norm recipe for the scanner's singleton calls.
    /// Final validation visits ALL retained blocks, including prior frames.
    /// Ordinary reserve/resize constructors are never reused for exact acquire.
    /// Imported native allocator/cleanup and attempt custody remain upper holds.
    pub(super) fn exact_work_envelope(rows: usize, columns: usize, block_rows: usize,
        offset: usize, values: usize, first: bool, last: bool) -> Result<(u64, usize), Error>
    {
        let layout = Self::exact_layout(rows, columns, block_rows)?;
        let counts = exact_norm_counts(rows, columns, block_rows, offset, values, first, last)?;
        let rates = scan_work_rates()?;
        let exact = pllm_core::integer_bounds::MatrixScan::exact_work_rates().map_err(|_| Error::Bounds)?;
        use std::mem::size_of;
        let work = exact_norm_parts(counts, columns, layout.blocks, rates, exact)?.into_iter()
            .try_fold(0u64, |sum, p| sum.checked_add(exact_work_product(p.count, p.rate)?).ok_or(Error::Bounds))?;
        let constructor_inline = if first { norm_rows_inline(norm_exact_constructor_rows())?
            .checked_add(super::norm_bounds::exact_column_quote()?.1).ok_or(Error::Bounds)? } else { 0 };
        let adapter_inline = if counts.constructors != 0 {
            super::norm_bounds::exact_constructor_inline_bytes()?
        } else { 0 };
        let guard_inline = if counts.completed != 0 { norm_rows_inline(norm_exact_guard_rows())? } else { 0 };
        let entry_inline = norm_rows_inline([norm_cells::<(usize, bool, Error), Result<(), Error>>(
            "entry-zero-guard", 0, 2)])?;
        let inline = [size_of::<Pending>(), size_of::<Self>(), size_of::<Block>(), size_of::<ExactBlockLayout>(),
            constructor_inline, adapter_inline, guard_inline, entry_inline].into_iter()
            .try_fold(exact.inline_bytes, |sum, bytes| sum.checked_add(bytes).ok_or(Error::Bounds))?;
        Ok((work, inline))
    }
    /// Upper bound for every admissible scan with columns <= max_columns.
    /// Not geometry admission: whole-source rows may exceed the adapter's row
    /// cap, and a vocabulary-wide caller bound is safely clamped to its column
    /// cap. The independent whole-set metadata envelope remains mandatory.
    pub(super) fn storage_hull_bytes(max_columns: usize) -> Result<usize, Error> {
        if max_columns == 0 {
            return Err(Error::Bounds);
        }
        let columns = max_columns.min(pllm_core::integer_bounds::MAX_COLUMNS);
        let fixed = STORAGE_HULL_FIXED_BYTES.ok_or(Error::Bounds)?;
        let scratch = MatrixScan::payload_bytes(1, columns)?;
        scratch.checked_add(fixed).ok_or(Error::Bounds)
    }

    pub(super) fn into_resident_finish(self) -> ResidentBlockFinish {
        ResidentBlockFinish {
            scan: self,
            state: FinishState::Ready,
        }
    }

    emit_block_constructor!(MatrixScan, Pending);

    pub(super) fn exact_layout(rows: usize, columns: usize, block_rows: usize)
        -> Result<ExactBlockLayout, Error>
    {
        // Adapter shape preflight MUST precede div_ceil, including block_rows=0.
        Self::payload_bytes(rows, columns, block_rows)?;
        let blocks = rows.div_ceil(block_rows);
        Ok(ExactBlockLayout {
            blocks,
            block_bytes: pllm_core::exact_buffer::layout_bytes::<Block>(blocks)
                .map_err(exact_buffer_error)?,
            column_bytes: MatrixScan::exact_column_bytes(columns)?,
        })
    }

    pub(super) fn new_exact(rows: usize, columns: usize, block_rows: usize) -> Result<Self, Error> {
        let layout = Self::exact_layout(rows, columns, block_rows)?;
        let blocks = pllm_core::exact_buffer::ExactBuffer::<Block>::new(layout.blocks)
            .map_err(exact_buffer_error)?.into_initialized_vec();
        Ok(Self(Some(Pending {
            rows, columns, block_rows, offset: 0,
            scan: Some(MatrixScan::new_exact(rows.min(block_rows), columns)?), blocks,
        })))
    }

    pub(super) fn pending_backing(&self) -> Result<Option<PendingBlockBacking>, Error> {
        let Some(pending) = &self.0 else { return Ok(None); };
        let block_bytes = pending.blocks.capacity().checked_mul(std::mem::size_of::<Block>())
            .ok_or(Error::Bounds)?;
        let inner = pending.scan.as_ref().map(MatrixScan::pending_backing).transpose()?;
        let column_bytes = match inner.flatten() { Some(columns) => columns.bytes, None => 0 };
        Ok(Some(PendingBlockBacking {
            blocks_len: pending.blocks.len(), blocks_capacity: pending.blocks.capacity(),
            block_bytes, inner,
            dynamic_bytes: block_bytes.checked_add(column_bytes).ok_or(Error::Bounds)?,
        }))
    }

    emit_block_append!(append, new, ordinary);
    emit_block_append!(append_exact, new_exact, exact);

    emit_block_finish!();
}

#[cfg(test)]
struct FramePending {
    rows: usize,
    columns: usize,
    block_rows: usize,
    offset: usize,
    scan: Option<BoundedMatrixScan>,
    blocks: Vec<Block>,
}

#[cfg(test)]
pub(super) struct FrameBlockScan(Option<FramePending>);

/// Disconnected endpoint census: components are additive, not a Rust argument
/// tuple or a claim about physical ABI copies. No priced callback captures it.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FrameEndpointLayout {
    pub(super) key: &'static str,
    pub(super) inputs: Vec<(&'static str, [usize; 2])>,
    pub(super) output: [usize; 2],
}

#[cfg(test)]
impl FrameEndpointLayout {
    fn of<T>() -> [usize; 2] {
        [size_of::<T>(), std::mem::align_of::<T>()]
    }

    fn observe<R>(key: &'static str, inputs: &[(&'static str, [usize; 2])]) {
        FRAME_ENDPOINT_LAYOUTS.with(|slot| {
            if let Some(rows) = slot.borrow_mut().as_mut() {
                rows.push(Self { key, inputs: inputs.to_vec(), output: Self::of::<R>() });
            }
        });
    }
}

/// Checked nominal subtotal over measured layouts and caller-supplied counts.
/// Component extents are additive, not ABI copies or admission work.
#[cfg(test)]
pub(super) fn frame_endpoint_nominal_subtotal<'a>(
    terms: impl IntoIterator<Item = (&'a FrameEndpointLayout, u64)>,
) -> Result<u64, Error> {
    terms.into_iter().try_fold(0u64, |sum, (row, count)| {
        // C(a, r) = 1 + 2 * (a + 2r).
        let args = row.inputs.iter().try_fold(0u64, |width, (_, layout)| {
            source_work_sum([width, source_work_narrow(layout[0] as u128)?])
        })?;
        let rate = source_work_sum([
            1,
            args.checked_mul(2).ok_or(Error::Bounds)?,
            exact_work_product(row.output[0], 4)?,
        ])?;
        source_work_sum([sum, count.checked_mul(rate).ok_or(Error::Bounds)?])
    })
}

#[cfg(test)]
thread_local! {
    static FRAME_ENDPOINT_LAYOUTS: std::cell::RefCell<Option<Vec<FrameEndpointLayout>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn observe_frame_endpoints<T>(f: impl FnOnce() -> T) -> (T, Vec<FrameEndpointLayout>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FRAME_ENDPOINT_LAYOUTS.with(|slot| { slot.borrow_mut().take(); });
        }
    }
    FRAME_ENDPOINT_LAYOUTS.with(|slot| {
        assert!(slot.borrow().is_none(), "nested frame endpoint observation");
        *slot.borrow_mut() = Some(Vec::new());
    });
    let _reset = Reset;
    let result = f();
    let rows = FRAME_ENDPOINT_LAYOUTS.with(|slot| slot.borrow_mut().take().unwrap());
    (result, rows)
}

// Identity measures the actual no-op successor callable used by the wrapper.
#[cfg(test)]
fn measured_frame_successor<E, F, H>(h: H) -> H
where
    F: for<'w> FnOnce(usize, &mut Window<'w>) -> Result<i64, E>,
    H: FnOnce(&[Block]) -> Result<(), Error>,
{
    type Layout = FrameEndpointLayout;
    let inputs = [("receiver", Layout::of::<&mut FrameBlockScan>()),
        ("offset", Layout::of::<usize>()), ("frame_end", Layout::of::<usize>()),
        ("F", Layout::of::<F>())];
    Layout::observe::<Result<(usize, i64), FrameSegmentError<E>>>("importer->wrapper", &inputs);
    let inner = [inputs[0], inputs[1], inputs[2], inputs[3],
        ("before_successor", Layout::of::<H>())];
    Layout::observe::<Result<(usize, i64), FrameSegmentError<E>>>("wrapper->inner", &inner);
    h
}

// HRTB identity constrains the real lexical forwarding closure where constructed.
// The adapter and Core both forward this same G by value, without wrapping it.
// These are planned rows: a refusal may prevent downstream calls from running.
#[cfg(test)]
fn measured_frame_forwarder<E, F, G>(g: G) -> G
where
    F: for<'w> FnOnce(usize, &mut Window<'w>) -> Result<i64, E>,
    G: for<'w> FnOnce(&mut Window<'w>) -> Result<i64, E>,
{
    type Layout = FrameEndpointLayout;
    let adapter = [("receiver", Layout::of::<&mut BoundedMatrixScan>()),
        ("local", Layout::of::<usize>()), ("count", Layout::of::<usize>()),
        ("G", Layout::of::<G>())];
    Layout::observe::<Result<i64, SegmentError<E>>>("inner->norm-adapter", &adapter);
    let core = [("receiver", Layout::of::<&mut pllm_core::integer_bounds::segment_test_support::BoundedMatrixScan>()),
        ("local", Layout::of::<usize>()), ("count", Layout::of::<usize>()),
        ("G", Layout::of::<G>())];
    Layout::observe::<Result<i64, SegmentError<E>>>("norm-adapter->Core", &core);
    Layout::observe::<Result<i64, E>>("Core->G", &[
        ("G", Layout::of::<G>()), ("window", Layout::of::<&mut Window<'_>>())]);
    Layout::observe::<Result<i64, E>>("G->F", &[
        ("F", Layout::of::<F>()), ("count", Layout::of::<usize>()),
        ("window", Layout::of::<&mut Window<'_>>())]);
    g
}

// Observe the actual lexical H at its invocation edge; do not wrap it in a
// closure or add captures. The slice and result are the actual call ports.
#[cfg(test)]
fn call_frame_successor<H>(h: H, blocks: &[Block]) -> Result<(), Error>
where
    H: FnOnce(&[Block]) -> Result<(), Error>,
{
    type Layout = FrameEndpointLayout;
    Layout::observe::<Result<(), Error>>("inner->H", &[
        ("H", Layout::of::<H>()), ("blocks", Layout::of::<&[Block]>()),
    ]);
    h(blocks)
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(super) enum FrameSegmentError<E> {
    Scan(Error),
    Effect(E),
}

#[cfg(test)]
impl<E> From<Error> for FrameSegmentError<E> {
    fn from(error: Error) -> Self {
        Self::Scan(error)
    }
}

#[cfg(test)]
impl FrameBlockScan {
    emit_block_constructor!(BoundedMatrixScan, FramePending);
    emit_block_finish!();

    /// `frame_end` is exclusive, in word ordinals of an already validated frame
    /// matching this scan's admitted geometry. Caller encodes the first word
    /// before entry; the callback pushes it and the rest of this segment. Only
    /// after success may the caller apply the returned final word's effects.
    pub(super) fn with_frame_segment<E, F>(
        &mut self,
        offset: usize,
        frame_end: usize,
        f: F,
    ) -> Result<(usize, i64), FrameSegmentError<E>>
    where
        F: for<'w> FnOnce(usize, &mut Window<'w>) -> Result<i64, E>,
    {
        let before_successor = measured_frame_successor::<E, F, _>(|_| Ok(()));
        self.with_frame_segment_inner(offset, frame_end, f, before_successor)
    }

    fn with_frame_segment_inner<E, F>(
        &mut self,
        offset: usize,
        frame_end: usize,
        f: F,
        before_successor: impl FnOnce(&[Block]) -> Result<(), Error>,
    ) -> Result<(usize, i64), FrameSegmentError<E>>
    where
        F: for<'w> FnOnce(usize, &mut Window<'w>) -> Result<i64, E>,
    {
        let mut pending = self.0.take().ok_or(Error::Binding)?;
        if offset != pending.offset || frame_end <= offset || frame_end > pending.rows * pending.columns {
            return Err(Error::Shape.into());
        }
        let first_row = pending.blocks.len() * pending.block_rows;
        let rows = (pending.rows - first_row).min(pending.block_rows);
        let local = offset - first_row * pending.columns;
        let count = (frame_end - offset).min(rows * pending.columns - local);
        let g = measured_frame_forwarder::<E, F, _>(|window| f(count, window));
        let final_word = pending.scan.as_mut().ok_or(Error::Binding)?
            .with_segment(local, count, g)
            .map_err(|error| match error {
                SegmentError::Scan(error) => FrameSegmentError::Scan(segment_scan_error(error)),
                SegmentError::Effect(error) => FrameSegmentError::Effect(error),
            })?;
        pending.offset += count;
        if local + count == rows * pending.columns {
            // Frame-only equivalent of block_advance!, with an observed H call
            // after recording the completed block and before acquiring the next.
            block_complete!(ordinary, pending);
            let next = first_row + rows;
            if next < pending.rows {
                call_frame_successor(before_successor, &pending.blocks)?;
                pending.scan = Some(BoundedMatrixScan::new(
                    (pending.rows - next).min(pending.block_rows),
                    pending.columns,
                )?);
            }
        }
        self.0 = Some(pending);
        Ok((count, final_word))
    }
}

/// Discover original Q/K projection matrices through declared semantic producers,
/// not checkpoint path strings. Biases use rows-by-one source geometry. Unknown
/// transforms reject rather than assigning a certificate to the wrong tensor.
pub(super) fn requests(
    graph: &DecoderGraph,
) -> Result<BTreeMap<String, (usize, usize, usize)>, Error> {
    let producers = graph
        .operations
        .iter()
        .enumerate()
        .map(|(index, op)| (op.id.as_str(), index))
        .collect();
    requests_with(graph, &mut LegacyQuery {
        operations: &graph.operations,
        producers,
    })
}

trait ProducerQuery {
    fn projection(&mut self, source: &str) -> Result<usize, Error>;
    fn lookup(&self, source: &str) -> Result<usize, Error>;

    // Test-only observation of a first successful insertion, never a veto of
    // the emitter. Production expands to the original insertion/check sequence.
    #[cfg(test)]
    fn inserted(&mut self, _key_bytes: usize, _geometry: (usize, usize, usize)) {}
}

struct LegacyQuery<'a> {
    operations: &'a [ModelOperation],
    producers: BTreeMap<&'a str, usize>,
}

impl ProducerQuery for LegacyQuery<'_> {
    fn projection(&mut self, source: &str) -> Result<usize, Error> {
        let mut index = self.lookup(source)?;
        for _ in 0..self.operations.len() {
            let op = &self.operations[index];
            match op.operator {
                Op::Linear => return Ok(index),
                Op::Reshape | Op::RmsNorm => {
                    index = self.lookup(op.inputs.first().ok_or(Error::Binding)?.as_str())?;
                }
                _ => return Err(Error::Binding),
            }
        }
        Err(Error::Binding)
    }

    fn lookup(&self, source: &str) -> Result<usize, Error> {
        self.producers.get(source).copied().ok_or(Error::Binding)
    }
}

// Single graph-order scan, including shadowed rotary IDs. Keep validation and
// weight/bias visits inline; the caller owns insertion.
macro_rules! request_scan {
    ($graph:ident, $query:ident, $key:ident, $geometry:ident, $emit:block) => {
        for rotary in $graph
            .operations
            .iter()
            .filter(|op| op.operator == Op::RotaryEmbedding)
        {
            if rotary.output_shape.len() != 4 {
                return Err(Error::Shape);
            }
            let width = usize::try_from(rotary.output_shape[3]).map_err(|_| Error::Bounds)?;
            let source = rotary.inputs.first().ok_or(Error::Binding)?.as_str();
            let op = &$graph.operations[$query.projection(source)?];
            let key = op
                .attributes
                .get("weight")
                .and_then(|v| v.as_str())
                .ok_or(Error::Binding)?;
            let input = &$graph.operations[$query.lookup(
                op.inputs.first().ok_or(Error::Binding)?.as_str(),
            )?];
            let rows = usize::try_from(*op.output_shape.last().ok_or(Error::Shape)?)
                .map_err(|_| Error::Bounds)?;
            let columns = usize::try_from(*input.output_shape.last().ok_or(Error::Shape)?)
                .map_err(|_| Error::Bounds)?;
            if rows % width.max(1) != 0 {
                return Err(Error::Shape);
            }
            BlockScan::payload_bytes(rows, columns, width)?;
            for ($key, $geometry) in std::iter::once((key, (rows, columns, width))).chain(
                op.attributes
                    .get("bias")
                    .and_then(|v| v.as_str())
                    .map(|key| (key, (rows, 1, width))),
            ) {
                $emit
            }
        }
    };
}

fn requests_with(
    graph: &DecoderGraph,
    query: &mut impl ProducerQuery,
) -> Result<BTreeMap<String, (usize, usize, usize)>, Error> {
    let mut result = BTreeMap::new();
    request_scan!(graph, query, key, geometry, {
        #[cfg(test)]
        let previous_len = result.len();
        if result
            .insert(key.to_owned(), geometry)
            .is_some_and(|old| old != geometry)
        {
            return Err(Error::Binding);
        }
        #[cfg(test)]
        if result.len() != previous_len {
            // Observe the genuine retained String, not the source attribute's
            // possibly larger capacity. Equal replacements retain this key.
            let retained = result.get_key_value(key).expect("successful request insertion").0;
            query.inserted(retained.capacity(), geometry);
        }
    });
    Ok(result)
}

struct SearchCtl<'a> {
    key: &'a str,
    cursor: usize,
    found: Option<usize>,
}
struct BuildCtl {
    cursor: usize,
    link: Link,
    target: Option<usize>,
}
struct FillCtl {
    target: usize,
    cursor: usize,
}

// Test-only borrowed witness access; preserve the production leaf and callers.
#[cfg(test)]
pub(super) fn reverse_lookup_for_constructor_test(
    operations: &[ModelOperation],
    key: &str,
) -> Option<usize> {
    reverse_lookup(operations, key)
}

fn reverse_lookup(operations: &[ModelOperation], key: &str) -> Option<usize> {
    let mut control = SearchCtl {
        key,
        cursor: operations.len(),
        found: None,
    };
    while control.cursor != 0 {
        control.cursor -= 1;
        let op = &operations[control.cursor];
        let candidate = op.id.as_str();
        if candidate == control.key {
            control.found = Some(control.cursor);
            break;
        }
    }
    control.found
}

// Ordinary flat Copy elements; no custom Drop or self-referential owner.
struct ScratchBuffers {
    links: Vec<Link>,
    memo: Vec<MemoState>,
    path: Vec<usize>,
}

#[cfg(test)]
#[derive(Default)]
struct ReserveFault {
    fail_before: usize,
    attempts: usize,
    retired: Option<[usize; 3]>,
}

impl ScratchBuffers {
    fn new(n: usize, #[cfg(test)] mut hooks: Option<&mut ReserveFault>) -> Result<Self, Error> {
        let mut buffers = Self {
            links: Vec::new(),
            memo: Vec::new(),
            path: Vec::new(),
        };
        // Empty non-ZST Vec + Global + try_reserve_exact on pinned Rust 1.85.1:
        // requested capacity n (none at zero), no amortization/realloc overlap.
        // Capacity checks are sanity checks, not a preallocation peak proof.
        let result = (|| {
            macro_rules! reserve {
                ($field:ident) => {{
                    #[cfg(test)]
                    if let Some(hook) = hooks.as_deref_mut() {
                        hook.attempts += 1;
                        if hook.attempts == hook.fail_before {
                            return Err(Error::Allocation);
                        }
                    }
                    buffers.$field.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
                    if buffers.$field.capacity() != n {
                        return Err(Error::Allocation);
                    }
                }};
            }
            reserve!(links);
            reserve!(memo);
            reserve!(path);
            let mut fill = FillCtl { target: n, cursor: 0 };
            while fill.cursor < fill.target {
                buffers.links.push(Link::Reject);
                fill.cursor += 1;
            }
            let mut fill = FillCtl { target: n, cursor: 0 };
            while fill.cursor < fill.target {
                buffers.memo.push(MemoState::Unseen);
                fill.cursor += 1;
            }
            let mut fill = FillCtl { target: n, cursor: 0 };
            while fill.cursor < fill.target {
                buffers.path.push(0);
                fill.cursor += 1;
            }
            Ok(())
        })();
        if let Err(error) = result {
            // Same branch for injected and real reserve errors. Never inspect a
            // freed pointer: snapshot only capacities, then retire the owner.
            let capacities = [
                buffers.links.capacity(), buffers.memo.capacity(), buffers.path.capacity(),
            ];
            drop(buffers);
            #[cfg(test)]
            if let Some(hook) = hooks {
                hook.retired = Some(capacities);
            }
            #[cfg(not(test))]
            let _ = capacities;
            return Err(error);
        }
        Ok(buffers)
    }

    fn build_links(&mut self, operations: &[ModelOperation]) {
        let mut control = BuildCtl {
            cursor: 0,
            link: Link::Reject,
            target: None,
        };
        while control.cursor < operations.len() {
            let op = &operations[control.cursor];
            control.link = Link::Reject;
            control.target = None;
            match op.operator {
                // No eager Linear weight/input/shape validation. Unreachable
                // malformed nodes and actual cycles remain lazy query results.
                Op::Linear => control.link = Link::Terminal,
                Op::Reshape | Op::RmsNorm => {
                    if let Some(input) = op.inputs.first() {
                        control.target = reverse_lookup(operations, input.as_str());
                        if let Some(target) = control.target {
                            control.link = Link::Next(target);
                        }
                    }
                }
                _ => {}
            }
            self.links[control.cursor] = control.link;
            control.cursor += 1;
        }
    }
}

struct FundedQuery<'a> {
    operations: &'a [ModelOperation],
    resolver: Resolver<'a>,
}

/// Checked one-time replacement tariff ONLY. Legacy census C, recurring V,
/// rotary-emitter/request-map work and request ownership remain separately paid.
/// Typed logical bytes/events have weight one; this is NOT physical stack flow,
/// allocator overhead, CPU fuel, RSS, or an admission/security waiver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FundedReverseQuote {
    pub scratch_bytes: usize,
    pub peak_bytes: usize,
    pub work: u64,
    pub searches: usize,
    pub inspections: usize,
    pub probes: usize,
}

fn reverse_sum<const N: usize>(terms: [usize; N]) -> Result<usize, Error> {
    terms.into_iter().try_fold(0usize, |a, b| {
        a.checked_add(b).ok_or(Error::Bounds)
    })
}
fn reverse_mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::Bounds)
}

// Each NAMED event reads and replaces the full actual control extent: 1+2s.
// Construction and retirement add one full extent each per control instance.
fn reverse_control(extent: usize, events: usize, instances: usize) -> Result<u64, Error> {
    let events = u64::try_from(events).map_err(|_| Error::Bounds)?;
    let instances = u64::try_from(instances).map_err(|_| Error::Bounds)?;
    source_work_sum([
        source_work_h(2, 1, [extent])?.checked_mul(events).ok_or(Error::Bounds)?,
        source_work_h(2, 0, [extent])?.checked_mul(instances).ok_or(Error::Bounds)?,
    ])
}

/// Caller bounds n/L are NOT provenance. Production derives both in its
/// prefunded census over the SAME immutable original operations used by collect.
/// q=n conservatively bounds all rotaries, including shadow IDs. H=n+2q bounds
/// link-building and caller reverse searches; D=nH inspections; P=n+q probes.
/// L bounds operation IDs. Compared keys may be longer: equality either rejects
/// unequal lengths without payload access or reads <=2L bytes per inspection.
///
/// Empty non-ZST exact reservations on pinned Rust 1.85.1, followed by bounded
/// Copy pushes, avoid growth/reallocation overlap. No allocator/RSS is included.
/// Peak includes actual ScratchBuffers (its three headers, NOT headers again),
/// three backings, live FundedQuery, and SUM of modeled controls even across
/// nonoverlapping phases. Resolver is a borrow holder, not a heap-retaining owner.
/// Partial cleanup and <=3 backing releases are prepaid, with no refunds. Test
/// hook storage is harness-owned and explicitly outside this production quote.
pub(super) fn funded_reverse_quote(
    n: usize,
    max_id_bytes: usize,
) -> Result<FundedReverseQuote, Error> {
    use std::{collections::TryReserveError, mem::size_of};
    let q = n;
    let shared = resolver_scratch_quote(n, q).ok_or(Error::Bounds)?;
    let h = reverse_sum([n, reverse_mul(2, q)?])?;
    let d = reverse_mul(n, h)?;
    let p = shared.probe_steps;
    let l = size_of::<Link>();
    let m = size_of::<MemoState>();
    let u = size_of::<usize>();
    let elements = reverse_sum([l, m, u])?;
    let backings = reverse_mul(n, elements)?;
    let scratch_bytes = reverse_sum([size_of::<ScratchBuffers>(), backings])?;

    // RC is a modeled typed control inventory, NOT a claimed physical stack
    // layout. Use actual ResolveError and actual Resolver structural counts.
    type RC = (usize, usize, usize, usize, Link, MemoState, Result<usize, ResolveError>);
    let search = size_of::<SearchCtl<'static>>();
    let build = size_of::<BuildCtl>();
    let fill = size_of::<FillCtl>();
    let rc = size_of::<RC>();
    // Each vector's six lifecycle events use its own actual header plus reserve
    // count/result and enclosing fixed typed constructor result. Never String.
    let reservation_common = reverse_sum([
        u, size_of::<Result<(), TryReserveError>>(), size_of::<Result<ScratchBuffers, Error>>(),
    ])?;
    let reservations = [
        reverse_sum([size_of::<Vec<Link>>(), reservation_common])?,
        reverse_sum([size_of::<Vec<MemoState>>(), reservation_common])?,
        reverse_sum([size_of::<Vec<usize>>(), reservation_common])?,
    ];
    let cleanup = reverse_sum([
        size_of::<[usize; 3]>(), size_of::<Error>(), size_of::<Result<(), Error>>(),
    ])?;
    let peak_bytes = reverse_sum([
        scratch_bytes, size_of::<FundedQuery<'static>>(), search, build, reverse_mul(3, fill)?, rc,
        reverse_sum(reservations)?, cleanup,
    ])?;

    // Scratch accesses A: caller init; constructor reset; memo inspection;
    // first-visit/path/link; unwind. Link replacement writes are separate.
    let scratch_access = reverse_sum([
        backings,
        reverse_mul(n, m)?,
        reverse_mul(reverse_sum([n, q])?, m)?,
        reverse_mul(n, reverse_sum([m, u, l])?)?,
        reverse_mul(n, reverse_sum([u, m])?)?,
        reverse_mul(n, l)?,
    ])?;
    // 224 correction: every bounded push reads/replaces its vector header,
    // despite no growth. Element writes and FillCtl events do NOT cover this.
    let push_headers = reverse_mul(reverse_mul(2, n)?, reverse_sum([
        size_of::<Vec<Link>>(), size_of::<Vec<MemoState>>(), size_of::<Vec<usize>>(),
    ])?)?;
    // self.links[control.cursor] = control.link reads the owning Vec header
    // once per indexed replacement, separately from element writes, pushes
    // and BuildCtl events. The existing header adds no new peak storage.
    let builder_header_reads = reverse_mul(n, size_of::<Vec<Link>>())?;
    let payload = reverse_mul(reverse_mul(2, max_id_bytes)?, d)?;
    let op_inspection = reverse_mul(reverse_sum([n, d])?, size_of::<ModelOperation>())?;
    let borrowed_descriptors = reverse_mul(reverse_mul(2, d)?, size_of::<&str>())?;
    // inputs.first() dereferences a heap String descriptor; inline operation
    // inspection covers only its Vec metadata, NOT this separate referent.
    let first_input_descriptors = reverse_mul(n, size_of::<String>())?;

    let search_events = reverse_sum([
        h,                         // initialize
        reverse_sum([d, h])?,      // loop test
        d, d, d, d, d,            // decrement, op index, key select, equality, branch
        h, h,                     // result assignment, return
    ])?;
    let build_events = reverse_sum([
        1, reverse_sum([n, 1])?,   // init, loop test
        n, n, n, n, n, n, n, n,  // op/default/classify/first/search/map/store/increment
        1,                        // return
    ])?;
    let fill_events = reverse_sum([
        3, reverse_sum([reverse_mul(3, n)?, 3])?, // three init, loop tests
        reverse_mul(3, n)?, reverse_mul(3, n)?, 3, // pushes, increments, returns
    ])?;
    let resolver_events = reverse_sum([
        reverse_mul(2, q)?,        // entry/start check
        reverse_mul(2, q)?,        // cursor/depth init
        reverse_mul(2, p)?,        // bounds/memo dispatch
        reverse_mul(5, n)?,        // visiting/path/depth/link/successor
        reverse_sum([n, q])?,      // unwind tests
        reverse_mul(3, n)?,        // unwind decrement/path/memo
        q, q,                     // terminal result, return
    ])?;
    let mut work = source_work_sum([
        u64::try_from(reverse_sum([
            scratch_access, push_headers, builder_header_reads, payload, op_inspection, borrowed_descriptors,
            first_input_descriptors, backings, // eventual logical backing retirement
        ])?).map_err(|_| Error::Bounds)?,
        reverse_control(search, search_events, h)?,
        reverse_control(build, build_events, 1)?,
        reverse_control(fill, fill_events, 3)?,
        reverse_control(rc, resolver_events, q)?,
        // Whole borrow holder construction and retirement, never heap releases.
        reverse_control(size_of::<FundedQuery<'static>>(), 2, 1)?,
        // Three capacity reads, aggregate drop, error return; construct/retire
        // snapshot/error controls even on partial reservation failure.
        reverse_control(cleanup, reverse_sum([3, 1, 1])?, 1)?,
    ])?;
    for extent in reservations {
        let lifecycle = reverse_sum([1, 1, 1, 1, 1, 1])?; // empty/reserve/result/cap/fill/drop
        work = source_work_sum([work, reverse_control(extent, lifecycle, 1)?])?;
    }
    Ok(FundedReverseQuote {
        scratch_bytes,
        peak_bytes,
        work,
        searches: h,
        inspections: d,
        probes: p,
    })
}

impl ProducerQuery for FundedQuery<'_> {
    fn projection(&mut self, source: &str) -> Result<usize, Error> {
        let start = self.lookup(source)?;
        self.resolver.resolve(start).map_err(|_| Error::Binding)
    }

    fn lookup(&self, source: &str) -> Result<usize, Error> {
        reverse_lookup(self.operations, source).ok_or(Error::Binding)
    }
}

// Lexical sharing preserves the funded setup's original statement order.
macro_rules! funded_requests_body {
    ($graph:ident, $query:pat, $finish:expr) => {{
    let mut buffers = ScratchBuffers::new($graph.operations.len(), #[cfg(test)] None)?;
    buffers.build_links(&$graph.operations);
    // Borrow-only adapter dies before the outer-owned three vectors on every
    // return/unwind. No allocation moves into Resolver or escapes this function.
    let $query = FundedQuery {
        operations: &$graph.operations,
        resolver: Resolver::new(&buffers.links, &mut buffers.memo, &mut buffers.path)
            .map_err(|_| Error::Bounds)?,
    };
    $finish
    }};
}

/// PRIVATE funded operation: caller must reserve/debit the checked quote under
/// the SAME immutable original plan before entry. Scalar quote inputs are not
/// authority. The compact publisher is the production caller; legacy callers
/// retain their BTree/bounded-walk adapter and identical emitter.
pub(super) fn requests_funded(
    graph: &DecoderGraph,
) -> Result<BTreeMap<String, (usize, usize, usize)>, Error> {
    funded_requests_body!(graph, mut query, requests_with(graph, &mut query))
}

// Disconnected precursor only. No caller sponsorship or production selection.
// The scalar add is the existing checked envelope owner, not another tariff.
#[cfg(test)]
struct FusedRequestsQuery<Q> {
    inner: Q,
    envelope: Result<ImportEnvelope, Error>,
    insertions: usize,
}

#[cfg(test)]
impl<Q: ProducerQuery> ProducerQuery for FusedRequestsQuery<Q> {
    fn projection(&mut self, source: &str) -> Result<usize, Error> {
        self.inner.projection(source)
    }

    fn lookup(&self, source: &str) -> Result<usize, Error> {
        self.inner.lookup(source)
    }

    fn inserted(&mut self, key_bytes: usize, (rows, columns, width): (usize, usize, usize)) {
        self.insertions += 1;
        if let Ok(envelope) = &mut self.envelope {
            // Same checked scalar record extent as requests_envelope. Validate
            // bias geometry too; only its weight's payload was checked at emit.
            let added = (|| {
                BlockScan::payload_bytes(rows, columns, width)?;
                let record = rows.div_ceil(width)
                    .checked_mul(std::mem::size_of::<Block>())
                    .and_then(|n| n.checked_add(std::mem::size_of::<BlockNorms>()))
                    .ok_or(Error::Bounds)?;
                envelope.add(key_bytes, rows, columns, width, record)
            })();
            if let Err(error) = added {
                self.envelope = Err(error);
            }
        }
    }
}

#[cfg(test)]
fn requests_funded_fused(
    graph: &DecoderGraph,
) -> Result<(BTreeMap<String, (usize, usize, usize)>, ImportEnvelope), Error> {
    funded_requests_body!(graph, query, {
        let mut fused = FusedRequestsQuery {
            inner: query, envelope: Ok(ImportEnvelope::default()), insertions: 0,
        };
        // A latched envelope refusal must never mask a later original emitter
        // refusal. No successful candidate needs a second traversal of its map.
        let requests = requests_with(graph, &mut fused)?;
        Ok((requests, fused.envelope?))
    })
}

#[cfg(test)]
#[path = "source_norms_fused_requests_tests.rs"]
mod fused_requests_tests;

#[cfg(test)]
#[path = "source_norms_flat_requests_tests.rs"]
mod flat_requests_tests;

#[cfg(test)]
pub(super) fn assert_fused_generated_schedule_parity(graph: &DecoderGraph, real_bias: bool) {
    fused_requests_tests::assert_generated_schedule_parity(graph, real_bias);
}

#[cfg(test)]
#[path = "source_norms_tests.rs"]
mod tests;

#[cfg(test)]
thread_local! {
    static PANIC_FINISH_PRECOMMIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
#[path = "source_norms_resident_finish_tests.rs"]
mod resident_finish_tests;

#[cfg(test)]
#[path = "source_norms_generated_prefix_tests.rs"]
mod generated_prefix_tests;

#[cfg(test)]
#[path = "source_norms_active_span_tests.rs"]
mod active_span_tests;

#[cfg(test)]
#[path = "../source_norms_frame_segment_tests.rs"]
mod frame_segment_tests;

#[cfg(test)]
#[path = "source_norms_wire_tests.rs"]
pub(super) mod wire_tests;
