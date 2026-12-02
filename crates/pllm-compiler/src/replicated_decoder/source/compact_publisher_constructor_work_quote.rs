//! Disconnected, test-only constructor audit child. No runtime wiring.
//!
//! First region is program.rs::first_output_head, called by source_shapes_from_plan.
//! The immutable whole-plan header bounds reached slice elements by operations().
//! Helper-only source-level logical quote starts at its borrowed-slice formal
//! and ends at its constructed Option, not a caller receipt. Slice destructuring
//! and variant matching avoid any iterator/equality implementation assumption.
//! On hit k>=1: formal once, slice guard/item/tail/projection/variant k times,
//! advance k-1 times and Some terminal once. On exhaustion p>=0: slice guard
//! p+1 times, item/tail/projection/variant/advance p times, None terminal once.
//! Distinct terminals belong only to their own path, never both.
//! Qualified aarch64/Rust 1.85.1 sizes (&ModelOperation, &[ModelOperation],
//! ModelOperator, Option<&ModelOperation>) are (8,16,1,8), with alignments
//! (8,8,1,8). Typed logical rows yield hit 53+316k (first hit 369), exhaustion
//! 173+316p, and same-plan reserve 173+316N for N=header.operations().
//! This is source-level logical work only, not dependency internals, native
//! instructions, allocator work or elapsed time. Layout checks do not establish
//! compiler provenance.
//! The joined caller prefix starts at the builder formals and ends at the
//! first borrowed op.attributes or the transported missing-head Err(String).
//! HIT includes inline-const empty map bindings and ordinal-zero slice entry;
//! head existence on the same immutable prefill proves that entry exists, even
//! for a late head. No key/get row (owned by the getter family), loop remainder,
//! mutation or cleanup is included. MISS is unchanged, including error transport.
//! The helper body is included once per path. Reserve the
//! checked maximum of exclusive paths, not a sum of their tails.
//! Caller rates are layout-parametric typed logical rows, not an ABI witness.
//! Rank is scoped to the original publisher's immutable factory plan:
//! the three admitted callbacks produce their heads through
//! lower_dense_decoder -> lower_graph -> push(..., vec![batch, vocab_size], ...).
//! The same plan/header pair comes from original_source and the publisher
//! passes original.plan() directly. These source pins detect changes to the
//! reviewed path; they are not an exhaustive theorem about all builders.
//! Header alone proves neither rank nor origin.
//! The hit pays the index predicate, not a panic hook. The returned-error path
//! pays one opaque transaction at the Vec capacity interface (21 bytes,
//! alignment 1, successful receipt) and 42 literal payload-byte transfers.
//! No allocator implementation, allocation failure/OOM handler, shim ABI,
//! native code, caller map_err(allocation), whole-builder fit or authority follows.
//!
//! The separately quoted leaf below is ONLY the literal Value::get("weight")
//! occurrence at the start of each reached builder-loop iteration. It is not
//! the preceding census's weight/bias occurrences, and credits none of their
//! stock. Reserve all operation occurrences, even when the builder fails early.
//! ModelOperation.attributes is actually serde_json::Value, so this is the
//! existing Value::get tariff, not a guessed Map::get or BTreeMap::get tariff.
//! With N=header.operations(), H=header.entries(), calls <= N, compared entries
//! <= H, logical nodes <= H+N, and compared key-byte pairs <= 6H. Only comparison
//! prefixes are bounded by six; stored attribute keys need not be short.
//!
//! The combined builder weight+bias family below reserves two literal get sites
//! per operation, with six plus four key bytes: calls <= 2N, compared entries
//! <= 2H, logical nodes <= 2(H+N), and compared key-byte pairs <= 10H.
//! Its 8296N+2328H envelope ALREADY includes the earlier builder weight term;
//! never add that term again. The earlier paid census is a separate occurrence,
//! not credit toward either builder getter. This disconnected family covers
//! only the two getters, not and_then/as_str, refusal transport, or any
//! intervening work; it is not a contiguous builder-region quote.
//!
//! Header operations includes both graphs; entries includes nested JSON and
//! arrays. Both overcounts are intentional. A complete header from the SAME
//! immutable original plan is a caller precondition, not authority established
//! by this scalar helper. Getter return selection/and_then/as_str, name contents,
//! tree insertion/search/retirement, all remaining builder work, resolver,
//! emitter, admission/debit, header acquisition/destruction and quote evaluation
//! remain excluded. No caps, funding or production wiring follow.
//!
//! Qualification inherited unchanged from experiment_observation_lookup_quote:
//! serde_json 1.0.151 default+std without preserve_order/arbitrary_precision;
//! Rust 1.85.1 BTree search and that leaf's reviewed ABI. These pins are a
//! conditional source contract, not runtime dependency provenance.

use crate::logical_quote::QuoteError;
use pllm_models::owned_backing::bounded::Header;

type HeadOperation = pllm_models::ModelOperation;
type HeadOperator = pllm_models::ModelOperator;
type HeadOption<'a> = Option<&'a HeadOperation>;

fn head_reviewed_layout() -> bool {
    use std::mem::{align_of as a, size_of as z};
    fn matches<T>(size: usize, align: usize) -> bool {
        (z::<T>(), a::<T>()) == (size, align)
            && (z::<&mut T>(), a::<&mut T>()) == (8, 8)
    }
    matches::<&HeadOperation>(8, 8)
        && matches::<&[HeadOperation]>(16, 8)
        && matches::<HeadOperator>(1, 1)
        && matches::<HeadOption<'_>>(8, 8)
        && matches::<bool>(1, 1)
}

// Logical Event union projected onto one complete path. The repeated rows
// describe multiplicities, not a chronological trace across iterations.
fn head_profile_rows(
    reached: u128,
    hit: bool,
) -> Result<[(crate::logical_quote::Event, u128); 8], QuoteError> {
    use crate::logical_quote::{bind, branch};
    let (guards, advances) = if hit {
        (reached, reached.checked_sub(1).ok_or(QuoteError::Overflow)?)
    } else {
        (reached.checked_add(1).ok_or(QuoteError::Overflow)?, reached)
    };
    let terminal = if hit {
        bind::<HeadOption<'_>>("head.Some.terminal", true)
    } else {
        bind::<HeadOption<'_>>("head.None.terminal", true)
    };
    Ok([
        (bind::<&[HeadOperation]>("head.formal", false), 1),
        (branch::<&[HeadOperation]>("head.slice.guard", false), guards),
        (bind::<&HeadOperation>("head.op", false), reached),
        (bind::<&[HeadOperation]>("head.remaining", false), reached),
        (bind::<HeadOperator>("head.operator.project", true), reached),
        (branch::<HeadOperator>("head.operator.variant", true), reached),
        (bind::<&[HeadOperation]>("head.advance", false), advances),
        (terminal, 1),
    ])
}

fn head_profile_work(reached: u128, hit: bool) -> Result<u64, QuoteError> {
    use crate::logical_quote::event_work;
    if !head_reviewed_layout() {
        return Err(QuoteError::UnsupportedLayout);
    }
    let mut work = 0u128;
    for (event, count) in head_profile_rows(reached, hit)? {
        let row = event_work(event)?.checked_mul(count).ok_or(QuoteError::Overflow)?;
        work = work.checked_add(row).ok_or(QuoteError::Overflow)?;
    }
    u64::try_from(work).map_err(|_| QuoteError::Overflow)
}

/// Disconnected reserve from the SAME immutable original plan's complete header.
/// Both graphs count toward N; exhaustion dominates every hit k<=prefill.len()<=N.
/// No header acquisition, quote evaluation, caller work, routing or debit.
fn quote_first_output_head_only(header: &Header) -> Result<u64, QuoteError> {
    head_profile_work(header.operations() as u128, false)
}

type BuilderPlan = pllm_models::DecoderPlan;
type BuilderWeights = crate::replicated_decoder::WeightMode;
type BuilderResult = Result<(std::collections::BTreeMap<String, Vec<usize>>, usize), String>;
type HeadItem<'a> = &'a HeadOperation;
type HeadMessage = &'static str;
type HeadLookup<'a> = Result<HeadItem<'a>, HeadMessage>;
type HeadResidual = Result<std::convert::Infallible, HeadMessage>;
type HeadFlow<'a> = std::ops::ControlFlow<HeadResidual, HeadItem<'a>>;
const MISSING_HEAD: &str = "missing complete head";

// All dependency rows are logical interfaces/cells. Rust 1.85.1 source:
// https://github.com/rust-lang/rust/tree/4eb161250e340c8f48f66e2b929ef4a5bed7c181/library
// alloc/src/vec/mod.rs: Vec::deref -> as_slice -> from_raw_parts(as_ptr(), len).
fn head_vec_slice_events<T>() -> [crate::logical_quote::Event; 5] {
    use crate::logical_quote::{bind, call};
    [
        call::<(&Vec<T>,), &[T]>("prefix.vec.deref", false),
        call::<(&Vec<T>,), &[T]>("prefix.vec.as_slice", false),
        call::<(&Vec<T>,), *const T>("prefix.vec.as_ptr", false),
        bind::<usize>("prefix.vec.len", false),
        call::<(*const T, usize), &[T]>("prefix.slice.from_raw_parts", false),
    ]
}

fn head_caller_entry_events() -> [crate::logical_quote::Event; 3] {
    use crate::logical_quote::bind;
    [
        bind::<&BuilderPlan>("prefix.plan.formal", false),
        bind::<BuilderWeights>("prefix.weights.formal", true),
        bind::<&Vec<HeadOperation>>("prefix.prefill.operations.borrow", false),
    ]
}

// core/src/{option,result}.rs: eager ok_or matches the Option; Try::branch
// matches that Result and returns ControlFlow, which the caller then matches.
fn head_caller_common_events() -> [crate::logical_quote::Event; 8] {
    use crate::logical_quote::{bind, branch, call};
    [
        // Interface includes receipt; helper formal/terminal are body rows.
        call::<(&[HeadOperation],), HeadOption<'_>>("prefix.first_output_head", true),
        bind::<HeadMessage>("prefix.ok_or.literal", false),
        call::<(HeadOption<'_>, HeadMessage), HeadLookup<'_>>("prefix.ok_or", true),
        branch::<HeadOption<'_>>("prefix.ok_or.option", true),
        bind::<HeadLookup<'_>>("prefix.ok_or.result", true),
        call::<(HeadLookup<'_>,), HeadFlow<'_>>("prefix.try.branch.call", true),
        branch::<HeadLookup<'_>>("prefix.try.result", true),
        branch::<HeadFlow<'_>>("prefix.try.control_flow", true),
    ]
}

fn head_caller_hit_events() -> [crate::logical_quote::Event; 17] {
    use crate::logical_quote::{bind, branch, call, transfer};
    let [deref, as_slice, as_ptr, len, from_raw_parts] = head_vec_slice_events::<u64>();
    [
        bind::<HeadFlow<'_>>("prefix.try.continue", true),
        bind::<HeadItem<'_>>("prefix.try.item", false),
        bind::<&Vec<u64>>("prefix.head.output_shape.borrow", false),
        bind::<usize>("prefix.index.literal", false),
        call::<(&Vec<u64>, usize), &u64>("prefix.vec.index", false),
        deref, as_slice, as_ptr, len, from_raw_parts,
        call::<(&[u64], usize), &u64>("prefix.slice.index", false),
        call::<(usize, &[u64]), &u64>("prefix.usize.slice_index", false),
        // SliceIndex<usize>::index uses intrinsic (*slice)[self], not get().
        // compiler/rustc_mir_build/src/builder/expr/as_place.rs::bounds_check
        // loads Len, compares idx < len and asserts. Only true reaches load.
        bind::<usize>("prefix.index.slice_len", false),
        branch::<(usize, usize)>("prefix.index.assert_lt", false),
        transfer::<u64>("prefix.index.load", 1),
        // u64 -> usize cast and destination binding are distinct logical rows.
        transfer::<usize>("prefix.vocabulary.as_usize", 1),
        bind::<usize>("prefix.vocabulary", false),
    ]
}

fn head_caller_miss_events() -> [crate::logical_quote::Event; 25] {
    use crate::logical_quote::{bind, branch, call, transfer};
    [
        bind::<HeadResidual>("prefix.try.err_residual", true),
        bind::<HeadFlow<'_>>("prefix.try.break", true),
        call::<(HeadResidual,), BuilderResult>("prefix.from_residual", true),
        branch::<HeadResidual>("prefix.from_residual.err", true),
        call::<(HeadMessage,), String>("prefix.string.from_str", false),
        call::<(&str,), String>("prefix.str.to_owned", false),
        call::<(&str,), &[u8]>("prefix.str.as_bytes", false),
        call::<(&[u8],), Vec<u8>>("prefix.bytes.to_owned", false),
        call::<(&[u8],), Vec<u8>>("prefix.bytes.to_vec", false),
        // alloc/src/{string,str,slice}.rs: to_vec_in(Global) -> hack::to_vec
        // -> Copy specialization (not Clone loop). Global is zero-sized.
        call::<(&[u8],), Vec<u8>>("prefix.bytes.to_vec_in", false),
        call::<(&[u8],), Vec<u8>>("prefix.bytes.hack.to_vec", false),
        call::<(&[u8],), Vec<u8>>("prefix.bytes.copy.to_vec", false),
        bind::<usize>("prefix.bytes.len.capacity", false),
        // At Vec::with_capacity_in, charge one opaque logical transaction:
        // (requested bytes=21, alignment=1) and successful Vec<u8> receipt.
        // This is an interface tariff, not the Rust signature or shim ABI.
        call::<(usize, usize), Vec<u8>>("prefix.vec.capacity_transaction", false),
        call::<(&[u8],), *const u8>("prefix.bytes.as_ptr", false),
        call::<(&mut Vec<u8>,), *mut u8>("prefix.vec.as_mut_ptr", false),
        bind::<usize>("prefix.bytes.len.copy", false),
        call::<(*const u8, *mut u8, usize), ()>("prefix.ptr.copy_to_nonoverlapping", false),
        // One read and one write per literal byte, no other payload copy.
        transfer::<u8>("prefix.bytes.copy.payload", 2 * MISSING_HEAD.len() as u128),
        bind::<usize>("prefix.bytes.len.set_len", false),
        call::<(&mut Vec<u8>, usize), ()>("prefix.vec.set_len", false),
        call::<(Vec<u8>,), String>("prefix.string.from_utf8_unchecked", false),
        bind::<BuilderResult>("prefix.from_residual.result", true),
        // Separate builder boundary after FromResidual's own result. Follow
        // HC03.cap.return: one result-sized out-port and one conservative
        // receipt, without charging any caller mapping/inspection.
        transfer::<BuilderResult>("prefix.err.out_port", 1),
        transfer::<BuilderResult>("prefix.err.caller_receipt", 1),
    ]
}

type BuilderShapes = std::collections::BTreeMap<String, Vec<usize>>;
type BuilderKnown<'a> = std::collections::BTreeMap<&'a str, usize>;

// Contiguous HIT suffix after vocabulary. Inline const initializers have no
// runtime constructor body; charge the actual map-sized bindings, not calls.
// Vec::as_slice is explicit here (unlike the helper caller's Vec deref).
fn head_caller_first_operand_events() -> [crate::logical_quote::Event; 12] {
    use crate::logical_quote::{bind, branch, call};
    [
        bind::<BuilderShapes>("prefix.shapes.empty", false),
        bind::<BuilderKnown<'_>>("prefix.known.empty", false),
        bind::<&Vec<HeadOperation>>("prefix.builder.operations.borrow", false),
        call::<(&Vec<HeadOperation>,), &[HeadOperation]>("prefix.builder.as_slice", false),
        call::<(&Vec<HeadOperation>,), *const HeadOperation>("prefix.builder.as_ptr", false),
        bind::<usize>("prefix.builder.len", false),
        call::<(*const HeadOperation, usize), &[HeadOperation]>("prefix.builder.from_raw_parts", false),
        bind::<&[HeadOperation]>("prefix.builder.cursor", false),
        branch::<&[HeadOperation]>("prefix.builder.slice.guard", false),
        bind::<&HeadOperation>("prefix.builder.op", false),
        bind::<&[HeadOperation]>("prefix.builder.tail", false),
        bind::<&serde_json::Value>("prefix.builder.attributes.borrow", false),
    ]
}

fn head_caller_path_work(reached: u128, hit: bool) -> Result<u64, QuoteError> {
    use crate::logical_quote::{checked, fold};
    // Checked union of the shared caller rows, one helper body and one tail.
    let helper = head_profile_work(reached, hit)? as u128;
    let total = checked!(helper.checked_add(fold(&head_caller_entry_events())?));
    let total = checked!(total.checked_add(fold(&head_vec_slice_events::<HeadOperation>())?));
    let total = checked!(total.checked_add(fold(&head_caller_common_events())?));
    let tail = if hit {
        checked!(fold(&head_caller_hit_events())?
            .checked_add(fold(&head_caller_first_operand_events())?))
    } else {
        fold(&head_caller_miss_events())?
    };
    u64::try_from(checked!(total.checked_add(tail))).map_err(|_| QuoteError::Overflow)
}

fn head_caller_reserve(operations: u128) -> Result<u64, QuoteError> {
    let miss = head_caller_path_work(operations, false)?;
    if operations == 0 {
        return Ok(miss);
    }
    let hit = head_caller_path_work(operations, true)?;
    Ok(hit.max(miss))
}

/// Disconnected logical quote; caller must supply the factory-produced immutable
/// publisher plan. No plan traversal, runtime rank check, admission or debit.
fn quote_builder_head_prefix_only(
    original: &crate::original_source::OriginalSourcePlan,
) -> Result<u64, QuoteError> {
    head_caller_reserve(original.header().operations() as u128)
}

/// Reusable model-/method-neutral literal-get profile on immutable plan census.
/// No plan/tree walk, source inspection or cached occurrence credit.
fn quote_literal_profile_only(
    header: &Header,
    sites_per_operation: u128,
    key_bytes_per_operation: u128,
) -> Result<u64, QuoteError> {
    quote_literal_profile_counts_only(
        header.operations(),
        header.entries(),
        sites_per_operation,
        key_bytes_per_operation,
    )
}

fn quote_literal_profile_counts_only(
    operations: usize,
    entries: usize,
    sites_per_operation: u128,
    key_bytes_per_operation: u128,
) -> Result<u64, QuoteError> {
    crate::replicated_decoder::experiment_observation_lookup_quote::quote_literal_gets_only(
        operations as u128,
        entries as u128,
        sites_per_operation,
        key_bytes_per_operation,
    )
}

/// Fresh builder occurrence, distinct from the constructor's earlier census.
fn quote_builder_weight_get_only(header: &Header) -> Result<u64, QuoteError> {
    quote_literal_profile_only(header, 1, 6)
}

/// Combined fresh builder family; includes, rather than adds to, weight-only.
/// Reserve both sites even when refusal prevents reaching the bias getter.
fn quote_builder_weight_bias_gets_only(header: &Header) -> Result<u64, QuoteError> {
    quote_literal_profile_only(header, 2, 10)
}

/// Detached scalar census, NOT Unit1, a tariff, or a complete lookup quote.
/// Paid n bounds operations; r bounds lookup-bearing operation occurrences
/// (at most ONE lookup per ordinal), L bounds candidate ID byte lengths, and A
/// bounds the sum of ID byte lengths. A may conservatively include source names.
/// None of these facts is established by this arithmetic helper.
#[derive(Debug, PartialEq, Eq)]
struct PrefixComparisonCounts {
    candidates: u128,
    byte_pairs: u128,
    byte_reads: u128,
}

fn prefix_comparison_counts(
    n: usize,
    r: usize,
    max_id_bytes: usize,
    id_bytes: usize,
) -> Result<PrefixComparisonCounts, QuoteError> {
    let n = n as u128;
    let h = n.min(r as u128);
    if h == 0 {
        return Ok(PrefixComparisonCounts { candidates: 0, byte_pairs: 0, byte_reads: 0 });
    }
    // D=h(2n-h-1)/2, evaluated without overflowing the doubled n.
    // Sum the largest h strict-prefix lengths: (n-h) through (n-1).
    let (even, other) = if h % 2 == 0 { (h / 2, h - 1) }
        else { ((h - 1) / 2, h) };
    let triangle = even.checked_mul(other).ok_or(QuoteError::Overflow)?;
    let candidates = h.checked_mul(n - h).and_then(|v| v.checked_add(triangle))
        .ok_or(QuoteError::Overflow)?;
    // Every candidate is visited at most min(h,n-1) times across distinct
    // strict prefixes. Length mismatch compares no byte pairs; equal lengths
    // compare at most candidate.len(), even if the queried name is longer.
    // An overflowing branch of min is +infinity, not an avoidable refusal.
    let by_length = candidates.checked_mul(max_id_bytes as u128);
    let by_inventory = h.min(n - 1).checked_mul(id_bytes as u128);
    let byte_pairs = match (by_length, by_inventory) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => return Err(QuoteError::Overflow),
    };
    let byte_reads = byte_pairs.checked_mul(2).ok_or(QuoteError::Overflow)?;
    Ok(PrefixComparisonCounts { candidates, byte_pairs, byte_reads })
}

/// Fresh strict-prefix witness, not a replacement shape builder or resolver.
/// Invalid ordinal is a refused witness; a missing ID is an admitted None.
/// Width belongs to the last EARLIER occurrence, never this/future occurrences.
fn prefix_width_witness(
    operations: &[pllm_models::ModelOperation],
    ordinal: usize,
    key: &str,
) -> Result<Option<(usize, u64)>, &'static str> {
    let prefix = operations.get(..ordinal).ok_or("invalid lookup ordinal")?;
    let found = crate::replicated_decoder::source_norms::reverse_lookup_for_constructor_test(
        prefix, key,
    );
    found.map(|index| {
        prefix[index].output_shape.last().copied()
            .map(|width| (index, width)).ok_or("missing producer width")
    }).transpose()
}

// Separate disk-tail cut: helper entry through its terminal Option, including
// first failure. NOT a constructor-prefix quote. R is the paid weight/bias
// occurrence bound; only source_shapes_from_plan-produced ranks (<=2) qualify.
// No payload()/map_err, caller call/result/ok_or_else/?, String allocation,
// cleanup, quote evaluation, disk backing, SDK custody, admission or debit.
// Typed events count source-visible logical interfaces/cells, not std/native
// implementation instructions, allocator work, or elapsed execution time.
type DiskShape = (String, Vec<usize>);
type DiskOuter<'a> = std::slice::Iter<'a, DiskShape>;
type DiskInner<'a> = std::slice::Iter<'a, usize>;

fn disk_fixed_events() -> [crate::logical_quote::Event; 5] {
    use crate::logical_quote::{bind, call};
    [
        bind::<&[DiskShape]>("disk.formal", false),
        bind::<usize>("disk.words.init", false),
        call::<(&[DiskShape],), DiskOuter<'_>>("disk.outer.iter", false),
        bind::<DiskOuter<'_>>("disk.outer.bind", false),
        // Helper-local terminal Option, on success OR first failure. No caller
        // receipt or conversion is included in this row.
        bind::<Option<usize>>("disk.terminal", true),
    ]
}

fn disk_outer_events() -> [crate::logical_quote::Event; 7] {
    use crate::logical_quote::{bind, branch, call};
    [
        call::<(&mut DiskOuter<'_>,), Option<&DiskShape>>("disk.outer.next", true),
        branch::<Option<&DiskShape>>("disk.outer.guard", true),
        bind::<&Vec<usize>>("disk.shape", false),
        bind::<usize>("disk.product.init", false),
        call::<(&Vec<usize>,), &[usize]>("disk.shape.deref", false),
        call::<(&[usize],), DiskInner<'_>>("disk.inner.iter", false),
        // Reserving setup even for terminal outer None intentionally overcounts
        // item-only work; every reached shape owns deref, iter and bind events.
        bind::<DiskInner<'_>>("disk.inner.bind", false),
    ]
}

fn disk_inner_events() -> [crate::logical_quote::Event; 3] {
    use crate::logical_quote::{bind, branch, call};
    [
        call::<(&mut DiskInner<'_>,), Option<&usize>>("disk.inner.next", true),
        branch::<Option<&usize>>("disk.inner.guard", true),
        bind::<&usize>("disk.dimension", false),
    ]
}

fn disk_arithmetic_events() -> [crate::logical_quote::Event; 5] {
    use crate::logical_quote::{bind, branch, call, transfer};
    [
        transfer::<usize>("disk.operands", 2),
        call::<(usize, usize), Option<usize>>("disk.checked", true),
        branch::<Option<usize>>("disk.checked.match", true),
        bind::<usize>("disk.value", false),
        bind::<usize>("disk.assignment", false),
    ]
}

fn disk_profile_work(outer: u128, inner: u128, product: u128, sum: u128, scale: u128)
    -> Result<u64, QuoteError>
{
    use crate::logical_quote::fold;
    let arithmetic = fold(&disk_arithmetic_events())?;
    let mut work = fold(&disk_fixed_events())?;
    for (rate, count) in [
        (fold(&disk_outer_events())?, outer),
        (fold(&disk_inner_events())?, inner),
        (arithmetic, product), (arithmetic, sum), (arithmetic, scale),
    ] {
        work = work.checked_add(rate.checked_mul(count).ok_or(QuoteError::Overflow)?)
            .ok_or(QuoteError::Overflow)?;
    }
    u64::try_from(work).map_err(|_| QuoteError::Overflow)
}

/// Disconnected upper bound. R may exceed actual unique records. Every prefix,
/// including failing multiply/add/scale, fits the SAME bound; never zero failure.
/// R+1 outer advances; <=3R inner advances (two dimensions + terminal);
/// <=2R products; <=R sums; <=1 final scale. Rank/record facts need source join.
fn quote_disk_demand_only(records: usize) -> Result<u64, QuoteError> {
    let r = records as u128;
    disk_profile_work(r + 1, 3 * r, 2 * r, r, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compact(text: &str) -> String {
        text.split_whitespace().collect()
    }

    #[test]
    fn actual_builder_prefix_and_value_receiver_are_pinned() {
        // Type-checked when Cargo eventually compiles this cfg(test) child.
        // No new owner, header reconstruction or traversal is needed.
        let _: fn(&crate::original_source::OriginalSourcePlan) -> &Header =
            |original| original.header();
        let _: for<'a> fn(&'a pllm_models::ModelOperation) -> Option<&'a serde_json::Value> =
            |operation| operation.attributes.get("weight");
        let _: fn(&Header) -> Result<u64, QuoteError> = quote_builder_weight_get_only;

        let publisher = compact(include_str!("compact_publisher.rs"));
        let reached = publisher.split("macro_rules!compact_build_body{").nth(1).unwrap();
        let reached = reached.split("letrequests=").next().unwrap();
        assert!(reached.contains(
            "program::source_shapes_from_plan($original.plan(),WeightMode::Public).map_err(allocation)?;"
        ));
        let program = include_str!("../program.rs");
        let body = program.split("pub(super) fn source_shapes_from_plan(")
            .nth(1).unwrap();
        let prefix = body.split("let shape = match op.operator").next().unwrap();
        assert_eq!(compact(prefix), compact(r#"
            plan: &pllm_models::DecoderPlan,
            weights: WeightMode,
        ) -> Result<(BTreeMap<String, Vec<usize>>, usize), String> {
            let vocabulary = first_output_head(&plan.prefill.operations)
                .ok_or("missing complete head")?
                .output_shape[1] as usize;
            let mut shapes = const { BTreeMap::new() };
            let mut known = const { BTreeMap::<&str, usize>::new() };
            let mut cursor = plan.prefill.operations.as_slice();
            while let [op, tail @ ..] = cursor {
                if let Some(name) = op.attributes.get("weight").and_then(|v| v.as_str()) {
        "#));
        let models = compact(include_str!("../../../../pllm-models/src/lib.rs"));
        let operation = models.split("pubstructModelOperation{").nth(1).unwrap()
            .split('}').next().unwrap();
        assert!(operation.contains("pubattributes:Value,"));
        assert!(operation.contains("puboutput_shape:Vec<u64>,"));
        // Source pins establish compatibility, not a new runtime admission.
        let tariff = compact(include_str!("../experiment_observation_lookup_quote.rs"));
        assert!(tariff.contains("call::<(&Value,&str),Option<&Value>>(\"Value.get.outer\",true)"));
        assert!(tariff.contains("withoutpreserve_orderor//!arbitrary_precision"));
        assert!(tariff.contains("Rust1.85.1"));
    }

    #[test]
    fn actual_first_head_helper_and_caller_boundary_are_pinned() {
        let program = include_str!("../program.rs");
        // Split at the original doc comment: the private helper must not steal
        // source_shapes_from_plan's documentation or alter its visibility.
        let (before, helper) = program.split_once("fn first_output_head(").unwrap();
        // Pin private visibility, including rejecting pub/pub(crate)/pub(in ...).
        assert!(before.ends_with("\n}\n\n"));
        let helper = helper
            .split_once("/// Compiler-minted, borrowed descriptor validation.").unwrap().0;
        assert_eq!(compact(helper), compact(r#"
            mut operations: &[pllm_models::ModelOperation],
        ) -> Option<&pllm_models::ModelOperation> {
            while let [op, remaining @ ..] = operations {
                if let Op::OutputHead = op.operator {
                    return Some(op);
                }
                operations = remaining;
            }
            None
        }
        "#));
        assert_eq!(program.matches("fn first_output_head(").count(), 1);
        assert!(program.contains("use pllm_models::{DecoderExpansionBudget, DecoderGraph, DecoderWorkload, ModelOperator as Op};"));
        let builder = program.split_once("pub(super) fn source_shapes_from_plan(").unwrap().1
            .split_once("pub(super) struct ValidatedSourceDescriptors").unwrap().0;
        assert_eq!(builder.matches("first_output_head(").count(), 1);
        // Raw source preserves literal spaces, ?, checked index and cast.
        let (prefix, suffix) = builder.split_once("    let mut shapes = const { BTreeMap::new() };").unwrap();
        assert_eq!(prefix, r#"
    plan: &pllm_models::DecoderPlan,
    weights: WeightMode,
) -> Result<(BTreeMap<String, Vec<usize>>, usize), String> {
    let vocabulary = first_output_head(&plan.prefill.operations)
        .ok_or("missing complete head")?
        .output_shape[1] as usize;
"#);
        assert!(suffix.starts_with("\n    let mut known = const { BTreeMap::<&str, usize>::new() };"));
        assert_eq!(MISSING_HEAD, "missing complete head");
        assert_eq!(MISSING_HEAD.len(), 21);
        let publisher = include_str!("compact_publisher.rs");
        assert!(compact(publisher).contains(concat!(
            "#[cfg(test)]#[path=\"compact_publisher_constructor_work_quote.rs\"]",
            "#[allow(dead_code)]//Test-onlyauditleaf,notruntimeworkoradmissionwiring.",
            "modconstructor_work_quote;"
        )));
        for source in [program, publisher] {
            assert!(!source.contains("quote_first_output_head_only"));
            assert!(!source.contains("quote_builder_head_prefix_only"));
        }
    }

    #[test]
    fn builder_head_prefix_rank_is_pinned_to_original_factory_path() {
        let registry: String = include_str!("../../../../pllm-models/src/source_mappings.rs")
            .lines().map(|line| compact(line.split("//").next().unwrap())).collect();
        let table = registry.split_once("constSOURCE_MAPPING_ENTRIES:&[SourceMapping]=&[")
            .unwrap().1.split_once("];").unwrap().0;
        let registered: Vec<_> = table.split("SourceMapping{").skip(1).map(|entry| {
            let name = entry.strip_prefix("model_type:").unwrap().split_once(',').unwrap().0;
            let callback = entry.split_once("lower_admitted:").unwrap().1
                .split_once(",preflight:").unwrap().0;
            (name, callback)
        }).collect();
        assert_eq!(registered, [
            (r#""gpt2""#, "None"),
            (r#""qwen2""#, "Some(|document,workload|{letconfig=QwenConfig::deserialize(document)\
                .map_err(|error|ModelError::InvalidJson(error.to_string()))?;lower_qwen_decoder(&config,workload)})"),
            (r#""qwen3""#, "Some(|document,workload|{letconfig=Qwen3Config::deserialize(document)\
                .map_err(|error|ModelError::InvalidJson(error.to_string()))?;lower_qwen3_decoder(&config,workload)})"),
            (r#""llama""#, "Some(dense_gated_source::lower_admitted_value)"),
            (r#""gemma4""#, "None"),
            (r#""phi3""#, "None"),
            (r#""qwen3_5""#, "None"),
        ]);
        assert_eq!(table.matches("lower_admitted:").count(), registered.len());
        assert!(registry.contains(concat!(
            "#[cfg(not(test))]constSOURCE_MAPPINGS:&[SourceMapping]=SOURCE_MAPPING_ENTRIES;",
            "#[cfg(test)]staticSOURCE_MAPPINGS:&[SourceMapping]=SOURCE_MAPPING_ENTRIES;"
        )));
        assert!(registry.contains("{eligible_mapping_from(document,SOURCE_MAPPINGS)}"));
        assert!(registry.contains(concat!(
            "letlower=mapping.lower_admitted.ok_or(SelectionFailure::NoAdmittedFactory)?;",
            "letpreflight=mapping.preflight.ok_or(SelectionFailure::NoExpansionContract)?.base();",
            "Ok((mapping,lower,preflight))}"
        )));
        assert!(registry.contains("let(mapping,lower,preflight)=eligible_mapping(document).map_err(SelectionFailure::$convert)?;"));
        assert!(registry.contains("Ok((lower,representation,serialized_census))}"));

        let budget = compact(include_str!("../../../../pllm-models/src/source_budget.rs"));
        assert!(budget.contains("super::source_mappings::$select(document,workload,expansion)?;"));
        assert!(budget.contains("Ok(Self{document,workload,lower,metadata,factory_bytes,representation,serialized_census,})"));
        assert!(budget.contains("new,ModelError,admitted_representation_lowerer,"));
        assert!(budget.contains("new_bounded,SourceQuoteRefusal,admitted_representation_lowerer_bounded,"));
        assert!(budget.contains("(self.lower)(self.document,self.workload)}"));
        let work = compact(include_str!("../../../../pllm-models/src/source_work.rs"));
        assert!(work.contains("letoriginal=ConfigLowererQuote::$new(document,workload,expansion,lowerer_limits)"));
        assert!(work.contains("Ok((original,SourceWorkQuote{"));
        assert!(work.contains("define_quote!(quote,SourceWorkError,bootstrap,new,"));
        assert!(work.contains("define_quote!(quote_bounded,BoundedSourceWorkError,bootstrap_bounded,new_bounded,"));
        assert!(work.contains("let(model,work)=$quote(document,workload,expansion,lowerer_limits,input_limits,frames)?;"));
        assert!(work.contains("Ok((model,work,request))"));

        let models = compact(include_str!("../../../../pllm-models/src/lib.rs"));
        let qwen = models.split_once("pubfnlower_qwen_decoder(").unwrap().1
            .split_once("fnlower_qwen3_decoder(").unwrap();
        let qwen3 = qwen.1.split_once("fnlower_dense_decoder(").unwrap();
        for callback in [qwen.0, qwen3.0] {
            assert!(callback.contains("lower_dense_decoder(&DenseDecoderConfig{"));
            assert!(callback.ends_with("config_digest:digest,},workload,)}"));
        }
        let llama = compact(include_str!("../../../../pllm-models/src/dense_gated_source.rs"));
        let llama = llama.split_once("pub(super)fnlower_admitted_value(").unwrap().1;
        let (callback, config) = llama.split_once("fnlower_config(").unwrap();
        assert!(callback.ends_with("lower_config(&source,workload)}"));
        let config = config.split_once("#[cfg(test)]").unwrap().0;
        assert!(config.contains("lower_dense_decoder(&DenseDecoderConfig{"));
        assert!(config.ends_with("config_digest:digest,},workload,)}"));

        let (dense, graph) = qwen3.1.split_once("fnlower_graph(").unwrap();
        assert!(dense.contains("letplan=DecoderPlan{"));
        assert!(dense.contains("prefill:lower_graph(config,DecoderMode::Prefill,workload.batch,workload.max_input_tokens,workload.max_input_tokens,state_capacity,),"));
        assert!(dense.ends_with("token_feedback:true,};plan.validate()?;Ok(plan)}"));
        let graph = graph.split_once("fndense_rope_attributes(").unwrap().0;
        assert_eq!(graph.matches("ModelOperator::OutputHead").count(), 1);
        assert!(graph.contains(r#"push(&mutoperations,"output_head",ModelOperator::OutputHead,&["last_hidden"],vec![batch,config.vocab_size],json!("#));
        assert_eq!(graph.matches("operations.").count(), 0); // no direct mutation
        let writers = ["push", "linear", "full_kv_cache_update", "full_kv_cache_view"];
        assert_eq!(graph.matches("&mutoperations").count(), writers.iter()
            .map(|writer| graph.matches(&*format!("{writer}(&mutoperations,")).count())
            .sum::<usize>());
        let cache = models.split_once("pub(crate)fnfull_kv_cache_update(").unwrap().1
            .split_once("fnlinear(").unwrap().0;
        assert_eq!(cache.matches("ModelOperator::").count(), 3);
        assert_eq!(cache.matches("push(operations,id,ModelOperator::KvCacheAppend,").count(), 2);
        assert_eq!(cache.matches("push(operations,id,ModelOperator::CacheSuffix,").count(), 1);
        assert_eq!(cache.matches("operations.last_mut()").count(), 2);
        assert_eq!(cache.matches(".state_kind=Some(kind);").count(), 2);
        assert!(graph.ends_with(r#"DecoderGraph{mode,batch,query_sequence,maximum_key_sequence,operations,state_inputs,state_outputs,output:"token_feedback".into(),}}"#));
        let linear = models.split_once("fnlinear(operations:&mutVec<ModelOperation>,").unwrap().1
            .split_once("fnpush(").unwrap().0;
        assert_eq!(linear.matches("ModelOperator::").count(), 1);
        assert!(linear.contains("push(operations,id,ModelOperator::Linear,&[input],shape,"));
        let push = models.split_once("fnpush(operations:&mutVec<ModelOperation>,").unwrap().1;
        assert!(push.starts_with("id:&str,operator:ModelOperator,inputs:&[&str],output_shape:Vec<u64>,attributes:Value,){operations.push(ModelOperation{id:id.into(),operator,"));
        assert!(push.contains("output_shape,attributes,});}"));
        assert!(models.contains("pubstructDecoderGraph{"));
        assert!(models.contains("puboperations:Vec<ModelOperation>,"));
        let plan = models.split_once("implDecoderPlan{").unwrap().1;
        assert!(plan.contains("pubfnvalidate(&self)->Result<(),ModelError>{"));

        let original = compact(include_str!("../../original_source.rs"));
        let build = original.split_once("macro_rules!define_build_plan{").unwrap().1
            .split_once("define_build_plan!(build_plan,bootstrap,quote_request,quote);").unwrap().0;
        let (factory, measured) = build.split_once("letplan=model.construct().map_err(|_|Error::Factory)?;letheader={").unwrap();
        assert!(factory.contains("source_work::$quote_request("));
        assert!(factory.contains("source_work::$quote("));
        assert!(measured.contains("letmeasured=cursor.plan(&plan).map_err(|_|Error::Census)?;"));
        assert!(measured.ends_with("Ok((plan,header))}};}"));
        assert!(original.contains("define_build_plan!(build_plan_bounded,bootstrap_bounded,quote_request_bounded,quote_bounded);"));
        assert!(original.contains("let(plan,header)=$build(source.payload(),workload,limits,prepared,&attempt$(,$grant)?)?;Ok(Configured{plan,header,"));
        assert!(original.contains("build_plan(source.payload(),workload,limits,prepared,&attempt).map(|(plan,header)|Configured{#[cfg(test)]retirement_probe:StageSDropProbe,plan,header,"));
        assert!(original.contains("pubfnplan(&self)->&DecoderPlan{&self.inner.payload().plan}"));
        assert!(original.contains("pubfnheader(&self)->&census::Header{&self.inner.payload().header}"));
        let publisher = compact(include_str!("compact_publisher.rs"));
        let body = publisher.split_once("macro_rules!compact_build_body{").unwrap().1
            .split_once("letrequests=").unwrap().0;
        assert!(body.ends_with("let(shapes,vocabulary)=program::source_shapes_from_plan($original.plan(),WeightMode::Public).map_err(allocation)?;"));
        let _: fn(&crate::original_source::OriginalSourcePlan) -> Result<u64, QuoteError> =
            quote_builder_head_prefix_only;
    }

    #[test]
    fn builder_head_prefix_independent_rates_paths_and_checked_boundaries() {
        use crate::logical_quote::{Event, event_work};
        use std::mem::size_of as z;
        if !head_reviewed_layout() {
            assert_eq!(head_caller_reserve(0), Err(QuoteError::UnsupportedLayout));
            assert_eq!(head_caller_reserve(4), Err(QuoteError::UnsupportedLayout));
            return;
        }
        // Independent typed arithmetic, no dependence on event constructors,
        // event list lengths, head_profile_work, or prescribed ABI provenance.
        fn cell<T>(tag: bool) -> u128 {
            (1 + usize::from(tag) + 2 * z::<&mut T>()) as u128
        }
        fn b<T>(tag: bool) -> u128 {
            1 + 2 * z::<T>() as u128 + 2 * cell::<T>(tag)
        }
        fn h<T>(tag: bool) -> u128 {
            1 + (z::<T>() + 2 * z::<bool>()) as u128 + cell::<T>(tag) + cell::<bool>(false)
        }
        fn c<A, T>(tag: bool) -> u128 {
            2 + 2 * (z::<A>() + z::<T>()) as u128 + 2 * cell::<A>(false) + 2 * cell::<T>(tag)
        }
        fn deref<T>() -> u128 {
            2 * c::<(&Vec<T>,), &[T]>(false) + c::<(&Vec<T>,), *const T>(false)
                + b::<usize>(false) + c::<(*const T, usize), &[T]>(false)
        }
        let common = b::<&BuilderPlan>(false) + b::<BuilderWeights>(true)
            + b::<&Vec<HeadOperation>>(false) + deref::<HeadOperation>()
            + c::<(&[HeadOperation],), HeadOption<'_>>(true) + b::<&str>(false)
            + c::<(HeadOption<'_>, &str), HeadLookup<'_>>(true)
            + h::<HeadOption<'_>>(true) + b::<HeadLookup<'_>>(true)
            + c::<(HeadLookup<'_>,), HeadFlow<'_>>(true)
            + h::<HeadLookup<'_>>(true) + h::<HeadFlow<'_>>(true);
        let first_operand = b::<BuilderShapes>(false) + b::<BuilderKnown<'_>>(false)
            + b::<&Vec<HeadOperation>>(false)
            + c::<(&Vec<HeadOperation>,), &[HeadOperation]>(false)
            + c::<(&Vec<HeadOperation>,), *const HeadOperation>(false)
            + b::<usize>(false)
            + c::<(*const HeadOperation, usize), &[HeadOperation]>(false)
            + 2 * b::<&[HeadOperation]>(false) + h::<&[HeadOperation]>(false)
            + b::<&HeadOperation>(false) + b::<&serde_json::Value>(false);
        let hit = b::<HeadFlow<'_>>(true) + b::<&HeadOperation>(false) + b::<&Vec<u64>>(false)
            + 3 * b::<usize>(false) + c::<(&Vec<u64>, usize), &u64>(false) + deref::<u64>()
            + c::<(&[u64], usize), &u64>(false) + c::<(usize, &[u64]), &u64>(false)
            + h::<(usize, usize)>(false) + (z::<u64>() + z::<usize>()) as u128
            + first_operand;
        let miss = b::<HeadResidual>(true) + b::<HeadFlow<'_>>(true)
            + c::<(HeadResidual,), BuilderResult>(true) + h::<HeadResidual>(true)
            + 2 * c::<(&str,), String>(false) + c::<(&str,), &[u8]>(false)
            + 5 * c::<(&[u8],), Vec<u8>>(false) + 3 * b::<usize>(false)
            + c::<(usize, usize), Vec<u8>>(false) + c::<(&[u8],), *const u8>(false)
            + c::<(&mut Vec<u8>,), *mut u8>(false) + c::<(*const u8, *mut u8, usize), ()>(false)
            + 42 + c::<(&mut Vec<u8>, usize), ()>(false) + c::<(Vec<u8>,), String>(false)
            + b::<BuilderResult>(true) + 2 * z::<BuilderResult>() as u128;
        fn check(events: &[Event], id: &str, rate: u128) {
            let mut rows = events.iter().filter(|event| event.id == id);
            assert_eq!(event_work(*rows.next().unwrap()), Ok(rate), "{id}");
            assert!(rows.next().is_none(), "{id}");
        }
        let shared = head_caller_common_events();
        check(&shared, "prefix.first_output_head", c::<(&[HeadOperation],), HeadOption<'_>>(true));
        check(&shared, "prefix.ok_or.literal", b::<&str>(false));
        check(&shared, "prefix.try.control_flow", h::<HeadFlow<'_>>(true));
        let success = head_caller_hit_events();
        check(&success, "prefix.index.assert_lt", h::<(usize, usize)>(false));
        check(&success, "prefix.vocabulary.as_usize", z::<usize>() as u128);
        assert_eq!(success.last().unwrap().id, "prefix.vocabulary");
        let operand = head_caller_first_operand_events();
        assert_eq!(crate::logical_quote::fold(&operand), Ok(first_operand));
        check(&operand, "prefix.shapes.empty", b::<BuilderShapes>(false));
        check(&operand, "prefix.known.empty", b::<BuilderKnown<'_>>(false));
        check(&operand, "prefix.builder.slice.guard", h::<&[HeadOperation]>(false));
        check(&operand, "prefix.builder.attributes.borrow", b::<&serde_json::Value>(false));
        assert_eq!(operand.last().unwrap().id, "prefix.builder.attributes.borrow");
        assert!(!operand.iter().any(|event| event.id.contains("get") || event.id.contains("key")));
        let failure = head_caller_miss_events();
        check(&failure, "prefix.vec.capacity_transaction", c::<(usize, usize), Vec<u8>>(false));
        check(&failure, "prefix.bytes.copy.payload", 42);
        check(&failure, "prefix.from_residual.result", b::<BuilderResult>(true));
        check(&failure, "prefix.err.out_port", z::<BuilderResult>() as u128);
        check(&failure, "prefix.err.caller_receipt", z::<BuilderResult>() as u128);
        assert_eq!(failure[23..].iter().map(|event| event.id).collect::<Vec<_>>(),
            ["prefix.err.out_port", "prefix.err.caller_receipt"]);
        assert!(!failure.iter().any(|event| event.id.starts_with("prefix.index.")));
        assert!(!success.iter().any(|event| event.id == "prefix.vec.capacity_transaction"));

        let hit_base = common + hit + 53;
        let miss_base = common + miss + 173;
        assert_ne!(hit_base, miss_base);
        assert_eq!(head_caller_path_work(0, true), Err(QuoteError::Overflow));
        assert_eq!(head_caller_reserve(0), Ok(miss_base as u64));
        for (is_hit, base) in [(true, hit_base), (false, miss_base)] {
            let last = (u64::MAX as u128 - base) / 316;
            for reached in [1, 4, 678, last] {
                assert_eq!(head_caller_path_work(reached, is_hit), Ok((base + 316 * reached) as u64));
            }
            assert_eq!(head_caller_path_work(last + 1, is_hit), Err(QuoteError::Overflow));
            assert_eq!(head_caller_path_work(u128::MAX, is_hit), Err(QuoteError::Overflow));
        }
        let max_base = hit_base.max(miss_base);
        let last = (u64::MAX as u128 - max_base) / 316;
        for n in [1, 4, 678, last] {
            assert_eq!(head_caller_reserve(n), Ok((max_base + 316 * n) as u64));
        }
        assert_eq!(head_caller_reserve(last + 1), Err(QuoteError::Overflow));
        assert_eq!(head_caller_reserve(u128::MAX), Err(QuoteError::Overflow));
    }

    #[test]
    fn first_head_exact_layout_events_and_path_multiplicities() {
        use crate::logical_quote::{Cell, EMPTY, Event, event_work};

        // Independent qualified cells, including the logical retirement loans.
        let cell = |size, align, tag| Cell { layout: [size, align], loan: [8, 8], tag };
        let item = cell(8, 8, false);
        let slice = cell(16, 8, false);
        let operator = cell(1, 1, true);
        let option = cell(8, 8, true);
        let predicate = cell(1, 1, false);
        let row = |id, kind, port_bytes, input, output| Event {
            id, kind, kvp: [0, 1, port_bytes], cells: [input, output, EMPTY, EMPTY], count: 2,
        };

        if cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
            assert!(head_reviewed_layout());
        }
        if !head_reviewed_layout() {
            assert_eq!(head_profile_work(1, true), Err(QuoteError::UnsupportedLayout));
            assert_eq!(head_profile_work(0, false), Err(QuoteError::UnsupportedLayout));
            return;
        }
        for (reached, hit, counts) in [
            (1, true,  [1, 1, 1, 1, 1, 1, 0, 1]),
            (4, true,  [1, 4, 4, 4, 4, 4, 3, 1]),
            (0, false, [1, 1, 0, 0, 0, 0, 0, 1]),
            (4, false, [1, 5, 4, 4, 4, 4, 4, 1]),
        ] {
            let terminal = if hit { "head.Some.terminal" } else { "head.None.terminal" };
            let expected = [
                row("head.formal", "B", 32, slice, slice),
                row("head.slice.guard", "H", 18, slice, predicate),
                row("head.op", "B", 16, item, item),
                row("head.remaining", "B", 32, slice, slice),
                row("head.operator.project", "B", 2, operator, operator),
                row("head.operator.variant", "H", 3, operator, predicate),
                row("head.advance", "B", 32, slice, slice),
                row(terminal, "B", 16, option, option),
            ];
            let actual = head_profile_rows(reached, hit).unwrap();
            let expected: [(Event, u128); 8] =
                std::array::from_fn(|i| (expected[i], counts[i]));
            assert_eq!(actual, expected);
            assert_eq!(actual.map(|(event, _)| event_work(event).unwrap()),
                [67, 53, 51, 67, 39, 39, 67, 53]);
        }
    }

    #[test]
    fn first_head_independent_closed_forms_and_checked_boundaries() {
        if !head_reviewed_layout() {
            return; // UnsupportedLayout exercised in first_head_exact_layout_events_and_path_multiplicities.
        }
        assert_eq!(head_profile_work(0, true), Err(QuoteError::Overflow));
        assert_eq!(head_profile_work(1, true), Ok(369));
        assert_eq!(head_profile_work(0, false), Ok(173));
        for (hit, base) in [(true, 53u128), (false, 173)] {
            let oracle = |n| base + 316 * n;
            let last = (u64::MAX as u128 - base) / 316;
            for n in [1, 4, 678, last] {
                assert_eq!(head_profile_work(n, hit), Ok(u64::try_from(oracle(n)).unwrap()));
            }
            assert!(oracle(last + 1) > u64::MAX as u128);
            assert_eq!(head_profile_work(last + 1, hit), Err(QuoteError::Overflow));
            assert_eq!(head_profile_work(usize::MAX as u128, hit),
                u64::try_from(oracle(usize::MAX as u128)).map_err(|_| QuoteError::Overflow));
            // Individually representable rows whose sum overflows u128.
            assert_eq!(head_profile_work(u128::MAX / 316 + 1, hit), Err(QuoteError::Overflow));
            // A 67-unit row whose counted work overflows u128.
            assert_eq!(head_profile_work(u128::MAX / 67 + 1, hit), Err(QuoteError::Overflow));
        }
        // Exhaustion fails even earlier when the terminal guard count overflows.
        assert_eq!(head_profile_work(u128::MAX, false), Err(QuoteError::Overflow));
    }

    #[test]
    fn first_head_same_plan_header_reserve_covers_first_late_and_exhausted() {
        use crate::replicated_decoder::{WeightMode, program};
        use pllm_models::owned_backing::bounded::{Census, Input, Limits};
        use pllm_types::bounded_canonical::borrowed::NativeFrame;

        let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
        let mut plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
        let mut head = operation("head", 7);
        head.operator = HeadOperator::OutputHead;
        // Test a complete census of each immutable fixture, not an admission
        // token. Decode-only head must never count as a hit in the prefill walk.
        let non_head = operation("not-head", 3);
        for (ops, decode_heads, first) in [
            (vec![], 0, None),
            (vec![], 1, None),
            (vec![non_head.clone(); 4], 0, None),
            (vec![non_head.clone(); 4], 1, None),
            (vec![head.clone(), non_head.clone(), head.clone()], 1, Some(0)),
            (vec![non_head.clone(), non_head, head.clone()], 0, Some(2)),
        ] {
            plan.prefill.operations = ops;
            plan.decode.operations = vec![head.clone(); decode_heads];
            let plan = &plan;
            let p = plan.prefill.operations.len();
            let n = p + plan.decode.operations.len();
            let limits = Limits { max_backing_bytes: 100_000, max_work: 100_000,
                max_workspace_bytes: 100_000, max_json_nodes: 100_000,
                max_json_payload_bytes: 100_000, max_json_string_bytes: 100_000,
                max_json_key_bytes: 100_000, max_json_depth: 16 };
            let mut frames = [const { NativeFrame::empty() }; 17];
            let mut census = Census::new(&mut frames, limits).unwrap();
            let report = census.plan(plan).unwrap();
            assert!(matches!(report.input(), Input::Plan(measured) if std::ptr::eq(measured, plan)));
            assert_eq!(report.header().operations(), n);
            assert_eq!(plan.prefill.operations.iter().position(|op| op.operator == HeadOperator::OutputHead), first);
            match first {
                Some(_) => assert_eq!(program::source_shapes_from_plan(plan, WeightMode::Public),
                    Ok((std::collections::BTreeMap::new(), 7))),
                None => assert_eq!(program::source_shapes_from_plan(plan, WeightMode::Public),
                    Err("missing complete head".into())),
            }
            let reserve = quote_first_output_head_only(report.header());
            if !head_reviewed_layout() {
                assert_eq!(reserve, Err(QuoteError::UnsupportedLayout));
                continue;
            }
            let reserve = reserve.unwrap() as u128;
            let (reached, hit, expected) = match first {
                Some(index) => (index + 1, true, 53 + 316 * (index + 1) as u128),
                None => (p, false, 173 + 316 * p as u128),
            };
            assert_eq!(head_profile_work(reached as u128, hit), Ok(expected as u64));
            assert_eq!(reserve, 173 + 316 * n as u128);
            assert!(expected <= reserve);
            assert_eq!(expected == reserve, first.is_none() && decode_heads == 0);
        }
    }

    #[test]
    fn first_head_real_builder_missing_first_match_and_rank_three() {
        use crate::replicated_decoder::{program, WeightMode};
        use pllm_models::ModelOperator as Op;
        use std::collections::BTreeMap;
        let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
        let mut plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
        let mut token = operation("tokens", 5);
        token.operator = Op::TokenLookup;
        token.attributes = serde_json::json!({"weight": "embedding"});
        let mut first = operation("first", 7);
        first.operator = Op::OutputHead;
        // Vocabulary uses [1], head weight uses last(): neither rank validation
        // nor substituting last() for [1] preserves this admitted legacy case.
        first.output_shape = vec![1, 7, 13];
        first.inputs = vec!["tokens".into()];
        first.attributes = serde_json::json!({"weight": "head"});
        let mut later = operation("later", 19);
        later.operator = Op::OutputHead;
        plan.prefill.operations = vec![operation("not-head", 31), token, first, later.clone()];
        for weights in [WeightMode::Public, WeightMode::Private] {
            let (shapes, vocabulary) = program::source_shapes_from_plan(&plan, weights).unwrap();
            assert_eq!(vocabulary, 7);
            assert_eq!(shapes, BTreeMap::from([
                ("embedding".into(), vec![7, 5]),
                ("head".into(), vec![13, 5]),
            ]));
        }
        // A decode head cannot rescue missing prefill head. The malformed
        // non-head also proves failure precedes the builder's last().unwrap().
        plan.decode.operations = vec![later];
        for operations in [vec![], vec![{
            let mut malformed = operation("not-head", 1);
            malformed.output_shape.clear();
            malformed
        }]] {
            plan.prefill.operations = operations;
            assert_eq!(program::source_shapes_from_plan(&plan, WeightMode::Public),
                Err("missing complete head".into()));
        }
    }

    #[test]
    fn late_head_still_enters_builder_at_ordinal_zero() {
        use crate::replicated_decoder::{program, WeightMode};
        let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
        let mut plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
        let mut first = operation("ordinal-zero", 3);
        first.operator = HeadOperator::GeluErf;
        first.attributes = serde_json::json!({"weight": "zero-weight"});
        let mut head = operation("late-head", 7);
        head.operator = HeadOperator::OutputHead;
        plan.prefill.operations = vec![first, operation("middle", 5), head];
        let operations = plan.prefill.operations.as_slice();
        assert_eq!(operations.iter().position(|op| op.operator == HeadOperator::OutputHead), Some(2));
        let [op, tail @ ..] = operations else { panic!("head proves nonempty prefill") };
        assert!(std::ptr::eq(op, &operations[0]));
        assert_eq!(tail.len(), 2);
        for weights in [WeightMode::Public, WeightMode::Private] {
            assert_eq!(program::source_shapes_from_plan(&plan, weights),
                Err("source-FP32 operators have no replicated decoder source contract".into()));
        }
        // Exact contiguous cut: no skip to the head, no index/iterator helper,
        // no key literal or get call inside this new suffix.
        let program = include_str!("../program.rs");
        let builder = program.split_once("pub(super) fn source_shapes_from_plan(").unwrap().1;
        let suffix = builder.split_once(".output_shape[1] as usize;").unwrap().1;
        let cut = suffix.split_once(".get(\"weight\")").unwrap().0;
        assert_eq!(compact(cut), compact(r#"
            let mut shapes = const { BTreeMap::new() };
            let mut known = const { BTreeMap::<&str, usize>::new() };
            let mut cursor = plan.prefill.operations.as_slice();
            while let [op, tail @ ..] = cursor {
                if let Some(name) = op.attributes
        "#));
    }

    #[test]
    fn first_short_head_still_panics_instead_of_skipping_to_valid_head() {
        use crate::replicated_decoder::{program, WeightMode};
        use pllm_models::ModelOperator as Op;
        let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
        let mut plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
        let mut valid = operation("valid", 17);
        valid.operator = Op::OutputHead;
        for shape in [vec![], vec![1]] {
            let mut short = valid.clone();
            short.id = "short".into();
            short.output_shape = shape;
            plan.prefill.operations = vec![short, valid.clone()];
            for weights in [WeightMode::Public, WeightMode::Private] {
                assert!(std::panic::catch_unwind(||
                    program::source_shapes_from_plan(&plan, weights)).is_err());
            }
        }
        // Selecting the first head does not skip validation/panics in suffix:
        // unchanged builder still unwraps every later operation's final width.
        let mut empty_suffix = operation("empty-suffix", 1);
        empty_suffix.output_shape.clear();
        plan.prefill.operations = vec![valid, empty_suffix];
        assert!(std::panic::catch_unwind(||
            program::source_shapes_from_plan(&plan, WeightMode::Public)).is_err());
    }

    #[test]
    fn immutable_header_upper_bounds_have_actual_producer_evidence() {
        let models = compact(include_str!("../../../../pllm-models/src/lib.rs"));
        assert!(models.contains("pubfnoperations(&self)->usize{self.operations}"));
        assert!(models.contains("pubfnentries(&self)->usize{self.entries}"));
        assert!(models.contains("self.graph_body(prefill,backing)?;self.graph_body(decode,backing)"));
        assert!(models.contains("foroperationinoperations{self.step()?;letModelOperation{"));
        assert!(models.contains("header.operations=add(header.operations,1)?;"));
        assert!(models.contains("self.json_body(attributes,backing)?;"));
        assert!(models.contains(r#"Value::Object(values)=>{
            header.containers=add(header.containers,1)?;
            header.entries=add(header.entries,values.len())?;"#
            .split_whitespace().collect::<String>().as_str()));
        // Header is borrowed from the same immutable payload as plan().
        let original = compact(include_str!("../../original_source.rs"));
        assert!(original.contains("pubfnplan(&self)->&DecoderPlan{&self.inner.payload().plan}"));
        assert!(original.contains("pubfnheader(&self)->&census::Header{&self.inner.payload().header}"));
        assert!(original.contains("letmeasured=cursor.plan(&plan).map_err(|_|Error::Census)?;"));
        assert!(original.contains("measured.into_header()"));
        assert!(models.contains(
            "header.dimensions=add(header.dimensions,output_shape.len())?;"
        ));
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn independent_wide_arithmetic_and_overflow() {
        // Independent expansion of reviewed typed rates: fixed=4096, entry=637,
        // node=52, byte=95. One six-byte site yields 4148*N + 1259*H.
        // This tests ONLY the detached getter, never the separate head scan.
        for (n, h) in [(0, 0), (0, 1), (1, 0), (1, 1000), (678, 32768)] {
            let expected = 4096u128 * n as u128
                + 637u128 * h as u128
                + 52u128 * (n as u128 + h as u128)
                + 95u128 * 6 * h as u128;
            assert_eq!(quote_literal_profile_counts_only(n, h, 1, 6),
                Ok(u64::try_from(expected).unwrap()));
        }
        let last = (u64::MAX / 1259) as usize;
        assert_eq!(quote_literal_profile_counts_only(0, last, 1, 6),
            Ok(last as u64 * 1259));
        assert_eq!(quote_literal_profile_counts_only(0, last + 1, 1, 6),
            Err(QuoteError::Overflow));
        assert_eq!(quote_literal_profile_counts_only(usize::MAX, usize::MAX, 1, 6),
            Err(QuoteError::Overflow));
        assert_eq!(quote_literal_profile_counts_only(1, 0, u128::MAX, 6),
            Err(QuoteError::Overflow));
    }

    #[test]
    fn builder_weight_bias_family_pins_exactly_two_shared_get_sites() {
        let _: fn(&Header) -> Result<u64, QuoteError> = quote_builder_weight_bias_gets_only;
        let _: for<'a> fn(&'a pllm_models::ModelOperation) -> Option<&'a serde_json::Value> =
            |operation| operation.attributes.get("bias");
        let quote = compact(include_str!("compact_publisher_constructor_work_quote.rs"));
        assert_eq!(
            quote.split_once("fnquote_builder_weight_bias_gets_only(").unwrap().1
                .split_once('}').unwrap().0,
            "header:&Header)->Result<u64,QuoteError>{quote_literal_profile_only(header,2,10)",
        );
        let program = compact(include_str!("../program.rs"));
        let builder = program.split("pub(super)fnsource_shapes_from_plan(").nth(1).unwrap()
            .split("pub(super)structValidatedSourceDescriptors").next().unwrap();
        assert_eq!(builder.matches("op.attributes.get(").count(), 2);
        let weight = "ifletSome(name)=op.attributes.get(\"weight\").and_then(|v|v.as_str()){";
        let bias = "ifletSome(name)=op.attributes.get(\"bias\").and_then(|v|v.as_str()){";
        assert_eq!(builder.matches(weight).count(), 1);
        assert_eq!(builder.matches(bias).count(), 1);
        let loop_start = builder.find("whilelet[op,tail@..]=cursor{").unwrap();
        let weight_site = builder.find(weight).unwrap();
        let bias_site = builder.find(bias).unwrap();
        let loop_tail = builder.find(
            "known.insert(op.id.as_str(),*op.output_shape.last().unwrap()asusize);cursor=tail;}"
        ).unwrap();
        assert!(loop_start < weight_site && weight_site < bias_site && bias_site < loop_tail);
        // The same shared builder is reached through compact_build_body; the
        // earlier census's dynamic weight/bias sites are not these occurrences.
        let publisher = compact(include_str!("compact_publisher.rs"));
        let shared = publisher.split("macro_rules!compact_build_body{").nth(1).unwrap()
            .split("letrequests=").next().unwrap();
        assert_eq!(shared.matches(
            "program::source_shapes_from_plan($original.plan(),WeightMode::Public)"
        ).count(), 1);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn builder_weight_bias_independent_typed_arithmetic_and_overflow() {
        use std::{cmp::Ordering, mem::size_of as z};
        // Independent typed expansion, without reading/folding tariff events.
        fn cell<T>(tag: bool) -> u128 {
            (1 + usize::from(tag) + 2 * z::<&mut T>()) as u128
        }
        fn call<A, T>(tag: bool) -> u128 {
            2 + 2 * (z::<A>() + z::<T>()) as u128
                + 2 * cell::<A>(false) + 2 * cell::<T>(tag)
        }
        fn branch<T>(tag: bool) -> u128 {
            1 + z::<T>() as u128 + 2 * z::<bool>() as u128
                + cell::<T>(tag) + cell::<bool>(false)
        }
        let fixed = 4096u128; // Reviewed per-get surcharge, not a new tariff.
        let entry = call::<(&String,), &str>(false)
            + call::<(&str, &str), Ordering>(true)
            + branch::<Ordering>(true)
            + 2 * call::<(&str,), usize>(false)
            + call::<(usize, usize), Ordering>(true);
        let node = 1 + (2 * z::<usize>() + z::<bool>()) as u128
            + cell::<usize>(false) + cell::<bool>(false);
        let byte = 1 + (2 * z::<u8>() + z::<Ordering>()) as u128
            + 2 * cell::<u8>(false) + cell::<Ordering>(true)
            + branch::<Ordering>(true);
        assert_eq!((entry, node, byte), (637, 52, 95));
        assert_eq!(2 * (fixed + node), 8296);
        assert_eq!(2 * (entry + node) + 10 * byte, 2328);
        for (n, h) in [(0, 0), (0, 1), (1, 0), (1, 1000), (678, 32768)] {
            let n128 = n as u128;
            let h128 = h as u128;
            let expected = fixed * 2 * n128 + entry * 2 * h128
                + node * 2 * (n128 + h128) + byte * 10 * h128;
            assert_eq!(expected, 8296u128 * n128 + 2328u128 * h128);
            assert_eq!(quote_literal_profile_counts_only(n, h, 2, 10),
                Ok(u64::try_from(expected).unwrap()));
        }
        // Last admissible H and one over, both with and without an N term.
        for n in [0usize, 1, 678] {
            let base = 8296u128 * n as u128;
            let last_h = ((u64::MAX as u128 - base) / 2328) as usize;
            assert_eq!(quote_literal_profile_counts_only(n, last_h, 2, 10),
                Ok(u64::try_from(base + 2328u128 * last_h as u128).unwrap()));
            assert_eq!(quote_literal_profile_counts_only(n, last_h + 1, 2, 10),
                Err(QuoteError::Overflow));
        }
        let last_n = (u64::MAX / 8296) as usize;
        assert_eq!(quote_literal_profile_counts_only(last_n, 0, 2, 10),
            Ok(u64::try_from(8296u128 * last_n as u128).unwrap()));
        assert_eq!(quote_literal_profile_counts_only(last_n + 1, 0, 2, 10),
            Err(QuoteError::Overflow));
        assert_eq!(quote_literal_profile_counts_only(usize::MAX, usize::MAX, 2, 10),
            Err(QuoteError::Overflow));
    }

    #[test]
    fn strict_prefix_uses_existing_leaf_and_pins_original_known_map_order() {
        let norms = compact(include_str!("../source_norms.rs"));
        assert!(norms.contains(
            "reverse_lookup_for_constructor_test(operations:&[ModelOperation],key:&str,)->Option<usize>{reverse_lookup(operations,key)}"
        ));
        assert!(norms.contains("cursor:operations.len(),"));
        assert!(norms.contains(
            "whilecontrol.cursor!=0{control.cursor-=1;letop=&operations[control.cursor];letcandidate=op.id.as_str();ifcandidate==control.key{control.found=Some(control.cursor);break;}"
        ));
        let program = compact(include_str!("../program.rs"));
        let builder = program.split("fnsource_shapes_from_plan(").nth(1).unwrap()
            .split("pub(super)structValidatedSourceDescriptors").next().unwrap();
        assert!(builder.contains("letmutknown=const{BTreeMap::<&str,usize>::new()};"));
        let lookup = builder.find("known.get(op.inputs[0].as_str()).ok_or(\"missinglinearinput\")?").unwrap();
        let insertion = builder.find(
            "known.insert(op.id.as_str(),*op.output_shape.last().unwrap()asusize);"
        ).unwrap();
        assert!(lookup < insertion);
    }

    fn operation(id: &str, width: u64) -> pllm_models::ModelOperation {
        pllm_models::ModelOperation {
            id: id.into(), operator: pllm_models::ModelOperator::Linear,
            layer: None, state_kind: None, inputs: Vec::new(),
            output_shape: vec![1, width], attributes: serde_json::Value::Null,
        }
    }

    #[test]
    fn borrowed_prefix_matches_independent_old_map_at_every_ordinal() {
        use std::collections::BTreeMap;
        let operations = vec![
            operation("same", 3), operation("", 5), operation("same", 7),
            operation("x", 11), operation("same", 13), operation("future-only", 17),
        ];
        for ordinal in 0..=operations.len() {
            // Independent oracle: reproduce only the old map's prior inserts.
            let mut known = BTreeMap::new();
            for (index, op) in operations[..ordinal].iter().enumerate() {
                known.insert(op.id.clone(), (index, *op.output_shape.last().unwrap()));
            }
            for key in ["same", "", "x", "future-only", "missing", "longer-than-any-id"] {
                assert_eq!(prefix_width_witness(&operations, ordinal, key),
                    Ok(known.get(key).copied()), "ordinal={ordinal} key={key:?}");
            }
        }
        assert_eq!(prefix_width_witness(&operations, 2, "same"), Ok(Some((0, 3))));
        assert_eq!(prefix_width_witness(&operations, 3, "same"), Ok(Some((2, 7))));
        assert_eq!(prefix_width_witness(&operations, 4, "same"), Ok(Some((2, 7))));
        assert_eq!(prefix_width_witness(&operations, 5, "future-only"), Ok(None));
        assert_eq!(prefix_width_witness(&[], 0, ""), Ok(None));
        assert_eq!(prefix_width_witness(&[], 1, ""), Err("invalid lookup ordinal"));
        let mut empty_shape = operation("empty-shape", 1);
        empty_shape.output_shape.clear();
        assert_eq!(prefix_width_witness(&[empty_shape], 1, "empty-shape"),
            Err("missing producer width"));
    }

    #[test]
    fn scalar_prefix_counts_independent_sums_empty_and_wide_limits() {
        for n in 0..24usize {
            for r in 0..28usize {
                let h = n.min(r);
                let d: u128 = (n - h..n).map(|ordinal| ordinal as u128).sum();
                let expected_pairs = (d * 19).min(h.min(n.saturating_sub(1)) as u128 * 41);
                assert_eq!(prefix_comparison_counts(n, r, 19, 41),
                    Ok(PrefixComparisonCounts {
                        candidates: d, byte_pairs: expected_pairs, byte_reads: 2 * expected_pairs,
                    }));
            }
        }
        let fixture = prefix_comparison_counts(678, 291, usize::MAX, 23_404).unwrap();
        assert_eq!(fixture.candidates, 154_812);
        assert_eq!(fixture.byte_pairs, 6_810_564);
        assert_eq!(fixture.byte_reads, 13_621_128);
        assert_eq!(prefix_comparison_counts(0, usize::MAX, usize::MAX, usize::MAX),
            Ok(PrefixComparisonCounts { candidates: 0, byte_pairs: 0, byte_reads: 0 }));
        assert_eq!(prefix_comparison_counts(1, 1, usize::MAX, usize::MAX),
            Ok(PrefixComparisonCounts { candidates: 0, byte_pairs: 0, byte_reads: 0 }));
        // D*L may overflow u128 on 64-bit; the finite inventory arm still wins.
        let wide = prefix_comparison_counts(usize::MAX, usize::MAX, usize::MAX, 1).unwrap();
        assert_eq!(wide.byte_pairs, usize::MAX as u128 - 1);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(prefix_comparison_counts(usize::MAX, usize::MAX, usize::MAX, usize::MAX),
            Err(QuoteError::Overflow));
    }

    #[test]
    fn disk_helper_and_rank_record_producer_are_pinned() {
        let source = compact(include_str!("compact_publisher.rs"));
        let helper = source.split("fnchecked_disk_demand(").nth(1).unwrap()
            .split("fnseeded_native(").next().unwrap();
        assert_eq!(helper, compact(r#"
            shapes: &[(String, Vec<usize>)]) -> Option<usize> {
                let mut words = 0usize;
                let mut outer = shapes.iter();
                while let Some((_, shape)) = outer.next() {
                    let mut n = 1usize;
                    let mut inner = shape.iter();
                    while let Some(d) = inner.next() {
                        n = match n.checked_mul(*d) {
                            Some(value) => value,
                            None => return None,
                        };
                    }
                    words = match words.checked_add(n) {
                        Some(value) => value,
                        None => return None,
                    };
                }
                words.checked_mul(20)
            }
        "#));
        let program = compact(include_str!("../program.rs"));
        let producer = program.split("fnsource_shapes_from_plan(").nth(1).unwrap()
            .split("letcount=shapes.values()").next().unwrap();
        // Exhaustive successful weight cases: ranks 1 or 2, never op rank.
        assert!(producer.contains(&compact(r#"
            let shape = match op.operator {
                Op::GeluErf | Op::Tanh | Op::AttentionMask => return Err("source-FP32 operators have no replicated decoder source contract".into()),
                Op::TokenLookup => vec![vocabulary, *op.output_shape.last().unwrap() as usize],
                Op::RmsNorm => vec![*op.output_shape.last().unwrap() as usize],
                Op::Linear | Op::OutputHead => vec![
                    *op.output_shape.last().unwrap() as usize,
                    *known.get(op.inputs[0].as_str()).ok_or("missing linear input")?,
                ],
                _ => return Err("unsupported replicated source operator".into()),
            };
        "#)));
        assert_eq!(producer.matches("shapes.insert(").count(), 2);
        assert!(producer.contains("shapes.insert(name.into(),shape);"));
        assert!(producer.contains("shapes.insert(name.into(),vec![*op.output_shape.last().unwrap()asusize]);"));
        // Census reserves both sites per operation; duplicate names only reduce
        // retained records. Builder moves map into ordered without adding shapes.
        assert!(source.contains("forattributein[\"weight\",\"bias\"]"));
        assert!(source.contains("$records=$add($records,1)?;"));
        assert!(source.contains("ordered.extend(shapes);"));
        assert!(source.contains("shapes:ordered,"));
        assert!(source.contains("checked_disk_demand(&$owner.payload().map_err($map)?.shapes).ok_or_else(||$overflow)?"));
        assert!(source.contains("compact_disk_tail!(owner,disk_bytes,seeded_native,Error::Bounds);append_quote::append_disk_backing(disk_bytes)?;"));
        // compact() also removes literal spaces. Pin raw constructor call so
        // the exact legacy error text cannot silently change.
        let constructor = include_str!("compact_publisher.rs")
            .split("fn construct(").nth(1).unwrap()
            .split("pub(super) fn retained(").next().unwrap();
        assert_eq!(constructor.matches(
            "compact_disk_tail!(owner,disk_bytes,compact_norm_error,String::from(\"compact publisher capacity overflow\"));"
        ).count(), 1);
    }

    // Original arithmetic oracle, retaining try_fold and checked product/sum/x20.
    fn old_disk_oracle(shapes: &[DiskShape]) -> Option<usize> {
        let mut words = 0usize;
        for (_, shape) in shapes {
            let n = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))?;
            words = words.checked_add(n)?;
        }
        words.checked_mul(20)
    }

    // Independent reached-prefix census. Failed operation counts BEFORE return.
    fn disk_prefix_counts(shapes: &[DiskShape]) -> ([u128; 5], Option<usize>) {
        let mut counts = [0; 5];
        let mut words = 0usize;
        for (_, shape) in shapes {
            counts[0] += 1;
            let mut n = 1usize;
            for &d in shape {
                counts[1] += 1;
                counts[2] += 1;
                match n.checked_mul(d) {
                    Some(value) => n = value,
                    None => return (counts, None),
                }
            }
            counts[1] += 1;
            counts[3] += 1;
            match words.checked_add(n) {
                Some(value) => words = value,
                None => return (counts, None),
            }
        }
        counts[0] += 1;
        counts[4] += 1;
        (counts, words.checked_mul(20))
    }

    #[test]
    fn disk_success_and_first_failure_prefixes_match_original_oracle() {
        let cases = [
            (vec![], [1, 0, 0, 0, 1]),
            (vec![vec![], vec![3], vec![2, 5], vec![0, usize::MAX]], [5, 9, 5, 4, 1]),
            // Product refusal, sum refusal, final scaling refusal; unvisited
            // suffix deliberately contains another overflowing product.
            (vec![vec![2], vec![usize::MAX, 2], vec![usize::MAX, 2]], [2, 4, 3, 1, 0]),
            (vec![vec![usize::MAX], vec![1], vec![usize::MAX, 2]], [2, 4, 2, 2, 0]),
            (vec![vec![usize::MAX / 20 + 1]], [2, 2, 1, 1, 1]),
            (vec![vec![usize::MAX / 20]], [2, 2, 1, 1, 1]),
        ];
        for (dimensions, expected) in cases {
            let shapes: Vec<_> = dimensions.into_iter().map(|d| (String::new(), d)).collect();
            let (counts, result) = disk_prefix_counts(&shapes);
            assert_eq!(counts, expected);
            assert_eq!(super::super::checked_disk_demand(&shapes), old_disk_oracle(&shapes));
            assert_eq!(result, old_disk_oracle(&shapes));
            let r = shapes.len() as u128;
            for (actual, limit) in counts.into_iter().zip([r + 1, 3 * r, 2 * r, r, 1]) {
                assert!(actual <= limit);
            }
            assert!(disk_profile_work(counts[0], counts[1], counts[2], counts[3], counts[4])
                .unwrap() <= quote_disk_demand_only(shapes.len()).unwrap());
        }
    }

    #[test]
    fn disk_quote_independent_typed_rates_and_overflow() {
        use std::mem::size_of as z;
        // Expand logical_quote's typed rules independently; do not fold events.
        fn call<A, T>(tag: bool) -> u128 {
            2 + 2 * (z::<A>() + z::<T>()) as u128
                + 2 * (1 + 2 * z::<&mut A>()) as u128
                + 2 * (1 + usize::from(tag) + 2 * z::<&mut T>()) as u128
        }
        fn bind<T>(tag: bool) -> u128 {
            1 + 2 * z::<T>() as u128
                + 2 * (1 + usize::from(tag) + 2 * z::<&mut T>()) as u128
        }
        fn branch<T>(tag: bool) -> u128 {
            1 + z::<T>() as u128 + 2 * z::<bool>() as u128
                + (1 + usize::from(tag) + 2 * z::<&mut T>()) as u128
                + (1 + 2 * z::<&mut bool>()) as u128
        }
        let fixed = bind::<&[DiskShape]>(false) + bind::<usize>(false)
            + call::<(&[DiskShape],), DiskOuter<'_>>(false)
            + bind::<DiskOuter<'_>>(false) + bind::<Option<usize>>(true);
        let outer = call::<(&mut DiskOuter<'_>,), Option<&DiskShape>>(true)
            + branch::<Option<&DiskShape>>(true) + bind::<&Vec<usize>>(false)
            + bind::<usize>(false)
            + call::<(&Vec<usize>,), &[usize]>(false)
            + call::<(&[usize],), DiskInner<'_>>(false)
            + bind::<DiskInner<'_>>(false);
        let inner = call::<(&mut DiskInner<'_>,), Option<&usize>>(true)
            + branch::<Option<&usize>>(true) + bind::<&usize>(false);
        let arithmetic = 2 * z::<usize>() as u128
            + call::<(usize, usize), Option<usize>>(true)
            + branch::<Option<usize>>(true) + 2 * bind::<usize>(false);
        for r in [0usize, 1, 2, 678, 10_000] {
            let n = r as u128;
            assert_eq!(quote_disk_demand_only(r).unwrap() as u128,
                fixed + (n + 1) * outer + 3 * n * inner + (3 * n + 1) * arithmetic);
        }
        #[cfg(target_pointer_width = "64")]
        assert_eq!(quote_disk_demand_only(usize::MAX), Err(QuoteError::Overflow));
        assert_eq!(disk_profile_work(u128::MAX, 0, 0, 0, 0), Err(QuoteError::Overflow));
    }
}
