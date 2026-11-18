//! Dormant, local logical cut of compact_build_body! -> requests_envelope.
//!
//! Caller supplies an ALREADY checked max_records = 2*n from its existing
//! operation-count bound, under the same immutable plan. requests_with emits at
//! most weight+bias per rotary operation; BTree replacement means these are
//! UNIQUE records, not insertion attempts. No map/graph census runs here.
//!
//! This is a successful-walk upper envelope, not an exact trace: at most
//! max_records records, max_records+1 advances, and one first-entry shell.
//! Empty maps still initialize, advance once, and return. Local scalar/field
//! rows and explicit call ports use logical_quote's K+V+P/cell-retirement units.
//! The two payload CALL sites are separate; their bodies are NOT priced here.
//! No existing P/S rate, constructor fee, or production path changes.
//!
//! Unquoted obligations: payload bodies (outer then add), BTree IntoIterator /
//! next internals, std scalar/Option/Result method internals and combinator
//! closure ports/dispatch (and_then/filter transport is not inventoried),
//! (owned callback arithmetic IS below), String::capacity internals, caller
//! envelope comparison/continuation, all refusal/residual/unwind paths and owner
//! cleanup. In particular a failed outer payload never reaches division/add.
//! This partial number cannot fund execution, itself, or any unquoted work.
//! No payout, activation, admission, backing/RSS/allocator or CPU claim.

use super::{BlockNorms, ImportEnvelope};
use crate::logical_quote::{bind, branch, call, checked, fold, transfer, Event, QuoteError};
use pllm_core::puma::Error;
use std::{collections::{btree_map::Iter, BTreeMap}, convert::Infallible, ops::ControlFlow};

type Geometry = (usize, usize, usize);
type Requests = BTreeMap<String, Geometry>;
type MapLoan = &'static Requests;
type Walk = Iter<'static, String, Geometry>;
type Item = (&'static String, &'static Geometry);
type Next = Option<Item>;
type Envelope = ImportEnvelope;
type EnvelopeLoan = &'static mut Envelope;
type R<T> = Result<T, Error>;
type Residual = R<Infallible>;

// Port/branch/forwarding for the successful arm of each distinct `?` site.
// No residual-to-caller return is implied by reserving this successful envelope.
const fn success<T>(id: &'static str) -> [Event; 3] {
    [call::<R<T>, ControlFlow<Residual, T>>(id, true),
        branch::<ControlFlow<Residual, T>>(id, true), transfer::<T>(id, 1)]
}

const ENTRY: &[Event] = &[
    call::<MapLoan, R<Envelope>>("caller.requests_envelope", true),
    bind::<MapLoan>("requests.parameter", false),
    call::<(), Envelope>("ImportEnvelope.default", false),
    // Default's owned zero-field initialization, not a payload-sized buffer.
    transfer::<usize>("default.five.zero.fields", 5),
    bind::<Envelope>("default.aggregate", false),
    bind::<Envelope>("envelope.local", false),
    call::<MapLoan, Walk>("requests.into_iter", false),
    bind::<Walk>("iterator.local", false),
];
const ADVANCE: &[Event] = &[
    call::<&mut Walk, Next>("iterator.next", true),
    branch::<Next>("iterator.Some.None", true),
];
const RECORD: &[Event] = &[
    bind::<&String>("key.loan", false),
    bind::<usize>("rows.pattern.local", false),
    bind::<usize>("columns.pattern.local", false),
    bind::<usize>("width.pattern.local", false),
    call::<Geometry, R<usize>>("outer.BlockScan.payload_bytes", true),
    transfer::<usize>("outer.payload.discard", 1),
    call::<(usize, usize), usize>("record.rows.div_ceil.width", false),
    call::<(), usize>("record.sizeof.Block", false),
    call::<(usize, usize), Option<usize>>("record.checked_mul.Block", true),
    call::<(), usize>("record.sizeof.BlockNorms", false),
    call::<(usize, usize), Option<usize>>("record.callback.checked_add.header", true),
    bind::<Error>("record.Bounds", true),
    call::<(Option<usize>, Error), R<usize>>("record.ok_or", true),
    bind::<usize>("record.local", false),
    call::<&String, usize>("key.capacity", false),
    call::<(EnvelopeLoan, usize, usize, usize, usize, usize), R<()>>("envelope.add", true),
];
const ADD: &[Event] = &[
    bind::<EnvelopeLoan>("add.self", false),
    bind::<usize>("add.key_bytes.parameter", false),
    bind::<usize>("add.rows.parameter", false),
    bind::<usize>("add.columns.parameter", false),
    bind::<usize>("add.width.parameter", false),
    bind::<usize>("add.record_bytes.parameter", false),
    call::<Geometry, R<usize>>("add.BlockScan.payload_bytes", true),
    bind::<usize>("add.scan.local", false),
    call::<(), R<usize>>("add.tree_entry.norm", true),
    bind::<usize>("add.norm_node.local", false),
    call::<(usize, usize), Option<usize>>("add.record.checked_add.key", true),
    call::<(usize, usize), Option<usize>>("add.record.callback.checked_add.node", true),
    bind::<Error>("add.record.Bounds", true),
    call::<(Option<usize>, Error), R<usize>>("add.record.ok_or", true),
    bind::<usize>("add.record.local", false),
    call::<(), R<usize>>("add.tree_entry.request", true),
    call::<(usize, usize), Option<usize>>("add.request.checked_add.node", true),
    bind::<Error>("add.request.Bounds", true),
    call::<(Option<usize>, Error), R<usize>>("add.request.ok_or", true),
    bind::<usize>("add.request.local", false),
    transfer::<usize>("add.retained.read.for.first", 1),
    call::<(usize, usize), bool>("add.retained.eq.zero", false),
    branch::<bool>("add.first.shell.guard", false),
    transfer::<usize>("add.retained.read", 1),
    call::<(usize, usize), Option<usize>>("add.retained.checked_add.record", true),
    bind::<Error>("add.retained.Bounds", true),
    call::<(Option<usize>, Error), R<usize>>("add.retained.ok_or", true),
    transfer::<usize>("add.retained.write", 1),
    transfer::<usize>("add.request.read", 1),
    call::<(usize, usize), Option<usize>>("add.request.checked_add.request", true),
    bind::<Error>("add.request.total.Bounds", true),
    call::<(Option<usize>, Error), R<usize>>("add.request.total.ok_or", true),
    transfer::<usize>("add.request.write", 1),
    transfer::<usize>("add.largest.scan.read", 1),
    call::<(usize, usize), usize>("add.largest.scan.max", false),
    transfer::<usize>("add.largest.scan.write", 1),
    transfer::<usize>("add.largest.output.read", 1),
    call::<(usize, usize), usize>("add.largest.output.max", false),
    transfer::<usize>("add.largest.output.write", 1),
    transfer::<usize>("add.total.retained.read", 1),
    call::<(usize, usize), Option<usize>>("add.total.checked_mul.four", true),
    transfer::<usize>("add.total.request.read", 1),
    call::<(usize, usize), Option<usize>>("add.total.callback.checked_add.request", true),
    transfer::<usize>("add.total.scan.read", 1),
    call::<(usize, usize), Option<usize>>("add.total.callback.checked_add.scan", true),
    transfer::<usize>("add.total.output.read", 1),
    call::<(usize, usize), Option<usize>>("add.total.callback.checked_add.output", true),
    bind::<&usize>("add.total.filter.callback.n", false),
    transfer::<usize>("add.total.filter.n.deref", 1),
    call::<(usize, usize), bool>("add.total.filter.metadata.cap", false),
    bind::<Error>("add.total.Bounds", true),
    call::<(Option<usize>, Error), R<usize>>("add.total.ok_or", true),
    transfer::<usize>("add.total.write", 1),
    bind::<R<()>>("add.Ok.unit", true), transfer::<R<()>>("add.return", 2),
];
// Own tree helper bodies, not a BTree traversal or node-allocation charge.
const fn tree<T>() -> [Event; 8] {
    [call::<(), usize>("tree.sizeof.T", false),
        call::<(), usize>("tree.sizeof.usize", false),
        call::<(usize, usize), Option<usize>>("tree.checked_add.edge", true),
        call::<(usize, usize), Option<usize>>("tree.callback.checked_mul.16", true),
        call::<(usize, usize), Option<usize>>("tree.callback.checked_add.128", true),
        bind::<Error>("tree.Bounds", true),
        call::<(Option<usize>, Error), R<usize>>("tree.ok_or", true),
        transfer::<R<usize>>("tree.return", 2)]
}
const TREE_NORM: [Event; 8] = tree::<(String, BlockNorms)>();
const TREE_REQUEST: [Event; 8] = tree::<(String, Geometry)>();
const FIRST_SHELL: &[Event] = &[
    call::<(), usize>("first.sizeof.SourceNorms", false),
    transfer::<usize>("first.retained.write", 1),
    call::<(), usize>("first.sizeof.Requests", false),
    transfer::<usize>("first.request.write", 1),
];
const EXIT: &[Event] = &[
    bind::<R<Envelope>>("requests_envelope.Ok", true),
    transfer::<R<Envelope>>("requests_envelope.return", 2),
    bind::<Envelope>("caller.envelope.local", false),
];

// Distinct propagation destinations/sites, including the caller's own `?`.
const CALLER_TRY: [Event; 3] = success::<Envelope>("caller.envelope.try");
const RECORD_TRIES: [[Event; 3]; 3] = [
    success::<usize>("outer.payload.try"), success::<usize>("record.extent.try"),
    success::<()>("outer.add.try"),
];
const ADD_TRIES: [[Event; 3]; 8] = [
    success::<usize>("add.payload.try"), success::<usize>("add.norm_node.try"),
    success::<usize>("add.record.try"), success::<usize>("add.request_node.try"),
    success::<usize>("add.request.try"), success::<usize>("add.retained.try"),
    success::<usize>("add.request.total.try"), success::<usize>("add.total.try"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LocalQuote {
    max_records: u128,
    advances: u128,
    outer_payload_calls: u128,
    add_payload_calls: u128,
    add_calls: u128,
    norm_tree_calls: u128,
    request_tree_calls: u128,
    first_shells: u128,
    local_work: u64,
}

// Fixed small row inventories only. No external collection or geometry inspected.
fn per_record() -> Result<u128, QuoteError> {
    let mut work = checked!(fold(RECORD)?.checked_add(fold(ADD)?));
    work = checked!(work.checked_add(fold(&TREE_NORM)?));
    work = checked!(work.checked_add(fold(&TREE_REQUEST)?));
    let mut i = 0;
    while i < RECORD_TRIES.len() {
        work = checked!(work.checked_add(fold(&RECORD_TRIES[i])?));
        i += 1;
    }
    i = 0;
    while i < ADD_TRIES.len() {
        work = checked!(work.checked_add(fold(&ADD_TRIES[i])?));
        i += 1;
    }
    Ok(work)
}

// Not a production query and not permission to evaluate even this fixed reducer.
fn quote(max_records: u128) -> Result<LocalQuote, QuoteError> {
    if max_records > usize::MAX as u128 { return Err(QuoteError::Overflow); }
    let advances = checked!(max_records.checked_add(1));
    let first_shells = u128::from(max_records != 0);
    let mut work = checked!(fold(ENTRY)?.checked_add(fold(EXIT)?));
    work = checked!(work.checked_add(fold(&CALLER_TRY)?));
    work = checked!(work.checked_add(checked!(advances.checked_mul(fold(ADVANCE)?))));
    work = checked!(work.checked_add(checked!(max_records.checked_mul(per_record()?))));
    work = checked!(work.checked_add(checked!(first_shells.checked_mul(fold(FIRST_SHELL)?))));
    let local_work = u64::try_from(work).map_err(|_| QuoteError::Overflow)?;
    Ok(LocalQuote { max_records, advances, outer_payload_calls: max_records,
        add_payload_calls: max_records, add_calls: max_records,
        norm_tree_calls: max_records, request_tree_calls: max_records,
        first_shells, local_work })
}

#[cfg(test)]
#[path = "source_norms_requests_envelope_quote_tests.rs"]
mod tests;
