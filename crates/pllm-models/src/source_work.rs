//! Opt-in logical work cover for the registered, closed Value source factories.
//!
//! This is NOT a CPU-time, instruction, allocator, stack/RSS, source-authentication
//! or Budget certificate. Units cover structural visits, potential byte traffic,
//! and explicitly named opaque helper invocations. The pinned default/std serde
//! closure is required; private serde/sort/hash/f64-parser/formatter algorithms and
//! their storage are unqualified. Descriptor limits alone are not a CPU budget.
//!
//! Prepay `bootstrap().quote_work` BEFORE constructing the fixed frame array or
//! calling `quote`. The first successful summary prepays BOTH whole quote passes
//! and one factory/cleanup/census. Do not refund slack or reset a global ledger.
//! Drop the first captured lowerer AND frame pool before moving its Value owner.
//! Requote inside the guarded construction scope; consume that captured lowerer.
//! Query and post-census frame pools are disjoint phases, not simultaneous arrays.
//! Inactive frames can retain safe earlier borrows until overwrite/drop.

use crate::owned_backing::bounded as census;
use crate::{
    ConfigLowererLimits, ConfigLowererQuote, DecoderExpansionBudget, DecoderWorkload, ModelError,
    SourceQuoteRefusal,
};
use pllm_types::bounded_canonical::borrowed::{self as json, Event, NativeFrame, Traversal};
use serde_json::Value;
use std::{fmt, mem::size_of};

/// Legacy source metadata depth 0..=16 corresponds to native JSON depth 1..=17.
pub const SOURCE_FRAME_SLOTS: usize = 17;

// Target-local owner metadata only; retain refusal values for the original
// bootstrap Json/Census mapping sites rather than asserting layout success.
const SOURCE_NATIVE_RESOURCES: Result<json::Resources, json::Error> =
    Traversal::const_resources_for_native_slots(SOURCE_FRAME_SLOTS);
const SOURCE_CENSUS_RESOURCES: Result<census::Resources, census::Error> =
    census::const_resources_for_slots(SOURCE_FRAME_SLOTS);

/// Per actual metadata quote/requote invocation, not per request. The existing
/// recursive config/string walks retain their original bootstrap allowance.
pub const REQUEST_QUOTE_WORK: u64 = 512;
pub const REQUEST_PREP_WORK: u64 = 4 * 64;
pub const REQUEST_GRANT_WORK: u64 = 64 * (32 + 4);

/// One cursor-zero semantic dispatch, not an operator-body tariff. Fixed
/// blocks: caller handoff, grant/root/ledger checks, single-use debit, permit
/// binding, graph guards, two single-entry input resolutions and return.
pub const REQUEST_CURSOR_ZERO_DISPATCH_WORK: u64 = 8 * 64;

/// Compiler-owned pure layouts and validated-record limits. No graph, map,
/// source owner, grant, callback or payment authority can be passed here.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RequestSourceLimits {
    pub epochs: u64,
    pub control_bytes: usize,
    pub blocks_per_record: u64,
    pub blocks_total: u64,
    pub source_domain_bytes: u64,
    pub row_energy_domain_bytes: u64,
    pub norm_domain_bytes: u64,
    pub combined_domain_bytes: u64,
}

/// Numeric data only. Authority stays with the compiler's actual original root.
/// The admitted dense factory bounds EITHER graph mode for every admitted epoch;
/// this does not generalize to an arbitrary future registered factory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RequestSourceWork {
    pub epochs: u64,
    pub operations_per_epoch: u64,
    pub operations: u64,
    pub states_per_epoch: u64,
    pub states: u64,
    pub references_per_epoch: u64,
    pub references: u64,
    pub max_identifier_bytes: u64,
    pub tensors: u64,
    pub norms: u64,
    pub source_key_bytes: u64,
    pub norm_key_bytes: u64,
    pub dimensions: u64,
    pub blocks: u64,
    pub source_hash_bytes: u64,
    pub norm_hash_bytes: u64,
    pub combined_hash_bytes: u64,
    /// Per-constructor record-walk bound: source count/pair/hash (3T),
    /// norm equality/import metadata/hash (3R). Epochs bounds invocations.
    pub constructor_record_visits: u64,
    pub constructor_control_events: u64,
    pub constructor_work: u64,
    pub entry_work_per_operation: u64,
    pub dispatch_work: u64,
    pub census_work: u64,
    pub control_bytes: usize,
    /// Additional to SourceWorkQuote (which already includes two 512 slices).
    pub additional_work: u64,
}

/// New scalar work only: 25 summary fields; five checked number conversions,
/// 21 checked graph/aggregate operations, one record-envelope helper. The
/// record helper's 36 checked operations and summary transfers use the four
/// separately prepaid 64-event prep blocks, not a second 512 quote allowance.
/// No traversal or dynamic storage. Independent source review still gates use.
macro_rules! define_request_source_work {
    ($name:ident, $error:ident, $number:ident, $record:ident) => {
fn $name(
    metadata: crate::source_budget::SourceMetadataEstimate,
    limits: RequestSourceLimits,
) -> Result<RequestSourceWork, $error> {
    if !(1..=8).contains(&limits.epochs) { return Err($error::InputLimit); }
    let n = $number(metadata.operations_per_phase)?;
    let s = $number(metadata.state_records_per_phase.ok_or($error::InputLimit)?)?;
    let i = $number(metadata.input_references_per_phase.ok_or($error::InputLimit)?)?;
    let l = $number(metadata.max_identifier_bytes)?;
    let key_bytes = $number(metadata.retained_string_bytes)?;
    if l == 0 { return Err($error::InputLimit); }
    // Checked intrinsics are counted as checked operations, not extra named
    // helper-call pairs. Keep this fixed scalar expression, not a runtime fold.
    macro_rules! checked { ($value:expr) => { $value.ok_or($error::Overflow)? }; }
    let operations = checked!(limits.epochs.checked_mul(n));
    let states = checked!(limits.epochs.checked_mul(s));
    let references = checked!(limits.epochs.checked_mul(i));
    let v = checked!(checked!(n.checked_add(s)).checked_add(1));
    let names = checked!(checked!(checked!(l.checked_add(1)).checked_mul(v)).checked_mul(2));
    let inputs = checked!(i.checked_mul(("input.tokens".len() + 1) as u64));
    let entry = checked!(checked!(576u64.checked_add(names)).checked_add(inputs));
    let dispatch = checked!(checked!(checked!(operations.checked_add(limits.epochs)).checked_add(1)).checked_mul(64));
    // C <= 4*N: 768*C + 384*N <= 3456*N. This is ADDITIONAL to
    // descriptor H/B and pending RMS/rotary work; none of those slices is reused.
    let census = checked!(3456u64.checked_mul(operations));
    let (t, d, b, hs, hn, hc, visits, controls, constructor) = $record(n, key_bytes, limits)?;
    let entry_total = checked!(operations.checked_mul(entry));
    let constructor_total = checked!(limits.epochs.checked_mul(constructor));
    let additional_work = checked!(checked!(checked!(checked!(
        (2 * REQUEST_PREP_WORK + REQUEST_GRANT_WORK + REQUEST_CURSOR_ZERO_DISPATCH_WORK).checked_add(entry_total))
        .checked_add(dispatch)).checked_add(census)).checked_add(constructor_total));
    Ok(RequestSourceWork {
        epochs: limits.epochs, operations_per_epoch: n, operations,
        states_per_epoch: s, states, references_per_epoch: i, references,
        max_identifier_bytes: l, tensors: t, norms: t,
        source_key_bytes: key_bytes, norm_key_bytes: key_bytes, dimensions: d, blocks: b,
        source_hash_bytes: hs, norm_hash_bytes: hn, combined_hash_bytes: hc,
        constructor_record_visits: visits, constructor_control_events: controls, constructor_work: constructor,
        entry_work_per_operation: entry, dispatch_work: dispatch,
        census_work: census, control_bytes: limits.control_bytes, additional_work,
    })
}
    };
}
define_request_source_work!(request_source_work, SourceWorkError, number, request_record_work);
define_request_source_work!(request_source_work_bounded, BoundedSourceWorkError, number_bounded,
    request_record_work_bounded);

// Four 64-event prep blocks: scalar reads; norm quantity arithmetic; constructor
// and digest envelope; summary stores/transfer. Validated-record bounds ONLY.
// Earlier unvalidated map admission must keep its independent original payment.
macro_rules! define_request_record_work {
    ($name:ident, $error:ident) => {
fn $name(
    n: u64, strings: u64, limits: RequestSourceLimits,
) -> Result<(u64, u64, u64, u64, u64, u64, u64, u64, u64), $error> {
    macro_rules! checked { ($value:expr) => { $value.ok_or($error::Overflow)? }; }
    let t = checked!(2u64.checked_mul(n));
    let dimensions = checked!(2u64.checked_mul(t));
    let blocks = checked!(limits.blocks_per_record.checked_mul(t)).min(limits.blocks_total);
    // source_binding's old 91-byte prefix PLUS the optional row-energy u128
    // (16 bytes) and its domain. Do not omit that value from hash byte visits.
    let source_record = checked!(107u64.checked_add(limits.row_energy_domain_bytes));
    let hs = checked!(checked!(checked!(checked!(limits.source_domain_bytes.checked_add(8))
        .checked_add(strings)).checked_add(checked!(8u64.checked_mul(dimensions))))
        .checked_add(checked!(t.checked_mul(source_record))));
    let hn = checked!(checked!(checked!(checked!(limits.norm_domain_bytes.checked_add(8))
        .checked_add(strings)).checked_add(checked!(40u64.checked_mul(t))))
        .checked_add(checked!(48u64.checked_mul(blocks))));
    let hc = checked!(limits.combined_domain_bytes.checked_add(64));
    let visits = checked!(6u64.checked_mul(t));
    let controls = checked!(checked!(checked!(checked!(1u64.checked_add(checked!(8u64.checked_mul(t))))
        .checked_add(checked!(6u64.checked_mul(t)))).checked_add(checked!(2u64.checked_mul(blocks))))
        .checked_add(dimensions));
    let keys = checked!(checked!(2u64.checked_mul(strings))
        .checked_add(checked!(checked!(t.checked_add(1)).checked_mul(strings))));
    // The supplied Wrecords envelope, strengthened to 512 fixed controls and
    // 16/key-byte visit. 64/dimension/block dominates the separate 16 ceiling.
    // Hash byte visits above remain disjoint from these exposed controls.
    let constructor = checked!(checked!(checked!(checked!(checked!(448u64
        .checked_add(checked!(64u64.checked_mul(controls))))
        .checked_add(checked!(16u64.checked_mul(keys)))).checked_add(hs)).checked_add(hn)).checked_add(hc));
    Ok((t, dimensions, blocks, hs, hn, hc, visits, controls, constructor))
}
    };
}
define_request_record_work!(request_record_work, SourceWorkError);
define_request_record_work!(request_record_work_bounded, BoundedSourceWorkError);

/// Separate opt-in quotation domain for a future metadata entry. Deliberately
/// uninhabited: no tariff, zero-work fallback, caller-supplied price or test
/// constructor exists. Existing SourceWorkBootstrap/SourceWorkQuote stay intact.
/// A future implementation must inventory and prepay bootstrap + entry + permit
/// lifecycle BEFORE issuing custody, then body work BEFORE reading cached header
/// scalars, quoting the checker or constructing any caller pool.
pub enum ExtendedMetadataQuote {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnpricedMetadata;

/// No source argument: refusal cannot resolve a plan or traverse a configuration
/// merely to discover that entry is unpriced. This is not a published tariff.
pub fn extended_metadata_quote() -> Result<ExtendedMetadataQuote, UnpricedMetadata> {
    Err(UnpricedMetadata)
}

#[derive(Clone, Copy, Debug)]
pub struct SourceInputLimits {
    pub max_nodes: usize,
    /// Native traversal payload, including Number Display, not lexical JSON size.
    pub max_payload_bytes: usize,
    pub max_string_bytes: usize,
    pub max_key_bytes: usize,
    /// One-based, at most SOURCE_FRAME_SLOTS.
    pub max_depth: usize,
    pub max_traversal_work: usize,
    pub max_total_work: u64,
    pub max_workspace_bytes: usize,
}

/// Method-neutral native traversal limits. Unlike `bootstrap`, this describes
/// no decoder factory, lookup fee, source owner, or protected custody phase.
pub fn traversal_limits(input: SourceInputLimits) -> Result<json::Limits, SourceWorkError> {
    if input.max_nodes == 0 || input.max_depth == 0 || input.max_depth > SOURCE_FRAME_SLOTS {
        return Err(SourceWorkError::InputLimit);
    }
    let resources = Traversal::resources_for_native_slots(SOURCE_FRAME_SLOTS)
        .map_err(SourceWorkError::Json)?;
    if resources.logical_workspace_bytes > input.max_workspace_bytes {
        return Err(SourceWorkError::Workspace);
    }
    Ok(json::Limits {
        max_nodes: input.max_nodes, max_depth: input.max_depth,
        max_bytes: input.max_payload_bytes, max_string_bytes: input.max_string_bytes,
        max_key_bytes: input.max_key_bytes, max_work: input.max_traversal_work,
        max_workspace_bytes: resources.logical_workspace_bytes,
    })
}

/// Shared linear native traversal work cover: transitions/keys/number bytes.
/// This is a checked structural envelope, not the decoder-specific bootstrap fee.
pub fn traversal_work_envelope(nodes: usize, payload: usize) -> Result<usize, SourceWorkError> {
    nodes.checked_mul(16).and_then(|n| payload.checked_mul(4).and_then(|p| n.checked_add(p)))
        .and_then(|n| n.checked_add(16)).ok_or(SourceWorkError::Overflow)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourceWorkBootstrap {
    pub frame_slots: usize,
    /// Max of known query/census logical phases, including entire fixed pool.
    /// Caller Context, owner/counter/backing and factory storage remain separate.
    pub bootstrap_bytes: usize,
    pub quote_work: u64,
    pub requote_work: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourceWorkSlices {
    pub quote: u64,
    pub requote: u64,
    pub factory: u64,
    pub cleanup: u64,
    /// Raw census C plus prepaid structural-header work 10*C + 16. The
    /// post-census cursor still receives precisely the original raw C cap.
    pub census: u64,
}

macro_rules! define_slices_total_work {
    ($visibility:vis $name:ident, $error:ident, $sum:ident) => {
    $visibility fn $name(self) -> Result<u64, $error> {
        $sum(&[
            self.quote,
            self.requote,
            self.factory,
            self.cleanup,
            self.census,
        ])
    }
    };
}
impl SourceWorkSlices {
    define_slices_total_work!(pub total_work, SourceWorkError, sum);
    define_slices_total_work!(total_work_bounded, BoundedSourceWorkError, sum_bounded);
}

/// These are bounded calls/inputs, NOT a priced implementation of each helper.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OpaqueHelpers {
    pub typed_deserializations: u64,
    pub canonical_serializations: u64,
    pub sort_calls: u64,
    pub decimal_parse_calls: u64,
    pub decimal_parse_input_bytes: u64,
    pub number_format_calls: u64,
    pub hash_input_bytes: u64,
    pub typed_input_nodes: u64,
    pub typed_input_bytes: u64,
}

/// Separate from the Value factory helpers: none of their existing counters
/// supplies credit for these controls.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceHelperKind {
    SourceFinalize,
    SourceBackingRetire,
}

/// Exposed, caller-bounded representation of one fixed control phase. Visits
/// count structural reads/writes, not source lines. Logical slot bytes include
/// every representation initialized/retired in that phase, with multiplicity.
/// These bounds are declarations, not verification of the caller's code.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SourceControlBounds {
    pub visits: usize,
    pub logical_slot_bytes: usize,
}

/// Fixed controls subsequent to seed admission, including failure paths. The
/// caller must inventory the actual bounded exposed types in all three phases;
/// this module neither inspects compiler-private types nor invents their price.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SourceFinalizeBounds {
    pub protected_header: SourceControlBounds,
    pub quote: SourceControlBounds,
    pub debit_refusal: SourceControlBounds,
}

/// QUOTED EXPOSED LOGICAL SLOT bytes, not actual retained Path capacities.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SourceBackingBounds {
    pub q_pub: usize,
    pub q_dir: usize,
}

/// Caller-supplied numeric bounds, not admission or payment authority.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SourceNormCheckBounds {
    /// Fixed exposed arguments/results, norm headers and move slots (S).
    pub logical_slot_bytes: usize,
    /// Genuine earlier-admitted import quotation bound (B), established by caller.
    pub admitted_import_bytes: usize,
}

/// Caller-supplied numeric bounds, not admission, custody or payment authority.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SourceKeyGrantBounds {
    pub key_calls: usize,
    pub key_slot_bytes: usize,
    /// Includes work for parent-owned outer controls; reserves no storage.
    pub refusal_slot_bytes: usize,
    /// Generic M; genuine original import admission must be established elsewhere.
    pub import_ceiling_bytes: usize,
}

/// Unit1 partition: helper calls + structural visits + potential byte traffic.
/// Pure numeric quotation, with no permit, debit, payment or credit authority.
/// No CPU/RSS, actual retained Path capacity or private temporary-storage claim.
/// No serialization or changes to legacy factory quote/layout/digest contracts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourceControlQuote {
    pub helper: SourceHelperKind,
    pub helper_calls: u64,
    pub visits: u64,
    pub potential_bytes: u64,
}

impl SourceControlQuote {
    pub fn total_work(self) -> Result<u64, SourceWorkError> {
        sum(&[self.helper_calls, self.visits, self.potential_bytes])
    }
}

/// Quote one finalize helper plus the supplied fixed protected-header,
/// quotation and debit/refusal controls. Two potential bytes per logical slot
/// byte cover initialization/retirement; all structural accesses need explicit
/// visit bounds. Zero bounds price only the helper, not an implemented finalize.
/// Seed quotation/admission itself must be covered before this subsequent work.
pub fn source_finalize_seed_quote(
    bounds: SourceFinalizeBounds,
) -> Result<SourceControlQuote, SourceWorkError> {
    let visits = byte_sum(&[
        bounds.protected_header.visits,
        bounds.quote.visits,
        bounds.debit_refusal.visits,
    ])?;
    let bytes = byte_sum(&[
        bounds.protected_header.logical_slot_bytes,
        bounds.quote.logical_slot_bytes,
        bounds.debit_refusal.logical_slot_bytes,
    ])?;
    let quote = SourceControlQuote {
        helper: SourceHelperKind::SourceFinalize,
        helper_calls: 1,
        visits: number(visits)?,
        potential_bytes: mul(2, number(bytes)?)?,
    };
    quote.total_work()?;
    Ok(quote)
}

/// Quote one backing-retirement helper and exactly 2*(q_pub + q_dir)
/// potential logical bytes. No hidden Path traversal or capacity measurement;
/// private helper internals remain unqualified. This cannot issue a permit.
pub fn source_backing_tail_quote(
    bounds: SourceBackingBounds,
) -> Result<SourceControlQuote, SourceWorkError> {
    let bytes = byte_sum(&[bounds.q_pub, bounds.q_dir])?;
    let quote = SourceControlQuote {
        helper: SourceHelperKind::SourceBackingRetire,
        helper_calls: 1,
        visits: 0,
        potential_bytes: mul(2, number(bytes)?)?,
    };
    quote.total_work()?;
    Ok(quote)
}

/// Quote the named opaque `checked_norm_clone` boundary using SourceFinalize:
/// one helper, zero visits and checked potential logical bytes 2*S + 2*B.
/// Caller must establish ENTRY funding and storage before invoking this quote
/// or constructing its arguments; this pure layer does not prepay any work.
///
/// Caller must prove the private body acquires the original import envelope,
/// clones, measures and compares clone <= ORIGINAL envelope and original <= B,
/// not merely clone <= B. Successful retained-output containment is likewise
/// caller-proved. This API neither executes nor verifies that body, issues proof
/// or permits, nor qualifies private CPU, rejected temporaries, capacity or RSS.
/// Zero bounds quote only one helper, not coverage of an actual check body.
pub fn source_norm_check_quote(
    bounds: SourceNormCheckBounds,
) -> Result<SourceControlQuote, SourceWorkError> {
    let quote = SourceControlQuote {
        helper: SourceHelperKind::SourceFinalize,
        helper_calls: 1,
        visits: 0,
        potential_bytes: add(
            mul(2, number(bounds.logical_slot_bytes)?)?,
            mul(2, number(bounds.admitted_import_bytes)?)?,
        )?,
    };
    quote.total_work()?;
    Ok(quote)
}

/// Unit-one logical exposed call/visit/byte grant: T+2 SourceFinalize helpers,
/// M visits and 2*T*Skey + 4*M + 2*Sref potential bytes. Total is equivalently
/// T*(1+2*Skey) + 2*M + (1+3*M) + (1+2*Sref). Even T=0 retains terminal-entry X
/// and retained-importer-retirement R, one helper each.
///
/// The aggregate key-byte cover 2*M requires an immutable cursor, distinct
/// attempted keys and an authenticated sum of quoted capacities. R's 1+3*M
/// requires retained-importer containment, a disjoint-visits injection and a
/// concrete directory keepalive; Dir backing is EXCLUDED from this grant.
/// Sref includes work for parent-owned outer controls, but work payment does
/// not reserve any storage. G must be paid from genuine original credit before
/// payload construction; compiler-private proof may be issued only after payment.
///
/// These values are numeric only: no Context, callback, permit or owner authority.
/// This pure quote neither establishes admission/payment nor proves full memory
/// or credit fit, private-helper CPU, temporary storage or RSS. It changes no
/// tariff, rate, cap or legacy quote contract.
pub fn source_key_grant_quote(
    bounds: SourceKeyGrantBounds,
) -> Result<SourceControlQuote, SourceWorkError> {
    let calls = number(bounds.key_calls)?;
    let key_slots = number(bounds.key_slot_bytes)?;
    let refusal_slots = number(bounds.refusal_slot_bytes)?;
    let import = number(bounds.import_ceiling_bytes)?;
    let quote = SourceControlQuote {
        helper: SourceHelperKind::SourceFinalize,
        helper_calls: add(calls, 2)?,
        visits: import,
        potential_bytes: sum(&[
            mul(2, mul(calls, key_slots)?)?,
            mul(4, import)?,
            mul(2, refusal_slots)?,
        ])?,
    };
    quote.total_work()?;
    Ok(quote)
}

#[derive(Clone, Copy, Debug)]
pub struct SourceWorkQuote {
    resources: SourceWorkBootstrap,
    slices: SourceWorkSlices,
    total: u64,
    input: json::Usage,
    helpers: OpaqueHelpers,
    post: census::Limits,
    post_resources: census::Resources,
}

impl SourceWorkQuote {
    pub fn resources(self) -> SourceWorkBootstrap {
        self.resources
    }
    pub fn slices(self) -> SourceWorkSlices {
        self.slices
    }
    pub fn total_work(self) -> u64 {
        self.total
    }
    pub fn input_usage(self) -> json::Usage {
        self.input
    }
    pub fn opaque_helpers(self) -> OpaqueHelpers {
        self.helpers
    }
    pub fn census_work(self) -> u64 {
        self.slices.census
    }
    pub fn post_census_limits(self) -> census::Limits {
        self.post
    }
    pub fn post_census_resources(self) -> census::Resources {
        self.post_resources
    }
}

#[derive(Debug)]
pub enum SourceWorkError {
    Overflow,
    InputLimit,
    Workspace,
    WorkLimit,
    Json(json::Error),
    Census(census::Error),
    Source(ModelError),
}

impl fmt::Display for SourceWorkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Overflow => "source work arithmetic overflow",
            Self::InputLimit => "source work input envelope invalid",
            Self::Workspace => "source work fixed workspace mismatch or limit",
            Self::WorkLimit => "source logical work limit exceeded",
            Self::Json(_) => "source work JSON traversal refused",
            Self::Census(_) => "source work census resources refused",
            Self::Source(_) => "original source quotation refused",
        })
    }
}
impl std::error::Error for SourceWorkError {}

/// Inactive bounded quotation transport; no owned diagnostic or ModelError.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoundedSourceWorkError {
    Overflow,
    InputLimit,
    Workspace,
    WorkLimit,
    Json(json::Error),
    Census(census::Error),
    Source(SourceQuoteRefusal),
}
impl fmt::Display for BoundedSourceWorkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Overflow => "source work arithmetic overflow",
            Self::InputLimit => "source work input envelope invalid",
            Self::Workspace => "source work fixed workspace mismatch or limit",
            Self::WorkLimit => "source logical work limit exceeded",
            Self::Json(_) => "source work JSON traversal refused",
            Self::Census(_) => "source work census resources refused",
            Self::Source(_) => "original source quotation refused",
        })
    }
}
impl std::error::Error for BoundedSourceWorkError {}

macro_rules! define_number {
    ($name:ident, $error:ident) => {
fn $name(n: usize) -> Result<u64, $error> {
    u64::try_from(n).map_err(|_| $error::Overflow)
}
    };
}
define_number!(number, SourceWorkError);
define_number!(number_bounded, BoundedSourceWorkError);
macro_rules! define_add {
    ($name:ident, $error:ident) => {
fn $name(a: u64, b: u64) -> Result<u64, $error> {
    a.checked_add(b).ok_or($error::Overflow)
}
    };
}
define_add!(add, SourceWorkError);
define_add!(add_bounded, BoundedSourceWorkError);
macro_rules! define_mul {
    ($name:ident, $error:ident) => {
fn $name(a: u64, b: u64) -> Result<u64, $error> {
    a.checked_mul(b).ok_or($error::Overflow)
}
    };
}
define_mul!(mul, SourceWorkError);
define_mul!(mul_bounded, BoundedSourceWorkError);
macro_rules! define_header_work {
    ($name:ident, $error:ident, $add:ident, $mul:ident) => {
fn $name(census_work: u64) -> Result<u64, $error> {
    // Per admitted pass: <=10 structural reads/writes per old charged step,
    // plus None/init/Some/take/extraction/retirement's fixed 16 accesses.
    $add($mul(10, census_work)?, 16)
}
    };
}
define_header_work!(header_work, SourceWorkError, add, mul);
define_header_work!(header_work_bounded, BoundedSourceWorkError, add_bounded, mul_bounded);
macro_rules! define_census_work_with_header {
    ($name:ident, $error:ident, $add:ident, $header:ident) => {
fn $name(census_work: u64) -> Result<u64, $error> {
    $add(census_work, $header(census_work)?)
}
    };
}
define_census_work_with_header!(census_work_with_header, SourceWorkError, add, header_work);
define_census_work_with_header!(census_work_with_header_bounded, BoundedSourceWorkError,
    add_bounded, header_work_bounded);
macro_rules! define_sum {
    ($name:ident, $error:ident, $add:ident) => {
fn $name(values: &[u64]) -> Result<u64, $error> {
    values.iter().try_fold(0, |a, &b| $add(a, b))
}
    };
}
define_sum!(sum, SourceWorkError, add);
define_sum!(sum_bounded, BoundedSourceWorkError, add_bounded);
macro_rules! define_byte_sum {
    ($name:ident, $error:ident) => {
fn $name(values: &[usize]) -> Result<usize, $error> {
    values.iter().try_fold(0_usize, |a, &b| {
        a.checked_add(b).ok_or($error::Overflow)
    })
}
    };
}
define_byte_sum!(byte_sum, SourceWorkError);
define_byte_sum!(byte_sum_bounded, BoundedSourceWorkError);

/// Pure quote BEFORE caller constructs `[const { NativeFrame::empty() }; 17]`.
/// Quotes/requotes retain their prepaid maxima even when actual visits are less.
macro_rules! define_bootstrap {
    ($name:ident, $error:ident, $bytes:ident, $number:ident, $mul:ident, $add:ident, $sum:ident) => {
pub fn $name(
    input: SourceInputLimits,
    lowerer: ConfigLowererLimits,
) -> Result<SourceWorkBootstrap, $error> {
    if input.max_nodes == 0 || input.max_depth == 0 || input.max_depth > SOURCE_FRAME_SLOTS {
        return Err($error::InputLimit);
    }
    let native = SOURCE_NATIVE_RESOURCES.map_err($error::Json)?;
    let post = SOURCE_CENSUS_RESOURCES.map_err($error::Census)?;
    // Concrete consumer-owned logical argument, event, iterator, return and
    // retained summary slots. Native cursor/meter phases come from their owner.
    let slots = [
        size_of::<SourceInputLimits>(),
        size_of::<ConfigLowererLimits>(),
        size_of::<SourceWorkBootstrap>(),
        2 * size_of::<SourceWorkQuote>(),
        size_of::<json::Usage>(),
        size_of::<OpaqueHelpers>(),
        size_of::<SourceWorkSlices>(),
        2 * size_of::<ConfigLowererQuote<'_>>(),
        2 * size_of::<crate::source_budget::SourceMetadataEstimate>(),
        // The expanded metadata and Result slots are live during BOTH ordinary
        // and request quote passes. Request-only slots are admitted separately.
        2 * size_of::<Result<crate::source_budget::SourceMetadataEstimate, ModelError>>(),
        2 * size_of::<json::Limits>(),
        2 * size_of::<json::Resources>(),
        2 * size_of::<census::Resources>(),
        2 * size_of::<Result<(ConfigLowererQuote<'_>, SourceWorkQuote), SourceWorkError>>(),
        2 * size_of::<Result<Option<Event<'_>>, json::Error>>(),
        2 * size_of::<Event<'_>>(),
        size_of::<(
            &Value,
            DecoderWorkload,
            DecoderExpansionBudget,
            ConfigLowererLimits,
            SourceInputLimits,
            &mut [NativeFrame<'_>],
        )>(),
        // Fixed literal arithmetic-fold arrays (largest is the factory sum).
        size_of::<[u64; 8]>(),
        size_of::<std::slice::Iter<'_, u64>>(),
        size_of::<std::slice::Iter<'_, usize>>(),
        size_of::<Option<&u64>>(),
        size_of::<Option<&usize>>(),
        2 * size_of::<Result<u64, SourceWorkError>>(),
        size_of::<[usize; 2]>(),
        size_of::<&[usize]>(),
        size_of::<&[u64]>(),
        2 * size_of::<Result<usize, SourceWorkError>>(),
    ];
    let control = $bytes(&[$bytes(&slots)?, std::mem::size_of_val(&slots)])?;
    let query = $bytes(&[native.logical_workspace_bytes, control])?;
    let post_phase = $bytes(&[post.logical_workspace_bytes, size_of::<SourceWorkQuote>()])?;
    let bootstrap_bytes = query.max(post_phase);
    if bootstrap_bytes > input.max_workspace_bytes {
        return Err($error::Workspace);
    }
    let nodes = $number(input.max_nodes)?;
    let payload = $number(input.max_payload_bytes)?;
    // One metered native walk; metadata string scan + original backing census.
    // The registered source query has <=13 Value field lookups (keys <=32 B),
    // <=11 registry comparisons, and nine <=4-component dimension products.
    // Calls/visited inputs are logical units; std tree/numeric CPU is unqualified.
    let fields = $mul(13, $mul($add(nodes, 1)?, 33)?)?;
    let source_passes = $add($mul(2, nodes)?, $mul(2, payload)?)?;
    let scalar_calls = $sum(&[11, 9 * 4, 16, 3, 5, 5])?;
    // Number backing census may format each scalar again. Error diagnostics can
    // copy/escape one source payload; none is mistaken for zero-cost cleanup.
    let diagnostics = $add($mul(10, payload)?, $mul(32, $add(nodes, 1)?)?)?;
    let quote_work = $sum(&[
        $number(input.max_traversal_work)?,
        fields,
        source_passes,
        scalar_calls,
        diagnostics,
        REQUEST_QUOTE_WORK,
        $number(lowerer.max_string_bytes.min(input.max_string_bytes))?,
    ])?;
    if $mul(2, quote_work)? > input.max_total_work {
        return Err($error::WorkLimit);
    }
    Ok(SourceWorkBootstrap {
        frame_slots: SOURCE_FRAME_SLOTS,
        bootstrap_bytes,
        quote_work,
        requote_work: quote_work,
    })
}
    };
}
define_bootstrap!(bootstrap, SourceWorkError, byte_sum, number, mul, add, sum);
define_bootstrap!(bootstrap_bounded, BoundedSourceWorkError, byte_sum_bounded, number_bounded,
    mul_bounded, add_bounded, sum_bounded);

/// Pure work/layout query, never invokes `construct` or creates a DecoderPlan.
/// Its returned original lowerer captures exactly this document/workload.
/// The Copy work summary is numeric, not a replacement for that original borrow:
///
/// ```compile_fail
/// use pllm_models::{ConfigLowererLimits, ConfigLowererQuote, DecoderExpansionBudget, DecoderWorkload};
/// use pllm_models::source_work::{quote, SourceInputLimits};
/// use pllm_types::bounded_canonical::borrowed::NativeFrame;
/// fn escape<'a>(workload: DecoderWorkload, expansion: DecoderExpansionBudget,
///     lowerer: ConfigLowererLimits, limits: SourceInputLimits,
///     frames: &mut [NativeFrame<'a>]) -> ConfigLowererQuote<'a> {
///     let temporary = serde_json::json!({});
///     quote(&temporary, workload, expansion, lowerer, limits, frames).unwrap().0
/// }
/// ```
macro_rules! define_quote {
    ($name:ident, $error:ident, $bootstrap:ident, $new:ident, $number:ident,
        $mul:ident, $add:ident, $sum:ident, $census:ident, $total:ident) => {
pub fn $name<'a>(
    document: &'a Value,
    workload: DecoderWorkload,
    expansion: DecoderExpansionBudget,
    lowerer_limits: ConfigLowererLimits,
    input_limits: SourceInputLimits,
    frames: &mut [NativeFrame<'a>],
) -> Result<(ConfigLowererQuote<'a>, SourceWorkQuote), $error> {
    let resources = $bootstrap(input_limits, lowerer_limits)?;
    if frames.len() != resources.frame_slots {
        return Err($error::Workspace);
    }
    let native =
        Traversal::resources_for_native_slots(frames.len()).map_err($error::Json)?;
    let limits = json::Limits {
        max_nodes: input_limits.max_nodes,
        max_depth: input_limits.max_depth,
        max_bytes: input_limits.max_payload_bytes,
        max_string_bytes: input_limits.max_string_bytes,
        max_key_bytes: input_limits.max_key_bytes,
        max_work: input_limits.max_traversal_work,
        max_workspace_bytes: native.logical_workspace_bytes,
    };
    let mut walk =
        Traversal::new_native(document, frames, limits).map_err($error::Json)?;
    let mut max_text = 0_usize;
    while let Some(event) = walk.next_event().map_err($error::Json)? {
        match event {
            Event::Key { key, .. } => max_text = max_text.max(key.len()),
            Event::Value {
                value: Value::String(text),
                ..
            } => max_text = max_text.max(text.len()),
            _ => {}
        }
    }
    let input = walk.usage();
    let original = ConfigLowererQuote::$new(document, workload, expansion, lowerer_limits)
        .map_err($error::Source)?;
    let metadata = original.metadata();
    let operations = $mul(2, $number(metadata.operations_per_phase)?)?;
    // Full original prefill has outputs; decode has inputs AND outputs.
    let states = $mul(3, $number(metadata.states_per_phase)?)?;
    let attributes = $number(metadata.attribute_nodes)?;
    let strings = $number(metadata.retained_string_bytes)?;
    let records = $sum(&[operations, states, 4])?;
    let payload = $add(strings, $mul(32, attributes)?)?;
    // Registered dense factories have rank <=4, <=2 input IDs and <=16 DTO
    // field/shape slots per record. This is a conservative all-field/all-record
    // cover, not another operator recipe or a claim of one pass per operation.
    // It includes state joins, whole-list producer/consumer scans and key probes.
    let cells = $add(attributes, $mul(16, records)?)?;
    let pairs = $mul(records, cells)?;
    let validation = $mul(pairs, $add($number(max_text.max(128))?, 1)?)?;
    // Typed source configs have <=32 fields, <=32-byte static keys, and at most
    // twelve bytes of default string values. Include the original input subtree
    // for optional Value fields even when validation subsequently rejects it.
    let typed_nodes = $add($number(input.nodes)?, 33)?;
    let typed_bytes = $sum(&[$number(input.bytes)?, 32 * 32, 32 * 32, 12])?;
    let canonical_bytes = $add($mul(6, typed_bytes)?, $mul(3, typed_nodes)?)?;
    let helpers = OpaqueHelpers {
        typed_deserializations: 1,
        canonical_serializations: 1,
        sort_calls: typed_nodes,
        // At most one source validation + one per attribute/descriptor context;
        // calls/input bytes do not price Rust's private float parser internals.
        decimal_parse_calls: $add(cells, 1)?,
        decimal_parse_input_bytes: $mul($add(cells, 1)?, $number(max_text.max(32))?)?,
        // Both query passes each format source Numbers twice; include typed
        // canonical Numbers, postcensus Numbers and generated decimal layer IDs.
        number_format_calls: $sum(&[
            $mul(4, $number(input.nodes)?)?,
            typed_nodes,
            attributes,
            cells,
        ])?,
        hash_input_bytes: $add(canonical_bytes, 65)?,
        typed_input_nodes: typed_nodes,
        typed_input_bytes: typed_bytes,
    };
    let helper_calls = $sum(&[
        helpers.typed_deserializations,
        helpers.canonical_serializations,
        helpers.sort_calls,
        helpers.decimal_parse_calls,
        helpers.number_format_calls,
    ])?;
    // Potential initialized/copied bytes of the REGISTERED factory envelope are
    // charged conservatively; they are not measured writes or allocator time.
    let initialization = $mul(2, $number(original.factory_bytes())?)?;
    let factory = $sum(&[
        cells,
        payload,
        validation,
        typed_nodes,
        typed_bytes,
        canonical_bytes,
        helpers.hash_input_bytes,
        initialization,
    ])?;
    let factory = $sum(&[factory, helper_calls, helpers.decimal_parse_input_bytes])?;
    // Both success and partial-error paths retain cleanup allowance. This is
    // source-factory scratch/output cleanup, not a second credit for B's owner.
    let cleanup = $sum(&[
        $number(original.factory_bytes())?,
        cells,
        payload,
        typed_bytes,
    ])?;
    // Shared Census::plan: 10 header steps, <=5 per operation, and each state
    // once; native order <=5 transitions/candidates per node +2/root, plus
    // <=32 formatted bytes/Number. No sorted-selection quadratic work here.
    let dto = $sum(&[10, $mul(5, operations)?, states])?;
    let census_work = $sum(&[
        dto,
        $mul(5, attributes)?,
        $mul(2, operations)?,
        $mul(32, attributes)?,
    ])?;
    let slices = SourceWorkSlices {
        quote: resources.quote_work,
        requote: resources.requote_work,
        factory,
        cleanup,
        census: $census(census_work)?,
    };
    let total = slices.$total()?;
    if total > input_limits.max_total_work {
        return Err($error::WorkLimit);
    }
    let post_resources =
        census::resources_for_slots(SOURCE_FRAME_SLOTS).map_err($error::Census)?;
    let post = census::Limits {
        max_backing_bytes: original.factory_bytes(),
        max_work: usize::try_from(census_work).map_err(|_| $error::Overflow)?,
        max_workspace_bytes: post_resources.logical_workspace_bytes,
        max_json_nodes: metadata.attribute_nodes,
        max_json_payload_bytes: usize::try_from(payload).map_err(|_| $error::Overflow)?,
        max_json_string_bytes: metadata.retained_string_bytes,
        max_json_key_bytes: metadata.retained_string_bytes,
        max_json_depth: SOURCE_FRAME_SLOTS - 1,
    };
    Ok((
        original,
        SourceWorkQuote {
            resources,
            slices,
            total,
            input,
            helpers,
            post,
            post_resources,
        },
    ))
}
    };
}
define_quote!(quote, SourceWorkError, bootstrap, new, number, mul, add, sum,
    census_work_with_header, total_work);
define_quote!(quote_bounded, BoundedSourceWorkError, bootstrap_bounded, new_bounded,
    number_bounded, mul_bounded, add_bounded, sum_bounded,
    census_work_with_header_bounded, total_work_bounded);

/// Same paid actual factory quotation; derive request bounds from its captured
/// metadata, never by a graph/source/norm rescan. Caller prepays bootstrap+256
/// BEFORE invoking this function and full additional work BEFORE grant creation.
macro_rules! define_quote_request {
    ($name:ident, $error:ident, $quote:ident, $request:ident, $add:ident) => {
pub fn $name<'a>(
    document: &'a Value, workload: DecoderWorkload, expansion: DecoderExpansionBudget,
    lowerer_limits: ConfigLowererLimits, input_limits: SourceInputLimits,
    frames: &mut [NativeFrame<'a>], request: RequestSourceLimits,
) -> Result<(ConfigLowererQuote<'a>, SourceWorkQuote, RequestSourceWork), $error> {
    if request.epochs != workload.max_new_tokens { return Err($error::InputLimit); }
    let (model, work) = $quote(document, workload, expansion, lowerer_limits, input_limits, frames)?;
    let request = $request(model.metadata(), request)?;
    if $add(work.total_work(), request.additional_work)? > input_limits.max_total_work {
        return Err($error::WorkLimit);
    }
    Ok((model, work, request))
}
    };
}
define_quote_request!(quote_request, SourceWorkError, quote, request_source_work, add);
define_quote_request!(quote_request_bounded, BoundedSourceWorkError, quote_bounded,
    request_source_work_bounded, add_bounded);

mod bounded_quote_profile {
    use super::*;
    use crate::source_budget::{quote_layout::*, SourceMetadataEstimate};
    use std::{num::TryFromIntError, ops::RangeInclusive, slice::Iter};
    type J = &'static Value;
    type Q = ConfigLowererQuote<'static>;
    type W = SourceWorkQuote;
    type B = BoundedSourceWorkError;
    type R = SourceQuoteRefusal;
    type Frames = &'static mut [NativeFrame<'static>];
    type Walk = Traversal<'static, 'static>;
    type QuoteArgs = (J, DecoderWorkload, DecoderExpansionBudget, ConfigLowererLimits, SourceInputLimits, Frames);
    type RequestArgs = (J, DecoderWorkload, DecoderExpansionBudget, ConfigLowererLimits, SourceInputLimits, Frames, RequestSourceLimits);
    type Record = (u64, u64, u64, u64, u64, u64, u64, u64, u64);
    type SM = SourceMetadataEstimate;

    const ENTRY: Profile = union([
        c::<(SourceInputLimits, ConfigLowererLimits), SourceWorkBootstrap, B>(),
        c::<QuoteArgs, (Q, W), B>(), c::<RequestArgs, (Q, W, RequestSourceWork), B>(),
    ]);
    const BOOTSTRAP: Profile = union([
        c::<(usize,), json::Resources, json::Error>(), map::<json::Error, json::Resources, B>(),
        c::<(usize,), census::Resources, census::Error>(), map::<census::Error, census::Resources, B>(),
        v::<B>().times(2), // actual fixed Json/Census mapper outputs
        c::<(&'static [usize],), usize, B>().times(4),
        c::<(usize,), u64, B>().times(4), c::<(u64, u64), u64, B>().times(11),
        c::<(&'static [u64],), u64, B>().times(2),
        b::<(usize, usize), bool>().times(4), b::<(bool, bool), bool>().times(2),
        b::<(u64, u64), bool>(), b::<(usize, usize), usize>().times(2),
        b::<(&'static [usize; 27],), usize>(),
        v::<json::Resources>(), v::<census::Resources>(), v::<usize>().times(4), v::<u64>().times(7),
    ]);
    const QUOTE: Profile = union([
        c::<(SourceInputLimits, ConfigLowererLimits), SourceWorkBootstrap, B>(),
        b::<(Frames,), usize>().times(2), b::<(usize, usize), bool>(), b::<(u64, u64), bool>(),
        c::<(usize,), json::Resources, json::Error>(), map::<json::Error, json::Resources, B>(),
        c::<(J, Frames, json::Limits), Walk, json::Error>(), map::<json::Error, Walk, B>(),
        c::<(&'static mut Walk,), Option<Event<'static>>, json::Error>(),
        map::<json::Error, Option<Event<'static>>, B>(),
        b::<(&'static Walk,), json::Usage>(),
        c::<(J, DecoderWorkload, DecoderExpansionBudget, ConfigLowererLimits), Q, R>(), map::<R, Q, B>(),
        b::<(&'static Q,), SM>(), b::<(&'static Q,), usize>().times(3),
        b::<(usize, usize), usize>().times(4), b::<(&'static str,), usize>(), b::<(&'static String,), usize>(),
        c::<(usize,), u64, B>().times(11), c::<(u64, u64), u64, B>().times(23),
        c::<(&'static [u64],), u64, B>().times(9),
        c::<(u64,), u64, B>(), c::<(SourceWorkSlices,), u64, B>(),
        c::<(usize,), census::Resources, census::Error>(), map::<census::Error, census::Resources, B>(),
        c::<(u64,), usize, TryFromIntError>().times(2), map::<TryFromIntError, usize, B>().times(2),
        v::<B>().times(7), // native/census/source and both integer mapper outputs
        v::<SourceWorkBootstrap>(), v::<json::Resources>(), v::<json::Limits>(), v::<usize>(),
        // Resident walk belongs to its existing native resource owner, not here.
        v::<Event<'static>>(), v::<&'static str>(), v::<&'static String>(), v::<json::Usage>(),
        v::<Q>(), v::<SM>(), v::<u64>().times(20), v::<OpaqueHelpers>(), v::<SourceWorkSlices>(),
        v::<census::Resources>(), v::<census::Limits>(),
    ]);
    const REQUEST: Profile = union([
        b::<(u64, u64), bool>().times(2), c::<QuoteArgs, (Q, W), B>(),
        b::<(&'static Q,), SM>(), c::<(SM, RequestSourceLimits), RequestSourceWork, B>(),
        b::<(W,), u64>(), c::<(u64, u64), u64, B>(),
        v::<Q>(), v::<W>(), v::<RequestSourceWork>(),
    ]);
    const REQUEST_SCALAR: Profile = union([
        v::<RangeInclusive<u64>>(), b::<(&'static RangeInclusive<u64>, &'static u64), bool>(),
        b::<(bool,), bool>(), b::<(u64, u64), bool>(),
        c::<(usize,), u64, B>().times(5), e::<usize, B>().times(2),
        v::<B>().times(59), // 57 checked producers and two missing-proof producers
        b::<(u64, u64), Option<u64>>().times(21), e::<u64, B>().times(21),
        c::<(u64, u64, RequestSourceLimits), Record, B>(), v::<u64>().times(26),
        // Record helper is a tuple result, NOT a materialized nine-element array.
        b::<(u64, u64), Option<u64>>().times(36), e::<u64, B>().times(36),
        b::<(u64, u64), u64>(), v::<u64>().times(11),
    ]);
    const ARITHMETIC: Profile = union([
        c::<(usize,), u64, TryFromIntError>(), map::<TryFromIntError, u64, B>(),
        v::<B>().times(4), // number mapper; add/mul and byte_sum error producers
        b::<(u64, u64), Option<u64>>().times(2), e::<u64, B>().times(2),
        // header: mul + add; census-with-header: header + add.
        c::<(u64, u64), u64, B>().times(3), c::<(u64,), u64, B>(),
        // sum and byte_sum each have independent iter/fold/closure endpoints.
        b::<(&'static [u64],), Iter<'static, u64>>(), v::<Iter<'static, u64>>(),
        v::<Option<&'static u64>>(), c::<(&'static mut Iter<'static, u64>, u64), u64, B>(),
        result_closure::<(), (u64, &'static u64), u64, B>(), v::<u64>(),
        c::<(u64, u64), u64, B>(),
        b::<(&'static [usize],), Iter<'static, usize>>(), v::<Iter<'static, usize>>(),
        v::<Option<&'static usize>>(), c::<(&'static mut Iter<'static, usize>, usize), usize, B>(),
        result_closure::<(), (usize, &'static usize), usize, B>(), v::<usize>(),
        b::<(usize, usize), Option<usize>>(), e::<usize, B>(),
        // SourceWorkSlices::total_work_bounded's one sum call.
        c::<(&'static [u64],), u64, B>(),
    ]);
    const ARRAYS: Profile = union([
        // Exactly 33 usize and 56 u64 data slots, BEFORE V scaling. Every
        // callsite's thin array borrow is separate from its fat slice A.
        v::<[usize; 27]>(), v::<&'static [usize; 27]>(),
        v::<[usize; 2]>().times(3), v::<&'static [usize; 2]>().times(3),
        v::<[u64; 6]>(), v::<&'static [u64; 6]>(), v::<[u64; 7]>(), v::<&'static [u64; 7]>(),
        v::<[u64; 3]>().times(3), v::<&'static [u64; 3]>().times(3),
        v::<[u64; 4]>().times(4), v::<&'static [u64; 4]>().times(4),
        v::<[u64; 5]>().times(2), v::<&'static [u64; 5]>().times(2),
        v::<[u64; 8]>(), v::<&'static [u64; 8]>(),
    ]);
    pub(super) const PROFILE: Profile = union([ENTRY, BOOTSTRAP, QUOTE, REQUEST, REQUEST_SCALAR, ARITHMETIC, ARRAYS]);

    #[cfg(test)]
    #[test]
    fn bounded_work_arrays_and_entry_families_have_independent_multiplicities() {
        use std::{convert::Infallible, ops::ControlFlow};
        // Section 6: 33 usize data values, 56 u64 data values, sixteen
        // distinct thin array-borrow headers. No numerical sizeof operand
        // materializes an old ModelError/SourceWorkError owner here.
        assert_eq!(ARRAYS.bytes, 4 * (33 * size_of::<usize>() + 56 * size_of::<u64>()
            + 16 * size_of::<&[u64; 1]>()));
        fn boundary<A, T>() -> usize {
            2 * size_of::<A>() + 4 * (size_of::<T>() + size_of::<Option<T>>()
                + size_of::<Result<T, B>>() + size_of::<ControlFlow<Result<Infallible, B>, T>>()
                + size_of::<Result<Infallible, B>>())
        }
        assert_eq!(ENTRY.bytes,
            boundary::<(SourceInputLimits, ConfigLowererLimits), SourceWorkBootstrap>()
            + boundary::<QuoteArgs, (Q, W)>() + boundary::<RequestArgs, (Q, W, RequestSourceWork)>());
        assert_eq!(PROFILE.bytes, ENTRY.bytes + BOOTSTRAP.bytes + QUOTE.bytes + REQUEST.bytes
            + REQUEST_SCALAR.bytes + ARITHMETIC.bytes + ARRAYS.bytes);
        assert!(PROFILE.max >= size_of::<[usize; 27]>());
        assert!(PROFILE.max >= size_of::<Result<(Q, W, RequestSourceWork), B>>());
    }
}

pub const SOURCE_WORK_QUOTE_CONTROL_BYTES: usize = bounded_quote_profile::PROFILE.bytes;
pub const SOURCE_WORK_QUOTE_LAYOUT_MAX: usize = bounded_quote_profile::PROFILE.max;

#[cfg(test)]
pub(crate) fn independent_quote_capacity() -> (usize, usize) {
    independent_capacity::reconstruct()
}

#[cfg(test)]
mod independent_capacity {
    use super::*;
    use crate::{quote_capacity_test_math::Inventory, source_budget::SourceMetadataEstimate};
    use std::{num::TryFromIntError, ops::RangeInclusive, slice::Iter};
    type Dom = &'static Value;
    type Quote = ConfigLowererQuote<'static>;
    type Error = BoundedSourceWorkError;
    type Pool = &'static mut [NativeFrame<'static>];
    type Cursor = Traversal<'static, 'static>;
    type QuoteArguments = (Dom, DecoderWorkload, DecoderExpansionBudget, ConfigLowererLimits, SourceInputLimits, Pool);
    type RequestArguments = (Dom, DecoderWorkload, DecoderExpansionBudget, ConfigLowererLimits, SourceInputLimits, Pool, RequestSourceLimits);
    type Record = (u64, u64, u64, u64, u64, u64, u64, u64, u64);

    pub(super) fn reconstruct() -> (usize, usize) {
        let mut out = Inventory::default();
        // Three external entry boundaries, separate from internal calls below.
        out.call::<(SourceInputLimits, ConfigLowererLimits), SourceWorkBootstrap, Error>(1);
        out.call::<QuoteArguments, (Quote, SourceWorkQuote), Error>(1);
        out.call::<RequestArguments, (Quote, SourceWorkQuote, RequestSourceWork), Error>(1);
        // bootstrap: native/post queries and their mapped results. Numeric
        // historical sizeof operands create usize slots, not live ME/WE cells.
        out.call::<(usize,), json::Resources, json::Error>(1);
        out.mapped::<json::Error, json::Resources, Error>(1);
        out.call::<(usize,), census::Resources, census::Error>(1);
        out.mapped::<census::Error, census::Resources, Error>(1); out.value::<Error>(2);
        out.call::<(&'static [usize],), usize, Error>(2 + 1 + 1); // control inner/outer, query, post
        out.call::<(usize,), u64, Error>(4); // nodes, payload, traversal, min-string
        out.call::<(u64, u64), u64, Error>(7); // mul sites including twice-quote guard
        out.call::<(u64, u64), u64, Error>(4); // add sites
        out.call::<(&'static [u64],), u64, Error>(2); // scalar_calls and quote_work
        out.plain::<(usize, usize), bool>(3 + 1); out.plain::<(bool, bool), bool>(2);
        out.plain::<(u64, u64), bool>(1); out.plain::<(usize, usize), usize>(2); // max and min
        out.plain::<(&'static [usize; 27],), usize>(1); // size_of_val
        out.value::<json::Resources>(1); out.value::<census::Resources>(1);
        out.value::<usize>(4); out.value::<u64>(7);

        // quote: bootstrap, exact pool length guard and native event loop.
        out.call::<(SourceInputLimits, ConfigLowererLimits), SourceWorkBootstrap, Error>(1);
        out.plain::<(Pool,), usize>(2); out.plain::<(usize, usize), bool>(1);
        out.plain::<(u64, u64), bool>(1);
        out.call::<(usize,), json::Resources, json::Error>(1);
        out.mapped::<json::Error, json::Resources, Error>(1);
        out.call::<(Dom, Pool, json::Limits), Cursor, json::Error>(1);
        out.mapped::<json::Error, Cursor, Error>(1);
        out.call::<(&'static mut Cursor,), Option<Event<'static>>, json::Error>(1);
        out.mapped::<json::Error, Option<Event<'static>>, Error>(1);
        out.plain::<(&'static Cursor,), json::Usage>(1);
        // Actual Q/R constructor E, subsequent Q/BW mapped E, then caller Q
        // resident. These remain three distinct owners, never legacy ME credit.
        out.call::<(Dom, DecoderWorkload, DecoderExpansionBudget, ConfigLowererLimits), Quote, SourceQuoteRefusal>(1);
        out.mapped::<SourceQuoteRefusal, Quote, Error>(1);
        out.plain::<(&'static Quote,), SourceMetadataEstimate>(1);
        out.plain::<(&'static Quote,), usize>(3);
        out.plain::<(usize, usize), usize>(2 + 2); // event maxes, 128/32 floors
        out.plain::<(&'static str,), usize>(1); out.plain::<(&'static String,), usize>(1);
        out.call::<(usize,), u64, Error>(11);
        out.call::<(u64, u64), u64, Error>(15); // quote's mul sites
        out.call::<(u64, u64), u64, Error>(8); // quote's add sites
        out.call::<(&'static [u64],), u64, Error>(9);
        out.call::<(u64,), u64, Error>(1); // census_work_with_header
        out.call::<(SourceWorkSlices,), u64, Error>(1); // total_work_bounded
        out.call::<(usize,), census::Resources, census::Error>(1);
        out.mapped::<census::Error, census::Resources, Error>(1);
        out.call::<(u64,), usize, TryFromIntError>(2); out.mapped::<TryFromIntError, usize, Error>(2);
        out.value::<Error>(3 + 1 + 1 + 2); // native, Source, Census, conversions
        out.value::<SourceWorkBootstrap>(1); out.value::<json::Resources>(1); out.value::<json::Limits>(1);
        out.value::<usize>(1); out.value::<Event<'static>>(1); out.value::<&'static str>(1);
        out.value::<&'static String>(1); out.value::<json::Usage>(1);
        // Cursor resident and its native frames remain delegated, not duplicated.
        out.value::<Quote>(1); out.value::<SourceMetadataEstimate>(1); out.value::<u64>(20);
        out.value::<OpaqueHelpers>(1); out.value::<SourceWorkSlices>(1);
        out.value::<census::Resources>(1); out.value::<census::Limits>(1);

        // quote_request: epochs before quote; derivation after quote; final
        // getter/add/check, with Q, ordinary work and request resident bindings.
        out.plain::<(u64, u64), bool>(2);
        out.call::<QuoteArguments, (Quote, SourceWorkQuote), Error>(1);
        out.plain::<(&'static Quote,), SourceMetadataEstimate>(1);
        out.call::<(SourceMetadataEstimate, RequestSourceLimits), RequestSourceWork, Error>(1);
        out.plain::<(SourceWorkQuote,), u64>(1); out.call::<(u64, u64), u64, Error>(1);
        out.value::<Quote>(1); out.value::<SourceWorkQuote>(1); out.value::<RequestSourceWork>(1);
        // request_source_work: range/contains/NOT, zero guard, five number calls,
        // two proof Options, 21 checked sites, 26 scalar bindings and record call.
        out.value::<RangeInclusive<u64>>(1);
        out.plain::<(&'static RangeInclusive<u64>, &'static u64), bool>(1);
        out.plain::<(bool,), bool>(1); out.plain::<(u64, u64), bool>(1);
        out.call::<(usize,), u64, Error>(5); out.returned::<usize, Error>(2);
        out.value::<Error>(2 + 21);
        out.plain::<(u64, u64), Option<u64>>(21); out.returned::<u64, Error>(21);
        out.call::<(u64, u64, RequestSourceLimits), Record, Error>(1); out.value::<u64>(26);
        // request_record_work: 36 checked sites, one min and eleven locals.
        out.plain::<(u64, u64), Option<u64>>(36); out.returned::<u64, Error>(36);
        out.value::<Error>(36); out.plain::<(u64, u64), u64>(1); out.value::<u64>(11);

        // number's native conversion/map; separate add and mul bodies; header's
        // mul/add and census-with-header's header/add. One body per helper.
        out.call::<(usize,), u64, TryFromIntError>(1); out.mapped::<TryFromIntError, u64, Error>(1);
        out.value::<Error>(1);
        out.plain::<(u64, u64), Option<u64>>(2); out.returned::<u64, Error>(2); out.value::<Error>(2);
        out.call::<(u64, u64), u64, Error>(2 + 1); out.call::<(u64,), u64, Error>(1);
        // sum: iterator and item Option, fold endpoint, closure and nested add.
        out.plain::<(&'static [u64],), Iter<'static, u64>>(1); out.value::<Iter<'static, u64>>(1);
        out.value::<Option<&'static u64>>(1);
        out.call::<(&'static mut Iter<'static, u64>, u64), u64, Error>(1);
        out.result_closure::<(), (u64, &'static u64), u64, Error>(1); out.value::<u64>(1);
        out.call::<(u64, u64), u64, Error>(1);
        // byte_sum: independent usize iterator/fold/closure plus checked add.
        out.plain::<(&'static [usize],), Iter<'static, usize>>(1); out.value::<Iter<'static, usize>>(1);
        out.value::<Option<&'static usize>>(1);
        out.call::<(&'static mut Iter<'static, usize>, usize), usize, Error>(1);
        out.result_closure::<(), (usize, &'static usize), usize, Error>(1); out.value::<usize>(1);
        out.plain::<(usize, usize), Option<usize>>(1); out.returned::<usize, Error>(1); out.value::<Error>(1);
        out.call::<(&'static [u64],), u64, Error>(1); // slices.total_work's sum

        // Literal array owners and distinct thin borrows, reconstructed by body:
        // bootstrap slots/control/query/post/scalar_calls/quote_work;
        // quote records/typed_bytes/number_formats/helper_calls/factory/cleanup/
        // dto/census; slices.total_work. No const-evaluation array is charged.
        out.value::<[usize; 27]>(1); out.value::<&'static [usize; 27]>(1);
        out.value::<[usize; 2]>(3); out.value::<&'static [usize; 2]>(3);
        out.value::<[u64; 6]>(1); out.value::<&'static [u64; 6]>(1);
        out.value::<[u64; 7]>(1); out.value::<&'static [u64; 7]>(1);
        out.value::<[u64; 3]>(3); out.value::<&'static [u64; 3]>(3);
        out.value::<[u64; 4]>(4); out.value::<&'static [u64; 4]>(4);
        out.value::<[u64; 5]>(1 + 1); out.value::<&'static [u64; 5]>(1 + 1);
        out.value::<[u64; 8]>(1); out.value::<&'static [u64; 8]>(1);
        out.totals()
    }

    #[test]
    fn bounded_work_every_site_bytes_and_nominal_max_independent() {
        assert_eq!(reconstruct(), (SOURCE_WORK_QUOTE_CONTROL_BYTES, SOURCE_WORK_QUOTE_LAYOUT_MAX));
    }
}

#[cfg(test)]
#[path = "source_work_tests.rs"]
mod tests;
