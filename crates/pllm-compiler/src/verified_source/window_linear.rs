//! Selected-byte-pair conformance, conditional on independently trusted mapping.
//!
//! The caller must independently bind an operation to the exact weight tensor,
//! scale tensor, original axes, config/revision and semantic identity. There is
//! no original-source semantic issuer here. Expected tuples, hashes, operation
//! names and matching semantic digests cannot mint original-model authority,
//! checkpoint authentication, import permission or serving admission. Original
//! source-plan factory custody is not checkpoint authentication either.
//!
//! This is only an encoded-byte bridge into the existing clear modular matvec.
//! It establishes no numeric-profile activation, accepted-request logits, full
//! graph/global fixation, 2017 claims, 651-tensor pins, universal honest no-wrap,
//! totality or trained quality. Eight-position/full-151936-logit obligations are
//! unchanged; small conformance fixtures cannot substitute for them.

use super::{SelectedSourceTuple, SourceDtype, SourceEndian, SourceError, VerifiedSelectedSource};
use pllm_core::field_float::{
    window_linear::{BandScratch, CompletedRows, LinearSession, QuantizedInput, SessionBand, SourceWindow},
    Block128Geometry,
};
use zeroize::Zeroize;

/// Checked metadata, not authentication or retained source-owner lineage.
/// A future bound wrapper must retain its actual raw owner independently; this
/// view must never be used to build a self-borrowing owner wrapper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LinearIdentityRef<'i> {
    checkpoint: &'i str,
    immutable_revision: &'i str,
    tensor: &'i str,
    original_shape: [usize; 2],
    output_input_row_major: bool,
    dtype: SourceDtype,
    endian: SourceEndian,
    tensor_offset: u64,
    expected_config: [u8; 32],
    expected_semantic_plan: [u8; 32],
}

impl<'i> LinearIdentityRef<'i> {
    pub(crate) fn new(
        checkpoint: &'i str, immutable_revision: &'i str, tensor: &'i str,
        original_shape: [usize; 2], output_input_row_major: bool,
        dtype: SourceDtype, endian: SourceEndian, tensor_offset: u64,
        expected_config: [u8; 32], expected_semantic_plan: [u8; 32],
    ) -> Result<Self, SourceError> {
        let value = Self { checkpoint, immutable_revision, tensor, original_shape,
            output_input_row_major, dtype, endian, tensor_offset,
            expected_config, expected_semantic_plan };
        value.check()?;
        Ok(value)
    }

    fn check(self) -> Result<(), SourceError> {
        // Bound every string before any content scan or comparison.
        for text in [self.checkpoint, self.immutable_revision, self.tensor] {
            if text.is_empty() || text.len() > 1024 {
                return Err("invalid source identity string");
            }
        }
        if !matches!(self.immutable_revision.len(), 40 | 64)
            || !self.immutable_revision.bytes().all(|v| v.is_ascii_hexdigit())
            || !self.output_input_row_major || self.endian != SourceEndian::Little
            || self.tensor_offset % self.dtype.bytes() as u64 != 0
        {
            return Err("unsupported source revision/layout/endian/offset");
        }
        if self.original_shape.contains(&0) {
            return Err("invalid ordered source selection");
        }
        let original = self.original_shape[0].checked_mul(self.original_shape[1])
            .and_then(|v| u64::try_from(v).ok())
            .ok_or("original source extent overflow")?;
        self.tensor_offset.checked_add(original.checked_mul(self.dtype.bytes() as u64)
            .ok_or("source extent overflow")?).ok_or("source offset overflow")?;
        Ok(())
    }

    // O(1), for already checked owned tuples only. No payload or String copy.
    fn from_owned(value: &'i SelectedSourceTuple) -> Self {
        Self { checkpoint: &value.checkpoint, immutable_revision: &value.immutable_revision,
            tensor: &value.tensor, original_shape: value.original_shape,
            output_input_row_major: value.output_input_row_major, dtype: value.dtype,
            endian: value.endian, tensor_offset: value.tensor_offset,
            expected_config: value.expected_config,
            expected_semantic_plan: value.expected_semantic_plan }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Coordinates<'i> {
    Explicit(&'i [usize]),
    Contiguous { start: usize, count: usize },
}

impl Coordinates<'_> {
    fn checked_count(self, extent: usize) -> Result<usize, SourceError> {
        let count = match self { Self::Explicit(v) => v.len(), Self::Contiguous { count, .. } => count };
        if count == 0 || count > super::MAX_SELECTED_SOURCE_ELEMENTS || extent == 0 {
            return Err("invalid ordered source selection");
        }
        let valid = match self {
            Self::Explicit(values) => values.iter().enumerate()
                .all(|(i, &v)| v < extent && !values[..i].contains(&v)),
            Self::Contiguous { start, count } => start.checked_add(count)
                .is_some_and(|end| end <= extent),
        };
        if !valid { return Err("invalid ordered source selection"); }
        Ok(count)
    }

    fn matches(self, start: usize, count: usize) -> bool {
        match self {
            Self::Explicit(values) => coordinates(values, start, count),
            Self::Contiguous { start: actual, count: length } => actual == start && length == count,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct LinearWindowRef<'i, 'b> {
    identity: LinearIdentityRef<'i>,
    output: Coordinates<'i>,
    inner: Coordinates<'i>,
    bytes: &'b [u8],
}

impl<'i, 'b> LinearWindowRef<'i, 'b> {
    pub(crate) fn new(identity: LinearIdentityRef<'i>, output: Coordinates<'i>,
        inner: Coordinates<'i>, bytes: &'b [u8]) -> Result<Self, SourceError>
    {
        identity.check()?;
        let rows = output.checked_count(identity.original_shape[0])?;
        let columns = inner.checked_count(identity.original_shape[1])?;
        let count = rows.checked_mul(columns).ok_or("source count overflow")?;
        if count > super::MAX_SELECTED_SOURCE_ELEMENTS {
            return Err("selected source exceeds 256 elements");
        }
        if bytes.len() != count.checked_mul(identity.dtype.bytes()).ok_or("source count overflow")? {
            return Err("source window byte length mismatch");
        }
        Ok(Self { identity, output, inner, bytes })
    }

    fn from_owned(owner: &'b VerifiedSelectedSource) -> LinearWindowRef<'b, 'b> {
        let tuple = owner.expected_tuple();
        LinearWindowRef { identity: LinearIdentityRef::from_owned(tuple),
            output: Coordinates::Explicit(&tuple.output_coordinates),
            inner: Coordinates::Explicit(&tuple.inner_coordinates), bytes: owner.bytes() }
    }
}

fn pair_geometry(weights: LinearIdentityRef<'_>, scales: LinearIdentityRef<'_>)
    -> Result<Block128Geometry, SourceError>
{
    let [rows, columns] = weights.original_shape;
    let geometry = Block128Geometry::new(rows, columns)
        .map_err(|_| "invalid source block geometry")?;
    if weights.dtype != SourceDtype::E4m3Fn || scales.dtype != SourceDtype::Bf16
        || weights.endian != SourceEndian::Little || scales.endian != SourceEndian::Little
        || weights.tensor == scales.tensor || scales.original_shape != [rows / 128, columns / 128]
        || weights.checkpoint != scales.checkpoint || weights.immutable_revision != scales.immutable_revision
        || weights.expected_config != scales.expected_config
        || weights.expected_semantic_plan != scales.expected_semantic_plan
    { return Err("source weight/scale identity mismatch"); }
    Ok(geometry)
}

fn validate_views(expected_weight: LinearIdentityRef<'_>, expected_scale: LinearIdentityRef<'_>,
    weight: LinearWindowRef<'_, '_>, scale: LinearWindowRef<'_, '_>, window: SourceWindow)
    -> Result<(), SourceError>
{
    let row_end = window.row_start.checked_add(window.rows).ok_or("source window overflow")?;
    let column_end = window.column_start.checked_add(window.columns).ok_or("source window overflow")?;
    if window.rows == 0 || window.columns == 0
        || row_end > expected_weight.original_shape[0] || column_end > expected_weight.original_shape[1]
        || weight.identity != expected_weight || scale.identity != expected_scale
        || !weight.output.matches(window.row_start, window.rows)
        || !weight.inner.matches(window.column_start, window.columns)
    { return Err("source weight window mismatch"); }
    let scale_rows = (row_end - 1) / 128 - window.row_start / 128 + 1;
    let scale_columns = (column_end - 1) / 128 - window.column_start / 128 + 1;
    if !scale.output.matches(window.row_start / 128, scale_rows)
        || !scale.inner.matches(window.column_start / 128, scale_columns)
    { return Err("source scale window mismatch"); }
    Ok(())
}

// These are retained expected metadata, not an authoritative DTO or detachable
// coefficient token. Selection coordinates are checked separately on each append.
struct PairIdentity {
    weights: SelectedSourceTuple,
    scales: SelectedSourceTuple,
    geometry: Block128Geometry,
}

#[cfg(test)]
fn same_identity(a: &SelectedSourceTuple, b: &SelectedSourceTuple) -> bool {
    LinearIdentityRef::from_owned(a) == LinearIdentityRef::from_owned(b)
}

fn coordinates(values: &[usize], start: usize, count: usize) -> bool {
    values.len() == count
        && values.iter().enumerate().all(|(i, &v)| start.checked_add(i) == Some(v))
}

impl PairIdentity {
    fn new(weights: SelectedSourceTuple, scales: SelectedSourceTuple) -> Result<Self, SourceError> {
        weights.checked_count()?;
        scales.checked_count()?;
        let geometry = pair_geometry(LinearIdentityRef::from_owned(&weights), LinearIdentityRef::from_owned(&scales))?;
        Ok(Self { weights, scales, geometry })
    }

    #[cfg(test)]
    fn validate(&self, pair: &BytePair, window: SourceWindow) -> Result<(), SourceError> {
        validate_views(LinearIdentityRef::from_owned(&self.weights), LinearIdentityRef::from_owned(&self.scales),
            LinearWindowRef::from_owned(&pair.weights), LinearWindowRef::from_owned(&pair.scales), window)
    }
}

// At most two current owners, never an accumulating window history. Both stay
// alive through validation, bit staging, core append and failure cleanup.
struct BytePair {
    // Wipe staging before releasing either verified backing.
    scale_words: ScaleStage,
    weights: VerifiedSelectedSource,
    scales: VerifiedSelectedSource,
}

struct ScaleStage([u16; super::MAX_SELECTED_SOURCE_ELEMENTS]);

impl Drop for ScaleStage {
    fn drop(&mut self) {
        #[cfg(test)]
        tests::observe_stage_before_wipe(&self.0);
        self.0.zeroize();
        #[cfg(test)]
        tests::observe_scale_drop(self.0);
    }
}

enum PairPremise<'i> {
    Owned(PairIdentity),
    Borrowed { weights: LinearIdentityRef<'i>, scales: LinearIdentityRef<'i>, geometry: Block128Geometry },
    BorrowedBf16 { weights: LinearIdentityRef<'i>, geometry: Block128Geometry },
}

impl PairPremise<'_> {
    fn geometry(&self) -> Block128Geometry {
        match self {
            Self::Owned(pair) => pair.geometry,
            Self::Borrowed { geometry, .. } | Self::BorrowedBf16 { geometry, .. } => *geometry,
        }
    }

    fn validate(&self, weights: LinearWindowRef<'_, '_>, scales: LinearWindowRef<'_, '_>,
        window: SourceWindow) -> Result<(), SourceError>
    {
        let (weight, scale) = match self {
            Self::Owned(pair) => (LinearIdentityRef::from_owned(&pair.weights), LinearIdentityRef::from_owned(&pair.scales)),
            Self::Borrowed { weights, scales, .. } => (*weights, *scales),
            Self::BorrowedBf16 { .. } => return Err("source linear mode mismatch"),
        };
        validate_views(weight, scale, weights, scales, window)
    }
}

// Field order is actual unwind custody: destroy the continuation before source
// owners, and wipe staging on every exit. No borrowed payload escapes the call.
struct AppendCustody<'s, 'a, 'b, 'i, T> {
    continuation: Option<ConditionalSessionBand<'s, 'a, 'b, 'i>>,
    sources: T,
}

trait AppendViews {
    fn views(&self) -> (LinearWindowRef<'_, '_>, LinearWindowRef<'_, '_>);
    fn decode(&mut self);
    fn numeric(&self) -> (&[u8], &[u16]);
}

impl AppendViews for BytePair {
    fn views(&self) -> (LinearWindowRef<'_, '_>, LinearWindowRef<'_, '_>) {
        (LinearWindowRef::from_owned(&self.weights), LinearWindowRef::from_owned(&self.scales))
    }
    fn decode(&mut self) { decode_scales(&mut self.scale_words, self.scales.bytes()); }
    fn numeric(&self) -> (&[u8], &[u16]) {
        (self.weights.bytes(), &self.scale_words.0[..self.scales.scalar_count()])
    }
}

struct BorrowedPair<'wi, 'wb, 'si, 'sb> {
    weights: LinearWindowRef<'wi, 'wb>,
    scales: LinearWindowRef<'si, 'sb>,
    stage: ScaleStage,
}

impl AppendViews for BorrowedPair<'_, '_, '_, '_> {
    fn views(&self) -> (LinearWindowRef<'_, '_>, LinearWindowRef<'_, '_>) { (self.weights, self.scales) }
    fn decode(&mut self) { decode_scales(&mut self.stage, self.scales.bytes); }
    fn numeric(&self) -> (&[u8], &[u16]) {
        (self.weights.bytes, &self.stage.0[..self.scales.bytes.len() / 2])
    }
}

fn decode_scales(stage: &mut ScaleStage, bytes: &[u8]) {
    for (word, bytes) in stage.0.iter_mut().zip(bytes.chunks_exact(2)) {
        *word = u16::from_le_bytes([bytes[0], bytes[1]]);
    }
}

/// Consuming full-matvec wrapper. `weights` and `scales` are independently
/// trusted role premises, not authority issued by this constructor. Caller owes
/// admission for retained metadata, two fixed source backings and scale staging.
/// No raw session/band escape permits unchecked continuation across windows.
pub(crate) type SelectedLinearSession<'s, 'a> = ConditionalLinearSession<'s, 'a, 'static>;
pub(crate) type SelectedSessionBand<'s, 'a, 'b> = ConditionalSessionBand<'s, 'a, 'b, 'static>;

/// Conditional only. Core work limits are not ledger payment. A future funded
/// caller must price actual views, identities, coordinates, enums, arguments,
/// results, moves, comparisons, stage wiping, cleanup and owned/borrowed coverage.
#[must_use]
pub(crate) struct ConditionalLinearSession<'s, 'a, 'i> {
    session: LinearSession<'s, 'a>,
    identity: PairPremise<'i>,
}

impl<'s, 'a> ConditionalLinearSession<'s, 'a, 'static> {
    pub(crate) fn new(
        input: &'s QuantizedInput<'s>,
        field_scratch: &'a mut [u32],
        field_output: &'a mut [u32],
        bf16_output: &'a mut [u16],
        work_limit: usize,
        weights: SelectedSourceTuple,
        scales: SelectedSourceTuple,
    ) -> Result<Self, SourceError> {
        let identity = PairIdentity::new(weights, scales)?;
        // Fresh coverage only: never adopt a raw session that might already
        // contain unchecked bands. Core retains this exact prepared input;
        // band creation also checks its geometry against the frozen premises.
        let session = LinearSession::new(
            input, field_scratch, field_output, bf16_output, work_limit,
        ).map_err(|_| "source linear session rejected")?;
        Ok(Self { session, identity: PairPremise::Owned(identity) })
    }
}

impl<'s, 'a, 'i> ConditionalLinearSession<'s, 'a, 'i> {
    /// Caller metadata is a conditional premise, not authenticated BF16 source
    /// or an absent-scale commitment. Source-format/factory-header binding,
    /// admission and numeric-profile qualification remain external obligations.
    pub(crate) fn new_borrowed_bf16(
        input: &'s QuantizedInput<'s>, field_scratch: &'a mut [u32],
        field_output: &'a mut [u32], bf16_output: &'a mut [u16], work_limit: usize,
        weights: LinearIdentityRef<'i>,
    ) -> Result<Self, SourceError> {
        weights.check()?;
        if weights.dtype != SourceDtype::Bf16 {
            return Err("source linear mode mismatch");
        }
        let [rows, columns] = weights.original_shape;
        let geometry = Block128Geometry::new(rows, columns)
            .map_err(|_| "invalid source block geometry")?;
        // Fresh private coverage only. Geometry/input equality remains checked
        // by the first band, exactly as for the FP8 constructors.
        let session = LinearSession::new(input, field_scratch, field_output, bf16_output, work_limit)
            .map_err(|_| "source linear session rejected")?;
        Ok(Self { session, identity: PairPremise::BorrowedBf16 { weights, geometry } })
    }

    pub(crate) fn new_borrowed(
        input: &'s QuantizedInput<'s>, field_scratch: &'a mut [u32],
        field_output: &'a mut [u32], bf16_output: &'a mut [u16], work_limit: usize,
        weights: LinearIdentityRef<'i>, scales: LinearIdentityRef<'i>,
    ) -> Result<Self, SourceError> {
        weights.check()?;
        scales.check()?;
        let geometry = pair_geometry(weights, scales)?;
        // Fresh only, just like owned new. Input/premise geometry equality is
        // checked at the first band, not eagerly only for this route.
        let session = LinearSession::new(input, field_scratch, field_output, bf16_output, work_limit)
            .map_err(|_| "source linear session rejected")?;
        Ok(Self { session, identity: PairPremise::Borrowed { weights, scales, geometry } })
    }

    pub(crate) fn band<'b>(
        self,
        input: &QuantizedInput<'_>,
        row_start: usize,
        rows: usize,
        scratch: BandScratch<'b>,
    ) -> Result<ConditionalSessionBand<'s, 'a, 'b, 'i>, SourceError> {
        let band = self.session.band(self.identity.geometry(), input, row_start, rows, scratch)
            .map_err(|_| "source linear band rejected")?;
        Ok(ConditionalSessionBand { band, identity: self.identity })
    }

    /// Only exhaustive original rows/columns can publish. Not request logits.
    pub(crate) fn finish(self) -> Result<CompletedRows<'a>, SourceError> {
        self.session.finish().map_err(|_| "source linear session incomplete")
    }
}

#[must_use]
pub(crate) struct ConditionalSessionBand<'s, 'a, 'b, 'i> {
    band: SessionBand<'s, 'a, 'b>,
    identity: PairPremise<'i>,
}

impl<'s, 'a, 'b, 'i> ConditionalSessionBand<'s, 'a, 'b, 'i> {
    pub(crate) fn append_bf16_borrowed(self, window: SourceWindow,
        weights: LinearWindowRef<'_, '_>) -> Result<Self, SourceError>
    {
        // Mode is frozen before endpoint checks, staging or core advancement.
        let expected = match &self.identity {
            PairPremise::BorrowedBf16 { weights, .. } => *weights,
            _ => return Err("source linear mode mismatch"),
        };
        let mut custody = AppendCustody { continuation: Some(self),
            sources: ScaleStage([0; super::MAX_SELECTED_SOURCE_ELEMENTS]) };
        let validation = (|| {
            let row_end = window.row_start.checked_add(window.rows).ok_or("source window overflow")?;
            let column_end = window.column_start.checked_add(window.columns).ok_or("source window overflow")?;
            if window.rows == 0 || window.columns == 0
                || row_end > expected.original_shape[0] || column_end > expected.original_shape[1]
                || weights.identity != expected
                || !weights.output.matches(window.row_start, window.rows)
                || !weights.inner.matches(window.column_start, window.columns)
            { return Err("source weight window mismatch"); }
            let count = window.rows.checked_mul(window.columns).ok_or("source count overflow")?;
            if count > super::MAX_SELECTED_SOURCE_ELEMENTS {
                return Err("selected source exceeds 256 elements");
            }
            if weights.bytes.len() != count.checked_mul(2).ok_or("source count overflow")? {
                return Err("source window byte length mismatch");
            }
            Ok(count)
        })();
        let count = match validation {
            Ok(count) => count,
            Err(error) => { drop(custody.continuation.take()); return Err(error); }
        };
        decode_scales(&mut custody.sources, weights.bytes);
        #[cfg(test)]
        tests::maybe_panic_after_scale_decode();
        let continuation = custody.continuation.take().unwrap();
        // Core checks band rows, next-column coverage, coefficient capacity and
        // numeric validity AFTER staging. Atomic import failure leaves caller
        // coefficient scratch untouched; only private staging is wiped here.
        let band = continuation.band.append_bf16(window, &custody.sources.0[..count])
            .map_err(|_| "source linear append rejected")?;
        let result = Self { band, identity: continuation.identity };
        drop(custody);
        Ok(result)
    }

    pub(crate) fn append(
        self,
        window: SourceWindow,
        weights: VerifiedSelectedSource,
        scales: VerifiedSelectedSource,
    ) -> Result<Self, SourceError> {
        self.append_views(window, BytePair { weights, scales,
            scale_words: ScaleStage([0; super::MAX_SELECTED_SOURCE_ELEMENTS]) })
    }

    pub(crate) fn append_borrowed(self, window: SourceWindow,
        weights: LinearWindowRef<'_, '_>, scales: LinearWindowRef<'_, '_>) -> Result<Self, SourceError>
    {
        self.append_views(window, BorrowedPair { weights, scales,
            stage: ScaleStage([0; super::MAX_SELECTED_SOURCE_ELEMENTS]) })
    }

    fn append_views<T: AppendViews>(self, window: SourceWindow, sources: T) -> Result<Self, SourceError> {
        let mut custody = AppendCustody { continuation: Some(self), sources };
        let (weights, scales) = custody.sources.views();
        if let Err(error) = custody.continuation.as_ref().unwrap().identity.validate(weights, scales, window) {
            drop(custody.continuation.take());
            return Err(error);
        }
        custody.sources.decode();
        #[cfg(test)]
        tests::maybe_panic_after_scale_decode();
        let (weights, scales) = custody.sources.numeric();
        let continuation = custody.continuation.take().unwrap();
        // Sole numeric path: existing consuming core append, no new arithmetic.
        // While core runs (including unwind), custody retains both source owners.
        let band = continuation.band.append_fp8(window, weights, scales)
            .map_err(|_| "source linear append rejected")?;
        let result = Self { band, identity: continuation.identity };
        drop(custody);
        Ok(result)
    }

    pub(crate) fn finish(self) -> Result<ConditionalLinearSession<'s, 'a, 'i>, SourceError> {
        let session = self.band.finish().map_err(|_| "source linear band incomplete")?;
        Ok(ConditionalLinearSession { session, identity: self.identity })
    }
}

#[cfg(test)]
#[path = "window_linear_tests.rs"]
mod tests;
